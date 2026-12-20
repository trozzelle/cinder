/*
 * Cinder CLI: src/cli/cinder_device_pool.cpp
 *
 * Device-aware multi-model pool and the production POSIX child-process operations.
 * See cinder_device_pool.h for the model of operation and the locking discipline.
 */
#include "calibration.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"
#include "dflash2_model.h"
#include "eagle3_model.h"
#include "engine_options.h"
#include "hip_runtime.h"
#include "http_transport.h"
#include "lora.h"
#include "model_memory_geometry.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <crt_externs.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <set>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace cinder::cli {
namespace {

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
constexpr uint32_t kRouterDefaultPrefillChunk = 128u;
constexpr uint32_t kRouterMaxVerifyWindow = 16u;

uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0u; }

int apply_loras_footprint(const std::vector<std::string> &loras, ModelFootprint &fp,
                          std::string *err)
{
	if (loras.empty())
		return 0;
	uint64_t total_lora_bytes = 0u;
	for (const std::string &spec_str : loras) {
		LoraSpec sp{};
		std::string lerr;
		if (!parse_lora_spec(spec_str, sp, &lerr)) {
			if (err)
				*err = "invalid LoRA spec '" + spec_str + "': " + lerr;
			return -EINVAL;
		}
		LoraAdapter ad;
		const int rc = load_lora_adapter(sp.path, nullptr, ad, &lerr);
		if (rc != 0) {
			if (err)
				*err = "failed to inspect LoRA adapter '" + sp.path + "': " + lerr;
			return rc;
		}
		for (const LoraTensor &t : ad.tensors) {
			const uint64_t tb = static_cast<uint64_t>(t.payload_bytes());
			total_lora_bytes += tb;
			if (t.key.layer_idx >= 0 &&
			    static_cast<size_t>(t.key.layer_idx) < fp.per_layer_bytes.size()) {
				fp.per_layer_bytes[static_cast<size_t>(t.key.layer_idx)] += tb;
			}
		}
	}
	fp.shared_trunk_bytes += total_lora_bytes;
	fp.total_weight_bytes += total_lora_bytes;
	return 0;
}

std::string hex_encode(const unsigned char *data, size_t n)
{
	static const char *kHex = "0123456789abcdef";
	std::string        out;
	out.reserve(n * 2u);
	for (size_t i = 0u; i < n; ++i) {
		out.push_back(kHex[data[i] >> 4]);
		out.push_back(kHex[data[i] & 0x0Fu]);
	}
	return out;
}

/* nbytes of OS randomness as hex (per-child bearer tokens). */
std::string random_hex_token(size_t nbytes)
{
	std::vector<unsigned char> buf(nbytes, 0u);
	bool                       filled = false;
	const int                  fd     = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
	if (fd >= 0) {
		size_t got = 0u;
		while (got < nbytes) {
			const ssize_t n = ::read(fd, buf.data() + got, nbytes - got);
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				break;
			got += static_cast<size_t>(n);
		}
		::close(fd);
		filled = got == nbytes;
	}
	if (!filled)
		::arc4random_buf(buf.data(), nbytes);
	return hex_encode(buf.data(), buf.size());
}

uint64_t fnv1a64(const std::string &s)
{
	uint64_t h = 1469598103934665603ull;
	for (unsigned char c : s) {
		h ^= c;
		h *= 1099511628211ull;
	}
	return h;
}

std::string fmt_double(double v, const char *spec)
{
	char buf[48];
	std::snprintf(buf, sizeof(buf), spec, v);
	return buf;
}

void parse_extra_args_via_schema(const std::vector<std::string> &extra_args, EngineOptions &opts,
                                 EngineCliState &state)
{
	std::string err;
	(void)parse_bound_engine_args_with_arity(extra_args, opts, &state, err,
	                                         /*stop_on_error=*/false);
}

void parse_router_kv_pool_options(const RouterModelConfig &m, uint32_t &out_kv_pool_tokens,
                                  bool &out_kv_pool_grow)
{
	EngineOptions opts{};
	opts.kv_pool_tokens = 0u;
	opts.kv_pool_grow = m.kv_pool_grow.value_or(true);
	EngineCliState state{};
	parse_extra_args_via_schema(m.extra_args, opts, state);
	out_kv_pool_tokens = opts.kv_pool_tokens;
	out_kv_pool_grow = opts.kv_pool_grow;
}

struct RouterEffectiveExtraOverrides {
	bool has_target = false;
	GpuChoice target_gpu = GpuChoice::Metal;
	bool has_draft = false;
	GpuChoice draft_gpu = GpuChoice::Hip;
	uint32_t prefill_chunk = 0u;          /* 0 = auto/default; >0 = explicit fixed chunk */
	uint32_t prefill_chunk_auto_cap = 0u; /* >0 = upper-bound cap on auto chunk (auto:<N>) */
	bool has_draft_tokens = false;
	uint32_t draft_tokens = 4u;
	MatmulPath matmul_path = MatmulPath::Auto;
	RecurrentStateFormat state_format = RecurrentStateFormat::Fp32;
	bool prompt_copy = true;
	bool hybrid_agree_set = false;
};

/*
 * Resolve effective options after applying `m.extra_args` (last wins, matching child argv
 * order where `extra_args` follows typed TOML flags).
 */
RouterEffectiveExtraOverrides resolve_router_extra_overrides(const RouterModelConfig &m)
{
	EngineOptions opts{};
	EngineCliState state{};
	if (m.first_gpu.has_value()) {
		opts.target_gpu = *m.first_gpu;
		state.target_gpu_set = true;
	}
	if (m.second_gpu.has_value()) {
		opts.draft_gpu = *m.second_gpu;
		state.draft_gpu_set = true;
	}
	if (m.draft_tokens.has_value()) {
		opts.draft_tokens = *m.draft_tokens;
		opts.draft_tokens_explicit = true;
	}
	if (!m.matmul_path.empty())
		(void)parse_matmul_path_name(m.matmul_path, opts.matmul_path);

	parse_extra_args_via_schema(m.extra_args, opts, state);

	RouterEffectiveExtraOverrides out{};
	out.has_target = state.target_gpu_set;
	out.target_gpu = opts.target_gpu;
	out.has_draft = state.draft_gpu_set;
	out.draft_gpu = opts.draft_gpu;
	out.prefill_chunk = opts.prefill_chunk_explicit ? opts.prefill_chunk : 0u;
	out.prefill_chunk_auto_cap = opts.prefill_chunk_explicit ? 0u : opts.prefill_chunk_auto_cap;
	out.has_draft_tokens = opts.draft_tokens_explicit;
	out.draft_tokens = opts.draft_tokens;
	out.matmul_path = opts.matmul_path;
	out.state_format = opts.state_format;
	out.prompt_copy = opts.hybrid_draft.enable_prompt_copy;
	out.hybrid_agree_set = state.hybrid_agree_set;

	/* Match engine/cli_options.h: cross-GPU non-External speculation disables hybrid
	 * prompt-copy unless --draft-hybrid-agree explicitly requests it. */
	DraftMode dmode = DraftMode::External;
	if (!m.draft_mode.empty())
		(void)parse_draft_mode_name(m.draft_mode, dmode);
	else if (!m.dflash2_model_path.empty())
		dmode = DraftMode::DFlash2;
	else if (!m.eagle3_model_path.empty())
		dmode = DraftMode::Eagle3;
	else if (!m.mtp_model_path.empty())
		dmode = DraftMode::Mtp;
	const GpuChoice eff_target = out.has_target ? out.target_gpu : GpuChoice::Metal;
	const GpuChoice eff_draft = (dmode == DraftMode::Ngram)
	                                    ? eff_target
	                                    : (out.has_draft ? out.draft_gpu : GpuChoice::Hip);
	if (dmode != DraftMode::External && eff_draft != eff_target && !out.hybrid_agree_set)
		out.prompt_copy = false;

	return out;
}

int inspect_dflash2_drafter(const RouterModelConfig &m, bool require_on_disk, bool &out_sized,
                            uint64_t &out_bytes, std::string *err,
                            uint32_t *out_verify_rows = nullptr)
{
	out_sized = false;
	out_bytes = 0u;
	if (out_verify_rows)
		*out_verify_rows = 0u;
	if (m.dflash2_model_path.empty())
		return 0;

	struct stat st = {};
	if (::stat(m.dflash2_model_path.c_str(), &st) != 0) {
		if (!require_on_disk)
			return 0;
		if (err)
			*err = "DFlash2 checkpoint '" + m.dflash2_model_path +
			       "': " + std::strerror(errno);
		return -errno;
	}

	DFlash2Config d2_cfg;
	std::string d2_err;
	const int rc = parse_dflash2_config(m.dflash2_model_path, d2_cfg, &d2_err);
	if (rc != 0) {
		if (err)
			*err = "DFlash2 checkpoint '" + m.dflash2_model_path + "': " + d2_err;
		return rc;
	}

	ModelConfig target_cfg;
	if (!m.model_path.empty()) {
		std::unique_ptr<ModelStore> store;
		std::string serr;
		if (open_model_store(m.model_path, store, &serr, ModelStoreOpenMode::Metadata) ==
		            0 &&
		    store)
			(void)store->parse_model_config(target_cfg, &serr);
	}

	const RouterEffectiveExtraOverrides eff = resolve_router_extra_overrides(m);
	const uint32_t prefill_chunk =
		(eff.prefill_chunk > 0u)
			? eff.prefill_chunk
			: ((eff.prefill_chunk_auto_cap > 0u &&
	                    eff.prefill_chunk_auto_cap < kRouterDefaultPrefillChunk)
	                           ? eff.prefill_chunk_auto_cap
	                           : kRouterDefaultPrefillChunk);

	uint32_t draft_tokens = 4u;
	if (eff.has_draft_tokens)
		draft_tokens = eff.draft_tokens;
	else if (d2_cfg.block_size > 1u)
		draft_tokens = d2_cfg.block_size - 1u;
	const uint32_t max_verify_rows =
		std::max<uint32_t>(draft_tokens, eff.prompt_copy ? kRouterMaxVerifyWindow : 0u) +
		1u;

	out_sized = true;
	out_bytes = estimate_dflash2_drafter_memory_bytes(d2_cfg, target_cfg, m.dflash2_model_path,
	                                                  prefill_chunk, max_verify_rows);
	if (out_verify_rows)
		*out_verify_rows = max_verify_rows;
	return 0;
}

int inspect_eagle3_drafter(const RouterModelConfig &m, bool require_on_disk, bool &out_sized,
                           uint64_t &out_bytes, uint64_t &out_kv_bytes_per_token, std::string *err,
                           uint32_t *out_verify_rows = nullptr)
{
	out_sized = false;
	out_bytes = 0u;
	out_kv_bytes_per_token = 0u;
	if (out_verify_rows)
		*out_verify_rows = 0u;
	if (m.eagle3_model_path.empty())
		return 0;

	struct stat st = {};
	if (::stat(m.eagle3_model_path.c_str(), &st) != 0) {
		if (!require_on_disk)
			return 0;
		if (err)
			*err = "EAGLE-3 checkpoint '" + m.eagle3_model_path +
			       "': " + std::strerror(errno);
		return -errno;
	}

	Eagle3Config e3_cfg;
	std::string e3_err;
	const int rc = parse_eagle3_config(m.eagle3_model_path, e3_cfg, &e3_err);
	if (rc != 0) {
		if (err)
			*err = "EAGLE-3 checkpoint '" + m.eagle3_model_path + "': " + e3_err;
		return rc;
	}

	ModelConfig target_cfg;
	if (!m.model_path.empty()) {
		std::unique_ptr<ModelStore> store;
		std::string serr;
		if (open_model_store(m.model_path, store, &serr, ModelStoreOpenMode::Metadata) ==
		            0 &&
		    store)
			(void)store->parse_model_config(target_cfg, &serr);
	}

	const RouterEffectiveExtraOverrides eff = resolve_router_extra_overrides(m);
	const uint32_t prefill_chunk =
		(eff.prefill_chunk > 0u)
			? eff.prefill_chunk
			: ((eff.prefill_chunk_auto_cap > 0u &&
	                    eff.prefill_chunk_auto_cap < kRouterDefaultPrefillChunk)
	                           ? eff.prefill_chunk_auto_cap
	                           : kRouterDefaultPrefillChunk);

	const uint32_t draft_tokens = eff.has_draft_tokens ? eff.draft_tokens : 4u;
	const uint32_t max_verify_rows =
		std::max<uint32_t>(draft_tokens, eff.prompt_copy ? kRouterMaxVerifyWindow : 0u) +
		1u;
	out_sized = true;
	out_bytes = estimate_eagle3_drafter_memory_bytes(e3_cfg, target_cfg, m.eagle3_model_path,
	                                                 m.context_len, prefill_chunk, draft_tokens,
	                                                 max_verify_rows);
	out_kv_bytes_per_token =
		(m.context_len == 0u) ? estimate_eagle3_kv_bytes_per_token_geom(e3_cfg) : 0u;
	if (out_verify_rows)
		*out_verify_rows = max_verify_rows;
	return 0;
}

int inspect_standalone_drafter(const RouterModelConfig &m, KvCacheType kv_k, KvCacheType kv_v,
                               bool require_on_disk, bool &out_sized, uint64_t &out_bytes,
                               uint64_t &out_kv_bytes_per_token, bool &out_kv_paged,
                               std::string *err, uint32_t *out_verify_rows = nullptr)
{
	out_sized = false;
	out_bytes = 0u;
	out_kv_bytes_per_token = 0u;
	out_kv_paged = false;
	if (out_verify_rows)
		*out_verify_rows = 0u;

	const RouterEffectiveExtraOverrides eff = resolve_router_extra_overrides(m);
	DraftMode dmode = DraftMode::External;
	if (!m.draft_mode.empty()) {
		if (!parse_draft_mode_name(m.draft_mode, dmode))
			return 0;
	} else if (!m.mtp_model_path.empty()) {
		dmode = DraftMode::Mtp;
	} else if (!m.draft_model_path.empty()) {
		dmode = DraftMode::External;
	} else {
		return 0;
	}
	if (dmode != DraftMode::External && dmode != DraftMode::Mtp)
		return 0;

	const std::string &probe_path =
		(dmode == DraftMode::External)
			? m.draft_model_path
			: (!m.mtp_model_path.empty() ? m.mtp_model_path : m.model_path);
	if (probe_path.empty())
		return 0;
	struct stat st = {};
	if (::stat(probe_path.c_str(), &st) != 0) {
		if (!require_on_disk)
			return 0;
		if (err) {
			*err = std::string(dmode == DraftMode::External ? "draft model '"
			                                                : "MTP model '") +
			       probe_path + "': " + std::strerror(errno);
		}
		return -errno;
	}

	EngineOptions o{};
	o.draft_mode = dmode;
	o.draft_model_path = m.draft_model_path;
	o.mtp_model_path = m.mtp_model_path;
	o.context_len = m.context_len;
	o.prefill_chunk = (eff.prefill_chunk > 0u)
	                          ? eff.prefill_chunk
	                          : ((eff.prefill_chunk_auto_cap > 0u &&
	                              eff.prefill_chunk_auto_cap < kRouterDefaultPrefillChunk)
	                                     ? eff.prefill_chunk_auto_cap
	                                     : kRouterDefaultPrefillChunk);
	o.draft_tokens = eff.has_draft_tokens ? eff.draft_tokens : 4u;
	o.draft_tokens_explicit = eff.has_draft_tokens;
	o.matmul_path = eff.matmul_path;
	o.kv_type_k = kv_k;
	o.kv_type_v = kv_v;
	o.state_format = eff.state_format;
	o.target_gpu = eff.has_target ? eff.target_gpu : GpuChoice::Metal;
	o.draft_gpu = eff.has_draft ? eff.draft_gpu : GpuChoice::Hip;

	FitRequest req{};
	const int rc = inspect_standalone_spec_drafter_fit(o, m.model_path, req, err);
	if (rc != 0)
		return rc;
	out_sized = req.spec_draft_sized;
	out_bytes = req.spec_draft_fixed_bytes;
	out_kv_bytes_per_token = req.spec_draft_kv_bytes_per_token;
	out_kv_paged = req.spec_draft_kv_paged;
	if (out_verify_rows) {
		const uint32_t verify_window =
			(dmode == DraftMode::Mtp && eff.prompt_copy)
				? std::max<uint32_t>(o.draft_tokens, kRouterMaxVerifyWindow)
				: o.draft_tokens;
		*out_verify_rows = verify_window + 1u;
	}
	return 0;
}

int inspect_router_drafter(const RouterModelConfig &m, KvCacheType kv_k, KvCacheType kv_v,
                           bool require_on_disk, bool &out_sized, uint64_t &out_bytes,
                           uint64_t &out_kv_bytes, bool &out_kv_paged, std::string *err,
                           uint32_t *out_verify_rows = nullptr)
{
	out_sized = false;
	out_bytes = 0u;
	out_kv_bytes = 0u;
	out_kv_paged = false;
	if (out_verify_rows)
		*out_verify_rows = 0u;
	if (!m.dflash2_model_path.empty()) {
		return inspect_dflash2_drafter(m, require_on_disk, out_sized, out_bytes, err,
		                               out_verify_rows);
	}
	if (!m.eagle3_model_path.empty()) {
		return inspect_eagle3_drafter(m, require_on_disk, out_sized, out_bytes,
		                              out_kv_bytes, err, out_verify_rows);
	}
	if (!m.draft_model_path.empty() || !m.mtp_model_path.empty() || m.draft_mode == "mtp") {
		return inspect_standalone_drafter(m, kv_k, kv_v, require_on_disk, out_sized,
		                                  out_bytes, out_kv_bytes, out_kv_paged, err,
		                                  out_verify_rows);
	}
	return 0;
}

/* Synchronize target footprint recurrent-state format with `--state-format` in `m.extra_args`. */
void apply_router_state_format(const RouterModelConfig &m, ModelFootprint &fp)
{
	const RecurrentStateFormat state_fmt = resolve_router_extra_overrides(m).state_format;
	if (!fp.has_state_cfg || fp.state_live_format == state_fmt)
		return;
	fp.state_live_format = state_fmt;
	const PartitionStateEstimate full_est = estimate_partition_state_bytes(
		fp.state_cfg, 0u, fp.state_cfg.n_layers, fp.max_model_context, kDefaultPrefillChunk,
		/*n_slots=*/1u, /*recurrent_slots=*/1u, /*hist_slots=*/0u, fp.state_kv_type_k,
		fp.state_kv_type_v, state_fmt);
	fp.recurrent_state_per_slot = full_est.fixed_swa_ring_bytes + full_est.recurrent_bytes;
}

struct RouterCalibratedFitHints {
	float hip_split_ratio = 0.0f;
	FitCalibrationHint fit_hint{};
	bool has_profile = false;
	CalibrationProfile profile{};
	CalibrationMatchResult match{};
};

RouterCalibratedFitHints resolve_router_calibrated_hints(const RouterConfig &cfg,
                                                         const HardwareProfile &hw)
{
	RouterCalibratedFitHints out;
	if (cfg.no_calibration)
		return out;
	if (cfg.calibration_path.empty()) {
		if (const char *env_nc = std::getenv("CINDER_NO_CALIBRATION");
		    env_nc && (std::strcmp(env_nc, "1") == 0 || std::strcmp(env_nc, "true") == 0)) {
			return out;
		}
	}
	const std::string cal_path =
		cfg.calibration_path.empty() ? default_calibration_path() : cfg.calibration_path;
	if (cal_path.empty())
		return out;
	CalibrationProfile prof;
	if (load_calibration_profile(cal_path, prof, nullptr) != 0)
		return out;
	CalibrationHostFingerprint live_fp = detect_local_host_fingerprint(
		hw.hip_available, "", hw.hip_vram_total_bytes, hw.hip_dart_pool_bytes);
	live_fp.host_ram_bytes = hw.host_ram_bytes;
	const CalibrationMatchResult match = match_calibration_hardware(prof.host, live_fp);
	if (match.metal_matches || (hw.hip_available && match.hip_matches)) {
		out.has_profile = true;
		out.profile = std::move(prof);
		out.match = match;
	}
	if (hw.hip_available && match.hip_matches) {
		out.hip_split_ratio = out.profile.defaults.hip_split_ratio;
		out.fit_hint = build_fit_calibration_hint(out.profile, match);
	}
	return out;
}

std::string resolve_default_external_device_id(const HardwareProfile &hw, GpuChoice kind,
                                               const std::string &preferred_dev)
{
	const char *prefix = (kind == GpuChoice::Cuda) ? "cuda:" : "hip:";
	if (!preferred_dev.empty() && preferred_dev.rfind(prefix, 0u) == 0u)
		return preferred_dev;
	for (const auto &g : hw.external_gpus) {
		if (g.kind == kind && g.online && !g.id.empty())
			return g.id;
	}
	for (const auto &g : hw.external_gpus) {
		if (g.kind == kind && !g.id.empty())
			return g.id;
	}
	return (kind == GpuChoice::Cuda) ? "cuda:0" : "hip:0";
}

std::map<std::string, uint64_t> plan_reserved_by_device(const FitPlan &plan,
                                                        const HardwareProfile *hw = nullptr,
                                                        const std::string &preferred_dev = {})
{
	std::map<std::string, uint64_t> out;
	if (plan.metal_bytes > 0u)
		out["metal"] += plan.metal_bytes;
	if (plan.hip_bytes > 0u) {
		std::string hid =
			hw ? resolve_default_external_device_id(*hw, GpuChoice::Hip, preferred_dev)
			   : std::string("hip:0");
		if (plan.first_gpu == GpuChoice::Hip && !plan.first_device_id.empty())
			hid = plan.first_device_id;
		else if (plan.second_gpu == GpuChoice::Hip && !plan.second_device_id.empty())
			hid = plan.second_device_id;
		out[hid] += plan.hip_bytes;
	}
	if (plan.cuda_bytes > 0u) {
		std::string cid =
			hw ? resolve_default_external_device_id(*hw, GpuChoice::Cuda, preferred_dev)
			   : std::string("cuda:0");
		if (plan.first_gpu == GpuChoice::Cuda && !plan.first_device_id.empty())
			cid = plan.first_device_id;
		else if (plan.second_gpu == GpuChoice::Cuda && !plan.second_device_id.empty())
			cid = plan.second_device_id;
		out[cid] += plan.cuda_bytes;
	}
	return out;
}

uint64_t plan_budget_for_device(const FitPlan &plan, const std::string &dev_id)
{
	if (dev_id == "metal")
		return plan.metal_budget_bytes;
	if (dev_id.rfind("cuda:", 0u) == 0u)
		return plan.cuda_budget_bytes;
	if (dev_id.rfind("hip:", 0u) == 0u)
		return plan.hip_budget_bytes;
	return 0u;
}

uint64_t map_get_u64(const std::map<std::string, uint64_t> &m, const std::string &k)
{
	auto it = m.find(k);
	return it == m.end() ? 0u : it->second;
}

uint64_t map_sum_prefix_u64(const std::map<std::string, uint64_t> &m, std::string_view prefix)
{
	uint64_t sum = 0u;
	for (const auto &kv : m) {
		if (kv.first.rfind(prefix, 0u) == 0u)
			sum += kv.second;
	}
	return sum;
}

void filter_hardware_for_device_configs(HardwareProfile &hw,
                                        const std::vector<RouterDeviceConfig> &device_configs)
{
	normalize_hardware_profile(hw);
	if (device_configs.empty())
		return;
	std::vector<ExternalGpuInfo> filtered;
	filtered.reserve(hw.external_gpus.size());
	for (auto &g : hw.external_gpus) {
		for (const auto &dc : device_configs) {
			if (dc.id == g.id && dc.enabled) {
				filtered.push_back(std::move(g));
				break;
			}
		}
	}
	hw.external_gpus = std::move(filtered);
	hw.hip_available = false;
	hw.hip_vram_total_bytes = 0u;
	hw.hip_vram_free_bytes = 0u;
	hw.hip_dart_pool_bytes = 0u;
	hw.cuda_available = false;
	hw.cuda_vram_total_bytes = 0u;
	hw.cuda_vram_free_bytes = 0u;
	if (!hw.external_gpus.empty())
		normalize_hardware_profile(hw);
}

std::optional<double> device_vram_budget_gb(const std::vector<RouterDeviceConfig> &device_configs,
                                            const std::string &dev_id)
{
	if (dev_id.empty())
		return std::nullopt;
	for (const auto &dc : device_configs) {
		if (dc.id == dev_id && dc.enabled && dc.vram_budget_gb.has_value() &&
		    *dc.vram_budget_gb > 0.0) {
			return dc.vram_budget_gb;
		}
	}
	return std::nullopt;
}

float clamp_vram_budget_gb(float model_budget_gb, std::optional<double> dev_budget_gb)
{
	if (!dev_budget_gb.has_value() || *dev_budget_gb <= 0.0)
		return model_budget_gb;
	const float d = static_cast<float>(*dev_budget_gb);
	return (model_budget_gb > 0.0f) ? std::min(model_budget_gb, d) : d;
}

void apply_device_vram_budgets(FitRequest &req, const HardwareProfile &hw,
                               const std::vector<RouterDeviceConfig> &device_configs,
                               const std::string &eff_dev)
{
	if (device_configs.empty())
		return;
	const std::string hip_dev = resolve_default_external_device_id(hw, GpuChoice::Hip, eff_dev);
	const std::string cuda_dev =
		resolve_default_external_device_id(hw, GpuChoice::Cuda, eff_dev);
	req.hip_vram_budget_gb = clamp_vram_budget_gb(
		req.hip_vram_budget_gb, device_vram_budget_gb(device_configs, hip_dev));
	req.cuda_vram_budget_gb = clamp_vram_budget_gb(
		req.cuda_vram_budget_gb, device_vram_budget_gb(device_configs, cuda_dev));
}

void apply_device_vram_budgets_to_model(RouterModelConfig &m, const FitPlan &plan,
                                        const HardwareProfile &hw,
                                        const std::vector<RouterDeviceConfig> &device_configs)
{
	if (device_configs.empty())
		return;
	const bool uses_hip = plan.hip_bytes > 0u || plan.first_gpu == GpuChoice::Hip ||
	                      plan.second_gpu == GpuChoice::Hip;
	if (uses_hip) {
		std::string hid;
		if (plan.first_gpu == GpuChoice::Hip && !plan.first_device_id.empty())
			hid = plan.first_device_id;
		else if (plan.second_gpu == GpuChoice::Hip && !plan.second_device_id.empty())
			hid = plan.second_device_id;
		else
			hid = resolve_default_external_device_id(hw, GpuChoice::Hip, m.device);
		if (const auto db = device_vram_budget_gb(device_configs, hid)) {
			if (m.hip_vram_budget_gb.has_value() && *m.hip_vram_budget_gb > 0.0)
				m.hip_vram_budget_gb = std::min(*m.hip_vram_budget_gb, *db);
			else
				m.hip_vram_budget_gb = *db;
		}
	}
	const bool uses_cuda = plan.cuda_bytes > 0u || plan.first_gpu == GpuChoice::Cuda ||
	                       plan.second_gpu == GpuChoice::Cuda;
	if (uses_cuda) {
		std::string cid;
		if (plan.first_gpu == GpuChoice::Cuda && !plan.first_device_id.empty())
			cid = plan.first_device_id;
		else if (plan.second_gpu == GpuChoice::Cuda && !plan.second_device_id.empty())
			cid = plan.second_device_id;
		else
			cid = resolve_default_external_device_id(hw, GpuChoice::Cuda, m.device);
		if (const auto db = device_vram_budget_gb(device_configs, cid)) {
			if (m.cuda_vram_budget_gb.has_value() && *m.cuda_vram_budget_gb > 0.0)
				m.cuda_vram_budget_gb = std::min(*m.cuda_vram_budget_gb, *db);
			else
				m.cuda_vram_budget_gb = *db;
		}
	}
}

struct EgpuCandidate {
	std::string id;
	GpuChoice kind = GpuChoice::Hip;
	uint64_t budget_bytes = 0u;
};

std::vector<EgpuCandidate>
collect_sorted_egpu_candidates(const RouterModelConfig &m, AutoPolicy router_policy,
                               const std::vector<EgpuCandidate> &online_egpus,
                               const std::map<std::string, uint64_t> &used_by_dev)
{
	const AutoPolicy eff_pol = m.auto_policy.value_or(router_policy);
	if (!m.mode_auto &&
	    (m.mode == FitExecMode::SingleMetal || m.mode == FitExecMode::SingleCpu)) {
		return {};
	}
	if (m.mode_auto && eff_pol == AutoPolicy::MetalOnly)
		return {};

	bool allow_hip = true;
	bool allow_cuda = true;
	if (!m.mode_auto) {
		if (m.mode == FitExecMode::SingleHip) {
			allow_cuda = false;
		} else if (m.mode == FitExecMode::SingleCuda) {
			allow_hip = false;
		} else if (m.mode == FitExecMode::LayerSplit ||
		           m.mode == FitExecMode::ExpertSplit) {
			const GpuChoice g1 = m.first_gpu.value_or(m.mode == FitExecMode::ExpertSplit
			                                                  ? GpuChoice::Metal
			                                                  : GpuChoice::Hip);
			const GpuChoice g2 = m.second_gpu.value_or(
				m.mode == FitExecMode::ExpertSplit ? GpuChoice::Hip
								   : GpuChoice::Metal);
			allow_hip = (g1 == GpuChoice::Hip || g2 == GpuChoice::Hip);
			allow_cuda = (g1 == GpuChoice::Cuda || g2 == GpuChoice::Cuda);
		} else if (m.mode == FitExecMode::PrefillDecode ||
		           m.mode == FitExecMode::PrefillAccel) {
			const GpuChoice g1 = m.prefill_gpu.value_or(GpuChoice::Hip);
			const GpuChoice g2 = m.decode_gpu.value_or(GpuChoice::Metal);
			allow_hip = (g1 == GpuChoice::Hip || g2 == GpuChoice::Hip);
			allow_cuda = (g1 == GpuChoice::Cuda || g2 == GpuChoice::Cuda);
		}
	}

	std::vector<EgpuCandidate> cands;
	for (const auto &g : online_egpus) {
		if (g.kind == GpuChoice::Hip && !allow_hip)
			continue;
		if (g.kind == GpuChoice::Cuda && !allow_cuda)
			continue;
		cands.push_back(g);
	}
	if (cands.size() <= 1u)
		return cands;

	GpuChoice pref_kind = (eff_pol == AutoPolicy::CudaFirst) ? GpuChoice::Cuda : GpuChoice::Hip;
	if (!allow_hip && allow_cuda)
		pref_kind = GpuChoice::Cuda;
	else if (allow_hip && !allow_cuda)
		pref_kind = GpuChoice::Hip;

	std::stable_sort(cands.begin(), cands.end(),
	                 [&](const EgpuCandidate &a, const EgpuCandidate &b) {
				 const bool ap = (a.kind == pref_kind);
				 const bool bp = (b.kind == pref_kind);
				 if (ap != bp)
					 return ap;
				 const uint64_t free_a =
					 sat_sub(a.budget_bytes, map_get_u64(used_by_dev, a.id));
				 const uint64_t free_b =
					 sat_sub(b.budget_bytes, map_get_u64(used_by_dev, b.id));
				 if (free_a != free_b)
					 return free_a > free_b;
				 return a.id < b.id;
			 });
	return cands;
}

/*
 * Plan placement and, when the caller did not pin a positive `--prefill-chunk`, resolve the
 * effective runtime auto-chunk (including per-model calibration overrides) within the pool's
 * available headroom so the reserved VRAM matches what `build_child_serve_args` launches.
 */
FitPlan plan_router_model_fit(const ModelFootprint &fp, const HardwareProfile &hw,
                              const FitRequest &req, const std::string &model_path,
                              uint64_t base_model_weight_bytes,
                              const CalibrationProfile *cal_profile,
                              const CalibrationMatchResult *cal_match,
                              uint32_t prefill_chunk_auto_cap = 0u)
{
	FitPlan plan = plan_model_fit(fp, hw, req);
	if (!plan.fits || req.prefill_chunk > 0u)
		return plan;

	const GpuChoice dev = fit_auto_prefill_chunk_device(plan.chosen_mode, plan.first_gpu);
	if (dev == GpuChoice::Cpu)
		return plan;

	CalibratedEngineOverrides model_cal{};
	if (cal_profile && cal_match) {
		const uint64_t key_weight_bytes = (base_model_weight_bytes > 0u)
		                                          ? base_model_weight_bytes
		                                          : fp.total_weight_bytes;
		const std::string mkey =
			make_calibration_model_key(fp.arch, fp.weight_format_label, fp.n_layers,
		                                   fp.d_model, key_weight_bytes, model_path);
		model_cal = resolve_calibrated_overrides(*cal_profile, *cal_match, mkey,
		                                         CalibrationExplicitFlags{});
	}
	const uint32_t device_ceiling =
		fit_auto_prefill_chunk_ceiling(dev, fp.n_experts, model_cal);
	const uint32_t ceiling =
		(prefill_chunk_auto_cap > 0u)
			? std::min<uint32_t>(device_ceiling, prefill_chunk_auto_cap)
			: device_ceiling;
	if (ceiling <= kDefaultPrefillChunk || !fp.has_state_cfg) {
		/* Pin the priced default so child-side per-model calibration or heuristics cannot
		 * promote past the pool's reservation. */
		plan.resolved_prefill_chunk = kDefaultPrefillChunk;
		return plan;
	}

	auto bytes_for_dev = [dev](const FitPlan &p) -> uint64_t {
		if (dev == GpuChoice::Hip)
			return p.hip_bytes;
		if (dev == GpuChoice::Cuda)
			return p.cuda_bytes;
		return p.metal_bytes;
	};
	const uint64_t base_bytes = bytes_for_dev(plan);
	const uint64_t dev_budget = (dev == GpuChoice::Hip)
	                                    ? plan.hip_budget_bytes
	                                    : ((dev == GpuChoice::Cuda) ? plan.cuda_budget_bytes
	                                                                : plan.metal_budget_bytes);
	const uint64_t dev_locked = (dev == GpuChoice::Hip)
	                                    ? req.hip_locked_bytes
	                                    : ((dev == GpuChoice::Cuda) ? req.cuda_locked_bytes
	                                                                : req.metal_locked_bytes);
	const uint64_t avail_dev = (dev_budget > dev_locked) ? (dev_budget - dev_locked) : 0u;
	const uint64_t headroom = (avail_dev > base_bytes) ? (avail_dev - base_bytes) : 0u;

	uint32_t best_chunk = kDefaultPrefillChunk;
	FitPlan best_plan = plan;
	for (uint32_t cand = kDefaultPrefillChunk * 2u; cand <= ceiling; cand *= 2u) {
		FitRequest r_cand = req;
		r_cand.prefill_chunk = cand;
		r_cand.mode_explicit = true;
		r_cand.explicit_mode = plan.chosen_mode;
		r_cand.has_first_gpu = true;
		r_cand.first_gpu = plan.first_gpu;
		r_cand.has_second_gpu = true;
		r_cand.second_gpu = plan.second_gpu;
		r_cand.split_layer = plan.split_layer;
		r_cand.expert_ratio = plan.expert_ratio;
		r_cand.requested_context_len = plan.resolved_context_len;
		if (plan.moe_cache_enabled && plan.moe_cache_slots > 0u)
			r_cand.moe_cache_slots = plan.moe_cache_slots;

		FitPlan cand_plan = plan_model_fit(fp, hw, r_cand);
		if (!cand_plan.fits || cand_plan.moe_cache_enabled != plan.moe_cache_enabled ||
		    (plan.moe_cache_enabled && cand_plan.moe_cache_slots < plan.moe_cache_slots)) {
			break;
		}
		const uint64_t cand_bytes = bytes_for_dev(cand_plan);
		const uint64_t delta = (cand_bytes > base_bytes) ? (cand_bytes - base_bytes) : 0u;
		if (cand_bytes > avail_dev || delta > headroom / 4u)
			break;
		best_chunk = cand;
		best_plan = std::move(cand_plan);
		best_plan.resolved_pd_min_prompt_tokens = plan.resolved_pd_min_prompt_tokens;
		if (cand > ceiling / 2u)
			break;
	}
	best_plan.resolved_prefill_chunk = best_chunk;
	return best_plan;
}

/* The planner input for one model: pinned reservations are locked so placement works around them. */
FitRequest make_fit_request(const RouterModelConfig &m, const ModelFootprint &fp,
                            AutoPolicy router_policy, uint64_t locked_metal, uint64_t locked_hip,
                            bool spec_draft_sized = false, uint64_t spec_draft_fixed_bytes = 0u,
                            uint64_t spec_draft_kv_bytes = 0u,
                            float calibrated_hip_split_ratio = 0.0f,
                            const FitCalibrationHint &cal_hint = FitCalibrationHint{},
                            bool router_auto_disagg = false, uint32_t spec_verify_rows = 0u,
                            bool spec_draft_kv_paged = false, uint64_t locked_cuda = 0u,
                            const std::string &preferred_dev = {})
{
	FitRequest r;
	r.calibrated_hip_split_ratio = calibrated_hip_split_ratio;
	r.calibration = cal_hint;
	bool is_aux_role = m.role == RouterModelRole::Auto && fp.task != ModelTask::Generation;
	if (m.role == RouterModelRole::Embed || m.role == RouterModelRole::Rerank)
		is_aux_role = true;
	if (m.role == RouterModelRole::Stt || m.role == RouterModelRole::Tts)
		is_aux_role = true;
	AutoPolicy eff_policy = router_policy;
	if (m.auto_policy.has_value()) {
		eff_policy = *m.auto_policy;
	} else if (m.mode_auto && (router_policy == AutoPolicy::HipFirst ||
	                           router_policy == AutoPolicy::PrefillFirst ||
	                           router_policy == AutoPolicy::CudaFirst)) {
		if (is_aux_role)
			eff_policy = AutoPolicy::MetalFirst;
	}
	r.policy = eff_policy;
	r.allow_auto_disagg = m.auto_disagg.has_value()
	                              ? *m.auto_disagg
	                              : (is_aux_role ? false : router_auto_disagg);
	r.mode_explicit         = !m.mode_auto;
	r.explicit_mode         = m.mode;
	r.requested_context_len = m.context_len;
	const RouterEffectiveExtraOverrides eff = resolve_router_extra_overrides(m);
	r.prefill_chunk = (eff.prefill_chunk > 0u)
	                          ? eff.prefill_chunk
	                          : ((eff.prefill_chunk_auto_cap > 0u &&
	                              eff.prefill_chunk_auto_cap < kDefaultPrefillChunk)
	                                     ? eff.prefill_chunk_auto_cap
	                                     : 0u);
	r.max_batch_size        = m.max_batch_size.value_or(4u);
	r.matmul_path = eff.matmul_path;
	r.kv_type_k             = m.kv_type_k.value_or(KvCacheType::F16);
	r.kv_type_v             = m.kv_type_v.value_or(KvCacheType::F16);
	parse_router_kv_pool_options(m, r.kv_pool_tokens, r.kv_pool_grow);
	r.hip_vram_budget_gb    = static_cast<float>(m.hip_vram_budget_gb.value_or(0.0));
	r.cuda_vram_budget_gb = static_cast<float>(m.cuda_vram_budget_gb.value_or(0.0));
	r.metal_vram_budget_gb  = static_cast<float>(m.metal_vram_budget_gb.value_or(0.0));
	r.moe_cache_gb = static_cast<float>(m.moe_cache_gb.value_or(0.0));
	r.moe_cache_slots = m.moe_cache_slots.value_or(0u);
	if (m.moe_cold_tier == "gpu-stream")
		r.moe_cold_tier = MoeColdTier::GpuStream;
	else if (m.moe_cold_tier == "cpu")
		r.moe_cold_tier = MoeColdTier::Cpu;
	else
		r.moe_cold_tier = MoeColdTier::Auto;
	r.metal_locked_bytes = locked_metal;
	r.hip_locked_bytes = locked_hip;
	r.cuda_locked_bytes = locked_cuda;
	r.preferred_device_id = !preferred_dev.empty() ? preferred_dev : m.device;
	if (!m.vision_gpu.empty())
		parse_vision_gpu(m.vision_gpu, r.vision_gpu);
	/* Explicit split settings: budget exactly the layout the child is launched with (the planner
	 * honors them only in explicit modes; the other dual-GPU modes keep their own GPU options). */
	if (!m.mode_auto && (m.mode == FitExecMode::LayerSplit || m.mode == FitExecMode::ExpertSplit)) {
		r.has_first_gpu  = m.first_gpu.has_value();
		r.first_gpu      = m.first_gpu.value_or(r.first_gpu);
		r.has_second_gpu = m.second_gpu.has_value();
		r.second_gpu     = m.second_gpu.value_or(r.second_gpu);
		r.split_layer    = m.split_layer.value_or(0u);
		r.expert_ratio   = static_cast<float>(m.expert_ratio.value_or(0.0));
	} else if (!m.mode_auto &&
	           (m.mode == FitExecMode::PrefillDecode || m.mode == FitExecMode::PrefillAccel)) {
		r.has_first_gpu = m.prefill_gpu.has_value();
		r.first_gpu = m.prefill_gpu.value_or(r.first_gpu);
		r.has_second_gpu = m.decode_gpu.has_value();
		r.second_gpu = m.decode_gpu.value_or(r.second_gpu);
		if (m.mode == FitExecMode::PrefillAccel)
			r.split_layer = m.split_layer.value_or(0u);
	} else if (!m.mode_auto && m.mode == FitExecMode::Speculative) {
		r.has_first_gpu = true;
		r.first_gpu = eff.has_target ? eff.target_gpu : GpuChoice::Metal;
		r.has_second_gpu = true;
		r.second_gpu = eff.has_draft ? eff.draft_gpu : GpuChoice::Hip;
		r.spec_draft_sized = spec_draft_sized;
		r.spec_draft_kv_paged = spec_draft_kv_paged;
		r.spec_draft_fixed_bytes = spec_draft_fixed_bytes;
		r.spec_draft_kv_bytes_per_token = spec_draft_kv_bytes;
		if (spec_verify_rows > 0u) {
			r.spec_verify_rows = spec_verify_rows;
		} else {
			EngineOptions eo{};
			if (!m.draft_mode.empty())
				(void)parse_draft_mode_name(m.draft_mode, eo.draft_mode);
			else if (!m.dflash2_model_path.empty())
				eo.draft_mode = DraftMode::DFlash2;
			else if (!m.eagle3_model_path.empty())
				eo.draft_mode = DraftMode::Eagle3;
			else if (!m.mtp_model_path.empty())
				eo.draft_mode = DraftMode::Mtp;
			if (eff.has_draft_tokens) {
				eo.draft_tokens = eff.draft_tokens;
				eo.draft_tokens_explicit = true;
			} else if (eo.draft_mode == DraftMode::Ngram) {
				eo.draft_tokens = 8u;
			}
			eo.hybrid_draft.enable_prompt_copy = eff.prompt_copy;
			r.spec_verify_rows = spec_max_verify_rows(eo);
		}
	}
	return r;
}

/* Pinned models in planning order: explicit placements first (they have no alternatives), then auto. */
std::vector<const RouterModelConfig *> pinned_in_plan_order(const RouterConfig &cfg)
{
	std::vector<const RouterModelConfig *> out;
	for (const auto &m : cfg.models) {
		if (m.pin)
			out.push_back(&m);
	}
	std::stable_sort(out.begin(), out.end(), [](const RouterModelConfig *a, const RouterModelConfig *b) {
		return (a->mode_auto ? 1 : 0) < (b->mode_auto ? 1 : 0);
	});
	return out;
}

int64_t steady_now_ms()
{
	return std::chrono::duration_cast<std::chrono::milliseconds>(
		       std::chrono::steady_clock::now().time_since_epoch())
		.count();
}

} /* namespace */

const char *slot_state_name(SlotState s)
{
	switch (s) {
	case SlotState::Unloaded:  return "unloaded";
	case SlotState::Loading:   return "loading";
	case SlotState::Ready:     return "ready";
	case SlotState::Unloading: return "unloading";
	}
	return "unloaded";
}

const char *acquire_error_name(AcquireError e)
{
	switch (e) {
	case AcquireError::Ok:            return "ok";
	case AcquireError::NotFound:      return "model_not_found";
	case AcquireError::ModelTooLarge: return "model_too_large";
	case AcquireError::Busy:          return "models_busy";
	case AcquireError::LoadFailed:    return "model_server_failed";
	case AcquireError::ShuttingDown:  return "shutting_down";
	case AcquireError::DeviceOffline:
		return "device_offline";
	}
	return "model_server_failed";
}

/* ---- SlotLease ------------------------------------------------------------------------------ */

SlotLease::SlotLease(DevicePoolManager *pool, std::string model_id, uint16_t port, pid_t pid, std::string token,
		     uint64_t generation)
    : pool_(pool), model_id_(std::move(model_id)), port_(port), pid_(pid), child_token_(std::move(token)),
      generation_(generation)
{
}

SlotLease::SlotLease(SlotLease &&other) noexcept
    : pool_(other.pool_), model_id_(std::move(other.model_id_)), port_(other.port_), pid_(other.pid_),
      child_token_(std::move(other.child_token_)), generation_(other.generation_)
{
	other.pool_ = nullptr;
}

SlotLease &SlotLease::operator=(SlotLease &&other) noexcept
{
	if (this != &other) {
		release();
		pool_        = other.pool_;
		model_id_    = std::move(other.model_id_);
		port_        = other.port_;
		pid_         = other.pid_;
		child_token_ = std::move(other.child_token_);
		generation_  = other.generation_;
		other.pool_  = nullptr;
	}
	return *this;
}

void SlotLease::release()
{
	if (!pool_)
		return;
	DevicePoolManager *pool = pool_;
	pool_                   = nullptr;
	pool->release_lease(model_id_, generation_);
}

/* ---- DevicePoolManager ----------------------------------------------------------------------- */

struct DevicePoolManager::DeviceState {
	std::string id;
	GpuChoice kind = GpuChoice::Metal;
	uint32_t device_index = 0u;
	std::string name;
	std::string socket_path;
	bool online = true;
	bool enabled = true;
	uint32_t consecutive_failures = 0u;
	uint64_t budget_bytes = 0u;
	std::optional<double> vram_budget_gb;
};

struct DevicePoolManager::Slot {
	RouterModelConfig cfg;
	SlotState         state          = SlotState::Unloaded;
	bool              removed        = false; /* dropped from the config; stopped once idle, then erased */
	uint64_t          gen            = 0u;    /* fresh next_lease_gen_ per child change; guards stale leases */
	uint32_t          active         = 0u;    /* live leases (a loading slot counts its requester) */
	int64_t           last_used_ms   = 0;
	std::optional<int64_t> keep_alive_override_ms; /* per-request keep_alive; reset when the child goes away */
	uint64_t          metal_reserved = 0u;
	uint64_t          hip_reserved   = 0u;
	uint64_t cuda_reserved = 0u;
	std::map<std::string, uint64_t> reserved_bytes;
	uint16_t          port           = 0u;
	pid_t             pid            = 0;
	std::string       token;
	FitPlan           plan;
	bool              plan_valid       = false;
	ModelFootprint    footprint;
	uint64_t base_model_weight_bytes =
		0u; /* pre-LoRA checkpoint weight bytes for calibration key */
	std::string resolved_weights;
	uint64_t inspected_pinned_metal = 0u;
	uint64_t inspected_pinned_hip = 0u;
	uint64_t inspected_pinned_cuda = 0u;
	bool spec_draft_sized = false;
	bool spec_draft_kv_paged = false;
	uint64_t spec_draft_fixed_bytes = 0u;
	uint64_t spec_draft_kv_bytes = 0u;
	uint32_t spec_verify_rows = 0u;
	bool              footprint_valid  = false;
	bool              inspecting       = false;
	uint64_t          footprint_epoch  = 0u; /* bumped when the config makes a cached footprint stale */
	bool              has_load_failure = false;
	uint64_t          load_failed_gen  = 0u;
	std::string       last_error;
	std::string failed_over_from_device;

	void set_reservations(const FitPlan &p, const HardwareProfile &hw)
	{
		reserved_bytes = plan_reserved_by_device(p, &hw, cfg.device);
		metal_reserved = map_get_u64(reserved_bytes, "metal");
		hip_reserved = map_sum_prefix_u64(reserved_bytes, "hip:");
		cuda_reserved = map_sum_prefix_u64(reserved_bytes, "cuda:");
	}
	void clear_reservations()
	{
		reserved_bytes.clear();
		metal_reserved = 0u;
		hip_reserved = 0u;
		cuda_reserved = 0u;
	}
};

struct DevicePoolManager::Victim {
	Slot *slot = nullptr;
	pid_t pid  = 0;
};

DevicePoolManager::DevicePoolManager(ChildProcessOps ops) : ops_(std::move(ops))
{
	if (!ops_.now_ms)
		ops_.now_ms = steady_now_ms;
	if (!ops_.is_alive)
		ops_.is_alive = [](pid_t) { return true; };
}

DevicePoolManager::~DevicePoolManager() { shutdown_all(); }

DevicePoolManager::Slot *DevicePoolManager::find_locked(const std::string &id) const
{
	auto it = by_id_.find(id);
	return it == by_id_.end() ? nullptr : it->second;
}

void DevicePoolManager::used_by_device_locked(std::map<std::string, uint64_t> &by_dev,
                                              uint32_t &loaded) const
{
	by_dev.clear();
	loaded = 0u;
	for (const auto &s : slots_) {
		if (s->state == SlotState::Unloaded)
			continue;
		for (const auto &kv : s->reserved_bytes) {
			if (kv.second > 0u)
				by_dev[kv.first] += kv.second;
		}
		++loaded;
	}
}

void DevicePoolManager::pinned_by_device_locked(std::map<std::string, uint64_t> &by_dev) const
{
	by_dev.clear();
	for (const auto &s : slots_) {
		if (s->cfg.pin && (s->state == SlotState::Loading || s->state == SlotState::Ready)) {
			for (const auto &kv : s->reserved_bytes) {
				if (kv.second > 0u)
					by_dev[kv.first] += kv.second;
			}
		}
	}
}

void DevicePoolManager::rebuild_device_ledger_locked(const HardwareProfile &hw)
{
	HardwareProfile norm = hw;
	filter_hardware_for_device_configs(norm, device_configs_);
	enforce_single_egpu_gate(norm, policy_, experimental_multi_egpu_);
	hw_ = norm;

	std::map<std::string, DeviceState> next;
	{
		DeviceState metal;
		metal.id = "metal";
		metal.kind = GpuChoice::Metal;
		metal.device_index = 0u;
		metal.name = "Apple Silicon Metal";
		metal.online = true;
		metal.enabled = true;
		metal.budget_bytes =
			fit_resolve_metal_budget_bytes(0.0f, hw_.metal_working_set_bytes);
		next["metal"] = std::move(metal);
	}
	for (const auto &dc : device_configs_) {
		DeviceState ds;
		ds.id = dc.id;
		ds.kind = dc.kind;
		uint32_t idx = 0u;
		GpuChoice dk = dc.kind;
		(void)parse_canonical_device_id(dc.id, dk, idx);
		ds.device_index = idx;
		ds.socket_path = dc.socket;
		ds.vram_budget_gb = dc.vram_budget_gb;
		ds.enabled = dc.enabled;
		ds.online = false;
		next[ds.id] = std::move(ds);
	}
	for (const auto &g : hw_.external_gpus) {
		auto &ds = next[g.id];
		if (ds.id.empty()) {
			ds.id = g.id;
			ds.kind = g.kind;
			ds.device_index = g.device_index;
			ds.enabled = true;
		}
		ds.name = !g.name.empty() ? g.name
		                          : (g.kind == GpuChoice::Cuda ? "CUDA GPU" : "AMD R9700");
		if (ds.socket_path.empty())
			ds.socket_path = g.socket_path;
		ds.online = ds.enabled && g.online;
		if (ds.online) {
			const float req_gb = static_cast<float>(ds.vram_budget_gb.value_or(0.0));
			ds.budget_bytes =
				(g.kind == GpuChoice::Cuda)
					? fit_resolve_cuda_usable_bytes(req_gb, g.vram_total_bytes)
					: fit_resolve_hip_usable_bytes(req_gb, g.vram_total_bytes);
		} else {
			ds.budget_bytes = 0u;
		}
	}
	devices_ = std::move(next);
}

FitRequest DevicePoolManager::make_fit_request_locked(const Slot &slot,
                                                      const std::string &target_dev_override) const
{
	std::map<std::string, uint64_t> pinned;
	pinned_by_device_locked(pinned);
	const std::string eff_dev =
		!target_dev_override.empty() ? target_dev_override : slot.cfg.device;
	const uint64_t pinned_metal = map_get_u64(pinned, "metal");
	const std::string hip_dev =
		resolve_default_external_device_id(hw_, GpuChoice::Hip, eff_dev);
	const std::string cuda_dev =
		resolve_default_external_device_id(hw_, GpuChoice::Cuda, eff_dev);
	const uint64_t pinned_hip = map_get_u64(pinned, hip_dev);
	const uint64_t pinned_cuda = map_get_u64(pinned, cuda_dev);
	FitRequest req = make_fit_request(
		slot.cfg, slot.footprint, policy_, pinned_metal, pinned_hip, slot.spec_draft_sized,
		slot.spec_draft_fixed_bytes, slot.spec_draft_kv_bytes, calibrated_hip_split_ratio_,
		calibrated_fit_hint_, auto_disagg_, slot.spec_verify_rows, slot.spec_draft_kv_paged,
		pinned_cuda, eff_dev);
	apply_device_vram_budgets(req, hw_, device_configs_, eff_dev);
	return req;
}

FitPlan DevicePoolManager::plan_slot_locked(const Slot &slot) const
{
	const CalibrationProfile *cprof =
		has_calibration_profile_ ? &calibration_profile_ : nullptr;
	const CalibrationMatchResult *cmatch =
		has_calibration_profile_ ? &calibration_match_ : nullptr;
	const uint32_t auto_cap = resolve_router_extra_overrides(slot.cfg).prefill_chunk_auto_cap;
	auto plan_for = [&](const std::string &target_dev) -> FitPlan {
		return plan_router_model_fit(
			slot.footprint, hw_, make_fit_request_locked(slot, target_dev),
			slot.cfg.model_path, slot.base_model_weight_bytes, cprof, cmatch, auto_cap);
	};

	/* Explicit device target or single-eGPU mode: plan directly. */
	if (!slot.cfg.device.empty() || !experimental_multi_egpu_)
		return plan_for({});

	/* Multi-eGPU enabled without explicit device: prefer policy-preferred kind first, then
	 * spread across same-kind online external GPUs by largest unreserved headroom. */
	std::map<std::string, uint64_t> used;
	uint32_t loaded = 0u;
	used_by_device_locked(used, loaded);

	std::vector<EgpuCandidate> online_egpus;
	for (const auto &kv : devices_) {
		const DeviceState &ds = kv.second;
		if (ds.kind == GpuChoice::Metal || !ds.online || !ds.enabled)
			continue;
		online_egpus.push_back({ds.id, ds.kind, ds.budget_bytes});
	}
	const std::vector<EgpuCandidate> cands =
		collect_sorted_egpu_candidates(slot.cfg, policy_, online_egpus, used);
	if (cands.size() <= 1u)
		return plan_for({});

	/* Try each candidate that can fit without evicting first; else fall back to highest-priority fit. */
	FitPlan fallback;
	bool have_fallback = false;
	for (const EgpuCandidate &cand : cands) {
		FitPlan p = plan_for(cand.id);
		if (!p.fits)
			continue;
		if (!have_fallback) {
			fallback = p;
			have_fallback = true;
		}
		const auto res = plan_reserved_by_device(p, &hw_, cand.id);
		bool fits_free = true;
		for (const auto &rkv : res) {
			const uint64_t b = plan_budget_for_device(p, rkv.first);
			if (map_get_u64(used, rkv.first) + rkv.second > b) {
				fits_free = false;
				break;
			}
		}
		if (fits_free)
			return p;
	}
	if (have_fallback)
		return fallback;
	return plan_for({});
}

uint32_t DevicePoolManager::idle_ttl_locked(const Slot &slot) const
{
	return slot.cfg.idle_ttl_sec.value_or(default_idle_ttl_sec_);
}

/* Ready -> Unloading. The child's memory stays reserved until reap_locked() finishes the stop. */
DevicePoolManager::Victim DevicePoolManager::begin_unload_locked(Slot &slot)
{
	Victim v;
	v.slot     = &slot;
	v.pid      = slot.pid;
	slot.state = SlotState::Unloading;
	slot.gen   = ++next_lease_gen_; /* outstanding leases belong to the dying child */
	slot.active = 0u;
	slot.keep_alive_override_ms.reset();
	return v;
}

/* Stops every victim without holding the mutex, then marks them Unloaded and wakes waiters. */
void DevicePoolManager::reap_locked(std::unique_lock<std::mutex> &lk, const std::vector<Victim> &victims)
{
	if (victims.empty())
		return;
	lk.unlock();
	for (const Victim &v : victims) {
		if (v.pid > 0)
			ops_.stop_and_reap(v.pid);
	}
	lk.lock();
	for (const Victim &v : victims) {
		Slot &s = *v.slot;
		s.state = SlotState::Unloaded;
		s.clear_reservations();
		s.pid = 0;
		s.port = 0u;
		s.token.clear();
		s.active = 0u;
	}
	cv_.notify_all();
}

void DevicePoolManager::erase_drained_locked()
{
	for (auto it = slots_.begin(); it != slots_.end();) {
		Slot &s = **it;
		if (s.removed && s.state == SlotState::Unloaded && !s.inspecting) {
			by_id_.erase(s.cfg.id);
			it = slots_.erase(it);
		} else {
			++it;
		}
	}
}

void DevicePoolManager::apply_config_locked(const RouterConfig &cfg, const HardwareProfile &hw)
{
	++config_gen_;
	policy_ = cfg.auto_policy;
	auto_disagg_ = cfg.auto_disagg;
	experimental_multi_egpu_ = cfg.experimental_multi_egpu;
	device_configs_ = cfg.devices;
	max_loaded_ = cfg.max_loaded;
	default_idle_ttl_sec_ = cfg.idle_ttl_sec;
	egpu_health_interval_sec_ = cfg.egpu_health_interval_sec;
	rebuild_device_ledger_locked(hw);
	const RouterCalibratedFitHints cal_hints = resolve_router_calibrated_hints(cfg, hw_);
	calibrated_hip_split_ratio_ = cal_hints.hip_split_ratio;
	calibrated_fit_hint_ = cal_hints.fit_hint;
	has_calibration_profile_ = cal_hints.has_profile;
	calibration_profile_ = cal_hints.profile;
	calibration_match_ = cal_hints.match;
	if (ops_.update_calibration_options)
		ops_.update_calibration_options(cfg.calibration_path, cfg.no_calibration);
	if (ops_.update_device_config)
		ops_.update_device_config(cfg.devices, cfg.auto_policy,
		                          cfg.experimental_multi_egpu);

	std::vector<std::unique_ptr<Slot>> next;
	next.reserve(cfg.models.size() + slots_.size());
	for (const RouterModelConfig &m : cfg.models) {
		std::unique_ptr<Slot> slot;
		auto                  it = by_id_.find(m.id);
		if (it != by_id_.end()) {
			auto pos = std::find_if(slots_.begin(), slots_.end(),
						[&](const std::unique_ptr<Slot> &p) { return p.get() == it->second; });
			slot = std::move(*pos);
			const RouterModelConfig &old = slot->cfg;
			if (old.model_path != m.model_path || old.kv_type_k != m.kv_type_k ||
			    old.kv_type_v != m.kv_type_v || old.weights != m.weights ||
			    old.loras != m.loras || old.mmproj_path != m.mmproj_path ||
			    old.vision_gpu != m.vision_gpu ||
			    old.dflash2_model_path != m.dflash2_model_path ||
			    old.eagle3_model_path != m.eagle3_model_path ||
			    old.draft_model_path != m.draft_model_path ||
			    old.mtp_model_path != m.mtp_model_path ||
			    old.first_gpu != m.first_gpu || old.second_gpu != m.second_gpu ||
			    old.matmul_path != m.matmul_path || old.draft_mode != m.draft_mode ||
			    old.draft_tokens != m.draft_tokens ||
			    old.context_len != m.context_len || old.extra_args != m.extra_args ||
			    m.weights == "auto") {
				slot->footprint_valid = false;
				slot->spec_draft_sized = false;
				slot->spec_draft_kv_paged = false;
				slot->spec_draft_fixed_bytes = 0u;
				slot->spec_draft_kv_bytes = 0u;
				slot->spec_verify_rows = 0u;
				slot->resolved_weights.clear();
				slot->inspected_pinned_metal = 0u;
				slot->inspected_pinned_hip = 0u;
				slot->inspected_pinned_cuda = 0u;
				++slot->footprint_epoch;
			}
			slot->cfg     = m;
			slot->removed = false;
			slot->failed_over_from_device.clear();
		} else {
			slot      = std::make_unique<Slot>();
			slot->cfg = m;
		}
		next.push_back(std::move(slot));
	}
	for (auto &leftover : slots_) { /* dropped from the config: drain, then erase */
		if (leftover) {
			leftover->removed = true;
			next.push_back(std::move(leftover));
		}
	}
	slots_ = std::move(next);
	by_id_.clear();
	for (auto &s : slots_)
		by_id_[s->cfg.id] = s.get();
}

/* A pinned model's memory: live (already resident) or planned while pins are validated. */
struct DevicePoolManager::PinReservation {
	std::string id;
	std::map<std::string, uint64_t> by_dev;
};

/* Pinned models of `cfg` that are resident right now: they keep their live reservations. */
std::vector<DevicePoolManager::PinReservation> DevicePoolManager::live_pins_locked(const RouterConfig &cfg) const
{
	std::vector<PinReservation> live;
	for (const RouterModelConfig &m : cfg.models) {
		const Slot *s = m.pin ? find_locked(m.id) : nullptr;
		if (s && (s->state == SlotState::Loading || s->state == SlotState::Ready))
			live.push_back({m.id, s->reserved_bytes});
	}
	return live;
}

/*
 * Plan the pinned models one after another against the hardware (explicit placements first) and
 * explain exactly which device overflows when they cannot all be resident. Pins in `live` are
 * resident already: they hold their live reservations, whatever a fresh plan would pick, and the
 * other pins are planned around them.
 */
int DevicePoolManager::validate_pins(const RouterConfig &cfg, const HardwareProfile &hw,
				     const std::vector<PinReservation> &live, std::string *err) const
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	const auto pinned = pinned_in_plan_order(cfg);
	if (pinned.empty())
		return 0;
	if (cfg.max_loaded > 0u && pinned.size() > cfg.max_loaded) {
		std::string names;
		for (const auto *m : pinned)
			names += (names.empty() ? "" : ", ") + m->id;
		return fail(-ENOMEM, std::to_string(pinned.size()) + " pinned models exceed max_loaded (" +
					     std::to_string(cfg.max_loaded) + "): " + names);
	}

	HardwareProfile hw_norm = hw;
	filter_hardware_for_device_configs(hw_norm, cfg.devices);
	enforce_single_egpu_gate(hw_norm, cfg.auto_policy, cfg.experimental_multi_egpu);

	std::vector<EgpuCandidate> online_egpus;
	for (const auto &g : hw_norm.external_gpus) {
		if (!g.online || g.id.empty())
			continue;
		const auto db = device_vram_budget_gb(cfg.devices, g.id);
		const float req_gb = static_cast<float>(db.value_or(0.0));
		const uint64_t budget =
			(g.kind == GpuChoice::Cuda)
				? fit_resolve_cuda_usable_bytes(req_gb, g.vram_total_bytes)
				: fit_resolve_hip_usable_bytes(req_gb, g.vram_total_bytes);
		online_egpus.push_back({g.id, g.kind, budget});
	}

	std::vector<PinReservation> placed = live;
	std::map<std::string, uint64_t> locked_by_dev;
	for (const PinReservation &p : live) {
		for (const auto &kv : p.by_dev)
			locked_by_dev[kv.first] += kv.second;
	}
	const RouterCalibratedFitHints cal_hints = resolve_router_calibrated_hints(cfg, hw_norm);
	const float cal_split = cal_hints.hip_split_ratio;
	for (const RouterModelConfig *m : pinned) {
		if (std::any_of(live.begin(), live.end(), [&](const PinReservation &p) { return p.id == m->id; }))
			continue;
		if (m->pending_pull || m->model_path.empty())
			return fail(-ENOENT, "pinned model '" + m->id + "' is not cached yet (waiting for auto-pull)");
		const uint64_t locked_metal = map_get_u64(locked_by_dev, "metal");
		const std::string hip_key =
			resolve_default_external_device_id(hw_norm, GpuChoice::Hip, m->device);
		const std::string cuda_key =
			resolve_default_external_device_id(hw_norm, GpuChoice::Cuda, m->device);
		const uint64_t locked_hip = map_get_u64(locked_by_dev, hip_key);
		const uint64_t locked_cuda = map_get_u64(locked_by_dev, cuda_key);

		ModelFootprint fp;
		std::string    ierr;
		std::string resolved_w;
		int irc = 0;
		if (ops_.inspect_model_isq && !m->weights.empty() && m->weights != "none") {
			RouterModelConfig m_isq = *m;
			if (const auto db = device_vram_budget_gb(cfg.devices, hip_key)) {
				m_isq.hip_vram_budget_gb =
					(m_isq.hip_vram_budget_gb.has_value() &&
				         *m_isq.hip_vram_budget_gb > 0.0)
						? std::min(*m_isq.hip_vram_budget_gb, *db)
						: *db;
			}
			if (const auto db = device_vram_budget_gb(cfg.devices, cuda_key)) {
				m_isq.cuda_vram_budget_gb =
					(m_isq.cuda_vram_budget_gb.has_value() &&
				         *m_isq.cuda_vram_budget_gb > 0.0)
						? std::min(*m_isq.cuda_vram_budget_gb, *db)
						: *db;
			}
			irc = ops_.inspect_model_isq(m_isq, hw_norm, cfg.auto_policy, locked_metal,
			                             locked_hip, locked_cuda, fp, resolved_w,
			                             &ierr);
		} else {
			irc = ops_.inspect_model(
				m->model_path, m->kv_type_k.value_or(KvCacheType::F16),
				m->kv_type_v.value_or(KvCacheType::F16), fp, &ierr);
		}
		if (irc != 0)
			return fail(irc, "cannot inspect pinned model '" + m->id + "': " + ierr);
		apply_router_state_format(*m, fp);
		const uint64_t base_weight_bytes = fp.total_weight_bytes;
		if (m->vision_gpu != "disabled") {
			const int mrc = apply_mmproj_footprint(m->mmproj_path, fp, &ierr);
			if (mrc != 0)
				return fail(mrc, "cannot inspect mmproj of pinned model '" + m->id + "': " + ierr);
		}
		if (!m->loras.empty()) {
			const int lrc = apply_loras_footprint(m->loras, fp, &ierr);
			if (lrc != 0)
				return fail(lrc, "cannot inspect loras of pinned model '" + m->id +
				                         "': " + ierr);
		}
		bool d2_sized = false;
		bool d2_kv_paged = false;
		uint64_t d2_bytes = 0u;
		uint64_t d2_kv_bytes = 0u;
		uint32_t d2_verify_rows = 0u;
		const int drc = inspect_router_drafter(
			*m, m->kv_type_k.value_or(KvCacheType::F16),
			m->kv_type_v.value_or(KvCacheType::F16), ops_.inspect_model_isq != nullptr,
			d2_sized, d2_bytes, d2_kv_bytes, d2_kv_paged, &ierr, &d2_verify_rows);
		if (drc != 0)
			return fail(drc, "cannot inspect drafter of pinned model '" + m->id +
			                         "': " + ierr);

		const uint32_t auto_cap = resolve_router_extra_overrides(*m).prefill_chunk_auto_cap;
		const CalibrationProfile *cprof =
			cal_hints.has_profile ? &cal_hints.profile : nullptr;
		const CalibrationMatchResult *cmatch =
			cal_hints.has_profile ? &cal_hints.match : nullptr;
		auto make_pin_req = [&](const std::string &target_dev, bool zero_locked) {
			const std::string eff_dev = !target_dev.empty() ? target_dev : m->device;
			const std::string hk = resolve_default_external_device_id(
				hw_norm, GpuChoice::Hip, eff_dev);
			const std::string ck = resolve_default_external_device_id(
				hw_norm, GpuChoice::Cuda, eff_dev);
			const uint64_t lm = zero_locked ? 0u : map_get_u64(locked_by_dev, "metal");
			const uint64_t lh = zero_locked ? 0u : map_get_u64(locked_by_dev, hk);
			const uint64_t lc = zero_locked ? 0u : map_get_u64(locked_by_dev, ck);
			FitRequest req = make_fit_request(*m, fp, cfg.auto_policy, lm, lh, d2_sized,
			                                  d2_bytes, d2_kv_bytes, cal_split,
			                                  cal_hints.fit_hint, cfg.auto_disagg,
			                                  d2_verify_rows, d2_kv_paged, lc, eff_dev);
			apply_device_vram_budgets(req, hw_norm, cfg.devices, eff_dev);
			return req;
		};

		FitPlan plan;
		bool planned = false;
		if (m->device.empty() && cfg.experimental_multi_egpu) {
			const std::vector<EgpuCandidate> cands = collect_sorted_egpu_candidates(
				*m, cfg.auto_policy, online_egpus, locked_by_dev);
			if (cands.size() > 1u) {
				for (const EgpuCandidate &cand : cands) {
					FitPlan p = plan_router_model_fit(
						fp, hw_norm, make_pin_req(cand.id, false),
						m->model_path, base_weight_bytes, cprof, cmatch,
						auto_cap);
					if (!planned) {
						plan = p;
						planned = true;
					}
					if (p.fits) {
						plan = std::move(p);
						break;
					}
				}
			}
		}
		if (!planned) {
			plan = plan_router_model_fit(fp, hw_norm, make_pin_req({}, false),
			                             m->model_path, base_weight_bytes, cprof,
			                             cmatch, auto_cap);
		}
		if (plan.fits) {
			const auto res = plan_reserved_by_device(plan, &hw_norm, m->device);
			for (const auto &kv : res)
				locked_by_dev[kv.first] += kv.second;
			placed.push_back({m->id, res});
			continue;
		}

		/* Would it fit alone? That separates "too big for this machine" from "pins collide". */
		const FitPlan alone =
			plan_router_model_fit(fp, hw_norm, make_pin_req({}, true), m->model_path,
		                              base_weight_bytes, cprof, cmatch, auto_cap);
		if (!alone.fits) {
			return fail(-ENOMEM, "pinned model '" + m->id + "' cannot be placed on this hardware: " + alone.reason);
		}
		const auto alone_res = plan_reserved_by_device(alone, &hw_norm, m->device);
		std::vector<std::string> overflow;
		for (const auto &kv : alone_res) {
			const uint64_t b = plan_budget_for_device(alone, kv.first);
			const uint64_t tot = map_get_u64(locked_by_dev, kv.first) + kv.second;
			if (kv.second > 0u && tot > b) {
				const std::string label = (kv.first == "hip:0") ? "hip" : kv.first;
				overflow.push_back(label + ": pinned_bytes=" + std::to_string(tot) +
				                   " > budget_bytes=" + std::to_string(b));
			}
		}
		placed.push_back({m->id, alone_res});
		std::string msg = "pinned models do not fit: ";
		if (overflow.empty()) {
			msg += plan.reason;
		} else {
			for (size_t i = 0u; i < overflow.size(); ++i)
				msg += (i ? "; " : "") + overflow[i];
		}
		msg += " (pinned models: ";
		for (size_t i = 0u; i < placed.size(); ++i) {
			uint64_t tot = 0u;
			std::string devs;
			for (const auto &kv : placed[i].by_dev) {
				tot += kv.second;
				const std::string dn = (kv.first == "hip:0") ? "hip" : kv.first;
				devs += (devs.empty() ? "" : "+") + dn;
			}
			if (devs.empty())
				devs = "cpu";
			msg += (i ? ", " : "") + placed[i].id + "=" + std::to_string(tot) + " (" +
			       devs + ")";
		}
		msg += ")";
		return fail(-ENOMEM, msg);
	}
	return 0;
}

int DevicePoolManager::init(const RouterConfig &cfg, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	if (!ops_.spawn_and_wait_ready || !ops_.stop_and_reap || !ops_.probe_hardware || !ops_.inspect_model) {
		return fail(-EINVAL, "incomplete ChildProcessOps (spawn_and_wait_ready, stop_and_reap, probe_hardware and "
				     "inspect_model are required)");
	}
	{
		std::lock_guard<std::mutex> lk(mu_);
		if (shutting_down_)
			return fail(-EINVAL, "pool is shut down");
		if (initialized_)
			return fail(-EALREADY, "pool is already initialized");
	}
	std::set<std::string> ids;
	for (const auto &m : cfg.models) {
		if (!ids.insert(m.id).second)
			return fail(-EINVAL, "duplicate model id '" + m.id + "'");
	}

	HardwareProfile hw = ops_.probe_hardware_for_config
	                             ? ops_.probe_hardware_for_config(cfg.devices, cfg.auto_policy,
	                                                              cfg.experimental_multi_egpu)
	                             : ops_.probe_hardware();
	filter_hardware_for_device_configs(hw, cfg.devices);
	enforce_single_egpu_gate(hw, cfg.auto_policy, cfg.experimental_multi_egpu);
	if (int rc = validate_pins(cfg, hw, {}, err))
		return rc; /* nothing has been started */
	{
		std::lock_guard<std::mutex> lk(mu_);
		apply_config_locked(cfg, hw);
		initialized_ = true;
	}

	const uint64_t wait_ms = std::min<uint64_t>(static_cast<uint64_t>(cfg.load_wait_timeout_sec) * 1000u, UINT32_MAX);
	for (const RouterModelConfig *m : pinned_in_plan_order(cfg)) {
		AcquireResult r = acquire(m->id, static_cast<uint32_t>(wait_ms));
		if (r.ok())
			continue; /* the lease is dropped at once: pinned models stay resident without clients */
		const int rc = r.error == AcquireError::ModelTooLarge ? -ENOMEM : -EIO;
		std::unique_lock<std::mutex> lk(mu_);
		std::vector<Victim>          running;
		for (auto &s : slots_) {
			if (s->state == SlotState::Ready)
				running.push_back(begin_unload_locked(*s));
		}
		reap_locked(lk, running);
		slots_.clear();
		by_id_.clear();
		device_configs_.clear();
		devices_.clear();
		if (ops_.update_device_config)
			ops_.update_device_config({}, AutoPolicy::HipFirst, false);
		initialized_ = false;
		return fail(rc, "pinned model '" + m->id + "' failed to start: " + r.message);
	}
	return 0;
}

/*
 * Read the checkpoint header of `slot` with the mutex released; the caller made sure no other
 * thread is inspecting it. `inspecting` keeps erase_drained_locked() away from the slot meanwhile,
 * so it is still alive when the mutex is retaken.
 */
int DevicePoolManager::inspect_footprint_locked(std::unique_lock<std::mutex> &lk, Slot &slot, std::string *err)
{
	slot.inspecting = true;
	const RouterModelConfig m = slot.cfg;
	const HardwareProfile hw = hw_;
	const AutoPolicy pol = policy_;
	std::map<std::string, uint64_t> pinned_by_dev;
	pinned_by_device_locked(pinned_by_dev);
	const uint64_t pinned_metal = map_get_u64(pinned_by_dev, "metal");
	const std::string hip_dev =
		resolve_default_external_device_id(hw_, GpuChoice::Hip, m.device);
	const std::string cuda_dev =
		resolve_default_external_device_id(hw_, GpuChoice::Cuda, m.device);
	const uint64_t pinned_hip = map_get_u64(pinned_by_dev, hip_dev);
	const uint64_t pinned_cuda = map_get_u64(pinned_by_dev, cuda_dev);
	RouterModelConfig m_isq = m;
	if (const auto db = device_vram_budget_gb(device_configs_, hip_dev)) {
		m_isq.hip_vram_budget_gb =
			(m_isq.hip_vram_budget_gb.has_value() && *m_isq.hip_vram_budget_gb > 0.0)
				? std::min(*m_isq.hip_vram_budget_gb, *db)
				: *db;
	}
	if (const auto db = device_vram_budget_gb(device_configs_, cuda_dev)) {
		m_isq.cuda_vram_budget_gb =
			(m_isq.cuda_vram_budget_gb.has_value() && *m_isq.cuda_vram_budget_gb > 0.0)
				? std::min(*m_isq.cuda_vram_budget_gb, *db)
				: *db;
	}
	const KvCacheType kv_k = m.kv_type_k.value_or(KvCacheType::F16);
	const KvCacheType kv_v = m.kv_type_v.value_or(KvCacheType::F16);
	const uint64_t    epoch = slot.footprint_epoch;
	const std::string mmproj = m.vision_gpu == "disabled" ? std::string() : m.mmproj_path;
	lk.unlock();
	ModelFootprint fp;
	std::string    ierr;
	std::string resolved_w;
	int rc = 0;
	if (ops_.inspect_model_isq && !m.weights.empty() && m.weights != "none") {
		rc = ops_.inspect_model_isq(m_isq, hw, pol, pinned_metal, pinned_hip, pinned_cuda,
		                            fp, resolved_w, &ierr);
	} else {
		rc = ops_.inspect_model(m.model_path, kv_k, kv_v, fp, &ierr);
	}
	if (rc == 0)
		apply_router_state_format(m, fp);
	const uint64_t base_weight_bytes = fp.total_weight_bytes;
	if (rc == 0)
		rc = apply_mmproj_footprint(mmproj, fp, &ierr);
	if (rc == 0 && !m.loras.empty())
		rc = apply_loras_footprint(m.loras, fp, &ierr);
	bool d2_sized = false;
	bool d2_kv_paged = false;
	uint64_t d2_bytes = 0u;
	uint64_t d2_kv_bytes = 0u;
	uint32_t d2_verify_rows = 0u;
	if (rc == 0) {
		rc = inspect_router_drafter(m, kv_k, kv_v, ops_.inspect_model_isq != nullptr,
		                            d2_sized, d2_bytes, d2_kv_bytes, d2_kv_paged, &ierr,
		                            &d2_verify_rows);
	}
	lk.lock();
	slot.inspecting = false;
	if (rc == 0 && slot.footprint_epoch == epoch) {
		slot.footprint = std::move(fp);
		slot.base_model_weight_bytes = base_weight_bytes;
		slot.spec_draft_sized = d2_sized;
		slot.spec_draft_kv_paged = d2_kv_paged;
		slot.spec_draft_fixed_bytes = d2_bytes;
		slot.spec_draft_kv_bytes = d2_kv_bytes;
		slot.spec_verify_rows = d2_verify_rows;
		slot.resolved_weights = std::move(resolved_w);
		slot.inspected_pinned_metal = pinned_metal;
		slot.inspected_pinned_hip = pinned_hip;
		slot.inspected_pinned_cuda = pinned_cuda;
		slot.footprint_valid = true;
	}
	cv_.notify_all(); /* requests queued behind this inspection */
	if (rc != 0 && err) {
		*err = "cannot inspect model '" + slot.cfg.id + "': " +
		       (ierr.empty() ? std::string(std::strerror(-rc)) : ierr);
	}
	return rc;
}

AcquireResult DevicePoolManager::acquire(const std::string &model_id, uint32_t wait_timeout_ms)
{
	AcquireResult res;
	auto          fail = [&](AcquireError e, std::string msg) {
		res.error   = e;
		res.message = std::move(msg);
		return std::move(res);
	};

	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_timeout_ms);
	bool       timed_out      = false;
	bool       waited_on_load = false;
	uint64_t   waited_gen     = 0u;

	std::unique_lock<std::mutex> lk(mu_);
	for (;;) {
		if (shutting_down_)
			return fail(AcquireError::ShuttingDown, "router is shutting down");
		Slot *s = find_locked(model_id);
		if (!s || s->removed)
			return fail(AcquireError::NotFound, "unknown model '" + model_id + "'");

		if (s->state == SlotState::Ready) {
			if (!ops_.is_alive(
				    s->pid)) { /* it died while idle: reap it and probe eGPU if applicable */
				++crashes_total_;
				std::string crashed_egpu_id;
				for (const auto &rkv : s->reserved_bytes) {
					if (rkv.first != "metal" && rkv.second > 0u) {
						crashed_egpu_id = rkv.first;
						break;
					}
				}
				reap_locked(lk, {begin_unload_locked(*s)});
				if (!crashed_egpu_id.empty()) {
					lk.unlock();
					probe_devices_now(crashed_egpu_id, model_id);
					lk.lock();
				}
				continue;
			}
			++s->active;
			s->last_used_ms = ops_.now_ms();
			res.error       = AcquireError::Ok;
			res.plan        = s->plan;
			res.lease       = SlotLease(this, s->cfg.id, s->port, s->pid, s->token, s->gen);
			return res;
		}
		if (s->state == SlotState::Loading || s->state == SlotState::Unloading) {
			const bool loading = s->state == SlotState::Loading;
			if (loading) {
				waited_on_load = true;
				waited_gen     = s->gen;
			}
			if (timed_out) {
				return fail(AcquireError::Busy, "timed out waiting for model '" + model_id + "' to " +
								       (loading ? "finish loading" : "finish unloading"));
			}
			if (cv_.wait_until(lk, deadline) == std::cv_status::timeout)
				timed_out = true;
			continue;
		}

		/* ---- Unloaded: plan, make room, load ---- */
		if (waited_on_load && s->has_load_failure && s->load_failed_gen == waited_gen)
			return fail(AcquireError::LoadFailed, s->last_error); /* share the failure of the load we queued behind */
		waited_on_load = false;
		if (s->cfg.pending_pull || s->cfg.model_path.empty()) {
			return fail(AcquireError::LoadFailed,
				    "model '" + model_id + "' is not cached yet (waiting for auto-pull)");
		}
		if (s->footprint_valid && s->cfg.weights == "auto") {
			std::map<std::string, uint64_t> cur_pinned;
			pinned_by_device_locked(cur_pinned);
			const uint64_t cur_pm = map_get_u64(cur_pinned, "metal");
			const std::string hip_dev = resolve_default_external_device_id(
				hw_, GpuChoice::Hip, s->cfg.device);
			const std::string cuda_dev = resolve_default_external_device_id(
				hw_, GpuChoice::Cuda, s->cfg.device);
			const uint64_t cur_ph = map_get_u64(cur_pinned, hip_dev);
			const uint64_t cur_pc = map_get_u64(cur_pinned, cuda_dev);
			if (cur_pm != s->inspected_pinned_metal ||
			    cur_ph != s->inspected_pinned_hip ||
			    cur_pc != s->inspected_pinned_cuda) {
				s->footprint_valid = false;
				s->resolved_weights.clear();
				++s->footprint_epoch;
			}
		}
		if (!s->footprint_valid) {
			if (s->inspecting) { /* another request is reading this checkpoint's header */
				if (timed_out) {
					return fail(AcquireError::Busy,
						    "timed out waiting for model '" + model_id + "' to be inspected");
				}
				if (cv_.wait_until(lk, deadline) == std::cv_status::timeout)
					timed_out = true;
				continue; /* `s` may be gone by now: look the model up again */
			}
			std::string ierr;
			if (inspect_footprint_locked(lk, *s, &ierr) != 0)
				return fail(AcquireError::LoadFailed, ierr);
			continue; /* the mutex was released while inspecting: re-evaluate everything */
		}

		std::string offline_dev;
		if (explicit_required_offline_device_locked(*s, offline_dev)) {
			const std::string why = "device '" + offline_dev +
			                        "' is offline (eGPU disconnected or unavailable)";
			s->last_error = why;
			return fail(AcquireError::DeviceOffline, why);
		}

		const FitPlan plan = plan_slot_locked(*s);
		s->plan            = plan;
		s->plan_valid      = true;
		res.plan           = plan;
		if (!plan.fits)
			return fail(AcquireError::ModelTooLarge, plan.reason);

		std::map<std::string, uint64_t> used_by_dev;
		uint32_t loaded = 0u;
		used_by_device_locked(used_by_dev, loaded);
		const auto plan_res = plan_reserved_by_device(plan, &hw_, s->cfg.device);
		std::map<std::string, uint64_t> rem_by_dev;
		for (const auto &kv : plan_res) {
			const uint64_t budget = plan_budget_for_device(plan, kv.first);
			const uint64_t deficit =
				kv.second > 0u
					? sat_sub(map_get_u64(used_by_dev, kv.first) + kv.second,
			                          budget)
					: 0u;
			if (deficit > 0u)
				rem_by_dev[kv.first] = deficit;
		}
		uint32_t rem_slots =
			max_loaded_ > 0u ? static_cast<uint32_t>(sat_sub(loaded + 1u, max_loaded_))
					 : 0u;

		auto has_dev_deficit = [&]() -> bool {
			for (const auto &kv : rem_by_dev) {
				if (kv.second > 0u)
					return true;
			}
			return false;
		};

		/* Victims: idle, unpinned, Ready models, least recently used first. Device deficits are
		 * served first (only models holding bytes on a short device qualify), then slot deficits. */
		std::vector<Slot *> candidates;
		for (auto &c : slots_) {
			if (c.get() != s && c->state == SlotState::Ready && c->active == 0u && !c->cfg.pin)
				candidates.push_back(c.get());
		}
		std::stable_sort(candidates.begin(), candidates.end(),
				 [](const Slot *a, const Slot *b) { return a->last_used_ms < b->last_used_ms; });
		std::vector<Slot *> victims;
		auto take = [&](Slot *c) {
			victims.push_back(c);
			for (auto &dkv : rem_by_dev) {
				if (dkv.second > 0u)
					dkv.second =
						sat_sub(dkv.second,
					                map_get_u64(c->reserved_bytes, dkv.first));
			}
			rem_slots = rem_slots > 0u ? rem_slots - 1u : 0u;
		};
		for (Slot *c : candidates) {
			if (!has_dev_deficit())
				break;
			bool helps = false;
			for (const auto &dkv : rem_by_dev) {
				if (dkv.second > 0u &&
				    map_get_u64(c->reserved_bytes, dkv.first) > 0u) {
					helps = true;
					break;
				}
			}
			if (helps)
				take(c);
		}
		for (Slot *c : candidates) {
			if (rem_slots == 0u)
				break;
			if (std::find(victims.begin(), victims.end(), c) == victims.end())
				take(c);
		}

		if (has_dev_deficit() || rem_slots > 0u) {
			/* Not enough reclaimable memory right now. Busy children, loads and unloads in flight
			 * may free it; pinned models never will. */
			bool can_wait = false;
			for (auto &c : slots_) {
				if (c.get() == s)
					continue;
				bool relevant = (rem_slots > 0u);
				if (!relevant) {
					for (const auto &dkv : rem_by_dev) {
						if (dkv.second > 0u &&
						    map_get_u64(c->reserved_bytes, dkv.first) >
						            0u) {
							relevant = true;
							break;
						}
					}
				}
				if (!relevant)
					continue;
				if (c->state == SlotState::Unloading ||
				    ((c->state == SlotState::Loading || (c->state == SlotState::Ready && c->active > 0u)) &&
				     !c->cfg.pin))
					can_wait = true;
			}
			if (can_wait) {
				if (timed_out) {
					return fail(AcquireError::Busy,
						    "timed out after " + std::to_string(wait_timeout_ms) +
							    " ms waiting for busy models to free device memory");
				}
				if (cv_.wait_until(lk, deadline) == std::cv_status::timeout)
					timed_out = true;
				continue;
			}
			std::map<std::string, uint64_t> pinned_by_dev;
			pinned_by_device_locked(pinned_by_dev);
			std::string why = "'" + model_id + "' cannot be loaded because";
			if (rem_slots > 0u)
				why += " max_loaded (" + std::to_string(max_loaded_) + ") children are resident and none can be evicted;";
			for (const auto &dkv : rem_by_dev) {
				if (dkv.second == 0u)
					continue;
				const std::string label =
					(dkv.first == "hip:0") ? "hip" : dkv.first;
				why += " " + label + " is short by " + std::to_string(dkv.second) +
				       " bytes (pinned models hold " +
				       std::to_string(map_get_u64(pinned_by_dev, dkv.first)) + ");";
			}
			why.pop_back();
			return fail(AcquireError::ModelTooLarge, why);
		}

		/* ---- commit: reserve for this model and mark the victims before releasing the mutex ---- */
		std::vector<Victim> victim_refs;
		for (Slot *v : victims)
			victim_refs.push_back(begin_unload_locked(*v));
		evictions_total_ += victims.size();
		s->gen              = ++next_lease_gen_;
		s->state            = SlotState::Loading;
		s->set_reservations(plan, hw_);
		s->active           = 1u;
		s->pid              = 0;
		s->port             = 0u;
		s->has_load_failure = false;
		s->last_error.clear();
		const uint64_t          my_gen   = s->gen;
		RouterModelConfig cfg_copy = s->cfg;
		if (!s->resolved_weights.empty())
			cfg_copy.weights = s->resolved_weights;
		apply_device_vram_budgets_to_model(cfg_copy, plan, hw_, device_configs_);
		res.evicted                      = static_cast<uint32_t>(victims.size());

		reap_locked(lk, victim_refs); /* every victim is gone before the new child starts */
		if (shutting_down_) {
			s->state = SlotState::Unloaded;
			s->clear_reservations();
			s->active = 0u;
			cv_.notify_all();
			return fail(AcquireError::ShuttingDown, "router is shutting down");
		}

		const std::string token = random_hex_token(32u);
		lk.unlock();
		const int64_t t0   = ops_.now_ms();
		uint16_t      port = 0u;
		pid_t         pid  = 0;
		std::string   serr;
		int           rc = ops_.spawn_and_wait_ready(cfg_copy, plan, token, port, pid, serr);
		const int64_t t1 = ops_.now_ms();
		if (rc != 0 && pid > 0) {
			ops_.stop_and_reap(pid); /* a failed spawn must not leak a child */
			pid = 0;
		}
		if (rc == 0 && (pid <= 0 || port == 0u)) {
			if (pid > 0)
				ops_.stop_and_reap(pid);
			pid  = 0;
			rc   = -EPROTO;
			serr = "cinder-serve reported ready without a pid and port";
		}
		lk.lock();

		auto find_offline_reserved_egpu = [&]() -> std::string {
			for (const auto &rkv : s->reserved_bytes) {
				if (rkv.first == "metal" || rkv.second == 0u)
					continue;
				auto dit = devices_.find(rkv.first);
				if (dit != devices_.end() && !dit->second.online)
					return rkv.first;
			}
			return {};
		};
		if (rc != 0) {
			std::string offline_dev = find_offline_reserved_egpu();
			std::string reserved_egpu;
			if (offline_dev.empty()) {
				for (const auto &rkv : s->reserved_bytes) {
					if (rkv.first != "metal" && rkv.second > 0u) {
						reserved_egpu = rkv.first;
						break;
					}
				}
			}
			const bool auto_eligible = s->cfg.mode_auto && (s->cfg.device.empty() ||
			                                                s->cfg.device == "metal");
			s->state = SlotState::Unloaded;
			s->clear_reservations();
			s->active = 0u;
			s->keep_alive_override_ms.reset();
			if (offline_dev.empty() && !reserved_egpu.empty() && !shutting_down_ &&
			    ops_.probe_hardware) {
				/* Spawn failed while targeting an eGPU that looked online: run a
				 * 1-strike reactive probe outside mu_ so an unplug triggers
				 * immediate failover / DeviceOffline even when periodic polling
				 * is disabled or has not yet debounced. */
				lk.unlock();
				probe_devices_now(reserved_egpu, model_id);
				lk.lock();
				if (shutting_down_)
					return fail(AcquireError::ShuttingDown,
					            "router is shutting down");
				s = find_locked(model_id);
				if (!s)
					return fail(AcquireError::NotFound,
					            "unknown model: " + model_id);
				auto dit = devices_.find(reserved_egpu);
				if (dit != devices_.end() && !dit->second.online)
					offline_dev = reserved_egpu;
			}
			if (!offline_dev.empty()) {
				if (auto_eligible) {
					s->failed_over_from_device = offline_dev;
					cv_.notify_all();
					continue; /* retry onto Metal or another online eGPU */
				}
				const std::string why = "device '" + offline_dev +
				                        "' went offline while model was loading";
				s->last_error = why;
				cv_.notify_all();
				return fail(AcquireError::DeviceOffline, why);
			}
			const std::string load_err =
				serr.empty() ? std::string("cinder-serve failed to start: ") +
						       std::strerror(-rc)
					     : serr;
			if (s->state == SlotState::Unloaded) {
				s->has_load_failure = true;
				s->load_failed_gen = my_gen;
				s->last_error = load_err;
			}
			++load_failures_total_;
			cv_.notify_all();
			return fail(AcquireError::LoadFailed, load_err);
		}
		if (shutting_down_) { /* the router began shutting down while this child was starting */
			s->pid = pid;
			reap_locked(lk, {begin_unload_locked(*s)});
			return fail(AcquireError::ShuttingDown, "router is shutting down");
		}
		if (const std::string offline_dev = find_offline_reserved_egpu();
		    !offline_dev.empty()) {
			/* An eGPU reserved by this child tripped offline while it was starting:
			 * reap it instead of publishing Ready on a disconnected device. */
			s->pid = pid;
			reap_locked(lk, {begin_unload_locked(*s)});
			const bool auto_eligible = s->cfg.mode_auto && (s->cfg.device.empty() ||
			                                                s->cfg.device == "metal");
			if (auto_eligible) {
				s->failed_over_from_device = offline_dev;
				continue; /* re-plan and fail over cleanly */
			}
			const std::string why =
				"device '" + offline_dev + "' went offline while model was loading";
			s->last_error = why;
			return fail(AcquireError::DeviceOffline, why);
		}

		s->state        = SlotState::Ready;
		s->port         = port;
		s->pid          = pid;
		s->token        = token;
		s->last_used_ms = ops_.now_ms();
		if (!s->failed_over_from_device.empty()) {
			if (plan.chosen_mode == FitExecMode::SingleMetal)
				++egpu_failovers_total_;
			s->failed_over_from_device.clear();
		}
		++cold_loads_total_;
		if (t1 > t0)
			cold_load_seconds_sum_ += static_cast<double>(t1 - t0) / 1000.0;
		cv_.notify_all();
		res.error     = AcquireError::Ok;
		res.cold_load = true;
		res.lease     = SlotLease(this, s->cfg.id, port, pid, token, my_gen);
		return res;
	}
}

void DevicePoolManager::release_lease(const std::string &model_id, uint64_t generation)
{
	std::unique_lock<std::mutex> lk(mu_);
	Slot *s = find_locked(model_id);
	if (!s || s->gen != generation || s->state != SlotState::Ready || s->active == 0u)
		return; /* the child this lease belonged to is already gone */
	--s->active;
	s->last_used_ms = ops_.now_ms(); /* idle time counts from the end of the last request */
	cv_.notify_all();
	if (!shutting_down_ && s->active == 0u && s->state == SlotState::Ready && !s->cfg.pin &&
	    s->keep_alive_override_ms.has_value() && *s->keep_alive_override_ms == 0) {
		reap_locked(lk, {begin_unload_locked(*s)});
		erase_drained_locked();
	}
}

int DevicePoolManager::set_slot_keep_alive(const std::string &model_id, int64_t keep_alive_sec,
                                           uint64_t expected_generation)
{
	std::unique_lock<std::mutex> lk(mu_);
	Slot *s = find_locked(model_id);
	if (!s)
		return -ENOENT;
	if (s->cfg.pin || s->state != SlotState::Ready)
		return 0;
	if (expected_generation != 0u && s->gen != expected_generation)
		return 0;
	if (keep_alive_sec < 0) {
		s->keep_alive_override_ms = -1;
	} else if (keep_alive_sec > 0) {
		s->keep_alive_override_ms = keep_alive_sec * 1000ll;
		s->last_used_ms           = ops_.now_ms();
	} else {
		s->keep_alive_override_ms = 0;
		if (s->state == SlotState::Ready && s->active == 0u) {
			reap_locked(lk, {begin_unload_locked(*s)});
			erase_drained_locked();
		}
	}
	return 0;
}

int DevicePoolManager::unload_model(const std::string &model_id, bool force, std::string *err)
{
	auto fail = [&](int rc, std::string msg) {
		if (err)
			*err = std::move(msg);
		return rc;
	};
	std::unique_lock<std::mutex> lk(mu_);
	for (;;) {
		Slot *s = find_locked(model_id);
		if (!s)
			return fail(-ENOENT, "unknown model '" + model_id + "'");
		switch (s->state) {
		case SlotState::Unloaded:
			return 0;
		case SlotState::Unloading:
			cv_.wait(lk); /* someone else is stopping it: wait for that to finish */
			continue;
		case SlotState::Loading:
			return fail(-EBUSY, "model '" + model_id + "' is loading");
		case SlotState::Ready:
			if (s->active > 0u && !force) {
				return fail(-EBUSY, "model '" + model_id + "' has " + std::to_string(s->active) +
							    " active request(s); retry later or force the unload");
			}
			reap_locked(lk, {begin_unload_locked(*s)});
			return 0;
		}
	}
}

ReleaseReport DevicePoolManager::release_memory(std::string_view device_scope, bool include_pinned)
{
	ReleaseReport rep;
	const bool    all   = device_scope == "all";
	const bool    metal = device_scope == "metal";
	const bool    hip   = device_scope == "hip";
	const bool cuda = device_scope == "cuda";
	GpuChoice exact_kind{};
	uint32_t exact_idx = 0u;
	const bool exact_dev = !all && !metal && !hip && !cuda &&
	                       parse_canonical_device_id(device_scope, exact_kind, exact_idx) &&
	                       exact_kind != GpuChoice::Cpu;
	if (!all && !metal && !hip && !cuda && !exact_dev) {
		rep.error = "device must be one of all, metal, hip, cuda, or <hip|cuda>:<index>";
		return rep;
	}

	std::unique_lock<std::mutex> lk(mu_);
	std::vector<Victim>          victims;
	for (auto &s : slots_) {
		const bool on_device =
			all     ? (s->state != SlotState::Unloaded)
			: metal ? (s->metal_reserved > 0u)
			: hip   ? (s->hip_reserved > 0u)
			: cuda  ? (s->cuda_reserved > 0u)
				: (map_get_u64(s->reserved_bytes, std::string(device_scope)) > 0u);
		if (!on_device || s->state == SlotState::Unloading || s->state == SlotState::Unloaded)
			continue;
		if (s->cfg.pin && !include_pinned) {
			rep.skipped_pinned.push_back(s->cfg.id);
		} else if (s->state == SlotState::Loading || s->active > 0u) {
			rep.skipped_busy.push_back(s->cfg.id);
		} else {
			victims.push_back(begin_unload_locked(*s));
			rep.released.push_back(s->cfg.id);
		}
	}
	reap_locked(lk, victims);
	erase_drained_locked();
	return rep;
}

void DevicePoolManager::mark_child_crashed(const std::string &model_id, pid_t failed_pid)
{
	std::string crashed_egpu_id;
	{
		std::unique_lock<std::mutex> lk(mu_);
		Slot *s = find_locked(model_id);
		if (!s || s->state != SlotState::Ready || (failed_pid > 0 && s->pid != failed_pid))
			return; /* unknown model, already handled, or a report about an earlier child */
		for (const auto &kv : s->reserved_bytes) {
			if (kv.first != "metal" && kv.second > 0u) {
				crashed_egpu_id = kv.first;
				break;
			}
		}
		++crashes_total_;
		s->keep_alive_override_ms.reset();
		reap_locked(lk, {begin_unload_locked(*s)});
		erase_drained_locked();
	}
	if (!crashed_egpu_id.empty())
		probe_devices_now(crashed_egpu_id, model_id);
}

void DevicePoolManager::reap_idle_now()
{
	std::unique_lock<std::mutex> lk(mu_);
	if (shutting_down_)
		return;
	const int64_t       now = ops_.now_ms();
	std::vector<Victim> expired;
	for (auto &s : slots_) {
		if (s->state != SlotState::Ready || s->active > 0u)
			continue;
		bool expire = s->removed; /* dropped from the config: stop as soon as it is idle */
		if (!expire && !s->cfg.pin) {
			if (s->keep_alive_override_ms.has_value()) {
				const int64_t ov = *s->keep_alive_override_ms;
				expire           = ov == 0 || (ov > 0 && (now - s->last_used_ms) >= ov);
			} else {
				const uint32_t ttl = idle_ttl_locked(*s);
				expire             = ttl > 0u && (now - s->last_used_ms) >= static_cast<int64_t>(ttl) * 1000;
			}
		}
		if (expire)
			expired.push_back(begin_unload_locked(*s));
	}
	reap_locked(lk, expired);
	erase_drained_locked();
}

int DevicePoolManager::reload_config(const RouterConfig &cfg, std::string *err)
{
	auto fail = [&](int rc, const std::string &msg) {
		if (err)
			*err = msg;
		return rc;
	};
	std::set<std::string> ids;
	for (const auto &m : cfg.models) {
		if (!ids.insert(m.id).second)
			return fail(-EINVAL, "duplicate model id '" + m.id + "'");
	}
	std::vector<std::string> pinned_respawn_ids;
	{
		/* Serialize against probe_devices_now() (probe_mu_ strictly outside mu_) so a
		 * reload cannot overwrite a concurrent disconnect probe with a stale snapshot. */
		std::lock_guard<std::mutex> probe_lk(probe_mu_);
		std::vector<PinReservation> live;
		std::set<std::string> prev_online_egpus;
		std::string active_egpu_id;
		{
			std::lock_guard<std::mutex> lk(mu_);
			if (!initialized_ || shutting_down_)
				return fail(-EINVAL, "pool is not running");
			live = live_pins_locked(cfg);
			std::map<std::string, uint64_t> used_by_dev;
			uint32_t loaded_n = 0u;
			used_by_device_locked(used_by_dev, loaded_n);
			for (const auto &kv : devices_) {
				if (kv.first == "metal" || !kv.second.online)
					continue;
				prev_online_egpus.insert(kv.first);
				if (active_egpu_id.empty() ||
				    map_get_u64(used_by_dev, kv.first) >
				            map_get_u64(used_by_dev, active_egpu_id)) {
					active_egpu_id = kv.first;
				}
			}
		}
		/* Probe without pre-gating so we can preserve an already-active eGPU when
		 * experimental_multi_egpu is false instead of silently swapping devices while
		 * children are running on the current eGPU. */
		HardwareProfile hw =
			ops_.probe_hardware_for_config
				? ops_.probe_hardware_for_config(cfg.devices, cfg.auto_policy,
		                                                 /*allow_multi_egpu=*/true)
				: ops_.probe_hardware();
		filter_hardware_for_device_configs(hw, cfg.devices);
		if (!cfg.experimental_multi_egpu) {
			bool active_still_online = false;
			if (!active_egpu_id.empty()) {
				for (const auto &g : hw.external_gpus) {
					if (g.id == active_egpu_id && g.online) {
						active_still_online = true;
						break;
					}
				}
			}
			if (active_still_online) {
				for (auto &g : hw.external_gpus) {
					if (g.id != active_egpu_id)
						g.online = false;
				}
				hw.hip_available = false;
				hw.hip_vram_total_bytes = 0u;
				hw.hip_vram_free_bytes = 0u;
				hw.hip_dart_pool_bytes = 0u;
				hw.cuda_available = false;
				hw.cuda_vram_total_bytes = 0u;
				hw.cuda_vram_free_bytes = 0u;
				normalize_hardware_profile(hw);
			} else {
				enforce_single_egpu_gate(hw, cfg.auto_policy, false);
			}
		}
		if (int rc = validate_pins(cfg, hw, live, err))
			return rc; /* keep the old configuration */
		{
			std::unique_lock<std::mutex> lk(mu_);
			if (!initialized_ || shutting_down_)
				return fail(-EINVAL, "pool is not running");
			apply_config_locked(cfg, hw);

			/* Reconcile any previously-online eGPU that is now offline (unplugged
			 * before periodic debounce tripped, or disabled by reload): reap Ready
			 * children, mark auto models for failover, and bump disconnect metrics. */
			std::vector<std::string> went_offline;
			for (const std::string &prev_id : prev_online_egpus) {
				auto dit = devices_.find(prev_id);
				if (dit == devices_.end() || !dit->second.online) {
					went_offline.push_back(prev_id);
					++egpu_disconnects_total_;
				}
			}
			std::vector<Victim> offline_victims;
			for (const std::string &off_id : went_offline) {
				for (auto &s : slots_) {
					if (s->state != SlotState::Ready ||
					    map_get_u64(s->reserved_bytes, off_id) == 0u)
						continue;
					offline_victims.push_back(begin_unload_locked(*s));
					const bool auto_eligible =
						s->cfg.mode_auto &&
						(s->cfg.device.empty() || s->cfg.device == "metal");
					if (auto_eligible) {
						s->failed_over_from_device = off_id;
						if (s->cfg.pin && !s->removed)
							pinned_respawn_ids.push_back(s->cfg.id);
					}
				}
			}
			if (!offline_victims.empty())
				reap_locked(lk, offline_victims);
			if (!went_offline.empty()) {
				for (auto &s : slots_) {
					if (s->cfg.weights == "auto") {
						s->footprint_valid = false;
						s->resolved_weights.clear();
						++s->footprint_epoch;
					}
				}
			}
			if (!pinned_respawn_ids.empty() && reaper_.joinable()) {
				for (const std::string &id : pinned_respawn_ids) {
					if (std::find(pending_pinned_respawns_.begin(),
					              pending_pinned_respawns_.end(),
					              id) == pending_pinned_respawns_.end()) {
						pending_pinned_respawns_.push_back(id);
					}
				}
				pinned_respawn_ids.clear();
			}
			erase_drained_locked();
			cv_.notify_all();
			reaper_cv_.notify_all();
		}
	}
	if (!pinned_respawn_ids.empty())
		run_pinned_respawns(pinned_respawn_ids);
	reap_idle_now(); /* stops models that were dropped and are idle */
	return 0;
}

bool DevicePoolManager::explicit_required_offline_device_locked(const Slot &slot,
                                                                std::string &out_dev) const
{
	auto is_online_id = [&](const std::string &id) -> bool {
		if (id == "metal")
			return true;
		auto it = devices_.find(id);
		return it != devices_.end() && it->second.online;
	};
	auto has_online_kind = [&](GpuChoice kind) -> bool {
		if (kind == GpuChoice::Metal || kind == GpuChoice::Cpu)
			return true;
		for (const auto &kv : devices_) {
			if (kv.second.kind == kind && kv.second.online)
				return true;
		}
		return false;
	};
	auto default_id_for_kind = [](GpuChoice kind) -> std::string {
		return kind == GpuChoice::Cuda ? "cuda:0" : "hip:0";
	};

	const RouterModelConfig &m = slot.cfg;
	if (!m.device.empty() && m.device != "metal") {
		if (!is_online_id(m.device)) {
			out_dev = m.device;
			return true;
		}
		return false;
	}
	if (m.mode_auto)
		return false;

	switch (m.mode) {
	case FitExecMode::SingleCpu:
	case FitExecMode::SingleMetal:
		return false;
	case FitExecMode::SingleHip:
		if (!has_online_kind(GpuChoice::Hip)) {
			out_dev = "hip:0";
			return true;
		}
		return false;
	case FitExecMode::SingleCuda:
		if (!has_online_kind(GpuChoice::Cuda)) {
			out_dev = "cuda:0";
			return true;
		}
		return false;
	case FitExecMode::LayerSplit: {
		const GpuChoice g1 = m.first_gpu.value_or(GpuChoice::Hip);
		const GpuChoice g2 = m.second_gpu.value_or(GpuChoice::Metal);
		if (!has_online_kind(g1)) {
			out_dev = default_id_for_kind(g1);
			return true;
		}
		if (!has_online_kind(g2)) {
			out_dev = default_id_for_kind(g2);
			return true;
		}
		return false;
	}
	case FitExecMode::ExpertSplit: {
		const GpuChoice g1 = m.first_gpu.value_or(GpuChoice::Metal);
		const GpuChoice g2 = m.second_gpu.value_or(GpuChoice::Hip);
		if (!has_online_kind(g1)) {
			out_dev = default_id_for_kind(g1);
			return true;
		}
		if (!has_online_kind(g2)) {
			out_dev = default_id_for_kind(g2);
			return true;
		}
		return false;
	}
	case FitExecMode::PrefillDecode:
	case FitExecMode::PrefillAccel: {
		const GpuChoice g1 = m.prefill_gpu.value_or(GpuChoice::Hip);
		const GpuChoice g2 = m.decode_gpu.value_or(GpuChoice::Metal);
		if (!has_online_kind(g1)) {
			out_dev = default_id_for_kind(g1);
			return true;
		}
		if (!has_online_kind(g2)) {
			out_dev = default_id_for_kind(g2);
			return true;
		}
		return false;
	}
	case FitExecMode::Speculative: {
		const FitRequest req = make_fit_request_locked(slot);
		if (req.has_first_gpu && !has_online_kind(req.first_gpu)) {
			out_dev = default_id_for_kind(req.first_gpu);
			return true;
		}
		if (req.has_second_gpu && !has_online_kind(req.second_gpu)) {
			out_dev = default_id_for_kind(req.second_gpu);
			return true;
		}
		return false;
	}
	}
	return false;
}

void DevicePoolManager::probe_devices_now(const std::string &reactive_device_id,
                                          const std::string &reactive_crashed_slot_id)
{
	std::vector<std::string> pinned_respawn_ids;
	{
		/* Serialize concurrent health probes strictly outside mu_, releasing probe_mu_
		 * before the eager pinned respawn acquire() loop below. */
		std::lock_guard<std::mutex> probe_lk(probe_mu_);
		uint64_t start_gen = 0u;
		{
			std::lock_guard<std::mutex> lk(mu_);
			if (!initialized_ || shutting_down_ || !ops_.probe_hardware)
				return;
			start_gen = config_gen_;
		}

		/* Probe hardware outside mu_ so slow/wedged sockets never stall hot leases. */
		HardwareProfile probed = ops_.probe_hardware();

		std::unique_lock<std::mutex> lk(mu_);
		if (!initialized_ || shutting_down_ || config_gen_ != start_gen)
			return;

		/* Filter against [[devices]] without applying the single-eGPU gate before Phase A:
		 * attaching a second eGPU must never evict or disconnect an already-active eGPU. */
		filter_hardware_for_device_configs(probed, device_configs_);

		std::map<std::string, ExternalGpuInfo> probed_by_id;
		for (const auto &g : probed.external_gpus)
			probed_by_id[g.id] = g;

		std::vector<std::string> tripped_offline;
		std::vector<std::string> reconnected_ids;

		/* Phase A: reconcile already-online devices (handling disconnects/debounce and
		 * budget refreshes) before checking whether any replacement eGPU may come online. */
		for (auto &kv : devices_) {
			DeviceState &ds = kv.second;
			if (ds.id == "metal") {
				ds.budget_bytes = fit_resolve_metal_budget_bytes(
					0.0f, probed.metal_working_set_bytes);
				continue;
			}
			if (!ds.online)
				continue;
			auto pit = probed_by_id.find(ds.id);
			const bool probed_online =
				ds.enabled && pit != probed_by_id.end() && pit->second.online;
			if (!probed_online) {
				++ds.consecutive_failures;
				const bool reactive =
					!reactive_device_id.empty() && ds.id == reactive_device_id;
				if (ds.consecutive_failures >= 2u || reactive) {
					ds.online = false;
					ds.budget_bytes = 0u;
					ds.consecutive_failures = 0u;
					tripped_offline.push_back(ds.id);
					++egpu_disconnects_total_;
				}
			} else {
				ds.consecutive_failures = 0u;
				const auto &g = pit->second;
				if (!g.name.empty())
					ds.name = g.name;
				if (ds.socket_path.empty())
					ds.socket_path = g.socket_path;
				const float req_gb =
					static_cast<float>(ds.vram_budget_gb.value_or(0.0));
				ds.budget_bytes = (ds.kind == GpuChoice::Cuda)
				                          ? fit_resolve_cuda_usable_bytes(
								    req_gb, g.vram_total_bytes)
				                          : fit_resolve_hip_usable_bytes(
								    req_gb, g.vram_total_bytes);
			}
		}

		/* Preserve the single-eGPU invariant during 1-probe debounce: do not promote a
		 * second eGPU to online while another eGPU remains debounced-online. */
		bool any_egpu_online = false;
		for (const auto &kv : devices_) {
			if (kv.second.id != "metal" && kv.second.online) {
				any_egpu_online = true;
				break;
			}
		}

		/* When no eGPU is currently online and multi-eGPU is disabled, apply the
		 * policy-preferred single-eGPU gate to choose at most one newly online device. */
		if (!experimental_multi_egpu_ && !any_egpu_online) {
			enforce_single_egpu_gate(probed, policy_, false);
			probed_by_id.clear();
			for (const auto &g : probed.external_gpus)
				probed_by_id[g.id] = g;
		}

		/* Phase B: promote reconnected or newly hot-plugged external GPUs. */
		for (auto &kv : devices_) {
			DeviceState &ds = kv.second;
			if (ds.id == "metal" || ds.online)
				continue;
			auto pit = probed_by_id.find(ds.id);
			const bool probed_online =
				ds.enabled && pit != probed_by_id.end() && pit->second.online;
			if (!probed_online)
				continue;
			if (!experimental_multi_egpu_ && any_egpu_online)
				continue;
			const auto &g = pit->second;
			ds.online = true;
			ds.consecutive_failures = 0u;
			if (!g.name.empty())
				ds.name = g.name;
			if (ds.socket_path.empty())
				ds.socket_path = g.socket_path;
			const float req_gb = static_cast<float>(ds.vram_budget_gb.value_or(0.0));
			ds.budget_bytes =
				(ds.kind == GpuChoice::Cuda)
					? fit_resolve_cuda_usable_bytes(req_gb, g.vram_total_bytes)
					: fit_resolve_hip_usable_bytes(req_gb, g.vram_total_bytes);
			any_egpu_online = true;
			reconnected_ids.push_back(ds.id);
			++egpu_reconnects_total_;
		}

		for (const auto &kv : probed_by_id) {
			if (devices_.count(kv.first) != 0u)
				continue;
			const auto &g = kv.second;
			const bool can_activate =
				g.online && (experimental_multi_egpu_ || !any_egpu_online);
			DeviceState ds;
			ds.id = g.id;
			ds.kind = g.kind;
			ds.device_index = g.device_index;
			ds.name = !g.name.empty()
			                  ? g.name
			                  : (g.kind == GpuChoice::Cuda ? "CUDA GPU" : "AMD R9700");
			ds.socket_path = g.socket_path;
			ds.enabled = true;
			ds.online = can_activate;
			if (ds.online) {
				ds.budget_bytes = (ds.kind == GpuChoice::Cuda)
				                          ? fit_resolve_cuda_usable_bytes(
								    0.0f, g.vram_total_bytes)
				                          : fit_resolve_hip_usable_bytes(
								    0.0f, g.vram_total_bytes);
				any_egpu_online = true;
				reconnected_ids.push_back(ds.id);
				++egpu_reconnects_total_;
			}
			devices_[ds.id] = std::move(ds);
		}

		/* Clear stale failover markers for devices that reconnected. */
		for (const std::string &rec_id : reconnected_ids) {
			for (auto &s : slots_) {
				if (s->failed_over_from_device == rec_id)
					s->failed_over_from_device.clear();
			}
		}

		/* Sync hw_ from reconciled devices_ (preserving debounced-online devices during a
		 * single transient glitch). */
		std::map<std::string, ExternalGpuInfo> prev_ext;
		for (const auto &g : hw_.external_gpus)
			prev_ext[g.id] = g;
		HardwareProfile next_hw = probed;
		next_hw.external_gpus.clear();
		for (const auto &kv : devices_) {
			const DeviceState &ds = kv.second;
			if (ds.id == "metal")
				continue;
			ExternalGpuInfo info;
			auto pit = probed_by_id.find(ds.id);
			if (pit != probed_by_id.end() && ds.online && pit->second.online) {
				info = pit->second;
			} else if (auto oit = prev_ext.find(ds.id); oit != prev_ext.end()) {
				info = oit->second;
			} else {
				info.id = ds.id;
				info.kind = ds.kind;
				info.device_index = ds.device_index;
				info.name = ds.name;
				info.socket_path = ds.socket_path;
			}
			info.online = ds.online;
			if (!ds.online) {
				info.vram_total_bytes = 0u;
				info.vram_free_bytes = 0u;
			}
			next_hw.external_gpus.push_back(std::move(info));
		}
		normalize_hardware_profile(next_hw);
		hw_ = std::move(next_hw);

		/* Reap Ready children on tripped-offline devices and schedule Metal failover for
		 * affected auto models. Loading/Unloading slots check device online state in
		 * acquire() after spawn finishes. */
		std::vector<Victim> victims;
		for (const std::string &off_id : tripped_offline) {
			for (auto &s : slots_) {
				const bool held_ready_on_dev =
					s->state == SlotState::Ready &&
					map_get_u64(s->reserved_bytes, off_id) > 0u;
				const bool is_reactive_crashed =
					!reactive_crashed_slot_id.empty() &&
					!reactive_device_id.empty() &&
					off_id == reactive_device_id &&
					s->cfg.id == reactive_crashed_slot_id &&
					s->state == SlotState::Unloaded;
				if (!held_ready_on_dev && !is_reactive_crashed)
					continue;
				if (held_ready_on_dev)
					victims.push_back(begin_unload_locked(*s));
				const bool auto_eligible =
					s->cfg.mode_auto &&
					(s->cfg.device.empty() || s->cfg.device == "metal");
				if (auto_eligible) {
					s->failed_over_from_device = off_id;
					if (s->cfg.pin && !s->removed)
						pinned_respawn_ids.push_back(s->cfg.id);
				}
			}
		}

		if (!victims.empty()) {
			reap_locked(lk, victims);
			erase_drained_locked();
		}
		if (!tripped_offline.empty() || !reconnected_ids.empty()) {
			/* Hardware availability changed: invalidate cached weights="auto" footprints
			 * so auto-ISQ re-resolves against the updated devices. */
			for (auto &s : slots_) {
				if (s->cfg.weights == "auto") {
					s->footprint_valid = false;
					s->resolved_weights.clear();
					++s->footprint_epoch;
				}
			}
			cv_.notify_all();
		}
		if (!pinned_respawn_ids.empty() && reaper_.joinable()) {
			/* Offload pinned failover cold loads to the reaper thread so crash-reactive
			 * HTTP handlers return immediately instead of stalling on Metal reload. */
			for (const std::string &id : pinned_respawn_ids) {
				if (std::find(pending_pinned_respawns_.begin(),
				              pending_pinned_respawns_.end(),
				              id) == pending_pinned_respawns_.end()) {
					pending_pinned_respawns_.push_back(id);
				}
			}
			pinned_respawn_ids.clear();
			reaper_cv_.notify_all();
		}
	}

	/* When no background reaper thread is running, execute pinned failovers inline outside
	 * both probe_mu_ and mu_. */
	run_pinned_respawns(pinned_respawn_ids);
}

void DevicePoolManager::run_pinned_respawns(const std::vector<std::string> &ids)
{
	for (const std::string &id : ids) {
		AcquireResult r = acquire(id, 0u);
		if (r.ok()) {
			r.lease.release();
		} else if (r.error != AcquireError::ShuttingDown) {
			std::fprintf(stderr,
			             "[cinder-router] pinned model '%s' could not fail over to "
			             "Metal after eGPU disconnect: %s\n",
			             id.c_str(), r.message.c_str());
		}
	}
}

PoolStatusSnapshot DevicePoolManager::snapshot() const
{
	std::lock_guard<std::mutex> lk(mu_);
	PoolStatusSnapshot          snap;
	snap.hardware = hw_;
	std::map<std::string, uint64_t> used_by_dev;
	std::map<std::string, uint64_t> pinned_by_dev;
	used_by_device_locked(used_by_dev, snap.loaded_count);
	pinned_by_device_locked(pinned_by_dev);

	snap.metal_budget_bytes = fit_resolve_metal_budget_bytes(0.0f, hw_.metal_working_set_bytes);
	for (const auto &kv : devices_) {
		const DeviceState &ds = kv.second;
		DeviceStatusSnapshot dst;
		dst.id = ds.id;
		dst.kind = ds.kind;
		dst.device_index = ds.device_index;
		dst.name = ds.name;
		dst.socket_path = ds.socket_path;
		dst.online = ds.online;
		dst.enabled = ds.enabled;
		dst.budget_bytes = ds.budget_bytes;
		dst.reserved_bytes = map_get_u64(used_by_dev, ds.id);
		dst.pinned_bytes = map_get_u64(pinned_by_dev, ds.id);
		if (ds.kind == GpuChoice::Hip && ds.online)
			snap.hip_budget_bytes += ds.budget_bytes;
		else if (ds.kind == GpuChoice::Cuda && ds.online)
			snap.cuda_budget_bytes += ds.budget_bytes;
		snap.devices.push_back(std::move(dst));
	}
	snap.metal_reserved_bytes = map_get_u64(used_by_dev, "metal");
	snap.hip_reserved_bytes = map_sum_prefix_u64(used_by_dev, "hip:");
	snap.cuda_reserved_bytes = map_sum_prefix_u64(used_by_dev, "cuda:");
	snap.pinned_metal_bytes = map_get_u64(pinned_by_dev, "metal");
	snap.pinned_hip_bytes = map_sum_prefix_u64(pinned_by_dev, "hip:");
	snap.pinned_cuda_bytes = map_sum_prefix_u64(pinned_by_dev, "cuda:");
	snap.max_loaded            = max_loaded_;
	snap.evictions_total       = evictions_total_;
	snap.cold_loads_total      = cold_loads_total_;
	snap.load_failures_total   = load_failures_total_;
	snap.crashes_total         = crashes_total_;
	snap.egpu_disconnects_total = egpu_disconnects_total_;
	snap.egpu_reconnects_total = egpu_reconnects_total_;
	snap.egpu_failovers_total = egpu_failovers_total_;
	snap.cold_load_seconds_sum = cold_load_seconds_sum_;
	const int64_t now_ms = ops_.now_ms();
	for (const auto &s : slots_) {
		SlotStatus st;
		st.id                   = s->cfg.id;
		st.state                = s->state;
		st.pinned               = s->cfg.pin;
		st.draining             = s->removed;
		st.active_requests      = s->active;
		st.port                 = s->port;
		st.pid                  = s->pid;
		st.last_used_ms         = s->last_used_ms;
		st.metal_reserved_bytes = s->metal_reserved;
		st.hip_reserved_bytes   = s->hip_reserved;
		st.cuda_reserved_bytes = s->cuda_reserved;
		st.reserved_by_device = s->reserved_bytes;
		st.plan_valid           = s->plan_valid;
		st.plan                 = s->plan;
		st.last_error           = s->last_error;
		if (s->cfg.pin) {
			st.effective_idle_ttl_ms = -1;
		} else if (s->keep_alive_override_ms.has_value()) {
			st.effective_idle_ttl_ms = *s->keep_alive_override_ms;
		} else {
			const uint32_t ttl       = idle_ttl_locked(*s);
			st.effective_idle_ttl_ms = ttl > 0u ? static_cast<int64_t>(ttl) * 1000 : -1;
		}
		if (s->state == SlotState::Ready && st.effective_idle_ttl_ms >= 0) {
			const int64_t elapsed = s->active > 0u ? 0 : now_ms - s->last_used_ms;
			st.idle_remaining_ms  = std::max<int64_t>(0, st.effective_idle_ttl_ms - elapsed);
		}
		snap.slots.push_back(std::move(st));
	}
	return snap;
}

void DevicePoolManager::start_idle_reaper(uint32_t interval_ms)
{
	std::lock_guard<std::mutex> lk(mu_);
	if (reaper_.joinable() || shutting_down_ || !initialized_)
		return;
	const uint32_t every = interval_ms > 0u ? interval_ms : 5000u;
	reaper_              = std::thread([this, every] { reaper_loop(every); });
}

void DevicePoolManager::reaper_loop(uint32_t interval_ms)
{
	int64_t last_probe_ms = ops_.now_ms();
	std::unique_lock<std::mutex> lk(mu_);
	uint64_t reaper_config_gen = config_gen_;
	while (!shutting_down_) {
		int64_t wait_ms = static_cast<int64_t>(interval_ms);
		if (egpu_health_interval_sec_ > 0u) {
			const int64_t hms =
				static_cast<int64_t>(egpu_health_interval_sec_) * 1000ll;
			const int64_t elapsed = std::max<int64_t>(0, ops_.now_ms() - last_probe_ms);
			const int64_t rem = std::max<int64_t>(0, hms - elapsed);
			if (rem < wait_ms)
				wait_ms = rem;
		}
		if (wait_ms > 0 && pending_pinned_respawns_.empty()) {
			reaper_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] {
				return shutting_down_ || config_gen_ != reaper_config_gen ||
				       !pending_pinned_respawns_.empty();
			});
		}
		if (shutting_down_)
			break;
		const bool config_changed = (config_gen_ != reaper_config_gen);
		reaper_config_gen = config_gen_;
		const uint32_t health_sec = egpu_health_interval_sec_;
		std::vector<std::string> respawns;
		respawns.swap(pending_pinned_respawns_);
		lk.unlock();
		if (!respawns.empty())
			run_pinned_respawns(respawns);
		if (!config_changed && respawns.empty())
			reap_idle_now();
		if (health_sec > 0u) {
			const int64_t now = ops_.now_ms();
			if ((now - last_probe_ms) >= static_cast<int64_t>(health_sec) * 1000ll) {
				last_probe_ms = now;
				probe_devices_now();
			}
		}
		lk.lock();
	}
}

void DevicePoolManager::shutdown_all()
{
	std::unique_lock<std::mutex> lk(mu_);
	const bool first = !shutting_down_;
	shutting_down_   = true;
	cv_.notify_all();
	reaper_cv_.notify_all();
	std::thread reaper = std::move(reaper_); /* joined outside the mutex: the reaper may be waiting for it */
	lk.unlock();
	if (first && ops_.cancel_spawns)
		ops_.cancel_spawns(); /* let spawns that are still waiting for a child give up */
	if (reaper.joinable())
		reaper.join();
	lk.lock();
	cv_.wait(lk, [&] {
		for (const auto &s : slots_) {
			if (s->state == SlotState::Loading || s->state == SlotState::Unloading)
				return false;
		}
		return true;
	});
	std::vector<Victim> running;
	for (auto &s : slots_) {
		if (s->state == SlotState::Ready)
			running.push_back(begin_unload_locked(*s));
	}
	reap_locked(lk, running);
}

/* ---- cinder-serve command line --------------------------------------------------------------- */

namespace
{

template <typename DstT, typename SrcT>
void set_opt_force(const std::optional<SrcT> &src, DstT &dst, DstT &def, DstT alt)
{
	if (!src.has_value())
		return;
	dst = static_cast<DstT>(*src);
	if (dst == def)
		def = alt;
}

template <typename T> void set_force(T val, T &dst, T &def, T alt)
{
	dst = val;
	if (dst == def)
		def = alt;
}

bool flag_in_list(std::string_view flag, std::span<const std::string_view> list)
{
	return std::find(list.begin(), list.end(), flag) != list.end();
}

bool is_tail_budget_or_cal_spec(const EngineOptionSpec &spec)
{
	static constexpr std::string_view kTailFlags[] = {
		"--hip-vram-budget-gb",
		"--metal-vram-budget-gb",
		"--calibration",
		"--no-calibration",
	};
	return flag_in_list(spec.flag, kTailFlags);
}

bool is_tail_cal_spec(const EngineOptionSpec &spec)
{
	static constexpr std::string_view kCalFlags[] = {
		"--calibration",
		"--no-calibration",
	};
	return flag_in_list(spec.flag, kCalFlags);
}

bool is_placement_or_model_spec(const EngineOptionSpec &spec)
{
	static constexpr std::string_view kPlacementFlags[] = {
		"--model",           "--mode",          "--first-gpu",   "--second-gpu",
		"--target-gpu",      "--draft-gpu",     "--split-layer", "--expert-ratio",
		"--moe-cache-slots", "--moe-cold-tier", "--context-len", "--prefill-chunk",
	};
	return flag_in_list(spec.flag, kPlacementFlags);
}

bool is_mid_engine_spec(const EngineOptionSpec &spec)
{
	return !is_placement_or_model_spec(spec) && !is_tail_budget_or_cal_spec(spec);
}

} /* namespace */

std::vector<std::string> build_child_serve_args(const RouterModelConfig &m, const FitPlan &plan,
                                                const std::string &port_file,
                                                const std::string &calibration_path,
                                                bool no_calibration)
{
	std::vector<std::string> a;
	auto add = [&](const char *flag, const std::string &value) {
		a.emplace_back(flag);
		a.push_back(value);
	};

	EngineOptions opts{};
	EngineOptions defaults{};
	opts.model_path = m.model_path;
	(void)append_bound_engine_flag("--model", opts, defaults, a);

	/* Wiring into the router: loopback only, ephemeral port published through the port file. The
	 * API key travels in the environment (CINDER_API_KEY), never on the command line. */
	add("--model-alias", m.id);
	add("--host", "127.0.0.1");
	add("--port", "0");
	add("--port-file", port_file);

	/* The placement the pool budgeted for, spelled out so the child cannot choose another. Split
	 * settings from the config reach the child only through the plan (the planner honors explicit
	 * ones), so the launched layout is always the reserved one. */
	opts.mode = plan.chosen_mode;
	opts.auto_mode = false;
	defaults.auto_mode = true;
	(void)append_bound_engine_flag("--mode", opts, defaults, a);

	const bool layer_split = plan.chosen_mode == FitExecMode::LayerSplit;
	const bool expert_split = plan.chosen_mode == FitExecMode::ExpertSplit;
	const bool prefill_decode = plan.chosen_mode == FitExecMode::PrefillDecode;
	const bool prefill_accel = plan.chosen_mode == FitExecMode::PrefillAccel;
	const bool disagg = prefill_decode || prefill_accel;
	const bool speculative = plan.chosen_mode == FitExecMode::Speculative;
	if (layer_split || expert_split) {
		set_force(plan.first_gpu, opts.first_gpu, defaults.first_gpu,
		          plan.first_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		set_force(plan.second_gpu, opts.second_gpu, defaults.second_gpu,
		          plan.second_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		(void)append_bound_engine_flag("--first-gpu", opts, defaults, a);
		(void)append_bound_engine_flag("--second-gpu", opts, defaults, a);
	}
	if (disagg) {
		set_force(plan.first_gpu, opts.prefill_gpu, defaults.prefill_gpu,
		          plan.first_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		set_force(plan.second_gpu, opts.decode_gpu, defaults.decode_gpu,
		          plan.second_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		(void)append_bound_engine_flag("--prefill-gpu", opts, defaults, a);
		(void)append_bound_engine_flag("--decode-gpu", opts, defaults, a);
	}
	if (speculative) {
		set_force(plan.first_gpu, opts.target_gpu, defaults.target_gpu,
		          plan.first_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		set_force(plan.second_gpu, opts.draft_gpu, defaults.draft_gpu,
		          plan.second_gpu == GpuChoice::Cpu ? GpuChoice::Metal : GpuChoice::Cpu);
		(void)append_bound_engine_flag("--target-gpu", opts, defaults, a);
		(void)append_bound_engine_flag("--draft-gpu", opts, defaults, a);
	}
	if ((layer_split || prefill_accel) && plan.split_layer > 0u) {
		opts.split_layer = plan.split_layer;
		(void)append_bound_engine_flag("--split-layer", opts, defaults, a);
	}
	if (expert_split && plan.expert_ratio > 0.0f) {
		opts.expert_ratio = plan.expert_ratio;
		(void)append_bound_engine_flag("--expert-ratio", opts, defaults, a);
	}
	if (plan.moe_cache_enabled && plan.moe_cache_slots > 0u) {
		opts.moe_cache_slots = plan.moe_cache_slots;
		(void)append_bound_engine_flag("--moe-cache-slots", opts, defaults, a);
		if (!m.moe_cold_tier.empty()) {
			MoeColdTier tier{};
			if (parse_moe_cold_tier_name(m.moe_cold_tier, tier)) {
				set_force(tier, opts.moe_cold_tier, defaults.moe_cold_tier,
				          tier == MoeColdTier::Auto ? MoeColdTier::Cpu
				                                    : MoeColdTier::Auto);
				(void)append_bound_engine_flag("--moe-cold-tier", opts, defaults,
				                               a);
			}
		}
	}
	set_force(plan.resolved_context_len, opts.context_len, defaults.context_len,
	          plan.resolved_context_len == 0u ? 1u : 0u);
	(void)append_bound_engine_flag("--context-len", opts, defaults, a);

	/* Forward the pool's resolved auto cap for all automatic inputs (including user-supplied
	 * `--prefill-chunk auto:<N>`, which is stripped from extra_args below so the child cannot
	 * exceed the router's headroom-bounded reservation). Preserve explicit fixed chunks. */
	const bool emit_resolved_chunk = (plan.resolved_prefill_chunk > 0u &&
	                                  resolve_router_extra_overrides(m).prefill_chunk == 0u);
	if (emit_resolved_chunk) {
		opts.prefill_chunk_auto_cap = plan.resolved_prefill_chunk;
		(void)append_bound_engine_flag("--prefill-chunk", opts, defaults, a);
	}

	if (m.max_batch_size)
		add("--max-batch-size", std::to_string(*m.max_batch_size));
	/* The router supervises children, so a tripped watchdog makes the child exit (75) and get respawned rather
	 * than linger degraded; 0 turns the watchdog (and with it the exit) off. */
	if (m.gpu_watchdog_sec)
		add("--gpu-watchdog-sec", std::to_string(*m.gpu_watchdog_sec));
	if (!m.gpu_watchdog_sec || *m.gpu_watchdog_sec > 0u)
		a.push_back("--gpu-watchdog-exit");

	/* Populate bound EngineOptions from RouterModelConfig (resetting placement fields already handled). */
	opts = EngineOptions{};
	defaults = EngineOptions{};
	set_opt_force(m.kv_type_k, opts.kv_type_k, defaults.kv_type_k, KvCacheType::BF16);
	set_opt_force(m.kv_type_v, opts.kv_type_v, defaults.kv_type_v, KvCacheType::BF16);
	set_opt_force(m.prefix_cache_mb, opts.prefix_cache_mb, defaults.prefix_cache_mb, size_t{0});
	set_opt_force(m.prefix_cache_slots, opts.prefix_cache_slots, defaults.prefix_cache_slots,
	              0u);
	if (m.prefix_cache_disk_mb && *m.prefix_cache_disk_mb > 0u) {
		set_opt_force(m.prefix_cache_disk_mb, opts.prefix_cache_disk_mb,
		              defaults.prefix_cache_disk_mb, size_t{0});
		opts.prefix_cache_dir = m.prefix_cache_dir;
		set_opt_force(m.prefix_cache_disk_writes_gb, opts.prefix_cache_disk_writes_gb,
		              defaults.prefix_cache_disk_writes_gb, 0u);
		set_opt_force(m.cache_history_spacing, opts.cache_history_spacing,
		              defaults.cache_history_spacing, 0u);
	}
	if (m.kv_pool_grow.has_value()) {
		opts.kv_pool_grow = *m.kv_pool_grow;
		defaults.kv_pool_grow = !*m.kv_pool_grow;
	}
	if (m.kv_swap_disk_mb && *m.kv_swap_disk_mb > 0u) {
		set_opt_force(m.kv_swap_ram_mb, opts.kv_swap_ram_mb, defaults.kv_swap_ram_mb,
		              size_t{0});
		set_opt_force(m.kv_swap_disk_mb, opts.kv_swap_disk_mb, defaults.kv_swap_disk_mb,
		              size_t{0});
		opts.kv_swap_dir = m.kv_swap_dir;
		set_opt_force(m.kv_swap_disk_writes_gb, opts.kv_swap_disk_writes_gb,
		              defaults.kv_swap_disk_writes_gb, 0u);
	}
	if (!disagg) {
		set_opt_force(m.prefill_gpu, opts.prefill_gpu, defaults.prefill_gpu,
		              m.prefill_gpu && *m.prefill_gpu == GpuChoice::Cpu ? GpuChoice::Metal
		                                                                : GpuChoice::Cpu);
		set_opt_force(m.decode_gpu, opts.decode_gpu, defaults.decode_gpu,
		              m.decode_gpu && *m.decode_gpu == GpuChoice::Cpu ? GpuChoice::Metal
		                                                              : GpuChoice::Cpu);
	}
	if (m.pd_min_prompt_tokens) {
		opts.pd_min_prompt_tokens = *m.pd_min_prompt_tokens;
		opts.explicit_flags.pd_min_prompt_tokens_set = true;
	}
	opts.draft_model_path = m.draft_model_path;
	opts.mtp_model_path = m.mtp_model_path;
	opts.dflash2_model_path = m.dflash2_model_path;
	opts.eagle3_model_path = m.eagle3_model_path;
	opts.mmproj_path = m.mmproj_path;
	if (!m.vision_gpu.empty()) {
		VisionGpuChoice vc{};
		if (parse_vision_gpu(m.vision_gpu, vc)) {
			set_force(vc, opts.vision_gpu, defaults.vision_gpu,
			          vc == VisionGpuChoice::Auto ? VisionGpuChoice::Cpu
			                                      : VisionGpuChoice::Auto);
		}
	}
	if (m.allow_image_urls && *m.allow_image_urls)
		opts.allow_image_urls = true;
	set_opt_force(m.max_pdf_pages, opts.max_pdf_pages, defaults.max_pdf_pages, 0u);
	set_opt_force(m.pdf_dpi, opts.pdf_dpi, defaults.pdf_dpi, 0u);
	set_opt_force(m.video_fps, opts.video_fps, defaults.video_fps, 0.0);
	set_opt_force(m.max_video_frames, opts.max_video_frames, defaults.max_video_frames, 0u);
	set_opt_force(m.max_video_bytes, opts.max_video_bytes, defaults.max_video_bytes, size_t{0});
	set_opt_force(m.max_audio_bytes, opts.max_audio_bytes, defaults.max_audio_bytes, size_t{0});
	set_opt_force(m.max_audio_seconds, opts.max_audio_seconds, defaults.max_audio_seconds, 0u);
	set_opt_force(m.max_tts_chars, opts.max_tts_chars, defaults.max_tts_chars, 0u);
	set_opt_force(m.max_tts_seconds, opts.max_tts_seconds, defaults.max_tts_seconds, 0u);
	if (!m.draft_mode.empty()) {
		DraftMode dm{};
		if (parse_draft_mode_name(m.draft_mode, dm)) {
			set_force(dm, opts.draft_mode, defaults.draft_mode,
			          dm == DraftMode::External ? DraftMode::Mtp : DraftMode::External);
		}
	}
	if (m.draft_tokens) {
		opts.draft_tokens = *m.draft_tokens;
		opts.draft_tokens_explicit = true;
	}
	if (!m.weights.empty() && m.weights != "none")
		(void)parse_isq_option(m.weights, opts.isq);
	for (const std::string &lspec : m.loras) {
		LoraSpec sp{};
		if (parse_lora_spec(lspec, sp, nullptr))
			opts.loras.push_back(std::move(sp));
	}
	if (!m.matmul_path.empty()) {
		MatmulPath mp{};
		if (parse_matmul_path_name(m.matmul_path, mp)) {
			opts.matmul_path = mp;
			opts.explicit_flags.matmul_path_set = true;
		}
	}
	opts.no_calibration = no_calibration;
	if (!no_calibration && !calibration_path.empty())
		opts.calibration_path = calibration_path;

	append_bound_engine_argv_filtered(opts, defaults, is_mid_engine_spec, a);

	if (!m.reasoning_format.empty())
		add("--reasoning-format", m.reasoning_format);
	if (m.default_enable_thinking)
		add("--default-enable-thinking", *m.default_enable_thinking ? "true" : "false");

	/* Emit double VRAM budgets directly without narrowing through float so values like 24.1
	 * and 1e-50 preserve full double precision and never underflow to 0 (auto sizing). */
	if (m.hip_vram_budget_gb)
		add("--hip-vram-budget-gb", format_option_f64(*m.hip_vram_budget_gb));
	if (m.cuda_vram_budget_gb)
		add("--cuda-vram-budget-gb", format_option_f64(*m.cuda_vram_budget_gb));
	if (m.metal_vram_budget_gb)
		add("--metal-vram-budget-gb", format_option_f64(*m.metal_vram_budget_gb));

	append_bound_engine_argv_filtered(opts, defaults, is_tail_cal_spec, a);

	/* The router owns the single keep-awake power assertion; children must not take their own. */
	a.push_back("--no-keep-awake");
	for (size_t i = 0u; i < m.extra_args.size();) {
		const size_t next_i = next_engine_serve_arg_index(m.extra_args, i);
		if (emit_resolved_chunk && m.extra_args[i] == "--prefill-chunk") {
			i = next_i;
			continue;
		}
		for (size_t j = i; j < next_i; ++j)
			a.push_back(m.extra_args[j]);
		i = next_i;
	}
	return a;
}

std::string resolve_child_cuda_visible_devices(uint32_t logical_idx, const char *parent_cvd)
{
	if (!parent_cvd || parent_cvd[0] == '\0')
		return std::to_string(logical_idx);
	std::vector<std::string> tokens;
	std::string_view sv(parent_cvd);
	size_t pos = 0u;
	while (pos <= sv.size()) {
		const size_t comma = sv.find(',', pos);
		std::string_view tok = (comma == std::string_view::npos)
		                               ? sv.substr(pos)
		                               : sv.substr(pos, comma - pos);
		while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front())))
			tok.remove_prefix(1u);
		while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back())))
			tok.remove_suffix(1u);
		tokens.emplace_back(tok);
		if (comma == std::string_view::npos)
			break;
		pos = comma + 1u;
	}
	if (logical_idx < tokens.size() && !tokens[logical_idx].empty())
		return tokens[logical_idx];
	return std::to_string(logical_idx);
}

/* ---- runtime files --------------------------------------------------------------------------- */

std::string child_runtime_stem(const std::string &model_id)
{
	constexpr size_t kMaxPrefix = 60u;
	std::string      safe;
	safe.reserve(std::min(model_id.size(), kMaxPrefix));
	for (unsigned char c : model_id) {
		if (safe.size() == kMaxPrefix)
			break;
		const bool ok = std::isalnum(c) != 0 || c == '.' || c == '_' || c == '-';
		safe.push_back(ok ? static_cast<char>(c) : '_');
	}
	if (safe.empty())
		safe = "model";
	if (safe.front() == '.')
		safe.front() = '_';
	/* Always suffixed by a hash of the exact id: ids that sanitize, truncate or case-fold (APFS)
	 * to the same prefix still get their own files. */
	const uint64_t h = fnv1a64(model_id);
	unsigned char  bytes[8];
	for (int i = 0; i < 8; ++i)
		bytes[i] = static_cast<unsigned char>(h >> (56 - 8 * i));
	return safe + "-" + hex_encode(bytes, sizeof(bytes));
}

std::string read_child_log_tail(const std::string &runtime_dir, const std::string &model_id, size_t max_bytes)
{
	const std::string path = runtime_dir + "/" + child_runtime_stem(model_id) + ".log";
	const int         fd   = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
	if (fd < 0)
		return {};
	struct stat st{};
	std::string out;
	if (::fstat(fd, &st) == 0 && st.st_size > 0) {
		const uint64_t size  = static_cast<uint64_t>(st.st_size);
		const size_t   want  = static_cast<size_t>(std::min<uint64_t>(size, max_bytes));
		const off_t    start = static_cast<off_t>(size - want);
		out.resize(want);
		const ssize_t got = ::pread(fd, out.data(), want, start);
		out.resize(got > 0 ? static_cast<size_t>(got) : 0u);
		if (start > 0) { /* the cut may have torn the first line: drop it */
			if (const size_t nl = out.find('\n'); nl != std::string::npos)
				out.erase(0u, nl + 1u);
		}
	}
	::close(fd);
	while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' '))
		out.pop_back();
	return out;
}

/* ---- production child operations -------------------------------------------------------------- */

namespace {

struct PosixState {
	InstallPaths paths;
	std::string runtime_dir;
	PosixChildOptions opts;
	std::mutex mu;
	std::vector<RouterDeviceConfig> devices;
	AutoPolicy policy = AutoPolicy::HipFirst;
	bool experimental_multi_egpu = false;
	std::map<pid_t, std::string> port_files; /* running child -> port file to remove on stop */
	std::atomic<bool> cancelled{false};
};

int mkdir_p(const std::string &dir, mode_t mode)
{
	if (dir.empty())
		return -EINVAL;
	for (size_t pos = 1u; pos <= dir.size(); ++pos) {
		if (pos == dir.size() || dir[pos] == '/') {
			const std::string part = dir.substr(0u, pos);
			if (::mkdir(part.c_str(), mode) != 0 && errno != EEXIST)
				return -errno;
		}
	}
	struct stat st{};
	return (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : -ENOTDIR;
}

void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

uint16_t read_port_file(const std::string &path)
{
	const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return 0u;
	char          buf[32];
	const ssize_t n = ::read(fd, buf, sizeof(buf) - 1u);
	::close(fd);
	if (n <= 0)
		return 0u;
	buf[n]       = '\0';
	char *end    = nullptr;
	const long v = std::strtol(buf, &end, 10);
	return (end == buf || v < 1 || v > 65535) ? 0u : static_cast<uint16_t>(v);
}

/* GET `path` on the loopback child, with its bearer token unless `token` is empty: the HTTP
 * status, or a negated errno. */
int http_get_status(uint16_t port, const char *path, const std::string &token, int timeout_ms)
{
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	auto       remaining = [&]() {
		return static_cast<int>(std::max<int64_t>(
			0, std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now())
				   .count()));
	};
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return -errno;
	int one = 1;
	::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
	sockaddr_in addr{};
	addr.sin_family      = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port        = htons(port);
	auto done = [&](int rc) {
		::close(fd);
		return rc;
	};
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		if (errno != EINPROGRESS)
			return done(-errno);
		pollfd pfd{fd, POLLOUT, 0};
		if (::poll(&pfd, 1, remaining()) <= 0)
			return done(-ETIMEDOUT);
		int       soerr = 0;
		socklen_t len   = sizeof(soerr);
		::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &len);
		if (soerr != 0)
			return done(-soerr);
	}
	std::string req = std::string("GET ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n";
	if (!token.empty())
		req += "Authorization: Bearer " + token + "\r\n";
	req += "Connection: close\r\n\r\n";
	if (!http::send_all_fd(fd, req.data(), req.size(), remaining()))
		return done(remaining() <= 0 ? -ETIMEDOUT : -EPIPE);
	std::string io_buf;
	http::HttpResponseHead head;
	const int rc = http::read_http_response_head(fd, io_buf, head, remaining(), nullptr);
	return done(rc == 0 ? head.status_code : rc);
}

/*
 * Readiness of the child on `port`: the public GET /health answers 200 once the model is loaded,
 * then one GET /v1/models with the child's bearer token must answer 200 too - proof that the
 * listener is the child holding `token`. Returns 1 when ready, 0 when not ready yet, or -EACCES
 * when the listener rejects the token (it will never become ready for us).
 */
int probe_child_health(uint16_t port, const std::string &token, int timeout_ms)
{
	if (http_get_status(port, "/health", std::string(), timeout_ms) != 200)
		return 0;
	const int status = http_get_status(port, "/v1/models", token, timeout_ms);
	if (status == 200)
		return 1;
	return (status == 401 || status == 403) ? -EACCES : 0;
}

/* SIGTERM to the child's process group, SIGKILL after the grace period, then waitpid(). */
void stop_child(pid_t pid, uint32_t grace_ms)
{
	int st = 0;
	if (::waitpid(pid, &st, WNOHANG) == pid)
		return; /* already exited; now reaped */
	::kill(-pid, SIGTERM);
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(grace_ms);
	while (std::chrono::steady_clock::now() < deadline) {
		const pid_t w = ::waitpid(pid, &st, WNOHANG);
		if (w == pid || (w < 0 && errno != EINTR))
			return;
		sleep_ms(10);
	}
	::kill(-pid, SIGKILL);
	while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {
	}
}

std::string describe_exit(int status)
{
	if (WIFEXITED(status))
		return "exited with code " + std::to_string(WEXITSTATUS(status));
	if (WIFSIGNALED(status))
		return "was killed by signal " + std::to_string(WTERMSIG(status));
	return "exited";
}

std::vector<std::string> build_child_env(const InstallPaths &paths, const std::string &token,
                                         const std::string &hip_socket_override = {},
                                         const std::string &cuda_visible_override = {})
{
	std::vector<std::string> env;
	for (char **e = *_NSGetEnviron(); e && *e; ++e) {
		/* The router's own key and CORS policy are not the child's: only the router talks to it. */
		if (std::strncmp(*e, "CINDER_API_KEY=", 15u) == 0 ||
		    std::strncmp(*e, "CINDER_CORS_ORIGIN=", 19u) == 0)
			continue;
		if (!hip_socket_override.empty() &&
		    (std::strncmp(*e, "MACRDNA_SOCKET=", 15u) == 0 ||
		     std::strncmp(*e, "CINDER_SOCKET=", 14u) == 0))
			continue;
		if (!cuda_visible_override.empty() &&
		    std::strncmp(*e, "CUDA_VISIBLE_DEVICES=", 21u) == 0)
			continue;
		env.emplace_back(*e);
	}
	auto missing = [&](const char *name) {
		const std::string prefix = std::string(name) + "=";
		for (const auto &kv : env) {
			if (kv.rfind(prefix, 0u) == 0u && kv.size() > prefix.size())
				return false;
		}
		return true;
	};
	if (missing("CINDER_HIP_LIB")) {
		if (const std::string v = find_hip_library(paths); !v.empty())
			env.push_back("CINDER_HIP_LIB=" + v);
	}
	if (missing("CINDER_HSACO")) {
		if (const std::string v = find_hsaco_file(paths); !v.empty())
			env.push_back("CINDER_HSACO=" + v);
	}
	if (!hip_socket_override.empty())
		env.push_back("MACRDNA_SOCKET=" + hip_socket_override);
	else if (missing("MACRDNA_SOCKET"))
		env.push_back("MACRDNA_SOCKET=" + default_socket_path());
	if (!cuda_visible_override.empty())
		env.push_back("CUDA_VISIBLE_DEVICES=" + cuda_visible_override);
	env.push_back("CINDER_API_KEY=" + token);
	return env;
}

int posix_spawn_child(PosixState &st, const RouterModelConfig &m, const FitPlan &plan, const std::string &token,
		      uint16_t &out_port, pid_t &out_pid, std::string &err)
{
	out_port = 0u;
	out_pid  = 0;
	if (st.cancelled.load()) {
		err = "router is shutting down";
		return -ECANCELED;
	}
	const std::string bin = find_libexec_binary(st.paths, "cinder-serve");
	if (::access(bin.c_str(), X_OK) != 0) {
		err = "cinder-serve executable not found at " + bin;
		return -ENOENT;
	}
	if (const int rc = mkdir_p(st.runtime_dir, 0700); rc != 0) {
		err = "cannot create runtime directory " + st.runtime_dir + ": " + std::strerror(-rc);
		return rc;
	}
	const std::string stem      = child_runtime_stem(m.id);
	const std::string port_file = st.runtime_dir + "/" + stem + ".port";
	const std::string log_path  = st.runtime_dir + "/" + stem + ".log";
	::unlink(port_file.c_str()); /* never mistake a previous run's port for this child's */
	const int log_fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (log_fd < 0) {
		const int e = errno;
		err = "cannot open " + log_path + ": " + std::strerror(e);
		return -e;
	}

	/* Everything the child needs is built before fork(): only async-signal-safe calls follow it. */
	std::string cal_path;
	bool no_cal = false;
	std::string hip_sock_override;
	std::string cuda_vis_override;
	RouterModelConfig eff_model = m;
	const char *parent_cvd = std::getenv("CUDA_VISIBLE_DEVICES");
	{
		std::lock_guard<std::mutex> lk(st.mu);
		cal_path = st.opts.calibration_path;
		no_cal = st.opts.no_calibration;
		auto match_dev = [&](const std::string &dev_id) {
			if (dev_id.empty())
				return;
			if (dev_id.rfind("hip:", 0u) == 0u && hip_sock_override.empty()) {
				for (const auto &dc : st.devices) {
					if (dc.id == dev_id && !dc.socket.empty()) {
						hip_sock_override = dc.socket;
						break;
					}
				}
			} else if (dev_id.rfind("cuda:", 0u) == 0u && cuda_vis_override.empty()) {
				GpuChoice dk{};
				uint32_t didx = 0u;
				if (parse_canonical_device_id(dev_id, dk, didx)) {
					cuda_vis_override = resolve_child_cuda_visible_devices(
						didx, parent_cvd);
				}
			}
		};
		match_dev(plan.first_device_id);
		match_dev(plan.second_device_id);
		if (hip_sock_override.empty() && plan.hip_bytes > 0u) {
			match_dev(m.device);
			if (hip_sock_override.empty()) {
				for (const auto &dc : st.devices) {
					if (dc.enabled && dc.kind == GpuChoice::Hip &&
					    !dc.socket.empty()) {
						hip_sock_override = dc.socket;
						break;
					}
				}
			}
		}
		apply_device_vram_budgets_to_model(eff_model, plan, HardwareProfile{}, st.devices);
	}
	std::vector<std::string> argv_s{bin};
	for (auto &a : build_child_serve_args(eff_model, plan, port_file, cal_path, no_cal))
		argv_s.push_back(std::move(a));
	std::vector<char *> argv;
	for (auto &s : argv_s)
		argv.push_back(s.data());
	argv.push_back(nullptr);
	std::vector<std::string> env_s =
		build_child_env(st.paths, token, hip_sock_override, cuda_vis_override);
	std::vector<char *>      envp;
	for (auto &s : env_s)
		envp.push_back(s.data());
	envp.push_back(nullptr);
	const int max_fd = std::min(65536, std::max(256, ::getdtablesize()));

	const pid_t pid = ::fork();
	if (pid < 0) {
		const int e = errno;
		::close(log_fd);
		err = std::string("fork() failed: ") + std::strerror(e);
		return -e;
	}
	if (pid == 0) {
		::setpgid(0, 0); /* own process group: SIGTERM / SIGKILL reach the whole child tree */
		sigset_t none;
		sigemptyset(&none);
		::pthread_sigmask(SIG_SETMASK, &none, nullptr);
		const int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0)
			::dup2(devnull, STDIN_FILENO);
		::dup2(log_fd, STDOUT_FILENO);
		::dup2(log_fd, STDERR_FILENO);
		for (int fd = 3; fd < max_fd; ++fd) /* the child must not inherit the router's sockets */
			::close(fd);
		::execve(bin.c_str(), argv.data(), envp.data());
		::_exit(127);
	}
	::close(log_fd);
	(void)::setpgid(pid, pid); /* also set from the parent so the group exists before any kill(-pid) */

	const uint64_t weight_gb =
		(plan.metal_bytes + plan.hip_bytes + plan.cuda_bytes + kGiB - 1u) / kGiB;
	const int64_t  timeout_ms =
		st.opts.startup_timeout_ms > 0u
			? static_cast<int64_t>(st.opts.startup_timeout_ms)
			: std::clamp<int64_t>(static_cast<int64_t>(30u + 6u * weight_gb) * 1000, 120000, 900000);
	const auto start = std::chrono::steady_clock::now();
	auto       finish_failure = [&](int rc, const std::string &what) {
		stop_child(pid, st.opts.stop_grace_ms);
		::unlink(port_file.c_str());
		const std::string tail = read_child_log_tail(st.runtime_dir, m.id);
		err                    = what + (tail.empty() ? std::string() : ":\n" + tail);
		return rc;
	};

	uint16_t port = 0u;
	for (;;) {
		if (st.cancelled.load())
			return finish_failure(-ECANCELED, "cancelled while waiting for cinder-serve to start");
		int         wst = 0;
		const pid_t w   = ::waitpid(pid, &wst, WNOHANG);
		if (w == pid || (w < 0 && errno != EINTR)) {
			::unlink(port_file.c_str());
			const std::string tail = read_child_log_tail(st.runtime_dir, m.id);
			err = "cinder-serve " + (w == pid ? describe_exit(wst) : std::string("is gone")) + " during startup" +
			      (tail.empty() ? std::string() : ":\n" + tail);
			return -EIO;
		}
		if (port == 0u)
			port = read_port_file(port_file);
		if (port != 0u) {
			const int ready = probe_child_health(port, token, 1000);
			if (ready > 0)
				break;
			if (ready < 0) {
				return finish_failure(ready, "cinder-serve on port " + std::to_string(port) +
								     " rejected the router's API key");
			}
		}
		const auto elapsed =
			std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start);
		if (elapsed.count() >= timeout_ms) {
			return finish_failure(-ETIMEDOUT, "timed out after " + fmt_double(static_cast<double>(timeout_ms) / 1000.0, "%.1f") +
								   "s waiting for cinder-serve to become ready");
		}
		sleep_ms(port == 0u ? 20 : 50);
	}

	{
		std::lock_guard<std::mutex> lk(st.mu);
		st.port_files[pid] = port_file;
	}
	out_port = port;
	out_pid  = pid;
	return 0;
}

void posix_stop_child(PosixState &st, pid_t pid)
{
	stop_child(pid, st.opts.stop_grace_ms);
	std::string port_file;
	{
		std::lock_guard<std::mutex> lk(st.mu);
		auto it = st.port_files.find(pid);
		if (it != st.port_files.end()) {
			port_file = std::move(it->second);
			st.port_files.erase(it);
		}
	}
	if (!port_file.empty())
		::unlink(port_file.c_str());
}

/* An exited child stays a zombie until stop_and_reap(), so the pid cannot be recycled meanwhile. */
bool posix_is_alive(pid_t pid)
{
	siginfo_t si{};
	if (::waitid(P_PID, static_cast<id_t>(pid), &si, WEXITED | WNOHANG | WNOWAIT) != 0)
		return false;
	return si.si_pid == 0;
}

HardwareProfile probe_host_hardware_with_config(const std::vector<RouterDeviceConfig> &devices,
                                                AutoPolicy policy, bool allow_multi_egpu,
                                                bool apply_gate = true)
{
	HardwareProfile hw = detect_host_hardware_profile(false, 0u, 0u, 0u);
	auto probe_hip_entry = [&](const std::string &id, uint32_t idx, const std::string &sock) {
		ExternalGpuInfo info;
		info.id = id;
		info.kind = GpuChoice::Hip;
		info.device_index = idx;
		info.socket_path = sock;
		DaemonTelemetry tel;
		if (probe_macrdnad(sock, &tel, 1000) == 0) {
			info.online = true;
			info.name = !tel.product_name.empty() ? tel.product_name : "AMD R9700";
			if (tel.has_mem && tel.vram_total_bytes > 0u) {
				info.vram_total_bytes = tel.vram_total_bytes;
				info.vram_free_bytes =
					sat_sub(tel.vram_total_bytes, tel.vram_used_bytes);
			} else {
				info.vram_total_bytes = 32ull * kGiB;
				info.vram_free_bytes = info.vram_total_bytes;
			}
			info.dart_pool_bytes = tel.dart_pool_bytes;
		}
		hw.external_gpus.push_back(std::move(info));
	};

	if (devices.empty()) {
		probe_hip_entry("hip:0", 0u, default_socket_path());
		std::vector<ExternalGpuInfo> cuda_devs;
		if (probe_cuda_devices(cuda_devs) == 0) {
			for (auto &cd : cuda_devs)
				hw.external_gpus.push_back(std::move(cd));
		}
	} else {
		bool want_cuda = false;
		for (const auto &dc : devices) {
			if (!dc.enabled)
				continue;
			GpuChoice dk = dc.kind;
			uint32_t idx = 0u;
			(void)parse_canonical_device_id(dc.id, dk, idx);
			if (dc.kind == GpuChoice::Hip) {
				const std::string sock =
					!dc.socket.empty() ? dc.socket : default_socket_path();
				probe_hip_entry(dc.id, idx, sock);
			} else if (dc.kind == GpuChoice::Cuda) {
				want_cuda = true;
			}
		}
		if (want_cuda) {
			std::vector<ExternalGpuInfo> cuda_devs;
			(void)probe_cuda_devices(cuda_devs);
			for (const auto &dc : devices) {
				if (!dc.enabled || dc.kind != GpuChoice::Cuda)
					continue;
				GpuChoice dk = dc.kind;
				uint32_t idx = 0u;
				(void)parse_canonical_device_id(dc.id, dk, idx);
				bool found = false;
				for (const auto &cd : cuda_devs) {
					if (cd.device_index == idx) {
						ExternalGpuInfo copy = cd;
						copy.id = dc.id;
						hw.external_gpus.push_back(std::move(copy));
						found = true;
						break;
					}
				}
				if (!found) {
					ExternalGpuInfo off;
					off.id = dc.id;
					off.kind = GpuChoice::Cuda;
					off.device_index = idx;
					off.online = false;
					hw.external_gpus.push_back(std::move(off));
				}
			}
		}
	}
	if (apply_gate)
		enforce_single_egpu_gate(hw, policy, allow_multi_egpu);
	else
		normalize_hardware_profile(hw);
	return hw;
}

} /* namespace */

ChildProcessOps make_posix_child_ops(const InstallPaths &paths,
				     const std::string &runtime_dir,
				     const PosixChildOptions &opts)
{
	auto st         = std::make_shared<PosixState>();
	st->paths       = paths;
	st->runtime_dir = runtime_dir;
	st->opts        = opts;

	ChildProcessOps ops;
	ops.spawn_and_wait_ready = [st](const RouterModelConfig &m, const FitPlan &plan, const std::string &token,
					uint16_t &out_port, pid_t &out_pid, std::string &err) {
		return posix_spawn_child(*st, m, plan, token, out_port, out_pid, err);
	};
	ops.stop_and_reap  = [st](pid_t pid) { posix_stop_child(*st, pid); };
	ops.is_alive       = posix_is_alive;
	ops.probe_hardware = [st]() {
		std::vector<RouterDeviceConfig> devs;
		AutoPolicy pol = AutoPolicy::HipFirst;
		bool multi = false;
		{
			std::lock_guard<std::mutex> lk(st->mu);
			devs = st->devices;
			pol = st->policy;
			multi = st->experimental_multi_egpu;
		}
		/* Return raw probed device states so probe_devices_now() can preserve an
		 * already-active eGPU when a second eGPU attaches under !experimental_multi_egpu. */
		return probe_host_hardware_with_config(devs, pol, multi, /*apply_gate=*/false);
	};
	ops.probe_hardware_for_config = [](const std::vector<RouterDeviceConfig> &devices,
	                                   AutoPolicy policy, bool experimental_multi_egpu) {
		return probe_host_hardware_with_config(devices, policy, experimental_multi_egpu,
		                                       /*apply_gate=*/true);
	};
	ops.update_device_config = [st](const std::vector<RouterDeviceConfig> &devices,
	                                AutoPolicy policy, bool experimental_multi_egpu) {
		std::lock_guard<std::mutex> lk(st->mu);
		st->devices = devices;
		st->policy = policy;
		st->experimental_multi_egpu = experimental_multi_egpu;
	};
	ops.inspect_model  = [](const std::string &path, KvCacheType k, KvCacheType v, ModelFootprint &out,
				std::string *err) { return inspect_model_footprint(path, k, v, out, err); };
	ops.inspect_model_isq = [](const RouterModelConfig &m, const HardwareProfile &hw,
	                           AutoPolicy policy, uint64_t locked_metal, uint64_t locked_hip,
	                           uint64_t locked_cuda, ModelFootprint &out,
	                           std::string &out_resolved_weights, std::string *err) -> int {
		IsqOptions isq{};
		if (!parse_isq_option(m.weights, isq)) {
			if (err)
				*err = "invalid weights option: " + m.weights;
			return -EINVAL;
		}
		const KvCacheType kv_k = m.kv_type_k.value_or(KvCacheType::F16);
		const KvCacheType kv_v = m.kv_type_v.value_or(KvCacheType::F16);
		const RecurrentStateFormat state_fmt =
			resolve_router_extra_overrides(m).state_format;
		if (!isq.is_auto) {
			out_resolved_weights = isq_scheme_name(isq.scheme);
			return inspect_model_footprint(m.model_path, kv_k, kv_v, out, err,
			                               state_fmt, isq);
		}
		std::unique_ptr<ModelStore> store;
		int rc = open_model_store(m.model_path, store, err, ModelStoreOpenMode::Metadata);
		if (rc != 0 || !store)
			return rc != 0 ? rc : -EIO;
		ModelConfig cfg;
		rc = store->parse_model_config(cfg, err);
		if (rc != 0)
			return rc;
		uint64_t extra_vision_bytes = 0u;
		if (m.vision_gpu != "disabled" && !m.mmproj_path.empty()) {
			rc = inspect_mmproj_vision_bytes(m.mmproj_path, extra_vision_bytes, err);
			if (rc != 0)
				return rc;
		}
		bool d2_sized = false;
		bool d2_kv_paged = false;
		uint64_t d2_bytes = 0u;
		uint64_t d2_kv_bytes = 0u;
		uint32_t d2_verify_rows = 0u;
		rc = inspect_router_drafter(m, kv_k, kv_v, /*require_on_disk=*/true, d2_sized,
		                            d2_bytes, d2_kv_bytes, d2_kv_paged, err,
		                            &d2_verify_rows);
		if (rc != 0)
			return rc;

		ModelFootprint lora_delta;
		if (!m.loras.empty()) {
			lora_delta.per_layer_bytes.assign(cfg.n_layers, 0u);
			rc = apply_loras_footprint(m.loras, lora_delta, err);
			if (rc != 0)
				return rc;
		}

		FitRequest base_req = make_fit_request(
			m, ModelFootprint{}, policy, locked_metal, locked_hip, d2_sized, d2_bytes,
			d2_kv_bytes, 0.0f, FitCalibrationHint{}, false, d2_verify_rows, d2_kv_paged,
			locked_cuda, m.device);
		AutoIsqExtraFootprint extras{};
		extras.external_mmproj_bytes = extra_vision_bytes;
		extras.lora_delta = m.loras.empty() ? nullptr : &lora_delta;
		extras.build_request = [&](const ModelFootprint &fp) {
			return make_fit_request(m, fp, policy, locked_metal, locked_hip, d2_sized,
			                        d2_bytes, d2_kv_bytes, 0.0f, FitCalibrationHint{},
			                        false, d2_verify_rows, d2_kv_paged, locked_cuda,
			                        m.device);
		};

		IsqScheme chosen_scheme = IsqScheme::None;
		rc = resolve_auto_isq_scheme(*store, cfg, hw, base_req, isq, chosen_scheme, nullptr,
		                             state_fmt, 0u, &extras, &out);
		if (rc != 0)
			return rc;
		out_resolved_weights = isq_scheme_name(chosen_scheme);
		return 0;
	};
	ops.now_ms         = steady_now_ms;
	ops.cancel_spawns  = [st]() { st->cancelled.store(true); };
	ops.update_calibration_options = [st](const std::string &cal_path, bool no_cal) {
		std::lock_guard<std::mutex> lk(st->mu);
		st->opts.calibration_path = cal_path;
		st->opts.no_calibration = no_cal;
	};
	return ops;
}

} /* namespace cinder::cli */
