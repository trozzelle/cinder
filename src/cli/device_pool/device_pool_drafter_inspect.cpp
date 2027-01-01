/*
 * Cinder CLI: src/cli/device_pool/device_pool_drafter_inspect.cpp
 *
 * LoRA, multimodal projector, speculative drafter, and recurrent-state footprint helpers.
 */
#include "cli/device_pool/internal/device_pool_internal.h"
#include "cli/cinder_router_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "fit/model_memory_geometry.h"
#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"
#include "formats/lora.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <vector>
#include "core/kv_types.h"

namespace cinder::cli::device_pool_internal
{

namespace
{

constexpr uint32_t kRouterDefaultPrefillChunk = 128u;
constexpr uint32_t kRouterMaxVerifyWindow = 16u;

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

} /* namespace */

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

int apply_router_mmproj_footprint(const std::string &mmproj_path, ModelFootprint &fp,
                                  std::string *err)
{
	if (mmproj_path.empty())
		return 0;
	uint64_t vision_bytes = 0u;
	const int rc = inspect_mmproj_vision_bytes(mmproj_path, vision_bytes, err);
	if (rc != 0)
		return rc;
	fp.shared_trunk_bytes += vision_bytes;
	fp.total_weight_bytes += vision_bytes;
	return 0;
}

int inspect_router_drafter(const RouterModelConfig &m, KvCacheType kv_k, KvCacheType kv_v,
                           bool require_on_disk, bool &out_sized, uint64_t &out_bytes,
                           uint64_t &out_kv_bytes, bool &out_kv_paged, std::string *err,
                           uint32_t *out_verify_rows)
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

} /* namespace cinder::cli::device_pool_internal */
