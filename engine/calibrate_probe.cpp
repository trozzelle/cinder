/*
 * Cinder: engine/calibrate_probe.cpp
 *
 * Orchestrator for `cinder-infer --calibrate-probe`: runs Metal, HIP/TB5, and
 * optional model-targeted sweeps via DualGpuEngine and serializes structured JSON.
 */
#include "calibrate_probe.h"
#include "model_fit.h"
#include "model_store.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

std::string basename_of(const std::string &path)
{
	if (path.empty())
		return "model";
	size_t end = path.size();
	while (end > 0u && path[end - 1u] == '/')
		--end;
	if (end == 0u)
		return "model";
	const size_t slash = path.rfind('/', end - 1u);
	return (slash == std::string::npos) ? path.substr(0u, end)
	                                    : path.substr(slash + 1u, end - slash - 1u);
}

uint64_t j_u64(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	if (!v || !v->is_number())
		return 0u;
	const int64_t i = v->as_int(-1);
	return i >= 0 ? static_cast<uint64_t>(i) : 0u;
}

double j_pos_f64(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	if (!v || !v->is_number())
		return 0.0;
	const double d = v->as_double(0.0);
	return (std::isfinite(d) && d >= 0.0) ? d : 0.0;
}

std::string j_str(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	return (v && v->is_string()) ? v->as_string() : std::string{};
}

bool j_bool(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	return (v && v->is_bool()) ? v->as_bool(false) : false;
}

int run_model_probe(const CalibrateProbeOptions &opts, const CalibrationHostFingerprint &host_fp,
                    CalibrationModelProbeRaw &out, std::string *err)
{
	out = CalibrationModelProbeRaw{};
	const std::string &model_path = opts.engine_opts.model_path;

	std::unique_ptr<ModelStore> meta_store;
	std::string serr;
	int rc = open_model_store(model_path, meta_store, &serr, ModelStoreOpenMode::Metadata);
	if (rc != 0 || !meta_store) {
		set_err(err, "failed to open model '" + model_path + "': " + serr);
		return rc != 0 ? rc : -EIO;
	}
	ModelConfig cfg{};
	rc = meta_store->parse_model_config(cfg, &serr);
	if (rc != 0) {
		set_err(err, "failed to parse model config: " + serr);
		return rc;
	}
	if (cfg.is_whisper() || cfg.is_tts() || cfg.is_bidirectional() ||
	    cfg.encoder.task != ModelTask::Generation) {
		set_err(err,
		        "model calibration is only supported for autoregressive generation models");
		return -ENOTSUP;
	}

	ModelFootprint fp;
	rc = inspect_model_footprint_store(*meta_store, cfg, opts.engine_opts.kv_type_k,
	                                   opts.engine_opts.kv_type_v, fp,
	                                   opts.engine_opts.state_format);
	if (rc != 0) {
		set_err(err, "failed to inspect model footprint");
		return rc;
	}
	meta_store.reset();

	out.model_key = make_calibration_model_key(fp.arch, fp.weight_format_label, fp.n_layers,
	                                           fp.d_model, fp.total_weight_bytes, model_path);
	out.display_name = basename_of(model_path);
	out.kv_bytes_per_token = fp.kv_bytes_per_token;

	/* Configure DualGpuEngine for single-load multi-chunk / verify-window sweeping. */
	EngineOptions eopts = opts.engine_opts;
	eopts.no_calibration = true;
	eopts.prefix_cache_slots = 0u;
	eopts.prefix_cache_disk_mb = 0u;
	eopts.max_batch_size = 1u;
	eopts.vision_gpu = VisionGpuChoice::Disabled;
	const uint32_t native_ctx = (cfg.max_seq_len > 0u) ? cfg.max_seq_len : 2048u;
	const uint32_t target_ctx = (eopts.context_len > 0u) ? eopts.context_len : 2048u;
	eopts.context_len = std::min(native_ctx, std::max<uint32_t>(target_ctx, 256u));

	if (!opts.mode_explicit) {
		/* Route --calibrate-device onto EngineOptions when --mode was not explicitly set. */
		switch (opts.device) {
		case CalibrateDeviceTarget::Metal:
			eopts.auto_mode = false;
			eopts.mode = ExecMode::SingleMetal;
			break;
		case CalibrateDeviceTarget::Hip:
			eopts.auto_mode = false;
			eopts.mode = ExecMode::SingleHip;
			break;
		case CalibrateDeviceTarget::Both: {
			uint64_t hip_total = 0u, hip_free = 0u;
			if (!probe_hip_device_vram(eopts.hip_lib_path, hip_total, hip_free)) {
				set_err(err, "--calibrate-device both requires an attached "
				             "R9700/HIP device");
				return -ENODEV;
			}
			eopts.auto_mode = true;
			eopts.auto_policy = AutoPolicy::UnifiedFirst;
			break;
		}
		case CalibrateDeviceTarget::Auto:
			eopts.auto_mode = true;
			break;
		}
	}

	const bool is_hip_mode = (!eopts.auto_mode && (eopts.mode == ExecMode::SingleHip ||
	                                               ((eopts.mode == ExecMode::PrefillDecode ||
	                                                 eopts.mode == ExecMode::PrefillAccel) &&
	                                                eopts.prefill_gpu == GpuChoice::Hip)));
	const bool is_cpu_mode = (!eopts.auto_mode && eopts.mode == ExecMode::SingleCpu);

	std::vector<uint32_t> chunk_candidates;
	if (is_cpu_mode) {
		chunk_candidates = {16u, 32u};
	} else if (is_hip_mode) {
		chunk_candidates = opts.quick ? std::vector<uint32_t>{256u, 512u, 1024u}
		                              : std::vector<uint32_t>{256u, 512u, 1024u, 2048u};
	} else {
		chunk_candidates = opts.quick ? std::vector<uint32_t>{128u, 256u, 512u}
		                              : std::vector<uint32_t>{128u, 256u, 512u, 1024u};
	}

	/* Keep candidate chunks within context length. */
	std::vector<uint32_t> valid_chunks;
	for (uint32_t c : chunk_candidates) {
		if (c <= eopts.context_len)
			valid_chunks.push_back(c);
	}
	if (valid_chunks.empty())
		valid_chunks.push_back(std::min<uint32_t>(kDefaultPrefillChunk, eopts.context_len));

	/*
	 * Try initializing with the largest candidate prefill_chunk so one load serves the
	 * entire sweep; step down if scratch exceeds device headroom.
	 */
	DualGpuEngine engine;
	bool initialized = false;
	std::string init_err;
	while (!valid_chunks.empty()) {
		eopts.prefill_chunk = valid_chunks.back();
		eopts.prefill_chunk_explicit = true;
		init_err.clear();
		rc = engine.init(eopts, &init_err);
		if (rc == 0) {
			initialized = true;
			break;
		}
		if (valid_chunks.size() == 1u)
			break;
		valid_chunks.pop_back();
	}
	if (!initialized) {
		set_err(err, "model probe engine init failed: " + init_err);
		return rc != 0 ? rc : -EIO;
	}

	const ExecMode actual_mode = engine.options().mode;
	/* Attribute chunk samples strictly to the backend that actually executes benchmark_prefill_chunk. */
	const bool prefill_on_hip = (actual_mode == ExecMode::SingleHip) ||
	                            (actual_mode == ExecMode::PrefillDecode &&
	                             engine.options().prefill_gpu == GpuChoice::Hip);
	const bool prefill_on_metal = (actual_mode == ExecMode::SingleMetal) ||
	                              (actual_mode == ExecMode::PrefillDecode &&
	                               engine.options().prefill_gpu == GpuChoice::Metal) ||
	                              (actual_mode == ExecMode::PrefillAccel &&
	                               engine.options().decode_gpu == GpuChoice::Metal);
	const bool actual_metal = (actual_mode == ExecMode::SingleMetal);
	out.device = (actual_mode == ExecMode::SingleCpu)   ? "cpu"
	             : (actual_mode == ExecMode::SingleHip) ? "hip"
	             : actual_metal                         ? "metal"
	                                                    : "both";

	const uint32_t vocab = std::max<uint32_t>(1u, engine.config().vocab_size);
	const uint32_t max_chunk_cand =
		valid_chunks.empty() ? kDefaultPrefillChunk : valid_chunks.back();
	const uint32_t base_prompt =
		is_cpu_mode ? std::min<uint32_t>(64u, engine.options().context_len)
			    : std::max<uint32_t>(opts.quick ? 512u : 1024u, max_chunk_cand);
	const uint32_t prompt_len = std::min<uint32_t>(engine.options().context_len, base_prompt);
	std::vector<int32_t> prompt_tokens(prompt_len, 0);
	for (uint32_t i = 0u; i < prompt_len; ++i)
		prompt_tokens[i] = static_cast<int32_t>((i * 131u + 7u) % vocab);

	const uint32_t pf_warmup = 1u;
	const uint32_t pf_timed = opts.quick ? 2u : 3u;

	/* 1. Prefill chunk sweep */
	uint32_t best_chunk = valid_chunks.front();
	double best_tps = 0.0;
	for (uint32_t c : valid_chunks) {
		if (c > engine.options().prefill_chunk)
			continue;
		double median_ms = 0.0;
		std::string berr;
		rc = engine.benchmark_prefill_chunk(prompt_tokens, c, engine.options().matmul_path,
		                                    pf_warmup, pf_timed, median_ms, &berr);
		if (rc != 0 || !std::isfinite(median_ms) || median_ms <= 0.0) {
			std::fprintf(stderr, "[calibrate-probe] prefill chunk %u skipped: %s\n", c,
			             berr.c_str());
			continue;
		}
		const double tps = static_cast<double>(prompt_len) / (median_ms * 1.0e-3);
		if (prefill_on_hip)
			out.hip_chunk_samples.push_back({c, tps});
		else if (prefill_on_metal || actual_mode == ExecMode::SingleCpu)
			out.metal_chunk_samples.push_back({c, tps});
		if (tps > best_tps) {
			best_tps = tps;
			best_chunk = c;
		}
		std::fprintf(stderr,
		             "[calibrate-probe] model prefill chunk=%u: %.1f tok/s (%.2f ms)\n", c,
		             tps, median_ms);
	}

	/* 2. On Metal 4 single-metal, compare WMMA vs MPP at the winning chunk */
	if (actual_metal && host_fp.supports_metal4 &&
	    best_chunk <= engine.options().prefill_chunk) {
		double wmma_ms = 0.0;
		double mpp_ms = 0.0;
		std::string berr;
		if (engine.benchmark_prefill_chunk(prompt_tokens, best_chunk, MatmulPath::Wmma,
		                                   pf_warmup, pf_timed, wmma_ms, &berr) == 0 &&
		    wmma_ms > 0.0) {
			out.metal_wmma_tps = static_cast<double>(prompt_len) / (wmma_ms * 1.0e-3);
		}
		if (engine.benchmark_prefill_chunk(prompt_tokens, best_chunk, MatmulPath::Mpp,
		                                   pf_warmup, pf_timed, mpp_ms, &berr) == 0 &&
		    mpp_ms > 0.0) {
			out.metal_mpp_tps = static_cast<double>(prompt_len) / (mpp_ms * 1.0e-3);
		}
		if (out.metal_wmma_tps > 0.0 && out.metal_mpp_tps > 0.0) {
			std::fprintf(
				stderr,
				"[calibrate-probe] model matmul_path chunk=%u: wmma=%.1f tok/s, "
				"mpp=%.1f tok/s\n",
				best_chunk, out.metal_wmma_tps, out.metal_mpp_tps);
		}
	}

	/* 3. Verify-window hold_costs sweep (M in {1, 2, 4, 6, 8, 12, 16} or {1, 4, 8, 16}) */
	const uint32_t max_m = std::min<uint32_t>(kCalHoldCostsLen, engine.options().prefill_chunk);
	const uint32_t prefix_len = std::min<uint32_t>(
		is_cpu_mode ? 8u : 64u, (engine.options().context_len > max_m)
						? (engine.options().context_len - max_m)
						: 0u);
	std::vector<int32_t> prefix_tokens(prefix_len, 0);
	for (uint32_t i = 0u; i < prefix_len; ++i)
		prefix_tokens[i] = static_cast<int32_t>((i * 29u + 3u) % vocab);

	const std::vector<uint32_t> m_list =
		opts.quick ? std::vector<uint32_t>{1u, 4u, 8u, 16u}
			   : std::vector<uint32_t>{1u, 2u, 4u, 6u, 8u, 12u, 16u};
	const uint32_t hc_warmup = opts.quick ? 1u : 2u;
	const uint32_t hc_timed = opts.quick ? 3u : 5u;

	for (uint32_t m : m_list) {
		if (m > max_m || prefix_len + m > engine.options().context_len)
			continue;
		double median_ms = 0.0;
		std::string berr;
		if (engine.benchmark_verify_window(prefix_tokens, m, hc_warmup, hc_timed, median_ms,
		                                   &berr) == 0 &&
		    std::isfinite(median_ms) && median_ms > 0.0) {
			out.hold_samples.push_back({m, median_ms});
			std::fprintf(stderr, "[calibrate-probe] verify window M=%u: %.2f ms\n", m,
			             median_ms);
		}
	}

	engine.shutdown();
	return 0;
}

} /* namespace */

bool parse_calibrate_device_target(std::string_view s, CalibrateDeviceTarget &out)
{
	if (s == "auto") {
		out = CalibrateDeviceTarget::Auto;
		return true;
	}
	if (s == "metal") {
		out = CalibrateDeviceTarget::Metal;
		return true;
	}
	if (s == "hip" || s == "r9700") {
		out = CalibrateDeviceTarget::Hip;
		return true;
	}
	if (s == "both" || s == "all") {
		out = CalibrateDeviceTarget::Both;
		return true;
	}
	return false;
}

const char *calibrate_device_target_name(CalibrateDeviceTarget d)
{
	switch (d) {
	case CalibrateDeviceTarget::Auto:
		return "auto";
	case CalibrateDeviceTarget::Metal:
		return "metal";
	case CalibrateDeviceTarget::Hip:
		return "hip";
	case CalibrateDeviceTarget::Both:
		return "both";
	}
	return "auto";
}

int run_calibrate_probe(const CalibrateProbeOptions &opts, CalibrateProbeOutput &out,
                        std::string *err)
{
	out = CalibrateProbeOutput{};

	if (opts.skip_host && opts.engine_opts.model_path.empty()) {
		set_err(err, "--skip-host-probe requires --model <path>");
		return -EINVAL;
	}

	if (!opts.skip_host) {
		out.has_host = true;
		out.host = detect_local_host_fingerprint(false, "", 0u, 0u);

		const bool want_metal = (opts.device != CalibrateDeviceTarget::Hip);
		const bool want_hip = (opts.device != CalibrateDeviceTarget::Metal);
		const bool require_hip = (opts.device == CalibrateDeviceTarget::Hip ||
		                          opts.device == CalibrateDeviceTarget::Both);

		if (want_metal) {
			std::string merr;
			const int mrc = run_metal_host_probe(opts.quick, out.host,
			                                     out.measurements.metal, &merr);
			if (mrc != 0) {
				set_err(err, "Metal host probe failed: " + merr);
				return mrc;
			}
		}

		if (want_hip) {
			std::string herr;
			const bool probe_tb5 = want_metal;
			const int hrc = run_hip_and_tb5_host_probe(
				opts.engine_opts.hip_lib_path, opts.engine_opts.hsaco_path,
				opts.quick, probe_tb5, out.host, out.measurements.hip,
				out.measurements.tb5, &herr);
			if (hrc == 0) {
				out.measurements.has_hip = true;
			} else if (require_hip) {
				set_err(err, "HIP host probe failed: " + herr);
				return hrc;
			} else {
				out.host.hip_present = false;
				out.measurements.has_hip = false;
				out.hip_note =
					herr.empty() ? "R9700 / macrdnad not available" : herr;
				std::fprintf(stderr,
				             "[calibrate-probe] R9700 unavailable (%s); continuing "
				             "with Metal-only calibration\n",
				             out.hip_note.c_str());
			}
		}
	} else {
		out.host = detect_local_host_fingerprint(false, "", 0u, 0u);
		if (opts.device != CalibrateDeviceTarget::Hip &&
		    (!opts.mode_explicit || opts.engine_opts.mode != ExecMode::SingleCpu)) {
			out.host.supports_metal4 = probe_metal4_apple10_support();
		}
	}

	if (!opts.engine_opts.model_path.empty()) {
		const int mrc = run_model_probe(opts, out.host, out.model, err);
		if (mrc != 0)
			return mrc;
		out.has_model = true;
	}

	return 0;
}

JsonValue calibrate_probe_output_to_json(const CalibrateProbeOutput &out)
{
	JsonValue root = JsonValue::make_object();
	root["has_host"] = out.has_host;
	root["has_model"] = out.has_model;
	if (!out.hip_note.empty())
		root["hip_note"] = out.hip_note;

	if (out.has_host) {
		CalibrationProfile tmp;
		tmp.host = out.host;
		tmp.measurements = out.measurements;
		const JsonValue pj = calibration_profile_to_json(tmp);
		if (const JsonValue *h = pj.find("host"))
			root["host"] = *h;
		if (const JsonValue *m = pj.find("measurements"))
			root["measurements"] = *m;
	}

	if (out.has_model) {
		JsonValue mj = JsonValue::make_object();
		mj["model_key"] = out.model.model_key;
		mj["display_name"] = out.model.display_name;
		mj["device"] = out.model.device;
		mj["kv_bytes_per_token"] = static_cast<int64_t>(out.model.kv_bytes_per_token);
		mj["metal_wmma_tps"] = out.model.metal_wmma_tps;
		mj["metal_mpp_tps"] = out.model.metal_mpp_tps;

		auto chunks_to_json = [](const std::vector<CalibrationChunkSample> &v) {
			JsonValue arr = JsonValue::make_array();
			for (const auto &s : v) {
				JsonValue o = JsonValue::make_object();
				o["chunk_size"] = s.chunk_size;
				o["prefill_tps"] = s.prefill_tps;
				arr.push_back(std::move(o));
			}
			return arr;
		};
		mj["metal_chunk_samples"] = chunks_to_json(out.model.metal_chunk_samples);
		mj["hip_chunk_samples"] = chunks_to_json(out.model.hip_chunk_samples);

		JsonValue holds = JsonValue::make_array();
		for (const auto &h : out.model.hold_samples) {
			JsonValue o = JsonValue::make_object();
			o["m_rows"] = h.m_rows;
			o["median_ms"] = h.median_ms;
			holds.push_back(std::move(o));
		}
		mj["hold_samples"] = std::move(holds);

		JsonValue pds = JsonValue::make_array();
		for (const auto &p : out.model.pd_samples) {
			JsonValue o = JsonValue::make_object();
			o["prompt_tokens"] = p.prompt_tokens;
			o["metal_local_ms"] = p.metal_local_ms;
			o["hip_offload_ms"] = p.hip_offload_ms;
			pds.push_back(std::move(o));
		}
		mj["pd_samples"] = std::move(pds);
		root["model"] = std::move(mj);
	}

	return root;
}

int calibrate_probe_output_from_json(const JsonValue &root, CalibrateProbeOutput &out,
                                     std::string *err)
{
	if (!root.is_object()) {
		set_err(err, "probe output must be a JSON object");
		return -EINVAL;
	}
	CalibrateProbeOutput res;
	res.has_host = j_bool(root, "has_host");
	res.has_model = j_bool(root, "has_model");
	res.hip_note = j_str(root, "hip_note");

	if (res.has_host) {
		JsonValue wrapper = JsonValue::make_object();
		wrapper["schema_version"] = kCalibrationSchemaVersion;
		if (const JsonValue *h = root.find("host"))
			wrapper["host"] = *h;
		if (const JsonValue *m = root.find("measurements"))
			wrapper["measurements"] = *m;
		CalibrationProfile tmp;
		const int rc = calibration_profile_from_json(wrapper, tmp, err);
		if (rc != 0)
			return rc;
		res.host = std::move(tmp.host);
		res.measurements = std::move(tmp.measurements);
	}

	if (res.has_model) {
		const JsonValue *jm = root.find("model");
		if (!jm || !jm->is_object()) {
			set_err(err, "probe output missing model object");
			return -EINVAL;
		}
		res.model.model_key = j_str(*jm, "model_key");
		res.model.display_name = j_str(*jm, "display_name");
		res.model.device = j_str(*jm, "device");
		res.model.kv_bytes_per_token = j_u64(*jm, "kv_bytes_per_token");
		res.model.metal_wmma_tps = j_pos_f64(*jm, "metal_wmma_tps");
		res.model.metal_mpp_tps = j_pos_f64(*jm, "metal_mpp_tps");

		auto parse_chunks = [](const JsonValue *arr,
		                       std::vector<CalibrationChunkSample> &dst) {
			dst.clear();
			if (!arr || !arr->is_array())
				return;
			for (const auto &it : arr->as_array()) {
				if (!it.is_object())
					continue;
				const uint64_t cs = j_u64(it, "chunk_size");
				const double tps = j_pos_f64(it, "prefill_tps");
				if (cs > 0u && cs <= 65536u && tps > 0.0)
					dst.push_back({static_cast<uint32_t>(cs), tps});
			}
		};
		parse_chunks(jm->find("metal_chunk_samples"), res.model.metal_chunk_samples);
		parse_chunks(jm->find("hip_chunk_samples"), res.model.hip_chunk_samples);

		if (const JsonValue *jh = jm->find("hold_samples"); jh && jh->is_array()) {
			for (const auto &it : jh->as_array()) {
				if (!it.is_object())
					continue;
				const uint64_t m = j_u64(it, "m_rows");
				const double ms = j_pos_f64(it, "median_ms");
				if (m >= 1u && m <= kCalHoldCostsLen && ms > 0.0)
					res.model.hold_samples.push_back(
						{static_cast<uint32_t>(m), ms});
			}
		}
		if (const JsonValue *jp = jm->find("pd_samples"); jp && jp->is_array()) {
			for (const auto &it : jp->as_array()) {
				if (!it.is_object())
					continue;
				const uint64_t pt = j_u64(it, "prompt_tokens");
				const double ml = j_pos_f64(it, "metal_local_ms");
				const double ho = j_pos_f64(it, "hip_offload_ms");
				if (pt > 0u && pt <= 1048576u && ml > 0.0 && ho > 0.0) {
					res.model.pd_samples.push_back(
						{static_cast<uint32_t>(pt), ml, ho});
				}
			}
		}
	}

	out = std::move(res);
	return 0;
}

} /* namespace cinder */
