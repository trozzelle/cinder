/*
 * Cinder: engine/model_session_bootstrap.cpp
 *
 * Shared model probing, TTS architecture override validation, single-device
 * STT/TTS fit resolution, --estimate-only fit planning, and modality backend
 * factories.
 */
#include "model_session_bootstrap.h"
#include "scheduler.h"

#include <cerrno>
#include <cstring>

namespace cinder
{

namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_single_device_modality_mode(ExecMode mode)
{
	return mode == ExecMode::SingleCpu || mode == ExecMode::SingleMetal ||
	       mode == ExecMode::SingleHip;
}

const char *modality_label(const ModelConfig &cfg)
{
	if (cfg.is_parakeet())
		return "Parakeet";
	if (cfg.is_whisper())
		return "Whisper";
	if (cfg.arch == ArchKind::Kokoro)
		return "Kokoro-82M";
	if (cfg.arch == ArchKind::Qwen3Tts)
		return "Qwen3-TTS";
	if (cfg.arch == ArchKind::OrpheusTts)
		return "Orpheus-3B";
	return "standalone modality";
}

SessionModality classify_modality(const ModelConfig &cfg)
{
	if (cfg.is_parakeet())
		return SessionModality::Parakeet;
	if (cfg.is_whisper())
		return SessionModality::Whisper;
	if (cfg.arch == ArchKind::OrpheusTts)
		return SessionModality::OrpheusTts;
	if (cfg.arch == ArchKind::Kokoro)
		return SessionModality::KokoroTts;
	if (cfg.arch == ArchKind::Qwen3Tts)
		return SessionModality::Qwen3Tts;
	return SessionModality::Llm;
}

template <typename Backend, typename CpuFn, typename MetalFn, typename HipFn>
int create_single_device_backend(ExecMode mode, const char *label, CpuFn create_cpu,
                                 MetalFn create_metal, HipFn create_hip,
                                 const SessionRuntimeHandles *rt, std::unique_ptr<Backend> &out,
                                 std::string *err)
{
	out.reset();
	std::unique_ptr<Backend> be;
	if (mode == ExecMode::SingleCpu) {
		be = create_cpu();
	} else if (mode == ExecMode::SingleMetal) {
		be = create_metal(rt ? rt->metal_rt : nullptr);
	} else if (mode == ExecMode::SingleHip) {
		HipRuntimeConfig cfg{};
		const HipRuntimeConfig *cfg_ptr = nullptr;
		if (rt && (!rt->hip_lib_path.empty() || !rt->hsaco_path.empty())) {
			cfg.lib_path = rt->hip_lib_path;
			cfg.module_path = rt->hsaco_path;
			cfg_ptr = &cfg;
		}
		be = create_hip(rt ? rt->hip_rt : nullptr, cfg_ptr);
	} else if (mode == ExecMode::SingleCuda) {
		set_err(err, std::string(label) + " models do not support single-cuda");
		return -ENOTSUP;
	} else {
		set_err(err, std::string(label) +
		                     " models support only single-cpu, single-metal, and "
		                     "single-hip (got " +
		                     exec_mode_name(mode) + ")");
		return -EINVAL;
	}
	if (!be) {
		set_err(err, std::string("failed to create ") + label + " backend");
		return -ENOMEM;
	}
	out = std::move(be);
	return 0;
}

} /* namespace */

HipRuntimeConfig make_session_hip_runtime_config(const EngineOptions &opts)
{
	HipRuntimeConfig cfg{};
	cfg.lib_path = opts.hip_lib_path;
	cfg.module_path = opts.hsaco_path;
	return cfg;
}

int probe_model_session(const EngineOptions &opts, ProbedModelSession &out, std::string *err)
{
	out.store.reset();
	out.cfg = ModelConfig{};
	out.modality = SessionModality::Llm;
	out.isq_wrapped = false;
	out.usage_error = false;

	int rc = open_model_store(opts.model_path, out.store, err, ModelStoreOpenMode::Metadata);
	if (rc == 0 && !out.store) {
		set_err(err, "failed to open model store");
		rc = -EIO;
	}
	if (rc != 0)
		return rc;

	rc = out.store->parse_model_config(out.cfg, err);
	if (rc != 0)
		return rc;

	rc = tts_apply_arch_override(opts.tts_arch, out.cfg, opts.model_path, opts.snac_model_path,
	                             err);
	if (rc != 0) {
		out.usage_error = true;
		return rc;
	}

	out.modality = classify_modality(out.cfg);
	return 0;
}

int resolve_single_device_modality_mode(const EngineOptions &opts, const ModelStore &store,
                                        const ModelConfig &cfg, uint64_t extra_bytes,
                                        ExecMode &out_mode, std::string *err,
                                        std::string *out_fit_reason, bool *out_usage_error)
{
	out_mode = opts.mode;
	if (out_fit_reason)
		out_fit_reason->clear();
	if (out_usage_error)
		*out_usage_error = false;

	const char *label = modality_label(cfg);
	if (!opts.auto_mode) {
		if (!is_single_device_modality_mode(opts.mode)) {
			if (out_usage_error)
				*out_usage_error = true;
			set_err(err, std::string(label) +
			                     " models support only single-cpu, single-metal, and "
			                     "single-hip (got " +
			                     exec_mode_name(opts.mode) + ")");
			return -EINVAL;
		}
		return 0;
	}

	ModelFootprint fp{};
	const int frc =
		inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, fp);
	if (frc != 0) {
		set_err(err, std::string("failed to inspect ") + label + " model footprint");
		return frc;
	}
	fp.runtime_overhead_bytes += extra_bytes;

	FitRequest freq{};
	freq.policy = opts.auto_policy;
	freq.hip_vram_budget_gb = opts.hip_vram_budget_gb;
	freq.metal_vram_budget_gb = opts.metal_vram_budget_gb;

	bool hip_avail = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	if (fit_request_needs_hip(freq))
		hip_avail = probe_hip_device_vram(opts.hip_lib_path, hip_total, hip_free);

	const HardwareProfile hw = detect_host_hardware_profile(hip_avail, hip_total, hip_free, 0u);
	const FitPlan plan = plan_model_fit(fp, hw, freq);
	if (!plan.fits) {
		set_err(err, plan.reason.empty() ? (std::string(label) +
		                                    " model does not fit available device memory")
		                                 : plan.reason);
		return -ENOMEM;
	}
	if (!is_single_device_modality_mode(plan.chosen_mode)) {
		if (out_usage_error)
			*out_usage_error = true;
		set_err(err, std::string(label) +
		                     " models support only single-cpu, single-metal, and "
		                     "single-hip (got " +
		                     exec_mode_name(plan.chosen_mode) + ")");
		return -EINVAL;
	}
	out_mode = plan.chosen_mode;
	if (out_fit_reason)
		*out_fit_reason = plan.reason;
	return 0;
}

int evaluate_model_fit_plan(const EngineOptions &opts, ProbedModelSession &probed,
                            HardwareProfile &out_hw, ModelFootprint &out_fp, FitPlan &out_plan,
                            std::string *err)
{
	if (!probed.store) {
		set_err(err, "model store is not open");
		return -EINVAL;
	}

	EngineOptions effective_opts = opts;
	uint64_t extra_vision_bytes = 0u;
	int frc = 0;
	if (!effective_opts.mmproj_path.empty() &&
	    effective_opts.vision_gpu != VisionGpuChoice::Disabled) {
		frc = inspect_mmproj_vision_bytes(effective_opts.mmproj_path, extra_vision_bytes,
		                                  err);
		if (frc != 0)
			return frc;
	}

	maybe_load_engine_calibration(*probed.store, probed.cfg, effective_opts);

	FitRequest freq;
	frc = build_engine_fit_request(effective_opts, *probed.store, probed.cfg, freq, err);
	if (frc != 0)
		return frc;

	if (effective_opts.isq.is_auto && !effective_opts.auto_mode &&
	    effective_opts.mode == ExecMode::SingleCuda) {
		set_err(err, "--weights auto is not supported for single-cuda; "
		             "specify an explicit scheme (e.g. --weights q8_0 or --weights mlx4)");
		return -ENOTSUP;
	}

	bool hip_online = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	if (fit_request_needs_hip(freq))
		hip_online =
			probe_hip_device_vram(effective_opts.hip_lib_path, hip_total, hip_free);
	out_hw = detect_host_hardware_profile(hip_online, hip_total, hip_free, 0u);

	if (effective_opts.isq.is_auto) {
		IsqScheme resolved = IsqScheme::None;
		frc = resolve_auto_isq_scheme(*probed.store, probed.cfg, out_hw, freq,
		                              effective_opts.isq, resolved, nullptr,
		                              effective_opts.state_format, extra_vision_bytes);
		if (frc != 0) {
			set_err(err, "auto ISQ resolution failed");
			return frc;
		}
		effective_opts.isq.is_auto = false;
		effective_opts.isq.scheme = resolved;
	}

	if (effective_opts.isq.scheme != IsqScheme::None && !probed.isq_wrapped) {
		probed.store = wrap_model_store_isq(std::move(probed.store), effective_opts.isq);
		probed.isq_wrapped = true;
		/* Rebuild FitRequest against the wrapped store so cross-GPU embedded MTP drafters
		 * budget post-ISQ weights identically to DualGpuEngine::init(). */
		frc = build_engine_fit_request(effective_opts, *probed.store, probed.cfg, freq,
		                               err);
		if (frc != 0)
			return frc;
	}

	out_fp = ModelFootprint{};
	frc = inspect_model_footprint_store(*probed.store, probed.cfg, effective_opts.kv_type_k,
	                                    effective_opts.kv_type_v, out_fp,
	                                    effective_opts.state_format);
	if (frc != 0) {
		set_err(err, std::strerror(-frc));
		return frc;
	}
	if (extra_vision_bytes > 0u) {
		out_fp.vision_bytes = extra_vision_bytes;
		out_fp.has_vision = true;
	}

	out_plan = plan_model_fit(out_fp, out_hw, freq);
	return 0;
}

int create_whisper_session_backend(ExecMode mode, std::unique_ptr<WhisperBackend> &out,
                                   std::string *err, const SessionRuntimeHandles *rt)
{
	return create_single_device_backend(
		mode, "Whisper speech-to-text", []() { return create_cpu_whisper_backend(); },
		[](MetalRuntime *mrt) { return create_metal_whisper_backend(mrt); },
		[](HipRuntime *hrt, const HipRuntimeConfig *rcfg) {
			return create_hip_whisper_backend(hrt, rcfg);
		},
		rt, out, err);
}

int create_parakeet_session_backend(ExecMode mode, std::unique_ptr<ParakeetBackend> &out,
                                    std::string *err, const SessionRuntimeHandles *rt)
{
	return create_single_device_backend(
		mode, "Parakeet speech-to-text", []() { return create_cpu_parakeet_backend(); },
		[](MetalRuntime *mrt) { return create_metal_parakeet_backend(mrt); },
		[](HipRuntime *hrt, const HipRuntimeConfig *rcfg) {
			return create_hip_parakeet_backend(hrt, rcfg);
		},
		rt, out, err);
}

int create_kokoro_session_backend(ExecMode mode, std::unique_ptr<KokoroBackend> &out,
                                  std::string *err, const SessionRuntimeHandles *rt)
{
	return create_single_device_backend(
		mode, "Kokoro-82M text-to-speech", []() { return create_cpu_kokoro_backend(); },
		[](MetalRuntime *mrt) { return create_metal_kokoro_backend(mrt); },
		[](HipRuntime *hrt, const HipRuntimeConfig *rcfg) {
			return create_hip_kokoro_backend(hrt, rcfg);
		},
		rt, out, err);
}

int create_qwen3_tts_session_backend(ExecMode mode, std::unique_ptr<TtsBackend> &out,
                                     std::string *err, const SessionRuntimeHandles *rt)
{
	return create_single_device_backend(
		mode, "Qwen3-TTS text-to-speech", []() { return create_cpu_tts_backend(); },
		[](MetalRuntime *mrt) { return create_metal_tts_backend(mrt); },
		[](HipRuntime *hrt, const HipRuntimeConfig *rcfg) {
			return create_hip_tts_backend(hrt, rcfg);
		},
		rt, out, err);
}

int create_snac_session_backend(ExecMode mode, std::unique_ptr<SnacDecoderBackend> &out,
                                std::string *err, const SessionRuntimeHandles *rt)
{
	return create_single_device_backend(
		mode, "SNAC 24 kHz decoder", []() { return create_cpu_snac_decoder_backend(); },
		[](MetalRuntime *mrt) { return create_metal_snac_decoder_backend(mrt); },
		[](HipRuntime *hrt, const HipRuntimeConfig *rcfg) {
			return create_hip_snac_decoder_backend(hrt, rcfg);
		},
		rt, out, err);
}

} /* namespace cinder */
