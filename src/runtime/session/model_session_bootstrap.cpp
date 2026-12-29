/*
 * Cinder: engine/model_session_bootstrap.cpp
 *
 * Shared model probing, TTS architecture override validation, single-device
 * STT/TTS fit resolution, --estimate-only fit planning, and modality backend
 * factories.
 */
#include "runtime/session/model_session_bootstrap.h"
#include "modalities/tts/kokoro/kokoro_tts_model.h"
#include "backend/metal/metal_runtime.h"
#include "modalities/tts/orpheus/orpheus_tts_model.h"
#include "modalities/stt/parakeet/parakeet_model.h"
#include "modalities/tts/qwen3/qwen3_tts_model.h"
#include "runtime/scheduler/scheduler.h"
#include "modalities/stt/whisper/whisper_model.h"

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

const char *session_modality_name(SessionModality mod)
{
	switch (mod) {
	case SessionModality::Llm:
		return "llm";
	case SessionModality::Whisper:
		return "whisper";
	case SessionModality::Parakeet:
		return "parakeet";
	case SessionModality::OrpheusTts:
		return "orpheus_tts";
	case SessionModality::KokoroTts:
		return "kokoro";
	case SessionModality::Qwen3Tts:
		return "qwen3_tts";
	}
	return "unknown";
}

bool modality_requires_hip_memset(SessionModality mod)
{
	return mod != SessionModality::KokoroTts && mod != SessionModality::OrpheusTts;
}

HipRuntimeConfig build_session_hip_runtime_config(const std::string &hip_lib_path,
                                                  const std::string &hsaco_path,
                                                  bool require_memset)
{
	HipRuntimeConfig cfg{};
	cfg.lib_path = hip_lib_path;
	cfg.module_path = hsaco_path;
	cfg.require_memset = require_memset;
	return cfg;
}

int validate_borrowed_hip_rt(const HipRuntime *rt, const char *label, bool require_memset,
                             std::string *err)
{
	if (!rt)
		return 0;
	if (!rt->ready()) {
		set_err(err, std::string(label) + ": borrowed HipRuntime is not ready");
		return -ENODEV;
	}
	if (require_memset && !rt->has_memset()) {
		set_err(err, std::string(label) + ": borrowed HipRuntime lacks hipMemsetAsync");
		return -ENOSYS;
	}
	return 0;
}

template <typename Backend, typename CpuFn, typename MetalFn, typename HipFn>
int create_single_device_backend(ExecMode mode, const char *label, bool require_memset,
                                 CpuFn create_cpu, MetalFn create_metal, HipFn create_hip,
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
		HipRuntime *shared_rt = rt ? rt->hip_rt : nullptr;
		const int vrc = validate_borrowed_hip_rt(shared_rt, label, require_memset, err);
		if (vrc != 0)
			return vrc;
		const HipRuntimeConfig cfg = build_session_hip_runtime_config(
			rt ? rt->hip_lib_path : std::string(), rt ? rt->hsaco_path : std::string(),
			require_memset);
		const HipRuntimeConfig *cfg_ptr =
			(!shared_rt && (!cfg.lib_path.empty() || !cfg.module_path.empty()))
				? &cfg
				: nullptr;
		be = create_hip(shared_rt, cfg_ptr);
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

SessionRuntimeOwner::SessionRuntimeOwner() = default;
SessionRuntimeOwner::~SessionRuntimeOwner() = default;
SessionRuntimeOwner::SessionRuntimeOwner(SessionRuntimeOwner &&) noexcept = default;
SessionRuntimeOwner &SessionRuntimeOwner::operator=(SessionRuntimeOwner &&) noexcept = default;

void SessionRuntimeOwner::flush_residency()
{
	if (metal_rt_)
		metal_rt_->flush_residency();
}

void SessionRuntimeOwner::reset()
{
	metal_rt_.reset();
	hip_rt_.reset();
	hip_lib_path_.clear();
	hsaco_path_.clear();
}

MetalRuntime *SessionRuntimeOwner::ensure_metal_rt(std::string *err, int *out_rc)
{
	if (out_rc)
		*out_rc = 0;
	if (metal_rt_ && metal_rt_->ready())
		return metal_rt_.get();
	auto rt = std::make_unique<MetalRuntime>();
	MetalRuntimeConfig rcfg{};
	rcfg.residency_label = "cinder-speech";
	const int rc = rt->init(rcfg, err);
	if (rc != 0) {
		if (out_rc)
			*out_rc = rc;
		return nullptr;
	}
	metal_rt_ = std::move(rt);
	return metal_rt_.get();
}

HipRuntime *SessionRuntimeOwner::ensure_hip_rt(const std::string &hip_lib_path,
                                               const std::string &hsaco_path, bool require_memset,
                                               std::string *err, int *out_rc)
{
	if (out_rc)
		*out_rc = 0;
	if (hip_rt_ && hip_rt_->ready()) {
		if (hip_lib_path_ != hip_lib_path || hsaco_path_ != hsaco_path) {
			set_err(err, "SessionRuntimeOwner: active HipRuntime uses a different "
			             "hip_lib_path or hsaco_path; destroy live borrowers and "
			             "call reset() before reinitializing");
			if (out_rc)
				*out_rc = -EBUSY;
			return nullptr;
		}
		if (require_memset && !hip_rt_->has_memset()) {
			set_err(err, "SessionRuntimeOwner: active HipRuntime lacks hipMemsetAsync; "
			             "destroy live borrowers and call reset() before requiring "
			             "memset");
			if (out_rc)
				*out_rc = -EBUSY;
			return nullptr;
		}
		return hip_rt_.get();
	}
	auto rt = std::make_unique<HipRuntime>();
	const HipRuntimeConfig rcfg =
		build_session_hip_runtime_config(hip_lib_path, hsaco_path, require_memset);
	const int rc = rt->init(rcfg, err);
	if (rc != 0) {
		if (out_rc)
			*out_rc = rc;
		return nullptr;
	}
	hip_rt_ = std::move(rt);
	hip_lib_path_ = hip_lib_path;
	hsaco_path_ = hsaco_path;
	return hip_rt_.get();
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

	out_plan = plan_live_explicit_fit(out_fp, out_hw, freq);
	return 0;
}

int create_whisper_session_backend(ExecMode mode, std::unique_ptr<WhisperBackend> &out,
                                   std::string *err, const SessionRuntimeHandles *rt)
{
	return create_single_device_backend(
		mode, "Whisper speech-to-text", /*require_memset=*/true,
		[]() { return create_cpu_whisper_backend(); },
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
		mode, "Parakeet speech-to-text", /*require_memset=*/true,
		[]() { return create_cpu_parakeet_backend(); },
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
		mode, "Kokoro-82M text-to-speech", /*require_memset=*/false,
		[]() { return create_cpu_kokoro_backend(); },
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
		mode, "Qwen3-TTS text-to-speech", /*require_memset=*/true,
		[]() { return create_cpu_tts_backend(); },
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
		mode, "SNAC 24 kHz decoder", /*require_memset=*/false,
		[]() { return create_cpu_snac_decoder_backend(); },
		[](MetalRuntime *mrt) { return create_metal_snac_decoder_backend(mrt); },
		[](HipRuntime *hrt, const HipRuntimeConfig *rcfg) {
			return create_hip_snac_decoder_backend(hrt, rcfg);
		},
		rt, out, err);
}

int resolve_orpheus_snac_path(const EngineOptions &opts, const ProbedModelSession &probed,
                              std::string &out_snac_path, std::string *err)
{
	out_snac_path.clear();
	if (probed.modality != SessionModality::OrpheusTts) {
		set_err(err, "model is not an Orpheus-3B TTS checkpoint");
		return -EINVAL;
	}
	return snac_resolve_model_path(opts.snac_model_path, probed.cfg.orpheus.model_dir,
	                               out_snac_path, err);
}

ExecMode resolve_orpheus_snac_mode(ExecMode llm_mode)
{
	return (llm_mode == ExecMode::SingleCpu || llm_mode == ExecMode::SingleHip)
	               ? llm_mode
	               : ExecMode::SingleMetal;
}

int prepare_orpheus_snac_runtime(const EngineOptions &opts, DualGpuEngine &llm_engine,
                                 SessionRuntimeHandles &out_rt, std::string *err)
{
	out_rt = SessionRuntimeHandles{};
	out_rt.hip_lib_path = opts.hip_lib_path;
	out_rt.hsaco_path = opts.hsaco_path;
	const ExecMode snac_mode = resolve_orpheus_snac_mode(llm_engine.options().mode);
	if (snac_mode == ExecMode::SingleMetal) {
		out_rt.metal_rt = llm_engine.ensure_snac_metal_rt(err);
		if (!out_rt.metal_rt)
			return -ENODEV;
	} else if (snac_mode == ExecMode::SingleHip) {
		out_rt.hip_rt = llm_engine.ensure_snac_hip_rt(err);
		if (!out_rt.hip_rt)
			return -ENODEV;
	}
	return 0;
}

namespace
{

int bootstrap_speech_session_impl(const EngineOptions &opts, const ProbedModelSession &probed,
                                  SessionRuntimeOwner *rt_owner,
                                  const SessionRuntimeHandles *explicit_rt,
                                  BootstrappedSpeechSession &out, std::string *err)
{
	out = BootstrappedSpeechSession{};
	out.modality = probed.modality;

	if (probed.modality == SessionModality::OrpheusTts) {
		set_err(err, "Orpheus-3B requires bootstrap_orpheus_tts_session");
		return -EINVAL;
	}
	if (probed.modality != SessionModality::Whisper &&
	    probed.modality != SessionModality::Parakeet &&
	    probed.modality != SessionModality::KokoroTts &&
	    probed.modality != SessionModality::Qwen3Tts) {
		set_err(err, "model is not a standalone speech modality");
		return -EINVAL;
	}

	std::unique_ptr<ModelStore> store;
	int rc = open_model_store(opts.model_path, store, err, ModelStoreOpenMode::Full);
	if (rc == 0 && !store) {
		set_err(err, "failed to open model store");
		rc = -EIO;
	}
	if (rc != 0)
		return rc;

	ModelConfig cfg{};
	rc = store->parse_model_config(cfg, err);
	if (rc != 0)
		return rc;

	rc = tts_apply_arch_override(opts.tts_arch, cfg, opts.model_path, opts.snac_model_path,
	                             err);
	if (rc != 0) {
		out.usage_error = true;
		return rc;
	}

	const SessionModality mod = classify_modality(cfg);
	if (mod != probed.modality) {
		out.stt.reset();
		out.tts.reset();
		set_err(err,
		        std::string("model modality changed between probe and load (expected ") +
		                session_modality_name(probed.modality) + ", got " +
		                session_modality_name(mod) + ")");
		return -EINVAL;
	}
	out.modality = mod;
	if (mod != SessionModality::Whisper && mod != SessionModality::Parakeet &&
	    mod != SessionModality::KokoroTts && mod != SessionModality::Qwen3Tts) {
		out.stt.reset();
		out.tts.reset();
		set_err(err, "unexpected non-speech model config");
		return -EINVAL;
	}
	if (mod == SessionModality::KokoroTts && cfg.kokoro.model_dir.empty())
		cfg.kokoro.model_dir = opts.model_path;
	out.cfg = cfg;

	ExecMode chosen = opts.mode;
	rc = resolve_single_device_modality_mode(opts, *store, cfg, 0u, chosen, err,
	                                         &out.fit_reason, &out.usage_error);
	if (rc != 0)
		return rc;
	out.resolved_mode = chosen;

	SessionRuntimeHandles rt{};
	if (rt_owner) {
		rt.hip_lib_path = opts.hip_lib_path;
		rt.hsaco_path = opts.hsaco_path;
		if (chosen == ExecMode::SingleMetal) {
			int mrc = 0;
			rt.metal_rt = rt_owner->ensure_metal_rt(err, &mrc);
			if (!rt.metal_rt)
				return (mrc != 0) ? mrc : -ENODEV;
		} else if (chosen == ExecMode::SingleHip) {
			int hrc = 0;
			rt.hip_rt = rt_owner->ensure_hip_rt(opts.hip_lib_path, opts.hsaco_path,
			                                    modality_requires_hip_memset(mod), err,
			                                    &hrc);
			if (!rt.hip_rt)
				return (hrc != 0) ? hrc : -ENODEV;
		}
	} else if (explicit_rt) {
		rt = *explicit_rt;
		if (chosen == ExecMode::SingleHip) {
			const int vrc =
				validate_borrowed_hip_rt(rt.hip_rt, modality_label(cfg),
			                                 modality_requires_hip_memset(mod), err);
			if (vrc != 0)
				return vrc;
		}
	}

	if (mod == SessionModality::Parakeet) {
		std::unique_ptr<ParakeetBackend> pb;
		rc = create_parakeet_session_backend(chosen, pb, err, &rt);
		if (rc != 0) {
			if (rc == -EINVAL)
				out.usage_error = true;
			return rc;
		}
		rc = pb->init(*store, cfg.parakeet, err);
		if (rc != 0)
			return rc;
		auto peng = std::make_unique<ParakeetEngine>();
		rc = peng->init(std::move(pb), cfg.parakeet, err);
		if (rc != 0)
			return rc;
		out.stt = std::move(peng);
		return 0;
	}

	if (mod == SessionModality::Whisper) {
		Tokenizer tok;
		rc = tok.load_from_store(*store, err);
		if (rc != 0)
			return rc;
		std::unique_ptr<WhisperBackend> wb;
		rc = create_whisper_session_backend(chosen, wb, err, &rt);
		if (rc != 0) {
			if (rc == -EINVAL)
				out.usage_error = true;
			return rc;
		}
		rc = wb->init(*store, cfg.whisper, err);
		if (rc != 0)
			return rc;
		auto weng = std::make_unique<WhisperEngine>();
		rc = weng->init(std::move(wb), cfg.whisper, std::move(tok), err);
		if (rc != 0)
			return rc;
		out.stt = std::move(weng);
		return 0;
	}

	if (mod == SessionModality::KokoroTts) {
		std::unique_ptr<KokoroBackend> kb;
		rc = create_kokoro_session_backend(chosen, kb, err, &rt);
		if (rc != 0) {
			if (rc == -EINVAL)
				out.usage_error = true;
			return rc;
		}
		auto keng = std::make_unique<KokoroTtsEngine>();
		rc = keng->init(*store, cfg.kokoro, std::move(kb), err);
		if (rc != 0)
			return rc;
		out.tts = std::move(keng);
		return 0;
	}

	/* SessionModality::Qwen3Tts */
	Tokenizer tok;
	rc = tok.load_from_store(*store, err);
	if (rc != 0)
		return rc;
	std::unique_ptr<TtsBackend> tb;
	rc = create_qwen3_tts_session_backend(chosen, tb, err, &rt);
	if (rc != 0) {
		if (rc == -EINVAL)
			out.usage_error = true;
		return rc;
	}
	auto teng = std::make_unique<Qwen3TtsEngine>();
	rc = teng->init(*store, cfg.tts, std::move(tok), std::move(tb), err);
	if (rc != 0)
		return rc;
	out.tts = std::move(teng);
	return 0;
}

} /* namespace */

int bootstrap_speech_session(const EngineOptions &opts, const ProbedModelSession &probed,
                             SessionRuntimeOwner &rt_owner, BootstrappedSpeechSession &out,
                             std::string *err)
{
	return bootstrap_speech_session_impl(opts, probed, &rt_owner, nullptr, out, err);
}

int bootstrap_speech_session(const EngineOptions &opts, const ProbedModelSession &probed,
                             const SessionRuntimeHandles &rt, BootstrappedSpeechSession &out,
                             std::string *err)
{
	return bootstrap_speech_session_impl(opts, probed, nullptr, &rt, out, err);
}

int bootstrap_orpheus_tts_session(const EngineOptions &opts, const ProbedModelSession &probed,
                                  const std::string &resolved_snac_path, DualGpuEngine &llm_engine,
                                  const SessionRuntimeHandles &rt, BootstrappedSpeechSession &out,
                                  std::string *err)
{
	out = BootstrappedSpeechSession{};
	out.modality = probed.modality;

	std::string snac_path = resolved_snac_path;
	if (snac_path.empty()) {
		const int rc = resolve_orpheus_snac_path(opts, probed, snac_path, err);
		if (rc != 0)
			return rc;
	} else if (probed.modality != SessionModality::OrpheusTts) {
		set_err(err, "model is not an Orpheus-3B TTS checkpoint");
		return -EINVAL;
	}

	const ExecMode chosen = llm_engine.options().mode;
	const ExecMode snac_mode = resolve_orpheus_snac_mode(chosen);
	std::unique_ptr<SnacDecoderBackend> snac;
	int rc = create_snac_session_backend(snac_mode, snac, err, &rt);
	if (rc != 0)
		return rc;
	rc = snac->init(snac_path, err);
	if (rc != 0)
		return rc;

	OrpheusTtsConfig ocfg = probed.cfg.orpheus;
	ocfg.snac_model_path = snac_path;
	const std::string blabel =
		std::string(exec_mode_name(chosen)) + "+" + (snac ? snac->name() : "none");
	OrpheusTokenStreamFn stream_fn = [&llm_engine](const OrpheusGenParams &gp,
	                                               const std::function<void(int32_t)> &on_tok,
	                                               bool &out_cancelled,
	                                               std::string *gerr) -> int {
		GenerateRequest greq;
		greq.prompt_ids = gp.prompt_ids;
		greq.max_tokens = gp.max_tokens;
		greq.temperature = gp.temperature;
		greq.top_p = gp.top_p;
		greq.repeat_penalty = gp.repeat_penalty;
		greq.seed = gp.seed;
		greq.has_seed = gp.has_seed;
		greq.cancel_flag = gp.cancel_flag;
		RunStats stats;
		const int gen_rc = llm_engine.generate(
			greq, stats, [&on_tok](int32_t tid, const std::string &) { on_tok(tid); },
			gerr);
		out_cancelled = stats.cancelled;
		return gen_rc;
	};
	auto oeng = std::make_unique<OrpheusTtsEngine>();
	rc = oeng->init_with_token_stream(llm_engine.tokenizer(), ocfg, std::move(snac),
	                                  std::move(stream_fn), blabel, err);
	if (rc != 0)
		return rc;

	out.modality = SessionModality::OrpheusTts;
	out.cfg = probed.cfg;
	out.cfg.orpheus = ocfg;
	out.resolved_mode = chosen;
	out.fit_reason = llm_engine.fit_reason();
	out.tts = std::move(oeng);
	out.usage_error = false;
	return 0;
}

} /* namespace cinder */
