/*
 * Cinder: engine/model_session_bootstrap.h
 *
 * Shared model probing, TTS architecture override validation, single-device
 * STT/TTS fit resolution, --estimate-only fit planning, and modality backend
 * factories shared by cinder-infer, cinder-serve, and CinderServer.
 */
#ifndef CINDER_ENGINE_MODEL_SESSION_BOOTSTRAP_H
#define CINDER_ENGINE_MODEL_SESSION_BOOTSTRAP_H

#include "engine_options.h"
#include "hip_runtime.h"
#include "kokoro_backend.h"
#include "model_config.h"
#include "model_fit.h"
#include "model_store.h"
#include "parakeet_backend.h"
#include "snac_decoder_backend.h"
#include "tts_backend.h"
#include "whisper_backend.h"

#include <cstdint>
#include <memory>
#include <string>

namespace cinder
{

struct EngineOptions;
class MetalRuntime;

struct SessionRuntimeHandles {
	MetalRuntime *metal_rt = nullptr;
	HipRuntime *hip_rt = nullptr;
	std::string hip_lib_path;
	std::string hsaco_path;
};

HipRuntimeConfig make_session_hip_runtime_config(const EngineOptions &opts);

enum class SessionModality : uint8_t {
	Llm,
	Whisper,
	Parakeet,
	OrpheusTts,
	KokoroTts,
	Qwen3Tts,
};

struct ProbedModelSession {
	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	SessionModality modality = SessionModality::Llm;
	bool isq_wrapped = false;
	bool usage_error = false;
};

/*
 * Canonical probe & override-validation order across infer, serve, and --estimate-only:
 * open_model_store(Metadata) -> parse_model_config -> tts_apply_arch_override -> classify modality.
 */
int probe_model_session(const EngineOptions &opts, ProbedModelSession &out,
                        std::string *err = nullptr);

/*
 * Single auto-fit resolver for standalone single-device STT/TTS backends
 * (Whisper, Parakeet, Kokoro, Qwen3-TTS). Rejects dual-GPU modes cleanly with -EINVAL.
 */
int resolve_single_device_modality_mode(const EngineOptions &opts, const ModelStore &store,
                                        const ModelConfig &cfg, uint64_t extra_bytes,
                                        ExecMode &out_mode, std::string *err = nullptr,
                                        std::string *out_fit_reason = nullptr,
                                        bool *out_usage_error = nullptr);

/* Unified --estimate-only fit evaluation shared by cinder-serve and CLI diagnostics. */
int evaluate_model_fit_plan(const EngineOptions &opts, ProbedModelSession &probed,
                            HardwareProfile &out_hw, ModelFootprint &out_fp, FitPlan &out_plan,
                            std::string *err = nullptr);

/* Factory helpers for STT & TTS modality backends with uniform CPU/Metal/HIP validation. */
int create_whisper_session_backend(ExecMode mode, std::unique_ptr<WhisperBackend> &out,
                                   std::string *err = nullptr,
                                   const SessionRuntimeHandles *rt = nullptr);
int create_parakeet_session_backend(ExecMode mode, std::unique_ptr<ParakeetBackend> &out,
                                    std::string *err = nullptr,
                                    const SessionRuntimeHandles *rt = nullptr);
int create_kokoro_session_backend(ExecMode mode, std::unique_ptr<KokoroBackend> &out,
                                  std::string *err = nullptr,
                                  const SessionRuntimeHandles *rt = nullptr);
int create_qwen3_tts_session_backend(ExecMode mode, std::unique_ptr<TtsBackend> &out,
                                     std::string *err = nullptr,
                                     const SessionRuntimeHandles *rt = nullptr);
int create_snac_session_backend(ExecMode mode, std::unique_ptr<SnacDecoderBackend> &out,
                                std::string *err = nullptr,
                                const SessionRuntimeHandles *rt = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_MODEL_SESSION_BOOTSTRAP_H */
