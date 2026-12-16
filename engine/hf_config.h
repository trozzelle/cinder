/*
 * Cinder: engine/hf_config.h
 *
 * Container-agnostic HuggingFace config.json -> ModelConfig parser,
 * tokenizer.json loader, filesystem path helpers, and canonical HF -> GGML
 * tensor-name mapper shared across SafetensorsHfArchive and non-safetensors
 * stores (such as FitqStore) without cross-format container coupling.
 */
#ifndef CINDER_ENGINE_HF_CONFIG_H
#define CINDER_ENGINE_HF_CONFIG_H

#include "json.h"
#include "model_config.h"
#include "vision_config.h"

#include <cstdint>
#include <functional>
#include <string>

namespace cinder {

class Tokenizer;

bool        hf_read_file_string(const std::string &path, std::string &out);
std::string hf_join_path(const std::string &dir, const std::string &name);
std::string hf_parent_dir(const std::string &path);
std::string hf_strip_prefix(const std::string &raw);
bool        hf_is_vision_key(const std::string &raw);
bool        hf_map_vision_tensor_name(const std::string &raw, std::string &out_canon);
bool hf_is_audio_vlm_key(const std::string &raw);
bool hf_map_audio_vlm_tensor_name(const std::string &raw, std::string &out_canon);
bool hf_map_whisper_tensor_name(const std::string &raw, std::string &out_canon);
bool hf_map_parakeet_tensor_name(const std::string &raw, std::string &out_canon);
bool hf_map_qwen3_tts_tensor_name(const std::string &raw, std::string &out_canon);
bool hf_map_kokoro_tensor_name(const std::string &raw, std::string &out_canon);
bool        hf_split_quant_suffix(const std::string &name,
				  std::string &stem,
				  std::string &suffix);
uint64_t    hf_expected_in_dim_for_canonical(const std::string &canon,
					     const ModelConfig &cfg);
bool        hf_map_to_canonical(const std::string &stripped,
				const ModelConfig &cfg,
				std::string &out_canon,
				int32_t *out_expert_idx = nullptr,
				std::string *out_expert_kind = nullptr,
				uint32_t *out_expert_layer = nullptr);
bool        hf_is_zero_centered_norm(ArchKind arch, const std::string &canon);

int hf_parse_model_config_json(const JsonValue &config_json,
			       ModelConfig &out_cfg,
			       std::string *err = nullptr);

int hf_parse_vision_config(const std::string &dir_path,
			   const JsonValue &config_json,
			   VisionConfig &out_cfg,
			   std::string *err = nullptr);

int hf_parse_whisper_sidecars(const std::string &dir_path, WhisperConfig &out_cfg,
                              std::string *err = nullptr);

int hf_parse_qwen3_tts_sidecars(const std::string &dir_path, Qwen3TtsConfig &out_cfg,
                                std::string *err = nullptr);

int hf_parse_orpheus_sidecars(const std::string &dir_path, ModelConfig &out_cfg,
                              std::string *err = nullptr);

int hf_load_tokenizer_from_dir(const std::string &dir_path,
			       Tokenizer &tok,
			       std::string *err = nullptr);

/*
 * Reconcile post-load ModelConfig fields (tied embeddings, QK-norm, attention
 * output gate, MTP presence, and Qwen4 PLE layers/head_dim) against the set of
 * discovered canonical TensorViews.
 */
void hf_reconcile_model_config(
	const std::function<const TensorView *(const std::string &)> &find_tensor,
	ModelConfig &cfg);

/*
 * Reconcile ArchKind::GptOss fused-interleaved vs. split MoE layout from the
 * first MoE layer present in the store (rather than assuming layer 0 is MoE).
 */
void hf_reconcile_gptoss_moe_layout(
	const std::function<const TensorView *(const std::string &)> &find_tensor,
	ModelConfig &cfg);

} /* namespace cinder */

#endif /* CINDER_ENGINE_HF_CONFIG_H */
