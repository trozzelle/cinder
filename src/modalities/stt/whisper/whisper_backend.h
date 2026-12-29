/*
 * Cinder: engine/whisper_backend.h
 *
 * Format-agnostic WhisperBackend interface and shared canonical whisper.*
 * weight loader (dequantizing once via ModelStore::materialize_bundle() +
 * dequant_weight_row() for full ADR 0002 compliance).
 */
#ifndef CINDER_ENGINE_WHISPER_BACKEND_H
#define CINDER_ENGINE_WHISPER_BACKEND_H

#include "core/audio_config.h"
#include "formats/model_store.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{

class MetalRuntime;
class HipRuntime;
struct HipRuntimeConfig;

struct WhisperLinearF32 {
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	std::vector<float> weight; /* [out_dim, in_dim] row-major */
	std::vector<float> bias;   /* [out_dim], zero-filled when omitted (e.g. k_proj) */
};

struct WhisperLayerNormF32 {
	std::vector<float> weight; /* [d_model] */
	std::vector<float> bias;   /* [d_model] */
};

struct WhisperEncoderLayerWeights {
	WhisperLayerNormF32 self_attn_ln;
	WhisperLinearF32 q_proj;
	WhisperLinearF32 k_proj;
	WhisperLinearF32 v_proj;
	WhisperLinearF32 out_proj;
	WhisperLayerNormF32 final_ln;
	WhisperLinearF32 fc1;
	WhisperLinearF32 fc2;
};

struct WhisperDecoderLayerWeights {
	WhisperLayerNormF32 self_attn_ln;
	WhisperLinearF32 self_q;
	WhisperLinearF32 self_k;
	WhisperLinearF32 self_v;
	WhisperLinearF32 self_out;
	WhisperLayerNormF32 cross_attn_ln;
	WhisperLinearF32 cross_q;
	WhisperLinearF32 cross_k;
	WhisperLinearF32 cross_v;
	WhisperLinearF32 cross_out;
	WhisperLayerNormF32 final_ln;
	WhisperLinearF32 fc1;
	WhisperLinearF32 fc2;
};

struct WhisperHostWeights {
	/* Encoder stem: conv1 [d_model, n_mels, 3] + conv2 [d_model, d_model, 3] */
	std::vector<float> conv1_w;
	std::vector<float> conv1_b;
	std::vector<float> conv2_w;
	std::vector<float> conv2_b;
	std::vector<float> enc_pos_emb; /* [max_source_positions, d_model] */
	std::vector<WhisperEncoderLayerWeights> enc_layers;
	WhisperLayerNormF32 enc_ln;

	/* Decoder */
	std::vector<float> dec_tok_emb; /* [vocab_size, d_model] */
	std::vector<float> dec_pos_emb; /* [max_target_positions, d_model] */
	std::vector<WhisperDecoderLayerWeights> dec_layers;
	WhisperLayerNormF32 dec_ln;
	std::vector<float> proj_out; /* empty when tied to dec_tok_emb */

	const std::vector<float> &lm_head_weight() const
	{
		return proj_out.empty() ? dec_tok_emb : proj_out;
	}
};

/*
 * Materialize and dequantize all canonical `whisper.*` tensors from `store`
 * into FP32 host matrices via ModelStore::materialize_bundle() + dequant_weight_row().
 * Synthesizes Whisper sinusoidal encoder positional embeddings if absent, normalizes
 * MLX [out, 3, in] Conv1d weights to [out, in, 3], and zero-fills omitted k_proj biases.
 */
int whisper_load_host_weights(const ModelStore &store, const WhisperConfig &cfg,
                              WhisperHostWeights &out, std::string *err = nullptr);

/* Symmetric compute backend for Whisper encoder-decoder inference. */
class WhisperBackend
{
public:
	virtual ~WhisperBackend() = default;

	virtual const char *name() const = 0;
	virtual size_t memory_bytes() const = 0;

	/* Load weights and allocate reusable encoder/decoder scratch & KV buffers. */
	virtual int init(const ModelStore &store, const WhisperConfig &cfg,
	                 std::string *err = nullptr) = 0;
	virtual void unload() = 0;

	/*
	 * Run Conv1d stem + bidirectional encoder over `mel` ([n_mels, n_frames] row-major FP32)
	 * and precompute cross-attention K/V projections for all decoder layers.
	 * Also resets the decoder self-attention KV cache.
	 */
	virtual int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	                       std::string *err = nullptr) = 0;

	/*
	 * Reset the decoder self-attention KV cache while keeping the encoded window's
	 * cached cross-attention K/V intact (used for temperature-fallback retries).
	 */
	virtual void reset_decoder_kv() = 0;

	/*
	 * Run decoder forward for `n_tokens` token IDs placed at positions
	 * `[start_pos, start_pos + n_tokens)`, updating the self-attention KV cache and
	 * returning FP32 logits `[vocab_size]` for the final token (`start_pos + n_tokens - 1`).
	 */
	virtual int decode_tokens(const int32_t *token_ids, uint32_t n_tokens, uint32_t start_pos,
	                          std::vector<float> &out_logits, std::string *err = nullptr) = 0;

	/* Optional diagnostic: copy current encoded hidden states `[enc_frames, d_model]` to host. */
	virtual int debug_copy_encoder_hidden(std::vector<float> &out,
	                                      std::string *err = nullptr) const
	{
		(void)out;
		if (err)
			*err = "debug_copy_encoder_hidden not implemented";
		return -ENOTSUP;
	}
};

std::unique_ptr<WhisperBackend> create_cpu_whisper_backend();
std::unique_ptr<WhisperBackend> create_metal_whisper_backend(MetalRuntime *shared_rt = nullptr);
std::unique_ptr<WhisperBackend>
create_hip_whisper_backend(HipRuntime *shared_rt = nullptr,
                           const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_WHISPER_BACKEND_H */
