/*
 * Cinder: engine/tts_backend.h
 *
 * Format-agnostic TtsBackend interface and shared Qwen3-TTS host weight loader
 * (materializing talker.* via ModelStore::materialize_bundle() +
 * dequant_weight_row() for full ADR 0002 compliance, and loading
 * speech_tokenizer/model.safetensors decoder.* via SafetensorsHfArchive).
 */
#ifndef CINDER_ENGINE_TTS_BACKEND_H
#define CINDER_ENGINE_TTS_BACKEND_H

#include "formats/model_store.h"
#include "core/tts_config.h"

#include <cerrno>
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

struct TtsLinearF32 {
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	std::vector<float> weight; /* [out_dim, in_dim] row-major */
	std::vector<float> bias;   /* [out_dim] or empty */
};

struct TtsConv1dF32 {
	uint32_t out_channels = 0u;
	uint32_t in_channels = 0u; /* per-group in_channels when groups > 1 */
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
	std::vector<float> weight; /* [out_channels, in_channels, kernel_size] */
	std::vector<float> bias;   /* [out_channels] */
};

struct TtsConvTranspose1dF32 {
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	std::vector<float> weight; /* [in_channels, out_channels, kernel_size] */
	std::vector<float> bias;   /* [out_channels] */
};

struct TtsSnakeBetaF32 {
	std::vector<float> alpha; /* [channels], raw log-frequency (applied as exp(alpha)) */
	std::vector<float> beta;  /* [channels], raw log-magnitude (applied as exp(beta)) */
};

struct TtsQwen3LayerWeights {
	std::vector<float> input_ln;     /* [hidden] */
	std::vector<float> post_attn_ln; /* [hidden] */
	std::vector<float> q_norm;       /* [head_dim] (empty if absent, e.g. pre_transformer) */
	std::vector<float> k_norm;       /* [head_dim] (empty if absent) */
	std::vector<float> attn_scale; /* [hidden] LayerScale (pre_transformer only; empty else) */
	std::vector<float> mlp_scale;  /* [hidden] LayerScale (pre_transformer only; empty else) */
	TtsLinearF32 q_proj;
	TtsLinearF32 k_proj;
	TtsLinearF32 v_proj;
	TtsLinearF32 o_proj;
	TtsLinearF32 gate_proj;
	TtsLinearF32 up_proj;
	TtsLinearF32 down_proj;
};

struct TtsConvNeXtWeights {
	TtsConv1dF32 dwconv;       /* depthwise causal k=7, groups=dim */
	std::vector<float> norm_w; /* [dim] */
	std::vector<float> norm_b; /* [dim] */
	TtsLinearF32 pwconv1;      /* [4*dim, dim] + bias */
	TtsLinearF32 pwconv2;      /* [dim, 4*dim] + bias */
	std::vector<float> gamma;  /* [dim] */
};

struct TtsUpsampleStageWeights {
	TtsConvTranspose1dF32 conv_t; /* [latent, latent, factor], stride=factor */
	TtsConvNeXtWeights convnext;
};

struct TtsDecoderResUnitWeights {
	TtsSnakeBetaF32 act1;
	TtsConv1dF32 conv1; /* causal k=7, dilation in {1, 3, 9} */
	TtsSnakeBetaF32 act2;
	TtsConv1dF32 conv2; /* k=1 */
};

struct TtsDecoderBlockWeights {
	TtsSnakeBetaF32 snake;
	TtsConvTranspose1dF32 conv_t; /* k = 2*rate, stride = rate */
	TtsDecoderResUnitWeights res_units[3];
};

struct TtsSpeechDecoderWeights {
	/* Pre-normalized RVQ codebooks: embedding_sum / max(cluster_usage, 1e-5) */
	uint32_t vq_dim = 256u;
	std::vector<float> rvq_first_codebook; /* [codebook_size, vq_dim] */
	TtsLinearF32 rvq_first_out_proj;       /* [codebook_dim, vq_dim] */
	std::vector<std::vector<float>>
		rvq_rest_codebooks;     /* [num_code_groups - 1][codebook_size * vq_dim] */
	TtsLinearF32 rvq_rest_out_proj; /* [codebook_dim, vq_dim] */

	TtsConv1dF32 pre_conv; /* causal [latent_dim, codebook_dim, 3] */

	TtsLinearF32 pre_tf_in_proj; /* [dec_hidden, latent_dim] + bias */
	std::vector<TtsQwen3LayerWeights> pre_tf_layers;
	std::vector<float> pre_tf_norm; /* [dec_hidden] */
	TtsLinearF32 pre_tf_out_proj;   /* [latent_dim, dec_hidden] + bias */

	std::vector<TtsUpsampleStageWeights> upsample;
	TtsConv1dF32 dec_in_conv; /* causal [decoder_dim, latent_dim, 7] */
	std::vector<TtsDecoderBlockWeights> dec_blocks;
	TtsSnakeBetaF32 dec_out_snake;
	TtsConv1dF32 dec_out_conv; /* causal [1, out_dim, 7] */
};

/* ECAPA-TDNN SE-Res2Net block (speaker_encoder.blocks.{1,2,3}) */
struct TtsSeRes2NetBlockWeights {
	TtsConv1dF32 tdnn1;             /* k=1, C -> C */
	std::vector<TtsConv1dF32> res2; /* scale - 1 reflect-pad dilated k=3 convs */
	TtsConv1dF32 tdnn2;             /* k=1, C -> C */
	TtsConv1dF32 se_conv1;          /* k=1, C -> se_channels */
	TtsConv1dF32 se_conv2;          /* k=1, se_channels -> C */
};

/* ECAPA-TDNN Speaker Encoder (Base checkpoints; speaker_encoder.*) */
struct TtsSpeakerEncoderWeights {
	TtsConv1dF32 block0;                            /* reflect-pad k=5, mel_dim -> C0 */
	std::array<TtsSeRes2NetBlockWeights, 3> blocks; /* dilations 2, 3, 4 */
	TtsConv1dF32 mfa;                               /* k=1, C1+C2+C3 -> C4 */
	TtsConv1dF32 asp_tdnn;                          /* k=1, 3*C4 -> attn_channels */
	TtsConv1dF32 asp_conv;                          /* k=1, attn_channels -> C4 */
	TtsConv1dF32 fc;                                /* k=1, 2*C4 -> enc_dim */
};

/* Mimi SEANet encoder residual block */
struct TtsMimiResUnitWeights {
	TtsConv1dF32 conv1; /* causal k=3, C -> C/compress */
	TtsConv1dF32 conv2; /* causal k=1, C/compress -> C */
};

/* Mimi causal encoder transformer layer (LayerNorm + RoPE + SWA + 2-matrix GELU MLP) */
struct TtsMimiTransformerLayerWeights {
	std::vector<float> input_ln_w;
	std::vector<float> input_ln_b;
	std::vector<float> post_attn_ln_w;
	std::vector<float> post_attn_ln_b;
	std::vector<float> attn_scale;
	std::vector<float> mlp_scale;
	TtsLinearF32 q_proj;
	TtsLinearF32 k_proj;
	TtsLinearF32 v_proj;
	TtsLinearF32 o_proj;
	TtsLinearF32 fc1;
	TtsLinearF32 fc2;
};

/* Mimi 12 Hz Speech Tokenizer Encoder (speech_tokenizer/model.safetensors encoder.*) */
struct TtsSpeechEncoderWeights {
	TtsConv1dF32 in_conv; /* causal k=7, 1 -> num_filters */
	std::vector<TtsMimiResUnitWeights> res_units;
	std::vector<TtsConv1dF32> down_convs; /* causal strided k=2*r, s=r */
	TtsConv1dF32 out_conv;                /* causal k=3, C_last -> enc_hidden_size */
	std::vector<TtsMimiTransformerLayerWeights> tf_layers;
	bool has_downsample = false;
	TtsConv1dF32 downsample;         /* optional causal strided k=2*s, s=ds_stride */
	TtsLinearF32 sem_in_proj;        /* [codebook_dim, enc_hidden_size] */
	std::vector<float> sem_codebook; /* [codebook_size, codebook_dim] */
	TtsLinearF32 ac_in_proj;         /* [codebook_dim, enc_hidden_size] */
	std::vector<std::vector<float>> ac_codebooks; /* [num_code_groups - 1][cb_size * cb_dim] */
};

struct TtsHostWeights {
	/* Text embedding & 2-layer SiLU projection (used on host for prompt & step inputs) */
	std::vector<float> text_embedding; /* [text_vocab_size, text_hidden_size] */
	TtsLinearF32 text_proj_fc1;        /* [text_hidden_size, text_hidden_size] + bias */
	TtsLinearF32 text_proj_fc2;        /* [hidden_size, text_hidden_size] + bias */

	/* Talker */
	std::vector<float> talker_codec_embedding; /* [vocab_size, hidden_size] */
	std::vector<TtsQwen3LayerWeights> talker_layers;
	std::vector<float> talker_norm; /* [hidden_size] */
	TtsLinearF32 talker_codec_head; /* [vocab_size, hidden_size] */

	/* CodePredictor */
	bool has_small_to_mtp = false;
	TtsLinearF32 small_to_mtp_proj; /* [cp_hidden_size, hidden_size] + bias (1.7B) */
	std::vector<std::vector<float>>
		cp_codec_embeddings; /* [num_code_groups - 1][cp_vocab_size * hidden_size] */
	std::vector<TtsQwen3LayerWeights> cp_layers;
	std::vector<float> cp_norm; /* [cp_hidden_size] */
	std::vector<TtsLinearF32>
		cp_lm_heads; /* [num_code_groups - 1][cp_vocab_size, cp_hidden_size] */

	/* 12 Hz Speech Tokenizer Decoder */
	TtsSpeechDecoderWeights decoder;

	/* Optional Base voice-cloning encoders */
	bool has_speaker_encoder = false;
	TtsSpeakerEncoderWeights speaker_encoder;
	bool has_speech_encoder = false;
	TtsSpeechEncoderWeights speech_encoder;
};

/*
 * Materialize and dequantize `speaker_encoder.*` from `store` (supporting both
 * PyTorch [O,I,K] and MLX [O,K,I] Conv1d layouts) and `encoder.*` from
 * `<cfg.speech_tokenizer_dir>/model.safetensors`.
 */
int tts_load_speaker_encoder_weights(const ModelStore &store, const Qwen3TtsConfig &cfg,
                                     TtsSpeakerEncoderWeights &out, std::string *err = nullptr);

int tts_load_speech_encoder_weights(const Qwen3TtsConfig &cfg, TtsSpeechEncoderWeights &out,
                                    std::string *err = nullptr);

/* Pure FP32 CPU reference implementations shared by CpuTtsBackend and tests. */
int tts_cpu_extract_speaker_embedding(const Qwen3TtsConfig &cfg, const TtsSpeakerEncoderWeights &w,
                                      const float *pcm_24k, size_t n_samples,
                                      std::vector<float> &out_embedding,
                                      std::string *err = nullptr);

int tts_cpu_encode_audio_codes(const Qwen3TtsConfig &cfg, const TtsSpeechEncoderWeights &w,
                               const float *pcm_24k, size_t n_samples,
                               std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
                               std::string *err = nullptr);

/*
 * Materialize and dequantize all Qwen3-TTS `talker.*` tensors from `store` via
 * ModelStore::materialize_bundle() + dequant_weight_row(), and load the 12 Hz
 * speech tokenizer decoder from `<cfg.speech_tokenizer_dir>/model.safetensors`
 * via SafetensorsHfArchive. Backends that do not run voice-cloning encoders pass
 * `load_clone_encoders = false` to skip loading the speaker/speech-tokenizer encoders.
 */
int tts_load_host_weights(const ModelStore &store, const Qwen3TtsConfig &cfg, TtsHostWeights &out,
                          std::string *err = nullptr, bool load_clone_encoders = true);

/*
 * Load only the lightweight host-side embedding & projection tables needed by
 * Qwen3TtsEngine for prompt construction and step embedding synthesis
 * (`text_embedding`, `text_proj_fc{1,2}`, `talker_codec_embedding`, `cp_codec_embeddings`).
 */
int tts_load_embedding_tables(const ModelStore &store, const Qwen3TtsConfig &cfg,
                              TtsHostWeights &out, std::string *err = nullptr);

/* Symmetric compute backend for Qwen3-TTS Talker, CodePredictor & 12 Hz Decoder. */
class TtsBackend
{
public:
	virtual ~TtsBackend() = default;

	virtual const char *name() const = 0;
	virtual size_t memory_bytes() const = 0;

	/* Load weights and allocate reusable KV caches and scratch buffers. */
	virtual int init(const ModelStore &store, const Qwen3TtsConfig &cfg,
	                 std::string *err = nullptr) = 0;
	virtual void unload() = 0;

	/* Reset the 28-layer Talker KV cache between utterances. */
	virtual void reset_talker_kv() = 0;

	/* Reset the 5-layer CodePredictor 17-token KV cache between 12.5 Hz frames. */
	virtual void reset_code_predictor_kv() = 0;

	/*
	 * Run 28-layer Talker forward for `n_tokens` continuous input embeddings
	 * (`inputs_embeds`: `[n_tokens, hidden_size]` FP32) placed at `[start_pos, start_pos + n_tokens)`.
	 * Returns:
	 *   - `out_last_hidden`: `[hidden_size]` post-norm hidden state of the final token
	 *   - `out_logits`: `[vocab_size]` codec-0 logits for the final token
	 */
	virtual int talker_forward(const float *inputs_embeds, uint32_t n_tokens,
	                           uint32_t start_pos, std::vector<float> &out_last_hidden,
	                           std::vector<float> &out_logits, std::string *err = nullptr) = 0;

	/*
	 * Run 5-layer CodePredictor forward for `n_tokens` embeddings in Talker space
	 * (`inputs_embeds`: `[n_tokens, hidden_size]` FP32 — projected internally via
	 * `small_to_mtp_projection` when `hidden_size != cp_hidden_size`) placed at
	 * `[start_pos, start_pos + n_tokens)`, returning `[cp_vocab_size]` logits from
	 * `cp_lm_heads[group_idx]` (`group_idx` in `0 .. num_code_groups - 2`).
	 */
	virtual int code_predictor_step(const float *inputs_embeds, uint32_t n_tokens,
	                                uint32_t start_pos, uint32_t group_idx,
	                                std::vector<float> &out_logits,
	                                std::string *err = nullptr) = 0;

	/*
	 * Decode `[n_frames, num_code_groups]` discrete codec IDs (row-major: frame `t`,
	 * group `g` at `codes[t * num_code_groups + g]`) into `n_frames * decode_upsample_rate`
	 * mono FP32 samples in `[-1.0, 1.0]` at `output_sample_rate` (24 kHz).
	 */
	virtual int decode_audio_codes(const int32_t *codes, uint32_t n_frames,
	                               std::vector<float> &out_pcm_24k,
	                               std::string *err = nullptr) = 0;

	/* True if this backend loaded Base speaker_encoder + speech_tokenizer encoder weights. */
	virtual bool supports_voice_cloning() const
	{
		return false;
	}

	/*
	 * Extract an `[hidden_size]` FP32 speaker embedding from mono 24 kHz reference PCM
	 * using the ECAPA-TDNN `speaker_encoder`.
	 */
	virtual int extract_speaker_embedding(const float *pcm_24k, size_t n_samples,
	                                      std::vector<float> &out_embedding,
	                                      std::string *err = nullptr)
	{
		(void)pcm_24k;
		(void)n_samples;
		out_embedding.clear();
		if (err)
			*err = "voice cloning speaker_encoder not supported on this backend";
		return -ENOTSUP;
	}

	/*
	 * Encode mono 24 kHz reference PCM into `[out_n_frames * num_code_groups]` discrete
	 * 12.5 Hz RVQ codec IDs using the Mimi `speech_tokenizer` encoder.
	 */
	virtual int encode_audio_codes(const float *pcm_24k, size_t n_samples,
	                               std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
	                               std::string *err = nullptr)
	{
		(void)pcm_24k;
		(void)n_samples;
		out_codes.clear();
		out_n_frames = 0u;
		if (err)
			*err = "voice cloning speech_tokenizer encoder not supported on this "
			       "backend";
		return -ENOTSUP;
	}
};

std::unique_ptr<TtsBackend> create_cpu_tts_backend();
std::unique_ptr<TtsBackend> create_metal_tts_backend(MetalRuntime *shared_rt = nullptr);
std::unique_ptr<TtsBackend> create_hip_tts_backend(HipRuntime *shared_rt = nullptr,
                                                   const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_TTS_BACKEND_H */
