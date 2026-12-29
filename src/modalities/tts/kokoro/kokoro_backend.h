/*
 * Cinder: engine/kokoro_backend.h
 *
 * Format-agnostic Kokoro-82M compute backend seam and voicepack loader
 * (voices/<name>.safetensors with .pt ZIP fallback).
 */
#ifndef CINDER_ENGINE_KOKORO_BACKEND_H
#define CINDER_ENGINE_KOKORO_BACKEND_H

#include "core/kokoro_config.h"
#include "formats/model_store.h"
#include "modalities/tts/core/tts_backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cinder
{

class MetalRuntime;
class HipRuntime;
struct HipRuntimeConfig;

struct KokoroVoicePack {
	uint32_t rows = 0u;
	uint32_t cols = kKokoroStyleVecCols;
	std::vector<float> data; /* [rows * cols] row-major FP32 */

	const float *row_for_phoneme_count(size_t n_phonemes) const
	{
		if (rows == 0u || data.size() < static_cast<size_t>(cols))
			return nullptr;
		const size_t idx =
			(n_phonemes == 0u) ? 0u : std::min<size_t>(n_phonemes - 1u, rows - 1u);
		return data.data() + idx * cols;
	}
};

/*
 * Load one voice or weighted blend (`"af_bella:0.6,af_heart:0.4"`) from
 * `<model_dir>/voices/<name>.safetensors` (or `.pt` ZIP fallback).
 */
int kokoro_load_voicepack(const std::string &model_dir, std::string_view voice_spec,
                          KokoroVoicePack &out, std::string &resolved_voice,
                          std::string *err = nullptr, uint32_t expected_cols = kKokoroStyleVecCols);

struct KokoroBiLstmDirWeights {
	uint32_t input_dim = 0u;
	uint32_t hidden_dim = 0u;
	std::vector<float> w_ih; /* [4*H, D] */
	std::vector<float> w_hh; /* [4*H, H] */
	std::vector<float> bias; /* [4*H] */
};

struct KokoroBiLstmWeights {
	KokoroBiLstmDirWeights fwd;
	KokoroBiLstmDirWeights bwd;
};

struct KokoroAdaLayerNormWeights {
	TtsLinearF32 fc; /* [2*C, style_dim] + bias */
	uint32_t dim = 0u;
};

struct KokoroAdainResBlkWeights {
	KokoroAdaLayerNormWeights norm1; /* AdaIN1d */
	KokoroAdaLayerNormWeights norm2; /* AdaIN1d */
	TtsConv1dF32 conv1;
	TtsConv1dF32 conv2;
	TtsConv1dF32 conv1x1;
	bool has_conv1x1 = false;
	bool upsample = false;
	TtsConvTranspose1dF32 pool; /* depthwise k=3, s=2, p=1, op=1 */
	uint32_t dim_in = 0u;
	uint32_t dim_out = 0u;
};

struct KokoroAdaINResBlock1Weights {
	uint32_t channels = 0u;
	TtsConv1dF32 convs1[3];
	TtsConv1dF32 convs2[3];
	KokoroAdaLayerNormWeights adain1[3];
	KokoroAdaLayerNormWeights adain2[3];
	std::vector<float> alpha1[3];
	std::vector<float> alpha2[3];
};

struct KokoroHostWeights {
	std::vector<float> bert_word_emb;
	std::vector<float> bert_pos_emb;
	std::vector<float> bert_toktype_emb;
	std::vector<float> bert_emb_ln_w;
	std::vector<float> bert_emb_ln_b;
	TtsLinearF32 bert_map_in;
	TtsLinearF32 bert_q;
	TtsLinearF32 bert_k;
	TtsLinearF32 bert_v;
	TtsLinearF32 bert_dense;
	std::vector<float> bert_attn_ln_w;
	std::vector<float> bert_attn_ln_b;
	TtsLinearF32 bert_ffn;
	TtsLinearF32 bert_ffn_out;
	std::vector<float> bert_full_ln_w;
	std::vector<float> bert_full_ln_b;
	TtsLinearF32 bert_encoder;

	std::vector<float> te_emb;
	std::vector<TtsConv1dF32> te_cnn;
	std::vector<std::vector<float>> te_ln_w;
	std::vector<std::vector<float>> te_ln_b;
	KokoroBiLstmWeights te_lstm;

	KokoroBiLstmWeights dur_lstms[3];
	KokoroAdaLayerNormWeights dur_adaln[3];
	KokoroBiLstmWeights pred_lstm;
	TtsLinearF32 dur_proj;
	KokoroBiLstmWeights pred_shared;
	KokoroAdainResBlkWeights f0_blks[3];
	TtsConv1dF32 f0_proj;
	KokoroAdainResBlkWeights n_blks[3];
	TtsConv1dF32 n_proj;

	TtsConv1dF32 dec_f0_conv;
	TtsConv1dF32 dec_n_conv;
	TtsConv1dF32 dec_asr_res;
	KokoroAdainResBlkWeights dec_encode;
	KokoroAdainResBlkWeights dec_decode[4];

	TtsLinearF32 gen_source_linear;
	std::vector<TtsConvTranspose1dF32> gen_ups;
	std::vector<TtsConv1dF32> gen_noise_convs;
	std::vector<KokoroAdaINResBlock1Weights> gen_noise_res;
	std::vector<KokoroAdaINResBlock1Weights> gen_resblocks;
	TtsConv1dF32 gen_conv_post;
};

/*
 * Materialize and dequantize all Kokoro-82M checkpoint weights from `store` via
 * ModelStore::materialize_bundle() + dequant_weight_row(), folding weight_norm
 * and normalizing MLX [O,K,I] / PyTorch [O,I,K] conv layouts and MLX/PyTorch
 * BiLSTM conventions into canonical FP32 host tensors.
 */
int kokoro_load_host_weights(const ModelStore &store, const KokoroConfig &cfg,
                             KokoroHostWeights &out, std::string *err = nullptr);

class KokoroBackend
{
public:
	virtual ~KokoroBackend() = default;

	virtual const char *name() const = 0;
	virtual bool is_ready() const = 0;
	virtual size_t memory_bytes() const = 0;

	/* Load weights from `store` via ModelStore::materialize_bundle() + dequant_weight_row(). */
	virtual int init(const ModelStore &store, const KokoroConfig &cfg,
	                 std::string *err = nullptr) = 0;
	virtual void unload() = 0;

	/*
	 * Synthesize one Kokoro chunk (`input_ids`: `[0, *phonemes, 0]` of length `n_tokens`,
	 * `ref_style_256`: `256` floats `[decoder_style(128), predictor_style(128)]`) into
	 * mono 24 kHz FP32 PCM samples in `[-1, 1]`. Source noise is drawn from a PRNG seeded by
	 * `noise_seed` (0 selects the fixed default seed); `zero_noise` disables it (parity tests).
	 */
	virtual int synthesize_chunk(const int32_t *input_ids, uint32_t n_tokens,
	                             const float *ref_style_256, float speed, bool zero_noise,
	                             uint64_t noise_seed, std::vector<float> &out_pcm_24k,
	                             std::string *err = nullptr) = 0;
};

std::unique_ptr<KokoroBackend> create_cpu_kokoro_backend();
std::unique_ptr<KokoroBackend> create_metal_kokoro_backend(MetalRuntime *shared_rt = nullptr);
std::unique_ptr<KokoroBackend> create_hip_kokoro_backend(HipRuntime *shared_rt = nullptr,
                                                         const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_KOKORO_BACKEND_H */
