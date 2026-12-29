/*
 * Cinder: engine/parakeet_backend.h
 *
 * Format-agnostic ParakeetBackend interface and shared Parakeet tensor loader
 * (dequantizing once via ModelStore::materialize_bundle() + dequant_weight_row()
 * for full ADR 0002 compliance).
 */
#ifndef CINDER_ENGINE_PARAKEET_BACKEND_H
#define CINDER_ENGINE_PARAKEET_BACKEND_H

#include "formats/model_store.h"
#include "core/parakeet_config.h"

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

struct ParakeetLinearF32 {
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	std::vector<float> weight; /* [out_dim, in_dim] row-major */
	std::vector<float> bias;   /* [out_dim], zero-filled when omitted */
};

struct ParakeetLayerNormF32 {
	std::vector<float> weight; /* [d_model] */
	std::vector<float> bias;   /* [d_model] */
};

struct ParakeetConv2dF32 {
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u; /* per-group input channels (1 when depthwise) */
	uint32_t kh = 0u;
	uint32_t kw = 0u;
	uint32_t groups = 1u;
	uint32_t stride = 1u;
	uint32_t pad = 0u;
	std::vector<float> weight; /* [out_ch, in_ch, kh, kw] row-major */
	std::vector<float> bias;   /* [out_ch] */
};

struct ParakeetDepthwiseConv1dF32 {
	uint32_t channels = 0u;
	uint32_t kernel_size = 0u;
	std::vector<float> weight; /* [channels, kernel_size] (BatchNorm folded) */
	std::vector<float> bias;   /* [channels] (BatchNorm folded) */
};

struct ParakeetEncoderLayerWeights {
	ParakeetLayerNormF32 norm_ff1;
	ParakeetLinearF32 ff1_l1;
	ParakeetLinearF32 ff1_l2;

	ParakeetLayerNormF32 norm_self_att;
	ParakeetLinearF32 q_proj;
	ParakeetLinearF32 k_proj;
	ParakeetLinearF32 v_proj;
	ParakeetLinearF32 pos_proj;
	ParakeetLinearF32 out_proj;
	std::vector<float> pos_bias_u; /* [n_heads * head_dim] */
	std::vector<float> pos_bias_v; /* [n_heads * head_dim] */

	ParakeetLayerNormF32 norm_conv;
	ParakeetLinearF32 conv_pw1; /* [2 * d_model, d_model] */
	ParakeetDepthwiseConv1dF32 conv_dw;
	ParakeetLinearF32 conv_pw2; /* [d_model, d_model] */

	ParakeetLayerNormF32 norm_ff2;
	ParakeetLinearF32 ff2_l1;
	ParakeetLinearF32 ff2_l2;

	ParakeetLayerNormF32 norm_out;
};

struct ParakeetLstmLayerWeights {
	uint32_t hidden_size = 0u;
	std::vector<float> wx;   /* [4 * hidden_size, hidden_size] gate order [i, f, g, o] */
	std::vector<float> wh;   /* [4 * hidden_size, hidden_size] gate order [i, f, g, o] */
	std::vector<float> bias; /* [4 * hidden_size] */
};

struct ParakeetHostWeights {
	/* Pre-encode dw_striding 8x subsampling stem */
	ParakeetConv2dF32 pre_conv0;
	ParakeetConv2dF32 pre_conv2;
	ParakeetConv2dF32 pre_conv3;
	ParakeetConv2dF32 pre_conv5;
	ParakeetConv2dF32 pre_conv6;
	ParakeetLinearF32 pre_out; /* [d_model, C * (feat_in / 8)] */

	/* FastConformer encoder layers */
	std::vector<ParakeetEncoderLayerWeights> enc_layers;

	/* LSTM prediction network */
	std::vector<float> pred_embed; /* [(vocab_size + 1), pred_hidden] */
	std::vector<ParakeetLstmLayerWeights> pred_lstm;

	/* Joint network */
	ParakeetLinearF32 joint_enc;  /* [joint_hidden, d_model] */
	ParakeetLinearF32 joint_pred; /* [joint_hidden, pred_hidden] */
	ParakeetLinearF32 joint_out;  /* [vocab_size + 1 + num_durations, joint_hidden] */
};

/*
 * Materialize and dequantize all Parakeet tensors from `store` into FP32 host
 * structures via ModelStore::materialize_bundle() + dequant_weight_row().
 * Handles both MLX channels-last and PyTorch channels-first conv weights,
 * folds BatchNorm1d into each Conformer layer's depthwise_conv, and loads
 * both MLX (Wx/Wh/bias) and PyTorch (weight_ih_lN / weight_hh_lN) LSTM weights.
 */
int parakeet_load_host_weights(const ModelStore &store, const ParakeetConfig &cfg,
                               ParakeetHostWeights &out, std::string *err = nullptr);

/* Symmetric compute backend for Parakeet FastConformer-TDT inference. */
class ParakeetBackend
{
public:
	virtual ~ParakeetBackend() = default;

	virtual const char *name() const = 0;
	virtual size_t memory_bytes() const = 0;

	/* Load weights and allocate reusable encoder/decoder scratch buffers. */
	virtual int init(const ModelStore &store, const ParakeetConfig &cfg,
	                 std::string *err = nullptr) = 0;
	virtual void unload() = 0;

	/*
	 * Encode `mel` ([n_mels, n_frames] row-major FP32) through FastConformer
	 * subsampling + encoder layers, caching encoded frames and pre-projected
	 * joint encoder features internally. Outputs `out_enc_frames`.
	 */
	virtual int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	                       uint32_t &out_enc_frames, std::string *err = nullptr) = 0;

	/* Reset the multi-layer LSTM hidden/cell state (h=0, c=0). */
	virtual void reset_decoder_state() = 0;

	/*
	 * Advance the LSTM prediction network by one token (`token_id < 0` uses a
	 * zero input vector for SOS; `0 <= token_id <= vocab_size` looks up
	 * `pred_embed[token_id]`) and write the resulting `[pred_hidden]` vector.
	 */
	virtual int predict_step(int32_t token_id, std::vector<float> &out_pred,
	                         std::string *err = nullptr) = 0;

	/*
	 * Evaluate the Joint network at encoded frame `frame_idx` and prediction
	 * vector `pred`, returning `[vocab_size + 1 + num_durations]` FP32 logits.
	 */
	virtual int joint_step(uint32_t frame_idx, const float *pred, uint32_t pred_dim,
	                       std::vector<float> &out_logits, std::string *err = nullptr) = 0;

	/* Optional diagnostic: copy encoded hidden states `[enc_frames, d_model]` to host. */
	virtual int debug_copy_encoder_hidden(std::vector<float> &out,
	                                      std::string *err = nullptr) const
	{
		(void)out;
		if (err)
			*err = "debug_copy_encoder_hidden not implemented";
		return -ENOTSUP;
	}
};

std::unique_ptr<ParakeetBackend> create_cpu_parakeet_backend();
std::unique_ptr<ParakeetBackend> create_metal_parakeet_backend(MetalRuntime *shared_rt = nullptr);
std::unique_ptr<ParakeetBackend>
create_hip_parakeet_backend(HipRuntime *shared_rt = nullptr,
                            const HipRuntimeConfig *rt_cfg = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_PARAKEET_BACKEND_H */
