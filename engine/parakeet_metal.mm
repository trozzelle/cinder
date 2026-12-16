/*
 * Cinder: engine/parakeet_metal.mm
 *
 * MetalParakeetBackend: Apple Silicon Metal 4 / MSL backend for NVIDIA Parakeet
 * FastConformer-TDT inference. Linear weights and LSTM Wx/Wh matrices are stored
 * in FP16; Conv2d, depthwise Conv1d (BatchNorm-folded), LayerNorm, biases,
 * relative-position embeddings, and activations stay in FP32 with FP32
 * accumulation (max_abs < 5e-3 vs CpuParakeetBackend).
 *
 * Compiled with -ObjC++ -fno-objc-arc: every alloc / new* / retain has a
 * matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <macrdna/metal.h>

#include "artifact_paths.h"
#include "metal_ops_embedded.inc"
#include "parakeet_backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kLayersPerCommandBuffer = 8u;
constexpr uint32_t kMaxParakeetHeadDim = 512u;
constexpr uint32_t kGemmMinM = 8u;

struct ParakeetTransposeParams {
	uint32_t rows;
	uint32_t cols;
	uint32_t pad0;
	uint32_t pad1;
};

struct ParakeetSubsampleFlattenParams {
	uint32_t C;
	uint32_t T_enc;
	uint32_t W;
	uint32_t pad0;
};

struct ParakeetScaleParams {
	uint32_t count;
	float scale;
	uint32_t pad0;
	uint32_t pad1;
};

struct ParakeetConv2dParams {
	uint32_t in_h;
	uint32_t in_w;
	uint32_t out_h;
	uint32_t out_w;
	uint32_t in_ch;
	uint32_t out_ch;
	uint32_t kh;
	uint32_t kw;
	uint32_t groups;
	uint32_t stride;
	uint32_t pad;
	uint32_t apply_relu;
};

struct ParakeetLayerNormParams {
	uint32_t rows;
	uint32_t dim;
	uint32_t x_elem_offset;
	float eps;
};

struct ParakeetElemParams {
	uint32_t count;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct ParakeetGluParams {
	uint32_t rows;
	uint32_t dim;
	uint32_t pad0;
	uint32_t pad1;
};

struct ParakeetDwConv1dParams {
	uint32_t T;
	uint32_t channels;
	uint32_t kernel_size;
	uint32_t pad0;
};

struct ParakeetScaledResAddParams {
	uint32_t count;
	float scale;
	uint32_t pad0;
	uint32_t pad1;
};

struct ParakeetGemmParams {
	uint32_t M;
	uint32_t N;
	uint32_t K;
	uint32_t has_bias;
	uint32_t add_residual;
	uint32_t a_elem_offset;
	uint32_t pad0;
	uint32_t pad1;
};

struct ParakeetRelPosAttnParams {
	uint32_t T;
	uint32_t n_heads;
	uint32_t head_dim;
	float scale;
};

struct ParakeetLstmStepParams {
	uint32_t hidden_size;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct ParakeetJointReluParams {
	uint32_t dim;
	uint32_t enc_elem_offset;
	uint32_t pad0;
	uint32_t pad1;
};

static_assert(sizeof(ParakeetTransposeParams) % 16u == 0u);
static_assert(sizeof(ParakeetSubsampleFlattenParams) % 16u == 0u);
static_assert(sizeof(ParakeetScaleParams) % 16u == 0u);
static_assert(sizeof(ParakeetConv2dParams) % 16u == 0u);
static_assert(sizeof(ParakeetLayerNormParams) % 16u == 0u);
static_assert(sizeof(ParakeetElemParams) % 16u == 0u);
static_assert(sizeof(ParakeetGluParams) % 16u == 0u);
static_assert(sizeof(ParakeetDwConv1dParams) % 16u == 0u);
static_assert(sizeof(ParakeetScaledResAddParams) % 16u == 0u);
static_assert(sizeof(ParakeetGemmParams) % 16u == 0u);
static_assert(sizeof(ParakeetRelPosAttnParams) % 16u == 0u);
static_assert(sizeof(ParakeetLstmStepParams) % 16u == 0u);
static_assert(sizeof(ParakeetJointReluParams) % 16u == 0u);

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline void release_buf(id<MTLBuffer> &b)
{
	if (b != nil) {
		[b release];
		b = nil;
	}
}

inline void release_pso(id<MTLComputePipelineState> &p)
{
	if (p != nil) {
		[p release];
		p = nil;
	}
}

void build_rel_pos_table(uint32_t max_len, uint32_t d_model, std::vector<float> &out)
{
	const uint32_t rows = 2u * max_len - 1u;
	out.assign(static_cast<size_t>(rows) * d_model, 0.0f);
	const uint32_t half = d_model / 2u;
	const double log_scale = -std::log(10000.0) / static_cast<double>(d_model);
	for (uint32_t idx = 0u; idx < rows; ++idx) {
		const double pos = static_cast<double>(max_len - 1u) - static_cast<double>(idx);
		float *row = out.data() + static_cast<size_t>(idx) * d_model;
		for (uint32_t i = 0u; i < half; ++i) {
			const double div_term = std::exp(static_cast<double>(2u * i) * log_scale);
			const double ang = pos * div_term;
			row[2u * i] = static_cast<float>(std::sin(ang));
			row[2u * i + 1u] = static_cast<float>(std::cos(ang));
		}
	}
}

struct DevLinear {
	id<MTLBuffer> w = nil; /* [out_dim, in_dim] FP16 */
	id<MTLBuffer> b = nil; /* [out_dim] FP32 (optional) */
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
};

struct DevLayerNorm {
	id<MTLBuffer> w = nil; /* [d_model] FP32 */
	id<MTLBuffer> b = nil; /* [d_model] FP32 */
};

struct DevConv2d {
	id<MTLBuffer> w = nil; /* [out_ch, in_ch, kh, kw] FP32 */
	id<MTLBuffer> b = nil; /* [out_ch] FP32 */
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t kh = 0u;
	uint32_t kw = 0u;
	uint32_t groups = 1u;
	uint32_t stride = 1u;
	uint32_t pad = 0u;
};

struct DevDwConv1d {
	id<MTLBuffer> w = nil; /* [channels, kernel_size] FP32 */
	id<MTLBuffer> b = nil; /* [channels] FP32 */
	uint32_t channels = 0u;
	uint32_t kernel_size = 0u;
};

struct DevEncLayer {
	DevLayerNorm norm_ff1;
	DevLinear ff1_l1;
	DevLinear ff1_l2;

	DevLayerNorm norm_self_att;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear pos_proj;
	DevLinear out_proj;
	id<MTLBuffer> pos_bias_u = nil; /* [n_heads * head_dim] FP32 */
	id<MTLBuffer> pos_bias_v = nil; /* [n_heads * head_dim] FP32 */

	DevLayerNorm norm_conv;
	DevLinear conv_pw1;
	DevDwConv1d conv_dw;
	DevLinear conv_pw2;

	DevLayerNorm norm_ff2;
	DevLinear ff2_l1;
	DevLinear ff2_l2;

	DevLayerNorm norm_out;
};

struct DevLstmLayer {
	id<MTLBuffer> wx = nil; /* [4 * H, H] FP16 */
	id<MTLBuffer> wh = nil; /* [4 * H, H] FP16 */
	id<MTLBuffer> b = nil;  /* [4 * H] FP32 */
	uint32_t hidden_size = 0u;
};

struct ParakeetPsos {
	id<MTLComputePipelineState> transpose = nil;
	id<MTLComputePipelineState> conv2d = nil;
	id<MTLComputePipelineState> subsampling_flatten = nil;
	id<MTLComputePipelineState> scale = nil;
	id<MTLComputePipelineState> layernorm = nil;
	id<MTLComputePipelineState> silu = nil;
	id<MTLComputePipelineState> glu = nil;
	id<MTLComputePipelineState> dw_conv1d_silu = nil;
	id<MTLComputePipelineState> scaled_res_add = nil;
	id<MTLComputePipelineState> gemm = nil;
	id<MTLComputePipelineState> gemv = nil;
	id<MTLComputePipelineState> rel_pos_attn = nil;
	id<MTLComputePipelineState> lstm_step = nil;
	id<MTLComputePipelineState> joint_relu = nil;
};

class Cmd
{
public:
	explicit Cmd(id<MTLCommandQueue> q) : queue_(q) {}
	~Cmd()
	{
		if (enc_ != nil)
			[enc_ endEncoding];
		enc_ = nil;
		if (!cbs_.empty())
			[cbs_.back() waitUntilCompleted];
	}

	id<MTLComputeCommandEncoder> begin()
	{
		if (enc_ != nil)
			return enc_;
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return nil;
		enc_ = [cb computeCommandEncoder];
		if (enc_ == nil)
			return nil;
		cur_ = cb;
		return enc_;
	}

	void flush()
	{
		if (enc_ == nil)
			return;
		[enc_ endEncoding];
		enc_ = nil;
		[cur_ commit];
		cbs_.push_back(cur_);
		cur_ = nil;
	}

	int finish()
	{
		flush();
		int rc = 0;
		for (id<MTLCommandBuffer> cb : cbs_) {
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				NSError *e = [cb error];
				std::fprintf(stderr,
				             "MetalParakeetBackend: command buffer failed "
				             "(status=%lu): %s\n",
				             static_cast<unsigned long>([cb status]),
				             e != nil ? [[e localizedDescription] UTF8String]
				                      : "unknown error");
				rc = -EIO;
			}
		}
		cbs_.clear();
		return rc;
	}

private:
	id<MTLCommandQueue> queue_ = nil;
	id<MTLCommandBuffer> cur_ = nil;
	id<MTLComputeCommandEncoder> enc_ = nil;
	std::vector<id<MTLCommandBuffer>> cbs_;
};

class MetalParakeetBackend final : public ParakeetBackend
{
public:
	MetalParakeetBackend() = default;

	~MetalParakeetBackend() override
	{
		unload();
		shutdown();
	}

	MetalParakeetBackend(const MetalParakeetBackend &) = delete;
	MetalParakeetBackend &operator=(const MetalParakeetBackend &) = delete;

	int init_device()
	{
		if (mctx_ != nullptr)
			return 0;
		int rc = macrdna_metal_ctx_create(&mctx_);
		if (rc != 0 || mctx_ == nullptr)
			return rc != 0 ? rc : -ENODEV;
		void *raw_dev = macrdna_metal_ctx_mtl_device(mctx_);
		void *raw_queue = macrdna_metal_ctx_mtl_queue(mctx_);
		if (raw_dev == nullptr || raw_queue == nullptr) {
			shutdown();
			return -ENODEV;
		}

		@autoreleasepool {
			device_ = [static_cast<id<MTLDevice>>(raw_dev) retain];
			queue_ = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];
			dummy_ = [device_ newBufferWithLength:64u
						      options:MTLResourceStorageModeShared];
			if (dummy_ == nil) {
				rc = -ENOMEM;
			} else {
				std::memset([dummy_ contents], 0, 64u);
				rc = load_library();
				if (rc == 0)
					rc = build_pipelines();
			}
		}
		if (rc != 0)
			shutdown();
		return rc;
	}

	const char *name() const override
	{
		return "metal";
	}

	int init(const ModelStore &store, const ParakeetConfig &cfg, std::string *err) override
	{
		unload();
		if (!cfg.valid()) {
			set_err(err, "invalid ParakeetConfig");
			return -EINVAL;
		}
		if (cfg.head_dim() == 0u || cfg.head_dim() > kMaxParakeetHeadDim) {
			set_err(err, "unsupported Parakeet head_dim for Metal backend (max 512)");
			return -EINVAL;
		}
		const int drc = init_device();
		if (drc != 0) {
			set_err(err, "failed to initialize Metal device for Parakeet");
			return drc;
		}

		ParakeetHostWeights w{};
		int rc = parakeet_load_host_weights(store, cfg, w, err);
		if (rc != 0)
			return rc;

		cfg_ = cfg;
		std::vector<float> pos_table;
		build_rel_pos_table(cfg_.pos_emb_max_len, cfg_.d_model, pos_table);

		@autoreleasepool {
			rc = upload_weights(w, pos_table);
			if (rc == 0)
				rc = alloc_persistent_buffers();
		}
		if (rc != 0) {
			unload();
			set_err(err, "failed to allocate Metal Parakeet buffers");
			return rc;
		}
		enc_frames_ = 0u;
		initialized_ = true;
		reset_decoder_state();
		return 0;
	}

	int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	               uint32_t &out_enc_frames, std::string *err) override
	{
		out_enc_frames = 0u;
		if (!initialized_) {
			set_err(err, "MetalParakeetBackend not initialized");
			return -EINVAL;
		}
		if (!mel || n_mels != cfg_.feat_in || n_frames == 0u) {
			set_err(err, "invalid mel input dimensions for Parakeet encode_mel");
			return -EINVAL;
		}
		const uint32_t T_enc = cfg_.subsampled_frames(n_frames);
		if (T_enc == 0u || T_enc > cfg_.pos_emb_max_len) {
			set_err(err, "subsampled encoder length exceeds pos_emb_max_len");
			return -EINVAL;
		}

		const uint32_t h1 =
			(n_frames + 2u * pre_conv0_.pad - pre_conv0_.kh) / pre_conv0_.stride + 1u;
		const uint32_t w1 =
			(n_mels + 2u * pre_conv0_.pad - pre_conv0_.kw) / pre_conv0_.stride + 1u;
		const uint32_t h2 =
			(h1 + 2u * pre_conv2_.pad - pre_conv2_.kh) / pre_conv2_.stride + 1u;
		const uint32_t w2 =
			(w1 + 2u * pre_conv2_.pad - pre_conv2_.kw) / pre_conv2_.stride + 1u;
		const uint32_t h3 =
			(h2 + 2u * pre_conv5_.pad - pre_conv5_.kh) / pre_conv5_.stride + 1u;
		const uint32_t w3 =
			(w2 + 2u * pre_conv5_.pad - pre_conv5_.kw) / pre_conv5_.stride + 1u;

		const uint32_t C = cfg_.subsampling_conv_channels;
		const uint32_t sub_in_dim = C * w3;
		if (h3 != T_enc || sub_in_dim != pre_out_.in_dim) {
			set_err(err, "subsampling geometry mismatch");
			return -EINVAL;
		}

		/* Every 1D kernel count is a uint32_t dispatched in 256-thread groups. */
		constexpr uint64_t kMax1d = static_cast<uint64_t>(UINT32_MAX) - 255u;
		const uint64_t d64 = cfg_.d_model;
		const uint64_t counts[] = {
			static_cast<uint64_t>(n_mels) * n_frames,
			static_cast<uint64_t>(C) * T_enc * w3,
			static_cast<uint64_t>(T_enc) * d64,
			static_cast<uint64_t>(T_enc) * 2u * d64,
			static_cast<uint64_t>(T_enc) * cfg_.d_ff(),
		};
		for (uint64_t c : counts) {
			if (c > kMax1d) {
				set_err(err, "Parakeet encoder tensor exceeds 32-bit kernel "
				             "element limit");
				return -EINVAL;
			}
		}

		const size_t conv_a_elems = std::max(static_cast<size_t>(C) * h1 * w1,
		                                     static_cast<size_t>(C) * h2 * w2);
		const size_t conv_b_elems = std::max(static_cast<size_t>(n_frames) * n_mels,
		                                     static_cast<size_t>(C) * h2 * w2);
		const size_t sub_flat_elems = static_cast<size_t>(T_enc) * sub_in_dim;

		enc_frames_ = 0u;
		@autoreleasepool {
			int rc = ensure_enc_scratch(n_frames, T_enc, conv_a_elems, conv_b_elems,
			                            sub_flat_elems);
			if (rc != 0) {
				set_err(err, "failed to allocate Metal encoder scratch buffers");
				return rc;
			}

			std::memcpy([mel_buf_ contents], mel,
			            static_cast<size_t>(n_mels) * n_frames * sizeof(float));

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil) {
				set_err(err, "failed to create Metal compute command encoder");
				return -EIO;
			}

			/* Pre-encode dw_striding 8x subsampling stem */
			dispatch_transpose(enc, mel_buf_, conv_b_buf_, n_mels, n_frames);
			dispatch_conv2d(enc, conv_b_buf_, pre_conv0_, conv_a_buf_, n_frames, n_mels,
			                h1, w1, true);
			dispatch_conv2d(enc, conv_a_buf_, pre_conv2_, conv_b_buf_, h1, w1, h2, w2,
			                false);
			dispatch_conv2d(enc, conv_b_buf_, pre_conv3_, conv_a_buf_, h2, w2, h2, w2,
			                true);
			dispatch_conv2d(enc, conv_a_buf_, pre_conv5_, conv_b_buf_, h2, w2, h3, w3,
			                false);
			dispatch_conv2d(enc, conv_b_buf_, pre_conv6_, conv_a_buf_, h3, w3, h3, w3,
			                true);
			dispatch_subsampling_flatten(enc, conv_a_buf_, sub_flat_buf_, C, T_enc, w3);
			dispatch_linear(enc, sub_flat_buf_, pre_out_, enc_h_, T_enc, false);

			const uint32_t d = cfg_.d_model;
			const uint32_t d_ff = cfg_.d_ff();
			const uint32_t n_heads = cfg_.n_heads;
			const uint32_t head_dim = cfg_.head_dim();
			if (cfg_.xscaling)
				dispatch_scale(enc, enc_h_, T_enc * d,
				               std::sqrt(static_cast<float>(d)));

			const uint32_t pos_len = 2u * T_enc - 1u;
			const uint32_t pos_start_elem = (cfg_.pos_emb_max_len - T_enc) * d;

			for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
				if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil) {
						set_err(err,
						        "failed to create Metal compute command "
						        "encoder");
						return -EIO;
					}
				}
				const DevEncLayer &lw = enc_layers_[l];

				/* 1. FFN1 (Macaron half-step) */
				dispatch_layernorm(enc, enc_h_, lw.norm_ff1, enc_norm_, T_enc, d);
				dispatch_linear(enc, enc_norm_, lw.ff1_l1, enc_ff_mid_, T_enc,
				                false);
				dispatch_silu(enc, enc_ff_mid_, T_enc * d_ff);
				dispatch_linear(enc, enc_ff_mid_, lw.ff1_l2, enc_tmp_, T_enc,
				                false);
				dispatch_scaled_res_add(enc, enc_tmp_, enc_h_, T_enc * d, 0.5f);

				/* 2. RelPos Multi-Head Self-Attention */
				dispatch_layernorm(enc, enc_h_, lw.norm_self_att, enc_norm_, T_enc,
				                   d);
				dispatch_linear(enc, enc_norm_, lw.q_proj, enc_q_, T_enc, false);
				dispatch_linear(enc, enc_norm_, lw.k_proj, enc_k_, T_enc, false);
				dispatch_linear(enc, enc_norm_, lw.v_proj, enc_v_, T_enc, false);
				dispatch_linear_in_off(enc, pos_table_buf_, pos_start_elem,
				                       lw.pos_proj, enc_p_, pos_len);
				dispatch_rel_pos_attn(enc, enc_q_, enc_k_, enc_v_, enc_p_,
				                      lw.pos_bias_u, lw.pos_bias_v, enc_attn_,
				                      T_enc, n_heads, head_dim);
				dispatch_linear(enc, enc_attn_, lw.out_proj, enc_tmp_, T_enc,
				                false);
				dispatch_scaled_res_add(enc, enc_tmp_, enc_h_, T_enc * d, 1.0f);

				/* 3. Convolution Module (LN -> PW1 -> GLU -> DW+BN -> SiLU -> PW2) */
				dispatch_layernorm(enc, enc_h_, lw.norm_conv, enc_norm_, T_enc, d);
				dispatch_linear(enc, enc_norm_, lw.conv_pw1, enc_pw1_, T_enc,
				                false);
				dispatch_glu(enc, enc_pw1_, enc_q_, T_enc, d);
				dispatch_dw_conv1d_silu(enc, enc_q_, lw.conv_dw, enc_k_, T_enc);
				dispatch_linear(enc, enc_k_, lw.conv_pw2, enc_tmp_, T_enc, false);
				dispatch_scaled_res_add(enc, enc_tmp_, enc_h_, T_enc * d, 1.0f);

				/* 4. FFN2 (Macaron half-step) */
				dispatch_layernorm(enc, enc_h_, lw.norm_ff2, enc_norm_, T_enc, d);
				dispatch_linear(enc, enc_norm_, lw.ff2_l1, enc_ff_mid_, T_enc,
				                false);
				dispatch_silu(enc, enc_ff_mid_, T_enc * d_ff);
				dispatch_linear(enc, enc_ff_mid_, lw.ff2_l2, enc_tmp_, T_enc,
				                false);
				dispatch_scaled_res_add(enc, enc_tmp_, enc_h_, T_enc * d, 0.5f);

				/* 5. Layer norm_out */
				dispatch_layernorm(enc, enc_h_, lw.norm_out, enc_tmp_, T_enc, d);
				std::swap(enc_h_, enc_tmp_);
			}

			/* Pre-project encoder hidden states for Joint network */
			dispatch_linear(enc, enc_h_, joint_enc_, joint_enc_proj_buf_, T_enc, false);

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Parakeet encode_mel command buffer failed");
				return rc;
			}
			enc_frames_ = T_enc;
			out_enc_frames = T_enc;
			return 0;
		}
	}

	void reset_decoder_state() override
	{
		const size_t bytes = static_cast<size_t>(cfg_.pred_hidden) * sizeof(float);
		for (size_t l = 0u; l < lstm_h_.size(); ++l) {
			if (lstm_h_[l] != nil)
				std::memset([lstm_h_[l] contents], 0, bytes);
			if (lstm_c_[l] != nil)
				std::memset([lstm_c_[l] contents], 0, bytes);
		}
	}

	int predict_step(int32_t token_id, std::vector<float> &out_pred, std::string *err) override
	{
		const uint32_t H = cfg_.pred_hidden;
		const uint32_t L = cfg_.pred_rnn_layers;
		if (!initialized_ || L == 0u || H == 0u || pred_lstm_.size() != L) {
			set_err(err, "MetalParakeetBackend is not initialized");
			return -EINVAL;
		}
		if (token_id > static_cast<int32_t>(cfg_.vocab_size)) {
			set_err(err, "token_id out of range in predict_step");
			return -EINVAL;
		}

		@autoreleasepool {
			float *cur_in = static_cast<float *>([cur_in_buf_ contents]);
			if (token_id >= 0 && !(token_id == cfg_.blank_id && cfg_.blank_as_pad)) {
				const float *emb =
					pred_embed_.data() + static_cast<size_t>(token_id) * H;
				std::memcpy(cur_in, emb, static_cast<size_t>(H) * sizeof(float));
			} else {
				std::memset(cur_in, 0, static_cast<size_t>(H) * sizeof(float));
			}

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil) {
				set_err(err, "failed to create Metal compute command encoder");
				return -EIO;
			}

			for (uint32_t l = 0u; l < L; ++l) {
				const DevLstmLayer &lw = pred_lstm_[l];
				dispatch_gemv_raw(enc, cur_in_buf_, lw.wx, lw.b, lstm_gates_buf_,
				                  4u * H, H, true, false);
				dispatch_gemv_raw(enc, lstm_h_[l], lw.wh, dummy_, lstm_gates_buf_,
				                  4u * H, H, false, true);
				dispatch_lstm_step(enc, lstm_gates_buf_, lstm_c_[l], lstm_h_[l],
				                   cur_in_buf_, H);
			}

			const int rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Parakeet predict_step command buffer failed");
				return rc;
			}

			out_pred.resize(H);
			std::memcpy(out_pred.data(), cur_in,
			            static_cast<size_t>(H) * sizeof(float));
			return 0;
		}
	}

	int joint_step(uint32_t frame_idx, const float *pred, uint32_t pred_dim,
	               std::vector<float> &out_logits, std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "MetalParakeetBackend is not initialized");
			return -EINVAL;
		}
		if (frame_idx >= enc_frames_ || !pred || pred_dim != cfg_.pred_hidden) {
			set_err(err, "invalid frame_idx or pred vector in joint_step");
			return -EINVAL;
		}

		@autoreleasepool {
			std::memcpy([joint_pred_in_buf_ contents], pred,
			            static_cast<size_t>(pred_dim) * sizeof(float));

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil) {
				set_err(err, "failed to create Metal compute command encoder");
				return -EIO;
			}

			const uint32_t jh = cfg_.joint_hidden;
			dispatch_linear(enc, joint_pred_in_buf_, joint_pred_, joint_pred_proj_buf_,
			                1u, false);
			dispatch_joint_relu(enc, joint_enc_proj_buf_, joint_pred_proj_buf_,
			                    joint_h_buf_, jh, frame_idx * jh);
			dispatch_linear(enc, joint_h_buf_, joint_out_, joint_logits_buf_, 1u,
			                false);

			const int rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Parakeet joint_step command buffer failed");
				return rc;
			}

			const uint32_t out_d = joint_out_.out_dim;
			out_logits.resize(out_d);
			std::memcpy(out_logits.data(), [joint_logits_buf_ contents],
			            static_cast<size_t>(out_d) * sizeof(float));
			return 0;
		}
	}

	int debug_copy_encoder_hidden(std::vector<float> &out, std::string *err) const override
	{
		if (!initialized_ || enc_frames_ == 0u || enc_h_ == nil) {
			set_err(err, "no encoded hidden state available");
			return -EINVAL;
		}
		const size_t n = static_cast<size_t>(enc_frames_) * cfg_.d_model;
		out.resize(n);
		std::memcpy(out.data(), [enc_h_ contents], n * sizeof(float));
		return 0;
	}

private:
	int load_metallib_file(const std::string &path)
	{
		NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
		if (ns_path == nil)
			return -EINVAL;
		NSURL *url = [NSURL fileURLWithPath:ns_path];
		if (url == nil)
			return -EINVAL;
		NSError *nserr = nil;
		library_ = [device_ newLibraryWithURL:url error:&nserr];
		return library_ == nil ? -EINVAL : 0;
	}

	int load_library()
	{
		for (const auto &p :
		     engine::metallib_candidates(engine::executable_dir(), "metal_ops.metallib")) {
			if (::access(p.c_str(), R_OK) == 0 && load_metallib_file(p) == 0)
				return 0;
		}
		NSString *src = [NSString stringWithUTF8String:reinterpret_cast<const char *>(
								       kEmbeddedMetalOpsSource)];
		if (src == nil)
			return -EINVAL;
		NSError *nserr = nil;
		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
		opts.languageVersion = MTLLanguageVersion3_1;
		library_ = [device_ newLibraryWithSource:src options:opts error:&nserr];
		[opts release];
		if (library_ == nil) {
			std::fprintf(
				stderr,
				"MetalParakeetBackend: compiling embedded kernels failed: %s\n",
				nserr != nil ? [[nserr localizedDescription] UTF8String]
					     : "unknown error");
			return -EINVAL;
		}
		return 0;
	}

	id<MTLComputePipelineState> make_pso(const char *name)
	{
		NSString *ns_name = [NSString stringWithUTF8String:name];
		if (ns_name == nil)
			return nil;
		id<MTLFunction> fn = [library_ newFunctionWithName:ns_name];
		if (fn == nil) {
			std::fprintf(stderr, "MetalParakeetBackend: missing kernel %s\n", name);
			return nil;
		}
		NSError *nserr = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&nserr];
		[fn release];
		if (pso == nil) {
			std::fprintf(stderr, "MetalParakeetBackend: PSO failed for %s: %s\n", name,
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
		}
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char *name;
			id<MTLComputePipelineState> ParakeetPsos::*slot;
		};
		const Spec specs[] = {
			{"parakeet_transpose_f32", &ParakeetPsos::transpose},
			{"parakeet_conv2d_f32", &ParakeetPsos::conv2d},
			{"parakeet_subsampling_flatten_f32", &ParakeetPsos::subsampling_flatten},
			{"parakeet_scale_f32", &ParakeetPsos::scale},
			{"parakeet_layernorm_f32", &ParakeetPsos::layernorm},
			{"parakeet_silu_f32", &ParakeetPsos::silu},
			{"parakeet_glu_f32", &ParakeetPsos::glu},
			{"parakeet_dw_conv1d_silu_f32", &ParakeetPsos::dw_conv1d_silu},
			{"parakeet_scaled_res_add_f32", &ParakeetPsos::scaled_res_add},
			{"parakeet_gemm_f16_f32", &ParakeetPsos::gemm},
			{"parakeet_gemv_f16_f32", &ParakeetPsos::gemv},
			{"parakeet_rel_pos_attn_f32", &ParakeetPsos::rel_pos_attn},
			{"parakeet_lstm_step_f32", &ParakeetPsos::lstm_step},
			{"parakeet_joint_relu_f32", &ParakeetPsos::joint_relu},
		};
		for (const Spec &s : specs) {
			psos_.*(s.slot) = make_pso(s.name);
			if (psos_.*(s.slot) == nil)
				return -EINVAL;
		}
		return 0;
	}

	id<MTLBuffer> new_shared(size_t bytes)
	{
		if (std::max<size_t>(bytes, 16u) > static_cast<size_t>([device_ maxBufferLength]))
			return nil;
		return [device_
			newBufferWithLength:static_cast<NSUInteger>(std::max<size_t>(bytes, 16u))
				    options:MTLResourceStorageModeShared];
	}

	int upload_f32(const std::vector<float> &v, id<MTLBuffer> &out)
	{
		out = nil;
		if (v.empty())
			return 0;
		if (v.size() > static_cast<size_t>([device_ maxBufferLength]) / sizeof(float))
			return -ENOMEM;
		out = [device_ newBufferWithBytes:v.data()
					   length:static_cast<NSUInteger>(v.size() * sizeof(float))
					  options:MTLResourceStorageModeShared];
		return out == nil ? -ENOMEM : 0;
	}

	int upload_f16(const std::vector<float> &v, id<MTLBuffer> &out)
	{
		out = nil;
		if (v.empty())
			return 0;
		if (v.size() > static_cast<size_t>([device_ maxBufferLength]) / sizeof(_Float16))
			return -ENOMEM;
		id<MTLBuffer> b = new_shared(v.size() * sizeof(_Float16));
		if (b == nil)
			return -ENOMEM;
		_Float16 *dst = static_cast<_Float16 *>([b contents]);
		for (size_t i = 0u; i < v.size(); ++i)
			dst[i] = static_cast<_Float16>(
				std::min(std::max(v[i], -65504.0f), 65504.0f));
		out = b;
		return 0;
	}

	int upload_linear(const ParakeetLinearF32 &src, DevLinear &dst)
	{
		dst.out_dim = src.out_dim;
		dst.in_dim = src.in_dim;
		int rc = upload_f16(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_ln(const ParakeetLayerNormF32 &src, DevLayerNorm &dst)
	{
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_conv2d(const ParakeetConv2dF32 &src, DevConv2d &dst)
	{
		dst.out_ch = src.out_ch;
		dst.in_ch = src.in_ch;
		dst.kh = src.kh;
		dst.kw = src.kw;
		dst.groups = src.groups;
		dst.stride = src.stride;
		dst.pad = src.pad;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_dw_conv1d(const ParakeetDepthwiseConv1dF32 &src, DevDwConv1d &dst)
	{
		dst.channels = src.channels;
		dst.kernel_size = src.kernel_size;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_weights(const ParakeetHostWeights &w, const std::vector<float> &pos_table)
	{
		int rc = upload_conv2d(w.pre_conv0, pre_conv0_);
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv2, pre_conv2_);
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv3, pre_conv3_);
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv5, pre_conv5_);
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv6, pre_conv6_);
		if (rc == 0)
			rc = upload_linear(w.pre_out, pre_out_);
		if (rc == 0)
			rc = upload_f32(pos_table, pos_table_buf_);

		enc_layers_.resize(w.enc_layers.size());
		for (size_t l = 0u; rc == 0 && l < w.enc_layers.size(); ++l) {
			const auto &s = w.enc_layers[l];
			auto &d = enc_layers_[l];
			rc = upload_ln(s.norm_ff1, d.norm_ff1);
			if (rc == 0)
				rc = upload_linear(s.ff1_l1, d.ff1_l1);
			if (rc == 0)
				rc = upload_linear(s.ff1_l2, d.ff1_l2);
			if (rc == 0)
				rc = upload_ln(s.norm_self_att, d.norm_self_att);
			if (rc == 0)
				rc = upload_linear(s.q_proj, d.q_proj);
			if (rc == 0)
				rc = upload_linear(s.k_proj, d.k_proj);
			if (rc == 0)
				rc = upload_linear(s.v_proj, d.v_proj);
			if (rc == 0)
				rc = upload_linear(s.pos_proj, d.pos_proj);
			if (rc == 0)
				rc = upload_linear(s.out_proj, d.out_proj);
			if (rc == 0)
				rc = upload_f32(s.pos_bias_u, d.pos_bias_u);
			if (rc == 0)
				rc = upload_f32(s.pos_bias_v, d.pos_bias_v);
			if (rc == 0)
				rc = upload_ln(s.norm_conv, d.norm_conv);
			if (rc == 0)
				rc = upload_linear(s.conv_pw1, d.conv_pw1);
			if (rc == 0)
				rc = upload_dw_conv1d(s.conv_dw, d.conv_dw);
			if (rc == 0)
				rc = upload_linear(s.conv_pw2, d.conv_pw2);
			if (rc == 0)
				rc = upload_ln(s.norm_ff2, d.norm_ff2);
			if (rc == 0)
				rc = upload_linear(s.ff2_l1, d.ff2_l1);
			if (rc == 0)
				rc = upload_linear(s.ff2_l2, d.ff2_l2);
			if (rc == 0)
				rc = upload_ln(s.norm_out, d.norm_out);
		}

		pred_embed_ = w.pred_embed;
		pred_lstm_.resize(w.pred_lstm.size());
		for (size_t l = 0u; rc == 0 && l < w.pred_lstm.size(); ++l) {
			const auto &s = w.pred_lstm[l];
			auto &d = pred_lstm_[l];
			d.hidden_size = s.hidden_size;
			rc = upload_f16(s.wx, d.wx);
			if (rc == 0)
				rc = upload_f16(s.wh, d.wh);
			if (rc == 0)
				rc = upload_f32(s.bias, d.b);
		}

		if (rc == 0)
			rc = upload_linear(w.joint_enc, joint_enc_);
		if (rc == 0)
			rc = upload_linear(w.joint_pred, joint_pred_);
		if (rc == 0)
			rc = upload_linear(w.joint_out, joint_out_);
		return rc;
	}

	int alloc_persistent_buffers()
	{
		const uint32_t L = cfg_.pred_rnn_layers;
		const uint32_t ph = cfg_.pred_hidden;
		const uint32_t jh = cfg_.joint_hidden;
		const uint32_t jout = cfg_.joint_out_dim();

		lstm_h_.assign(L, nil);
		lstm_c_.assign(L, nil);
		for (uint32_t l = 0u; l < L; ++l) {
			lstm_h_[l] = new_shared(static_cast<size_t>(ph) * sizeof(float));
			lstm_c_[l] = new_shared(static_cast<size_t>(ph) * sizeof(float));
			if (lstm_h_[l] == nil || lstm_c_[l] == nil)
				return -ENOMEM;
		}

		cur_in_buf_ = new_shared(static_cast<size_t>(ph) * sizeof(float));
		lstm_gates_buf_ = new_shared(static_cast<size_t>(4u * ph) * sizeof(float));
		joint_pred_in_buf_ = new_shared(static_cast<size_t>(ph) * sizeof(float));
		joint_pred_proj_buf_ = new_shared(static_cast<size_t>(jh) * sizeof(float));
		joint_h_buf_ = new_shared(static_cast<size_t>(jh) * sizeof(float));
		joint_logits_buf_ = new_shared(static_cast<size_t>(jout) * sizeof(float));

		if (cur_in_buf_ == nil || lstm_gates_buf_ == nil || joint_pred_in_buf_ == nil ||
		    joint_pred_proj_buf_ == nil || joint_h_buf_ == nil ||
		    joint_logits_buf_ == nil) {
			return -ENOMEM;
		}
		return 0;
	}

	int ensure_enc_scratch(uint32_t n_frames, uint32_t T_enc, size_t conv_a_elems,
	                       size_t conv_b_elems, size_t sub_flat_elems)
	{
		if (n_frames <= cap_mel_frames_ && T_enc <= cap_enc_frames_ &&
		    conv_a_elems <= cap_conv_a_ && conv_b_elems <= cap_conv_b_ &&
		    sub_flat_elems <= cap_sub_flat_) {
			return 0;
		}
		release_enc_scratch();

		const size_t d = cfg_.d_model;
		const size_t d_ff = cfg_.d_ff();
		const size_t pos_len = 2u * static_cast<size_t>(T_enc) - 1u;
		const size_t h_bytes = static_cast<size_t>(T_enc) * d * sizeof(float);

		mel_buf_ = new_shared(static_cast<size_t>(cfg_.feat_in) * n_frames * sizeof(float));
		conv_a_buf_ = new_shared(conv_a_elems * sizeof(float));
		conv_b_buf_ = new_shared(conv_b_elems * sizeof(float));
		sub_flat_buf_ = new_shared(sub_flat_elems * sizeof(float));
		enc_h_ = new_shared(h_bytes);
		enc_tmp_ = new_shared(h_bytes);
		enc_norm_ = new_shared(h_bytes);
		enc_ff_mid_ = new_shared(static_cast<size_t>(T_enc) * d_ff * sizeof(float));
		enc_q_ = new_shared(h_bytes);
		enc_k_ = new_shared(h_bytes);
		enc_v_ = new_shared(h_bytes);
		enc_p_ = new_shared(pos_len * d * sizeof(float));
		enc_attn_ = new_shared(h_bytes);
		enc_pw1_ = new_shared(static_cast<size_t>(T_enc) * 2u * d * sizeof(float));
		joint_enc_proj_buf_ =
			new_shared(static_cast<size_t>(T_enc) * cfg_.joint_hidden * sizeof(float));

		if (mel_buf_ == nil || conv_a_buf_ == nil || conv_b_buf_ == nil ||
		    sub_flat_buf_ == nil || enc_h_ == nil || enc_tmp_ == nil || enc_norm_ == nil ||
		    enc_ff_mid_ == nil || enc_q_ == nil || enc_k_ == nil || enc_v_ == nil ||
		    enc_p_ == nil || enc_attn_ == nil || enc_pw1_ == nil ||
		    joint_enc_proj_buf_ == nil) {
			release_enc_scratch();
			return -ENOMEM;
		}
		cap_mel_frames_ = n_frames;
		cap_enc_frames_ = T_enc;
		cap_conv_a_ = conv_a_elems;
		cap_conv_b_ = conv_b_elems;
		cap_sub_flat_ = sub_flat_elems;
		return 0;
	}

	void release_linear(DevLinear &l)
	{
		release_buf(l.w);
		release_buf(l.b);
		l.out_dim = 0u;
		l.in_dim = 0u;
	}

	void release_ln(DevLayerNorm &ln)
	{
		release_buf(ln.w);
		release_buf(ln.b);
	}

	void release_conv2d(DevConv2d &c)
	{
		release_buf(c.w);
		release_buf(c.b);
		c.out_ch = 0u;
		c.in_ch = 0u;
	}

	void release_dw_conv1d(DevDwConv1d &c)
	{
		release_buf(c.w);
		release_buf(c.b);
		c.channels = 0u;
		c.kernel_size = 0u;
	}

	void release_enc_scratch()
	{
		id<MTLBuffer> *bufs[] = {
			&mel_buf_, &conv_a_buf_, &conv_b_buf_, &sub_flat_buf_, &enc_h_,
			&enc_tmp_, &enc_norm_,   &enc_ff_mid_, &enc_q_,        &enc_k_,
			&enc_v_,   &enc_p_,      &enc_attn_,   &enc_pw1_,      &joint_enc_proj_buf_,
		};
		for (auto *b : bufs)
			release_buf(*b);
		cap_mel_frames_ = 0u;
		cap_enc_frames_ = 0u;
		cap_conv_a_ = 0u;
		cap_conv_b_ = 0u;
		cap_sub_flat_ = 0u;
	}

	void unload()
	{
		@autoreleasepool {
			release_enc_scratch();
			for (auto &b : lstm_h_)
				release_buf(b);
			for (auto &b : lstm_c_)
				release_buf(b);
			lstm_h_.clear();
			lstm_c_.clear();

			id<MTLBuffer> *pbufs[] = {
				&cur_in_buf_,          &lstm_gates_buf_, &joint_pred_in_buf_,
				&joint_pred_proj_buf_, &joint_h_buf_,    &joint_logits_buf_,
			};
			for (auto *b : pbufs)
				release_buf(*b);

			release_conv2d(pre_conv0_);
			release_conv2d(pre_conv2_);
			release_conv2d(pre_conv3_);
			release_conv2d(pre_conv5_);
			release_conv2d(pre_conv6_);
			release_linear(pre_out_);
			release_buf(pos_table_buf_);

			for (auto &l : enc_layers_) {
				release_ln(l.norm_ff1);
				release_linear(l.ff1_l1);
				release_linear(l.ff1_l2);
				release_ln(l.norm_self_att);
				release_linear(l.q_proj);
				release_linear(l.k_proj);
				release_linear(l.v_proj);
				release_linear(l.pos_proj);
				release_linear(l.out_proj);
				release_buf(l.pos_bias_u);
				release_buf(l.pos_bias_v);
				release_ln(l.norm_conv);
				release_linear(l.conv_pw1);
				release_dw_conv1d(l.conv_dw);
				release_linear(l.conv_pw2);
				release_ln(l.norm_ff2);
				release_linear(l.ff2_l1);
				release_linear(l.ff2_l2);
				release_ln(l.norm_out);
			}
			enc_layers_.clear();

			pred_embed_.clear();
			for (auto &l : pred_lstm_) {
				release_buf(l.wx);
				release_buf(l.wh);
				release_buf(l.b);
				l.hidden_size = 0u;
			}
			pred_lstm_.clear();

			release_linear(joint_enc_);
			release_linear(joint_pred_);
			release_linear(joint_out_);
		}
		enc_frames_ = 0u;
		initialized_ = false;
	}

	void shutdown()
	{
		@autoreleasepool {
			id<MTLComputePipelineState> *all[] = {
				&psos_.transpose, &psos_.conv2d,         &psos_.subsampling_flatten,
				&psos_.scale,     &psos_.layernorm,      &psos_.silu,
				&psos_.glu,       &psos_.dw_conv1d_silu, &psos_.scaled_res_add,
				&psos_.gemm,      &psos_.gemv,           &psos_.rel_pos_attn,
				&psos_.lstm_step, &psos_.joint_relu,
			};
			for (auto *p : all)
				release_pso(*p);
			release_buf(dummy_);
			if (library_ != nil) {
				[library_ release];
				library_ = nil;
			}
			if (queue_ != nil) {
				[queue_ release];
				queue_ = nil;
			}
			if (device_ != nil) {
				[device_ release];
				device_ = nil;
			}
		}
		if (mctx_ != nullptr) {
			macrdna_metal_ctx_destroy(mctx_);
			mctx_ = nullptr;
		}
	}

	/* ---------------------------------------------------------------- */
	/* Dispatch helpers                                                 */
	/* ---------------------------------------------------------------- */

	void dispatch_transpose(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                        id<MTLBuffer> out, uint32_t rows, uint32_t cols) const
	{
		const uint32_t total = rows * cols;
		ParakeetTransposeParams p{rows, cols, 0u, 0u};
		[enc setComputePipelineState:psos_.transpose];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(total) + 255u) /
		                                              256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_conv2d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, const DevConv2d &c,
	                     id<MTLBuffer> out, uint32_t in_h, uint32_t in_w, uint32_t out_h,
	                     uint32_t out_w, bool apply_relu) const
	{
		ParakeetConv2dParams p{in_h,     in_w,     out_h, out_w,
		                       c.in_ch,  c.out_ch, c.kh,  c.kw,
		                       c.groups, c.stride, c.pad, apply_relu ? 1u : 0u};
		[enc setComputePipelineState:psos_.conv2d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:c.b offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_w + 7u) / 8u, (out_h + 7u) / 8u,
		                                      c.out_ch)
			threadsPerThreadgroup:MTLSizeMake(8u, 8u, 1u)];
	}

	void dispatch_subsampling_flatten(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                                  id<MTLBuffer> out, uint32_t C, uint32_t T_enc,
	                                  uint32_t W) const
	{
		const uint32_t total = C * T_enc * W;
		ParakeetSubsampleFlattenParams p{C, T_enc, W, 0u};
		[enc setComputePipelineState:psos_.subsampling_flatten];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(total) + 255u) /
		                                              256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_scale(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf, uint32_t count,
	                    float scale) const
	{
		ParakeetScaleParams p{count, scale, 0u, 0u};
		[enc setComputePipelineState:psos_.scale];
		[enc setBuffer:buf offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(count) + 255u) /
		                                              256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                        const DevLayerNorm &ln, id<MTLBuffer> out, uint32_t rows,
	                        uint32_t dim) const
	{
		ParakeetLayerNormParams p{rows, dim, 0u, cfg_.layer_norm_eps};
		[enc setComputePipelineState:psos_.layernorm];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:ln.w offset:0 atIndex:1];
		[enc setBuffer:ln.b offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_silu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf,
	                   uint32_t count) const
	{
		ParakeetElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.silu];
		[enc setBuffer:buf offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(count) + 255u) /
		                                              256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_glu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> out,
	                  uint32_t rows, uint32_t dim) const
	{
		const uint32_t total = rows * dim;
		ParakeetGluParams p{rows, dim, 0u, 0u};
		[enc setComputePipelineState:psos_.glu];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(total) + 255u) /
		                                              256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_dw_conv1d_silu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                             const DevDwConv1d &dw, id<MTLBuffer> out, uint32_t T) const
	{
		ParakeetDwConv1dParams p{T, dw.channels, dw.kernel_size, 0u};
		[enc setComputePipelineState:psos_.dw_conv1d_silu];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:dw.w offset:0 atIndex:1];
		[enc setBuffer:dw.b offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(dw.channels) +
		                                       255u) / 256u,
		                                      T, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_scaled_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                             id<MTLBuffer> y, uint32_t count, float scale) const
	{
		ParakeetScaledResAddParams p{count, scale, 0u, 0u};
		[enc setComputePipelineState:psos_.scaled_res_add];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:y offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(count) + 255u) /
		                                              256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_linear_impl(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A,
	                          uint32_t a_elem_offset, const DevLinear &W, id<MTLBuffer> C,
	                          uint32_t M, bool add_residual) const
	{
		ParakeetGemmParams p{M,
		                     W.out_dim,
		                     W.in_dim,
		                     W.b != nil ? 1u : 0u,
		                     add_residual ? 1u : 0u,
		                     a_elem_offset,
		                     0u,
		                     0u};
		if (M < kGemmMinM) {
			[enc setComputePipelineState:psos_.gemv];
			[enc setBuffer:A offset:0 atIndex:0];
			[enc setBuffer:W.w offset:0 atIndex:1];
			[enc setBuffer:(W.b != nil ? W.b : dummy_) offset:0 atIndex:2];
			[enc setBuffer:C offset:0 atIndex:3];
			[enc setBytes:&p length:sizeof(p) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 3u) / 4u, M, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		} else {
			[enc setComputePipelineState:psos_.gemm];
			[enc setBuffer:A offset:0 atIndex:0];
			[enc setBuffer:W.w offset:0 atIndex:1];
			[enc setBuffer:(W.b != nil ? W.b : dummy_) offset:0 atIndex:2];
			[enc setBuffer:C offset:0 atIndex:3];
			[enc setBytes:&p length:sizeof(p) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 31u) / 32u,
			                                      (M + 31u) / 32u, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	}

	void dispatch_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, const DevLinear &W,
	                     id<MTLBuffer> C, uint32_t M, bool add_residual) const
	{
		dispatch_linear_impl(enc, A, 0u, W, C, M, add_residual);
	}

	void dispatch_linear_in_off(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A,
	                            uint32_t a_elem_offset, const DevLinear &W, id<MTLBuffer> C,
	                            uint32_t M) const
	{
		dispatch_linear_impl(enc, A, a_elem_offset, W, C, M, false);
	}

	void dispatch_gemv_raw(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> W,
	                       id<MTLBuffer> bias, id<MTLBuffer> C, uint32_t N, uint32_t K,
	                       bool has_bias, bool add_residual) const
	{
		ParakeetGemmParams p{1u, N,  K, has_bias ? 1u : 0u, add_residual ? 1u : 0u,
		                     0u, 0u, 0u};
		[enc setComputePipelineState:psos_.gemv];
		[enc setBuffer:A offset:0 atIndex:0];
		[enc setBuffer:W offset:0 atIndex:1];
		[enc setBuffer:bias offset:0 atIndex:2];
		[enc setBuffer:C offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void dispatch_rel_pos_attn(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> Q,
	                           id<MTLBuffer> K, id<MTLBuffer> V, id<MTLBuffer> P,
	                           id<MTLBuffer> pos_bias_u, id<MTLBuffer> pos_bias_v,
	                           id<MTLBuffer> O, uint32_t T, uint32_t n_heads,
	                           uint32_t head_dim) const
	{
		const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
		ParakeetRelPosAttnParams p{T, n_heads, head_dim, scale};
		[enc setComputePipelineState:psos_.rel_pos_attn];
		[enc setBuffer:Q offset:0 atIndex:0];
		[enc setBuffer:K offset:0 atIndex:1];
		[enc setBuffer:V offset:0 atIndex:2];
		[enc setBuffer:P offset:0 atIndex:3];
		[enc setBuffer:pos_bias_u offset:0 atIndex:4];
		[enc setBuffer:pos_bias_v offset:0 atIndex:5];
		[enc setBuffer:O offset:0 atIndex:6];
		[enc setBytes:&p length:sizeof(p) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, T, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void dispatch_lstm_step(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> gates,
	                        id<MTLBuffer> c, id<MTLBuffer> h, id<MTLBuffer> out_in,
	                        uint32_t hidden_size) const
	{
		ParakeetLstmStepParams p{hidden_size, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.lstm_step];
		[enc setBuffer:gates offset:0 atIndex:0];
		[enc setBuffer:c offset:0 atIndex:1];
		[enc setBuffer:h offset:0 atIndex:2];
		[enc setBuffer:out_in offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(hidden_size) +
		                                       255u) / 256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_joint_relu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> enc_proj,
	                         id<MTLBuffer> pred_proj, id<MTLBuffer> out, uint32_t dim,
	                         uint32_t enc_elem_offset) const
	{
		ParakeetJointReluParams p{dim, enc_elem_offset, 0u, 0u};
		[enc setComputePipelineState:psos_.joint_relu];
		[enc setBuffer:enc_proj offset:0 atIndex:0];
		[enc setBuffer:pred_proj offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(dim) + 255u) / 256u,
		                                      1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	macrdna_metal_ctx_t *mctx_ = nullptr;
	id<MTLDevice> device_ = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary> library_ = nil;
	id<MTLBuffer> dummy_ = nil;
	ParakeetPsos psos_{};

	ParakeetConfig cfg_{};
	bool initialized_ = false;
	uint32_t enc_frames_ = 0u;

	DevConv2d pre_conv0_;
	DevConv2d pre_conv2_;
	DevConv2d pre_conv3_;
	DevConv2d pre_conv5_;
	DevConv2d pre_conv6_;
	DevLinear pre_out_;
	id<MTLBuffer> pos_table_buf_ = nil;
	std::vector<DevEncLayer> enc_layers_;

	std::vector<float> pred_embed_;
	std::vector<DevLstmLayer> pred_lstm_;

	DevLinear joint_enc_;
	DevLinear joint_pred_;
	DevLinear joint_out_;

	std::vector<id<MTLBuffer>> lstm_h_;
	std::vector<id<MTLBuffer>> lstm_c_;
	id<MTLBuffer> cur_in_buf_ = nil;
	id<MTLBuffer> lstm_gates_buf_ = nil;
	id<MTLBuffer> joint_pred_in_buf_ = nil;
	id<MTLBuffer> joint_pred_proj_buf_ = nil;
	id<MTLBuffer> joint_h_buf_ = nil;
	id<MTLBuffer> joint_logits_buf_ = nil;

	uint32_t cap_mel_frames_ = 0u;
	uint32_t cap_enc_frames_ = 0u;
	size_t cap_conv_a_ = 0u;
	size_t cap_conv_b_ = 0u;
	size_t cap_sub_flat_ = 0u;

	id<MTLBuffer> mel_buf_ = nil;
	id<MTLBuffer> conv_a_buf_ = nil;
	id<MTLBuffer> conv_b_buf_ = nil;
	id<MTLBuffer> sub_flat_buf_ = nil;
	id<MTLBuffer> enc_h_ = nil;
	id<MTLBuffer> enc_tmp_ = nil;
	id<MTLBuffer> enc_norm_ = nil;
	id<MTLBuffer> enc_ff_mid_ = nil;
	id<MTLBuffer> enc_q_ = nil;
	id<MTLBuffer> enc_k_ = nil;
	id<MTLBuffer> enc_v_ = nil;
	id<MTLBuffer> enc_p_ = nil;
	id<MTLBuffer> enc_attn_ = nil;
	id<MTLBuffer> enc_pw1_ = nil;
	id<MTLBuffer> joint_enc_proj_buf_ = nil;
};

} /* namespace */

std::unique_ptr<ParakeetBackend> create_metal_parakeet_backend()
{
	auto backend = std::make_unique<MetalParakeetBackend>();
	if (backend->init_device() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
