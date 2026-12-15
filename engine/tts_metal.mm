/*
 * Cinder: engine/tts_metal.mm
 *
 * MetalTtsBackend: Apple Silicon Metal 4 / MSL Qwen3-TTS 12 Hz backend.
 *   - Talker & CodePredictor linear weights stored in FP16; norms, biases,
 *     activations, and KV caches stay in FP32 with FP32 accumulation
 *     (max_abs < 5e-3 vs CpuTtsBackend).
 *   - 12 Hz Speech Tokenizer Decoder weights & activations stay in FP32
 *     with FP32 GEMM/GEMV and convolutions (max_abs < 5e-4 vs CpuTtsBackend).
 *
 * Compiled with -ObjC++ -fno-objc-arc: every alloc / new* / retain has a
 * matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <macrdna/metal.h>

#include "artifact_paths.h"
#include "audio_mel.h"
#include "metal_ops_embedded.inc"
#include "tts_backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kLayersPerCommandBuffer = 8u;
constexpr uint32_t kCodePredictorMaxTokens = 64u;
constexpr uint32_t kMaxTtsHeadDim = 512u;
constexpr uint32_t kGemmMinM = 8u;

struct TtsRmsNormParams {
	uint32_t rows;
	uint32_t dim;
	uint32_t x_elem_offset;
	float eps;
};

struct TtsQkNormRopeParams {
	uint32_t n_tokens;
	uint32_t start_pos;
	uint32_t n_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;
	uint32_t interleaved;
	uint32_t has_q_norm;
	uint32_t has_k_norm;
	float eps;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct TtsGemmParams {
	uint32_t M;
	uint32_t N;
	uint32_t K;
	uint32_t has_bias;
	uint32_t add_residual;
	uint32_t a_elem_offset;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsElemParams {
	uint32_t count;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct TtsGqaAttnParams {
	uint32_t n_tokens;
	uint32_t start_pos;
	uint32_t kv_len;
	uint32_t n_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;
	uint32_t sliding_window;
	float scale;
};

struct TtsLayerScaleParams {
	uint32_t rows;
	uint32_t dim;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsRvqLookupParams {
	uint32_t n_frames;
	uint32_t num_code_groups;
	uint32_t codebook_size;
	uint32_t vq_dim;
};

struct TtsTransposeParams {
	uint32_t rows;
	uint32_t cols;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsConv1dParams {
	uint32_t in_len;
	uint32_t out_len;
	uint32_t out_channels;
	uint32_t in_per_group;
	uint32_t kernel_size;
	uint32_t stride;
	uint32_t dilation;
	uint32_t groups;
	uint32_t has_bias;
	uint32_t replicate_pad;
	uint32_t pad1;
	uint32_t pad2;
};

struct TtsConvTranspose1dParams {
	uint32_t in_len;
	uint32_t out_len;
	uint32_t in_channels;
	uint32_t out_channels;
	uint32_t kernel_size;
	uint32_t stride;
	uint32_t has_bias;
	uint32_t pad0;
};

struct TtsSnakeParams {
	uint32_t channels;
	uint32_t len;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsLayerNormParams {
	uint32_t channels;
	uint32_t len;
	float eps;
	uint32_t in_is_tc;
};

struct TtsGammaResParams {
	uint32_t channels;
	uint32_t len;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsConv1dReflectParams {
	uint32_t len;
	uint32_t out_channels;
	uint32_t in_channels;
	uint32_t kernel_size;
	uint32_t dilation;
	uint32_t has_bias;
	uint32_t act_mode;
	uint32_t in_elem_offset;
	uint32_t out_elem_offset;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct TtsVecAddParams {
	uint32_t count;
	uint32_t a_elem_offset;
	uint32_t b_elem_offset;
	uint32_t dst_elem_offset;
	uint32_t has_b;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct TtsChannelLenParams {
	uint32_t channels;
	uint32_t len;
	uint32_t has_res;
	uint32_t pad0;
};

struct TtsRopeNeoxParams {
	uint32_t n_tokens;
	uint32_t n_heads;
	uint32_t n_kv_heads;
	uint32_t head_dim;
};

struct TtsRvqEncodeParams {
	uint32_t n_frames;
	uint32_t num_code_groups;
	uint32_t codebook_size;
	uint32_t cb_dim;
	uint32_t group_idx;
	uint32_t subtract_residual;
	uint32_t pad0;
	uint32_t pad1;
};

static_assert(sizeof(TtsRmsNormParams) % 16u == 0u);
static_assert(sizeof(TtsQkNormRopeParams) % 16u == 0u);
static_assert(sizeof(TtsGemmParams) % 16u == 0u);
static_assert(sizeof(TtsElemParams) % 16u == 0u);
static_assert(sizeof(TtsGqaAttnParams) % 16u == 0u);
static_assert(sizeof(TtsLayerScaleParams) % 16u == 0u);
static_assert(sizeof(TtsRvqLookupParams) % 16u == 0u);
static_assert(sizeof(TtsTransposeParams) % 16u == 0u);
static_assert(sizeof(TtsConv1dParams) % 16u == 0u);
static_assert(sizeof(TtsConvTranspose1dParams) % 16u == 0u);
static_assert(sizeof(TtsSnakeParams) % 16u == 0u);
static_assert(sizeof(TtsLayerNormParams) % 16u == 0u);
static_assert(sizeof(TtsGammaResParams) % 16u == 0u);
static_assert(sizeof(TtsConv1dReflectParams) % 16u == 0u);
static_assert(sizeof(TtsVecAddParams) % 16u == 0u);
static_assert(sizeof(TtsChannelLenParams) % 16u == 0u);
static_assert(sizeof(TtsRopeNeoxParams) % 16u == 0u);
static_assert(sizeof(TtsRvqEncodeParams) % 16u == 0u);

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

struct DevLinear {
	id<MTLBuffer> w = nil; /* [out_dim, in_dim] FP16 or FP32 */
	id<MTLBuffer> b = nil; /* [out_dim] FP32 (optional) */
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	bool is_f32 = false;
};

struct DevConv1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t out_channels = 0u;
	uint32_t in_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvTranspose1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
};

struct DevSnakeBeta {
	id<MTLBuffer> alpha = nil;
	id<MTLBuffer> beta = nil;
	uint32_t channels = 0u;
};

struct DevQwen3Layer {
	id<MTLBuffer> input_ln = nil;
	id<MTLBuffer> post_attn_ln = nil;
	id<MTLBuffer> q_norm = nil;
	id<MTLBuffer> k_norm = nil;
	id<MTLBuffer> attn_scale = nil;
	id<MTLBuffer> mlp_scale = nil;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear o_proj;
	DevLinear gate_proj;
	DevLinear up_proj;
	DevLinear down_proj;
};

struct DevConvNeXt {
	DevConv1d dwconv;
	id<MTLBuffer> norm_w = nil;
	id<MTLBuffer> norm_b = nil;
	DevLinear pwconv1;
	DevLinear pwconv2;
	id<MTLBuffer> gamma = nil;
};

struct DevUpsampleStage {
	DevConvTranspose1d conv_t;
	DevConvNeXt convnext;
};

struct DevDecoderResUnit {
	DevSnakeBeta act1;
	DevConv1d conv1;
	DevSnakeBeta act2;
	DevConv1d conv2;
};

struct DevDecoderBlock {
	DevSnakeBeta snake;
	DevConvTranspose1d conv_t;
	DevDecoderResUnit res_units[3];
};

struct DevSpeechDecoder {
	uint32_t vq_dim = 256u;
	id<MTLBuffer> rvq_first_cb = nil;
	DevLinear rvq_first_out_proj;
	id<MTLBuffer> rvq_rest_cb = nil; /* [num_code_groups - 1, codebook_size, vq_dim] */
	DevLinear rvq_rest_out_proj;

	DevConv1d pre_conv;
	DevLinear pre_tf_in_proj;
	std::vector<DevQwen3Layer> pre_tf_layers;
	id<MTLBuffer> pre_tf_norm = nil;
	DevLinear pre_tf_out_proj;

	std::vector<DevUpsampleStage> upsample;
	DevConv1d dec_in_conv;
	std::vector<DevDecoderBlock> dec_blocks;
	DevSnakeBeta dec_out_snake;
	DevConv1d dec_out_conv;
};

struct DevSeRes2NetBlock {
	DevConv1d tdnn1;
	std::vector<DevConv1d> res2;
	DevConv1d tdnn2;
	DevConv1d se_conv1;
	DevConv1d se_conv2;
};

struct DevSpeakerEncoder {
	DevConv1d block0;
	std::array<DevSeRes2NetBlock, 3> blocks;
	DevConv1d mfa;
	DevConv1d asp_tdnn;
	DevConv1d asp_conv;
	DevConv1d fc;
};

struct DevMimiResUnit {
	DevConv1d conv1;
	DevConv1d conv2;
};

struct DevMimiTfLayer {
	id<MTLBuffer> input_ln_w = nil;
	id<MTLBuffer> input_ln_b = nil;
	id<MTLBuffer> post_attn_ln_w = nil;
	id<MTLBuffer> post_attn_ln_b = nil;
	id<MTLBuffer> attn_scale = nil;
	id<MTLBuffer> mlp_scale = nil;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear o_proj;
	DevLinear fc1;
	DevLinear fc2;
};

struct DevSpeechEncoder {
	DevConv1d in_conv;
	std::vector<DevMimiResUnit> res_units;
	std::vector<DevConv1d> down_convs;
	DevConv1d out_conv;
	std::vector<DevMimiTfLayer> tf_layers;
	id<MTLBuffer> inv_freq = nil;
	bool has_downsample = false;
	DevConv1d downsample;
	DevLinear sem_in_proj;
	id<MTLBuffer> sem_codebook = nil;
	DevLinear ac_in_proj;
	std::vector<id<MTLBuffer>> ac_codebooks;
};

struct TtsPsos {
	id<MTLComputePipelineState> rmsnorm = nil;
	id<MTLComputePipelineState> qk_norm_rope = nil;
	id<MTLComputePipelineState> gemm_f16 = nil;
	id<MTLComputePipelineState> gemv_f16 = nil;
	id<MTLComputePipelineState> gemm_f32 = nil;
	id<MTLComputePipelineState> gemv_f32 = nil;
	id<MTLComputePipelineState> swiglu = nil;
	id<MTLComputePipelineState> gqa_attn = nil;
	id<MTLComputePipelineState> layer_scale_add = nil;
	id<MTLComputePipelineState> rvq_lookup = nil;
	id<MTLComputePipelineState> transpose = nil;
	id<MTLComputePipelineState> causal_conv1d = nil;
	id<MTLComputePipelineState> causal_conv_transpose1d = nil;
	id<MTLComputePipelineState> snake_beta = nil;
	id<MTLComputePipelineState> layernorm = nil;
	id<MTLComputePipelineState> gelu_exact = nil;
	id<MTLComputePipelineState> gamma_res_add = nil;
	id<MTLComputePipelineState> res_add = nil;
	id<MTLComputePipelineState> clamp = nil;
	id<MTLComputePipelineState> conv1d_reflect = nil;
	id<MTLComputePipelineState> vec_add = nil;
	id<MTLComputePipelineState> channel_mean = nil;
	id<MTLComputePipelineState> se_gate_res = nil;
	id<MTLComputePipelineState> asp_stats_cat = nil;
	id<MTLComputePipelineState> asp_pool = nil;
	id<MTLComputePipelineState> elu = nil;
	id<MTLComputePipelineState> mimi_causal_conv1d = nil;
	id<MTLComputePipelineState> rope_neox = nil;
	id<MTLComputePipelineState> rvq_nearest_l2 = nil;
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
				             "MetalTtsBackend: command buffer failed "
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

std::vector<float> build_inv_freq(uint32_t head_dim, float theta)
{
	const uint32_t half = head_dim / 2u;
	std::vector<float> out(half, 0.0f);
	const double dtheta = static_cast<double>(theta);
	const double ddim = static_cast<double>(head_dim);
	for (uint32_t i = 0u; i < half; ++i)
		out[i] = static_cast<float>(1.0 /
		                            std::pow(dtheta, static_cast<double>(2u * i) / ddim));
	return out;
}

bool checked_buf_bytes(uint64_t elems, size_t elem_sz, NSUInteger max_buf_len, size_t &out_bytes)
{
	if (elems > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - 255u))
		return false;
	uint64_t bytes = 0u;
	if (__builtin_mul_overflow(elems, static_cast<uint64_t>(elem_sz), &bytes))
		return false;
	if (bytes > static_cast<uint64_t>(max_buf_len) ||
	    bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		return false;
	}
	out_bytes = static_cast<size_t>(bytes);
	return true;
}

class MetalTtsBackend final : public TtsBackend
{
public:
	MetalTtsBackend() = default;

	~MetalTtsBackend() override
	{
		unload();
		shutdown();
	}

	MetalTtsBackend(const MetalTtsBackend &) = delete;
	MetalTtsBackend &operator=(const MetalTtsBackend &) = delete;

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

	int init(const ModelStore &store, const Qwen3TtsConfig &cfg, std::string *err) override
	{
		unload();
		if (!cfg.valid()) {
			set_err(err, "invalid Qwen3TtsConfig");
			return -EINVAL;
		}
		if (cfg.head_dim > kMaxTtsHeadDim || cfg.cp_head_dim > kMaxTtsHeadDim ||
		    cfg.dec_head_dim > kMaxTtsHeadDim ||
		    (cfg.is_base() && cfg.enc_head_dim > kMaxTtsHeadDim)) {
			set_err(err, "unsupported Qwen3-TTS head_dim for Metal backend (max 512)");
			return -EINVAL;
		}
		const int drc = init_device();
		if (drc != 0) {
			set_err(err, "failed to initialize Metal device for Qwen3-TTS");
			return drc;
		}

		TtsHostWeights w;
		int rc = tts_load_host_weights(store, cfg, w, err, /*load_clone_encoders=*/true);
		if (rc != 0)
			return rc;

		cfg_ = cfg;
		@autoreleasepool {
			rc = upload_weights(w);
			if (rc == 0)
				rc = alloc_persistent_buffers();
		}
		if (rc != 0) {
			unload();
			set_err(err, "failed to allocate Metal Qwen3-TTS buffers");
			return rc;
		}
		initialized_ = true;
		return 0;
	}

	void reset_talker_kv() override
	{
		if (!initialized_)
			return;
		if (talker_kv_cap_ > 0u) {
			const size_t kv_bytes = static_cast<size_t>(talker_kv_cap_) *
			                        cfg_.num_key_value_heads * cfg_.head_dim *
			                        sizeof(float);
			for (id<MTLBuffer> buf : talker_k_) {
				if (buf != nil)
					std::memset([buf contents], 0, kv_bytes);
			}
			for (id<MTLBuffer> buf : talker_v_) {
				if (buf != nil)
					std::memset([buf contents], 0, kv_bytes);
			}
		}
		talker_kv_len_ = 0u;
	}

	void reset_code_predictor_kv() override
	{
		if (!initialized_)
			return;
		const size_t kv_bytes = static_cast<size_t>(kCodePredictorMaxTokens) *
		                        cfg_.cp_num_key_value_heads * cfg_.cp_head_dim *
		                        sizeof(float);
		for (id<MTLBuffer> buf : cp_k_) {
			if (buf != nil)
				std::memset([buf contents], 0, kv_bytes);
		}
		for (id<MTLBuffer> buf : cp_v_) {
			if (buf != nil)
				std::memset([buf contents], 0, kv_bytes);
		}
	}

	int talker_forward(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                   std::vector<float> &out_last_hidden, std::vector<float> &out_logits,
	                   std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "MetalTtsBackend not initialized");
			return -EINVAL;
		}
		if (!inputs_embeds || n_tokens == 0u) {
			set_err(err, "MetalTtsBackend::talker_forward invalid input");
			return -EINVAL;
		}
		if (static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_position_embeddings) {
			set_err(err,
			        "MetalTtsBackend::talker_forward exceeds max_position_embeddings");
			return -EINVAL;
		}

		const uint32_t needed_len = start_pos + n_tokens;
		const uint32_t hidden = cfg_.hidden_size;
		const uint32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;

		@autoreleasepool {
			int rc = ensure_talker_kv(needed_len);
			if (rc == 0)
				rc = ensure_talker_scratch(n_tokens);
			if (rc != 0) {
				if (rc == -EINVAL)
					set_err(err, "Metal Talker buffer size overflow");
				else
					set_err(err, "failed to allocate Metal Talker buffers");
				return rc;
			}

			if (start_pos > talker_kv_len_) {
				const size_t gap_off = static_cast<size_t>(talker_kv_len_) * kv_dim;
				const size_t gap_bytes =
					static_cast<size_t>(start_pos - talker_kv_len_) * kv_dim *
					sizeof(float);
				for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
					std::memset(static_cast<float *>([talker_k_[l] contents]) +
					                    gap_off,
					            0, gap_bytes);
					std::memset(static_cast<float *>([talker_v_[l] contents]) +
					                    gap_off,
					            0, gap_bytes);
				}
			}

			std::memcpy([tk_h_ contents], inputs_embeds,
			            static_cast<size_t>(n_tokens) * hidden * sizeof(float));

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil)
				return -EIO;

			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil)
						return -EIO;
				}
				encode_qwen3_layer(enc, talker_layers_[l], n_tokens, start_pos,
				                   needed_len, hidden, cfg_.num_attention_heads,
				                   cfg_.num_key_value_heads, cfg_.head_dim,
				                   cfg_.intermediate_size, cfg_.rms_norm_eps,
				                   /*interleaved=*/false, 0u, tk_inv_freq_, tk_h_,
				                   tk_norm_, tk_q_, tk_k_, tk_v_, tk_attn_, nil,
				                   tk_gate_, tk_up_, talker_k_[l], talker_v_[l]);
			}

			dispatch_rmsnorm(enc, tk_h_, talker_norm_, tk_last_norm_, 1u, hidden,
			                 (n_tokens - 1u) * hidden, cfg_.rms_norm_eps);
			dispatch_linear(enc, tk_last_norm_, talker_codec_head_, tk_logits_, 1u,
			                false);

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Talker command buffer failed");
				return rc;
			}
			talker_kv_len_ = std::max<uint32_t>(talker_kv_len_, needed_len);

			out_last_hidden.resize(hidden);
			std::memcpy(out_last_hidden.data(), [tk_last_norm_ contents],
			            static_cast<size_t>(hidden) * sizeof(float));
			out_logits.resize(cfg_.vocab_size);
			std::memcpy(out_logits.data(), [tk_logits_ contents],
			            static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
			return 0;
		}
	}

	int code_predictor_step(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                        uint32_t group_idx, std::vector<float> &out_logits,
	                        std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "MetalTtsBackend not initialized");
			return -EINVAL;
		}
		if (!inputs_embeds || n_tokens == 0u) {
			set_err(err, "MetalTtsBackend::code_predictor_step invalid input");
			return -EINVAL;
		}
		if (static_cast<uint64_t>(start_pos) + n_tokens > kCodePredictorMaxTokens) {
			set_err(err, "MetalTtsBackend::code_predictor_step exceeds 64-token limit");
			return -EINVAL;
		}
		if (group_idx >= cfg_.num_code_groups - 1u) {
			set_err(err, "MetalTtsBackend::code_predictor_step group_idx out of range");
			return -EINVAL;
		}
		const uint32_t cp_h = cfg_.cp_hidden_size;
		if (!has_small_to_mtp_ && cfg_.hidden_size != cp_h) {
			set_err(err,
			        "hidden_size != cp_hidden_size without small_to_mtp_projection");
			return -EINVAL;
		}

		@autoreleasepool {
			if (has_small_to_mtp_) {
				std::memcpy([cp_in_ contents], inputs_embeds,
				            static_cast<size_t>(n_tokens) * cfg_.hidden_size *
				                    sizeof(float));
			} else {
				std::memcpy([cp_h_ contents], inputs_embeds,
				            static_cast<size_t>(n_tokens) * cp_h * sizeof(float));
			}

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil)
				return -EIO;

			if (has_small_to_mtp_) {
				dispatch_linear(enc, cp_in_, small_to_mtp_proj_, cp_h_, n_tokens,
				                false);
			}

			const uint32_t kv_len = start_pos + n_tokens;
			for (uint32_t l = 0u; l < cfg_.cp_num_hidden_layers; ++l) {
				encode_qwen3_layer(enc, cp_layers_[l], n_tokens, start_pos, kv_len,
				                   cp_h, cfg_.cp_num_attention_heads,
				                   cfg_.cp_num_key_value_heads, cfg_.cp_head_dim,
				                   cfg_.cp_intermediate_size, cfg_.cp_rms_norm_eps,
				                   /*interleaved=*/false, 0u, cp_inv_freq_, cp_h_,
				                   cp_norm_, cp_q_, cp_k_tmp_, cp_v_tmp_, cp_attn_,
				                   nil, cp_gate_, cp_up_, cp_k_[l], cp_v_[l]);
			}

			dispatch_rmsnorm(enc, cp_h_, cp_norm_w_, cp_last_norm_, 1u, cp_h,
			                 (n_tokens - 1u) * cp_h, cfg_.cp_rms_norm_eps);
			dispatch_linear(enc, cp_last_norm_, cp_lm_heads_[group_idx], cp_logits_, 1u,
			                false);

			const int rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal CodePredictor command buffer failed");
				return rc;
			}

			out_logits.resize(cfg_.cp_vocab_size);
			std::memcpy(out_logits.data(), [cp_logits_ contents],
			            static_cast<size_t>(cfg_.cp_vocab_size) * sizeof(float));
			return 0;
		}
	}

	int decode_audio_codes(const int32_t *codes, uint32_t n_frames,
	                       std::vector<float> &out_pcm_24k, std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "MetalTtsBackend not initialized");
			return -EINVAL;
		}
		if (!codes || n_frames == 0u) {
			set_err(err, "MetalTtsBackend::decode_audio_codes invalid input");
			return -EINVAL;
		}

		const uint32_t G = cfg_.num_code_groups;
		DecScratchLayout layout;
		if (compute_dec_scratch_layout(n_frames, layout) != 0) {
			set_err(err, "decode_audio_codes length overflow");
			return -EINVAL;
		}

		for (uint64_t i = 0u; i < layout.total_codes; ++i) {
			const int32_t c = codes[i];
			if (c < 0 || static_cast<uint32_t>(c) >= cfg_.dec_codebook_size) {
				set_err(err, "decode_audio_codes codec ID out of range at index " +
				                     std::to_string(i));
				return -EINVAL;
			}
		}

		@autoreleasepool {
			int rc = ensure_dec_scratch(n_frames);
			if (rc != 0) {
				if (rc == -EINVAL) {
					set_err(err, "decode_audio_codes length overflow");
				} else {
					set_err(err,
					        "failed to allocate Metal decoder scratch buffers");
				}
				return rc;
			}

			std::memcpy([dec_codes_ contents], codes, layout.codes_bytes);

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil)
				return -EIO;

			const uint32_t T = n_frames;
			const uint32_t vq_dim = dec_.vq_dim;
			const uint32_t cb_dim = cfg_.dec_codebook_dim;
			const uint32_t lat = cfg_.dec_latent_dim;
			const uint32_t pt_h = cfg_.dec_hidden_size;

			/* 1. RVQ lookup -> linear out_proj -> add -> transpose [T, cb_dim] -> [cb_dim, T] */
			dispatch_rvq_lookup(enc, dec_codes_, dec_.rvq_first_cb, dec_.rvq_rest_cb,
			                    dec_first_tc_, dec_rest_tc_, T, G,
			                    cfg_.dec_codebook_size, vq_dim);
			dispatch_linear(enc, dec_first_tc_, dec_.rvq_first_out_proj, dec_proj_tc_,
			                T, false);
			dispatch_linear(enc, dec_rest_tc_, dec_.rvq_rest_out_proj, dec_proj_tc_, T,
			                true);
			dispatch_transpose(enc, dec_proj_tc_, dec_a_, T, cb_dim);

			/* 2. Pre-conv: [cb_dim, T] -> [lat, T] */
			dispatch_causal_conv1d(enc, dec_a_, dec_.pre_conv, dec_b_, T, T);

			/* 3. Pre-transformer: [lat, T] -> [T, lat] -> [T, pt_h] -> SWA layers -> [T, lat] -> [lat, T] */
			dispatch_transpose(enc, dec_b_, dec_pt_in_, lat, T);
			dispatch_linear(enc, dec_pt_in_, dec_.pre_tf_in_proj, dec_pt_state_, T,
			                false);

			for (uint32_t l = 0u; l < cfg_.dec_num_hidden_layers; ++l) {
				if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil)
						return -EIO;
				}
				encode_qwen3_layer(enc, dec_.pre_tf_layers[l], T, /*start_pos=*/0u,
				                   T, pt_h, cfg_.dec_num_attention_heads,
				                   cfg_.dec_num_key_value_heads, cfg_.dec_head_dim,
				                   cfg_.dec_intermediate_size,
				                   cfg_.dec_rms_norm_eps,
				                   /*interleaved=*/false, cfg_.dec_sliding_window,
				                   dec_inv_freq_, dec_pt_state_, dec_pt_norm_,
				                   dec_pt_q_, dec_pt_k_tmp_, dec_pt_v_tmp_,
				                   dec_pt_attn_, dec_pt_attn_tmp_, dec_pt_gate_,
				                   dec_pt_up_, dec_pt_k_cache_, dec_pt_v_cache_);
			}

			dispatch_rmsnorm(enc, dec_pt_state_, dec_.pre_tf_norm, dec_pt_norm_, T,
			                 pt_h, 0u, cfg_.dec_rms_norm_eps);
			dispatch_linear(enc, dec_pt_norm_, dec_.pre_tf_out_proj, dec_pt_in_, T,
			                false);
			dispatch_transpose(enc, dec_pt_in_, dec_a_, T, lat);

			/* 4. Upsample stages: CausalConvTranspose1d + ConvNeXtBlock */
			id<MTLBuffer> cur_buf = dec_a_;
			id<MTLBuffer> tmp_b = dec_b_;
			id<MTLBuffer> tmp_c = dec_c_;
			uint32_t cur_T = T;

			for (size_t i = 0u; i < dec_.upsample.size(); ++i) {
				const DevUpsampleStage &st = dec_.upsample[i];
				const uint32_t next_T = cur_T * st.conv_t.stride;

				dispatch_causal_conv_transpose1d(enc, cur_buf, st.conv_t, tmp_b,
				                                 cur_T, next_T);
				dispatch_causal_conv1d(enc, tmp_b, st.convnext.dwconv, tmp_c,
				                       next_T, next_T);
				dispatch_layernorm(enc, tmp_c, st.convnext.norm_w,
				                   st.convnext.norm_b, cur_buf, lat, next_T, 1e-6f);
				dispatch_linear(enc, cur_buf, st.convnext.pwconv1, dec_pw1_, next_T,
				                false);
				const uint64_t pw1_cnt = static_cast<uint64_t>(next_T) * 4u * lat;
				dispatch_gelu_exact(enc, dec_pw1_, static_cast<uint32_t>(pw1_cnt));
				dispatch_linear(enc, dec_pw1_, st.convnext.pwconv2, tmp_c, next_T,
				                false);
				dispatch_gamma_res_add(enc, tmp_c, st.convnext.gamma, tmp_b, lat,
				                       next_T);

				std::swap(cur_buf, tmp_b);
				cur_T = next_T;
			}

			/* 5. Decoder: initial CausalConv1d(k=7) -> BigVGAN blocks -> final SnakeBeta + CausalConv1d(k=7) */
			uint32_t cur_C = cfg_.dec_decoder_dim;
			dispatch_causal_conv1d(enc, cur_buf, dec_.dec_in_conv, tmp_b, cur_T, cur_T);
			std::swap(cur_buf, tmp_b);

			for (size_t b = 0u; b < dec_.dec_blocks.size(); ++b) {
				if (b > 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil)
						return -EIO;
				}
				const DevDecoderBlock &blk = dec_.dec_blocks[b];
				const uint32_t r = blk.conv_t.stride;
				const uint32_t c_out = blk.conv_t.out_channels;
				const uint32_t next_T = cur_T * r;

				dispatch_snake_beta(enc, cur_buf, blk.snake, tmp_b, cur_C, cur_T);
				dispatch_causal_conv_transpose1d(enc, tmp_b, blk.conv_t, tmp_c,
				                                 cur_T, next_T);
				std::swap(cur_buf, tmp_c);
				cur_C = c_out;
				cur_T = next_T;

				for (size_t u = 0u; u < 3u; ++u) {
					const DevDecoderResUnit &ru = blk.res_units[u];
					dispatch_snake_beta(enc, cur_buf, ru.act1, tmp_b, cur_C,
					                    cur_T);
					dispatch_causal_conv1d(enc, tmp_b, ru.conv1, tmp_c, cur_T,
					                       cur_T);
					dispatch_snake_beta(enc, tmp_c, ru.act2, tmp_b, cur_C,
					                    cur_T);
					dispatch_causal_conv1d(enc, tmp_b, ru.conv2, tmp_c, cur_T,
					                       cur_T);
					dispatch_res_add(enc, tmp_c, cur_buf, cur_C * cur_T);
				}
			}

			dispatch_snake_beta(enc, cur_buf, dec_.dec_out_snake, tmp_b, cur_C, cur_T);
			dispatch_causal_conv1d(enc, tmp_b, dec_.dec_out_conv, dec_pcm_, cur_T,
			                       cur_T);
			dispatch_clamp(enc, dec_pcm_, cur_T);

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal 12 Hz decoder command buffer failed");
				return rc;
			}

			out_pcm_24k.resize(cur_T);
			std::memcpy(out_pcm_24k.data(), [dec_pcm_ contents],
			            static_cast<size_t>(cur_T) * sizeof(float));
			return 0;
		}
	}

	bool supports_voice_cloning() const override
	{
		return initialized_ && has_speaker_encoder_ && has_speech_encoder_;
	}

	int extract_speaker_embedding(const float *pcm_24k, size_t n_samples,
	                              std::vector<float> &out_embedding,
	                              std::string *err = nullptr) override
	{
		out_embedding.clear();
		if (!initialized_) {
			set_err(err, "MetalTtsBackend not initialized");
			return -EINVAL;
		}
		if (!has_speaker_encoder_) {
			set_err(err, "speaker_encoder weights are not loaded (Base checkpoint "
			             "required)");
			return -ENOTSUP;
		}
		if (!pcm_24k || n_samples == 0u) {
			set_err(err, "empty reference PCM for speaker_encoder");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n_samples; ++i) {
			if (!std::isfinite(pcm_24k[i])) {
				set_err(err, "reference PCM contains non-finite samples");
				return -EINVAL;
			}
		}

		std::vector<float> mel;
		uint32_t T = 0u;
		int rc = audio_compute_qwen3_spk_mel(pcm_24k, n_samples, cfg_.spk_sample_rate,
		                                     cfg_.spk_mel_dim, cfg_.spk_n_fft,
		                                     cfg_.spk_hop_length, cfg_.spk_win_length,
		                                     cfg_.spk_fmin, cfg_.spk_fmax, mel, T, err);
		if (rc != 0)
			return rc;
		if (T == 0u) {
			set_err(err, "speaker_encoder mel produced 0 frames");
			return -EINVAL;
		}

		@autoreleasepool {
			rc = ensure_spk_scratch(T);
			if (rc != 0) {
				set_err(err, rc == -EINVAL
				                     ? "speaker_encoder buffer length overflow"
				                     : "failed to allocate Metal speaker_encoder "
				                       "scratch");
				return rc;
			}

			std::memcpy([spk_mel_ contents], mel.data(), mel.size() * sizeof(float));

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil)
				return -EIO;

			/* Block 0: TDNN (reflect-pad k=5 + ReLU) */
			dispatch_conv1d_reflect(enc, spk_mel_, spk_.block0, spk_x_, T,
			                        /*act_mode=*/1u, 0u, 0u);

			/* Blocks 1..3: SE-Res2Net blocks */
			const uint32_t c4 = cfg_.spk_channels[4];
			uint32_t prev_c = cfg_.spk_channels[0];
			uint32_t mfa_elem_off = 0u;

			for (size_t b = 0u; b < 3u; ++b) {
				const DevSeRes2NetBlock &blk = spk_.blocks[b];
				const uint32_t C = cfg_.spk_channels[b + 1u];
				const uint32_t S = cfg_.spk_res2net_scale;
				const uint32_t chunk_c = C / S;
				const uint32_t chunk_elems = chunk_c * T;

				dispatch_conv1d_reflect(enc, spk_x_, blk.tdnn1, spk_y_, T,
				                        /*act_mode=*/1u, 0u, 0u);

				dispatch_vec_add(enc, spk_y_, dummy_, spk_r2_, chunk_elems, 0u, 0u,
				                 0u, false);
				for (uint32_t s = 1u; s < S; ++s) {
					const uint32_t s_off = s * chunk_elems;
					if (s == 1u) {
						dispatch_conv1d_reflect(enc, spk_y_, blk.res2[0],
						                        spk_r2_, T, /*act_mode=*/1u,
						                        s_off, s_off);
					} else {
						const uint32_t prev_off = (s - 1u) * chunk_elems;
						dispatch_vec_add(enc, spk_y_, spk_r2_, spk_slice_,
						                 chunk_elems, s_off, prev_off, 0u,
						                 true);
						dispatch_conv1d_reflect(
							enc, spk_slice_, blk.res2[s - 1u], spk_r2_,
							T, /*act_mode=*/1u, 0u, s_off);
					}
				}

				dispatch_conv1d_reflect(enc, spk_r2_, blk.tdnn2, spk_y_, T,
				                        /*act_mode=*/1u, 0u, 0u);

				/* Squeeze-and-Excitation */
				dispatch_channel_mean(enc, spk_y_, spk_se_mean_, C, T);
				dispatch_conv1d_reflect(enc, spk_se_mean_, blk.se_conv1,
				                        spk_se_mid_, 1u, /*act_mode=*/1u, 0u, 0u);
				dispatch_conv1d_reflect(enc, spk_se_mid_, blk.se_conv2,
				                        spk_se_gate_, 1u, /*act_mode=*/0u, 0u, 0u);
				dispatch_se_gate_res(enc, spk_y_, spk_se_gate_, spk_x_, C, T,
				                     prev_c == C);

				dispatch_vec_add(enc, spk_y_, dummy_, spk_mfa_in_, C * T, 0u, 0u,
				                 mfa_elem_off, false);
				mfa_elem_off += C * T;

				std::swap(spk_x_, spk_y_);
				prev_c = C;
			}

			/* Multi-layer Feature Aggregation + ASP + FC */
			dispatch_conv1d_reflect(enc, spk_mfa_in_, spk_.mfa, spk_m_, T,
			                        /*act_mode=*/1u, 0u, 0u);
			dispatch_asp_stats_cat(enc, spk_m_, spk_asp_cat_, c4, T);
			dispatch_conv1d_reflect(enc, spk_asp_cat_, spk_.asp_tdnn, spk_asp_h_, T,
			                        /*act_mode=*/2u, 0u, 0u);
			dispatch_conv1d_reflect(enc, spk_asp_h_, spk_.asp_conv, spk_asp_logits_, T,
			                        /*act_mode=*/0u, 0u, 0u);
			dispatch_asp_pool(enc, spk_m_, spk_asp_logits_, spk_pooled_, c4, T);
			dispatch_conv1d_reflect(enc, spk_pooled_, spk_.fc, spk_out_, 1u,
			                        /*act_mode=*/0u, 0u, 0u);

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal speaker_encoder command buffer failed");
				return rc;
			}

			const uint32_t edim = cfg_.resolved_spk_enc_dim();
			out_embedding.resize(edim);
			std::memcpy(out_embedding.data(), [spk_out_ contents],
			            static_cast<size_t>(edim) * sizeof(float));
			return 0;
		}
	}

	int encode_audio_codes(const float *pcm_24k, size_t n_samples,
	                       std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
	                       std::string *err = nullptr) override
	{
		out_codes.clear();
		out_n_frames = 0u;
		if (!initialized_) {
			set_err(err, "MetalTtsBackend not initialized");
			return -EINVAL;
		}
		if (!has_speech_encoder_) {
			set_err(err, "speech_tokenizer encoder weights are not loaded (Base "
			             "checkpoint required)");
			return -ENOTSUP;
		}
		if (!pcm_24k || n_samples == 0u) {
			set_err(err, "empty reference PCM for speech_tokenizer encoder");
			return -EINVAL;
		}
		if (n_samples >
		    static_cast<size_t>(kMaxMaxRefAudioSec) * cfg_.enc_input_sample_rate) {
			set_err(err, "reference audio exceeds maximum sample count");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n_samples; ++i) {
			if (!std::isfinite(pcm_24k[i])) {
				set_err(err, "reference PCM contains non-finite samples");
				return -EINVAL;
			}
		}

		const uint32_t in_T = static_cast<uint32_t>(n_samples);

		@autoreleasepool {
			int rc = ensure_enc_scratch(in_T);
			if (rc != 0) {
				set_err(err, rc == -EINVAL
				                     ? "encode_audio_codes length overflow"
				                     : "failed to allocate Metal speech_encoder "
				                       "scratch");
				return rc;
			}

			std::memcpy([enc_a_ contents], pcm_24k, n_samples * sizeof(float));

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil)
				return -EIO;

			/* 1. SEANet causal encoder */
			uint32_t cur_T = in_T;
			uint32_t cur_C = cfg_.enc_num_filters;
			dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.in_conv, enc_b_, cur_T,
			                            cur_T);
			std::swap(enc_a_, enc_b_);

			for (size_t s = 0u; s < enc_.res_units.size(); ++s) {
				const uint32_t mid_c = cur_C / cfg_.enc_compress;
				const uint32_t r = enc_.down_convs[s].stride;
				const uint32_t next_C = cur_C * 2u;
				const uint32_t next_T = (cur_T + r - 1u) / r;

				dispatch_elu(enc, enc_a_, enc_b_, cur_C * cur_T);
				dispatch_mimi_causal_conv1d(enc, enc_b_, enc_.res_units[s].conv1,
				                            enc_c_, cur_T, cur_T);
				dispatch_elu(enc, enc_c_, enc_c_, mid_c * cur_T);
				dispatch_mimi_causal_conv1d(enc, enc_c_, enc_.res_units[s].conv2,
				                            enc_b_, cur_T, cur_T);
				dispatch_res_add(enc, enc_b_, enc_a_, cur_C * cur_T);

				dispatch_elu(enc, enc_a_, enc_a_, cur_C * cur_T);
				dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.down_convs[s], enc_b_,
				                            cur_T, next_T);
				std::swap(enc_a_, enc_b_);
				cur_C = next_C;
				cur_T = next_T;
			}

			dispatch_elu(enc, enc_a_, enc_a_, cur_C * cur_T);
			dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.out_conv, enc_b_, cur_T,
			                            cur_T);

			/* 2. Causal encoder transformer ([T, enc_hidden_size]) */
			const uint32_t H = cfg_.enc_hidden_size;
			dispatch_transpose(enc, enc_b_, enc_tf_state_, H, cur_T);

			for (uint32_t l = 0u; l < cfg_.enc_num_hidden_layers; ++l) {
				if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil)
						return -EIO;
				}
				const DevMimiTfLayer &lw = enc_.tf_layers[l];
				dispatch_layernorm(enc, enc_tf_state_, lw.input_ln_w, lw.input_ln_b,
				                   enc_tf_norm_, H, cur_T, cfg_.enc_norm_eps,
				                   /*in_is_tc=*/true);
				dispatch_linear(enc, enc_tf_norm_, lw.q_proj, enc_tf_q_, cur_T,
				                false);
				dispatch_linear(enc, enc_tf_norm_, lw.k_proj, enc_tf_k_, cur_T,
				                false);
				dispatch_linear(enc, enc_tf_norm_, lw.v_proj, enc_tf_v_, cur_T,
				                false);
				dispatch_rope_neox(enc, enc_tf_q_, enc_tf_k_, enc_.inv_freq, cur_T,
				                   cfg_.enc_num_attention_heads,
				                   cfg_.enc_num_key_value_heads, cfg_.enc_head_dim);
				dispatch_gqa_attn(enc, enc_tf_q_, enc_tf_k_, enc_tf_v_,
				                  enc_tf_attn_, cur_T, /*start_pos=*/0u, cur_T,
				                  cfg_.enc_num_attention_heads,
				                  cfg_.enc_num_key_value_heads, cfg_.enc_head_dim,
				                  cfg_.enc_sliding_window);
				dispatch_linear(enc, enc_tf_attn_, lw.o_proj, enc_tf_tmp_, cur_T,
				                false);
				dispatch_layer_scale_add(enc, enc_tf_tmp_, lw.attn_scale,
				                         enc_tf_state_, cur_T, H);

				dispatch_layernorm(enc, enc_tf_state_, lw.post_attn_ln_w,
				                   lw.post_attn_ln_b, enc_tf_norm_, H, cur_T,
				                   cfg_.enc_norm_eps, /*in_is_tc=*/true);
				dispatch_linear(enc, enc_tf_norm_, lw.fc1, enc_tf_mlp_, cur_T,
				                false);
				dispatch_gelu_exact(enc, enc_tf_mlp_,
				                    cur_T * cfg_.enc_intermediate_size);
				dispatch_linear(enc, enc_tf_mlp_, lw.fc2, enc_tf_tmp_, cur_T,
				                false);
				dispatch_layer_scale_add(enc, enc_tf_tmp_, lw.mlp_scale,
				                         enc_tf_state_, cur_T, H);
			}

			/* 3. Optional 25 Hz -> 12.5 Hz causal downsample */
			id<MTLBuffer> latent_tc = enc_tf_state_;
			uint32_t T_out = cur_T;
			if (enc_.has_downsample) {
				const uint32_t ds = enc_.downsample.stride;
				T_out = (cur_T + ds - 1u) / ds;
				dispatch_transpose(enc, enc_tf_state_, enc_a_, cur_T, H);
				dispatch_mimi_causal_conv1d(enc, enc_a_, enc_.downsample, enc_b_,
				                            cur_T, T_out, /*replicate_pad=*/true);
				dispatch_transpose(enc, enc_b_, enc_latent_tc_, H, T_out);
				latent_tc = enc_latent_tc_;
			}

			/* 4. Split semantic + acoustic RVQ quantization */
			const uint32_t G = cfg_.num_code_groups;
			const uint32_t cb_size = cfg_.enc_codebook_size;
			const uint32_t cb_dim = cfg_.enc_codebook_dim;

			dispatch_linear(enc, latent_tc, enc_.sem_in_proj, enc_sem_z_, T_out, false);
			dispatch_linear(enc, latent_tc, enc_.ac_in_proj, enc_ac_z_, T_out, false);

			dispatch_rvq_nearest_l2(enc, enc_sem_z_, enc_.sem_codebook, enc_codes_,
			                        T_out, G, cb_size, cb_dim, 0u, false);
			for (uint32_t g = 0u; g < G - 1u; ++g) {
				dispatch_rvq_nearest_l2(enc, enc_ac_z_, enc_.ac_codebooks[g],
				                        enc_codes_, T_out, G, cb_size, cb_dim,
				                        g + 1u, true);
			}

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal speech_encoder command buffer failed");
				return rc;
			}

			out_n_frames = T_out;
			out_codes.resize(static_cast<size_t>(T_out) * G);
			std::memcpy(out_codes.data(), [enc_codes_ contents],
			            out_codes.size() * sizeof(int32_t));
			return 0;
		}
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
			std::fprintf(stderr,
			             "MetalTtsBackend: compiling embedded kernels failed: %s\n",
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
			return -EINVAL;
		}
		return 0;
	}

	id<MTLComputePipelineState> make_pso(const char *name)
	{
		NSString *ns_name = [NSString stringWithUTF8String:name];
		id<MTLFunction> fn = [library_ newFunctionWithName:ns_name];
		if (fn == nil) {
			std::fprintf(stderr, "MetalTtsBackend: kernel '%s' not found\n", name);
			return nil;
		}
		NSError *nserr = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&nserr];
		[fn release];
		if (pso == nil) {
			std::fprintf(stderr, "MetalTtsBackend: PSO '%s' failed: %s\n", name,
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
		}
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char *name;
			id<MTLComputePipelineState> TtsPsos::*slot;
		};
		const Spec specs[] = {
			{"tts_rmsnorm_f32", &TtsPsos::rmsnorm},
			{"tts_qk_norm_rope_f32", &TtsPsos::qk_norm_rope},
			{"tts_gemm_f16", &TtsPsos::gemm_f16},
			{"tts_gemv_f16", &TtsPsos::gemv_f16},
			{"tts_gemm_f32", &TtsPsos::gemm_f32},
			{"tts_gemv_f32", &TtsPsos::gemv_f32},
			{"tts_swiglu_f32", &TtsPsos::swiglu},
			{"tts_gqa_attn_f32", &TtsPsos::gqa_attn},
			{"tts_layer_scale_add_f32", &TtsPsos::layer_scale_add},
			{"tts_rvq_lookup_f32", &TtsPsos::rvq_lookup},
			{"tts_transpose_f32", &TtsPsos::transpose},
			{"tts_causal_conv1d_f32", &TtsPsos::causal_conv1d},
			{"tts_causal_conv_transpose1d_f32", &TtsPsos::causal_conv_transpose1d},
			{"tts_snake_beta_f32", &TtsPsos::snake_beta},
			{"tts_layernorm_f32", &TtsPsos::layernorm},
			{"tts_gelu_exact_f32", &TtsPsos::gelu_exact},
			{"tts_gamma_res_add_f32", &TtsPsos::gamma_res_add},
			{"tts_res_add_f32", &TtsPsos::res_add},
			{"tts_clamp_f32", &TtsPsos::clamp},
			{"tts_conv1d_reflect_f32", &TtsPsos::conv1d_reflect},
			{"tts_vec_add_f32", &TtsPsos::vec_add},
			{"tts_channel_mean_f32", &TtsPsos::channel_mean},
			{"tts_se_gate_res_f32", &TtsPsos::se_gate_res},
			{"tts_asp_stats_cat_f32", &TtsPsos::asp_stats_cat},
			{"tts_asp_pool_f32", &TtsPsos::asp_pool},
			{"tts_elu_f32", &TtsPsos::elu},
			{"tts_mimi_causal_conv1d_f32", &TtsPsos::mimi_causal_conv1d},
			{"tts_rope_neox_f32", &TtsPsos::rope_neox},
			{"tts_rvq_nearest_l2_f32", &TtsPsos::rvq_nearest_l2},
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
		return [device_
			newBufferWithLength:static_cast<NSUInteger>(std::max<size_t>(bytes, 16u))
				    options:MTLResourceStorageModeShared];
	}

	int upload_f32(const std::vector<float> &v, id<MTLBuffer> &out)
	{
		if (v.empty())
			return 0;
		out = [device_ newBufferWithBytes:v.data()
					   length:static_cast<NSUInteger>(v.size() * sizeof(float))
					  options:MTLResourceStorageModeShared];
		return out == nil ? -ENOMEM : 0;
	}

	int upload_f16(const std::vector<float> &v, id<MTLBuffer> &out)
	{
		if (v.empty())
			return 0;
		id<MTLBuffer> b = new_shared(v.size() * sizeof(_Float16));
		if (b == nil)
			return -ENOMEM;
		_Float16 *dst = static_cast<_Float16 *>([b contents]);
		for (size_t i = 0u; i < v.size(); ++i)
			dst[i] = static_cast<_Float16>(v[i]);
		out = b;
		return 0;
	}

	int upload_linear(const TtsLinearF32 &src, bool use_f32, DevLinear &dst)
	{
		dst.out_dim = src.out_dim;
		dst.in_dim = src.in_dim;
		dst.is_f32 = use_f32;
		int rc = use_f32 ? upload_f32(src.weight, dst.w) : upload_f16(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_conv1d(const TtsConv1dF32 &src, DevConv1d &dst)
	{
		dst.out_channels = src.out_channels;
		dst.in_channels = src.in_channels;
		dst.kernel_size = src.kernel_size;
		dst.stride = src.stride;
		dst.dilation = src.dilation;
		dst.groups = src.groups;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_conv_transpose1d(const TtsConvTranspose1dF32 &src, DevConvTranspose1d &dst)
	{
		dst.in_channels = src.in_channels;
		dst.out_channels = src.out_channels;
		dst.kernel_size = src.kernel_size;
		dst.stride = src.stride;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_snake(const TtsSnakeBetaF32 &src, uint32_t channels, DevSnakeBeta &dst)
	{
		dst.channels = channels;
		int rc = upload_f32(src.alpha, dst.alpha);
		if (rc == 0)
			rc = upload_f32(src.beta, dst.beta);
		return rc;
	}

	int upload_qwen3_layer(const TtsQwen3LayerWeights &src, bool use_f32, DevQwen3Layer &dst)
	{
		int rc = upload_f32(src.input_ln, dst.input_ln);
		if (rc == 0)
			rc = upload_f32(src.post_attn_ln, dst.post_attn_ln);
		if (rc == 0)
			rc = upload_f32(src.q_norm, dst.q_norm);
		if (rc == 0)
			rc = upload_f32(src.k_norm, dst.k_norm);
		if (rc == 0)
			rc = upload_f32(src.attn_scale, dst.attn_scale);
		if (rc == 0)
			rc = upload_f32(src.mlp_scale, dst.mlp_scale);
		if (rc == 0)
			rc = upload_linear(src.q_proj, use_f32, dst.q_proj);
		if (rc == 0)
			rc = upload_linear(src.k_proj, use_f32, dst.k_proj);
		if (rc == 0)
			rc = upload_linear(src.v_proj, use_f32, dst.v_proj);
		if (rc == 0)
			rc = upload_linear(src.o_proj, use_f32, dst.o_proj);
		if (rc == 0)
			rc = upload_linear(src.gate_proj, use_f32, dst.gate_proj);
		if (rc == 0)
			rc = upload_linear(src.up_proj, use_f32, dst.up_proj);
		if (rc == 0)
			rc = upload_linear(src.down_proj, use_f32, dst.down_proj);
		return rc;
	}

	int upload_weights(const TtsHostWeights &w)
	{
		int rc = 0;

		/* Talker (FP16 linears, FP32 norms/inv_freq) */
		talker_layers_.resize(w.talker_layers.size());
		for (size_t l = 0u; rc == 0 && l < w.talker_layers.size(); ++l)
			rc = upload_qwen3_layer(w.talker_layers[l], false, talker_layers_[l]);
		if (rc == 0)
			rc = upload_f32(w.talker_norm, talker_norm_);
		if (rc == 0)
			rc = upload_linear(w.talker_codec_head, false, talker_codec_head_);
		if (rc == 0)
			rc = upload_f32(build_inv_freq(cfg_.head_dim, cfg_.rope_theta),
			                tk_inv_freq_);

		/* CodePredictor (FP16 linears, FP32 norms/inv_freq) */
		has_small_to_mtp_ = w.has_small_to_mtp;
		if (rc == 0 && has_small_to_mtp_)
			rc = upload_linear(w.small_to_mtp_proj, false, small_to_mtp_proj_);
		cp_layers_.resize(w.cp_layers.size());
		for (size_t l = 0u; rc == 0 && l < w.cp_layers.size(); ++l)
			rc = upload_qwen3_layer(w.cp_layers[l], false, cp_layers_[l]);
		if (rc == 0)
			rc = upload_f32(w.cp_norm, cp_norm_w_);
		cp_lm_heads_.resize(w.cp_lm_heads.size());
		for (size_t g = 0u; rc == 0 && g < w.cp_lm_heads.size(); ++g)
			rc = upload_linear(w.cp_lm_heads[g], false, cp_lm_heads_[g]);
		if (rc == 0)
			rc = upload_f32(build_inv_freq(cfg_.cp_head_dim, cfg_.cp_rope_theta),
			                cp_inv_freq_);

		/* 12 Hz Speech Tokenizer Decoder (FP32 weights throughout) */
		const TtsSpeechDecoderWeights &dsrc = w.decoder;
		dec_.vq_dim = dsrc.vq_dim;
		if (rc == 0)
			rc = upload_f32(dsrc.rvq_first_codebook, dec_.rvq_first_cb);
		if (rc == 0)
			rc = upload_linear(dsrc.rvq_first_out_proj, true, dec_.rvq_first_out_proj);
		if (rc == 0 && !dsrc.rvq_rest_codebooks.empty()) {
			const size_t each = dsrc.rvq_rest_codebooks[0].size();
			std::vector<float> flat(dsrc.rvq_rest_codebooks.size() * each, 0.0f);
			for (size_t g = 0u; g < dsrc.rvq_rest_codebooks.size(); ++g) {
				if (dsrc.rvq_rest_codebooks[g].size() != each)
					return -EINVAL;
				std::memcpy(flat.data() + g * each,
				            dsrc.rvq_rest_codebooks[g].data(),
				            each * sizeof(float));
			}
			rc = upload_f32(flat, dec_.rvq_rest_cb);
		}
		if (rc == 0)
			rc = upload_linear(dsrc.rvq_rest_out_proj, true, dec_.rvq_rest_out_proj);
		if (rc == 0)
			rc = upload_conv1d(dsrc.pre_conv, dec_.pre_conv);
		if (rc == 0)
			rc = upload_linear(dsrc.pre_tf_in_proj, true, dec_.pre_tf_in_proj);
		dec_.pre_tf_layers.resize(dsrc.pre_tf_layers.size());
		for (size_t l = 0u; rc == 0 && l < dsrc.pre_tf_layers.size(); ++l)
			rc = upload_qwen3_layer(dsrc.pre_tf_layers[l], true, dec_.pre_tf_layers[l]);
		if (rc == 0)
			rc = upload_f32(dsrc.pre_tf_norm, dec_.pre_tf_norm);
		if (rc == 0)
			rc = upload_linear(dsrc.pre_tf_out_proj, true, dec_.pre_tf_out_proj);
		if (rc == 0)
			rc = upload_f32(build_inv_freq(cfg_.dec_head_dim, cfg_.dec_rope_theta),
			                dec_inv_freq_);

		dec_.upsample.resize(dsrc.upsample.size());
		for (size_t i = 0u; rc == 0 && i < dsrc.upsample.size(); ++i) {
			const auto &us = dsrc.upsample[i];
			auto &ud = dec_.upsample[i];
			rc = upload_conv_transpose1d(us.conv_t, ud.conv_t);
			if (rc == 0)
				rc = upload_conv1d(us.convnext.dwconv, ud.convnext.dwconv);
			if (rc == 0)
				rc = upload_f32(us.convnext.norm_w, ud.convnext.norm_w);
			if (rc == 0)
				rc = upload_f32(us.convnext.norm_b, ud.convnext.norm_b);
			if (rc == 0)
				rc = upload_linear(us.convnext.pwconv1, true, ud.convnext.pwconv1);
			if (rc == 0)
				rc = upload_linear(us.convnext.pwconv2, true, ud.convnext.pwconv2);
			if (rc == 0)
				rc = upload_f32(us.convnext.gamma, ud.convnext.gamma);
		}

		if (rc == 0)
			rc = upload_conv1d(dsrc.dec_in_conv, dec_.dec_in_conv);
		dec_.dec_blocks.resize(dsrc.dec_blocks.size());
		for (size_t b = 0u; rc == 0 && b < dsrc.dec_blocks.size(); ++b) {
			const auto &bs = dsrc.dec_blocks[b];
			auto &bd = dec_.dec_blocks[b];
			const uint32_t c_in = cfg_.dec_decoder_dim >> b;
			const uint32_t c_out = c_in >> 1;
			rc = upload_snake(bs.snake, c_in, bd.snake);
			if (rc == 0)
				rc = upload_conv_transpose1d(bs.conv_t, bd.conv_t);
			for (size_t u = 0u; rc == 0 && u < 3u; ++u) {
				rc = upload_snake(bs.res_units[u].act1, c_out,
				                  bd.res_units[u].act1);
				if (rc == 0)
					rc = upload_conv1d(bs.res_units[u].conv1,
					                   bd.res_units[u].conv1);
				if (rc == 0)
					rc = upload_snake(bs.res_units[u].act2, c_out,
					                  bd.res_units[u].act2);
				if (rc == 0)
					rc = upload_conv1d(bs.res_units[u].conv2,
					                   bd.res_units[u].conv2);
			}
		}

		const uint32_t out_dim = cfg_.dec_decoder_dim >> dec_.dec_blocks.size();
		if (rc == 0)
			rc = upload_snake(dsrc.dec_out_snake, out_dim, dec_.dec_out_snake);
		if (rc == 0)
			rc = upload_conv1d(dsrc.dec_out_conv, dec_.dec_out_conv);

		/* Optional Base speaker_encoder (FP32 weights) */
		if (rc == 0 && w.has_speaker_encoder) {
			const TtsSpeakerEncoderWeights &ssrc = w.speaker_encoder;
			rc = upload_conv1d(ssrc.block0, spk_.block0);
			for (size_t b = 0u; rc == 0 && b < 3u; ++b) {
				const TtsSeRes2NetBlockWeights &bs = ssrc.blocks[b];
				DevSeRes2NetBlock &bd = spk_.blocks[b];
				rc = upload_conv1d(bs.tdnn1, bd.tdnn1);
				bd.res2.resize(bs.res2.size());
				for (size_t s = 0u; rc == 0 && s < bs.res2.size(); ++s)
					rc = upload_conv1d(bs.res2[s], bd.res2[s]);
				if (rc == 0)
					rc = upload_conv1d(bs.tdnn2, bd.tdnn2);
				if (rc == 0)
					rc = upload_conv1d(bs.se_conv1, bd.se_conv1);
				if (rc == 0)
					rc = upload_conv1d(bs.se_conv2, bd.se_conv2);
			}
			if (rc == 0)
				rc = upload_conv1d(ssrc.mfa, spk_.mfa);
			if (rc == 0)
				rc = upload_conv1d(ssrc.asp_tdnn, spk_.asp_tdnn);
			if (rc == 0)
				rc = upload_conv1d(ssrc.asp_conv, spk_.asp_conv);
			if (rc == 0)
				rc = upload_conv1d(ssrc.fc, spk_.fc);
			if (rc == 0)
				has_speaker_encoder_ = true;
		}

		/* Optional Base speech_tokenizer encoder (FP32 weights) */
		if (rc == 0 && w.has_speech_encoder) {
			const TtsSpeechEncoderWeights &esrc = w.speech_encoder;
			rc = upload_conv1d(esrc.in_conv, enc_.in_conv);
			enc_.res_units.resize(esrc.res_units.size());
			enc_.down_convs.resize(esrc.down_convs.size());
			for (size_t s = 0u; rc == 0 && s < esrc.res_units.size(); ++s) {
				rc = upload_conv1d(esrc.res_units[s].conv1,
				                   enc_.res_units[s].conv1);
				if (rc == 0)
					rc = upload_conv1d(esrc.res_units[s].conv2,
					                   enc_.res_units[s].conv2);
				if (rc == 0)
					rc = upload_conv1d(esrc.down_convs[s], enc_.down_convs[s]);
			}
			if (rc == 0)
				rc = upload_conv1d(esrc.out_conv, enc_.out_conv);

			enc_.tf_layers.resize(esrc.tf_layers.size());
			for (size_t l = 0u; rc == 0 && l < esrc.tf_layers.size(); ++l) {
				const TtsMimiTransformerLayerWeights &ls = esrc.tf_layers[l];
				DevMimiTfLayer &ld = enc_.tf_layers[l];
				rc = upload_f32(ls.input_ln_w, ld.input_ln_w);
				if (rc == 0)
					rc = upload_f32(ls.input_ln_b, ld.input_ln_b);
				if (rc == 0)
					rc = upload_f32(ls.post_attn_ln_w, ld.post_attn_ln_w);
				if (rc == 0)
					rc = upload_f32(ls.post_attn_ln_b, ld.post_attn_ln_b);
				if (rc == 0)
					rc = upload_f32(ls.attn_scale, ld.attn_scale);
				if (rc == 0)
					rc = upload_f32(ls.mlp_scale, ld.mlp_scale);
				if (rc == 0)
					rc = upload_linear(ls.q_proj, true, ld.q_proj);
				if (rc == 0)
					rc = upload_linear(ls.k_proj, true, ld.k_proj);
				if (rc == 0)
					rc = upload_linear(ls.v_proj, true, ld.v_proj);
				if (rc == 0)
					rc = upload_linear(ls.o_proj, true, ld.o_proj);
				if (rc == 0)
					rc = upload_linear(ls.fc1, true, ld.fc1);
				if (rc == 0)
					rc = upload_linear(ls.fc2, true, ld.fc2);
			}
			if (rc == 0)
				rc = upload_f32(
					build_inv_freq(cfg_.enc_head_dim, cfg_.enc_rope_theta),
					enc_.inv_freq);

			enc_.has_downsample = esrc.has_downsample;
			if (rc == 0 && enc_.has_downsample)
				rc = upload_conv1d(esrc.downsample, enc_.downsample);

			/* tts_mimi_causal_conv1d_f32 implements dilation 1 only. */
			if (rc == 0) {
				bool dil_ok =
					enc_.in_conv.dilation == 1u &&
					enc_.out_conv.dilation == 1u &&
					(!enc_.has_downsample || enc_.downsample.dilation == 1u);
				for (const DevConv1d &c : enc_.down_convs)
					dil_ok = dil_ok && c.dilation == 1u;
				for (const auto &ru : enc_.res_units)
					dil_ok = dil_ok && ru.conv1.dilation == 1u &&
					         ru.conv2.dilation == 1u;
				if (!dil_ok)
					rc = -EINVAL; /* mimi_causal_conv1d is dilation-1 only */
			}

			if (rc == 0)
				rc = upload_linear(esrc.sem_in_proj, true, enc_.sem_in_proj);
			if (rc == 0)
				rc = upload_f32(esrc.sem_codebook, enc_.sem_codebook);
			if (rc == 0)
				rc = upload_linear(esrc.ac_in_proj, true, enc_.ac_in_proj);
			enc_.ac_codebooks.resize(esrc.ac_codebooks.size(), nil);
			for (size_t g = 0u; rc == 0 && g < esrc.ac_codebooks.size(); ++g)
				rc = upload_f32(esrc.ac_codebooks[g], enc_.ac_codebooks[g]);

			if (rc == 0)
				has_speech_encoder_ = true;
		}
		return rc;
	}

	int alloc_persistent_buffers()
	{
		talker_k_.assign(cfg_.num_hidden_layers, nil);
		talker_v_.assign(cfg_.num_hidden_layers, nil);
		talker_kv_cap_ = 0u;
		talker_kv_len_ = 0u;

		tk_last_norm_ = new_shared(static_cast<size_t>(cfg_.hidden_size) * sizeof(float));
		tk_logits_ = new_shared(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
		if (tk_last_norm_ == nil || tk_logits_ == nil)
			return -ENOMEM;

		/* CodePredictor persistent KV + scratch (max 64 tokens) */
		const size_t cp_kv_bytes = static_cast<size_t>(kCodePredictorMaxTokens) *
		                           cfg_.cp_num_key_value_heads * cfg_.cp_head_dim *
		                           sizeof(float);
		cp_k_.assign(cfg_.cp_num_hidden_layers, nil);
		cp_v_.assign(cfg_.cp_num_hidden_layers, nil);
		for (uint32_t l = 0u; l < cfg_.cp_num_hidden_layers; ++l) {
			cp_k_[l] = new_shared(cp_kv_bytes);
			cp_v_[l] = new_shared(cp_kv_bytes);
			if (cp_k_[l] == nil || cp_v_[l] == nil)
				return -ENOMEM;
			std::memset([cp_k_[l] contents], 0, cp_kv_bytes);
			std::memset([cp_v_[l] contents], 0, cp_kv_bytes);
		}

		const size_t cp_t = kCodePredictorMaxTokens;
		const size_t cp_q_dim =
			static_cast<size_t>(cfg_.cp_num_attention_heads) * cfg_.cp_head_dim;
		if (has_small_to_mtp_) {
			cp_in_ = new_shared(cp_t * cfg_.hidden_size * sizeof(float));
			if (cp_in_ == nil)
				return -ENOMEM;
		}
		cp_h_ = new_shared(cp_t * cfg_.cp_hidden_size * sizeof(float));
		cp_norm_ = new_shared(cp_t * cfg_.cp_hidden_size * sizeof(float));
		cp_q_ = new_shared(cp_t * cp_q_dim * sizeof(float));
		cp_k_tmp_ = new_shared(cp_kv_bytes);
		cp_v_tmp_ = new_shared(cp_kv_bytes);
		cp_attn_ = new_shared(cp_t * cp_q_dim * sizeof(float));
		cp_gate_ = new_shared(cp_t * cfg_.cp_intermediate_size * sizeof(float));
		cp_up_ = new_shared(cp_t * cfg_.cp_intermediate_size * sizeof(float));
		cp_last_norm_ =
			new_shared(static_cast<size_t>(cfg_.cp_hidden_size) * sizeof(float));
		cp_logits_ = new_shared(static_cast<size_t>(cfg_.cp_vocab_size) * sizeof(float));
		if (cp_h_ == nil || cp_norm_ == nil || cp_q_ == nil || cp_k_tmp_ == nil ||
		    cp_v_tmp_ == nil || cp_attn_ == nil || cp_gate_ == nil || cp_up_ == nil ||
		    cp_last_norm_ == nil || cp_logits_ == nil) {
			return -ENOMEM;
		}
		return 0;
	}

	struct DecScratchLayout {
		uint64_t total_codes = 0u;
		uint64_t total_pcm = 0u;
		size_t codes_bytes = 0u;
		size_t vq_bytes = 0u;
		size_t cb_bytes = 0u;
		size_t lat_bytes = 0u;
		size_t pt_h_bytes = 0u;
		size_t pt_q_bytes = 0u;
		size_t pt_kv_bytes = 0u;
		size_t pt_ffn_bytes = 0u;
		size_t stage_bytes = 0u;
		size_t pw1_bytes = 0u;
		size_t pcm_bytes = 0u;
	};

	int compute_dec_scratch_layout(uint32_t n_frames, DecScratchLayout &out) const
	{
		const uint64_t T = n_frames;
		const uint64_t G = cfg_.num_code_groups;
		const uint64_t vq_dim = dec_.vq_dim;
		const uint64_t cb_dim = cfg_.dec_codebook_dim;
		const uint64_t lat = cfg_.dec_latent_dim;
		const uint64_t pt_h = cfg_.dec_hidden_size;

		uint64_t pt_q_dim = 0u;
		uint64_t pt_kv_dim = 0u;
		uint64_t total_codes = 0u;
		uint64_t total_pcm = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.dec_num_attention_heads),
		                           static_cast<uint64_t>(cfg_.dec_head_dim), &pt_q_dim) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.dec_num_key_value_heads),
		                           static_cast<uint64_t>(cfg_.dec_head_dim), &pt_kv_dim) ||
		    __builtin_mul_overflow(T, G, &total_codes) ||
		    __builtin_mul_overflow(T, static_cast<uint64_t>(cfg_.decode_upsample_rate),
		                           &total_pcm)) {
			return -EINVAL;
		}

		uint64_t up_T = T;
		for (uint32_t r : cfg_.dec_upsampling_ratios) {
			if (__builtin_mul_overflow(up_T, static_cast<uint64_t>(r), &up_T))
				return -EINVAL;
		}

		uint64_t cb_t_elems = 0u;
		uint64_t lat_up_elems = 0u;
		uint64_t dec_up_elems = 0u;
		if (__builtin_mul_overflow(cb_dim, T, &cb_t_elems) ||
		    __builtin_mul_overflow(lat, up_T, &lat_up_elems) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.dec_decoder_dim), up_T,
		                           &dec_up_elems)) {
			return -EINVAL;
		}
		uint64_t max_stage_elems = std::max({cb_t_elems, lat_up_elems, dec_up_elems});

		uint64_t dec_T = up_T;
		uint32_t cur_C = cfg_.dec_decoder_dim;
		for (uint32_t r : cfg_.dec_upsample_rates) {
			cur_C >>= 1u;
			if (__builtin_mul_overflow(dec_T, static_cast<uint64_t>(r), &dec_T))
				return -EINVAL;
			uint64_t stage_elems = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(cur_C), dec_T,
			                           &stage_elems)) {
				return -EINVAL;
			}
			max_stage_elems = std::max(max_stage_elems, stage_elems);
		}

		uint64_t four_lat = 0u;
		uint64_t pw1_elems = 0u;
		uint64_t pt_ffn_elems = 0u;
		uint64_t pt_q_elems = 0u;
		uint64_t pt_kv_elems = 0u;
		uint64_t vq_elems = 0u;
		uint64_t lat_t_elems = 0u;
		uint64_t pt_h_elems = 0u;
		if (__builtin_mul_overflow(uint64_t{4u}, lat, &four_lat) ||
		    __builtin_mul_overflow(four_lat, up_T, &pw1_elems) ||
		    __builtin_mul_overflow(T, static_cast<uint64_t>(cfg_.dec_intermediate_size),
		                           &pt_ffn_elems) ||
		    __builtin_mul_overflow(T, pt_q_dim, &pt_q_elems) ||
		    __builtin_mul_overflow(T, pt_kv_dim, &pt_kv_elems) ||
		    __builtin_mul_overflow(T, vq_dim, &vq_elems) ||
		    __builtin_mul_overflow(T, lat, &lat_t_elems) ||
		    __builtin_mul_overflow(T, pt_h, &pt_h_elems)) {
			return -EINVAL;
		}

		const NSUInteger max_buf_len = [device_ maxBufferLength];
		size_t total_pcm_bytes = 0u;
		size_t up_t_bytes = 0u;
		if (!checked_buf_bytes(total_codes, sizeof(int32_t), max_buf_len,
		                       out.codes_bytes) ||
		    !checked_buf_bytes(vq_elems, sizeof(float), max_buf_len, out.vq_bytes) ||
		    !checked_buf_bytes(cb_t_elems, sizeof(float), max_buf_len, out.cb_bytes) ||
		    !checked_buf_bytes(lat_t_elems, sizeof(float), max_buf_len, out.lat_bytes) ||
		    !checked_buf_bytes(pt_h_elems, sizeof(float), max_buf_len, out.pt_h_bytes) ||
		    !checked_buf_bytes(pt_q_elems, sizeof(float), max_buf_len, out.pt_q_bytes) ||
		    !checked_buf_bytes(pt_kv_elems, sizeof(float), max_buf_len, out.pt_kv_bytes) ||
		    !checked_buf_bytes(pt_ffn_elems, sizeof(float), max_buf_len,
		                       out.pt_ffn_bytes) ||
		    !checked_buf_bytes(max_stage_elems, sizeof(float), max_buf_len,
		                       out.stage_bytes) ||
		    !checked_buf_bytes(pw1_elems, sizeof(float), max_buf_len, out.pw1_bytes) ||
		    !checked_buf_bytes(dec_T, sizeof(float), max_buf_len, out.pcm_bytes) ||
		    !checked_buf_bytes(total_pcm, sizeof(float), max_buf_len, total_pcm_bytes) ||
		    !checked_buf_bytes(up_T, sizeof(float), max_buf_len, up_t_bytes)) {
			return -EINVAL;
		}

		out.total_codes = total_codes;
		out.total_pcm = total_pcm;
		return 0;
	}

	int ensure_talker_kv(uint32_t needed_len)
	{
		if (needed_len <= talker_kv_cap_)
			return 0;

		uint32_t new_cap = std::max<uint32_t>(needed_len, 64u);
		if (talker_kv_cap_ > 0u && talker_kv_cap_ <= cfg_.max_position_embeddings / 2u)
			new_cap = std::max<uint32_t>(new_cap, talker_kv_cap_ * 2u);
		new_cap = std::min<uint32_t>(new_cap, cfg_.max_position_embeddings);

		uint64_t kv_dim = 0u;
		uint64_t kv_elems = 0u;
		size_t new_bytes = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.num_key_value_heads),
		                           static_cast<uint64_t>(cfg_.head_dim), &kv_dim) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(new_cap), kv_dim, &kv_elems) ||
		    !checked_buf_bytes(kv_elems, sizeof(float), [device_ maxBufferLength],
		                       new_bytes)) {
			return -EINVAL;
		}
		const size_t keep_bytes = static_cast<size_t>(talker_kv_len_) *
		                          static_cast<size_t>(kv_dim) * sizeof(float);

		for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
			id<MTLBuffer> nk = new_shared(new_bytes);
			id<MTLBuffer> nv = new_shared(new_bytes);
			if (nk == nil || nv == nil) {
				release_buf(nk);
				release_buf(nv);
				return -ENOMEM;
			}
			std::memset([nk contents], 0, new_bytes);
			std::memset([nv contents], 0, new_bytes);
			if (keep_bytes > 0u) {
				if (talker_k_[l] != nil)
					std::memcpy([nk contents], [talker_k_[l] contents],
					            keep_bytes);
				if (talker_v_[l] != nil)
					std::memcpy([nv contents], [talker_v_[l] contents],
					            keep_bytes);
			}
			release_buf(talker_k_[l]);
			release_buf(talker_v_[l]);
			talker_k_[l] = nk;
			talker_v_[l] = nv;
		}
		talker_kv_cap_ = new_cap;
		return 0;
	}

	int ensure_talker_scratch(uint32_t n_tokens)
	{
		if (n_tokens <= cap_tk_tokens_)
			return 0;

		const uint32_t alloc_t = std::max<uint32_t>(n_tokens, 32u);
		const uint64_t t = alloc_t;
		uint64_t q_dim = 0u;
		uint64_t kv_dim = 0u;
		uint64_t h_elems = 0u;
		uint64_t q_elems = 0u;
		uint64_t kv_elems = 0u;
		uint64_t ffn_elems = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.num_attention_heads),
		                           static_cast<uint64_t>(cfg_.head_dim), &q_dim) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.num_key_value_heads),
		                           static_cast<uint64_t>(cfg_.head_dim), &kv_dim) ||
		    __builtin_mul_overflow(t, static_cast<uint64_t>(cfg_.hidden_size), &h_elems) ||
		    __builtin_mul_overflow(t, q_dim, &q_elems) ||
		    __builtin_mul_overflow(t, kv_dim, &kv_elems) ||
		    __builtin_mul_overflow(t, static_cast<uint64_t>(cfg_.intermediate_size),
		                           &ffn_elems)) {
			return -EINVAL;
		}

		const NSUInteger max_buf_len = [device_ maxBufferLength];
		size_t h_bytes = 0u;
		size_t q_bytes = 0u;
		size_t kv_bytes = 0u;
		size_t ffn_bytes = 0u;
		if (!checked_buf_bytes(h_elems, sizeof(float), max_buf_len, h_bytes) ||
		    !checked_buf_bytes(q_elems, sizeof(float), max_buf_len, q_bytes) ||
		    !checked_buf_bytes(kv_elems, sizeof(float), max_buf_len, kv_bytes) ||
		    !checked_buf_bytes(ffn_elems, sizeof(float), max_buf_len, ffn_bytes)) {
			return -EINVAL;
		}

		release_talker_scratch();

		tk_h_ = new_shared(h_bytes);
		tk_norm_ = new_shared(h_bytes);
		tk_q_ = new_shared(q_bytes);
		tk_k_ = new_shared(kv_bytes);
		tk_v_ = new_shared(kv_bytes);
		tk_attn_ = new_shared(q_bytes);
		tk_gate_ = new_shared(ffn_bytes);
		tk_up_ = new_shared(ffn_bytes);
		if (tk_h_ == nil || tk_norm_ == nil || tk_q_ == nil || tk_k_ == nil ||
		    tk_v_ == nil || tk_attn_ == nil || tk_gate_ == nil || tk_up_ == nil) {
			release_talker_scratch();
			return -ENOMEM;
		}
		cap_tk_tokens_ = alloc_t;
		return 0;
	}

	int ensure_dec_scratch(uint32_t n_frames)
	{
		if (n_frames <= cap_dec_frames_)
			return 0;

		DecScratchLayout layout;
		const int lrc = compute_dec_scratch_layout(n_frames, layout);
		if (lrc != 0)
			return lrc;

		release_dec_scratch();

		dec_codes_ = new_shared(layout.codes_bytes);
		dec_first_tc_ = new_shared(layout.vq_bytes);
		dec_rest_tc_ = new_shared(layout.vq_bytes);
		dec_proj_tc_ = new_shared(layout.cb_bytes);
		dec_pt_in_ = new_shared(layout.lat_bytes);
		dec_pt_state_ = new_shared(layout.pt_h_bytes);
		dec_pt_norm_ = new_shared(layout.pt_h_bytes);
		dec_pt_q_ = new_shared(layout.pt_q_bytes);
		dec_pt_k_tmp_ = new_shared(layout.pt_kv_bytes);
		dec_pt_v_tmp_ = new_shared(layout.pt_kv_bytes);
		dec_pt_k_cache_ = new_shared(layout.pt_kv_bytes);
		dec_pt_v_cache_ = new_shared(layout.pt_kv_bytes);
		dec_pt_attn_ = new_shared(layout.pt_q_bytes);
		dec_pt_attn_tmp_ = new_shared(layout.pt_h_bytes);
		dec_pt_gate_ = new_shared(layout.pt_ffn_bytes);
		dec_pt_up_ = new_shared(layout.pt_ffn_bytes);
		dec_a_ = new_shared(layout.stage_bytes);
		dec_b_ = new_shared(layout.stage_bytes);
		dec_c_ = new_shared(layout.stage_bytes);
		dec_pw1_ = new_shared(layout.pw1_bytes);
		dec_pcm_ = new_shared(layout.pcm_bytes);

		id<MTLBuffer> bufs[] = {
			dec_codes_,    dec_first_tc_,    dec_rest_tc_,    dec_proj_tc_,
			dec_pt_in_,    dec_pt_state_,    dec_pt_norm_,    dec_pt_q_,
			dec_pt_k_tmp_, dec_pt_v_tmp_,    dec_pt_k_cache_, dec_pt_v_cache_,
			dec_pt_attn_,  dec_pt_attn_tmp_, dec_pt_gate_,    dec_pt_up_,
			dec_a_,        dec_b_,           dec_c_,          dec_pw1_,
			dec_pcm_,
		};
		for (id<MTLBuffer> b : bufs) {
			if (b == nil) {
				release_dec_scratch();
				return -ENOMEM;
			}
		}
		cap_dec_frames_ = n_frames;
		return 0;
	}

	int ensure_spk_scratch(uint32_t n_frames)
	{
		if (n_frames <= cap_spk_frames_)
			return 0;

		const uint64_t T = n_frames;
		const uint32_t max_c = std::max({cfg_.spk_channels[0], cfg_.spk_channels[1],
		                                 cfg_.spk_channels[2], cfg_.spk_channels[3]});
		const uint32_t S = cfg_.spk_res2net_scale;
		const uint32_t max_chunk_c =
			std::max({cfg_.spk_channels[1] / S, cfg_.spk_channels[2] / S,
		                  cfg_.spk_channels[3] / S});
		const uint64_t c4 = cfg_.spk_channels[4];
		const uint64_t edim = cfg_.resolved_spk_enc_dim();

		uint64_t mel_elems = 0u;
		uint64_t xy_elems = 0u;
		uint64_t slice_elems = 0u;
		uint64_t c4_elems = 0u;
		uint64_t asp_cat_elems = 0u;
		uint64_t asp_h_elems = 0u;
		uint64_t pooled_elems = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.spk_mel_dim), T,
		                           &mel_elems) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(max_c), T, &xy_elems) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(max_chunk_c), T, &slice_elems) ||
		    __builtin_mul_overflow(c4, T, &c4_elems) ||
		    __builtin_mul_overflow(uint64_t{3u}, c4_elems, &asp_cat_elems) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.spk_attention_channels), T,
		                           &asp_h_elems) ||
		    __builtin_mul_overflow(uint64_t{2u}, c4, &pooled_elems)) {
			return -EINVAL;
		}

		const NSUInteger max_buf_len = [device_ maxBufferLength];
		size_t mel_bytes = 0u;
		size_t xy_bytes = 0u;
		size_t slice_bytes = 0u;
		size_t se_c_bytes = 0u;
		size_t se_mid_bytes = 0u;
		size_t c4_bytes = 0u;
		size_t asp_cat_bytes = 0u;
		size_t asp_h_bytes = 0u;
		size_t pooled_bytes = 0u;
		size_t out_bytes = 0u;
		if (!checked_buf_bytes(mel_elems, sizeof(float), max_buf_len, mel_bytes) ||
		    !checked_buf_bytes(xy_elems, sizeof(float), max_buf_len, xy_bytes) ||
		    !checked_buf_bytes(slice_elems, sizeof(float), max_buf_len, slice_bytes) ||
		    !checked_buf_bytes(max_c, sizeof(float), max_buf_len, se_c_bytes) ||
		    !checked_buf_bytes(cfg_.spk_se_channels, sizeof(float), max_buf_len,
		                       se_mid_bytes) ||
		    !checked_buf_bytes(c4_elems, sizeof(float), max_buf_len, c4_bytes) ||
		    !checked_buf_bytes(asp_cat_elems, sizeof(float), max_buf_len, asp_cat_bytes) ||
		    !checked_buf_bytes(asp_h_elems, sizeof(float), max_buf_len, asp_h_bytes) ||
		    !checked_buf_bytes(pooled_elems, sizeof(float), max_buf_len, pooled_bytes) ||
		    !checked_buf_bytes(edim, sizeof(float), max_buf_len, out_bytes)) {
			return -EINVAL;
		}

		release_spk_scratch();

		spk_mel_ = new_shared(mel_bytes);
		spk_x_ = new_shared(xy_bytes);
		spk_y_ = new_shared(xy_bytes);
		spk_r2_ = new_shared(xy_bytes);
		spk_slice_ = new_shared(slice_bytes);
		spk_se_mean_ = new_shared(se_c_bytes);
		spk_se_mid_ = new_shared(se_mid_bytes);
		spk_se_gate_ = new_shared(se_c_bytes);
		spk_mfa_in_ = new_shared(c4_bytes);
		spk_m_ = new_shared(c4_bytes);
		spk_asp_cat_ = new_shared(asp_cat_bytes);
		spk_asp_h_ = new_shared(asp_h_bytes);
		spk_asp_logits_ = new_shared(c4_bytes);
		spk_pooled_ = new_shared(pooled_bytes);
		spk_out_ = new_shared(out_bytes);

		id<MTLBuffer> bufs[] = {
			spk_mel_,     spk_x_,      spk_y_,          spk_r2_,     spk_slice_,
			spk_se_mean_, spk_se_mid_, spk_se_gate_,    spk_mfa_in_, spk_m_,
			spk_asp_cat_, spk_asp_h_,  spk_asp_logits_, spk_pooled_, spk_out_,
		};
		for (id<MTLBuffer> b : bufs) {
			if (b == nil) {
				release_spk_scratch();
				return -ENOMEM;
			}
		}
		cap_spk_frames_ = n_frames;
		return 0;
	}

	int ensure_enc_scratch(uint32_t n_samples)
	{
		if (n_samples <= cap_enc_samples_)
			return 0;

		uint32_t cur_T = n_samples;
		uint32_t cur_C = cfg_.enc_num_filters;
		uint64_t max_seanet_elems =
			std::max<uint64_t>(n_samples, static_cast<uint64_t>(cur_C) * cur_T);
		uint64_t max_mid_elems = 1u;
		for (size_t s = 0u; s < enc_.down_convs.size(); ++s) {
			const uint32_t r = enc_.down_convs[s].stride;
			const uint32_t next_T = (cur_T + r - 1u) / r;
			const uint32_t next_C = cur_C * 2u;
			uint64_t e_cur = 0u;
			uint64_t e_next = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(cur_C), cur_T, &e_cur) ||
			    __builtin_mul_overflow(static_cast<uint64_t>(next_C), next_T,
			                           &e_next)) {
				return -EINVAL;
			}
			max_seanet_elems = std::max({max_seanet_elems, e_cur, e_next});
			max_mid_elems = std::max<uint64_t>(
				max_mid_elems,
				static_cast<uint64_t>(cur_C / cfg_.enc_compress) * cur_T);
			cur_T = next_T;
			cur_C = next_C;
		}

		const uint64_t tf_T = cur_T;
		const uint64_t H = cfg_.enc_hidden_size;
		uint64_t tf_h_elems = 0u;
		if (__builtin_mul_overflow(H, tf_T, &tf_h_elems))
			return -EINVAL;
		max_seanet_elems = std::max(max_seanet_elems, tf_h_elems);

		const uint64_t T_out =
			enc_.has_downsample
				? ((tf_T + enc_.downsample.stride - 1u) / enc_.downsample.stride)
				: tf_T;

		uint64_t q_dim = 0u;
		uint64_t kv_dim = 0u;
		uint64_t tf_q_elems = 0u;
		uint64_t tf_kv_elems = 0u;
		uint64_t tf_mlp_elems = 0u;
		uint64_t lat_elems = 0u;
		uint64_t cb_elems = 0u;
		uint64_t code_elems = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(cfg_.enc_num_attention_heads),
		                           static_cast<uint64_t>(cfg_.enc_head_dim), &q_dim) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(cfg_.enc_num_key_value_heads),
		                           static_cast<uint64_t>(cfg_.enc_head_dim), &kv_dim) ||
		    __builtin_mul_overflow(tf_T, q_dim, &tf_q_elems) ||
		    __builtin_mul_overflow(tf_T, kv_dim, &tf_kv_elems) ||
		    __builtin_mul_overflow(tf_T, static_cast<uint64_t>(cfg_.enc_intermediate_size),
		                           &tf_mlp_elems) ||
		    __builtin_mul_overflow(T_out, H, &lat_elems) ||
		    __builtin_mul_overflow(T_out, static_cast<uint64_t>(cfg_.enc_codebook_dim),
		                           &cb_elems) ||
		    __builtin_mul_overflow(T_out, static_cast<uint64_t>(cfg_.num_code_groups),
		                           &code_elems)) {
			return -EINVAL;
		}

		const NSUInteger max_buf_len = [device_ maxBufferLength];
		size_t seanet_bytes = 0u;
		size_t mid_bytes = 0u;
		size_t tf_h_bytes = 0u;
		size_t tf_q_bytes = 0u;
		size_t tf_kv_bytes = 0u;
		size_t tf_mlp_bytes = 0u;
		size_t lat_bytes = 0u;
		size_t cb_bytes = 0u;
		size_t code_bytes = 0u;
		if (!checked_buf_bytes(max_seanet_elems, sizeof(float), max_buf_len,
		                       seanet_bytes) ||
		    !checked_buf_bytes(max_mid_elems, sizeof(float), max_buf_len, mid_bytes) ||
		    !checked_buf_bytes(tf_h_elems, sizeof(float), max_buf_len, tf_h_bytes) ||
		    !checked_buf_bytes(tf_q_elems, sizeof(float), max_buf_len, tf_q_bytes) ||
		    !checked_buf_bytes(tf_kv_elems, sizeof(float), max_buf_len, tf_kv_bytes) ||
		    !checked_buf_bytes(tf_mlp_elems, sizeof(float), max_buf_len, tf_mlp_bytes) ||
		    !checked_buf_bytes(lat_elems, sizeof(float), max_buf_len, lat_bytes) ||
		    !checked_buf_bytes(cb_elems, sizeof(float), max_buf_len, cb_bytes) ||
		    !checked_buf_bytes(code_elems, sizeof(int32_t), max_buf_len, code_bytes)) {
			return -EINVAL;
		}

		release_enc_scratch();

		enc_a_ = new_shared(seanet_bytes);
		enc_b_ = new_shared(seanet_bytes);
		enc_c_ = new_shared(mid_bytes);
		enc_tf_state_ = new_shared(tf_h_bytes);
		enc_tf_norm_ = new_shared(tf_h_bytes);
		enc_tf_q_ = new_shared(tf_q_bytes);
		enc_tf_k_ = new_shared(tf_kv_bytes);
		enc_tf_v_ = new_shared(tf_kv_bytes);
		enc_tf_attn_ = new_shared(tf_q_bytes);
		enc_tf_tmp_ = new_shared(tf_h_bytes);
		enc_tf_mlp_ = new_shared(tf_mlp_bytes);
		enc_latent_tc_ = new_shared(lat_bytes);
		enc_sem_z_ = new_shared(cb_bytes);
		enc_ac_z_ = new_shared(cb_bytes);
		enc_codes_ = new_shared(code_bytes);

		id<MTLBuffer> bufs[] = {
			enc_a_,      enc_b_,         enc_c_,     enc_tf_state_, enc_tf_norm_,
			enc_tf_q_,   enc_tf_k_,      enc_tf_v_,  enc_tf_attn_,  enc_tf_tmp_,
			enc_tf_mlp_, enc_latent_tc_, enc_sem_z_, enc_ac_z_,     enc_codes_,
		};
		for (id<MTLBuffer> b : bufs) {
			if (b == nil) {
				release_enc_scratch();
				return -ENOMEM;
			}
		}
		cap_enc_samples_ = n_samples;
		return 0;
	}

	void release_linear(DevLinear &l)
	{
		release_buf(l.w);
		release_buf(l.b);
		l.out_dim = 0u;
		l.in_dim = 0u;
		l.is_f32 = false;
	}

	void release_conv1d(DevConv1d &c)
	{
		release_buf(c.w);
		release_buf(c.b);
		c.out_channels = 0u;
		c.in_channels = 0u;
	}

	void release_conv_transpose1d(DevConvTranspose1d &c)
	{
		release_buf(c.w);
		release_buf(c.b);
		c.in_channels = 0u;
		c.out_channels = 0u;
	}

	void release_snake(DevSnakeBeta &s)
	{
		release_buf(s.alpha);
		release_buf(s.beta);
		s.channels = 0u;
	}

	void release_qwen3_layer(DevQwen3Layer &l)
	{
		release_buf(l.input_ln);
		release_buf(l.post_attn_ln);
		release_buf(l.q_norm);
		release_buf(l.k_norm);
		release_buf(l.attn_scale);
		release_buf(l.mlp_scale);
		release_linear(l.q_proj);
		release_linear(l.k_proj);
		release_linear(l.v_proj);
		release_linear(l.o_proj);
		release_linear(l.gate_proj);
		release_linear(l.up_proj);
		release_linear(l.down_proj);
	}

	void release_talker_scratch()
	{
		id<MTLBuffer> *bufs[] = {&tk_h_, &tk_norm_, &tk_q_,    &tk_k_,
		                         &tk_v_, &tk_attn_, &tk_gate_, &tk_up_};
		for (auto *b : bufs)
			release_buf(*b);
		cap_tk_tokens_ = 0u;
	}

	void release_dec_scratch()
	{
		id<MTLBuffer> *bufs[] = {
			&dec_codes_,    &dec_first_tc_,    &dec_rest_tc_,    &dec_proj_tc_,
			&dec_pt_in_,    &dec_pt_state_,    &dec_pt_norm_,    &dec_pt_q_,
			&dec_pt_k_tmp_, &dec_pt_v_tmp_,    &dec_pt_k_cache_, &dec_pt_v_cache_,
			&dec_pt_attn_,  &dec_pt_attn_tmp_, &dec_pt_gate_,    &dec_pt_up_,
			&dec_a_,        &dec_b_,           &dec_c_,          &dec_pw1_,
			&dec_pcm_,
		};
		for (auto *b : bufs)
			release_buf(*b);
		cap_dec_frames_ = 0u;
	}

	void release_spk_scratch()
	{
		id<MTLBuffer> *bufs[] = {
			&spk_mel_,     &spk_x_,      &spk_y_,          &spk_r2_,     &spk_slice_,
			&spk_se_mean_, &spk_se_mid_, &spk_se_gate_,    &spk_mfa_in_, &spk_m_,
			&spk_asp_cat_, &spk_asp_h_,  &spk_asp_logits_, &spk_pooled_, &spk_out_,
		};
		for (auto *b : bufs)
			release_buf(*b);
		cap_spk_frames_ = 0u;
	}

	void release_enc_scratch()
	{
		id<MTLBuffer> *bufs[] = {
			&enc_a_,      &enc_b_,         &enc_c_,     &enc_tf_state_, &enc_tf_norm_,
			&enc_tf_q_,   &enc_tf_k_,      &enc_tf_v_,  &enc_tf_attn_,  &enc_tf_tmp_,
			&enc_tf_mlp_, &enc_latent_tc_, &enc_sem_z_, &enc_ac_z_,     &enc_codes_,
		};
		for (auto *b : bufs)
			release_buf(*b);
		cap_enc_samples_ = 0u;
	}

	void unload()
	{
		@autoreleasepool {
			release_talker_scratch();
			release_dec_scratch();
			release_spk_scratch();
			release_enc_scratch();

			for (auto &b : talker_k_)
				release_buf(b);
			for (auto &b : talker_v_)
				release_buf(b);
			talker_k_.clear();
			talker_v_.clear();
			talker_kv_cap_ = 0u;
			talker_kv_len_ = 0u;

			release_buf(tk_last_norm_);
			release_buf(tk_logits_);
			release_buf(tk_inv_freq_);
			for (auto &l : talker_layers_)
				release_qwen3_layer(l);
			talker_layers_.clear();
			release_buf(talker_norm_);
			release_linear(talker_codec_head_);

			for (auto &b : cp_k_)
				release_buf(b);
			for (auto &b : cp_v_)
				release_buf(b);
			cp_k_.clear();
			cp_v_.clear();

			id<MTLBuffer> *cp_bufs[] = {
				&cp_in_,     &cp_h_,      &cp_norm_,     &cp_q_,  &cp_k_tmp_,
				&cp_v_tmp_,  &cp_attn_,   &cp_gate_,     &cp_up_, &cp_last_norm_,
				&cp_logits_, &cp_norm_w_, &cp_inv_freq_,
			};
			for (auto *b : cp_bufs)
				release_buf(*b);

			release_linear(small_to_mtp_proj_);
			has_small_to_mtp_ = false;
			for (auto &l : cp_layers_)
				release_qwen3_layer(l);
			cp_layers_.clear();
			for (auto &h : cp_lm_heads_)
				release_linear(h);
			cp_lm_heads_.clear();

			release_buf(dec_.rvq_first_cb);
			release_linear(dec_.rvq_first_out_proj);
			release_buf(dec_.rvq_rest_cb);
			release_linear(dec_.rvq_rest_out_proj);
			release_conv1d(dec_.pre_conv);
			release_linear(dec_.pre_tf_in_proj);
			for (auto &l : dec_.pre_tf_layers)
				release_qwen3_layer(l);
			dec_.pre_tf_layers.clear();
			release_buf(dec_.pre_tf_norm);
			release_linear(dec_.pre_tf_out_proj);
			release_buf(dec_inv_freq_);

			for (auto &st : dec_.upsample) {
				release_conv_transpose1d(st.conv_t);
				release_conv1d(st.convnext.dwconv);
				release_buf(st.convnext.norm_w);
				release_buf(st.convnext.norm_b);
				release_linear(st.convnext.pwconv1);
				release_linear(st.convnext.pwconv2);
				release_buf(st.convnext.gamma);
			}
			dec_.upsample.clear();

			release_conv1d(dec_.dec_in_conv);
			for (auto &blk : dec_.dec_blocks) {
				release_snake(blk.snake);
				release_conv_transpose1d(blk.conv_t);
				for (size_t u = 0u; u < 3u; ++u) {
					release_snake(blk.res_units[u].act1);
					release_conv1d(blk.res_units[u].conv1);
					release_snake(blk.res_units[u].act2);
					release_conv1d(blk.res_units[u].conv2);
				}
			}
			dec_.dec_blocks.clear();
			release_snake(dec_.dec_out_snake);
			release_conv1d(dec_.dec_out_conv);

			release_conv1d(spk_.block0);
			for (auto &blk : spk_.blocks) {
				release_conv1d(blk.tdnn1);
				for (auto &c : blk.res2)
					release_conv1d(c);
				blk.res2.clear();
				release_conv1d(blk.tdnn2);
				release_conv1d(blk.se_conv1);
				release_conv1d(blk.se_conv2);
			}
			release_conv1d(spk_.mfa);
			release_conv1d(spk_.asp_tdnn);
			release_conv1d(spk_.asp_conv);
			release_conv1d(spk_.fc);
			has_speaker_encoder_ = false;

			release_conv1d(enc_.in_conv);
			for (auto &ru : enc_.res_units) {
				release_conv1d(ru.conv1);
				release_conv1d(ru.conv2);
			}
			enc_.res_units.clear();
			for (auto &dc : enc_.down_convs)
				release_conv1d(dc);
			enc_.down_convs.clear();
			release_conv1d(enc_.out_conv);
			for (auto &lw : enc_.tf_layers) {
				release_buf(lw.input_ln_w);
				release_buf(lw.input_ln_b);
				release_buf(lw.post_attn_ln_w);
				release_buf(lw.post_attn_ln_b);
				release_buf(lw.attn_scale);
				release_buf(lw.mlp_scale);
				release_linear(lw.q_proj);
				release_linear(lw.k_proj);
				release_linear(lw.v_proj);
				release_linear(lw.o_proj);
				release_linear(lw.fc1);
				release_linear(lw.fc2);
			}
			enc_.tf_layers.clear();
			release_buf(enc_.inv_freq);
			release_conv1d(enc_.downsample);
			enc_.has_downsample = false;
			release_linear(enc_.sem_in_proj);
			release_buf(enc_.sem_codebook);
			release_linear(enc_.ac_in_proj);
			for (auto &cb : enc_.ac_codebooks)
				release_buf(cb);
			enc_.ac_codebooks.clear();
			has_speech_encoder_ = false;
		}
		initialized_ = false;
	}

	void shutdown()
	{
		@autoreleasepool {
			id<MTLComputePipelineState> *all[] = {
				&psos_.rmsnorm,
				&psos_.qk_norm_rope,
				&psos_.gemm_f16,
				&psos_.gemv_f16,
				&psos_.gemm_f32,
				&psos_.gemv_f32,
				&psos_.swiglu,
				&psos_.gqa_attn,
				&psos_.layer_scale_add,
				&psos_.rvq_lookup,
				&psos_.transpose,
				&psos_.causal_conv1d,
				&psos_.causal_conv_transpose1d,
				&psos_.snake_beta,
				&psos_.layernorm,
				&psos_.gelu_exact,
				&psos_.gamma_res_add,
				&psos_.res_add,
				&psos_.clamp,
				&psos_.conv1d_reflect,
				&psos_.vec_add,
				&psos_.channel_mean,
				&psos_.se_gate_res,
				&psos_.asp_stats_cat,
				&psos_.asp_pool,
				&psos_.elu,
				&psos_.mimi_causal_conv1d,
				&psos_.rope_neox,
				&psos_.rvq_nearest_l2,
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

	void dispatch_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> w,
	                      id<MTLBuffer> out, uint32_t rows, uint32_t dim, uint32_t x_elem_off,
	                      float eps) const
	{
		TtsRmsNormParams p{rows, dim, x_elem_off, eps};
		[enc setComputePipelineState:psos_.rmsnorm];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_qk_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q,
	                           id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> q_norm,
	                           id<MTLBuffer> k_norm, id<MTLBuffer> inv_freq,
	                           id<MTLBuffer> k_cache, id<MTLBuffer> v_cache, uint32_t n_tokens,
	                           uint32_t start_pos, uint32_t n_heads, uint32_t n_kv_heads,
	                           uint32_t head_dim, bool interleaved, float eps) const
	{
		TtsQkNormRopeParams p{
			n_tokens,
			start_pos,
			n_heads,
			n_kv_heads,
			head_dim,
			interleaved ? 1u : 0u,
			q_norm != nil ? 1u : 0u,
			k_norm != nil ? 1u : 0u,
			eps,
			0u,
			0u,
			0u,
		};
		[enc setComputePipelineState:psos_.qk_norm_rope];
		[enc setBuffer:q offset:0 atIndex:0];
		[enc setBuffer:k offset:0 atIndex:1];
		[enc setBuffer:v offset:0 atIndex:2];
		[enc setBuffer:(q_norm != nil ? q_norm : dummy_) offset:0 atIndex:3];
		[enc setBuffer:(k_norm != nil ? k_norm : dummy_) offset:0 atIndex:4];
		[enc setBuffer:inv_freq offset:0 atIndex:5];
		[enc setBuffer:k_cache offset:0 atIndex:6];
		[enc setBuffer:v_cache offset:0 atIndex:7];
		[enc setBytes:&p length:sizeof(p) atIndex:8];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads + n_kv_heads, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void dispatch_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, const DevLinear &W,
	                     id<MTLBuffer> C, uint32_t M, bool add_residual) const
	{
		TtsGemmParams p{
			M,  W.out_dim, W.in_dim, W.b != nil ? 1u : 0u, add_residual ? 1u : 0u,
			0u, 0u,        0u,
		};
		id<MTLComputePipelineState> pso = nil;
		if (M < kGemmMinM)
			pso = W.is_f32 ? psos_.gemv_f32 : psos_.gemv_f16;
		else
			pso = W.is_f32 ? psos_.gemm_f32 : psos_.gemm_f16;

		[enc setComputePipelineState:pso];
		[enc setBuffer:A offset:0 atIndex:0];
		[enc setBuffer:W.w offset:0 atIndex:1];
		[enc setBuffer:(W.b != nil ? W.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:C offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		if (M < kGemmMinM) {
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 3u) / 4u, M, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		} else {
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 31u) / 32u,
			                                      (M + 31u) / 32u, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	}

	void dispatch_swiglu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> gate, id<MTLBuffer> up,
	                     uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.swiglu];
		[enc setBuffer:gate offset:0 atIndex:0];
		[enc setBuffer:up offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_gqa_attn(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> Q, id<MTLBuffer> K,
	                       id<MTLBuffer> V, id<MTLBuffer> O, uint32_t n_tokens,
	                       uint32_t start_pos, uint32_t kv_len, uint32_t n_heads,
	                       uint32_t n_kv_heads, uint32_t head_dim,
	                       uint32_t sliding_window) const
	{
		const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
		TtsGqaAttnParams p{
			n_tokens,   start_pos, kv_len,         n_heads,
			n_kv_heads, head_dim,  sliding_window, scale,
		};
		[enc setComputePipelineState:psos_.gqa_attn];
		[enc setBuffer:Q offset:0 atIndex:0];
		[enc setBuffer:K offset:0 atIndex:1];
		[enc setBuffer:V offset:0 atIndex:2];
		[enc setBuffer:O offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void dispatch_layer_scale_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                              id<MTLBuffer> scale, id<MTLBuffer> dst, uint32_t rows,
	                              uint32_t dim) const
	{
		TtsLayerScaleParams p{rows, dim, 0u, 0u};
		const uint32_t total = rows * dim;
		[enc setComputePipelineState:psos_.layer_scale_add];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:scale offset:0 atIndex:1];
		[enc setBuffer:dst offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void encode_qwen3_layer(id<MTLComputeCommandEncoder> enc, const DevQwen3Layer &lw,
	                        uint32_t n_tokens, uint32_t start_pos, uint32_t kv_len,
	                        uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads,
	                        uint32_t head_dim, uint32_t inter, float rms_eps, bool interleaved,
	                        uint32_t sliding_window, id<MTLBuffer> inv_freq, id<MTLBuffer> h,
	                        id<MTLBuffer> norm, id<MTLBuffer> q, id<MTLBuffer> k,
	                        id<MTLBuffer> v, id<MTLBuffer> attn_out, id<MTLBuffer> attn_tmp,
	                        id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> k_cache,
	                        id<MTLBuffer> v_cache) const
	{
		dispatch_rmsnorm(enc, h, lw.input_ln, norm, n_tokens, hidden, 0u, rms_eps);
		dispatch_linear(enc, norm, lw.q_proj, q, n_tokens, false);
		dispatch_linear(enc, norm, lw.k_proj, k, n_tokens, false);
		dispatch_linear(enc, norm, lw.v_proj, v, n_tokens, false);

		dispatch_qk_norm_rope(enc, q, k, v, lw.q_norm, lw.k_norm, inv_freq, k_cache,
		                      v_cache, n_tokens, start_pos, n_heads, n_kv_heads, head_dim,
		                      interleaved, rms_eps);

		dispatch_gqa_attn(enc, q, k_cache, v_cache, attn_out, n_tokens, start_pos, kv_len,
		                  n_heads, n_kv_heads, head_dim, sliding_window);

		if (lw.attn_scale != nil && attn_tmp != nil) {
			dispatch_linear(enc, attn_out, lw.o_proj, attn_tmp, n_tokens, false);
			dispatch_layer_scale_add(enc, attn_tmp, lw.attn_scale, h, n_tokens, hidden);
		} else {
			dispatch_linear(enc, attn_out, lw.o_proj, h, n_tokens, true);
		}

		dispatch_rmsnorm(enc, h, lw.post_attn_ln, norm, n_tokens, hidden, 0u, rms_eps);
		dispatch_linear(enc, norm, lw.gate_proj, gate, n_tokens, false);
		dispatch_linear(enc, norm, lw.up_proj, up, n_tokens, false);
		dispatch_swiglu(enc, gate, up, n_tokens * inter);

		if (lw.mlp_scale != nil && attn_tmp != nil) {
			dispatch_linear(enc, gate, lw.down_proj, attn_tmp, n_tokens, false);
			dispatch_layer_scale_add(enc, attn_tmp, lw.mlp_scale, h, n_tokens, hidden);
		} else {
			dispatch_linear(enc, gate, lw.down_proj, h, n_tokens, true);
		}
	}

	void dispatch_rvq_lookup(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> codes,
	                         id<MTLBuffer> first_cb, id<MTLBuffer> rest_cb,
	                         id<MTLBuffer> first_out, id<MTLBuffer> rest_out, uint32_t n_frames,
	                         uint32_t num_code_groups, uint32_t codebook_size,
	                         uint32_t vq_dim) const
	{
		TtsRvqLookupParams p{n_frames, num_code_groups, codebook_size, vq_dim};
		const uint32_t total = n_frames * vq_dim;
		[enc setComputePipelineState:psos_.rvq_lookup];
		[enc setBuffer:codes offset:0 atIndex:0];
		[enc setBuffer:first_cb offset:0 atIndex:1];
		[enc setBuffer:(rest_cb != nil ? rest_cb : dummy_) offset:0 atIndex:2];
		[enc setBuffer:first_out offset:0 atIndex:3];
		[enc setBuffer:rest_out offset:0 atIndex:4];
		[enc setBytes:&p length:sizeof(p) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_transpose(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                        id<MTLBuffer> out, uint32_t rows, uint32_t cols) const
	{
		TtsTransposeParams p{rows, cols, 0u, 0u};
		[enc setComputePipelineState:psos_.transpose];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((cols + 15u) / 16u, (rows + 15u) / 16u, 1u)
			threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
	}

	void dispatch_causal_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                            const DevConv1d &c, id<MTLBuffer> out, uint32_t in_len,
	                            uint32_t out_len) const
	{
		TtsConv1dParams p{
			in_len,   out_len,    c.out_channels, c.in_channels,        c.kernel_size,
			c.stride, c.dilation, c.groups,       c.b != nil ? 1u : 0u, 0u,
			0u,       0u,
		};
		[enc setComputePipelineState:psos_.causal_conv1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_causal_conv_transpose1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                                      const DevConvTranspose1d &c, id<MTLBuffer> out,
	                                      uint32_t in_len, uint32_t out_len) const
	{
		TtsConvTranspose1dParams p{
			in_len,        out_len,  c.in_channels,        c.out_channels,
			c.kernel_size, c.stride, c.b != nil ? 1u : 0u, 0u,
		};
		[enc setComputePipelineState:psos_.causal_conv_transpose1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_snake_beta(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                         const DevSnakeBeta &sb, id<MTLBuffer> out, uint32_t channels,
	                         uint32_t len) const
	{
		TtsSnakeParams p{channels, len, 0u, 0u};
		[enc setComputePipelineState:psos_.snake_beta];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:sb.alpha offset:0 atIndex:1];
		[enc setBuffer:sb.beta offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> w,
	                        id<MTLBuffer> b, id<MTLBuffer> out_tc, uint32_t channels,
	                        uint32_t len, float eps, bool in_is_tc = false) const
	{
		TtsLayerNormParams p{channels, len, eps, in_is_tc ? 1u : 0u};
		[enc setComputePipelineState:psos_.layernorm];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:b offset:0 atIndex:2];
		[enc setBuffer:out_tc offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(len, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_gelu_exact(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
	                         uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.gelu_exact];
		[enc setBuffer:data offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_gamma_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_tc,
	                            id<MTLBuffer> gamma, id<MTLBuffer> res_ct, uint32_t channels,
	                            uint32_t len) const
	{
		TtsGammaResParams p{channels, len, 0u, 0u};
		[enc setComputePipelineState:psos_.gamma_res_add];
		[enc setBuffer:x_tc offset:0 atIndex:0];
		[enc setBuffer:gamma offset:0 atIndex:1];
		[enc setBuffer:res_ct offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                      id<MTLBuffer> dst, uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.res_add];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_clamp(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
	                    uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.clamp];
		[enc setBuffer:data offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_conv1d_reflect(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                             const DevConv1d &c, id<MTLBuffer> out, uint32_t len,
	                             uint32_t act_mode, uint32_t in_elem_offset,
	                             uint32_t out_elem_offset) const
	{
		TtsConv1dReflectParams p{
			len,
			c.out_channels,
			c.in_channels,
			c.kernel_size,
			c.dilation,
			c.b != nil ? 1u : 0u,
			act_mode,
			in_elem_offset,
			out_elem_offset,
			0u,
			0u,
			0u,
		};
		[enc setComputePipelineState:psos_.conv1d_reflect];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_vec_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a, id<MTLBuffer> b,
	                      id<MTLBuffer> dst, uint32_t count, uint32_t a_off, uint32_t b_off,
	                      uint32_t dst_off, bool has_b) const
	{
		TtsVecAddParams p{count, a_off, b_off, dst_off, has_b ? 1u : 0u, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.vec_add];
		[enc setBuffer:a offset:0 atIndex:0];
		[enc setBuffer:(has_b ? b : dummy_) offset:0 atIndex:1];
		[enc setBuffer:dst offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_channel_mean(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                           id<MTLBuffer> out_mean, uint32_t channels, uint32_t len) const
	{
		TtsChannelLenParams p{channels, len, 0u, 0u};
		[enc setComputePipelineState:psos_.channel_mean];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out_mean offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(channels, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_se_gate_res(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> y,
	                          id<MTLBuffer> gate, id<MTLBuffer> x_res, uint32_t channels,
	                          uint32_t len, bool has_res) const
	{
		TtsChannelLenParams p{channels, len, has_res ? 1u : 0u, 0u};
		[enc setComputePipelineState:psos_.se_gate_res];
		[enc setBuffer:y offset:0 atIndex:0];
		[enc setBuffer:gate offset:0 atIndex:1];
		[enc setBuffer:(has_res ? x_res : dummy_) offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_asp_stats_cat(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> m,
	                            id<MTLBuffer> asp_cat, uint32_t channels, uint32_t len) const
	{
		TtsChannelLenParams p{channels, len, 0u, 0u};
		[enc setComputePipelineState:psos_.asp_stats_cat];
		[enc setBuffer:m offset:0 atIndex:0];
		[enc setBuffer:asp_cat offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(channels, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_asp_pool(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> m,
	                       id<MTLBuffer> asp_logits, id<MTLBuffer> pooled, uint32_t channels,
	                       uint32_t len) const
	{
		TtsChannelLenParams p{channels, len, 0u, 0u};
		[enc setComputePipelineState:psos_.asp_pool];
		[enc setBuffer:m offset:0 atIndex:0];
		[enc setBuffer:asp_logits offset:0 atIndex:1];
		[enc setBuffer:pooled offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(channels, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_elu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> out,
	                  uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.elu];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_mimi_causal_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                                 const DevConv1d &c, id<MTLBuffer> out, uint32_t in_len,
	                                 uint32_t out_len, bool replicate_pad = false) const
	{
		TtsConv1dParams p{
			in_len,
			out_len,
			c.out_channels,
			c.in_channels,
			c.kernel_size,
			c.stride,
			c.dilation,
			c.groups,
			c.b != nil ? 1u : 0u,
			replicate_pad ? 1u : 0u,
			0u,
			0u,
		};
		[enc setComputePipelineState:psos_.mimi_causal_conv1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_rope_neox(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q, id<MTLBuffer> k,
	                        id<MTLBuffer> inv_freq, uint32_t n_tokens, uint32_t n_heads,
	                        uint32_t n_kv_heads, uint32_t head_dim) const
	{
		TtsRopeNeoxParams p{n_tokens, n_heads, n_kv_heads, head_dim};
		[enc setComputePipelineState:psos_.rope_neox];
		[enc setBuffer:q offset:0 atIndex:0];
		[enc setBuffer:k offset:0 atIndex:1];
		[enc setBuffer:inv_freq offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads + n_kv_heads, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void dispatch_rvq_nearest_l2(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vecs,
	                             id<MTLBuffer> codebook, id<MTLBuffer> out_codes,
	                             uint32_t n_frames, uint32_t num_code_groups,
	                             uint32_t codebook_size, uint32_t cb_dim, uint32_t group_idx,
	                             bool subtract_residual) const
	{
		TtsRvqEncodeParams p{
			n_frames,
			num_code_groups,
			codebook_size,
			cb_dim,
			group_idx,
			subtract_residual ? 1u : 0u,
			0u,
			0u,
		};
		[enc setComputePipelineState:psos_.rvq_nearest_l2];
		[enc setBuffer:vecs offset:0 atIndex:0];
		[enc setBuffer:codebook offset:0 atIndex:1];
		[enc setBuffer:out_codes offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(n_frames, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	macrdna_metal_ctx_t *mctx_ = nullptr;
	id<MTLDevice> device_ = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary> library_ = nil;
	id<MTLBuffer> dummy_ = nil;
	TtsPsos psos_;

	Qwen3TtsConfig cfg_;
	bool initialized_ = false;

	/* Talker weights & KV & scratch */
	std::vector<DevQwen3Layer> talker_layers_;
	id<MTLBuffer> talker_norm_ = nil;
	DevLinear talker_codec_head_;
	id<MTLBuffer> tk_inv_freq_ = nil;
	std::vector<id<MTLBuffer>> talker_k_;
	std::vector<id<MTLBuffer>> talker_v_;
	uint32_t talker_kv_cap_ = 0u;
	uint32_t talker_kv_len_ = 0u;
	uint32_t cap_tk_tokens_ = 0u;
	id<MTLBuffer> tk_h_ = nil;
	id<MTLBuffer> tk_norm_ = nil;
	id<MTLBuffer> tk_q_ = nil;
	id<MTLBuffer> tk_k_ = nil;
	id<MTLBuffer> tk_v_ = nil;
	id<MTLBuffer> tk_attn_ = nil;
	id<MTLBuffer> tk_gate_ = nil;
	id<MTLBuffer> tk_up_ = nil;
	id<MTLBuffer> tk_last_norm_ = nil;
	id<MTLBuffer> tk_logits_ = nil;

	/* CodePredictor weights & KV & scratch */
	bool has_small_to_mtp_ = false;
	DevLinear small_to_mtp_proj_;
	std::vector<DevQwen3Layer> cp_layers_;
	id<MTLBuffer> cp_norm_w_ = nil;
	std::vector<DevLinear> cp_lm_heads_;
	id<MTLBuffer> cp_inv_freq_ = nil;
	std::vector<id<MTLBuffer>> cp_k_;
	std::vector<id<MTLBuffer>> cp_v_;
	id<MTLBuffer> cp_in_ = nil;
	id<MTLBuffer> cp_h_ = nil;
	id<MTLBuffer> cp_norm_ = nil;
	id<MTLBuffer> cp_q_ = nil;
	id<MTLBuffer> cp_k_tmp_ = nil;
	id<MTLBuffer> cp_v_tmp_ = nil;
	id<MTLBuffer> cp_attn_ = nil;
	id<MTLBuffer> cp_gate_ = nil;
	id<MTLBuffer> cp_up_ = nil;
	id<MTLBuffer> cp_last_norm_ = nil;
	id<MTLBuffer> cp_logits_ = nil;

	/* 12 Hz Speech Tokenizer Decoder weights & scratch */
	DevSpeechDecoder dec_;
	id<MTLBuffer> dec_inv_freq_ = nil;
	uint32_t cap_dec_frames_ = 0u;
	id<MTLBuffer> dec_codes_ = nil;
	id<MTLBuffer> dec_first_tc_ = nil;
	id<MTLBuffer> dec_rest_tc_ = nil;
	id<MTLBuffer> dec_proj_tc_ = nil;
	id<MTLBuffer> dec_pt_in_ = nil;
	id<MTLBuffer> dec_pt_state_ = nil;
	id<MTLBuffer> dec_pt_norm_ = nil;
	id<MTLBuffer> dec_pt_q_ = nil;
	id<MTLBuffer> dec_pt_k_tmp_ = nil;
	id<MTLBuffer> dec_pt_v_tmp_ = nil;
	id<MTLBuffer> dec_pt_k_cache_ = nil;
	id<MTLBuffer> dec_pt_v_cache_ = nil;
	id<MTLBuffer> dec_pt_attn_ = nil;
	id<MTLBuffer> dec_pt_attn_tmp_ = nil;
	id<MTLBuffer> dec_pt_gate_ = nil;
	id<MTLBuffer> dec_pt_up_ = nil;
	id<MTLBuffer> dec_a_ = nil;
	id<MTLBuffer> dec_b_ = nil;
	id<MTLBuffer> dec_c_ = nil;
	id<MTLBuffer> dec_pw1_ = nil;
	id<MTLBuffer> dec_pcm_ = nil;

	/* Optional Base speaker_encoder weights & scratch */
	bool has_speaker_encoder_ = false;
	DevSpeakerEncoder spk_;
	uint32_t cap_spk_frames_ = 0u;
	id<MTLBuffer> spk_mel_ = nil;
	id<MTLBuffer> spk_x_ = nil;
	id<MTLBuffer> spk_y_ = nil;
	id<MTLBuffer> spk_r2_ = nil;
	id<MTLBuffer> spk_slice_ = nil;
	id<MTLBuffer> spk_se_mean_ = nil;
	id<MTLBuffer> spk_se_mid_ = nil;
	id<MTLBuffer> spk_se_gate_ = nil;
	id<MTLBuffer> spk_mfa_in_ = nil;
	id<MTLBuffer> spk_m_ = nil;
	id<MTLBuffer> spk_asp_cat_ = nil;
	id<MTLBuffer> spk_asp_h_ = nil;
	id<MTLBuffer> spk_asp_logits_ = nil;
	id<MTLBuffer> spk_pooled_ = nil;
	id<MTLBuffer> spk_out_ = nil;

	/* Optional Base speech_tokenizer encoder weights & scratch */
	bool has_speech_encoder_ = false;
	DevSpeechEncoder enc_;
	uint32_t cap_enc_samples_ = 0u;
	id<MTLBuffer> enc_a_ = nil;
	id<MTLBuffer> enc_b_ = nil;
	id<MTLBuffer> enc_c_ = nil;
	id<MTLBuffer> enc_tf_state_ = nil;
	id<MTLBuffer> enc_tf_norm_ = nil;
	id<MTLBuffer> enc_tf_q_ = nil;
	id<MTLBuffer> enc_tf_k_ = nil;
	id<MTLBuffer> enc_tf_v_ = nil;
	id<MTLBuffer> enc_tf_attn_ = nil;
	id<MTLBuffer> enc_tf_tmp_ = nil;
	id<MTLBuffer> enc_tf_mlp_ = nil;
	id<MTLBuffer> enc_latent_tc_ = nil;
	id<MTLBuffer> enc_sem_z_ = nil;
	id<MTLBuffer> enc_ac_z_ = nil;
	id<MTLBuffer> enc_codes_ = nil;
};

} /* namespace */

std::unique_ptr<TtsBackend> create_metal_tts_backend()
{
	auto backend = std::make_unique<MetalTtsBackend>();
	if (backend->init_device() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
