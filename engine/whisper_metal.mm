/*
 * Cinder: engine/whisper_metal.mm
 *
 * MetalWhisperBackend: Apple Silicon Metal 4 / MSL Whisper encoder-decoder
 * backend. Linear and Conv1d weights and token embeddings are stored in FP16;
 * LayerNorm parameters, biases, positional embeddings, activations, and KV
 * caches stay in FP32 with FP32 accumulation (max_abs < 5e-3 vs CpuWhisperBackend).
 *
 * Compiled with -ObjC++ -fno-objc-arc: every alloc / new* / retain has a
 * matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <macrdna/metal.h>

#include "artifact_paths.h"
#include "metal_ops_embedded.inc"
#include "whisper_backend.h"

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
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kLayersPerCommandBuffer = 8u;
constexpr uint32_t kMaxWhisperHeadDim = 256u;
constexpr uint32_t kGemmMinM = 8u;

struct WhisperConv1dParams {
	uint32_t in_ch;
	uint32_t in_len;
	uint32_t out_ch;
	uint32_t out_len;
	uint32_t stride;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct WhisperTransposeAddPosParams {
	uint32_t enc_frames;
	uint32_t d_model;
	uint32_t pad0;
	uint32_t pad1;
};

struct WhisperEmbedParams {
	uint32_t n_tokens;
	uint32_t d_model;
	uint32_t start_pos;
	uint32_t pad0;
};

struct WhisperLayerNormParams {
	uint32_t rows;
	uint32_t dim;
	uint32_t x_elem_offset;
	float eps;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
	uint32_t pad3;
};

struct WhisperGemmParams {
	uint32_t M;
	uint32_t N;
	uint32_t K;
	uint32_t has_bias;
	uint32_t add_residual;
	uint32_t apply_gelu;
	uint32_t a_elem_offset;
	uint32_t pad0;
};

struct WhisperMhaParams {
	uint32_t q_len;
	uint32_t kv_len;
	uint32_t n_heads;
	uint32_t head_dim;
	uint32_t causal;
	uint32_t causal_q_offset;
	float scale;
	uint32_t pad0;
};

static_assert(sizeof(WhisperConv1dParams) % 16u == 0u);
static_assert(sizeof(WhisperTransposeAddPosParams) % 16u == 0u);
static_assert(sizeof(WhisperEmbedParams) % 16u == 0u);
static_assert(sizeof(WhisperLayerNormParams) % 16u == 0u);
static_assert(sizeof(WhisperGemmParams) % 16u == 0u);
static_assert(sizeof(WhisperMhaParams) % 16u == 0u);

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
	id<MTLBuffer> w = nil; /* [out_dim, in_dim] FP16 */
	id<MTLBuffer> b = nil; /* [out_dim] FP32 (optional) */
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
};

struct DevLayerNorm {
	id<MTLBuffer> w = nil; /* [d_model] FP32 */
	id<MTLBuffer> b = nil; /* [d_model] FP32 */
};

struct DevEncLayer {
	DevLayerNorm self_attn_ln;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear out_proj;
	DevLayerNorm final_ln;
	DevLinear fc1;
	DevLinear fc2;
};

struct DevDecLayer {
	DevLayerNorm self_attn_ln;
	DevLinear self_q;
	DevLinear self_k;
	DevLinear self_v;
	DevLinear self_out;
	DevLayerNorm cross_attn_ln;
	DevLinear cross_q;
	DevLinear cross_k;
	DevLinear cross_v;
	DevLinear cross_out;
	DevLayerNorm final_ln;
	DevLinear fc1;
	DevLinear fc2;
};

struct WhisperPsos {
	id<MTLComputePipelineState> conv1d = nil;
	id<MTLComputePipelineState> transpose_add_pos = nil;
	id<MTLComputePipelineState> embed_tokens = nil;
	id<MTLComputePipelineState> layernorm = nil;
	id<MTLComputePipelineState> gemm = nil;
	id<MTLComputePipelineState> gemv = nil;
	id<MTLComputePipelineState> mha = nil;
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
				             "MetalWhisperBackend: command buffer failed "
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

class MetalWhisperBackend final : public WhisperBackend
{
public:
	MetalWhisperBackend() = default;

	~MetalWhisperBackend() override
	{
		unload();
		shutdown();
	}

	MetalWhisperBackend(const MetalWhisperBackend &) = delete;
	MetalWhisperBackend &operator=(const MetalWhisperBackend &) = delete;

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

	int init(const ModelStore &store, const WhisperConfig &cfg, std::string *err) override
	{
		unload();
		if (!cfg.valid()) {
			set_err(err, "invalid WhisperConfig");
			return -EINVAL;
		}
		if (cfg.encoder_head_dim() == 0u || cfg.encoder_head_dim() > kMaxWhisperHeadDim ||
		    cfg.decoder_head_dim() == 0u || cfg.decoder_head_dim() > kMaxWhisperHeadDim) {
			set_err(err, "unsupported Whisper head_dim for Metal backend (max 256)");
			return -EINVAL;
		}
		const int drc = init_device();
		if (drc != 0) {
			set_err(err, "failed to initialize Metal device for Whisper");
			return drc;
		}

		WhisperHostWeights w{};
		int rc = whisper_load_host_weights(store, cfg, w, err);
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
			set_err(err, "failed to allocate Metal Whisper buffers");
			return rc;
		}
		enc_frames_ = 0u;
		initialized_ = true;
		return 0;
	}

	int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	               std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "MetalWhisperBackend not initialized");
			return -EINVAL;
		}
		if (!mel || n_mels != cfg_.num_mel_bins || n_frames == 0u) {
			set_err(err, "invalid mel tensor dimensions");
			return -EINVAL;
		}
		const uint32_t d = cfg_.d_model;
		const uint32_t c1_len = n_frames;
		const uint32_t c2_len = (c1_len + 2u - 3u) / 2u + 1u;
		if (c2_len == 0u || c2_len > cfg_.max_source_positions) {
			set_err(err, "encoded mel length exceeds max_source_positions");
			return -EINVAL;
		}

		enc_frames_ = 0u;
		@autoreleasepool {
			int rc = ensure_enc_scratch(c1_len, c2_len);
			if (rc != 0) {
				set_err(err, "failed to allocate Metal encoder scratch buffers");
				return rc;
			}
			std::memcpy([mel_buf_ contents], mel,
			            static_cast<size_t>(n_mels) * n_frames * sizeof(float));

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil)
				return -EIO;

			dispatch_conv1d(enc, mel_buf_, conv1_w_, conv1_b_, c1_buf_, n_mels, c1_len,
			                d, c1_len, 1u);
			dispatch_conv1d(enc, c1_buf_, conv2_w_, conv2_b_, c2_buf_, d, c1_len, d,
			                c2_len, 2u);
			dispatch_transpose_add_pos(enc, c2_buf_, enc_pos_emb_, enc_h_, c2_len, d);

			const uint32_t n_heads = cfg_.encoder_attention_heads;
			const uint32_t hdim = cfg_.encoder_head_dim();
			for (uint32_t l = 0u; l < cfg_.encoder_layers; ++l) {
				if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil)
						return -EIO;
				}
				const DevEncLayer &lw = enc_layers_[l];
				dispatch_layernorm(enc, enc_h_, lw.self_attn_ln, enc_norm_, c2_len,
				                   d, 0u);
				dispatch_linear(enc, enc_norm_, lw.q_proj, enc_q_, c2_len, false,
				                false);
				dispatch_linear(enc, enc_norm_, lw.k_proj, enc_k_, c2_len, false,
				                false);
				dispatch_linear(enc, enc_norm_, lw.v_proj, enc_v_, c2_len, false,
				                false);
				dispatch_mha(enc, enc_q_, enc_k_, enc_v_, enc_attn_, c2_len, c2_len,
				             n_heads, hdim, false, 0u);
				dispatch_linear(enc, enc_attn_, lw.out_proj, enc_h_, c2_len, true,
				                false);

				dispatch_layernorm(enc, enc_h_, lw.final_ln, enc_norm_, c2_len, d,
				                   0u);
				dispatch_linear(enc, enc_norm_, lw.fc1, enc_ffn_, c2_len, false,
				                true);
				dispatch_linear(enc, enc_ffn_, lw.fc2, enc_h_, c2_len, true, false);
			}

			dispatch_layernorm(enc, enc_h_, enc_ln_, enc_hidden_, c2_len, d, 0u);

			for (uint32_t l = 0u; l < cfg_.decoder_layers; ++l) {
				if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil)
						return -EIO;
				}
				dispatch_linear(enc, enc_hidden_, dec_layers_[l].cross_k,
				                cross_k_[l], c2_len, false, false);
				dispatch_linear(enc, enc_hidden_, dec_layers_[l].cross_v,
				                cross_v_[l], c2_len, false, false);
			}

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Whisper encode_mel command buffer failed");
				return rc;
			}
			enc_frames_ = c2_len;
			reset_decoder_kv();
			return 0;
		}
	}

	void reset_decoder_kv() override
	{
		if (!initialized_)
			return;
		const size_t kv_bytes = static_cast<size_t>(cfg_.max_target_positions) *
		                        cfg_.d_model * sizeof(float);
		for (id<MTLBuffer> buf : self_k_) {
			if (buf != nil)
				std::memset([buf contents], 0, kv_bytes);
		}
		for (id<MTLBuffer> buf : self_v_) {
			if (buf != nil)
				std::memset([buf contents], 0, kv_bytes);
		}
	}

	int decode_tokens(const int32_t *token_ids, uint32_t n_tokens, uint32_t start_pos,
	                  std::vector<float> &out_logits, std::string *err) override
	{
		if (!initialized_ || enc_frames_ == 0u) {
			set_err(err,
			        "MetalWhisperBackend: encode_mel must run before decode_tokens");
			return -EINVAL;
		}
		if (!token_ids || n_tokens == 0u ||
		    static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_target_positions) {
			set_err(err, "MetalWhisperBackend: decoder token range exceeds "
			             "max_target_positions");
			return -EINVAL;
		}
		for (uint32_t i = 0u; i < n_tokens; ++i) {
			const int32_t tid = token_ids[i];
			if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.vocab_size) {
				set_err(err, "decoder token id out of range");
				return -EINVAL;
			}
		}

		@autoreleasepool {
			std::memcpy([dec_token_ids_ contents], token_ids,
			            static_cast<size_t>(n_tokens) * sizeof(int32_t));

			const uint32_t d = cfg_.d_model;
			const uint32_t n_heads = cfg_.decoder_attention_heads;
			const uint32_t hdim = cfg_.decoder_head_dim();
			const uint32_t kv_len = start_pos + n_tokens;
			const NSUInteger kv_byte_off =
				static_cast<NSUInteger>(start_pos) * d * sizeof(float);

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil)
				return -EIO;

			dispatch_embed_tokens(enc, dec_token_ids_, dec_tok_emb_, dec_pos_emb_,
			                      dec_h_, n_tokens, d, start_pos);

			for (uint32_t l = 0u; l < cfg_.decoder_layers; ++l) {
				if (l > 0u && (l % kLayersPerCommandBuffer) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil)
						return -EIO;
				}
				const DevDecLayer &lw = dec_layers_[l];

				/* 1. Causal self-attention */
				dispatch_layernorm(enc, dec_h_, lw.self_attn_ln, dec_norm_,
				                   n_tokens, d, 0u);
				dispatch_linear(enc, dec_norm_, lw.self_q, dec_q_, n_tokens, false,
				                false);
				dispatch_linear_out_off(enc, dec_norm_, lw.self_k, self_k_[l],
				                        kv_byte_off, n_tokens);
				dispatch_linear_out_off(enc, dec_norm_, lw.self_v, self_v_[l],
				                        kv_byte_off, n_tokens);
				dispatch_mha(enc, dec_q_, self_k_[l], self_v_[l], dec_attn_,
				             n_tokens, kv_len, n_heads, hdim, true, start_pos);
				dispatch_linear(enc, dec_attn_, lw.self_out, dec_h_, n_tokens, true,
				                false);

				/* 2. Cross-attention over cached encoder K/V */
				dispatch_layernorm(enc, dec_h_, lw.cross_attn_ln, dec_norm_,
				                   n_tokens, d, 0u);
				dispatch_linear(enc, dec_norm_, lw.cross_q, dec_q_, n_tokens, false,
				                false);
				dispatch_mha(enc, dec_q_, cross_k_[l], cross_v_[l], dec_attn_,
				             n_tokens, enc_frames_, n_heads, hdim, false, 0u);
				dispatch_linear(enc, dec_attn_, lw.cross_out, dec_h_, n_tokens,
				                true, false);

				/* 3. FFN (GELU) */
				dispatch_layernorm(enc, dec_h_, lw.final_ln, dec_norm_, n_tokens, d,
				                   0u);
				dispatch_linear(enc, dec_norm_, lw.fc1, dec_ffn_, n_tokens, false,
				                true);
				dispatch_linear(enc, dec_ffn_, lw.fc2, dec_h_, n_tokens, true,
				                false);
			}

			/* Final LayerNorm + LM head on last token only */
			dispatch_layernorm(enc, dec_h_, dec_ln_, dec_last_norm_, 1u, d,
			                   (n_tokens - 1u) * d);
			dispatch_linear(enc, dec_last_norm_, lm_head_, dec_logits_, 1u, false,
			                false);

			const int rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Whisper decode_tokens command buffer failed");
				return rc;
			}

			out_logits.resize(cfg_.vocab_size);
			std::memcpy(out_logits.data(), [dec_logits_ contents],
			            static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
			return 0;
		}
	}

	int debug_copy_encoder_hidden(std::vector<float> &out, std::string *err) const override
	{
		if (!initialized_ || enc_frames_ == 0u) {
			set_err(err, "no encoded mel window");
			return -EINVAL;
		}
		const size_t n = static_cast<size_t>(enc_frames_) * cfg_.d_model;
		out.resize(n);
		std::memcpy(out.data(), [enc_hidden_ contents], n * sizeof(float));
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
			std::fprintf(stderr,
			             "MetalWhisperBackend: compiling embedded kernels failed: %s\n",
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
			std::fprintf(stderr, "MetalWhisperBackend: kernel '%s' not found\n", name);
			return nil;
		}
		NSError *nserr = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&nserr];
		[fn release];
		if (pso == nil) {
			std::fprintf(stderr, "MetalWhisperBackend: PSO '%s' failed: %s\n", name,
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
		}
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char *name;
			id<MTLComputePipelineState> WhisperPsos::*slot;
		};
		const Spec specs[] = {
			{"whisper_conv1d_k3_gelu_f16", &WhisperPsos::conv1d},
			{"whisper_transpose_add_pos_f32", &WhisperPsos::transpose_add_pos},
			{"whisper_embed_tokens_f16", &WhisperPsos::embed_tokens},
			{"whisper_layernorm_f32", &WhisperPsos::layernorm},
			{"whisper_gemm_f16", &WhisperPsos::gemm},
			{"whisper_gemv_f16", &WhisperPsos::gemv},
			{"whisper_mha_f32", &WhisperPsos::mha},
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

	int upload_linear(const WhisperLinearF32 &src, DevLinear &dst)
	{
		dst.out_dim = src.out_dim;
		dst.in_dim = src.in_dim;
		int rc = upload_f16(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_ln(const WhisperLayerNormF32 &src, DevLayerNorm &dst)
	{
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_weights(const WhisperHostWeights &w)
	{
		int rc = upload_f16(w.conv1_w, conv1_w_);
		if (rc == 0)
			rc = upload_f32(w.conv1_b, conv1_b_);
		if (rc == 0)
			rc = upload_f16(w.conv2_w, conv2_w_);
		if (rc == 0)
			rc = upload_f32(w.conv2_b, conv2_b_);
		if (rc == 0)
			rc = upload_f32(w.enc_pos_emb, enc_pos_emb_);

		enc_layers_.resize(w.enc_layers.size());
		for (size_t l = 0u; rc == 0 && l < w.enc_layers.size(); ++l) {
			const auto &s = w.enc_layers[l];
			auto &d = enc_layers_[l];
			rc = upload_ln(s.self_attn_ln, d.self_attn_ln);
			if (rc == 0)
				rc = upload_linear(s.q_proj, d.q_proj);
			if (rc == 0)
				rc = upload_linear(s.k_proj, d.k_proj);
			if (rc == 0)
				rc = upload_linear(s.v_proj, d.v_proj);
			if (rc == 0)
				rc = upload_linear(s.out_proj, d.out_proj);
			if (rc == 0)
				rc = upload_ln(s.final_ln, d.final_ln);
			if (rc == 0)
				rc = upload_linear(s.fc1, d.fc1);
			if (rc == 0)
				rc = upload_linear(s.fc2, d.fc2);
		}
		if (rc == 0)
			rc = upload_ln(w.enc_ln, enc_ln_);

		if (rc == 0)
			rc = upload_f16(w.dec_tok_emb, dec_tok_emb_);
		if (rc == 0)
			rc = upload_f32(w.dec_pos_emb, dec_pos_emb_);

		dec_layers_.resize(w.dec_layers.size());
		for (size_t l = 0u; rc == 0 && l < w.dec_layers.size(); ++l) {
			const auto &s = w.dec_layers[l];
			auto &d = dec_layers_[l];
			rc = upload_ln(s.self_attn_ln, d.self_attn_ln);
			if (rc == 0)
				rc = upload_linear(s.self_q, d.self_q);
			if (rc == 0)
				rc = upload_linear(s.self_k, d.self_k);
			if (rc == 0)
				rc = upload_linear(s.self_v, d.self_v);
			if (rc == 0)
				rc = upload_linear(s.self_out, d.self_out);
			if (rc == 0)
				rc = upload_ln(s.cross_attn_ln, d.cross_attn_ln);
			if (rc == 0)
				rc = upload_linear(s.cross_q, d.cross_q);
			if (rc == 0)
				rc = upload_linear(s.cross_k, d.cross_k);
			if (rc == 0)
				rc = upload_linear(s.cross_v, d.cross_v);
			if (rc == 0)
				rc = upload_linear(s.cross_out, d.cross_out);
			if (rc == 0)
				rc = upload_ln(s.final_ln, d.final_ln);
			if (rc == 0)
				rc = upload_linear(s.fc1, d.fc1);
			if (rc == 0)
				rc = upload_linear(s.fc2, d.fc2);
		}
		if (rc == 0)
			rc = upload_ln(w.dec_ln, dec_ln_);

		if (rc == 0) {
			if (!w.proj_out.empty()) {
				rc = upload_f16(w.proj_out, proj_out_w_);
				lm_head_ =
					DevLinear{proj_out_w_, nil, cfg_.vocab_size, cfg_.d_model};
			} else {
				lm_head_ =
					DevLinear{dec_tok_emb_, nil, cfg_.vocab_size, cfg_.d_model};
			}
		}
		return rc;
	}

	int alloc_persistent_buffers()
	{
		const size_t d = cfg_.d_model;
		const size_t self_bytes =
			static_cast<size_t>(cfg_.max_target_positions) * d * sizeof(float);
		const size_t cross_bytes =
			static_cast<size_t>(cfg_.max_source_positions) * d * sizeof(float);

		self_k_.assign(cfg_.decoder_layers, nil);
		self_v_.assign(cfg_.decoder_layers, nil);
		cross_k_.assign(cfg_.decoder_layers, nil);
		cross_v_.assign(cfg_.decoder_layers, nil);
		for (uint32_t l = 0u; l < cfg_.decoder_layers; ++l) {
			self_k_[l] = new_shared(self_bytes);
			self_v_[l] = new_shared(self_bytes);
			cross_k_[l] = new_shared(cross_bytes);
			cross_v_[l] = new_shared(cross_bytes);
			if (self_k_[l] == nil || self_v_[l] == nil || cross_k_[l] == nil ||
			    cross_v_[l] == nil) {
				return -ENOMEM;
			}
		}

		enc_hidden_ = new_shared(cross_bytes);
		dec_token_ids_ = new_shared(static_cast<size_t>(cfg_.max_target_positions) *
		                            sizeof(int32_t));
		dec_h_ = new_shared(self_bytes);
		dec_norm_ = new_shared(self_bytes);
		dec_q_ = new_shared(self_bytes);
		dec_attn_ = new_shared(self_bytes);
		dec_ffn_ = new_shared(static_cast<size_t>(cfg_.max_target_positions) *
		                      cfg_.decoder_ffn_dim * sizeof(float));
		dec_last_norm_ = new_shared(d * sizeof(float));
		dec_logits_ = new_shared(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
		if (enc_hidden_ == nil || dec_token_ids_ == nil || dec_h_ == nil ||
		    dec_norm_ == nil || dec_q_ == nil || dec_attn_ == nil || dec_ffn_ == nil ||
		    dec_last_norm_ == nil || dec_logits_ == nil) {
			return -ENOMEM;
		}
		return 0;
	}

	int ensure_enc_scratch(uint32_t n_frames, uint32_t enc_frames)
	{
		if (n_frames <= cap_mel_frames_ && enc_frames <= cap_enc_frames_)
			return 0;
		release_enc_scratch();

		const size_t d = cfg_.d_model;
		mel_buf_ = new_shared(static_cast<size_t>(cfg_.num_mel_bins) * n_frames *
		                      sizeof(float));
		c1_buf_ = new_shared(d * n_frames * sizeof(float));
		c2_buf_ = new_shared(d * enc_frames * sizeof(float));
		const size_t h_bytes = d * enc_frames * sizeof(float);
		enc_h_ = new_shared(h_bytes);
		enc_norm_ = new_shared(h_bytes);
		enc_q_ = new_shared(h_bytes);
		enc_k_ = new_shared(h_bytes);
		enc_v_ = new_shared(h_bytes);
		enc_attn_ = new_shared(h_bytes);
		enc_ffn_ = new_shared(static_cast<size_t>(cfg_.encoder_ffn_dim) * enc_frames *
		                      sizeof(float));

		if (mel_buf_ == nil || c1_buf_ == nil || c2_buf_ == nil || enc_h_ == nil ||
		    enc_norm_ == nil || enc_q_ == nil || enc_k_ == nil || enc_v_ == nil ||
		    enc_attn_ == nil || enc_ffn_ == nil) {
			release_enc_scratch();
			return -ENOMEM;
		}
		cap_mel_frames_ = n_frames;
		cap_enc_frames_ = enc_frames;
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

	void release_enc_scratch()
	{
		id<MTLBuffer> *bufs[] = {&mel_buf_, &c1_buf_, &c2_buf_, &enc_h_,    &enc_norm_,
		                         &enc_q_,   &enc_k_,  &enc_v_,  &enc_attn_, &enc_ffn_};
		for (auto *b : bufs)
			release_buf(*b);
		cap_mel_frames_ = 0u;
		cap_enc_frames_ = 0u;
	}

	void unload()
	{
		@autoreleasepool {
			release_enc_scratch();
			for (auto &b : self_k_)
				release_buf(b);
			for (auto &b : self_v_)
				release_buf(b);
			for (auto &b : cross_k_)
				release_buf(b);
			for (auto &b : cross_v_)
				release_buf(b);
			self_k_.clear();
			self_v_.clear();
			cross_k_.clear();
			cross_v_.clear();

			id<MTLBuffer> *pbufs[] = {&enc_hidden_, &dec_token_ids_, &dec_h_,
			                          &dec_norm_,   &dec_q_,         &dec_attn_,
			                          &dec_ffn_,    &dec_last_norm_, &dec_logits_};
			for (auto *b : pbufs)
				release_buf(*b);

			release_buf(conv1_w_);
			release_buf(conv1_b_);
			release_buf(conv2_w_);
			release_buf(conv2_b_);
			release_buf(enc_pos_emb_);
			for (auto &l : enc_layers_) {
				release_ln(l.self_attn_ln);
				release_linear(l.q_proj);
				release_linear(l.k_proj);
				release_linear(l.v_proj);
				release_linear(l.out_proj);
				release_ln(l.final_ln);
				release_linear(l.fc1);
				release_linear(l.fc2);
			}
			enc_layers_.clear();
			release_ln(enc_ln_);

			release_buf(dec_tok_emb_);
			release_buf(dec_pos_emb_);
			for (auto &l : dec_layers_) {
				release_ln(l.self_attn_ln);
				release_linear(l.self_q);
				release_linear(l.self_k);
				release_linear(l.self_v);
				release_linear(l.self_out);
				release_ln(l.cross_attn_ln);
				release_linear(l.cross_q);
				release_linear(l.cross_k);
				release_linear(l.cross_v);
				release_linear(l.cross_out);
				release_ln(l.final_ln);
				release_linear(l.fc1);
				release_linear(l.fc2);
			}
			dec_layers_.clear();
			release_ln(dec_ln_);
			release_buf(proj_out_w_);
			lm_head_ = DevLinear{};
		}
		enc_frames_ = 0u;
		initialized_ = false;
	}

	void shutdown()
	{
		@autoreleasepool {
			id<MTLComputePipelineState> *all[] = {
				&psos_.conv1d,       &psos_.transpose_add_pos,
				&psos_.embed_tokens, &psos_.layernorm,
				&psos_.gemm,         &psos_.gemv,
				&psos_.mha,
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

	static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
	                        uint64_t count)
	{
		if (count == 0u)
			return;
		NSUInteger tg = std::min<NSUInteger>(256u, [pso maxTotalThreadsPerThreadgroup]);
		tg = std::max<NSUInteger>(1u,
		                          std::min<NSUInteger>(tg, static_cast<NSUInteger>(count)));
		[enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(count), 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void dispatch_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> w,
	                     id<MTLBuffer> b, id<MTLBuffer> out, uint32_t in_ch, uint32_t in_len,
	                     uint32_t out_ch, uint32_t out_len, uint32_t stride) const
	{
		WhisperConv1dParams p{in_ch, in_len, out_ch, out_len, stride, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.conv1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:b offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		const NSUInteger tg_x = std::min<NSUInteger>(64u, out_len);
		[enc dispatchThreads:MTLSizeMake(out_len, out_ch, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg_x, 1u, 1u)];
	}

	void dispatch_transpose_add_pos(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> c2,
	                                id<MTLBuffer> pos, id<MTLBuffer> out, uint32_t enc_frames,
	                                uint32_t d_model) const
	{
		WhisperTransposeAddPosParams p{enc_frames, d_model, 0u, 0u};
		[enc setComputePipelineState:psos_.transpose_add_pos];
		[enc setBuffer:c2 offset:0 atIndex:0];
		[enc setBuffer:pos offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		dispatch_1d(enc, psos_.transpose_add_pos,
		            static_cast<uint64_t>(enc_frames) * d_model);
	}

	void dispatch_embed_tokens(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> token_ids,
	                           id<MTLBuffer> tok_emb, id<MTLBuffer> pos_emb, id<MTLBuffer> out,
	                           uint32_t n_tokens, uint32_t d_model, uint32_t start_pos) const
	{
		WhisperEmbedParams p{n_tokens, d_model, start_pos, 0u};
		[enc setComputePipelineState:psos_.embed_tokens];
		[enc setBuffer:token_ids offset:0 atIndex:0];
		[enc setBuffer:tok_emb offset:0 atIndex:1];
		[enc setBuffer:pos_emb offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		dispatch_1d(enc, psos_.embed_tokens, static_cast<uint64_t>(n_tokens) * d_model);
	}

	void dispatch_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
	                        const DevLayerNorm &ln, id<MTLBuffer> out, uint32_t rows,
	                        uint32_t dim, uint32_t x_elem_offset) const
	{
		WhisperLayerNormParams p{rows, dim, x_elem_offset, cfg_.layer_norm_eps, 0u, 0u,
		                         0u,   0u};
		[enc setComputePipelineState:psos_.layernorm];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:ln.w offset:0 atIndex:1];
		[enc setBuffer:ln.b offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_linear_impl(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A,
	                          const DevLinear &W, id<MTLBuffer> C, NSUInteger c_byte_off,
	                          uint32_t M, bool add_residual, bool apply_gelu) const
	{
		WhisperGemmParams p{M,
		                    W.out_dim,
		                    W.in_dim,
		                    W.b != nil ? 1u : 0u,
		                    add_residual ? 1u : 0u,
		                    apply_gelu ? 1u : 0u,
		                    0u,
		                    0u};
		if (M < kGemmMinM) {
			[enc setComputePipelineState:psos_.gemv];
			[enc setBuffer:A offset:0 atIndex:0];
			[enc setBuffer:W.w offset:0 atIndex:1];
			[enc setBuffer:(W.b != nil ? W.b : dummy_) offset:0 atIndex:2];
			[enc setBuffer:C offset:c_byte_off atIndex:3];
			[enc setBytes:&p length:sizeof(p) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 3u) / 4u, M, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		} else {
			[enc setComputePipelineState:psos_.gemm];
			[enc setBuffer:A offset:0 atIndex:0];
			[enc setBuffer:W.w offset:0 atIndex:1];
			[enc setBuffer:(W.b != nil ? W.b : dummy_) offset:0 atIndex:2];
			[enc setBuffer:C offset:c_byte_off atIndex:3];
			[enc setBytes:&p length:sizeof(p) atIndex:4];
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 31u) / 32u,
			                                      (M + 31u) / 32u, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	}

	void dispatch_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, const DevLinear &W,
	                     id<MTLBuffer> C, uint32_t M, bool add_residual, bool apply_gelu) const
	{
		dispatch_linear_impl(enc, A, W, C, 0u, M, add_residual, apply_gelu);
	}

	void dispatch_linear_out_off(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A,
	                             const DevLinear &W, id<MTLBuffer> C, NSUInteger c_byte_off,
	                             uint32_t M) const
	{
		dispatch_linear_impl(enc, A, W, C, c_byte_off, M, false, false);
	}

	void dispatch_mha(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> Q, id<MTLBuffer> K,
	                  id<MTLBuffer> V, id<MTLBuffer> O, uint32_t q_len, uint32_t kv_len,
	                  uint32_t n_heads, uint32_t head_dim, bool causal,
	                  uint32_t causal_q_offset) const
	{
		const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
		WhisperMhaParams p{q_len,           kv_len, n_heads, head_dim, causal ? 1u : 0u,
		                   causal_q_offset, scale,  0u};
		[enc setComputePipelineState:psos_.mha];
		[enc setBuffer:Q offset:0 atIndex:0];
		[enc setBuffer:K offset:0 atIndex:1];
		[enc setBuffer:V offset:0 atIndex:2];
		[enc setBuffer:O offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, q_len, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	macrdna_metal_ctx_t *mctx_ = nullptr;
	id<MTLDevice> device_ = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary> library_ = nil;
	id<MTLBuffer> dummy_ = nil;
	WhisperPsos psos_{};

	WhisperConfig cfg_{};
	bool initialized_ = false;
	uint32_t enc_frames_ = 0u;

	id<MTLBuffer> conv1_w_ = nil;
	id<MTLBuffer> conv1_b_ = nil;
	id<MTLBuffer> conv2_w_ = nil;
	id<MTLBuffer> conv2_b_ = nil;
	id<MTLBuffer> enc_pos_emb_ = nil;
	std::vector<DevEncLayer> enc_layers_;
	DevLayerNorm enc_ln_;

	id<MTLBuffer> dec_tok_emb_ = nil;
	id<MTLBuffer> dec_pos_emb_ = nil;
	std::vector<DevDecLayer> dec_layers_;
	DevLayerNorm dec_ln_;
	id<MTLBuffer> proj_out_w_ = nil;
	DevLinear lm_head_;

	std::vector<id<MTLBuffer>> self_k_;
	std::vector<id<MTLBuffer>> self_v_;
	std::vector<id<MTLBuffer>> cross_k_;
	std::vector<id<MTLBuffer>> cross_v_;
	id<MTLBuffer> enc_hidden_ = nil;
	id<MTLBuffer> dec_token_ids_ = nil;
	id<MTLBuffer> dec_h_ = nil;
	id<MTLBuffer> dec_norm_ = nil;
	id<MTLBuffer> dec_q_ = nil;
	id<MTLBuffer> dec_attn_ = nil;
	id<MTLBuffer> dec_ffn_ = nil;
	id<MTLBuffer> dec_last_norm_ = nil;
	id<MTLBuffer> dec_logits_ = nil;

	uint32_t cap_mel_frames_ = 0u;
	uint32_t cap_enc_frames_ = 0u;
	id<MTLBuffer> mel_buf_ = nil;
	id<MTLBuffer> c1_buf_ = nil;
	id<MTLBuffer> c2_buf_ = nil;
	id<MTLBuffer> enc_h_ = nil;
	id<MTLBuffer> enc_norm_ = nil;
	id<MTLBuffer> enc_q_ = nil;
	id<MTLBuffer> enc_k_ = nil;
	id<MTLBuffer> enc_v_ = nil;
	id<MTLBuffer> enc_attn_ = nil;
	id<MTLBuffer> enc_ffn_ = nil;
};

} /* namespace */

std::unique_ptr<WhisperBackend> create_metal_whisper_backend()
{
	auto backend = std::make_unique<MetalWhisperBackend>();
	if (backend->init_device() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
