/*
 * Cinder: engine/audio_vlm_metal.mm
 *
 * MetalAudioVlmBackend: Apple Silicon Metal 4 / MSL backend for Audio-in-VLM
 * encoders (Gemma 4 USM AudioConformer & Qwen2.5-Omni Audio Tower).
 *
 * Loads canonical audio_vlm.* weights once via audio_vlm_load_host_weights()
 * (ADR 0002 compliant, zero WeightFormat::* references). Linear and Omni
 * Conv1d weights are stored in FP16; norms, biases, Conv2d stem, causal
 * depthwise Conv1d weights, positional tables, and activations stay in FP32
 * with FP32 accumulation (max abs diff < 5e-3, cosine >= 0.9999 vs CPU).
 *
 * Compiled with -ObjC++ -fno-objc-arc: every retain / new* has a matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <macrdna/metal.h>

#include "artifact_paths.h"
#include "audio_mel.h"
#include "audio_vlm_backend.h"
#include "metal_ops_embedded.inc"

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

constexpr uint32_t kMaxAudioVlmHeadDim = 256u;

struct AudioVlmConv2dParams {
	uint32_t in_ch;
	uint32_t in_h;
	uint32_t in_w;
	uint32_t out_ch;
	uint32_t out_h;
	uint32_t out_w;
	uint32_t kh;
	uint32_t kw;
	uint32_t stride;
	uint32_t pad;
	uint32_t has_bias;
	float eps;
};

struct AudioVlmFlattenParams {
	uint32_t C;
	uint32_t H_in;
	uint32_t T_out;
	uint32_t F;
};

struct AudioVlmNormParams {
	uint32_t rows;
	uint32_t dim;
	float eps;
	float res_scale;
	uint32_t flags;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct AudioVlmGemmParams {
	uint32_t M;
	uint32_t N;
	uint32_t K;
	uint32_t flags;
	float imin;
	float imax;
	float omin;
	float omax;
};

struct AudioVlmRelAttnParams {
	uint32_t T;
	uint32_t n_heads;
	uint32_t head_dim;
	uint32_t n_rel;
	uint32_t chunk;
	uint32_t c_left;
	uint32_t c_right;
	int32_t max_right;
	float logit_cap;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct AudioVlmGluParams {
	uint32_t T;
	uint32_t H;
	uint32_t pad0;
	uint32_t pad1;
};

struct AudioVlmDwConvParams {
	uint32_t T;
	uint32_t H;
	uint32_t K;
	uint32_t pad0;
};

struct AudioVlmOmniConvParams {
	uint32_t in_ch;
	uint32_t in_len;
	uint32_t out_ch;
	uint32_t out_len;
	uint32_t stride;
	uint32_t flags;
	uint32_t pad0;
	uint32_t pad1;
};

struct AudioVlmFullMhaParams {
	uint32_t T;
	uint32_t n_heads;
	uint32_t head_dim;
	float scale;
};

struct AudioVlmPoolParams {
	uint32_t T2;
	uint32_t T3;
	uint32_t H;
	uint32_t pad0;
};

static_assert(sizeof(AudioVlmConv2dParams) % 16u == 0u);
static_assert(sizeof(AudioVlmFlattenParams) % 16u == 0u);
static_assert(sizeof(AudioVlmNormParams) % 16u == 0u);
static_assert(sizeof(AudioVlmGemmParams) % 16u == 0u);
static_assert(sizeof(AudioVlmRelAttnParams) % 16u == 0u);
static_assert(sizeof(AudioVlmGluParams) % 16u == 0u);
static_assert(sizeof(AudioVlmDwConvParams) % 16u == 0u);
static_assert(sizeof(AudioVlmOmniConvParams) % 16u == 0u);
static_assert(sizeof(AudioVlmFullMhaParams) % 16u == 0u);
static_assert(sizeof(AudioVlmPoolParams) % 16u == 0u);

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline float softplus_f32(float x)
{
	return x > 20.0f ? x : std::log1pf(std::expf(x));
}

void build_sinusoidal_pos(int32_t min_rel, int32_t max_rel, uint32_t d_model,
                          std::vector<float> &out)
{
	const uint32_t n_pos = static_cast<uint32_t>(max_rel - min_rel + 1);
	out.assign(static_cast<size_t>(n_pos) * d_model, 0.0f);
	const uint32_t half = d_model / 2u;
	const double log_timescale =
		std::log(10000.0) / static_cast<double>(std::max(half, 1u) - 1u);
	for (uint32_t idx = 0u; idx < n_pos; ++idx) {
		const double pos = static_cast<double>(min_rel + static_cast<int32_t>(idx));
		float *row = out.data() + static_cast<size_t>(idx) * d_model;
		for (uint32_t i = 0u; i < half; ++i) {
			const double inv_t =
				(half > 1u) ? std::exp(-static_cast<double>(i) * log_timescale)
					    : 1.0;
			const double ang = pos * inv_t;
			row[i] = static_cast<float>(std::sin(ang));
			row[half + i] = static_cast<float>(std::cos(ang));
		}
	}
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
	id<MTLBuffer> w = nil; /* FP16 [out_dim, in_dim] */
	id<MTLBuffer> b = nil; /* optional FP32 [out_dim] */
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	bool has_clip = false;
	float imin = -std::numeric_limits<float>::infinity();
	float imax = std::numeric_limits<float>::infinity();
	float omin = -std::numeric_limits<float>::infinity();
	float omax = std::numeric_limits<float>::infinity();
};

struct DevConv2d {
	id<MTLBuffer> w = nil; /* FP32 [out_ch, in_ch, kh, kw] */
	id<MTLBuffer> b = nil; /* optional FP32 [out_ch] */
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t kh = 3u;
	uint32_t kw = 3u;
	uint32_t stride = 2u;
	uint32_t pad = 1u;
};

struct DevGemma4Layer {
	id<MTLBuffer> ff1_pre_ln = nil;
	DevLinear ff1_l1;
	DevLinear ff1_l2;
	id<MTLBuffer> ff1_post_ln = nil;

	id<MTLBuffer> norm_pre_attn = nil;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear post_proj;
	DevLinear rel_k_proj;
	id<MTLBuffer> q_scale = nil; /* precomputed softplus(per_dim_scale)/(sqrt(hd)*ln2) */
	id<MTLBuffer> norm_post_attn = nil;

	id<MTLBuffer> lconv_pre_ln = nil;
	DevLinear lconv_start;
	id<MTLBuffer> lconv_dw_w = nil; /* FP32 [H, K] */
	id<MTLBuffer> lconv_norm = nil;
	DevLinear lconv_end;

	id<MTLBuffer> ff2_pre_ln = nil;
	DevLinear ff2_l1;
	DevLinear ff2_l2;
	id<MTLBuffer> ff2_post_ln = nil;

	id<MTLBuffer> norm_out = nil;
};

struct DevOmniLayer {
	id<MTLBuffer> ln1_w = nil;
	id<MTLBuffer> ln1_b = nil;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear o_proj;
	id<MTLBuffer> ln2_w = nil;
	id<MTLBuffer> ln2_b = nil;
	DevLinear fc1;
	DevLinear fc2;
};

struct AudioVlmPsos {
	id<MTLComputePipelineState> conv2d = nil;
	id<MTLComputePipelineState> flatten = nil;
	id<MTLComputePipelineState> rmsnorm = nil;
	id<MTLComputePipelineState> layernorm = nil;
	id<MTLComputePipelineState> gemm = nil;
	id<MTLComputePipelineState> rel_attn = nil;
	id<MTLComputePipelineState> glu = nil;
	id<MTLComputePipelineState> dw_conv = nil;
	id<MTLComputePipelineState> omni_conv = nil;
	id<MTLComputePipelineState> full_mha = nil;
	id<MTLComputePipelineState> avgpool = nil;
};

class MetalAudioVlmBackend final : public AudioVlmBackend
{
public:
	MetalAudioVlmBackend() = default;

	~MetalAudioVlmBackend() override
	{
		unload();
		shutdown();
	}

	MetalAudioVlmBackend(const MetalAudioVlmBackend &) = delete;
	MetalAudioVlmBackend &operator=(const MetalAudioVlmBackend &) = delete;

	const char *device_name() const override
	{
		return "metal";
	}

	size_t memory_bytes() const override
	{
		return weight_bytes_ + scratch_bytes_;
	}

	int init(const ModelStore &store, const AudioVlmConfig &cfg,
	         std::string *err = nullptr) override
	{
		unload();
		if (!cfg.enabled() || !cfg.valid()) {
			set_err(err, "invalid AudioVlmConfig for MetalAudioVlmBackend");
			return -EINVAL;
		}
		if (cfg.head_dim == 0u || cfg.head_dim > kMaxAudioVlmHeadDim) {
			set_err(err, "AudioVlmConfig head_dim exceeds Metal kernel limit (256)");
			return -EINVAL;
		}
		int rc = init_device();
		if (rc != 0) {
			set_err(err, "failed to initialize Metal device for AudioVlmBackend");
			return rc;
		}

		AudioVlmHostWeights w;
		rc = audio_vlm_load_host_weights(store, cfg, w, err);
		if (rc != 0)
			return rc;

		cfg_ = cfg;
		@autoreleasepool {
			rc = upload_weights(w);
		}
		if (rc != 0) {
			unload();
			set_err(err, "failed to allocate Metal AudioVlm weight buffers");
			return rc;
		}
		ready_ = true;
		return 0;
	}

	void unload() override
	{
		@autoreleasepool {
			release_weights();
			release_scratch();
		}
		cfg_ = AudioVlmConfig();
		ready_ = false;
		weight_bytes_ = 0u;
		scratch_bytes_ = 0u;
	}

	int encode(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	           std::string *err = nullptr) override
	{
		out = AudioVlmOutput();
		if (!ready_) {
			set_err(err, "MetalAudioVlmBackend is not initialized");
			return -EINVAL;
		}
		if (!pcm_16k || n_samples == 0u) {
			set_err(err, "empty PCM buffer for MetalAudioVlmBackend::encode");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n_samples; ++i) {
			if (!std::isfinite(pcm_16k[i])) {
				set_err(err, "non-finite PCM sample in MetalAudioVlmBackend");
				return -EINVAL;
			}
		}
		if (cfg_.arch == AudioVlmArch::Gemma4Conformer)
			return encode_gemma4(pcm_16k, n_samples, out, err);
		if (cfg_.arch == AudioVlmArch::Qwen25Omni)
			return encode_qwen25_omni(pcm_16k, n_samples, out, err);
		set_err(err, "unsupported AudioVlmArch");
		return -ENOTSUP;
	}

private:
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

	void shutdown()
	{
		@autoreleasepool {
			release_pso(psos_.conv2d);
			release_pso(psos_.flatten);
			release_pso(psos_.rmsnorm);
			release_pso(psos_.layernorm);
			release_pso(psos_.gemm);
			release_pso(psos_.rel_attn);
			release_pso(psos_.glu);
			release_pso(psos_.dw_conv);
			release_pso(psos_.omni_conv);
			release_pso(psos_.full_mha);
			release_pso(psos_.avgpool);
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
			             "MetalAudioVlmBackend: compiling embedded kernels failed: "
			             "%s\n",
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
			std::fprintf(stderr, "MetalAudioVlmBackend: kernel '%s' not found\n", name);
			return nil;
		}
		NSError *nserr = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&nserr];
		[fn release];
		if (pso == nil) {
			std::fprintf(stderr, "MetalAudioVlmBackend: PSO '%s' failed: %s\n", name,
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
		}
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char *name;
			id<MTLComputePipelineState> AudioVlmPsos::*slot;
		};
		const Spec specs[] = {
			{"audio_vlm_conv2d_rmsnorm_relu_f32", &AudioVlmPsos::conv2d},
			{"audio_vlm_flatten_chw_to_tfc_f32", &AudioVlmPsos::flatten},
			{"audio_vlm_rmsnorm_f32", &AudioVlmPsos::rmsnorm},
			{"audio_vlm_layernorm_f32", &AudioVlmPsos::layernorm},
			{"audio_vlm_clipped_gemm_f16", &AudioVlmPsos::gemm},
			{"audio_vlm_gemma4_rel_attn_f32", &AudioVlmPsos::rel_attn},
			{"audio_vlm_glu_f32", &AudioVlmPsos::glu},
			{"audio_vlm_causal_dw_conv1d_f32", &AudioVlmPsos::dw_conv},
			{"audio_vlm_omni_conv1d_gelu_f16", &AudioVlmPsos::omni_conv},
			{"audio_vlm_full_mha_f32", &AudioVlmPsos::full_mha},
			{"audio_vlm_avgpool1d_k2_f32", &AudioVlmPsos::avgpool},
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

	int upload_f32(const std::vector<float> &v, id<MTLBuffer> &out, bool count_weight = true)
	{
		out = nil;
		if (v.empty())
			return 0;
		const size_t bytes = v.size() * sizeof(float);
		out = new_shared(bytes);
		if (out == nil)
			return -ENOMEM;
		std::memcpy([out contents], v.data(), bytes);
		if (count_weight)
			weight_bytes_ += bytes;
		return 0;
	}

	int upload_f16(const std::vector<float> &v, id<MTLBuffer> &out, bool count_weight = true)
	{
		out = nil;
		if (v.empty())
			return 0;
		const size_t bytes = v.size() * sizeof(_Float16);
		out = new_shared(bytes);
		if (out == nil)
			return -ENOMEM;
		_Float16 *dst = static_cast<_Float16 *>([out contents]);
		for (size_t i = 0u; i < v.size(); ++i)
			dst[i] = static_cast<_Float16>(std::clamp(v[i], -65504.0f, 65504.0f));
		if (count_weight)
			weight_bytes_ += bytes;
		return 0;
	}

	int upload_linear(const AudioVlmClippedLinear &src, DevLinear &dst)
	{
		dst = DevLinear{};
		dst.out_dim = src.out_dim;
		dst.in_dim = src.in_dim;
		dst.has_clip = src.has_clip;
		dst.imin = src.input_min;
		dst.imax = src.input_max;
		dst.omin = src.output_min;
		dst.omax = src.output_max;
		int rc = upload_f16(src.weight, dst.w);
		if (rc == 0 && !src.bias.empty())
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_conv2d(const AudioVlmConv2dF32 &src, DevConv2d &dst)
	{
		dst = DevConv2d{};
		dst.out_ch = src.out_ch;
		dst.in_ch = src.in_ch;
		dst.kh = src.kh;
		dst.kw = src.kw;
		dst.stride = src.stride;
		dst.pad = src.pad;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0 && !src.bias.empty())
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_weights(const AudioVlmHostWeights &w)
	{
		int rc = 0;
		if (cfg_.arch == AudioVlmArch::Gemma4Conformer) {
			if ((rc = upload_conv2d(w.sub_conv0, sub_conv0_)) != 0 ||
			    (rc = upload_f32(w.sub_norm0, sub_norm0_)) != 0 ||
			    (rc = upload_conv2d(w.sub_conv1, sub_conv1_)) != 0 ||
			    (rc = upload_f32(w.sub_norm1, sub_norm1_)) != 0 ||
			    (rc = upload_linear(w.sub_in_proj, sub_in_proj_)) != 0) {
				return rc;
			}
			const float inv_ln2_sqrt_d =
				1.0f /
				(std::sqrt(static_cast<float>(cfg_.head_dim)) * std::log(2.0f));
			gemma4_layers_.resize(cfg_.num_hidden_layers);
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				const auto &sl = w.gemma4_layers[l];
				auto &dl = gemma4_layers_[l];
				std::vector<float> qs(cfg_.head_dim);
				for (uint32_t d = 0u; d < cfg_.head_dim; ++d)
					qs[d] = softplus_f32(sl.per_dim_scale[d]) * inv_ln2_sqrt_d;

				if ((rc = upload_f32(sl.ff1_pre_ln, dl.ff1_pre_ln)) != 0 ||
				    (rc = upload_linear(sl.ff1_l1, dl.ff1_l1)) != 0 ||
				    (rc = upload_linear(sl.ff1_l2, dl.ff1_l2)) != 0 ||
				    (rc = upload_f32(sl.ff1_post_ln, dl.ff1_post_ln)) != 0 ||
				    (rc = upload_f32(sl.norm_pre_attn, dl.norm_pre_attn)) != 0 ||
				    (rc = upload_linear(sl.q_proj, dl.q_proj)) != 0 ||
				    (rc = upload_linear(sl.k_proj, dl.k_proj)) != 0 ||
				    (rc = upload_linear(sl.v_proj, dl.v_proj)) != 0 ||
				    (rc = upload_linear(sl.post_proj, dl.post_proj)) != 0 ||
				    (rc = upload_linear(sl.rel_k_proj, dl.rel_k_proj)) != 0 ||
				    (rc = upload_f32(qs, dl.q_scale)) != 0 ||
				    (rc = upload_f32(sl.norm_post_attn, dl.norm_post_attn)) != 0 ||
				    (rc = upload_f32(sl.lconv_pre_ln, dl.lconv_pre_ln)) != 0 ||
				    (rc = upload_linear(sl.lconv_start, dl.lconv_start)) != 0 ||
				    (rc = upload_f32(sl.lconv_dw_w, dl.lconv_dw_w)) != 0 ||
				    (rc = upload_f32(sl.lconv_norm, dl.lconv_norm)) != 0 ||
				    (rc = upload_linear(sl.lconv_end, dl.lconv_end)) != 0 ||
				    (rc = upload_f32(sl.ff2_pre_ln, dl.ff2_pre_ln)) != 0 ||
				    (rc = upload_linear(sl.ff2_l1, dl.ff2_l1)) != 0 ||
				    (rc = upload_linear(sl.ff2_l2, dl.ff2_l2)) != 0 ||
				    (rc = upload_f32(sl.ff2_post_ln, dl.ff2_post_ln)) != 0 ||
				    (rc = upload_f32(sl.norm_out, dl.norm_out)) != 0) {
					return rc;
				}
			}
			if ((rc = upload_linear(w.gemma4_out_proj, gemma4_out_proj_)) != 0 ||
			    (rc = upload_linear(w.gemma4_embed_proj, gemma4_embed_proj_)) != 0) {
				return rc;
			}
			max_left_ = static_cast<int32_t>(cfg_.attention_context_left +
			                                 cfg_.attention_chunk_size);
			max_right_ = static_cast<int32_t>(cfg_.attention_context_right +
			                                  cfg_.attention_chunk_size);
			n_rel_ = static_cast<uint32_t>(max_left_ + max_right_ + 1);
			std::vector<float> rel_sin;
			build_sinusoidal_pos(-max_right_, max_left_, cfg_.hidden_size, rel_sin);
			if ((rc = upload_f32(rel_sin, rel_sin_buf_)) != 0)
				return rc;
			return 0;
		}

		if (cfg_.arch == AudioVlmArch::Qwen25Omni) {
			if ((rc = upload_f16(w.omni_conv1_w, omni_conv1_w_)) != 0 ||
			    (rc = upload_f32(w.omni_conv1_b, omni_conv1_b_)) != 0 ||
			    (rc = upload_f16(w.omni_conv2_w, omni_conv2_w_)) != 0 ||
			    (rc = upload_f32(w.omni_conv2_b, omni_conv2_b_)) != 0) {
				return rc;
			}
			omni_layers_.resize(cfg_.num_hidden_layers);
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				const auto &sl = w.omni_layers[l];
				auto &dl = omni_layers_[l];
				if ((rc = upload_f32(sl.ln1_w, dl.ln1_w)) != 0 ||
				    (rc = upload_f32(sl.ln1_b, dl.ln1_b)) != 0 ||
				    (rc = upload_linear(sl.q_proj, dl.q_proj)) != 0 ||
				    (rc = upload_linear(sl.k_proj, dl.k_proj)) != 0 ||
				    (rc = upload_linear(sl.v_proj, dl.v_proj)) != 0 ||
				    (rc = upload_linear(sl.o_proj, dl.o_proj)) != 0 ||
				    (rc = upload_f32(sl.ln2_w, dl.ln2_w)) != 0 ||
				    (rc = upload_f32(sl.ln2_b, dl.ln2_b)) != 0 ||
				    (rc = upload_linear(sl.fc1, dl.fc1)) != 0 ||
				    (rc = upload_linear(sl.fc2, dl.fc2)) != 0) {
					return rc;
				}
			}
			if ((rc = upload_f32(w.omni_ln_post_w, omni_ln_post_w_)) != 0 ||
			    (rc = upload_f32(w.omni_ln_post_b, omni_ln_post_b_)) != 0 ||
			    (rc = upload_linear(w.omni_proj1, omni_proj1_)) != 0 ||
			    (rc = upload_linear(w.omni_proj2, omni_proj2_)) != 0) {
				return rc;
			}
			return 0;
		}
		return -ENOTSUP;
	}

	void release_linear(DevLinear &l)
	{
		release_buf(l.w);
		release_buf(l.b);
		l = DevLinear{};
	}

	void release_conv2d(DevConv2d &c)
	{
		release_buf(c.w);
		release_buf(c.b);
		c = DevConv2d{};
	}

	void release_weights()
	{
		release_conv2d(sub_conv0_);
		release_buf(sub_norm0_);
		release_conv2d(sub_conv1_);
		release_buf(sub_norm1_);
		release_linear(sub_in_proj_);
		for (auto &l : gemma4_layers_) {
			release_buf(l.ff1_pre_ln);
			release_linear(l.ff1_l1);
			release_linear(l.ff1_l2);
			release_buf(l.ff1_post_ln);
			release_buf(l.norm_pre_attn);
			release_linear(l.q_proj);
			release_linear(l.k_proj);
			release_linear(l.v_proj);
			release_linear(l.post_proj);
			release_linear(l.rel_k_proj);
			release_buf(l.q_scale);
			release_buf(l.norm_post_attn);
			release_buf(l.lconv_pre_ln);
			release_linear(l.lconv_start);
			release_buf(l.lconv_dw_w);
			release_buf(l.lconv_norm);
			release_linear(l.lconv_end);
			release_buf(l.ff2_pre_ln);
			release_linear(l.ff2_l1);
			release_linear(l.ff2_l2);
			release_buf(l.ff2_post_ln);
			release_buf(l.norm_out);
		}
		gemma4_layers_.clear();
		release_linear(gemma4_out_proj_);
		release_linear(gemma4_embed_proj_);
		release_buf(rel_sin_buf_);

		release_buf(omni_conv1_w_);
		release_buf(omni_conv1_b_);
		release_buf(omni_conv2_w_);
		release_buf(omni_conv2_b_);
		for (auto &l : omni_layers_) {
			release_buf(l.ln1_w);
			release_buf(l.ln1_b);
			release_linear(l.q_proj);
			release_linear(l.k_proj);
			release_linear(l.v_proj);
			release_linear(l.o_proj);
			release_buf(l.ln2_w);
			release_buf(l.ln2_b);
			release_linear(l.fc1);
			release_linear(l.fc2);
		}
		omni_layers_.clear();
		release_buf(omni_ln_post_w_);
		release_buf(omni_ln_post_b_);
		release_linear(omni_proj1_);
		release_linear(omni_proj2_);
	}

	struct ScratchSlot {
		id<MTLBuffer> buf = nil;
		size_t cap = 0u;
	};

	id<MTLBuffer> ensure_slot(ScratchSlot &s, size_t bytes)
	{
		if (s.buf != nil && s.cap >= bytes)
			return s.buf;
		if (s.buf != nil) {
			scratch_bytes_ -= s.cap;
			release_buf(s.buf);
			s.cap = 0u;
		}
		const size_t alloc_bytes = std::max<size_t>(bytes, 16u);
		s.buf = new_shared(alloc_bytes);
		if (s.buf == nil)
			return nil;
		s.cap = alloc_bytes;
		scratch_bytes_ += alloc_bytes;
		return s.buf;
	}

	void release_slot(ScratchSlot &s)
	{
		release_buf(s.buf);
		s.cap = 0u;
	}

	void release_scratch()
	{
		release_slot(s_mel_);
		release_slot(s_c0_);
		release_slot(s_c1_);
		release_slot(s_flat_);
		release_slot(s_x_);
		release_slot(s_norm_);
		release_slot(s_ff_mid_);
		release_slot(s_ff_out_);
		release_slot(s_q_);
		release_slot(s_k_);
		release_slot(s_v_);
		release_slot(s_rel_k_);
		release_slot(s_attn_);
		release_slot(s_lc_start_);
		release_slot(s_lc_glu_);
		release_slot(s_lc_dw_);
		release_slot(s_mid_proj_);
		release_slot(s_out_);
		release_slot(s_pos_);
		scratch_bytes_ = 0u;
	}

	void enc_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X, uint32_t M,
	              const DevLinear &lin, id<MTLBuffer> res, id<MTLBuffer> Y, uint32_t act,
	              bool add_res)
	{
		AudioVlmGemmParams p{};
		p.M = M;
		p.N = lin.out_dim;
		p.K = lin.in_dim;
		p.flags = (lin.b != nil ? 1u : 0u) | (lin.has_clip ? 2u : 0u) |
		          (add_res ? 4u : 0u) | ((act & 3u) << 3);
		p.imin = lin.imin;
		p.imax = lin.imax;
		p.omin = lin.omin;
		p.omax = lin.omax;

		[enc setComputePipelineState:psos_.gemm];
		[enc setBuffer:X offset:0 atIndex:0];
		[enc setBuffer:lin.w offset:0 atIndex:1];
		[enc setBuffer:(lin.b != nil ? lin.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:(res != nil ? res : dummy_) offset:0 atIndex:3];
		[enc setBuffer:Y offset:0 atIndex:4];
		[enc setBytes:&p length:sizeof(p) atIndex:5];
		const MTLSize grid = MTLSizeMake((p.N + 31u) / 32u, (p.M + 31u) / 32u, 1u);
		const MTLSize tg = MTLSizeMake(16u, 16u, 1u);
		[enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
	}

	void enc_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X, uint32_t rows,
	                 uint32_t dim, id<MTLBuffer> W, id<MTLBuffer> res_in, id<MTLBuffer> Y,
	                 float res_scale, uint32_t flags)
	{
		AudioVlmNormParams p{};
		p.rows = rows;
		p.dim = dim;
		p.eps = cfg_.rms_norm_eps;
		p.res_scale = res_scale;
		p.flags = flags;
		[enc setComputePipelineState:psos_.rmsnorm];
		[enc setBuffer:X offset:0 atIndex:0];
		[enc setBuffer:W offset:0 atIndex:1];
		[enc setBuffer:(res_in != nil ? res_in : dummy_) offset:0 atIndex:2];
		[enc setBuffer:Y offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void enc_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> X, uint32_t rows,
	                   uint32_t dim, id<MTLBuffer> W, id<MTLBuffer> B, id<MTLBuffer> Y,
	                   float eps)
	{
		AudioVlmNormParams p{};
		p.rows = rows;
		p.dim = dim;
		p.eps = eps;
		p.flags = (B != nil ? 1u : 0u);
		[enc setComputePipelineState:psos_.layernorm];
		[enc setBuffer:X offset:0 atIndex:0];
		[enc setBuffer:W offset:0 atIndex:1];
		[enc setBuffer:(B != nil ? B : dummy_) offset:0 atIndex:2];
		[enc setBuffer:Y offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void enc_1d(id<MTLComputeCommandEncoder> enc, uint32_t n)
	{
		const uint32_t tg = 256u;
		[enc dispatchThreadgroups:MTLSizeMake((n + tg - 1u) / tg, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	int encode_gemma4(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	                  std::string *err)
	{
		std::vector<float> mel_tf;
		uint32_t n_frames = 0u;
		int rc = audio_compute_gemma4_mel(pcm_16k, n_samples, cfg_.sample_rate, cfg_.n_mels,
		                                  cfg_.n_fft, cfg_.win_length, cfg_.hop_length,
		                                  cfg_.f_min_hz, cfg_.f_max_hz, mel_tf, n_frames,
		                                  err);
		if (rc != 0)
			return rc;

		const uint32_t t1 =
			(n_frames + 2u * sub_conv0_.pad - sub_conv0_.kh) / sub_conv0_.stride + 1u;
		const uint32_t f1 =
			(cfg_.n_mels + 2u * sub_conv0_.pad - sub_conv0_.kw) / sub_conv0_.stride +
			1u;
		const uint32_t t2_raw =
			(t1 + 2u * sub_conv1_.pad - sub_conv1_.kh) / sub_conv1_.stride + 1u;
		const uint32_t f2 =
			(f1 + 2u * sub_conv1_.pad - sub_conv1_.kw) / sub_conv1_.stride + 1u;
		const uint32_t t2 = (cfg_.max_soft_tokens > 0u && t2_raw > cfg_.max_soft_tokens)
		                            ? cfg_.max_soft_tokens
		                            : t2_raw;

		const uint32_t H = cfg_.hidden_size;
		const uint32_t inter = cfg_.intermediate_size;
		const uint32_t C1 = sub_conv1_.out_ch;
		const uint32_t flat_dim = f2 * C1;

		@autoreleasepool {
			id<MTLBuffer> b_mel = ensure_slot(s_mel_, mel_tf.size() * sizeof(float));
			id<MTLBuffer> b_c0 =
				ensure_slot(s_c0_, static_cast<size_t>(sub_conv0_.out_ch) * t1 *
			                                   f1 * sizeof(float));
			id<MTLBuffer> b_c1 = ensure_slot(s_c1_, static_cast<size_t>(C1) * t2_raw *
			                                                f2 * sizeof(float));
			id<MTLBuffer> b_flat = ensure_slot(
				s_flat_, static_cast<size_t>(t2) * flat_dim * sizeof(float));
			const size_t x_bytes = static_cast<size_t>(t2) * H * sizeof(float);
			id<MTLBuffer> b_x = ensure_slot(s_x_, x_bytes);
			id<MTLBuffer> b_norm = ensure_slot(s_norm_, x_bytes);
			id<MTLBuffer> b_ff_mid = ensure_slot(
				s_ff_mid_, static_cast<size_t>(t2) * inter * sizeof(float));
			id<MTLBuffer> b_ff_out = ensure_slot(s_ff_out_, x_bytes);
			id<MTLBuffer> b_q = ensure_slot(s_q_, x_bytes);
			id<MTLBuffer> b_k = ensure_slot(s_k_, x_bytes);
			id<MTLBuffer> b_v = ensure_slot(s_v_, x_bytes);
			id<MTLBuffer> b_rel_k = ensure_slot(s_rel_k_, static_cast<size_t>(n_rel_) *
			                                                      H * sizeof(float));
			id<MTLBuffer> b_attn = ensure_slot(s_attn_, x_bytes);
			id<MTLBuffer> b_lc_start = ensure_slot(s_lc_start_, x_bytes * 2u);
			id<MTLBuffer> b_lc_glu = ensure_slot(s_lc_glu_, x_bytes);
			id<MTLBuffer> b_lc_dw = ensure_slot(s_lc_dw_, x_bytes);
			id<MTLBuffer> b_mid_proj = ensure_slot(
				s_mid_proj_,
				static_cast<size_t>(t2) * cfg_.output_proj_dims * sizeof(float));
			const size_t out_bytes =
				static_cast<size_t>(t2) * cfg_.out_hidden_size * sizeof(float);
			id<MTLBuffer> b_out = ensure_slot(s_out_, out_bytes);

			if (b_mel == nil || b_c0 == nil || b_c1 == nil || b_flat == nil ||
			    b_x == nil || b_norm == nil || b_ff_mid == nil || b_ff_out == nil ||
			    b_q == nil || b_k == nil || b_v == nil || b_rel_k == nil ||
			    b_attn == nil || b_lc_start == nil || b_lc_glu == nil ||
			    b_lc_dw == nil || b_mid_proj == nil || b_out == nil) {
				set_err(err, "MetalAudioVlmBackend: scratch allocation failed");
				return -ENOMEM;
			}

			std::memcpy([b_mel contents], mel_tf.data(), mel_tf.size() * sizeof(float));

			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil) {
				set_err(err, "MetalAudioVlmBackend: commandBuffer failed");
				return -EIO;
			}
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

			/* 1. Subsampling Conv2d stem */
			{
				AudioVlmConv2dParams cp0{sub_conv0_.in_ch,
				                         n_frames,
				                         cfg_.n_mels,
				                         sub_conv0_.out_ch,
				                         t1,
				                         f1,
				                         sub_conv0_.kh,
				                         sub_conv0_.kw,
				                         sub_conv0_.stride,
				                         sub_conv0_.pad,
				                         sub_conv0_.b != nil ? 1u : 0u,
				                         cfg_.rms_norm_eps};
				[enc setComputePipelineState:psos_.conv2d];
				[enc setBuffer:b_mel offset:0 atIndex:0];
				[enc setBuffer:sub_conv0_.w offset:0 atIndex:1];
				[enc setBuffer:(sub_conv0_.b != nil ? sub_conv0_.b : dummy_)
					 offset:0
					atIndex:2];
				[enc setBuffer:sub_norm0_ offset:0 atIndex:3];
				[enc setBuffer:b_c0 offset:0 atIndex:4];
				[enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake(t1 * f1, 1u, 1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

				AudioVlmConv2dParams cp1{sub_conv1_.in_ch,
				                         t1,
				                         f1,
				                         sub_conv1_.out_ch,
				                         t2_raw,
				                         f2,
				                         sub_conv1_.kh,
				                         sub_conv1_.kw,
				                         sub_conv1_.stride,
				                         sub_conv1_.pad,
				                         sub_conv1_.b != nil ? 1u : 0u,
				                         cfg_.rms_norm_eps};
				[enc setBuffer:b_c0 offset:0 atIndex:0];
				[enc setBuffer:sub_conv1_.w offset:0 atIndex:1];
				[enc setBuffer:(sub_conv1_.b != nil ? sub_conv1_.b : dummy_)
					 offset:0
					atIndex:2];
				[enc setBuffer:sub_norm1_ offset:0 atIndex:3];
				[enc setBuffer:b_c1 offset:0 atIndex:4];
				[enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake(t2_raw * f2, 1u, 1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

				AudioVlmFlattenParams fp{C1, t2_raw, t2, f2};
				[enc setComputePipelineState:psos_.flatten];
				[enc setBuffer:b_c1 offset:0 atIndex:0];
				[enc setBuffer:b_flat offset:0 atIndex:1];
				[enc setBytes:&fp length:sizeof(fp) atIndex:2];
				enc_1d(enc, t2 * flat_dim);

				enc_gemm(enc, b_flat, t2, sub_in_proj_, nil, b_x, 0u, false);
			}

			/* 2. Conformer blocks */
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				const auto &lw = gemma4_layers_[l];

				/* 2a. FFN1 (Macaron half-step) */
				enc_rmsnorm(enc, b_x, t2, H, lw.ff1_pre_ln, nil, b_norm, 0.0f, 0u);
				enc_gemm(enc, b_norm, t2, lw.ff1_l1, nil, b_ff_mid, 1u, false);
				enc_gemm(enc, b_ff_mid, t2, lw.ff1_l2, nil, b_ff_out, 0u, false);
				enc_rmsnorm(enc, b_ff_out, t2, H, lw.ff1_post_ln, b_x, b_x,
				            cfg_.residual_weight, 2u);

				/* 2b. Chunked Local Relative Self-Attention */
				enc_rmsnorm(enc, b_x, t2, H, lw.norm_pre_attn, nil, b_norm, 0.0f,
				            0u);
				enc_gemm(enc, b_norm, t2, lw.q_proj, nil, b_q, 0u, false);
				enc_gemm(enc, b_norm, t2, lw.k_proj, nil, b_k, 0u, false);
				enc_gemm(enc, b_norm, t2, lw.v_proj, nil, b_v, 0u, false);
				enc_gemm(enc, rel_sin_buf_, n_rel_, lw.rel_k_proj, nil, b_rel_k, 0u,
				         false);

				AudioVlmRelAttnParams ap{};
				ap.T = t2;
				ap.n_heads = cfg_.num_attention_heads;
				ap.head_dim = cfg_.head_dim;
				ap.n_rel = n_rel_;
				ap.chunk = cfg_.attention_chunk_size;
				ap.c_left = cfg_.attention_context_left;
				ap.c_right = cfg_.attention_context_right;
				ap.max_right = max_right_;
				ap.logit_cap = cfg_.attention_logit_cap;
				[enc setComputePipelineState:psos_.rel_attn];
				[enc setBuffer:b_q offset:0 atIndex:0];
				[enc setBuffer:b_k offset:0 atIndex:1];
				[enc setBuffer:b_v offset:0 atIndex:2];
				[enc setBuffer:b_rel_k offset:0 atIndex:3];
				[enc setBuffer:lw.q_scale offset:0 atIndex:4];
				[enc setBuffer:b_attn offset:0 atIndex:5];
				[enc setBytes:&ap length:sizeof(ap) atIndex:6];
				[enc dispatchThreadgroups:MTLSizeMake(t2, cfg_.num_attention_heads,
				                                      1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

				enc_gemm(enc, b_attn, t2, lw.post_proj, nil, b_ff_out, 0u, false);
				enc_rmsnorm(enc, b_ff_out, t2, H, lw.norm_post_attn, b_x, b_x, 1.0f,
				            2u);

				/* 2c. Causal depthwise Conformer Conv1d */
				enc_rmsnorm(enc, b_x, t2, H, lw.lconv_pre_ln, nil, b_norm, 0.0f,
				            0u);
				enc_gemm(enc, b_norm, t2, lw.lconv_start, nil, b_lc_start, 0u,
				         false);
				{
					AudioVlmGluParams gp{t2, H, 0u, 0u};
					[enc setComputePipelineState:psos_.glu];
					[enc setBuffer:b_lc_start offset:0 atIndex:0];
					[enc setBuffer:b_lc_glu offset:0 atIndex:1];
					[enc setBytes:&gp length:sizeof(gp) atIndex:2];
					enc_1d(enc, t2 * H);

					AudioVlmDwConvParams dp{t2, H, cfg_.conv_kernel_size, 0u};
					[enc setComputePipelineState:psos_.dw_conv];
					[enc setBuffer:b_lc_glu offset:0 atIndex:0];
					[enc setBuffer:lw.lconv_dw_w offset:0 atIndex:1];
					[enc setBuffer:b_lc_dw offset:0 atIndex:2];
					[enc setBytes:&dp length:sizeof(dp) atIndex:3];
					enc_1d(enc, t2 * H);
				}
				enc_rmsnorm(enc, b_lc_dw, t2, H, lw.lconv_norm, nil, b_norm, 0.0f,
				            1u); /* RMSNorm + SiLU */
				enc_gemm(enc, b_norm, t2, lw.lconv_end, b_x, b_x, 0u, true);

				/* 2d. FFN2 (Macaron half-step) + norm_out */
				enc_rmsnorm(enc, b_x, t2, H, lw.ff2_pre_ln, nil, b_norm, 0.0f, 0u);
				enc_gemm(enc, b_norm, t2, lw.ff2_l1, nil, b_ff_mid, 1u, false);
				enc_gemm(enc, b_ff_mid, t2, lw.ff2_l2, nil, b_ff_out, 0u, false);
				enc_rmsnorm(enc, b_ff_out, t2, H, lw.ff2_post_ln, b_x, b_x,
				            cfg_.residual_weight, 2u);
				enc_rmsnorm(enc, b_x, t2, H, lw.norm_out, nil, b_norm, 0.0f, 0u);
				std::swap(b_x, b_norm);
			}

			/* 3. output_proj -> embed_projection */
			enc_gemm(enc, b_x, t2, gemma4_out_proj_, nil, b_mid_proj, 0u, false);
			enc_gemm(enc, b_mid_proj, t2, gemma4_embed_proj_, nil, b_out, 0u, false);

			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				set_err(err, "MetalAudioVlmBackend: Gemma 4 command buffer failed");
				return -EIO;
			}

			out.n_tokens = t2;
			out.d_model = cfg_.out_hidden_size;
			out.embeddings.resize(static_cast<size_t>(t2) * cfg_.out_hidden_size);
			std::memcpy(out.embeddings.data(), [b_out contents], out_bytes);
		}
		return 0;
	}

	int encode_qwen25_omni(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	                       std::string *err)
	{
		const uint32_t target_frames = std::max<uint32_t>(
			4u, static_cast<uint32_t>((n_samples + cfg_.hop_length - 1u) /
		                                  cfg_.hop_length));
		std::vector<float> mel_ct;
		int rc = audio_compute_log_mel(pcm_16k, n_samples, cfg_.sample_rate, cfg_.n_mels,
		                               cfg_.n_fft, cfg_.hop_length, target_frames, mel_ct,
		                               err);
		if (rc != 0)
			return rc;

		const uint32_t H = cfg_.hidden_size;
		const uint32_t T2 = (target_frames + 1u) / 2u;
		uint32_t T3 = std::max(1u, T2 / 2u);
		if (cfg_.max_soft_tokens > 0u && T3 > cfg_.max_soft_tokens)
			T3 = cfg_.max_soft_tokens;

		std::vector<float> pos_emb;
		build_sinusoidal_pos(0, static_cast<int32_t>(T2) - 1, H, pos_emb);

		@autoreleasepool {
			id<MTLBuffer> b_mel = ensure_slot(s_mel_, mel_ct.size() * sizeof(float));
			id<MTLBuffer> b_c1 = ensure_slot(
				s_c0_, static_cast<size_t>(H) * target_frames * sizeof(float));
			id<MTLBuffer> b_pos = ensure_slot(s_pos_, pos_emb.size() * sizeof(float));
			const size_t x_bytes = static_cast<size_t>(T2) * H * sizeof(float);
			id<MTLBuffer> b_x = ensure_slot(s_x_, x_bytes);
			id<MTLBuffer> b_norm = ensure_slot(s_norm_, x_bytes);
			id<MTLBuffer> b_q = ensure_slot(s_q_, x_bytes);
			id<MTLBuffer> b_k = ensure_slot(s_k_, x_bytes);
			id<MTLBuffer> b_v = ensure_slot(s_v_, x_bytes);
			id<MTLBuffer> b_attn = ensure_slot(s_attn_, x_bytes);
			id<MTLBuffer> b_ff_mid = ensure_slot(
				s_ff_mid_,
				static_cast<size_t>(T2) * cfg_.intermediate_size * sizeof(float));
			id<MTLBuffer> b_pooled =
				ensure_slot(s_c1_, static_cast<size_t>(T3) * H * sizeof(float));
			id<MTLBuffer> b_pm = ensure_slot(s_mid_proj_, static_cast<size_t>(T3) *
			                                                      omni_proj1_.out_dim *
			                                                      sizeof(float));
			const size_t out_bytes =
				static_cast<size_t>(T3) * cfg_.out_hidden_size * sizeof(float);
			id<MTLBuffer> b_out = ensure_slot(s_out_, out_bytes);

			if (b_mel == nil || b_c1 == nil || b_pos == nil || b_x == nil ||
			    b_norm == nil || b_q == nil || b_k == nil || b_v == nil ||
			    b_attn == nil || b_ff_mid == nil || b_pooled == nil || b_pm == nil ||
			    b_out == nil) {
				set_err(err,
				        "MetalAudioVlmBackend: Omni scratch allocation failed");
				return -ENOMEM;
			}

			std::memcpy([b_mel contents], mel_ct.data(), mel_ct.size() * sizeof(float));
			std::memcpy([b_pos contents], pos_emb.data(),
			            pos_emb.size() * sizeof(float));

			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil) {
				set_err(err, "MetalAudioVlmBackend: commandBuffer failed");
				return -EIO;
			}
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

			/* conv1 -> conv2 (+ transpose + sinusoidal pos) */
			{
				AudioVlmOmniConvParams p1{
					cfg_.n_mels, target_frames,
					H,           target_frames,
					1u,          (omni_conv1_b_ != nil ? 1u : 0u),
					0u,          0u};
				[enc setComputePipelineState:psos_.omni_conv];
				[enc setBuffer:b_mel offset:0 atIndex:0];
				[enc setBuffer:omni_conv1_w_ offset:0 atIndex:1];
				[enc setBuffer:(omni_conv1_b_ != nil ? omni_conv1_b_ : dummy_)
					 offset:0
					atIndex:2];
				[enc setBuffer:dummy_ offset:0 atIndex:3];
				[enc setBuffer:b_c1 offset:0 atIndex:4];
				[enc setBytes:&p1 length:sizeof(p1) atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake((target_frames + 15u) / 16u,
				                                      (H + 15u) / 16u, 1u)
					threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

				AudioVlmOmniConvParams p2{
					H,  target_frames,
					H,  T2,
					2u, (omni_conv2_b_ != nil ? 1u : 0u) | 2u | 4u,
					0u, 0u};
				[enc setBuffer:b_c1 offset:0 atIndex:0];
				[enc setBuffer:omni_conv2_w_ offset:0 atIndex:1];
				[enc setBuffer:(omni_conv2_b_ != nil ? omni_conv2_b_ : dummy_)
					 offset:0
					atIndex:2];
				[enc setBuffer:b_pos offset:0 atIndex:3];
				[enc setBuffer:b_x offset:0 atIndex:4];
				[enc setBytes:&p2 length:sizeof(p2) atIndex:5];
				[enc dispatchThreadgroups:MTLSizeMake((T2 + 15u) / 16u,
				                                      (H + 15u) / 16u, 1u)
					threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
			}

			const float attn_scale =
				1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				const auto &lw = omni_layers_[l];
				enc_layernorm(enc, b_x, T2, H, lw.ln1_w, lw.ln1_b, b_norm, 1e-5f);
				enc_gemm(enc, b_norm, T2, lw.q_proj, nil, b_q, 0u, false);
				enc_gemm(enc, b_norm, T2, lw.k_proj, nil, b_k, 0u, false);
				enc_gemm(enc, b_norm, T2, lw.v_proj, nil, b_v, 0u, false);

				AudioVlmFullMhaParams mp{T2, cfg_.num_attention_heads,
				                         cfg_.head_dim, attn_scale};
				[enc setComputePipelineState:psos_.full_mha];
				[enc setBuffer:b_q offset:0 atIndex:0];
				[enc setBuffer:b_k offset:0 atIndex:1];
				[enc setBuffer:b_v offset:0 atIndex:2];
				[enc setBuffer:b_attn offset:0 atIndex:3];
				[enc setBytes:&mp length:sizeof(mp) atIndex:4];
				[enc dispatchThreadgroups:MTLSizeMake(T2, cfg_.num_attention_heads,
				                                      1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

				enc_gemm(enc, b_attn, T2, lw.o_proj, b_x, b_x, 0u, true);

				enc_layernorm(enc, b_x, T2, H, lw.ln2_w, lw.ln2_b, b_norm, 1e-5f);
				enc_gemm(enc, b_norm, T2, lw.fc1, nil, b_ff_mid, 2u, false);
				enc_gemm(enc, b_ff_mid, T2, lw.fc2, b_x, b_x, 0u, true);
			}

			enc_layernorm(enc, b_x, T2, H, omni_ln_post_w_, omni_ln_post_b_, b_norm,
			              1e-5f);

			AudioVlmPoolParams pp{T2, T3, H, 0u};
			[enc setComputePipelineState:psos_.avgpool];
			[enc setBuffer:b_norm offset:0 atIndex:0];
			[enc setBuffer:b_pooled offset:0 atIndex:1];
			[enc setBytes:&pp length:sizeof(pp) atIndex:2];
			enc_1d(enc, T3 * H);

			enc_gemm(enc, b_pooled, T3, omni_proj1_, nil, b_pm, 2u, false);
			enc_gemm(enc, b_pm, T3, omni_proj2_, nil, b_out, 0u, false);

			[enc endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				set_err(err, "MetalAudioVlmBackend: Omni command buffer failed");
				return -EIO;
			}

			out.n_tokens = T3;
			out.d_model = cfg_.out_hidden_size;
			out.embeddings.resize(static_cast<size_t>(T3) * cfg_.out_hidden_size);
			std::memcpy(out.embeddings.data(), [b_out contents], out_bytes);
		}
		return 0;
	}

	macrdna_metal_ctx_t *mctx_ = nullptr;
	id<MTLDevice> device_ = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary> library_ = nil;
	id<MTLBuffer> dummy_ = nil;
	AudioVlmPsos psos_{};

	bool ready_ = false;
	AudioVlmConfig cfg_{};
	size_t weight_bytes_ = 0u;
	size_t scratch_bytes_ = 0u;

	/* Gemma 4 weights */
	DevConv2d sub_conv0_{};
	id<MTLBuffer> sub_norm0_ = nil;
	DevConv2d sub_conv1_{};
	id<MTLBuffer> sub_norm1_ = nil;
	DevLinear sub_in_proj_{};
	std::vector<DevGemma4Layer> gemma4_layers_;
	DevLinear gemma4_out_proj_{};
	DevLinear gemma4_embed_proj_{};
	id<MTLBuffer> rel_sin_buf_ = nil;
	int32_t max_left_ = 0;
	int32_t max_right_ = 0;
	uint32_t n_rel_ = 0u;

	/* Qwen2.5-Omni weights */
	id<MTLBuffer> omni_conv1_w_ = nil;
	id<MTLBuffer> omni_conv1_b_ = nil;
	id<MTLBuffer> omni_conv2_w_ = nil;
	id<MTLBuffer> omni_conv2_b_ = nil;
	std::vector<DevOmniLayer> omni_layers_;
	id<MTLBuffer> omni_ln_post_w_ = nil;
	id<MTLBuffer> omni_ln_post_b_ = nil;
	DevLinear omni_proj1_{};
	DevLinear omni_proj2_{};

	/* Reusable grow-only scratch buffers */
	ScratchSlot s_mel_, s_c0_, s_c1_, s_flat_, s_x_, s_norm_, s_ff_mid_, s_ff_out_;
	ScratchSlot s_q_, s_k_, s_v_, s_rel_k_, s_attn_, s_lc_start_, s_lc_glu_, s_lc_dw_;
	ScratchSlot s_mid_proj_, s_out_, s_pos_;
};

} /* namespace */

std::unique_ptr<AudioVlmBackend> create_metal_audio_vlm_backend()
{
	return std::make_unique<MetalAudioVlmBackend>();
}

} /* namespace cinder */
