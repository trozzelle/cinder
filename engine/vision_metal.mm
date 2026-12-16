/*
 * Cinder: engine/vision_metal.mm
 *
 * MetalVisionBackend: Apple Silicon ViT encoder for Qwen3-VL (+DeepStack), Pixtral and SigLIP.
 * Linear weights are converted once to FP16 MTLBuffers (shared storage); norms, biases and
 * activations stay FP32. Every kernel is a transliteration of the CpuVisionBackend reference in
 * engine/vision_cpu.cpp (kernels live in engine/kernels/vision_ops.metal). Encoding is chunked
 * into one command buffer per 8 ViT blocks so large grids never trip the macOS GPU watchdog.
 *
 * Compiled as ObjC++ with -fno-objc-arc: every alloc / new* below has a matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "artifact_paths.h"
#include "kernels/metal_params.h"
#include "metal_ops_embedded.inc"
#include "vision_backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace cinder {
namespace {

constexpr uint32_t kBlocksPerCommandBuffer = 8u;
constexpr uint32_t kMaxVisionHeadDim       = 256u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint32_t isqrt_u32(uint32_t v)
{
	uint32_t s = static_cast<uint32_t>(std::sqrt(static_cast<double>(v)));
	while (static_cast<uint64_t>(s) * s > v)
		s--;
	while (static_cast<uint64_t>(s + 1u) * (s + 1u) <= v)
		s++;
	return s;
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

/* FP16 linear weight [rows, cols] (row = output feature). */
struct DevMat {
	id<MTLBuffer> buf  = nil;
	uint32_t      rows = 0u;
	uint32_t      cols = 0u;
};

/* Optional FP32 vector (norm weight / bias). buf == nil means "absent". */
struct DevVec {
	id<MTLBuffer> buf = nil;
};

struct DevBlock {
	DevVec ln1_w, ln1_b, post_attn_ln_w, qkv_b, q_norm_w, k_norm_w, attn_out_b, ln2_w, ln2_b,
		post_ffn_ln_w, fc1_b, gate_b, up_b, fc2_b;
	DevMat qkv, attn_out, fc1, gate, up, fc2;
	VisionClipBounds clip_q, clip_k, clip_v, clip_o, clip_gate, clip_up, clip_down;
};

struct DevMerger {
	bool     postshuffle = false;
	uint32_t in_dim      = 0u;
	uint32_t mid_dim     = 0u;
	uint32_t out_dim     = 0u;
	DevVec   norm_w, norm_b, fc1_b, fc2_b;
	DevMat   fc1, fc2;
};

struct Psos {
	id<MTLComputePipelineState> gemm = nil;
	id<MTLComputePipelineState> layernorm = nil;
	id<MTLComputePipelineState> rmsnorm = nil;
	id<MTLComputePipelineState> qkv_rmsnorm = nil;
	id<MTLComputePipelineState> rope = nil;
	id<MTLComputePipelineState> attn = nil;
	id<MTLComputePipelineState> gelu_tanh = nil;
	id<MTLComputePipelineState> gelu_exact = nil;
	id<MTLComputePipelineState> swiglu = nil;
	id<MTLComputePipelineState> geglu_tanh = nil;
	id<MTLComputePipelineState> clamp = nil;
	id<MTLComputePipelineState> standardize = nil;
	id<MTLComputePipelineState> cls_append = nil;
	id<MTLComputePipelineState> cls_drop = nil;
	id<MTLComputePipelineState> add = nil;
	id<MTLComputePipelineState> pool = nil;
	id<MTLComputePipelineState> unfold = nil;
	id<MTLComputePipelineState> pixel_shuffle = nil;
};

struct Scratch {
	id<MTLBuffer> patches = nil;   /* [N_patch, patch_dim] */
	id<MTLBuffer> x = nil;         /* [N_enc, D] residual stream */
	id<MTLBuffer> tmp = nil;       /* [N_enc, D] */
	id<MTLBuffer> qkv = nil;       /* [N_enc, 3D] */
	id<MTLBuffer> ctx = nil;       /* [N_enc, D] */
	id<MTLBuffer> proj = nil;      /* [N_enc, D] */
	id<MTLBuffer> h1 = nil;        /* [N_enc, I] */
	id<MTLBuffer> h2 = nil;        /* [N_enc, I] (gated FFN only) */
	id<MTLBuffer> clamp_tmp = nil; /* [N_enc, max(D, I)] (clipped linears only) */
	id<MTLBuffer> pos = nil;       /* [N_enc, D] */
	id<MTLBuffer> hidx = nil;      /* [N_enc] uint32 */
	id<MTLBuffer> widx = nil;      /* [N_enc] uint32 */
	size_t cap_n = 0u;
	size_t cap_pd = 0u;
};

class MetalVisionBackend final : public VisionBackend {
public:
	MetalVisionBackend() = default;

	~MetalVisionBackend() override
	{
		unload();
		shutdown();
	}

	MetalVisionBackend(const MetalVisionBackend &)            = delete;
	MetalVisionBackend &operator=(const MetalVisionBackend &) = delete;

	int init()
	{
		int rc = macrdna_metal_ctx_create(&mctx_);
		if (rc != 0 || mctx_ == nullptr)
			return rc != 0 ? rc : -ENODEV;
		void *raw_dev   = macrdna_metal_ctx_mtl_device(mctx_);
		void *raw_queue = macrdna_metal_ctx_mtl_queue(mctx_);
		if (raw_dev == nullptr || raw_queue == nullptr)
			return -ENODEV;

		@autoreleasepool {
			device_ = [static_cast<id<MTLDevice>>(raw_dev) retain];
			queue_  = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];
			const char *nm = [[device_ name] UTF8String];
			device_name_   = (nm != nullptr && nm[0] != '\0') ? nm : "Apple Silicon Metal";
			dummy_ = [device_ newBufferWithLength:64u options:MTLResourceStorageModeShared];
			if (dummy_ == nil)
				return -ENOMEM;
			std::memset([dummy_ contents], 0, 64u);
			rc = load_library();
			if (rc == 0)
				rc = build_pipelines();
		}
		return rc;
	}

	BackendKind kind() const override { return BackendKind::Metal; }
	std::string device_name() const override { return device_name_; }
	size_t      memory_bytes() const override { return loaded_ ? weight_bytes_ : 0u; }

	int load(const ModelStore &store, const VisionConfig &cfg, std::string *err) override
	{
		unload();
		VisionMaterializedWeights w;
		int rc = vision_load_materialized_weights(store, cfg, w, err);
		if (rc != 0)
			return rc;
		if (w.cfg.head_dim() == 0u || w.cfg.head_dim() > kMaxVisionHeadDim) {
			set_err(err, "unsupported vision head_dim for Metal attention (max 256)");
			return -EINVAL;
		}
		@autoreleasepool {
			rc = upload_weights(w);
		}
		if (rc != 0) {
			unload();
			set_err(err, "failed to upload vision weights to Metal");
			return rc;
		}
		cfg_ = w.cfg;
		pos_embed_host_ = std::move(w.pos_embed_w);
		rc = build_rope_inv_freq();
		if (rc != 0) {
			unload();
			set_err(err, "failed to allocate vision RoPE table");
			return rc;
		}
		if (!cfg_.deepstack_visual_indexes.empty() && mergers_ds_.size() != cfg_.deepstack_visual_indexes.size()) {
			unload();
			set_err(err, "deepstack merger count mismatch");
			return -EINVAL;
		}
		loaded_ = true;
		return 0;
	}

	void unload() override
	{
		release_weights();
		release_scratch();
		std::vector<float>().swap(pos_embed_host_);
		weight_bytes_ = 0u;
		loaded_       = false;
	}

	int encode(const PreprocessedImage &img, VisionOutput &out, std::string *err) override
	{
		out = VisionOutput{};
		if (!loaded_) {
			set_err(err, "vision backend not loaded");
			return -EINVAL;
		}
		int rc = 0;
		@autoreleasepool {
			rc = encode_impl(img, out, err);
		}
		if (rc != 0)
			out = VisionOutput{};
		return rc;
	}

private:
	/* ---------------------------------------------------------------- */
	/* Device / library setup                                            */
	/* ---------------------------------------------------------------- */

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
		int rc = -ENOENT;
		for (const auto &p : engine::metallib_candidates(engine::executable_dir(), "metal_ops.metallib")) {
			if (access(p.c_str(), R_OK) == 0 && load_metallib_file(p) == 0) {
				rc = 0;
				break;
			}
		}
		if (rc == 0)
			return 0;

		NSString *src = [NSString stringWithUTF8String:reinterpret_cast<const char *>(kEmbeddedMetalOpsSource)];
		if (src == nil)
			return -EINVAL;
		NSError *nserr = nil;
		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
		opts.languageVersion = MTLLanguageVersion3_1;
		library_ = [device_ newLibraryWithSource:src options:opts error:&nserr];
		[opts release];
		if (library_ == nil) {
			std::fprintf(stderr, "MetalVisionBackend: compiling embedded kernels failed: %s\n",
				     nserr != nil ? [[nserr localizedDescription] UTF8String] : "unknown error");
			return -EINVAL;
		}
		return 0;
	}

	id<MTLComputePipelineState> make_pso(const char *name)
	{
		NSString *ns_name = [NSString stringWithUTF8String:name];
		id<MTLFunction> fn = [library_ newFunctionWithName:ns_name];
		if (fn == nil) {
			std::fprintf(stderr, "MetalVisionBackend: kernel '%s' not found\n", name);
			return nil;
		}
		NSError *nserr = nil;
		id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&nserr];
		[fn release];
		if (pso == nil)
			std::fprintf(stderr, "MetalVisionBackend: PSO '%s' failed: %s\n", name,
				     nserr != nil ? [[nserr localizedDescription] UTF8String] : "unknown error");
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char                  *name;
			id<MTLComputePipelineState> Psos::*slot;
		};
		const Spec specs[] = {
			{"vision_gemm_f16", &Psos::gemm},
			{"vision_layernorm", &Psos::layernorm},
			{"vision_rmsnorm", &Psos::rmsnorm},
			{"vision_qkv_rmsnorm_f32", &Psos::qkv_rmsnorm},
			{"vision_rope_2d", &Psos::rope},
			{"vision_flash_attn_bidir", &Psos::attn},
			{"vision_gelu_tanh", &Psos::gelu_tanh},
			{"vision_gelu_exact", &Psos::gelu_exact},
			{"vision_swiglu", &Psos::swiglu},
			{"vision_geglu_tanh", &Psos::geglu_tanh},
			{"vision_clamp_f32", &Psos::clamp},
			{"vision_standardize_f32", &Psos::standardize},
			{"vision_cls_append", &Psos::cls_append},
			{"vision_cls_drop", &Psos::cls_drop},
			{"vision_add_residual", &Psos::add},
			{"vision_avg_pool_2d", &Psos::pool},
			{"vision_spatial_unfold", &Psos::unfold},
			{"vision_pixel_shuffle_2d", &Psos::pixel_shuffle},
		};
		for (const Spec &s : specs) {
			psos_.*(s.slot) = make_pso(s.name);
			if (psos_.*(s.slot) == nil)
				return -EINVAL;
		}
		return 0;
	}

	void shutdown()
	{
		@autoreleasepool {
			id<MTLComputePipelineState> *all[] = {
				&psos_.gemm,        &psos_.layernorm,  &psos_.rmsnorm,
				&psos_.qkv_rmsnorm, &psos_.rope,       &psos_.attn,
				&psos_.gelu_tanh,   &psos_.gelu_exact, &psos_.swiglu,
				&psos_.geglu_tanh,  &psos_.clamp,      &psos_.standardize,
				&psos_.cls_append,  &psos_.cls_drop,   &psos_.add,
				&psos_.pool,        &psos_.unfold,     &psos_.pixel_shuffle};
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
	/* Weight upload                                                     */
	/* ---------------------------------------------------------------- */

	id<MTLBuffer> new_shared(size_t bytes)
	{
		return [device_ newBufferWithLength:static_cast<NSUInteger>(std::max<size_t>(bytes, 16u))
					    options:MTLResourceStorageModeShared];
	}

	int up_vec(const std::vector<float> &v, DevVec &out)
	{
		if (v.empty())
			return 0;
		out.buf = [device_ newBufferWithBytes:v.data()
					       length:static_cast<NSUInteger>(v.size() * sizeof(float))
					      options:MTLResourceStorageModeShared];
		if (out.buf == nil)
			return -ENOMEM;
		weight_bytes_ += v.size() * sizeof(float);
		return 0;
	}

	/* FP32 [rows, cols] -> FP16 device matrix; rows is derived from v.size() / cols. */
	int up_mat(const std::vector<float> &v, uint32_t cols, DevMat &out)
	{
		if (v.empty())
			return 0;
		if (cols == 0u || v.size() % cols != 0u)
			return -EINVAL;
		id<MTLBuffer> b = new_shared(v.size() * sizeof(_Float16));
		if (b == nil)
			return -ENOMEM;
		_Float16 *dst = static_cast<_Float16 *>([b contents]);
		for (size_t i = 0u; i < v.size(); i++)
			dst[i] = static_cast<_Float16>(v[i]);
		out.buf  = b;
		out.rows = static_cast<uint32_t>(v.size() / cols);
		out.cols = cols;
		weight_bytes_ += v.size() * sizeof(_Float16);
		return 0;
	}

	int up_merger(const VisionMergerWeights &m, DevMerger &out)
	{
		out.postshuffle = m.postshuffle_norm;
		out.in_dim      = m.in_dim;
		out.mid_dim     = m.mid_dim;
		if (m.mid_dim == 0u || m.in_dim == 0u || m.fc2_w.size() % m.mid_dim != 0u)
			return -EINVAL;
		out.out_dim = static_cast<uint32_t>(m.fc2_w.size() / m.mid_dim);
		int rc = up_vec(m.norm_w, out.norm_w);
		if (rc == 0) rc = up_vec(m.norm_b, out.norm_b);
		if (rc == 0) rc = up_vec(m.fc1_b, out.fc1_b);
		if (rc == 0) rc = up_vec(m.fc2_b, out.fc2_b);
		if (rc == 0) rc = up_mat(m.fc1_w, m.in_dim, out.fc1);
		if (rc == 0) rc = up_mat(m.fc2_w, m.mid_dim, out.fc2);
		if (rc == 0 && (out.fc1.rows != m.mid_dim || out.fc2.rows != out.out_dim))
			rc = -EINVAL;
		return rc;
	}

	int upload_weights(const VisionMaterializedWeights &w)
	{
		const uint32_t D  = w.cfg.hidden_size;
		const uint32_t I  = w.cfg.intermediate_size;
		const uint32_t pd = w.cfg.patch_input_dim();
		int rc = up_mat(w.patch_w, pd, patch_w_);
		if (rc == 0) rc = up_vec(w.patch_b, patch_b_);
		if (rc == 0)
			rc = up_vec(w.class_embed_w, class_embed_);
		if (rc == 0) rc = up_vec(w.pre_ln_w, pre_ln_w_);
		if (rc == 0) rc = up_vec(w.pre_ln_b, pre_ln_b_);
		if (rc == 0 && (patch_w_.rows != D))
			rc = -EINVAL;
		blocks_.resize(w.blocks.size());
		for (size_t l = 0u; rc == 0 && l < w.blocks.size(); l++) {
			const VisionBlockWeights &s = w.blocks[l];
			DevBlock                 &d = blocks_[l];
			rc = up_vec(s.ln1_w, d.ln1_w);
			if (rc == 0) rc = up_vec(s.ln1_b, d.ln1_b);
			if (rc == 0)
				rc = up_vec(s.post_attn_ln_w, d.post_attn_ln_w);
			if (rc == 0) rc = up_vec(s.qkv_b, d.qkv_b);
			if (rc == 0)
				rc = up_vec(s.q_norm_w, d.q_norm_w);
			if (rc == 0)
				rc = up_vec(s.k_norm_w, d.k_norm_w);
			if (rc == 0) rc = up_vec(s.attn_out_b, d.attn_out_b);
			if (rc == 0) rc = up_vec(s.ln2_w, d.ln2_w);
			if (rc == 0) rc = up_vec(s.ln2_b, d.ln2_b);
			if (rc == 0)
				rc = up_vec(s.post_ffn_ln_w, d.post_ffn_ln_w);
			if (rc == 0) rc = up_vec(s.mlp_fc1_b, d.fc1_b);
			if (rc == 0) rc = up_vec(s.mlp_gate_b, d.gate_b);
			if (rc == 0) rc = up_vec(s.mlp_up_b, d.up_b);
			if (rc == 0) rc = up_vec(s.mlp_fc2_b, d.fc2_b);
			if (rc == 0) rc = up_mat(s.qkv_w, D, d.qkv);
			if (rc == 0) rc = up_mat(s.attn_out_w, D, d.attn_out);
			if (rc == 0) rc = up_mat(s.mlp_fc1_w, D, d.fc1);
			if (rc == 0) rc = up_mat(s.mlp_gate_w, D, d.gate);
			if (rc == 0) rc = up_mat(s.mlp_up_w, D, d.up);
			if (rc == 0) rc = up_mat(s.mlp_fc2_w, I, d.fc2);
			d.clip_q = s.clip_q;
			d.clip_k = s.clip_k;
			d.clip_v = s.clip_v;
			d.clip_o = s.clip_o;
			d.clip_gate = s.clip_gate;
			d.clip_up = s.clip_up;
			d.clip_down = s.clip_down;
			if (rc == 0 && (d.qkv.rows != 3u * D || d.attn_out.rows != D || d.fc2.rows != D))
				rc = -EINVAL;
		}
		if (rc == 0) rc = up_vec(w.post_ln_w, post_ln_w_);
		if (rc == 0) rc = up_vec(w.post_ln_b, post_ln_b_);
		if (rc == 0 && w.cfg.projector_kind != VisionProjectorKind::SigLipAvgPoolRms &&
		    w.cfg.projector_kind != VisionProjectorKind::Gemma4PoolRmsProj)
			rc = up_merger(w.merger, merger_);
		mergers_ds_.resize(w.deepstack_mergers.size());
		for (size_t i = 0u; rc == 0 && i < w.deepstack_mergers.size(); i++)
			rc = up_merger(w.deepstack_mergers[i], mergers_ds_[i]);
		if (rc == 0) rc = up_mat(w.pixtral_patch_merger_w, D * w.cfg.spatial_merge_size * w.cfg.spatial_merge_size,
					 pixtral_patch_merger_);
		if (rc == 0) rc = up_vec(w.soft_emb_norm_w, soft_emb_norm_);
		if (rc == 0)
			rc = up_vec(w.std_bias_w, std_bias_);
		if (rc == 0)
			rc = up_vec(w.std_scale_w, std_scale_);
		if (rc == 0) rc = up_mat(w.input_proj_w, D, input_proj_);
		if (rc == 0 && !w.llama4_proj_w.empty()) {
			if (merger_.out_dim == 0u ||
			    w.llama4_proj_w.size() !=
			            static_cast<size_t>(w.cfg.out_hidden_size) * merger_.out_dim)
				rc = -EINVAL;
			else
				rc = up_mat(w.llama4_proj_w, merger_.out_dim, llama4_proj_);
		}
		return rc;
	}

	static void release_vec(DevVec &v) { release_buf(v.buf); }
	static void release_mat(DevMat &m)
	{
		release_buf(m.buf);
		m.rows = 0u;
		m.cols = 0u;
	}
	static void release_merger(DevMerger &m)
	{
		release_vec(m.norm_w);
		release_vec(m.norm_b);
		release_vec(m.fc1_b);
		release_vec(m.fc2_b);
		release_mat(m.fc1);
		release_mat(m.fc2);
	}

	void release_weights()
	{
		@autoreleasepool {
			release_mat(patch_w_);
			release_vec(patch_b_);
			release_vec(class_embed_);
			release_vec(pre_ln_w_);
			release_vec(pre_ln_b_);
			for (DevBlock &b : blocks_) {
				DevVec *vecs[] = {&b.ln1_w,         &b.ln1_b,    &b.post_attn_ln_w,
				                  &b.qkv_b,         &b.q_norm_w, &b.k_norm_w,
				                  &b.attn_out_b,    &b.ln2_w,    &b.ln2_b,
				                  &b.post_ffn_ln_w, &b.fc1_b,    &b.gate_b,
				                  &b.up_b,          &b.fc2_b};
				for (DevVec *v : vecs)
					release_vec(*v);
				DevMat *mats[] = {&b.qkv, &b.attn_out, &b.fc1, &b.gate, &b.up, &b.fc2};
				for (DevMat *m : mats)
					release_mat(*m);
			}
			blocks_.clear();
			release_vec(post_ln_w_);
			release_vec(post_ln_b_);
			release_merger(merger_);
			for (DevMerger &m : mergers_ds_)
				release_merger(m);
			mergers_ds_.clear();
			release_mat(pixtral_patch_merger_);
			release_vec(soft_emb_norm_);
			release_vec(std_bias_);
			release_vec(std_scale_);
			release_mat(input_proj_);
			release_mat(llama4_proj_);
			release_buf(rope_inv_buf_);
		}
	}

	void release_scratch()
	{
		@autoreleasepool {
			id<MTLBuffer> *bufs[] = {
				&scratch_.patches, &scratch_.x,    &scratch_.tmp,
				&scratch_.qkv,     &scratch_.ctx,  &scratch_.proj,
				&scratch_.h1,      &scratch_.h2,   &scratch_.clamp_tmp,
				&scratch_.pos,     &scratch_.hidx, &scratch_.widx};
			for (auto *b : bufs)
				release_buf(*b);
			scratch_.cap_n  = 0u;
			scratch_.cap_pd = 0u;
		}
	}

	/* inv_freq[half_hd] mirroring build_rope_tables() in vision_cpu.cpp (double-precision pow). */
	int build_rope_inv_freq()
	{
		if (cfg_.arch == VisionArch::SigLip)
			return 0;
		const size_t hd   = cfg_.head_dim();
		const size_t half = hd / 2u;
		const size_t q    = half / 2u;
		if (half == 0u || hd % 4u != 0u)
			return 0;
		std::vector<float> inv(half);
		if (cfg_.arch == VisionArch::Pixtral) {
			for (size_t i = 0u; i < q; i++) {
				inv[i]     = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta),
									 -static_cast<double>(2u * (2u * i)) / static_cast<double>(hd)));
				inv[q + i] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta),
									 -static_cast<double>(2u * (2u * i + 1u)) / static_cast<double>(hd)));
			}
		} else {
			for (size_t i = 0u; i < q; i++) {
				const float f = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_theta),
									    -static_cast<double>(2u * i) / static_cast<double>(half)));
				inv[i]     = f;
				inv[q + i] = f;
			}
		}
		@autoreleasepool {
			rope_inv_buf_ = [device_ newBufferWithBytes:inv.data()
							     length:static_cast<NSUInteger>(inv.size() * sizeof(float))
							    options:MTLResourceStorageModeShared];
		}
		if (rope_inv_buf_ == nil)
			return -ENOMEM;
		weight_bytes_ += inv.size() * sizeof(float);
		return 0;
	}

	/* ---------------------------------------------------------------- */
	/* Command-buffer chunking                                           */
	/* ---------------------------------------------------------------- */

	class Cmd {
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

		/* Submit the work encoded so far; the next begin() opens a fresh command buffer. */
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
					std::fprintf(stderr, "MetalVisionBackend: command buffer failed (status=%lu): %s\n",
						     static_cast<unsigned long>([cb status]),
						     e != nil ? [[e localizedDescription] UTF8String] : "unknown error");
					rc = -EIO;
				}
			}
			cbs_.clear();
			return rc;
		}

	private:
		id<MTLCommandQueue>              queue_ = nil;
		id<MTLCommandBuffer>             cur_   = nil;
		id<MTLComputeCommandEncoder>     enc_   = nil;
		std::vector<id<MTLCommandBuffer>> cbs_;
	};

	/* Transient per-encode buffers (projector stage, DeepStack outputs). */
	class Frame {
	public:
		explicit Frame(MetalVisionBackend *b) : b_(b) {}
		~Frame()
		{
			for (id<MTLBuffer> &x : bufs_)
				release_buf(x);
		}
		Frame(const Frame &)            = delete;
		Frame &operator=(const Frame &) = delete;

		id<MTLBuffer> alloc(size_t bytes)
		{
			id<MTLBuffer> x = b_->new_shared(bytes);
			if (x != nil)
				bufs_.push_back(x);
			return x;
		}

	private:
		MetalVisionBackend       *b_;
		std::vector<id<MTLBuffer>> bufs_;
	};

	/* ---------------------------------------------------------------- */
	/* Kernel dispatch helpers                                           */
	/* ---------------------------------------------------------------- */

	static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, uint64_t count)
	{
		if (count == 0u)
			return;
		NSUInteger tg = std::min<NSUInteger>(256u, [pso maxTotalThreadsPerThreadgroup]);
		tg            = std::max<NSUInteger>(1u, std::min<NSUInteger>(tg, static_cast<NSUInteger>(count)));
		[enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(count), 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	id<MTLBuffer> or_dummy(const DevVec &v) const { return v.buf != nil ? v.buf : dummy_; }

	void clamp_mat(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src, id<MTLBuffer> dst,
	               uint32_t rows, uint32_t cols, uint32_t src_stride, uint32_t src_col_off,
	               uint32_t dst_stride, uint32_t dst_col_off, float lo, float hi) const
	{
		const uint32_t flags =
			(std::isfinite(lo) ? 1u : 0u) | (std::isfinite(hi) ? 2u : 0u);
		if (flags == 0u)
			return;
		VisionClampParams cp{rows,
		                     cols,
		                     src_stride,
		                     src_col_off,
		                     dst_stride,
		                     dst_col_off,
		                     std::isfinite(lo) ? lo : 0.0f,
		                     std::isfinite(hi) ? hi : 0.0f,
		                     flags,
		                     0u,
		                     0u,
		                     0u};
		[enc setComputePipelineState:psos_.clamp];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&cp length:sizeof(cp) atIndex:2];
		dispatch_1d(enc, psos_.clamp, static_cast<uint64_t>(rows) * cols);
	}

	/* C[M, out_rows] = A[M, in_cols] x W^T (+ bias), with optional dst row stride / column offset. */
	void gemm_slice(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, id<MTLBuffer> W_buf,
	                NSUInteger w_off, uint32_t out_rows, uint32_t in_cols,
	                id<MTLBuffer> bias_buf, NSUInteger bias_off, bool has_bias, id<MTLBuffer> C,
	                uint32_t M, uint32_t dst_stride, uint32_t dst_col_off) const
	{
		VisionGemmParams p{M,          out_rows,    in_cols, has_bias ? 1u : 0u,
		                   dst_stride, dst_col_off, 0u,      0u};
		[enc setComputePipelineState:psos_.gemm];
		[enc setBuffer:A offset:0 atIndex:0];
		[enc setBuffer:W_buf offset:w_off atIndex:1];
		[enc setBuffer:bias_buf offset:bias_off atIndex:2];
		[enc setBuffer:C offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_rows + 31u) / 32u, (M + 31u) / 32u, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/* C[M, W.rows] = A[M, W.cols] x W^T (+ bias) */
	void gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, const DevMat &W,
	          const DevVec &bias, id<MTLBuffer> C, uint32_t M) const
	{
		gemm_slice(enc, A, W.buf, 0u, W.rows, W.cols, or_dummy(bias), 0u, bias.buf != nil,
		           C, M, 0u, 0u);
	}

	void gemm_clipped_slice(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A,
	                        id<MTLBuffer> W_buf, NSUInteger w_off, uint32_t out_rows,
	                        uint32_t in_cols, id<MTLBuffer> bias_buf, NSUInteger bias_off,
	                        bool has_bias, id<MTLBuffer> C, uint32_t M,
	                        const VisionClipBounds &clip, bool use_clip, uint32_t dst_stride,
	                        uint32_t dst_col_off) const
	{
		id<MTLBuffer> in_buf = A;
		if (use_clip && clip.has_in()) {
			clamp_mat(enc, A, scratch_.clamp_tmp, M, in_cols, 0u, 0u, 0u, 0u,
			          clip.in_min, clip.in_max);
			in_buf = scratch_.clamp_tmp;
		}
		gemm_slice(enc, in_buf, W_buf, w_off, out_rows, in_cols, bias_buf, bias_off,
		           has_bias, C, M, dst_stride, dst_col_off);
		if (use_clip && clip.has_out()) {
			clamp_mat(enc, C, C, M, out_rows, dst_stride, dst_col_off, dst_stride,
			          dst_col_off, clip.out_min, clip.out_max);
		}
	}

	void gemm_clipped(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, const DevMat &W,
	                  const DevVec &bias, id<MTLBuffer> C, uint32_t M,
	                  const VisionClipBounds &clip, bool use_clip) const
	{
		gemm_clipped_slice(enc, A, W.buf, 0u, W.rows, W.cols, or_dummy(bias), 0u,
		                   bias.buf != nil, C, M, clip, use_clip, 0u, 0u);
	}

	void layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const DevVec &w, const DevVec &b,
		       id<MTLBuffer> out, uint32_t rows, uint32_t dim) const
	{
		VisionNormParams p{};
		p.rows       = rows;
		p.dim        = dim;
		p.eps        = cfg_.norm_eps;
		p.has_weight = w.buf != nil ? 1u : 0u;
		p.has_bias   = b.buf != nil ? 1u : 0u;
		[enc setComputePipelineState:psos_.layernorm];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:or_dummy(w) offset:0 atIndex:1];
		[enc setBuffer:or_dummy(b) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const DevVec &w, id<MTLBuffer> out,
		     uint32_t rows, uint32_t dim, bool add_one) const
	{
		VisionNormParams p{};
		p.rows       = rows;
		p.dim        = dim;
		p.eps        = cfg_.norm_eps;
		p.has_weight = w.buf != nil ? 1u : 0u;
		p.add_one    = add_one ? 1u : 0u;
		[enc setComputePipelineState:psos_.rmsnorm];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:or_dummy(w) offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(rows, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	/* ViT block / pre / post norm: LayerNorm or RMSNorm per cfg. */
	void apply_norm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, const DevVec &w, const DevVec &b,
			id<MTLBuffer> out, uint32_t rows, uint32_t dim) const
	{
		if (cfg_.norm_kind == VisionNormKind::RmsNorm)
			rmsnorm(enc, x, w, out, rows, dim, false);
		else
			layernorm(enc, x, w, b, out, rows, dim);
	}

	void elt1(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso, id<MTLBuffer> x,
		  uint64_t n) const
	{
		VisionEltParams p{static_cast<uint32_t>(n), 0u, 0u, 0u};
		[enc setComputePipelineState:pso];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		dispatch_1d(enc, pso, n);
	}

	void add_residual(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x, id<MTLBuffer> y, uint64_t n) const
	{
		VisionEltParams p{static_cast<uint32_t>(n), 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.add];
		[enc setBuffer:x offset:0 atIndex:0];
		[enc setBuffer:y offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, psos_.add, n);
	}

	/* fc1 -> exact GELU -> fc2 on [n, m.in_dim] rows; returns a Frame-owned [n, m.out_dim] buffer. */
	id<MTLBuffer> run_mlp_gelu(id<MTLComputeCommandEncoder> enc, Frame &fr, const DevMerger &m,
				   id<MTLBuffer> in, uint32_t n) const
	{
		id<MTLBuffer> mid = fr.alloc(static_cast<size_t>(n) * m.mid_dim * sizeof(float));
		id<MTLBuffer> out = fr.alloc(static_cast<size_t>(n) * m.out_dim * sizeof(float));
		if (mid == nil || out == nil)
			return nil;
		gemm(enc, in, m.fc1, m.fc1_b, mid, n);
		elt1(enc, psos_.gelu_exact, mid, static_cast<uint64_t>(n) * m.mid_dim);
		gemm(enc, mid, m.fc2, m.fc2_b, out, n);
		return out;
	}

	/* x [N, D] in spatial-merge block order -> Frame-owned [N / m^2, out_dim]. */
	id<MTLBuffer> run_qwen_merger(id<MTLComputeCommandEncoder> enc, Frame &fr, const DevMerger &m,
				      id<MTLBuffer> x, id<MTLBuffer> normed, uint32_t N) const
	{
		const uint32_t D  = cfg_.hidden_size;
		const uint32_t mm = cfg_.spatial_merge_size * cfg_.spatial_merge_size;
		if (m.postshuffle)
			layernorm(enc, x, m.norm_w, m.norm_b, normed, N / mm, mm * D);
		else
			layernorm(enc, x, m.norm_w, m.norm_b, normed, N, D);
		return run_mlp_gelu(enc, fr, m, normed, N / mm);
	}

	int ensure_scratch(size_t N_enc, size_t patch_dim)
	{
		if (scratch_.cap_n >= N_enc && scratch_.cap_pd >= patch_dim)
			return 0;
		release_scratch();
		const size_t D = cfg_.hidden_size;
		const size_t I = cfg_.intermediate_size;
		const bool gated = (cfg_.act_kind == VisionActKind::SiluGated ||
		                    cfg_.act_kind == VisionActKind::GeluTanhGated);
		scratch_.patches = new_shared(N_enc * patch_dim * sizeof(float));
		scratch_.x = new_shared(N_enc * D * sizeof(float));
		scratch_.tmp = new_shared(N_enc * D * sizeof(float));
		scratch_.qkv = new_shared(N_enc * 3u * D * sizeof(float));
		scratch_.ctx = new_shared(N_enc * D * sizeof(float));
		scratch_.proj = new_shared(N_enc * D * sizeof(float));
		scratch_.h1 = new_shared(N_enc * I * sizeof(float));
		scratch_.h2 = gated ? new_shared(N_enc * I * sizeof(float)) : nil;
		scratch_.clamp_tmp = cfg_.use_clipped_linears
		                             ? new_shared(N_enc * std::max(D, I) * sizeof(float))
		                             : nil;
		scratch_.pos = (cfg_.pos_embed_kind != VisionPosEmbedKind::None)
		                       ? new_shared(N_enc * D * sizeof(float))
		                       : nil;
		scratch_.hidx = new_shared(N_enc * sizeof(uint32_t));
		scratch_.widx = new_shared(N_enc * sizeof(uint32_t));
		const bool ok = scratch_.patches && scratch_.x && scratch_.tmp && scratch_.qkv &&
		                scratch_.ctx && scratch_.proj && scratch_.h1 && scratch_.hidx &&
		                scratch_.widx && (!gated || scratch_.h2) &&
		                (!cfg_.use_clipped_linears || scratch_.clamp_tmp) &&
		                (cfg_.pos_embed_kind == VisionPosEmbedKind::None || scratch_.pos);
		if (!ok) {
			release_scratch();
			return -ENOMEM;
		}
		scratch_.cap_n = N_enc;
		scratch_.cap_pd = patch_dim;
		return 0;
	}

	/* ---------------------------------------------------------------- */
	/* Forward pass                                                      */
	/* ---------------------------------------------------------------- */

	int encode_impl(const PreprocessedImage &img, VisionOutput &out, std::string *err)
	{
		const VisionConfig       &cfg = cfg_;
		const VisionGridGeometry &g   = img.geom;
		const size_t D = cfg.hidden_size;
		const size_t gt = std::max<uint32_t>(g.grid_t, 1u);
		const size_t N_patch = gt * g.grid_h * g.grid_w;
		const size_t patch_seg = static_cast<size_t>(g.grid_h) * g.grid_w;
		const size_t seg_len = patch_seg + (cfg.has_cls_token_end ? 1u : 0u);
		const size_t N_enc = gt * seg_len;
		if (N_patch == 0u || img.patch_dim != cfg.patch_input_dim() ||
		    img.patches.size() != N_patch * img.patch_dim) {
			set_err(err, "preprocessed image does not match vision config");
			return -EINVAL;
		}
		if (N_enc * std::max<size_t>(3u * D, cfg.intermediate_size) > 0xFFFFFFFFull) {
			set_err(err, "vision grid too large for Metal kernels");
			return -EINVAL;
		}
		const uint32_t m =
			(cfg.projector_kind == VisionProjectorKind::QwenSpatialMerger ||
		         cfg.projector_kind == VisionProjectorKind::Llama4PixelShuffleProj ||
		         (cfg.projector_kind == VisionProjectorKind::PixtralMergerMlp &&
		          cfg.has_spatial_patch_merger))
				? std::max<uint32_t>(cfg.spatial_merge_size, 1u)
				: 1u;
		if (g.grid_h % m != 0u || g.grid_w % m != 0u) {
			set_err(err, "patch grid is not divisible by spatial_merge_size");
			return -EINVAL;
		}
		if (cfg.has_cls_token_end && class_embed_.buf == nil) {
			set_err(err, "missing class_embed weight");
			return -EINVAL;
		}
		const bool use_rope = (cfg.arch != VisionArch::SigLip);
		std::vector<uint32_t> hi, wi;
		if (use_rope) {
			vision_compute_2d_rope_coords(cfg, g, hi, wi);
			if (hi.size() != N_enc || cfg.head_dim() % 4u != 0u ||
			    rope_inv_buf_ == nil) {
				set_err(err, "unsupported head_dim for 2D vision RoPE");
				return -EINVAL;
			}
		}
		std::vector<float> pos;
		if (cfg.pos_embed_kind != VisionPosEmbedKind::None) {
			const int prc = vision_compute_pos_embed_for_grid(cfg, pos_embed_host_, g, pos);
			if (prc != 0 || pos.size() != N_enc * D) {
				set_err(err, "failed to compute position embeddings for grid");
				return prc != 0 ? prc : -EINVAL;
			}
		}
		/* Projector geometry checks (identical to the CPU reference). */
		uint32_t pool_k = 1u;
		switch (cfg.projector_kind) {
		case VisionProjectorKind::QwenSpatialMerger:
			if (merger_.in_dim != static_cast<size_t>(m) * m * D) {
				set_err(err, "merger fc1 input width mismatch");
				return -EINVAL;
			}
			break;
		case VisionProjectorKind::PixtralMergerMlp:
			if (merger_.in_dim != D) {
				set_err(err, "projector fc1 input width mismatch");
				return -EINVAL;
			}
			break;
		case VisionProjectorKind::SigLipAvgPoolRms:
			if (cfg.mm_tokens_per_image != 0u) {
				const uint32_t side_out = isqrt_u32(cfg.mm_tokens_per_image);
				if (side_out == 0u || g.grid_h % side_out != 0u || g.grid_w % side_out != 0u ||
				    g.grid_h / side_out != g.grid_w / side_out) {
					set_err(err, "patch grid incompatible with mm_tokens_per_image avg-pool");
					return -EINVAL;
				}
				pool_k = g.grid_h / side_out;
			}
			break;
		case VisionProjectorKind::Mlp2LayerGelu:
			if (merger_.in_dim != D) {
				set_err(err, "projector fc1 input width mismatch");
				return -EINVAL;
			}
			break;
		case VisionProjectorKind::Gemma4PoolRmsProj:
			pool_k =
				std::max<uint32_t>(cfg.pooling_kernel_size ? cfg.pooling_kernel_size
			                                                   : cfg.spatial_merge_size,
			                           1u);
			if (g.grid_h % pool_k != 0u || g.grid_w % pool_k != 0u) {
				set_err(err,
				        "Gemma 4 patch grid not divisible by pooling_kernel_size");
				return -EINVAL;
			}
			break;
		case VisionProjectorKind::Llama4PixelShuffleProj:
			if (merger_.in_dim != static_cast<size_t>(m) * m * D ||
			    llama4_proj_.buf == nil) {
				set_err(err, "Llama 4 adapter fc1 input width mismatch");
				return -EINVAL;
			}
			break;
		}

		int rc = ensure_scratch(N_enc, img.patch_dim);
		if (rc != 0) {
			set_err(err, "failed to allocate Metal vision scratch buffers");
			return rc;
		}
		std::memcpy([scratch_.patches contents], img.patches.data(), img.patches.size() * sizeof(float));
		if (!pos.empty())
			std::memcpy([scratch_.pos contents], pos.data(), pos.size() * sizeof(float));
		if (use_rope) {
			std::memcpy([scratch_.hidx contents], hi.data(), N_enc * sizeof(uint32_t));
			std::memcpy([scratch_.widx contents], wi.data(), N_enc * sizeof(uint32_t));
		}

		const uint32_t n_patch32 = static_cast<uint32_t>(N_patch);
		const uint32_t n_enc32 = static_cast<uint32_t>(N_enc);
		const uint32_t D32 = static_cast<uint32_t>(D);
		const uint32_t I32 = cfg.intermediate_size;
		const uint32_t heads = cfg.num_heads;
		const uint32_t hd = cfg.head_dim();
		const bool gated = (cfg.act_kind == VisionActKind::SiluGated ||
		                    cfg.act_kind == VisionActKind::GeluTanhGated);
		const bool use_clip = cfg.use_clipped_linears;

		Frame frame(this);
		Cmd   cmd(queue_);
		id<MTLComputeCommandEncoder> enc = cmd.begin();
		if (enc == nil)
			return -ENOMEM;

		id<MTLBuffer> X = scratch_.x;
		id<MTLBuffer> T = scratch_.tmp;

		/* Patch embedding (+ per-tile trailing CLS token) + positions (+ pre-norm) */
		gemm(enc, scratch_.patches, patch_w_, patch_b_, X, n_patch32);
		if (cfg.has_cls_token_end) {
			VisionClsParams cp{static_cast<uint32_t>(gt),
			                   static_cast<uint32_t>(patch_seg), D32, 0u};
			[enc setComputePipelineState:psos_.cls_append];
			[enc setBuffer:X offset:0 atIndex:0];
			[enc setBuffer:class_embed_.buf offset:0 atIndex:1];
			[enc setBuffer:T offset:0 atIndex:2];
			[enc setBytes:&cp length:sizeof(cp) atIndex:3];
			dispatch_1d(enc, psos_.cls_append, N_enc * D);
			std::swap(X, T);
		}
		if (cfg.pos_embed_kind != VisionPosEmbedKind::None)
			add_residual(enc, X, scratch_.pos, N_enc * D);
		if (cfg.has_pre_norm) {
			apply_norm(enc, X, pre_ln_w_, pre_ln_b_, T, n_enc32, D32);
			std::swap(X, T);
		}

		std::vector<std::pair<uint32_t, id<MTLBuffer>>> deepstack; /* (merger index, Frame-owned buffer) */
		const uint32_t mm = cfg.spatial_merge_size * cfg.spatial_merge_size;

		/* HF hidden_states[vision_feature_layer]: index 0 is the embeddings, depth the last block. */
		uint32_t effective_depth = cfg.depth;
		if (cfg.vision_feature_layer < -1) {
			const int64_t e = static_cast<int64_t>(cfg.depth) + 1 + cfg.vision_feature_layer;
			effective_depth = static_cast<uint32_t>(std::clamp<int64_t>(e, 1, cfg.depth));
		} else if (cfg.vision_feature_layer >= 1) {
			effective_depth = std::min<uint32_t>(cfg.depth, static_cast<uint32_t>(cfg.vision_feature_layer));
		}

		const uint32_t rope_mode = (cfg.arch == VisionArch::Gemma4)
		                                   ? 1u
		                                   : ((cfg.arch == VisionArch::Llama4) ? 2u : 0u);
		const float attn_scale = (cfg.attn_scale_override > 0.0f)
		                                 ? cfg.attn_scale_override
		                                 : (1.0f / std::sqrt(static_cast<float>(hd)));

		for (uint32_t L = 0u; L < effective_depth; L++) {
			const DevBlock &b = blocks_[L];
			enc = cmd.begin();
			if (enc == nil)
				return -ENOMEM;

			apply_norm(enc, X, b.ln1_w, b.ln1_b, T, n_enc32, D32);
			if (use_clip &&
			    (b.clip_q.has_in() || b.clip_q.has_out() || b.clip_k.has_in() ||
			     b.clip_k.has_out() || b.clip_v.has_in() || b.clip_v.has_out())) {
				const VisionClipBounds *clips[3] = {&b.clip_q, &b.clip_k,
				                                    &b.clip_v};
				for (uint32_t p = 0u; p < 3u; p++) {
					const NSUInteger w_off = static_cast<NSUInteger>(p) * D *
					                         D * sizeof(_Float16);
					const bool hb = (b.qkv_b.buf != nil);
					const NSUInteger b_off =
						hb ? static_cast<NSUInteger>(p) * D * sizeof(float)
						   : 0u;
					gemm_clipped_slice(enc, T, b.qkv.buf, w_off, D32, D32,
					                   or_dummy(b.qkv_b), b_off, hb,
					                   scratch_.qkv, n_enc32, *clips[p], true,
					                   3u * D32, p * D32);
				}
			} else {
				gemm(enc, T, b.qkv, b.qkv_b, scratch_.qkv, n_enc32);
			}
			if (cfg.has_qk_norm || cfg.has_v_norm_weightless) {
				VisionQkvRmsNormParams qp{};
				qp.n_tokens = n_enc32;
				qp.hidden = D32;
				qp.n_heads = heads;
				qp.head_dim = hd;
				qp.eps = cfg.norm_eps;
				qp.has_q_norm = (b.q_norm_w.buf != nil) ? 1u : 0u;
				qp.has_k_norm = (b.k_norm_w.buf != nil) ? 1u : 0u;
				qp.v_weightless = cfg.has_v_norm_weightless ? 1u : 0u;
				[enc setComputePipelineState:psos_.qkv_rmsnorm];
				[enc setBuffer:scratch_.qkv offset:0 atIndex:0];
				[enc setBuffer:or_dummy(b.q_norm_w) offset:0 atIndex:1];
				[enc setBuffer:or_dummy(b.k_norm_w) offset:0 atIndex:2];
				[enc setBytes:&qp length:sizeof(qp) atIndex:3];
				[enc dispatchThreadgroups:MTLSizeMake(n_enc32, heads, 3u)
					threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
			}
			if (use_rope) {
				VisionRopeParams rp{n_enc32, D32, heads, hd, rope_mode, 0u, 0u, 0u};
				[enc setComputePipelineState:psos_.rope];
				[enc setBuffer:scratch_.qkv offset:0 atIndex:0];
				[enc setBuffer:scratch_.hidx offset:0 atIndex:1];
				[enc setBuffer:scratch_.widx offset:0 atIndex:2];
				[enc setBuffer:rope_inv_buf_ offset:0 atIndex:3];
				[enc setBytes:&rp length:sizeof(rp) atIndex:4];
				dispatch_1d(enc, psos_.rope,
				            static_cast<uint64_t>(N_enc) * 2u * heads * (hd / 2u));
			}
			{
				VisionAttnParams ap{};
				ap.n_tokens = n_enc32;
				ap.seg_len  = static_cast<uint32_t>(seg_len);
				ap.hidden   = D32;
				ap.n_heads  = heads;
				ap.head_dim = hd;
				ap.scale = attn_scale;
				const uint32_t tiles_per_seg = (ap.seg_len + 15u) / 16u;
				[enc setComputePipelineState:psos_.attn];
				[enc setBuffer:scratch_.qkv offset:0 atIndex:0];
				[enc setBuffer:scratch_.ctx offset:0 atIndex:1];
				[enc setBytes:&ap length:sizeof(ap) atIndex:2];
				[enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(gt) *
				                                              tiles_per_seg,
				                                      heads, 1u)
					threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
			}
			gemm_clipped(enc, scratch_.ctx, b.attn_out, b.attn_out_b, scratch_.proj,
			             n_enc32, b.clip_o, use_clip);
			if (cfg.has_4_norms) {
				apply_norm(enc, scratch_.proj, b.post_attn_ln_w, DevVec{}, T,
				           n_enc32, D32);
				add_residual(enc, X, T, N_enc * D);
			} else {
				add_residual(enc, X, scratch_.proj, N_enc * D);
			}

			apply_norm(enc, X, b.ln2_w, b.ln2_b, T, n_enc32, D32);
			if (gated) {
				gemm_clipped(enc, T, b.gate, b.gate_b, scratch_.h1, n_enc32,
				             b.clip_gate, use_clip);
				gemm_clipped(enc, T, b.up, b.up_b, scratch_.h2, n_enc32, b.clip_up,
				             use_clip);
				id<MTLComputePipelineState> act_pso =
					(cfg.act_kind == VisionActKind::GeluTanhGated)
						? psos_.geglu_tanh
						: psos_.swiglu;
				VisionEltParams ep{static_cast<uint32_t>(N_enc * I32), 0u, 0u, 0u};
				[enc setComputePipelineState:act_pso];
				[enc setBuffer:scratch_.h1 offset:0 atIndex:0];
				[enc setBuffer:scratch_.h2 offset:0 atIndex:1];
				[enc setBuffer:scratch_.h1 offset:0 atIndex:2];
				[enc setBytes:&ep length:sizeof(ep) atIndex:3];
				dispatch_1d(enc, act_pso, N_enc * I32);
			} else {
				gemm(enc, T, b.fc1, b.fc1_b, scratch_.h1, n_enc32);
				elt1(enc,
				     cfg.act_kind == VisionActKind::GeluTanh ? psos_.gelu_tanh
				                                             : psos_.gelu_exact,
				     scratch_.h1, N_enc * I32);
			}
			gemm_clipped(enc, scratch_.h1, b.fc2, b.fc2_b, scratch_.proj, n_enc32,
			             b.clip_down, use_clip);
			if (cfg.has_4_norms) {
				apply_norm(enc, scratch_.proj, b.post_ffn_ln_w, DevVec{}, T,
				           n_enc32, D32);
				add_residual(enc, X, T, N_enc * D);
			} else {
				add_residual(enc, X, scratch_.proj, N_enc * D);
			}

			if (cfg.projector_kind == VisionProjectorKind::QwenSpatialMerger) {
				for (size_t di = 0u; di < cfg.deepstack_visual_indexes.size(); di++) {
					if (cfg.deepstack_visual_indexes[di] != L)
						continue;
					id<MTLBuffer> ds = run_qwen_merger(
						enc, frame, mergers_ds_[di], X, T, n_enc32);
					if (ds == nil)
						return -ENOMEM;
					deepstack.emplace_back(static_cast<uint32_t>(di), ds);
				}
			}

			if ((L + 1u) % kBlocksPerCommandBuffer == 0u && L + 1u < effective_depth)
				cmd.flush();
		}

		enc = cmd.begin();
		if (enc == nil)
			return -ENOMEM;
		if (cfg.has_post_norm) {
			apply_norm(enc, X, post_ln_w_, post_ln_b_, T, n_enc32, D32);
			std::swap(X, T);
		}
		if (cfg.has_cls_token_end) {
			VisionClsParams cp{static_cast<uint32_t>(gt),
			                   static_cast<uint32_t>(patch_seg), D32, 0u};
			[enc setComputePipelineState:psos_.cls_drop];
			[enc setBuffer:X offset:0 atIndex:0];
			[enc setBuffer:T offset:0 atIndex:1];
			[enc setBytes:&cp length:sizeof(cp) atIndex:2];
			dispatch_1d(enc, psos_.cls_drop, N_patch * D);
			std::swap(X, T);
		}

		const size_t N = N_patch;
		const size_t O = cfg.out_hidden_size;
		id<MTLBuffer> result = nil;
		size_t        n_out  = 0u;
		out.grid_t = static_cast<uint32_t>(gt);
		switch (cfg.projector_kind) {
		case VisionProjectorKind::QwenSpatialMerger:
			result = run_qwen_merger(enc, frame, merger_, X, T, n_patch32);
			n_out  = N / mm;
			out.grid_h = g.grid_h / m;
			out.grid_w = g.grid_w / m;
			break;
		case VisionProjectorKind::PixtralMergerMlp: {
			if (norm_present(merger_)) {
				rmsnorm(enc, X, merger_.norm_w, T, n_patch32, D32, false);
				std::swap(X, T);
			}
			size_t        Nm  = N;
			id<MTLBuffer> cur = X;
			if (cfg.has_spatial_patch_merger) {
				const size_t mmm = static_cast<size_t>(m) * m;
				Nm = gt * (g.grid_h / m) * (g.grid_w / m);
				id<MTLBuffer> gathered = frame.alloc(Nm * mmm * D * sizeof(float));
				cur                    = frame.alloc(Nm * D * sizeof(float));
				if (gathered == nil || cur == nil)
					return -ENOMEM;
				VisionUnfoldParams up{g.grid_t > 0u ? g.grid_t : 1u, g.grid_h, g.grid_w, m, D32, 0u, 0u, 0u};
				[enc setComputePipelineState:psos_.unfold];
				[enc setBuffer:X offset:0 atIndex:0];
				[enc setBuffer:gathered offset:0 atIndex:1];
				[enc setBytes:&up length:sizeof(up) atIndex:2];
				dispatch_1d(enc, psos_.unfold, Nm * mmm * D);
				gemm(enc, gathered, pixtral_patch_merger_, DevVec{}, cur, static_cast<uint32_t>(Nm));
			}
			result = run_mlp_gelu(enc, frame, merger_, cur, static_cast<uint32_t>(Nm));
			n_out  = Nm;
			out.grid_h = g.grid_h / m;
			out.grid_w = g.grid_w / m;
			break;
		}
		case VisionProjectorKind::SigLipAvgPoolRms: {
			const uint32_t oh = g.grid_h / pool_k;
			const uint32_t ow = g.grid_w / pool_k;
			const size_t   Np = gt * oh * ow;
			id<MTLBuffer> pooled = frame.alloc(Np * D * sizeof(float));
			id<MTLBuffer> normed = frame.alloc(Np * D * sizeof(float));
			result               = frame.alloc(Np * O * sizeof(float));
			if (pooled == nil || normed == nil || result == nil)
				return -ENOMEM;
			VisionPoolParams pp{g.grid_t > 0u ? g.grid_t : 1u,
			                    g.grid_h,
			                    g.grid_w,
			                    pool_k,
			                    D32,
			                    1.0f,
			                    0u,
			                    0u};
			[enc setComputePipelineState:psos_.pool];
			[enc setBuffer:X offset:0 atIndex:0];
			[enc setBuffer:pooled offset:0 atIndex:1];
			[enc setBytes:&pp length:sizeof(pp) atIndex:2];
			dispatch_1d(enc, psos_.pool, Np * D);
			rmsnorm(enc, pooled, soft_emb_norm_, normed, static_cast<uint32_t>(Np), D32,
				 !cfg.soft_emb_norm_offset_applied);
			gemm(enc, normed, input_proj_, DevVec{}, result, static_cast<uint32_t>(Np));
			n_out      = Np;
			out.grid_h = oh;
			out.grid_w = ow;
			break;
		}
		case VisionProjectorKind::Mlp2LayerGelu:
			result = run_mlp_gelu(enc, frame, merger_, X, n_patch32);
			n_out  = N;
			out.grid_h = g.grid_h;
			out.grid_w = g.grid_w;
			break;
		case VisionProjectorKind::Gemma4PoolRmsProj: {
			const uint32_t oh = g.grid_h / pool_k;
			const uint32_t ow = g.grid_w / pool_k;
			const size_t Np = gt * oh * ow;
			id<MTLBuffer> pooled = frame.alloc(Np * D * sizeof(float));
			id<MTLBuffer> normed = frame.alloc(Np * D * sizeof(float));
			result = frame.alloc(Np * O * sizeof(float));
			if (pooled == nil || normed == nil || result == nil)
				return -ENOMEM;
			VisionPoolParams pp{
				g.grid_t > 0u ? g.grid_t : 1u,    g.grid_h, g.grid_w, pool_k, D32,
				std::sqrt(static_cast<float>(D)), 0u,       0u};
			[enc setComputePipelineState:psos_.pool];
			[enc setBuffer:X offset:0 atIndex:0];
			[enc setBuffer:pooled offset:0 atIndex:1];
			[enc setBytes:&pp length:sizeof(pp) atIndex:2];
			dispatch_1d(enc, psos_.pool, Np * D);
			if (cfg.standardize && std_bias_.buf != nil && std_scale_.buf != nil) {
				VisionStdParams sp{static_cast<uint32_t>(Np), D32, 0u, 0u};
				[enc setComputePipelineState:psos_.standardize];
				[enc setBuffer:pooled offset:0 atIndex:0];
				[enc setBuffer:std_bias_.buf offset:0 atIndex:1];
				[enc setBuffer:std_scale_.buf offset:0 atIndex:2];
				[enc setBytes:&sp length:sizeof(sp) atIndex:3];
				dispatch_1d(enc, psos_.standardize, Np * D);
			}
			rmsnorm(enc, pooled, DevVec{}, normed, static_cast<uint32_t>(Np), D32,
			        false);
			gemm(enc, normed, input_proj_, DevVec{}, result, static_cast<uint32_t>(Np));
			n_out = Np;
			out.grid_h = oh;
			out.grid_w = ow;
			break;
		}
		case VisionProjectorKind::Llama4PixelShuffleProj: {
			const uint32_t mh = g.grid_h / m;
			const uint32_t mw = g.grid_w / m;
			const size_t Nm = gt * mh * mw;
			const size_t mmm = static_cast<size_t>(m) * m;
			id<MTLBuffer> shuffled = frame.alloc(Nm * mmm * D * sizeof(float));
			result = frame.alloc(Nm * O * sizeof(float));
			if (shuffled == nil || result == nil)
				return -ENOMEM;
			VisionUnfoldParams up{g.grid_t > 0u ? g.grid_t : 1u,
			                      g.grid_h,
			                      g.grid_w,
			                      m,
			                      D32,
			                      0u,
			                      0u,
			                      0u};
			[enc setComputePipelineState:psos_.pixel_shuffle];
			[enc setBuffer:X offset:0 atIndex:0];
			[enc setBuffer:shuffled offset:0 atIndex:1];
			[enc setBytes:&up length:sizeof(up) atIndex:2];
			dispatch_1d(enc, psos_.pixel_shuffle, Nm * mmm * D);
			id<MTLBuffer> adapter_out = run_mlp_gelu(enc, frame, merger_, shuffled,
			                                         static_cast<uint32_t>(Nm));
			if (adapter_out == nil)
				return -ENOMEM;
			elt1(enc, psos_.gelu_exact, adapter_out, Nm * merger_.out_dim);
			gemm(enc, adapter_out, llama4_proj_, DevVec{}, result,
			     static_cast<uint32_t>(Nm));
			n_out = Nm;
			out.grid_h = mh;
			out.grid_w = mw;
			break;
		}
		}
		if (result == nil)
			return -ENOMEM;

		rc = cmd.finish();
		if (rc != 0) {
			set_err(err, "Metal vision command buffer failed");
			return rc;
		}

		const size_t out_dim = (cfg.projector_kind == VisionProjectorKind::QwenSpatialMerger ||
					cfg.projector_kind == VisionProjectorKind::PixtralMergerMlp ||
					cfg.projector_kind == VisionProjectorKind::Mlp2LayerGelu)
					       ? merger_.out_dim
					       : O;
		out.embeddings.resize(n_out * out_dim);
		std::memcpy(out.embeddings.data(), [result contents], out.embeddings.size() * sizeof(float));
		for (auto &ds : deepstack) {
			const DevMerger &dm = mergers_ds_[ds.first];
			std::vector<float> v(static_cast<size_t>(N / mm) * dm.out_dim);
			std::memcpy(v.data(), [ds.second contents], v.size() * sizeof(float));
			out.deepstack.emplace_back(ds.first, std::move(v));
		}
		out.d_model  = static_cast<uint32_t>(out_dim);
		out.n_tokens = static_cast<uint32_t>(n_out);
		return 0;
	}

	static bool norm_present(const DevMerger &m) { return m.norm_w.buf != nil; }

	/* Members */
	macrdna_metal_ctx_t        *mctx_    = nullptr;
	id<MTLDevice>               device_  = nil;
	id<MTLCommandQueue>         queue_   = nil;
	id<MTLLibrary>              library_ = nil;
	id<MTLBuffer>               dummy_   = nil;
	Psos                        psos_{};
	std::string                 device_name_ = "Apple Silicon Metal";

	VisionConfig                cfg_{};
	bool                        loaded_       = false;
	size_t                      weight_bytes_ = 0u;
	std::vector<float>          pos_embed_host_;

	DevMat                      patch_w_;
	DevVec patch_b_, class_embed_, pre_ln_w_, pre_ln_b_, post_ln_w_, post_ln_b_;
	std::vector<DevBlock>       blocks_;
	DevMerger                   merger_;
	std::vector<DevMerger>      mergers_ds_;
	DevMat                      pixtral_patch_merger_;
	DevVec soft_emb_norm_, std_bias_, std_scale_;
	DevMat input_proj_, llama4_proj_;
	id<MTLBuffer>               rope_inv_buf_ = nil;
	Scratch                     scratch_{};
};

} /* namespace */

std::unique_ptr<VisionBackend> create_metal_vision_backend()
{
	auto backend = std::make_unique<MetalVisionBackend>();
	if (backend->init() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
