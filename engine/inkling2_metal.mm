/*
 * Cinder engine: engine/inkling2_metal.mm
 *
 * Apple Silicon Metal ComputeBackend for Inkling 2 (inkling2_loop), numerically
 * equivalent to the FP32 CPU reference (engine/inkling2_cpu.cpp):
 *   - 48-visit looped schedule (prelude, 3 x shared-weight core, coda); every visit of
 *     every slot owns an F16 KV cache (ring buffer on sliding layers) and a causal
 *     short-convolution history,
 *   - depth attention residuals over the normalized block states, cross-pass message
 *     controllers on looped passes,
 *   - relative-bias + per-token sink attention without RoPE,
 *   - sigmoid-routed MoE with per-expert output scales and the SiTU activation,
 *   - softcapped output logits.
 *
 * Matrices run through the format-dispatched MetalQuantRegistry; the architecture
 * kernels live in engine/kernels/inkling2_ops.metal. A forward over a token chunk is
 * a single command buffer holding every visit (-fno-objc-arc, explicit
 * @autoreleasepool and manual retain/release).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "artifact_paths.h"
#include "backend.h"
#include "ggml_dequant.h"
#include "inkling2_model.h"
#include "kernels/metal_params.h"
#include "metal_ops_embedded.inc"
#include "metal_quant_ops.h"
#include "moe_grouping.h"
#include "quant_format.h"
#include "scope_types.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_set>
#include <vector>

namespace cinder {
namespace {

/* Kernel capacities of inkling2_ops.metal. */
constexpr uint32_t kMaxMixStates  = 16u; /* block states + the current residual */
constexpr uint32_t kMaxConvTaps   = 8u;
constexpr uint32_t kMaxHeadDim    = 256u;
constexpr uint32_t kMaxRelDim     = 64u;
constexpr uint32_t kMaxExperts    = 512u;
constexpr uint32_t kMaxTopK       = 32u;
constexpr uint32_t kMixThreads    = 256u;
constexpr uint32_t kAttnSimdgroups = 8u; /* simdgroups per ink2_attention threadgroup */
constexpr uint32_t kInlineIdLimit = 1024u; /* token ids passed through setBytes (<= 4096 B) */
constexpr float    kMixNormEps    = 1e-6f;
constexpr float    kRouterNormEps = 1e-20f;

inline void release_buf(id<MTLBuffer> &buf)
{
	if (buf != nil) {
		[buf release];
		buf = nil;
	}
}

inline void release_pso(id<MTLComputePipelineState> &pso)
{
	if (pso != nil) {
		[pso release];
		pso = nil;
	}
}

inline uint32_t ceil_div(uint32_t a, uint32_t b)
{
	return (a + b - 1u) / b;
}

/*
 * Simdgroups that share one (token, head) attention pair (ink2_attention splits the key range
 * between them). Decode-sized batches have too few pairs to occupy the GPU, so they split 8 ways.
 */
inline uint32_t attention_split(uint32_t pairs)
{
	if (pairs < 64u)
		return kAttnSimdgroups;
	if (pairs < 256u)
		return kAttnSimdgroups / 2u;
	if (pairs < 1024u)
		return kAttnSimdgroups / 4u;
	return 1u;
}

bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

bool read_file_to_string(const std::string &path, std::string &out)
{
	std::ifstream ifs(path, std::ios::in | std::ios::binary);
	if (!ifs.is_open())
		return false;
	std::ostringstream oss;
	oss << ifs.rdbuf();
	out = oss.str();
	return !out.empty();
}

bool path_within_dir(const std::string &path, const std::string &root)
{
	if (root == "/")
		return !path.empty() && path[0] == '/';
	return path.size() > root.size() && path.compare(0u, root.size(), root) == 0 &&
	       path[root.size()] == '/';
}

/*
 * Expands local `#include "x"` lines of a .metal source in place. Includes resolve relative to the including
 * file and must stay inside `root` (the directory of the top-level kernel file); cycles and nesting beyond
 * 16 levels are rejected. `active` holds the canonical files currently being expanded.
 */
int expand_local_metal_includes(const std::string &src,
				const std::string &canonical_file,
				const std::string &root,
				std::unordered_set<std::string> &active,
				std::string &out,
				uint32_t depth)
{
	if (depth >= 16u) {
		std::fprintf(stderr, "Inkling2MetalBackend: local #include nesting depth exceeded in '%s'\n",
			     canonical_file.c_str());
		return -ELOOP;
	}
	const std::string dir = canonical_file.substr(0u, canonical_file.find_last_of('/') + 1u);
	out.clear();
	out.reserve(src.size());

	size_t pos = 0u;
	while (pos < src.size()) {
		const size_t nl       = src.find('\n', pos);
		const size_t line_end = (nl == std::string::npos) ? src.size() : nl;
		const std::string line = src.substr(pos, line_end - pos);

		size_t i = line.find_first_not_of(" \t");
		bool inlined = false;
		static constexpr char kInc[] = "#include";
		if (i != std::string::npos && line.compare(i, sizeof(kInc) - 1u, kInc) == 0) {
			size_t j = line.find_first_not_of(" \t", i + sizeof(kInc) - 1u);
			if (j != std::string::npos && line[j] == '"') {
				const size_t q_end = line.find('"', j + 1u);
				if (q_end == std::string::npos) {
					std::fprintf(stderr,
						     "Inkling2MetalBackend: malformed #include directive in '%s'\n",
						     canonical_file.c_str());
					return -EINVAL;
				}
				const std::string rel = line.substr(j + 1u, q_end - j - 1u);
				if (rel.empty() || rel[0] == '/') {
					std::fprintf(stderr,
						     "Inkling2MetalBackend: rejected empty or absolute #include \"%s\" in '%s'\n",
						     rel.c_str(), canonical_file.c_str());
					return -EACCES;
				}
				char resolved[PATH_MAX];
				if (::realpath((dir + rel).c_str(), resolved) == nullptr) {
					std::fprintf(stderr,
						     "Inkling2MetalBackend: cannot resolve local #include \"%s\" from '%s'\n",
						     rel.c_str(), canonical_file.c_str());
					return -ENOENT;
				}
				const std::string canonical_inc(resolved);
				if (!path_within_dir(canonical_inc, root)) {
					std::fprintf(stderr,
						     "Inkling2MetalBackend: local #include \"%s\" escapes kernel root '%s'\n",
						     rel.c_str(), root.c_str());
					return -EACCES;
				}
				if (active.count(canonical_inc) != 0u) {
					std::fprintf(stderr,
						     "Inkling2MetalBackend: cyclic local #include \"%s\" in '%s'\n",
						     rel.c_str(), canonical_file.c_str());
					return -ELOOP;
				}
				std::string inc_src;
				if (!read_file_to_string(canonical_inc, inc_src)) {
					std::fprintf(stderr,
						     "Inkling2MetalBackend: failed reading local #include '%s'\n",
						     canonical_inc.c_str());
					return -ENOENT;
				}
				active.insert(canonical_inc);
				std::string inc_expanded;
				const int rc = expand_local_metal_includes(inc_src, canonical_inc, root, active,
									   inc_expanded, depth + 1u);
				active.erase(canonical_inc);
				if (rc != 0)
					return rc;
				out.append(inc_expanded);
				if (!out.empty() && out.back() != '\n')
					out.push_back('\n');
				inlined = true;
			}
		}
		if (!inlined) {
			out.append(line);
			if (nl != std::string::npos)
				out.push_back('\n');
		}
		if (nl == std::string::npos)
			break;
		pos = nl + 1u;
	}
	return 0;
}

int inline_local_metal_includes(const std::string &src, const std::string &source_path, std::string &out)
{
	char resolved[PATH_MAX];
	if (::realpath(source_path.c_str(), resolved) == nullptr) {
		std::fprintf(stderr, "Inkling2MetalBackend: cannot resolve kernel source path '%s'\n",
			     source_path.c_str());
		return -ENOENT;
	}
	const std::string canonical_src(resolved);
	const size_t slash = canonical_src.find_last_of('/');
	const std::string root = (slash == std::string::npos) ? std::string{}
				 : (slash == 0u)              ? std::string("/")
							      : canonical_src.substr(0u, slash);
	if (root.empty())
		return -EINVAL;
	std::unordered_set<std::string> active{canonical_src};
	return expand_local_metal_includes(src, canonical_src, root, active, out, 0u);
}

/* A byte window into a Metal buffer. */
struct Ref {
	id<MTLBuffer> b   = nil;
	size_t        off = 0u;
};

inline Ref at(id<MTLBuffer> b, size_t byte_off = 0u)
{
	return Ref{b, byte_off};
}

inline size_t f32_bytes(size_t elems)
{
	return elems * sizeof(float);
}

void write_floats_wire(uint8_t *dst, const float *src, size_t n, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n * sizeof(float));
		return;
	}
	for (size_t i = 0u; i < n; i++) {
		const uint16_t h = f32_to_f16(src[i]);
		std::memcpy(dst + i * sizeof(uint16_t), &h, sizeof(uint16_t));
	}
}

void read_floats_wire(const uint8_t *src, float *dst, size_t n, bool wire_f32)
{
	if (wire_f32) {
		std::memcpy(dst, src, n * sizeof(float));
		return;
	}
	for (size_t i = 0u; i < n; i++) {
		uint16_t h = 0u;
		std::memcpy(&h, src + i * sizeof(uint16_t), sizeof(uint16_t));
		dst[i] = f16_to_f32(h);
	}
}

/* Weights of one physical layer. */
struct LayerGpu {
	bool     swa         = false;
	bool     has_loop    = false;
	uint32_t rel_extent  = 0u;
	uint32_t attn_res_nq = 0u;

	MetalWeight wq, wk, wv, wo, wgate, wrel, wsink, k_conv_proj, v_conv_proj, router;
	MetalWeight ctrl_down[kInkling2CtrlCount];
	MetalWeight ctrl_gain[kInkling2CtrlCount];
	MetalWeight ctrl_forget[kInkling2CtrlCount];
	MetalExpertWeight gate_up, down;

	id<MTLBuffer> in_norm_w       = nil; /* [3][d]: attn_norm x3, or q / k / v input norms */
	id<MTLBuffer> q_clip          = nil;
	id<MTLBuffer> rel_clip        = nil;
	id<MTLBuffer> rel_bias        = nil;
	id<MTLBuffer> k_conv          = nil;
	id<MTLBuffer> v_conv          = nil;
	id<MTLBuffer> attn_post_conv  = nil;
	id<MTLBuffer> ffn_post_conv   = nil;
	id<MTLBuffer> attn_res_query  = nil;
	id<MTLBuffer> ffn_res_query   = nil;
	id<MTLBuffer> ffn_norm        = nil;
	id<MTLBuffer> router_bias     = nil;
	id<MTLBuffer> gate_up_scale   = nil;
	id<MTLBuffer> down_scale      = nil;
	id<MTLBuffer> msg_query       = nil;
	std::vector<float> host_down_scale;

	void release()
	{
		MetalWeight *mats[] = {&wq, &wk, &wv, &wo, &wgate, &wrel, &wsink, &k_conv_proj,
				       &v_conv_proj, &router};
		for (MetalWeight *m : mats)
			m->release();
		for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
			ctrl_down[c].release();
			ctrl_gain[c].release();
			ctrl_forget[c].release();
		}
		gate_up.release();
		down.release();
		id<MTLBuffer> *bufs[] = {&in_norm_w, &q_clip, &rel_clip, &rel_bias, &k_conv, &v_conv,
					 &attn_post_conv, &ffn_post_conv, &attn_res_query,
					 &ffn_res_query, &ffn_norm, &router_bias, &gate_up_scale,
					 &down_scale, &msg_query};
		for (id<MTLBuffer> *b : bufs)
			release_buf(*b);
		host_down_scale.clear();
	}
};

/*
 * Convolution history of one visit of one slot. K / V rows live in the backend-wide paged arrays
 * kv_k_[visit] / kv_v_[visit] (geometry and copy-on-write bookkeeping: Inkling2KvState).
 */
struct VisitGpu {
	id<MTLBuffer> conv = nil; /* [conv_channels][kernel - 1] F32, oldest tap first */
};

/* Transient buffers of one forward over up to `cap` tokens. */
struct Scratch {
	uint32_t cap                   = 0u;
	uint32_t moe_group_experts_cap = 0u;

	id<MTLBuffer> hidden    = nil; /* [cap][d]: embedding in, current/final residual out */
	id<MTLBuffer> x[3]      = {};  /* rotating residual buffers [cap][d] */
	id<MTLBuffer> blk       = nil; /* [max_blocks][cap][d] normalized block states */
	id<MTLBuffer> bank      = nil; /* [max_blocks][cap][d] message bank of the previous pass */
	id<MTLBuffer> bank_out  = nil; /* [cap][d] residual at the end of the previous pass */
	id<MTLBuffer> prelude_x = nil; /* [cap][d] residual at the end of the prelude */
	id<MTLBuffer> in_buf = nil; /* [3][n][d] normalized q / k / v (and FFN) inputs */
	id<MTLBuffer> mixed  = nil; /* [3][n][d] depth-mix outputs ahead of the controllers */
	id<MTLBuffer> msgs   = nil; /* [4][n][d] cross-pass messages */
	id<MTLBuffer> ctrl_g = nil; /* [3][n][2d] controller inputs */
	id<MTLBuffer> ctrl_low[3]    = {};
	id<MTLBuffer> ctrl_gain[3]   = {};
	id<MTLBuffer> ctrl_forget[3] = {};

	id<MTLBuffer> q = nil, k = nil, v = nil, rel = nil, sink = nil, gate = nil;
	id<MTLBuffer> dyn_k = nil, dyn_v = nil, att = nil;
	id<MTLBuffer> kc = nil, vc = nil; /* [n][kv_dim] F16 chunk K / V */

	id<MTLBuffer> router_logits      = nil;
	id<MTLBuffer> expert_ids         = nil;
	id<MTLBuffer> expert_weights     = nil;
	id<MTLBuffer> moe_act            = nil;
	id<MTLBuffer> moe_expert_offsets = nil;
	id<MTLBuffer> moe_tile_offsets   = nil;
	id<MTLBuffer> moe_sorted_idx     = nil;
	id<MTLBuffer> moe_tok_slot       = nil;
	id<MTLBuffer> moe_tile_map       = nil;
	id<MTLBuffer> moe_indirect       = nil;
	id<MTLBuffer> moe_sorted_x       = nil;
	id<MTLBuffer> split_ffn_in       = nil; /* [cap][d] pre-MoE normalized input for split-MoE */
	id<MTLBuffer> split_local_out    = nil; /* [cap][d] local/remote MoE partial output */
	id<MTLBuffer> head_h             = nil; /* [cap][d] */

	void release()
	{
		id<MTLBuffer> *singles[] = {&hidden, &blk, &bank, &bank_out, &prelude_x,
					    &in_buf, &mixed, &msgs, &ctrl_g, &q, &k, &v, &rel, &sink,
					    &gate, &dyn_k, &dyn_v, &att, &kc, &vc, &router_logits,
					    &expert_ids, &expert_weights, &moe_act,
					    &moe_expert_offsets, &moe_tile_offsets, &moe_sorted_idx,
					    &moe_tok_slot, &moe_tile_map, &moe_indirect, &moe_sorted_x,
					    &split_ffn_in, &split_local_out, &head_h};
		for (id<MTLBuffer> *b : singles)
			release_buf(*b);
		for (uint32_t i = 0u; i < 3u; i++) {
			release_buf(x[i]);
			release_buf(ctrl_low[i]);
			release_buf(ctrl_gain[i]);
			release_buf(ctrl_forget[i]);
		}
		cap                   = 0u;
		moe_group_experts_cap = 0u;
	}
};

/* Cross-visit depth-residual and loop-pass metadata mirroring Scratch GPU buffers. */
struct DepthMeta {
	uint32_t visit_idx     = 0u;
	uint32_t n_tokens      = 0u;
	uint32_t nb            = 0u;
	uint32_t n_bank        = 0u;
	bool     has_prelude_x = false;
	bool     has_bank      = false;

	void clear() { *this = DepthMeta{}; }
};

/* Per-forward bookkeeping shared by the visit encoders. */
struct Pass {
	uint32_t slot = 0u;
	uint32_t pos  = 0u;
	uint32_t n    = 0u;
	uint32_t row0 = 0u; /* first row of the hidden / final-block buffers this pass owns */
};

class Inkling2MetalBackend final : public ComputeBackend {
public:
	Inkling2MetalBackend() = default;

	~Inkling2MetalBackend() override
	{
		(void)sync();
		@autoreleasepool {
			clear_state();
			scratch_.release();
			release_buf(logits_buf_);
			release_buf(steer_staging_buf_);
			steer_staging_cap_ = 0u;
			clear_weights();
			release_buf(dummy_buf_);
			release_pipelines();
			if (library_ != nil) {
				[library_ release];
				library_ = nil;
			}
			if (metal4_library_ != nil) {
				[metal4_library_ release];
				metal4_library_ = nil;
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
		if (owns_mctx_ && mctx_) {
			macrdna_metal_ctx_destroy(mctx_);
			mctx_ = nullptr;
		}
	}

	int init(macrdna_metal_ctx_t *mctx)
	{
		if (mctx) {
			mctx_      = mctx;
			owns_mctx_ = false;
		} else {
			const int rc = macrdna_metal_ctx_create(&mctx_);
			if (rc != 0 || !mctx_)
				return rc != 0 ? rc : -ENODEV;
			owns_mctx_ = true;
		}

		struct macrdna_metal_device_info dinfo;
		std::memset(&dinfo, 0, sizeof(dinfo));
		if (macrdna_metal_get_device_info(mctx_, &dinfo) == 0) {
			recommended_working_set_bytes_ = dinfo.recommended_max_working_set_bytes;
			max_buffer_length_             = dinfo.max_buffer_length;
		}
		if (dinfo.name[0] != '\0')
			device_name_ = dinfo.name;
		else
			device_name_ = "Apple Silicon Metal";
		device_name_ += " (Inkling 2)";

		void *raw_dev   = macrdna_metal_ctx_mtl_device(mctx_);
		void *raw_queue = macrdna_metal_ctx_mtl_queue(mctx_);
		if (!raw_dev || !raw_queue)
			return -ENODEV;

		int rc = 0;
		@autoreleasepool {
			device_ = [static_cast<id<MTLDevice>>(raw_dev) retain];
			queue_  = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];
			dummy_buf_ = [device_ newBufferWithLength:64u options:MTLResourceStorageModeShared];
			if (dummy_buf_ == nil)
				return -ENOMEM;
			std::memset([dummy_buf_ contents], 0, 64u);
			rc = compile_pipelines();
		}
		return rc;
	}

	BackendKind kind() const override { return BackendKind::Metal; }
	std::string device_name() const override { return device_name_; }
	uint64_t recommended_working_set_bytes() const override { return recommended_working_set_bytes_; }
	uint64_t max_buffer_length() const override { return max_buffer_length_; }

	/*
	 * Auto / Scalar / Wmma are always accepted. Mpp needs the Metal 4 companion library on an
	 * Apple10-class GPU (macOS 26+); without it the request fails with -ENOTSUP.
	 */
	int set_matmul_path(MatmulPath path) override
	{
		switch (path) {
		case MatmulPath::Auto:
		case MatmulPath::Scalar:
		case MatmulPath::Wmma:
			break;
		case MatmulPath::Mpp:
			if (!quant_reg_.has_metal4_mpp()) {
				std::fprintf(stderr, "Inkling2MetalBackend: --matmul-path mpp unavailable: %s\n",
					     metal4_status_.empty() ? "Metal 4 companion library not loaded"
								    : metal4_status_.c_str());
				return -ENOTSUP;
			}
			break;
		default:
			return -EINVAL;
		}
		matmul_path_ = path;
		return 0;
	}

	MatmulPath active_matmul_path() const override
	{
		if (matmul_path_ == MatmulPath::Auto)
			return quant_reg_.has_metal4_mpp() ? MatmulPath::Mpp : MatmulPath::Wmma;
		return matmul_path_;
	}

	int load_model(const ModelStore &store,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice) override
	{
		if (!cfg.is_inkling2())
			return -EINVAL;
		if (slice.load_mtp)
			return -ENOTSUP;
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (slice.experts_only && (load_embed || load_head || !cfg.is_moe()))
			return -EINVAL;

		const uint32_t e0 = slice.exp_start;
		const uint32_t e1 = (slice.exp_end == 0xFFFFFFFFu) ? cfg.n_experts : slice.exp_end;
		if (e0 > e1 || e1 > cfg.n_experts)
			return -EINVAL;

		int rc = check_kernel_limits(cfg);
		if (rc != 0)
			return rc;

		Inkling2LoadPlan plan{};
		plan.layer_start  = layer_start;
		plan.layer_end    = layer_end;
		plan.load_embed   = load_embed;
		plan.load_head    = load_head;
		plan.experts_only = slice.experts_only;

		Inkling2Weights w;
		std::string err;
		rc = resolve_inkling2_weights_slice(store, cfg, plan, w, &err);
		if (rc != 0) {
			if (!err.empty())
				std::fprintf(stderr, "Inkling2MetalBackend: %s\n", err.c_str());
			return rc;
		}

		(void)sync();
		@autoreleasepool {
			clear_state();
			scratch_.release();
			release_buf(logits_buf_);
			clear_weights();
			cfg_          = cfg;
			schedule_     = inkling2_visit_schedule(cfg_);
			layer_start_  = layer_start;
			layer_end_    = layer_end;
			has_embed_    = (!slice.experts_only && load_embed);
			has_head_     = (!slice.experts_only && load_head);
			experts_only_ = slice.experts_only;
			exp_start_    = e0;
			exp_end_      = e1;
			rc = upload_weights(w);
			if (rc != 0) {
				clear_weights();
				schedule_.clear();
				layer_start_  = 0u;
				layer_end_    = 0u;
				has_embed_    = false;
				has_head_     = false;
				experts_only_ = false;
				exp_start_    = 0u;
				exp_end_      = 0u;
			}
		}
		n_hidden_ = 0u;
		depth_.clear();
		clear_split_state();
		return rc;
	}

	int alloc_state_paged(const KvPoolConfig &kv) override
	{
		if (schedule_.empty())
			return -EINVAL;
		if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots ||
		    !recurrent_state_format_is_valid_live(kv.live_state_format) ||
		    !recurrent_state_format_is_valid_cached(kv.cached_state_format))
			return -EINVAL;

		(void)sync();
		if (experts_only_) {
			@autoreleasepool {
				clear_state();
			}
			max_slots_   = kv.max_slots;
			max_seq_len_ = kv.max_seq_len;
			return 0;
		}

		/* Configure aside so a rejected request keeps the current allocation. */
		Inkling2KvState fresh;
		int rc = fresh.configure(cfg_, schedule_, layer_start_, layer_end_, kv);
		if (rc != 0)
			return rc;
		if (kv.kv_type_k > KvCacheType::Q4_0 || kv.kv_type_v > KvCacheType::Q4_0)
			return -ENOTSUP;
		const size_t conv_bytes = fresh.conv_bytes();
		@autoreleasepool {
			clear_state();
			slots_.assign(kv.max_slots, std::vector<VisitGpu>(schedule_.size()));
			kv_k_.assign(schedule_.size(), nil);
			kv_v_.assign(schedule_.size(), nil);
			for (uint32_t v = 0u; v < static_cast<uint32_t>(schedule_.size()) && rc == 0; v++) {
				if (!fresh.visit(v).owned)
					continue;
				/* K / V rows are only read after being written; only the history is zeroed. */
				kv_k_[v] = alloc_buf(static_cast<size_t>(fresh.visit_k_bytes(v)));
				kv_v_[v] = alloc_buf(static_cast<size_t>(fresh.visit_v_bytes(v)));
				if (kv_k_[v] == nil || kv_v_[v] == nil)
					rc = -ENOMEM;
				for (auto &slot : slots_) {
					slot[v].conv = alloc_zero_buf(conv_bytes);
					if (slot[v].conv == nil)
						rc = -ENOMEM;
				}
			}
			if (rc == 0 && fresh.has_pool()) {
				const size_t table_bytes = fresh.pool().block_table_count() * sizeof(uint32_t);
				block_table_buf_ = alloc_buf(table_bytes);
				if (block_table_buf_ == nil) {
					rc = -ENOMEM;
				} else {
					std::memcpy([block_table_buf_ contents], fresh.pool().block_table_data(), table_bytes);
					fresh.pool().clear_dirty();
				}
			}
			if (rc != 0)
				clear_state();
		}
		if (rc != 0)
			return rc;
		kv_          = std::move(fresh);
		max_slots_   = kv.max_slots;
		max_seq_len_ = kv.max_seq_len;
		/* The staged chunk rows follow the cache row format: rebuild the scratch on the next forward. */
		scratch_.release();
		n_hidden_ = 0u;
		depth_.clear();
		clear_split_state();
		return 0;
	}

	uint32_t max_slots() const override { return std::max(1u, max_slots_); }

	/* ---- paged KV pool surface (full-attention visits) ---- */

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		return kv_.can_reserve(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		return kv_.reserve(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		return kv_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		return kv_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens, matched_tokens_out);
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		return kv_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		kv_.truncate_slot(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override { return kv_.stats(); }

	/* ---- prefix snapshots: per-visit K / V (window tail on sliding visits) + short-convolution taps ---- */

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t /*mtp_seq_len*/,
					StateSnapshot &out) override
	{
		out = StateSnapshot{};
		if (experts_only_ || slot_id >= slots_.size())
			return -EINVAL;
		Inkling2SnapshotPlan plan;
		int rc = kv_.plan_capture(slot_id, seq_len, kSnapMagicMetal, plan);
		if (rc != 0)
			return rc;
		rc = sync(); /* the rows are read on the host: let every queued forward land first */
		if (rc != 0)
			return rc;

		StateSnapshot snap;
		snap.seq_len = seq_len;
		snap.payload.resize(plan.layout.total_bytes);
		std::memcpy(snap.payload.data(), &plan.hdr, sizeof(plan.hdr));
		for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
			rc = inkling2_read_visit_rows(kv_, sv.visit, slot_id, sv.pos_start, sv.n_rows,
						      static_cast<const uint8_t *>([kv_k_[sv.visit] contents]),
						      static_cast<const uint8_t *>([kv_v_[sv.visit] contents]),
						      snap.payload.data() + sv.k_offset,
						      snap.payload.data() + sv.v_offset);
			if (rc != 0)
				return rc;
			std::memcpy(snap.payload.data() + sv.conv_offset,
				    [slots_[slot_id][sv.visit].conv contents], plan.layout.conv_bytes);
		}
		out = std::move(snap);
		return 0;
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len,
					uint32_t skip_kv_blocks) override
	{
		if (experts_only_ || slot_id >= slots_.size())
			return -EINVAL;
		int rc = sync(); /* queued forwards may still read the blocks about to be rewritten */
		if (rc != 0)
			return rc;
		Inkling2SnapshotPlan plan;
		rc = kv_.begin_restore(slot_id, snap, kSnapMagicMetal, restore_seq_len, skip_kv_blocks, plan);
		if (rc != 0)
			return rc;

		const uint8_t *payload = snap.payload.data();
		for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
			uint32_t pos0 = 0u, rows = 0u;
			inkling2_restore_span(sv, plan.skip_kv_blocks, pos0, rows);
			const size_t skip_rows = static_cast<size_t>(pos0 - sv.pos_start);
			rc = inkling2_write_visit_rows(
				kv_, sv.visit, slot_id, pos0, rows,
				static_cast<uint8_t *>([kv_k_[sv.visit] contents]),
				static_cast<uint8_t *>([kv_v_[sv.visit] contents]),
				payload + sv.k_offset + skip_rows * kv_.n_kv_heads() * kv_.k_row_bytes(),
				payload + sv.v_offset + skip_rows * kv_.n_kv_heads() * kv_.v_row_bytes());
			if (rc != 0)
				return rc;
			std::memcpy([slots_[slot_id][sv.visit].conv contents], payload + sv.conv_offset,
				    plan.layout.conv_bytes);
		}
		return 0;
	}

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= slots_.size())
			return;
		(void)sync();
		kv_.release_slot(slot_id);
		for (VisitGpu &st : slots_[slot_id]) {
			if (st.conv != nil)
				std::memset([st.conv contents], 0, kv_.conv_bytes());
		}
	}

	void reset_state() override
	{
		(void)sync();
		kv_.release_all();
		for (auto &slot : slots_) {
			for (VisitGpu &st : slot) {
				if (st.conv != nil)
					std::memset([st.conv contents], 0, kv_.conv_bytes());
			}
		}
	}

	int snapshot_recurrent_state() override { return -ENOTSUP; }
	int rollback_recurrent_state() override { return -ENOTSUP; }

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (schedule_.empty() || !has_embed_ || experts_only_ || !token_ids || n_tokens == 0u)
			return -EINVAL;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (token_ids[t] < 0 || static_cast<uint32_t>(token_ids[t]) >= cfg_.vocab_size)
				return -EINVAL;
		}
		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		const uint32_t d = cfg_.d_model;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;
			id<MTLBuffer> ids_buf = nil;
			if (n_tokens > kInlineIdLimit) {
				ids_buf = [device_ newBufferWithBytes:token_ids
							       length:static_cast<NSUInteger>(n_tokens) * sizeof(int32_t)
							      options:MTLResourceStorageModeShared];
				if (ids_buf == nil) {
					[enc endEncoding];
					return -ENOMEM;
				}
			}
			rc = quant_reg_.encode_embed(enc, token_embd_,
						     ids_buf == nil ? token_ids : nullptr, ids_buf,
						     scratch_.hidden, n_tokens, d);
			if (ids_buf != nil)
				[ids_buf release]; /* the command buffer retains it until completion */
			if (rc == 0)
				encode_rmsnorm(enc, at(scratch_.hidden), embd_norm_w_, at(scratch_.hidden),
					       n_tokens, d, cfg_.rms_eps);
			[enc endEncoding];
			if (rc != 0 || enc_err_ != 0) {
				rc = rc != 0 ? rc : enc_err_;
				enc_err_ = 0;
				return rc;
			}
			[cb commit];
			track_cb(cb);
		}
		n_hidden_ = n_tokens;
		depth_.clear();
		depth_.visit_idx = 0u;
		depth_.n_tokens  = n_tokens;
		clear_split_state();
		return 0;
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		if (layer_start == layer_end)
			return 0;
		uint32_t v_start = 0u, v_end = 0u;
		int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
		if (rc != 0)
			return rc;
		if (slot_id >= slots_.size() || n_tokens == 0u || n_tokens > n_hidden_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (v_start > 0u && (depth_.visit_idx != v_start || depth_.n_tokens != n_tokens))
			return -EINVAL;
		if (kv_.range_has_pool_visit(v_start, v_end)) {
			rc = kv_.ensure_writable(slot_id, pos, n_tokens);
			if (rc != 0)
				return rc;
		}

		Pass pass;
		pass.slot = slot_id;
		pass.pos  = pos;
		pass.n    = n_tokens;
		pass.row0 = 0u;
		return run_visit_range_passes(&pass, 1u, v_start, v_end, n_tokens, /*is_batched=*/false);
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		if (n_items == 0u || layer_start == layer_end)
			return 0;
		uint32_t v_start = 0u, v_end = 0u;
		int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
		if (rc != 0)
			return rc;
		rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (rc != 0)
			return rc;
		if (n_items > n_hidden_ || slots_.empty())
			return -EINVAL;
		if (v_start > 0u && (depth_.visit_idx != v_start || depth_.n_tokens != n_items))
			return -EINVAL;
		if (kv_.range_has_pool_visit(v_start, v_end)) {
			rc = kv_.ensure_writable_batch(items, n_items);
			if (rc != 0)
				return rc;
		}

		Pass passes[kMaxBatchSlots];
		for (uint32_t i = 0u; i < n_items; i++) {
			passes[i].slot = items[i].slot_id;
			passes[i].pos  = items[i].pos;
			passes[i].n    = 1u;
			passes[i].row0 = i;
		}
		return run_visit_range_passes(passes, n_items, v_start, v_end, n_items, /*is_batched=*/true);
	}

	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only, float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!logits_out || n_tokens == 0u || n_tokens > n_hidden_ ||
		    n_tokens > depth_.n_tokens ||
		    depth_.visit_idx != static_cast<uint32_t>(schedule_.size()) ||
		    depth_.nb == 0u || !lm_head_.valid())
			return -EINVAL;
		const uint32_t first = last_token_only ? n_tokens - 1u : 0u;
		const uint32_t n_out = last_token_only ? 1u : n_tokens;
		const uint32_t vocab = cfg_.vocab_size; /* unpadded rows only */
		const size_t logits_bytes = f32_bytes(static_cast<size_t>(n_out) * vocab);
		int rc = ensure_logits(logits_bytes);
		if (rc != 0)
			return rc;

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;

			encode_depth_head(enc, first, n_out);
			mm(enc, at(scratch_.head_h), n_out, lm_head_, logits_buf_);
			const float cap = cfg_.inkling2.final_logit_softcap;
			if (cap > 0.0f) {
				Ink2SoftcapParams sp{};
				sp.count = n_out * vocab;
				sp.cap   = cap;
				[enc setComputePipelineState:pso_softcap_];
				[enc setBuffer:logits_buf_ offset:0 atIndex:0];
				[enc setBytes:&sp length:sizeof(sp) atIndex:1];
				dispatch_1d(enc, pso_softcap_, sp.count);
			}
			[enc endEncoding];
			if (enc_err_ != 0) {
				rc = enc_err_;
				enc_err_ = 0;
				return rc;
			}
			rc = commit_and_wait(cb);
			if (rc == 0)
				std::memcpy(logits_out, [logits_buf_ contents], logits_bytes);
		}
		return rc;
	}

	/* Embedding rows: depth head and output norm of every token, before lm_head and the logit softcap. */
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!out_hidden || n_tokens == 0u || n_tokens > n_hidden_ ||
		    n_tokens > depth_.n_tokens ||
		    depth_.visit_idx != static_cast<uint32_t>(schedule_.size()) ||
		    depth_.nb == 0u)
			return -EINVAL;

		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;

			encode_depth_head(enc, 0u, n_tokens);
			[enc endEncoding];
			if (enc_err_ != 0) {
				rc = enc_err_;
				enc_err_ = 0;
				return rc;
			}
			rc = commit_and_wait(cb);
			if (rc == 0)
				std::memcpy(out_hidden, [scratch_.head_h contents],
					    f32_bytes(static_cast<size_t>(n_tokens) * cfg_.d_model));
		}
		return rc;
	}

	void set_scope_context(const scope::ScopePlan *plan,
			       scope::ScopeStepCapture *capture) override
	{
		scope_plan_    = plan;
		scope_capture_ = capture;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
	}

	void set_scope_context_batched(const scope::ScopePlan *const *plans,
				       scope::ScopeStepCapture *const *captures,
				       uint32_t n_items) override
	{
		scope_plan_    = nullptr;
		scope_capture_ = nullptr;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
		if (plans && n_items > 0u) {
			scope_batch_plans_.assign(plans, plans + n_items);
			if (captures)
				scope_batch_captures_.assign(captures, captures + n_items);
			else
				scope_batch_captures_.assign(n_items, nullptr);
		}
	}

	int collapse_hc_hidden(const float *res_rows,
			       uint32_t n_rows,
			       float *d_model_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!res_rows || !d_model_out || n_rows == 0u)
			return -EINVAL;
		std::memcpy(d_model_out, res_rows,
			    static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
		return 0;
	}

	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!d_model_rows || !logits_out || n_rows == 0u ||
		    !lm_head_.valid() || output_norm_w_ == nil)
			return -EINVAL;
		const uint32_t d         = cfg_.d_model;
		const uint32_t vocab     = cfg_.vocab_size;
		const uint32_t chunk_cap = std::min<uint32_t>(n_rows, 64u);
		const float    cap       = cfg_.inkling2.final_logit_softcap;
		int rc = 0;
		@autoreleasepool {
			id<MTLBuffer> in_buf   = alloc_buf(f32_bytes(static_cast<size_t>(chunk_cap) * d));
			id<MTLBuffer> norm_buf = alloc_buf(f32_bytes(static_cast<size_t>(chunk_cap) * d));
			id<MTLBuffer> out_buf  = alloc_buf(f32_bytes(static_cast<size_t>(chunk_cap) * vocab));
			if (in_buf == nil || norm_buf == nil || out_buf == nil) {
				release_buf(in_buf);
				release_buf(norm_buf);
				release_buf(out_buf);
				return -ENOMEM;
			}
			for (uint32_t row0 = 0u; row0 < n_rows && rc == 0; row0 += chunk_cap) {
				const uint32_t m = std::min(chunk_cap, n_rows - row0);
				std::memcpy([in_buf contents],
					    d_model_rows + static_cast<size_t>(row0) * d,
					    f32_bytes(static_cast<size_t>(m) * d));
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil) {
					rc = -ENOMEM;
					break;
				}
				encode_rmsnorm(enc, at(in_buf), output_norm_w_, at(norm_buf), m, d, cfg_.rms_eps);
				mm(enc, at(norm_buf), m, lm_head_, out_buf);
				if (cap > 0.0f) {
					Ink2SoftcapParams sp{};
					sp.count = m * vocab;
					sp.cap   = cap;
					[enc setComputePipelineState:pso_softcap_];
					[enc setBuffer:out_buf offset:0 atIndex:0];
					[enc setBytes:&sp length:sizeof(sp) atIndex:1];
					dispatch_1d(enc, pso_softcap_, sp.count);
				}
				[enc endEncoding];
				if (enc_err_ != 0) {
					rc = enc_err_;
					enc_err_ = 0;
					break;
				}
				rc = commit_and_wait(cb);
				if (rc == 0) {
					std::memcpy(logits_out + static_cast<size_t>(row0) * vocab,
						    [out_buf contents],
						    f32_bytes(static_cast<size_t>(m) * vocab));
				}
			}
			release_buf(in_buf);
			release_buf(norm_buf);
			release_buf(out_buf);
		}
		return rc;
	}

	/* Depth mix of the final residual stream with every block state, then the output norm, into scratch_.head_h. */
	void encode_depth_head(id<MTLComputeCommandEncoder> enc, uint32_t first, uint32_t n_out)
	{
		encode_mix(enc, at(scratch_.blk), block_stride(), depth_.nb,
			   at(scratch_.hidden), first, n_out, at(output_res_query_), 1u, nil,
			   at(scratch_.head_h));
		encode_rmsnorm(enc, at(scratch_.head_h), output_norm_w_, at(scratch_.head_h), n_out, cfg_.d_model,
			       cfg_.rms_eps);
	}

	/*
	 * Zero-copy Inkling2BoundaryState transport for visit-aware layer-split:
	 * byte-identical to Inkling2CpuBackend (Inkling2BoundaryHeader + x + blk[0..nb) +
	 * optional prelude_x + optional (bank[0..n_bank) + bank_out)).
	 */
	int write_hidden_to_shared(macrdna_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || experts_only_ || schedule_.empty())
			return -EINVAL;
		if ((byte_offset & 3u) != 0u)
			return -EINVAL;
		if (n_tokens > n_hidden_ || depth_.n_tokens != n_tokens || scratch_.cap < n_tokens)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		Inkling2BoundaryHeader hdr{};
		hdr.magic         = kInkling2BoundaryMagic;
		hdr.version       = kInkling2BoundaryVersion;
		hdr.n_tokens      = n_tokens;
		hdr.d_model       = cfg_.d_model;
		hdr.nb            = depth_.nb;
		hdr.n_bank        = depth_.has_bank ? depth_.n_bank : 0u;
		hdr.has_prelude_x = depth_.has_prelude_x ? 1u : 0u;
		hdr.has_bank      = depth_.has_bank ? 1u : 0u;
		hdr.wire_f32      = wire_f32 ? 1u : 0u;
		hdr.visit_idx     = depth_.visit_idx;

		const size_t total_bytes = inkling2_boundary_state_bytes(
			hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank,
			depth_.has_prelude_x, depth_.has_bank, wire_f32);
		if (total_bytes == 0u || byte_offset > info.size || total_bytes > info.size - byte_offset)
			return -EINVAL;

		rc = sync();
		if (rc != 0)
			return rc;

		const size_t nd           = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t elem_bytes   = wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t tensor_bytes = nd * elem_bytes;
		const size_t stride       = block_stride();
		uint8_t *p = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;

		std::memcpy(p, &hdr, sizeof(hdr));
		p += sizeof(hdr);

		const auto *h_ptr = static_cast<const float *>([scratch_.hidden contents]);
		write_floats_wire(p, h_ptr, nd, wire_f32);
		p += tensor_bytes;

		const auto *blk_ptr = static_cast<const float *>([scratch_.blk contents]);
		for (uint32_t b = 0u; b < hdr.nb; b++) {
			write_floats_wire(p, blk_ptr + static_cast<size_t>(b) * stride, nd, wire_f32);
			p += tensor_bytes;
		}
		if (depth_.has_prelude_x) {
			const auto *pre_ptr = static_cast<const float *>([scratch_.prelude_x contents]);
			write_floats_wire(p, pre_ptr, nd, wire_f32);
			p += tensor_bytes;
		}
		if (depth_.has_bank) {
			const auto *bank_ptr = static_cast<const float *>([scratch_.bank contents]);
			for (uint32_t b = 0u; b < hdr.n_bank; b++) {
				write_floats_wire(p, bank_ptr + static_cast<size_t>(b) * stride, nd, wire_f32);
				p += tensor_bytes;
			}
			const auto *bo_ptr = static_cast<const float *>([scratch_.bank_out contents]);
			write_floats_wire(p, bo_ptr, nd, wire_f32);
			p += tensor_bytes;
		}
		return 0;
	}

	int read_hidden_from_shared(macrdna_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || experts_only_ || schedule_.empty())
			return -EINVAL;
		if ((byte_offset & 3u) != 0u)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;
		if (byte_offset > info.size || sizeof(Inkling2BoundaryHeader) > info.size - byte_offset)
			return -EINVAL;

		const uint8_t *p = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
		Inkling2BoundaryHeader hdr{};
		std::memcpy(&hdr, p, sizeof(hdr));
		p += sizeof(hdr);

		if (hdr.magic != kInkling2BoundaryMagic ||
		    hdr.version != kInkling2BoundaryVersion ||
		    hdr.n_tokens != n_tokens ||
		    hdr.d_model != cfg_.d_model ||
		    hdr.wire_f32 != (wire_f32 ? 1u : 0u) ||
		    hdr.has_prelude_x > 1u ||
		    hdr.has_bank > 1u ||
		    hdr.visit_idx > static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;

		const bool has_prelude_x = (hdr.has_prelude_x != 0u);
		const bool has_bank      = (hdr.has_bank != 0u);

		uint32_t exp_nb = 0u, exp_n_bank = 0u;
		bool exp_has_prelude_x = false, exp_has_bank = false;
		if (inkling2_expected_boundary_shape(cfg_, hdr.visit_idx, exp_nb, exp_n_bank,
						     exp_has_prelude_x, exp_has_bank) != 0)
			return -EINVAL;
		if (hdr.nb != exp_nb || hdr.n_bank != exp_n_bank ||
		    has_prelude_x != exp_has_prelude_x || has_bank != exp_has_bank)
			return -EINVAL;
		const size_t total_bytes = inkling2_boundary_state_bytes(
			hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank,
			has_prelude_x, has_bank, wire_f32);
		if (total_bytes == 0u || total_bytes > info.size - byte_offset)
			return -EINVAL;

		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		const size_t nd           = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t elem_bytes   = wire_f32 ? sizeof(float) : sizeof(uint16_t);
		const size_t tensor_bytes = nd * elem_bytes;
		const size_t stride       = block_stride();

		auto *h_ptr = static_cast<float *>([scratch_.hidden contents]);
		read_floats_wire(p, h_ptr, nd, wire_f32);
		p += tensor_bytes;

		auto *blk_ptr = static_cast<float *>([scratch_.blk contents]);
		for (uint32_t b = 0u; b < hdr.nb; b++) {
			read_floats_wire(p, blk_ptr + static_cast<size_t>(b) * stride, nd, wire_f32);
			p += tensor_bytes;
		}
		if (has_prelude_x) {
			auto *pre_ptr = static_cast<float *>([scratch_.prelude_x contents]);
			read_floats_wire(p, pre_ptr, nd, wire_f32);
			p += tensor_bytes;
		}
		if (has_bank) {
			auto *bank_ptr = static_cast<float *>([scratch_.bank contents]);
			for (uint32_t b = 0u; b < hdr.n_bank; b++) {
				read_floats_wire(p, bank_ptr + static_cast<size_t>(b) * stride, nd, wire_f32);
				p += tensor_bytes;
			}
			auto *bo_ptr = static_cast<float *>([scratch_.bank_out contents]);
			read_floats_wire(p, bo_ptr, nd, wire_f32);
			p += tensor_bytes;
		}

		n_hidden_            = n_tokens;
		depth_.visit_idx     = hdr.visit_idx;
		depth_.n_tokens      = n_tokens;
		depth_.nb            = hdr.nb;
		depth_.n_bank        = hdr.n_bank;
		depth_.has_prelude_x = has_prelude_x;
		depth_.has_bank      = has_bank;
		clear_split_state();
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Dual-GPU MoE expert-split primitives (visit-indexed)               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin_slot(uint32_t visit,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		clear_split_state();
		if (experts_only_ || schedule_.empty() || !shared || !out_remote_active ||
		    n_tokens == 0u || n_tokens > n_hidden_ || slot_id >= slots_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;

		Pass pass;
		pass.slot = slot_id;
		pass.pos  = pos;
		pass.n    = n_tokens;
		pass.row0 = 0u;
		return run_layer_split_moe_begin_impl(visit, &pass, 1u, n_tokens, false, slot_id,
						      nullptr, remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_batched(uint32_t visit,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      macrdna_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		if (n_items == 0u)
			return 0;
		clear_split_state();
		if (experts_only_ || schedule_.empty() || !shared || !out_remote_active || slots_.empty())
			return -EINVAL;
		const int vrc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		if (n_items > n_hidden_)
			return -EINVAL;

		Pass passes[kMaxBatchSlots];
		for (uint32_t i = 0u; i < n_items; i++) {
			passes[i].slot = items[i].slot_id;
			passes[i].pos  = items[i].pos;
			passes[i].n    = 1u;
			passes[i].row0 = i;
		}
		return run_layer_split_moe_begin_impl(visit, passes, n_items, n_items, true, 0u,
						      items, remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_local(uint32_t visit, uint32_t n_tokens) override
	{
		if (experts_only_ || visit != split_visit_ || n_tokens != split_n_tokens_ ||
		    visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		split_local_ready_ = false;
		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;

			encode_moe_experts(enc, layers_[phys], scratch_.split_ffn_in, n_tokens,
					   scratch_.split_local_out);
			[enc endEncoding];
			if (enc_err_ != 0) {
				rc = enc_err_;
				enc_err_ = 0;
				return rc;
			}
			[cb commit];
			track_cb(cb);
			split_local_ready_ = true;
		}
		return 0;
	}

	int run_layer_split_moe_finish(uint32_t visit,
				       uint32_t n_tokens,
				       macrdna_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
		if (experts_only_ || !split_local_ready_ || visit != split_visit_ ||
		    depth_.visit_idx != visit || n_tokens != split_n_tokens_ ||
		    visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		const uint32_t d   = cfg_.d_model;
		const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
		const uint32_t P   = cfg_.inkling2.shortconv_kernel - 1u;
		const size_t nd    = static_cast<size_t>(n_tokens) * d;

		id<MTLBuffer> shared_mtl = nil;
		struct macrdna_metal_buf_info info{};
		if (has_remote) {
			if (!shared)
				return -EINVAL;
			int rc = macrdna_metal_buf_get_info(shared, &info);
			if (rc != 0 || (!info.mtl_buffer && !info.cpu_ptr))
				return rc != 0 ? rc : -EIO;
			const size_t out_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (out_offset > info.size || out_bytes > info.size - out_offset)
				return -EINVAL;
			if (wire_f32 && (out_offset & 3u) != 0u)
				return -EINVAL;
			if (!wire_f32 && (out_offset & 1u) != 0u)
				return -EINVAL;
			shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
			if (shared_mtl == nil) {
				/* Host-only fallback when no MTLBuffer wraps the shared slab. */
				rc = sync();
				if (rc != 0)
					return rc;
				std::vector<float> remote(nd);
				read_floats_wire(static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
						 remote.data(), nd, wire_f32);
				auto *loc = static_cast<float *>([scratch_.split_local_out contents]);
				for (size_t i = 0u; i < nd; i++)
					loc[i] += remote[i];
			}
		}

		const LayerGpu &lw = layers_[phys];
		PackedSteerMap packed_steer;
		{
			const int s_rc = prepare_steer_staging_split(visit, n_tokens, packed_steer);
			if (s_rc != 0)
				return s_rc;
		}
		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;

			if (has_remote && shared_mtl != nil) {
				if (wire_f32) {
					encode_add(enc, at(scratch_.split_local_out), at(shared_mtl, out_offset), nd);
				} else {
					CastWireParams cp{};
					cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
					cp.count       = static_cast<uint32_t>(nd);
					cp.pad         = 0u;
					[enc setComputePipelineState:pso_add_f16_];
					[enc setBuffer:shared_mtl offset:0 atIndex:0];
					[enc setBuffer:scratch_.split_local_out offset:0 atIndex:1];
					[enc setBytes:&cp length:sizeof(cp) atIndex:2];
					dispatch_1d(enc, pso_add_f16_, cp.count);
				}
			}

			const size_t ffn_hist_bytes = f32_bytes((2u * static_cast<size_t>(kvd) + d) * P);
			if (!split_batched_) {
				VisitGpu &vst = slots_[split_slot_id_][visit];
				encode_conv(enc, at(scratch_.split_local_out), d, n_tokens, lw.ffn_post_conv,
					    at(vst.conv, ffn_hist_bytes), Ref{}, 0u);
			} else {
				for (uint32_t i = 0u; i < n_tokens; i++) {
					VisitGpu &vst = slots_[split_batch_items_[i].slot_id][visit];
					encode_conv(enc, at(scratch_.split_local_out, f32_bytes(static_cast<size_t>(i) * d)),
						    d, 1u, lw.ffn_post_conv,
						    at(vst.conv, ffn_hist_bytes), Ref{}, 0u);
				}
			}
			encode_add(enc, at(scratch_.hidden), at(scratch_.split_local_out), nd);
			if (!packed_steer.empty())
				encode_scope_steering_split(enc, visit, n_tokens, packed_steer);
			[enc endEncoding];
			if (enc_err_ != 0) {
				rc = enc_err_;
				enc_err_ = 0;
				return rc;
			}
			const bool need_post_read =
				scope_wants_writes(n_tokens, split_batched_) ||
				scope_wants_lens(n_tokens, split_batched_);
			if (need_post_read) {
				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
				const auto *h_after = static_cast<const float *>([scratch_.hidden contents]);
				if (!split_batched_) {
					if (scope_plan_ && scope_capture_ && n_tokens > 0u) {
						const size_t t_off = static_cast<size_t>(n_tokens - 1u) * d;
						const float *h_before =
							(split_pre_hidden_.size() >= t_off + d)
								? (split_pre_hidden_.data() + t_off)
								: nullptr;
						scope_record_writes_and_lens(visit, h_before, h_after + t_off,
									     *scope_plan_, *scope_capture_);
					}
				} else {
					const size_t lim = std::min<size_t>(
						n_tokens, std::min(scope_batch_plans_.size(),
								   scope_batch_captures_.size()));
					for (size_t i = 0u; i < lim; i++) {
						if (!scope_batch_plans_[i] || !scope_batch_captures_[i])
							continue;
						const size_t t_off = i * d;
						const float *h_before =
							(split_pre_hidden_.size() >= t_off + d)
								? (split_pre_hidden_.data() + t_off)
								: nullptr;
						scope_record_writes_and_lens(visit, h_before, h_after + t_off,
									     *scope_batch_plans_[i],
									     *scope_batch_captures_[i]);
					}
				}
			} else {
				[cb commit];
				track_cb(cb);
			}
		}

		depth_.visit_idx = visit + 1u;
		prune_dead_loop_state(depth_, depth_.visit_idx);
		clear_split_state();
		return 0;
	}

	int run_moe_experts_from_shared(uint32_t visit,
					uint32_t n_tokens,
					macrdna_metal_buf_t *shared,
					size_t in_offset,
					size_t route_offset,
					size_t out_offset,
					bool wire_f32) override
	{
		clear_split_state();
		if (!shared || n_tokens == 0u || schedule_.empty() ||
		    visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const uint32_t d     = cfg_.d_model;
		const uint32_t top_k = cfg_.n_experts_used;
		const size_t nd      = static_cast<size_t>(n_tokens) * d;
		const size_t io_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));

		if (in_offset > info.size || io_bytes > info.size - in_offset ||
		    out_offset > info.size || io_bytes > info.size - out_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if ((route_offset & 3u) != 0u)
			return -EINVAL;
		if (wire_f32 && ((in_offset & 3u) != 0u || (out_offset & 3u) != 0u))
			return -EINVAL;
		if (!wire_f32 && ((in_offset & 1u) != 0u || (out_offset & 1u) != 0u))
			return -EINVAL;

		auto *base = static_cast<uint8_t *>(info.cpu_ptr);
		MoeRouteHeader hdr{};
		std::memcpy(&hdr, base + route_offset, sizeof(hdr));
		if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
			return -EINVAL;

		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		const LayerGpu &lw = layers_[phys];
		const uint8_t *rp = base + route_offset + sizeof(hdr);
		auto *dst_ids = static_cast<int32_t *>([scratch_.expert_ids contents]);
		auto *dst_wts = static_cast<float *>([scratch_.expert_weights contents]);
		std::memcpy(dst_ids, rp, route_entries * sizeof(int32_t));
		rp += route_entries * sizeof(int32_t);
		std::memcpy(dst_wts, rp, route_entries * sizeof(float));
		for (size_t i = 0u; i < route_entries; i++) {
			const int32_t eid = dst_ids[i];
			if (eid >= 0 && static_cast<size_t>(eid) < lw.host_down_scale.size())
				dst_wts[i] *= lw.host_down_scale[static_cast<size_t>(eid)];
		}

		id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		if (shared_mtl == nil)
			read_floats_wire(base + in_offset, static_cast<float *>([scratch_.split_ffn_in contents]),
					 nd, wire_f32);

		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			if (cb == nil)
				return -ENOMEM;

			if (wire_f32 && shared_mtl != nil) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:shared_mtl
					sourceOffset:static_cast<NSUInteger>(in_offset)
					    toBuffer:scratch_.split_ffn_in
				   destinationOffset:0u
						size:static_cast<NSUInteger>(io_bytes)];
				[blit endEncoding];
			}

			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			if (enc == nil)
				return -ENOMEM;

			if (!wire_f32 && shared_mtl != nil) {
				CastWireParams cp{};
				cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
				cp.count       = static_cast<uint32_t>(nd);
				cp.pad         = 0u;
				[enc setComputePipelineState:pso_unpack_f16_];
				[enc setBuffer:shared_mtl offset:0 atIndex:0];
				[enc setBuffer:scratch_.split_ffn_in offset:0 atIndex:1];
				[enc setBytes:&cp length:sizeof(cp) atIndex:2];
				dispatch_1d(enc, pso_unpack_f16_, cp.count);
			}

			encode_moe_experts(enc, lw, scratch_.split_ffn_in, n_tokens, scratch_.split_local_out);

			if (!wire_f32 && shared_mtl != nil) {
				CastWireParams cp{};
				cp.half_offset = static_cast<uint64_t>(out_offset >> 1);
				cp.count       = static_cast<uint32_t>(nd);
				cp.pad         = 0u;
				[enc setComputePipelineState:pso_pack_f16_];
				[enc setBuffer:scratch_.split_local_out offset:0 atIndex:0];
				[enc setBuffer:shared_mtl offset:0 atIndex:1];
				[enc setBytes:&cp length:sizeof(cp) atIndex:2];
				dispatch_1d(enc, pso_pack_f16_, cp.count);
			}

			[enc endEncoding];
			if (enc_err_ != 0) {
				rc = enc_err_;
				enc_err_ = 0;
				return rc;
			}

			if (wire_f32 && shared_mtl != nil) {
				id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
				if (blit == nil)
					return -ENOMEM;
				[blit copyFromBuffer:scratch_.split_local_out
					sourceOffset:0u
					    toBuffer:shared_mtl
				   destinationOffset:static_cast<NSUInteger>(out_offset)
						size:static_cast<NSUInteger>(io_bytes)];
				[blit endEncoding];
			}

			rc = commit_and_wait(cb);
			if (rc != 0)
				return rc;
		}
		if (shared_mtl == nil)
			write_floats_wire(base + out_offset,
					  static_cast<const float *>([scratch_.split_local_out contents]),
					  nd, wire_f32);
		return 0;
	}

	/* Prefill-decode layer-state export/import remains unsupported for inkling2_loop. */
	size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
	int export_layer_state(uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *, size_t) override
	{
		return -ENOTSUP;
	}
	int import_layer_state(uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *, size_t) override
	{
		return -ENOTSUP;
	}

	int sync() override
	{
		int rc = pending_error_ ? -EIO : 0;
		pending_error_ = false;
		@autoreleasepool {
			for (id<MTLCommandBuffer> cb : pending_cbs_) {
				[cb waitUntilCompleted];
				if ([cb status] != MTLCommandBufferStatusCompleted) {
					NSError *cb_err = [cb error];
					const char *desc = cb_err != nil
						? [[cb_err localizedDescription] UTF8String]
						: "unknown Metal command buffer error";
					std::fprintf(stderr,
						     "Inkling2MetalBackend: command buffer failed (status=%lu): %s\n",
						     static_cast<unsigned long>([cb status]), desc);
					rc = -EIO;
				}
				[cb release];
			}
			pending_cbs_.clear();
		}
		return rc;
	}

private:
	/* ------------------------------------------------------------------ */
	/* Pipelines                                                          */
	/* ------------------------------------------------------------------ */

	struct PsoSpec {
		const char *name;
		id<MTLComputePipelineState> Inkling2MetalBackend::*slot;
		NSUInteger min_threads; /* threadgroup size the dispatch geometry assumes */
	};

	static const std::vector<PsoSpec> &pso_table()
	{
		static const std::vector<PsoSpec> kTable = {
			{"ink2_copy_f32",               &Inkling2MetalBackend::pso_copy_,        1u},
			{"ink2_copy_bank",              &Inkling2MetalBackend::pso_copy_bank_,   1u},
			{"zero_f32",                    &Inkling2MetalBackend::pso_zero_f32_,    1u},
			{"rmsnorm",                     &Inkling2MetalBackend::pso_rmsnorm_,     256u},
			{"add_residual",                &Inkling2MetalBackend::pso_add_res_,     1u},
			{"pack_fp32_to_fp16",           &Inkling2MetalBackend::pso_pack_f16_,    1u},
			{"unpack_fp16_to_fp32",         &Inkling2MetalBackend::pso_unpack_f16_,  1u},
			{"add_fp16_to_fp32",            &Inkling2MetalBackend::pso_add_f16_,     1u},
			{"ink2_mix",                    &Inkling2MetalBackend::pso_mix_,         kMixThreads},
			{"ink2_ctrl_concat",            &Inkling2MetalBackend::pso_ctrl_concat_, kMixThreads},
			{"ink2_ctrl_apply",             &Inkling2MetalBackend::pso_ctrl_apply_,  kMixThreads},
			{"ink2_conv",                   &Inkling2MetalBackend::pso_conv_,        64u},
			{"ink2_qkrv_prep",              &Inkling2MetalBackend::pso_prep_,        128u},
			{"ink2_qkrv_kv_commit",         &Inkling2MetalBackend::pso_prep_commit_, 128u},
			{"ink2_attention",              &Inkling2MetalBackend::pso_attn_,        32u * kAttnSimdgroups},
			{"ink2_kv_commit",              &Inkling2MetalBackend::pso_commit_,      1u},
			{"ink2_router",                 &Inkling2MetalBackend::pso_router_,      128u},
			{"ink2_softcap",                &Inkling2MetalBackend::pso_softcap_,     1u},
			{"moe_group_tokens",            &Inkling2MetalBackend::pso_moe_group_,   256u},
			{"moe_gather_sorted_x",         &Inkling2MetalBackend::pso_moe_gather_,  256u},
			{"moe_ungroup_weighted_reduce", &Inkling2MetalBackend::pso_moe_ungroup_, 256u},
			{"scope_steer_apply_row",       &Inkling2MetalBackend::pso_scope_steer_, 256u},
		};
		return kTable;
	}

	id<MTLComputePipelineState> make_pso(const char *fn_name)
	{
		NSString *name = [NSString stringWithUTF8String:fn_name];
		id<MTLFunction> fn = [library_ newFunctionWithName:name];
		if (fn == nil) {
			std::fprintf(stderr, "Inkling2MetalBackend: kernel function '%s' not found\n", fn_name);
			return nil;
		}
		NSError *err = nil;
		id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&err];
		[fn release];
		if (pso == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String] : "unknown error";
			std::fprintf(stderr, "Inkling2MetalBackend: PSO '%s' failed: %s\n", fn_name, desc);
		}
		return pso;
	}

	int load_metallib_file(const std::string &path)
	{
		NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
		NSURL *url = (ns_path != nil) ? [NSURL fileURLWithPath:ns_path] : nil;
		if (url == nil)
			return -EINVAL;
		NSError *err = nil;
		library_ = [device_ newLibraryWithURL:url error:&err];
		if (library_ == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "metallib load failed";
			std::fprintf(stderr, "Inkling2MetalBackend: loading %s failed: %s\n", path.c_str(), desc);
			return -EINVAL;
		}
		return 0;
	}

	int compile_msl_source(const std::string &source, const std::string &label)
	{
		NSString *src = [[NSString alloc] initWithBytes:source.data()
							 length:source.size()
						       encoding:NSUTF8StringEncoding];
		if (src == nil)
			return -EINVAL;
		NSError *err = nil;
		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
		opts.languageVersion = MTLLanguageVersion3_1;
		library_ = [device_ newLibraryWithSource:src options:opts error:&err];
		[opts release];
		[src release];
		if (library_ == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "Metal library compile failed";
			std::fprintf(stderr, "Inkling2MetalBackend: compiling %s failed:\n%s\n",
				     label.c_str(), desc);
			return -EINVAL;
		}
		return 0;
	}

	int compile_embedded_source()
	{
		return compile_msl_source(
			std::string(reinterpret_cast<const char *>(kEmbeddedMetalOpsSource),
				    sizeof(kEmbeddedMetalOpsSource) - 1u),
			"<embedded metal_ops.metal>");
	}

	int compile_pipelines()
	{
		int rc = -ENOENT;
		const char *env_path = std::getenv("CINDER_METAL_KERNELS_PATH");
		if (env_path && env_path[0] != '\0') {
			const std::string p(env_path);
			if (ends_with(p, ".metallib")) {
				rc = load_metallib_file(p);
			} else {
				std::string src;
				if (!read_file_to_string(p, src)) {
					std::fprintf(stderr,
						     "Inkling2MetalBackend: failed reading CINDER_METAL_KERNELS_PATH '%s'\n",
						     p.c_str());
					return -ENOENT;
				}
				std::string expanded;
				rc = inline_local_metal_includes(src, p, expanded);
				if (rc == 0)
					rc = compile_msl_source(expanded, p);
			}
			if (rc != 0)
				return rc;
		} else {
			for (const auto &p : engine::metallib_candidates(engine::executable_dir(),
									"metal_ops.metallib")) {
				if (access(p.c_str(), R_OK) == 0 && load_metallib_file(p) == 0) {
					rc = 0;
					break;
				}
			}
			if (rc != 0) {
				rc = compile_embedded_source();
				if (rc != 0)
					return rc;
			}
		}

		for (const auto &spec : pso_table()) {
			this->*(spec.slot) = make_pso(spec.name);
			if (this->*(spec.slot) == nil ||
			    [this->*(spec.slot) maxTotalThreadsPerThreadgroup] < spec.min_threads) {
				std::fprintf(stderr,
					     "Inkling2MetalBackend: '%s' cannot run %lu threads per threadgroup\n",
					     spec.name, static_cast<unsigned long>(spec.min_threads));
				release_pipelines();
				return -EINVAL;
			}
		}

		load_metal4_library();
		rc = quant_reg_.init_pipelines(device_, library_, metal4_library_);
		if (rc != 0 && metal4_library_ != nil) {
			/* A companion library that does not match this build must not disable the backend. */
			metal4_status_ = "companion library rejected (incomplete or mismatched kernels)";
			[metal4_library_ release];
			metal4_library_ = nil;
			rc = quant_reg_.init_pipelines(device_, library_, nil);
		}
		if (rc != 0) {
			release_pipelines();
			return rc;
		}
		return 0;
	}

	/*
	 * Optional Metal 4 companion library (metal4_ops.metallib, -std=metal4.0) with the
	 * MetalPerformancePrimitives matmul2d kernels, same discovery order as the generic
	 * Metal backend. A missing library is not an error: the registry falls back to
	 * Metal 3.1 simdgroup_matrix kernels.
	 */
	void load_metal4_library()
	{
		metal4_library_ = nil;
		metal4_status_.clear();
#if defined(__MAC_26_0)
		if (@available(macOS 26.0, *)) {
			if (![device_ supportsFamily:MTLGPUFamilyApple10]) {
				metal4_status_ = "GPU does not support MTLGPUFamilyApple10";
				return;
			}
		} else {
			metal4_status_ = "requires macOS 26 or newer";
			return;
		}
#else
		metal4_status_ = "built with macOS SDK older than 26.0";
		return;
#endif
		/* An explicit CINDER_METAL4_METALLIB is the only candidate: a bad path is reported, never
		 * silently replaced by a library found elsewhere. */
		std::vector<std::string> candidates;
		const char *env_path = std::getenv("CINDER_METAL4_METALLIB");
		const bool explicit_path = env_path && env_path[0] != '\0';
		if (explicit_path)
			candidates.emplace_back(env_path);
		else
			candidates = engine::metallib_candidates(engine::executable_dir(),
								 "metal4_ops.metallib");

		for (const std::string &path : candidates) {
			if (access(path.c_str(), R_OK) != 0) {
				if (explicit_path)
					metal4_status_ = "CINDER_METAL4_METALLIB '" + path + "' is not readable";
				continue;
			}
			NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
			NSURL *url = (ns_path != nil) ? [NSURL fileURLWithPath:ns_path] : nil;
			if (url == nil)
				continue;
			NSError *err = nil;
			id<MTLLibrary> lib = [device_ newLibraryWithURL:url error:&err];
			if (lib != nil) {
				metal4_library_ = lib;
				return;
			}
			metal4_status_ = "loading " + path + " failed: " +
					 (err != nil ? [[err localizedDescription] UTF8String] : "unknown error");
		}
		if (metal4_status_.empty())
			metal4_status_ = "metal4_ops.metallib not found";
	}

	void release_pipelines()
	{
		quant_reg_.release_pipelines();
		for (const auto &spec : pso_table())
			release_pso(this->*(spec.slot));
	}

	/* ------------------------------------------------------------------ */
	/* Buffers and command buffers                                        */
	/* ------------------------------------------------------------------ */

	id<MTLBuffer> alloc_buf(size_t bytes)
	{
		return [device_ newBufferWithLength:static_cast<NSUInteger>(bytes > 0u ? bytes : 16u)
					    options:MTLResourceStorageModeShared];
	}

	id<MTLBuffer> alloc_zero_buf(size_t bytes)
	{
		id<MTLBuffer> b = alloc_buf(bytes);
		if (b != nil)
			std::memset([b contents], 0, bytes > 0u ? bytes : 16u);
		return b;
	}

	id<MTLBuffer> upload_bytes(const void *data, size_t bytes)
	{
		if (!data || bytes == 0u)
			return nil;
		return [device_ newBufferWithBytes:data
					    length:static_cast<NSUInteger>(bytes)
					   options:MTLResourceStorageModeShared];
	}

	void prune_completed_cbs()
	{
		size_t write_idx = 0u;
		for (size_t i = 0u; i < pending_cbs_.size(); i++) {
			id<MTLCommandBuffer> cb = pending_cbs_[i];
			const MTLCommandBufferStatus st = [cb status];
			if (st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError) {
				if (st == MTLCommandBufferStatusError) {
					@autoreleasepool {
						NSError *cb_err = [cb error];
						const char *desc = cb_err != nil
							? [[cb_err localizedDescription] UTF8String]
							: "unknown Metal command buffer error";
						std::fprintf(stderr,
							     "Inkling2MetalBackend: async command buffer error: %s\n",
							     desc);
					}
					pending_error_ = true;
				}
				[cb release];
			} else {
				pending_cbs_[write_idx++] = cb;
			}
		}
		pending_cbs_.resize(write_idx);
	}

	void track_cb(id<MTLCommandBuffer> cb)
	{
		prune_completed_cbs();
		if (cb != nil)
			pending_cbs_.push_back([cb retain]);
	}

	int commit_and_wait(id<MTLCommandBuffer> cb)
	{
		[cb commit];
		track_cb(cb);
		return sync();
	}

	/* ------------------------------------------------------------------ */
	/* Weights                                                            */
	/* ------------------------------------------------------------------ */

	/* The kernel capacities every configuration must respect. */
	static int check_kernel_limits(const ModelConfig &cfg)
	{
		const Inkling2Params &ik = cfg.inkling2;
		const uint32_t n_blocks = (ik.attn_res_block > 0u)
						  ? ceil_div(cfg.n_layers, ik.attn_res_block)
						  : 0u;
		bool ok = cfg.n_layers > 0u &&
			  ik.loop_start <= ik.loop_end && ik.loop_end <= cfg.n_layers &&
			  cfg.n_heads > 0u && cfg.n_kv_heads > 0u && (cfg.n_heads % cfg.n_kv_heads) == 0u &&
			  cfg.head_dim > 0u && (cfg.head_dim % 4u) == 0u && cfg.head_dim <= kMaxHeadDim &&
			  ik.rel_dim > 0u && ik.rel_dim <= kMaxRelDim &&
			  ik.shortconv_kernel >= 2u && ik.shortconv_kernel <= kMaxConvTaps &&
			  cfg.n_experts > 0u && cfg.n_experts <= kMaxExperts &&
			  cfg.n_experts_used > 0u && cfg.n_experts_used <= std::min(kMaxTopK, cfg.n_experts) &&
			  ik.attn_res_block > 0u && n_blocks + 1u <= kMaxMixStates &&
			  ik.sliding_window > 0u && ik.log_scale_floor > 0u && ik.loop_passes > 0u &&
			  ik.loop_gate_rank > 0u && cfg.d_model > 0u && cfg.d_ff_expert > 0u &&
			  ik.situ_beta != 0.0f && ik.situ_linear_beta != 0.0f &&
			  cfg.vocab_size > 0u && cfg.vocab_size <= ik.vocab_padded;
		if (!ok) {
			std::fprintf(stderr,
				     "Inkling2MetalBackend: configuration exceeds the Metal kernel limits "
				     "(head_dim %% 4 == 0 and <= %u, rel_dim <= %u, conv taps in [2, %u], "
				     "experts <= %u, top_k <= %u, block states < %u)\n",
				     kMaxHeadDim, kMaxRelDim, kMaxConvTaps, kMaxExperts, kMaxTopK,
				     kMaxMixStates);
			return -ENOTSUP;
		}
		return 0;
	}

	int upload_vector(const std::vector<float> &v, id<MTLBuffer> &out)
	{
		release_buf(out);
		if (v.empty())
			return -EINVAL;
		out = upload_bytes(v.data(), v.size() * sizeof(float));
		return out != nil ? 0 : -ENOMEM;
	}

	/* Matrix [K = dims[0], dims[1] rows]; `rows` (when non-zero) limits the rows computed. */
	int upload_matrix(const TensorView &tv, MetalWeight &out, uint32_t rows = 0u)
	{
		out.release();
		if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		int rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						    static_cast<uint32_t>(tv.dims[1]), false);
		if (rc != 0)
			return rc;

		out.format         = wb.format;
		out.type           = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
		out.n_planes       = wb.n_planes;
		out.bits           = wb.bits;
		out.group_size     = wb.group_size;
		out.format_flags   = wb.format_flags;
		out.format_meta[0] = wb.format_meta[0];
		out.format_meta[1] = wb.format_meta[1];
		out.K              = static_cast<uint32_t>(tv.dims[0]);
		out.R              = rows != 0u ? rows : static_cast<uint32_t>(tv.dims[1]);

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t total_bytes = 0u;
			if (!pl.data || weight_plane_byte_span(pl, tv.dims[1], false, total_bytes) != 0 ||
			    total_bytes == 0u || total_bytes > std::numeric_limits<size_t>::max()) {
				out.release();
				return -EINVAL;
			}
			id<MTLBuffer> buf = upload_bytes(pl.data, static_cast<size_t>(total_bytes));
			if (buf == nil) {
				out.release();
				return -ENOMEM;
			}
			out.bufs[p]           = buf;
			out.plane_dtypes[p]   = pl.dtype;
			out.plane_layouts[p]  = pl.layout;
			out.row_bytes[p]      = pl.row_bytes;
			out.plane_bytes[p]    = static_cast<size_t>(total_bytes);
			out.tile_r[p]         = pl.tile_r;
			out.tile_k[p]         = pl.tile_k;
			out.tile_row_phase[p] = pl.tile_row_phase;
		}
		if (!quant_reg_.supports_weight(out)) {
			out.release();
			return -ENOTSUP;
		}
		return 0;
	}

	/* Expert slice [exp_start, exp_end) of a 3D tensor [K, R, n_experts]. */
	int upload_experts(const TensorView &tv, MetalExpertWeight &out,
			   uint32_t exp_start, uint32_t exp_end)
	{
		out.release();
		if (exp_start == exp_end)
			return 0;
		if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u || tv.dims[2] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[2] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const uint32_t total_exp = static_cast<uint32_t>(tv.dims[2]);
		if (exp_start > exp_end || exp_end > total_exp)
			return -EINVAL;
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		int rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						    static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;

		const uint32_t n_local = exp_end - exp_start;
		out.format         = wb.format;
		out.type           = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
		out.n_planes       = wb.n_planes;
		out.bits           = wb.bits;
		out.group_size     = wb.group_size;
		out.format_flags   = wb.format_flags;
		out.format_meta[0] = wb.format_meta[0];
		out.format_meta[1] = wb.format_meta[1];
		out.K              = static_cast<uint32_t>(tv.dims[0]);
		out.R              = static_cast<uint32_t>(tv.dims[1]);
		out.n_experts      = n_local;

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, slice_bytes = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], exp_start, n_local, exp_stride,
							   byte_off, slice_bytes) != 0 ||
			    slice_bytes == 0u) {
				out.release();
				return -EINVAL;
			}
			id<MTLBuffer> buf = upload_bytes(pl.data + byte_off, slice_bytes);
			if (buf == nil) {
				out.release();
				return -ENOMEM;
			}
			out.bufs[p]          = buf;
			out.plane_dtypes[p]  = pl.dtype;
			out.plane_layouts[p] = pl.layout;
			out.row_bytes[p]     = pl.row_bytes;
			out.plane_bytes[p]   = slice_bytes;
			out.tile_r[p]        = pl.tile_r;
			out.tile_k[p]        = pl.tile_k;
			out.expert_stride[p] = exp_stride;
		}
		if (!quant_reg_.supports_expert_weight(out)) {
			out.release();
			return -ENOTSUP;
		}
		return 0;
	}

	int upload_layer(uint32_t l, const Inkling2LayerWeights &src)
	{
		LayerGpu &lw = layers_[l];
		lw.swa             = src.swa;
		lw.has_loop        = src.has_loop;
		lw.rel_extent      = src.rel_extent;
		lw.attn_res_nq     = src.attn_res_nq;
		lw.host_down_scale = src.down_scale;

		int rc = 0;
		auto chk = [&](int v) {
			if (rc == 0)
				rc = v;
		};
		if (!experts_only_) {
			chk(upload_matrix(src.wq, lw.wq));
			chk(upload_matrix(src.wk, lw.wk));
			chk(upload_matrix(src.wv, lw.wv));
			chk(upload_matrix(src.wo, lw.wo));
			chk(upload_matrix(src.wgate, lw.wgate));
			chk(upload_matrix(src.wrel, lw.wrel));
			chk(upload_matrix(src.wsink, lw.wsink));
			chk(upload_matrix(src.router, lw.router));
			if (!src.swa) {
				chk(upload_matrix(src.k_conv_proj, lw.k_conv_proj));
				chk(upload_matrix(src.v_conv_proj, lw.v_conv_proj));
			}
		}
		if (exp_start_ < exp_end_) {
			chk(upload_experts(src.gate_up_exps, lw.gate_up, exp_start_, exp_end_));
			chk(upload_experts(src.down_exps, lw.down, exp_start_, exp_end_));
		}
		if (rc != 0)
			return rc;
		if (exp_start_ < exp_end_) {
			/* The registry must offer the SiTU gate/up kernel for this expert format. */
			const MetalQuantOps *ops = quant_reg_.find_ops(lw.gate_up.format);
			if (!ops || !ops->encode_moe_gate_up_situ)
				return -ENOTSUP;
		}

		chk(upload_vector(src.gate_up_scale, lw.gate_up_scale));
		chk(upload_vector(src.down_scale, lw.down_scale));
		if (experts_only_)
			return rc;

		std::vector<float> in_norms;
		if (src.swa) {
			for (uint32_t j = 0u; j < 3u; j++)
				in_norms.insert(in_norms.end(), src.attn_norm.begin(), src.attn_norm.end());
		} else {
			in_norms = src.q_inp_norm;
			in_norms.insert(in_norms.end(), src.k_inp_norm.begin(), src.k_inp_norm.end());
			in_norms.insert(in_norms.end(), src.v_inp_norm.begin(), src.v_inp_norm.end());
		}
		chk(upload_vector(in_norms, lw.in_norm_w));
		chk(upload_vector(src.q_clip, lw.q_clip));
		chk(upload_vector(src.rel_clip, lw.rel_clip));
		chk(upload_vector(src.rel_bias, lw.rel_bias));
		chk(upload_vector(src.k_conv, lw.k_conv));
		chk(upload_vector(src.v_conv, lw.v_conv));
		chk(upload_vector(src.attn_post_conv, lw.attn_post_conv));
		chk(upload_vector(src.ffn_post_conv, lw.ffn_post_conv));
		if (src.attn_res_nq > 0u)
			chk(upload_vector(src.attn_res_query, lw.attn_res_query));
		chk(upload_vector(src.ffn_res_query, lw.ffn_res_query));
		chk(upload_vector(src.ffn_norm, lw.ffn_norm));
		chk(upload_vector(src.router_bias, lw.router_bias));
		if (src.has_loop) {
			chk(upload_vector(src.msg_query, lw.msg_query));
			for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
				chk(upload_matrix(src.ctrl_down[c], lw.ctrl_down[c]));
				chk(upload_matrix(src.ctrl_gain[c], lw.ctrl_gain[c]));
				chk(upload_matrix(src.ctrl_forget[c], lw.ctrl_forget[c]));
			}
		}
		return rc;
	}

	int upload_weights(const Inkling2Weights &w)
	{
		int rc = 0;
		if (has_embed_) {
			rc = upload_matrix(w.token_embd, token_embd_);
			if (rc == 0)
				rc = upload_vector(w.token_embd_norm, embd_norm_w_);
		}
		if (rc == 0 && has_head_) {
			rc = upload_vector(w.output_norm, output_norm_w_);
			if (rc == 0)
				rc = upload_vector(w.output_res_query, output_res_query_);
			/* Only the unpadded vocabulary rows are computed. */
			if (rc == 0)
				rc = upload_matrix(w.lm_head, lm_head_, cfg_.vocab_size);
		}
		if (rc == 0 && !experts_only_) {
			const std::vector<float> ones(cfg_.d_model, 1.0f);
			rc = upload_vector(ones, ones_);
			if (rc == 0) {
				const std::vector<float> ones_exp(cfg_.n_experts, 1.0f);
				rc = upload_vector(ones_exp, ones_exp_);
			}
		}
		if (rc != 0)
			return rc;
		layers_.assign(cfg_.n_layers, LayerGpu{});
		for (uint32_t l = layer_start_; l < layer_end_ && rc == 0; l++)
			rc = upload_layer(l, w.layers[l]);
		return rc;
	}

	void clear_weights()
	{
		token_embd_.release();
		lm_head_.release();
		release_buf(embd_norm_w_);
		release_buf(output_norm_w_);
		release_buf(output_res_query_);
		release_buf(ones_);
		release_buf(ones_exp_);
		for (LayerGpu &lw : layers_)
			lw.release();
		layers_.clear();
	}

	void clear_state()
	{
		for (auto &slot : slots_) {
			for (VisitGpu &st : slot)
				release_buf(st.conv);
		}
		slots_.clear();
		for (id<MTLBuffer> &b : kv_k_)
			release_buf(b);
		for (id<MTLBuffer> &b : kv_v_)
			release_buf(b);
		kv_k_.clear();
		kv_v_.clear();
		release_buf(block_table_buf_);
		kv_.clear();
		max_slots_   = 0u;
		max_seq_len_ = 0u;
	}

	/*
	 * Mirrors the host block tables of the full-attention visits into block_table_buf_. The device reads
	 * them while a queued forward runs, so the tables are only rewritten once the queue has drained.
	 */
	int sync_block_tables()
	{
		if (!kv_.has_pool())
			return 0;
		KvBlockPool &pool = kv_.pool();
		if (!pool.any_dirty())
			return 0;
		if (block_table_buf_ == nil)
			return -EINVAL;
		const int rc = sync();
		if (rc != 0)
			return rc;
		auto *dst = static_cast<uint32_t *>([block_table_buf_ contents]);
		const uint32_t *src = pool.block_table_data();
		const uint32_t stride = pool.max_blocks_per_slot();
		for (uint32_t s = 0u; s < pool.max_slots(); s++) {
			uint32_t lo = 0u, hi = 0u;
			if (pool.slot_dirty_range(s, lo, hi)) {
				const size_t off = static_cast<size_t>(s) * stride + lo;
				std::memcpy(dst + off, src + off, static_cast<size_t>(hi - lo) * sizeof(uint32_t));
			}
		}
		pool.clear_dirty();
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Scratch                                                            */
	/* ------------------------------------------------------------------ */

	int ensure_scratch(uint32_t n_tokens)
	{
		if (n_tokens <= scratch_.cap)
			return 0;
		/* In-flight forward work may still read the old buffers: surface its failure instead of dropping it. */
		const int src = sync();
		if (src != 0)
			return src;
		scratch_.release();

		const uint32_t cap = std::max({n_tokens, 128u, max_slots_});
		const Inkling2Params &ik = cfg_.inkling2;
		const size_t d    = cfg_.d_model;
		const size_t qd   = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
		const size_t kvd  = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
		const size_t n_blocks = ceil_div(cfg_.n_layers, ik.attn_res_block);
		const size_t K    = ik.shortconv_kernel;
		const size_t nd   = static_cast<size_t>(cap) * d;
		const size_t rank = ik.loop_gate_rank;
		const uint32_t n_local = exp_end_ - exp_start_;

		Scratch &s = scratch_;
		s.cap = cap;
		bool ok = true;
		auto f32 = [&](id<MTLBuffer> &dst, size_t elems) {
			dst = alloc_buf(f32_bytes(elems));
			ok = ok && dst != nil;
		};

		/* MoE + split-MoE buffers (needed in both full and experts_only modes). */
		f32(s.split_ffn_in, nd);
		f32(s.split_local_out, nd);
		s.expert_ids = alloc_buf(static_cast<size_t>(cap) * cfg_.n_experts_used * sizeof(int32_t));
		f32(s.expert_weights, static_cast<size_t>(cap) * cfg_.n_experts_used);
		f32(s.moe_act, static_cast<size_t>(cap) * cfg_.n_experts_used * cfg_.d_ff_expert);
		ok = ok && s.expert_ids != nil;

		if (n_local > 0u && n_local <= METAL_MOE_GROUP_MAX_LOCAL_EXPERTS) {
			const size_t max_rows  = static_cast<size_t>(cap) * cfg_.n_experts_used;
			const uint32_t max_tiles = moe_max_group_tiles(
				cap, cfg_.n_experts_used, n_local, METAL_MATMUL_BM_MMA);
			s.moe_expert_offsets = alloc_buf((static_cast<size_t>(n_local) + 1u) * sizeof(uint32_t));
			s.moe_tile_offsets   = alloc_buf((static_cast<size_t>(n_local) + 1u) * sizeof(uint32_t));
			s.moe_sorted_idx     = alloc_buf(max_rows * sizeof(uint32_t));
			s.moe_tok_slot       = alloc_buf(max_rows * sizeof(uint32_t));
			s.moe_tile_map       = alloc_buf(static_cast<size_t>(std::max(1u, max_tiles)) *
							 sizeof(MetalMoeTileDesc));
			s.moe_indirect       = alloc_buf(sizeof(MetalMoeIndirectArgs));
			f32(s.moe_sorted_x, max_rows * d);
			s.moe_group_experts_cap = n_local;
			ok = ok && s.moe_expert_offsets != nil && s.moe_tile_offsets != nil &&
			     s.moe_sorted_idx != nil && s.moe_tok_slot != nil &&
			     s.moe_tile_map != nil && s.moe_indirect != nil;
		}

		if (!experts_only_) {
			f32(s.hidden, nd);
			for (uint32_t i = 0u; i < 3u; i++)
				f32(s.x[i], nd);
			f32(s.blk, n_blocks * nd);
			f32(s.bank, n_blocks * nd);
			f32(s.bank_out, nd);
			f32(s.prelude_x, nd);
			f32(s.in_buf, 3u * nd);
			f32(s.mixed, 3u * nd);
			f32(s.msgs, 4u * nd);
			f32(s.ctrl_g, 6u * nd);
			for (uint32_t i = 0u; i < 3u; i++) {
				f32(s.ctrl_low[i], static_cast<size_t>(cap) * rank);
				f32(s.ctrl_gain[i], nd);
				f32(s.ctrl_forget[i], nd);
			}
			f32(s.q, static_cast<size_t>(cap) * qd);
			f32(s.k, static_cast<size_t>(cap) * kvd);
			f32(s.v, static_cast<size_t>(cap) * kvd);
			f32(s.rel, static_cast<size_t>(cap) * cfg_.n_heads * ik.rel_dim);
			f32(s.sink, static_cast<size_t>(cap) * cfg_.n_heads);
			f32(s.gate, static_cast<size_t>(cap) * qd);
			f32(s.dyn_k, static_cast<size_t>(cap) * K * cfg_.n_kv_heads);
			f32(s.dyn_v, static_cast<size_t>(cap) * K * cfg_.n_kv_heads);
			f32(s.att, static_cast<size_t>(cap) * qd);
			/* Staged K / V rows of a chunk use the cache row format, so they follow the KV types. */
			const size_t k_rb = kv_.configured() ? kv_.k_row_bytes()
							    : kv_row_bytes(KvCacheType::F16, cfg_.head_dim);
			const size_t v_rb = kv_.configured() ? kv_.v_row_bytes()
							    : kv_row_bytes(KvCacheType::F16, cfg_.head_dim);
			s.kc = alloc_buf(static_cast<size_t>(cap) * cfg_.n_kv_heads * k_rb);
			s.vc = alloc_buf(static_cast<size_t>(cap) * cfg_.n_kv_heads * v_rb);
			f32(s.router_logits, static_cast<size_t>(cap) * cfg_.n_experts);
			f32(s.head_h, nd);
			ok = ok && s.kc != nil && s.vc != nil;
		}
		if (!ok) {
			s.release();
			return -ENOMEM;
		}
		n_hidden_ = 0u;
		depth_.clear();
		clear_split_state();
		return 0;
	}

	int ensure_logits(size_t bytes)
	{
		if (logits_buf_ != nil && [logits_buf_ length] >= bytes)
			return 0;
		/* In-flight forward work may still read the old buffer: surface its failure instead of dropping it. */
		const int src = sync();
		if (src != 0)
			return src;
		release_buf(logits_buf_);
		logits_buf_ = alloc_buf(bytes);
		return logits_buf_ != nil ? 0 : -ENOMEM;
	}

	/* ------------------------------------------------------------------ */
	/* Kernel encoders (all append to the active compute encoder)          */
	/* ------------------------------------------------------------------ */

	void note_error(int rc, const char *what)
	{
		std::fprintf(stderr, "Inkling2MetalBackend: %s failed (rc=%d)\n", what, rc);
		if (enc_err_ == 0)
			enc_err_ = rc != 0 ? rc : -EIO;
	}

	static void dispatch_1d(id<MTLComputeCommandEncoder> enc,
				id<MTLComputePipelineState> pso,
				uint32_t count)
	{
		if (count == 0u)
			return;
		NSUInteger tg = std::min<NSUInteger>(256u, std::max<NSUInteger>(1u, [pso maxTotalThreadsPerThreadgroup]));
		tg = std::min<NSUInteger>(tg, count);
		[enc dispatchThreads:MTLSizeMake(count, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	size_t block_stride() const { return static_cast<size_t>(scratch_.cap) * cfg_.d_model; }

	void encode_copy(id<MTLComputeCommandEncoder> enc, Ref src, Ref dst, size_t count)
	{
		if (count == 0u)
			return;
		ElemParams p{static_cast<uint32_t>(count)};
		[enc setComputePipelineState:pso_copy_];
		[enc setBuffer:src.b offset:src.off atIndex:0];
		[enc setBuffer:dst.b offset:dst.off atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_copy_, p.count);
	}

	/* Coalesced copy of n_blocks strided [count] slices in a single dispatch. */
	void encode_copy_bank(id<MTLComputeCommandEncoder> enc,
			      Ref src, size_t src_stride,
			      Ref dst, size_t dst_stride,
			      size_t count, uint32_t n_blocks)
	{
		if (count == 0u || n_blocks == 0u)
			return;
		Ink2CopyBankParams p{};
		p.src_stride = static_cast<uint64_t>(src_stride);
		p.dst_stride = static_cast<uint64_t>(dst_stride);
		p.count      = static_cast<uint32_t>(count);
		p.n_blocks   = n_blocks;
		[enc setComputePipelineState:pso_copy_bank_];
		[enc setBuffer:src.b offset:src.off atIndex:0];
		[enc setBuffer:dst.b offset:dst.off atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		NSUInteger tg = std::min<NSUInteger>(256u, std::max<NSUInteger>(1u, [pso_copy_bank_ maxTotalThreadsPerThreadgroup]));
		tg = std::min<NSUInteger>(tg, p.count);
		[enc dispatchThreads:MTLSizeMake(p.count, n_blocks, 1u)
		 threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
	}

	void encode_zero(id<MTLComputeCommandEncoder> enc, Ref dst, size_t count)
	{
		if (count == 0u)
			return;
		ElemParams p{static_cast<uint32_t>(count)};
		[enc setComputePipelineState:pso_zero_f32_];
		[enc setBuffer:dst.b offset:dst.off atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		dispatch_1d(enc, pso_zero_f32_, p.count);
	}

	/* out = rmsnorm(x) * w[w_off ...] row by row; x and out may alias. */
	void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, Ref x, id<MTLBuffer> w, Ref out,
			    uint32_t n_rows, uint32_t dim, float eps, size_t w_off = 0u)
	{
		if (n_rows == 0u || dim == 0u)
			return;
		RmsNormParams p{};
		p.n_rows        = n_rows;
		p.dim           = dim;
		p.eps           = eps;
		p.x_elem_offset = 0u;
		[enc setComputePipelineState:pso_rmsnorm_];
		[enc setBuffer:x.b offset:x.off atIndex:0];
		[enc setBuffer:w offset:w_off atIndex:1];
		[enc setBuffer:out.b offset:out.off atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(n_rows, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(dim <= 128u ? 128u : 256u, 1u, 1u)];
	}

	void encode_add(id<MTLComputeCommandEncoder> enc, Ref h, Ref delta, size_t count)
	{
		ElemParams p{static_cast<uint32_t>(count)};
		[enc setComputePipelineState:pso_add_res_];
		[enc setBuffer:h.b offset:h.off atIndex:0];
		[enc setBuffer:delta.b offset:delta.off atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		dispatch_1d(enc, pso_add_res_, p.count);
	}

	void mm(id<MTLComputeCommandEncoder> enc, Ref x, uint32_t n, const MetalWeight &w, id<MTLBuffer> y)
	{
		const int rc = quant_reg_.encode_matmul(enc, x.b, x.off, n, w, nil, dummy_buf_, y, matmul_path_);
		if (rc != 0)
			note_error(rc, "encode_matmul");
	}

	/*
	 * Depth mix of `nb` block states (slot stride `slot_stride` elements, starting at
	 * `blocks`) plus norm(cur) for tokens [tok_off, tok_off + n): out[qi][t], optionally
	 * RMS-normalized with norm_w[qi] (norm_w nil: raw mix).
	 */
	void encode_mix(id<MTLComputeCommandEncoder> enc, Ref blocks, size_t slot_stride, uint32_t nb,
			Ref cur, uint32_t tok_off, uint32_t n, Ref queries, uint32_t nq,
			id<MTLBuffer> norm_w, Ref out)
	{
		const uint32_t d = cfg_.d_model;
		Ink2MixParams p{};
		p.slot_stride = slot_stride;
		p.d           = d;
		p.n           = n;
		p.tok_off     = tok_off;
		p.nb          = nb;
		p.nq          = nq;
		p.fuse_norm   = (norm_w != nil) ? 1u : 0u;
		p.mix_eps     = kMixNormEps;
		p.norm_eps    = cfg_.rms_eps;
		p.scale       = 1.0f / std::sqrt(static_cast<float>(d));
		[enc setComputePipelineState:pso_mix_];
		[enc setBuffer:blocks.b offset:blocks.off atIndex:0];
		[enc setBuffer:cur.b offset:cur.off atIndex:1];
		[enc setBuffer:queries.b offset:queries.off atIndex:2];
		[enc setBuffer:(norm_w != nil ? norm_w : dummy_buf_) offset:0 atIndex:3];
		[enc setBuffer:out.b offset:out.off atIndex:4];
		[enc setBytes:&p length:sizeof(p) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(nq, n, 1u)
		    threadsPerThreadgroup:MTLSizeMake(kMixThreads, 1u, 1u)];
	}

	/*
	 * nj message controllers starting at controller index `ctrl0`. Controller j reads the
	 * pre-control input cur + j * cur_stride and its message msgs[ctrl0 + j], and writes the
	 * RMS-normalized controlled input (norm_w[j]) to out[j].
	 */
	void encode_controllers(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw, uint32_t ctrl0,
				uint32_t nj, uint32_t n, Ref cur, size_t cur_stride_elems,
				id<MTLBuffer> norm_w, Ref out)
	{
		const uint32_t d = cfg_.d_model;
		const size_t nd = static_cast<size_t>(n) * d;
		Ink2CtrlParams p{};
		p.d          = d;
		p.n          = n;
		p.nj         = nj;
		p.cur_stride = static_cast<uint32_t>(cur_stride_elems);
		p.msg_stride = static_cast<uint32_t>(nd);
		p.eps        = kMixNormEps;
		[enc setComputePipelineState:pso_ctrl_concat_];
		[enc setBuffer:cur.b offset:cur.off atIndex:0];
		[enc setBuffer:scratch_.msgs offset:f32_bytes(ctrl0 * nd) atIndex:1];
		[enc setBuffer:scratch_.ctrl_g offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(n, nj, 1u)
		    threadsPerThreadgroup:MTLSizeMake(kMixThreads, 1u, 1u)];

		for (uint32_t j = 0u; j < nj; j++) {
			const uint32_t c = ctrl0 + j;
			mm(enc, at(scratch_.ctrl_g, f32_bytes(static_cast<size_t>(j) * 2u * nd)), n,
			   lw.ctrl_down[c], scratch_.ctrl_low[j]);
			mm(enc, at(scratch_.ctrl_low[j]), n, lw.ctrl_gain[c], scratch_.ctrl_gain[j]);
			mm(enc, at(scratch_.ctrl_low[j]), n, lw.ctrl_forget[c], scratch_.ctrl_forget[j]);

			Ink2CtrlParams ap = p;
			ap.nj  = 1u;
			ap.eps = cfg_.rms_eps; /* the fused output norm stands in for norm_rows() after control() */
			[enc setComputePipelineState:pso_ctrl_apply_];
			[enc setBuffer:cur.b offset:cur.off + f32_bytes(j * cur_stride_elems) atIndex:0];
			[enc setBuffer:scratch_.msgs offset:f32_bytes(c * nd) atIndex:1];
			[enc setBuffer:scratch_.ctrl_gain[j] offset:0 atIndex:2];
			[enc setBuffer:scratch_.ctrl_forget[j] offset:0 atIndex:3];
			[enc setBuffer:norm_w offset:f32_bytes(static_cast<size_t>(j) * d) atIndex:4];
			[enc setBuffer:out.b offset:out.off + f32_bytes(j * nd) atIndex:5];
			[enc setBytes:&ap length:sizeof(ap) atIndex:6];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(kMixThreads, 1u, 1u)];
		}
	}

	void encode_conv(id<MTLComputeCommandEncoder> enc, Ref x, uint32_t channels, uint32_t n,
			 id<MTLBuffer> w, Ref hist, Ref dyn, uint32_t dyn_heads)
	{
		const uint32_t K = cfg_.inkling2.shortconv_kernel;
		Ink2ConvParams p{};
		p.C         = channels;
		p.n         = n;
		p.K         = K;
		p.x_stride  = channels;
		p.dyn_heads = dyn_heads;
		p.dyn_stride = dyn_heads * K;
		p.norm      = 1.0f / std::sqrt(static_cast<float>((dyn_heads != 0u ? 2u : 1u) * K + 1u));
		[enc setComputePipelineState:pso_conv_];
		[enc setBuffer:x.b offset:x.off atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:hist.b offset:hist.off atIndex:2];
		[enc setBuffer:(dyn.b != nil ? dyn.b : dummy_buf_) offset:dyn.off atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreads:MTLSizeMake(channels, 1u, 1u)
		 threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(64u, channels), 1u, 1u)];
	}

	void encode_router(id<MTLComputeCommandEncoder> enc, const LayerGpu &lw,
			   uint32_t n, bool fold_down_scale)
	{
		Ink2RouterParams rp{};
		rp.n             = n;
		rp.n_experts     = cfg_.n_experts;
		rp.top_k         = cfg_.n_experts_used;
		rp.norm_weights  = cfg_.expert_weights_norm ? 1u : 0u;
		rp.weights_scale = cfg_.expert_weights_scale;
		rp.norm_eps      = kRouterNormEps;
		[enc setComputePipelineState:pso_router_];
		[enc setBuffer:scratch_.router_logits offset:0 atIndex:0];
		[enc setBuffer:lw.router_bias offset:0 atIndex:1];
		[enc setBuffer:(fold_down_scale ? lw.down_scale : ones_exp_) offset:0 atIndex:2];
		[enc setBuffer:scratch_.expert_ids offset:0 atIndex:3];
		[enc setBuffer:scratch_.expert_weights offset:0 atIndex:4];
		[enc setBytes:&rp length:sizeof(rp) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(ceil_div(n, 4u), 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	/*
	 * Token-grouped SiTU MoE prefill for n_tokens >= kMoeGroupMinTokens when
	 * matmul_path != Scalar. Uses zero-sync moe_group_tokens -> moe_gather_sorted_x ->
	 * encode_moe_grouped_gate_up_situ -> encode_moe_grouped_down ->
	 * moe_ungroup_weighted_reduce. expert_weights already holds down_scale-folded weights.
	 */
	bool encode_moe_grouped_experts(id<MTLComputeCommandEncoder> enc,
					const LayerGpu &lw,
					id<MTLBuffer> x_buf,
					uint32_t n_tokens,
					id<MTLBuffer> out_buf)
	{
		const MatmulPath path    = active_matmul_path();
		const uint32_t   n_local = exp_end_ - exp_start_;
		const uint32_t   top_k   = cfg_.n_experts_used;
		const uint32_t   d_ff    = cfg_.d_ff_expert;
		const uint32_t   d_model = cfg_.d_model;
		if (n_tokens < kMoeGroupMinTokens || path == MatmulPath::Scalar || top_k == 0u ||
		    n_local == 0u || n_local > METAL_MOE_GROUP_MAX_LOCAL_EXPERTS ||
		    n_local > scratch_.moe_group_experts_cap ||
		    scratch_.moe_sorted_x == nil || n_tokens > scratch_.cap)
			return false;
		if (!quant_reg_.supports_grouped_moe_situ(lw.gate_up.format) ||
		    !quant_reg_.supports_grouped_moe(lw.down.format))
			return false;

		const uint32_t tile_m = (path == MatmulPath::Mpp) ? METAL_MATMUL_BM_MPP : METAL_MATMUL_BM_MMA;
		const uint32_t n_rows = n_tokens * top_k;
		const Inkling2Params &ik = cfg_.inkling2;

		MetalMoeGroupParams gp{};
		gp.n_tokens     = n_tokens;
		gp.top_k        = top_k;
		gp.exp_start    = exp_start_;
		gp.exp_end      = exp_end_;
		gp.tile_m       = tile_m;
		gp.gate_up_cols = d_ff;
		gp.down_cols    = d_model;
		gp.col_tile     = METAL_MATMUL_BN;
		[enc setComputePipelineState:pso_moe_group_];
		[enc setBuffer:scratch_.expert_ids offset:0 atIndex:0];
		[enc setBuffer:scratch_.moe_expert_offsets offset:0 atIndex:1];
		[enc setBuffer:scratch_.moe_tile_offsets offset:0 atIndex:2];
		[enc setBuffer:scratch_.moe_sorted_idx offset:0 atIndex:3];
		[enc setBuffer:scratch_.moe_tok_slot offset:0 atIndex:4];
		[enc setBuffer:scratch_.moe_tile_map offset:0 atIndex:5];
		[enc setBuffer:scratch_.moe_indirect offset:0 atIndex:6];
		[enc setBytes:&gp length:sizeof(gp) atIndex:7];
		[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		MetalMoeGatherParams ga{};
		ga.d_model  = d_model;
		ga.n_local  = n_local;
		ga.max_rows = n_rows;
		[enc setComputePipelineState:pso_moe_gather_];
		[enc setBuffer:x_buf offset:0 atIndex:0];
		[enc setBuffer:scratch_.moe_sorted_idx offset:0 atIndex:1];
		[enc setBuffer:scratch_.moe_expert_offsets offset:0 atIndex:2];
		[enc setBuffer:scratch_.moe_sorted_x offset:0 atIndex:3];
		[enc setBytes:&ga length:sizeof(ga) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(ceil_div(d_model, 256u), n_rows, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

		/* sorted_act reuses moe_act; sorted_out reuses moe_sorted_x (dead after gate/up). */
		int rc = quant_reg_.encode_moe_grouped_gate_up_situ(
			enc, scratch_.moe_sorted_x, lw.gate_up, lw.gate_up_scale,
			scratch_.moe_tile_map, scratch_.moe_indirect, scratch_.moe_act,
			d_model, d_ff, exp_start_, ik.situ_beta, ik.situ_linear_beta, path);
		if (rc == -ENOTSUP)
			return false;
		if (rc == 0) {
			rc = quant_reg_.encode_moe_grouped_down(
				enc, scratch_.moe_act, lw.down, scratch_.moe_tile_map,
				scratch_.moe_indirect, scratch_.moe_sorted_x, d_ff, d_model, path, n_rows);
			if (rc == -ENOTSUP)
				return false;
		}
		if (rc != 0) {
			note_error(rc, "encode_moe_grouped_situ");
			return true;
		}

		MetalMoeUngroupParams ug{};
		ug.n_tokens = n_tokens;
		ug.top_k    = top_k;
		ug.d_model  = d_model;
		[enc setComputePipelineState:pso_moe_ungroup_];
		[enc setBuffer:scratch_.moe_sorted_x offset:0 atIndex:0];
		[enc setBuffer:scratch_.moe_tok_slot offset:0 atIndex:1];
		[enc setBuffer:scratch_.expert_weights offset:0 atIndex:2];
		[enc setBuffer:out_buf offset:0 atIndex:3];
		[enc setBytes:&ug length:sizeof(ug) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(ceil_div(d_model, 256u), n_tokens, 1u)
		    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
		return true;
	}

	/* Dispatches local routed experts [exp_start_, exp_end_) over x_buf -> out_buf. */
	void encode_moe_experts(id<MTLComputeCommandEncoder> enc,
				const LayerGpu &lw,
				id<MTLBuffer> x_buf,
				uint32_t n_tokens,
				id<MTLBuffer> out_buf)
	{
		const uint32_t d = cfg_.d_model;
		if (exp_start_ >= exp_end_) {
			encode_zero(enc, at(out_buf), static_cast<size_t>(n_tokens) * d);
			return;
		}
		if (encode_moe_grouped_experts(enc, lw, x_buf, n_tokens, out_buf))
			return;
		const Inkling2Params &ik = cfg_.inkling2;
		int rc = quant_reg_.encode_moe_gate_up_situ(
			enc, x_buf, lw.gate_up, lw.gate_up_scale, scratch_.expert_ids,
			scratch_.moe_act, n_tokens, cfg_.n_experts_used, d, cfg_.d_ff_expert,
			exp_start_, exp_end_, ik.situ_beta, ik.situ_linear_beta);
		if (rc != 0)
			note_error(rc, "encode_moe_gate_up_situ");
		rc = quant_reg_.encode_moe_down(
			enc, scratch_.moe_act, lw.down, scratch_.expert_ids, scratch_.expert_weights,
			out_buf, n_tokens, cfg_.n_experts_used, cfg_.d_ff_expert, d, exp_start_, exp_end_);
		if (rc != 0)
			note_error(rc, "encode_moe_down");
	}

	/* ------------------------------------------------------------------ */
	/* Visit-schedule & boundary state machine (mirrors Inkling2CpuBackend)*/
	/* ------------------------------------------------------------------ */

	bool owns_full_stack() const
	{
		return !experts_only_ && layer_start_ == 0u && layer_end_ == cfg_.n_layers;
	}

	void clear_split_state()
	{
		split_visit_    = 0xFFFFFFFFu;
		split_n_tokens_ = 0u;
		split_batched_  = false;
		split_slot_id_  = 0u;
		split_local_ready_ = false;
		split_batch_items_.clear();
		split_pre_hidden_.clear();
		split_pos_ = 0u;
	}

	int resolve_visit_range(uint32_t arg_start, uint32_t arg_end,
				uint32_t &v_start, uint32_t &v_end) const
	{
		if (experts_only_ || schedule_.empty())
			return -EINVAL;
		if (arg_start == arg_end) {
			v_start = arg_start;
			v_end   = arg_end;
			return 0;
		}
		const uint32_t n_visits = static_cast<uint32_t>(schedule_.size());
		if (owns_full_stack() && arg_start == 0u && arg_end == cfg_.n_layers) {
			v_start = 0u;
			v_end   = n_visits;
			return 0;
		}
		if (arg_start > arg_end || arg_end > n_visits)
			return -EINVAL;
		for (uint32_t v = arg_start; v < arg_end; v++) {
			const uint32_t l = schedule_[v].layer;
			if (l < layer_start_ || l >= layer_end_)
				return -EINVAL;
		}
		v_start = arg_start;
		v_end   = arg_end;
		return 0;
	}

	void prune_dead_loop_state(DepthMeta &s, uint32_t next_v) const
	{
		const Inkling2Params &ik  = cfg_.inkling2;
		const uint32_t n_prelude  = ik.loop_start;
		const uint32_t core_len   = ik.loop_end - ik.loop_start;
		const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
		if (next_v >= core_end_v) {
			s.has_prelude_x = false;
			s.has_bank      = false;
			s.n_bank        = 0u;
		} else if (next_v > n_prelude && core_len > 0u &&
			   schedule_[next_v].core && schedule_[next_v].layer == ik.loop_start) {
			s.has_bank = false;
			s.n_bank   = 0u;
		}
	}

	int encode_prepare_visit_boundary(id<MTLComputeCommandEncoder> enc,
					  uint32_t v,
					  const Pass &ps,
					  DepthMeta &dm,
					  bool &has_msgs)
	{
		has_msgs = false;
		const Inkling2Params &ik    = cfg_.inkling2;
		const uint32_t d            = cfg_.d_model;
		const size_t nd             = static_cast<size_t>(ps.n) * d;
		const size_t row_off        = f32_bytes(static_cast<size_t>(ps.row0) * d);
		const uint32_t n_prelude    = ik.loop_start;
		const uint32_t core_len     = ik.loop_end - ik.loop_start;
		const uint32_t core_end_v   = n_prelude + ik.loop_passes * core_len;
		const uint32_t n_prelude_blks = inkling2_prelude_blocks(cfg_);

		if (v == n_prelude && core_len > 0u) {
			if (ik.loop_passes > 1u) {
				encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.prelude_x, row_off), nd);
				dm.has_prelude_x = true;
			} else {
				dm.has_prelude_x = false;
			}
			dm.has_bank = false;
			dm.n_bank   = 0u;
		} else if (schedule_[v].core && schedule_[v].pass > 0u &&
			   schedule_[v].layer == ik.loop_start) {
			if (!dm.has_prelude_x || dm.nb < n_prelude_blks)
				return -EINVAL;
			dm.n_bank = (dm.nb > n_prelude_blks + 1u) ? (dm.nb - n_prelude_blks - 1u) : 0u;
			if (dm.n_bank > 0u) {
				encode_copy_bank(
					enc,
					at(scratch_.blk, f32_bytes(static_cast<size_t>(n_prelude_blks + 1u) *
								   block_stride()) + row_off),
					block_stride(),
					at(scratch_.bank, row_off),
					block_stride(),
					nd, dm.n_bank);
			}
			encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.bank_out, row_off), nd);
			dm.has_bank = true;
			encode_copy(enc, at(scratch_.prelude_x, row_off), at(scratch_.x[cur_]), nd);
			dm.nb = n_prelude_blks;
			if (schedule_[v].pass + 1u >= ik.loop_passes)
				dm.has_prelude_x = false;
		} else if (v == core_end_v) {
			dm.has_prelude_x = false;
			dm.has_bank      = false;
			dm.n_bank        = 0u;
		}

		if (schedule_[v].core && schedule_[v].pass > 0u) {
			if (!dm.has_bank)
				return -EINVAL;
			const LayerGpu &lw = layers_[schedule_[v].layer];
			encode_mix(enc, at(scratch_.bank, row_off), block_stride(), dm.n_bank,
				   at(scratch_.bank_out, row_off), 0u, ps.n,
				   at(lw.msg_query), kInkling2CtrlCount, nil, at(scratch_.msgs));
			has_msgs = true;
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* One visit of one layer                                              */
	/* ------------------------------------------------------------------ */

	/*
	 * Runs depth-mix, attention (with fused decode ink2_qkrv_kv_commit for n == 1),
	 * post-attn conv, block push / residual add, and pre-MoE depth-mix + controller +
	 * ffn_norm into `ffn_in_dst`. Leaves post-attention residual in x[cur_].
	 */
	void encode_visit_pre_moe(id<MTLComputeCommandEncoder> enc,
				  uint32_t v,
				  const Pass &ps,
				  bool msgs,
				  DepthMeta &dm,
				  Ref ffn_in_dst)
	{
		const Inkling2Params &ik = cfg_.inkling2;
		const uint32_t l  = schedule_[v].layer;
		const LayerGpu &lw = layers_[l];
		VisitGpu &vst = slots_[ps.slot][v];
		const Scratch &s = scratch_;
		const uint32_t n   = ps.n;
		const uint32_t d   = cfg_.d_model;
		const uint32_t H   = cfg_.n_heads;
		const uint32_t Hkv = cfg_.n_kv_heads;
		const uint32_t hd  = cfg_.head_dim;
		const uint32_t R   = ik.rel_dim;
		const uint32_t K   = ik.shortconv_kernel;
		const uint32_t P   = K - 1u;
		const uint32_t kvd = Hkv * hd;
		const size_t nd    = static_cast<size_t>(n) * d;
		const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
		const bool swa     = lw.swa;

		const Ref x_in   = at(s.x[cur_]);
		const Ref blocks = at(s.blk, row_off);

		/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
		const Ref in_buf = at(s.in_buf);
		Ref in_j[3];
		if (lw.attn_res_nq > 0u) {
			if (!msgs) {
				encode_mix(enc, blocks, block_stride(), dm.nb, x_in, 0u, n,
					   at(lw.attn_res_query), lw.attn_res_nq, lw.in_norm_w, in_buf);
				for (uint32_t j = 0u; j < 3u; j++)
					in_j[j] = at(s.in_buf, f32_bytes((swa ? 0u : j) * nd));
			} else {
				encode_mix(enc, blocks, block_stride(), dm.nb, x_in, 0u, n,
					   at(lw.attn_res_query), lw.attn_res_nq, nil, at(s.mixed));
				encode_controllers(enc, lw, 0u, 3u, n, at(s.mixed), swa ? 0u : nd,
						   lw.in_norm_w, in_buf);
				for (uint32_t j = 0u; j < 3u; j++)
					in_j[j] = at(s.in_buf, f32_bytes(j * nd));
			}
		} else if (!msgs) {
			/* The first layer has no attention residual: normalize the stream itself. */
			const uint32_t n_in = swa ? 1u : 3u;
			for (uint32_t j = 0u; j < n_in; j++)
				encode_rmsnorm(enc, x_in, lw.in_norm_w, at(s.in_buf, f32_bytes(j * nd)), n, d,
					       cfg_.rms_eps, f32_bytes(static_cast<size_t>(j) * d));
			for (uint32_t j = 0u; j < 3u; j++)
				in_j[j] = at(s.in_buf, f32_bytes((swa ? 0u : j) * nd));
		} else {
			encode_controllers(enc, lw, 0u, 3u, n, x_in, 0u, lw.in_norm_w, in_buf);
			for (uint32_t j = 0u; j < 3u; j++)
				in_j[j] = at(s.in_buf, f32_bytes(j * nd));
		}

		mm(enc, in_j[0], n, lw.wq, s.q);
		mm(enc, in_j[1], n, lw.wk, s.k);
		mm(enc, in_j[2], n, lw.wv, s.v);
		mm(enc, in_j[0], n, lw.wrel, s.rel);
		mm(enc, in_j[0], n, lw.wsink, s.sink);
		mm(enc, in_j[0], n, lw.wgate, s.gate);
		if (!swa) {
			mm(enc, in_j[1], n, lw.k_conv_proj, s.dyn_k);
			mm(enc, in_j[2], n, lw.v_conv_proj, s.dyn_v);
		}

		/* Causal short convolutions of K / V (history channels [0, kvd) and [kvd, 2 kvd)). */
		encode_conv(enc, at(s.k), kvd, n, lw.k_conv, at(vst.conv), swa ? Ref{} : at(s.dyn_k),
			    swa ? 0u : Hkv);
		encode_conv(enc, at(s.v), kvd, n, lw.v_conv, at(vst.conv, f32_bytes(static_cast<size_t>(kvd) * P)),
			    swa ? Ref{} : at(s.dyn_v), swa ? 0u : Hkv);

		/* Paged K / V of this visit: a sliding visit rings over its slot's private blocks, a full one is table-addressed. */
		const Inkling2VisitKv &vk = kv_.visit(v);
		const uint32_t k_rb = static_cast<uint32_t>(kv_.k_row_bytes());
		const uint32_t v_rb = static_cast<uint32_t>(kv_.v_row_bytes());
		const uint32_t ring_blocks = vk.ring_blocks;
		const uint32_t ring_base   = ring_blocks * ps.slot;
		id<MTLBuffer> table_buf    = dummy_buf_;
		NSUInteger    table_off    = 0u;
		if (ring_blocks == 0u) {
			table_buf = block_table_buf_;
			table_off = static_cast<NSUInteger>(ps.slot) * kv_.pool().max_blocks_per_slot() *
				    sizeof(uint32_t);
		}

		Ink2AttnParams ap{};
		ap.n           = n;
		ap.pos         = ps.pos;
		ap.H           = H;
		ap.Hkv         = Hkv;
		ap.hd          = hd;
		ap.R           = R;
		ap.window      = swa ? ik.sliding_window : 0u;
		ap.cache_end   = (n == 1u) ? ps.pos + 1u : ps.pos;
		ap.rel_extent  = lw.rel_extent;
		ap.scale       = 1.0f / std::sqrt(static_cast<float>(hd));
		ap.split       = attention_split(n * H);
		ap.kv_type_k   = static_cast<uint32_t>(kv_.type_k());
		ap.kv_type_v   = static_cast<uint32_t>(kv_.type_v());
		ap.k_row_bytes = k_rb;
		ap.v_row_bytes = v_rb;
		ap.ring_blocks = ring_blocks;
		ap.ring_base   = ring_base;

		if (n == 1u) {
			/*
			 * Single-token decode: fuse the paged KV commit into Q/K/R/V prep (the token's own
			 * key is then read back from the cache, cache_end = pos + 1), eliminating
			 * ink2_kv_commit and the staged rows.
			 */
			Ink2PrepCommitParams pcp{};
			pcp.pos         = ps.pos;
			pcp.H           = H;
			pcp.Hkv         = Hkv;
			pcp.hd          = hd;
			pcp.R           = R;
			pcp.log_floor   = ik.log_scale_floor;
			pcp.use_tau     = swa ? 0u : 1u;
			pcp.alpha       = ik.log_scale_alpha;
			pcp.qk_clip     = ik.qk_clip;
			pcp.rel_clip    = ik.rel_clip;
			pcp.rms_eps     = cfg_.rms_eps;
			pcp.kv_type_k   = ap.kv_type_k;
			pcp.kv_type_v   = ap.kv_type_v;
			pcp.k_row_bytes = k_rb;
			pcp.v_row_bytes = v_rb;
			pcp.ring_blocks = ring_blocks;
			pcp.ring_base   = ring_base;
			[enc setComputePipelineState:pso_prep_commit_];
			[enc setBuffer:s.q offset:0 atIndex:0];
			[enc setBuffer:lw.q_clip offset:0 atIndex:1];
			[enc setBuffer:s.rel offset:0 atIndex:2];
			[enc setBuffer:lw.rel_clip offset:0 atIndex:3];
			[enc setBuffer:s.k offset:0 atIndex:4];
			[enc setBuffer:s.v offset:0 atIndex:5];
			[enc setBuffer:kv_k_[v] offset:0 atIndex:6];
			[enc setBuffer:kv_v_[v] offset:0 atIndex:7];
			[enc setBytes:&pcp length:sizeof(pcp) atIndex:8];
			[enc setBuffer:table_buf offset:table_off atIndex:9];
			[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			[enc setComputePipelineState:pso_attn_];
			[enc setBuffer:s.q offset:0 atIndex:0];
			[enc setBuffer:s.rel offset:0 atIndex:1];
			[enc setBuffer:s.sink offset:0 atIndex:2];
			[enc setBuffer:s.gate offset:0 atIndex:3];
			[enc setBuffer:s.kc offset:0 atIndex:4];
			[enc setBuffer:s.vc offset:0 atIndex:5];
			[enc setBuffer:kv_k_[v] offset:0 atIndex:6];
			[enc setBuffer:kv_v_[v] offset:0 atIndex:7];
			[enc setBuffer:lw.rel_bias offset:0 atIndex:8];
			[enc setBuffer:s.att offset:0 atIndex:9];
			[enc setBytes:&ap length:sizeof(ap) atIndex:10];
			[enc setBuffer:table_buf offset:table_off atIndex:11];
			[enc dispatchThreadgroups:MTLSizeMake(ceil_div(H, kAttnSimdgroups / ap.split), 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(32u * kAttnSimdgroups, 1u, 1u)];
		} else {
			Ink2PrepParams pp{};
			pp.n           = n;
			pp.pos         = ps.pos;
			pp.H           = H;
			pp.Hkv         = Hkv;
			pp.hd          = hd;
			pp.R           = R;
			pp.log_floor   = ik.log_scale_floor;
			pp.use_tau     = swa ? 0u : 1u;
			pp.alpha       = ik.log_scale_alpha;
			pp.qk_clip     = ik.qk_clip;
			pp.rel_clip    = ik.rel_clip;
			pp.rms_eps     = cfg_.rms_eps;
			pp.kv_type_k   = ap.kv_type_k;
			pp.kv_type_v   = ap.kv_type_v;
			pp.k_row_bytes = k_rb;
			pp.v_row_bytes = v_rb;
			[enc setComputePipelineState:pso_prep_];
			[enc setBuffer:s.q offset:0 atIndex:0];
			[enc setBuffer:lw.q_clip offset:0 atIndex:1];
			[enc setBuffer:s.rel offset:0 atIndex:2];
			[enc setBuffer:lw.rel_clip offset:0 atIndex:3];
			[enc setBuffer:s.k offset:0 atIndex:4];
			[enc setBuffer:s.v offset:0 atIndex:5];
			[enc setBuffer:s.kc offset:0 atIndex:6];
			[enc setBuffer:s.vc offset:0 atIndex:7];
			[enc setBytes:&pp length:sizeof(pp) atIndex:8];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

			/* Attention over the staged chunk rows and the cache, then commit the chunk to the cache. */
			[enc setComputePipelineState:pso_attn_];
			[enc setBuffer:s.q offset:0 atIndex:0];
			[enc setBuffer:s.rel offset:0 atIndex:1];
			[enc setBuffer:s.sink offset:0 atIndex:2];
			[enc setBuffer:s.gate offset:0 atIndex:3];
			[enc setBuffer:s.kc offset:0 atIndex:4];
			[enc setBuffer:s.vc offset:0 atIndex:5];
			[enc setBuffer:kv_k_[v] offset:0 atIndex:6];
			[enc setBuffer:kv_v_[v] offset:0 atIndex:7];
			[enc setBuffer:lw.rel_bias offset:0 atIndex:8];
			[enc setBuffer:s.att offset:0 atIndex:9];
			[enc setBytes:&ap length:sizeof(ap) atIndex:10];
			[enc setBuffer:table_buf offset:table_off atIndex:11];
			[enc dispatchThreadgroups:MTLSizeMake(ceil_div(n * H, kAttnSimdgroups / ap.split), 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(32u * kAttnSimdgroups, 1u, 1u)];

			/* A sliding visit only keeps its newest 16 * ring_blocks positions, so older chunk tokens are skipped. */
			const uint32_t keep = (ring_blocks != 0u) ? ring_blocks * kKvBlockSize : n;
			Ink2CommitParams cp{};
			cp.pos         = ps.pos;
			cp.Hkv         = Hkv;
			cp.k_row_bytes = k_rb;
			cp.v_row_bytes = v_rb;
			cp.ring_blocks = ring_blocks;
			cp.ring_base   = ring_base;
			cp.t0          = (n > keep) ? n - keep : 0u;
			cp.n_write     = n - cp.t0;
			[enc setComputePipelineState:pso_commit_];
			[enc setBuffer:s.kc offset:0 atIndex:0];
			[enc setBuffer:s.vc offset:0 atIndex:1];
			[enc setBuffer:kv_k_[v] offset:0 atIndex:2];
			[enc setBuffer:kv_v_[v] offset:0 atIndex:3];
			[enc setBuffer:table_buf offset:table_off atIndex:4];
			[enc setBytes:&cp length:sizeof(cp) atIndex:5];
			dispatch_1d(enc, pso_commit_, cp.n_write * Hkv * (std::max(k_rb, v_rb) / 2u));
		}

		/* Output projection and post convolution. */
		const uint32_t o_idx = (cur_ + 1u) % 3u;
		mm(enc, at(s.att), n, lw.wo, s.x[o_idx]);
		encode_conv(enc, at(s.x[o_idx]), d, n, lw.attn_post_conv,
			    at(vst.conv, f32_bytes(2u * static_cast<size_t>(kvd) * P)), Ref{}, 0u);

		/* The first layer of each block opens a new residual stream. */
		if (l % ik.attn_res_block == 0u) {
			encode_rmsnorm(enc, x_in, ones_,
				       at(s.blk, f32_bytes(static_cast<size_t>(dm.nb) * block_stride()) + row_off),
				       n, d, kMixNormEps);
			dm.nb++;
		} else {
			encode_add(enc, at(s.x[o_idx]), x_in, nd);
		}
		cur_ = o_idx;

		/* Pre-MoE depth mix, optional cross-pass controller, and RMSNorm. */
		const Ref x_mid = at(s.x[cur_]);
		if (!msgs) {
			encode_mix(enc, blocks, block_stride(), dm.nb, x_mid, 0u, n, at(lw.ffn_res_query), 1u,
				   lw.ffn_norm, ffn_in_dst);
		} else {
			encode_mix(enc, blocks, block_stride(), dm.nb, x_mid, 0u, n, at(lw.ffn_res_query), 1u,
				   nil, at(s.mixed));
			encode_controllers(enc, lw, kInkling2CtrlFfn, 1u, n, at(s.mixed), 0u, lw.ffn_norm,
					   ffn_in_dst);
		}
	}

	void encode_visit_post_moe(id<MTLComputeCommandEncoder> enc,
				   uint32_t v,
				   const Pass &ps,
				   uint32_t x_mid_idx)
	{
		const uint32_t l   = schedule_[v].layer;
		const LayerGpu &lw = layers_[l];
		VisitGpu &vst      = slots_[ps.slot][v];
		const Scratch &s   = scratch_;
		const uint32_t n   = ps.n;
		const uint32_t d   = cfg_.d_model;
		const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
		const uint32_t P   = cfg_.inkling2.shortconv_kernel - 1u;
		const size_t nd    = static_cast<size_t>(n) * d;

		const uint32_t m_idx = (x_mid_idx + 1u) % 3u;
		encode_moe_experts(enc, lw, s.in_buf, n, s.x[m_idx]);
		encode_conv(enc, at(s.x[m_idx]), d, n, lw.ffn_post_conv,
			    at(vst.conv, f32_bytes((2u * static_cast<size_t>(kvd) + d) * P)), Ref{}, 0u);
		encode_add(enc, at(s.x[m_idx]), at(s.x[x_mid_idx]), nd);
		cur_ = m_idx;
	}

	void encode_visit(id<MTLComputeCommandEncoder> enc, uint32_t v, const Pass &ps, bool msgs, DepthMeta &dm)
	{
		const uint32_t l   = schedule_[v].layer;
		const LayerGpu &lw = layers_[l];
		const Scratch &s   = scratch_;
		const uint32_t n   = ps.n;

		encode_visit_pre_moe(enc, v, ps, msgs, dm, at(s.in_buf));

		const uint32_t x_mid_idx = cur_;
		mm(enc, at(s.in_buf), n, lw.router, s.router_logits);
		encode_router(enc, lw, n, /*fold_down_scale=*/true);
		encode_visit_post_moe(enc, v, ps, x_mid_idx);
	}

	int run_visit_range_passes(const Pass *passes,
				   uint32_t count,
				   uint32_t v_start,
				   uint32_t v_end,
				   uint32_t total_tokens,
				   bool is_batched)
	{
		const uint32_t d = cfg_.d_model;
		DepthMeta init_dm{};
		if (v_start > 0u) {
			init_dm = depth_;
		} else {
			init_dm.visit_idx = 0u;
			init_dm.n_tokens  = total_tokens;
		}
		if (kv_.range_has_pool_visit(v_start, v_end)) {
			const int src = sync_block_tables();
			if (src != 0)
				return src;
		}

		const bool want_scope = scope_active_for_step(total_tokens, is_batched);
		PackedSteerMap packed_steer;
		if (!want_scope) {
			int rc = prepare_steer_staging(v_start, v_end, passes, count, is_batched, packed_steer);
			if (rc != 0)
				return rc;
			DepthMeta final_dm = init_dm;
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;

				for (uint32_t i = 0u; i < count && rc == 0; i++) {
					const Pass &ps = passes[i];
					const size_t nd = static_cast<size_t>(ps.n) * d;
					const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
					DepthMeta dm = init_dm;
					cur_ = 0u;
					encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]), nd);
					for (uint32_t v = v_start; v < v_end; v++) {
						bool has_msgs = false;
						rc = encode_prepare_visit_boundary(enc, v, ps, dm, has_msgs);
						if (rc != 0)
							break;
						encode_visit(enc, v, ps, has_msgs, dm);
						if (!packed_steer.empty()) {
							encode_scope_steering(enc, scratch_.x[cur_], v, ps,
									      is_batched ? i : 0u,
									      is_batched, packed_steer);
						}
					}
					if (rc == 0) {
						encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.hidden, row_off), nd);
						final_dm = dm;
					}
				}
				[enc endEncoding];
				if (rc != 0 || enc_err_ != 0) {
					rc = rc != 0 ? rc : enc_err_;
					enc_err_ = 0;
					return rc;
				}
				[cb commit];
				track_cb(cb);
			}
			final_dm.visit_idx = v_end;
			final_dm.n_tokens  = total_tokens;
			prune_dead_loop_state(final_dm, v_end);
			depth_ = final_dm;
			n_hidden_ = total_tokens;
			clear_split_state();
			return 0;
		}

		scope_prepare_step(total_tokens, is_batched);
		int rc = sync();
		if (rc != 0)
			return rc;
		rc = prepare_steer_staging(v_start, v_end, passes, count, is_batched, packed_steer);
		if (rc != 0)
			return rc;
		DepthMeta final_dm = init_dm;
		for (uint32_t i = 0u; i < count && rc == 0; i++) {
			const Pass &ps       = passes[i];
			const size_t nd      = static_cast<size_t>(ps.n) * d;
			const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
			DepthMeta dm         = init_dm;
			cur_                 = 0u;

			const scope::ScopePlan *bplan = nullptr;
			scope::ScopeStepCapture *bcap = nullptr;
			if (!is_batched) {
				bplan = scope_plan_;
				bcap  = scope_capture_;
			} else if (i < scope_batch_plans_.size() && i < scope_batch_captures_.size()) {
				bplan = scope_batch_plans_[i];
				bcap  = scope_batch_captures_[i];
			}
			const bool item_scope =
				(bplan != nullptr && bcap != nullptr &&
				 (bplan->flags & kInk2ScopeCaptureMask) != 0u && ps.n > 0u);
			if (!item_scope) {
				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]), nd);
					for (uint32_t v = v_start; v < v_end; v++) {
						bool has_msgs = false;
						rc = encode_prepare_visit_boundary(enc, v, ps, dm, has_msgs);
						if (rc != 0)
							break;
						encode_visit(enc, v, ps, has_msgs, dm);
						if (!packed_steer.empty()) {
							encode_scope_steering(enc, scratch_.x[cur_], v, ps,
									      is_batched ? i : 0u,
									      is_batched, packed_steer);
						}
					}
					if (rc == 0)
						encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.hidden, row_off), nd);
					[enc endEncoding];
					if (rc != 0 || enc_err_ != 0) {
						rc = rc != 0 ? rc : enc_err_;
						enc_err_ = 0;
						return rc;
					}
					[cb commit];
					track_cb(cb);
				}
				final_dm = dm;
				continue;
			}

			const bool item_writes = (bplan->flags & scope::kScopeCaptureWrites) != 0u;
			const bool item_route  = (bplan->flags & scope::kScopeCaptureRouting) != 0u &&
						 cfg_.is_moe() && cfg_.n_experts_used > 0u;
			const bool item_lens   = (bplan->flags & scope::kScopeCaptureLens) != 0u;
			std::vector<float> h_before;

			for (uint32_t v = v_start; v < v_end; v++) {
				const LayerGpu &lw = layers_[schedule_[v].layer];
				bool has_msgs = false;

				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					if (v == v_start)
						encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]), nd);
					rc = encode_prepare_visit_boundary(enc, v, ps, dm, has_msgs);
					if (rc != 0) {
						[enc endEncoding];
						return rc;
					}
					if (item_writes) {
						[enc endEncoding];
						if (enc_err_ != 0) {
							rc = enc_err_;
							enc_err_ = 0;
							return rc;
						}
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;

						const size_t t_off = static_cast<size_t>(ps.n - 1u) * d;
						const float *x_ptr =
							static_cast<const float *>([scratch_.x[cur_] contents]) + t_off;
						h_before.assign(x_ptr, x_ptr + d);
						if (lw.attn_res_nq > 0u) {
							std::vector<float> read_w;
							const float *blk_ptr =
								static_cast<const float *>([scratch_.blk contents]) +
								static_cast<size_t>(ps.row0 + ps.n - 1u) * d;
							const float *q_ptr =
								static_cast<const float *>([lw.attn_res_query contents]);
							compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), dm.nb,
										     x_ptr, q_ptr, lw.attn_res_nq, d,
										     read_w);
							scope_record_reads(v, read_w, *bplan, *bcap);
						}
					} else {
						/* Keep boundary prep inside the visit CB below. */
						[enc endEncoding];
						if (enc_err_ != 0) {
							rc = enc_err_;
							enc_err_ = 0;
							return rc;
						}
						[cb commit];
						track_cb(cb);
					}
				}

				uint32_t x_mid_idx = cur_;
				if (item_route) {
					@autoreleasepool {
						id<MTLCommandBuffer> cb = [queue_ commandBuffer];
						id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
						if (enc == nil)
							return -ENOMEM;
						encode_visit_pre_moe(enc, v, ps, has_msgs, dm, at(scratch_.in_buf));
						x_mid_idx = cur_;
						mm(enc, at(scratch_.in_buf), ps.n, lw.router, scratch_.router_logits);
						encode_router(enc, lw, ps.n, /*fold_down_scale=*/false);
						[enc endEncoding];
						if (enc_err_ != 0) {
							rc = enc_err_;
							enc_err_ = 0;
							return rc;
						}
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
					}

					const auto *eids = static_cast<const int32_t *>([scratch_.expert_ids contents]);
					auto       *ewts = static_cast<float *>([scratch_.expert_weights contents]);
					scope_record_routing(v, eids, ewts, ps.n - 1u, *bplan, *bcap);
					const size_t total_tk = static_cast<size_t>(ps.n) * cfg_.n_experts_used;
					for (size_t tk = 0u; tk < total_tk; tk++) {
						const int32_t eid = eids[tk];
						if (eid >= 0 && static_cast<size_t>(eid) < lw.host_down_scale.size())
							ewts[tk] *= lw.host_down_scale[static_cast<size_t>(eid)];
					}

					@autoreleasepool {
						id<MTLCommandBuffer> cb = [queue_ commandBuffer];
						id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
						if (enc == nil)
							return -ENOMEM;
						encode_visit_post_moe(enc, v, ps, x_mid_idx);
						if (!packed_steer.empty()) {
							encode_scope_steering(enc, scratch_.x[cur_], v, ps,
									      is_batched ? i : 0u,
									      is_batched, packed_steer);
						}
						if (v + 1u == v_end)
							encode_copy(enc, at(scratch_.x[cur_]),
								    at(scratch_.hidden, row_off), nd);
						[enc endEncoding];
						if (enc_err_ != 0) {
							rc = enc_err_;
							enc_err_ = 0;
							return rc;
						}
						if (item_writes || item_lens) {
							rc = commit_and_wait(cb);
							if (rc != 0)
								return rc;
						} else {
							[cb commit];
							track_cb(cb);
						}
					}
				} else {
					@autoreleasepool {
						id<MTLCommandBuffer> cb = [queue_ commandBuffer];
						id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
						if (enc == nil)
							return -ENOMEM;
						encode_visit_pre_moe(enc, v, ps, has_msgs, dm, at(scratch_.in_buf));
						x_mid_idx = cur_;
						mm(enc, at(scratch_.in_buf), ps.n, lw.router, scratch_.router_logits);
						encode_router(enc, lw, ps.n, /*fold_down_scale=*/true);
						encode_visit_post_moe(enc, v, ps, x_mid_idx);
						if (!packed_steer.empty()) {
							encode_scope_steering(enc, scratch_.x[cur_], v, ps,
									      is_batched ? i : 0u,
									      is_batched, packed_steer);
						}
						if (v + 1u == v_end)
							encode_copy(enc, at(scratch_.x[cur_]),
								    at(scratch_.hidden, row_off), nd);
						[enc endEncoding];
						if (enc_err_ != 0) {
							rc = enc_err_;
							enc_err_ = 0;
							return rc;
						}
						if (item_writes || item_lens) {
							rc = commit_and_wait(cb);
							if (rc != 0)
								return rc;
						} else {
							[cb commit];
							track_cb(cb);
						}
					}
				}

				if (item_writes || item_lens) {
					const size_t t_off = static_cast<size_t>(ps.n - 1u) * d;
					if (item_writes && lw.attn_res_nq == 0u) {
						std::vector<float> read_w;
						const float *blk_ptr =
							static_cast<const float *>([scratch_.blk contents]) +
							static_cast<size_t>(ps.row0 + ps.n - 1u) * d;
						const float *x_mid_ptr =
							static_cast<const float *>([scratch_.x[x_mid_idx] contents]) +
							t_off;
						const float *q_ptr =
							static_cast<const float *>([lw.ffn_res_query contents]);
						compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), dm.nb,
									     x_mid_ptr, q_ptr, 1u, d, read_w);
						scope_record_reads(v, read_w, *bplan, *bcap);
					}
					const float *x_after =
						static_cast<const float *>([scratch_.x[cur_] contents]) + t_off;
					scope_record_writes_and_lens(
						v, h_before.empty() ? nullptr : h_before.data(),
						x_after, *bplan, *bcap);
				}
			}
			final_dm = dm;
		}

		final_dm.visit_idx = v_end;
		final_dm.n_tokens  = total_tokens;
		prune_dead_loop_state(final_dm, v_end);
		depth_    = final_dm;
		n_hidden_ = total_tokens;
		clear_split_state();
		return 0;
	}

	int run_layer_split_moe_begin_impl(uint32_t visit,
					   const Pass *passes,
					   uint32_t count,
					   uint32_t n_tokens,
					   bool is_batched,
					   uint32_t slot_id,
					   const BatchItem *batch_items,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active)
	{
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;
		if (depth_.visit_idx != visit || depth_.n_tokens != n_tokens || scratch_.cap < n_tokens)
			return -EINVAL;
		if (kv_.range_has_pool_visit(visit, visit + 1u)) {
			int grc = is_batched ? kv_.ensure_writable_batch(batch_items, n_tokens)
					     : kv_.ensure_writable(slot_id, passes[0].pos, n_tokens);
			if (grc == 0)
				grc = sync_block_tables();
			if (grc != 0)
				return grc;
		}

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const uint32_t d     = cfg_.d_model;
		const uint32_t top_k = cfg_.n_experts_used;
		const size_t nd      = static_cast<size_t>(n_tokens) * d;
		const size_t in_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t total_tk = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   total_tk * (sizeof(int32_t) + sizeof(float));
		if (in_offset > info.size || in_bytes > info.size - in_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if ((route_offset & 3u) != 0u)
			return -EINVAL;
		if (wire_f32 && (in_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (in_offset & 1u) != 0u)
			return -EINVAL;

		const bool want_scope  = scope_active_for_step(n_tokens, is_batched);
		const bool want_writes = want_scope && scope_wants_writes(n_tokens, is_batched);
		split_pre_hidden_.clear();
		if (want_scope) {
			scope_prepare_step(n_tokens, is_batched);
			rc = sync();
			if (rc != 0)
				return rc;
			if (want_writes)
				split_pre_hidden_.assign(nd, 0.0f);
		}

		const LayerGpu &lw = layers_[phys];
		id<MTLBuffer> shared_mtl = static_cast<id<MTLBuffer>>(info.mtl_buffer);
		DepthMeta post_dm = depth_;

		if (want_writes) {
			for (uint32_t i = 0u; i < count && rc == 0; i++) {
				const Pass &ps = passes[i];
				const size_t nd_i = static_cast<size_t>(ps.n) * d;
				const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
				DepthMeta dm = depth_;
				cur_ = 0u;
				bool has_msgs = false;

				const scope::ScopePlan *bplan = nullptr;
				scope::ScopeStepCapture *bcap = nullptr;
				if (!is_batched) {
					bplan = scope_plan_;
					bcap  = scope_capture_;
				} else if (i < scope_batch_plans_.size() && i < scope_batch_captures_.size()) {
					bplan = scope_batch_plans_[i];
					bcap  = scope_batch_captures_[i];
				}
				const bool item_writes = (bplan != nullptr && bcap != nullptr &&
							  (bplan->flags & scope::kScopeCaptureWrites) != 0u &&
							  ps.n > 0u);

				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]), nd_i);
					rc = encode_prepare_visit_boundary(enc, visit, ps, dm, has_msgs);
					[enc endEncoding];
					if (rc != 0 || enc_err_ != 0) {
						rc = rc != 0 ? rc : enc_err_;
						enc_err_ = 0;
						return rc;
					}
					if (item_writes) {
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
						const float *x_ptr = static_cast<const float *>([scratch_.x[cur_] contents]);
						std::memcpy(split_pre_hidden_.data() + static_cast<size_t>(ps.row0) * d,
							    x_ptr, nd_i * sizeof(float));
						if (lw.attn_res_nq > 0u) {
							std::vector<float> read_w;
							const float *blk_ptr =
								static_cast<const float *>([scratch_.blk contents]) +
								static_cast<size_t>(ps.row0 + ps.n - 1u) * d;
							const float *x_tok = x_ptr + static_cast<size_t>(ps.n - 1u) * d;
							const float *q_ptr =
								static_cast<const float *>([lw.attn_res_query contents]);
							compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), dm.nb,
										     x_tok, q_ptr, lw.attn_res_nq, d,
										     read_w);
							scope_record_reads(visit, read_w, *bplan, *bcap);
						}
					} else {
						[cb commit];
						track_cb(cb);
					}
				}

				@autoreleasepool {
					id<MTLCommandBuffer> cb = [queue_ commandBuffer];
					id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
					if (enc == nil)
						return -ENOMEM;
					encode_visit_pre_moe(enc, visit, ps, has_msgs, dm,
							     at(scratch_.split_ffn_in, row_off));
					encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.hidden, row_off), nd_i);
					post_dm = dm;
					if (i + 1u == count) {
						mm(enc, at(scratch_.split_ffn_in), n_tokens, lw.router, scratch_.router_logits);
						encode_router(enc, lw, n_tokens, /*fold_down_scale=*/false);
						if (!wire_f32 && shared_mtl != nil) {
							CastWireParams cp{};
							cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
							cp.count       = static_cast<uint32_t>(nd);
							cp.pad         = 0u;
							[enc setComputePipelineState:pso_pack_f16_];
							[enc setBuffer:scratch_.split_ffn_in offset:0 atIndex:0];
							[enc setBuffer:shared_mtl offset:0 atIndex:1];
							[enc setBytes:&cp length:sizeof(cp) atIndex:2];
							dispatch_1d(enc, pso_pack_f16_, cp.count);
						}
					}
					[enc endEncoding];
					if (enc_err_ != 0) {
						rc = enc_err_;
						enc_err_ = 0;
						return rc;
					}
					if (i + 1u == count) {
						if (wire_f32 && shared_mtl != nil) {
							id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
							if (blit == nil)
								return -ENOMEM;
							[blit copyFromBuffer:scratch_.split_ffn_in
								sourceOffset:0u
								    toBuffer:shared_mtl
							   destinationOffset:static_cast<NSUInteger>(in_offset)
									size:static_cast<NSUInteger>(in_bytes)];
							[blit endEncoding];
						}
						rc = commit_and_wait(cb);
						if (rc != 0)
							return rc;
					} else {
						[cb commit];
						track_cb(cb);
					}
				}
			}
		} else {
			@autoreleasepool {
				id<MTLCommandBuffer> cb = [queue_ commandBuffer];
				id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
				if (enc == nil)
					return -ENOMEM;

				for (uint32_t i = 0u; i < count && rc == 0; i++) {
					const Pass &ps = passes[i];
					const size_t nd_i = static_cast<size_t>(ps.n) * d;
					const size_t row_off = f32_bytes(static_cast<size_t>(ps.row0) * d);
					DepthMeta dm = depth_;
					cur_ = 0u;
					encode_copy(enc, at(scratch_.hidden, row_off), at(scratch_.x[cur_]), nd_i);
					bool has_msgs = false;
					rc = encode_prepare_visit_boundary(enc, visit, ps, dm, has_msgs);
					if (rc != 0)
						break;
					encode_visit_pre_moe(enc, visit, ps, has_msgs, dm,
							     at(scratch_.split_ffn_in, row_off));
					encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.hidden, row_off), nd_i);
					post_dm = dm;
				}

				if (rc == 0) {
					mm(enc, at(scratch_.split_ffn_in), n_tokens, lw.router, scratch_.router_logits);
					/* Leave router weights unscaled for wire parity with Inkling2CpuBackend. */
					encode_router(enc, lw, n_tokens, /*fold_down_scale=*/false);
					if (!wire_f32 && shared_mtl != nil) {
						CastWireParams cp{};
						cp.half_offset = static_cast<uint64_t>(in_offset >> 1);
						cp.count       = static_cast<uint32_t>(nd);
						cp.pad         = 0u;
						[enc setComputePipelineState:pso_pack_f16_];
						[enc setBuffer:scratch_.split_ffn_in offset:0 atIndex:0];
						[enc setBuffer:shared_mtl offset:0 atIndex:1];
						[enc setBytes:&cp length:sizeof(cp) atIndex:2];
						dispatch_1d(enc, pso_pack_f16_, cp.count);
					}
				}

				[enc endEncoding];
				if (rc != 0 || enc_err_ != 0) {
					rc = rc != 0 ? rc : enc_err_;
					enc_err_ = 0;
					return rc;
				}

				if (wire_f32 && shared_mtl != nil) {
					id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
					if (blit == nil)
						return -ENOMEM;
					[blit copyFromBuffer:scratch_.split_ffn_in
						sourceOffset:0u
						    toBuffer:shared_mtl
					   destinationOffset:static_cast<NSUInteger>(in_offset)
							size:static_cast<NSUInteger>(in_bytes)];
					[blit endEncoding];
				}

				rc = commit_and_wait(cb);
				if (rc != 0)
					return rc;
			}
		}

		depth_           = post_dm;
		depth_.visit_idx = visit;
		depth_.n_tokens  = n_tokens;

		if (want_writes && lw.attn_res_nq == 0u) {
			const float *h_mid = static_cast<const float *>([scratch_.hidden contents]);
			const float *q_ptr = static_cast<const float *>([lw.ffn_res_query contents]);
			if (!is_batched) {
				if (scope_plan_ && scope_capture_ &&
				    (scope_plan_->flags & scope::kScopeCaptureWrites) != 0u && n_tokens > 0u) {
					std::vector<float> read_w;
					const size_t tok = static_cast<size_t>(n_tokens - 1u);
					const float *blk_ptr =
						static_cast<const float *>([scratch_.blk contents]) + tok * d;
					compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), post_dm.nb,
								     h_mid + tok * d, q_ptr, 1u, d, read_w);
					scope_record_reads(visit, read_w, *scope_plan_, *scope_capture_);
				}
			} else {
				const size_t lim = std::min<size_t>(
					n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
				for (size_t i = 0u; i < lim; i++) {
					if (!scope_batch_plans_[i] || !scope_batch_captures_[i] ||
					    (scope_batch_plans_[i]->flags & scope::kScopeCaptureWrites) == 0u)
						continue;
					std::vector<float> read_w;
					const float *blk_ptr =
						static_cast<const float *>([scratch_.blk contents]) + i * d;
					compute_ink2_mix_weights_cpu(blk_ptr, block_stride(), post_dm.nb,
								     h_mid + i * d, q_ptr, 1u, d, read_w);
					scope_record_reads(visit, read_w,
							   *scope_batch_plans_[i], *scope_batch_captures_[i]);
				}
			}
		}

		const auto *eids = static_cast<const int32_t *>([scratch_.expert_ids contents]);
		auto       *ewts = static_cast<float *>([scratch_.expert_weights contents]);
		if (want_scope && scope_wants_routing(n_tokens, is_batched)) {
			if (!is_batched) {
				if (scope_plan_ && scope_capture_ && n_tokens > 0u)
					scope_record_routing(visit, eids, ewts, n_tokens - 1u,
							     *scope_plan_, *scope_capture_);
			} else {
				const size_t lim = std::min<size_t>(
					n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
				for (size_t i = 0u; i < lim; i++) {
					if (scope_batch_plans_[i] && scope_batch_captures_[i])
						scope_record_routing(visit, eids, ewts, static_cast<uint32_t>(i),
								     *scope_batch_plans_[i],
								     *scope_batch_captures_[i]);
				}
			}
		}
		uint32_t remote_active = 0u;
		for (size_t i = 0u; i < total_tk; i++) {
			const int32_t eid = eids[i];
			if (eid >= 0 &&
			    static_cast<uint32_t>(eid) >= remote_exp_start &&
			    static_cast<uint32_t>(eid) < remote_exp_end)
				remote_active++;
		}

		if (remote_active > 0u) {
			auto *base = static_cast<uint8_t *>(info.cpu_ptr);
			if (shared_mtl == nil) {
				write_floats_wire(base + in_offset,
						  static_cast<const float *>([scratch_.split_ffn_in contents]),
						  nd, wire_f32);
			}
			MoeRouteHeader hdr{};
			hdr.n_tokens        = n_tokens;
			hdr.top_k           = top_k;
			hdr.n_active_remote = remote_active;
			hdr.reserved        = 0u;
			uint8_t *rp = base + route_offset;
			std::memcpy(rp, &hdr, sizeof(hdr));
			rp += sizeof(hdr);
			std::memcpy(rp, eids, total_tk * sizeof(int32_t));
			rp += total_tk * sizeof(int32_t);
			std::memcpy(rp, ewts, total_tk * sizeof(float));
		}

		/* Fold per-expert down_scale into scratch_.expert_weights for local experts. */
		for (size_t i = 0u; i < total_tk; i++) {
			const int32_t eid = eids[i];
			if (eid >= 0 && static_cast<size_t>(eid) < lw.host_down_scale.size())
				ewts[i] *= lw.host_down_scale[static_cast<size_t>(eid)];
		}

		*out_remote_active = remote_active;
		n_hidden_          = n_tokens;
		split_visit_       = visit;
		split_n_tokens_    = n_tokens;
		split_batched_     = is_batched;
		split_slot_id_     = slot_id;
		split_pos_         = is_batched ? 0u : passes[0].pos;
		if (is_batched && batch_items)
			split_batch_items_.assign(batch_items, batch_items + n_tokens);
		else
			split_batch_items_.clear();
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Cinder Scope capture helpers                                       */
	/* ------------------------------------------------------------------ */

	static constexpr uint32_t kInk2ScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	bool scope_active_for_step(uint32_t n_tokens, bool batched) const
	{
		if (!batched)
			return scope_plan_ != nullptr && scope_capture_ != nullptr &&
			       (scope_plan_->flags & kInk2ScopeCaptureMask) != 0u && n_tokens > 0u;
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & kInk2ScopeCaptureMask) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_flag(uint32_t n_tokens, bool batched, uint32_t flag) const
	{
		if (!batched)
			return scope_plan_ && scope_capture_ && (scope_plan_->flags & flag) != 0u;
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & flag) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_writes(uint32_t n_tokens, bool batched) const
	{
		return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureWrites);
	}

	bool scope_wants_lens(uint32_t n_tokens, bool batched) const
	{
		return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureLens);
	}

	bool scope_wants_routing(uint32_t n_tokens, bool batched) const
	{
		if (!cfg_.is_moe() || cfg_.n_experts_used == 0u)
			return false;
		return scope_wants_flag(n_tokens, batched, scope::kScopeCaptureRouting);
	}

	struct PackedSteerOp {
		size_t   byte_offset = 0u;
		uint32_t n_remove    = 0u;
		uint32_t has_add     = 0u;
	};
	using PackedSteerMap = std::unordered_map<const scope::SteerOp *, PackedSteerOp>;

	int ensure_steer_staging_buf(size_t needed_bytes)
	{
		int rc = sync();
		if (rc != 0)
			return rc;
		if (needed_bytes <= steer_staging_cap_ && steer_staging_buf_ != nil)
			return 0;
		const size_t new_cap = std::max<size_t>(needed_bytes, std::max<size_t>(4096u, steer_staging_cap_ * 2u));
		@autoreleasepool {
			release_buf(steer_staging_buf_);
			steer_staging_cap_ = 0u;
			steer_staging_buf_ = alloc_buf(new_cap);
			if (steer_staging_buf_ == nil)
				return -ENOMEM;
			steer_staging_cap_ = new_cap;
		}
		return 0;
	}

	template <typename EmitFn>
	int pack_steer_ops(uint32_t v_start,
			   uint32_t v_end,
			   EmitFn &&emit_plans,
			   PackedSteerMap &out_map)
	{
		out_map.clear();
		const uint32_t d = cfg_.d_model;
		if (v_start >= v_end || d == 0u)
			return 0;
		size_t total_bytes = 0u;
		std::vector<std::pair<const scope::SteerOp *, PackedSteerOp>> ordered;

		auto consider_plan = [&](const scope::ScopePlan *plan, int64_t pos_lo, int64_t pos_hi) {
			if (!plan || plan->steer_ops.empty())
				return;
			for (const auto &op : plan->steer_ops) {
				if (op.layer < v_start || op.layer >= v_end)
					continue;
				if (op.only_at_pos >= 0 && (op.only_at_pos < pos_lo || op.only_at_pos > pos_hi))
					continue;
				if (out_map.find(&op) != out_map.end())
					continue;
				uint32_t n_rem = 0u;
				for (const auto &u : op.remove_basis) {
					if (u.size() == d)
						n_rem++;
				}
				const uint32_t has_add = (op.add_vec.size() == d) ? 1u : 0u;
				if (n_rem == 0u && has_add == 0u)
					continue;
				const size_t vec_floats = (static_cast<size_t>(n_rem) + has_add) * d;
				const size_t op_bytes   = (vec_floats * sizeof(float) + 15u) & ~size_t(15u);
				PackedSteerOp p{total_bytes, n_rem, has_add};
				total_bytes += op_bytes;
				out_map.emplace(&op, p);
				ordered.emplace_back(&op, p);
			}
		};

		emit_plans(consider_plan);
		if (ordered.empty())
			return 0;
		int rc = ensure_steer_staging_buf(total_bytes);
		if (rc != 0) {
			out_map.clear();
			return rc;
		}
		auto *dst_base = static_cast<uint8_t *>([steer_staging_buf_ contents]);
		for (const auto &kv : ordered) {
			const scope::SteerOp &op = *kv.first;
			const PackedSteerOp  &p  = kv.second;
			float *dst = reinterpret_cast<float *>(dst_base + p.byte_offset);
			for (const auto &u : op.remove_basis) {
				if (u.size() != d)
					continue;
				std::memcpy(dst, u.data(), static_cast<size_t>(d) * sizeof(float));
				dst += d;
			}
			if (p.has_add != 0u)
				std::memcpy(dst, op.add_vec.data(), static_cast<size_t>(d) * sizeof(float));
		}
		return 0;
	}

	int prepare_steer_staging(uint32_t v_start,
				  uint32_t v_end,
				  const Pass *passes,
				  uint32_t count,
				  bool is_batched,
				  PackedSteerMap &out_map)
	{
		return pack_steer_ops(v_start, v_end, [&](auto &consider_plan) {
			if (!is_batched) {
				for (uint32_t i = 0u; i < count; i++) {
					const int64_t lo = static_cast<int64_t>(passes[i].pos);
					const int64_t hi = lo + static_cast<int64_t>(passes[i].n) - 1;
					consider_plan(scope_plan_, lo, hi);
				}
				return;
			}
			const size_t lim = std::min<size_t>(count, scope_batch_plans_.size());
			for (size_t i = 0u; i < lim; i++) {
				const int64_t lo = static_cast<int64_t>(passes[i].pos);
				const int64_t hi = lo + static_cast<int64_t>(passes[i].n) - 1;
				consider_plan(scope_batch_plans_[i], lo, hi);
			}
		}, out_map);
	}

	int prepare_steer_staging_split(uint32_t visit,
					uint32_t n_tokens,
					PackedSteerMap &out_map)
	{
		if (n_tokens == 0u) {
			out_map.clear();
			return 0;
		}
		return pack_steer_ops(visit, visit + 1u, [&](auto &consider_plan) {
			if (!split_batched_) {
				const int64_t lo = static_cast<int64_t>(split_pos_);
				const int64_t hi = lo + static_cast<int64_t>(n_tokens) - 1;
				consider_plan(scope_plan_, lo, hi);
				return;
			}
			const size_t lim = std::min<size_t>(
				n_tokens, std::min(scope_batch_plans_.size(), split_batch_items_.size()));
			for (size_t i = 0u; i < lim; i++) {
				const int64_t p = static_cast<int64_t>(split_batch_items_[i].pos);
				consider_plan(scope_batch_plans_[i], p, p);
			}
		}, out_map);
	}

	void encode_scope_steering_row(id<MTLComputeCommandEncoder> enc,
				       id<MTLBuffer> target_buf,
				       uint32_t visit,
				       uint32_t row_off,
				       int64_t seq_pos,
				       const scope::ScopePlan *plan,
				       const PackedSteerMap &packed_ops) const
	{
		if (!plan || plan->steer_ops.empty() || packed_ops.empty())
			return;
		const uint32_t   d  = cfg_.d_model;
		const NSUInteger tg = std::min<NSUInteger>(
			256u, std::max<NSUInteger>(1u, [pso_scope_steer_ maxTotalThreadsPerThreadgroup]));
		for (const auto &op : plan->steer_ops) {
			if (op.layer != visit)
				continue;
			if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
				continue;
			auto it = packed_ops.find(&op);
			if (it == packed_ops.end())
				continue;
			const PackedSteerOp &p = it->second;
			ScopeSteerParams sp{};
			sp.d_model    = d;
			sp.hc_mult    = 1u;
			sp.n_remove   = p.n_remove;
			sp.has_add    = p.has_add;
			sp.row_offset = row_off;
			[enc setComputePipelineState:pso_scope_steer_];
			[enc setBuffer:target_buf offset:0 atIndex:0];
			[enc setBuffer:steer_staging_buf_ offset:static_cast<NSUInteger>(p.byte_offset) atIndex:1];
			[enc setBytes:&sp length:sizeof(sp) atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
		}
	}

	void encode_scope_steering(id<MTLComputeCommandEncoder> enc,
				   id<MTLBuffer> target_buf,
				   uint32_t visit,
				   const Pass &ps,
				   uint32_t batch_idx,
				   bool is_batched,
				   const PackedSteerMap &packed_ops) const
	{
		const scope::ScopePlan *plan = nullptr;
		if (!is_batched)
			plan = scope_plan_;
		else if (batch_idx < scope_batch_plans_.size())
			plan = scope_batch_plans_[batch_idx];
		for (uint32_t t = 0u; t < ps.n; t++) {
			encode_scope_steering_row(
				enc, target_buf, visit, t,
				static_cast<int64_t>(ps.pos) + static_cast<int64_t>(t),
				plan, packed_ops);
		}
	}

	void encode_scope_steering_split(id<MTLComputeCommandEncoder> enc,
					 uint32_t visit,
					 uint32_t n_tokens,
					 const PackedSteerMap &packed_ops) const
	{
		if (packed_ops.empty() || n_tokens == 0u)
			return;
		if (!split_batched_) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				encode_scope_steering_row(
					enc, scratch_.hidden, visit, t,
					static_cast<int64_t>(split_pos_) + static_cast<int64_t>(t),
					scope_plan_, packed_ops);
			}
			return;
		}
		const size_t lim = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), split_batch_items_.size()));
		for (size_t i = 0u; i < lim; i++) {
			encode_scope_steering_row(
				enc, scratch_.hidden, visit, static_cast<uint32_t>(i),
				static_cast<int64_t>(split_batch_items_[i].pos),
				scope_batch_plans_[i], packed_ops);
		}
	}

	uint32_t scope_read_k() const
	{
		const uint32_t blk = std::max<uint32_t>(1u, cfg_.inkling2.attn_res_block);
		return 1u + (cfg_.n_layers + blk - 1u) / blk;
	}

	void scope_prepare_capture(const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const
	{
		const uint32_t V = static_cast<uint32_t>(schedule_.size());
		if (V == 0u)
			return;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u) {
			cap.write_k = 1u;
			if (cap.writes.size() != V)
				cap.writes.assign(V, 0.0f);
			if (cap.shares.size() != V)
				cap.shares.assign(V, 0.0f);
			const uint32_t rk = scope_read_k();
			cap.read_k = rk;
			if (cap.reads.size() != static_cast<size_t>(V) * rk)
				cap.reads.assign(static_cast<size_t>(V) * rk, 0.0f);
		}
		if ((plan.flags & scope::kScopeCaptureRouting) != 0u && cfg_.is_moe() && cfg_.n_experts_used > 0u) {
			const uint32_t k = cfg_.n_experts_used;
			cap.n_moe_layers = V;
			cap.expert_k     = k;
			const size_t tot = static_cast<size_t>(V) * k;
			if (cap.expert_ids.size() != tot)
				cap.expert_ids.assign(tot, 0u);
			if (cap.expert_shares.size() != tot)
				cap.expert_shares.assign(tot, 0u);
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			const size_t n_lens = plan.lens_layers.size();
			const size_t d      = cfg_.d_model;
			if (cap.lens_hidden.size() != n_lens * d)
				cap.lens_hidden.assign(n_lens * d, 0.0f);
			if (cap.lens_captured.size() != n_lens)
				cap.lens_captured.assign(n_lens, 0u);
		}
	}

	void scope_prepare_step(uint32_t n_tokens, bool batched) const
	{
		if (!batched) {
			if (scope_plan_ && scope_capture_)
				scope_prepare_capture(*scope_plan_, *scope_capture_);
			return;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i])
				scope_prepare_capture(*scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	static void compute_ink2_mix_weights_cpu(const float *blocks,
						 size_t block_stride,
						 uint32_t nb,
						 const float *cur,
						 const float *queries,
						 uint32_t nq,
						 uint32_t d,
						 std::vector<float> &weights_out)
	{
		const size_t n_states = static_cast<size_t>(nb) + 1u;
		weights_out.assign(n_states, 0.0f);
		if (nq == 0u || d == 0u)
			return;

		std::vector<float> nc(d);
		float ss = 0.0f;
		for (uint32_t i = 0u; i < d; i++)
			ss += cur[i] * cur[i];
		const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + kMixNormEps);
		for (uint32_t i = 0u; i < d; i++)
			nc[i] = cur[i] * inv;

		const float scale = 1.0f / std::sqrt(static_cast<float>(d));
		std::vector<float> sc(n_states);
		for (uint32_t qi = 0u; qi < nq; qi++) {
			const float *q = queries + static_cast<size_t>(qi) * d;
			float m = -INFINITY;
			for (size_t j = 0u; j < n_states; j++) {
				const float *sj = (j < nb) ? (blocks + j * block_stride) : nc.data();
				float dot = 0.0f;
				for (uint32_t i = 0u; i < d; i++)
					dot += q[i] * sj[i];
				sc[j] = dot * scale;
				m = std::max(m, sc[j]);
			}
			float den = 0.0f;
			for (size_t j = 0u; j < n_states; j++) {
				sc[j] = std::exp(sc[j] - m);
				den += sc[j];
			}
			for (size_t j = 0u; j < n_states; j++)
				weights_out[j] += (sc[j] / den) / static_cast<float>(nq);
		}
	}

	void scope_record_reads(uint32_t visit,
				const std::vector<float> &weights,
				const scope::ScopePlan &plan,
				scope::ScopeStepCapture &cap) const
	{
		if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k == 0u ||
		    visit >= schedule_.size())
			return;
		const size_t dst_off = static_cast<size_t>(visit) * cap.read_k;
		if (dst_off + cap.read_k > cap.reads.size())
			return;
		std::fill_n(cap.reads.data() + dst_off, cap.read_k, 0.0f);
		const size_t n_copy = std::min<size_t>(weights.size(), cap.read_k);
		for (size_t j = 0u; j < n_copy; j++)
			cap.reads[dst_off + j] = weights[j];
	}

	void scope_record_routing(uint32_t visit,
				  const int32_t *exp_ids,
				  const float *exp_weights,
				  uint32_t tok_idx,
				  const scope::ScopePlan &plan,
				  scope::ScopeStepCapture &cap) const
	{
		if ((plan.flags & scope::kScopeCaptureRouting) == 0u || !cfg_.is_moe() ||
		    cfg_.n_experts_used == 0u || visit >= cap.n_moe_layers)
			return;
		const uint32_t top_k   = cfg_.n_experts_used;
		const size_t   src_off = static_cast<size_t>(tok_idx) * top_k;
		const size_t   dst_off = static_cast<size_t>(visit) * top_k;
		if (dst_off + top_k > cap.expert_ids.size() || dst_off + top_k > cap.expert_shares.size())
			return;
		double sum_w = 0.0;
		for (uint32_t k = 0u; k < top_k; k++) {
			const float w = exp_weights[src_off + k];
			if (std::isfinite(w) && w > 0.0f)
				sum_w += static_cast<double>(w);
		}
		for (uint32_t k = 0u; k < top_k; k++) {
			const int32_t eid = exp_ids[src_off + k];
			cap.expert_ids[dst_off + k] = (eid >= 0 && eid <= 0xFFFF) ? static_cast<uint16_t>(eid) : 0u;
			const float w = exp_weights[src_off + k];
			if (sum_w > 0.0 && std::isfinite(w) && w > 0.0f) {
				const long q = std::lround((static_cast<double>(w) / sum_w) * 255.0);
				cap.expert_shares[dst_off + k] = static_cast<uint8_t>(std::clamp<long>(q, 0L, 255L));
			} else {
				cap.expert_shares[dst_off + k] = 0u;
			}
		}
	}

	void scope_record_writes_and_lens(uint32_t visit,
					  const float *h_before,
					  const float *h_after,
					  const scope::ScopePlan &plan,
					  scope::ScopeStepCapture &cap) const
	{
		if (!h_after || visit >= schedule_.size())
			return;
		const uint32_t d = cfg_.d_model;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u && h_before &&
		    visit < cap.writes.size() && visit < cap.shares.size()) {
			const uint32_t phys      = schedule_[visit].layer;
			const bool     new_block = (phys % cfg_.inkling2.attn_res_block == 0u);
			double delta_sq = 0.0;
			double base_sq  = 0.0;
			for (uint32_t i = 0u; i < d; i++) {
				const double b    = static_cast<double>(h_before[i]);
				const double a    = static_cast<double>(h_after[i]);
				const double diff = new_block ? a : (a - b);
				delta_sq += diff * diff;
				base_sq  += b * b;
			}
			cap.writes[visit] = static_cast<float>(std::sqrt(delta_sq));
			if (visit == 0u) {
				cap.shares[visit] = 0.0f;
			} else {
				const double denom = std::max(std::sqrt(base_sq), 1e-12);
				cap.shares[visit]  = static_cast<float>(std::sqrt(delta_sq) / denom);
			}
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), visit);
			if (it != plan.lens_layers.end() && *it == visit) {
				const size_t slot_idx = static_cast<size_t>(it - plan.lens_layers.begin());
				if (slot_idx < cap.lens_captured.size() &&
				    (slot_idx + 1u) * d <= cap.lens_hidden.size()) {
					std::memcpy(cap.lens_hidden.data() + slot_idx * d,
						    h_after, static_cast<size_t>(d) * sizeof(float));
					cap.lens_captured[slot_idx] = 1u;
				}
			}
		}
	}

	/* ------------------------------------------------------------------ */
	/* Members                                                             */
	/* ------------------------------------------------------------------ */

	macrdna_metal_ctx_t *mctx_      = nullptr;
	bool                owns_mctx_ = false;
	id<MTLDevice>       device_    = nil;
	id<MTLCommandQueue> queue_     = nil;
	id<MTLLibrary>      library_   = nil;
	id<MTLLibrary>      metal4_library_ = nil;
	id<MTLBuffer>       dummy_buf_ = nil;
	std::string         device_name_;
	uint64_t            recommended_working_set_bytes_ = 0u;
	uint64_t            max_buffer_length_             = 0u;
	std::string         metal4_status_;
	MetalQuantRegistry  quant_reg_;
	MatmulPath          matmul_path_ = MatmulPath::Auto;

	id<MTLComputePipelineState> pso_copy_        = nil;
	id<MTLComputePipelineState> pso_copy_bank_   = nil;
	id<MTLComputePipelineState> pso_zero_f32_    = nil;
	id<MTLComputePipelineState> pso_rmsnorm_     = nil;
	id<MTLComputePipelineState> pso_add_res_     = nil;
	id<MTLComputePipelineState> pso_pack_f16_    = nil;
	id<MTLComputePipelineState> pso_unpack_f16_  = nil;
	id<MTLComputePipelineState> pso_add_f16_     = nil;
	id<MTLComputePipelineState> pso_mix_         = nil;
	id<MTLComputePipelineState> pso_ctrl_concat_ = nil;
	id<MTLComputePipelineState> pso_ctrl_apply_  = nil;
	id<MTLComputePipelineState> pso_conv_        = nil;
	id<MTLComputePipelineState> pso_prep_        = nil;
	id<MTLComputePipelineState> pso_prep_commit_ = nil;
	id<MTLComputePipelineState> pso_attn_        = nil;
	id<MTLComputePipelineState> pso_commit_      = nil;
	id<MTLComputePipelineState> pso_router_      = nil;
	id<MTLComputePipelineState> pso_softcap_     = nil;
	id<MTLComputePipelineState> pso_moe_group_   = nil;
	id<MTLComputePipelineState> pso_moe_gather_  = nil;
	id<MTLComputePipelineState> pso_moe_ungroup_ = nil;
	id<MTLComputePipelineState> pso_scope_steer_ = nil;

	ModelConfig                cfg_;
	std::vector<Inkling2Visit> schedule_;
	uint32_t                   layer_start_  = 0u;
	uint32_t                   layer_end_    = 0u;
	bool                       has_embed_    = false;
	bool                       has_head_     = false;
	bool                       experts_only_ = false;
	uint32_t                   exp_start_    = 0u;
	uint32_t                   exp_end_      = 0u;
	std::vector<LayerGpu>      layers_;
	MetalWeight                token_embd_;
	MetalWeight                lm_head_;
	id<MTLBuffer>              embd_norm_w_      = nil;
	id<MTLBuffer>              output_norm_w_    = nil;
	id<MTLBuffer>              output_res_query_ = nil;
	id<MTLBuffer>              ones_             = nil;
	id<MTLBuffer>              ones_exp_         = nil;

	std::vector<std::vector<VisitGpu>> slots_;
	Inkling2KvState                    kv_;      /* paged K / V geometry, block pool and snapshot framing */
	std::vector<id<MTLBuffer>>         kv_k_;    /* per visit: [block][Hkv][16][k_row_bytes] */
	std::vector<id<MTLBuffer>>         kv_v_;
	id<MTLBuffer>                      block_table_buf_ = nil; /* [slot][max_blocks_per_slot] pool block ids */
	uint32_t                           max_slots_   = 0u;
	uint32_t                           max_seq_len_ = 0u;

	Scratch       scratch_;
	id<MTLBuffer> logits_buf_    = nil;
	id<MTLBuffer> steer_staging_buf_ = nil;
	size_t        steer_staging_cap_ = 0u;
	uint32_t      n_hidden_      = 0u; /* tokens in the hidden buffer */
	DepthMeta     depth_;              /* cross-visit depth-residual and loop-pass metadata */
	uint32_t      cur_           = 0u; /* rotating residual buffer holding the current stream */
	int           enc_err_       = 0;

	/* Transient state across run_layer_split_moe_{begin,local,finish}. */
	uint32_t               split_visit_    = 0xFFFFFFFFu;
	uint32_t               split_n_tokens_ = 0u;
	bool                   split_batched_  = false;
	bool                   split_local_ready_ = false;
	uint32_t               split_slot_id_  = 0u;
	uint32_t               split_pos_      = 0u;
	std::vector<BatchItem> split_batch_items_;

	std::vector<id<MTLCommandBuffer>> pending_cbs_;
	bool                              pending_error_ = false;
	std::vector<float>     split_pre_hidden_;

	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan                *scope_plan_    = nullptr;
	scope::ScopeStepCapture               *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *>  scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_inkling2_metal_backend(macrdna_metal_ctx_t *mctx)
{
	auto be = std::make_unique<Inkling2MetalBackend>();
	@autoreleasepool {
		if (be->init(mctx) != 0)
			return nullptr;
	}
	return be;
}

} /* namespace cinder */
