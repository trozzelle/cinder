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

#include "backend.h"
#include "inkling2_model.h"
#include "kernels/metal_params.h"
#include "metal_ops_embedded.inc"
#include "metal_quant_ops.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mach-o/dyld.h>
#include <memory>
#include <string>
#include <unistd.h>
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

std::string executable_dir()
{
	uint32_t sz = 0u;
	(void)_NSGetExecutablePath(nullptr, &sz);
	if (sz == 0u)
		return {};
	std::string buf(sz, '\0');
	if (_NSGetExecutablePath(buf.data(), &sz) != 0)
		return {};
	buf.resize(std::strlen(buf.c_str()));
	char resolved[PATH_MAX];
	if (::realpath(buf.c_str(), resolved) != nullptr)
		buf = resolved;
	const size_t slash = buf.find_last_of('/');
	return (slash != std::string::npos) ? buf.substr(0, slash) : std::string{};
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
	}
};

/* KV cache and convolution history of one visit of one slot. */
struct VisitGpu {
	id<MTLBuffer> k    = nil; /* [rows][kv_dim] F16 */
	id<MTLBuffer> v    = nil;
	id<MTLBuffer> conv = nil; /* [conv_channels][kernel - 1] F32, oldest tap first */
	uint32_t      rows = 0u;
};

/* Transient buffers of one forward over up to `cap` tokens. */
struct Scratch {
	uint32_t cap = 0u;

	id<MTLBuffer> hidden = nil; /* [cap][d]: embedding in, final residual out */
	id<MTLBuffer> x[3]   = {};  /* rotating residual buffers [cap][d] */
	id<MTLBuffer> blk     = nil; /* [max_blocks][cap][d] normalized block states */
	id<MTLBuffer> fin_blk = nil; /* [max_blocks][cap][d] block states at the end of the stack */
	id<MTLBuffer> bank    = nil; /* [max_blocks][cap][d] message bank of the previous pass */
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

	id<MTLBuffer> router_logits  = nil;
	id<MTLBuffer> expert_ids     = nil;
	id<MTLBuffer> expert_weights = nil;
	id<MTLBuffer> moe_act        = nil;
	id<MTLBuffer> head_h         = nil; /* [cap][d] */

	void release()
	{
		id<MTLBuffer> *singles[] = {&hidden, &blk, &fin_blk, &bank, &bank_out, &prelude_x,
					    &in_buf, &mixed, &msgs, &ctrl_g, &q, &k, &v, &rel, &sink,
					    &gate, &dyn_k, &dyn_v, &att, &kc, &vc, &router_logits,
					    &expert_ids, &expert_weights, &moe_act, &head_h};
		for (id<MTLBuffer> *b : singles)
			release_buf(*b);
		for (uint32_t i = 0u; i < 3u; i++) {
			release_buf(x[i]);
			release_buf(ctrl_low[i]);
			release_buf(ctrl_gain[i]);
			release_buf(ctrl_forget[i]);
		}
		cap = 0u;
	}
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
			cinder_metal_ctx_destroy(mctx_);
			mctx_ = nullptr;
		}
	}

	int init(cinder_metal_ctx_t *mctx)
	{
		if (mctx) {
			mctx_      = mctx;
			owns_mctx_ = false;
		} else {
			const int rc = cinder_metal_ctx_create(&mctx_);
			if (rc != 0 || !mctx_)
				return rc != 0 ? rc : -ENODEV;
			owns_mctx_ = true;
		}

		struct cinder_metal_device_info dinfo;
		std::memset(&dinfo, 0, sizeof(dinfo));
		if (cinder_metal_get_device_info(mctx_, &dinfo) == 0 && dinfo.name[0] != '\0')
			device_name_ = dinfo.name;
		else
			device_name_ = "Apple Silicon Metal";
		device_name_ += " (Inkling 2)";

		void *raw_dev   = cinder_metal_ctx_mtl_device(mctx_);
		void *raw_queue = cinder_metal_ctx_mtl_queue(mctx_);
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
		/* The looped core and depth residuals need the whole stack on one backend. */
		if (layer_start != 0u || layer_end != cfg.n_layers || !load_embed || !load_head ||
		    slice.experts_only || slice.load_mtp || slice.exp_start != 0u ||
		    (slice.exp_end != 0xFFFFFFFFu && slice.exp_end != cfg.n_experts))
			return -ENOTSUP;
		int rc = check_kernel_limits(cfg);
		if (rc != 0)
			return rc;

		Inkling2Weights w;
		std::string err;
		rc = resolve_inkling2_weights(store, cfg, w, &err);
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
			cfg_      = cfg;
			schedule_ = inkling2_visit_schedule(cfg_);
			rc = upload_weights(w);
			if (rc != 0) {
				clear_weights();
				schedule_.clear();
			}
		}
		n_hidden_     = 0u;
		n_fin_blocks_ = 0u;
		return rc;
	}

	int alloc_state_paged(const KvPoolConfig &kv) override
	{
		if (schedule_.empty())
			return -EINVAL;
		if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots)
			return -EINVAL;
		if (kv.kv_type_k != KvCacheType::F16 || kv.kv_type_v != KvCacheType::F16)
			return -ENOTSUP;

		(void)sync();
		const uint32_t kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
		const size_t conv_bytes = f32_bytes(static_cast<size_t>(inkling2_conv_channels(cfg_)) *
						    (cfg_.inkling2.shortconv_kernel - 1u));
		int rc = 0;
		@autoreleasepool {
			clear_state();
			slots_.assign(kv.max_slots, {});
			for (auto &slot : slots_) {
				slot.resize(schedule_.size());
				for (size_t v = 0u; v < schedule_.size() && rc == 0; v++) {
					VisitGpu &st = slot[v];
					st.rows = cfg_.inkling2.is_swa(schedule_[v].layer)
							  ? std::min(cfg_.inkling2.sliding_window, kv.max_seq_len)
							  : kv.max_seq_len;
					const size_t kv_bytes = static_cast<size_t>(st.rows) * kv_dim * sizeof(uint16_t);
					/* K / V rows are only read after being written; only the history is zeroed. */
					st.k    = alloc_buf(kv_bytes);
					st.v    = alloc_buf(kv_bytes);
					st.conv = alloc_zero_buf(conv_bytes);
					if (st.k == nil || st.v == nil || st.conv == nil)
						rc = -ENOMEM;
				}
			}
			if (rc != 0)
				clear_state();
		}
		if (rc != 0)
			return rc;
		max_slots_   = kv.max_slots;
		max_seq_len_ = kv.max_seq_len;
		return 0;
	}

	uint32_t max_slots() const override { return std::max(1u, max_slots_); }

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= slots_.size())
			return;
		(void)sync();
		const size_t conv_bytes = f32_bytes(static_cast<size_t>(inkling2_conv_channels(cfg_)) *
						    (cfg_.inkling2.shortconv_kernel - 1u));
		for (VisitGpu &st : slots_[slot_id]) {
			if (st.conv != nil)
				std::memset([st.conv contents], 0, conv_bytes);
		}
	}

	void reset_state() override
	{
		for (uint32_t s = 0u; s < slots_.size(); s++)
			reset_slot(s);
	}

	int snapshot_recurrent_state() override { return -ENOTSUP; }
	int rollback_recurrent_state() override { return -ENOTSUP; }

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (schedule_.empty() || !token_ids || n_tokens == 0u)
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
		n_hidden_     = n_tokens;
		n_fin_blocks_ = 0u;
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
		if (layer_start != 0u || layer_end != cfg_.n_layers)
			return -ENOTSUP;
		if (slot_id >= slots_.size() || n_tokens == 0u || n_tokens > n_hidden_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;

		Pass pass;
		pass.slot = slot_id;
		pass.pos  = pos;
		pass.n    = n_tokens;
		return run_passes(&pass, 1u);
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		if (n_items == 0u || layer_start == layer_end)
			return 0;
		if (layer_start != 0u || layer_end != cfg_.n_layers)
			return -ENOTSUP;
		const int rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (rc != 0)
			return rc;
		if (n_items > n_hidden_ || slots_.empty())
			return -EINVAL;
		Pass passes[kMaxBatchSlots];
		for (uint32_t i = 0u; i < n_items; i++) {
			passes[i].slot = items[i].slot_id;
			passes[i].pos  = items[i].pos;
			passes[i].n    = 1u;
		}
		return run_passes(passes, n_items);
	}

	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only, float *logits_out) override
	{
		if (!logits_out || n_tokens == 0u || n_tokens > n_hidden_ || n_fin_blocks_ == 0u ||
		    !lm_head_.valid())
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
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

			/* Depth mix of the final residual stream with every block state, then output norm. */
			encode_mix(enc, at(scratch_.fin_blk), block_stride(), n_fin_blocks_,
				   at(scratch_.hidden), first, n_out, at(output_res_query_), 1u, nil,
				   at(scratch_.head_h));
			encode_rmsnorm(enc, at(scratch_.head_h), output_norm_w_, at(scratch_.head_h), n_out, d,
				       cfg_.rms_eps);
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

	/* Single-backend topologies only: hidden/state transport is not offered. */
	int write_hidden_to_shared(cinder_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return -ENOTSUP;
	}
	int read_hidden_from_shared(cinder_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return -ENOTSUP;
	}
	size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
	int export_layer_state(uint32_t, uint32_t, uint32_t, cinder_metal_buf_t *, size_t) override
	{
		return -ENOTSUP;
	}
	int import_layer_state(uint32_t, uint32_t, uint32_t, cinder_metal_buf_t *, size_t) override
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
			{"ink2_copy_f32",    &Inkling2MetalBackend::pso_copy_,        1u},
			{"rmsnorm",          &Inkling2MetalBackend::pso_rmsnorm_,     256u},
			{"add_residual",     &Inkling2MetalBackend::pso_add_res_,     1u},
			{"ink2_mix",         &Inkling2MetalBackend::pso_mix_,         kMixThreads},
			{"ink2_ctrl_concat", &Inkling2MetalBackend::pso_ctrl_concat_, kMixThreads},
			{"ink2_ctrl_apply",  &Inkling2MetalBackend::pso_ctrl_apply_,  kMixThreads},
			{"ink2_conv",        &Inkling2MetalBackend::pso_conv_,        64u},
			{"ink2_qkrv_prep",   &Inkling2MetalBackend::pso_prep_,        128u},
			{"ink2_attention",   &Inkling2MetalBackend::pso_attn_,        32u * kAttnSimdgroups},
			{"ink2_kv_commit",   &Inkling2MetalBackend::pso_commit_,      1u},
			{"ink2_router",      &Inkling2MetalBackend::pso_router_,      128u},
			{"ink2_softcap",     &Inkling2MetalBackend::pso_softcap_,     1u},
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

	int compile_embedded_source()
	{
		NSString *src = [[NSString alloc] initWithBytes:kEmbeddedMetalOpsSource
							 length:sizeof(kEmbeddedMetalOpsSource) - 1u
						       encoding:NSUTF8StringEncoding];
		if (src == nil)
			return -EINVAL;
		NSError *err = nil;
		library_ = [device_ newLibraryWithSource:src options:nil error:&err];
		[src release];
		if (library_ == nil) {
			const char *desc = err != nil ? [[err localizedDescription] UTF8String]
						      : "Metal library compile failed";
			std::fprintf(stderr, "Inkling2MetalBackend: compiling <embedded metal_ops.metal> failed:\n%s\n",
				     desc);
			return -EINVAL;
		}
		return 0;
	}

	int compile_pipelines()
	{
		int rc = -ENOENT;
		const char *env_path = std::getenv("CINDER_METAL_KERNELS_PATH");
		if (env_path && env_path[0] != '\0') {
			const std::string p(env_path);
			if (!ends_with(p, ".metallib")) {
				std::fprintf(stderr,
					     "Inkling2MetalBackend: CINDER_METAL_KERNELS_PATH must name a "
					     ".metallib (got '%s')\n", p.c_str());
				return -EINVAL;
			}
			rc = load_metallib_file(p);
			if (rc != 0)
				return rc;
		} else {
			const std::string exe_dir = executable_dir();
			if (!exe_dir.empty()) {
				const std::string candidates[] = {
					exe_dir + "/engine/metal_ops.metallib",
					exe_dir + "/metal_ops.metallib",
				};
				for (const auto &p : candidates) {
					if (access(p.c_str(), R_OK) == 0 && load_metallib_file(p) == 0) {
						rc = 0;
						break;
					}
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
		std::vector<std::string> candidates;
		const char *env_path = std::getenv("CINDER_METAL4_METALLIB");
		if (env_path && env_path[0] != '\0')
			candidates.emplace_back(env_path);
		const std::string exe_dir = executable_dir();
		if (!exe_dir.empty()) {
			candidates.push_back(exe_dir + "/../../share/cinder/metal4_ops.metallib");
			candidates.push_back(exe_dir + "/engine/metal4_ops.metallib");
			candidates.push_back(exe_dir + "/metal4_ops.metallib");
		}
		candidates.emplace_back("build/engine/metal4_ops.metallib");

		for (const auto &path : candidates) {
			if (access(path.c_str(), R_OK) != 0)
				continue;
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
		bool ok = cfg.n_heads > 0u && cfg.n_kv_heads > 0u && (cfg.n_heads % cfg.n_kv_heads) == 0u &&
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

	/* Every expert of a 3D tensor [K, R, n_experts]. */
	int upload_experts(const TensorView &tv, MetalExpertWeight &out)
	{
		out.release();
		if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u || tv.dims[2] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[2] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		int rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						    static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;

		const uint32_t n_exp = static_cast<uint32_t>(tv.dims[2]);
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
		out.n_experts      = n_exp;

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t exp_stride = 0u;
			size_t byte_off = 0u, slice_bytes = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, n_exp, exp_stride, byte_off,
							   slice_bytes) != 0 ||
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
		lw.swa         = src.swa;
		lw.has_loop    = src.has_loop;
		lw.rel_extent  = src.rel_extent;
		lw.attn_res_nq = src.attn_res_nq;

		int rc = 0;
		auto chk = [&](int v) {
			if (rc == 0)
				rc = v;
		};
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
		chk(upload_experts(src.gate_up_exps, lw.gate_up));
		chk(upload_experts(src.down_exps, lw.down));
		if (rc != 0)
			return rc;
		/* The registry must offer the SiTU gate/up kernel for this expert format. */
		const MetalQuantOps *ops = quant_reg_.find_ops(lw.gate_up.format);
		if (!ops || !ops->encode_moe_gate_up_situ)
			return -ENOTSUP;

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
		chk(upload_vector(src.gate_up_scale, lw.gate_up_scale));
		chk(upload_vector(src.down_scale, lw.down_scale));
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
		int rc = upload_matrix(w.token_embd, token_embd_);
		if (rc == 0)
			rc = upload_vector(w.token_embd_norm, embd_norm_w_);
		if (rc == 0)
			rc = upload_vector(w.output_norm, output_norm_w_);
		if (rc == 0)
			rc = upload_vector(w.output_res_query, output_res_query_);
		/* Only the unpadded vocabulary rows are computed. */
		if (rc == 0)
			rc = upload_matrix(w.lm_head, lm_head_, cfg_.vocab_size);
		if (rc == 0) {
			const std::vector<float> ones(cfg_.d_model, 1.0f);
			rc = upload_vector(ones, ones_);
		}
		if (rc != 0)
			return rc;
		layers_.assign(w.layers.size(), LayerGpu{});
		for (uint32_t l = 0u; l < w.layers.size() && rc == 0; l++)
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
		for (LayerGpu &lw : layers_)
			lw.release();
		layers_.clear();
	}

	void clear_state()
	{
		for (auto &slot : slots_) {
			for (VisitGpu &st : slot) {
				release_buf(st.k);
				release_buf(st.v);
				release_buf(st.conv);
			}
		}
		slots_.clear();
		max_slots_   = 0u;
		max_seq_len_ = 0u;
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

		Scratch &s = scratch_;
		s.cap = cap;
		bool ok = true;
		auto f32 = [&](id<MTLBuffer> &dst, size_t elems) {
			dst = alloc_buf(f32_bytes(elems));
			ok = ok && dst != nil;
		};
		f32(s.hidden, nd);
		for (uint32_t i = 0u; i < 3u; i++)
			f32(s.x[i], nd);
		f32(s.blk, n_blocks * nd);
		f32(s.fin_blk, n_blocks * nd);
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
		s.kc = alloc_buf(static_cast<size_t>(cap) * kvd * sizeof(uint16_t));
		s.vc = alloc_buf(static_cast<size_t>(cap) * kvd * sizeof(uint16_t));
		f32(s.router_logits, static_cast<size_t>(cap) * cfg_.n_experts);
		s.expert_ids = alloc_buf(static_cast<size_t>(cap) * cfg_.n_experts_used * sizeof(int32_t));
		f32(s.expert_weights, static_cast<size_t>(cap) * cfg_.n_experts_used);
		f32(s.moe_act, static_cast<size_t>(cap) * cfg_.n_experts_used * cfg_.d_ff_expert);
		f32(s.head_h, nd);
		ok = ok && s.kc != nil && s.vc != nil && s.expert_ids != nil;
		if (!ok) {
			s.release();
			return -ENOMEM;
		}
		n_hidden_     = 0u;
		n_fin_blocks_ = 0u;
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

	/* ------------------------------------------------------------------ */
	/* One visit of one layer                                              */
	/* ------------------------------------------------------------------ */

	/*
	 * `cur_` indexes the rotating residual buffer holding the layer input; on return it
	 * holds the layer output. `nb_` counts the block states pushed so far.
	 */
	void encode_visit(id<MTLComputeCommandEncoder> enc, uint32_t v, const Pass &ps, bool msgs)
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
		const bool swa     = lw.swa;

		const Ref x_in = at(s.x[cur_]);
		const Ref blocks = at(s.blk);

		/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
		const Ref in_buf = at(s.in_buf);
		Ref in_j[3];
		if (lw.attn_res_nq > 0u) {
			if (!msgs) {
				encode_mix(enc, blocks, block_stride(), nb_, x_in, 0u, n,
					   at(lw.attn_res_query), lw.attn_res_nq, lw.in_norm_w, in_buf);
				for (uint32_t j = 0u; j < 3u; j++)
					in_j[j] = at(s.in_buf, f32_bytes((swa ? 0u : j) * nd));
			} else {
				encode_mix(enc, blocks, block_stride(), nb_, x_in, 0u, n,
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

		Ink2PrepParams pp{};
		pp.n         = n;
		pp.pos       = ps.pos;
		pp.H         = H;
		pp.Hkv       = Hkv;
		pp.hd        = hd;
		pp.R         = R;
		pp.log_floor = ik.log_scale_floor;
		pp.use_tau   = swa ? 0u : 1u;
		pp.alpha     = ik.log_scale_alpha;
		pp.qk_clip   = ik.qk_clip;
		pp.rel_clip  = ik.rel_clip;
		pp.rms_eps   = cfg_.rms_eps;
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
		[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		/* Attention over the chunk and the cache, then commit the chunk to the cache ring. */
		Ink2AttnParams ap{};
		ap.n          = n;
		ap.pos        = ps.pos;
		ap.H          = H;
		ap.Hkv        = Hkv;
		ap.hd         = hd;
		ap.R          = R;
		ap.window     = swa ? ik.sliding_window : 0u;
		ap.rows       = vst.rows;
		ap.rel_extent = lw.rel_extent;
		ap.scale      = 1.0f / std::sqrt(static_cast<float>(hd));
		ap.split      = attention_split(n * H);
		[enc setComputePipelineState:pso_attn_];
		[enc setBuffer:s.q offset:0 atIndex:0];
		[enc setBuffer:s.rel offset:0 atIndex:1];
		[enc setBuffer:s.sink offset:0 atIndex:2];
		[enc setBuffer:s.gate offset:0 atIndex:3];
		[enc setBuffer:s.kc offset:0 atIndex:4];
		[enc setBuffer:s.vc offset:0 atIndex:5];
		[enc setBuffer:vst.k offset:0 atIndex:6];
		[enc setBuffer:vst.v offset:0 atIndex:7];
		[enc setBuffer:lw.rel_bias offset:0 atIndex:8];
		[enc setBuffer:s.att offset:0 atIndex:9];
		[enc setBytes:&ap length:sizeof(ap) atIndex:10];
		[enc dispatchThreadgroups:MTLSizeMake(ceil_div(n * H, kAttnSimdgroups / ap.split), 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(32u * kAttnSimdgroups, 1u, 1u)];

		Ink2CommitParams cp{};
		cp.pos     = ps.pos;
		cp.kvd     = kvd;
		cp.rows    = vst.rows;
		cp.t0      = (n > vst.rows) ? n - vst.rows : 0u;
		cp.n_write = n - cp.t0;
		[enc setComputePipelineState:pso_commit_];
		[enc setBuffer:s.kc offset:0 atIndex:0];
		[enc setBuffer:s.vc offset:0 atIndex:1];
		[enc setBuffer:vst.k offset:0 atIndex:2];
		[enc setBuffer:vst.v offset:0 atIndex:3];
		[enc setBytes:&cp length:sizeof(cp) atIndex:4];
		dispatch_1d(enc, pso_commit_, cp.n_write * kvd);

		/* Output projection and post convolution. */
		const uint32_t o_idx = (cur_ + 1u) % 3u;
		mm(enc, at(s.att), n, lw.wo, s.x[o_idx]);
		encode_conv(enc, at(s.x[o_idx]), d, n, lw.attn_post_conv,
			    at(vst.conv, f32_bytes(2u * static_cast<size_t>(kvd) * P)), Ref{}, 0u);

		/* The first layer of each block opens a new residual stream. */
		if (l % ik.attn_res_block == 0u) {
			encode_rmsnorm(enc, x_in, ones_, at(s.blk, f32_bytes(static_cast<size_t>(nb_) * block_stride())),
				       n, d, kMixNormEps);
			nb_++;
		} else {
			encode_add(enc, at(s.x[o_idx]), x_in, nd);
		}
		cur_ = o_idx;

		/* MoE branch. */
		const Ref x_mid = at(s.x[cur_]);
		if (!msgs) {
			encode_mix(enc, blocks, block_stride(), nb_, x_mid, 0u, n, at(lw.ffn_res_query), 1u,
				   lw.ffn_norm, at(s.in_buf));
		} else {
			encode_mix(enc, blocks, block_stride(), nb_, x_mid, 0u, n, at(lw.ffn_res_query), 1u,
				   nil, at(s.mixed));
			encode_controllers(enc, lw, kInkling2CtrlFfn, 1u, n, at(s.mixed), 0u, lw.ffn_norm,
					   at(s.in_buf));
		}
		mm(enc, at(s.in_buf), n, lw.router, s.router_logits);

		Ink2RouterParams rp{};
		rp.n             = n;
		rp.n_experts     = cfg_.n_experts;
		rp.top_k         = cfg_.n_experts_used;
		rp.norm_weights  = cfg_.expert_weights_norm ? 1u : 0u;
		rp.weights_scale = cfg_.expert_weights_scale;
		rp.norm_eps      = kRouterNormEps;
		[enc setComputePipelineState:pso_router_];
		[enc setBuffer:s.router_logits offset:0 atIndex:0];
		[enc setBuffer:lw.router_bias offset:0 atIndex:1];
		[enc setBuffer:lw.down_scale offset:0 atIndex:2];
		[enc setBuffer:s.expert_ids offset:0 atIndex:3];
		[enc setBuffer:s.expert_weights offset:0 atIndex:4];
		[enc setBytes:&rp length:sizeof(rp) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(ceil_div(n, 4u), 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

		int rc = quant_reg_.encode_moe_gate_up_situ(enc, s.in_buf, lw.gate_up, lw.gate_up_scale,
							    s.expert_ids, s.moe_act, n, cfg_.n_experts_used, d,
							    cfg_.d_ff_expert, 0u, cfg_.n_experts, ik.situ_beta,
							    ik.situ_linear_beta);
		if (rc != 0)
			note_error(rc, "encode_moe_gate_up_situ");
		const uint32_t m_idx = (cur_ + 1u) % 3u;
		rc = quant_reg_.encode_moe_down(enc, s.moe_act, lw.down, s.expert_ids, s.expert_weights,
						s.x[m_idx], n, cfg_.n_experts_used, cfg_.d_ff_expert, d, 0u,
						cfg_.n_experts);
		if (rc != 0)
			note_error(rc, "encode_moe_down");
		encode_conv(enc, at(s.x[m_idx]), d, n, lw.ffn_post_conv,
			    at(vst.conv, f32_bytes((2u * static_cast<size_t>(kvd) + d) * P)), Ref{}, 0u);
		encode_add(enc, at(s.x[m_idx]), x_mid, nd);
		cur_ = m_idx;
	}

	/* ------------------------------------------------------------------ */
	/* The whole stack                                                     */
	/* ------------------------------------------------------------------ */

	/* Encodes prelude, loop passes and coda for one chunk; the result stays in x[cur_] / blk. */
	void encode_stack(id<MTLComputeCommandEncoder> enc, const Pass &ps)
	{
		const Inkling2Params &ik = cfg_.inkling2;
		const size_t nd = static_cast<size_t>(ps.n) * cfg_.d_model;
		nb_  = 0u;
		cur_ = 0u;
		encode_copy(enc, at(scratch_.hidden, f32_bytes(static_cast<size_t>(ps.row0) * cfg_.d_model)),
			    at(scratch_.x[cur_]), nd);

		uint32_t v = 0u;
		for (; v < schedule_.size() && !schedule_[v].core; v++)
			encode_visit(enc, v, ps, false);

		uint32_t prelude_nb = nb_;
		if (ik.loop_passes > 1u)
			encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.prelude_x), nd);
		for (uint32_t pass = 0u; pass < ik.loop_passes; pass++) {
			uint32_t n_bank = 0u;
			if (pass > 0u) {
				/* The previous pass's later blocks and output feed the messages; restart from the prelude. */
				n_bank = nb_ - prelude_nb - 1u;
				for (uint32_t b = 0u; b < n_bank; b++)
					encode_copy(enc,
						    at(scratch_.blk, f32_bytes(static_cast<size_t>(prelude_nb + 1u + b) *
									       block_stride())),
						    at(scratch_.bank, f32_bytes(static_cast<size_t>(b) * block_stride())),
						    nd);
				encode_copy(enc, at(scratch_.x[cur_]), at(scratch_.bank_out), nd);
				encode_copy(enc, at(scratch_.prelude_x), at(scratch_.x[cur_]), nd);
				nb_ = prelude_nb;
			}
			for (uint32_t l = ik.loop_start; l < ik.loop_end; l++, v++) {
				if (pass > 0u) {
					encode_mix(enc, at(scratch_.bank), block_stride(), n_bank, at(scratch_.bank_out), 0u,
						   ps.n, at(layers_[l].msg_query), kInkling2CtrlCount, nil,
						   at(scratch_.msgs));
				}
				encode_visit(enc, v, ps, pass > 0u);
			}
		}
		for (; v < schedule_.size(); v++)
			encode_visit(enc, v, ps, false);

		/* Publish the final residual and block states for the head (or the next item). */
		encode_copy(enc, at(scratch_.x[cur_]),
			    at(scratch_.hidden, f32_bytes(static_cast<size_t>(ps.row0) * cfg_.d_model)), nd);
		for (uint32_t b = 0u; b < nb_; b++)
			encode_copy(enc, at(scratch_.blk, f32_bytes(static_cast<size_t>(b) * block_stride())),
				    at(scratch_.fin_blk, f32_bytes(static_cast<size_t>(b) * block_stride() +
								   static_cast<size_t>(ps.row0) * cfg_.d_model)),
				    nd);
	}

	/* One command buffer for `count` single-slot passes (a chunk, or one token per batch item). */
	int run_passes(Pass *passes, uint32_t count)
	{
		int rc = 0;
		@autoreleasepool {
			id<MTLCommandBuffer> cb = [queue_ commandBuffer];
			id<MTLComputeCommandEncoder> enc = (cb != nil) ? [cb computeCommandEncoder] : nil;
			if (enc == nil)
				return -ENOMEM;
			uint32_t blocks_after = 0u;
			for (uint32_t i = 0u; i < count; i++) {
				passes[i].row0 = (count == 1u) ? 0u : i;
				encode_stack(enc, passes[i]);
				blocks_after = nb_;
			}
			[enc endEncoding];
			if (enc_err_ != 0) {
				rc = enc_err_;
				enc_err_ = 0;
				return rc; /* never committed: the results would be garbage */
			}
			[cb commit];
			track_cb(cb);
			n_fin_blocks_ = blocks_after;
		}
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Members                                                             */
	/* ------------------------------------------------------------------ */

	cinder_metal_ctx_t *mctx_      = nullptr;
	bool                owns_mctx_ = false;
	id<MTLDevice>       device_    = nil;
	id<MTLCommandQueue> queue_     = nil;
	id<MTLLibrary>      library_   = nil;
	id<MTLLibrary>      metal4_library_ = nil;
	id<MTLBuffer>       dummy_buf_ = nil;
	std::string         device_name_;
	std::string         metal4_status_;
	MetalQuantRegistry  quant_reg_;
	MatmulPath          matmul_path_ = MatmulPath::Auto;

	id<MTLComputePipelineState> pso_copy_        = nil;
	id<MTLComputePipelineState> pso_rmsnorm_     = nil;
	id<MTLComputePipelineState> pso_add_res_     = nil;
	id<MTLComputePipelineState> pso_mix_         = nil;
	id<MTLComputePipelineState> pso_ctrl_concat_ = nil;
	id<MTLComputePipelineState> pso_ctrl_apply_  = nil;
	id<MTLComputePipelineState> pso_conv_        = nil;
	id<MTLComputePipelineState> pso_prep_        = nil;
	id<MTLComputePipelineState> pso_attn_        = nil;
	id<MTLComputePipelineState> pso_commit_      = nil;
	id<MTLComputePipelineState> pso_router_      = nil;
	id<MTLComputePipelineState> pso_softcap_     = nil;

	ModelConfig                cfg_;
	std::vector<Inkling2Visit> schedule_;
	std::vector<LayerGpu>      layers_;
	MetalWeight                token_embd_;
	MetalWeight                lm_head_;
	id<MTLBuffer>              embd_norm_w_      = nil;
	id<MTLBuffer>              output_norm_w_    = nil;
	id<MTLBuffer>              output_res_query_ = nil;
	id<MTLBuffer>              ones_             = nil;

	std::vector<std::vector<VisitGpu>> slots_;
	uint32_t                           max_slots_   = 0u;
	uint32_t                           max_seq_len_ = 0u;

	Scratch       scratch_;
	id<MTLBuffer> logits_buf_    = nil;
	uint32_t      n_hidden_      = 0u; /* tokens in the hidden buffer */
	uint32_t      n_fin_blocks_  = 0u; /* block states available to the head */
	uint32_t      nb_            = 0u; /* block states pushed in the current stack */
	uint32_t      cur_           = 0u; /* rotating residual buffer holding the current stream */
	int           enc_err_       = 0;

	std::vector<id<MTLCommandBuffer>> pending_cbs_;
	bool                              pending_error_ = false;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_inkling2_metal_backend(cinder_metal_ctx_t *mctx)
{
	auto be = std::make_unique<Inkling2MetalBackend>();
	@autoreleasepool {
		if (be->init(mctx) != 0)
			return nullptr;
	}
	return be;
}

} /* namespace cinder */
