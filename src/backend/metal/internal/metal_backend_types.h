/*
 * Cinder: backend/metal/internal/metal_backend_types.h
 *
 * Private shared types and helpers for the Apple Silicon Metal backend.
 * Never include outside src/backend/metal/.
 */
#ifndef CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_TYPES_H
#define CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_TYPES_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/common/scope_capture.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/glm5_model.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace cinder::metal_internal
{

inline size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

/* Threadgroup bytes of mla_prefill_flash (layout documented in mla_ops.metal). */
inline size_t mla_flash_tg_bytes(uint32_t dq, uint32_t dv)
{
	const size_t dqp = (dq + 7u) & ~size_t{7u};
	const size_t dvp = (dv + 7u) & ~size_t{7u};
	const size_t dmax = std::max(dqp, dvp);
	size_t b = 0u;
	b += 32u * (dqp + 8u) * 2u;  /* sh_Q: 32 query rows, half */
	b += 16u * (dmax + 8u) * 2u; /* sh_KV: one 16-position K / V tile, half */
	b += 32u * 16u * 4u;         /* sh_S */
	b += 32u * 16u * 2u;         /* sh_P */
	b += 4u * 64u * 4u;          /* o_fix: one 8x8 tile per simdgroup */
	b += 3u * 32u * 4u;          /* sh_m, sh_l, sh_alpha */
	return align16(b);
}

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

inline uint8_t *slot_ptr(id<MTLBuffer> buf, uint32_t slot_id, size_t slot_bytes)
{
	return (buf != nil) ? (static_cast<uint8_t *>([buf contents]) +
	                       static_cast<size_t>(slot_id) * slot_bytes)
	                    : nullptr;
}

inline void zero_buf_slot(id<MTLBuffer> buf, uint32_t slot_id, size_t slot_bytes)
{
	if (buf != nil && slot_bytes > 0u)
		std::memset(slot_ptr(buf, slot_id, slot_bytes), 0, slot_bytes);
}

inline void unpack_batch_items(const BatchItem *items, uint32_t n_items, uint32_t *slot_ids,
                               uint32_t *positions)
{
	for (uint32_t i = 0u; i < n_items; i++) {
		slot_ids[i] = items[i].slot_id;
		positions[i] = items[i].pos;
	}
}

/*
 * Which part of a layer's FFN sublayer to encode. A cached MoE layer is split around the routed
 * experts, which the host runs between two command buffers: Pre ends after the router, Post
 * resumes with the expert output in proj_buf_.
 */
enum class MoeStage { Full, Pre, Post };

struct SlotBatchSpec {
	uint32_t slot_id = 0u;
	uint32_t pos = 0u;
	uint32_t n_tokens = 0u;
	const uint32_t *batch_slot_ids = nullptr;
	const uint32_t *batch_positions = nullptr;

	bool is_batched() const
	{
		return batch_slot_ids != nullptr;
	}

	static SlotBatchSpec single(uint32_t slot_id, uint32_t pos, uint32_t n_tokens)
	{
		return SlotBatchSpec{slot_id, pos, n_tokens, nullptr, nullptr};
	}

	static SlotBatchSpec batched(const uint32_t *slot_ids, const uint32_t *positions,
	                             uint32_t n_items)
	{
		return SlotBatchSpec{0u, 0u, n_items, slot_ids, positions};
	}
};

/* -------------------------------------------------------------------------- */
/* Metal weight & state structs                                               */
/* -------------------------------------------------------------------------- */

struct MetalMhcWeights {
	id<MTLBuffer> norm_w = nil;
	MetalWeight down_inject;
	MetalWeight down;
	MetalWeight up;
	MetalWeight inject;
	uint32_t low_rank = 0u;
	bool is_fused = false;
	bool valid = false;
};

/*
 * DeepSeek-family Multi-head Latent Attention projections of one layer (cfg.arch == DeepSeekMla).
 * Every matrix goes through the quantization registry, so any checkpoint format works; kv_b alone
 * is dequantized once into the FP16 absorbed-weight cache w_kvb [n_heads * (qk_nope + v_head)]
 * [kv_lora] that both the absorbed decode kernels and the prefill decompression GEMM read.
 */
struct MetalMlaWeights {
	bool present = false;
	bool has_q_lora = false;
	MetalWeight q; /* direct Q (q_lora_rank == 0) */
	MetalWeight q_a;
	MetalWeight q_b;
	MetalWeight kv_a;
	id<MTLBuffer> q_bias = nil;
	id<MTLBuffer> q_a_bias = nil;
	id<MTLBuffer> kv_a_bias = nil;
	id<MTLBuffer> q_a_norm_w = nil;
	id<MTLBuffer> kv_a_norm_w = nil;
	id<MTLBuffer> w_kvb = nil;
};

/*
 * GLM-5.3 generalized mHC parameters of one sub-layer site (the attention or the FFN side of a layer). fn / base stay FP32
 * and the three scales host-side: glm5_mhc_pre runs the flat-stream projection and the Sinkhorn mix in FP32 on every matmul
 * path, so the residual mixing never sees an FP16 operand rounding.
 */
struct MetalGlm5Hc {
	id<MTLBuffer> fn = nil;   /* [(2 + hc) * hc][hc * d_model] */
	id<MTLBuffer> base = nil; /* [(2 + hc) * hc] */
	float scale[3] = {1.0f, 1.0f, 1.0f};
	bool valid = false;
};

/* Kimi Delta Attention of one layer; its q / k / v / output projections are the layer's attn_q / attn_k / attn_v / attn_output. */
struct MetalKdaWeights {
	bool present = false;
	MetalWeight f_a;              /* decay gate: [d_model, head_dim] */
	MetalWeight f_b;              /* [head_dim, width] */
	MetalWeight g_a;              /* output gate: [d_model, head_dim] */
	MetalWeight g_b;              /* [head_dim, width] */
	MetalWeight b;                /* [d_model, num_heads] */
	id<MTLBuffer> conv_w = nil;   /* FP32 [3 * width][conv_kernel]: q, k, v channels */
	id<MTLBuffer> a_log = nil;    /* FP32 [num_heads] */
	id<MTLBuffer> dt_bias = nil;  /* FP32 [width] */
	id<MTLBuffer> o_norm_w = nil; /* FP32 [head_dim] */
};

/* DSA indexer of one MLA layer (the attention projections are lw.mla). The key-pool gate and bias exist only for kpool > 1. */
struct MetalDsaWeights {
	bool present = false;
	MetalWeight wq_b;             /* indexer queries from the normalized q_a latent */
	MetalWeight wk;               /* indexer key from the layer input */
	MetalWeight weights_proj;     /* per-head score weights */
	MetalWeight pool_gate;        /* key-pool gate (kpool > 1) */
	id<MTLBuffer> k_norm_w = nil; /* FP32 LayerNorm weight [head_dim] */
	id<MTLBuffer> k_norm_b = nil; /* FP32 LayerNorm bias [head_dim]; nil: none */
	id<MTLBuffer> ape = nil; /* FP32 key-pool position bias [kpool][head_dim] (kpool > 1) */
};

struct MetalLayerWeights {
	LayerKind kind = LayerKind::FullAttention;

	id<MTLBuffer> attn_norm_w = nil;
	id<MTLBuffer> ffn_norm_w = nil;
	MetalMhcWeights hc_attn;
	MetalMhcWeights hc_ffn;

	/* DeepSeek-family MLA attention; its output projection is attn_output below */
	MetalMlaWeights mla;

	/* GLM-5.3 (Glm5Next): generalized mHC at the attention / FFN sites (the norms above stay in use), KDA, DSA indexer */
	MetalGlm5Hc glm5_hc_attn;
	MetalGlm5Hc glm5_hc_ffn;
	MetalKdaWeights kda;
	MetalDsaWeights dsa;

	/* FullAttention */
	MetalWeight attn_q;
	MetalWeight attn_k;
	MetalWeight attn_v;
	MetalWeight attn_output;
	id<MTLBuffer> attn_q_bias = nil;
	id<MTLBuffer> attn_k_bias = nil;
	id<MTLBuffer> attn_v_bias = nil;
	id<MTLBuffer> attn_output_bias = nil;
	bool has_fused_qkv = false;
	bool split_fused_qkv = false;
	MetalWeight attn_qkv_full;
	id<MTLBuffer> attn_qkv_bias = nil;
	id<MTLBuffer> attn_q_norm_w = nil;
	id<MTLBuffer> attn_k_norm_w = nil;
	id<MTLBuffer> attn_sinks = nil;
	bool has_output_gate = false;
	bool use_rope = true;
	bool use_weightless_qk_norm = false;
	bool use_attn_temp = false;
	uint32_t n_kv_heads = 0u;
	uint32_t head_dim = 0u;
	int32_t kv_source_layer = -1;
	bool k_eq_v = false;
	bool has_v_norm_weightless = false;

	/* Bidirectional encoder: LayerNorm biases and post-sublayer norms */
	id<MTLBuffer> attn_norm_b = nil;
	id<MTLBuffer> ffn_norm_b = nil;
	id<MTLBuffer> attn_post_norm_w = nil;
	id<MTLBuffer> attn_post_norm_b = nil;
	id<MTLBuffer> ffn_post_norm_w = nil;
	id<MTLBuffer> ffn_post_norm_b = nil;

	/* QSA Sparse Indexer (qwen4exp FullAttention layers) */
	bool has_qsa = false;
	bool has_fused_idx_qk = false;
	uint32_t qsa_kpool = 0u;
	MetalWeight idx_q;
	MetalWeight idx_k;
	MetalWeight idx_qk; /* fused fallback for non-row-sliceable formats */
	id<MTLBuffer> idx_q_norm_w = nil;
	id<MTLBuffer> idx_k_norm_w = nil;

	/* LinearAttention (Qwen3.5 / Qwen3.6 / Qwen4Exp Gated DeltaNet) */
	bool has_fused_qkvz = false;
	bool has_fused_ba = false;
	MetalWeight attn_qkv;
	MetalWeight attn_gate;
	MetalWeight attn_qkvz; /* fused fallback for non-row-sliceable formats */
	MetalWeight ssm_alpha;
	MetalWeight ssm_beta;
	MetalWeight ssm_ba; /* fused [beta | alpha] fallback for non-row-sliceable formats */
	MetalWeight ssm_out;
	id<MTLBuffer> ssm_dt_bias = nil;
	id<MTLBuffer> ssm_a = nil;
	id<MTLBuffer> ssm_conv1d_w = nil;
	id<MTLBuffer> ssm_norm_w = nil;

	/*
	 * Mamba-2 (Nemotron-H, Granite 4.0 Hybrid, Bamba) and ShortConv (LFM2): ssm_in is the fused input
	 * projection; ssm_conv1d_w ([channel][k]), ssm_norm_w and ssm_out are shared with the DeltaNet fields.
	 */
	MetalWeight ssm_in;
	id<MTLBuffer> ssm_in_bias = nil;
	id<MTLBuffer> ssm_conv1d_bias = nil;
	id<MTLBuffer> ssm_out_bias = nil;
	id<MTLBuffer> ssm_d = nil;

	/* Non-gated ReLU^2 experts / shared expert and the Nemotron-H latent MoE bottleneck */
	bool moe_non_gated = false;
	bool shared_non_gated = false;
	uint32_t moe_latent_dim = 0u;
	MetalWeight moe_latent_down;
	MetalWeight moe_latent_up;
	id<MTLBuffer> moe_latent_down_bias = nil;
	id<MTLBuffer> moe_latent_up_bias = nil;

	/* PLE Per-Layer N-Gram Hash Embeddings (qwen4exp) */
	bool has_ple = false;
	uint32_t ple_layer_idx = 0u;
	MetalWeight ple_key;
	MetalWeight ple_value;
	id<MTLBuffer> ple_key_norm_w = nil;
	id<MTLBuffer> ple_hidden_norm_w = nil;
	id<MTLBuffer> ple_conv_norm_w = nil;
	id<MTLBuffer> ple_conv1d_w = nil;
	uint32_t ple_n_groups = 1u;
	uint32_t ple_key_streams = 1u;
	uint32_t ple_conv_streams = 1u;
	bool ple_k_norm_per_stream = false;
	bool ple_h_norm_per_stream = false;
	bool ple_c_norm_per_stream = false;

	/* Dense SwiGLU FFN */
	MetalWeight ffn_gate;
	MetalWeight ffn_up;
	MetalWeight ffn_down;

	/* Bidirectional encoder FFN: fused gate | up projection and optional biases (a 2-matrix GELU FFN leaves ffn_gate empty) */
	bool has_ffn_gate_up = false;
	MetalWeight ffn_gate_up;
	id<MTLBuffer> ffn_gate_up_bias = nil;
	id<MTLBuffer> ffn_gate_bias = nil;
	id<MTLBuffer> ffn_up_bias = nil;
	id<MTLBuffer> ffn_down_bias = nil;

	/* MoE FFN (qwen35moe / qwen4exp) */
	bool is_moe = false;
	bool moe_fused_gate_up = false;
	uint32_t exp_start = 0u;
	uint32_t exp_end = 0u;
	MetalWeight ffn_gate_inp;
	MetalExpertWeight ffn_gate_exps;
	MetalExpertWeight ffn_up_exps;
	MetalExpertWeight ffn_gate_up_exps;
	MetalExpertWeight ffn_down_exps;
	id<MTLBuffer> moe_router_bias = nil;       /* [n_experts] (noaux_tc or pre-gate bias) */
	id<MTLBuffer> moe_gate_up_exps_bias = nil; /* [n_local, 2 * d_ff_exp] FP32 */
	id<MTLBuffer> moe_gate_exps_bias = nil;    /* [n_local, d_ff_exp] FP32 */
	id<MTLBuffer> moe_up_exps_bias = nil;      /* [n_local, d_ff_exp] FP32 */
	id<MTLBuffer> moe_down_exps_bias = nil;    /* [n_local, d_model] FP32 */

	/*
	 * Cached MoE layer: the GPU holds `moe_cache_slots` expert slots (and [slots, row] bias rows)
	 * instead of [exp_start, exp_end); misses stream from the ModelStore via tv_moe_* metadata.
	 */
	bool moe_cached = false;
	uint32_t moe_cache_slots = 0u;
	TensorView tv_moe_gate_up;
	TensorView tv_moe_gate;
	TensorView tv_moe_up;
	TensorView tv_moe_down;
	TensorView tv_moe_gate_up_bias;
	TensorView tv_moe_gate_bias;
	TensorView tv_moe_up_bias;
	TensorView tv_moe_down_bias;
	id<MTLBuffer> moe_gate_f16 =
		nil; /* swiglu_limit layers: FP16 [n_local][d_ff_exp][d_model] */
	id<MTLBuffer> moe_up_f16 = nil;
	id<MTLBuffer> moe_router_scale = nil;     /* [d_model] (Gemma 4 router.scale) */
	id<MTLBuffer> moe_per_expert_scale = nil; /* [n_experts] (Gemma 4 per_expert_scale) */
	id<MTLBuffer> ffn_pre_norm_2_w = nil;     /* [d_model] (Gemma 4 pre_ffw_norm_2) */
	id<MTLBuffer> ffn_post_norm_1_w = nil;    /* [d_model] (Gemma 4 post_ffw_norm_1) */
	id<MTLBuffer> ffn_post_norm_2_w = nil;    /* [d_model] (Gemma 4 post_ffw_norm_2) */

	bool has_gemma4_ple = false;
	MetalWeight gemma4_ple_inp_gate;
	MetalWeight gemma4_ple_proj;
	id<MTLBuffer> gemma4_ple_post_norm_w = nil;
	float layer_output_scale = 1.0f;

	/* Gemma 3n AltUp / Laurel / Gaussian Top-K sparsity */
	bool has_altup = false;
	id<MTLBuffer> altup_correct_coef = nil; /* FP32 [p * p] */
	id<MTLBuffer> altup_predict_coef = nil; /* FP32 [p * p * p] */
	id<MTLBuffer> altup_correct_scale =
		nil; /* FP32 [d_model] (nil when cfg.altup_correct_scale is false) */
	id<MTLBuffer> altup_router_norm_w = nil; /* FP32 [d_model] */
	MetalWeight altup_router;                /* [d_model, p] */
	bool has_laurel = false;
	MetalWeight laurel_l;                   /* [d_model, laurel_rank] */
	MetalWeight laurel_r;                   /* [laurel_rank, d_model] */
	id<MTLBuffer> laurel_post_norm_w = nil; /* FP32 [d_model] */
	float ffn_sparsity_std_mul = -std::numeric_limits<float>::infinity();

	bool has_shared_expert = false;
	id<MTLBuffer> ffn_gate_inp_shexp = nil;
	bool has_fused_shexp_gu = false;
	MetalWeight ffn_gate_shexp;
	MetalWeight ffn_up_shexp;
	MetalWeight ffn_gate_up_shexp; /* fused fallback for non-row-sliceable formats */
	MetalWeight ffn_down_shexp;
};

struct MetalMtpWeights {
	bool loaded = false;
	id<MTLBuffer> enorm_w = nil;
	id<MTLBuffer> hnorm_w = nil;
	id<MTLBuffer> head_norm_w = nil;
	uint32_t enorm_dim = 0u;
	uint32_t hnorm_dim = 0u;
	MetalWeight eh_proj;
	MetalMhcWeights hc_head;
	MetalLayerWeights layer;
};

struct LoraProjectAParams {
	uint64_t x_byte_offset;
	uint32_t in_dim;
	uint32_t rank;
	uint32_t n_tokens;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};
static_assert(sizeof(LoraProjectAParams) == 32u, "LoraProjectAParams must be 32 bytes");

struct LoraProjectBParams {
	uint64_t y_byte_offset;
	uint32_t out_stride;
	uint32_t out_offset;
	uint32_t out_dim;
	uint32_t rank;
	uint32_t n_tokens;
	float eff_scale;
};
static_assert(sizeof(LoraProjectBParams) == 32u, "LoraProjectBParams must be 32 bytes");

struct MetalLoraTarget {
	LoraSlotKey base_key{};
	uint32_t in_dim = 0u;
	uint32_t out_dim = 0u;
	uint32_t out_offset = 0u;
	uint32_t rank = 0u;
	float base_scale = 1.0f;
	id<MTLBuffer> a_buf = nil;
	id<MTLBuffer> b_buf = nil;

	MetalLoraTarget() = default;
	MetalLoraTarget(const MetalLoraTarget &) = delete;
	MetalLoraTarget &operator=(const MetalLoraTarget &) = delete;
	MetalLoraTarget(MetalLoraTarget &&o) noexcept
	    : base_key(o.base_key), in_dim(o.in_dim), out_dim(o.out_dim), out_offset(o.out_offset),
	      rank(o.rank), base_scale(o.base_scale), a_buf(o.a_buf), b_buf(o.b_buf)
	{
		o.a_buf = nil;
		o.b_buf = nil;
	}
	MetalLoraTarget &operator=(MetalLoraTarget &&o) noexcept
	{
		if (this != &o) {
			release();
			base_key = o.base_key;
			in_dim = o.in_dim;
			out_dim = o.out_dim;
			out_offset = o.out_offset;
			rank = o.rank;
			base_scale = o.base_scale;
			a_buf = o.a_buf;
			b_buf = o.b_buf;
			o.a_buf = nil;
			o.b_buf = nil;
		}
		return *this;
	}
	~MetalLoraTarget()
	{
		release();
	}

	void release()
	{
		release_buf(a_buf);
		release_buf(b_buf);
	}
};

struct MetalLoraAdapter {
	std::vector<MetalLoraTarget> targets;
};

struct ActiveMetalLoraEntry {
	const MetalLoraTarget *target = nullptr;
	float eff_scale = 1.0f;
};

struct MetalLayerState {
	/* FullAttention head-major paged KV pools: [num_blocks, n_kv_heads, 16, row_bytes] */
	id<MTLBuffer> k_pool = nil;
	id<MTLBuffer> v_pool = nil;
	size_t k_pool_bytes = 0u;
	size_t v_pool_bytes = 0u;
	uint32_t ring_blocks =
		0u; /* > 0: bounded per-slot SWA ring (k_pool / v_pool hold only ring blocks) */
	uint32_t kv_cap_blocks = 0u; /* > 0: capacity (blocks) of paged k_pool / v_pool */
	uint32_t sliding_window =
		0u; /* > 0: attention restricted to the last sliding_window positions */
	bool rope_local = false; /* Layer uses the unscaled local rope_theta_local table */

	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	id<MTLBuffer> k_cache = nil;
	id<MTLBuffer> v_cache = nil;
	size_t kv_bytes = 0u;

	/* QSA Sparse Indexer FP32 caches */
	id<MTLBuffer> idx_k_raw = nil;
	id<MTLBuffer> idx_k_pool = nil;
	size_t idx_k_raw_bytes = 0u;
	size_t idx_k_pool_bytes = 0u;

	/* DSA indexer FP32 caches (per slot): per-token [key | pool gate] rows and the pooled block keys */
	id<MTLBuffer> dsa_idx = nil;
	id<MTLBuffer> dsa_pool = nil;
	size_t dsa_idx_bytes = 0u;
	size_t dsa_pool_bytes = 0u;

	/* LinearAttention / KDA FP32 recurrent states + 1-slot snapshot + K+1 history ring */
	id<MTLBuffer> conv_state = nil;
	id<MTLBuffer> delta_s = nil;
	id<MTLBuffer> snap_conv_state = nil;
	id<MTLBuffer> snap_delta_s = nil;
	id<MTLBuffer> hist_conv = nil;
	id<MTLBuffer> hist_s = nil;
	size_t conv_bytes = 0u;
	size_t s_bytes = 0u;
	uint32_t hist_ssm_cursor = 0u;

	/* PLE dilated conv1d FP32 rolling state + snapshot + history ring */
	id<MTLBuffer> ple_conv_state = nil;
	id<MTLBuffer> snap_ple_conv_state = nil;
	id<MTLBuffer> hist_ple_conv = nil;
	size_t ple_conv_bytes = 0u;
	uint32_t hist_ple_cursor = 0u;
};

struct MlaCacheView {
	id<MTLBuffer> pool = nil;
	id<MTLBuffer> bt = nil;
	NSUInteger pool_off = 0u;
	uint32_t kv_type = 0u;
	uint32_t row_bytes = 0u;
	uint32_t max_blocks = 0u;
	uint32_t is_paged = 0u;
};

struct PackedSteerOp {
	size_t byte_offset = 0u;
	uint32_t n_remove = 0u;
	uint32_t has_add = 0u;
};
using PackedSteerMap = std::unordered_map<const scope::SteerOp *, PackedSteerOp>;

} /* namespace cinder::metal_internal */

#endif /* CINDER_BACKEND_METAL_INTERNAL_METAL_BACKEND_TYPES_H */
