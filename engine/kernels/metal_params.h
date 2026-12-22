/*
 * Cinder Stage 2b.1 / 2b.2: engine/kernels/metal_params.h
 *
 * Exact kernel parameter structs shared by both engine/backend_metal.mm
 * (Objective-C++20) and engine/kernels/metal_ops.metal (Metal 4 MSL).
 */
#ifndef CINDER_ENGINE_METAL_PARAMS_H
#define CINDER_ENGINE_METAL_PARAMS_H

#ifdef __METAL_VERSION__
typedef uint  cinder_u32;
typedef ulong cinder_u64;
#else
#include <cstdint>
typedef uint32_t cinder_u32;
typedef uint64_t cinder_u64;
#endif

struct EmbedParams {
	cinder_u32 n_tokens;
	cinder_u32 d_model;
	cinder_u32 row_bytes;
	cinder_u32 ggml_type;
	cinder_u32 has_scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct RmsNormParams {
	cinder_u32 n_rows;
	cinder_u32 dim;
	float      eps;
	cinder_u32 x_elem_offset;
};

struct MatmulParams {
	cinder_u32 n_tokens;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 row_bytes;
	cinder_u32 has_bias;
	cinder_u32 has_scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct SplitQGateParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
};

struct SplitQkvParams {
	cinder_u32 n_tokens;
	cinder_u32 q_dim;
	cinder_u32 kv_dim;
	cinder_u32 pad0;
};

struct SplitPairParams {
	cinder_u32 n_tokens;
	cinder_u32 a_dim;
	cinder_u32 b_dim;
	cinder_u32 pad0;
};

struct RopeParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 rotary_dim;
	cinder_u32 pos;
	float mscale; /* cos / sin attention-magnitude scale (YaRN); 1.0 otherwise */
	cinder_u32 rope_neox;
	cinder_u32 pad0;
};

struct KvWriteParams {
	cinder_u32 n_tokens;
	cinder_u32 n_kv_heads;
	cinder_u32 head_dim;
	cinder_u32 pos;
};

struct AttnParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 n_kv_heads;
	cinder_u32 head_dim;
	cinder_u32 pos;
	cinder_u32 has_output_gate;
	float      scale;
};

struct KvWritePagedParams {
	cinder_u32 n_tokens;
	cinder_u32 n_kv_heads;
	cinder_u32 head_dim;
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type_k;
	cinder_u32 kv_type_v;
	cinder_u32 k_row_bytes;
	cinder_u32 v_row_bytes;
	cinder_u32 is_batched;
	cinder_u32 use_group32; /* 1 when head_dim % 32 == 0 */
	cinder_u32
		ring_blocks; /* > 0: bounded per-slot SWA ring, block = sid * ring_blocks + blk % ring_blocks */
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct AttnPagedParams {
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 n_kv_heads;
	cinder_u32 head_dim;
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type_k;
	cinder_u32 kv_type_v;
	cinder_u32 k_row_bytes;
	cinder_u32 v_row_bytes;
	cinder_u32 has_output_gate;
	cinder_u32 is_batched;
	cinder_u32 n_splits;
	float      scale;
	cinder_u32 sliding_window; /* > 0: attend only to the last sliding_window positions */
	cinder_u32 ring_blocks;    /* > 0: bounded per-slot SWA ring addressing */
	float attn_logit_softcap;  /* > 0: score = cap * tanh(score / cap) after scaling */
	cinder_u32 has_attn_sinks; /* > 0: fold per-head sink logit sinks[h] once into softmax */
	cinder_u32 swa_is_chunked; /* > 0: chunked local attn min_pos = (q_pos / W) * W */
	cinder_u32 has_bidir_mask; /* > 0: SWA blockwise bidirectional attention upper bounds */
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct AttnSplitKReduceParams {
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 n_splits;
	cinder_u32 has_output_gate;
	cinder_u32 kv_type_v;
	cinder_u32 has_attn_sinks;
	cinder_u32 pad0;
};

struct ElemParams {
	cinder_u32 count;
};

struct ScaleParams {
	cinder_u32 count;
	float scale;
};

struct QAttnTempParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 pos_base;
	float attn_temp_scale;
	float attn_temp_floor_scale;
	cinder_u32 is_batched;
	float attn_temp_pos_offset;
};

struct Conv1dParams {
	cinder_u32 n_tokens;
	cinder_u32 qkv_dim;
	cinder_u32 conv_k;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
};

struct DeltaNetParams {
	cinder_u32 n_tokens;
	cinder_u32 qkv_dim;
	cinder_u32 inner_dim;
	cinder_u32 k_heads;
	cinder_u32 v_heads;
	cinder_u32 k_dim;
	cinder_u32 v_dim;
	float      rms_eps;
	cinder_u32 gate_sigmoid;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
	cinder_u32 v_head_interleaved;
	cinder_u32 state_is_bf16;
};

struct DeltaNetChunkParams {
	cinder_u32 n_tokens;
	cinder_u32 qkv_dim;
	cinder_u32 inner_dim;
	cinder_u32 k_heads;
	cinder_u32 v_heads;
	cinder_u32 k_dim;
	cinder_u32 v_dim;
	float      rms_eps;
	cinder_u32 gate_sigmoid;
	cinder_u32 n_chunks;
	cinder_u32 v_head_interleaved;
	cinder_u32 state_is_bf16;
};

struct CastWireParams {
	cinder_u64 half_offset;
	cinder_u32 count;
	cinder_u32 pad;
};

struct MoeRouterParams {
	cinder_u32 n_tokens;
	cinder_u32 n_experts;
	cinder_u32 top_k;
	cinder_u32 norm_weights;
	float      weights_scale;
	cinder_u32 softmax_after_topk;
	cinder_u32 sigmoid;
	cinder_u32 has_per_expert_scale;
};

struct MoeGateUpParams {
	cinder_u64 gate_exp_stride;
	cinder_u64 up_exp_stride;
	cinder_u64 up_base_offset;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_model;
	cinder_u32 d_ff_exp;
	cinder_u32 gate_row_bytes;
	cinder_u32 up_row_bytes;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 gate_type;
	cinder_u32 up_type;
	cinder_u32 g_has_scale;
	cinder_u32 g_scale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 u_has_scale;
	cinder_u32 u_scale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
};

struct MoeDownParams {
	cinder_u64 down_exp_stride;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_ff_exp;
	cinder_u32 d_model;
	cinder_u32 down_row_bytes;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 has_scale;
	cinder_u32 scale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 pad;
};

struct SharedExpGateParams {
	cinder_u32 n_tokens;
	cinder_u32 d_model;
	cinder_u32 has_gate;
};

struct MhcBroadcastParams {
	cinder_u32 n_tokens;
	cinder_u32 hc_mult;
	cinder_u32 d_model;
};

struct MhcRmsNormParams {
	cinder_u32 n_tokens;
	cinder_u32 hc_mult;
	cinder_u32 d_model;
	float      eps;
	cinder_u32 x_elem_offset;
};

struct MhcScaleSiluParams {
	cinder_u32 n_tokens;
	cinder_u32 low_rank;
	cinder_u32 hc_mult;
	cinder_u32 is_fused;
	cinder_u32 has_inject;
};

struct MhcMixGatedParams {
	cinder_u32 n_tokens;
	cinder_u32 hc_mult;
	cinder_u32 d_model;
};

struct MhcCombineParams {
	cinder_u32 n_tokens;
	cinder_u32 hc_mult;
	cinder_u32 d_model;
};

struct QsaWriteRawParams {
	cinder_u32 n_tokens;
	cinder_u32 idx_dim;
	cinder_u32 pos;
};

struct QsaPoolParams {
	cinder_u32 b_start;
	cinder_u32 n_blocks;
	cinder_u32 kpool;
	cinder_u32 idx_dim;
	cinder_u32 idx_rdim;
	cinder_u32 has_norm;
	float      eps;
	float      rope_theta;
};

struct QsaSelectParams {
	cinder_u32 n_tokens;
	cinder_u32 pos;
	cinder_u32 kpool;
	cinder_u32 top_k_tok;
	cinder_u32 n_select_blocks;
	cinder_u32 max_blocks;
	cinder_u32 idx_n_heads;
	cinder_u32 idx_dim;
	float      scale;
};

struct QsaSparseAttnParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 n_kv_heads;
	cinder_u32 head_dim;
	cinder_u32 pos;
	cinder_u32 has_output_gate;
	cinder_u32 kpool;
	cinder_u32 max_select_blocks;
	float      scale;
	cinder_u32 slot_id;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type_k;
	cinder_u32 kv_type_v;
	cinder_u32 k_row_bytes;
	cinder_u32 v_row_bytes;
	cinder_u32 n_splits;
};

struct PleGateValueParams {
	cinder_u32 n_tokens;
	cinder_u32 hc_mult;
	cinder_u32 d_model;
	cinder_u32 n_groups;
	cinder_u32 key_streams;
	cinder_u32 has_k_norm;
	cinder_u32 has_h_norm;
	cinder_u32 k_norm_per_stream;
	cinder_u32 h_norm_per_stream;
	float      eps;
};

struct PleConvParams {
	cinder_u32 n_tokens;
	cinder_u32 channels;
	cinder_u32 conv_k;
	cinder_u32 dilation;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
};

struct PleAddParams {
	cinder_u32 n_tokens;
	cinder_u32 hc_mult;
	cinder_u32 d_model;
	cinder_u32 conv_streams;
};

struct Concat2dParams {
	cinder_u32 n_tokens;
	cinder_u32 dim_a;
	cinder_u32 dim_b;
};

struct MlxEmbedParams {
	cinder_u32 n_tokens;
	cinder_u32 d_model;
	cinder_u32 bits;
	cinder_u32 group_size;
	cinder_u32 w_row_words;
	cinder_u32 s_row_bytes;
	cinder_u32 b_row_bytes;
	cinder_u32 scale_dtype;
	cinder_u32 bias_dtype;
	cinder_u32 pad;
};

struct MlxMatmulParams {
	cinder_u32 n_tokens;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 w_row_words;
	cinder_u32 s_row_bytes;
	cinder_u32 b_row_bytes;
	cinder_u32 scale_dtype;
	cinder_u32 bias_dtype;
	cinder_u32 has_bias;
	cinder_u32 group_size;
};

struct MlxMoeGateUpParams {
	cinder_u64 gate_w_exp_words;
	cinder_u64 gate_s_exp_bytes;
	cinder_u64 gate_b_exp_bytes;
	cinder_u64 up_w_exp_words;
	cinder_u64 up_s_exp_bytes;
	cinder_u64 up_b_exp_bytes;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_model;
	cinder_u32 d_ff_exp;
	cinder_u32 up_row_offset;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 gate_w_row_words;
	cinder_u32 gate_s_row_bytes;
	cinder_u32 gate_b_row_bytes;
	cinder_u32 gate_scale_dtype;
	cinder_u32 gate_bias_dtype;
	cinder_u32 gate_bits;
	cinder_u32 gate_group_size;
	cinder_u32 up_w_row_words;
	cinder_u32 up_s_row_bytes;
	cinder_u32 up_b_row_bytes;
	cinder_u32 up_scale_dtype;
	cinder_u32 up_bias_dtype;
	cinder_u32 up_bits;
	cinder_u32 up_group_size;
	cinder_u32 pad;
};

struct MlxMoeDownParams {
	cinder_u64 down_w_exp_words;
	cinder_u64 down_s_exp_bytes;
	cinder_u64 down_b_exp_bytes;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_ff_exp;
	cinder_u32 d_model;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 down_w_row_words;
	cinder_u32 down_s_row_bytes;
	cinder_u32 down_b_row_bytes;
	cinder_u32 scale_dtype;
	cinder_u32 bias_dtype;
	cinder_u32 group_size;
};

struct MetalFp8EmbedParams {
	cinder_u32 d_model;
	cinder_u32 n_tokens;
	cinder_u32 vocab_size;
	cinder_u32 scale_dtype;
	cinder_u32 scale_layout; /* 0=InputVec, 1=OutputVec, 2=Tiled2D */
	cinder_u32 tile_r;
	cinder_u32 tile_k;
	cinder_u32 scale_row_elems;
	cinder_u32 tile_row_phase;
};

struct MetalFp8MatmulParams {
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 n_tokens;
	cinder_u32 has_bias;
	cinder_u32 scale_dtype;
	cinder_u32 scale_layout; /* 0=InputVec, 1=OutputVec, 2=Tiled2D */
	cinder_u32 tile_r;
	cinder_u32 tile_k;
	cinder_u32 scale_row_elems;
	cinder_u32 tile_row_phase;
};

struct MetalFp8MoeParams {
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 fused_gate_up;
	cinder_u32 pad0;
	cinder_u32 g_scale_dtype;
	cinder_u32 g_scale_layout;
	cinder_u32 g_tile_r;
	cinder_u32 g_tile_k;
	cinder_u32 g_scale_row_elems;
	cinder_u32 u_scale_dtype;
	cinder_u32 u_scale_layout;
	cinder_u32 u_tile_r;
	cinder_u32 u_tile_k;
	cinder_u32 u_scale_row_elems;
	cinder_u64 g_w_stride;
	cinder_u64 g_s_stride;
	cinder_u64 u_w_stride;
	cinder_u64 u_s_stride;
};

/* -------------------------------------------------------------------------- */
/* Token-grouped MoE prefill (moe_group_tokens + per-format grouped GEMM)      */
/*                                                                            */
/* Every struct below is a multiple of 16 bytes (u64 members first) so host    */
/* (Objective-C++) and MSL layouts agree without implicit padding.             */
/* -------------------------------------------------------------------------- */

/* Layout-identical to cinder::MoeGroupTileDesc (engine/moe_grouping.h). */
struct MetalMoeTileDesc {
	cinder_u32 local_exp; /* local expert index in [0, n_local) */
	cinder_u32 m_start;   /* first row in sorted_x / sorted_act / sorted_out */
	cinder_u32 m_len;     /* active rows: 1 <= m_len <= tile_m */
	cinder_u32 pad;
};

/*
 * Indirect dispatch records produced by moe_group_tokens. Each record is a
 * MTLDispatchThreadgroupsIndirectArguments ({x, y, z} threadgroups) padded to 16
 * bytes so the two records sit at fixed offsets inside one buffer.
 */
struct MetalMoeIndirectArgs {
	cinder_u32 gate_up[4]; /* {ceil(d_ff_exp / BN), tile_count, 1, 0} */
	cinder_u32 down[4];    /* {ceil(d_model  / BN), tile_count, 1, 0} */
};

/* Largest local expert count handled by the single-threadgroup grouping kernel. */
#define METAL_MOE_GROUP_MAX_LOCAL_EXPERTS 512u

/*
 * Matrix-core GEMM tile geometry shared by the host dispatch code and the kernels
 * (metal_mma.metal / metal4_mpp.metal): every matrix-core kernel runs 128 threads
 * and produces a [BM x 64] output tile; BM is 32 for Metal 3.1 simdgroup_matrix
 * and 64 for Metal 4 MPP matmul2d.
 */
#define METAL_MATMUL_THREADS 128u
#define METAL_MATMUL_BN      64u
#define METAL_MATMUL_BM_MMA  32u
#define METAL_MATMUL_BM_MPP  64u

struct MetalMoeGroupParams {
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 tile_m;       /* 32 (simdgroup_matrix) or 64 (Metal 4 MPP) rows per tile */
	cinder_u32 gate_up_cols; /* d_ff_exp: output columns of the grouped gate/up GEMM */
	cinder_u32 down_cols;    /* d_model: output columns of the grouped down GEMM */
	cinder_u32 col_tile;     /* output columns per threadgroup (BN = 64) */
};

struct MetalMoeGatherParams {
	cinder_u32 d_model;
	cinder_u32 n_local;  /* exp_end - exp_start: total_routed == expert_offsets[n_local] */
	cinder_u32 max_rows; /* n_tokens * top_k: grid rows; rows >= total_routed exit early */
	cinder_u32 pad;
};

/*
 * Grouped GGML GEMM: used by both moe_grouped_gate_up_swiglu_* (gate + up) and
 * moe_grouped_down_* (the down weight rides in the gate_* fields).
 */
struct MetalMoeGroupedGgmlParams {
	cinder_u64 gate_exp_stride;
	cinder_u64 up_exp_stride;
	cinder_u64 up_base_offset; /* byte offset of the up rows inside the up buffer (fused gate_up) */
	cinder_u32 K;              /* reduction length: d_model (gate/up) or d_ff_exp (down) */
	cinder_u32 R;              /* output columns:   d_ff_exp (gate/up) or d_model (down) */
	cinder_u32 gate_row_bytes;
	cinder_u32 up_row_bytes;
	cinder_u32 g_has_scale;          /* also used by moe_grouped_down_* */
	cinder_u32 g_scale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 u_has_scale;
	cinder_u32 u_scale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct MetalMoeGroupedMlxParams {
	cinder_u64 gate_w_exp_words;
	cinder_u64 gate_s_exp_bytes;
	cinder_u64 gate_b_exp_bytes;
	cinder_u64 up_w_exp_words;
	cinder_u64 up_s_exp_bytes;
	cinder_u64 up_b_exp_bytes;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 up_row_offset; /* rows to skip inside the up planes (fused gate_up) */
	cinder_u32 gate_w_row_words;
	cinder_u32 gate_s_row_bytes;
	cinder_u32 gate_b_row_bytes;
	cinder_u32 gate_scale_dtype;
	cinder_u32 gate_bias_dtype;
	cinder_u32 up_w_row_words;
	cinder_u32 up_s_row_bytes;
	cinder_u32 up_b_row_bytes;
	cinder_u32 up_scale_dtype;
	cinder_u32 up_bias_dtype;
	cinder_u32 gate_group_size;
	cinder_u32 up_group_size;
	cinder_u32 pad2;
};

struct MetalMoeGroupedFp8Params {
	cinder_u64 g_w_stride;
	cinder_u64 g_s_stride;
	cinder_u64 u_w_stride;
	cinder_u64 u_s_stride;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 fused_gate_up;
	cinder_u32 g_scale_dtype;
	cinder_u32 g_scale_layout;
	cinder_u32 g_tile_r;
	cinder_u32 g_tile_k;
	cinder_u32 g_scale_row_elems;
	cinder_u32 u_scale_dtype;
	cinder_u32 u_scale_layout;
	cinder_u32 u_tile_r;
	cinder_u32 u_tile_k;
	cinder_u32 u_scale_row_elems;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct MetalMoeUngroupParams {
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_model;
	cinder_u32 pad;
};

struct MoeRepeatXParams {
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_model;
	cinder_u32 pad0;
};

struct MoeGptOssSwiGluParams {
	cinder_u32 n_rows; /* decode: n_tokens * top_k; grouped: unused (uses tile_map) */
	cinder_u32 top_k;  /* decode: top_k */
	cinder_u32 d_ff_exp;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 is_fused;       /* 1: gate+up in raw_gu; 0: gate in out_act, up in raw_gu */
	cinder_u32 is_interleaved; /* 1 (when is_fused): even=gate, odd=up */
	cinder_u32 use_gptoss_act; /* 1: GptOssSwiGlu; 0: SwiGLU (or clamped SwiGLU if limit > 0) */
	cinder_u32 has_gu_bias;    /* 1: fused gate_up_exps_bias [n_local, 2 * d_ff_exp] */
	cinder_u32 has_g_bias;     /* 1: split gate_exps_bias [n_local, d_ff_exp] */
	cinder_u32 has_u_bias;     /* 1: split up_exps_bias [n_local, d_ff_exp] */
	cinder_u32 scale_input;    /* 1: scale (gate, up) by row_weights[row] before activation */
	float limit;
	float alpha;
	float up_bias;
	cinder_u32 use_geglu_tanh; /* 1 (when use_gptoss_act == 0): gelu_tanh(g) * u */
};

struct MoeDownBiasParams {
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_model;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* -------------------------------------------------------------------------- */
/* Native EXL3 (trellis + Hadamard) kernels: quant_exl3.metal /                */
/* metal4_quant_exl3.metal. Plane order: 0 = trellis (I16 OpaqueBlob),         */
/* 1 = suh (InputVec), 2 = svh (OutputVec / Tiled2D). Strides are in bytes.    */
/* -------------------------------------------------------------------------- */

struct MetalExl3MatmulParams {
	cinder_u32 n_tokens;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 N_pad;
	cinder_u32 halves;
	cinder_u32 codebook;
	cinder_u32 suh_dtype;
	cinder_u32 svh_dtype;
	cinder_u32 has_bias;
	cinder_u32 split_k;
};

/*
 * Per-token MoE decode kernels. For moe_gate_up_swiglu_exl3: K = d_model, R = d_ff_exp;
 * for moe_down_weighted_reduce_exl3: K = d_ff_exp, R = d_model and the down weight rides
 * in the gate_* fields. N_pad is the padded output width of the (fused or separate)
 * matrix whose trellis rows are N_pad / 16 tiles wide.
 */
struct MetalExl3MoeParams {
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 N_pad;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 fused_gate_up;
	cinder_u32 gate_halves;
	cinder_u32 gate_codebook;
	cinder_u32 gate_suh_dtype;
	cinder_u32 gate_svh_dtype;
	cinder_u32 up_halves;
	cinder_u32 up_codebook;
	cinder_u32 up_suh_dtype;
	cinder_u32 up_svh_dtype;
	cinder_u64 gate_trel_stride;
	cinder_u64 gate_suh_stride;
	cinder_u64 gate_svh_stride;
	cinder_u64 up_trel_stride;
	cinder_u64 up_suh_stride;
	cinder_u64 up_svh_stride;
	cinder_u32 split_k;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* Token-grouped MoE prefill GEMMs (the down weight rides in the gate_* fields). */
struct MetalExl3MoeGroupedParams {
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 N_pad;
	cinder_u32 fused_gate_up;
	cinder_u32 gate_halves;
	cinder_u32 gate_codebook;
	cinder_u32 gate_suh_dtype;
	cinder_u32 gate_svh_dtype;
	cinder_u32 up_halves;
	cinder_u32 up_codebook;
	cinder_u32 up_suh_dtype;
	cinder_u32 up_svh_dtype;
	cinder_u64 gate_trel_stride;
	cinder_u64 gate_suh_stride;
	cinder_u64 gate_svh_stride;
	cinder_u64 up_trel_stride;
	cinder_u64 up_suh_stride;
	cinder_u64 up_svh_stride;
};

/* -------------------------------------------------------------------------- */
/* Inkling 2 (inkling2_loop): engine/kernels/inkling2_ops.metal and the GGML   */
/* SiTU gate-up kernels of quant_ggml.metal.                                   */
/*                                                                            */
/* Every struct below is a multiple of 16 bytes (u64 members first) so host    */
/* (Objective-C++) and MSL layouts agree without implicit padding.             */
/* -------------------------------------------------------------------------- */

/*
 * ink2_mix: softmax depth mixing of the block states plus the normalized current
 * residual. Grid (nq, n) threadgroups; out is [nq][n][d].
 */
struct Ink2MixParams {
	cinder_u64 slot_stride; /* elements between consecutive block slots */
	cinder_u32 d;
	cinder_u32 n;           /* tokens mixed */
	cinder_u32 tok_off;     /* first token row inside cur and every block slot */
	cinder_u32 nb;          /* block states; norm(cur) is appended as the last state */
	cinder_u32 nq;          /* learned queries */
	cinder_u32 fuse_norm;   /* 1: RMS-normalize each output row with norm_w[query] */
	float      mix_eps;     /* eps of the in-kernel normalization of cur */
	float      norm_eps;    /* eps of the fused output normalization */
	float      scale;       /* 1 / sqrt(d) */
	cinder_u32 pad;
};

/* ink2_ctrl_concat / ink2_ctrl_apply: cross-pass message controllers. */
struct Ink2CtrlParams {
	cinder_u32 d;
	cinder_u32 n;
	cinder_u32 nj;         /* controllers handled by the dispatch (grid y) */
	cinder_u32 cur_stride; /* elements between controller inputs (0: all read the first) */
	cinder_u32 msg_stride; /* elements between controller messages */
	float      eps;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

/* ink2_conv: causal depthwise short convolution with residual and carried history. */
struct Ink2ConvParams {
	cinder_u32 C;          /* channels */
	cinder_u32 n;          /* tokens */
	cinder_u32 K;          /* taps; history holds K - 1 inputs per channel */
	cinder_u32 x_stride;   /* elements between token rows of x */
	cinder_u32 dyn_heads;  /* 0: no dynamic taps */
	cinder_u32 dyn_stride; /* elements between token rows of the dynamic taps */
	float      norm;       /* 1 / sqrt(static + dynamic taps + 1) */
	cinder_u32 pad;
};

/*
 * Paged KV view of one visit, shared by every KV-touching Ink2 kernel below: position p of the slot lives in
 * physical block (ring_blocks != 0 ? ring_base + (p >> 4) % ring_blocks : table[p >> 4]) of the visit's
 * [block][Hkv][16][row_bytes] array. kv_type_* is KV_TYPE_F16 / Q8_0 / Q4_0 (0 / 1 / 2) and *_row_bytes the
 * bytes of one head's row of that format.
 */

/* ink2_qkrv_prep: per-head L2 clips, log-scaled positions, V RMS norm, K / V rounded into staged cache rows. */
struct Ink2PrepParams {
	cinder_u32 n;
	cinder_u32 pos;
	cinder_u32 H;
	cinder_u32 Hkv;
	cinder_u32 hd;
	cinder_u32 R;
	cinder_u32 log_floor;
	cinder_u32 use_tau;    /* 1 on full-attention layers */
	float      alpha;
	float      qk_clip;
	float      rel_clip;
	float      rms_eps;
	cinder_u32 kv_type_k;
	cinder_u32 kv_type_v;
	cinder_u32 k_row_bytes;
	cinder_u32 v_row_bytes;
};

/* ink2_attention: relative-bias + sink attention over a chunk's staged rows and the paged visit cache. */
struct Ink2AttnParams {
	cinder_u32 n;
	cinder_u32 pos;
	cinder_u32 H;
	cinder_u32 Hkv;
	cinder_u32 hd;
	cinder_u32 R;
	cinder_u32 window;     /* 0: full attention */
	cinder_u32 cache_end;  /* keys below it come from the paged cache, the rest from the staged rows */
	cinder_u32 rel_extent;
	float      scale;
	cinder_u32 split;      /* simdgroups per (token, head): 1, 2, 4 or 8 */
	cinder_u32 kv_type_k;
	cinder_u32 kv_type_v;
	cinder_u32 k_row_bytes;
	cinder_u32 v_row_bytes;
	cinder_u32 ring_blocks; /* sliding visit: private ring blocks per slot; 0: table-addressed */
	cinder_u32 ring_base;   /* first ring block of the slot */
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* ink2_kv_commit: copies the staged rows of chunk tokens [t0, n) into the paged visit cache. */
struct Ink2CommitParams {
	cinder_u32 pos;
	cinder_u32 Hkv;
	cinder_u32 k_row_bytes;
	cinder_u32 v_row_bytes;
	cinder_u32 ring_blocks;
	cinder_u32 ring_base;
	cinder_u32 t0;         /* first chunk token written */
	cinder_u32 n_write;    /* chunk tokens written: n - t0 */
};

/* ink2_router: sigmoid routing with selection bias and folded per-expert output scale. */
struct Ink2RouterParams {
	cinder_u32 n;
	cinder_u32 n_experts;
	cinder_u32 top_k;
	cinder_u32 norm_weights;
	float      weights_scale;
	float      norm_eps;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct Ink2SoftcapParams {
	cinder_u32 count;
	float      cap;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

/* ink2_copy_bank: coalesced copy of n_blocks strided [count] slices in one dispatch. */
struct Ink2CopyBankParams {
	cinder_u64 src_stride; /* elements between consecutive source blocks */
	cinder_u64 dst_stride; /* elements between consecutive destination blocks */
	cinder_u32 count;      /* elements copied per block */
	cinder_u32 n_blocks;   /* number of blocks copied */
	cinder_u32 pad0;
	cinder_u32 pad1;
};

/* ink2_qkrv_kv_commit: single-token decode fused Q/K/R/V prep + paged KV commit. */
struct Ink2PrepCommitParams {
	cinder_u32 pos;
	cinder_u32 H;
	cinder_u32 Hkv;
	cinder_u32 hd;
	cinder_u32 R;
	cinder_u32 log_floor;
	cinder_u32 use_tau;    /* 1 on full-attention layers */
	float      alpha;
	float      qk_clip;
	float      rel_clip;
	float      rms_eps;
	cinder_u32 kv_type_k;
	cinder_u32 kv_type_v;
	cinder_u32 k_row_bytes;
	cinder_u32 v_row_bytes;
	cinder_u32 ring_blocks;
	cinder_u32 ring_base;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* moe_gate_up_situ_<type>: fused gate/up experts with the per-expert scale and the SiTU activation. */
struct MoeGateUpSituParams {
	cinder_u64 exp_stride;     /* bytes between experts of the fused [2 * d_ff_exp, d_model] tensor */
	cinder_u64 up_base_offset; /* byte offset of the up rows inside an expert */
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_model;
	cinder_u32 d_ff_exp;
	cinder_u32 row_bytes;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 pad0;
	float      beta;                 /* gate softcap */
	float      linear_beta;          /* up softcap */
	cinder_u32 has_w_scale;
	cinder_u32 w_scale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
};


/* -------------------------------------------------------------------------- */
/* Native FP4 E2M1 (NVFP4 block-16 F8E4M3 + F32 weight_scale_2 / OCP MXFP4    */
/* block-32 U8 E8M0): quant_fp4.metal / metal4_quant_fp4.metal.               */
/* -------------------------------------------------------------------------- */

struct MetalFp4EmbedParams {
	cinder_u32 d_model;
	cinder_u32 n_tokens;
	cinder_u32 vocab_size;
	cinder_u32 is_mxfp4;
	cinder_u32 has_global_scale;
	cinder_u32 w_row_bytes;
	cinder_u32 s_row_bytes;
	cinder_u32 pad0;
};

struct MetalFp4MatmulParams {
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 n_tokens;
	cinder_u32 has_bias;
	cinder_u32 is_mxfp4;         /* 0 = NVFP4 (group 16, F8E4M3), 1 = MXFP4 (group 32, U8 E8M0) */
	cinder_u32 has_global_scale; /* 1 = multiply by g_scale[0] (NVFP4 weight_scale_2) */
	cinder_u32 w_row_bytes;      /* K / 2 */
	cinder_u32 s_row_bytes;      /* K / group_size */
};

/*
 * Per-token FP4 MoE decode kernels. For moe_gate_up_swiglu_fp4: K = d_model,
 * R = d_ff_exp; for moe_down_weighted_reduce_fp4: K = d_ff_exp, R = d_model
 * and the down weight rides in the g_* fields.
 */
struct MetalFp4MoeParams {
	cinder_u64 g_w_stride;
	cinder_u64 g_s_stride;
	cinder_u64 u_w_stride;
	cinder_u64 u_s_stride;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 fused_gate_up;
	cinder_u32 g_is_mxfp4;
	cinder_u32 g_has_global_scale;
	cinder_u32 g_gscale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 g_w_row_bytes;
	cinder_u32 g_s_row_bytes;
	cinder_u32 u_is_mxfp4;
	cinder_u32 u_has_global_scale;
	cinder_u32 u_gscale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 u_w_row_bytes;
	cinder_u32 u_s_row_bytes;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* Token-grouped FP4 MoE prefill GEMMs (the down weight rides in the g_* fields). */
struct MetalMoeGroupedFp4Params {
	cinder_u64 g_w_stride;
	cinder_u64 g_s_stride;
	cinder_u64 u_w_stride;
	cinder_u64 u_s_stride;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 fused_gate_up;
	cinder_u32 g_is_mxfp4;
	cinder_u32 g_has_global_scale;
	cinder_u32 g_gscale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 g_w_row_bytes;
	cinder_u32 g_s_row_bytes;
	cinder_u32 u_is_mxfp4;
	cinder_u32 u_has_global_scale;
	cinder_u32 u_gscale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
	cinder_u32 u_w_row_bytes;
	cinder_u32 u_s_row_bytes;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* moe_grouped_gate_up_situ_<type>_{mma,mpp}: grouped fused gate/up experts with SiTU activation. */
struct MetalMoeGroupedGgmlSituParams {
	cinder_u64 exp_stride;     /* bytes between experts of fused [2 * d_ff_exp, d_model] */
	cinder_u64 up_base_offset; /* byte offset of up rows inside an expert */
	cinder_u32 K;              /* d_model */
	cinder_u32 R;              /* d_ff_exp */
	cinder_u32 row_bytes;
	cinder_u32 exp_start;      /* global expert id of local_exp == 0 (indexes gu_scale) */
	float      beta;                 /* gate softcap */
	float      linear_beta;          /* up softcap */
	cinder_u32 has_w_scale;
	cinder_u32 w_scale_stride_elems; /* 0 = shared scalar, 1 = per-expert float */
};

/* -------------------------------------------------------------------------- */
/* DeepSeek-family Multi-head Latent Attention (ArchKind::DeepSeekMla):         */
/* engine/kernels/mla_ops.metal.                                               */
/*                                                                            */
/* Every struct below is a multiple of 16 bytes so host (Objective-C++) and     */
/* MSL layouts agree without implicit padding. One compressed "latent row" is  */
/* [c_kv | k_pe] = kv_lora + rope_dim elements; the paged cache holds one such  */
/* row per token (is_paged == 1: head-major KV pool with a single KV head and   */
/* row_bytes per row, kv_type = KV_TYPE_*), the MTP block a contiguous FP16     */
/* cache [pos][row_elems] (is_paged == 0).                                     */
/* -------------------------------------------------------------------------- */

/* mla_rope_interleaved: rotates [col_off, col_off + rope_dim) of every row in place. */
struct MlaRopeParams {
	cinder_u32 n_tokens;
	cinder_u32 n_rows;      /* rows per token: n_heads for q, 1 for the kv_a output */
	cinder_u32 row_stride;  /* floats per row: qk_head_dim for q, kv_row_elems for kv_a */
	cinder_u32 col_off;     /* first rotated column of a row: qk_nope_head_dim / kv_lora_rank */
	cinder_u32 rope_dim;    /* rotated width (even) */
	cinder_u32 pos_base;    /* absolute position of token 0 when is_batched == 0 */
	cinder_u32 is_batched;  /* positions[t] holds the absolute position of token t */
	cinder_u32 neox;        /* 1: pairs (i, i + rope_dim / 2); 0: pairs (2i, 2i + 1) */
	float      mscale;      /* cos / sin magnitude (YaRN) */
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* mla_kv_commit: RMS-norms c_kv and writes [c_kv | k_pe] rows into the latent cache. */
struct MlaCommitParams {
	cinder_u32 n_tokens;
	cinder_u32 kv_lora;
	cinder_u32 rope_dim;
	cinder_u32 row_elems;   /* kv_lora + rope_dim: floats per kv_a row and per latent row */
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type;
	cinder_u32 row_bytes;
	cinder_u32 is_batched;
	cinder_u32 is_paged;
	float      eps;
};

/* mla_absorb_q_proj / mla_absorb_o_proj over the FP16 kv_b cache [n_heads * (qk_nope + v_head)][kv_lora]. */
struct MlaAbsorbParams {
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 kv_lora;
	cinder_u32 qk_nope;
	cinder_u32 v_head;
	cinder_u32 q_stride;    /* floats per (item, head) row of q: qk_head_dim */
	cinder_u32 pad0;
	cinder_u32 pad1;
};

/* mla_decode_splitk_p1: absorbed attention over [c_kv | k_pe] for one key split. */
struct MlaDecodeParams {
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 kv_lora;
	cinder_u32 rope_dim;
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type;
	cinder_u32 row_bytes;
	cinder_u32 is_batched;
	cinder_u32 is_paged;
	cinder_u32 n_splits;
	cinder_u32 q_stride;    /* floats per (item, head) row of q: qk_head_dim */
	cinder_u32 q_pe_off;    /* offset of q_pe inside a q row: qk_nope_head_dim */
	float      scale;
	cinder_u32 pad0;
};

/* mla_decode_splitk_p2: log-sum-exp merge of the key splits into o_lat. */
struct MlaDecodeReduceParams {
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 kv_lora;
	cinder_u32 n_splits;
	cinder_u32 kv_type;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* mla_decompress_kv: kvb[s][n] = sum_j c_kv[s][j] * W_kvb[n][j] for s < total (FP16 output). */
struct MlaDecompressParams {
	cinder_u32 total;       /* latent rows decompressed: [0, total) */
	cinder_u32 kv_lora;
	cinder_u32 out_cols;    /* n_heads * (qk_nope + v_head) */
	cinder_u32 slot_id;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type;
	cinder_u32 row_bytes;
	cinder_u32 is_paged;
};

/* mla_prefill_flash: causal FlashAttention over decompressed keys / values (qk_dim != v_dim). */
struct MlaFlashParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 qk_nope;
	cinder_u32 rope_dim;
	cinder_u32 v_head;
	cinder_u32 kv_lora;
	cinder_u32 pos_base;    /* absolute position of query token 0 */
	cinder_u32 slot_id;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type;
	cinder_u32 row_bytes;
	cinder_u32 is_paged;
	float      scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* moe_router_noaux_tc: sigmoid + score-correction bias (or softmax) group-limited top-k routing. */
struct MlaRouterParams {
	cinder_u32 n_tokens;
	cinder_u32 n_experts;
	cinder_u32 top_k;
	cinder_u32 n_group;
	cinder_u32 topk_group;
	cinder_u32 norm_topk;
	cinder_u32 sigmoid;     /* 1: noaux_tc sigmoid scores, 0: softmax group-limited greedy */
	cinder_u32 has_bias;
	float      routed_scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* swiglu_limit: out = silu(min(gate, limit)) * clamp(up, -limit, limit). */
struct SwigluLimitParams {
	cinder_u32 count;
	float      limit;
	cinder_u32 d_ff;
	cinder_u32 fused;
};

/* mla_moe_gate_up_limit: routed-expert gate / up (FP16 [n_local][d_ff_exp][d_model]) with the limited SwiGLU. */
struct MlaMoeLimitParams {
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 d_model;
	cinder_u32 d_ff_exp;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	float      limit;
	cinder_u32 pad0;
};

/* -------------------------------------------------------------------------- */
/* GLM-5.3 (ArchKind::Glm5Next): generalized mHC, Kimi Delta Attention, DSA   */
/* (engine/kernels/glm5_ops.metal). Every struct is a multiple of 16 bytes.   */
/* -------------------------------------------------------------------------- */

/* glm5_mhc_pre: flat-stream RMS projection (fn / base / scale), gates, Sinkhorn mix, stream collapse + RMSNorm. */
struct Glm5MhcPreParams {
	cinder_u32 n_tokens;
	cinder_u32 hc;
	cinder_u32 dim;            /* d_model: width of one stream */
	cinder_u32 sinkhorn_iters;
	float      eps;            /* pre-gate / Sinkhorn epsilon */
	float      rms_eps;        /* epsilon of the flat-stream RMS and of the collapsed RMSNorm */
	float      scale_pre;
	float      scale_post;
	float      scale_comb;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* glm5_mhc_post: x_new[s] = post[s] * branch + sum_j comb[j][s] * x_old[j], in place. */
struct Glm5MhcPostParams {
	cinder_u32 n_tokens;
	cinder_u32 hc;
	cinder_u32 dim;
	cinder_u32 pad0;
};

/* kda_gate_prep: g_log = lower_bound * sigmoid(exp(a_log) * (f_raw + dt_bias)); beta = sigmoid(b_raw); both in place. */
struct Glm5KdaGateParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float      lower_bound;
};

/* kda_conv_silu / kda_conv_silu_batched: causal depthwise convolution + SiLU of the q | k | v streams, in place. */
struct Glm5KdaConvParams {
	cinder_u32 n_tokens;         /* single slot: tokens of the call; batched: one token per item */
	cinder_u32 width;            /* channels of one stream (num_heads * head_dim) */
	cinder_u32 conv_k;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

/* kda_l2norm_qk: per (token, head) L2 normalization of q (times q_scale) and k, in place. */
struct Glm5KdaNormParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float      q_scale;
	float      eps;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* kda_decode_step: the delta-rule recurrence, one simdgroup per (head, value row). */
struct Glm5KdaStepParams {
	cinder_u32 n_tokens;         /* tokens stepped per sequence (batched: 1) */
	cinder_u32 n_items;          /* sequences: batched items, 1 for a single slot */
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 is_batched;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
	cinder_u32 state_is_bf16;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* kda_chunk_wy_prep / kda_chunk_wy_state_out: exact chunked (C = 32) WY form of the recurrence. */
struct Glm5KdaChunkParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 n_chunks;
	cinder_u32 state_is_bf16;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* kda_output_gate: out = rmsnorm(y; o_norm) * sigmoid(g_raw) per head, in place over y. */
struct Glm5KdaOutGateParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float      eps;
};

/* dsa_idx_prep: LayerNorm(k), RoPE, and the per-token [key | pool gate] row of the indexer cache. */
struct Glm5DsaIdxParams {
	cinder_u32 n_tokens;
	cinder_u32 head_dim;         /* indexer head dim */
	cinder_u32 rope_dim;         /* leading elements rotated (0: NoPE) */
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 is_batched;
	cinder_u32 rope_neox;        /* 1: pairs (i, i + rope_dim / 2); 0: pairs (2i, 2i + 1) */
	cinder_u32 has_bias;
	cinder_u32 slot_stride;      /* floats between slots of the idx cache */
	float      eps;
	cinder_u32 has_gate;         /* 0: no pool gate (a one-key block is its own pooled key): the gate half of the row is zero */
	cinder_u32 pad1;
};

/* dsa_pool_blocks: per completed block of kpool index keys, softmax(gate + ape)-weighted pooling (kpool == 1: the key itself). */
struct Glm5DsaPoolParams {
	cinder_u32 n_items;
	cinder_u32 n_per_item;       /* index rows written per item: tokens of a single-slot call, 1 when batched */
	cinder_u32 max_blocks;       /* x extent of the grid: blocks of the widest item */
	cinder_u32 kpool;
	cinder_u32 head_dim;
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 is_batched;
	cinder_u32 idx_slot_stride;  /* floats between slots of the idx cache */
	cinder_u32 pool_slot_stride; /* floats between slots of the pooled-key cache */
	cinder_u32 pad0;
	cinder_u32 pad1;
};

/* dsa_select_blocks: block scores sum_h w[h] relu(q[h] . pool[b]) and the top keep_blocks blocks per item. */
struct Glm5DsaSelectParams {
	cinder_u32 n_items;
	cinder_u32 kpool;
	cinder_u32 keep_blocks;      /* index_topk / kpool */
	cinder_u32 n_heads;          /* indexer heads */
	cinder_u32 head_dim;
	cinder_u32 max_blocks;       /* floats per item row of the score scratch */
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 is_batched;
	cinder_u32 pool_slot_stride; /* floats between slots of the pooled-key cache */
	float      w_scale;          /* 1 / sqrt(n_heads * head_dim) */
	cinder_u32 pad0;
};

/* mla_decode_sparse_splitk_p1: absorbed attention over the keys dsa_select_blocks picked (plus the tail), one key split. */
struct Glm5DsaSparseDecodeParams {
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 kv_lora;
	cinder_u32 rope_dim;
	cinder_u32 slot_id;
	cinder_u32 pos_base;
	cinder_u32 max_blocks_per_slot;
	cinder_u32 kv_type;
	cinder_u32 row_bytes;
	cinder_u32 is_batched;
	cinder_u32 is_paged;
	cinder_u32 n_splits;
	cinder_u32 q_stride;         /* floats per (item, head) row of q: qk_head_dim */
	cinder_u32 q_pe_off;         /* offset of q_pe inside a q row: qk_nope_head_dim */
	cinder_u32 kpool;
	cinder_u32 keep_blocks;      /* blocks per item row of sel_blocks */
	float      scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* dsa_select_blocks writes this instead of a block count when a query attends every key. */
#define GLM5_DSA_DENSE_SENTINEL 0xFFFFFFFFu

/* -------------------------------------------------------------------------- */
/* Cinder Scope residual-stream activation steering                           */
/* -------------------------------------------------------------------------- */

struct ScopeSteerParams {
	cinder_u32 d_model;
	cinder_u32 hc_mult;
	cinder_u32 n_remove;
	cinder_u32 has_add;
	cinder_u32 row_offset;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* -------------------------------------------------------------------------- */
/* FITQ v1.0 native 2-4 plane quantization (WeightFormat::Fitq)               */
/* -------------------------------------------------------------------------- */

struct MetalFitqRotateInParams {
	cinder_u32 n_tokens;
	cinder_u32 K;
	cinder_u32 rot_in;
	cinder_u32 has_sign_in;
};

struct MetalFitqRotateOutParams {
	cinder_u32 n_tokens;
	cinder_u32 R;
	cinder_u32 rot_out;
	cinder_u32 has_bias;
	cinder_u32 out_signs_phase;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct MetalFitqEmbedParams {
	cinder_u32 n_tokens;
	cinder_u32 d_model;
	cinder_u32 vocab_size;
	cinder_u32 w_row_bytes;
	cinder_u32 code;
	cinder_u32 row_words;
	float      unit_f32;
	cinder_u32 w_words;
};

struct MetalFitqMatmulParams {
	cinder_u32 n_tokens;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 w_row_bytes;
	cinder_u32 kind;
	cinder_u32 code;
	cinder_u32 rot_out;
	cinder_u32 w_words;
	float      unit_f32;
	cinder_u32 has_bias;
	cinder_u32 out_signs_phase;
	cinder_u32 x_aligned16;
};

struct MetalFitqMoeRotateParams {
	cinder_u64 w_exp_stride;
	cinder_u64 si_exp_stride;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 K;
	cinder_u32 tok_offset;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 base_flags;
	cinder_u32 is_mixed;
	cinder_u32 input_is_per_slot;
	cinder_u32 out_elem_offset;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct MetalFitqMoeParams {
	cinder_u64 g_w_stride;
	cinder_u64 g_s_stride;
	cinder_u64 g_so_stride;
	cinder_u64 u_w_stride;
	cinder_u64 u_s_stride;
	cinder_u64 u_so_stride;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 tok_offset;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 fused_gate_up;
	cinder_u32 g_flags;
	cinder_u32 g_w_row_bytes;
	cinder_u32 g_w_words;
	float      g_unit_f32;
	cinder_u32 u_flags;
	cinder_u32 u_w_row_bytes;
	cinder_u32 u_w_words;
	float      u_unit_f32;
	cinder_u32 up_x_elem_offset;
	cinder_u32 x_is_per_token;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* Bidirectional encoder kernels (engine/kernels/encoder_ops.metal) */
struct MetalLayerNormParams {
	cinder_u32 n_rows;
	cinder_u32 dim;
	float eps;
	cinder_u32 has_bias; /* 1: out = (x - mean) * rstd * w + b; 0: no bias term */
};

struct MetalLayerNormHeads2DParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float eps;
};

struct MetalGeluParams {
	cinder_u32 count;
	cinder_u32 mode; /* 0: exact erf GELU, 1: tanh approximation, 2: SiLU */
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct MetalGeGluParams {
	cinder_u32 n_rows;
	cinder_u32 d_ff;
	cinder_u32 mode; /* 0: exact erf GELU, 1: tanh approximation, 2: SiLU */
	cinder_u32
		fused; /* 1: gate | up concatenated per row in the first buffer [n_rows, 2 * d_ff] */
};

struct MetalPosTypeEmbedParams {
	cinder_u32 n_tokens;
	cinder_u32 d_model;
	float embed_scale;
	cinder_u32 pos_offset; /* first position-table row used by token 0 */
	cinder_u32 has_pos;
	cinder_u32 has_type;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct MetalBidirAttnParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 n_kv_heads;
	cinder_u32 head_dim;
	cinder_u32 swa_radius; /* 0: full bidirectional; r > 0: keys q - r .. q + r */
	float scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

/* -------------------------------------------------------------------------- */
/* Multimodal text-decoder hooks (3D MRoPE, visual-row injection, DeepStack)   */
/* -------------------------------------------------------------------------- */

struct RopeMropeParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 rotary_dim;
	float      mscale; /* cos / sin attention-magnitude scale (YaRN); 1.0 otherwise */
	cinder_u32 rope_neox;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct InjectRowsParams {
	cinder_u32 n_rows;   /* rows in the (row_indices, emb) staging arrays */
	cinder_u32 hc_mult;  /* residual streams per token (1 for non-mHC models) */
	cinder_u32 d_model;
	cinder_u32 n_tokens; /* rows of the hidden buffer in this chunk (bounds guard) */
};

/* -------------------------------------------------------------------------- */
/* Vision encoder (ViT) kernels: engine/kernels/vision_ops.metal               */
/* -------------------------------------------------------------------------- */

struct VisionGemmParams {
	cinder_u32 M;
	cinder_u32 N;
	cinder_u32 K;
	cinder_u32 has_bias;
	cinder_u32 dst_stride;  /* 0 = N */
	cinder_u32 dst_col_off; /* column offset inside dst row */
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct VisionNormParams {
	cinder_u32 rows;
	cinder_u32 dim;
	float      eps;
	cinder_u32 has_weight;
	cinder_u32 has_bias;
	cinder_u32 add_one; /* rmsnorm: use 1 + weight (Gemma) */
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct VisionQkvRmsNormParams {
	cinder_u32 n_tokens;
	cinder_u32 hidden; /* D = n_heads * head_dim */
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float eps;
	cinder_u32 has_q_norm;
	cinder_u32 has_k_norm;
	cinder_u32 v_weightless;
};

struct VisionRopeParams {
	cinder_u32 n_tokens;
	cinder_u32 hidden; /* D = n_heads * head_dim; qkv row stride is 3 * D */
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32
		rope_mode; /* 0 = Qwen/Pixtral half-split, 1 = Gemma 4 axial NeoX, 2 = Llama 4 interleaved */
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct VisionAttnParams {
	cinder_u32 n_tokens;
	cinder_u32 seg_len; /* bidirectional attention inside contiguous segments of seg_len tokens */
	cinder_u32 hidden;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float      scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct VisionEltParams {
	cinder_u32 n;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct VisionClampParams {
	cinder_u32 rows;
	cinder_u32 cols;
	cinder_u32 src_stride; /* 0 = cols */
	cinder_u32 src_col_off;
	cinder_u32 dst_stride; /* 0 = cols */
	cinder_u32 dst_col_off;
	float lo;
	float hi;
	cinder_u32 flags; /* bit 0: apply lo, bit 1: apply hi */
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct VisionStdParams {
	cinder_u32 rows;
	cinder_u32 dim;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct VisionClsParams {
	cinder_u32 grid_t;
	cinder_u32 patch_seg; /* grid_h * grid_w */
	cinder_u32 dim;
	cinder_u32 pad0;
};

struct VisionPoolParams {
	cinder_u32 grid_t;
	cinder_u32 grid_h;
	cinder_u32 grid_w;
	cinder_u32 k;
	cinder_u32 dim;
	float scale; /* 1.0f for SigLIP, sqrtf((float)dim) for Gemma 4 */
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct VisionUnfoldParams {
	cinder_u32 grid_t;
	cinder_u32 grid_h;
	cinder_u32 grid_w;
	cinder_u32 m;
	cinder_u32 dim;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* -------------------------------------------------------------------------- */
/* Native AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel (4/8-bit):           */
/* quant_awq_gptq.metal / metal4_quant_awq_gptq.metal.                        */
/* -------------------------------------------------------------------------- */

struct MetalAwqGptqMatmulParams {
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 n_tokens;
	cinder_u32 has_bias;
	cinder_u32 kind; /* 0 = AwqGemm, 1 = AwqGemv, 2 = Gptq */
	cinder_u32 bits; /* 4 or 8 */
	cinder_u32 group_size;
	cinder_u32 n_groups;      /* K / group_size */
	cinder_u32 scale_dtype;   /* PLANE_F32 = 1, PLANE_F16 = 2, PLANE_BF16 = 3 */
	cinder_u32 has_qzeros;    /* 1 when plane 2 holds qzeros */
	cinder_u32 zero_plus_one; /* 1 for GPTQ v1 (qzeros stored as z - 1) */
	cinder_u32 has_g_idx;     /* 1 when g_idx plane is active (Gptq desc_act) */
};

/*
 * Per-token AwqGptq MoE decode kernels. For moe_gate_up_swiglu_awq_gptq:
 * K = d_model, R = d_ff_exp; for moe_down_weighted_reduce_awq_gptq:
 * K = d_ff_exp, R = d_model and the down weight rides in the g_* fields.
 */
struct MetalAwqGptqMoeParams {
	cinder_u64 g_w_stride;
	cinder_u64 g_s_stride;
	cinder_u64 g_qz_stride;
	cinder_u64 g_gi_stride;
	cinder_u64 u_w_stride;
	cinder_u64 u_s_stride;
	cinder_u64 u_qz_stride;
	cinder_u64 u_gi_stride;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 n_tokens;
	cinder_u32 top_k;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 fused_gate_up;
	cinder_u32 g_R;
	cinder_u32 g_kind;
	cinder_u32 g_bits;
	cinder_u32 g_group_size;
	cinder_u32 g_n_groups;
	cinder_u32 g_scale_dtype;
	cinder_u32 g_has_qzeros;
	cinder_u32 g_zero_plus_one;
	cinder_u32 g_has_g_idx;
	cinder_u32 u_R;
	cinder_u32 u_kind;
	cinder_u32 u_bits;
	cinder_u32 u_group_size;
	cinder_u32 u_n_groups;
	cinder_u32 u_scale_dtype;
	cinder_u32 u_has_qzeros;
	cinder_u32 u_zero_plus_one;
	cinder_u32 u_has_g_idx;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* Token-grouped AwqGptq MoE prefill GEMMs (down weight rides in g_* fields). */
struct MetalMoeGroupedAwqGptqParams {
	cinder_u64 g_w_stride;
	cinder_u64 g_s_stride;
	cinder_u64 g_qz_stride;
	cinder_u64 g_gi_stride;
	cinder_u64 u_w_stride;
	cinder_u64 u_s_stride;
	cinder_u64 u_qz_stride;
	cinder_u64 u_gi_stride;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 fused_gate_up;
	cinder_u32 pad0;
	cinder_u32 g_R;
	cinder_u32 g_kind;
	cinder_u32 g_bits;
	cinder_u32 g_group_size;
	cinder_u32 g_n_groups;
	cinder_u32 g_scale_dtype;
	cinder_u32 g_has_qzeros;
	cinder_u32 g_zero_plus_one;
	cinder_u32 g_has_g_idx;
	cinder_u32 u_R;
	cinder_u32 u_kind;
	cinder_u32 u_bits;
	cinder_u32 u_group_size;
	cinder_u32 u_n_groups;
	cinder_u32 u_scale_dtype;
	cinder_u32 u_has_qzeros;
	cinder_u32 u_zero_plus_one;
	cinder_u32 u_has_g_idx;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct HeadScreen4bParams {
	cinder_u32 V;
	cinder_u32 K;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct HeadScreenMarkParams {
	cinder_u32 B;
	cinder_u32 H;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct HeadScreenRefineParams {
	cinder_u32 V;
	cinder_u32 K;
	cinder_u32 B;
	cinder_u32 H;
	cinder_u32 top_k;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct HeadScreenGatherParams {
	cinder_u32 V;
	cinder_u32 B;
	cinder_u32 H;
	cinder_u32 top_k;
};

struct HeadScreenDraft2bParams {
	cinder_u32 V;
	cinder_u32 K;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct MatmulBlocksParams {
	cinder_u32 n_tokens;
	cinder_u32 K;
	cinder_u32 R;
	cinder_u32 y_stride_floats;
	cinder_u32 n_blocks;
	cinder_u32 max_hot_blocks;
	cinder_u32 use_ids;
	cinder_u32 w_row_bytes;
	cinder_u32 s_row_bytes;
	cinder_u32 b_row_bytes;
	cinder_u32 qtype;
	cinder_u32 bits;
	cinder_u32 group_size;
	cinder_u32 scale_dtype;
	cinder_u32 bias_dtype;
	cinder_u32 scale_layout;
	cinder_u32 tile_r;
	cinder_u32 tile_k;
	cinder_u32 scale_row_elems;
	cinder_u32 tile_row_phase;
	cinder_u32 flags;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct Dflash2CaptureTapParams {
	cinder_u32 n_tokens;
	cinder_u32 d_model;
	cinder_u32 row_stride;
	cinder_u32 col_offset;
};

struct Dflash2HeadNormRopeParams {
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float eps;
	cinder_u32 pos0;
	float rope_theta;
	cinder_u32 has_norm;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct Dflash2RingStoreParams {
	cinder_u32 n_rows;
	cinder_u32 kv_dim;
	cinder_u32 first_pos;
	cinder_u32 kv_cap;
};

struct Dflash2CausalConvParams {
	cinder_u32 hidden;
	cinder_u32 group_size;
	cinder_u32 taps;
	cinder_u32 side;
};

struct Dflash2SwGqaAttnParams {
	cinder_u32 block_rows;
	cinder_u32 n_head;
	cinder_u32 n_kv;
	cinder_u32 head_dim;
	cinder_u32 win_start;
	cinder_u32 win_len;
	cinder_u32 kv_cap;
	cinder_u32 sliding_window;
	cinder_u32 is_causal;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct Dflash2SelectorTopkParams {
	cinder_u32 V;
	cinder_u32 K;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct Dflash2SelectorGreedyParams {
	cinder_u32 anchor_token;
	cinder_u32 n_draft;
	cinder_u32 K;
	cinder_u32 R;
};

/* -------------------------------------------------------------------------- */
/* EAGLE-3 speculative drafter: engine/kernels/eagle3_ops.metal               */
/* Every struct below is a multiple of 16 bytes so host and MSL agree.        */
/* -------------------------------------------------------------------------- */

struct Eagle3CaptureTapParams {
	cinder_u32 n_tokens;
	cinder_u32 d_model;
	cinder_u32 row_stride;
	cinder_u32 col_offset;
};

struct Eagle3HeadNormRopeParams {
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	float eps;
	cinder_u32 pos0;
	float rope_theta;
	cinder_u32 has_norm;
	cinder_u32 rope_neox;
	cinder_u32 pad0;
};

struct Eagle3ConcatNormParams {
	cinder_u32 n_rows;
	cinder_u32 H;
	float eps;
	cinder_u32 has_input_ln_w;
	cinder_u32 has_hidden_norm_w;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct Eagle3KvAppendParams {
	cinder_u32 n_rows;
	cinder_u32 kv_dim;
	cinder_u32 kv_start;
	cinder_u32 pad0;
};

struct Eagle3CausalGqaParams {
	cinder_u32 n_rows;
	cinder_u32 n_head;
	cinder_u32 n_kv;
	cinder_u32 head_dim;
	cinder_u32 kv_start;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct Eagle3ArgmaxD2tParams {
	cinder_u32 draft_vocab_size;
	cinder_u32 vocab_size;
	cinder_u32 has_d2t;
	cinder_u32 step_idx;
	cinder_u32 copy_logits;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* Mamba-2 / ShortConv hybrid kernels (engine/kernels/mamba2_ops.metal) */
struct Mamba2ConvParams {
	cinder_u32 n_tokens; /* rows convolved per item (batched decode: 1) */
	cinder_u32 n_items;  /* batched decode: item count; otherwise 1 */
	cinder_u32 conv_dim;
	cinder_u32 conv_k;
	cinder_u32 in_stride;  /* floats between consecutive input rows */
	cinder_u32 out_stride; /* floats between consecutive output rows */
	cinder_u32 has_bias;
	cinder_u32 batched;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
	cinder_u32 pad0;
};

struct Mamba2SsmParams {
	cinder_u32 n_tokens; /* tokens per item (batched decode: 1) */
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 d_state;
	cinder_u32 n_groups;
	cinder_u32 d_inner;
	cinder_u32 conv_dim;  /* row stride of the convolved [x | B | C] input */
	cinder_u32 dt_stride; /* row stride of the raw dt source */
	cinder_u32 batched;
	cinder_u32 state_is_bf16;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
	cinder_u32 pad0;
	cinder_u32 pad1;
	float dt_min;
	float dt_max; /* <= 0: unbounded */
	float pad2;
	float pad3;
};

struct Mamba2NormParams {
	cinder_u32 n_rows;
	cinder_u32 d_inner;
	cinder_u32 norm_groups;
	cinder_u32 z_stride;
	float eps;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct ShortConvParams {
	cinder_u32 n_tokens;
	cinder_u32 n_items;
	cinder_u32 d_model;
	cinder_u32 conv_k;
	cinder_u32 has_bias;
	cinder_u32 batched;
	cinder_u32 record_history;
	cinder_u32 max_hist_slots;
	cinder_u32 hist_slot_offset;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct ScaleAddParams {
	cinder_u32 count;
	float scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct MoeExpertRelu2Params {
	cinder_u32 n_rows;
	cinder_u32 d_ff;
	cinder_u32 exp_start;
	cinder_u32 exp_end;
	cinder_u32 has_bias;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

/* Gemma 3n AltUp / Laurel / Gaussian Top-K kernels (engine/kernels/gemma3n_ops.metal). */

/* Strided row copy: dst[row(t) * dst_stride + dst_off + i] = src[t * src_stride + src_off + i]; row(t) = rows[t] when has_rows. */
struct AltUpCopyParams {
	cinder_u32 n_tokens;
	cinder_u32 d;
	cinder_u32 src_stride;
	cinder_u32 src_off;
	cinder_u32 dst_stride;
	cinder_u32 dst_off;
	cinder_u32 has_rows;
	cinder_u32 pad0;
};

/* dst = proj * (sqrt(mean(ref^2)) / sqrt(max(mean(proj^2), 1e-5))), stored (accumulate == 0) or added (accumulate == 1). */
struct AltUpMagNormParams {
	cinder_u32 n_tokens;
	cinder_u32 d;
	cinder_u32 ref_stride;
	cinder_u32 dst_stride;
	cinder_u32 dst_off;
	cinder_u32 accumulate;
	cinder_u32 has_rows;
	cinder_u32 pad0;
};

struct AltUpPredictParams {
	cinder_u32 n_tokens;
	cinder_u32 d;
	cinder_u32 p;
	cinder_u32 active_idx;
};

struct AltUpCorrectParams {
	cinder_u32 n_tokens;
	cinder_u32 d;
	cinder_u32 p;
	cinder_u32 active_idx;
	cinder_u32 has_scale;
	cinder_u32 pad0;
	cinder_u32 pad1;
	cinder_u32 pad2;
};

struct AltUpPleAddParams {
	cinder_u32 n_tokens;
	cinder_u32 d;
	cinder_u32 p;
	cinder_u32 has_mask;
};

struct LaurelCombineParams {
	cinder_u32 count;
	float inv_sqrt_2;
	cinder_u32 pad0;
	cinder_u32 pad1;
};

struct GaussianTopkGegluParams {
	cinder_u32 n_rows;
	cinder_u32 d_ff;
	float std_mul;
	cinder_u32 pad0;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(AltUpCopyParams) % 16u == 0u, "AltUpCopyParams must be 16-byte multiple");
static_assert(sizeof(AltUpMagNormParams) % 16u == 0u,
              "AltUpMagNormParams must be 16-byte multiple");
static_assert(sizeof(AltUpPredictParams) % 16u == 0u,
              "AltUpPredictParams must be 16-byte multiple");
static_assert(sizeof(AltUpCorrectParams) % 16u == 0u,
              "AltUpCorrectParams must be 16-byte multiple");
static_assert(sizeof(AltUpPleAddParams) % 16u == 0u, "AltUpPleAddParams must be 16-byte multiple");
static_assert(sizeof(LaurelCombineParams) % 16u == 0u,
              "LaurelCombineParams must be 16-byte multiple");
static_assert(sizeof(GaussianTopkGegluParams) % 16u == 0u,
              "GaussianTopkGegluParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeTileDesc) == 16u, "MetalMoeTileDesc must stay layout-identical to MoeGroupTileDesc");
static_assert(sizeof(MetalMoeIndirectArgs) == 32u, "MetalMoeIndirectArgs holds two 16-byte dispatch records");
static_assert(sizeof(EmbedParams) % 16u == 0u, "EmbedParams must be 16-byte multiple");
static_assert(sizeof(MatmulParams) % 16u == 0u, "MatmulParams must be 16-byte multiple");
static_assert(sizeof(MoeGateUpParams) % 16u == 0u, "MoeGateUpParams must be 16-byte multiple");
static_assert(sizeof(MoeDownParams) % 16u == 0u, "MoeDownParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGroupParams) % 16u == 0u, "MetalMoeGroupParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGatherParams) % 16u == 0u, "MetalMoeGatherParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGroupedGgmlParams) % 16u == 0u, "MetalMoeGroupedGgmlParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGroupedMlxParams) % 16u == 0u, "MetalMoeGroupedMlxParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGroupedFp8Params) % 16u == 0u, "MetalMoeGroupedFp8Params must be 16-byte multiple");
static_assert(sizeof(MetalMoeUngroupParams) % 16u == 0u, "MetalMoeUngroupParams must be 16-byte multiple");
static_assert(sizeof(MetalExl3MoeParams) % 16u == 0u, "MetalExl3MoeParams must be 16-byte multiple");
static_assert(sizeof(MetalExl3MoeGroupedParams) % 16u == 0u, "MetalExl3MoeGroupedParams must be 16-byte multiple");
static_assert(sizeof(MetalFp4EmbedParams) % 16u == 0u,
              "MetalFp4EmbedParams must be 16-byte multiple");
static_assert(sizeof(MetalFp4MatmulParams) % 16u == 0u, "MetalFp4MatmulParams must be 16-byte multiple");
static_assert(sizeof(MetalFp4MoeParams) % 16u == 0u, "MetalFp4MoeParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGroupedFp4Params) % 16u == 0u, "MetalMoeGroupedFp4Params must be 16-byte multiple");
static_assert(sizeof(Ink2MixParams) % 16u == 0u, "Ink2MixParams must be 16-byte multiple");
static_assert(sizeof(Ink2CtrlParams) % 16u == 0u, "Ink2CtrlParams must be 16-byte multiple");
static_assert(sizeof(Ink2ConvParams) % 16u == 0u, "Ink2ConvParams must be 16-byte multiple");
static_assert(sizeof(Ink2PrepParams) % 16u == 0u, "Ink2PrepParams must be 16-byte multiple");
static_assert(sizeof(Ink2PrepCommitParams) % 16u == 0u, "Ink2PrepCommitParams must be 16-byte multiple");
static_assert(sizeof(Ink2AttnParams) % 16u == 0u, "Ink2AttnParams must be 16-byte multiple");
static_assert(sizeof(Ink2CommitParams) % 16u == 0u, "Ink2CommitParams must be 16-byte multiple");
static_assert(sizeof(Ink2CopyBankParams) % 16u == 0u, "Ink2CopyBankParams must be 16-byte multiple");
static_assert(sizeof(Ink2RouterParams) % 16u == 0u, "Ink2RouterParams must be 16-byte multiple");
static_assert(sizeof(Ink2SoftcapParams) % 16u == 0u, "Ink2SoftcapParams must be 16-byte multiple");
static_assert(sizeof(MoeGateUpSituParams) % 16u == 0u, "MoeGateUpSituParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGroupedGgmlSituParams) % 16u == 0u, "MetalMoeGroupedGgmlSituParams must be 16-byte multiple");
static_assert(sizeof(RopeParams) % 16u == 0u, "RopeParams must be 16-byte multiple");
static_assert(sizeof(RopeMropeParams) % 16u == 0u, "RopeMropeParams must be 16-byte multiple");
static_assert(sizeof(InjectRowsParams) % 16u == 0u, "InjectRowsParams must be 16-byte multiple");
static_assert(sizeof(VisionGemmParams) % 16u == 0u, "VisionGemmParams must be 16-byte multiple");
static_assert(sizeof(VisionNormParams) % 16u == 0u, "VisionNormParams must be 16-byte multiple");
static_assert(sizeof(VisionQkvRmsNormParams) % 16u == 0u,
              "VisionQkvRmsNormParams must be 16-byte multiple");
static_assert(sizeof(VisionRopeParams) % 16u == 0u, "VisionRopeParams must be 16-byte multiple");
static_assert(sizeof(VisionAttnParams) % 16u == 0u, "VisionAttnParams must be 16-byte multiple");
static_assert(sizeof(VisionEltParams) % 16u == 0u, "VisionEltParams must be 16-byte multiple");
static_assert(sizeof(VisionClampParams) % 16u == 0u, "VisionClampParams must be 16-byte multiple");
static_assert(sizeof(VisionStdParams) % 16u == 0u, "VisionStdParams must be 16-byte multiple");
static_assert(sizeof(VisionClsParams) % 16u == 0u, "VisionClsParams must be 16-byte multiple");
static_assert(sizeof(VisionPoolParams) % 16u == 0u, "VisionPoolParams must be 16-byte multiple");
static_assert(sizeof(VisionUnfoldParams) % 16u == 0u, "VisionUnfoldParams must be 16-byte multiple");
static_assert(sizeof(KvWritePagedParams) % 16u == 0u,
              "KvWritePagedParams must be 16-byte multiple");
static_assert(sizeof(AttnPagedParams) % 16u == 0u, "AttnPagedParams must be 16-byte multiple");
static_assert(sizeof(QAttnTempParams) % 16u == 0u, "QAttnTempParams must be 16-byte multiple");
static_assert(sizeof(AttnSplitKReduceParams) % 16u == 0u,
              "AttnSplitKReduceParams must be 16-byte multiple");
static_assert(sizeof(MoeRouterParams) % 16u == 0u, "MoeRouterParams must be 16-byte multiple");
static_assert(sizeof(MoeRepeatXParams) % 16u == 0u, "MoeRepeatXParams must be 16-byte multiple");
static_assert(sizeof(MoeGptOssSwiGluParams) % 16u == 0u,
              "MoeGptOssSwiGluParams must be 16-byte multiple");
static_assert(sizeof(MoeDownBiasParams) % 16u == 0u, "MoeDownBiasParams must be 16-byte multiple");
static_assert(sizeof(MlaRopeParams) % 16u == 0u, "MlaRopeParams must be 16-byte multiple");
static_assert(sizeof(MlaCommitParams) % 16u == 0u, "MlaCommitParams must be 16-byte multiple");
static_assert(sizeof(MlaAbsorbParams) % 16u == 0u, "MlaAbsorbParams must be 16-byte multiple");
static_assert(sizeof(MlaDecodeParams) % 16u == 0u, "MlaDecodeParams must be 16-byte multiple");
static_assert(sizeof(MlaDecodeReduceParams) % 16u == 0u, "MlaDecodeReduceParams must be 16-byte multiple");
static_assert(sizeof(MlaDecompressParams) % 16u == 0u, "MlaDecompressParams must be 16-byte multiple");
static_assert(sizeof(MlaFlashParams) % 16u == 0u, "MlaFlashParams must be 16-byte multiple");
static_assert(sizeof(MlaRouterParams) % 16u == 0u, "MlaRouterParams must be 16-byte multiple");
static_assert(sizeof(SwigluLimitParams) % 16u == 0u, "SwigluLimitParams must be 16-byte multiple");
static_assert(sizeof(MlaMoeLimitParams) % 16u == 0u, "MlaMoeLimitParams must be 16-byte multiple");
static_assert(sizeof(Glm5MhcPreParams) % 16u == 0u, "Glm5MhcPreParams must be 16-byte multiple");
static_assert(sizeof(Glm5MhcPostParams) % 16u == 0u, "Glm5MhcPostParams must be 16-byte multiple");
static_assert(sizeof(Glm5KdaGateParams) % 16u == 0u, "Glm5KdaGateParams must be 16-byte multiple");
static_assert(sizeof(Glm5KdaConvParams) % 16u == 0u, "Glm5KdaConvParams must be 16-byte multiple");
static_assert(sizeof(Glm5KdaNormParams) % 16u == 0u, "Glm5KdaNormParams must be 16-byte multiple");
static_assert(sizeof(Glm5KdaStepParams) % 16u == 0u, "Glm5KdaStepParams must be 16-byte multiple");
static_assert(sizeof(Glm5KdaChunkParams) % 16u == 0u, "Glm5KdaChunkParams must be 16-byte multiple");
static_assert(sizeof(Glm5KdaOutGateParams) % 16u == 0u, "Glm5KdaOutGateParams must be 16-byte multiple");
static_assert(sizeof(Glm5DsaIdxParams) % 16u == 0u, "Glm5DsaIdxParams must be 16-byte multiple");
static_assert(sizeof(Glm5DsaPoolParams) % 16u == 0u, "Glm5DsaPoolParams must be 16-byte multiple");
static_assert(sizeof(Glm5DsaSelectParams) % 16u == 0u, "Glm5DsaSelectParams must be 16-byte multiple");
static_assert(sizeof(Glm5DsaSparseDecodeParams) % 16u == 0u, "Glm5DsaSparseDecodeParams must be 16-byte multiple");
static_assert(sizeof(ScopeSteerParams) % 16u == 0u, "ScopeSteerParams must be 16-byte multiple");
static_assert(sizeof(MetalFitqRotateInParams) % 16u == 0u, "MetalFitqRotateInParams must be 16-byte multiple");
static_assert(sizeof(MetalFitqRotateOutParams) % 16u == 0u, "MetalFitqRotateOutParams must be 16-byte multiple");
static_assert(sizeof(MetalFitqEmbedParams) % 16u == 0u, "MetalFitqEmbedParams must be 16-byte multiple");
static_assert(sizeof(MetalFitqMatmulParams) % 16u == 0u, "MetalFitqMatmulParams must be 16-byte multiple");
static_assert(sizeof(MetalFitqMoeRotateParams) % 16u == 0u, "MetalFitqMoeRotateParams must be 16-byte multiple");
static_assert(sizeof(MetalFitqMoeParams) % 16u == 0u, "MetalFitqMoeParams must be 16-byte multiple");
static_assert(sizeof(MetalLayerNormParams) % 16u == 0u,
              "MetalLayerNormParams must be 16-byte multiple");
static_assert(sizeof(MetalLayerNormHeads2DParams) % 16u == 0u,
              "MetalLayerNormHeads2DParams must be 16-byte multiple");
static_assert(sizeof(MetalGeluParams) % 16u == 0u, "MetalGeluParams must be 16-byte multiple");
static_assert(sizeof(MetalGeGluParams) % 16u == 0u, "MetalGeGluParams must be 16-byte multiple");
static_assert(sizeof(MetalPosTypeEmbedParams) % 16u == 0u,
              "MetalPosTypeEmbedParams must be 16-byte multiple");
static_assert(sizeof(MetalBidirAttnParams) % 16u == 0u,
              "MetalBidirAttnParams must be 16-byte multiple");
static_assert(sizeof(SplitQkvParams) % 16u == 0u, "SplitQkvParams must be 16-byte multiple");
static_assert(sizeof(SplitPairParams) % 16u == 0u, "SplitPairParams must be 16-byte multiple");
static_assert(sizeof(MetalAwqGptqMatmulParams) % 16u == 0u,
              "MetalAwqGptqMatmulParams must be 16-byte multiple");
static_assert(sizeof(MetalAwqGptqMoeParams) % 16u == 0u,
              "MetalAwqGptqMoeParams must be 16-byte multiple");
static_assert(sizeof(MetalMoeGroupedAwqGptqParams) % 16u == 0u,
              "MetalMoeGroupedAwqGptqParams must be 16-byte multiple");
static_assert(sizeof(HeadScreen4bParams) % 16u == 0u,
              "HeadScreen4bParams must be 16-byte multiple");
static_assert(sizeof(HeadScreenMarkParams) % 16u == 0u,
              "HeadScreenMarkParams must be 16-byte multiple");
static_assert(sizeof(HeadScreenRefineParams) % 16u == 0u,
              "HeadScreenRefineParams must be 16-byte multiple");
static_assert(sizeof(HeadScreenGatherParams) % 16u == 0u,
              "HeadScreenGatherParams must be 16-byte multiple");
static_assert(sizeof(HeadScreenDraft2bParams) % 16u == 0u,
              "HeadScreenDraft2bParams must be 16-byte multiple");
static_assert(sizeof(MatmulBlocksParams) % 16u == 0u,
              "MatmulBlocksParams must be 16-byte multiple");
static_assert(sizeof(Dflash2CaptureTapParams) % 16u == 0u,
              "Dflash2CaptureTapParams must be 16-byte multiple");
static_assert(sizeof(Dflash2HeadNormRopeParams) % 16u == 0u,
              "Dflash2HeadNormRopeParams must be 16-byte multiple");
static_assert(sizeof(Dflash2RingStoreParams) % 16u == 0u,
              "Dflash2RingStoreParams must be 16-byte multiple");
static_assert(sizeof(Dflash2CausalConvParams) % 16u == 0u,
              "Dflash2CausalConvParams must be 16-byte multiple");
static_assert(sizeof(Dflash2SwGqaAttnParams) % 16u == 0u,
              "Dflash2SwGqaAttnParams must be 16-byte multiple");
static_assert(sizeof(Dflash2SelectorTopkParams) % 16u == 0u,
              "Dflash2SelectorTopkParams must be 16-byte multiple");
static_assert(sizeof(Dflash2SelectorGreedyParams) % 16u == 0u,
              "Dflash2SelectorGreedyParams must be 16-byte multiple");
static_assert(sizeof(Eagle3CaptureTapParams) % 16u == 0u,
              "Eagle3CaptureTapParams must be 16-byte multiple");
static_assert(sizeof(Eagle3HeadNormRopeParams) % 16u == 0u,
              "Eagle3HeadNormRopeParams must be 16-byte multiple");
static_assert(sizeof(Eagle3ConcatNormParams) % 16u == 0u,
              "Eagle3ConcatNormParams must be 16-byte multiple");
static_assert(sizeof(Eagle3KvAppendParams) % 16u == 0u,
              "Eagle3KvAppendParams must be 16-byte multiple");
static_assert(sizeof(Eagle3CausalGqaParams) % 16u == 0u,
              "Eagle3CausalGqaParams must be 16-byte multiple");
static_assert(sizeof(Eagle3ArgmaxD2tParams) % 16u == 0u,
              "Eagle3ArgmaxD2tParams must be 16-byte multiple");
static_assert(sizeof(Mamba2ConvParams) % 16u == 0u, "Mamba2ConvParams must be 16-byte multiple");
static_assert(sizeof(Mamba2SsmParams) % 16u == 0u, "Mamba2SsmParams must be 16-byte multiple");
static_assert(sizeof(Mamba2NormParams) % 16u == 0u, "Mamba2NormParams must be 16-byte multiple");
static_assert(sizeof(ShortConvParams) % 16u == 0u, "ShortConvParams must be 16-byte multiple");
static_assert(sizeof(ScaleAddParams) % 16u == 0u, "ScaleAddParams must be 16-byte multiple");
static_assert(sizeof(MoeExpertRelu2Params) % 16u == 0u,
              "MoeExpertRelu2Params must be 16-byte multiple");
#endif

#endif /* CINDER_ENGINE_METAL_PARAMS_H */
