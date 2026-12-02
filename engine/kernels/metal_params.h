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
};

struct SplitQGateParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
};

struct RopeParams {
	cinder_u32 n_tokens;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 rotary_dim;
	cinder_u32 pos;
	float      rope_theta;
	cinder_u32 rope_neox;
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
	cinder_u32 pad;
};

struct AttnSplitKReduceParams {
	cinder_u32 n_items;
	cinder_u32 n_heads;
	cinder_u32 head_dim;
	cinder_u32 n_splits;
	cinder_u32 has_output_gate;
	cinder_u32 pad;
};

struct ElemParams {
	cinder_u32 count;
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
	cinder_u32 pad;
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
	cinder_u32 pad;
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
	cinder_u32 pad;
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

#endif /* CINDER_ENGINE_METAL_PARAMS_H */
