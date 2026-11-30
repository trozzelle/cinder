/*
 * Cinder Stage 2b.1: engine/kernels/metal_params.h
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

struct ElemParams {
	cinder_u32 count;
};

struct Conv1dParams {
	cinder_u32 n_tokens;
	cinder_u32 qkv_dim;
	cinder_u32 conv_k;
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
};

struct CastWireParams {
	cinder_u64 half_offset;
	cinder_u32 count;
	cinder_u32 pad;
};

#endif /* CINDER_ENGINE_METAL_PARAMS_H */
