/*
 * Cinder: modalities/tts/core/metal/tts_metal_dispatch.mm
 */

#include "modalities/tts/core/metal/internal/tts_metal_impl.h"

#include <cmath>
#include <cstdint>

namespace cinder
{
namespace tts_metal_detail
{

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

/* ---------------------------------------------------------------- */
/* Dispatch helpers                                                 */
/* ---------------------------------------------------------------- */

void MetalTtsBackend::dispatch_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x,
                                       id<MTLBuffer> w, id<MTLBuffer> out, uint32_t rows,
                                       uint32_t dim, uint32_t x_elem_off, float eps) const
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

void MetalTtsBackend::dispatch_qk_norm_rope(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q,
                                            id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> q_norm,
                                            id<MTLBuffer> k_norm, id<MTLBuffer> inv_freq,
                                            id<MTLBuffer> k_cache, id<MTLBuffer> v_cache,
                                            uint32_t n_tokens, uint32_t start_pos, uint32_t n_heads,
                                            uint32_t n_kv_heads, uint32_t head_dim,
                                            bool interleaved, float eps) const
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

void MetalTtsBackend::dispatch_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A,
                                      const DevLinear &W, id<MTLBuffer> C, uint32_t M,
                                      bool add_residual) const
{
	TtsGemmParams p{
		M, W.out_dim, W.in_dim, W.b != nil ? 1u : 0u, add_residual ? 1u : 0u, 0u, 0u, 0u,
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
		[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 31u) / 32u, (M + 31u) / 32u, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}
}

void MetalTtsBackend::dispatch_swiglu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> gate,
                                      id<MTLBuffer> up, uint32_t count) const
{
	TtsElemParams p{count, 0u, 0u, 0u};
	[enc setComputePipelineState:psos_.swiglu];
	[enc setBuffer:gate offset:0 atIndex:0];
	[enc setBuffer:up offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void MetalTtsBackend::dispatch_gqa_attn(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> Q,
                                        id<MTLBuffer> K, id<MTLBuffer> V, id<MTLBuffer> O,
                                        uint32_t n_tokens, uint32_t start_pos, uint32_t kv_len,
                                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                                        uint32_t sliding_window) const
{
	const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
	TtsGqaAttnParams p{
		n_tokens, start_pos, kv_len, n_heads, n_kv_heads, head_dim, sliding_window, scale,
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

void MetalTtsBackend::dispatch_layer_scale_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
                                               id<MTLBuffer> scale, id<MTLBuffer> dst,
                                               uint32_t rows, uint32_t dim) const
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

void MetalTtsBackend::encode_qwen3_layer(
	id<MTLComputeCommandEncoder> enc, const DevQwen3Layer &lw, uint32_t n_tokens,
	uint32_t start_pos, uint32_t kv_len, uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads,
	uint32_t head_dim, uint32_t inter, float rms_eps, bool interleaved, uint32_t sliding_window,
	id<MTLBuffer> inv_freq, id<MTLBuffer> h, id<MTLBuffer> norm, id<MTLBuffer> q,
	id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> attn_out, id<MTLBuffer> attn_tmp,
	id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> k_cache, id<MTLBuffer> v_cache) const
{
	dispatch_rmsnorm(enc, h, lw.input_ln, norm, n_tokens, hidden, 0u, rms_eps);
	dispatch_linear(enc, norm, lw.q_proj, q, n_tokens, false);
	dispatch_linear(enc, norm, lw.k_proj, k, n_tokens, false);
	dispatch_linear(enc, norm, lw.v_proj, v, n_tokens, false);

	dispatch_qk_norm_rope(enc, q, k, v, lw.q_norm, lw.k_norm, inv_freq, k_cache, v_cache,
	                      n_tokens, start_pos, n_heads, n_kv_heads, head_dim, interleaved,
	                      rms_eps);

	dispatch_gqa_attn(enc, q, k_cache, v_cache, attn_out, n_tokens, start_pos, kv_len, n_heads,
	                  n_kv_heads, head_dim, sliding_window);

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

void MetalTtsBackend::dispatch_rvq_lookup(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> codes,
                                          id<MTLBuffer> first_cb, id<MTLBuffer> rest_cb,
                                          id<MTLBuffer> first_out, id<MTLBuffer> rest_out,
                                          uint32_t n_frames, uint32_t num_code_groups,
                                          uint32_t codebook_size, uint32_t vq_dim) const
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

void MetalTtsBackend::dispatch_transpose(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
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

void MetalTtsBackend::dispatch_causal_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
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

void MetalTtsBackend::dispatch_causal_conv_transpose1d(id<MTLComputeCommandEncoder> enc,
                                                       id<MTLBuffer> in,
                                                       const DevConvTranspose1d &c,
                                                       id<MTLBuffer> out, uint32_t in_len,
                                                       uint32_t out_len) const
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

void MetalTtsBackend::dispatch_snake_beta(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
                                          const DevSnakeBeta &sb, id<MTLBuffer> out,
                                          uint32_t channels, uint32_t len) const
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

void MetalTtsBackend::dispatch_layernorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
                                         id<MTLBuffer> w, id<MTLBuffer> b, id<MTLBuffer> out_tc,
                                         uint32_t channels, uint32_t len, float eps,
                                         bool in_is_tc) const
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

void MetalTtsBackend::dispatch_gelu_exact(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
                                          uint32_t count) const
{
	TtsElemParams p{count, 0u, 0u, 0u};
	[enc setComputePipelineState:psos_.gelu_exact];
	[enc setBuffer:data offset:0 atIndex:0];
	[enc setBytes:&p length:sizeof(p) atIndex:1];
	[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void MetalTtsBackend::dispatch_gamma_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_tc,
                                             id<MTLBuffer> gamma, id<MTLBuffer> res_ct,
                                             uint32_t channels, uint32_t len) const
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

void MetalTtsBackend::dispatch_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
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

void MetalTtsBackend::dispatch_clamp(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
                                     uint32_t count) const
{
	TtsElemParams p{count, 0u, 0u, 0u};
	[enc setComputePipelineState:psos_.clamp];
	[enc setBuffer:data offset:0 atIndex:0];
	[enc setBytes:&p length:sizeof(p) atIndex:1];
	[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void MetalTtsBackend::dispatch_conv1d_reflect(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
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

void MetalTtsBackend::dispatch_vec_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> a,
                                       id<MTLBuffer> b, id<MTLBuffer> dst, uint32_t count,
                                       uint32_t a_off, uint32_t b_off, uint32_t dst_off,
                                       bool has_b) const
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

void MetalTtsBackend::dispatch_channel_mean(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
                                            id<MTLBuffer> out_mean, uint32_t channels,
                                            uint32_t len) const
{
	TtsChannelLenParams p{channels, len, 0u, 0u};
	[enc setComputePipelineState:psos_.channel_mean];
	[enc setBuffer:in offset:0 atIndex:0];
	[enc setBuffer:out_mean offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	[enc dispatchThreadgroups:MTLSizeMake(channels, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void MetalTtsBackend::dispatch_se_gate_res(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> y,
                                           id<MTLBuffer> gate, id<MTLBuffer> x_res,
                                           uint32_t channels, uint32_t len, bool has_res) const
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

void MetalTtsBackend::dispatch_asp_stats_cat(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> m,
                                             id<MTLBuffer> asp_cat, uint32_t channels,
                                             uint32_t len) const
{
	TtsChannelLenParams p{channels, len, 0u, 0u};
	[enc setComputePipelineState:psos_.asp_stats_cat];
	[enc setBuffer:m offset:0 atIndex:0];
	[enc setBuffer:asp_cat offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	[enc dispatchThreadgroups:MTLSizeMake(channels, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void MetalTtsBackend::dispatch_asp_pool(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> m,
                                        id<MTLBuffer> asp_logits, id<MTLBuffer> pooled,
                                        uint32_t channels, uint32_t len) const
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

void MetalTtsBackend::dispatch_elu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
                                   id<MTLBuffer> out, uint32_t count) const
{
	TtsElemParams p{count, 0u, 0u, 0u};
	[enc setComputePipelineState:psos_.elu];
	[enc setBuffer:in offset:0 atIndex:0];
	[enc setBuffer:out offset:0 atIndex:1];
	[enc setBytes:&p length:sizeof(p) atIndex:2];
	[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
		threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

void MetalTtsBackend::dispatch_mimi_causal_conv1d(id<MTLComputeCommandEncoder> enc,
                                                  id<MTLBuffer> in, const DevConv1d &c,
                                                  id<MTLBuffer> out, uint32_t in_len,
                                                  uint32_t out_len, bool replicate_pad) const
{
	TtsConv1dParams p{
		in_len,   out_len,    c.out_channels, c.in_channels,        c.kernel_size,
		c.stride, c.dilation, c.groups,       c.b != nil ? 1u : 0u, replicate_pad ? 1u : 0u,
		0u,       0u,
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

void MetalTtsBackend::dispatch_rope_neox(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q,
                                         id<MTLBuffer> k, id<MTLBuffer> inv_freq, uint32_t n_tokens,
                                         uint32_t n_heads, uint32_t n_kv_heads,
                                         uint32_t head_dim) const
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

void MetalTtsBackend::dispatch_rvq_nearest_l2(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> vecs,
                                              id<MTLBuffer> codebook, id<MTLBuffer> out_codes,
                                              uint32_t n_frames, uint32_t num_code_groups,
                                              uint32_t codebook_size, uint32_t cb_dim,
                                              uint32_t group_idx, bool subtract_residual) const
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

} /* namespace tts_metal_detail */

} /* namespace cinder */
