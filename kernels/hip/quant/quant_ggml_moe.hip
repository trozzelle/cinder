/*
 * Cinder: kernels/hip/quant/quant_ggml_moe.hip
 *
 * GGML MoE expert gate+up SwiGLU/SiTU & weighted down-reduce kernels for HIP/CUDA.
 */
#ifndef CINDER_QUANT_GGML_MOE_HIP
#define CINDER_QUANT_GGML_MOE_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 3. MoE Expert Gate+Up SwiGLU & Down Weighted Reduce (all 26 GGML types)    */
/* -------------------------------------------------------------------------- */

/*
 * moe_gate_up_swiglu_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_gate_up_swiglu_impl(const float   *X,
							const uint8_t *gate_w,
							const uint8_t *up_w,
							const int32_t *expert_ids,
							float         *moe_act,
							uint32_t       n_tokens,
							uint32_t       d_model,
							uint32_t       d_ff_exp,
							uint32_t       top_k,
							uint32_t       exp_start,
							uint32_t       exp_end,
							uint32_t       gate_row_bytes,
							uint32_t       up_row_bytes,
							uint64_t       gate_exp_stride,
							uint64_t       up_exp_stride,
							uint64_t       up_base_offset,
							const uint8_t *gate_gs_buf,
							uint32_t       gate_has_gs,
							uint64_t       gate_gs_stride,
							const uint8_t *up_gs_buf,
							uint32_t       up_has_gs,
							uint64_t       up_gs_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	const float g_gs = ggml_load_expert_gscale(gate_gs_buf, gate_has_gs, gate_gs_stride, le);
	const float u_gs = ggml_load_expert_gscale(up_gs_buf, up_has_gs, up_gs_stride, le);
	float g, u;
	if constexpr (QTYPE == GGML_BF16) {
		dot_fp16_pair_wave32<true>(xt, grow, urow, d_model, lane, g, u);
	} else if constexpr (QTYPE == GGML_F16) {
		dot_fp16_pair_wave32<false>(xt, grow, urow, d_model, lane, g, u);
	} else {
		g = dot_quant_row_wave32<QTYPE>(xt, grow, d_model, lane);
		u = dot_quant_row_wave32<QTYPE>(xt, urow, d_model, lane);
	}
	g *= g_gs;
	u *= u_gs;
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_HIP(NAME, QTYPE)                                         \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *gate_w,                              \
				const uint8_t *up_w,                                \
				const int32_t *expert_ids,                          \
				float         *moe_act,                             \
				uint32_t       n_tokens,                            \
				uint32_t       d_model,                             \
				uint32_t       d_ff_exp,                            \
				uint32_t       top_k,                               \
				uint32_t       exp_start,                           \
				uint32_t       exp_end,                             \
				uint32_t       gate_row_bytes,                      \
				uint32_t       up_row_bytes,                        \
				uint64_t       gate_exp_stride,                     \
				uint64_t       up_exp_stride,                       \
				uint64_t       up_base_offset,                      \
				const uint8_t *gate_gs_buf,                         \
				uint32_t       gate_has_gs,                         \
				uint64_t       gate_gs_stride,                      \
				const uint8_t *up_gs_buf,                           \
				uint32_t       up_has_gs,                           \
				uint64_t       up_gs_stride)                        \
{                                                                                   \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act,        \
				       n_tokens, d_model, d_ff_exp, top_k,          \
				       exp_start, exp_end, gate_row_bytes,          \
				       up_row_bytes, gate_exp_stride,               \
				       up_exp_stride, up_base_offset,               \
				       gate_gs_buf, gate_has_gs, gate_gs_stride,    \
				       up_gs_buf, up_has_gs, up_gs_stride);         \
}

DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_nvfp4,  GGML_NVFP4)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_1,    GGML_Q4_1)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_mxfp4,   GGML_MXFP4)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_tq2_0,   GGML_TQ2_0)

#undef DEFINE_MOE_GATE_UP_HIP

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_generic(const float   *X,
						      const uint8_t *gate_w,
						      const uint8_t *up_w,
						      const int32_t *expert_ids,
						      float         *moe_act,
						      uint32_t       n_tokens,
						      uint32_t       d_model,
						      uint32_t       d_ff_exp,
						      uint32_t       top_k,
						      uint32_t       exp_start,
						      uint32_t       exp_end,
						      uint32_t       gate_type,
						      uint32_t       up_type,
						      uint32_t       gate_row_bytes,
						      uint32_t       up_row_bytes,
						      uint64_t       gate_exp_stride,
						      uint64_t       up_exp_stride,
						      uint64_t       up_base_offset,
						      const uint8_t *gate_gs_buf,
						      uint32_t       gate_has_gs,
						      uint64_t       gate_gs_stride,
						      const uint8_t *up_gs_buf,
						      uint32_t       up_has_gs,
						      uint64_t       up_gs_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	const float g_gs = ggml_load_expert_gscale(gate_gs_buf, gate_has_gs, gate_gs_stride, le);
	const float u_gs = ggml_load_expert_gscale(up_gs_buf, up_has_gs, up_gs_stride, le);
	const float g = dot_quant_row_any(gate_type, xt, grow, d_model, lane) * g_gs;
	const float u = dot_quant_row_any(up_type,   xt, urow, d_model, lane) * u_gs;
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

/*
 * moe_gate_up_situ_<quant> (Inkling 2): fused gate+up experts with a per-expert output scale and the
 * softcapped SiTU activation
 *   g   = expert_scale[e] * (gate_row . x),  u = expert_scale[e] * (up_row . x)
 *   act = beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta))
 * Gate rows are rows [0, d_ff_exp) and up rows [d_ff_exp, 2 * d_ff_exp) of every expert plane
 * (up_base_offset = d_ff_exp * row_bytes); expert_scale is indexed by the global expert id.
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_gate_up_situ_impl(const float   *X,
						      const uint8_t *gate_up_w,
						      const int32_t *expert_ids,
						      const float   *expert_scale,
						      float         *moe_act,
						      uint32_t       n_tokens,
						      uint32_t       d_model,
						      uint32_t       d_ff_exp,
						      uint32_t       top_k,
						      uint32_t       exp_start,
						      uint32_t       exp_end,
						      uint32_t       row_bytes,
						      uint64_t       exp_stride,
						      uint64_t       up_base_offset,
						      float          beta,
						      float          linear_beta,
						      const uint8_t *w_gs_buf,
						      uint32_t       w_has_gs,
						      uint64_t       w_gs_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_up_w + static_cast<uint64_t>(le) * exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const uint8_t *urow = grow + up_base_offset;

	const float gs = expert_scale[eid] * ggml_load_expert_gscale(w_gs_buf, w_has_gs, w_gs_stride, le);
	const float g  = dot_quant_row_wave32<QTYPE>(xt, grow, d_model, lane) * gs;
	const float u  = dot_quant_row_wave32<QTYPE>(xt, urow, d_model, lane) * gs;
	if (lane == 0u) {
		const float a = beta * tanhf(g / beta) * sigmoid_f32(g);
		const float b = linear_beta * tanhf(u / linear_beta);
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] = a * b;
	}
}

#define DEFINE_MOE_GATE_UP_SITU_HIP(NAME, QTYPE)                                    \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *gate_up_w,                           \
				const int32_t *expert_ids,                          \
				const float   *expert_scale,                        \
				float         *moe_act,                             \
				uint32_t       n_tokens,                            \
				uint32_t       d_model,                             \
				uint32_t       d_ff_exp,                            \
				uint32_t       top_k,                               \
				uint32_t       exp_start,                           \
				uint32_t       exp_end,                             \
				uint32_t       row_bytes,                           \
				uint64_t       exp_stride,                          \
				uint64_t       up_base_offset,                      \
				float          beta,                                \
				float          linear_beta,                         \
				const uint8_t *w_gs_buf,                            \
				uint32_t       w_has_gs,                            \
				uint64_t       w_gs_stride)                         \
{                                                                                   \
	moe_gate_up_situ_impl<QTYPE>(X, gate_up_w, expert_ids, expert_scale,        \
				     moe_act, n_tokens, d_model, d_ff_exp, top_k,   \
				     exp_start, exp_end, row_bytes, exp_stride,     \
				     up_base_offset, beta, linear_beta,             \
				     w_gs_buf, w_has_gs, w_gs_stride);              \
}

DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_nvfp4,  GGML_NVFP4)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q4_1,    GGML_Q4_1)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_mxfp4,   GGML_MXFP4)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_tq2_0,   GGML_TQ2_0)

#undef DEFINE_MOE_GATE_UP_SITU_HIP

/*
 * moe_down_weighted_reduce_<quant>:
 *   Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_down_weighted_reduce_impl(const float   *moe_act,
							      const uint8_t *down_w,
							      const int32_t *expert_ids,
							      const float   *expert_weights,
							      float         *out,
							      uint32_t       n_tokens,
							      uint32_t       d_model,
							      uint32_t       d_ff_exp,
							      uint32_t       top_k,
							      uint32_t       exp_start,
							      uint32_t       exp_end,
							      uint32_t       down_row_bytes,
							      uint64_t       down_exp_stride,
							      const uint8_t *down_gs_buf,
							      uint32_t       down_has_gs,
							      uint64_t       down_gs_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= d_model || t >= n_tokens)
		return;

	float acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint32_t tk = t * top_k + s;
		const int32_t eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
		const float   *act  = moe_act + static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp);
		const uint8_t *drow = down_w + static_cast<uint64_t>(le) * down_exp_stride +
				      static_cast<uint64_t>(r) * static_cast<uint64_t>(down_row_bytes);
		const float d_gs = ggml_load_expert_gscale(down_gs_buf, down_has_gs, down_gs_stride, le);
		const float dv   = dot_quant_row_wave32<QTYPE>(act, drow, d_ff_exp, lane) * d_gs;
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + static_cast<uint64_t>(r)] = acc;
}

#define DEFINE_MOE_DOWN_HIP(NAME, QTYPE)                                             \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *moe_act,       \
				const uint8_t *down_w,                               \
				const int32_t *expert_ids,                           \
				const float   *expert_weights,                       \
				float         *out,                                  \
				uint32_t       n_tokens,                             \
				uint32_t       d_model,                              \
				uint32_t       d_ff_exp,                             \
				uint32_t       top_k,                                \
				uint32_t       exp_start,                            \
				uint32_t       exp_end,                              \
				uint32_t       down_row_bytes,                       \
				uint64_t       down_exp_stride,                      \
				const uint8_t *down_gs_buf,                          \
				uint32_t       down_has_gs,                          \
				uint64_t       down_gs_stride)                       \
{                                                                                    \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,            \
					     expert_weights, out, n_tokens,          \
					     d_model, d_ff_exp, top_k, exp_start,    \
					     exp_end, down_row_bytes,                \
					     down_exp_stride, down_gs_buf,           \
					     down_has_gs, down_gs_stride);           \
}

DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f32,    GGML_F32)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f16,    GGML_F16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_bf16,   GGML_BF16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_0,   GGML_Q4_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_0,   GGML_Q5_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_1,   GGML_Q5_1)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q8_0,   GGML_Q8_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_k,   GGML_Q4_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_k,   GGML_Q5_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q6_k,   GGML_Q6_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_nvfp4,  GGML_NVFP4)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q2_k,    GGML_Q2_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q3_k,    GGML_Q3_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_1,    GGML_Q4_1)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_mxfp4,   GGML_MXFP4)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_tq2_0,   GGML_TQ2_0)

#undef DEFINE_MOE_DOWN_HIP

#endif /* CINDER_QUANT_GGML_MOE_HIP */
