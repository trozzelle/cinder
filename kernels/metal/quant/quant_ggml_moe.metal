/*
 * Cinder: kernels/metal/quant/quant_ggml_moe.metal
 *
 * GGML MoE expert gate+up SwiGLU/SiTU & weighted down-reduce kernels for Metal 3.1.
 */
#ifndef CINDER_ENGINE_QUANT_GGML_MOE_METAL
#define CINDER_ENGINE_QUANT_GGML_MOE_METAL

/*
 * moe_gate_up_swiglu_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), 128 threads (4 simdgroups)
 *   Filters exp_start <= eid < exp_end; supports both separate & fused gate_up_exps.
 */
template <uint QTYPE>
inline void moe_gate_up_swiglu_impl(device const float       *X          ,
				    device const uchar       *gate_w     ,
				    device const uchar       *up_w       ,
				    device const int         *expert_ids ,
				    device float             *moe_act    ,
				    constant MoeGateUpParams &p          ,
				    device const float       *g_scale    ,
				    device const float       *u_scale    ,
				    uint2 tgid                           ,
				    uint  sg                             ,
				    uint  lane                           ,
				    uint  n_sg                           )
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_w + ulong(le) * p.gate_exp_stride + ulong(r) * ulong(p.gate_row_bytes);
	device const uchar *urow = up_w + p.up_base_offset + ulong(le) * p.up_exp_stride + ulong(r) * ulong(p.up_row_bytes);
	const float gs = (p.g_has_scale != 0u) ? g_scale[le * p.g_scale_stride_elems] : 1.0f;
	const float us = (p.u_has_scale != 0u) ? u_scale[le * p.u_scale_stride_elems] : 1.0f;

	const float g = dot_quant_row_simd<QTYPE>(xt, grow, p.d_model, lane) * gs;
	const float u = dot_quant_row_simd<QTYPE>(xt, urow, p.d_model, lane) * us;
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_KERNEL(NAME, QTYPE)                                     \
kernel void NAME(device const float       *X          [[buffer(0)]],               \
		 device const uchar       *gate_w     [[buffer(1)]],               \
		 device const uchar       *up_w       [[buffer(2)]],               \
		 device const int         *expert_ids [[buffer(3)]],               \
		 device float             *moe_act    [[buffer(4)]],               \
		 constant MoeGateUpParams &p          [[buffer(5)]],               \
		 device const float       *g_scale    [[buffer(6)]],               \
		 device const float       *u_scale    [[buffer(7)]],               \
		 uint2 tgid                           [[threadgroup_position_in_grid]], \
		 uint  sg                             [[simdgroup_index_in_threadgroup]], \
		 uint  lane                           [[thread_index_in_simdgroup]], \
		 uint  n_sg                           [[simdgroups_per_threadgroup]]) \
{                                                                                  \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act, p,    \
				       g_scale, u_scale, tgid, sg, lane, n_sg);    \
}

DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f32,     GGML_F32)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f16,     GGML_F16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_bf16,    GGML_BF16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_0,    GGML_Q4_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_1,    GGML_Q4_1)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_0,    GGML_Q5_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_1,    GGML_Q5_1)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q8_0,    GGML_Q8_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_k,    GGML_Q4_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_k,    GGML_Q5_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q6_k,    GGML_Q6_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq4_nl,  GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mxfp4,   GGML_MXFP4)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_nvfp4,   GGML_NVFP4)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_tq2_0,   GGML_TQ2_0)

/* Fallback when gate_exps and up_exps have different quant types */
kernel void moe_gate_up_swiglu_generic(device const float       *X          [[buffer(0)]],
				       device const uchar       *gate_w     [[buffer(1)]],
				       device const uchar       *up_w       [[buffer(2)]],
				       device const int         *expert_ids [[buffer(3)]],
				       device float             *moe_act    [[buffer(4)]],
				       constant MoeGateUpParams &p          [[buffer(5)]],
				       device const float       *g_scale    [[buffer(6)]],
				       device const float       *u_scale    [[buffer(7)]],
				       uint2 tgid                           [[threadgroup_position_in_grid]],
				       uint  sg                             [[simdgroup_index_in_threadgroup]],
				       uint  lane                           [[thread_index_in_simdgroup]],
				       uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;
	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;
	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_w + ulong(le) * p.gate_exp_stride + ulong(r) * ulong(p.gate_row_bytes);
	device const uchar *urow = up_w + p.up_base_offset + ulong(le) * p.up_exp_stride + ulong(r) * ulong(p.up_row_bytes);
	const float gs = (p.g_has_scale != 0u) ? g_scale[le * p.g_scale_stride_elems] : 1.0f;
	const float us = (p.u_has_scale != 0u) ? u_scale[le * p.u_scale_stride_elems] : 1.0f;

	const float g = dot_quant_row_any(p.gate_type, xt, grow, p.d_model, lane) * gs;
	const float u = dot_quant_row_any(p.up_type,   xt, urow, p.d_model, lane) * us;
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

/*
 * moe_gate_up_situ_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), 128 threads (4 simdgroups)
 *   Fused [2 * d_ff_exp, d_model] gate/up experts (gate rows first) with the per-expert
 *   output scale gu_scale[expert]: g = scale * gate . x, u = scale * up . x and
 *     act = beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta)).
 *   Filters exp_start <= eid < exp_end like moe_gate_up_swiglu_<quant>.
 */
template <uint QTYPE>
inline void moe_gate_up_situ_impl(device const float          *X          ,
				  device const uchar          *gate_up_w  ,
				  device const float          *gu_scale   ,
				  device const int            *expert_ids ,
				  device float                *moe_act    ,
				  constant MoeGateUpSituParams &p         ,
				  device const float          *w_scale    ,
				  uint2 tgid                              ,
				  uint  sg                                ,
				  uint  lane                              ,
				  uint  n_sg                              )
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_up_w + ulong(le) * p.exp_stride + ulong(r) * ulong(p.row_bytes);
	device const uchar *urow = grow + p.up_base_offset;

	const float ws = (p.has_w_scale != 0u) ? w_scale[le * p.w_scale_stride_elems] : 1.0f;
	const float es = gu_scale[eid] * ws;
	const float g  = dot_quant_row_simd<QTYPE>(xt, grow, p.d_model, lane) * es;
	const float u  = dot_quant_row_simd<QTYPE>(xt, urow, p.d_model, lane) * es;
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = situ_f32(g, u, p.beta, p.linear_beta);
}

#define DEFINE_MOE_GATE_UP_SITU_KERNEL(NAME, QTYPE)                                     \
kernel void NAME(device const float           *X          [[buffer(0)]],               \
		 device const uchar           *gate_up_w  [[buffer(1)]],               \
		 device const float           *gu_scale   [[buffer(2)]],               \
		 device const int             *expert_ids [[buffer(3)]],               \
		 device float                 *moe_act    [[buffer(4)]],               \
		 constant MoeGateUpSituParams &p          [[buffer(5)]],               \
		 device const float           *w_scale    [[buffer(6)]],               \
		 uint2 tgid                               [[threadgroup_position_in_grid]], \
		 uint  sg                                 [[simdgroup_index_in_threadgroup]], \
		 uint  lane                               [[thread_index_in_simdgroup]], \
		 uint  n_sg                               [[simdgroups_per_threadgroup]]) \
{                                                                                       \
	moe_gate_up_situ_impl<QTYPE>(X, gate_up_w, gu_scale, expert_ids, moe_act, p,    \
				     w_scale, tgid, sg, lane, n_sg);                    \
}

DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_f32,     GGML_F32)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_f16,     GGML_F16)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_bf16,    GGML_BF16)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_0,    GGML_Q4_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_1,    GGML_Q4_1)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_0,    GGML_Q5_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_1,    GGML_Q5_1)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q8_0,    GGML_Q8_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q4_k,    GGML_Q4_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q5_k,    GGML_Q5_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q6_k,    GGML_Q6_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq4_nl,  GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_mxfp4,   GGML_MXFP4)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_nvfp4,   GGML_NVFP4)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_GATE_UP_SITU_KERNEL(moe_gate_up_situ_tq2_0,   GGML_TQ2_0)

/*
 * moe_down_weighted_reduce_<quant>:
 *   Grid: (ceil(d_model / 4), n_tokens, 1), 128 threads (4 simdgroups)
 *   Single-pass weighted reduction over active local experts [exp_start, exp_end).
 *   Zeroes output cleanly when a token has 0 local experts.
 */
template <uint QTYPE>
inline void moe_down_weighted_reduce_impl(device const float     *moe_act        ,
					  device const uchar     *down_w         ,
					  device const int       *expert_ids     ,
					  device const float     *expert_weights ,
					  device float           *out            ,
					  constant MoeDownParams &p              ,
					  device const float     *down_scale     ,
					  uint2 tgid                             ,
					  uint  sg                               ,
					  uint  lane                             ,
					  uint  n_sg                             )
{
	const uint r = tgid.x * n_sg + sg;
	const uint t = tgid.y;
	if (r >= p.d_model || t >= p.n_tokens)
		return;

	float acc = 0.0f;
	for (uint s = 0u; s < p.top_k; s++) {
		const uint tk = t * p.top_k + s;
		const int eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const uint le = uint(eid) - p.exp_start;
		device const float *act  = moe_act + ulong(tk) * ulong(p.d_ff_exp);
		device const uchar *drow = down_w + ulong(le) * p.down_exp_stride + ulong(r) * ulong(p.down_row_bytes);
		const float ds = (p.has_scale != 0u) ? down_scale[le * p.scale_stride_elems] : 1.0f;
		const float dv = dot_quant_row_simd<QTYPE>(act, drow, p.d_ff_exp, lane) * ds;
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.d_model) + ulong(r)] = acc;
}

#define DEFINE_MOE_DOWN_KERNEL(NAME, QTYPE)                                           \
kernel void NAME(device const float     *moe_act        [[buffer(0)]],                \
		 device const uchar     *down_w         [[buffer(1)]],                \
		 device const int       *expert_ids     [[buffer(2)]],                \
		 device const float     *expert_weights [[buffer(3)]],                \
		 device float           *out            [[buffer(4)]],                \
		 constant MoeDownParams &p              [[buffer(5)]],                \
		 device const float     *down_scale     [[buffer(6)]],                \
		 uint2 tgid                             [[threadgroup_position_in_grid]], \
		 uint  sg                               [[simdgroup_index_in_threadgroup]], \
		 uint  lane                             [[thread_index_in_simdgroup]], \
		 uint  n_sg                             [[simdgroups_per_threadgroup]]) \
{                                                                                     \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,             \
					     expert_weights, out, p, down_scale,      \
					     tgid, sg, lane, n_sg);                   \
}

DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f32,     GGML_F32)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f16,     GGML_F16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_bf16,    GGML_BF16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_0,    GGML_Q4_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_1,    GGML_Q4_1)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_0,    GGML_Q5_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_1,    GGML_Q5_1)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q8_0,    GGML_Q8_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_k,    GGML_Q4_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_k,    GGML_Q5_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q6_k,    GGML_Q6_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq4_nl,  GGML_IQ4_NL)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mxfp4,   GGML_MXFP4)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_nvfp4,   GGML_NVFP4)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q2_k,    GGML_Q2_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q3_k,    GGML_Q3_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq2_xxs, GGML_IQ2_XXS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq2_xs,  GGML_IQ2_XS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq1_s,   GGML_IQ1_S)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq2_s,   GGML_IQ2_S)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq4_xs,  GGML_IQ4_XS)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq1_m,   GGML_IQ1_M)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_tq1_0,   GGML_TQ1_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_tq2_0,   GGML_TQ2_0)

/* -------------------------------------------------------------------------- */

#endif /* CINDER_ENGINE_QUANT_GGML_MOE_METAL */
