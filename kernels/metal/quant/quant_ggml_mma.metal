/*
 * Cinder: kernels/metal/quant/quant_ggml_mma.metal
 *
 * GGML Metal 3.1 simdgroup_matrix dense GEMM & token-grouped MoE kernels.
 */
#ifndef CINDER_ENGINE_QUANT_GGML_MMA_METAL
#define CINDER_ENGINE_QUANT_GGML_MMA_METAL

/* Metal 3.1 simdgroup_matrix GEMM: matmul_<type>_mma                          */
/*   Grid: (ceil(R / 64), ceil(n_tokens / 32), 1) TGs, 128 threads             */
/*   Y[m, r] = sum_k X[m, k] * W[r, k] (+ bias[r]); half operands (bfloat for  */
/*   BF16 weights), FP32 accumulation. Same buffer bindings as the scalar      */
/*   matmul_<type> kernels; selected for n_tokens >= kWmmaMinTokens.           */
/* -------------------------------------------------------------------------- */

template <uint QTYPE, typename T_MMA>
inline void matmul_ggml_mma_impl(device const float   *X,
				 device const uchar   *W,
				 device const float   *bias,
				 device float         *Y,
				 constant MatmulParams &p,
				 device const float   *w_scale,
				 threadgroup float    *sh_C,
				 uint2                 tgid,
				 uint                  tid,
				 uint                  sg)
{
	const uint n0 = tgid.x * MMA_BN;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.R || m0 >= p.n_tokens)
		return;

	threadgroup T_MMA *sh_A = (threadgroup T_MMA *)sh_C;
	threadgroup T_MMA *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const uchar *Wt = W + ulong(n0) * ulong(p.row_bytes);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, X, m0, k0, p.n_tokens, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_B, Wt, p.row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<T_MMA>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, Y, bias, p.has_bias, acc, m0, n0, p.n_tokens, p.R,
				 sg_m, sg_n, tid, gs);
}

#define DEFINE_MATMUL_GGML_MMA_KERNEL(NAME, QTYPE, T_MMA)                                    \
kernel void NAME(device const float    *X       [[buffer(0)]],                               \
		 device const uchar    *W       [[buffer(1)]],                               \
		 device const float    *bias    [[buffer(2)]],                               \
		 device float          *Y       [[buffer(3)]],                               \
		 constant MatmulParams &p       [[buffer(4)]],                               \
		 device const float    *w_scale [[buffer(5)]],                               \
		 uint2 tgid                     [[threadgroup_position_in_grid]],            \
		 uint  tid                      [[thread_index_in_threadgroup]],             \
		 uint  sg                       [[simdgroup_index_in_threadgroup]])          \
{                                                                                            \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                           \
	matmul_ggml_mma_impl<QTYPE, T_MMA>(X, W, bias, Y, p, w_scale, sh_mem, tgid, tid, sg); \
}

DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_f32_mma,     GGML_F32,     half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_f16_mma,     GGML_F16,     half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_bf16_mma,    GGML_BF16,    bfloat)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_0_mma,    GGML_Q4_0,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_1_mma,    GGML_Q4_1,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_0_mma,    GGML_Q5_0,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_1_mma,    GGML_Q5_1,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q8_0_mma,    GGML_Q8_0,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q4_k_mma,    GGML_Q4_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q5_k_mma,    GGML_Q5_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q6_k_mma,    GGML_Q6_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq4_nl_mma,  GGML_IQ4_NL,  half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_mxfp4_mma,   GGML_MXFP4,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_nvfp4_mma,   GGML_NVFP4,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q2_k_mma,    GGML_Q2_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_q3_k_mma,    GGML_Q3_K,    half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq2_xxs_mma, GGML_IQ2_XXS, half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq2_xs_mma,  GGML_IQ2_XS,  half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq3_xxs_mma, GGML_IQ3_XXS, half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq1_s_mma,   GGML_IQ1_S,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq3_s_mma,   GGML_IQ3_S,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq2_s_mma,   GGML_IQ2_S,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq4_xs_mma,  GGML_IQ4_XS,  half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_iq1_m_mma,   GGML_IQ1_M,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_tq1_0_mma,   GGML_TQ1_0,   half)
DEFINE_MATMUL_GGML_MMA_KERNEL(matmul_tq2_0_mma,   GGML_TQ2_0,   half)

/* -------------------------------------------------------------------------- */
/* Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 32 rows of one   */
/* local expert per threadgroup):                                              */
/*   moe_grouped_gate_up_swiglu_<type>_mma                                     */
/*     Grid: (ceil(d_ff_exp / 64), tile_count, 1) from moe_group_tokens        */
/*     sorted_act[row, c] = silu(gate[row, c]) * up[row, c]                    */
/*   moe_grouped_down_<type>_mma                                               */
/*     Grid: (ceil(d_model / 64), tile_count, 1)                               */
/*     sorted_out[row, c] = down[expert][c] . sorted_act[row]  (unweighted)    */
/* -------------------------------------------------------------------------- */

template <uint QTYPE, typename T_MMA>
inline void moe_grouped_gate_up_ggml_mma_impl(device const float                 *sorted_x,
					      device const uchar                 *gate_w,
					      device const uchar                 *up_w,
					      device const MetalMoeTileDesc      *tile_map,
					      device float                       *sorted_act,
					      constant MetalMoeGroupedGgmlParams &p,
					      device const float                 *g_scale,
					      device const float                 *u_scale,
					      threadgroup float                  *sh_mem,
					      uint2                               tgid,
					      uint                                tid,
					      uint                                sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A  = (threadgroup T_MMA *)sh_mem;
	threadgroup T_MMA *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup T_MMA *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device const uchar *Wg = gate_w + ulong(td.local_exp) * p.gate_exp_stride +
				 ulong(n0) * ulong(p.gate_row_bytes);
	device const uchar *Wu = up_w + p.up_base_offset + ulong(td.local_exp) * p.up_exp_stride +
				 ulong(n0) * ulong(p.up_row_bytes);
	const float gs = (p.g_has_scale != 0u) ? g_scale[td.local_exp * p.g_scale_stride_elems] : 1.0f;
	const float us = (p.u_has_scale != 0u) ? u_scale[td.local_exp * p.u_scale_stride_elems] : 1.0f;

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bg, Wg, p.gate_row_bytes, n_valid, k0, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bu, Wu, p.up_row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<T_MMA>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_swiglu_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
					acc_g, acc_u, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid,
					gs, us);
}

template <uint QTYPE, typename T_MMA>
inline void moe_grouped_down_ggml_mma_impl(device const float                 *sorted_act,
					   device const uchar                 *down_w,
					   device const MetalMoeTileDesc      *tile_map,
					   device float                       *sorted_out,
					   constant MetalMoeGroupedGgmlParams &p,
					   device const float                 *down_scale,
					   threadgroup float                  *sh_C,
					   uint2                               tgid,
					   uint                                tid,
					   uint                                sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A = (threadgroup T_MMA *)sh_C;
	threadgroup T_MMA *sh_B = sh_A + MMA_BM * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_act + ulong(td.m_start) * ulong(p.K);
	device const uchar *Wd = down_w + ulong(td.local_exp) * p.gate_exp_stride +
				 ulong(n0) * ulong(p.gate_row_bytes);
	const float ds = (p.g_has_scale != 0u) ? down_scale[td.local_exp * p.g_scale_stride_elems] : 1.0f;

	simdgroup_float8x8 acc[2][4];
	metal_mma_zero_acc(acc);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_B, Wd, p.gate_row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep<T_MMA>(sh_A, sh_B, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_store(sh_C, sorted_out + ulong(td.m_start) * ulong(p.R), sorted_out, 0u,
				 acc, 0u, n0, td.m_len, p.R, sg_m, sg_n, tid, ds);
}

#define DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(SUFFIX, QTYPE, T_MMA)                                    \
kernel void moe_grouped_gate_up_swiglu_##SUFFIX##_mma(                                              \
		device const float                 *sorted_x   [[buffer(0)]],                       \
		device const uchar                 *gate_w     [[buffer(1)]],                       \
		device const uchar                 *up_w       [[buffer(2)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(3)]],                       \
		device float                       *sorted_act [[buffer(4)]],                       \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(5)]],                       \
		device const float                 *g_scale    [[buffer(6)]],                       \
		device const float                 *u_scale    [[buffer(7)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];                                           \
	moe_grouped_gate_up_ggml_mma_impl<QTYPE, T_MMA>(sorted_x, gate_w, up_w, tile_map,            \
							sorted_act, p, g_scale, u_scale,             \
							sh_mem, tgid, tid, sg);                      \
}                                                                                                    \
kernel void moe_grouped_down_##SUFFIX##_mma(                                                        \
		device const float                 *sorted_act [[buffer(0)]],                       \
		device const uchar                 *down_w     [[buffer(1)]],                       \
		device const MetalMoeTileDesc      *tile_map   [[buffer(2)]],                       \
		device float                       *sorted_out [[buffer(3)]],                       \
		constant MetalMoeGroupedGgmlParams &p          [[buffer(4)]],                       \
		device const float                 *down_scale [[buffer(5)]],                       \
		uint2 tgid                                      [[threadgroup_position_in_grid]],   \
		uint  tid                                       [[thread_index_in_threadgroup]],    \
		uint  sg                                        [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_FLOATS];                                                   \
	moe_grouped_down_ggml_mma_impl<QTYPE, T_MMA>(sorted_act, down_w, tile_map, sorted_out,       \
						     p, down_scale, sh_mem, tgid, tid, sg);          \
}

DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(f32,     GGML_F32,     half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(f16,     GGML_F16,     half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(bf16,    GGML_BF16,    bfloat)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_0,    GGML_Q4_0,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_1,    GGML_Q4_1,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_0,    GGML_Q5_0,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_1,    GGML_Q5_1,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q8_0,    GGML_Q8_0,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q4_k,    GGML_Q4_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q5_k,    GGML_Q5_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q6_k,    GGML_Q6_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq4_nl,  GGML_IQ4_NL,  half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(mxfp4,   GGML_MXFP4,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(nvfp4,   GGML_NVFP4,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq2_xxs, GGML_IQ2_XXS, half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq2_xs,  GGML_IQ2_XS,  half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq1_s,   GGML_IQ1_S,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq2_s,   GGML_IQ2_S,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq4_xs,  GGML_IQ4_XS,  half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(iq1_m,   GGML_IQ1_M,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(tq1_0,   GGML_TQ1_0,   half)
DEFINE_MOE_GROUPED_GGML_MMA_KERNELS(tq2_0,   GGML_TQ2_0,   half)

/*
 * moe_grouped_gate_up_situ_<type>_mma:
 *   Grid: (ceil(d_ff_exp / 64), tile_count, 1) from moe_group_tokens
 *   Fused [2 * d_ff_exp, d_model] gate/up experts with per-expert output scale
 *   gu_scale[exp_start + local_exp] and the Inkling 2 SiTU activation.
 */
template <uint QTYPE, typename T_MMA>
inline void moe_grouped_gate_up_situ_ggml_mma_impl(device const float                     *sorted_x,
						   device const uchar                     *gate_up_w,
						   device const float                     *gu_scale,
						   device const MetalMoeTileDesc          *tile_map,
						   device float                           *sorted_act,
						   constant MetalMoeGroupedGgmlSituParams &p,
						   device const float                     *w_scale,
						   threadgroup float                      *sh_mem,
						   uint2                                   tgid,
						   uint                                    tid,
						   uint                                    sg)
{
	const uint n0 = tgid.x * MMA_BN;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	threadgroup T_MMA *sh_A  = (threadgroup T_MMA *)sh_mem;
	threadgroup T_MMA *sh_Bg = sh_A + MMA_BM * MMA_LD;
	threadgroup T_MMA *sh_Bu = sh_Bg + MMA_BN * MMA_LD;
	const uint sg_m    = sg >> 1;
	const uint sg_n    = sg & 1u;
	const uint n_valid = min(MMA_BN, p.R - n0);
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device const uchar *Wg = gate_up_w + ulong(td.local_exp) * p.exp_stride +
				 ulong(n0) * ulong(p.row_bytes);
	device const uchar *Wu = Wg + p.up_base_offset;
	const float ws = (p.has_w_scale != 0u) ? w_scale[td.local_exp * p.w_scale_stride_elems] : 1.0f;
	const float es = gu_scale[p.exp_start + td.local_exp] * ws;

	simdgroup_float8x8 acc_g[2][4];
	simdgroup_float8x8 acc_u[2][4];
	metal_mma_zero_acc(acc_g);
	metal_mma_zero_acc(acc_u);
	for (uint k0 = 0u; k0 < p.K; k0 += MMA_BK) {
		metal_mma_load_a_tile<T_MMA>(sh_A, Xt, 0u, k0, td.m_len, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bg, Wg, p.row_bytes, n_valid, k0, p.K, tid);
		ggml_load_b_tile<QTYPE, T_MMA, MMA_LD>(sh_Bu, Wu, p.row_bytes, n_valid, k0, p.K, tid);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		metal_mma_kstep2<T_MMA>(sh_A, sh_Bg, sh_Bu, acc_g, acc_u, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	metal_mma_epilogue_situ_store(sh_mem, sorted_act + ulong(td.m_start) * ulong(p.R),
				      acc_g, acc_u, es, p.beta, p.linear_beta,
				      0u, n0, td.m_len, p.R, sg_m, sg_n, tid);
}

#define DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(SUFFIX, QTYPE, T_MMA)                                \
kernel void moe_grouped_gate_up_situ_##SUFFIX##_mma(                                                \
		device const float                     *sorted_x   [[buffer(0)]],                   \
		device const uchar                     *gate_up_w  [[buffer(1)]],                   \
		device const float                     *gu_scale   [[buffer(2)]],                   \
		device const MetalMoeTileDesc          *tile_map   [[buffer(3)]],                   \
		device float                           *sorted_act [[buffer(4)]],                   \
		constant MetalMoeGroupedGgmlSituParams &p          [[buffer(5)]],                   \
		device const float                     *w_scale    [[buffer(6)]],                   \
		uint2 tgid                                         [[threadgroup_position_in_grid]],\
		uint  tid                                          [[thread_index_in_threadgroup]], \
		uint  sg                                           [[simdgroup_index_in_threadgroup]]) \
{                                                                                                    \
	threadgroup float sh_mem[MMA_SMEM_GATE_UP_FLOATS];                                           \
	moe_grouped_gate_up_situ_ggml_mma_impl<QTYPE, T_MMA>(sorted_x, gate_up_w, gu_scale,          \
							     tile_map, sorted_act, p, w_scale,       \
							     sh_mem, tgid, tid, sg);                 \
}

DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(f32,     GGML_F32,     half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(f16,     GGML_F16,     half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(bf16,    GGML_BF16,    bfloat)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_0,    GGML_Q4_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_1,    GGML_Q4_1,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_0,    GGML_Q5_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_1,    GGML_Q5_1,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q8_0,    GGML_Q8_0,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q4_k,    GGML_Q4_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q5_k,    GGML_Q5_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q6_k,    GGML_Q6_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq4_nl,  GGML_IQ4_NL,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(mxfp4,   GGML_MXFP4,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(nvfp4,   GGML_NVFP4,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q2_k,    GGML_Q2_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(q3_k,    GGML_Q3_K,    half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq2_xxs, GGML_IQ2_XXS, half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq2_xs,  GGML_IQ2_XS,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq3_xxs, GGML_IQ3_XXS, half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq1_s,   GGML_IQ1_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq3_s,   GGML_IQ3_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq2_s,   GGML_IQ2_S,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq4_xs,  GGML_IQ4_XS,  half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(iq1_m,   GGML_IQ1_M,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(tq1_0,   GGML_TQ1_0,   half)
DEFINE_MOE_GROUPED_SITU_GGML_MMA_KERNEL(tq2_0,   GGML_TQ2_0,   half)

#endif /* CINDER_ENGINE_QUANT_GGML_MMA_METAL */
