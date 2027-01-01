/*
 * Cinder: kernels/hip/quant/quant_fitq_moe_grouped.hip
 *
 * Token-grouped FITQ HIP 7 64x64 WMMA MoE prefill and rotation kernels.
 */
#ifndef CINDER_QUANT_FITQ_MOE_GROUPED_HIP
#define CINDER_QUANT_FITQ_MOE_GROUPED_HIP

#include "hip/core/hip_common.hip"

/* 9. Token-grouped MoE prefill (uniform & mixed-code experts, WMMA 64x64)    */
/*    - fitq_rotate_in_grouped:               rotates sorted rows per tile    */
/*    - moe_grouped_gate_up_fitq_wmma:        64x64 WMMA raw gate & up        */
/*    - moe_grouped_gate_up_swiglu_epilogue_fitq: in-place rot_out + SwiGLU   */
/*    - moe_grouped_down_fitq_wmma:           64x64 WMMA raw down             */
/*    - fitq_rotate_out_grouped:              in-place rot_out for down       */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void fitq_rotate_in_grouped(
	const float      *sorted_x,
	const uint8_t    *W_exp,
	const uint32_t   *sign_in,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *X_rot,
	uint64_t          w_exp_stride,
	uint64_t          si_exp_stride,
	uint32_t          K,
	uint32_t          base_flags,
	uint32_t          is_mixed,
	uint32_t          out_elem_offset)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u || blockIdx.x >= td.m_len)
		return;

	const uint32_t tid = threadIdx.x;
	uint32_t       flags = base_flags;
	if (is_mixed != 0u) {
		const FitqHipExpertMeta *em = reinterpret_cast<const FitqHipExpertMeta *>(
			W_exp + static_cast<uint64_t>(td.local_exp) * w_exp_stride);
		flags = em->flags;
	}
	const uint32_t  rot_in = 1u << ((flags >> 6) & 0xFu);
	const uint32_t *si     = reinterpret_cast<const uint32_t *>(
		reinterpret_cast<const uint8_t *>(sign_in) + static_cast<uint64_t>(td.local_exp) * si_exp_stride);

	extern __shared__ float sh[];
	const uint32_t tg_size = blockDim.x;
	const uint32_t n_waves = tg_size >> 5;
	const uint32_t sg      = tid >> 5;
	const uint32_t lane    = tid & 31u;
	for (uint32_t row = blockIdx.x; row < td.m_len; row += gridDim.x) {
		const uint32_t m    = td.m_start + row;
		const float   *xrow = sorted_x + static_cast<uint64_t>(m) * K;
		float         *orow = X_rot + static_cast<uint64_t>(out_elem_offset) + static_cast<uint64_t>(m) * K;
		if (rot_in <= 1u) {
			for (uint32_t i = tid; i < K; i += tg_size)
				orow[i] = xrow[i];
			continue;
		}
		if (rot_in <= 128u) {
			const uint32_t n_chunks = (K + 127u) >> 7;
			for (uint32_t c = sg; c < n_chunks; c += n_waves)
				fitq_wave32_rot_in_chunk128(xrow, si, orow, c << 7, K, rot_in, 1u, lane);
			continue;
		}
		for (uint32_t b0 = 0u; b0 < K; b0 += rot_in) {
			fitq_lds_fwht_large_store(sh, xrow, si, orow, b0, rot_in, 1u, tid, tg_size);
			__syncthreads();
		}
	}
}

/* A8 = false stages FP16 activations (default); A8 = true uses per-32 INT8 activations (--fast-prefill). */
template <bool A8>
__device__ __forceinline__ void fitq_moe_grouped_gate_up_wmma_impl(
	const float      *X_rot,
	const uint8_t    *gate_w,
	const uint16_t   *gate_s,
	const uint8_t    *up_w,
	const uint16_t   *up_s,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *raw_gate,
	float            *raw_up,
	uint64_t          g_w_stride,
	uint64_t          g_s_stride,
	uint64_t          u_w_stride,
	uint64_t          u_s_stride,
	uint32_t          K,
	uint32_t          R,
	uint32_t          fused_gate_up,
	uint32_t          g_flags,
	uint32_t          g_w_row_bytes,
	uint32_t          g_w_words,
	float             g_unit_f32,
	uint32_t          u_flags,
	uint32_t          u_w_row_bytes,
	uint32_t          u_w_words,
	float             u_unit_f32,
	uint32_t          up_x_elem_offset)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	if (n0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const FitqHipExpertSlice g = fitq_resolve_expert(gate_w, g_w_stride, td.local_exp, g_flags,
							 g_w_row_bytes, g_w_words, g_unit_f32, K);
	const uint16_t *gs = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(gate_s) +
								static_cast<uint64_t>(td.local_exp) * g_s_stride);
	const FitqHipExpertSlice u = (fused_gate_up != 0u)
		? g
		: fitq_resolve_expert(up_w, u_w_stride, td.local_exp, u_flags,
				      u_w_row_bytes, u_w_words, u_unit_f32, K);
	const uint16_t *us = (fused_gate_up != 0u)
		? gs
		: reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(up_s) +
						     static_cast<uint64_t>(td.local_exp) * u_s_stride);

	const uint32_t ur0        = (fused_gate_up != 0u) ? (R + n0) : n0;
	const uint32_t u_row_lim  = (fused_gate_up != 0u) ? (2u * R) : R;
	const float   *Xg         = X_rot + static_cast<uint64_t>(td.m_start) * K;
	float         *dst_g      = raw_gate + static_cast<uint64_t>(td.m_start) * R;
	float         *dst_u      = raw_up + static_cast<uint64_t>(td.m_start) * R;

	const bool fuse_swiglu = (up_x_elem_offset == 0u) &&
				 ((g_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 ((u_flags & FITQ_FLAG_MIXED_EXP) == 0u) &&
				 (g.rot_out <= 1u) && (u.rot_out <= 1u);

#if CINDER_HAS_NATIVE_I8_WMMA
	if constexpr (A8) {
		__shared__ int8_t sh_A[WMMA_BM * WMMA_I8_LDS] __attribute__((aligned(16)));
		__shared__ int8_t sh_Bg[WMMA_BN * WMMA_I8_LDS] __attribute__((aligned(16)));
		__shared__ int8_t sh_Bu[WMMA_BN * WMMA_I8_LDS] __attribute__((aligned(16)));
		__shared__ float  sh_a_sc[WMMA_BM] __attribute__((aligned(16)));
		__shared__ float  sh_a_sum[WMMA_BM] __attribute__((aligned(16)));

		const bool  g_has_c = (g.kind == FITQ_KIND_PACKED || g.kind == FITQ_KIND_PACKEDROW);
		const bool  u_has_c = (u.kind == FITQ_KIND_PACKED || u.kind == FITQ_KIND_PACKEDROW);
		const float g_dc    = g_has_c ? (128.0f - fitq_centre_f32(g.code)) : 0.0f;
		const float u_dc    = u_has_c ? (128.0f - fitq_centre_f32(u.code)) : 0.0f;
		const float g_eu    = g_has_c ? g.unit_f32 : 1.0f;
		const float u_eu    = u_has_c ? u.unit_f32 : 1.0f;

		auto load_g = [&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_i8(sh_B, g.w, n0, R, k0, K,
						 g.row_bytes, g.kind, g.code, g.w_words, tid);
		};
		auto load_u = [&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_i8(sh_B, u.w, ur0, u_row_lim, k0, K,
						 u.row_bytes, u.kind, u.code, u.w_words, tid);
		};

		if (fuse_swiglu) {
			hip_wmma_gemm2_block_i8_lds(
				sh_A, sh_Bg, sh_Bu, sh_a_sc, sh_a_sum,
				Xg, td.m_len, K, g_has_c || u_has_c,
				load_g, load_u,
				[&](const f32x8 (&cg)[2][2], const f32x8 (&cu)[2][2], const float *a_sum,
				    uint32_t wave, uint32_t lane) {
					const uint32_t wm = wave >> 1;
					const uint32_t wn = wave & 1u;
					const bool g_centre = (a_sum != nullptr) && (g_dc != 0.0f);
					const bool u_centre = (a_sum != nullptr) && (u_dc != 0.0f);
#pragma unroll
					for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
						for (uint32_t fj = 0u; fj < 2u; fj++) {
							const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane);
							if (col >= R)
								continue;
							const uint32_t ucol = (fused_gate_up != 0u) ? (R + col) : col;
							const float gsc = g_eu * f16_bits_to_f32(gs[col]);
							const float usc = u_eu * f16_bits_to_f32(us[ucol]);
#pragma unroll
							for (uint32_t e = 0u; e < 8u; e++) {
								const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
								if (row < td.m_len) {
									const float gv = (g_centre ? fmaf(a_sum[row], g_dc, cg[fi][fj][e])
												   : cg[fi][fj][e]) * gsc;
									const float uv = (u_centre ? fmaf(a_sum[row], u_dc, cu[fi][fj][e])
												   : cu[fi][fj][e]) * usc;
									dst_g[static_cast<uint64_t>(row) * R + col] = silu_f32(gv) * uv;
								}
							}
						}
					}
				});
			return;
		}
		if (up_x_elem_offset == 0u) {
			hip_wmma_gemm2_block_i8_lds(
				sh_A, sh_Bg, sh_Bu, sh_a_sc, sh_a_sum,
				Xg, td.m_len, K, g_has_c || u_has_c,
				load_g, load_u,
				[&](const f32x8 (&cg)[2][2], const f32x8 (&cu)[2][2], const float *a_sum,
				    uint32_t wave, uint32_t lane) {
					fitq_wmma_epilogue_store_i8(dst_g, R, gs, nullptr, 0u, g_eu, g_dc,
								    cg, a_sum, td.m_len, n0, R, wave, lane);
					const uint16_t *us_off = (fused_gate_up != 0u) ? (us + R) : us;
					fitq_wmma_epilogue_store_i8(dst_u, R, us_off, nullptr, 0u, u_eu, u_dc,
								    cu, a_sum, td.m_len, n0, R, wave, lane);
				});
			return;
		}

		/* Separate gate / up rotations: two passes over the kernel-scope LDS (sh_Bu stays unused). */
		const float *Xu = X_rot + static_cast<uint64_t>(up_x_elem_offset) + static_cast<uint64_t>(td.m_start) * K;
		hip_wmma_gemm_block_i8_lds(
			sh_A, sh_Bg, sh_a_sc, sh_a_sum,
			Xg, td.m_len, K, g_has_c, load_g,
			[&](const f32x8 (&cg)[2][2], const float *a_sum, uint32_t wave, uint32_t lane) {
				fitq_wmma_epilogue_store_i8(dst_g, R, gs, nullptr, 0u, g_eu, g_dc,
							    cg, a_sum, td.m_len, n0, R, wave, lane);
			});
		__syncthreads(); /* every wave has read sh_a_sum in the gate epilogue before the up pass reuses the arrays */
		const uint16_t *us_off = (fused_gate_up != 0u) ? (us + R) : us;
		hip_wmma_gemm_block_i8_lds(
			sh_A, sh_Bg, sh_a_sc, sh_a_sum,
			Xu, td.m_len, K, u_has_c, load_u,
			[&](const f32x8 (&cu)[2][2], const float *a_sum, uint32_t wave, uint32_t lane) {
				fitq_wmma_epilogue_store_i8(dst_u, R, us_off, nullptr, 0u, u_eu, u_dc,
							    cu, a_sum, td.m_len, n0, R, wave, lane);
			});
	} else
#endif
	{
		__shared__ gpu_f16 sh_A[WMMA_BM * WMMA_LDS] __attribute__((aligned(16)));
		__shared__ gpu_f16 sh_Bg[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
		__shared__ gpu_f16 sh_Bu[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));

		auto load_g = [&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_f16(sh_B, g.w, gs, n0, R, k0, K,
						  g.row_bytes, g.kind, g.code, g.unit_f32, g.w_words, tid);
		};
		auto load_u = [&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_f16(sh_B, u.w, us, ur0, u_row_lim, k0, K,
						  u.row_bytes, u.kind, u.code, u.unit_f32, u.w_words, tid);
		};

		if (fuse_swiglu) {
			hip_wmma_gemm2_swiglu_block_lds<gpu_f16>(
				sh_A, sh_Bg, sh_Bu, Xg, td.m_len, K, dst_g, R, n0, R, load_g, load_u);
			return;
		}
		if (up_x_elem_offset == 0u) {
			hip_wmma_gemm2_dual_block_lds<gpu_f16>(
				sh_A, sh_Bg, sh_Bu, Xg, td.m_len, K, dst_g, dst_u, R, n0, R, load_g, load_u);
			return;
		}

		const float *Xu = X_rot + static_cast<uint64_t>(up_x_elem_offset) + static_cast<uint64_t>(td.m_start) * K;
		hip_wmma_gemm_block_lds<gpu_f16>(
			sh_A, sh_Bg, Xg, td.m_len, K, dst_g, R, nullptr, 0u, n0, R, load_g);
		__syncthreads();
		hip_wmma_gemm_block_lds<gpu_f16>(
			sh_A, sh_Bu, Xu, td.m_len, K, dst_u, R, nullptr, 0u, n0, R, load_u);
	}
}

#define FITQ_DEFINE_MOE_GROUPED_GATE_UP_WMMA(NAME, A8)                                                        \
extern "C" __global__ __launch_bounds__(128) void NAME(                                                       \
	const float *X_rot, const uint8_t *gate_w, const uint16_t *gate_s, const uint8_t *up_w,               \
	const uint16_t *up_s, const HipMoeTile *tile_map, const uint32_t *tile_count, float *raw_gate,        \
	float *raw_up, uint64_t g_w_stride, uint64_t g_s_stride, uint64_t u_w_stride, uint64_t u_s_stride,    \
	uint32_t K, uint32_t R, uint32_t fused_gate_up, uint32_t g_flags, uint32_t g_w_row_bytes,             \
	uint32_t g_w_words, float g_unit_f32, uint32_t u_flags, uint32_t u_w_row_bytes,                       \
	uint32_t u_w_words, float u_unit_f32, uint32_t up_x_elem_offset)                                      \
{                                                                                                             \
	fitq_moe_grouped_gate_up_wmma_impl<A8>(X_rot, gate_w, gate_s, up_w, up_s, tile_map, tile_count,       \
					       raw_gate, raw_up, g_w_stride, g_s_stride, u_w_stride,          \
					       u_s_stride, K, R, fused_gate_up, g_flags, g_w_row_bytes,       \
					       g_w_words, g_unit_f32, u_flags, u_w_row_bytes, u_w_words,      \
					       u_unit_f32, up_x_elem_offset);                                 \
}

FITQ_DEFINE_MOE_GROUPED_GATE_UP_WMMA(moe_grouped_gate_up_fitq_wmma, false)
#if CINDER_HAS_NATIVE_I8_WMMA
FITQ_DEFINE_MOE_GROUPED_GATE_UP_WMMA(moe_grouped_gate_up_fitq_wmma_a8, true)
#endif
#undef FITQ_DEFINE_MOE_GROUPED_GATE_UP_WMMA

extern "C" __global__ __launch_bounds__(128) void moe_grouped_gate_up_swiglu_epilogue_fitq(
	float            *sorted_act,
	const float      *raw_up,
	const uint8_t    *gate_w,
	const uint32_t   *gate_so,
	const uint8_t    *up_w,
	const uint32_t   *up_so,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	uint64_t          g_w_stride,
	uint64_t          g_so_stride,
	uint64_t          u_w_stride,
	uint64_t          u_so_stride,
	uint32_t          R,
	uint32_t          fused_gate_up,
	uint32_t          g_flags,
	uint32_t          u_flags)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const uint32_t  tid = threadIdx.x;
	const uint32_t  gro = fitq_expert_rot_out(gate_w, g_w_stride, td.local_exp, g_flags);
	const uint32_t *gso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(gate_so) +
								 static_cast<uint64_t>(td.local_exp) * g_so_stride);
	const uint32_t  uro = (fused_gate_up != 0u) ? gro
						    : fitq_expert_rot_out(up_w, u_w_stride, td.local_exp, u_flags);
	const uint32_t *uso = (fused_gate_up != 0u)
		? gso
		: reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(up_so) +
						     static_cast<uint64_t>(td.local_exp) * u_so_stride);

	const uint32_t u_sign_base  = (fused_gate_up != 0u) ? (R + b0) : b0;
	const uint32_t u_total_rows = (fused_gate_up != 0u) ? (2u * R) : R;
	const uint32_t sg           = tid >> 5;
	const uint32_t lane         = tid & 31u;

	for (uint32_t row = sg; row < td.m_len; row += 4u) {
		const uint64_t row_off = static_cast<uint64_t>(td.m_start + row) * R;
		float          vg[4], vu[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			vg[i] = (r < R) ? sorted_act[row_off + r] : 0.0f;
			vu[i] = (r < R) ? raw_up[row_off + r] : 0.0f;
		}
		fitq_wave32_rot_out_128(vg, gso, b0, R, gro, lane);
		fitq_wave32_rot_out_128(vu, uso, u_sign_base, u_total_rows, uro, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			if (r < R)
				sorted_act[row_off + r] = silu_f32(vg[i]) * vu[i];
		}
	}
}

template <bool A8>
__device__ __forceinline__ void fitq_moe_grouped_down_wmma_impl(
	const float      *act_rot,
	const uint8_t    *down_w,
	const uint16_t   *down_s,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_out,
	uint64_t          w_stride,
	uint64_t          s_stride,
	uint32_t          K,
	uint32_t          R,
	uint32_t          flags,
	uint32_t          w_row_bytes,
	uint32_t          w_words,
	float             unit_f32)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	if (n0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const FitqHipExpertSlice d = fitq_resolve_expert(down_w, w_stride, td.local_exp, flags,
							 w_row_bytes, w_words, unit_f32, K);
	const uint16_t *ds = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(down_s) +
								static_cast<uint64_t>(td.local_exp) * s_stride);

#if CINDER_HAS_NATIVE_I8_WMMA
	if constexpr (A8) {
		const bool  d_has_c = (d.kind == FITQ_KIND_PACKED || d.kind == FITQ_KIND_PACKEDROW);
		const float d_dc    = d_has_c ? (128.0f - fitq_centre_f32(d.code)) : 0.0f;
		const float d_eu    = d_has_c ? d.unit_f32 : 1.0f;
		hip_wmma_gemm_block_i8(
			act_rot + static_cast<uint64_t>(td.m_start) * K,
			td.m_len, K, d_has_c,
			[&](int8_t *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_i8(sh_B, d.w, n0, R, k0, K,
							 d.row_bytes, d.kind, d.code, d.w_words, tid);
			},
			[&](const f32x8 (&c)[2][2], const float *a_sum, uint32_t wave, uint32_t lane) {
				fitq_wmma_epilogue_store_i8(
					sorted_out + static_cast<uint64_t>(td.m_start) * R, R, ds,
					nullptr, 0u, d_eu, d_dc, c, a_sum, td.m_len, n0, R, wave, lane);
			});
	} else
#endif
	{
		hip_wmma_gemm_block<gpu_f16>(
			act_rot + static_cast<uint64_t>(td.m_start) * K,
			td.m_len, K,
			sorted_out + static_cast<uint64_t>(td.m_start) * R, R,
			nullptr, 0u, n0, R,
			[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
				fitq_wmma_load_b_tile_f16(sh_B, d.w, ds, n0, R, k0, K,
							  d.row_bytes, d.kind, d.code, d.unit_f32, d.w_words, tid);
			});
	}
}

#define FITQ_DEFINE_MOE_GROUPED_DOWN_WMMA(NAME, A8)                                                           \
extern "C" __global__ __launch_bounds__(128) void NAME(                                                       \
	const float *act_rot, const uint8_t *down_w, const uint16_t *down_s, const HipMoeTile *tile_map,      \
	const uint32_t *tile_count, float *sorted_out, uint64_t w_stride, uint64_t s_stride, uint32_t K,      \
	uint32_t R, uint32_t flags, uint32_t w_row_bytes, uint32_t w_words, float unit_f32)                   \
{                                                                                                             \
	fitq_moe_grouped_down_wmma_impl<A8>(act_rot, down_w, down_s, tile_map, tile_count, sorted_out,        \
					    w_stride, s_stride, K, R, flags, w_row_bytes, w_words,            \
					    unit_f32);                                                        \
}

FITQ_DEFINE_MOE_GROUPED_DOWN_WMMA(moe_grouped_down_fitq_wmma, false)
#if CINDER_HAS_NATIVE_I8_WMMA
FITQ_DEFINE_MOE_GROUPED_DOWN_WMMA(moe_grouped_down_fitq_wmma_a8, true)
#endif
#undef FITQ_DEFINE_MOE_GROUPED_DOWN_WMMA

/*
 * L3-pinned deterministic fixed-point int32/int64 device-local atomic FITQ MoE down projection
 * (for unrotated down weights where rot_out <= 1). Accumulates weighted outputs directly into
 * hipMalloc GDDR6/L3 acc_vram[tok, col] via __HIP_MEMORY_SCOPE_AGENT. FP16 activations only: the
 * accumulating path needs n_tokens <= 32, below the --fast-prefill threshold, so there is no `_a8` variant.
 */
extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_fitq_wmma_acc_i32(
	const float *act_rot, const uint8_t *down_w, const uint16_t *down_s, const HipMoeTile *tile_map,
	const uint32_t *tile_count, const uint32_t *sorted_tok_idx, const float *sorted_weights,
	int32_t *acc_vram, HipMoeOvfEntry *ovf_log, uint32_t *ovf_count, uint64_t w_stride,
	uint64_t s_stride, uint32_t K, uint32_t R, uint32_t top_k, uint32_t flags, uint32_t w_row_bytes,
	uint32_t w_words, float unit_f32)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	if (n0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const FitqHipExpertSlice d = fitq_resolve_expert(down_w, w_stride, td.local_exp, flags,
							 w_row_bytes, w_words, unit_f32, K);
	const uint16_t *ds = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(down_s) +
								static_cast<uint64_t>(td.local_exp) * s_stride);

	const float fast_lim = hip_moe_fast_lim(top_k);
	hip_wmma_gemm_block_epi<gpu_f16>(
		act_rot + static_cast<uint64_t>(td.m_start) * K,
		td.m_len, K,
		[&](gpu_f16 *sh_B, uint32_t k0, uint32_t tid) {
			fitq_wmma_load_b_tile_f16(sh_B, d.w, ds, n0, R, k0, K,
						  d.row_bytes, d.kind, d.code, d.unit_f32, d.w_words, tid);
		},
		[&](const f32x8 (&c)[2][2], uint32_t wave, uint32_t lane) {
			const uint32_t wm = wave >> 1;
			const uint32_t wn = wave & 1u;
#pragma unroll
			for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
				for (uint32_t fj = 0u; fj < 2u; fj++) {
#pragma unroll
					for (uint32_t e = 0u; e < 8u; e++) {
						const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane, e);
						const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
						if (col < R && row < td.m_len) {
							const uint32_t s   = td.m_start + row;
							const uint32_t tok = sorted_tok_idx[s];
							const float    wt  = sorted_weights[s];
							hip_moe_acc_add_i32_agent(acc_vram, ovf_log, ovf_count,
										  tok * R + col, c[fi][fj][e] * wt, fast_lim);
						}
					}
				}
			}
		});
}

extern "C" __global__ __launch_bounds__(128) void fitq_rotate_out_grouped(
	float            *sorted_out,
	const uint8_t    *down_w,
	const uint32_t   *down_so,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	uint64_t          w_stride,
	uint64_t          so_stride,
	uint32_t          R,
	uint32_t          flags)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const uint32_t b0 = blockIdx.x * 128u;
	if (b0 >= R)
		return;
	const HipMoeTile td = tile_map[blockIdx.y];
	if (td.m_len == 0u)
		return;

	const uint32_t tid = threadIdx.x;
	const uint32_t dro = fitq_expert_rot_out(down_w, w_stride, td.local_exp, flags);
	if (dro <= 1u)
		return;
	const uint32_t *dso = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(down_so) +
								 static_cast<uint64_t>(td.local_exp) * so_stride);

	const uint32_t sg   = tid >> 5;
	const uint32_t lane = tid & 31u;
	for (uint32_t row = sg; row < td.m_len; row += 4u) {
		const uint64_t row_off = static_cast<uint64_t>(td.m_start + row) * R;
		float          v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			v[i] = (r < R) ? sorted_out[row_off + r] : 0.0f;
		}
		fitq_wave32_rot_out_128(v, dso, b0, R, dro, lane);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t r = b0 + (lane << 2) + i;
			if (r < R)
				sorted_out[row_off + r] = v[i];
		}
	}
}

#endif /* CINDER_QUANT_FITQ_MOE_GROUPED_HIP */
