/*
 * Cinder: engine/kernels/cuda_wmma.cuh
 *
 * Ampere (sm_86, Warp32) Tensor Core primitive backend for hip_wmma.hip,
 * included solely by hip_wmma.hip under #ifdef __CUDACC__.
 *
 * Preserves the exact 16x16x16 WMMA tile abstraction used across all callers:
 *   D[16x16] += A[16x16] * B[16x16]^T   (row-major A and B in shared memory)
 * executed via two mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32
 * instructions (n = 0..7 -> c[0..3], n = 8..15 -> c[4..7]) fed by
 * ldmatrix.sync.aligned.m8n8.x4.shared.b16.
 *
 * Ampere m16n8k16 C/D accumulator mapping (groupID = lane >> 2, tid = lane & 3):
 *   e in 0..7:
 *     wmma_c_row(lane, e) = groupID + ((e & 2) ? 8 : 0)
 *     wmma_c_col(lane, e) = ((e >= 4) ? 8 : 0) + 2 * tid + (e & 1)
 */
#ifndef CINDER_CUDA_WMMA_CUH
#define CINDER_CUDA_WMMA_CUH

struct f32x8 {
	float v[8];

	__device__ __forceinline__ float &operator[](int i)
	{
		return v[i];
	}

	__device__ __forceinline__ float operator[](int i) const
	{
		return v[i];
	}
};

struct f16x8 {
	uint32_t r[4];
};

struct bf16x8 {
	uint32_t r[4];
};

/*
 * Load A[row_base .. row_base + 16) x [k_base .. k_base + 16) from row-major shared memory
 * (stride `ld`, 16-byte aligned rows) into m16n8k16 A operand registers {a0, a1, a2, a3}:
 *   lanes  0.. 7: rows  0.. 7, cols 0.. 7  -> r[0]
 *   lanes  8..15: rows  8..15, cols 0.. 7  -> r[1]
 *   lanes 16..23: rows  0.. 7, cols 8..15  -> r[2]
 *   lanes 24..31: rows  8..15, cols 8..15  -> r[3]
 */
template <typename V, typename T>
__device__ __forceinline__ V wmma_load_a_16x16(const T *sh,
					       uint32_t ld,
					       uint32_t row_base,
					       uint32_t k_base,
					       uint32_t lane)
{
	static_assert(sizeof(T) == 2u, "wmma_load_a_16x16 requires 16-bit elements");
	const uint32_t r_off = row_base + (((lane >> 3) & 1u) << 3) + (lane & 7u);
	const uint32_t k_off = k_base + ((lane >> 4) << 3);
	const uint32_t smem  = static_cast<uint32_t>(
		__cvta_generic_to_shared(sh + static_cast<size_t>(r_off) * ld + k_off));
	V out;
	asm volatile(
		"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
		: "=r"(out.r[0]), "=r"(out.r[1]), "=r"(out.r[2]), "=r"(out.r[3])
		: "r"(smem));
	return out;
}

/*
 * Load B[row_base .. row_base + 16) x [k_base .. k_base + 16) from row-major shared memory
 * (representing B^T in mma.sync .col layout, stride `ld`, 16-byte aligned rows):
 *   lanes  0.. 7: n  0.. 7, k 0.. 7 -> r[0]  (step 0, b0)
 *   lanes  8..15: n  0.. 7, k 8..15 -> r[1]  (step 0, b1)
 *   lanes 16..23: n  8..15, k 0.. 7 -> r[2]  (step 1, b0)
 *   lanes 24..31: n  8..15, k 8..15 -> r[3]  (step 1, b1)
 */
template <typename V, typename T>
__device__ __forceinline__ V wmma_load_b_16x16(const T *sh,
					       uint32_t ld,
					       uint32_t row_base,
					       uint32_t k_base,
					       uint32_t lane)
{
	static_assert(sizeof(T) == 2u, "wmma_load_b_16x16 requires 16-bit elements");
	const uint32_t n_off = row_base + ((lane >> 4) << 3) + (lane & 7u);
	const uint32_t k_off = k_base + (((lane >> 3) & 1u) << 3);
	const uint32_t smem  = static_cast<uint32_t>(
		__cvta_generic_to_shared(sh + static_cast<size_t>(n_off) * ld + k_off));
	V out;
	asm volatile(
		"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
		: "=r"(out.r[0]), "=r"(out.r[1]), "=r"(out.r[2]), "=r"(out.r[3])
		: "r"(smem));
	return out;
}

__device__ __forceinline__ uint32_t wmma_c_col(uint32_t lane, uint32_t e)
{
	const uint32_t tid = lane & 3u;
	return ((e >= 4u) ? 8u : 0u) + (tid << 1) + (e & 1u);
}

__device__ __forceinline__ uint32_t wmma_c_row(uint32_t lane, uint32_t e)
{
	const uint32_t group_id = lane >> 2;
	return group_id + (((e & 2u) != 0u) ? 8u : 0u);
}

__device__ __forceinline__ f32x8 wmma_step_f16(const f16x8 &a, const f16x8 &b, const f32x8 &c)
{
	f32x8 d;
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
		"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
		: "=f"(d.v[0]), "=f"(d.v[1]), "=f"(d.v[2]), "=f"(d.v[3])
		: "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
		  "r"(b.r[0]), "r"(b.r[1]),
		  "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]));
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
		"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
		: "=f"(d.v[4]), "=f"(d.v[5]), "=f"(d.v[6]), "=f"(d.v[7])
		: "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
		  "r"(b.r[2]), "r"(b.r[3]),
		  "f"(c.v[4]), "f"(c.v[5]), "f"(c.v[6]), "f"(c.v[7]));
	return d;
}

__device__ __forceinline__ f32x8 wmma_step_bf16(const bf16x8 &a, const bf16x8 &b, const f32x8 &c)
{
	f32x8 d;
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
		"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
		: "=f"(d.v[0]), "=f"(d.v[1]), "=f"(d.v[2]), "=f"(d.v[3])
		: "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
		  "r"(b.r[0]), "r"(b.r[1]),
		  "f"(c.v[0]), "f"(c.v[1]), "f"(c.v[2]), "f"(c.v[3]));
	asm volatile(
		"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
		"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
		: "=f"(d.v[4]), "=f"(d.v[5]), "=f"(d.v[6]), "=f"(d.v[7])
		: "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]),
		  "r"(b.r[2]), "r"(b.r[3]),
		  "f"(c.v[4]), "f"(c.v[5]), "f"(c.v[6]), "f"(c.v[7]));
	return d;
}

/*
 * Online softmax across one 16 x 16 score fragment `sv` on Ampere's 4-lane-per-row layout:
 * each lane holds 4 columns for row `group_id` (e in {0, 1, 4, 5}) and 4 columns for row
 * `group_id + 8` (e in {2, 3, 6, 7}), shared across the 4 lanes `tid = lane & 3` (xor 2, 1).
 * Keeps m_reg / l_reg identical across the 4 elements of each row, rescales o[0..n_dt) in
 * registers, and scatters P[16 x 16] into sh_P_wave[row * p_ld + col].
 */
template <uint32_t MAX_DT>
__device__ __forceinline__ void wmma_flash_softmax_16x16(const f32x8 &sv,
							 float (&m_reg)[8],
							 float (&l_reg)[8],
							 f32x8 (&o)[MAX_DT],
							 uint32_t     n_dt,
							 gpu_f16     *sh_P_wave,
							 uint32_t     p_ld,
							 uint32_t     lane)
{
	const uint32_t group_id = lane >> 2;
	const uint32_t tid2     = (lane & 3u) << 1;

#pragma unroll
	for (uint32_t rh = 0u; rh < 2u; rh++) {
		const uint32_t e0  = rh * 2u;
		const uint32_t e1  = e0 + 1u;
		const uint32_t e4  = e0 + 4u;
		const uint32_t e5  = e0 + 5u;
		const uint32_t row = group_id + rh * 8u;

		float m_blk = fmaxf(fmaxf(sv[e0], sv[e1]), fmaxf(sv[e4], sv[e5]));
		m_blk       = fmaxf(m_blk, gpu_shfl_xor(m_blk, 2));
		m_blk       = fmaxf(m_blk, gpu_shfl_xor(m_blk, 1));

		const float m_old = m_reg[e0];
		const float l_old = l_reg[e0];
		const float m_new = fmaxf(m_old, m_blk);
		const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;

		const float p0 = (sv[e0] > -1e30f) ? expf(sv[e0] - m_new) : 0.0f;
		const float p1 = (sv[e1] > -1e30f) ? expf(sv[e1] - m_new) : 0.0f;
		const float p4 = (sv[e4] > -1e30f) ? expf(sv[e4] - m_new) : 0.0f;
		const float p5 = (sv[e5] > -1e30f) ? expf(sv[e5] - m_new) : 0.0f;

		float l_blk = (p0 + p1) + (p4 + p5);
		l_blk += gpu_shfl_xor(l_blk, 2);
		l_blk += gpu_shfl_xor(l_blk, 1);

		const float l_new = l_old * alpha + l_blk;
		m_reg[e0] = m_new;
		m_reg[e1] = m_new;
		m_reg[e4] = m_new;
		m_reg[e5] = m_new;
		l_reg[e0] = l_new;
		l_reg[e1] = l_new;
		l_reg[e4] = l_new;
		l_reg[e5] = l_new;

#pragma unroll
		for (uint32_t dt = 0u; dt < MAX_DT; dt++) {
			if (dt < n_dt) {
				o[dt][e0] *= alpha;
				o[dt][e1] *= alpha;
				o[dt][e4] *= alpha;
				o[dt][e5] *= alpha;
			}
		}

		gpu_f16 *prow        = sh_P_wave + row * p_ld;
		prow[tid2]           = gpu_f16_from_f32(p0);
		prow[tid2 + 1u]      = gpu_f16_from_f32(p1);
		prow[8u + tid2]      = gpu_f16_from_f32(p4);
		prow[8u + tid2 + 1u] = gpu_f16_from_f32(p5);
	}
}

#endif /* CINDER_CUDA_WMMA_CUH */
