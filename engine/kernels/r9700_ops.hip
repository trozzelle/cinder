/*
 * Cinder Stage 2b.1: engine/kernels/r9700_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 device kernels
 * matching the exact numerical contract of CpuRefBackend and MetalBackend:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - GGML types: F32 (0), F16 (1), Q8_0 (8), Q4_K (12), Q6_K (14), BF16 (30)
 *
 * Compiled offline to HSACO:
 *   scripts/cinder-hipcc.sh --genco --offload-arch=gfx1201 -O3 \
 *       engine/kernels/r9700_ops.hip -o build/engine/r9700_ops.hsaco
 *
 * Hardware invariants:
 *   - Wave32 reductions exclusively via __shfl_down / __shfl (width 32).
 *   - Zero system-scope PCIe atomics on host-mapped TB5 memory.
 *   - All kernels are extern "C" with plain scalar/pointer arguments for
 *     portable hipModuleGetFunction / hipModuleLaunchKernel ABI.
 */

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

/* -------------------------------------------------------------------------- */
/* GGML type constants & device math / bit-exact conversion helpers           */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t GGML_F32  = 0u;
static constexpr uint32_t GGML_F16  = 1u;
static constexpr uint32_t GGML_Q8_0 = 8u;
static constexpr uint32_t GGML_Q4_K = 12u;
static constexpr uint32_t GGML_Q5_K = 13u;
static constexpr uint32_t GGML_Q6_K = 14u;
static constexpr uint32_t GGML_BF16 = 30u;

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits)
{
	return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v)
{
	return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float read_f16_le(const uint8_t *p)
{
	const uint16_t bits = static_cast<uint16_t>(p[0]) |
			      static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
	return f16_bits_to_f32(bits);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits)
{
	return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ void get_scale_min_k4(uint32_t j,
						 const uint8_t *q,
						 uint8_t &d,
						 uint8_t &m)
{
	if (j < 4u) {
		d = static_cast<uint8_t>(q[j] & 63u);
		m = static_cast<uint8_t>(q[j + 4u] & 63u);
	} else {
		d = static_cast<uint8_t>((q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4));
		m = static_cast<uint8_t>((q[j + 4u] >> 4) | ((q[j] >> 6) << 4));
	}
}

__device__ __forceinline__ float silu_f32(float x)
{
	return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x)
{
	if (x > 20.0f)
		return x;
	if (x < -20.0f)
		return expf(x);
	return logf(1.0f + expf(x));
}

/* Wave32 reduction: valid in lane 0 */
__device__ __forceinline__ float wave32_sum(float v)
{
	v += __shfl_down(v, 16, 32);
	v += __shfl_down(v,  8, 32);
	v += __shfl_down(v,  4, 32);
	v += __shfl_down(v,  2, 32);
	v += __shfl_down(v,  1, 32);
	return v;
}

/* Wave32 reduction broadcast to all 32 lanes (matches Metal simd_sum) */
__device__ __forceinline__ float wave32_sum_all(float v)
{
	v = wave32_sum(v);
	return __shfl(v, 0, 32);
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize token_embd rows into FP32 [n_tokens, d_model]  */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) (8 wave32 warps)             */
/*    If single_tok_id >= 0 (decode fast path), avoids host->device id copy.  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void embed_lookup(const uint8_t *emb_w,
					const int32_t *token_ids,
					float         *out,
					uint32_t       n_tokens,
					uint32_t       d_model,
					uint32_t       row_bytes,
					uint32_t       ggml_type,
					int32_t        single_tok_id)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_tokens)
		return;

	const uint32_t tok = (single_tok_id >= 0)
			     ? static_cast<uint32_t>(single_tok_id)
			     : static_cast<uint32_t>(token_ids[tgid]);
	const uint8_t *row = emb_w + static_cast<uint64_t>(tok) * static_cast<uint64_t>(row_bytes);
	float *dst = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(d_model);

	switch (ggml_type) {
	case GGML_F32: {
		const float *src = reinterpret_cast<const float *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = src[i];
		return;
	}
	case GGML_F16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = f16_bits_to_f32(src[i]);
		return;
	}
	case GGML_BF16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = bf16_bits_to_f32(src[i]);
		return;
	}
	case GGML_Q8_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 34ull;
			const float sc = read_f16_le(blk);
			const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
			dst[b * 32u + lane] = sc * static_cast<float>(q);
		}
		return;
	}
	case GGML_Q4_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 144ull;
			const float sc = read_f16_le(blk);
			const float dm = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q = qs[j * 32u + lane];
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q & 0x0Fu) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q >> 4)    - min2;
		}
		return;
	}
	case GGML_Q5_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk    = row + static_cast<uint64_t>(b) * 176ull;
			const float sc        = read_f16_le(blk);
			const float dm        = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q   = qs[j * 32u + lane];
			const uint8_t qhb = qh[lane];
			const uint8_t u1  = static_cast<uint8_t>(1u << (2u * j));
			const uint8_t u2  = static_cast<uint8_t>(2u << (2u * j));
			const uint32_t q1 = static_cast<uint32_t>(q & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(q >> 4)    + ((qhb & u2) ? 16u : 0u);
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q1) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q2) - min2;
		}
		return;
	}
	case GGML_Q6_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_halves = nb * 2u;
		const uint32_t is = lane >> 4;
		for (uint32_t hn = warp; hn < total_halves; hn += n_warps) {
			const uint32_t b = hn >> 1;
			const uint32_t n = hn & 1u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 210ull;
			const uint8_t *qlp = blk + n * 64u;
			const uint8_t *qhp = blk + 128u + n * 32u;
			const int8_t  *scp = reinterpret_cast<const int8_t *>(blk + 192u + n * 8u);
			const float sc = read_f16_le(blk + 208u);

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const uint32_t base = b * 256u + n * 128u;
			dst[base + lane +  0u] = sc * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			dst[base + lane + 32u] = sc * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			dst[base + lane + 64u] = sc * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			dst[base + lane + 96u] = sc * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
		}
		return;
	}
	default:
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1), Block: (128 or 256, 1, 1) (4 or 8 wave32 warps)   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void rmsnorm(const float *x,
				   const float *w,
				   float       *out,
				   uint32_t     n_rows,
				   uint32_t     dim,
				   float        eps,
				   uint32_t     x_elem_offset)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_rows)
		return;

	const float *xr = x + static_cast<uint64_t>(x_elem_offset) +
			  static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);
	float *yr = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(dim);

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += tg_size) {
		const float v = xr[i];
		ss += v * v;
	}

	ss = wave32_sum(ss);
	__shared__ float sh_sum[32];
	if (lane == 0u)
		sh_sum[warp] = ss;
	__syncthreads();

	if (warp == 0u) {
		float val = (lane < n_warps) ? sh_sum[lane] : 0.0f;
		val = wave32_sum(val);
		if (lane == 0u)
			sh_sum[0] = rsqrtf(val / static_cast<float>(dim) + eps);
	}
	__syncthreads();

	const float inv = sh_sum[0];
	for (uint32_t i = tid; i < dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* 3. Specialized quantized matrix multiplication kernels                     */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 8), 1), Block: (128, 1, 1)          */
/*    Loads & dequantizes each weight block ONCE across up to 8 tokens!       */
/* -------------------------------------------------------------------------- */

static constexpr uint32_t MATMUL_TILE_T = 8u;

extern "C" __global__ void matmul_f32(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float *xbase = X + static_cast<uint64_t>(t0) * K64;
	const float *wr = reinterpret_cast<const float *>(
		W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes));

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint32_t i = lane; i < K; i += 32u)
			sum += xbase[i] * wr[i];
		float total = wave32_sum(sum);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = wr[i];
		for (uint32_t ti = 0u; ti < nt; ti++)
			sum[ti] += xbase[static_cast<uint64_t>(ti) * K64 + i] * wv;
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
	for (uint32_t ti = 0u; ti < nt; ti++) {
		float total = wave32_sum(sum[ti]);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
	}
}

extern "C" __global__ void matmul_f16(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float    *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint16_t *wr = reinterpret_cast<const uint16_t *>(
		W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes));

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint32_t i = lane; i < K; i += 32u)
			sum += xbase[i] * f16_bits_to_f32(wr[i]);
		float total = wave32_sum(sum);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = f16_bits_to_f32(wr[i]);
		for (uint32_t ti = 0u; ti < nt; ti++)
			sum[ti] += xbase[static_cast<uint64_t>(ti) * K64 + i] * wv;
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
	for (uint32_t ti = 0u; ti < nt; ti++) {
		float total = wave32_sum(sum[ti]);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
	}
}

extern "C" __global__ void matmul_bf16(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float    *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint16_t *wr = reinterpret_cast<const uint16_t *>(
		W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes));

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint32_t i = lane; i < K; i += 32u)
			sum += xbase[i] * bf16_bits_to_f32(wr[i]);
		float total = wave32_sum(sum);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = bf16_bits_to_f32(wr[i]);
		for (uint32_t ti = 0u; ti < nt; ti++)
			sum[ti] += xbase[static_cast<uint64_t>(ti) * K64 + i] * wv;
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
	for (uint32_t ti = 0u; ti < nt; ti++) {
		float total = wave32_sum(sum[ti]);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
	}
}

extern "C" __global__ void matmul_q8_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const uint32_t nb = K >> 5;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint32_t b = 0u; b < nb; b++) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
			const float d = read_f16_le(blk);
			const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
			sum += d * (xbase[b * 32u + lane] * static_cast<float>(q));
		}
		float total = wave32_sum(sum);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float wv = read_f16_le(blk) * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane])));
		const uint32_t idx = b * 32u + lane;
		for (uint32_t ti = 0u; ti < nt; ti++)
			sum[ti] += xbase[static_cast<uint64_t>(ti) * K64 + idx] * wv;
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
	for (uint32_t ti = 0u; ti < nt; ti++) {
		float total = wave32_sum(sum[ti]);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
	}
}

extern "C" __global__ void matmul_q4_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const uint32_t nb = K >> 8;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint32_t b = 0u; b < nb; b++) {
			const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 144ull;
			const float    d      = read_f16_le(blk);
			const float    dmin   = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;
			const float   *xb     = xbase + static_cast<uint64_t>(b) * 256ull;

			for (uint32_t j = 0u; j < 4u; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2u * j,      scales, sc0, m0);
				get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);

				const uint8_t qbyte = qs[j * 32u + lane];
				const float x0 = xb[j * 64u + lane];
				const float x1 = xb[j * 64u + 32u + lane];
				sum += x0 * (d1 * static_cast<float>(qbyte & 0x0Fu) - min1);
				sum += x1 * (d2 * static_cast<float>(qbyte >> 4)    - min2);
			}
		}
		float total = wave32_sum(sum);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 144ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qs     = blk + 16u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t qbyte = qs[j * 32u + lane];
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(qbyte & 0x0Fu) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte >> 4) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
			for (uint32_t ti = 0u; ti < nt; ti++) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
	for (uint32_t ti = 0u; ti < nt; ti++) {
		float total = wave32_sum(sum[ti]);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
	}
}

extern "C" __global__ void matmul_q5_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const uint32_t nb = K >> 8;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint32_t b = 0u; b < nb; b++) {
			const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 176ull;
			const float    d      = read_f16_le(blk);
			const float    dmin   = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;
			const float   *xb     = xbase + static_cast<uint64_t>(b) * 256ull;
			const uint8_t  qhb    = qh[lane];

			uint8_t u1 = 1u;
			uint8_t u2 = 2u;
			for (uint32_t j = 0u; j < 4u; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2u * j,      scales, sc0, m0);
				get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);

				const uint8_t  qbyte = qs[j * 32u + lane];
				const uint32_t q1 = static_cast<uint32_t>(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
				const uint32_t q2 = static_cast<uint32_t>(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
				const float x0 = xb[j * 64u + lane];
				const float x1 = xb[j * 64u + 32u + lane];
				sum += x0 * (d1 * static_cast<float>(q1) - min1);
				sum += x1 * (d2 * static_cast<float>(q2) - min2);
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		float total = wave32_sum(sum);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 176ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qh     = blk + 16u;
		const uint8_t *qs     = blk + 48u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;
		const uint8_t  qhb    = qh[lane];

		uint8_t u1 = 1u;
		uint8_t u2 = 2u;
		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t  qbyte = qs[j * 32u + lane];
			const uint32_t q1 = static_cast<uint32_t>(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(q1) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(q2) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
			for (uint32_t ti = 0u; ti < nt; ti++) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
			}
			u1 <<= 2;
			u2 <<= 2;
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
	for (uint32_t ti = 0u; ti < nt; ti++) {
		float total = wave32_sum(sum[ti]);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
	}
}

extern "C" __global__ void matmul_q6_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const uint32_t nb = K >> 8;
	const uint32_t is = lane >> 4;

	if (nt == 1u) {
		float sum = 0.0f;
		for (uint32_t b = 0u; b < nb; b++) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
			const uint8_t *ql  = blk;
			const uint8_t *qh  = blk + 128u;
			const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192u);
			const float    d   = read_f16_le(blk + 208u);
			const float   *xb  = xbase + static_cast<uint64_t>(b) * 256ull;

			for (uint32_t n = 0u; n < 2u; n++) {
				const uint8_t *qlp = ql + n * 64u;
				const uint8_t *qhp = qh + n * 32u;
				const int8_t  *scp = sc + n * 8u;
				const float   *xn  = xb + n * 128u;

				const uint8_t ql0 = qlp[lane];
				const uint8_t ql1 = qlp[lane + 32u];
				const uint8_t qhv = qhp[lane];

				const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
				const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
				const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
				const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

				sum += xn[lane +  0u] * (d * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1));
				sum += xn[lane + 32u] * (d * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2));
				sum += xn[lane + 64u] * (d * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3));
				sum += xn[lane + 96u] * (d * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4));
			}
		}
		float total = wave32_sum(sum);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *ql  = blk;
		const uint8_t *qh  = blk + 128u;
		const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192u);
		const float    d   = read_f16_le(blk + 208u);
		const uint64_t b_off = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t n = 0u; n < 2u; n++) {
			const uint8_t *qlp = ql + n * 64u;
			const uint8_t *qhp = qh + n * 32u;
			const int8_t  *scp = sc + n * 8u;

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const float w0 = d * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			const float w1 = d * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			const float w2 = d * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			const float w3 = d * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
			const uint64_t base = b_off + n * 128ull + lane;
			for (uint32_t ti = 0u; ti < nt; ti++) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				sum[ti] += xt[base +  0ull] * w0 +
					   xt[base + 32ull] * w1 +
					   xt[base + 64ull] * w2 +
					   xt[base + 96ull] * w3;
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
	for (uint32_t ti = 0u; ti < nt; ti++) {
		float total = wave32_sum(sum[ti]);
		if (lane == 0u)
			Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void split_q_gate(const float *q_raw,
					float       *q_out,
					float       *gate_out,
					uint32_t     n_tokens,
					uint32_t     n_heads,
					uint32_t     head_dim)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * n_heads * head_dim;
	if (gid >= total)
		return;

	const uint32_t head_idx = gid / head_dim;
	const uint32_t d        = gid % head_dim;
	const uint64_t src_base = static_cast<uint64_t>(head_idx) * static_cast<uint64_t>(2u * head_dim);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + head_dim + d];
}

extern "C" __global__ void rope_apply(float   *vec,
				      uint32_t n_tokens,
				      uint32_t n_heads,
				      uint32_t head_dim,
				      uint32_t rotary_dim,
				      uint32_t pos,
				      float    rope_theta,
				      uint32_t rope_neox)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t half_r = rotary_dim >> 1;
	const uint32_t total  = n_tokens * n_heads * half_r;
	if (gid >= total)
		return;

	const uint32_t i  = gid % half_r;
	const uint32_t th = gid / half_r;
	const uint32_t t  = th / n_heads;
	const uint32_t h  = th % n_heads;

	const float freq = 1.0f / powf(rope_theta, 2.0f * static_cast<float>(i) / static_cast<float>(rotary_dim));
	const float ang  = static_cast<float>(pos + t) * freq;
	const float c    = cosf(ang);
	const float s    = sinf(ang);

	const uint64_t base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
			       static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);
	const uint32_t idx0 = (rope_neox != 0u) ? i : (2u * i);
	const uint32_t idx1 = (rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

extern "C" __global__ void kv_cache_write(const float *k_in,
					  const float *v_in,
					  uint16_t    *k_cache,
					  uint16_t    *v_cache,
					  uint32_t     n_tokens,
					  uint32_t     n_kv_heads,
					  uint32_t     head_dim,
					  uint32_t     pos)
{
	const uint32_t gid    = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t stride = n_kv_heads * head_dim;
	const uint32_t total  = n_tokens * stride;
	if (gid >= total)
		return;

	const uint32_t t   = gid / stride;
	const uint32_t rem = gid % stride;
	const uint64_t dst = static_cast<uint64_t>(pos + t) * static_cast<uint64_t>(stride) +
			     static_cast<uint64_t>(rem);
	k_cache[dst] = f32_to_f16_bits(k_in[gid]);
	v_cache[dst] = f32_to_f16_bits(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1), Block: (128, 1, 1) (4 wave32 warps)       */
/*    Dynamic shared memory: 4 * head_dim * sizeof(float)                     */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void gqa_attention(const float    *q,
					 const uint16_t *k_cache,
					 const uint16_t *v_cache,
					 const float    *gate,
					 float          *out,
					 uint32_t        n_tokens,
					 uint32_t        n_heads,
					 uint32_t        n_kv_heads,
					 uint32_t        head_dim,
					 uint32_t        pos,
					 uint32_t        has_output_gate,
					 float           scale)
{
	const uint32_t h       = blockIdx.x;
	const uint32_t t       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (h >= n_heads || t >= n_tokens)
		return;

	extern __shared__ float sh_o[];

	const uint32_t hd        = head_dim;
	const uint32_t seq_len   = pos + t + 1u;
	const uint32_t gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint32_t kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const uint64_t q_base    = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) +
				    static_cast<uint64_t>(h)) * static_cast<uint64_t>(hd);
	const uint64_t kv_stride = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(hd);
	const uint64_t kvh_off   = static_cast<uint64_t>(kvh) * static_cast<uint64_t>(hd);
	const float   *qh        = q + q_base;

	float *my_o = sh_o + warp * hd;
	for (uint32_t i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint32_t s = warp; s < seq_len; s += n_warps) {
		const uint16_t *ks = k_cache + static_cast<uint64_t>(s) * kv_stride + kvh_off;
		const uint16_t *vs = v_cache + static_cast<uint64_t>(s) * kv_stride + kvh_off;

		float dot = 0.0f;
		for (uint32_t i = lane; i < hd; i += 32u)
			dot += qh[i] * f16_bits_to_f32(ks[i]);
		const float sc = wave32_sum_all(dot) * scale;

		const float m_new = (l_sg > 0.0f) ? fmaxf(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? expf(m_sg - m_new) : 0.0f;
		const float w     = expf(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint32_t i = lane; i < hd; i += 32u)
			my_o[i] = my_o[i] * alpha + w * f16_bits_to_f32(vs[i]);
	}

	__shared__ float sh_m[8];
	__shared__ float sh_l[8];
	if (lane == 0u) {
		sh_m[warp] = m_sg;
		sh_l[warp] = l_sg;
	}
	__syncthreads();

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			m_global = have_m ? fmaxf(m_global, sh_m[k]) : sh_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint32_t k = 0u; k < n_warps; k++) {
		if (sh_l[k] > 0.0f) {
			const float w = expf(sh_m[k] - m_global);
			sg_scale[k] = w;
			l_global += sh_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint32_t i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < n_warps; k++)
			acc += sh_o[k * hd + i] * sg_scale[k];
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 6 & 7. swiglu_mul and add_residual                                         */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void swiglu_mul(const float *gate,
				      const float *up,
				      float       *out,
				      uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

extern "C" __global__ void add_residual(float       *h,
					const float *x,
					uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	h[gid] += x[gid];
}

/* -------------------------------------------------------------------------- */
/* 8. deltanet_conv1d_silu: causal depthwise conv1d + rolling state + SiLU    */
/*    Grid: 1D over c in [0, qkv_dim), Block: (256, 1, 1)                     */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void deltanet_conv1d_silu(const float *qkv_in,
						const float *conv_w,
						float       *conv_state,
						float       *qkv_out,
						uint32_t     n_tokens,
						uint32_t     qkv_dim,
						uint32_t     conv_k)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= qkv_dim)
		return;

	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const float   *wc        = conv_w + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_k);

	if (conv_k == 4u) {
		float *cs = conv_state + static_cast<uint64_t>(c) * 3ull;
		float s0 = cs[0];
		float s1 = cs[1];
		float s2 = cs[2];
		const float w0 = wc[0];
		const float w1 = wc[1];
		const float w2 = wc[2];
		const float w3 = wc[3];

		for (uint32_t t = 0u; t < n_tokens; t++) {
			const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
					     static_cast<uint64_t>(c);
			const float x_cur = qkv_in[idx];
			const float acc = s0 * w0 + s1 * w1 + s2 * w2 + x_cur * w3;
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
		}
		cs[0] = s0;
		cs[1] = s1;
		cs[2] = s2;
		return;
	}

	float *cs = conv_state + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
				     static_cast<uint64_t>(c);
		const float x_cur = qkv_in[idx];
		float acc = 0.0f;
		if (conv_hist > 0u) {
			for (uint32_t m = 0u; m < conv_hist; m++)
				acc += cs[m] * wc[m];
			acc += x_cur * wc[conv_hist];
			for (uint32_t m = 0u; m + 1u < conv_hist; m++)
				cs[m] = cs[m + 1u];
			cs[conv_hist - 1u] = x_cur;
		} else {
			acc = x_cur * wc[0];
		}
		qkv_out[idx] = silu_f32(acc);
	}
}

/* -------------------------------------------------------------------------- */
/* 9. deltanet_recurrence_norm: exact Qwen3.5/3.6 Gated DeltaNet recurrence   */
/*    Grid: (v_heads, 1, 1), Block: (128, 1, 1) (4 wave32 warps)              */
/*    Dynamic shared memory: (2 * k_dim + v_dim) * sizeof(float)              */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void deltanet_recurrence_norm(const float *qkv_conv,
						    const float *z_all,
						    const float *a_all,
						    const float *b_all,
						    const float *ssm_dt_bias,
						    const float *ssm_a,
						    const float *ssm_norm_w,
						    float       *delta_s,
						    float       *y_out,
						    uint32_t     n_tokens,
						    uint32_t     qkv_dim,
						    uint32_t     inner_dim,
						    uint32_t     k_heads,
						    uint32_t     v_heads,
						    uint32_t     k_dim,
						    uint32_t     v_dim,
						    float        rms_eps)
{
	const uint32_t vh      = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (vh >= v_heads)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh = sh_mem + 2u * k_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];

	const uint32_t qk_total = k_heads * k_dim;
	/* Matches ggml_gated_delta_net cyclic head mapping (iq1 = iv1 % neq1). */
	const uint32_t kh       = (k_heads > 0u) ? (vh % k_heads) : 0u;
	const float    q_scale  = rsqrtf(static_cast<float>(k_dim));
	const uint64_t s_base   = static_cast<uint64_t>(vh) *
				  static_cast<uint64_t>(k_dim) *
				  static_cast<uint64_t>(v_dim);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *qkv_t = qkv_conv + static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim);
		const float *qh_in = qkv_t + static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
		const float *kh_in = qkv_t + static_cast<uint64_t>(qk_total) +
				     static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
		const float *vh_in = qkv_t + static_cast<uint64_t>(2u * qk_total) +
				     static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);

		/* 1. Cooperatively load and L2-normalize Q[kh] and K[kh] */
		float q_ss = 0.0f;
		float k_ss = 0.0f;
		for (uint32_t i = tid; i < k_dim; i += tg_size) {
			const float qv = qh_in[i];
			const float kv = kh_in[i];
			q_sh[i] = qv;
			k_sh[i] = kv;
			q_ss += qv * qv;
			k_ss += kv * kv;
		}
		q_ss = wave32_sum(q_ss);
		k_ss = wave32_sum(k_ss);
		if (lane == 0u) {
			sh_red0[warp] = q_ss;
			sh_red1[warp] = k_ss;
		}
		__syncthreads();

		if (warp == 0u) {
			float vq = (lane < n_warps) ? sh_red0[lane] : 0.0f;
			float vk = (lane < n_warps) ? sh_red1[lane] : 0.0f;
			vq = wave32_sum(vq);
			vk = wave32_sum(vk);
			if (lane == 0u) {
				sh_red0[0] = q_scale * rsqrtf(vq + 1e-6f);
				sh_red1[0] = rsqrtf(vk + 1e-6f);
			}
		}
		__syncthreads();

		const float q_inv = sh_red0[0];
		const float k_inv = sh_red1[0];
		for (uint32_t i = tid; i < k_dim; i += tg_size) {
			q_sh[i] *= q_inv;
			k_sh[i] *= k_inv;
		}
		__syncthreads();

		/* 2. Per-head decay and beta scalars */
		const float a_in  = a_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
					  static_cast<uint64_t>(vh)] + ssm_dt_bias[vh];
		const float sp    = softplus_f32(a_in);
		const float decay = expf(ssm_a[vh] * sp);
		const float beta  = sigmoid_f32(b_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
						      static_cast<uint64_t>(vh)]);

		/* 3. State decay, prediction, rank-1 delta update, and Q readout */
		float y_ss = 0.0f;
		for (uint32_t j = tid; j < v_dim; j += tg_size) {
			float pred = 0.0f;
			for (uint32_t i = 0u; i < k_dim; i++) {
				const uint64_t s_idx = s_base +
						       static_cast<uint64_t>(i) * static_cast<uint64_t>(v_dim) +
						       static_cast<uint64_t>(j);
				const float s_val = delta_s[s_idx] * decay;
				pred += s_val * k_sh[i];
			}
			const float delta = beta * (vh_in[j] - pred);
			float y_val = 0.0f;
			for (uint32_t i = 0u; i < k_dim; i++) {
				const uint64_t s_idx = s_base +
						       static_cast<uint64_t>(i) * static_cast<uint64_t>(v_dim) +
						       static_cast<uint64_t>(j);
				const float s_new = delta_s[s_idx] * decay + k_sh[i] * delta;
				delta_s[s_idx] = s_new;
				y_val += s_new * q_sh[i];
			}
			y_sh[j] = y_val;
			y_ss += y_val * y_val;
		}

		/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) gating */
		y_ss = wave32_sum(y_ss);
		if (lane == 0u)
			sh_red0[warp] = y_ss;
		__syncthreads();

		if (warp == 0u) {
			float vy = (lane < n_warps) ? sh_red0[lane] : 0.0f;
			vy = wave32_sum(vy);
			if (lane == 0u)
				sh_red0[0] = rsqrtf(vy / static_cast<float>(v_dim) + rms_eps);
		}
		__syncthreads();

		const float y_inv = sh_red0[0];
		const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(inner_dim) +
					  static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);
		for (uint32_t j = tid; j < v_dim; j += tg_size) {
			const float z_val = z_all[out_base + j];
			y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * silu_f32(z_val);
		}
		__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */
/* 10. Zero-copy wire conversion directly against shared Stage 2a r9700_gpuva */
/* -------------------------------------------------------------------------- */

extern "C" __global__ void pack_fp32_to_fp16(const float *src,
					     uint16_t    *dst,
					     uint64_t     half_offset,
					     uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[half_offset + static_cast<uint64_t>(gid)] = f32_to_f16_bits(src[gid]);
}

extern "C" __global__ void unpack_fp16_to_fp32(const uint16_t *src,
					       float          *dst,
					       uint64_t        half_offset,
					       uint32_t        count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	dst[gid] = f16_bits_to_f32(src[half_offset + static_cast<uint64_t>(gid)]);
}
