/*
 * Cinder: engine/kernels/quant_exl3.hip
 *
 * Native zero-copy 3-plane ExLlamaV3 (EXL3) HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *
 *   W[K, N_pad] = diag(suh) H_K W_q H_N diag(svh)
 *   y[r]        = svh[r] * ( H_N ( W_q^T H_K (x . suh) ) )[r]      (H = I (x) H_128, orthonormal)
 *
 * Reads the raw safetensors planes directly, no CPU repacking, no extra VRAM scratch:
 *     - plane 0: trellis (const uint8_t *) I16 tiles [K / 16, N_pad / 16, 8 * halves]; every 16 x 16
 *                tile is a circular, MSB-first bitstream of 128 * halves bits holding 256 16-bit
 *                states that a procedural codebook (3inst / mcg / mul1) turns into FP16 weights
 *     - plane 1: suh     (const uint8_t *) F16 / BF16 / F32 input vector  [K]
 *     - plane 2: svh     (const uint8_t *) F16 / BF16 / F32 output vector [N_pad]
 *   MoE experts select their planes with per-expert byte strides (a suh stride of 0 shares one
 *   vector across experts).
 *
 * One workgroup (128 threads = 4 wave32s) owns 128 output columns, i.e. exactly one Hadamard block
 * H_N, so the rotation, the trellis decode and the scaling are fused into a single kernel.
 * Kernels:
 *     - matmul_exl3_gemv                       decode / scalar path, one token per workgroup row
 *     - matmul_exl3_wmma                       64 x 128 matrix-core prefill tile
 *     - moe_gate_up_swiglu_exl3                per (token, slot) gate + up + SwiGLU (separate or fused)
 *     - moe_down_weighted_reduce_exl3          per token down + weighted reduce (no atomics)
 *     - moe_grouped_gate_up_swiglu_exl3_wmma   token-grouped matrix-core gate + up + SwiGLU
 *     - moe_grouped_down_exl3_wmma             token-grouped matrix-core down
 * Every cross-lane transform goes through wave32_fwht_128 / wave32_shfl_xor (hip_common.hip) and
 * the fragment layout through the shared hip_wmma.hip helpers.
 */
#ifndef CINDER_QUANT_EXL3_HIP
#define CINDER_QUANT_EXL3_HIP

#include "hip_common.hip"

static constexpr uint32_t EXL3_CB_MCG  = 1u;   /* cinder::Exl3Codebook::Mcg  (3inst == 0 is the default branch) */
static constexpr uint32_t EXL3_CB_MUL1 = 2u;   /* cinder::Exl3Codebook::Mul1 */
static constexpr uint32_t EXL3_HAD     = 128u; /* Hadamard block == output columns per workgroup */
static constexpr uint32_t EXL3_XLD     = 128u; /* LDS row pitch (elements) of the rotated activation tile */

/* -------------------------------------------------------------------------- */
/* Trellis bitstream, tile coordinates and procedural codebooks               */
/* -------------------------------------------------------------------------- */

/*
 * Position p (0..255) of the weight at (tk, tn) inside a 16 x 16 tile: the inverse of
 *   tk = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1),  tn = (l >> 2) + 8 * (j >> 2),  p = 8 * l + j.
 */
__device__ __forceinline__ uint32_t exl3_stream_index(uint32_t tk, uint32_t tn)
{
	return ((tn & 7u) << 5) | (((tk >> 1) & 3u) << 3) | ((tn >> 3) << 2) |
	       (((tk >> 3) & 1u) << 1) | (tk & 1u);
}

/*
 * 16-bit trellis state of stream position p of one tile. tile_w32 points at the tile's 4 * halves
 * little-endian u32 words (the 8 * halves I16 elements), a ring of 128 * halves bits read MSB-first.
 * Even halves end position p at bit (p + 1) * halves / 2; odd halves (mul1 only) at
 * ((p + 1) * halves - ((p + 1) & 1)) / 2. Matches cinder::exl3_decode_state bit for bit.
 */
__device__ __forceinline__ uint32_t exl3_decode_state(const uint32_t *tile_w32,
						      uint32_t        halves,
						      uint32_t        p)
{
	const uint32_t ring = 128u * halves;
	const uint32_t p1   = p + 1u;
	uint32_t       end_bit;
	if ((halves & 1u) == 0u) {
		end_bit = p1 * (halves >> 1);
	} else {
		const uint32_t ka = (halves - 1u) >> 1;
		end_bit           = (p1 * (2u * ka + 1u) - (p1 & 1u)) >> 1;
	}
	uint32_t start = end_bit + ring - 16u; /* end_bit <= ring, so one conditional subtract wraps it */
	start          = (start >= ring) ? (start - ring) : start;
	const uint32_t w0  = start >> 5;
	const uint32_t off = start & 31u;
	const uint32_t a   = tile_w32[w0];
	if (off <= 16u)
		return (a >> (16u - off)) & 0xFFFFu;
	const uint32_t w1 = (w0 + 1u == 4u * halves) ? 0u : (w0 + 1u);
	const uint32_t b  = tile_w32[w1];
	return ((a << (off - 16u)) | (b >> (48u - off))) & 0xFFFFu;
}

/*
 * Procedural codebook state -> FP16, bit-exact with cinder::exl3_codebook_f16_bits:
 *   3inst: x = s * 89226354 + 64248484      mcg: x = s * 0xCBAC1FED
 *          m = (x & 0x8FFF8FFF) ^ 0x3B603B60; w = f16(m & 0xFFFF) + f16(m >> 16)
 *          (both halves have exponent 12..15, so the FP32 sum is exact and rounds once to FP16)
 *   mul1:  x = s * 0x83DCD12D; h = 1024 + sum of the 4 bytes of x
 *          w = f16(h * f16(0x1EEE) + f16(0xC931))   (an integer multiple of 2^-18 below 2^21, exact in FP32)
 */
__device__ __forceinline__ _Float16 exl3_codebook_f16(uint32_t s, uint32_t codebook)
{
	if (codebook == EXL3_CB_MUL1) {
		const uint32_t x = s * 0x83DCD12Du;
		const uint32_t h = 1024u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
		return static_cast<_Float16>(fmaf(static_cast<float>(h), 0.00676727294921875f, -10.3828125f));
	}
	const uint32_t x  = (codebook == EXL3_CB_MCG) ? (s * 0xCBAC1FEDu) : (s * 89226354u + 64248484u);
	const uint32_t m  = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
	const float    lo = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(m & 0xFFFFu)));
	const float    hi = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(m >> 16)));
	return static_cast<_Float16>(lo + hi);
}

/* -------------------------------------------------------------------------- */
/* Weight operand descriptor and shared block helpers                         */
/* -------------------------------------------------------------------------- */

/* One EXL3 weight operand of a workgroup (matrix, or one routed expert, already selected). */
struct Exl3Op {
	const uint32_t *trellis;   /* tile (0, 0) of the matrix / expert (little-endian u32 words) */
	const uint8_t  *suh;
	const uint8_t  *svh;
	uint32_t        ntn;       /* N_pad / 16: trellis tiles per tile row */
	uint32_t        nt_off;    /* first tile column of the operand (fused up half: d_ff_exp / 16) */
	uint32_t        col_off;   /* first svh element of the operand (fused up half: d_ff_exp) */
	uint32_t        halves;
	uint32_t        codebook;
	uint32_t        suh_dtype;
	uint32_t        svh_dtype;
};

__device__ __forceinline__ Exl3Op exl3_make_op(const uint8_t *trellis,
					       const uint8_t *suh,
					       const uint8_t *svh,
					       uint64_t       le,
					       uint64_t       trellis_stride,
					       uint64_t       suh_stride,
					       uint64_t       svh_stride,
					       uint32_t       n_pad,
					       uint32_t       halves,
					       uint32_t       codebook,
					       uint32_t       suh_dtype,
					       uint32_t       svh_dtype,
					       uint32_t       nt_off,
					       uint32_t       col_off)
{
	Exl3Op op;
	op.trellis   = reinterpret_cast<const uint32_t *>(trellis + le * trellis_stride);
	op.suh       = suh + le * suh_stride;
	op.svh       = svh + le * svh_stride;
	op.ntn       = n_pad >> 4;
	op.nt_off    = nt_off;
	op.col_off   = col_off;
	op.halves    = halves;
	op.codebook  = codebook;
	op.suh_dtype = suh_dtype;
	op.svh_dtype = svh_dtype;
	return op;
}

/* v[i] = xrow[k + i] * suh[k + i], i = 0..3 (k % 4 == 0, xrow 16-byte aligned at k). */
__device__ __forceinline__ void exl3_load_rot_input(float          (&v)[4],
						    const float    *xrow,
						    const uint8_t  *suh,
						    uint32_t        suh_dtype,
						    uint32_t        k)
{
	const float4 xv = *reinterpret_cast<const float4 *>(xrow + k);
	v[0]            = xv.x * read_plane_scalar_f32(suh, suh_dtype, k + 0u);
	v[1]            = xv.y * read_plane_scalar_f32(suh, suh_dtype, k + 1u);
	v[2]            = xv.z * read_plane_scalar_f32(suh, suh_dtype, k + 2u);
	v[3]            = xv.w * read_plane_scalar_f32(suh, suh_dtype, k + 3u);
}

/*
 * In-place orthonormal FWHT of buf[128] in LDS. All 128 threads of the block must call it (two
 * barriers); wave 0 transforms the vector in registers.
 */
__device__ __forceinline__ void exl3_fwht_128_lds(float *buf, uint32_t tid)
{
	__syncthreads();
	if (tid < 32u) {
		float v[4];
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			v[i] = buf[4u * tid + i];
		wave32_fwht_128(v);
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++)
			buf[4u * tid + i] = v[i];
	}
	__syncthreads();
}

/*
 * Decode a 32 (K) x 64 (N) weight strip into sh_W[n * WMMA_LDS + k] (n = column within the strip,
 * k = row within the 32-deep K step): 2 x 4 tiles starting at tile (kt, nt_base). Thread tid owns
 * column tn = tid & 15 of tile ti = tid >> 4 and decodes its 16 weights two at a time (one u32 LDS
 * store each; the loop stays rolled so the 16 trellis decodes never pile up in registers and the
 * accumulators of the WMMA kernels do not spill). Callers barrier before and after the strip is read.
 */
__device__ __forceinline__ void exl3_decode_tile_strip_64(_Float16     *sh_W,
							  const Exl3Op &op,
							  uint32_t      kt,
							  uint32_t      nt_base,
							  uint32_t      tid)
{
	const uint32_t  tn     = tid & 15u;
	const uint32_t  ti     = tid >> 4;
	const uint32_t  kt_off = ti >> 2;
	const uint32_t  nt_off = ti & 3u;
	const uint32_t *tile   = op.trellis + (static_cast<uint64_t>(kt + kt_off) * op.ntn +
					       static_cast<uint64_t>(nt_base + nt_off)) *
						      (4u * op.halves);
	_Float16 *dst = sh_W + (nt_off * 16u + tn) * WMMA_LDS + kt_off * 16u;
#pragma unroll 1
	for (uint32_t j = 0u; j < 8u; j++) {
		const _Float16 w0 = exl3_codebook_f16(
			exl3_decode_state(tile, op.halves, exl3_stream_index(2u * j, tn)), op.codebook);
		const _Float16 w1 = exl3_codebook_f16(
			exl3_decode_state(tile, op.halves, exl3_stream_index(2u * j + 1u, tn)), op.codebook);
		const uint32_t pk = static_cast<uint32_t>(__builtin_bit_cast(uint16_t, w0)) |
				    (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, w1)) << 16);
		__builtin_memcpy(dst + 2u * j, &pk, sizeof(pk));
	}
}

/* -------------------------------------------------------------------------- */
/* GEMV block: one token row x 128 output columns x K (decode / per-slot MoE)  */
/* -------------------------------------------------------------------------- */

/*
 * z[o] = sum_k x_rot[k] * W_q[k, n0 + tid] (still before H_N and svh) for each of the NOP operands,
 * where x_rot = H_128 (x . suh) per 128-wide K chunk. Wave o rotates operand o's chunk into LDS;
 * thread tid then owns column tid: tile column tid >> 4, column tid & 15 inside the tile, and walks
 * the 8 K tiles of the chunk decoding 16 weights per tile. Contains barriers: block-uniform call.
 */
template <uint32_t NOP>
__device__ __forceinline__ void exl3_gemv_block(const float *xrow,
						const Exl3Op (&op)[NOP],
						uint32_t      K,
						uint32_t      n0,
						float (&z)[NOP],
						uint32_t      tid)
{
	__shared__ float sh_x[NOP][EXL3_HAD];

	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t tn   = tid & 15u;
	const uint32_t ntl  = tid >> 4;
#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++)
		z[o] = 0.0f;

	for (uint32_t k0 = 0u; k0 < K; k0 += EXL3_HAD) {
#pragma unroll
		for (uint32_t o = 0u; o < NOP; o++) {
			if (wave == o) {
				float v[4];
				exl3_load_rot_input(v, xrow, op[o].suh, op[o].suh_dtype, k0 + 4u * lane);
				wave32_fwht_128(v);
#pragma unroll
				for (uint32_t i = 0u; i < 4u; i++)
					sh_x[o][4u * lane + i] = v[i];
			}
		}
		__syncthreads();

#pragma unroll
		for (uint32_t o = 0u; o < NOP; o++) {
			const uint32_t nt  = op[o].nt_off + (n0 >> 4) + ntl;
			float          acc = z[o];
			for (uint32_t kl = 0u; kl < 8u; kl++) {
				const uint32_t *tile = op[o].trellis +
						       (static_cast<uint64_t>((k0 >> 4) + kl) * op[o].ntn + nt) *
							       (4u * op[o].halves);
#pragma unroll
				for (uint32_t tk = 0u; tk < 16u; tk++) {
					const uint32_t s = exl3_decode_state(tile, op[o].halves,
									     exl3_stream_index(tk, tn));
					acc = fmaf(static_cast<float>(exl3_codebook_f16(s, op[o].codebook)),
						   sh_x[o][kl * 16u + tk], acc);
				}
			}
			z[o] = acc;
		}
		__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */
/* WMMA block: 64 token rows x 128 output columns x K on the matrix cores      */
/* -------------------------------------------------------------------------- */

/*
 * Main loop: rotated activations sh_x [rows][128] and one decoded 64-column weight strip sh_w.
 * Epilogue: the same LDS re-used as a [32][128] FP32 tile per operand (sh_x[o] and c[o] have the
 * same size and offset).
 */
template <uint32_t NOP>
union Exl3WmmaLds {
	struct {
		_Float16 x[NOP][WMMA_BM * EXL3_XLD];
		_Float16 w[NOP][WMMA_BN * WMMA_LDS];
	} mma;
	float c[NOP][(WMMA_BM / 2u) * EXL3_HAD];
};
static_assert(sizeof(float) * (WMMA_BM / 2u) * EXL3_HAD == sizeof(_Float16) * WMMA_BM * EXL3_XLD,
	      "the FP32 epilogue tile must exactly overlay the rotated activation tile");

/*
 * One 64 x 128 output tile of Y_o = (X H_K-rotated) . W_q H_N diag(svh) for NOP operands sharing the
 * activation rows X (first row of the tile, row stride K, FP32; rows_valid <= 64 are live):
 *   - per 128-wide K chunk each wave rotates 16 rows with wave32_fwht_128 into sh_x (FP16),
 *   - per 32-deep K step and 64-column half the strip is decoded into sh_w, then 2 x 2 WMMA
 *     fragments per wave accumulate FP32 c[o][half][fi][fj] (wave (wm, wn) owns rows 32 * wm and
 *     columns 32 * wn of each half),
 *   - the epilogue runs two 32-row passes: the owning waves spill their accumulators to LDS, every
 *     wave transforms 8 rows with wave32_fwht_128, multiplies svh and hands (row, col, y[o]) for
 *     every column col < n_valid of the rows < rows_valid to epi.
 * op[o].nt_off / col_off shift the operand's tile column / svh element (fused up half); n0 is the
 * block's first output column (multiple of 128). Contains barriers: block-uniform call.
 */
template <uint32_t NOP, typename Epi>
__device__ __forceinline__ void exl3_wmma_block(const float *X,
						uint32_t     rows_valid,
						uint32_t     K,
						const Exl3Op (&op)[NOP],
						uint32_t     n0,
						uint32_t     n_valid,
						const Epi   &epi)
{
	__shared__ Exl3WmmaLds<NOP> lds __attribute__((aligned(16)));

	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t wm   = wave >> 1;
	const uint32_t wn   = wave & 1u;

	f32x8 c[NOP][2][2][2]; /* [operand][column half][fi][fj] */
#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
		for (uint32_t h = 0u; h < 2u; h++) {
#pragma unroll
			for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
				for (uint32_t fj = 0u; fj < 2u; fj++)
					c[o][h][fi][fj] = wmma_zero_acc();
			}
		}
	}

	for (uint32_t k0 = 0u; k0 < K; k0 += EXL3_HAD) {
		/* 1. x_rot = H_128 (x . suh) of this K chunk, 16 rows per wave */
#pragma unroll
		for (uint32_t o = 0u; o < NOP; o++) {
			float sv[4];
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++)
				sv[i] = read_plane_scalar_f32(op[o].suh, op[o].suh_dtype, k0 + 4u * lane + i);
			for (uint32_t rr = 0u; rr < 16u; rr++) {
				const uint32_t row = wave * 16u + rr;
				float          v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
				if (row < rows_valid) { /* wave-uniform */
					const float4 xv = *reinterpret_cast<const float4 *>(
						X + static_cast<uint64_t>(row) * K + k0 + 4u * lane);
					v[0] = xv.x * sv[0];
					v[1] = xv.y * sv[1];
					v[2] = xv.z * sv[2];
					v[3] = xv.w * sv[3];
					wave32_fwht_128(v);
				}
				uint2 w;
				w.x = wmma_pack2<_Float16>(v[0], v[1]);
				w.y = wmma_pack2<_Float16>(v[2], v[3]);
				__builtin_memcpy(&lds.mma.x[o][row * EXL3_XLD + 4u * lane], &w, sizeof(w));
			}
		}
		__syncthreads();

		/* 2. 32-deep K steps: decode a 64-column strip, then accumulate it on the matrix cores */
		for (uint32_t ks32 = 0u; ks32 < EXL3_HAD; ks32 += 32u) {
#pragma unroll
			for (uint32_t h = 0u; h < 2u; h++) {
#pragma unroll
				for (uint32_t o = 0u; o < NOP; o++)
					exl3_decode_tile_strip_64(lds.mma.w[o], op[o], (k0 + ks32) >> 4,
								  op[o].nt_off + (n0 >> 4) + 4u * h, tid);
				__syncthreads();
#pragma unroll
				for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
					for (uint32_t ks = 0u; ks < 2u; ks++) {
						const f16x8 a0 = wmma_load_a_16x16<f16x8, _Float16>(
							lds.mma.x[o], EXL3_XLD, wm * 32u, ks32 + ks * 16u, lane);
						const f16x8 a1 = wmma_load_a_16x16<f16x8, _Float16>(
							lds.mma.x[o], EXL3_XLD, wm * 32u + 16u, ks32 + ks * 16u, lane);
						const f16x8 b0 = wmma_load_b_16x16<f16x8, _Float16>(
							lds.mma.w[o], WMMA_LDS, wn * 32u, ks * 16u, lane);
						const f16x8 b1 = wmma_load_b_16x16<f16x8, _Float16>(
							lds.mma.w[o], WMMA_LDS, wn * 32u + 16u, ks * 16u, lane);
						c[o][h][0][0] = wmma_step(a0, b0, c[o][h][0][0]);
						c[o][h][0][1] = wmma_step(a0, b1, c[o][h][0][1]);
						c[o][h][1][0] = wmma_step(a1, b0, c[o][h][1][0]);
						c[o][h][1][1] = wmma_step(a1, b1, c[o][h][1][1]);
					}
				}
				__syncthreads();
			}
		}
	}

	/* 3. Epilogue: H_N across the 128 columns of every row, svh, caller-defined store */
	float sv[NOP][4];
#pragma unroll
	for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
		for (uint32_t i = 0u; i < 4u; i++) {
			const uint32_t col = n0 + 4u * lane + i;
			sv[o][i]           = (col < n_valid)
					     ? read_plane_scalar_f32(op[o].svh, op[o].svh_dtype, op[o].col_off + col)
					     : 0.0f;
		}
	}
#pragma unroll
	for (uint32_t pass = 0u; pass < 2u; pass++) {
		if (wm == pass) { /* wave-uniform: the two waves holding rows 32 * pass .. 32 * pass + 31 */
#pragma unroll
			for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
				for (uint32_t h = 0u; h < 2u; h++) {
#pragma unroll
					for (uint32_t fi = 0u; fi < 2u; fi++) {
#pragma unroll
						for (uint32_t fj = 0u; fj < 2u; fj++) {
							const uint32_t col = h * 64u + wn * 32u + fj * 16u + wmma_c_col(lane);
#pragma unroll
							for (uint32_t e = 0u; e < 8u; e++)
								lds.c[o][(fi * 16u + wmma_c_row(lane, e)) * EXL3_HAD + col] =
									c[o][h][fi][fj][e];
						}
					}
				}
			}
		}
		__syncthreads();
		for (uint32_t rr = 0u; rr < 8u; rr++) {
			const uint32_t row_loc = wave * 8u + rr;
			const uint32_t row     = pass * 32u + row_loc;
			if (row >= rows_valid) /* wave-uniform */
				continue;
			float v[NOP][4];
#pragma unroll
			for (uint32_t o = 0u; o < NOP; o++) {
#pragma unroll
				for (uint32_t i = 0u; i < 4u; i++)
					v[o][i] = lds.c[o][row_loc * EXL3_HAD + 4u * lane + i];
				wave32_fwht_128(v[o]);
			}
#pragma unroll
			for (uint32_t i = 0u; i < 4u; i++) {
				const uint32_t col = n0 + 4u * lane + i;
				if (col < n_valid) {
					float y[NOP];
#pragma unroll
					for (uint32_t o = 0u; o < NOP; o++)
						y[o] = v[o][i] * sv[o][i];
					epi(row, col, y);
				}
			}
		}
		__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */
/* 1. matmul_exl3_gemv: decode / scalar path                                  */
/*    Grid: (N_pad / 128, n_tokens, 1), Block: (128, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_exl3_gemv(
	const float   *X,
	const uint8_t *trellis,
	const uint8_t *suh,
	const uint8_t *svh,
	const float   *bias,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       K,
	uint32_t       R,
	uint32_t       n_pad,
	uint32_t       halves,
	uint32_t       codebook,
	uint32_t       suh_dtype,
	uint32_t       svh_dtype,
	uint32_t       has_bias)
{
	__shared__ float sh_z[EXL3_HAD];

	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t t   = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (n0 >= n_pad || t >= n_tokens)
		return;

	const Exl3Op op[1] = {exl3_make_op(trellis, suh, svh, 0ull, 0ull, 0ull, 0ull, n_pad, halves,
					   codebook, suh_dtype, svh_dtype, 0u, 0u)};
	float z[1];
	exl3_gemv_block<1u>(X + static_cast<uint64_t>(t) * K, op, K, n0, z, tid);

	sh_z[tid] = z[0];
	exl3_fwht_128_lds(sh_z, tid);
	const uint32_t col = n0 + tid;
	if (col < R) {
		float y = sh_z[tid] * read_plane_scalar_f32(svh, svh_dtype, col);
		if (has_bias != 0u)
			y += bias[col];
		Y[static_cast<uint64_t>(t) * R + col] = y;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. matmul_exl3_wmma: 64 x 128 matrix-core prefill GEMM                     */
/*    Grid: (N_pad / 128, ceil(n_tokens / 64), 1), Block: (128, 1, 1)         */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_exl3_wmma(
	const float   *X,
	const uint8_t *trellis,
	const uint8_t *suh,
	const uint8_t *svh,
	const float   *bias,
	float         *Y,
	uint32_t       n_tokens,
	uint32_t       K,
	uint32_t       R,
	uint32_t       n_pad,
	uint32_t       halves,
	uint32_t       codebook,
	uint32_t       suh_dtype,
	uint32_t       svh_dtype,
	uint32_t       has_bias)
{
	const uint32_t n0 = blockIdx.x * EXL3_HAD;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= n_pad || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;

	const Exl3Op op[1] = {exl3_make_op(trellis, suh, svh, 0ull, 0ull, 0ull, 0ull, n_pad, halves,
					   codebook, suh_dtype, svh_dtype, 0u, 0u)};
	exl3_wmma_block<1u>(X + static_cast<uint64_t>(m0) * K, rows_valid, K, op, n0, R,
			    [&](uint32_t row, uint32_t col, const float (&y)[1]) {
				    const float bv = (has_bias != 0u) ? bias[col] : 0.0f;
				    Y[static_cast<uint64_t>(m0 + row) * R + col] = y[0] + bv;
			    });
}

/* -------------------------------------------------------------------------- */
/* 3. moe_gate_up_swiglu_exl3: separate or 128-aligned fused gate + up        */
/*    Grid: (ceil(d_ff_exp / 128), n_tokens * top_k, 1), Block: (128, 1, 1)   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_exl3(
	const float   *X,
	const uint8_t *g_trellis,
	const uint8_t *g_suh,
	const uint8_t *g_svh,
	const uint8_t *u_trellis,
	const uint8_t *u_suh,
	const uint8_t *u_svh,
	const int32_t *expert_ids,
	float         *moe_act,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       fused_gate_up,
	uint32_t       g_n_pad,
	uint32_t       g_halves,
	uint32_t       g_codebook,
	uint32_t       g_suh_dtype,
	uint32_t       g_svh_dtype,
	uint32_t       u_n_pad,
	uint32_t       u_halves,
	uint32_t       u_codebook,
	uint32_t       u_suh_dtype,
	uint32_t       u_svh_dtype,
	uint64_t       g_trellis_stride,
	uint64_t       g_suh_stride,
	uint64_t       g_svh_stride,
	uint64_t       u_trellis_stride,
	uint64_t       u_suh_stride,
	uint64_t       u_svh_stride)
{
	__shared__ float sh_z[2][EXL3_HAD];

	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t tk  = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (n0 >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint64_t le       = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);
	const uint32_t t        = tk / top_k;
	const uint32_t u_nt_off = (fused_gate_up != 0u) ? (d_ff_exp >> 4) : 0u;
	const uint32_t u_colo   = (fused_gate_up != 0u) ? d_ff_exp : 0u;

	const Exl3Op op[2] = {
		exl3_make_op(g_trellis, g_suh, g_svh, le, g_trellis_stride, g_suh_stride, g_svh_stride, g_n_pad,
			     g_halves, g_codebook, g_suh_dtype, g_svh_dtype, 0u, 0u),
		exl3_make_op(u_trellis, u_suh, u_svh, le, u_trellis_stride, u_suh_stride, u_svh_stride, u_n_pad,
			     u_halves, u_codebook, u_suh_dtype, u_svh_dtype, u_nt_off, u_colo)};
	float z[2];
	exl3_gemv_block<2u>(X + static_cast<uint64_t>(t) * d_model, op, d_model, n0, z, tid);

	sh_z[0][tid] = z[0];
	sh_z[1][tid] = z[1];
	exl3_fwht_128_lds(sh_z[0], tid);
	exl3_fwht_128_lds(sh_z[1], tid);
	const uint32_t col = n0 + tid;
	if (col < d_ff_exp) {
		const float g = sh_z[0][tid] * read_plane_scalar_f32(op[0].svh, op[0].svh_dtype, op[0].col_off + col);
		const float u = sh_z[1][tid] * read_plane_scalar_f32(op[1].svh, op[1].svh_dtype, op[1].col_off + col);
		moe_act[static_cast<uint64_t>(tk) * d_ff_exp + col] = silu_f32(g) * u;
	}
}

/* -------------------------------------------------------------------------- */
/* 4. moe_down_weighted_reduce_exl3: down projection + weighted reduce        */
/*    Grid: (ceil(d_model / 128), n_tokens, 1), Block: (128, 1, 1)            */
/*    Loops over the top_k slots inside the workgroup: no atomics.            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_down_weighted_reduce_exl3(
	const float   *moe_act,
	const uint8_t *d_trellis,
	const uint8_t *d_suh,
	const uint8_t *d_svh,
	const int32_t *expert_ids,
	const float   *expert_weights,
	float         *out,
	uint32_t       n_tokens,
	uint32_t       d_model,
	uint32_t       d_ff_exp,
	uint32_t       top_k,
	uint32_t       exp_start,
	uint32_t       exp_end,
	uint32_t       n_pad,
	uint32_t       halves,
	uint32_t       codebook,
	uint32_t       suh_dtype,
	uint32_t       svh_dtype,
	uint64_t       trellis_stride,
	uint64_t       suh_stride,
	uint64_t       svh_stride)
{
	__shared__ float sh_z[EXL3_HAD];

	const uint32_t n0  = blockIdx.x * EXL3_HAD;
	const uint32_t t   = blockIdx.y;
	const uint32_t tid = threadIdx.x;
	if (n0 >= d_model || t >= n_tokens)
		return;

	const uint32_t col = n0 + tid;
	float          acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint64_t tk  = static_cast<uint64_t>(t) * top_k + s;
		const int32_t  eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue; /* block-uniform */
		const uint64_t le = static_cast<uint64_t>(static_cast<uint32_t>(eid) - exp_start);

		const Exl3Op op[1] = {exl3_make_op(d_trellis, d_suh, d_svh, le, trellis_stride, suh_stride,
						   svh_stride, n_pad, halves, codebook, suh_dtype, svh_dtype, 0u,
						   0u)};
		float z[1];
		exl3_gemv_block<1u>(moe_act + tk * d_ff_exp, op, d_ff_exp, n0, z, tid);

		sh_z[tid] = z[0];
		exl3_fwht_128_lds(sh_z, tid);
		const float y = sh_z[tid] * read_plane_scalar_f32(op[0].svh, svh_dtype, col);
		acc           = fmaf(y, expert_weights[tk], acc);
	}
	if (col < d_model)
		out[static_cast<uint64_t>(t) * d_model + col] = acc;
}

/* -------------------------------------------------------------------------- */
/* 5. moe_grouped_gate_up_swiglu_exl3_wmma: token-grouped gate + up + SwiGLU  */
/*    Grid: (ceil(d_ff_exp / 128), max_tiles, 1), Block: (128, 1, 1)          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_grouped_gate_up_swiglu_exl3_wmma(
	const float      *sorted_x,
	const uint8_t    *g_trellis,
	const uint8_t    *g_suh,
	const uint8_t    *g_svh,
	const uint8_t    *u_trellis,
	const uint8_t    *u_suh,
	const uint8_t    *u_svh,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_act,
	uint32_t          d_model,
	uint32_t          d_ff_exp,
	uint32_t          fused_gate_up,
	uint32_t          g_n_pad,
	uint32_t          g_halves,
	uint32_t          g_codebook,
	uint32_t          g_suh_dtype,
	uint32_t          g_svh_dtype,
	uint32_t          u_n_pad,
	uint32_t          u_halves,
	uint32_t          u_codebook,
	uint32_t          u_suh_dtype,
	uint32_t          u_svh_dtype,
	uint64_t          g_trellis_stride,
	uint64_t          g_suh_stride,
	uint64_t          g_svh_stride,
	uint64_t          u_trellis_stride,
	uint64_t          u_suh_stride,
	uint64_t          u_svh_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * EXL3_HAD;
	if (n0 >= d_ff_exp)
		return;

	const uint64_t le       = static_cast<uint64_t>(tile.local_exp);
	const uint32_t u_nt_off = (fused_gate_up != 0u) ? (d_ff_exp >> 4) : 0u;
	const uint32_t u_colo   = (fused_gate_up != 0u) ? d_ff_exp : 0u;

	const Exl3Op op[2] = {
		exl3_make_op(g_trellis, g_suh, g_svh, le, g_trellis_stride, g_suh_stride, g_svh_stride, g_n_pad,
			     g_halves, g_codebook, g_suh_dtype, g_svh_dtype, 0u, 0u),
		exl3_make_op(u_trellis, u_suh, u_svh, le, u_trellis_stride, u_suh_stride, u_svh_stride, u_n_pad,
			     u_halves, u_codebook, u_suh_dtype, u_svh_dtype, u_nt_off, u_colo)};
	float *const act = sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp;
	exl3_wmma_block<2u>(sorted_x + static_cast<uint64_t>(tile.m_start) * d_model, tile.m_len, d_model, op, n0,
			    d_ff_exp, [&](uint32_t row, uint32_t col, const float (&y)[2]) {
				    act[static_cast<uint64_t>(row) * d_ff_exp + col] = silu_f32(y[0]) * y[1];
			    });
}

/* -------------------------------------------------------------------------- */
/* 6. moe_grouped_down_exl3_wmma: token-grouped down projection               */
/*    Grid: (ceil(d_model / 128), max_tiles, 1), Block: (128, 1, 1)           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void moe_grouped_down_exl3_wmma(
	const float      *sorted_act,
	const uint8_t    *d_trellis,
	const uint8_t    *d_suh,
	const uint8_t    *d_svh,
	const HipMoeTile *tile_map,
	const uint32_t   *tile_count,
	float            *sorted_out,
	uint32_t          d_ff_exp,
	uint32_t          d_model,
	uint32_t          n_pad,
	uint32_t          halves,
	uint32_t          codebook,
	uint32_t          suh_dtype,
	uint32_t          svh_dtype,
	uint64_t          trellis_stride,
	uint64_t          suh_stride,
	uint64_t          svh_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * EXL3_HAD;
	if (n0 >= d_model)
		return;

	const Exl3Op op[1] = {exl3_make_op(d_trellis, d_suh, d_svh, static_cast<uint64_t>(tile.local_exp),
					   trellis_stride, suh_stride, svh_stride, n_pad, halves, codebook,
					   suh_dtype, svh_dtype, 0u, 0u)};
	float *const out = sorted_out + static_cast<uint64_t>(tile.m_start) * d_model;
	exl3_wmma_block<1u>(sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp, tile.m_len, d_ff_exp, op, n0,
			    d_model, [&](uint32_t row, uint32_t col, const float (&y)[1]) {
				    out[static_cast<uint64_t>(row) * d_model + col] = y[0];
			    });
}

#endif /* CINDER_QUANT_EXL3_HIP */
