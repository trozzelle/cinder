/*
 * Cinder: engine/kernels/quant_exl3.metal
 *
 * Native zero-copy 3-plane ExLlamaV3 (WeightFormat::Exl3) Metal kernels:
 *   plane 0  trellis  I16 OpaqueBlob [K/16, N_pad/16, 8 * halves]   circular 16x16 tile bitstreams
 *   plane 1  suh      F16 / BF16 / F32 InputVec  [K]                (per-expert stride, 0 = shared)
 *   plane 2  svh      F16 / BF16 / F32 OutputVec [R]  (N_pad == R)  or Tiled2D(128, 1) (N_pad > R)
 *
 *   y[t, r] = ( ( ( x[t] * suh ) H_K ) W_q H_N )[r] * svh[r] (+ bias[r]),   0 <= r < R
 *
 * with H_128 the orthonormal 128 x 128 Sylvester Walsh-Hadamard matrix (H_K / H_N apply it to
 * every 128-element K chunk / 128-column output block) and W_q[K, N_pad] decoded on the fly from
 * the trellis through the procedural 3inst / mcg / mul1 codebooks (bit-exact to quant_exl3.cpp).
 * No weight is ever dequantized into device scratch.
 *
 * The shared helpers (decode, codebook, FWHT, strip decoder, activation rotation, epilogue) are
 * compiled in both the Metal 3.1 library and, via CINDER_METAL4_COMPANION, the Metal 4 library
 * (metal4_quant_exl3.metal). The Metal 3.1 kernels below the guard use the simdgroup_matrix
 * engine of metal_mma.metal verbatim:
 *   matmul_exl3_gemv                       decode / Scalar path, 1 token per threadgroup row
 *   matmul_exl3_mma                        32 x 128 matrix-core prefill
 *   moe_gate_up_swiglu_exl3                per-token MoE gate + up + SwiGLU (separate or fused)
 *   moe_down_weighted_reduce_exl3          per-token MoE down + weighted reduce (no atomics)
 *   moe_grouped_gate_up_swiglu_exl3_mma    token-grouped MoE gate/up SwiGLU
 *   moe_grouped_down_exl3_mma              token-grouped MoE down
 * All of them run 128 threads (4 simdgroups) per threadgroup, one 128-column Hadamard block of
 * the output per threadgroup column.
 */
#ifndef CINDER_ENGINE_QUANT_EXL3_METAL
#define CINDER_ENGINE_QUANT_EXL3_METAL

constant uint EXL3_EPI_STORE  = 0u; /* Y = rotated result * svh + bias */
constant uint EXL3_EPI_SWIGLU = 1u; /* Y = silu(Y) * (rotated result * svh): 2nd half of grouped gate/up */

constant float EXL3_HADAMARD_SCALE = 0.08838834764831844f; /* 1 / sqrt(128) */

/* One EXL3 matrix (or expert slab) as consumed by the matrix-core drivers. */
struct Exl3Operand {
	device const ushort *trellis;       /* slab base, 4-byte aligned */
	device const uchar  *suh;           /* matching suh slab base */
	device const uchar  *svh;           /* matching svh slab base */
	uint                 suh_dtype;
	uint                 svh_dtype;
	uint                 halves;
	uint                 codebook;
	uint                 n_tiles_total; /* N_pad / 16: trellis tiles per K-tile row */
	uint                 col_off;       /* first element column of this projection inside the slab (fused up) */
};

inline Exl3Operand exl3_make_operand(device const uchar *trel,
				     device const uchar *suh,
				     device const uchar *svh,
				     ulong               trel_off,
				     ulong               suh_off,
				     ulong               svh_off,
				     uint                suh_dtype,
				     uint                svh_dtype,
				     uint                halves,
				     uint                codebook,
				     uint                n_tiles_total,
				     uint                col_off)
{
	Exl3Operand op;
	op.trellis       = (device const ushort *)(trel + trel_off);
	op.suh           = suh + suh_off;
	op.svh           = svh + svh_off;
	op.suh_dtype     = suh_dtype;
	op.svh_dtype     = svh_dtype;
	op.halves        = halves;
	op.codebook      = codebook;
	op.n_tiles_total = n_tiles_total;
	op.col_off       = col_off;
	return op;
}

/* -------------------------------------------------------------------------- */
/* Trellis bitstream decode                                                   */
/* -------------------------------------------------------------------------- */

/*
 * Stream position p (0..255) of the weight at row tk / column tn of a 16 x 16 tile:
 *   l = ((tn & 7) << 2) | ((tk >> 1) & 3),  j = ((tn >> 3) << 2) | (((tk >> 3) & 1) << 1) | (tk & 1)
 *   p = (l << 3) | j
 * The column part and the row part occupy disjoint bit fields, so p = col_part(tn) | row_part(tk).
 */
inline uint exl3_tile_pos_col(uint tn)
{
	return ((tn & 7u) << 5) | ((tn >> 3) << 2);
}

inline uint exl3_tile_pos_row(uint tk)
{
	return (((tk >> 1) & 3u) << 3) | (((tk >> 3) & 1u) << 1) | (tk & 1u);
}

/*
 * 16-bit trellis state of stream position p of one tile (8 * halves little-endian ushorts =
 * 4 * halves uint words forming a circular MSB-first bitstream of 128 * halves bits): the
 * window [start, start + 16) mod ring ending at E(p) = (p + 1) * bits (even halves) or
 * ((p + 1) * halves - ((p + 1) & 1)) / 2 (odd halves).
 */
inline uint exl3_decode_state(device const ushort *tile_u16, uint halves, uint p)
{
	device const uint *w32 = (device const uint *)tile_u16;
	const uint ring = 128u * halves;
	const uint q    = p + 1u;
	uint end;
	if ((halves & 1u) == 0u)
		end = q * (halves >> 1);
	else
		end = (q * halves - (q & 1u)) >> 1;
	const uint start   = (end >= 16u) ? (end - 16u) : (end + ring - 16u);
	const uint w_idx   = start >> 5;
	const uint bit_off = start & 31u;
	const uint a       = w32[w_idx];
	if (bit_off <= 16u)
		return (a >> (16u - bit_off)) & 0xFFFFu;
	const uint n32    = 4u * halves;
	const uint w_next = (w_idx + 1u == n32) ? 0u : (w_idx + 1u);
	const uint b      = w32[w_next];
	return ((a << (bit_off - 16u)) | (b >> (48u - bit_off))) & 0xFFFFu;
}

/*
 * Procedural codebook s -> FP16, bit-for-bit identical to exl3_codebook_f16_bits():
 *   3inst  x = s * 89226354 + 64248484      mcg  x = s * 0xCBAC1FED
 *          m = (x & 0x8FFF8FFF) ^ 0x3B603B60,  value = f16(m & 0xFFFF) + f16(m >> 16)
 *   mul1   x = s * 0x83DCD12D,  h = 1024 + sum of the 4 bytes of x,
 *          value = f16(h * f16(0x1EEE) + f16(0xC931))
 * Every intermediate is exact in FP32 (the FP16 sum of two operands with exponents in [-3, 0]
 * and the 22-bit mul1 product-sum), so each value is a single round-to-nearest-even.
 */
inline half exl3_codebook_half(uint s, uint codebook)
{
	if (codebook == 2u) {
		const uint x = s * 0x83DCD12Du;
		const uint h = 1024u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
		return half(float(h) * float(as_type<half>(ushort(0x1EEEu))) +
			    float(as_type<half>(ushort(0xC931u))));
	}
	const uint x = (codebook == 1u) ? (s * 0xCBAC1FEDu) : (s * 89226354u + 64248484u);
	const uint m = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
	return as_type<half>(ushort(m & 0xFFFFu)) + as_type<half>(ushort(m >> 16));
}

/* -------------------------------------------------------------------------- */
/* Orthonormal 128-point Walsh-Hadamard transforms                            */
/* -------------------------------------------------------------------------- */

/*
 * In-register FWHT of one 128-element vector spread over a simdgroup: lane `lane` holds the
 * elements 4 * lane + {0, 1, 2, 3}. Stages with stride 1 and 2 run inside the lane, strides
 * 4 .. 64 are lane-xor 1 .. 16 shuffles; the butterfly order equals exl3_fwht_128() so every
 * stage is the same FP32 add / subtract as the CPU oracle. No threadgroup barrier is needed,
 * but all 32 lanes must call it together.
 */
inline void exl3_fwht_128_simd(thread float (&v)[4], uint lane)
{
	const float a0 = v[0] + v[1];
	const float a1 = v[0] - v[1];
	const float a2 = v[2] + v[3];
	const float a3 = v[2] - v[3];
	v[0] = a0 + a2;
	v[2] = a0 - a2;
	v[1] = a1 + a3;
	v[3] = a1 - a3;
	#pragma unroll
	for (ushort mask = 1; mask < 32; mask = ushort(mask << 1)) {
		const bool lower = (lane & uint(mask)) == 0u;
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const float peer = simd_shuffle_xor(v[i], mask);
			v[i] = lower ? (v[i] + peer) : (peer - v[i]);
		}
	}
	#pragma unroll
	for (uint i = 0u; i < 4u; i++)
		v[i] *= EXL3_HADAMARD_SCALE;
}

/*
 * In-place FWHT of buf[0..127] across a 128-thread threadgroup (thread tid owns buf[tid],
 * written by the caller before the call). Barriers are internal: every thread must call it,
 * and all results are visible to all threads on return.
 */
inline void exl3_fwht_128_tg(threadgroup float *buf, uint tid)
{
	for (uint h = 1u; h < 128u; h <<= 1) {
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const float me   = buf[tid];
		const float peer = buf[tid ^ h];
		threadgroup_barrier(mem_flags::mem_threadgroup);
		buf[tid] = ((tid & h) == 0u) ? (me + peer) : (peer - me);
	}
	buf[tid] = buf[tid] * EXL3_HADAMARD_SCALE;
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

/* -------------------------------------------------------------------------- */
/* Matrix-core operand staging                                                */
/* -------------------------------------------------------------------------- */

/*
 * Decodes a strip of 2 K tiles (kt_base, kt_base + 1: BK = 32) x 4 N tiles (nt_base ..
 * nt_base + 3: BN = 64) of W_q straight into sh_W[n * LD + k] (n = 0..63, k = 0..31), the
 * transposed-B layout of metal_mma / metal4_mpp. Thread t of the 128 owns the k pair
 * (2 * (t & 15), +1) of rows n = (t >> 4) + 8 * it: a half2 store per row, 16 consecutive
 * threads covering one 64-byte row segment; the 16 weights of a thread come from the
 * contiguous 8-tile strip of the trellis.
 */
template <uint LD>
inline void exl3_decode_tile_strip_64(threadgroup half     *sh_W,
				      device const ushort *trellis,
				      uint                  kt_base,
				      uint                  nt_base,
				      uint                  n_tiles_total,
				      uint                  halves,
				      uint                  codebook,
				      uint                  tid)
{
	static_assert((LD & 1u) == 0u, "sh_W rows must stay 4-byte aligned for the half2 stores");
	const uint kp       = tid & 15u;
	const uint ktl      = kp >> 3;
	const uint pos_row  = exl3_tile_pos_row((kp & 7u) << 1);
	const ulong tile_us = ulong(8u * halves);
	#pragma unroll
	for (uint it = 0u; it < 8u; it++) {
		const uint n   = it * 8u + (tid >> 4);
		const uint ntl = n >> 4;
		const uint tn  = n & 15u;
		device const ushort *tile = trellis +
			(ulong(kt_base + ktl) * ulong(n_tiles_total) + ulong(nt_base + ntl)) * tile_us;
		const uint p0 = exl3_tile_pos_col(tn) | pos_row;
		const half w0 = exl3_codebook_half(exl3_decode_state(tile, halves, p0), codebook);
		const half w1 = exl3_codebook_half(exl3_decode_state(tile, halves, p0 | 1u), codebook);
		*(threadgroup half2 *)(sh_W + n * LD + 2u * kp) = half2(w0, w1);
	}
}

/* s[i] = suh[k0 + 4 * lane + i] */
inline void exl3_load_suh4(device const uchar *suh,
			   uint                suh_dtype,
			   uint                k0,
			   uint                lane,
			   thread float      (&s)[4])
{
	#pragma unroll
	for (uint i = 0u; i < 4u; i++)
		s[i] = read_plane_scalar_f32(suh, suh_dtype, ulong(k0 + 4u * lane + i));
}

/*
 * One simdgroup writes the rotated activation chunk x_rot = H_128 (x[k0 .. k0 + 127] * suh)
 * of one token into sh_x[0..127] (FP32).
 */
inline void exl3_rotate_x128(threadgroup float   *sh_x,
			     device const float  *x_k0,
			     device const uchar  *suh,
			     uint                 suh_dtype,
			     uint                 k0,
			     uint                 lane)
{
	float s[4];
	float v[4];
	exl3_load_suh4(suh, suh_dtype, k0, lane, s);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++)
		v[i] = x_k0[4u * lane + i] * s[i];
	exl3_fwht_128_simd(v, lane);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++)
		sh_x[4u * lane + i] = v[i];
}

/*
 * Matrix-core activation staging for one K macro-step (128 elements): each simdgroup rotates
 * ROWS_PER_SG token rows and writes them as FP16 into the four BK = 32 sub-tiles
 * sh_X[ks][row][LD] (ks = lane >> 3), so every k sub-step reads its A operand in place with
 * no re-staging copy. Rows >= M are zero. Tile geometry: MMA ROWS_PER_SG = 8 (32 rows,
 * TILE = 32 * MMA_LD, LD = MMA_LD); MPP ROWS_PER_SG = 16 (64 rows, TILE = 64 * 32, LD = 32).
 */
template <uint ROWS_PER_SG, uint TILE, uint LD>
inline void exl3_rotate_rows128(threadgroup half   *sh_X,
				device const float *X,
				uint                m0,
				uint                M,
				uint                K,
				uint                k0,
				thread float      (&s)[4],
				uint                sg,
				uint                lane)
{
	static_assert((TILE & 3u) == 0u && (LD & 3u) == 0u, "sh_X rows must stay 8-byte aligned for the half4 stores");
	#pragma unroll
	for (uint rr = 0u; rr < ROWS_PER_SG; rr++) {
		const uint r = sg * ROWS_PER_SG + rr;
		const uint m = m0 + r;
		float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		if (m < M) {
			device const float *xr = X + ulong(m) * ulong(K) + ulong(k0 + 4u * lane);
			#pragma unroll
			for (uint i = 0u; i < 4u; i++)
				v[i] = xr[i] * s[i];
			exl3_fwht_128_simd(v, lane);
		}
		threadgroup half4 *dst =
			(threadgroup half4 *)(sh_X + (lane >> 3) * TILE + r * LD + (lane & 7u) * 4u);
		*dst = half4(half(v[0]), half(v[1]), half(v[2]), half(v[3]));
	}
}

/*
 * Matrix-core epilogue for 32 rows of the 128-column output block: sh_C holds the
 * pre-rotation FP32 accumulators [32][128] (row r of the tile = tile row row_base + r). Each
 * simdgroup finishes 8 rows: H_N via exl3_fwht_128_simd, * svh, then
 *   EXL3_EPI_STORE   Y[m, col] = y + bias[col]
 *   EXL3_EPI_SWIGLU  Y[m, col] = silu(Y[m, col]) * y          (Y holds the gate half)
 * Rows >= M and columns >= R are never written. Every element is owned by one thread in
 * every call, so the SwiGLU read-back needs no further synchronisation.
 */
inline void exl3_epilogue_rows(threadgroup const float    *sh_C,
			       uint                        row_base,
			       uint                        M,
			       uint                        n0,
			       uint                        R,
			       thread const Exl3Operand   &op,
			       device float               *Y,
			       device const float         *bias,
			       uint                        has_bias,
			       uint                        epi_mode,
			       uint                        sg,
			       uint                        lane)
{
	float sv[4];
	float bv[4];
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint col = n0 + 4u * lane + i;
		sv[i] = read_plane_scalar_f32(op.svh, op.svh_dtype, ulong(op.col_off + col));
		bv[i] = (has_bias != 0u && col < R) ? bias[col] : 0.0f;
	}
	#pragma unroll
	for (uint rr = 0u; rr < 8u; rr++) {
		const uint r = sg * 8u + rr;
		const uint m = row_base + r;
		if (m < M) {
			float v[4];
			#pragma unroll
			for (uint i = 0u; i < 4u; i++)
				v[i] = sh_C[r * 128u + 4u * lane + i];
			exl3_fwht_128_simd(v, lane);
			#pragma unroll
			for (uint i = 0u; i < 4u; i++) {
				const uint col = n0 + 4u * lane + i;
				if (col < R) {
					const float y = v[i] * sv[i];
					device float *dst = Y + ulong(m) * ulong(R) + ulong(col);
					*dst = (epi_mode == EXL3_EPI_SWIGLU) ? (silu_f32(*dst) * y) : (y + bv[i]);
				}
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Scalar GEMV building blocks: one thread owns one output column of the block */
/* -------------------------------------------------------------------------- */

/* acc += sum over tk of W_q[16 * kt + tk][16 * nt + tn] * x16[tk] */
inline float exl3_tile_col_fma(device const ushort *trellis,
			       uint                  kt,
			       uint                  nt,
			       uint                  n_tiles_total,
			       uint                  tn,
			       uint                  halves,
			       uint                  codebook,
			       threadgroup const float *x16,
			       float                 acc)
{
	device const ushort *tile = trellis +
		(ulong(kt) * ulong(n_tiles_total) + ulong(nt)) * ulong(8u * halves);
	const uint pos_col = exl3_tile_pos_col(tn);
	#pragma unroll
	for (uint tk = 0u; tk < 16u; tk++) {
		const half w = exl3_codebook_half(
			exl3_decode_state(tile, halves, pos_col | exl3_tile_pos_row(tk)), codebook);
		acc = fma(float(w), x16[tk], acc);
	}
	return acc;
}

/* acc += the contribution of the 128 K elements starting at tile row kt0 (8 K tiles). */
inline float exl3_col_macro_step(device const ushort   *trellis,
				 uint                    kt0,
				 uint                    nt,
				 uint                    n_tiles_total,
				 uint                    tn,
				 uint                    halves,
				 uint                    codebook,
				 threadgroup const float *sh_x,
				 float                   acc)
{
	for (uint kk = 0u; kk < 8u; kk++)
		acc = exl3_tile_col_fma(trellis, kt0 + kk, nt, n_tiles_total, tn, halves, codebook,
					sh_x + 16u * kk, acc);
	return acc;
}

/* Both Metal 3.1 MMA and Metal 4 MPP indirect grouped-MoE kernels remap moe_group_tokens's
 * 64-column indirect grid (grid.x = ceil(R / METAL_MATMUL_BN)) onto EXL3's 128-column Hadamard
 * blocks by keeping even tgid.x and advancing n0 = (tgid.x >> 1) * 128. */
static_assert(2u * METAL_MATMUL_BN == 128u,
	      "EXL3 indirect grouped MoE assumes moe_group_tokens uses 64-column tiles");

#ifndef CINDER_METAL4_COMPANION

/* -------------------------------------------------------------------------- */
/* 1. matmul_exl3_gemv: decode / Scalar path                                  */
/*    Grid: (N_pad / 128, n_tokens, 1) TGs, 128 threads (4 simdgroups)        */
/* -------------------------------------------------------------------------- */

kernel void matmul_exl3_gemv(device const float            *X       [[buffer(0)]],
			     device const uchar            *trellis [[buffer(1)]],
			     device const uchar            *suh     [[buffer(2)]],
			     device const uchar            *svh     [[buffer(3)]],
			     device const float            *bias    [[buffer(4)]],
			     device float                  *Y       [[buffer(5)]],
			     constant MetalExl3MatmulParams &p      [[buffer(6)]],
			     uint2 tgid                             [[threadgroup_position_in_grid]],
			     uint  tid                              [[thread_index_in_threadgroup]],
			     uint  sg                               [[simdgroup_index_in_threadgroup]],
			     uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup float sh_x[128];
	threadgroup float sh_z[128];

	const uint n0 = tgid.x * 128u;
	const uint t  = tgid.y;
	if (n0 >= p.N_pad || t >= p.n_tokens)
		return;

	device const float  *xt  = X + ulong(t) * ulong(p.K);
	device const ushort *trl = (device const ushort *)trellis;
	const uint ntn = p.N_pad >> 4;
	const uint nt  = (n0 >> 4) + (tid >> 4);
	const uint tn  = tid & 15u;

	float z = 0.0f;
	for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
		if (sg == 0u)
			exl3_rotate_x128(sh_x, xt + k0, suh, p.suh_dtype, k0, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		z = exl3_col_macro_step(trl, k0 >> 4, nt, ntn, tn, p.halves, p.codebook, sh_x, z);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	sh_z[tid] = z;
	exl3_fwht_128_tg(sh_z, tid);
	const uint col = n0 + tid;
	if (col < p.R) {
		const float bv = (p.has_bias != 0u) ? bias[col] : 0.0f;
		Y[ulong(t) * ulong(p.R) + ulong(col)] =
			sh_z[tid] * read_plane_scalar_f32(svh, p.svh_dtype, ulong(col)) + bv;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Metal 3.1 simdgroup_matrix GEMM driver: 32 tokens x 128 columns         */
/*    TG memory 16 KiB: rotated activations [4][32][MMA_LD] + decoded weights */
/*    [64][MMA_LD] (FP16), aliased by the FP32 [32][128] epilogue tile.       */
/* -------------------------------------------------------------------------- */

constant uint EXL3_MMA_A_TILE      = MMA_BM * MMA_LD; /* one BK = 32 activation sub-tile (halves) */
constant uint EXL3_MMA_SMEM_FLOATS = 32u * 128u;

static_assert((4u * MMA_BM * MMA_LD + 64u * MMA_LD) * 2u <= 32u * 128u * 4u,
	      "EXL3 MMA K-loop tiles must fit the 16 KiB threadgroup block shared with the epilogue");

inline void exl3_mma_gemm_block128(thread const Exl3Operand &op,
				   device const float       *X,
				   uint                      m0,
				   uint                      M,
				   uint                      K,
				   uint                      n0,
				   uint                      R,
				   device float             *Y,
				   device const float       *bias,
				   uint                      has_bias,
				   uint                      epi_mode,
				   threadgroup float        *sh_mem,
				   uint                      tid,
				   uint                      sg,
				   uint                      lane)
{
	threadgroup half *sh_X = (threadgroup half *)sh_mem;
	threadgroup half *sh_B = sh_X + 4u * EXL3_MMA_A_TILE;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;
	const uint nt0  = (op.col_off + n0) >> 4;

	simdgroup_float8x8 acc_L[2][4];
	simdgroup_float8x8 acc_R[2][4];
	metal_mma_zero_acc(acc_L);
	metal_mma_zero_acc(acc_R);

	for (uint k0 = 0u; k0 < K; k0 += 128u) {
		float s[4];
		exl3_load_suh4(op.suh, op.suh_dtype, k0, lane, s);
		exl3_rotate_rows128<8u, EXL3_MMA_A_TILE, MMA_LD>(sh_X, X, m0, M, K, k0, s, sg, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		for (uint ks = 0u; ks < 4u; ks++) {
			const uint kt = (k0 >> 4) + 2u * ks;
			exl3_decode_tile_strip_64<MMA_LD>(sh_B, op.trellis, kt, nt0, op.n_tiles_total,
							  op.halves, op.codebook, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep<half>(sh_X + ks * EXL3_MMA_A_TILE, sh_B, acc_L, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			exl3_decode_tile_strip_64<MMA_LD>(sh_B, op.trellis, kt, nt0 + 4u, op.n_tiles_total,
							  op.halves, op.codebook, tid);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep<half>(sh_X + ks * EXL3_MMA_A_TILE, sh_B, acc_R, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}

	/* every simdgroup has finished reading sh_X / sh_B before sh_C aliases them */
	threadgroup_barrier(mem_flags::mem_threadgroup);
	threadgroup float *sh_C = sh_mem;
	#pragma unroll
	for (uint i = 0u; i < 2u; i++) {
		#pragma unroll
		for (uint j = 0u; j < 4u; j++) {
			threadgroup float *dst = sh_C + (sg_m * 16u + i * 8u) * 128u + sg_n * 32u + j * 8u;
			simdgroup_store(acc_L[i][j], dst, 128);
			simdgroup_store(acc_R[i][j], dst + 64u, 128);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	exl3_epilogue_rows(sh_C, m0, M, n0, R, op, Y, bias, has_bias, epi_mode, sg, lane);
}

/* -------------------------------------------------------------------------- */
/* 3. matmul_exl3_mma: prefill (n_tokens >= kWmmaMinTokens)                   */
/*    Grid: (N_pad / 128, ceil(n_tokens / 32), 1) TGs, 128 threads            */
/* -------------------------------------------------------------------------- */

kernel void matmul_exl3_mma(device const float            *X       [[buffer(0)]],
			    device const uchar            *trellis [[buffer(1)]],
			    device const uchar            *suh     [[buffer(2)]],
			    device const uchar            *svh     [[buffer(3)]],
			    device const float            *bias    [[buffer(4)]],
			    device float                  *Y       [[buffer(5)]],
			    constant MetalExl3MatmulParams &p      [[buffer(6)]],
			    uint2 tgid                             [[threadgroup_position_in_grid]],
			    uint  tid                              [[thread_index_in_threadgroup]],
			    uint  sg                               [[simdgroup_index_in_threadgroup]],
			    uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup float4 sh_mem4[EXL3_MMA_SMEM_FLOATS / 4u];
	const uint n0 = tgid.x * 128u;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.N_pad || m0 >= p.n_tokens)
		return;
	const Exl3Operand op = exl3_make_operand(trellis, suh, svh, 0ul, 0ul, 0ul,
						 p.suh_dtype, p.svh_dtype, p.halves, p.codebook,
						 p.N_pad >> 4, 0u);
	exl3_mma_gemm_block128(op, X, m0, p.n_tokens, p.K, n0, p.R, Y, bias, p.has_bias,
			       EXL3_EPI_STORE, (threadgroup float *)sh_mem4, tid, sg, lane);
}

/* -------------------------------------------------------------------------- */
/* 4. moe_gate_up_swiglu_exl3: separate or fused (128-aligned) gate + up      */
/*    Grid: (ceil(d_ff_exp / 128), n_tokens * top_k, 1) TGs, 128 threads      */
/* -------------------------------------------------------------------------- */

kernel void moe_gate_up_swiglu_exl3(device const float            *X          [[buffer(0)]],
				    device const uchar            *gate_trel  [[buffer(1)]],
				    device const uchar            *gate_suh   [[buffer(2)]],
				    device const uchar            *gate_svh   [[buffer(3)]],
				    device const uchar            *up_trel    [[buffer(4)]],
				    device const uchar            *up_suh     [[buffer(5)]],
				    device const uchar            *up_svh     [[buffer(6)]],
				    device const int              *expert_ids [[buffer(7)]],
				    device float                  *moe_act    [[buffer(8)]],
				    constant MetalExl3MoeParams   &p          [[buffer(9)]],
				    uint2 tgid                                [[threadgroup_position_in_grid]],
				    uint  tid                                 [[thread_index_in_threadgroup]],
				    uint  sg                                  [[simdgroup_index_in_threadgroup]],
				    uint  lane                                [[thread_index_in_simdgroup]])
{
	threadgroup float sh_xg[128];
	threadgroup float sh_xu[128];
	threadgroup float sh_zg[128];
	threadgroup float sh_zu[128];

	const uint n0 = tgid.x * 128u;
	const uint tk = tgid.y;
	if (n0 >= p.R || tk >= p.n_tokens * p.top_k)
		return;
	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const ulong le      = ulong(uint(eid) - p.exp_start);
	const uint  col_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	const uint  ntn     = p.N_pad >> 4;
	const Exl3Operand g = exl3_make_operand(gate_trel, gate_suh, gate_svh,
						le * p.gate_trel_stride, le * p.gate_suh_stride,
						le * p.gate_svh_stride, p.gate_suh_dtype, p.gate_svh_dtype,
						p.gate_halves, p.gate_codebook, ntn, 0u);
	const Exl3Operand u = exl3_make_operand(up_trel, up_suh, up_svh,
						le * p.up_trel_stride, le * p.up_suh_stride,
						le * p.up_svh_stride, p.up_suh_dtype, p.up_svh_dtype,
						p.up_halves, p.up_codebook, ntn, col_off);

	device const float *xt = X + ulong(tk / p.top_k) * ulong(p.K);
	const uint tn   = tid & 15u;
	const uint nt_g = (n0 >> 4) + (tid >> 4);
	const uint nt_u = ((n0 + col_off) >> 4) + (tid >> 4);

	float zg = 0.0f;
	float zu = 0.0f;
	for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
		if (sg == 0u)
			exl3_rotate_x128(sh_xg, xt + k0, g.suh, g.suh_dtype, k0, lane);
		else if (sg == 1u)
			exl3_rotate_x128(sh_xu, xt + k0, u.suh, u.suh_dtype, k0, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		zg = exl3_col_macro_step(g.trellis, k0 >> 4, nt_g, ntn, tn, g.halves, g.codebook, sh_xg, zg);
		zu = exl3_col_macro_step(u.trellis, k0 >> 4, nt_u, ntn, tn, u.halves, u.codebook, sh_xu, zu);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	sh_zg[tid] = zg;
	exl3_fwht_128_tg(sh_zg, tid);
	sh_zu[tid] = zu;
	exl3_fwht_128_tg(sh_zu, tid);
	const uint col = n0 + tid;
	if (col < p.R) {
		const float gv = sh_zg[tid] * read_plane_scalar_f32(g.svh, g.svh_dtype, ulong(col));
		const float uv = sh_zu[tid] * read_plane_scalar_f32(u.svh, u.svh_dtype, ulong(col + col_off));
		moe_act[ulong(tk) * ulong(p.R) + ulong(col)] = silu_f32(gv) * uv;
	}
}

/* -------------------------------------------------------------------------- */
/* 5. moe_down_weighted_reduce_exl3: down projection + weighted sum over slots */
/*    Grid: (ceil(d_model / 128), n_tokens, 1) TGs, 128 threads. Each output   */
/*    column block is owned by one threadgroup, so there are no atomics.       */
/* -------------------------------------------------------------------------- */

kernel void moe_down_weighted_reduce_exl3(device const float            *moe_act        [[buffer(0)]],
					  device const uchar            *down_trel      [[buffer(1)]],
					  device const uchar            *down_suh       [[buffer(2)]],
					  device const uchar            *down_svh       [[buffer(3)]],
					  device const int              *expert_ids     [[buffer(4)]],
					  device const float            *expert_weights [[buffer(5)]],
					  device float                  *out            [[buffer(6)]],
					  constant MetalExl3MoeParams   &p              [[buffer(7)]],
					  uint2 tgid                                    [[threadgroup_position_in_grid]],
					  uint  tid                                     [[thread_index_in_threadgroup]],
					  uint  sg                                      [[simdgroup_index_in_threadgroup]],
					  uint  lane                                    [[thread_index_in_simdgroup]])
{
	threadgroup float sh_x[128];
	threadgroup float sh_z[128];

	const uint n0 = tgid.x * 128u;
	const uint t  = tgid.y;
	if (n0 >= p.R || t >= p.n_tokens)
		return;

	const uint ntn = p.N_pad >> 4;
	const uint nt  = (n0 >> 4) + (tid >> 4);
	const uint tn  = tid & 15u;
	const uint col = n0 + tid;

	float acc = 0.0f;
	for (uint s = 0u; s < p.top_k; s++) {
		const ulong tk  = ulong(t) * ulong(p.top_k) + ulong(s);
		const int   eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const ulong le = ulong(uint(eid) - p.exp_start);
		const Exl3Operand d = exl3_make_operand(down_trel, down_suh, down_svh,
							le * p.gate_trel_stride, le * p.gate_suh_stride,
							le * p.gate_svh_stride, p.gate_suh_dtype,
							p.gate_svh_dtype, p.gate_halves, p.gate_codebook, ntn, 0u);
		device const float *act = moe_act + tk * ulong(p.K);

		float z = 0.0f;
		for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
			if (sg == 0u)
				exl3_rotate_x128(sh_x, act + k0, d.suh, d.suh_dtype, k0, lane);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			z = exl3_col_macro_step(d.trellis, k0 >> 4, nt, ntn, tn, d.halves, d.codebook, sh_x, z);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
		sh_z[tid] = z;
		exl3_fwht_128_tg(sh_z, tid);
		const float dv = sh_z[tid] * read_plane_scalar_f32(d.svh, d.svh_dtype, ulong(col));
		acc = fma(dv, expert_weights[tk], acc);
		/* sh_z is rewritten by the next slot */
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (col < p.R)
		out[ulong(t) * ulong(p.R) + ulong(col)] = acc;
}

/* -------------------------------------------------------------------------- */
/* Token-grouped MoE GEMMs (indirect dispatch, one tile of <= 32 rows of one   */
/* local expert per threadgroup). moe_group_tokens sizes the grid for 64-column */
/* tiles; EXL3 blocks are 128 columns wide, so the odd x threadgroups exit and  */
/* the even ones cover 128 columns each. The down weight rides in the gate_*    */
/* fields of MetalExl3MoeGroupedParams.                                         */
/* -------------------------------------------------------------------------- */

kernel void moe_grouped_gate_up_swiglu_exl3_mma(
		device const float                *sorted_x   [[buffer(0)]],
		device const uchar                *gate_trel  [[buffer(1)]],
		device const uchar                *gate_suh   [[buffer(2)]],
		device const uchar                *gate_svh   [[buffer(3)]],
		device const uchar                *up_trel    [[buffer(4)]],
		device const uchar                *up_suh     [[buffer(5)]],
		device const uchar                *up_svh     [[buffer(6)]],
		device const MetalMoeTileDesc     *tile_map   [[buffer(7)]],
		device float                      *sorted_act [[buffer(8)]],
		constant MetalExl3MoeGroupedParams &p         [[buffer(9)]],
		uint2 tgid                                     [[threadgroup_position_in_grid]],
		uint  tid                                      [[thread_index_in_threadgroup]],
		uint  sg                                       [[simdgroup_index_in_threadgroup]],
		uint  lane                                     [[thread_index_in_simdgroup]])
{
	threadgroup float4 sh_mem4[EXL3_MMA_SMEM_FLOATS / 4u];
	if ((tgid.x & 1u) != 0u)
		return;
	const uint n0 = (tgid.x >> 1) * 128u;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	const ulong le      = ulong(td.local_exp);
	const uint  col_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	const uint  ntn     = p.N_pad >> 4;
	const Exl3Operand g = exl3_make_operand(gate_trel, gate_suh, gate_svh,
						le * p.gate_trel_stride, le * p.gate_suh_stride,
						le * p.gate_svh_stride, p.gate_suh_dtype, p.gate_svh_dtype,
						p.gate_halves, p.gate_codebook, ntn, 0u);
	const Exl3Operand u = exl3_make_operand(up_trel, up_suh, up_svh,
						le * p.up_trel_stride, le * p.up_suh_stride,
						le * p.up_svh_stride, p.up_suh_dtype, p.up_svh_dtype,
						p.up_halves, p.up_codebook, ntn, col_off);
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device float       *Yt = sorted_act + ulong(td.m_start) * ulong(p.R);
	threadgroup float  *sh_mem = (threadgroup float *)sh_mem4;

	/* gate half -> sorted_act, then up half fuses silu(gate) * up in place (same thread, same element) */
	exl3_mma_gemm_block128(g, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_STORE,
			       sh_mem, tid, sg, lane);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	exl3_mma_gemm_block128(u, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_SWIGLU,
			       sh_mem, tid, sg, lane);
}

kernel void moe_grouped_down_exl3_mma(
		device const float                *sorted_act [[buffer(0)]],
		device const uchar                *down_trel  [[buffer(1)]],
		device const uchar                *down_suh   [[buffer(2)]],
		device const uchar                *down_svh   [[buffer(3)]],
		device const MetalMoeTileDesc     *tile_map   [[buffer(4)]],
		device float                      *sorted_out [[buffer(5)]],
		constant MetalExl3MoeGroupedParams &p         [[buffer(6)]],
		uint2 tgid                                     [[threadgroup_position_in_grid]],
		uint  tid                                      [[thread_index_in_threadgroup]],
		uint  sg                                       [[simdgroup_index_in_threadgroup]],
		uint  lane                                     [[thread_index_in_simdgroup]])
{
	threadgroup float4 sh_mem4[EXL3_MMA_SMEM_FLOATS / 4u];
	if ((tgid.x & 1u) != 0u)
		return;
	const uint n0 = (tgid.x >> 1) * 128u;
	if (n0 >= p.R)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];

	const ulong le = ulong(td.local_exp);
	const Exl3Operand d = exl3_make_operand(down_trel, down_suh, down_svh,
						le * p.gate_trel_stride, le * p.gate_suh_stride,
						le * p.gate_svh_stride, p.gate_suh_dtype, p.gate_svh_dtype,
						p.gate_halves, p.gate_codebook, p.N_pad >> 4, 0u);
	device const float *Xt = sorted_act + ulong(td.m_start) * ulong(p.K);
	device float       *Yt = sorted_out + ulong(td.m_start) * ulong(p.R);
	exl3_mma_gemm_block128(d, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_STORE,
			       (threadgroup float *)sh_mem4, tid, sg, lane);
}

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_EXL3_METAL */
