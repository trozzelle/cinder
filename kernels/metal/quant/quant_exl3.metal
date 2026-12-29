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
 *   matmul_exl3_gemv_splitk / _reduce      deterministic 2-pass Split-K decode GEMV (128 / 32 threads)
 *   matmul_exl3_mma                        32 x 128 matrix-core prefill
 *   moe_gate_up_swiglu_exl3                per-token MoE gate + up + SwiGLU (separate or fused)
 *   moe_gate_up_exl3_partial / _reduce     deterministic 2-pass Split-K MoE gate/up (128 / 32 threads)
 *   moe_down_weighted_reduce_exl3          single-pass MoE down + weighted reduce fallback (no atomics)
 *   moe_down_exl3_partial / _reduce        top_k-parallel + Split-K MoE down (128 / 32 threads)
 *   moe_grouped_gate_up_swiglu_exl3_mma    token-grouped MoE gate/up SwiGLU
 *   moe_grouped_down_exl3_mma              token-grouped MoE down
 * Compute kernels run 128 threads (4 simdgroups) per 128-column Hadamard block; Split-K reduction
 * kernels run 32 threads (1 simdgroup) with zero threadgroup barriers.
 */
#ifndef CINDER_ENGINE_QUANT_EXL3_METAL
#define CINDER_ENGINE_QUANT_EXL3_METAL

constant uint EXL3_EPI_STORE  = 0u; /* Y = rotated result * svh + bias */
constant uint EXL3_EPI_SWIGLU = 1u; /* Y = silu(Y) * (rotated result * svh): 2nd half of grouped gate/up */

constant float EXL3_HADAMARD_SCALE = 0.08838834764831844f; /* 1 / sqrt(128) */

/* Optional compile-time specialization constants (bound via MTLFunctionConstantValues). */
constant uint EXL3_FC_HALVES       [[function_constant(0)]];
constant uint EXL3_FC_CODEBOOK     [[function_constant(1)]];
constant bool EXL3_HAS_FC_HALVES   = is_function_constant_defined(EXL3_FC_HALVES);
constant bool EXL3_HAS_FC_CODEBOOK = is_function_constant_defined(EXL3_FC_CODEBOOK);

inline uint exl3_resolve_halves(uint runtime_halves)
{
	return (EXL3_HAS_FC_HALVES && EXL3_FC_HALVES != 0u) ? EXL3_FC_HALVES : runtime_halves;
}

inline uint exl3_resolve_codebook(uint runtime_codebook)
{
	return (EXL3_HAS_FC_CODEBOOK && EXL3_FC_CODEBOOK <= 2u) ? EXL3_FC_CODEBOOK : runtime_codebook;
}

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
/* Coalesced 32-lane dq8 tile staging & register bit-window decoder           */
/*                                                                            */
/* Stream position p = (lane << 3) | j (lane = 0..31, j = 0..7) maps to:      */
/*   tk = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1)                       */
/*   tn = (lane >> 2) + 8 * (j >> 2)                                          */
/* All 8 consecutive states of one lane occupy one contiguous window of       */
/* 16 + delta(7) bits (<= 72 bits) inside the 128 * halves-bit tile ring,     */
/* with bit offset delta(j) = (j * halves + (j & 1)) >> 1 for BOTH even and   */
/* odd halves. The 32 lanes of a simdgroup load the 4 * halves uint32 words   */
/* of a tile coalesced (1 load/lane for halves <= 8, 2 for halves > 8) and    */
/* gather their 3..4 words via simd_shuffle with zero threadgroup barriers.   */
/* -------------------------------------------------------------------------- */

struct Exl3LaneDesc {
	uint w0;
	uint w1;
	uint w2;
	uint w3;
	uint bit_off;
};

inline Exl3LaneDesc exl3_make_lane_desc(uint halves, uint lane)
{
	const uint n32  = 4u * halves;
	const uint ring = 128u * halves;
	const uint q    = 8u * lane + 1u; /* p = 8 * lane; q = p + 1 is always odd */
	const uint end0 = ((halves & 1u) == 0u) ? (q * (halves >> 1)) : ((q * halves - 1u) >> 1);
	const uint st0  = (end0 >= 16u) ? (end0 - 16u) : (end0 + ring - 16u);
	Exl3LaneDesc d;
	d.w0      = st0 >> 5;
	d.bit_off = st0 & 31u;
	d.w1      = (d.w0 + 1u == n32) ? 0u : (d.w0 + 1u);
	d.w2      = (d.w1 + 1u == n32) ? 0u : (d.w1 + 1u);
	d.w3      = (d.w2 + 1u == n32) ? 0u : (d.w2 + 1u);
	return d;
}

inline void exl3_dq8_load_bits(device const uint *tile_w32,
			       uint               halves,
			       uint               lane,
			       Exl3LaneDesc       d,
			       thread uint       &s0,
			       thread uint       &s1,
			       thread uint       &s2)
{
	const uint n32 = 4u * halves;
	uint a0, a1, a2, a3;
	if (halves <= 8u) {
		const uint raw = (lane < n32) ? tile_w32[lane] : 0u;
		a0 = simd_shuffle(raw, ushort(d.w0));
		a1 = simd_shuffle(raw, ushort(d.w1));
		a2 = (halves > 4u) ? simd_shuffle(raw, ushort(d.w2)) : 0u;
		a3 = 0u;
	} else {
		const uint raw0 = tile_w32[lane];
		const uint raw1 = (lane + 32u < n32) ? tile_w32[lane + 32u] : 0u;
		const ushort l0 = ushort(d.w0 & 31u);
		const ushort l1 = ushort(d.w1 & 31u);
		const ushort l2 = ushort(d.w2 & 31u);
		const uint r0_0 = simd_shuffle(raw0, l0);
		const uint r1_0 = simd_shuffle(raw1, l0);
		a0 = (d.w0 < 32u) ? r0_0 : r1_0;
		const uint r0_1 = simd_shuffle(raw0, l1);
		const uint r1_1 = simd_shuffle(raw1, l1);
		a1 = (d.w1 < 32u) ? r0_1 : r1_1;
		const uint r0_2 = simd_shuffle(raw0, l2);
		const uint r1_2 = simd_shuffle(raw1, l2);
		a2 = (d.w2 < 32u) ? r0_2 : r1_2;
		if (halves >= 14u) {
			const ushort l3 = ushort(d.w3 & 31u);
			const uint r0_3 = simd_shuffle(raw0, l3);
			const uint r1_3 = simd_shuffle(raw1, l3);
			a3 = (d.w3 < 32u) ? r0_3 : r1_3;
		} else {
			a3 = 0u;
		}
	}
	if (d.bit_off == 0u) {
		s0 = a0;
		s1 = a1;
		s2 = a2;
	} else {
		const uint rsh = 32u - d.bit_off;
		s0 = (a0 << d.bit_off) | (a1 >> rsh);
		s1 = (a1 << d.bit_off) | (a2 >> rsh);
		s2 = (halves >= 14u) ? ((a2 << d.bit_off) | (a3 >> rsh)) : 0u;
	}
}

inline uint exl3_extract_u16(uint s0, uint s1, uint s2, uint bit_pos)
{
	if (bit_pos <= 16u)
		return (s0 >> (16u - bit_pos)) & 0xFFFFu;
	if (bit_pos < 32u)
		return ((s0 << (bit_pos - 16u)) | (s1 >> (48u - bit_pos))) & 0xFFFFu;
	const uint bp = bit_pos - 32u;
	if (bp <= 16u)
		return (s1 >> (16u - bp)) & 0xFFFFu;
	return ((s1 << (bp - 16u)) | (s2 >> (48u - bp))) & 0xFFFFu;
}

inline void exl3_dq8_tile_fma(device const uint *tile_w32,
			      uint               halves,
			      uint               codebook,
			      uint               lane,
			      Exl3LaneDesc       desc,
			      float              x0,
			      float              x1,
			      float              x2,
			      float              x3,
			      thread float      &acc_lo,
			      thread float      &acc_hi)
{
	uint s0, s1, s2;
	exl3_dq8_load_bits(tile_w32, halves, lane, desc, s0, s1, s2);
	const float xs[4] = {x0, x1, x2, x3};
	if (halves <= 12u) {
		const ulong buf64 = (ulong(s0) << 32) | ulong(s1);
		#pragma unroll
		for (uint j = 0u; j < 4u; j++) {
			const uint bp = (j * halves + (j & 1u)) >> 1;
			const half w  = exl3_codebook_half(uint((buf64 >> (48u - bp)) & 0xFFFFul), codebook);
			acc_lo = fma(float(w), xs[j], acc_lo);
		}
		#pragma unroll
		for (uint j = 0u; j < 4u; j++) {
			const uint jj = j + 4u;
			const uint bp = (jj * halves + (jj & 1u)) >> 1;
			const half w  = exl3_codebook_half(uint((buf64 >> (48u - bp)) & 0xFFFFul), codebook);
			acc_hi = fma(float(w), xs[j], acc_hi);
		}
		return;
	}
	#pragma unroll
	for (uint j = 0u; j < 4u; j++) {
		const uint bp = (j * halves + (j & 1u)) >> 1;
		const half w  = exl3_codebook_half(exl3_extract_u16(s0, s1, s2, bp), codebook);
		acc_lo = fma(float(w), xs[j], acc_lo);
	}
	#pragma unroll
	for (uint j = 0u; j < 4u; j++) {
		const uint jj = j + 4u;
		const uint bp = (jj * halves + (jj & 1u)) >> 1;
		const half w  = exl3_codebook_half(exl3_extract_u16(s0, s1, s2, bp), codebook);
		acc_hi = fma(float(w), xs[j], acc_hi);
	}
}

/* Reduces a simdgroup's 2-tile (32-column) lane accumulators across the 4 K-lanes
 * (lane & 3) and writes the 32 contiguous columns into sh_z[sg * 32 .. sg * 32 + 31]. */
inline void exl3_dq8_reduce_pair_to_sh(threadgroup float *sh_z,
				       uint               sg,
				       uint               lane,
				       float              acc0_lo,
				       float              acc0_hi,
				       float              acc1_lo,
				       float              acc1_hi)
{
	acc0_lo += simd_shuffle_xor(acc0_lo, 1);
	acc0_lo += simd_shuffle_xor(acc0_lo, 2);
	acc0_hi += simd_shuffle_xor(acc0_hi, 1);
	acc0_hi += simd_shuffle_xor(acc0_hi, 2);
	acc1_lo += simd_shuffle_xor(acc1_lo, 1);
	acc1_lo += simd_shuffle_xor(acc1_lo, 2);
	acc1_hi += simd_shuffle_xor(acc1_hi, 1);
	acc1_hi += simd_shuffle_xor(acc1_hi, 2);
	const uint k_grp = lane & 3u;
	const uint tn_lo = lane >> 2;
	float val;
	if (k_grp == 0u)      val = acc0_lo;
	else if (k_grp == 1u) val = acc0_hi;
	else if (k_grp == 2u) val = acc1_lo;
	else                  val = acc1_hi;
	sh_z[sg * 32u + k_grp * 8u + tn_lo] = val;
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
 * transposed-B layout of metal_mma / metal4_mpp. Each of the 4 simdgroups decodes 2 tiles
 * via coalesced 32-lane dq8 register staging and emits 4 aligned half2 stores per lane.
 */
template <uint LD>
inline void exl3_decode_tile_strip_64(threadgroup half     *sh_W,
				      device const ushort *trellis,
				      uint                  kt_base,
				      uint                  nt_base,
				      uint                  n_tiles_total,
				      uint                  halves,
				      uint                  codebook,
				      Exl3LaneDesc          desc,
				      uint                  sg,
				      uint                  lane)
{
	static_assert((LD & 1u) == 0u, "sh_W rows must stay 4-byte aligned for the half2 stores");
	device const uint *trl_u32 = (device const uint *)trellis;
	const ulong tile_u32 = ulong(4u * halves);
	const uint k_base    = (lane & 3u) << 1;
	const uint tn_lo     = lane >> 2;
	const uint tn_hi     = tn_lo + 8u;
	const uint ktl       = sg >> 1;
	const uint ntl_base  = (sg & 1u) << 1;
	#pragma unroll
	for (uint it = 0u; it < 2u; it++) {
		const uint ntl = ntl_base + it;
		device const uint *tile = trl_u32 +
			(ulong(kt_base + ktl) * ulong(n_tiles_total) + ulong(nt_base + ntl)) * tile_u32;
		uint s0, s1, s2;
		exl3_dq8_load_bits(tile, halves, lane, desc, s0, s1, s2);
		half w[8];
		#pragma unroll
		for (uint j = 0u; j < 8u; j++) {
			const uint bp = (j * halves + (j & 1u)) >> 1;
			w[j] = exl3_codebook_half(exl3_extract_u16(s0, s1, s2, bp), codebook);
		}
		const uint k_lo = ktl * 16u + k_base;
		const uint n_lo = ntl * 16u + tn_lo;
		const uint n_hi = ntl * 16u + tn_hi;
		*(threadgroup half2 *)(sh_W + n_lo * LD + k_lo)      = half2(w[0], w[1]);
		*(threadgroup half2 *)(sh_W + n_lo * LD + k_lo + 8u) = half2(w[2], w[3]);
		*(threadgroup half2 *)(sh_W + n_hi * LD + k_lo)      = half2(w[4], w[5]);
		*(threadgroup half2 *)(sh_W + n_hi * LD + k_lo + 8u) = half2(w[6], w[7]);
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
/* Coalesced dq8 macro-step over one 128-wide K chunk (8 K tiles x 2 N tiles) */
/* -------------------------------------------------------------------------- */

inline void exl3_dq8_pair_macro_step(device const uint       *trl_u32,
				     uint                     kt0,
				     uint                     nt0,
				     uint                     n_tiles_total,
				     uint                     halves,
				     uint                     codebook,
				     uint                     lane,
				     Exl3LaneDesc             desc,
				     threadgroup const float *sh_x,
				     thread float            &acc0_lo,
				     thread float            &acc0_hi,
				     thread float            &acc1_lo,
				     thread float            &acc1_hi)
{
	const ulong tile_u32 = ulong(4u * halves);
	const ulong row_step = ulong(n_tiles_total) * tile_u32;
	const uint  k_base   = (lane & 3u) << 1;
	device const uint *t0 = trl_u32 + (ulong(kt0) * ulong(n_tiles_total) + ulong(nt0)) * tile_u32;
	for (uint kl = 0u; kl < 8u; kl++) {
		const uint ko = kl * 16u + k_base;
		const float x0 = sh_x[ko + 0u];
		const float x1 = sh_x[ko + 1u];
		const float x2 = sh_x[ko + 8u];
		const float x3 = sh_x[ko + 9u];
		exl3_dq8_tile_fma(t0,            halves, codebook, lane, desc, x0, x1, x2, x3, acc0_lo, acc0_hi);
		exl3_dq8_tile_fma(t0 + tile_u32, halves, codebook, lane, desc, x0, x1, x2, x3, acc1_lo, acc1_hi);
		t0 += row_step;
	}
}

/* Both Metal 3.1 MMA and Metal 4 MPP indirect grouped-MoE kernels remap moe_group_tokens's
 * 64-column indirect grid (grid.x = ceil(R / METAL_MATMUL_BN)) onto EXL3's 128-column Hadamard
 * blocks by keeping even tgid.x and advancing n0 = (tgid.x >> 1) * 128. */
static_assert(2u * METAL_MATMUL_BN == 128u,
	      "EXL3 indirect grouped MoE assumes moe_group_tokens uses 64-column tiles");

#ifndef CINDER_METAL4_COMPANION

/* -------------------------------------------------------------------------- */
/* 1. matmul_exl3_gemv: single-pass decode / Scalar path (split_k == 1)       */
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
			     uint  sg                               [[simdgroup_index_in_threadgroup]],
			     uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup float sh_x[128];
	threadgroup float sh_z[128];

	const uint n0 = tgid.x * 128u;
	const uint t  = tgid.y;
	if (n0 >= p.N_pad || t >= p.n_tokens)
		return;

	const uint halves   = exl3_resolve_halves(p.halves);
	const uint codebook = exl3_resolve_codebook(p.codebook);
	const Exl3LaneDesc desc = exl3_make_lane_desc(halves, lane);

	device const float *xt     = X + ulong(t) * ulong(p.K);
	device const uint  *trl    = (device const uint *)trellis;
	const uint ntn             = p.N_pad >> 4;
	const uint nt_sg           = (n0 >> 4) + (sg << 1);

	float acc0_lo = 0.0f, acc0_hi = 0.0f;
	float acc1_lo = 0.0f, acc1_hi = 0.0f;
	for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
		if (sg == 0u)
			exl3_rotate_x128(sh_x, xt + k0, suh, p.suh_dtype, k0, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		exl3_dq8_pair_macro_step(trl, k0 >> 4, nt_sg, ntn, halves, codebook, lane, desc, sh_x,
					 acc0_lo, acc0_hi, acc1_lo, acc1_hi);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	exl3_dq8_reduce_pair_to_sh(sh_z, sg, lane, acc0_lo, acc0_hi, acc1_lo, acc1_hi);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float v[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++)
			v[i] = sh_z[4u * lane + i];
		exl3_fwht_128_simd(v, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint col = n0 + 4u * lane + i;
			if (col < p.R) {
				const float bv = (p.has_bias != 0u) ? bias[col] : 0.0f;
				Y[ulong(t) * ulong(p.R) + ulong(col)] =
					v[i] * read_plane_scalar_f32(svh, p.svh_dtype, ulong(col)) + bv;
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 1b. Deterministic 2-pass Split-K GEMV (split_k > 1)                        */
/*     Pass 1: Grid (N_pad / 128, n_tokens, split_k), 128 threads             */
/*     Pass 2: Grid (N_pad / 128, n_tokens, 1),        32 threads (1 sg)      */
/* -------------------------------------------------------------------------- */

kernel void matmul_exl3_gemv_splitk(device const float            *X       [[buffer(0)]],
				    device const uchar            *trellis [[buffer(1)]],
				    device const uchar            *suh     [[buffer(2)]],
				    device float                  *scratch [[buffer(3)]],
				    constant MetalExl3MatmulParams &p      [[buffer(4)]],
				    uint3 tgid                             [[threadgroup_position_in_grid]],
				    uint  tid                              [[thread_index_in_threadgroup]],
				    uint  sg                               [[simdgroup_index_in_threadgroup]],
				    uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup float sh_x[2][128];
	threadgroup float sh_z[128];

	const uint n0 = tgid.x * 128u;
	const uint t  = tgid.y;
	const uint s  = tgid.z;
	if (n0 >= p.N_pad || t >= p.n_tokens || s >= p.split_k)
		return;

	const uint halves   = exl3_resolve_halves(p.halves);
	const uint codebook = exl3_resolve_codebook(p.codebook);
	const Exl3LaneDesc desc = exl3_make_lane_desc(halves, lane);

	const uint total_chunks = p.K >> 7;
	const uint c0 = (total_chunks * s) / p.split_k;
	const uint c1 = (total_chunks * (s + 1u)) / p.split_k;

	device const float *xt  = X + ulong(t) * ulong(p.K);
	device const uint  *trl = (device const uint *)trellis;
	const uint ntn          = p.N_pad >> 4;
	const uint nt_sg        = (n0 >> 4) + (sg << 1);

	float acc0_lo = 0.0f, acc0_hi = 0.0f;
	float acc1_lo = 0.0f, acc1_hi = 0.0f;
	uint buf = 0u;
	for (uint c = c0; c < c1; c++) {
		const uint k0 = c << 7;
		if (sg == 0u)
			exl3_rotate_x128(sh_x[buf], xt + k0, suh, p.suh_dtype, k0, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		exl3_dq8_pair_macro_step(trl, k0 >> 4, nt_sg, ntn, halves, codebook, lane, desc, sh_x[buf],
					 acc0_lo, acc0_hi, acc1_lo, acc1_hi);
		buf ^= 1u;
	}
	exl3_dq8_reduce_pair_to_sh(sh_z, sg, lane, acc0_lo, acc0_hi, acc1_lo, acc1_hi);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const ulong base = (ulong(t) * ulong(p.split_k) + ulong(s)) * ulong(p.N_pad) + ulong(n0);
	scratch[base + ulong(tid)] = sh_z[tid];
}

kernel void matmul_exl3_splitk_reduce(device const float            *scratch [[buffer(0)]],
				      device const uchar            *svh     [[buffer(1)]],
				      device const float            *bias    [[buffer(2)]],
				      device float                  *Y       [[buffer(3)]],
				      constant MetalExl3MatmulParams &p      [[buffer(4)]],
				      uint2 tgid                             [[threadgroup_position_in_grid]],
				      uint  lane                             [[thread_index_in_simdgroup]])
{
	const uint n0 = tgid.x * 128u;
	const uint t  = tgid.y;
	if (n0 >= p.N_pad || t >= p.n_tokens)
		return;

	float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	const ulong tok_base = ulong(t) * ulong(p.split_k) * ulong(p.N_pad) + ulong(n0 + 4u * lane);
	for (uint s = 0u; s < p.split_k; s++) {
		device const float *src = scratch + tok_base + ulong(s) * ulong(p.N_pad);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++)
			v[i] += src[i];
	}
	exl3_fwht_128_simd(v, lane);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint col = n0 + 4u * lane + i;
		if (col < p.R) {
			const float bv = (p.has_bias != 0u) ? bias[col] : 0.0f;
			Y[ulong(t) * ulong(p.R) + ulong(col)] =
				v[i] * read_plane_scalar_f32(svh, p.svh_dtype, ulong(col)) + bv;
		}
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
				   uint                      sg,
				   uint                      lane)
{
	threadgroup half *sh_X = (threadgroup half *)sh_mem;
	threadgroup half *sh_B = sh_X + 4u * EXL3_MMA_A_TILE;
	const uint sg_m = sg >> 1;
	const uint sg_n = sg & 1u;
	const uint nt0  = (op.col_off + n0) >> 4;
	const Exl3LaneDesc desc = exl3_make_lane_desc(op.halves, lane);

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
							  op.halves, op.codebook, desc, sg, lane);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			metal_mma_kstep<half>(sh_X + ks * EXL3_MMA_A_TILE, sh_B, acc_L, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			exl3_decode_tile_strip_64<MMA_LD>(sh_B, op.trellis, kt, nt0 + 4u, op.n_tiles_total,
							  op.halves, op.codebook, desc, sg, lane);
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
			    uint  sg                               [[simdgroup_index_in_threadgroup]],
			    uint  lane                             [[thread_index_in_simdgroup]])
{
	threadgroup float4 sh_mem4[EXL3_MMA_SMEM_FLOATS / 4u];
	const uint n0 = tgid.x * 128u;
	const uint m0 = tgid.y * MMA_BM;
	if (n0 >= p.N_pad || m0 >= p.n_tokens)
		return;
	const Exl3Operand op = exl3_make_operand(trellis, suh, svh, 0ul, 0ul, 0ul,
						 p.suh_dtype, p.svh_dtype,
						 exl3_resolve_halves(p.halves),
						 exl3_resolve_codebook(p.codebook),
						 p.N_pad >> 4, 0u);
	exl3_mma_gemm_block128(op, X, m0, p.n_tokens, p.K, n0, p.R, Y, bias, p.has_bias,
			       EXL3_EPI_STORE, (threadgroup float *)sh_mem4, sg, lane);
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
	const uint  gh      = exl3_resolve_halves(p.gate_halves);
	const uint  gcb     = exl3_resolve_codebook(p.gate_codebook);
	const uint  uh      = exl3_resolve_halves(p.up_halves);
	const uint  ucb     = exl3_resolve_codebook(p.up_codebook);
	const Exl3Operand g = exl3_make_operand(gate_trel, gate_suh, gate_svh,
						le * p.gate_trel_stride, le * p.gate_suh_stride,
						le * p.gate_svh_stride, p.gate_suh_dtype, p.gate_svh_dtype,
						gh, gcb, ntn, 0u);
	const Exl3Operand u = exl3_make_operand(up_trel, up_suh, up_svh,
						le * p.up_trel_stride, le * p.up_suh_stride,
						le * p.up_svh_stride, p.up_suh_dtype, p.up_svh_dtype,
						uh, ucb, ntn, col_off);

	const Exl3LaneDesc g_desc = exl3_make_lane_desc(g.halves, lane);
	const Exl3LaneDesc u_desc = exl3_make_lane_desc(u.halves, lane);

	device const float *xt     = X + ulong(tk / p.top_k) * ulong(p.K);
	device const uint  *g_trl  = (device const uint *)g.trellis;
	device const uint  *u_trl  = (device const uint *)u.trellis;
	const uint nt_g = (n0 >> 4) + (sg << 1);
	const uint nt_u = ((n0 + col_off) >> 4) + (sg << 1);

	float g0_lo = 0.0f, g0_hi = 0.0f, g1_lo = 0.0f, g1_hi = 0.0f;
	float u0_lo = 0.0f, u0_hi = 0.0f, u1_lo = 0.0f, u1_hi = 0.0f;
	for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
		if (sg == 0u)
			exl3_rotate_x128(sh_xg, xt + k0, g.suh, g.suh_dtype, k0, lane);
		else if (sg == 1u)
			exl3_rotate_x128(sh_xu, xt + k0, u.suh, u.suh_dtype, k0, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		exl3_dq8_pair_macro_step(g_trl, k0 >> 4, nt_g, ntn, g.halves, g.codebook, lane, g_desc,
					 sh_xg, g0_lo, g0_hi, g1_lo, g1_hi);
		exl3_dq8_pair_macro_step(u_trl, k0 >> 4, nt_u, ntn, u.halves, u.codebook, lane, u_desc,
					 sh_xu, u0_lo, u0_hi, u1_lo, u1_hi);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	exl3_dq8_reduce_pair_to_sh(sh_zg, sg, lane, g0_lo, g0_hi, g1_lo, g1_hi);
	exl3_dq8_reduce_pair_to_sh(sh_zu, sg, lane, u0_lo, u0_hi, u1_lo, u1_hi);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		float vg[4], vu[4];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			vg[i] = sh_zg[4u * lane + i];
			vu[i] = sh_zu[4u * lane + i];
		}
		exl3_fwht_128_simd(vg, lane);
		exl3_fwht_128_simd(vu, lane);
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint col = n0 + 4u * lane + i;
			if (col < p.R) {
				const float gv = vg[i] * read_plane_scalar_f32(g.svh, g.svh_dtype, ulong(col));
				const float uv = vu[i] * read_plane_scalar_f32(u.svh, u.svh_dtype, ulong(col + col_off));
				moe_act[ulong(tk) * ulong(p.R) + ulong(col)] = silu_f32(gv) * uv;
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 4b. Split-K MoE gate + up + SwiGLU (split_k > 1)                           */
/*     Pass 1: Grid (ceil(d_ff_exp / 128), n_tokens * top_k, split_k), 128t   */
/*     Pass 2: Grid (ceil(d_ff_exp / 128), n_tokens * top_k, 1),        32t   */
/* -------------------------------------------------------------------------- */

kernel void moe_gate_up_exl3_partial(device const float            *X          [[buffer(0)]],
				     device const uchar            *gate_trel  [[buffer(1)]],
				     device const uchar            *gate_suh   [[buffer(2)]],
				     device const uchar            *up_trel    [[buffer(3)]],
				     device const uchar            *up_suh     [[buffer(4)]],
				     device const int              *expert_ids [[buffer(5)]],
				     device float                  *scratch    [[buffer(6)]],
				     constant MetalExl3MoeParams   &p          [[buffer(7)]],
				     uint3 tgid                                [[threadgroup_position_in_grid]],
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
	const uint s  = tgid.z;
	if (n0 >= p.R || tk >= p.n_tokens * p.top_k || s >= p.split_k)
		return;
	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const ulong le      = ulong(uint(eid) - p.exp_start);
	const uint  col_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	const uint  ntn     = p.N_pad >> 4;
	const uint  gh      = exl3_resolve_halves(p.gate_halves);
	const uint  gcb     = exl3_resolve_codebook(p.gate_codebook);
	const uint  uh      = exl3_resolve_halves(p.up_halves);
	const uint  ucb     = exl3_resolve_codebook(p.up_codebook);
	device const uint  *g_trl = (device const uint *)(gate_trel + le * p.gate_trel_stride);
	device const uchar *g_suh = gate_suh + le * p.gate_suh_stride;
	device const uint  *u_trl = (device const uint *)(up_trel + le * p.up_trel_stride);
	device const uchar *u_suh = up_suh + le * p.up_suh_stride;

	const Exl3LaneDesc g_desc = exl3_make_lane_desc(gh, lane);
	const Exl3LaneDesc u_desc = exl3_make_lane_desc(uh, lane);

	const uint total_chunks = p.K >> 7;
	const uint c0 = (total_chunks * s) / p.split_k;
	const uint c1 = (total_chunks * (s + 1u)) / p.split_k;

	device const float *xt = X + ulong(tk / p.top_k) * ulong(p.K);
	const uint nt_g = (n0 >> 4) + (sg << 1);
	const uint nt_u = ((n0 + col_off) >> 4) + (sg << 1);

	float g0_lo = 0.0f, g0_hi = 0.0f, g1_lo = 0.0f, g1_hi = 0.0f;
	float u0_lo = 0.0f, u0_hi = 0.0f, u1_lo = 0.0f, u1_hi = 0.0f;
	for (uint c = c0; c < c1; c++) {
		const uint k0 = c << 7;
		if (sg == 0u)
			exl3_rotate_x128(sh_xg, xt + k0, g_suh, p.gate_suh_dtype, k0, lane);
		else if (sg == 1u)
			exl3_rotate_x128(sh_xu, xt + k0, u_suh, p.up_suh_dtype, k0, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		exl3_dq8_pair_macro_step(g_trl, k0 >> 4, nt_g, ntn, gh, gcb, lane, g_desc,
					 sh_xg, g0_lo, g0_hi, g1_lo, g1_hi);
		exl3_dq8_pair_macro_step(u_trl, k0 >> 4, nt_u, ntn, uh, ucb, lane, u_desc,
					 sh_xu, u0_lo, u0_hi, u1_lo, u1_hi);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	exl3_dq8_reduce_pair_to_sh(sh_zg, sg, lane, g0_lo, g0_hi, g1_lo, g1_hi);
	exl3_dq8_reduce_pair_to_sh(sh_zu, sg, lane, u0_lo, u0_hi, u1_lo, u1_hi);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const ulong r_pad = ulong((p.R + 127u) & ~127u);
	const ulong base  = (ulong(tk) * ulong(p.split_k) + ulong(s)) * (2ul * r_pad) + ulong(n0);
	scratch[base + ulong(tid)]         = sh_zg[tid];
	scratch[base + r_pad + ulong(tid)] = sh_zu[tid];
}

kernel void moe_gate_up_swiglu_exl3_reduce(device const float          *scratch    [[buffer(0)]],
					   device const uchar          *gate_svh   [[buffer(1)]],
					   device const uchar          *up_svh     [[buffer(2)]],
					   device const int            *expert_ids [[buffer(3)]],
					   device float                *moe_act    [[buffer(4)]],
					   constant MetalExl3MoeParams &p          [[buffer(5)]],
					   uint2 tgid                              [[threadgroup_position_in_grid]],
					   uint  lane                              [[thread_index_in_simdgroup]])
{
	const uint n0 = tgid.x * 128u;
	const uint tk = tgid.y;
	if (n0 >= p.R || tk >= p.n_tokens * p.top_k)
		return;
	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const ulong le      = ulong(uint(eid) - p.exp_start);
	const uint  col_off = (p.fused_gate_up != 0u) ? p.R : 0u;
	device const uchar *g_svh = gate_svh + le * p.gate_svh_stride;
	device const uchar *u_svh = up_svh   + le * p.up_svh_stride;
	const ulong r_pad = ulong((p.R + 127u) & ~127u);

	float vg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	float vu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	const ulong slot_base = ulong(tk) * ulong(p.split_k) * (2ul * r_pad) + ulong(n0 + 4u * lane);
	for (uint s = 0u; s < p.split_k; s++) {
		device const float *sg_ptr = scratch + slot_base + ulong(s) * (2ul * r_pad);
		device const float *su_ptr = sg_ptr + r_pad;
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			vg[i] += sg_ptr[i];
			vu[i] += su_ptr[i];
		}
	}
	exl3_fwht_128_simd(vg, lane);
	exl3_fwht_128_simd(vu, lane);
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint col = n0 + 4u * lane + i;
		if (col < p.R) {
			const float gv = vg[i] * read_plane_scalar_f32(g_svh, p.gate_svh_dtype, ulong(col));
			const float uv = vu[i] * read_plane_scalar_f32(u_svh, p.up_svh_dtype, ulong(col + col_off));
			moe_act[ulong(tk) * ulong(p.R) + ulong(col)] = silu_f32(gv) * uv;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 5. moe_down_weighted_reduce_exl3: single-pass down + weighted reduce       */
/*    Grid: (ceil(d_model / 128), n_tokens, 1) TGs, 128 threads               */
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
					  uint  sg                                      [[simdgroup_index_in_threadgroup]],
					  uint  lane                                    [[thread_index_in_simdgroup]])
{
	threadgroup float sh_x[128];
	threadgroup float sh_z[128];

	const uint n0 = tgid.x * 128u;
	const uint t  = tgid.y;
	if (n0 >= p.R || t >= p.n_tokens)
		return;

	const uint halves   = exl3_resolve_halves(p.gate_halves);
	const uint codebook = exl3_resolve_codebook(p.gate_codebook);
	const Exl3LaneDesc desc = exl3_make_lane_desc(halves, lane);

	const uint ntn   = p.N_pad >> 4;
	const uint nt_sg = (n0 >> 4) + (sg << 1);

	float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	for (uint slot = 0u; slot < p.top_k; slot++) {
		const ulong tk  = ulong(t) * ulong(p.top_k) + ulong(slot);
		const int   eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const ulong le = ulong(uint(eid) - p.exp_start);
		device const uint  *d_trl = (device const uint *)(down_trel + le * p.gate_trel_stride);
		device const uchar *d_suh = down_suh + le * p.gate_suh_stride;
		device const uchar *d_svh = down_svh + le * p.gate_svh_stride;
		device const float *act   = moe_act + tk * ulong(p.K);

		float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
		for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
			if (sg == 0u)
				exl3_rotate_x128(sh_x, act + k0, d_suh, p.gate_suh_dtype, k0, lane);
			threadgroup_barrier(mem_flags::mem_threadgroup);
			exl3_dq8_pair_macro_step(d_trl, k0 >> 4, nt_sg, ntn, halves, codebook, lane, desc,
						 sh_x, a0_lo, a0_hi, a1_lo, a1_hi);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
		exl3_dq8_reduce_pair_to_sh(sh_z, sg, lane, a0_lo, a0_hi, a1_lo, a1_hi);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (sg == 0u) {
			float v[4];
			#pragma unroll
			for (uint i = 0u; i < 4u; i++)
				v[i] = sh_z[4u * lane + i];
			exl3_fwht_128_simd(v, lane);
			const float ew = expert_weights[tk];
			#pragma unroll
			for (uint i = 0u; i < 4u; i++) {
				const uint col = n0 + 4u * lane + i;
				if (col < p.R) {
					const float dv = v[i] * read_plane_scalar_f32(d_svh, p.gate_svh_dtype, ulong(col));
					acc[i] = fma(dv, ew, acc[i]);
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (sg == 0u) {
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint col = n0 + 4u * lane + i;
			if (col < p.R)
				out[ulong(t) * ulong(p.R) + ulong(col)] = acc[i];
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 5b. top_k-parallel (+ Split-K) MoE down projection + deterministic reduce  */
/*     Pass 1: Grid (ceil(d_model / 128), n_tokens * top_k, split_k), 128t    */
/*     Pass 2: Grid (ceil(d_model / 128), n_tokens,         1),        32t    */
/* -------------------------------------------------------------------------- */

kernel void moe_down_exl3_partial(device const float          *moe_act    [[buffer(0)]],
				  device const uchar          *down_trel  [[buffer(1)]],
				  device const uchar          *down_suh   [[buffer(2)]],
				  device const int            *expert_ids [[buffer(3)]],
				  device float                *scratch    [[buffer(4)]],
				  constant MetalExl3MoeParams &p          [[buffer(5)]],
				  uint3 tgid                              [[threadgroup_position_in_grid]],
				  uint  tid                               [[thread_index_in_threadgroup]],
				  uint  sg                                [[simdgroup_index_in_threadgroup]],
				  uint  lane                              [[thread_index_in_simdgroup]])
{
	threadgroup float sh_x[128];
	threadgroup float sh_z[128];

	const uint n0 = tgid.x * 128u;
	const uint tk = tgid.y;
	const uint s  = tgid.z;
	if (n0 >= p.R || tk >= p.n_tokens * p.top_k || s >= p.split_k)
		return;
	const int eid = expert_ids[tk];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;

	const ulong le      = ulong(uint(eid) - p.exp_start);
	const uint  halves  = exl3_resolve_halves(p.gate_halves);
	const uint  codebook = exl3_resolve_codebook(p.gate_codebook);
	const Exl3LaneDesc desc = exl3_make_lane_desc(halves, lane);

	device const uint  *d_trl = (device const uint *)(down_trel + le * p.gate_trel_stride);
	device const uchar *d_suh = down_suh + le * p.gate_suh_stride;
	device const float *act   = moe_act + ulong(tk) * ulong(p.K);
	const uint ntn   = p.N_pad >> 4;
	const uint nt_sg = (n0 >> 4) + (sg << 1);

	const uint total_chunks = p.K >> 7;
	const uint c0 = (total_chunks * s) / p.split_k;
	const uint c1 = (total_chunks * (s + 1u)) / p.split_k;

	float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
	for (uint c = c0; c < c1; c++) {
		const uint k0 = c << 7;
		if (sg == 0u)
			exl3_rotate_x128(sh_x, act + k0, d_suh, p.gate_suh_dtype, k0, lane);
		threadgroup_barrier(mem_flags::mem_threadgroup);
		exl3_dq8_pair_macro_step(d_trl, k0 >> 4, nt_sg, ntn, halves, codebook, lane, desc,
					 sh_x, a0_lo, a0_hi, a1_lo, a1_hi);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	exl3_dq8_reduce_pair_to_sh(sh_z, sg, lane, a0_lo, a0_hi, a1_lo, a1_hi);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const ulong r_pad = ulong((p.R + 127u) & ~127u);
	const ulong base  = (ulong(tk) * ulong(p.split_k) + ulong(s)) * r_pad + ulong(n0);
	scratch[base + ulong(tid)] = sh_z[tid];
}

kernel void moe_down_exl3_reduce(device const float          *scratch        [[buffer(0)]],
				 device const uchar          *down_svh       [[buffer(1)]],
				 device const int            *expert_ids     [[buffer(2)]],
				 device const float          *expert_weights [[buffer(3)]],
				 device float                *out            [[buffer(4)]],
				 constant MetalExl3MoeParams &p              [[buffer(5)]],
				 uint2 tgid                                  [[threadgroup_position_in_grid]],
				 uint  lane                                  [[thread_index_in_simdgroup]])
{
	const uint n0 = tgid.x * 128u;
	const uint t  = tgid.y;
	if (n0 >= p.R || t >= p.n_tokens)
		return;

	const ulong r_pad = ulong((p.R + 127u) & ~127u);
	float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
	for (uint slot = 0u; slot < p.top_k; slot++) {
		const ulong tk  = ulong(t) * ulong(p.top_k) + ulong(slot);
		const int   eid = expert_ids[tk];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const ulong le = ulong(uint(eid) - p.exp_start);
		device const uchar *d_svh = down_svh + le * p.gate_svh_stride;
		const ulong base = tk * ulong(p.split_k) * r_pad + ulong(n0 + 4u * lane);
		float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		for (uint s = 0u; s < p.split_k; s++) {
			device const float *src = scratch + base + ulong(s) * r_pad;
			#pragma unroll
			for (uint i = 0u; i < 4u; i++)
				v[i] += src[i];
		}
		exl3_fwht_128_simd(v, lane);
		const float ew = expert_weights[tk];
		#pragma unroll
		for (uint i = 0u; i < 4u; i++) {
			const uint col = n0 + 4u * lane + i;
			if (col < p.R) {
				const float dv = v[i] * read_plane_scalar_f32(d_svh, p.gate_svh_dtype, ulong(col));
				acc[i] = fma(dv, ew, acc[i]);
			}
		}
	}
	#pragma unroll
	for (uint i = 0u; i < 4u; i++) {
		const uint col = n0 + 4u * lane + i;
		if (col < p.R)
			out[ulong(t) * ulong(p.R) + ulong(col)] = acc[i];
	}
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
						exl3_resolve_halves(p.gate_halves),
						exl3_resolve_codebook(p.gate_codebook), ntn, 0u);
	const Exl3Operand u = exl3_make_operand(up_trel, up_suh, up_svh,
						le * p.up_trel_stride, le * p.up_suh_stride,
						le * p.up_svh_stride, p.up_suh_dtype, p.up_svh_dtype,
						exl3_resolve_halves(p.up_halves),
						exl3_resolve_codebook(p.up_codebook), ntn, col_off);
	device const float *Xt = sorted_x + ulong(td.m_start) * ulong(p.K);
	device float       *Yt = sorted_act + ulong(td.m_start) * ulong(p.R);
	threadgroup float  *sh_mem = (threadgroup float *)sh_mem4;

	/* gate half -> sorted_act, then up half fuses silu(gate) * up in place (same thread, same element) */
	exl3_mma_gemm_block128(g, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_STORE,
			       sh_mem, sg, lane);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	exl3_mma_gemm_block128(u, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_SWIGLU,
			       sh_mem, sg, lane);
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
						exl3_resolve_halves(p.gate_halves),
						exl3_resolve_codebook(p.gate_codebook), p.N_pad >> 4, 0u);
	device const float *Xt = sorted_act + ulong(td.m_start) * ulong(p.K);
	device float       *Yt = sorted_out + ulong(td.m_start) * ulong(p.R);
	exl3_mma_gemm_block128(d, Xt, 0u, td.m_len, p.K, n0, p.R, Yt, Yt, 0u, EXL3_EPI_STORE,
			       (threadgroup float *)sh_mem4, sg, lane);
}

#endif /* CINDER_METAL4_COMPANION */

#endif /* CINDER_ENGINE_QUANT_EXL3_METAL */
