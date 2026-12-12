/*
 * Cinder: engine/kernels/metal_common.metal
 *
 * Shared Metal 4 MSL constants, scalar/plane decoding helpers, activation
 * primitives, and GGML/tile constants shared across format kernel modules
 * and core model ops.
 */
#ifndef CINDER_ENGINE_METAL_COMMON_METAL
#define CINDER_ENGINE_METAL_COMMON_METAL

constant uint GGML_F32     = 0u;
constant uint GGML_F16     = 1u;
constant uint GGML_Q4_0    = 2u;
constant uint GGML_Q4_1    = 3u;
constant uint GGML_Q5_0    = 6u;
constant uint GGML_Q5_1    = 7u;
constant uint GGML_Q8_0    = 8u;
constant uint GGML_Q2_K    = 10u;
constant uint GGML_Q3_K    = 11u;
constant uint GGML_Q4_K    = 12u;
constant uint GGML_Q5_K    = 13u;
constant uint GGML_Q6_K    = 14u;
constant uint GGML_IQ2_XXS = 16u;
constant uint GGML_IQ2_XS  = 17u;
constant uint GGML_IQ3_XXS = 18u;
constant uint GGML_IQ1_S   = 19u;
constant uint GGML_IQ4_NL  = 20u;
constant uint GGML_IQ3_S   = 21u;
constant uint GGML_IQ2_S   = 22u;
constant uint GGML_IQ4_XS  = 23u;
constant uint GGML_IQ1_M   = 29u;
constant uint GGML_BF16    = 30u;
constant uint GGML_TQ1_0   = 34u;
constant uint GGML_TQ2_0   = 35u;
constant uint GGML_MXFP4   = 39u;
constant uint GGML_NVFP4   = 40u;
constant uint PLANE_F32   = 1u;
constant uint PLANE_F16   = 2u;
constant uint PLANE_BF16  = 3u;

constant uint MATMUL_TILE_T = 4u;

constant char kvalues_iq4nl[16] = {
	-127, -104, -83, -65, -49, -35, -22, -10,
	   1,   13,  25,  38,  53,  69,  89, 113
};

/* E2M1 code points doubled so they are exact integers; ue4m3_to_f32() halves its scale to compensate. */
constant char kvalues_nvfp4[16] = {
	0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

/*
 * NVFP4 sub-block scale: UE4M3 (4 exponent bits, bias 7; 3 mantissa bits) halved to
 * compensate for the doubled E2M1 table. 0x00 and the NaN code 0x7F decode to 0.
 */
inline float ue4m3_to_f32(uint x)
{
	const uint e = (x >> 3) & 0xFu;
	const uint m = x & 7u;
	if (x == 0u || x == 0x7Fu)
		return 0.0f;
	if (e == 0u)
		return float(m) * 0.0009765625f; /* m * 2^-9 * 0.5 */
	return as_type<float>(((e + 119u) << 23) | (m << 20)); /* (1 + m / 8) * 2^(e - 7) * 0.5 */
}

/* Upstream ggml E8M0 half-scale (0.5 * 2^(x - 127)) matching kvalues_nvfp4 (2 * E2M1). */
inline float ggml_e8m0_to_fp32_half(uint x)
{
	const uint bits = (x < 2u) ? (0x00200000u << x) : ((x - 1u) << 23);
	return as_type<float>(bits);
}

inline float f16_bits_to_f32(ushort bits)
{
	return float(as_type<half>(bits));
}

inline float bf16_bits_to_f32(ushort bits)
{
	return as_type<float>(uint(bits) << 16);
}

inline float read_plane_scalar_f32(device const uchar *base, uint dtype, ulong idx)
{
	if (dtype == PLANE_F32)
		return *(device const float *)(base + idx * 4ul);
	if (dtype == PLANE_F16)
		return float(*(device const half *)(base + idx * 2ul));
	if (dtype == PLANE_BF16)
		return bf16_bits_to_f32(*(device const ushort *)(base + idx * 2ul));
	return 0.0f;
}

inline void get_scale_min_k4(uint j, device const uchar *q, thread uchar &d, thread uchar &m)
{
	if (j < 4u) {
		d = q[j] & 63u;
		m = q[j + 4u] & 63u;
	} else {
		d = (q[j + 4u] & 0x0Fu) | ((q[j - 4u] >> 6) << 4);
		m = (q[j + 4u] >> 4) | ((q[j] >> 6) << 4);
	}
}

inline float silu_f32(float x)
{
	return x / (1.0f + exp(-x));
}

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + exp(-x));
}

inline float softplus_f32(float x)
{
	if (x > 20.0f)
		return x;
	if (x < -20.0f)
		return exp(x);
	return log(1.0f + exp(x));
}

inline float situ_f32(float g, float u, float beta, float linear_beta)
{
	const float gate = beta * precise::tanh(g / beta) * (1.0f / (1.0f + precise::exp(-g)));
	const float lin  = linear_beta * precise::tanh(u / linear_beta);
	return gate * lin;
}

/* -------------------------------------------------------------------------- */
/* Paged KV (F16 / Q8_0 / Q4_0) row codecs                                     */
/*   Pool layout [block][kv_head][16 rows][row_bytes]; a row holds one head's  */
/*   head_dim elements as F16, GGML Q8_0 (34-byte groups of 32) or GGML Q4_0   */
/*   (18-byte groups of 32, split-half nibbles), matching quantize_kv_row.      */
/* -------------------------------------------------------------------------- */

constant uint KV_TYPE_F16   = 0u;
constant uint KV_TYPE_Q8_0  = 1u;
constant uint KV_TYPE_Q4_0  = 2u;
constant uint KV_BLOCK_SIZE = 16u;

inline ulong kv_pool_row_offset(uint phys_blk,
				uint kvh,
				uint off_in_blk,
				uint n_kv_heads,
				uint row_bytes)
{
	return (ulong(phys_blk) * ulong(n_kv_heads) + ulong(kvh)) *
		       (ulong(KV_BLOCK_SIZE) * ulong(row_bytes)) +
	       ulong(off_in_blk) * ulong(row_bytes);
}

inline void kv_pack_group32(uint kv_type,
			    device const float *src32,
			    device uchar *dst)
{
	if (kv_type == KV_TYPE_F16) {
		device half *dst_h = (device half *)dst;
		for (uint j = 0u; j < 32u; j++)
			dst_h[j] = half(src32[j]);
		return;
	}
	if (kv_type == KV_TYPE_Q8_0) {
		float amax = 0.0f;
		for (uint j = 0u; j < 32u; j++) {
			const float a = fabs(src32[j]);
			if (a > amax)
				amax = a;
		}
		const float d  = precise::divide(amax, 127.0f);
		const float id = (d >= 1e-30f) ? precise::divide(1.0f, d) : 0.0f;
		*(device half *)dst = half(d);
		device char *qs = (device char *)(dst + 2u);
		for (uint j = 0u; j < 32u; j++) {
			float scaled = src32[j] * id;
			if (!isfinite(scaled))
				scaled = 0.0f;
			else
				scaled = clamp(scaled, -127.0f, 127.0f);
			const int q = clamp(int(rint(scaled)), -127, 127);
			qs[j] = char(q);
		}
		return;
	}
	/* KV_TYPE_Q4_0: exact GGML split-half nibble packing matching CpuRefBackend */
	if (kv_type != KV_TYPE_Q4_0)
		return;
	float amax = 0.0f;
	float amax_signed = 0.0f;
	for (uint j = 0u; j < 32u; j++) {
		const float a = fabs(src32[j]);
		if (a > amax) {
			amax = a;
			amax_signed = src32[j];
		}
	}
	const float d  = precise::divide(amax_signed, -8.0f);
	const float id = (fabs(d) >= 1e-30f) ? precise::divide(1.0f, d) : 0.0f;
	*(device half *)dst = half(d);
	device uchar *qs = dst + 2u;
	for (uint j = 0u; j < 16u; j++) {
		const float f0 = src32[j] * id + 8.5f;
		const float f1 = src32[j + 16u] * id + 8.5f;
		const uint lo = !(f0 > 0.0f) ? 0u : ((f0 >= 15.0f) ? 15u : uint(int(f0)));
		const uint hi = !(f1 > 0.0f) ? 0u : ((f1 >= 15.0f) ? 15u : uint(int(f1)));
		qs[j] = uchar((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
	}
}

inline float kv_load_elem(uint kv_type,
			  device const uchar *row,
			  uint d)
{
	if (kv_type == KV_TYPE_F16)
		return float(((device const half *)row)[d]);
	const uint grp = d >> 5;
	const uint j   = d & 31u;
	if (kv_type == KV_TYPE_Q8_0) {
		device const uchar *blk = row + ulong(grp) * 34ul;
		const float sc = float(*(device const half *)blk);
		const int q    = int(as_type<char>(blk[2u + j]));
		return sc * float(q);
	}
	/* KV_TYPE_Q4_0: split-half nibbles */
	device const uchar *blk = row + ulong(grp) * 18ul;
	const float sc = float(*(device const half *)blk);
	const uchar b  = blk[2u + (j & 15u)];
	const int nib  = (j < 16u) ? int(b & 0x0Fu) : int(b >> 4);
	return sc * float(nib - 8);
}

/* Bytes of one group of 32 elements. */
inline uint kv_group_bytes(uint kv_type)
{
	return (kv_type == KV_TYPE_F16) ? 64u : ((kv_type == KV_TYPE_Q8_0) ? 34u : 18u);
}

/* Four consecutive elements d .. d + 3 of a row (d % 4 == 0). */
inline float4 kv_load4(uint kv_type, device const uchar *row, uint d)
{
	if (kv_type == KV_TYPE_F16)
		return float4(*(device const half4 *)(row + ulong(d) * 2ul));
	const uint grp = d >> 5;
	const uint j   = d & 31u;
	if (kv_type == KV_TYPE_Q8_0) {
		device const uchar *blk = row + ulong(grp) * 34ul;
		const float sc = float(*(device const half *)blk);
		device const uchar *qs = blk + 2u + j;
		return sc * float4(float(as_type<char>(qs[0])), float(as_type<char>(qs[1])),
				   float(as_type<char>(qs[2])), float(as_type<char>(qs[3])));
	}
	device const uchar *blk = row + ulong(grp) * 18ul;
	const float sc = float(*(device const half *)blk);
	device const uchar *qs = blk + 2u + (j & 15u);
	const uint shift = (j < 16u) ? 0u : 4u;
	return sc * float4(float(int((uint(qs[0]) >> shift) & 0x0Fu) - 8), float(int((uint(qs[1]) >> shift) & 0x0Fu) - 8),
			   float(int((uint(qs[2]) >> shift) & 0x0Fu) - 8), float(int((uint(qs[3]) >> shift) & 0x0Fu) - 8));
}

/* -------------------------------------------------------------------------- */
/* Shared radix-select / threadgroup exclusive-scan primitives (DSA & QSA)    */
/* -------------------------------------------------------------------------- */

constant uint CINDER_SELECT_RADIX_BINS = 256u;

/* Monotone map of a float onto uint (larger float, larger key); -0 equals +0 and NaN ranks lowest. */
inline uint cinder_ordered_float_key(float v)
{
	uint b = as_type<uint>(v);
	if ((b & 0x7FFFFFFFu) > 0x7F800000u)
		b = 0xFF800000u; /* NaN -> -INFINITY */
	if (b == 0x80000000u)
		b = 0u; /* -0.0 -> +0.0 (integer bit-space avoids fast-math no-signed-zeros folding) */
	return ((b & 0x80000000u) != 0u) ? ~b : (b | 0x80000000u);
}

/* Exclusive prefix sum of one value per thread in thread order; `total` receives the TG sum. */
inline uint cinder_tg_excl_scan(uint v, threadgroup uint *tot, uint sg, uint lane, uint n_sg, thread uint &total)
{
	const uint ex = simd_prefix_exclusive_sum(v);
	const uint sg_total = simd_sum(v);
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 0u)
		tot[sg] = sg_total;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	uint off = 0u;
	total = 0u;
	for (uint i = 0u; i < n_sg; i++) {
		if (i < sg)
			off += tot[i];
		total += tot[i];
	}
	return ex + off;
}

#endif /* CINDER_ENGINE_METAL_COMMON_METAL */
