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
constant uint PLANE_E8M0  = 10u;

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

/*
 * Exact OCP MX E8M0 biased-127 exponent decoder:
 *   e == 0        -> 2^-127 (IEEE-754 FP32 subnormal 0x00400000)
 *   1 <= e <= 254 -> 2^(e - 127) (IEEE-754 FP32 normal e << 23)
 *   e == 0xFF     -> 0.0f NaN guard
 */
inline float e8m0_to_f32(uchar e)
{
	if (e == 0xFFu)
		return 0.0f;
	const uint bits = (e == 0u) ? 0x00400000u : (uint(e) << 23);
	return as_type<float>(bits);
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

inline ushort f32_to_bf16_bits(float f)
{
	const uint bits = as_type<uint>(f);
	if ((bits & 0x7FFFFFFFu) > 0x7F800000u)
		return ushort((bits >> 16) | 0x0040u);
	const uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
	return ushort((bits + rounding) >> 16);
}

/* Bit-exact IEEE/OCP FP8 E4M3FN <-> FP32 conversions (bias 7, max ±448.0, 0x7F/0xFF NaN). */
inline float fp8_e4m3fn_to_f32(uchar b)
{
	const uint s = uint(b & 0x80u) << 24;
	const uint e = uint((b >> 3) & 0x0Fu);
	const uint m = uint(b & 0x07u);
	if (e == 0u) {
		const float val = float(m) * (1.0f / 512.0f);
		return as_type<float>(as_type<uint>(val) | s);
	}
	if (e == 15u && m == 7u)
		return as_type<float>(s | 0x7FC00000u);
	return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}

inline uchar f32_to_fp8_e4m3fn(float v)
{
	const uint u    = as_type<uint>(v);
	const uint sign = (u >> 24) & 0x80u;
	const uint a    = u & 0x7FFFFFFFu;
	if (a > 0x7F800000u)
		return uchar(sign | 0x7Fu);
	if (a < 0x3C800000u) {
		const float af = as_type<float>(a);
		const uint sub = uint(rint(af * 512.0f));
		return uchar(sign | sub);
	}
	const uint rnd  = a + 0x7FFFFu + ((a >> 20) & 1u);
	const uint nrm  = (rnd - 0x3C000000u) >> 20;
	const uint code = (nrm > 0x7Eu) ? 0x7Eu : nrm;
	return uchar(sign | code);
}

inline uchar kv_f32_to_fp8_e4m3fn(float v)
{
	if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u)
		return 0x00u;
	return f32_to_fp8_e4m3fn(v);
}

inline float state_load_f32(device const uchar *base, ulong elem_idx, uint is_bf16)
{
	if (is_bf16 != 0u)
		return bf16_bits_to_f32(((device const ushort *)base)[elem_idx]);
	return ((device const float *)base)[elem_idx];
}

inline void state_store_f32(device uchar *base, ulong elem_idx, float v, uint is_bf16)
{
	if (is_bf16 != 0u)
		((device ushort *)base)[elem_idx] = f32_to_bf16_bits(v);
	else
		((device float *)base)[elem_idx] = v;
}

inline float read_plane_scalar_f32(device const uchar *base, uint dtype, ulong idx)
{
	if (dtype == PLANE_F32)
		return *(device const float *)(base + idx * 4ul);
	if (dtype == PLANE_F16)
		return float(*(device const half *)(base + idx * 2ul));
	if (dtype == PLANE_BF16)
		return bf16_bits_to_f32(*(device const ushort *)(base + idx * 2ul));
	if (dtype == PLANE_E8M0)
		return e8m0_to_f32(base[idx]);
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
/* Paged KV (F16 / Q8_0 / Q4_0 / BF16 / F8_E4M3 / TQ4 / TQ3) row codecs       */
/*   Pool layout [block][kv_head][16 rows][row_bytes]; a row holds one head's  */
/*   head_dim elements matching quantize_kv_row / dot_kv_row_rotated.          */
/* -------------------------------------------------------------------------- */

constant uint KV_TYPE_F16     = 0u;
constant uint KV_TYPE_Q8_0    = 1u;
constant uint KV_TYPE_Q4_0    = 2u;
constant uint KV_TYPE_BF16    = 3u;
constant uint KV_TYPE_F8_E4M3 = 4u;
constant uint KV_TYPE_TQ4     = 5u;
constant uint KV_TYPE_TQ3     = 6u;
constant uint KV_BLOCK_SIZE   = 16u;

constant uint  KV_TQ32_SIGN_MASK = 0x6A09E667u;
constant float KV_TQ32_INV_SQRT  = 0.17677669529663689f;

constant float KV_TQ4_LUT[16] = {
	-2.7326f, -2.0690f, -1.6180f, -1.2562f,
	-0.9424f, -0.6568f, -0.3881f, -0.1284f,
	+0.1284f, +0.3881f, +0.6568f, +0.9424f,
	+1.2562f, +1.6180f, +2.0690f, +2.7326f
};

constant float KV_TQ3_LUT[8] = {
	-2.1519f, -1.3439f, -0.7560f, -0.2451f,
	+0.2451f, +0.7560f, +1.3439f, +2.1519f
};

inline bool kv_type_is_rotated(uint kv_type)
{
	return kv_type == KV_TYPE_TQ4 || kv_type == KV_TYPE_TQ3;
}

inline bool kv_type_uses_group32(uint kv_type)
{
	return kv_type == KV_TYPE_Q8_0 || kv_type == KV_TYPE_Q4_0 ||
	       kv_type == KV_TYPE_TQ4 || kv_type == KV_TYPE_TQ3;
}

inline uint kv_group_bytes(uint kv_type)
{
	if (kv_type == KV_TYPE_F16 || kv_type == KV_TYPE_BF16)
		return 64u;
	if (kv_type == KV_TYPE_Q8_0)
		return 34u;
	if (kv_type == KV_TYPE_F8_E4M3)
		return 32u;
	if (kv_type == KV_TYPE_TQ3)
		return 14u;
	return 18u; /* Q4_0, TQ4 */
}

inline void kv_fwht32_local(thread float *v)
{
	for (uint len = 1u; len < 32u; len <<= 1) {
		const uint step = len << 1;
		for (uint i = 0u; i < 32u; i += step) {
			for (uint j = 0u; j < len; j++) {
				const float a = v[i + j];
				const float b = v[i + j + len];
				v[i + j]       = a + b;
				v[i + j + len] = a - b;
			}
		}
	}
	for (uint j = 0u; j < 32u; j++)
		v[j] *= KV_TQ32_INV_SQRT;
}

inline void kv_rht32_forward_local(thread float *v)
{
	for (uint j = 0u; j < 32u; j++) {
		if (((KV_TQ32_SIGN_MASK >> j) & 1u) != 0u)
			v[j] = -v[j];
	}
	kv_fwht32_local(v);
}

inline void kv_rht32_inverse_local(thread float *v)
{
	kv_fwht32_local(v);
	for (uint j = 0u; j < 32u; j++) {
		if (((KV_TQ32_SIGN_MASK >> j) & 1u) != 0u)
			v[j] = -v[j];
	}
}

inline float kv_fwht32_wave(float x, uint lane)
{
	#pragma unroll
	for (uint stride = 1u; stride < 32u; stride <<= 1) {
		const float other = simd_shuffle_xor(x, ushort(stride));
		const bool  hi    = ((lane & stride) != 0u);
		x = hi ? (other - x) : (x + other);
	}
	return x * KV_TQ32_INV_SQRT;
}

inline float kv_rht32_forward_wave(float x, uint lane)
{
	if (((KV_TQ32_SIGN_MASK >> lane) & 1u) != 0u)
		x = -x;
	return kv_fwht32_wave(x, lane);
}

inline float kv_rht32_inverse_wave(float x, uint lane)
{
	x = kv_fwht32_wave(x, lane);
	if (((KV_TQ32_SIGN_MASK >> lane) & 1u) != 0u)
		x = -x;
	return x;
}

inline uint kv_tq4_quant_idx(float z)
{
	const float az = fabs(z);
	uint mag = 0u;
	if (az < 1.09930f) {
		if (az < 0.52245f)
			mag = (az < 0.25825f) ? 0u : 1u;
		else
			mag = (az < 0.79960f) ? 2u : 3u;
	} else {
		if (az < 1.84350f)
			mag = (az < 1.43710f) ? 4u : 5u;
		else
			mag = (az < 2.40080f) ? 6u : 7u;
	}
	return (z < 0.0f) ? (7u - mag) : (8u + mag);
}

inline uint kv_tq3_quant_idx(float z)
{
	const float az = fabs(z);
	uint mag = 0u;
	if (az < 1.04995f)
		mag = (az < 0.50055f) ? 0u : 1u;
	else
		mag = (az < 1.74790f) ? 2u : 3u;
	return (z < 0.0f) ? (3u - mag) : (4u + mag);
}

inline uint kv_tq3_unpack_idx(device const uchar *qs, uint j)
{
	const uint bit  = j * 3u;
	const uint bi   = bit >> 3;
	const uint sh   = bit & 7u;
	const uint pair = uint(qs[bi]) | ((bi + 1u < 12u) ? (uint(qs[bi + 1u]) << 8) : 0u);
	return (pair >> sh) & 7u;
}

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

inline ushort kv_tq_scale_f16_bits(float sum_sq)
{
	const float mean_sq = sum_sq * (1.0f / 32.0f);
	const uint  bits    = as_type<uint>(mean_sq) & 0x7FFFFFFFu;
	if (bits > 0x7F800000u)
		return ushort(0u);
	if (bits == 0x7F800000u)
		return ushort(0x7BFFu);
	const float sigma = precise::sqrt(mean_sq);
	return (sigma >= 65504.0f) ? ushort(0x7BFFu) : as_type<ushort>(half(sigma));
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
	if (kv_type == KV_TYPE_BF16) {
		device ushort *dst_b = (device ushort *)dst;
		for (uint j = 0u; j < 32u; j++)
			dst_b[j] = f32_to_bf16_bits(src32[j]);
		return;
	}
	if (kv_type == KV_TYPE_F8_E4M3) {
		for (uint j = 0u; j < 32u; j++)
			dst[j] = kv_f32_to_fp8_e4m3fn(src32[j]);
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
			if ((as_type<uint>(scaled) & 0x7FFFFFFFu) >= 0x7F800000u)
				scaled = 0.0f;
			else
				scaled = clamp(scaled, -127.0f, 127.0f);
			const int q = clamp(int(rint(scaled)), -127, 127);
			qs[j] = char(q);
		}
		return;
	}
	if (kv_type == KV_TYPE_Q4_0) {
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
		return;
	}
	if (kv_type == KV_TYPE_TQ4) {
		float y[32];
		for (uint j = 0u; j < 32u; j++) {
			const float v = src32[j];
			y[j] = ((as_type<uint>(v) & 0x7FFFFFFFu) < 0x7F800000u) ? v : 0.0f;
		}
		kv_rht32_forward_local(y);
		float sum_sq = 0.0f;
		for (uint j = 0u; j < 32u; j++) {
			if ((as_type<uint>(y[j]) & 0x7FFFFFFFu) >= 0x7F800000u)
				y[j] = 0.0f;
			sum_sq += y[j] * y[j];
		}
		const ushort d_bits = kv_tq_scale_f16_bits(sum_sq);
		const half   dh     = as_type<half>(d_bits);
		const float  d      = float(dh);
		const float  id     = (d >= 1e-30f) ? precise::divide(1.0f, d) : 0.0f;
		*(device half *)dst = dh;
		device uchar *qs = dst + 2u;
		for (uint j = 0u; j < 16u; j++) {
			const uint lo = kv_tq4_quant_idx(y[j] * id);
			const uint hi = kv_tq4_quant_idx(y[j + 16u] * id);
			qs[j] = uchar((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
		}
		return;
	}
	if (kv_type != KV_TYPE_TQ3)
		return;
	float y[32];
	for (uint j = 0u; j < 32u; j++) {
		const float v = src32[j];
		y[j] = ((as_type<uint>(v) & 0x7FFFFFFFu) < 0x7F800000u) ? v : 0.0f;
	}
	kv_rht32_forward_local(y);
	float sum_sq = 0.0f;
	for (uint j = 0u; j < 32u; j++) {
		if ((as_type<uint>(y[j]) & 0x7FFFFFFFu) >= 0x7F800000u)
			y[j] = 0.0f;
		sum_sq += y[j] * y[j];
	}
	const ushort d_bits = kv_tq_scale_f16_bits(sum_sq);
	const half   dh     = as_type<half>(d_bits);
	const float  d      = float(dh);
	const float  id     = (d >= 1e-30f) ? precise::divide(1.0f, d) : 0.0f;
	*(device half *)dst = dh;
	device uchar *qs = dst + 2u;
	uint w0 = 0u;
	uint w1 = 0u;
	uint w2 = 0u;
	for (uint j = 0u; j < 32u; j++) {
		const uint idx = kv_tq3_quant_idx(y[j] * id);
		const uint bit = j * 3u;
		if (bit < 32u) {
			w0 |= idx << bit;
			if (bit + 3u > 32u)
				w1 |= idx >> (32u - bit);
		} else if (bit < 64u) {
			const uint b = bit - 32u;
			w1 |= idx << b;
			if (b + 3u > 32u)
				w2 |= idx >> (32u - b);
		} else {
			w2 |= idx << (bit - 64u);
		}
	}
	for (uint i = 0u; i < 4u; i++) {
		qs[i]      = uchar((w0 >> (i * 8u)) & 0xFFu);
		qs[i + 4u] = uchar((w1 >> (i * 8u)) & 0xFFu);
		qs[i + 8u] = uchar((w2 >> (i * 8u)) & 0xFFu);
	}
}

inline float kv_load_elem(uint kv_type,
			  device const uchar *row,
			  uint d)
{
	if (kv_type == KV_TYPE_F16)
		return float(((device const half *)row)[d]);
	if (kv_type == KV_TYPE_BF16)
		return bf16_bits_to_f32(((device const ushort *)row)[d]);
	if (kv_type == KV_TYPE_F8_E4M3)
		return fp8_e4m3fn_to_f32(row[d]);
	const uint grp = d >> 5;
	const uint j   = d & 31u;
	if (kv_type == KV_TYPE_Q8_0) {
		device const uchar *blk = row + ulong(grp) * 34ul;
		const float sc = float(*(device const half *)blk);
		const int q    = int(as_type<char>(blk[2u + j]));
		return sc * float(q);
	}
	if (kv_type == KV_TYPE_Q4_0) {
		device const uchar *blk = row + ulong(grp) * 18ul;
		const float sc = float(*(device const half *)blk);
		const uchar b  = blk[2u + (j & 15u)];
		const int nib  = (j < 16u) ? int(b & 0x0Fu) : int(b >> 4);
		return sc * float(nib - 8);
	}
	if (kv_type == KV_TYPE_TQ4) {
		device const uchar *blk = row + ulong(grp) * 18ul;
		const float sc = float(*(device const half *)blk);
		const uchar b  = blk[2u + (j & 15u)];
		const uint idx = (j < 16u) ? uint(b & 0x0Fu) : uint(b >> 4);
		return sc * KV_TQ4_LUT[idx];
	}
	device const uchar *blk = row + ulong(grp) * 14ul;
	const float sc = float(*(device const half *)blk);
	return sc * KV_TQ3_LUT[kv_tq3_unpack_idx(blk + 2u, j)];
}

/* Four consecutive elements d .. d + 3 of a row (d % 4 == 0). */
inline float4 kv_load4(uint kv_type, device const uchar *row, uint d)
{
	if (kv_type == KV_TYPE_F16)
		return float4(*(device const half4 *)(row + ulong(d) * 2ul));
	if (kv_type == KV_TYPE_BF16) {
		device const ushort *p = (device const ushort *)(row + ulong(d) * 2ul);
		return float4(bf16_bits_to_f32(p[0]), bf16_bits_to_f32(p[1]),
			      bf16_bits_to_f32(p[2]), bf16_bits_to_f32(p[3]));
	}
	if (kv_type == KV_TYPE_F8_E4M3) {
		device const uchar *p = row + ulong(d);
		return float4(fp8_e4m3fn_to_f32(p[0]), fp8_e4m3fn_to_f32(p[1]),
			      fp8_e4m3fn_to_f32(p[2]), fp8_e4m3fn_to_f32(p[3]));
	}
	const uint grp = d >> 5;
	const uint j   = d & 31u;
	if (kv_type == KV_TYPE_Q8_0) {
		device const uchar *blk = row + ulong(grp) * 34ul;
		const float sc = float(*(device const half *)blk);
		device const uchar *qs = blk + 2u + j;
		return sc * float4(float(as_type<char>(qs[0])), float(as_type<char>(qs[1])),
				   float(as_type<char>(qs[2])), float(as_type<char>(qs[3])));
	}
	if (kv_type == KV_TYPE_Q4_0) {
		device const uchar *blk = row + ulong(grp) * 18ul;
		const float sc = float(*(device const half *)blk);
		device const uchar *qs = blk + 2u + (j & 15u);
		const uint shift = (j < 16u) ? 0u : 4u;
		return sc * float4(float(int((uint(qs[0]) >> shift) & 0x0Fu) - 8),
				   float(int((uint(qs[1]) >> shift) & 0x0Fu) - 8),
				   float(int((uint(qs[2]) >> shift) & 0x0Fu) - 8),
				   float(int((uint(qs[3]) >> shift) & 0x0Fu) - 8));
	}
	if (kv_type == KV_TYPE_TQ4) {
		device const uchar *blk = row + ulong(grp) * 18ul;
		const float sc = float(*(device const half *)blk);
		device const uchar *qs = blk + 2u + (j & 15u);
		const uint shift = (j < 16u) ? 0u : 4u;
		return sc * float4(KV_TQ4_LUT[(uint(qs[0]) >> shift) & 0x0Fu],
				   KV_TQ4_LUT[(uint(qs[1]) >> shift) & 0x0Fu],
				   KV_TQ4_LUT[(uint(qs[2]) >> shift) & 0x0Fu],
				   KV_TQ4_LUT[(uint(qs[3]) >> shift) & 0x0Fu]);
	}
	device const uchar *blk = row + ulong(grp) * 14ul;
	const float sc = float(*(device const half *)blk);
	device const uchar *qs = blk + 2u;
	return sc * float4(KV_TQ3_LUT[kv_tq3_unpack_idx(qs, j + 0u)],
			   KV_TQ3_LUT[kv_tq3_unpack_idx(qs, j + 1u)],
			   KV_TQ3_LUT[kv_tq3_unpack_idx(qs, j + 2u)],
			   KV_TQ3_LUT[kv_tq3_unpack_idx(qs, j + 3u)]);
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

inline uint swa_min_key_pos_metal(uint q_pos, uint window, uint is_chunked)
{
	if (window == 0u)
		return 0u;
	if (is_chunked != 0u)
		return (q_pos / window) * window;
	return (q_pos >= window) ? (q_pos + 1u - window) : 0u;
}

#endif /* CINDER_ENGINE_METAL_COMMON_METAL */
