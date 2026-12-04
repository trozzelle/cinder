/*
 * Cinder: engine/kernels/metal_common.metal
 *
 * Shared Metal 4 MSL constants, scalar/plane decoding helpers, activation
 * primitives, and GGML/tile constants shared across format kernel modules
 * and core model ops.
 */
#ifndef CINDER_ENGINE_METAL_COMMON_METAL
#define CINDER_ENGINE_METAL_COMMON_METAL

constant uint GGML_F32    = 0u;
constant uint GGML_F16    = 1u;
constant uint GGML_Q4_0   = 2u;
constant uint GGML_Q5_0   = 6u;
constant uint GGML_Q5_1   = 7u;
constant uint GGML_Q8_0   = 8u;
constant uint GGML_Q2_K   = 10u;
constant uint GGML_Q3_K   = 11u;
constant uint GGML_Q4_K   = 12u;
constant uint GGML_Q5_K   = 13u;
constant uint GGML_Q6_K   = 14u;
constant uint GGML_IQ3_XXS = 18u;
constant uint GGML_IQ4_NL = 20u;
constant uint GGML_IQ3_S  = 21u;
constant uint GGML_IQ4_XS = 23u;
constant uint GGML_BF16   = 30u;
constant uint GGML_NVFP4  = 40u;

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

#endif /* CINDER_ENGINE_METAL_COMMON_METAL */
