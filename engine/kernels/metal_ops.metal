/*
 * Cinder Stage 2b.1 / 2b.2: engine/kernels/metal_ops.metal
 *
 * Apple Silicon Metal 4 MSL compute kernels matching the exact numerical
 * contract of CpuRefBackend across:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5/3.6 MoE (qwen35moe: top-K routed experts + gated shared expert + expert-split)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC + QSA sparse indexer + PLE + GDN sigmoid + MoE + MTP)
 *   - GGML types: F32 (0), F16 (1), Q4_0 (2), Q5_0 (6), Q5_1 (7), Q8_0 (8),
 *                 Q4_K (12), Q5_K (13), Q6_K (14), IQ4_NL (20), BF16 (30)
 */

#include <metal_stdlib>
using namespace metal;

#include "metal_params.h"

/* -------------------------------------------------------------------------- */
/* Math & GGML block helpers                                                  */
/* -------------------------------------------------------------------------- */

constant uint GGML_F32    = 0u;
constant uint GGML_F16    = 1u;
constant uint GGML_Q4_0   = 2u;
constant uint GGML_Q5_0   = 6u;
constant uint GGML_Q5_1   = 7u;
constant uint GGML_Q8_0   = 8u;
constant uint GGML_Q4_K   = 12u;
constant uint GGML_Q5_K   = 13u;
constant uint GGML_Q6_K   = 14u;
constant uint GGML_IQ4_NL    = 20u;
constant uint GGML_BF16      = 30u;
constant uint GGML_MLX_Q4_G32  = 100u;
constant uint GGML_MLX_Q4_G64  = 101u;
constant uint GGML_MLX_Q4_G128 = 102u;
constant uint GGML_MLX_Q8_G32  = 103u;
constant uint GGML_MLX_Q8_G64  = 104u;
constant uint GGML_MLX_Q8_G128 = 105u;

constant char kvalues_iq4nl[16] = {
	-127, -104, -83, -65, -49, -35, -22, -10,
	   1,   13,  25,  38,  53,  69,  89, 113
};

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

/* -------------------------------------------------------------------------- */
/* Vectorized simdgroup dot-product primitives (32 lanes -> scalar sum)       */
/* Reused identically by single-token decode matmul AND MoE routed experts!   */
/* -------------------------------------------------------------------------- */

template <uint QTYPE>
inline float dot_quant_row_simd(device const float *x,
				device const uchar *wr,
				uint K,
				uint lane);

template <>
inline float dot_quant_row_simd<GGML_F32>(device const float *x,
					  device const uchar *wr,
					  uint K,
					  uint lane)
{
	device const float *wf = (device const float *)wr;
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint K4 = K >> 2;
		device const float4 *x4 = (device const float4 *)x;
		device const float4 *w4 = (device const float4 *)wf;
		float4 acc = float4(0.0f);
		for (uint i = lane; i < K4; i += 32u)
			acc = fma(x4[i], w4[i], acc);
		sum = (acc.x + acc.y) + (acc.z + acc.w);
	} else {
		for (uint i = lane; i < K; i += 32u)
			sum = fma(x[i], wf[i], sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_F16>(device const float *x,
					  device const uchar *wr,
					  uint K,
					  uint lane)
{
	device const half *wh = (device const half *)wr;
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint K4 = K >> 2;
		device const float4 *x4 = (device const float4 *)x;
		device const half4  *w4 = (device const half4 *)wh;
		float4 acc = float4(0.0f);
		for (uint i = lane; i < K4; i += 32u)
			acc = fma(x4[i], float4(w4[i]), acc);
		sum = (acc.x + acc.y) + (acc.z + acc.w);
	} else {
		for (uint i = lane; i < K; i += 32u)
			sum = fma(x[i], float(wh[i]), sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_BF16>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	device const ushort *wb = (device const ushort *)wr;
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint K4 = K >> 2;
		device const float4  *x4 = (device const float4 *)x;
		device const ushort4 *w4 = (device const ushort4 *)wb;
		float4 acc = float4(0.0f);
		for (uint i = lane; i < K4; i += 32u) {
			const ushort4 u = w4[i];
			const float4 wf = float4(as_type<float>(uint(u.x) << 16),
						 as_type<float>(uint(u.y) << 16),
						 as_type<float>(uint(u.z) << 16),
						 as_type<float>(uint(u.w) << 16));
			acc = fma(x4[i], wf, acc);
		}
		sum = (acc.x + acc.y) + (acc.z + acc.w);
	} else {
		for (uint i = lane; i < K; i += 32u)
			sum = fma(x[i], as_type<float>(uint(wb[i]) << 16), sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q4_0>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * float(int(q0 & 0x0Fu) - 8) +
				   xlo.y * float(int(q1 & 0x0Fu) - 8) +
				   xhi.x * float(int(q0 >> 4) - 8) +
				   xhi.y * float(int(q1 >> 4) - 8);
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * float(int(q & 0x0Fu) - 8) +
					   xb[16u + lane] * float(int(q >> 4) - 8);
			sum = fma(d, bsum, sum);
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_IQ4_NL>(device const float *x,
					     device const uchar *wr,
					     uint K,
					     uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * float(int(kvalues_iq4nl[q0 & 0x0Fu])) +
				   xlo.y * float(int(kvalues_iq4nl[q1 & 0x0Fu])) +
				   xhi.x * float(int(kvalues_iq4nl[q0 >> 4])) +
				   xhi.y * float(int(kvalues_iq4nl[q1 >> 4]));
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * float(int(kvalues_iq4nl[q & 0x0Fu])) +
					   xb[16u + lane] * float(int(kvalues_iq4nl[q >> 4]));
			sum = fma(d, bsum, sum);
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q5_0>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 22ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qhp = (device const ushort *)(blk + 2u);
		const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
		const ushort q16 = *(device const ushort *)(blk + 6u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * (float((q0 & 0x0Fu) | xh0_0) - 16.0f) +
				   xlo.y * (float((q1 & 0x0Fu) | xh0_1) - 16.0f) +
				   xhi.x * (float((q0 >> 4) | xh1_0) - 16.0f) +
				   xhi.y * (float((q1 >> 4) | xh1_1) - 16.0f);
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 22ul;
			const float d = float(*(device const half *)blk);
			device const ushort *qhp = (device const ushort *)(blk + 2u);
			const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
			const uchar q = blk[6u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * (float((q & 0x0Fu) | xh0) - 16.0f) +
					   xb[16u + lane] * (float((q >> 4) | xh1) - 16.0f);
			sum = fma(d, bsum, sum);
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q5_1>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 24ul;
		const half2 dm = *(device const half2 *)blk;
		const float d = float(dm.x);
		const float m = float(dm.y);
		const uint qh = *(device const uint *)(blk + 4u);
		const ushort q16 = *(device const ushort *)(blk + 8u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bq = xlo.x * float((q0 & 0x0Fu) | xh0_0) +
				 xlo.y * float((q1 & 0x0Fu) | xh0_1) +
				 xhi.x * float((q0 >> 4) | xh1_0) +
				 xhi.y * float((q1 >> 4) | xh1_1);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fma(d, bq, fma(m, bx, sum));
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 24ul;
			const half2 dm = *(device const half2 *)blk;
			const float d = float(dm.x);
			const float m = float(dm.y);
			const uint qh = *(device const uint *)(blk + 4u);
			const uchar q = blk[8u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			device const float *xb = x + ulong(b) * 32ul;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * float((q & 0x0Fu) | xh0) + x1 * float((q >> 4) | xh1);
			sum = fma(d, bq, fma(m, x0 + x1, sum));
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q8_0>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb     = K >> 5;
	const uint lane_b = lane >> 3;
	const uint off    = (lane & 7u) * 4u;
	float sum = 0.0f;

	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qp = (device const ushort *)(blk + 2u + off);
		const char4 qv = as_type<char4>(ushort2(qp[0], qp[1]));
		const float4 xv = *(device const float4 *)(x + ulong(b) * 32ul + off);
		sum = fma(d, dot(xv, float4(qv)), sum);
	}
	for (uint b = b0; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float d = float(*(device const half *)blk);
		const int q = int(as_type<char>(blk[2u + lane]));
		sum = fma(d, x[b * 32u + lane] * float(q), sum);
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q4_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb  = K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 144ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint q4 = *(device const uint *)(blk + 16u + j * 32u + off);
		const float4 lo = float4(float(q4 & 0x0Fu),
					 float((q4 >> 8) & 0x0Fu),
					 float((q4 >> 16) & 0x0Fu),
					 float((q4 >> 24) & 0x0Fu));
		const float4 hi = float4(float((q4 >> 4) & 0x0Fu),
					 float((q4 >> 12) & 0x0Fu),
					 float((q4 >> 20) & 0x0Fu),
					 float((q4 >> 28) & 0x0Fu));

		device const float *xb = x + ulong(b) * 256ul + j * 64u + off;
		const float4 xv0 = *(device const float4 *)xb;
		const float4 xv1 = *(device const float4 *)(xb + 32u);

		sum = fma(d1, dot(xv0, lo), fma(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fma(d2, dot(xv1, hi), fma(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q5_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb  = K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;
	const uint u1  = 1u << (2u * j);
	const uint u2  = 2u << (2u * j);
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 176ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint qh4 = *(device const uint *)(blk + 16u + off);
		const uint q4  = *(device const uint *)(blk + 48u + j * 32u + off);
		const float4 lo = float4(
			float((q4 & 0x0Fu)         + ((qh4 & u1)         ? 16u : 0u)),
			float(((q4 >> 8) & 0x0Fu)  + (((qh4 >> 8) & u1)  ? 16u : 0u)),
			float(((q4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u1) ? 16u : 0u)),
			float(((q4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u1) ? 16u : 0u)));
		const float4 hi = float4(
			float(((q4 >> 4) & 0x0Fu)  + ((qh4 & u2)         ? 16u : 0u)),
			float(((q4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u2)  ? 16u : 0u)),
			float(((q4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u2) ? 16u : 0u)),
			float(((q4 >> 28) & 0x0Fu) + (((qh4 >> 24) & u2) ? 16u : 0u)));

		device const float *xb = x + ulong(b) * 256ul + j * 64u + off;
		const float4 xv0 = *(device const float4 *)xb;
		const float4 xv1 = *(device const float4 *)(xb + 32u);

		sum = fma(d1, dot(xv0, lo), fma(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fma(d2, dot(xv1, hi), fma(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_Q6_K>(device const float *x,
					   device const uchar *wr,
					   uint K,
					   uint lane)
{
	const uint nb  = K >> 8;
	const uint n   = lane >> 4;
	const uint off = (lane & 15u) * 2u;
	const uint is  = (lane & 15u) >> 3;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 210ul;
		device const uchar *qlp = blk + n * 64u;
		device const uchar *qhp = blk + 128u + n * 32u;
		device const char  *scp = (device const char *)(blk + 192u + n * 8u);
		const float d = float(*(device const half *)(blk + 208u));

		const ushort ql0_2 = *(device const ushort *)(qlp + off);
		const ushort ql1_2 = *(device const ushort *)(qlp + 32u + off);
		const ushort qh_2  = *(device const ushort *)(qhp + off);

		const uchar ql0a = uchar(ql0_2 & 0xFFu), ql0b = uchar(ql0_2 >> 8);
		const uchar ql1a = uchar(ql1_2 & 0xFFu), ql1b = uchar(ql1_2 >> 8);
		const uchar qha  = uchar(qh_2  & 0xFFu), qhb  = uchar(qh_2  >> 8);

		const float2 q1 = float2(float(int((ql0a & 0x0Fu) | (((qha >> 0) & 3u) << 4)) - 32),
					 float(int((ql0b & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32));
		const float2 q2 = float2(float(int((ql1a & 0x0Fu) | (((qha >> 2) & 3u) << 4)) - 32),
					 float(int((ql1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32));
		const float2 q3 = float2(float(int((ql0a >> 4)    | (((qha >> 4) & 3u) << 4)) - 32),
					 float(int((ql0b >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32));
		const float2 q4 = float2(float(int((ql1a >> 4)    | (((qha >> 6) & 3u) << 4)) - 32),
					 float(int((ql1b >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32));

		device const float *xn = x + ulong(b) * 256ul + n * 128u + off;
		const float2 x0 = *(device const float2 *)(xn +  0u);
		const float2 x1 = *(device const float2 *)(xn + 32u);
		const float2 x2 = *(device const float2 *)(xn + 64u);
		const float2 x3 = *(device const float2 *)(xn + 96u);

		const float bsum = float(scp[is + 0u]) * dot(x0, q1) +
				   float(scp[is + 2u]) * dot(x1, q2) +
				   float(scp[is + 4u]) * dot(x2, q3) +
				   float(scp[is + 6u]) * dot(x3, q4);
		sum = fma(d, bsum, sum);
	}
	return simd_sum(sum);
}

template <uint G>
inline float dot_mlx_q4_simd(device const float *x,
			     device const uchar *wr,
			     uint K,
			     uint lane)
{
	const uint nb = K / G;
	const ulong blk_bytes = 8ul + ulong(G >> 1);
	const uint elems_per_lane = G >> 5;
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * blk_bytes;
		const float sc = *(device const float *)blk;
		const float bi = *(device const float *)(blk + 4u);
		device const uint *qs = (device const uint *)(blk + 8u);
		device const float *xb = x + ulong(b) * ulong(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		for (uint e = 0u; e < elems_per_lane; e++) {
			const uint i = e * 32u + lane;
			const uint w = qs[i >> 3];
			const uint q = (w >> ((i & 7u) * 4u)) & 0xFu;
			const float xv = xb[i];
			acc_q = fma(xv, float(q), acc_q);
			acc_x += xv;
		}
		sum = fma(sc, acc_q, fma(bi, acc_x, sum));
	}
	return simd_sum(sum);
}

template <uint G>
inline float dot_mlx_q8_simd(device const float *x,
			     device const uchar *wr,
			     uint K,
			     uint lane)
{
	const uint nb = K / G;
	const ulong blk_bytes = 8ul + ulong(G);
	float sum = 0.0f;

	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * blk_bytes;
		const float sc = *(device const float *)blk;
		const float bi = *(device const float *)(blk + 4u);
		device const uchar *qb = blk + 8u;
		device const float *xb = x + ulong(b) * ulong(G);

		float acc_q = 0.0f;
		float acc_x = 0.0f;
		const uint elems_per_lane = G >> 5;
		for (uint e = 0u; e < elems_per_lane; e++) {
			const uint i = e * 32u + lane;
			const float xv = xb[i];
			acc_q = fma(xv, float(qb[i]), acc_q);
			acc_x += xv;
		}
		sum = fma(sc, acc_q, fma(bi, acc_x, sum));
	}
	return simd_sum(sum);
}

template <> inline float dot_quant_row_simd<GGML_MLX_Q4_G32>(device const float *x, device const uchar *wr, uint K, uint lane)  { return dot_mlx_q4_simd<32u>(x, wr, K, lane); }
template <> inline float dot_quant_row_simd<GGML_MLX_Q4_G64>(device const float *x, device const uchar *wr, uint K, uint lane)  { return dot_mlx_q4_simd<64u>(x, wr, K, lane); }
template <> inline float dot_quant_row_simd<GGML_MLX_Q4_G128>(device const float *x, device const uchar *wr, uint K, uint lane) { return dot_mlx_q4_simd<128u>(x, wr, K, lane); }
template <> inline float dot_quant_row_simd<GGML_MLX_Q8_G32>(device const float *x, device const uchar *wr, uint K, uint lane)  { return dot_mlx_q8_simd<32u>(x, wr, K, lane); }
template <> inline float dot_quant_row_simd<GGML_MLX_Q8_G64>(device const float *x, device const uchar *wr, uint K, uint lane)  { return dot_mlx_q8_simd<64u>(x, wr, K, lane); }
template <> inline float dot_quant_row_simd<GGML_MLX_Q8_G128>(device const float *x, device const uchar *wr, uint K, uint lane) { return dot_mlx_q8_simd<128u>(x, wr, K, lane); }

inline float dot_quant_row_any(uint qtype,
			       device const float *x,
			       device const uchar *wr,
			       uint K,
			       uint lane)
{
	switch (qtype) {
	case GGML_F32:         return dot_quant_row_simd<GGML_F32>(x, wr, K, lane);
	case GGML_F16:         return dot_quant_row_simd<GGML_F16>(x, wr, K, lane);
	case GGML_BF16:        return dot_quant_row_simd<GGML_BF16>(x, wr, K, lane);
	case GGML_Q4_0:        return dot_quant_row_simd<GGML_Q4_0>(x, wr, K, lane);
	case GGML_Q5_0:        return dot_quant_row_simd<GGML_Q5_0>(x, wr, K, lane);
	case GGML_Q5_1:        return dot_quant_row_simd<GGML_Q5_1>(x, wr, K, lane);
	case GGML_Q8_0:        return dot_quant_row_simd<GGML_Q8_0>(x, wr, K, lane);
	case GGML_Q4_K:        return dot_quant_row_simd<GGML_Q4_K>(x, wr, K, lane);
	case GGML_Q5_K:        return dot_quant_row_simd<GGML_Q5_K>(x, wr, K, lane);
	case GGML_Q6_K:        return dot_quant_row_simd<GGML_Q6_K>(x, wr, K, lane);
	case GGML_IQ4_NL:      return dot_quant_row_simd<GGML_IQ4_NL>(x, wr, K, lane);
	case GGML_MLX_Q4_G32:  return dot_quant_row_simd<GGML_MLX_Q4_G32>(x, wr, K, lane);
	case GGML_MLX_Q4_G64:  return dot_quant_row_simd<GGML_MLX_Q4_G64>(x, wr, K, lane);
	case GGML_MLX_Q4_G128: return dot_quant_row_simd<GGML_MLX_Q4_G128>(x, wr, K, lane);
	case GGML_MLX_Q8_G32:  return dot_quant_row_simd<GGML_MLX_Q8_G32>(x, wr, K, lane);
	case GGML_MLX_Q8_G64:  return dot_quant_row_simd<GGML_MLX_Q8_G64>(x, wr, K, lane);
	case GGML_MLX_Q8_G128: return dot_quant_row_simd<GGML_MLX_Q8_G128>(x, wr, K, lane);
	default:               return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize token_embd rows into FP32 [n_tokens, d_model]  */
/*    Grid: (n_tokens, 1, 1) threadgroups, 256 threads per threadgroup        */
/* -------------------------------------------------------------------------- */

kernel void embed_lookup(device const uchar  *emb_w     [[buffer(0)]],
			 device const int    *token_ids [[buffer(1)]],
			 device float        *out       [[buffer(2)]],
			 constant EmbedParams &p        [[buffer(3)]],
			 uint tgid                      [[threadgroup_position_in_grid]],
			 uint tid                       [[thread_index_in_threadgroup]],
			 uint tg_size                   [[threads_per_threadgroup]],
			 uint sg                        [[simdgroup_index_in_threadgroup]],
			 uint lane                      [[thread_index_in_simdgroup]],
			 uint n_sg                      [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_tokens)
		return;

	const uint tok = uint(token_ids[tgid]);
	device const uchar *row = emb_w + ulong(tok) * ulong(p.row_bytes);
	device float *dst = out + ulong(tgid) * ulong(p.d_model);
	const uint d = p.d_model;

	switch (p.ggml_type) {
	case GGML_F32: {
		device const float *src = (device const float *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = src[i];
		return;
	}
	case GGML_F16: {
		device const half *src = (device const half *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = float(src[i]);
		return;
	}
	case GGML_BF16: {
		device const ushort *src = (device const ushort *)row;
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = as_type<float>(uint(src[i]) << 16);
		return;
	}
	case GGML_Q4_0: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 18ul;
				const float sc = float(*(device const half *)blk);
				const uchar q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * float(int(q & 0x0Fu) - 8);
				dst[b * 32u + 16u + lane] = sc * float(int(q >> 4) - 8);
			}
		}
		return;
	}
	case GGML_IQ4_NL: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 18ul;
				const float sc = float(*(device const half *)blk);
				const uchar q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * float(int(kvalues_iq4nl[q & 0x0Fu]));
				dst[b * 32u + 16u + lane] = sc * float(int(kvalues_iq4nl[q >> 4]));
			}
		}
		return;
	}
	case GGML_Q5_0: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 22ul;
				const float sc = float(*(device const half *)blk);
				device const ushort *qhp = (device const ushort *)(blk + 2u);
				const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
				const uchar q = blk[6u + lane];
				const uint xh0 = ((qh >> lane) & 1u) << 4;
				const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * (float((q & 0x0Fu) | xh0) - 16.0f);
				dst[b * 32u + 16u + lane] = sc * (float((q >> 4) | xh1) - 16.0f);
			}
		}
		return;
	}
	case GGML_Q5_1: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 24ul;
				const half2 dm = *(device const half2 *)blk;
				const float sc = float(dm.x);
				const float mv = float(dm.y);
				const uint qh = *(device const uint *)(blk + 4u);
				const uchar q = blk[8u + lane];
				const uint xh0 = ((qh >> lane) & 1u) << 4;
				const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * float((q & 0x0Fu) | xh0) + mv;
				dst[b * 32u + 16u + lane] = sc * float((q >> 4) | xh1) + mv;
			}
		}
		return;
	}
	case GGML_Q8_0: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			device const uchar *blk = row + ulong(b) * 34ul;
			const float sc = float(*(device const half *)blk);
			const int q = int(as_type<char>(blk[2u + lane]));
			dst[b * 32u + lane] = sc * float(q);
		}
		return;
	}
	case GGML_Q4_K: {
		const uint nb = d >> 8;
		const uint total_groups = nb * 4u;
		for (uint gj = sg; gj < total_groups; gj += n_sg) {
			const uint b = gj >> 2;
			const uint j = gj & 3u;
			device const uchar *blk = row + ulong(b) * 144ul;
			const half2 dm = *(device const half2 *)blk;
			const float sc = float(dm.x);
			const float mv = float(dm.y);
			device const uchar *scales = blk + 4u;
			device const uchar *qs = blk + 16u;

			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * float(sc0);
			const float min1 = mv * float(m0);
			const float d2   = sc * float(sc1);
			const float min2 = mv * float(m1);

			const uchar q = qs[j * 32u + lane];
			const uint base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * float(q & 0x0Fu) - min1;
			dst[base + 32u + lane] = d2 * float(q >> 4)    - min2;
		}
		return;
	}
	case GGML_Q5_K: {
		const uint nb = d >> 8;
		const uint total_groups = nb * 4u;
		for (uint gj = sg; gj < total_groups; gj += n_sg) {
			const uint b = gj >> 2;
			const uint j = gj & 3u;
			device const uchar *blk = row + ulong(b) * 176ul;
			const half2 dm = *(device const half2 *)blk;
			const float sc = float(dm.x);
			const float mv = float(dm.y);
			device const uchar *scales = blk + 4u;
			device const uchar *qh     = blk + 16u;
			device const uchar *qs     = blk + 48u;

			uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * float(sc0);
			const float min1 = mv * float(m0);
			const float d2   = sc * float(sc1);
			const float min2 = mv * float(m1);

			const uchar q   = qs[j * 32u + lane];
			const uchar qhb = qh[lane];
			const uchar u1  = uchar(1u << (2u * j));
			const uchar u2  = uchar(2u << (2u * j));
			const uint q1   = uint(q & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint q2   = uint(q >> 4)    + ((qhb & u2) ? 16u : 0u);
			const uint base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * float(q1) - min1;
			dst[base + 32u + lane] = d2 * float(q2) - min2;
		}
		return;
	}
	case GGML_Q6_K: {
		const uint nb = d >> 8;
		const uint total_halves = nb * 2u;
		const uint is = lane >> 4;
		for (uint hn = sg; hn < total_halves; hn += n_sg) {
			const uint b = hn >> 1;
			const uint n = hn & 1u;
			device const uchar *blk = row + ulong(b) * 210ul;
			device const uchar *qlp = blk + n * 64u;
			device const uchar *qhp = blk + 128u + n * 32u;
			device const char  *scp = (device const char *)(blk + 192u + n * 8u);
			const float sc = float(*(device const half *)(blk + 208u));

			const uchar ql0 = qlp[lane];
			const uchar ql1 = qlp[lane + 32u];
			const uchar qhv = qhp[lane];

			const int q1 = int((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int q2 = int((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int q3 = int((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int q4 = int((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const uint base = b * 256u + n * 128u;
			dst[base + lane +  0u] = sc * float(scp[is + 0u]) * float(q1);
			dst[base + lane + 32u] = sc * float(scp[is + 2u]) * float(q2);
			dst[base + lane + 64u] = sc * float(scp[is + 4u]) * float(q3);
			dst[base + lane + 96u] = sc * float(scp[is + 6u]) * float(q4);
		}
		return;
	}
	case GGML_MLX_Q4_G32:
	case GGML_MLX_Q4_G64:
	case GGML_MLX_Q4_G128: {
		const uint G = (p.ggml_type == GGML_MLX_Q4_G32) ? 32u :
			       (p.ggml_type == GGML_MLX_Q4_G64) ? 64u : 128u;
		const ulong blk_bytes = 8ul + ulong(G >> 1);
		const uint nb = d / G;
		for (uint b = sg; b < nb; b += n_sg) {
			device const uchar *blk = row + ulong(b) * blk_bytes;
			const float sc = *(device const float *)blk;
			const float bi = *(device const float *)(blk + 4u);
			device const uint *qs = (device const uint *)(blk + 8u);
			for (uint i = lane; i < G; i += 32u) {
				const uint q = (qs[i >> 3] >> ((i & 7u) * 4u)) & 0xFu;
				dst[b * G + i] = fma(float(q), sc, bi);
			}
		}
		return;
	}
	case GGML_MLX_Q8_G32:
	case GGML_MLX_Q8_G64:
	case GGML_MLX_Q8_G128: {
		const uint G = (p.ggml_type == GGML_MLX_Q8_G32) ? 32u :
			       (p.ggml_type == GGML_MLX_Q8_G64) ? 64u : 128u;
		const ulong blk_bytes = 8ul + ulong(G);
		const uint nb = d / G;
		for (uint b = sg; b < nb; b += n_sg) {
			device const uchar *blk = row + ulong(b) * blk_bytes;
			const float sc = *(device const float *)blk;
			const float bi = *(device const float *)(blk + 4u);
			device const uchar *qb = blk + 8u;
			for (uint i = lane; i < G; i += 32u)
				dst[b * G + i] = fma(float(qb[i]), sc, bi);
		}
		return;
	}
	default:
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. rmsnorm: per-row RMSNorm (supports in-place and x_elem_offset)          */
/*    Grid: (n_rows, 1, 1) threadgroups, <= 256 threads per threadgroup       */
/* -------------------------------------------------------------------------- */

kernel void rmsnorm(device const float    *x   [[buffer(0)]],
		    device const float    *w   [[buffer(1)]],
		    device float          *out [[buffer(2)]],
		    constant RmsNormParams &p  [[buffer(3)]],
		    uint tgid                  [[threadgroup_position_in_grid]],
		    uint tid                   [[thread_index_in_threadgroup]],
		    uint tg_size               [[threads_per_threadgroup]],
		    uint sg                    [[simdgroup_index_in_threadgroup]],
		    uint lane                  [[thread_index_in_simdgroup]],
		    uint n_sg                  [[simdgroups_per_threadgroup]])
{
	if (tgid >= p.n_rows)
		return;

	device const float *xr = x + ulong(p.x_elem_offset) + ulong(tgid) * ulong(p.dim);
	device float *yr = out + ulong(tgid) * ulong(p.dim);

	float ss = 0.0f;
	for (uint i = tid; i < p.dim; i += tg_size) {
		float v = xr[i];
		ss = fma(v, v, ss);
	}

	ss = simd_sum(ss);
	threadgroup float tg_sum[32];
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(p.dim) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = tg_sum[0];
	for (uint i = tid; i < p.dim; i += tg_size)
		yr[i] = xr[i] * inv * w[i];
}

/* -------------------------------------------------------------------------- */
/* 3. Specialized vectorized quantized matrix multiplication kernels          */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads (4 simdgrps)*/
/*    - Single-token decode (nt == 1): vectorized float4/half2/uint path      */
/*    - Batched (nt > 1): scalar-register MATMUL_TILE_T = 4 (zero spill!)     */
/* -------------------------------------------------------------------------- */

constant uint MATMUL_TILE_T = 4u;

kernel void matmul_f32(device const float   *X    [[buffer(0)]],
		       device const uchar   *W    [[buffer(1)]],
		       device const float   *bias [[buffer(2)]],
		       device float         *Y    [[buffer(3)]],
		       constant MatmulParams &p   [[buffer(4)]],
		       uint2 tgid                 [[threadgroup_position_in_grid]],
		       uint  sg                   [[simdgroup_index_in_threadgroup]],
		       uint  lane                 [[thread_index_in_simdgroup]],
		       uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_F32>(x0, wru, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const float *wr = (device const float *)wru;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = wr[i];
		s0 = fma(x0[i], wv, s0);
		s1 = fma(x1[i], wv, s1);
		s2 = fma(x2[i], wv, s2);
		s3 = fma(x3[i], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_f16(device const float   *X    [[buffer(0)]],
		       device const uchar   *W    [[buffer(1)]],
		       device const float   *bias [[buffer(2)]],
		       device float         *Y    [[buffer(3)]],
		       constant MatmulParams &p   [[buffer(4)]],
		       uint2 tgid                 [[threadgroup_position_in_grid]],
		       uint  sg                   [[simdgroup_index_in_threadgroup]],
		       uint  lane                 [[thread_index_in_simdgroup]],
		       uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_F16>(x0, wru, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const half  *wr = (device const half *)wru;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = float(wr[i]);
		s0 = fma(x0[i], wv, s0);
		s1 = fma(x1[i], wv, s1);
		s2 = fma(x2[i], wv, s2);
		s3 = fma(x3[i], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_bf16(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_BF16>(x0, wru, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float  *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float  *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float  *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	device const ushort *wr = (device const ushort *)wru;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint i = lane; i < p.K; i += 32u) {
		const float wv = as_type<float>(uint(wr[i]) << 16);
		s0 = fma(x0[i], wv, s0);
		s1 = fma(x1[i], wv, s1);
		s2 = fma(x2[i], wv, s2);
		s3 = fma(x3[i], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q4_0(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q4_0>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const float2 wlo = float2(d * float(int(q0 & 0x0Fu) - 8), d * float(int(q1 & 0x0Fu) - 8));
		const float2 whi = float2(d * float(int(q0 >> 4) - 8),    d * float(int(q1 >> 4) - 8));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			const float w0 = d * float(int(q & 0x0Fu) - 8);
			const float w1 = d * float(int(q >> 4) - 8);
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_iq4_nl(device const float   *X    [[buffer(0)]],
			  device const uchar   *W    [[buffer(1)]],
			  device const float   *bias [[buffer(2)]],
			  device float         *Y    [[buffer(3)]],
			  constant MatmulParams &p   [[buffer(4)]],
			  uint2 tgid                 [[threadgroup_position_in_grid]],
			  uint  sg                   [[simdgroup_index_in_threadgroup]],
			  uint  lane                 [[thread_index_in_simdgroup]],
			  uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_IQ4_NL>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 18ul;
		const float d = float(*(device const half *)blk);
		const ushort q16 = *(device const ushort *)(blk + 2u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const float2 wlo = float2(d * float(int(kvalues_iq4nl[q0 & 0x0Fu])),
					  d * float(int(kvalues_iq4nl[q1 & 0x0Fu])));
		const float2 whi = float2(d * float(int(kvalues_iq4nl[q0 >> 4])),
					  d * float(int(kvalues_iq4nl[q1 >> 4])));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 18ul;
			const float d = float(*(device const half *)blk);
			const uchar q = blk[2u + lane];
			const float w0 = d * float(int(kvalues_iq4nl[q & 0x0Fu]));
			const float w1 = d * float(int(kvalues_iq4nl[q >> 4]));
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q5_0(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q5_0>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 22ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qhp = (device const ushort *)(blk + 2u);
		const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
		const ushort q16 = *(device const ushort *)(blk + 6u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float2 wlo = float2(d * (float((q0 & 0x0Fu) | xh0_0) - 16.0f),
					  d * (float((q1 & 0x0Fu) | xh0_1) - 16.0f));
		const float2 whi = float2(d * (float((q0 >> 4) | xh1_0) - 16.0f),
					  d * (float((q1 >> 4) | xh1_1) - 16.0f));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 22ul;
			const float d = float(*(device const half *)blk);
			device const ushort *qhp = (device const ushort *)(blk + 2u);
			const uint qh = uint(qhp[0]) | (uint(qhp[1]) << 16);
			const uchar q = blk[6u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * (float((q & 0x0Fu) | xh0) - 16.0f);
			const float w1 = d * (float((q >> 4) | xh1) - 16.0f);
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q5_1(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q5_1>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint l2 = (lane & 7u) * 2u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 24ul;
		const half2 dm = *(device const half2 *)blk;
		const float d = float(dm.x);
		const float m = float(dm.y);
		const uint qh = *(device const uint *)(blk + 4u);
		const ushort q16 = *(device const ushort *)(blk + 8u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const uint xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float2 wlo = float2(d * float((q0 & 0x0Fu) | xh0_0) + m,
					  d * float((q1 & 0x0Fu) | xh0_1) + m);
		const float2 whi = float2(d * float((q0 >> 4) | xh1_0) + m,
					  d * float((q1 >> 4) | xh1_1) + m);
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 24ul;
			const half2 dm = *(device const half2 *)blk;
			const float d = float(dm.x);
			const float m = float(dm.y);
			const uint qh = *(device const uint *)(blk + 4u);
			const uchar q = blk[8u + lane];
			const uint xh0 = ((qh >> lane) & 1u) << 4;
			const uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * float((q & 0x0Fu) | xh0) + m;
			const float w1 = d * float((q >> 4) | xh1) + m;
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q8_0(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q8_0>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb     = p.K >> 5;
	const uint lane_b = lane >> 3;
	const uint off    = (lane & 7u) * 4u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	uint b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float d = float(*(device const half *)blk);
		device const ushort *qp = (device const ushort *)(blk + 2u + off);
		const float4 wv = d * float4(as_type<char4>(ushort2(qp[0], qp[1])));
		const ulong idx = ulong(b) * 32ul + off;
		s0 += dot(*(device const float4 *)(x0 + idx), wv);
		s1 += dot(*(device const float4 *)(x1 + idx), wv);
		s2 += dot(*(device const float4 *)(x2 + idx), wv);
		s3 += dot(*(device const float4 *)(x3 + idx), wv);
	}
	for (uint b = b0; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 34ul;
		const float wv = float(*(device const half *)blk) * float(int(as_type<char>(blk[2u + lane])));
		const uint idx = b * 32u + lane;
		s0 = fma(x0[idx], wv, s0);
		s1 = fma(x1[idx], wv, s1);
		s2 = fma(x2[idx], wv, s2);
		s3 = fma(x3[idx], wv, s3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q4_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q4_K>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb  = p.K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 144ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint q4 = *(device const uint *)(blk + 16u + j * 32u + off);
		const float4 w0 = fma(float4(float(q4 & 0x0Fu),
					     float((q4 >> 8) & 0x0Fu),
					     float((q4 >> 16) & 0x0Fu),
					     float((q4 >> 24) & 0x0Fu)), d1, -min1);
		const float4 w1 = fma(float4(float((q4 >> 4) & 0x0Fu),
					     float((q4 >> 12) & 0x0Fu),
					     float((q4 >> 20) & 0x0Fu),
					     float((q4 >> 28) & 0x0Fu)), d2, -min2);

		const ulong idx0 = ulong(b) * 256ul + j * 64u + off;
		const ulong idx1 = idx0 + 32ul;
		s0 += dot(*(device const float4 *)(x0 + idx0), w0) + dot(*(device const float4 *)(x0 + idx1), w1);
		s1 += dot(*(device const float4 *)(x1 + idx0), w0) + dot(*(device const float4 *)(x1 + idx1), w1);
		s2 += dot(*(device const float4 *)(x2 + idx0), w0) + dot(*(device const float4 *)(x2 + idx1), w1);
		s3 += dot(*(device const float4 *)(x3 + idx0), w0) + dot(*(device const float4 *)(x3 + idx1), w1);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q5_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q5_K>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb  = p.K >> 8;
	const uint j   = lane >> 3;
	const uint off = (lane & 7u) * 4u;
	const uint u1  = 1u << (2u * j);
	const uint u2  = 2u << (2u * j);

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 176ul;
		const half2 dm   = *(device const half2 *)blk;
		const float d    = float(dm.x);
		const float dmin = float(dm.y);
		uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * float(sc0);
		const float min1 = dmin * float(m0);
		const float d2   = d * float(sc1);
		const float min2 = dmin * float(m1);

		const uint qh4 = *(device const uint *)(blk + 16u + off);
		const uint q4  = *(device const uint *)(blk + 48u + j * 32u + off);
		const float4 w0 = fma(float4(
			float((q4 & 0x0Fu)         + ((qh4 & u1)         ? 16u : 0u)),
			float(((q4 >> 8) & 0x0Fu)  + (((qh4 >> 8) & u1)  ? 16u : 0u)),
			float(((q4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u1) ? 16u : 0u)),
			float(((q4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u1) ? 16u : 0u))), d1, -min1);
		const float4 w1 = fma(float4(
			float(((q4 >> 4) & 0x0Fu)  + ((qh4 & u2)         ? 16u : 0u)),
			float(((q4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u2)  ? 16u : 0u)),
			float(((q4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u2) ? 16u : 0u)),
			float(((q4 >> 28) & 0x0Fu) + (((qh4 >> 24) & u2) ? 16u : 0u))), d2, -min2);

		const ulong idx0 = ulong(b) * 256ul + j * 64u + off;
		const ulong idx1 = idx0 + 32ul;
		s0 += dot(*(device const float4 *)(x0 + idx0), w0) + dot(*(device const float4 *)(x0 + idx1), w1);
		s1 += dot(*(device const float4 *)(x1 + idx0), w0) + dot(*(device const float4 *)(x1 + idx1), w1);
		s2 += dot(*(device const float4 *)(x2 + idx0), w0) + dot(*(device const float4 *)(x2 + idx1), w1);
		s3 += dot(*(device const float4 *)(x3 + idx0), w0) + dot(*(device const float4 *)(x3 + idx1), w1);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_q6_k(device const float   *X    [[buffer(0)]],
			device const uchar   *W    [[buffer(1)]],
			device const float   *bias [[buffer(2)]],
			device float         *Y    [[buffer(3)]],
			constant MatmulParams &p   [[buffer(4)]],
			uint2 tgid                 [[threadgroup_position_in_grid]],
			uint  sg                   [[simdgroup_index_in_threadgroup]],
			uint  lane                 [[thread_index_in_simdgroup]],
			uint  n_sg                 [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_simd<GGML_Q6_K>(x0, wr, p.K, lane);
		if (lane == 0u) {
			if (p.has_bias != 0u)
				total += bias[r];
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
		}
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb  = p.K >> 8;
	const uint n   = lane >> 4;
	const uint off = (lane & 15u) * 2u;
	const uint is  = (lane & 15u) >> 3;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * 210ul;
		device const uchar *qlp = blk + n * 64u;
		device const uchar *qhp = blk + 128u + n * 32u;
		device const char  *scp = (device const char *)(blk + 192u + n * 8u);
		const float d = float(*(device const half *)(blk + 208u));

		const ushort ql0_2 = *(device const ushort *)(qlp + off);
		const ushort ql1_2 = *(device const ushort *)(qlp + 32u + off);
		const ushort qh_2  = *(device const ushort *)(qhp + off);

		const uchar ql0a = uchar(ql0_2 & 0xFFu), ql0b = uchar(ql0_2 >> 8);
		const uchar ql1a = uchar(ql1_2 & 0xFFu), ql1b = uchar(ql1_2 >> 8);
		const uchar qha  = uchar(qh_2  & 0xFFu), qhb  = uchar(qh_2  >> 8);

		const float2 w0 = (d * float(scp[is + 0u])) * float2(
			float(int((ql0a & 0x0Fu) | (((qha >> 0) & 3u) << 4)) - 32),
			float(int((ql0b & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32));
		const float2 w1 = (d * float(scp[is + 2u])) * float2(
			float(int((ql1a & 0x0Fu) | (((qha >> 2) & 3u) << 4)) - 32),
			float(int((ql1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32));
		const float2 w2 = (d * float(scp[is + 4u])) * float2(
			float(int((ql0a >> 4)    | (((qha >> 4) & 3u) << 4)) - 32),
			float(int((ql0b >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32));
		const float2 w3 = (d * float(scp[is + 6u])) * float2(
			float(int((ql1a >> 4)    | (((qha >> 6) & 3u) << 4)) - 32),
			float(int((ql1b >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32));

		const ulong base = ulong(b) * 256ul + n * 128ul + off;
		s0 += dot(*(device const float2 *)(x0 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x0 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x0 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x0 + base + 96ul), w3);
		s1 += dot(*(device const float2 *)(x1 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x1 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x1 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x1 + base + 96ul), w3);
		s2 += dot(*(device const float2 *)(x2 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x2 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x2 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x2 + base + 96ul), w3);
		s3 += dot(*(device const float2 *)(x3 + base +  0ul), w0) +
		      dot(*(device const float2 *)(x3 + base + 32ul), w1) +
		      dot(*(device const float2 *)(x3 + base + 64ul), w2) +
		      dot(*(device const float2 *)(x3 + base + 96ul), w3);
	}
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

template <uint QTYPE, uint G, bool IS_Q8>
inline void matmul_mlx_impl(device const float   *X,
			    device const uchar   *W,
			    device const float   *bias,
			    device float         *Y,
			    constant MatmulParams &p,
			    uint2 tgid,
			    uint  sg,
			    uint  lane,
			    uint  n_sg)
{
	const uint r = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;

	if (nt == 1u) {
		device const float *xt = X + ulong(t0) * ulong(p.K);
		const float s = dot_quant_row_simd<QTYPE>(xt, wr, p.K, lane);
		if (lane == 0u)
			Y[ulong(t0) * ulong(p.R) + ulong(r)] = s + bv;
		return;
	}

	const ulong K64 = ulong(p.K);
	device const float *x0 = X + ulong(t0 + 0u) * K64;
	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K64;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K64;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K64;

	const uint nb = p.K / G;
	const ulong blk_bytes = IS_Q8 ? (8ul + ulong(G)) : (8ul + ulong(G >> 1));
	const uint elems_per_lane = G >> 5;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		device const uchar *blk = wr + ulong(b) * blk_bytes;
		const float sc = *(device const float *)blk;
		const float bi = *(device const float *)(blk + 4u);
		const ulong b_off = ulong(b) * ulong(G);

		if (IS_Q8) {
			device const uchar *qb = blk + 8u;
			for (uint e = 0u; e < elems_per_lane; e++) {
				const uint i = e * 32u + lane;
				const float wf = fma(sc, float(qb[i]), bi);
				const ulong idx = b_off + ulong(i);
				s0 = fma(x0[idx], wf, s0);
				s1 = fma(x1[idx], wf, s1);
				s2 = fma(x2[idx], wf, s2);
				s3 = fma(x3[idx], wf, s3);
			}
		} else {
			device const uint *qs = (device const uint *)(blk + 8u);
			for (uint e = 0u; e < elems_per_lane; e++) {
				const uint i = e * 32u + lane;
				const uint w = qs[i >> 3];
				const uint q = (w >> ((i & 7u) * 4u)) & 0xFu;
				const float wf = fma(sc, float(q), bi);
				const ulong idx = b_off + ulong(i);
				s0 = fma(x0[idx], wf, s0);
				s1 = fma(x1[idx], wf, s1);
				s2 = fma(x2[idx], wf, s2);
				s3 = fma(x3[idx], wf, s3);
			}
		}
	}

	s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

#define DEFINE_MATMUL_MLX_KERNEL(NAME, QTYPE, G, IS_Q8)                            \
kernel void NAME(device const float   *X    [[buffer(0)]],                         \
		 device const uchar   *W    [[buffer(1)]],                         \
		 device const float   *bias [[buffer(2)]],                         \
		 device float         *Y    [[buffer(3)]],                         \
		 constant MatmulParams &p   [[buffer(4)]],                         \
		 uint2 tgid                 [[threadgroup_position_in_grid]],      \
		 uint  sg                   [[simdgroup_index_in_threadgroup]],    \
		 uint  lane                 [[thread_index_in_simdgroup]],         \
		 uint  n_sg                 [[simdgroups_per_threadgroup]])        \
{                                                                                  \
	matmul_mlx_impl<QTYPE, G, IS_Q8>(X, W, bias, Y, p, tgid, sg, lane, n_sg);  \
}

DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q4_g32,  GGML_MLX_Q4_G32,  32u,  false)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q4_g64,  GGML_MLX_Q4_G64,  64u,  false)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q4_g128, GGML_MLX_Q4_G128, 128u, false)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q8_g32,  GGML_MLX_Q8_G32,  32u,  true)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q8_g64,  GGML_MLX_Q8_G64,  64u,  true)
DEFINE_MATMUL_MLX_KERNEL(matmul_mlx_q8_g128, GGML_MLX_Q8_G128, 128u, true)

/* -------------------------------------------------------------------------- */
/* 4. Full-attention prep: split_q_gate, rope_apply, kv_cache_write           */
/* -------------------------------------------------------------------------- */

kernel void split_q_gate(device const float       *q_raw    [[buffer(0)]],
			 device float             *q_out    [[buffer(1)]],
			 device float             *gate_out [[buffer(2)]],
			 constant SplitQGateParams &p       [[buffer(3)]],
			 uint gid                           [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.n_heads * p.head_dim;
	if (gid >= total)
		return;

	const uint hd = p.head_dim;
	const uint head_idx = gid / hd;
	const uint d = gid % hd;
	const ulong src_base = ulong(head_idx) * ulong(2u * hd);
	q_out[gid]    = q_raw[src_base + d];
	gate_out[gid] = q_raw[src_base + hd + d];
}

inline void rope_apply_pair(device float       *vec,
			    uint                t,
			    uint                h,
			    uint                i,
			    uint                pos_t,
			    constant RopeParams &p)
{
	const uint half_r = p.rotary_dim >> 1;
	const float freq = 1.0f / pow(p.rope_theta, 2.0f * float(i) / float(p.rotary_dim));
	const float ang  = float(pos_t) * freq;
	const float c    = cos(ang);
	const float s    = sin(ang);

	const ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
	const uint idx0  = (p.rope_neox != 0u) ? i : (2u * i);
	const uint idx1  = (p.rope_neox != 0u) ? (i + half_r) : (2u * i + 1u);

	const float x0 = vec[base + idx0];
	const float x1 = vec[base + idx1];
	vec[base + idx0] = x0 * c - x1 * s;
	vec[base + idx1] = x0 * s + x1 * c;
}

kernel void rope_apply(device float       *vec [[buffer(0)]],
		       constant RopeParams &p  [[buffer(1)]],
		       uint gid                [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;
	rope_apply_pair(vec, t, h, i, p.pos + t, p);
}

kernel void rope_apply_batched(device float        *vec       [[buffer(0)]],
			       constant uint       *positions [[buffer(1)]],
			       constant RopeParams &p         [[buffer(2)]],
			       uint gid                       [[thread_position_in_grid]])
{
	const uint half_r = p.rotary_dim >> 1;
	const uint total = p.n_tokens * p.n_heads * half_r;
	if (gid >= total)
		return;

	const uint i  = gid % half_r;
	const uint th = gid / half_r;
	const uint t  = th / p.n_heads;
	const uint h  = th % p.n_heads;
	rope_apply_pair(vec, t, h, i, positions[t], p);
}

kernel void kv_cache_write(device const float    *k_in    [[buffer(0)]],
			   device const float    *v_in    [[buffer(1)]],
			   device half           *k_cache [[buffer(2)]],
			   device half           *v_cache [[buffer(3)]],
			   constant KvWriteParams &p      [[buffer(4)]],
			   uint gid                       [[thread_position_in_grid]])
{
	const uint stride = p.n_kv_heads * p.head_dim;
	const uint total  = p.n_tokens * stride;
	if (gid >= total)
		return;

	const uint t   = gid / stride;
	const uint rem = gid % stride;
	const ulong dst = ulong(p.pos + t) * ulong(stride) + ulong(rem);
	k_cache[dst] = half(k_in[gid]);
	v_cache[dst] = half(v_in[gid]);
}

kernel void kv_cache_write_batched(device const float           *k_in      [[buffer(0)]],
				   device const float           *v_in      [[buffer(1)]],
				   device half                  *k_cache   [[buffer(2)]],
				   device half                  *v_cache   [[buffer(3)]],
				   constant uint                *slot_ids  [[buffer(4)]],
				   constant uint                *positions [[buffer(5)]],
				   constant KvWriteBatchedParams &p        [[buffer(6)]],
				   uint gid                                [[thread_position_in_grid]])
{
	const uint stride = p.n_kv_heads * p.head_dim;
	const uint total  = p.n_items * stride;
	if (gid >= total)
		return;

	const uint t   = gid / stride;
	const uint rem = gid % stride;
	const ulong dst = ulong(slot_ids[t]) * p.kv_slot_elems +
			  ulong(positions[t]) * ulong(stride) + ulong(rem);
	k_cache[dst] = half(k_in[gid]);
	v_cache[dst] = half(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 4b. Stage 2b.4 Paged KV (F16 / Q8_0 / Q4_0) & Adaptive Split-K Helpers     */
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
		const float id = (d > 0.0f) ? precise::divide(1.0f, d) : 0.0f;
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
	const float id = (d != 0.0f) ? precise::divide(1.0f, d) : 0.0f;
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

kernel void kv_cache_write_paged(device const float          *k_in         [[buffer(0)]],
				 device const float          *v_in         [[buffer(1)]],
				 device uchar                *k_pool       [[buffer(2)]],
				 device uchar                *v_pool       [[buffer(3)]],
				 device const uint           *block_tables [[buffer(4)]],
				 constant uint               *slot_ids     [[buffer(5)]],
				 constant uint               *positions    [[buffer(6)]],
				 constant KvWritePagedParams &p            [[buffer(7)]],
				 uint gid                                  [[thread_position_in_grid]])
{
	if (p.use_group32 != 0u) {
		const uint n_groups = p.head_dim >> 5;
		const uint stride_g = p.n_kv_heads * n_groups;
		const uint total    = p.n_tokens * stride_g;
		if (gid >= total)
			return;

		const uint tok = gid / stride_g;
		const uint rem = gid % stride_g;
		const uint kvh = rem / n_groups;
		const uint grp = rem % n_groups;
		const uint sid = (p.is_batched != 0u) ? slot_ids[tok] : p.slot_id;
		const uint pos = (p.is_batched != 0u) ? positions[tok] : (p.pos_base + tok);
		const uint phys = block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(pos >> 4)];
		const uint off_in_blk = pos & 15u;

		const ulong src_off = (ulong(tok) * ulong(p.n_kv_heads) + ulong(kvh)) * ulong(p.head_dim) +
				      ulong(grp) * 32ul;
		const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
		const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
		const ulong k_gstride = (p.kv_type_k == KV_TYPE_F16) ? 64ul
					: ((p.kv_type_k == KV_TYPE_Q8_0) ? 34ul : 18ul);
		const ulong v_gstride = (p.kv_type_v == KV_TYPE_F16) ? 64ul
					: ((p.kv_type_v == KV_TYPE_Q8_0) ? 34ul : 18ul);

		kv_pack_group32(p.kv_type_k, k_in + src_off, k_pool + k_row_off + ulong(grp) * k_gstride);
		kv_pack_group32(p.kv_type_v, v_in + src_off, v_pool + v_row_off + ulong(grp) * v_gstride);
		return;
	}

	/* F16-only element-per-thread fallback for head_dim % 32 != 0 */
	const uint stride_e = p.n_kv_heads * p.head_dim;
	const uint total    = p.n_tokens * stride_e;
	if (gid >= total)
		return;

	const uint tok = gid / stride_e;
	const uint rem = gid % stride_e;
	const uint kvh = rem / p.head_dim;
	const uint d   = rem % p.head_dim;
	const uint sid = (p.is_batched != 0u) ? slot_ids[tok] : p.slot_id;
	const uint pos = (p.is_batched != 0u) ? positions[tok] : (p.pos_base + tok);
	const uint phys = block_tables[ulong(sid) * ulong(p.max_blocks_per_slot) + ulong(pos >> 4)];
	const uint off_in_blk = pos & 15u;

	const ulong k_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
	const ulong v_row_off = kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);
	((device half *)(k_pool + k_row_off))[d] = half(k_in[gid]);
	((device half *)(v_pool + v_row_off))[d] = half(v_in[gid]);
}

/* -------------------------------------------------------------------------- */
/* 5. gqa_attention: causal GQA over FP16 KV cache + optional sigmoid(gate)   */
/*    Grid: (n_heads, n_tokens, 1) threadgroups, 128 threads (4 simdgroups)   */
/*    Dynamic threadgroup(0): 4 * head_dim * sizeof(float)                    */
/* -------------------------------------------------------------------------- */

inline void gqa_attention_core(device const float *q,
			       device const half  *k_slot,
			       device const half  *v_slot,
			       device const float *gate,
			       device float       *out,
			       threadgroup float  *tg_o,
			       threadgroup float  *tg_m,
			       threadgroup float  *tg_l,
			       uint h,
			       uint t,
			       uint seq_len,
			       uint n_heads,
			       uint n_kv_heads,
			       uint hd,
			       uint has_output_gate,
			       float scale,
			       uint tid,
			       uint tg_size,
			       uint sg,
			       uint lane,
			       uint n_sg)
{
	const uint gqa_ratio = (n_kv_heads > 0u) ? (n_heads / n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base    = (ulong(t) * ulong(n_heads) + ulong(h)) * ulong(hd);
	const ulong kv_stride = ulong(n_kv_heads) * ulong(hd);
	const ulong kvh_off   = ulong(kvh) * ulong(hd);
	device const float *qh = q + q_base;

	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint s = sg; s < seq_len; s += n_sg) {
		device const half *ks = k_slot + ulong(s) * kv_stride + kvh_off;
		device const half *vs = v_slot + ulong(s) * kv_stride + kvh_off;

		float d_acc = 0.0f;
		for (uint i = lane; i < hd; i += 32u)
			d_acc = fma(qh[i], float(ks[i]), d_acc);
		const float sc = simd_sum(d_acc) * scale;

		const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
		const float w     = exp(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = fma(w, float(vs[i]), my_o[i] * alpha);
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

kernel void gqa_attention(device const float *q       [[buffer(0)]],
			  device const half  *k_cache [[buffer(1)]],
			  device const half  *v_cache [[buffer(2)]],
			  device const float *gate    [[buffer(3)]],
			  device float       *out     [[buffer(4)]],
			  constant AttnParams &p      [[buffer(5)]],
			  threadgroup float  *tg_o    [[threadgroup(0)]],
			  uint2 tgid                  [[threadgroup_position_in_grid]],
			  uint  tid                   [[thread_index_in_threadgroup]],
			  uint2 tg_size2              [[threads_per_threadgroup]],
			  uint  sg                    [[simdgroup_index_in_threadgroup]],
			  uint  lane                  [[thread_index_in_simdgroup]],
			  uint  n_sg                  [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_attention_core(q, k_cache, v_cache, gate, out, tg_o, tg_m, tg_l,
			   h, t, p.pos + t + 1u, p.n_heads, p.n_kv_heads, p.head_dim,
			   p.has_output_gate, p.scale, tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

kernel void gqa_attention_batched(device const float        *q         [[buffer(0)]],
				  device const half         *k_cache   [[buffer(1)]],
				  device const half         *v_cache   [[buffer(2)]],
				  device const float        *gate      [[buffer(3)]],
				  device float              *out       [[buffer(4)]],
				  constant AttnBatchedParams &p        [[buffer(5)]],
				  constant uint             *slot_ids  [[buffer(6)]],
				  constant uint             *positions [[buffer(7)]],
				  threadgroup float         *tg_o      [[threadgroup(0)]],
				  uint2 tgid                           [[threadgroup_position_in_grid]],
				  uint  tid                            [[thread_index_in_threadgroup]],
				  uint2 tg_size2                       [[threads_per_threadgroup]],
				  uint  sg                             [[simdgroup_index_in_threadgroup]],
				  uint  lane                           [[thread_index_in_simdgroup]],
				  uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items)
		return;

	const ulong slot_base = ulong(slot_ids[t]) * p.kv_slot_elems;
	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_attention_core(q, k_cache + slot_base, v_cache + slot_base, gate, out, tg_o, tg_m, tg_l,
			   h, t, positions[t] + 1u, p.n_heads, p.n_kv_heads, p.head_dim,
			   p.has_output_gate, p.scale, tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

/* -------------------------------------------------------------------------- */
/* 5b. Stage 2b.4 Paged GQA Attention & 2-Pass Split-K FlashDecoding          */
/* -------------------------------------------------------------------------- */

inline void gqa_paged_block_range_accum(device const float   *qh,
					device const uchar   *k_pool,
					device const uchar   *v_pool,
					device const uint    *bt,
					threadgroup float    *tg_o,
					threadgroup float    *tg_m,
					threadgroup float    *tg_l,
					uint                  kvh,
					uint                  seq_len,
					uint                  b0,
					uint                  b1,
					uint                  n_kv_heads,
					uint                  hd,
					uint                  kv_type_k,
					uint                  kv_type_v,
					uint                  k_row_bytes,
					uint                  v_row_bytes,
					float                 scale,
					uint                  sg,
					uint                  lane,
					uint                  n_sg)
{
	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	const ulong k_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(k_row_bytes);
	const ulong v_blk_stride = ulong(KV_BLOCK_SIZE) * ulong(v_row_bytes);

	for (uint b = b0; b < b1; b++) {
		const uint phys = bt[b];
		const uint blk_start = b << 4;
		const uint blk_len = min(KV_BLOCK_SIZE, seq_len - blk_start);
		const ulong head_blk_idx = ulong(phys) * ulong(n_kv_heads) + ulong(kvh);
		device const uchar *k_blk = k_pool + head_blk_idx * k_blk_stride;
		device const uchar *v_blk = v_pool + head_blk_idx * v_blk_stride;

		for (uint off = sg; off < blk_len; off += n_sg) {
			device const uchar *ks = k_blk + ulong(off) * ulong(k_row_bytes);
			device const uchar *vs = v_blk + ulong(off) * ulong(v_row_bytes);

			float d_acc = 0.0f;
			for (uint i = lane; i < hd; i += 32u)
				d_acc = fma(qh[i], kv_load_elem(kv_type_k, ks, i), d_acc);
			const float sc = simd_sum(d_acc) * scale;

			const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
			const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
			const float w     = exp(sc - m_new);

			l_sg = l_sg * alpha + w;
			m_sg = m_new;

			for (uint i = lane; i < hd; i += 32u)
				my_o[i] = fma(w, kv_load_elem(kv_type_v, vs, i), my_o[i] * alpha);
		}
	}

	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gqa_attention_paged(device const float      *q            [[buffer(0)]],
				device const uchar      *k_pool       [[buffer(1)]],
				device const uchar      *v_pool       [[buffer(2)]],
				device const float      *gate         [[buffer(3)]],
				device float            *out          [[buffer(4)]],
				device const uint       *block_tables [[buffer(5)]],
				constant uint           *slot_ids     [[buffer(6)]],
				constant uint           *positions    [[buffer(7)]],
				constant AttnPagedParams &p           [[buffer(8)]],
				threadgroup float       *tg_o         [[threadgroup(0)]],
				uint2 tgid                            [[threadgroup_position_in_grid]],
				uint  tid                             [[thread_index_in_threadgroup]],
				uint2 tg_size2                        [[threads_per_threadgroup]],
				uint  sg                              [[simdgroup_index_in_threadgroup]],
				uint  lane                            [[thread_index_in_simdgroup]],
				uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint hd        = p.head_dim;
	const uint sid       = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len   = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint total_blks = (seq_len + 15u) >> 4;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_paged_block_range_accum(qh, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
				    kvh, seq_len, 0u, total_blks,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale,
				    sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			const float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (p.has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + ulong(i)]);
		out[q_base + ulong(i)] = val;
	}
}

kernel void gqa_attention_paged_splitk(device const float      *q            [[buffer(0)]],
				       device const uchar      *k_pool       [[buffer(1)]],
				       device const uchar      *v_pool       [[buffer(2)]],
				       device const uint       *block_tables [[buffer(3)]],
				       constant uint           *slot_ids     [[buffer(4)]],
				       constant uint           *positions    [[buffer(5)]],
				       device float            *o_out        [[buffer(6)]],
				       device float2           *ml_out       [[buffer(7)]],
				       constant AttnPagedParams &p           [[buffer(8)]],
				       threadgroup float       *tg_o         [[threadgroup(0)]],
				       uint3 tgid                            [[threadgroup_position_in_grid]],
				       uint  tid                             [[thread_index_in_threadgroup]],
				       uint3 tg_size3                        [[threads_per_threadgroup]],
				       uint  sg                              [[simdgroup_index_in_threadgroup]],
				       uint  lane                            [[thread_index_in_simdgroup]],
				       uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint h     = tgid.x;
	const uint t     = tgid.y;
	const uint split = tgid.z;
	if (h >= p.n_heads || t >= p.n_items || split >= p.n_splits)
		return;

	const uint sid     = (p.is_batched != 0u) ? slot_ids[t] : p.slot_id;
	const uint seq_len = (p.is_batched != 0u) ? (positions[t] + 1u) : (p.pos_base + t + 1u);
	const uint total_blks     = (seq_len + 15u) >> 4;
	const uint blks_per_split = (total_blks + p.n_splits - 1u) / p.n_splits;
	const uint b0             = split * blks_per_split;
	const ulong split_idx     = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.n_splits) + ulong(split);

	if (b0 >= total_blks) {
		if (tid == 0u)
			ml_out[split_idx] = float2(-INFINITY, 0.0f);
		return;
	}

	const uint b1        = min(total_blks, b0 + blks_per_split);
	const uint tg_size   = tg_size3.x * tg_size3.y * tg_size3.z;
	const uint hd        = p.head_dim;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(sid) * ulong(p.max_blocks_per_slot);

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	gqa_paged_block_range_accum(qh, k_pool, v_pool, bt, tg_o, tg_m, tg_l,
				    kvh, seq_len, b0, b1,
				    p.n_kv_heads, hd, p.kv_type_k, p.kv_type_v,
				    p.k_row_bytes, p.v_row_bytes, p.scale,
				    sg, lane, n_sg);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			const float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}

	if (tid == 0u)
		ml_out[split_idx] = float2(have_m ? m_global : -INFINITY, l_global);

	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
	device float *o_dst = o_out + split_idx * ulong(hd);
	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		o_dst[i] = acc * inv_l;
	}
}

kernel void gqa_splitk_reduce(device const float             *o_in  [[buffer(0)]],
			      device const float2            *ml_in [[buffer(1)]],
			      device const float             *gate  [[buffer(2)]],
			      device float                   *out   [[buffer(3)]],
			      constant AttnSplitKReduceParams &p    [[buffer(4)]],
			      uint2 tgid                            [[threadgroup_position_in_grid]],
			      uint  tid                             [[thread_index_in_threadgroup]],
			      uint2 tg_size2                        [[threads_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_items)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint n_splits  = p.n_splits;
	const uint hd        = p.head_dim;
	const ulong head_idx = ulong(t) * ulong(p.n_heads) + ulong(h);
	const ulong ml_base  = head_idx * ulong(n_splits);

	threadgroup float2 sh_ml[32];
	if (tid < n_splits)
		sh_ml[tid] = ml_in[ml_base + ulong(tid)];
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = -INFINITY;
	for (uint s = 0u; s < n_splits; s++) {
		if (sh_ml[s].y > 0.0f) {
			m_global = have_m ? max(m_global, sh_ml[s].x) : sh_ml[s].x;
			have_m = true;
		}
	}

	float w_s[32];
	float l_sum = 0.0f;
	for (uint s = 0u; s < n_splits; s++) {
		if (sh_ml[s].y > 0.0f) {
			const float w = sh_ml[s].y * exp(sh_ml[s].x - m_global);
			w_s[s] = w;
			l_sum += w;
		} else {
			w_s[s] = 0.0f;
		}
	}
	const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
	const ulong q_base = head_idx * ulong(hd);

	for (uint d = tid; d < hd; d += tg_size) {
		float acc = 0.0f;
		for (uint s = 0u; s < n_splits; s++) {
			if (w_s[s] > 0.0f) {
				const ulong o_off = (ml_base + ulong(s)) * ulong(hd) + ulong(d);
				acc = fma(o_in[o_off], w_s[s], acc);
			}
		}
		float val = acc * inv_l;
		if (p.has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + ulong(d)]);
		out[q_base + ulong(d)] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 6 & 7. swiglu_mul, add_residual, zero_f32, concat_2d                       */
/* -------------------------------------------------------------------------- */

kernel void swiglu_mul(device const float *gate [[buffer(0)]],
		       device const float *up   [[buffer(1)]],
		       device float       *out  [[buffer(2)]],
		       constant ElemParams &p   [[buffer(3)]],
		       uint gid                 [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	out[gid] = silu_f32(gate[gid]) * up[gid];
}

kernel void add_residual(device float       *h [[buffer(0)]],
			 device const float *x [[buffer(1)]],
			 constant ElemParams &p [[buffer(2)]],
			 uint gid               [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	h[gid] += x[gid];
}

kernel void zero_f32(device float       *dst [[buffer(0)]],
		     constant ElemParams &p  [[buffer(1)]],
		     uint gid                [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = 0.0f;
}

kernel void concat_2d(device const float      *a   [[buffer(0)]],
		      device const float      *b   [[buffer(1)]],
		      device float            *out [[buffer(2)]],
		      constant Concat2dParams &p   [[buffer(3)]],
		      uint gid                     [[thread_position_in_grid]])
{
	const uint row_w = p.dim_a + p.dim_b;
	const uint total = p.n_tokens * row_w;
	if (gid >= total)
		return;
	const uint t = gid / row_w;
	const uint c = gid % row_w;
	if (c < p.dim_a)
		out[gid] = a[ulong(t) * ulong(p.dim_a) + ulong(c)];
	else
		out[gid] = b[ulong(t) * ulong(p.dim_b) + ulong(c - p.dim_a)];
}

/* -------------------------------------------------------------------------- */
/* 8. Gated DeltaNet: Conv1d + Recurrence + History                           */
/* -------------------------------------------------------------------------- */

inline float deltanet_conv1d_step_general(device float       *cs,
					  device const float *wc,
					  float               x_cur,
					  uint                conv_hist)
{
	if (conv_hist == 0u)
		return silu_f32(x_cur * wc[0]);
	float acc = 0.0f;
	for (uint m = 0u; m < conv_hist; m++)
		acc = fma(cs[m], wc[m], acc);
	acc = fma(x_cur, wc[conv_hist], acc);
	for (uint m = 0u; m + 1u < conv_hist; m++)
		cs[m] = cs[m + 1u];
	cs[conv_hist - 1u] = x_cur;
	return silu_f32(acc);
}

kernel void deltanet_conv1d_silu(device const float  *qkv_in     [[buffer(0)]],
				 device const float  *conv_w     [[buffer(1)]],
				 device float        *conv_state [[buffer(2)]],
				 device float        *qkv_out    [[buffer(3)]],
				 constant Conv1dParams &p        [[buffer(4)]],
				 device float        *hist_conv  [[buffer(5)]],
				 uint c                          [[thread_position_in_grid]])
{
	if (c >= p.qkv_dim)
		return;

	const uint conv_k    = p.conv_k;
	const uint conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.qkv_dim) * ulong(conv_hist);
	device const float *wc = conv_w + ulong(c) * ulong(conv_k);

	if (conv_k == 4u) {
		device float *cs = conv_state + ulong(c) * 3ul;
		float s0 = cs[0];
		float s1 = cs[1];
		float s2 = cs[2];
		const float w0 = wc[0];
		const float w1 = wc[1];
		const float w2 = wc[2];
		const float w3 = wc[3];

		for (uint t = 0u; t < p.n_tokens; t++) {
			const ulong idx = ulong(t) * ulong(p.qkv_dim) + ulong(c);
			const float x_cur = qkv_in[idx];
			const float acc = fma(x_cur, w3, fma(s2, w2, fma(s1, w1, s0 * w0)));
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * 3ul;
				hs[0] = s0;
				hs[1] = s1;
				hs[2] = s2;
			}
		}
		cs[0] = s0;
		cs[1] = s1;
		cs[2] = s2;
		return;
	}

	device float *cs = conv_state + ulong(c) * ulong(conv_hist);
	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx = ulong(t) * ulong(p.qkv_dim) + ulong(c);
		qkv_out[idx] = deltanet_conv1d_step_general(cs, wc, qkv_in[idx], conv_hist);
		if (conv_hist > 0u) {
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * ulong(conv_hist);
				for (uint m = 0u; m < conv_hist; m++)
					hs[m] = cs[m];
			}
		}
	}
}

kernel void deltanet_conv1d_silu_batched(device const float    *qkv_in     [[buffer(0)]],
					 device const float    *conv_w     [[buffer(1)]],
					 device float          *conv_state [[buffer(2)]],
					 device float          *qkv_out    [[buffer(3)]],
					 constant Conv1dParams &p          [[buffer(4)]],
					 constant uint         *slot_ids   [[buffer(5)]],
					 uint2 gid                         [[thread_position_in_grid]])
{
	const uint c = gid.x;
	const uint t = gid.y;
	if (c >= p.qkv_dim || t >= p.n_tokens)
		return;

	const uint conv_k      = p.conv_k;
	const uint conv_hist   = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.qkv_dim) * ulong(conv_hist);
	const ulong slot_base  = ulong(slot_ids[t]) * slot_stride;
	device const float *wc = conv_w + ulong(c) * ulong(conv_k);
	const ulong idx        = ulong(t) * ulong(p.qkv_dim) + ulong(c);
	const float x_cur      = qkv_in[idx];

	if (conv_k == 4u) {
		device float *cs = conv_state + slot_base + ulong(c) * 3ul;
		const float s0 = cs[0];
		const float s1 = cs[1];
		const float s2 = cs[2];
		const float acc = fma(x_cur, wc[3], fma(s2, wc[2], fma(s1, wc[1], s0 * wc[0])));
		cs[0] = s1;
		cs[1] = s2;
		cs[2] = x_cur;
		qkv_out[idx] = silu_f32(acc);
		return;
	}

	device float *cs = conv_state + slot_base + ulong(c) * ulong(conv_hist);
	qkv_out[idx] = deltanet_conv1d_step_general(cs, wc, x_cur, conv_hist);
}

template <bool RECORD_HISTORY>
inline void deltanet_recurrence_step(device const float      *qkv_conv,
				     device const float      *z_all,
				     device const float      *a_all,
				     device const float      *b_all,
				     device const float      *ssm_dt_bias,
				     device const float      *ssm_a,
				     device const float      *ssm_norm_w,
				     device float            *delta_s_head,
				     device float            *y_out,
				     device float            *hist_s_head,
				     constant DeltaNetParams &p,
				     threadgroup float       *tg_mem,
				     threadgroup float       *tg_red0,
				     threadgroup float       *tg_red1,
				     uint vh,
				     uint t,
				     bool rec,
				     uint tid,
				     uint tg_size,
				     uint sg,
				     uint lane,
				     uint n_sg)
{
	threadgroup float *q_sh = tg_mem;
	threadgroup float *k_sh = tg_mem + p.k_dim;
	threadgroup float *y_sh = tg_mem + 2u * p.k_dim;

	const uint qk_total = p.k_heads * p.k_dim;
	const uint kh       = (p.k_heads > 0u) ? (vh % p.k_heads) : 0u;
	const float q_scale = rsqrt(float(p.k_dim));
	const uint k_dim4   = p.k_dim & ~3u;

	device const float *qkv_t = qkv_conv + ulong(t) * ulong(p.qkv_dim);
	device const float *qh_in = qkv_t + ulong(kh) * ulong(p.k_dim);
	device const float *kh_in = qkv_t + ulong(qk_total) + ulong(kh) * ulong(p.k_dim);
	device const float *vh_in = qkv_t + ulong(2u * qk_total) + ulong(vh) * ulong(p.v_dim);

	/* 1. Cooperatively load and L2-normalize Q[kh] and K[kh] */
	float q_ss = 0.0f;
	float k_ss = 0.0f;
	for (uint i = tid; i < p.k_dim; i += tg_size) {
		const float qv = qh_in[i];
		const float kv = kh_in[i];
		q_sh[i] = qv;
		k_sh[i] = kv;
		q_ss = fma(qv, qv, q_ss);
		k_ss = fma(kv, kv, k_ss);
	}
	q_ss = simd_sum(q_ss);
	k_ss = simd_sum(k_ss);
	if (lane == 0u) {
		tg_red0[sg] = q_ss;
		tg_red1[sg] = k_ss;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vq = (lane < n_sg) ? tg_red0[lane] : 0.0f;
		float vk = (lane < n_sg) ? tg_red1[lane] : 0.0f;
		vq = simd_sum(vq);
		vk = simd_sum(vk);
		if (lane == 0u) {
			tg_red0[0] = q_scale * rsqrt(vq + 1e-6f);
			tg_red1[0] = rsqrt(vk + 1e-6f);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float q_inv = tg_red0[0];
	const float k_inv = tg_red1[0];
	for (uint i = tid; i < p.k_dim; i += tg_size) {
		q_sh[i] *= q_inv;
		k_sh[i] *= k_inv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 2. Per-head decay and beta scalars */
	const float a_in  = a_all[ulong(t) * ulong(p.v_heads) + ulong(vh)] + ssm_dt_bias[vh];
	const float sp    = softplus_f32(a_in);
	const float decay = exp(ssm_a[vh] * sp);
	const float beta  = sigmoid_f32(b_all[ulong(t) * ulong(p.v_heads) + ulong(vh)]);

	/* 3. State decay, prediction, rank-1 delta update, Q readout, optional history ring */
	float y_ss = 0.0f;
	const ulong vd = ulong(p.v_dim);
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		device float *scol = delta_s_head + ulong(j);
		float pred_raw = 0.0f;
		uint i = 0u;
		for (; i < k_dim4; i += 4u) {
			pred_raw = fma(scol[ulong(i + 0u) * vd], k_sh[i + 0u], pred_raw);
			pred_raw = fma(scol[ulong(i + 1u) * vd], k_sh[i + 1u], pred_raw);
			pred_raw = fma(scol[ulong(i + 2u) * vd], k_sh[i + 2u], pred_raw);
			pred_raw = fma(scol[ulong(i + 3u) * vd], k_sh[i + 3u], pred_raw);
		}
		for (; i < p.k_dim; i++)
			pred_raw = fma(scol[ulong(i) * vd], k_sh[i], pred_raw);

		const float pred  = pred_raw * decay;
		const float delta = beta * (vh_in[j] - pred);
		float y_val = 0.0f;
		device float *hcol = (RECORD_HISTORY && rec) ? (hist_s_head + ulong(j)) : scol;

		i = 0u;
		for (; i < k_dim4; i += 4u) {
			const ulong o0 = ulong(i + 0u) * vd;
			const ulong o1 = ulong(i + 1u) * vd;
			const ulong o2 = ulong(i + 2u) * vd;
			const ulong o3 = ulong(i + 3u) * vd;
			const float sn0 = fma(scol[o0], decay, k_sh[i + 0u] * delta);
			const float sn1 = fma(scol[o1], decay, k_sh[i + 1u] * delta);
			const float sn2 = fma(scol[o2], decay, k_sh[i + 2u] * delta);
			const float sn3 = fma(scol[o3], decay, k_sh[i + 3u] * delta);
			scol[o0] = sn0; scol[o1] = sn1; scol[o2] = sn2; scol[o3] = sn3;
			if (RECORD_HISTORY && rec) {
				hcol[o0] = sn0; hcol[o1] = sn1; hcol[o2] = sn2; hcol[o3] = sn3;
			}
			y_val = fma(sn0, q_sh[i + 0u], y_val);
			y_val = fma(sn1, q_sh[i + 1u], y_val);
			y_val = fma(sn2, q_sh[i + 2u], y_val);
			y_val = fma(sn3, q_sh[i + 3u], y_val);
		}
		for (; i < p.k_dim; i++) {
			const ulong oi = ulong(i) * vd;
			const float sn = fma(scol[oi], decay, k_sh[i] * delta);
			scol[oi] = sn;
			if (RECORD_HISTORY && rec)
				hcol[oi] = sn;
			y_val = fma(sn, q_sh[i], y_val);
		}
		y_sh[j] = y_val;
		y_ss = fma(y_val, y_val, y_ss);
	}

	/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) or Sigmoid(z) gating */
	y_ss = simd_sum(y_ss);
	if (lane == 0u)
		tg_red0[sg] = y_ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vy = (lane < n_sg) ? tg_red0[lane] : 0.0f;
		vy = simd_sum(vy);
		if (lane == 0u)
			tg_red0[0] = rsqrt(vy / float(p.v_dim) + p.rms_eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float y_inv = tg_red0[0];
	const ulong out_base = ulong(t) * ulong(p.inner_dim) + ulong(vh) * ulong(p.v_dim);
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		const float z_val = z_all[out_base + j];
		const float g_val = (p.gate_sigmoid != 0u) ? sigmoid_f32(z_val) : silu_f32(z_val);
		y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * g_val;
	}
}

kernel void deltanet_recurrence_norm(device const float    *qkv_conv    [[buffer(0)]],
				     device const float    *z_all       [[buffer(1)]],
				     device const float    *a_all       [[buffer(2)]],
				     device const float    *b_all       [[buffer(3)]],
				     device const float    *ssm_dt_bias [[buffer(4)]],
				     device const float    *ssm_a       [[buffer(5)]],
				     device const float    *ssm_norm_w  [[buffer(6)]],
				     device float          *delta_s     [[buffer(7)]],
				     device float          *y_out       [[buffer(8)]],
				     constant DeltaNetParams &p         [[buffer(9)]],
				     device float          *hist_s      [[buffer(10)]],
				     threadgroup float     *tg_mem      [[threadgroup(0)]],
				     uint vh                            [[threadgroup_position_in_grid]],
				     uint tid                           [[thread_index_in_threadgroup]],
				     uint tg_size                       [[threads_per_threadgroup]],
				     uint sg                            [[simdgroup_index_in_threadgroup]],
				     uint lane                          [[thread_index_in_simdgroup]],
				     uint n_sg                          [[simdgroups_per_threadgroup]])
{
	if (vh >= p.v_heads)
		return;

	threadgroup float tg_red0[32];
	threadgroup float tg_red1[32];

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong s_base      = ulong(vh) * head_s_size;
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	device float *delta_s_head = delta_s + s_base;

	for (uint t = 0u; t < p.n_tokens; t++) {
		const uint slot = p.hist_slot_offset + t;
		const bool rec  = (p.record_history != 0u && slot < p.max_hist_slots);
		device float *hist_s_head = rec ? (hist_s + ulong(slot) * slot_s_size + s_base) : delta_s_head;
		deltanet_recurrence_step<true>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					       delta_s_head, y_out, hist_s_head, p,
					       tg_mem, tg_red0, tg_red1, vh, t, rec,
					       tid, tg_size, sg, lane, n_sg);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

kernel void deltanet_recurrence_norm_batched(device const float      *qkv_conv    [[buffer(0)]],
					     device const float      *z_all       [[buffer(1)]],
					     device const float      *a_all       [[buffer(2)]],
					     device const float      *b_all       [[buffer(3)]],
					     device const float      *ssm_dt_bias [[buffer(4)]],
					     device const float      *ssm_a       [[buffer(5)]],
					     device const float      *ssm_norm_w  [[buffer(6)]],
					     device float            *delta_s     [[buffer(7)]],
					     device float            *y_out       [[buffer(8)]],
					     constant DeltaNetParams &p           [[buffer(9)]],
					     constant uint           *slot_ids    [[buffer(10)]],
					     threadgroup float       *tg_mem      [[threadgroup(0)]],
					     uint2 tgid                           [[threadgroup_position_in_grid]],
					     uint  tid                            [[thread_index_in_threadgroup]],
					     uint2 tg_size2                       [[threads_per_threadgroup]],
					     uint  sg                             [[simdgroup_index_in_threadgroup]],
					     uint  lane                           [[thread_index_in_simdgroup]],
					     uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint vh = tgid.x;
	const uint t  = tgid.y;
	if (vh >= p.v_heads || t >= p.n_tokens)
		return;

	threadgroup float tg_red0[32];
	threadgroup float tg_red1[32];

	const ulong head_s_size = ulong(p.k_dim) * ulong(p.v_dim);
	const ulong slot_s_size = ulong(p.v_heads) * head_s_size;
	device float *delta_s_head = delta_s + ulong(slot_ids[t]) * slot_s_size + ulong(vh) * head_s_size;

	deltanet_recurrence_step<false>(qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
					delta_s_head, y_out, delta_s_head, p,
					tg_mem, tg_red0, tg_red1, vh, t, false,
					tid, tg_size2.x * tg_size2.y, sg, lane, n_sg);
}

/* -------------------------------------------------------------------------- */
/* 9. Zero-copy wire conversion directly against shared Stage 2a MTLBuffer    */
/* -------------------------------------------------------------------------- */

kernel void pack_fp32_to_fp16(device const float    *src [[buffer(0)]],
			      device half           *dst [[buffer(1)]],
			      constant CastWireParams &p [[buffer(2)]],
			      uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[p.half_offset + ulong(gid)] = half(src[gid]);
}

kernel void unpack_fp16_to_fp32(device const half     *src [[buffer(0)]],
				device float          *dst [[buffer(1)]],
				constant CastWireParams &p [[buffer(2)]],
				uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] = float(src[p.half_offset + ulong(gid)]);
}

kernel void add_fp16_to_fp32(device const half     *src [[buffer(0)]],
			     device float          *dst [[buffer(1)]],
			     constant CastWireParams &p [[buffer(2)]],
			     uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	dst[gid] += float(src[p.half_offset + ulong(gid)]);
}

/* -------------------------------------------------------------------------- */
/* 10. MoE Kernels (qwen35moe & qwen4exp + heterogeneous expert-split)        */
/* -------------------------------------------------------------------------- */

/*
 * moe_router_topk:
 *   Grid: (n_tokens, 1, 1) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): n_experts * sizeof(float)
 */
kernel void moe_router_topk(device const float       *logits          [[buffer(0)]],
			    device int               *expert_ids      [[buffer(1)]],
			    device float             *expert_weights  [[buffer(2)]],
			    constant MoeRouterParams &p               [[buffer(3)]],
			    threadgroup float        *tg_probs        [[threadgroup(0)]],
			    uint t                                    [[threadgroup_position_in_grid]],
			    uint tid                                  [[thread_index_in_threadgroup]],
			    uint tg_size                              [[threads_per_threadgroup]],
			    uint sg                                   [[simdgroup_index_in_threadgroup]],
			    uint lane                                 [[thread_index_in_simdgroup]],
			    uint n_sg                                 [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	device const float *row = logits + ulong(t) * ulong(p.n_experts);
	threadgroup float tg_red[32];
	threadgroup float tg_red2[32];

	/* 1. Parallel max */
	float lmax = -INFINITY;
	for (uint e = tid; e < p.n_experts; e += tg_size)
		lmax = max(lmax, row[e]);
	lmax = simd_max(lmax);
	if (lane == 0u)
		tg_red[sg] = lmax;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red[lane] : -INFINITY;
		v = simd_max(v);
		if (lane == 0u)
			tg_red[0] = v;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float max_v = tg_red[0];

	/* 2. Parallel exp + sum */
	float lsum = 0.0f;
	for (uint e = tid; e < p.n_experts; e += tg_size) {
		const float ev = exp(row[e] - max_v);
		tg_probs[e] = ev;
		lsum += ev;
	}
	lsum = simd_sum(lsum);
	if (lane == 0u)
		tg_red2[sg] = lsum;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red2[lane] : 0.0f;
		v = simd_sum(v);
		if (lane == 0u)
			tg_red2[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float inv_sum = tg_red2[0];

	for (uint e = tid; e < p.n_experts; e += tg_size)
		tg_probs[e] *= inv_sum;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 3. Deterministic top-K selection (tie-break: smaller expert index) */
	if (sg == 0u) {
		const ulong out_base = ulong(t) * ulong(p.top_k);
		float w_sum = 0.0f;

		for (uint k = 0u; k < p.top_k; k++) {
			float best_v = -INFINITY;
			uint  best_e = 0xFFFFFFFFu;
			for (uint e = lane; e < p.n_experts; e += 32u) {
				const float pv = tg_probs[e];
				if (pv > best_v || (pv == best_v && e < best_e)) {
					best_v = pv;
					best_e = e;
				}
			}
			/* Simdgroup reduction preserving deterministic smaller-index tie-break */
			for (ushort delta = 16u; delta > 0u; delta >>= 1) {
				const float ov = simd_shuffle_down(best_v, delta);
				const uint  oe = simd_shuffle_down(best_e, delta);
				if (ov > best_v || (ov == best_v && oe < best_e)) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < p.n_experts) {
					tg_probs[best_e] = -INFINITY;
					expert_ids[out_base + k] = int(best_e);
					expert_weights[out_base + k] = best_v;
					w_sum += best_v;
				} else {
					expert_ids[out_base + k] = 0;
					expert_weights[out_base + k] = 0.0f;
				}
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}

		if (lane == 0u) {
			const float scale = (p.norm_weights != 0u && w_sum > 0.0f)
					    ? (p.weights_scale / w_sum)
					    : p.weights_scale;
			for (uint k = 0u; k < p.top_k; k++)
				expert_weights[out_base + k] *= scale;
		}
	}
}

/*
 * moe_gate_up_swiglu_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), 128 threads (4 simdgroups)
 *   Filters exp_start <= eid < exp_end; supports both separate & fused gate_up_exps.
 */
template <uint QTYPE>
inline void moe_gate_up_swiglu_impl(device const float       *X          ,
				    device const uchar       *gate_w     ,
				    device const uchar       *up_w       ,
				    device const int         *expert_ids ,
				    device float             *moe_act    ,
				    constant MoeGateUpParams &p          ,
				    uint2 tgid                           ,
				    uint  sg                             ,
				    uint  lane                           ,
				    uint  n_sg                           )
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;

	const int eid = expert_ids[tk];
	if (eid < int(p.exp_start) || eid >= int(p.exp_end))
		return;

	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_w + ulong(le) * p.gate_exp_stride + ulong(r) * ulong(p.gate_row_bytes);
	device const uchar *urow = up_w + p.up_base_offset + ulong(le) * p.up_exp_stride + ulong(r) * ulong(p.up_row_bytes);

	const float g = dot_quant_row_simd<QTYPE>(xt, grow, p.d_model, lane);
	const float u = dot_quant_row_simd<QTYPE>(xt, urow, p.d_model, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_KERNEL(NAME, QTYPE)                                     \
kernel void NAME(device const float       *X          [[buffer(0)]],               \
		 device const uchar       *gate_w     [[buffer(1)]],               \
		 device const uchar       *up_w       [[buffer(2)]],               \
		 device const int         *expert_ids [[buffer(3)]],               \
		 device float             *moe_act    [[buffer(4)]],               \
		 constant MoeGateUpParams &p          [[buffer(5)]],               \
		 uint2 tgid                           [[threadgroup_position_in_grid]], \
		 uint  sg                             [[simdgroup_index_in_threadgroup]], \
		 uint  lane                           [[thread_index_in_simdgroup]], \
		 uint  n_sg                           [[simdgroups_per_threadgroup]]) \
{                                                                                  \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act, p,    \
				       tgid, sg, lane, n_sg);                      \
}

DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_iq4_nl,     GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mlx_q4_g32,  GGML_MLX_Q4_G32)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mlx_q4_g64,  GGML_MLX_Q4_G64)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mlx_q4_g128, GGML_MLX_Q4_G128)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mlx_q8_g32,  GGML_MLX_Q8_G32)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mlx_q8_g64,  GGML_MLX_Q8_G64)
DEFINE_MOE_GATE_UP_KERNEL(moe_gate_up_swiglu_mlx_q8_g128, GGML_MLX_Q8_G128)

/* Fallback when gate_exps and up_exps have different quant types */
kernel void moe_gate_up_swiglu_generic(device const float       *X          [[buffer(0)]],
				       device const uchar       *gate_w     [[buffer(1)]],
				       device const uchar       *up_w       [[buffer(2)]],
				       device const int         *expert_ids [[buffer(3)]],
				       device float             *moe_act    [[buffer(4)]],
				       constant MoeGateUpParams &p          [[buffer(5)]],
				       uint2 tgid                           [[threadgroup_position_in_grid]],
				       uint  sg                             [[simdgroup_index_in_threadgroup]],
				       uint  lane                           [[thread_index_in_simdgroup]],
				       uint  n_sg                           [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint tk = tgid.y;
	if (r >= p.d_ff_exp || tk >= p.n_tokens * p.top_k)
		return;
	const int eid = expert_ids[tk];
	if (eid < int(p.exp_start) || eid >= int(p.exp_end))
		return;
	const uint le = uint(eid) - p.exp_start;
	const uint t  = tk / p.top_k;
	device const float *xt   = X + ulong(t) * ulong(p.d_model);
	device const uchar *grow = gate_w + ulong(le) * p.gate_exp_stride + ulong(r) * ulong(p.gate_row_bytes);
	device const uchar *urow = up_w + p.up_base_offset + ulong(le) * p.up_exp_stride + ulong(r) * ulong(p.up_row_bytes);

	const float g = dot_quant_row_any(p.gate_type, xt, grow, p.d_model, lane);
	const float u = dot_quant_row_any(p.up_type,   xt, urow, p.d_model, lane);
	if (lane == 0u)
		moe_act[ulong(tk) * ulong(p.d_ff_exp) + ulong(r)] = silu_f32(g) * u;
}

/*
 * moe_down_weighted_reduce_<quant>:
 *   Grid: (ceil(d_model / 4), n_tokens, 1), 128 threads (4 simdgroups)
 *   Single-pass weighted reduction over active local experts [exp_start, exp_end).
 *   Zeroes output cleanly when a token has 0 local experts.
 */
template <uint QTYPE>
inline void moe_down_weighted_reduce_impl(device const float     *moe_act        ,
					  device const uchar     *down_w         ,
					  device const int       *expert_ids     ,
					  device const float     *expert_weights ,
					  device float           *out            ,
					  constant MoeDownParams &p              ,
					  uint2 tgid                             ,
					  uint  sg                               ,
					  uint  lane                             ,
					  uint  n_sg                             )
{
	const uint r = tgid.x * n_sg + sg;
	const uint t = tgid.y;
	if (r >= p.d_model || t >= p.n_tokens)
		return;

	float acc = 0.0f;
	for (uint s = 0u; s < p.top_k; s++) {
		const uint tk = t * p.top_k + s;
		const int eid = expert_ids[tk];
		if (eid < int(p.exp_start) || eid >= int(p.exp_end))
			continue;
		const uint le = uint(eid) - p.exp_start;
		device const float *act  = moe_act + ulong(tk) * ulong(p.d_ff_exp);
		device const uchar *drow = down_w + ulong(le) * p.down_exp_stride + ulong(r) * ulong(p.down_row_bytes);
		const float dv = dot_quant_row_simd<QTYPE>(act, drow, p.d_ff_exp, lane);
		acc = fma(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[ulong(t) * ulong(p.d_model) + ulong(r)] = acc;
}

#define DEFINE_MOE_DOWN_KERNEL(NAME, QTYPE)                                           \
kernel void NAME(device const float     *moe_act        [[buffer(0)]],                \
		 device const uchar     *down_w         [[buffer(1)]],                \
		 device const int       *expert_ids     [[buffer(2)]],                \
		 device const float     *expert_weights [[buffer(3)]],                \
		 device float           *out            [[buffer(4)]],                \
		 constant MoeDownParams &p              [[buffer(5)]],                \
		 uint2 tgid                             [[threadgroup_position_in_grid]], \
		 uint  sg                               [[simdgroup_index_in_threadgroup]], \
		 uint  lane                             [[thread_index_in_simdgroup]], \
		 uint  n_sg                             [[simdgroups_per_threadgroup]]) \
{                                                                                     \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,             \
					     expert_weights, out, p,                  \
					     tgid, sg, lane, n_sg);                   \
}

DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f32,    GGML_F32)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_f16,    GGML_F16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_bf16,   GGML_BF16)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_0,   GGML_Q4_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_0,   GGML_Q5_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_1,   GGML_Q5_1)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q8_0,   GGML_Q8_0)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q4_k,   GGML_Q4_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q5_k,   GGML_Q5_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_q6_k,   GGML_Q6_K)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_iq4_nl,     GGML_IQ4_NL)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mlx_q4_g32,  GGML_MLX_Q4_G32)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mlx_q4_g64,  GGML_MLX_Q4_G64)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mlx_q4_g128, GGML_MLX_Q4_G128)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mlx_q8_g32,  GGML_MLX_Q8_G32)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mlx_q8_g64,  GGML_MLX_Q8_G64)
DEFINE_MOE_DOWN_KERNEL(moe_down_weighted_reduce_mlx_q8_g128, GGML_MLX_Q8_G128)

/*
 * shared_expert_gate_add:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   g = has_gate ? sigmoid(dot(x_norm[t], gate_w)) : 1.0f
 *   moe_out[t, d] += g * shexp_out[t, d]
 */
kernel void shared_expert_gate_add(device const float           *x_norm    [[buffer(0)]],
				   device const float           *gate_w    [[buffer(1)]],
				   device const float           *shexp_out [[buffer(2)]],
				   device float                 *moe_out   [[buffer(3)]],
				   constant SharedExpGateParams &p         [[buffer(4)]],
				   uint t                                  [[threadgroup_position_in_grid]],
				   uint tid                                [[thread_index_in_threadgroup]],
				   uint tg_size                            [[threads_per_threadgroup]],
				   uint sg                                 [[simdgroup_index_in_threadgroup]],
				   uint lane                               [[thread_index_in_simdgroup]],
				   uint n_sg                               [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	threadgroup float tg_red[32];
	const ulong base = ulong(t) * ulong(p.d_model);
	float g = 1.0f;

	if (p.has_gate != 0u) {
		float d_acc = 0.0f;
		for (uint i = tid; i < p.d_model; i += tg_size)
			d_acc = fma(x_norm[base + i], gate_w[i], d_acc);
		d_acc = simd_sum(d_acc);
		if (lane == 0u)
			tg_red[sg] = d_acc;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
			v = simd_sum(v);
			if (lane == 0u)
				tg_red[0] = sigmoid_f32(v);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		g = tg_red[0];
	}

	for (uint i = tid; i < p.d_model; i += tg_size)
		moe_out[base + i] = fma(g, shexp_out[base + i], moe_out[base + i]);
}

/* -------------------------------------------------------------------------- */
/* 11. Qwen4Exp mHC (Low-Rank Hyper-Connections) Kernels                      */
/* -------------------------------------------------------------------------- */

kernel void mhc_broadcast_embed(device const float         *emb    [[buffer(0)]],
				device float               *res_hc [[buffer(1)]],
				constant MhcBroadcastParams &p     [[buffer(2)]],
				uint gid                           [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;
	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	res_hc[gid] = emb[ulong(t) * ulong(p.d_model) + ulong(d)];
}

/*
 * mhc_rmsnorm: per-stream RMSNorm with stream-specific weight w_norm [hc_mult, d_model]
 *   Grid: (n_tokens * hc_mult, 1, 1) TGs, <= 256 threads
 */
kernel void mhc_rmsnorm(device const float       *res_hc [[buffer(0)]],
			device const float       *w_norm [[buffer(1)]],
			device float             *xn     [[buffer(2)]],
			constant MhcRmsNormParams &p     [[buffer(3)]],
			uint row                         [[threadgroup_position_in_grid]],
			uint tid                         [[thread_index_in_threadgroup]],
			uint tg_size                     [[threads_per_threadgroup]],
			uint sg                          [[simdgroup_index_in_threadgroup]],
			uint lane                        [[thread_index_in_simdgroup]],
			uint n_sg                        [[simdgroups_per_threadgroup]])
{
	const uint n_rows = p.n_tokens * p.hc_mult;
	if (row >= n_rows)
		return;

	const uint c = row % p.hc_mult;
	device const float *xr = res_hc + ulong(p.x_elem_offset) + ulong(row) * ulong(p.d_model);
	device const float *wr = w_norm + ulong(c) * ulong(p.d_model);
	device float       *yr = xn + ulong(row) * ulong(p.d_model);

	float ss = 0.0f;
	for (uint i = tid; i < p.d_model; i += tg_size) {
		const float v = xr[i];
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	threadgroup float tg_sum[32];
	if (lane == 0u)
		tg_sum[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float val = (lane < n_sg) ? tg_sum[lane] : 0.0f;
		val = simd_sum(val);
		if (lane == 0u)
			tg_sum[0] = rsqrt(val / float(p.d_model) + p.eps);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = tg_sum[0];
	for (uint i = tid; i < p.d_model; i += tg_size)
		yr[i] = xr[i] * inv * wr[i];
}

/*
 * mhc_split_scale_silu:
 *   If is_fused != 0: reads fused [n_tokens, low_rank + hc_mult], writes:
 *     lo[t, i]     = silu(fused[t, i] / hc_mult)
 *     inject[t, c] = fused[t, low_rank + c] / hc_mult
 *   If is_fused == 0: in-place scales lo by 1/hc_mult + silu, and if has_inject != 0
 *     scales inject by 1/hc_mult.
 */
kernel void mhc_split_scale_silu(device const float         *fused  [[buffer(0)]],
				 device float               *lo     [[buffer(1)]],
				 device float               *inject [[buffer(2)]],
				 constant MhcScaleSiluParams &p     [[buffer(3)]],
				 uint gid                           [[thread_position_in_grid]])
{
	const float inv_hc = 1.0f / float(p.hc_mult);
	if (p.is_fused != 0u) {
		const uint row_w = p.low_rank + p.hc_mult;
		const uint total = p.n_tokens * row_w;
		if (gid >= total)
			return;
		const uint t = gid / row_w;
		const uint c = gid % row_w;
		const float v = fused[gid] * inv_hc;
		if (c < p.low_rank)
			lo[ulong(t) * ulong(p.low_rank) + ulong(c)] = silu_f32(v);
		else if (p.has_inject != 0u)
			inject[ulong(t) * ulong(p.hc_mult) + ulong(c - p.low_rank)] = v;
	} else {
		const uint n_lo = p.n_tokens * p.low_rank;
		const uint n_in = (p.has_inject != 0u) ? (p.n_tokens * p.hc_mult) : 0u;
		if (gid < n_lo)
			lo[gid] = silu_f32(lo[gid] * inv_hc);
		else if (gid < n_lo + n_in)
			inject[gid - n_lo] *= inv_hc;
	}
}

/*
 * mhc_mix_gated:
 *   mixed[t, d] = (1 / hc_mult) * sum_c xn[t, c, d] * sigmoid(gate[t, c, d])
 */
kernel void mhc_mix_gated(device const float        *xn    [[buffer(0)]],
			  device const float        *gate  [[buffer(1)]],
			  device float              *mixed [[buffer(2)]],
			  constant MhcMixGatedParams &p    [[buffer(3)]],
			  uint gid                         [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.d_model;
	if (gid >= total)
		return;

	const uint t = gid / p.d_model;
	const uint d = gid % p.d_model;
	const ulong t_base = ulong(t) * ulong(p.hc_mult) * ulong(p.d_model) + ulong(d);
	float acc = 0.0f;
	for (uint c = 0u; c < p.hc_mult; c++) {
		const ulong idx = t_base + ulong(c) * ulong(p.d_model);
		acc = fma(xn[idx], sigmoid_f32(gate[idx]), acc);
	}
	mixed[gid] = acc / float(p.hc_mult);
}

/*
 * mhc_post_combine:
 *   res_hc[t, c, d] += (2.0f * sigmoid(inject[t, c])) * block_out[t, d]
 */
kernel void mhc_post_combine(device float             *res_hc    [[buffer(0)]],
			     device const float       *block_out [[buffer(1)]],
			     device const float       *inject    [[buffer(2)]],
			     constant MhcCombineParams &p        [[buffer(3)]],
			     uint gid                            [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;

	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	const float scale = 2.0f * sigmoid_f32(inject[tc]);
	res_hc[gid] = fma(scale, block_out[ulong(t) * ulong(p.d_model) + ulong(d)], res_hc[gid]);
}

kernel void mhc_mean_collapse(device const float        *res_hc [[buffer(0)]],
			      device float              *out    [[buffer(1)]],
			      constant MhcBroadcastParams &p    [[buffer(2)]],
			      uint gid                          [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.d_model;
	if (gid >= total)
		return;
	const uint t = gid / p.d_model;
	const uint d = gid % p.d_model;
	const ulong base = ulong(t) * ulong(p.hc_mult) * ulong(p.d_model) + ulong(d);
	float acc = 0.0f;
	for (uint c = 0u; c < p.hc_mult; c++)
		acc += res_hc[base + ulong(c) * ulong(p.d_model)];
	out[gid] = acc / float(p.hc_mult);
}

/* -------------------------------------------------------------------------- */
/* 12. Qwen4Exp QSA (Sparse Indexer Attention) Kernels                        */
/* -------------------------------------------------------------------------- */

kernel void qsa_write_raw_k(device const float       *k_idx     [[buffer(0)]],
			    device float             *idx_k_raw [[buffer(1)]],
			    constant QsaWriteRawParams &p       [[buffer(2)]],
			    uint gid                            [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.idx_dim;
	if (gid >= total)
		return;
	const uint t = gid / p.idx_dim;
	const uint d = gid % p.idx_dim;
	idx_k_raw[ulong(p.pos + t) * ulong(p.idx_dim) + ulong(d)] = k_idx[gid];
}

/*
 * qsa_pool_keys:
 *   Grid: (n_blocks, 1, 1) TGs, 128 threads
 *   Dynamic threadgroup(0): idx_dim * sizeof(float)
 *   For each block b = b_start + bi:
 *     mean_k = mean_{m=0..kpool-1} idx_k_raw[b*kpool + m]
 *     optional RMSNorm(mean_k, index_k_norm)
 *     NeoX RoPE at position (b * kpool)
 *     write to idx_k_pool[b]
 */
kernel void qsa_pool_keys(device const float    *idx_k_raw  [[buffer(0)]],
			  device const float    *k_norm_w   [[buffer(1)]],
			  device float          *idx_k_pool [[buffer(2)]],
			  constant QsaPoolParams &p         [[buffer(3)]],
			  threadgroup float     *k_sh       [[threadgroup(0)]],
			  uint bi                           [[threadgroup_position_in_grid]],
			  uint tid                          [[thread_index_in_threadgroup]],
			  uint tg_size                      [[threads_per_threadgroup]],
			  uint sg                           [[simdgroup_index_in_threadgroup]],
			  uint lane                         [[thread_index_in_simdgroup]],
			  uint n_sg                         [[simdgroups_per_threadgroup]])
{
	if (bi >= p.n_blocks)
		return;

	const uint b = p.b_start + bi;
	const ulong raw_base = ulong(b) * ulong(p.kpool) * ulong(p.idx_dim);
	const float inv_kp   = 1.0f / float(p.kpool);

	float ss = 0.0f;
	for (uint d = tid; d < p.idx_dim; d += tg_size) {
		float acc = 0.0f;
		for (uint m = 0u; m < p.kpool; m++)
			acc += idx_k_raw[raw_base + ulong(m) * ulong(p.idx_dim) + ulong(d)];
		const float mv = acc * inv_kp;
		k_sh[d] = mv;
		ss = fma(mv, mv, ss);
	}

	if (p.has_norm != 0u) {
		ss = simd_sum(ss);
		threadgroup float tg_red[32];
		if (lane == 0u)
			tg_red[sg] = ss;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (sg == 0u) {
			float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
			v = simd_sum(v);
			if (lane == 0u)
				tg_red[0] = rsqrt(v / float(p.idx_dim) + p.eps);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const float inv = tg_red[0];
		for (uint d = tid; d < p.idx_dim; d += tg_size)
			k_sh[d] = k_sh[d] * inv * k_norm_w[d];
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* NeoX RoPE at position b * kpool */
	const uint half_r = p.idx_rdim >> 1;
	const float pos_f = float(b * p.kpool);
	for (uint i = tid; i < half_r; i += tg_size) {
		const float freq = 1.0f / pow(p.rope_theta, 2.0f * float(i) / float(p.idx_rdim));
		const float ang  = pos_f * freq;
		const float c    = cos(ang);
		const float s    = sin(ang);
		const float x0   = k_sh[i];
		const float x1   = k_sh[i + half_r];
		k_sh[i]          = x0 * c - x1 * s;
		k_sh[i + half_r] = x0 * s + x1 * c;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	device float *dst = idx_k_pool + ulong(b) * ulong(p.idx_dim);
	for (uint d = tid; d < p.idx_dim; d += tg_size)
		dst[d] = k_sh[d];
}

/*
 * qsa_select_blocks:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   Scores all completed blocks b < (pos + t + 1) / kpool:
 *     score[b] = scale * sum_h max(0, dot(q_idx[t, h], idx_k_pool[b]))
 *   Selects top (indexer_top_k / kpool) block indices into sel_blocks[t, :].
 *   When seq_len <= indexer_top_k, writes sel_counts[t] = 0xFFFFFFFFu (dense sentinel).
 */
kernel void qsa_select_blocks(device const float      *q_idx      [[buffer(0)]],
			      device const float      *idx_k_pool [[buffer(1)]],
			      device float            *scores_buf [[buffer(2)]],
			      device uint             *sel_blocks [[buffer(3)]],
			      device uint             *sel_counts [[buffer(4)]],
			      constant QsaSelectParams &p         [[buffer(5)]],
			      uint t                              [[threadgroup_position_in_grid]],
			      uint tid                            [[thread_index_in_threadgroup]],
			      uint tg_size                        [[threads_per_threadgroup]],
			      uint sg                             [[simdgroup_index_in_threadgroup]],
			      uint lane                           [[thread_index_in_simdgroup]])
{
	if (t >= p.n_tokens)
		return;

	const uint seq_len = p.pos + t + 1u;
	if (seq_len <= p.top_k_tok) {
		if (tid == 0u)
			sel_counts[t] = 0xFFFFFFFFu;
		return;
	}

	const uint n_full_blocks = seq_len / p.kpool;
	const uint k_sel = min(p.n_select_blocks, n_full_blocks);
	device float *sc_row = scores_buf + ulong(t) * ulong(p.max_blocks);
	device const float *qt = q_idx + ulong(t) * ulong(p.idx_n_heads) * ulong(p.idx_dim);

	/* 1. Compute block scores in parallel over completed blocks */
	for (uint b = tid; b < n_full_blocks; b += tg_size) {
		device const float *kb = idx_k_pool + ulong(b) * ulong(p.idx_dim);
		float s_sum = 0.0f;
		for (uint h = 0u; h < p.idx_n_heads; h++) {
			device const float *qh = qt + ulong(h) * ulong(p.idx_dim);
			float d_acc = 0.0f;
			for (uint d = 0u; d < p.idx_dim; d++)
				d_acc = fma(qh[d], kb[d], d_acc);
			if (d_acc > 0.0f)
				s_sum += d_acc;
		}
		sc_row[b] = s_sum * p.scale;
	}
	threadgroup_barrier(mem_flags::mem_device);

	/* 2. Select top k_sel blocks (deterministic tie-break by smaller block id) */
	if (sg == 0u) {
		device uint *dst = sel_blocks + ulong(t) * ulong(p.n_select_blocks);
		for (uint k = 0u; k < k_sel; k++) {
			float best_v = -INFINITY;
			uint  best_b = 0xFFFFFFFFu;
			for (uint b = lane; b < n_full_blocks; b += 32u) {
				const float v = sc_row[b];
				if (v > best_v || (v == best_v && b < best_b)) {
					best_v = v;
					best_b = b;
				}
			}
			for (ushort delta = 16u; delta > 0u; delta >>= 1) {
				const float ov = simd_shuffle_down(best_v, delta);
				const uint  ob = simd_shuffle_down(best_b, delta);
				if (ov > best_v || (ov == best_v && ob < best_b)) {
					best_v = ov;
					best_b = ob;
				}
			}
			if (lane == 0u) {
				if (best_b < n_full_blocks) {
					sc_row[best_b] = -INFINITY;
					dst[k] = best_b;
				} else {
					dst[k] = 0u;
				}
			}
			simdgroup_barrier(mem_flags::mem_device);
		}
		if (lane == 0u)
			sel_counts[t] = k_sel;
	}
}

/*
 * gqa_attention_sparse:
 *   Grid: (n_heads, n_tokens, 1) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): 4 * head_dim * sizeof(float)
 */
kernel void gqa_attention_sparse(device const float          *q            [[buffer(0)]],
				 device const uchar          *k_pool       [[buffer(1)]],
				 device const uchar          *v_pool       [[buffer(2)]],
				 device const float          *gate         [[buffer(3)]],
				 device const uint           *sel_blocks   [[buffer(4)]],
				 device const uint           *sel_counts   [[buffer(5)]],
				 device const uint           *block_tables [[buffer(6)]],
				 device float                *out          [[buffer(7)]],
				 constant QsaSparseAttnParams &p           [[buffer(8)]],
				 threadgroup float           *tg_o         [[threadgroup(0)]],
				 uint2 tgid                                [[threadgroup_position_in_grid]],
				 uint  tid                                 [[thread_index_in_threadgroup]],
				 uint2 tg_size2                            [[threads_per_threadgroup]],
				 uint  sg                                  [[simdgroup_index_in_threadgroup]],
				 uint  lane                                [[thread_index_in_simdgroup]],
				 uint  n_sg                                [[simdgroups_per_threadgroup]])
{
	const uint h = tgid.x;
	const uint t = tgid.y;
	if (h >= p.n_heads || t >= p.n_tokens)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint hd        = p.head_dim;
	const uint seq_len   = p.pos + t + 1u;
	const uint gqa_ratio = (p.n_kv_heads > 0u) ? (p.n_heads / p.n_kv_heads) : 1u;
	const uint kvh       = (gqa_ratio > 0u) ? (h / gqa_ratio) : 0u;

	const ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(hd);
	device const float *qh = q + q_base;
	device const uint  *bt = block_tables + ulong(p.slot_id) * ulong(p.max_blocks_per_slot);

	threadgroup float *my_o = tg_o + sg * hd;
	for (uint i = lane; i < hd; i += 32u)
		my_o[i] = 0.0f;

	const uint k_sel         = sel_counts[t];
	const bool is_dense      = (k_sel == 0xFFFFFFFFu);
	const uint n_full_blocks = seq_len / p.kpool;
	const uint tail_start    = n_full_blocks * p.kpool;
	const uint tail_len      = seq_len - tail_start;
	const uint sel_toks      = is_dense ? seq_len : (k_sel * p.kpool);
	const uint total_attend  = is_dense ? seq_len : (sel_toks + tail_len);
	device const uint *my_blocks = sel_blocks + ulong(t) * ulong(p.max_select_blocks);

	float m_sg = 0.0f;
	float l_sg = 0.0f;

	for (uint u = sg; u < total_attend; u += n_sg) {
		uint s = u;
		if (!is_dense) {
			if (u < sel_toks)
				s = my_blocks[u / p.kpool] * p.kpool + (u % p.kpool);
			else
				s = tail_start + (u - sel_toks);
		}
		const uint phys = bt[s >> 4];
		const uint off_in_blk = s & 15u;
		device const uchar *ks = k_pool + kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.k_row_bytes);
		device const uchar *vs = v_pool + kv_pool_row_offset(phys, kvh, off_in_blk, p.n_kv_heads, p.v_row_bytes);

		float d_acc = 0.0f;
		for (uint i = lane; i < hd; i += 32u)
			d_acc = fma(qh[i], kv_load_elem(p.kv_type_k, ks, i), d_acc);
		const float sc = simd_sum(d_acc) * p.scale;

		const float m_new = (l_sg > 0.0f) ? max(m_sg, sc) : sc;
		const float alpha = (l_sg > 0.0f) ? exp(m_sg - m_new) : 0.0f;
		const float w     = exp(sc - m_new);

		l_sg = l_sg * alpha + w;
		m_sg = m_new;

		for (uint i = lane; i < hd; i += 32u)
			my_o[i] = fma(w, kv_load_elem(p.kv_type_v, vs, i), my_o[i] * alpha);
	}

	threadgroup float tg_m[8];
	threadgroup float tg_l[8];
	if (lane == 0u) {
		tg_m[sg] = m_sg;
		tg_l[sg] = l_sg;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	bool  have_m   = false;
	float m_global = 0.0f;
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			m_global = have_m ? max(m_global, tg_m[k]) : tg_m[k];
			have_m = true;
		}
	}

	float l_global = 0.0f;
	float sg_scale[8];
	for (uint k = 0u; k < n_sg; k++) {
		if (tg_l[k] > 0.0f) {
			float w = exp(tg_m[k] - m_global);
			sg_scale[k] = w;
			l_global += tg_l[k] * w;
		} else {
			sg_scale[k] = 0.0f;
		}
	}
	const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

	for (uint i = tid; i < hd; i += tg_size) {
		float acc = 0.0f;
		for (uint k = 0u; k < n_sg; k++)
			acc = fma(tg_o[k * hd + i], sg_scale[k], acc);
		float val = acc * inv_l;
		if (p.has_output_gate != 0u)
			val *= sigmoid_f32(gate[q_base + i]);
		out[q_base + i] = val;
	}
}

/* -------------------------------------------------------------------------- */
/* 13. Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) Kernels                */
/* -------------------------------------------------------------------------- */

/*
 * ple_gate_value:
 *   Grid: (hc_mult * n_groups, n_tokens, 1) TGs, <= 256 threads
 *   Grouped RMSNorm on ple_key & hidden -> signed-sqrt sigmoid gate -> ple_value * gate
 */
kernel void ple_gate_value(device const float         *ple_key   [[buffer(0)]],
			   device const float         *ple_val   [[buffer(1)]],
			   device const float         *hidden    [[buffer(2)]],
			   device const float         *k_norm_w  [[buffer(3)]],
			   device const float         *h_norm_w  [[buffer(4)]],
			   device float               *gated_out [[buffer(5)]],
			   constant PleGateValueParams &p        [[buffer(6)]],
			   uint2 tgid                            [[threadgroup_position_in_grid]],
			   uint  tid                             [[thread_index_in_threadgroup]],
			   uint2 tg_size2                        [[threads_per_threadgroup]],
			   uint  sg                              [[simdgroup_index_in_threadgroup]],
			   uint  lane                            [[thread_index_in_simdgroup]],
			   uint  n_sg                            [[simdgroups_per_threadgroup]])
{
	const uint cg = tgid.x;
	const uint t  = tgid.y;
	if (cg >= p.hc_mult * p.n_groups || t >= p.n_tokens)
		return;

	const uint tg_size   = tg_size2.x * tg_size2.y;
	const uint c         = cg / p.n_groups;
	const uint g         = cg % p.n_groups;
	const uint group_dim = p.d_model / p.n_groups;
	const uint key_c     = (p.key_streams > 1u) ? c : 0u;

	const ulong g_off = ulong(g) * ulong(group_dim);
	device const float *kv = ple_key + (ulong(t) * ulong(p.key_streams) + ulong(key_c)) * ulong(p.d_model) + g_off;
	device const float *hv = hidden  + (ulong(t) * ulong(p.hc_mult)     + ulong(c))     * ulong(p.d_model) + g_off;
	device const float *vv = ple_val +  ulong(t) * ulong(p.d_model) + g_off;
	device float       *dv = gated_out + (ulong(t) * ulong(p.hc_mult) + ulong(c)) * ulong(p.d_model) + g_off;

	threadgroup float tg_k[32];
	threadgroup float tg_h[32];
	threadgroup float tg_dot[32];

	float k_ss = 0.0f;
	float h_ss = 0.0f;
	for (uint i = tid; i < group_dim; i += tg_size) {
		const float kf = kv[i];
		const float hf = hv[i];
		k_ss = fma(kf, kf, k_ss);
		h_ss = fma(hf, hf, h_ss);
	}
	k_ss = simd_sum(k_ss);
	h_ss = simd_sum(h_ss);
	if (lane == 0u) {
		tg_k[sg] = k_ss;
		tg_h[sg] = h_ss;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vk = (lane < n_sg) ? tg_k[lane] : 0.0f;
		float vh = (lane < n_sg) ? tg_h[lane] : 0.0f;
		vk = simd_sum(vk);
		vh = simd_sum(vh);
		if (lane == 0u) {
			tg_k[0] = rsqrt(vk / float(group_dim) + p.eps);
			tg_h[0] = rsqrt(vh / float(group_dim) + p.eps);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float k_inv = tg_k[0];
	const float h_inv = tg_h[0];
	const ulong kn_base = (p.k_norm_per_stream != 0u ? ulong(c) * ulong(p.d_model) : 0ul) + g_off;
	const ulong hn_base = (p.h_norm_per_stream != 0u ? ulong(c) * ulong(p.d_model) : 0ul) + g_off;

	float dot_kh = 0.0f;
	for (uint i = tid; i < group_dim; i += tg_size) {
		float kn = kv[i] * k_inv;
		float hn = hv[i] * h_inv;
		if (p.has_k_norm != 0u)
			kn *= k_norm_w[kn_base + i];
		if (p.has_h_norm != 0u)
			hn *= h_norm_w[hn_base + i];
		dot_kh = fma(kn, hn, dot_kh);
	}
	dot_kh = simd_sum(dot_kh);
	if (lane == 0u)
		tg_dot[sg] = dot_kh;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float vd = (lane < n_sg) ? tg_dot[lane] : 0.0f;
		vd = simd_sum(vd);
		if (lane == 0u) {
			const float z = vd * rsqrt(float(group_dim));
			const float sgn = (z > 0.0f) ? 1.0f : ((z < 0.0f) ? -1.0f : 0.0f);
			tg_dot[0] = sigmoid_f32(sgn * sqrt(max(fabs(z), 1e-6f)));
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float gate = tg_dot[0];
	for (uint i = tid; i < group_dim; i += tg_size)
		dv[i] = vv[i] * gate;
}

/*
 * ple_dilated_conv1d_silu:
 *   Grid: 1D over ch in [0, channels)
 *   Dilated causal depthwise conv1d (dilation = ple_ngram_size) with rolling
 *   ple_conv_state [channels, (conv_k - 1) * dilation] + optional hist_ple_conv[slot].
 */
kernel void ple_dilated_conv1d_silu(device const float    *x_in          [[buffer(0)]],
				    device const float    *conv_w        [[buffer(1)]],
				    device float          *conv_state    [[buffer(2)]],
				    device float          *x_out         [[buffer(3)]],
				    constant PleConvParams &p            [[buffer(4)]],
				    device float          *hist_ple_conv [[buffer(5)]],
				    uint ch                              [[thread_position_in_grid]])
{
	if (ch >= p.channels)
		return;

	const uint conv_k   = p.conv_k;
	const uint dil      = (p.dilation > 0u) ? p.dilation : 1u;
	const uint hist_len = (conv_k > 1u) ? ((conv_k - 1u) * dil) : 0u;
	const ulong slot_stride = ulong(p.channels) * ulong(hist_len);
	device const float *wc = conv_w + ulong(ch) * ulong(conv_k);
	device float       *cs = conv_state + ulong(ch) * ulong(hist_len);

	for (uint t = 0u; t < p.n_tokens; t++) {
		const ulong idx   = ulong(t) * ulong(p.channels) + ulong(ch);
		const float x_cur = x_in[idx];
		float acc = 0.0f;
		if (hist_len > 0u) {
			for (uint m = 0u; m + 1u < conv_k; m++)
				acc = fma(cs[m * dil], wc[m], acc);
			acc = fma(x_cur, wc[conv_k - 1u], acc);
			for (uint i = 0u; i + 1u < hist_len; i++)
				cs[i] = cs[i + 1u];
			cs[hist_len - 1u] = x_cur;
			const uint slot = p.hist_slot_offset + t;
			if (p.record_history != 0u && slot < p.max_hist_slots) {
				device float *hs = hist_ple_conv + ulong(slot) * slot_stride + ulong(ch) * ulong(hist_len);
				for (uint i = 0u; i < hist_len; i++)
					hs[i] = cs[i];
			}
		} else {
			acc = x_cur * wc[0];
		}
		x_out[idx] = silu_f32(acc);
	}
}

kernel void ple_add_residual(device float         *hidden   [[buffer(0)]],
			     device const float   *gated    [[buffer(1)]],
			     device const float   *conv_out [[buffer(2)]],
			     constant PleAddParams &p       [[buffer(3)]],
			     uint gid                       [[thread_position_in_grid]])
{
	const uint total = p.n_tokens * p.hc_mult * p.d_model;
	if (gid >= total)
		return;

	const uint d  = gid % p.d_model;
	const uint tc = gid / p.d_model;
	const uint t  = tc / p.hc_mult;
	const ulong c_idx = (p.conv_streams > 1u)
			    ? ulong(gid)
			    : (ulong(t) * ulong(p.d_model) + ulong(d));
	hidden[gid] += gated[gid] + conv_out[c_idx];
}
