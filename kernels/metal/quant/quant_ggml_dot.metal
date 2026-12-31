/*
 * Cinder: kernels/metal/quant/quant_ggml_dot.metal
 *
 * GGML vectorized simdgroup dot-product primitives (F32..NVFP4) for Metal 3.1.
 */
#ifndef CINDER_ENGINE_QUANT_GGML_DOT_METAL
#define CINDER_ENGINE_QUANT_GGML_DOT_METAL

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
inline float dot_quant_row_simd<GGML_Q4_1>(device const float *x,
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
		device const uchar *blk = wr + ulong(b) * 20ul;
		const half2 dm = *(device const half2 *)blk;
		const float d  = float(dm.x);
		const float m  = float(dm.y);
		const ushort q16 = *(device const ushort *)(blk + 4u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bq = xlo.x * float(q0 & 0x0Fu) +
				 xlo.y * float(q1 & 0x0Fu) +
				 xhi.x * float(q0 >> 4) +
				 xhi.y * float(q1 >> 4);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fma(d, bq, fma(m, bx, sum));
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 20ul;
			const half2 dm = *(device const half2 *)blk;
			const float d  = float(dm.x);
			const float m  = float(dm.y);
			const uchar q = blk[4u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * float(q & 0x0Fu) + x1 * float(q >> 4);
			sum = fma(d, bq, fma(m, x0 + x1, sum));
		}
	}
	return simd_sum(sum);
}

template <>
inline float dot_quant_row_simd<GGML_MXFP4>(device const float *x,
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
		device const uchar *blk = wr + ulong(b) * 17ul;
		const float d  = ggml_e8m0_to_fp32_half(uint(blk[0]));
		const uchar q0 = blk[1u + l2];
		const uchar q1 = blk[2u + l2];
		device const float *xb = x + ulong(b) * 32ul;
		const float2 xlo = *(device const float2 *)(xb + l2);
		const float2 xhi = *(device const float2 *)(xb + 16u + l2);
		const float bsum = xlo.x * float(int(kvalues_nvfp4[q0 & 0x0Fu])) +
				   xlo.y * float(int(kvalues_nvfp4[q1 & 0x0Fu])) +
				   xhi.x * float(int(kvalues_nvfp4[q0 >> 4])) +
				   xhi.y * float(int(kvalues_nvfp4[q1 >> 4]));
		sum = fma(d, bsum, sum);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 17ul;
			const float d = ggml_e8m0_to_fp32_half(uint(blk[0]));
			const uchar q = blk[1u + lane];
			device const float *xb = x + ulong(b) * 32ul;
			const float bsum = xb[lane] * float(int(kvalues_nvfp4[q & 0x0Fu])) +
					   xb[16u + lane] * float(int(kvalues_nvfp4[q >> 4]));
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

/* NVFP4: 4 blocks per pass, 8 lanes per block; lane w owns the 4 nibble bytes of word w (8 elements). */
template <>
inline float dot_quant_row_simd<GGML_NVFP4>(device const float *x,
					    device const uchar *wr,
					    uint K,
					    uint lane)
{
	const uint nb     = K >> 6;
	const uint lane_b = lane >> 3;
	const uint w      = lane & 7u;
	const uint s      = w >> 1;
	const uint e0     = s * 16u + (w & 1u) * 4u;
	float sum = 0.0f;

	for (uint b0 = 0u; b0 < nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		if (b < nb) {
			device const uchar *blk = wr + ulong(b) * 36ul;
			const float d = ue4m3_to_f32(uint(blk[s]));
			const uint q = *(device const uint *)(blk + 4u + w * 4u);
			const float4 lo = float4(float(kvalues_nvfp4[q & 0xFu]),
						 float(kvalues_nvfp4[(q >> 8) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 16) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 24) & 0xFu]));
			const float4 hi = float4(float(kvalues_nvfp4[(q >> 4) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 12) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 20) & 0xFu]),
						 float(kvalues_nvfp4[(q >> 28) & 0xFu]));
			device const float *xb = x + ulong(b) * 64ul + e0;
			const float4 x0 = *(device const float4 *)xb;
			const float4 x1 = *(device const float4 *)(xb + 8u);
			sum = fma(d, dot(x0, lo) + dot(x1, hi), sum);
		}
	}
	return simd_sum(sum);
}

#endif /* CINDER_ENGINE_QUANT_GGML_DOT_METAL */
