/*
 * Cinder: kernels/metal/quant/quant_ggml_gemv.metal
 *
 * GGML vectorized matmul kernels (F32..Q8_0) for Metal 3.1.
 */
#ifndef CINDER_ENGINE_QUANT_GGML_GEMV_METAL
#define CINDER_ENGINE_QUANT_GGML_GEMV_METAL

/* -------------------------------------------------------------------------- */
/* 2. Specialized vectorized GGML quantized matrix multiplication kernels     */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 4), 1) TGs, 128 threads (4 simdgrps)*/
/*    - Single-token decode (nt == 1): vectorized float4/half2/uint path      */
/*    - Batched (nt > 1): scalar-register MATMUL_TILE_T = 4 (zero spill!)     */
/* -------------------------------------------------------------------------- */

inline void ggml_matmul_epilogue1(device float          *Y,
				  device const float    *bias,
				  constant MatmulParams &p,
				  uint                   r,
				  uint                   t0,
				  uint                   lane,
				  float                  total,
				  float                  gs)
{
	if (lane == 0u) {
		total *= gs;
		if (p.has_bias != 0u)
			total += bias[r];
		Y[ulong(t0) * ulong(p.R) + ulong(r)] = total;
	}
}

inline void ggml_matmul_epilogue4(device float          *Y,
				  device const float    *bias,
				  constant MatmulParams &p,
				  uint                   r,
				  uint                   t0,
				  uint                   nt,
				  uint                   lane,
				  float                  s0,
				  float                  s1,
				  float                  s2,
				  float                  s3,
				  float                  gs)
{
	const float bv = (p.has_bias != 0u) ? bias[r] : 0.0f;
	s0 = simd_sum(s0) * gs;
	s1 = simd_sum(s1) * gs;
	s2 = simd_sum(s2) * gs;
	s3 = simd_sum(s3) * gs;
	if (lane == 0u) {
		Y[ulong(t0 + 0u) * ulong(p.R) + ulong(r)] = s0 + bv;
		if (nt > 1u) Y[ulong(t0 + 1u) * ulong(p.R) + ulong(r)] = s1 + bv;
		if (nt > 2u) Y[ulong(t0 + 2u) * ulong(p.R) + ulong(r)] = s2 + bv;
		if (nt > 3u) Y[ulong(t0 + 3u) * ulong(p.R) + ulong(r)] = s3 + bv;
	}
}

kernel void matmul_f32(device const float   *X       [[buffer(0)]],
		       device const uchar   *W       [[buffer(1)]],
		       device const float   *bias    [[buffer(2)]],
		       device float         *Y       [[buffer(3)]],
		       constant MatmulParams &p      [[buffer(4)]],
		       device const float   *w_scale [[buffer(5)]],
		       uint2 tgid                    [[threadgroup_position_in_grid]],
		       uint  sg                      [[simdgroup_index_in_threadgroup]],
		       uint  lane                    [[thread_index_in_simdgroup]],
		       uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_F32>(x0, wru, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_f16(device const float   *X       [[buffer(0)]],
		       device const uchar   *W       [[buffer(1)]],
		       device const float   *bias    [[buffer(2)]],
		       device float         *Y       [[buffer(3)]],
		       constant MatmulParams &p      [[buffer(4)]],
		       device const float   *w_scale [[buffer(5)]],
		       uint2 tgid                    [[threadgroup_position_in_grid]],
		       uint  sg                      [[simdgroup_index_in_threadgroup]],
		       uint  lane                    [[thread_index_in_simdgroup]],
		       uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_F16>(x0, wru, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_bf16(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wru = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_BF16>(x0, wru, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q4_0(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q4_0>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q4_1(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q4_1>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
		device const uchar *blk = wr + ulong(b) * 20ul;
		const half2 dm = *(device const half2 *)blk;
		const float d  = float(dm.x);
		const float m  = float(dm.y);
		const ushort q16 = *(device const ushort *)(blk + 4u + l2);
		const uchar q0 = uchar(q16 & 0xFFu);
		const uchar q1 = uchar(q16 >> 8);
		const float2 wlo = fma(float2(float(q0 & 0x0Fu), float(q1 & 0x0Fu)), d, m);
		const float2 whi = fma(float2(float(q0 >> 4), float(q1 >> 4)), d, m);
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 20ul;
			const half2 dm = *(device const half2 *)blk;
			const float d  = float(dm.x);
			const float m  = float(dm.y);
			const uchar q = blk[4u + lane];
			const float w0 = fma(d, float(q & 0x0Fu), m);
			const float w1 = fma(d, float(q >> 4), m);
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_mxfp4(device const float   *X       [[buffer(0)]],
			 device const uchar   *W       [[buffer(1)]],
			 device const float   *bias    [[buffer(2)]],
			 device float         *Y       [[buffer(3)]],
			 constant MatmulParams &p      [[buffer(4)]],
			 device const float   *w_scale [[buffer(5)]],
			 uint2 tgid                    [[threadgroup_position_in_grid]],
			 uint  sg                      [[simdgroup_index_in_threadgroup]],
			 uint  lane                    [[thread_index_in_simdgroup]],
			 uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_MXFP4>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
		device const uchar *blk = wr + ulong(b) * 17ul;
		const float d  = ggml_e8m0_to_fp32_half(uint(blk[0]));
		const uchar q0 = blk[1u + l2];
		const uchar q1 = blk[2u + l2];
		const float2 wlo = float2(d * float(int(kvalues_nvfp4[q0 & 0x0Fu])),
					  d * float(int(kvalues_nvfp4[q1 & 0x0Fu])));
		const float2 whi = float2(d * float(int(kvalues_nvfp4[q0 >> 4])),
					  d * float(int(kvalues_nvfp4[q1 >> 4])));
		const ulong idx0 = ulong(b) * 32ul + l2;
		const ulong idx1 = idx0 + 16ul;
		s0 += dot(*(device const float2 *)(x0 + idx0), wlo) + dot(*(device const float2 *)(x0 + idx1), whi);
		s1 += dot(*(device const float2 *)(x1 + idx0), wlo) + dot(*(device const float2 *)(x1 + idx1), whi);
		s2 += dot(*(device const float2 *)(x2 + idx0), wlo) + dot(*(device const float2 *)(x2 + idx1), whi);
		s3 += dot(*(device const float2 *)(x3 + idx0), wlo) + dot(*(device const float2 *)(x3 + idx1), whi);
	}
	for (uint b = b0; b < nb; b++) {
		if (lane < 16u) {
			device const uchar *blk = wr + ulong(b) * 17ul;
			const float d = ggml_e8m0_to_fp32_half(uint(blk[0]));
			const uchar q = blk[1u + lane];
			const float w0 = d * float(int(kvalues_nvfp4[q & 0x0Fu]));
			const float w1 = d * float(int(kvalues_nvfp4[q >> 4]));
			const ulong idx0 = ulong(b) * 32ul + lane;
			const ulong idx1 = idx0 + 16ul;
			s0 += x0[idx0] * w0 + x0[idx1] * w1;
			s1 += x1[idx0] * w0 + x1[idx1] * w1;
			s2 += x2[idx0] * w0 + x2[idx1] * w1;
			s3 += x3[idx0] * w0 + x3[idx1] * w1;
		}
	}
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_iq4_nl(device const float   *X       [[buffer(0)]],
			  device const uchar   *W       [[buffer(1)]],
			  device const float   *bias    [[buffer(2)]],
			  device float         *Y       [[buffer(3)]],
			  constant MatmulParams &p      [[buffer(4)]],
			  device const float   *w_scale [[buffer(5)]],
			  uint2 tgid                    [[threadgroup_position_in_grid]],
			  uint  sg                      [[simdgroup_index_in_threadgroup]],
			  uint  lane                    [[thread_index_in_simdgroup]],
			  uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_IQ4_NL>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q5_0(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);
	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q5_0>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q5_1(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q5_1>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q8_0(device const float   *X       [[buffer(0)]],
			device const uchar   *W       [[buffer(1)]],
			device const float   *bias    [[buffer(2)]],
			device float         *Y       [[buffer(3)]],
			constant MatmulParams &p      [[buffer(4)]],
			device const float   *w_scale [[buffer(5)]],
			uint2 tgid                    [[threadgroup_position_in_grid]],
			uint  sg                      [[simdgroup_index_in_threadgroup]],
			uint  lane                    [[thread_index_in_simdgroup]],
			uint  n_sg                    [[simdgroups_per_threadgroup]])
{
	const uint r  = tgid.x * n_sg + sg;
	const uint t0 = tgid.y * MATMUL_TILE_T;
	if (r >= p.R || t0 >= p.n_tokens)
		return;
	const uint nt = min(MATMUL_TILE_T, p.n_tokens - t0);
	const ulong K = ulong(p.K);
	const float gs = (p.has_scale != 0u) ? w_scale[0] : 1.0f;
	device const float *x0 = X + ulong(t0) * K;
	device const uchar *wr = W + ulong(r) * ulong(p.row_bytes);

	if (nt == 1u) {
		const float total = dot_quant_row_simd<GGML_Q8_0>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

#endif /* CINDER_ENGINE_QUANT_GGML_GEMV_METAL */
