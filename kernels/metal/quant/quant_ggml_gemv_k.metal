/*
 * Cinder: kernels/metal/quant/quant_ggml_gemv_k.metal
 *
 * GGML K-quant / I-quant / ternary matmul kernels & sparse-block GEMV for Metal 3.1.
 */
#ifndef CINDER_ENGINE_QUANT_GGML_GEMV_K_METAL
#define CINDER_ENGINE_QUANT_GGML_GEMV_K_METAL

kernel void matmul_q4_k(device const float   *X       [[buffer(0)]],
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
		const float total = dot_quant_row_simd<GGML_Q4_K>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q5_k(device const float   *X       [[buffer(0)]],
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
		const float total = dot_quant_row_simd<GGML_Q5_K>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_q6_k(device const float   *X       [[buffer(0)]],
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
		const float total = dot_quant_row_simd<GGML_Q6_K>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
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
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

kernel void matmul_nvfp4(device const float   *X       [[buffer(0)]],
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
		const float total = dot_quant_row_simd<GGML_NVFP4>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb     = p.K >> 6;
	const uint lane_b = lane >> 3;
	const uint w      = lane & 7u;
	const uint s      = w >> 1;
	const uint e0     = s * 16u + (w & 1u) * 4u;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b0 = 0u; b0 < nb; b0 += 4u) {
		const uint b = b0 + lane_b;
		if (b < nb) {
			device const uchar *blk = wr + ulong(b) * 36ul;
			const float d = ue4m3_to_f32(uint(blk[s]));
			const uint q = *(device const uint *)(blk + 4u + w * 4u);
			const float4 wlo = d * float4(float(kvalues_nvfp4[q & 0xFu]),
						      float(kvalues_nvfp4[(q >> 8) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 16) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 24) & 0xFu]));
			const float4 whi = d * float4(float(kvalues_nvfp4[(q >> 4) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 12) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 20) & 0xFu]),
						      float(kvalues_nvfp4[(q >> 28) & 0xFu]));
			const ulong idx = ulong(b) * 64ul + e0;
			s0 += dot(*(device const float4 *)(x0 + idx), wlo) + dot(*(device const float4 *)(x0 + idx + 8ul), whi);
			s1 += dot(*(device const float4 *)(x1 + idx), wlo) + dot(*(device const float4 *)(x1 + idx + 8ul), whi);
			s2 += dot(*(device const float4 *)(x2 + idx), wlo) + dot(*(device const float4 *)(x2 + idx + 8ul), whi);
			s3 += dot(*(device const float4 *)(x3 + idx), wlo) + dot(*(device const float4 *)(x3 + idx + 8ul), whi);
		}
	}
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

/*
 * Low-bit 256-element super-block scalar matmul, one output row per simdgroup: a single
 * token takes the GEMV dot product; up to MATMUL_TILE_T tokens share every decoded slice.
 */
template <uint QTYPE, uint BLK_BYTES>
inline void matmul_ggml_super_impl(device const float   *X,
				   device const uchar   *W,
				   device const float   *bias,
				   device float         *Y,
				   constant MatmulParams &p,
				   device const float   *w_scale,
				   uint2                 tgid,
				   uint                  sg,
				   uint                  lane,
				   uint                  n_sg)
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
		const float total = dot_quant_row_simd<QTYPE>(x0, wr, p.K, lane);
		ggml_matmul_epilogue1(Y, bias, p, r, t0, lane, total, gs);
		return;
	}

	device const float *x1 = X + ulong(t0 + (nt > 1u ? 1u : 0u)) * K;
	device const float *x2 = X + ulong(t0 + (nt > 2u ? 2u : 0u)) * K;
	device const float *x3 = X + ulong(t0 + (nt > 3u ? 3u : 0u)) * K;
	const uint nb = p.K >> 8;

	float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
	for (uint b = 0u; b < nb; b++) {
		float4 wa, wb;
		ggml_lane_decode8<QTYPE>(wr + ulong(b) * ulong(BLK_BYTES), lane, wa, wb);
		const ulong idx = ulong(b) * 256ul + lane * 8u;
		s0 += dot(*(device const float4 *)(x0 + idx), wa) + dot(*(device const float4 *)(x0 + idx + 4ul), wb);
		s1 += dot(*(device const float4 *)(x1 + idx), wa) + dot(*(device const float4 *)(x1 + idx + 4ul), wb);
		s2 += dot(*(device const float4 *)(x2 + idx), wa) + dot(*(device const float4 *)(x2 + idx + 4ul), wb);
		s3 += dot(*(device const float4 *)(x3 + idx), wa) + dot(*(device const float4 *)(x3 + idx + 4ul), wb);
	}
	ggml_matmul_epilogue4(Y, bias, p, r, t0, nt, lane, s0, s1, s2, s3, gs);
}

#define DEFINE_MATMUL_GGML_SUPER_KERNEL(NAME, QTYPE, BLK_BYTES)                                  \
kernel void NAME(device const float   *X       [[buffer(0)]],                                    \
		 device const uchar   *W       [[buffer(1)]],                                    \
		 device const float   *bias    [[buffer(2)]],                                    \
		 device float         *Y       [[buffer(3)]],                                    \
		 constant MatmulParams &p      [[buffer(4)]],                                    \
		 device const float   *w_scale [[buffer(5)]],                                    \
		 uint2 tgid                    [[threadgroup_position_in_grid]],                \
		 uint  sg                      [[simdgroup_index_in_threadgroup]],              \
		 uint  lane                    [[thread_index_in_simdgroup]],                   \
		 uint  n_sg                    [[simdgroups_per_threadgroup]])                  \
{                                                                                                \
	matmul_ggml_super_impl<QTYPE, BLK_BYTES>(X, W, bias, Y, p, w_scale, tgid, sg, lane, n_sg); \
}

DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_q2_k,    GGML_Q2_K,    84u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_q3_k,    GGML_Q3_K,    110u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq3_xxs, GGML_IQ3_XXS, 98u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq3_s,   GGML_IQ3_S,   110u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq4_xs,  GGML_IQ4_XS,  136u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq2_xxs, GGML_IQ2_XXS, 66u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq2_xs,  GGML_IQ2_XS,  74u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq1_s,   GGML_IQ1_S,   50u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq2_s,   GGML_IQ2_S,   82u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_iq1_m,   GGML_IQ1_M,   56u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_tq1_0,   GGML_TQ1_0,   54u)
DEFINE_MATMUL_GGML_SUPER_KERNEL(matmul_tq2_0,   GGML_TQ2_0,   66u)

/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), TG: (128, 1, 1)                   */
/*   128 rows/block split across 32 sub-tiles * 4 simdgroups/TG.              */
/* -------------------------------------------------------------------------- */

kernel void matmul_ggml_blocks(device const float          *X            [[buffer(0)]],
			       device const uchar          *W            [[buffer(1)]],
			       device float                *Y            [[buffer(2)]],
			       device const uchar          *block_flags  [[buffer(3)]],
			       device const uint           *block_ids    [[buffer(4)]],
			       device const uint           *block_counts [[buffer(5)]],
			       device const float          *gs_buf       [[buffer(6)]],
			       constant MatmulBlocksParams &p            [[buffer(7)]],
			       uint2 tgid [[threadgroup_position_in_grid]],
			       uint  sg   [[simdgroup_index_in_threadgroup]],
			       uint  lane [[thread_index_in_simdgroup]])
{
	const uint slot       = tgid.x >> 5;
	const uint sub        = tgid.x & 31u;
	const uint t          = tgid.y;
	const uint row_in_blk = (sub << 2) + sg;
	if (t >= p.n_tokens)
		return;

	uint  blk     = slot;
	ulong out_idx = 0ul;
	if (p.use_ids != 0u) {
		if (slot >= p.max_hot_blocks)
			return;
		out_idx = ulong(t) * ulong(p.y_stride_floats) +
			  ulong(slot) * 128ul + ulong(row_in_blk);
		if (slot >= block_counts[t]) {
			if (lane == 0u)
				Y[out_idx] = -INFINITY;
			return;
		}
		blk = block_ids[ulong(t) * ulong(p.max_hot_blocks) + slot];
	} else {
		if (slot >= p.n_blocks)
			return;
		if (block_flags[ulong(t) * ulong(p.n_blocks) + slot] == 0u)
			return;
		out_idx = ulong(t) * ulong(p.y_stride_floats) +
			  (ulong(blk) << 7) + ulong(row_in_blk);
	}

	const uint r = (blk << 7) + row_in_blk;
	if (r >= p.R) {
		if (p.use_ids != 0u && lane == 0u)
			Y[out_idx] = -INFINITY;
		return;
	}

	device const float *xt  = X + ulong(t) * ulong(p.K);
	device const uchar *wr  = W + ulong(r) * ulong(p.w_row_bytes);
	const float         gs  = (p.flags != 0u) ? gs_buf[0] : 1.0f;
	const float         dot = dot_quant_row_any(p.qtype, xt, wr, p.K, lane) * gs;
	if (lane == 0u)
		Y[out_idx] = dot;
}

#endif /* CINDER_ENGINE_QUANT_GGML_GEMV_K_METAL */
