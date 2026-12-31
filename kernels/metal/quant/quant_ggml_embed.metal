/*
 * Cinder: kernels/metal/quant/quant_ggml_embed.metal
 *
 * GGML token_embd dequantization lookup kernel (embed_lookup) for Metal 3.1.
 */
#ifndef CINDER_ENGINE_QUANT_GGML_EMBED_METAL
#define CINDER_ENGINE_QUANT_GGML_EMBED_METAL

/* Low-bit super-blocks: one super-block per simdgroup step, lane L writes elements [8L, 8L + 8). */
template <uint QTYPE, uint BLK_BYTES>
inline void ggml_embed_super(device const uchar *row,
			     device float       *dst,
			     uint                d,
			     uint                sg,
			     uint                lane,
			     uint                n_sg)
{
	const uint nb = d >> 8;
	for (uint b = sg; b < nb; b += n_sg) {
		float4 wa, wb;
		ggml_lane_decode8<QTYPE>(row + ulong(b) * ulong(BLK_BYTES), lane, wa, wb);
		device float4 *o = (device float4 *)(dst + ulong(b) * 256ul + lane * 8u);
		o[0] = wa;
		o[1] = wb;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize token_embd rows into FP32 [n_tokens, d_model]  */
/*    Grid: (n_tokens, 1, 1) threadgroups, 256 threads per threadgroup        */
/* -------------------------------------------------------------------------- */

inline void embed_lookup_raw(device const uchar *row,
			     device float       *dst,
			     uint                d,
			     uint                ggml_type,
			     uint                tid,
			     uint                tg_size,
			     uint                sg,
			     uint                lane,
			     uint                n_sg)
{
	switch (ggml_type) {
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
	case GGML_Q4_1: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 20ul;
				const half2 dm = *(device const half2 *)blk;
				const float sc = float(dm.x);
				const float mv = float(dm.y);
				const uchar q = blk[4u + lane];
				dst[b * 32u + lane]       = fma(sc, float(q & 0x0Fu), mv);
				dst[b * 32u + 16u + lane] = fma(sc, float(q >> 4), mv);
			}
		}
		return;
	}
	case GGML_MXFP4: {
		const uint nb = d >> 5;
		for (uint b = sg; b < nb; b += n_sg) {
			if (lane < 16u) {
				device const uchar *blk = row + ulong(b) * 17ul;
				const float sc = ggml_e8m0_to_fp32_half(uint(blk[0]));
				const uchar q = blk[1u + lane];
				dst[b * 32u + lane]       = sc * float(int(kvalues_nvfp4[q & 0x0Fu]));
				dst[b * 32u + 16u + lane] = sc * float(int(kvalues_nvfp4[q >> 4]));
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
	case GGML_NVFP4: {
		const uint nb = d >> 6;
		for (uint b = sg; b < nb; b += n_sg) {
			device const uchar *blk = row + ulong(b) * 36ul;
			for (uint e = lane; e < 64u; e += 32u) {
				const uint s = e >> 4;
				const uint r = e & 15u;
				const uint q = uint(blk[4u + s * 8u + (r & 7u)]);
				const uint nib = (r < 8u) ? (q & 0xFu) : (q >> 4);
				dst[b * 64u + e] = float(kvalues_nvfp4[nib]) * ue4m3_to_f32(uint(blk[s]));
			}
		}
		return;
	}
	case GGML_Q2_K:
		ggml_embed_super<GGML_Q2_K, 84u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_Q3_K:
		ggml_embed_super<GGML_Q3_K, 110u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ3_XXS:
		ggml_embed_super<GGML_IQ3_XXS, 98u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ3_S:
		ggml_embed_super<GGML_IQ3_S, 110u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ4_XS:
		ggml_embed_super<GGML_IQ4_XS, 136u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ2_XXS:
		ggml_embed_super<GGML_IQ2_XXS, 66u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ2_XS:
		ggml_embed_super<GGML_IQ2_XS, 74u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ1_S:
		ggml_embed_super<GGML_IQ1_S, 50u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ2_S:
		ggml_embed_super<GGML_IQ2_S, 82u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_IQ1_M:
		ggml_embed_super<GGML_IQ1_M, 56u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_TQ1_0:
		ggml_embed_super<GGML_TQ1_0, 54u>(row, dst, d, sg, lane, n_sg);
		return;
	case GGML_TQ2_0:
		ggml_embed_super<GGML_TQ2_0, 66u>(row, dst, d, sg, lane, n_sg);
		return;
	default:
		for (uint i = tid; i < d; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

kernel void embed_lookup(device const uchar  *emb_w     [[buffer(0)]],
			 device const int    *token_ids [[buffer(1)]],
			 device float        *out       [[buffer(2)]],
			 constant EmbedParams &p        [[buffer(3)]],
			 device const float  *emb_scale [[buffer(4)]],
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

	embed_lookup_raw(row, dst, d, p.ggml_type, tid, tg_size, sg, lane, n_sg);
	if (p.has_scale != 0u) {
		threadgroup_barrier(mem_flags::mem_device);
		const float gs = emb_scale[0];
		for (uint i = tid; i < d; i += tg_size)
			dst[i] *= gs;
	}
}

#endif /* CINDER_ENGINE_QUANT_GGML_EMBED_METAL */
