/*
 * Cinder: kernels/hip/quant/quant_ggml_embed.hip
 *
 * GGML token_embd dequantization lookup kernel (embed_lookup) for HIP/CUDA.
 */
#ifndef CINDER_QUANT_GGML_EMBED_HIP
#define CINDER_QUANT_GGML_EMBED_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize pure GGML token_embd rows -> FP32 [T, d_model] */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) (8 wave32 warps)             */
/*    If single_tok_id >= 0 (decode fast path), avoids host->device id copy.  */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void embed_lookup_row_raw(const uint8_t *row,
						     float         *dst,
						     uint32_t       d_model,
						     uint32_t       ggml_type,
						     uint32_t       tid,
						     uint32_t       tg_size,
						     uint32_t       warp,
						     uint32_t       lane,
						     uint32_t       n_warps)
{
	switch (ggml_type) {
	case GGML_F32: {
		const float *src = reinterpret_cast<const float *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = src[i];
		return;
	}
	case GGML_F16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = f16_bits_to_f32(src[i]);
		return;
	}
	case GGML_BF16: {
		const uint16_t *src = reinterpret_cast<const uint16_t *>(row);
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = bf16_bits_to_f32(src[i]);
		return;
	}
	case GGML_Q4_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 18ull;
				const float sc = read_f16_le(blk);
				const uint8_t q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8);
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			}
		}
		return;
	}
	case GGML_Q4_1: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 20ull;
				const float sc = read_f16_le(blk);
				const float mv = read_f16_le(blk + 2u);
				const uint8_t q = blk[4u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(q & 0x0Fu) + mv;
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(q >> 4) + mv;
			}
		}
		return;
	}
	case GGML_MXFP4: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 17ull;
				const float sc = ggml_e8m0_to_fp32_half(blk[0]);
				const uint8_t q = blk[1u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(kvalues_nvfp4[q >> 4]);
			}
		}
		return;
	}
	case GGML_IQ4_NL: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 18ull;
				const float sc = read_f16_le(blk);
				const uint8_t q = blk[2u + lane];
				dst[b * 32u + lane]       = sc * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu]));
				dst[b * 32u + 16u + lane] = sc * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			}
		}
		return;
	}
	case GGML_Q5_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 22ull;
				const float sc = read_f16_le(blk);
				const uint32_t qh = read_u32_le(blk + 2u);
				const uint8_t q = blk[6u + lane];
				const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f);
				dst[b * 32u + 16u + lane] = sc * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			}
		}
		return;
	}
	case GGML_Q5_1: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			if (lane < 16u) {
				const uint8_t *blk = row + static_cast<uint64_t>(b) * 24ull;
				const float sc = read_f16_le(blk);
				const float mv = read_f16_le(blk + 2u);
				const uint32_t qh = read_u32_le(blk + 4u);
				const uint8_t q = blk[8u + lane];
				const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
				dst[b * 32u + lane]       = sc * static_cast<float>((q & 0x0Fu) | xh0) + mv;
				dst[b * 32u + 16u + lane] = sc * static_cast<float>((q >> 4) | xh1) + mv;
			}
		}
		return;
	}
	case GGML_Q8_0: {
		const uint32_t nb = d_model >> 5;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 34ull;
			const float sc = read_f16_le(blk);
			const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
			dst[b * 32u + lane] = sc * static_cast<float>(q);
		}
		return;
	}
	case GGML_Q4_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 144ull;
			const float sc = read_f16_le(blk);
			const float dm = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q = qs[j * 32u + lane];
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q & 0x0Fu) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q >> 4)    - min2;
		}
		return;
	}
	case GGML_Q5_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_groups = nb * 4u;
		for (uint32_t gj = warp; gj < total_groups; gj += n_warps) {
			const uint32_t b = gj >> 2;
			const uint32_t j = gj & 3u;
			const uint8_t *blk    = row + static_cast<uint64_t>(b) * 176ull;
			const float sc        = read_f16_le(blk);
			const float dm        = read_f16_le(blk + 2u);
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;

			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const float d1   = sc * static_cast<float>(sc0);
			const float min1 = dm * static_cast<float>(m0);
			const float d2   = sc * static_cast<float>(sc1);
			const float min2 = dm * static_cast<float>(m1);

			const uint8_t q   = qs[j * 32u + lane];
			const uint8_t qhb = qh[lane];
			const uint8_t u1  = static_cast<uint8_t>(1u << (2u * j));
			const uint8_t u2  = static_cast<uint8_t>(2u << (2u * j));
			const uint32_t q1 = static_cast<uint32_t>(q & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(q >> 4)    + ((qhb & u2) ? 16u : 0u);
			const uint32_t base = b * 256u + j * 64u;
			dst[base + lane]       = d1 * static_cast<float>(q1) - min1;
			dst[base + 32u + lane] = d2 * static_cast<float>(q2) - min2;
		}
		return;
	}
	case GGML_Q6_K: {
		const uint32_t nb = d_model >> 8;
		const uint32_t total_halves = nb * 2u;
		const uint32_t is = lane >> 4;
		for (uint32_t hn = warp; hn < total_halves; hn += n_warps) {
			const uint32_t b = hn >> 1;
			const uint32_t n = hn & 1u;
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 210ull;
			const uint8_t *qlp = blk + n * 64u;
			const uint8_t *qhp = blk + 128u + n * 32u;
			const int8_t  *scp = reinterpret_cast<const int8_t *>(blk + 192u + n * 8u);
			const float sc = read_f16_le(blk + 208u);

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const uint32_t base = b * 256u + n * 128u;
			dst[base + lane +  0u] = sc * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			dst[base + lane + 32u] = sc * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			dst[base + lane + 64u] = sc * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			dst[base + lane + 96u] = sc * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
		}
		return;
	}
	case GGML_NVFP4: {
		const uint32_t nb = d_model >> 6;
		const uint32_t s  = lane >> 3;
		const uint32_t j  = lane & 7u;
		for (uint32_t b = warp; b < nb; b += n_warps) {
			const uint8_t *blk = row + static_cast<uint64_t>(b) * 36ull;
			const float d = ue4m3_to_f32(blk[s]);
			const uint32_t q = blk[4u + lane];
			dst[b * 64u + s * 16u + j]      = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
			dst[b * 64u + s * 16u + j + 8u] = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		}
		return;
	}
	case GGML_Q2_K:
		ggml_embed_super_row<GGML_Q2_K>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_Q3_K:
		ggml_embed_super_row<GGML_Q3_K>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ3_XXS:
		ggml_embed_super_row<GGML_IQ3_XXS>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ3_S:
		ggml_embed_super_row<GGML_IQ3_S>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ4_XS:
		ggml_embed_super_row<GGML_IQ4_XS>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ2_XXS:
		ggml_embed_super_row<GGML_IQ2_XXS>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ2_XS:
		ggml_embed_super_row<GGML_IQ2_XS>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ1_S:
		ggml_embed_super_row<GGML_IQ1_S>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ2_S:
		ggml_embed_super_row<GGML_IQ2_S>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_IQ1_M:
		ggml_embed_super_row<GGML_IQ1_M>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_TQ1_0:
		ggml_embed_super_row<GGML_TQ1_0>(row, dst, d_model, warp, lane, n_warps);
		return;
	case GGML_TQ2_0:
		ggml_embed_super_row<GGML_TQ2_0>(row, dst, d_model, warp, lane, n_warps);
		return;
	default:
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

extern "C" __global__ __launch_bounds__(256) void embed_lookup(const uint8_t *emb_w,
					const int32_t *token_ids,
					float         *out,
					uint32_t       n_tokens,
					uint32_t       d_model,
					uint32_t       row_bytes,
					uint32_t       ggml_type,
					int32_t        single_tok_id,
					const float   *gs_buf,
					uint32_t       has_gs)
{
	const uint32_t tgid    = blockIdx.x;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (tgid >= n_tokens)
		return;

	const uint32_t tok = (single_tok_id >= 0)
			     ? static_cast<uint32_t>(single_tok_id)
			     : static_cast<uint32_t>(token_ids[tgid]);
	const uint8_t *row = emb_w + static_cast<uint64_t>(tok) * static_cast<uint64_t>(row_bytes);
	float *dst = out + static_cast<uint64_t>(tgid) * static_cast<uint64_t>(d_model);

	embed_lookup_row_raw(row, dst, d_model, ggml_type, tid, tg_size, warp, lane, n_warps);
	if (has_gs != 0u) {
		__syncthreads();
		const float gs = gs_buf[0];
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] *= gs;
	}
}

#endif /* CINDER_QUANT_GGML_EMBED_HIP */
