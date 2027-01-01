/*
 * Cinder: quant/ggml_dequant_superblocks.cpp
 *
 * K-/I-/T-quant 256-element super-block decoders for GGML dequantization.
 */

#include "quant/internal/ggml_dequant_internal.h"
#include "quant/ggml_dequant.h"

namespace cinder::ggml_dequant_detail
{

/*
 * K-/I-quant super-block decoders: one 256-element block of ggml_type_size()
 * bytes in, 256 floats out. Layouts and arithmetic follow upstream ggml
 * (dequantize_row_* in ggml-quants.c); block payloads are only touched through
 * byte loads and the explicit little-endian helpers, so no unaligned access
 * can occur.
 */

/* Q2_K: scales[16] (low nibble: scale, high nibble: min) | qs[64] | fp16 d | fp16 dmin */
void dequant_block_q2_k(const uint8_t *blk, float *y)
{
	const uint8_t *scales = blk;
	const uint8_t *q = blk + 16;
	const float d = f16_to_f32(read_u16_le(blk + 80));
	const float dmin = f16_to_f32(read_u16_le(blk + 82));

	int is = 0;
	for (int n = 0; n < 256; n += 128) {
		int shift = 0;
		for (int j = 0; j < 4; j++) {
			for (int half = 0; half < 2; half++) {
				const uint8_t sc = scales[is++];
				const float dl = d * static_cast<float>(sc & 0x0Fu);
				const float ml = dmin * static_cast<float>(sc >> 4);
				const uint8_t *qp = q + 16 * half;
				for (int l = 0; l < 16; l++)
					*y++ = dl * static_cast<float>((qp[l] >> shift) & 3) - ml;
			}
			shift += 2;
		}
		q += 32;
	}
}

/* Q3_K: hmask[32] | qs[64] | scales[12] (16 x 6-bit, biased by 32) | fp16 d */
void dequant_block_q3_k(const uint8_t *blk, float *y)
{
	const uint8_t *hm = blk;
	const uint8_t *q = blk + 32;
	const uint8_t *raw = blk + 96;
	const float d_all = f16_to_f32(read_u16_le(blk + 108));

	/* Low 4 bits of scales 0..7 / 8..15 sit in the low / high nibbles of raw[0..7];
	 * the top 2 bits of every 4-scale group are packed in raw[8..11]. */
	int scales[16];
	for (int j = 0; j < 4; j++) {
		const int top = raw[8 + j];
		scales[j] = (raw[j] & 0x0F) | (((top >> 0) & 3) << 4);
		scales[4 + j] = (raw[4 + j] & 0x0F) | (((top >> 2) & 3) << 4);
		scales[8 + j] = (raw[j] >> 4) | (((top >> 4) & 3) << 4);
		scales[12 + j] = (raw[4 + j] >> 4) | (((top >> 6) & 3) << 4);
	}

	int is = 0;
	uint8_t m = 1;
	for (int n = 0; n < 256; n += 128) {
		int shift = 0;
		for (int j = 0; j < 4; j++) {
			for (int half = 0; half < 2; half++) {
				const float dl = d_all * static_cast<float>(scales[is++] - 32);
				const uint8_t *qp = q + 16 * half;
				const uint8_t *hp = hm + 16 * half;
				for (int l = 0; l < 16; l++) {
					const int low = (qp[l] >> shift) & 3;
					*y++ = dl * static_cast<float>(low - ((hp[l] & m) ? 0 : 4));
				}
			}
			shift += 2;
			m = static_cast<uint8_t>(m << 1);
		}
		q += 32;
	}
}

/* IQ3_XXS: fp16 d | qs[64] (codebook indices) | 8 x u32 {4 x 7-bit sign index, 4-bit scale} */
void dequant_block_iq3_xxs(const uint8_t *blk, float *y)
{
	const float d = f16_to_f32(read_u16_le(blk));
	const uint8_t *qs = blk + 2;
	const uint8_t *scales_and_signs = qs + 64;

	for (int ib32 = 0; ib32 < 8; ib32++) {
		const uint32_t aux32 = read_u32_le(scales_and_signs + 4 * ib32);
		const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
		for (int l = 0; l < 4; l++) {
			const uint32_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
			const uint32_t grid1 = iq3xxs_grid[qs[2 * l + 0]];
			const uint32_t grid2 = iq3xxs_grid[qs[2 * l + 1]];
			for (int j = 0; j < 4; j++) {
				y[j + 0] = db * static_cast<float>((grid1 >> (8 * j)) & 0xFFu) *
				           ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
				y[j + 4] = db * static_cast<float>((grid2 >> (8 * j)) & 0xFFu) *
				           ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
			}
			y += 8;
		}
		qs += 8;
	}
}

/* IQ3_S: fp16 d | qs[64] | qh[8] (9th codebook-index bits) | signs[32] | scales[4] (8 x 4-bit) */
void dequant_block_iq3_s(const uint8_t *blk, float *y)
{
	const float d = f16_to_f32(read_u16_le(blk));
	const uint8_t *qs = blk + 2;
	const uint8_t *qh = blk + 66;
	const uint8_t *signs = blk + 74;
	const uint8_t *scales = blk + 106;

	for (int ib32 = 0; ib32 < 8; ib32 += 2) {
		const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0x0F));
		const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4));
		for (int half = 0; half < 2; half++) {
			const float db = (half == 0) ? db1 : db2;
			const uint32_t high = qh[half];
			for (int l = 0; l < 4; l++) {
				const uint32_t grid1 =
					iq3s_grid[qs[2 * l + 0] | ((high << (8 - 2 * l)) & 256u)];
				const uint32_t grid2 =
					iq3s_grid[qs[2 * l + 1] | ((high << (7 - 2 * l)) & 256u)];
				for (int j = 0; j < 4; j++) {
					y[j + 0] = db *
					           static_cast<float>((grid1 >> (8 * j)) & 0xFFu) *
					           ((signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f);
					y[j + 4] = db *
					           static_cast<float>((grid2 >> (8 * j)) & 0xFFu) *
					           ((signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f);
				}
				y += 8;
			}
			qs += 8;
			signs += 4;
		}
		qh += 2;
	}
}

/* IQ4_XS: fp16 d | u16 scales_h | scales_l[4] | qs[128] (4-bit indices into kvalues_iq4nl) */
void dequant_block_iq4_xs(const uint8_t *blk, float *y)
{
	const float d = f16_to_f32(read_u16_le(blk));
	const uint32_t scales_h = read_u16_le(blk + 2);
	const uint8_t *scales_l = blk + 4;
	const uint8_t *qs = blk + 8;

	for (int ib = 0; ib < 8; ib++) {
		const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
		               (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
		const float dl = d * static_cast<float>(ls - 32);
		for (int j = 0; j < 16; j++) {
			y[j + 0] = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0Fu]);
			y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
		}
		y += 32;
		qs += 16;
	}
}

/* IQ2_XXS: fp16 d | qs[32 u16] (8 sub-blocks of 8 B: 4 grid indices + 32-bit signs/scale) */
void dequant_block_iq2_xxs(const uint8_t *blk, float *y)
{
	const float d = f16_to_f32(read_u16_le(blk));
	const uint8_t *qs = blk + 2;
	for (int ib32 = 0; ib32 < 8; ib32++) {
		const uint32_t aux0 = read_u32_le(qs + 8 * ib32);
		const uint32_t aux1 = read_u32_le(qs + 8 * ib32 + 4);
		const float db = d * (0.5f + static_cast<float>(aux1 >> 28)) * 0.25f;
		for (int l = 0; l < 4; l++) {
			const uint64_t grid = iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
			const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
			for (int j = 0; j < 8; j++) {
				const float mag = static_cast<float>((grid >> (8 * j)) & 0xFFu);
				y[j] = db * mag * (((signs >> j) & 1u) ? -1.0f : 1.0f);
			}
			y += 8;
		}
	}
}

/* IQ2_XS: fp16 d | qs[32 u16] (low 9b grid, high 7b sign idx) | scales[8] */
void dequant_block_iq2_xs(const uint8_t *blk, float *y)
{
	const float d = f16_to_f32(read_u16_le(blk));
	const uint8_t *qs = blk + 2;
	const uint8_t *sc = blk + 66;
	for (int ib32 = 0; ib32 < 8; ib32++) {
		const float db0 = d * (0.5f + static_cast<float>(sc[ib32] & 0x0Fu)) * 0.25f;
		const float db1 = d * (0.5f + static_cast<float>(sc[ib32] >> 4)) * 0.25f;
		for (int l = 0; l < 4; l++) {
			const uint32_t q = read_u16_le(qs + 8 * ib32 + 2 * l);
			const uint64_t grid = iq2xs_grid[q & 511u];
			const uint8_t signs = ksigns_iq2xs[q >> 9];
			const float dl = (l < 2) ? db0 : db1;
			for (int j = 0; j < 8; j++) {
				const float mag = static_cast<float>((grid >> (8 * j)) & 0xFFu);
				y[j] = dl * mag * (((signs >> j) & 1u) ? -1.0f : 1.0f);
			}
			y += 8;
		}
	}
}

/* IQ2_S: fp16 d | qs[32] | signs[32] | qh[8] | scales[8] */
void dequant_block_iq2_s(const uint8_t *blk, float *y)
{
	const float d = f16_to_f32(read_u16_le(blk));
	const uint8_t *qs = blk + 2;
	const uint8_t *signs = blk + 34;
	const uint8_t *qh = blk + 66;
	const uint8_t *sc = blk + 74;
	for (int ib32 = 0; ib32 < 8; ib32++) {
		const float db0 = d * (0.5f + static_cast<float>(sc[ib32] & 0x0Fu)) * 0.25f;
		const float db1 = d * (0.5f + static_cast<float>(sc[ib32] >> 4)) * 0.25f;
		for (int l = 0; l < 4; l++) {
			const uint32_t idx =
				static_cast<uint32_t>(qs[l]) |
				((static_cast<uint32_t>(qh[ib32]) << (8 - 2 * l)) & 0x300u);
			const uint64_t grid = iq2s_grid[idx];
			const uint8_t sg = signs[l];
			const float dl = (l < 2) ? db0 : db1;
			for (int j = 0; j < 8; j++) {
				const float mag = static_cast<float>((grid >> (8 * j)) & 0xFFu);
				y[j] = dl * mag * (((sg >> j) & 1u) ? -1.0f : 1.0f);
			}
			y += 8;
		}
		qs += 4;
		signs += 4;
	}
}

/* IQ1_S: fp16 d | qs[32] | qh[8 u16] (4x3b grid high + 3b scale + 1b delta sign) */
void dequant_block_iq1_s(const uint8_t *blk, float *y)
{
	constexpr float kDelta = 0.125f;
	const float d = f16_to_f32(read_u16_le(blk));
	const uint8_t *qs = blk + 2;
	const uint8_t *qh = blk + 34;
	for (int ib = 0; ib < 8; ib++) {
		const uint32_t h = read_u16_le(qh + 2 * ib);
		const float dl = d * static_cast<float>(2u * ((h >> 12) & 7u) + 1u);
		const float delta = (h & 0x8000u) ? -kDelta : kDelta;
		for (int l = 0; l < 4; l++) {
			const uint32_t idx =
				static_cast<uint32_t>(qs[l]) | (((h >> (3 * l)) & 7u) << 8);
			const uint16_t gw = iq1s_grid_packed[idx];
			for (int j = 0; j < 8; j++) {
				const float g = static_cast<float>(
					static_cast<int>((gw >> (2 * j)) & 3u) - 1);
				y[j] = dl * (g + delta);
			}
			y += 8;
		}
		qs += 4;
	}
}

/* IQ1_M: qs[32] | qh[16] | scales[8] (4 u16 packing fp16 d in top nibbles + 3b sub-scales) */
void dequant_block_iq1_m(const uint8_t *blk, float *y)
{
	constexpr float kDelta = 0.125f;
	uint16_t sc[4];
	for (int k = 0; k < 4; k++)
		sc[k] = read_u16_le(blk + 48 + 2 * k);
	const uint16_t d_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
	                                             ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
	const float d = f16_to_f32(d_u16);
	const uint8_t *qs = blk;
	const uint8_t *qh = blk + 32;
	for (int ib = 0; ib < 8; ib++) {
		const uint32_t sw = sc[ib >> 1];
		const uint32_t shift = static_cast<uint32_t>(6 * (ib & 1));
		const float dl1 = d * static_cast<float>(2u * ((sw >> shift) & 7u) + 1u);
		const float dl2 = d * static_cast<float>(2u * ((sw >> (shift + 3u)) & 7u) + 1u);
		const uint32_t idx[4] = {
			static_cast<uint32_t>(qs[0]) |
				((static_cast<uint32_t>(qh[0]) << 8) & 0x700u),
			static_cast<uint32_t>(qs[1]) |
				((static_cast<uint32_t>(qh[0]) << 4) & 0x700u),
			static_cast<uint32_t>(qs[2]) |
				((static_cast<uint32_t>(qh[1]) << 8) & 0x700u),
			static_cast<uint32_t>(qs[3]) |
				((static_cast<uint32_t>(qh[1]) << 4) & 0x700u),
		};
		const float delta[4] = {
			(qh[0] & 0x08u) ? -kDelta : kDelta,
			(qh[0] & 0x80u) ? -kDelta : kDelta,
			(qh[1] & 0x08u) ? -kDelta : kDelta,
			(qh[1] & 0x80u) ? -kDelta : kDelta,
		};
		for (int l = 0; l < 4; l++) {
			const float dl = (l < 2) ? dl1 : dl2;
			const uint16_t gw = iq1s_grid_packed[idx[l]];
			for (int j = 0; j < 8; j++) {
				const float g = static_cast<float>(
					static_cast<int>((gw >> (2 * j)) & 3u) - 1);
				y[j] = dl * (g + delta[l]);
			}
			y += 8;
		}
		qs += 4;
		qh += 2;
	}
}

/* TQ1_0: qs[48] (base-3: 32B*5=160 + 16B*5=80) | qh[4] (4B*4=16) | fp16 d */
void dequant_block_tq1_0(const uint8_t *blk, float *y)
{
	constexpr uint8_t kPow3[5] = {1u, 3u, 9u, 27u, 81u};
	const uint8_t *qs = blk;
	const uint8_t *qh = blk + 48;
	const float d = f16_to_f32(read_u16_le(blk + 52));

	for (int n = 0; n < 5; n++) {
		for (int m = 0; m < 32; m++) {
			const uint8_t q = static_cast<uint8_t>(qs[m] * kPow3[n]);
			const int xi = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8);
			*y++ = static_cast<float>(xi - 1) * d;
		}
	}
	for (int n = 0; n < 5; n++) {
		for (int m = 0; m < 16; m++) {
			const uint8_t q = static_cast<uint8_t>(qs[32 + m] * kPow3[n]);
			const int xi = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8);
			*y++ = static_cast<float>(xi - 1) * d;
		}
	}
	for (int n = 0; n < 4; n++) {
		for (int j = 0; j < 4; j++) {
			const uint8_t q = static_cast<uint8_t>(qh[j] * kPow3[n]);
			const int xi = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8);
			*y++ = static_cast<float>(xi - 1) * d;
		}
	}
}

/* TQ2_0: qs[64] (2 groups of 32B, 4x2-bit ternary passes per group) | fp16 d */
void dequant_block_tq2_0(const uint8_t *blk, float *y)
{
	const uint8_t *qs = blk;
	const float d = f16_to_f32(read_u16_le(blk + 64));
	for (int j = 0; j < 64; j += 32) {
		for (int l = 0; l < 4; l++) {
			for (int m = 0; m < 32; m++) {
				const int q = static_cast<int>((qs[j + m] >> (l * 2)) & 3u);
				*y++ = static_cast<float>(q - 1) * d;
			}
		}
	}
}

void dequant_super_blocks(GgmlType type, SuperBlockFn fn, const uint8_t *row_ptr, uint64_t ne0,
                          float *out)
{
	const size_t block_bytes = ggml_type_size(type);
	const uint64_t nb = ne0 / kSuperBlockElems;
	for (uint64_t b = 0; b < nb; b++)
		fn(row_ptr + b * block_bytes, out + b * kSuperBlockElems);
}

} /* namespace cinder::ggml_dequant_detail */
