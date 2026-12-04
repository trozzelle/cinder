/*
 * Cinder Stage 2b.1 / 2b.2: engine/ggml_dequant.cpp
 *
 * Shared GGML dequantization (F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K,
 * Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S, IQ4_XS, NVFP4) and tensor
 * validation helpers.
 */

#include "ggml_dequant.h"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <utility>

namespace cinder {
namespace {

/*
 * Upstream ggml (ggml-common.h) codebooks for IQ3_XXS and IQ3_S, kept
 * bit-for-bit. A grid entry packs four unsigned byte magnitudes with byte 0
 * in the low bits; ksigns_iq2xs expands a 7-bit index into eight sign bits
 * (bit 7 is the even-parity bit).
 */
constexpr uint8_t ksigns_iq2xs[128] = {
	  0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
	144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
	160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
	 48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
	192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
	 80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
	 96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
	240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

constexpr uint32_t iq3xxs_grid[256] = {
	0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
	0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
	0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
	0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
	0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
	0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
	0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
	0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
	0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
	0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
	0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
	0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
	0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
	0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
	0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
	0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
	0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
	0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
	0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
	0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
	0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
	0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
	0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
	0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
	0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
	0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
	0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
	0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
	0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
	0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
	0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
	0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

constexpr uint32_t iq3s_grid[512] = {
	0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
	0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
	0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
	0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
	0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
	0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
	0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
	0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
	0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
	0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
	0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
	0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
	0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
	0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
	0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
	0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
	0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
	0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
	0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
	0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
	0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
	0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
	0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
	0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
	0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
	0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
	0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
	0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
	0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
	0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
	0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
	0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
	0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
	0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
	0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
	0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
	0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
	0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
	0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
	0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
	0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
	0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
	0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
	0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
	0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
	0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
	0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
	0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
	0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
	0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
	0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
	0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
	0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
	0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
	0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
	0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
	0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
	0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
	0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
	0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
	0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
	0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
	0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
	0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

/*
 * K-/I-quant super-block decoders: one 256-element block of ggml_type_size()
 * bytes in, 256 floats out. Layouts and arithmetic follow upstream ggml
 * (dequantize_row_* in ggml-quants.c); block payloads are only touched through
 * byte loads and the explicit little-endian helpers, so no unaligned access
 * can occur.
 */
constexpr uint64_t kSuperBlockElems = 256u;

/* Q2_K: scales[16] (low nibble: scale, high nibble: min) | qs[64] | fp16 d | fp16 dmin */
void dequant_block_q2_k(const uint8_t *blk, float *y)
{
	const uint8_t *scales = blk;
	const uint8_t *q      = blk + 16;
	const float d    = f16_to_f32(read_u16_le(blk + 80));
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
	const uint8_t *hm  = blk;
	const uint8_t *q   = blk + 32;
	const uint8_t *raw = blk + 96;
	const float d_all = f16_to_f32(read_u16_le(blk + 108));

	/* Low 4 bits of scales 0..7 / 8..15 sit in the low / high nibbles of raw[0..7];
	 * the top 2 bits of every 4-scale group are packed in raw[8..11]. */
	int scales[16];
	for (int j = 0; j < 4; j++) {
		const int top = raw[8 + j];
		scales[j]      = (raw[j] & 0x0F)     | (((top >> 0) & 3) << 4);
		scales[4 + j]  = (raw[4 + j] & 0x0F) | (((top >> 2) & 3) << 4);
		scales[8 + j]  = (raw[j] >> 4)       | (((top >> 4) & 3) << 4);
		scales[12 + j] = (raw[4 + j] >> 4)   | (((top >> 6) & 3) << 4);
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
	const uint8_t *qs     = blk + 2;
	const uint8_t *qh     = blk + 66;
	const uint8_t *signs  = blk + 74;
	const uint8_t *scales = blk + 106;

	for (int ib32 = 0; ib32 < 8; ib32 += 2) {
		const float db1 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] & 0x0F));
		const float db2 = d * static_cast<float>(1 + 2 * (scales[ib32 / 2] >> 4));
		for (int half = 0; half < 2; half++) {
			const float db = (half == 0) ? db1 : db2;
			const uint32_t high = qh[half];
			for (int l = 0; l < 4; l++) {
				const uint32_t grid1 = iq3s_grid[qs[2 * l + 0] | ((high << (8 - 2 * l)) & 256u)];
				const uint32_t grid2 = iq3s_grid[qs[2 * l + 1] | ((high << (7 - 2 * l)) & 256u)];
				for (int j = 0; j < 4; j++) {
					y[j + 0] = db * static_cast<float>((grid1 >> (8 * j)) & 0xFFu) *
						   ((signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f);
					y[j + 4] = db * static_cast<float>((grid2 >> (8 * j)) & 0xFFu) *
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
	const uint8_t *qs       = blk + 8;

	for (int ib = 0; ib < 8; ib++) {
		const int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
			       (static_cast<int>((scales_h >> (2 * ib)) & 3u) << 4);
		const float dl = d * static_cast<float>(ls - 32);
		for (int j = 0; j < 16; j++) {
			y[j + 0]  = dl * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0Fu]);
			y[j + 16] = dl * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
		}
		y  += 32;
		qs += 16;
	}
}

using SuperBlockFn = void (*)(const uint8_t *blk, float *out);

void dequant_super_blocks(GgmlType type,
			  SuperBlockFn fn,
			  const uint8_t *row_ptr,
			  uint64_t ne0,
			  float *out)
{
	const size_t block_bytes = ggml_type_size(type);
	const uint64_t nb = ne0 / kSuperBlockElems;
	for (uint64_t b = 0; b < nb; b++)
		fn(row_ptr + b * block_bytes, out + b * kSuperBlockElems);
}

} /* namespace */

void dequantize_row(GgmlType type, const uint8_t *row_ptr, uint64_t ne0, float *out)
{
	switch (type) {
	case GgmlType::F32:
		std::memcpy(out, row_ptr, static_cast<size_t>(ne0) * sizeof(float));
		return;

	case GgmlType::F16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = f16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;

	case GgmlType::BF16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = bf16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;

	case GgmlType::Q4_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				const int q0 = static_cast<int>(qs[l] & 0x0Fu) - 8;
				const int q1 = static_cast<int>(qs[l] >> 4) - 8;
				dst[l]      = d * static_cast<float>(q0);
				dst[l + 16] = d * static_cast<float>(q1);
			}
		}
		return;
	}

	case GgmlType::Q5_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 22u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t *qs = blk + 6u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const int q0 = static_cast<int>((qs[l] & 0x0Fu) | xh0) - 16;
				const int q1 = static_cast<int>((qs[l] >> 4) | xh1) - 16;
				dst[l]      = d * static_cast<float>(q0);
				dst[l + 16] = d * static_cast<float>(q1);
			}
		}
		return;
	}

	case GgmlType::Q5_1: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 24u;
			const float d = f16_to_f32(read_u16_le(blk));
			const float m = f16_to_f32(read_u16_le(blk + 2u));
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t *qs = blk + 8u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				const uint32_t xh0 = ((qh >> l) & 1u) << 4;
				const uint32_t xh1 = ((qh >> (l + 16)) & 1u) << 4;
				const uint32_t q0 = (qs[l] & 0x0Fu) | xh0;
				const uint32_t q1 = (qs[l] >> 4) | xh1;
				dst[l]      = d * static_cast<float>(q0) + m;
				dst[l + 16] = d * static_cast<float>(q1) + m;
			}
		}
		return;
	}

	case GgmlType::IQ4_NL: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 18u;
			const float d = f16_to_f32(read_u16_le(blk));
			const uint8_t *qs = blk + 2u;
			float *dst = out + b * 32u;
			for (int l = 0; l < 16; l++) {
				dst[l]      = d * static_cast<float>(kvalues_iq4nl[qs[l] & 0x0Fu]);
				dst[l + 16] = d * static_cast<float>(kvalues_iq4nl[qs[l] >> 4]);
			}
		}
		return;
	}

	case GgmlType::NVFP4: {
		const uint64_t nb = ne0 / 64u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 36u;
			const uint8_t *qs = blk + 4u;
			float *dst = out + b * 64u;
			for (int s = 0; s < 4; s++) {
				const float d = ue4m3_to_f32(blk[s]);
				for (int j = 0; j < 8; j++) {
					const uint8_t q = qs[s * 8 + j];
					dst[s * 16 + j]     = static_cast<float>(kvalues_nvfp4[q & 0x0Fu]) * d;
					dst[s * 16 + j + 8] = static_cast<float>(kvalues_nvfp4[q >> 4]) * d;
				}
			}
		}
		return;
	}

	case GgmlType::Q8_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			float *dst = out + b * 32u;
			for (int i = 0; i < 32; i++)
				dst[i] = d * static_cast<float>(qs[i]);
		}
		return;
	}

	case GgmlType::Q4_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 144u;
			const float d    = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;
			float *dst = out + b * 256u;

			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j,     scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++)
					y[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
				for (int l = 0; l < 32; l++)
					y[32 + l] = d2 * static_cast<float>(q[l] >> 4) - min2;
			}
		}
		return;
	}

	case GgmlType::Q5_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk    = row_ptr + b * 176u;
			const float d         = f16_to_f32(read_u16_le(blk));
			const float dmin      = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;
			float *dst = out + b * 256u;

			uint8_t u1 = 1u;
			uint8_t u2 = 2u;
			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4(2 * j,     scales, sc0, m0);
				get_scale_min_k4(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++) {
					const uint8_t q1 = static_cast<uint8_t>(
						(q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
					y[l] = d1 * static_cast<float>(q1) - min1;
				}
				for (int l = 0; l < 32; l++) {
					const uint8_t q2 = static_cast<uint8_t>(
						(q[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
					y[32 + l] = d2 * static_cast<float>(q2) - min2;
				}
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		return;
	}

	case GgmlType::Q6_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 210u;
			const uint8_t *ql = blk;
			const uint8_t *qh = blk + 128u;
			const auto *sc = reinterpret_cast<const int8_t *>(blk + 192u);
			const float d = f16_to_f32(read_u16_le(blk + 208u));
			float *dst = out + b * 256u;

			for (int n = 0; n < 2; n++) {
				const uint8_t *qlp = ql + n * 64;
				const uint8_t *qhp = qh + n * 32;
				const int8_t  *scp = sc + n * 8;
				float *y = dst + n * 128;

				for (int l = 0; l < 32; l++) {
					const int is = l / 16;
					const int q1 = static_cast<int>((qlp[l + 0] & 0x0Fu) |
									(((qhp[l] >> 0) & 3u) << 4)) - 32;
					const int q2 = static_cast<int>((qlp[l + 32] & 0x0Fu) |
									(((qhp[l] >> 2) & 3u) << 4)) - 32;
					const int q3 = static_cast<int>((qlp[l + 0] >> 4) |
									(((qhp[l] >> 4) & 3u) << 4)) - 32;
					const int q4 = static_cast<int>((qlp[l + 32] >> 4) |
									(((qhp[l] >> 6) & 3u) << 4)) - 32;

					y[l + 0]  = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
					y[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
					y[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
					y[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
				}
			}
		}
		return;
	}

	case GgmlType::Q2_K:
		dequant_super_blocks(type, &dequant_block_q2_k, row_ptr, ne0, out);
		return;

	case GgmlType::Q3_K:
		dequant_super_blocks(type, &dequant_block_q3_k, row_ptr, ne0, out);
		return;

	case GgmlType::IQ3_XXS:
		dequant_super_blocks(type, &dequant_block_iq3_xxs, row_ptr, ne0, out);
		return;

	case GgmlType::IQ3_S:
		dequant_super_blocks(type, &dequant_block_iq3_s, row_ptr, ne0, out);
		return;

	case GgmlType::IQ4_XS:
		dequant_super_blocks(type, &dequant_block_iq4_xs, row_ptr, ne0, out);
		return;

	default:
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
}

int load_tensor_f32(const TensorView *tv, std::vector<float> &out)
{
	if (!tv || tv->format != WeightFormat::GgmlBlock || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	const uint64_t ne0 = tv->dims[0];
	const uint64_t nelements = tv->nelements();
	if (ne0 == 0u || (nelements % ne0) != 0u)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, ne0);
	const uint64_t nrows = nelements / ne0;
	if (row_bytes == 0u || nrows * row_bytes > tv->nbytes)
		return -EINVAL;

	out.resize(static_cast<size_t>(nelements));
	for (uint64_t r = 0; r < nrows; r++)
		dequantize_row(tv->type, tv->data + r * row_bytes, ne0, out.data() + r * ne0);
	return 0;
}

int validate_matrix_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	if (tv->ndims < 2u || tv->dims[0] != expected_in || tv->dims[1] != expected_out)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, tv->dims[0]);
	uint64_t total_bytes = 0u;
	if (row_bytes == 0u ||
	    __builtin_mul_overflow(tv->dims[1], static_cast<uint64_t>(row_bytes), &total_bytes) ||
	    total_bytes > tv->nbytes)
		return -EINVAL;
	return 0;
}

int validate_expert_tensor(const TensorView *tv,
			   uint64_t expected_in,
			   uint64_t expected_out,
			   uint64_t expected_experts)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	if (tv->ndims < 3u ||
	    tv->dims[0] != expected_in ||
	    tv->dims[1] != expected_out ||
	    tv->dims[2] != expected_experts)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, expected_in);
	uint64_t exp_bytes = 0u;
	uint64_t total_bytes = 0u;
	if (row_bytes == 0u ||
	    __builtin_mul_overflow(expected_out, static_cast<uint64_t>(row_bytes), &exp_bytes) ||
	    __builtin_mul_overflow(exp_bytes, expected_experts, &total_bytes) ||
	    total_bytes > tv->nbytes)
		return -EINVAL;
	return 0;
}

int load_conv1d_weight_f32(const TensorView *conv,
			   uint32_t ssm_conv_kernel,
			   uint32_t ssm_qkv_dim,
			   std::vector<float> &out)
{
	if (!conv || ssm_conv_kernel == 0u || ssm_qkv_dim == 0u)
		return -EINVAL;

	std::vector<float> conv_raw;
	if (load_tensor_f32(conv, conv_raw) != 0 ||
	    conv_raw.size() != static_cast<size_t>(ssm_conv_kernel) * ssm_qkv_dim)
		return -EINVAL;

	if (conv->dims[0] == ssm_conv_kernel) {
		out = std::move(conv_raw);
		return 0;
	}
	if (conv->dims[0] == ssm_qkv_dim && conv->dims[1] == ssm_conv_kernel) {
		out.resize(conv_raw.size());
		for (uint32_t c = 0; c < ssm_qkv_dim; c++) {
			for (uint32_t m = 0; m < ssm_conv_kernel; m++) {
				out[static_cast<size_t>(c) * ssm_conv_kernel + m] =
					conv_raw[static_cast<size_t>(m) * ssm_qkv_dim + c];
			}
		}
		return 0;
	}
	return -EINVAL;
}

int gather_ple_ngram_embeddings(const ModelConfig &cfg,
				const std::vector<int32_t> &tok_hist,
				uint32_t pos,
				uint32_t n_tokens,
				size_t ple_layer_idx,
				GgmlType table_type,
				const uint8_t *table_data,
				uint64_t table_rows,
				size_t table_row_bytes,
				float table_scale,
				float *dst_out)
{
	if (!table_data || table_rows == 0u || table_row_bytes == 0u || !dst_out)
		return -EINVAL;
	if (pos > tok_hist.size() || n_tokens > tok_hist.size() - pos)
		return -EINVAL;

	const uint32_t ngram   = cfg.ple_ngram_size;
	const uint32_t h_per_n = cfg.ple_heads_per_ngram;
	const uint32_t n_heads = cfg.ple_n_heads;
	const uint32_t hdim    = cfg.ple_head_dim;
	if (ngram < 2u || h_per_n == 0u || n_heads == 0u || hdim == 0u)
		return -EINVAL;

	const size_t n_pl    = cfg.ple_layers.empty() ? 1u : cfg.ple_layers.size();
	const bool has_eos   = (cfg.ple_eos_token_id >= 0);
	const int32_t eos    = has_eos ? cfg.ple_eos_token_id : 0;
	const int32_t img_id = cfg.ple_image_token_id;
	const size_t emb_dim = static_cast<size_t>(n_heads) * hdim;

	std::memset(dst_out, 0, static_cast<size_t>(n_tokens) * emb_dim * sizeof(float));
	std::vector<int32_t> ctx(ngram);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t p = pos + t;
		ctx[0] = tok_hist[p];
		bool cut = false;
		for (uint32_t s = 1u; s < ngram; s++) {
			if (cut || p < s) {
				cut = true;
				ctx[s] = eos;
			} else {
				const int32_t prev = tok_hist[p - s];
				if ((has_eos && prev == eos) || (img_id >= 0 && prev == img_id)) {
					cut = true;
					ctx[s] = eos;
				} else {
					ctx[s] = prev;
				}
			}
		}

		float *tok_dst = dst_out + static_cast<size_t>(t) * emb_dim;
		for (uint32_t n = 2u; n <= ngram; n++) {
			for (uint32_t k = 0u; k < h_per_n; k++) {
				const uint32_t h_i = (n - 2u) * h_per_n + k;
				if (h_i >= n_heads)
					break;

				size_t m_base = 0u;
				if (cfg.ple_layer_multipliers.size() == n_pl * n_heads * ngram)
					m_base = (ple_layer_idx * n_heads + h_i) * ngram;
				else if (cfg.ple_layer_multipliers.size() == n_pl * ngram)
					m_base = ple_layer_idx * ngram;
				else if (cfg.ple_layer_multipliers.size() == static_cast<size_t>(n_heads) * ngram)
					m_base = static_cast<size_t>(h_i) * ngram;

				uint64_t mixed = 0u;
				for (uint32_t j = 0u; j < n; j++) {
					const uint64_t mult_j =
						(m_base + j < cfg.ple_layer_multipliers.size())
							? cfg.ple_layer_multipliers[m_base + j]
							: 1u;
					mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx[j])) * mult_j;
				}

				uint32_t hv = 1u;
				if (cfg.ple_head_vocab_sizes.size() == n_pl * n_heads)
					hv = cfg.ple_head_vocab_sizes[ple_layer_idx * n_heads + h_i];
				else if (h_i < cfg.ple_head_vocab_sizes.size())
					hv = cfg.ple_head_vocab_sizes[h_i];
				if (hv == 0u)
					hv = 1u;

				uint32_t ho = 0u;
				if (cfg.ple_head_offsets.size() == n_pl * n_heads)
					ho = cfg.ple_head_offsets[ple_layer_idx * n_heads + h_i];
				else if (h_i < cfg.ple_head_offsets.size())
					ho = cfg.ple_head_offsets[h_i];

				const uint64_t row = (mixed % static_cast<uint64_t>(hv)) +
						     static_cast<uint64_t>(ho);
				if (row >= table_rows)
					return -EINVAL;

				float *h_dst = tok_dst + static_cast<size_t>(h_i) * hdim;
				dequantize_row(table_type,
					       table_data + static_cast<size_t>(row) * table_row_bytes,
					       hdim, h_dst);
				if (table_scale != 1.0f) {
					for (uint32_t d = 0u; d < hdim; d++)
						h_dst[d] *= table_scale;
				}
			}
		}
	}
	return 0;
}

} /* namespace cinder */
