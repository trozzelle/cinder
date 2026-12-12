/*
 * Cinder: engine/kernels/quant_ggml.hip
 *
 * Pure 1-plane GGML block quantization HIP 7 kernels for AMD R9700 (gfx1201, Wave32):
 *   17 GGML types: F32, F16, BF16, Q4_0, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS,
 *                  IQ3_S, IQ4_NL, IQ4_XS, NVFP4
 *   - embed_lookup
 *   - matmul_<ggml>
 *   - moe_gate_up_swiglu_<ggml> + moe_gate_up_swiglu_generic
 *   - moe_down_weighted_reduce_<ggml>
 *   - moe_gate_up_situ_<ggml> (Inkling 2: per-expert output scale + softcapped SiTU activation)
 *   - matmul_<ggml>_wmma + moe_grouped_gate_up_swiglu_<ggml>_wmma +
 *     moe_grouped_gate_up_situ_<ggml>_wmma + moe_grouped_down_<ggml>_wmma
 *     (RDNA 4 matrix-core prefill and token-grouped MoE)
 */
#ifndef CINDER_QUANT_GGML_HIP
#define CINDER_QUANT_GGML_HIP

#include "hip_common.hip"

/* -------------------------------------------------------------------------- */
/* K-quant (Q2_K, Q3_K) and I-quant (IQ3_XXS, IQ3_S, IQ4_XS) super-blocks      */
/*                                                                            */
/* All five formats store 256-element super-blocks. A wave32 lane owns 8      */
/* elements of every super-block; ggml_lane_decode8 / ggml_lane_load_x8 /     */
/* ggml_lane_store8 share one lane -> element map per format, so the dot,     */
/* multi-token matmul and embedding kernels decode through the same code.     */
/* -------------------------------------------------------------------------- */

/* Upstream GGUF type IDs (cinder::GgmlType) of the super-block formats */
static constexpr uint32_t GGML_Q2_K    = 10u;
static constexpr uint32_t GGML_Q3_K    = 11u;
static constexpr uint32_t GGML_IQ3_XXS = 18u;
static constexpr uint32_t GGML_IQ3_S   = 21u;
static constexpr uint32_t GGML_IQ4_XS  = 23u;

/*
 * Upstream ggml (ggml-common.h) codebooks of IQ3_XXS and IQ3_S, bit-for-bit copies of the CPU tables
 * in engine/ggml_dequant.cpp. A grid entry packs four unsigned byte magnitudes with byte 0 in the
 * low bits; kIqSigns expands a 7-bit index into eight sign bits (bit 7 is the even-parity bit).
 * The 3.1 KiB live in the module's constant memory: no device allocation or upload is involved.
 */
__constant__ uint8_t kIqSigns[128] = {
	  0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
	144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
	160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
	 48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
	192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
	 80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
	 96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
	240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

__constant__ uint32_t kIq3xxsGrid[256] = {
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

__constant__ uint32_t kIq3sGrid[512] = {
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

/* Bytes of one 256-element super-block of each format */
template <uint32_t QTYPE>
static constexpr uint64_t kSuperBlockBytes = (QTYPE == GGML_Q2_K)                        ? 84ull  :
					     (QTYPE == GGML_Q3_K || QTYPE == GGML_IQ3_S) ? 110ull :
					     (QTYPE == GGML_IQ3_XXS)                     ? 98ull  :
					     (QTYPE == GGML_IQ4_XS)                      ? 136ull : 0ull;

/*
 * A lane's 8 elements form kLaneRuns<QTYPE> runs of 8 / kLaneRuns<QTYPE> consecutive elements; slot
 * run * run_len + i of ggml_lane_decode8 is element ggml_lane_run_off(lane, run) + i of the block.
 *   Q2_K, Q3_K    4 runs of 2: the qs byte pair 2 * lane, one 2-bit field (j = run) per run
 *   IQ4_XS        2 runs of 4: the qs bytes 4 * lane, low nibbles then high nibbles
 *   IQ3_XXS, IQ3_S  1 run of 8: group of 8 elements `lane`
 */
template <uint32_t QTYPE>
static constexpr uint32_t kLaneRuns = (QTYPE == GGML_Q2_K || QTYPE == GGML_Q3_K) ? 4u :
				      (QTYPE == GGML_IQ4_XS)                      ? 2u : 1u;

template <uint32_t QTYPE>
__device__ __forceinline__ uint32_t ggml_lane_run_off(uint32_t lane, uint32_t run)
{
	if constexpr (QTYPE == GGML_Q2_K || QTYPE == GGML_Q3_K) {
		/* element = 128 * n + 32 * j + 16 * half + 2 * (lane & 7), n = lane >> 4, half = (lane >> 3) & 1 */
		return ((lane >> 4) << 7) + (((lane >> 3) & 1u) << 4) + ((lane & 7u) << 1) + (run << 5);
	} else if constexpr (QTYPE == GGML_IQ4_XS) {
		/* element = 32 * (lane >> 2) + 4 * (lane & 3) + 16 * run */
		return ((lane >> 2) << 5) + ((lane & 3u) << 2) + (run << 4);
	} else {
		(void)run;
		return lane << 3;
	}
}

/* The lane's 8 activations of the super-block starting at xb, in slot order (xb is 16-byte aligned). */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_lane_load_x8(const float *xb, uint32_t lane, float (&x)[8])
{
	if constexpr (kLaneRuns<QTYPE> == 1u) {
		const float *p = xb + ggml_lane_run_off<QTYPE>(lane, 0u);
		const float4 a = *reinterpret_cast<const float4 *>(p);
		const float4 b = *reinterpret_cast<const float4 *>(p + 4u);
		x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
		x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
	} else if constexpr (kLaneRuns<QTYPE> == 2u) {
		const float4 a = *reinterpret_cast<const float4 *>(xb + ggml_lane_run_off<QTYPE>(lane, 0u));
		const float4 b = *reinterpret_cast<const float4 *>(xb + ggml_lane_run_off<QTYPE>(lane, 1u));
		x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
		x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
	} else {
		const float2 a = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 0u));
		const float2 b = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 1u));
		const float2 c = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 2u));
		const float2 d = *reinterpret_cast<const float2 *>(xb + ggml_lane_run_off<QTYPE>(lane, 3u));
		x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y;
		x[4] = c.x; x[5] = c.y; x[6] = d.x; x[7] = d.y;
	}
}

/* Scatter the lane's 8 decoded weights to the super-block starting at dstb (slot order -> element order). */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_lane_store8(float *dstb, uint32_t lane, const float (&w)[8])
{
	constexpr uint32_t kRunLen = 8u / kLaneRuns<QTYPE>;
#pragma unroll
	for (uint32_t r = 0u; r < kLaneRuns<QTYPE>; r++) {
		float *p = dstb + ggml_lane_run_off<QTYPE>(lane, r);
#pragma unroll
		for (uint32_t i = 0u; i < kRunLen; i++)
			p[i] = w[r * kRunLen + i];
	}
}

/* Q3_K: 6-bit scale (before the -32 bias) of 16-element group g from the 12 packed scale bytes. */
__device__ __forceinline__ int32_t ggml_q3k_scale6(const uint8_t *raw, uint32_t g)
{
	const uint32_t grp = g >> 2;
	const uint32_t j   = g & 3u;
	const uint32_t lo  = (raw[((grp & 1u) << 2) + j] >> ((grp >> 1) << 2)) & 0x0Fu;
	const uint32_t hi  = (raw[8u + j] >> (grp << 1)) & 3u;
	return static_cast<int32_t>(lo | (hi << 4));
}

/* IQ4_XS: 6-bit scale (before the -32 bias) of 32-element sub-block ib (scales_l nibble | scales_h pair << 4). */
__device__ __forceinline__ int32_t ggml_iq4xs_scale6(const uint8_t *blk, uint32_t ib)
{
	const uint32_t lo = (blk[4u + (ib >> 1)] >> ((ib & 1u) << 2)) & 0x0Fu;
	const uint32_t hi = (static_cast<uint32_t>(read_u16_le(blk + 2u)) >> (ib << 1)) & 3u;
	return static_cast<int32_t>(lo | (hi << 4));
}

/*
 * One IQ3 group of 8 elements: codebook entries g1 (elements 0..3) and g2 (elements 4..7), four unsigned
 * byte magnitudes each, scaled by db and negated where the matching bit of `signs` is set.
 */
__device__ __forceinline__ void ggml_iq3_group8(uint32_t g1, uint32_t g2, uint32_t signs, float db, float *w)
{
#pragma unroll
	for (uint32_t j = 0u; j < 4u; j++) {
		const float a = db * static_cast<float>((g1 >> (8u * j)) & 0xFFu);
		const float b = db * static_cast<float>((g2 >> (8u * j)) & 0xFFu);
		w[j]      = (((signs >> j) & 1u) != 0u) ? -a : a;
		w[j + 4u] = (((signs >> (j + 4u)) & 1u) != 0u) ? -b : b;
	}
}

/*
 * Dequantize the 8 weights this lane owns in one 256-element super-block (blk points at its first byte)
 * with the exact arithmetic of the CPU reference (dequantize_row in engine/ggml_dequant.cpp), in slot order.
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_lane_decode8(const uint8_t *blk, uint32_t lane, float (&w)[8])
{
	if constexpr (QTYPE == GGML_Q2_K) {
		/* scales[16] (scale | min << 4) | qs[64] | fp16 d | fp16 dmin; the lane owns the qs byte pair 2 * lane */
		const float    d    = read_f16_le(blk + 80u);
		const float    dmin = read_f16_le(blk + 82u);
		const uint32_t sg   = (lane >> 4) * 8u + ((lane >> 3) & 1u); /* scale group of run 0; run j adds 2 * j */
		const uint32_t q16  = read_u16_le(blk + 16u + 2u * lane);
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const uint32_t sc = blk[sg + 2u * j];
			const float    dl = d * static_cast<float>(sc & 0x0Fu);
			const float    ml = dmin * static_cast<float>(sc >> 4);
			w[2u * j]      = dl * static_cast<float>((q16 >> (2u * j)) & 3u) - ml;
			w[2u * j + 1u] = dl * static_cast<float>((q16 >> (8u + 2u * j)) & 3u) - ml;
		}
	} else if constexpr (QTYPE == GGML_Q3_K) {
		/* hmask[32] | qs[64] | scales[12] (16 x 6-bit, biased by 32) | fp16 d; the lane owns the qs byte pair
		 * 2 * lane and the hmask bytes of the same 16-element positions */
		const float    d   = read_f16_le(blk + 108u);
		const uint32_t sg  = (lane >> 4) * 8u + ((lane >> 3) & 1u);
		const uint32_t hb  = (lane >> 4) * 4u; /* hmask bit of run 0; run j adds j */
		const uint32_t q16 = read_u16_le(blk + 32u + 2u * lane);
		const uint32_t h16 = read_u16_le(blk + 2u * (lane & 15u));
#pragma unroll
		for (uint32_t j = 0u; j < 4u; j++) {
			const float   dl = d * static_cast<float>(ggml_q3k_scale6(blk + 96u, sg + 2u * j) - 32);
			const int32_t qa = static_cast<int32_t>((q16 >> (2u * j)) & 3u) -
					   ((((h16 >> (hb + j)) & 1u) != 0u) ? 0 : 4);
			const int32_t qb = static_cast<int32_t>((q16 >> (8u + 2u * j)) & 3u) -
					   ((((h16 >> (8u + hb + j)) & 1u) != 0u) ? 0 : 4);
			w[2u * j]      = dl * static_cast<float>(qa);
			w[2u * j + 1u] = dl * static_cast<float>(qb);
		}
	} else if constexpr (QTYPE == GGML_IQ4_XS) {
		/* fp16 d | u16 scales_h | scales_l[4] | qs[128]; the lane owns the qs bytes 4 * lane + {0..3} of sub-block lane >> 2 */
		const float    dl = read_f16_le(blk) * static_cast<float>(ggml_iq4xs_scale6(blk, lane >> 2) - 32);
		const uint32_t q4 = read_u32_le(blk + 8u + 4u * lane);
#pragma unroll
		for (uint32_t k = 0u; k < 4u; k++) {
			w[k]      = dl * static_cast<float>(kvalues_iq4nl[(q4 >> (8u * k)) & 0x0Fu]);
			w[k + 4u] = dl * static_cast<float>(kvalues_iq4nl[(q4 >> (8u * k + 4u)) & 0x0Fu]);
		}
	} else if constexpr (QTYPE == GGML_IQ3_XXS) {
		/* fp16 d | qs[64] codebook indices | 8 x u32 (4 x 7-bit sign index | 4-bit scale << 28); the lane owns
		 * group l = lane & 3 of sub-block lane >> 2: qs bytes 2 * lane + {0, 1} */
		const uint32_t q16   = read_u16_le(blk + 2u + 2u * lane);
		const uint32_t aux32 = read_u32_le(blk + 66u + 4u * (lane >> 2));
		const float    db    = read_f16_le(blk) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
		const uint32_t signs = kIqSigns[(aux32 >> (7u * (lane & 3u))) & 127u];
		ggml_iq3_group8(kIq3xxsGrid[q16 & 0xFFu], kIq3xxsGrid[q16 >> 8], signs, db, w);
	} else if constexpr (QTYPE == GGML_IQ3_S) {
		/* fp16 d | qs[64] | qh[8] (9th codebook-index bits) | signs[32] | scales[4] (two 4-bit scales each);
		 * the lane owns group l = lane & 3 of sub-block sb = lane >> 2: qs bytes 2 * lane + {0, 1}, signs[lane] */
		const uint32_t sb    = lane >> 2;
		const uint32_t l     = lane & 3u;
		const uint32_t q16   = read_u16_le(blk + 2u + 2u * lane);
		const uint32_t high  = blk[66u + sb];
		const uint32_t signs = blk[74u + lane];
		const uint32_t nib   = (blk[106u + (sb >> 1)] >> (4u * (sb & 1u))) & 0x0Fu;
		const float    db    = read_f16_le(blk) * static_cast<float>(1u + 2u * nib);
		const uint32_t i1    = (q16 & 0xFFu) | ((high << (8u - 2u * l)) & 256u);
		const uint32_t i2    = (q16 >> 8) | ((high << (7u - 2u * l)) & 256u);
		ggml_iq3_group8(kIq3sGrid[i1], kIq3sGrid[i2], signs, db, w);
	} else {
		static_assert(QTYPE == GGML_IQ3_S, "ggml_lane_decode8: not a K-/I-quant super-block format");
	}
}

/* Wave32 dot product of one weight row (K elements, K % 256 == 0) with x; valid in lane 0. */
template <uint32_t QTYPE>
__device__ __forceinline__ float ggml_super_dot_wave32(const float   *x,
						       const uint8_t *wr,
						       uint32_t       K,
						       uint32_t       lane)
{
	const uint32_t nb = K >> 8;
	float sum = 0.0f;
	for (uint32_t b = 0u; b < nb; b++) {
		float w[8];
		float xv[8];
		ggml_lane_decode8<QTYPE>(wr + static_cast<uint64_t>(b) * kSuperBlockBytes<QTYPE>, lane, w);
		ggml_lane_load_x8<QTYPE>(x + (static_cast<uint64_t>(b) << 8), lane, xv);
#pragma unroll
		for (uint32_t s = 0u; s < 8u; s++)
			sum = fmaf(xv[s], w[s], sum);
	}
	return wave32_sum(sum);
}

/* embed_lookup of one super-block row: warp-strided blocks, one lane-decode per block. */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_embed_super_row(const uint8_t *row,
						     float         *dst,
						     uint32_t       d_model,
						     uint32_t       warp,
						     uint32_t       lane,
						     uint32_t       n_warps)
{
	const uint32_t nb = d_model >> 8;
	for (uint32_t b = warp; b < nb; b += n_warps) {
		float w[8];
		ggml_lane_decode8<QTYPE>(row + static_cast<uint64_t>(b) * kSuperBlockBytes<QTYPE>, lane, w);
		ggml_lane_store8<QTYPE>(dst + (static_cast<uint64_t>(b) << 8), lane, w);
	}
}

/* -------------------------------------------------------------------------- */
/* Vectorized wave32 dot-product primitives (32 lanes -> valid in lane 0)     */
/* Reused identically by single-token decode matmul AND MoE routed experts!   */
/* -------------------------------------------------------------------------- */

template <uint32_t QTYPE>
__device__ __forceinline__ float dot_quant_row_wave32(const float   *x,
						      const uint8_t *wr,
						      uint32_t       K,
						      uint32_t       lane);

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_F32>(const float   *x,
								const uint8_t *wr,
								uint32_t       K,
								uint32_t       lane)
{
	const float *wf = reinterpret_cast<const float *>(wr);
	float sum = 0.0f;
	if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4 *x4 = reinterpret_cast<const float4 *>(x);
		const float4 *w4 = reinterpret_cast<const float4 *>(wf);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4 xv = x4[i];
			const float4 wv = w4[i];
			s0 = fmaf(xv.x, wv.x, s0);
			s1 = fmaf(xv.y, wv.y, s1);
			s2 = fmaf(xv.z, wv.z, s2);
			s3 = fmaf(xv.w, wv.w, s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], wf[i], sum);
	}
	return wave32_sum(sum);
}

__device__ __forceinline__ void f16_u32_to_f32_pair(uint32_t w, float &f0, float &f1)
{
#ifdef __CUDACC__
	__half2 h2;
	gpu_memcpy(&h2, &w, sizeof(h2));
	const float2 p = __half22float2(h2);
	f0 = p.x;
	f1 = p.y;
#else
	f0 = f16_bits_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
	f1 = f16_bits_to_f32(static_cast<uint16_t>(w >> 16));
#endif
}

__device__ __forceinline__ void bf16_u32_to_f32_pair(uint32_t w, float &f0, float &f1)
{
	f0 = __uint_as_float(w << 16);
	f1 = __uint_as_float(w & 0xFFFF0000u);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_F16>(const float   *x,
								const uint8_t *wr,
								uint32_t       K,
								uint32_t       lane)
{
	const uint16_t *wh = reinterpret_cast<const uint16_t *>(wr);
	float sum = 0.0f;
	if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wr)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const uint4   *w8 = reinterpret_cast<const uint4 *>(wr);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K8; i += 32u) {
			const uint4  wv = w8[i];
			const float4 x0 = x4[2u * i];
			const float4 x1 = x4[2u * i + 1u];
			float a0, a1, a2, a3, b0, b1, b2, b3;
			f16_u32_to_f32_pair(wv.x, a0, a1);
			f16_u32_to_f32_pair(wv.y, a2, a3);
			f16_u32_to_f32_pair(wv.z, b0, b1);
			f16_u32_to_f32_pair(wv.w, b2, b3);
			s0 = fmaf(x0.x, a0, fmaf(x1.x, b0, s0));
			s1 = fmaf(x0.y, a1, fmaf(x1.y, b1, s1));
			s2 = fmaf(x0.z, a2, fmaf(x1.z, b2, s2));
			s3 = fmaf(x0.w, a3, fmaf(x1.w, b3, s3));
		}
		sum = (s0 + s1) + (s2 + s3);
	} else if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const ushort4 *w4 = reinterpret_cast<const ushort4 *>(wh);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4  xv = x4[i];
			const ushort4 wv = w4[i];
			s0 = fmaf(xv.x, f16_bits_to_f32(wv.x), s0);
			s1 = fmaf(xv.y, f16_bits_to_f32(wv.y), s1);
			s2 = fmaf(xv.z, f16_bits_to_f32(wv.z), s2);
			s3 = fmaf(xv.w, f16_bits_to_f32(wv.w), s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], f16_bits_to_f32(wh[i]), sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_BF16>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint16_t *wb = reinterpret_cast<const uint16_t *>(wr);
	float sum = 0.0f;
	if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wr)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const uint4   *w8 = reinterpret_cast<const uint4 *>(wr);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K8; i += 32u) {
			const uint4  wv = w8[i];
			const float4 x0 = x4[2u * i];
			const float4 x1 = x4[2u * i + 1u];
			float a0, a1, a2, a3, b0, b1, b2, b3;
			bf16_u32_to_f32_pair(wv.x, a0, a1);
			bf16_u32_to_f32_pair(wv.y, a2, a3);
			bf16_u32_to_f32_pair(wv.z, b0, b1);
			bf16_u32_to_f32_pair(wv.w, b2, b3);
			s0 = fmaf(x0.x, a0, fmaf(x1.x, b0, s0));
			s1 = fmaf(x0.y, a1, fmaf(x1.y, b1, s1));
			s2 = fmaf(x0.z, a2, fmaf(x1.z, b2, s2));
			s3 = fmaf(x0.w, a3, fmaf(x1.w, b3, s3));
		}
		sum = (s0 + s1) + (s2 + s3);
	} else if ((K & 3u) == 0u) {
		const uint32_t K4 = K >> 2;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const ushort4 *w4 = reinterpret_cast<const ushort4 *>(wb);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = lane; i < K4; i += 32u) {
			const float4  xv = x4[i];
			const ushort4 wv = w4[i];
			s0 = fmaf(xv.x, bf16_bits_to_f32(wv.x), s0);
			s1 = fmaf(xv.y, bf16_bits_to_f32(wv.y), s1);
			s2 = fmaf(xv.z, bf16_bits_to_f32(wv.z), s2);
			s3 = fmaf(xv.w, bf16_bits_to_f32(wv.w), s3);
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		for (uint32_t i = lane; i < K; i += 32u)
			sum = fmaf(x[i], bf16_bits_to_f32(wb[i]), sum);
	}
	return wave32_sum(sum);
}

template <bool IS_BF16>
__device__ __forceinline__ void dot_fp16_pair_wave32(const float   *x,
						     const uint8_t *gr,
						     const uint8_t *ur,
						     uint32_t       K,
						     uint32_t       lane,
						     float         &g_out,
						     float         &u_out)
{
	if ((K & 7u) == 0u &&
	    ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gr) | reinterpret_cast<uintptr_t>(ur)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(x);
		const uint4   *gw = reinterpret_cast<const uint4 *>(gr);
		const uint4   *uw = reinterpret_cast<const uint4 *>(ur);
		float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
		float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
		for (uint32_t i = lane; i < K8; i += 32u) {
			const float4 x0  = x4[2u * i];
			const float4 x1  = x4[2u * i + 1u];
			const uint4  gv  = gw[i];
			const uint4  uv  = uw[i];
			float ga0, ga1, ga2, ga3, gb0, gb1, gb2, gb3;
			float ua0, ua1, ua2, ua3, ub0, ub1, ub2, ub3;
			if constexpr (IS_BF16) {
				bf16_u32_to_f32_pair(gv.x, ga0, ga1);
				bf16_u32_to_f32_pair(gv.y, ga2, ga3);
				bf16_u32_to_f32_pair(gv.z, gb0, gb1);
				bf16_u32_to_f32_pair(gv.w, gb2, gb3);
				bf16_u32_to_f32_pair(uv.x, ua0, ua1);
				bf16_u32_to_f32_pair(uv.y, ua2, ua3);
				bf16_u32_to_f32_pair(uv.z, ub0, ub1);
				bf16_u32_to_f32_pair(uv.w, ub2, ub3);
			} else {
				f16_u32_to_f32_pair(gv.x, ga0, ga1);
				f16_u32_to_f32_pair(gv.y, ga2, ga3);
				f16_u32_to_f32_pair(gv.z, gb0, gb1);
				f16_u32_to_f32_pair(gv.w, gb2, gb3);
				f16_u32_to_f32_pair(uv.x, ua0, ua1);
				f16_u32_to_f32_pair(uv.y, ua2, ua3);
				f16_u32_to_f32_pair(uv.z, ub0, ub1);
				f16_u32_to_f32_pair(uv.w, ub2, ub3);
			}
			g0 = fmaf(x0.x, ga0, fmaf(x1.x, gb0, g0));
			g1 = fmaf(x0.y, ga1, fmaf(x1.y, gb1, g1));
			g2 = fmaf(x0.z, ga2, fmaf(x1.z, gb2, g2));
			g3 = fmaf(x0.w, ga3, fmaf(x1.w, gb3, g3));
			u0 = fmaf(x0.x, ua0, fmaf(x1.x, ub0, u0));
			u1 = fmaf(x0.y, ua1, fmaf(x1.y, ub1, u1));
			u2 = fmaf(x0.z, ua2, fmaf(x1.z, ub2, u2));
			u3 = fmaf(x0.w, ua3, fmaf(x1.w, ub3, u3));
		}
		g_out = wave32_sum((g0 + g1) + (g2 + g3));
		u_out = wave32_sum((u0 + u1) + (u2 + u3));
		return;
	}
	if constexpr (IS_BF16) {
		g_out = dot_quant_row_wave32<GGML_BF16>(x, gr, K, lane);
		u_out = dot_quant_row_wave32<GGML_BF16>(x, ur, K, lane);
	} else {
		g_out = dot_quant_row_wave32<GGML_F16>(x, gr, K, lane);
		u_out = dot_quant_row_wave32<GGML_F16>(x, ur, K, lane);
	}
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q4_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * static_cast<float>(static_cast<int32_t>(q0 & 0x0Fu) - 8) +
				   xlo.y * static_cast<float>(static_cast<int32_t>(q1 & 0x0Fu) - 8) +
				   xhi.x * static_cast<float>(static_cast<int32_t>(q0 >> 4) - 8) +
				   xhi.y * static_cast<float>(static_cast<int32_t>(q1 >> 4) - 8);
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8) +
					   xb[16u + lane] * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_IQ4_NL>(const float   *x,
								   const uint8_t *wr,
								   uint32_t       K,
								   uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 & 0x0Fu])) +
				   xlo.y * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 & 0x0Fu])) +
				   xhi.x * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 >> 4])) +
				   xhi.y * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 >> 4]));
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu])) +
					   xb[16u + lane] * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
		const float d = read_f16_le(blk);
		const uint32_t qh = read_u32_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 6u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bsum = xlo.x * (static_cast<float>((q0 & 0x0Fu) | xh0_0) - 16.0f) +
				   xlo.y * (static_cast<float>((q1 & 0x0Fu) | xh0_1) - 16.0f) +
				   xhi.x * (static_cast<float>((q0 >> 4) | xh1_0) - 16.0f) +
				   xhi.y * (static_cast<float>((q1 >> 4) | xh1_1) - 16.0f);
		sum = fmaf(d, bsum, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
			const float d = read_f16_le(blk);
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t q = blk[6u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float bsum = xb[lane] * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f) +
					   xb[16u + lane] * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			sum = fmaf(d, bsum, sum);
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_1>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2     = (lane & 7u) * 2u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint32_t qh = read_u32_le(blk + 4u);
		const uint16_t q16 = read_u16_le(blk + 8u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float *xb = x + static_cast<uint64_t>(b) * 32ull;
		const float2 xlo = *reinterpret_cast<const float2 *>(xb + l2);
		const float2 xhi = *reinterpret_cast<const float2 *>(xb + 16u + l2);
		const float bq = xlo.x * static_cast<float>((q0 & 0x0Fu) | xh0_0) +
				 xlo.y * static_cast<float>((q1 & 0x0Fu) | xh0_1) +
				 xhi.x * static_cast<float>((q0 >> 4) | xh1_0) +
				 xhi.y * static_cast<float>((q1 >> 4) | xh1_1);
		const float bx = (xlo.x + xlo.y) + (xhi.x + xhi.y);
		sum = fmaf(d, bq, fmaf(m, bx, sum));
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t q = blk[8u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float *xb = x + static_cast<uint64_t>(b) * 32ull;
			const float x0 = xb[lane];
			const float x1 = xb[16u + lane];
			const float bq = x0 * static_cast<float>((q & 0x0Fu) | xh0) +
					 x1 * static_cast<float>((q >> 4) | xh1);
			sum = fmaf(d, bq, fmaf(m, x0 + x1, sum));
		}
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q8_0>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb     = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t off    = (lane & 7u) * 4u;
	float sum = 0.0f;

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float d = read_f16_le(blk);
		const int8_t *qp = reinterpret_cast<const int8_t *>(blk + 2u + off);
		const float4 xv = *reinterpret_cast<const float4 *>(x + static_cast<uint64_t>(b) * 32ull + off);
		const float bdot = xv.x * static_cast<float>(qp[0]) +
				   xv.y * static_cast<float>(qp[1]) +
				   xv.z * static_cast<float>(qp[2]) +
				   xv.w * static_cast<float>(qp[3]);
		sum = fmaf(d, bdot, sum);
	}
	for (uint32_t b = b0; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float d = read_f16_le(blk);
		const int32_t q = static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane]));
		sum = fmaf(d, x[b * 32u + lane] * static_cast<float>(q), sum);
	}
	return wave32_sum(sum);
}

/*
 * NVFP4: 64-element block = 4 UE4M3 sub-block scales (one per 16 elements) + 32 E2M1 nibble bytes.
 * Sub-block s owns bytes qs[8 s .. 8 s + 8): byte j holds element 16 s + j (low nibble) and
 * element 16 s + j + 8 (high nibble). One lane = one nibble byte, so a wave covers one block.
 */
template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_NVFP4>(const float   *x,
								  const uint8_t *wr,
								  uint32_t       K,
								  uint32_t       lane)
{
	const uint32_t nb = K >> 6;
	const uint32_t s  = lane >> 3;
	const uint32_t xo = s * 16u + (lane & 7u);
	float sum = 0.0f;
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 36ull;
		const float d = ue4m3_to_f32(blk[s]);
		const uint32_t q = blk[4u + lane];
		const float *xb = x + static_cast<uint64_t>(b) * 64ull + xo;
		const float bdot = xb[0] * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]) +
				   xb[8] * static_cast<float>(kvalues_nvfp4[q >> 4]);
		sum = fmaf(d, bdot, sum);
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q4_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t j   = lane >> 3;
	const uint32_t off = (lane & 7u) * 4u;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 144ull;
		const float d    = read_f16_le(blk);
		const float dmin = read_f16_le(blk + 2u);
		uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * static_cast<float>(sc0);
		const float min1 = dmin * static_cast<float>(m0);
		const float d2   = d * static_cast<float>(sc1);
		const float min2 = dmin * static_cast<float>(m1);

		const uint32_t q4 = read_u32_le(blk + 16u + j * 32u + off);
		const float *xb = x + static_cast<uint64_t>(b) * 256ull + j * 64u + off;
		const float4 xv0 = *reinterpret_cast<const float4 *>(xb);
		const float4 xv1 = *reinterpret_cast<const float4 *>(xb + 32u);

		const float dot0 = xv0.x * static_cast<float>(q4 & 0x0Fu) +
				   xv0.y * static_cast<float>((q4 >> 8) & 0x0Fu) +
				   xv0.z * static_cast<float>((q4 >> 16) & 0x0Fu) +
				   xv0.w * static_cast<float>((q4 >> 24) & 0x0Fu);
		const float dot1 = xv1.x * static_cast<float>((q4 >> 4) & 0x0Fu) +
				   xv1.y * static_cast<float>((q4 >> 12) & 0x0Fu) +
				   xv1.z * static_cast<float>((q4 >> 20) & 0x0Fu) +
				   xv1.w * static_cast<float>((q4 >> 28) & 0x0Fu);
		sum = fmaf(d1, dot0, fmaf(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fmaf(d2, dot1, fmaf(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q5_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t j   = lane >> 3;
	const uint32_t off = (lane & 7u) * 4u;
	const uint32_t u1  = 1u << (2u * j);
	const uint32_t u2  = 2u << (2u * j);
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 176ull;
		const float d    = read_f16_le(blk);
		const float dmin = read_f16_le(blk + 2u);
		uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
		get_scale_min_k4(2u * j,      blk + 4u, sc0, m0);
		get_scale_min_k4(2u * j + 1u, blk + 4u, sc1, m1);

		const float d1   = d * static_cast<float>(sc0);
		const float min1 = dmin * static_cast<float>(m0);
		const float d2   = d * static_cast<float>(sc1);
		const float min2 = dmin * static_cast<float>(m1);

		const uint32_t qh4 = read_u32_le(blk + 16u + off);
		const uint32_t q4  = read_u32_le(blk + 48u + j * 32u + off);

		const float *xb = x + static_cast<uint64_t>(b) * 256ull + j * 64u + off;
		const float4 xv0 = *reinterpret_cast<const float4 *>(xb);
		const float4 xv1 = *reinterpret_cast<const float4 *>(xb + 32u);

		const float dot0 =
			xv0.x * static_cast<float>((q4 & 0x0Fu)         + ((qh4 & u1)         ? 16u : 0u)) +
			xv0.y * static_cast<float>(((q4 >> 8) & 0x0Fu)  + (((qh4 >> 8) & u1)  ? 16u : 0u)) +
			xv0.z * static_cast<float>(((q4 >> 16) & 0x0Fu) + (((qh4 >> 16) & u1) ? 16u : 0u)) +
			xv0.w * static_cast<float>(((q4 >> 24) & 0x0Fu) + (((qh4 >> 24) & u1) ? 16u : 0u));
		const float dot1 =
			xv1.x * static_cast<float>(((q4 >> 4) & 0x0Fu)  + ((qh4 & u2)         ? 16u : 0u)) +
			xv1.y * static_cast<float>(((q4 >> 12) & 0x0Fu) + (((qh4 >> 8) & u2)  ? 16u : 0u)) +
			xv1.z * static_cast<float>(((q4 >> 20) & 0x0Fu) + (((qh4 >> 16) & u2) ? 16u : 0u)) +
			xv1.w * static_cast<float>(((q4 >> 28) & 0x0Fu) + (((qh4 >> 24) & u2) ? 16u : 0u));

		sum = fmaf(d1, dot0, fmaf(-min1, (xv0.x + xv0.y) + (xv0.z + xv0.w), sum));
		sum = fmaf(d2, dot1, fmaf(-min2, (xv1.x + xv1.y) + (xv1.z + xv1.w), sum));
	}
	return wave32_sum(sum);
}

template <>
__device__ __forceinline__ float dot_quant_row_wave32<GGML_Q6_K>(const float   *x,
								 const uint8_t *wr,
								 uint32_t       K,
								 uint32_t       lane)
{
	const uint32_t nb  = K >> 8;
	const uint32_t n   = lane >> 4;
	const uint32_t off = (lane & 15u) * 2u;
	const uint32_t is  = (lane & 15u) >> 3;
	float sum = 0.0f;

	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *qlp = blk + n * 64u;
		const uint8_t *qhp = blk + 128u + n * 32u;
		const int8_t  *scp = reinterpret_cast<const int8_t *>(blk + 192u + n * 8u);
		const float    d   = read_f16_le(blk + 208u);

		const uint16_t ql0_2 = read_u16_le(qlp + off);
		const uint16_t ql1_2 = read_u16_le(qlp + 32u + off);
		const uint16_t qh_2  = read_u16_le(qhp + off);

		const uint8_t ql0a = static_cast<uint8_t>(ql0_2 & 0xFFu), ql0b = static_cast<uint8_t>(ql0_2 >> 8);
		const uint8_t ql1a = static_cast<uint8_t>(ql1_2 & 0xFFu), ql1b = static_cast<uint8_t>(ql1_2 >> 8);
		const uint8_t qha  = static_cast<uint8_t>(qh_2  & 0xFFu), qhb  = static_cast<uint8_t>(qh_2  >> 8);

		const float q1a = static_cast<float>(static_cast<int32_t>((ql0a & 0x0Fu) | (((qha >> 0) & 3u) << 4)) - 32);
		const float q1b = static_cast<float>(static_cast<int32_t>((ql0b & 0x0Fu) | (((qhb >> 0) & 3u) << 4)) - 32);
		const float q2a = static_cast<float>(static_cast<int32_t>((ql1a & 0x0Fu) | (((qha >> 2) & 3u) << 4)) - 32);
		const float q2b = static_cast<float>(static_cast<int32_t>((ql1b & 0x0Fu) | (((qhb >> 2) & 3u) << 4)) - 32);
		const float q3a = static_cast<float>(static_cast<int32_t>((ql0a >> 4)    | (((qha >> 4) & 3u) << 4)) - 32);
		const float q3b = static_cast<float>(static_cast<int32_t>((ql0b >> 4)    | (((qhb >> 4) & 3u) << 4)) - 32);
		const float q4a = static_cast<float>(static_cast<int32_t>((ql1a >> 4)    | (((qha >> 6) & 3u) << 4)) - 32);
		const float q4b = static_cast<float>(static_cast<int32_t>((ql1b >> 4)    | (((qhb >> 6) & 3u) << 4)) - 32);

		const float *xn = x + static_cast<uint64_t>(b) * 256ull + n * 128u + off;
		const float2 x0 = *reinterpret_cast<const float2 *>(xn +  0u);
		const float2 x1 = *reinterpret_cast<const float2 *>(xn + 32u);
		const float2 x2 = *reinterpret_cast<const float2 *>(xn + 64u);
		const float2 x3 = *reinterpret_cast<const float2 *>(xn + 96u);

		const float bsum = static_cast<float>(scp[is + 0u]) * (x0.x * q1a + x0.y * q1b) +
				   static_cast<float>(scp[is + 2u]) * (x1.x * q2a + x1.y * q2b) +
				   static_cast<float>(scp[is + 4u]) * (x2.x * q3a + x2.y * q3b) +
				   static_cast<float>(scp[is + 6u]) * (x3.x * q4a + x3.y * q4b);
		sum = fmaf(d, bsum, sum);
	}
	return wave32_sum(sum);
}

/* K-quant / I-quant formats: 256-element super-blocks, all through ggml_super_dot_wave32 */
#define DEFINE_GGML_SUPER_DOT(QT)                                                         \
template <>                                                                               \
__device__ __forceinline__ float dot_quant_row_wave32<QT>(const float   *x,               \
							  const uint8_t *wr,              \
							  uint32_t       K,               \
							  uint32_t       lane)            \
{                                                                                         \
	return ggml_super_dot_wave32<QT>(x, wr, K, lane);                                 \
}

DEFINE_GGML_SUPER_DOT(GGML_Q2_K)
DEFINE_GGML_SUPER_DOT(GGML_Q3_K)
DEFINE_GGML_SUPER_DOT(GGML_IQ3_XXS)
DEFINE_GGML_SUPER_DOT(GGML_IQ3_S)
DEFINE_GGML_SUPER_DOT(GGML_IQ4_XS)

#undef DEFINE_GGML_SUPER_DOT

__device__ __forceinline__ float dot_quant_row_any(uint32_t       qtype,
						   const float   *x,
						   const uint8_t *wr,
						   uint32_t       K,
						   uint32_t       lane)
{
	switch (qtype) {
	case GGML_F32:    return dot_quant_row_wave32<GGML_F32>(x, wr, K, lane);
	case GGML_F16:    return dot_quant_row_wave32<GGML_F16>(x, wr, K, lane);
	case GGML_BF16:   return dot_quant_row_wave32<GGML_BF16>(x, wr, K, lane);
	case GGML_Q4_0:   return dot_quant_row_wave32<GGML_Q4_0>(x, wr, K, lane);
	case GGML_Q5_0:   return dot_quant_row_wave32<GGML_Q5_0>(x, wr, K, lane);
	case GGML_Q5_1:   return dot_quant_row_wave32<GGML_Q5_1>(x, wr, K, lane);
	case GGML_Q8_0:   return dot_quant_row_wave32<GGML_Q8_0>(x, wr, K, lane);
	case GGML_Q4_K:   return dot_quant_row_wave32<GGML_Q4_K>(x, wr, K, lane);
	case GGML_Q5_K:   return dot_quant_row_wave32<GGML_Q5_K>(x, wr, K, lane);
	case GGML_Q6_K:   return dot_quant_row_wave32<GGML_Q6_K>(x, wr, K, lane);
	case GGML_IQ4_NL: return dot_quant_row_wave32<GGML_IQ4_NL>(x, wr, K, lane);
	case GGML_NVFP4:  return dot_quant_row_wave32<GGML_NVFP4>(x, wr, K, lane);
	case GGML_Q2_K:    return dot_quant_row_wave32<GGML_Q2_K>(x, wr, K, lane);
	case GGML_Q3_K:    return dot_quant_row_wave32<GGML_Q3_K>(x, wr, K, lane);
	case GGML_IQ3_XXS: return dot_quant_row_wave32<GGML_IQ3_XXS>(x, wr, K, lane);
	case GGML_IQ3_S:   return dot_quant_row_wave32<GGML_IQ3_S>(x, wr, K, lane);
	case GGML_IQ4_XS:  return dot_quant_row_wave32<GGML_IQ4_XS>(x, wr, K, lane);
	default:          return 0.0f;
	}
}

/* -------------------------------------------------------------------------- */
/* 1. embed_lookup: dequantize pure GGML token_embd rows -> FP32 [T, d_model] */
/*    Grid: (n_tokens, 1, 1), Block: (256, 1, 1) (8 wave32 warps)             */
/*    If single_tok_id >= 0 (decode fast path), avoids host->device id copy.  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void embed_lookup(const uint8_t *emb_w,
					const int32_t *token_ids,
					float         *out,
					uint32_t       n_tokens,
					uint32_t       d_model,
					uint32_t       row_bytes,
					uint32_t       ggml_type,
					int32_t        single_tok_id)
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
	default:
		for (uint32_t i = tid; i < d_model; i += tg_size)
			dst[i] = 0.0f;
		return;
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Specialized quantized matrix multiplication kernels (all 17 GGML types) */
/*    Grid: (ceil(R / 4), ceil(n_tokens / 8), 1), Block: (128, 1, 1)          */
/*    Decode (nt == 1) uses vectorized dot_quant_row_wave32<QTYPE>;           */
/*    Prefill (nt > 1) tiles up to 8 tokens per weight load.                  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_f32(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F32>(xbase, wraw, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const float *wr = reinterpret_cast<const float *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = wr[i];
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_f16(const float   *X,
				      const uint8_t *W,
				      const float   *bias,
				      float         *Y,
				      uint32_t       n_tokens,
				      uint32_t       K,
				      uint32_t       R,
				      uint32_t       row_bytes,
				      uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_F16>(xbase, wraw, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint16_t *wr = reinterpret_cast<const uint16_t *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = f16_bits_to_f32(wr[i]);
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_bf16(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wraw  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_BF16>(xbase, wraw, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint16_t *wr = reinterpret_cast<const uint16_t *>(wraw);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t i = lane; i < K; i += 32u) {
		const float wv = bf16_bits_to_f32(wr[i]);
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + i], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

/* Multi-warp-per-row narrow-R single-token decode (Grid: (R, 1, 1), Block: (128, 1, 1)). */
template <bool IS_BF16>
__device__ __forceinline__ void matmul_fp16_narrow_impl(const float   *X,
							const uint8_t *W,
							const float   *bias,
							float         *Y,
							uint32_t       K,
							uint32_t       R,
							uint32_t       row_bytes,
							uint32_t       has_bias)
{
	const uint32_t r = blockIdx.x;
	if (r >= R)
		return;
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint8_t *wraw = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	float sum = 0.0f;
	if ((K & 7u) == 0u && ((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(wraw)) & 15u) == 0u) {
		const uint32_t K8 = K >> 3;
		const float4  *x4 = reinterpret_cast<const float4 *>(X);
		const uint4   *w8 = reinterpret_cast<const uint4 *>(wraw);
		float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
		for (uint32_t i = tid; i < K8; i += 128u) {
			const uint4  wv = w8[i];
			const float4 x0 = x4[2u * i];
			const float4 x1 = x4[2u * i + 1u];
			float a0, a1, a2, a3, b0, b1, b2, b3;
			if constexpr (IS_BF16) {
				bf16_u32_to_f32_pair(wv.x, a0, a1);
				bf16_u32_to_f32_pair(wv.y, a2, a3);
				bf16_u32_to_f32_pair(wv.z, b0, b1);
				bf16_u32_to_f32_pair(wv.w, b2, b3);
			} else {
				f16_u32_to_f32_pair(wv.x, a0, a1);
				f16_u32_to_f32_pair(wv.y, a2, a3);
				f16_u32_to_f32_pair(wv.z, b0, b1);
				f16_u32_to_f32_pair(wv.w, b2, b3);
			}
			s0 = fmaf(x0.x, a0, fmaf(x1.x, b0, s0));
			s1 = fmaf(x0.y, a1, fmaf(x1.y, b1, s1));
			s2 = fmaf(x0.z, a2, fmaf(x1.z, b2, s2));
			s3 = fmaf(x0.w, a3, fmaf(x1.w, b3, s3));
		}
		sum = (s0 + s1) + (s2 + s3);
	} else {
		const uint16_t *w16 = reinterpret_cast<const uint16_t *>(wraw);
		for (uint32_t i = tid; i < K; i += 128u) {
			const float wv = IS_BF16 ? bf16_bits_to_f32(w16[i]) : f16_bits_to_f32(w16[i]);
			sum = fmaf(X[i], wv, sum);
		}
	}

	sum = wave32_sum(sum);
	__shared__ float sh_warp[4];
	if (lane == 0u)
		sh_warp[warp] = sum;
	__syncthreads();
	if (tid == 0u) {
		float total = (sh_warp[0] + sh_warp[1]) + (sh_warp[2] + sh_warp[3]);
		if (has_bias != 0u)
			total += bias[r];
		Y[r] = total;
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_f16_narrow(const float   *X,
								    const uint8_t *W,
								    const float   *bias,
								    float         *Y,
								    uint32_t       n_tokens,
								    uint32_t       K,
								    uint32_t       R,
								    uint32_t       row_bytes,
								    uint32_t       has_bias)
{
	(void)n_tokens;
	matmul_fp16_narrow_impl<false>(X, W, bias, Y, K, R, row_bytes, has_bias);
}

extern "C" __global__ __launch_bounds__(128) void matmul_bf16_narrow(const float   *X,
								     const uint8_t *W,
								     const float   *bias,
								     float         *Y,
								     uint32_t       n_tokens,
								     uint32_t       K,
								     uint32_t       R,
								     uint32_t       row_bytes,
								     uint32_t       has_bias)
{
	(void)n_tokens;
	matmul_fp16_narrow_impl<true>(X, W, bias, Y, K, R, row_bytes, has_bias);
}

/* Fused dense gate + up + SwiGLU decode (Grid: (ceil(R / 4), n_tokens, 1), Block: (128, 1, 1)). */
template <uint32_t QTYPE>
__device__ __forceinline__ void matmul_gate_up_swiglu_impl(const float   *X,
							   const uint8_t *gate_w,
							   const uint8_t *up_w,
							   float         *Y,
							   uint32_t       n_tokens,
							   uint32_t       K,
							   uint32_t       R,
							   uint32_t       gate_row_bytes,
							   uint32_t       up_row_bytes)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= R || t >= n_tokens)
		return;

	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w   + static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	float g, u;
	if constexpr (QTYPE == GGML_BF16) {
		dot_fp16_pair_wave32<true>(xt, grow, urow, K, lane, g, u);
	} else if constexpr (QTYPE == GGML_F16) {
		dot_fp16_pair_wave32<false>(xt, grow, urow, K, lane, g, u);
	} else {
		g = dot_quant_row_wave32<QTYPE>(xt, grow, K, lane);
		u = dot_quant_row_wave32<QTYPE>(xt, urow, K, lane);
	}
	if (lane == 0u)
		Y[static_cast<uint64_t>(t) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = silu_f32(g) * u;
}

#define DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(NAME, QTYPE)                               \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
						       const uint8_t *gate_w,       \
						       const uint8_t *up_w,         \
						       float         *Y,            \
						       uint32_t       n_tokens,     \
						       uint32_t       K,            \
						       uint32_t       R,            \
						       uint32_t       gate_row_bytes,\
						       uint32_t       up_row_bytes) \
{                                                                                   \
	matmul_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, Y, n_tokens, K, R,       \
					  gate_row_bytes, up_row_bytes);            \
}

DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_f32,  GGML_F32)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_f16,  GGML_F16)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_bf16, GGML_BF16)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q4_0, GGML_Q4_0)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q8_0, GGML_Q8_0)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q4_k, GGML_Q4_K)
DEFINE_MATMUL_GATE_UP_SWIGLU_HIP(matmul_gate_up_swiglu_q6_k, GGML_Q6_K)

#undef DEFINE_MATMUL_GATE_UP_SWIGLU_HIP

extern "C" __global__ __launch_bounds__(128) void matmul_q4_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_0>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(static_cast<int32_t>(q0 & 0x0Fu) - 8);
		const float wlo1 = d * static_cast<float>(static_cast<int32_t>(q1 & 0x0Fu) - 8);
		const float whi0 = d * static_cast<float>(static_cast<int32_t>(q0 >> 4) - 8);
		const float whi1 = d * static_cast<float>(static_cast<int32_t>(q1 >> 4) - 8);
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float w0 = d * static_cast<float>(static_cast<int32_t>(q & 0x0Fu) - 8);
			const float w1 = d * static_cast<float>(static_cast<int32_t>(q >> 4) - 8);
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_iq4_nl(const float   *X,
					 const uint8_t *W,
					 const float   *bias,
					 float         *Y,
					 uint32_t       n_tokens,
					 uint32_t       K,
					 uint32_t       R,
					 uint32_t       row_bytes,
					 uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_IQ4_NL>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
		const float d = read_f16_le(blk);
		const uint16_t q16 = read_u16_le(blk + 2u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const float wlo0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 & 0x0Fu]));
		const float wlo1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 & 0x0Fu]));
		const float whi0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q0 >> 4]));
		const float whi1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q1 >> 4]));
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 18ull;
			const float d = read_f16_le(blk);
			const uint8_t q = blk[2u + lane];
			const float w0 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q & 0x0Fu]));
			const float w1 = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[q >> 4]));
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_0>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
		const float d = read_f16_le(blk);
		const uint32_t qh = read_u32_le(blk + 2u);
		const uint16_t q16 = read_u16_le(blk + 6u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float wlo0 = d * (static_cast<float>((q0 & 0x0Fu) | xh0_0) - 16.0f);
		const float wlo1 = d * (static_cast<float>((q1 & 0x0Fu) | xh0_1) - 16.0f);
		const float whi0 = d * (static_cast<float>((q0 >> 4) | xh1_0) - 16.0f);
		const float whi1 = d * (static_cast<float>((q1 >> 4) | xh1_1) - 16.0f);
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 22ull;
			const float d = read_f16_le(blk);
			const uint32_t qh = read_u32_le(blk + 2u);
			const uint8_t q = blk[6u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * (static_cast<float>((q & 0x0Fu) | xh0) - 16.0f);
			const float w1 = d * (static_cast<float>((q >> 4) | xh1) - 16.0f);
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_1(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_1>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	const uint32_t lane_b = lane >> 3;
	const uint32_t l2 = (lane & 7u) * 2u;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};

	uint32_t b0 = 0u;
	for (; b0 + 4u <= nb; b0 += 4u) {
		const uint32_t b = b0 + lane_b;
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
		const float d = read_f16_le(blk);
		const float m = read_f16_le(blk + 2u);
		const uint32_t qh = read_u32_le(blk + 4u);
		const uint16_t q16 = read_u16_le(blk + 8u + l2);
		const uint8_t q0 = static_cast<uint8_t>(q16 & 0xFFu);
		const uint8_t q1 = static_cast<uint8_t>(q16 >> 8);
		const uint32_t xh0_0 = ((qh >> l2) & 1u) << 4;
		const uint32_t xh0_1 = ((qh >> (l2 + 1u)) & 1u) << 4;
		const uint32_t xh1_0 = ((qh >> (l2 + 16u)) & 1u) << 4;
		const uint32_t xh1_1 = ((qh >> (l2 + 17u)) & 1u) << 4;
		const float wlo0 = d * static_cast<float>((q0 & 0x0Fu) | xh0_0) + m;
		const float wlo1 = d * static_cast<float>((q1 & 0x0Fu) | xh0_1) + m;
		const float whi0 = d * static_cast<float>((q0 >> 4) | xh1_0) + m;
		const float whi1 = d * static_cast<float>((q1 >> 4) | xh1_1) + m;
		const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + l2;
		const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				const float2 xlo = *reinterpret_cast<const float2 *>(xt + idx0);
				const float2 xhi = *reinterpret_cast<const float2 *>(xt + idx1);
				sum[ti] += xlo.x * wlo0 + xlo.y * wlo1 + xhi.x * whi0 + xhi.y * whi1;
			}
		}
	}
	for (uint32_t b = b0; b < nb; b++) {
		if (lane < 16u) {
			const uint8_t *blk = wr + static_cast<uint64_t>(b) * 24ull;
			const float d = read_f16_le(blk);
			const float m = read_f16_le(blk + 2u);
			const uint32_t qh = read_u32_le(blk + 4u);
			const uint8_t q = blk[8u + lane];
			const uint32_t xh0 = ((qh >> lane) & 1u) << 4;
			const uint32_t xh1 = ((qh >> (lane + 16u)) & 1u) << 4;
			const float w0 = d * static_cast<float>((q & 0x0Fu) | xh0) + m;
			const float w1 = d * static_cast<float>((q >> 4) | xh1) + m;
			const uint64_t idx0 = static_cast<uint64_t>(b) * 32ull + lane;
			const uint64_t idx1 = idx0 + 16ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[idx0] * w0 + xt[idx1] * w1;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q8_0(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q8_0>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 5;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 34ull;
		const float wv = read_f16_le(blk) * static_cast<float>(static_cast<int32_t>(static_cast<int8_t>(blk[2u + lane])));
		const uint32_t idx = b * 32u + lane;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt)
				sum[ti] = fmaf(xbase[static_cast<uint64_t>(ti) * K64 + idx], wv, sum[ti]);
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q4_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q4_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 144ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qs     = blk + 16u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t qbyte = qs[j * 32u + lane];
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(qbyte & 0x0Fu) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte >> 4) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q5_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q5_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk    = wr + static_cast<uint64_t>(b) * 176ull;
		const float    d      = read_f16_le(blk);
		const float    dmin   = read_f16_le(blk + 2u);
		const uint8_t *scales = blk + 4u;
		const uint8_t *qh     = blk + 16u;
		const uint8_t *qs     = blk + 48u;
		const uint64_t b_off  = static_cast<uint64_t>(b) * 256ull;
		const uint8_t  qhb    = qh[lane];

		uint8_t u1 = 1u;
		uint8_t u2 = 2u;
		for (uint32_t j = 0u; j < 4u; j++) {
			uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
			get_scale_min_k4(2u * j,      scales, sc0, m0);
			get_scale_min_k4(2u * j + 1u, scales, sc1, m1);

			const uint8_t  qbyte = qs[j * 32u + lane];
			const uint32_t q1 = static_cast<uint32_t>(qbyte & 0x0Fu) + ((qhb & u1) ? 16u : 0u);
			const uint32_t q2 = static_cast<uint32_t>(qbyte >> 4)    + ((qhb & u2) ? 16u : 0u);
			const float w0 = (d * static_cast<float>(sc0)) * static_cast<float>(q1) -
					 (dmin * static_cast<float>(m0));
			const float w1 = (d * static_cast<float>(sc1)) * static_cast<float>(q2) -
					 (dmin * static_cast<float>(m1));
			const uint64_t idx0 = b_off + j * 64u + lane;
			const uint64_t idx1 = idx0 + 32ull;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] = fmaf(xt[idx0], w0, fmaf(xt[idx1], w1, sum[ti]));
				}
			}
			u1 <<= 2;
			u2 <<= 2;
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_q6_k(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_Q6_K>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	const uint32_t is = lane >> 4;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 210ull;
		const uint8_t *ql  = blk;
		const uint8_t *qh  = blk + 128u;
		const int8_t  *sc  = reinterpret_cast<const int8_t *>(blk + 192u);
		const float    d   = read_f16_le(blk + 208u);
		const uint64_t b_off = static_cast<uint64_t>(b) * 256ull;

		for (uint32_t n = 0u; n < 2u; n++) {
			const uint8_t *qlp = ql + n * 64u;
			const uint8_t *qhp = qh + n * 32u;
			const int8_t  *scp = sc + n * 8u;

			const uint8_t ql0 = qlp[lane];
			const uint8_t ql1 = qlp[lane + 32u];
			const uint8_t qhv = qhp[lane];

			const int32_t q1 = static_cast<int32_t>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
			const int32_t q2 = static_cast<int32_t>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
			const int32_t q3 = static_cast<int32_t>((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32;
			const int32_t q4 = static_cast<int32_t>((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32;

			const float w0 = d * static_cast<float>(scp[is + 0u]) * static_cast<float>(q1);
			const float w1 = d * static_cast<float>(scp[is + 2u]) * static_cast<float>(q2);
			const float w2 = d * static_cast<float>(scp[is + 4u]) * static_cast<float>(q3);
			const float w3 = d * static_cast<float>(scp[is + 6u]) * static_cast<float>(q4);
			const uint64_t base = b_off + n * 128ull + lane;
#pragma unroll
			for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
				if (ti < nt) {
					const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
					sum[ti] += xt[base +  0ull] * w0 +
						   xt[base + 32ull] * w1 +
						   xt[base + 64ull] * w2 +
						   xt[base + 96ull] * w3;
				}
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void matmul_nvfp4(const float   *X,
				       const uint8_t *W,
				       const float   *bias,
				       float         *Y,
				       uint32_t       n_tokens,
				       uint32_t       K,
				       uint32_t       R,
				       uint32_t       row_bytes,
				       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<GGML_NVFP4>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 6;
	const uint32_t s  = lane >> 3;
	const uint32_t xo = s * 16u + (lane & 7u);
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		const uint8_t *blk = wr + static_cast<uint64_t>(b) * 36ull;
		const float d = ue4m3_to_f32(blk[s]);
		const uint32_t q = blk[4u + lane];
		const float w0 = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
		const float w1 = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		const uint64_t idx = static_cast<uint64_t>(b) * 64ull + xo;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				const float *xt = xbase + static_cast<uint64_t>(ti) * K64;
				sum[ti] += xt[idx] * w0 + xt[idx + 8ull] * w1;
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

/*
 * K-quant / I-quant dense kernels (Q2_K, Q3_K, IQ3_XXS, IQ3_S, IQ4_XS), same grid and ABI as the other
 * matmul_<ggml> kernels: decode (nt == 1) is the wave32 dot, prefill (nt > 1) decodes the 8 weights a lane
 * owns once per super-block and applies them to up to MATMUL_TILE_T tokens.
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void matmul_ggml_super_impl(const float   *X,
						       const uint8_t *W,
						       const float   *bias,
						       float         *Y,
						       uint32_t       n_tokens,
						       uint32_t       K,
						       uint32_t       R,
						       uint32_t       row_bytes,
						       uint32_t       has_bias)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t0      = blockIdx.y * MATMUL_TILE_T;
	if (r >= R || t0 >= n_tokens)
		return;
	const uint32_t nt = (n_tokens - t0 < MATMUL_TILE_T) ? (n_tokens - t0) : MATMUL_TILE_T;
	const uint64_t K64 = static_cast<uint64_t>(K);
	const float   *xbase = X + static_cast<uint64_t>(t0) * K64;
	const uint8_t *wr = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);

	if (nt == 1u) {
		float total = dot_quant_row_wave32<QTYPE>(xbase, wr, K, lane);
		if (lane == 0u) {
			if (has_bias != 0u)
				total += bias[r];
			Y[static_cast<uint64_t>(t0) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total;
		}
		return;
	}

	const uint32_t nb = K >> 8;
	float sum[MATMUL_TILE_T] = {0, 0, 0, 0, 0, 0, 0, 0};
	for (uint32_t b = 0u; b < nb; b++) {
		float w[8];
		ggml_lane_decode8<QTYPE>(wr + static_cast<uint64_t>(b) * kSuperBlockBytes<QTYPE>, lane, w);
		const uint64_t b_off = static_cast<uint64_t>(b) << 8;
#pragma unroll
		for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
			if (ti < nt) {
				float xv[8];
				ggml_lane_load_x8<QTYPE>(xbase + static_cast<uint64_t>(ti) * K64 + b_off, lane, xv);
#pragma unroll
				for (uint32_t s = 0u; s < 8u; s++)
					sum[ti] = fmaf(xv[s], w[s], sum[ti]);
			}
		}
	}
	const float bv = (has_bias != 0u) ? bias[r] : 0.0f;
#pragma unroll
	for (uint32_t ti = 0u; ti < MATMUL_TILE_T; ti++) {
		if (ti < nt) {
			float total = wave32_sum(sum[ti]);
			if (lane == 0u)
				Y[static_cast<uint64_t>(t0 + ti) * static_cast<uint64_t>(R) + static_cast<uint64_t>(r)] = total + bv;
		}
	}
}

#define DEFINE_MATMUL_GGML_SUPER_HIP(NAME, QTYPE)                                   \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *W,                                   \
				const float   *bias,                                \
				float         *Y,                                   \
				uint32_t       n_tokens,                            \
				uint32_t       K,                                   \
				uint32_t       R,                                   \
				uint32_t       row_bytes,                           \
				uint32_t       has_bias)                            \
{                                                                                   \
	matmul_ggml_super_impl<QTYPE>(X, W, bias, Y, n_tokens, K, R, row_bytes,     \
				      has_bias);                                    \
}

DEFINE_MATMUL_GGML_SUPER_HIP(matmul_q2_k,    GGML_Q2_K)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_q3_k,    GGML_Q3_K)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq3_s,   GGML_IQ3_S)
DEFINE_MATMUL_GGML_SUPER_HIP(matmul_iq4_xs,  GGML_IQ4_XS)

#undef DEFINE_MATMUL_GGML_SUPER_HIP

/* -------------------------------------------------------------------------- */
/* 3. MoE Expert Gate+Up SwiGLU & Down Weighted Reduce (all 17 GGML types)    */
/* -------------------------------------------------------------------------- */

/*
 * moe_gate_up_swiglu_<quant>:
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_gate_up_swiglu_impl(const float   *X,
							const uint8_t *gate_w,
							const uint8_t *up_w,
							const int32_t *expert_ids,
							float         *moe_act,
							uint32_t       n_tokens,
							uint32_t       d_model,
							uint32_t       d_ff_exp,
							uint32_t       top_k,
							uint32_t       exp_start,
							uint32_t       exp_end,
							uint32_t       gate_row_bytes,
							uint32_t       up_row_bytes,
							uint64_t       gate_exp_stride,
							uint64_t       up_exp_stride,
							uint64_t       up_base_offset)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	float g, u;
	if constexpr (QTYPE == GGML_BF16) {
		dot_fp16_pair_wave32<true>(xt, grow, urow, d_model, lane, g, u);
	} else if constexpr (QTYPE == GGML_F16) {
		dot_fp16_pair_wave32<false>(xt, grow, urow, d_model, lane, g, u);
	} else {
		g = dot_quant_row_wave32<QTYPE>(xt, grow, d_model, lane);
		u = dot_quant_row_wave32<QTYPE>(xt, urow, d_model, lane);
	}
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

#define DEFINE_MOE_GATE_UP_HIP(NAME, QTYPE)                                         \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *gate_w,                              \
				const uint8_t *up_w,                                \
				const int32_t *expert_ids,                          \
				float         *moe_act,                             \
				uint32_t       n_tokens,                            \
				uint32_t       d_model,                             \
				uint32_t       d_ff_exp,                            \
				uint32_t       top_k,                               \
				uint32_t       exp_start,                           \
				uint32_t       exp_end,                             \
				uint32_t       gate_row_bytes,                      \
				uint32_t       up_row_bytes,                        \
				uint64_t       gate_exp_stride,                     \
				uint64_t       up_exp_stride,                       \
				uint64_t       up_base_offset)                      \
{                                                                                   \
	moe_gate_up_swiglu_impl<QTYPE>(X, gate_w, up_w, expert_ids, moe_act,        \
				       n_tokens, d_model, d_ff_exp, top_k,          \
				       exp_start, exp_end, gate_row_bytes,          \
				       up_row_bytes, gate_exp_stride,               \
				       up_exp_stride, up_base_offset);              \
}

DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_nvfp4,  GGML_NVFP4)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_HIP(moe_gate_up_swiglu_iq4_xs,  GGML_IQ4_XS)

#undef DEFINE_MOE_GATE_UP_HIP

extern "C" __global__ __launch_bounds__(128) void moe_gate_up_swiglu_generic(const float   *X,
						      const uint8_t *gate_w,
						      const uint8_t *up_w,
						      const int32_t *expert_ids,
						      float         *moe_act,
						      uint32_t       n_tokens,
						      uint32_t       d_model,
						      uint32_t       d_ff_exp,
						      uint32_t       top_k,
						      uint32_t       exp_start,
						      uint32_t       exp_end,
						      uint32_t       gate_type,
						      uint32_t       up_type,
						      uint32_t       gate_row_bytes,
						      uint32_t       up_row_bytes,
						      uint64_t       gate_exp_stride,
						      uint64_t       up_exp_stride,
						      uint64_t       up_base_offset)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_w + static_cast<uint64_t>(le) * gate_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(gate_row_bytes);
	const uint8_t *urow = up_w + up_base_offset + static_cast<uint64_t>(le) * up_exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(up_row_bytes);

	const float g = dot_quant_row_any(gate_type, xt, grow, d_model, lane);
	const float u = dot_quant_row_any(up_type,   xt, urow, d_model, lane);
	if (lane == 0u)
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] =
			silu_f32(g) * u;
}

/*
 * moe_gate_up_situ_<quant> (Inkling 2): fused gate+up experts with a per-expert output scale and the
 * softcapped SiTU activation
 *   g   = expert_scale[e] * (gate_row . x),  u = expert_scale[e] * (up_row . x)
 *   act = beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta))
 * Gate rows are rows [0, d_ff_exp) and up rows [d_ff_exp, 2 * d_ff_exp) of every expert plane
 * (up_base_offset = d_ff_exp * row_bytes); expert_scale is indexed by the global expert id.
 *   Grid: (ceil(d_ff_exp / 4), n_tokens * top_k, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_gate_up_situ_impl(const float   *X,
						      const uint8_t *gate_up_w,
						      const int32_t *expert_ids,
						      const float   *expert_scale,
						      float         *moe_act,
						      uint32_t       n_tokens,
						      uint32_t       d_model,
						      uint32_t       d_ff_exp,
						      uint32_t       top_k,
						      uint32_t       exp_start,
						      uint32_t       exp_end,
						      uint32_t       row_bytes,
						      uint64_t       exp_stride,
						      uint64_t       up_base_offset,
						      float          beta,
						      float          linear_beta)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t tk      = blockIdx.y;
	if (r >= d_ff_exp || tk >= n_tokens * top_k)
		return;

	const int32_t eid = expert_ids[tk];
	if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
		return;

	const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
	const uint32_t t  = tk / top_k;
	const float   *xt   = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model);
	const uint8_t *grow = gate_up_w + static_cast<uint64_t>(le) * exp_stride +
			      static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const uint8_t *urow = grow + up_base_offset;

	const float gs = expert_scale[eid];
	const float g  = dot_quant_row_wave32<QTYPE>(xt, grow, d_model, lane) * gs;
	const float u  = dot_quant_row_wave32<QTYPE>(xt, urow, d_model, lane) * gs;
	if (lane == 0u) {
		const float a = beta * tanhf(g / beta) * sigmoid_f32(g);
		const float b = linear_beta * tanhf(u / linear_beta);
		moe_act[static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp) + static_cast<uint64_t>(r)] = a * b;
	}
}

#define DEFINE_MOE_GATE_UP_SITU_HIP(NAME, QTYPE)                                    \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *X,            \
				const uint8_t *gate_up_w,                           \
				const int32_t *expert_ids,                          \
				const float   *expert_scale,                        \
				float         *moe_act,                             \
				uint32_t       n_tokens,                            \
				uint32_t       d_model,                             \
				uint32_t       d_ff_exp,                            \
				uint32_t       top_k,                               \
				uint32_t       exp_start,                           \
				uint32_t       exp_end,                             \
				uint32_t       row_bytes,                           \
				uint64_t       exp_stride,                          \
				uint64_t       up_base_offset,                      \
				float          beta,                                \
				float          linear_beta)                         \
{                                                                                   \
	moe_gate_up_situ_impl<QTYPE>(X, gate_up_w, expert_ids, expert_scale,        \
				     moe_act, n_tokens, d_model, d_ff_exp, top_k,   \
				     exp_start, exp_end, row_bytes, exp_stride,     \
				     up_base_offset, beta, linear_beta);            \
}

DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_f32,    GGML_F32)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_f16,    GGML_F16)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_bf16,   GGML_BF16)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q4_0,   GGML_Q4_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_0,   GGML_Q5_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_1,   GGML_Q5_1)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q8_0,   GGML_Q8_0)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q4_k,   GGML_Q4_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q5_k,   GGML_Q5_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q6_k,   GGML_Q6_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_nvfp4,  GGML_NVFP4)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q2_k,    GGML_Q2_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_q3_k,    GGML_Q3_K)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_GATE_UP_SITU_HIP(moe_gate_up_situ_iq4_xs,  GGML_IQ4_XS)

#undef DEFINE_MOE_GATE_UP_SITU_HIP

/*
 * moe_down_weighted_reduce_<quant>:
 *   Grid: (ceil(d_model / 4), n_tokens, 1), Block: (128, 1, 1)
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void moe_down_weighted_reduce_impl(const float   *moe_act,
							      const uint8_t *down_w,
							      const int32_t *expert_ids,
							      const float   *expert_weights,
							      float         *out,
							      uint32_t       n_tokens,
							      uint32_t       d_model,
							      uint32_t       d_ff_exp,
							      uint32_t       top_k,
							      uint32_t       exp_start,
							      uint32_t       exp_end,
							      uint32_t       down_row_bytes,
							      uint64_t       down_exp_stride)
{
	const uint32_t warp    = threadIdx.x >> 5;
	const uint32_t lane    = threadIdx.x & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	const uint32_t r       = blockIdx.x * n_warps + warp;
	const uint32_t t       = blockIdx.y;
	if (r >= d_model || t >= n_tokens)
		return;

	float acc = 0.0f;
	for (uint32_t s = 0u; s < top_k; s++) {
		const uint32_t tk = t * top_k + s;
		const int32_t eid = expert_ids[tk];
		if (eid < static_cast<int32_t>(exp_start) || eid >= static_cast<int32_t>(exp_end))
			continue;
		const uint32_t le = static_cast<uint32_t>(eid) - exp_start;
		const float   *act  = moe_act + static_cast<uint64_t>(tk) * static_cast<uint64_t>(d_ff_exp);
		const uint8_t *drow = down_w + static_cast<uint64_t>(le) * down_exp_stride +
				      static_cast<uint64_t>(r) * static_cast<uint64_t>(down_row_bytes);
		const float dv = dot_quant_row_wave32<QTYPE>(act, drow, d_ff_exp, lane);
		acc = fmaf(dv, expert_weights[tk], acc);
	}
	if (lane == 0u)
		out[static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + static_cast<uint64_t>(r)] = acc;
}

#define DEFINE_MOE_DOWN_HIP(NAME, QTYPE)                                             \
extern "C" __global__ __launch_bounds__(128) void NAME(const float   *moe_act,       \
				const uint8_t *down_w,                               \
				const int32_t *expert_ids,                           \
				const float   *expert_weights,                       \
				float         *out,                                  \
				uint32_t       n_tokens,                             \
				uint32_t       d_model,                              \
				uint32_t       d_ff_exp,                             \
				uint32_t       top_k,                                \
				uint32_t       exp_start,                            \
				uint32_t       exp_end,                              \
				uint32_t       down_row_bytes,                       \
				uint64_t       down_exp_stride)                      \
{                                                                                    \
	moe_down_weighted_reduce_impl<QTYPE>(moe_act, down_w, expert_ids,            \
					     expert_weights, out, n_tokens,          \
					     d_model, d_ff_exp, top_k, exp_start,    \
					     exp_end, down_row_bytes,                \
					     down_exp_stride);                       \
}

DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f32,    GGML_F32)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_f16,    GGML_F16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_bf16,   GGML_BF16)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_0,   GGML_Q4_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_0,   GGML_Q5_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_1,   GGML_Q5_1)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q8_0,   GGML_Q8_0)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q4_k,   GGML_Q4_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q5_k,   GGML_Q5_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q6_k,   GGML_Q6_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq4_nl, GGML_IQ4_NL)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_nvfp4,  GGML_NVFP4)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q2_k,    GGML_Q2_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_q3_k,    GGML_Q3_K)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq3_xxs, GGML_IQ3_XXS)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq3_s,   GGML_IQ3_S)
DEFINE_MOE_DOWN_HIP(moe_down_weighted_reduce_iq4_xs,  GGML_IQ4_XS)

#undef DEFINE_MOE_DOWN_HIP

/* -------------------------------------------------------------------------- */
/* 4. Matrix-core (WMMA) dense GEMM + token-grouped MoE kernels (17 types)    */
/*    matmul_<type>_wmma, moe_grouped_gate_up_swiglu_<type>_wmma,             */
/*    moe_grouped_gate_up_situ_<type>_wmma and moe_grouped_down_<type>_wmma   */
/*    on 64 x 64 x 32 tiles with 128 threads (4 wave32s). BF16 weights run    */
/*    v_wmma_f32_16x16x16_bf16, every other type decodes into f16 and runs    */
/*    v_wmma_f32_16x16x16_f16. Activations are staged as FP32 -> f16/bf16;    */
/*    accumulation is FP32.                                                   */
/* -------------------------------------------------------------------------- */

template <uint32_t QTYPE>
struct GgmlWmmaElem {
	typedef gpu_f16 type;
};
template <>
struct GgmlWmmaElem<GGML_BF16> {
	typedef gpu_bf16 type;
};

/* 16 consecutive u16 elements at p, of which `avail` are valid; the rest read as 0. */
__device__ __forceinline__ void ggml_wmma_ld_u16x16(const uint16_t *p, uint32_t avail, uint32_t (&pk)[8])
{
	if (avail >= 16u && (reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
		const uint32_t *p32 = reinterpret_cast<const uint32_t *>(p);
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++)
			pk[j] = p32[j];
	} else {
#pragma unroll
		for (uint32_t j = 0u; j < 8u; j++) {
			const uint32_t lo = (2u * j < avail) ? p[2u * j] : 0u;
			const uint32_t hi = (2u * j + 1u < avail) ? p[2u * j + 1u] : 0u;
			pk[j]             = lo | (hi << 16);
		}
	}
}

/*
 * Stage B[n0 .. n0 + 64) x [k0, k0 + 32) of one weight matrix (rows of `row_bytes` bytes starting
 * at w) as sh_B[64][WMMA_LDS]. Thread (row = tid >> 1, kh = tid & 1) decodes the 16 elements
 * [k0 + 16 * kh, +16) of row n0 + row; rows >= n_valid and elements >= K are zero. Block formats
 * guarantee K % 32 == 0 (K % 256 == 0 for the K-/I-quants), so a BK step never straddles a block.
 */
template <uint32_t QTYPE>
__device__ __forceinline__ void ggml_wmma_load_b_tile(typename GgmlWmmaElem<QTYPE>::type *sh_B,
						      const uint8_t *w,
						      uint32_t       row_bytes,
						      uint32_t       n0,
						      uint32_t       n_valid,
						      uint32_t       k0,
						      uint32_t       K,
						      uint32_t       tid)
{
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const uint32_t row = tid >> 1;
	const uint32_t kh  = tid & 1u;
	T             *dst = sh_B + row * WMMA_LDS + kh * 16u;
	const uint32_t n   = n0 + row;
	const uint32_t kb  = k0 + kh * 16u;
	if (n >= n_valid || kb >= K) {
		wmma_zero16<T>(dst);
		return;
	}
	const uint8_t *wr = w + static_cast<uint64_t>(n) * static_cast<uint64_t>(row_bytes);

	if constexpr (QTYPE == GGML_F32) {
		const float *wf = reinterpret_cast<const float *>(wr) + kb;
		float        v[16];
		if (kb + 16u <= K && (reinterpret_cast<uintptr_t>(wf) & 15u) == 0u) {
#pragma unroll
			for (uint32_t j = 0u; j < 4u; j++) {
				const float4 f = reinterpret_cast<const float4 *>(wf)[j];
				v[4u * j + 0u] = f.x;
				v[4u * j + 1u] = f.y;
				v[4u * j + 2u] = f.z;
				v[4u * j + 3u] = f.w;
			}
		} else {
#pragma unroll
			for (uint32_t e = 0u; e < 16u; e++)
				v[e] = (kb + e < K) ? wf[e] : 0.0f;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_F16 || QTYPE == GGML_BF16) {
		uint32_t pk[8];
		ggml_wmma_ld_u16x16(reinterpret_cast<const uint16_t *>(wr) + kb, K - kb, pk);
		wmma_store_pk16<T>(dst, pk);
	} else if constexpr (QTYPE == GGML_Q4_0 || QTYPE == GGML_IQ4_NL) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 18ull;
		const float    d   = read_f16_le(blk);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[2u + e];
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			if constexpr (QTYPE == GGML_Q4_0)
				v[e] = d * static_cast<float>(static_cast<int32_t>(nib) - 8);
			else
				v[e] = d * static_cast<float>(static_cast<int32_t>(kvalues_iq4nl[nib]));
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_0) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 22ull;
		const float    d   = read_f16_le(blk);
		const uint32_t qh  = read_u32_le(blk + 2u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[6u + e];
			const uint32_t xh  = ((qh >> (e + 16u * kh)) & 1u) << 4;
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * (static_cast<float>(nib | xh) - 16.0f);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_1) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 24ull;
		const float    d   = read_f16_le(blk);
		const float    m   = read_f16_le(blk + 2u);
		const uint32_t qh  = read_u32_le(blk + 4u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = blk[8u + e];
			const uint32_t xh  = ((qh >> (e + 16u * kh)) & 1u) << 4;
			const uint32_t nib = (kh != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = d * static_cast<float>(nib | xh) + m;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q8_0) {
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 5) * 34ull;
		const float    d   = read_f16_le(blk);
		const int8_t  *qs  = reinterpret_cast<const int8_t *>(blk + 2u + kh * 16u);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++)
			v[e] = d * static_cast<float>(qs[e]);
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q4_K) {
		/* 32-element step = one half of a 64-element group j: low (hi = 0) or high (hi = 1) nibbles */
		const uint32_t kk  = k0 & 255u;
		const uint32_t j   = kk >> 6;
		const uint32_t hi  = (kk >> 5) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 144ull;
		uint8_t        sc = 0, mn = 0;
		get_scale_min_k4(2u * j + hi, blk + 4u, sc, mn);
		const float    dd = read_f16_le(blk) * static_cast<float>(sc);
		const float    mm = read_f16_le(blk + 2u) * static_cast<float>(mn);
		const uint8_t *qs = blk + 16u + j * 32u + kh * 16u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = dd * static_cast<float>(nib) - mm;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q5_K) {
		const uint32_t kk  = k0 & 255u;
		const uint32_t j   = kk >> 6;
		const uint32_t hi  = (kk >> 5) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 176ull;
		uint8_t        sc = 0, mn = 0;
		get_scale_min_k4(2u * j + hi, blk + 4u, sc, mn);
		const float    dd = read_f16_le(blk) * static_cast<float>(sc);
		const float    mm = read_f16_le(blk + 2u) * static_cast<float>(mn);
		const uint8_t *qh = blk + 16u + kh * 16u;
		const uint8_t *qs = blk + 48u + j * 32u + kh * 16u;
		const uint32_t u  = (hi != 0u) ? (2u << (2u * j)) : (1u << (2u * j));
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			const uint32_t q5  = nib + (((qh[e] & u) != 0u) ? 16u : 0u);
			v[e]               = dd * static_cast<float>(q5) - mm;
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q6_K) {
		/* 32-element step = quarter qd of 128-element half n; lanes l = 16 * kh + e */
		const uint32_t kk  = k0 & 255u;
		const uint32_t n2  = kk >> 7;
		const uint32_t qd  = (kk >> 5) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(k0 >> 8) * 210ull;
		const uint8_t *ql  = blk + n2 * 64u + (((qd & 1u) != 0u) ? 32u : 0u) + kh * 16u;
		const uint8_t *qh  = blk + 128u + n2 * 32u + kh * 16u;
		const int8_t   sc  = reinterpret_cast<const int8_t *>(blk + 192u)[n2 * 8u + kh + 2u * qd];
		const float    ds  = read_f16_le(blk + 208u) * static_cast<float>(sc);
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t lb  = ql[e];
			const uint32_t nib = (qd >= 2u) ? (lb >> 4) : (lb & 0x0Fu);
			const uint32_t h2  = (static_cast<uint32_t>(qh[e]) >> (2u * qd)) & 3u;
			v[e] = ds * static_cast<float>(static_cast<int32_t>(nib | (h2 << 4)) - 32);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_NVFP4) {
		/* A 16-element lane step is exactly one UE4M3 sub-block s of 64-element block kb >> 6 */
		const uint32_t s   = (kb >> 4) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 6) * 36ull;
		const float    d   = ue4m3_to_f32(blk[s]);
		const uint8_t *qs  = blk + 4u + s * 8u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 8u; e++) {
			const uint32_t q = qs[e];
			v[e]      = d * static_cast<float>(kvalues_nvfp4[q & 0x0Fu]);
			v[e + 8u] = d * static_cast<float>(kvalues_nvfp4[q >> 4]);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q2_K) {
		/* A 16-element lane step lies inside one 16-element scale group g of the super-block */
		const uint32_t eb  = kb & 255u;
		const uint32_t g   = eb >> 4;
		const uint32_t j   = (eb >> 5) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 8) * 84ull;
		const uint32_t sc  = blk[g];
		const float    dl  = read_f16_le(blk + 80u) * static_cast<float>(sc & 0x0Fu);
		const float    ml  = read_f16_le(blk + 82u) * static_cast<float>(sc >> 4);
		const uint8_t *qp  = blk + 16u + (eb >> 7) * 32u + (g & 1u) * 16u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++)
			v[e] = dl * static_cast<float>((qp[e] >> (2u * j)) & 3u) - ml;
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_Q3_K) {
		const uint32_t eb  = kb & 255u;
		const uint32_t g   = eb >> 4;
		const uint32_t j   = (eb >> 5) & 3u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 8) * 110ull;
		const float    dl  = read_f16_le(blk + 108u) * static_cast<float>(ggml_q3k_scale6(blk + 96u, g) - 32);
		const uint8_t *qp  = blk + 32u + (eb >> 7) * 32u + (g & 1u) * 16u;
		const uint8_t *hp  = blk + (g & 1u) * 16u;
		const uint32_t hb  = (eb >> 7) * 4u + j; /* hmask bit of this 2-bit field */
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const int32_t q3 = static_cast<int32_t>((qp[e] >> (2u * j)) & 3u) -
					   ((((hp[e] >> hb) & 1u) != 0u) ? 0 : 4);
			v[e] = dl * static_cast<float>(q3);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ4_XS) {
		/* A 16-element lane step is the low (hi = 0) or high (hi = 1) nibbles of sub-block ib */
		const uint32_t eb  = kb & 255u;
		const uint32_t ib  = eb >> 5;
		const uint32_t hi  = (eb >> 4) & 1u;
		const uint8_t *blk = wr + static_cast<uint64_t>(kb >> 8) * 136ull;
		const float    dl  = read_f16_le(blk) * static_cast<float>(ggml_iq4xs_scale6(blk, ib) - 32);
		const uint8_t *qs  = blk + 8u + ib * 16u;
		float          v[16];
#pragma unroll
		for (uint32_t e = 0u; e < 16u; e++) {
			const uint32_t q   = qs[e];
			const uint32_t nib = (hi != 0u) ? (q >> 4) : (q & 0x0Fu);
			v[e]               = dl * static_cast<float>(kvalues_iq4nl[nib]);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ3_XXS) {
		/* A 16-element lane step is the two 8-element groups l0, l0 + 1 of sub-block ib32 */
		const uint32_t eb    = kb & 255u;
		const uint32_t ib32  = eb >> 5;
		const uint32_t l0    = (eb >> 3) & 3u;
		const uint8_t *blk   = wr + static_cast<uint64_t>(kb >> 8) * 98ull;
		const uint32_t aux32 = read_u32_le(blk + 66u + 4u * ib32);
		const float    db    = read_f16_le(blk) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
		const uint8_t *qs    = blk + 2u + ib32 * 8u + l0 * 2u;
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t signs = kIqSigns[(aux32 >> (7u * (l0 + grp))) & 127u];
			ggml_iq3_group8(kIq3xxsGrid[qs[2u * grp]], kIq3xxsGrid[qs[2u * grp + 1u]], signs, db, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	} else if constexpr (QTYPE == GGML_IQ3_S) {
		const uint32_t eb   = kb & 255u;
		const uint32_t sb   = eb >> 5;
		const uint32_t l0   = (eb >> 3) & 3u;
		const uint8_t *blk  = wr + static_cast<uint64_t>(kb >> 8) * 110ull;
		const uint32_t high = blk[66u + sb];
		const uint32_t nib  = (blk[106u + (sb >> 1)] >> (4u * (sb & 1u))) & 0x0Fu;
		const float    db   = read_f16_le(blk) * static_cast<float>(1u + 2u * nib);
		const uint8_t *qs   = blk + 2u + sb * 8u + l0 * 2u;
		const uint8_t *sg   = blk + 74u + sb * 4u + l0;
		float          v[16];
#pragma unroll
		for (uint32_t grp = 0u; grp < 2u; grp++) {
			const uint32_t l  = l0 + grp;
			const uint32_t i1 = qs[2u * grp] | ((high << (8u - 2u * l)) & 256u);
			const uint32_t i2 = qs[2u * grp + 1u] | ((high << (7u - 2u * l)) & 256u);
			ggml_iq3_group8(kIq3sGrid[i1], kIq3sGrid[i2], sg[grp], db, v + 8u * grp);
		}
		wmma_store_f32x16<T>(dst, v);
	}
}

template <uint32_t QTYPE>
__device__ __forceinline__ void matmul_ggml_wmma_impl(const float   *X,
						      const uint8_t *W,
						      const float   *bias,
						      float         *Y,
						      uint32_t       n_tokens,
						      uint32_t       K,
						      uint32_t       R,
						      uint32_t       row_bytes,
						      uint32_t       has_bias)
{
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const uint32_t n0 = blockIdx.x * WMMA_BN;
	const uint32_t m0 = blockIdx.y * WMMA_BM;
	if (n0 >= R || m0 >= n_tokens)
		return;
	const uint32_t rows_valid = (n_tokens - m0 < WMMA_BM) ? (n_tokens - m0) : WMMA_BM;
	hip_wmma_gemm_block<T>(X + static_cast<uint64_t>(m0) * K, rows_valid, K,
			       Y + static_cast<uint64_t>(m0) * R, R, bias, has_bias, n0, R,
			       [&](T *sh_B, uint32_t k0, uint32_t tid) {
				       ggml_wmma_load_b_tile<QTYPE>(sh_B, W, row_bytes, n0, R, k0, K, tid);
			       });
}

template <uint32_t QTYPE>
__device__ __forceinline__ void moe_grouped_gate_up_ggml_wmma_impl(const float      *sorted_x,
								   const uint8_t    *gate_w,
								   const uint8_t    *up_w,
								   const HipMoeTile *tile_map,
								   const uint32_t   *tile_count,
								   float            *sorted_act,
								   uint32_t          d_model,
								   uint32_t          d_ff_exp,
								   uint32_t          gate_row_bytes,
								   uint32_t          up_row_bytes,
								   uint64_t          gate_exp_stride,
								   uint64_t          up_exp_stride,
								   uint64_t          up_base_offset)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;
	const uint8_t *gw = gate_w + static_cast<uint64_t>(tile.local_exp) * gate_exp_stride;
	const uint8_t *uw = up_w + up_base_offset + static_cast<uint64_t>(tile.local_exp) * up_exp_stride;
	hip_wmma_gemm2_swiglu_block<T>(sorted_x + static_cast<uint64_t>(tile.m_start) * d_model,
				       tile.m_len, d_model,
				       sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp,
				       d_ff_exp, n0, d_ff_exp,
				       [&](T *sh_B, uint32_t k0, uint32_t tid) {
					       ggml_wmma_load_b_tile<QTYPE>(sh_B, gw, gate_row_bytes, n0,
									    d_ff_exp, k0, d_model, tid);
				       },
				       [&](T *sh_B, uint32_t k0, uint32_t tid) {
					       ggml_wmma_load_b_tile<QTYPE>(sh_B, uw, up_row_bytes, n0,
									    d_ff_exp, k0, d_model, tid);
				       });
}

/* Fused SiTU epilogue (Inkling 2): scaled gate + up -> beta * tanh(g / beta) * sigmoid(g) * (linear_beta * tanh(u / linear_beta)). */
__device__ __forceinline__ void ggml_wmma_epilogue_situ_store(float       *Out,
							      uint32_t     ldo,
							      const f32x8 (&cg)[2][2],
							      const f32x8 (&cu)[2][2],
							      uint32_t     rows_valid,
							      uint32_t     n0,
							      uint32_t     n_valid,
							      float        expert_scale,
							      float        beta,
							      float        linear_beta,
							      uint32_t     wave,
							      uint32_t     lane)
{
	const uint32_t wm = wave >> 1;
	const uint32_t wn = wave & 1u;
#pragma unroll
	for (uint32_t fi = 0u; fi < 2u; fi++) {
		for (uint32_t fj = 0u; fj < 2u; fj++) {
#pragma unroll
			for (uint32_t e = 0u; e < 8u; e++) {
				const uint32_t col = n0 + wn * 32u + fj * 16u + wmma_c_col(lane, e);
				const uint32_t row = wm * 32u + fi * 16u + wmma_c_row(lane, e);
				if (col < n_valid && row < rows_valid) {
					const float g = cg[fi][fj][e] * expert_scale;
					const float u = cu[fi][fj][e] * expert_scale;
					const float a = beta * tanhf(g / beta) * sigmoid_f32(g);
					const float b = linear_beta * tanhf(u / linear_beta);
					Out[static_cast<uint64_t>(row) * ldo + col] = a * b;
				}
			}
		}
	}
}

template <typename T, typename GLoad, typename ULoad>
__device__ __forceinline__ void ggml_wmma_gemm2_situ_block(const float *X,
							   uint32_t     rows_valid,
							   uint32_t     K,
							   float       *Out,
							   uint32_t     ldo,
							   uint32_t     n0,
							   uint32_t     n_valid,
							   float        expert_scale,
							   float        beta,
							   float        linear_beta,
							   const GLoad &load_g,
							   const ULoad &load_u)
{
	__shared__ T sh_A[WMMA_BM * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bg[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));
	__shared__ T sh_Bu[WMMA_BN * WMMA_LDS] __attribute__((aligned(16)));

	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;

	f32x8 cg[2][2];
	f32x8 cu[2][2];
#pragma unroll
	for (uint32_t i = 0u; i < 2u; i++) {
#pragma unroll
		for (uint32_t j = 0u; j < 2u; j++) {
			cg[i][j] = wmma_zero_acc();
			cu[i][j] = wmma_zero_acc();
		}
	}

	for (uint32_t k0 = 0u; k0 < K; k0 += WMMA_BK) {
		hip_wmma_load_a_tile<T>(sh_A, X, rows_valid, k0, K, tid);
		load_g(sh_Bg, k0, tid);
		load_u(sh_Bu, k0, tid);
		__syncthreads();
		hip_wmma_kstep2<T>(sh_A, sh_Bg, sh_Bu, cg, cu, wave, lane);
		__syncthreads();
	}
	ggml_wmma_epilogue_situ_store(Out, ldo, cg, cu, rows_valid, n0, n_valid,
				      expert_scale, beta, linear_beta, wave, lane);
}

template <uint32_t QTYPE>
__device__ __forceinline__ void moe_grouped_gate_up_situ_ggml_wmma_impl(const float      *sorted_x,
									const uint8_t    *gate_up_w,
									const float      *expert_scale,
									const HipMoeTile *tile_map,
									const uint32_t   *tile_count,
									float            *sorted_act,
									uint32_t          d_model,
									uint32_t          d_ff_exp,
									uint32_t          exp_start,
									uint32_t          row_bytes,
									uint64_t          exp_stride,
									uint64_t          up_base_offset,
									float             beta,
									float             linear_beta)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_ff_exp)
		return;
	const uint8_t *gw = gate_up_w + static_cast<uint64_t>(tile.local_exp) * exp_stride;
	const uint8_t *uw = gw + up_base_offset;
	const float    gs = expert_scale[exp_start + tile.local_exp];
	ggml_wmma_gemm2_situ_block<T>(sorted_x + static_cast<uint64_t>(tile.m_start) * d_model,
				      tile.m_len, d_model,
				      sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp,
				      d_ff_exp, n0, d_ff_exp, gs, beta, linear_beta,
				      [&](T *sh_B, uint32_t k0, uint32_t tid) {
					      ggml_wmma_load_b_tile<QTYPE>(sh_B, gw, row_bytes, n0,
									   d_ff_exp, k0, d_model, tid);
				      },
				      [&](T *sh_B, uint32_t k0, uint32_t tid) {
					      ggml_wmma_load_b_tile<QTYPE>(sh_B, uw, row_bytes, n0,
									   d_ff_exp, k0, d_model, tid);
				      });
}

template <uint32_t QTYPE>
__device__ __forceinline__ void moe_grouped_down_ggml_wmma_impl(const float      *sorted_act,
								const uint8_t    *down_w,
								const HipMoeTile *tile_map,
								const uint32_t   *tile_count,
								float            *sorted_out,
								uint32_t          d_ff_exp,
								uint32_t          d_model,
								uint32_t          down_row_bytes,
								uint64_t          down_exp_stride)
{
	if (blockIdx.y >= tile_count[0])
		return;
	typedef typename GgmlWmmaElem<QTYPE>::type T;
	const HipMoeTile tile = tile_map[blockIdx.y];
	const uint32_t   n0   = blockIdx.x * WMMA_BN;
	if (n0 >= d_model)
		return;
	const uint8_t *dw = down_w + static_cast<uint64_t>(tile.local_exp) * down_exp_stride;
	hip_wmma_gemm_block<T>(sorted_act + static_cast<uint64_t>(tile.m_start) * d_ff_exp,
			       tile.m_len, d_ff_exp,
			       sorted_out + static_cast<uint64_t>(tile.m_start) * d_model,
			       d_model, nullptr, 0u, n0, d_model,
			       [&](T *sh_B, uint32_t k0, uint32_t tid) {
				       ggml_wmma_load_b_tile<QTYPE>(sh_B, dw, down_row_bytes, n0,
								    d_model, k0, d_ff_exp, tid);
			       });
}

#define DEFINE_GGML_WMMA_HIP(TYPE_NAME, QTYPE)                                             \
extern "C" __global__ __launch_bounds__(128) void matmul_##TYPE_NAME##_wmma(               \
	const float   *X,                                                                  \
	const uint8_t *W,                                                                  \
	const float   *bias,                                                               \
	float         *Y,                                                                  \
	uint32_t       n_tokens,                                                           \
	uint32_t       K,                                                                  \
	uint32_t       R,                                                                  \
	uint32_t       row_bytes,                                                          \
	uint32_t       has_bias)                                                           \
{                                                                                          \
	matmul_ggml_wmma_impl<QTYPE>(X, W, bias, Y, n_tokens, K, R, row_bytes, has_bias);  \
}                                                                                          \
extern "C" __global__ __launch_bounds__(128) void                                          \
moe_grouped_gate_up_swiglu_##TYPE_NAME##_wmma(const float      *sorted_x,                  \
					      const uint8_t    *gate_w,                    \
					      const uint8_t    *up_w,                      \
					      const HipMoeTile *tile_map,                  \
					      const uint32_t   *tile_count,                \
					      float            *sorted_act,                \
					      uint32_t          d_model,                   \
					      uint32_t          d_ff_exp,                  \
					      uint32_t          gate_row_bytes,            \
					      uint32_t          up_row_bytes,              \
					      uint64_t          gate_exp_stride,           \
					      uint64_t          up_exp_stride,             \
					      uint64_t          up_base_offset)            \
{                                                                                          \
	moe_grouped_gate_up_ggml_wmma_impl<QTYPE>(sorted_x, gate_w, up_w, tile_map,        \
						  tile_count, sorted_act, d_model, d_ff_exp, \
						  gate_row_bytes, up_row_bytes,            \
						  gate_exp_stride, up_exp_stride,          \
						  up_base_offset);                         \
}                                                                                          \
extern "C" __global__ __launch_bounds__(128) void                                          \
moe_grouped_gate_up_situ_##TYPE_NAME##_wmma(const float      *sorted_x,                    \
					    const uint8_t    *gate_up_w,                   \
					    const float      *expert_scale,                \
					    const HipMoeTile *tile_map,                    \
					    const uint32_t   *tile_count,                  \
					    float            *sorted_act,                  \
					    uint32_t          d_model,                     \
					    uint32_t          d_ff_exp,                    \
					    uint32_t          exp_start,                   \
					    uint32_t          row_bytes,                   \
					    uint64_t          exp_stride,                  \
					    uint64_t          up_base_offset,              \
					    float             beta,                        \
					    float             linear_beta)                 \
{                                                                                          \
	moe_grouped_gate_up_situ_ggml_wmma_impl<QTYPE>(sorted_x, gate_up_w, expert_scale,  \
						       tile_map, tile_count, sorted_act,   \
						       d_model, d_ff_exp, exp_start,       \
						       row_bytes, exp_stride,              \
						       up_base_offset, beta, linear_beta); \
}                                                                                          \
extern "C" __global__ __launch_bounds__(128) void                                          \
moe_grouped_down_##TYPE_NAME##_wmma(const float      *sorted_act,                          \
				    const uint8_t    *down_w,                              \
				    const HipMoeTile *tile_map,                            \
				    const uint32_t   *tile_count,                          \
				    float            *sorted_out,                          \
				    uint32_t          d_ff_exp,                            \
				    uint32_t          d_model,                             \
				    uint32_t          down_row_bytes,                      \
				    uint64_t          down_exp_stride)                     \
{                                                                                          \
	moe_grouped_down_ggml_wmma_impl<QTYPE>(sorted_act, down_w, tile_map, tile_count,   \
					       sorted_out, d_ff_exp, d_model,              \
					       down_row_bytes, down_exp_stride);           \
}

DEFINE_GGML_WMMA_HIP(f32,    GGML_F32)
DEFINE_GGML_WMMA_HIP(f16,    GGML_F16)
DEFINE_GGML_WMMA_HIP(bf16,   GGML_BF16)
DEFINE_GGML_WMMA_HIP(q4_0,   GGML_Q4_0)
DEFINE_GGML_WMMA_HIP(q5_0,   GGML_Q5_0)
DEFINE_GGML_WMMA_HIP(q5_1,   GGML_Q5_1)
DEFINE_GGML_WMMA_HIP(q8_0,   GGML_Q8_0)
DEFINE_GGML_WMMA_HIP(q4_k,   GGML_Q4_K)
DEFINE_GGML_WMMA_HIP(q5_k,   GGML_Q5_K)
DEFINE_GGML_WMMA_HIP(q6_k,   GGML_Q6_K)
DEFINE_GGML_WMMA_HIP(iq4_nl, GGML_IQ4_NL)
DEFINE_GGML_WMMA_HIP(nvfp4,  GGML_NVFP4)
DEFINE_GGML_WMMA_HIP(q2_k,    GGML_Q2_K)
DEFINE_GGML_WMMA_HIP(q3_k,    GGML_Q3_K)
DEFINE_GGML_WMMA_HIP(iq3_xxs, GGML_IQ3_XXS)
DEFINE_GGML_WMMA_HIP(iq3_s,   GGML_IQ3_S)
DEFINE_GGML_WMMA_HIP(iq4_xs,  GGML_IQ4_XS)

#undef DEFINE_GGML_WMMA_HIP


/* -------------------------------------------------------------------------- */
/* Sparse-block exact GEMV for HeadScreen exact verification                  */
/*   Grid: (grid_blocks * 32, n_tokens, 1), Block: (128, 1, 1)                */
/*   128 rows/block split across 32 sub-tiles * 4 wave32 warps/WG.            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void matmul_ggml_blocks(
	const float    *X,
	const uint8_t  *W,
	float          *Y,
	uint32_t        n_tokens,
	uint32_t        K,
	uint32_t        R,
	uint32_t        qtype,
	uint32_t        row_bytes,
	uint32_t        y_stride_floats,
	uint32_t        n_blocks,
	const uint8_t  *block_flags,
	const uint32_t *block_ids,
	const uint32_t *block_counts,
	uint32_t        max_hot_blocks,
	uint32_t        use_ids)
{
	const uint32_t warp       = threadIdx.x >> 5;
	const uint32_t lane       = threadIdx.x & 31u;
	const uint32_t slot       = blockIdx.x >> 5;
	const uint32_t sub        = blockIdx.x & 31u;
	const uint32_t t          = blockIdx.y;
	const uint32_t row_in_blk = (sub << 2) + warp;
	if (t >= n_tokens)
		return;

	uint32_t blk     = slot;
	uint64_t out_idx = 0ull;
	if (use_ids != 0u) {
		if (slot >= max_hot_blocks)
			return;
		out_idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(y_stride_floats) +
			  static_cast<uint64_t>(slot) * 128ull + static_cast<uint64_t>(row_in_blk);
		if (slot >= block_counts[t]) {
			if (lane == 0u)
				Y[out_idx] = -INFINITY;
			return;
		}
		blk = block_ids[static_cast<uint64_t>(t) * static_cast<uint64_t>(max_hot_blocks) + slot];
	} else {
		if (slot >= n_blocks)
			return;
		if (block_flags[static_cast<uint64_t>(t) * static_cast<uint64_t>(n_blocks) + slot] == 0u)
			return;
		out_idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(y_stride_floats) +
			  (static_cast<uint64_t>(blk) << 7) + static_cast<uint64_t>(row_in_blk);
	}

	const uint32_t r = (blk << 7) + row_in_blk;
	if (r >= R) {
		if (use_ids != 0u && lane == 0u)
			Y[out_idx] = -INFINITY;
		return;
	}

	const float   *xt  = X + static_cast<uint64_t>(t) * static_cast<uint64_t>(K);
	const uint8_t *wr  = W + static_cast<uint64_t>(r) * static_cast<uint64_t>(row_bytes);
	const float    dot = dot_quant_row_any(qtype, xt, wr, K, lane);
	if (lane == 0u)
		Y[out_idx] = dot;
}
#endif /* CINDER_QUANT_GGML_HIP */
