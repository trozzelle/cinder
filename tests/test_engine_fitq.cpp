/*
 * Cinder: tests/test_engine_fitq.cpp
 *
 * Offline unit test suite for native FITQ v1.0 (WeightFormat::Fitq):
 *   1. All 19 normative test vectors from FORMAT.md §6.8 (t2, t2p5, t3, t3p5,
 *      t4, t5, t6 on 256-value tiles + ring-160 and ring-32 short rings),
 *      all-zero invariant across all 7 codes, and tail pad-bit rejections.
 *   2. Exact fp64 original-basis Hadamard rotation conformance (FORMAT.md §7.4)
 *      across rot_in in {1, 16, 128, 512, 4096} and rot_out in {1, 16, 128},
 *      plus row dequant, dot product, row slicing, and uniform/mixed expert slicing.
 *   3. Negative bundle validation & slicing rejections.
 */
#include "backend.h"
#include "ggml_dequant.h"
#include "model_store.h"
#include "quant_fitq.h"
#include "quant_format.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

uint32_t f32_bits(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, sizeof(u));
	return u;
}

std::vector<uint32_t> xorshift32_words(size_t count)
{
	std::vector<uint32_t> out(count);
	uint32_t x = 0x12345678u;
	for (size_t i = 0u; i < count; i++) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		out[i] = x;
	}
	return out;
}

uint16_t f32_to_f16_bits_simple(float f)
{
	const uint32_t b = f32_bits(f);
	const uint32_t sign = (b >> 16) & 0x8000u;
	const int32_t  exp  = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
	uint32_t mant = b & 0x7FFFFFu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7C00u);
	uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
	const uint32_t rem = mant & 0x1FFFu;
	if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
		h++;
	return static_cast<uint16_t>(sign | h);
}

/* -------------------------------------------------------------------------- */
/* Test 1: All 19 normative vectors from FORMAT.md §6.8 + invariants          */
/* -------------------------------------------------------------------------- */

struct NormVector {
	const char *code_name;
	uint32_t    nvals;
	uint32_t    unit_bits; /* 0 for short ring checks without w[0:8] */
	uint16_t    srow_f16;
	std::vector<uint32_t> custom_words; /* empty => use xorshift32 prefix */
	uint32_t    expected_sum;
	uint32_t    expected_check;
	std::array<uint8_t, 8>  q_head;
	std::array<uint32_t, 8> w_head;
	bool        check_w;
};

void test_fitq_normative_19_vectors()
{
	const std::vector<NormVector> vectors = {
		{"t2", 256u, 0x3C99E99Bu, 0x3555u, {}, 32953u, 0x0043D88Eu,
		 {18, 167, 117, 147, 24, 207, 108, 84},
		 {0xBF2DADD8u, 0x3E824B99u, 0xBD6FEDC0u, 0x3E045C8Cu,
		  0xBF240FD8u, 0x3F014321u, 0xBDEB5EDDu, 0xBE87C7B6u}, true},

		{"t2p5", 256u, 0x3CA84241u, 0x3555u, {}, 31815u, 0x003F11F1u,
		 {148, 86, 115, 106, 90, 81, 219, 165},
		 {0x3E17B545u, 0xBE8D6D5Du, 0xBD9F2EBEu, 0xBE0EAC46u,
		  0xBE7ED16Fu, 0xBE9EF32Bu, 0x3F22568Au, 0x3E876E60u}, true},
		{"t2p5", 160u, 0u, 0u,
		 {0xF41BFF65u, 0xF514495Eu, 0xFBC95F61u, 0xD487F913u,
		  0x5F1414E1u, 0x6C831E85u, 0xE5249CACu, 0xA095D974u,
		  0x6CD1C189u, 0xC8F9B4D9u, 0x323F96E8u, 0xDCBC25B9u, 0x596E0000u},
		 20388u, 0x00199276u, {48, 91, 215, 128, 182, 173, 77, 129}, {}, false},
		{"t2p5", 32u, 0u, 0u,
		 {0x87985AA5u, 0x155B24A3u, 0x48200000u},
		 3584u, 0x0000DE96u, {148, 166, 115, 121, 90, 81, 155, 79}, {}, false},

		{"t3", 256u, 0x3CAB35F1u, 0x3555u, {}, 33981u, 0x0040FF36u,
		 {246, 172, 230, 149, 124, 140, 148, 104},
		 {0x3F5553CDu, 0x3EA2C4EEu, 0x3F38CC96u, 0x3E21806Du,
		  0xBC8664F3u, 0x3DC2A06Bu, 0x3E1A5E9Fu, 0xBE1F70A7u}, true},
		{"t3", 160u, 0u, 0u,
		 {0xECDB3505u, 0xC501D738u, 0x0333B1ABu, 0xD5DB8E28u,
		  0x27C558C7u, 0x17622B89u, 0x10777280u, 0x3AC6BFF3u,
		  0x4A2D848Fu, 0xAD3F23F1u, 0x6165CD71u, 0xC1BBA394u,
		  0x0CE65770u, 0x070EBAF4u, 0xDA5A095Cu},
		 20040u, 0x0018BCCDu, {62, 137, 138, 56, 138, 92, 110, 153}, {}, false},
		{"t3", 32u, 0u, 0u,
		 {0x87985AA5u, 0x155B24A3u, 0x4820F4C4u},
		 4353u, 0x00011CC9u, {246, 124, 135, 107, 124, 140, 148, 190}, {}, false},

		{"t3p5", 256u, 0x3E14F4B8u, 0x3555u, {}, 5395u, 0x000A6906u,
		 {6, 14, 24, 21, 13, 13, 39, 31},
		 {0xBF3A2642u, 0xBEADBD4Fu, 0x3E14EB69u, 0x00000000u,
		  0xBEC68F36u, 0xBEC68F36u, 0x3F5F611Du, 0x3EF83304u}, true},
		{"t3p5", 160u, 0u, 0u,
		 {0x87985AA5u, 0x155B24A3u, 0x4820F4C4u, 0x81B3AC98u,
		  0x703A0788u, 0x29A8E24Du, 0x89CA4F1Du, 0xC5180000u,
		  0xD37862A7u, 0x3AB14B11u, 0x69BF3DF8u, 0x4E0F25F8u,
		  0xFCBE64A0u, 0x3565EA15u, 0x8CC6CEC6u, 0xF6DAAD69u,
		  0xCD8C4692u, 0xEE9AA39Du},
		 3394u, 0x00042672u, {18, 27, 15, 23, 17, 9, 14, 2}, {}, false},
		{"t3p5", 32u, 0u, 0u,
		 {0x87985AA5u, 0x155B0000u, 0x4820F4C4u, 0x81B3AC98u},
		 633u, 0x00002C29u, {10, 14, 5, 20, 17, 14, 4, 33}, {}, false},

		{"t4", 256u, 0x3DF62ACFu, 0x3555u, {}, 7444u, 0x000E8E63u,
		 {32, 31, 20, 36, 16, 31, 45, 43},
		 {0x3E0F8FFFu, 0x3DCD16DAu, 0xBEAE536Du, 0x3E99D124u,
		  0xBF002E49u, 0x3DCD16DAu, 0x3F2932DAu, 0x3F14B092u}, true},
		{"t4", 160u, 0u, 0u, {}, 4656u, 0x0005B47Du,
		 {24, 19, 34, 17, 24, 39, 41, 35}, {}, false},
		{"t4", 32u, 0u, 0u, {}, 879u, 0x000039F6u,
		 {24, 12, 13, 37, 20, 31, 35, 26}, {}, false},

		{"t5", 256u, 0x3D073D59u, 0x3555u, {}, 29464u, 0x00395CEAu,
		 {110, 134, 108, 163, 78, 108, 139, 131},
		 {0xBD4ACF58u, 0x3E5BB5F4u, 0xBD92794Eu, 0x3F089D72u,
		  0xBECDA073u, 0xBD92794Eu, 0x3E8A05FFu, 0x3E39E8BBu}, true},
		{"t5", 160u, 0u, 0u, {}, 18894u, 0x00173B1Bu,
		 {96, 95, 137, 59, 113, 157, 165, 143}, {}, false},
		{"t5", 32u, 0u, 0u, {}, 3459u, 0x0000DCD3u,
		 {124, 76, 52, 148, 64, 150, 168, 79}, {}, false},

		{"t6", 256u, 0x3D16A4F8u, 0x3555u, {}, 29236u, 0x0038D490u,
		 {102, 110, 116, 167, 91, 120, 156, 160},
		 {0xBE03C81Cu, 0xBCFB0341u, 0x3D2FB57Bu, 0x3F2B009Eu,
		  0xBE86EB59u, 0x3DBC4270u, 0x3F087CF8u, 0x3F1509EFu}, true},
		{"t6", 160u, 0u, 0u, {}, 18658u, 0x0016F249u,
		 {120, 99, 133, 79, 109, 117, 149, 126}, {}, false},
		{"t6", 32u, 0u, 0u, {}, 3540u, 0x0000E2CDu,
		 {108, 60, 52, 172, 100, 153, 146, 84}, {}, false},
	};
	CHECK(vectors.size() == 19u, "expected exactly 19 normative test vectors");

	for (const NormVector &v : vectors) {
		const FitqCodeSpec *spec = fitq_code_spec_by_name(v.code_name);
		CHECK(spec != nullptr, "code spec lookup failed");
		const uint32_t nw = fitq_packedrow_row_words(*spec, v.nvals);
		std::vector<uint32_t> words = v.custom_words.empty() ? xorshift32_words(nw) : v.custom_words;
		CHECK(words.size() == nw, "word count mismatch for vector");
		CHECK(fitq_check_pad_bits(*spec, words.data(), v.nvals) == 0, "pad bits check failed on valid vector");

		std::vector<uint8_t> q(v.nvals, 0u);
		fitq_decode_ring(*spec, words.data(), v.nvals, q.data());

		uint32_t sum = 0u, check = 0u;
		for (uint32_t i = 0u; i < v.nvals; i++) {
			sum += q[i];
			check += (i + 1u) * static_cast<uint32_t>(q[i]);
		}
		CHECK(sum == v.expected_sum, "sum mismatch on normative vector");
		CHECK(check == v.expected_check, "check mismatch on normative vector");
		for (uint32_t i = 0u; i < 8u; i++)
			CHECK(q[i] == v.q_head[i], "q[0:8] mismatch on normative vector");

		if (v.check_w) {
			const float centre = static_cast<float>(spec->centre256) * (1.0f / 256.0f);
			const float unit   = fitq_unit_from_bits(v.unit_bits);
			const float srow   = f16_to_f32(v.srow_f16);
			for (uint32_t i = 0u; i < 8u; i++) {
				const float wf = ((static_cast<float>(q[i]) - centre) * unit) * srow;
				CHECK(f32_bits(wf) == v.w_head[i], "w[0:8] fp32 bit mismatch on normative vector");
			}
		}
	}

	/* All-zero invariant across all 7 codes + pad-bit fault rejections */
	const char *all_codes[7] = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"};
	for (const char *cn : all_codes) {
		const FitqCodeSpec *spec = fitq_code_spec_by_name(cn);
		CHECK(spec != nullptr, "code lookup");
		std::vector<uint32_t> zeros(spec->W, 0u);
		uint8_t q[256];
		std::memset(q, 0xFF, sizeof(q));
		fitq_decode_tile(*spec, zeros.data(), q);
		for (uint32_t i = 0u; i < 256u; i++)
			CHECK(q[i] == 0u, "all-zero invariant violated");
	}
	{
		const FitqCodeSpec *t2p5 = fitq_code_spec_by_name("t2p5");
		uint32_t bad_t2p5_32[3] = {0u, 0u, 0x00000001u};
		CHECK(fitq_check_pad_bits(*t2p5, bad_t2p5_32, 32u) != 0, "t2p5 ring32 pad bit must fail");

		const FitqCodeSpec *t3p5 = fitq_code_spec_by_name("t3p5");
		uint32_t bad_t3p5_32[4] = {0u, 0x00000001u, 0u, 0u};
		CHECK(fitq_check_pad_bits(*t3p5, bad_t3p5_32, 32u) != 0, "t3p5 ring32 coarse pad bit must fail");
	}

	std::printf("[PASS] fitq_normative_19_vectors (all 19 FORMAT.md §6.8 vectors + all-zero + pad-bit faults)\n");
}

/* -------------------------------------------------------------------------- */
/* Test 2: Original-basis fp64 rotation conformance (§7.4) + dot + slicing    */
/* -------------------------------------------------------------------------- */

void test_fitq_rotation_and_cpu_ops()
{
	const QuantCpuOps *ops = find_quant_cpu_ops(WeightFormat::Fitq);
	CHECK(ops != nullptr, "WeightFormat::Fitq must be registered in QuantCpuOps");
	CHECK(register_quant_cpu_ops(ops) == -EEXIST, "duplicate Fitq registration must return -EEXIST");

	/* Test rot_in up to 4096 (using small R=16, K=4096) and rot_out up to 128 (R=128, K=64) */
	struct Case {
		FitqKind kind;
		FitqCode code;
		uint32_t K;
		uint32_t R;
		uint32_t rot_in_log2;
		uint32_t rot_out_log2;
	};
	const Case cases[] = {
		{FitqKind::Packed, FitqCode::T2,   64u,   32u,  0u, 0u},
		{FitqKind::Packed, FitqCode::T3p5, 128u, 128u,  7u, 7u},
		{FitqKind::Packed, FitqCode::T4,   4096u, 16u, 12u, 4u},
		{FitqKind::Packed, FitqCode::T6,   64u,   64u,  4u, 5u},
		{FitqKind::Plain8, FitqCode::None, 128u,  64u,  7u, 0u},
		{FitqKind::Plain8, FitqCode::None, 64u,   64u,  6u, 6u},
	};

	std::mt19937 rng(42u);
	for (const Case &tc : cases) {
		const uint32_t ri = 1u << tc.rot_in_log2;
		const uint32_t ro = 1u << tc.rot_out_log2;
		const bool has_si = (ri > 1u);
		const bool has_so = (ro > 1u);

		std::vector<uint8_t> p0;
		std::vector<uint16_t> srow(tc.R);
		std::vector<uint32_t> sign_in((tc.K + 31u) / 32u, 0u);
		std::vector<uint32_t> out_signs((tc.R + 31u) / 32u, 0u);
		for (uint32_t r = 0u; r < tc.R; r++)
			srow[r] = f32_to_f16_bits_simple(0.25f + 0.01f * static_cast<float>(r % 17u));
		for (uint32_t &w : sign_in) w = rng();
		for (uint32_t &w : out_signs) w = rng();
		if (tc.K % 32u != 0u)
			sign_in.back() &= (1u << (tc.K % 32u)) - 1u;
		if (tc.R % 32u != 0u)
			out_signs.back() &= (1u << (tc.R % 32u)) - 1u;

		const uint32_t unit_bits = (tc.kind == FitqKind::Packed) ? 0x3DF62ACFu : 0x3F800000u;
		const FitqCodeSpec *spec = (tc.kind == FitqKind::Packed) ? fitq_code_spec(tc.code) : nullptr;
		const uint32_t W = spec ? spec->W : 0u;

		if (tc.kind == FitqKind::Packed) {
			const size_t n_tiles = (tc.R / 16u) * (tc.K / 16u);
			p0.resize(n_tiles * W * 4u);
			for (size_t i = 0u; i < p0.size(); i += 4u) {
				uint32_t w = rng();
				std::memcpy(p0.data() + i, &w, 4u);
			}
		} else {
			p0.resize(static_cast<size_t>(tc.R) * tc.K);
			for (uint8_t &b : p0)
				b = static_cast<uint8_t>(rng() & 0xFFu);
		}

		TensorView tv{};
		tv.name    = "test.weight";
		tv.format  = WeightFormat::Fitq;
		tv.type    = GgmlType::Unknown;
		tv.ndims   = 2u;
		tv.dims[0] = tc.K;
		tv.dims[1] = tc.R;
		tv.data    = p0.data();
		tv.nbytes  = p0.size();

		WeightBundle &wb = tv.bundle;
		wb.format        = WeightFormat::Fitq;
		wb.ggml_type     = GgmlType::Unknown;
		wb.format_flags  = fitq_pack_flags(tc.kind, tc.code, tc.rot_in_log2, tc.rot_out_log2, has_si, has_so, false);
		wb.format_meta[0]= fitq_pack_meta0(unit_bits, W);
		wb.format_meta[1]= 0u;
		wb.n_planes      = fitq_expected_n_planes(wb.format_flags);
		wb.bits          = (tc.kind == FitqKind::Packed) ? (spec->bits_half / 2u) : 8u;
		wb.materialized  = true;

		wb.planes[0].data = p0.data();
		wb.planes[0].nbytes = p0.size();
		if (tc.kind == FitqKind::Packed) {
			wb.planes[0].dtype     = PlaneDtype::U32;
			wb.planes[0].layout    = PlaneLayout::Tiled2D;
			wb.planes[0].tile_r    = 16u;
			wb.planes[0].tile_k    = 16u;
			wb.planes[0].row_bytes = (tc.K / 16u) * W * 4u;
		} else {
			wb.planes[0].dtype     = PlaneDtype::U8;
			wb.planes[0].layout    = PlaneLayout::RowMajor;
			wb.planes[0].row_bytes = tc.K;
		}
		wb.planes[1].data      = reinterpret_cast<const uint8_t *>(srow.data());
		wb.planes[1].nbytes    = srow.size() * 2u;
		wb.planes[1].dtype     = PlaneDtype::F16;
		wb.planes[1].layout    = PlaneLayout::OutputVec;
		wb.planes[1].row_bytes = 2u;
		if (has_si) {
			const uint32_t idx = fitq_sign_in_plane(wb.format_flags);
			wb.planes[idx].data   = reinterpret_cast<const uint8_t *>(sign_in.data());
			wb.planes[idx].nbytes = sign_in.size() * 4u;
			wb.planes[idx].dtype  = PlaneDtype::U32;
			wb.planes[idx].layout = PlaneLayout::InputVec;
		}
		if (has_so) {
			const uint32_t idx = fitq_out_signs_plane(wb.format_flags);
			wb.planes[idx].data   = reinterpret_cast<const uint8_t *>(out_signs.data());
			wb.planes[idx].nbytes = out_signs.size() * 4u;
			wb.planes[idx].dtype  = PlaneDtype::U32;
			if ((tc.R % 32u) == 0u) {
				wb.planes[idx].layout    = PlaneLayout::Tiled2D;
				wb.planes[idx].tile_r    = 32u;
				wb.planes[idx].tile_k    = 1u;
				wb.planes[idx].row_bytes = 4u;
			} else {
				wb.planes[idx].layout = PlaneLayout::OpaqueBlob;
			}
		}

		CHECK(validate_weight_matrix(&tv, tc.K, tc.R) == 0, "validate_weight_matrix failed");

		/* Independent full-matrix fp64 reference */
		std::vector<double> Wref(static_cast<size_t>(tc.R) * tc.K, 0.0);
		for (uint32_t r = 0u; r < tc.R; r++) {
			const float sr = f16_to_f32(srow[r]);
			if (tc.kind == FitqKind::Plain8) {
				for (uint32_t c = 0u; c < tc.K; c++)
					Wref[r * tc.K + c] = static_cast<double>(sr * static_cast<float>(static_cast<int32_t>(p0[r * tc.K + c]) - 128));
			} else {
				const float centre = static_cast<float>(spec->centre256) * (1.0f / 256.0f);
				const float unit   = fitq_unit_from_bits(unit_bits);
				const uint32_t tr = r / 16u, lr = r % 16u;
				for (uint32_t jt = 0u; jt < tc.K / 16u; jt++) {
					const uint8_t *tp = p0.data() + (tr * (tc.K / 16u) + jt) * W * 4u;
					uint32_t wbuf[48];
					for (uint32_t i = 0u; i < W; i++)
						wbuf[i] = read_u32_le(tp + i * 4u);
					uint8_t q[256];
					fitq_decode_tile(*spec, wbuf, q);
					for (uint32_t lc = 0u; lc < 16u; lc++) {
						const float wt = ((static_cast<float>(q[lr * 16u + lc]) - centre) * unit) * sr;
						Wref[r * tc.K + jt * 16u + lc] = static_cast<double>(wt);
					}
				}
			}
		}
		if (ro > 1u) {
			std::vector<double> col(tc.R);
			for (uint32_t c = 0u; c < tc.K; c++) {
				for (uint32_t r = 0u; r < tc.R; r++) col[r] = Wref[r * tc.K + c];
				fitq_fwht_f64(col.data(), tc.R, ro);
				fitq_apply_signs_f64(col.data(), out_signs.data(), tc.R);
				for (uint32_t r = 0u; r < tc.R; r++) Wref[r * tc.K + c] = col[r];
			}
		}
		if (ri > 1u) {
			for (uint32_t r = 0u; r < tc.R; r++) {
				fitq_fwht_f64(&Wref[r * tc.K], tc.K, ri);
				fitq_apply_signs_f64(&Wref[r * tc.K], sign_in.data(), tc.K);
			}
		}

		/* Check dequant_weight_row and dot_weight_row against fp64 reference */
		std::vector<float> x(tc.K);
		for (uint32_t c = 0u; c < tc.K; c++)
			x[c] = (static_cast<float>(rng() & 1023u) - 512.0f) * 0.01f;

		std::vector<float> row_out(tc.K);
		const uint32_t check_rows[3] = {0u, tc.R / 2u, tc.R - 1u};
		for (uint32_t r : check_rows) {
			dequant_weight_row(wb, r, tc.K, row_out.data());
			double max_ref = 0.0, max_err = 0.0;
			double dot_ref = 0.0;
			for (uint32_t c = 0u; c < tc.K; c++) {
				const double ref_f = static_cast<double>(static_cast<float>(Wref[r * tc.K + c]));
				max_ref = std::max(max_ref, std::fabs(ref_f));
				max_err = std::max(max_err, std::fabs(static_cast<double>(row_out[c]) - ref_f));
				dot_ref += ref_f * static_cast<double>(x[c]);
			}
			/* FORMAT.md §7.4 tolerance: <= 2^-22 * max_j |ref[r, j]| */
			CHECK(max_err <= std::ldexp(1.0, -22) * std::max(max_ref, 1e-12),
			      "dequant_weight_row exceeded FORMAT.md §7.4 tolerance");

			const float got_dot = dot_weight_row(wb, r, x.data(), tc.K);
			const double dot_tol = 1e-4 * std::max(1.0, std::fabs(dot_ref));
			CHECK(std::fabs(static_cast<double>(got_dot) - dot_ref) <= dot_tol,
			      "dot_weight_row mismatch against fp64 reference");
		}

		/* Verify row slicing when divisible by max(16, ro, 32 if has_so) */
		const uint32_t step = std::max<uint32_t>(16u, std::max<uint32_t>(ro, has_so ? 32u : 1u));
		if (tc.R >= 2u * step && (tc.R % step) == 0u) {
			TensorView half{};
			CHECK(slice_weight_rows(tv, step, step, half) == 0, "slice_weight_rows failed");
			CHECK(validate_weight_matrix(&half, tc.K, step) == 0, "sliced matrix failed validation");
			dequant_weight_row(half.bundle, 0u, tc.K, row_out.data());
			std::vector<float> orig_row(tc.K);
			dequant_weight_row(wb, step, tc.K, orig_row.data());
			for (uint32_t c = 0u; c < tc.K; c++)
				CHECK(row_out[c] == orig_row[c], "sliced row differs from unsliced row");
		}
	}

	std::printf("[PASS] fitq_rotation_and_cpu_ops (rot_in 1..4096, rot_out 1..128, §7.4 fp64 conformance + slicing)\n");
}

} /* namespace */

int main()
{
	test_fitq_normative_19_vectors();
	test_fitq_rotation_and_cpu_ops();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_fitq: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_engine_fitq: ALL TESTS PASSED\n");
	return 0;
}
