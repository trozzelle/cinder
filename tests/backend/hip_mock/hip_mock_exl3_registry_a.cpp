#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip_mock/hip_mock_wmma_helpers.h"
#include "backend/hip_mock/hip_mock_graph_helpers.h"
#include "base/artifact_paths.h"
#include "base/json.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>
#include "backend/hip_mock/hip_mock_wmma_registry_helpers.h"

namespace cinder::hip_mock_test
{

void test_hip_exl3_registry()
{
	WmmaRegistryRig rig;
	auto &cap = rig.cap;
	auto &lc = rig.lc;
	auto &reg = rig.reg;
	auto &loader = rig.loader;
	rig.dummy_p = reinterpret_cast<uintptr_t>(&rig.dummy);
	const uint64_t dummy_p = rig.dummy_p;
	lc.ctx = &cap;
	lc.dummy_buf = &rig.dummy;
	lc.launch_kernel = wmma_capture_launch;
	rig.x_ptr = wmma_ptr(0xA000u);
	rig.y_ptr = wmma_ptr(0xC000u);
	void *const x_ptr = rig.x_ptr;
	void *const y_ptr = rig.y_ptr;
	auto with_path = [&](MatmulPath p) { return rig.with_path(p); };
	constexpr auto mock_get_fn = wmma_mock_get_fn;
	using MockLoader = WmmaMockLoader;
	const auto &kShapes = kExl3Shapes;

	/* 1. Built-in registration; the 56+3 EXL3 symbols follow the GGML / MLX / FP8 ones */
	CHECK(reg.find(WeightFormat::Exl3) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Exl3)->name, "exl3") == 0);
	CHECK(reg.supports_grouped_moe(WeightFormat::Exl3));
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;

	for (size_t i = 0u; i < 56u; i++)
		CHECK_EQ_STR(loader.names[kSymExl3 + i], kExl3Symbols[i]);
	for (size_t i = 0u; i < 3u; i++)
		CHECK_EQ_STR(loader.names[kSymExl3A8 + i], kExl3A8Symbols[i]);
	{
		std::vector<std::string> sorted = loader.names;
		std::sort(sorted.begin(), sorted.end());
		CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
	}

	/* 2. A load failure at ANY EXL3 symbol rolls the whole registry back; reset() drops the EXL3 handles too */
	const HipWeight ew = exl3_test_weight(kShapes[1], 256u, 256u, 0x1000u);
	const HipExpertWeight eg = exl3_test_expert(kShapes[1], 256u, 256u, 4u, 0x2000u);
	auto exl3_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		cap.sig = "";
		bool ok = true;
		for (uint32_t n : {1u, 64u})
			ok = ok && r.launch_matmul(lc, x_ptr, n, ew, nullptr, y_ptr) < 0;
		ok = ok && r.launch_moe_gate_up(lc, x_ptr, eg, eg, false, wmma_ptr(0xD000u),
		                                wmma_ptr(0xE000u), 2u, 256u, 256u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_down(lc, wmma_ptr(0xE000u), eg, wmma_ptr(0xD000u),
		                             wmma_ptr(0xF000u), wmma_ptr(0x9000u), 2u, 256u, 256u,
		                             2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), eg, eg, false,
		                                        wmma_ptr(0x6000u), wmma_ptr(0x7000u),
		                                        wmma_ptr(0x8000u), 4u, 256u, 256u) < 0;
		ok = ok && r.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), eg, wmma_ptr(0x6000u),
		                                     wmma_ptr(0x7000u), wmma_ptr(0x9000u), 4u, 256u,
		                                     256u) < 0;
		ok = ok && !r.supports_grouped_moe_layer(eg, eg, false, eg);
		return ok && cap.launches.empty();
	};
	for (size_t slot = kSymExl3; slot < kSymFp4; slot++) {
		HipQuantRegistry r;
		MockLoader fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(exl3_unloaded(r));
		const HipWeight gw = wmma_ggml_weight(GgmlType::F32, 256u, 64u, 0x1000u);
		CHECK(r.launch_matmul(lc, x_ptr, 1u, gw, nullptr, y_ptr) <
		      0); /* GGML handles loaded before EXL3 are gone */
	}
	reg.reset();
	CHECK(exl3_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. validate_bundle: every valid codebook x width pair, padded N_pad > R, every float dtype pairing */
	{
		const PlaneDtype dts[3] = {PlaneDtype::F32, PlaneDtype::BF16, PlaneDtype::F16};
		size_t n_valid = 0u;
		for (uint32_t halves : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u}) {
			for (Exl3Codebook cb :
			     {Exl3Codebook::Inst3, Exl3Codebook::Mcg, Exl3Codebook::Mul1}) {
				const Exl3Shape s = {halves, cb, dts[halves % 3u],
				                     dts[(halves + 1u) % 3u]};
				const int want = ((halves & 1u) != 0u && cb != Exl3Codebook::Mul1)
				                         ? -EINVAL
				                         : 0;
				CHECK(reg.validate_bundle(
					      exl3_test_bundle(s, 256u, 256u, 256u, 1u, false),
					      256u, 256u, false) == want);
				CHECK(reg.validate_bundle(
					      exl3_test_bundle(s, 384u, 200u, 256u, 1u, false),
					      384u, 200u, false) == want);
				CHECK(reg.validate_bundle(
					      exl3_test_bundle(s, 256u, 256u, 256u, 4u, false),
					      256u, 256u, true) == want);
				CHECK(reg.validate_bundle(
					      exl3_test_bundle(s, 256u, 128u, 128u, 4u, true), 256u,
					      128u, true) == want);
				if (want == 0)
					n_valid++;
			}
		}
		CHECK(n_valid == 27u); /* 8 even widths x 3 codebooks + 3 half-bit widths x mul1 */

		const Exl3Shape hb_mul1 = {5u, Exl3Codebook::Mul1, PlaneDtype::F16,
		                           PlaneDtype::F16};
		const Exl3Shape hb_mcg = {5u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const Exl3Shape hb_inst = {5u, Exl3Codebook::Inst3, PlaneDtype::F16,
		                           PlaneDtype::F16};
		CHECK(reg.validate_bundle(exl3_test_bundle(hb_mul1, 256u, 256u, 256u, 1u, false),
		                          256u, 256u, false) == 0);
		CHECK(reg.validate_bundle(exl3_test_bundle(hb_mcg, 256u, 256u, 256u, 1u, false),
		                          256u, 256u, false) == -EINVAL);
		CHECK(reg.validate_bundle(exl3_test_bundle(hb_inst, 256u, 256u, 256u, 1u, false),
		                          256u, 256u, false) == -EINVAL);

		const Exl3Shape base = {4u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const WeightBundle dense = exl3_test_bundle(base, 256u, 256u, 256u, 1u, false);
		const WeightBundle padded = exl3_test_bundle(base, 256u, 200u, 256u, 1u, false);
		const WeightBundle expert = exl3_test_bundle(base, 256u, 256u, 256u, 4u, false);
		CHECK(padded.planes[2].layout == PlaneLayout::Tiled2D &&
		      padded.planes[2].tile_r == 128u && padded.planes[2].tile_k == 1u);
		CHECK(reg.validate_bundle(dense, 256u, 256u, false) == 0);
		CHECK(reg.validate_bundle(padded, 256u, 200u, false) == 0);
		CHECK(reg.validate_bundle(expert, 256u, 256u, true) == 0);
		auto rejects = [&](const WeightBundle &b, uint32_t K, uint32_t R,
		                   bool experts) -> bool {
			return reg.validate_bundle(b, K, R, experts) == -EINVAL;
		};
		auto mut = [](WeightBundle b, auto fn) -> WeightBundle {
			fn(b);
			return b;
		};

		/* geometry: K, N_pad and R relations */
		CHECK(rejects(dense, 200u, 256u,
		              false)); /* K is not a multiple of 128 (nor of 16) */
		CHECK(rejects(dense, 192u, 256u, false)); /* K is a multiple of 64 only */
		CHECK(rejects(dense, 256u, 100u, false)); /* N_pad >= R + 128 */
		CHECK(rejects(dense, 256u, 300u, false)); /* N_pad < R */
		CHECK(rejects(dense, 256u, 0u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_meta[1] = 192u; }), 256u,
		              192u, false)); /* N_pad % 128 */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_meta[1] = 0u; }), 256u,
		              256u, false));
		/* header fields */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.n_planes = 2u; }), 256u, 256u,
		              false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.group_size = 64u; }), 256u, 256u,
		              false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.bits = 3u; }), 256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.ggml_type = GgmlType::F16; }),
		              256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_flags = 3u; }), 256u, 256u,
		              false)); /* codebook 3 */
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.format_flags |= 0x8u; }), 256u,
		              256u, false)); /* unknown flag */
		CHECK(rejects(
			mut(dense, [](WeightBundle &b) { b.format_flags |= kExl3FlagHalfBit; }),
			256u, 256u, false)); /* half bit, even width */
		CHECK(rejects(mut(exl3_test_bundle(hb_mul1, 256u, 256u, 256u, 1u, false),
		                  [](WeightBundle &b) { b.format_flags &= ~kExl3FlagHalfBit; }),
		              256u, 256u, false)); /* odd width, no half bit */
		for (uint64_t bad_halves : {0u, 1u, 9u, 11u, 17u, 18u})
			CHECK(rejects(mut(dense,
			                  [bad_halves](WeightBundle &b) {
						  b.format_meta[0] = bad_halves;
					  }),
			              256u, 256u, false));
		/* trellis plane */
		CHECK(rejects(
			mut(dense, [](WeightBundle &b) { b.planes[0].dtype = PlaneDtype::U8; }),
			256u, 256u, false));
		CHECK(rejects(
			mut(dense,
		            [](WeightBundle &b) { b.planes[0].layout = PlaneLayout::RowMajor; }),
			256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].tile_r = 8u; }), 256u,
		              256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].tile_k = 8u; }), 256u,
		              256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].row_bytes = 16u; }),
		              256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[0].nbytes -= 2u; }), 256u,
		              256u, false));
		/* suh plane */
		CHECK(rejects(
			mut(dense, [](WeightBundle &b) { b.planes[1].dtype = PlaneDtype::I16; }),
			256u, 256u, false));
		CHECK(rejects(
			mut(dense,
		            [](WeightBundle &b) { b.planes[1].layout = PlaneLayout::OutputVec; }),
			256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[1].nbytes -= 2u; }), 256u,
		              256u, false));
		/* svh plane: OutputVec iff N_pad == R, Tiled2D(128, 1) iff N_pad > R */
		CHECK(rejects(
			mut(dense, [](WeightBundle &b) { b.planes[2].dtype = PlaneDtype::U8; }),
			256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[2].nbytes -= 2u; }), 256u,
		              256u, false));
		CHECK(rejects(
			mut(dense,
		            [](WeightBundle &b) { b.planes[2].layout = PlaneLayout::Tiled2D; }),
			256u, 256u, false));
		CHECK(rejects(mut(dense, [](WeightBundle &b) { b.planes[2].row_bytes = 4u; }), 256u,
		              256u, false));
		CHECK(rejects(
			mut(padded,
		            [](WeightBundle &b) { b.planes[2].layout = PlaneLayout::OutputVec; }),
			256u, 200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].tile_r = 64u; }), 256u,
		              200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].tile_k = 2u; }), 256u,
		              200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].row_bytes = 2u; }),
		              256u, 200u, false));
		CHECK(rejects(mut(padded, [](WeightBundle &b) { b.planes[2].tile_row_phase = 1u; }),
		              256u, 200u, false));
		/* experts: per-expert strides are mandatory for trellis / svh and 0 (shared) or K * elem for suh */
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[0].expert_stride = 0u; }),
		              256u, 256u, true));
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[0].expert_stride /= 2u; }),
		              256u, 256u, true));
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[1].expert_stride = 6u; }),
		              256u, 256u, true));
		CHECK(rejects(mut(expert, [](WeightBundle &b) { b.planes[2].expert_stride = 0u; }),
		              256u, 256u, true));
		CHECK(reg.validate_bundle(mut(expert,
		                              [](WeightBundle &b) {
						      b.planes[1].expert_stride = 0u;
						      b.planes[1].nbytes = 512u;
					      }),
		                          256u, 256u,
		                          true) == 0); /* one suh vector shared by every expert */
	}

	/* 4. Embedding lookups stay GgmlBlock: EXL3 launch_embed is -ENOTSUP and never launches */
	{
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, ew, nullptr, wmma_ptr(0x300u), 1u, 256u, 5) == -ENOTSUP);
		CHECK(reg.launch_embed(lc, ew, wmma_ptr(0x400u), wmma_ptr(0x300u), 8u, 256u, -1) ==
		      -ENOTSUP);
		CHECK(reg.launch_embed(lc, ew, nullptr, wmma_ptr(0x300u), 0u, 256u, 0) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 5. Dense routing: n_tokens < 8 and Scalar -> GEMV (gx = N_pad / 128, gy = n_tokens); Auto / Wmma from 8
	 *    tokens -> the 64 x 128 WMMA kernel (gy = ceil(n_tokens / 64)); Mpp is rejected for matrix-core shapes */
	{
		const uint32_t K = 256u;
		cap.sig = kSigExl3Dense;
		auto hot_sfx = [](const Exl3Shape &s) -> std::string {
			if (s.halves == 8u && s.cb == Exl3Codebook::Mcg)
				return "_h8_mcg";
			if (s.halves == 6u && s.cb == Exl3Codebook::Mcg)
				return "_h6_mcg";
			if (s.halves == 5u && s.cb == Exl3Codebook::Mul1)
				return "_h5_mul1";
			if (s.halves == 4u && s.cb == Exl3Codebook::Mcg)
				return "_h4_mcg";
			return "";
		};
		for (const Exl3Shape &s : kShapes) {
			const std::string sfx = hot_sfx(s);
			for (uint32_t R : {256u, 200u, 384u, 300u}) {
				const uint32_t n_pad = exl3_pad128(R);
				const uint32_t gx = n_pad / 128u;
				const HipWeight w = exl3_test_weight(s, K, R, 0x1000u);
				auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
					std::vector<uint64_t> a = {0xA000u,
					                           0x1000u,
					                           0x1100u,
					                           0x1200u,
					                           bias ? 0xB000u : dummy_p,
					                           0xC000u,
					                           n,
					                           K,
					                           R};
					exl3_append(a, exl3_words(w));
					a.push_back(bias ? 1u : 0u);
					return a;
				};
				for (uint32_t n : {1u, 4u, 7u}) {
					cap.launches.clear();
					CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u),
					                        y_ptr) == 0);
					CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv" + sfx, gx,
					                         n, 128u, args(n, true)));
				}
				for (uint32_t n : {8u, 16u, 64u, 65u, 129u}) {
					cap.launches.clear();
					CHECK(reg.launch_matmul(lc, x_ptr, n, w, nullptr, y_ptr) ==
					      0);
					CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma" + sfx, gx,
					                         (n + 63u) / 64u, 128u,
					                         args(n, false)));
				}
			}
		}

		/* Explicit paths on a padded matrix (R = 200, N_pad = 256) */
		const HipWeight w0 = exl3_test_weight(kShapes[2], K, 200u, 0x1000u);
		auto args0 = [&](uint32_t n) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0xA000u, 0x1000u, 0x1100u, 0x1200u, dummy_p,
			                           0xC000u, n,       K,       200u};
			exl3_append(a, exl3_words(w0));
			a.push_back(0u);
			return a;
		};
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, w0, nullptr,
		                        y_ptr) == 0);
		CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv", 2u, 64u, 128u, args0(64u)));
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, w0, nullptr,
		                        y_ptr) == 0);
		CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma", 2u, 1u, 128u, args0(8u)));
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Auto), x_ptr, 16u, w0, nullptr,
		                        y_ptr) == 0);
		CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma", 2u, 1u, 128u, args0(16u)));
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w0, nullptr,
		                        y_ptr) == -ENOTSUP);
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 8u, w0, nullptr,
		                        y_ptr) == -ENOTSUP);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, w0, nullptr,
		                        y_ptr) == 0); /* decode is never blocked */
		CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv", 2u, 7u, 128u, args0(7u)));

		/* --fast-prefill: matrix-core prefill uses the generic INT8 kernel even for a hot (halves, codebook) combo;
		 * decode shapes and an explicit Scalar request keep GEMV */
		{
			const HipWeight w1 = exl3_test_weight(kShapes[1], K, 256u,
			                                      0x1000u); /* 4 halves Mcg: h4_mcg */
			auto args1 = [&](uint32_t n) -> std::vector<uint64_t> {
				std::vector<uint64_t> a = {0xA000u, 0x1000u, 0x1100u,
				                           0x1200u, dummy_p, 0xC000u,
				                           n,       K,       256u};
				exl3_append(a, exl3_words(w1));
				a.push_back(0u);
				return a;
			};
			HipQuantLaunchCtx fp_lc = lc;
			fp_lc.fast_prefill_min_tokens = kFastPrefillMinTokens;
			cap.launches.clear();
			CHECK(reg.launch_matmul(fp_lc, x_ptr, 64u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma_a8", 2u, 1u, 128u,
			                         args1(64u)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(fp_lc, x_ptr, 7u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv_h4_mcg", 2u, 7u, 128u,
			                         args1(7u)));
			fp_lc.matmul_path = MatmulPath::Scalar;
			cap.launches.clear();
			CHECK(reg.launch_matmul(fp_lc, x_ptr, 64u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_gemv_h4_mcg", 2u, 64u, 128u,
			                         args1(64u)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 64u, w1, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_exl3_wmma_h4_mcg", 2u, 1u, 128u,
			                         args1(64u)));
		}

		/* Guards: zero rows, null buffers, weights the validator rejects */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, x_ptr, 0u, w0, nullptr, y_ptr) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(lc, nullptr, 4u, w0, nullptr, y_ptr) == -EINVAL);
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, w0, nullptr, nullptr) == -EINVAL);
		auto rejected = [&](auto fn) -> bool {
			HipWeight b = w0;
			fn(b);
			return reg.launch_matmul(lc, x_ptr, 4u, b, nullptr, y_ptr) == -EINVAL &&
			       reg.launch_matmul(lc, x_ptr, 64u, b, nullptr, y_ptr) == -EINVAL;
		};
		CHECK(rejected([](HipWeight &b) { b.bufs[2] = nullptr; }));
		CHECK(rejected([](HipWeight &b) { b.K = 200u; }));
		CHECK(rejected([](HipWeight &b) { b.n_planes = 2u; }));
		CHECK(rejected([](HipWeight &b) { b.bits = 4u; }));
		CHECK(rejected([](HipWeight &b) { b.format_meta[1] = 128u; }));
		CHECK(rejected([](HipWeight &b) { b.plane_bytes[0] -= 2u; }));
		CHECK(rejected([](HipWeight &b) { b.plane_bytes[1] = 0u; }));
		CHECK(rejected([](HipWeight &b) { b.plane_dtypes[0] = PlaneDtype::U8; }));
		CHECK(rejected([](HipWeight &b) {
			b.plane_layouts[2] = PlaneLayout::OutputVec;
		})); /* padded svh is Tiled2D */
		CHECK(rejected([](HipWeight &b) { b.row_bytes[2] = 4u; }));
		CHECK(rejected([](HipWeight &b) { b.tile_row_phase[2] = 1u; }));
		CHECK(cap.launches.empty());
	}

	/* 6. MoE decode kernels: gate / up of different widths + codebooks, shared suh, fused gate + up */
	{
		const uint32_t d_model = 256u, d_ff = 256u, top_k = 2u, n_tokens = 3u;
		void *const ids = wmma_ptr(0xD000u), *const act = wmma_ptr(0xE000u);
		void *const wts = wmma_ptr(0xF000u), *const out = wmma_ptr(0x9000u);
		const Exl3Shape sg = {6u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const Exl3Shape su = {8u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F16};
		const Exl3Shape sd = {5u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::F32};
		const HipExpertWeight g = exl3_test_expert(sg, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = exl3_test_expert(su, d_model, d_ff, 4u, 0x3000u, true);
		const HipExpertWeight d = exl3_test_expert(sd, d_ff, d_model, 4u, 0x4000u);
		CHECK(u.expert_stride[1] == 0u && g.expert_stride[1] != 0u);

		auto gu_args = [&](const HipExpertWeight &ge, const HipExpertWeight &ue, bool fused,
		                   uint32_t dff, uint32_t es,
		                   uint32_t ee) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0xA000u};
			exl3_append_planes(a, ge);
			exl3_append_planes(a, ue);
			for (uint64_t v :
			     std::initializer_list<uint64_t>{0xD000u, 0xE000u, n_tokens, d_model,
			                                     dff, top_k, es, ee, fused ? 1u : 0u})
				a.push_back(v);
			exl3_append(a, exl3_words(ge));
			exl3_append(a, exl3_words(ue));
			exl3_append_strides(a, ge);
			exl3_append_strides(a, ue);
			return a;
		};
		cap.sig = kSigExl3GateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model,
		                             d_ff, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", d_ff / 128u,
		                         n_tokens * top_k, 128u,
		                         gu_args(g, u, false, d_ff, 0u, 4u)));
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model,
		                             d_ff, top_k, 1u, 3u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", d_ff / 128u,
		                         n_tokens * top_k, 128u,
		                         gu_args(g, u, false, d_ff, 1u, 3u)));
		/* the Mpp / Scalar request never blocks the per-token kernels */
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp, MatmulPath::Wmma}) {
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(with_path(p), x_ptr, g, u, false, ids, act,
			                             n_tokens, d_model, d_ff, top_k, 0u, 4u) == 0);
			CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", d_ff / 128u,
			                         n_tokens * top_k, 128u,
			                         gu_args(g, u, false, d_ff, 0u, 4u)));
		}

		/* padded d_ff = 200 (N_pad = 256): the grid covers ceil(d_ff / 128) blocks, svh is Tiled2D */
		const HipExpertWeight g200 = exl3_test_expert(sg, d_model, 200u, 4u, 0x2000u);
		const HipExpertWeight u200 = exl3_test_expert(su, d_model, 200u, 4u, 0x3000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g200, u200, false, ids, act, n_tokens,
		                             d_model, 200u, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3", 2u, n_tokens * top_k, 128u,
		                         gu_args(g200, u200, false, 200u, 0u, 4u)));

		/* fused gate + up: one tensor of 2 * d_ff rows, the up half starts on the 128-row block d_ff / 128 */
		const HipExpertWeight gf = exl3_test_expert(sg, d_model, 2u * d_ff, 4u, 0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf, gf, true, ids, act, n_tokens, d_model,
		                             d_ff, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_exl3_h6_mcg", d_ff / 128u,
		                         n_tokens * top_k, 128u,
		                         gu_args(gf, gf, true, d_ff, 0u, 4u)));
		/* a fused up half must start on a Hadamard block: d_ff = 192 is -EINVAL even though 2 * d_ff is a block multiple */
		const HipExpertWeight gf192 = exl3_test_expert(sg, d_model, 384u, 4u, 0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf192, gf192, true, ids, act, n_tokens,
		                             d_model, 192u, top_k, 0u, 4u) == -EINVAL);
		CHECK(cap.launches.empty());

		/* down: gx = ceil(d_model / 128), gy = n_tokens, the top_k slots are walked inside the block */
		auto dn_args = [&](const HipExpertWeight &de, uint32_t dm, uint32_t es,
		                   uint32_t ee) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0xE000u};
			exl3_append_planes(a, de);
			for (uint64_t v : std::initializer_list<uint64_t>{
				     0xD000u, 0xF000u, 0x9000u, n_tokens, dm, d_ff, top_k, es, ee})
				a.push_back(v);
			exl3_append(a, exl3_words(de));
			exl3_append_strides(a, de);
			return a;
		};
		cap.sig = kSigExl3Down;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, n_tokens, d_model, d_ff, top_k,
		                          0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_exl3", d_model / 128u,
		                         n_tokens, 128u, dn_args(d, d_model, 0u, 4u)));
		const HipExpertWeight d384 = exl3_test_expert(sd, d_ff, 384u, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d384, ids, wts, out, n_tokens, 384u, d_ff, top_k,
		                          2u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_exl3", 3u, n_tokens, 128u,
		                         dn_args(d384, 384u, 2u, 4u)));

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, 0u, d_model, d_ff,
		                             top_k, 0u, 4u) == 0);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model,
		                             0u, top_k, 0u, 4u) == 0);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model,
		                             d_ff, 0u, 0u, 4u) == 0);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, 0u, d_model, d_ff, top_k, 0u,
		                          4u) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_moe_gate_up(lc, nullptr, g, u, false, ids, act, n_tokens, d_model,
		                             d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, nullptr, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, nullptr, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, d, ids, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, nullptr, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, nullptr, out, n_tokens, d_model, d_ff,
		                          top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, nullptr, n_tokens, d_model, d_ff,
		                          top_k, 0u, 4u) == -EINVAL);
		/* n_tokens * top_k must fit the 32-bit grid, the routed window must lie inside the uploaded experts */
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, 0x80000000u, d_model,
		                             d_ff, 2u, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model,
		                             d_ff, top_k, 0u, 5u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model,
		                             d_ff, top_k, 3u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, n_tokens, d_model, d_ff, top_k,
		                          0u, 5u) == -EINVAL);
		/* shape mismatches between the launch and the weights; mixed formats are -ENOTSUP at the registry */
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, 128u, d_ff,
		                             top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, u, false, ids, act, n_tokens, d_model,
		                             128u, top_k, 0u, 4u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d, ids, wts, out, n_tokens, d_model, 128u, top_k,
		                          0u, 4u) == -EINVAL);
		HipExpertWeight bad = g;
		bad.expert_stride[0] /= 2u;
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, bad, u, false, ids, act, n_tokens, d_model,
		                             d_ff, top_k, 0u, 4u) == -EINVAL);
		const HipExpertWeight ggml_up =
			wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g, ggml_up, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	test_hip_exl3_registry_part2(rig);
}

} /* namespace cinder::hip_mock_test */
