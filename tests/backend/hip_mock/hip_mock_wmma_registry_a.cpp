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

int wmma_mock_get_fn(void *ctx, const char *name, hipFunction_t &out)
{
	auto &ml = *static_cast<WmmaMockLoader *>(ctx);
	const int idx = static_cast<int>(ml.names.size());
	if (ml.fail_at == idx)
		return -ENOENT;
	ml.names.emplace_back(name);
	out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
	return 0;
}

void test_hip_wmma_registry()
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

	/* 1. Symbol table: scalar symbols first, then the WMMA / grouped symbols of each format */
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;
	{
		std::vector<std::string> sorted = loader.names;
		std::sort(sorted.begin(), sorted.end());
		CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
	}
	for (size_t i = 0u; i < sizeof(kWmmaGgmlCases) / sizeof(kWmmaGgmlCases[0]); i++) {
		const std::string t = kWmmaGgmlCases[i].tag;
		CHECK_EQ_STR(loader.names[kSymGgmlWmma + 3u * i], "matmul_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymGgmlWmma + 1u + 3u * i],
		             "moe_grouped_gate_up_swiglu_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymGgmlWmma + 2u + 3u * i],
		             "moe_grouped_down_" + t + "_wmma");
	}
	for (size_t i = 0u; i < 6u; i++) {
		const std::string t = kWmmaMlxCases[i].tag;
		CHECK_EQ_STR(loader.names[kSymMlxWmma + 3u * i], "matmul_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymMlxWmma + 1u + 3u * i],
		             "moe_grouped_gate_up_swiglu_" + t + "_wmma");
		CHECK_EQ_STR(loader.names[kSymMlxWmma + 2u + 3u * i],
		             "moe_grouped_down_" + t + "_wmma");
	}
	static const char *const kFp8Wmma[6] = {
		"matmul_fp8_wmma_fp8",
		"matmul_fp8_wmma_f16",
		"moe_grouped_gate_up_swiglu_fp8_wmma_fp8",
		"moe_grouped_gate_up_swiglu_fp8_wmma_f16",
		"moe_grouped_down_fp8_wmma_fp8",
		"moe_grouped_down_fp8_wmma_f16",
	};
	for (size_t i = 0u; i < 6u; i++)
		CHECK_EQ_STR(loader.names[kSymFp8Wmma + i], kFp8Wmma[i]);

	/* A registry whose load failed or was reset holds no stale handle: nothing may launch */
	auto all_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		cap.sig = "";
		const WmmaMlxCase &mv = kWmmaMlxCases[1];
		const HipWeight gw = wmma_ggml_weight(GgmlType::F32, 256u, 64u, 0x1000u);
		const HipWeight mw = wmma_mlx_weight(mv, 256u, 64u, 0x1000u);
		const HipWeight fw = wmma_fp8_weight(PlaneLayout::OutputVec, PlaneDtype::F32, 1u,
		                                     1u, 0u, 256u, 64u, 0x1000u);
		const HipExpertWeight gg = wmma_ggml_expert(GgmlType::F32, 256u, 256u, 4u, 0x2000u);
		const HipExpertWeight mg =
			wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, 256u, 256u, 4u, 0x2000u);
		const HipExpertWeight fg = wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::F32,
		                                           1u, 1u, 256u, 256u, 4u, 0x2000u);
		const Exl3Shape ex = {4u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::BF16};
		const HipWeight ew = exl3_test_weight(ex, 256u, 64u, 0x1000u);
		const HipExpertWeight eg = exl3_test_expert(ex, 256u, 256u, 4u, 0x2000u);
		bool ok = true;
		for (uint32_t n : {1u, 64u}) {
			ok = ok && r.launch_matmul(lc, x_ptr, n, gw, nullptr, y_ptr) < 0;
			ok = ok && r.launch_matmul(lc, x_ptr, n, mw, nullptr, y_ptr) < 0;
			ok = ok && r.launch_matmul(lc, x_ptr, n, fw, nullptr, y_ptr) < 0;
			ok = ok && r.launch_matmul(lc, x_ptr, n, ew, nullptr, y_ptr) < 0;
		}
		for (const HipExpertWeight *e : {&gg, &mg, &fg, &eg}) {
			ok = ok &&
			     r.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), *e, *e, false,
			                                  wmma_ptr(0x6000u), wmma_ptr(0x7000u),
			                                  wmma_ptr(0x8000u), 4u, 256u, 256u) < 0;
			ok = ok && r.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), *e,
			                                     wmma_ptr(0x6000u), wmma_ptr(0x7000u),
			                                     wmma_ptr(0x9000u), 4u, 256u, 256u) < 0;
		}
		/* The per-layer veto needs loaded kernels too: an unloaded registry accepts no layer */
		ok = ok && !r.supports_grouped_moe_layer(gg, gg, false, gg) &&
		     !r.supports_grouped_moe_layer(mg, mg, false, mg) &&
		     !r.supports_grouped_moe_layer(fg, fg, false, fg) &&
		     !r.supports_grouped_moe_layer(eg, eg, false, eg);
		return ok && cap.launches.empty();
	};

	/* 2. A load failure at ANY of the 102 *_wmma / grouped symbols, 52 SiTU symbols, 15 decode-opt symbols, or 3 block-matmul symbols rolls the whole registry back */
	size_t n_wmma_slots = 0u;
	size_t n_situ_slots = 0u;
	size_t n_decode_opt_slots = 0u;
	size_t n_block_slots = 0u;
	for (size_t slot = 0u; slot < kSymExl3; slot++) {
		const bool is_blocks =
			slot == kSymMlx - 1u || slot == kSymFp8 - 1u || slot == kSymExl3 - 1u;
		const bool is_wmma = !is_blocks && ((slot >= kSymGgmlWmma && slot < kSymGgmlSitu) ||
		                                    (slot >= kSymMlxWmma && slot < kSymMlxGateUp) ||
		                                    slot >= kSymFp8Wmma);
		const bool is_situ =
			!is_blocks && (slot >= kSymGgmlSitu && slot < kSymGgmlDecodeOpt);
		const bool is_decode_opt =
			!is_blocks && ((slot >= kSymGgmlDecodeOpt && slot < kSymMlx) ||
		                       (slot >= kSymMlxGateUp && slot < kSymFp8));
		if (!is_wmma && !is_situ && !is_decode_opt && !is_blocks)
			continue;
		if (is_blocks)
			n_block_slots++;
		else if (is_wmma)
			n_wmma_slots++;
		else if (is_situ)
			n_situ_slots++;
		else
			n_decode_opt_slots++;
		HipQuantRegistry r;
		MockLoader fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(all_unloaded(r));
	}
	CHECK(n_wmma_slots == 102u);
	CHECK(n_situ_slots == 52u);
	CHECK(n_decode_opt_slots == 15u);
	CHECK(n_block_slots == 3u);
	/* reset() drops every handle and a reload restores them */
	reg.reset();
	CHECK(all_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. GGML dense routing: n_tokens < 8 stays scalar, n_tokens >= 8 takes the 64x64 WMMA kernel; F32 weights
	 *    (e.g. the MoE router) always keep the exact FP32 scalar kernel */
	{
		const uint32_t K = 256u, R = 130u;
		cap.sig = kSigGgmlDense;
		for (const WmmaGgmlCase &c : kWmmaGgmlCases) {
			const HipWeight w = wmma_ggml_weight(c.type, K, R, 0x1000u);
			const uint64_t rb = w.row_bytes[0];
			const std::string scalar_name = std::string("matmul_") + c.tag;
			for (uint32_t n : {1u, 7u, 8u, 64u, 65u}) {
				const bool wmma = n >= kWmmaMinTokens && c.type != GgmlType::F32;
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u),
				                        y_ptr) == 0);
				CHECK(wmma_expect_launch(
					cap, wmma ? scalar_name + "_wmma" : scalar_name,
					wmma ? (R + 63u) / 64u : (R + 3u) / 4u,
					wmma ? (n + 63u) / 64u : (n + 7u) / 8u, 128u,
					{0xA000u, 0x1000u, 0xB000u, 0xC000u, n, K, R, rb, 1u}));
			}

			/* Scalar pins the GEMV kernels at n = 64; Wmma forces the tiles at n = 8; Mpp (Metal 4 only) is
			 * rejected for matrix-core shapes yet never blocks decode shapes */
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, w,
			                        nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(
				cap, scalar_name, (R + 3u) / 4u, 8u, 128u,
				{0xA000u, 0x1000u, dummy_p, 0xC000u, 64u, K, R, rb, 0u}));
			cap.launches.clear();
			const bool f32 = (c.type == GgmlType::F32);
			CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, w, nullptr,
			                        y_ptr) == 0);
			CHECK(wmma_expect_launch(
				cap, f32 ? scalar_name : scalar_name + "_wmma",
				f32 ? (R + 3u) / 4u : (R + 63u) / 64u, 1u, 128u,
				{0xA000u, 0x1000u, dummy_p, 0xC000u, 8u, K, R, rb, 0u}));
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w, nullptr,
			                        y_ptr) == -ENOTSUP);
			CHECK(cap.launches.empty());
			CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, w, nullptr,
			                        y_ptr) == 0);
			CHECK(wmma_expect_launch(
				cap, scalar_name, (R + 3u) / 4u, 1u, 128u,
				{0xA000u, 0x1000u, dummy_p, 0xC000u, 7u, K, R, rb, 0u}));
		}
	}

	/* 4. MLX dense routing for all 18 (bits, group_size) pairs */
	{
		const uint32_t K = 256u, R = 130u;
		cap.sig = kSigMlxDense;
		for (const WmmaMlxCase &base : kWmmaMlxCases) {
			for (const uint32_t gs : {32u, 64u, 128u}) {
				WmmaMlxCase v = base;
				v.gs = gs;
				const HipWeight w = wmma_mlx_weight(v, K, R, 0x1000u);
				const std::string scalar_name = std::string("matmul_") + v.tag;
				const uint64_t sdt = static_cast<uint32_t>(v.s_dt);
				const uint64_t bdt = static_cast<uint32_t>(v.b_dt);
				for (uint32_t n : {1u, 7u, 8u, 64u}) {
					const bool wmma = n >= kWmmaMinTokens;
					cap.launches.clear();
					CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u),
					                        y_ptr) == 0);
					CHECK(wmma_expect_launch(
						cap, wmma ? scalar_name + "_wmma" : scalar_name,
						wmma ? (R + 63u) / 64u : (R + 3u) / 4u,
						wmma ? (n + 63u) / 64u : (n + 7u) / 8u, 128u,
						{0xA000u, 0x1000u, 0x1100u, 0x1200u, 0xB000u,
					         0xC000u, n, K, R, gs, sdt, bdt, w.row_bytes[0],
					         w.row_bytes[1], w.row_bytes[2], 1u}));
				}
				cap.launches.clear();
				CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u,
				                        w, nullptr, y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, scalar_name, (R + 3u) / 4u, 8u, 128u,
				                         {0xA000u, 0x1000u, 0x1100u, 0x1200u,
				                          dummy_p, 0xC000u, 64u, K, R, gs, sdt, bdt,
				                          w.row_bytes[0], w.row_bytes[1],
				                          w.row_bytes[2], 0u}));
				cap.launches.clear();
				CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w,
				                        nullptr, y_ptr) == -ENOTSUP);
				CHECK(cap.launches.empty());
			}
		}
	}

	/* 5. FP8 dense routing: GEMV / GEMM below 8 tokens, native FP8 x FP8 or the f16 fallback above */
	{
		const uint32_t K = 256u, R = 130u;
		const PlaneDtype s_dt = PlaneDtype::F32;
		struct Fp8Case {
			PlaneLayout layout;
			uint32_t tile_r, tile_k, phase;
			bool native;
		};
		static const Fp8Case kCases[] = {
			{PlaneLayout::Tiled2D, 128u, 128u, 0u,
		         true}, /* aligned [128, 128] scale tiles */
			{PlaneLayout::Tiled2D, 128u, 128u, 13u,
		         true}, /* tile_row_phase is resolved per row */
			{PlaneLayout::Tiled2D, 64u, 64u, 16u, true},
			{PlaneLayout::Tiled2D, 64u, 64u, 32u, true},
			{PlaneLayout::Tiled2D, 16u, 16u, 0u, true},
			{PlaneLayout::Tiled2D, 24u, 64u, 0u,
		         true}, /* tile_r need not be a multiple of 16 */
			{PlaneLayout::Tiled2D, 64u, 40u, 0u,
		         false}, /* tile_k not a multiple of 16 */
			{PlaneLayout::OutputVec, 1u, 1u, 0u, true},
			{PlaneLayout::InputVec, 1u, 1u, 0u, true},
		};
		cap.sig = kSigFp8Dense;
		for (const Fp8Case &c : kCases) {
			const HipWeight w = wmma_fp8_weight(c.layout, s_dt, c.tile_r, c.tile_k,
			                                    c.phase, K, R, 0x1000u);
			const WmmaFp8Meta m = wmma_fp8_meta(c.layout, c.tile_r, c.tile_k, K);
			auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
				return {0xA000u,
				        0x1000u,
				        0x1100u,
				        bias ? 0xB000u : dummy_p,
				        0xC000u,
				        n,
				        K,
				        R,
				        static_cast<uint32_t>(s_dt),
				        m.layout,
				        w.row_bytes[0],
				        m.tile_r,
				        m.tile_k,
				        m.row_elems,
				        static_cast<uint32_t>(w.tile_row_phase[1]),
				        bias ? 1u : 0u};
			};
			const std::string wmma_name =
				c.native ? "matmul_fp8_wmma_fp8" : "matmul_fp8_wmma_f16";
			for (uint32_t n : {8u, 64u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u),
				                        y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, wmma_name, (R + 63u) / 64u,
				                         (n + 63u) / 64u, 128u, args(n, true)));
			}
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 1u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemv", (R + 3u) / 4u, 1u, 128u,
			                         args(1u, false)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 7u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemm", (R + 3u) / 4u, 2u, 128u,
			                         args(7u, false)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, w,
			                        nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemm", (R + 3u) / 4u, 16u, 128u,
			                         args(64u, false)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 64u, w, nullptr,
			                        y_ptr) == -ENOTSUP);
			CHECK(cap.launches.empty());
		}

		/* PlaneDtype::E8M0 Tiled2D(1, 32): GEMV at n=1 and native matmul_fp8_wmma_fp8 at n>=8 */
		{
			const HipWeight w = wmma_fp8_weight(PlaneLayout::Tiled2D, PlaneDtype::E8M0,
			                                    1u, 32u, 0u, K, R, 0x1000u);
			const WmmaFp8Meta m = wmma_fp8_meta(PlaneLayout::Tiled2D, 1u, 32u, K);
			auto args = [&](uint32_t n) -> std::vector<uint64_t> {
				return {0xA000u,
				        0x1000u,
				        0x1100u,
				        dummy_p,
				        0xC000u,
				        n,
				        K,
				        R,
				        static_cast<uint32_t>(PlaneDtype::E8M0),
				        m.layout,
				        w.row_bytes[0],
				        m.tile_r,
				        m.tile_k,
				        m.row_elems,
				        0u,
				        0u};
			};
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 1u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_gemv", (R + 3u) / 4u, 1u, 128u,
			                         args(1u)));
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, x_ptr, 16u, w, nullptr, y_ptr) == 0);
			CHECK(wmma_expect_launch(cap, "matmul_fp8_wmma_fp8", (R + 63u) / 64u, 1u,
			                         128u, args(16u)));
		}
	}

	/* 6. GGML token-grouped MoE: 17 types x (gate/up + down), fused gate+up, guards */
	{
		const uint32_t d_model = 256u, d_ff = 256u, max_tiles = 7u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u),
			    *const out = wmma_ptr(0x9000u);
		for (const WmmaGgmlCase &c : kWmmaGgmlCases) {
			const HipExpertWeight g =
				wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x2000u);
			const HipExpertWeight u =
				wmma_ggml_expert(c.type, d_model, d_ff, 4u, 0x3000u);
			const HipExpertWeight d =
				wmma_ggml_expert(c.type, d_ff, d_model, 4u, 0x4000u);
			cap.sig = kSigGgmlGateUp;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map,
			                                     tile_cnt, act, max_tiles, d_model,
			                                     d_ff) == 0);
			CHECK(wmma_expect_launch(
				cap, std::string("moe_grouped_gate_up_swiglu_") + c.tag + "_wmma",
				(d_ff + 63u) / 64u, max_tiles, 128u,
				{0x5000u, 0x2000u, 0x3000u, 0x6000u, 0x7000u, 0x8000u, d_model,
			         d_ff, g.row_bytes[0], u.row_bytes[0], g.expert_stride[0],
			         u.expert_stride[0], 0u}));
			cap.sig = kSigGgmlDown;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out,
			                                  max_tiles, d_ff, d_model) == 0);
			CHECK(wmma_expect_launch(cap,
			                         std::string("moe_grouped_down_") + c.tag + "_wmma",
			                         (d_model + 63u) / 64u, max_tiles, 128u,
			                         {0x8000u, 0x4000u, 0x6000u, 0x7000u, 0x9000u, d_ff,
			                          d_model, d.row_bytes[0], d.expert_stride[0]}));
		}

		/* d_ff = 130 (not a multiple of 64) on F32, split and fused (up half starts at row d_ff) */
		const HipExpertWeight g =
			wmma_ggml_expert(GgmlType::F32, d_model, 130u, 4u, 0x2000u);
		const HipExpertWeight u =
			wmma_ggml_expert(GgmlType::F32, d_model, 130u, 4u, 0x3000u);
		const HipExpertWeight gf =
			wmma_ggml_expert(GgmlType::F32, d_model, 260u, 4u, 0x2000u);
		cap.sig = kSigGgmlGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, 130u) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_grouped_gate_up_swiglu_f32_wmma", 3u, max_tiles, 128u,
			{0x5000u, 0x2000u, 0x2000u, 0x6000u, 0x7000u, 0x8000u, d_model, 130u,
		         gf.row_bytes[0], gf.row_bytes[0], gf.expert_stride[0], gf.expert_stride[0],
		         130ull * gf.row_bytes[0]}));

		/* Guards: zero tiles is a no-op, null buffers, Scalar / Mpp request, mixed or cross-format weights */
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, 0u, d_model, 130u) == 0);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, tile_map, tile_cnt, out, 0u, 130u,
		                                  d_model) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_moe_grouped_gate_up(lc, nullptr, g, u, false, tile_map, tile_cnt,
		                                     act, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, nullptr, tile_cnt,
		                                     act, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, nullptr,
		                                     act, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     nullptr, 2u, d_model, 130u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, nullptr, g, tile_map, tile_cnt, out, 2u, 130u,
		                                  d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, nullptr, tile_cnt, out, 2u, 130u,
		                                  d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, tile_map, nullptr, out, 2u, 130u,
		                                  d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, g, tile_map, tile_cnt, nullptr, 2u, 130u,
		                                  d_model) == -EINVAL);
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp}) {
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false,
			                                     tile_map, tile_cnt, act, 2u, d_model,
			                                     130u) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(with_path(p), act, g, tile_map, tile_cnt,
			                                  out, 2u, 130u, d_model) == -ENOTSUP);
		}
		const HipExpertWeight u16 =
			wmma_ggml_expert(GgmlType::F16, d_model, 130u, 4u, 0x3000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u16, false, tile_map,
		                                     tile_cnt, act, 2u, d_model, 130u) == -ENOTSUP);
		const WmmaMlxCase &mv = kWmmaMlxCases[1];
		const HipExpertWeight mu =
			wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, 256u, 130u, 4u, 0x3000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, mu, false, tile_map, tile_cnt,
		                                     act, 2u, d_model, 130u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	test_hip_wmma_registry_part2(rig);
}

} /* namespace cinder::hip_mock_test */
