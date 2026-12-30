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

void test_hip_wmma_registry_part2(WmmaRegistryRig &rig)
{
	auto &cap = rig.cap;
	auto &lc = rig.lc;
	auto &reg = rig.reg;
	auto &loader = rig.loader;
	auto with_path = [&](MatmulPath p) { return rig.with_path(p); };
	(void)loader;

	/* 7. MLX token-grouped MoE: all 18 (bits, group_size) pairs + mixed gs + mismatched bits veto */
	{
		const uint32_t d_model = 256u, d_ff = 256u, max_tiles = 5u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u),
			    *const out = wmma_ptr(0x9000u);
		for (const WmmaMlxCase &base : kWmmaMlxCases) {
			for (const uint32_t gs : {32u, 64u, 128u}) {
				WmmaMlxCase v = base;
				v.gs = gs;
				const HipExpertWeight g = wmma_mlx_expert(
					v, v.s_dt, v.b_dt, d_model, d_ff, 4u, 0x2000u);
				const HipExpertWeight u = wmma_mlx_expert(
					v, v.b_dt, v.s_dt, d_model, d_ff, 4u, 0x3000u);
				const HipExpertWeight d = wmma_mlx_expert(v, v.s_dt, v.b_dt, d_ff,
				                                          d_model, 4u, 0x4000u);
				cap.sig = kSigMlxGateUp;
				cap.launches.clear();
				CHECK(reg.launch_moe_grouped_gate_up(
					      lc, sorted_x, g, u, false, tile_map, tile_cnt, act,
					      max_tiles, d_model, d_ff) == 0);
				CHECK(wmma_expect_launch(
					cap,
					std::string("moe_grouped_gate_up_swiglu_") + v.tag +
						"_wmma",
					(d_ff + 63u) / 64u, max_tiles, 128u,
					{0x5000u,
				         0x2000u,
				         0x2100u,
				         0x2200u,
				         0x3000u,
				         0x3100u,
				         0x3200u,
				         0x6000u,
				         0x7000u,
				         0x8000u,
				         d_model,
				         d_ff,
				         gs,
				         gs,
				         static_cast<uint32_t>(v.s_dt),
				         static_cast<uint32_t>(v.b_dt),
				         static_cast<uint32_t>(v.b_dt),
				         static_cast<uint32_t>(v.s_dt),
				         g.row_bytes[0],
				         g.row_bytes[1],
				         g.row_bytes[2],
				         u.row_bytes[0],
				         u.row_bytes[1],
				         u.row_bytes[2],
				         g.expert_stride[0],
				         g.expert_stride[1],
				         g.expert_stride[2],
				         u.expert_stride[0],
				         u.expert_stride[1],
				         u.expert_stride[2],
				         0u}));
				cap.sig = kSigMlxDown;
				cap.launches.clear();
				CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt,
				                                  out, max_tiles, d_ff,
				                                  d_model) == 0);
				CHECK(wmma_expect_launch(
					cap, std::string("moe_grouped_down_") + v.tag + "_wmma",
					(d_model + 63u) / 64u, max_tiles, 128u,
					{0x8000u, 0x4000u, 0x4100u, 0x4200u, 0x6000u, 0x7000u,
				         0x9000u, d_ff, d_model, gs, static_cast<uint32_t>(v.s_dt),
				         static_cast<uint32_t>(v.b_dt), d.row_bytes[0],
				         d.row_bytes[1], d.row_bytes[2], d.expert_stride[0],
				         d.expert_stride[1], d.expert_stride[2]}));
			}
		}

		/* Fused gate+up: one tensor of 2 * d_ff rows, up half at row d_ff */
		const WmmaMlxCase &v = kWmmaMlxCases[5]; /* q8, gs=128 */
		const HipExpertWeight gf =
			wmma_mlx_expert(v, v.s_dt, v.b_dt, d_model, 2u * d_ff, 4u, 0x2000u);
		cap.sig = kSigMlxGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_mlx_q8_wmma",
		                         (d_ff + 63u) / 64u, max_tiles, 128u,
		                         {0x5000u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x6000u,
		                          0x7000u,
		                          0x8000u,
		                          d_model,
		                          d_ff,
		                          v.gs,
		                          v.gs,
		                          static_cast<uint32_t>(v.s_dt),
		                          static_cast<uint32_t>(v.b_dt),
		                          static_cast<uint32_t>(v.s_dt),
		                          static_cast<uint32_t>(v.b_dt),
		                          gf.row_bytes[0],
		                          gf.row_bytes[1],
		                          gf.row_bytes[2],
		                          gf.row_bytes[0],
		                          gf.row_bytes[1],
		                          gf.row_bytes[2],
		                          gf.expert_stride[0],
		                          gf.expert_stride[1],
		                          gf.expert_stride[2],
		                          gf.expert_stride[0],
		                          gf.expert_stride[1],
		                          gf.expert_stride[2],
		                          static_cast<uint64_t>(d_ff)}));

		/* Same bits with differing group_size IS supported on grouped MoE */
		WmmaMlxCase v3_32 = kWmmaMlxCases[1];
		v3_32.gs = 32u;
		WmmaMlxCase v3_128 = kWmmaMlxCases[1];
		v3_128.gs = 128u;
		const HipExpertWeight g3_32 =
			wmma_mlx_expert(v3_32, v3_32.s_dt, v3_32.b_dt, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u3_128 = wmma_mlx_expert(v3_128, v3_128.b_dt, v3_128.s_dt,
		                                               d_model, d_ff, 4u, 0x3000u);
		cap.sig = kSigMlxGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g3_32, u3_128, false, tile_map,
		                                     tile_cnt, act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_mlx_q3_wmma",
		                         (d_ff + 63u) / 64u, max_tiles, 128u,
		                         {0x5000u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x3000u,
		                          0x3100u,
		                          0x3200u,
		                          0x6000u,
		                          0x7000u,
		                          0x8000u,
		                          d_model,
		                          d_ff,
		                          32u,
		                          128u,
		                          static_cast<uint32_t>(v3_32.s_dt),
		                          static_cast<uint32_t>(v3_32.b_dt),
		                          static_cast<uint32_t>(v3_128.b_dt),
		                          static_cast<uint32_t>(v3_128.s_dt),
		                          g3_32.row_bytes[0],
		                          g3_32.row_bytes[1],
		                          g3_32.row_bytes[2],
		                          u3_128.row_bytes[0],
		                          u3_128.row_bytes[1],
		                          u3_128.row_bytes[2],
		                          g3_32.expert_stride[0],
		                          g3_32.expert_stride[1],
		                          g3_32.expert_stride[2],
		                          u3_128.expert_stride[0],
		                          u3_128.expert_stride[1],
		                          u3_128.expert_stride[2],
		                          0u}));

		/* Differing bits gate / up have no grouped kernel (the backend falls back to per-token MoE) */
		const HipExpertWeight mg =
			wmma_mlx_expert(kWmmaMlxCases[1], kWmmaMlxCases[1].s_dt,
		                        kWmmaMlxCases[1].b_dt, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight mu =
			wmma_mlx_expert(kWmmaMlxCases[5], kWmmaMlxCases[5].s_dt,
		                        kWmmaMlxCases[5].b_dt, d_model, d_ff, 4u, 0x3000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, mg, mu, false, tile_map,
		                                     tile_cnt, act, max_tiles, d_model,
		                                     d_ff) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_gate_up(with_path(MatmulPath::Scalar), sorted_x, mg,
		                                     mg, false, tile_map, tile_cnt, act, max_tiles,
		                                     d_model, d_ff) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(with_path(MatmulPath::Mpp), act, mg, tile_map,
		                                  tile_cnt, out, max_tiles, d_ff,
		                                  d_model) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 8. FP8 token-grouped MoE: native FP8 x FP8 vs f16 fallback selection (native needs tile_k % 16 == 0 on Tiled2D) */
	{
		const uint32_t K = 128u, max_tiles = 6u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u),
			    *const out = wmma_ptr(0x9000u);

		/* gu(): gate / up pair -> launch name + ABI; native = every scale plane takes the FP8 x FP8 kernel */
		auto gu_launch_ok = [&](const HipExpertWeight &g, const HipExpertWeight &u,
		                        bool fused, uint32_t dff, bool native, uint32_t g_tr,
		                        uint32_t g_tk, PlaneLayout g_layout, uint32_t u_tr,
		                        uint32_t u_tk, PlaneLayout u_layout) -> bool {
			cap.sig = kSigFp8GateUp;
			cap.launches.clear();
			if (reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, fused, tile_map,
			                                   tile_cnt, act, max_tiles, K, dff) != 0)
				return false;
			const WmmaFp8Meta gm = wmma_fp8_meta(g_layout, g_tr, g_tk, K);
			const WmmaFp8Meta um = wmma_fp8_meta(u_layout, u_tr, u_tk, K);
			const HipExpertWeight &ur = fused ? g : u;
			return wmma_expect_launch(
				cap,
				native ? "moe_grouped_gate_up_swiglu_fp8_wmma_fp8"
				       : "moe_grouped_gate_up_swiglu_fp8_wmma_f16",
				(dff + 63u) / 64u, max_tiles, 128u,
				{0x5000u,
			         reinterpret_cast<uintptr_t>(g.bufs[0]),
			         reinterpret_cast<uintptr_t>(g.bufs[1]),
			         reinterpret_cast<uintptr_t>(ur.bufs[0]),
			         reinterpret_cast<uintptr_t>(ur.bufs[1]),
			         0x6000u,
			         0x7000u,
			         0x8000u,
			         K,
			         dff,
			         fused ? 1u : 0u,
			         static_cast<uint32_t>(g.plane_dtypes[1]),
			         gm.layout,
			         g.row_bytes[0],
			         gm.tile_r,
			         gm.tile_k,
			         gm.row_elems,
			         static_cast<uint32_t>(ur.plane_dtypes[1]),
			         um.layout,
			         ur.row_bytes[0],
			         um.tile_r,
			         um.tile_k,
			         um.row_elems,
			         g.expert_stride[0],
			         g.expert_stride[1],
			         ur.expert_stride[0],
			         ur.expert_stride[1]});
		};

		/* split: Tiled2D F32 gate + OutputVec BF16 up -> native */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, K,
			                        dff, 4u, 0x2000u);
			const HipExpertWeight u =
				wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, K,
			                        dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, true, 64u, 64u, PlaneLayout::Tiled2D,
			                   1u, 1u, PlaneLayout::OutputVec));
		}
		/* split: a gate scale tile_r that is not a multiple of 16 stays native (scales are resolved per row) */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 24u, 64u, K,
			                        dff, 4u, 0x2000u);
			const HipExpertWeight u =
				wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, K,
			                        dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, true, 24u, 64u, PlaneLayout::Tiled2D,
			                   1u, 1u, PlaneLayout::InputVec));
		}
		/* split: a gate scale tile_k that is not a multiple of 16 -> f16 fallback */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 40u, K,
			                        dff, 4u, 0x2000u);
			const HipExpertWeight u =
				wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F16, 1u, 1u, K,
			                        dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, false, 64u, 40u, PlaneLayout::Tiled2D,
			                   1u, 1u, PlaneLayout::InputVec));
		}
		/* split: only the up scale tile_k is misaligned -> f16 fallback for the pair */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight g =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, K,
			                        dff, 4u, 0x2000u);
			const HipExpertWeight u =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 24u, K,
			                        dff, 4u, 0x3000u);
			CHECK(gu_launch_ok(g, u, false, dff, false, 64u, 64u, PlaneLayout::Tiled2D,
			                   64u, 24u, PlaneLayout::Tiled2D));
		}
		/* fused, d_ff = 64: the up half starts at a 16-aligned row -> native */
		{
			const uint32_t dff = 64u;
			const HipExpertWeight gf =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, K,
			                        2u * dff, 4u, 0x2000u);
			CHECK(gu_launch_ok(gf, gf, true, dff, true, 64u, 64u, PlaneLayout::Tiled2D,
			                   64u, 64u, PlaneLayout::Tiled2D));
		}
		/* fused, d_ff = 70: the up half starts at row 70, which is resolved per row -> still native */
		{
			const uint32_t dff = 70u;
			const HipExpertWeight gf =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::BF16, 64u, 64u, K,
			                        2u * dff, 4u, 0x2000u);
			CHECK(gu_launch_ok(gf, gf, true, dff, true, 64u, 64u, PlaneLayout::Tiled2D,
			                   64u, 64u, PlaneLayout::Tiled2D));
		}
		/* fused with a shared InputVec scale -> native, even at d_ff = 70 */
		{
			const uint32_t dff = 70u;
			const HipExpertWeight gf =
				wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F32, 1u, 1u, K,
			                        2u * dff, 4u, 0x2000u);
			CHECK(gu_launch_ok(gf, gf, true, dff, true, 1u, 1u, PlaneLayout::InputVec,
			                   1u, 1u, PlaneLayout::InputVec));
		}

		/* down: Tiled2D 64x64 and 24x64 -> native, tile_k = 40 -> f16, shared InputVec -> native */
		struct DownCase {
			PlaneLayout layout;
			PlaneDtype s_dt;
			uint32_t tile_r, tile_k;
			bool native;
		};
		static const DownCase kDown[] = {
			{PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 64u, true},
			{PlaneLayout::Tiled2D, PlaneDtype::F16, 24u, 64u, true},
			{PlaneLayout::Tiled2D, PlaneDtype::F16, 64u, 40u, false},
			{PlaneLayout::InputVec, PlaneDtype::BF16, 1u, 1u, true},
			{PlaneLayout::OutputVec, PlaneDtype::F32, 1u, 1u, true},
		};
		const uint32_t dff = 64u;
		cap.sig = kSigFp8Down;
		for (const DownCase &c : kDown) {
			const HipExpertWeight d = wmma_fp8_expert(c.layout, c.s_dt, c.tile_r,
			                                          c.tile_k, dff, K, 4u, 0x4000u);
			const WmmaFp8Meta m = wmma_fp8_meta(c.layout, c.tile_r, c.tile_k, dff);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out,
			                                  max_tiles, dff, K) == 0);
			CHECK(wmma_expect_launch(
				cap,
				c.native ? "moe_grouped_down_fp8_wmma_fp8"
					 : "moe_grouped_down_fp8_wmma_f16",
				(K + 63u) / 64u, max_tiles, 128u,
				{0x8000u, 0x4000u, 0x4100u, 0x6000u, 0x7000u, 0x9000u, dff, K,
			         static_cast<uint32_t>(c.s_dt), m.layout, d.row_bytes[0], m.tile_r,
			         m.tile_k, m.row_elems, d.expert_stride[0], d.expert_stride[1]}));
		}
		/* PlaneDtype::E8M0 Tiled2D(1, 32) grouped MoE -> native FP8 x FP8 WMMA */
		{
			const HipExpertWeight g_mx8 =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u, K,
			                        dff, 4u, 0x2000u);
			const HipExpertWeight u_mx8 =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u, K,
			                        dff, 4u, 0x3000u);
			const HipExpertWeight d_mx8 =
				wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::E8M0, 1u, 32u,
			                        dff, K, 4u, 0x4000u);
			CHECK(reg.supports_grouped_moe_layer(g_mx8, u_mx8, false, d_mx8));
			CHECK(gu_launch_ok(g_mx8, u_mx8, false, dff, true, 1u, 32u,
			                   PlaneLayout::Tiled2D, 1u, 32u, PlaneLayout::Tiled2D));
			const WmmaFp8Meta dm = wmma_fp8_meta(PlaneLayout::Tiled2D, 1u, 32u, dff);
			cap.sig = kSigFp8Down;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, act, d_mx8, tile_map, tile_cnt, out,
			                                  max_tiles, dff, K) == 0);
			CHECK(wmma_expect_launch(
				cap, "moe_grouped_down_fp8_wmma_fp8", (K + 63u) / 64u, max_tiles,
				128u,
				{0x8000u, 0x4000u, 0x4100u, 0x6000u, 0x7000u, 0x9000u, dff, K,
			         static_cast<uint32_t>(PlaneDtype::E8M0), dm.layout,
			         d_mx8.row_bytes[0], dm.tile_r, dm.tile_k, dm.row_elems,
			         d_mx8.expert_stride[0], d_mx8.expert_stride[1]}));
		}

		const HipExpertWeight d0 = wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::BF16,
		                                           1u, 1u, dff, K, 4u, 0x4000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(with_path(MatmulPath::Scalar), act, d0, tile_map,
		                                  tile_cnt, out, max_tiles, dff, K) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(with_path(MatmulPath::Mpp), act, d0, tile_map,
		                                  tile_cnt, out, max_tiles, dff, K) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(lc, act, d0, tile_map, tile_cnt, nullptr,
		                                  max_tiles, dff, K) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d0, tile_map, tile_cnt, out, 0u, dff,
		                                  K) == 0);
		CHECK(cap.launches.empty());
	}

	/* 8b. Per-layer grouped-MoE veto: exact gate / up / down compatibility, decided before any row is sorted */
	{
		const uint32_t d_model = 256u, d_ff = 128u;

		/* GGML: one pure type for gate / up (down may differ); fused tensors count as both halves */
		const HipExpertWeight gq4 =
			wmma_ggml_expert(GgmlType::Q4_0, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight uq4 =
			wmma_ggml_expert(GgmlType::Q4_0, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight dq4 =
			wmma_ggml_expert(GgmlType::Q4_0, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf4 =
			wmma_ggml_expert(GgmlType::Q4_0, d_model, 2u * d_ff, 4u, 0x2000u);
		const HipExpertWeight uq5 =
			wmma_ggml_expert(GgmlType::Q5_0, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight df16 =
			wmma_ggml_expert(GgmlType::F16, d_ff, d_model, 4u, 0x4000u);
		CHECK(reg.supports_grouped_moe_layer(gq4, uq4, false, dq4));
		CHECK(reg.supports_grouped_moe_layer(gf4, gf4, true, dq4));
		CHECK(reg.supports_grouped_moe_layer(gq4, uq4, false, df16));
		CHECK(!reg.supports_grouped_moe_layer(gq4, uq5, false, dq4));
		const HipExpertWeight gf32 =
			wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight uf16 =
			wmma_ggml_expert(GgmlType::F16, d_model, d_ff, 4u, 0x3000u);
		CHECK(!reg.supports_grouped_moe_layer(gf32, uf16, false, dq4));
		HipExpertWeight gunk = gq4;
		gunk.type = static_cast<GgmlType>(9u); /* Q8_1: no pure-type kernel */
		CHECK(!reg.supports_grouped_moe_layer(gunk, gunk, false, dq4));
		HipExpertWeight dnull = dq4;
		dnull.bufs[0] = nullptr;
		CHECK(!reg.supports_grouped_moe_layer(gq4, uq4, false, dnull));

		/* Cross-format gate / down, or gate / up, never group */
		const WmmaMlxCase &mv = kWmmaMlxCases[1];
		const HipExpertWeight mgu =
			wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight mdn =
			wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, d_ff, d_model, 4u, 0x4000u);
		CHECK(!reg.supports_grouped_moe_layer(gq4, uq4, false, mdn));
		CHECK(!reg.supports_grouped_moe_layer(gq4, mgu, false, dq4));

		/* MLX: gate / up share one bit width (possibly with differing group_size); down may use another variant */
		const HipExpertWeight mup =
			wmma_mlx_expert(mv, mv.b_dt, mv.s_dt, d_model, d_ff, 4u, 0x3000u);
		WmmaMlxCase mv_diff_gs = mv;
		mv_diff_gs.gs = (mv.gs == 32u) ? 64u : 32u;
		const HipExpertWeight mup_diff_gs =
			wmma_mlx_expert(mv_diff_gs, mv.b_dt, mv.s_dt, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight mgf =
			wmma_mlx_expert(mv, mv.s_dt, mv.b_dt, d_model, 2u * d_ff, 4u, 0x2000u);
		const WmmaMlxCase &mv8 = kWmmaMlxCases[5];
		const HipExpertWeight mu8 =
			wmma_mlx_expert(mv8, mv8.s_dt, mv8.b_dt, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight md8 =
			wmma_mlx_expert(mv8, mv8.s_dt, mv8.b_dt, d_ff, d_model, 4u, 0x4000u);
		CHECK(reg.supports_grouped_moe_layer(mgu, mup, false, mdn));
		CHECK(reg.supports_grouped_moe_layer(mgu, mup_diff_gs, false, mdn));
		CHECK(reg.supports_grouped_moe_layer(mgf, mgf, true, mdn));
		CHECK(reg.supports_grouped_moe_layer(mgu, mup, false, md8));
		CHECK(!reg.supports_grouped_moe_layer(mgu, mu8, false, mdn));
		HipExpertWeight mdbad = mdn;
		mdbad.bufs[2] = nullptr;
		CHECK(!reg.supports_grouped_moe_layer(mgu, mup, false, mdbad));
		/* FP8: valid 2-plane bundles for the pair; scale tiles never veto (a misaligned tile_k uses the f16 kernel) */
		const HipExpertWeight fgu = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32,
		                                            64u, 64u, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight fup =
			wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, d_model,
		                        d_ff, 4u, 0x3000u);
		const HipExpertWeight fdn = wmma_fp8_expert(PlaneLayout::InputVec, PlaneDtype::F16,
		                                            1u, 1u, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight fgf =
			wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32, 64u, 64u, d_model,
		                        2u * d_ff, 4u, 0x2000u);
		const HipExpertWeight fgu40 = wmma_fp8_expert(PlaneLayout::Tiled2D, PlaneDtype::F32,
		                                              64u, 40u, d_model, d_ff, 4u, 0x2000u);
		CHECK(reg.supports_grouped_moe_layer(fgu, fup, false, fdn));
		CHECK(reg.supports_grouped_moe_layer(fgf, fgf, true, fdn));
		CHECK(reg.supports_grouped_moe_layer(fgu40, fup, false, fdn));
		const HipExpertWeight fup_small =
			wmma_fp8_expert(PlaneLayout::OutputVec, PlaneDtype::BF16, 1u, 1u, d_model,
		                        d_ff / 2u, 4u, 0x3000u);
		CHECK(!reg.supports_grouped_moe_layer(fgu, fup_small, false, fdn));
		HipExpertWeight fbad = fdn;
		fbad.plane_dtypes[0] = PlaneDtype::F16; /* weights must be E4M3FN bytes */
		CHECK(!reg.supports_grouped_moe_layer(fgu, fup, false, fbad));
	}

	/* 9. Grouped-MoE capability is per format; a custom handler without grouped slots is rejected cleanly */
	{
		CHECK(reg.supports_grouped_moe(WeightFormat::GgmlBlock));
		CHECK(reg.supports_grouped_moe(WeightFormat::MlxAffine));
		CHECK(reg.supports_grouped_moe(WeightFormat::Fp8Block2D));
		CHECK(reg.supports_grouped_moe(WeightFormat::Exl3));
		CHECK(reg.supports_grouped_moe(WeightFormat::Fp4));
		CHECK(!reg.supports_grouped_moe(WeightFormat::Unknown));

		const auto kCustomFmt = static_cast<WeightFormat>(97u);
		HipQuantOps custom{};
		custom.format = kCustomFmt;
		custom.name = "no_grouped";
		custom.load_functions = [](void *, void *, HipQuantGetFn,
		                           const HipQuantDeviceOps *) -> int { return 0; };
		custom.reset = [](void *, const HipQuantDeviceOps *) {};
		custom.validate_bundle = [](const WeightBundle &, uint32_t, uint32_t, bool) -> int {
			return 0;
		};
		custom.launch_embed = [](const void *, const HipQuantLaunchCtx &, const HipWeight &,
		                         void *, void *, uint32_t, uint32_t,
		                         int32_t) -> int { return 0; };
		custom.launch_matmul = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t,
		                          const HipWeight &, void *, void *) -> int { return 0; };
		custom.launch_moe_gate_up = [](const void *, const HipQuantLaunchCtx &, void *,
		                               const HipExpertWeight &, const HipExpertWeight &,
		                               bool, void *, void *, uint32_t, uint32_t, uint32_t,
		                               uint32_t, uint32_t, uint32_t) -> int { return 0; };
		custom.launch_moe_down = [](const void *, const HipQuantLaunchCtx &, void *,
		                            const HipExpertWeight &, void *, void *, void *,
		                            uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
		                            uint32_t) -> int { return 0; };
		CHECK(reg.register_ops(custom, nullptr) == 0);
		CHECK(!reg.supports_grouped_moe(kCustomFmt));

		HipExpertWeight ce{};
		ce.format = kCustomFmt;
		ce.n_planes = 1u;
		ce.bufs[0] = wmma_ptr(0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), ce, ce, false,
		                                     wmma_ptr(0x6000u), wmma_ptr(0x7000u),
		                                     wmma_ptr(0x8000u), 4u, 64u, 64u) == -ENOTSUP);
		CHECK(reg.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), ce, wmma_ptr(0x6000u),
		                                  wmma_ptr(0x7000u), wmma_ptr(0x9000u), 4u, 64u,
		                                  64u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}
}

} /* namespace cinder::hip_mock_test */
