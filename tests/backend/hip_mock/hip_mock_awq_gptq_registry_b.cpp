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
#include "backend/hip_mock/hip_mock_awq_gptq_helpers.h"

namespace cinder::hip_mock_test
{

void test_hip_awq_gptq_registry_part2(AwqGptqRegistryRig &rig)
{
	auto &cap = rig.cap;
	auto &lc = rig.lc;
	auto &reg = rig.reg;
	const uint64_t dummy_p = rig.dummy_p;
	void *const x_ptr = rig.x_ptr;
	void *const y_ptr = rig.y_ptr;
	auto with_path = [&](MatmulPath p) { return rig.with_path(p); };
	constexpr auto mock_get_fn = wmma_mock_get_fn;
	using MockLoader = WmmaMockLoader;
	const auto &sp_awq_gemm = rig.sp_awq_gemm;
	const auto &sp_awq_gemv = rig.sp_awq_gemv;
	const auto &sp_gptq4_v1_no_gi = rig.sp_gptq4_v1_no_gi;
	const auto &sp_gptq4_v1_gi = rig.sp_gptq4_v1_gi;
	const auto &sp_gptq4_v2_sym = rig.sp_gptq4_v2_sym;
	const auto &sp_gptq8_gi = rig.sp_gptq8_gi;
	(void)sp_gptq4_v1_no_gi;
	(void)x_ptr;
	(void)y_ptr;

	/* 6. MoE decode (separate mixed variants, fused gate_up, shared vs per-expert g_idx) */
	{
		const uint32_t d_model = 128u, d_ff = 96u, top_k = 2u, n_tokens = 3u;
		void *const ids = wmma_ptr(0xD000u), *const act = wmma_ptr(0xE000u);
		void *const wts = wmma_ptr(0xF000u), *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g_v1 =
			awq_gptq_test_expert(sp_gptq4_v1_gi, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u_gemm =
			awq_gptq_test_expert(sp_awq_gemm, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d_q8 =
			awq_gptq_test_expert(sp_gptq8_gi, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight d_sym =
			awq_gptq_test_expert(sp_gptq4_v2_sym, d_ff, d_model, 4u, 0x4800u);
		CHECK(g_v1.expert_stride[3] == 0u);
		CHECK(d_q8.expert_stride[3] == static_cast<uint64_t>(d_ff) * 4u);

		cap.sig = kSigAwqGptqGateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_v1, u_gemm, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 1u, 3u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_awq_gptq", (d_ff + 3u) / 4u,
		                         n_tokens * top_k, 128u,
		                         {0xA000u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x2300u,
		                          0x3000u,
		                          0x3100u,
		                          0x3200u,
		                          dummy_p,
		                          0xD000u,
		                          0xE000u,
		                          n_tokens,
		                          d_model,
		                          d_ff,
		                          top_k,
		                          1u,
		                          3u,
		                          0u,
		                          g_v1.bits,
		                          g_v1.group_size,
		                          static_cast<uint32_t>(g_v1.plane_dtypes[1]),
		                          g_v1.format_flags,
		                          g_v1.row_bytes[0],
		                          g_v1.row_bytes[1],
		                          g_v1.row_bytes[2],
		                          u_gemm.bits,
		                          u_gemm.group_size,
		                          static_cast<uint32_t>(u_gemm.plane_dtypes[1]),
		                          u_gemm.format_flags,
		                          u_gemm.row_bytes[0],
		                          u_gemm.row_bytes[1],
		                          u_gemm.row_bytes[2],
		                          g_v1.expert_stride[0],
		                          g_v1.expert_stride[1],
		                          g_v1.expert_stride[2],
		                          0u,
		                          u_gemm.expert_stride[0],
		                          u_gemm.expert_stride[1],
		                          u_gemm.expert_stride[2],
		                          0u}));

		/* Fused gate+up AwqGemv */
		const HipExpertWeight gf_gemv =
			awq_gptq_test_expert(sp_awq_gemv, d_model, 2u * d_ff, 4u, 0x2400u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf_gemv, gf_gemv, true, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_gate_up_swiglu_awq_gptq" &&
		      cap.launches[0].args[17] == 1u);

		/* MoE down: GPTQ 8-bit with per-expert g_idx (stride = d_ff * 4) + GPTQ 4-bit v2 symmetric */
		cap.sig = kSigAwqGptqDown;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_q8, ids, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_awq_gptq",
		                         (d_model + 3u) / 4u, n_tokens, 128u,
		                         {0xE000u,
		                          0x4000u,
		                          0x4100u,
		                          0x4200u,
		                          0x4300u,
		                          0xD000u,
		                          0xF000u,
		                          0x9000u,
		                          n_tokens,
		                          d_model,
		                          d_ff,
		                          top_k,
		                          0u,
		                          4u,
		                          d_q8.bits,
		                          d_q8.group_size,
		                          static_cast<uint32_t>(d_q8.plane_dtypes[1]),
		                          d_q8.format_flags,
		                          d_q8.row_bytes[0],
		                          d_q8.row_bytes[1],
		                          d_q8.row_bytes[2],
		                          d_q8.expert_stride[0],
		                          d_q8.expert_stride[1],
		                          d_q8.expert_stride[2],
		                          d_q8.expert_stride[3]}));

		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_sym, ids, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 2u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_down_weighted_reduce_awq_gptq",
		                         (d_model + 3u) / 4u, n_tokens, 128u,
		                         {0xE000u,
		                          0x4800u,
		                          0x4900u,
		                          dummy_p,
		                          dummy_p,
		                          0xD000u,
		                          0xF000u,
		                          0x9000u,
		                          n_tokens,
		                          d_model,
		                          d_ff,
		                          top_k,
		                          2u,
		                          4u,
		                          d_sym.bits,
		                          d_sym.group_size,
		                          static_cast<uint32_t>(d_sym.plane_dtypes[1]),
		                          d_sym.format_flags,
		                          d_sym.row_bytes[0],
		                          d_sym.row_bytes[1],
		                          0u,
		                          d_sym.expert_stride[0],
		                          d_sym.expert_stride[1],
		                          0u,
		                          0u}));

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_v1, u_gemm, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 5u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d_q8, ids, wts, out, n_tokens, d_model, d_ff,
		                          top_k, 3u, 2u) == -EINVAL);
		const HipExpertWeight ggml_up =
			wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_v1, ggml_up, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 7. Token-grouped MoE prefill WMMA + per-layer grouped veto */
	{
		const uint32_t d_model = 128u, d_ff = 96u, max_tiles = 5u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u),
			    *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g =
			awq_gptq_test_expert(sp_gptq4_v1_gi, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u =
			awq_gptq_test_expert(sp_awq_gemv, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d =
			awq_gptq_test_expert(sp_gptq8_gi, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf =
			awq_gptq_test_expert(sp_awq_gemm, d_model, 2u * d_ff, 4u, 0x2000u);

		CHECK(reg.supports_grouped_moe_layer(g, u, false, d));
		CHECK(reg.supports_grouped_moe_layer(gf, gf, true, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, awq_gptq_test_expert(sp_awq_gemv, d_model, 64u, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, u, false, awq_gptq_test_expert(sp_gptq8_gi, 64u, d_model, 4u, 0x4000u)));
		{
			HipExpertWeight odd_fused =
				awq_gptq_test_expert(sp_awq_gemv, d_model, 65u, 4u, 0x2000u);
			CHECK(!reg.supports_grouped_moe_layer(odd_fused, odd_fused, true, d));
		}

		cap.sig = kSigAwqGptqGroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_awq_gptq_wmma",
		                         (d_ff + 63u) / 64u, max_tiles, 128u,
		                         {0x5000u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x2300u,
		                          0x3000u,
		                          0x3100u,
		                          0x3200u,
		                          dummy_p,
		                          0x6000u,
		                          0x7000u,
		                          0x8000u,
		                          d_model,
		                          d_ff,
		                          0u,
		                          g.bits,
		                          g.group_size,
		                          static_cast<uint32_t>(g.plane_dtypes[1]),
		                          g.format_flags,
		                          g.row_bytes[0],
		                          g.row_bytes[1],
		                          g.row_bytes[2],
		                          u.bits,
		                          u.group_size,
		                          static_cast<uint32_t>(u.plane_dtypes[1]),
		                          u.format_flags,
		                          u.row_bytes[0],
		                          u.row_bytes[1],
		                          u.row_bytes[2],
		                          g.expert_stride[0],
		                          g.expert_stride[1],
		                          g.expert_stride[2],
		                          0u,
		                          u.expert_stride[0],
		                          u.expert_stride[1],
		                          u.expert_stride[2],
		                          0u}));

		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_grouped_gate_up_swiglu_awq_gptq_wmma" &&
		      cap.launches[0].args[14] == 1u);

		cap.sig = kSigAwqGptqGroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles,
		                                  d_ff, d_model) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_down_awq_gptq_wmma",
		                         (d_model + 63u) / 64u, max_tiles, 128u,
		                         {0x8000u,
		                          0x4000u,
		                          0x4100u,
		                          0x4200u,
		                          0x4300u,
		                          0x6000u,
		                          0x7000u,
		                          0x9000u,
		                          d_ff,
		                          d_model,
		                          d.bits,
		                          d.group_size,
		                          static_cast<uint32_t>(d.plane_dtypes[1]),
		                          d.format_flags,
		                          d.row_bytes[0],
		                          d.row_bytes[1],
		                          d.row_bytes[2],
		                          d.expert_stride[0],
		                          d.expert_stride[1],
		                          d.expert_stride[2],
		                          d.expert_stride[3]}));

		/* Scalar / Mpp rejected for grouped MoE */
		cap.launches.clear();
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp}) {
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false,
			                                     tile_map, tile_cnt, act, max_tiles,
			                                     d_model, d_ff) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(with_path(p), act, d, tile_map, tile_cnt,
			                                  out, max_tiles, d_ff,
			                                  d_model) == -ENOTSUP);
		}
		CHECK(cap.launches.empty());
	}

	/* 8. Direct hip_awq_gptq_quant_ops() partial load rollback */
	{
		const HipQuantOps &ops = hip_awq_gptq_quant_ops();
		CHECK(ops.format == WeightFormat::AwqGptq);
		CHECK(std::strcmp(ops.name, "awq_gptq") == 0);
		auto empty = [](const AwqGptqHipState &s) -> bool {
			return !s.fn_gemv && !s.fn_wmma && !s.fn_moe_gu && !s.fn_moe_down &&
			       !s.fn_moe_grouped_gu_wmma && !s.fn_moe_grouped_down_wmma;
		};
		AwqGptqHipState st{};
		MockLoader ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 6u);
		for (size_t i = 0u; i < 6u; i++)
			CHECK_EQ_STR(ok.names[i], kAwqGptqSymbols[i]);
		for (int slot = 0; slot < 6; slot++) {
			MockLoader fl;
			AwqGptqHipState again = st;
			fl.fail_at = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(empty(again));
		}
		ops.reset(&st, nullptr);
		CHECK(empty(st));
	}
}

} /* namespace cinder::hip_mock_test */
