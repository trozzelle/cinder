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

void test_hip_exl3_registry_part2(WmmaRegistryRig &rig)
{
	auto &cap = rig.cap;
	auto &lc = rig.lc;
	auto &reg = rig.reg;
	const uint64_t dummy_p = rig.dummy_p;
	auto with_path = [&](MatmulPath p) { return rig.with_path(p); };
	(void)dummy_p;

	/* 7. Token-grouped WMMA MoE: gx = ceil(d_ff / 128) or ceil(d_model / 128), gy = max_tiles */
	{
		const uint32_t d_model = 256u, d_ff = 256u, max_tiles = 7u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u),
			    *const out = wmma_ptr(0x9000u);
		const Exl3Shape sg = {4u, Exl3Codebook::Inst3, PlaneDtype::F16, PlaneDtype::F16};
		const Exl3Shape su = {7u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::F32};
		const Exl3Shape sd = {8u, Exl3Codebook::Mcg, PlaneDtype::F32, PlaneDtype::BF16};
		const HipExpertWeight g = exl3_test_expert(sg, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = exl3_test_expert(su, d_model, d_ff, 4u, 0x3000u, true);
		const HipExpertWeight d = exl3_test_expert(sd, d_ff, d_model, 4u, 0x4000u);

		auto gu_args = [&](const HipExpertWeight &ge, const HipExpertWeight &ue, bool fused,
		                   uint32_t dff) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0x5000u};
			exl3_append_planes(a, ge);
			exl3_append_planes(a, ue);
			for (uint64_t v : std::initializer_list<uint64_t>{
				     0x6000u, 0x7000u, 0x8000u, d_model, dff, fused ? 1u : 0u})
				a.push_back(v);
			exl3_append(a, exl3_words(ge));
			exl3_append(a, exl3_words(ue));
			exl3_append_strides(a, ge);
			exl3_append_strides(a, ue);
			return a;
		};
		auto dn_args = [&](const HipExpertWeight &de,
		                   uint32_t dm) -> std::vector<uint64_t> {
			std::vector<uint64_t> a = {0x8000u};
			exl3_append_planes(a, de);
			for (uint64_t v :
			     std::initializer_list<uint64_t>{0x6000u, 0x7000u, 0x9000u, d_ff, dm})
				a.push_back(v);
			exl3_append(a, exl3_words(de));
			exl3_append_strides(a, de);
			return a;
		};
		cap.sig = kSigExl3GroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", d_ff / 128u,
		                         max_tiles, 128u, gu_args(g, u, false, d_ff)));
		for (MatmulPath p : {MatmulPath::Auto, MatmulPath::Wmma}) {
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false,
			                                     tile_map, tile_cnt, act, max_tiles,
			                                     d_model, d_ff) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma",
			                         d_ff / 128u, max_tiles, 128u,
			                         gu_args(g, u, false, d_ff)));
		}
		cap.sig = kSigExl3GroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles,
		                                  d_ff, d_model) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_down_exl3_wmma", d_model / 128u,
		                         max_tiles, 128u, dn_args(d, d_model)));

		/* L3-pinned device-local VRAM atomic combine: gated strictly on is_device_local_vram */
		{
			HipMoeL3AccCtx l3{};
			l3.acc_i32 = wmma_ptr(0xB000u);
			l3.ovf_log = wmma_ptr(0xC000u);
			l3.ovf_count = wmma_ptr(0xD000u);
			l3.sorted_tok_idx = wmma_ptr(0xE000u);
			l3.sorted_weights = wmma_ptr(0xF000u);
			l3.n_tokens = 8u;
			l3.top_k = 2u;
			l3.is_device_local_vram = false;
			bool consumed = false;
			HipQuantLaunchCtx l3_lc = lc;
			l3_lc.moe_l3_acc = &l3;
			l3_lc.moe_l3_acc_consumed = &consumed;
			cap.sig = kSigExl3GroupDn;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(l3_lc, act, d, tile_map, tile_cnt, out,
			                                  max_tiles, d_ff, d_model) == 0);
			CHECK(!consumed);
			CHECK_EQ(cap.launches.size(), 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_exl3_wmma");

			l3.is_device_local_vram = true;
			consumed = false;
			cap.sig = "pppppppppppuuuuuuuuqqq";
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(l3_lc, act, d, tile_map, tile_cnt, out,
			                                  max_tiles, d_ff, d_model) == 0);
			CHECK(consumed);
			CHECK_EQ(cap.launches.size(), 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_exl3_wmma_acc_i32");
			CHECK_EQ(cap.launches[0].gx, d_model / 128u);
			CHECK_EQ(cap.launches[0].gy, max_tiles);
		}

		/* --fast-prefill swaps in the INT8-activation kernels (same ABI); without it the FP16 kernels stay */
		{
			HipQuantLaunchCtx fp_lc = lc;
			fp_lc.fast_prefill_min_tokens = kFastPrefillMinTokens;
			fp_lc.forward_tokens = kFastPrefillMinTokens;
			cap.sig = kSigExl3GroupGU;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(fp_lc, sorted_x, g, u, false, tile_map,
			                                     tile_cnt, act, max_tiles, d_model,
			                                     d_ff) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma_a8",
			                         d_ff / 128u, max_tiles, 128u,
			                         gu_args(g, u, false, d_ff)));
			cap.sig = kSigExl3GroupDn;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(fp_lc, act, d, tile_map, tile_cnt, out,
			                                  max_tiles, d_ff, d_model) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_down_exl3_wmma_a8",
			                         d_model / 128u, max_tiles, 128u,
			                         dn_args(d, d_model)));

			HipMoeL3AccCtx l3{};
			l3.acc_i32 = wmma_ptr(0xB000u);
			l3.ovf_log = wmma_ptr(0xC000u);
			l3.ovf_count = wmma_ptr(0xD000u);
			l3.sorted_tok_idx = wmma_ptr(0xE000u);
			l3.sorted_weights = wmma_ptr(0xF000u);
			l3.n_tokens = 8u;
			l3.top_k = 2u;
			l3.is_device_local_vram = true;
			bool consumed = false;
			fp_lc.moe_l3_acc = &l3;
			fp_lc.moe_l3_acc_consumed = &consumed;
			cap.sig = "pppppppppppuuuuuuuuqqq";
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(fp_lc, act, d, tile_map, tile_cnt, out,
			                                  max_tiles, d_ff, d_model) == 0);
			CHECK(consumed);
			CHECK_EQ(cap.launches.size(), 1u);
			/* the L3 accumulating down kernel has no INT8 variant: it stays on FP16 under --fast-prefill */
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_exl3_wmma_acc_i32");

			/* A verify- or decode-sized forward stays on FP16 even under --fast-prefill */
			fp_lc.forward_tokens = kFastPrefillMinTokens - 1u;
			cap.sig = kSigExl3GroupGU;
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(fp_lc, sorted_x, g, u, false, tile_map,
			                                     tile_cnt, act, max_tiles, d_model,
			                                     d_ff) == 0);
			CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma",
			                         d_ff / 128u, max_tiles, 128u,
			                         gu_args(g, u, false, d_ff)));
		}

		/* padded d_ff = 200 (N_pad = 256), then fused gate + up and a 3-block down */
		const HipExpertWeight g200 = exl3_test_expert(sg, d_model, 200u, 4u, 0x2000u);
		const HipExpertWeight u200 = exl3_test_expert(su, d_model, 200u, 4u, 0x3000u);
		cap.sig = kSigExl3GroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g200, u200, false, tile_map,
		                                     tile_cnt, act, max_tiles, d_model, 200u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", 2u, max_tiles,
		                         128u, gu_args(g200, u200, false, 200u)));
		const HipExpertWeight gf = exl3_test_expert(sg, d_model, 2u * d_ff, 4u, 0x2000u);
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_exl3_wmma", d_ff / 128u,
		                         max_tiles, 128u, gu_args(gf, gf, true, d_ff)));
		const HipExpertWeight d384 = exl3_test_expert(sd, d_ff, 384u, 4u, 0x4000u);
		cap.sig = kSigExl3GroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d384, tile_map, tile_cnt, out, max_tiles,
		                                  d_ff, 384u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_down_exl3_wmma", 3u, max_tiles, 128u,
		                         dn_args(d384, 384u)));

		/* Guards: zero tiles, null buffers, Scalar / Mpp, fused alignment, shape mismatch, mixed formats */
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, 0u, d_model, d_ff) == 0);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, 0u, d_ff,
		                                  d_model) == 0);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_moe_grouped_gate_up(lc, nullptr, g, u, false, tile_map, tile_cnt,
		                                     act, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, nullptr, tile_cnt,
		                                     act, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, nullptr,
		                                     act, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     nullptr, 2u, d_model, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, nullptr, d, tile_map, tile_cnt, out, 2u, d_ff,
		                                  d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, nullptr, tile_cnt, out, 2u, d_ff,
		                                  d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, nullptr, out, 2u, d_ff,
		                                  d_model) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, nullptr, 2u, d_ff,
		                                  d_model) == -EINVAL);
		for (MatmulPath p : {MatmulPath::Scalar, MatmulPath::Mpp}) {
			CHECK(reg.launch_moe_grouped_gate_up(with_path(p), sorted_x, g, u, false,
			                                     tile_map, tile_cnt, act, 2u, d_model,
			                                     d_ff) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(with_path(p), act, d, tile_map, tile_cnt,
			                                  out, 2u, d_ff, d_model) == -ENOTSUP);
		}
		const HipExpertWeight gf192 = exl3_test_expert(sg, d_model, 384u, 4u, 0x2000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf192, gf192, true, tile_map,
		                                     tile_cnt, act, 2u, d_model, 192u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, 2u, 128u, d_ff) == -EINVAL);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, 2u, d_model, 128u) == -EINVAL);
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, 2u, 128u,
		                                  d_model) == -EINVAL);
		const HipExpertWeight ggml_up =
			wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, ggml_up, false, tile_map,
		                                     tile_cnt, act, 2u, d_model, d_ff) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 8. Per-layer grouped-MoE veto: exact gate / up / down compatibility, decided before any row is sorted */
	{
		const uint32_t d_model = 256u, d_ff = 128u;
		const Exl3Shape sg = {4u, Exl3Codebook::Mcg, PlaneDtype::F16, PlaneDtype::F16};
		const Exl3Shape su = {6u, Exl3Codebook::Mul1, PlaneDtype::BF16, PlaneDtype::BF16};
		const Exl3Shape sd = {3u, Exl3Codebook::Mul1, PlaneDtype::F32, PlaneDtype::F32};
		const HipExpertWeight g = exl3_test_expert(sg, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = exl3_test_expert(su, d_model, d_ff, 4u, 0x3000u, true);
		const HipExpertWeight d = exl3_test_expert(sd, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf = exl3_test_expert(sg, d_model, 2u * d_ff, 4u, 0x2000u);
		CHECK(reg.supports_grouped_moe_layer(
			g, u, false, d)); /* gate / up / down may differ in width and codebook */
		CHECK(reg.supports_grouped_moe_layer(gf, gf, true, d));

		/* fused: the up half starts at row d_ff, which must be a multiple of 128 */
		const HipExpertWeight gf192 = exl3_test_expert(sg, d_model, 384u, 4u, 0x2000u);
		const HipExpertWeight d192 = exl3_test_expert(sd, 192u, d_model, 4u, 0x4000u);
		CHECK(!reg.supports_grouped_moe_layer(gf192, gf192, true, d192));
		CHECK(!reg.supports_grouped_moe_layer(
			exl3_test_expert(sg, d_model, 200u, 4u, 0x2000u),
			exl3_test_expert(su, d_model, 200u, 4u, 0x3000u), false,
			exl3_test_expert(sd, 200u, d_model, 4u,
		                         0x4000u))); /* down K = 200 is no multiple of 128 */

		/* shape relations between gate / up / down */
		CHECK(!reg.supports_grouped_moe_layer(
			g, exl3_test_expert(su, d_model, 2u * d_ff, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, exl3_test_expert(su, 128u, d_ff, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, u, false, exl3_test_expert(sd, 256u, d_model, 4u, 0x4000u)));
		CHECK(!reg.supports_grouped_moe_layer(
			g, u, false, exl3_test_expert(sd, d_ff, 128u, 4u, 0x4000u)));
		/* invalid planes / buffers */
		HipExpertWeight dnull = d;
		dnull.bufs[1] = nullptr;
		CHECK(!reg.supports_grouped_moe_layer(g, u, false, dnull));
		HipExpertWeight gflags = g;
		gflags.format_flags |= kExl3FlagHalfBit; /* even width with the half bit */
		CHECK(!reg.supports_grouped_moe_layer(gflags, u, false, d));
		HipExpertWeight ustride = u;
		ustride.expert_stride[2] = 0u;
		CHECK(!reg.supports_grouped_moe_layer(g, ustride, false, d));
		/* mixed formats never group */
		const HipExpertWeight ggml_gate =
			wmma_ggml_expert(GgmlType::Q4_0, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight ggml_down =
			wmma_ggml_expert(GgmlType::Q4_0, d_ff, d_model, 4u, 0x4000u);
		CHECK(!reg.supports_grouped_moe_layer(ggml_gate, u, false, d));
		CHECK(!reg.supports_grouped_moe_layer(g, ggml_gate, false, d));
		CHECK(!reg.supports_grouped_moe_layer(g, u, false, ggml_down));
		/* a registry without loaded kernels accepts no layer */
		HipQuantRegistry fresh;
		CHECK(!fresh.supports_grouped_moe_layer(g, u, false, d));
	}

	test_hip_exl3_registry_part3(rig);
}

} /* namespace cinder::hip_mock_test */
