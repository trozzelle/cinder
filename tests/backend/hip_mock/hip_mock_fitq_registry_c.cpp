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
#include "backend/hip_mock/hip_mock_fitq_helpers.h"

namespace cinder::hip_mock_test
{

void test_hip_fitq_registry_part3(FitqRegistryRig &rig)
{
	static const char *const kFitqSymbols[17] = {
		"fitq_rotate_in",
		"fitq_rotate_out",
		"embed_lookup_fitq_int8row",
		"embed_lookup_fitq_packedrow",
		"matmul_fitq_gemv",
		"matmul_fitq_wmma",
		"fitq_rotate_in_moe",
		"moe_gate_up_gemv_fitq",
		"moe_gate_up_swiglu_fitq",
		"moe_down_gemv_fitq",
		"moe_down_weighted_reduce_fitq",
		"fitq_rotate_in_grouped",
		"moe_grouped_gate_up_fitq_wmma",
		"moe_grouped_gate_up_swiglu_epilogue_fitq",
		"moe_grouped_down_fitq_wmma",
		"fitq_rotate_out_grouped",
		"moe_grouped_down_fitq_wmma_acc_i32",
	};
	static const char *const kFitqA8Symbols[3] = {
		"matmul_fitq_wmma_a8",
		"moe_grouped_gate_up_fitq_wmma_a8",
		"moe_grouped_down_fitq_wmma_a8",
	};
	auto &dev_ctx = rig.dev_ctx;
	auto &dev_ops = rig.dev_ops;
	auto &cap = rig.cap;
	auto &reg = rig.reg;
	auto &loader = rig.loader;
	auto &lc = rig.lc;
	constexpr auto mock_get_fn = fitq_mock_get_fn;
	constexpr auto fake_alloc_upload = fitq_fake_alloc_upload;
	constexpr auto fake_alloc_dev = fitq_fake_alloc_dev;
	constexpr auto fake_free_dev = fitq_fake_free_dev;
	constexpr auto fptr = fitq_fptr;
	constexpr auto uptr = fitq_uptr;
	constexpr auto f32_bits = fitq_f32_bits;
	using MockLoader = FitqMockLoader;
	using FakeDevCtx = FitqFakeDevCtx;
	(void)kFitqSymbols;
	(void)kFitqA8Symbols;
	(void)f32_bits;
	(void)uptr;

	/* 6. MoE Gate+Up & Down (uniform unrotated, uniform rotated fused & separate, mixed-expert) */
	{
		/* 6a. Uniform unrotated (rot_in=1): 0 extra rotation launches */
		HipExpertWeight eg = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4, 0u,
		                                   0u, false, false, false, 4u);
		HipExpertWeight empty_up{};
		empty_up.format = WeightFormat::Unknown;

		HipExpertWeight eg_fused = make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::T4,
		                                         0u, 0u, false, false, false, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_fused, empty_up, true,
		                             fptr(0x60000u), fptr(0x70000u), 2u, 128u, 128u, 2u, 0u,
		                             4u) == 0);
		CHECK(cap.launches.size() == 2u);
		CHECK_EQ_STR(cap.launches[0].name, "moe_gate_up_gemv_fitq");
		CHECK(cap.launches[0].gx == 16u && cap.launches[0].gy == 4u &&
		      cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[18] == 1u); /* fused_gate_up = 1 */
		CHECK(cap.launches[0].args[28] == 1u); /* x_is_per_token = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_gate_up_swiglu_fitq");
		CHECK(cap.launches[1].gx == 1u && cap.launches[1].gy == 4u &&
		      cap.launches[1].bx == 32u);
		CHECK(cap.launches[1].args[17] == 1u); /* fused_gate_up = 1 */

		HipExpertWeight ed = make_fitq_exp(128u, 128u, FitqKind::Plain8, FitqCode::None, 0u,
		                                   0u, false, false, false, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, fptr(0x70000u), ed, fptr(0x60000u), fptr(0x80000u),
		                          fptr(0x90000u), 2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 2u);
		CHECK_EQ_STR(cap.launches[0].name, "moe_down_gemv_fitq");
		CHECK(cap.launches[0].gx == 8u && cap.launches[0].gy == 4u &&
		      cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[18] == 1u); /* act_is_global_tk = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_down_weighted_reduce_fitq");
		CHECK(cap.launches[1].gx == 1u && cap.launches[1].gy == 2u &&
		      cap.launches[1].bx == 32u);

		/* 6a2. Small-K high-grid MoE down (K=512 <= 512, gx=128, gy=8 -> 1024 >= 256): adaptive 1-wave (bx=32) */
		{
			HipExpertWeight ed_hi =
				make_fitq_exp(512u, 2048u, FitqKind::Packed, FitqCode::T4, 0u, 0u,
			                      false, false, false, 8u);
			cap.launches.clear();
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), ed_hi, fptr(0x60000u),
			                          fptr(0x80000u), fptr(0x90000u), 1u, 2048u, 512u,
			                          8u, 0u, 8u) == 0);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_down_gemv_fitq");
			CHECK(cap.launches[0].gx == 128u && cap.launches[0].gy == 8u &&
			      cap.launches[0].bx == 32u);
		}
		/* 6b. Uniform rotated fused (rot_in=64, rot_out=32): rotate_in_moe -> gemv -> swiglu epilogue */
		HipExpertWeight eg_rot = make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::T4,
		                                       6u, 5u, true, true, false, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
		                             fptr(0x60000u), fptr(0x70000u), 2u, 128u, 128u, 2u, 0u,
		                             4u) == 0);
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].gy == 4u &&
		      cap.launches[0].bx == 32u);
		CHECK(cap.launches[0].args[14] == 0u); /* is_mixed = 0 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_gate_up_gemv_fitq");
		CHECK(cap.launches[1].args[27] == 0u); /* up_x_elem_offset = 0 (shared) */
		CHECK(cap.launches[1].args[28] == 0u); /* x_is_per_token = 0 */
		CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_swiglu_fitq");
		CHECK(cap.launches[2].args[17] == 1u); /* fused = 1 */

		/* 6c. Separate rotated gate & up with distinct sign_in -> 2 rotate_in_moe + gemv + swiglu */
		HipExpertWeight g_sep = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4,
		                                      6u, 0u, true, false, false, 4u);
		HipExpertWeight u_sep = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T5,
		                                      7u, 0u, true, false, false, 4u);
		u_sep.bufs[2] = fptr(0x7500u); /* different sign_in plane */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), g_sep, u_sep, false,
		                             fptr(0x60000u), fptr(0x70000u), 2u, 128u, 128u, 2u, 0u,
		                             4u) == 0);
		CHECK(cap.launches.size() == 4u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].args[16] == 0u);
		CHECK_EQ_STR(cap.launches[1].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[1].args[16] == 2u * 2u * 128u); /* up_x_elem_offset */
		CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_gemv_fitq");
		CHECK(cap.launches[2].args[18] == 0u); /* fused = 0 */
		CHECK(cap.launches[2].args[27] == 2u * 2u * 128u);
		CHECK_EQ_STR(cap.launches[3].name, "moe_gate_up_swiglu_fitq");
		CHECK(cap.launches[3].args[17] == 0u); /* fused = 0 */

		/* 6c2. Separate rotated gate & up SHARING sign_in (share_rot == true -> 1 rotate launch, up_off == 0) */
		{
			HipExpertWeight u_shared =
				g_sep; /* identical rot_in, bufs[si], expert_stride[si] */
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), g_sep, u_shared, false,
			                             fptr(0x60000u), fptr(0x70000u), 2u, 128u, 128u,
			                             2u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
			CHECK_EQ_STR(cap.launches[1].name, "moe_gate_up_gemv_fitq");
			CHECK(cap.launches[1].args[27] == 0u); /* shared rotated scratch */
			CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_swiglu_fitq");
		}

		/* 6d. Mixed-expert MoE gate+up & down (rotated + unrotated zero-rotate fast path) */
		HipExpertWeight mx_g = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None,
		                                     0u, 0u, true, true, true, 4u);
		HipExpertWeight mx_u = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None,
		                                     0u, 0u, true, true, true, 4u);
		mx_u.bufs[2] = fptr(0x7900u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_g, mx_u, false, fptr(0x60000u),
		                             fptr(0x70000u), 2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 4u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].gx == 1u &&
		      cap.launches[0].args[14] == 1u); /* is_mixed = 1, grid_x = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[1].gx == 1u && cap.launches[1].args[14] == 1u);
		CHECK_EQ_STR(cap.launches[2].name, "moe_gate_up_gemv_fitq");
		CHECK_EQ_STR(cap.launches[3].name, "moe_gate_up_swiglu_fitq");

		HipExpertWeight mx_d = make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None,
		                                     0u, 0u, true, false, true, 4u);
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u), fptr(0x80000u),
		                          fptr(0x90000u), 2u, 128u, 128u, 2u, 0u, 4u) == 0);
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_moe");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].args[14] == 1u); /* is_mixed */
		CHECK(cap.launches[0].args[15] == 1u); /* input_is_per_slot = 1 */
		CHECK_EQ_STR(cap.launches[1].name, "moe_down_gemv_fitq");
		CHECK(cap.launches[1].args[18] == 0u); /* act_is_global_tk = 0 */
		CHECK_EQ_STR(cap.launches[2].name, "moe_down_weighted_reduce_fitq");

		/* Unrotated mixed-expert (has_si == false) bypasses fitq_rotate_in_moe;
		 * mixed-expert K=640 (max_mixed_rot_in=128 -> shared=0) vs K=5120 (max_mixed_rot_in=1024 -> shared=4096). */
		{
			HipExpertWeight mx_k640 =
				make_fitq_exp(640u, 256u, FitqKind::Packed, FitqCode::None, 0u, 0u,
			                      true, false, true, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_k640, empty_up, true,
			                             fptr(0x60000u), fptr(0x70000u), 1u, 640u, 128u,
			                             2u, 0u, 4u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_moe" &&
			      cap.launches[0].shared == 0u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(
				      lc, fptr(0x50000u), mx_k640, empty_up, true, fptr(0x60000u),
				      fptr(0x61000u), fptr(0x70000u), 2u, 640u, 128u, 16u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" &&
			      cap.launches[0].shared == 0u);

			HipExpertWeight mx_k5120 =
				make_fitq_exp(5120u, 256u, FitqKind::Packed, FitqCode::None, 0u, 0u,
			                      true, false, true, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_k5120, empty_up, true,
			                             fptr(0x60000u), fptr(0x70000u), 1u, 5120u,
			                             128u, 2u, 0u, 4u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_moe" &&
			      cap.launches[0].shared == 1024u * 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(
				      lc, fptr(0x50000u), mx_k5120, empty_up, true, fptr(0x60000u),
				      fptr(0x61000u), fptr(0x70000u), 2u, 5120u, 128u, 16u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" &&
			      cap.launches[0].shared == 1024u * 4u);
		}
		{
			HipExpertWeight mx_unrot_gu =
				make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::None, 0u, 0u,
			                      false, true, true, 4u);
			HipExpertWeight mx_unrot_dn =
				make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::None, 0u, 0u,
			                      false, true, true, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), mx_unrot_gu, empty_up,
			                             true, fptr(0x60000u), fptr(0x70000u), 2u, 128u,
			                             128u, 2u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 2u &&
			      cap.launches[0].name == "moe_gate_up_gemv_fitq" &&
			      cap.launches[0].args[28] == 1u && /* x_is_per_token = 1 */
			      cap.launches[1].name == "moe_gate_up_swiglu_fitq");

			cap.launches.clear();
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_unrot_dn, fptr(0x60000u),
			                          fptr(0x80000u), fptr(0x90000u), 2u, 128u, 128u,
			                          2u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 2u &&
			      cap.launches[0].name == "moe_down_gemv_fitq" &&
			      cap.launches[0].args[18] == 1u && /* act_is_global_tk = 1 */
			      cap.launches[1].name == "moe_down_weighted_reduce_fitq");
		}

		/* 6e. MoE token chunking over fixed 16 MiB scratch + top_k==0 & invalid exp_start/exp_end */
		{
			/* K=4096, R=128, top_k=8, fused (halves=1) => per_tok = 128 KiB rot + 8 KiB raw = 136 KiB
			 * => chunk_cap = (16 MiB - 256 B) / 136 KiB = 120; 160 tokens => 2 chunks x 3 kernels = 6 launches */
			HipExpertWeight eg_big =
				make_fitq_exp(4096u, 256u, FitqKind::Packed, FitqCode::T4, 6u, 5u,
			                      true, true, false, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_big, empty_up, true,
			                             fptr(0x60000u), fptr(0x70000u), 160u, 4096u,
			                             128u, 8u, 0u, 4u) == 0);
			CHECK(cap.launches.size() ==
			      6u); /* 2 chunks x (rotate_in_moe + gemv + swiglu) */
			CHECK(cap.launches[0].args[7] == 120u &&
			      cap.launches[0].args[10] == 0u); /* chunk=120, tok_off=0 */
			CHECK(cap.launches[3].args[7] == 40u &&
			      cap.launches[3].args[10] == 120u); /* chunk=40, tok_off=120 */

			/* top_k == 0 or exp_start == exp_end on down zeros directly without scratch; bad exp range => -EINVAL */
			cap.launches.clear();
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
			                             fptr(0x60000u), fptr(0x70000u), 2u, 128u, 128u,
			                             0u, 0u, 4u) == 0);
			CHECK(cap.launches.empty());
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                          fptr(0x80000u), fptr(0x90000u), 2u, 128u, 128u,
			                          0u, 0u, 4u) == 0);
			CHECK(cap.launches.size() == 1u &&
			      cap.launches[0].name == "moe_down_weighted_reduce_fitq");
			cap.launches.clear();
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                          fptr(0x80000u), fptr(0x90000u), 2u, 128u, 128u,
			                          2u, 2u, 2u) == 0);
			CHECK(cap.launches.size() == 1u &&
			      cap.launches[0].name == "moe_down_weighted_reduce_fitq");
			/* Verify exp_start == exp_end succeeds even without scratch allocation */
			{
				const HipQuantOps &ops = hip_fitq_quant_ops();
				FitqHipState ns{};
				MockLoader nl;
				CHECK(ops.load_functions(&ns, &nl, mock_get_fn, nullptr) == 0);
				cap.launches.clear();
				CHECK(ops.launch_moe_down(&ns, lc, fptr(0x70000u), mx_d,
				                          fptr(0x60000u), fptr(0x80000u),
				                          fptr(0x90000u), 2u, 128u, 128u, 2u, 2u,
				                          2u) == 0);
				CHECK(cap.launches.size() == 1u);
				ops.reset(&ns, nullptr);
			}
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
			                             fptr(0x60000u), fptr(0x70000u), 2u, 128u, 128u,
			                             2u, 5u, 4u) == -EINVAL);
			CHECK(reg.launch_moe_gate_up(lc, fptr(0x50000u), eg_rot, empty_up, true,
			                             fptr(0x60000u), fptr(0x70000u), 2u, 128u, 128u,
			                             2u, 0u, 5u) == -EINVAL);
			CHECK(reg.launch_moe_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                          fptr(0x80000u), fptr(0x90000u), 2u, 128u, 128u,
			                          2u, 0u, 5u) == -EINVAL);
		}

		/* 6f. Token-grouped MoE prefill (WMMA): supports_grouped_moe_layer, uniform + mixed dispatch,
		 * fused seam-crossing (R % 256 != 0) & scratch-exceeded -ENOTSUP fallback */
		CHECK(reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d, 64u));
		CHECK(reg.supports_grouped_moe_layer(mx_g, mx_u, false, mx_d, 64u));
		/* Oversized max_sorted_rows vetoed up front by supports_grouped_moe_layer (both gate_up and down scratch) */
		CHECK(!reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d, 65536u));
		CHECK(!reg.supports_grouped_moe_layer(eg, eg, false, mx_d, 65536u));
		/* Separate unrotated gate/up + unrotated down needs zero scratch -> supported even with no scratch */
		{
			const HipQuantOps &ops = hip_fitq_quant_ops();
			FitqHipState ns{};
			MockLoader nl;
			CHECK(ops.load_functions(&ns, &nl, mock_get_fn, nullptr) == 0);
			CHECK(ops.supports_grouped_moe_layer(&ns, eg, eg, false, ed, 64u));
			CHECK(!ops.supports_grouped_moe_layer(&ns, eg_rot, empty_up, true, ed,
			                                      64u));
			ops.reset(&ns, nullptr);
		}
		{
			HipExpertWeight eg_seam =
				make_fitq_exp(128u, 96u, FitqKind::Packed, FitqCode::T4, 6u, 5u,
			                      true, true, false, 4u);
			HipExpertWeight ed_seam =
				make_fitq_exp(48u, 128u, FitqKind::Packed, FitqCode::T4, 4u, 5u,
			                      true, true, false, 4u);
			CHECK(!reg.supports_grouped_moe_layer(eg_seam, empty_up, true, ed_seam,
			                                      64u));
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_seam, empty_up,
			                                     true, fptr(0x60000u), fptr(0x61000u),
			                                     fptr(0x70000u), 4u, 128u, 48u,
			                                     64u) == -ENOTSUP);

			/* Uniform fused rotated grouped gate_up: rotate_in_grouped (gx=min(max_rows,64)) -> wmma -> swiglu epilogue */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(
				      lc, fptr(0x50000u), eg_rot, empty_up, true, fptr(0x60000u),
				      fptr(0x61000u), fptr(0x70000u), 4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[0].gx == 64u && cap.launches[0].gy == 4u &&
			      cap.launches[0].bx == 32u);
			CHECK(cap.launches[1].gx == 2u && cap.launches[1].gy == 4u &&
			      cap.launches[1].bx == 128u);
			CHECK_EQ_STR(cap.launches[2].name,
			             "moe_grouped_gate_up_swiglu_epilogue_fitq");
			CHECK(cap.launches[2].gx == 1u && cap.launches[2].gy == 4u &&
			      cap.launches[2].bx == 128u);

			/* Small max_sorted_rows=4 -> rot_gx=4 (not oversized); large max_sorted_rows=200 -> rot_gx capped at 64 */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(
				      lc, fptr(0x50000u), eg_rot, empty_up, true, fptr(0x60000u),
				      fptr(0x61000u), fptr(0x70000u), 2u, 128u, 128u, 4u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" &&
			      cap.launches[0].gx == 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(
				      lc, fptr(0x50000u), eg_rot, empty_up, true, fptr(0x60000u),
				      fptr(0x61000u), fptr(0x70000u), 8u, 128u, 128u, 200u) == 0);
			CHECK(cap.launches[0].name == "fitq_rotate_in_grouped" &&
			      cap.launches[0].gx == 64u);

			/* Unrotated uniform grouped gate_up: fused SwiGLU skips rotate_in_grouped & epilogue */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(
				      lc, fptr(0x50000u), eg, eg, false, fptr(0x60000u),
				      fptr(0x61000u), fptr(0x70000u), 4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_gate_up_fitq_wmma");

			/* Rotated-in / unrotated-out uniform fused grouped gate_up: rotate_in_grouped -> fused WMMA SwiGLU */
			HipExpertWeight eg_rin_only =
				make_fitq_exp(128u, 256u, FitqKind::Packed, FitqCode::T4, 6u, 0u,
			                      true, false, false, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rin_only,
			                                     empty_up, true, fptr(0x60000u),
			                                     fptr(0x61000u), fptr(0x70000u), 4u,
			                                     128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_gate_up_fitq_wmma");

			/* Mixed rotated grouped down: rotate_in_grouped -> wmma -> rotate_out_grouped */
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                                  fptr(0x61000u), fptr(0x80000u), 4u, 128u,
			                                  128u, 64u) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[0].gx == 64u);
			CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_down_fitq_wmma");
			CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out_grouped");

			/* Separate gate/up with distinct rot_in (!share_rot): two rotate_in_grouped passes + non-zero up_off */
			HipExpertWeight eg_rot1 =
				make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4, 6u, 5u,
			                      true, true, false, 4u);
			HipExpertWeight eu_rot2 =
				make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T5, 5u, 4u,
			                      true, true, false, 4u);
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(
				      lc, fptr(0x50000u), eg_rot1, eu_rot2, false, fptr(0x60000u),
				      fptr(0x61000u), fptr(0x70000u), 4u, 128u, 128u, 64u) == 0);
			CHECK(cap.launches.size() == 4u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[0].args[11] == 0u); /* gate out_elem_offset == 0 */
			CHECK_EQ_STR(cap.launches[1].name, "fitq_rotate_in_grouped");
			CHECK(cap.launches[1].args[11] ==
			      64u * 128u); /* up out_elem_offset == max_rows * K */
			CHECK_EQ_STR(cap.launches[2].name, "moe_grouped_gate_up_fitq_wmma");
			CHECK(cap.launches[2].args[24] ==
			      64u * 128u); /* up_x_elem_offset == max_rows * K */
			CHECK_EQ_STR(cap.launches[3].name,
			             "moe_grouped_gate_up_swiglu_epilogue_fitq");

			/* Scalar and Mpp paths return -ENOTSUP for grouped WMMA */
			for (MatmulPath bad_path : {MatmulPath::Scalar, MatmulPath::Mpp}) {
				HipQuantLaunchCtx lc_bad = lc;
				lc_bad.matmul_path = bad_path;
				CHECK(reg.launch_moe_grouped_gate_up(
					      lc_bad, fptr(0x50000u), eg_rot, empty_up, true,
					      fptr(0x60000u), fptr(0x61000u), fptr(0x70000u), 4u,
					      128u, 128u, 64u) == -ENOTSUP);
				CHECK(reg.launch_moe_grouped_down(lc_bad, fptr(0x70000u), mx_d,
				                                  fptr(0x60000u), fptr(0x61000u),
				                                  fptr(0x80000u), 4u, 128u, 128u,
				                                  64u) == -ENOTSUP);
			}

			/* Oversized sorted rows exceeding 16 MiB fixed scratch returns -ENOTSUP (per-token fallback) */
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up,
			                                     true, fptr(0x60000u), fptr(0x61000u),
			                                     fptr(0x70000u), 1024u, 128u, 128u,
			                                     65536u) == -ENOTSUP);
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                                  fptr(0x61000u), fptr(0x80000u), 1024u,
			                                  128u, 128u, 65536u) == -ENOTSUP);

			/*
			 * Row bound handed to the scheduler (HipQuantRegistry::max_grouped_moe_rows). eg_rot is fused and
			 * rotated in and out, so SwiGLU cannot fuse: per sorted row one rotated copy plus the raw up
			 * projection, 128 * 4 B each, inside the 16 MiB scratch less its 255 B alignment reserve. mx_d's
			 * rotated down input needs 128 * 4 B per row. The launches take the bound as their explicit
			 * max_sorted_rows and the per-layer veto accepts every row count up to it.
			 */
			constexpr uint32_t kUsableScratch = 16u * 1024u * 1024u - 255u;
			const uint32_t gu_bound =
				reg.max_grouped_moe_rows(eg_rot, empty_up, true, mx_d, 128u, 128u);
			CHECK(gu_bound == kUsableScratch / (2u * 128u * 4u)); /* 16383 */
			CHECK(reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d,
			                                     gu_bound));
			CHECK(!reg.supports_grouped_moe_layer(eg_rot, empty_up, true, mx_d,
			                                      2u * gu_bound));
			cap.launches.clear();
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up,
			                                     true, fptr(0x60000u), fptr(0x61000u),
			                                     fptr(0x70000u), 4u, 128u, 128u,
			                                     gu_bound) == 0);
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                                  fptr(0x61000u), fptr(0x80000u), 4u, 128u,
			                                  128u, gu_bound) == 0);
			CHECK(cap.launches.size() ==
			      6u); /* rotate + wmma + epilogue, then rotate + wmma + rotate_out */
			CHECK(reg.launch_moe_grouped_gate_up(lc, fptr(0x50000u), eg_rot, empty_up,
			                                     true, fptr(0x60000u), fptr(0x61000u),
			                                     fptr(0x70000u), 4u, 128u, 128u,
			                                     2u * gu_bound) == -ENOTSUP);

			/* Only the down input rotates here, so the down side sets the bound. */
			const uint32_t dn_bound =
				reg.max_grouped_moe_rows(eg, eg, false, mx_d, 128u, 128u);
			CHECK(dn_bound == kUsableScratch / (128u * 4u)); /* 32767 */
			CHECK(reg.supports_grouped_moe_layer(eg, eg, false, mx_d, dn_bound));
			CHECK(!reg.supports_grouped_moe_layer(eg, eg, false, mx_d, 2u * dn_bound));
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                                  fptr(0x61000u), fptr(0x80000u), 4u, 128u,
			                                  128u, dn_bound) == 0);
			CHECK(reg.launch_moe_grouped_down(lc, fptr(0x70000u), mx_d, fptr(0x60000u),
			                                  fptr(0x61000u), fptr(0x80000u), 4u, 128u,
			                                  128u, 2u * dn_bound) == -ENOTSUP);

			/* Nothing rotates through scratch and SwiGLU fuses into the GEMM epilogue: unbounded */
			CHECK(reg.max_grouped_moe_rows(eg, eg, false, ed, 128u, 128u) == 0u);
			/* A layer the grouped path vetoes (fused R % 128 != 0) has no bound to report */
			CHECK(reg.max_grouped_moe_rows(eg_seam, empty_up, true, mx_d, 128u, 48u) ==
			      0u);
		}
		CHECK(reg.supports_grouped_moe_layer(eg, eg, false, ed, 64u));

		/*
		 * 6g. L3-pinned deterministic combine offered through HipQuantLaunchCtx::moe_l3_acc (the backend does so for
		 * M <= 32 on device-local VRAM slabs). A FITQ down weight takes it only when nothing rotates its output; the
		 * accumulating kernel writes straight into the slabs (sorted_out is not an argument) and the handler reports
		 * consumption only after a successful launch. Every other case keeps the sorted_out launch sequence.
		 */
		{
			HipMoeL3AccCtx l3{};
			l3.acc_i32 = fptr(0xA0000u);
			l3.ovf_log = fptr(0xA1000u);
			l3.ovf_count = fptr(0xA2000u);
			l3.sorted_tok_idx = fptr(0xA3000u);
			l3.sorted_weights = fptr(0xA4000u);
			l3.n_tokens = 4u;
			l3.top_k = 2u;
			l3.is_device_local_vram = true;

			bool consumed = false;
			HipQuantLaunchCtx lc_l3 = lc;
			lc_l3.moe_l3_acc_consumed = &consumed;
			auto grouped_down = [&](const HipExpertWeight &d,
			                        const HipMoeL3AccCtx *ctx) -> int {
				consumed = false;
				lc_l3.moe_l3_acc = ctx;
				cap.launches.clear();
				return reg.launch_moe_grouped_down(
					lc_l3, fptr(0x70000u), d, fptr(0x60000u), fptr(0x61000u),
					fptr(0x80000u), 4u, 128u, 128u, 64u);
			};

			/* No context offered: the ordinary launch */
			CHECK(grouped_down(eg, nullptr) == 0);
			CHECK(!consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");

			/* Not attested as device-local VRAM (host-mapped memory would need PCIe atomics): never taken */
			l3.is_device_local_vram = false;
			CHECK(grouped_down(eg, &l3) == 0);
			CHECK(!consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");
			l3.is_device_local_vram = true;

			/* Unrotated output on device-local VRAM: one accumulating launch. Packed has a centre, Plain8 has none
			 * (the kernel then gets a_sum == nullptr). */
			for (const HipExpertWeight *d : {&eg, &ed}) {
				CHECK(grouped_down(*d, &l3) == 0);
				CHECK(consumed);
				CHECK(cap.launches.size() == 1u);
				const FitqLaunchRec &rec = cap.launches[0];
				CHECK_EQ_STR(rec.name, "moe_grouped_down_fitq_wmma_acc_i32");
				CHECK(rec.gx == 2u && rec.gy == 4u && rec.gz == 1u &&
				      rec.bx == 128u);
				CHECK(rec.args.size() == 19u);
				CHECK(rec.args[0] ==
				      uptr(0x70000u)); /* act_rot: sorted_act itself, nothing rotates in */
				CHECK(rec.args[3] == uptr(0x60000u) &&
				      rec.args[4] == uptr(0x61000u)); /* tile_map, tile_count */
				CHECK(rec.args[5] == uptr(0xA3000u) &&
				      rec.args[6] == uptr(0xA4000u)); /* sorted_tok_idx, weights */
				CHECK(rec.args[7] == uptr(0xA0000u) &&
				      rec.args[8] == uptr(0xA1000u) &&
				      rec.args[9] ==
				              uptr(0xA2000u)); /* acc_i32, ovf_log, ovf_count */
				CHECK(rec.args[12] == 128u && rec.args[13] == 128u &&
				      rec.args[14] == 2u); /* K, R, top_k */
				for (uint64_t a : rec.args)
					CHECK(a !=
					      uptr(0x80000u)); /* sorted_out is never an argument */
			}

			/* Rotated input, unrotated output: the rotated scratch feeds the accumulating kernel */
			CHECK(grouped_down(g_sep, &l3) == 0);
			CHECK(consumed);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
			CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_down_fitq_wmma_acc_i32");
			CHECK(cap.launches[1].args[0] == cap.launches[0].args[5] &&
			      cap.launches[1].args[0] != uptr(0x70000u));

			/* A rotated output (mixed experts, or a uniform rot_out > 1) still needs sorted_out + rotate_out */
			HipExpertWeight dn_rot =
				make_fitq_exp(128u, 128u, FitqKind::Packed, FitqCode::T4, 6u, 5u,
			                      true, true, false, 4u);
			for (const HipExpertWeight *d : {&mx_d, &dn_rot}) {
				CHECK(grouped_down(*d, &l3) == 0);
				CHECK(!consumed);
				CHECK(cap.launches.size() == 3u);
				CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in_grouped");
				CHECK_EQ_STR(cap.launches[1].name, "moe_grouped_down_fitq_wmma");
				CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out_grouped");
			}

			/* A missing buffer or top_k == 0 keeps the ordinary launch: the kernel would dereference it */
			for (int field = 0; field < 6; field++) {
				HipMoeL3AccCtx bad = l3;
				switch (field) {
				case 0:
					bad.acc_i32 = nullptr;
					break;
				case 1:
					bad.ovf_log = nullptr;
					break;
				case 2:
					bad.ovf_count = nullptr;
					break;
				case 3:
					bad.sorted_tok_idx = nullptr;
					break;
				case 4:
					bad.sorted_weights = nullptr;
					break;
				default:
					bad.top_k = 0u;
					break;
				}
				CHECK(grouped_down(eg, &bad) == 0);
				CHECK(!consumed);
				CHECK(cap.launches.size() == 1u);
				CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");
			}

			/* A failed accumulating launch is not consumption: the caller must not combine untouched slabs */
			cap.fail_name = "moe_grouped_down_fitq_wmma_acc_i32";
			CHECK(grouped_down(eg, &l3) == -EIO);
			CHECK(!consumed);
			CHECK(cap.launches.empty());
			cap.fail_name.clear();

			/* --fast-prefill selects the INT8-activation kernels for prompt-sized forwards only; the default stays on FP16 */
			lc_l3.fast_prefill_min_tokens = kFastPrefillMinTokens;
			lc_l3.forward_tokens = kFastPrefillMinTokens - 1u;
			CHECK(grouped_down(eg, &l3) == 0);
			CHECK(consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma_acc_i32");
			CHECK(grouped_down(eg, nullptr) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma");
			lc_l3.forward_tokens = kFastPrefillMinTokens;
			CHECK(grouped_down(eg, &l3) == 0);
			CHECK(consumed);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(
				cap.launches[0].name,
				"moe_grouped_down_fitq_wmma_acc_i32"); /* no INT8 accumulating kernel */
			CHECK(grouped_down(eg, nullptr) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "moe_grouped_down_fitq_wmma_a8");
			lc_l3.fast_prefill_min_tokens = 0u;
			lc_l3.forward_tokens = 0u;
		}
	}

	/* 7. Reloading with live scratch frees existing scratch via its owning dev_ops; final reset leaks zero allocs */
	{
		/* Direct cross-context reload: prior scratch freed via original dev_ops, not new dev_ops */
		const HipQuantOps &ops = hip_fitq_quant_ops();
		FitqHipState cross_st{};
		FakeDevCtx ctx_a{}, ctx_b{};
		HipQuantDeviceOps ops_a{&ctx_a, fake_alloc_upload, fake_free_dev, fake_alloc_dev};
		HipQuantDeviceOps ops_b{&ctx_b, fake_alloc_upload, fake_free_dev, fake_alloc_dev};
		MockLoader la, lb;
		CHECK(ops.load_functions(&cross_st, &la, mock_get_fn, &ops_a) == 0);
		CHECK(ctx_a.allocs == 0 && ctx_a.frees == 0);
		CHECK(ops.prepare_format(&cross_st, &ops_a) == 0);
		CHECK(ctx_a.allocs == 1 && ctx_a.dev_allocs == 1 && ctx_a.frees == 0 &&
		      ctx_b.allocs == 0);
		CHECK(ops.load_functions(&cross_st, &lb, mock_get_fn, &ops_b) == 0);
		CHECK(ctx_a.allocs == 1 && ctx_a.frees == 1 && ctx_b.allocs == 0 &&
		      ctx_b.frees == 0);
		CHECK(ops.prepare_format(&cross_st, &ops_b) == 0);
		CHECK(ctx_b.allocs == 1 && ctx_b.dev_allocs == 1 && ctx_b.frees == 0);
		ops.reset(&cross_st, nullptr);
		CHECK(ctx_b.allocs == 1 && ctx_b.frees == 1);

		loader.names.clear();
		CHECK(reg.load_functions(&loader, mock_get_fn, &dev_ops) == 0);
		CHECK(dev_ctx.allocs == 3 &&
		      dev_ctx.frees == 2); /* EXL3 re-allocated; FITQ freed & deferred */
		CHECK(reg.prepare_format(WeightFormat::Fitq) == 0);
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 2);
		reg.reset();
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 4);
		reg.reset();
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 4);
	}
}

} /* namespace cinder::hip_mock_test */
