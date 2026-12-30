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
#include "backend/hip_mock/hip_mock_quant_helpers.h"

namespace cinder::hip_mock_test
{

void test_hip_quant_registry_dispatch(QuantRegistryRig &rig)
{
	auto &reg = rig.reg;
	auto &cap = rig.cap;
	auto &lc = rig.lc;
	auto &loader = rig.loader;
	(void)loader;
	constexpr auto mock_get_fn = quant_mock_get_fn;
	constexpr auto fake_ptr = quant_fake_ptr;
	const auto &kVariants = kQuantMlxVariants;
	using MockLoader = QuantMockLoader;

	/* 3b. Fused dense gate+up+SwiGLU for MLX Affine + GGML and narrow-R BF16/F16 dispatch */
	{
		cap.mode = 0;
		static const char *const kMlxGuNames[6] = {
			"matmul_mlx_gate_up_swiglu_q2", "matmul_mlx_gate_up_swiglu_q3",
			"matmul_mlx_gate_up_swiglu_q4", "matmul_mlx_gate_up_swiglu_q5",
			"matmul_mlx_gate_up_swiglu_q6", "matmul_mlx_gate_up_swiglu_q8",
		};
		for (size_t vi = 0u; vi < 18u; vi++) {
			const auto &vs = kVariants[vi];
			const uint32_t K = 256u, R = 17u;
			HipWeight gw{}, uw{};
			gw.format = uw.format = WeightFormat::MlxAffine;
			gw.n_planes = uw.n_planes = 3u;
			gw.bits = uw.bits = vs.bits;
			gw.group_size = uw.group_size = vs.gs;
			gw.plane_dtypes[0] = uw.plane_dtypes[0] = PlaneDtype::U32;
			gw.plane_dtypes[1] = vs.s_dt;
			gw.plane_dtypes[2] = vs.b_dt;
			uw.plane_dtypes[1] = vs.b_dt;
			uw.plane_dtypes[2] = vs.s_dt;
			gw.bufs[0] = fake_ptr(0x3100u);
			gw.bufs[1] = fake_ptr(0x3200u);
			gw.bufs[2] = fake_ptr(0x3300u);
			uw.bufs[0] = fake_ptr(0x4100u);
			uw.bufs[1] = fake_ptr(0x4200u);
			uw.bufs[2] = fake_ptr(0x4300u);
			gw.row_bytes[0] = uw.row_bytes[0] = (K / 32u) * vs.bits * 4u;
			gw.row_bytes[1] =
				(K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.s_dt));
			gw.row_bytes[2] =
				(K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.b_dt));
			uw.row_bytes[1] =
				(K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.b_dt));
			uw.row_bytes[2] =
				(K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.s_dt));
			gw.K = uw.K = K;
			gw.R = uw.R = R;

			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, gw, uw,
			                                fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, kMlxGuNames[vi / 3u]);
			CHECK(cap.gx == (R + 3u) / 4u && cap.gy == 1u && cap.bx == 128u);

			/* WMMA prefill (nt=8) defers to tensor cores via -ENOTSUP */
			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 8u, gw, uw,
			                                fake_ptr(0xC000u)) == -ENOTSUP);
		}

		/* GGML dense gate+up+SwiGLU for supported types + fallbacks */
		const struct {
			GgmlType t;
			const char *name;
			uint32_t rb;
		} kGgmlGu[] = {
			{GgmlType::F32, "matmul_gate_up_swiglu_f32", 256u * 4u},
			{GgmlType::F16, "matmul_gate_up_swiglu_f16", 256u * 2u},
			{GgmlType::BF16, "matmul_gate_up_swiglu_bf16", 256u * 2u},
			{GgmlType::Q4_0, "matmul_gate_up_swiglu_q4_0", 8u * 18u},
			{GgmlType::Q8_0, "matmul_gate_up_swiglu_q8_0", 8u * 34u},
			{GgmlType::Q4_K, "matmul_gate_up_swiglu_q4_k", 144u},
			{GgmlType::Q6_K, "matmul_gate_up_swiglu_q6_k", 210u},
		};
		for (const auto &gs : kGgmlGu) {
			HipWeight gw{}, uw{};
			gw.format = uw.format = WeightFormat::GgmlBlock;
			gw.type = uw.type = gs.t;
			gw.n_planes = uw.n_planes = 1u;
			gw.bufs[0] = fake_ptr(0x5100u);
			uw.bufs[0] = fake_ptr(0x5200u);
			gw.row_bytes[0] = uw.row_bytes[0] = gs.rb;
			gw.K = uw.K = 256u;
			gw.R = uw.R = 64u;
			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, gw, uw,
			                                fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, gs.name);
			CHECK(cap.gx == 16u && cap.gy == 1u && cap.bx == 128u);
			CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 8u, gw, uw,
			                                fake_ptr(0xC000u)) == -ENOTSUP);
		}
		/* Unsupported GGML type (Q2_K) and mismatched types return -ENOTSUP */
		HipWeight w_q2k{}, w_bf16{};
		w_q2k.format = w_bf16.format = WeightFormat::GgmlBlock;
		w_q2k.type = GgmlType::Q2_K;
		w_bf16.type = GgmlType::BF16;
		w_q2k.n_planes = w_bf16.n_planes = 1u;
		w_q2k.bufs[0] = fake_ptr(0x5300u);
		w_bf16.bufs[0] = fake_ptr(0x5400u);
		w_q2k.row_bytes[0] = 84u;
		w_bf16.row_bytes[0] = 512u;
		w_q2k.K = w_bf16.K = 256u;
		w_q2k.R = w_bf16.R = 64u;
		CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, w_q2k, w_q2k,
		                                fake_ptr(0xC000u)) == -ENOTSUP);
		CHECK(reg.launch_gate_up_swiglu(lc, fake_ptr(0xA000u), 1u, w_q2k, w_bf16,
		                                fake_ptr(0xC000u)) == -ENOTSUP);

		/* Narrow-R multi-warp BF16/F16 dispatch (nt==1, R<=512, K>=512, K%8==0) */
		for (const auto &ns :
		     std::vector<std::pair<GgmlType, std::pair<const char *, const char *>>>{
			     {GgmlType::BF16, {"matmul_bf16_narrow", "matmul_bf16"}},
			     {GgmlType::F16, {"matmul_f16_narrow", "matmul_f16"}}}) {
			HipWeight wn{};
			wn.format = WeightFormat::GgmlBlock;
			wn.type = ns.first;
			wn.n_planes = 1u;
			wn.bufs[0] = fake_ptr(0x6100u);
			wn.K = 2048u;
			wn.R = 32u;
			wn.row_bytes[0] = wn.K * 2u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, wn, nullptr,
			                        fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.first);
			CHECK(cap.gx == 32u && cap.gy == 1u && cap.bx == 128u);

			/* R=512 still qualifies; R=516 falls back to standard 4-row matmul */
			wn.R = 512u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, wn, nullptr,
			                        fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.first);
			CHECK(cap.gx == 512u && cap.gy == 1u);

			wn.R = 516u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, wn, nullptr,
			                        fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.second);
			CHECK(cap.gx == 129u && cap.gy == 1u);

			/* nt=2 falls back to standard matmul */
			wn.R = 32u;
			CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 2u, wn, nullptr,
			                        fake_ptr(0xC000u)) == 0);
			CHECK_EQ_STR(cap.fn_name, ns.second.second);
			CHECK(cap.gx == 8u && cap.gy == 1u);
		}
	}

	/* 4. Invalid plane descriptors, dtypes, alignments, minimum widths, null pointers, and validate_bundle */
	{
		cap.mode = 0;
		HipWeight bad{};
		bad.format = WeightFormat::MlxAffine;
		bad.n_planes = 2u; /* must be 3 */
		bad.bits = 4u;
		bad.group_size = 64u;
		bad.plane_dtypes[0] = PlaneDtype::U32;
		bad.plane_dtypes[1] = PlaneDtype::F16;
		bad.plane_dtypes[2] = PlaneDtype::F16;
		bad.bufs[0] = fake_ptr(1u);
		bad.bufs[1] = fake_ptr(2u);
		bad.bufs[2] = fake_ptr(3u);
		bad.row_bytes[0] = 64u;
		bad.row_bytes[1] = 4u;
		bad.row_bytes[2] = 4u;
		bad.K = 128u;
		bad.R = 16u;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);

		bad.n_planes = 3u;
		bad.bufs[2] = nullptr;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);

		bad.bufs[2] = fake_ptr(3u);
		bad.bits = 7u; /* unsupported bit width */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);
		bad.bits = 4u;
		bad.K = 96u; /* not divisible by group_size=64 */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);

		bad.K = 128u;
		bad.row_bytes[0] = 66u; /* not 4-byte aligned */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);

		/* Minimum row byte widths for K=128 (Q4_G64 requires >=64B w, >=4B F16 scales, >=4B F16 biases) */
		bad.row_bytes[0] = 60u;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);
		bad.row_bytes[0] = 64u;
		bad.row_bytes[1] = 2u; /* too short for 2 F16 groups */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);
		bad.row_bytes[1] = 4u;
		bad.row_bytes[2] = 2u; /* too short for 2 F16 groups */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);

		/* Natural element alignment on row_bytes[1..2] */
		bad.plane_dtypes[1] = PlaneDtype::F32;
		bad.row_bytes[1] = 10u; /* >= 8B but not 4-byte aligned for F32 */
		bad.row_bytes[2] = 4u;
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);
		bad.plane_dtypes[1] = PlaneDtype::F16;
		bad.row_bytes[1] = 4u;
		bad.row_bytes[2] = 5u; /* >= 4B but not 2-byte aligned for F16 */
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);

		/* Natural element alignment and minimum expert_stride on MoE weights */
		HipExpertWeight eb{};
		eb.format = WeightFormat::MlxAffine;
		eb.n_planes = 3u;
		eb.bits = 4u;
		eb.group_size = 64u;
		eb.plane_dtypes[0] = PlaneDtype::U32;
		eb.plane_dtypes[1] = PlaneDtype::F32;
		eb.plane_dtypes[2] = PlaneDtype::F16;
		eb.bufs[0] = fake_ptr(1u);
		eb.bufs[1] = fake_ptr(2u);
		eb.bufs[2] = fake_ptr(3u);
		eb.row_bytes[0] = 64u;
		eb.row_bytes[1] = 8u;
		eb.row_bytes[2] = 4u;
		eb.expert_stride[0] = 64u * 16u;
		eb.expert_stride[1] = 8u * 16u + 2u; /* unaligned for F32 */
		eb.expert_stride[2] = 4u * 16u;
		eb.K = 128u;
		eb.R = 16u;
		eb.n_local = 2u;
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		eb.expert_stride[1] = 8u * 16u;
		eb.expert_stride[2] = 4u * 16u + 1u; /* unaligned for F16 */
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		eb.expert_stride[2] = 4u * 15u; /* < R * row_bytes[2] */
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		eb.expert_stride[2] = 4u * 16u;
		/* Fused gate+up with only 1*d_ff_exp expert_stride (needs 2*d_ff_exp) fails */
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), eb, eb, true, fake_ptr(20u),
		                             fake_ptr(30u), 1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);

		/* Null activation / index / weight / output pointer guards (GGML & MLX) */
		bad.row_bytes[2] = 4u; /* now valid MLX weight */
		CHECK(reg.launch_embed(lc, bad, nullptr, fake_ptr(20u), 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, bad, fake_ptr(10u), nullptr, 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, bad, nullptr, nullptr, 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, nullptr, 1u, bad, nullptr, fake_ptr(20u)) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, nullptr) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, nullptr, eb, eb, false, fake_ptr(20u),
		                             fake_ptr(30u), 1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), eb, eb, false, nullptr,
		                             fake_ptr(30u), 1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), eb, eb, false, fake_ptr(20u),
		                             nullptr, 1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, eb, fake_ptr(20u), fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, nullptr, fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), nullptr,
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), eb, fake_ptr(20u), fake_ptr(30u),
		                          nullptr, 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);

		HipWeight gg_ok{};
		gg_ok.format = WeightFormat::GgmlBlock;
		gg_ok.type = GgmlType::F32;
		gg_ok.n_planes = 1u;
		gg_ok.bufs[0] = fake_ptr(1u);
		gg_ok.row_bytes[0] = 128u * 4u;
		gg_ok.K = 128u;
		gg_ok.R = 16u;
		CHECK(reg.launch_embed(lc, gg_ok, nullptr, fake_ptr(20u), 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, gg_ok, fake_ptr(10u), nullptr, 2u, 128u, -1) == -EINVAL);
		CHECK(reg.launch_matmul(lc, nullptr, 1u, gg_ok, nullptr, fake_ptr(20u)) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, gg_ok, nullptr, nullptr) == -EINVAL);
		HipExpertWeight gge{};
		gge.format = WeightFormat::GgmlBlock;
		gge.type = GgmlType::F32;
		gge.n_planes = 1u;
		gge.bufs[0] = fake_ptr(1u);
		gge.row_bytes[0] = 128u * 4u;
		gge.expert_stride[0] = 128u * 4u * 16u;
		gge.K = 128u;
		gge.R = 16u;
		gge.n_local = 2u;
		CHECK(reg.launch_moe_gate_up(lc, nullptr, gge, gge, false, fake_ptr(20u),
		                             fake_ptr(30u), 1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), gge, gge, false, nullptr,
		                             fake_ptr(30u), 1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), gge, gge, false, fake_ptr(20u),
		                             nullptr, 1u, 128u, 16u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, gge, fake_ptr(20u), fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), gge, nullptr, fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), gge, fake_ptr(20u), nullptr,
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), gge, fake_ptr(20u), fake_ptr(30u),
		                          nullptr, 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);

		/* validate_bundle(): reject unknown GgmlType under GgmlBlock & bad MLX bundles before VRAM upload */
		WeightBundle wb_unknown{};
		wb_unknown.format = WeightFormat::GgmlBlock;
		wb_unknown.ggml_type = GgmlType::Unknown;
		wb_unknown.n_planes = 1u;
		wb_unknown.planes[0].row_bytes = 80u;
		CHECK(reg.validate_bundle(wb_unknown, 128u, 16u, false) == -ENOTSUP);

		WeightBundle wb_gg_ok{};
		wb_gg_ok.format = WeightFormat::GgmlBlock;
		wb_gg_ok.ggml_type = GgmlType::Q4_0;
		wb_gg_ok.n_planes = 1u;
		wb_gg_ok.planes[0].row_bytes = 72u;
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == 0);
		wb_gg_ok.planes[0].row_bytes = 36u; /* too short for K=128 Q4_0 */
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == -EINVAL);

		WeightBundle wb_mlx{};
		wb_mlx.format = WeightFormat::MlxAffine;
		wb_mlx.n_planes = 3u;
		wb_mlx.planes[0].dtype = PlaneDtype::U32;
		wb_mlx.planes[1].dtype = PlaneDtype::F32;
		wb_mlx.planes[2].dtype = PlaneDtype::BF16;
		for (uint32_t vb : {2u, 3u, 4u, 5u, 6u, 8u}) {
			for (uint32_t vgs : {32u, 64u, 128u}) {
				wb_mlx.bits = vb;
				wb_mlx.group_size = vgs;
				wb_mlx.planes[0].row_bytes = (128u >> 5) * vb * 4u;
				wb_mlx.planes[1].row_bytes = (128u / vgs) * 4u;
				wb_mlx.planes[2].row_bytes = (128u / vgs) * 2u;
				CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == 0);
				CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, true) ==
				      0); /* 0 expert_stride defaults to R*row_bytes */
			}
		}
		/* Truncated row_bytes[0] must fail with -EINVAL */
		wb_mlx.bits = 3u;
		wb_mlx.group_size = 64u;
		wb_mlx.planes[0].row_bytes = ((128u >> 5) * 3u * 4u) - 4u;
		wb_mlx.planes[1].row_bytes = 8u;
		wb_mlx.planes[2].row_bytes = 4u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		wb_mlx.planes[0].row_bytes = (128u >> 5) * 3u * 4u;
		wb_mlx.planes[1].row_bytes = 10u; /* F32 unaligned */
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		wb_mlx.planes[1].row_bytes = 8u;
		for (uint32_t bad_bits : {1u, 7u}) {
			wb_mlx.bits = bad_bits;
			CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP);
		}
		wb_mlx.bits = 4u;
		for (uint32_t bad_gs : {16u, 256u}) {
			wb_mlx.group_size = bad_gs;
			CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -ENOTSUP);
		}
		wb_mlx.group_size = 64u;
		wb_mlx.planes[0].row_bytes = 64u;

		/* Non-RowMajor plane layout rejected by built-in GgmlBlock and MlxAffine validators */
		wb_gg_ok.planes[0].row_bytes = 72u;
		wb_gg_ok.planes[0].layout = PlaneLayout::Tiled2D;
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == -EINVAL);
		wb_mlx.bits = 4u;
		wb_mlx.planes[1].layout = PlaneLayout::InputVec;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		/* Built-in HIP launchers reject non-RowMajor plane layouts and non-zero tile_row_phase */
		HipWeight bad_gg{};
		bad_gg.format = WeightFormat::GgmlBlock;
		bad_gg.type = GgmlType::Q4_0;
		bad_gg.n_planes = 1u;
		bad_gg.plane_layouts[0] = PlaneLayout::Tiled2D;
		bad_gg.bufs[0] = fake_ptr(0x10u);
		bad_gg.row_bytes[0] = 72u;
		bad_gg.K = 128u;
		bad_gg.R = 16u;
		CHECK(reg.launch_embed(lc, bad_gg, nullptr, fake_ptr(40u), 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad_gg, nullptr, fake_ptr(20u)) ==
		      -EINVAL);
		bad_gg.plane_layouts[0] = PlaneLayout::RowMajor;
		bad_gg.tile_row_phase[0] = 1u;
		CHECK(reg.launch_embed(lc, bad_gg, nullptr, fake_ptr(40u), 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad_gg, nullptr, fake_ptr(20u)) ==
		      -EINVAL);
		wb_gg_ok.planes[0].layout = PlaneLayout::RowMajor;
		wb_gg_ok.planes[0].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(wb_gg_ok, 128u, 16u, false) == -EINVAL);
		wb_mlx.planes[1].layout = PlaneLayout::RowMajor;
		wb_mlx.planes[1].tile_row_phase = 2u;
		CHECK(reg.validate_bundle(wb_mlx, 128u, 16u, false) == -EINVAL);
		bad.tile_row_phase[1] = 1u;
		CHECK(reg.launch_embed(lc, bad, nullptr, fake_ptr(40u), 1u, 128u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(10u), 1u, bad, nullptr, fake_ptr(20u)) ==
		      -EINVAL);
		bad.tile_row_phase[1] = 0u;
		HipExpertWeight bad_gge = gge;
		bad_gge.plane_layouts[0] = PlaneLayout::Tiled2D;
		CHECK(reg.launch_moe_down(lc, fake_ptr(10u), bad_gge, fake_ptr(20u), fake_ptr(30u),
		                          fake_ptr(40u), 1u, 16u, 128u, 2u, 0u, 2u) == -EINVAL);

		/* Fused MoE gate+up with empty up{} aliases gate cleanly on both GGML and MLX */
		HipExpertWeight empty_up{};
		empty_up.format = WeightFormat::Unknown;
		HipExpertWeight fused_gg = gge;
		fused_gg.R = 32u;
		fused_gg.expert_stride[0] = 32u * 72u;
		cap.mode = 0;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), fused_gg, empty_up, true,
		                             fake_ptr(20u), fake_ptr(30u), 1u, 128u, 16u, 2u, 0u,
		                             2u) == 0);

		HipExpertWeight fused_mlx{};
		fused_mlx.format = WeightFormat::MlxAffine;
		fused_mlx.n_planes = 3u;
		fused_mlx.bits = 4u;
		fused_mlx.group_size = 64u;
		fused_mlx.plane_dtypes[0] = PlaneDtype::U32;
		fused_mlx.row_bytes[0] = 64u;
		fused_mlx.expert_stride[0] = 32u * 64u;
		fused_mlx.plane_dtypes[1] = PlaneDtype::F16;
		fused_mlx.row_bytes[1] = 4u;
		fused_mlx.expert_stride[1] = 32u * 4u;
		fused_mlx.plane_dtypes[2] = PlaneDtype::BF16;
		fused_mlx.row_bytes[2] = 4u;
		fused_mlx.expert_stride[2] = 32u * 4u;
		fused_mlx.bufs[0] = fake_ptr(0x100u);
		fused_mlx.bufs[1] = fake_ptr(0x200u);
		fused_mlx.bufs[2] = fake_ptr(0x300u);
		fused_mlx.K = 128u;
		fused_mlx.R = 32u;
		fused_mlx.n_local = 2u;
		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), fused_mlx, empty_up, true,
		                             fake_ptr(20u), fake_ptr(30u), 1u, 128u, 16u, 2u, 0u,
		                             2u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_mlx_q4");
		/* Confirm MLX launcher rejects non-RowMajor layout */
		HipExpertWeight bad_mlx = fused_mlx;
		bad_mlx.plane_layouts[1] = PlaneLayout::InputVec;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(10u), bad_mlx, empty_up, true,
		                             fake_ptr(20u), fake_ptr(30u), 1u, 128u, 16u, 2u, 0u,
		                             2u) == -EINVAL);
	}

	/* 6. Custom HipQuantOps registration + HipQuantDeviceOps shared LUT lifecycle + 2D tiled/aux bundle */
	{
		struct FakeDevCtx {
			int allocs = 0;
			int frees = 0;
			bool fail_alloc = false;
			void *last_ptr = nullptr;
		};
		auto fake_alloc_upload = [](void *raw, const void *src, size_t nbytes,
		                            void *&out_dev) -> int {
			auto *c = static_cast<FakeDevCtx *>(raw);
			if (c->fail_alloc || !src || nbytes == 0u)
				return -ENOMEM;
			c->allocs++;
			out_dev = reinterpret_cast<void *>(static_cast<uintptr_t>(
				0xA0000u + static_cast<uintptr_t>(c->allocs) * 0x100u));
			c->last_ptr = out_dev;
			return 0;
		};
		auto fake_free_dev = [](void *raw, void *ptr) {
			auto *c = static_cast<FakeDevCtx *>(raw);
			if (ptr)
				c->frees++;
		};

		struct CustomTiledState {
			void *lut_dev = nullptr;
			int loaded = 0;
		};
		const auto kCustomFmt = static_cast<WeightFormat>(98u);
		CustomTiledState custom_st{};

		HipQuantOps custom_ops{};
		custom_ops.format = kCustomFmt;
		custom_ops.name = "custom_tiled_aux";
		custom_ops.load_functions = [](void *st_raw, void *, HipQuantGetFn,
		                               const HipQuantDeviceOps *dev_ops) -> int {
			auto *st = static_cast<CustomTiledState *>(st_raw);
			static const uint32_t kLut[4] = {1u, 2u, 3u, 4u};
			if (dev_ops && dev_ops->alloc_upload) {
				int rc = dev_ops->alloc_upload(dev_ops->ctx, kLut, sizeof(kLut),
				                               st->lut_dev);
				if (rc != 0)
					return rc;
			}
			st->loaded = 1;
			return 0;
		};
		custom_ops.reset = [](void *st_raw, const HipQuantDeviceOps *dev_ops) {
			auto *st = static_cast<CustomTiledState *>(st_raw);
			if (st->lut_dev && dev_ops && dev_ops->free_dev)
				dev_ops->free_dev(dev_ops->ctx, st->lut_dev);
			st->lut_dev = nullptr;
			st->loaded = 0;
		};
		custom_ops.validate_bundle = [](const WeightBundle &wb, uint32_t K, uint32_t R,
		                                bool) -> int {
			if (wb.n_planes != 3u || K == 0u || R == 0u)
				return -EINVAL;
			if (wb.planes[0].layout != PlaneLayout::Tiled2D ||
			    wb.planes[0].tile_r != 16u ||
			    wb.planes[1].layout != PlaneLayout::InputVec ||
			    wb.planes[2].layout != PlaneLayout::OutputVec)
				return -EINVAL;
			return 0;
		};
		custom_ops.launch_embed = [](const void *, const HipQuantLaunchCtx &,
		                             const HipWeight &, void *, void *, uint32_t, uint32_t,
		                             int32_t) { return 0; };
		custom_ops.launch_matmul = [](const void *st_raw, const HipQuantLaunchCtx &, void *,
		                              uint32_t, const HipWeight &w, void *, void *) {
			const auto *st = static_cast<const CustomTiledState *>(st_raw);
			return (st->loaded && st->lut_dev &&
			        w.plane_layouts[0] == PlaneLayout::Tiled2D &&
			        w.plane_layouts[1] == PlaneLayout::InputVec &&
			        w.plane_layouts[2] == PlaneLayout::OutputVec &&
			        w.format_flags == 0x5u && w.format_meta[0] == 0xCAFEull)
			               ? 0
			               : -EINVAL;
		};
		custom_ops.launch_moe_gate_up =
			[](const void *, const HipQuantLaunchCtx &, void *, const HipExpertWeight &,
		           const HipExpertWeight &, bool, void *, void *, uint32_t, uint32_t,
		           uint32_t, uint32_t, uint32_t, uint32_t) { return 0; };
		custom_ops.launch_moe_down = [](const void *, const HipQuantLaunchCtx &, void *,
		                                const HipExpertWeight &, void *, void *, void *,
		                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
		                                uint32_t) { return 0; };

		FakeDevCtx dev_ctx{};
		HipQuantDeviceOps dev_ops{&dev_ctx, fake_alloc_upload, fake_free_dev};
		MockLoader loader2{};

		/* Inner scope guarantees dev_ctx & custom_st outlive HipQuantRegistry for destructor test */
		{
			HipQuantRegistry reg2;
			HipQuantOps bad_ops{};
			CHECK(reg2.register_ops(bad_ops, &custom_st) == -EINVAL);
			CHECK(reg2.register_ops(custom_ops, &custom_st) == 0);
			CHECK(reg2.register_ops(custom_ops, &custom_st) == -EEXIST);

			/* Asymmetric HipQuantDeviceOps (alloc without free or vice-versa) rejected */
			HipQuantDeviceOps asym_a{&dev_ctx, fake_alloc_upload, nullptr};
			HipQuantDeviceOps asym_b{&dev_ctx, nullptr, fake_free_dev};
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &asym_a) == -EINVAL);
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &asym_b) == -EINVAL);

			/* Built-in EXL3 pre-allocates 1 bounded scratch buffer + custom_ops allocates 1 LUT (FITQ allocates lazily via prepare_format) */
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &dev_ops) == 0);
			CHECK(custom_st.loaded == 1 && custom_st.lut_dev != nullptr &&
			      dev_ctx.allocs == 2 && dev_ctx.frees == 0);
			WeightBundle wb_exl{};
			wb_exl.format = kCustomFmt;
			wb_exl.n_planes = 3u;
			wb_exl.bits = 4u;
			wb_exl.format_flags = 0x5u;
			wb_exl.format_meta[0] = 0xCAFEull;
			wb_exl.planes[0].layout = PlaneLayout::Tiled2D;
			wb_exl.planes[0].tile_r = 16u;
			wb_exl.planes[0].tile_k = 16u;
			wb_exl.planes[0].row_bytes = 256u;
			wb_exl.planes[1].layout = PlaneLayout::InputVec;
			wb_exl.planes[2].layout = PlaneLayout::OutputVec;
			wb_exl.planes[2].row_bytes = 2u;
			CHECK(reg2.validate_bundle(wb_exl, 128u, 64u, false) == 0);

			HipWeight hw{};
			hw.format = kCustomFmt;
			hw.n_planes = 3u;
			hw.format_flags = 0x5u;
			hw.format_meta[0] = 0xCAFEull;
			hw.plane_layouts[0] = PlaneLayout::Tiled2D;
			hw.plane_layouts[1] = PlaneLayout::InputVec;
			hw.plane_layouts[2] = PlaneLayout::OutputVec;
			hw.bufs[0] = fake_ptr(0x10u);
			hw.bufs[1] = fake_ptr(0x20u);
			hw.bufs[2] = fake_ptr(0x30u);
			CHECK(reg2.launch_matmul(lc, fake_ptr(0x40u), 1u, hw, nullptr,
			                         fake_ptr(0x50u)) == 0);

			/* Failure during reload rolls back cleanly with zero leaked LUT allocs */
			dev_ctx.fail_alloc = true;
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &dev_ops) == -ENOMEM);
			CHECK(custom_st.loaded == 0 && custom_st.lut_dev == nullptr &&
			      dev_ctx.allocs == 2 && dev_ctx.frees == 2);

			/* Double reset() is idempotent */
			reg2.reset();
			reg2.reset();
			CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 2);

			/* Re-load succeeds; exiting scope exercises ~HipQuantRegistry() cleanup */
			dev_ctx.fail_alloc = false;
			CHECK(reg2.load_functions(&loader2, +mock_get_fn, &dev_ops) == 0);
			CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 2 &&
			      custom_st.lut_dev != nullptr);
		}
		CHECK(dev_ctx.allocs == 4 && dev_ctx.frees == 4 && custom_st.lut_dev == nullptr &&
		      custom_st.loaded == 0);
	}
}

} /* namespace cinder::hip_mock_test */
