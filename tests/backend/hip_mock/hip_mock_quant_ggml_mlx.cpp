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

int quant_mock_get_fn(void *ctx, const char *name, hipFunction_t &out)
{
	auto &ml = *static_cast<QuantMockLoader *>(ctx);
	const int idx = static_cast<int>(ml.names.size());
	if (ml.fail_at == idx)
		return -ENOENT;
	ml.names.emplace_back(name);
	hipFunction_t handle = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
	ml.fn_to_name[handle] = name;
	out = handle;
	return 0;
}

int quant_capture_launch(void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
                         unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                         unsigned int shared_bytes, void **params)
{
	auto &cap = *static_cast<QuantLaunchCapture *>(ctx);
	auto it = cap.loader->fn_to_name.find(fn);
	cap.fn_name = (it != cap.loader->fn_to_name.end()) ? it->second : "<unknown>";
	cap.gx = gx;
	cap.gy = gy;
	cap.gz = gz;
	cap.bx = bx;
	cap.by = by;
	cap.bz = bz;
	cap.shared_bytes = shared_bytes;
	cap.ptrs.clear();
	cap.u32s.clear();
	cap.u64s.clear();
	auto get_ptr = [&](int i) {
		return reinterpret_cast<uintptr_t>(*static_cast<void *const *>(params[i]));
	};
	auto get_u32 = [&](int i) { return *static_cast<const uint32_t *>(params[i]); };
	auto get_u64 = [&](int i) { return *static_cast<const uint64_t *>(params[i]); };
	if (cap.mode == 1) {
		for (int i = 0; i < 5; i++)
			cap.ptrs.push_back(get_ptr(i));
		for (int i = 5; i < 14; i++)
			cap.u32s.push_back(get_u32(i));
		cap.single_tok = *static_cast<const int32_t *>(params[14]);
	} else if (cap.mode == 2) {
		for (int i = 0; i < 6; i++)
			cap.ptrs.push_back(get_ptr(i));
		for (int i = 6; i < 16; i++)
			cap.u32s.push_back(get_u32(i));
	} else if (cap.mode == 3) {
		for (int i = 0; i < 9; i++)
			cap.ptrs.push_back(get_ptr(i));
		for (int i = 9; i < 27; i++)
			cap.u32s.push_back(get_u32(i));
		for (int i = 27; i < 33; i++)
			cap.u64s.push_back(get_u64(i));
		cap.u32s.push_back(get_u32(33));
	} else if (cap.mode == 4) {
		for (int i = 0; i < 9; i++)
			cap.ptrs.push_back(get_ptr(i));
		for (int i = 9; i < 29; i++)
			cap.u32s.push_back(get_u32(i));
		for (int i = 29; i < 35; i++)
			cap.u64s.push_back(get_u64(i));
		cap.u32s.push_back(get_u32(35));
	} else if (cap.mode == 5) {
		for (int i = 0; i < 7; i++)
			cap.ptrs.push_back(get_ptr(i));
		for (int i = 7; i < 19; i++)
			cap.u32s.push_back(get_u32(i));
		for (int i = 19; i < 22; i++)
			cap.u64s.push_back(get_u64(i));
	} else if (cap.mode == 6) {
		for (int i = 0; i < 5; i++)
			cap.ptrs.push_back(get_ptr(i));
		for (int i = 5; i < 17; i++)
			cap.u32s.push_back(get_u32(i));
		for (int i = 17; i < 20; i++)
			cap.ptrs.push_back(get_ptr(i));
		for (int i = 20; i < 22; i++)
			cap.u32s.push_back(get_u32(i));
	}
	return 0;
}

void *quant_fake_ptr(uintptr_t v)
{
	return reinterpret_cast<void *>(v);
}

void test_hip_quant_registry()
{
	QuantRegistryRig rig;
	auto &reg = rig.reg;
	auto &cap = rig.cap;
	auto &lc = rig.lc;
	auto &loader = rig.loader;
	constexpr auto mock_get_fn = quant_mock_get_fn;
	constexpr auto capture_launch = quant_capture_launch;
	constexpr auto fake_ptr = quant_fake_ptr;
	auto &dummy_sentinel = rig.dummy_sentinel;
	const auto &kVariants = kQuantMlxVariants;
	using MockLoader = QuantMockLoader;
	(void)kVariants;

	CHECK(reg.find(WeightFormat::GgmlBlock) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::GgmlBlock)->name, "ggml_block") == 0);
	CHECK(reg.find(WeightFormat::MlxAffine) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::MlxAffine)->name, "mlx_affine") == 0);
	CHECK(reg.find(WeightFormat::Fp8Block2D) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Fp8Block2D)->name, "fp8_block2d") == 0);
	CHECK(reg.find(WeightFormat::Exl3) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Exl3)->name, "exl3") == 0);
	CHECK(reg.find(WeightFormat::Unknown) == nullptr);

	/* Mid-load failure must reset all handles cleanly (proving partial GGML handles were cleared) */
	lc.ctx = &cap;
	lc.dummy_buf = &dummy_sentinel;
	lc.launch_kernel = capture_launch;
	MockLoader fail_loader;
	fail_loader.fail_at = static_cast<int>(
		kSymGgmlWmma + 2u); /* inside the first WMMA kernels of the GGML handler */
	CHECK(reg.load_functions(&fail_loader, mock_get_fn) == -ENOENT);
	cap.loader = &fail_loader;
	{
		HipWeight gg_w{};
		gg_w.format = WeightFormat::GgmlBlock;
		gg_w.type = GgmlType::F32;
		gg_w.n_planes = 1u;
		gg_w.bufs[0] = fake_ptr(0x100u);
		gg_w.row_bytes[0] = 128u * 4u;
		gg_w.K = 128u;
		gg_w.R = 16u;
		CHECK(reg.launch_embed(lc, gg_w, nullptr, fake_ptr(0x200u), 1u, 128u, 0) ==
		      -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0x200u), 1u, gg_w, nullptr,
		                        fake_ptr(0x300u)) == -EINVAL);
	}

	/* Full load resolves 80 + 78 + 26 + 26 + 1 GGML, 20 + 18 + 1 MLX, 5 + 6 + 1 FP8, 31 + 3 EXL3, 7 FP4 and 17 + 3 FITQ = 323 quant symbols */
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	CHECK(loader.names[0] == "embed_lookup");
	CHECK(loader.names[4] == "matmul_q4_0");
	CHECK(loader.names[14] == "matmul_nvfp4");
	/* GGML scalar block: embed, 26 matmul, 26 SwiGLU gate+up, generic, 26 down; followed by WMMA, SiTU, grouped SiTU, blocks. */
	{
		static const char *const kGgmlTags[26] = {
			"f32",   "f16",    "bf16",    "q4_0",   "q4_1",    "q5_0",  "q5_1",
			"q8_0",  "q4_k",   "q5_k",    "q6_k",   "iq4_nl",  "mxfp4", "nvfp4",
			"q2_k",  "q3_k",   "iq2_xxs", "iq2_xs", "iq3_xxs", "iq1_s", "iq3_s",
			"iq2_s", "iq4_xs", "iq1_m",   "tq1_0",  "tq2_0"};
		for (size_t i = 0u; i < 26u; i++) {
			CHECK_EQ_STR(loader.names[1u + i], std::string("matmul_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[27u + i],
			             std::string("moe_gate_up_swiglu_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[54u + i],
			             std::string("moe_down_weighted_reduce_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[kSymGgmlSitu + i],
			             std::string("moe_gate_up_situ_") + kGgmlTags[i]);
			CHECK_EQ_STR(loader.names[kSymGgmlSituWmma + i],
			             std::string("moe_grouped_gate_up_situ_") + kGgmlTags[i] +
			                     "_wmma");
		}
		CHECK(loader.names[53] == "moe_gate_up_swiglu_generic");
	}
	CHECK(loader.names[kSymGgmlWmma] == "matmul_f32_wmma");
	CHECK(loader.names[kSymGgmlSitu - 1u] == "moe_grouped_down_tq2_0_wmma");
	CHECK(loader.names[kSymGgmlSitu] == "moe_gate_up_situ_f32");
	CHECK(loader.names[kSymGgmlSituWmma - 1u] == "moe_gate_up_situ_tq2_0");
	CHECK(loader.names[kSymGgmlSituWmma] == "moe_grouped_gate_up_situ_f32_wmma");
	CHECK(loader.names[kSymGgmlDecodeOpt - 1u] == "moe_grouped_gate_up_situ_tq2_0_wmma");
	CHECK(loader.names[kSymGgmlDecodeOpt] == "matmul_f16_narrow");
	CHECK(loader.names[kSymGgmlDecodeOpt + 1u] == "matmul_bf16_narrow");
	CHECK(loader.names[kSymGgmlDecodeOpt + 2u] == "matmul_gate_up_swiglu_f32");
	CHECK(loader.names[kSymMlx - 2u] == "matmul_gate_up_swiglu_q6_k");
	CHECK(loader.names[kSymMlx - 1u] == "matmul_ggml_blocks");
	CHECK(loader.names[kSymMlx] == "embed_lookup_mlx");
	CHECK(loader.names[kSymMlxWmma] == "matmul_mlx_q2_wmma");
	CHECK(loader.names[kSymMlxGateUp] == "matmul_mlx_gate_up_swiglu_q2");
	CHECK(loader.names[kSymFp8 - 2u] == "matmul_mlx_gate_up_swiglu_q8");
	CHECK(loader.names[kSymFp8 - 1u] == "matmul_mlx_blocks");
	CHECK(loader.names[kSymFp8] == "embed_lookup_fp8");
	CHECK(loader.names[kSymFp8 + 2u] == "matmul_fp8_gemm");
	CHECK(loader.names[kSymFp8 + 3u] == "moe_gate_up_swiglu_fp8");
	CHECK(loader.names[kSymFp8 + 4u] == "moe_down_weighted_reduce_fp8");
	CHECK(loader.names[kSymFp8Wmma] == "matmul_fp8_wmma_fp8");
	CHECK(loader.names[kSymExl3 - 2u] == "moe_grouped_down_fp8_wmma_f16");
	CHECK(loader.names[kSymExl3 - 1u] == "matmul_fp8_blocks");
	CHECK(loader.names[kSymExl3] == "matmul_exl3_gemv");
	CHECK(loader.names[kSymExl3 + 1u] == "matmul_exl3_wmma");
	CHECK(loader.names[kSymExl3 + 2u] == "moe_gate_up_swiglu_exl3");
	CHECK(loader.names[kSymExl3 + 3u] == "moe_down_weighted_reduce_exl3");
	CHECK(loader.names[kSymExl3 + 4u] == "moe_grouped_gate_up_swiglu_exl3_wmma");
	CHECK(loader.names[kSymExl3 + 5u] == "moe_grouped_down_exl3_wmma");
	CHECK(loader.names[kSymExl3A8] == "matmul_exl3_wmma_a8");
	CHECK(loader.names[kSymExl3A8 + 1u] == "moe_grouped_gate_up_swiglu_exl3_wmma_a8");
	CHECK(loader.names[kSymExl3A8 + 2u] == "moe_grouped_down_exl3_wmma_a8");
	CHECK(loader.names[kSymFp4] == "embed_lookup_fp4");
	CHECK(loader.names[kSymFp4 + 1u] == "matmul_fp4_gemv");
	CHECK(loader.names[kSymFp4 + 2u] == "matmul_fp4_wmma");
	CHECK(loader.names[kSymFp4 + 3u] == "moe_gate_up_swiglu_fp4");
	CHECK(loader.names[kSymFp4 + 4u] == "moe_down_weighted_reduce_fp4");
	CHECK(loader.names[kSymFp4 + 5u] == "moe_grouped_gate_up_swiglu_fp4_wmma");
	CHECK(loader.names[kSymFp4 + 6u] == "moe_grouped_down_fp4_wmma");
	CHECK(loader.names[kSymFitq - 1u] == "matmul_fp4_blocks");
	CHECK(loader.names[kSymFitq] == "fitq_rotate_in");
	CHECK(loader.names[kSymFitq + 1u] == "fitq_rotate_out");
	CHECK(loader.names[kSymFitq + 2u] == "embed_lookup_fitq_int8row");
	CHECK(loader.names[kSymFitq + 3u] == "embed_lookup_fitq_packedrow");
	CHECK(loader.names[kSymFitq + 4u] == "matmul_fitq_gemv");
	CHECK(loader.names[kSymFitq + 5u] == "matmul_fitq_wmma");
	CHECK(loader.names[kSymFitq + 6u] == "fitq_rotate_in_moe");
	CHECK(loader.names[kSymFitq + 7u] == "moe_gate_up_gemv_fitq");
	CHECK(loader.names[kSymFitq + 8u] == "moe_gate_up_swiglu_fitq");
	CHECK(loader.names[kSymFitq + 9u] == "moe_down_gemv_fitq");
	CHECK(loader.names[kSymFitq + 10u] == "moe_down_weighted_reduce_fitq");
	CHECK(loader.names[kSymFitq + 11u] == "fitq_rotate_in_grouped");
	CHECK(loader.names[kSymFitq + 12u] == "moe_grouped_gate_up_fitq_wmma");
	CHECK(loader.names[kSymFitq + 13u] == "moe_grouped_gate_up_swiglu_epilogue_fitq");
	CHECK(loader.names[kSymFitq + 14u] == "moe_grouped_down_fitq_wmma");
	CHECK(loader.names[kSymFitq + 15u] == "fitq_rotate_out_grouped");
	CHECK(loader.names[kSymFitq + 16u] == "moe_grouped_down_fitq_wmma_acc_i32");
	CHECK(loader.names[kSymFitqA8] == "matmul_fitq_wmma_a8");
	CHECK(loader.names[kSymFitqA8 + 1u] == "moe_grouped_gate_up_fitq_wmma_a8");
	CHECK(loader.names[kSymFitqA8 + 2u] == "moe_grouped_down_fitq_wmma_a8");
	CHECK(loader.names[kSymAwqGptq] == "matmul_awq_gptq_gemv");
	CHECK(loader.names[kSymAwqGptq + 1u] == "matmul_awq_gptq_wmma");
	CHECK(loader.names[kSymAwqGptq + 2u] == "moe_gate_up_swiglu_awq_gptq");
	CHECK(loader.names[kSymAwqGptq + 3u] == "moe_down_weighted_reduce_awq_gptq");
	CHECK(loader.names[kSymAwqGptq + 4u] == "moe_grouped_gate_up_swiglu_awq_gptq_wmma");
	CHECK(loader.names[kSymAwqGptq + 5u] == "moe_grouped_down_awq_gptq_wmma");

	cap.loader = &loader;

	/* 1. embed_lookup_mlx with independent F16 scales & BF16 biases */
	{
		HipWeight emb{};
		emb.format = WeightFormat::MlxAffine;
		emb.type = GgmlType::Unknown;
		emb.n_planes = 3u;
		emb.bits = 4u;
		emb.group_size = 64u;
		emb.plane_dtypes[0] = PlaneDtype::U32;
		emb.plane_dtypes[1] = PlaneDtype::F16;
		emb.plane_dtypes[2] = PlaneDtype::BF16;
		emb.bufs[0] = fake_ptr(0x1000u);
		emb.bufs[1] = fake_ptr(0x2000u);
		emb.bufs[2] = fake_ptr(0x3000u);
		emb.row_bytes[0] = 64u; /* 128 * 4 / 8 */
		emb.row_bytes[1] = 4u;  /* 2 * 2B F16 */
		emb.row_bytes[2] = 4u;  /* 2 * 2B BF16 */
		emb.K = 128u;
		emb.R = 64u;

		cap.mode = 1;
		CHECK(reg.launch_embed(lc, emb, nullptr, fake_ptr(0x4000u), 1u, 128u, 7) == 0);
		CHECK(cap.fn_name == "embed_lookup_mlx");
		CHECK(cap.gx == 1u && cap.gy == 1u && cap.bx == 256u);
		CHECK(cap.ptrs[0] == 0x1000u && cap.ptrs[1] == 0x2000u && cap.ptrs[2] == 0x3000u);
		CHECK(cap.ptrs[3] == reinterpret_cast<uintptr_t>(&dummy_sentinel));
		CHECK(cap.ptrs[4] == 0x4000u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 128u && cap.u32s[2] == 4u &&
		      cap.u32s[3] == 64u);
		CHECK(cap.u32s[4] == static_cast<uint32_t>(PlaneDtype::F16));
		CHECK(cap.u32s[5] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[6] == 64u && cap.u32s[7] == 4u && cap.u32s[8] == 4u);
		CHECK(cap.single_tok == 7);
	}

	/* 2. All 18 (bits, group_size) pairs across embed_lookup_mlx, matmul_mlx_q*, moe_gate_up, moe_down */
	for (const auto &vs : kVariants) {
		const uint32_t K = 256u, R = 17u;
		HipWeight w{};
		w.format = WeightFormat::MlxAffine;
		w.n_planes = 3u;
		w.bits = vs.bits;
		w.group_size = vs.gs;
		w.plane_dtypes[0] = PlaneDtype::U32;
		w.plane_dtypes[1] = vs.s_dt;
		w.plane_dtypes[2] = vs.b_dt;
		w.bufs[0] = fake_ptr(0x1100u);
		w.bufs[1] = fake_ptr(0x1200u);
		w.bufs[2] = fake_ptr(0x1300u);
		w.row_bytes[0] = (K >> 5) * vs.bits * 4u;
		w.row_bytes[1] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.s_dt));
		w.row_bytes[2] = (K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(vs.b_dt));
		w.K = K;
		w.R = R;

		cap.mode = 1;
		CHECK(reg.launch_embed(lc, w, fake_ptr(0xA000u), fake_ptr(0xC000u), 2u, K, -1) ==
		      0);
		CHECK(cap.fn_name == "embed_lookup_mlx");
		CHECK(cap.u32s[0] == 2u && cap.u32s[1] == K && cap.u32s[2] == vs.bits &&
		      cap.u32s[3] == vs.gs);
		CHECK(cap.u32s[6] == w.row_bytes[0] && cap.u32s[7] == w.row_bytes[1] &&
		      cap.u32s[8] == w.row_bytes[2]);
		CHECK(cap.single_tok == -1);

		cap.mode = 2;
		auto matmul_params_ok = [&]() -> bool {
			return cap.ptrs[1] == 0x1100u && cap.ptrs[2] == 0x1200u &&
			       cap.ptrs[3] == 0x1300u && cap.ptrs[4] == 0xB000u &&
			       cap.u32s[9] == 1u && cap.u32s[3] == vs.gs &&
			       cap.u32s[4] == static_cast<uint32_t>(vs.s_dt) &&
			       cap.u32s[5] == static_cast<uint32_t>(vs.b_dt) &&
			       cap.u32s[6] == w.row_bytes[0] && cap.u32s[7] == w.row_bytes[1] &&
			       cap.u32s[8] == w.row_bytes[2];
		};
		/* Prefill nt=10 with bias on the explicit scalar path (nt >= kWmmaMinTokens defaults to *_wmma) */
		HipQuantLaunchCtx lc_scalar = lc;
		lc_scalar.matmul_path = MatmulPath::Scalar;
		CHECK(reg.launch_matmul(lc_scalar, fake_ptr(0xA000u), 10u, w, fake_ptr(0xB000u),
		                        fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == vs.matmul_name);
		CHECK(cap.gx == (R + 3u) / 4u && cap.gy == 2u && cap.bx == 128u);
		CHECK(matmul_params_ok());

		/* The same prefill on the default (Auto) path takes the matrix-core kernel: 64x64 output tiles, same ABI */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 10u, w, fake_ptr(0xB000u),
		                        fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == std::string(vs.matmul_name) + "_wmma");
		CHECK(cap.gx == (R + 63u) / 64u && cap.gy == 1u && cap.gz == 1u && cap.bx == 128u);
		CHECK(matmul_params_ok());

		/* Decode nt=1 without bias -> dummy_buf & has_bias==0 */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) ==
		      0);
		CHECK(cap.fn_name == vs.matmul_name && cap.gy == 1u);
		CHECK(cap.ptrs[4] == reinterpret_cast<uintptr_t>(&dummy_sentinel) &&
		      cap.u32s[9] == 0u && cap.u32s[3] == vs.gs);

		/* MoE gate+up same-variant (both split and fused_gate_up) */
		HipExpertWeight g{}, u{}, d{};
		g.format = u.format = d.format = WeightFormat::MlxAffine;
		g.n_planes = u.n_planes = d.n_planes = 3u;
		g.bits = u.bits = d.bits = vs.bits;
		g.group_size = u.group_size = d.group_size = vs.gs;
		g.plane_dtypes[0] = u.plane_dtypes[0] = d.plane_dtypes[0] = PlaneDtype::U32;
		g.plane_dtypes[1] = d.plane_dtypes[1] = vs.s_dt;
		g.plane_dtypes[2] = d.plane_dtypes[2] = vs.b_dt;
		u.plane_dtypes[1] = vs.b_dt; /* flipped vs gate to verify independent up dtypes */
		u.plane_dtypes[2] = vs.s_dt;
		g.bufs[0] = fake_ptr(0x2100u);
		g.bufs[1] = fake_ptr(0x2200u);
		g.bufs[2] = fake_ptr(0x2300u);
		u.bufs[0] = fake_ptr(0x3100u);
		u.bufs[1] = fake_ptr(0x3200u);
		u.bufs[2] = fake_ptr(0x3300u);
		d.bufs[0] = fake_ptr(0x4100u);
		d.bufs[1] = fake_ptr(0x4200u);
		d.bufs[2] = fake_ptr(0x4300u);
		for (int p = 0; p < 3; p++) {
			g.row_bytes[p] = w.row_bytes[p];
			d.row_bytes[p] = w.row_bytes[p];
		}
		u.row_bytes[0] = w.row_bytes[0];
		u.row_bytes[1] =
			(K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(u.plane_dtypes[1]));
		u.row_bytes[2] =
			(K / vs.gs) * static_cast<uint32_t>(plane_dtype_bytes(u.plane_dtypes[2]));
		for (int p = 0; p < 3; p++) {
			g.expert_stride[p] = static_cast<uint64_t>(g.row_bytes[p]) * 128u;
			u.expert_stride[p] = static_cast<uint64_t>(u.row_bytes[p]) * 128u;
			d.expert_stride[p] = static_cast<uint64_t>(d.row_bytes[p]) * 256u;
		}
		g.K = u.K = d.K = K;
		g.R = u.R = 128u;
		d.R = 256u;
		g.n_local = u.n_local = d.n_local = 2u;

		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, fake_ptr(0x6000u),
		                             fake_ptr(0x7000u), 2u, K, 128u, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == vs.moe_gu_name);
		CHECK(cap.gx == 32u && cap.gy == 4u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x2100u && cap.ptrs[2] == 0x2200u && cap.ptrs[3] == 0x2300u);
		CHECK(cap.ptrs[4] == 0x3100u && cap.ptrs[5] == 0x3200u && cap.ptrs[6] == 0x3300u);
		CHECK(cap.u32s[6] == vs.gs && cap.u32s[7] == vs.gs);
		CHECK(cap.u32s[8] == static_cast<uint32_t>(vs.s_dt));
		CHECK(cap.u32s[9] == static_cast<uint32_t>(vs.b_dt));
		CHECK(cap.u32s[10] == static_cast<uint32_t>(u.plane_dtypes[1]));
		CHECK(cap.u32s[11] == static_cast<uint32_t>(u.plane_dtypes[2]));
		CHECK(cap.u32s.back() == 0u); /* split: up_row_offset == 0 */

		/* Fused gate+up sets up_row_offset == d_ff_exp and requires 2*d_ff_exp expert stride */
		HipExpertWeight g_fused = g;
		g_fused.R = 256u;
		for (int p = 0; p < 3; p++)
			g_fused.expert_stride[p] =
				static_cast<uint64_t>(g_fused.row_bytes[p]) * 256u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_fused, g_fused, true,
		                             fake_ptr(0x6000u), fake_ptr(0x7000u), 2u, K, 128u, 2u,
		                             1u, 3u) == 0);
		CHECK(cap.fn_name == vs.moe_gu_name);
		CHECK(cap.u32s[6] == vs.gs && cap.u32s[7] == vs.gs);
		CHECK(cap.u32s.back() == 128u);

		/* MoE down */
		cap.mode = 5;
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), d, fake_ptr(0x6000u),
		                          fake_ptr(0x8000u), fake_ptr(0x9000u), 2u, 256u, K, 2u, 1u,
		                          3u) == 0);
		CHECK(cap.fn_name == vs.moe_dn_name);
		CHECK(cap.gx == 64u && cap.gy == 2u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x4100u && cap.ptrs[2] == 0x4200u && cap.ptrs[3] == 0x4300u);
		CHECK(cap.u32s[6] == vs.gs);
		CHECK(cap.u32s[7] == static_cast<uint32_t>(vs.s_dt));
		CHECK(cap.u32s[8] == static_cast<uint32_t>(vs.b_dt));
		CHECK(cap.u64s[0] == d.expert_stride[0] && cap.u64s[1] == d.expert_stride[1] &&
		      cap.u64s[2] == d.expert_stride[2]);
	}

	/* 3. MLX MoE gate+up mixed-precision & matmul_mlx_blocks (3-bit & 6-bit):
	 *    - same bits + differing group_size -> specialized moe_gate_up_swiglu_mlx_q<BITS>
	 *    - differing bits -> moe_gate_up_swiglu_mlx_generic
	 */
	{
		HipExpertWeight g{}, u{};
		g.format = u.format = WeightFormat::MlxAffine;
		g.n_planes = u.n_planes = 3u;
		g.bits = 3u;
		g.group_size = 32u;
		u.bits = 3u;
		u.group_size = 128u;
		g.plane_dtypes[0] = u.plane_dtypes[0] = PlaneDtype::U32;
		g.plane_dtypes[1] = PlaneDtype::F16;
		g.plane_dtypes[2] = PlaneDtype::BF16;
		u.plane_dtypes[1] = PlaneDtype::BF16;
		u.plane_dtypes[2] = PlaneDtype::F32;
		g.bufs[0] = fake_ptr(0x5100u);
		g.bufs[1] = fake_ptr(0x5200u);
		g.bufs[2] = fake_ptr(0x5300u);
		u.bufs[0] = fake_ptr(0x6100u);
		u.bufs[1] = fake_ptr(0x6200u);
		u.bufs[2] = fake_ptr(0x6300u);
		g.row_bytes[0] = (128u >> 5) * 3u * 4u;
		g.row_bytes[1] = 4u * 2u;
		g.row_bytes[2] = 4u * 2u;
		u.row_bytes[0] = (128u >> 5) * 3u * 4u;
		u.row_bytes[1] = 1u * 2u;
		u.row_bytes[2] = 1u * 4u;
		for (int p = 0; p < 3; p++) {
			g.expert_stride[p] = static_cast<uint64_t>(g.row_bytes[p]) * 64u;
			u.expert_stride[p] = static_cast<uint64_t>(u.row_bytes[p]) * 64u;
		}
		g.K = u.K = 128u;
		g.R = u.R = 64u;
		g.n_local = u.n_local = 2u;

		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x10u), g, u, false, fake_ptr(0x20u),
		                             fake_ptr(0x30u), 1u, 128u, 64u, 2u, 0u, 2u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_mlx_q3");
		CHECK(cap.u32s[6] == 32u && cap.u32s[7] == 128u);

		/* Differing bits (Q4_G64 + Q8_G32 and Q3_G32 + Q5_G64) dispatch to generic fallback */
		g.bits = 4u;
		g.group_size = 64u;
		u.bits = 8u;
		u.group_size = 32u;
		g.row_bytes[0] = 64u;
		g.row_bytes[1] = 4u;
		g.row_bytes[2] = 4u;
		u.row_bytes[0] = 128u;
		u.row_bytes[1] = 8u;
		u.row_bytes[2] = 16u;
		for (int p = 0; p < 3; p++) {
			g.expert_stride[p] = static_cast<uint64_t>(g.row_bytes[p]) * 64u;
			u.expert_stride[p] = static_cast<uint64_t>(u.row_bytes[p]) * 64u;
		}

		cap.mode = 4;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x10u), g, u, false, fake_ptr(0x20u),
		                             fake_ptr(0x30u), 1u, 128u, 64u, 2u, 0u, 2u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_mlx_generic");
		CHECK(cap.u32s[6] == 4u && cap.u32s[7] == 64u && cap.u32s[8] == 8u &&
		      cap.u32s[9] == 32u);
		CHECK(cap.u32s[10] == static_cast<uint32_t>(PlaneDtype::F16));
		CHECK(cap.u32s[11] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[12] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[13] == static_cast<uint32_t>(PlaneDtype::F32));

		/* matmul_mlx_blocks (HeadScreen) for 3-bit and 6-bit MLX lm_head */
		for (const uint32_t blk_bits : {3u, 6u}) {
			const uint32_t gs = (blk_bits == 3u) ? 32u : 64u;
			HipWeight lm{};
			lm.format = WeightFormat::MlxAffine;
			lm.n_planes = 3u;
			lm.bits = blk_bits;
			lm.group_size = gs;
			lm.plane_dtypes[0] = PlaneDtype::U32;
			lm.plane_dtypes[1] = PlaneDtype::F16;
			lm.plane_dtypes[2] = PlaneDtype::BF16;
			lm.bufs[0] = fake_ptr(0x1100u);
			lm.bufs[1] = fake_ptr(0x1200u);
			lm.bufs[2] = fake_ptr(0x1300u);
			lm.K = 256u;
			lm.R = 512u;
			lm.row_bytes[0] = (lm.K >> 5) * blk_bits * 4u;
			lm.row_bytes[1] = (lm.K / gs) * 2u;
			lm.row_bytes[2] = (lm.K / gs) * 2u;

			cap.mode = 6;
			CHECK(reg.launch_matmul_blocks(lc, fake_ptr(0xA000u), 2u, lm,
			                               fake_ptr(0xC000u), 2048u, 4u,
			                               fake_ptr(0xD100u), fake_ptr(0xD200u),
			                               fake_ptr(0xD300u), 16u, true) == 0);
			CHECK(cap.fn_name == "matmul_mlx_blocks");
			CHECK(cap.gx == 16u * 32u && cap.gy == 2u && cap.bx == 128u);
			CHECK(cap.u32s[3] == blk_bits && cap.u32s[4] == gs);
			CHECK(cap.u32s[7] == lm.row_bytes[0]);
			CHECK(cap.u32s[13] == 1u); /* use_ids */
		}

		/* Cross-format (GgmlBlock + MlxAffine) must fail with -ENOTSUP */
		HipExpertWeight gg{};
		gg.format = WeightFormat::GgmlBlock;
		gg.type = GgmlType::Q4_0;
		gg.n_planes = 1u;
		gg.bufs[0] = fake_ptr(0x7100u);
		gg.row_bytes[0] = 72u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x10u), gg, u, false, fake_ptr(0x20u),
		                             fake_ptr(0x30u), 1u, 128u, 64u, 2u, 0u,
		                             2u) == -ENOTSUP);
	}

	test_hip_quant_registry_dispatch(rig);
}

} /* namespace cinder::hip_mock_test */
