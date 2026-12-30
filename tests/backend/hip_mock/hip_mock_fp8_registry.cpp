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

namespace cinder::hip_mock_test
{

void test_hip_fp8_quant_registry()
{
	struct MockLoader {
		std::vector<std::string> names;
		std::unordered_map<hipFunction_t, std::string> fn_to_name;
		int fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		hipFunction_t handle =
			reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		ml.fn_to_name[handle] = name;
		out = handle;
		return 0;
	};

	struct Fp8Capture {
		const MockLoader *loader = nullptr;
		std::string fn_name;
		unsigned int gx = 0u, gy = 0u, gz = 0u;
		unsigned int bx = 0u, by = 0u, bz = 0u;
		unsigned int shared_bytes = 0u;
		std::vector<uintptr_t> ptrs;
		std::vector<uint32_t> u32s;
		std::vector<uint64_t> u64s;
		int32_t single_tok = -1;
		int mode = 0; /* 1=embed, 2=matmul, 3=moe_gu, 4=moe_dn */
	};
	auto capture_launch = [](void *ctx, hipFunction_t fn, unsigned int gx, unsigned int gy,
	                         unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
	                         unsigned int shared_bytes, void **params) -> int {
		auto &cap = *static_cast<Fp8Capture *>(ctx);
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
		if (cap.mode == 1) { /* embed_lookup_fp8 */
			for (int i = 0; i < 4; i++)
				cap.ptrs.push_back(get_ptr(i));
			for (int i = 4; i < 13; i++)
				cap.u32s.push_back(get_u32(i));
			cap.single_tok = *static_cast<const int32_t *>(params[13]);
		} else if (cap.mode == 2) { /* matmul_fp8_{gemv,gemm} */
			for (int i = 0; i < 5; i++)
				cap.ptrs.push_back(get_ptr(i));
			for (int i = 5; i < 16; i++)
				cap.u32s.push_back(get_u32(i));
		} else if (cap.mode == 3) { /* moe_gate_up_swiglu_fp8 */
			for (int i = 0; i < 7; i++)
				cap.ptrs.push_back(get_ptr(i));
			for (int i = 7; i < 26; i++)
				cap.u32s.push_back(get_u32(i));
			for (int i = 26; i < 30; i++)
				cap.u64s.push_back(get_u64(i));
		} else if (cap.mode == 4) { /* moe_down_weighted_reduce_fp8 */
			for (int i = 0; i < 6; i++)
				cap.ptrs.push_back(get_ptr(i));
			for (int i = 6; i < 18; i++)
				cap.u32s.push_back(get_u32(i));
			for (int i = 18; i < 20; i++)
				cap.u64s.push_back(get_u64(i));
		}
		return 0;
	};

	auto fake_ptr = [](uintptr_t v) -> void * { return reinterpret_cast<void *>(v); };
	Fp8Capture cap{};
	int dummy_sentinel = 0;
	HipQuantLaunchCtx lc{};
	lc.ctx = &cap;
	lc.dummy_buf = &dummy_sentinel;
	lc.launch_kernel = capture_launch;

	HipQuantRegistry reg;

	/* 1. Rollback check for each of the 11 FP8 symbols */
	for (int fail_idx = static_cast<int>(kSymFp8); fail_idx < static_cast<int>(kSymExl3);
	     fail_idx++) {
		MockLoader fl;
		fl.fail_at = fail_idx;
		CHECK(reg.load_functions(&fl, mock_get_fn) == -ENOENT);
		cap.loader = &fl;

		/* Both prior GGML handles and partial FP8 handles must be cleared */
		HipWeight gg{};
		gg.format = WeightFormat::GgmlBlock;
		gg.type = GgmlType::F32;
		gg.n_planes = 1u;
		gg.bufs[0] = fake_ptr(0x10u);
		gg.row_bytes[0] = 64u * 4u;
		gg.K = 64u;
		gg.R = 8u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0x20u), 1u, gg, nullptr, fake_ptr(0x30u)) ==
		      -EINVAL);

		HipWeight fw{};
		fw.format = WeightFormat::Fp8Block2D;
		fw.type = GgmlType::Unknown;
		fw.n_planes = 2u;
		fw.bits = 8u;
		fw.plane_dtypes[0] = PlaneDtype::F8E4M3;
		fw.plane_layouts[0] = PlaneLayout::RowMajor;
		fw.plane_dtypes[1] = PlaneDtype::F32;
		fw.plane_layouts[1] = PlaneLayout::InputVec;
		fw.bufs[0] = fake_ptr(0x100u);
		fw.bufs[1] = fake_ptr(0x200u);
		fw.row_bytes[0] = 64u;
		fw.row_bytes[1] = 4u;
		fw.K = 64u;
		fw.R = 8u;
		CHECK(reg.launch_embed(lc, fw, nullptr, fake_ptr(0x300u), 1u, 64u, 0) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0x20u), 1u, fw, nullptr, fake_ptr(0x30u)) ==
		      -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0x20u), 4u, fw, nullptr, fake_ptr(0x30u)) ==
		      -EINVAL);
	}

	/* Load all 165 symbols cleanly */
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.loader = &loader;

	/* 2. validate_bundle() positive & negative cases (2D + 3D experts) */
	{
		const PlaneDtype float_dts[3] = {PlaneDtype::F32, PlaneDtype::BF16,
		                                 PlaneDtype::F16};
		for (PlaneDtype sdt : float_dts) {
			const uint32_t se = static_cast<uint32_t>(plane_dtype_bytes(sdt));

			/* Tiled2D non-power-of-two K=195, R=130, tile_r=64, tile_k=64 -> sk=4, sr=3 */
			WeightBundle wb_t2d{};
			wb_t2d.format = WeightFormat::Fp8Block2D;
			wb_t2d.ggml_type = GgmlType::Unknown;
			wb_t2d.n_planes = 2u;
			wb_t2d.bits = 8u;
			wb_t2d.planes[0].dtype = PlaneDtype::F8E4M3;
			wb_t2d.planes[0].layout = PlaneLayout::RowMajor;
			wb_t2d.planes[0].row_bytes = 195u;
			wb_t2d.planes[1].dtype = sdt;
			wb_t2d.planes[1].layout = PlaneLayout::Tiled2D;
			wb_t2d.planes[1].tile_r = 64u;
			wb_t2d.planes[1].tile_k = 64u;
			wb_t2d.planes[1].row_bytes = 4u * se;
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, true) == 0);

			/* 2D Tiled2D with valid tile_row_phase=19 -> OK on 2D, rejected on 3D expert */
			wb_t2d.planes[1].tile_row_phase = 19u;
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, true) == -EINVAL);

			/* tile_row_phase >= tile_r rejected */
			wb_t2d.planes[1].tile_row_phase = 64u;
			CHECK(reg.validate_bundle(wb_t2d, 195u, 130u, false) == -EINVAL);
			wb_t2d.planes[1].tile_row_phase = 0u;

			/* OutputVec */
			WeightBundle wb_ov = wb_t2d;
			wb_ov.planes[1].layout = PlaneLayout::OutputVec;
			wb_ov.planes[1].row_bytes = se;
			CHECK(reg.validate_bundle(wb_ov, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_ov, 195u, 130u, true) == 0);

			/* InputVec (per-expert & shared expert_stride == 0) */
			WeightBundle wb_iv = wb_t2d;
			wb_iv.planes[1].layout = PlaneLayout::InputVec;
			wb_iv.planes[1].row_bytes = se;
			wb_iv.planes[1].expert_stride = 0u; /* shared across experts */
			CHECK(reg.validate_bundle(wb_iv, 195u, 130u, false) == 0);
			CHECK(reg.validate_bundle(wb_iv, 195u, 130u, true) == 0);
			wb_iv.planes[1].expert_stride = se; /* per-expert */
			CHECK(reg.validate_bundle(wb_iv, 195u, 130u, true) == 0);
		}

		/* PlaneDtype::E8M0 Tiled2D(1, 32) (mxfp8) 2D + 3D expert validation */
		{
			WeightBundle wb_mx8{};
			wb_mx8.format = WeightFormat::Fp8Block2D;
			wb_mx8.ggml_type = GgmlType::Unknown;
			wb_mx8.n_planes = 2u;
			wb_mx8.bits = 8u;
			wb_mx8.planes[0].dtype = PlaneDtype::F8E4M3;
			wb_mx8.planes[0].layout = PlaneLayout::RowMajor;
			wb_mx8.planes[0].row_bytes = 128u;
			wb_mx8.planes[0].nbytes = 64u * 128u;
			wb_mx8.planes[1].dtype = PlaneDtype::E8M0;
			wb_mx8.planes[1].layout = PlaneLayout::Tiled2D;
			wb_mx8.planes[1].tile_r = 1u;
			wb_mx8.planes[1].tile_k = 32u;
			wb_mx8.planes[1].row_bytes = 4u;
			wb_mx8.planes[1].nbytes = 64u * 4u;
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, false) == 0);
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, true) == 0);

			wb_mx8.planes[1].row_bytes = 2u;
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, false) == -EINVAL);
			wb_mx8.planes[1].row_bytes = 4u;
			wb_mx8.planes[1].nbytes = 64u * 4u - 1u;
			CHECK(reg.validate_bundle(wb_mx8, 128u, 64u, false) == -EINVAL);
		}

		/* Negative validate_bundle checks */
		WeightBundle bad{};
		bad.format = WeightFormat::Fp8Block2D;
		bad.ggml_type = GgmlType::Unknown;
		bad.n_planes = 2u;
		bad.bits = 8u;
		bad.planes[0].dtype = PlaneDtype::F8E4M3;
		bad.planes[0].layout = PlaneLayout::RowMajor;
		bad.planes[0].row_bytes = 128u;
		bad.planes[1].dtype = PlaneDtype::F32;
		bad.planes[1].layout = PlaneLayout::Tiled2D;
		bad.planes[1].tile_r = 64u;
		bad.planes[1].tile_k = 64u;
		bad.planes[1].row_bytes = 8u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == 0);

		/* Wrong GgmlType */
		bad.ggml_type = GgmlType::F16;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.ggml_type = GgmlType::Unknown;

		/* Wrong n_planes & bits */
		bad.n_planes = 1u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.n_planes = 2u;
		bad.bits = 4u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.bits = 8u;

		/* Wrong plane 0 dtype / layout / row_bytes / tile_row_phase */
		bad.planes[0].dtype = PlaneDtype::U8;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].dtype = PlaneDtype::F8E4M3;
		bad.planes[0].layout = PlaneLayout::Tiled2D;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].layout = PlaneLayout::RowMajor;
		bad.planes[0].row_bytes = 120u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].row_bytes = 128u;
		bad.planes[0].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[0].tile_row_phase = 0u;

		/* Bad scale dtype / layout / tile dims / row_bytes / nbytes / expert_stride */
		bad.planes[1].dtype = PlaneDtype::U8;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].dtype = PlaneDtype::F32;
		bad.planes[1].layout = PlaneLayout::OpaqueBlob;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].layout = PlaneLayout::Tiled2D;
		bad.planes[1].tile_r = 0u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].tile_r = 64u;
		bad.planes[1].tile_k = 0u;
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].tile_k = 64u;
		bad.planes[1].row_bytes = 12u; /* expected 2 * 4 = 8 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].row_bytes = 8u;
		bad.planes[1].nbytes = 12u; /* needs 2 * 8 = 16 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
		bad.planes[1].nbytes = 0u;
		bad.planes[1].expert_stride = 14u; /* misaligned & too small for F32 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, true) == -EINVAL);
		bad.planes[1].expert_stride = 0u;
		bad.planes[1].layout = PlaneLayout::OutputVec;
		bad.planes[1].row_bytes = 4u;
		bad.planes[1].tile_row_phase = 1u; /* OutputVec must have phase == 0 */
		CHECK(reg.validate_bundle(bad, 128u, 128u, false) == -EINVAL);
	}

	/* 3. Direct mock dispatch: launch_embed (Tiled2D single-tok & multi-tok, OutputVec, InputVec) */
	{
		HipWeight emb{};
		emb.format = WeightFormat::Fp8Block2D;
		emb.type = GgmlType::Unknown;
		emb.n_planes = 2u;
		emb.bits = 8u;
		emb.plane_dtypes[0] = PlaneDtype::F8E4M3;
		emb.plane_layouts[0] = PlaneLayout::RowMajor;
		emb.plane_dtypes[1] = PlaneDtype::BF16;
		emb.plane_layouts[1] = PlaneLayout::Tiled2D;
		emb.bufs[0] = fake_ptr(0x1000u);
		emb.bufs[1] = fake_ptr(0x2000u);
		emb.row_bytes[0] = 195u;
		emb.row_bytes[1] = 8u; /* ceil(195/64)=4 * 2B BF16 */
		emb.tile_r[1] = 64u;
		emb.tile_k[1] = 64u;
		emb.tile_row_phase[1] = 3u;
		emb.K = 195u;
		emb.R = 128u;

		cap.mode = 1;
		CHECK(reg.launch_embed(lc, emb, nullptr, fake_ptr(0x4000u), 1u, 195u, 7) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8");
		CHECK(cap.gx == 1u && cap.gy == 1u && cap.bx == 256u);
		CHECK(cap.ptrs[0] == 0x1000u && cap.ptrs[1] == 0x2000u);
		CHECK(cap.ptrs[2] == reinterpret_cast<uintptr_t>(&dummy_sentinel));
		CHECK(cap.ptrs[3] == 0x4000u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 195u);
		CHECK(cap.u32s[2] == static_cast<uint32_t>(PlaneDtype::BF16));
		CHECK(cap.u32s[3] == 2u); /* Tiled2D */
		CHECK(cap.u32s[4] == 195u && cap.u32s[5] == 64u && cap.u32s[6] == 64u);
		CHECK(cap.u32s[7] == 4u && cap.u32s[8] == 3u);
		CHECK(cap.single_tok == 7);

		/* Multi-token embed with token_ids buffer */
		CHECK(reg.launch_embed(lc, emb, fake_ptr(0x3000u), fake_ptr(0x4000u), 3u, 195u,
		                       -1) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8" && cap.gx == 3u && cap.ptrs[2] == 0x3000u &&
		      cap.single_tok == -1);

		/* E8M0 Tiled2D(1, 32) embed lookup (single token + token_ids_buf) */
		HipWeight emb_mx8{};
		emb_mx8.format = WeightFormat::Fp8Block2D;
		emb_mx8.type = GgmlType::Unknown;
		emb_mx8.n_planes = 2u;
		emb_mx8.bits = 8u;
		emb_mx8.plane_dtypes[0] = PlaneDtype::F8E4M3;
		emb_mx8.plane_layouts[0] = PlaneLayout::RowMajor;
		emb_mx8.plane_dtypes[1] = PlaneDtype::E8M0;
		emb_mx8.plane_layouts[1] = PlaneLayout::Tiled2D;
		emb_mx8.bufs[0] = fake_ptr(0x1800u);
		emb_mx8.bufs[1] = fake_ptr(0x2800u);
		emb_mx8.row_bytes[0] = 128u;
		emb_mx8.row_bytes[1] = 4u;
		emb_mx8.tile_r[1] = 1u;
		emb_mx8.tile_k[1] = 32u;
		emb_mx8.K = 128u;
		emb_mx8.R = 64u;
		CHECK(reg.launch_embed(lc, emb_mx8, nullptr, fake_ptr(0x4800u), 1u, 128u, 5) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8" && cap.gx == 1u && cap.bx == 256u);
		CHECK(cap.ptrs[0] == 0x1800u && cap.ptrs[1] == 0x2800u);
		CHECK(cap.ptrs[2] == reinterpret_cast<uintptr_t>(&dummy_sentinel) &&
		      cap.ptrs[3] == 0x4800u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 128u);
		CHECK(cap.u32s[2] == static_cast<uint32_t>(PlaneDtype::E8M0));
		CHECK(cap.u32s[3] == 2u && cap.u32s[4] == 128u);
		CHECK(cap.u32s[5] == 1u && cap.u32s[6] == 32u && cap.u32s[7] == 4u &&
		      cap.u32s[8] == 0u);
		CHECK(cap.single_tok == 5);

		CHECK(reg.launch_embed(lc, emb_mx8, fake_ptr(0x3800u), fake_ptr(0x4800u), 4u, 128u,
		                       -1) == 0);
		CHECK(cap.fn_name == "embed_lookup_fp8" && cap.gx == 4u && cap.ptrs[2] == 0x3800u &&
		      cap.u32s[2] == static_cast<uint32_t>(PlaneDtype::E8M0) &&
		      cap.single_tok == -1);

		/* Null-pointer launcher guards on launch_embed */
		CHECK(reg.launch_embed(lc, emb, nullptr, fake_ptr(0x4000u), 2u, 195u, -1) ==
		      -EINVAL);
		CHECK(reg.launch_embed(lc, emb, fake_ptr(0x3000u), nullptr, 2u, 195u, -1) ==
		      -EINVAL);
		CHECK(reg.launch_embed(lc, emb, nullptr, nullptr, 1u, 195u, 0) == -EINVAL);
	}

	/* 4. Direct mock dispatch: launch_matmul (n_tokens=1 -> GEMV, n_tokens=5 -> GEMM, tile_row_phase>0) */
	{
		HipWeight w{};
		w.format = WeightFormat::Fp8Block2D;
		w.type = GgmlType::Unknown;
		w.n_planes = 2u;
		w.bits = 8u;
		w.plane_dtypes[0] = PlaneDtype::F8E4M3;
		w.plane_layouts[0] = PlaneLayout::RowMajor;
		w.plane_dtypes[1] = PlaneDtype::F32;
		w.plane_layouts[1] = PlaneLayout::Tiled2D;
		w.bufs[0] = fake_ptr(0x1100u);
		w.bufs[1] = fake_ptr(0x1200u);
		w.row_bytes[0] = 195u;
		w.row_bytes[1] = 16u; /* ceil(195/64)=4 * 4B F32 */
		w.tile_r[1] = 64u;
		w.tile_k[1] = 64u;
		w.tile_row_phase[1] = 19u;
		w.K = 195u;
		w.R = 130u;

		cap.mode = 2;
		/* Decode n_tokens=1 without bias -> matmul_fp8_gemv */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) ==
		      0);
		CHECK(cap.fn_name == "matmul_fp8_gemv");
		CHECK(cap.gx == (130u + 3u) / 4u && cap.gy == 1u && cap.bx == 128u);
		CHECK(cap.ptrs[0] == 0xA000u && cap.ptrs[1] == 0x1100u && cap.ptrs[2] == 0x1200u);
		CHECK(cap.ptrs[3] == reinterpret_cast<uintptr_t>(&dummy_sentinel) &&
		      cap.ptrs[4] == 0xC000u);
		CHECK(cap.u32s[0] == 1u && cap.u32s[1] == 195u && cap.u32s[2] == 130u);
		CHECK(cap.u32s[3] == static_cast<uint32_t>(PlaneDtype::F32) && cap.u32s[4] == 2u);
		CHECK(cap.u32s[5] == 195u && cap.u32s[6] == 64u && cap.u32s[7] == 64u);
		CHECK(cap.u32s[8] == 4u && cap.u32s[9] == 19u && cap.u32s[10] == 0u);

		/* Prefill n_tokens=5 with bias -> matmul_fp8_gemm, gy = ceil(5/4) = 2 */
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 5u, w, fake_ptr(0xB000u),
		                        fake_ptr(0xC000u)) == 0);
		CHECK(cap.fn_name == "matmul_fp8_gemm");
		CHECK(cap.gx == (130u + 3u) / 4u && cap.gy == 2u && cap.bx == 128u);
		CHECK(cap.ptrs[3] == 0xB000u && cap.u32s[0] == 5u && cap.u32s[9] == 19u &&
		      cap.u32s[10] == 1u);

		/* Invalid tile_row_phase >= tile_r rejected */
		w.tile_row_phase[1] = 64u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) ==
		      -EINVAL);
		w.tile_row_phase[1] = 0u;

		/* OutputVec & InputVec dispatch */
		w.plane_layouts[1] = PlaneLayout::OutputVec;
		w.plane_dtypes[1] = PlaneDtype::F16;
		w.row_bytes[1] = 2u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, fake_ptr(0xC000u)) ==
		      0);
		CHECK(cap.fn_name == "matmul_fp8_gemv" && cap.u32s[4] == 1u);

		w.plane_layouts[1] = PlaneLayout::InputVec;
		w.plane_dtypes[1] = PlaneDtype::BF16;
		w.row_bytes[1] = 2u;
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 2u, w, nullptr, fake_ptr(0xC000u)) ==
		      0);
		CHECK(cap.fn_name == "matmul_fp8_gemm" && cap.gy == 1u && cap.u32s[4] == 0u);

		/* Null-pointer launcher guards on launch_matmul */
		CHECK(reg.launch_matmul(lc, nullptr, 1u, w, nullptr, fake_ptr(0xC000u)) == -EINVAL);
		CHECK(reg.launch_matmul(lc, fake_ptr(0xA000u), 1u, w, nullptr, nullptr) == -EINVAL);
	}

	/* 5. Direct mock dispatch: launch_moe_gate_up (separate hetero, fused non-tile-multiple, shared InputVec) & launch_moe_down */
	{
		const uint32_t K = 128u, DFF = 70u;
		HipExpertWeight g{}, u{};
		g.format = u.format = WeightFormat::Fp8Block2D;
		g.type = u.type = GgmlType::Unknown;
		g.n_planes = u.n_planes = 2u;
		g.bits = u.bits = 8u;
		g.plane_dtypes[0] = u.plane_dtypes[0] = PlaneDtype::F8E4M3;
		g.plane_layouts[0] = u.plane_layouts[0] = PlaneLayout::RowMajor;
		g.row_bytes[0] = u.row_bytes[0] = K;
		g.expert_stride[0] = u.expert_stride[0] = static_cast<uint64_t>(DFF) * K;
		g.bufs[0] = fake_ptr(0x2100u);
		g.bufs[1] = fake_ptr(0x2200u);
		u.bufs[0] = fake_ptr(0x3100u);
		u.bufs[1] = fake_ptr(0x3200u);
		g.K = u.K = K;
		g.R = u.R = DFF;
		g.n_local = u.n_local = 2u;

		/* Gate: Tiled2D F32 (64x64 -> sr=2, sk=2); Up: OutputVec BF16 */
		g.plane_dtypes[1] = PlaneDtype::F32;
		g.plane_layouts[1] = PlaneLayout::Tiled2D;
		g.tile_r[1] = 64u;
		g.tile_k[1] = 64u;
		g.row_bytes[1] = 8u;
		g.expert_stride[1] = 2u * 8u;

		u.plane_dtypes[1] = PlaneDtype::BF16;
		u.plane_layouts[1] = PlaneLayout::OutputVec;
		u.row_bytes[1] = 2u;
		u.expert_stride[1] = static_cast<uint64_t>(DFF) * 2u;

		cap.mode = 3;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, fake_ptr(0x6000u),
		                             fake_ptr(0x7000u), 2u, K, DFF, 2u, 1u, 3u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_fp8");
		CHECK(cap.gx == (DFF + 3u) / 4u && cap.gy == 4u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x2100u && cap.ptrs[2] == 0x2200u);
		CHECK(cap.ptrs[3] == 0x3100u && cap.ptrs[4] == 0x3200u);
		CHECK(cap.u32s[6] == 0u); /* fused_gate_up == 0 */
		CHECK(cap.u32s[7] == static_cast<uint32_t>(PlaneDtype::F32) && cap.u32s[8] == 2u);
		CHECK(cap.u32s[13] == static_cast<uint32_t>(PlaneDtype::BF16) &&
		      cap.u32s[14] == 1u);
		CHECK(cap.u64s[0] == g.expert_stride[0] && cap.u64s[1] == g.expert_stride[1]);
		CHECK(cap.u64s[2] == u.expert_stride[0] && cap.u64s[3] == u.expert_stride[1]);

		/* Fused gate_up with non-tile-multiple DFF=70 -> req_rows=140 -> sr=ceil(140/64)=3 */
		HipExpertWeight g_fused = g;
		g_fused.R = 2u * DFF;
		g_fused.expert_stride[0] = static_cast<uint64_t>(2u * DFF) * K;
		g_fused.expert_stride[1] = 2u * 8u; /* only 2 tile rows -> must fail! */
		HipExpertWeight empty_up{};
		empty_up.format = WeightFormat::Unknown;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_fused, empty_up, true,
		                             fake_ptr(0x6000u), fake_ptr(0x7000u), 2u, K, DFF, 2u,
		                             1u, 3u) == -EINVAL);

		g_fused.expert_stride[1] = 3u * 8u; /* 3 tile rows -> succeeds */
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_fused, empty_up, true,
		                             fake_ptr(0x6000u), fake_ptr(0x7000u), 2u, K, DFF, 2u,
		                             1u, 3u) == 0);
		CHECK(cap.fn_name == "moe_gate_up_swiglu_fp8" && cap.u32s[6] == 1u);
		CHECK(cap.ptrs[3] == 0x2100u && cap.ptrs[4] == 0x2200u);

		/* Shared InputVec (expert_stride[1] == 0) */
		HipExpertWeight g_shared = g;
		g_shared.plane_layouts[1] = PlaneLayout::InputVec;
		g_shared.plane_dtypes[1] = PlaneDtype::F16;
		g_shared.row_bytes[1] = 2u;
		g_shared.expert_stride[1] = 0u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g_shared, g_shared, false,
		                             fake_ptr(0x6000u), fake_ptr(0x7000u), 1u, K, DFF, 2u,
		                             0u, 2u) == 0);
		CHECK(cap.u32s[8] == 0u && cap.u64s[1] == 0ull && cap.u64s[3] == 0ull);

		/* Cross-format (GgmlBlock + Fp8Block2D) rejected with -ENOTSUP */
		HipExpertWeight gg{};
		gg.format = WeightFormat::GgmlBlock;
		gg.type = GgmlType::F32;
		gg.n_planes = 1u;
		gg.bufs[0] = fake_ptr(0x8100u);
		gg.row_bytes[0] = K * 4u;
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), gg, u, false, fake_ptr(0x6000u),
		                             fake_ptr(0x7000u), 1u, K, DFF, 2u, 0u,
		                             2u) == -ENOTSUP);

		/* launch_moe_down with Tiled2D & shared InputVec (s_stride == 0) */
		HipExpertWeight dn{};
		dn.format = WeightFormat::Fp8Block2D;
		dn.type = GgmlType::Unknown;
		dn.n_planes = 2u;
		dn.bits = 8u;
		dn.plane_dtypes[0] = PlaneDtype::F8E4M3;
		dn.plane_layouts[0] = PlaneLayout::RowMajor;
		dn.row_bytes[0] = DFF;
		dn.expert_stride[0] = static_cast<uint64_t>(K) * DFF;
		dn.plane_dtypes[1] = PlaneDtype::F16;
		dn.plane_layouts[1] = PlaneLayout::Tiled2D;
		dn.tile_r[1] = 64u;
		dn.tile_k[1] = 64u;
		dn.row_bytes[1] = 4u;          /* ceil(70/64)=2 * 2B F16 */
		dn.expert_stride[1] = 2u * 4u; /* ceil(128/64)=2 * 4B */
		dn.bufs[0] = fake_ptr(0x4100u);
		dn.bufs[1] = fake_ptr(0x4200u);
		dn.K = DFF;
		dn.R = K;
		dn.n_local = 2u;

		cap.mode = 4;
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u),
		                          fake_ptr(0x8000u), fake_ptr(0x9000u), 3u, K, DFF, 2u, 1u,
		                          3u) == 0);
		CHECK(cap.fn_name == "moe_down_weighted_reduce_fp8");
		CHECK(cap.gx == (K + 3u) / 4u && cap.gy == 3u && cap.bx == 128u);
		CHECK(cap.ptrs[1] == 0x4100u && cap.ptrs[2] == 0x4200u);
		CHECK(cap.u32s[6] == static_cast<uint32_t>(PlaneDtype::F16) && cap.u32s[7] == 2u);
		CHECK(cap.u32s[8] == DFF && cap.u32s[9] == 64u && cap.u32s[10] == 64u &&
		      cap.u32s[11] == 2u);
		CHECK(cap.u64s[0] == dn.expert_stride[0] && cap.u64s[1] == dn.expert_stride[1]);

		/* Shared InputVec down expert (s_stride == 0) */
		dn.plane_layouts[1] = PlaneLayout::InputVec;
		dn.plane_dtypes[1] = PlaneDtype::F32;
		dn.row_bytes[1] = 4u;
		dn.expert_stride[1] = 0u;
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u),
		                          fake_ptr(0x8000u), fake_ptr(0x9000u), 2u, K, DFF, 2u, 0u,
		                          2u) == 0);
		CHECK(cap.u32s[7] == 0u && cap.u64s[1] == 0ull);

		/* Null-pointer & n_tokens*top_k overflow guards on launch_moe_gate_up and launch_moe_down */
		CHECK(reg.launch_moe_gate_up(lc, nullptr, g, u, false, fake_ptr(0x6000u),
		                             fake_ptr(0x7000u), 1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, nullptr,
		                             fake_ptr(0x7000u), 1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, fake_ptr(0x6000u),
		                             nullptr, 1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_gate_up(lc, fake_ptr(0x5000u), g, u, false, fake_ptr(0x6000u),
		                             fake_ptr(0x7000u), 0x80000000u, K, DFF, 2u, 0u,
		                             2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, nullptr, dn, fake_ptr(0x6000u), fake_ptr(0x8000u),
		                          fake_ptr(0x9000u), 1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, nullptr, fake_ptr(0x8000u),
		                          fake_ptr(0x9000u), 1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u), nullptr,
		                          fake_ptr(0x9000u), 1u, K, DFF, 2u, 0u, 2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u),
		                          fake_ptr(0x8000u), nullptr, 1u, K, DFF, 2u, 0u,
		                          2u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, fake_ptr(0x7000u), dn, fake_ptr(0x6000u),
		                          fake_ptr(0x8000u), fake_ptr(0x9000u), 0x80000000u, K, DFF,
		                          2u, 0u, 2u) == -EINVAL);
	}
}

} /* namespace cinder::hip_mock_test */
