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

void test_hip_fitq_registry_part2(FitqRegistryRig &rig)
{
	auto &dev_ctx = rig.dev_ctx;
	auto &cap = rig.cap;
	auto &reg = rig.reg;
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
	(void)mock_get_fn;
	(void)fake_alloc_upload;
	(void)fake_alloc_dev;
	(void)fake_free_dev;
	(void)uptr;

	/* 5. Matmul routing (unrotated, rotated, Scalar/Wmma/Auto/Mpp, phase-16 split, Plain8/Int8Row/PackedRow, fixed scratch & chunking) */
	{
		/* 5a. Unrotated Packed (rot_in=1, rot_out=1): 0 hot-path scratch allocs, direct matmul_fitq_gemv */
		HipWeight w0 = make_fitq_packed(64u, 128u, FitqCode::T4, 0u, 0u, false, false);
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w0, nullptr, fptr(0x22000u)) == 0);
		CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
		CHECK(cap.launches[0].gx == 8u && cap.launches[0].gy == 1u &&
		      cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[11] == 1u); /* rot_out = 1 */
		CHECK(cap.launches[0].args[14] == 0u); /* has_bias = 0 */

		/* 5a2. Small-K high-grid Packed (K=64 <= 512, gx=256 >= 256): adaptive 1-wave (bx=32) */
		{
			HipWeight w_hi =
				make_fitq_packed(64u, 4096u, FitqCode::T4, 0u, 0u, false, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w_hi, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
			CHECK(cap.launches[0].gx == 256u && cap.launches[0].gy == 1u &&
			      cap.launches[0].bx == 32u);
		}

		/* 5b. Unrotated n_tokens >= 8 Auto -> matmul_fitq_wmma (no fitq_rotate_out); Mpp -> -ENOTSUP; Scalar -> GEMV */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 8u, w0, fptr(0x23000u),
		                        fptr(0x22000u)) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_wmma");
		CHECK(cap.launches[0].gx == 2u && cap.launches[0].gy == 1u &&
		      cap.launches[0].bx == 128u);
		CHECK(cap.launches[0].args[3] == uptr(0x23000u)); /* bias */
		CHECK(cap.launches[0].args[14] == 1u);            /* has_bias = 1 */

		HipQuantLaunchCtx lc_mpp = lc;
		lc_mpp.matmul_path = MatmulPath::Mpp;
		CHECK(reg.launch_matmul(lc_mpp, fptr(0x21000u), 8u, w0, nullptr, fptr(0x22000u)) ==
		      -ENOTSUP);
		/* Mpp for < kWmmaMinTokens falls through to GEMV */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc_mpp, fptr(0x21000u), 4u, w0, nullptr, fptr(0x22000u)) ==
		      0);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");

		HipQuantLaunchCtx lc_scalar = lc;
		lc_scalar.matmul_path = MatmulPath::Scalar;
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc_scalar, fptr(0x21000u), 16u, w0, nullptr,
		                        fptr(0x22000u)) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
		CHECK(cap.launches[0].gy == 16u);

		/* 5b1. --fast-prefill picks the INT8-activation kernel only for prompt-sized batches (>= kFastPrefillMinTokens
		 *      rows); speculative-verify, batched-decode and decode shapes keep FP16 / GEMV */
		{
			HipQuantLaunchCtx lc_fast = lc;
			lc_fast.fast_prefill_min_tokens = kFastPrefillMinTokens;
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc_fast, fptr(0x21000u), kFastPrefillMinTokens, w0,
			                        fptr(0x23000u), fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_wmma_a8");
			CHECK(cap.launches[0].args[3] == uptr(0x23000u) &&
			      cap.launches[0].args[14] == 1u);
			for (uint32_t n : {kFastPrefillMinTokens - 1u, 17u, 8u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc_fast, fptr(0x21000u), n, w0, nullptr,
				                        fptr(0x22000u)) == 0);
				CHECK(cap.launches.size() == 1u);
				CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_wmma");
			}
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc_fast, fptr(0x21000u), 4u, w0, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK_EQ_STR(cap.launches[0].name, "matmul_fitq_gemv");
		}

		/* 5b2. Plain8, Int8Row, and PackedRow dense matmul dispatch */
		{
			HipWeight wp8{};
			wp8.format = WeightFormat::Fitq;
			wp8.bits = 8u;
			wp8.format_flags = fitq_pack_flags(FitqKind::Plain8, FitqCode::None, 0u, 0u,
			                                   false, false, false);
			wp8.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
			wp8.n_planes = 2u;
			wp8.K = 64u;
			wp8.R = 32u;
			wp8.plane_layouts[0] = PlaneLayout::RowMajor;
			wp8.plane_dtypes[0] = PlaneDtype::U8;
			wp8.row_bytes[0] = 64u;
			wp8.plane_bytes[0] = 64u * 32u;
			wp8.bufs[0] = fptr(0x24000u);
			wp8.plane_layouts[1] = PlaneLayout::OutputVec;
			wp8.plane_dtypes[1] = PlaneDtype::F16;
			wp8.row_bytes[1] = 2u;
			wp8.plane_bytes[1] = 32u * 2u;
			wp8.bufs[1] = fptr(0x25000u);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, wp8, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u &&
			      cap.launches[0].name == "matmul_fitq_gemv" &&
			      cap.launches[0].gx == 2u && cap.launches[0].bx == 128u &&
			      cap.launches[0].args[9] == static_cast<uint32_t>(FitqKind::Plain8));

			HipWeight wi8 = wp8;
			wi8.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u,
			                                   0u, false, false, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 8u, wi8, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u &&
			      cap.launches[0].name == "matmul_fitq_wmma" &&
			      cap.launches[0].args[9] == static_cast<uint32_t>(FitqKind::Int8Row));

			const FitqCodeSpec *sp3 = fitq_code_spec(FitqCode::T3p5);
			const uint32_t S3 = fitq_packedrow_row_words(*sp3, 64u);
			HipWeight wpr = wp8;
			wpr.bits = sp3->bits_half / 2u;
			wpr.format_flags = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T3p5, 0u,
			                                   0u, false, false, false);
			wpr.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), S3);
			wpr.plane_dtypes[0] = PlaneDtype::U32;
			wpr.row_bytes[0] = S3 * 4u;
			wpr.plane_bytes[0] = static_cast<size_t>(S3) * 4u * 32u;
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, wpr, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 1u &&
			      cap.launches[0].args[9] ==
			              static_cast<uint32_t>(FitqKind::PackedRow));
		}

		/* 5b3. Dynamic LDS sizing for rot_in=256 and rot_in=4096 + fitq_max_mixed_rot_in() + n_tokens=100 single chunk */
		{
			CHECK(fitq_max_mixed_rot_in(5120u) == 1024u);
			CHECK(fitq_max_mixed_rot_in(640u) == 128u);

			HipWeight w256 =
				make_fitq_packed(512u, 64u, FitqCode::T4, 8u, 0u, true, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w256, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 2u &&
			      cap.launches[0].name == "fitq_rotate_in");
			CHECK(cap.launches[0].gx == 2u && cap.launches[0].bx == 64u &&
			      cap.launches[0].shared == 256u * 4u);

			HipWeight w4096 =
				make_fitq_packed(4096u, 64u, FitqCode::T4, 12u, 0u, true, false);
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w4096, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 2u &&
			      cap.launches[0].name == "fitq_rotate_in");
			CHECK(cap.launches[0].gx == 1u && cap.launches[0].bx == 256u &&
			      cap.launches[0].shared == 4096u * 4u);

			/* n_tokens=100 fits in 16 MiB scratch at K=512 (max_toks=8192) -> single WMMA chunk (no 64+36 split) */
			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 100u, w256, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 2u);
			CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
			CHECK(cap.launches[0].gy == 100u);
			CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_wmma");
			CHECK(cap.launches[1].gy == 2u);
		}

		/* 5c. Rotated (rot_in=64, rot_out=32, sign_in + out_signs): uses fixed scratch (0 hot-path allocs/frees) */
		HipWeight wr = make_fitq_packed(128u, 64u, FitqCode::T5, 6u, 5u, true, true);

		/* Without dev_ops or when alloc_upload fails during load_functions: unrotated works, rotated => -ENOMEM */
		{
			const HipQuantOps &ops = hip_fitq_quant_ops();
			FitqHipState no_dev_st{};
			MockLoader nl;
			CHECK(ops.load_functions(&no_dev_st, &nl, mock_get_fn, nullptr) == 0);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, w0, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, wr, nullptr,
			                        fptr(0x22000u)) == -ENOMEM);
			ops.reset(&no_dev_st, nullptr);

			FakeDevCtx fail_ctx{};
			fail_ctx.fail_alloc = true;
			HipQuantDeviceOps fail_ops{&fail_ctx, fake_alloc_upload, fake_free_dev,
			                           fake_alloc_dev};
			MockLoader fl2;
			CHECK(ops.load_functions(&no_dev_st, &fl2, mock_get_fn, &fail_ops) == 0);
			CHECK(ops.prepare_format(&no_dev_st, &fail_ops) == -ENOMEM);
			CHECK(no_dev_st.scratch_dev == nullptr && no_dev_st.scratch_bytes == 0u);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, w0, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(ops.launch_matmul(&no_dev_st, lc, fptr(0x21000u), 1u, wr, nullptr,
			                        fptr(0x22000u)) == -ENOMEM);
			CHECK(fail_ctx.allocs == 0 && fail_ctx.frees == 0);
			ops.reset(&no_dev_st, &fail_ops);

			/* Fallback to alloc_upload when alloc_dev is null */
			FakeDevCtx fb_ctx{};
			HipQuantDeviceOps fb_ops{&fb_ctx, fake_alloc_upload, fake_free_dev,
			                         nullptr};
			MockLoader fl3;
			CHECK(ops.load_functions(&no_dev_st, &fl3, mock_get_fn, &fb_ops) == 0);
			CHECK(fb_ctx.allocs == 0);
			CHECK(ops.prepare_format(&no_dev_st, &fb_ops) == 0);
			CHECK(fb_ctx.allocs == 1 && fb_ctx.dev_allocs == 0 &&
			      no_dev_st.scratch_dev != nullptr);
			ops.reset(&no_dev_st, &fb_ops);
			CHECK(fb_ctx.frees == 1);
		}

		/* 5c2. Row-split 2D matrix with rot_out=16 and out_signs tile_row_phase=16 (both GEMV and WMMA+rotate_out) */
		{
			HipWeight w_ph =
				make_fitq_packed(64u, 16u, FitqCode::T4, 6u, 4u, true, true);
			const uint32_t so = fitq_out_signs_plane(w_ph.format_flags);
			w_ph.tile_row_phase[so] =
				16u; /* phase=16, R=16 -> ceil((16+16)/32)*4 = 4 bytes */
			w_ph.plane_bytes[so] = 4u;

			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w_ph, nullptr,
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_gemv");
			CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
			CHECK(cap.launches[2].args[7] == 16u); /* out_signs_phase == 16 */

			cap.launches.clear();
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 8u, w_ph, fptr(0x23000u),
			                        fptr(0x22000u)) == 0);
			CHECK(cap.launches.size() == 3u);
			CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
			CHECK(cap.launches[2].args[7] == 16u); /* out_signs_phase == 16 */

			/* Non-zero phase on plane 0 is still rejected by fitq_validate_bundle */
			HipWeight w_bad_ph = w_ph;
			w_bad_ph.tile_row_phase[0] = 1u;
			CHECK(reg.launch_matmul(lc, fptr(0x21000u), 1u, w_bad_ph, nullptr,
			                        fptr(0x22000u)) == -EINVAL);
		}

		/* Decode (n_tokens=2): fitq_rotate_in -> matmul_fitq_gemv (gx=R/16=4, bx=128) -> fitq_rotate_out */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 2u, wr, nullptr, fptr(0x22000u)) == 0);
		CHECK(dev_ctx.allocs == 2 &&
		      dev_ctx.frees == 0); /* fixed scratch reused: 0 hot-path allocs */
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].gy == 2u &&
		      cap.launches[0].bx == 32u);
		CHECK(cap.launches[0].args[6] == 1u); /* has_sign_in */
		const uint64_t fixed_scratch_ptr = cap.launches[0].args[2];
		CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_gemv");
		CHECK(cap.launches[1].gx == 4u && cap.launches[1].gy == 2u &&
		      cap.launches[1].bx == 128u);
		CHECK(cap.launches[1].args[11] == 32u); /* rot_out */
		CHECK(cap.launches[1].args[14] == 0u);  /* has_bias */
		CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
		CHECK(cap.launches[2].gx == 1u && cap.launches[2].gy == 2u &&
		      cap.launches[2].bx == 32u);
		/* Prefill (n_tokens=16): reuses exact same fixed scratch pointer (HIP Graph pointer invariance) */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x21000u), 16u, wr, fptr(0x23000u),
		                        fptr(0x22000u)) == 0);
		CHECK(dev_ctx.allocs == 2 && dev_ctx.frees == 0);
		CHECK(cap.launches.size() == 3u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
		CHECK(cap.launches[0].args[2] == fixed_scratch_ptr);
		CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_wmma");
		CHECK(cap.launches[1].args[11] ==
		      32u); /* rot_out=32 tells matmul_fitq_wmma to defer bias */
		CHECK(cap.launches[1].args[14] == 1u);
		CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
		CHECK(cap.launches[2].gx == 1u && cap.launches[2].gy == 16u &&
		      cap.launches[2].bx == 32u);
		CHECK(cap.launches[2].args[2] == uptr(0x23000u)); /* bias applied in rotate_out */
		CHECK(cap.launches[2].args[5] == 32u);            /* rot_out */
		CHECK(cap.launches[2].args[6] == 1u);             /* has_bias */
		CHECK(cap.launches[2].args[7] == 0u);             /* out_signs_phase */

		/* 5d. Token chunking when n_tokens * K * 4 > 16 MiB:
		 * K=16384 => 64 KiB/token => chunk_cap = 256; n_tokens=512 splits into 2 chunks x 3 kernels = 6 launches */
		HipWeight w_big = make_fitq_packed(16384u, 128u, FitqCode::T4, 6u, 5u, true, true);
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, fptr(0x30000000u), 512u, w_big, nullptr,
		                        fptr(0x40000000u)) == 0);
		CHECK(dev_ctx.allocs == 2 &&
		      dev_ctx.frees == 0); /* zero reallocation during chunking */
		CHECK(cap.launches.size() == 6u);
		CHECK_EQ_STR(cap.launches[0].name, "fitq_rotate_in");
		CHECK(cap.launches[0].args[2] == fixed_scratch_ptr);
		CHECK_EQ_STR(cap.launches[1].name, "matmul_fitq_wmma");
		CHECK_EQ_STR(cap.launches[2].name, "fitq_rotate_out");
		CHECK_EQ_STR(cap.launches[3].name, "fitq_rotate_in");
		CHECK(cap.launches[3].args[2] == fixed_scratch_ptr);
		CHECK_EQ_STR(cap.launches[4].name, "matmul_fitq_wmma");
		CHECK_EQ_STR(cap.launches[5].name, "fitq_rotate_out");
		/* Chunk 0 starts at X+0, Y+0 with 256 tokens; Chunk 1 offsets X by 256*16384*4 and Y by 256*128*4 */
		CHECK(cap.launches[0].args[0] == uptr(0x30000000u));
		CHECK(cap.launches[0].args[3] == 256u);
		CHECK(cap.launches[3].args[0] == uptr(0x30000000u) + 256ull * 16384ull * 4ull);
		CHECK(cap.launches[3].args[3] == 256u);
		CHECK(cap.launches[5].args[0] == uptr(0x40000000u) + 256ull * 128ull * 4ull);
	}
}

} /* namespace cinder::hip_mock_test */
