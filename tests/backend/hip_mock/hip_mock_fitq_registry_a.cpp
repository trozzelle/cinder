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

void test_hip_fitq_registry()
{
	std::printf("[test_hip_fitq_registry]\n");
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
	FitqRegistryRig rig;
	auto &dev_ctx = rig.dev_ctx;
	rig.dev_ops = HipQuantDeviceOps{&dev_ctx, fitq_fake_alloc_upload, fitq_fake_free_dev,
	                                fitq_fake_alloc_dev};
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
	(void)fake_alloc_upload;
	(void)fake_alloc_dev;
	(void)fake_free_dev;
	(void)f32_bits;
	(void)uptr;

	/* 1. Built-in WeightFormat::Fitq registration + kMaxEntries saturation (7 built-in + 9 custom = 16, 17th => -ENOSPC) */
	{
		HipQuantRegistry r;
		const HipQuantOps *found = r.find(WeightFormat::Fitq);
		CHECK(found != nullptr);
		CHECK_EQ_STR(found->name, "fitq");
		CHECK(r.supports_grouped_moe(WeightFormat::Fitq));

		auto noop_load = [](void *, void *, HipQuantGetFn, const HipQuantDeviceOps *) {
			return 0;
		};
		auto noop_reset = [](void *, const HipQuantDeviceOps *) {};
		auto noop_val = [](const WeightBundle &, uint32_t, uint32_t, bool) { return 0; };
		auto noop_emb = [](const void *, const HipQuantLaunchCtx &, const HipWeight &,
		                   void *, void *, uint32_t, uint32_t, int32_t) { return 0; };
		auto noop_mm = [](const void *, const HipQuantLaunchCtx &, void *, uint32_t,
		                  const HipWeight &, void *, void *) { return 0; };
		auto noop_gu = [](const void *, const HipQuantLaunchCtx &, void *,
		                  const HipExpertWeight &, const HipExpertWeight &, bool, void *,
		                  void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
		                  uint32_t) { return 0; };
		auto noop_dn = [](const void *, const HipQuantLaunchCtx &, void *,
		                  const HipExpertWeight &, void *, void *, void *, uint32_t,
		                  uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) { return 0; };
		auto make_custom = [&](WeightFormat fmt, const char *nm) {
			HipQuantOps o{};
			o.format = fmt;
			o.name = nm;
			o.load_functions = noop_load;
			o.reset = noop_reset;
			o.validate_bundle = noop_val;
			o.launch_embed = noop_emb;
			o.launch_matmul = noop_mm;
			o.launch_moe_gate_up = noop_gu;
			o.launch_moe_down = noop_dn;
			return o;
		};
		int dummy_st = 0;
		for (uint32_t s = 0u; s < 9u; s++) {
			CHECK(r.register_ops(make_custom(static_cast<WeightFormat>(91u + s),
			                                 "custom_slot"),
			                     &dummy_st) == 0);
		}
		CHECK(r.register_ops(
			      make_custom(static_cast<WeightFormat>(110u), "custom_overflow"),
			      &dummy_st) == -ENOSPC);
	}

	/* 2. Symbol order + lazy prepare_format scratch allocation + partial-failure rollback + zero-leak reset() */
	CHECK(reg.load_functions(&loader, mock_get_fn, &dev_ops) == 0);
	CHECK(loader.names.size() == kSymTotal);
	/* Only EXL3 pre-allocates at load_functions(); FITQ allocates lazily on prepare_format(Fitq) via alloc_dev */
	CHECK(dev_ctx.allocs == 1 && dev_ctx.dev_allocs == 0 && dev_ctx.frees == 0);
	CHECK(reg.prepare_format(WeightFormat::Fitq) == 0);
	CHECK(dev_ctx.allocs == 2 && dev_ctx.dev_allocs == 1 && dev_ctx.frees == 0);
	/* Second prepare_format is idempotent; Unknown returns -ENOTSUP; GgmlBlock (null hook) returns 0 */
	CHECK(reg.prepare_format(WeightFormat::Fitq) == 0);
	CHECK(reg.prepare_format(WeightFormat::Unknown) == -ENOTSUP);
	CHECK(reg.prepare_format(WeightFormat::GgmlBlock) == 0);
	CHECK(dev_ctx.allocs == 2 && dev_ctx.dev_allocs == 1 && dev_ctx.frees == 0);
	/* HipQuantDeviceOps symmetry checks with alloc_dev */
	{
		HipQuantRegistry reg_sym;
		MockLoader lsym;
		FakeDevCtx sctx{};
		HipQuantDeviceOps bad_dev_only{&sctx, nullptr, nullptr, fake_alloc_dev};
		CHECK(reg_sym.load_functions(&lsym, mock_get_fn, &bad_dev_only) == -EINVAL);
		lsym.names.clear();
		HipQuantDeviceOps ok_dev_only{&sctx, nullptr, fake_free_dev, fake_alloc_dev};
		CHECK(reg_sym.load_functions(&lsym, mock_get_fn, &ok_dev_only) == 0);
		CHECK(sctx.allocs == 0 && sctx.dev_allocs == 0);
		CHECK(reg_sym.prepare_format(WeightFormat::Fitq) == 0);
		CHECK(sctx.allocs == 1 && sctx.dev_allocs == 1);
		reg_sym.reset();
		CHECK(sctx.frees == 1);
	}
	for (size_t i = 0u; i < 16u; i++) {
		CHECK_EQ_STR(loader.names[kSymFitq + i], kFitqSymbols[i]);
		for (size_t j = 0u; j < i; j++)
			CHECK(loader.names[kSymFitq + i] != loader.names[kSymFitq + j]);
	}

	lc.ctx = &cap;
	lc.launch_kernel = fitq_capture_launch;
	lc.dummy_buf = fptr(0xDEAD0000u);
	lc.matmul_path = MatmulPath::Auto;

	auto fitq_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		HipWeight w = make_fitq_packed(64u, 64u, FitqCode::T4, 0u, 0u, false, false);
		HipWeight emb = make_fitq_packed(64u, 64u, FitqCode::T4, 0u, 0u, false, false);
		emb.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u, false,
		                                   false, false);
		emb.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
		emb.plane_layouts[0] = PlaneLayout::RowMajor;
		emb.plane_dtypes[0] = PlaneDtype::U8;
		emb.tile_r[0] = 1u;
		emb.tile_k[0] = 1u;
		emb.row_bytes[0] = 64u;
		emb.plane_bytes[0] = 64u * 64u;
		HipExpertWeight fe = make_fitq_exp(64u, 64u, FitqKind::Packed, FitqCode::T4, 0u, 0u,
		                                   false, false, false, 4u);
		bool ok = true;
		ok = ok && r.launch_embed(lc, emb, fptr(0xA000u), fptr(0xB000u), 1u, 64u, -1) < 0;
		ok = ok && r.launch_matmul(lc, fptr(0xA000u), 1u, w, nullptr, fptr(0xB000u)) < 0;
		ok = ok && r.launch_moe_gate_up(lc, fptr(0xA000u), fe, fe, false, fptr(0xC000u),
		                                fptr(0xD000u), 1u, 64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_down(lc, fptr(0xD000u), fe, fptr(0xC000u), fptr(0xE000u),
		                             fptr(0xF000u), 1u, 64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_grouped_gate_up(lc, fptr(0xA000u), fe, fe, false,
		                                        fptr(0xC000u), fptr(0xD000u), fptr(0xE000u),
		                                        8u, 64u, 64u) == -EINVAL;
		ok = ok &&
		     r.launch_moe_grouped_down(lc, fptr(0xD000u), fe, fptr(0xC000u), fptr(0xE000u),
		                               fptr(0xF000u), 8u, 64u, 64u) == -EINVAL;
		ok = ok && !r.supports_grouped_moe_layer(fe, fe, false, fe);
		return ok && cap.launches.empty();
	};

	for (size_t slot = kSymFitq; slot < kSymTotal; slot++) {
		HipQuantRegistry r;
		MockLoader fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn, nullptr) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(fitq_unloaded(r));
	}

	/* Direct hip_fitq_quant_ops() handler rollback + zero-leak state */
	{
		const HipQuantOps &ops = hip_fitq_quant_ops();
		auto fitq_empty = [](const FitqHipState &s) -> bool {
			return !s.fn_rotate_in && !s.fn_rotate_out && !s.fn_embed_int8row &&
			       !s.fn_embed_packedrow && !s.fn_gemv && !s.fn_wmma &&
			       !s.fn_rotate_in_moe && !s.fn_moe_gu_gemv && !s.fn_moe_gu &&
			       !s.fn_moe_down_gemv && !s.fn_moe_down && !s.fn_rotate_in_grouped &&
			       !s.fn_moe_grouped_gu_wmma && !s.fn_moe_grouped_gu_epilogue &&
			       !s.fn_moe_grouped_down_wmma && !s.fn_rotate_out_grouped &&
			       !s.fn_moe_grouped_down_acc_i32 && !s.fn_wmma_a8 &&
			       !s.fn_moe_grouped_gu_wmma_a8 && !s.fn_moe_grouped_down_wmma_a8 &&
			       !s.scratch_dev && s.scratch_bytes == 0u && !s.has_dev_ops;
		};
		FitqHipState st{};
		MockLoader ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 20u);
		for (size_t i = 0u; i < 17u; i++)
			CHECK_EQ_STR(ok.names[i], kFitqSymbols[i]);
		for (size_t i = 0u; i < 3u; i++)
			CHECK_EQ_STR(ok.names[17u + i], kFitqA8Symbols[i]);
		auto handle = [](uintptr_t i) -> hipFunction_t {
			return reinterpret_cast<hipFunction_t>(i);
		};
		CHECK(st.fn_wmma_a8 == handle(18u));
		CHECK(st.fn_moe_grouped_gu_wmma_a8 == handle(19u));
		CHECK(st.fn_moe_grouped_down_wmma_a8 == handle(20u));
		for (int slot = 0; slot < 17; slot++) {
			MockLoader fl;
			fl.fail_at = slot;
			CHECK(ops.load_functions(&st, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(fitq_empty(st));
		}
		/* The INT8-activation group is mandatory: a missing `_a8` symbol fails the load like any base symbol */
		for (int slot = 17; slot < 20; slot++) {
			MockLoader fl;
			FitqHipState again = st;
			fl.fail_at = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(fl.names.size() == static_cast<size_t>(slot));
			CHECK(fitq_empty(again));
		}
		ops.reset(&st, nullptr);
		CHECK(fitq_empty(st));
	}

	cap.loader = &loader;

	/* 3. validate_bundle coverage (Packed, Plain8, Int8Row, PackedRow, mixed-expert MoE + negative cases) */
	{
		auto make_plane = [](PlaneDtype dt, PlaneLayout lo, uint16_t tr, uint16_t tk,
		                     uint32_t rb, uint64_t nb, uint64_t es) -> WeightPlane {
			WeightPlane p{};
			p.dtype = dt;
			p.layout = lo;
			p.tile_r = tr;
			p.tile_k = tk;
			p.row_bytes = rb;
			p.nbytes = static_cast<size_t>(nb);
			p.expert_stride = es;
			return p;
		};
		auto make_wb_packed = [&](uint32_t K, uint32_t R, FitqCode code, uint32_t ri_log2,
		                          uint32_t ro_log2, bool has_si, bool has_so, uint32_t E,
		                          bool is_exp) -> WeightBundle {
			const FitqCodeSpec *sp = fitq_code_spec(code);
			const uint32_t W = sp->W;
			WeightBundle wb{};
			wb.format = WeightFormat::Fitq;
			wb.ggml_type = GgmlType::Unknown;
			wb.materialized = false;
			wb.bits = sp->bits_half / 2u;
			wb.format_flags = fitq_pack_flags(FitqKind::Packed, code, ri_log2, ro_log2,
			                                  has_si, has_so, false);
			wb.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), W);
			wb.n_planes = fitq_expected_n_planes(wb.format_flags);
			const uint32_t rb = (K / 16u) * W * 4u;
			const uint64_t p0_exp = static_cast<uint64_t>(R / 16u) * rb;
			wb.planes[0] =
				make_plane(PlaneDtype::U32, PlaneLayout::Tiled2D, 16u, 16u, rb,
			                   p0_exp * (is_exp ? E : 1u), is_exp ? p0_exp : 0u);
			const uint64_t p1_exp = static_cast<uint64_t>(R) * 2u;
			wb.planes[1] =
				make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u, 2u,
			                   p1_exp * (is_exp ? E : 1u), is_exp ? p1_exp : 0u);
			const uint32_t si = fitq_sign_in_plane(wb.format_flags);
			if (si < kMaxWeightPlanes) {
				const uint64_t sb = ((static_cast<uint64_t>(K) + 31u) / 32u) * 4u;
				wb.planes[si] =
					make_plane(PlaneDtype::U32, PlaneLayout::InputVec, 1u, 1u,
				                   0u, sb * (is_exp ? E : 1u), is_exp ? sb : 0u);
			}
			const uint32_t so = fitq_out_signs_plane(wb.format_flags);
			if (so < kMaxWeightPlanes) {
				const uint64_t ob = ((static_cast<uint64_t>(R) + 31u) / 32u) * 4u;
				wb.planes[so] =
					make_plane(PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u,
				                   4u, ob * (is_exp ? E : 1u), is_exp ? ob : 0u);
			}
			return wb;
		};

		/* Valid Packed (both unrotated and fully signed/rotated dense & MoE) */
		CHECK(reg.validate_bundle(make_wb_packed(64u, 32u, FitqCode::T4, 0u, 0u, false,
		                                         false, 1u, false),
		                          64u, 32u, false) == 0);
		CHECK(reg.validate_bundle(make_wb_packed(128u, 64u, FitqCode::T3p5, 7u, 5u, true,
		                                         true, 4u, true),
		                          128u, 64u, true) == 0);

		/* Valid Plain8 (rot_in=64 with sign_in, rot_out=1 without out_signs) */
		{
			WeightBundle pl{};
			pl.format = WeightFormat::Fitq;
			pl.materialized = false;
			pl.bits = 8u;
			pl.format_flags = fitq_pack_flags(FitqKind::Plain8, FitqCode::None, 6u, 0u,
			                                  true, false, false);
			pl.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
			pl.n_planes = 3u;
			pl.planes[0] = make_plane(PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u,
			                          64u, 64u * 32u, 0u);
			pl.planes[1] = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u,
			                          2u, 32u * 2u, 0u);
			pl.planes[2] = make_plane(PlaneDtype::U32, PlaneLayout::InputVec, 1u, 1u,
			                          0u, 8u, 0u);
			CHECK(reg.validate_bundle(pl, 64u, 32u, false) == 0);
		}

		/* Valid Int8Row & PackedRow (dense only; rejected for is_expert=true) */
		{
			WeightBundle i8{};
			i8.format = WeightFormat::Fitq;
			i8.materialized = false;
			i8.bits = 8u;
			i8.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u,
			                                  false, false, false);
			i8.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
			i8.n_planes = 2u;
			i8.planes[0] = make_plane(PlaneDtype::U8, PlaneLayout::RowMajor, 1u, 1u,
			                          96u, 96u * 12u, 0u);
			i8.planes[1] = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u,
			                          2u, 12u * 2u, 0u);
			CHECK(reg.validate_bundle(i8, 96u, 12u, false) == 0);
			CHECK(reg.validate_bundle(i8, 96u, 12u, true) == -EINVAL);

			const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
			const uint32_t S = fitq_packedrow_row_words(*sp, 64u);
			WeightBundle pr{};
			pr.format = WeightFormat::Fitq;
			pr.materialized = false;
			pr.bits = sp->bits_half / 2u;
			pr.format_flags = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4, 0u, 0u,
			                                  false, false, false);
			pr.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), S);
			pr.n_planes = 2u;
			pr.planes[0] = make_plane(PlaneDtype::U32, PlaneLayout::RowMajor, 1u, 1u,
			                          S * 4u, static_cast<uint64_t>(S) * 4u * 10u, 0u);
			pr.planes[1] = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u,
			                          2u, 10u * 2u, 0u);
			CHECK(reg.validate_bundle(pr, 64u, 10u, false) == 0);
			CHECK(reg.validate_bundle(pr, 64u, 10u, true) == -EINVAL);
		}

		/* Valid MixedExpert 3D MoE */
		{
			WeightBundle mx{};
			mx.format = WeightFormat::Fitq;
			mx.materialized = false;
			mx.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::None, 0u, 0u,
			                                  true, true, true);
			mx.n_planes = 4u;
			const uint64_t exp_stride0 = 64u + 16u * 48u * 4u;
			mx.planes[0] = make_plane(PlaneDtype::U8, PlaneLayout::OpaqueBlob, 1u, 1u,
			                          0u, exp_stride0 * 4u, exp_stride0);
			mx.planes[1] = make_plane(PlaneDtype::F16, PlaneLayout::OutputVec, 1u, 1u,
			                          2u, 64u * 2u * 4u, 128u);
			mx.planes[2] = make_plane(PlaneDtype::U32, PlaneLayout::InputVec, 1u, 1u,
			                          0u, 8u * 4u, 8u);
			mx.planes[3] = make_plane(PlaneDtype::U32, PlaneLayout::Tiled2D, 32u, 1u,
			                          4u, 8u * 4u, 8u);
			CHECK(reg.validate_bundle(mx, 64u, 64u, true) == 0);
			CHECK(reg.validate_bundle(mx, 64u, 64u, false) == -EINVAL);
		}

		/* Invalid geometry, flags, non-zero tile_row_phase */
		WeightBundle bad =
			make_wb_packed(64u, 32u, FitqCode::T4, 6u, 5u, true, true, 1u, false);
		CHECK(reg.validate_bundle(bad, 48u, 32u, false) ==
		      -EINVAL); /* K=48 not divisible by rot_in=64 */
		bad = make_wb_packed(64u, 32u, FitqCode::T4, 0u, 0u, false, false, 1u, false);
		bad.planes[0].tile_row_phase = 1u;
		CHECK(reg.validate_bundle(bad, 64u, 32u, false) == -EINVAL);
		bad.planes[0].tile_row_phase = 0u;
		bad.format_flags |= (1u << 16);
		CHECK(reg.validate_bundle(bad, 64u, 32u, false) == -EINVAL);
	}

	/* 4. Embeddings: Int8Row + PackedRow (token_ids buffer & single_tok_id fast path), -ENOTSUP for Packed/Plain8 */
	{
		HipWeight emb_i8{};
		emb_i8.format = WeightFormat::Fitq;
		emb_i8.type = GgmlType::Unknown;
		emb_i8.bits = 8u;
		emb_i8.format_flags = fitq_pack_flags(FitqKind::Int8Row, FitqCode::None, 0u, 0u,
		                                      false, false, false);
		emb_i8.format_meta[0] = fitq_pack_meta0(f32_bits(1.0f), 0u);
		emb_i8.n_planes = 2u;
		emb_i8.K = 512u;
		emb_i8.R = 1000u;
		emb_i8.plane_layouts[0] = PlaneLayout::RowMajor;
		emb_i8.plane_dtypes[0] = PlaneDtype::U8;
		emb_i8.tile_r[0] = 1u;
		emb_i8.tile_k[0] = 1u;
		emb_i8.row_bytes[0] = 512u;
		emb_i8.plane_bytes[0] = 512u * 1000u;
		emb_i8.bufs[0] = fptr(0x11000u);
		emb_i8.plane_layouts[1] = PlaneLayout::OutputVec;
		emb_i8.plane_dtypes[1] = PlaneDtype::F16;
		emb_i8.tile_r[1] = 1u;
		emb_i8.tile_k[1] = 1u;
		emb_i8.row_bytes[1] = 2u;
		emb_i8.plane_bytes[1] = 1000u * 2u;
		emb_i8.bufs[1] = fptr(0x12000u);

		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_i8, fptr(0xA000u), fptr(0xB000u), 3u, 512u, -1) ==
		      0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "embed_lookup_fitq_int8row");
		CHECK(cap.launches[0].gx == 2u && cap.launches[0].gy == 3u &&
		      cap.launches[0].bx == 256u);
		CHECK(cap.launches[0].args == std::vector<uint64_t>({
						      uptr(0xA000u),
						      uptr(0x11000u),
						      uptr(0x12000u),
						      uptr(0xB000u),
						      3u,
						      512u,
						      1000u,
						      512u,
						      static_cast<uint32_t>(-1),
					      }));

		/* single_tok_id >= 0 fast path with nullptr token_ids */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_i8, nullptr, fptr(0xB000u), 1u, 512u, 42) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK(cap.launches[0].args[0] == uptr(0xDEAD0000u));
		CHECK(cap.launches[0].args[8] == 42u);

		/* PackedRow */
		const FitqCodeSpec *sp = fitq_code_spec(FitqCode::T4);
		const uint32_t S = fitq_packedrow_row_words(*sp, 256u);
		HipWeight emb_pr = emb_i8;
		emb_pr.bits = sp->bits_half / 2u;
		emb_pr.format_flags = fitq_pack_flags(FitqKind::PackedRow, FitqCode::T4, 0u, 0u,
		                                      false, false, false);
		emb_pr.format_meta[0] = fitq_pack_meta0(f32_bits(0.5f), S);
		emb_pr.K = 256u;
		emb_pr.plane_dtypes[0] = PlaneDtype::U32;
		emb_pr.row_bytes[0] = S * 4u;
		emb_pr.plane_bytes[0] = static_cast<size_t>(S) * 4u * 1000u;

		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_pr, nullptr, fptr(0xB000u), 1u, 256u, 7) == 0);
		CHECK(cap.launches.size() == 1u);
		CHECK_EQ_STR(cap.launches[0].name, "embed_lookup_fitq_packedrow");
		CHECK(cap.launches[0].gx == 1u && cap.launches[0].gy == 1u &&
		      cap.launches[0].bx == 64u);
		CHECK(cap.launches[0].args == std::vector<uint64_t>({
						      uptr(0xDEAD0000u),
						      uptr(0x11000u),
						      uptr(0x12000u),
						      uptr(0xB000u),
						      1u,
						      256u,
						      1000u,
						      S,
						      static_cast<uint32_t>(FitqCode::T4),
						      f32_bits(0.5f),
						      7u,
					      }));

		/* Packed and Plain8 embeddings return -ENOTSUP */
		HipWeight w_pk = make_fitq_packed(64u, 112u, FitqCode::T4, 0u, 0u, false, false);
		HipWeight w_p8 = emb_i8;
		w_p8.K = 64u;
		w_p8.R = 64u;
		w_p8.row_bytes[0] = 64u;
		w_p8.plane_bytes[0] = 64u * 64u;
		w_p8.plane_bytes[1] = 64u * 2u;
		w_p8.format_flags = fitq_pack_flags(FitqKind::Plain8, FitqCode::None, 0u, 0u, false,
		                                    false, false);
		CHECK(reg.launch_embed(lc, w_pk, fptr(0xA000u), fptr(0xB000u), 1u, 64u, -1) ==
		      -ENOTSUP);
		CHECK(reg.launch_embed(lc, w_p8, fptr(0xA000u), fptr(0xB000u), 1u, 64u, -1) ==
		      -ENOTSUP);
	}

	test_hip_fitq_registry_part2(rig);
	test_hip_fitq_registry_part3(rig);
}

} /* namespace cinder::hip_mock_test */
