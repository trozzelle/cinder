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

uint32_t awq_gptq_test_flags(const AwqGptqTestSpec &s)
{
	uint32_t f = s.kind & kAwqGptqKindMask;
	if (s.has_qzeros)
		f |= kAwqGptqFlagHasQzeros;
	if (s.zero_plus_one)
		f |= kAwqGptqFlagZeroPlusOne;
	if (s.has_gidx)
		f |= kAwqGptqFlagHasGIdx;
	return f;
}

WeightBundle awq_gptq_test_bundle(const AwqGptqTestSpec &s, uint32_t K, uint32_t R,
                                  uint32_t n_exp = 1u)
{
	const uint32_t flags = awq_gptq_test_flags(s);
	const uint32_t ng = K / s.gs;
	const uint32_t pack = 32u / s.bits;
	const size_t s_elem = plane_dtype_bytes(s.scale_dt);

	WeightBundle wb{};
	wb.format = WeightFormat::AwqGptq;
	wb.ggml_type = GgmlType::Unknown;
	wb.n_planes = awq_gptq_expected_n_planes(flags);
	wb.bits = s.bits;
	wb.group_size = s.gs;
	wb.format_flags = flags;
	wb.format_meta[0] = (s.kind == kAwqGptqKindAwqGemv) ? 0u : R;
	wb.format_meta[1] = 0u;
	wb.materialized = false;

	auto set_plane = [&](uint32_t idx, PlaneDtype dt, PlaneLayout lay, uint32_t rb,
	                     uint64_t per_exp, uint64_t exp_str, size_t nbytes) {
		WeightPlane &pl = wb.planes[idx];
		pl.dtype = dt;
		pl.layout = lay;
		pl.row_bytes = rb;
		pl.tile_r = 1u;
		pl.tile_k = 1u;
		pl.tile_row_phase = 0u;
		pl.expert_stride = exp_str;
		pl.nbytes = (nbytes > 0u) ? nbytes : static_cast<size_t>(per_exp * n_exp);
	};

	if (s.kind == kAwqGptqKindAwqGemm) {
		const uint64_t p0_exp = static_cast<uint64_t>(K) * (R / 8u) * 4u;
		const uint64_t p1_exp = static_cast<uint64_t>(ng) * R * s_elem;
		set_plane(0u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p0_exp,
		          (n_exp > 1u) ? p0_exp : 0u, 0u);
		set_plane(1u, s.scale_dt, PlaneLayout::OpaqueBlob, 0u, p1_exp,
		          (n_exp > 1u) ? p1_exp : 0u, 0u);
		if (s.has_qzeros) {
			const uint64_t p2_exp = static_cast<uint64_t>(ng) * (R / 8u) * 4u;
			set_plane(2u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p2_exp,
			          (n_exp > 1u) ? p2_exp : 0u, 0u);
		}
	} else if (s.kind == kAwqGptqKindAwqGemv) {
		const uint32_t p0_rb = (K / 8u) * 4u;
		const uint32_t p1_rb = ng * static_cast<uint32_t>(s_elem);
		const uint64_t p0_exp = static_cast<uint64_t>(R) * p0_rb;
		const uint64_t p1_exp = static_cast<uint64_t>(R) * p1_rb;
		set_plane(0u, PlaneDtype::I32, PlaneLayout::RowMajor, p0_rb, p0_exp,
		          (n_exp > 1u) ? p0_exp : 0u, 0u);
		set_plane(1u, s.scale_dt, PlaneLayout::RowMajor, p1_rb, p1_exp,
		          (n_exp > 1u) ? p1_exp : 0u, 0u);
		if (s.has_qzeros) {
			const uint32_t p2_rb = (ng / 8u) * 4u;
			const uint64_t p2_exp = static_cast<uint64_t>(R) * p2_rb;
			set_plane(2u, PlaneDtype::I32, PlaneLayout::RowMajor, p2_rb, p2_exp,
			          (n_exp > 1u) ? p2_exp : 0u, 0u);
		}
	} else {
		const uint64_t p0_exp = static_cast<uint64_t>(K / pack) * R * 4u;
		const uint64_t p1_exp = static_cast<uint64_t>(ng) * R * s_elem;
		set_plane(0u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p0_exp,
		          (n_exp > 1u) ? p0_exp : 0u, 0u);
		set_plane(1u, s.scale_dt, PlaneLayout::OpaqueBlob, 0u, p1_exp,
		          (n_exp > 1u) ? p1_exp : 0u, 0u);
		if (s.has_qzeros) {
			const uint64_t p2_exp = static_cast<uint64_t>(ng) * (R / pack) * 4u;
			set_plane(2u, PlaneDtype::I32, PlaneLayout::OpaqueBlob, 0u, p2_exp,
			          (n_exp > 1u) ? p2_exp : 0u, 0u);
		}
		if (s.has_gidx) {
			const uint32_t gp = awq_gptq_g_idx_plane(flags);
			const uint64_t gi_exp = static_cast<uint64_t>(K) * 4u;
			const uint64_t gi_str = (n_exp > 1u && s.per_exp_gidx) ? gi_exp : 0u;
			const size_t gi_len = static_cast<size_t>(
				gi_exp * ((n_exp > 1u && s.per_exp_gidx) ? n_exp : 1u));
			set_plane(gp, PlaneDtype::I32, PlaneLayout::InputVec, 0u, gi_exp, gi_str,
			          gi_len);
		}
	}
	return wb;
}

HipWeight awq_gptq_test_weight(const AwqGptqTestSpec &s, uint32_t K, uint32_t R, uintptr_t base)
{
	const WeightBundle wb = awq_gptq_test_bundle(s, K, R, 1u);
	HipWeight w{};
	w.format = wb.format;
	w.type = wb.ggml_type;
	w.n_planes = wb.n_planes;
	w.bits = wb.bits;
	w.group_size = wb.group_size;
	w.format_flags = wb.format_flags;
	w.format_meta[0] = wb.format_meta[0];
	w.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		w.plane_dtypes[p] = wb.planes[p].dtype;
		w.plane_layouts[p] = wb.planes[p].layout;
		w.bufs[p] = wmma_ptr(base + 0x100u * p);
		w.row_bytes[p] = wb.planes[p].row_bytes;
		w.plane_bytes[p] = wb.planes[p].nbytes;
		w.tile_r[p] = wb.planes[p].tile_r;
		w.tile_k[p] = wb.planes[p].tile_k;
		w.tile_row_phase[p] = 0u;
	}
	w.K = K;
	w.R = R;
	return w;
}

HipExpertWeight awq_gptq_test_expert(const AwqGptqTestSpec &s, uint32_t K, uint32_t R,
                                     uint32_t n_local, uintptr_t base)
{
	const WeightBundle wb = awq_gptq_test_bundle(s, K, R, n_local);
	HipExpertWeight e{};
	e.format = wb.format;
	e.type = wb.ggml_type;
	e.n_planes = wb.n_planes;
	e.bits = wb.bits;
	e.group_size = wb.group_size;
	e.format_flags = wb.format_flags;
	e.format_meta[0] = wb.format_meta[0];
	e.format_meta[1] = wb.format_meta[1];
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		e.plane_dtypes[p] = pl.dtype;
		e.plane_layouts[p] = pl.layout;
		e.bufs[p] = wmma_ptr(base + 0x100u * p);
		e.row_bytes[p] = pl.row_bytes;
		e.plane_bytes[p] = pl.nbytes;
		e.tile_r[p] = pl.tile_r;
		e.tile_k[p] = pl.tile_k;
		e.expert_stride[p] = pl.expert_stride;
	}
	e.K = K;
	e.R = R;
	e.n_local = n_local;
	return e;
}

void test_hip_awq_gptq_registry()
{
	std::printf("[test_hip_awq_gptq_registry]\n");
	AwqGptqRegistryRig rig;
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
	auto with_path = [&](MatmulPath p) { return rig.with_path(p); };
	constexpr auto mock_get_fn = wmma_mock_get_fn;
	using MockLoader = WmmaMockLoader;
	const auto &sp_awq_gemm = rig.sp_awq_gemm;
	const auto &sp_awq_gemv = rig.sp_awq_gemv;
	const auto &sp_gptq4_v1_no_gi = rig.sp_gptq4_v1_no_gi;
	const auto &sp_gptq4_v1_gi = rig.sp_gptq4_v1_gi;
	const auto &sp_gptq4_v2_sym = rig.sp_gptq4_v2_sym;
	const auto &sp_gptq8_gi = rig.sp_gptq8_gi;
	static const char *const kAwqGptqSymbols[6] = {
		"matmul_awq_gptq_gemv",
		"matmul_awq_gptq_wmma",
		"moe_gate_up_swiglu_awq_gptq",
		"moe_down_weighted_reduce_awq_gptq",
		"moe_grouped_gate_up_swiglu_awq_gptq_wmma",
		"moe_grouped_down_awq_gptq_wmma",
	};

	/* 1. Registry presence, symbol table order, and capabilities */
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;

	CHECK(reg.find(WeightFormat::AwqGptq) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::AwqGptq)->name, "awq_gptq") == 0);
	CHECK(reg.supports_grouped_moe(WeightFormat::AwqGptq));
	CHECK(!reg.supports_matmul_blocks(WeightFormat::AwqGptq));
	for (size_t i = 0u; i < 6u; i++)
		CHECK_EQ_STR(loader.names[kSymAwqGptq + i], kAwqGptqSymbols[i]);

	/* 2. Symbol-load rollback across all AwqGptq slots + reset() */
	void *const x_ptr = wmma_ptr(0xA000u);
	void *const y_ptr = wmma_ptr(0xC000u);
	const HipWeight fw = awq_gptq_test_weight(sp_gptq4_v1_gi, 64u, 80u, 0x1000u);
	auto awq_gptq_unloaded = [&](const HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		bool ok = true;
		ok = ok && r.launch_matmul(lc, x_ptr, 1u, fw, nullptr, y_ptr) < 0;
		ok = ok && r.launch_matmul(lc, x_ptr, 8u, fw, nullptr, y_ptr) < 0;
		const HipExpertWeight fe =
			awq_gptq_test_expert(sp_gptq4_v1_gi, 64u, 64u, 4u, 0x2000u);
		ok = ok && r.launch_moe_gate_up(lc, x_ptr, fe, fe, false, wmma_ptr(0xD000u),
		                                wmma_ptr(0xE000u), 2u, 64u, 64u, 2u, 0u, 4u) < 0;
		ok = ok && r.launch_moe_down(lc, wmma_ptr(0xE000u), fe, wmma_ptr(0xD000u),
		                             wmma_ptr(0xF000u), wmma_ptr(0x9000u), 2u, 64u, 64u, 2u,
		                             0u, 4u) < 0;
		ok = ok && r.launch_moe_grouped_gate_up(lc, wmma_ptr(0x5000u), fe, fe, false,
		                                        wmma_ptr(0x6000u), wmma_ptr(0x7000u),
		                                        wmma_ptr(0x8000u), 4u, 64u, 64u) < 0;
		ok = ok && r.launch_moe_grouped_down(lc, wmma_ptr(0x8000u), fe, wmma_ptr(0x6000u),
		                                     wmma_ptr(0x7000u), wmma_ptr(0x9000u), 4u, 64u,
		                                     64u) < 0;
		ok = ok && !r.supports_grouped_moe_layer(fe, fe, false, fe);
		return ok && cap.launches.empty();
	};
	for (size_t slot = kSymAwqGptq; slot < kSymTotal; slot++) {
		HipQuantRegistry r;
		MockLoader fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(awq_gptq_unloaded(r));
	}
	reg.reset();
	CHECK(awq_gptq_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. Bundle validation (dense + 3D experts + materialized g_idx bounds + negative cases) */
	{
		for (const AwqGptqTestSpec &sp : {sp_awq_gemm, sp_awq_gemv, sp_gptq4_v1_no_gi,
		                                  sp_gptq4_v1_gi, sp_gptq4_v2_sym, sp_gptq8_gi}) {
			const uint32_t K = (sp.kind == kAwqGptqKindAwqGemv) ? 128u : 64u;
			const uint32_t R = 48u;
			CHECK(reg.validate_bundle(awq_gptq_test_bundle(sp, K, R, 1u), K, R,
			                          false) == 0);
			CHECK(reg.validate_bundle(awq_gptq_test_bundle(sp, K, R, 4u), K, R, true) ==
			      0);
		}
		/* Negative geometry / metadata / g_idx checks */
		{
			WeightBundle bad = awq_gptq_test_bundle(sp_awq_gemm, 64u, 48u, 1u);
			bad.format_meta[0] = 40u; /* R mismatch */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_awq_gemv, 128u, 48u, 1u);
			bad.format_meta[0] = 48u; /* AwqGemv requires format_meta[0] == 0 */
			CHECK(reg.validate_bundle(bad, 128u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_awq_gemm, 64u, 48u, 1u);
			bad.format_meta[1] = 1u; /* reserved meta must be 0 */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_awq_gemm, 64u, 48u, 1u);
			bad.format_flags |= kAwqGptqFlagHasGIdx; /* AwqGemm cannot have g_idx */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);
			bad = awq_gptq_test_bundle(sp_gptq4_v2_sym, 64u, 48u, 1u);
			bad.format_flags |=
				kAwqGptqFlagZeroPlusOne; /* zero_plus_one requires qzeros */
			CHECK(reg.validate_bundle(bad, 64u, 48u, false) == -EINVAL);

			/* Materialized g_idx out-of-range rejected */
			std::vector<int32_t> p0(8u * 48u, 0);
			std::vector<float> p1(2u * 48u, 1.0f);
			std::vector<int32_t> p2(2u * 6u, 0);
			std::vector<int32_t> gi(64u, 0);
			WeightBundle mat = awq_gptq_test_bundle(sp_gptq4_v1_gi, 64u, 48u, 1u);
			mat.materialized = true;
			mat.planes[0].data = reinterpret_cast<const uint8_t *>(p0.data());
			mat.planes[1].data = reinterpret_cast<const uint8_t *>(p1.data());
			mat.planes[2].data = reinterpret_cast<const uint8_t *>(p2.data());
			mat.planes[3].data = reinterpret_cast<const uint8_t *>(gi.data());
			CHECK(reg.validate_bundle(mat, 64u, 48u, false) == 0);
			gi[17] = 2; /* >= ng (64 / 32 = 2) */
			CHECK(reg.validate_bundle(mat, 64u, 48u, false) == -EINVAL);
			gi[17] = -1;
			CHECK(reg.validate_bundle(mat, 64u, 48u, false) == -EINVAL);
		}
	}

	/* 4. launch_embed and launch_matmul_blocks return -ENOTSUP */
	{
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, wmma_ptr(0x400u), wmma_ptr(0x300u), 2u, 64u, -1) ==
		      -ENOTSUP);
		CHECK(reg.launch_matmul_blocks(lc, x_ptr, 1u, fw, y_ptr, 80u, 1u, wmma_ptr(0xD100u),
		                               wmma_ptr(0xD200u), wmma_ptr(0xD300u), 1u,
		                               false) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 5. Dense GEMV & WMMA routing + exact args across all AWQ/GPTQ variants */
	{
		cap.sig = kSigAwqGptqDense;
		for (const AwqGptqTestSpec &sp : {sp_awq_gemm, sp_awq_gemv, sp_gptq4_v1_no_gi,
		                                  sp_gptq4_v1_gi, sp_gptq4_v2_sym, sp_gptq8_gi}) {
			const uint32_t K = (sp.kind == kAwqGptqKindAwqGemv) ? 128u : 64u;
			const uint32_t R = 72u; /* multiple of 8 (AwqGemm/Gptq), unaligned to 64 */
			const HipWeight w = awq_gptq_test_weight(sp, K, R, 0x1000u);
			const uint64_t qz_addr = sp.has_qzeros ? (0x1000u + 0x200u) : dummy_p;
			const uint64_t gi_addr =
				sp.has_gidx
					? (0x1000u + 0x100u * awq_gptq_g_idx_plane(w.format_flags))
					: dummy_p;
			const uint32_t z_rb = sp.has_qzeros ? w.row_bytes[2] : 0u;
			auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
				return {0xA000u,
				        0x1000u,
				        0x1100u,
				        qz_addr,
				        gi_addr,
				        bias ? 0xB000u : dummy_p,
				        0xC000u,
				        n,
				        K,
				        R,
				        w.bits,
				        w.group_size,
				        static_cast<uint32_t>(w.plane_dtypes[1]),
				        w.format_flags,
				        w.row_bytes[0],
				        w.row_bytes[1],
				        z_rb,
				        bias ? 1u : 0u};
			};
			for (uint32_t n : {1u, 4u, 7u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u),
				                        y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_awq_gptq_gemv", (R + 3u) / 4u,
				                         n, 128u, args(n, true)));
			}
			for (uint32_t n : {8u, 16u, 64u, 65u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, nullptr, y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_awq_gptq_wmma",
				                         (R + 63u) / 64u, (n + 63u) / 64u, 128u,
				                         args(n, false)));
			}
		}

		/* Explicit MatmulPath overrides: Scalar -> GEMV, Wmma -> WMMA, Mpp -> -ENOTSUP for n >= 8 */
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_awq_gptq_gemv" &&
		      cap.launches[0].gx == (fw.R + 3u) / 4u && cap.launches[0].gy == 64u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_awq_gptq_wmma" &&
		      cap.launches[0].gx == 2u && cap.launches[0].gy == 1u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 8u, fw, nullptr,
		                        y_ptr) == -ENOTSUP);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_awq_gptq_gemv");

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, x_ptr, 0u, fw, nullptr, y_ptr) == 0);
		CHECK(reg.launch_matmul(lc, nullptr, 4u, fw, nullptr, y_ptr) == -EINVAL);
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, fw, nullptr, nullptr) == -EINVAL);
		HipWeight bad_w = fw;
		bad_w.bufs[3] = nullptr;
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, bad_w, nullptr, y_ptr) == -EINVAL);
		CHECK(cap.launches.empty());

		/* Row-sliced 2D AwqGemv regression (simulates HipBackend::upload_matrix_row_ranges) */
		{
			const uint32_t K = 128u;
			const uint32_t R_parent = 96u;
			WeightBundle parent_wb = awq_gptq_test_bundle(sp_awq_gemv, K, R_parent, 1u);
			CHECK(parent_wb.format_meta[0] == 0u);
			std::vector<uint8_t> p0_buf(parent_wb.planes[0].nbytes, 0u);
			std::vector<uint8_t> p1_buf(parent_wb.planes[1].nbytes, 0u);
			std::vector<uint8_t> p2_buf(parent_wb.planes[2].nbytes, 0u);
			parent_wb.materialized = true;
			parent_wb.planes[0].data = p0_buf.data();
			parent_wb.planes[1].data = p1_buf.data();
			parent_wb.planes[2].data = p2_buf.data();
			CHECK(reg.validate_bundle(parent_wb, K, R_parent, false) == 0);

			const uint32_t slice_rows[2] = {32u, 64u};
			uint64_t row_off = 0u;
			for (uint32_t s = 0u; s < 2u; s++) {
				size_t offs[kMaxWeightPlanes]{};
				size_t bytes[kMaxWeightPlanes]{};
				uint16_t phases[kMaxWeightPlanes]{};
				for (uint32_t p = 0u; p < parent_wb.n_planes; p++) {
					CHECK(weight_plane_row_slice_span(
						      parent_wb.planes[p], R_parent, row_off,
						      slice_rows[s], offs[p], bytes[p],
						      &phases[p]) == 0);
				}
				const WeightBundle wb_slice =
					make_sliced_weight_bundle(parent_wb, offs, bytes, phases);
				CHECK(wb_slice.format_meta[0] == 0u);
				CHECK(reg.validate_bundle(wb_slice, K, slice_rows[s], false) == 0);

				WeightBundle wb_bad = wb_slice;
				wb_bad.format_meta[0] = R_parent;
				CHECK(reg.validate_bundle(wb_bad, K, slice_rows[s], false) ==
				      -EINVAL);
				wb_bad.format_meta[0] = slice_rows[s];
				CHECK(reg.validate_bundle(wb_bad, K, slice_rows[s], false) ==
				      -EINVAL);

				HipWeight hw_slice{};
				hw_slice.format = wb_slice.format;
				hw_slice.type = wb_slice.ggml_type;
				hw_slice.n_planes = wb_slice.n_planes;
				hw_slice.bits = wb_slice.bits;
				hw_slice.group_size = wb_slice.group_size;
				hw_slice.format_flags = wb_slice.format_flags;
				hw_slice.format_meta[0] = wb_slice.format_meta[0];
				hw_slice.format_meta[1] = wb_slice.format_meta[1];
				hw_slice.K = K;
				hw_slice.R = slice_rows[s];
				for (uint32_t p = 0u; p < wb_slice.n_planes; p++) {
					hw_slice.plane_dtypes[p] = wb_slice.planes[p].dtype;
					hw_slice.plane_layouts[p] = wb_slice.planes[p].layout;
					hw_slice.bufs[p] = wmma_ptr(0x2000u + 0x100u * p);
					hw_slice.row_bytes[p] = wb_slice.planes[p].row_bytes;
					hw_slice.plane_bytes[p] = bytes[p];
					hw_slice.tile_r[p] = wb_slice.planes[p].tile_r;
					hw_slice.tile_k[p] = wb_slice.planes[p].tile_k;
					hw_slice.tile_row_phase[p] = phases[p];
				}

				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, 1u, hw_slice, nullptr, y_ptr) ==
				      0);
				CHECK(cap.launches.size() == 1u &&
				      cap.launches[0].name == "matmul_awq_gptq_gemv" &&
				      cap.launches[0].args[9] == slice_rows[s]);
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, 8u, hw_slice, nullptr, y_ptr) ==
				      0);
				CHECK(cap.launches.size() == 1u &&
				      cap.launches[0].name == "matmul_awq_gptq_wmma" &&
				      cap.launches[0].args[9] == slice_rows[s]);

				HipWeight hw_bad = hw_slice;
				hw_bad.format_meta[0] = R_parent;
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, 1u, hw_bad, nullptr, y_ptr) ==
				      -EINVAL);
				hw_bad.format_meta[0] = slice_rows[s];
				CHECK(reg.launch_matmul(lc, x_ptr, 1u, hw_bad, nullptr, y_ptr) ==
				      -EINVAL);
				CHECK(cap.launches.empty());

				row_off += slice_rows[s];
			}
		}
	}

	test_hip_awq_gptq_registry_part2(rig);
}

} /* namespace cinder::hip_mock_test */
