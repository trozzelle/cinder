#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip/quant/hip_quant_fp4.h"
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

constexpr const char *kSigFp4Embed = "ppppp"
				     "uuuuuuu";
constexpr const char *kSigFp4Dense = "pppppp"
				     "uuuuuuu";
constexpr const char *kSigFp4GateUp = "ppppppppp"
				      "uuuuuuuuuuuuu"
				      "qqqqqq";
constexpr const char *kSigFp4Down = "ppppppp"
				    "uuuuuuuuu"
				    "qqq";
constexpr const char *kSigFp4GroupGU = "pppppppppp"
				       "uuuuuuuuu"
				       "qqqqqq";
constexpr const char *kSigFp4GroupDn = "ppppppp"
				       "uuuuu"
				       "qqq";
static_assert(std::char_traits<char>::length(kSigFp4Embed) == 12u &&
                      std::char_traits<char>::length(kSigFp4Dense) == 13u &&
                      std::char_traits<char>::length(kSigFp4GateUp) == 28u &&
                      std::char_traits<char>::length(kSigFp4Down) == 19u &&
                      std::char_traits<char>::length(kSigFp4GroupGU) == 25u &&
                      std::char_traits<char>::length(kSigFp4GroupDn) == 15u,
              "FP4 signature string lengths must match quant_fp4.hip parameter lists");

struct Fp4TestSpec {
	bool is_mxfp4 = false;
	bool has_global = false;
	bool has_input = false;
	bool per_exp_scalar = false;
	PlaneLayout scalar_layout = PlaneLayout::InputVec;
};

uint32_t fp4_test_flags(const Fp4TestSpec &s)
{
	uint32_t f = 0u;
	if (s.is_mxfp4)
		f |= kFp4FlagMxfp4;
	if (s.has_global)
		f |= kFp4FlagHasGlobalScale;
	if (s.has_input)
		f |= kFp4FlagHasInputScale;
	return f;
}

WeightBundle fp4_test_bundle(const Fp4TestSpec &s, uint32_t K, uint32_t R, uint32_t n_exp = 1u)
{
	const uint32_t flags = fp4_test_flags(s);
	const uint32_t gs = fp4_expected_group_size(flags);
	const uint32_t w_rb = K / 2u;
	const uint32_t s_rb = K / gs;
	const uint64_t w_exp = static_cast<uint64_t>(R) * static_cast<uint64_t>(w_rb);
	const uint64_t s_exp = static_cast<uint64_t>(R) * static_cast<uint64_t>(s_rb);

	WeightBundle wb{};
	wb.format = WeightFormat::Fp4;
	wb.ggml_type = GgmlType::Unknown;
	wb.n_planes = fp4_expected_n_planes(flags);
	wb.bits = 4u;
	wb.group_size = gs;
	wb.format_flags = flags;
	wb.materialized = false;

	wb.planes[0].nbytes = static_cast<size_t>(w_exp * n_exp);
	wb.planes[0].row_bytes = w_rb;
	wb.planes[0].expert_stride = (n_exp > 1u) ? w_exp : 0u;
	wb.planes[0].dtype = PlaneDtype::U8;
	wb.planes[0].layout = PlaneLayout::RowMajor;
	wb.planes[0].tile_r = 1u;
	wb.planes[0].tile_k = 1u;

	wb.planes[1].nbytes = static_cast<size_t>(s_exp * n_exp);
	wb.planes[1].row_bytes = s_rb;
	wb.planes[1].expert_stride = (n_exp > 1u) ? s_exp : 0u;
	wb.planes[1].dtype = s.is_mxfp4 ? PlaneDtype::U8 : PlaneDtype::F8E4M3;
	wb.planes[1].layout = PlaneLayout::Tiled2D;
	wb.planes[1].tile_r = 1u;
	wb.planes[1].tile_k = static_cast<uint16_t>(gs);

	if (s.has_global) {
		const uint32_t gp = fp4_global_scale_plane(flags);
		const uint64_t sc_cnt = (n_exp > 1u && s.per_exp_scalar) ? n_exp : 1u;
		wb.planes[gp].nbytes = static_cast<size_t>(sc_cnt * sizeof(float));
		wb.planes[gp].row_bytes = sizeof(float);
		wb.planes[gp].expert_stride = (n_exp > 1u && s.per_exp_scalar) ? sizeof(float) : 0u;
		wb.planes[gp].dtype = PlaneDtype::F32;
		wb.planes[gp].layout = s.scalar_layout;
		wb.planes[gp].tile_r = 1u;
		wb.planes[gp].tile_k = 1u;
	}
	if (s.has_input) {
		const uint32_t ip = fp4_input_scale_plane(flags);
		const uint64_t sc_cnt = (n_exp > 1u && s.per_exp_scalar) ? n_exp : 1u;
		wb.planes[ip].nbytes = static_cast<size_t>(sc_cnt * sizeof(float));
		wb.planes[ip].row_bytes = sizeof(float);
		wb.planes[ip].expert_stride = (n_exp > 1u && s.per_exp_scalar) ? sizeof(float) : 0u;
		wb.planes[ip].dtype = PlaneDtype::F32;
		wb.planes[ip].layout = s.scalar_layout;
		wb.planes[ip].tile_r = 1u;
		wb.planes[ip].tile_k = 1u;
	}
	return wb;
}

HipWeight fp4_test_weight(const Fp4TestSpec &s, uint32_t K, uint32_t R, uintptr_t base)
{
	const WeightBundle wb = fp4_test_bundle(s, K, R, 1u);
	HipWeight w{};
	w.format = wb.format;
	w.type = wb.ggml_type;
	w.n_planes = wb.n_planes;
	w.bits = wb.bits;
	w.group_size = wb.group_size;
	w.format_flags = wb.format_flags;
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

HipExpertWeight fp4_test_expert(const Fp4TestSpec &s, uint32_t K, uint32_t R, uint32_t n_local,
                                uintptr_t base)
{
	const WeightBundle wb = fp4_test_bundle(s, K, R, n_local);
	HipExpertWeight e{};
	e.format = wb.format;
	e.type = wb.ggml_type;
	e.n_planes = wb.n_planes;
	e.bits = wb.bits;
	e.group_size = wb.group_size;
	e.format_flags = wb.format_flags;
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

void test_hip_fp4_registry()
{
	struct MockLoader {
		std::vector<std::string> names;
		int fail_at = -1;
	};
	auto mock_get_fn = [](void *ctx, const char *name, hipFunction_t &out) -> int {
		auto &ml = *static_cast<MockLoader *>(ctx);
		const int idx = static_cast<int>(ml.names.size());
		if (ml.fail_at == idx)
			return -ENOENT;
		ml.names.emplace_back(name);
		out = reinterpret_cast<hipFunction_t>(static_cast<uintptr_t>(idx + 1));
		return 0;
	};

	WmmaCapture cap;
	int dummy = 0;
	const uint64_t dummy_p = reinterpret_cast<uintptr_t>(&dummy);
	HipQuantLaunchCtx lc{};
	lc.ctx = &cap;
	lc.dummy_buf = &dummy;
	lc.launch_kernel = wmma_capture_launch;
	auto with_path = [&](MatmulPath p) {
		HipQuantLaunchCtx c = lc;
		c.matmul_path = p;
		return c;
	};
	void *const x_ptr = wmma_ptr(0xA000u);
	void *const y_ptr = wmma_ptr(0xC000u);

	/* 1. Built-in registration & exact 8 FP4 symbols */
	HipQuantRegistry reg;
	CHECK(reg.find(WeightFormat::Fp4) != nullptr);
	CHECK(std::strcmp(reg.find(WeightFormat::Fp4)->name, "fp4") == 0);
	CHECK(reg.supports_grouped_moe(WeightFormat::Fp4));
	MockLoader loader;
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);
	cap.names = &loader.names;

	static const char *const kFp4Symbols[8] = {
		"embed_lookup_fp4",
		"matmul_fp4_gemv",
		"matmul_fp4_wmma",
		"moe_gate_up_swiglu_fp4",
		"moe_down_weighted_reduce_fp4",
		"moe_grouped_gate_up_swiglu_fp4_wmma",
		"moe_grouped_down_fp4_wmma",
		"matmul_fp4_blocks",
	};
	for (size_t i = 0u; i < 8u; i++)
		CHECK_EQ_STR(loader.names[kSymFp4 + i], kFp4Symbols[i]);
	{
		std::vector<std::string> sorted = loader.names;
		std::sort(sorted.begin(), sorted.end());
		CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
	}

	/* 2. Partial symbol failure rolls back entire registry; reset() clears FP4 handles */
	const Fp4TestSpec nv4_full{false, true, true, true, PlaneLayout::InputVec};
	const Fp4TestSpec nv4_gsc{false, true, false, false, PlaneLayout::InputVec};
	const Fp4TestSpec nv4_2pl{false, false, false, false, PlaneLayout::InputVec};
	const Fp4TestSpec mx4_2pl{true, false, false, false, PlaneLayout::InputVec};
	const HipWeight fw = fp4_test_weight(nv4_full, 64u, 80u, 0x1000u);
	const HipExpertWeight fe = fp4_test_expert(nv4_full, 64u, 64u, 4u, 0x2000u);
	auto fp4_unloaded = [&](HipQuantRegistry &r) -> bool {
		cap.launches.clear();
		cap.sig = "";
		bool ok = true;
		ok = ok && r.launch_embed(lc, fw, nullptr, wmma_ptr(0x300u), 1u, 64u, 5) < 0;
		for (uint32_t n : {1u, 16u})
			ok = ok && r.launch_matmul(lc, x_ptr, n, fw, nullptr, y_ptr) < 0;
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
	for (size_t slot = kSymFp4; slot < kSymTotal; slot++) {
		HipQuantRegistry r;
		MockLoader fl;
		fl.fail_at = static_cast<int>(slot);
		CHECK(r.load_functions(&fl, mock_get_fn) == -ENOENT);
		CHECK(fl.names.size() == slot);
		CHECK(fp4_unloaded(r));
	}
	reg.reset();
	CHECK(fp4_unloaded(reg));
	loader.names.clear();
	CHECK(reg.load_functions(&loader, mock_get_fn) == 0);
	CHECK(loader.names.size() == kSymTotal);

	/* 3. Bundle validation (dense + 3D experts, NVFP4 2/3/4-plane & MXFP4 2-plane + negative cases) */
	{
		for (const Fp4TestSpec &sp : {nv4_2pl, nv4_gsc, nv4_full, mx4_2pl}) {
			CHECK(reg.validate_bundle(fp4_test_bundle(sp, 64u, 48u, 1u), 64u, 48u,
			                          false) == 0);
			CHECK(reg.validate_bundle(fp4_test_bundle(sp, 64u, 48u, 4u), 64u, 48u,
			                          true) == 0);
		}
		/* NVFP4 K=48 (odd multiple of 16) valid; MXFP4 K=48 (not multiple of 32) rejected */
		CHECK(reg.validate_bundle(fp4_test_bundle(nv4_gsc, 48u, 32u, 1u), 48u, 32u,
		                          false) == 0);
		CHECK(reg.validate_bundle(fp4_test_bundle(nv4_gsc, 48u, 32u, 1u), 24u, 32u,
		                          false) == -EINVAL);
		{
			WeightBundle bad_mx = fp4_test_bundle(mx4_2pl, 64u, 32u, 1u);
			CHECK(reg.validate_bundle(bad_mx, 48u, 32u, false) == -EINVAL);
			bad_mx.format_flags |= kFp4FlagHasGlobalScale;
			CHECK(reg.validate_bundle(bad_mx, 64u, 32u, false) == -EINVAL);
		}
		/* Materialized MXFP4 with 0xFF E8M0 scale or NVFP4 with non-positive weight_scale_2 rejected */
		{
			std::vector<uint8_t> wbuf(32u * 32u, 0u);
			std::vector<uint8_t> sbuf(32u * 2u, 127u);
			sbuf[5] = 0xFFu;
			WeightBundle mx_mat = fp4_test_bundle(mx4_2pl, 64u, 32u, 1u);
			mx_mat.materialized = true;
			mx_mat.planes[0].data = wbuf.data();
			mx_mat.planes[1].data = sbuf.data();
			CHECK(reg.validate_bundle(mx_mat, 64u, 32u, false) == -EINVAL);
			sbuf[5] = 127u;
			CHECK(reg.validate_bundle(mx_mat, 64u, 32u, false) == 0);

			std::vector<uint8_t> sbuf_nv(32u * 4u, 0x38u);
			float gval = -1.0f;
			uint8_t gbytes[4];
			std::memcpy(gbytes, &gval, 4u);
			WeightBundle nv_mat = fp4_test_bundle(nv4_gsc, 64u, 32u, 1u);
			nv_mat.materialized = true;
			nv_mat.planes[0].data = wbuf.data();
			nv_mat.planes[1].data = sbuf_nv.data();
			nv_mat.planes[2].data = gbytes;
			CHECK(reg.validate_bundle(nv_mat, 64u, 32u, false) == -EINVAL);
			gval = 0.5f;
			std::memcpy(gbytes, &gval, 4u);
			CHECK(reg.validate_bundle(nv_mat, 64u, 32u, false) == 0);
		}
	}

	/* 4. launch_embed dispatch: MXFP4 single-tok, NVFP4 2-plane/3-plane/4-plane multi-tok, and guards */
	{
		cap.sig = kSigFp4Embed;
		void *const tok_buf = wmma_ptr(0x400u);
		void *const out_buf = wmma_ptr(0x300u);

		/* Zero-length no-op */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, nullptr, out_buf, 0u, 64u, 0) == 0);
		CHECK(reg.launch_embed(lc, fw, nullptr, out_buf, 1u, 0u, 0) == 0);
		CHECK(cap.launches.empty());

		/* Single-token MXFP4 (2-plane) */
		const HipWeight emb_mx = fp4_test_weight(mx4_2pl, 64u, 80u, 0x1000u);
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_mx, nullptr, out_buf, 1u, 64u, 5) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 1u, 1u, 256u,
		                         {0x1000u, 0x1100u, dummy_p, dummy_p, 0x300u, 1u, 64u, 80u,
		                          emb_mx.row_bytes[0], emb_mx.row_bytes[1], kFp4FlagMxfp4,
		                          5u}));

		/* Multi-token NVFP4 2-plane (no global scale) */
		const HipWeight emb_nv2 = fp4_test_weight(nv4_2pl, 48u, 80u, 0x1000u);
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_nv2, tok_buf, out_buf, 8u, 48u, -1) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 8u, 1u, 256u,
		                         {0x1000u, 0x1100u, dummy_p, 0x400u, 0x300u, 8u, 48u, 80u,
		                          emb_nv2.row_bytes[0], emb_nv2.row_bytes[1], 0u,
		                          static_cast<uint32_t>(-1)}));

		/* Multi-token NVFP4 3-plane with global scale */
		const HipWeight emb_nv3 = fp4_test_weight(nv4_gsc, 48u, 80u, 0x1000u);
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, emb_nv3, tok_buf, out_buf, 3u, 48u, -1) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 3u, 1u, 256u,
		                         {0x1000u, 0x1100u, 0x1200u, 0x400u, 0x300u, 3u, 48u, 80u,
		                          emb_nv3.row_bytes[0], emb_nv3.row_bytes[1],
		                          kFp4FlagHasGlobalScale, static_cast<uint32_t>(-1)}));

		/* Multi-token NVFP4 4-plane (input_scale flag masked out of kernel flags) */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, tok_buf, out_buf, 4u, 64u, -1) == 0);
		CHECK(wmma_expect_launch(cap, "embed_lookup_fp4", 4u, 1u, 256u,
		                         {0x1000u, 0x1100u, 0x1200u, 0x400u, 0x300u, 4u, 64u, 80u,
		                          fw.row_bytes[0], fw.row_bytes[1], kFp4FlagHasGlobalScale,
		                          static_cast<uint32_t>(-1)}));

		/* Negative checks: d_model != emb.K, null out_ptr, missing token_ids_buf, invalid weight */
		cap.launches.clear();
		CHECK(reg.launch_embed(lc, fw, tok_buf, out_buf, 2u, 48u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, fw, tok_buf, nullptr, 2u, 64u, -1) == -EINVAL);
		CHECK(reg.launch_embed(lc, fw, nullptr, out_buf, 2u, 64u, -1) == -EINVAL);
		HipWeight bad_emb = emb_nv3;
		bad_emb.bufs[2] = nullptr;
		CHECK(reg.launch_embed(lc, bad_emb, tok_buf, out_buf, 2u, 48u, -1) == -EINVAL);
		CHECK(cap.launches.empty());
	}

	/* 5. Dense GEMV & WMMA routing + exact args for NVFP4 (2/3/4-plane) and MXFP4 */
	{
		cap.sig = kSigFp4Dense;
		for (const Fp4TestSpec &sp : {nv4_2pl, nv4_gsc, nv4_full, mx4_2pl}) {
			const uint32_t K =
				sp.is_mxfp4 ? 64u : 48u; /* exercises odd-16 K for NVFP4 too */
			const uint32_t R = 70u;          /* unaligned to both 4 and 64 */
			const HipWeight w = fp4_test_weight(sp, K, R, 0x1000u);
			const uint64_t gs_addr = sp.has_global ? (0x1000u + 0x200u) : dummy_p;
			const uint32_t kflags =
				w.format_flags & (kFp4FlagMxfp4 | kFp4FlagHasGlobalScale);
			auto args = [&](uint32_t n, bool bias) -> std::vector<uint64_t> {
				return {0xA000u,
				        0x1000u,
				        0x1100u,
				        gs_addr,
				        bias ? 0xB000u : dummy_p,
				        0xC000u,
				        n,
				        K,
				        R,
				        w.row_bytes[0],
				        w.row_bytes[1],
				        kflags,
				        bias ? 1u : 0u};
			};
			for (uint32_t n : {1u, 4u, 7u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, wmma_ptr(0xB000u),
				                        y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_fp4_gemv", (R + 3u) / 4u, n,
				                         128u, args(n, true)));
			}
			for (uint32_t n : {8u, 16u, 64u, 65u, 129u}) {
				cap.launches.clear();
				CHECK(reg.launch_matmul(lc, x_ptr, n, w, nullptr, y_ptr) == 0);
				CHECK(wmma_expect_launch(cap, "matmul_fp4_wmma", (R + 63u) / 64u,
				                         (n + 63u) / 64u, 128u, args(n, false)));
			}
		}

		/* Explicit MatmulPath overrides: Scalar -> GEMV, Wmma -> WMMA, Mpp -> -ENOTSUP for n >= 8 */
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Scalar), x_ptr, 64u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fp4_gemv" &&
		      cap.launches[0].gx == (fw.R + 3u) / 4u && cap.launches[0].gy == 64u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Wmma), x_ptr, 8u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fp4_wmma" &&
		      cap.launches[0].gx == 2u && cap.launches[0].gy == 1u);
		cap.launches.clear();
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 8u, fw, nullptr,
		                        y_ptr) == -ENOTSUP);
		CHECK(cap.launches.empty());
		CHECK(reg.launch_matmul(with_path(MatmulPath::Mpp), x_ptr, 7u, fw, nullptr,
		                        y_ptr) == 0);
		CHECK(cap.launches.size() == 1u && cap.launches[0].name == "matmul_fp4_gemv");

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_matmul(lc, x_ptr, 0u, fw, nullptr, y_ptr) == 0);
		CHECK(reg.launch_matmul(lc, nullptr, 4u, fw, nullptr, y_ptr) == -EINVAL);
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, fw, nullptr, nullptr) == -EINVAL);
		HipWeight bad_w = fw;
		bad_w.bufs[2] = nullptr;
		CHECK(reg.launch_matmul(lc, x_ptr, 4u, bad_w, nullptr, y_ptr) == -EINVAL);
		CHECK(cap.launches.empty());
	}

	/* 6. MoE decode (separate, fused, shared vs per-expert global scale, mixed NVFP4/MXFP4) */
	{
		const uint32_t d_model = 64u, d_ff = 70u, top_k = 2u, n_tokens = 3u;
		void *const ids = wmma_ptr(0xD000u), *const act = wmma_ptr(0xE000u);
		void *const wts = wmma_ptr(0xF000u), *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g_nv = fp4_test_expert(nv4_full, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u_mx = fp4_test_expert(mx4_2pl, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d_nv = fp4_test_expert(nv4_gsc, 64u, d_model, 4u, 0x4000u);
		const HipExpertWeight d_mx = fp4_test_expert(mx4_2pl, 64u, d_model, 4u, 0x4800u);
		CHECK(g_nv.expert_stride[2] == 4u && d_nv.expert_stride[2] == 0u);

		cap.sig = kSigFp4GateUp;
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_nv, u_mx, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 1u, 3u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_fp4", (d_ff + 3u) / 4u,
		                         n_tokens * top_k, 128u,
		                         {0xA000u,
		                          0x2000u,
		                          0x2100u,
		                          0x2200u,
		                          0x3000u,
		                          0x3100u,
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
		                          g_nv.row_bytes[0],
		                          g_nv.row_bytes[1],
		                          kFp4FlagHasGlobalScale,
		                          u_mx.row_bytes[0],
		                          u_mx.row_bytes[1],
		                          kFp4FlagMxfp4,
		                          g_nv.expert_stride[0],
		                          g_nv.expert_stride[1],
		                          4u,
		                          u_mx.expert_stride[0],
		                          u_mx.expert_stride[1],
		                          0u}));

		/* Fused gate+up MXFP4 */
		const HipExpertWeight gf_mx =
			fp4_test_expert(mx4_2pl, d_model, 2u * d_ff, 4u, 0x2400u);
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, gf_mx, gf_mx, true, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(cap, "moe_gate_up_swiglu_fp4", (d_ff + 3u) / 4u,
		                         n_tokens * top_k, 128u,
		                         {0xA000u,
		                          0x2400u,
		                          0x2500u,
		                          dummy_p,
		                          0x2400u,
		                          0x2500u,
		                          dummy_p,
		                          0xD000u,
		                          0xE000u,
		                          n_tokens,
		                          d_model,
		                          d_ff,
		                          top_k,
		                          0u,
		                          4u,
		                          1u,
		                          gf_mx.row_bytes[0],
		                          gf_mx.row_bytes[1],
		                          kFp4FlagMxfp4,
		                          gf_mx.row_bytes[0],
		                          gf_mx.row_bytes[1],
		                          kFp4FlagMxfp4,
		                          gf_mx.expert_stride[0],
		                          gf_mx.expert_stride[1],
		                          0u,
		                          gf_mx.expert_stride[0],
		                          gf_mx.expert_stride[1],
		                          0u}));

		/* MoE down NVFP4 (shared global scale stride=0) & MXFP4 */
		cap.sig = kSigFp4Down;
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_nv, ids, wts, out, n_tokens, d_model, 64u,
		                          top_k, 0u, 4u) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_down_weighted_reduce_fp4", (d_model + 3u) / 4u, n_tokens, 128u,
			{0xE000u, 0x4000u, 0x4100u, 0x4200u, 0xD000u, 0xF000u, 0x9000u, n_tokens,
		         d_model, 64u, top_k, 0u, 4u, d_nv.row_bytes[0], d_nv.row_bytes[1],
		         kFp4FlagHasGlobalScale, d_nv.expert_stride[0], d_nv.expert_stride[1],
		         0u}));
		cap.launches.clear();
		CHECK(reg.launch_moe_down(lc, act, d_mx, ids, wts, out, n_tokens, d_model, 64u,
		                          top_k, 2u, 4u) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_down_weighted_reduce_fp4", (d_model + 3u) / 4u, n_tokens, 128u,
			{0xE000u, 0x4800u, 0x4900u, dummy_p, 0xD000u, 0xF000u, 0x9000u, n_tokens,
		         d_model, 64u, top_k, 2u, 4u, d_mx.row_bytes[0], d_mx.row_bytes[1],
		         kFp4FlagMxfp4, d_mx.expert_stride[0], d_mx.expert_stride[1], 0u}));

		/* Guards */
		cap.launches.clear();
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_nv, u_mx, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 5u) == -EINVAL);
		CHECK(reg.launch_moe_down(lc, act, d_nv, ids, wts, out, n_tokens, d_model, 64u,
		                          top_k, 3u, 2u) == -EINVAL);
		const HipExpertWeight ggml_up =
			wmma_ggml_expert(GgmlType::F32, d_model, d_ff, 4u, 0x3000u);
		CHECK(reg.launch_moe_gate_up(lc, x_ptr, g_nv, ggml_up, false, ids, act, n_tokens,
		                             d_model, d_ff, top_k, 0u, 4u) == -ENOTSUP);
		CHECK(cap.launches.empty());
	}

	/* 7. Token-grouped MoE prefill WMMA + per-layer grouped veto */
	{
		const uint32_t d_model = 64u, d_ff = 96u, max_tiles = 5u;
		void *const sorted_x = wmma_ptr(0x5000u), *const tile_map = wmma_ptr(0x6000u);
		void *const tile_cnt = wmma_ptr(0x7000u), *const act = wmma_ptr(0x8000u),
			    *const out = wmma_ptr(0x9000u);
		const HipExpertWeight g = fp4_test_expert(nv4_full, d_model, d_ff, 4u, 0x2000u);
		const HipExpertWeight u = fp4_test_expert(nv4_gsc, d_model, d_ff, 4u, 0x3000u);
		const HipExpertWeight d = fp4_test_expert(mx4_2pl, d_ff, d_model, 4u, 0x4000u);
		const HipExpertWeight gf =
			fp4_test_expert(nv4_full, d_model, 2u * d_ff, 4u, 0x2000u);

		CHECK(reg.supports_grouped_moe_layer(g, u, false, d));
		CHECK(reg.supports_grouped_moe_layer(gf, gf, true, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, fp4_test_expert(nv4_gsc, d_model, 64u, 4u, 0x3000u), false, d));
		CHECK(!reg.supports_grouped_moe_layer(
			g, u, false, fp4_test_expert(mx4_2pl, 64u, d_model, 4u, 0x4000u)));
		{
			HipExpertWeight odd_fused =
				fp4_test_expert(nv4_gsc, d_model, 65u, 4u, 0x2000u);
			CHECK(!reg.supports_grouped_moe_layer(odd_fused, odd_fused, true, d));
		}

		cap.sig = kSigFp4GroupGU;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, g, u, false, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(wmma_expect_launch(cap, "moe_grouped_gate_up_swiglu_fp4_wmma",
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
		                          0u,
		                          g.row_bytes[0],
		                          g.row_bytes[1],
		                          kFp4FlagHasGlobalScale,
		                          u.row_bytes[0],
		                          u.row_bytes[1],
		                          kFp4FlagHasGlobalScale,
		                          g.expert_stride[0],
		                          g.expert_stride[1],
		                          4u,
		                          u.expert_stride[0],
		                          u.expert_stride[1],
		                          0u}));

		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_gate_up(lc, sorted_x, gf, gf, true, tile_map, tile_cnt,
		                                     act, max_tiles, d_model, d_ff) == 0);
		CHECK(cap.launches.size() == 1u &&
		      cap.launches[0].name == "moe_grouped_gate_up_swiglu_fp4_wmma" &&
		      cap.launches[0].args[12] == 1u);

		cap.sig = kSigFp4GroupDn;
		cap.launches.clear();
		CHECK(reg.launch_moe_grouped_down(lc, act, d, tile_map, tile_cnt, out, max_tiles,
		                                  d_ff, d_model) == 0);
		CHECK(wmma_expect_launch(
			cap, "moe_grouped_down_fp4_wmma", (d_model + 63u) / 64u, max_tiles, 128u,
			{0x8000u, 0x4000u, 0x4100u, dummy_p, 0x6000u, 0x7000u, 0x9000u, d_ff,
		         d_model, d.row_bytes[0], d.row_bytes[1], kFp4FlagMxfp4, d.expert_stride[0],
		         d.expert_stride[1], 0u}));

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

	/* 8. Direct hip_fp4_quant_ops() partial load rollback */
	{
		const HipQuantOps &ops = hip_fp4_quant_ops();
		CHECK(ops.format == WeightFormat::Fp4);
		CHECK(std::strcmp(ops.name, "fp4") == 0);
		auto empty = [](const Fp4HipState &s) -> bool {
			return !s.fn_embed && !s.fn_gemv && !s.fn_wmma && !s.fn_moe_gu &&
			       !s.fn_moe_down && !s.fn_moe_grouped_gu_wmma &&
			       !s.fn_moe_grouped_down_wmma && !s.fn_matmul_blocks;
		};
		Fp4HipState st{};
		MockLoader ok;
		CHECK(ops.load_functions(&st, &ok, mock_get_fn, nullptr) == 0);
		CHECK(ok.names.size() == 8u);
		for (size_t i = 0u; i < 8u; i++)
			CHECK_EQ_STR(ok.names[i], kFp4Symbols[i]);
		for (int slot = 0; slot < 8; slot++) {
			MockLoader fl;
			Fp4HipState again = st;
			fl.fail_at = slot;
			CHECK(ops.load_functions(&again, &fl, mock_get_fn, nullptr) == -ENOENT);
			CHECK(empty(again));
		}
		ops.reset(&st, nullptr);
		CHECK(empty(st));
	}
}

} /* namespace cinder::hip_mock_test */
