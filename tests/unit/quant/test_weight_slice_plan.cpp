/*
 * Cinder: tests/unit/quant/test_weight_slice_plan.cpp
 *
 * Layer 1 property suite for executable 2D row-slice planning
 * (plan_weight_rows, plan_nway_row_split, bind_weight_slice) across all
 * built-in QuantCpuOps handlers:
 *  - Compile-time + runtime format completeness guard
 *  - Metadata-only vs materialized planning equivalence
 *  - Row-by-row dequant_weight_row() and dot_weight_row() parity
 *  - Exact Ready vs Unsliceable vs HardError status classification
 */

#include "core/model_config.h"
#include "formats/model_store.h"
#include "harness/fitq_test_helpers.h"
#include "harness/test_fixtures.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_encode.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "quant/quant_slice_plan.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

using namespace cinder;

namespace
{

static_assert(kKnownWeightFormatCount == 7u,
              "Update test_weight_slice_plan.cpp whenever a new WeightFormat is added");

int g_fails = 0;

WeightPlane mk_plane(const uint8_t *p, size_t nb, uint32_t rb, PlaneDtype dt, PlaneLayout lay,
                     uint16_t tr = 1u, uint16_t tk = 1u)
{
	return WeightPlane{p, nb, rb, 0u, dt, lay, tr, tk, 0u};
}

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

std::vector<float> make_nonuniform_matrix(uint32_t K, uint32_t R, uint32_t seed)
{
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
	std::vector<float> w(static_cast<size_t>(R) * K);
	for (uint32_t r = 0u; r < R; r++) {
		const float row_bias = 0.05f * static_cast<float>((r % 11u) - 5);
		for (uint32_t c = 0u; c < K; c++)
			w[static_cast<size_t>(r) * K + c] = dist(rng) + row_bias;
	}
	return w;
}

std::vector<float> make_input_vec(uint32_t K, uint32_t seed)
{
	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
	std::vector<float> x(K);
	for (uint32_t i = 0u; i < K; i++)
		x[i] = dist(rng) + 0.1f * std::sin(static_cast<float>(i + 1u));
	return x;
}

WeightBundle strip_ptrs(const WeightBundle &src)
{
	WeightBundle m = src;
	m.materialized = false;
	for (uint32_t p = 0u; p < m.n_planes && p < kMaxWeightPlanes; p++)
		m.planes[p].data = nullptr;
	return m;
}

void verify_slice_parity(const WeightBundle &parent, uint32_t K, uint32_t R, uint32_t row_off,
                         uint32_t n_rows, const char *label)
{
	const WeightBundle meta = strip_ptrs(parent);
	const WeightSlicePlan p_meta = plan_weight_rows(meta, K, R, row_off, n_rows);
	const WeightSlicePlan p_mat = plan_weight_rows(parent, K, R, row_off, n_rows);
	CHECK(p_meta.status == SlicePlanStatus::Ready && p_meta.err_code == 0, label);
	CHECK(p_mat.status == SlicePlanStatus::Ready && p_mat.err_code == 0, label);
	if (p_meta.status != SlicePlanStatus::Ready || p_mat.status != SlicePlanStatus::Ready)
		return;
	CHECK(p_meta.out_meta.n_planes == p_mat.out_meta.n_planes, label);
	for (uint32_t i = 0u; i < p_meta.out_meta.n_planes; i++) {
		CHECK(p_meta.spans[i].byte_off == p_mat.spans[i].byte_off &&
		              p_meta.spans[i].byte_len == p_mat.spans[i].byte_len &&
		              p_meta.spans[i].tile_row_phase == p_mat.spans[i].tile_row_phase,
		      "metadata-only plan must match materialized plan");
		CHECK(p_meta.out_meta.planes[i].data == nullptr, "plan out_meta must be ptr-free");
	}

	WeightBundle bound{};
	CHECK(bind_weight_slice(parent, p_meta, bound) == 0, label);
	CHECK(validate_materialized_weight_bundle(bound, K, n_rows) == 0, label);

	const std::vector<float> x = make_input_vec(K, 5511u + row_off);
	std::vector<float> r_parent(K), r_slice(K);
	double dot_norm2 = 0.0;
	for (uint32_t r = 0u; r < n_rows; r++) {
		dequant_weight_row(parent, row_off + r, K, r_parent.data());
		dequant_weight_row(bound, r, K, r_slice.data());
		for (uint32_t c = 0u; c < K; c++) {
			CHECK(std::fabs(r_parent[c] - r_slice[c]) <= 1e-6f, label);
		}
		const float dp = dot_weight_row(parent, row_off + r, x.data(), K);
		const float ds = dot_weight_row(bound, r, x.data(), K);
		CHECK(std::fabs(dp - ds) <= 1e-5f, label);
		dot_norm2 += static_cast<double>(dp) * static_cast<double>(dp);
	}
	CHECK(std::sqrt(dot_norm2) > 1e-3, "test fixture rows must produce nonzero dots");

	/* Also verify slice_weight_rows() routes identically to plan+bind. */
	TensorView tv{};
	tv.format = parent.format;
	tv.type = parent.ggml_type;
	tv.ndims = 2u;
	tv.dims[0] = K;
	tv.dims[1] = R;
	tv.data = parent.planes[0].data;
	tv.nbytes = parent.planes[0].nbytes;
	tv.bundle = parent;
	TensorView sliced_tv{};
	CHECK(slice_weight_rows(tv, row_off, n_rows, sliced_tv) == 0, label);
	CHECK(sliced_tv.ndims == 2u && sliced_tv.dims[0] == K && sliced_tv.dims[1] == n_rows,
	      label);
	const float ds_tv = dot_weight_row(sliced_tv.bundle, 0u, x.data(), K);
	const float dp0 = dot_weight_row(parent, row_off, x.data(), K);
	CHECK(std::fabs(ds_tv - dp0) <= 1e-5f, label);
}

void verify_nway_split(const WeightBundle &parent, uint32_t K, uint32_t R, uint32_t base_off,
                       const std::vector<uint32_t> &parts, const char *label)
{
	std::vector<WeightSlicePlan> plans;
	int err = -1;
	const SlicePlanStatus st =
		plan_nway_row_split(strip_ptrs(parent), K, R, base_off, parts.data(),
	                            static_cast<uint32_t>(parts.size()), plans, &err);
	CHECK(st == SlicePlanStatus::Ready && err == 0 && plans.size() == parts.size(), label);
	if (st != SlicePlanStatus::Ready || plans.size() != parts.size())
		return;
	uint32_t cur = base_off;
	const std::vector<float> x = make_input_vec(K, 9911u);
	for (size_t i = 0u; i < parts.size(); i++) {
		WeightBundle b{};
		CHECK(bind_weight_slice(parent, plans[i], b) == 0, label);
		const float dp = dot_weight_row(parent, cur, x.data(), K);
		const float ds = dot_weight_row(b, 0u, x.data(), K);
		CHECK(std::fabs(dp - ds) <= 1e-5f, label);
		cur += parts[i];
	}
}

void test_ggml_block(std::set<WeightFormat> &covered)
{
	covered.insert(WeightFormat::GgmlBlock);
	const uint32_t K = 64u, R = 32u;
	const std::vector<float> w = make_nonuniform_matrix(K, R, 101u);

	/* F32 + global .scale plane */
	const float scale_val = 1.75f;
	WeightBundle f32_s{};
	f32_s.format = WeightFormat::GgmlBlock;
	f32_s.ggml_type = GgmlType::F32;
	f32_s.format_flags = kGgmlFlagHasGlobalScale;
	f32_s.n_planes = 2u;
	f32_s.materialized = true;
	f32_s.planes[0] =
		mk_plane(reinterpret_cast<const uint8_t *>(w.data()), w.size() * sizeof(float),
	                 K * 4u, PlaneDtype::RawBlock, PlaneLayout::RowMajor);
	f32_s.planes[1] = mk_plane(reinterpret_cast<const uint8_t *>(&scale_val), sizeof(float), 0u,
	                           PlaneDtype::F32, PlaneLayout::InputVec);
	verify_slice_parity(f32_s, K, R, 0u, R, "ggml_f32_scale_full");
	verify_slice_parity(f32_s, K, R, 3u, 19u, "ggml_f32_scale_sub");
	verify_nway_split(f32_s, K, R, 0u, {10u, 17u, 5u}, "ggml_f32_scale_3way");

	/* Q8_0 quantized */
	const size_t q8_rb = ggml_row_nbytes(GgmlType::Q8_0, K);
	std::vector<uint8_t> q8_bytes(static_cast<size_t>(R) * q8_rb);
	for (uint32_t r = 0u; r < R; r++) {
		CHECK(quant_encode_row_ggml(GgmlType::Q8_0, w.data() + static_cast<size_t>(r) * K,
		                            K,
		                            q8_bytes.data() + static_cast<size_t>(r) * q8_rb) == 0,
		      "quant_encode_row_ggml Q8_0");
	}
	WeightBundle q8{};
	q8.format = WeightFormat::GgmlBlock;
	q8.ggml_type = GgmlType::Q8_0;
	q8.n_planes = 1u;
	q8.materialized = true;
	q8.planes[0] = mk_plane(q8_bytes.data(), q8_bytes.size(), static_cast<uint32_t>(q8_rb),
	                        PlaneDtype::RawBlock, PlaneLayout::RowMajor);
	verify_slice_parity(q8, K, R, 5u, 13u, "ggml_q8_sub");

	/* Reject ndims != 2 and n_rows == 0 via slice_weight_rows (closed legacy GGML gap). */
	TensorView bad3d{};
	bad3d.format = WeightFormat::GgmlBlock;
	bad3d.type = GgmlType::F32;
	bad3d.ndims = 3u;
	bad3d.dims[0] = K;
	bad3d.dims[1] = R;
	bad3d.dims[2] = 1u;
	bad3d.data = f32_s.planes[0].data;
	bad3d.nbytes = f32_s.planes[0].nbytes;
	bad3d.bundle = f32_s;
	TensorView dummy{};
	CHECK(slice_weight_rows(bad3d, 0u, 8u, dummy) == -EINVAL,
	      "ggml slice_weight_rows must reject ndims == 3");
	bad3d.ndims = 2u;
	CHECK(slice_weight_rows(bad3d, 0u, 0u, dummy) == -EINVAL,
	      "ggml slice_weight_rows must reject n_rows == 0");
}

void test_mlx_affine(std::set<WeightFormat> &covered)
{
	covered.insert(WeightFormat::MlxAffine);
	const uint32_t K = 128u, R = 32u;
	const std::vector<float> w = make_nonuniform_matrix(K, R, 202u);
	const size_t w_rb = (K / 32u) * 4u * 4u;
	const size_t sb_rb = (K / 64u) * 2u;
	std::vector<uint8_t> p0(static_cast<size_t>(R) * w_rb);
	std::vector<uint8_t> p1(static_cast<size_t>(R) * sb_rb);
	std::vector<uint8_t> p2(static_cast<size_t>(R) * sb_rb);
	for (uint32_t r = 0u; r < R; r++) {
		quant_encode_row_mlx_affine(w.data() + static_cast<size_t>(r) * K, K, 4u, 64u,
		                            p0.data() + static_cast<size_t>(r) * w_rb,
		                            p1.data() + static_cast<size_t>(r) * sb_rb,
		                            p2.data() + static_cast<size_t>(r) * sb_rb);
	}
	WeightBundle b{};
	b.format = WeightFormat::MlxAffine;
	b.ggml_type = GgmlType::Unknown;
	b.n_planes = 3u;
	b.bits = 4u;
	b.group_size = 64u;
	b.materialized = true;
	b.planes[0] = {p0.data(),
	               p0.size(),
	               static_cast<uint32_t>(p0.size() / R),
	               0u,
	               PlaneDtype::U32,
	               PlaneLayout::RowMajor,
	               1u,
	               1u,
	               0u};
	b.planes[1] = {p1.data(),
	               p1.size(),
	               static_cast<uint32_t>(p1.size() / R),
	               0u,
	               PlaneDtype::F16,
	               PlaneLayout::RowMajor,
	               1u,
	               1u,
	               0u};
	b.planes[2] = {p2.data(),
	               p2.size(),
	               static_cast<uint32_t>(p2.size() / R),
	               0u,
	               PlaneDtype::F16,
	               PlaneLayout::RowMajor,
	               1u,
	               1u,
	               0u};
	verify_slice_parity(b, K, R, 0u, R, "mlx_full");
	verify_slice_parity(b, K, R, 5u, 23u, "mlx_sub");
	verify_nway_split(b, K, R, 0u, {7u, 13u, 12u}, "mlx_3way");

	TensorView bad3d{};
	bad3d.format = WeightFormat::MlxAffine;
	bad3d.ndims = 3u;
	bad3d.dims[0] = K;
	bad3d.dims[1] = R;
	bad3d.dims[2] = 1u;
	bad3d.bundle = b;
	TensorView dummy{};
	CHECK(slice_weight_rows(bad3d, 0u, 8u, dummy) == -EINVAL,
	      "mlx slice_weight_rows must reject ndims == 3");
	/* Default materialized=true with null plane pointers must still plan Ready; bad ggml_type => HardError. */
	WeightBundle meta_def = strip_ptrs(b);
	meta_def.materialized = true;
	CHECK(plan_weight_rows(meta_def, K, R, 4u, 12u).status == SlicePlanStatus::Ready,
	      "mlx plan_rows accepts metadata bundle with default materialized=true");
	meta_def.ggml_type = GgmlType::F32;
	CHECK(plan_weight_rows(meta_def, K, R, 4u, 12u).status == SlicePlanStatus::HardError,
	      "mlx plan_rows rejects non-Unknown ggml_type");
	/* Non-GGUF TensorView with mismatched type or format must fail slice_weight_rows with -EINVAL. */
	TensorView bad_tv{};
	bad_tv.format = WeightFormat::MlxAffine;
	bad_tv.type = GgmlType::F32;
	bad_tv.ndims = 2u;
	bad_tv.dims[0] = K;
	bad_tv.dims[1] = R;
	bad_tv.bundle = b;
	CHECK(slice_weight_rows(bad_tv, 0u, 8u, dummy) == -EINVAL,
	      "slice_weight_rows rejects TensorView/WeightBundle ggml_type mismatch");
	bad_tv.type = GgmlType::Unknown;
	bad_tv.format = WeightFormat::Fp8Block2D;
	CHECK(slice_weight_rows(bad_tv, 0u, 8u, dummy) == -EINVAL,
	      "slice_weight_rows rejects TensorView/WeightBundle format mismatch");
}

void test_fp8_block2d(std::set<WeightFormat> &covered)
{
	covered.insert(WeightFormat::Fp8Block2D);
	const uint32_t K = 128u, R = 160u;
	const std::vector<float> w = make_nonuniform_matrix(K, R, 303u);

	/* Tiled2D 128x128 scale grid exercising non-zero tile_row_phase across tile boundary! */
	std::vector<uint8_t> fp8_w(static_cast<size_t>(R) * K);
	std::vector<float> fp8_s(((R + 127u) / 128u) * ((K + 127u) / 128u));
	quant_encode_matrix_fp8_block2d(w.data(), R, K, 128u, 128u, 1u, fp8_w.data(), fp8_s.data());
	WeightBundle b{};
	b.format = WeightFormat::Fp8Block2D;
	b.ggml_type = GgmlType::Unknown;
	b.n_planes = 2u;
	b.bits = 8u;
	b.materialized = true;
	b.planes[0] = {fp8_w.data(),          fp8_w.size(), K,  0u, PlaneDtype::F8E4M3,
	               PlaneLayout::RowMajor, 1u,           1u, 0u};
	b.planes[1] = {reinterpret_cast<const uint8_t *>(fp8_s.data()),
	               fp8_s.size() * sizeof(float),
	               4u,
	               0u,
	               PlaneDtype::F32,
	               PlaneLayout::Tiled2D,
	               128u,
	               128u,
	               0u};
	verify_slice_parity(b, K, R, 0u, R, "fp8_tiled_full");
	verify_slice_parity(b, K, R, 17u, 120u, "fp8_tiled_cross_boundary");
	verify_nway_split(b, K, R, 0u, {17u, 115u, 28u}, "fp8_tiled_3way");

	const WeightSlicePlan ph = plan_weight_rows(strip_ptrs(b), K, R, 17u, 120u);
	CHECK(ph.status == SlicePlanStatus::Ready && ph.spans[1].tile_row_phase == 17u,
	      "fp8 Tiled2D must preserve tile_row_phase == 17");

	/* OutputVec per-channel scale variant */
	std::vector<float> ov_s(R, 0.5f);
	for (uint32_t r = 0u; r < R; r++)
		ov_s[r] = 0.25f + 0.01f * static_cast<float>(r % 17u);
	WeightBundle b_ov = b;
	b_ov.planes[1] = {reinterpret_cast<const uint8_t *>(ov_s.data()),
	                  ov_s.size() * sizeof(float),
	                  4u,
	                  0u,
	                  PlaneDtype::F32,
	                  PlaneLayout::OutputVec,
	                  1u,
	                  1u,
	                  0u};
	verify_slice_parity(b_ov, K, R, 11u, 29u, "fp8_outputvec_sub");

	/* InputVec per-tensor scale variant */
	const float ts = 0.75f;
	WeightBundle b_iv = b;
	b_iv.planes[1] = {reinterpret_cast<const uint8_t *>(&ts),
	                  sizeof(float),
	                  0u,
	                  0u,
	                  PlaneDtype::F32,
	                  PlaneLayout::InputVec,
	                  1u,
	                  1u,
	                  0u};
	verify_slice_parity(b_iv, K, R, 11u, 29u, "fp8_inputvec_sub");
}

void test_fp4(std::set<WeightFormat> &covered)
{
	covered.insert(WeightFormat::Fp4);
	const uint32_t K = 64u, R = 32u;
	const std::vector<float> w = make_nonuniform_matrix(K, R, 404u);

	/* MXFP4 (block-32 E8M0) */
	std::vector<uint8_t> nib(static_cast<size_t>(R) * (K / 2u));
	std::vector<uint8_t> sc(static_cast<size_t>(R) * (K / 32u));
	for (uint32_t r = 0u; r < R; r++) {
		quant_encode_row_mxfp4_packed(w.data() + static_cast<size_t>(r) * K, K,
		                              nib.data() + static_cast<size_t>(r) * (K / 2u),
		                              sc.data() + static_cast<size_t>(r) * (K / 32u));
	}
	WeightBundle mx{};
	mx.format = WeightFormat::Fp4;
	mx.ggml_type = GgmlType::Unknown;
	mx.n_planes = 2u;
	mx.bits = 4u;
	mx.group_size = 32u;
	mx.format_flags = kFp4FlagMxfp4;
	mx.materialized = true;
	mx.planes[0] = {nib.data(), nib.size(), K / 2u, 0u, PlaneDtype::U8, PlaneLayout::RowMajor,
	                1u,         1u,         0u};
	mx.planes[1] = {sc.data(), sc.size(), K / 32u, 0u, PlaneDtype::U8, PlaneLayout::Tiled2D,
	                1u,        32u,       0u};
	verify_slice_parity(mx, K, R, 0u, R, "mxfp4_full");
	verify_slice_parity(mx, K, R, 7u, 19u, "mxfp4_sub");
	verify_nway_split(mx, K, R, 0u, {11u, 21u}, "mxfp4_2way");

	/* NVFP4 (block-16 F8E4M3 + F32 global scale InputVec) */
	std::vector<uint8_t> nv_sc(static_cast<size_t>(R) * (K / 16u), 0x38u);
	const float gs = 0.85f;
	WeightBundle nv{};
	nv.format = WeightFormat::Fp4;
	nv.ggml_type = GgmlType::Unknown;
	nv.n_planes = 3u;
	nv.bits = 4u;
	nv.group_size = 16u;
	nv.format_flags = kFp4FlagHasGlobalScale;
	nv.materialized = true;
	nv.planes[0] = {nib.data(), nib.size(), K / 2u, 0u, PlaneDtype::U8, PlaneLayout::RowMajor,
	                1u,         1u,         0u};
	nv.planes[1] = {nv_sc.data(),         nv_sc.size(), K / 16u, 0u, PlaneDtype::F8E4M3,
	                PlaneLayout::Tiled2D, 1u,           16u,     0u};
	nv.planes[2] = {reinterpret_cast<const uint8_t *>(&gs),
	                sizeof(float),
	                0u,
	                0u,
	                PlaneDtype::F32,
	                PlaneLayout::InputVec,
	                1u,
	                1u,
	                0u};
	verify_slice_parity(nv, K, R, 3u, 17u, "nvfp4_sub");
}

void test_exl3(std::set<WeightFormat> &covered)
{
	covered.insert(WeightFormat::Exl3);
	const uint32_t K = 128u, R = 128u, halves = 4u;
	const uint64_t n_pad = 128u;
	const uint64_t t_bytes = exl3_trellis_nbytes(K, n_pad, halves);
	std::mt19937 rng(505u);
	std::vector<uint8_t> b0(static_cast<size_t>(t_bytes));
	std::vector<uint16_t> b1(K), b2(static_cast<size_t>(n_pad));
	for (uint8_t &v : b0)
		v = static_cast<uint8_t>(rng() & 0xFFu);
	for (uint16_t &h : b1)
		h = f32_to_f16(0.5f);
	for (uint16_t &h : b2)
		h = f32_to_f16(0.75f);

	WeightBundle wb{};
	wb.format = WeightFormat::Exl3;
	wb.ggml_type = GgmlType::Unknown;
	wb.n_planes = 3u;
	wb.bits = halves / 2u;
	wb.group_size = kExl3HadamardDim;
	wb.format_flags = static_cast<uint32_t>(Exl3Codebook::Mcg);
	wb.format_meta[0] = halves;
	wb.format_meta[1] = n_pad;
	wb.materialized = true;
	wb.planes[0] = {b0.data(), b0.size(), 0u, 0u, PlaneDtype::I16, PlaneLayout::OpaqueBlob,
	                16u,       16u,       0u};
	wb.planes[1] = {reinterpret_cast<const uint8_t *>(b1.data()),
	                b1.size() * 2u,
	                0u,
	                0u,
	                PlaneDtype::F16,
	                PlaneLayout::InputVec,
	                1u,
	                1u,
	                0u};
	wb.planes[2] = {reinterpret_cast<const uint8_t *>(b2.data()),
	                b2.size() * 2u,
	                2u,
	                0u,
	                PlaneDtype::F16,
	                PlaneLayout::OutputVec,
	                1u,
	                1u,
	                0u};

	verify_slice_parity(wb, K, R, 0u, R, "exl3_identity");

	const WeightSlicePlan partial = plan_weight_rows(strip_ptrs(wb), K, R, 0u, 64u);
	CHECK(partial.status == SlicePlanStatus::Unsliceable && partial.err_code == -ENOTSUP,
	      "exl3 partial slice must be Unsliceable (-ENOTSUP)");

	std::vector<WeightSlicePlan> plans;
	int err = 0;
	const uint32_t halves_split[2] = {64u, 64u};
	CHECK(plan_nway_row_split(strip_ptrs(wb), K, R, 0u, halves_split, 2u, plans, &err) ==
	                      SlicePlanStatus::Unsliceable &&
	              err == -ENOTSUP && plans.empty(),
	      "exl3 2-way split must be Unsliceable (-ENOTSUP)");

	/* Malformed parent (K not 128-aligned) must be HardError (-EINVAL), NEVER Unsliceable. */
	const WeightSlicePlan bad_k = plan_weight_rows(strip_ptrs(wb), 96u, R, 0u, 64u);
	CHECK(bad_k.status == SlicePlanStatus::HardError && bad_k.err_code == -EINVAL,
	      "exl3 malformed parent must be HardError (-EINVAL)");
}

void test_awq_gptq(std::set<WeightFormat> &covered)
{
	covered.insert(WeightFormat::AwqGptq);
	const uint32_t K = 256u, R = 32u, gs = 32u;
	std::mt19937 rng(606u);

	/* 1. AWQ-GEMV (row-major packed, sliceable!) */
	const uint32_t pack = 8u;
	const uint32_t w_cols = K / pack;
	const uint32_t ng = K / gs;
	std::vector<uint32_t> qweight(static_cast<size_t>(R) * w_cols);
	std::vector<uint16_t> scales(static_cast<size_t>(R) * ng);
	std::vector<uint32_t> qzeros(static_cast<size_t>(R) * (ng / pack));
	for (uint32_t &v : qweight)
		v = rng();
	for (uint16_t &s : scales)
		s = f32_to_f16(0.25f);
	for (uint32_t &z : qzeros)
		z = 0x77777777u;

	WeightBundle gemv{};
	gemv.format = WeightFormat::AwqGptq;
	gemv.ggml_type = GgmlType::Unknown;
	gemv.n_planes = 3u;
	gemv.bits = 4u;
	gemv.group_size = gs;
	gemv.format_flags = kAwqGptqKindAwqGemv | kAwqGptqFlagHasQzeros;
	gemv.materialized = true;
	gemv.planes[0] = {reinterpret_cast<const uint8_t *>(qweight.data()),
	                  qweight.size() * 4u,
	                  w_cols * 4u,
	                  0u,
	                  PlaneDtype::I32,
	                  PlaneLayout::RowMajor,
	                  1u,
	                  1u,
	                  0u};
	gemv.planes[1] = {reinterpret_cast<const uint8_t *>(scales.data()),
	                  scales.size() * 2u,
	                  ng * 2u,
	                  0u,
	                  PlaneDtype::F16,
	                  PlaneLayout::RowMajor,
	                  1u,
	                  1u,
	                  0u};
	gemv.planes[2] = {reinterpret_cast<const uint8_t *>(qzeros.data()),
	                  qzeros.size() * 4u,
	                  (ng / pack) * 4u,
	                  0u,
	                  PlaneDtype::I32,
	                  PlaneLayout::RowMajor,
	                  1u,
	                  1u,
	                  0u};
	verify_slice_parity(gemv, K, R, 0u, R, "awq_gemv_full");
	verify_slice_parity(gemv, K, R, 5u, 19u, "awq_gemv_sub");
	verify_nway_split(gemv, K, R, 0u, {9u, 11u, 12u}, "awq_gemv_3way");

	/* 2. AWQ-GEMM (column-packed OpaqueBlob, partial slice => Unsliceable) */
	const uint32_t out_pack = R / pack;
	std::vector<uint32_t> g_qw(static_cast<size_t>(K) * out_pack, 0x12345678u);
	std::vector<uint16_t> g_sc(static_cast<size_t>(ng) * R, f32_to_f16(0.2f));
	std::vector<uint32_t> g_qz(static_cast<size_t>(ng) * out_pack, 0x77777777u);
	WeightBundle gemm{};
	gemm.format = WeightFormat::AwqGptq;
	gemm.ggml_type = GgmlType::Unknown;
	gemm.n_planes = 3u;
	gemm.bits = 4u;
	gemm.group_size = gs;
	gemm.format_flags = kAwqGptqKindAwqGemm | kAwqGptqFlagHasQzeros;
	gemm.format_meta[0] = R;
	gemm.materialized = true;
	gemm.planes[0] = {reinterpret_cast<const uint8_t *>(g_qw.data()),
	                  g_qw.size() * 4u,
	                  0u,
	                  0u,
	                  PlaneDtype::I32,
	                  PlaneLayout::OpaqueBlob,
	                  1u,
	                  1u,
	                  0u};
	gemm.planes[1] = {reinterpret_cast<const uint8_t *>(g_sc.data()),
	                  g_sc.size() * 2u,
	                  0u,
	                  0u,
	                  PlaneDtype::F16,
	                  PlaneLayout::OpaqueBlob,
	                  1u,
	                  1u,
	                  0u};
	gemm.planes[2] = {reinterpret_cast<const uint8_t *>(g_qz.data()),
	                  g_qz.size() * 4u,
	                  0u,
	                  0u,
	                  PlaneDtype::I32,
	                  PlaneLayout::OpaqueBlob,
	                  1u,
	                  1u,
	                  0u};
	verify_slice_parity(gemm, K, R, 0u, R, "awq_gemm_identity");
	const WeightSlicePlan gemm_part = plan_weight_rows(strip_ptrs(gemm), K, R, 0u, 16u);
	CHECK(gemm_part.status == SlicePlanStatus::Unsliceable && gemm_part.err_code == -ENOTSUP,
	      "awq_gemm partial slice must be Unsliceable (-ENOTSUP)");
	WeightBundle bad_gemm = strip_ptrs(gemm);
	bad_gemm.format_meta[0] = R + 8u;
	const WeightSlicePlan gemm_bad = plan_weight_rows(bad_gemm, K, R, 0u, 16u);
	CHECK(gemm_bad.status == SlicePlanStatus::HardError && gemm_bad.err_code == -EINVAL,
	      "awq_gemm malformed parent must be HardError (-EINVAL)");
}

void test_fitq(std::set<WeightFormat> &covered)
{
	covered.insert(WeightFormat::Fitq);
	cinder::test_fixtures::TempDir td("fitq_plan_props");
	std::mt19937 rng(707u);
	cinder::fitq_test::FitqBuilder fb;
	fb.layers_pfx = "model.layers.";
	fb.config_json_str = R"({
		"model_type": "qwen3",
		"hidden_size": 64,
		"num_hidden_layers": 1,
		"num_attention_heads": 2,
		"num_key_value_heads": 2,
		"head_dim": 32,
		"intermediate_size": 128,
		"vocab_size": 37
	})";
	fb.add_signs("L0.in", 64u, 64u, rng);
	fb.add_signs("L0.down_in", 128u, 64u, rng);
	fb.add_int8row(fb.embed_name, "emb", 37u, 64u, rng, 0.02f);
	fb.add_plain8(fb.head_name, "head", 64u, 64u, 64u, 1u, "L0.in", rng, 0.01f);
	fb.add_exact_f32("model.norm.weight", "n", {64u}, std::vector<float>(64u, 1.0f));
	const std::string lp = fb.layers_pfx + "0.";
	fb.add_exact_f32(lp + "input_layernorm.weight", "n", {64u}, std::vector<float>(64u, 1.0f));
	fb.add_exact_f32(lp + "post_attention_layernorm.weight", "n", {64u},
	                 std::vector<float>(64u, 1.0f));
	fb.add_exact_f32(lp + "self_attn.q_norm.weight", "n", {32u}, std::vector<float>(32u, 1.0f));
	fb.add_exact_f32(lp + "self_attn.k_norm.weight", "n", {32u}, std::vector<float>(32u, 1.0f));
	/* Packed R=64, rot_out=64: valid parent, 32+32 split => Unsliceable! */
	fb.add_packed(lp + "self_attn.q_proj.weight", "a", "t4", 64u, 64u, 64u, 64u, "L0.in", rng,
	              0.03f);
	/* Packed R=128, rot_out=64: valid parent, 64+64 split => Ready! */
	fb.add_packed(lp + "mlp.gate_proj.weight", "a", "t4", 128u, 64u, 64u, 64u, "L0.in", rng,
	              0.03f);
	fb.add_packed(lp + "self_attn.k_proj.weight", "a", "t4", 64u, 64u, 64u, 64u, "L0.in", rng,
	              0.03f);
	fb.add_packed(lp + "self_attn.v_proj.weight", "a", "t4", 64u, 64u, 64u, 64u, "L0.in", rng,
	              0.03f);
	fb.add_packed(lp + "self_attn.o_proj.weight", "a", "t4", 64u, 64u, 64u, 64u, "L0.in", rng,
	              0.03f);
	fb.add_packed(lp + "mlp.up_proj.weight", "a", "t4", 128u, 64u, 64u, 64u, "L0.in", rng,
	              0.03f);
	fb.add_packed(lp + "mlp.down_proj.weight", "a", "t4", 64u, 128u, 64u, 64u, "L0.down_in",
	              rng, 0.03f);

	const auto bytes = fb.build_bytes(&td.path);
	cinder::fitq_test::write_bytes(td.path / "plan.fitq", bytes.data(), bytes.size());

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0, err.c_str());
	if (!store)
		return;

	auto mat_tv = [&](const char *name, WeightBundle &out_wb) {
		const TensorView *tv = store->find_tensor(name);
		CHECK(tv != nullptr, name);
		std::vector<std::vector<uint8_t>> psc;
		if (tv)
			CHECK(store->materialize_bundle(*tv, psc, out_wb) == 0, name);
	};

	/* 1. Int8Row R=37: arbitrary unaligned slice */
	WeightBundle emb{};
	mat_tv("token_embd.weight", emb);
	verify_slice_parity(emb, 64u, 37u, 5u, 19u, "fitq_int8row_sub");

	/* 2. Plain8 R=64, rot_out=1: 16-aligned Ready, 8-aligned Unsliceable */
	WeightBundle hd{};
	mat_tv("output.weight", hd);
	verify_slice_parity(hd, 64u, 64u, 16u, 32u, "fitq_plain8_aligned16");
	const WeightSlicePlan p8_unaligned = plan_weight_rows(strip_ptrs(hd), 64u, 64u, 8u, 24u);
	CHECK(p8_unaligned.status == SlicePlanStatus::Unsliceable &&
	              p8_unaligned.err_code == -ENOTSUP,
	      "fitq Plain8 non-16-aligned slice must be Unsliceable (-ENOTSUP)");

	/* 3. Packed R=128, rot_out=64: 64+64 split Ready */
	WeightBundle gate{};
	mat_tv("blk.0.ffn_gate.weight", gate);
	verify_nway_split(gate, 64u, 128u, 0u, {64u, 64u}, "fitq_packed_rot64_64_64");

	/* 4. Packed valid parent R=64, rot_out=64: 32+32 split => Unsliceable (-ENOTSUP) */
	WeightBundle q{};
	mat_tv("blk.0.attn_q.weight", q);
	verify_slice_parity(q, 64u, 64u, 0u, 64u, "fitq_packed_rot64_identity");
	std::vector<WeightSlicePlan> plans;
	int perr = 0;
	const uint32_t split_32[2] = {32u, 32u};
	CHECK(plan_nway_row_split(strip_ptrs(q), 64u, 64u, 0u, split_32, 2u, plans, &perr) ==
	                      SlicePlanStatus::Unsliceable &&
	              perr == -ENOTSUP && plans.empty(),
	      "fitq valid parent 32+32 with rot_out=64 must be Unsliceable (-ENOTSUP)");

	/* 5. Packed INVALID parent R=48 (24+24) with rot_out=64 => HardError (-EINVAL)! */
	const uint32_t split_24[2] = {24u, 24u};
	CHECK(plan_nway_row_split(strip_ptrs(q), 64u, 48u, 0u, split_24, 2u, plans, &perr) ==
	                      SlicePlanStatus::HardError &&
	              perr == -EINVAL,
	      "fitq invalid parent 24+24 with rot_out=64 must be HardError (-EINVAL)");
}

void test_hard_negative_and_completeness(const std::set<WeightFormat> &covered)
{
	/* Verify all built-in registered QuantCpuOps handlers exist, have plan_rows, and were covered. */
	CHECK(builtin_quant_cpu_ops_count() == kKnownWeightFormatCount,
	      "builtin_quant_cpu_ops_count must match kKnownWeightFormatCount");
	std::set<WeightFormat> registered;
	for (size_t i = 0u; i < builtin_quant_cpu_ops_count(); i++) {
		const QuantCpuOps *ops = builtin_quant_cpu_ops(i);
		CHECK(ops != nullptr && ops->plan_rows != nullptr,
		      "every built-in QuantCpuOps must register plan_rows");
		if (ops)
			registered.insert(ops->format);
	}
	CHECK(registered.size() == builtin_quant_cpu_ops_count(),
	      "built-in QuantCpuOps formats must be distinct");
	CHECK(covered == registered,
	      "every built-in WeightFormat must be exercised in property test");

	/* Missing / unknown format handler => HardError (-ENOTSUP), NEVER Unsliceable! */
	WeightBundle unk{};
	unk.format = WeightFormat::Unknown;
	unk.n_planes = 1u;
	const WeightSlicePlan p_unk = plan_weight_rows(unk, 64u, 64u, 0u, 32u);
	CHECK(p_unk.status == SlicePlanStatus::HardError && p_unk.err_code == -ENOTSUP,
	      "unknown format handler must be HardError (-ENOTSUP), not Unsliceable");

	/* Boundary HardErrors: zero K, zero R, zero n_rows, OOB range, bind on unmaterialized */
	std::vector<float> dummy_f32(64u * 16u, 1.0f);
	WeightBundle ok_b{};
	ok_b.format = WeightFormat::GgmlBlock;
	ok_b.ggml_type = GgmlType::F32;
	ok_b.n_planes = 1u;
	ok_b.materialized = true;
	ok_b.planes[0] = mk_plane(reinterpret_cast<const uint8_t *>(dummy_f32.data()),
	                          dummy_f32.size() * sizeof(float), 64u * 4u, PlaneDtype::RawBlock,
	                          PlaneLayout::RowMajor);
	CHECK(plan_weight_rows(ok_b, 0u, 16u, 0u, 8u).status == SlicePlanStatus::HardError,
	      "K==0 => HardError");
	CHECK(plan_weight_rows(ok_b, 64u, 0u, 0u, 8u).status == SlicePlanStatus::HardError,
	      "R==0 => HardError");
	CHECK(plan_weight_rows(ok_b, 64u, 16u, 0u, 0u).status == SlicePlanStatus::HardError,
	      "n_rows==0 => HardError");
	CHECK(plan_weight_rows(ok_b, 64u, 16u, 10u, 8u).status == SlicePlanStatus::HardError,
	      "OOB slice => HardError");

	const WeightSlicePlan good_plan = plan_weight_rows(strip_ptrs(ok_b), 64u, 16u, 0u, 8u);
	WeightBundle out_b{};
	CHECK(bind_weight_slice(strip_ptrs(ok_b), good_plan, out_b) == -EINVAL,
	      "bind_weight_slice must reject unmaterialized source");
	CHECK(bind_weight_slice(ok_b, p_unk, out_b) == -ENOTSUP,
	      "bind_weight_slice must reject non-Ready plan");
	/* In-place aliasing (out_bound == src_materialized) must succeed without corrupting source. */
	WeightBundle alias_b = ok_b;
	CHECK(bind_weight_slice(alias_b, good_plan, alias_b) == 0 && alias_b.materialized &&
	              alias_b.planes[0].data == ok_b.planes[0].data &&
	              alias_b.planes[0].nbytes == 8u * 64u * 4u,
	      "bind_weight_slice supports in-place out_bound aliasing src_materialized");
}

} /* namespace */

int main()
{
	std::set<WeightFormat> covered;
	test_ggml_block(covered);
	test_mlx_affine(covered);
	test_fp8_block2d(covered);
	test_fp4(covered);
	test_exl3(covered);
	test_awq_gptq(covered);
	test_fitq(covered);
	test_hard_negative_and_completeness(covered);
	if (g_fails == 0)
		std::printf("[PASS] test_weight_slice_plan (all %zu built-in WeightFormats)\n",
		            covered.size());
	return g_fails == 0 ? 0 : 1;
}
