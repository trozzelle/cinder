/*
 * Cinder: engine/quant_awq_gptq.cpp
 *
 * Native zero-copy AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel (4-bit & 8-bit,
 * symmetric & asymmetric, gptq & gptq_v2, desc_act false & true) bundle
 * validator and CPU QuantCpuOps reference oracle (WeightFormat::AwqGptq).
 */

#include "quant/quant_awq_gptq.h"
#include "quant/ggml_dequant.h"

#include <cerrno>
#include <cstring>
#include <limits>
#include <utility>

namespace cinder
{
namespace
{

constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

inline uint32_t read_u32_le_unaligned(const uint8_t *p)
{
	uint32_t v = 0u;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline int32_t read_i32_le_unaligned(const uint8_t *p)
{
	int32_t v = 0;
	std::memcpy(&v, p, sizeof(v));
	return v;
}

inline float read_scale_f32(const uint8_t *base, PlaneDtype dt, uint64_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, base + static_cast<size_t>(idx * 4u), sizeof(v));
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(base + static_cast<size_t>(idx * 2u)));
	return bf16_to_f32(read_u16_le(base + static_cast<size_t>(idx * 2u)));
}

int validate_bundle_impl(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert,
                         uint32_t expected_experts, bool scan_g_idx)
{
	if (wb.format != WeightFormat::AwqGptq || wb.ggml_type != GgmlType::Unknown || K == 0u ||
	    R == 0u)
		return -EINVAL;
	if ((wb.format_flags & ~kAwqGptqKnownFlagsMask) != 0u)
		return -EINVAL;

	const uint32_t kind = awq_gptq_kind(wb.format_flags);
	const uint64_t expected_meta0 =
		(kind == kAwqGptqKindAwqGemv) ? 0u : static_cast<uint64_t>(R);
	if (wb.format_meta[0] != expected_meta0 || wb.format_meta[1] != 0u)
		return -EINVAL;
	const bool has_qz = awq_gptq_has_qzeros(wb.format_flags);
	const bool z_plus_1 = awq_gptq_zero_plus_one(wb.format_flags);
	const bool has_gidx = awq_gptq_has_g_idx(wb.format_flags);

	if (kind > kAwqGptqKindGptq)
		return -EINVAL;
	if (kind != kAwqGptqKindGptq && (has_gidx || z_plus_1))
		return -EINVAL;
	if (!has_qz && z_plus_1)
		return -EINVAL;

	if (kind == kAwqGptqKindGptq) {
		if (wb.bits != 4u && wb.bits != 8u)
			return -EINVAL;
	} else {
		if (wb.bits != 4u)
			return -EINVAL;
	}

	const uint32_t gs = wb.group_size;
	if (gs == 0u || (K % gs) != 0u)
		return -EINVAL;
	const uint64_t ng = static_cast<uint64_t>(K / gs);
	const uint32_t pack = 32u / wb.bits;

	if (wb.n_planes != awq_gptq_expected_n_planes(wb.format_flags))
		return -EINVAL;

	const WeightPlane &p0 = wb.planes[0];
	const WeightPlane &p1 = wb.planes[1];
	if (p0.dtype != PlaneDtype::I32 || !plane_dtype_is_float(p1.dtype))
		return -EINVAL;
	const uint64_t s_elem = static_cast<uint64_t>(plane_dtype_bytes(p1.dtype));
	if (s_elem == 0u)
		return -EINVAL;

	uint64_t p0_per_exp = 0u, p1_per_exp = 0u, p2_per_exp = 0u;
	uint64_t p0_rb = 0u, p1_rb = 0u, p2_rb = 0u;
	PlaneLayout main_layout = PlaneLayout::OpaqueBlob;

	if (kind == kAwqGptqKindAwqGemm) {
		if ((R % 8u) != 0u)
			return -EINVAL;
		const uint64_t r_pack = static_cast<uint64_t>(R / 8u);
		if (!checked_mul_u64(static_cast<uint64_t>(K), r_pack, p0_per_exp) ||
		    !checked_mul_u64(p0_per_exp, 4u, p0_per_exp) ||
		    !checked_mul_u64(ng, static_cast<uint64_t>(R), p1_per_exp) ||
		    !checked_mul_u64(p1_per_exp, s_elem, p1_per_exp))
			return -EINVAL;
		if (has_qz) {
			if (!checked_mul_u64(ng, r_pack, p2_per_exp) ||
			    !checked_mul_u64(p2_per_exp, 4u, p2_per_exp))
				return -EINVAL;
		}
		main_layout = PlaneLayout::OpaqueBlob;
	} else if (kind == kAwqGptqKindAwqGemv) {
		if ((K % 8u) != 0u)
			return -EINVAL;
		if (has_qz && (ng % 8u) != 0u)
			return -EINVAL;
		p0_rb = static_cast<uint64_t>(K / 8u) * 4u;
		if (!checked_mul_u64(ng, s_elem, p1_rb) || p0_rb > kU32Max || p1_rb > kU32Max ||
		    !checked_mul_u64(static_cast<uint64_t>(R), p0_rb, p0_per_exp) ||
		    !checked_mul_u64(static_cast<uint64_t>(R), p1_rb, p1_per_exp))
			return -EINVAL;
		if (has_qz) {
			p2_rb = (ng / 8u) * 4u;
			if (p2_rb == 0u || p2_rb > kU32Max ||
			    !checked_mul_u64(static_cast<uint64_t>(R), p2_rb, p2_per_exp))
				return -EINVAL;
		}
		main_layout = PlaneLayout::RowMajor;
	} else {
		/* Gptq */
		if ((K % pack) != 0u)
			return -EINVAL;
		if (has_qz && (R % pack) != 0u)
			return -EINVAL;
		const uint64_t k_pack = static_cast<uint64_t>(K / pack);
		if (!checked_mul_u64(k_pack, static_cast<uint64_t>(R), p0_per_exp) ||
		    !checked_mul_u64(p0_per_exp, 4u, p0_per_exp) ||
		    !checked_mul_u64(ng, static_cast<uint64_t>(R), p1_per_exp) ||
		    !checked_mul_u64(p1_per_exp, s_elem, p1_per_exp))
			return -EINVAL;
		if (has_qz) {
			const uint64_t r_pack = static_cast<uint64_t>(R / pack);
			if (!checked_mul_u64(ng, r_pack, p2_per_exp) ||
			    !checked_mul_u64(p2_per_exp, 4u, p2_per_exp))
				return -EINVAL;
		}
		main_layout = PlaneLayout::OpaqueBlob;
	}

	auto check_main_plane = [&](const WeightPlane &pl, uint64_t exp_rb,
	                            uint64_t exp_per_exp) -> bool {
		if (pl.layout != main_layout || pl.tile_r != 1u || pl.tile_k != 1u ||
		    pl.tile_row_phase != 0u || exp_per_exp == 0u)
			return false;
		if (static_cast<uint64_t>(pl.row_bytes) != exp_rb)
			return false;
		if (exp_per_exp > static_cast<uint64_t>(pl.nbytes))
			return false;
		if (wb.materialized && !pl.data)
			return false;
		return true;
	};

	if (!check_main_plane(p0, p0_rb, p0_per_exp) || !check_main_plane(p1, p1_rb, p1_per_exp))
		return -EINVAL;

	if (has_qz) {
		const WeightPlane &p2 = wb.planes[2];
		if (p2.dtype != PlaneDtype::I32 || !check_main_plane(p2, p2_rb, p2_per_exp))
			return -EINVAL;
	}

	const uint64_t gidx_per_exp = static_cast<uint64_t>(K) * 4u;
	if (has_gidx) {
		const uint32_t gp = awq_gptq_g_idx_plane(wb.format_flags);
		if (gp >= wb.n_planes)
			return -EINVAL;
		const WeightPlane &pg = wb.planes[gp];
		if (pg.dtype != PlaneDtype::I32 || pg.layout != PlaneLayout::InputVec ||
		    pg.row_bytes != 0u || pg.tile_r != 1u || pg.tile_k != 1u ||
		    pg.tile_row_phase != 0u || gidx_per_exp > static_cast<uint64_t>(pg.nbytes))
			return -EINVAL;
		if (wb.materialized && !pg.data)
			return -EINVAL;
		if (!is_expert && pg.expert_stride != 0u && pg.expert_stride != gidx_per_exp)
			return -EINVAL;
	}

	uint64_t n_exp_check = 1u;
	if (is_expert) {
		if (p0.expert_stride != p0_per_exp || p1.expert_stride != p1_per_exp)
			return -EINVAL;
		if (has_qz && wb.planes[2].expert_stride != p2_per_exp)
			return -EINVAL;
		if (has_gidx) {
			const WeightPlane &pg = wb.planes[awq_gptq_g_idx_plane(wb.format_flags)];
			if (pg.expert_stride != 0u && pg.expert_stride != gidx_per_exp)
				return -EINVAL;
		}
		n_exp_check = (expected_experts > 0u)
		                      ? static_cast<uint64_t>(expected_experts)
		                      : (static_cast<uint64_t>(p0.nbytes) / p0_per_exp);
		if (n_exp_check == 0u || n_exp_check > kU32Max)
			return -EINVAL;
		const uint32_t n_exp = static_cast<uint32_t>(n_exp_check);
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			uint64_t stride = 0u;
			size_t off = 0u, len = 0u;
			if (weight_plane_expert_slice_span(wb.planes[p], R, 0u, n_exp, stride, off,
			                                   len) != 0)
				return -EINVAL;
		}
	}

	if (scan_g_idx && has_gidx && wb.materialized) {
		const WeightPlane &pg = wb.planes[awq_gptq_g_idx_plane(wb.format_flags)];
		const uint64_t n_sets = (is_expert && pg.expert_stride != 0u) ? n_exp_check : 1u;
		uint64_t need_bytes = 0u;
		if (!checked_mul_u64(n_sets, gidx_per_exp, need_bytes) ||
		    need_bytes > static_cast<uint64_t>(pg.nbytes) ||
		    need_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		for (uint64_t e = 0u; e < n_sets; e++) {
			const uint8_t *base = pg.data + static_cast<size_t>(e * gidx_per_exp);
			for (uint32_t k = 0u; k < K; k++) {
				const int32_t g =
					read_i32_le_unaligned(base + static_cast<size_t>(k) * 4u);
				if (g < 0 || static_cast<uint64_t>(g) >= ng)
					return -EINVAL;
			}
		}
	}

	return 0;
}

int awq_gptq_validate_matrix_op(const TensorView &tv, uint64_t expected_in, uint64_t expected_out)
{
	if (tv.format != WeightFormat::AwqGptq || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 2u || expected_in == 0u || expected_out == 0u || expected_in > kU32Max ||
	    expected_out > kU32Max || tv.dims[0] != expected_in || tv.dims[1] != expected_out)
		return -EINVAL;
	return validate_bundle_impl(tv.bundle, static_cast<uint32_t>(expected_in),
	                            static_cast<uint32_t>(expected_out),
	                            /*is_expert=*/false,
	                            /*expected_experts=*/1u,
	                            /*scan_g_idx=*/true);
}

int awq_gptq_validate_expert_op(const TensorView &tv, uint64_t expected_in, uint64_t expected_out,
                                uint64_t expected_experts)
{
	if (tv.format != WeightFormat::AwqGptq || tv.type != GgmlType::Unknown)
		return -EINVAL;
	if (tv.ndims != 3u || expected_in == 0u || expected_out == 0u || expected_experts == 0u ||
	    expected_in > kU32Max || expected_out > kU32Max || expected_experts > kU32Max ||
	    tv.dims[0] != expected_in || tv.dims[1] != expected_out ||
	    tv.dims[2] != expected_experts)
		return -EINVAL;
	return validate_bundle_impl(tv.bundle, static_cast<uint32_t>(expected_in),
	                            static_cast<uint32_t>(expected_out),
	                            /*is_expert=*/true, static_cast<uint32_t>(expected_experts),
	                            /*scan_g_idx=*/true);
}

int awq_gptq_slice_rows_op(const TensorView &mat, uint64_t row_off, uint64_t n_rows,
                           TensorView &out)
{
	if (mat.format != WeightFormat::AwqGptq || mat.type != GgmlType::Unknown ||
	    mat.ndims != 2u || !mat.bundle.materialized)
		return -EINVAL;
	if (mat.dims[0] == 0u || mat.dims[1] == 0u || mat.dims[0] > kU32Max ||
	    mat.dims[1] > kU32Max)
		return -EINVAL;
	const uint64_t R = mat.dims[1];
	if (n_rows == 0u || row_off > R || n_rows > R - row_off)
		return -EINVAL;
	if (validate_bundle_impl(mat.bundle, static_cast<uint32_t>(mat.dims[0]),
	                         static_cast<uint32_t>(R),
	                         /*is_expert=*/false,
	                         /*expected_experts=*/1u,
	                         /*scan_g_idx=*/false) != 0)
		return -EINVAL;

	const uint32_t kind = awq_gptq_kind(mat.bundle.format_flags);
	if (kind != kAwqGptqKindAwqGemv) {
		if (row_off != 0u || n_rows != R)
			return -ENOTSUP;
		out = mat;
		return 0;
	}

	TensorView res = mat;
	res.ndims = 2u;
	res.dims[0] = mat.dims[0];
	res.dims[1] = n_rows;
	res.dims[2] = 1u;
	res.dims[3] = 1u;
	res.bundle.format_meta[0] = 0u;

	for (uint32_t p = 0u; p < mat.bundle.n_planes; p++) {
		size_t byte_off = 0u, byte_len = 0u;
		int rc = weight_plane_row_slice_span(mat.bundle.planes[p], R, row_off, n_rows,
		                                     byte_off, byte_len);
		if (rc != 0)
			return rc;
		res.bundle.planes[p].data = mat.bundle.planes[p].data + byte_off;
		res.bundle.planes[p].nbytes = byte_len;
		res.bundle.planes[p].expert_stride = static_cast<uint64_t>(byte_len);
	}
	res.data = res.bundle.planes[0].data;
	res.nbytes = res.bundle.planes[0].nbytes;
	out = std::move(res);
	return 0;
}

int awq_gptq_slice_expert_op(const TensorView &t3d, uint32_t expert_idx, uint64_t row_off,
                             uint64_t n_rows, TensorView &out)
{
	if (t3d.format != WeightFormat::AwqGptq || t3d.type != GgmlType::Unknown ||
	    t3d.ndims != 3u || !t3d.bundle.materialized)
		return -EINVAL;
	if (t3d.dims[0] == 0u || t3d.dims[1] == 0u || t3d.dims[2] == 0u || t3d.dims[0] > kU32Max ||
	    t3d.dims[1] > kU32Max || t3d.dims[2] > kU32Max)
		return -EINVAL;
	if (static_cast<uint64_t>(expert_idx) >= t3d.dims[2])
		return -EINVAL;

	const uint64_t R = t3d.dims[1];
	const uint64_t rows = (n_rows > 0u) ? n_rows : R;
	if (row_off > R || rows > R - row_off)
		return -EINVAL;

	if (validate_bundle_impl(t3d.bundle, static_cast<uint32_t>(t3d.dims[0]),
	                         static_cast<uint32_t>(R),
	                         /*is_expert=*/true, static_cast<uint32_t>(t3d.dims[2]),
	                         /*scan_g_idx=*/false) != 0)
		return -EINVAL;

	TensorView exp2d = t3d;
	exp2d.ndims = 2u;
	exp2d.dims[0] = t3d.dims[0];
	exp2d.dims[1] = R;
	exp2d.dims[2] = 1u;
	exp2d.dims[3] = 1u;

	for (uint32_t p = 0u; p < t3d.bundle.n_planes; p++) {
		uint64_t stride = 0u;
		size_t off = 0u, len = 0u;
		int rc = weight_plane_expert_slice_span(t3d.bundle.planes[p], R, expert_idx, 1u,
		                                        stride, off, len);
		if (rc != 0)
			return rc;
		exp2d.bundle.planes[p].data = t3d.bundle.planes[p].data + off;
		exp2d.bundle.planes[p].nbytes = len;
		exp2d.bundle.planes[p].expert_stride =
			(stride == 0u) ? 0u : static_cast<uint64_t>(len);
	}
	exp2d.data = exp2d.bundle.planes[0].data;
	exp2d.nbytes = exp2d.bundle.planes[0].nbytes;

	if (row_off == 0u && rows == R) {
		out = std::move(exp2d);
		return 0;
	}
	return awq_gptq_slice_rows_op(exp2d, row_off, rows, out);
}

inline bool row_bundle_ok(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, uint32_t &out_K,
                          uint32_t &out_R)
{
	if (!b.materialized || ne0 == 0u || ne0 > kU32Max)
		return false;
	const uint32_t K = static_cast<uint32_t>(ne0);
	const uint32_t kind = awq_gptq_kind(b.format_flags);
	uint64_t r_u64 = 0u;
	if (kind == kAwqGptqKindAwqGemv) {
		if (b.planes[0].row_bytes == 0u)
			return false;
		r_u64 = static_cast<uint64_t>(b.planes[0].nbytes) /
		        static_cast<uint64_t>(b.planes[0].row_bytes);
	} else {
		r_u64 = b.format_meta[0];
	}
	if (r_u64 == 0u || r_u64 > kU32Max || row_idx >= r_u64)
		return false;
	const uint32_t R = static_cast<uint32_t>(r_u64);
	if (validate_bundle_impl(b, K, R, /*is_expert=*/false, 1u, /*scan_g_idx=*/false) != 0)
		return false;
	out_K = K;
	out_R = R;
	return true;
}

void awq_gptq_dequant_row_op(const WeightBundle &b, uint64_t row_idx, uint64_t ne0, float *out)
{
	if (!out)
		return;
	uint32_t K = 0u, R = 0u;
	if (!row_bundle_ok(b, row_idx, ne0, K, R)) {
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}

	const uint32_t kind = awq_gptq_kind(b.format_flags);
	const bool has_qz = awq_gptq_has_qzeros(b.format_flags);
	const bool z_plus_1 = awq_gptq_zero_plus_one(b.format_flags);
	const bool has_gidx = awq_gptq_has_g_idx(b.format_flags);
	const uint32_t gs = b.group_size;
	const uint32_t ng = K / gs;
	const uint8_t *qw = b.planes[0].data;
	const uint8_t *sc = b.planes[1].data;
	const PlaneDtype sc_dt = b.planes[1].dtype;
	const uint8_t *qz = has_qz ? b.planes[2].data : nullptr;
	const uint64_t r = row_idx;

	if (kind == kAwqGptqKindAwqGemm) {
		const uint64_t r_words = static_cast<uint64_t>(R / 8u);
		const uint64_t col = r >> 3;
		const uint32_t shift = static_cast<uint32_t>(kAwqGemmReverseShift[r & 7u]);
		for (uint32_t g = 0u; g < ng; g++) {
			const float scale =
				read_scale_f32(sc, sc_dt, static_cast<uint64_t>(g) * R + r);
			uint32_t z = 8u;
			if (has_qz) {
				const uint32_t zw = read_u32_le_unaligned(
					qz +
					static_cast<size_t>(
						(static_cast<uint64_t>(g) * r_words + col) * 4u));
				z = (zw >> shift) & 0xFu;
			}
			const float zf = static_cast<float>(z);
			const uint32_t k0 = g * gs;
			for (uint32_t dk = 0u; dk < gs; dk++) {
				const uint32_t k = k0 + dk;
				const uint32_t ww = read_u32_le_unaligned(
					qw +
					static_cast<size_t>(
						(static_cast<uint64_t>(k) * r_words + col) * 4u));
				const uint32_t q = (ww >> shift) & 0xFu;
				out[k] = (static_cast<float>(q) - zf) * scale;
			}
		}
		return;
	}

	if (kind == kAwqGptqKindAwqGemv) {
		const uint8_t *qw_row =
			qw + static_cast<size_t>(r * static_cast<uint64_t>(b.planes[0].row_bytes));
		const uint8_t *sc_row =
			sc + static_cast<size_t>(r * static_cast<uint64_t>(b.planes[1].row_bytes));
		const uint8_t *qz_row =
			has_qz ? (qz + static_cast<size_t>(
					       r * static_cast<uint64_t>(b.planes[2].row_bytes)))
			       : nullptr;
		for (uint32_t g = 0u; g < ng; g++) {
			const float scale = read_scale_f32(sc_row, sc_dt, g);
			uint32_t z = 8u;
			if (has_qz) {
				const uint32_t zw = read_u32_le_unaligned(
					qz_row + static_cast<size_t>((g >> 3) * 4u));
				z = (zw >> ((g & 7u) * 4u)) & 0xFu;
			}
			const float zf = static_cast<float>(z);
			const uint32_t k0 = g * gs;
			for (uint32_t dk = 0u; dk < gs; dk++) {
				const uint32_t k = k0 + dk;
				const uint32_t ww = read_u32_le_unaligned(
					qw_row + static_cast<size_t>((k >> 3) * 4u));
				const uint32_t q = (ww >> ((k & 7u) * 4u)) & 0xFu;
				out[k] = (static_cast<float>(q) - zf) * scale;
			}
		}
		return;
	}

	/* Gptq (4-bit or 8-bit, optional qzeros, optional zero+1, optional g_idx) */
	const uint32_t bits = b.bits;
	const uint32_t pack = 32u / bits;
	const uint32_t mask = (1u << bits) - 1u;
	const uint32_t z_sym = 1u << (bits - 1u);
	const uint64_t r_pack = has_qz ? static_cast<uint64_t>(R / pack) : 0u;
	const uint64_t r_col = r / pack;
	const uint32_t r_sh = static_cast<uint32_t>((r % pack) * bits);
	const uint8_t *g_idx =
		has_gidx ? b.planes[awq_gptq_g_idx_plane(b.format_flags)].data : nullptr;

	for (uint32_t k = 0u; k < K; k++) {
		const uint64_t kp = static_cast<uint64_t>(k / pack);
		const uint32_t ww = read_u32_le_unaligned(
			qw + static_cast<size_t>((kp * static_cast<uint64_t>(R) + r) * 4u));
		const uint32_t q = (ww >> ((k % pack) * bits)) & mask;

		uint32_t g = 0u;
		if (has_gidx) {
			const int32_t gi =
				read_i32_le_unaligned(g_idx + static_cast<size_t>(k) * 4u);
			if (gi < 0 || static_cast<uint32_t>(gi) >= ng) {
				out[k] = 0.0f;
				continue;
			}
			g = static_cast<uint32_t>(gi);
		} else {
			g = k / gs;
		}

		const float scale = read_scale_f32(sc, sc_dt, static_cast<uint64_t>(g) * R + r);
		uint32_t z = z_sym;
		if (has_qz) {
			const uint32_t zw = read_u32_le_unaligned(
				qz + static_cast<size_t>(
					     (static_cast<uint64_t>(g) * r_pack + r_col) * 4u));
			const uint32_t z_raw = (zw >> r_sh) & mask;
			z = z_plus_1 ? (z_raw + 1u) : z_raw;
		}
		out[k] = (static_cast<float>(q) - static_cast<float>(z)) * scale;
	}
}

float awq_gptq_dot_row_op(const WeightBundle &b, uint64_t row_idx, const float *x, uint64_t ne0)
{
	if (!x)
		return 0.0f;
	uint32_t K = 0u, R = 0u;
	if (!row_bundle_ok(b, row_idx, ne0, K, R))
		return 0.0f;

	const uint32_t kind = awq_gptq_kind(b.format_flags);
	const bool has_qz = awq_gptq_has_qzeros(b.format_flags);
	const bool z_plus_1 = awq_gptq_zero_plus_one(b.format_flags);
	const bool has_gidx = awq_gptq_has_g_idx(b.format_flags);
	const uint32_t gs = b.group_size;
	const uint32_t ng = K / gs;
	const uint8_t *qw = b.planes[0].data;
	const uint8_t *sc = b.planes[1].data;
	const PlaneDtype sc_dt = b.planes[1].dtype;
	const uint8_t *qz = has_qz ? b.planes[2].data : nullptr;
	const uint64_t r = row_idx;

	double sum = 0.0;

	if (kind == kAwqGptqKindAwqGemm) {
		const uint64_t r_words = static_cast<uint64_t>(R / 8u);
		const uint64_t col = r >> 3;
		const uint32_t shift = static_cast<uint32_t>(kAwqGemmReverseShift[r & 7u]);
		for (uint32_t g = 0u; g < ng; g++) {
			const float scale =
				read_scale_f32(sc, sc_dt, static_cast<uint64_t>(g) * R + r);
			uint32_t z = 8u;
			if (has_qz) {
				const uint32_t zw = read_u32_le_unaligned(
					qz +
					static_cast<size_t>(
						(static_cast<uint64_t>(g) * r_words + col) * 4u));
				z = (zw >> shift) & 0xFu;
			}
			const float zf = static_cast<float>(z);
			const uint32_t k0 = g * gs;
			for (uint32_t dk = 0u; dk < gs; dk++) {
				const uint32_t k = k0 + dk;
				const uint32_t ww = read_u32_le_unaligned(
					qw +
					static_cast<size_t>(
						(static_cast<uint64_t>(k) * r_words + col) * 4u));
				const uint32_t q = (ww >> shift) & 0xFu;
				const float w = (static_cast<float>(q) - zf) * scale;
				sum += static_cast<double>(w) * static_cast<double>(x[k]);
			}
		}
		return static_cast<float>(sum);
	}

	if (kind == kAwqGptqKindAwqGemv) {
		const uint8_t *qw_row =
			qw + static_cast<size_t>(r * static_cast<uint64_t>(b.planes[0].row_bytes));
		const uint8_t *sc_row =
			sc + static_cast<size_t>(r * static_cast<uint64_t>(b.planes[1].row_bytes));
		const uint8_t *qz_row =
			has_qz ? (qz + static_cast<size_t>(
					       r * static_cast<uint64_t>(b.planes[2].row_bytes)))
			       : nullptr;
		for (uint32_t g = 0u; g < ng; g++) {
			const float scale = read_scale_f32(sc_row, sc_dt, g);
			uint32_t z = 8u;
			if (has_qz) {
				const uint32_t zw = read_u32_le_unaligned(
					qz_row + static_cast<size_t>((g >> 3) * 4u));
				z = (zw >> ((g & 7u) * 4u)) & 0xFu;
			}
			const float zf = static_cast<float>(z);
			const uint32_t k0 = g * gs;
			for (uint32_t dk = 0u; dk < gs; dk++) {
				const uint32_t k = k0 + dk;
				const uint32_t ww = read_u32_le_unaligned(
					qw_row + static_cast<size_t>((k >> 3) * 4u));
				const uint32_t q = (ww >> ((k & 7u) * 4u)) & 0xFu;
				const float w = (static_cast<float>(q) - zf) * scale;
				sum += static_cast<double>(w) * static_cast<double>(x[k]);
			}
		}
		return static_cast<float>(sum);
	}

	/* Gptq */
	const uint32_t bits = b.bits;
	const uint32_t pack = 32u / bits;
	const uint32_t mask = (1u << bits) - 1u;
	const uint32_t z_sym = 1u << (bits - 1u);
	const uint64_t r_pack = has_qz ? static_cast<uint64_t>(R / pack) : 0u;
	const uint64_t r_col = r / pack;
	const uint32_t r_sh = static_cast<uint32_t>((r % pack) * bits);
	const uint8_t *g_idx =
		has_gidx ? b.planes[awq_gptq_g_idx_plane(b.format_flags)].data : nullptr;

	for (uint32_t k = 0u; k < K; k++) {
		const uint64_t kp = static_cast<uint64_t>(k / pack);
		const uint32_t ww = read_u32_le_unaligned(
			qw + static_cast<size_t>((kp * static_cast<uint64_t>(R) + r) * 4u));
		const uint32_t q = (ww >> ((k % pack) * bits)) & mask;

		uint32_t g = 0u;
		if (has_gidx) {
			const int32_t gi =
				read_i32_le_unaligned(g_idx + static_cast<size_t>(k) * 4u);
			if (gi < 0 || static_cast<uint32_t>(gi) >= ng)
				continue;
			g = static_cast<uint32_t>(gi);
		} else {
			g = k / gs;
		}

		const float scale = read_scale_f32(sc, sc_dt, static_cast<uint64_t>(g) * R + r);
		uint32_t z = z_sym;
		if (has_qz) {
			const uint32_t zw = read_u32_le_unaligned(
				qz + static_cast<size_t>(
					     (static_cast<uint64_t>(g) * r_pack + r_col) * 4u));
			const uint32_t z_raw = (zw >> r_sh) & mask;
			z = z_plus_1 ? (z_raw + 1u) : z_raw;
		}
		const float w = (static_cast<float>(q) - static_cast<float>(z)) * scale;
		sum += static_cast<double>(w) * static_cast<double>(x[k]);
	}
	return static_cast<float>(sum);
}

void awq_gptq_plan_rows_op(const WeightBundle &src, uint64_t K, uint64_t R, uint64_t row_off,
                           uint64_t n_rows, WeightSlicePlan &out)
{
	out = WeightSlicePlan{};
	out.status = SlicePlanStatus::HardError;
	out.err_code = -EINVAL;

	if (src.format != WeightFormat::AwqGptq || src.ggml_type != GgmlType::Unknown || K == 0u ||
	    R == 0u || K > kU32Max || R > kU32Max || n_rows == 0u || row_off > R ||
	    n_rows > R - row_off)
		return;

	WeightBundle meta_parent = src;
	meta_parent.materialized = false;
	for (uint32_t p = 0u; p < meta_parent.n_planes && p < kMaxWeightPlanes; p++)
		meta_parent.planes[p].data = nullptr;
	if (validate_bundle_impl(meta_parent, static_cast<uint32_t>(K), static_cast<uint32_t>(R),
	                         /*is_expert=*/false, /*expected_experts=*/1u,
	                         /*scan_g_idx=*/false) != 0)
		return;

	const uint32_t kind = awq_gptq_kind(src.format_flags);
	if (kind != kAwqGptqKindAwqGemv) {
		if (row_off != 0u || n_rows != R) {
			out.status = SlicePlanStatus::Unsliceable;
			out.err_code = -ENOTSUP;
			return;
		}
		WeightBundle dst = meta_parent;
		for (uint32_t p = 0u; p < dst.n_planes; p++) {
			out.spans[p] = {static_cast<uint8_t>(p), 0u, dst.planes[p].nbytes,
			                dst.planes[p].tile_row_phase};
			dst.planes[p].data = nullptr;
			dst.planes[p].expert_stride = 0u;
		}
		out.status = SlicePlanStatus::Ready;
		out.err_code = 0;
		out.K = K;
		out.R = n_rows;
		out.out_meta = dst;
		return;
	}

	WeightBundle dst = meta_parent;
	dst.format_meta[0] = 0u;
	for (uint32_t p = 0u; p < meta_parent.n_planes; p++) {
		size_t byte_off = 0u, byte_len = 0u;
		uint16_t row_phase = 0u;
		const int s_rc = weight_plane_row_slice_span(
			meta_parent.planes[p], R, row_off, n_rows, byte_off, byte_len, &row_phase);
		if (s_rc == -ENOTSUP) {
			out.status = SlicePlanStatus::Unsliceable;
			out.err_code = -ENOTSUP;
			return;
		}
		if (s_rc != 0)
			return;
		out.spans[p] = {static_cast<uint8_t>(p), byte_off, byte_len, row_phase};
		dst.planes[p].data = nullptr;
		dst.planes[p].nbytes = byte_len;
		dst.planes[p].expert_stride = 0u;
		dst.planes[p].tile_row_phase = row_phase;
	}
	out.status = SlicePlanStatus::Ready;
	out.err_code = 0;
	out.K = K;
	out.R = n_rows;
	out.out_meta = dst;
}

const QuantCpuOps kAwqGptqCpuOps = {
	WeightFormat::AwqGptq,
	"AwqGptq",
	awq_gptq_validate_matrix_op,
	awq_gptq_validate_expert_op,
	awq_gptq_slice_rows_op,
	awq_gptq_slice_expert_op,
	awq_gptq_dequant_row_op,
	awq_gptq_dot_row_op,
	nullptr,
	awq_gptq_plan_rows_op,
};

} /* namespace */

int awq_gptq_validate_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, bool is_expert,
                             uint32_t expected_experts)
{
	return validate_bundle_impl(wb, K, R, is_expert, expected_experts, /*scan_g_idx=*/true);
}

const QuantCpuOps &awq_gptq_cpu_ops()
{
	return kAwqGptqCpuOps;
}

} /* namespace cinder */
