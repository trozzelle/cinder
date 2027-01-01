/*
 * Cinder: formats/fitq/fitq_records_quant.cpp
 *
 * FITQ model config loading, signs record indexing, and quantized FITQ record
 * parsing (packed, plain8, int8row, packedrow).
 */

#include "base/json.h"
#include "core/model_config.h"
#include "formats/fitq/internal/fitq_store_internal.h"
#include "formats/fitq_store.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_fitq.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace cinder
{

using fitq_detail::check_fp16_scales_finite_nonzero;
using fitq_detail::check_record_allowed_keys;
using fitq_detail::check_unused_sign_bits_zero;
using fitq_detail::ExpertBucketKey;
using fitq_detail::get_strict_real;
using fitq_detail::get_strict_u64;
using fitq_detail::is_pow2_u64;
using fitq_detail::kU32Max;
using fitq_detail::log2_pow2_u32;
using fitq_detail::mul_u64;
using fitq_detail::PartSlice;
using fitq_detail::set_err;
using fitq_detail::SignRecord;

int FitqStore::index_signs_records(OpenCtx &ctx, std::string *err)
{
	/* ---- 5. Index and validate all `signs` records (§5.5); bit contents only when verifying payload ---- */
	for (const auto &rkv : ctx.parsed_records) {
		const std::string &rname = rkv.first;
		const ParsedRecord &pr = rkv.second;
		if (pr.kind != "signs")
			continue;
		static const std::set<std::string_view> kSignsKeys = {
			"kind", "role", "shape", "parts", "n", "block", "layer",
		};
		if (!check_record_allowed_keys(*pr.obj, kSignsKeys)) {
			set_err(err, "unexpected key on signs record '" + rname + "'");
			return -EINVAL;
		}
		uint64_t n = 0u, block = 0u;
		auto n_it = pr.obj->find("n");
		auto b_it = pr.obj->find("block");
		if (n_it == pr.obj->end() || b_it == pr.obj->end() ||
		    !get_strict_u64(&n_it->second, n) || !get_strict_u64(&b_it->second, block) ||
		    n == 0u || n > kU32Max || !is_pow2_u64(block) || (n % block) != 0u ||
		    pr.shape.size() != 1u || pr.shape[0] != n) {
			set_err(err, "invalid signs metadata/shape on '" + rname + "'");
			return -EINVAL;
		}
		if (pr.parts.size() != 1u || pr.parts.count("bits") == 0u) {
			set_err(err, "signs record '" + rname + "' must have exactly part 'bits'");
			return -EINVAL;
		}
		const PartSlice &bits = pr.parts.at("bits");
		const uint64_t need_bytes = ((n + 31u) / 32u) * 4u;
		if (bits.nbytes != need_bytes ||
		    (ctx.verify_payload && !check_unused_sign_bits_zero(bits.data, n))) {
			set_err(err, "invalid signs bits size or non-zero unused bits on '" +
			                     rname + "'");
			return -EINVAL;
		}
		ctx.signs_map.emplace(rname, SignRecord{static_cast<uint32_t>(n),
		                                        static_cast<uint32_t>(block), bits.data,
		                                        static_cast<size_t>(bits.nbytes)});
	}
	return 0;
}

int FitqStore::register_fitq_matrix(OpenCtx &ctx, const std::string &rname,
                                    const std::string &canon, int32_t exp_idx,
                                    const std::string &exp_kind, uint32_t exp_layer,
                                    const FitqMatrixSrc &src, std::string *err)
{
	if (exp_idx >= 0) {
		auto &emap = ctx.expert_buckets[ExpertBucketKey{exp_layer, exp_kind}];
		if (!emap.emplace(static_cast<uint32_t>(exp_idx), src).second) {
			set_err(err, "duplicate FITQ expert record '" + rname + "'");
			return -EINVAL;
		}
		return 0;
	}
	if (recipe_index_.count(canon) != 0u) {
		set_err(err, "duplicate canonical tensor '" + canon + "'");
		return -EINVAL;
	}

	TensorRecipe rec{};
	rec.transform = TransformKind::FitqDense;
	rec.fitq_dense = src;
	rec.view.name = canon;
	rec.view.format = WeightFormat::Fitq;
	rec.view.type = GgmlType::Unknown;
	rec.view.ndims = 2u;
	rec.view.dims[0] = src.K;
	rec.view.dims[1] = src.R;
	rec.view.data = src.w_data;
	rec.view.nbytes = src.w_nbytes;

	WeightBundle &wb = rec.view.bundle;
	const bool has_si = (src.rot_in_log2 > 0u);
	const bool has_so = (src.rot_out_log2 > 0u);
	wb = WeightBundle{};
	wb.format = WeightFormat::Fitq;
	wb.ggml_type = GgmlType::Unknown;
	wb.format_flags = fitq_pack_flags(src.kind, src.code, src.rot_in_log2, src.rot_out_log2,
	                                  has_si, has_so, false);
	wb.format_meta[0] = fitq_pack_meta0(src.unit_f32_bits, src.words_param);
	wb.format_meta[1] = 0u;
	wb.n_planes = fitq_expected_n_planes(wb.format_flags);
	wb.materialized = true;

	if (src.kind == FitqKind::Packed) {
		const FitqCodeSpec *sp = fitq_code_spec(src.code);
		wb.bits = sp ? (sp->bits_half / 2u) : 0u;
		wb.planes[0].data = src.w_data;
		wb.planes[0].nbytes = src.w_nbytes;
		wb.planes[0].dtype = PlaneDtype::U32;
		wb.planes[0].layout = PlaneLayout::Tiled2D;
		wb.planes[0].tile_r = kFitqTileDim;
		wb.planes[0].tile_k = kFitqTileDim;
		wb.planes[0].row_bytes =
			static_cast<uint32_t>((static_cast<uint64_t>(src.K) / kFitqTileDim) *
		                              static_cast<uint64_t>(src.words_param) * 4u);
	} else if (src.kind == FitqKind::PackedRow) {
		const FitqCodeSpec *sp = fitq_code_spec(src.code);
		wb.bits = sp ? (sp->bits_half / 2u) : 0u;
		wb.planes[0].data = src.w_data;
		wb.planes[0].nbytes = src.w_nbytes;
		wb.planes[0].dtype = PlaneDtype::U32;
		wb.planes[0].layout = PlaneLayout::RowMajor;
		wb.planes[0].row_bytes = src.words_param * 4u;
	} else {
		wb.bits = 8u;
		wb.planes[0].data = src.w_data;
		wb.planes[0].nbytes = src.w_nbytes;
		wb.planes[0].dtype = PlaneDtype::U8;
		wb.planes[0].layout = PlaneLayout::RowMajor;
		wb.planes[0].row_bytes = src.K;
	}

	wb.planes[1].data = src.s_row_data;
	wb.planes[1].nbytes = src.s_row_nbytes;
	wb.planes[1].dtype = PlaneDtype::F16;
	wb.planes[1].layout = PlaneLayout::OutputVec;
	wb.planes[1].row_bytes = 2u;

	if (has_si) {
		const uint32_t idx = fitq_sign_in_plane(wb.format_flags);
		wb.planes[idx].data = src.sign_in_data;
		wb.planes[idx].nbytes = src.sign_in_nbytes;
		wb.planes[idx].dtype = PlaneDtype::U32;
		wb.planes[idx].layout = PlaneLayout::InputVec;
	}
	if (has_so) {
		const uint32_t idx = fitq_out_signs_plane(wb.format_flags);
		wb.planes[idx].data = src.out_signs_data;
		wb.planes[idx].nbytes = src.out_signs_nbytes;
		wb.planes[idx].dtype = PlaneDtype::U32;
		wb.planes[idx].layout = PlaneLayout::Tiled2D;
		wb.planes[idx].tile_r = 32u;
		wb.planes[idx].tile_k = 1u;
		wb.planes[idx].row_bytes = 4u;
	}

	recipe_index_[canon] = recipes_.size();
	recipes_.push_back(std::move(rec));
	return 0;
}

int FitqStore::parse_quant_tensor_record(OpenCtx &ctx, const std::string &rname,
                                         const std::string &canon, int32_t exp_idx,
                                         const std::string &exp_kind, uint32_t exp_layer,
                                         const ParsedRecord &pr, std::string *err)
{
	const bool vp = ctx.verify_payload;
	const auto &signs_map = ctx.signs_map;

	auto parse_rotation_fields = [&](uint64_t N, uint64_t K, uint32_t &rot_in_log2,
	                                 uint32_t &rot_out_log2, const uint8_t *&si_ptr,
	                                 size_t &si_bytes, const uint8_t *&so_ptr,
	                                 size_t &so_bytes) -> int {
		uint64_t ri = 0u, ro = 0u;
		auto ri_it = pr.obj->find("rot_in");
		auto ro_it = pr.obj->find("rot_out");
		auto si_it = pr.obj->find("sign_in");
		if (ri_it == pr.obj->end() || ro_it == pr.obj->end() || si_it == pr.obj->end() ||
		    !get_strict_u64(&ri_it->second, ri) || !get_strict_u64(&ro_it->second, ro)) {
			set_err(err,
			        "missing or invalid rot_in/rot_out/sign_in on '" + rname + "'");
			return -EINVAL;
		}
		if (!is_pow2_u64(ri) || !is_pow2_u64(ro) || (K % ri) != 0u || (N % ro) != 0u) {
			set_err(err, "invalid rot_in/rot_out power-of-two divisibility on '" +
			                     rname + "'");
			return -EINVAL;
		}
		if (ri > (1u << kFitqMaxRotInLog2) || ro > (1u << kFitqMaxRotOutLog2)) {
			set_err(err, "rot_in/rot_out exceeds engine must-support limit on '" +
			                     rname + "'");
			return -ENOTSUP;
		}
		rot_in_log2 = log2_pow2_u32(static_cast<uint32_t>(ri));
		rot_out_log2 = log2_pow2_u32(static_cast<uint32_t>(ro));

		si_ptr = nullptr;
		si_bytes = 0u;
		if (ri == 1u) {
			if (!si_it->second.is_null()) {
				set_err(err,
				        "sign_in must be null when rot_in == 1 on '" + rname + "'");
				return -EINVAL;
			}
		} else {
			if (!si_it->second.is_string()) {
				set_err(err,
				        "sign_in must name a signs record when rot_in > 1 on '" +
				                rname + "'");
				return -EINVAL;
			}
			auto s_it = signs_map.find(si_it->second.as_string());
			if (s_it == signs_map.end() || s_it->second.n != K ||
			    s_it->second.block != ri) {
				set_err(err, "sign_in target missing or mismatched (n/block) on '" +
				                     rname + "'");
				return -EINVAL;
			}
			si_ptr = s_it->second.data;
			si_bytes = s_it->second.nbytes;
		}

		so_ptr = nullptr;
		so_bytes = 0u;
		auto so_it = pr.parts.find("out_signs");
		if (ro == 1u) {
			if (so_it != pr.parts.end()) {
				set_err(err, "out_signs part forbidden when rot_out == 1 on '" +
				                     rname + "'");
				return -EINVAL;
			}
		} else {
			const uint64_t need_so = ((N + 31u) / 32u) * 4u;
			if (so_it == pr.parts.end() || so_it->second.nbytes != need_so ||
			    (vp && !check_unused_sign_bits_zero(so_it->second.data, N))) {
				set_err(err,
				        "missing or invalid out_signs part on '" + rname + "'");
				return -EINVAL;
			}
			so_ptr = so_it->second.data;
			so_bytes = static_cast<size_t>(so_it->second.nbytes);
		}
		return 0;
	};

	auto parse_code_fields = [&](const FitqCodeSpec *&out_spec,
	                             uint32_t &out_unit_bits) -> int {
		auto code_it = pr.obj->find("code");
		auto effort_it = pr.obj->find("effort");
		auto unit_it = pr.obj->find("unit");
		auto centre_it = pr.obj->find("centre");
		auto L_it = pr.obj->find("L");
		auto kS_it = pr.obj->find("kS");
		auto V_it = pr.obj->find("V");
		if (code_it == pr.obj->end() || !code_it->second.is_string() ||
		    effort_it == pr.obj->end() || !effort_it->second.is_string() ||
		    unit_it == pr.obj->end() || centre_it == pr.obj->end() ||
		    L_it == pr.obj->end() || kS_it == pr.obj->end() || V_it == pr.obj->end()) {
			set_err(err, "missing code/effort/unit/centre/L/kS/V on '" + rname + "'");
			return -EINVAL;
		}
		out_spec = fitq_code_spec_by_name(code_it->second.as_string());
		if (!out_spec) {
			set_err(err, "unknown FITQ code '" + code_it->second.as_string() +
			                     "' on needed record '" + rname + "'");
			return -ENOTSUP;
		}
		double unit_d = 0.0, centre_d = 0.0;
		uint64_t L_v = 0u, kS_v = 0u, V_v = 0u;
		if (!get_strict_real(&unit_it->second, unit_d) ||
		    !get_strict_real(&centre_it->second, centre_d) ||
		    !get_strict_u64(&L_it->second, L_v) || !get_strict_u64(&kS_it->second, kS_v) ||
		    !get_strict_u64(&V_it->second, V_v)) {
			set_err(err, "wrong JSON type for unit/centre/L/kS/V on '" + rname + "'");
			return -EINVAL;
		}
		const float unit_f = static_cast<float>(unit_d);
		if (!std::isfinite(unit_f) || unit_f <= 0.0f ||
		    static_cast<double>(unit_f) != unit_d) {
			set_err(err, "unit is not finite positive exact fp32 on '" + rname + "'");
			return -EINVAL;
		}
		const double expected_centre = static_cast<double>(out_spec->centre256) / 256.0;
		if (centre_d != expected_centre || L_v != out_spec->L || kS_v != out_spec->kS ||
		    V_v != 4u) {
			set_err(err, "redundant code constants (centre/L/kS/V) mismatch on '" +
			                     rname + "'");
			return -EINVAL;
		}
		std::memcpy(&out_unit_bits, &unit_f, sizeof(out_unit_bits));
		return 0;
	};

	if (pr.kind == "packed") {
		static const std::set<std::string_view> kPackedKeys = {
			"kind",   "role", "shape", "parts", "layer",  "code",    "effort",  "unit",
			"centre", "L",    "kS",    "V",     "rot_in", "rot_out", "sign_in",
		};
		if (!check_record_allowed_keys(*pr.obj, kPackedKeys)) {
			set_err(err, "unexpected key on packed record '" + rname + "'");
			return -EINVAL;
		}
		if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
		    (pr.shape[0] % 16u) != 0u || (pr.shape[1] % 16u) != 0u ||
		    pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
			set_err(err, "invalid packed shape on '" + rname + "'");
			return -EINVAL;
		}
		const uint64_t N = pr.shape[0], K = pr.shape[1];
		const FitqCodeSpec *spec = nullptr;
		uint32_t unit_bits = 0u;
		int rc = parse_code_fields(spec, unit_bits);
		if (rc != 0)
			return rc;

		uint32_t ri_log2 = 0u, ro_log2 = 0u;
		const uint8_t *si_ptr = nullptr, *so_ptr = nullptr;
		size_t si_bytes = 0u, so_bytes = 0u;
		rc = parse_rotation_fields(N, K, ri_log2, ro_log2, si_ptr, si_bytes, so_ptr,
		                           so_bytes);
		if (rc != 0)
			return rc;

		const size_t expected_parts = (ro_log2 > 0u) ? 3u : 2u;
		auto st_it = pr.parts.find("streams");
		auto sr_it = pr.parts.find("s_row");
		const uint64_t strip_bytes = (K / 16u) * static_cast<uint64_t>(spec->W) * 4u;
		uint64_t need_streams = 0u;
		const uint64_t need_srow = N * 2u;
		if (strip_bytes == 0u || strip_bytes > kU32Max ||
		    !mul_u64(N / 16u, strip_bytes, need_streams) ||
		    pr.parts.size() != expected_parts || st_it == pr.parts.end() ||
		    sr_it == pr.parts.end() || st_it->second.nbytes != need_streams ||
		    sr_it->second.nbytes != need_srow ||
		    (vp && !check_fp16_scales_finite_nonzero(sr_it->second.data, N))) {
			set_err(err, "invalid packed parts or s_row scales on '" + rname + "'");
			return -EINVAL;
		}

		FitqMatrixSrc src{};
		src.kind = FitqKind::Packed;
		src.code = spec->code;
		src.K = static_cast<uint32_t>(K);
		src.R = static_cast<uint32_t>(N);
		src.rot_in_log2 = ri_log2;
		src.rot_out_log2 = ro_log2;
		src.unit_f32_bits = unit_bits;
		src.words_param = spec->W;
		src.w_data = st_it->second.data;
		src.w_nbytes = static_cast<size_t>(st_it->second.nbytes);
		src.s_row_data = sr_it->second.data;
		src.s_row_nbytes = static_cast<size_t>(sr_it->second.nbytes);
		src.sign_in_data = si_ptr;
		src.sign_in_nbytes = si_bytes;
		src.out_signs_data = so_ptr;
		src.out_signs_nbytes = so_bytes;

		return register_fitq_matrix(ctx, rname, canon, exp_idx, exp_kind, exp_layer, src,
		                            err);
	}

	if (pr.kind == "plain8") {
		static const std::set<std::string_view> kPlain8Keys = {
			"kind", "role", "shape", "parts", "layer", "rot_in", "rot_out", "sign_in",
		};
		if (!check_record_allowed_keys(*pr.obj, kPlain8Keys)) {
			set_err(err, "unexpected key on plain8 record '" + rname + "'");
			return -EINVAL;
		}
		if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
		    (pr.shape[0] % 16u) != 0u || (pr.shape[1] % 16u) != 0u ||
		    pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
			set_err(err, "invalid plain8 shape on '" + rname + "'");
			return -EINVAL;
		}
		const uint64_t N = pr.shape[0], K = pr.shape[1];
		uint32_t ri_log2 = 0u, ro_log2 = 0u;
		const uint8_t *si_ptr = nullptr, *so_ptr = nullptr;
		size_t si_bytes = 0u, so_bytes = 0u;
		int rc = parse_rotation_fields(N, K, ri_log2, ro_log2, si_ptr, si_bytes, so_ptr,
		                               so_bytes);
		if (rc != 0)
			return rc;

		const size_t expected_parts = (ro_log2 > 0u) ? 3u : 2u;
		auto u8_it = pr.parts.find("u8");
		auto sr_it = pr.parts.find("s_row");
		uint64_t need_u8 = 0u;
		if (pr.parts.size() != expected_parts || u8_it == pr.parts.end() ||
		    sr_it == pr.parts.end() || !mul_u64(N, K, need_u8) ||
		    u8_it->second.nbytes != need_u8 || sr_it->second.nbytes != N * 2u ||
		    (vp && !check_fp16_scales_finite_nonzero(sr_it->second.data, N))) {
			set_err(err, "invalid plain8 parts or s_row scales on '" + rname + "'");
			return -EINVAL;
		}

		FitqMatrixSrc src{};
		src.kind = FitqKind::Plain8;
		src.code = FitqCode::None;
		src.K = static_cast<uint32_t>(K);
		src.R = static_cast<uint32_t>(N);
		src.rot_in_log2 = ri_log2;
		src.rot_out_log2 = ro_log2;
		src.unit_f32_bits = 0x3F800000u;
		src.words_param = 0u;
		src.w_data = u8_it->second.data;
		src.w_nbytes = static_cast<size_t>(u8_it->second.nbytes);
		src.s_row_data = sr_it->second.data;
		src.s_row_nbytes = static_cast<size_t>(sr_it->second.nbytes);
		src.sign_in_data = si_ptr;
		src.sign_in_nbytes = si_bytes;
		src.out_signs_data = so_ptr;
		src.out_signs_nbytes = so_bytes;

		return register_fitq_matrix(ctx, rname, canon, exp_idx, exp_kind, exp_layer, src,
		                            err);
	}

	if (pr.kind == "int8row") {
		static const std::set<std::string_view> kInt8RowKeys = {
			"kind", "role", "shape", "parts", "layer",
		};
		if (!check_record_allowed_keys(*pr.obj, kInt8RowKeys) || exp_idx >= 0) {
			set_err(err,
			        "unexpected key or expert role on int8row record '" + rname + "'");
			return -EINVAL;
		}
		if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
		    pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
			set_err(err, "invalid int8row shape on '" + rname + "'");
			return -EINVAL;
		}
		const uint64_t R = pr.shape[0], d = pr.shape[1];
		auto u8_it = pr.parts.find("u8");
		auto sc_it = pr.parts.find("scale");
		uint64_t need_u8 = 0u;
		if (pr.parts.size() != 2u || u8_it == pr.parts.end() || sc_it == pr.parts.end() ||
		    !mul_u64(R, d, need_u8) || u8_it->second.nbytes != need_u8 ||
		    sc_it->second.nbytes != R * 2u ||
		    (vp && !check_fp16_scales_finite_nonzero(sc_it->second.data, R))) {
			set_err(err, "invalid int8row parts or scales on '" + rname + "'");
			return -EINVAL;
		}
		FitqMatrixSrc src{};
		src.kind = FitqKind::Int8Row;
		src.code = FitqCode::None;
		src.K = static_cast<uint32_t>(d);
		src.R = static_cast<uint32_t>(R);
		src.unit_f32_bits = 0x3F800000u;
		src.w_data = u8_it->second.data;
		src.w_nbytes = static_cast<size_t>(u8_it->second.nbytes);
		src.s_row_data = sc_it->second.data;
		src.s_row_nbytes = static_cast<size_t>(sc_it->second.nbytes);
		return register_fitq_matrix(ctx, rname, canon, -1, "", 0u, src, err);
	}

	/* pr.kind == "packedrow" */
	static const std::set<std::string_view> kPackedRowKeys = {
		"kind",   "role", "shape",  "parts", "layer", "code",
		"effort", "unit", "centre", "L",     "kS",    "V",
	};
	if (!check_record_allowed_keys(*pr.obj, kPackedRowKeys) || exp_idx >= 0) {
		set_err(err, "unexpected key or expert role on packedrow record '" + rname + "'");
		return -EINVAL;
	}
	if (pr.shape.size() != 2u || pr.shape[0] == 0u || pr.shape[1] == 0u ||
	    (pr.shape[1] % 32u) != 0u || pr.shape[0] > kU32Max || pr.shape[1] > kU32Max) {
		set_err(err, "invalid packedrow shape on '" + rname + "'");
		return -EINVAL;
	}
	const uint64_t R = pr.shape[0], d = pr.shape[1];
	const FitqCodeSpec *spec = nullptr;
	uint32_t unit_bits = 0u;
	int rc = parse_code_fields(spec, unit_bits);
	if (rc != 0)
		return rc;

	const uint32_t S = fitq_packedrow_row_words(*spec, static_cast<uint32_t>(d));
	auto st_it = pr.parts.find("streams");
	auto sc_it = pr.parts.find("scale");
	uint64_t need_streams = 0u;
	if (S == 0u || pr.parts.size() != 2u || st_it == pr.parts.end() ||
	    sc_it == pr.parts.end() || !mul_u64(R, static_cast<uint64_t>(S) * 4u, need_streams) ||
	    st_it->second.nbytes != need_streams || sc_it->second.nbytes != R * 2u ||
	    (vp && !check_fp16_scales_finite_nonzero(sc_it->second.data, R))) {
		set_err(err, "invalid packedrow parts or scales on '" + rname + "'");
		return -EINVAL;
	}

	/* Validate tail-piece zero pad bits on every row (§5.6, §11.1) */
	const uint32_t rem = static_cast<uint32_t>(d & 255u);
	if (vp && rem != 0u) {
		const uint32_t full_words = static_cast<uint32_t>(d / 256u) * spec->W;
		const uint32_t tail_words = S - full_words;
		uint32_t tw[48];
		for (uint64_t r = 0u; r < R; r++) {
			const uint8_t *tp = st_it->second.data + (r * S + full_words) * 4u;
			for (uint32_t i = 0u; i < tail_words && i < 48u; i++)
				tw[i] = read_u32_le(tp + i * 4u);
			if (fitq_check_pad_bits(*spec, tw, rem) != 0) {
				set_err(err,
				        "non-zero pad bits in packedrow tail on '" + rname + "'");
				return -EINVAL;
			}
		}
	}

	FitqMatrixSrc src{};
	src.kind = FitqKind::PackedRow;
	src.code = spec->code;
	src.K = static_cast<uint32_t>(d);
	src.R = static_cast<uint32_t>(R);
	src.unit_f32_bits = unit_bits;
	src.words_param = S;
	src.w_data = st_it->second.data;
	src.w_nbytes = static_cast<size_t>(st_it->second.nbytes);
	src.s_row_data = sc_it->second.data;
	src.s_row_nbytes = static_cast<size_t>(sc_it->second.nbytes);
	return register_fitq_matrix(ctx, rname, canon, -1, "", 0u, src, err);
}

} /* namespace cinder */
