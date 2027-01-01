/*
 * Cinder: formats/fitq/fitq_records_exact_and_stack.cpp
 *
 * FITQ exact/PLE record parsing, tensor-record orchestration, routed expert
 * stacking into 3D [K, R, E] bundles, config/PLE reconciliation, and open().
 */

#include "base/log.h"
#include "core/model_config.h"
#include "formats/fitq/internal/fitq_store_internal.h"
#include "formats/fitq_store.h"
#include "formats/hf_config.h"
#include "quant/quant_fitq.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cinder
{
namespace
{

using fitq_detail::check_record_allowed_keys;
using fitq_detail::ends_with;
using fitq_detail::ExpertBucketKey;
using fitq_detail::kU32Max;
using fitq_detail::MetaNames;
using fitq_detail::mul_u64;
using fitq_detail::set_err;
using fitq_detail::starts_with;

bool exact_dtype_info(std::string_view name, size_t &item_bytes, PlaneDtype &pd)
{
	struct Entry {
		std::string_view name;
		size_t item_bytes;
		PlaneDtype pd;
	};
	static constexpr Entry kTable[] = {
		{"BOOL", 1u, PlaneDtype::U8},         {"U8", 1u, PlaneDtype::U8},
		{"I8", 1u, PlaneDtype::Unknown},      {"U16", 2u, PlaneDtype::Unknown},
		{"I16", 2u, PlaneDtype::I16},         {"U32", 4u, PlaneDtype::U32},
		{"I32", 4u, PlaneDtype::I32},         {"U64", 8u, PlaneDtype::Unknown},
		{"I64", 8u, PlaneDtype::Unknown},     {"F16", 2u, PlaneDtype::F16},
		{"BF16", 2u, PlaneDtype::BF16},       {"F32", 4u, PlaneDtype::F32},
		{"F64", 8u, PlaneDtype::Unknown},     {"F8_E4M3", 1u, PlaneDtype::F8E4M3},
		{"F8_E5M2", 1u, PlaneDtype::Unknown},
	};
	for (const Entry &e : kTable) {
		if (e.name == name) {
			item_bytes = e.item_bytes;
			pd = e.pd;
			return true;
		}
	}
	pd = PlaneDtype::Unknown;
	return false;
}

/* Map a FITQ record name to a Cinder canonical tensor name using meta.names. */
bool map_fitq_record_name(const std::string &name, const MetaNames &names, const ModelConfig &cfg,
                          std::string &out_canon, int32_t &out_exp_idx, std::string &out_exp_kind,
                          uint32_t &out_exp_layer)
{
	out_exp_idx = -1;
	out_exp_kind.clear();
	out_exp_layer = 0u;

	if (name == names.embedding) {
		out_canon = "token_embd.weight";
		return true;
	}
	if (name == names.head) {
		out_canon = "output.weight";
		return true;
	}

	if (starts_with(name, names.layers)) {
		const size_t pfx_len = names.layers.size();
		const size_t dot = name.find('.', pfx_len);
		if (dot != std::string::npos && dot > pfx_len) {
			uint64_t layer_u64 = 0u;
			bool ok = true;
			for (size_t i = pfx_len; i < dot; i++) {
				if (name[i] < '0' || name[i] > '9') {
					ok = false;
					break;
				}
				layer_u64 = layer_u64 * 10u + static_cast<uint64_t>(name[i] - '0');
				if (layer_u64 > kU32Max) {
					ok = false;
					break;
				}
			}
			if (ok) {
				const uint32_t layer = static_cast<uint32_t>(layer_u64);
				const std::string sub = name.substr(dot + 1u);
				const std::string exp_pfx = names.experts + ".";
				if (starts_with(sub, exp_pfx)) {
					const size_t es = exp_pfx.size();
					const size_t edot = sub.find('.', es);
					if (edot != std::string::npos && edot > es) {
						uint64_t eidx_u64 = 0u;
						bool eok = true;
						for (size_t i = es; i < edot; i++) {
							if (sub[i] < '0' || sub[i] > '9') {
								eok = false;
								break;
							}
							eidx_u64 =
								eidx_u64 * 10u +
								static_cast<uint64_t>(sub[i] - '0');
							if (eidx_u64 >
							    static_cast<uint64_t>(
								    std::numeric_limits<
									    int32_t>::max())) {
								eok = false;
								break;
							}
						}
						if (eok) {
							const std::string suffix =
								sub.substr(edot + 1u);
							if (suffix == "gate_up" ||
							    suffix == "down") {
								out_exp_idx = static_cast<int32_t>(
									eidx_u64);
								out_exp_kind = suffix;
								out_exp_layer = layer;
								out_canon = "blk." +
								            std::to_string(layer) +
								            ".ffn_" + suffix +
								            "_exps.weight";
								return true;
							}
						}
					}
				}
				const std::string normalized =
					"layers." + std::to_string(layer) + "." + sub;
				return hf_map_to_canonical(normalized, cfg, out_canon, &out_exp_idx,
				                           &out_exp_kind, &out_exp_layer);
			}
		}
	}

	return hf_map_to_canonical(hf_strip_prefix(name), cfg, out_canon, &out_exp_idx,
	                           &out_exp_kind, &out_exp_layer);
}

size_t align16(size_t n)
{
	return (n + 15u) & ~size_t{15u};
}

} /* namespace */

int FitqStore::parse_exact_tensor_record(OpenCtx &ctx, const std::string &rname,
                                         const std::string &canon, const ParsedRecord &pr,
                                         std::string *err)
{
	static const std::set<std::string_view> kExactKeys = {
		"kind", "role", "shape", "parts", "layer", "dtype",
	};
	if (!check_record_allowed_keys(*pr.obj, kExactKeys)) {
		set_err(err, "unexpected key or expert role on exact record '" + rname + "'");
		return -EINVAL;
	}
	auto dt_it = pr.obj->find("dtype");
	if (dt_it == pr.obj->end() || !dt_it->second.is_string()) {
		set_err(err, "missing dtype on exact record '" + rname + "'");
		return -EINVAL;
	}
	size_t item_bytes = 0u;
	PlaneDtype pd = PlaneDtype::Unknown;
	const std::string &dt_str = dt_it->second.as_string();
	if (!exact_dtype_info(dt_str, item_bytes, pd)) {
		set_err(err,
		        "unknown exact dtype '" + dt_str + "' on needed record '" + rname + "'");
		return -ENOTSUP;
	}
	auto data_it = pr.parts.find("data");
	uint64_t nelem = 1u;
	for (uint64_t d : pr.shape) {
		if (!mul_u64(nelem, d, nelem)) {
			set_err(err, "exact shape overflow on '" + rname + "'");
			return -EINVAL;
		}
	}
	uint64_t need_bytes = 0u;
	if (pr.parts.size() != 1u || data_it == pr.parts.end() ||
	    !mul_u64(nelem, static_cast<uint64_t>(item_bytes), need_bytes) ||
	    data_it->second.nbytes != need_bytes) {
		set_err(err, "invalid exact part 'data' on '" + rname + "'");
		return -EINVAL;
	}
	if (ctx.verify_payload && dt_str == "BOOL") {
		for (uint64_t i = 0u; i < need_bytes; i++) {
			if (data_it->second.data[i] > 1u) {
				set_err(err, "BOOL byte > 1 on exact record '" + rname + "'");
				return -EINVAL;
			}
		}
	}

	/* PLE n-gram integer metadata constants (table_const I64/U64/I32/U32 1D tensors) */
	const bool is_ple_mult = ends_with(canon, ".ple_layer_multipliers");
	const bool is_ple_off = ends_with(canon, ".ple_head_offsets");
	const bool is_ple_vsz = ends_with(canon, ".ple_head_vocab_sizes");
	if (is_ple_mult || is_ple_off || is_ple_vsz) {
		if (pr.shape.size() != 1u || pr.shape[0] == 0u || pr.shape[0] > 65536u ||
		    (dt_str != "I64" && dt_str != "U64" && dt_str != "I32" && dt_str != "U32")) {
			set_err(err, "invalid PLE table_const tensor '" + rname + "'");
			return -EINVAL;
		}
		uint32_t pl_layer = 0u;
		bool layer_ok = false;
		if (starts_with(canon, "blk.")) {
			const size_t dot = canon.find('.', 4u);
			if (dot != std::string::npos && dot > 4u) {
				const size_t dlen = dot - 4u;
				if (!(dlen > 1u && canon[4u] == '0')) {
					uint64_t lv = 0u;
					layer_ok = true;
					for (size_t i = 4u; i < dot; i++) {
						const char c = canon[i];
						if (c < '0' || c > '9') {
							layer_ok = false;
							break;
						}
						lv = lv * 10u + static_cast<uint64_t>(c - '0');
						if (lv >= cfg_.n_layers) {
							layer_ok = false;
							break;
						}
					}
					if (layer_ok)
						pl_layer = static_cast<uint32_t>(lv);
				}
			}
		}
		if (!layer_ok) {
			set_err(err,
			        "invalid or out-of-range PLE table_const layer in '" + rname + "'");
			return -EINVAL;
		}
		const size_t cnt = static_cast<size_t>(pr.shape[0]);
		const uint8_t *raw = data_it->second.data;
		auto read_u64_elem = [&](size_t idx, uint64_t &out_v) -> bool {
			if (dt_str == "I64") {
				int64_t v = 0;
				std::memcpy(&v, raw + idx * 8u, 8u);
				if (v < 0)
					return false;
				out_v = static_cast<uint64_t>(v);
				return true;
			}
			if (dt_str == "U64") {
				std::memcpy(&out_v, raw + idx * 8u, 8u);
				return true;
			}
			if (dt_str == "I32") {
				int32_t v = 0;
				std::memcpy(&v, raw + idx * 4u, 4u);
				if (v < 0)
					return false;
				out_v = static_cast<uint64_t>(v);
				return true;
			}
			uint32_t v = 0u;
			std::memcpy(&v, raw + idx * 4u, 4u);
			out_v = static_cast<uint64_t>(v);
			return true;
		};
		if (is_ple_mult) {
			std::vector<uint64_t> vals(cnt);
			for (size_t i = 0u; i < cnt; i++) {
				if (!read_u64_elem(i, vals[i])) {
					set_err(err, "negative PLE multiplier in '" + rname + "'");
					return -EINVAL;
				}
			}
			if (!ctx.ple_mult_by_layer.emplace(pl_layer, std::move(vals)).second) {
				set_err(err,
				        "duplicate PLE multiplier table_const in '" + rname + "'");
				return -EINVAL;
			}
		} else {
			std::vector<uint32_t> vals(cnt);
			for (size_t i = 0u; i < cnt; i++) {
				uint64_t v = 0u;
				if (!read_u64_elem(i, v) || v > kU32Max ||
				    (is_ple_vsz && v == 0u)) {
					set_err(err, "invalid PLE head table constant in '" +
					                     rname + "'");
					return -EINVAL;
				}
				vals[i] = static_cast<uint32_t>(v);
			}
			const bool inserted =
				is_ple_off ? ctx.ple_off_by_layer.emplace(pl_layer, std::move(vals))
						     .second
				           : ctx.ple_vsz_by_layer.emplace(pl_layer, std::move(vals))
				                     .second;
			if (!inserted) {
				set_err(err, "duplicate PLE head table_const in '" + rname + "'");
				return -EINVAL;
			}
		}
		return 0;
	}

	if (!plane_dtype_is_float(pd)) {
		set_err(err, "unsupported non-float exact dtype '" + dt_str +
		                     "' on needed tensor '" + canon + "'");
		return -ENOTSUP;
	}
	if (recipe_index_.count(canon) != 0u) {
		set_err(err, "duplicate canonical tensor '" + canon + "'");
		return -EINVAL;
	}

	TensorRecipe rec{};
	rec.view.name = canon;
	rec.exact_src.data = data_it->second.data;
	rec.exact_src.nbytes = static_cast<size_t>(data_it->second.nbytes);
	rec.exact_src.dtype = pd;
	rec.exact_src.shape = pr.shape;

	const bool is_zero_norm = hf_is_zero_centered_norm(cfg_.arch, canon);
	if (ends_with(canon, ".ssm_a") || is_zero_norm || ends_with(canon, ".ssm_dt.bias") ||
	    ends_with(canon, ".ssm_norm.weight") || ends_with(canon, ".ssm_d") ||
	    ends_with(canon, ".ssm_conv1d.bias") || ends_with(canon, ".shortconv.conv.bias")) {
		if (pr.shape.size() != 1u) {
			set_err(err, "unexpected 1D transform rank on '" + rname + "'");
			return -EINVAL;
		}
		rec.transform = ends_with(canon, ".ssm_a") ? TransformKind::NegExpF32
		                : is_zero_norm             ? TransformKind::NormAddOneF32
		                                           : TransformKind::CastF32;
		rec.view.format = WeightFormat::GgmlBlock;
		rec.view.type = GgmlType::F32;
		rec.view.ndims = 1u;
		rec.view.dims[0] = pr.shape[0];
		rec.view.data = rec.exact_src.data;
		rec.view.nbytes = static_cast<size_t>(pr.shape[0] * 4u);
	} else if (ends_with(canon, ".ssm_conv1d.weight") ||
	           ends_with(canon, ".shortconv.conv.weight") ||
	           ends_with(canon, ".ple_conv1d.weight")) {
		if (pr.shape.size() < 2u || pr.shape.size() > 3u ||
		    (pr.shape.size() == 3u && pr.shape[1] != 1u && pr.shape[2] != 1u)) {
			set_err(err, "unexpected conv1d shape on '" + rname + "'");
			return -EINVAL;
		}
		const uint64_t C = pr.shape[0];
		const uint64_t K =
			(pr.shape.size() == 3u && pr.shape[1] == 1u) ? pr.shape[2] : pr.shape[1];
		uint64_t ck = 0u, ck4 = 0u;
		if (!mul_u64(C, K, ck) || !mul_u64(ck, 4u, ck4)) {
			set_err(err, "conv1d byte size overflow on '" + rname + "'");
			return -EINVAL;
		}
		rec.transform = TransformKind::CastF32;
		rec.view.format = WeightFormat::GgmlBlock;
		rec.view.type = GgmlType::F32;
		rec.view.ndims = 2u;
		rec.view.dims[0] = K;
		rec.view.dims[1] = C;
		rec.view.data = rec.exact_src.data;
		rec.view.nbytes = static_cast<size_t>(ck4);
	} else {
		rec.transform = TransformKind::Direct;
		rec.view.format = WeightFormat::GgmlBlock;
		rec.view.type = (pd == PlaneDtype::F32)   ? GgmlType::F32
		                : (pd == PlaneDtype::F16) ? GgmlType::F16
		                                          : GgmlType::BF16;
		if (pr.shape.empty() && rec.exact_src.nbytes > 0u) {
			rec.view.ndims = 1u;
			rec.view.dims[0] = 1u;
		} else {
			rec.view.ndims = static_cast<uint32_t>(pr.shape.size());
			if (rec.view.ndims > 4u) {
				set_err(err, "rank > 4 on exact record '" + rname + "'");
				return -EINVAL;
			}
			/* Convert HF row-major [d0, ..., d_{n-1}] to GGML innermost-first dims */
			for (uint32_t i = 0u; i < rec.view.ndims; i++)
				rec.view.dims[i] = pr.shape[rec.view.ndims - 1u - i];
		}
		rec.view.data = rec.exact_src.data;
		rec.view.nbytes = rec.exact_src.nbytes;
	}
	recipe_index_[canon] = recipes_.size();
	recipes_.push_back(std::move(rec));
	return 0;
}

int FitqStore::parse_tensor_records(OpenCtx &ctx, std::string *err)
{
	/* ---- 6. Validate and map tensor records into canonical recipes ----
	 * Payload content checks (scales, sign/pad/BOOL bits) run only when verifying payload. */
	for (const auto &rkv : ctx.parsed_records) {
		const std::string &rname = rkv.first;
		if (rkv.second.kind == "signs")
			continue;

		std::string canon;
		int32_t exp_idx = -1;
		std::string exp_kind;
		uint32_t exp_layer = 0u;
		const bool is_vision = rkv.second.role == "vision" || hf_is_vision_key(rname);
		const bool mapped = is_vision ? hf_map_vision_tensor_name(rname, canon)
		                              : map_fitq_record_name(rname, ctx.names, cfg_, canon,
		                                                     exp_idx, exp_kind, exp_layer);
		if (!mapped) {
			if (!is_vision && rkv.second.kind != "packed" &&
			    rkv.second.kind != "plain8" && rkv.second.kind != "int8row" &&
			    rkv.second.kind != "packedrow" && rkv.second.kind != "exact") {
				CINDER_LOG_WARN("loader",
				                "skipping unneeded unknown record '%s' (kind '%s')",
				                rname.c_str(), rkv.second.kind.c_str());
			}
			continue;
		}
		if (is_vision && canon == "vision.patch_embed.weight")
			has_vision_ = true;

		/* Conv patch kernel [out, in, (t,) kh, kw] -> 2D [out, in_flat], and Gemma 4
		 * pos_embed [2, pos_size, D] -> 2D [2 * pos_size, D] (same row-major bytes). */
		ParsedRecord pr_flat;
		const bool flatten_patch =
			canon == "vision.patch_embed.weight" && rkv.second.shape.size() > 2u;
		const bool flatten_pos =
			canon == "vision.pos_embed.weight" && rkv.second.shape.size() == 3u;
		const bool flatten = flatten_patch || flatten_pos;
		if (flatten_patch) {
			pr_flat = rkv.second;
			uint64_t in_flat = 1u;
			for (size_t i = 1u; i < pr_flat.shape.size(); i++) {
				if (!mul_u64(in_flat, pr_flat.shape[i], in_flat)) {
					set_err(err,
					        "patch_embed shape overflow on '" + rname + "'");
					return -EINVAL;
				}
			}
			pr_flat.shape = {rkv.second.shape[0], in_flat};
		} else if (flatten_pos) {
			pr_flat = rkv.second;
			uint64_t rows = 1u;
			if (!mul_u64(pr_flat.shape[0], pr_flat.shape[1], rows)) {
				set_err(err, "pos_embed shape overflow on '" + rname + "'");
				return -EINVAL;
			}
			pr_flat.shape = {rows, pr_flat.shape[2]};
		}
		const ParsedRecord &pr = flatten ? pr_flat : rkv.second;

		if (pr.kind == "packed" || pr.kind == "plain8" || pr.kind == "int8row" ||
		    pr.kind == "packedrow") {
			const int rc = parse_quant_tensor_record(ctx, rname, canon, exp_idx,
			                                         exp_kind, exp_layer, pr, err);
			if (rc != 0)
				return rc;
		} else if (pr.kind == "exact") {
			if (exp_idx >= 0) {
				set_err(err, "unexpected key or expert role on exact record '" +
				                     rname + "'");
				return -EINVAL;
			}
			const int rc = parse_exact_tensor_record(ctx, rname, canon, pr, err);
			if (rc != 0)
				return rc;
		} else {
			set_err(err, "unknown FITQ record kind '" + pr.kind +
			                     "' on needed record '" + rname + "'");
			return -ENOTSUP;
		}
	}
	return 0;
}

int FitqStore::stack_expert_recipes(OpenCtx &ctx, std::string *err)
{
	/* ---- 7. Stack per-expert 2D FITQ records into 3D [K, R, E] bundles (§8.2) ---- */
	for (auto &bkv : ctx.expert_buckets) {
		const ExpertBucketKey &bk = bkv.first;
		auto &emap = bkv.second;
		const std::string canon =
			"blk." + std::to_string(bk.layer) + ".ffn_" + bk.kind + "_exps.weight";
		const uint32_t E =
			(cfg_.n_experts > 0u) ? cfg_.n_experts : static_cast<uint32_t>(emap.size());
		if (emap.size() != E) {
			set_err(err, "incomplete FITQ experts for " + canon + ": found " +
			                     std::to_string(emap.size()) + " of " +
			                     std::to_string(E));
			return -EINVAL;
		}
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical expert tensor '" + canon + "'");
			return -EINVAL;
		}

		TensorRecipe stacked{};
		stacked.transform = TransformKind::FitqExperts;
		stacked.fitq_experts.reserve(E);

		bool any_mixed = false;
		bool any_si = false;
		bool any_so = false;
		bool all_same_si = true;
		size_t max_wbytes = 0u;

		for (uint32_t e = 0u; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err,
				        "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			const FitqMatrixSrc &src = it->second;
			if (e == 0u) {
				any_si = (src.rot_in_log2 > 0u);
				any_so = (src.rot_out_log2 > 0u);
			} else {
				const FitqMatrixSrc &f0 = stacked.fitq_experts.front();
				if (src.K != f0.K || src.R != f0.R) {
					set_err(err, "expert " + std::to_string(e) +
					                     " shape mismatch in " + canon);
					return -EINVAL;
				}
				if (src.kind != f0.kind || src.code != f0.code ||
				    src.unit_f32_bits != f0.unit_f32_bits ||
				    src.rot_in_log2 != f0.rot_in_log2 ||
				    src.rot_out_log2 != f0.rot_out_log2) {
					any_mixed = true;
				}
				if (src.rot_in_log2 > 0u)
					any_si = true;
				if (src.rot_out_log2 > 0u)
					any_so = true;
				if (src.sign_in_data != f0.sign_in_data)
					all_same_si = false;
			}
			max_wbytes = std::max(max_wbytes, src.w_nbytes);
			stacked.fitq_experts.push_back(src);
		}

		const FitqMatrixSrc &f0 = stacked.fitq_experts.front();
		const uint32_t K = f0.K;
		const uint32_t R = f0.R;
		const bool shared_si = any_si && all_same_si && (f0.sign_in_data != nullptr);
		stacked.mixed_experts = any_mixed;
		stacked.shared_sign_in = shared_si;

		stacked.view.name = canon;
		stacked.view.format = WeightFormat::Fitq;
		stacked.view.type = GgmlType::Unknown;
		stacked.view.ndims = 3u;
		stacked.view.dims[0] = K;
		stacked.view.dims[1] = R;
		stacked.view.dims[2] = E;
		stacked.view.dims[3] = 1u;

		WeightBundle &wb = stacked.view.bundle;
		wb = WeightBundle{};
		wb.format = WeightFormat::Fitq;
		wb.ggml_type = GgmlType::Unknown;
		wb.materialized = false;

		if (!any_mixed) {
			wb.format_flags = fitq_pack_flags(f0.kind, f0.code, f0.rot_in_log2,
			                                  f0.rot_out_log2, any_si, any_so, false);
			wb.format_meta[0] = fitq_pack_meta0(f0.unit_f32_bits, f0.words_param);
			wb.format_meta[1] = 0u;
			wb.n_planes = fitq_expected_n_planes(wb.format_flags);
			if (f0.kind == FitqKind::Packed) {
				const FitqCodeSpec *sp = fitq_code_spec(f0.code);
				wb.bits = sp ? (sp->bits_half / 2u) : 0u;
				wb.planes[0].dtype = PlaneDtype::U32;
				wb.planes[0].layout = PlaneLayout::Tiled2D;
				wb.planes[0].tile_r = kFitqTileDim;
				wb.planes[0].tile_k = kFitqTileDim;
				wb.planes[0].row_bytes = static_cast<uint32_t>(
					(static_cast<uint64_t>(K) / kFitqTileDim) *
					static_cast<uint64_t>(f0.words_param) * 4u);
			} else {
				wb.bits = 8u;
				wb.planes[0].dtype = PlaneDtype::U8;
				wb.planes[0].layout = PlaneLayout::RowMajor;
				wb.planes[0].row_bytes = K;
			}
			wb.planes[0].expert_stride = f0.w_nbytes;
			wb.planes[0].nbytes = f0.w_nbytes * E;
		} else {
			wb.format_flags = fitq_pack_flags(FitqKind::Packed, FitqCode::None, 0u, 0u,
			                                  any_si, any_so, true);
			wb.format_meta[0] = 0u;
			wb.format_meta[1] = 0u;
			wb.n_planes = fitq_expected_n_planes(wb.format_flags);
			wb.bits = 0u;
			if (max_wbytes > kU32Max) {
				set_err(err, "FITQ mixed expert payload exceeds 4 GiB limit on '" +
				                     canon + "'");
				return -EINVAL;
			}
			const size_t stride0 = sizeof(FitqExpertMeta) + align16(max_wbytes);
			wb.planes[0].dtype = PlaneDtype::U8;
			wb.planes[0].layout = PlaneLayout::OpaqueBlob;
			wb.planes[0].expert_stride = stride0;
			wb.planes[0].nbytes = stride0 * E;
		}

		wb.planes[1].dtype = PlaneDtype::F16;
		wb.planes[1].layout = PlaneLayout::OutputVec;
		wb.planes[1].row_bytes = 2u;
		wb.planes[1].expert_stride = static_cast<uint64_t>(R) * 2u;
		wb.planes[1].nbytes = static_cast<size_t>(R) * 2u * E;

		if (any_si) {
			const uint32_t idx = fitq_sign_in_plane(wb.format_flags);
			const size_t sb = ((static_cast<size_t>(K) + 31u) / 32u) * 4u;
			wb.planes[idx].dtype = PlaneDtype::U32;
			wb.planes[idx].layout = PlaneLayout::InputVec;
			wb.planes[idx].expert_stride = shared_si ? 0u : sb;
			wb.planes[idx].nbytes = shared_si ? sb : sb * E;
			if (shared_si)
				wb.planes[idx].data = f0.sign_in_data;
		}
		if (any_so) {
			const uint32_t idx = fitq_out_signs_plane(wb.format_flags);
			const size_t sb = ((static_cast<size_t>(R) + 31u) / 32u) * 4u;
			wb.planes[idx].dtype = PlaneDtype::U32;
			wb.planes[idx].layout = PlaneLayout::Tiled2D;
			wb.planes[idx].tile_r = 32u;
			wb.planes[idx].tile_k = 1u;
			wb.planes[idx].row_bytes = 4u;
			wb.planes[idx].expert_stride = sb;
			wb.planes[idx].nbytes = sb * E;
		}

		stacked.view.data = nullptr;
		stacked.view.nbytes = wb.planes[0].nbytes;
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}
	return 0;
}

} /* namespace cinder */
