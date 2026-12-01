/*
 * Cinder Stage 2b.3a+: engine/mlx_safetensors.cpp
 *
 * MLX Affine & dense HF safetensors ModelStore built atop SafetensorsHfArchive.
 * Emits zero-copy native 3-plane WeightBundles (U32 weights, F16/BF16/F32
 * scales, F16/BF16/F32 biases) via materialize_bundle().
 */

#include "mlx_safetensors.h"
#include "ggml_dequant.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>

namespace cinder {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() &&
	       s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

float read_scalar_f32(const uint8_t *p, PlaneDtype dt, size_t idx)
{
	if (dt == PlaneDtype::F32) {
		float v = 0.0f;
		std::memcpy(&v, p + idx * 4u, 4u);
		return v;
	}
	if (dt == PlaneDtype::F16)
		return f16_to_f32(read_u16_le(p + idx * 2u));
	if (dt == PlaneDtype::BF16)
		return bf16_to_f32(read_u16_le(p + idx * 2u));
	return 0.0f;
}

GgmlType mlx_quant_type(uint32_t bits, uint32_t group_size)
{
	if (bits == 4u) {
		if (group_size == 32u)  return GgmlType::MLX_Q4_G32;
		if (group_size == 64u)  return GgmlType::MLX_Q4_G64;
		if (group_size == 128u) return GgmlType::MLX_Q4_G128;
	} else if (bits == 8u) {
		if (group_size == 32u)  return GgmlType::MLX_Q8_G32;
		if (group_size == 64u)  return GgmlType::MLX_Q8_G64;
		if (group_size == 128u) return GgmlType::MLX_Q8_G128;
	}
	return GgmlType::Unknown;
}

} /* namespace */

MlxSafetensorsStore::~MlxSafetensorsStore()
{
	close();
}

void MlxSafetensorsStore::close()
{
	archive_.close();
	recipes_.clear();
	recipe_index_.clear();
}

int MlxSafetensorsStore::build_canonical_recipes(std::string *err)
{
	const JsonValue &config_json = archive_.config_json();
	ModelConfig &cfg             = archive_.mutable_config();
	const auto &raw_tensors      = archive_.raw_tensors();

	uint32_t def_bits = 4u;
	uint32_t def_group = 64u;
	auto find_qcfg = [](const JsonValue *obj) -> const JsonValue * {
		if (!obj || !obj->is_object())
			return nullptr;
		for (const char *key : {"quantization", "quantization_config"}) {
			if (const JsonValue *q = obj->find(key); q && q->is_object() && !q->as_object().empty())
				return q;
		}
		return nullptr;
	};
	const JsonValue *qcfg = find_qcfg(&config_json);
	if (!qcfg) {
		if (const JsonValue *tc = config_json.find("text_config"); tc && tc->is_object())
			qcfg = find_qcfg(tc);
	}

	bool qcfg_is_mlx_affine = false;
	if (qcfg && qcfg->is_object()) {
		const JsonValue *bv = qcfg->find("bits");
		const JsonValue *gv = qcfg->find("group_size");
		const JsonValue *qm = qcfg->find("quant_method");
		const bool non_mlx_method = (qm && qm->is_string() &&
					     qm->as_string() != "affine" &&
					     qm->as_string() != "mlx");
		if (!non_mlx_method && bv && bv->is_number() && gv && gv->is_number()) {
			const int64_t b_raw = bv->as_int(-1);
			const int64_t g_raw = gv->as_int(-1);
			if ((b_raw == 4 || b_raw == 8) &&
			    (g_raw == 32 || g_raw == 64 || g_raw == 128)) {
				qcfg_is_mlx_affine = true;
				def_bits = static_cast<uint32_t>(b_raw);
				def_group = static_cast<uint32_t>(g_raw);
			}
		}
	}
	bool has_mlx_affine_tensors = false;
	for (const auto &kv : raw_tensors) {
		if (ends_with(kv.first, ".biases")) {
			std::string stem = kv.first.substr(0u, kv.first.size() - 7u);
			auto it_w = raw_tensors.find(stem + ".weight");
			auto it_s = raw_tensors.find(stem + ".scales");
			if (it_w != raw_tensors.end() && it_w->second.dtype == PlaneDtype::U32 &&
			    it_s != raw_tensors.end()) {
				has_mlx_affine_tensors = true;
				break;
			}
		}
	}
	const bool has_mlx_quant = qcfg_is_mlx_affine || has_mlx_affine_tensors;

	auto infer_quant = [&](const std::string &raw_stem,
			       const std::string &canon,
			       const SafetensorsRawTensor &w,
			       const SafetensorsRawTensor &sc,
			       uint32_t &out_bits,
			       uint32_t &out_group) -> bool {
		if (w.shape.size() < 2u || sc.shape.size() != w.shape.size())
			return false;
		for (size_t i = 0; i + 1u < w.shape.size(); i++) {
			if (sc.shape[i] != w.shape[i])
				return false;
		}
		uint64_t w_cols = w.shape.back();
		uint64_t s_cols = sc.shape.back();
		if (w_cols == 0u || s_cols == 0u)
			return false;

		auto dims_match = [&](uint32_t b, uint32_t g) -> bool {
			uint64_t in_w = 0u, in_s = 0u;
			return checked_mul_u64(w_cols, static_cast<uint64_t>(32u / b), in_w) &&
			       checked_mul_u64(s_cols, static_cast<uint64_t>(g), in_s) &&
			       in_w == in_s;
		};

		if (qcfg && qcfg->is_object()) {
			const JsonValue *ov = qcfg->find(raw_stem);
			if (!ov) {
				std::string stripped_stem = hf_strip_prefix(raw_stem);
				ov = qcfg->find(stripped_stem);
				if (!ov)
					ov = qcfg->find("model." + stripped_stem);
			}
			if (ov && ov->is_object()) {
				uint32_t ob = def_bits, og = def_group;
				if (const JsonValue *b = ov->find("bits"); b && b->is_number())
					ob = static_cast<uint32_t>(b->as_int(def_bits));
				if (const JsonValue *g = ov->find("group_size"); g && g->is_number())
					og = static_cast<uint32_t>(g->as_int(def_group));
				if ((ob == 4u || ob == 8u) && (og == 32u || og == 64u || og == 128u) &&
				    dims_match(ob, og)) {
					out_bits = ob;
					out_group = og;
					return true;
				}
			}
		}

		uint64_t exp_in = hf_expected_in_dim_for_canonical(canon, cfg);
		if (exp_in > 0u && (exp_in % w_cols) == 0u && (exp_in % s_cols) == 0u) {
			uint64_t pack = exp_in / w_cols;
			uint64_t gs   = exp_in / s_cols;
			if ((pack == 8u || pack == 4u) && (gs == 32u || gs == 64u || gs == 128u)) {
				out_bits  = static_cast<uint32_t>(32u / pack);
				out_group = static_cast<uint32_t>(gs);
				return true;
			}
		}

		if ((def_bits == 4u || def_bits == 8u) &&
		    (def_group == 32u || def_group == 64u || def_group == 128u) &&
		    dims_match(def_bits, def_group)) {
			out_bits = def_bits;
			out_group = def_group;
			return true;
		}

		const uint32_t kBits[] = {4u, 8u};
		const uint32_t kGroups[] = {64u, 32u, 128u};
		for (uint32_t b : kBits) {
			for (uint32_t g : kGroups) {
				if (dims_match(b, g)) {
					out_bits = b;
					out_group = g;
					return true;
				}
			}
		}
		return false;
	};

	struct ExpertKey {
		uint32_t    layer;
		std::string kind;
		bool operator<(const ExpertKey &o) const
		{
			return layer != o.layer ? layer < o.layer : kind < o.kind;
		}
	};
	std::map<ExpertKey, std::map<uint32_t, TensorRecipe>> per_expert_map;

	auto build_single_recipe = [&](const std::string &raw_name,
				       const std::string &canon,
				       const SafetensorsRawTensor &rt,
				       TensorRecipe &rec) -> int {
		rec = TensorRecipe{};
		rec.view.name = canon;
		rec.primary   = rt;

		std::string raw_stem, raw_suf;
		bool has_suf = hf_split_quant_suffix(raw_name, raw_stem, raw_suf);

		/* Case 1: Native 3-plane MLX Affine quantized weight */
		if (has_suf && raw_suf == "weight" && rt.dtype == PlaneDtype::U32) {
			auto it_s = raw_tensors.find(raw_stem + ".scales");
			auto it_b = raw_tensors.find(raw_stem + ".biases");
			if (it_s == raw_tensors.end() || it_b == raw_tensors.end()) {
				set_err(err, "quantized weight '" + raw_name + "' missing .scales or .biases");
				return -EINVAL;
			}
			if (!plane_dtype_is_float(it_s->second.dtype) ||
			    !plane_dtype_is_float(it_b->second.dtype)) {
				set_err(err, "unsupported .scales/.biases dtype on '" + raw_name + "'");
				return -EINVAL;
			}
			if (it_b->second.shape != it_s->second.shape) {
				set_err(err, "mismatched .scales and .biases shape on '" + raw_name + "'");
				return -EINVAL;
			}
			uint32_t bits = 0, gs = 0;
			if (!infer_quant(raw_stem, canon, rt, it_s->second, bits, gs)) {
				set_err(err, "unsupported MLX affine quant shape on '" + raw_name + "'");
				return -EINVAL;
			}
			GgmlType gt = mlx_quant_type(bits, gs);
			if (gt == GgmlType::Unknown) {
				set_err(err, "unsupported MLX (bits, group_size) on '" + raw_name + "'");
				return -ENOTSUP;
			}
			rec.transform  = TransformKind::MlxAffine;
			rec.scales     = it_s->second;
			rec.biases     = it_b->second;
			rec.bits       = bits;
			rec.group_size = gs;

			uint64_t in_dim = 0u;
			if (!checked_mul_u64(rt.shape.back(), static_cast<uint64_t>(32u / bits), in_dim)) {
				set_err(err, "quantized input dim overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			const uint64_t w_rb = rt.shape.back() * 4u;
			const uint64_t s_rb = rec.scales.shape.back() * plane_dtype_bytes(rec.scales.dtype);
			const uint64_t b_rb = rec.biases.shape.back() * plane_dtype_bytes(rec.biases.dtype);
			if (w_rb == 0u || s_rb == 0u || b_rb == 0u ||
			    w_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
			    s_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
			    b_rb > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
				set_err(err, "quantized plane row_bytes overflow on '" + raw_name + "'");
				return -EINVAL;
			}

			rec.view.format = WeightFormat::MlxAffine;
			rec.view.type   = gt;
			rec.view.ndims  = static_cast<uint32_t>(rt.shape.size());

			uint64_t out_rows = 0u;
			if (rt.shape.size() == 2u) {
				out_rows = rt.shape[0];
				rec.view.dims[0] = in_dim;
				rec.view.dims[1] = out_rows;
				rec.view.dims[2] = 1u;
				rec.view.dims[3] = 1u;
			} else if (rt.shape.size() == 3u) {
				out_rows = rt.shape[1];
				rec.view.dims[0] = in_dim;
				rec.view.dims[1] = out_rows;
				rec.view.dims[2] = rt.shape[0];
				rec.view.dims[3] = 1u;
			} else {
				set_err(err, "unexpected quantized tensor rank on '" + raw_name + "'");
				return -EINVAL;
			}

			uint64_t w_exp = 0u, s_exp = 0u, b_exp = 0u;
			if (!checked_mul_u64(out_rows, w_rb, w_exp) ||
			    !checked_mul_u64(out_rows, s_rb, s_exp) ||
			    !checked_mul_u64(out_rows, b_rb, b_exp)) {
				set_err(err, "quantized plane stride overflow on '" + raw_name + "'");
				return -EINVAL;
			}

			WeightBundle &wb = rec.view.bundle;
			wb.format       = WeightFormat::MlxAffine;
			wb.ggml_type    = gt;
			wb.n_planes     = 3u;
			wb.bits         = bits;
			wb.group_size   = gs;
			wb.materialized = true;

			wb.planes[0] = WeightPlane{rt.data, rt.nbytes, static_cast<uint32_t>(w_rb), w_exp, PlaneDtype::U32};
			wb.planes[1] = WeightPlane{rec.scales.data, rec.scales.nbytes, static_cast<uint32_t>(s_rb), s_exp, rec.scales.dtype};
			wb.planes[2] = WeightPlane{rec.biases.data, rec.biases.nbytes, static_cast<uint32_t>(b_rb), b_exp, rec.biases.dtype};

			rec.view.data   = rt.data;
			rec.view.nbytes = rt.nbytes;
			return 0;
		}

		/* Case 2: Special numerical transforms for Qwen3.5+ */
		if (ends_with(canon, ".ssm_a") || ends_with(canon, ".ssm_conv1d.weight") ||
		    hf_is_zero_centered_norm(cfg.arch, canon) ||
		    ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			if (!plane_dtype_is_float(rt.dtype)) {
				set_err(err, "unsupported non-float dtype on transformed tensor '" + raw_name + "'");
				return -EINVAL;
			}
		}

		if (ends_with(canon, ".ssm_a")) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected ssm_a rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "ssm_a byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::NegExpF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_conv1d.weight")) {
			if (rt.shape.size() < 2u || rt.shape.size() > 3u) {
				set_err(err, "unexpected conv1d shape on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t C = rt.shape[0];
			uint64_t K = 0u;
			if (rt.shape.size() == 3u) {
				if (rt.shape[1] == 1u)
					K = rt.shape[2];
				else if (rt.shape[2] == 1u)
					K = rt.shape[1];
				else {
					set_err(err, "3D conv1d weight must have a singleton dim on '" + raw_name + "'");
					return -EINVAL;
				}
			} else {
				K = rt.shape[1];
			}
			uint64_t kc = 0u, nb = 0u;
			if (!checked_mul_u64(K, C, kc) || !checked_mul_u64(kc, 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "conv1d byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::CastF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 2u;
			rec.view.dims[0] = K;
			rec.view.dims[1] = C;
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (hf_is_zero_centered_norm(cfg.arch, canon)) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected RMSNorm rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "RMSNorm byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = has_mlx_quant ? TransformKind::CastF32
							 : TransformKind::NormAddOneF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected 1D SSM tensor rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "1D SSM tensor byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform    = TransformKind::CastF32;
			rec.view.format  = WeightFormat::GgmlBlock;
			rec.view.type    = GgmlType::F32;
			rec.view.ndims   = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes  = static_cast<size_t>(nb);
			rec.view.data    = rt.data;
			return 0;
		}

		/* Case 3: Direct unquantized tensor (F32 / F16 / BF16) */
		GgmlType gt = GgmlType::Unknown;
		if (rt.dtype == PlaneDtype::F32)       gt = GgmlType::F32;
		else if (rt.dtype == PlaneDtype::F16)  gt = GgmlType::F16;
		else if (rt.dtype == PlaneDtype::BF16) gt = GgmlType::BF16;
		else {
			set_err(err, "unsupported unquantized dtype on '" + raw_name + "'");
			return -ENOTSUP;
		}

		rec.transform   = TransformKind::Direct;
		rec.view.format = WeightFormat::GgmlBlock;
		rec.view.type   = gt;
		rec.view.ndims  = static_cast<uint32_t>(std::min<size_t>(rt.shape.size(), 4u));
		for (uint32_t i = 0; i < rec.view.ndims; i++)
			rec.view.dims[i] = rt.shape[rec.view.ndims - 1u - i];
		rec.view.data   = rt.data;
		rec.view.nbytes = rt.nbytes;
		rec.view.bundle = weight_bundle_from_tensor_view(rec.view);
		return 0;
	};

	for (const auto &kv : raw_tensors) {
		const std::string &raw_name = kv.first;
		if (hf_is_vision_key(raw_name))
			continue;
		if (ends_with(raw_name, ".scales") || ends_with(raw_name, ".biases"))
			continue;

		std::string stripped = hf_strip_prefix(raw_name);
		std::string canon;
		int32_t exp_idx = -1;
		std::string exp_kind;
		uint32_t exp_layer = 0;
		if (!hf_map_to_canonical(stripped, cfg, canon, &exp_idx, &exp_kind, &exp_layer))
			continue;

		TensorRecipe rec;
		int rc = build_single_recipe(raw_name, canon, kv.second, rec);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			per_expert_map[ExpertKey{exp_layer, exp_kind}][static_cast<uint32_t>(exp_idx)] =
				std::move(rec);
		} else {
			recipe_index_[canon] = recipes_.size();
			recipes_.push_back(std::move(rec));
		}
	}

	/* Assemble stacked 3D MoE tensors for checkpoints storing experts.{e}.* separately */
	for (auto &ekv : per_expert_map) {
		const ExpertKey &ek = ekv.first;
		const auto &emap    = ekv.second;
		if (emap.empty())
			continue;
		uint32_t E = static_cast<uint32_t>(emap.size());
		const TensorRecipe &first = emap.begin()->second;
		std::string canon = "blk." + std::to_string(ek.layer) + ".ffn_" + ek.kind + "_exps.weight";

		if (first.view.ndims != 2u || first.view.dims[0] == 0u || first.view.dims[1] == 0u) {
			set_err(err, "invalid 2D expert shape for " + canon);
			return -EINVAL;
		}

		size_t stacked_bytes = 0u;
		if (!checked_mul_size(first.view.nbytes, static_cast<size_t>(E), stacked_bytes)) {
			set_err(err, "stacked expert byte size overflow for " + canon);
			return -EINVAL;
		}
		TensorRecipe stacked;
		stacked.transform    = TransformKind::StackedExperts;
		stacked.bits         = first.bits;
		stacked.group_size   = first.group_size;
		stacked.view.name    = canon;
		stacked.view.format  = first.view.format;
		stacked.view.type    = first.view.type;
		stacked.view.ndims   = 3u;
		stacked.view.dims[0] = first.view.dims[0];
		stacked.view.dims[1] = first.view.dims[1];
		stacked.view.dims[2] = E;
		stacked.view.dims[3] = 1u;
		stacked.view.nbytes              = stacked_bytes;
		stacked.view.data                = nullptr; /* unmaterialized until materialize_bundle() */
		stacked.view.bundle              = first.view.bundle;
		stacked.view.bundle.materialized = false;
		for (uint32_t p = 0u; p < stacked.view.bundle.n_planes; p++) {
			size_t plane_total = 0u;
			if (!checked_mul_size(first.view.bundle.planes[p].nbytes,
					      static_cast<size_t>(E), plane_total)) {
				set_err(err, "stacked expert plane byte overflow for " + canon);
				return -EINVAL;
			}
			stacked.view.bundle.planes[p].data   = nullptr;
			stacked.view.bundle.planes[p].nbytes = plane_total;
			stacked.view.bundle.planes[p].expert_stride =
				first.view.bundle.planes[p].nbytes;
		}

		stacked.expert_recipes.reserve(E);
		for (uint32_t e = 0; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err, "missing expert " + std::to_string(e) + " for " + canon);
				return -EINVAL;
			}
			const TensorView &ev = it->second.view;
			if (ev.ndims != 2u ||
			    ev.dims[0] != first.view.dims[0] ||
			    ev.dims[1] != first.view.dims[1] ||
			    ev.format != first.view.format ||
			    ev.type != first.view.type ||
			    ev.nbytes != first.view.nbytes ||
			    ev.bundle.n_planes != first.view.bundle.n_planes ||
			    ev.bundle.bits != first.view.bundle.bits ||
			    ev.bundle.group_size != first.view.bundle.group_size) {
				set_err(err, "heterogeneous expert quant/shape inside " + canon);
				return -EINVAL;
			}
			for (uint32_t p = 0u; p < ev.bundle.n_planes; p++) {
				if (ev.bundle.planes[p].dtype != first.view.bundle.planes[p].dtype ||
				    ev.bundle.planes[p].row_bytes != first.view.bundle.planes[p].row_bytes ||
				    ev.bundle.planes[p].nbytes != first.view.bundle.planes[p].nbytes) {
					set_err(err, "heterogeneous expert plane dtype/size inside " + canon);
					return -EINVAL;
				}
			}
			stacked.expert_recipes.push_back(it->second);
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}

	if (find_tensor("output.weight") == nullptr)
		cfg.tied_embeddings = true;
	for (uint32_t l = 0; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") != nullptr)
				cfg.has_qk_norm = true;
			if (const TensorView *qv = find_tensor("blk." + std::to_string(l) + ".attn_q.weight")) {
				uint64_t q_out = qv->dims[1];
				uint64_t base_q = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
				if (q_out == base_q * 2u)
					cfg.has_attn_output_gate = true;
				else if (q_out == base_q)
					cfg.has_attn_output_gate = false;
			}
			break;
		}
	}
	if (cfg.n_mtp_layers > 0u) {
		std::string mtp_pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (find_tensor(mtp_pfx + "nextn.eh_proj.weight") == nullptr)
			cfg.n_mtp_layers = 0u;
	}

	return 0;
}

int MlxSafetensorsStore::open(const std::string &path, std::string *err)
{
	close();
	int rc = archive_.open(path, err);
	if (rc != 0)
		return rc;
	rc = build_canonical_recipes(err);
	if (rc != 0) {
		close();
		return rc;
	}
	return 0;
}

const TensorView *MlxSafetensorsStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void MlxSafetensorsStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int MlxSafetensorsStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "MlxSafetensorsStore is not open");
		return -EINVAL;
	}
	out = archive_.config();
	return 0;
}

int MlxSafetensorsStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	return archive_.load_tokenizer(tok, err);
}

int MlxSafetensorsStore::materialize_recipe(const TensorRecipe &rec,
					    std::vector<uint8_t> &scratch,
					    const uint8_t **out_ptr,
					    size_t *out_nbytes,
					    std::string *err) const
{
	switch (rec.transform) {
	case TransformKind::Direct:
		*out_ptr    = rec.primary.data;
		*out_nbytes = rec.primary.nbytes;
		return 0;

	case TransformKind::MlxAffine: {
		/* Transitional 1D repack for callers not yet migrated to materialize_bundle() */
		const uint32_t bits = rec.bits;
		const uint32_t gs   = rec.group_size;
		const uint32_t words_per_blk = (bits == 4u) ? (gs / 8u) : (gs / 4u);
		const size_t   blk_bytes     = 8u + static_cast<size_t>(words_per_blk) * 4u;

		uint64_t total_rows = 1u;
		for (size_t i = 0; i + 1u < rec.primary.shape.size(); i++) {
			if (!checked_mul_u64(total_rows, rec.primary.shape[i], total_rows)) {
				set_err(err, "MLX affine row count overflow on " + rec.view.name);
				return -EINVAL;
			}
		}
		const uint64_t n_groups = rec.scales.shape.back();
		const uint64_t w_cols   = rec.primary.shape.back();
		uint64_t expected_w_cols = 0u;
		if (!checked_mul_u64(n_groups, static_cast<uint64_t>(words_per_blk), expected_w_cols) ||
		    w_cols != expected_w_cols) {
			set_err(err, "MLX affine block count mismatch on " + rec.view.name);
			return -EINVAL;
		}

		uint64_t total_blks = 0u, out_bytes_u64 = 0u, total_w_u32 = 0u, total_w_bytes = 0u;
		const size_t s_eb = plane_dtype_bytes(rec.scales.dtype);
		const size_t b_eb = plane_dtype_bytes(rec.biases.dtype);
		uint64_t s_need = 0u, b_need = 0u;
		if (!plane_dtype_is_float(rec.scales.dtype) || !plane_dtype_is_float(rec.biases.dtype) ||
		    !checked_mul_u64(total_rows, n_groups, total_blks) ||
		    !checked_mul_u64(total_blks, static_cast<uint64_t>(blk_bytes), out_bytes_u64) ||
		    out_bytes_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
		    !checked_mul_u64(total_blks, static_cast<uint64_t>(s_eb), s_need) ||
		    !checked_mul_u64(total_blks, static_cast<uint64_t>(b_eb), b_need) ||
		    !checked_mul_u64(total_rows, w_cols, total_w_u32) ||
		    !checked_mul_u64(total_w_u32, 4u, total_w_bytes) ||
		    s_need > rec.scales.nbytes || b_need > rec.biases.nbytes ||
		    total_w_bytes > rec.primary.nbytes) {
			set_err(err, "MLX affine tensor bounds check failed on " + rec.view.name);
			return -EINVAL;
		}

		const size_t out_bytes = static_cast<size_t>(out_bytes_u64);
		scratch.resize(out_bytes);
		uint8_t *dst = scratch.data();
		const uint8_t *w_ptr = rec.primary.data;
		const uint8_t *s_ptr = rec.scales.data;
		const uint8_t *b_ptr = rec.biases.data;

		for (uint64_t r = 0; r < total_rows; r++) {
			for (uint64_t g = 0; g < n_groups; g++) {
				size_t sb_idx = static_cast<size_t>(r * n_groups + g);
				float sc = read_scalar_f32(s_ptr, rec.scales.dtype, sb_idx);
				float bi = read_scalar_f32(b_ptr, rec.biases.dtype, sb_idx);
				std::memcpy(dst, &sc, 4u);
				std::memcpy(dst + 4u, &bi, 4u);
				const uint8_t *w_src = w_ptr +
					static_cast<size_t>(r * w_cols + g * words_per_blk) * 4u;
				std::memcpy(dst + 8u, w_src,
					    static_cast<size_t>(words_per_blk) * 4u);
				dst += blk_bytes;
			}
		}
		*out_ptr    = scratch.data();
		*out_nbytes = out_bytes;
		return 0;
	}

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		if (!plane_dtype_is_float(rec.primary.dtype)) {
			set_err(err, "unsupported non-float dtype for transform on " + rec.view.name);
			return -EINVAL;
		}
		const size_t eb = plane_dtype_bytes(rec.primary.dtype);
		if (eb == 0u || (rec.primary.nbytes % eb) != 0u)
			return -EINVAL;
		const size_t n = rec.primary.nbytes / eb;
		size_t out_bytes = 0u;
		if (!checked_mul_size(n, sizeof(float), out_bytes))
			return -EINVAL;
		scratch.resize(out_bytes);
		auto *dst = reinterpret_cast<float *>(scratch.data());
		for (size_t i = 0; i < n; i++) {
			float v = read_scalar_f32(rec.primary.data, rec.primary.dtype, i);
			if (rec.transform == TransformKind::NormAddOneF32)
				v += 1.0f;
			else if (rec.transform == TransformKind::NegExpF32)
				v = -std::exp(v);
			dst[i] = v;
		}
		*out_ptr    = scratch.data();
		*out_nbytes = out_bytes;
		return 0;
	}

	case TransformKind::StackedExperts: {
		scratch.clear();
		scratch.reserve(rec.view.nbytes);
		std::vector<uint8_t> one_scratch;
		for (const TensorRecipe &er : rec.expert_recipes) {
			const uint8_t *ep = nullptr;
			size_t en = 0u;
			int rc = materialize_recipe(er, one_scratch, &ep, &en, err);
			if (rc != 0)
				return rc;
			scratch.insert(scratch.end(), ep, ep + en);
		}
		*out_ptr    = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}
	}
	return -EINVAL;
}

int MlxSafetensorsStore::materialize_recipe_bundle(const TensorRecipe &rec,
						   std::vector<std::vector<uint8_t>> &plane_scratch,
						   WeightBundle &out,
						   std::string *err) const
{
	plane_scratch.clear();
	switch (rec.transform) {
	case TransformKind::Direct:
		out = rec.view.bundle;
		if (out.n_planes == 0u)
			out = weight_bundle_from_tensor_view(rec.view);
		return 0;

	case TransformKind::MlxAffine:
		/* Zero-copy: all 3 planes point directly into mmap'd safetensors shards! */
		out = rec.view.bundle;
		return (out.n_planes == 3u) ? 0 : -EINVAL;

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		std::vector<uint8_t> sc;
		const uint8_t *ptr = nullptr;
		size_t nbytes = 0u;
		int rc = materialize_recipe(rec, sc, &ptr, &nbytes, err);
		if (rc != 0)
			return rc;
		plane_scratch.push_back(std::move(sc));
		TensorView mv = rec.view;
		mv.data   = plane_scratch[0].data();
		mv.nbytes = nbytes;
		mv.bundle = WeightBundle{};
		out = weight_bundle_from_tensor_view(mv);
		if (out.n_planes == 0u) {
			out.format           = WeightFormat::GgmlBlock;
			out.ggml_type        = mv.type;
			out.n_planes         = 1u;
			out.planes[0].data   = mv.data;
			out.planes[0].nbytes = mv.nbytes;
			out.planes[0].dtype  = PlaneDtype::RawBlock;
		}
		return 0;
	}

	case TransformKind::StackedExperts: {
		if (rec.expert_recipes.empty())
			return -EINVAL;
		const uint32_t np = rec.view.bundle.n_planes;
		if (np == 0u || np > kMaxWeightPlanes)
			return -EINVAL;
		plane_scratch.resize(np);
		for (uint32_t p = 0u; p < np; p++)
			plane_scratch[p].reserve(rec.view.bundle.planes[p].nbytes);

		std::vector<std::vector<uint8_t>> one_scratch;
		for (const TensorRecipe &er : rec.expert_recipes) {
			WeightBundle eb{};
			int rc = materialize_recipe_bundle(er, one_scratch, eb, err);
			if (rc != 0)
				return rc;
			if (eb.n_planes != np)
				return -EINVAL;
			for (uint32_t p = 0u; p < np; p++) {
				if (!eb.planes[p].data && eb.planes[p].nbytes > 0u)
					return -EINVAL;
				if (eb.planes[p].nbytes > 0u) {
					plane_scratch[p].insert(plane_scratch[p].end(),
								eb.planes[p].data,
								eb.planes[p].data + eb.planes[p].nbytes);
				}
			}
		}

		out = rec.view.bundle;
		out.materialized = true;
		for (uint32_t p = 0u; p < np; p++) {
			out.planes[p].data   = plane_scratch[p].data();
			out.planes[p].nbytes = plane_scratch[p].size();
		}
		return 0;
	}
	}
	return -EINVAL;
}

int MlxSafetensorsStore::materialize_tensor(const TensorView &tv,
					    std::vector<uint8_t> &scratch,
					    const uint8_t **out_ptr,
					    size_t *out_nbytes,
					    std::string *err) const
{
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in MlxSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	return materialize_recipe(recipes_[it->second], scratch, out_ptr, out_nbytes, err);
}

int MlxSafetensorsStore::materialize_bundle(const TensorView &tv,
					    std::vector<std::vector<uint8_t>> &plane_scratch,
					    WeightBundle &out,
					    std::string *err) const
{
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in MlxSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	return materialize_recipe_bundle(recipes_[it->second], plane_scratch, out, err);
}

} /* namespace cinder */
