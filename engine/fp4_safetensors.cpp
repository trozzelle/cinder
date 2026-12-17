/*
 * Cinder: engine/fp4_safetensors.cpp
 *
 * Mmap-backed ModelOpt/Hugging Face NVFP4 (block-16 F8E4M3 + F32 scales) and
 * OCP MXFP4 (block-32 U8 E8M0) safetensors ModelStore built atop
 * SafetensorsHfArchive. Emits zero-copy native 2-4 plane WeightFormat::Fp4
 * WeightBundles via materialize_bundle().
 */

#include "fp4_safetensors.h"
#include "ggml_dequant.h"
#include "json.h"
#include "quant_format.h"
#include "quant_fp4.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>

namespace cinder {
namespace {

constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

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

bool starts_with(const std::string &s, const std::string &pre)
{
	return s.size() >= pre.size() &&
	       s.compare(0u, pre.size(), pre) == 0;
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

bool fp4_split_suffix(const std::string &name, std::string &stem, std::string &suffix)
{
	static constexpr const char *kSuffixes[] = {
		".weight_scale_2",
		".weight_scale",
		".activation_scale",
		".input_scale",
		".scales",
		".blocks",
		".weight",
		".bias",
	};
	for (const char *suf : kSuffixes) {
		const size_t slen = std::strlen(suf);
		if (name.size() >= slen &&
		    name.compare(name.size() - slen, slen, suf) == 0) {
			stem   = name.substr(0u, name.size() - slen);
			suffix = suf + 1u;
			return true;
		}
	}
	if (ends_with(name, "_blocks")) {
		stem   = name.substr(0u, name.size() - 7u);
		suffix = "_blocks";
		return true;
	}
	if (ends_with(name, "_scales")) {
		stem   = name.substr(0u, name.size() - 7u);
		suffix = "_scales";
		return true;
	}
	return false;
}

bool is_fp4_aux_suffix(const std::string &suffix)
{
	return suffix == "weight_scale_2" ||
	       suffix == "weight_scale" ||
	       suffix == "scales" ||
	       suffix == "_scales" ||
	       suffix == "input_scale" ||
	       suffix == "activation_scale";
}

bool is_scalar_shape_2d(const std::vector<uint64_t> &sh)
{
	return sh.empty() ||
	       (sh.size() == 1u && sh[0] == 1u) ||
	       (sh.size() == 2u && sh[0] == 1u && sh[1] == 1u);
}

bool is_scalar_shape_3d(const std::vector<uint64_t> &sh)
{
	return is_scalar_shape_2d(sh) ||
	       (sh.size() == 3u && sh[0] == 1u && sh[1] == 1u && sh[2] == 1u);
}

bool is_per_expert_scalar_shape(const std::vector<uint64_t> &sh, uint64_t E)
{
	return (sh.size() == 1u && sh[0] == E) ||
	       (sh.size() == 2u && sh[0] == E && sh[1] == 1u) ||
	       (sh.size() == 3u && sh[0] == E && sh[1] == 1u && sh[2] == 1u);
}

bool is_supported_modelopt_fp4_algo(const std::string &algo)
{
	return algo == "NVFP4" || algo == "nvfp4" || algo == "FP4" || algo == "fp4";
}

std::string extract_quant_algo(const JsonValue *qcfg)
{
	if (!qcfg || !qcfg->is_object())
		return {};
	if (const JsonValue *qa = qcfg->find("quant_algo"); qa && qa->is_string())
		return qa->as_string();
	if (const JsonValue *sub = qcfg->find("quantization"); sub && sub->is_object()) {
		if (const JsonValue *qa = sub->find("quant_algo"); qa && qa->is_string())
			return qa->as_string();
	}
	return {};
}

bool fp4_map_to_canonical(const std::string &raw_name,
			  const std::string &raw_stem,
			  const std::string &raw_suf,
			  bool has_suf,
			  const ModelConfig &cfg,
			  std::string &out_canon,
			  int32_t *out_expert_idx,
			  std::string *out_expert_kind,
			  uint32_t *out_expert_layer)
{
	const std::string normalized_raw =
		(has_suf && (raw_suf == "blocks" || raw_suf == "_blocks"))
			? (raw_stem + ".weight")
			: raw_name;
	const std::string stripped = hf_strip_prefix(normalized_raw);
	if (hf_map_to_canonical(stripped, cfg, out_canon, out_expert_idx,
				out_expert_kind, out_expert_layer))
		return true;

	if (out_expert_idx)
		*out_expert_idx = -1;
	if (!starts_with(stripped, "layers."))
		return false;
	const size_t dot = stripped.find('.', 7u);
	if (dot == std::string::npos || dot <= 7u)
		return false;
	uint64_t layer_u64 = 0u;
	for (size_t i = 7u; i < dot; i++) {
		const char c = stripped[i];
		if (c < '0' || c > '9')
			return false;
		layer_u64 = layer_u64 * 10u + static_cast<uint64_t>(c - '0');
		if (layer_u64 > kU32Max)
			return false;
	}
	const uint32_t layer = static_cast<uint32_t>(layer_u64);
	const std::string sub = stripped.substr(dot + 1u);
	const std::string pfx = "blk." + std::to_string(layer) + ".";

	if (sub == "mlp.switch_mlp.gate_up_proj.weight" ||
	    sub == "mlp.experts.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.gate_proj.weight") {
		out_canon = pfx + "ffn_gate_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.up_proj.weight") {
		out_canon = pfx + "ffn_up_exps.weight";
		return true;
	}
	if (sub == "mlp.experts.down_proj.weight") {
		out_canon = pfx + "ffn_down_exps.weight";
		return true;
	}
	if (sub == "mlp.shared_expert.gate_up_proj.weight") {
		out_canon = pfx + "ffn_gate_up_shexp.weight";
		return true;
	}
	size_t exp_pfx_len = 0u;
	if (starts_with(sub, "mlp.experts."))
		exp_pfx_len = 12u;
	else if (starts_with(sub, "experts."))
		exp_pfx_len = 8u;
	if (exp_pfx_len > 0u) {
		const size_t edot = sub.find('.', exp_pfx_len);
		if (edot != std::string::npos && edot > exp_pfx_len) {
			uint64_t eidx_u64 = 0u;
			bool ok = true;
			for (size_t i = exp_pfx_len; i < edot; i++) {
				const char c = sub[i];
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				eidx_u64 = eidx_u64 * 10u + static_cast<uint64_t>(c - '0');
				if (eidx_u64 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok && sub.substr(edot + 1u) == "gate_up_proj.weight") {
				out_canon = pfx + "ffn_gate_up_exps.weight";
				if (out_expert_idx)   *out_expert_idx   = static_cast<int32_t>(eidx_u64);
				if (out_expert_kind)  *out_expert_kind  = "gate_up";
				if (out_expert_layer) *out_expert_layer = layer;
				return true;
			}
		}
	}
	return false;
}

int validate_f32_scalar_tensor(const SafetensorsRawTensor &t,
			       bool is_3d,
			       uint64_t E,
			       const char *role,
			       WeightPlane &out_plane,
			       std::string *err)
{
	if (t.dtype != PlaneDtype::F32) {
		set_err(err, std::string("FP4 ") + role + " must be F32 on '" + t.raw_name + "'");
		return -EINVAL;
	}
	uint64_t n_floats   = 1u;
	uint64_t exp_stride = 0u;
	if (!is_3d) {
		if (!is_scalar_shape_2d(t.shape)) {
			set_err(err, std::string("incompatible 2D FP4 ") + role + " shape on '" +
				     t.raw_name + "'");
			return -EINVAL;
		}
		n_floats   = 1u;
		exp_stride = 0u;
	} else {
		if (is_scalar_shape_3d(t.shape)) {
			n_floats   = 1u;
			exp_stride = 0u;
		} else if (is_per_expert_scalar_shape(t.shape, E)) {
			n_floats   = E;
			exp_stride = sizeof(float);
		} else {
			set_err(err, std::string("incompatible 3D FP4 ") + role + " shape on '" +
				     t.raw_name + "'");
			return -EINVAL;
		}
	}
	uint64_t expected_bytes = 0u;
	if (!checked_mul_u64(n_floats, sizeof(float), expected_bytes) ||
	    expected_bytes != static_cast<uint64_t>(t.nbytes) || !t.data) {
		set_err(err, std::string("FP4 ") + role + " byte count mismatch on '" + t.raw_name + "'");
		return -EINVAL;
	}
	for (uint64_t i = 0u; i < n_floats; i++) {
		float v = 0.0f;
		std::memcpy(&v, t.data + static_cast<size_t>(i * sizeof(float)), sizeof(v));
		if (!std::isfinite(v) || v <= 0.0f) {
			set_err(err, std::string("non-positive or non-finite FP4 ") + role +
				     " value on '" + t.raw_name + "'");
			return -EINVAL;
		}
	}
	out_plane = WeightPlane{
		t.data,
		t.nbytes,
		static_cast<uint32_t>(sizeof(float)),
		exp_stride,
		PlaneDtype::F32,
		PlaneLayout::InputVec,
		1u,
		1u,
		0u,
	};
	return 0;
}

} /* namespace */

Fp4SafetensorsStore::~Fp4SafetensorsStore()
{
	close();
}

void Fp4SafetensorsStore::close()
{
	archive_.close();
	recipes_.clear();
	has_vision_ = false;
	recipe_index_.clear();
}

int Fp4SafetensorsStore::build_canonical_recipes(std::string *err)
{
	const JsonValue &config_json = archive_.config_json();
	ModelConfig &cfg             = archive_.mutable_config();
	const auto &raw_tensors      = archive_.raw_tensors();

	auto find_qcfg_with_method = [](const JsonValue *obj) -> const JsonValue * {
		if (!obj || !obj->is_object())
			return nullptr;
		for (const char *key : {"quantization", "quantization_config"}) {
			if (const JsonValue *q = obj->find(key); q && q->is_object()) {
				if (const JsonValue *qm = q->find("quant_method");
				    qm && qm->is_string() && !qm->as_string().empty())
					return q;
			}
		}
		return nullptr;
	};
	auto find_qcfg_nonempty = [](const JsonValue *obj) -> const JsonValue * {
		if (!obj || !obj->is_object())
			return nullptr;
		for (const char *key : {"quantization", "quantization_config"}) {
			if (const JsonValue *q = obj->find(key);
			    q && q->is_object() && !q->as_object().empty())
				return q;
		}
		return nullptr;
	};

	const JsonValue *tc = config_json.find("text_config");
	if (tc && !tc->is_object())
		tc = nullptr;

	JsonValue standalone_qcfg;
	const JsonValue *qcfg = find_qcfg_with_method(&config_json);
	if (!qcfg)
		qcfg = find_qcfg_with_method(tc);
	if (!qcfg) {
		std::string q_raw;
		if (hf_read_file_string(hf_join_path(archive_.dir_path(), "quantization_config.json"),
					q_raw) &&
		    json_parse(q_raw, standalone_qcfg, nullptr) == 0 &&
		    standalone_qcfg.is_object()) {
			if (const JsonValue *qm = standalone_qcfg.find("quant_method");
			    qm && qm->is_string() && !qm->as_string().empty()) {
				qcfg = &standalone_qcfg;
			} else {
				qcfg = find_qcfg_with_method(&standalone_qcfg);
			}
		}
	}
	if (!qcfg)
		qcfg = find_qcfg_nonempty(&config_json);
	if (!qcfg)
		qcfg = find_qcfg_nonempty(tc);

	enum class CheckpointMode : uint8_t {
		Nvfp4 = 0,
		Mxfp4 = 1,
	};

	CheckpointMode mode = CheckpointMode::Nvfp4;
	std::string qmethod;
	std::string qalgo;
	if (qcfg && qcfg->is_object()) {
		if (const JsonValue *qm = qcfg->find("quant_method"); qm && qm->is_string())
			qmethod = qm->as_string();
		qalgo = extract_quant_algo(qcfg);
	}

	if (qmethod == "mxfp4") {
		mode = CheckpointMode::Mxfp4;
	} else if (qmethod == "nvfp4") {
		if (!qalgo.empty() && !is_supported_modelopt_fp4_algo(qalgo)) {
			set_err(err, "unsupported NVFP4 quant_algo '" + qalgo + "'");
			return -ENOTSUP;
		}
		mode = CheckpointMode::Nvfp4;
	} else if (qmethod == "modelopt") {
		if (!is_supported_modelopt_fp4_algo(qalgo)) {
			set_err(err, "unsupported modelopt quant_algo '" + qalgo +
				     "' (expected NVFP4 or FP4)");
			return -ENOTSUP;
		}
		mode = CheckpointMode::Nvfp4;
	} else if (!qmethod.empty()) {
		set_err(err, "unsupported FP4 quant_method '" + qmethod + "'");
		return -ENOTSUP;
	} else {
		/* Infer mode when Fp4SafetensorsStore::open() is called without quant_method. */
		bool saw_nvfp4 = false;
		bool saw_mxfp4 = false;
		for (const auto &kv : raw_tensors) {
			std::string st, suf;
			if (!fp4_split_suffix(kv.first, st, suf))
				continue;
			if (suf == "weight_scale_2" ||
			    (suf == "weight_scale" && kv.second.dtype == PlaneDtype::F8E4M3))
				saw_nvfp4 = true;
			if (suf == "blocks" || suf == "_blocks" ||
			    suf == "scales" || suf == "_scales" ||
			    (suf == "weight_scale" && kv.second.dtype == PlaneDtype::U8))
				saw_mxfp4 = true;
		}
		if (saw_mxfp4 && !saw_nvfp4)
			mode = CheckpointMode::Mxfp4;
		else
			mode = CheckpointMode::Nvfp4;
	}

	const uint32_t expected_gs =
		(mode == CheckpointMode::Mxfp4) ? kFp4Mxfp4GroupSize : kFp4Nvfp4GroupSize;
	if (qcfg && qcfg->is_object()) {
		const JsonValue *sub = qcfg->find("quantization");
		if (sub && !sub->is_object())
			sub = nullptr;
		for (const char *gkey : {"group_size", "block_size"}) {
			const JsonValue *gv = qcfg->find(gkey);
			if ((!gv || gv->is_null()) && sub)
				gv = sub->find(gkey);
			if (gv && !gv->is_null()) {
				if (!gv->is_int() || gv->as_int(-1) != static_cast<int64_t>(expected_gs)) {
					set_err(err, std::string("invalid FP4 ") + gkey +
						     " (expected " + std::to_string(expected_gs) + ")");
					return -EINVAL;
				}
			}
		}
	}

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
				       const std::string &raw_stem,
				       const std::string &raw_suf,
				       bool has_suf,
				       const std::string &canon,
				       const SafetensorsRawTensor &rt,
				       TensorRecipe &rec) -> int {
		rec = TensorRecipe{};
		rec.view.name = canon;
		rec.primary   = rt;

		const bool is_blocks_suf = has_suf && (raw_suf == "blocks" || raw_suf == "_blocks");
		const bool is_weight_suf = has_suf && (raw_suf == "weight");
		if (is_blocks_suf && rt.dtype != PlaneDtype::U8) {
			set_err(err, "FP4 .blocks/_blocks tensor '" + raw_name + "' must have U8 dtype");
			return -EINVAL;
		}

		/* Case 1: Native FP4 quantized weight (U8 packed E2M1 nibbles) */
		if (rt.dtype == PlaneDtype::U8) {
			if (!is_blocks_suf && !is_weight_suf) {
				set_err(err, "FP4 U8 tensor '" + raw_name +
					     "' must have .weight or .blocks suffix");
				return -EINVAL;
			}
			if (is_blocks_suf && raw_tensors.count(raw_stem + ".weight") != 0u) {
				set_err(err, "ambiguous FP4 weight tensors (both .blocks and .weight present) on '" +
					     raw_stem + "'");
				return -EINVAL;
			}

			if (mode == CheckpointMode::Nvfp4) {
				if (!is_weight_suf) {
					set_err(err, "NVFP4 weight tensor '" + raw_name +
						     "' must have .weight suffix");
					return -EINVAL;
				}
				auto it_sc = raw_tensors.find(raw_stem + ".weight_scale");
				if (it_sc == raw_tensors.end()) {
					set_err(err, "missing NVFP4 .weight_scale tensor for '" + raw_name + "'");
					return -EINVAL;
				}
				const SafetensorsRawTensor &sc = it_sc->second;
				if (sc.dtype != PlaneDtype::F8E4M3) {
					set_err(err, "NVFP4 .weight_scale must be F8_E4M3 on '" +
						     sc.raw_name + "'");
					return -EINVAL;
				}
				if (rt.shape.size() != 2u && rt.shape.size() != 3u) {
					set_err(err, "unexpected NVFP4 weight rank on '" + raw_name + "'");
					return -EINVAL;
				}
				const bool     is_3d  = (rt.shape.size() == 3u);
				const uint64_t E      = is_3d ? rt.shape[0] : 1u;
				const uint64_t R      = is_3d ? rt.shape[1] : rt.shape[0];
				const uint64_t K_half = is_3d ? rt.shape[2] : rt.shape[1];
				uint64_t K = 0u;
				if (!checked_mul_u64(K_half, 2u, K) ||
				    E == 0u || R == 0u || K == 0u ||
				    (K % kFp4Nvfp4GroupSize) != 0u ||
				    E > kU32Max || R > kU32Max || K > kU32Max) {
					set_err(err, "invalid or unaligned NVFP4 weight shape on '" +
						     raw_name + "' (K must be a positive multiple of 16)");
					return -EINVAL;
				}
				const uint64_t Sk = K / kFp4Nvfp4GroupSize;
				const bool sc_shape_ok =
					(!is_3d && sc.shape.size() == 2u &&
					 sc.shape[0] == R && sc.shape[1] == Sk) ||
					(is_3d && sc.shape.size() == 3u &&
					 sc.shape[0] == E && sc.shape[1] == R && sc.shape[2] == Sk);
				if (!sc_shape_ok) {
					set_err(err, "mismatched NVFP4 .weight_scale shape on '" +
						     sc.raw_name + "'");
					return -EINVAL;
				}
				uint64_t w_exp_stride = 0u, s_exp_stride = 0u;
				uint64_t w_total = 0u, s_total = 0u;
				if (!checked_mul_u64(R, K_half, w_exp_stride) ||
				    !checked_mul_u64(R, Sk, s_exp_stride) ||
				    !checked_mul_u64(E, w_exp_stride, w_total) ||
				    !checked_mul_u64(E, s_exp_stride, s_total) ||
				    w_total != static_cast<uint64_t>(rt.nbytes) ||
				    s_total != static_cast<uint64_t>(sc.nbytes)) {
					set_err(err, "NVFP4 byte size mismatch on '" + raw_name + "'");
					return -EINVAL;
				}
				if (sc.data && sc.nbytes > 0u &&
				    (std::memchr(sc.data, 0x7F, sc.nbytes) != nullptr ||
				     std::memchr(sc.data, 0xFF, sc.nbytes) != nullptr)) {
					set_err(err, "invalid FP8 E4M3FN NaN (0x7F/0xFF) scale on '" +
						     sc.raw_name + "'");
					return -EINVAL;
				}

				uint32_t flags = 0u;
				WeightPlane p_global{};
				WeightPlane p_input{};
				auto it_s2 = raw_tensors.find(raw_stem + ".weight_scale_2");
				if (it_s2 != raw_tensors.end()) {
					int rc = validate_f32_scalar_tensor(it_s2->second, is_3d, E,
									    "weight_scale_2", p_global, err);
					if (rc != 0)
						return rc;
					flags |= kFp4FlagHasGlobalScale;
					rec.global_scale = it_s2->second;
				}
				auto it_in = raw_tensors.find(raw_stem + ".input_scale");
				if (it_in != raw_tensors.end()) {
					int rc = validate_f32_scalar_tensor(it_in->second, is_3d, E,
									    "input_scale", p_input, err);
					if (rc != 0)
						return rc;
					flags |= kFp4FlagHasInputScale;
					rec.input_scale = it_in->second;
				}

				rec.transform    = TransformKind::Fp4;
				rec.block_scales = sc;

				rec.view.format  = WeightFormat::Fp4;
				rec.view.type    = GgmlType::Unknown;
				rec.view.ndims   = is_3d ? 3u : 2u;
				rec.view.dims[0] = K;
				rec.view.dims[1] = R;
				rec.view.dims[2] = is_3d ? E : 1u;
				rec.view.dims[3] = 1u;
				rec.view.data    = rt.data;
				rec.view.nbytes  = rt.nbytes;

				WeightBundle &wb = rec.view.bundle;
				wb.format       = WeightFormat::Fp4;
				wb.ggml_type    = GgmlType::Unknown;
				wb.n_planes     = fp4_expected_n_planes(flags);
				wb.bits         = 4u;
				wb.group_size   = kFp4Nvfp4GroupSize;
				wb.format_flags = flags;
				wb.materialized = true;

				wb.planes[0] = WeightPlane{
					rt.data,
					rt.nbytes,
					static_cast<uint32_t>(K_half),
					w_exp_stride,
					PlaneDtype::U8,
					PlaneLayout::RowMajor,
					1u,
					1u,
					0u,
				};
				wb.planes[1] = WeightPlane{
					sc.data,
					sc.nbytes,
					static_cast<uint32_t>(Sk),
					s_exp_stride,
					PlaneDtype::F8E4M3,
					PlaneLayout::Tiled2D,
					1u,
					static_cast<uint16_t>(kFp4Nvfp4GroupSize),
					0u,
				};
				if (fp4_has_global_scale(flags))
					wb.planes[fp4_global_scale_plane(flags)] = p_global;
				if (fp4_has_input_scale(flags))
					wb.planes[fp4_input_scale_plane(flags)] = p_input;

				if (fp4_validate_bundle(wb, static_cast<uint32_t>(K),
							static_cast<uint32_t>(R),
							is_3d, static_cast<uint32_t>(E)) != 0) {
					set_err(err, "NVFP4 bundle validation failed on '" + raw_name + "'");
					return -EINVAL;
				}
				return 0;
			}

			/* MXFP4 (group_size = 32, U8 E8M0 scales) */
			if (raw_tensors.count(raw_stem + ".weight_scale_2") != 0u ||
			    raw_tensors.count(raw_stem + ".input_scale") != 0u) {
				set_err(err, "unexpected NVFP4 scale tensor (.weight_scale_2/.input_scale) in MXFP4 checkpoint on '" +
					     raw_stem + "'");
				return -EINVAL;
			}
			const SafetensorsRawTensor *sc_ptr = nullptr;
			if (raw_suf == "_blocks") {
				auto it_us = raw_tensors.find(raw_stem + "_scales");
				if (it_us == raw_tensors.end()) {
					set_err(err, "missing MXFP4 _scales tensor for '" + raw_name + "'");
					return -EINVAL;
				}
				sc_ptr = &it_us->second;
			} else {
				auto it_s1 = raw_tensors.find(raw_stem + ".scales");
				auto it_s2 = raw_tensors.find(raw_stem + ".weight_scale");
				if (it_s1 != raw_tensors.end() && it_s2 != raw_tensors.end()) {
					set_err(err, "ambiguous MXFP4 scale tensors (both .scales and .weight_scale present) on '" +
						     raw_stem + "'");
					return -EINVAL;
				}
				if (it_s1 == raw_tensors.end() && it_s2 == raw_tensors.end()) {
					set_err(err, "missing MXFP4 scale tensor (.scales or .weight_scale) for '" +
						     raw_name + "'");
					return -EINVAL;
				}
				sc_ptr = (it_s1 != raw_tensors.end()) ? &it_s1->second : &it_s2->second;
			}

			const SafetensorsRawTensor &sc = *sc_ptr;
			if (sc.dtype != PlaneDtype::U8) {
				set_err(err, "MXFP4 scale tensor must be U8 E8M0 on '" + sc.raw_name + "'");
				return -EINVAL;
			}

			bool     is_3d = false;
			uint64_t E = 1u, R = 0u, G = 0u, K = 0u;
			if (sc.shape.size() == 2u) {
				is_3d = false;
				E     = 1u;
				R     = sc.shape[0];
				G     = sc.shape[1];
				uint64_t g16 = 0u;
				if (!checked_mul_u64(G, 32u, K) || !checked_mul_u64(G, 16u, g16)) {
					set_err(err, "MXFP4 dimension overflow on '" + raw_name + "'");
					return -EINVAL;
				}
				const bool w_ok =
					(rt.shape.size() == 2u && rt.shape[0] == R && rt.shape[1] == g16) ||
					(rt.shape.size() == 3u && rt.shape[0] == R && rt.shape[1] == G &&
					 rt.shape[2] == 16u);
				if (!w_ok) {
					set_err(err, "mismatched 2D MXFP4 weight/scale shape on '" + raw_name + "'");
					return -EINVAL;
				}
			} else if (sc.shape.size() == 3u) {
				is_3d = true;
				E     = sc.shape[0];
				R     = sc.shape[1];
				G     = sc.shape[2];
				uint64_t g16 = 0u;
				if (!checked_mul_u64(G, 32u, K) || !checked_mul_u64(G, 16u, g16)) {
					set_err(err, "MXFP4 3D dimension overflow on '" + raw_name + "'");
					return -EINVAL;
				}
				const bool w_ok =
					(rt.shape.size() == 3u && rt.shape[0] == E && rt.shape[1] == R &&
					 rt.shape[2] == g16) ||
					(rt.shape.size() == 4u && rt.shape[0] == E && rt.shape[1] == R &&
					 rt.shape[2] == G && rt.shape[3] == 16u);
				if (!w_ok) {
					set_err(err, "mismatched 3D MXFP4 weight/scale shape on '" + raw_name + "'");
					return -EINVAL;
				}
			} else {
				set_err(err, "unexpected MXFP4 scale rank on '" + sc.raw_name + "'");
				return -EINVAL;
			}

			if (E == 0u || R == 0u || K == 0u || (K % kFp4Mxfp4GroupSize) != 0u ||
			    E > kU32Max || R > kU32Max || K > kU32Max) {
				set_err(err, "invalid MXFP4 dimensions on '" + raw_name + "'");
				return -EINVAL;
			}

			const uint64_t K_half = K / 2u;
			uint64_t w_exp_stride = 0u, s_exp_stride = 0u;
			uint64_t w_total = 0u, s_total = 0u;
			if (!checked_mul_u64(R, K_half, w_exp_stride) ||
			    !checked_mul_u64(R, G, s_exp_stride) ||
			    !checked_mul_u64(E, w_exp_stride, w_total) ||
			    !checked_mul_u64(E, s_exp_stride, s_total) ||
			    w_total != static_cast<uint64_t>(rt.nbytes) ||
			    s_total != static_cast<uint64_t>(sc.nbytes)) {
				set_err(err, "MXFP4 byte size mismatch on '" + raw_name + "'");
				return -EINVAL;
			}
			if (sc.data && sc.nbytes > 0u &&
			    std::memchr(sc.data, 0xFF, sc.nbytes) != nullptr) {
				set_err(err, "invalid E8M0 NaN (0xFF) scale on '" + sc.raw_name + "'");
				return -EINVAL;
			}

			rec.transform    = TransformKind::Fp4;
			rec.block_scales = sc;

			rec.view.format  = WeightFormat::Fp4;
			rec.view.type    = GgmlType::Unknown;
			rec.view.ndims   = is_3d ? 3u : 2u;
			rec.view.dims[0] = K;
			rec.view.dims[1] = R;
			rec.view.dims[2] = is_3d ? E : 1u;
			rec.view.dims[3] = 1u;
			rec.view.data    = rt.data;
			rec.view.nbytes  = rt.nbytes;

			WeightBundle &wb = rec.view.bundle;
			wb.format       = WeightFormat::Fp4;
			wb.ggml_type    = GgmlType::Unknown;
			wb.n_planes     = 2u;
			wb.bits         = 4u;
			wb.group_size   = kFp4Mxfp4GroupSize;
			wb.format_flags = kFp4FlagMxfp4;
			wb.materialized = true;

			wb.planes[0] = WeightPlane{
				rt.data,
				rt.nbytes,
				static_cast<uint32_t>(K_half),
				w_exp_stride,
				PlaneDtype::U8,
				PlaneLayout::RowMajor,
				1u,
				1u,
				0u,
			};
			wb.planes[1] = WeightPlane{
				sc.data,
				sc.nbytes,
				static_cast<uint32_t>(G),
				s_exp_stride,
				PlaneDtype::U8,
				PlaneLayout::Tiled2D,
				1u,
				static_cast<uint16_t>(kFp4Mxfp4GroupSize),
				0u,
			};

			if (fp4_validate_bundle(wb, static_cast<uint32_t>(K),
						static_cast<uint32_t>(R),
						is_3d, static_cast<uint32_t>(E)) != 0) {
				set_err(err, "MXFP4 bundle validation failed on '" + raw_name + "'");
				return -EINVAL;
			}
			return 0;
		}

		/* Case 2: Special numerical transforms for Qwen3.5+ */
		if (ends_with(canon, ".ssm_a") || ends_with(canon, ".ssm_conv1d.weight") ||
		    hf_is_zero_centered_norm(cfg.arch, canon) ||
		    ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight")) {
			if (!plane_dtype_is_float(rt.dtype)) {
				set_err(err, "unsupported non-float dtype on transformed tensor '" +
					     raw_name + "'");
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
			const uint64_t C = rt.shape[0];
			uint64_t K = 0u;
			if (rt.shape.size() == 3u) {
				if (rt.shape[1] == 1u)
					K = rt.shape[2];
				else if (rt.shape[2] == 1u)
					K = rt.shape[1];
				else {
					set_err(err, "3D conv1d weight must have a singleton dim on '" +
						     raw_name + "'");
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
			rec.transform    = TransformKind::NormAddOneF32;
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
		if (canon == "vision.patch_embed.weight" && rt.shape.size() > 2u) {
			/* Conv patch kernel [out, in, (t,) kh, kw] -> 2D [in_flat, out]. */
			uint64_t in_flat = 1u;
			for (size_t i = 1u; i < rt.shape.size(); i++)
				in_flat *= rt.shape[i];
			rec.view.ndims   = 2u;
			rec.view.dims[0] = in_flat;
			rec.view.dims[1] = rt.shape[0];
		} else if (canon == "vision.pos_embed.weight" && rt.shape.size() == 3u) {
			rec.view.ndims = 2u;
			rec.view.dims[0] = rt.shape[2];
			rec.view.dims[1] = rt.shape[0] * rt.shape[1];
		} else if (rt.shape.empty() && rt.nbytes > 0u) {
			rec.view.ndims = 1u;
			rec.view.dims[0] = 1u;
		} else {
			rec.view.ndims = static_cast<uint32_t>(std::min<size_t>(rt.shape.size(), 4u));
			for (uint32_t i = 0u; i < rec.view.ndims; i++)
				rec.view.dims[i] = rt.shape[rec.view.ndims - 1u - i];
		}
		rec.view.data   = rt.data;
		rec.view.nbytes = rt.nbytes;
		rec.view.bundle = weight_bundle_from_tensor_view(rec.view);
		return 0;
	};

	std::vector<std::string> sorted_names;
	sorted_names.reserve(raw_tensors.size());
	for (const auto &kv : raw_tensors)
		sorted_names.push_back(kv.first);
	std::sort(sorted_names.begin(), sorted_names.end());

	for (const std::string &raw_name : sorted_names) {
		std::string raw_stem, raw_suf;
		const bool has_suf = fp4_split_suffix(raw_name, raw_stem, raw_suf);
		if (has_suf && is_fp4_aux_suffix(raw_suf))
			continue;

		std::string canon;
		int32_t     exp_idx   = -1;
		std::string exp_kind;
		uint32_t    exp_layer = 0u;
		if (hf_is_vision_key(raw_name)) {
			if (!hf_map_vision_tensor_name(raw_name, canon))
				continue;
			if (canon == "vision.patch_embed.weight")
				has_vision_ = true;

		} else if (!fp4_map_to_canonical(raw_name, raw_stem, raw_suf, has_suf, cfg,
						  canon, &exp_idx, &exp_kind, &exp_layer)) {
			continue;
		}

		TensorRecipe rec;
		int rc = build_single_recipe(raw_name, raw_stem, raw_suf, has_suf,
					     canon, raw_tensors.at(raw_name), rec);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			auto &emap = per_expert_map[ExpertKey{exp_layer, exp_kind}];
			const uint32_t eidx = static_cast<uint32_t>(exp_idx);
			if (emap.count(eidx) != 0u) {
				set_err(err, "duplicate expert index " + std::to_string(eidx) +
					     " for layer " + std::to_string(exp_layer) + " " +
					     exp_kind + " (raw '" + raw_name + "')");
				return -EINVAL;
			}
			emap.emplace(eidx, std::move(rec));
		} else {
			if (recipe_index_.count(canon) != 0u) {
				set_err(err, "duplicate canonical tensor '" + canon +
					     "' (raw '" + raw_name + "')");
				return -EINVAL;
			}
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
		const uint32_t E = static_cast<uint32_t>(emap.size());
		const TensorRecipe &first = emap.begin()->second;
		const std::string canon =
			"blk." + std::to_string(ek.layer) + ".ffn_" + ek.kind + "_exps.weight";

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
		stacked.transform                = TransformKind::StackedExperts;
		stacked.view.name                = canon;
		stacked.view.format              = first.view.format;
		stacked.view.type                = first.view.type;
		stacked.view.ndims               = 3u;
		stacked.view.dims[0]             = first.view.dims[0];
		stacked.view.dims[1]             = first.view.dims[1];
		stacked.view.dims[2]             = E;
		stacked.view.dims[3]             = 1u;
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
				static_cast<uint64_t>(first.view.bundle.planes[p].nbytes);
		}

		stacked.expert_recipes.reserve(E);
		for (uint32_t e = 0u; e < E; e++) {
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
			    ev.bundle.group_size != first.view.bundle.group_size ||
			    ev.bundle.format_flags != first.view.bundle.format_flags) {
				set_err(err, "heterogeneous expert quant/shape inside " + canon);
				return -EINVAL;
			}
			for (uint32_t p = 0u; p < ev.bundle.n_planes; p++) {
				if (ev.bundle.planes[p].dtype != first.view.bundle.planes[p].dtype ||
				    ev.bundle.planes[p].layout != first.view.bundle.planes[p].layout ||
				    ev.bundle.planes[p].tile_r != first.view.bundle.planes[p].tile_r ||
				    ev.bundle.planes[p].tile_k != first.view.bundle.planes[p].tile_k ||
				    ev.bundle.planes[p].tile_row_phase != first.view.bundle.planes[p].tile_row_phase ||
				    ev.bundle.planes[p].row_bytes != first.view.bundle.planes[p].row_bytes ||
				    ev.bundle.planes[p].nbytes != first.view.bundle.planes[p].nbytes) {
					set_err(err, "heterogeneous expert plane layout/dtype/size inside " + canon);
					return -EINVAL;
				}
			}
			stacked.expert_recipes.push_back(it->second);
		}
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "duplicate canonical tensor '" + canon +
				     "' (conflicting native 3D and per-expert 2D experts)");
			return -EINVAL;
		}
		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}

	if (find_tensor("output.weight") == nullptr)
		cfg.tied_embeddings = true;
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::FullAttention) {
			if (find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight") !=
			    nullptr) {
				cfg.has_qk_norm = true;
				if (cfg.arch == ArchKind::Cohere)
					cfg.qk_norm_per_head_layernorm = true;
			}
			if (const TensorView *qv = find_tensor("blk." + std::to_string(l) + ".attn_q.weight")) {
				const uint64_t q_out  = qv->dims[1];
				const uint64_t base_q = static_cast<uint64_t>(cfg.n_heads) *
				                        cfg.head_dim_for_layer(l);
				if (q_out == base_q * 2u)
					cfg.has_attn_output_gate = true;
				else if (q_out == base_q)
					cfg.has_attn_output_gate = false;
			}
			break;
		}
	}
	if (cfg.n_mtp_layers > 0u) {
		const std::string mtp_pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (find_tensor(mtp_pfx + "nextn.eh_proj.weight") == nullptr)
			cfg.n_mtp_layers = 0u;
	}
	hf_reconcile_gptoss_moe_layout(
		[this](const std::string &name) { return find_tensor(name); }, cfg);

	return 0;
}

int Fp4SafetensorsStore::open(const std::string &path, std::string *err)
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

const TensorView *Fp4SafetensorsStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	if (it == recipe_index_.end())
		return nullptr;
	return &recipes_[it->second].view;
}

void Fp4SafetensorsStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

int Fp4SafetensorsStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "Fp4SafetensorsStore is not open");
		return -EINVAL;
	}
	out = archive_.config();
	return 0;
}

int Fp4SafetensorsStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!is_open()) {
		set_err(err, "Fp4SafetensorsStore is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "model store does not contain a vision encoder");
		return -ENOTSUP;
	}
	return hf_parse_vision_config(archive_.dir_path(), archive_.config_json(), out, err);
}

int Fp4SafetensorsStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	return archive_.load_tokenizer(tok, err);
}

int Fp4SafetensorsStore::materialize_recipe(const TensorRecipe &rec,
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

	case TransformKind::Fp4:
		set_err(err, "Fp4 tensor '" + rec.view.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;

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
		for (size_t i = 0u; i < n; i++) {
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
		if (rec.view.format == WeightFormat::Fp4 || rec.view.bundle.n_planes > 1u) {
			set_err(err, "Fp4 tensor '" + rec.view.name +
				     "' requires materialize_bundle() (no 1D repacking)");
			return -ENOTSUP;
		}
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

int Fp4SafetensorsStore::materialize_recipe_bundle(const TensorRecipe &rec,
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

	case TransformKind::Fp4:
		/* Zero-copy: all 2-4 planes point directly into mmap'd safetensors shards. */
		out = rec.view.bundle;
		return (out.n_planes >= 2u && out.n_planes <= kMaxWeightPlanes) ? 0 : -EINVAL;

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
			out.materialized     = (mv.data != nullptr);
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

int Fp4SafetensorsStore::materialize_tensor(const TensorView &tv,
					    std::vector<uint8_t> &scratch,
					    const uint8_t **out_ptr,
					    size_t *out_nbytes,
					    std::string *err) const
{
	/* Fail fast before touching/reserving scratch for any multi-plane or FP4 tensor. */
	if (tv.format == WeightFormat::Fp4 || tv.bundle.n_planes > 1u) {
		set_err(err, "Fp4 tensor '" + tv.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Fp4SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.view.format == WeightFormat::Fp4 || rec.view.bundle.n_planes > 1u) {
		set_err(err, "Fp4 tensor '" + rec.view.name +
			     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	return materialize_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int Fp4SafetensorsStore::materialize_bundle(const TensorView &tv,
					    std::vector<std::vector<uint8_t>> &plane_scratch,
					    WeightBundle &out,
					    std::string *err) const
{
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Fp4SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::Fp4 ||
	    rec.transform == TransformKind::StackedExperts) {
		return materialize_recipe_bundle(rec, plane_scratch, out, err);
	}
	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int Fp4SafetensorsStore::materialize_expert_slice(const TensorView &tv, uint32_t expert_id,
                                                  std::vector<std::vector<uint8_t>> &plane_scratch,
                                                  WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in Fp4SafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::StackedExperts) {
		if (expert_id >= rec.expert_recipes.size()) {
			set_err(err, "expert_id out of range in Fp4SafetensorsStore: " + tv.name);
			return -EINVAL;
		}
		int rc = materialize_recipe_bundle(rec.expert_recipes[expert_id], plane_scratch,
		                                   out, err);
		if (rc != 0)
			return rc;
		const uint32_t np = rec.view.bundle.n_planes;
		if (out.n_planes != np)
			return -EINVAL;
		for (uint32_t p = 0u; p < np; p++)
			out.planes[p].expert_stride = rec.view.bundle.planes[p].expert_stride;
		out.materialized = true;
		return 0;
	}
	return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out, err);
}

} /* namespace cinder */
