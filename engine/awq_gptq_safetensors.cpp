/*
 * Cinder: engine/awq_gptq_safetensors.cpp
 *
 * Mmap-backed AutoAWQ (gemm / gemv) and AutoGPTQ / GPTQModel (4-bit & 8-bit,
 * symmetric & asymmetric, gptq & gptq_v2, desc_act false & true) safetensors
 * ModelStore composed on top of SafetensorsHfArchive. Emits zero-copy native
 * 2-4 plane WeightFormat::AwqGptq WeightBundles via materialize_bundle().
 */

#include "awq_gptq_safetensors.h"
#include "ggml_dequant.h"
#include "json.h"
#include "quant_awq_gptq.h"
#include "quant_format.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>

namespace cinder
{
namespace
{

constexpr uint64_t kU32Max = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string &s, const std::string &pre)
{
	return s.size() >= pre.size() && s.compare(0u, pre.size(), pre) == 0;
}

std::string to_lower_ascii(const std::string &s)
{
	std::string out = s;
	for (char &c : out)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return out;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

bool checked_mul_size(size_t a, size_t b, size_t &out)
{
	return !__builtin_mul_overflow(a, b, &out);
}

inline int32_t read_i32_le_unaligned(const uint8_t *p)
{
	int32_t v = 0;
	std::memcpy(&v, p, sizeof(v));
	return v;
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

bool awq_gptq_split_suffix(const std::string &name, std::string &stem, std::string &suffix)
{
	static constexpr const char *kSuffixes[] = {
		".qweight", ".scales", ".qzeros", ".g_idx", ".weight", ".bias",
	};
	for (const char *suf : kSuffixes) {
		const size_t slen = std::strlen(suf);
		if (name.size() >= slen && name.compare(name.size() - slen, slen, suf) == 0) {
			stem = name.substr(0u, name.size() - slen);
			suffix = suf + 1u;
			return true;
		}
	}
	return false;
}

bool is_awq_gptq_aux_suffix(const std::string &suffix)
{
	return suffix == "scales" || suffix == "qzeros" || suffix == "g_idx";
}

bool awq_gptq_map_to_canonical(const std::string &raw_name, const std::string &raw_stem,
                               const std::string &raw_suf, bool has_suf, const ModelConfig &cfg,
                               std::string &out_canon, int32_t *out_expert_idx,
                               std::string *out_expert_kind, uint32_t *out_expert_layer)
{
	const std::string normalized_raw =
		(has_suf && raw_suf == "qweight") ? (raw_stem + ".weight") : raw_name;
	const std::string stripped = hf_strip_prefix(normalized_raw);
	if (hf_map_to_canonical(stripped, cfg, out_canon, out_expert_idx, out_expert_kind,
	                        out_expert_layer))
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
				if (eidx_u64 >
				    static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
					ok = false;
					break;
				}
			}
			if (ok && sub.substr(edot + 1u) == "gate_up_proj.weight") {
				if (out_expert_idx)
					*out_expert_idx = static_cast<int32_t>(eidx_u64);
				if (out_expert_kind)
					*out_expert_kind = "gate_up";
				if (out_expert_layer)
					*out_expert_layer = layer;
				out_canon = pfx + "ffn_gate_up_exps.weight";
				return true;
			}
		}
	}
	return false;
}

const JsonValue *find_qcfg_obj(const JsonValue *obj, bool require_method)
{
	if (!obj || !obj->is_object())
		return nullptr;
	for (const char *key : {"quantization", "quantization_config"}) {
		if (const JsonValue *q = obj->find(key);
		    q && q->is_object() && !q->as_object().empty()) {
			if (!require_method)
				return q;
			if (const JsonValue *qm = q->find("quant_method");
			    qm && qm->is_string() && !qm->as_string().empty())
				return q;
		}
	}
	return nullptr;
}

struct ParsedAwqGptqConfig {
	uint32_t kind = kAwqGptqKindGptq;
	uint32_t bits = 4u;
	bool has_group_size = false;
	int64_t group_size = 128; /* -1 allowed for GPTQ -> gs = K */
	bool require_qzeros = false;
	bool gptq_v2 = false;
	bool desc_act = false;
};

int parse_awq_gptq_config(const JsonValue &config_json, const std::string &dir_path,
                          const std::unordered_map<std::string, SafetensorsRawTensor> &raw_tensors,
                          ParsedAwqGptqConfig &out, std::string *err)
{
	const JsonValue *tc = config_json.find("text_config");
	if (tc && !tc->is_object())
		tc = nullptr;

	JsonValue standalone_root;
	const JsonValue *qcfg = find_qcfg_obj(&config_json, true);
	if (!qcfg)
		qcfg = find_qcfg_obj(tc, true);
	if (!qcfg)
		qcfg = find_qcfg_obj(&config_json, false);
	if (!qcfg)
		qcfg = find_qcfg_obj(tc, false);

	if (!qcfg && !dir_path.empty()) {
		for (const char *fname : {"quantization_config.json", "quantize_config.json"}) {
			std::string q_raw;
			if (!hf_read_file_string(hf_join_path(dir_path, fname), q_raw))
				continue;
			JsonValue parsed;
			if (json_parse(q_raw, parsed, nullptr) != 0 || !parsed.is_object())
				continue;
			standalone_root = std::move(parsed);
			if (const JsonValue *nested = find_qcfg_obj(&standalone_root, true))
				qcfg = nested;
			else if (const JsonValue *nested2 = find_qcfg_obj(&standalone_root, false))
				qcfg = nested2;
			else if (!standalone_root.as_object().empty())
				qcfg = &standalone_root;
			if (qcfg)
				break;
		}
	}

	std::string qmethod;
	if (qcfg && qcfg->is_object()) {
		if (const JsonValue *qm = qcfg->find("quant_method"); qm && !qm->is_null()) {
			if (!qm->is_string()) {
				set_err(err, "invalid quant_method (expected string)");
				return -EINVAL;
			}
			qmethod = to_lower_ascii(qm->as_string());
		}
	}

	if (qmethod.empty()) {
		if (qcfg &&
		    (qcfg->find("zero_point") != nullptr || qcfg->find("version") != nullptr)) {
			qmethod = "awq";
		} else if (qcfg &&
		           (qcfg->find("desc_act") != nullptr || qcfg->find("sym") != nullptr ||
		            qcfg->find("damp_percent") != nullptr ||
		            qcfg->find("checkpoint_format") != nullptr)) {
			qmethod = "gptq";
		} else {
			/* Fallback: inspect raw tensors for .g_idx (GPTQ-only) */
			bool saw_g_idx = false;
			for (const auto &kv : raw_tensors) {
				std::string st, suf;
				if (awq_gptq_split_suffix(kv.first, st, suf) && suf == "g_idx") {
					saw_g_idx = true;
					break;
				}
			}
			qmethod = saw_g_idx ? "gptq" : "awq";
		}
	}

	if (qmethod != "awq" && qmethod != "gptq") {
		set_err(err, "unsupported AWQ/GPTQ quant_method '" + qmethod + "'");
		return -ENOTSUP;
	}

	out = ParsedAwqGptqConfig{};

	if (qmethod == "awq") {
		out.kind = kAwqGptqKindAwqGemm;
		out.bits = 4u;
		out.require_qzeros = true;
		out.gptq_v2 = false;
		out.desc_act = false;

		if (qcfg && qcfg->is_object()) {
			if (const JsonValue *bv = qcfg->find("bits"); bv && !bv->is_null()) {
				if (!bv->is_int()) {
					set_err(err, "invalid AWQ bits (expected integer)");
					return -EINVAL;
				}
				const int64_t b = bv->as_int(-1);
				if (b <= 0) {
					set_err(err, "invalid AWQ bits value");
					return -EINVAL;
				}
				if (b != 4) {
					set_err(err, "unsupported AWQ bits=" + std::to_string(b) +
					                     " (only 4-bit AWQ is supported)");
					return -ENOTSUP;
				}
				out.bits = 4u;
			}
			if (const JsonValue *gv = qcfg->find("group_size"); gv && !gv->is_null()) {
				if (!gv->is_int()) {
					set_err(err, "invalid AWQ group_size (expected integer)");
					return -EINVAL;
				}
				const int64_t gs = gv->as_int(0);
				if (gs <= 0 || static_cast<uint64_t>(gs) > kU32Max) {
					set_err(err, "invalid AWQ group_size value");
					return -EINVAL;
				}
				out.has_group_size = true;
				out.group_size = gs;
			}
			if (const JsonValue *zv = qcfg->find("zero_point"); zv && !zv->is_null()) {
				if (!zv->is_bool()) {
					set_err(err, "invalid AWQ zero_point (expected boolean)");
					return -EINVAL;
				}
				out.require_qzeros = zv->as_bool(true);
			}
			if (const JsonValue *vv = qcfg->find("version"); vv && !vv->is_null()) {
				if (!vv->is_string()) {
					set_err(err, "invalid AWQ version (expected string)");
					return -EINVAL;
				}
				const std::string ver = to_lower_ascii(vv->as_string());
				if (ver == "gemm") {
					out.kind = kAwqGptqKindAwqGemm;
				} else if (ver == "gemv") {
					out.kind = kAwqGptqKindAwqGemv;
				} else {
					set_err(err, "unsupported AWQ version '" + vv->as_string() +
					                     "' (supported: 'gemm', 'gemv')");
					return -ENOTSUP;
				}
			}
		}
		return 0;
	}

	/* GPTQ */
	out.kind = kAwqGptqKindGptq;
	out.bits = 4u;
	out.require_qzeros = true;
	out.gptq_v2 = false;
	out.desc_act = false;

	if (qcfg && qcfg->is_object()) {
		if (const JsonValue *bv = qcfg->find("bits"); bv && !bv->is_null()) {
			if (!bv->is_int()) {
				set_err(err, "invalid GPTQ bits (expected integer)");
				return -EINVAL;
			}
			const int64_t b = bv->as_int(-1);
			if (b <= 0) {
				set_err(err, "invalid GPTQ bits value");
				return -EINVAL;
			}
			if (b != 4 && b != 8) {
				set_err(err, "unsupported GPTQ bits=" + std::to_string(b) +
				                     " (supported: 4, 8)");
				return -ENOTSUP;
			}
			out.bits = static_cast<uint32_t>(b);
		}
		if (const JsonValue *gv = qcfg->find("group_size"); gv && !gv->is_null()) {
			if (!gv->is_int()) {
				set_err(err, "invalid GPTQ group_size (expected integer)");
				return -EINVAL;
			}
			const int64_t gs = gv->as_int(0);
			if (gs == 0 || gs < -1 || (gs > 0 && static_cast<uint64_t>(gs) > kU32Max)) {
				set_err(err, "invalid GPTQ group_size value");
				return -EINVAL;
			}
			out.has_group_size = true;
			out.group_size = gs;
		}
		if (const JsonValue *sv = qcfg->find("sym"); sv && !sv->is_null()) {
			if (!sv->is_bool()) {
				set_err(err, "invalid GPTQ sym (expected boolean)");
				return -EINVAL;
			}
			out.require_qzeros = !sv->as_bool(false);
		}
		if (const JsonValue *dv = qcfg->find("desc_act"); dv && !dv->is_null()) {
			if (!dv->is_bool()) {
				set_err(err, "invalid GPTQ desc_act (expected boolean)");
				return -EINVAL;
			}
			out.desc_act = dv->as_bool(false);
		}
		if (const JsonValue *cf = qcfg->find("checkpoint_format"); cf && !cf->is_null()) {
			if (!cf->is_string()) {
				set_err(err, "invalid GPTQ checkpoint_format (expected string)");
				return -EINVAL;
			}
			const std::string fmt = to_lower_ascii(cf->as_string());
			if (fmt.empty() || fmt == "gptq") {
				out.gptq_v2 = false;
			} else if (fmt == "gptq_v2") {
				out.gptq_v2 = true;
			} else {
				set_err(err, "unsupported GPTQ checkpoint_format '" +
				                     cf->as_string() +
				                     "' (supported: 'gptq', 'gptq_v2')");
				return -ENOTSUP;
			}
		}
		if (const JsonValue *mv = qcfg->find("is_marlin_format"); mv && !mv->is_null()) {
			if (!mv->is_bool()) {
				set_err(err, "invalid GPTQ is_marlin_format (expected boolean)");
				return -EINVAL;
			}
			if (mv->as_bool(false)) {
				set_err(err, "unsupported GPTQ Marlin checkpoint format");
				return -ENOTSUP;
			}
		}
	}
	return 0;
}

} /* namespace */

AwqGptqSafetensorsStore::~AwqGptqSafetensorsStore()
{
	close();
}

void AwqGptqSafetensorsStore::close()
{
	archive_.close();
	recipes_.clear();
	recipe_index_.clear();
	has_vision_ = false;
}

int AwqGptqSafetensorsStore::build_canonical_recipes(std::string *err)
{
	const JsonValue &config_json = archive_.config_json();
	ModelConfig &cfg = archive_.mutable_config();
	const auto &raw_tensors = archive_.raw_tensors();

	ParsedAwqGptqConfig qcfg{};
	int crc = parse_awq_gptq_config(config_json, archive_.dir_path(), raw_tensors, qcfg, err);
	if (crc != 0)
		return crc;

	/* Reject orphan companion tensors (.scales / .qzeros / .g_idx without .qweight) and
	 * .g_idx tensors inside AWQ checkpoints. */
	for (const auto &kv : raw_tensors) {
		std::string st, suf;
		if (!awq_gptq_split_suffix(kv.first, st, suf) || !is_awq_gptq_aux_suffix(suf))
			continue;
		if (raw_tensors.find(st + ".qweight") == raw_tensors.end()) {
			set_err(err, "orphan AWQ/GPTQ companion tensor '" + kv.first +
			                     "' without matching .qweight");
			return -EINVAL;
		}
		if (suf == "g_idx" && qcfg.kind != kAwqGptqKindGptq) {
			set_err(err,
			        "unexpected .g_idx tensor '" + kv.first + "' in AWQ checkpoint");
			return -EINVAL;
		}
	}

	struct ExpertKey {
		uint32_t layer;
		std::string kind;
		bool operator<(const ExpertKey &o) const
		{
			return layer != o.layer ? layer < o.layer : kind < o.kind;
		}
	};
	std::map<ExpertKey, std::map<uint32_t, TensorRecipe>> per_expert_map;

	auto build_single_recipe = [&](const std::string &raw_name, const std::string &raw_stem,
	                               const std::string &raw_suf, bool has_suf,
	                               const std::string &canon, const SafetensorsRawTensor &rt,
	                               TensorRecipe &rec) -> int {
		rec = TensorRecipe{};
		rec.view.name = canon;
		rec.primary = rt;

		/* Case 1: Quantized AWQ/GPTQ tensor (.qweight) */
		if (has_suf && raw_suf == "qweight") {
			if (raw_tensors.count(raw_stem + ".weight") != 0u) {
				set_err(err, "ambiguous weight tensors (both .qweight and .weight "
				             "present) on '" +
				                     raw_stem + "'");
				return -EINVAL;
			}
			if (rt.dtype != PlaneDtype::I32) {
				set_err(err, "AWQ/GPTQ .qweight tensor '" + raw_name +
				                     "' must have I32 dtype");
				return -EINVAL;
			}
			auto it_sc = raw_tensors.find(raw_stem + ".scales");
			if (it_sc == raw_tensors.end()) {
				set_err(err,
				        "missing .scales companion tensor for '" + raw_name + "'");
				return -EINVAL;
			}
			const SafetensorsRawTensor &sc = it_sc->second;
			if (!plane_dtype_is_float(sc.dtype)) {
				set_err(err, "AWQ/GPTQ .scales tensor '" + sc.raw_name +
				                     "' must be F16, BF16, or F32");
				return -EINVAL;
			}
			const uint64_t s_elem = static_cast<uint64_t>(plane_dtype_bytes(sc.dtype));
			if (s_elem == 0u)
				return -EINVAL;

			if (rt.shape.size() != 2u && rt.shape.size() != 3u) {
				set_err(err, "unexpected .qweight rank on '" + raw_name +
				                     "' (expected 2D or 3D)");
				return -EINVAL;
			}
			const bool is_3d = (rt.shape.size() == 3u);
			const uint64_t E = is_3d ? rt.shape[0] : 1u;
			const uint64_t d0 = is_3d ? rt.shape[1] : rt.shape[0];
			const uint64_t d1 = is_3d ? rt.shape[2] : rt.shape[1];
			if (E == 0u || d0 == 0u || d1 == 0u || E > kU32Max) {
				set_err(err, "invalid .qweight dimensions on '" + raw_name + "'");
				return -EINVAL;
			}

			const uint32_t pack = 32u / qcfg.bits;
			uint64_t K = 0u, R = 0u, ng = 0u, gs = 0u;
			uint64_t p0_rb = 0u, p1_rb = 0u, p2_rb = 0u;
			uint64_t p0_exp = 0u, p1_exp = 0u, p2_exp = 0u;
			PlaneLayout main_layout = PlaneLayout::OpaqueBlob;

			if (qcfg.kind == kAwqGptqKindAwqGemm) {
				/* qweight: [K, R/8] (or [E, K, R/8]), scales: [ng, R] (or [E, ng, R]) */
				K = d0;
				if (!checked_mul_u64(d1, 8u, R) || K > kU32Max || R > kU32Max) {
					set_err(err, "AWQ GEMM .qweight dimension overflow on '" +
					                     raw_name + "'");
					return -EINVAL;
				}
				const bool sc_rank_ok =
					(!is_3d && sc.shape.size() == 2u && sc.shape[1] == R) ||
					(is_3d && sc.shape.size() == 3u && sc.shape[0] == E &&
				         sc.shape[2] == R);
				if (!sc_rank_ok) {
					set_err(err, "mismatched AWQ GEMM .scales shape on '" +
					                     sc.raw_name + "'");
					return -EINVAL;
				}
				ng = is_3d ? sc.shape[1] : sc.shape[0];
				if (ng == 0u || (K % ng) != 0u) {
					set_err(err, "invalid AWQ GEMM group count on '" +
					                     sc.raw_name + "'");
					return -EINVAL;
				}
				gs = K / ng;
				if (qcfg.has_group_size &&
				    static_cast<uint64_t>(qcfg.group_size) != gs) {
					set_err(err, "AWQ GEMM .scales group_size mismatch on '" +
					                     sc.raw_name + "'");
					return -EINVAL;
				}
				if (!checked_mul_u64(K, d1, p0_exp) ||
				    !checked_mul_u64(p0_exp, 4u, p0_exp) ||
				    !checked_mul_u64(ng, R, p1_exp) ||
				    !checked_mul_u64(p1_exp, s_elem, p1_exp)) {
					set_err(err, "AWQ GEMM byte size overflow on '" + raw_name +
					                     "'");
					return -EINVAL;
				}
				main_layout = PlaneLayout::OpaqueBlob;
			} else if (qcfg.kind == kAwqGptqKindAwqGemv) {
				/* qweight: [R, K/8] (or [E, R, K/8]), scales: [R, ng] (or [E, R, ng]) */
				R = d0;
				if (!checked_mul_u64(d1, 8u, K) || K > kU32Max || R > kU32Max) {
					set_err(err, "AWQ GEMV .qweight dimension overflow on '" +
					                     raw_name + "'");
					return -EINVAL;
				}
				const bool sc_rank_ok =
					(!is_3d && sc.shape.size() == 2u && sc.shape[0] == R) ||
					(is_3d && sc.shape.size() == 3u && sc.shape[0] == E &&
				         sc.shape[1] == R);
				if (!sc_rank_ok) {
					set_err(err, "mismatched AWQ GEMV .scales shape on '" +
					                     sc.raw_name + "'");
					return -EINVAL;
				}
				ng = is_3d ? sc.shape[2] : sc.shape[1];
				if (ng == 0u || (K % ng) != 0u) {
					set_err(err, "invalid AWQ GEMV group count on '" +
					                     sc.raw_name + "'");
					return -EINVAL;
				}
				gs = K / ng;
				if (qcfg.has_group_size &&
				    static_cast<uint64_t>(qcfg.group_size) != gs) {
					set_err(err, "AWQ GEMV .scales group_size mismatch on '" +
					                     sc.raw_name + "'");
					return -EINVAL;
				}
				if (!checked_mul_u64(d1, 4u, p0_rb) ||
				    !checked_mul_u64(ng, s_elem, p1_rb) || p0_rb > kU32Max ||
				    p1_rb > kU32Max || !checked_mul_u64(R, p0_rb, p0_exp) ||
				    !checked_mul_u64(R, p1_rb, p1_exp)) {
					set_err(err, "AWQ GEMV byte size overflow on '" + raw_name +
					                     "'");
					return -EINVAL;
				}
				main_layout = PlaneLayout::RowMajor;
			} else {
				/* Gptq: qweight [K/pack, R] (or [E, K/pack, R]), scales [ng, R] (or [E, ng, R]) */
				R = d1;
				if (!checked_mul_u64(d0, pack, K) || K > kU32Max || R > kU32Max) {
					set_err(err, "GPTQ .qweight dimension overflow on '" +
					                     raw_name + "'");
					return -EINVAL;
				}
				const bool sc_rank_ok =
					(!is_3d && sc.shape.size() == 2u && sc.shape[1] == R) ||
					(is_3d && sc.shape.size() == 3u && sc.shape[0] == E &&
				         sc.shape[2] == R);
				if (!sc_rank_ok) {
					set_err(err, "mismatched GPTQ .scales shape on '" +
					                     sc.raw_name + "'");
					return -EINVAL;
				}
				ng = is_3d ? sc.shape[1] : sc.shape[0];
				if (ng == 0u || (K % ng) != 0u) {
					set_err(err, "invalid GPTQ group count on '" + sc.raw_name +
					                     "'");
					return -EINVAL;
				}
				gs = K / ng;
				if (qcfg.has_group_size) {
					const uint64_t exp_gs =
						(qcfg.group_size == -1)
							? K
							: static_cast<uint64_t>(qcfg.group_size);
					if (gs != exp_gs) {
						set_err(err,
						        "GPTQ .scales group_size mismatch on '" +
						                sc.raw_name + "'");
						return -EINVAL;
					}
				}
				if (!checked_mul_u64(d0, R, p0_exp) ||
				    !checked_mul_u64(p0_exp, 4u, p0_exp) ||
				    !checked_mul_u64(ng, R, p1_exp) ||
				    !checked_mul_u64(p1_exp, s_elem, p1_exp)) {
					set_err(err,
					        "GPTQ byte size overflow on '" + raw_name + "'");
					return -EINVAL;
				}
				main_layout = PlaneLayout::OpaqueBlob;
			}

			uint64_t p0_total = 0u, p1_total = 0u;
			if (!checked_mul_u64(E, p0_exp, p0_total) ||
			    !checked_mul_u64(E, p1_exp, p1_total) ||
			    p0_total != static_cast<uint64_t>(rt.nbytes) ||
			    p1_total != static_cast<uint64_t>(sc.nbytes)) {
				set_err(err, "AWQ/GPTQ .qweight/.scales byte size mismatch on '" +
				                     raw_name + "'");
				return -EINVAL;
			}

			uint32_t flags = qcfg.kind;

			/* Optional / required .qzeros companion */
			WeightPlane p_qzeros{};
			auto it_qz = raw_tensors.find(raw_stem + ".qzeros");
			if (it_qz != raw_tensors.end()) {
				const SafetensorsRawTensor &qz = it_qz->second;
				if (qz.dtype != PlaneDtype::I32) {
					set_err(err, "AWQ/GPTQ .qzeros tensor '" + qz.raw_name +
					                     "' must be I32");
					return -EINVAL;
				}
				bool qz_ok = false;
				if (qcfg.kind == kAwqGptqKindAwqGemm) {
					const uint64_t r_pack = R / 8u;
					qz_ok = (!is_3d && qz.shape.size() == 2u &&
					         qz.shape[0] == ng && qz.shape[1] == r_pack) ||
					        (is_3d && qz.shape.size() == 3u &&
					         qz.shape[0] == E && qz.shape[1] == ng &&
					         qz.shape[2] == r_pack);
					if (qz_ok && (!checked_mul_u64(ng, r_pack, p2_exp) ||
					              !checked_mul_u64(p2_exp, 4u, p2_exp)))
						qz_ok = false;
				} else if (qcfg.kind == kAwqGptqKindAwqGemv) {
					if ((ng % 8u) == 0u) {
						const uint64_t ng_pack = ng / 8u;
						qz_ok = (!is_3d && qz.shape.size() == 2u &&
						         qz.shape[0] == R &&
						         qz.shape[1] == ng_pack) ||
						        (is_3d && qz.shape.size() == 3u &&
						         qz.shape[0] == E && qz.shape[1] == R &&
						         qz.shape[2] == ng_pack);
						if (qz_ok &&
						    (!checked_mul_u64(ng_pack, 4u, p2_rb) ||
						     p2_rb > kU32Max ||
						     !checked_mul_u64(R, p2_rb, p2_exp)))
							qz_ok = false;
					}
				} else {
					if ((R % pack) == 0u) {
						const uint64_t r_pack = R / pack;
						qz_ok = (!is_3d && qz.shape.size() == 2u &&
						         qz.shape[0] == ng &&
						         qz.shape[1] == r_pack) ||
						        (is_3d && qz.shape.size() == 3u &&
						         qz.shape[0] == E && qz.shape[1] == ng &&
						         qz.shape[2] == r_pack);
						if (qz_ok &&
						    (!checked_mul_u64(ng, r_pack, p2_exp) ||
						     !checked_mul_u64(p2_exp, 4u, p2_exp)))
							qz_ok = false;
					}
				}
				uint64_t p2_total = 0u;
				if (!qz_ok || !checked_mul_u64(E, p2_exp, p2_total) ||
				    p2_total != static_cast<uint64_t>(qz.nbytes)) {
					set_err(err, "mismatched AWQ/GPTQ .qzeros shape/size on '" +
					                     qz.raw_name + "'");
					return -EINVAL;
				}
				flags |= kAwqGptqFlagHasQzeros;
				if (qcfg.kind == kAwqGptqKindGptq && !qcfg.gptq_v2)
					flags |= kAwqGptqFlagZeroPlusOne;
				rec.qzeros = qz;
				p_qzeros = WeightPlane{
					qz.data,
					qz.nbytes,
					static_cast<uint32_t>(p2_rb),
					p2_exp,
					PlaneDtype::I32,
					main_layout,
					1u,
					1u,
					0u,
				};
			} else if (qcfg.require_qzeros) {
				set_err(err,
				        "missing required .qzeros tensor for asymmetric layer '" +
				                raw_name + "'");
				return -EINVAL;
			}

			/* Optional GPTQ .g_idx companion (validated + auto-elided when strictly sequential) */
			WeightPlane p_gidx{};
			auto it_gi = raw_tensors.find(raw_stem + ".g_idx");
			if (it_gi != raw_tensors.end()) {
				const SafetensorsRawTensor &gi = it_gi->second;
				if (gi.dtype != PlaneDtype::I32) {
					set_err(err, "GPTQ .g_idx tensor '" + gi.raw_name +
					                     "' must be I32");
					return -EINVAL;
				}
				const bool shared_1d = (gi.shape.size() == 1u && gi.shape[0] == K);
				const bool per_exp_2d = (is_3d && gi.shape.size() == 2u &&
				                         gi.shape[0] == E && gi.shape[1] == K);
				if (!shared_1d && !per_exp_2d) {
					set_err(err, "mismatched GPTQ .g_idx shape on '" +
					                     gi.raw_name + "'");
					return -EINVAL;
				}
				const uint64_t gi_per_exp = K * 4u;
				const uint64_t n_sets = per_exp_2d ? E : 1u;
				uint64_t gi_total = 0u;
				if (!checked_mul_u64(n_sets, gi_per_exp, gi_total) ||
				    gi_total != static_cast<uint64_t>(gi.nbytes) || !gi.data) {
					set_err(err, "GPTQ .g_idx byte size mismatch on '" +
					                     gi.raw_name + "'");
					return -EINVAL;
				}
				bool is_sequential = true;
				for (uint64_t e = 0u; e < n_sets; e++) {
					const uint8_t *base =
						gi.data + static_cast<size_t>(e * gi_per_exp);
					for (uint64_t k = 0u; k < K; k++) {
						const int32_t g = read_i32_le_unaligned(
							base + static_cast<size_t>(k * 4u));
						if (g < 0 || static_cast<uint64_t>(g) >= ng) {
							set_err(err, "out-of-range GPTQ .g_idx "
							             "entry on '" +
							                     gi.raw_name + "'");
							return -EINVAL;
						}
						if (static_cast<uint64_t>(g) != (k / gs))
							is_sequential = false;
					}
				}
				if (!is_sequential) {
					flags |= kAwqGptqFlagHasGIdx;
					rec.g_idx = gi;
					p_gidx = WeightPlane{
						gi.data,
						gi.nbytes,
						0u,
						per_exp_2d ? gi_per_exp : 0u,
						PlaneDtype::I32,
						PlaneLayout::InputVec,
						1u,
						1u,
						0u,
					};
				}
			} else if (qcfg.kind == kAwqGptqKindGptq && qcfg.desc_act && ng > 1u) {
				set_err(err,
				        "missing GPTQ .g_idx tensor for desc_act=true layer '" +
				                raw_name + "'");
				return -EINVAL;
			}

			rec.transform = TransformKind::AwqGptq;
			rec.scales = sc;

			rec.view.format = WeightFormat::AwqGptq;
			rec.view.type = GgmlType::Unknown;
			rec.view.ndims = is_3d ? 3u : 2u;
			rec.view.dims[0] = K;
			rec.view.dims[1] = R;
			rec.view.dims[2] = is_3d ? E : 1u;
			rec.view.dims[3] = 1u;
			rec.view.data = rt.data;
			rec.view.nbytes = rt.nbytes;

			WeightBundle &wb = rec.view.bundle;
			wb.format = WeightFormat::AwqGptq;
			wb.ggml_type = GgmlType::Unknown;
			wb.n_planes = awq_gptq_expected_n_planes(flags);
			wb.bits = qcfg.bits;
			wb.group_size = static_cast<uint32_t>(gs);
			wb.format_flags = flags;
			wb.format_meta[0] = (qcfg.kind == kAwqGptqKindAwqGemv) ? 0u : R;
			wb.format_meta[1] = 0u;
			wb.materialized = true;

			wb.planes[0] = WeightPlane{
				rt.data,
				rt.nbytes,
				static_cast<uint32_t>(p0_rb),
				p0_exp,
				PlaneDtype::I32,
				main_layout,
				1u,
				1u,
				0u,
			};
			wb.planes[1] = WeightPlane{
				sc.data, sc.nbytes, static_cast<uint32_t>(p1_rb),
				p1_exp,  sc.dtype,  main_layout,
				1u,      1u,        0u,
			};
			if (awq_gptq_has_qzeros(flags))
				wb.planes[2] = p_qzeros;
			if (awq_gptq_has_g_idx(flags))
				wb.planes[awq_gptq_g_idx_plane(flags)] = p_gidx;

			if (awq_gptq_validate_bundle(wb, static_cast<uint32_t>(K),
			                             static_cast<uint32_t>(R), is_3d,
			                             static_cast<uint32_t>(E)) != 0) {
				set_err(err,
				        "AWQ/GPTQ bundle validation failed on '" + raw_name + "'");
				return -EINVAL;
			}
			return 0;
		}

		/* Case 2: Special unquantized 1D/SSM/conv1d transforms (Qwen3.5+ / Gemma) */
		if (ends_with(canon, ".ssm_a")) {
			if (!plane_dtype_is_float(rt.dtype)) {
				set_err(err, "non-float ssm_a dtype on '" + raw_name + "'");
				return -EINVAL;
			}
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
			rec.transform = TransformKind::NegExpF32;
			rec.view.format = WeightFormat::GgmlBlock;
			rec.view.type = GgmlType::F32;
			rec.view.ndims = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes = static_cast<size_t>(nb);
			rec.view.data = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_conv1d.weight") ||
		    ends_with(canon, ".shortconv.conv.weight")) {
			if (!plane_dtype_is_float(rt.dtype)) {
				set_err(err, "non-float ssm_conv1d dtype on '" + raw_name + "'");
				return -EINVAL;
			}
			if (rt.shape.size() < 2u || rt.shape.size() > 3u) {
				set_err(err, "unexpected ssm_conv1d shape on '" + raw_name + "'");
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
					set_err(err, "3D ssm_conv1d weight must have a singleton "
					             "dim on '" +
					                     raw_name + "'");
					return -EINVAL;
				}
			} else {
				K = rt.shape[1];
			}
			uint64_t elems = 0u, nb = 0u;
			if (!checked_mul_u64(C, K, elems) || !checked_mul_u64(elems, 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err, "ssm_conv1d byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform = TransformKind::CastF32;
			rec.view.format = WeightFormat::GgmlBlock;
			rec.view.type = GgmlType::F32;
			rec.view.ndims = 2u;
			rec.view.dims[0] = K;
			rec.view.dims[1] = C;
			rec.view.nbytes = static_cast<size_t>(nb);
			rec.view.data = rt.data;
			return 0;
		}
		if (hf_is_zero_centered_norm(cfg.arch, canon)) {
			if (!plane_dtype_is_float(rt.dtype)) {
				set_err(err, "non-float RMSNorm dtype on '" + raw_name + "'");
				return -EINVAL;
			}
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
			rec.transform = TransformKind::NormAddOneF32;
			rec.view.format = WeightFormat::GgmlBlock;
			rec.view.type = GgmlType::F32;
			rec.view.ndims = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes = static_cast<size_t>(nb);
			rec.view.data = rt.data;
			return 0;
		}
		if (ends_with(canon, ".ssm_dt.bias") || ends_with(canon, ".ssm_norm.weight") ||
		    ends_with(canon, ".ssm_d") || ends_with(canon, ".ssm_conv1d.bias") ||
		    ends_with(canon, ".shortconv.conv.bias")) {
			if (!plane_dtype_is_float(rt.dtype)) {
				set_err(err, "non-float 1D SSM tensor dtype on '" + raw_name + "'");
				return -EINVAL;
			}
			if (rt.shape.size() != 1u) {
				set_err(err, "unexpected 1D SSM tensor rank on '" + raw_name + "'");
				return -EINVAL;
			}
			uint64_t nb = 0u;
			if (!checked_mul_u64(rt.shape[0], 4u, nb) ||
			    nb > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
				set_err(err,
				        "1D SSM tensor byte size overflow on '" + raw_name + "'");
				return -EINVAL;
			}
			rec.transform = TransformKind::CastF32;
			rec.view.format = WeightFormat::GgmlBlock;
			rec.view.type = GgmlType::F32;
			rec.view.ndims = 1u;
			rec.view.dims[0] = rt.shape[0];
			rec.view.nbytes = static_cast<size_t>(nb);
			rec.view.data = rt.data;
			return 0;
		}

		/* Case 3: Direct unquantized tensor (F32 / F16 / BF16) */
		GgmlType gt = GgmlType::Unknown;
		if (rt.dtype == PlaneDtype::F32)
			gt = GgmlType::F32;
		else if (rt.dtype == PlaneDtype::F16)
			gt = GgmlType::F16;
		else if (rt.dtype == PlaneDtype::BF16)
			gt = GgmlType::BF16;
		else {
			set_err(err, "unsupported unquantized dtype on '" + raw_name + "'");
			return -ENOTSUP;
		}

		rec.transform = TransformKind::Direct;
		rec.view.format = WeightFormat::GgmlBlock;
		rec.view.type = gt;
		if (canon == "vision.patch_embed.weight" && rt.shape.size() > 2u) {
			uint64_t in_flat = 1u;
			for (size_t i = 1u; i < rt.shape.size(); i++)
				in_flat *= rt.shape[i];
			rec.view.ndims = 2u;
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
			rec.view.ndims =
				static_cast<uint32_t>(std::min<size_t>(rt.shape.size(), 4u));
			for (uint32_t i = 0u; i < rec.view.ndims; i++)
				rec.view.dims[i] = rt.shape[rec.view.ndims - 1u - i];
		}
		rec.view.data = rt.data;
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
		const bool has_suf = awq_gptq_split_suffix(raw_name, raw_stem, raw_suf);
		if (has_suf && is_awq_gptq_aux_suffix(raw_suf))
			continue;

		std::string canon;
		int32_t exp_idx = -1;
		std::string exp_kind;
		uint32_t exp_layer = 0u;
		if (hf_is_vision_key(raw_name)) {
			if (!hf_map_vision_tensor_name(raw_name, canon))
				continue;
			if (canon == "vision.patch_embed.weight")
				has_vision_ = true;

		} else if (!awq_gptq_map_to_canonical(raw_name, raw_stem, raw_suf, has_suf, cfg,
		                                      canon, &exp_idx, &exp_kind, &exp_layer)) {
			continue;
		}

		TensorRecipe rec;
		int rc = build_single_recipe(raw_name, raw_stem, raw_suf, has_suf, canon,
		                             raw_tensors.at(raw_name), rec);
		if (rc != 0)
			return rc;

		if (exp_idx >= 0) {
			auto &emap = per_expert_map[ExpertKey{exp_layer, exp_kind}];
			const uint32_t eidx = static_cast<uint32_t>(exp_idx);
			if (emap.count(eidx) != 0u) {
				set_err(err, "duplicate expert index " + std::to_string(eidx) +
				                     " for layer " + std::to_string(exp_layer) +
				                     " " + exp_kind + " (raw '" + raw_name + "')");
				return -EINVAL;
			}
			emap.emplace(eidx, std::move(rec));
		} else {
			if (recipe_index_.count(canon) != 0u) {
				set_err(err, "duplicate canonical tensor '" + canon + "' (raw '" +
				                     raw_name + "')");
				return -EINVAL;
			}
			recipe_index_[canon] = recipes_.size();
			recipes_.push_back(std::move(rec));
		}
	}

	/* Assemble stacked 3D MoE tensors for checkpoints storing experts.{e}.* separately */
	for (auto &ekv : per_expert_map) {
		const ExpertKey &ek = ekv.first;
		const auto &emap = ekv.second;
		if (emap.empty())
			continue;
		const uint32_t E = static_cast<uint32_t>(emap.size());
		const TensorRecipe &first = emap.begin()->second;
		const std::string canon =
			"blk." + std::to_string(ek.layer) + ".ffn_" + ek.kind + "_exps.weight";
		if (recipe_index_.count(canon) != 0u) {
			set_err(err, "conflicting native 3D and per-expert 2D tensors for '" +
			                     canon + "'");
			return -EINVAL;
		}
		if (first.view.ndims != 2u) {
			set_err(err, "unexpected per-expert rank for '" + canon + "'");
			return -EINVAL;
		}

		const bool is_awq_gptq = (first.view.format == WeightFormat::AwqGptq);
		bool any_g_idx = false;
		const uint32_t base_flags = first.view.bundle.format_flags & ~kAwqGptqFlagHasGIdx;

		for (uint32_t e = 0u; e < E; e++) {
			auto it = emap.find(e);
			if (it == emap.end()) {
				set_err(err, "non-contiguous expert indices for '" + canon +
				                     "' (missing expert " + std::to_string(e) +
				                     ")");
				return -EINVAL;
			}
			const TensorRecipe &er = it->second;
			if (er.view.format != first.view.format ||
			    er.view.type != first.view.type || er.view.ndims != 2u ||
			    er.view.dims[0] != first.view.dims[0] ||
			    er.view.dims[1] != first.view.dims[1]) {
				set_err(err, "inconsistent per-expert geometry/format for '" +
				                     canon + "'");
				return -EINVAL;
			}
			if (is_awq_gptq) {
				if ((er.view.bundle.format_flags & ~kAwqGptqFlagHasGIdx) !=
				            base_flags ||
				    er.view.bundle.bits != first.view.bundle.bits ||
				    er.view.bundle.group_size != first.view.bundle.group_size ||
				    er.view.bundle.planes[1].dtype !=
				            first.view.bundle.planes[1].dtype) {
					set_err(err,
					        "inconsistent per-expert AWQ/GPTQ metadata for '" +
					                canon + "'");
					return -EINVAL;
				}
				if (awq_gptq_has_g_idx(er.view.bundle.format_flags))
					any_g_idx = true;
			}
		}

		TensorRecipe stacked;
		stacked.transform = TransformKind::StackedExperts;
		stacked.view.name = canon;
		stacked.view.format = first.view.format;
		stacked.view.type = first.view.type;
		stacked.view.ndims = 3u;
		stacked.view.dims[0] = first.view.dims[0];
		stacked.view.dims[1] = first.view.dims[1];
		stacked.view.dims[2] = E;
		stacked.view.dims[3] = 1u;

		if (is_awq_gptq) {
			const uint32_t stacked_flags =
				base_flags | (any_g_idx ? kAwqGptqFlagHasGIdx : 0u);
			const uint32_t np = awq_gptq_expected_n_planes(stacked_flags);
			WeightBundle &wb = stacked.view.bundle;
			wb.format = WeightFormat::AwqGptq;
			wb.ggml_type = GgmlType::Unknown;
			wb.n_planes = np;
			wb.bits = first.view.bundle.bits;
			wb.group_size = first.view.bundle.group_size;
			wb.format_flags = stacked_flags;
			wb.format_meta[0] = (awq_gptq_kind(stacked_flags) == kAwqGptqKindAwqGemv)
			                            ? 0u
			                            : first.view.dims[1];
			wb.format_meta[1] = 0u;
			wb.materialized = false;

			const uint32_t base_np = awq_gptq_has_qzeros(stacked_flags) ? 3u : 2u;
			for (uint32_t p = 0u; p < base_np; p++) {
				const WeightPlane &fp = first.view.bundle.planes[p];
				size_t total_p = 0u;
				if (!checked_mul_size(static_cast<size_t>(E), fp.nbytes, total_p)) {
					set_err(err, "stacked AWQ/GPTQ plane byte overflow on '" +
					                     canon + "'");
					return -EINVAL;
				}
				wb.planes[p] = WeightPlane{
					nullptr,      total_p,
					fp.row_bytes, static_cast<uint64_t>(fp.nbytes),
					fp.dtype,     fp.layout,
					fp.tile_r,    fp.tile_k,
					0u,
				};
			}
			if (any_g_idx) {
				const uint32_t gp = awq_gptq_g_idx_plane(stacked_flags);
				const size_t gi_per_exp =
					static_cast<size_t>(first.view.dims[0] * 4u);
				size_t total_gi = 0u;
				if (!checked_mul_size(static_cast<size_t>(E), gi_per_exp,
				                      total_gi)) {
					set_err(err, "stacked GPTQ g_idx byte overflow on '" +
					                     canon + "'");
					return -EINVAL;
				}
				wb.planes[gp] = WeightPlane{
					nullptr,
					total_gi,
					0u,
					static_cast<uint64_t>(gi_per_exp),
					PlaneDtype::I32,
					PlaneLayout::InputVec,
					1u,
					1u,
					0u,
				};
			}
			stacked.view.data = nullptr;
			stacked.view.nbytes = wb.planes[0].nbytes;
		} else {
			size_t total_b = 0u;
			if (!checked_mul_size(static_cast<size_t>(E), first.view.nbytes, total_b)) {
				set_err(err, "stacked expert byte overflow on '" + canon + "'");
				return -EINVAL;
			}
			stacked.view.data = nullptr;
			stacked.view.nbytes = total_b;
			WeightBundle wb = first.view.bundle;
			if (wb.n_planes == 0u)
				wb = weight_bundle_from_tensor_view(first.view);
			if (wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes) {
				set_err(err,
				        "invalid unquantized expert bundle on '" + canon + "'");
				return -EINVAL;
			}
			wb.materialized = false;
			for (uint32_t p = 0u; p < wb.n_planes; p++) {
				size_t p_total = 0u;
				if (!checked_mul_size(static_cast<size_t>(E), wb.planes[p].nbytes,
				                      p_total)) {
					set_err(err,
					        "stacked expert plane overflow on '" + canon + "'");
					return -EINVAL;
				}
				wb.planes[p].expert_stride =
					static_cast<uint64_t>(wb.planes[p].nbytes);
				wb.planes[p].nbytes = p_total;
				wb.planes[p].data = nullptr;
			}
			stacked.view.bundle = wb;
		}

		stacked.expert_recipes.reserve(E);
		for (uint32_t e = 0u; e < E; e++)
			stacked.expert_recipes.push_back(emap.at(e));

		recipe_index_[canon] = recipes_.size();
		recipes_.push_back(std::move(stacked));
	}

	/* Fill in inferred n_experts if config omitted it but experts were stacked */
	if (cfg.n_experts == 0u) {
		for (const TensorRecipe &rec : recipes_) {
			if (rec.view.ndims == 3u &&
			    (ends_with(rec.view.name, ".ffn_gate_exps.weight") ||
			     ends_with(rec.view.name, ".ffn_gate_up_exps.weight"))) {
				cfg.n_experts = static_cast<uint32_t>(rec.view.dims[2]);
				break;
			}
		}
	}

	hf_reconcile_model_config([&](const std::string &name) { return find_tensor(name); }, cfg);

	return 0;
}

int AwqGptqSafetensorsStore::open(const std::string &path, std::string *err)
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

const TensorView *AwqGptqSafetensorsStore::find_tensor(const std::string &name) const
{
	auto it = recipe_index_.find(name);
	return it == recipe_index_.end() ? nullptr : &recipes_[it->second].view;
}

void AwqGptqSafetensorsStore::for_each_tensor(
	const std::function<void(const std::string &, const TensorView &)> &fn) const
{
	if (!fn)
		return;
	for (const TensorRecipe &rec : recipes_)
		fn(rec.view.name, rec.view);
}

void AwqGptqSafetensorsStore::for_each_fingerprint_source(
	const std::function<void(const std::string &, const uint8_t *, size_t)> &fn) const
{
	archive_.for_each_fingerprint_source(fn);
}

int AwqGptqSafetensorsStore::parse_model_config(ModelConfig &out, std::string *err) const
{
	if (!archive_.is_open()) {
		set_err(err, "AwqGptqSafetensorsStore is not open");
		return -EINVAL;
	}
	out = archive_.config();
	return 0;
}

int AwqGptqSafetensorsStore::parse_vision_config(VisionConfig &out, std::string *err) const
{
	if (!archive_.is_open()) {
		set_err(err, "AwqGptqSafetensorsStore is not open");
		return -EINVAL;
	}
	if (!has_vision_) {
		set_err(err, "checkpoint contains no vision weights");
		return -ENOTSUP;
	}
	return hf_parse_vision_config(archive_.dir_path(), archive_.config_json(), out, err);
}

int AwqGptqSafetensorsStore::load_tokenizer(Tokenizer &tok, std::string *err) const
{
	return archive_.load_tokenizer(tok, err);
}

int AwqGptqSafetensorsStore::materialize_recipe(const TensorRecipe &rec,
                                                std::vector<uint8_t> &scratch,
                                                const uint8_t **out_ptr, size_t *out_nbytes,
                                                std::string *err) const
{
	if (!out_ptr || !out_nbytes)
		return -EINVAL;

	switch (rec.transform) {
	case TransformKind::Direct:
		*out_ptr = rec.primary.data;
		*out_nbytes = rec.primary.nbytes;
		return 0;

	case TransformKind::AwqGptq:
		set_err(err, "AwqGptq tensor '" + rec.view.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;

	case TransformKind::NormAddOneF32:
	case TransformKind::NegExpF32:
	case TransformKind::CastF32: {
		const size_t n = rec.view.nbytes / 4u;
		scratch.resize(rec.view.nbytes);
		float *dst = reinterpret_cast<float *>(scratch.data());
		for (size_t i = 0u; i < n; i++) {
			float v = read_scalar_f32(rec.primary.data, rec.primary.dtype, i);
			if (rec.transform == TransformKind::NormAddOneF32)
				v = 1.0f + v;
			else if (rec.transform == TransformKind::NegExpF32)
				v = -std::exp(v);
			dst[i] = v;
		}
		*out_ptr = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}

	case TransformKind::StackedExperts: {
		if (rec.view.format == WeightFormat::AwqGptq || rec.view.bundle.n_planes > 1u) {
			set_err(err, "AwqGptq tensor '" + rec.view.name +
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
		*out_ptr = scratch.data();
		*out_nbytes = scratch.size();
		return 0;
	}
	}
	return -EINVAL;
}

int AwqGptqSafetensorsStore::materialize_recipe_bundle(
	const TensorRecipe &rec, std::vector<std::vector<uint8_t>> &plane_scratch,
	WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	switch (rec.transform) {
	case TransformKind::Direct:
		out = rec.view.bundle;
		if (out.n_planes == 0u)
			out = weight_bundle_from_tensor_view(rec.view);
		return 0;

	case TransformKind::AwqGptq:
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
		mv.data = plane_scratch[0].data();
		mv.nbytes = nbytes;
		mv.bundle = WeightBundle{};
		out = weight_bundle_from_tensor_view(mv);
		if (out.n_planes == 0u) {
			out.format = WeightFormat::GgmlBlock;
			out.ggml_type = mv.type;
			out.materialized = (mv.data != nullptr);
			out.n_planes = 1u;
			out.planes[0].data = mv.data;
			out.planes[0].nbytes = mv.nbytes;
			out.planes[0].dtype = PlaneDtype::RawBlock;
		}
		return 0;
	}

	case TransformKind::StackedExperts: {
		if (rec.expert_recipes.empty())
			return -EINVAL;
		const uint32_t np = rec.view.bundle.n_planes;
		if (np == 0u || np > kMaxWeightPlanes)
			return -EINVAL;
		const bool stacked_has_gidx = (rec.view.format == WeightFormat::AwqGptq) &&
		                              awq_gptq_has_g_idx(rec.view.bundle.format_flags);
		const uint32_t gp = stacked_has_gidx
		                            ? awq_gptq_g_idx_plane(rec.view.bundle.format_flags)
		                            : kMaxWeightPlanes;
		const uint32_t base_np = stacked_has_gidx ? (np - 1u) : np;

		plane_scratch.resize(np);
		for (uint32_t p = 0u; p < np; p++)
			plane_scratch[p].reserve(rec.view.bundle.planes[p].nbytes);

		std::vector<std::vector<uint8_t>> one_scratch;
		for (const TensorRecipe &er : rec.expert_recipes) {
			WeightBundle eb{};
			int rc = materialize_recipe_bundle(er, one_scratch, eb, err);
			if (rc != 0)
				return rc;
			if (eb.n_planes < base_np)
				return -EINVAL;
			for (uint32_t p = 0u; p < base_np; p++) {
				if (!eb.planes[p].data && eb.planes[p].nbytes > 0u)
					return -EINVAL;
				if (eb.planes[p].nbytes > 0u) {
					plane_scratch[p].insert(
						plane_scratch[p].end(), eb.planes[p].data,
						eb.planes[p].data + eb.planes[p].nbytes);
				}
			}
			if (stacked_has_gidx) {
				if (awq_gptq_has_g_idx(eb.format_flags)) {
					const uint32_t egp = awq_gptq_g_idx_plane(eb.format_flags);
					if (egp >= eb.n_planes || !eb.planes[egp].data)
						return -EINVAL;
					plane_scratch[gp].insert(
						plane_scratch[gp].end(), eb.planes[egp].data,
						eb.planes[egp].data + eb.planes[egp].nbytes);
				} else {
					/* Expert had sequential g_idx elided; synthesize sequential I32 [K] */
					const uint32_t K = static_cast<uint32_t>(rec.view.dims[0]);
					const uint32_t gs = rec.view.bundle.group_size;
					const size_t off = plane_scratch[gp].size();
					plane_scratch[gp].resize(off + static_cast<size_t>(K) * 4u);
					for (uint32_t k = 0u; k < K; k++) {
						const int32_t g = static_cast<int32_t>(k / gs);
						std::memcpy(plane_scratch[gp].data() + off +
						                    static_cast<size_t>(k) * 4u,
						            &g, sizeof(g));
					}
				}
			}
		}

		out = rec.view.bundle;
		out.materialized = true;
		for (uint32_t p = 0u; p < np; p++) {
			out.planes[p].data = plane_scratch[p].data();
			out.planes[p].nbytes = plane_scratch[p].size();
		}
		return 0;
	}
	}
	return -EINVAL;
}

int AwqGptqSafetensorsStore::materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
                                                const uint8_t **out_ptr, size_t *out_nbytes,
                                                std::string *err) const
{
	/* Fail fast before touching/reserving scratch for any multi-plane or AwqGptq tensor. */
	if (tv.format == WeightFormat::AwqGptq || tv.bundle.n_planes > 1u) {
		set_err(err, "AwqGptq tensor '" + tv.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	if (!out_ptr || !out_nbytes)
		return -EINVAL;
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in AwqGptqSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.view.format == WeightFormat::AwqGptq || rec.view.bundle.n_planes > 1u) {
		set_err(err, "AwqGptq tensor '" + rec.view.name +
		                     "' requires materialize_bundle() (no 1D repacking)");
		return -ENOTSUP;
	}
	return materialize_recipe(rec, scratch, out_ptr, out_nbytes, err);
}

int AwqGptqSafetensorsStore::materialize_bundle(const TensorView &tv,
                                                std::vector<std::vector<uint8_t>> &plane_scratch,
                                                WeightBundle &out, std::string *err) const
{
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in AwqGptqSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::AwqGptq ||
	    rec.transform == TransformKind::StackedExperts) {
		return materialize_recipe_bundle(rec, plane_scratch, out, err);
	}
	return ModelStore::materialize_bundle(rec.view, plane_scratch, out, err);
}

int AwqGptqSafetensorsStore::materialize_expert_slice(
	const TensorView &tv, uint32_t expert_id, std::vector<std::vector<uint8_t>> &plane_scratch,
	WeightBundle &out, std::string *err) const
{
	plane_scratch.clear();
	out = WeightBundle{};
	auto it = recipe_index_.find(tv.name);
	if (it == recipe_index_.end()) {
		set_err(err, "tensor not found in AwqGptqSafetensorsStore: " + tv.name);
		return -ENOENT;
	}
	const TensorRecipe &rec = recipes_[it->second];
	if (rec.transform == TransformKind::StackedExperts) {
		if (expert_id >= rec.expert_recipes.size()) {
			set_err(err,
			        "expert_id out of range in AwqGptqSafetensorsStore: " + tv.name);
			return -EINVAL;
		}
		const uint32_t np = rec.view.bundle.n_planes;
		if (np == 0u || np > kMaxWeightPlanes)
			return -EINVAL;
		const bool stacked_has_gidx = (rec.view.format == WeightFormat::AwqGptq) &&
		                              awq_gptq_has_g_idx(rec.view.bundle.format_flags);
		const uint32_t gp = stacked_has_gidx
		                            ? awq_gptq_g_idx_plane(rec.view.bundle.format_flags)
		                            : kMaxWeightPlanes;
		const uint32_t base_np = stacked_has_gidx ? (np - 1u) : np;

		WeightBundle eb{};
		int rc = materialize_recipe_bundle(rec.expert_recipes[expert_id], plane_scratch, eb,
		                                   err);
		if (rc != 0)
			return rc;
		if (eb.n_planes < base_np)
			return -EINVAL;

		out = rec.view.bundle;
		out.materialized = true;
		for (uint32_t p = 0u; p < base_np; p++) {
			if (!eb.planes[p].data && eb.planes[p].nbytes > 0u)
				return -EINVAL;
			out.planes[p].data = eb.planes[p].data;
			out.planes[p].nbytes = eb.planes[p].nbytes;
		}
		if (stacked_has_gidx) {
			if (awq_gptq_has_g_idx(eb.format_flags)) {
				const uint32_t egp = awq_gptq_g_idx_plane(eb.format_flags);
				if (egp >= eb.n_planes || !eb.planes[egp].data)
					return -EINVAL;
				out.planes[gp].data = eb.planes[egp].data;
				out.planes[gp].nbytes = eb.planes[egp].nbytes;
			} else {
				const uint32_t K = static_cast<uint32_t>(rec.view.dims[0]);
				const uint32_t gs = rec.view.bundle.group_size;
				if (plane_scratch.size() <= gp)
					plane_scratch.resize(gp + 1u);
				plane_scratch[gp].resize(static_cast<size_t>(K) * 4u);
				for (uint32_t k = 0u; k < K; k++) {
					const int32_t g = static_cast<int32_t>(k / gs);
					std::memcpy(plane_scratch[gp].data() +
					                    static_cast<size_t>(k) * 4u,
					            &g, sizeof(g));
				}
				out.planes[gp].data = plane_scratch[gp].data();
				out.planes[gp].nbytes = plane_scratch[gp].size();
			}
		}
		return 0;
	}
	return ModelStore::materialize_expert_slice(rec.view, expert_id, plane_scratch, out, err);
}

} /* namespace cinder */
