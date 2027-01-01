/*
 * Cinder: formats/dflash2/dflash2_config.cpp
 *
 * DFlash2DraftModel config.json parser and own-table safetensors probe.
 */

#include "formats/dflash2/internal/dflash2_internal.h"
#include "formats/dflash2_model.h"
#include "formats/hf_config.h"
#include "formats/weight_materializer.h"

#include <cerrno>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <sys/stat.h>

namespace cinder
{
using namespace cinder::dflash2_detail;
namespace
{

bool get_u32_multi(const JsonValue *primary, const JsonValue *secondary, const JsonValue *tertiary,
                   const char *key, uint32_t &out, bool &found)
{
	const JsonValue *cands[3] = {primary, secondary, tertiary};
	for (const JsonValue *c : cands) {
		if (!c || !c->is_object())
			continue;
		const JsonValue *v = c->find(key);
		if (!v || v->is_null())
			continue;
		found = true;
		if (!v->is_int())
			return false;
		const int64_t x = v->as_int(-1);
		if (x < 0 || x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
			return false;
		out = static_cast<uint32_t>(x);
		return true;
	}
	found = false;
	return true;
}

bool get_f32_multi(const JsonValue *primary, const JsonValue *secondary, const char *key,
                   float &out, bool &found)
{
	const JsonValue *cands[2] = {primary, secondary};
	for (const JsonValue *c : cands) {
		if (!c || !c->is_object())
			continue;
		const JsonValue *v = c->find(key);
		if (!v || v->is_null())
			continue;
		found = true;
		if (!v->is_number())
			return false;
		out = static_cast<float>(v->as_double(0.0));
		return std::isfinite(out);
	}
	found = false;
	return true;
}

} /* namespace */

int parse_dflash2_config_json(const JsonValue &root, DFlash2Config &out, std::string *err)
{
	out = DFlash2Config{};
	if (!root.is_object()) {
		set_err(err, "DFlash2 config.json root must be a JSON object");
		return -EINVAL;
	}

	if (const JsonValue *arch = root.find("architectures"); arch && !arch->is_null()) {
		if (!arch->is_array() || arch->as_array().empty()) {
			set_err(err, "DFlash2 config.json architectures must be a non-empty array");
			return -EINVAL;
		}
		bool ok_arch = false;
		for (const JsonValue &el : arch->as_array()) {
			if (!el.is_string()) {
				set_err(err, "DFlash2 architectures entries must be strings");
				return -EINVAL;
			}
			if (el.as_string() == "DFlash2DraftModel")
				ok_arch = true;
		}
		if (!ok_arch) {
			set_err(err, "unsupported architectures for DFlash2 loader (expected "
			             "DFlash2DraftModel)");
			return -ENOTSUP;
		}
	}

	const JsonValue *tc = root.find("text_config");
	if (tc && !tc->is_object()) {
		set_err(err, "DFlash2 text_config must be an object");
		return -EINVAL;
	}
	const JsonValue *dc = root.find("dflash_config");
	if (dc && !dc->is_object()) {
		set_err(err, "DFlash2 dflash_config must be an object");
		return -EINVAL;
	}
	if (!dc && tc) {
		if (const JsonValue *tdc = tc->find("dflash_config"); tdc && tdc->is_object())
			dc = tdc;
	}

	bool found = false;
	if (!get_u32_multi(tc, &root, nullptr, "hidden_size", out.hidden_size, found) || !found ||
	    out.hidden_size == 0u) {
		set_err(err, "DFlash2 config missing or invalid hidden_size");
		return -EINVAL;
	}
	if (!get_u32_multi(tc, &root, nullptr, "intermediate_size", out.intermediate_size, found) ||
	    !found || out.intermediate_size == 0u) {
		set_err(err, "DFlash2 config missing or invalid intermediate_size");
		return -EINVAL;
	}
	if (!get_u32_multi(tc, &root, nullptr, "num_hidden_layers", out.num_hidden_layers, found) ||
	    !found || out.num_hidden_layers == 0u || out.num_hidden_layers > kMaxDFlash2Layers) {
		set_err(err, "DFlash2 config missing or invalid num_hidden_layers");
		return -EINVAL;
	}
	if (!get_u32_multi(tc, &root, nullptr, "num_attention_heads", out.num_attn_heads, found) ||
	    !found || out.num_attn_heads == 0u) {
		set_err(err, "DFlash2 config missing or invalid num_attention_heads");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, nullptr, "num_key_value_heads", out.num_kv_heads, found)) {
		set_err(err, "DFlash2 config invalid num_key_value_heads");
		return -EINVAL;
	}
	if (!found)
		out.num_kv_heads = out.num_attn_heads;
	if (out.num_kv_heads == 0u || (out.num_attn_heads % out.num_kv_heads) != 0u) {
		set_err(err, "DFlash2 num_key_value_heads must divide num_attention_heads");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, nullptr, "head_dim", out.head_dim, found)) {
		set_err(err, "DFlash2 config invalid head_dim");
		return -EINVAL;
	}
	if (!found) {
		if ((out.hidden_size % out.num_attn_heads) != 0u) {
			set_err(err,
			        "DFlash2 hidden_size must be divisible by num_attention_heads");
			return -EINVAL;
		}
		out.head_dim = out.hidden_size / out.num_attn_heads;
	}
	if (out.head_dim == 0u || (out.head_dim % 2u) != 0u) {
		set_err(err, "DFlash2 head_dim must be positive and even");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, dc, "sliding_window", out.sliding_window, found) ||
	    out.sliding_window == 0u) {
		set_err(err, "DFlash2 config invalid sliding_window");
		return -EINVAL;
	}

	if (!get_u32_multi(dc, tc, &root, "block_size", out.block_size, found) ||
	    out.block_size < 2u) {
		set_err(err, "DFlash2 config invalid block_size (must be >= 2)");
		return -EINVAL;
	}

	/* dflash_config fields (with top-level / text_config fallback) */
	{
		const JsonValue *mt_val = dc ? dc->find("mask_token_id") : nullptr;
		if (!mt_val && tc)
			mt_val = tc->find("mask_token_id");
		if (!mt_val)
			mt_val = root.find("mask_token_id");
		if (!mt_val || !mt_val->is_int()) {
			set_err(err, "DFlash2 config missing or non-integer mask_token_id");
			return -EINVAL;
		}
		const int64_t mt = mt_val->as_int(-1);
		if (mt < 0 || mt > std::numeric_limits<int32_t>::max()) {
			set_err(err, "DFlash2 config invalid mask_token_id");
			return -EINVAL;
		}
		out.mask_token_id = static_cast<int32_t>(mt);
	}

	{
		const JsonValue *tl = dc ? dc->find("target_layer_ids") : nullptr;
		if (!tl && tc)
			tl = tc->find("target_layer_ids");
		if (!tl)
			tl = root.find("target_layer_ids");
		if (!tl || !tl->is_array() || tl->as_array().empty()) {
			set_err(err, "DFlash2 config missing or empty target_layer_ids");
			return -EINVAL;
		}
		std::set<uint32_t> seen_layers;
		for (const JsonValue &el : tl->as_array()) {
			if (!el.is_int()) {
				set_err(err, "DFlash2 target_layer_ids entries must be integers");
				return -EINVAL;
			}
			const int64_t lv = el.as_int(-1);
			if (lv < 0 ||
			    lv > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				set_err(err, "DFlash2 target_layer_ids entry out of range");
				return -EINVAL;
			}
			const uint32_t lid = static_cast<uint32_t>(lv);
			if (!seen_layers.insert(lid).second) {
				set_err(err,
				        "DFlash2 target_layer_ids contains duplicate layer ID");
				return -EINVAL;
			}
			out.target_layer_ids.push_back(lid);
		}
	}

	if (!get_u32_multi(dc, tc, &root, "conv_kernel_size", out.conv_kernel_size, found) ||
	    out.conv_kernel_size == 0u) {
		set_err(err, "DFlash2 config invalid conv_kernel_size");
		return -EINVAL;
	}

	bool conv_group_explicit = false;
	if (!get_u32_multi(dc, tc, &root, "conv_group_size", out.conv_group_size,
	                   conv_group_explicit) ||
	    out.conv_group_size == 0u) {
		set_err(err, "DFlash2 config invalid conv_group_size");
		return -EINVAL;
	}
	if (conv_group_explicit) {
		if ((out.hidden_size % out.conv_group_size) != 0u) {
			set_err(err, "DFlash2 conv_group_size must divide hidden_size");
			return -EINVAL;
		}
	} else if ((out.hidden_size % out.conv_group_size) != 0u) {
		out.conv_group_size = std::gcd(out.hidden_size, out.conv_group_size);
		if (out.conv_group_size == 0u)
			out.conv_group_size = out.hidden_size;
	}
	if (out.conv_kernel_size > out.block_size) {
		set_err(err, "DFlash2 conv_kernel_size must not exceed block_size");
		return -EINVAL;
	}

	if (!get_u32_multi(dc, tc, &root, "selector_rank", out.selector_rank, found)) {
		set_err(err, "DFlash2 config invalid selector_rank");
		return -EINVAL;
	}
	if (!get_u32_multi(dc, tc, &root, "selector_top_k", out.selector_top_k, found) ||
	    out.selector_top_k == 0u) {
		set_err(err, "DFlash2 config invalid selector_top_k");
		return -EINVAL;
	}

	/* Block attention mask: dflash_config.causal wins over the HF-style is_causal of text_config / the top level. */
	bool is_causal_explicit = false;
	{
		const JsonValue *cv = dc ? dc->find("causal") : nullptr;
		if (!cv || cv->is_null())
			cv = tc ? tc->find("is_causal") : nullptr;
		if (!cv || cv->is_null())
			cv = root.find("is_causal");
		if (cv && !cv->is_null()) {
			if (!cv->is_bool()) {
				set_err(err, "DFlash2 config causal / is_causal must be a boolean");
				return -EINVAL;
			}
			out.is_causal = cv->as_bool();
			is_causal_explicit = true;
		}
	}

	/*
	 * Upstream DFlash2 config knobs this runtime does not implement. Each one is accepted only at its neutral value
	 * (absent, null, or the identity of the transform) in dflash_config, text_config and the top level, so a
	 * checkpoint that relies on one is refused rather than silently drafted wrongly.
	 */
	bool has_sliding_layer_types = false;
	{
		const JsonValue *scopes[3] = {dc, tc, &root};
		auto unsupported = [&](const char *key, const char *neutral) {
			set_err(err, std::string("DFlash2 config ") + key +
			                     " is not supported by this runtime (only " + neutral +
			                     " is)");
			return -ENOTSUP;
		};
		auto is_num = [](const JsonValue *sc, const char *key, double neutral) {
			const JsonValue *v = sc->find(key);
			return !v || v->is_null() ||
			       (v->is_number() && std::fabs(v->as_double(0.0) - neutral) <= 1e-6);
		};
		auto is_bool_val = [](const JsonValue *sc, const char *key, bool neutral) {
			const JsonValue *v = sc->find(key);
			return !v || v->is_null() || (v->is_bool() && v->as_bool() == neutral);
		};
		auto is_str_val = [](const JsonValue *sc, const char *key, const char *neutral) {
			const JsonValue *v = sc->find(key);
			return !v || v->is_null() || (v->is_string() && v->as_string() == neutral);
		};
		for (const JsonValue *sc : scopes) {
			if (!sc || !sc->is_object())
				continue;
			if (!is_num(sc, "output_multiplier", 1.0))
				return unsupported("output_multiplier", "1.0");
			if (!is_num(sc, "final_logit_softcapping", 0.0))
				return unsupported("final_logit_softcapping", "null or 0");
			if (!is_bool_val(sc, "attention_sink_bias", false))
				return unsupported("attention_sink_bias", "false");
			if (!is_num(sc, "attention_value_scale", 1.0))
				return unsupported("attention_value_scale", "null or 1.0");
			if (!is_bool_val(sc, "use_gemma_norm", false))
				return unsupported("use_gemma_norm", "false");
			if (!is_bool_val(sc, "rope_is_neox_style", true))
				return unsupported("rope_is_neox_style", "true");
			if (!is_bool_val(sc, "is_neox_style", true))
				return unsupported("is_neox_style", "true");
			if (!is_num(sc, "partial_rotary_factor", 1.0))
				return unsupported("partial_rotary_factor", "1.0");
			if (!is_str_val(sc, "projector_type", "linear"))
				return unsupported("projector_type", "null or \"linear\"");
			for (const char *rk : {"rope_scaling", "rope_parameters"}) {
				const JsonValue *ro = sc->find(rk);
				if (!ro || ro->is_null())
					continue;
				if (!ro->is_object()) {
					set_err(err, std::string("DFlash2 config ") + rk +
					                     " must be an object");
					return -EINVAL;
				}
				if (!is_num(ro, "partial_rotary_factor", 1.0))
					return unsupported("partial_rotary_factor", "1.0");
				if (!is_str_val(ro, "rope_type", "default"))
					return unsupported("rope_type", "null or \"default\"");
				if (!is_str_val(ro, "type", "default"))
					return unsupported("rope_scaling.type",
					                   "null or \"default\"");
				if (!is_bool_val(ro, "use_fope", false))
					return unsupported("use_fope", "false");
				if (!is_num(ro, "rope_dim", static_cast<double>(out.head_dim)))
					return unsupported("rope_dim", "null or head_dim");
			}
			/* sliding_window == 0 (full attention) is refused above, so only sliding layers are valid. */
			if (const JsonValue *lt = sc->find("layer_types"); lt && !lt->is_null()) {
				if (!lt->is_array()) {
					set_err(err, "DFlash2 config layer_types must be an array");
					return -EINVAL;
				}
				if (lt->as_array().size() != out.num_hidden_layers)
					return unsupported("layer_types",
					                   "one sliding_attention entry per layer");
				for (const JsonValue &el : lt->as_array()) {
					if (!el.is_string() ||
					    el.as_string() != "sliding_attention")
						return unsupported(
							"layer_types",
							"sliding_attention for every layer");
				}
				has_sliding_layer_types = true;
			}
		}
	}
	/* Upstream sliding_attention layers default to causal when causal / is_causal is omitted. */
	if (!is_causal_explicit && has_sliding_layer_types)
		out.is_causal = true;

	if (!get_f32_multi(tc, &root, "rms_norm_eps", out.rms_eps, found) || out.rms_eps <= 0.0f) {
		set_err(err, "DFlash2 config invalid rms_norm_eps");
		return -EINVAL;
	}

	if (!get_f32_multi(tc, &root, "rope_theta", out.rope_theta, found)) {
		set_err(err, "DFlash2 config invalid rope_theta");
		return -EINVAL;
	}
	const JsonValue *rp = tc ? tc->find("rope_parameters") : nullptr;
	if (!rp || rp->is_null())
		rp = root.find("rope_parameters");
	if (rp && !rp->is_null()) {
		if (!rp->is_object()) {
			set_err(err, "DFlash2 config rope_parameters must be an object");
			return -EINVAL;
		}
		bool rp_found = false;
		if (!get_f32_multi(rp, nullptr, "rope_theta", out.rope_theta, rp_found)) {
			set_err(err, "DFlash2 config invalid rope_parameters.rope_theta");
			return -EINVAL;
		}
	}
	if (out.rope_theta <= 0.0f || !std::isfinite(out.rope_theta)) {
		set_err(err, "DFlash2 config rope_theta must be positive and finite");
		return -EINVAL;
	}

	if (!get_u32_multi(tc, &root, nullptr, "vocab_size", out.vocab_size, found) ||
	    (found && (out.vocab_size == 0u || out.vocab_size > kMaxDFlash2Vocab))) {
		set_err(err, "DFlash2 config invalid vocab_size");
		return -EINVAL;
	}
	if (!get_u32_multi(dc, tc, &root, "target_hidden_size", out.target_hidden_size, found) ||
	    (found && out.target_hidden_size == 0u)) {
		set_err(err, "DFlash2 config invalid target_hidden_size");
		return -EINVAL;
	}
	if (out.vocab_size != 0u && static_cast<uint64_t>(out.mask_token_id) >= out.vocab_size) {
		set_err(err, "DFlash2 config mask_token_id must be < vocab_size");
		return -EINVAL;
	}

	return 0;
}

int parse_dflash2_config(const std::string &dir, DFlash2Config &out, std::string *err)
{
	struct stat st{};
	if (stat(dir.c_str(), &st) != 0) {
		set_err(err, "cannot stat DFlash2 config path: " + dir);
		return -errno;
	}
	const std::string cfg_path = S_ISDIR(st.st_mode) ? hf_join_path(dir, "config.json") : dir;
	std::string raw;
	if (!hf_read_file_string(cfg_path, raw)) {
		set_err(err, "failed to read DFlash2 config file: " + cfg_path);
		return -ENOENT;
	}
	JsonValue json;
	int rc = json_parse(raw, json, err);
	if (rc != 0)
		return rc;
	return parse_dflash2_config_json(json, out, err);
}

void dflash2_probe_own_tables(const std::string &dir, bool &has_embed, bool &has_head)
{
	has_embed = false;
	has_head = false;
	SafetensorsHfArchive ar;
	if (ar.open_raw(dir) != 0)
		return;
	const auto &raw = ar.raw_tensors();
	has_embed = (find_safetensor_alias(raw, "embed_tokens.weight") != nullptr);
	has_head = (find_safetensor_alias(raw, "lm_head.weight") != nullptr);
}

} /* namespace cinder */
