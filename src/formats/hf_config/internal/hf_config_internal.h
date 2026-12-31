/*
 * Cinder: formats/hf_config/internal/hf_config_internal.h
 *
 * Private shared helpers and internal decomposition declarations for
 * src/formats/hf_config/. Never include outside src/formats/hf_config/.
 */
#ifndef CINDER_FORMATS_HF_CONFIG_INTERNAL_H
#define CINDER_FORMATS_HF_CONFIG_INTERNAL_H

#include "base/json.h"
#include "core/model_config.h"
#include "core/vision_config.h"
#include "formats/hf_config.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace cinder::hf_detail
{

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline bool ends_with(const std::string &s, const std::string &suf)
{
	return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

inline bool starts_with(const std::string &s, const std::string &pre)
{
	return s.size() >= pre.size() && s.compare(0, pre.size(), pre) == 0;
}

inline const JsonValue *pick_text_config(const JsonValue &root)
{
	if (const JsonValue *tc = root.find("text_config"); tc && tc->is_object())
		return tc;
	if (const JsonValue *th = root.find("thinker_config"); th && th->is_object()) {
		if (const JsonValue *tc = th->find("text_config"); tc && tc->is_object())
			return tc;
		return th;
	}
	return &root;
}

inline const JsonValue *find_val_any(const JsonValue *tc, const JsonValue *rt, const char *key)
{
	if (tc) {
		if (const JsonValue *v = tc->find(key); v && !v->is_null())
			return v;
	}
	if (rt && rt != tc) {
		if (const JsonValue *v = rt->find(key); v && !v->is_null())
			return v;
	}
	return nullptr;
}

inline bool get_u32_any(const JsonValue *a, const JsonValue *b, const char *key, uint32_t &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0 &&
			    x <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_number()) {
			int64_t x = v->as_int(-1);
			if (x >= 0 &&
			    x <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
				out = static_cast<uint32_t>(x);
				return true;
			}
		}
	}
	return false;
}

inline bool get_f32_any(const JsonValue *a, const JsonValue *b, const char *key, float &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_number()) {
			out = static_cast<float>(v->as_double(0.0));
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_number()) {
			out = static_cast<float>(v->as_double(0.0));
			return true;
		}
	}
	return false;
}

inline bool get_bool_any(const JsonValue *a, const JsonValue *b, const char *key, bool &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_bool()) {
			out = v->as_bool(false);
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_bool()) {
			out = v->as_bool(false);
			return true;
		}
	}
	return false;
}

inline bool get_str_any(const JsonValue *a, const JsonValue *b, const char *key, std::string &out)
{
	if (a) {
		if (const JsonValue *v = a->find(key); v && v->is_string()) {
			out = v->as_string();
			return true;
		}
	}
	if (b && b != a) {
		if (const JsonValue *v = b->find(key); v && v->is_string()) {
			out = v->as_string();
			return true;
		}
	}
	return false;
}

inline bool json_i32_any(const JsonValue *a, const JsonValue *b, const char *key, int32_t &out)
{
	for (const JsonValue *o : {a, b}) {
		if (!o)
			continue;
		if (const JsonValue *v = o->find(key); v && v->is_number()) {
			const int64_t x = v->as_int(-1);
			if (x >= 0 && x <= std::numeric_limits<int32_t>::max()) {
				out = static_cast<int32_t>(x);
				return true;
			}
		}
	}
	return false;
}

/* Layer index of a canonical `blk.<n>.` name; false for other names. */
inline bool canonical_layer(const std::string &canon, uint32_t &layer)
{
	if (!starts_with(canon, "blk."))
		return false;
	uint64_t v = 0u;
	size_t i = 4u;
	for (; i < canon.size() && canon[i] >= '0' && canon[i] <= '9'; i++) {
		v = v * 10u + static_cast<uint64_t>(canon[i] - '0');
		if (v > std::numeric_limits<uint32_t>::max())
			return false;
	}
	if (i == 4u || i >= canon.size() || canon[i] != '.')
		return false;
	layer = static_cast<uint32_t>(v);
	return true;
}

inline std::string ascii_lower(std::string s)
{
	for (char &c : s) {
		if (c >= 'A' && c <= 'Z')
			c = static_cast<char>(c - 'A' + 'a');
	}
	return s;
}

inline std::string json_str(const JsonValue *o, const char *key)
{
	if (o) {
		if (const JsonValue *v = o->find(key); v && v->is_string())
			return v->as_string();
	}
	return std::string();
}

inline bool json_f32x3(const JsonValue *o, const char *key, float out[3])
{
	const JsonValue *v = o ? o->find(key) : nullptr;
	if (!v || !v->is_array() || v->as_array().size() != 3u)
		return false;
	float tmp[3];
	for (size_t i = 0u; i < 3u; i++) {
		const JsonValue &e = v->as_array()[i];
		if (!e.is_number())
			return false;
		tmp[i] = static_cast<float>(e.as_double(0.0));
	}
	for (size_t i = 0u; i < 3u; i++)
		out[i] = tmp[i];
	return true;
}

bool map_layer_hybrid(const std::string &sub, const std::string &pfx, uint32_t layer,
                      const ModelConfig &cfg, std::string &out_canon, int32_t *out_expert_idx,
                      std::string *out_expert_kind, uint32_t *out_expert_layer);

bool map_layer_moe(const std::string &sub, const std::string &pfx, uint32_t layer,
                   const ModelConfig &cfg, std::string &out_canon, int32_t *out_expert_idx,
                   std::string *out_expert_kind, uint32_t *out_expert_layer);

int parse_special_arch_config(const JsonValue &config_json, const JsonValue *tc,
                              const JsonValue *rt, const std::string &mtype, ModelConfig &out_cfg,
                              bool &out_handled, std::string *err);

int detect_model_arch(const JsonValue *tc, const JsonValue *rt, const std::string &mtype,
                      ModelConfig &out_cfg, std::string *err);

int parse_hybrid_and_ple_config(const JsonValue *tc, const JsonValue *rt, const std::string &mtype,
                                ModelConfig &out_cfg, std::string *err);

int parse_swa_and_arch_variants(const JsonValue *tc, const JsonValue *rt, const std::string &mtype,
                                ModelConfig &out_cfg, std::string *err);

int parse_audio_vlm_config(const JsonValue *rt, ModelConfig &out_cfg, std::string *err);

int parse_gemma4_gemma3n_config(const JsonValue *tc, const JsonValue *rt, float &partial_rotary,
                                bool &has_partial_rotary, bool has_explicit_rope_theta,
                                ModelConfig &out_cfg, std::string *err);

int parse_rope_scaling_config(const JsonValue *tc, const JsonValue *rt, float partial_rotary,
                              ModelConfig &out_cfg, std::string *err);

} /* namespace cinder::hf_detail */

#endif /* CINDER_FORMATS_HF_CONFIG_INTERNAL_H */
