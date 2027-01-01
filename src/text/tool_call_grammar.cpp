/*
 * Cinder Tier 1E-1: engine/tool_call_grammar.cpp
 *
 * Forced-call CFG grammar compilation for all 10 ToolCallFormat families:
 *   - Hermes JSON, Llama 3.x JSON, Inkling 2 JSON
 *   - Qwen XML, GLM XML, MiniMax XML (via generalized XmlParamStyle)
 *   - Kimi K2 JSON, Mistral (v3 JSON array + v11 [ARGS]), DeepSeek (V3 + V3.1)
 *   - Gemma (<start_function_call>call:NAME{k:<escape>v<escape>,...}<end_function_call>)
 */
#include "text/internal/tool_call_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cinder {

namespace {

using namespace tool_call_detail;

struct XmlParamStyle {
	std::string_view key_open;
	std::string_view key_close;
	std::string_view val_close;
	std::string_view val_term;
	std::string_view post_until;
};

constexpr XmlParamStyle kQwenXmlStyle{
	"<parameter=",
	">\n",
	"</parameter>",
	"\n</parameter>\n",
	"\n",
};

constexpr XmlParamStyle kGlmXmlStyle{
	"<arg_key>",
	"</arg_key>\n<arg_value>",
	"</arg_value>",
	"</arg_value>\n",
	"\n",
};

constexpr XmlParamStyle kMiniMaxXmlStyle{
	"<parameter name=\"",
	"\">",
	"</parameter>",
	"</parameter>\n",
	"\n",
};

int xml_consecutive_optional_check(size_t run, std::string *err)
{
	if (run > JsonSchemaCompiler::kMaxSchemaAlternatives) {
		set_err(err, "more than 256 consecutive optional parameters are not supported");
		return -ENOTSUP;
	}
	return 0;
}

bool xml_has_unsupported_key(const std::string &k, const JsonValue &v)
{
	if (k == "not" || k == "dependentSchemas" || k == "dependencies" ||
	    k == "unevaluatedItems" || k == "$dynamicRef" || k == "$recursiveRef")
		return true;
	if (k == "uniqueItems")
		return v.as_bool(false);
	if (k == "unevaluatedProperties")
		return v.is_object();
	return false;
}

bool has_string_assertions(const JsonValue &s)
{
	return s.find("pattern") || s.find("minLength") || s.find("maxLength");
}

int parse_xml_string_bounds(const JsonValue &s, int64_t &min_len, int64_t &max_len, std::string *err)
{
	min_len = 0;
	max_len = -1;
	if (const JsonValue *v = s.find("minLength")) {
		if (!v->is_number() || v->as_int(-1) < 0) {
			set_err(err, "'minLength' must be a non-negative integer");
			return -EINVAL;
		}
		min_len = v->as_int(0);
	}
	if (const JsonValue *v = s.find("maxLength")) {
		if (!v->is_number() || v->as_int(-1) < 0) {
			set_err(err, "'maxLength' must be a non-negative integer");
			return -EINVAL;
		}
		max_len = v->as_int(0);
	}
	if (max_len >= 0 && max_len < min_len) {
		set_err(err, "'maxLength' is smaller than 'minLength'");
		return -EINVAL;
	}
	if (min_len > 4096 || max_len > 4096) {
		set_err(err, "string length bound exceeds 4096");
		return -ENOTSUP;
	}
	return 0;
}

/* Raw (unescaped) string value with min..max code points, then the parameter terminator. */
int xml_bounded_string(GrammarBuilder &b, const JsonValue &s, std::string_view term,
		       GrammarBuilder::Seq &out, std::string *err)
{
	int64_t min_len = 0, max_len = -1;
	int rc = parse_xml_string_bounds(s, min_len, max_len, err);
	if (rc != 0)
		return rc;
	/* '<' is excluded so a bounded value can never contain the closing tag. */
	ByteSet ascii;
	ascii.set('\t');
	ascii.set('\n');
	ascii.set('\r');
	ascii.set_range(0x20, 0x7E);
	ascii.w['<' >> 6] &= ~(uint64_t{1} << ('<' & 63));
	ByteSet cont, l2, l3, l4;
	cont.set_range(0x80, 0xBF);
	l2.set_range(0xC2, 0xDF);
	l3.set_range(0xE0, 0xEF);
	l4.set_range(0xF0, 0xF4);
	const uint32_t unit = b.alt_rule({{b.chars(ascii)},
					  {b.chars(l2), b.chars(cont)},
					  {b.chars(l3), b.chars(cont), b.chars(cont)},
					  {b.chars(l4), b.chars(cont), b.chars(cont), b.chars(cont)}});
	const uint32_t umax = max_len < 0 ? kGrammarRepInf : static_cast<uint32_t>(max_len);
	out.push_back(GrammarBuilder::ref(
		b.repeat_rule({GrammarBuilder::ref(unit)}, {}, static_cast<uint32_t>(min_len), umax)));
	b.append_literal(out, term);
	return 0;
}

int xml_value_seq(GrammarBuilder &b, JsonSchemaCompiler &c, const JsonValue &schema,
		  const XmlParamStyle &style, GrammarBuilder::Seq &out, std::string *err)
{
	const JsonValue *s = nullptr;
	if (int rc = xml_resolve_schema(c, schema, s, err); rc != 0)
		return rc;
	auto free_text = [&]() {
		out.push_back(b.until(style.val_close));
		if (!style.post_until.empty())
			b.append_literal(out, style.post_until);
		return 0;
	};
	auto json_then_term = [&](const JsonValue &sub) {
		uint32_t r = 0u;
		int rc = c.compile(sub, r);
		if (rc != 0) {
			set_err(err, c.error());
			return rc;
		}
		out.push_back(GrammarBuilder::ref(r));
		b.append_literal(out, style.val_term);
		return 0;
	};
	if (!s->is_object()) {
		if (s->is_bool() && !s->as_bool()) {
			set_err(err, "schema 'false' can never be satisfied");
			return -EINVAL;
		}
		return free_text();
	}
	for (const std::string *k : s->ordered_keys()) {
		if (xml_has_unsupported_key(*k, *s->find(*k))) {
			set_err(err, "unsupported JSON schema keyword '" + *k + "'");
			return -ENOTSUP;
		}
	}
	if (s->find("enum") || s->find("const")) {
		if (s->find("if") && (s->find("then") || s->find("else"))) {
			set_err(err, "conditional 'if'/'then'/'else' on parameter is not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		std::vector<const JsonValue *> vals;
		if (const JsonValue *cv = s->find("const"))
			vals.push_back(cv);
		if (const JsonValue *en = s->find("enum")) {
			if (!en->is_array() || en->as_array().empty()) {
				set_err(err, "'enum' must be a non-empty array");
				return -EINVAL;
			}
			if (s->find("const")) {
				std::vector<const JsonValue *> inter;
				for (const JsonValue *v : vals)
					for (const JsonValue &ev : en->as_array())
						if (dumps_compact(*v) == dumps_compact(ev)) {
							inter.push_back(v);
							break;
						}
				vals = std::move(inter);
			} else {
				for (const JsonValue &v : en->as_array())
					vals.push_back(&v);
			}
		}
		std::vector<std::string> lits;
		for (const JsonValue *v : vals)
			lits.push_back(xml_literal(*v) + std::string(style.val_term));
		if (s->find("nullable") && s->find("nullable")->as_bool(false))
			lits.push_back("null" + std::string(style.val_term));
		if (lits.empty()) {
			set_err(err, "no 'enum'/'const' value matches the declared constraints");
			return -EINVAL;
		}
		out.push_back(GrammarBuilder::ref(b.literal_set_rule(std::move(lits))));
		return 0;
	}
	const std::vector<std::string> types = xml_schema_types(c, s);
	auto has = [&](const char *t) { return std::find(types.begin(), types.end(), t) != types.end(); };
	if (types.empty()) {
		if (has_string_assertions(*s) || (s->find("if") && (s->find("then") || s->find("else")))) {
			set_err(err, "untyped parameter assertions are not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		return free_text();
	}
	if (has("string")) {
		if (s->find("if") && (s->find("then") || s->find("else"))) {
			set_err(err, "conditional 'if'/'then'/'else' on string parameter is not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		const JsonValue *t = s->find("type");
		if (t && t->is_string() && t->as_string() == "string" && !s->find("anyOf") && !s->find("oneOf")) {
			if (const JsonValue *pat = s->find("pattern")) {
				if (!pat->is_string()) {
					set_err(err, "'pattern' must be a string");
					return -EINVAL;
				}
				int64_t min_len = 0, max_len = -1;
				int rc = parse_xml_string_bounds(*s, min_len, max_len, err);
				if (rc != 0)
					return rc;
				RegexCompileOptions ropts;
				ropts.json_string      = false;
				ropts.anchored         = false;
				ropts.min_length       = min_len;
				ropts.max_length       = max_len;
				ropts.forbid_substring = std::string(style.val_close);
				uint32_t rule = 0u;
				rc = compile_regex_rule(b, pat->as_string(), ropts, rule, err);
				if (rc != 0)
					return rc;
				out.push_back(GrammarBuilder::ref(rule));
				b.append_literal(out, style.val_term);
				return 0;
			}
			if (s->find("minLength") || s->find("maxLength"))
				return xml_bounded_string(b, *s, style.val_term, out, err);
			return free_text();
		}
		bool asserted = has_string_assertions(*s);
		for (const char *k : {"anyOf", "oneOf"}) {
			if (const JsonValue *alts = s->find(k); alts && alts->is_array()) {
				for (const JsonValue &a : alts->as_array()) {
					const JsonValue *ra = c.resolve(a);
					if (!ra) {
						set_err(err, c.error().empty() ? "unresolvable $ref in tool parameters" : c.error());
						return -EINVAL;
					}
					if (ra->is_object() && (ra->find("allOf") || ra->find("$ref"))) {
						bool bu = false;
						int rc = c.merge_all_of(*ra, ra, &bu);
						if (rc != 0 && !bu) {
							set_err(err, c.error());
							return rc;
						}
						if (bu)
							continue;
					}
					asserted = asserted || (ra && ra->is_object() && has_string_assertions(*ra));
				}
			}
		}
		if (asserted) {
			set_err(err, "string assertions inside a union are not supported for this model's tool-call format");
			return -ENOTSUP;
		}
		return free_text();
	}
	if (types.size() == 1u && types[0] == "boolean") {
		std::vector<std::string> lits;
		for (const char *lit : {"true", "false", "True", "False"})
			lits.push_back(std::string(lit) + std::string(style.val_term));
		out.push_back(GrammarBuilder::ref(b.literal_set_rule(std::move(lits))));
		return 0;
	}
	return json_then_term(*s);
}

int xml_params_rule(GrammarBuilder &b, const ToolFunction &fn, const XmlParamStyle &style,
		    int64_t &out_rule, std::string *err)
{
	JsonSchemaCompiler c(b, fn.parameters);
	const JsonValue *root = nullptr;
	if (int rc = xml_resolve_schema(c, fn.parameters, root, err); rc != 0)
		return rc;
	if (root->is_bool()) {
		if (!root->as_bool()) {
			set_err(err, "schema 'false' can never be satisfied");
			return -EINVAL;
		}
	} else if (!root->is_object()) {
		set_err(err, "tool parameters must be a JSON schema object");
		return -EINVAL;
	} else {
		if (const JsonValue *t = root->find("type")) {
			bool has_obj = false;
			if (t->is_string()) {
				has_obj = (t->as_string() == "object");
			} else if (t->is_array()) {
				for (const JsonValue &tv : t->as_array()) {
					if (!tv.is_string()) {
						set_err(err, "'type' array entries must be strings");
						return -EINVAL;
					}
					if (tv.as_string() == "object")
						has_obj = true;
				}
			} else {
				set_err(err, "'type' must be a string or array");
				return -EINVAL;
			}
			if (!has_obj) {
				set_err(err, "tool parameters schema must admit 'object'");
				return -EINVAL;
			}
		}
		for (const std::string *k : root->ordered_keys()) {
			const JsonValue &v = *root->find(*k);
			if (xml_has_unsupported_key(*k, v)) {
				set_err(err, "unsupported JSON schema keyword '" + *k + "'");
				return -ENOTSUP;
			}
			if (*k == "dependentRequired" || *k == "minProperties" || *k == "maxProperties" ||
			    *k == "patternProperties" || *k == "propertyNames" || *k == "anyOf" || *k == "oneOf" ||
			    (*k == "if" && (root->find("then") || root->find("else")))) {
				set_err(err, "root keyword '" + *k + "' is not supported for this model's tool-call format");
				return -ENOTSUP;
			}
		}
	}

	std::vector<std::string> required;
	if (root->is_object()) {
		if (const JsonValue *req = root->find("required")) {
			if (!req->is_array()) {
				set_err(err, "'required' must be an array");
				return -EINVAL;
			}
			for (const JsonValue &r : req->as_array()) {
				if (!r.is_string()) {
					set_err(err, "'required' entries must be strings");
					return -EINVAL;
				}
				if (std::find(required.begin(), required.end(), r.as_string()) == required.end())
					required.push_back(r.as_string());
			}
		}
	}
	const JsonValue *props = root->is_object() ? root->find("properties") : nullptr;
	if (props && !props->is_object()) {
		set_err(err, "'properties' must be an object");
		return -EINVAL;
	}
	if (!props || props->as_object().empty()) {
		if (!required.empty()) {
			set_err(err, "required property '" + required[0] + "' is not declared in 'properties'");
			return -ENOTSUP;
		}
		if (root->is_object()) {
			if (const JsonValue *ap = root->find("additionalProperties")) {
				if (ap->is_bool() && !ap->as_bool()) {
					out_rule = -1;
					return 0;
				}
				if (ap->is_object()) {
					set_err(err, "root 'additionalProperties' schema without 'properties' is not supported for this model's tool-call format");
					return -ENOTSUP;
				}
			}
		}
		ByteSet name;
		name.set_range('a', 'z');
		name.set_range('A', 'Z');
		name.set_range('0', '9');
		name.set('_');
		name.set('-');
		name.set('.');
		GrammarBuilder::Seq item = b.literal(style.key_open);
		item.push_back(b.rep(name, 1u, 64u));
		b.append_literal(item, style.key_close);
		item.push_back(b.until(style.val_close));
		if (!style.post_until.empty())
			b.append_literal(item, style.post_until);
		out_rule = b.repeat_rule(item, {}, 0u, kGrammarRepInf);
		return 0;
	}
	for (const std::string &r : required) {
		if (!props->find(r)) {
			set_err(err, "required property '" + r + "' is not declared in 'properties'");
			return -ENOTSUP;
		}
	}
	const auto keys = props->ordered_keys();
	size_t run = 0u;
	for (const std::string *k : keys) {
		run = std::find(required.begin(), required.end(), *k) != required.end() ? 0u : run + 1u;
		if (int rc = xml_consecutive_optional_check(run, err); rc != 0)
			return rc;
	}
	int64_t next = -1;
	for (size_t ii = keys.size(); ii-- > 0;) {
		const std::string &k = *keys[ii];
		GrammarBuilder::Seq s = b.literal(std::string(style.key_open) + k + std::string(style.key_close));
		int rc = xml_value_seq(b, c, *props->find(k), style, s, err);
		if (rc != 0)
			return rc;
		if (next >= 0)
			s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(next)));
		const uint32_t r = b.add_rule();
		b.add_alt(r, std::move(s));
		if (std::find(required.begin(), required.end(), k) == required.end()) {
			GrammarBuilder::Seq skip;
			if (next >= 0)
				skip.push_back(GrammarBuilder::ref(static_cast<uint32_t>(next)));
			b.add_alt(r, std::move(skip));
		}
		next = r;
	}
	out_rule = next;
	return 0;
}

/* ------------------------------------------------------------------------ */
/* Gemma <escape>-delimited object/value schema compiler                    */
/* ------------------------------------------------------------------------ */

constexpr std::string_view kGemmaEsc = "<escape>";

bool gemma_is_bare_key(std::string_view k)
{
	if (k.empty())
		return false;
	for (char ch : k) {
		const unsigned char uc = static_cast<unsigned char>(ch);
		if (!(std::isalnum(uc) || ch == '_' || ch == '-' || ch == '.'))
			return false;
	}
	return true;
}

std::string gemma_encode_string(std::string_view s)
{
	if (s.find(kGemmaEsc) == std::string_view::npos)
		return std::string(kGemmaEsc) + std::string(s) + std::string(kGemmaEsc);
	return dumps_compact(JsonValue(std::string(s)));
}

std::string gemma_encode_key(std::string_view k)
{
	return gemma_is_bare_key(k) ? std::string(k) : gemma_encode_string(k);
}

bool gemma_json_equal(const JsonValue &a, const JsonValue &b)
{
	if (a.is_number() && b.is_number())
		return a.as_double() == b.as_double();
	if (a.type() != b.type())
		return false;
	switch (a.type()) {
	case JsonValue::Type::Null:   return true;
	case JsonValue::Type::Bool:   return a.as_bool() == b.as_bool();
	case JsonValue::Type::String: return a.as_string() == b.as_string();
	case JsonValue::Type::Array: {
		const auto &aa = a.as_array(), &ba = b.as_array();
		if (aa.size() != ba.size())
			return false;
		for (size_t i = 0u; i < aa.size(); i++)
			if (!gemma_json_equal(aa[i], ba[i]))
				return false;
		return true;
	}
	case JsonValue::Type::Object: {
		const auto &ao = a.as_object(), &bo = b.as_object();
		if (ao.size() != bo.size())
			return false;
		for (const auto &kv : ao) {
			const JsonValue *bv = b.find(kv.first);
			if (!bv || !gemma_json_equal(kv.second, *bv))
				return false;
		}
		return true;
	}
	default:
		return false;
	}
}

std::string gemma_literal(const JsonValue &v)
{
	if (v.is_string())
		return gemma_encode_string(v.as_string());
	if (v.is_array()) {
		std::string out = "[";
		for (size_t i = 0u; i < v.as_array().size(); i++) {
			if (i > 0u)
				out += ",";
			out += gemma_literal(v.as_array()[i]);
		}
		return out + "]";
	}
	if (v.is_object()) {
		std::string out = "{";
		const auto keys = v.ordered_keys();
		for (size_t i = 0u; i < keys.size(); i++) {
			if (i > 0u)
				out += ",";
			out += gemma_encode_key(*keys[i]) + ":" + gemma_literal(*v.find(*keys[i]));
		}
		return out + "}";
	}
	return dumps_compact(v);
}

constexpr size_t kGemmaMaxCompileVisits = 4096u;

int gemma_value_rule(GrammarBuilder &b, JsonSchemaCompiler &c, const JsonValue &schema,
		     uint32_t &out_rule, std::string *err, uint32_t depth, size_t &visits);

uint32_t gemma_any_value_rule(GrammarBuilder &b, uint32_t depth = 0u)
{
	const uint32_t str_r = b.add_rule();
	{
		GrammarBuilder::Seq s = b.literal(kGemmaEsc);
		s.push_back(b.until(kGemmaEsc));
		b.add_alt(str_r, std::move(s));
	}
	const uint32_t num_r  = b.json_number_rule();
	const uint32_t bool_r = b.literal_set_rule({"true", "false"});
	const uint32_t null_r = b.literal_set_rule({"null"});
	if (depth >= 2u) {
		return b.alt_rule({{GrammarBuilder::ref(str_r)},
				   {GrammarBuilder::ref(num_r)},
				   {GrammarBuilder::ref(bool_r)},
				   {GrammarBuilder::ref(null_r)}});
	}
	const uint32_t val_r = b.add_rule();
	const uint32_t elem_r = gemma_any_value_rule(b, depth + 1u);
	/* Array */
	const uint32_t arr_items = b.repeat_rule({GrammarBuilder::ref(elem_r)}, b.literal(","), 0u, kGrammarRepInf);
	GrammarBuilder::Seq arr_s = b.literal("[");
	arr_s.push_back(GrammarBuilder::ref(arr_items));
	b.append_literal(arr_s, "]");
	/* Object */
	ByteSet key_cs;
	key_cs.set_range('a', 'z');
	key_cs.set_range('A', 'Z');
	key_cs.set_range('0', '9');
	key_cs.set('_');
	key_cs.set('-');
	GrammarBuilder::Seq kv;
	kv.push_back(b.rep(key_cs, 1u, 64u));
	b.append_literal(kv, ":");
	kv.push_back(GrammarBuilder::ref(elem_r));
	const uint32_t obj_items = b.repeat_rule(std::move(kv), b.literal(","), 0u, kGrammarRepInf);
	GrammarBuilder::Seq obj_s = b.literal("{");
	obj_s.push_back(GrammarBuilder::ref(obj_items));
	b.append_literal(obj_s, "}");

	b.add_alt(val_r, {GrammarBuilder::ref(str_r)});
	b.add_alt(val_r, {GrammarBuilder::ref(num_r)});
	b.add_alt(val_r, {GrammarBuilder::ref(bool_r)});
	b.add_alt(val_r, {GrammarBuilder::ref(null_r)});
	b.add_alt(val_r, std::move(arr_s));
	b.add_alt(val_r, std::move(obj_s));
	return val_r;
}

int gemma_object_rule(GrammarBuilder &b, JsonSchemaCompiler &c, const JsonValue &schema,
		      uint32_t &out_rule, std::string *err, uint32_t depth, size_t &visits)
{
	if (depth > 16u) {
		set_err(err, "Gemma tool schema nesting exceeds depth limit");
		return -ENOTSUP;
	}
	if (++visits > kGemmaMaxCompileVisits || b.over_budget()) {
		set_err(err, "Gemma tool schema exceeded grammar compilation budget");
		return -ENOTSUP;
	}
	const JsonValue *root = nullptr;
	if (int rc = xml_resolve_schema(c, schema, root, err); rc != 0)
		return rc;
	if (root->is_object()) {
		for (const std::string *k : root->ordered_keys()) {
			const JsonValue &v = *root->find(*k);
			if (xml_has_unsupported_key(*k, v)) {
				set_err(err, "unsupported JSON schema keyword '" + *k + "'");
				return -ENOTSUP;
			}
			if (*k == "dependentRequired" || *k == "minProperties" || *k == "maxProperties" ||
			    *k == "patternProperties" || *k == "propertyNames" || *k == "anyOf" || *k == "oneOf" ||
			    *k == "if") {
				set_err(err, "object keyword '" + *k + "' is not supported in Gemma tool schemas");
				return -ENOTSUP;
			}
		}
	}
	std::vector<std::string> required;
	if (root->is_object()) {
		if (const JsonValue *req = root->find("required"); req && req->is_array()) {
			for (const JsonValue &r : req->as_array()) {
				if (r.is_string() &&
				    std::find(required.begin(), required.end(), r.as_string()) == required.end())
					required.push_back(r.as_string());
			}
		}
	}
	const JsonValue *props = root->is_object() ? root->find("properties") : nullptr;
	if (!props || !props->is_object() || props->as_object().empty()) {
		if (!required.empty()) {
			set_err(err, "required property '" + required[0] + "' is not declared in 'properties'");
			return -ENOTSUP;
		}
		if (root->is_object()) {
			if (const JsonValue *ap = root->find("additionalProperties"); ap && ap->is_bool() && !ap->as_bool()) {
				out_rule = b.literal_set_rule({"{}"});
				return 0;
			}
		}
		ByteSet key_cs;
		key_cs.set_range('a', 'z');
		key_cs.set_range('A', 'Z');
		key_cs.set_range('0', '9');
		key_cs.set('_');
		key_cs.set('-');
		const uint32_t any_v = gemma_any_value_rule(b, 0u);
		GrammarBuilder::Seq kv;
		kv.push_back(b.rep(key_cs, 1u, 64u));
		b.append_literal(kv, ":");
		kv.push_back(GrammarBuilder::ref(any_v));
		const uint32_t items = b.repeat_rule(std::move(kv), b.literal(","), 0u, kGrammarRepInf);
		GrammarBuilder::Seq obj = b.literal("{");
		obj.push_back(GrammarBuilder::ref(items));
		b.append_literal(obj, "}");
		out_rule = b.add_rule();
		b.add_alt(out_rule, std::move(obj));
		return 0;
	}

	for (const std::string &r : required) {
		if (!props->find(r)) {
			set_err(err, "required property '" + r + "' is not declared in 'properties'");
			return -ENOTSUP;
		}
	}
	const auto keys = props->ordered_keys();
	std::vector<uint32_t> val_rules;
	std::vector<bool>     is_req;
	val_rules.reserve(keys.size());
	is_req.reserve(keys.size());
	size_t opt_run = 0u;
	for (const std::string *k : keys) {
		const bool req_k = std::find(required.begin(), required.end(), *k) != required.end();
		opt_run = req_k ? 0u : opt_run + 1u;
		if (int rc = xml_consecutive_optional_check(opt_run, err); rc != 0)
			return rc;
		uint32_t vr = 0u;
		int rc = gemma_value_rule(b, c, *props->find(*k), vr, err, depth + 1u, visits);
		if (rc != 0)
			return rc;
		val_rules.push_back(vr);
		is_req.push_back(req_k);
	}

	/* Build comma-separated property sequence handling required & optional properties cleanly. */
	const uint32_t tail_empty = b.add_rule();
	b.add_alt(tail_empty, {});

	uint32_t next_after_present = tail_empty; /* comma needed before next property */
	uint32_t next_from_empty    = tail_empty; /* no comma yet */

	for (size_t ii = keys.size(); ii-- > 0u;) {
		const std::string enc_k = gemma_encode_key(*keys[ii]);
		const uint32_t    vr    = val_rules[ii];

		const uint32_t r_after = b.add_rule();
		const uint32_t r_empty = b.add_rule();

		/* Present branch: with leading ',' for r_after, without for r_empty. */
		GrammarBuilder::Seq s_after = b.literal("," + enc_k + ":");
		s_after.push_back(GrammarBuilder::ref(vr));
		s_after.push_back(GrammarBuilder::ref(next_after_present));
		b.add_alt(r_after, std::move(s_after));

		GrammarBuilder::Seq s_empty = b.literal(enc_k + ":");
		s_empty.push_back(GrammarBuilder::ref(vr));
		s_empty.push_back(GrammarBuilder::ref(next_after_present));
		b.add_alt(r_empty, std::move(s_empty));

		if (!is_req[ii]) {
			b.add_alt(r_after, {GrammarBuilder::ref(next_after_present)});
			b.add_alt(r_empty, {GrammarBuilder::ref(next_from_empty)});
		}
		next_after_present = r_after;
		next_from_empty    = r_empty;
	}
	GrammarBuilder::Seq obj = b.literal("{");
	obj.push_back(GrammarBuilder::ref(next_from_empty));
	b.append_literal(obj, "}");
	out_rule = b.add_rule();
	b.add_alt(out_rule, std::move(obj));
	return 0;
}

int gemma_value_rule(GrammarBuilder &b, JsonSchemaCompiler &c, const JsonValue &schema,
		     uint32_t &out_rule, std::string *err, uint32_t depth, size_t &visits)
{
	if (depth > 32u) {
		set_err(err, "Gemma schema nesting depth exceeded");
		return -ENOTSUP;
	}
	if (++visits > kGemmaMaxCompileVisits || b.over_budget()) {
		set_err(err, "Gemma tool schema exceeded grammar compilation budget");
		return -ENOTSUP;
	}
	const JsonValue *s = nullptr;
	if (int rc = xml_resolve_schema(c, schema, s, err); rc != 0)
		return rc;
	if (!s->is_object()) {
		if (s->is_bool() && !s->as_bool()) {
			set_err(err, "schema 'false' can never be satisfied");
			return -EINVAL;
		}
		out_rule = gemma_any_value_rule(b, 0u);
		return 0;
	}
	for (const std::string *k : s->ordered_keys()) {
		const JsonValue &v = *s->find(*k);
		if (xml_has_unsupported_key(*k, v) || *k == "if") {
			set_err(err, "unsupported JSON schema keyword '" + *k + "' in Gemma tool schemas");
			return -ENOTSUP;
		}
	}
	if (s->find("enum") || s->find("const")) {
		std::vector<const JsonValue *> vals;
		const JsonValue *cv = s->find("const");
		const JsonValue *en = s->find("enum");
		if (en && !en->is_array()) {
			set_err(err, "'enum' must be an array");
			return -EINVAL;
		}
		if (cv && en) {
			for (const JsonValue &v : en->as_array()) {
				if (gemma_json_equal(*cv, v)) {
					vals.push_back(cv);
					break;
				}
			}
		} else if (cv) {
			vals.push_back(cv);
		} else if (en) {
			for (const JsonValue &v : en->as_array())
				vals.push_back(&v);
		}
		std::vector<std::string> lits;
		for (const JsonValue *v : vals)
			lits.push_back(gemma_literal(*v));
		if (s->find("nullable") && s->find("nullable")->as_bool(false))
			lits.push_back("null");
		if (lits.empty()) {
			set_err(err, "empty enum/const constraint in Gemma tool schema");
			return -EINVAL;
		}
		out_rule = b.literal_set_rule(std::move(lits));
		return 0;
	}
	if (s->find("anyOf") && s->find("oneOf")) {
		set_err(err, "combining 'anyOf' and 'oneOf' is not supported in Gemma tool schemas");
		return -ENOTSUP;
	}
	if (const JsonValue *u = s->find("anyOf") ? s->find("anyOf") : s->find("oneOf")) {
		auto is_annotation_key = [](std::string_view k) {
			return k == "anyOf" || k == "oneOf" || k == "nullable" || k == "title" ||
			       k == "description" || k == "default" || k == "examples" || k == "$comment" ||
			       k == "$defs" || k == "definitions" || k == "$schema" || k == "$id" ||
			       k == "readOnly" || k == "writeOnly" || k == "deprecated" || k == "format";
		};
		for (const std::string *k : s->ordered_keys()) {
			if (!is_annotation_key(*k)) {
				set_err(err, "sibling keyword '" + *k + "' alongside 'anyOf'/'oneOf' is not supported in Gemma tool schemas");
				return -ENOTSUP;
			}
		}
		if (!u->is_array() || u->as_array().empty()) {
			set_err(err, "anyOf/oneOf must be a non-empty array");
			return -EINVAL;
		}
		if (u->as_array().size() > 256u) {
			set_err(err, "anyOf/oneOf exceeds 256 branches");
			return -ENOTSUP;
		}
		std::vector<GrammarBuilder::Seq> ualts;
		for (const JsonValue &br : u->as_array()) {
			uint32_t br_r = 0u;
			int rc = gemma_value_rule(b, c, br, br_r, err, depth + 1u, visits);
			if (rc != 0)
				return rc;
			ualts.push_back({GrammarBuilder::ref(br_r)});
		}
		if (s->find("nullable") && s->find("nullable")->as_bool(false))
			ualts.push_back(b.literal("null"));
		out_rule = b.alt_rule(std::move(ualts));
		return 0;
	}

	const std::vector<std::string> types = xml_schema_types(c, s);
	if (types.empty()) {
		out_rule = gemma_any_value_rule(b, 0u);
		return 0;
	}
	std::vector<GrammarBuilder::Seq> alts;
	for (const std::string &t : types) {
		if (t == "string") {
			GrammarBuilder::Seq seq = b.literal(kGemmaEsc);
			if (const JsonValue *pat = s->find("pattern"); pat && pat->is_string()) {
				int64_t min_len = 0, max_len = -1;
				int rc = parse_xml_string_bounds(*s, min_len, max_len, err);
				if (rc != 0)
					return rc;
				RegexCompileOptions ropts;
				ropts.json_string      = false;
				ropts.anchored         = false;
				ropts.min_length       = min_len;
				ropts.max_length       = max_len;
				ropts.forbid_substring = std::string(kGemmaEsc);
				uint32_t rr = 0u;
				rc = compile_regex_rule(b, pat->as_string(), ropts, rr, err);
				if (rc != 0)
					return rc;
				seq.push_back(GrammarBuilder::ref(rr));
				b.append_literal(seq, kGemmaEsc);
			} else if (s->find("minLength") || s->find("maxLength")) {
				int rc = xml_bounded_string(b, *s, kGemmaEsc, seq, err);
				if (rc != 0)
					return rc;
			} else {
				seq.push_back(b.until(kGemmaEsc));
			}
			alts.push_back(std::move(seq));
		} else if (t == "integer" || t == "number" || t == "boolean" || t == "null") {
			JsonValue sub = *s;
			sub["type"]   = t;
			uint32_t r    = 0u;
			int rc        = c.compile(sub, r);
			if (rc != 0) {
				set_err(err, c.error());
				return rc;
			}
			alts.push_back({GrammarBuilder::ref(r)});
		} else if (t == "object") {
			uint32_t r = 0u;
			int rc     = gemma_object_rule(b, c, *s, r, err, depth + 1u, visits);
			if (rc != 0)
				return rc;
			alts.push_back({GrammarBuilder::ref(r)});
		} else if (t == "array") {
			uint32_t item_r = gemma_any_value_rule(b, 0u);
			if (const JsonValue *it = s->find("items")) {
				int rc = gemma_value_rule(b, c, *it, item_r, err, depth + 1u, visits);
				if (rc != 0)
					return rc;
			}
			uint32_t min_it = 0u, max_it = kGrammarRepInf;
			auto parse_item_bound = [&](const char *k, uint32_t &dst) -> int {
				const JsonValue *bv = s->find(k);
				if (!bv)
					return 0;
				if (!bv->is_number()) {
					set_err(err, std::string("'") + k + "' must be a non-negative integer");
					return -EINVAL;
				}
				const double d = bv->as_double();
				if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d || d > 4096.0) {
					set_err(err, std::string("'") + k + "' must be an integer in [0, 4096]");
					return -EINVAL;
				}
				dst = static_cast<uint32_t>(d);
				return 0;
			};
			if (int rc = parse_item_bound("minItems", min_it); rc != 0)
				return rc;
			if (int rc = parse_item_bound("maxItems", max_it); rc != 0)
				return rc;
			if (max_it != kGrammarRepInf && max_it < min_it) {
				set_err(err, "'maxItems' must be >= 'minItems'");
				return -EINVAL;
			}
			const uint32_t body = b.repeat_rule({GrammarBuilder::ref(item_r)}, b.literal(","), min_it, max_it);
			GrammarBuilder::Seq seq = b.literal("[");
			seq.push_back(GrammarBuilder::ref(body));
			b.append_literal(seq, "]");
			alts.push_back(std::move(seq));
		}
	}
	if (alts.empty()) {
		out_rule = gemma_any_value_rule(b, 0u);
		return 0;
	}
	out_rule = b.alt_rule(std::move(alts));
	return 0;
}

int compile_json_args_rule(GrammarBuilder &b, const ToolFunction &fn, uint32_t &args, std::string *err)
{
	if (!fn.has_parameters) {
		args = b.json_object_rule();
		return 0;
	}
	JsonValue parts = JsonValue::make_array();
	parts.push_back(fn.parameters);
	JsonValue obj = JsonValue::make_object();
	obj["type"]   = "object";
	parts.push_back(std::move(obj));
	JsonValue wrapped = JsonValue::make_object();
	wrapped["allOf"]  = std::move(parts);
	JsonSchemaCompiler c(b, fn.parameters);
	int rc = c.compile(wrapped, args);
	if (rc != 0) {
		set_err(err, "tool '" + fn.name + "': " + c.error());
		return rc;
	}
	return 0;
}

} /* namespace */

int build_tool_call_grammar(const ToolGrammarSpec &spec, Grammar &out, std::string *err)
{
	if (spec.fmt == ToolCallFormat::None) {
		set_err(err, "this model has no supported tool-calling format");
		return -ENOTSUP;
	}
	if (!spec.tools || spec.tools->empty()) {
		set_err(err, "no tools to call");
		return -EINVAL;
	}

	static constexpr std::string_view kDsCallsBegin =
		"<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "begin\xef\xbd\x9c>";
	static constexpr std::string_view kDsCallsEnd =
		"<\xef\xbd\x9c" "tool\xe2\x96\x81" "calls\xe2\x96\x81" "end\xef\xbd\x9c>";
	static constexpr std::string_view kDsCallBegin =
		"<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "begin\xef\xbd\x9c>";
	static constexpr std::string_view kDsCallEnd =
		"<\xef\xbd\x9c" "tool\xe2\x96\x81" "call\xe2\x96\x81" "end\xef\xbd\x9c>";
	static constexpr std::string_view kDsSep =
		"<\xef\xbd\x9c" "tool\xe2\x96\x81" "sep\xef\xbd\x9c>";

	GrammarBuilder b;
	std::vector<GrammarBuilder::Seq> call_alts;

	ByteSet digits;
	digits.set_range('0', '9');

	for (const ToolFunction &fn : *spec.tools) {
		if (spec.choice.mode == ToolChoiceMode::Function && fn.name != spec.choice.name)
			continue;
		GrammarBuilder::Seq s;
		if (spec.fmt == ToolCallFormat::QwenXml) {
			int64_t params = -1;
			int rc = xml_params_rule(b, fn, kQwenXmlStyle, params, err);
			if (rc != 0) {
				if (err)
					*err = "tool '" + fn.name + "': " + *err;
				return rc;
			}
			s = b.literal("<tool_call>\n<function=" + fn.name + ">\n");
			if (params >= 0)
				s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(params)));
			b.append_literal(s, "</function>\n</tool_call>");
		} else if (spec.fmt == ToolCallFormat::GlmXml) {
			int64_t params = -1;
			int rc = xml_params_rule(b, fn, kGlmXmlStyle, params, err);
			if (rc != 0) {
				if (err)
					*err = "tool '" + fn.name + "': " + *err;
				return rc;
			}
			s = b.literal("<tool_call>" + fn.name + "\n");
			if (params >= 0)
				s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(params)));
			b.append_literal(s, "</tool_call>");
		} else if (spec.fmt == ToolCallFormat::MiniMax) {
			int64_t params = -1;
			int rc = xml_params_rule(b, fn, kMiniMaxXmlStyle, params, err);
			if (rc != 0) {
				if (err)
					*err = "tool '" + fn.name + "': " + *err;
				return rc;
			}
			s = b.literal("<invoke name=\"" + fn.name + "\">\n");
			if (params >= 0)
				s.push_back(GrammarBuilder::ref(static_cast<uint32_t>(params)));
			b.append_literal(s, "</invoke>");
		} else if (spec.fmt == ToolCallFormat::Gemma) {
			JsonSchemaCompiler c(b, fn.parameters);
			uint32_t obj_r  = 0u;
			size_t   visits = 0u;
			int rc = gemma_object_rule(b, c, fn.parameters, obj_r, err, 0u, visits);
			if (rc != 0) {
				if (err)
					*err = "tool '" + fn.name + "': " + *err;
				return rc;
			}
			s = b.literal("<start_function_call>call:" + fn.name);
			s.push_back(GrammarBuilder::ref(obj_r));
			b.append_literal(s, "<end_function_call>");
		} else {
			uint32_t args = 0u;
			if (int rc = compile_json_args_rule(b, fn, args, err); rc != 0)
				return rc;
			switch (spec.fmt) {
			case ToolCallFormat::Hermes:
				s = b.literal("<tool_call>\n{\"name\": \"" + fn.name + "\", \"arguments\": ");
				s.push_back(GrammarBuilder::ref(args));
				b.append_literal(s, "}\n</tool_call>");
				break;
			case ToolCallFormat::Inkling2:
				s = b.literal("<|message_model|>" + fn.name + "<|content_invoke_tool_json|>{\"name\":\"" +
					      fn.name + "\",\"args\":");
				s.push_back(GrammarBuilder::ref(args));
				b.append_literal(s, "}<|end_message|>");
				break;
			case ToolCallFormat::Llama3Json:
				s = b.literal("{\"name\": \"" + fn.name + "\", \"parameters\": ");
				s.push_back(GrammarBuilder::ref(args));
				b.append_literal(s, "}");
				break;
			case ToolCallFormat::KimiK2:
				s = b.literal("<|tool_call_begin|>functions." + fn.name + ":");
				s.push_back(b.rep(digits, 1u, 6u));
				b.append_literal(s, "<|tool_call_argument_begin|>");
				s.push_back(GrammarBuilder::ref(args));
				b.append_literal(s, "<|tool_call_end|>");
				break;
			case ToolCallFormat::Mistral:
				if (spec.variant == ToolFormatVariant::MistralV11) {
					s = b.literal("[TOOL_CALLS]" + fn.name + "[ARGS]");
					s.push_back(GrammarBuilder::ref(args));
				} else {
					s = b.literal("{\"name\": \"" + fn.name + "\", \"arguments\": ");
					s.push_back(GrammarBuilder::ref(args));
					b.append_literal(s, "}");
				}
				break;
			case ToolCallFormat::DeepSeek:
				if (spec.variant == ToolFormatVariant::DeepSeekV31) {
					s = b.literal(std::string(kDsCallBegin) + fn.name + std::string(kDsSep));
					s.push_back(GrammarBuilder::ref(args));
					b.append_literal(s, kDsCallEnd);
				} else {
					s = b.literal(std::string(kDsCallBegin) + "function" + std::string(kDsSep) +
						      fn.name + "\n```json\n");
					s.push_back(GrammarBuilder::ref(args));
					b.append_literal(s, "\n```" + std::string(kDsCallEnd));
				}
				break;
			default:
				set_err(err, "unsupported tool-calling format");
				return -ENOTSUP;
			}
		}
		call_alts.push_back(std::move(s));
	}

	if (call_alts.empty()) {
		set_err(err, "tool_choice names unknown function '" + spec.choice.name + "'");
		return -EINVAL;
	}

	const uint32_t call  = b.alt_rule(std::move(call_alts));
	uint32_t       calls = call;

	const bool allow_parallel = spec.parallel && spec.fmt != ToolCallFormat::Llama3Json;
	if (allow_parallel) {
		GrammarBuilder::Seq sep;
		if (spec.fmt == ToolCallFormat::Mistral && spec.variant != ToolFormatVariant::MistralV11)
			sep = b.literal(", ");
		else if (spec.fmt == ToolCallFormat::Inkling2 || spec.fmt == ToolCallFormat::KimiK2 ||
			 spec.fmt == ToolCallFormat::Gemma ||
			 (spec.fmt == ToolCallFormat::Mistral && spec.variant == ToolFormatVariant::MistralV11) ||
			 (spec.fmt == ToolCallFormat::DeepSeek && spec.variant == ToolFormatVariant::DeepSeekV31))
			sep = GrammarBuilder::Seq{};
		else
			sep = b.literal("\n");
		calls = b.repeat_rule({GrammarBuilder::ref(call)}, sep, 1u, kGrammarRepInf);
	}

	/* Apply outer section wrappers where required by the wire format. */
	auto wrap = [&](std::string_view open, std::string_view close) {
		GrammarBuilder::Seq w = b.literal(open);
		w.push_back(GrammarBuilder::ref(calls));
		b.append_literal(w, close);
		const uint32_t r = b.add_rule();
		b.add_alt(r, std::move(w));
		calls = r;
	};
	if (spec.fmt == ToolCallFormat::KimiK2)
		wrap("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>");
	else if (spec.fmt == ToolCallFormat::Mistral && spec.variant != ToolFormatVariant::MistralV11)
		wrap("[TOOL_CALLS][", "]");
	else if (spec.fmt == ToolCallFormat::DeepSeek)
		wrap(kDsCallsBegin, kDsCallsEnd);
	else if (spec.fmt == ToolCallFormat::MiniMax)
		wrap("<minimax:tool_call>\n", "\n</minimax:tool_call>");

	uint32_t answer = calls;
	if (spec.allow_json_content) {
		uint32_t content = 0u;
		if (spec.content_schema) {
			JsonSchemaCompiler c(b, *spec.content_schema);
			int rc = c.compile(*spec.content_schema, content);
			if (rc != 0) {
				set_err(err, c.error());
				return rc;
			}
		} else {
			content = b.json_object_rule();
		}
		answer = b.alt_rule({{GrammarBuilder::ref(calls)}, {GrammarBuilder::ref(content)}});
	}
	return finish_grammar_root(b, answer, spec.root, out, err);
}

} /* namespace cinder */
