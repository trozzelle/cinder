/*
 * Cinder: text/grammar/schema_core.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace cinder
{

namespace grammar_internal
{

std::vector<std::string> schema_types(const JsonValue &t)
{
	std::vector<std::string> out;
	if (t.is_string())
		out.push_back(t.as_string());
	else if (t.is_array())
		for (const JsonValue &x : t.as_array())
			if (x.is_string())
				out.push_back(x.as_string());
	return out;
}

bool is_lower_bound_key(const std::string &k)
{
	return k == "minimum" || k == "exclusiveMinimum" || k == "minLength" || k == "minItems" ||
	       k == "minProperties" || k == "minContains";
}

bool is_upper_bound_key(const std::string &k)
{
	return k == "maximum" || k == "exclusiveMaximum" || k == "maxLength" || k == "maxItems" ||
	       k == "maxProperties" || k == "maxContains";
}

bool json_values_equal(const JsonValue &a, const JsonValue &b)
{
	if (a.is_null() && b.is_null())
		return true;
	if (a.is_bool() && b.is_bool())
		return a.as_bool() == b.as_bool();
	if (a.is_number() && b.is_number()) {
		if (a.is_int() && b.is_int())
			return a.as_int() == b.as_int();
		DecimalBound da, db;
		if (json_number_to_decimal(a, da, kMaxBoundFracDigits) == 0 &&
		    json_number_to_decimal(b, db, kMaxBoundFracDigits) == 0)
			return cmp_decimal(da, db) == 0;
		return a.as_double() == b.as_double();
	}
	if (a.is_string() && b.is_string())
		return a.as_string() == b.as_string();
	if (a.is_array() && b.is_array()) {
		if (a.as_array().size() != b.as_array().size())
			return false;
		for (size_t i = 0u; i < a.as_array().size(); i++) {
			if (!json_values_equal(a.as_array()[i], b.as_array()[i]))
				return false;
		}
		return true;
	}
	if (a.is_object() && b.is_object()) {
		if (a.as_object().size() != b.as_object().size())
			return false;
		for (const auto &[k, v] : a.as_object()) {
			const JsonValue *bv = b.find(k);
			if (!bv || !json_values_equal(v, *bv))
				return false;
		}
		return true;
	}
	return false;
}

size_t utf8_codepoint_len(std::string_view s)
{
	std::vector<uint32_t> cps;
	decode_utf8_codepoints(s, cps);
	return cps.size();
}

std::vector<std::string> infer_schema_types(const JsonValue &schema)
{
	std::vector<std::string> types;
	if (const JsonValue *t = schema.find("type")) {
		types = schema_types(*t);
		if (schema.find("nullable") && schema.find("nullable")->as_bool(false) &&
		    std::find(types.begin(), types.end(), "null") == types.end())
			types.push_back("null");
		return types;
	}
	if (schema.find("properties") || schema.find("required") ||
	    schema.find("additionalProperties") || schema.find("propertyNames") ||
	    schema.find("patternProperties") || schema.find("minProperties") ||
	    schema.find("maxProperties") || schema.find("dependentRequired")) {
		types.push_back("object");
	} else if (schema.find("items") || schema.find("prefixItems") || schema.find("minItems") ||
	           schema.find("maxItems") || schema.find("contains") ||
	           schema.find("minContains") || schema.find("maxContains")) {
		types.push_back("array");
	} else if (schema.find("minLength") || schema.find("maxLength") || schema.find("pattern")) {
		types.push_back("string");
	} else if (schema.find("minimum") || schema.find("maximum") ||
	           schema.find("exclusiveMinimum") || schema.find("exclusiveMaximum") ||
	           schema.find("multipleOf")) {
		types.push_back("number");
	}
	if (!types.empty() && schema.find("nullable") && schema.find("nullable")->as_bool(false) &&
	    std::find(types.begin(), types.end(), "null") == types.end())
		types.push_back("null");
	return types;
}

void collect_possible_types(const JsonValue &schema, std::vector<std::string> &out, bool &unbounded,
                            int depth)
{
	if (unbounded || depth > 16) {
		unbounded = true;
		return;
	}
	if (schema.is_bool()) {
		if (schema.as_bool())
			unbounded = true;
		return;
	}
	if (!schema.is_object())
		return;
	const std::vector<std::string> direct = infer_schema_types(schema);
	if (!direct.empty()) {
		for (const std::string &t : direct)
			if (std::find(out.begin(), out.end(), t) == out.end())
				out.push_back(t);
		return;
	}
	const JsonValue *any_of =
		schema.find("anyOf") ? schema.find("anyOf") : schema.find("oneOf");
	if (any_of && any_of->is_array() && !any_of->as_array().empty()) {
		for (const JsonValue &sub : any_of->as_array())
			collect_possible_types(sub, out, unbounded, depth + 1);
		return;
	}
	unbounded = true;
}

std::vector<std::string> schema_possible_types(const JsonValue &schema)
{
	std::vector<std::string> out;
	bool unbounded = false;
	collect_possible_types(schema, out, unbounded, 0);
	return unbounded ? std::vector<std::string>{} : out;
}

bool is_forbid_contradiction(const JsonValue &m, const std::string &forbid_key)
{
	const JsonValue *fb = m.find(forbid_key);
	const JsonValue *rq = m.find("required");
	if (!fb || !fb->is_array() || !rq || !rq->is_array())
		return false;
	for (const JsonValue &f : fb->as_array()) {
		if (!f.is_string())
			continue;
		for (const JsonValue &r : rq->as_array()) {
			if (r.is_string() && r.as_string() == f.as_string())
				return true;
		}
	}
	return false;
}

bool json_value_has_type(const JsonValue &v, const std::vector<std::string> &types)
{
	for (const std::string &t : types) {
		if ((t == "string" && v.is_string()) || (t == "boolean" && v.is_bool()) ||
		    (t == "null" && v.is_null()) || (t == "object" && v.is_object()) ||
		    (t == "array" && v.is_array()) || (t == "number" && v.is_number()) ||
		    (t == "integer" && v.is_number() &&
		     (v.is_int() || std::floor(v.as_double()) == v.as_double())))
			return true;
	}
	return false;
}

} /* namespace grammar_internal */

using namespace grammar_internal;

int JsonSchemaCompiler::fail(int rc, const std::string &msg)
{
	last_fail_unsat_ = false;
	if (err_.empty()) {
		err_ = msg;
		err_rc_ = rc;
	}
	return rc;
}

int JsonSchemaCompiler::fail_unsat(const std::string &msg)
{
	if (err_.empty()) {
		err_ = msg;
		err_rc_ = -EINVAL;
		last_fail_unsat_ = true;
	}
	return -EINVAL;
}

int JsonSchemaCompiler::try_compile_unsat(const JsonValue &schema, uint32_t &out_rule, bool &unsat)
{
	unsat = false;
	const GrammarBuilder::Snapshot snap = b_.snapshot();
	auto saved_refs = ref_rules_;
	const std::string saved_err = err_;
	const int saved_rc = err_rc_;
	const bool saved_unsat = last_fail_unsat_;
	err_.clear();
	err_rc_ = -EINVAL;
	last_fail_unsat_ = false;
	const int rc = compile(schema, out_rule);
	if (rc == 0) {
		err_ = saved_err;
		err_rc_ = saved_rc;
		last_fail_unsat_ = saved_unsat;
		return 0;
	}
	b_.restore(snap);
	ref_rules_ = std::move(saved_refs);
	if (rc == -EINVAL && last_fail_unsat_) {
		err_ = saved_err;
		err_rc_ = saved_rc;
		last_fail_unsat_ = saved_unsat;
		unsat = true;
		return 0;
	}
	if (!saved_err.empty()) {
		err_ = saved_err;
		err_rc_ = saved_rc;
		last_fail_unsat_ = saved_unsat;
	}
	return rc;
}

const JsonValue *JsonSchemaCompiler::lookup_pointer(const std::string &ref)
{
	if (ref.empty() || ref[0] != '#') {
		fail(-ENOTSUP, "unsupported $ref '" + ref +
		                       "' (only local '#/...' references are supported)");
		return nullptr;
	}
	const JsonValue *cur = &root_;
	size_t pos = 1u;
	if (pos < ref.size() && ref[pos] != '/') {
		fail(-ENOTSUP, "unsupported $ref '" + ref + "'");
		return nullptr;
	}
	while (pos < ref.size()) {
		pos++; /* skip '/' */
		size_t next = ref.find('/', pos);
		std::string tok =
			ref.substr(pos, next == std::string::npos ? std::string::npos : next - pos);
		std::string un;
		for (size_t i = 0; i < tok.size(); i++) {
			if (tok[i] == '~' && i + 1u < tok.size() &&
			    (tok[i + 1u] == '0' || tok[i + 1u] == '1')) {
				un.push_back(tok[i + 1u] == '0' ? '~' : '/');
				i++;
			} else {
				un.push_back(tok[i]);
			}
		}
		if (cur->is_object()) {
			cur = cur->find(un);
		} else if (cur->is_array()) {
			char *ep = nullptr;
			const unsigned long idx = std::strtoul(un.c_str(), &ep, 10);
			cur = (!un.empty() && ep && *ep == '\0' && idx < cur->as_array().size())
			              ? &cur->as_array()[idx]
			              : nullptr;
		} else {
			cur = nullptr;
		}
		if (!cur) {
			fail(-EINVAL, "unresolvable $ref '" + ref + "'");
			return nullptr;
		}
		if (next == std::string::npos)
			break;
		pos = next;
	}
	return cur;
}

const JsonValue *JsonSchemaCompiler::resolve(const JsonValue &schema)
{
	const JsonValue *cur = &schema;
	for (int hops = 0; hops < 64; hops++) {
		if (!cur->is_object())
			return cur;
		const JsonValue *r = cur->find("$ref");
		if (!r)
			return cur;
		if (!r->is_string()) {
			fail(-EINVAL, "$ref must be a string");
			return nullptr;
		}
		for (const std::string *k : cur->ordered_keys()) {
			if (!is_annotation_key(*k))
				return cur; /* $ref with assertion siblings: caller merges */
		}
		cur = lookup_pointer(r->as_string());
		if (!cur)
			return nullptr;
	}
	fail(-EINVAL, "$ref chain too deep");
	return nullptr;
}

int JsonSchemaCompiler::compile(const JsonValue &schema, uint32_t &out_rule)
{
	if (++depth_ > kMaxSchemaDepth) {
		depth_--;
		return fail(-EINVAL, "JSON schema nesting too deep");
	}
	const int rc = compile_inner(schema, out_rule);
	depth_--;
	if (rc == 0 && b_.over_budget())
		return fail(-E2BIG, "JSON schema grammar exceeds size limits");
	return rc;
}

int JsonSchemaCompiler::compile_literals(const std::vector<const JsonValue *> &vals,
                                         uint32_t &out_rule)
{
	if (vals.empty())
		return fail(-EINVAL, "'enum' must not be empty");
	/* Shortest round-trip number spelling (0.1, not 0.10000000000000001); prefix-shared alternatives. */
	JsonDumpsOptions compact;
	compact.compact = true;
	std::vector<std::string> lits;
	lits.reserve(vals.size());
	for (const JsonValue *v : vals)
		lits.push_back(json_dumps_python(*v, compact));
	out_rule = b_.literal_set_rule(std::move(lits));
	return 0;
}

int JsonSchemaCompiler::extract_const_enum_literals(const JsonValue &s,
                                                    std::vector<JsonValue> &out_vals)
{
	out_vals.clear();
	std::vector<JsonValue> vals;
	if (const JsonValue *c = s.find("const"))
		vals.push_back(*c);
	if (const JsonValue *en = s.find("enum")) {
		if (!en->is_array() || en->as_array().empty())
			return fail(-EINVAL, "'enum' must be a non-empty array");
		if (s.find("const")) {
			std::vector<JsonValue> inter;
			for (const JsonValue &lv : vals) {
				for (const JsonValue &ev : en->as_array()) {
					if (json_values_equal(lv, ev)) {
						inter.push_back(lv);
						break;
					}
				}
			}
			vals = std::move(inter);
		} else {
			for (const JsonValue &ev : en->as_array())
				vals.push_back(ev);
		}
	}
	std::vector<std::string> lt;
	if (const JsonValue *t = s.find("type")) {
		lt = schema_types(*t);
		if (lt.empty())
			return fail(-EINVAL, "'type' must be a string or non-empty array");
	}
	const bool pn = s.find("nullable") && s.find("nullable")->as_bool(false);
	auto push_uniq = [&](const JsonValue &v) {
		for (const JsonValue &ex : out_vals)
			if (json_values_equal(ex, v))
				return;
		out_vals.push_back(v);
	};
	for (const JsonValue &v : vals) {
		if (lt.empty() || (v.is_null() && pn) || json_value_has_type(v, lt))
			push_uniq(v);
	}
	if (pn)
		push_uniq(JsonValue(nullptr));
	return 0;
}

} /* namespace cinder */
