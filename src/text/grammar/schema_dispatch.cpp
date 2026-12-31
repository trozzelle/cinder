/*
 * Cinder: text/grammar/schema_dispatch.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <set>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::compile_inner(const JsonValue &schema, uint32_t &out_rule)
{
	if (schema.is_bool()) {
		if (!schema.as_bool())
			return fail_unsat("schema 'false' can never be satisfied");
		out_rule = b_.json_value_rule();
		return 0;
	}
	if (!schema.is_object())
		return fail(-EINVAL, "JSON schema must be an object or boolean");

	if (const JsonValue *r = schema.find("$ref")) {
		if (!r->is_string())
			return fail(-EINVAL, "$ref must be a string");
		bool annotation_only = true;
		for (const std::string *k : schema.ordered_keys()) {
			if (!is_annotation_key(*k))
				annotation_only = false;
		}
		if (annotation_only) {
			const std::string &ref = r->as_string();
			auto it = ref_rules_.find(ref);
			if (it != ref_rules_.end()) {
				out_rule = it->second;
				return 0;
			}
			const uint32_t rr = b_.add_rule();
			ref_rules_.emplace(ref, rr);
			const JsonValue *target = lookup_pointer(ref);
			if (!target)
				return err_rc_;
			uint32_t inner = 0u;
			int rc = compile(*target, inner);
			if (rc != 0)
				return rc;
			b_.add_alt(rr, {GrammarBuilder::ref(inner)});
			out_rule = rr;
			return 0;
		}
	}
	if (schema.find("allOf") || schema.find("$ref")) {
		const JsonValue *merged = nullptr;
		int rc = merge_all_of(schema, merged);
		if (rc != 0)
			return rc;
		return compile(*merged, out_rule);
	}

	for (const std::string *k : schema.ordered_keys()) {
		if (is_unsupported_key(*k, *schema.find(*k)))
			return fail(-ENOTSUP, "unsupported JSON schema keyword '" + *k + "'");
	}

	const bool nullable = schema.find("nullable") && schema.find("nullable")->as_bool(false);

	/* Discriminated if / then / else. */
	if (schema.find("if") && (schema.find("then") || schema.find("else")))
		return compile_if_then_else(schema, out_rule);

	/* const / enum values must also satisfy a sibling 'type' (e.g. one merged in from an anyOf parent). */
	std::vector<std::string> lit_types;
	if (const JsonValue *t = schema.find("type")) {
		lit_types = schema_types(*t);
		if (lit_types.empty())
			return fail(-EINVAL, "'type' must be a string or non-empty array");
	}
	if (schema.find("const") || schema.find("enum")) {
		std::vector<const JsonValue *> vals;
		if (const JsonValue *c = schema.find("const")) {
			vals.push_back(c);
		}
		if (const JsonValue *en = schema.find("enum")) {
			if (!en->is_array() || en->as_array().empty())
				return fail(-EINVAL, "'enum' must be a non-empty array");
			if (schema.find("const")) {
				std::vector<const JsonValue *> inter;
				for (const JsonValue *v : vals) {
					for (const JsonValue &ev : en->as_array()) {
						if (json_values_equal(*v, ev)) {
							inter.push_back(v);
							break;
						}
					}
				}
				vals = std::move(inter);
			} else {
				for (const JsonValue &v : en->as_array())
					vals.push_back(&v);
			}
		}
		const std::string k_excl_str = ikey("excl_str");
		const std::string k_excl_sub = ikey("excl_sub");
		const bool has_str_c = schema.find("pattern") || schema.find("minLength") ||
		                       schema.find("maxLength") || schema.find(k_excl_str) ||
		                       schema.find(k_excl_sub);
		RegexDfa str_dfa;
		bool str_empty = false;
		if (has_str_c) {
			JsonValue str_s = JsonValue::make_object();
			str_s["type"] = "string";
			for (const char *sk : {"pattern", "minLength", "maxLength"})
				if (const JsonValue *sv = schema.find(sk))
					str_s[sk] = *sv;
			if (const JsonValue *es = schema.find(k_excl_str))
				str_s[k_excl_str] = *es;
			if (const JsonValue *eu = schema.find(k_excl_sub))
				str_s[k_excl_sub] = *eu;
			std::string serr;
			int rc = compile_string_subschema_to_dfa(str_s, 256u, str_dfa, str_empty,
			                                         &serr);
			if (rc != 0)
				return rc;
		}
		const bool has_num_c = schema.find("minimum") || schema.find("maximum") ||
		                       schema.find("exclusiveMinimum") ||
		                       schema.find("exclusiveMaximum") || schema.find("multipleOf");
		bool has_lo = false, has_hi = false, strict_lo = false, strict_hi = false;
		DecimalBound lo{}, hi{};
		bool has_mo = false;
		uint32_t mo_p = 1u, mo_s = 0u;
		if (has_num_c) {
			const JsonValue *mn = schema.find("minimum");
			const JsonValue *mx = schema.find("maximum");
			const JsonValue *emn = schema.find("exclusiveMinimum");
			const JsonValue *emx = schema.find("exclusiveMaximum");
			if (emn && !emn->is_bool() && !emn->is_number())
				return fail(-EINVAL,
				            "'exclusiveMinimum' must be a number or boolean");
			if (emx && !emx->is_bool() && !emx->is_number())
				return fail(-EINVAL,
				            "'exclusiveMaximum' must be a number or boolean");
			auto take_lo = [&](const DecimalBound &d, bool st) {
				if (!has_lo || cmp_decimal(d, lo) > 0 ||
				    (cmp_decimal(d, lo) == 0 && st && !strict_lo)) {
					lo = d;
					strict_lo = st;
					has_lo = true;
				}
			};
			auto take_hi = [&](const DecimalBound &d, bool st) {
				if (!has_hi || cmp_decimal(d, hi) < 0 ||
				    (cmp_decimal(d, hi) == 0 && st && !strict_hi)) {
					hi = d;
					strict_hi = st;
					has_hi = true;
				}
			};
			DecimalBound tmp;
			if (mn) {
				int rc = json_number_to_decimal(*mn, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'minimum'");
				take_lo(tmp, emn && emn->is_bool() && emn->as_bool());
			}
			if (mx) {
				int rc = json_number_to_decimal(*mx, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'maximum'");
				take_hi(tmp, emx && emx->is_bool() && emx->as_bool());
			}
			if (emn && emn->is_number()) {
				int rc = json_number_to_decimal(*emn, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'exclusiveMinimum'");
				take_lo(tmp, true);
			}
			if (emx && emx->is_number()) {
				int rc = json_number_to_decimal(*emx, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'exclusiveMaximum'");
				take_hi(tmp, true);
			}
			if (const JsonValue *mo = schema.find("multipleOf")) {
				std::string merr;
				int rc = parse_multiple_of(*mo, mo_p, mo_s, merr);
				if (rc != 0)
					return fail(rc, merr);
				has_mo = true;
			}
		}
		auto num_matches = [&](const JsonValue &v) -> bool {
			if (!has_num_c)
				return true;
			DecimalBound vd;
			if (json_number_to_decimal(v, vd, kMaxBoundFracDigits) != 0)
				return false;
			if (has_lo) {
				const int c = cmp_decimal(vd, lo);
				if (c < 0 || (c == 0 && strict_lo))
					return false;
			}
			if (has_hi) {
				const int c = cmp_decimal(vd, hi);
				if (c > 0 || (c == 0 && strict_hi))
					return false;
			}
			if (has_mo) {
				const uint32_t S = std::max<uint32_t>(
					mo_s, static_cast<uint32_t>(vd.frac.size()));
				__int128 pow10_S = 1;
				for (uint32_t i = 0u; i < S; i++)
					pow10_S *= 10;
				__int128 pow10_diff = 1;
				for (uint32_t i = mo_s; i < S; i++)
					pow10_diff *= 10;
				__int128 f = 0;
				for (uint32_t i = 0u; i < S; i++)
					f = f * 10 + (i < vd.frac.size()
					                      ? static_cast<int>(vd.frac[i] - '0')
					                      : 0);
				const __int128 mag = static_cast<__int128>(vd.ip) * pow10_S + f;
				const __int128 step = static_cast<__int128>(mo_p) * pow10_diff;
				if (mag % step != 0)
					return false;
			}
			return true;
		};
		std::vector<const JsonValue *> kept;
		for (const JsonValue *v : vals) {
			if (!lit_types.empty() && !(v->is_null() && nullable) &&
			    !json_value_has_type(*v, lit_types))
				continue;
			if (has_str_c && v->is_string() &&
			    (str_empty || !dfa_accepts(str_dfa, v->as_string())))
				continue;
			if (has_num_c && v->is_number() && !num_matches(*v))
				continue;
			kept.push_back(v);
		}
		if (kept.empty() && !nullable)
			return fail_unsat(
				"no 'enum'/'const' value matches the declared constraints");
		JsonValue null_v(nullptr);
		if (nullable)
			kept.push_back(&null_v);
		return compile_literals(kept, out_rule);
	}

	std::vector<GrammarBuilder::Seq> alts;
	const JsonValue *any_of = schema.find("anyOf");
	const JsonValue *one_of = schema.find("oneOf");
	if (any_of && one_of)
		return fail(-ENOTSUP, "'anyOf' together with 'oneOf' is not supported");
	if (!any_of)
		any_of = one_of;
	if (any_of) {
		if (!any_of->is_array() || any_of->as_array().empty())
			return fail(-EINVAL, "'anyOf'/'oneOf' must be a non-empty array");
		if (any_of->as_array().size() > kMaxSchemaAlternatives)
			return fail(-ENOTSUP,
			            "'anyOf'/'oneOf' with more than 256 branches is not supported");
		/* Sibling assertions apply to every branch: compile each branch as allOf(siblings, branch). */
		JsonValue siblings = JsonValue::make_object();
		bool has_siblings = false;
		for (const std::string *k : schema.ordered_keys()) {
			if (*k == "anyOf" || *k == "oneOf" || *k == "nullable" ||
			    is_annotation_key(*k))
				continue;
			siblings[*k] = *schema.find(*k);
			has_siblings = true;
		}
		for (const JsonValue &sub : any_of->as_array()) {
			uint32_t r = 0u;
			bool branch_unsat = false;
			if (!has_siblings) {
				int rc = try_compile_unsat(sub, r, branch_unsat);
				if (rc != 0)
					return rc;
				if (branch_unsat)
					continue;
			} else {
				auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
				JsonValue both = JsonValue::make_array();
				both.push_back(siblings);
				both.push_back(sub);
				(*combo)["allOf"] = std::move(both);
				const JsonValue *cp = combo.get();
				owned_.push_back(std::move(combo));
				const JsonValue *merged = nullptr;
				int rc = merge_all_of(*cp, merged, &branch_unsat);
				if (branch_unsat)
					continue; /* branch contradicts the siblings: it has no instance */
				if (rc != 0)
					return rc;
				rc = try_compile_unsat(*merged, r, branch_unsat);
				if (rc != 0)
					return rc;
				if (branch_unsat)
					continue;
			}
			alts.push_back({GrammarBuilder::ref(r)});
		}
		if (alts.empty() && !nullable)
			return fail_unsat("no 'anyOf'/'oneOf' branch can be satisfied");
	} else {
		std::vector<std::string> types;
		if (const JsonValue *t = schema.find("type")) {
			if (t->is_string()) {
				types.push_back(t->as_string());
			} else if (t->is_array()) {
				for (const JsonValue &tv : t->as_array()) {
					if (!tv.is_string())
						return fail(-EINVAL,
						            "'type' array entries must be strings");
					types.push_back(tv.as_string());
				}
			} else {
				return fail(-EINVAL, "'type' must be a string or array");
			}
			if (types.empty())
				return fail(-EINVAL, "'type' array must not be empty");
		} else if (schema.find("properties") || schema.find("required") ||
		           schema.find("additionalProperties") || schema.find("propertyNames") ||
		           schema.find("patternProperties") || schema.find("minProperties") ||
		           schema.find("maxProperties") || schema.find("dependentRequired")) {
			types.push_back("object");
		} else if (schema.find("items") || schema.find("prefixItems") ||
		           schema.find("minItems") || schema.find("maxItems") ||
		           schema.find("contains") || schema.find("minContains") ||
		           schema.find("maxContains")) {
			types.push_back("array");
		} else if (schema.find("minLength") || schema.find("maxLength") ||
		           schema.find("pattern")) {
			types.push_back("string");
		} else if (schema.find("minimum") || schema.find("maximum") ||
		           schema.find("exclusiveMinimum") || schema.find("exclusiveMaximum") ||
		           schema.find("multipleOf")) {
			types.push_back("number");
		}
		if (types.empty()) {
			alts.push_back({GrammarBuilder::ref(b_.json_value_rule())});
		} else {
			std::string unsat_msg;
			for (const std::string &ty : types) {
				const GrammarBuilder::Snapshot snap = b_.snapshot();
				auto saved_refs = ref_rules_;
				const std::string saved_err = err_;
				const int saved_rc = err_rc_;
				const bool saved_unsat = last_fail_unsat_;
				err_.clear();
				err_rc_ = -EINVAL;
				last_fail_unsat_ = false;
				GrammarBuilder::Seq s;
				int rc = compile_typed(schema, ty, s);
				if (rc == 0) {
					err_ = saved_err;
					err_rc_ = saved_rc;
					last_fail_unsat_ = saved_unsat;
					alts.push_back(std::move(s));
					continue;
				}
				b_.restore(snap);
				ref_rules_ = std::move(saved_refs);
				if (rc == -EINVAL && last_fail_unsat_) {
					if (unsat_msg.empty())
						unsat_msg = err_;
					err_ = saved_err;
					err_rc_ = saved_rc;
					last_fail_unsat_ = saved_unsat;
					continue;
				}
				if (!saved_err.empty()) {
					err_ = saved_err;
					err_rc_ = saved_rc;
					last_fail_unsat_ = saved_unsat;
				}
				return rc;
			}
			if (alts.empty() && !nullable)
				return fail_unsat(unsat_msg.empty()
				                          ? "no schema type can be satisfied"
				                          : unsat_msg);
		}
	}
	if (nullable)
		alts.push_back(b_.literal("null"));
	if (alts.size() == 1u && alts[0].size() == 1u && alts[0][0].kind == GElemKind::Ref) {
		out_rule = alts[0][0].arg;
		return 0;
	}
	out_rule = b_.alt_rule(std::move(alts));
	if (any_of)
		b_.mark_union(out_rule);
	return 0;
}

int JsonSchemaCompiler::compile_typed(const JsonValue &schema, const std::string &type,
                                      GrammarBuilder::Seq &out)
{
	if (type == "string")
		return compile_string(schema, out);
	if (type == "integer")
		return compile_integer(schema, out);
	if (type == "number")
		return compile_number(schema, out);
	if (type == "boolean") {
		out.push_back(GrammarBuilder::ref(
			b_.alt_rule({b_.literal("true"), b_.literal("false")})));
		return 0;
	}
	if (type == "null") {
		b_.append_literal(out, "null");
		return 0;
	}
	if (type == "object")
		return compile_object(schema, out);
	if (type == "array")
		return compile_array(schema, out);
	return fail(-EINVAL, "unknown JSON schema type '" + type + "'");
}

} /* namespace cinder */
