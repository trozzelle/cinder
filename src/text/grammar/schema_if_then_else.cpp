/*
 * Cinder: text/grammar/schema_if_then_else.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <functional>
#include <set>

namespace cinder
{

using namespace grammar_internal;

namespace
{

struct IfDiscriminator {
	enum class Kind : uint8_t {
		BoolTrue = 0,
		BoolFalse = 1,
		PropConstEnum = 2,
		RequiredKeys = 3,
	};
	Kind kind = Kind::BoolTrue;
	bool has_object_type = false;
	std::string prop_key;
	bool prop_required = false;
	std::vector<JsonValue> prop_vals;
	std::vector<std::string> req_keys;
};

} /* namespace */

int JsonSchemaCompiler::compile_if_then_else(const JsonValue &schema, uint32_t &out_rule)
{
	const JsonValue *if_raw = schema.find("if");
	const JsonValue *then_s = schema.find("then");
	const JsonValue *else_s = schema.find("else");
	const bool nullable = schema.find("nullable") && schema.find("nullable")->as_bool(false);

	/* Resolve and classify the 'if' discriminator. */
	const JsonValue *if_s = resolve(*if_raw);
	if (!if_s)
		return err_rc_;
	IfDiscriminator disc;
	if (if_s->is_bool()) {
		disc.kind = if_s->as_bool() ? IfDiscriminator::Kind::BoolTrue
		                            : IfDiscriminator::Kind::BoolFalse;
	} else if (!if_s->is_object()) {
		return fail(-EINVAL, "'if' must be a schema");
	} else {
		if (if_s->find("allOf") || if_s->find("$ref")) {
			bool iu = false;
			int rc = merge_all_of(*if_s, if_s, &iu);
			if (iu) {
				disc.kind = IfDiscriminator::Kind::BoolFalse;
				if_s = nullptr;
			} else if (rc != 0) {
				return rc;
			}
		}
		if (if_s) {
			for (const std::string *k : if_s->ordered_keys()) {
				if (is_annotation_key(*k))
					continue;
				if (*k == "type") {
					const auto ts = schema_types(*if_s->find("type"));
					if (ts.size() != 1u || ts[0] != "object")
						return fail(-ENOTSUP, "non-discriminable 'if' "
						                      "schema is not supported");
					disc.has_object_type = true;
				} else if (*k != "properties" && *k != "required") {
					return fail(
						-ENOTSUP,
						"non-discriminable 'if' schema is not supported");
				}
			}
			const JsonValue *ip = if_s->find("properties");
			const JsonValue *ir = if_s->find("required");
			if (ip) {
				if (!ip->is_object() || ip->as_object().size() != 1u)
					return fail(
						-ENOTSUP,
						"non-discriminable 'if' schema is not supported");
				disc.prop_key = *ip->ordered_keys()[0];
				if (ir) {
					if (!ir->is_array() || ir->as_array().empty())
						return fail(-EINVAL, "'required' in 'if' must be a "
						                     "non-empty array");
					for (const JsonValue &rv : ir->as_array()) {
						if (!rv.is_string())
							return fail(-EINVAL, "'required' entries "
							                     "must be strings");
						if (rv.as_string() != disc.prop_key)
							return fail(-ENOTSUP,
							            "non-discriminable 'if' schema "
							            "is not supported");
					}
					disc.prop_required = true;
				}
				const JsonValue *pv = resolve(*ip->find(disc.prop_key));
				if (!pv)
					return err_rc_;
				if (pv->is_object() && (pv->find("allOf") || pv->find("$ref"))) {
					bool pu = false;
					int rc = merge_all_of(*pv, pv, &pu);
					if (pu) {
						disc.kind = IfDiscriminator::Kind::PropConstEnum;
						pv = nullptr;
					} else if (rc != 0) {
						return rc;
					}
				}
				if (pv) {
					if (!pv->is_object() ||
					    (!pv->find("const") && !pv->find("enum")))
						return fail(-ENOTSUP, "non-discriminable 'if' "
						                      "schema is not supported");
					for (const std::string *pk : pv->ordered_keys()) {
						if (is_annotation_key(*pk))
							continue;
						if (*pk != "const" && *pk != "enum" &&
						    *pk != "type" && *pk != "nullable")
							return fail(-ENOTSUP,
							            "non-discriminable 'if' schema "
							            "is not supported");
					}
					int rc = extract_const_enum_literals(*pv, disc.prop_vals);
					if (rc != 0)
						return rc;
					disc.kind = IfDiscriminator::Kind::PropConstEnum;
				}
			} else if (ir) {
				if (!ir->is_array() || ir->as_array().empty())
					return fail(-EINVAL,
					            "'required' in 'if' must be a non-empty array");
				for (const JsonValue &rv : ir->as_array()) {
					if (!rv.is_string())
						return fail(-EINVAL,
						            "'required' entries must be strings");
					if (std::find(disc.req_keys.begin(), disc.req_keys.end(),
					              rv.as_string()) == disc.req_keys.end())
						disc.req_keys.push_back(rv.as_string());
				}
				if (disc.req_keys.size() > 8u)
					return fail(-ENOTSUP, "'if' with more than 8 'required' "
					                      "keys is not supported");
				disc.kind = IfDiscriminator::Kind::RequiredKeys;
			} else if (disc.has_object_type) {
				return fail(-ENOTSUP,
				            "non-discriminable 'if' schema is not supported");
			} else {
				disc.kind = IfDiscriminator::Kind::BoolTrue;
			}
		}
	}

	/* Extract base schema (all sibling assertions except if/then/else/nullable/annotations). */
	JsonValue base = JsonValue::make_object();
	for (const std::string *k : schema.ordered_keys()) {
		if (*k == "if" || *k == "then" || *k == "else" || *k == "nullable" ||
		    is_annotation_key(*k))
			continue;
		base[*k] = *schema.find(*k);
	}

	std::function<int(const JsonValue &, std::set<const JsonValue *> &)> validate_sub =
		[&](const JsonValue &sv, std::set<const JsonValue *> &seen) -> int {
		if (!seen.insert(&sv).second)
			return 0;
		if (sv.is_bool())
			return 0;
		if (!sv.is_object())
			return fail(-EINVAL, "JSON schema must be an object or boolean");
		if (const JsonValue *r = sv.find("$ref")) {
			if (!r->is_string())
				return fail(-EINVAL, "$ref must be a string");
			const JsonValue *t = lookup_pointer(r->as_string());
			if (!t)
				return err_rc_;
			if (int rc = validate_sub(*t, seen); rc != 0)
				return rc;
		}
		for (const std::string *k : sv.ordered_keys()) {
			const JsonValue &v = *sv.find(*k);
			if (is_unsupported_key(*k, v))
				return fail(-ENOTSUP,
				            "unsupported JSON schema keyword '" + *k + "'");
			if ((*k == "properties" || *k == "patternProperties") && v.is_object()) {
				for (const std::string *pk : v.ordered_keys())
					if (int rc = validate_sub(*v.find(*pk), seen); rc != 0)
						return rc;
			} else if ((*k == "allOf" || *k == "anyOf" || *k == "oneOf" ||
			            *k == "prefixItems") &&
			           v.is_array()) {
				for (const JsonValue &el : v.as_array())
					if (int rc = validate_sub(el, seen); rc != 0)
						return rc;
			} else if ((*k == "additionalProperties" || *k == "propertyNames" ||
			            *k == "items" || *k == "additionalItems" || *k == "contains" ||
			            *k == "if" || *k == "then" || *k == "else") &&
			           (v.is_object() || v.is_bool())) {
				if (int rc = validate_sub(v, seen); rc != 0)
					return rc;
			}
		}
		return 0;
	};
	{
		std::set<const JsonValue *> seen;
		if (then_s) {
			if (int rc = validate_sub(*then_s, seen); rc != 0)
				return rc;
		}
		if (else_s) {
			if (int rc = validate_sub(*else_s, seen); rc != 0)
				return rc;
		}
	}

	auto merge_two = [&](const JsonValue &a, const JsonValue *b, const JsonValue *&out_m,
	                     bool &unsat) -> int {
		unsat = false;
		if (!b) {
			out_m = &a;
			return 0;
		}
		auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
		JsonValue arr = JsonValue::make_array();
		arr.push_back(a);
		arr.push_back(*b);
		(*combo)["allOf"] = std::move(arr);
		const JsonValue *cp = combo.get();
		owned_.push_back(std::move(combo));
		int rc = merge_all_of(*cp, out_m, &unsat);
		if (unsat)
			return 0;
		return rc;
	};

	auto merged_allows_key = [&](const JsonValue &m, const std::string &key, bool &is_decl,
	                             bool &is_req, const JsonValue *&prop_s, bool &allowed) -> int {
		is_decl = false;
		is_req = false;
		prop_s = nullptr;
		allowed = true;
		if (const JsonValue *rq = m.find("required"); rq && rq->is_array()) {
			for (const JsonValue &rv : rq->as_array())
				if (rv.is_string() && rv.as_string() == key)
					is_req = true;
		}
		if (const JsonValue *fb = m.find(ikey("forbid")); fb && fb->is_array()) {
			for (const JsonValue &fv : fb->as_array())
				if (fv.is_string() && fv.as_string() == key) {
					allowed = false;
					return 0;
				}
		}
		if (const JsonValue *pn_raw = m.find("propertyNames")) {
			RegexDfa pn_dfa;
			bool pn_empty = false;
			std::string pn_err;
			int rc = compile_string_subschema_to_dfa(*pn_raw, 256u, pn_dfa, pn_empty,
			                                         &pn_err);
			if (rc == 0 && (pn_empty || !dfa_accepts(pn_dfa, key))) {
				allowed = false;
				return 0;
			}
			if (rc != 0 && rc != -E2BIG)
				return rc;
		}
		const JsonValue *mps = m.find("properties");
		if (mps && mps->is_object()) {
			if (const JsonValue *pv = mps->find(key)) {
				is_decl = true;
				prop_s = pv;
				return 0;
			}
		}
		const JsonValue *pat_p = m.find("patternProperties");
		bool matched_pat = false;
		if (pat_p && pat_p->is_object() && !pat_p->as_object().empty()) {
			RegexCompileOptions ropts;
			ropts.json_string = true;
			ropts.anchored = false;
			for (const std::string *pk : pat_p->ordered_keys()) {
				RegexDfa pdfa;
				std::string perr;
				int rc = compile_regex_to_dfa(*pk, ropts, pdfa, &perr);
				if (rc != 0)
					return fail(rc,
					            "patternProperties['" + *pk + "']: " + perr);
				if (dfa_accepts(pdfa, key)) {
					matched_pat = true;
					const JsonValue *pvs = resolve(*pat_p->find(*pk));
					if (!pvs)
						return err_rc_;
					if (pvs->is_bool() && !pvs->as_bool()) {
						allowed = false;
						return 0;
					}
				}
			}
		}
		if (matched_pat)
			return 0;
		const JsonValue *ap = m.find("additionalProperties");
		const bool has_props = mps && mps->is_object() && !mps->as_object().empty();
		const bool has_pat = pat_p && pat_p->is_object() && !pat_p->as_object().empty();
		if (ap) {
			if (ap->is_bool()) {
				allowed = ap->as_bool();
			} else if (ap->is_object()) {
				allowed = true;
				prop_s = ap;
			} else {
				return fail(-EINVAL,
				            "'additionalProperties' must be a boolean or schema");
			}
		} else {
			allowed = !has_props && !has_pat;
		}
		return 0;
	};

	std::vector<GrammarBuilder::Seq> alts;
	auto try_branch = [&](const std::vector<JsonValue> &parts) -> int {
		auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
		JsonValue arr = JsonValue::make_array();
		for (const JsonValue &p : parts)
			arr.push_back(p);
		(*combo)["allOf"] = std::move(arr);
		const JsonValue *cp = combo.get();
		owned_.push_back(std::move(combo));
		const JsonValue *merged = nullptr;
		bool bu = false;
		int rc = merge_all_of(*cp, merged, &bu);
		if (bu)
			return 0;
		if (rc != 0)
			return rc;
		if (is_forbid_contradiction(*merged, ikey("forbid")))
			return 0;
		uint32_t r = 0u;
		bool br_unsat = false;
		rc = try_compile_unsat(*merged, r, br_unsat);
		if (rc != 0)
			return rc;
		if (br_unsat)
			return 0;
		alts.push_back({GrammarBuilder::ref(r)});
		return 0;
	};

	auto emit_non_object_branch = [&]() -> int {
		const std::vector<std::string> outer_types = infer_schema_types(base);
		bool admits_non_obj = outer_types.empty();
		for (const std::string &t : outer_types)
			if (t != "object")
				admits_non_obj = true;
		if (!admits_non_obj)
			return 0;
		JsonValue non_obj = JsonValue::make_object();
		JsonValue nts = JsonValue::make_array();
		for (const char *t : {"null", "boolean", "number", "string", "array"})
			nts.push_back(JsonValue(t));
		non_obj["type"] = std::move(nts);
		std::vector<JsonValue> parts = {base, std::move(non_obj)};
		if (const JsonValue *extra = disc.has_object_type ? else_s : then_s)
			parts.push_back(*extra);
		return try_branch(parts);
	};

	if (disc.kind == IfDiscriminator::Kind::BoolTrue) {
		std::vector<JsonValue> parts = {base};
		if (then_s)
			parts.push_back(*then_s);
		int rc = try_branch(parts);
		if (rc != 0)
			return rc;
	} else if (disc.kind == IfDiscriminator::Kind::BoolFalse) {
		std::vector<JsonValue> parts = {base};
		if (else_s)
			parts.push_back(*else_s);
		int rc = try_branch(parts);
		if (rc != 0)
			return rc;
	} else if (disc.kind == IfDiscriminator::Kind::PropConstEnum) {
		/* Branch 1: (if ^ then) */
		{
			const JsonValue *m_then = nullptr;
			bool bu = false;
			int rc = merge_two(base, then_s, m_then, bu);
			if (rc != 0)
				return rc;
			if (!bu) {
				bool is_decl = false, is_req = false, allowed = true;
				const JsonValue *prop_s = nullptr;
				rc = merged_allows_key(*m_then, disc.prop_key, is_decl, is_req,
				                       prop_s, allowed);
				if (rc != 0)
					return rc;
				if (!allowed || disc.prop_vals.empty()) {
					if (!disc.prop_required) {
						JsonValue cond = JsonValue::make_object();
						cond["type"] = "object";
						JsonValue fa = JsonValue::make_array();
						fa.push_back(JsonValue(disc.prop_key));
						cond[ikey("forbid")] = std::move(fa);
						rc = try_branch({*m_then, std::move(cond)});
						if (rc != 0)
							return rc;
					}
				} else {
					JsonValue cond = JsonValue::make_object();
					cond["type"] = "object";
					JsonValue ps = JsonValue::make_object();
					JsonValue vs = JsonValue::make_object();
					if (disc.prop_vals.size() == 1u) {
						vs["const"] = disc.prop_vals[0];
					} else {
						JsonValue en = JsonValue::make_array();
						for (const JsonValue &v : disc.prop_vals)
							en.push_back(v);
						vs["enum"] = std::move(en);
					}
					if (!is_decl && prop_s && prop_s->is_object()) {
						JsonValue all = JsonValue::make_array();
						all.push_back(std::move(vs));
						all.push_back(*prop_s);
						JsonValue both = JsonValue::make_object();
						both["allOf"] = std::move(all);
						ps[disc.prop_key] = std::move(both);
					} else {
						ps[disc.prop_key] = std::move(vs);
					}
					cond["properties"] = std::move(ps);
					if (disc.prop_required) {
						JsonValue rq = JsonValue::make_array();
						rq.push_back(JsonValue(disc.prop_key));
						cond["required"] = std::move(rq);
					}
					if (is_implicitly_open_object(m_then))
						cond["additionalProperties"] = true;
					rc = try_branch({*m_then, std::move(cond)});
					if (rc != 0)
						return rc;
				}
			}
		}

		/* Branch 2a & 2b: (~if ^ else) */
		{
			const JsonValue *m_else = nullptr;
			bool bu = false;
			int rc = merge_two(base, else_s, m_else, bu);
			if (rc != 0)
				return rc;
			if (!bu) {
				bool is_decl = false, is_req = false, allowed = true;
				const JsonValue *prop_s = nullptr;
				rc = merged_allows_key(*m_else, disc.prop_key, is_decl, is_req,
				                       prop_s, allowed);
				if (rc != 0)
					return rc;
				if (allowed) {
					std::vector<const JsonValue *> excl_ptrs;
					excl_ptrs.reserve(disc.prop_vals.size());
					for (const JsonValue &v : disc.prop_vals)
						excl_ptrs.push_back(&v);
					const JsonValue *neg_prop = nullptr;
					bool neg_unsat = false;
					rc = negate_const_enum(prop_s, excl_ptrs, neg_prop,
					                       neg_unsat);
					if (rc != 0)
						return rc;
					if (!neg_unsat) {
						JsonValue cond = JsonValue::make_object();
						cond["type"] = "object";
						JsonValue ps = JsonValue::make_object();
						ps[disc.prop_key] = *neg_prop;
						cond["properties"] = std::move(ps);
						JsonValue rq = JsonValue::make_array();
						rq.push_back(JsonValue(disc.prop_key));
						cond["required"] = std::move(rq);
						if (is_implicitly_open_object(m_else))
							cond["additionalProperties"] = true;
						rc = try_branch({*m_else, std::move(cond)});
						if (rc != 0)
							return rc;
					}
				}
				if (disc.prop_required && !is_req) {
					JsonValue cond = JsonValue::make_object();
					cond["type"] = "object";
					JsonValue fa = JsonValue::make_array();
					fa.push_back(JsonValue(disc.prop_key));
					cond[ikey("forbid")] = std::move(fa);
					rc = try_branch({*m_else, std::move(cond)});
					if (rc != 0)
						return rc;
				}
			}
		}
		if (int rc = emit_non_object_branch(); rc != 0)
			return rc;
	} else { /* RequiredKeys */
		/* Branch 1: all req_keys present ^ then */
		{
			const JsonValue *m_then = nullptr;
			bool bu = false;
			int rc = merge_two(base, then_s, m_then, bu);
			if (rc != 0)
				return rc;
			if (!bu) {
				bool all_allowed = true;
				JsonValue cond = JsonValue::make_object();
				cond["type"] = "object";
				JsonValue rq = JsonValue::make_array();
				JsonValue add_ps = JsonValue::make_object();
				bool have_add_ps = false;
				for (const std::string &rk : disc.req_keys) {
					bool is_decl = false, is_req = false, allowed = true;
					const JsonValue *prop_s = nullptr;
					rc = merged_allows_key(*m_then, rk, is_decl, is_req, prop_s,
					                       allowed);
					if (rc != 0)
						return rc;
					if (!allowed) {
						all_allowed = false;
						break;
					}
					rq.push_back(JsonValue(rk));
					if (!is_decl) {
						add_ps[rk] =
							prop_s ? *prop_s : JsonValue::make_object();
						have_add_ps = true;
					}
				}
				if (all_allowed) {
					cond["required"] = std::move(rq);
					if (have_add_ps) {
						cond["properties"] = std::move(add_ps);
						if (is_implicitly_open_object(m_then))
							cond["additionalProperties"] = true;
					}
					rc = try_branch({*m_then, std::move(cond)});
					if (rc != 0)
						return rc;
				}
			}
		}
		/* Disjoint ~if branches: req_keys[0..j-1] present, req_keys[j] absent ^ else */
		{
			const JsonValue *m_else = nullptr;
			bool bu = false;
			int rc = merge_two(base, else_s, m_else, bu);
			if (rc != 0)
				return rc;
			if (!bu) {
				for (size_t j = 0u; j < disc.req_keys.size(); j++) {
					bool branch_ok = true;
					bool j_decl = false, j_req = false, j_allowed = true;
					const JsonValue *j_ps = nullptr;
					rc = merged_allows_key(*m_else, disc.req_keys[j], j_decl,
					                       j_req, j_ps, j_allowed);
					if (rc != 0)
						return rc;
					if (j_req)
						continue;
					JsonValue cond = JsonValue::make_object();
					cond["type"] = "object";
					JsonValue fa = JsonValue::make_array();
					fa.push_back(JsonValue(disc.req_keys[j]));
					cond[ikey("forbid")] = std::move(fa);
					if (j > 0u) {
						JsonValue rq = JsonValue::make_array();
						JsonValue add_ps = JsonValue::make_object();
						bool have_add_ps = false;
						for (size_t t = 0u; t < j; t++) {
							bool is_decl = false, is_req = false,
							     allowed = true;
							const JsonValue *prop_s = nullptr;
							rc = merged_allows_key(
								*m_else, disc.req_keys[t], is_decl,
								is_req, prop_s, allowed);
							if (rc != 0)
								return rc;
							if (!allowed) {
								branch_ok = false;
								break;
							}
							rq.push_back(JsonValue(disc.req_keys[t]));
							if (!is_decl) {
								add_ps[disc.req_keys[t]] =
									prop_s ? *prop_s
									       : JsonValue::
											 make_object();
								have_add_ps = true;
							}
						}
						cond["required"] = std::move(rq);
						if (have_add_ps) {
							cond["properties"] = std::move(add_ps);
							if (is_implicitly_open_object(m_else))
								cond["additionalProperties"] = true;
						}
					}
					if (branch_ok) {
						rc = try_branch({*m_else, std::move(cond)});
						if (rc != 0)
							return rc;
					}
				}
			}
		}
		if (int rc = emit_non_object_branch(); rc != 0)
			return rc;
	}

	if (nullable)
		alts.push_back(b_.literal("null"));
	if (alts.empty())
		return fail_unsat("no 'if'/'then'/'else' branch can be satisfied");
	if (alts.size() == 1u && alts[0].size() == 1u && alts[0][0].kind == GElemKind::Ref) {
		out_rule = alts[0][0].arg;
		return 0;
	}
	out_rule = b_.alt_rule(std::move(alts));
	b_.mark_union(out_rule);
	return 0;
}

} /* namespace cinder */
