/*
 * Cinder: text/grammar/schema_merge.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cerrno>
#include <set>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::merge_all_of(const JsonValue &schema, const JsonValue *&merged,
                                     bool *unsatisfiable)
{
	if (auto it = merge_memo_.find(&schema); it != merge_memo_.end()) {
		merged = it->second; /* shared definitions merge once */
		return 0;
	}
	if (merge_depth_ >= 32u)
		return fail(-EINVAL, "cyclic or too deeply nested 'allOf'/'$ref'");
	if (++merge_count_ > 4096u)
		return fail(-ENOTSUP,
		            "JSON schema too complex: more than 4096 'allOf'/'$ref' merges");
	struct DepthGuard {
		uint32_t &d;
		explicit DepthGuard(uint32_t &x) : d(x)
		{
			d++;
		}
		~DepthGuard()
		{
			d--;
		}
	} guard(merge_depth_);
	auto unsat = [&](const std::string &msg) {
		if (unsatisfiable) {
			*unsatisfiable = true;
			return -EINVAL;
		}
		return fail_unsat(msg);
	};

	/* Property order: the referenced base first, then the extending siblings, then allOf entries. */
	std::vector<const JsonValue *> parts;
	if (const JsonValue *r = schema.find("$ref")) {
		if (!r->is_string())
			return fail(-EINVAL, "$ref must be a string");
		const JsonValue *t = lookup_pointer(r->as_string());
		if (!t)
			return err_rc_;
		parts.push_back(t);
	}
	{
		JsonValue self = JsonValue::make_object();
		for (const std::string *k : schema.ordered_keys()) {
			if (*k != "allOf" && *k != "$ref")
				self[*k] = *schema.find(*k);
		}
		owned_.push_back(std::make_unique<JsonValue>(std::move(self)));
		parts.push_back(owned_.back().get());
	}
	if (const JsonValue *all = schema.find("allOf")) {
		if (!all->is_array() || all->as_array().empty())
			return fail(-EINVAL, "'allOf' must be a non-empty array");
		for (const JsonValue &s : all->as_array())
			parts.push_back(&s);
	}

	auto m = std::make_unique<JsonValue>(JsonValue::make_object());
	JsonValue props = JsonValue::make_object();
	JsonValue pat_props = JsonValue::make_object();
	JsonValue dep_req = JsonValue::make_object();
	std::vector<std::string> required, types;
	std::vector<JsonValue> lits;
	const std::string k_forbid = ikey("forbid");
	const std::string k_excl_str = ikey("excl_str");
	const std::string k_excl_sub = ikey("excl_sub");
	JsonValue merged_forbid = JsonValue::make_array();
	JsonValue merged_excl_str = JsonValue::make_array();
	JsonValue merged_excl_sub = JsonValue::make_array();
	bool have_props = false, have_pat_props = false, have_dep_req = false, have_types = false,
	     have_lits = false;
	size_t n_nullable = 0u, n_null_restricting = 0u;

	for (const JsonValue *p0 : parts) {
		const JsonValue *p = resolve(*p0);
		if (!p)
			return err_rc_;
		if (p->is_bool()) {
			if (!p->as_bool())
				return unsat("'allOf' contains a false schema");
			continue;
		}
		if (!p->is_object())
			return fail(-EINVAL, "'allOf' entries must be schemas");
		if (p->find("allOf") || p->find("$ref")) {
			const JsonValue *inner = nullptr;
			int rc = merge_all_of(*p, inner, unsatisfiable);
			if (rc != 0)
				return rc;
			p = inner;
		}
		/* Draft-4 boolean exclusive flags belong to their own bound: fold them in before bounds are merged. */
		const JsonValue *xmin = p->find("exclusiveMinimum"),
				*xmax = p->find("exclusiveMaximum");
		if ((xmin && xmin->is_bool()) || (xmax && xmax->is_bool())) {
			auto norm = std::make_unique<JsonValue>(JsonValue::make_object());
			for (const std::string *k : p->ordered_keys()) {
				if (*k != "minimum" && *k != "maximum" &&
				    *k != "exclusiveMinimum" && *k != "exclusiveMaximum")
					(*norm)[*k] = *p->find(*k);
			}
			auto fold = [&](const char *bound, const char *excl, const JsonValue *x) {
				const JsonValue *b = p->find(bound);
				if (x && !x->is_bool())
					(*norm)[excl] = *x;
				if (b)
					(*norm)[(x && x->is_bool() && x->as_bool()) ? excl
					                                            : bound] = *b;
			};
			fold("minimum", "exclusiveMinimum", xmin);
			fold("maximum", "exclusiveMaximum", xmax);
			p = norm.get();
			owned_.push_back(std::move(norm));
		}
		const bool part_nullable =
			p->find("nullable") && p->find("nullable")->as_bool(false);
		if (p->find("type") || p->find("enum") || p->find("const")) {
			n_null_restricting++;
			n_nullable += part_nullable ? 1u : 0u;
		}
		if (p->find("const") || p->find("enum")) {
			std::vector<JsonValue> part_lits;
			if (const JsonValue *c = p->find("const")) {
				part_lits.push_back(*c);
			}
			if (const JsonValue *en = p->find("enum")) {
				if (!en->is_array() || en->as_array().empty())
					return fail(-EINVAL, "'enum' must be a non-empty array");
				if (p->find("const")) {
					std::vector<JsonValue> inter;
					for (const JsonValue &lv : part_lits) {
						for (const JsonValue &ev : en->as_array()) {
							if (json_values_equal(lv, ev)) {
								inter.push_back(lv);
								break;
							}
						}
					}
					part_lits = std::move(inter);
				} else {
					for (const JsonValue &ev : en->as_array())
						part_lits.push_back(ev);
				}
			}
			if (part_nullable)
				part_lits.push_back(JsonValue(nullptr));
			if (!have_lits) {
				lits = std::move(part_lits);
				have_lits = true;
			} else {
				std::vector<JsonValue> inter;
				for (const JsonValue &a : lits) {
					for (const JsonValue &b : part_lits) {
						if (json_values_equal(a, b)) {
							inter.push_back(a);
							break;
						}
					}
				}
				lits = std::move(inter);
			}
			if (lits.empty())
				return unsat(
					"'allOf' const/enum constraints can never be satisfied");
		}
		for (const std::string *k : p->ordered_keys()) {
			const JsonValue &v = *p->find(*k);
			const JsonValue *cur = m->find(*k);
			if (*k == "const" || *k == "enum") {
				continue;
			} else if (*k == k_forbid && v.is_array()) {
				for (const JsonValue &x : v.as_array())
					merged_forbid.push_back(x);
			} else if (*k == k_excl_str && v.is_array()) {
				for (const JsonValue &x : v.as_array())
					merged_excl_str.push_back(x);
			} else if (*k == k_excl_sub && v.is_array()) {
				for (const JsonValue &x : v.as_array())
					merged_excl_sub.push_back(x);
			} else if (*k == "properties" && v.is_object()) {
				have_props = true;
				for (const std::string *pk : v.ordered_keys()) {
					if (const JsonValue *prev = props.find(*pk)) {
						/* Declared in several parts: the value must satisfy all of them. */
						JsonValue arr = JsonValue::make_array();
						arr.push_back(*prev);
						arr.push_back(*v.find(*pk));
						JsonValue both = JsonValue::make_object();
						both["allOf"] = std::move(arr);
						props[*pk] = std::move(both);
					} else {
						props[*pk] = *v.find(*pk);
					}
				}
			} else if (*k == "patternProperties" && v.is_object()) {
				have_pat_props = true;
				for (const std::string *pk : v.ordered_keys()) {
					if (const JsonValue *prev = pat_props.find(*pk)) {
						JsonValue arr = JsonValue::make_array();
						arr.push_back(*prev);
						arr.push_back(*v.find(*pk));
						JsonValue both = JsonValue::make_object();
						both["allOf"] = std::move(arr);
						pat_props[*pk] = std::move(both);
					} else {
						pat_props[*pk] = *v.find(*pk);
					}
				}
			} else if (*k == "dependentRequired" && v.is_object()) {
				have_dep_req = true;
				for (const std::string *tk : v.ordered_keys()) {
					const JsonValue *deps = v.find(*tk);
					if (!deps || !deps->is_array())
						return fail(-EINVAL, "'dependentRequired' entries "
						                     "must be arrays of strings");
					JsonValue &dst_arr = dep_req[*tk];
					if (!dst_arr.is_array())
						dst_arr = JsonValue::make_array();
					for (const JsonValue &d : deps->as_array()) {
						if (!d.is_string())
							return fail(-EINVAL,
							            "'dependentRequired' entries "
							            "must be arrays of strings");
						bool dup = false;
						for (const JsonValue &ex : dst_arr.as_array())
							if (ex.is_string() &&
							    ex.as_string() == d.as_string())
								dup = true;
						if (!dup)
							dst_arr.push_back(d);
					}
				}
			} else if (*k == "propertyNames") {
				if (!cur) {
					(*m)[*k] = v;
				} else if ((cur->is_bool() && !cur->as_bool()) ||
				           (v.is_bool() && !v.as_bool())) {
					(*m)[*k] = JsonValue(false);
				} else if (cur->is_bool() && cur->as_bool()) {
					(*m)[*k] = v;
				} else if (v.is_bool() && v.as_bool()) {
					/* keep *cur */
				} else {
					JsonValue arr = JsonValue::make_array();
					arr.push_back(*cur);
					arr.push_back(v);
					JsonValue both = JsonValue::make_object();
					both["allOf"] = std::move(arr);
					(*m)[*k] = std::move(both);
				}
			} else if (*k == "required" && v.is_array()) {
				for (const JsonValue &r : v.as_array()) {
					if (r.is_string() &&
					    std::find(required.begin(), required.end(),
					              r.as_string()) == required.end())
						required.push_back(r.as_string());
				}
			} else if (*k == "type") {
				std::vector<std::string> ts = schema_types(v);
				if (part_nullable &&
				    std::find(ts.begin(), ts.end(), "null") == ts.end())
					ts.push_back("null");
				if (!have_types) {
					types = std::move(ts);
					have_types = true;
				} else {
					std::vector<std::string> inter;
					for (const std::string &a : types) {
						for (const std::string &b : ts) {
							std::string keep;
							if (a == b)
								keep = a;
							else if ((a == "integer" &&
							          b == "number") ||
							         (a == "number" && b == "integer"))
								keep = "integer";
							if (!keep.empty() &&
							    std::find(inter.begin(), inter.end(),
							              keep) == inter.end())
								inter.push_back(keep);
						}
					}
					types = std::move(inter);
				}
				if (types.empty())
					return unsat(
						"'allOf' type constraints can never be satisfied");
			} else if (*k == "additionalProperties") {
				if (!cur || (v.is_bool() && !v.as_bool()))
					(*m)[*k] = v;
				else if (cur->is_object() && v.is_object() &&
				         json_stringify(*cur) != json_stringify(v))
					return fail(-ENOTSUP,
					            "'allOf' with different 'additionalProperties' "
					            "schemas is not supported");
			} else if (*k == "minContains" || *k == "maxContains") {
				int64_t tmp = 0;
				if (!parse_nonneg_int(v, tmp))
					return fail(-EINVAL,
					            "'" + *k + "' must be a non-negative integer");
				if (!p->find("contains"))
					continue;
				if (!cur || !cur->is_number() ||
				    (is_lower_bound_key(*k) ? v.as_double() > cur->as_double()
				                            : v.as_double() < cur->as_double()))
					(*m)[*k] = v;
			} else if ((*k == "then" || *k == "else") && !p->find("if")) {
				continue;
			} else if ((is_lower_bound_key(*k) || is_upper_bound_key(*k)) &&
			           v.is_number()) {
				/* Tightest bound wins. */
				if (!cur || !cur->is_number() ||
				    (is_lower_bound_key(*k) ? v.as_double() > cur->as_double()
				                            : v.as_double() < cur->as_double()))
					(*m)[*k] = v;
			} else if (*k == "allOf" || *k == "$ref" || *k == "nullable" ||
			           is_annotation_key(*k)) {
				continue;
			} else if (!cur) {
				(*m)[*k] = v;
			} else if (json_stringify(*cur) != json_stringify(v)) {
				return fail(-ENOTSUP, "'allOf' with conflicting '" + *k +
				                              "' is not supported");
			}
		}
		if (p->find("contains") && !p->find("minContains")) {
			const JsonValue *cur_mc = m->find("minContains");
			if (!cur_mc || !cur_mc->is_number() || 1.0 > cur_mc->as_double())
				(*m)["minContains"] = JsonValue(int64_t{1});
		}
	}
	if (have_types) {
		if (types.size() == 1u) {
			(*m)["type"] = types[0];
		} else {
			JsonValue t = JsonValue::make_array();
			for (const std::string &s : types)
				t.push_back(JsonValue(s));
			(*m)["type"] = std::move(t);
		}
	} else if (n_nullable > 0u && n_nullable == n_null_restricting) {
		(*m)["nullable"] = true;
	}
	if (have_props)
		(*m)["properties"] = std::move(props);
	if (have_pat_props)
		(*m)["patternProperties"] = std::move(pat_props);
	if (have_dep_req)
		(*m)["dependentRequired"] = std::move(dep_req);
	if (!required.empty()) {
		JsonValue req = JsonValue::make_array();
		for (auto &r : required)
			req.push_back(JsonValue(r));
		(*m)["required"] = std::move(req);
	}
	if (have_lits) {
		if (have_types) {
			std::vector<JsonValue> kept;
			for (const JsonValue &v : lits)
				if (json_value_has_type(v, types))
					kept.push_back(v);
			lits = std::move(kept);
			if (lits.empty())
				return unsat(
					"'allOf' const/enum has no value of the merged 'type'");
		}
		if (lits.size() == 1u) {
			(*m)["const"] = lits[0];
		} else {
			JsonValue en = JsonValue::make_array();
			for (const JsonValue &v : lits)
				en.push_back(v);
			(*m)["enum"] = std::move(en);
		}
	}
	if (!merged_forbid.as_array().empty())
		(*m)[k_forbid] = std::move(merged_forbid);
	if (!merged_excl_str.as_array().empty())
		(*m)[k_excl_str] = std::move(merged_excl_str);
	if (!merged_excl_sub.as_array().empty())
		(*m)[k_excl_sub] = std::move(merged_excl_sub);
	merged = m.get();
	merge_memo_.emplace(&schema, merged);
	owned_.push_back(std::move(m));
	return 0;
}

} /* namespace cinder */
