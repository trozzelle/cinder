/*
 * Cinder: text/grammar/schema_object.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <map>
#include <set>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::compile_object(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	constexpr int64_t kMaxObjPropBound = 32;
	constexpr size_t kMaxPatternProps = 8u;
	constexpr size_t kMaxDepProps = 16u;

	const JsonValue *props = schema.find("properties");
	if (props && !props->is_object())
		return fail(-EINVAL, "'properties' must be an object");
	std::vector<std::string> required;
	if (const JsonValue *req = schema.find("required")) {
		if (!req->is_array())
			return fail(-EINVAL, "'required' must be an array");
		for (const JsonValue &r : req->as_array()) {
			if (!r.is_string())
				return fail(-EINVAL, "'required' entries must be strings");
			if (std::find(required.begin(), required.end(), r.as_string()) ==
			    required.end())
				required.push_back(r.as_string());
		}
	}

	int64_t min_props = 0, max_props = -1;
	if (const JsonValue *v = schema.find("minProperties")) {
		if (!parse_nonneg_int(*v, min_props))
			return fail(-EINVAL, "'minProperties' must be a non-negative integer");
	}
	if (const JsonValue *v = schema.find("maxProperties")) {
		if (!parse_nonneg_int(*v, max_props))
			return fail(-EINVAL, "'maxProperties' must be a non-negative integer");
	}
	if (max_props >= 0 && max_props < min_props)
		return fail_unsat("'maxProperties' is smaller than 'minProperties'");
	if (min_props > kMaxObjPropBound || max_props > kMaxObjPropBound)
		return fail(-ENOTSUP, "object property count bounds above 32 are not supported");
	const bool has_max_props = max_props >= 0;

	/* Parse patternProperties (up to 8 regex-keyed schemas). */
	struct PatProp {
		std::string pattern;
		const JsonValue *val_schema = nullptr;
		RegexDfa raw_dfa;
		RegexDfa eff_dfa;
	};
	std::vector<PatProp> pat_props;
	if (const JsonValue *pp = schema.find("patternProperties")) {
		if (!pp->is_object())
			return fail(-EINVAL, "'patternProperties' must be an object");
		if (pp->as_object().size() > kMaxPatternProps)
			return fail(
				-ENOTSUP,
				"'patternProperties' with more than 8 patterns is not supported");
		RegexCompileOptions ropts;
		ropts.json_string = true;
		ropts.anchored = false;
		for (const std::string *pk : pp->ordered_keys()) {
			PatProp entry;
			entry.pattern = *pk;
			entry.val_schema = pp->find(*pk);
			std::string rerr;
			int rc = compile_regex_to_dfa(*pk, ropts, entry.raw_dfa, &rerr);
			if (rc != 0)
				return fail(rc, "patternProperties['" + *pk + "']: " + rerr);
			pat_props.push_back(std::move(entry));
		}
	}
	const bool has_pat_props = !pat_props.empty();

	/* Parse propertyNames sub-schema. */
	bool has_pn = false, pn_empty = false;
	RegexDfa pn_dfa;
	const JsonValue *pn_direct_str = nullptr;
	if (const JsonValue *pn_raw = schema.find("propertyNames")) {
		const JsonValue *pn = resolve(*pn_raw);
		if (!pn)
			return err_rc_;
		if (pn->is_object() && (pn->find("allOf") || pn->find("$ref"))) {
			bool pu = false;
			int rc = merge_all_of(*pn, pn, &pu);
			if (pu) {
				has_pn = true;
				pn_empty = true;
				pn = nullptr;
			} else if (rc != 0) {
				return rc;
			}
		}
		if (pn) {
			has_pn = true;
			std::string rerr;
			int rc =
				compile_string_subschema_to_dfa(*pn, 256u, pn_dfa, pn_empty, &rerr);
			if (rc == -E2BIG && !has_pat_props &&
			    (!props || props->as_object().empty()) &&
			    !schema.find(ikey("forbid")) && pn->is_object() &&
			    !pn->find("pattern") && !pn->find("enum") && !pn->find("const") &&
			    !pn->find("anyOf") && !pn->find("oneOf")) {
				/* Large length-only propertyNames with no properties/patternProperties. */
				pn_direct_str = pn;
				rc = 0;
			}
			if (rc != 0)
				return fail(rc, "propertyNames: " + rerr);
		}
	}

	const bool has_props = props && !props->as_object().empty();
	bool allow_addl = !has_props && !has_pat_props;
	const JsonValue *addl_schema = nullptr;
	if (const JsonValue *ap = schema.find("additionalProperties")) {
		if (ap->is_bool()) {
			allow_addl = ap->as_bool();
		} else if (ap->is_object()) {
			allow_addl = true;
			addl_schema = ap;
		} else {
			return fail(-EINVAL, "'additionalProperties' must be a boolean or schema");
		}
	} else if (const JsonValue *up = schema.find("unevaluatedProperties");
	           up && up->is_bool()) {
		allow_addl = up->as_bool();
	}

	std::vector<std::string> forbidden_names;
	if (const JsonValue *fb = schema.find(ikey("forbid")); fb && fb->is_array()) {
		for (const JsonValue &x : fb->as_array())
			if (x.is_string() &&
			    std::find(forbidden_names.begin(), forbidden_names.end(),
			              x.as_string()) == forbidden_names.end())
				forbidden_names.push_back(x.as_string());
	}

	std::vector<const std::string *> raw_keys;
	if (has_props)
		raw_keys = props->ordered_keys();
	std::map<std::string, size_t> raw_key_idx;
	for (size_t i = 0u; i < raw_keys.size(); i++)
		raw_key_idx[*raw_keys[i]] = i;

	for (const std::string &r : required) {
		if (raw_key_idx.find(r) == raw_key_idx.end())
			return fail(-ENOTSUP, "required property '" + r +
			                              "' is not declared in 'properties'");
	}

	std::vector<uint8_t> raw_req(raw_keys.size(), 0u);
	std::vector<uint8_t> raw_forbid(raw_keys.size(), 0u);
	for (const std::string &r : required)
		raw_req[raw_key_idx[r]] = 1u;
	std::vector<const JsonValue *> raw_prop_schemas(raw_keys.size(), nullptr);
	for (size_t i = 0u; i < raw_keys.size(); i++) {
		const std::string &k = *raw_keys[i];
		if (std::find(forbidden_names.begin(), forbidden_names.end(), k) !=
		    forbidden_names.end()) {
			if (raw_req[i])
				return fail_unsat("required property '" + k + "' is forbidden");
			raw_forbid[i] = 1u;
		}
		if (has_pn && !pn_direct_str && (pn_empty || !dfa_accepts(pn_dfa, k))) {
			if (raw_req[i])
				return fail_unsat("required property '" + k +
				                  "' violates 'propertyNames'");
			raw_forbid[i] = 1u;
		}
		const JsonValue *prop_val = props->find(k);
		std::vector<const JsonValue *> matched_pats;
		for (const PatProp &pp : pat_props) {
			if (dfa_accepts(pp.raw_dfa, k))
				matched_pats.push_back(pp.val_schema);
		}
		bool val_unsat = false;
		if (matched_pats.empty()) {
			const JsonValue *rpv = resolve(*prop_val);
			if (!rpv)
				return err_rc_;
			if (rpv->is_bool() && !rpv->as_bool()) {
				val_unsat = true;
			} else if (rpv->is_object() && (rpv->find("allOf") || rpv->find("$ref"))) {
				int rc = merge_all_of(*rpv, raw_prop_schemas[i], &val_unsat);
				if (rc != 0 && !val_unsat)
					return rc;
			} else {
				raw_prop_schemas[i] = prop_val;
			}
		} else {
			auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
			JsonValue arr = JsonValue::make_array();
			arr.push_back(*prop_val);
			for (const JsonValue *ps : matched_pats)
				arr.push_back(*ps);
			(*combo)["allOf"] = std::move(arr);
			const JsonValue *cp = combo.get();
			owned_.push_back(std::move(combo));
			int rc = merge_all_of(*cp, raw_prop_schemas[i], &val_unsat);
			if (rc != 0 && !val_unsat)
				return rc;
		}
		if (!raw_forbid[i] && !val_unsat && raw_prop_schemas[i]) {
			const GrammarBuilder::Snapshot snap = b_.snapshot();
			auto saved_refs = ref_rules_;
			uint32_t tmp_r = 0u;
			int rc = try_compile_unsat(*raw_prop_schemas[i], tmp_r, val_unsat);
			b_.restore(snap);
			ref_rules_ = std::move(saved_refs);
			if (rc != 0)
				return rc;
		}
		if (val_unsat) {
			if (raw_req[i])
				return fail_unsat("required property '" + k +
				                  "' cannot be satisfied");
			raw_forbid[i] = 1u;
		}
	}

	/* Parse dependentRequired, compute transitive closure, propagate required & forbidden. */
	std::vector<std::vector<uint8_t>> dep_mat;
	bool has_dep_raw = false;
	if (const JsonValue *dr = schema.find("dependentRequired")) {
		if (!dr->is_object())
			return fail(-EINVAL, "'dependentRequired' must be an object");
		dep_mat.assign(raw_keys.size(), std::vector<uint8_t>(raw_keys.size(), 0u));
		std::set<std::string> mentioned;
		for (const std::string *tk : dr->ordered_keys()) {
			const JsonValue *arr = dr->find(*tk);
			if (!arr || !arr->is_array())
				return fail(
					-EINVAL,
					"'dependentRequired' entries must be arrays of strings");
			if (arr->as_array().empty())
				continue;
			auto tit = raw_key_idx.find(*tk);
			if (tit == raw_key_idx.end())
				return fail(-ENOTSUP, "'dependentRequired' trigger '" + *tk +
				                              "' is not declared in 'properties'");
			mentioned.insert(*tk);
			for (const JsonValue &dv : arr->as_array()) {
				if (!dv.is_string())
					return fail(-EINVAL, "'dependentRequired' entries must be "
					                     "arrays of strings");
				auto dit = raw_key_idx.find(dv.as_string());
				if (dit == raw_key_idx.end())
					return fail(-ENOTSUP,
					            "'dependentRequired' target '" +
					                    dv.as_string() +
					                    "' is not declared in 'properties'");
				mentioned.insert(dv.as_string());
				if (tit->second != dit->second) {
					dep_mat[tit->second][dit->second] = 1u;
					has_dep_raw = true;
				}
			}
		}
		if (mentioned.size() > kMaxDepProps)
			return fail(-ENOTSUP, "'dependentRequired' with more than 16 properties is "
			                      "not supported");
		if (has_dep_raw) {
			const size_t n = raw_keys.size();
			for (size_t w = 0u; w < n; w++)
				for (size_t u = 0u; u < n; u++)
					if (dep_mat[u][w])
						for (size_t v = 0u; v < n; v++)
							if (dep_mat[w][v] && u != v)
								dep_mat[u][v] = 1u;
			for (size_t u = 0u; u < n; u++) {
				if (!raw_req[u])
					continue;
				for (size_t v = 0u; v < n; v++)
					if (dep_mat[u][v])
						raw_req[v] = 1u;
			}
			for (size_t v = 0u; v < n; v++) {
				if (!raw_forbid[v])
					continue;
				for (size_t u = 0u; u < n; u++)
					if (dep_mat[u][v])
						raw_forbid[u] = 1u;
			}
			for (size_t u = 0u; u < n; u++) {
				if (raw_req[u] && raw_forbid[u])
					return fail_unsat("object 'dependentRequired' constraints "
					                  "can never be satisfied");
			}
		}
	}
	std::vector<const std::string *> keys;
	std::vector<uint8_t> key_req;
	std::vector<size_t> orig_idx;
	for (size_t i = 0u; i < raw_keys.size(); i++) {
		if (raw_forbid[i])
			continue;
		keys.push_back(raw_keys[i]);
		key_req.push_back(raw_req[i]);
		orig_idx.push_back(i);
	}

	/* Build active optional dependency bitmask tables (<= 16 participating optional keys). */
	std::vector<int> dep_bit(keys.size(), -1);
	std::vector<uint16_t> must_on_take(keys.size(), 0u);
	std::vector<uint16_t> forbid_on_skip(keys.size(), 0u);
	size_t n_dep_bits = 0u;
	if (has_dep_raw) {
		std::vector<uint8_t> active_part(keys.size(), 0u);
		for (size_t i = 0u; i < keys.size(); i++) {
			if (key_req[i])
				continue;
			for (size_t j = 0u; j < keys.size(); j++) {
				if (key_req[j] || i == j)
					continue;
				if (dep_mat[orig_idx[i]][orig_idx[j]]) {
					active_part[i] = 1u;
					active_part[j] = 1u;
				}
			}
		}
		for (size_t i = 0u; i < keys.size(); i++) {
			if (active_part[i]) {
				if (n_dep_bits >= kMaxDepProps)
					return fail(-ENOTSUP, "'dependentRequired' with more than "
					                      "16 properties is not supported");
				dep_bit[i] = static_cast<int>(n_dep_bits++);
			}
		}
		for (size_t i = 0u; i < keys.size(); i++) {
			for (size_t j = i + 1u; j < keys.size(); j++) {
				if (dep_bit[j] < 0)
					continue;
				if (dep_mat[orig_idx[i]][orig_idx[j]])
					must_on_take[i] |= static_cast<uint16_t>(1u << dep_bit[j]);
				if (dep_mat[orig_idx[j]][orig_idx[i]])
					forbid_on_skip[i] |=
						static_cast<uint16_t>(1u << dep_bit[j]);
			}
		}
	}
	const bool has_dep = n_dep_bits > 0u;

	const GElem ws = b_.json_ws();
	GrammarBuilder::Seq sep{ws, b_.byte(','), ws};

	/* Compile active declared property values (intersecting with any matching patternProperties). */
	std::vector<GrammarBuilder::Seq> kv(keys.size());
	for (size_t i = 0u; i < keys.size(); i++) {
		uint32_t vr = 0u;
		int rc = compile(*raw_prop_schemas[orig_idx[i]], vr);
		if (rc != 0)
			return rc;
		b_.append_literal(kv[i], escape_json_string(*keys[i]));
		kv[i].push_back(ws);
		kv[i].push_back(b_.byte(':'));
		kv[i].push_back(ws);
		kv[i].push_back(GrammarBuilder::ref(vr));
	}

	/* Build extra entries: patternProperties + additionalProperties, all pairwise disjoint and excluding declared/forbidden keys. */
	std::vector<std::string> excl_names;
	for (const std::string *k : raw_keys)
		excl_names.push_back(*k);
	for (const std::string &fk : forbidden_names)
		if (std::find(excl_names.begin(), excl_names.end(), fk) == excl_names.end())
			excl_names.push_back(fk);

	std::vector<GrammarBuilder::Seq> extra_alts;
	if (!pn_empty) {
		RegexDfa excl_dfa;
		const bool need_dfa_path = has_pat_props || (has_pn && !pn_direct_str);
		if (need_dfa_path && !excl_names.empty()) {
			std::string rerr;
			int rc = dfa_from_literals(excl_names, 512u, excl_dfa, &rerr);
			if (rc != 0)
				return fail(rc, rerr);
		}

		if (has_pat_props) {
			for (PatProp &pp : pat_props) {
				RegexDfa d = pp.raw_dfa;
				std::string rerr;
				if (has_pn) {
					RegexDfa inter;
					bool emp = false;
					int rc = dfa_binary_op(d, pn_dfa, DfaBinOp::And, 256u,
					                       inter, &emp, "", &rerr);
					if (rc != 0)
						return fail(rc, rerr);
					d = std::move(inter);
				}
				if (!d.trans.empty() && !excl_dfa.trans.empty()) {
					RegexDfa diff;
					bool emp = false;
					int rc = dfa_binary_op(d, excl_dfa, DfaBinOp::Diff, 256u,
					                       diff, &emp, "", &rerr);
					if (rc != 0)
						return fail(rc, rerr);
					d = std::move(diff);
				}
				pp.eff_dfa = std::move(d);
			}
			/* Check pairwise overlap among effective patternProperties DFAs. */
			for (size_t i = 0u; i < pat_props.size(); i++) {
				if (pat_props[i].eff_dfa.trans.empty())
					continue;
				for (size_t j = i + 1u; j < pat_props.size(); j++) {
					if (pat_props[j].eff_dfa.trans.empty())
						continue;
					bool empty_inter = false;
					std::string rerr;
					int rc = dfa_is_empty_intersection(
						pat_props[i].eff_dfa, pat_props[j].eff_dfa, 256u,
						empty_inter, &rerr);
					if (rc != 0)
						return fail(rc, rerr);
					if (!empty_inter) {
						if (json_stringify(*pat_props[i].val_schema) ==
						    json_stringify(*pat_props[j].val_schema)) {
							/* Identical schemas: subtract i from j to keep branches disjoint. */
							RegexDfa diff;
							bool emp = false;
							rc = dfa_binary_op(pat_props[j].eff_dfa,
							                   pat_props[i].eff_dfa,
							                   DfaBinOp::Diff, 256u,
							                   diff, &emp, "", &rerr);
							if (rc != 0)
								return fail(rc, rerr);
							pat_props[j].eff_dfa = std::move(diff);
						} else {
							return fail(
								-ENOTSUP,
								"overlapping 'patternProperties' "
								"patterns '" +
									pat_props[i].pattern +
									"' and '" +
									pat_props[j].pattern +
									"' are not supported");
						}
					}
				}
			}
			for (const PatProp &pp : pat_props) {
				if (pp.eff_dfa.trans.empty())
					continue;
				/* patternProperties value schema `false` forbids keys matching the pattern. */
				const JsonValue *pv = resolve(*pp.val_schema);
				if (!pv)
					return err_rc_;
				bool pv_unsat = false;
				if (pv->is_object() && (pv->find("allOf") || pv->find("$ref"))) {
					int rc = merge_all_of(*pv, pv, &pv_unsat);
					if (pv_unsat)
						continue;
					if (rc != 0)
						return rc;
				}
				if (pv->is_bool() && !pv->as_bool())
					continue;
				uint32_t vr = 0u;
				int rc = try_compile_unsat(*pv, vr, pv_unsat);
				if (rc != 0)
					return rc;
				if (pv_unsat)
					continue;
				uint32_t key_body = 0u;
				std::string rerr;
				rc = emit_regex_dfa(b_, pp.eff_dfa, true, key_body, &rerr);
				if (rc != 0)
					return fail(rc, rerr);
				extra_alts.push_back({b_.byte('"'), GrammarBuilder::ref(key_body),
				                      b_.byte('"'), ws, b_.byte(':'), ws,
				                      GrammarBuilder::ref(vr)});
			}
		}

		if (allow_addl) {
			uint32_t av = 0u;
			bool addl_unsat = false;
			if (addl_schema) {
				int rc = try_compile_unsat(*addl_schema, av, addl_unsat);
				if (rc != 0)
					return rc;
			} else {
				av = b_.json_value_rule();
			}
			if (!addl_unsat && !need_dfa_path) {
				if (pn_direct_str) {
					GrammarBuilder::Seq ks;
					int rc = compile_string(*pn_direct_str, ks);
					if (rc != 0)
						return rc;
					ks.push_back(ws);
					ks.push_back(b_.byte(':'));
					ks.push_back(ws);
					ks.push_back(GrammarBuilder::ref(av));
					extra_alts.push_back(std::move(ks));
				} else {
					const uint32_t key_rule =
						excl_names.empty()
							? b_.json_string_rule()
							: b_.json_string_excluding_rule(excl_names);
					extra_alts.push_back({GrammarBuilder::ref(key_rule), ws,
					                      b_.byte(':'), ws,
					                      GrammarBuilder::ref(av)});
				}
			} else if (!addl_unsat) {
				RegexDfa addl_dfa = has_pn ? pn_dfa : dfa_any_string();
				std::string rerr;
				if (!excl_dfa.trans.empty()) {
					RegexDfa diff;
					bool emp = false;
					int rc = dfa_binary_op(addl_dfa, excl_dfa, DfaBinOp::Diff,
					                       256u, diff, &emp, "", &rerr);
					if (rc != 0)
						return fail(rc, rerr);
					addl_dfa = std::move(diff);
				}
				for (const PatProp &pp : pat_props) {
					if (addl_dfa.trans.empty())
						break;
					RegexDfa diff;
					bool emp = false;
					int rc = dfa_binary_op(addl_dfa, pp.raw_dfa, DfaBinOp::Diff,
					                       256u, diff, &emp, "", &rerr);
					if (rc != 0)
						return fail(rc, rerr);
					addl_dfa = std::move(diff);
				}
				if (!addl_dfa.trans.empty()) {
					uint32_t key_body = 0u;
					int rc =
						emit_regex_dfa(b_, addl_dfa, true, key_body, &rerr);
					if (rc != 0)
						return fail(rc, rerr);
					extra_alts.push_back({b_.byte('"'),
					                      GrammarBuilder::ref(key_body),
					                      b_.byte('"'), ws, b_.byte(':'), ws,
					                      GrammarBuilder::ref(av)});
				}
			}
		}
	}

	const bool has_extra = !extra_alts.empty();
	uint32_t extra_entry_rule = 0u;
	if (has_extra)
		extra_entry_rule = b_.alt_rule(std::move(extra_alts));

	/* Check consecutive optional fan-out cap. */
	{
		size_t run = 0u, worst = 0u;
		for (size_t i = 0u; i < keys.size(); i++) {
			run = key_req[i] ? 0u : run + 1u;
			worst = std::max(worst, run);
		}
		if (worst + (has_extra ? 1u : 0u) > kMaxSchemaAlternatives)
			return fail(-ENOTSUP, "objects with more than 256 consecutive optional "
			                      "properties are not supported");
	}

	/* Quick satisfiability checks for minProperties / maxProperties. */
	int64_t n_req = 0;
	for (uint8_t r : key_req)
		n_req += r ? 1 : 0;
	if (has_max_props && n_req > max_props)
		return fail_unsat("required properties exceed 'maxProperties'");
	if (!has_extra && static_cast<int64_t>(keys.size()) < min_props)
		return fail_unsat("'minProperties' exceeds the number of available properties");

	const ObjectEntriesSpec spec{
		kv,        key_req,   dep_bit,       must_on_take, forbid_on_skip,   has_dep,
		min_props, max_props, has_max_props, has_extra,    extra_entry_rule, ws,
		sep,
	};
	bool unsat = false;
	std::string err_msg;
	const int rc = compile_object_entries(b_, spec, out, unsat, err_msg);
	if (rc != 0)
		return unsat ? fail_unsat(err_msg) : fail(rc, err_msg);
	return 0;
}

} /* namespace cinder */
