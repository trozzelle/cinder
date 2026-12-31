/*
 * Cinder: text/grammar/schema_negate_contains.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::negate_contains_item(const JsonValue *item_schema,
                                             const JsonValue &contains_schema,
                                             const JsonValue *&out_schema, bool &unsatisfiable)
{
	unsatisfiable = false;
	out_schema = nullptr;

	const JsonValue *cs = resolve(contains_schema);
	if (!cs)
		return err_rc_;
	if (cs->is_bool()) {
		if (cs->as_bool()) {
			unsatisfiable = true;
			return 0;
		}
		out_schema = item_schema;
		return 0;
	}
	if (!cs->is_object())
		return fail(-EINVAL, "'contains' must be a schema");
	if (cs->find("allOf") || cs->find("$ref")) {
		bool cu = false;
		int rc = merge_all_of(*cs, cs, &cu);
		if (cu) {
			out_schema = item_schema;
			return 0;
		}
		if (rc != 0)
			return rc;
	}
	for (const std::string *k : cs->ordered_keys()) {
		if (is_unsupported_key(*k, *cs->find(*k)))
			return fail(-ENOTSUP, "unsupported JSON schema keyword '" + *k + "'");
	}

	/* Collect non-annotation keywords of contains_schema. */
	std::vector<std::string> ckeys;
	for (const std::string *k : cs->ordered_keys())
		if (!is_annotation_key(*k))
			ckeys.push_back(*k);
	if (ckeys.empty()) {
		/* Empty schema matches everything -> complement is empty. */
		unsatisfiable = true;
		return 0;
	}

	/* Resolve and pre-validate item_schema so we can intersect with complement branches. */
	const JsonValue *is_res = nullptr;
	if (item_schema) {
		is_res = resolve(*item_schema);
		if (!is_res)
			return err_rc_;
		if (is_res->is_bool()) {
			if (!is_res->as_bool()) {
				unsatisfiable = true;
				return 0;
			}
			is_res = nullptr;
		} else if (is_res->is_object() && (is_res->find("allOf") || is_res->find("$ref"))) {
			bool iu = false;
			int rc = merge_all_of(*is_res, is_res, &iu);
			if (iu) {
				unsatisfiable = true;
				return 0;
			}
			if (rc != 0)
				return rc;
		}
		if (is_res) {
			const GrammarBuilder::Snapshot snap = b_.snapshot();
			auto saved_refs = ref_rules_;
			uint32_t tmp_r = 0u;
			bool is_unsat = false;
			int rc = try_compile_unsat(*is_res, tmp_r, is_unsat);
			b_.restore(snap);
			ref_rules_ = std::move(saved_refs);
			if (rc != 0)
				return rc;
			if (is_unsat) {
				unsatisfiable = true;
				return 0;
			}
		}
	}

	auto intersect_with_item = [&](const std::vector<JsonValue> &neg_alts) -> int {
		std::vector<JsonValue> live;
		for (const JsonValue &na : neg_alts) {
			const JsonValue *cand = &na;
			if (is_res) {
				auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
				JsonValue arr = JsonValue::make_array();
				arr.push_back(*is_res);
				arr.push_back(na);
				(*combo)["allOf"] = std::move(arr);
				const JsonValue *cp = combo.get();
				owned_.push_back(std::move(combo));
				const JsonValue *merged = nullptr;
				bool bu = false;
				int rc = merge_all_of(*cp, merged, &bu);
				if (bu)
					continue;
				if (rc != 0)
					return rc;
				if (is_forbid_contradiction(*merged, ikey("forbid")))
					continue;
				cand = merged;
			}
			const GrammarBuilder::Snapshot snap = b_.snapshot();
			auto saved_refs = ref_rules_;
			uint32_t tmp_r = 0u;
			bool br_unsat = false;
			int rc = try_compile_unsat(*cand, tmp_r, br_unsat);
			b_.restore(snap);
			ref_rules_ = std::move(saved_refs);
			if (rc != 0)
				return rc;
			if (!br_unsat)
				live.push_back(*cand);
		}
		if (live.empty()) {
			unsatisfiable = true;
			return 0;
		}
		auto res = std::make_unique<JsonValue>(JsonValue::make_object());
		if (live.size() == 1u) {
			*res = std::move(live[0]);
		} else {
			JsonValue arr = JsonValue::make_array();
			for (JsonValue &v : live)
				arr.push_back(std::move(v));
			(*res)["anyOf"] = std::move(arr);
		}
		out_schema = res.get();
		owned_.push_back(std::move(res));
		return 0;
	};

	/* Case 1: const / enum predicate (plus optional type/nullable). */
	{
		bool only_lit = (cs->find("const") || cs->find("enum"));
		for (const std::string &k : ckeys)
			only_lit = only_lit &&
			           (k == "const" || k == "enum" || k == "type" || k == "nullable");
		if (only_lit) {
			std::vector<JsonValue> eff_vals;
			int rc = extract_const_enum_literals(*cs, eff_vals);
			if (rc != 0)
				return rc;
			if (eff_vals.empty()) {
				out_schema = item_schema;
				return 0;
			}
			const std::vector<std::string> item_poss =
				is_res ? schema_possible_types(*is_res)
				       : std::vector<std::string>{};
			std::vector<const JsonValue *> eff_ptrs;
			for (const JsonValue &v : eff_vals) {
				if (item_poss.empty() || json_value_has_type(v, item_poss))
					eff_ptrs.push_back(&v);
			}
			if (eff_ptrs.empty()) {
				out_schema = item_schema;
				return 0;
			}
			const JsonValue *pure_neg = nullptr;
			bool pure_unsat = false;
			rc = negate_const_enum(nullptr, eff_ptrs, pure_neg, pure_unsat);
			if (rc != 0)
				return rc;
			if (pure_unsat) {
				unsatisfiable = true;
				return 0;
			}
			if (!is_res) {
				out_schema = pure_neg;
				return 0;
			}
			std::vector<JsonValue> neg_alts;
			if (const JsonValue *ao = pure_neg->find("anyOf"); ao && ao->is_array()) {
				for (const JsonValue &b : ao->as_array())
					neg_alts.push_back(b);
			} else {
				neg_alts.push_back(*pure_neg);
			}
			return intersect_with_item(neg_alts);
		}
	}

	/* Case 2: pure type check (e.g., {"type": "string"} or {"type": ["integer", "boolean"]}). */
	{
		bool only_type = cs->find("type") != nullptr;
		for (const std::string &k : ckeys)
			only_type = only_type && (k == "type" || k == "nullable");
		if (only_type) {
			std::vector<std::string> ct = schema_types(*cs->find("type"));
			if (cs->find("nullable") && cs->find("nullable")->as_bool(false))
				ct.push_back("null");
			const std::vector<std::string> item_types =
				is_res ? schema_possible_types(*is_res)
				       : std::vector<std::string>{};
			const bool has_int = std::find(ct.begin(), ct.end(), "integer") != ct.end();
			const bool has_num = std::find(ct.begin(), ct.end(), "number") != ct.end();
			/* Cannot complement integer inside unconstrained number (would require non-zero fraction). */
			const bool item_has_num = item_types.empty() ||
			                          std::find(item_types.begin(), item_types.end(),
			                                    "number") != item_types.end();
			if (has_int && !has_num && item_has_num)
				return fail(-ENOTSUP, "'maxContains' complementing 'integer' "
				                      "within 'number' is not supported");
			static const char *kAllTypes[] = {"null",   "boolean", "number",
			                                  "string", "array",   "object"};
			std::vector<JsonValue> neg_alts;
			for (const char *t : kAllTypes) {
				if (std::find(ct.begin(), ct.end(), t) != ct.end())
					continue;
				JsonValue b = JsonValue::make_object();
				b["type"] = t;
				neg_alts.push_back(std::move(b));
			}
			return intersect_with_item(neg_alts);
		}
	}

	/* Case 3: pure string predicate (pattern / minLength / maxLength, optional type:"string"). */
	{
		bool only_str =
			(cs->find("pattern") || cs->find("minLength") || cs->find("maxLength"));
		for (const std::string &k : ckeys)
			only_str = only_str && (k == "type" || k == "pattern" || k == "minLength" ||
			                        k == "maxLength");
		if (only_str) {
			if (const JsonValue *t = cs->find("type")) {
				const auto ts = schema_types(*t);
				if (ts.size() != 1u || ts[0] != "string")
					only_str = false;
			}
		}
		if (only_str) {
			/* Validate cs string subschema first so invalid regex/bounds report cleanly. */
			RegexDfa check_dfa;
			bool cempty = false;
			std::string rerr;
			int rc = compile_string_subschema_to_dfa(*cs, 256u, check_dfa, cempty,
			                                         &rerr);
			if (rc != 0)
				return fail(rc, rerr);
			if (cempty) {
				out_schema = item_schema;
				return 0;
			}
			std::vector<JsonValue> neg_alts;
			JsonValue neg_str = JsonValue::make_object();
			neg_str["type"] = "string";
			JsonValue sub_arr = JsonValue::make_array();
			sub_arr.push_back(*cs);
			neg_str[ikey("excl_sub")] = std::move(sub_arr);
			neg_alts.push_back(std::move(neg_str));
			/* If contains has explicit type:"string", non-strings also fail contains. */
			if (cs->find("type")) {
				for (const char *t :
				     {"null", "boolean", "number", "array", "object"}) {
					JsonValue b = JsonValue::make_object();
					b["type"] = t;
					neg_alts.push_back(std::move(b));
				}
			}
			/* Check if item is a string whose complement is empty. */
			if (is_res) {
				const auto it = infer_schema_types(*is_res);
				if (it.size() == 1u && it[0] == "string") {
					RegexDfa idfa, diff;
					bool iempty = false, dempty = false;
					if (compile_string_subschema_to_dfa(*is_res, 256u, idfa,
					                                    iempty, &rerr) == 0 &&
					    !iempty &&
					    dfa_binary_op(idfa, check_dfa, DfaBinOp::Diff, 256u,
					                  diff, &dempty, "", &rerr) == 0 &&
					    dempty) {
						unsatisfiable = true;
						return 0;
					}
				}
			}
			return intersect_with_item(neg_alts);
		}
	}

	/* Case 4: pure numeric range predicate (minimum/maximum/exclusive*, no multipleOf). */
	{
		bool only_num = (cs->find("minimum") || cs->find("maximum") ||
		                 cs->find("exclusiveMinimum") || cs->find("exclusiveMaximum"));
		for (const std::string &k : ckeys)
			only_num = only_num && (k == "type" || k == "minimum" || k == "maximum" ||
			                        k == "exclusiveMinimum" || k == "exclusiveMaximum");
		std::string cnum_type = "number";
		if (only_num && cs->find("type")) {
			const auto ts = schema_types(*cs->find("type"));
			if (ts.size() == 1u && (ts[0] == "integer" || ts[0] == "number"))
				cnum_type = ts[0];
			else
				only_num = false;
		}
		if (only_num) {
			/* Reject complementing integer range within general number. */
			const auto item_types = is_res ? schema_possible_types(*is_res)
			                               : std::vector<std::string>{};
			if (cnum_type == "integer" &&
			    (item_types.empty() || std::find(item_types.begin(), item_types.end(),
			                                     "number") != item_types.end()))
				return fail(-ENOTSUP, "'maxContains' complementing 'integer' "
				                      "within 'number' is not supported");
			bool has_lo = false, lo_str = false, has_hi = false, hi_str = false;
			DecimalBound lo_d, hi_d, tmp;
			auto take_lo = [&](const DecimalBound &d, bool strict) {
				if (!has_lo || cmp_decimal(d, lo_d) > 0 ||
				    (cmp_decimal(d, lo_d) == 0 && strict && !lo_str)) {
					lo_d = d;
					lo_str = strict;
					has_lo = true;
				}
			};
			auto take_hi = [&](const DecimalBound &d, bool strict) {
				if (!has_hi || cmp_decimal(d, hi_d) < 0 ||
				    (cmp_decimal(d, hi_d) == 0 && strict && !hi_str)) {
					hi_d = d;
					hi_str = strict;
					has_hi = true;
				}
			};
			if (const JsonValue *mn = cs->find("minimum")) {
				int rc = json_number_to_decimal(*mn, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'minimum' in 'contains'");
				const JsonValue *xm = cs->find("exclusiveMinimum");
				take_lo(tmp, xm && xm->is_bool() && xm->as_bool());
			}
			if (const JsonValue *xm = cs->find("exclusiveMinimum");
			    xm && xm->is_number()) {
				int rc = json_number_to_decimal(*xm, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'exclusiveMinimum' in 'contains'");
				take_lo(tmp, true);
			}
			if (const JsonValue *mx = cs->find("maximum")) {
				int rc = json_number_to_decimal(*mx, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'maximum' in 'contains'");
				const JsonValue *xm = cs->find("exclusiveMaximum");
				take_hi(tmp, xm && xm->is_bool() && xm->as_bool());
			}
			if (const JsonValue *xm = cs->find("exclusiveMaximum");
			    xm && xm->is_number()) {
				int rc = json_number_to_decimal(*xm, tmp, kMaxBoundFracDigits);
				if (rc != 0)
					return fail(rc, "invalid 'exclusiveMaximum' in 'contains'");
				take_hi(tmp, true);
			}
			auto dec_json = [](const DecimalBound &d) -> JsonValue {
				if (d.frac.empty())
					return JsonValue(d.neg ? -static_cast<int64_t>(d.ip)
					                       : static_cast<int64_t>(d.ip));
				std::string s =
					(d.neg ? "-" : "") + std::to_string(d.ip) + "." + d.frac;
				return JsonValue(std::strtod(s.c_str(), nullptr));
			};
			std::vector<JsonValue> neg_alts;
			if (has_lo) {
				JsonValue b = JsonValue::make_object();
				b["type"] = cnum_type;
				b[lo_str ? "maximum" : "exclusiveMaximum"] = dec_json(lo_d);
				neg_alts.push_back(std::move(b));
			}
			if (has_hi) {
				JsonValue b = JsonValue::make_object();
				b["type"] = cnum_type;
				b[hi_str ? "minimum" : "exclusiveMinimum"] = dec_json(hi_d);
				neg_alts.push_back(std::move(b));
			}
			if (cs->find("type")) {
				for (const char *t :
				     {"null", "boolean", "string", "array", "object"}) {
					JsonValue b = JsonValue::make_object();
					b["type"] = t;
					neg_alts.push_back(std::move(b));
				}
			}
			return intersect_with_item(neg_alts);
		}
	}

	/* Case 5: discriminated object predicate (properties.<k>.const/enum or required:[k]). */
	{
		bool only_obj = (cs->find("properties") || cs->find("required"));
		for (const std::string &k : ckeys)
			only_obj =
				only_obj && (k == "type" || k == "properties" || k == "required");
		if (only_obj && cs->find("type")) {
			const auto ts = schema_types(*cs->find("type"));
			if (ts.size() != 1u || ts[0] != "object")
				only_obj = false;
		}
		if (only_obj) {
			const JsonValue *cp = cs->find("properties");
			const JsonValue *cr = cs->find("required");
			std::vector<JsonValue> neg_alts;
			bool handled = false;
			if (cp && cp->is_object() && cp->as_object().size() == 1u) {
				const std::string dk = *cp->ordered_keys()[0];
				bool req_ok = true;
				bool has_req = false;
				if (cr) {
					if (!cr->is_array())
						return fail(-EINVAL, "'required' must be an array");
					has_req = !cr->as_array().empty();
					for (const JsonValue &rv : cr->as_array()) {
						if (!rv.is_string())
							return fail(-EINVAL, "'required' entries "
							                     "must be strings");
						if (rv.as_string() != dk)
							req_ok = false;
					}
				}
				const JsonValue *pv = resolve(*cp->find(dk));
				if (!pv)
					return err_rc_;
				bool pv_unsat = false;
				if (pv->is_bool()) {
					if (!pv->as_bool())
						pv_unsat = true;
				} else if (pv->is_object() &&
				           (pv->find("allOf") || pv->find("$ref"))) {
					int rc = merge_all_of(*pv, pv, &pv_unsat);
					if (rc != 0 && !pv_unsat)
						return rc;
				}
				if (req_ok &&
				    (pv_unsat || (pv->is_object() &&
				                  (pv->find("const") || pv->find("enum"))))) {
					bool plit = !pv_unsat;
					if (plit) {
						for (const std::string *pk : pv->ordered_keys()) {
							if (is_unsupported_key(*pk, *pv->find(*pk)))
								return fail(-ENOTSUP,
								            "unsupported JSON "
								            "schema keyword '" +
								                    *pk + "'");
							if (!is_annotation_key(*pk) &&
							    *pk != "const" && *pk != "enum" &&
							    *pk != "type" && *pk != "nullable")
								plit = false;
						}
					}
					if (pv_unsat || plit) {
						std::vector<JsonValue> vals;
						if (!pv_unsat) {
							int rc = extract_const_enum_literals(*pv,
							                                     vals);
							if (rc != 0)
								return rc;
						}
						const JsonValue *base_prop = nullptr;
						if (is_res && is_res->find("properties") &&
						    is_res->find("properties")->is_object())
							base_prop = is_res->find("properties")
							                    ->find(dk);
						bool base_forbids_dk = false;
						if (is_res) {
							if (const JsonValue *fb =
							            is_res->find(ikey("forbid"));
							    fb && fb->is_array())
								for (const JsonValue &fv :
								     fb->as_array())
									if (fv.is_string() &&
									    fv.as_string() == dk)
										base_forbids_dk =
											true;
							const JsonValue *ips =
								is_res->find("properties");
							const bool has_dk =
								ips && ips->is_object() &&
								ips->find(dk) != nullptr;
							if (!has_dk &&
							    !is_res->find("patternProperties")) {
								const JsonValue *ap = is_res->find(
									"additionalProperties");
								if ((ap && ap->is_bool() &&
								     !ap->as_bool()) ||
								    (!ap && ips &&
								     ips->is_object() &&
								     !ips->as_object().empty()))
									base_forbids_dk = true;
							}
						}
						if (vals.empty()) {
							if (has_req) {
								out_schema = item_schema;
								return 0;
							}
							if (!base_forbids_dk) {
								JsonValue b =
									JsonValue::make_object();
								b["type"] = "object";
								JsonValue po =
									JsonValue::make_object();
								po[dk] =
									base_prop
										? *base_prop
										: JsonValue::
											  make_object();
								b["properties"] = std::move(po);
								if (is_implicitly_open_object(
									    is_res))
									b["additionalProperties"] =
										true;
								JsonValue rq =
									JsonValue::make_array();
								rq.push_back(JsonValue(dk));
								b["required"] = std::move(rq);
								neg_alts.push_back(std::move(b));
							}
						} else {
							std::vector<const JsonValue *> val_ptrs;
							val_ptrs.reserve(vals.size());
							for (const JsonValue &v : vals)
								val_ptrs.push_back(&v);
							const JsonValue *neg_p = nullptr;
							bool nu = false;
							int rc = negate_const_enum(
								base_prop, val_ptrs, neg_p, nu);
							if (rc != 0)
								return rc;
							if (!nu && !base_forbids_dk) {
								JsonValue b =
									JsonValue::make_object();
								b["type"] = "object";
								JsonValue po =
									JsonValue::make_object();
								po[dk] = *neg_p;
								b["properties"] = std::move(po);
								if (is_implicitly_open_object(
									    is_res))
									b["additionalProperties"] =
										true;
								JsonValue rq =
									JsonValue::make_array();
								rq.push_back(JsonValue(dk));
								b["required"] = std::move(rq);
								neg_alts.push_back(std::move(b));
							}
							if (has_req) {
								JsonValue b =
									JsonValue::make_object();
								b["type"] = "object";
								JsonValue fa =
									JsonValue::make_array();
								fa.push_back(JsonValue(dk));
								b[ikey("forbid")] = std::move(fa);
								neg_alts.push_back(std::move(b));
							}
						}
						handled = true;
					}
				}
			} else if (!cp && cr && cr->is_array() && !cr->as_array().empty() &&
			           cr->as_array().size() <= 8u) {
				std::vector<std::string> rks;
				bool all_str = true;
				for (const JsonValue &rv : cr->as_array()) {
					if (!rv.is_string()) {
						all_str = false;
						break;
					}
					if (std::find(rks.begin(), rks.end(), rv.as_string()) ==
					    rks.end())
						rks.push_back(rv.as_string());
				}
				if (all_str && !rks.empty()) {
					for (size_t j = 0u; j < rks.size(); j++) {
						JsonValue b = JsonValue::make_object();
						b["type"] = "object";
						JsonValue fa = JsonValue::make_array();
						fa.push_back(JsonValue(rks[j]));
						b[ikey("forbid")] = std::move(fa);
						if (j > 0u) {
							JsonValue rq = JsonValue::make_array();
							for (size_t t = 0u; t < j; t++)
								rq.push_back(JsonValue(rks[t]));
							b["required"] = std::move(rq);
						}
						neg_alts.push_back(std::move(b));
					}
					handled = true;
				}
			}
			if (handled) {
				if (cs->find("type")) {
					for (const char *t :
					     {"null", "boolean", "number", "string", "array"}) {
						JsonValue b = JsonValue::make_object();
						b["type"] = t;
						neg_alts.push_back(std::move(b));
					}
				}
				return intersect_with_item(neg_alts);
			}
		}
	}

	return fail(-ENOTSUP,
	            "'maxContains' with non-complementable 'contains' schema is not supported");
}

} /* namespace cinder */
