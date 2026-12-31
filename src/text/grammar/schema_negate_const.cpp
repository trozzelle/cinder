/*
 * Cinder: text/grammar/schema_negate_const.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::negate_const_enum(const JsonValue *base_prop,
                                          const std::vector<const JsonValue *> &excluded,
                                          const JsonValue *&out_schema, bool &unsatisfiable)
{
	unsatisfiable = false;
	out_schema = nullptr;
	const JsonValue *bp = nullptr;
	if (base_prop) {
		bp = resolve(*base_prop);
		if (!bp)
			return err_rc_;
		if (bp->is_bool()) {
			if (!bp->as_bool()) {
				unsatisfiable = true;
				return 0;
			}
			bp = nullptr;
		} else if (!bp->is_object()) {
			return fail(-EINVAL, "property schema must be an object or boolean");
		} else if (bp->find("allOf") || bp->find("$ref")) {
			bool bu = false;
			int rc = merge_all_of(*bp, bp, &bu);
			if (bu) {
				unsatisfiable = true;
				return 0;
			}
			if (rc != 0)
				return rc;
		}
	}

	if (bp) {
		const GrammarBuilder::Snapshot snap = b_.snapshot();
		auto saved_refs = ref_rules_;
		uint32_t tmp_r = 0u;
		bool bp_unsat = false;
		int rc = try_compile_unsat(*bp, tmp_r, bp_unsat);
		b_.restore(snap);
		ref_rules_ = std::move(saved_refs);
		if (rc != 0)
			return rc;
		if (bp_unsat) {
			unsatisfiable = true;
			return 0;
		}
	}

	if (excluded.empty()) {
		if (bp) {
			out_schema = bp;
		} else {
			auto any_s = std::make_unique<JsonValue>(JsonValue::make_object());
			out_schema = any_s.get();
			owned_.push_back(std::move(any_s));
		}
		return 0;
	}

	auto is_excluded = [&](const JsonValue &v) {
		for (const JsonValue *ex : excluded)
			if (json_values_equal(v, *ex))
				return true;
		return false;
	};

	/* 1. If base_prop is itself enum/const, filter out excluded literals directly. */
	if (bp && (bp->find("const") || bp->find("enum"))) {
		std::vector<JsonValue> vals;
		int rc = extract_const_enum_literals(*bp, vals);
		if (rc != 0)
			return rc;
		std::vector<JsonValue> kept;
		for (const JsonValue &v : vals) {
			if (!is_excluded(v))
				kept.push_back(v);
		}
		if (kept.empty()) {
			unsatisfiable = true;
			return 0;
		}
		auto res = std::make_unique<JsonValue>(JsonValue::make_object());
		if (kept.size() == 1u) {
			(*res)["const"] = kept[0];
		} else {
			JsonValue arr = JsonValue::make_array();
			for (const JsonValue &v : kept)
				arr.push_back(v);
			(*res)["enum"] = std::move(arr);
		}
		bool has_other = false;
		for (const std::string *k : bp->ordered_keys()) {
			if (!is_annotation_key(*k) && *k != "const" && *k != "enum" &&
			    *k != "type" && *k != "nullable") {
				has_other = true;
				break;
			}
		}
		if (has_other) {
			auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
			JsonValue arr = JsonValue::make_array();
			arr.push_back(*bp);
			arr.push_back(*res);
			(*combo)["allOf"] = std::move(arr);
			const JsonValue *cp = combo.get();
			owned_.push_back(std::move(combo));
			const JsonValue *merged = nullptr;
			bool bu = false;
			rc = merge_all_of(*cp, merged, &bu);
			if (bu) {
				unsatisfiable = true;
				return 0;
			}
			if (rc != 0)
				return rc;
			const GrammarBuilder::Snapshot snap = b_.snapshot();
			auto saved_refs = ref_rules_;
			uint32_t tmp_r = 0u;
			bool m_unsat = false;
			rc = try_compile_unsat(*merged, tmp_r, m_unsat);
			b_.restore(snap);
			ref_rules_ = std::move(saved_refs);
			if (rc != 0)
				return rc;
			if (m_unsat) {
				unsatisfiable = true;
				return 0;
			}
			out_schema = merged;
			return 0;
		}
		out_schema = res.get();
		owned_.push_back(std::move(res));
		return 0;
	}

	/* 1b. If base_prop uses anyOf/oneOf/if, negate excluded types/values and intersect via allOf. */
	if (bp && (bp->find("anyOf") || bp->find("oneOf") ||
	           (bp->find("if") && (bp->find("then") || bp->find("else"))))) {
		const std::vector<std::string> poss = schema_possible_types(*bp);
		std::vector<const JsonValue *> eff_excl;
		for (const JsonValue *ex : excluded) {
			if (poss.empty() || json_value_has_type(*ex, poss))
				eff_excl.push_back(ex);
		}
		if (eff_excl.empty()) {
			out_schema = bp;
			return 0;
		}
		const JsonValue *pure_neg = nullptr;
		bool pure_unsat = false;
		int rc = negate_const_enum(nullptr, eff_excl, pure_neg, pure_unsat);
		if (rc != 0)
			return rc;
		if (pure_unsat) {
			unsatisfiable = true;
			return 0;
		}
		std::vector<JsonValue> cand_alts;
		if (const JsonValue *ao = pure_neg->find("anyOf"); ao && ao->is_array()) {
			for (const JsonValue &b : ao->as_array())
				cand_alts.push_back(b);
		} else {
			cand_alts.push_back(*pure_neg);
		}
		std::vector<JsonValue> live;
		for (const JsonValue &ca : cand_alts) {
			auto combo = std::make_unique<JsonValue>(JsonValue::make_object());
			JsonValue arr = JsonValue::make_array();
			arr.push_back(*bp);
			arr.push_back(ca);
			(*combo)["allOf"] = std::move(arr);
			const JsonValue *cp = combo.get();
			owned_.push_back(std::move(combo));
			const JsonValue *merged = nullptr;
			bool bu = false;
			rc = merge_all_of(*cp, merged, &bu);
			if (bu)
				continue;
			if (rc != 0)
				return rc;
			if (is_forbid_contradiction(*merged, ikey("forbid")))
				continue;
			const GrammarBuilder::Snapshot snap = b_.snapshot();
			auto saved_refs = ref_rules_;
			uint32_t tmp_r = 0u;
			bool br_unsat = false;
			rc = try_compile_unsat(*merged, tmp_r, br_unsat);
			b_.restore(snap);
			ref_rules_ = std::move(saved_refs);
			if (rc != 0)
				return rc;
			if (!br_unsat)
				live.push_back(*merged);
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
	}

	/* 2. Partition excluded literals by JSON type. */
	bool excl_null = false, excl_true = false, excl_false = false;
	bool has_excl_obj = false, has_excl_arr = false;
	std::vector<std::string> excl_strs;
	std::vector<int64_t> excl_ints;
	std::vector<DecimalBound> excl_nums;
	for (const JsonValue *ex : excluded) {
		if (ex->is_null()) {
			excl_null = true;
		} else if (ex->is_bool()) {
			if (ex->as_bool())
				excl_true = true;
			else
				excl_false = true;
		} else if (ex->is_string()) {
			if (std::find(excl_strs.begin(), excl_strs.end(), ex->as_string()) ==
			    excl_strs.end())
				excl_strs.push_back(ex->as_string());
		} else if (ex->is_number()) {
			DecimalBound db;
			int rc = json_number_to_decimal(*ex, db, kMaxBoundFracDigits);
			if (rc != 0)
				return fail(rc, "excluded numeric literal out of supported "
				                "precision range");
			bool dup = false;
			for (const DecimalBound &d0 : excl_nums)
				if (cmp_decimal(d0, db) == 0)
					dup = true;
			if (!dup)
				excl_nums.push_back(db);
			if (db.frac.empty()) {
				const int64_t iv = db.neg ? -static_cast<int64_t>(db.ip)
				                          : static_cast<int64_t>(db.ip);
				if (std::find(excl_ints.begin(), excl_ints.end(), iv) ==
				    excl_ints.end())
					excl_ints.push_back(iv);
			}
		} else if (ex->is_object()) {
			has_excl_obj = true;
		} else if (ex->is_array()) {
			has_excl_arr = true;
		}
	}
	std::sort(excl_ints.begin(), excl_ints.end());
	std::sort(
		excl_nums.begin(), excl_nums.end(),
		[](const DecimalBound &a, const DecimalBound &b) { return cmp_decimal(a, b) < 0; });

	std::vector<std::string> types = bp ? infer_schema_types(*bp) : std::vector<std::string>{};
	if (types.empty())
		types = {"null", "boolean", "number", "string", "array", "object"};

	auto decimal_to_json = [](const DecimalBound &d) -> JsonValue {
		if (d.frac.empty())
			return JsonValue(d.neg ? -static_cast<int64_t>(d.ip)
			                       : static_cast<int64_t>(d.ip));
		std::string s = (d.neg ? "-" : "") + std::to_string(d.ip) + "." + d.frac;
		return JsonValue(std::strtod(s.c_str(), nullptr));
	};

	std::vector<JsonValue> branches;
	for (const std::string &ty : types) {
		if (ty == "null") {
			if (!excl_null) {
				JsonValue b = JsonValue::make_object();
				b["type"] = "null";
				branches.push_back(std::move(b));
			}
		} else if (ty == "boolean") {
			if (!excl_true && !excl_false) {
				JsonValue b = JsonValue::make_object();
				b["type"] = "boolean";
				branches.push_back(std::move(b));
			} else if (!excl_true) {
				JsonValue b = JsonValue::make_object();
				b["const"] = true;
				branches.push_back(std::move(b));
			} else if (!excl_false) {
				JsonValue b = JsonValue::make_object();
				b["const"] = false;
				branches.push_back(std::move(b));
			}
		} else if (ty == "string") {
			JsonValue b = JsonValue::make_object();
			b["type"] = "string";
			if (bp) {
				for (const char *sk : {"minLength", "maxLength", "pattern"})
					if (const JsonValue *sv = bp->find(sk))
						b[sk] = *sv;
				if (const JsonValue *es = bp->find(ikey("excl_str"));
				    es && es->is_array())
					b[ikey("excl_str")] = *es;
				if (const JsonValue *eu = bp->find(ikey("excl_sub"));
				    eu && eu->is_array())
					b[ikey("excl_sub")] = *eu;
			}
			if (!excl_strs.empty()) {
				JsonValue &arr = b[ikey("excl_str")];
				if (!arr.is_array())
					arr = JsonValue::make_array();
				for (const std::string &s : excl_strs)
					arr.push_back(JsonValue(s));
			}
			/* Check if string complement is empty (e.g., pattern "^a$" excluding "a"). */
			if (!excl_strs.empty() && bp &&
			    (bp->find("pattern") || bp->find("minLength") ||
			     bp->find("maxLength"))) {
				RegexDfa base_dfa, ex_dfa, diff_dfa;
				bool bempty = false, dempty = false;
				std::string rerr;
				if (compile_string_subschema_to_dfa(*bp, 256u, base_dfa, bempty,
				                                    &rerr) == 0 &&
				    !bempty &&
				    dfa_from_literals(excl_strs, 256u, ex_dfa, &rerr) == 0 &&
				    dfa_binary_op(base_dfa, ex_dfa, DfaBinOp::Diff, 256u, diff_dfa,
				                  &dempty, "", &rerr) == 0 &&
				    dempty)
					continue;
			}
			branches.push_back(std::move(b));
		} else if (ty == "integer") {
			JsonValue tmpl = JsonValue::make_object();
			tmpl["type"] = "integer";
			if (bp) {
				for (const char *nk : {"minimum", "maximum", "exclusiveMinimum",
				                       "exclusiveMaximum", "multipleOf"})
					if (const JsonValue *nv = bp->find(nk))
						tmpl[nk] = *nv;
			}
			if (excl_ints.empty()) {
				branches.push_back(std::move(tmpl));
			} else {
				/* Split integer domain around sorted excl_ints into disjoint sub-ranges. */
				bool has_lo = false, has_hi = false;
				int64_t lo = -static_cast<int64_t>(kMaxDecimalIntMag);
				int64_t hi = static_cast<int64_t>(kMaxDecimalIntMag);
				if (bp) {
					if (const JsonValue *mn = bp->find("minimum")) {
						int64_t v = 0;
						if (json_number_to_i64(*mn, true, v)) {
							const JsonValue *xm =
								bp->find("exclusiveMinimum");
							if (xm && xm->is_bool() && xm->as_bool() &&
							    (mn->is_int() ||
							     std::floor(mn->as_double()) ==
							             mn->as_double()))
								v++;
							lo = std::max(lo, v);
							has_lo = true;
						}
					}
					if (const JsonValue *xm = bp->find("exclusiveMinimum");
					    xm && xm->is_number()) {
						int64_t v = 0;
						if (json_number_to_i64(*xm, false, v)) {
							lo = std::max(lo, v + 1);
							has_lo = true;
						}
					}
					if (const JsonValue *mx = bp->find("maximum")) {
						int64_t v = 0;
						if (json_number_to_i64(*mx, false, v)) {
							const JsonValue *xm =
								bp->find("exclusiveMaximum");
							if (xm && xm->is_bool() && xm->as_bool() &&
							    (mx->is_int() ||
							     std::floor(mx->as_double()) ==
							             mx->as_double()))
								v--;
							hi = std::min(hi, v);
							has_hi = true;
						}
					}
					if (const JsonValue *xm = bp->find("exclusiveMaximum");
					    xm && xm->is_number()) {
						int64_t v = 0;
						if (json_number_to_i64(*xm, true, v)) {
							hi = std::min(hi, v - 1);
							has_hi = true;
						}
					}
				}
				std::vector<int64_t> cuts;
				for (int64_t e : excl_ints)
					if ((!has_lo || e >= lo) && (!has_hi || e <= hi))
						cuts.push_back(e);
				if (cuts.empty()) {
					branches.push_back(std::move(tmpl));
				} else {
					for (size_t i = 0u; i <= cuts.size(); i++) {
						const bool seg_has_lo = (i > 0u) || has_lo;
						const bool seg_has_hi = (i < cuts.size()) || has_hi;
						const int64_t seg_lo =
							(i > 0u) ? (cuts[i - 1u] + 1) : lo;
						const int64_t seg_hi =
							(i < cuts.size()) ? (cuts[i] - 1) : hi;
						if (seg_has_lo && seg_has_hi && seg_lo > seg_hi)
							continue;
						JsonValue seg = JsonValue::make_object();
						seg["type"] = "integer";
						if (bp && bp->find("multipleOf"))
							seg["multipleOf"] = *bp->find("multipleOf");
						if (seg_has_lo)
							seg["minimum"] = seg_lo;
						if (seg_has_hi)
							seg["maximum"] = seg_hi;
						branches.push_back(std::move(seg));
					}
				}
			}
		} else if (ty == "number") {
			JsonValue tmpl = JsonValue::make_object();
			tmpl["type"] = "number";
			if (bp) {
				for (const char *nk : {"minimum", "maximum", "exclusiveMinimum",
				                       "exclusiveMaximum", "multipleOf"})
					if (const JsonValue *nv = bp->find(nk))
						tmpl[nk] = *nv;
			}
			if (excl_nums.empty()) {
				branches.push_back(std::move(tmpl));
			} else {
				/* Extract base bounds as DecimalBound so we only emit non-empty sub-intervals. */
				bool has_lo = false, lo_strict = false, has_hi = false,
				     hi_strict = false;
				DecimalBound lo_d, hi_d;
				auto take_lo = [&](const DecimalBound &d, bool strict) {
					if (!has_lo) {
						lo_d = d;
						lo_strict = strict;
						has_lo = true;
					} else {
						const int c = cmp_decimal(d, lo_d);
						if (c > 0 || (c == 0 && strict && !lo_strict)) {
							lo_d = d;
							lo_strict = strict;
						}
					}
				};
				auto take_hi = [&](const DecimalBound &d, bool strict) {
					if (!has_hi) {
						hi_d = d;
						hi_strict = strict;
						has_hi = true;
					} else {
						const int c = cmp_decimal(d, hi_d);
						if (c < 0 || (c == 0 && strict && !hi_strict)) {
							hi_d = d;
							hi_strict = strict;
						}
					}
				};
				if (bp) {
					DecimalBound tmp;
					if (const JsonValue *mn = bp->find("minimum");
					    mn && json_number_to_decimal(
							  *mn, tmp, kMaxBoundFracDigits) == 0) {
						const JsonValue *xm = bp->find("exclusiveMinimum");
						take_lo(tmp, xm && xm->is_bool() && xm->as_bool());
					}
					if (const JsonValue *xm = bp->find("exclusiveMinimum");
					    xm && xm->is_number() &&
					    json_number_to_decimal(*xm, tmp, kMaxBoundFracDigits) ==
					            0)
						take_lo(tmp, true);
					if (const JsonValue *mx = bp->find("maximum");
					    mx && json_number_to_decimal(
							  *mx, tmp, kMaxBoundFracDigits) == 0) {
						const JsonValue *xm = bp->find("exclusiveMaximum");
						take_hi(tmp, xm && xm->is_bool() && xm->as_bool());
					}
					if (const JsonValue *xm = bp->find("exclusiveMaximum");
					    xm && xm->is_number() &&
					    json_number_to_decimal(*xm, tmp, kMaxBoundFracDigits) ==
					            0)
						take_hi(tmp, true);
				}
				std::vector<DecimalBound> cuts;
				for (const DecimalBound &e : excl_nums) {
					const bool above_lo =
						!has_lo || cmp_decimal(e, lo_d) > 0 ||
						(!lo_strict && cmp_decimal(e, lo_d) == 0);
					const bool below_hi =
						!has_hi || cmp_decimal(e, hi_d) < 0 ||
						(!hi_strict && cmp_decimal(e, hi_d) == 0);
					if (above_lo && below_hi)
						cuts.push_back(e);
				}
				if (cuts.empty()) {
					branches.push_back(std::move(tmpl));
				} else {
					for (size_t i = 0u; i <= cuts.size(); i++) {
						const bool s_has_lo = (i > 0u) || has_lo;
						const bool s_lo_str = (i > 0u) ? true : lo_strict;
						const DecimalBound s_lo =
							(i > 0u) ? cuts[i - 1u] : lo_d;
						const bool s_has_hi = (i < cuts.size()) || has_hi;
						const bool s_hi_str =
							(i < cuts.size()) ? true : hi_strict;
						const DecimalBound s_hi =
							(i < cuts.size()) ? cuts[i] : hi_d;
						if (s_has_lo && s_has_hi) {
							const int c = cmp_decimal(s_lo, s_hi);
							if (c > 0 ||
							    (c == 0 && (s_lo_str || s_hi_str)))
								continue;
						}
						JsonValue seg = JsonValue::make_object();
						seg["type"] = "number";
						if (bp && bp->find("multipleOf"))
							seg["multipleOf"] = *bp->find("multipleOf");
						if (s_has_lo)
							seg[s_lo_str ? "exclusiveMinimum"
							             : "minimum"] =
								decimal_to_json(s_lo);
						if (s_has_hi)
							seg[s_hi_str ? "exclusiveMaximum"
							             : "maximum"] =
								decimal_to_json(s_hi);
						branches.push_back(std::move(seg));
					}
				}
			}
		} else if (ty == "object") {
			if (has_excl_obj)
				return fail(-ENOTSUP, "negating object literals is not supported");
			JsonValue b = bp ? *bp : JsonValue::make_object();
			b["type"] = "object";
			branches.push_back(std::move(b));
		} else if (ty == "array") {
			if (has_excl_arr)
				return fail(-ENOTSUP, "negating array literals is not supported");
			JsonValue b = bp ? *bp : JsonValue::make_object();
			b["type"] = "array";
			branches.push_back(std::move(b));
		}
	}

	if (bp && !branches.empty()) {
		std::vector<JsonValue> live;
		for (JsonValue &br : branches) {
			const GrammarBuilder::Snapshot snap = b_.snapshot();
			auto saved_refs = ref_rules_;
			uint32_t tmp_r = 0u;
			bool br_unsat = false;
			int rc = try_compile_unsat(br, tmp_r, br_unsat);
			b_.restore(snap);
			ref_rules_ = std::move(saved_refs);
			if (rc != 0)
				return rc;
			if (!br_unsat)
				live.push_back(std::move(br));
		}
		branches = std::move(live);
	}

	if (branches.empty()) {
		unsatisfiable = true;
		return 0;
	}
	auto res = std::make_unique<JsonValue>(JsonValue::make_object());
	if (branches.size() == 1u) {
		*res = std::move(branches[0]);
	} else {
		JsonValue arr = JsonValue::make_array();
		for (JsonValue &br : branches)
			arr.push_back(std::move(br));
		(*res)["anyOf"] = std::move(arr);
	}
	out_schema = res.get();
	owned_.push_back(std::move(res));
	return 0;
}

} /* namespace cinder */
