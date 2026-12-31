/*
 * Cinder: text/grammar/schema_string_dfa.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::compile_string_subschema_to_dfa(const JsonValue &schema,
                                                        uint32_t max_states, RegexDfa &out,
                                                        bool &is_empty, std::string *err)
{
	is_empty = false;
	out = RegexDfa{};
	if (str_dfa_depth_ >= kMaxSchemaDepth) {
		const std::string msg = "JSON schema nesting too deep";
		set_err(err, msg);
		return fail(-EINVAL, msg);
	}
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
	} guard(str_dfa_depth_);
	const JsonValue *sp = resolve(schema);
	if (!sp) {
		set_err(err, err_);
		return err_rc_;
	}
	if (sp->is_bool()) {
		if (!sp->as_bool()) {
			is_empty = true;
			return 0;
		}
		out = dfa_any_string();
		return 0;
	}
	if (!sp->is_object()) {
		set_err(err, "string sub-schema must be an object or boolean");
		return fail(-EINVAL, "string sub-schema must be an object or boolean");
	}
	if (sp->find("allOf") || sp->find("$ref")) {
		bool su = false;
		int rc = merge_all_of(*sp, sp, &su);
		if (su) {
			is_empty = true;
			return 0;
		}
		if (rc != 0) {
			set_err(err, err_);
			return rc;
		}
	}
	const JsonValue &s = *sp;
	for (const std::string *k : s.ordered_keys()) {
		if (is_unsupported_key(*k, *s.find(*k))) {
			const std::string msg = "unsupported JSON schema keyword '" + *k + "'";
			set_err(err, msg);
			return fail(-ENOTSUP, msg);
		}
	}
	if (const JsonValue *t = s.find("type")) {
		const std::vector<std::string> ts = schema_types(*t);
		if (ts.empty()) {
			set_err(err, "'type' must be a string or non-empty array");
			return fail(-EINVAL, "'type' must be a string or non-empty array");
		}
		if (std::find(ts.begin(), ts.end(), "string") == ts.end()) {
			is_empty = true;
			return 0;
		}
	}
	const bool has_if_cond = s.find("if") && (s.find("then") || s.find("else"));
	if (has_if_cond) {
		set_err(err,
		        "conditional 'if'/'then'/'else' in string sub-schema is not supported");
		return fail(-ENOTSUP,
		            "conditional 'if'/'then'/'else' in string sub-schema is not supported");
	}
	const std::string k_excl_str = ikey("excl_str");
	const std::string k_excl_sub = ikey("excl_sub");
	for (const std::string *k : s.ordered_keys()) {
		if (is_annotation_key(*k) || *k == "type" || *k == "nullable" ||
		    *k == "minLength" || *k == "maxLength" || *k == "pattern" || *k == "const" ||
		    *k == "enum" || *k == "anyOf" || *k == "oneOf" || *k == k_excl_str ||
		    *k == k_excl_sub || *k == "if" || *k == "then" || *k == "else")
			continue;
		const std::string msg =
			"unsupported structural keyword '" + *k + "' in string sub-schema";
		set_err(err, msg);
		return fail(-ENOTSUP, msg);
	}

	const JsonValue *any_of = s.find("anyOf");
	const JsonValue *one_of = s.find("oneOf");
	if (any_of && one_of) {
		set_err(err, "'anyOf' together with 'oneOf' is not supported");
		return fail(-ENOTSUP, "'anyOf' together with 'oneOf' is not supported");
	}
	if (!any_of)
		any_of = one_of;

	int64_t min_len = 0, max_len = -1;
	if (const JsonValue *v = s.find("minLength")) {
		if (!parse_nonneg_int(*v, min_len)) {
			set_err(err, "'minLength' must be a non-negative integer");
			return fail(-EINVAL, "'minLength' must be a non-negative integer");
		}
	}
	if (const JsonValue *v = s.find("maxLength")) {
		if (!parse_nonneg_int(*v, max_len)) {
			set_err(err, "'maxLength' must be a non-negative integer");
			return fail(-EINVAL, "'maxLength' must be a non-negative integer");
		}
	}
	if (max_len >= 0 && max_len < min_len) {
		is_empty = true;
		return 0;
	}
	if (min_len > 4096 || max_len > 4096) {
		set_err(err, "string length bounds above 4096 are not supported");
		return fail(-ENOTSUP, "string length bounds above 4096 are not supported");
	}

	RegexDfa pat_dfa;
	bool has_pat = false;
	if (const JsonValue *pat = s.find("pattern")) {
		if (!pat->is_string()) {
			set_err(err, "'pattern' must be a string");
			return fail(-EINVAL, "'pattern' must be a string");
		}
		RegexCompileOptions ropts;
		ropts.json_string = true;
		ropts.anchored = false;
		ropts.max_dfa_states = max_states;
		int rc = compile_regex_to_dfa(pat->as_string(), ropts, pat_dfa, err);
		if (rc != 0)
			return fail(rc, err ? *err : "invalid regex pattern");
		has_pat = true;
	}

	RegexDfa base;
	if (s.find("const") || s.find("enum")) {
		std::vector<std::string> lits;
		if (const JsonValue *c = s.find("const")) {
			if (c->is_string())
				lits.push_back(c->as_string());
		}
		if (const JsonValue *en = s.find("enum")) {
			if (!en->is_array() || en->as_array().empty()) {
				set_err(err, "'enum' must be a non-empty array");
				return fail(-EINVAL, "'enum' must be a non-empty array");
			}
			std::vector<std::string> en_strs;
			for (const JsonValue &v : en->as_array()) {
				if (v.is_string())
					en_strs.push_back(v.as_string());
			}
			if (s.find("const")) {
				std::vector<std::string> inter;
				for (const std::string &str : lits) {
					if (std::find(en_strs.begin(), en_strs.end(), str) !=
					    en_strs.end())
						inter.push_back(str);
				}
				lits = std::move(inter);
			} else {
				lits = std::move(en_strs);
			}
		}
		std::vector<std::string> kept;
		for (const std::string &str : lits) {
			const int64_t len = static_cast<int64_t>(utf8_codepoint_len(str));
			if (len < min_len || (max_len >= 0 && len > max_len))
				continue;
			if (has_pat && !dfa_accepts(pat_dfa, str))
				continue;
			kept.push_back(str);
		}
		if (kept.empty()) {
			is_empty = true;
			return 0;
		}
		int rc = dfa_from_literals(kept, max_states, base, err);
		if (rc != 0)
			return fail(rc, err ? *err : "literal set exceeds DFA state limit");
	} else if (has_pat) {
		base = std::move(pat_dfa);
		if (min_len > 0 || max_len >= 0) {
			RegexDfa prod;
			std::string ierr;
			int rc = intersect_dfa_length(base, min_len, max_len, max_states, prod,
			                              &ierr);
			if (rc == -EINVAL) {
				is_empty = true;
				return 0;
			}
			if (rc != 0) {
				set_err(err, ierr);
				return fail(rc, ierr);
			}
			base = std::move(prod);
		}
	} else if (min_len > 0 || max_len >= 0) {
		int rc = dfa_for_length(min_len, max_len, max_states, base, err);
		if (rc != 0)
			return fail(rc, err ? *err : "string length bounds exceed DFA state limit");
	} else {
		base = dfa_any_string();
	}

	if (const JsonValue *es = s.find(k_excl_str);
	    es && es->is_array() && !es->as_array().empty()) {
		std::vector<std::string> ex_lits;
		for (const JsonValue &v : es->as_array())
			if (v.is_string())
				ex_lits.push_back(v.as_string());
		if (!ex_lits.empty()) {
			RegexDfa ex_dfa, diff;
			int rc = dfa_from_literals(ex_lits, max_states, ex_dfa, err);
			if (rc != 0)
				return fail(rc, err ? *err : "literal set exceeds DFA state limit");
			rc = dfa_binary_op(base, ex_dfa, DfaBinOp::Diff, max_states, diff,
			                   &is_empty, "", err);
			if (is_empty)
				return 0;
			if (rc != 0)
				return fail(rc, err ? *err : "string DFA operation failed");
			base = std::move(diff);
		}
	}
	if (const JsonValue *eu = s.find(k_excl_sub);
	    eu && eu->is_array() && !eu->as_array().empty()) {
		for (const JsonValue &ex_s : eu->as_array()) {
			RegexDfa ex_dfa, diff;
			bool ex_empty = false;
			int rc = compile_string_subschema_to_dfa(ex_s, max_states, ex_dfa, ex_empty,
			                                         err);
			if (rc != 0)
				return rc;
			if (ex_empty)
				continue;
			rc = dfa_binary_op(base, ex_dfa, DfaBinOp::Diff, max_states, diff,
			                   &is_empty, "", err);
			if (is_empty)
				return 0;
			if (rc != 0)
				return fail(rc, err ? *err : "string DFA operation failed");
			base = std::move(diff);
		}
	}

	if (any_of) {
		if (!any_of->is_array() || any_of->as_array().empty()) {
			set_err(err, "'anyOf'/'oneOf' must be a non-empty array");
			return fail(-EINVAL, "'anyOf'/'oneOf' must be a non-empty array");
		}
		if (any_of->as_array().size() > 32u) {
			set_err(err, "too many 'anyOf'/'oneOf' branches in string sub-schema");
			return fail(-ENOTSUP,
			            "too many 'anyOf'/'oneOf' branches in string sub-schema");
		}
		RegexDfa uni;
		bool any_live = false;
		for (const JsonValue &sub : any_of->as_array()) {
			RegexDfa bd;
			bool bempty = false;
			int rc = compile_string_subschema_to_dfa(sub, max_states, bd, bempty, err);
			if (rc != 0)
				return rc;
			if (bempty)
				continue;
			if (!any_live) {
				uni = std::move(bd);
				any_live = true;
			} else {
				RegexDfa merged;
				bool uempty = false;
				rc = dfa_binary_op(uni, bd, DfaBinOp::Or, max_states, merged,
				                   &uempty, "", err);
				if (rc != 0)
					return fail(rc, err ? *err : "string DFA operation failed");
				uni = std::move(merged);
			}
		}
		if (!any_live) {
			is_empty = true;
			return 0;
		}
		RegexDfa inter;
		int rc = dfa_binary_op(base, uni, DfaBinOp::And, max_states, inter, &is_empty, "",
		                       err);
		if (is_empty)
			return 0;
		if (rc != 0)
			return fail(rc, err ? *err : "string DFA operation failed");
		out = std::move(inter);
		return 0;
	}
	out = std::move(base);
	return 0;
}

} /* namespace cinder */
