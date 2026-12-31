/*
 * Cinder: text/grammar/schema_scalars.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <numeric>
#include <set>

namespace cinder
{

using namespace grammar_internal;

int JsonSchemaCompiler::compile_string(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	int64_t min_len = 0, max_len = -1;
	if (const JsonValue *v = schema.find("minLength")) {
		if (!parse_nonneg_int(*v, min_len))
			return fail(-EINVAL, "'minLength' must be a non-negative integer");
	}
	if (const JsonValue *v = schema.find("maxLength")) {
		if (!parse_nonneg_int(*v, max_len))
			return fail(-EINVAL, "'maxLength' must be a non-negative integer");
	}
	if (max_len >= 0 && max_len < min_len)
		return fail_unsat("'maxLength' is smaller than 'minLength'");
	if (min_len > 4096 || max_len > 4096)
		return fail(-ENOTSUP, "string length bounds above 4096 are not supported");

	const JsonValue *excl_strs_v = schema.find(ikey("excl_str"));
	const JsonValue *excl_subs_v = schema.find(ikey("excl_sub"));
	std::vector<std::string> excl_strs;
	if (excl_strs_v && excl_strs_v->is_array()) {
		for (const JsonValue &x : excl_strs_v->as_array())
			if (x.is_string())
				excl_strs.push_back(x.as_string());
	}
	const bool has_excl_subs =
		excl_subs_v && excl_subs_v->is_array() && !excl_subs_v->as_array().empty();
	const bool has_excl = !excl_strs.empty() || has_excl_subs;

	if (schema.find("pattern") || has_excl) {
		RegexCompileOptions ropts;
		ropts.json_string = true;
		ropts.anchored = false;
		RegexDfa dfa;
		std::string rerr;
		if (const JsonValue *pat = schema.find("pattern")) {
			if (!pat->is_string())
				return fail(-EINVAL, "'pattern' must be a string");
			int rc = compile_regex_to_dfa(pat->as_string(), ropts, dfa, &rerr);
			if (rc != 0)
				return fail(rc, rerr);
			if (min_len > 0 || max_len >= 0) {
				RegexDfa prod;
				rc = intersect_dfa_length(dfa, min_len, max_len,
				                          ropts.max_dfa_states, prod, &rerr);
				if (rc != 0)
					return rc == -EINVAL ? fail_unsat(rerr) : fail(rc, rerr);
				dfa = std::move(prod);
			}
		} else if (min_len > 0 || max_len >= 0) {
			int rc = dfa_for_length(min_len, max_len, ropts.max_dfa_states, dfa, &rerr);
			if (rc != 0)
				return fail(rc, rerr);
		} else {
			dfa = dfa_any_string();
		}
		if (!excl_strs.empty()) {
			RegexDfa excl_dfa;
			int rc =
				dfa_from_literals(excl_strs, ropts.max_dfa_states, excl_dfa, &rerr);
			if (rc != 0)
				return fail(rc, rerr);
			RegexDfa diff;
			rc = dfa_binary_op(dfa, excl_dfa, DfaBinOp::Diff, ropts.max_dfa_states,
			                   diff, nullptr,
			                   "string constraints can never be satisfied", &rerr);
			if (rc != 0)
				return rc == -EINVAL ? fail_unsat(rerr) : fail(rc, rerr);
			dfa = std::move(diff);
		}
		if (has_excl_subs) {
			for (const JsonValue &ex_s : excl_subs_v->as_array()) {
				RegexDfa ex_dfa;
				bool ex_empty = false;
				int rc = compile_string_subschema_to_dfa(ex_s, ropts.max_dfa_states,
				                                         ex_dfa, ex_empty, &rerr);
				if (rc != 0)
					return rc;
				if (ex_empty)
					continue;
				RegexDfa diff;
				rc = dfa_binary_op(dfa, ex_dfa, DfaBinOp::Diff,
				                   ropts.max_dfa_states, diff, nullptr,
				                   "string constraints can never be satisfied",
				                   &rerr);
				if (rc != 0)
					return rc == -EINVAL ? fail_unsat(rerr) : fail(rc, rerr);
				dfa = std::move(diff);
			}
		}
		uint32_t body_rule = 0u;
		int rc = emit_regex_dfa(b_, dfa, true, body_rule, &rerr);
		if (rc != 0)
			return fail(rc, rerr);
		out.push_back(b_.byte('"'));
		out.push_back(GrammarBuilder::ref(body_rule));
		out.push_back(b_.byte('"'));
		return 0;
	}
	if (min_len == 0 && max_len < 0) {
		out.push_back(GrammarBuilder::ref(b_.json_string_rule()));
		return 0;
	}
	const uint32_t unit = b_.json_char_unit_rule();
	out.push_back(b_.byte('"'));
	if (max_len < 0) {
		for (int64_t i = 0; i < min_len; i++)
			out.push_back(GrammarBuilder::ref(unit));
		out.push_back(b_.rep(json_string_safe_set(), 0u, kGrammarRepInf));
		out.push_back(GrammarBuilder::ref(b_.json_string_tail_rule()));
	} else {
		out.push_back(GrammarBuilder::ref(b_.repeat_rule({GrammarBuilder::ref(unit)}, {},
		                                                 static_cast<uint32_t>(min_len),
		                                                 static_cast<uint32_t>(max_len))));
	}
	out.push_back(b_.byte('"'));
	return 0;
}

int JsonSchemaCompiler::compile_integer(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	bool has_lo = false, has_hi = false;
	int64_t lo = 0, hi = 0;
	auto take_lo = [&](int64_t v) {
		if (!has_lo || v > lo)
			lo = v;
		has_lo = true;
	};
	auto take_hi = [&](int64_t v) {
		if (!has_hi || v < hi)
			hi = v;
		has_hi = true;
	};
	const JsonValue *mn = schema.find("minimum");
	const JsonValue *mx = schema.find("maximum");
	const JsonValue *emn = schema.find("exclusiveMinimum");
	const JsonValue *emx = schema.find("exclusiveMaximum");
	if (emn && !emn->is_bool() && !emn->is_number())
		return fail(-EINVAL, "'exclusiveMinimum' must be a number or boolean");
	if (emx && !emx->is_bool() && !emx->is_number())
		return fail(-EINVAL, "'exclusiveMaximum' must be a number or boolean");
	int64_t v = 0;
	if (mn) {
		if (!json_number_to_i64(*mn, true, v))
			return fail(mn->is_number() ? -ENOTSUP : -EINVAL,
			            "'minimum' must be a number within +-9e15");
		take_lo((emn && emn->is_bool() && emn->as_bool() &&
		         mn->as_double() == static_cast<double>(v))
		                ? v + 1
		                : v);
	}
	if (mx) {
		if (!json_number_to_i64(*mx, false, v))
			return fail(mx->is_number() ? -ENOTSUP : -EINVAL,
			            "'maximum' must be a number within +-9e15");
		take_hi((emx && emx->is_bool() && emx->as_bool() &&
		         mx->as_double() == static_cast<double>(v))
		                ? v - 1
		                : v);
	}
	if (emn && emn->is_number()) {
		if (!json_number_to_i64(*emn, false, v))
			return fail(-ENOTSUP, "'exclusiveMinimum' must be a number within +-9e15");
		take_lo(v + 1);
	}
	if (emx && emx->is_number()) {
		if (!json_number_to_i64(*emx, true, v))
			return fail(-ENOTSUP, "'exclusiveMaximum' must be a number within +-9e15");
		take_hi(v - 1);
	}

	uint32_t d_int = 1u;
	if (const JsonValue *mo = schema.find("multipleOf")) {
		uint32_t p = 0u, s = 0u;
		std::string merr;
		int rc = parse_multiple_of(*mo, p, s, merr);
		if (rc != 0)
			return fail(rc, merr);
		uint64_t pow10 = 1u;
		for (uint32_t i = 0u; i < s; i++)
			pow10 *= 10u;
		const uint64_t g = std::gcd(static_cast<uint64_t>(p), pow10);
		d_int = static_cast<uint32_t>(p / g);
	}

	if (d_int == 1u) {
		if (!has_lo && !has_hi) {
			out.push_back(GrammarBuilder::ref(b_.json_integer_rule()));
			return 0;
		}
		if (has_lo && has_hi && lo > hi)
			return fail_unsat("integer bounds can never be satisfied");
		std::vector<GrammarBuilder::Seq> alts;
		int_range(b_, has_lo, lo, has_hi, hi, alts);
		if (alts.empty())
			return fail_unsat("integer bounds can never be satisfied");
		out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
		return 0;
	}

	/* Integer with multipleOf divisor d_int > 1. */
	if (!has_lo && !has_hi) {
		std::vector<uint32_t> no_end(d_int, UINT32_MAX);
		std::vector<uint8_t> bare(d_int, 0u);
		bare[0] = 1u;
		const std::vector<uint32_t> mod = build_int_mod_dfa(b_, d_int, no_end, bare);
		std::vector<GrammarBuilder::Seq> pos_nz;
		std::map<uint32_t, ByteSet> first_by_r;
		for (uint32_t dig = 1u; dig <= 9u; dig++)
			first_by_r[dig % d_int].set(static_cast<uint8_t>('0' + dig));
		for (const auto &[r, bs] : first_by_r)
			pos_nz.push_back({b_.chars(bs), GrammarBuilder::ref(mod[r])});
		const uint32_t nz_rule = b_.alt_rule(std::move(pos_nz));
		std::vector<GrammarBuilder::Seq> alts;
		alts.push_back({b_.byte('0')});
		alts.push_back({GrammarBuilder::ref(nz_rule)});
		alts.push_back({b_.byte('-'), GrammarBuilder::ref(nz_rule)});
		out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
		return 0;
	}

	const int64_t dd = static_cast<int64_t>(d_int);
	if (has_lo)
		lo = ceil_div_i64(lo, dd) * dd;
	if (has_hi)
		hi = floor_div_i64(hi, dd) * dd;
	if (has_lo && has_hi && lo > hi)
		return fail_unsat("integer bounds and 'multipleOf' can never be satisfied");
	if (has_lo && has_hi && (hi - lo) / dd <= kMaxEnumMultiples) {
		std::vector<std::string> lits;
		for (int64_t cur = lo; cur <= hi; cur += dd)
			lits.push_back(std::to_string(cur));
		out.push_back(GrammarBuilder::ref(b_.literal_set_rule(std::move(lits))));
		return 0;
	}

	std::vector<uint32_t> no_end(d_int, UINT32_MAX);
	std::vector<uint8_t> bare(d_int, 0u);
	bare[0] = 1u;
	std::vector<GrammarBuilder::Seq> alts;
	if (!has_hi || hi >= 0) {
		const uint64_t a = (has_lo && lo > 0) ? static_cast<uint64_t>(lo) : 0u;
		const uint64_t b_hi = has_hi ? static_cast<uint64_t>(hi) : kMaxIntMagnitude;
		emit_nonneg_range_mod(b_, a, b_hi, d_int, false, no_end, bare, alts);
	}
	if (!has_lo || lo < 0) {
		const uint64_t m_lo = (has_hi && hi < 0) ? static_cast<uint64_t>(-hi) : 1u;
		const uint64_t m_hi = has_lo ? static_cast<uint64_t>(-lo) : kMaxIntMagnitude;
		emit_nonneg_range_mod(b_, m_lo, m_hi, d_int, true, no_end, bare, alts);
	}
	if (b_.over_budget())
		return fail(-E2BIG, "integer bounds and 'multipleOf' exceed grammar size limits");
	if (alts.empty())
		return fail_unsat("integer bounds and 'multipleOf' can never be satisfied");
	out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
	return 0;
}

int JsonSchemaCompiler::compile_number(const JsonValue &schema, GrammarBuilder::Seq &out)
{
	bool has_lo = false, has_hi = false;
	bool strict_lo = false, strict_hi = false;
	DecimalBound lo{}, hi{};
	auto take_lo = [&](const DecimalBound &v, bool strict) {
		if (!has_lo) {
			lo = v;
			strict_lo = strict;
			has_lo = true;
			return;
		}
		const int c = cmp_decimal(v, lo);
		if (c > 0) {
			lo = v;
			strict_lo = strict;
		} else if (c == 0) {
			strict_lo = strict_lo || strict;
		}
	};
	auto take_hi = [&](const DecimalBound &v, bool strict) {
		if (!has_hi) {
			hi = v;
			strict_hi = strict;
			has_hi = true;
			return;
		}
		const int c = cmp_decimal(v, hi);
		if (c < 0) {
			hi = v;
			strict_hi = strict;
		} else if (c == 0) {
			strict_hi = strict_hi || strict;
		}
	};

	const JsonValue *mn = schema.find("minimum");
	const JsonValue *mx = schema.find("maximum");
	const JsonValue *emn = schema.find("exclusiveMinimum");
	const JsonValue *emx = schema.find("exclusiveMaximum");
	if (emn && !emn->is_bool() && !emn->is_number())
		return fail(-EINVAL, "'exclusiveMinimum' must be a number or boolean");
	if (emx && !emx->is_bool() && !emx->is_number())
		return fail(-EINVAL, "'exclusiveMaximum' must be a number or boolean");
	if (mn) {
		DecimalBound v;
		int rc = json_number_to_decimal(*mn, v, kMaxBoundFracDigits);
		if (rc != 0)
			return fail(rc, "'minimum' must be a finite number within +-9e15 and at "
			                "most 12 fractional digits");
		take_lo(v, emn && emn->is_bool() && emn->as_bool());
	}
	if (mx) {
		DecimalBound v;
		int rc = json_number_to_decimal(*mx, v, kMaxBoundFracDigits);
		if (rc != 0)
			return fail(rc, "'maximum' must be a finite number within +-9e15 and at "
			                "most 12 fractional digits");
		take_hi(v, emx && emx->is_bool() && emx->as_bool());
	}
	if (emn && emn->is_number()) {
		DecimalBound v;
		int rc = json_number_to_decimal(*emn, v, kMaxBoundFracDigits);
		if (rc != 0)
			return fail(rc, "'exclusiveMinimum' must be a finite number within +-9e15 "
			                "and at most 12 fractional digits");
		take_lo(v, true);
	}
	if (emx && emx->is_number()) {
		DecimalBound v;
		int rc = json_number_to_decimal(*emx, v, kMaxBoundFracDigits);
		if (rc != 0)
			return fail(rc, "'exclusiveMaximum' must be a finite number within +-9e15 "
			                "and at most 12 fractional digits");
		take_hi(v, true);
	}

	bool has_mo = false;
	uint32_t mo_p = 1u, mo_s = 0u;
	if (const JsonValue *mo = schema.find("multipleOf")) {
		std::string merr;
		int rc = parse_multiple_of(*mo, mo_p, mo_s, merr);
		if (rc != 0)
			return fail(rc, merr);
		has_mo = true;
	}

	if (has_lo && has_hi) {
		const int c = cmp_decimal(lo, hi);
		if (c > 0 || (c == 0 && (strict_lo || strict_hi)))
			return fail_unsat("number bounds can never be satisfied");
	}

	if (!has_lo && !has_hi && !has_mo) {
		out.push_back(GrammarBuilder::ref(b_.json_number_rule()));
		return 0;
	}

	if (!has_mo) {
		std::vector<GrammarBuilder::Seq> alts;
		/* Non-negative part: [0, +inf) intersect [lo, hi]. */
		if (!has_hi || !hi.neg) {
			const uint64_t a_ip = (has_lo && !lo.neg) ? lo.ip : 0u;
			const std::string a_frac = (has_lo && !lo.neg) ? lo.frac : std::string();
			const bool a_strict = (has_lo && !lo.neg) ? strict_lo : false;
			emit_decimal_mag_range(b_, false, a_ip, a_frac, a_strict, has_hi, hi.ip,
			                       hi.frac, strict_hi, alts);
		}
		/* Negative part: (-inf, 0) intersect [lo, hi] -> magnitude y = -x > 0 in [-hi, -lo]. */
		if (!has_lo || lo.neg) {
			const uint64_t m_lo_ip = (has_hi && hi.neg) ? hi.ip : 0u;
			const std::string m_lo_frac = (has_hi && hi.neg) ? hi.frac : std::string();
			const bool m_lo_strict =
				(has_hi && hi.neg) ? strict_hi : true; /* strictly > 0 */
			const bool has_m_hi = has_lo;
			emit_decimal_mag_range(b_, true, m_lo_ip, m_lo_frac, m_lo_strict, has_m_hi,
			                       lo.ip, lo.frac, strict_lo, alts);
		}
		if (alts.empty())
			return fail_unsat("number bounds can never be satisfied");
		out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
		return 0;
	}

	/* Number with multipleOf = mo_p / 10^mo_s. */
	uint64_t pow10_s = 1u;
	for (uint32_t i = 0u; i < mo_s; i++)
		pow10_s *= 10u;
	const uint32_t p_int =
		static_cast<uint32_t>(mo_p / std::gcd(static_cast<uint64_t>(mo_p), pow10_s));

	if (!has_lo && !has_hi) {
		std::vector<uint32_t> dot_rules(p_int, UINT32_MAX);
		std::vector<uint8_t> bare(p_int, 0u);
		bare[0] = 1u;
		uint32_t frac_nz_zero = UINT32_MAX;
		if (mo_s == 0u) {
			dot_rules[0] = opt_zero_frac_rule(b_);
			bare[0] = 0u; /* opt_zero_frac_rule already includes empty alt */
		} else {
			std::vector<uint32_t> fentry;
			build_frac_mod_dfa(b_, mo_p, mo_s, p_int, fentry, &frac_nz_zero);
			for (uint32_t r = 0u; r < p_int; r++) {
				if (fentry[r] != UINT32_MAX) {
					const uint32_t dr = b_.add_rule();
					b_.add_alt(dr,
					           {b_.byte('.'), GrammarBuilder::ref(fentry[r])});
					dot_rules[r] = dr;
				}
			}
		}

		std::vector<GrammarBuilder::Seq> alts;
		if (p_int == 1u) {
			/* Integer part unconstrained mod 1: reuse compact bounded integer body. */
			const uint32_t after = b_.add_rule();
			if (bare[0])
				b_.add_alt(after, {});
			if (dot_rules[0] != UINT32_MAX)
				b_.add_alt(after, {GrammarBuilder::ref(dot_rules[0])});
			const uint32_t nz_int = b_.add_rule();
			b_.add_alt(nz_int,
			           {b_.chars(range_set('1', '9')), b_.rep(digit_set(), 0u, 15u)});
			alts.push_back({b_.byte('0'), GrammarBuilder::ref(after)});
			alts.push_back({GrammarBuilder::ref(nz_int), GrammarBuilder::ref(after)});
			alts.push_back({b_.byte('-'), GrammarBuilder::ref(nz_int),
			                GrammarBuilder::ref(after)});
			if (frac_nz_zero != UINT32_MAX)
				alts.push_back({b_.byte('-'), b_.byte('0'), b_.byte('.'),
				                GrammarBuilder::ref(frac_nz_zero)});
		} else {
			const std::vector<uint32_t> mod =
				build_int_mod_dfa(b_, p_int, dot_rules, bare);
			std::vector<GrammarBuilder::Seq> pos_nz;
			std::map<uint32_t, ByteSet> first_by_r;
			for (uint32_t dig = 1u; dig <= 9u; dig++)
				first_by_r[dig % p_int].set(static_cast<uint8_t>('0' + dig));
			for (const auto &[r, bs] : first_by_r)
				pos_nz.push_back({b_.chars(bs), GrammarBuilder::ref(mod[r])});
			const uint32_t nz_rule = b_.alt_rule(std::move(pos_nz));
			if (bare[0])
				alts.push_back({b_.byte('0')});
			if (dot_rules[0] != UINT32_MAX)
				alts.push_back({b_.byte('0'), GrammarBuilder::ref(dot_rules[0])});
			alts.push_back({GrammarBuilder::ref(nz_rule)});
			alts.push_back({b_.byte('-'), GrammarBuilder::ref(nz_rule)});
			if (frac_nz_zero != UINT32_MAX)
				alts.push_back({b_.byte('-'), b_.byte('0'), b_.byte('.'),
				                GrammarBuilder::ref(frac_nz_zero)});
		}
		if (b_.over_budget())
			return fail(-E2BIG, "'multipleOf' grammar exceeds size limits");
		out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
		return 0;
	}

	/* Bounded number with multipleOf: compute exact integer multiple index bounds k_lo..k_hi. */
	const uint32_t S =
		std::max<uint32_t>({mo_s, has_lo ? static_cast<uint32_t>(lo.frac.size()) : 0u,
	                            has_hi ? static_cast<uint32_t>(hi.frac.size()) : 0u});
	__int128 pow10_S = 1;
	for (uint32_t i = 0u; i < S; i++)
		pow10_S *= 10;
	__int128 pow10_diff = 1;
	for (uint32_t i = mo_s; i < S; i++)
		pow10_diff *= 10;
	const __int128 step_S = static_cast<__int128>(mo_p) * pow10_diff;
	auto to_scaled_S = [&](const DecimalBound &db) -> __int128 {
		__int128 f = 0;
		for (uint32_t i = 0u; i < S; i++)
			f = f * 10 + (i < db.frac.size() ? static_cast<int>(db.frac[i] - '0') : 0);
		const __int128 mag = static_cast<__int128>(db.ip) * pow10_S + f;
		return db.neg ? -mag : mag;
	};

	__int128 k_lo = 0, k_hi = 0;
	if (has_lo) {
		const __int128 target = to_scaled_S(lo) + (strict_lo ? 1 : 0);
		k_lo = ceil_div_i128(target, step_S);
	}
	if (has_hi) {
		const __int128 target = to_scaled_S(hi) - (strict_hi ? 1 : 0);
		k_hi = floor_div_i128(target, step_S);
	}
	if (has_lo && has_hi && k_lo > k_hi)
		return fail_unsat("number bounds and 'multipleOf' can never be satisfied");

	/* Finite small set of multiples: build an exact prefix-shared decimal tree. */
	if (has_lo && has_hi && (k_hi - k_lo) <= kMaxEnumMultiples) {
		std::vector<std::tuple<std::string, bool, uint32_t>> items;
		items.reserve(static_cast<size_t>(k_hi - k_lo + 1));
		for (__int128 k = k_lo; k <= k_hi; k++)
			items.push_back(
				format_scaled_decimal(k * static_cast<__int128>(mo_p), mo_s));
		out.push_back(GrammarBuilder::ref(decimal_set_rule(b_, std::move(items))));
		return 0;
	}

	/* Large or one-sided bounded number + multipleOf: tighten to exact inclusive bounds & split. */
	const DecimalBound lo_ex =
		has_lo ? scaled_to_decimal_bound(k_lo * static_cast<__int128>(mo_p), mo_s)
		       : DecimalBound{};
	const DecimalBound hi_ex =
		has_hi ? scaled_to_decimal_bound(k_hi * static_cast<__int128>(mo_p), mo_s)
		       : DecimalBound{};

	std::vector<uint32_t> dot_rules(p_int, UINT32_MAX);
	std::vector<uint8_t> bare(p_int, 0u);
	bare[0] = 1u;
	if (mo_s == 0u) {
		dot_rules[0] = opt_zero_frac_rule(b_);
		bare[0] = 0u;
	} else {
		std::vector<uint32_t> fentry;
		build_frac_mod_dfa(b_, mo_p, mo_s, p_int, fentry);
		for (uint32_t r = 0u; r < p_int; r++) {
			if (fentry[r] != UINT32_MAX) {
				const uint32_t dr = b_.add_rule();
				b_.add_alt(dr, {b_.byte('.'), GrammarBuilder::ref(fentry[r])});
				dot_rules[r] = dr;
			}
		}
	}

	std::vector<GrammarBuilder::Seq> alts;
	auto emit_side = [&](bool neg, uint64_t a_ip, const std::string &a_frac, bool req_nz_at_a,
	                     bool has_b, uint64_t b_ip, const std::string &b_frac) {
		if (has_b) {
			const int c = cmp_decimal_mag(a_ip, a_frac, b_ip, b_frac);
			if (c > 0)
				return;
		}
		auto emit_boundary_int = [&](uint64_t ip, const std::string &lf, bool hhi,
		                             const std::string &hf, bool req_nz) {
			const uint32_t r_int = static_cast<uint32_t>(ip % p_int);
			if (mo_s == 0u) {
				if (r_int != 0u || req_nz)
					return;
				GrammarBuilder::Seq s;
				if (neg)
					s.push_back(b_.byte('-'));
				b_.append_literal(s, std::to_string(ip));
				s.push_back(GrammarBuilder::ref(dot_rules[0]));
				alts.push_back(std::move(s));
				return;
			}
			uint32_t frule = 0u;
			if (!compile_frac_mod_bounded(b_, mo_p, mo_s, r_int, lf, hhi, hf, req_nz,
			                              frule))
				return;
			GrammarBuilder::Seq s;
			if (neg)
				s.push_back(b_.byte('-'));
			b_.append_literal(s, std::to_string(ip));
			s.push_back(GrammarBuilder::ref(frule));
			alts.push_back(std::move(s));
		};
		if (has_b && a_ip == b_ip) {
			emit_boundary_int(a_ip, a_frac, true, b_frac, req_nz_at_a);
			return;
		}
		const bool a_full = a_frac.empty() && !req_nz_at_a;
		if (!a_full)
			emit_boundary_int(a_ip, a_frac, false, "", req_nz_at_a);
		const uint64_t mid_lo = a_full ? a_ip : (a_ip + 1u);
		const bool has_mid = !has_b || (b_ip >= 1u && mid_lo <= b_ip - 1u);
		if (has_mid && mid_lo <= kMaxIntMagnitude) {
			const uint64_t mid_hi = has_b ? (b_ip - 1u) : kMaxIntMagnitude;
			emit_nonneg_range_mod(b_, mid_lo, mid_hi, p_int, neg, dot_rules, bare,
			                      alts);
		}
		if (has_b)
			emit_boundary_int(b_ip, "", true, b_frac, false);
	};

	if (!has_hi || !hi_ex.neg) {
		const uint64_t a_ip = (has_lo && !lo_ex.neg) ? lo_ex.ip : 0u;
		const std::string a_frac = (has_lo && !lo_ex.neg) ? lo_ex.frac : std::string();
		emit_side(false, a_ip, a_frac, false, has_hi, hi_ex.ip, hi_ex.frac);
	}
	if (!has_lo || lo_ex.neg) {
		const uint64_t m_lo_ip = (has_hi && hi_ex.neg) ? hi_ex.ip : 0u;
		const std::string m_lo_frac = (has_hi && hi_ex.neg) ? hi_ex.frac : std::string();
		const bool req_nz = !(has_hi && hi_ex.neg); /* magnitude > 0 when crossing zero */
		emit_side(true, m_lo_ip, m_lo_frac, req_nz, has_lo, lo_ex.ip, lo_ex.frac);
	}

	if (b_.over_budget())
		return fail(-E2BIG, "number bounds and 'multipleOf' exceed grammar size limits");
	if (alts.empty())
		return fail_unsat("number bounds and 'multipleOf' can never be satisfied");
	out.push_back(GrammarBuilder::ref(b_.alt_rule(std::move(alts))));
	return 0;
}

} /* namespace cinder */
