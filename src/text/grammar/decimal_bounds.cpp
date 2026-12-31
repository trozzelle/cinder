/*
 * Cinder: text/grammar/decimal_bounds.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <set>

namespace cinder::grammar_internal
{

bool is_annotation_key(const std::string &k)
{
	static const std::set<std::string> kAnn = {
		"title",     "description", "examples",         "default",         "$schema",
		"$id",       "$anchor",     "$comment",         "deprecated",      "readOnly",
		"writeOnly", "format",      "contentMediaType", "contentEncoding", "contentSchema",
		"$defs",     "definitions", "discriminator",    "example",         "strict",
		"$ref",
	};
	return kAnn.count(k) != 0u || (k.size() > 2u && k[0] == 'x' && k[1] == '-');
}

bool is_unsupported_key(const std::string &k, const JsonValue &v)
{
	static const std::set<std::string> kUnsupported = {
		"not",         "dependentSchemas", "dependencies", "unevaluatedItems",
		"$dynamicRef", "$recursiveRef",
	};
	if (kUnsupported.count(k) != 0u)
		return true;
	if (k == "uniqueItems")
		return v.as_bool(false);
	if (k == "unevaluatedProperties")
		return v.is_object();
	return false;
}

bool is_implicitly_open_object(const JsonValue *s)
{
	if (!s)
		return true;
	if (!s->is_object())
		return false;
	const JsonValue *ps = s->find("properties");
	const JsonValue *pp = s->find("patternProperties");
	const bool has_props = ps && ps->is_object() && !ps->as_object().empty();
	const bool has_pat = pp && pp->is_object() && !pp->as_object().empty();
	return !has_props && !has_pat && !s->find("additionalProperties") &&
	       !s->find("unevaluatedProperties");
}

bool parse_nonneg_int(const JsonValue &v, int64_t &out)
{
	if (!v.is_number())
		return false;
	if (v.is_int()) {
		if (v.as_int() < 0)
			return false;
		out = v.as_int();
		return true;
	}
	const double d = v.as_double();
	if (!std::isfinite(d) || d < 0.0 || d > 9.0e15 || std::floor(d) != d)
		return false;
	out = static_cast<int64_t>(d);
	return true;
}

std::string escape_json_string(std::string_view s)
{
	std::string out;
	json_append_escaped(out, s);
	return out;
}

std::string repeat_char(char c, size_t n)
{
	return std::string(n, c);
}

/* Digit-pattern sequences for equal-length decimal strings x <= y. */
void same_len_range(GrammarBuilder &b, const std::string &x, const std::string &y,
                    GrammarBuilder::Seq prefix, std::vector<GrammarBuilder::Seq> &out)
{
	const size_t n = x.size();
	if (n == 0u) {
		out.push_back(std::move(prefix));
		return;
	}
	if (x == y) {
		b.append_literal(prefix, x);
		out.push_back(std::move(prefix));
		return;
	}
	if (n == 1u) {
		prefix.push_back(
			b.chars(range_set(static_cast<uint8_t>(x[0]), static_cast<uint8_t>(y[0]))));
		out.push_back(std::move(prefix));
		return;
	}
	if (x[0] == y[0]) {
		prefix.push_back(b.byte(static_cast<uint8_t>(x[0])));
		same_len_range(b, x.substr(1), y.substr(1), std::move(prefix), out);
		return;
	}
	const std::string xr = x.substr(1), yr = y.substr(1);
	const bool x_min = xr.find_first_not_of('0') == std::string::npos;
	const bool y_max = yr.find_first_not_of('9') == std::string::npos;
	char lo_d = x[0], hi_d = y[0];
	if (!x_min) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte(static_cast<uint8_t>(x[0])));
		same_len_range(b, xr, repeat_char('9', n - 1u), std::move(p), out);
		lo_d = static_cast<char>(x[0] + 1);
	}
	if (!y_max)
		hi_d = static_cast<char>(y[0] - 1);
	if (lo_d <= hi_d) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(
			b.chars(range_set(static_cast<uint8_t>(lo_d), static_cast<uint8_t>(hi_d))));
		p.push_back(b.rep(digit_set(), static_cast<uint32_t>(n - 1u),
		                  static_cast<uint32_t>(n - 1u)));
		out.push_back(std::move(p));
	}
	if (!y_max) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte(static_cast<uint8_t>(y[0])));
		same_len_range(b, repeat_char('0', n - 1u), yr, std::move(p), out);
	}
}

/* Non-negative integer range [a, b] as digit-pattern sequences prefixed by prefix. */
void nonneg_range(GrammarBuilder &b, uint64_t a, uint64_t hi, const GrammarBuilder::Seq &prefix,
                  std::vector<GrammarBuilder::Seq> &out)
{
	hi = std::min(hi, kMaxIntMagnitude);
	if (a > hi)
		return;
	if (a == 0u) {
		GrammarBuilder::Seq p = prefix;
		p.push_back(b.byte('0'));
		out.push_back(std::move(p));
		if (hi == 0u)
			return;
		a = 1u;
	}
	const size_t la = std::to_string(a).size(), lb = std::to_string(hi).size();
	uint64_t pow10 = 1u;
	for (size_t i = 1; i < la; i++)
		pow10 *= 10u;
	for (size_t len = la; len <= lb; len++, pow10 *= 10u) {
		const uint64_t lo_l = std::max(a, pow10);
		const uint64_t hi_l = std::min(hi, pow10 * 10u - 1u);
		if (lo_l > hi_l)
			continue;
		same_len_range(b, std::to_string(lo_l), std::to_string(hi_l), prefix, out);
	}
}

/* Signed integer range; lo/hi optional (nullptr flags = unbounded). */
void int_range(GrammarBuilder &b, bool has_lo, int64_t lo, bool has_hi, int64_t hi,
               std::vector<GrammarBuilder::Seq> &out)
{
	if (!has_hi || hi >= 0) {
		const uint64_t a = (has_lo && lo > 0) ? static_cast<uint64_t>(lo) : 0u;
		nonneg_range(b, a, has_hi ? static_cast<uint64_t>(hi) : kMaxIntMagnitude, {}, out);
	}
	if (!has_lo || lo < 0) {
		const uint64_t m_lo =
			(has_hi && hi < 0) ? static_cast<uint64_t>(-(hi + 1)) + 1u : 1u;
		const uint64_t m_hi =
			has_lo ? static_cast<uint64_t>(-(lo + 1)) + 1u : kMaxIntMagnitude;
		GrammarBuilder::Seq neg;
		neg.push_back(b.byte('-'));
		nonneg_range(b, m_lo, m_hi, neg, out);
	}
}

bool json_number_to_i64(const JsonValue &v, bool ceil_mode, int64_t &out)
{
	if (v.is_int()) {
		if (v.as_int() > 9000000000000000ll || v.as_int() < -9000000000000000ll)
			return false;
		out = v.as_int();
		return true;
	}
	if (!v.is_number())
		return false;
	const double d = ceil_mode ? std::ceil(v.as_double()) : std::floor(v.as_double());
	if (!std::isfinite(d) || std::fabs(d) > 9.0e15)
		return false;
	out = static_cast<int64_t>(d);
	return true;
}

/* ------------------------------------------------------------------------ */
/* Exact fixed-decimal bounds & bounded rational multipleOf                 */
/* ------------------------------------------------------------------------ */

int json_number_to_decimal(const JsonValue &v, DecimalBound &out, uint32_t max_frac_digits)
{
	out = DecimalBound{};
	if (!v.is_number())
		return -EINVAL;
	if (v.is_int()) {
		const int64_t iv = v.as_int();
		if (iv > static_cast<int64_t>(kMaxDecimalIntMag) ||
		    iv < -static_cast<int64_t>(kMaxDecimalIntMag))
			return -ENOTSUP;
		out.neg = iv < 0;
		out.ip = iv < 0 ? static_cast<uint64_t>(-iv) : static_cast<uint64_t>(iv);
		return 0;
	}
	const double d = v.as_double();
	if (!std::isfinite(d) || std::fabs(d) > 9.0e15)
		return -ENOTSUP;
	if (d == 0.0)
		return 0;
	const bool neg = d < 0.0;
	const double ad = std::fabs(d);
	char buf[48];
	const auto [end_ptr, ec] =
		std::to_chars(buf, buf + sizeof(buf) - 1u, ad, std::chars_format::scientific);
	if (ec != std::errc{})
		return -ENOTSUP;
	*end_ptr = '\0';
	const char *p = buf;
	std::string digits;
	while (*p && *p != 'e' && *p != 'E') {
		if (*p != '.')
			digits.push_back(*p);
		p++;
	}
	int exp10 = 0;
	if (*p == 'e' || *p == 'E') {
		const char *ep = p + 1;
		if (*ep == '+')
			ep++;
		const auto [eend, eec] = std::from_chars(ep, end_ptr, exp10);
		if (eec != std::errc{} || eend != end_ptr)
			return -ENOTSUP;
	}
	while (digits.size() > 1u && digits.back() == '0')
		digits.pop_back();
	std::string ip_str, frac_str;
	if (exp10 >= 0) {
		const size_t int_len = static_cast<size_t>(exp10) + 1u;
		if (int_len > 16u)
			return -ENOTSUP;
		if (digits.size() <= int_len) {
			ip_str = digits;
			ip_str.append(int_len - digits.size(), '0');
		} else {
			ip_str = digits.substr(0u, int_len);
			frac_str = digits.substr(int_len);
		}
	} else {
		const size_t lead_z = static_cast<size_t>(-exp10 - 1);
		if (lead_z + digits.size() > max_frac_digits)
			return -ENOTSUP;
		ip_str = "0";
		frac_str.assign(lead_z, '0');
		frac_str.append(digits);
	}
	while (!frac_str.empty() && frac_str.back() == '0')
		frac_str.pop_back();
	if (frac_str.size() > max_frac_digits)
		return -ENOTSUP;
	uint64_t ip = 0u;
	for (char c : ip_str)
		ip = ip * 10u + static_cast<uint64_t>(c - '0');
	if (ip > kMaxDecimalIntMag || (ip == kMaxDecimalIntMag && !frac_str.empty()))
		return -ENOTSUP;
	out.neg = neg && (ip != 0u || !frac_str.empty());
	out.ip = ip;
	out.frac = std::move(frac_str);
	return 0;
}

int cmp_decimal_mag(uint64_t ip_a, const std::string &fa, uint64_t ip_b, const std::string &fb)
{
	if (ip_a != ip_b)
		return ip_a < ip_b ? -1 : 1;
	const int c = fa.compare(fb);
	return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

int cmp_decimal(const DecimalBound &a, const DecimalBound &b)
{
	if (a.neg != b.neg)
		return a.neg ? -1 : 1;
	const int m = cmp_decimal_mag(a.ip, a.frac, b.ip, b.frac);
	return a.neg ? -m : m;
}

/* Rule matching 1..max_len digits containing at least one non-zero digit [1-9]. */
uint32_t nonzero_digits_rule(GrammarBuilder &b, uint32_t max_len)
{
	const ByteSet nz = range_set('1', '9');
	const ByteSet dg = digit_set();
	uint32_t prev = b.add_rule();
	b.add_alt(prev, {b.chars(nz)});
	for (uint32_t k = 2u; k <= max_len; k++) {
		const uint32_t cur = b.add_rule();
		b.add_alt(cur, {b.chars(nz), b.rep(dg, 0u, k - 1u)});
		b.add_alt(cur, {b.byte('0'), GrammarBuilder::ref(prev)});
		prev = cur;
	}
	return prev;
}

/*
 * Compile optional/required '.<digits>' suffix (1..16 digits after '.') for a
 * fixed non-negative integer part, enforcing:
 *   0.F >  0.lo_frac (if lo_strict) or >= 0.lo_frac (if !lo_strict), and
 *   0.F <  0.hi_frac (if hi_strict) or <= 0.hi_frac (if !hi_strict) when has_hi.
 * Returns false if no valid decimal suffix exists.
 */
bool compile_frac_constraint(GrammarBuilder &b, const std::string &lo_frac, bool lo_strict,
                             bool has_hi, const std::string &hi_frac, bool hi_strict,
                             uint32_t &out_rule)
{
	static constexpr uint32_t kUnset = 0xFFFFFFFFu;
	static constexpr uint32_t kDead = 0xFFFFFFFEu;
	const size_t max_len = std::max(lo_frac.size(), has_hi ? hi_frac.size() : 0u);
	std::vector<std::array<std::array<uint32_t, 2>, 2>> memo(max_len + 1u);
	for (auto &row : memo)
		for (auto &col : row)
			col.fill(kUnset);

	auto solve = [&](auto &&self, size_t pos, bool tlo, bool thi) -> uint32_t {
		uint32_t &slot = memo[pos][tlo ? 1u : 0u][thi ? 1u : 0u];
		if (slot != kUnset)
			return slot;
		const uint32_t rem = kMaxOutputFracDigits - static_cast<uint32_t>(pos);
		const uint32_t min_d = (pos == 0u) ? 1u : 0u;

		if (!tlo && !thi) {
			const uint32_t r = b.add_rule();
			b.add_alt(r, {b.rep(digit_set(), min_d, rem)});
			return slot = r;
		}
		if (pos >= max_len) {
			if (tlo && !thi) {
				if (!lo_strict) {
					const uint32_t r = b.add_rule();
					b.add_alt(r, {b.rep(digit_set(), min_d, rem)});
					return slot = r;
				}
				return slot = nonzero_digits_rule(b, rem);
			}
			if (!tlo && thi) {
				if (hi_strict)
					return slot = kDead;
				const uint32_t r = b.add_rule();
				b.add_alt(r, {b.rep(ByteSet::of('0'), min_d, rem)});
				return slot = r;
			}
			/* tlo && thi at pos >= max_len: lo_frac == hi_frac. */
			if (lo_strict || hi_strict)
				return slot = kDead;
			const uint32_t r = b.add_rule();
			b.add_alt(r, {b.rep(ByteSet::of('0'), min_d, rem)});
			return slot = r;
		}

		std::vector<GrammarBuilder::Seq> alts;
		const bool can_stop = pos > 0u && (!tlo || (pos >= lo_frac.size() && !lo_strict)) &&
		                      (!thi || pos < hi_frac.size() || !hi_strict);
		if (can_stop)
			alts.push_back({});

		const char d_lo = tlo ? (pos < lo_frac.size() ? lo_frac[pos] : '0') : '0';
		const char d_hi = thi ? (pos < hi_frac.size() ? hi_frac[pos] : '0') : '9';
		if (d_lo <= d_hi) {
			if (tlo && thi && d_lo == d_hi) {
				const uint32_t ch = self(self, pos + 1u, true, true);
				if (ch != kDead)
					alts.push_back({b.byte(static_cast<uint8_t>(d_lo)),
					                GrammarBuilder::ref(ch)});
			} else {
				if (tlo) {
					const uint32_t ch = self(self, pos + 1u, true, false);
					if (ch != kDead)
						alts.push_back({b.byte(static_cast<uint8_t>(d_lo)),
						                GrammarBuilder::ref(ch)});
				}
				const char mid_lo = tlo ? static_cast<char>(d_lo + 1) : d_lo;
				const char mid_hi = thi ? static_cast<char>(d_hi - 1) : d_hi;
				if (mid_lo <= mid_hi) {
					GrammarBuilder::Seq s;
					s.push_back(
						b.chars(range_set(static_cast<uint8_t>(mid_lo),
					                          static_cast<uint8_t>(mid_hi))));
					if (rem > 1u)
						s.push_back(b.rep(digit_set(), 0u, rem - 1u));
					alts.push_back(std::move(s));
				}
				if (thi) {
					const uint32_t ch = self(self, pos + 1u, false, true);
					if (ch != kDead)
						alts.push_back({b.byte(static_cast<uint8_t>(d_hi)),
						                GrammarBuilder::ref(ch)});
				}
			}
		}
		if (alts.empty())
			return slot = kDead;
		return slot = b.alt_rule(std::move(alts));
	};

	const bool allow_no_dot =
		lo_frac.empty() && !lo_strict && (!has_hi || !hi_frac.empty() || !hi_strict);
	const uint32_t dot_body = solve(solve, 0u, true, has_hi);
	if (!allow_no_dot && dot_body == kDead)
		return false;
	std::vector<GrammarBuilder::Seq> top;
	if (allow_no_dot)
		top.push_back({});
	if (dot_body != kDead)
		top.push_back({b.byte('.'), GrammarBuilder::ref(dot_body)});
	out_rule = b.alt_rule(std::move(top));
	return true;
}

/* Emit non-negative decimal magnitude range [a, b] prefixed by optional '-'. */
void emit_decimal_mag_range(GrammarBuilder &b, bool neg, uint64_t a_ip, const std::string &a_frac,
                            bool a_strict, bool has_b, uint64_t b_ip, const std::string &b_frac,
                            bool b_strict, std::vector<GrammarBuilder::Seq> &out)
{
	if (has_b) {
		const int c = cmp_decimal_mag(a_ip, a_frac, b_ip, b_frac);
		if (c > 0 || (c == 0 && (a_strict || b_strict)))
			return;
	}
	auto emit_fixed_int = [&](uint64_t ip, const std::string &lo_f, bool lo_s, bool hhi,
	                          const std::string &hi_f, bool hi_s) {
		uint32_t frule = 0u;
		if (!compile_frac_constraint(b, lo_f, lo_s, hhi, hi_f, hi_s, frule))
			return;
		GrammarBuilder::Seq s;
		if (neg)
			s.push_back(b.byte('-'));
		b.append_literal(s, std::to_string(ip));
		s.push_back(GrammarBuilder::ref(frule));
		out.push_back(std::move(s));
	};

	if (has_b && a_ip == b_ip) {
		emit_fixed_int(a_ip, a_frac, a_strict, true, b_frac, b_strict);
		return;
	}
	const bool a_is_exact_int = a_frac.empty() && !a_strict;
	if (!a_is_exact_int)
		emit_fixed_int(a_ip, a_frac, a_strict, false, "", false);

	const uint64_t mid_lo = a_is_exact_int ? a_ip : (a_ip + 1u);
	const bool has_mid = !has_b || (b_ip >= 1u && mid_lo <= b_ip - 1u);
	if (has_mid && mid_lo <= kMaxIntMagnitude) {
		const uint64_t mid_hi = has_b ? (b_ip - 1u) : kMaxIntMagnitude;
		std::vector<GrammarBuilder::Seq> mags;
		nonneg_range(b, mid_lo, mid_hi, {}, mags);
		if (!mags.empty()) {
			GrammarBuilder::Seq s;
			if (neg)
				s.push_back(b.byte('-'));
			s.push_back(GrammarBuilder::ref(b.alt_rule(std::move(mags))));
			s.push_back(GrammarBuilder::ref(b.json_opt_frac_rule()));
			out.push_back(std::move(s));
		}
	}
	if (has_b && !(b_frac.empty() && b_strict))
		emit_fixed_int(b_ip, "", false, true, b_frac, b_strict);
}

int parse_multiple_of(const JsonValue &v, uint32_t &p_out, uint32_t &s_out, std::string &err_out)
{
	if (!v.is_number()) {
		err_out = "'multipleOf' must be a positive number";
		return -EINVAL;
	}
	const double d = v.as_double();
	if (!std::isfinite(d) || d <= 0.0) {
		err_out = "'multipleOf' must be a positive number";
		return -EINVAL;
	}
	DecimalBound dec;
	int rc = json_number_to_decimal(v, dec, kMaxMultipleOfS);
	if (rc != 0) {
		err_out = "'multipleOf' exceeds supported DFA precision/bound (p <= 1000, s <= 6)";
		return rc;
	}
	const uint32_t s = static_cast<uint32_t>(dec.frac.size());
	uint64_t pow10 = 1u;
	for (uint32_t i = 0u; i < s; i++)
		pow10 *= 10u;
	if (dec.ip > kMaxMultipleOfP || dec.ip * pow10 > kMaxMultipleOfP) {
		err_out = "'multipleOf' exceeds supported DFA bound (p <= 1000, s <= 6)";
		return -ENOTSUP;
	}
	uint64_t fval = 0u;
	for (char c : dec.frac)
		fval = fval * 10u + static_cast<uint64_t>(c - '0');
	const uint64_t p = dec.ip * pow10 + fval;
	if (p == 0u) {
		err_out = "'multipleOf' must be a positive number";
		return -EINVAL;
	}
	if (p > kMaxMultipleOfP) {
		err_out = "'multipleOf' exceeds supported DFA bound (p <= 1000, s <= 6)";
		return -ENOTSUP;
	}
	p_out = static_cast<uint32_t>(p);
	s_out = s;
	return 0;
}

} /* namespace cinder::grammar_internal */
