/*
 * Cinder: text/grammar/decimal_mod.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <numeric>

namespace cinder::grammar_internal
{

int64_t ceil_div_i64(int64_t a, int64_t d)
{
	int64_t q = a / d;
	int64_t r = a % d;
	if (r > 0)
		q++;
	return q;
}

int64_t floor_div_i64(int64_t a, int64_t d)
{
	int64_t q = a / d;
	int64_t r = a % d;
	if (r < 0)
		q--;
	return q;
}

__int128 ceil_div_i128(__int128 a, __int128 d)
{
	__int128 q = a / d;
	__int128 r = a % d;
	if (r > 0)
		q++;
	return q;
}

__int128 floor_div_i128(__int128 a, __int128 d)
{
	__int128 q = a / d;
	__int128 r = a % d;
	if (r < 0)
		q--;
	return q;
}

/* Optional '.' followed by 1..16 zeros (exact integer value as a JSON number). */
uint32_t opt_zero_frac_rule(GrammarBuilder &b)
{
	const uint32_t r = b.add_rule();
	b.add_alt(r, {});
	b.add_alt(r, {b.byte('.'), b.rep(ByteSet::of('0'), 1u, kMaxOutputFracDigits)});
	return r;
}

/*
 * Build modulo-d integer-tail DFA states mod_rules[0..d-1] where state r
 * accepts digits [0-9] transitioning to (r*10+digit)%d and can stop via end_rules[r]
 * (UINT32_MAX means cannot stop at remainder r). Unbounded multipleOf uses this
 * cyclic modulo-d DFA and therefore permits arbitrary integer digit lengths,
 * unlike range-bounded paths which enforce explicit digit bounds.
 */
std::vector<uint32_t> build_int_mod_dfa(GrammarBuilder &b, uint32_t d,
                                        const std::vector<uint32_t> &end_rules,
                                        const std::vector<uint8_t> &can_accept_bare)
{
	std::vector<uint32_t> st(d);
	for (uint32_t r = 0u; r < d; r++)
		st[r] = b.add_rule();
	for (uint32_t r = 0u; r < d && !b.over_budget(); r++) {
		if (can_accept_bare[r])
			b.add_alt(st[r], {});
		if (end_rules[r] != UINT32_MAX)
			b.add_alt(st[r], {GrammarBuilder::ref(end_rules[r])});
		std::map<uint32_t, ByteSet> by_tgt;
		for (uint32_t dig = 0u; dig <= 9u; dig++) {
			const uint32_t nr = (r * 10u + dig) % d;
			by_tgt[nr].set(static_cast<uint8_t>('0' + dig));
		}
		for (const auto &[nr, bs] : by_tgt)
			b.add_alt(st[r], {b.chars(bs), GrammarBuilder::ref(st[nr])});
	}
	return st;
}

/*
 * Build fractional digit remainder DFA after '.' for multipleOf = p / 10^s (s > 0).
 *   frac_entry[r_int]       = rule for digits after '.' starting from integer remainder r_int (0..p_int-1),
 *                             or UINT32_MAX if no valid fractional suffix exists.
 *   frac_nonzero_zero       = optional out-parameter; when non-null, receives a rule for digits after '.'
 *                             starting from r_int == 0 requiring >= 1 non-zero digit (used for '-0.<frac>'
 *                             so '-0.0' is excluded), or UINT32_MAX if dead.
 */
void build_frac_mod_dfa(GrammarBuilder &b, uint32_t p, uint32_t s, uint32_t p_int,
                        std::vector<uint32_t> &frac_entry, uint32_t *frac_nonzero_zero)
{
	static constexpr uint32_t kDead = UINT32_MAX;
	std::vector<uint64_t> pow10(s + 1u, 1u);
	for (uint32_t i = 1u; i <= s; i++)
		pow10[i] = pow10[i - 1u] * 10u;

	std::vector<std::vector<uint32_t>> st(s + 1u, std::vector<uint32_t>(p, kDead));
	/* k == s: live iff r == 0 (optional trailing zeros up to kMaxOutputFracDigits). */
	{
		const uint32_t r0 = b.add_rule();
		if (kMaxOutputFracDigits > s)
			b.add_alt(r0, {b.rep(ByteSet::of('0'), 0u, kMaxOutputFracDigits - s)});
		else
			b.add_alt(r0, {});
		st[s][0] = r0;
	}
	for (uint32_t k = s; k-- > 0u && !b.over_budget();) {
		for (uint32_t r = 0u; r < p && !b.over_budget(); r++) {
			const bool stop_ok =
				(k > 0u) && ((static_cast<uint64_t>(r) * pow10[s - k]) % p == 0u);
			std::map<uint32_t, ByteSet> by_child;
			for (uint32_t dig = 0u; dig <= 9u; dig++) {
				const uint32_t nr = (r * 10u + dig) % p;
				const uint32_t ch = st[k + 1u][nr];
				if (ch != kDead)
					by_child[ch].set(static_cast<uint8_t>('0' + dig));
			}
			if (!stop_ok && by_child.empty())
				continue;
			const uint32_t cur = b.add_rule();
			if (stop_ok)
				b.add_alt(cur, {});
			for (const auto &[ch, bs] : by_child)
				b.add_alt(cur, {b.chars(bs), GrammarBuilder::ref(ch)});
			st[k][r] = cur;
		}
	}
	frac_entry.assign(p_int, kDead);
	for (uint32_t r = 0u; r < p_int; r++)
		frac_entry[r] = st[0][r % p];

	if (!frac_nonzero_zero)
		return;

	/* Non-zero variant starting from r = 0 (tracks nz_seen in {0, 1} for -0.<frac>). */
	std::vector<uint32_t> nz_next(p, kDead); /* at k == s, nz_seen == 0 is dead */
	for (uint32_t k = s; k-- > 0u && !b.over_budget();) {
		std::vector<uint32_t> nz_cur(p, kDead);
		/* Only r == 0 can be reached with nz_seen == 0 (all preceding digits were '0')! */
		std::map<uint32_t, ByteSet> by_child;
		if (nz_next[0] != kDead)
			by_child[nz_next[0]].set('0');
		for (uint32_t dig = 1u; dig <= 9u; dig++) {
			const uint32_t nr = dig % p;
			const uint32_t ch = st[k + 1u][nr];
			if (ch != kDead)
				by_child[ch].set(static_cast<uint8_t>('0' + dig));
		}
		if (!by_child.empty()) {
			const uint32_t cur = b.add_rule();
			for (const auto &[ch, bs] : by_child)
				b.add_alt(cur, {b.chars(bs), GrammarBuilder::ref(ch)});
			nz_cur[0] = cur;
		}
		nz_next = std::move(nz_cur);
	}
	*frac_nonzero_zero = nz_next[0];
}

/*
 * Build fractional digit remainder suffix constrained to [lo_frac, hi_frac]
 * for a fixed integer part whose remainder mod p is r_start (0..p-1), where
 * multipleOf = p / 10^s (s > 0). Bounds are inclusive and have <= s digits.
 */
bool compile_frac_mod_bounded(GrammarBuilder &b, uint32_t p, uint32_t s, uint32_t r_start,
                              const std::string &lo_frac, bool has_hi, const std::string &hi_frac,
                              bool require_nonzero, uint32_t &out_rule)
{
	static constexpr uint32_t kDead = 0xFFFFFFFEu;
	std::vector<uint64_t> pow10(s + 1u, 1u);
	for (uint32_t i = 1u; i <= s; i++)
		pow10[i] = pow10[i - 1u] * 10u;

	struct Key {
		uint32_t k, r;
		uint8_t tlo, thi, nz;
		bool operator<(const Key &o) const
		{
			if (k != o.k)
				return k < o.k;
			if (r != o.r)
				return r < o.r;
			if (tlo != o.tlo)
				return tlo < o.tlo;
			if (thi != o.thi)
				return thi < o.thi;
			return nz < o.nz;
		}
	};
	std::map<Key, uint32_t> memo;
	auto solve = [&](auto &&self, uint32_t k, uint32_t r, bool tlo, bool thi,
	                 bool nz_seen) -> uint32_t {
		const Key key{k, r, static_cast<uint8_t>(tlo), static_cast<uint8_t>(thi),
		              static_cast<uint8_t>(nz_seen)};
		if (auto it = memo.find(key); it != memo.end())
			return it->second;
		if (b.over_budget())
			return memo[key] = kDead;
		if (k == s) {
			if (r != 0u || (require_nonzero && !nz_seen))
				return memo[key] = kDead;
			const uint32_t rule = b.add_rule();
			if (kMaxOutputFracDigits > s)
				b.add_alt(rule,
				          {b.rep(ByteSet::of('0'), 0u, kMaxOutputFracDigits - s)});
			else
				b.add_alt(rule, {});
			return memo[key] = rule;
		}
		const bool stop_ok = (k > 0u) &&
		                     ((static_cast<uint64_t>(r) * pow10[s - k]) % p == 0u) &&
		                     (!tlo || k >= lo_frac.size()) && (!require_nonzero || nz_seen);
		const char d_lo = tlo ? (k < lo_frac.size() ? lo_frac[k] : '0') : '0';
		const char d_hi = thi ? (k < hi_frac.size() ? hi_frac[k] : '0') : '9';
		std::map<uint32_t, ByteSet> by_child;
		for (char dc = d_lo; dc <= d_hi; dc++) {
			const uint32_t dig = static_cast<uint32_t>(dc - '0');
			const uint32_t nr = (r * 10u + dig) % p;
			const uint32_t ch = self(self, k + 1u, nr, tlo && (dc == d_lo),
			                         thi && (dc == d_hi), nz_seen || (dig != 0u));
			if (ch != kDead)
				by_child[ch].set(static_cast<uint8_t>(dc));
		}
		if (!stop_ok && by_child.empty())
			return memo[key] = kDead;
		const uint32_t cur = b.add_rule();
		if (stop_ok)
			b.add_alt(cur, {});
		for (const auto &[ch, bs] : by_child)
			b.add_alt(cur, {b.chars(bs), GrammarBuilder::ref(ch)});
		return memo[key] = cur;
	};

	const bool allow_no_dot = !require_nonzero && lo_frac.empty() &&
	                          ((static_cast<uint64_t>(r_start) * pow10[s]) % p == 0u);
	const uint32_t dot_body = solve(solve, 0u, r_start % p, true, has_hi, false);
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

/*
 * Digit-DP for non-negative integer range [a, hi] (a >= 0, hi <= kMaxIntMagnitude)
 * tracking remainder modulo d, exiting at each end-of-integer with end_rules[r]
 * (and/or bare epsilon when accept_bare[r] is true).
 */
void emit_nonneg_range_mod(GrammarBuilder &b, uint64_t a, uint64_t hi, uint32_t d, bool neg_prefix,
                           const std::vector<uint32_t> &end_rules,
                           const std::vector<uint8_t> &accept_bare,
                           std::vector<GrammarBuilder::Seq> &out)
{
	static constexpr uint32_t kDead = UINT32_MAX;
	hi = std::min(hi, kMaxIntMagnitude);
	if (a > hi)
		return;
	if (a == 0u) {
		if (!neg_prefix) {
			if (accept_bare[0])
				out.push_back({b.byte('0')});
			if (end_rules[0] != UINT32_MAX)
				out.push_back({b.byte('0'), GrammarBuilder::ref(end_rules[0])});
		}
		if (hi == 0u)
			return;
		a = 1u;
	}

	/* Shared unconstrained suffix rules free_dp[rem_digits][rem] (0..16 digits left). */
	std::vector<std::vector<uint32_t>> free_dp(17u, std::vector<uint32_t>(d, kDead));
	for (uint32_t r = 0u; r < d; r++) {
		if (accept_bare[r] && end_rules[r] != UINT32_MAX) {
			const uint32_t e = b.add_rule();
			b.add_alt(e, {});
			b.add_alt(e, {GrammarBuilder::ref(end_rules[r])});
			free_dp[0][r] = e;
		} else if (accept_bare[r]) {
			const uint32_t e = b.add_rule();
			b.add_alt(e, {});
			free_dp[0][r] = e;
		} else if (end_rules[r] != UINT32_MAX) {
			free_dp[0][r] = end_rules[r];
		}
	}
	std::vector<std::vector<uint8_t>> free_done(17u, std::vector<uint8_t>(d, 0u));
	for (uint32_t r = 0u; r < d; r++)
		free_done[0][r] = 1u;
	auto get_free = [&](auto &&self, uint32_t rem_len, uint32_t r) -> uint32_t {
		if (free_done[rem_len][r])
			return free_dp[rem_len][r];
		free_done[rem_len][r] = 1u;
		if (b.over_budget())
			return kDead;
		std::map<uint32_t, ByteSet> by_ch;
		for (uint32_t dig = 0u; dig <= 9u; dig++) {
			const uint32_t nr = (r * 10u + dig) % d;
			const uint32_t ch = self(self, rem_len - 1u, nr);
			if (ch != kDead)
				by_ch[ch].set(static_cast<uint8_t>('0' + dig));
		}
		if (by_ch.empty())
			return kDead;
		const uint32_t cur = b.add_rule();
		for (const auto &[ch, bs] : by_ch)
			b.add_alt(cur, {b.chars(bs), GrammarBuilder::ref(ch)});
		return free_dp[rem_len][r] = cur;
	};

	const size_t la = std::to_string(a).size();
	const size_t lb = std::to_string(hi).size();
	uint64_t pow10 = 1u;
	for (size_t i = 1u; i < la; i++)
		pow10 *= 10u;

	for (size_t len = la; len <= lb && !b.over_budget(); len++, pow10 *= 10u) {
		const uint64_t lo_l = std::max(a, pow10);
		const uint64_t hi_l = std::min(hi, pow10 * 10u - 1u);
		if (lo_l > hi_l)
			continue;
		const std::string xs = std::to_string(lo_l);
		const std::string ys = std::to_string(hi_l);

		struct TKey {
			size_t pos;
			uint32_t rem;
			uint8_t tlo, thi;
			bool operator<(const TKey &o) const
			{
				if (pos != o.pos)
					return pos < o.pos;
				if (rem != o.rem)
					return rem < o.rem;
				if (tlo != o.tlo)
					return tlo < o.tlo;
				return thi < o.thi;
			}
		};
		std::map<TKey, uint32_t> tmemo;
		auto solve = [&](auto &&self, size_t pos, uint32_t rem, bool tlo,
		                 bool thi) -> uint32_t {
			if (pos == len)
				return free_dp[0][rem];
			if (!tlo && !thi)
				return get_free(get_free, static_cast<uint32_t>(len - pos), rem);
			const TKey key{pos, rem, static_cast<uint8_t>(tlo),
			               static_cast<uint8_t>(thi)};
			if (auto it = tmemo.find(key); it != tmemo.end())
				return it->second;
			if (b.over_budget())
				return tmemo[key] = kDead;
			const char d_lo = tlo ? xs[pos] : '0';
			const char d_hi = thi ? ys[pos] : '9';
			std::map<uint32_t, ByteSet> by_ch;
			for (char dc = d_lo; dc <= d_hi; dc++) {
				const uint32_t dig = static_cast<uint32_t>(dc - '0');
				const uint32_t nr = (rem * 10u + dig) % d;
				const uint32_t ch = self(self, pos + 1u, nr, tlo && (dc == d_lo),
				                         thi && (dc == d_hi));
				if (ch != kDead)
					by_ch[ch].set(static_cast<uint8_t>(dc));
			}
			if (by_ch.empty())
				return tmemo[key] = kDead;
			const uint32_t cur = b.add_rule();
			for (const auto &[ch, bs] : by_ch)
				b.add_alt(cur, {b.chars(bs), GrammarBuilder::ref(ch)});
			return tmemo[key] = cur;
		};
		const uint32_t r = solve(solve, 0u, 0u, true, true);
		if (r != kDead) {
			GrammarBuilder::Seq s;
			if (neg_prefix)
				s.push_back(b.byte('-'));
			s.push_back(GrammarBuilder::ref(r));
			out.push_back(std::move(s));
		}
	}
}

/*
 * Prefix-shared decimal literal tree for a finite list of exact multiples:
 * each entry is (shortest_spelling, is_integer, frac_len). Integer leaves
 * accept optional '.0{1,16}'; fractional leaves accept optional trailing '0's.
 */
uint32_t decimal_set_rule(GrammarBuilder &b,
                          std::vector<std::tuple<std::string, bool, uint32_t>> items)
{
	std::sort(items.begin(), items.end());
	items.erase(std::unique(items.begin(), items.end()), items.end());
	const uint32_t ozf = opt_zero_frac_rule(b);
	struct Work {
		uint32_t rule;
		size_t lo, hi, depth;
	};
	const uint32_t root = b.add_rule();
	std::vector<Work> work{{root, 0u, items.size(), 0u}};
	while (!work.empty() && !b.over_budget()) {
		const Work w = work.back();
		work.pop_back();
		size_t i = w.lo;
		if (i < w.hi && std::get<0>(items[i]).size() == w.depth) {
			const bool is_int = std::get<1>(items[i]);
			const uint32_t flen = std::get<2>(items[i]);
			if (is_int) {
				b.add_alt(w.rule, {GrammarBuilder::ref(ozf)});
			} else if (kMaxOutputFracDigits > flen) {
				b.add_alt(w.rule, {b.rep(ByteSet::of('0'), 0u,
				                         kMaxOutputFracDigits - flen)});
			} else {
				b.add_alt(w.rule, {});
			}
			i++;
		}
		while (i < w.hi && !b.over_budget()) {
			const char ch = std::get<0>(items[i])[w.depth];
			size_t j = i + 1u;
			while (j < w.hi && std::get<0>(items[j])[w.depth] == ch)
				j++;
			size_t d2 = w.depth + 1u;
			for (;;) {
				bool extend = true;
				for (size_t k = i; k < j && extend; k++)
					extend = std::get<0>(items[k]).size() > d2 &&
					         std::get<0>(items[k])[d2] ==
					                 std::get<0>(items[i])[d2];
				if (!extend)
					break;
				d2++;
			}
			GrammarBuilder::Seq s = b.literal(std::string_view(std::get<0>(items[i]))
			                                          .substr(w.depth, d2 - w.depth));
			if (j - i == 1u && std::get<0>(items[i]).size() == d2) {
				const bool is_int = std::get<1>(items[i]);
				const uint32_t flen = std::get<2>(items[i]);
				if (is_int)
					s.push_back(GrammarBuilder::ref(ozf));
				else if (kMaxOutputFracDigits > flen)
					s.push_back(b.rep(ByteSet::of('0'), 0u,
					                  kMaxOutputFracDigits - flen));
			} else {
				const uint32_t child = b.add_rule();
				s.push_back(GrammarBuilder::ref(child));
				work.push_back({child, i, j, d2});
			}
			b.add_alt(w.rule, std::move(s));
			i = j;
		}
	}
	return root;
}

std::tuple<std::string, bool, uint32_t> format_scaled_decimal(__int128 val, uint32_t s)
{
	const bool neg = val < 0;
	unsigned __int128 mag =
		neg ? static_cast<unsigned __int128>(-val) : static_cast<unsigned __int128>(val);
	uint64_t pow10 = 1u;
	for (uint32_t i = 0u; i < s; i++)
		pow10 *= 10u;
	const uint64_t ip = static_cast<uint64_t>(mag / pow10);
	const uint64_t fp = static_cast<uint64_t>(mag % pow10);
	std::string out;
	if (neg && (ip != 0u || fp != 0u))
		out.push_back('-');
	out += std::to_string(ip);
	if (fp == 0u)
		return {std::move(out), true, 0u};
	std::string fs = std::to_string(fp);
	if (fs.size() < s)
		fs.insert(0u, s - fs.size(), '0');
	while (!fs.empty() && fs.back() == '0')
		fs.pop_back();
	out.push_back('.');
	out += fs;
	return {std::move(out), false, static_cast<uint32_t>(fs.size())};
}

DecimalBound scaled_to_decimal_bound(__int128 val, uint32_t s)
{
	DecimalBound db;
	if (val == 0)
		return db;
	db.neg = val < 0;
	unsigned __int128 mag =
		db.neg ? static_cast<unsigned __int128>(-val) : static_cast<unsigned __int128>(val);
	uint64_t pow10 = 1u;
	for (uint32_t i = 0u; i < s; i++)
		pow10 *= 10u;
	db.ip = static_cast<uint64_t>(mag / pow10);
	const uint64_t fp = static_cast<uint64_t>(mag % pow10);
	if (fp != 0u) {
		db.frac = std::to_string(fp);
		if (db.frac.size() < s)
			db.frac.insert(0u, s - db.frac.size(), '0');
		while (!db.frac.empty() && db.frac.back() == '0')
			db.frac.pop_back();
	}
	return db;
}

} /* namespace cinder::grammar_internal */
