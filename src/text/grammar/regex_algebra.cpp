/*
 * Cinder: text/grammar/regex_algebra.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/grammar/internal/regex_internal.h"

#include <algorithm>
#include <cerrno>
#include <map>
#include <queue>
#include <set>

namespace cinder::grammar_internal
{

using grammar_utf8::contains_cp;
using grammar_utf8::CpRange;
using grammar_utf8::CpSet;
using grammar_utf8::decode_utf8_cp;
using grammar_utf8::kSurrogateHi;
using grammar_utf8::kSurrogateLo;
using grammar_utf8::kUnicodeMax;
using grammar_utf8::negate_cp_set;
using grammar_utf8::normalize_cp_set;

int intersect_dfa_length(const RegexDfa &src, int64_t min_len, int64_t max_len, uint32_t max_states,
                         RegexDfa &dst, std::string *err)
{
	const uint32_t n_syms = static_cast<uint32_t>(src.alphabet.size());
	struct PKey {
		int s;
		int64_t len;
		bool operator<(const PKey &o) const
		{
			return s != o.s ? s < o.s : len < o.len;
		}
	};
	std::map<PKey, int> ids;
	std::vector<PKey> states;
	std::vector<std::vector<int>> raw_trans;
	std::vector<uint8_t> raw_accept;

	auto add_state = [&](int s, int64_t len) -> int {
		PKey k{s, len};
		auto it = ids.find(k);
		if (it != ids.end())
			return it->second;
		if (states.size() >= max_states)
			return -2;
		const int id = static_cast<int>(states.size());
		ids.emplace(k, id);
		states.push_back(k);
		raw_trans.emplace_back(n_syms, -1);
		const bool acc = src.accept[static_cast<size_t>(s)] != 0u && len >= min_len;
		raw_accept.push_back(acc ? 1u : 0u);
		return id;
	};
	if (add_state(0, 0) == -2) {
		set_err(err,
		        "regex pattern combined with minLength/maxLength exceeds DFA state limit "
		        "of " + std::to_string(max_states));
		return -E2BIG;
	}
	for (size_t qi = 0u; qi < states.size(); qi++) {
		const PKey cur = states[qi];
		if (max_len >= 0 && cur.len >= max_len)
			continue;
		const int64_t nlen =
			(max_len >= 0) ? (cur.len + 1) : std::min<int64_t>(cur.len + 1, min_len);
		for (uint32_t sym = 0u; sym < n_syms; sym++) {
			const int ns = src.trans[static_cast<size_t>(cur.s)][sym];
			if (ns < 0)
				continue;
			const int nid = add_state(ns, nlen);
			if (nid == -2) {
				set_err(err, "regex pattern combined with minLength/maxLength "
				             "exceeds DFA state limit of " +
				                     std::to_string(max_states));
				return -E2BIG;
			}
			raw_trans[qi][sym] = nid;
		}
	}

	return prune_dead_dfa_states(src.alphabet, raw_trans, raw_accept, dst,
	                             "string pattern and length bounds can never be satisfied",
	                             err);
}

void decode_utf8_codepoints(std::string_view s, std::vector<uint32_t> &cps)
{
	cps.clear();
	size_t pos = 0u;
	while (pos < s.size()) {
		uint32_t cp = 0u;
		if (!decode_utf8_cp(s, pos, cp)) {
			cp = static_cast<uint8_t>(s[pos++]);
		}
		cps.push_back(cp);
	}
}

int dfa_find_sym(const RegexDfa &dfa, uint32_t cp)
{
	for (size_t i = 0u; i < dfa.alphabet.size(); i++) {
		if (contains_cp(dfa.alphabet[i], cp))
			return static_cast<int>(i);
	}
	return -1;
}

bool dfa_accepts(const RegexDfa &dfa, std::string_view s)
{
	if (dfa.trans.empty())
		return false;
	std::vector<uint32_t> cps;
	decode_utf8_codepoints(s, cps);
	int cur = 0;
	for (uint32_t cp : cps) {
		const int sym = dfa_find_sym(dfa, cp);
		if (sym < 0)
			return false;
		cur = dfa.trans[static_cast<size_t>(cur)][static_cast<size_t>(sym)];
		if (cur < 0)
			return false;
	}
	return dfa.accept[static_cast<size_t>(cur)] != 0u;
}

RegexDfa dfa_any_string()
{
	RegexDfa d;
	CpSet all = {{0u, kSurrogateLo - 1u}, {kSurrogateHi + 1u, kUnicodeMax}};
	d.alphabet.push_back(std::move(all));
	d.trans.push_back({0});
	d.accept.push_back(1u);
	return d;
}

int dfa_for_length(int64_t min_len, int64_t max_len, uint32_t max_states, RegexDfa &out,
                   std::string *err)
{
	const int64_t need = (max_len >= 0 ? max_len : min_len) + 1;
	if (need > static_cast<int64_t>(max_states)) {
		set_err(err, "string length bounds exceed DFA state limit of " +
		                     std::to_string(max_states));
		return -E2BIG;
	}
	out = RegexDfa{};
	CpSet all = {{0u, kSurrogateLo - 1u}, {kSurrogateHi + 1u, kUnicodeMax}};
	out.alphabet.push_back(std::move(all));
	const size_t n = static_cast<size_t>(need);
	out.trans.assign(n, std::vector<int>(1u, -1));
	out.accept.assign(n, 0u);
	for (size_t i = 0u; i < n; i++) {
		if (static_cast<int64_t>(i) >= min_len)
			out.accept[i] = 1u;
		if (i + 1u < n)
			out.trans[i][0] = static_cast<int>(i + 1u);
		else if (max_len < 0)
			out.trans[i][0] = static_cast<int>(i);
	}
	return 0;
}

int dfa_from_literals(const std::vector<std::string> &lits, uint32_t max_states, RegexDfa &out,
                      std::string *err)
{
	out = RegexDfa{};
	if (lits.empty())
		return 0;
	if (max_states == 0u) {
		set_err(err, "literal set exceeds DFA state limit of 0");
		return -E2BIG;
	}
	struct TrieNode {
		std::map<uint32_t, int> next;
		bool accept = false;
	};
	std::vector<TrieNode> nodes(1u);
	std::vector<uint32_t> distinct_cps;
	std::vector<uint32_t> cps;
	for (const std::string &lit : lits) {
		decode_utf8_codepoints(lit, cps);
		int cur = 0;
		for (uint32_t cp : cps) {
			distinct_cps.push_back(cp);
			auto it = nodes[static_cast<size_t>(cur)].next.find(cp);
			if (it == nodes[static_cast<size_t>(cur)].next.end()) {
				if (nodes.size() >= max_states) {
					set_err(err, "literal set exceeds DFA state limit of " +
					                     std::to_string(max_states));
					return -E2BIG;
				}
				const int nid = static_cast<int>(nodes.size());
				nodes[static_cast<size_t>(cur)].next.emplace(cp, nid);
				nodes.emplace_back();
				cur = nid;
			} else {
				cur = it->second;
			}
		}
		nodes[static_cast<size_t>(cur)].accept = true;
	}
	std::sort(distinct_cps.begin(), distinct_cps.end());
	distinct_cps.erase(std::unique(distinct_cps.begin(), distinct_cps.end()),
	                   distinct_cps.end());

	std::map<uint32_t, uint32_t> cp_to_sym;
	CpSet used;
	for (uint32_t cp : distinct_cps) {
		cp_to_sym[cp] = static_cast<uint32_t>(out.alphabet.size());
		out.alphabet.push_back({{cp, cp}});
		used.push_back({cp, cp});
	}
	normalize_cp_set(used);
	CpSet rest = negate_cp_set(used);
	if (!rest.empty())
		out.alphabet.push_back(std::move(rest));

	const size_t n_syms = out.alphabet.size();
	out.trans.assign(nodes.size(), std::vector<int>(n_syms, -1));
	out.accept.assign(nodes.size(), 0u);
	for (size_t u = 0u; u < nodes.size(); u++) {
		out.accept[u] = nodes[u].accept ? 1u : 0u;
		for (const auto &[cp, v] : nodes[u].next)
			out.trans[u][cp_to_sym[cp]] = v;
	}
	return 0;
}

/*
 * Exact boolean product of two RegexDfas (And / Diff / Or).
 * If is_empty is non-null, an empty resulting language sets *is_empty = true,
 * clears dst, and returns 0 instead of failing with -EINVAL.
 */
int dfa_binary_op(const RegexDfa &a, const RegexDfa &b, DfaBinOp op, uint32_t max_states,
                  RegexDfa &dst, bool *is_empty, const char *unsat_msg, std::string *err)
{
	if (is_empty)
		*is_empty = false;
	const bool a_empty = a.trans.empty();
	const bool b_empty = b.trans.empty();
	if (op == DfaBinOp::And && (a_empty || b_empty)) {
		dst = RegexDfa{};
		if (is_empty) {
			*is_empty = true;
			return 0;
		}
		set_err(err, unsat_msg);
		return -EINVAL;
	}
	if (op == DfaBinOp::Diff) {
		if (a_empty) {
			dst = RegexDfa{};
			if (is_empty) {
				*is_empty = true;
				return 0;
			}
			set_err(err, unsat_msg);
			return -EINVAL;
		}
		if (b_empty) {
			dst = a;
			return 0;
		}
	}
	if (op == DfaBinOp::Or) {
		if (a_empty && b_empty) {
			dst = RegexDfa{};
			if (is_empty) {
				*is_empty = true;
				return 0;
			}
			set_err(err, unsat_msg);
			return -EINVAL;
		}
		if (a_empty) {
			dst = b;
			return 0;
		}
		if (b_empty) {
			dst = a;
			return 0;
		}
	}

	/* Refine common alphabet partition. */
	std::vector<uint32_t> bounds = {0u, kSurrogateLo, kSurrogateHi + 1u, kUnicodeMax + 1u};
	for (const CpSet &cs : a.alphabet) {
		for (const CpRange &r : cs) {
			bounds.push_back(r.lo);
			bounds.push_back(r.hi + 1u);
		}
	}
	for (const CpSet &cs : b.alphabet) {
		for (const CpRange &r : cs) {
			bounds.push_back(r.lo);
			bounds.push_back(r.hi + 1u);
		}
	}
	std::sort(bounds.begin(), bounds.end());
	bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());

	std::map<std::pair<int, int>, uint32_t> pair_map;
	std::vector<CpSet> alphabet;
	std::vector<int> map_a, map_b;
	for (size_t i = 0u; i + 1u < bounds.size(); i++) {
		const uint32_t lo = bounds[i];
		const uint32_t hi = bounds[i + 1u] - 1u;
		if (lo > hi || lo > kUnicodeMax || (lo >= kSurrogateLo && hi <= kSurrogateHi))
			continue;
		const int sa = dfa_find_sym(a, lo);
		const int sb = dfa_find_sym(b, lo);
		auto [it, ins] = pair_map.emplace(std::make_pair(sa, sb),
		                                  static_cast<uint32_t>(alphabet.size()));
		if (ins) {
			alphabet.emplace_back();
			map_a.push_back(sa);
			map_b.push_back(sb);
		}
		alphabet[it->second].push_back({lo, hi});
	}
	for (CpSet &cs : alphabet)
		normalize_cp_set(cs);
	const uint32_t n_syms = static_cast<uint32_t>(alphabet.size());

	std::map<std::pair<int, int>, int> ids;
	std::vector<std::pair<int, int>> states;
	std::vector<std::vector<int>> raw_trans;
	std::vector<uint8_t> raw_accept;

	auto add_state = [&](int sa, int sb) -> int {
		if (op == DfaBinOp::And && (sa < 0 || sb < 0))
			return -1;
		if (op == DfaBinOp::Diff && sa < 0)
			return -1;
		if (op == DfaBinOp::Or && sa < 0 && sb < 0)
			return -1;
		auto key = std::make_pair(sa, sb);
		auto it = ids.find(key);
		if (it != ids.end())
			return it->second;
		if (states.size() >= max_states)
			return -2;
		const int id = static_cast<int>(states.size());
		ids.emplace(key, id);
		states.push_back(key);
		raw_trans.emplace_back(n_syms, -1);
		const bool acc_a = sa >= 0 && a.accept[static_cast<size_t>(sa)] != 0u;
		const bool acc_b = sb >= 0 && b.accept[static_cast<size_t>(sb)] != 0u;
		const bool acc = (op == DfaBinOp::And)    ? (acc_a && acc_b)
		                 : (op == DfaBinOp::Diff) ? (acc_a && !acc_b)
		                                          : (acc_a || acc_b);
		raw_accept.push_back(acc ? 1u : 0u);
		return id;
	};

	if (add_state(0, 0) == -2) {
		set_err(err,
		        "combined regex DFA exceeds state limit of " + std::to_string(max_states));
		return -E2BIG;
	}
	for (size_t qi = 0u; qi < states.size(); qi++) {
		const auto [sa, sb] = states[qi];
		for (uint32_t sym = 0u; sym < n_syms; sym++) {
			const int nsa = (sa >= 0 && map_a[sym] >= 0)
			                        ? a.trans[static_cast<size_t>(sa)]
			                                 [static_cast<size_t>(map_a[sym])]
			                        : -1;
			const int nsb = (sb >= 0 && map_b[sym] >= 0)
			                        ? b.trans[static_cast<size_t>(sb)]
			                                 [static_cast<size_t>(map_b[sym])]
			                        : -1;
			const int nid = add_state(nsa, nsb);
			if (nid == -2) {
				set_err(err, "combined regex DFA exceeds state limit of " +
				                     std::to_string(max_states));
				return -E2BIG;
			}
			raw_trans[qi][sym] = nid;
		}
	}

	std::string prune_err;
	const int rc = prune_dead_dfa_states(std::move(alphabet), raw_trans, raw_accept, dst,
	                                     unsat_msg, &prune_err);
	if (rc == -EINVAL && is_empty) {
		*is_empty = true;
		dst = RegexDfa{};
		return 0;
	}
	if (rc != 0)
		set_err(err, prune_err);
	return rc;
}

int dfa_is_empty_intersection(const RegexDfa &a, const RegexDfa &b, uint32_t max_states,
                              bool &empty_out, std::string *err)
{
	RegexDfa tmp;
	return dfa_binary_op(a, b, DfaBinOp::And, max_states, tmp, &empty_out, "", err);
}

int dfa_forbid_substring(const RegexDfa &src, std::string_view sub, uint32_t max_states,
                         RegexDfa &dst, std::string *err)
{
	if (sub.empty() || src.trans.empty()) {
		dst = src;
		return 0;
	}
	std::vector<uint32_t> pat;
	decode_utf8_codepoints(sub, pat);
	if (pat.empty()) {
		dst = src;
		return 0;
	}
	/* Fast check: if no state in src has a path spelling pat, sub is already impossible. */
	bool can_contain = false;
	for (size_t u = 0u; u < src.trans.size() && !can_contain; u++) {
		int cur = static_cast<int>(u);
		bool ok = true;
		for (uint32_t cp : pat) {
			const int sym = dfa_find_sym(src, cp);
			if (sym < 0) {
				ok = false;
				break;
			}
			cur = src.trans[static_cast<size_t>(cur)][static_cast<size_t>(sym)];
			if (cur < 0) {
				ok = false;
				break;
			}
		}
		if (ok)
			can_contain = true;
	}
	if (!can_contain) {
		dst = src;
		return 0;
	}

	/* Build KMP complement DFA rejecting any string containing pat. */
	const size_t m = pat.size();
	std::vector<size_t> pi(m, 0u);
	for (size_t i = 1u; i < m; i++) {
		size_t k = pi[i - 1u];
		while (k > 0u && pat[k] != pat[i])
			k = pi[k - 1u];
		if (pat[k] == pat[i])
			k++;
		pi[i] = k;
	}
	std::vector<uint32_t> distinct = pat;
	std::sort(distinct.begin(), distinct.end());
	distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());

	RegexDfa kmp;
	CpSet used;
	for (uint32_t cp : distinct) {
		kmp.alphabet.push_back({{cp, cp}});
		used.push_back({cp, cp});
	}
	normalize_cp_set(used);
	CpSet rest = negate_cp_set(used);
	const bool has_rest = !rest.empty();
	if (has_rest)
		kmp.alphabet.push_back(std::move(rest));

	const size_t n_syms = kmp.alphabet.size();
	kmp.trans.assign(m, std::vector<int>(n_syms, 0));
	kmp.accept.assign(m, 1u);
	for (size_t k = 0u; k < m; k++) {
		for (size_t si = 0u; si < distinct.size(); si++) {
			const uint32_t cp = distinct[si];
			size_t nk = k;
			while (nk > 0u && pat[nk] != cp)
				nk = pi[nk - 1u];
			if (pat[nk] == cp)
				nk++;
			kmp.trans[k][si] = (nk == m) ? -1 : static_cast<int>(nk);
		}
		if (has_rest)
			kmp.trans[k][distinct.size()] = 0;
	}
	return dfa_binary_op(src, kmp, DfaBinOp::And, max_states, dst, nullptr,
	                     "regex pattern cannot match without forbidden closing sequence", err);
}

} /* namespace cinder::grammar_internal */
