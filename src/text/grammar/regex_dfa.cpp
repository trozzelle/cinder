/*
 * Cinder: text/grammar/regex_dfa.cpp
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

using grammar_utf8::CpRange;
using grammar_utf8::CpSet;
using grammar_utf8::kSurrogateHi;
using grammar_utf8::kSurrogateLo;
using grammar_utf8::kUnicodeMax;
using grammar_utf8::normalize_cp_set;

int prune_dead_dfa_states(std::vector<CpSet> alphabet,
                          const std::vector<std::vector<int>> &raw_trans,
                          const std::vector<uint8_t> &raw_accept, RegexDfa &out,
                          const char *unsat_msg, std::string *err)
{
	const size_t n_raw = raw_trans.size();
	const uint32_t n_syms = static_cast<uint32_t>(alphabet.size());
	std::vector<std::vector<int>> rev(n_raw);
	for (size_t u = 0u; u < n_raw; u++) {
		for (uint32_t sym = 0u; sym < n_syms; sym++) {
			const int v = raw_trans[u][sym];
			if (v >= 0)
				rev[static_cast<size_t>(v)].push_back(static_cast<int>(u));
		}
	}
	std::vector<uint8_t> live(n_raw, 0u);
	std::queue<int> q;
	for (size_t u = 0u; u < n_raw; u++) {
		if (raw_accept[u]) {
			live[u] = 1u;
			q.push(static_cast<int>(u));
		}
	}
	while (!q.empty()) {
		const int v = q.front();
		q.pop();
		for (int u : rev[static_cast<size_t>(v)]) {
			if (!live[static_cast<size_t>(u)]) {
				live[static_cast<size_t>(u)] = 1u;
				q.push(u);
			}
		}
	}
	if (n_raw == 0u || !live[0]) {
		set_err(err, unsat_msg);
		return -EINVAL;
	}
	std::vector<int> remap(n_raw, -1);
	int n_live = 0;
	for (size_t u = 0u; u < n_raw; u++) {
		if (live[u])
			remap[u] = n_live++;
	}
	out.alphabet = std::move(alphabet);
	out.trans.assign(static_cast<size_t>(n_live), std::vector<int>(n_syms, -1));
	out.accept.assign(static_cast<size_t>(n_live), 0u);
	for (size_t u = 0u; u < n_raw; u++) {
		if (remap[u] < 0)
			continue;
		const size_t nu = static_cast<size_t>(remap[u]);
		out.accept[nu] = raw_accept[u];
		for (uint32_t sym = 0u; sym < n_syms; sym++) {
			const int v = raw_trans[u][sym];
			if (v >= 0 && remap[static_cast<size_t>(v)] >= 0)
				out.trans[nu][sym] = remap[static_cast<size_t>(v)];
		}
	}
	return 0;
}

int compile_regex_to_dfa(std::string_view pattern, const RegexCompileOptions &opts, RegexDfa &dfa,
                         std::string *err)
{
	RegexParser parser(pattern, opts.max_repeat);
	uint32_t root = 0u;
	int rc = parser.parse(root);
	if (rc != 0) {
		set_err(err, parser.error());
		return rc;
	}
	const auto &nodes = parser.nodes();

	/* Build alphabet equivalence classes (minterms) across reachable CharSet nodes only. */
	std::vector<uint32_t> bounds = {0u, kSurrogateLo, kSurrogateHi + 1u, kUnicodeMax + 1u};
	std::vector<uint32_t> cs_nodes;
	{
		const size_t max_cs = static_cast<size_t>(opts.max_nfa_states) / 2u;
		std::vector<uint8_t> seen(nodes.size(), 0u);
		std::vector<uint32_t> work{root};
		seen[root] = 1u;
		while (!work.empty()) {
			const uint32_t nid = work.back();
			work.pop_back();
			const RxNode &n = nodes[nid];
			if (n.kind == RxKind::CharSet) {
				if (cs_nodes.size() >= max_cs) {
					set_err(err, "regex NFA exceeds state limit of " +
					                     std::to_string(opts.max_nfa_states));
					return -E2BIG;
				}
				cs_nodes.push_back(nid);
				for (const CpRange &r : n.cs) {
					bounds.push_back(r.lo);
					bounds.push_back(r.hi + 1u);
				}
			} else if (n.kind == RxKind::Concat || n.kind == RxKind::Alt) {
				for (uint32_t k : n.kids) {
					if (!seen[k]) {
						seen[k] = 1u;
						work.push_back(k);
					}
				}
			} else if (n.kind == RxKind::Repeat) {
				if (!seen[n.child]) {
					seen[n.child] = 1u;
					work.push_back(n.child);
				}
			}
		}
	}
	std::sort(bounds.begin(), bounds.end());
	bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());

	/* Compress elementary intervals sharing the exact same AST CharSet membership. */
	const size_t sig_words = (cs_nodes.size() + 63u) / 64u;
	std::map<std::vector<uint64_t>, uint32_t> sig_map;
	std::vector<CpSet> alphabet;
	std::vector<std::vector<uint32_t>> node_syms(nodes.size());

	for (size_t i = 0; i + 1u < bounds.size(); i++) {
		const uint32_t lo = bounds[i];
		const uint32_t hi = bounds[i + 1u] - 1u;
		if (lo > hi || lo > kUnicodeMax || (lo >= kSurrogateLo && hi <= kSurrogateHi))
			continue;
		std::vector<uint64_t> sig(sig_words, 0u);
		for (size_t ci = 0; ci < cs_nodes.size(); ci++) {
			if (contains_cp(nodes[cs_nodes[ci]].cs, lo))
				sig[ci >> 6] |= uint64_t{1} << (ci & 63u);
		}
		auto [it, inserted] = sig_map.emplace(sig, static_cast<uint32_t>(alphabet.size()));
		if (inserted) {
			const uint32_t sym = it->second;
			alphabet.emplace_back();
			for (size_t ci = 0; ci < cs_nodes.size(); ci++) {
				if ((sig[ci >> 6] >> (ci & 63u)) & 1u)
					node_syms[cs_nodes[ci]].push_back(sym);
			}
		}
		alphabet[it->second].push_back({lo, hi});
	}
	for (CpSet &cs : alphabet)
		normalize_cp_set(cs);
	const uint32_t n_syms = static_cast<uint32_t>(alphabet.size());

	/* Thompson NFA with anchor-aware epsilon edges. */
	struct NfaState {
		std::vector<uint32_t> eps;
		uint32_t anchor_start = UINT32_MAX;
		uint32_t anchor_end = UINT32_MAX;
		uint32_t char_target = UINT32_MAX;
		bool all_syms = false;
		std::vector<uint32_t> syms;
	};
	std::vector<NfaState> nfa;
	nfa.reserve(std::min<uint32_t>(opts.max_nfa_states, 128u));
	bool nfa_overflow = false;
	auto new_state = [&]() -> uint32_t {
		if (nfa.size() >= opts.max_nfa_states) {
			nfa_overflow = true;
			return 0u;
		}
		nfa.emplace_back();
		return static_cast<uint32_t>(nfa.size() - 1u);
	};

	struct Frag {
		uint32_t start = 0u;
		uint32_t end = 0u;
	};
	auto build = [&](auto &&self, uint32_t nid) -> Frag {
		if (nfa_overflow)
			return {};
		const RxNode &n = nodes[nid];
		switch (n.kind) {
		case RxKind::Empty: {
			const uint32_t s = new_state();
			return {s, s};
		}
		case RxKind::CharSet: {
			const uint32_t s = new_state();
			const uint32_t e = new_state();
			if (nfa_overflow)
				return {};
			nfa[s].char_target = e;
			nfa[s].syms = node_syms[nid];
			return {s, e};
		}
		case RxKind::AnchorStart: {
			const uint32_t s = new_state();
			const uint32_t e = new_state();
			if (nfa_overflow)
				return {};
			nfa[s].anchor_start = e;
			return {s, e};
		}
		case RxKind::AnchorEnd: {
			const uint32_t s = new_state();
			const uint32_t e = new_state();
			if (nfa_overflow)
				return {};
			nfa[s].anchor_end = e;
			return {s, e};
		}
		case RxKind::Concat: {
			Frag cur = self(self, n.kids[0]);
			for (size_t i = 1u; i < n.kids.size() && !nfa_overflow; i++) {
				Frag nxt = self(self, n.kids[i]);
				if (nfa_overflow)
					return {};
				nfa[cur.end].eps.push_back(nxt.start);
				cur.end = nxt.end;
			}
			return cur;
		}
		case RxKind::Alt: {
			const uint32_t s = new_state();
			const uint32_t e = new_state();
			for (uint32_t k : n.kids) {
				Frag sub = self(self, k);
				if (nfa_overflow)
					return {};
				nfa[s].eps.push_back(sub.start);
				nfa[sub.end].eps.push_back(e);
			}
			return {s, e};
		}
		case RxKind::Repeat: {
			Frag cur{UINT32_MAX, UINT32_MAX};
			auto append_frag = [&](Frag f) {
				if (cur.start == UINT32_MAX) {
					cur = f;
				} else {
					nfa[cur.end].eps.push_back(f.start);
					cur.end = f.end;
				}
			};
			for (uint32_t i = 0u; i < n.rmin && !nfa_overflow; i++)
				append_frag(self(self, n.child));
			if (nfa_overflow)
				return {};
			if (n.rmax == kRegexRepeatInf) {
				const uint32_t s = new_state();
				const uint32_t e = new_state();
				Frag body = self(self, n.child);
				if (nfa_overflow)
					return {};
				nfa[s].eps.push_back(body.start);
				nfa[s].eps.push_back(e);
				nfa[body.end].eps.push_back(body.start);
				nfa[body.end].eps.push_back(e);
				append_frag({s, e});
			} else {
				const uint32_t opt = n.rmax - n.rmin;
				for (uint32_t i = 0u; i < opt && !nfa_overflow; i++) {
					const uint32_t s = new_state();
					const uint32_t e = new_state();
					Frag body = self(self, n.child);
					if (nfa_overflow)
						return {};
					nfa[s].eps.push_back(body.start);
					nfa[s].eps.push_back(e);
					nfa[body.end].eps.push_back(e);
					append_frag({s, e});
				}
			}
			if (cur.start == UINT32_MAX) {
				const uint32_t s = new_state();
				return {s, s};
			}
			return cur;
		}
		}
		return {};
	};

	const Frag body = build(build, root);
	if (nfa_overflow) {
		set_err(err,
		        "regex NFA exceeds state limit of " + std::to_string(opts.max_nfa_states));
		return -E2BIG;
	}

	uint32_t nfa_start = body.start;
	uint32_t nfa_accept = body.end;
	if (!opts.anchored) {
		const uint32_t lead = new_state();
		const uint32_t trail = new_state();
		if (nfa_overflow) {
			set_err(err, "regex NFA exceeds state limit of " +
			                     std::to_string(opts.max_nfa_states));
			return -E2BIG;
		}
		nfa[lead].char_target = lead;
		nfa[lead].all_syms = true;
		nfa[lead].eps.push_back(body.start);
		nfa[body.end].eps.push_back(trail);
		nfa[trail].char_target = trail;
		nfa[trail].all_syms = true;
		nfa_start = lead;
		nfa_accept = trail;
	}

	/* Subset construction (NFA -> DFA) with explicit cap. */
	const size_t n_nfa = nfa.size();
	const size_t n_words = (n_nfa + 63u) / 64u;
	using BitVec = std::vector<uint64_t>;

	auto set_bit = [](BitVec &bv, uint32_t idx) { bv[idx >> 6] |= uint64_t{1} << (idx & 63u); };
	auto test_bit = [](const BitVec &bv, uint32_t idx) -> bool {
		return ((bv[idx >> 6] >> (idx & 63u)) & 1u) != 0u;
	};

	std::vector<uint32_t> stack;
	stack.reserve(n_nfa);
	auto eps_closure = [&](BitVec seed, bool allow_start, bool allow_end) -> BitVec {
		stack.clear();
		for (size_t w = 0; w < n_words; w++) {
			uint64_t bits = seed[w];
			while (bits != 0u) {
				const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
				stack.push_back(static_cast<uint32_t>(w * 64u + b));
				bits &= bits - 1u;
			}
		}
		while (!stack.empty()) {
			const uint32_t u = stack.back();
			stack.pop_back();
			const NfaState &st = nfa[u];
			for (uint32_t v : st.eps) {
				if (!test_bit(seed, v)) {
					set_bit(seed, v);
					stack.push_back(v);
				}
			}
			if (allow_start && st.anchor_start != UINT32_MAX &&
			    !test_bit(seed, st.anchor_start)) {
				set_bit(seed, st.anchor_start);
				stack.push_back(st.anchor_start);
			}
			if (allow_end && st.anchor_end != UINT32_MAX &&
			    !test_bit(seed, st.anchor_end)) {
				set_bit(seed, st.anchor_end);
				stack.push_back(st.anchor_end);
			}
		}
		return seed;
	};
	auto reaches_accept = [&](const BitVec &s, bool allow_start) -> bool {
		const BitVec closed = eps_closure(s, allow_start, true);
		return test_bit(closed, nfa_accept);
	};

	/* Precompute per-(state, sym) membership for fast move(). */
	std::vector<std::vector<uint32_t>> sym_sources(n_syms);
	for (uint32_t u = 0u; u < n_nfa; u++) {
		if (nfa[u].char_target == UINT32_MAX)
			continue;
		if (nfa[u].all_syms) {
			for (uint32_t sym = 0u; sym < n_syms; sym++)
				sym_sources[sym].push_back(u);
		} else {
			for (uint32_t sym : nfa[u].syms)
				sym_sources[sym].push_back(u);
		}
	}

	struct DfaKey {
		BitVec bv;
		uint8_t acc;
		bool operator<(const DfaKey &o) const
		{
			if (acc != o.acc)
				return acc < o.acc;
			return bv < o.bv;
		}
	};
	std::map<DfaKey, int> state_ids;
	std::vector<BitVec> dfa_sets;
	std::vector<std::vector<int>> raw_trans;
	std::vector<uint8_t> raw_accept;

	if (opts.max_dfa_states == 0u) {
		set_err(err, "regex DFA exceeds state limit of 0");
		return -E2BIG;
	}

	BitVec init_seed(n_words, 0u);
	set_bit(init_seed, nfa_start);
	BitVec s0 = eps_closure(std::move(init_seed), true, false);
	const uint8_t acc0 = reaches_accept(s0, true) ? 1u : 0u;
	state_ids.emplace(DfaKey{s0, acc0}, 0);
	dfa_sets.push_back(std::move(s0));
	raw_trans.emplace_back(n_syms, -1);
	raw_accept.push_back(acc0);

	for (size_t qi = 0u; qi < dfa_sets.size(); qi++) {
		for (uint32_t sym = 0u; sym < n_syms; sym++) {
			BitVec moved(n_words, 0u);
			bool any = false;
			for (uint32_t u : sym_sources[sym]) {
				if (test_bit(dfa_sets[qi], u)) {
					set_bit(moved, nfa[u].char_target);
					any = true;
				}
			}
			if (!any)
				continue;
			BitVec nxt = eps_closure(std::move(moved), false, false);
			const uint8_t acc = reaches_accept(nxt, false) ? 1u : 0u;
			DfaKey key{nxt, acc};
			auto it = state_ids.find(key);
			if (it == state_ids.end()) {
				if (dfa_sets.size() >= opts.max_dfa_states) {
					set_err(err, "regex DFA exceeds state limit of " +
					                     std::to_string(opts.max_dfa_states));
					return -E2BIG;
				}
				const int nid = static_cast<int>(dfa_sets.size());
				state_ids.emplace(std::move(key), nid);
				dfa_sets.push_back(std::move(nxt));
				raw_trans.emplace_back(n_syms, -1);
				raw_accept.push_back(acc);
				raw_trans[qi][sym] = nid;
			} else {
				raw_trans[qi][sym] = it->second;
			}
		}
	}

	return prune_dead_dfa_states(std::move(alphabet), raw_trans, raw_accept, dfa,
	                             "regex pattern can never be satisfied", err);
}

/* Intersect a compiled RegexDfa with [min_len, max_len] (max_len < 0 means unbounded). */

} /* namespace cinder::grammar_internal */
