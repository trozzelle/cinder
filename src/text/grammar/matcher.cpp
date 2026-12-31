/*
 * Cinder: text/grammar/matcher.cpp
 */
#include "text/grammar/internal/grammar_internal.h"

#include <algorithm>
#include <cstring>

namespace cinder
{

using namespace grammar_internal;

GrammarMatcher::GrammarMatcher(std::shared_ptr<const Grammar> g) : g_(std::move(g))
{
	arena_.reserve(4096u);
	tops_.reserve(64u);
	buf_.reserve(4096u);
	next_tops_.reserve(64u);
	saved_tops_.reserve(kMaxTopsPerState);
	reset();
}

void GrammarMatcher::reset()
{
	arena_.clear();
	tops_.clear();
	accept_ = false;
	fast_node_ = kNone;
	overflow_ = false;
	checkpoint_held_ = false;
	const Grammar &g = *g_;
	for (uint32_t a = g.alt_begin[g.root]; a < g.alt_begin[g.root + 1u]; a++)
		expand(g.alt_starts[a], kNone, -1, tops_, 0u, accept_, 0u);
}

uint32_t GrammarMatcher::new_node(uint32_t pos, uint32_t parent, uint32_t count)
{
	arena_.push_back(Node{pos, parent, count});
	return static_cast<uint32_t>(arena_.size() - 1u);
}

bool GrammarMatcher::same_chain(uint32_t a, uint32_t b) const
{
	while (a != b) {
		if (a == kNone || b == kNone)
			return false;
		const Node &na = arena_[a];
		const Node &nb = arena_[b];
		if (na.pos != nb.pos || na.count != nb.count)
			return false;
		a = na.parent;
		b = nb.parent;
	}
	return true;
}

void GrammarMatcher::add_top(std::vector<uint32_t> &out, size_t seg, uint32_t pos, uint32_t parent,
                             uint32_t count)
{
	for (size_t i = seg; i < out.size(); i++) {
		const Node &t = arena_[out[i]];
		if (t.pos == pos && t.count == count && same_chain(t.parent, parent))
			return;
	}
	if (out.size() - seg >= kMaxTopsPerState) {
		overflow_ = true; /* state no longer exact: the constraint fails safe (EOS only) */
		return;
	}
	out.push_back(new_node(pos, parent, count));
}

void GrammarMatcher::add_existing_top(std::vector<uint32_t> &out, size_t seg, uint32_t node)
{
	const Node n = arena_[node];
	for (size_t i = seg; i < out.size(); i++) {
		if (out[i] == node)
			return;
		const Node &t = arena_[out[i]];
		if (t.pos == n.pos && t.count == n.count && same_chain(t.parent, n.parent))
			return;
	}
	if (out.size() - seg >= kMaxTopsPerState) {
		overflow_ = true;
		return;
	}
	out.push_back(node);
}

namespace
{

inline uint32_t rep_next_count(const GElem &e, uint32_t count)
{
	const uint32_t nc = count + 1u;
	if (e.max == kGrammarRepInf && nc > e.min)
		return count >= e.min ? count : e.min;
	return nc;
}

} /* namespace */

void GrammarMatcher::expand(uint32_t pos, uint32_t parent, int c, std::vector<uint32_t> &out,
                            size_t seg, bool &accept, uint32_t depth)
{
	if (depth > kMaxExpandDepth) {
		overflow_ = true;
		return;
	}
	const Grammar &g = *g_;
	for (;;) {
		const GElem &e = g.elems[pos];
		switch (e.kind) {
		case GElemKind::End: {
			if (parent == kNone) {
				if (c < 0)
					accept = true;
				return;
			}
			const Node n = arena_[parent];
			pos = n.pos;
			parent = n.parent;
			continue;
		}
		case GElemKind::Chars:
			if (c < 0)
				add_top(out, seg, pos, parent, 0u);
			else if (g.sets[e.arg].test(static_cast<uint8_t>(c)))
				expand(pos + 1u, parent, -1, out, seg, accept, depth + 1u);
			return;
		case GElemKind::Rep:
			if (c < 0) {
				add_top(out, seg, pos, parent, 0u);
				return;
			}
			if (g.sets[e.arg].test(static_cast<uint8_t>(c))) {
				const uint32_t nc = rep_next_count(e, 0u);
				if (nc <= e.max)
					add_top(out, seg, pos, parent, nc);
			}
			if (e.min == 0u) {
				pos++;
				continue;
			}
			return;
		case GElemKind::Until: {
			if (c < 0) {
				add_top(out, seg, pos, parent, 0u);
				return;
			}
			const Grammar::UntilPattern &up = g.patterns[e.arg];
			const uint16_t k = up.dfa[static_cast<uint8_t>(c)];
			if (k == up.pat.size())
				expand(pos + 1u, parent, -1, out, seg, accept, depth + 1u);
			else
				add_top(out, seg, pos, parent, k);
			return;
		}
		case GElemKind::Ref: {
			const uint32_t ret = (g.elems[pos + 1u].kind == GElemKind::End)
			                             ? parent
			                             : new_node(pos + 1u, parent, 0u);
			for (uint32_t a = g.alt_begin[e.arg]; a < g.alt_begin[e.arg + 1u]; a++)
				expand(g.alt_starts[a], ret, c, out, seg, accept, depth + 1u);
			return;
		}
		}
		return;
	}
}

void GrammarMatcher::step_top(uint32_t node, uint8_t c, std::vector<uint32_t> &out, size_t seg,
                              bool &accept)
{
	const Node n = arena_[node];
	const Grammar &g = *g_;
	const GElem &e = g.elems[n.pos];
	switch (e.kind) {
	case GElemKind::Chars:
		if (g.sets[e.arg].test(c))
			expand(n.pos + 1u, n.parent, -1, out, seg, accept, 0u);
		return;
	case GElemKind::Rep:
		if (n.count < e.max && g.sets[e.arg].test(c)) {
			const uint32_t nc = rep_next_count(e, n.count);
			if (nc == n.count)
				add_existing_top(out, seg, node);
			else
				add_top(out, seg, n.pos, n.parent, nc);
		}
		if (n.count >= e.min)
			expand(n.pos + 1u, n.parent, c, out, seg, accept, 0u);
		return;
	case GElemKind::Until: {
		const Grammar::UntilPattern &up = g.patterns[e.arg];
		const uint16_t k = up.dfa[static_cast<size_t>(n.count) * 256u + c];
		if (k == up.pat.size())
			expand(n.pos + 1u, n.parent, -1, out, seg, accept, 0u);
		else if (k == n.count)
			add_existing_top(out, seg, node);
		else
			add_top(out, seg, n.pos, n.parent, k);
		return;
	}
	default:
		return;
	}
}

bool GrammarMatcher::nullable_to_end(uint32_t pos, uint32_t parent) const
{
	const Grammar &g = *g_;
	for (;;) {
		const GElem &e = g.elems[pos];
		switch (e.kind) {
		case GElemKind::End:
			if (parent == kNone)
				return true;
			pos = arena_[parent].pos;
			parent = arena_[parent].parent;
			continue;
		case GElemKind::Rep:
			if (e.min != 0u)
				return false;
			pos++;
			continue;
		case GElemKind::Ref:
			if (!g.nullable[e.arg])
				return false;
			pos++;
			continue;
		default:
			return false;
		}
	}
}

bool GrammarMatcher::can_end() const
{
	if (accept_)
		return true;
	const Grammar &g = *g_;
	for (uint32_t t : tops_) {
		const Node &n = arena_[t];
		const GElem &e = g.elems[n.pos];
		if (e.kind == GElemKind::Rep && n.count >= e.min &&
		    nullable_to_end(n.pos + 1u, n.parent))
			return true;
	}
	return false;
}

bool GrammarMatcher::advance(std::string_view bytes)
{
	if (bytes.empty())
		return true;
	const size_t mark = arena_.size();
	std::vector<uint32_t> &cur = buf_;
	cur.assign(tops_.begin(), tops_.end());
	bool acc = false;
	for (char ch : bytes) {
		next_tops_.clear();
		acc = false;
		for (uint32_t t : cur)
			step_top(t, static_cast<uint8_t>(ch), next_tops_, 0u, acc);
		if (next_tops_.empty() && !acc) {
			arena_.resize(mark);
			buf_.clear();
			return false;
		}
		cur.assign(next_tops_.begin(), next_tops_.end());
	}
	tops_.assign(cur.begin(), cur.end());
	accept_ = acc;
	buf_.clear();
	maybe_compact();
	return true;
}

bool GrammarMatcher::accepts_prefix(std::string_view bytes)
{
	const size_t mark = arena_.size();
	std::vector<uint32_t> cur(tops_.begin(), tops_.end());
	std::vector<uint32_t> nxt;
	bool acc = accept_;
	for (char ch : bytes) {
		nxt.clear();
		acc = false;
		for (uint32_t t : cur)
			step_top(t, static_cast<uint8_t>(ch), nxt, 0u, acc);
		if (nxt.empty() && !acc) {
			arena_.resize(mark);
			return false;
		}
		cur.swap(nxt);
	}
	arena_.resize(mark);
	return true;
}

void GrammarMatcher::maybe_compact()
{
	/* A held checkpoint is an arena length: compaction would renumber the nodes below it. */
	if (checkpoint_held_ || arena_.size() < kCompactThreshold)
		return;
	remap_.assign(arena_.size(), kNone);
	compact_arena_.clear();
	std::vector<uint32_t> &chain = next_tops_;
	for (uint32_t &t : tops_) {
		chain.clear();
		uint32_t cur = t;
		while (cur != kNone && remap_[cur] == kNone) {
			chain.push_back(cur);
			cur = arena_[cur].parent;
		}
		for (size_t i = chain.size(); i-- > 0;) {
			const Node &n = arena_[chain[i]];
			const uint32_t np = (n.parent == kNone) ? kNone : remap_[n.parent];
			remap_[chain[i]] = static_cast<uint32_t>(compact_arena_.size());
			compact_arena_.push_back(Node{n.pos, np, n.count});
		}
		t = remap_[t];
	}
	chain.clear();
	arena_.swap(compact_arena_);
	fast_node_ = kNone;
}

void GrammarMatcher::save_checkpoint()
{
	saved_tops_.assign(tops_.begin(), tops_.end());
	saved_arena_size_ = arena_.size();
	saved_fast_node_ = fast_node_;
	saved_fast_ok_ = fast_ok_;
	saved_accept_ = accept_;
	saved_overflow_ = overflow_;
	checkpoint_held_ = true;
}

void GrammarMatcher::restore_checkpoint()
{
	if (!checkpoint_held_)
		return;
	/*
	 * Nodes are immutable and every truncation in between rewound to a length taken after the
	 * checkpoint (compaction was deferred), so the arena still holds all nodes below the saved
	 * length unchanged: dropping the newer ones restores the stacks the saved tops point into.
	 */
	arena_.resize(saved_arena_size_);
	tops_.assign(saved_tops_.begin(), saved_tops_.end());
	fast_node_ = saved_fast_node_;
	fast_ok_ = saved_fast_ok_;
	accept_ = saved_accept_;
	overflow_ = saved_overflow_;
	checkpoint_held_ = false;
}

void GrammarMatcher::mark_tokens(uint32_t tnode)
{
	const TokenTrie::Node &n = trie_->node(tnode);
	for (uint32_t k = 0; k < n.n_toks; k++) {
		const uint32_t id = static_cast<uint32_t>(trie_->node_token(n.tok_begin + k));
		mask_[id >> 6] |= uint64_t{1} << (id & 63u);
	}
}

void GrammarMatcher::dfs(uint32_t tnode, size_t tb, size_t te)
{
	const TokenTrie::Node &n = trie_->node(tnode);
	const uint32_t e_end = n.edge_begin + n.n_edges;
	for (uint32_t ei = n.edge_begin; ei < e_end; ei++) {
		const uint8_t b = trie_->edge_byte(ei);
		const uint32_t child = trie_->edge_child(ei);
		const size_t mark = arena_.size();
		const size_t nb = buf_.size();
		bool acc = false;
		for (size_t i = tb; i < te; i++)
			step_top(buf_[i], b, buf_, nb, acc);
		const size_t ne = buf_.size();
		if (ne > nb || acc) {
			mark_tokens(child);
			if (ne > nb && trie_->node(child).n_edges > 0u)
				dfs(child, nb, ne);
		}
		buf_.resize(nb);
		arena_.resize(mark);
	}
}

bool GrammarMatcher::fast_path_ok(uint32_t top, const ByteSet &s)
{
	/* Exact only if no byte of s can also be consumed by what follows the repetition. */
	if (top == fast_node_)
		return fast_ok_;
	const Node n = arena_[top];
	const size_t mark = arena_.size();
	bool ok = true;
	for (unsigned c = 0; c < 256u && ok; c++) {
		if (!s.test(static_cast<uint8_t>(c)))
			continue;
		const size_t nb = buf_.size();
		bool acc = false;
		expand(n.pos + 1u, n.parent, static_cast<int>(c), buf_, nb, acc, 0u);
		if (buf_.size() > nb)
			ok = false;
		buf_.resize(nb);
		arena_.resize(mark);
	}
	fast_node_ = top;
	fast_ok_ = ok;
	return ok;
}

void GrammarMatcher::fill_token_mask(
	const TokenTrie &trie,
	const std::vector<std::shared_ptr<const TokenTrie::SetTable>> &set_tables, uint64_t *mask)
{
	const uint32_t words = trie.mask_words();
	std::memset(mask, 0, static_cast<size_t>(words) * sizeof(uint64_t));
	mask_ = mask;
	trie_ = &trie;
	const size_t mark = arena_.size();
	buf_.clear();

	if (tops_.size() == 1u) {
		const uint32_t top = tops_[0];
		const Node n = arena_[top];
		const GElem &e = g_->elems[n.pos];
		const TokenTrie::SetTable *tbl = nullptr;
		uint32_t set = UINT32_MAX;
		if (e.kind == GElemKind::Rep && e.max == kGrammarRepInf && n.count >= e.min) {
			set = e.arg;
			if (set < set_tables.size() && set_tables[set] &&
			    !fast_path_ok(top, g_->sets[set]))
				set = UINT32_MAX;
		} else if (e.kind == GElemKind::Until && n.count == 0u) {
			set = g_->patterns[e.arg].first_excl_set;
		}
		if (set < set_tables.size())
			tbl = set_tables[set].get();
		if (tbl) {
			for (uint32_t w = 0; w < words; w++)
				mask[w] |= tbl->allin[w];
			for (size_t i = 0; i < tbl->exit_node.size(); i++) {
				const uint32_t child = tbl->exit_node[i];
				bool acc = false;
				step_top(top, tbl->exit_byte[i], buf_, 0u, acc);
				const size_t ne = buf_.size();
				if (ne > 0u || acc) {
					mark_tokens(child);
					if (ne > 0u && trie.node(child).n_edges > 0u)
						dfs(child, 0u, ne);
				}
				buf_.clear();
				arena_.resize(mark);
			}
			mask_ = nullptr;
			trie_ = nullptr;
			return;
		}
	}

	buf_.assign(tops_.begin(), tops_.end());
	dfs(0u, 0u, buf_.size());
	buf_.clear();
	arena_.resize(mark);
	mask_ = nullptr;
	trie_ = nullptr;
}

/* ------------------------------------------------------------------------ */
/* Bounded ECMA-262 regular-subset regex compiler (AST -> NFA -> DFA -> CFG)*/
/* ------------------------------------------------------------------------ */

} /* namespace cinder */
