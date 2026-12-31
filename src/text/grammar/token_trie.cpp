/*
 * Cinder: text/grammar/token_trie.cpp
 */
#include "text/grammar/internal/grammar_internal.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cstring>
#include <limits>

namespace cinder
{

using namespace grammar_internal;

std::shared_ptr<const TokenTrie> TokenTrie::build(const std::vector<std::string> &texts,
                                                  const std::vector<uint8_t> &excluded,
                                                  const std::vector<int32_t> &eos_ids)
{
	auto t = std::make_shared<TokenTrie>();
	t->vocab_size_ = static_cast<uint32_t>(texts.size());
	t->tok_text_ = texts;
	t->included_.assign(texts.size(), 0u);
	for (int32_t e : eos_ids) {
		if (e >= 0 && static_cast<size_t>(e) < texts.size())
			t->eos_ids_.push_back(e);
	}
	std::sort(t->eos_ids_.begin(), t->eos_ids_.end());
	t->eos_ids_.erase(std::unique(t->eos_ids_.begin(), t->eos_ids_.end()), t->eos_ids_.end());

	std::vector<int32_t> ids;
	ids.reserve(texts.size());
	for (size_t i = 0; i < texts.size(); i++) {
		if (texts[i].empty() || (i < excluded.size() && excluded[i]))
			continue;
		if (std::binary_search(t->eos_ids_.begin(), t->eos_ids_.end(),
		                       static_cast<int32_t>(i)))
			continue;
		t->included_[i] = 1u;
		ids.push_back(static_cast<int32_t>(i));
		t->max_len_ = std::max(t->max_len_, texts[i].size());
	}
	std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
		const int c = texts[static_cast<size_t>(a)].compare(texts[static_cast<size_t>(b)]);
		return c != 0 ? c < 0 : a < b;
	});

	t->nodes_.reserve(ids.size() * 2u + 1u);
	t->node_toks_.reserve(ids.size());
	struct Group {
		size_t lo, hi;
		uint8_t b;
	};
	/* Recursive construction over the sorted id range sharing a prefix of length depth. */
	auto build_node = [&](auto &&self, size_t lo, size_t hi, size_t depth) -> uint32_t {
		const uint32_t idx = static_cast<uint32_t>(t->nodes_.size());
		t->nodes_.emplace_back();
		size_t i = lo;
		const uint32_t tok_begin = static_cast<uint32_t>(t->node_toks_.size());
		while (i < hi && texts[static_cast<size_t>(ids[i])].size() == depth)
			t->node_toks_.push_back(ids[i++]);
		const size_t n_toks = t->node_toks_.size() - tok_begin;
		std::vector<Group> groups;
		while (i < hi) {
			const uint8_t b =
				static_cast<uint8_t>(texts[static_cast<size_t>(ids[i])][depth]);
			size_t j = i + 1u;
			while (j < hi &&
			       static_cast<uint8_t>(texts[static_cast<size_t>(ids[j])][depth]) == b)
				j++;
			groups.push_back(Group{i, j, b});
			i = j;
		}
		const uint32_t edge_begin = static_cast<uint32_t>(t->edge_byte_.size());
		t->edge_byte_.resize(t->edge_byte_.size() + groups.size());
		t->edge_child_.resize(t->edge_child_.size() + groups.size());
		for (size_t g = 0; g < groups.size(); g++) {
			const uint32_t child = self(self, groups[g].lo, groups[g].hi, depth + 1u);
			t->edge_byte_[edge_begin + g] = groups[g].b;
			t->edge_child_[edge_begin + g] = child;
		}
		Node &n = t->nodes_[idx];
		n.edge_begin = edge_begin;
		n.n_edges = static_cast<uint16_t>(groups.size());
		n.tok_begin = tok_begin;
		n.n_toks = static_cast<uint16_t>(std::min<size_t>(n_toks, 0xFFFFu));
		return idx;
	};
	build_node(build_node, 0u, ids.size(), 0u);
	return t;
}

std::shared_ptr<const TokenTrie> TokenTrie::build(const Tokenizer &tok)
{
	const uint32_t n = tok.vocab_size();
	std::vector<std::string> texts(n);
	std::vector<uint8_t> excluded(n, 0u);
	for (uint32_t i = 0; i < n; i++) {
		texts[i] = tok.decode_token(static_cast<int32_t>(i));
		if (tok.is_control_token(static_cast<int32_t>(i)))
			excluded[i] = 1u;
	}
	return build(texts, excluded, tok.eos_token_ids());
}

std::string_view TokenTrie::token_text(int32_t id) const
{
	if (id < 0 || static_cast<uint32_t>(id) >= vocab_size_)
		return {};
	return tok_text_[static_cast<size_t>(id)];
}

bool TokenTrie::is_eos(int32_t id) const
{
	return std::binary_search(eos_ids_.begin(), eos_ids_.end(), id);
}

std::shared_ptr<const TokenTrie::SetTable> TokenTrie::set_table(const ByteSet &s) const
{
	std::lock_guard<std::mutex> lk(cache_mu_);
	auto it = cache_.find(s);
	if (it != cache_.end())
		return it->second;

	auto tbl = std::make_shared<SetTable>();
	tbl->allin.assign(mask_words(), 0u);
	std::vector<uint32_t> stack;
	stack.push_back(0u);
	while (!stack.empty()) {
		const uint32_t ni = stack.back();
		stack.pop_back();
		const Node &n = nodes_[ni];
		for (uint32_t k = 0; k < n.n_toks; k++) {
			const int32_t id = node_toks_[n.tok_begin + k];
			tbl->allin[static_cast<size_t>(id) >> 6] |=
				uint64_t{1} << (static_cast<uint32_t>(id) & 63u);
		}
		for (uint32_t e = n.edge_begin; e < n.edge_begin + n.n_edges; e++) {
			if (s.test(edge_byte_[e])) {
				stack.push_back(edge_child_[e]);
			} else {
				tbl->exit_node.push_back(edge_child_[e]);
				tbl->exit_byte.push_back(edge_byte_[e]);
			}
		}
	}
	cache_.emplace(s, tbl);
	return tbl;
}

/* ------------------------------------------------------------------------ */
/* GrammarMatcher                                                           */
/* ------------------------------------------------------------------------ */

GrammarConstraint::GrammarConstraint(std::shared_ptr<const Grammar> g,
                                     std::shared_ptr<const TokenTrie> trie,
                                     GrammarConstraintOptions opts)
    : trie_(std::move(trie)), matcher_(g), opts_(std::move(opts))
{
	active_ = opts_.activate_after.empty();
	mask_.assign(trie_->mask_words(), 0u);
	set_tables_.resize(g->sets.size());
	for (const GElem &e : g->elems) {
		if (e.kind == GElemKind::Rep && e.max == kGrammarRepInf && !set_tables_[e.arg])
			set_tables_[e.arg] = trie_->set_table(g->sets[e.arg]);
	}
	for (const Grammar::UntilPattern &p : g->patterns) {
		if (!set_tables_[p.first_excl_set])
			set_tables_[p.first_excl_set] = trie_->set_table(g->sets[p.first_excl_set]);
	}
	eos_saved_.resize(trie_->eos_ids().size());
	if (!active_) {
		/* Trigger window: one trigger plus one token. Reserved so the inactive phase never allocates. */
		pending_.reserve(opts_.activate_after.size() + trie_->max_token_len());
		saved_pending_.reserve(opts_.activate_after.size());
	}
}

void GrammarConstraint::mask_logits(float *logits, uint32_t vocab_size)
{
	if (!active_ || !logits)
		return;
	const auto &eos = trie_->eos_ids();
	for (size_t i = 0; i < eos.size(); i++)
		eos_saved_[i] =
			(static_cast<uint32_t>(eos[i]) < vocab_size) ? logits[eos[i]] : 0.0f;

	const uint32_t words = trie_->mask_words();
	if (!failed_) {
		matcher_.fill_token_mask(*trie_, set_tables_, mask_.data());
		eos_allowed_ = matcher_.can_end();
		bool any = eos_allowed_;
		for (uint32_t w = 0; w < words && !any; w++)
			any = mask_[w] != 0u;
		/* Dead or no longer exact (state cap hit): fail safe, EOS only. */
		if (!any || matcher_.overflowed())
			failed_ = true;
	}
	if (failed_) {
		std::memset(mask_.data(), 0, static_cast<size_t>(words) * sizeof(uint64_t));
		eos_allowed_ = true;
	}

	constexpr float kNegInf = -std::numeric_limits<float>::infinity();
	const uint32_t covered = std::min(vocab_size, trie_->vocab_size());
	for (uint32_t w = 0; w < words; w++) {
		const uint64_t bits = mask_[w];
		if (bits == ~uint64_t{0})
			continue;
		const uint32_t base = w * 64u;
		const uint32_t end = std::min(base + 64u, covered);
		for (uint32_t i = base; i < end; i++) {
			if (((bits >> (i - base)) & 1u) == 0u)
				logits[i] = kNegInf;
		}
	}
	for (uint32_t i = covered; i < vocab_size; i++)
		logits[i] = kNegInf;
	if (eos_allowed_) {
		for (size_t i = 0; i < eos.size(); i++) {
			if (static_cast<uint32_t>(eos[i]) < vocab_size)
				logits[eos[i]] = eos_saved_[i];
		}
	}
}

bool GrammarConstraint::accept_token(int32_t token_id)
{
	if (!active_) {
		pending_.append(trie_->token_text(token_id));
		const std::string &trig = opts_.activate_after;
		const size_t at = pending_.find(trig);
		if (at == std::string::npos) {
			if (pending_.size() > trig.size())
				pending_.erase(0u, pending_.size() - trig.size());
			return true;
		}
		active_ = true;
		const std::string_view rest = std::string_view(pending_).substr(at + trig.size());
		const bool dead = !rest.empty() && !matcher_.advance(rest);
		pending_.clear();
		if (dead || matcher_.overflowed())
			failed_ = true;
		return true;
	}
	if (trie_->is_eos(token_id))
		return failed_ || matcher_.can_end();
	if (failed_)
		return false;
	if (!trie_->is_included(token_id) || !matcher_.advance(trie_->token_text(token_id)) ||
	    matcher_.overflowed()) {
		failed_ = true;
		return false;
	}
	return true;
}

void GrammarConstraint::save_checkpoint()
{
	matcher_.save_checkpoint();
	saved_pending_.assign(pending_);
	saved_active_ = active_;
	saved_failed_ = failed_;
	checkpoint_held_ = true;
}

void GrammarConstraint::restore_checkpoint()
{
	if (!checkpoint_held_)
		return;
	matcher_.restore_checkpoint();
	pending_.assign(saved_pending_);
	active_ = saved_active_;
	failed_ = saved_failed_;
	checkpoint_held_ = false;
}

} /* namespace cinder */
