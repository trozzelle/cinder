/*
 * Cinder: engine/draft_hybrid.cpp
 *
 * Pure zero-GPU PromptCopyMatcher and HybridDraftArbiter implementation.
 */

#include "runtime/spec/draft_hybrid.h"

#include <algorithm>
#include <cstring>

namespace cinder {
namespace {

inline uint64_t splitmix64(uint64_t x)
{
	x += 0x9e3779b97f4a7c15ull;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
	return x ^ (x >> 31);
}

inline int32_t virtual_token(const std::vector<int32_t> &history,
			     const int32_t *suffix,
			     size_t suffix_len,
			     size_t idx)
{
	const size_t hlen = history.size();
	if (idx < hlen)
		return history[idx];
	(void)suffix_len;
	return suffix[idx - hlen];
}

size_t match_len_backward(const std::vector<int32_t> &history,
			  const int32_t *suffix,
			  size_t suffix_len,
			  size_t cand_end,
			  size_t query_end,
			  size_t max_check)
{
	size_t m = 0u;
	while (m < max_check) {
		const int32_t a = history[cand_end - 1u - m];
		const int32_t b = virtual_token(history, suffix, suffix_len, query_end - 1u - m);
		if (a != b)
			break;
		m++;
	}
	return m;
}

} /* namespace */

uint32_t PromptCopyMatcher::bucket_of_window(const int32_t *w)
{
	uint64_t h = 0xcbf29ce484222325ull;
	for (uint32_t i = 0u; i < kHashWindow; i++) {
		h ^= splitmix64(static_cast<uint64_t>(static_cast<uint32_t>(w[i])));
		h *= 0x100000001b3ull;
	}
	return static_cast<uint32_t>((h ^ (h >> 32)) & kBucketMask);
}

void PromptCopyMatcher::ensure_table_allocated()
{
	if (head_.empty())
		head_.assign(kBucketCount, -1);
}

void PromptCopyMatcher::index_position(size_t pos)
{
	if (pos + 1u < kHashWindow)
		return;
	ensure_table_allocated();
	const uint32_t b = bucket_of_window(&history_[pos + 1u - kHashWindow]);
	prev_[pos] = head_[b];
	head_[b]   = static_cast<int32_t>(pos);
}

void PromptCopyMatcher::unindex_position(size_t pos)
{
	if (pos + 1u < kHashWindow || head_.empty())
		return;
	const uint32_t b = bucket_of_window(&history_[pos + 1u - kHashWindow]);
	head_[b] = prev_[pos];
	prev_[pos] = -1;
}

void PromptCopyMatcher::reset()
{
	history_.clear();
	prev_.clear();
	if (!head_.empty())
		std::fill(head_.begin(), head_.end(), -1);
}

void PromptCopyMatcher::append_tokens(const int32_t *tokens, size_t count)
{
	if (!tokens || count == 0u)
		return;
	const size_t old_len = history_.size();
	history_.reserve(old_len + count);
	prev_.reserve(old_len + count);
	for (size_t i = 0u; i < count; i++) {
		const size_t pos = history_.size();
		history_.push_back(tokens[i]);
		prev_.push_back(-1);
		index_position(pos);
	}
}

void PromptCopyMatcher::truncate(size_t new_len)
{
	const size_t old_len = history_.size();
	if (new_len >= old_len)
		return;
	if (new_len == 0u) {
		reset();
		return;
	}
	for (size_t pos = old_len; pos > new_len; pos--)
		unindex_position(pos - 1u);
	history_.resize(new_len);
	prev_.resize(new_len);
}

size_t PromptCopyMatcher::propose_continuation(uint32_t min_match,
					       int32_t *out,
					       size_t max_out) const
{
	return propose_continuation_with_suffix(nullptr, 0u, min_match, out, max_out);
}

size_t PromptCopyMatcher::propose_continuation_with_suffix(const int32_t *suffix,
							   size_t suffix_len,
							   uint32_t min_match,
							   int32_t *out,
							   size_t max_out) const
{
	if (!out || max_out == 0u || min_match == 0u)
		return 0u;
	if (suffix_len > 0u && !suffix)
		return 0u;

	const size_t hlen = history_.size();
	const size_t vlen = hlen + suffix_len;
	if (hlen <= min_match || vlen < min_match)
		return 0u;

	size_t best_end = 0u;
	size_t best_len = 0u;

	if (min_match >= kHashWindow) {
		if (head_.empty())
			return 0u;
		int32_t win[kHashWindow];
		const size_t start = vlen - kHashWindow;
		for (uint32_t i = 0u; i < kHashWindow; i++)
			win[i] = virtual_token(history_, suffix, suffix_len, start + i);
		const uint32_t b = bucket_of_window(win);

		int32_t cur = head_[b];
		size_t probes = 0u;
		while (cur >= 0 && probes < kMaxProbe) {
			const size_t end = static_cast<size_t>(cur) + 1u;
			cur = prev_[static_cast<size_t>(cur)];

			/* Must sit strictly before end of history so >= 1 continuation token exists. */
			if (end >= hlen || end < min_match)
				continue;
			probes++;

			bool hash_win_ok = true;
			for (uint32_t i = 0u; i < kHashWindow; i++) {
				if (history_[end - kHashWindow + i] != win[i]) {
					hash_win_ok = false;
					break;
				}
			}
			if (!hash_win_ok)
				continue;

			const size_t max_check = std::min(end, vlen);
			const size_t m = kHashWindow +
				match_len_backward(history_, suffix, suffix_len,
						   end - kHashWindow,
						   vlen - kHashWindow,
						   max_check - kHashWindow);
			if (m >= min_match) {
				/* Because we walk from most recent to oldest, strictly longer wins;
				 * equal length preserves the first (most recent) candidate. */
				if (m > best_len) {
					best_len = m;
					best_end = end;
				}
			}
		}
	} else {
		/* Short min_match (< 8) fallback: backward scan over recent history. */
		constexpr size_t kShortScanLimit = 65536u;
		const size_t min_end = std::max<size_t>(min_match,
			(hlen > kShortScanLimit) ? (hlen - kShortScanLimit) : 0u);
		for (size_t end = hlen - 1u; end >= min_end; end--) {
			const size_t max_check = std::min(end, vlen);
			const size_t m = match_len_backward(history_, suffix, suffix_len,
							    end, vlen, max_check);
			if (m >= min_match && m > best_len) {
				best_len = m;
				best_end = end;
			}
			if (end == min_end)
				break;
		}
	}

	if (best_len < min_match || best_end >= hlen)
		return 0u;

	const size_t n_copy = std::min(max_out, hlen - best_end);
	std::memcpy(out, history_.data() + best_end, n_copy * sizeof(int32_t));
	return n_copy;
}

size_t arbitrate_hybrid_drafts(const HybridDraftConfig &cfg,
			       const PromptCopyMatcher &matcher,
			       const int32_t *neural_drafts,
			       size_t n_neural,
			       uint32_t active_slots,
			       int32_t *out_drafts,
			       size_t max_out)
{
	if (!out_drafts || max_out == 0u)
		return 0u;
	if (active_slots >= cfg.max_spec_concurrency)
		return 0u;

	const size_t cap = std::min(max_out, static_cast<size_t>(cfg.max_verify_window));
	if (cap == 0u)
		return 0u;

	if (!neural_drafts)
		n_neural = 0u;
	const size_t n_keep = std::min(n_neural, cap);

	if (!cfg.enable_prompt_copy) {
		if (n_keep > 0u)
			std::memcpy(out_drafts, neural_drafts, n_keep * sizeof(int32_t));
		return n_keep;
	}

	std::vector<int32_t> copy_buf(cap, 0);
	const size_t n_copy = matcher.propose_continuation(cfg.min_match_tokens,
							   copy_buf.data(), cap);

	if (n_copy > 0u) {
		bool agrees = false;
		if (cfg.copy_agree_tokens == 0u) {
			agrees = true;
		} else if (n_keep >= cfg.copy_agree_tokens &&
			   n_copy >= cfg.copy_agree_tokens) {
			agrees = true;
			for (uint32_t i = 0u; i < cfg.copy_agree_tokens; i++) {
				if (copy_buf[i] != neural_drafts[i]) {
					agrees = false;
					break;
				}
			}
		}

		if (agrees && (n_copy > n_keep || (n_keep == 0u && cfg.copy_agree_tokens == 0u))) {
			std::memcpy(out_drafts, copy_buf.data(), n_copy * sizeof(int32_t));
			return n_copy;
		}
	}

	if (n_keep > 0u)
		std::memcpy(out_drafts, neural_drafts, n_keep * sizeof(int32_t));

	if (n_keep > 0u && n_keep < cap) {
		const size_t tail_room = cap - n_keep;
		const size_t n_tail = matcher.propose_continuation_with_suffix(
			neural_drafts, n_keep, cfg.min_match_tokens,
			out_drafts + n_keep, tail_room);
		return n_keep + n_tail;
	}

	return n_keep;
}

} /* namespace cinder */
