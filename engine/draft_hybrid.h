/*
 * Cinder: engine/draft_hybrid.h
 *
 * Pure zero-GPU PromptCopyMatcher (rolling 64-bit SplitMix/FNV hash over token
 * history with O(1) rollback/truncation) and HybridDraftArbiter implementing
 * drafter-agreement gating (--draft-hybrid-agree), 16-row verify expansion,
 * copy-tail appending, and concurrency auto-cutoff (active_slots >= C).
 */
#ifndef CINDER_ENGINE_DRAFT_HYBRID_H
#define CINDER_ENGINE_DRAFT_HYBRID_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder {

struct HybridDraftConfig {
	bool     enable_prompt_copy   = true;
	uint32_t min_match_tokens     = 8u;   /* rejects coincidental indentation */
	uint32_t copy_agree_tokens    = 1u;   /* --draft-hybrid-agree N */
	uint32_t max_verify_window    = 16u;  /* 16-row verify window */
	uint32_t max_spec_concurrency = 4u;   /* auto-disable speculation at C >= 4 */
};

class PromptCopyMatcher {
public:
	PromptCopyMatcher() = default;

	void reset();
	void append_tokens(const int32_t *tokens, size_t count);
	void truncate(size_t new_len);

	size_t                      history_len() const { return history_.size(); }
	const std::vector<int32_t> &history() const { return history_; }

	/*
	 * Finds the most recent (preferring longest on multiple candidates) match in
	 * history_ for the trailing >= min_match tokens of history_ and writes up to
	 * max_out continuation tokens into out. Returns 0 if no valid match exists.
	 */
	size_t propose_continuation(uint32_t min_match, int32_t *out, size_t max_out) const;

	/*
	 * Queries the virtual sequence formed by history_ followed by suffix[0..suffix_len-1]
	 * and returns up to max_out continuation tokens from history_.
	 */
	size_t propose_continuation_with_suffix(const int32_t *suffix,
						size_t suffix_len,
						uint32_t min_match,
						int32_t *out,
						size_t max_out) const;

private:
	static constexpr uint32_t kHashWindow = 8u;
	static constexpr size_t   kBucketBits = 15u;
	static constexpr size_t   kBucketCount = 1u << kBucketBits;
	static constexpr size_t   kBucketMask = kBucketCount - 1u;
	static constexpr size_t   kMaxProbe   = 64u;

	std::vector<int32_t> history_;
	std::vector<int32_t> head_;
	std::vector<int32_t> prev_;

	static uint32_t bucket_of_window(const int32_t *w);
	void ensure_table_allocated();
	void index_position(size_t pos);
	void unindex_position(size_t pos);
};

/*
 * Arbitrate between neural drafts and prompt-copy continuations:
 *   - Returns 0 immediately when active_slots >= cfg.max_spec_concurrency.
 *   - Promotes prompt-copy continuation (up to min(max_out, cfg.max_verify_window))
 *     when copy_agree_tokens tokens agree with neural_drafts (or copy_agree_tokens == 0)
 *     and copy extends beyond neural_drafts.
 *   - Otherwise retains neural_drafts and appends any matching history tail after
 *     neural_drafts up to min(max_out, cfg.max_verify_window).
 */
size_t arbitrate_hybrid_drafts(const HybridDraftConfig &cfg,
			       const PromptCopyMatcher &matcher,
			       const int32_t *neural_drafts,
			       size_t n_neural,
			       uint32_t active_slots,
			       int32_t *out_drafts,
			       size_t max_out);

} /* namespace cinder */

#endif /* CINDER_ENGINE_DRAFT_HYBRID_H */
