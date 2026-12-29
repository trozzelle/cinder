/*
 * Cinder: engine/prediction_cursor.cpp
 *
 * Implementation of PredictionCursor for speculative verification of predicted
 * outputs with localized edit parking and 3-token/2-token anchor resync.
 */

#include "text/prediction_cursor.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace cinder {

void PredictionCursor::init(std::vector<int32_t> prediction_ids,
			    bool wait_for_think_close,
			    int32_t think_close_token_id)
{
	pred_.clear();
	pred_.reserve(prediction_ids.size());
	for (int32_t id : prediction_ids) {
		if (id >= 0)
			pred_.push_back(id);
	}
	pos_                  = 0u;
	stats_                = {};
	synced_               = !pred_.empty();
	waiting_think_close_  = wait_for_think_close && think_close_token_id >= 0;
	think_close_token_id_ = think_close_token_id;
}

void PredictionCursor::reset()
{
	pred_.clear();
	pos_                  = 0u;
	stats_                = {};
	synced_               = false;
	waiting_think_close_  = false;
	think_close_token_id_ = -1;
}

bool PredictionCursor::initialized() const
{
	return !pred_.empty();
}

bool PredictionCursor::active() const
{
	return !pred_.empty() && pos_ < pred_.size() && !waiting_think_close_ && synced_;
}

bool PredictionCursor::exhausted() const
{
	return pos_ >= pred_.size();
}

size_t PredictionCursor::propose(uint32_t max_draft, std::vector<int32_t> &out_drafts) const
{
	out_drafts.clear();
	if (!active() || max_draft == 0u)
		return 0u;

	const size_t avail = pred_.size() - pos_;
	const size_t count = std::min<size_t>(max_draft, avail);
	const auto   begin = pred_.begin() + static_cast<std::ptrdiff_t>(pos_);
	out_drafts.assign(begin, begin + static_cast<std::ptrdiff_t>(count));
	return count;
}

void PredictionCursor::on_verify_result(uint32_t drafted,
					uint32_t accepted,
					int32_t bonus_token,
					const std::vector<int32_t> &recent_generated)
{
	if (accepted > drafted)
		accepted = drafted;

	stats_.accepted_tokens += accepted;
	stats_.rejected_tokens += (drafted - accepted);

	pos_ = std::min(pred_.size(), pos_ + static_cast<size_t>(accepted));

	if (accepted == drafted) {
		if (bonus_token < 0 || pos_ >= pred_.size()) {
			synced_ = (pos_ < pred_.size());
			return;
		}
		if (pred_[pos_] == bonus_token) {
			pos_ += 1u;
			synced_ = (pos_ < pred_.size());
			return;
		}
		/* Diverging bonus token: fall through to anchor resync / park. */
	}

	if (!try_resync(recent_generated))
		synced_ = false;
}

void PredictionCursor::on_standard_token(int32_t token_id,
					 const std::vector<int32_t> &recent_generated)
{
	if (token_id < 0 || pred_.empty() || pos_ >= pred_.size())
		return;

	if (waiting_think_close_) {
		if (token_id == think_close_token_id_)
			waiting_think_close_ = false;
		return;
	}

	if (!synced_) {
		(void)try_resync(recent_generated);
		return;
	}

	if (pred_[pos_] == token_id) {
		pos_ += 1u;
		synced_ = (pos_ < pred_.size());
		return;
	}

	if (!try_resync(recent_generated))
		synced_ = false;
}

PredictionStats PredictionCursor::stats() const
{
	return stats_;
}

bool PredictionCursor::try_resync(const std::vector<int32_t> &recent_generated)
{
	if (pred_.empty() || pos_ >= pred_.size())
		return false;

	const size_t window_end = std::min(pred_.size(), pos_ + kMaxResyncWindow);

	auto find_suffix = [&](size_t anchor_len) -> bool {
		if (recent_generated.size() < anchor_len)
			return false;
		if (window_end - pos_ < anchor_len)
			return false;

		const size_t suffix_off = recent_generated.size() - anchor_len;
		const size_t last_start = window_end - anchor_len;
		for (size_t idx = pos_; idx <= last_start; ++idx) {
			bool match = true;
			for (size_t j = 0u; j < anchor_len; ++j) {
				if (pred_[idx + j] != recent_generated[suffix_off + j]) {
					match = false;
					break;
				}
			}
			if (match) {
				pos_    = idx + anchor_len;
				synced_ = (pos_ < pred_.size());
				return true;
			}
		}
		return false;
	};

	if (find_suffix(3u))
		return true;
	return find_suffix(2u);
}

} /* namespace cinder */
