/*
 * Cinder: engine/prediction_cursor.h
 *
 * Stateful cursor over client-supplied predicted output tokens (OpenAI
 * `prediction` / llama.cpp predicted outputs) with speculative bonus-token
 * tracking, <think> close gating, and lookahead anchor resynchronization
 * across localized edits.
 */
#ifndef CINDER_ENGINE_PREDICTION_CURSOR_H
#define CINDER_ENGINE_PREDICTION_CURSOR_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder {

struct PredictionStats {
	uint64_t accepted_tokens = 0u;
	uint64_t rejected_tokens = 0u;
};

class PredictionCursor {
public:
	PredictionCursor() = default;

	void init(std::vector<int32_t> prediction_ids,
		  bool wait_for_think_close = false,
		  int32_t think_close_token_id = -1);
	void reset();

	bool initialized() const;
	bool active() const;
	bool exhausted() const;

	size_t propose(uint32_t max_draft, std::vector<int32_t> &out_drafts) const;
	void on_verify_result(uint32_t drafted, uint32_t accepted, int32_t bonus_token,
			      const std::vector<int32_t> &recent_generated);
	void on_standard_token(int32_t token_id, const std::vector<int32_t> &recent_generated);

	PredictionStats stats() const;

private:
	static constexpr size_t kMaxResyncWindow = 256u;

	bool try_resync(const std::vector<int32_t> &recent_generated);

	std::vector<int32_t> pred_;
	size_t               pos_                  = 0u;
	PredictionStats      stats_{};
	bool                 synced_               = false;
	bool                 waiting_think_close_  = false;
	int32_t              think_close_token_id_ = -1;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_PREDICTION_CURSOR_H */
