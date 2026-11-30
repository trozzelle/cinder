/*
 * Cinder Stage 2b.3b: engine/batch_scheduler.cpp
 *
 * Iteration-level continuous batcher over multi-slot ComputeBackend with
 * chunked prefill interleaving, per-slot PrefixCache capture/restore,
 * independent sampling/stop-filtering, mid-stream cancellation, and
 * Option 2 Hybrid Speculative Auto-Switch.
 */

#include "batch_scheduler.h"
#include "prefix_cache.h"
#include "reasoning_parser.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <utility>

namespace cinder {
namespace {

using SteadyClock = std::chrono::steady_clock;

inline double elapsed_ms(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

inline double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool has_linear_layers(const ModelConfig &cfg)
{
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		if (cfg.layer_kind(l) == LayerKind::LinearAttention)
			return true;
	}
	return false;
}

bool has_recurrent_state(const ModelConfig &cfg)
{
	return has_linear_layers(cfg) || cfg.has_ple();
}

int sync_shared_direction(cinder_metal_buf_t *shared,
			  BackendKind src,
			  BackendKind dst,
			  size_t offset,
			  size_t bytes)
{
	if (!shared || bytes == 0u)
		return 0;
	if (src == BackendKind::Metal && dst != BackendKind::Metal)
		return cinder_metal_buf_sync_to_r9700(shared, offset, bytes);
	if (src != BackendKind::Metal && dst == BackendKind::Metal)
		return cinder_metal_buf_sync_to_metal(shared, offset, bytes);
	cinder_metal_barrier_publish();
	return 0;
}

inline bool is_req_cancelled(const GenerateRequest &req)
{
	return req.cancel_flag != nullptr && req.cancel_flag->load(std::memory_order_relaxed);
}

inline EngineOptions effective_opts_for(const EngineOptions &base, const GenerateRequest &req)
{
	EngineOptions eff = base;
	if (req.temperature >= 0.0f)
		eff.temperature = req.temperature;
	if (req.top_p > 0.0f)
		eff.top_p = req.top_p;
	if (req.top_k >= 0)
		eff.top_k = static_cast<uint32_t>(req.top_k);
	if (req.has_seed)
		eff.seed = req.seed;
	return eff;
}

int32_t argmax_token(const float *logits, uint32_t vocab_size)
{
	if (!logits || vocab_size == 0u)
		return 0;
	int32_t best_id = 0;
	float best_val = logits[0];
	for (uint32_t i = 1u; i < vocab_size; i++) {
		if (logits[i] > best_val) {
			best_val = logits[i];
			best_id  = static_cast<int32_t>(i);
		}
	}
	return best_id;
}

void build_filtered_probs(const float *logits,
			  uint32_t vocab_size,
			  float temperature,
			  uint32_t top_k,
			  float top_p,
			  std::vector<float> &probs)
{
	probs.assign(vocab_size, 0.0f);
	if (vocab_size == 0u)
		return;

	if (temperature <= 0.0f) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}

	const float inv_t = 1.0f / temperature;
	float max_l = -std::numeric_limits<float>::infinity();
	for (uint32_t i = 0u; i < vocab_size; i++) {
		float v = logits[i] * inv_t;
		if (v > max_l)
			max_l = v;
	}

	std::vector<std::pair<float, uint32_t>> cand;
	cand.reserve(vocab_size);
	double sum = 0.0;
	for (uint32_t i = 0u; i < vocab_size; i++) {
		float p = std::expf(logits[i] * inv_t - max_l);
		cand.emplace_back(p, i);
		sum += static_cast<double>(p);
	}
	if (sum <= 0.0) {
		probs[static_cast<size_t>(argmax_token(logits, vocab_size))] = 1.0f;
		return;
	}
	const float inv_sum = static_cast<float>(1.0 / sum);
	for (auto &c : cand)
		c.first *= inv_sum;

	size_t keep = cand.size();
	if (top_k > 0u && top_k < cand.size()) {
		std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
				 [](const auto &a, const auto &b) {
					 if (a.first != b.first)
						 return a.first > b.first;
					 return a.second < b.second;
				 });
		keep = top_k;
	}

	if (top_p > 0.0f && top_p < 1.0f && keep > 1u) {
		std::sort(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(keep),
			  [](const auto &a, const auto &b) {
				  if (a.first != b.first)
					  return a.first > b.first;
				  return a.second < b.second;
			  });
		float cum = 0.0f;
		size_t new_keep = 0u;
		for (size_t i = 0u; i < keep; i++) {
			cum += cand[i].first;
			new_keep = i + 1u;
			if (cum >= top_p)
				break;
		}
		keep = std::max<size_t>(1u, new_keep);
	}

	double norm_sum = 0.0;
	for (size_t i = 0u; i < keep; i++)
		norm_sum += static_cast<double>(cand[i].first);
	if (norm_sum <= 0.0) {
		probs[cand[0].second] = 1.0f;
		return;
	}

	const float inv_norm = static_cast<float>(1.0 / norm_sum);
	for (size_t i = 0u; i < keep; i++)
		probs[cand[i].second] = cand[i].first * inv_norm;
}

int32_t sample_from_probs(const std::vector<float> &probs, std::mt19937_64 &rng)
{
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);
	float u = dist(rng);
	float cum = 0.0f;
	int32_t last_nonzero = 0;
	for (size_t i = 0u; i < probs.size(); i++) {
		if (probs[i] > 0.0f) {
			last_nonzero = static_cast<int32_t>(i);
			cum += probs[i];
			if (u < cum)
				return static_cast<int32_t>(i);
		}
	}
	return last_nonzero;
}

int32_t sample_token(const float *logits,
		     uint32_t vocab_size,
		     const EngineOptions &opts,
		     std::mt19937_64 &rng,
		     std::vector<float> *out_probs = nullptr)
{
	if (opts.temperature <= 0.0f) {
		int32_t tok = argmax_token(logits, vocab_size);
		if (out_probs) {
			out_probs->assign(vocab_size, 0.0f);
			if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size)
				(*out_probs)[static_cast<size_t>(tok)] = 1.0f;
		}
		return tok;
	}
	std::vector<float> local_probs;
	std::vector<float> &p = out_probs ? *out_probs : local_probs;
	build_filtered_probs(logits, vocab_size, opts.temperature, opts.top_k, opts.top_p, p);
	return sample_from_probs(p, rng);
}

} /* anonymous namespace */

enum class SlotState : uint8_t {
	Empty      = 0,
	Prefilling = 1,
	Decoding   = 2,
};

struct ContinuousBatcher::SlotCtx {
	uint32_t        id    = 0u;
	SlotState       state = SlotState::Empty;
	BatchSubmitItem item;
	EngineOptions   eff_opts;
	std::mt19937_64 rng;
	StopSequenceFilter stop_filter;
	RunStats        stats;

	std::vector<int32_t> processed;
	uint32_t prompt_pos        = 0u;
	uint32_t pos               = 0u;
	uint32_t ckpt_target       = 0u;
	int32_t  cur_tok           = -1;
	bool     checkpoint_saved  = false;

	SteadyClock::time_point prefill_t0{};
	SteadyClock::time_point decode_t0{};
	bool prefill_timing = false;
	bool decode_timing  = false;

	/* Option 2 Hybrid Speculative state (slot 0 only) */
	bool   speculative_eligible = false;
	bool   target_zero_replay   = false;
	bool   draft_zero_replay    = false;
	bool   mtp_has_prev_h       = false;
	bool   mtp_prefilled_h      = false;
	size_t cur_mtp_h_offset     = 0u;

	void clear()
	{
		state                = SlotState::Empty;
		item                 = BatchSubmitItem{};
		stop_filter          = StopSequenceFilter{};
		stats                = RunStats{};
		processed.clear();
		prompt_pos           = 0u;
		pos                  = 0u;
		ckpt_target          = 0u;
		cur_tok              = -1;
		checkpoint_saved     = false;
		prefill_timing       = false;
		decode_timing        = false;
		speculative_eligible = false;
		target_zero_replay   = false;
		draft_zero_replay    = false;
		mtp_has_prev_h       = false;
		mtp_prefilled_h      = false;
		cur_mtp_h_offset     = 0u;
	}
};

ContinuousBatcher::ContinuousBatcher(DualGpuEngine &engine, uint32_t max_slots)
	: eng_(engine),
	  max_slots_(std::clamp(max_slots, 1u, kMaxBatchSlots))
{
	slots_.reserve(max_slots_);
	for (uint32_t s = 0u; s < max_slots_; s++) {
		auto ctx = std::make_unique<SlotCtx>();
		ctx->id = s;
		slots_.push_back(std::move(ctx));
	}
}

ContinuousBatcher::~ContinuousBatcher()
{
	cancel_all();
	stop_expert_worker();
}

void ContinuousBatcher::ensure_expert_worker()
{
	if (ew_started_ || eng_.opts_.mode != ExecMode::ExpertSplit || !eng_.secondary_)
		return;
	ew_stop_ = false;
	ew_req_gen_ = 0u;
	ew_done_gen_ = 0u;
	ew_thread_ = std::thread([this]() {
		int brc = eng_.secondary_->bind_thread();
		uint64_t seen = 0u;
		for (;;) {
			uint32_t l = 0u;
			uint32_t n = 0u;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_req_.wait(lk, [&]() { return ew_stop_ || ew_req_gen_ != seen; });
				if (ew_stop_)
					return;
				seen = ew_req_gen_;
				l    = ew_layer_;
				n    = ew_n_tokens_;
			}
			int jrc = brc;
			if (jrc == 0) {
				jrc = eng_.secondary_->run_moe_experts_from_shared(
					l, n, eng_.shared_,
					eng_.expert_in_offset_, eng_.expert_route_offset_, eng_.expert_out_offset_,
					eng_.opts_.wire_f32);
			}
			if (jrc == 0)
				jrc = eng_.secondary_->sync();
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_rc_       = jrc;
				ew_done_gen_ = seen;
			}
			ew_cv_done_.notify_one();
		}
	});
	ew_started_ = true;
}

void ContinuousBatcher::stop_expert_worker()
{
	if (!ew_started_)
		return;
	{
		std::lock_guard<std::mutex> lk(ew_mu_);
		ew_stop_ = true;
	}
	ew_cv_req_.notify_all();
	if (ew_thread_.joinable())
		ew_thread_.join();
	ew_started_ = false;
}

int ContinuousBatcher::submit(BatchSubmitItem item)
{
	if (!eng_.primary_)
		return -EINVAL;
	std::lock_guard<std::mutex> lk(queue_mu_);
	pending_.push_back(std::move(item));
	return 0;
}

void ContinuousBatcher::cancel_all()
{
	cancel_all_flag_.store(true, std::memory_order_release);
}

BatchRuntimeStatus ContinuousBatcher::status() const
{
	BatchRuntimeStatus st{};
	st.active_slots     = active_slots_.load(std::memory_order_relaxed);
	st.max_slots        = max_slots_;
	st.decoding_slots   = decoding_slots_.load(std::memory_order_relaxed);
	st.prefilling_slots = prefilling_slots_.load(std::memory_order_relaxed);
	st.spec_mode_active = spec_mode_active_.load(std::memory_order_relaxed);
	return st;
}

bool ContinuousBatcher::pending_empty() const
{
	std::lock_guard<std::mutex> lk(queue_mu_);
	return pending_.empty();
}

uint32_t ContinuousBatcher::count_active_slots() const
{
	uint32_t n = 0u;
	for (const auto &s : slots_) {
		if (s->state != SlotState::Empty)
			n++;
	}
	return n;
}

bool ContinuousBatcher::has_work() const
{
	if (count_active_slots() > 0u)
		return true;
	return !pending_empty();
}

void ContinuousBatcher::update_status_gauges()
{
	uint32_t act = 0u, dec = 0u, pf = 0u;
	for (const auto &s : slots_) {
		if (s->state == SlotState::Prefilling) {
			act++;
			pf++;
		} else if (s->state == SlotState::Decoding) {
			act++;
			dec++;
		}
	}
	active_slots_.store(act, std::memory_order_relaxed);
	decoding_slots_.store(dec, std::memory_order_relaxed);
	prefilling_slots_.store(pf, std::memory_order_relaxed);
	const bool spec_on = (eng_.opts_.mode == ExecMode::Speculative &&
			      act == 1u && slots_[0]->state != SlotState::Empty &&
			      slots_[0]->speculative_eligible && pending_empty());
	spec_mode_active_.store(spec_on, std::memory_order_relaxed);
}

void ContinuousBatcher::disable_spec_history_mode(SlotCtx &slot)
{
	if (slot.target_zero_replay && eng_.primary_) {
		if (eng_.primary_->bind_thread() == 0)
			(void)eng_.primary_->set_recurrent_history_mode(false, 0u);
		slot.target_zero_replay = false;
	}
	if (slot.draft_zero_replay && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->set_recurrent_history_mode(false, 0u);
		slot.draft_zero_replay = false;
	}
}

void ContinuousBatcher::transition_slot0_from_spec(SlotCtx &slot)
{
	if (!slot.speculative_eligible)
		return;
	disable_spec_history_mode(slot);
	slot.speculative_eligible = false;
	spec_mode_active_.store(false, std::memory_order_relaxed);
}

void ContinuousBatcher::emit_token(SlotCtx &slot, int32_t tok_id)
{
	slot.stats.generated_ids.push_back(tok_id);
	slot.stats.generated_tokens++;

	std::string piece = eng_.tok_.decode_token(tok_id);
	if (slot.stop_filter.active()) {
		if (tok_id >= 0 && eng_.tok_.is_eos(tok_id))
			return;
		std::string safe = slot.stop_filter.feed(piece);
		if (!safe.empty() && slot.item.on_token)
			slot.item.on_token(tok_id, safe);
		if (slot.stop_filter.stopped()) {
			slot.stats.stopped_by_sequence = true;
			slot.stats.matched_stop = slot.stop_filter.matched_stop();
		}
	} else if (slot.item.on_token) {
		slot.item.on_token(tok_id, piece);
	}
}

void ContinuousBatcher::save_slot_checkpoint(SlotCtx &slot, uint32_t seq_n, bool include_secondary)
{
	if (!eng_.prefix_cache_ || !eng_.prefix_cache_->enabled() ||
	    seq_n == 0u || slot.processed.size() < seq_n)
		return;

	StateSnapshot ps, ss;
	if (eng_.primary_->bind_thread() != 0 ||
	    eng_.primary_->capture_state_snapshot_slot(slot.id, seq_n, 0u, ps) != 0 ||
	    ps.empty())
		return;

	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() != 0 ||
		    eng_.secondary_->capture_state_snapshot_slot(slot.id, seq_n, 0u, ss) != 0 ||
		    ss.empty())
			return;
	} else if (eng_.opts_.mode == ExecMode::Speculative && include_secondary &&
		   slot.id == 0u && eng_.secondary_) {
		const bool is_mtp = (eng_.opts_.draft_mode == DraftMode::Mtp);
		const uint32_t mtp_n = (is_mtp && seq_n > 0u) ? (seq_n - 1u) : 0u;
		if (eng_.secondary_->bind_thread() != 0 ||
		    eng_.secondary_->capture_state_snapshot_slot(0u, is_mtp ? 0u : seq_n, mtp_n, ss) != 0 ||
		    ss.empty())
			return;
		if (is_mtp && slot.mtp_has_prev_h && eng_.shared_) {
			struct cinder_metal_buf_info bi{};
			const size_t h_row_bytes =
				static_cast<size_t>(eng_.cfg_.residual_dim()) *
				(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (cinder_metal_buf_get_info(eng_.shared_, &bi) == 0 &&
			    bi.cpu_ptr && bi.size >= h_row_bytes) {
				const auto *src = static_cast<const uint8_t *>(bi.cpu_ptr);
				ss.mtp_boundary_h.assign(src, src + h_row_bytes);
			}
		}
	}

	std::vector<int32_t> key(slot.processed.begin(), slot.processed.begin() + seq_n);
	eng_.prefix_cache_->insert(std::move(key), std::move(ps), std::move(ss));
}

void ContinuousBatcher::finish_slot(uint32_t slot_id, int rc, const std::string &err_msg)
{
	auto &slot = *slots_[slot_id];
	if (slot.state == SlotState::Empty)
		return;

	if (slot.decode_timing) {
		slot.stats.decode_ms = elapsed_ms(slot.decode_t0, SteadyClock::now());
		slot.decode_timing = false;
	} else if (slot.prefill_timing) {
		slot.stats.prefill_ms = elapsed_ms(slot.prefill_t0, SteadyClock::now());
		slot.prefill_timing = false;
	}

	if (slot_id == 0u)
		disable_spec_history_mode(slot);

	if (rc == 0 && slot.stop_filter.active() &&
	    !slot.stop_filter.stopped() && !slot.stats.cancelled) {
		std::string tail = slot.stop_filter.finish();
		if (!tail.empty() && slot.item.on_token)
			slot.item.on_token(-1, tail);
	}
	if (slot.stats.stopped_by_sequence)
		slot.stats.cancelled = false;

	auto cb = std::move(slot.item.on_done);
	RunStats final_stats = std::move(slot.stats);
	slot.clear();
	update_status_gauges();

	if (cb)
		cb(rc, final_stats, err_msg);
}

void ContinuousBatcher::sweep_cancelled()
{
	const bool global_cancel = cancel_all_flag_.load(std::memory_order_acquire);

	for (uint32_t s = 0u; s < max_slots_; s++) {
		auto &slot = *slots_[s];
		if (slot.state == SlotState::Empty)
			continue;
		if (global_cancel || is_req_cancelled(slot.item.req)) {
			slot.stats.cancelled = true;
			finish_slot(s, 0, "");
		}
	}

	if (global_cancel) {
		std::deque<BatchSubmitItem> dropped;
		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			dropped.swap(pending_);
		}
		for (auto &it : dropped) {
			RunStats st{};
			st.prompt_tokens = static_cast<uint32_t>(it.req.prompt_ids.size());
			st.cancelled = true;
			if (it.on_done)
				it.on_done(0, st, "");
		}
		cancel_all_flag_.store(false, std::memory_order_release);
	}
}

void ContinuousBatcher::admit_pending()
{
	for (;;) {
		/* Find a free slot */
		uint32_t free_sid = UINT32_MAX;
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (slots_[s]->state == SlotState::Empty) {
				free_sid = s;
				break;
			}
		}
		if (free_sid == UINT32_MAX)
			break;

		BatchSubmitItem item;
		size_t remaining_after = 0u;
		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			if (pending_.empty())
				break;
			item = std::move(pending_.front());
			pending_.pop_front();
			remaining_after = pending_.size();
		}

		/* Validate before touching any backend slot */
		RunStats err_stats{};
		err_stats.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
		if (item.req.prompt_ids.empty()) {
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, "prompt_ids is empty");
			continue;
		}
		if (item.req.prompt_ids.size() > eng_.opts_.context_len) {
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, "prompt length exceeds context_len");
			continue;
		}
		if (is_req_cancelled(item.req) || cancel_all_flag_.load(std::memory_order_acquire)) {
			err_stats.cancelled = true;
			if (item.on_done)
				item.on_done(0, err_stats, "");
			continue;
		}

		/*
		 * Option 2 Hybrid Speculative Auto-Switch:
		 * If slot 0 is currently active in solo speculative mode and a 2nd request
		 * is being admitted, transition slot 0 cleanly at the round boundary to
		 * batched target decode before admitting the new slot.
		 */
		if (eng_.opts_.mode == ExecMode::Speculative &&
		    slots_[0]->state != SlotState::Empty && slots_[0]->speculative_eligible) {
			transition_slot0_from_spec(*slots_[0]);
		}

		const uint32_t prior_active = count_active_slots();
		const bool solo_spec = (eng_.opts_.mode == ExecMode::Speculative &&
					free_sid == 0u && prior_active == 0u &&
					remaining_after == 0u);

		auto &slot = *slots_[free_sid];
		slot.clear();
		slot.id                   = free_sid;
		slot.item                 = std::move(item);
		slot.eff_opts             = effective_opts_for(eng_.opts_, slot.item.req);
		slot.rng.seed(slot.eff_opts.seed);
		slot.stop_filter          = StopSequenceFilter(slot.item.req.stop_strings);
		slot.stats                = RunStats{};
		slot.stats.prompt_tokens  = static_cast<uint32_t>(slot.item.req.prompt_ids.size());
		slot.stats.shared_zero_copy = eng_.shared_zero_copy_;
		if (eng_.opts_.mode == ExecMode::ExpertSplit)
			slot.stats.expert_split_count = eng_.resolved_hip_experts_;
		slot.speculative_eligible = solo_spec;

		/* PrefixCache lookup & per-slot restore */
		uint32_t cached_len = 0u;
		if (eng_.prefix_cache_ && eng_.prefix_cache_->enabled() &&
		    eng_.opts_.mode != ExecMode::PrefillDecode) {
			const bool is_mtp_spec = (solo_spec && eng_.opts_.draft_mode == DraftMode::Mtp);
			const bool is_hybrid = has_recurrent_state(eng_.cfg_) ||
					       is_mtp_spec ||
					       (solo_spec &&
					        eng_.opts_.draft_mode == DraftMode::External &&
					        has_recurrent_state(eng_.draft_cfg_));
			std::shared_ptr<const PrefixCacheEntry> hit = eng_.prefix_cache_->find_best_match(
				slot.item.req.prompt_ids, is_hybrid, cached_len);
			if (hit && cached_len > 0u) {
				const size_t expected_h_row_bytes =
					static_cast<size_t>(eng_.cfg_.residual_dim()) *
					(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));
				bool ok = true;
				if (solo_spec && hit->secondary_snap.empty()) {
					/* Require paired draft/MTP snapshot when running solo speculative */
					ok = false;
				}
				if (ok && is_mtp_spec &&
				    hit->secondary_snap.mtp_boundary_h.size() != expected_h_row_bytes) {
					ok = false;
				}
				if (ok && eng_.opts_.mode == ExecMode::LayerSplit && hit->secondary_snap.empty()) {
					ok = false;
				}
				if (ok) {
					int rrc = eng_.primary_->bind_thread();
					if (rrc == 0)
						rrc = eng_.primary_->restore_state_snapshot_slot(
							free_sid, hit->primary_snap, cached_len);
					if (rrc == 0 && eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
						rrc = eng_.secondary_->bind_thread();
						if (rrc == 0)
							rrc = eng_.secondary_->restore_state_snapshot_slot(
								free_sid, hit->secondary_snap, cached_len);
					} else if (rrc == 0 && solo_spec && eng_.secondary_) {
						rrc = eng_.secondary_->bind_thread();
						if (rrc == 0)
							rrc = eng_.secondary_->restore_state_snapshot_slot(
								0u, hit->secondary_snap, cached_len);
						if (rrc == 0 && is_mtp_spec && eng_.shared_) {
							struct cinder_metal_buf_info bi{};
							rrc = cinder_metal_buf_get_info(eng_.shared_, &bi);
							if (rrc == 0 && (!bi.cpu_ptr || bi.size < expected_h_row_bytes))
								rrc = -EIO;
							if (rrc == 0) {
								std::memcpy(bi.cpu_ptr,
									    hit->secondary_snap.mtp_boundary_h.data(),
									    expected_h_row_bytes);
								rrc = sync_shared_direction(
									eng_.shared_, BackendKind::Cpu,
									eng_.secondary_->kind(),
									0u, expected_h_row_bytes);
							}
							if (rrc == 0) {
								slot.mtp_has_prev_h  = true;
								slot.mtp_prefilled_h = true;
							}
						}
					}
					if (rrc == 0) {
						eng_.prefix_cache_->record_hit(hit, cached_len);
						slot.stats.prefix_cache_hit     = true;
						slot.stats.cached_prompt_tokens = cached_len;
					} else {
						eng_.prefix_cache_->record_miss();
						cached_len = 0u;
					}
				} else {
					eng_.prefix_cache_->record_miss();
					cached_len = 0u;
				}
			} else {
				eng_.prefix_cache_->record_miss();
			}
		}

		if (cached_len == 0u) {
			if (eng_.primary_->bind_thread() == 0)
				eng_.primary_->reset_slot(free_sid);
			if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
				if (eng_.secondary_->bind_thread() == 0)
					eng_.secondary_->reset_slot(free_sid);
			} else if (solo_spec && eng_.secondary_) {
				if (eng_.secondary_->bind_thread() == 0)
					eng_.secondary_->reset_slot(0u);
			}
		}

		const uint32_t prompt_len = slot.stats.prompt_tokens;
		slot.stats.prefill_tokens_computed = prompt_len - cached_len;
		slot.prompt_pos = cached_len;
		slot.pos        = cached_len;
		if (cached_len > 0u) {
			slot.processed.assign(slot.item.req.prompt_ids.begin(),
					      slot.item.req.prompt_ids.begin() + cached_len);
		}
		if (eng_.prefix_cache_ && eng_.prefix_cache_->enabled() &&
		    slot.item.req.prefix_checkpoint_pos > cached_len &&
		    slot.item.req.prefix_checkpoint_pos < prompt_len) {
			slot.ckpt_target = slot.item.req.prefix_checkpoint_pos;
		}
		slot.state          = SlotState::Prefilling;
		slot.prefill_t0     = SteadyClock::now();
		slot.prefill_timing = true;
	}
	update_status_gauges();
}

int ContinuousBatcher::run_layer_split_handoff(uint32_t n_tokens,
					       uint32_t seq_tag,
					       double &handoff_us,
					       uint64_t &handoff_count,
					       std::string *err)
{
	const size_t elem_bytes = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t n_bytes    = static_cast<size_t>(n_tokens) * eng_.cfg_.residual_dim() * elem_bytes;
	const uint32_t dir      = (eng_.primary_->kind() == BackendKind::Metal)
					  ? CINDER_METAL_DIR_METAL_TO_R9700
					  : CINDER_METAL_DIR_R9700_TO_METAL;

	const auto th0 = SteadyClock::now();
	struct cinder_metal_ring_slot wslot{};
	int rc = cinder_metal_ring_acquire_write(eng_.ring_, UINT64_MAX, &wslot);
	if (rc == 0)
		rc = eng_.primary_->write_hidden_to_shared(eng_.shared_, wslot.byte_offset, n_tokens, eng_.opts_.wire_f32);
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc == 0)
		rc = cinder_metal_ring_publish(eng_.ring_, wslot.slot_index, n_bytes, dir, seq_tag);

	struct cinder_metal_ring_slot rslot{};
	if (rc == 0)
		rc = cinder_metal_ring_acquire_read(eng_.ring_, UINT64_MAX, &rslot);
	if (rc == 0)
		rc = eng_.secondary_->bind_thread();
	if (rc == 0)
		rc = eng_.secondary_->read_hidden_from_shared(eng_.shared_, rslot.byte_offset, n_tokens, eng_.opts_.wire_f32);
	if (rc == 0)
		rc = cinder_metal_ring_release_read(eng_.ring_, rslot.slot_index);
	const auto th1 = SteadyClock::now();

	if (rc != 0) {
		(void)cinder_metal_ring_reset(eng_.ring_);
		set_err(err, "batched layer-split ring handoff failed (" + std::to_string(rc) + ")");
		return rc;
	}
	handoff_us += elapsed_us(th0, th1);
	handoff_count++;
	return 0;
}

int ContinuousBatcher::run_expert_split_layers_slot(uint32_t slot_id,
						    uint32_t pos,
						    uint32_t n_tokens,
						    RunStats &stats,
						    std::string *err)
{
	ensure_expert_worker();
	const size_t elem_bytes = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_bytes   = static_cast<size_t>(n_tokens) * eng_.cfg_.d_model * elem_bytes;
	const size_t route_bytes = sizeof(MoeRouteHeader) +
				   static_cast<size_t>(n_tokens) * eng_.cfg_.n_experts_used *
					   (sizeof(int32_t) + sizeof(float));
	const size_t req_sync_bytes = (eng_.expert_route_offset_ + route_bytes) - eng_.expert_in_offset_;
	const BackendKind pk = eng_.primary_->kind();
	const BackendKind sk = eng_.secondary_->kind();

	for (uint32_t l = 0u; l < eng_.cfg_.n_layers; l++) {
		uint32_t remote_active = 0u;
		int lrc = eng_.primary_->run_layer_split_moe_begin_slot(
			l, slot_id, pos, n_tokens, 0u, eng_.resolved_hip_experts_,
			eng_.shared_, eng_.expert_in_offset_, eng_.expert_route_offset_,
			eng_.opts_.wire_f32, &remote_active);
		if (lrc != 0) {
			set_err(err, "batched expert-split prefill begin failed");
			return lrc;
		}
		if (remote_active > 0u) {
			lrc = eng_.primary_->sync();
			if (lrc == 0)
				lrc = sync_shared_direction(eng_.shared_, pk, sk,
							    eng_.expert_in_offset_, req_sync_bytes);
			if (lrc != 0)
				return lrc;

			const auto th0 = SteadyClock::now();
			uint64_t my_gen = 0u;
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_layer_    = l;
				ew_n_tokens_ = n_tokens;
				ew_rc_       = 0;
				my_gen       = ++ew_req_gen_;
			}
			ew_cv_req_.notify_one();

			int local_rc = eng_.primary_->run_layer_split_moe_local(l, n_tokens);
			int remote_rc = 0;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_done_.wait(lk, [&]() { return ew_done_gen_ == my_gen; });
				remote_rc = ew_rc_;
			}
			const auto th1 = SteadyClock::now();
			stats.handoff_total_us += elapsed_us(th0, th1);
			stats.handoff_count++;
			stats.expert_split_active_layers++;

			if (local_rc != 0)
				return local_rc;
			if (remote_rc != 0)
				return remote_rc;
			lrc = sync_shared_direction(eng_.shared_, sk, pk, eng_.expert_out_offset_, io_bytes);
			if (lrc != 0)
				return lrc;
		} else {
			lrc = eng_.primary_->run_layer_split_moe_local(l, n_tokens);
			stats.expert_split_skip_layers++;
			if (lrc != 0)
				return lrc;
		}
		lrc = eng_.primary_->run_layer_split_moe_finish(
			l, n_tokens, eng_.shared_, eng_.expert_out_offset_,
			remote_active > 0u, eng_.opts_.wire_f32);
		if (lrc != 0)
			return lrc;
	}
	return 0;
}

int ContinuousBatcher::run_expert_split_layers_batched(const BatchItem *items,
						       uint32_t n_items,
						       const std::vector<uint32_t> &dec_slots,
						       std::string *err)
{
	ensure_expert_worker();
	const size_t elem_bytes = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_bytes   = static_cast<size_t>(n_items) * eng_.cfg_.d_model * elem_bytes;
	const size_t route_bytes = sizeof(MoeRouteHeader) +
				   static_cast<size_t>(n_items) * eng_.cfg_.n_experts_used *
					   (sizeof(int32_t) + sizeof(float));
	const size_t req_sync_bytes = (eng_.expert_route_offset_ + route_bytes) - eng_.expert_in_offset_;
	const BackendKind pk = eng_.primary_->kind();
	const BackendKind sk = eng_.secondary_->kind();

	for (uint32_t l = 0u; l < eng_.cfg_.n_layers; l++) {
		uint32_t remote_active = 0u;
		int lrc = eng_.primary_->run_layer_split_moe_begin_batched(
			l, items, n_items, 0u, eng_.resolved_hip_experts_,
			eng_.shared_, eng_.expert_in_offset_, eng_.expert_route_offset_,
			eng_.opts_.wire_f32, &remote_active);
		if (lrc != 0) {
			set_err(err, "batched expert-split decode begin failed");
			return lrc;
		}
		if (remote_active > 0u) {
			lrc = eng_.primary_->sync();
			if (lrc == 0)
				lrc = sync_shared_direction(eng_.shared_, pk, sk,
							    eng_.expert_in_offset_, req_sync_bytes);
			if (lrc != 0)
				return lrc;

			const auto th0 = SteadyClock::now();
			uint64_t my_gen = 0u;
			{
				std::lock_guard<std::mutex> lk(ew_mu_);
				ew_layer_    = l;
				ew_n_tokens_ = n_items;
				ew_rc_       = 0;
				my_gen       = ++ew_req_gen_;
			}
			ew_cv_req_.notify_one();

			int local_rc = eng_.primary_->run_layer_split_moe_local(l, n_items);
			int remote_rc = 0;
			{
				std::unique_lock<std::mutex> lk(ew_mu_);
				ew_cv_done_.wait(lk, [&]() { return ew_done_gen_ == my_gen; });
				remote_rc = ew_rc_;
			}
			const auto th1 = SteadyClock::now();
			const double h_us = elapsed_us(th0, th1);
			for (uint32_t sid : dec_slots) {
				slots_[sid]->stats.handoff_total_us += h_us;
				slots_[sid]->stats.handoff_count++;
				slots_[sid]->stats.expert_split_active_layers++;
			}

			if (local_rc != 0)
				return local_rc;
			if (remote_rc != 0)
				return remote_rc;
			lrc = sync_shared_direction(eng_.shared_, sk, pk, eng_.expert_out_offset_, io_bytes);
			if (lrc != 0)
				return lrc;
		} else {
			lrc = eng_.primary_->run_layer_split_moe_local(l, n_items);
			for (uint32_t sid : dec_slots)
				slots_[sid]->stats.expert_split_skip_layers++;
			if (lrc != 0)
				return lrc;
		}
		lrc = eng_.primary_->run_layer_split_moe_finish(
			l, n_items, eng_.shared_, eng_.expert_out_offset_,
			remote_active > 0u, eng_.opts_.wire_f32);
		if (lrc != 0)
			return lrc;
	}
	return 0;
}

int ContinuousBatcher::run_prefill_chunk(SlotCtx &slot, std::string *err)
{
	const auto &prompt_ids = slot.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const uint32_t chunk_cap  = std::max<uint32_t>(1u, eng_.opts_.prefill_chunk);
	const uint32_t target_end = (!slot.checkpoint_saved && slot.ckpt_target > slot.prompt_pos)
					    ? slot.ckpt_target
					    : prompt_len;
	const uint32_t n = std::min(chunk_cap, target_end - slot.prompt_pos);
	const uint32_t p = slot.prompt_pos;
	const bool is_last_chunk = (p + n == prompt_len);
	const uint32_t V = eng_.cfg_.vocab_size;
	const bool is_mtp = (eng_.opts_.mode == ExecMode::Speculative &&
			     eng_.opts_.draft_mode == DraftMode::Mtp);

	batch_logits_.resize(V);
	int rc = eng_.primary_->bind_thread();
	if (rc != 0) {
		set_err(err, "batcher prefill primary bind_thread failed");
		return rc;
	}

	switch (eng_.opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip: {
		if (eng_.cfg_.has_ple())
			rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_slot(0u, eng_.cfg_.n_layers, slot.id, p, n);
		if (rc == 0 && is_last_chunk)
			rc = eng_.primary_->final_norm_and_lm_head(n, true, batch_logits_.data());
		if (rc == 0)
			rc = eng_.primary_->sync();
		break;
	}

	case ExecMode::LayerSplit: {
		if (eng_.cfg_.has_ple())
			rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_slot(0u, eng_.resolved_split_layer_, slot.id, p, n);
		if (rc == 0)
			rc = run_layer_split_handoff(n, p, slot.stats.handoff_total_us,
						     slot.stats.handoff_count, err);
		if (rc == 0 && eng_.cfg_.has_ple())
			rc = eng_.secondary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
		if (rc == 0)
			rc = eng_.secondary_->run_layer_range_slot(
				eng_.resolved_split_layer_, eng_.cfg_.n_layers, slot.id, p, n);
		if (rc == 0 && is_last_chunk)
			rc = eng_.secondary_->final_norm_and_lm_head(n, true, batch_logits_.data());
		if (rc == 0)
			rc = eng_.secondary_->sync();
		break;
	}

	case ExecMode::ExpertSplit: {
		if (eng_.cfg_.has_ple())
			rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
		if (rc == 0)
			rc = run_expert_split_layers_slot(slot.id, p, n, slot.stats, err);
		if (rc == 0 && is_last_chunk)
			rc = eng_.primary_->final_norm_and_lm_head(n, true, batch_logits_.data());
		if (rc == 0)
			rc = eng_.primary_->sync();
		break;
	}

	case ExecMode::Speculative: {
		if (eng_.cfg_.has_ple())
			rc = eng_.primary_->set_ple_tokens_slot(slot.id, prompt_ids.data() + p, p, n);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(prompt_ids.data() + p, n);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_slot(0u, eng_.cfg_.n_layers, slot.id, p, n);
		if (rc == 0 && is_last_chunk)
			rc = eng_.primary_->final_norm_and_lm_head(n, true, batch_logits_.data());

		if (rc == 0 && slot.speculative_eligible && slot.id == 0u && eng_.secondary_) {
			if (is_mtp) {
				struct cinder_metal_buf_info pf_info{};
				rc = cinder_metal_buf_get_info(eng_.shared_, &pf_info);
				if (rc == 0 && !pf_info.cpu_ptr)
					rc = -EIO;
				const size_t elem_bytes  = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
				const size_t h_row_bytes = static_cast<size_t>(eng_.cfg_.residual_dim()) * elem_bytes;
				const size_t dst_off     = slot.mtp_has_prev_h ? h_row_bytes : 0u;
				if (rc == 0)
					rc = eng_.primary_->export_mtp_hidden(eng_.shared_, dst_off, n, eng_.opts_.wire_f32);
				if (rc == 0)
					rc = eng_.primary_->sync();
				if (rc == 0)
					rc = sync_shared_direction(eng_.shared_, eng_.primary_->kind(),
								   eng_.secondary_->kind(),
								   dst_off, static_cast<size_t>(n) * h_row_bytes);
				if (rc == 0) {
					const uint32_t mtp_n = slot.mtp_has_prev_h ? n : (n > 1u ? (n - 1u) : 0u);
					if (mtp_n > 0u) {
						const uint32_t mtp_pos = slot.mtp_has_prev_h ? (p - 1u) : p;
						const int32_t *mtp_toks = slot.mtp_has_prev_h
									  ? (prompt_ids.data() + p)
									  : (prompt_ids.data() + p + 1u);
						if (mtp_pf_logits_.size() < static_cast<size_t>(mtp_n) * V)
							mtp_pf_logits_.resize(static_cast<size_t>(mtp_n) * V);
						rc = eng_.secondary_->bind_thread();
						if (rc == 0)
							rc = eng_.secondary_->run_mtp_step(
								mtp_toks, mtp_pos, mtp_n,
								eng_.shared_, 0u, eng_.opts_.wire_f32,
								mtp_pf_logits_.data());
						if (rc == 0)
							rc = eng_.secondary_->sync();
					}
				}
				if (rc == 0) {
					const size_t last_row_off = dst_off + static_cast<size_t>(n - 1u) * h_row_bytes;
					if (last_row_off > 0u) {
						std::memmove(pf_info.cpu_ptr,
							     static_cast<const uint8_t *>(pf_info.cpu_ptr) + last_row_off,
							     h_row_bytes);
						rc = sync_shared_direction(eng_.shared_, BackendKind::Cpu,
									   eng_.secondary_->kind(),
									   0u, h_row_bytes);
					}
					slot.mtp_has_prev_h   = true;
					slot.mtp_prefilled_h  = true;
					slot.cur_mtp_h_offset = 0u;
				}
			} else {
				/* External draft prefill for same chunk on slot 0 */
				rc = eng_.primary_->sync();
				if (rc == 0)
					rc = eng_.secondary_->bind_thread();
				if (rc == 0 && eng_.draft_cfg_.has_ple())
					rc = eng_.secondary_->set_ple_tokens_slot(0u, prompt_ids.data() + p, p, n);
				if (rc == 0)
					rc = eng_.secondary_->embed_tokens(prompt_ids.data() + p, n);
				if (rc == 0)
					rc = eng_.secondary_->run_layer_range_slot(0u, eng_.draft_cfg_.n_layers, 0u, p, n);
				if (rc == 0)
					rc = eng_.secondary_->sync();
			}
		} else if (rc == 0) {
			rc = eng_.primary_->sync();
		}
		break;
	}

	default:
		set_err(err, "ContinuousBatcher does not support PrefillDecode");
		return -EINVAL;
	}

	if (rc != 0) {
		set_err(err, "batcher prefill chunk failed (" + std::to_string(rc) + ")");
		return rc;
	}

	slot.processed.insert(slot.processed.end(),
			      prompt_ids.begin() + p,
			      prompt_ids.begin() + p + n);
	slot.prompt_pos += n;
	slot.pos        += n;

	if (!slot.checkpoint_saved && slot.ckpt_target > 0u && slot.prompt_pos == slot.ckpt_target) {
		save_slot_checkpoint(slot, slot.ckpt_target, slot.speculative_eligible);
		slot.checkpoint_saved = true;
	}

	if (!is_last_chunk)
		return 0;

	/* Prompt finished: record prefill_ms, sample first token, enter Decoding or finish */
	slot.stats.prefill_ms = elapsed_ms(slot.prefill_t0, SteadyClock::now());
	slot.prefill_timing   = false;
	if (eng_.opts_.dump_logits)
		slot.stats.last_logits.assign(batch_logits_.begin(), batch_logits_.begin() + V);

	const uint32_t max_tokens = slot.item.req.max_tokens;
	if (max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.pos, slot.speculative_eligible);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	const int32_t first_tok = sample_token(batch_logits_.data(), V, slot.eff_opts, slot.rng);
	emit_token(slot, first_tok);
	slot.cur_tok = first_tok;

	if (eng_.tok_.is_eos(first_tok) ||
	    slot.stats.generated_tokens >= max_tokens ||
	    slot.pos >= eng_.opts_.context_len ||
	    slot.stats.stopped_by_sequence ||
	    is_req_cancelled(slot.item.req)) {
		if (is_req_cancelled(slot.item.req))
			slot.stats.cancelled = true;
		else if (!slot.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.pos, slot.speculative_eligible);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	/* If solo speculative on slot 0, arm zero-replay history ring & initial MTP hidden */
	if (slot.speculative_eligible && slot.id == 0u && eng_.opts_.mode == ExecMode::Speculative) {
		const uint32_t hist_slots = eng_.opts_.draft_tokens + 1u;
		if (eng_.primary_->bind_thread() == 0 &&
		    eng_.primary_->set_recurrent_history_mode(true, hist_slots) == 0) {
			slot.target_zero_replay = true;
		}
		if (!is_mtp && eng_.secondary_) {
			if (eng_.secondary_->bind_thread() == 0 &&
			    eng_.secondary_->set_recurrent_history_mode(true, hist_slots) == 0) {
				slot.draft_zero_replay = true;
			}
			slot.stats.spec_zero_replay = slot.target_zero_replay && slot.draft_zero_replay;
		} else {
			slot.stats.spec_zero_replay = slot.target_zero_replay;
		}

		if (is_mtp && !slot.mtp_prefilled_h && eng_.secondary_) {
			const size_t elem_bytes  = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
			const size_t h_row_bytes = static_cast<size_t>(eng_.cfg_.residual_dim()) * elem_bytes;
			const auto th0 = SteadyClock::now();
			int mrc = eng_.primary_->bind_thread();
			if (mrc == 0)
				mrc = eng_.primary_->export_mtp_hidden(eng_.shared_, 0u, 1u, eng_.opts_.wire_f32);
			if (mrc == 0)
				mrc = eng_.primary_->sync();
			if (mrc == 0)
				mrc = sync_shared_direction(eng_.shared_, eng_.primary_->kind(),
							    eng_.secondary_->kind(), 0u, h_row_bytes);
			const auto th1 = SteadyClock::now();
			slot.stats.handoff_total_us += elapsed_us(th0, th1);
			slot.stats.handoff_count++;
			if (mrc != 0) {
				set_err(err, "batcher MTP initial export_mtp_hidden failed");
				return mrc;
			}
			slot.cur_mtp_h_offset = 0u;
		}
	}

	slot.state         = SlotState::Decoding;
	slot.decode_t0     = SteadyClock::now();
	slot.decode_timing = true;
	update_status_gauges();
	return 0;
}

int ContinuousBatcher::run_speculative_round_slot0(SlotCtx &slot, std::string *err)
{
	const bool is_mtp = (eng_.opts_.draft_mode == DraftMode::Mtp);
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t max_tokens = slot.item.req.max_tokens;
	const uint32_t remaining  = max_tokens - slot.stats.generated_tokens;
	const uint32_t ctx_left   = eng_.opts_.context_len - slot.pos;
	const uint32_t max_pkt_k  = is_mtp
					    ? eng_.opts_.draft_tokens
					    : static_cast<uint32_t>(
						      (CINDER_METAL_PAGE_SIZE - sizeof(uint32_t)) /
						      sizeof(int32_t));
	const uint32_t K = std::min<uint32_t>(
		{eng_.opts_.draft_tokens, remaining, ctx_left > 1u ? (ctx_left - 1u) : 0u, max_pkt_k});

	if (K == 0u) {
		/* Only 1 context slot left: run 1 normal batched decode step on slot 0 */
		transition_slot0_from_spec(slot);
		return run_decode_batch({0u}, err);
	}

	const bool target_has_rec = has_recurrent_state(eng_.cfg_);
	const bool draft_has_rec  = !is_mtp && has_recurrent_state(eng_.draft_cfg_);
	const size_t elem_bytes   = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_row_bytes  = static_cast<size_t>(eng_.cfg_.residual_dim()) * elem_bytes;

	int rc = 0;
	if (!slot.target_zero_replay && target_has_rec) {
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative target snapshot_recurrent_state failed");
			return rc;
		}
	}
	if (!is_mtp && !slot.draft_zero_replay && draft_has_rec) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative draft snapshot_recurrent_state failed");
			return rc;
		}
	}

	draft_logits_.resize(V);
	draft_ids_.resize(K);
	if (slot.eff_opts.temperature > 0.0f)
		draft_probs_.resize(K);
	else
		draft_probs_.clear();

	rc = eng_.secondary_->bind_thread();
	if (rc != 0) {
		set_err(err, "speculative draft bind_thread failed");
		return rc;
	}

	int32_t d_in = slot.cur_tok;
	for (uint32_t i = 0u; i < K; i++) {
		if (is_mtp) {
			const uint32_t mtp_pos = (slot.pos > 0u) ? (slot.pos - 1u + i) : i;
			rc = eng_.secondary_->run_mtp_step(
				&d_in, mtp_pos, 1u,
				(i == 0u) ? eng_.shared_ : nullptr,
				(i == 0u) ? slot.cur_mtp_h_offset : 0u,
				eng_.opts_.wire_f32,
				draft_logits_.data());
			if (rc == 0)
				rc = eng_.secondary_->sync();
		} else {
			rc = 0;
			if (eng_.draft_cfg_.has_ple())
				rc = eng_.secondary_->set_ple_tokens(&d_in, slot.pos + i, 1u);
			if (rc == 0)
				rc = eng_.secondary_->embed_tokens(&d_in, 1u);
			if (rc == 0)
				rc = eng_.secondary_->run_layer_range(0u, eng_.draft_cfg_.n_layers, slot.pos + i, 1u);
			if (rc == 0)
				rc = eng_.secondary_->final_norm_and_lm_head(1u, true, draft_logits_.data());
			if (rc == 0)
				rc = eng_.secondary_->sync();
		}
		if (rc != 0) {
			set_err(err, "speculative draft step failed (" + std::to_string(rc) + ")");
			return rc;
		}
		int32_t next_d = sample_token(draft_logits_.data(), V, slot.eff_opts, slot.rng,
					      slot.eff_opts.temperature > 0.0f ? &draft_probs_[i] : nullptr);
		draft_ids_[i] = next_d;
		d_in = next_d;
	}

	std::vector<int32_t> verify_tokens(K + 1u);
	verify_tokens[0] = slot.cur_tok;
	std::memcpy(verify_tokens.data() + 1u, draft_ids_.data(), K * sizeof(int32_t));

	verify_logits_.resize(static_cast<size_t>(K + 1u) * V);
	rc = eng_.primary_->bind_thread();
	if (rc == 0 && eng_.cfg_.has_ple())
		rc = eng_.primary_->set_ple_tokens(verify_tokens.data(), slot.pos, K + 1u);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(verify_tokens.data(), K + 1u);
	if (rc == 0)
		rc = eng_.primary_->run_layer_range(0u, eng_.cfg_.n_layers, slot.pos, K + 1u);
	if (rc == 0)
		rc = eng_.primary_->final_norm_and_lm_head(K + 1u, false, verify_logits_.data());
	if (rc == 0)
		rc = eng_.primary_->sync();
	if (rc != 0) {
		set_err(err, "speculative target verify failed (" + std::to_string(rc) + ")");
		return rc;
	}

	uint32_t n_accepted = 0u;
	int32_t bonus_tok = 0;
	bool all_accepted = true;

	for (uint32_t i = 0u; i < K; i++) {
		const float *t_logits = verify_logits_.data() + static_cast<size_t>(i) * V;
		const int32_t d_tok = verify_tokens[i + 1u];
		if (slot.eff_opts.temperature <= 0.0f) {
			const int32_t t_tok = argmax_token(t_logits, V);
			if (t_tok == d_tok) {
				n_accepted++;
			} else {
				bonus_tok = t_tok;
				all_accepted = false;
				break;
			}
		} else {
			build_filtered_probs(t_logits, V, slot.eff_opts.temperature,
					     slot.eff_opts.top_k, slot.eff_opts.top_p, target_p_);
			const float px = target_p_[static_cast<size_t>(d_tok)];
			const float qx = draft_probs_[i][static_cast<size_t>(d_tok)];
			const float accept_prob = (qx > 0.0f) ? std::min(1.0f, px / qx)
							      : (px > 0.0f ? 1.0f : 0.0f);
			std::uniform_real_distribution<float> dist(0.0f, 1.0f);
			if (dist(slot.rng) < accept_prob) {
				n_accepted++;
			} else {
				residual_p_.resize(V);
				double rsum = 0.0;
				for (uint32_t v = 0u; v < V; v++) {
					float diff = target_p_[v] - draft_probs_[i][v];
					float pos_d = diff > 0.0f ? diff : 0.0f;
					residual_p_[v] = pos_d;
					rsum += static_cast<double>(pos_d);
				}
				if (rsum > 0.0) {
					const float inv = static_cast<float>(1.0 / rsum);
					for (uint32_t v = 0u; v < V; v++)
						residual_p_[v] *= inv;
					bonus_tok = sample_from_probs(residual_p_, slot.rng);
				} else {
					bonus_tok = sample_from_probs(target_p_, slot.rng);
				}
				all_accepted = false;
				break;
			}
		}
	}

	if (all_accepted) {
		const float *last_t_logits = verify_logits_.data() + static_cast<size_t>(K) * V;
		bonus_tok = sample_token(last_t_logits, V, slot.eff_opts, slot.rng);
	}

	slot.stats.spec_rounds++;
	slot.stats.spec_drafted  += K;
	slot.stats.spec_accepted += n_accepted;

	bool done = false;
	uint32_t last_logit_idx = n_accepted;

	for (uint32_t i = 0u; i < n_accepted; i++) {
		const int32_t tok = verify_tokens[i + 1u];
		last_logit_idx = i;
		emit_token(slot, tok);
		if (eng_.tok_.is_eos(tok) || slot.stats.generated_tokens >= max_tokens ||
		    slot.stats.stopped_by_sequence || is_req_cancelled(slot.item.req)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			done = true;
			break;
		}
	}

	if (!done && slot.stats.generated_tokens < max_tokens) {
		last_logit_idx = n_accepted;
		emit_token(slot, bonus_tok);
		if (eng_.tok_.is_eos(bonus_tok) || slot.stats.generated_tokens >= max_tokens ||
		    slot.stats.stopped_by_sequence || is_req_cancelled(slot.item.req)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			done = true;
		}
	}

	if (eng_.opts_.dump_logits) {
		const float *src = verify_logits_.data() + static_cast<size_t>(last_logit_idx) * V;
		slot.stats.last_logits.assign(src, src + V);
	}

	if (is_mtp && !done) {
		const auto th0 = SteadyClock::now();
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->export_mtp_hidden(eng_.shared_, 0u, K + 1u, eng_.opts_.wire_f32);
		if (rc == 0)
			rc = eng_.primary_->sync();
		if (rc == 0)
			rc = sync_shared_direction(eng_.shared_, eng_.primary_->kind(), eng_.secondary_->kind(),
						   0u, static_cast<size_t>(K + 1u) * h_row_bytes);
		const auto th1 = SteadyClock::now();
		slot.stats.handoff_total_us += elapsed_us(th0, th1);
		slot.stats.handoff_count++;
		if (rc != 0) {
			set_err(err, "speculative MTP export_mtp_hidden failed");
			return rc;
		}
		slot.cur_mtp_h_offset = static_cast<size_t>(n_accepted) * h_row_bytes;
	}

	const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
	const uint32_t accepted_prefix_len = commit_idx + 1u;

	if (!done || (!slot.stats.cancelled && !slot.stats.stopped_by_sequence &&
		      eng_.prefix_cache_ && eng_.prefix_cache_->enabled())) {
		rc = eng_.primary_->bind_thread();
		if (rc == 0) {
			if (slot.target_zero_replay) {
				rc = eng_.primary_->commit_recurrent_slot(commit_idx);
			} else if (commit_idx < K && target_has_rec) {
				rc = eng_.primary_->rollback_recurrent_state();
				if (rc == 0 && eng_.cfg_.has_ple())
					rc = eng_.primary_->set_ple_tokens(verify_tokens.data(), slot.pos, accepted_prefix_len);
				if (rc == 0)
					rc = eng_.primary_->embed_tokens(verify_tokens.data(), accepted_prefix_len);
				if (rc == 0)
					rc = eng_.primary_->run_layer_range(0u, eng_.cfg_.n_layers, slot.pos, accepted_prefix_len);
				if (rc == 0)
					rc = eng_.primary_->sync();
			}
		}
		if (rc != 0) {
			set_err(err, "speculative target state sync failed");
			return rc;
		}

		if (!is_mtp) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0) {
				if (commit_idx == K) {
					if (slot.draft_zero_replay)
						rc = eng_.secondary_->commit_recurrent_slot(K - 1u);
					const int32_t last_d = verify_tokens[K];
					if (rc == 0 && eng_.draft_cfg_.has_ple())
						rc = eng_.secondary_->set_ple_tokens(&last_d, slot.pos + K, 1u);
					if (rc == 0)
						rc = eng_.secondary_->embed_tokens(&last_d, 1u);
					if (rc == 0)
						rc = eng_.secondary_->run_layer_range(0u, eng_.draft_cfg_.n_layers, slot.pos + K, 1u);
					if (rc == 0 && slot.draft_zero_replay)
						rc = eng_.secondary_->commit_recurrent_slot(0u);
					if (rc == 0)
						rc = eng_.secondary_->sync();
				} else if (slot.draft_zero_replay) {
					rc = eng_.secondary_->commit_recurrent_slot(commit_idx);
				} else if (accepted_prefix_len < K && draft_has_rec) {
					rc = eng_.secondary_->rollback_recurrent_state();
					if (rc == 0 && eng_.draft_cfg_.has_ple())
						rc = eng_.secondary_->set_ple_tokens(verify_tokens.data(), slot.pos, accepted_prefix_len);
					if (rc == 0)
						rc = eng_.secondary_->embed_tokens(verify_tokens.data(), accepted_prefix_len);
					if (rc == 0)
						rc = eng_.secondary_->run_layer_range(0u, eng_.draft_cfg_.n_layers, slot.pos, accepted_prefix_len);
					if (rc == 0)
						rc = eng_.secondary_->sync();
				}
			}
			if (rc != 0) {
				set_err(err, "speculative draft state sync failed");
				return rc;
			}
		}
	}

	for (uint32_t j = 0u; j < accepted_prefix_len; j++)
		slot.processed.push_back(verify_tokens[j]);
	slot.pos += accepted_prefix_len;
	slot.cur_tok = bonus_tok;

	if (done || slot.pos >= eng_.opts_.context_len) {
		disable_spec_history_mode(slot);
		if (!slot.stats.cancelled && !slot.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.pos, true);
		finish_slot(slot.id, 0, "");
	}
	return 0;
}

int ContinuousBatcher::run_decode_batch(const std::vector<uint32_t> &dec_slots, std::string *err)
{
	const uint32_t B = static_cast<uint32_t>(dec_slots.size());
	if (B == 0u)
		return 0;

	BatchItem items[kMaxBatchSlots];
	int32_t   toks[kMaxBatchSlots];
	for (uint32_t i = 0u; i < B; i++) {
		const auto &slot = *slots_[dec_slots[i]];
		items[i] = BatchItem{slot.id, slot.pos};
		toks[i]  = slot.cur_tok;
	}

	const uint32_t V = eng_.cfg_.vocab_size;
	batch_logits_.resize(static_cast<size_t>(B) * V);

	int rc = eng_.primary_->bind_thread();
	if (rc != 0) {
		set_err(err, "batcher decode primary bind_thread failed");
		return rc;
	}

	switch (eng_.opts_.mode) {
	case ExecMode::SingleCpu:
	case ExecMode::SingleMetal:
	case ExecMode::SingleHip:
	case ExecMode::Speculative: {
		if (eng_.cfg_.has_ple())
			rc = eng_.primary_->set_ple_tokens_batched(items, toks, B);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(toks, B);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_batched(0u, eng_.cfg_.n_layers, items, B);
		if (rc == 0)
			rc = eng_.primary_->final_norm_and_lm_head(B, false, batch_logits_.data());
		if (rc == 0)
			rc = eng_.primary_->sync();
		break;
	}

	case ExecMode::LayerSplit: {
		if (eng_.cfg_.has_ple())
			rc = eng_.primary_->set_ple_tokens_batched(items, toks, B);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(toks, B);
		if (rc == 0)
			rc = eng_.primary_->run_layer_range_batched(0u, eng_.resolved_split_layer_, items, B);
		if (rc == 0) {
			double h_us = 0.0;
			uint64_t h_cnt = 0u;
			rc = run_layer_split_handoff(B, items[0].pos, h_us, h_cnt, err);
			if (rc == 0) {
				for (uint32_t sid : dec_slots) {
					slots_[sid]->stats.handoff_total_us += h_us;
					slots_[sid]->stats.handoff_count += h_cnt;
				}
			}
		}
		if (rc == 0 && eng_.cfg_.has_ple())
			rc = eng_.secondary_->set_ple_tokens_batched(items, toks, B);
		if (rc == 0)
			rc = eng_.secondary_->run_layer_range_batched(
				eng_.resolved_split_layer_, eng_.cfg_.n_layers, items, B);
		if (rc == 0)
			rc = eng_.secondary_->final_norm_and_lm_head(B, false, batch_logits_.data());
		if (rc == 0)
			rc = eng_.secondary_->sync();
		break;
	}

	case ExecMode::ExpertSplit: {
		if (eng_.cfg_.has_ple())
			rc = eng_.primary_->set_ple_tokens_batched(items, toks, B);
		if (rc == 0)
			rc = eng_.primary_->embed_tokens(toks, B);
		if (rc == 0)
			rc = run_expert_split_layers_batched(items, B, dec_slots, err);
		if (rc == 0)
			rc = eng_.primary_->final_norm_and_lm_head(B, false, batch_logits_.data());
		if (rc == 0)
			rc = eng_.primary_->sync();
		break;
	}

	default:
		set_err(err, "ContinuousBatcher decode unsupported mode");
		return -EINVAL;
	}

	if (rc != 0) {
		set_err(err, "batcher decode step failed (" + std::to_string(rc) + ")");
		return rc;
	}

	for (uint32_t i = 0u; i < B; i++) {
		const uint32_t sid = dec_slots[i];
		auto &slot = *slots_[sid];
		slot.processed.push_back(slot.cur_tok);
		slot.pos++;

		const float *row = batch_logits_.data() + static_cast<size_t>(i) * V;
		if (eng_.opts_.dump_logits)
			slot.stats.last_logits.assign(row, row + V);

		const int32_t next_tok = sample_token(row, V, slot.eff_opts, slot.rng);
		emit_token(slot, next_tok);
		slot.cur_tok = next_tok;

		const uint32_t max_tokens = slot.item.req.max_tokens;
		if (eng_.tok_.is_eos(next_tok) ||
		    slot.stats.generated_tokens >= max_tokens ||
		    slot.pos >= eng_.opts_.context_len ||
		    slot.stats.stopped_by_sequence ||
		    is_req_cancelled(slot.item.req)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			else if (!slot.stats.stopped_by_sequence)
				save_slot_checkpoint(slot, slot.pos, false);
			finish_slot(sid, 0, "");
		}
	}

	return 0;
}

bool ContinuousBatcher::step_once(std::string *err)
{
	/* 1. Cancel sweep */
	sweep_cancelled();

	/* 2. Admit queued requests into free slots (triggers Option 2 switch if slot 0 was solo spec) */
	admit_pending();

	if (count_active_slots() == 0u) {
		update_status_gauges();
		return !pending_empty();
	}

	/* 3. Option 2 Hybrid Speculative Auto-Switch: solo eligible slot 0 decoding */
	if (eng_.opts_.mode == ExecMode::Speculative &&
	    count_active_slots() == 1u &&
	    slots_[0]->state == SlotState::Decoding &&
	    slots_[0]->speculative_eligible &&
	    pending_empty()) {
		spec_mode_active_.store(true, std::memory_order_relaxed);
		std::string step_err;
		int rc = run_speculative_round_slot0(*slots_[0], &step_err);
		if (rc != 0) {
			set_err(err, step_err);
			finish_slot(0u, rc, step_err);
		}
		update_status_gauges();
		return has_work();
	}

	/* 4. Chunked prefill: advance one prefilling slot by at most prefill_chunk */
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state == SlotState::Prefilling) {
			std::string step_err;
			int rc = run_prefill_chunk(*slots_[s], &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				finish_slot(s, rc, step_err);
			}
			break;
		}
	}

	/* 5. Re-sweep cancellations & collect all Decoding slots for one batched decode step */
	sweep_cancelled();
	std::vector<uint32_t> dec_slots;
	dec_slots.reserve(max_slots_);
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state == SlotState::Decoding)
			dec_slots.push_back(s);
	}

	if (!dec_slots.empty()) {
		/* If we just finished prefill of solo speculative slot 0, let next step_once run spec round */
		const bool defer_solo_spec = (eng_.opts_.mode == ExecMode::Speculative &&
					      dec_slots.size() == 1u &&
					      dec_slots[0] == 0u &&
					      count_active_slots() == 1u &&
					      slots_[0]->speculative_eligible &&
					      pending_empty());
		if (!defer_solo_spec) {
			spec_mode_active_.store(false, std::memory_order_relaxed);
			std::string step_err;
			int rc = run_decode_batch(dec_slots, &step_err);
			if (rc != 0) {
				set_err(err, step_err);
				for (uint32_t sid : dec_slots)
					finish_slot(sid, rc, step_err);
			}
		}
	}

	update_status_gauges();
	return has_work();
}

} /* namespace cinder */
