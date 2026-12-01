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
#include "sampling.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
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
		cur_mtp_h_offset     = 0u;
	}
};

struct ContinuousBatcher::PreemptedSlot {
	BatchSubmitItem      item;
	EngineOptions        eff_opts;
	std::mt19937_64      rng;
	StopSequenceFilter   stop_filter;
	RunStats             stats;
	std::vector<int32_t> processed;
	uint32_t             prompt_pos       = 0u;
	uint32_t             pos              = 0u;
	uint32_t             ckpt_target      = 0u;
	int32_t              cur_tok          = -1;
	SlotState            resume_state     = SlotState::Decoding;
	bool                 checkpoint_saved = false;
	SteadyClock::time_point prefill_t0{};
	SteadyClock::time_point decode_t0{};
	bool                 prefill_timing   = false;
	bool                 decode_timing    = false;
	StateSnapshot        primary_snap;
	StateSnapshot        secondary_snap;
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
	sweep_cancelled();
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
	pending_slots_.fetch_add(1u, std::memory_order_relaxed);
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
	st.pending_slots    = pending_slots_.load(std::memory_order_relaxed);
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

uint32_t ContinuousBatcher::count_uncommitted_prefill_blocks() const
{
	uint64_t reserved = 0u;
	for (const auto &s : slots_) {
		if (s->state != SlotState::Prefilling)
			continue;
		const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(
			static_cast<uint32_t>(s->item.req.prompt_ids.size()));
		const uint32_t done_blks = KvBlockPool::blocks_for_tokens(s->prompt_pos);
		if (prompt_blks > done_blks)
			reserved += static_cast<uint64_t>(prompt_blks - done_blks);
	}
	return static_cast<uint32_t>(std::min<uint64_t>(reserved, 0xFFFFFFFFull));
}

uint32_t ContinuousBatcher::count_shared_prefix_blocks(const int32_t *token_ids,
						       uint32_t max_tokens) const
{
	if (!token_ids || max_tokens < kKvBlockSize)
		return 0u;
	const bool sec_is_ls = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	bool have = false;
	uint32_t min_active_shared = 0u;

	auto active_discount_for = [&](const ComputeBackend *be) {
		if (!be)
			return;
		const KvPoolStats st = be->kv_pool_stats();
		if (st.total_blocks == 0u)
			return;
		const uint32_t matched = be->count_matching_prefix_blocks(token_ids, max_tokens);
		/*
		 * Warm (refcount == 0) blocks are already included in avail_blocks() and
		 * decrement avail_blocks() when pinned; only Active (refcount >= 1) matching
		 * blocks are truly free to share without consuming avail_blocks(). Since at
		 * most st.warm_blocks of `matched` can be Warm, (matched - min(matched, warm))
		 * is a safe lower bound on zero-cost Active shared blocks and prevents
		 * preemption/resume thrashing on Warm blocks.
		 */
		const uint32_t active_lb = (matched > st.warm_blocks) ? (matched - st.warm_blocks) : 0u;
		min_active_shared = have ? std::min(min_active_shared, active_lb) : active_lb;
		have = true;
	};

	active_discount_for(eng_.primary_.get());
	if (sec_is_ls)
		active_discount_for(eng_.secondary_.get());

	return have ? min_active_shared : 0u;
}

uint32_t ContinuousBatcher::min_total_kv_blocks() const
{
	uint32_t min_tot = 0u;
	if (eng_.primary_) {
		const KvPoolStats ps = eng_.primary_->kv_pool_stats();
		if (ps.total_blocks > 0u)
			min_tot = ps.total_blocks;
	}
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		const KvPoolStats ss = eng_.secondary_->kv_pool_stats();
		if (ss.total_blocks > 0u)
			min_tot = (min_tot > 0u) ? std::min(min_tot, ss.total_blocks) : ss.total_blocks;
	}
	return min_tot;
}

uint32_t ContinuousBatcher::min_avail_kv_blocks() const
{
	bool have = false;
	uint32_t min_av = 0u;
	if (eng_.primary_) {
		const KvPoolStats ps = eng_.primary_->kv_pool_stats();
		if (ps.total_blocks > 0u) {
			min_av = ps.free_blocks + ps.warm_blocks;
			have   = true;
		}
	}
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		const KvPoolStats ss = eng_.secondary_->kv_pool_stats();
		if (ss.total_blocks > 0u) {
			const uint32_t sec_av = ss.free_blocks + ss.warm_blocks;
			min_av = have ? std::min(min_av, sec_av) : sec_av;
			have   = true;
		}
	}
	return min_av;
}

bool ContinuousBatcher::has_work() const
{
	if (count_active_slots() > 0u || !preempted_.empty())
		return true;
	return !pending_empty();
}

bool ContinuousBatcher::is_solo_spec_ready(bool has_external_waiters, bool require_decoding) const
{
	if (eng_.opts_.mode != ExecMode::Speculative || count_active_slots() != 1u)
		return false;
	const auto &s0 = *slots_[0];
	const bool state_ok = require_decoding
				      ? (s0.state == SlotState::Decoding)
				      : (s0.state != SlotState::Empty);
	return state_ok && s0.speculative_eligible && !has_external_waiters &&
	       preempted_.empty() && pending_empty();
}

bool ContinuousBatcher::is_slot_hybrid(bool solo_spec) const
{
	const bool is_mtp_spec = (solo_spec && eng_.opts_.draft_mode == DraftMode::Mtp);
	return has_recurrent_state(eng_.cfg_) ||
	       is_mtp_spec ||
	       (solo_spec &&
		eng_.opts_.draft_mode == DraftMode::External &&
		has_recurrent_state(eng_.draft_cfg_));
}

bool ContinuousBatcher::should_stop_slot(const SlotCtx &slot, int32_t tok_id, bool check_context) const
{
	return eng_.tok_.is_eos(tok_id) ||
	       slot.stats.generated_tokens >= slot.item.req.max_tokens ||
	       (check_context && slot.pos >= eng_.effective_kv_seq_limit()) ||
	       slot.stats.stopped_by_sequence ||
	       is_req_cancelled(slot.item.req);
}

void ContinuousBatcher::update_status_gauges(bool has_external_waiters)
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
	uint32_t q_cnt = 0u;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		q_cnt = static_cast<uint32_t>(pending_.size());
	}
	q_cnt += static_cast<uint32_t>(preempted_.size());

	active_slots_.store(act, std::memory_order_relaxed);
	decoding_slots_.store(dec, std::memory_order_relaxed);
	prefilling_slots_.store(pf, std::memory_order_relaxed);
	pending_slots_.store(q_cnt, std::memory_order_relaxed);
	spec_mode_active_.store(is_solo_spec_ready(has_external_waiters, /*require_decoding=*/false),
				std::memory_order_relaxed);
	eng_.refresh_kv_pool_stats();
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

void ContinuousBatcher::save_slot_checkpoint(SlotCtx &slot,
					     uint32_t seq_n,
					     bool include_secondary,
					     size_t mtp_h_offset)
{
	if (!eng_.prefix_cache_ || !eng_.prefix_cache_->enabled() ||
	    seq_n == 0u || seq_n >= eng_.opts_.context_len || slot.processed.size() < seq_n)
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
		if (is_mtp) {
			if (!slot.mtp_has_prev_h || !eng_.shared_)
				return;
			struct cinder_metal_buf_info bi{};
			const size_t h_row_bytes =
				static_cast<size_t>(eng_.cfg_.residual_dim()) *
				(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (cinder_metal_buf_get_info(eng_.shared_, &bi) != 0 ||
			    !bi.cpu_ptr || mtp_h_offset > bi.size ||
			    bi.size - mtp_h_offset < h_row_bytes)
				return;
			if (eng_.primary_->kind() == BackendKind::Metal &&
			    eng_.secondary_->kind() == BackendKind::Metal &&
			    !bi.is_zero_copy) {
				if (cinder_metal_buf_sync_to_r9700(eng_.shared_, mtp_h_offset, h_row_bytes) != 0)
					return;
			}
			const auto *src = static_cast<const uint8_t *>(bi.cpu_ptr) + mtp_h_offset;
			ss.mtp_boundary_h.assign(src, src + h_row_bytes);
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

	/* Immediately reclaim paged KV blocks so they return to Free/Warm without delay */
	if (eng_.primary_ && eng_.primary_->bind_thread() == 0)
		eng_.primary_->reset_slot(slot_id);
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(slot_id);
	} else if (eng_.opts_.mode == ExecMode::Speculative && slot_id == 0u && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
	}

	slot.clear();
	update_status_gauges();

	if (cb)
		cb(rc, final_stats, err_msg);
}

void ContinuousBatcher::sweep_cancelled()
{
	std::deque<BatchSubmitItem> dropped;
	bool global_cancel = false;
	{
		std::lock_guard<std::mutex> lk(queue_mu_);
		global_cancel = cancel_all_flag_.exchange(false, std::memory_order_acq_rel);
		if (global_cancel) {
			dropped.swap(pending_);
		} else if (!pending_.empty()) {
			auto it = pending_.begin();
			while (it != pending_.end()) {
				if (is_req_cancelled(it->req)) {
					dropped.push_back(std::move(*it));
					it = pending_.erase(it);
				} else {
					++it;
				}
			}
		}
	}

	for (uint32_t s = 0u; s < max_slots_; s++) {
		auto &slot = *slots_[s];
		if (slot.state == SlotState::Empty)
			continue;
		if (global_cancel || is_req_cancelled(slot.item.req)) {
			slot.stats.cancelled = true;
			finish_slot(s, 0, "");
		}
	}

	std::vector<std::unique_ptr<PreemptedSlot>> dropped_preempted;
	auto pit = preempted_.begin();
	while (pit != preempted_.end()) {
		auto &p = **pit;
		if (global_cancel || is_req_cancelled(p.item.req)) {
			dropped_preempted.push_back(std::move(*pit));
			pit = preempted_.erase(pit);
		} else {
			++pit;
		}
	}
	if (!dropped_preempted.empty() || !dropped.empty())
		update_status_gauges();

	for (auto &p : dropped_preempted) {
		if (p->decode_timing) {
			p->stats.decode_ms = elapsed_ms(p->decode_t0, SteadyClock::now());
			p->decode_timing = false;
		} else if (p->prefill_timing) {
			p->stats.prefill_ms = elapsed_ms(p->prefill_t0, SteadyClock::now());
			p->prefill_timing = false;
		}
		p->stats.cancelled = true;
		if (p->item.on_done)
			p->item.on_done(0, p->stats, "");
	}

	for (auto &it : dropped) {
		RunStats st{};
		st.prompt_tokens = static_cast<uint32_t>(it.req.prompt_ids.size());
		st.cancelled = true;
		if (it.on_done)
			it.on_done(0, st, "");
	}
}

void ContinuousBatcher::commit_slot_kv_blocks(uint32_t slot_id,
					      const int32_t *tokens,
					      uint32_t pos_start,
					      uint32_t n_tokens,
					      bool include_ext_draft)
{
	if (!tokens || n_tokens == 0u)
		return;
	if (eng_.primary_ && eng_.primary_->bind_thread() == 0)
		(void)eng_.primary_->commit_full_kv_blocks(slot_id, tokens, pos_start, n_tokens);
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(slot_id, tokens, pos_start, n_tokens);
	} else if (include_ext_draft && slot_id == 0u && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(0u, tokens, pos_start, n_tokens);
	}
}

uint32_t ContinuousBatcher::try_restore_slot_prefix(SlotCtx &slot, bool solo_spec, bool record_miss)
{
	if (eng_.opts_.mode == ExecMode::PrefillDecode)
		return 0u;

	const auto &prompt_ids = slot.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());
	const bool is_mtp_spec = (solo_spec && eng_.opts_.draft_mode == DraftMode::Mtp);
	const bool is_hybrid   = is_slot_hybrid(solo_spec);
	const bool sec_is_ls   = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	const bool sec_is_ext  = (solo_spec && eng_.opts_.draft_mode == DraftMode::External &&
				  eng_.secondary_ != nullptr);
	const bool require_sec = solo_spec || sec_is_ls;
	const uint32_t sec_sid = sec_is_ext ? 0u : slot.id;
	const bool pri_has_kv  = (eng_.primary_ && eng_.primary_->kv_pool_stats().total_blocks > 0u);
	const bool sec_has_kv  = ((sec_is_ls || sec_is_ext) &&
				  eng_.secondary_->kv_pool_stats().total_blocks > 0u);

	/*
	 * 1. Pure-attention models: attempt zero-copy 0 ms in-VRAM CoW prefix block
	 *    pinning first (works even when host-RAM PrefixCache is disabled).
	 */
	if (!is_hybrid && prompt_len > kKvBlockSize && (pri_has_kv || sec_has_kv)) {
		const uint32_t max_match = prompt_len - 1u;
		uint32_t matched_pri = 0u;
		uint32_t matched_sec = 0u;
		if (pri_has_kv && eng_.primary_->bind_thread() == 0)
			(void)eng_.primary_->match_and_pin_prefix_blocks(
				slot.id, prompt_ids.data(), max_match, matched_pri);
		if (sec_has_kv) {
			const uint32_t sec_limit = pri_has_kv ? matched_pri : max_match;
			if (sec_limit >= kKvBlockSize && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->match_and_pin_prefix_blocks(
					sec_sid, prompt_ids.data(), sec_limit, matched_sec);
		}
		uint32_t matched_kv = 0u;
		if (pri_has_kv && sec_has_kv) {
			matched_kv = std::min(matched_pri, matched_sec);
			if (matched_pri > matched_kv && eng_.primary_->bind_thread() == 0)
				eng_.primary_->truncate_slot_kv_blocks(slot.id, matched_kv >> kKvBlockShift);
			if (matched_sec > matched_kv && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->truncate_slot_kv_blocks(sec_sid, matched_kv >> kKvBlockShift);
		} else if (pri_has_kv) {
			matched_kv = matched_pri;
		} else {
			matched_kv = matched_sec;
		}
		if (matched_kv > 0u) {
			slot.stats.prefix_cache_hit     = true;
			slot.stats.cached_prompt_tokens = matched_kv;
			return matched_kv;
		}
	}

	/* 2. Host-RAM PrefixCache lookup (hybrid recurrent state or pure-attention cold fallback) */
	if (!eng_.prefix_cache_ || !eng_.prefix_cache_->enabled())
		return 0u;

	uint32_t cached_len = 0u;
	std::shared_ptr<const PrefixCacheEntry> hit = eng_.prefix_cache_->find_best_match(
		prompt_ids, is_hybrid, cached_len, require_sec);
	if (!hit || cached_len == 0u) {
		if (record_miss)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	const size_t expected_h_row_bytes =
		static_cast<size_t>(eng_.cfg_.residual_dim()) *
		(eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t));
	if ((require_sec && hit->secondary_snap.empty()) ||
	    (is_mtp_spec && hit->secondary_snap.mtp_boundary_h.size() != expected_h_row_bytes)) {
		if (record_miss)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	/*
	 * For hybrid models, pin any warm/active full 16-token KV blocks up to
	 * (cached_len & ~15) so restore_state_snapshot_slot skips copying them.
	 */
	const uint32_t full_limit = cached_len & ~(kKvBlockSize - 1u);
	uint32_t pinned_pri = 0u;
	uint32_t pinned_sec = 0u;
	if (is_hybrid && full_limit > 0u) {
		if (pri_has_kv && eng_.primary_->bind_thread() == 0)
			(void)eng_.primary_->match_and_pin_prefix_blocks(
				slot.id, prompt_ids.data(), full_limit, pinned_pri);
		if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->match_and_pin_prefix_blocks(
				sec_sid, prompt_ids.data(), full_limit, pinned_sec);
	}

	int rrc = eng_.primary_->bind_thread();
	if (rrc == 0) {
		rrc = eng_.primary_->restore_state_snapshot_slot(
			slot.id, hit->primary_snap, cached_len,
			(is_hybrid && pri_has_kv) ? (pinned_pri >> kKvBlockShift) : 0u);
	}

	if (rrc == 0 && sec_is_ls) {
		rrc = eng_.secondary_->bind_thread();
		if (rrc == 0) {
			rrc = eng_.secondary_->restore_state_snapshot_slot(
				slot.id, hit->secondary_snap, cached_len,
				(is_hybrid && sec_has_kv) ? (pinned_sec >> kKvBlockShift) : 0u);
		}
	} else if (rrc == 0 && solo_spec && eng_.secondary_) {
		rrc = eng_.secondary_->bind_thread();
		if (rrc == 0) {
			rrc = eng_.secondary_->restore_state_snapshot_slot(
				0u, hit->secondary_snap, cached_len,
				(is_hybrid && sec_has_kv) ? (pinned_sec >> kKvBlockShift) : 0u);
		}
		if (rrc == 0 && is_mtp_spec && eng_.shared_) {
			struct cinder_metal_buf_info bi{};
			rrc = cinder_metal_buf_get_info(eng_.shared_, &bi);
			if (rrc == 0 && (!bi.cpu_ptr || bi.size < expected_h_row_bytes))
				rrc = -EIO;
			if (rrc == 0) {
				std::memcpy(bi.cpu_ptr,
					    hit->secondary_snap.mtp_boundary_h.data(),
					    expected_h_row_bytes);
				rrc = sync_shared_direction(eng_.shared_, BackendKind::Cpu,
							    eng_.secondary_->kind(),
							    0u, expected_h_row_bytes);
			}
			if (rrc == 0)
				slot.mtp_has_prev_h = true;
		}
	}

	if (rrc != 0) {
		/* Roll back any pinned/partial blocks cleanly (e.g. on -ENOSPC) */
		if (eng_.primary_->bind_thread() == 0)
			eng_.primary_->reset_slot(slot.id);
		if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(slot.id);
		else if (solo_spec && eng_.secondary_ && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
		if (record_miss)
			eng_.prefix_cache_->record_miss();
		return 0u;
	}

	/* Seal newly restored full blocks so subsequent slots can share them via CoW */
	if (full_limit > 0u) {
		if (pri_has_kv && full_limit > pinned_pri && eng_.primary_->bind_thread() == 0)
			(void)eng_.primary_->commit_full_kv_blocks(
				slot.id, prompt_ids.data(), pinned_pri, full_limit - pinned_pri);
		if (sec_has_kv && full_limit > pinned_sec && eng_.secondary_->bind_thread() == 0)
			(void)eng_.secondary_->commit_full_kv_blocks(
				sec_sid, prompt_ids.data(), pinned_sec, full_limit - pinned_sec);
	}

	eng_.prefix_cache_->record_hit(hit, cached_len);
	slot.stats.prefix_cache_hit     = true;
	slot.stats.cached_prompt_tokens = cached_len;
	return cached_len;
}

uint32_t ContinuousBatcher::pick_victim_slot(bool require_has_blocks) const
{
	auto select = [&](bool skip_slot0) -> uint32_t {
		uint32_t best = UINT32_MAX;
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (skip_slot0 && s == 0u)
				continue;
			const auto &sl = *slots_[s];
			if (sl.state == SlotState::Empty)
				continue;
			if (require_has_blocks && sl.pos == 0u)
				continue;
			if (best == UINT32_MAX) {
				best = s;
				continue;
			}
			const auto &cur = *slots_[best];
			const bool sl_pf  = (sl.state == SlotState::Prefilling);
			const bool cur_pf = (cur.state == SlotState::Prefilling);
			if (sl_pf != cur_pf) {
				if (sl_pf)
					best = s;
			} else if (sl.stats.generated_tokens != cur.stats.generated_tokens) {
				if (sl.stats.generated_tokens < cur.stats.generated_tokens)
					best = s;
			} else if (s > best) {
				best = s;
			}
		}
		return best;
	};

	uint32_t v = select(/*skip_slot0=*/true);
	if (v != UINT32_MAX)
		return v;
	return select(/*skip_slot0=*/false);
}

int ContinuousBatcher::preempt_victim_slot(uint32_t victim_id, std::string *err)
{
	auto &v = *slots_[victim_id];
	if (v.state == SlotState::Empty)
		return 0;

	if (victim_id == 0u && v.speculative_eligible)
		transition_slot0_from_spec(v);

	auto pre = std::make_unique<PreemptedSlot>();
	if (v.pos > 0u) {
		int rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->capture_state_snapshot_slot(victim_id, v.pos, 0u, pre->primary_snap);
		if (rc == 0 && eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->capture_state_snapshot_slot(
					victim_id, v.pos, 0u, pre->secondary_snap);
		}
		if (rc != 0) {
			set_err(err, "failed to capture state snapshot for preempted slot (" +
					     std::to_string(rc) + ")");
			return rc;
		}
	}

	if (eng_.primary_->bind_thread() == 0)
		eng_.primary_->reset_slot(victim_id);
	if (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(victim_id);
	} else if (eng_.opts_.mode == ExecMode::Speculative && victim_id == 0u && eng_.secondary_) {
		if (eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(0u);
	}

	pre->item             = std::move(v.item);
	pre->eff_opts         = v.eff_opts;
	pre->rng              = v.rng;
	pre->stop_filter      = std::move(v.stop_filter);
	pre->stats            = std::move(v.stats);
	pre->processed        = std::move(v.processed);
	pre->prompt_pos       = v.prompt_pos;
	pre->pos              = v.pos;
	pre->ckpt_target      = v.ckpt_target;
	pre->cur_tok          = v.cur_tok;
	pre->resume_state     = v.state;
	pre->checkpoint_saved = v.checkpoint_saved;
	pre->prefill_t0       = v.prefill_t0;
	pre->decode_t0        = v.decode_t0;
	pre->prefill_timing   = v.prefill_timing;
	pre->decode_timing    = v.decode_timing;

	v.clear();
	preempted_.push_front(std::move(pre));
	kv_preemptions_total_.fetch_add(1u, std::memory_order_relaxed);
	update_status_gauges();
	return 0;
}

int ContinuousBatcher::reserve_or_preempt(const BatchItem *items,
					  uint32_t n_items,
					  bool &preempted_any,
					  std::string *err,
					  uint32_t prefill_self_slot)
{
	preempted_any = false;
	if (n_items == 0u)
		return 0;

	const bool dual_ls = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	int rc = 0;
	if (dual_ls &&
	    (!eng_.primary_->can_reserve_batch_kv_blocks(items, n_items) ||
	     !eng_.secondary_->can_reserve_batch_kv_blocks(items, n_items))) {
		rc = -ENOSPC;
	} else {
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->reserve_batch_kv_blocks(items, n_items);
		if (rc == 0 && dual_ls) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->reserve_batch_kv_blocks(items, n_items);
		}
	}
	if (rc == 0)
		return 0;
	if (rc != -ENOSPC) {
		set_err(err, "reserve_batch_kv_blocks failed (" + std::to_string(rc) + ")");
		return rc;
	}

	const uint32_t n_act = count_active_slots();
	if (n_act <= 1u) {
		/* Sole active slot hit physical KV pool limit -> finish cleanly (finish_reason="length") */
		for (uint32_t s = 0u; s < max_slots_; s++) {
			if (slots_[s]->state != SlotState::Empty) {
				finish_slot(s, 0, "");
				break;
			}
		}
		preempted_any = true;
		return 0;
	}

	/* If a fresh prefill slot (pos == 0) triggered -ENOSPC, defer itself cleanly first */
	if (prefill_self_slot < max_slots_ && slots_[prefill_self_slot]->state == SlotState::Prefilling &&
	    slots_[prefill_self_slot]->pos == 0u) {
		int prc = preempt_victim_slot(prefill_self_slot, err);
		if (prc != 0)
			return prc;
		preempted_any = true;
		return 0;
	}

	uint32_t slots_with_blocks = 0u;
	for (uint32_t s = 0u; s < max_slots_; s++) {
		if (slots_[s]->state != SlotState::Empty && slots_[s]->pos > 0u)
			slots_with_blocks++;
	}

	uint32_t victim = pick_victim_slot(/*require_has_blocks=*/true);
	if (victim == UINT32_MAX)
		victim = pick_victim_slot(/*require_has_blocks=*/false);
	if (victim == UINT32_MAX)
		return -ENOSPC;

	if (slots_with_blocks <= 1u) {
		/* Only one slot holds all KV blocks and still exceeded physical pool capacity */
		finish_slot(victim, 0, "");
		preempted_any = true;
		return 0;
	}

	int prc = preempt_victim_slot(victim, err);
	if (prc != 0)
		return prc;
	preempted_any = true;
	return 0;
}

bool ContinuousBatcher::try_resume_preempted(uint32_t free_sid, bool has_external_waiters)
{
	if (preempted_.empty())
		return false;

	auto &pre = *preempted_.front();
	const uint32_t total_blks   = min_total_kv_blocks();
	const uint32_t active_now   = count_active_slots();
	const uint32_t restore_blks = KvBlockPool::blocks_for_tokens(pre.pos);
	const uint32_t prompt_blks  = KvBlockPool::blocks_for_tokens(
		static_cast<uint32_t>(pre.item.req.prompt_ids.size()));
	const uint32_t target_blks  = (pre.resume_state == SlotState::Prefilling)
					      ? std::max(restore_blks, prompt_blks)
					      : restore_blks;
	const uint32_t full_limit   = pre.pos & ~(kKvBlockSize - 1u);
	uint32_t shared_blks = 0u;
	if (full_limit > 0u && pre.processed.size() >= full_limit)
		shared_blks = count_shared_prefix_blocks(pre.processed.data(), full_limit);
	const uint32_t unshared_target = (target_blks > shared_blks) ? (target_blks - shared_blks) : 0u;
	const uint32_t need_blks       = unshared_target + kDecodeHeadroomBlocks;
	const uint32_t avail_blks      = min_avail_kv_blocks();
	const uint32_t uncommitted     = count_uncommitted_prefill_blocks();
	const uint32_t eff_avail       = (avail_blks > uncommitted) ? (avail_blks - uncommitted) : 0u;

	/*
	 * Only defer when active_now > 0u; when zero slots are active, fall through to
	 * restore (or clean error-completion) so step_once() can never busy-spin.
	 */
	if (active_now > 0u && total_blks > 0u && eff_avail < need_blks)
		return false;

	if (eng_.opts_.mode == ExecMode::Speculative &&
	    slots_[0]->state != SlotState::Empty && slots_[0]->speculative_eligible) {
		transition_slot0_from_spec(*slots_[0]);
	}

	const bool sec_is_ls  = (eng_.opts_.mode == ExecMode::LayerSplit && eng_.secondary_ != nullptr);
	const bool pri_has_kv = (eng_.primary_ && eng_.primary_->kv_pool_stats().total_blocks > 0u);
	const bool sec_has_kv = (sec_is_ls && eng_.secondary_->kv_pool_stats().total_blocks > 0u);

	if (pre.pos > 0u) {
		uint32_t pinned_pri = 0u;
		uint32_t pinned_sec = 0u;
		if (full_limit > 0u && pre.processed.size() >= full_limit) {
			if (pri_has_kv && eng_.primary_->bind_thread() == 0)
				(void)eng_.primary_->match_and_pin_prefix_blocks(
					free_sid, pre.processed.data(), full_limit, pinned_pri);
			if (sec_has_kv && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->match_and_pin_prefix_blocks(
					free_sid, pre.processed.data(), full_limit, pinned_sec);
		}

		int rrc = eng_.primary_->bind_thread();
		if (rrc == 0) {
			rrc = eng_.primary_->restore_state_snapshot_slot(
				free_sid, pre.primary_snap, pre.pos,
				pri_has_kv ? (pinned_pri >> kKvBlockShift) : 0u);
		}
		if (rrc == 0 && sec_is_ls) {
			rrc = eng_.secondary_->bind_thread();
			if (rrc == 0) {
				rrc = eng_.secondary_->restore_state_snapshot_slot(
					free_sid, pre.secondary_snap, pre.pos,
					sec_has_kv ? (pinned_sec >> kKvBlockShift) : 0u);
			}
		}

		if (rrc != 0) {
			if (eng_.primary_->bind_thread() == 0)
				eng_.primary_->reset_slot(free_sid);
			if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
				eng_.secondary_->reset_slot(free_sid);
			if (rrc == -ENOSPC && active_now > 0u)
				return false; /* wait for active slots to finish */
			auto failed = std::move(preempted_.front());
			preempted_.pop_front();
			if (failed->decode_timing) {
				failed->stats.decode_ms = elapsed_ms(failed->decode_t0, SteadyClock::now());
				failed->decode_timing = false;
			} else if (failed->prefill_timing) {
				failed->stats.prefill_ms = elapsed_ms(failed->prefill_t0, SteadyClock::now());
				failed->prefill_timing = false;
			}
			const bool clean_len_stop = (rrc == -ENOSPC && failed->stats.generated_tokens > 0u);
			if (clean_len_stop && failed->stop_filter.active() &&
			    !failed->stop_filter.stopped() && !failed->stats.cancelled) {
				std::string tail = failed->stop_filter.finish();
				if (!tail.empty() && failed->item.on_token)
					failed->item.on_token(-1, tail);
			}
			if (failed->stats.stopped_by_sequence)
				failed->stats.cancelled = false;
			auto cb = std::move(failed->item.on_done);
			RunStats st = std::move(failed->stats);
			update_status_gauges(has_external_waiters);
			if (cb) {
				if (clean_len_stop)
					cb(0, st, "");
				else
					cb(rrc, st, "failed to restore preempted slot state");
			}
			return true;
		}

		if (full_limit > 0u && pre.processed.size() >= full_limit) {
			if (pri_has_kv && full_limit > pinned_pri && eng_.primary_->bind_thread() == 0)
				(void)eng_.primary_->commit_full_kv_blocks(
					free_sid, pre.processed.data(), pinned_pri, full_limit - pinned_pri);
			if (sec_has_kv && full_limit > pinned_sec && eng_.secondary_->bind_thread() == 0)
				(void)eng_.secondary_->commit_full_kv_blocks(
					free_sid, pre.processed.data(), pinned_sec, full_limit - pinned_sec);
		}
	} else {
		if (eng_.primary_->bind_thread() == 0)
			eng_.primary_->reset_slot(free_sid);
		if (sec_is_ls && eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->reset_slot(free_sid);
	}

	auto resumed = std::move(preempted_.front());
	preempted_.pop_front();

	auto &slot = *slots_[free_sid];
	slot.clear();
	slot.id                   = free_sid;
	slot.state                = resumed->resume_state;
	slot.item                 = std::move(resumed->item);
	slot.eff_opts             = resumed->eff_opts;
	slot.rng                  = resumed->rng;
	slot.stop_filter          = std::move(resumed->stop_filter);
	slot.stats                = std::move(resumed->stats);
	slot.processed            = std::move(resumed->processed);
	slot.prompt_pos           = resumed->prompt_pos;
	slot.pos                  = resumed->pos;
	slot.ckpt_target          = resumed->ckpt_target;
	slot.cur_tok              = resumed->cur_tok;
	slot.checkpoint_saved     = resumed->checkpoint_saved;
	slot.prefill_t0           = resumed->prefill_t0;
	slot.decode_t0            = resumed->decode_t0;
	slot.prefill_timing       = resumed->prefill_timing;
	slot.decode_timing        = resumed->decode_timing;
	slot.speculative_eligible = false;
	return true;
}

void ContinuousBatcher::admit_pending(bool has_external_waiters)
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

		/* Always prioritize resuming preempted_ slots before admitting new pending_ requests */
		if (!preempted_.empty()) {
			if (!try_resume_preempted(free_sid, has_external_waiters))
				break;
			continue;
		}

		const uint32_t total_blks   = min_total_kv_blocks();
		const uint32_t prior_active = count_active_slots();
		const uint32_t avail_blks   = min_avail_kv_blocks();
		const uint32_t uncommitted  = count_uncommitted_prefill_blocks();
		const uint32_t eff_avail    = (avail_blks > uncommitted) ? (avail_blks - uncommitted) : 0u;
		const bool is_hybrid        = is_slot_hybrid(/*solo_spec=*/false);

		BatchSubmitItem item;
		size_t remaining_after = 0u;
		bool deferred_by_watermark = false;
		{
			std::lock_guard<std::mutex> lk(queue_mu_);
			if (pending_.empty())
				break;

			const auto &front_req = pending_.front().req;
			if (!front_req.prompt_ids.empty() &&
			    front_req.prompt_ids.size() <= eng_.opts_.context_len &&
			    total_blks > 0u) {
				const uint32_t prompt_len  = static_cast<uint32_t>(front_req.prompt_ids.size());
				const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(prompt_len);
				/*
				 * Never defer oversized (prompt_blks > total_blks) or cancelled
				 * prompts behind the watermark: pop and reject/cancel immediately
				 * so they cannot head-of-line block valid requests.
				 */
				if (prompt_blks <= total_blks &&
				    !is_req_cancelled(front_req) &&
				    !cancel_all_flag_.load(std::memory_order_acquire) &&
				    prior_active > 0u) {
					uint32_t shared_blks = 0u;
					if (!is_hybrid && prompt_len > kKvBlockSize) {
						shared_blks = count_shared_prefix_blocks(
							front_req.prompt_ids.data(), prompt_len - 1u);
					}
					const uint32_t unshared_blks =
						(prompt_blks > shared_blks) ? (prompt_blks - shared_blks) : 0u;
					const uint32_t need_blks = unshared_blks + kDecodeHeadroomBlocks;
					if (eff_avail < need_blks)
						deferred_by_watermark = true;
				}
			}

			if (!deferred_by_watermark) {
				item = std::move(pending_.front());
				pending_.pop_front();
				remaining_after = pending_.size();
			}
		}
		if (deferred_by_watermark)
			break;

		/* Validate before touching any backend slot */
		RunStats err_stats{};
		err_stats.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
		if (item.req.prompt_ids.empty()) {
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, "prompt_ids is empty");
			continue;
		}
		if (item.req.prompt_ids.size() > eng_.opts_.context_len) {
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(-EINVAL, err_stats, "prompt length exceeds context_len");
			continue;
		}
		if (is_req_cancelled(item.req) || cancel_all_flag_.load(std::memory_order_acquire)) {
			err_stats.cancelled = true;
			update_status_gauges(has_external_waiters);
			if (item.on_done)
				item.on_done(0, err_stats, "");
			continue;
		}
		if (total_blks > 0u) {
			const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(err_stats.prompt_tokens);
			if (prompt_blks > total_blks) {
				update_status_gauges(has_external_waiters);
				if (item.on_done)
					item.on_done(-ENOSPC, err_stats,
						     "prompt exceeds --kv-pool-tokens capacity");
				continue;
			}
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

		const bool solo_spec = (eng_.opts_.mode == ExecMode::Speculative &&
					free_sid == 0u && prior_active == 0u &&
					remaining_after == 0u && !has_external_waiters);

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

		/* Defer miss recording when cached_len == 0 because run_prefill_chunk retries once at pos == 0 */
		const uint32_t cached_len = try_restore_slot_prefix(slot, solo_spec, /*record_miss=*/false);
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
	update_status_gauges(has_external_waiters);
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
		eng_.sync_backends();
		(void)cinder_metal_ring_reset(eng_.ring_);
		set_err(err, "batched layer-split ring handoff failed (" + std::to_string(rc) + ")");
		return rc;
	}
	handoff_us += elapsed_us(th0, th1);
	handoff_count++;
	return 0;
}

int ContinuousBatcher::run_expert_split_layers(const BatchItem *items,
					       uint32_t slot_id,
					       uint32_t pos,
					       uint32_t n_tokens,
					       const std::vector<uint32_t> &stat_slots,
					       std::string *err)
{
	ensure_expert_worker();
	const size_t elem_bytes  = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t io_bytes    = static_cast<size_t>(n_tokens) * eng_.cfg_.d_model * elem_bytes;
	const BackendKind pk = eng_.primary_->kind();
	const BackendKind sk = eng_.secondary_->kind();

	for (uint32_t l = 0u; l < eng_.cfg_.n_layers; l++) {
		uint32_t remote_active = 0u;
		int lrc = items
			  ? eng_.primary_->run_layer_split_moe_begin_batched(
				    l, items, n_tokens, 0u, eng_.resolved_hip_experts_,
				    eng_.shared_, eng_.expert_in_offset_, eng_.expert_route_offset_,
				    eng_.opts_.wire_f32, &remote_active)
			  : eng_.primary_->run_layer_split_moe_begin_slot(
				    l, slot_id, pos, n_tokens, 0u, eng_.resolved_hip_experts_,
				    eng_.shared_, eng_.expert_in_offset_, eng_.expert_route_offset_,
				    eng_.opts_.wire_f32, &remote_active);
		if (lrc != 0) {
			set_err(err, items ? "batched expert-split decode begin failed"
					   : "batched expert-split prefill begin failed");
			return lrc;
		}
		if (remote_active > 0u) {
			lrc = eng_.primary_->sync();
			if (lrc == 0)
				lrc = sync_shared_direction(eng_.shared_, pk, sk,
							    eng_.expert_in_offset_, io_bytes);
			if (lrc != 0)
				return lrc;
			/* Route metadata (MoeRouteHeader + IDs + weights) is always CPU-written
			 * and CPU-read; publish CPU stores rather than syncing mtl_buffer over
			 * cpu_ptr (which would corrupt routes under --force-staged). */
			cinder_metal_barrier_publish();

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
			const double h_us = elapsed_us(th0, th1);
			for (uint32_t sid : stat_slots) {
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
			lrc = eng_.primary_->run_layer_split_moe_local(l, n_tokens);
			for (uint32_t sid : stat_slots)
				slots_[sid]->stats.expert_split_skip_layers++;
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

int ContinuousBatcher::run_mtp_prefill_chunk(SlotCtx &slot, uint32_t p, uint32_t n)
{
	const auto &prompt_ids = slot.item.req.prompt_ids;
	struct cinder_metal_buf_info pf_info{};
	int rc = cinder_metal_buf_get_info(eng_.shared_, &pf_info);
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
			const uint32_t mtp_pos  = slot.mtp_has_prev_h ? (p - 1u) : p;
			const int32_t *mtp_toks = slot.mtp_has_prev_h
						  ? (prompt_ids.data() + p)
						  : (prompt_ids.data() + p + 1u);
			rc = eng_.secondary_->bind_thread();
			if (rc == 0)
				rc = eng_.secondary_->run_mtp_step(
					mtp_toks, mtp_pos, mtp_n,
					eng_.shared_, 0u, eng_.opts_.wire_f32,
					nullptr);
			if (rc == 0)
				rc = eng_.secondary_->sync();
		}
	}
	if (rc != 0)
		return rc;

	const size_t last_row_off = dst_off + static_cast<size_t>(n - 1u) * h_row_bytes;
	if (last_row_off > 0u) {
		if (eng_.primary_->kind() == BackendKind::Metal &&
		    eng_.secondary_->kind() == BackendKind::Metal &&
		    !pf_info.is_zero_copy) {
			rc = cinder_metal_buf_sync_to_r9700(eng_.shared_, last_row_off, h_row_bytes);
		}
		if (rc == 0) {
			std::memmove(pf_info.cpu_ptr,
				     static_cast<const uint8_t *>(pf_info.cpu_ptr) + last_row_off,
				     h_row_bytes);
			rc = sync_shared_direction(eng_.shared_, BackendKind::Cpu,
						   eng_.secondary_->kind(),
						   0u, h_row_bytes);
		}
	}
	if (rc == 0) {
		slot.mtp_has_prev_h   = true;
		slot.cur_mtp_h_offset = 0u;
	}
	return rc;
}

void ContinuousBatcher::arm_solo_spec_slot0(SlotCtx &slot)
{
	const bool is_mtp = (eng_.opts_.draft_mode == DraftMode::Mtp);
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
}

int ContinuousBatcher::run_prefill_chunk(SlotCtx &slot, std::string *err)
{
	const auto &prompt_ids = slot.item.req.prompt_ids;
	const uint32_t prompt_len = static_cast<uint32_t>(prompt_ids.size());

	/*
	 * If this slot has not prefilled any tokens yet, retry prefix/CoW lookup
	 * right before compute so simultaneous requests immediately share full
	 * blocks committed by earlier slots in the same batch.
	 */
	if (slot.prompt_pos == 0u) {
		const uint32_t late_cached = try_restore_slot_prefix(
			slot, slot.speculative_eligible, /*record_miss=*/true);
		if (late_cached > 0u) {
			slot.stats.prefill_tokens_computed = prompt_len - late_cached;
			slot.prompt_pos = late_cached;
			slot.pos        = late_cached;
			slot.processed.assign(prompt_ids.begin(), prompt_ids.begin() + late_cached);
			if (slot.ckpt_target <= late_cached)
				slot.ckpt_target = 0u;
		}
	}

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

	/* Atomically reserve paged KV blocks across primary (+ secondary in LayerSplit) before forward */
	for (;;) {
		const BatchItem req_item{slot.id, p + n - 1u};
		bool preempted_any = false;
		int rrc = reserve_or_preempt(&req_item, 1u, preempted_any, err, slot.id);
		if (rrc != 0)
			return rrc;
		if (slot.state == SlotState::Empty)
			return 0; /* slot itself was deferred to preempted_ or finished cleanly */
		if (!preempted_any)
			break;
	}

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
			rc = run_expert_split_layers(nullptr, slot.id, p, n, {slot.id}, err);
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
				rc = run_mtp_prefill_chunk(slot, p, n);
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
		if (err && err->empty())
			set_err(err, "batcher prefill chunk failed (" + std::to_string(rc) + ")");
		return rc;
	}

	slot.processed.insert(slot.processed.end(),
			      prompt_ids.begin() + p,
			      prompt_ids.begin() + p + n);
	slot.prompt_pos += n;
	slot.pos        += n;

	/* Seal all completed 16-token blocks for immediate in-VRAM CoW prefix sharing */
	commit_slot_kv_blocks(slot.id, slot.processed.data(), p, n,
			      slot.speculative_eligible && slot.id == 0u && !is_mtp);

	if (!slot.checkpoint_saved && slot.ckpt_target > 0u && slot.prompt_pos == slot.ckpt_target) {
		save_slot_checkpoint(slot, slot.ckpt_target, slot.speculative_eligible, slot.cur_mtp_h_offset);
		slot.checkpoint_saved = true;
	}

	if (!is_last_chunk)
		return 0;

	/* Prompt finished: record prefill_ms, sample first token, enter Decoding or finish */
	slot.stats.prefill_ms = elapsed_ms(slot.prefill_t0, SteadyClock::now());
	slot.prefill_timing   = false;
	if (eng_.opts_.dump_logits)
		slot.stats.last_logits.assign(batch_logits_.begin(), batch_logits_.begin() + V);

	if (slot.item.req.max_tokens == 0u) {
		save_slot_checkpoint(slot, slot.pos, slot.speculative_eligible, slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	const int32_t first_tok = sample_token(batch_logits_.data(), V, slot.eff_opts, slot.rng);
	emit_token(slot, first_tok);
	slot.cur_tok = first_tok;

	if (should_stop_slot(slot, first_tok, /*check_context=*/true)) {
		if (is_req_cancelled(slot.item.req))
			slot.stats.cancelled = true;
		else if (!slot.stats.stopped_by_sequence)
			save_slot_checkpoint(slot, slot.pos, slot.speculative_eligible, slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
		return 0;
	}

	if (slot.speculative_eligible && slot.id == 0u && eng_.opts_.mode == ExecMode::Speculative)
		arm_solo_spec_slot0(slot);

	slot.state         = SlotState::Decoding;
	slot.decode_t0     = SteadyClock::now();
	slot.decode_timing = true;
	update_status_gauges();
	return 0;
}

int ContinuousBatcher::commit_speculative_round_state(SlotCtx &slot,
						      const std::vector<int32_t> &verify_tokens,
						      uint32_t K,
						      uint32_t commit_idx,
						      std::string *err)
{
	const bool is_mtp            = (eng_.opts_.draft_mode == DraftMode::Mtp);
	const bool target_has_rec    = has_recurrent_state(eng_.cfg_);
	const bool draft_has_rec     = !is_mtp && has_recurrent_state(eng_.draft_cfg_);
	const uint32_t accepted_len  = commit_idx + 1u;
	const size_t elem_bytes      = eng_.opts_.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t h_row_bytes     = static_cast<size_t>(eng_.cfg_.residual_dim()) * elem_bytes;
	int rc = 0;

	if (is_mtp) {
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
		slot.cur_mtp_h_offset = static_cast<size_t>(commit_idx) * h_row_bytes;
		slot.mtp_has_prev_h   = true;

		/*
		 * Refresh MTP KV slots [slot.pos .. slot.pos + commit_idx - 1] with
		 * verified trunk hidden states (fixes n_accepted == K hole and chained drift).
		 */
		if (commit_idx > 0u) {
			rc = eng_.secondary_->bind_thread();
			if (rc == 0) {
				rc = eng_.secondary_->run_mtp_step(
					verify_tokens.data() + 1u, slot.pos, commit_idx,
					eng_.shared_, 0u, eng_.opts_.wire_f32, nullptr);
			}
			if (rc == 0)
				rc = eng_.secondary_->sync();
			if (rc != 0) {
				set_err(err, "speculative MTP KV refresh failed (" + std::to_string(rc) + ")");
				return rc;
			}
		}
	}

	rc = eng_.primary_->bind_thread();
	if (rc == 0) {
		if (slot.target_zero_replay) {
			rc = eng_.primary_->commit_recurrent_slot(commit_idx);
		} else if (commit_idx < K && target_has_rec) {
			rc = eng_.primary_->rollback_recurrent_state();
			if (rc == 0 && eng_.cfg_.has_ple())
				rc = eng_.primary_->set_ple_tokens(verify_tokens.data(), slot.pos, accepted_len);
			if (rc == 0)
				rc = eng_.primary_->embed_tokens(verify_tokens.data(), accepted_len);
			if (rc == 0)
				rc = eng_.primary_->run_layer_range(0u, eng_.cfg_.n_layers, slot.pos, accepted_len);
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
			} else if (accepted_len < K && draft_has_rec) {
				rc = eng_.secondary_->rollback_recurrent_state();
				if (rc == 0 && eng_.draft_cfg_.has_ple())
					rc = eng_.secondary_->set_ple_tokens(verify_tokens.data(), slot.pos, accepted_len);
				if (rc == 0)
					rc = eng_.secondary_->embed_tokens(verify_tokens.data(), accepted_len);
				if (rc == 0)
					rc = eng_.secondary_->run_layer_range(0u, eng_.draft_cfg_.n_layers, slot.pos, accepted_len);
				if (rc == 0)
					rc = eng_.secondary_->sync();
			}
		}
		if (rc != 0) {
			set_err(err, "speculative draft state sync failed");
			return rc;
		}
	}
	return 0;
}

int ContinuousBatcher::run_speculative_round_slot0(SlotCtx &slot, std::string *err)
{
	const bool is_mtp = (eng_.opts_.draft_mode == DraftMode::Mtp);
	const uint32_t V = eng_.cfg_.vocab_size;
	const uint32_t max_tokens = slot.item.req.max_tokens;
	const uint32_t remaining  = max_tokens - slot.stats.generated_tokens;
	const uint32_t eff_ctx_len = eng_.effective_kv_seq_limit();
	if (slot.pos >= eff_ctx_len) {
		disable_spec_history_mode(slot);
		finish_slot(slot.id, 0, "");
		return 0;
	}
	const uint32_t ctx_left   = eff_ctx_len - slot.pos;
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

	int rc = 0;
	if (!slot.target_zero_replay && has_recurrent_state(eng_.cfg_)) {
		rc = eng_.primary_->bind_thread();
		if (rc == 0)
			rc = eng_.primary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative target snapshot_recurrent_state failed");
			return rc;
		}
	}
	if (!is_mtp && !slot.draft_zero_replay && has_recurrent_state(eng_.draft_cfg_)) {
		rc = eng_.secondary_->bind_thread();
		if (rc == 0)
			rc = eng_.secondary_->snapshot_recurrent_state();
		if (rc != 0) {
			set_err(err, "speculative draft snapshot_recurrent_state failed");
			return rc;
		}
	}

	const bool stochastic = is_stochastic_temperature(slot.eff_opts.temperature);
	draft_logits_.resize(V);
	verify_tokens_.resize(K + 1u);
	verify_tokens_[0] = slot.cur_tok;
	if (stochastic)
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
					      stochastic ? &draft_probs_[i] : nullptr);
		verify_tokens_[i + 1u] = next_d;
		d_in = next_d;
	}

	verify_logits_.resize(static_cast<size_t>(K + 1u) * V);
	rc = eng_.primary_->bind_thread();
	if (rc == 0 && eng_.cfg_.has_ple())
		rc = eng_.primary_->set_ple_tokens(verify_tokens_.data(), slot.pos, K + 1u);
	if (rc == 0)
		rc = eng_.primary_->embed_tokens(verify_tokens_.data(), K + 1u);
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
	verify_speculative_drafts(verify_logits_.data(), V, verify_tokens_.data(), K,
				  slot.eff_opts, stochastic, draft_probs_, slot.rng,
				  target_p_, residual_p_, n_accepted, bonus_tok);

	slot.stats.spec_rounds++;
	slot.stats.spec_drafted  += K;
	slot.stats.spec_accepted += n_accepted;

	bool done = false;
	uint32_t last_logit_idx = n_accepted;

	for (uint32_t i = 0u; i < n_accepted; i++) {
		const int32_t tok = verify_tokens_[i + 1u];
		last_logit_idx = i;
		emit_token(slot, tok);
		if (should_stop_slot(slot, tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			done = true;
			break;
		}
	}

	if (!done && slot.stats.generated_tokens < max_tokens) {
		last_logit_idx = n_accepted;
		emit_token(slot, bonus_tok);
		if (should_stop_slot(slot, bonus_tok, /*check_context=*/false)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			done = true;
		}
	}

	if (eng_.opts_.dump_logits) {
		const float *src = verify_logits_.data() + static_cast<size_t>(last_logit_idx) * V;
		slot.stats.last_logits.assign(src, src + V);
	}

	const uint32_t commit_idx = done ? last_logit_idx : n_accepted;
	const uint32_t accepted_prefix_len = commit_idx + 1u;

	bool state_committed = false;
	if (!done || (!slot.stats.cancelled && !slot.stats.stopped_by_sequence &&
		      eng_.prefix_cache_ && eng_.prefix_cache_->enabled())) {
		rc = commit_speculative_round_state(slot, verify_tokens_, K, commit_idx, err);
		if (rc != 0)
			return rc;
		state_committed = true;
	}

	const uint32_t prev_pos = slot.pos;
	for (uint32_t j = 0u; j < accepted_prefix_len; j++)
		slot.processed.push_back(verify_tokens_[j]);
	slot.pos += accepted_prefix_len;
	slot.cur_tok = bonus_tok;

	/*
	 * Seal full 16-token KV blocks ONLY after acceptance for [prev_pos, prev_pos + accepted],
	 * and trim any trailing unhashed blocks allocated for rejected draft tokens.
	 */
	if (!slot.stats.cancelled) {
		const uint32_t keep_blks = KvBlockPool::blocks_for_tokens(slot.pos);
		if (commit_idx < K && eng_.primary_->bind_thread() == 0)
			eng_.primary_->truncate_slot_kv_blocks(0u, keep_blks);
		if (!is_mtp && state_committed && commit_idx < K && eng_.secondary_ &&
		    eng_.secondary_->bind_thread() == 0)
			eng_.secondary_->truncate_slot_kv_blocks(0u, keep_blks);
		commit_slot_kv_blocks(0u, slot.processed.data(), prev_pos, accepted_prefix_len,
				      !is_mtp && state_committed);
	}

	if (done || slot.pos >= eff_ctx_len) {
		disable_spec_history_mode(slot);
		if (!slot.stats.cancelled && !slot.stats.stopped_by_sequence &&
		    slot.pos < eng_.opts_.context_len)
			save_slot_checkpoint(slot, slot.pos, true, slot.cur_mtp_h_offset);
		finish_slot(slot.id, 0, "");
	}
	return 0;
}

int ContinuousBatcher::run_decode_batch(const std::vector<uint32_t> &dec_slots_in, std::string *err)
{
	std::vector<uint32_t> dec_slots = dec_slots_in;
	BatchItem items[kMaxBatchSlots];
	int32_t   toks[kMaxBatchSlots];
	uint32_t  B = 0u;

	/* Atomically reserve KV blocks across primary (+ secondary in LayerSplit), preempting on -ENOSPC */
	for (;;) {
		dec_slots.erase(
			std::remove_if(dec_slots.begin(), dec_slots.end(),
				       [&](uint32_t sid) { return slots_[sid]->state != SlotState::Decoding; }),
			dec_slots.end());
		B = static_cast<uint32_t>(dec_slots.size());
		if (B == 0u)
			return 0;
		for (uint32_t i = 0u; i < B; i++) {
			const auto &slot = *slots_[dec_slots[i]];
			items[i] = BatchItem{slot.id, slot.pos};
			toks[i]  = slot.cur_tok;
		}
		bool preempted_any = false;
		int rrc = reserve_or_preempt(items, B, preempted_any, err);
		if (rrc != 0)
			return rrc;
		if (!preempted_any)
			break;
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
			rc = run_expert_split_layers(items, 0u, 0u, B, dec_slots, err);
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
		if (err && err->empty())
			set_err(err, "batcher decode step failed (" + std::to_string(rc) + ")");
		return rc;
	}

	for (uint32_t i = 0u; i < B; i++) {
		const uint32_t sid = dec_slots[i];
		auto &slot = *slots_[sid];
		const uint32_t prev_pos = slot.pos;
		slot.processed.push_back(slot.cur_tok);
		slot.pos++;
		if ((slot.pos & (kKvBlockSize - 1u)) == 0u)
			commit_slot_kv_blocks(sid, slot.processed.data(), prev_pos, 1u);

		const float *row = batch_logits_.data() + static_cast<size_t>(i) * V;
		if (eng_.opts_.dump_logits)
			slot.stats.last_logits.assign(row, row + V);

		const int32_t next_tok = sample_token(row, V, slot.eff_opts, slot.rng);
		emit_token(slot, next_tok);
		slot.cur_tok = next_tok;

		if (should_stop_slot(slot, next_tok, /*check_context=*/true)) {
			if (is_req_cancelled(slot.item.req))
				slot.stats.cancelled = true;
			else if (!slot.stats.stopped_by_sequence)
				save_slot_checkpoint(slot, slot.pos, false);
			finish_slot(sid, 0, "");
		}
	}

	return 0;
}

bool ContinuousBatcher::step_once(std::string *err, bool has_external_waiters)
{
	/* 1. Cancel sweep */
	sweep_cancelled();

	/* 2. Admit queued requests into free slots (triggers Option 2 switch if slot 0 was solo spec) */
	admit_pending(has_external_waiters);

	if (count_active_slots() == 0u) {
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	/* 3. Option 2 Hybrid Speculative Auto-Switch: solo eligible slot 0 decoding */
	if (is_solo_spec_ready(has_external_waiters, /*require_decoding=*/true)) {
		spec_mode_active_.store(true, std::memory_order_relaxed);
		std::string step_err;
		int rc = run_speculative_round_slot0(*slots_[0], &step_err);
		if (rc != 0) {
			set_err(err, step_err);
			finish_slot(0u, rc, step_err);
		}
		update_status_gauges(has_external_waiters);
		return has_work();
	}

	/*
	 * If slot 0 is Decoding & speculative_eligible here, a concurrent submit()
	 * or external waiter arrived after admit_pending() (or max_slots_ == 1 with
	 * a waiter). Transition slot 0 out of speculative mode before any batched
	 * target decode so recurrent_history_mode is cleanly disabled.
	 */
	if (slots_[0]->state == SlotState::Decoding && slots_[0]->speculative_eligible)
		transition_slot0_from_spec(*slots_[0]);

	/* 4. Chunked prefill (round-robin across slots): advance one prefilling slot by <= prefill_chunk */
	for (uint32_t offset = 0u; offset < max_slots_; offset++) {
		const uint32_t s = (prefill_rr_cursor_ + offset) % max_slots_;
		if (slots_[s]->state == SlotState::Prefilling) {
			prefill_rr_cursor_ = (s + 1u) % max_slots_;
			if (s == 0u && slots_[0]->speculative_eligible &&
			    !is_solo_spec_ready(has_external_waiters, /*require_decoding=*/false)) {
				transition_slot0_from_spec(*slots_[0]);
			}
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
		if (!is_solo_spec_ready(has_external_waiters, /*require_decoding=*/true)) {
			if (slots_[0]->state == SlotState::Decoding && slots_[0]->speculative_eligible)
				transition_slot0_from_spec(*slots_[0]);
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

	update_status_gauges(has_external_waiters);
	return has_work();
}

} /* namespace cinder */
