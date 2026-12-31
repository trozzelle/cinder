#include "runtime/scheduler/internal/scheduler_impl.h"
#include "backend/hip/hip_runtime.h"
#include "backend/metal/metal_runtime.h"
#include "runtime/cache/prefix_cache.h"
#include "runtime/cache/prefix_disk_store.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cinder {
using namespace scheduler_internal;

int DualGpuEngine::ExecState::apply_backend_loras(ComputeBackend *be,
                                                  const std::vector<ActiveLoraBinding> &bindings)
{
	if (!be)
		return 0;
	const uint64_t gen = eng_.lora_generation_.load(std::memory_order_acquire);
	if (gen != applied_lora_gen_) {
		primary_lora_valid_ = false;
		secondary_lora_valid_ = false;
		applied_lora_gen_ = gen;
	}
	bool *valid = nullptr;
	std::vector<ActiveLoraBinding> *cache = nullptr;
	if (be == eng_.primary_.get()) {
		valid = &primary_lora_valid_;
		cache = &applied_primary_loras_;
	} else if (be == eng_.secondary_.get()) {
		valid = &secondary_lora_valid_;
		cache = &applied_secondary_loras_;
	}
	if (valid && *valid && lora_bindings_equal(*cache, bindings))
		return 0;
	LoraCapability *lora = be->lora_capability();
	if (!lora) {
		if (!bindings.empty())
			return -ENOTSUP;
		if (valid && cache) {
			*cache = bindings;
			*valid = true;
		}
		return 0;
	}
	int rc = be->bind_thread();
	if (rc == 0)
		rc = lora->set_active_loras(bindings.empty() ? nullptr : bindings.data(),
		                            bindings.size());
	if (rc == 0 && valid && cache) {
		*cache = bindings;
		*valid = true;
	}
	return rc;
}

int DualGpuEngine::ExecState::apply_loras_for_step(const std::vector<ActiveLoraBinding> &bindings,
                                                   bool include_primary, bool include_secondary,
                                                   std::string *err)
{
	if (include_primary && eng_.primary_) {
		int rc = apply_backend_loras(eng_.primary_.get(), bindings);
		if (rc != 0) {
			set_err(err, "primary backend set_active_loras failed");
			return rc;
		}
	}
	if (include_secondary && eng_.secondary_ && eng_.opts_.mode != ExecMode::Speculative) {
		int rc = apply_backend_loras(eng_.secondary_.get(), bindings);
		if (rc != 0) {
			set_err(err, "secondary backend set_active_loras failed");
			return rc;
		}
	}
	return 0;
}

DualGpuEngine::ExecState::ExecState(DualGpuEngine &engine, uint32_t max_slots)
	: eng_(engine),
	  max_slots_(std::clamp(max_slots, 1u, kMaxBatchSlots))
{
	slots_.reserve(max_slots_);
	slot_statuses_.resize(max_slots_);
	retained_snapshots_.resize(max_slots_);
	slot_installing_.assign(max_slots_, false);
	const uint32_t eff_ctx = eng_.effective_kv_seq_limit();
	for (uint32_t s = 0u; s < max_slots_; s++) {
		auto ctx = std::make_unique<SlotCtx>();
		ctx->id = s;
		slots_.push_back(std::move(ctx));
		slot_statuses_[s].id    = s;
		slot_statuses_[s].n_ctx = eff_ctx;
	}
	topology_ = create_topology_runner(eng_.opts_.mode, *this);
}

DualGpuEngine::ExecState::~ExecState()
{
	cancel_all();
	if (topology_)
		topology_->shutdown_workers_and_rings();
	sweep_cancelled();
	topology_.reset();
}

void DualGpuEngine::ExecState::prepare_backend_swap()
{
	if (topology_)
		topology_->shutdown_workers_and_rings();
}

void DualGpuEngine::ExecState::finish_backend_swap()
{
	topology_ = create_topology_runner(eng_.opts_.mode, *this);
	primary_lora_valid_ = false;
	secondary_lora_valid_ = false;
	applied_primary_loras_.clear();
	applied_secondary_loras_.clear();
}

void DualGpuEngine::ExecState::add_slot_handoff_stats(uint32_t slot_id, double us, uint64_t count)
{
	if (slot_id < slots_.size()) {
		slots_[slot_id]->resumable.stats.handoff_total_us += us;
		slots_[slot_id]->resumable.stats.handoff_count += count;
	}
}

void DualGpuEngine::ExecState::add_slot_expert_split_stats(uint32_t slot_id, bool active)
{
	if (slot_id < slots_.size()) {
		if (active)
			slots_[slot_id]->resumable.stats.expert_split_active_layers++;
		else
			slots_[slot_id]->resumable.stats.expert_split_skip_layers++;
	}
}

void DualGpuEngine::ExecState::abort_slot_from_topology(uint32_t slot_id, int rc,
                                                        const std::string &err_msg)
{
	if (slot_id < max_slots_ && slots_[slot_id]->state != SlotState::Empty)
		finish_slot(slot_id, rc, err_msg);
}

bool DualGpuEngine::ExecState::query_slot_lookahead_info(uint32_t slot_id, uint64_t &out_task_id,
                                                         uint64_t &out_lora_sig,
                                                         uint32_t &out_remaining_tokens) const
{
	if (slot_id >= slots_.size() || slots_[slot_id]->state == SlotState::Empty)
		return false;
	const auto &slot = *slots_[slot_id];
	out_task_id = slot.resumable.id_task;
	out_lora_sig = slot.resumable.item.lora_sig;
	out_remaining_tokens =
		(slot.resumable.item.req.max_tokens > slot.resumable.stats.generated_tokens)
			? (slot.resumable.item.req.max_tokens -
	                   slot.resumable.stats.generated_tokens)
			: 0u;
	return true;
}

bool DualGpuEngine::ExecState::propose_solo_lookahead_token(uint32_t slot_id,
                                                            uint32_t /*vocab_size*/,
                                                            int32_t &out_tok)
{
	if (slot_id >= slots_.size() || slots_[slot_id]->state == SlotState::Empty)
		return false;
	auto &slot = *slots_[slot_id];
	if (slot.resumable.pred_cursor.active()) {
		const size_t n_pr = slot.resumable.pred_cursor.propose(1u, hybrid_drafts_);
		if (n_pr >= 1u) {
			out_tok = hybrid_drafts_[0];
			return true;
		}
	}
	int32_t ng = -1;
	if (slot.resumable.copy_matcher.propose_continuation(eng_.opts_.ngram_min_match, &ng, 1u) >=
	    1u) {
		out_tok = ng;
		return true;
	}
	return false;
}

bool DualGpuEngine::ExecState::slot_req_cancelled(uint32_t slot_id) const
{
	if (slot_id >= slots_.size())
		return false;
	return is_req_cancelled(slots_[slot_id]->resumable.item.req);
}

int DualGpuEngine::ExecState::submit(BatchSubmitItem item)
{
	if (!eng_.primary_)
		return -EINVAL;
	std::lock_guard<std::mutex> lk(queue_mu_);
	pending_.push_back(std::move(item));
	pending_slots_.fetch_add(1u, std::memory_order_relaxed);
	return 0;
}

void DualGpuEngine::ExecState::cancel_all()
{
	cancel_all_flag_.store(true, std::memory_order_release);
}

BatchRuntimeStatus DualGpuEngine::ExecState::status() const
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

bool DualGpuEngine::ExecState::pending_empty() const
{
	std::lock_guard<std::mutex> lk(queue_mu_);
	return pending_.empty();
}

uint32_t DualGpuEngine::ExecState::count_active_slots() const
{
	uint32_t n = 0u;
	for (const auto &s : slots_) {
		if (s->state != SlotState::Empty)
			n++;
	}
	return n;
}

uint32_t DualGpuEngine::ExecState::count_uncommitted_prefill_blocks() const
{
	uint64_t reserved = 0u;
	for (const auto &s : slots_) {
		if (s->state != SlotState::Prefilling)
			continue;
		const uint32_t prompt_blks = KvBlockPool::blocks_for_tokens(
			static_cast<uint32_t>(s->resumable.item.req.prompt_ids.size()));
		const uint32_t done_blks = KvBlockPool::blocks_for_tokens(s->resumable.prompt_pos);
		if (prompt_blks > done_blks)
			reserved += static_cast<uint64_t>(prompt_blks - done_blks);
	}
	return static_cast<uint32_t>(std::min<uint64_t>(reserved, 0xFFFFFFFFull));
}

namespace
{

uint32_t min_total_kv_blocks_in(const KvHolderSet &kvh)
{
	uint32_t min_tot = 0u;
	for (uint32_t i = 0u; i < kvh.count; ++i) {
		if (!kvh.holders[i])
			continue;
		const KvPoolStats st = kvh.holders[i]->kv_pool_stats();
		if (st.total_blocks > 0u)
			min_tot = (min_tot > 0u) ? std::min(min_tot, st.total_blocks)
			                         : st.total_blocks;
	}
	return min_tot;
}

uint32_t min_max_kv_blocks_in(const KvHolderSet &kvh)
{
	uint32_t min_cap = 0u;
	for (uint32_t i = 0u; i < kvh.count; ++i) {
		if (!kvh.holders[i])
			continue;
		const KvPoolStats st = kvh.holders[i]->kv_pool_stats();
		if (st.total_blocks > 0u) {
			const uint32_t cap = std::max(st.total_blocks, st.max_blocks);
			min_cap = (min_cap > 0u) ? std::min(min_cap, cap) : cap;
		}
	}
	return min_cap;
}

uint32_t min_avail_kv_blocks_in(const KvHolderSet &kvh)
{
	bool have = false;
	uint32_t min_av = 0u;
	for (uint32_t i = 0u; i < kvh.count; ++i) {
		if (!kvh.holders[i])
			continue;
		const KvPoolStats st = kvh.holders[i]->kv_pool_stats();
		if (st.total_blocks > 0u) {
			const uint32_t av = st.free_blocks + st.warm_blocks;
			min_av = have ? std::min(min_av, av) : av;
			have = true;
		}
	}
	return have ? min_av : 0u;
}

} /* namespace */

uint32_t DualGpuEngine::ExecState::min_total_kv_blocks() const
{
	return topology_ ? min_total_kv_blocks_in(topology_->kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_max_kv_blocks() const
{
	return topology_ ? min_max_kv_blocks_in(topology_->kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_avail_kv_blocks() const
{
	return topology_ ? min_avail_kv_blocks_in(topology_->kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_total_kv_blocks_for_batch() const
{
	return topology_ ? min_total_kv_blocks_in(topology_->kv_holders().batch_kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_max_kv_blocks_for_batch() const
{
	return topology_ ? min_max_kv_blocks_in(topology_->kv_holders().batch_kv_holders()) : 0u;
}

uint32_t DualGpuEngine::ExecState::min_avail_kv_blocks_for_batch() const
{
	return topology_ ? min_avail_kv_blocks_in(topology_->kv_holders().batch_kv_holders()) : 0u;
}

bool DualGpuEngine::ExecState::has_work() const
{
	if (count_active_slots() > 0u || is_pd_active() || !preempted_.empty())
		return true;
	return !pending_empty();
}

bool DualGpuEngine::ExecState::is_solo_spec_ready(bool has_external_waiters, bool require_decoding) const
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

bool DualGpuEngine::ExecState::is_slot_hybrid(bool solo_spec) const
{
	const bool is_mtp_spec = (solo_spec && eng_.opts_.draft_mode == DraftMode::Mtp);
	return has_recurrent_state(eng_.cfg_) || has_per_slot_indexer_layers(eng_.cfg_) ||
	       eng_.cfg_.has_any_swa() || is_mtp_spec ||
	       (solo_spec && eng_.opts_.draft_mode == DraftMode::External &&
	        (has_recurrent_state(eng_.draft_cfg_) ||
	         has_per_slot_indexer_layers(eng_.draft_cfg_) || eng_.draft_cfg_.has_any_swa()));
}

bool DualGpuEngine::ExecState::should_stop_slot(const SlotCtx &slot, int32_t tok_id, bool check_context) const
{
	return eng_.tok_.is_eos(tok_id) ||
	       slot.resumable.stats.generated_tokens >= slot.resumable.item.req.max_tokens ||
	       (check_context && slot.resumable.pos >= eng_.effective_kv_seq_limit()) ||
	       slot.resumable.stats.stopped_by_sequence ||
	       is_req_cancelled(slot.resumable.item.req);
}

void DualGpuEngine::ExecState::update_status_gauges(bool has_external_waiters)
{
	uint32_t act = 0u, dec = 0u, pf = 0u;
	for (const auto &s : slots_) {
		if (s->state == SlotState::Prefilling || s->state == SlotState::RemotePrefilling) {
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
	const bool solo_spec = is_solo_spec_ready(has_external_waiters, /*require_decoding=*/false);
	const bool multislot_spec = !solo_spec && dec > 0u && has_multislot_spec_active();
	spec_mode_active_.store(solo_spec || multislot_spec, std::memory_order_relaxed);
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		const uint32_t eff_ctx = eng_.effective_kv_seq_limit();
		for (uint32_t s = 0u; s < max_slots_; s++) {
			const auto &sl = *slots_[s];
			auto &st = slot_statuses_[s];
			st.id            = s;
			st.is_processing = (sl.state != SlotState::Empty);
			st.n_ctx         = eff_ctx;
			st.id_task = sl.resumable.id_task;
			st.n_past = sl.resumable.pos;
			st.n_decoded = sl.resumable.stats.generated_tokens;
			st.has_snapshot  = (retained_snapshots_[s] != nullptr);
			st.snapshot_tokens =
				retained_snapshots_[s]
					? static_cast<uint32_t>(retained_snapshots_[s]->tokens.size())
					: 0u;
		}
	}
	eng_.refresh_kv_pool_stats();
}

DualGpuEngine::DualGpuEngine() = default;

DualGpuEngine::~DualGpuEngine()
{
	shutdown();
}

void DualGpuEngine::init_exec_state()
{
	exec_ = std::make_unique<ExecState>(*this, effective_slots_);
}

void DualGpuEngine::destroy_exec_state()
{
	exec_.reset();
}

bool DualGpuEngine::exec_has_work() const
{
	return exec_ && exec_->has_work();
}

bool DualGpuEngine::exec_pd_active() const
{
	return exec_ && exec_->is_pd_active();
}

uint64_t DualGpuEngine::exec_preemptions_total() const
{
	return exec_ ? exec_->preemptions_total() : 0u;
}

int DualGpuEngine::submit_batch_request(BatchSubmitItem item)
{
	if (!exec_)
		return -ENOTSUP;
	if (cfg_.is_encoder_only())
		return -ENOTSUP;
	if (!item.req.images.empty() || !item.req.videos.empty() || !item.req.image_spans.empty()) {
		std::string verr;
		const int rc = prepare_vision_request(item, &verr);
		if (rc != 0) {
			if (!item.on_done)
				return rc;
			RunStats st;
			st.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
			item.on_done(rc, st, verr);
			return 0;
		}
	}
	if (!item.req.audios.empty() || !item.req.audio_spans.empty()) {
		std::string aerr;
		const int rc = prepare_audio_vlm_request(item, &aerr);
		if (rc != 0) {
			if (!item.on_done)
				return rc;
			RunStats st;
			st.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
			item.on_done(rc, st, aerr);
			return 0;
		}
	}
	{
		std::string lerr;
		const int lrc =
			resolve_request_loras(item.req, item.resolved_loras, item.lora_sig, &lerr);
		if (lrc != 0) {
			if (!item.on_done)
				return lrc;
			RunStats st;
			st.prompt_tokens = static_cast<uint32_t>(item.req.prompt_ids.size());
			item.on_done(lrc, st, lerr);
			return 0;
		}
		if (!item.req.prompt_cache_key.empty()) {
			const std::string tagged = "cinder-pck-v1:" + item.req.prompt_cache_key;
			const Digest16 d = sha256_prefix16(tagged.data(), tagged.size());
			uint64_t salt = 0u;
			std::memcpy(&salt, d.data(), sizeof(salt));
			if (salt == 0u)
				salt = 0x9E3779B97F4A7C15ULL;
			item.prompt_cache_salt = salt;
		}
		if (item.lora_sig != 0u || item.prompt_cache_salt != 0u) {
			if (item.req.prefix_key_ids.size() != item.req.prompt_ids.size())
				item.req.prefix_key_ids = item.req.prompt_ids;
			for (int32_t &k : item.req.prefix_key_ids)
				k = prefix_key_for_token(item.lora_sig, item.prompt_cache_salt, k);
		}
	}
	return exec_->submit(std::move(item));
}

bool DualGpuEngine::step_batch(std::string *err, bool has_external_waiters)
{
	if (!exec_)
		return false;
	return exec_->step_once(err, has_external_waiters);
}

void DualGpuEngine::cancel_all_batch_requests()
{
	if (exec_)
		exec_->cancel_all();
}

std::vector<BatchSlotStatus> DualGpuEngine::ExecState::list_slot_statuses() const
{
	std::lock_guard<std::mutex> lk(slot_meta_mu_);
	return slot_statuses_;
}

int DualGpuEngine::ExecState::get_slot_snapshot(uint32_t slot_id,
                                                std::shared_ptr<const PrefixCacheEntry> &out) const
{
	out.reset();
	std::lock_guard<std::mutex> lk(slot_meta_mu_);
	if (slot_id >= max_slots_)
		return -EINVAL;
	if (slot_statuses_[slot_id].is_processing || slot_installing_[slot_id])
		return -EBUSY;
	if (!retained_snapshots_[slot_id])
		return -ENOENT;
	out = retained_snapshots_[slot_id];
	return 0;
}

int DualGpuEngine::ExecState::install_slot_snapshot(uint32_t slot_id,
                                                    std::vector<int32_t> tokens,
                                                    StateSnapshot primary,
                                                    StateSnapshot secondary,
                                                    uint32_t &out_tokens)
{
	out_tokens = 0u;
	if (tokens.empty() || primary.empty())
		return -EINVAL;
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		if (slot_id >= max_slots_)
			return -EINVAL;
		if (slot_statuses_[slot_id].is_processing || slot_installing_[slot_id])
			return -EBUSY;
		slot_installing_[slot_id] = true;
	}
	struct InstallGuard {
		std::mutex &mu;
		std::vector<bool> &installing;
		uint32_t sid;
		bool active = true;
		~InstallGuard()
		{
			if (active) {
				std::lock_guard<std::mutex> lk(mu);
				installing[sid] = false;
			}
		}
	} guard{slot_meta_mu_, slot_installing_, slot_id};

	auto owned = std::make_shared<PrefixCacheEntry>();
	owned->tokens         = std::move(tokens);
	owned->primary_snap   = std::move(primary);
	owned->secondary_snap = std::move(secondary);
	std::shared_ptr<const PrefixCacheEntry> entry;
	if (eng_.prefix_cache_ && eng_.prefix_cache_->enabled()) {
		(void)eng_.prefix_cache_->insert(owned, &entry);
	}
	if (!entry)
		entry = std::move(owned);

	const uint32_t ntok = static_cast<uint32_t>(entry->tokens.size());
	{
		std::lock_guard<std::mutex> lk(slot_meta_mu_);
		retained_snapshots_[slot_id]            = std::move(entry);
		slot_statuses_[slot_id].has_snapshot    = true;
		slot_statuses_[slot_id].snapshot_tokens = ntok;
		slot_installing_[slot_id]               = false;
		guard.active                            = false;
	}
	out_tokens = ntok;
	return 0;
}

int DualGpuEngine::ExecState::erase_slot_snapshot(uint32_t slot_id, uint32_t &out_erased_tokens)
{
	out_erased_tokens = 0u;
	std::lock_guard<std::mutex> lk(slot_meta_mu_);
	if (slot_id >= max_slots_)
		return -EINVAL;
	if (slot_statuses_[slot_id].is_processing || slot_installing_[slot_id])
		return -EBUSY;
	if (retained_snapshots_[slot_id]) {
		out_erased_tokens = static_cast<uint32_t>(retained_snapshots_[slot_id]->tokens.size());
		retained_snapshots_[slot_id].reset();
	}
	slot_statuses_[slot_id].has_snapshot    = false;
	slot_statuses_[slot_id].snapshot_tokens = 0u;
	return 0;
}

BatchRuntimeStatus DualGpuEngine::batch_status() const
{
	if (!exec_) {
		BatchRuntimeStatus st{};
		st.max_slots = effective_slots_;
		return st;
	}
	return exec_->status();
}

std::vector<BatchSlotStatus> DualGpuEngine::list_slot_statuses() const
{
	if (!exec_)
		return {};
	return exec_->list_slot_statuses();
}

int DualGpuEngine::get_slot_snapshot(uint32_t slot_id,
                                     std::shared_ptr<const PrefixCacheEntry> &out) const
{
	if (!exec_)
		return -EINVAL;
	return exec_->get_slot_snapshot(slot_id, out);
}

int DualGpuEngine::install_slot_snapshot(uint32_t slot_id,
                                         std::vector<int32_t> tokens,
                                         StateSnapshot primary,
                                         StateSnapshot secondary,
                                         uint32_t &out_tokens)
{
	if (!exec_)
		return -EINVAL;
	return exec_->install_slot_snapshot(slot_id, std::move(tokens), std::move(primary),
	                                    std::move(secondary), out_tokens);
}

int DualGpuEngine::erase_slot_snapshot(uint32_t slot_id, uint32_t &out_erased_tokens)
{
	if (!exec_)
		return -EINVAL;
	return exec_->erase_slot_snapshot(slot_id, out_erased_tokens);
}
void DualGpuEngine::debug_set_force_verify_batched_enotsup(bool enable)
{
	if (exec_)
		exec_->set_force_verify_batched_enotsup(enable);
}

bool DualGpuEngine::debug_slot_hold_curve(uint32_t slot_id, SpecHoldCostCurve &out_curve,
                                          uint32_t *out_current_k) const
{
	if (!exec_)
		return false;
	return exec_->debug_slot_hold_curve(slot_id, out_curve, out_current_k);
}

bool DualGpuEngine::debug_kv_block_bounds(uint32_t &out_total, uint32_t &out_max,
                                          uint32_t &out_avail) const
{
	out_total = 0u;
	out_max = 0u;
	out_avail = 0u;
	if (!exec_)
		return false;
	out_total = exec_->min_total_kv_blocks();
	out_max = exec_->min_max_kv_blocks();
	out_avail = exec_->min_avail_kv_blocks();
	return true;
}

std::unique_ptr<ComputeBackend>
DualGpuEngine::debug_swap_primary_backend(std::unique_ptr<ComputeBackend> be)
{
	if (exec_has_work())
		return be;
	if (exec_)
		exec_->prepare_backend_swap();
	std::unique_ptr<ComputeBackend> prev = std::move(primary_);
	primary_ = std::move(be);
	rebuild_spec_drafter();
	if (exec_)
		exec_->finish_backend_swap();
	refresh_kv_pool_stats();
	return prev;
}

std::unique_ptr<ComputeBackend>
DualGpuEngine::debug_swap_secondary_backend(std::unique_ptr<ComputeBackend> be)
{
	if (exec_has_work())
		return be;
	if (exec_)
		exec_->prepare_backend_swap();
	std::unique_ptr<ComputeBackend> prev = std::move(secondary_);
	secondary_ = std::move(be);
	rebuild_spec_drafter();
	if (exec_)
		exec_->finish_backend_swap();
	refresh_kv_pool_stats();
	return prev;
}

} /* namespace cinder */
