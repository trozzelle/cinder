/*
 * Cinder: runtime/scheduler/topology_layer_split_worker.cpp
 *
 * LayerSplitTopologyRunner worker lifecycle, configuration hooks, and
 * solo-speculation lookahead state management.
 */

#include "runtime/scheduler/internal/topology_internal.h"
#include "runtime/scheduler/scheduler_topology.h"

#include "backend/common/backend.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"

#include <macrdna/metal_ring.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "modalities/inkling2/inkling2_model.h"

namespace cinder
{

LayerSplitTopologyRunner::LayerSplitTopologyRunner(TopologyHost &host) : TopologyRunner(host)
{
	const EngineOptions &opts = host_.options();
	ls_pipe_stats_.enabled = (opts.mode == ExecMode::LayerSplit && opts.layer_split_pipeline &&
	                          !host_.config().is_inkling2() && host_.ring() != nullptr &&
	                          host_.shared_buf() != nullptr);
	publish_ls_pipe_stats();
}

LayerSplitTopologyRunner::~LayerSplitTopologyRunner()
{
	stop_ls_worker();
}

KvHolderSet LayerSplitTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(ExecMode::LayerSplit, host_.options().draft_mode, host_.primary(),
	                          host_.secondary());
}

ComputeBackend *LayerSplitTopologyRunner::head_backend_for_step(bool /*is_prefill*/) const
{
	const ModelConfig &cfg = host_.config();
	const auto &segs = host_.inkling2_segments();
	if (cfg.is_inkling2() && !segs.empty())
		return (segs.back().owner_gpu == 0u) ? host_.primary() : host_.secondary();
	return host_.secondary();
}

Slot0EvalTarget
LayerSplitTopologyRunner::resolve_slot0_eval_target(bool /*use_decode_backend*/) const
{
	ComputeBackend *const sec = host_.secondary();
	const bool dual_kv = (sec != nullptr && sec != host_.primary());
	return Slot0EvalTarget{host_.primary(), dual_kv ? sec : nullptr, dual_kv};
}

void LayerSplitTopologyRunner::lora_targets(bool /*is_eval_utility*/, bool /*use_decode_backend*/,
                                            bool &include_primary, bool &include_secondary) const
{
	include_primary = true;
	include_secondary = true;
}

void LayerSplitTopologyRunner::publish_ls_pipe_stats()
{
	host_.publish_ls_pipe_stats(ls_pipe_stats_);
}

void LayerSplitTopologyRunner::ensure_ls_worker()
{
	if (ls_started_ || !host_.primary())
		return;
	ls_stop_ = false;
	ls_req_gen_ = 0u;
	ls_done_gen_ = 0u;
	ls_thread_ = std::thread([this]() {
		uint64_t seen = 0u;
		for (;;) {
			{
				std::unique_lock<std::mutex> lk(ls_mu_);
				ls_cv_req_.wait(lk,
				                [&]() { return ls_stop_ || ls_req_gen_ != seen; });
				if (ls_stop_)
					return;
				seen = ls_req_gen_;
			}
			ls_worker_run_job();
			{
				std::lock_guard<std::mutex> lk(ls_mu_);
				ls_done_gen_ = seen;
			}
			ls_cv_done_.notify_all();
		}
	});
	ls_started_ = true;
}

void LayerSplitTopologyRunner::stop_ls_worker()
{
	if (!ls_started_)
		return;
	ls_job_.cancel.store(true, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(ls_mu_);
		ls_stop_ = true;
	}
	ls_cv_req_.notify_all();
	if (ls_thread_.joinable())
		ls_thread_.join();
	ls_started_ = false;
}

void LayerSplitTopologyRunner::ls_worker_run_job()
{
	ComputeBackend *pri = host_.primary();
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	const uint32_t n = static_cast<uint32_t>(ls_job_.items.size());
	const size_t elem_bytes = opts.wire_f32 ? sizeof(float) : sizeof(uint16_t);
	const size_t payload = static_cast<size_t>(n) * cfg.residual_dim() * elem_bytes;
	const uint32_t dir = (pri->kind() == BackendKind::Metal) ? MACRDNA_METAL_DIR_METAL_TO_R9700
	                                                         : MACRDNA_METAL_DIR_R9700_TO_METAL;

	ls_job_.rc = 0;
	ls_job_.snapshot_taken = false;
	ls_job_.handoff_us = 0.0;
	ls_job_.handoff_count = 0u;

	int rc = pri->bind_thread();
	if (rc == 0 && ls_job_.snapshot_recurrent_first) {
		rc = pri->snapshot_recurrent_state();
		if (rc == 0)
			ls_job_.snapshot_taken = true;
	}
	if (rc == 0 && cfg.needs_ple_tokens())
		rc = pri->set_ple_tokens_batched(ls_job_.items.data(), ls_job_.toks.data(), n);
	if (rc == 0)
		rc = pri->embed_tokens(ls_job_.toks.data(), n);
	if (rc == 0)
		rc = pri->run_layer_range_batched(0u, host_.resolved_split_layer(),
		                                  ls_job_.items.data(), n);
	if (rc == 0)
		rc = pri->sync();
	if (rc != 0) {
		ls_job_.rc = rc;
		return;
	}

	const auto th0 = topology_internal::SteadyClock::now();
	macrdna_metal_ring_slot wslot{};
	rc = topology_internal::ring_acquire_write_cancelable(host_.ring(), ls_job_.cancel, &wslot);
	if (rc == 0 && payload > wslot.capacity)
		rc = -EINVAL;
	if (rc == 0)
		rc = pri->write_hidden_to_shared(host_.shared_buf(), wslot.byte_offset, n,
		                                 opts.wire_f32);
	if (rc == 0)
		rc = pri->sync();
	if (rc == 0)
		rc = macrdna_metal_ring_publish(host_.ring(), wslot.slot_index, payload, dir,
		                                ls_job_.seq_tag);
	const auto th1 = topology_internal::SteadyClock::now();

	ls_job_.rc = rc;
	if (rc == 0) {
		ls_job_.handoff_us = topology_internal::elapsed_us(th0, th1);
		ls_job_.handoff_count = 1u;
	}
}

void LayerSplitTopologyRunner::dispatch_ls_primary(const BatchItem *items, const int32_t *toks,
                                                   uint32_t n_tokens, uint32_t seq_tag,
                                                   bool snapshot_recurrent_first)
{
	ensure_ls_worker();
	ls_job_.items.assign(items, items + n_tokens);
	ls_job_.toks.assign(toks, toks + n_tokens);
	ls_job_.seq_tag = seq_tag;
	ls_job_.snapshot_recurrent_first = snapshot_recurrent_first;
	ls_job_.snapshot_taken = false;
	ls_job_.cancel.store(false, std::memory_order_release);
	ls_job_.rc = 0;
	ls_job_.handoff_us = 0.0;
	ls_job_.handoff_count = 0u;
	{
		std::lock_guard<std::mutex> lk(ls_mu_);
		ls_req_gen_++;
	}
	ls_cv_req_.notify_one();
}

int LayerSplitTopologyRunner::wait_ls_worker()
{
	if (!ls_started_)
		return 0;
	std::unique_lock<std::mutex> lk(ls_mu_);
	ls_cv_done_.wait(lk, [&]() { return ls_done_gen_ == ls_req_gen_; });
	return ls_job_.rc;
}

bool LayerSplitTopologyRunner::can_layer_split_microbatch(uint32_t b, bool any_dec_scope) const
{
	const EngineOptions &opts = host_.options();
	return opts.layer_split_pipeline && b >= 2u && !host_.config().is_inkling2() &&
	       !any_dec_scope && !opts.dump_logits && host_.ring() != nullptr &&
	       host_.shared_buf() != nullptr;
}

bool LayerSplitTopologyRunner::layer_split_solo_spec_arch_ok(uint32_t slot_id,
                                                             bool &primary_has_rec_or_ple) const
{
	primary_has_rec_or_ple = false;
	const EngineOptions &opts = host_.options();
	const ModelConfig &cfg = host_.config();
	if (!opts.layer_split_pipeline || cfg.is_inkling2() || cfg.has_kv_sharing() ||
	    !host_.ring() || !host_.shared_buf())
		return false;

	const uint32_t split = std::min(host_.resolved_split_layer(), cfg.n_layers);
	for (uint32_t l = 0u; l < split; ++l) {
		if (cfg.is_swa_layer(l))
			return false;
		const LayerKind k = cfg.layer_kind(l);
		if (k == LayerKind::DsaMla)
			return false;
		if (topology_internal::layer_kind_is_recurrent_topo(k))
			primary_has_rec_or_ple = true;
	}
	if (cfg.has_ple())
		primary_has_rec_or_ple = true;
	if (primary_has_rec_or_ple && slot_id != 0u)
		return false;
	return true;
}

int LayerSplitTopologyRunner::settle_solo_spec_rollback(uint32_t slot_id, uint32_t keep_blocks,
                                                        bool has_rec_snap, bool drain_ring,
                                                        bool reset_ring, std::string *err)
{
	macrdna_metal_ring_t *ring = host_.ring();
	if (ring) {
		if (drain_ring) {
			macrdna_metal_ring_slot rslot{};
			if (macrdna_metal_ring_acquire_read(ring, 0ULL, &rslot) == 0)
				(void)macrdna_metal_ring_release_read(ring, rslot.slot_index);
			else
				(void)macrdna_metal_ring_reset(ring);
		} else if (reset_ring) {
			(void)macrdna_metal_ring_reset(ring);
		}
	}
	int rb_rc = 0;
	if (ComputeBackend *pri = host_.primary()) {
		const int brc = pri->bind_thread();
		if (brc != 0) {
			rb_rc = brc;
		} else {
			if (reset_ring)
				(void)pri->sync();
			pri->truncate_slot_kv_blocks(slot_id, keep_blocks);
			if (has_rec_snap)
				rb_rc = pri->rollback_recurrent_state();
		}
	}
	ls_pipe_stats_.solo_rollbacks++;
	if (rb_rc != 0) {
		topology_internal::set_err(
			err, "layer-split solo lookahead recurrent rollback failed (" +
				     std::to_string(rb_rc) + ")");
	}
	return rb_rc;
}

int LayerSplitTopologyRunner::discard_lookahead(std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	(void)wait_ls_worker();
	const uint32_t sid = solo_spec_.slot_id;
	const uint32_t keep_blks = solo_spec_.prev_kv_blocks;
	const bool has_snap = solo_spec_.has_rec_snap;
	solo_spec_.buffered = false;
	solo_spec_.has_rec_snap = false;
	solo_spec_.draft_tok = -1;
	const int rb_rc = settle_solo_spec_rollback(sid, keep_blks, has_snap,
	                                            /*drain_ring=*/true, /*reset_ring=*/false, err);
	publish_ls_pipe_stats();
	return rb_rc;
}

int LayerSplitTopologyRunner::discard_lookahead_or_abort_owner(const uint32_t *caller_slots,
                                                               size_t n_caller_slots,
                                                               std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	const uint32_t spec_sid = solo_spec_.slot_id;
	const int rb_rc = discard_lookahead(err);
	if (rb_rc != 0) {
		bool caller_owns = false;
		for (size_t i = 0u; i < n_caller_slots; ++i) {
			if (caller_slots[i] == spec_sid) {
				caller_owns = true;
				break;
			}
		}
		if (!caller_owns) {
			host_.abort_slot_from_topology(
				spec_sid, rb_rc,
				(err && !err->empty())
					? *err
					: "layer-split solo lookahead recurrent rollback failed");
		}
	}
	return rb_rc;
}

void LayerSplitTopologyRunner::on_slot_reset(uint32_t slot_id)
{
	if (solo_spec_.slot_id == slot_id) {
		solo_spec_.miss_streak = 0u;
		solo_spec_.cooldown_steps = 0u;
	}
}

int LayerSplitTopologyRunner::discard_lookahead_for_finish(uint32_t slot_id, std::string *err)
{
	int rb_rc = 0;
	if (solo_spec_.buffered && solo_spec_.slot_id == slot_id) {
		rb_rc = discard_lookahead(err);
		if (rb_rc != 0) {
			host_.sync_backends();
			if (host_.ring())
				(void)macrdna_metal_ring_reset(host_.ring());
		}
	}
	on_slot_reset(slot_id);
	return rb_rc;
}

bool LayerSplitTopologyRunner::discard_lookahead_for_checkpoint(uint32_t slot_id)
{
	const uint32_t spec_sid = solo_spec_.slot_id;
	if (discard_lookahead() == 0)
		return true;
	host_.sync_backends();
	if (host_.ring())
		(void)macrdna_metal_ring_reset(host_.ring());
	if (ComputeBackend *pri = host_.primary(); pri && pri->bind_thread() == 0) {
		pri->reset_slot(spec_sid);
		if (slot_id != spec_sid)
			pri->reset_slot(slot_id);
	}
	if (ComputeBackend *sec = host_.secondary(); sec && sec->bind_thread() == 0) {
		sec->reset_slot(spec_sid);
		if (slot_id != spec_sid)
			sec->reset_slot(slot_id);
	}
	return false;
}

int LayerSplitTopologyRunner::prepare_decode_step(const std::vector<uint32_t> &dec_slots,
                                                  const BatchItem *items, const int32_t *tokens,
                                                  std::string *err)
{
	if (!solo_spec_.buffered)
		return 0;
	uint64_t task_id = 0u;
	uint64_t lora_sig = 0u;
	uint32_t rem = 0u;
	bool exact_hit = false;
	if (dec_slots.size() == 1u && dec_slots[0] == solo_spec_.slot_id &&
	    host_.query_slot_lookahead_info(dec_slots[0], task_id, lora_sig, rem)) {
		exact_hit = (items[0].pos == solo_spec_.draft_pos &&
		             tokens[0] == solo_spec_.draft_tok && lora_sig == solo_spec_.lora_sig);
	}
	if (!exact_hit)
		return discard_lookahead_or_abort_owner(dec_slots.data(), dec_slots.size(), err);
	return 0;
}

int LayerSplitTopologyRunner::settle_lookahead_after_decode(uint32_t slot_id, int32_t next_tok,
                                                            bool will_stop, std::string *err)
{
	if (!solo_spec_.buffered || solo_spec_.slot_id != slot_id)
		return 0;
	if (!will_stop && next_tok == solo_spec_.draft_tok) {
		solo_spec_.miss_streak = 0u;
		ls_pipe_stats_.solo_hits++;
		publish_ls_pipe_stats();
		return 0;
	}
	const int rb_rc = discard_lookahead(err);
	if (rb_rc != 0)
		return rb_rc;
	if (!will_stop) {
		ls_pipe_stats_.solo_misses++;
		solo_spec_.miss_streak++;
		if (solo_spec_.miss_streak >= 2u) {
			const uint32_t shift = std::min<uint32_t>(3u, solo_spec_.miss_streak - 1u);
			solo_spec_.cooldown_steps = std::min<uint32_t>(8u, 1u << shift);
		}
		publish_ls_pipe_stats();
	}
	return 0;
}

void LayerSplitTopologyRunner::shutdown_workers_and_rings()
{
	if (discard_lookahead() != 0) {
		host_.sync_backends();
		if (host_.ring())
			(void)macrdna_metal_ring_reset(host_.ring());
		if (ComputeBackend *pri = host_.primary(); pri && pri->bind_thread() == 0)
			pri->reset_state();
		if (ComputeBackend *sec = host_.secondary(); sec && sec->bind_thread() == 0)
			sec->reset_state();
	}
	ls_job_.cancel.store(true, std::memory_order_release);
	stop_ls_worker();
}

} /* namespace cinder */
