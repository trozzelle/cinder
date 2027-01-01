/*
 * Cinder: runtime/scheduler/topology_disagg_worker.cpp
 *
 * DisaggTopologyRunner lifecycle, KV/LoRA configuration, and primary
 * prefill worker thread execution (PrefillDecode / PrefillAccel).
 */

#include "runtime/scheduler/internal/topology_internal.h"
#include "runtime/scheduler/scheduler_topology.h"

#include "backend/common/backend.h"
#include "backend/common/backend_capabilities.h"
#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "core/scope_types.h"

#include <macrdna/metal.h>
#include <macrdna/metal_ring.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include "core/lora_types.h"
#include <vector>

namespace cinder
{

DisaggTopologyRunner::DisaggTopologyRunner(ExecMode mode, TopologyHost &host)
    : TopologyRunner(host), mode_(mode), pd_job_(std::make_unique<PdInflightJob>())
{
}

DisaggTopologyRunner::~DisaggTopologyRunner()
{
	stop_pd_worker();
}

KvHolderSet DisaggTopologyRunner::kv_holders() const
{
	return resolve_kv_holders(mode_, host_.options().draft_mode, host_.primary(),
	                          host_.secondary());
}

ComputeBackend *DisaggTopologyRunner::head_backend_for_step(bool is_prefill) const
{
	if (mode_ == ExecMode::PrefillDecode)
		return is_prefill ? host_.primary() : host_.secondary();
	return host_.secondary();
}

Slot0EvalTarget DisaggTopologyRunner::resolve_slot0_eval_target(bool use_decode_backend) const
{
	const bool on_secondary = ((mode_ == ExecMode::PrefillAccel) ||
	                           (use_decode_backend && mode_ == ExecMode::PrefillDecode)) &&
	                          host_.secondary() != nullptr;
	return Slot0EvalTarget{on_secondary ? host_.secondary() : host_.primary(), nullptr, false};
}

void DisaggTopologyRunner::lora_targets(bool is_eval_utility, bool use_decode_backend,
                                        bool &include_primary, bool &include_secondary) const
{
	if (is_eval_utility) {
		const bool on_secondary =
			((mode_ == ExecMode::PrefillAccel) ||
		         (use_decode_backend && mode_ == ExecMode::PrefillDecode)) &&
			host_.secondary() != nullptr;
		include_primary = !on_secondary;
		include_secondary = on_secondary;
		return;
	}
	include_primary = false;
	include_secondary = true;
}

bool DisaggTopologyRunner::pd_job_active() const
{
	return pd_job_ && pd_job_->active;
}

uint32_t DisaggTopologyRunner::pd_job_slot_id() const
{
	return (pd_job_ && pd_job_->active) ? pd_job_->slot_id : UINT32_MAX;
}

void DisaggTopologyRunner::cancel_pd_job()
{
	if (pd_job_)
		pd_job_->cancel.store(true, std::memory_order_release);
}

void DisaggTopologyRunner::ensure_pd_worker()
{
	if (pd_started_ || !host_.primary())
		return;
	pd_stop_ = false;
	pd_req_gen_ = 0u;
	pd_done_gen_ = 0u;
	pd_thread_ = std::thread([this]() {
		uint64_t seen = 0u;
		for (;;) {
			{
				std::unique_lock<std::mutex> lk(pd_mu_);
				pd_cv_req_.wait(lk,
				                [&]() { return pd_stop_ || pd_req_gen_ != seen; });
				if (pd_stop_)
					return;
				seen = pd_req_gen_;
			}
			pd_worker_run_job();
			{
				std::lock_guard<std::mutex> lk(pd_mu_);
				pd_done_gen_ = seen;
			}
			pd_job_->worker_done.store(true, std::memory_order_release);
			pd_cv_done_.notify_all();
		}
	});
	pd_started_ = true;
}

void DisaggTopologyRunner::stop_pd_worker()
{
	if (!pd_started_)
		return;
	if (pd_job_)
		pd_job_->cancel.store(true, std::memory_order_release);
	{
		std::lock_guard<std::mutex> lk(pd_mu_);
		pd_stop_ = true;
	}
	pd_cv_req_.notify_all();
	if (pd_thread_.joinable())
		pd_thread_.join();
	pd_started_ = false;
}

void DisaggTopologyRunner::shutdown_workers_and_rings()
{
	const bool was_active = (pd_job_ && pd_job_->active);
	if (pd_job_)
		pd_job_->cancel.store(true, std::memory_order_release);
	stop_pd_worker();
	if (was_active) {
		host_.sync_backends();
		if (host_.ring())
			(void)macrdna_metal_ring_reset(host_.ring());
	}
	if (pd_job_)
		pd_job_->active = false;
}

void DisaggTopologyRunner::pd_worker_run_job()
{
	auto &job = *pd_job_;
	const ModelConfig &cfg = host_.config();
	const EngineOptions &opts = host_.options();
	ComputeBackend *pri = host_.primary();
	macrdna_metal_buf_t *shared = host_.shared_buf();
	macrdna_metal_ring_t *ring = host_.ring();
	const uint32_t V = cfg.vocab_size;

	LoraCapability *pri_lora = pri->lora_capability();
	int rc = 0;
	if (!pri_lora) {
		rc = job.resolved_loras.empty() ? 0 : -ENOTSUP;
	} else {
		rc = pri->bind_thread();
		if (rc == 0) {
			rc = pri_lora->set_active_loras(
				job.resolved_loras.empty() ? nullptr : job.resolved_loras.data(),
				job.resolved_loras.size());
		}
	}
	if (rc != 0) {
		job.worker_rc = rc;
		return;
	}

	auto cancelled_now = [&]() -> bool {
		return job.cancel.load(std::memory_order_acquire) ||
		       host_.global_cancel_flag().load(std::memory_order_acquire);
	};

	auto publish_packet = [&](size_t pkt_idx) -> int {
		if (cancelled_now())
			return -ECANCELED;
		struct macrdna_metal_ring_slot rslot{};
		int arc =
			topology_internal::ring_acquire_write_cancelable(ring, job.cancel, &rslot);
		if (arc != 0)
			return arc;
		const auto &pkt = job.packets[pkt_idx];
		const auto tx0 = topology_internal::SteadyClock::now();
		int erc = 0;
		if (pkt.kind == topology_internal::PdPacketKind::LayerState) {
			erc = pri->export_layer_state_slot(0u, pkt.layer, pkt.pos_start,
			                                   pkt.n_tokens, shared, rslot.byte_offset);
		} else {
			erc = pri->write_hidden_to_shared(shared, rslot.byte_offset, pkt.n_tokens,
			                                  opts.wire_f32);
		}
		if (erc == 0)
			erc = pri->sync();
		if (erc == 0)
			erc = macrdna_metal_ring_publish(ring, rslot.slot_index, pkt.bytes,
			                                 job.ring_dir, pkt_idx);
		const auto tx1 = topology_internal::SteadyClock::now();
		job.prod_intervals.emplace_back(tx0, tx1);
		job.xfer_hops++;
		return erc;
	};

	const uint32_t suffix_len = job.target_end - job.start_pos;

	if (job.single_chunk_pipe) {
		scope::ScopeStepCapture *cap_ptr = (job.want_scope_cap && job.is_last_segment)
		                                           ? &job.primary_scope_cap
		                                           : nullptr;
		topology_detail::ScopedBackendScope pd_scope(pri, job.scope_plan, cap_ptr);
		if (rc == 0 && cfg.needs_ple_tokens() && !job.skip_ple)
			rc = pri->set_ple_tokens_slot(0u, job.prompt_ids.data() + job.start_pos,
			                              job.start_pos, suffix_len);
		if (rc == 0)
			rc = pri->embed_tokens(job.prompt_ids.data() + job.start_pos, suffix_len);
		if (rc == 0 && job.vision)
			rc = topology_detail::vision_stage_chunk(pri, *job.vision, job.start_pos,
			                                         suffix_len, /*inject=*/true, 0u,
			                                         1u);

		for (uint32_t l = 0u; rc == 0 && l < job.k_layers; l++) {
			if (cancelled_now()) {
				rc = -ECANCELED;
				break;
			}
			if (job.vision && l > 0u)
				rc = topology_detail::vision_stage_chunk(
					pri, *job.vision, job.start_pos, suffix_len,
					/*inject=*/false, l, l + 1u);
			if (rc == 0)
				rc = pri->run_layer_range_slot(l, l + 1u, 0u, job.start_pos,
				                               suffix_len);
			if (rc == 0)
				rc = pri->sync();
			if (rc != 0)
				break;
			const auto [jb, je] = job.layer_pkt_range[l];
			for (size_t j = jb; rc == 0 && j < je; j++)
				rc = publish_packet(j);
		}
		if (rc == 0 && job.is_last_segment) {
			rc = topology_detail::call_lm_head(pri, suffix_len, true, job.compact_topk,
			                                   job.logits, V, job.compact_rows,
			                                   job.used_compact);
			if (rc == 0)
				rc = pri->sync();
		}
	} else {
		uint32_t last_n = 0u;
		for (const auto &cp : job.chunk_plans) {
			if (cancelled_now()) {
				rc = -ECANCELED;
				break;
			}
			scope::ScopeStepCapture *cap_ptr =
				(job.want_scope_cap && job.is_last_segment && cp.is_last)
					? &job.primary_scope_cap
					: nullptr;
			topology_detail::ScopedBackendScope pd_scope(pri, job.scope_plan, cap_ptr);
			if (cfg.needs_ple_tokens() && !job.skip_ple)
				rc = pri->set_ple_tokens_slot(0u,
				                              job.prompt_ids.data() + cp.pos_start,
				                              cp.pos_start, cp.n_tokens);
			if (rc == 0)
				rc = pri->embed_tokens(job.prompt_ids.data() + cp.pos_start,
				                       cp.n_tokens);
			if (rc == 0 && job.vision)
				rc = topology_detail::vision_stage_chunk(
					pri, *job.vision, cp.pos_start, cp.n_tokens,
					/*inject=*/true, 0u, job.k_layers);
			if (rc == 0)
				rc = pri->run_layer_range_slot(0u, job.k_layers, 0u, cp.pos_start,
				                               cp.n_tokens);
			if (rc == 0)
				rc = pri->sync();
			if (rc != 0)
				break;
			last_n = cp.n_tokens;
			for (size_t j = cp.pkt_begin; rc == 0 && j < cp.pkt_end; j++)
				rc = publish_packet(j);
			if (rc != 0)
				break;
		}
		if (rc == 0 && !job.is_accel && job.is_last_segment && last_n > 0u) {
			scope::ScopeStepCapture *cap_ptr =
				job.want_scope_cap ? &job.primary_scope_cap : nullptr;
			topology_detail::ScopedBackendScope pd_scope(pri, job.scope_plan, cap_ptr);
			rc = topology_detail::call_lm_head(pri, last_n, true, job.compact_topk,
			                                   job.logits, V, job.compact_rows,
			                                   job.used_compact);
			if (rc == 0)
				rc = pri->sync();
		}
	}

	if (rc == 0 && !cancelled_now()) {
		if (!job.isolate_prefix && pri->kv_pool_stats().total_blocks > 0u) {
			(void)pri->commit_full_kv_blocks(
				0u,
				!job.key_ids.empty() ? job.key_ids.data() : job.prompt_ids.data(),
				job.start_pos, suffix_len);
		}
	} else {
		(void)pri->sync();
	}
	pri->reset_slot(0u);
	job.worker_rc = (rc == 0 && cancelled_now()) ? -ECANCELED : rc;
}

} /* namespace cinder */
