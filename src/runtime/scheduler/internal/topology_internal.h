/*
 * Cinder: runtime/scheduler/internal/topology_internal.h
 *
 * Private shared helpers and internal decomposition declarations for
 * TopologyRunner implementations under src/runtime/scheduler/.
 * Never include outside src/runtime/scheduler/.
 */
#ifndef CINDER_RUNTIME_SCHEDULER_INTERNAL_TOPOLOGY_INTERNAL_H
#define CINDER_RUNTIME_SCHEDULER_INTERNAL_TOPOLOGY_INTERNAL_H

#include "backend/common/backend.h"
#include "core/engine_config.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "core/scope_types.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/scheduler/scheduler_topology.h"

#include <macrdna/metal_ring.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
namespace topology_internal
{

using SteadyClock = std::chrono::steady_clock;
using TimeInterval = std::pair<SteadyClock::time_point, SteadyClock::time_point>;

inline double elapsed_us(SteadyClock::time_point t0, SteadyClock::time_point t1)
{
	return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

inline void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline uint32_t scope_depth_count(const ModelConfig &cfg)
{
	return cfg.is_inkling2() ? cfg.inkling2.n_visits(cfg.n_layers) : cfg.n_layers;
}

inline bool layer_kind_is_recurrent_topo(LayerKind k)
{
	return layer_kind_is_recurrent(k);
}

double merged_intervals_us(std::vector<TimeInterval> intervals);

int ring_acquire_write_cancelable(macrdna_metal_ring_t *ring, std::atomic<bool> &failed,
                                  struct macrdna_metal_ring_slot *out_slot);

int ring_acquire_read_cancelable(macrdna_metal_ring_t *ring, std::atomic<bool> &failed,
                                 struct macrdna_metal_ring_slot *out_slot);

int prefill_chunks_slot0(ComputeBackend *backend, const ModelConfig &cfg, uint32_t chunk_cap,
                         const int32_t *prompt_ids, uint32_t start_pos, uint32_t end_pos,
                         uint32_t layer_start, uint32_t layer_end, uint32_t &last_n_out,
                         const std::atomic<bool> *cancel_flag,
                         const std::atomic<bool> &global_cancel,
                         const scope::ScopePlan *scope_plan = nullptr,
                         scope::ScopeStepCapture *scope_cap = nullptr);

int set_batched_ple(const ModelConfig &cfg, ComputeBackend *be, const DecodeStepContext &ctx);

enum class PdPacketKind : uint8_t {
	LayerState = 0,
	BoundaryHidden = 1,
};

struct PdTransferPacket {
	PdPacketKind kind = PdPacketKind::LayerState;
	uint32_t layer = 0u;
	uint32_t pos_start = 0u;
	uint32_t n_tokens = 0u;
	size_t bytes = 0u;
	bool is_last_chunk = false;
};

struct PdChunkPlan {
	uint32_t pos_start = 0u;
	uint32_t n_tokens = 0u;
	size_t pkt_begin = 0u;
	size_t pkt_end = 0u;
	bool is_last = false;
};

} /* namespace topology_internal */

struct DisaggTopologyRunner::PdInflightJob {
	bool active = false;
	uint32_t slot_id = 0u;
	uint32_t k_layers = 0u;
	uint32_t start_pos = 0u;
	uint32_t target_end = 0u;
	uint32_t chunk = 0u;
	bool is_last_segment = false;
	bool is_accel = false;
	bool single_chunk_pipe = false;
	bool isolate_prefix = false;
	bool skip_ple = false;
	uint32_t compact_topk = 0u;
	uint32_t ring_dir = 0u;
	std::vector<int32_t> prompt_ids;
	std::vector<int32_t> key_ids;
	std::shared_ptr<const PreparedVision> vision;
	std::vector<ActiveLoraBinding> resolved_loras;
	std::vector<topology_internal::PdTransferPacket> packets;
	std::vector<std::pair<size_t, size_t>> layer_pkt_range;
	std::vector<topology_internal::PdChunkPlan> chunk_plans;
	size_t drained_packets = 0u;
	size_t total_state_bytes = 0u;
	uint64_t xfer_hops = 0u;
	std::vector<topology_internal::TimeInterval> prod_intervals;
	std::vector<topology_internal::TimeInterval> cons_intervals;
	std::vector<float> logits;
	std::vector<CompactLogitRow> compact_rows;
	bool used_compact = false;
	const scope::ScopePlan *scope_plan = nullptr;
	bool want_scope_cap = false;
	scope::ScopeStepCapture primary_scope_cap;
	scope::ScopeStepCapture secondary_scope_cap;
	std::atomic<bool> cancel{false};
	std::atomic<bool> worker_done{false};
	int worker_rc = 0;

	void reset_for_launch()
	{
		active = false;
		slot_id = 0u;
		k_layers = 0u;
		start_pos = 0u;
		target_end = 0u;
		chunk = 0u;
		is_last_segment = false;
		is_accel = false;
		single_chunk_pipe = false;
		isolate_prefix = false;
		skip_ple = false;
		compact_topk = 0u;
		ring_dir = 0u;
		prompt_ids.clear();
		key_ids.clear();
		vision.reset();
		resolved_loras.clear();
		packets.clear();
		layer_pkt_range.clear();
		chunk_plans.clear();
		drained_packets = 0u;
		total_state_bytes = 0u;
		xfer_hops = 0u;
		prod_intervals.clear();
		cons_intervals.clear();
		logits.clear();
		compact_rows.clear();
		used_compact = false;
		scope_plan = nullptr;
		want_scope_cap = false;
		primary_scope_cap = scope::ScopeStepCapture{};
		secondary_scope_cap = scope::ScopeStepCapture{};
		cancel.store(false, std::memory_order_relaxed);
		worker_done.store(false, std::memory_order_relaxed);
		worker_rc = 0;
	}
};

} /* namespace cinder */

#endif /* CINDER_RUNTIME_SCHEDULER_INTERNAL_TOPOLOGY_INTERNAL_H */
