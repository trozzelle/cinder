/*
 * Cinder: engine/moe_expert_cache.h
 *
 * Format-agnostic per-layer GPU MoE expert LRU/frequency cache state machine
 * and wave-chunking planner. Single-thread owned by each ComputeBackend; zero
 * GPU or weight-format dependencies (ADR 0002 compliant).
 */
#ifndef CINDER_ENGINE_MOE_EXPERT_CACHE_H
#define CINDER_ENGINE_MOE_EXPERT_CACHE_H

#include "core/model_config.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder
{

struct MoeSlotUpload {
	uint32_t global_expert = 0u; /* exp_start + local_expert */
	uint32_t local_expert = 0u;  /* 0 .. n_local - 1 */
	uint32_t slot_id = 0u;       /* 0 .. n_slots - 1 */
	bool evicted = false;
	int32_t prev_local = -1; /* previous local_expert in slot_id, if evicted */
};

struct MoeGpuWave {
	std::vector<MoeSlotUpload> uploads; /* empty for Wave 0 (resident hits) */
	std::vector<int32_t> remapped_ids;  /* [n_tokens * top_k]: slot_id in [0, S) or -1 */
	bool needs_pre_sync = false;
};

struct MoeColdEntry {
	uint32_t token_idx = 0u;
	uint32_t topk_idx = 0u;
	uint32_t global_expert = 0u;
	float weight = 0.0f;
};

struct MoeWavePlan {
	std::vector<MoeGpuWave> gpu_waves;
	std::vector<MoeColdEntry> cpu_cold_entries;

	void clear()
	{
		gpu_waves.clear();
		cpu_cold_entries.clear();
	}
};

/*
 * Backend-injectable callbacks for MoeExpertCache::execute_layer_waves().
 * Keeps synchronization policy (HIP async pre-sync vs Metal per-wave wait)
 * and DMA/kernel invocation outside MoeExpertCache while centralizing wave
 * orchestration, upload commit/rollback, and error draining.
 */
struct MoeWaveExecOps {
	void *ctx = nullptr;
	int (*pre_wave_sync)(void *ctx, uint32_t wave_idx) = nullptr;
	int (*upload_slot)(void *ctx, uint32_t layer, uint32_t slot_id, uint32_t global_expert,
	                   uint64_t *out_copied_bytes) = nullptr;
	void (*drain_after_upload_error)(void *ctx) = nullptr;
	int (*run_wave)(void *ctx, uint32_t wave_idx, const int32_t *remapped_ids,
	                size_t remapped_count, bool accumulate) = nullptr;
	int (*post_wave_sync)(void *ctx, uint32_t wave_idx) = nullptr;
	void (*drain_after_run_error)(void *ctx) = nullptr;
};

class MoeExpertCache
{
public:
	void reset();
	void init(uint32_t n_layers, MoeColdTier cold_tier, uint32_t promote_threshold = 2u);

	/*
	 * Configure a single MoE layer to cache `cache_slots` experts from
	 * [exp_start, exp_end). Requires 1 <= cache_slots < (exp_end - exp_start).
	 */
	int configure_layer(uint32_t layer, uint32_t exp_start, uint32_t exp_end,
	                    uint32_t cache_slots);

	bool enabled() const
	{
		return n_cached_layers_ > 0u;
	}
	bool layer_cached(uint32_t layer) const;
	uint32_t layer_slots(uint32_t layer) const;
	uint32_t layer_exp_start(uint32_t layer) const;
	uint32_t layer_exp_end(uint32_t layer) const;

	void set_vram_bytes(uint64_t bytes)
	{
		vram_bytes_ = bytes;
	}
	void record_stream_bytes(uint64_t bytes)
	{
		stream_bytes_ += bytes;
	}

	/*
	 * Tentative wave planner:
	 *  - Updates decaying frequency counters and hit recency ticks.
	 *  - Partitions active routed experts in [exp_start, exp_end) into:
	 *      * Wave 0: already-resident GPU cache hits (zero uploads)
	 *      * Waves 1..W: cold GPU waves of <= n_slots unique experts each
	 *      * cpu_cold_entries: cold misses evaluated on CPU (cold_tier == Cpu,
	 *        or cold_tier == Auto && is_discrete && n_tokens == 1 && freq < promote_threshold)
	 *  - Does NOT mutate committed slot_to_expert / expert_to_slot ownership.
	 *    Call commit_slot() after each upload completes, or invalidate_slot() on error.
	 */
	int plan_layer_waves(uint32_t layer, const int32_t *expert_ids, const float *expert_weights,
	                     uint32_t n_tokens, uint32_t top_k, bool is_discrete,
	                     MoeWavePlan &out_plan);

	int commit_slot(uint32_t layer, uint32_t slot_id, uint32_t local_expert,
	                uint64_t copied_bytes = 0u);
	void invalidate_slot(uint32_t layer, uint32_t slot_id);

	/*
	 * Execute a planned wave sequence under backend-supplied sync and DMA/kernel callbacks.
	 * Owns slot commit/invalidation and error-drain ordering across waves and uploads.
	 */
	int execute_layer_waves(uint32_t layer, const MoeWavePlan &plan, const MoeWaveExecOps &ops);

	int32_t slot_resident_local(uint32_t layer, uint32_t slot_id) const;
	int32_t local_resident_slot(uint32_t layer, uint32_t local_expert) const;

	MoeCacheStats stats() const;

private:
	struct LayerState {
		bool cached = false;
		uint32_t exp_start = 0u;
		uint32_t exp_end = 0u;
		uint32_t n_local = 0u;
		uint32_t n_slots = 0u;
		std::vector<int32_t> expert_to_slot;  /* [n_local], -1 = cold */
		std::vector<int32_t> slot_to_expert;  /* [n_slots], -1 = empty */
		std::vector<uint16_t> freq;           /* [n_local], decaying hit count */
		std::vector<uint64_t> last_used_tick; /* [n_slots] */
		uint64_t tick = 0u;
		uint32_t touches_since_decay = 0u;
		uint32_t decay_period = 64u;
	};

	std::vector<LayerState> layers_;
	MoeColdTier cold_tier_ = MoeColdTier::Auto;
	uint32_t promote_threshold_ = 2u;
	uint32_t slots_per_layer_ = 0u;
	uint32_t total_local_exps_ = 0u;
	uint32_t n_cached_layers_ = 0u;
	uint64_t vram_bytes_ = 0u;
	uint64_t hits_ = 0u;
	uint64_t misses_ = 0u;
	uint64_t evictions_ = 0u;
	uint64_t cpu_cold_evals_ = 0u;
	uint64_t stream_bytes_ = 0u;
	uint64_t waves_total_ = 0u;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_MOE_EXPERT_CACHE_H */
