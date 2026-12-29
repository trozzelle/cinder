/*
 * Cinder: engine/moe_expert_cache.cpp
 *
 * Format-agnostic per-layer GPU MoE expert LRU/frequency cache state machine
 * and wave-chunking planner.
 */

#include "backend/common/moe_expert_cache.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#include <tuple>

namespace cinder
{

void MoeExpertCache::reset()
{
	layers_.clear();
	cold_tier_ = MoeColdTier::Auto;
	promote_threshold_ = 2u;
	slots_per_layer_ = 0u;
	total_local_exps_ = 0u;
	n_cached_layers_ = 0u;
	vram_bytes_ = 0u;
	hits_ = 0u;
	misses_ = 0u;
	evictions_ = 0u;
	cpu_cold_evals_ = 0u;
	stream_bytes_ = 0u;
	waves_total_ = 0u;
}

void MoeExpertCache::init(uint32_t n_layers, MoeColdTier cold_tier, uint32_t promote_threshold)
{
	reset();
	layers_.resize(n_layers);
	cold_tier_ = cold_tier;
	promote_threshold_ = std::max<uint32_t>(1u, promote_threshold);
}

int MoeExpertCache::configure_layer(uint32_t layer, uint32_t exp_start, uint32_t exp_end,
                                    uint32_t cache_slots)
{
	if (layer >= layers_.size() || exp_end <= exp_start)
		return -EINVAL;
	const uint32_t n_local = exp_end - exp_start;
	if (cache_slots == 0u || cache_slots >= n_local)
		return -EINVAL;

	LayerState &ls = layers_[layer];
	const bool was_cached = ls.cached;
	ls.cached = true;
	ls.exp_start = exp_start;
	ls.exp_end = exp_end;
	ls.n_local = n_local;
	ls.n_slots = cache_slots;
	ls.expert_to_slot.assign(n_local, -1);
	ls.slot_to_expert.assign(cache_slots, -1);
	ls.freq.assign(n_local, 0u);
	ls.last_used_tick.assign(cache_slots, 0u);
	ls.tick = 0u;
	ls.touches_since_decay = 0u;
	ls.decay_period = std::max<uint32_t>(64u, 4u * n_local);

	if (!was_cached)
		n_cached_layers_++;
	if (slots_per_layer_ == 0u || cache_slots < slots_per_layer_)
		slots_per_layer_ = cache_slots;
	if (total_local_exps_ == 0u)
		total_local_exps_ = n_local;
	return 0;
}

bool MoeExpertCache::layer_cached(uint32_t layer) const
{
	return layer < layers_.size() && layers_[layer].cached;
}

uint32_t MoeExpertCache::layer_slots(uint32_t layer) const
{
	return layer_cached(layer) ? layers_[layer].n_slots : 0u;
}

uint32_t MoeExpertCache::layer_exp_start(uint32_t layer) const
{
	return layer_cached(layer) ? layers_[layer].exp_start : 0u;
}

uint32_t MoeExpertCache::layer_exp_end(uint32_t layer) const
{
	return layer_cached(layer) ? layers_[layer].exp_end : 0u;
}

int MoeExpertCache::plan_layer_waves(uint32_t layer, const int32_t *expert_ids,
                                     const float *expert_weights, uint32_t n_tokens, uint32_t top_k,
                                     bool is_discrete, MoeWavePlan &out_plan)
{
	out_plan.clear();
	if (layer >= layers_.size() || !layers_[layer].cached)
		return -EINVAL;
	if (n_tokens == 0u || top_k == 0u)
		return 0;
	if (!expert_ids || !expert_weights)
		return -EINVAL;

	LayerState &ls = layers_[layer];
	const size_t total_entries = static_cast<size_t>(n_tokens) * static_cast<size_t>(top_k);

	/* 1. Deduplicate active local experts in deterministic ascending order. */
	std::vector<uint8_t> seen(ls.n_local, 0u);
	std::vector<uint32_t> active_locals;
	active_locals.reserve(std::min<size_t>(total_entries, ls.n_local));
	for (size_t i = 0u; i < total_entries; i++) {
		const int32_t gid = expert_ids[i];
		if (gid < 0)
			continue;
		const uint32_t ug = static_cast<uint32_t>(gid);
		if (ug < ls.exp_start || ug >= ls.exp_end)
			continue;
		const uint32_t le = ug - ls.exp_start;
		if (!seen[le]) {
			seen[le] = 1u;
			active_locals.push_back(le);
		}
	}
	if (active_locals.empty())
		return 0;
	std::sort(active_locals.begin(), active_locals.end());

	/* 2. Update decaying frequency counters and classify hits vs misses. */
	const bool cpu_all_cold = (cold_tier_ == MoeColdTier::Cpu);
	const bool cpu_auto_cold =
		(cold_tier_ == MoeColdTier::Auto && is_discrete && n_tokens == 1u);

	std::vector<uint32_t> hit_locals;
	std::vector<uint32_t> cold_gpu_locals;
	std::vector<uint8_t> is_cold_cpu(ls.n_local, 0u);

	for (uint32_t le : active_locals) {
		if (ls.freq[le] < std::numeric_limits<uint16_t>::max())
			ls.freq[le]++;
		ls.touches_since_decay++;

		if (ls.expert_to_slot[le] >= 0) {
			hit_locals.push_back(le);
		} else if (cpu_all_cold || (cpu_auto_cold && ls.freq[le] < promote_threshold_)) {
			is_cold_cpu[le] = 1u;
		} else {
			cold_gpu_locals.push_back(le);
		}
	}

	if (ls.touches_since_decay >= ls.decay_period) {
		for (uint16_t &f : ls.freq)
			f >>= 1u;
		ls.touches_since_decay = 0u;
	}

	/* 3. Emit CPU-cold entries (preserving token/top_k order). */
	for (uint32_t t = 0u; t < n_tokens; t++) {
		for (uint32_t k = 0u; k < top_k; k++) {
			const size_t idx = static_cast<size_t>(t) * top_k + k;
			const int32_t gid = expert_ids[idx];
			if (gid < 0)
				continue;
			const uint32_t ug = static_cast<uint32_t>(gid);
			if (ug < ls.exp_start || ug >= ls.exp_end)
				continue;
			const uint32_t le = ug - ls.exp_start;
			if (!is_cold_cpu[le])
				continue;
			out_plan.cpu_cold_entries.push_back(
				MoeColdEntry{t, k, ug, expert_weights[idx]});
			cpu_cold_evals_++;
		}
	}
	for (uint32_t le : active_locals) {
		if (is_cold_cpu[le])
			misses_++;
	}

	/* Scratch simulation state (committed state stays untouched until commit_slot()). */
	std::vector<int32_t> sim_slot_to_exp = ls.slot_to_expert;
	std::vector<int32_t> sim_exp_to_slot = ls.expert_to_slot;
	std::vector<uint64_t> sim_tick = ls.last_used_tick;
	uint64_t sim_clock = ls.tick;
	std::vector<uint8_t> used_in_earlier_wave(ls.n_slots, 0u);
	std::vector<uint8_t> in_wave0_hits(ls.n_slots, 0u);

	/* 4. Wave 0: already-resident GPU hits (zero streaming). */
	if (!hit_locals.empty()) {
		MoeGpuWave w0{};
		w0.needs_pre_sync = false;
		w0.remapped_ids.assign(total_entries, -1);

		std::vector<int32_t> hit_slot_map(ls.n_local, -1);
		for (uint32_t le : hit_locals) {
			const uint32_t s = static_cast<uint32_t>(ls.expert_to_slot[le]);
			ls.last_used_tick[s] = ++ls.tick;
			sim_tick[s] = ls.last_used_tick[s];
			sim_clock = ls.tick;
			hit_slot_map[le] = static_cast<int32_t>(s);
			in_wave0_hits[s] = 1u;
			used_in_earlier_wave[s] = 1u;
			hits_++;
		}

		for (size_t i = 0u; i < total_entries; i++) {
			const int32_t gid = expert_ids[i];
			if (gid < 0)
				continue;
			const uint32_t ug = static_cast<uint32_t>(gid);
			if (ug < ls.exp_start || ug >= ls.exp_end)
				continue;
			const uint32_t le = ug - ls.exp_start;
			if (hit_slot_map[le] >= 0)
				w0.remapped_ids[i] = hit_slot_map[le];
		}

		out_plan.gpu_waves.push_back(std::move(w0));
		waves_total_++;
	}

	/* 5. Cold GPU waves: partition cold_gpu_locals into chunks of <= n_slots. */
	for (size_t off = 0u; off < cold_gpu_locals.size(); off += ls.n_slots) {
		const size_t chunk_len = std::min<size_t>(ls.n_slots, cold_gpu_locals.size() - off);
		MoeGpuWave wave{};
		wave.remapped_ids.assign(total_entries, -1);
		wave.uploads.reserve(chunk_len);

		std::vector<uint8_t> pinned_in_wave(ls.n_slots, 0u);
		std::vector<int32_t> wave_slot_map(ls.n_local, -1);

		for (size_t c = 0u; c < chunk_len; c++) {
			const uint32_t le = cold_gpu_locals[off + c];

			/* Select victim slot minimizing: (occupied, in_wave0_hits, freq, lru_tick, slot_id). */
			uint32_t best_s = ls.n_slots;
			std::tuple<uint8_t, uint8_t, uint16_t, uint64_t, uint32_t> best_key{};
			for (uint32_t s = 0u; s < ls.n_slots; s++) {
				if (pinned_in_wave[s])
					continue;
				const int32_t cur_le = sim_slot_to_exp[s];
				const uint8_t occupied = (cur_le >= 0) ? 1u : 0u;
				const uint16_t cur_freq =
					(cur_le >= 0) ? ls.freq[static_cast<uint32_t>(cur_le)] : 0u;
				const auto key = std::make_tuple(occupied, in_wave0_hits[s],
				                                 cur_freq, sim_tick[s], s);
				if (best_s == ls.n_slots || key < best_key) {
					best_s = s;
					best_key = key;
				}
			}
			if (best_s >= ls.n_slots)
				return -ENOSPC;

			const int32_t prev_le = sim_slot_to_exp[best_s];
			if (used_in_earlier_wave[best_s])
				wave.needs_pre_sync = true;

			if (prev_le >= 0)
				sim_exp_to_slot[static_cast<uint32_t>(prev_le)] = -1;
			sim_slot_to_exp[best_s] = static_cast<int32_t>(le);
			sim_exp_to_slot[le] = static_cast<int32_t>(best_s);
			sim_tick[best_s] = ++sim_clock;
			pinned_in_wave[best_s] = 1u;
			in_wave0_hits[best_s] = 0u;
			wave_slot_map[le] = static_cast<int32_t>(best_s);

			MoeSlotUpload up{};
			up.global_expert = ls.exp_start + le;
			up.local_expert = le;
			up.slot_id = best_s;
			up.evicted = (prev_le >= 0);
			up.prev_local = prev_le;
			wave.uploads.push_back(up);
			misses_++;
		}

		for (const MoeSlotUpload &up : wave.uploads)
			used_in_earlier_wave[up.slot_id] = 1u;

		for (size_t i = 0u; i < total_entries; i++) {
			const int32_t gid = expert_ids[i];
			if (gid < 0)
				continue;
			const uint32_t ug = static_cast<uint32_t>(gid);
			if (ug < ls.exp_start || ug >= ls.exp_end)
				continue;
			const uint32_t le = ug - ls.exp_start;
			if (wave_slot_map[le] >= 0)
				wave.remapped_ids[i] = wave_slot_map[le];
		}

		out_plan.gpu_waves.push_back(std::move(wave));
		waves_total_++;
	}

	return 0;
}

int MoeExpertCache::commit_slot(uint32_t layer, uint32_t slot_id, uint32_t local_expert,
                                uint64_t copied_bytes)
{
	if (layer >= layers_.size() || !layers_[layer].cached)
		return -EINVAL;
	LayerState &ls = layers_[layer];
	if (slot_id >= ls.n_slots || local_expert >= ls.n_local)
		return -EINVAL;

	/* Detach any previous slot currently claiming local_expert. */
	const int32_t old_slot = ls.expert_to_slot[local_expert];
	if (old_slot >= 0 && static_cast<uint32_t>(old_slot) != slot_id)
		ls.slot_to_expert[static_cast<uint32_t>(old_slot)] = -1;

	/* Evict previous occupant of slot_id if different. */
	const int32_t prev_le = ls.slot_to_expert[slot_id];
	if (prev_le >= 0 && static_cast<uint32_t>(prev_le) != local_expert) {
		ls.expert_to_slot[static_cast<uint32_t>(prev_le)] = -1;
		evictions_++;
	}

	ls.slot_to_expert[slot_id] = static_cast<int32_t>(local_expert);
	ls.expert_to_slot[local_expert] = static_cast<int32_t>(slot_id);
	ls.last_used_tick[slot_id] = ++ls.tick;
	stream_bytes_ += copied_bytes;
	return 0;
}

void MoeExpertCache::invalidate_slot(uint32_t layer, uint32_t slot_id)
{
	if (layer >= layers_.size() || !layers_[layer].cached)
		return;
	LayerState &ls = layers_[layer];
	if (slot_id >= ls.n_slots)
		return;
	const int32_t prev_le = ls.slot_to_expert[slot_id];
	if (prev_le >= 0) {
		ls.expert_to_slot[static_cast<uint32_t>(prev_le)] = -1;
		ls.slot_to_expert[slot_id] = -1;
	}
}

int MoeExpertCache::execute_layer_waves(uint32_t layer, const MoeWavePlan &plan,
                                        const MoeWaveExecOps &ops)
{
	if (!layer_cached(layer) || ops.run_wave == nullptr)
		return -EINVAL;
	{
		const LayerState &ls = layers_[layer];
		for (const MoeGpuWave &wave : plan.gpu_waves) {
			if (!wave.uploads.empty() && ops.upload_slot == nullptr)
				return -EINVAL;
			for (const MoeSlotUpload &up : wave.uploads) {
				if (up.slot_id >= ls.n_slots || up.local_expert >= ls.n_local ||
				    up.global_expert != ls.exp_start + up.local_expert)
					return -EINVAL;
			}
		}
	}

	for (size_t w = 0u; w < plan.gpu_waves.size(); w++) {
		const MoeGpuWave &wave = plan.gpu_waves[w];
		const uint32_t wave_idx = static_cast<uint32_t>(w);

		if (w > 0u && wave.needs_pre_sync && ops.pre_wave_sync != nullptr) {
			const int rc = ops.pre_wave_sync(ops.ctx, wave_idx);
			if (rc != 0)
				return rc;
		}

		for (const MoeSlotUpload &up : wave.uploads) {
			uint64_t copied = 0u;
			const int rc = ops.upload_slot(ops.ctx, layer, up.slot_id, up.global_expert,
			                               &copied);
			if (rc != 0) {
				if (ops.drain_after_upload_error != nullptr)
					ops.drain_after_upload_error(ops.ctx);
				invalidate_slot(layer, up.slot_id);
				return rc;
			}
			const int crc = commit_slot(layer, up.slot_id, up.local_expert, copied);
			if (crc != 0) {
				if (ops.drain_after_upload_error != nullptr)
					ops.drain_after_upload_error(ops.ctx);
				invalidate_slot(layer, up.slot_id);
				return crc;
			}
		}

		int rc = ops.run_wave(ops.ctx, wave_idx, wave.remapped_ids.data(),
		                      wave.remapped_ids.size(), /*accumulate=*/w > 0u);
		if (rc != 0) {
			if (ops.drain_after_run_error != nullptr)
				ops.drain_after_run_error(ops.ctx);
			return rc;
		}

		if (ops.post_wave_sync != nullptr) {
			rc = ops.post_wave_sync(ops.ctx, wave_idx);
			if (rc != 0) {
				if (ops.drain_after_run_error != nullptr)
					ops.drain_after_run_error(ops.ctx);
				return rc;
			}
		}
	}

	return 0;
}

int32_t MoeExpertCache::slot_resident_local(uint32_t layer, uint32_t slot_id) const
{
	if (!layer_cached(layer) || slot_id >= layers_[layer].n_slots)
		return -1;
	return layers_[layer].slot_to_expert[slot_id];
}

int32_t MoeExpertCache::local_resident_slot(uint32_t layer, uint32_t local_expert) const
{
	if (!layer_cached(layer) || local_expert >= layers_[layer].n_local)
		return -1;
	return layers_[layer].expert_to_slot[local_expert];
}

MoeCacheStats MoeExpertCache::stats() const
{
	MoeCacheStats s{};
	s.enabled = (n_cached_layers_ > 0u);
	s.cold_tier = cold_tier_;
	s.slots_per_layer = slots_per_layer_;
	s.total_local_experts = total_local_exps_;
	s.n_cached_layers = n_cached_layers_;
	s.cache_vram_bytes = vram_bytes_;
	s.hits = hits_;
	s.misses = misses_;
	s.evictions = evictions_;
	s.cpu_cold_evals = cpu_cold_evals_;
	s.stream_bytes = stream_bytes_;
	s.waves_total = waves_total_;
	return s;
}

} /* namespace cinder */
