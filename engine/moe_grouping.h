/*
 * Cinder: engine/moe_grouping.h
 *
 * Format-agnostic token-grouped MoE prefill contract shared by every backend:
 * tile descriptor layout, sentinel, worst-case tile bound, and the CPU oracle
 * for `moe_group_tokens` (counting sort of (token, k-slot) pairs by local expert).
 *
 * Nothing here depends on a weight format; per-format grouped GEMM kernels
 * consume the grouped buffers through the owning format modules.
 */
#ifndef CINDER_ENGINE_MOE_GROUPING_H
#define CINDER_ENGINE_MOE_GROUPING_H

#include <cerrno>
#include <cstdint>
#include <vector>

namespace cinder {

/* One grouped-GEMM work tile: sorted rows [m_start, m_start + m_len), all owned by `local_exp`. */
struct MoeGroupTileDesc {
	uint32_t local_exp;
	uint32_t m_start;
	uint32_t m_len;
	uint32_t pad;
};
static_assert(sizeof(MoeGroupTileDesc) == 16u, "MoeGroupTileDesc must be 16 bytes");

/* tok_slot_to_sorted value for (token, k-slot) pairs routed outside the local expert range. */
inline constexpr uint32_t kMoeInvalidSortedIdx = 0xFFFFFFFFu;

/*
 * Upper bound on tiles for n_tokens * top_k routed entries over n_local experts:
 * min(T, n_local + T / tile_m) where T = n_tokens * top_k. Zero if any argument is zero.
 */
inline uint32_t moe_max_group_tiles(uint32_t n_tokens,
				    uint32_t top_k,
				    uint32_t n_local,
				    uint32_t tile_m)
{
	if (n_tokens == 0u || top_k == 0u || n_local == 0u || tile_m == 0u)
		return 0u;
	const uint64_t total = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k);
	const uint64_t bound = static_cast<uint64_t>(n_local) + (total / static_cast<uint64_t>(tile_m));
	const uint64_t m     = (total < bound) ? total : bound;
	return (m > 0xFFFFFFFFull) ? 0xFFFFFFFFu : static_cast<uint32_t>(m);
}

struct MoeGroupCpuResult {
	std::vector<uint32_t>         expert_counts;     /* [n_local] */
	std::vector<uint32_t>         expert_offsets;    /* [n_local + 1] exclusive prefix sum */
	std::vector<uint32_t>         sorted_tok_idx;    /* [total_routed] source token per sorted row */
	std::vector<uint32_t>         sorted_k_slot;     /* [total_routed] top-k slot per sorted row */
	std::vector<uint32_t>         tok_slot_to_sorted;/* [n_tokens * top_k] sorted row or kMoeInvalidSortedIdx */
	std::vector<MoeGroupTileDesc> tile_map;          /* tiles in expert order */
	uint32_t                      total_routed = 0u;
};

/*
 * CPU oracle. Sorted rows are grouped by local expert (ascending), and stable in
 * (token, k-slot) order within an expert. Entries whose expert id is outside
 * [exp_start, exp_end) are excluded and map to kMoeInvalidSortedIdx.
 * Returns 0, or -EINVAL on invalid arguments.
 */
inline int moe_group_tokens_cpu(const int32_t *expert_ids,
				uint32_t n_tokens,
				uint32_t top_k,
				uint32_t exp_start,
				uint32_t exp_end,
				uint32_t tile_m,
				MoeGroupCpuResult &out)
{
	if (exp_start > exp_end || tile_m == 0u)
		return -EINVAL;
	if (n_tokens > 0u && top_k > 0u && !expert_ids)
		return -EINVAL;

	const uint32_t n_local = exp_end - exp_start;
	const uint64_t n_slots = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(top_k);
	/* Counts, offsets and sorted indices are 32-bit and kMoeInvalidSortedIdx is reserved. */
	if (n_slots >= static_cast<uint64_t>(kMoeInvalidSortedIdx))
		return -EINVAL;

	out = MoeGroupCpuResult{};
	out.expert_counts.assign(n_local, 0u);
	out.expert_offsets.assign(static_cast<size_t>(n_local) + 1u, 0u);
	out.tok_slot_to_sorted.assign(static_cast<size_t>(n_slots), kMoeInvalidSortedIdx);

	auto local_of = [&](uint64_t s, uint32_t &le) -> bool {
		const int64_t eid = expert_ids[s];
		if (eid < static_cast<int64_t>(exp_start) || eid >= static_cast<int64_t>(exp_end))
			return false;
		le = static_cast<uint32_t>(eid - static_cast<int64_t>(exp_start));
		return true;
	};

	for (uint64_t s = 0u; s < n_slots; s++) {
		uint32_t le = 0u;
		if (local_of(s, le))
			out.expert_counts[le]++;
	}

	uint32_t running = 0u;
	for (uint32_t e = 0u; e < n_local; e++) {
		out.expert_offsets[e] = running;
		running += out.expert_counts[e];
	}
	out.expert_offsets[n_local] = running;
	out.total_routed            = running;

	out.sorted_tok_idx.assign(running, 0u);
	out.sorted_k_slot.assign(running, 0u);

	std::vector<uint32_t> cursor(out.expert_offsets.begin(), out.expert_offsets.begin() + n_local);
	for (uint64_t s = 0u; s < n_slots; s++) {
		uint32_t le = 0u;
		if (!local_of(s, le))
			continue;
		const uint32_t pos           = cursor[le]++;
		out.sorted_tok_idx[pos]      = static_cast<uint32_t>(s / top_k);
		out.sorted_k_slot[pos]       = static_cast<uint32_t>(s % top_k);
		out.tok_slot_to_sorted[s]    = pos;
	}

	for (uint32_t e = 0u; e < n_local; e++) {
		const uint32_t cnt = out.expert_counts[e];
		const uint32_t base = out.expert_offsets[e];
		for (uint64_t m0 = 0u; m0 < static_cast<uint64_t>(cnt); m0 += tile_m) {
			const uint32_t rem = cnt - static_cast<uint32_t>(m0);
			const uint32_t len = (rem < tile_m) ? rem : tile_m;
			out.tile_map.push_back(MoeGroupTileDesc{e, base + static_cast<uint32_t>(m0), len, 0u});
		}
	}
	return 0;
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_MOE_GROUPING_H */
