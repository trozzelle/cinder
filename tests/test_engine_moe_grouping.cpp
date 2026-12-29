/*
 * Cinder: tests/test_engine_moe_grouping.cpp
 *
 * Unit tests for the Stage 1A shared contracts:
 *   - MatmulPath parsing / naming and ComputeBackend::set_matmul_path defaults
 *   - moe_max_group_tiles() bounds and overflow safety
 *   - moe_group_tokens_cpu() oracle: skew, empty experts, expert-split filtering,
 *     bijection, scatter-gather reconstruction and argument validation
 */

#include "backend/common/backend.h"
#include "fit/cli_options.h"
#include "core/moe_grouping.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

/* Deterministic skewed routing: n_tokens=32, top_k=2 (64 entries) over experts 0..7. */
std::vector<int32_t> make_skewed_ids(uint32_t n_tokens, uint32_t top_k)
{
	/* expert 0 -> 35 entries, expert 7 -> 16 entries, expert 3 -> 0, rest -> 13 over {1,2,4,5,6} */
	std::vector<int32_t> ids(static_cast<size_t>(n_tokens) * top_k);
	std::vector<int32_t> pool;
	pool.insert(pool.end(), 35u, 0);
	pool.insert(pool.end(), 16u, 7);
	const int32_t rest[5] = {1, 2, 4, 5, 6};
	for (uint32_t i = 0u; i < 13u; i++)
		pool.push_back(rest[i % 5u]);
	/* Deterministic shuffle (LCG Fisher-Yates) so entries interleave across tokens. */
	uint64_t st = 0x9E3779B97F4A7C15ull;
	for (size_t i = pool.size(); i > 1u; i--) {
		st = st * 6364136223846793005ull + 1442695040888963407ull;
		const size_t j = static_cast<size_t>((st >> 33) % i);
		std::swap(pool[i - 1u], pool[j]);
	}
	for (size_t i = 0u; i < ids.size(); i++)
		ids[i] = pool[i];
	return ids;
}

void test_matmul_path()
{
	MatmulPath p = MatmulPath::Mpp;
	CHECK(cli::parse_matmul_path("auto", p) && p == MatmulPath::Auto, "parse auto");
	CHECK(cli::parse_matmul_path("scalar", p) && p == MatmulPath::Scalar, "parse scalar");
	CHECK(cli::parse_matmul_path("wmma", p) && p == MatmulPath::Wmma, "parse wmma");
	CHECK(cli::parse_matmul_path("mpp", p) && p == MatmulPath::Mpp, "parse mpp");
	p = MatmulPath::Wmma;
	CHECK(!cli::parse_matmul_path("bogus", p) && p == MatmulPath::Wmma,
	      "invalid string rejected without modifying out");
	CHECK(!cli::parse_matmul_path("", p), "empty string rejected");
	CHECK(!cli::parse_matmul_path("WMMA", p), "parsing is case sensitive");

	CHECK(std::string(matmul_path_name(MatmulPath::Auto)) == "auto", "name auto");
	CHECK(std::string(matmul_path_name(MatmulPath::Scalar)) == "scalar", "name scalar");
	CHECK(std::string(matmul_path_name(MatmulPath::Wmma)) == "wmma", "name wmma");
	CHECK(std::string(matmul_path_name(MatmulPath::Mpp)) == "mpp", "name mpp");

	/* CLI flag wiring */
	{
		EngineOptions opts;
		CHECK(opts.matmul_path == MatmulPath::Auto, "EngineOptions default is Auto");
		cli::EngineCliState st;
		const char *argv[] = {"prog", "--matmul-path", "scalar"};
		int i = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(argv), i, opts, st) == 1,
		      "--matmul-path scalar accepted");
		CHECK(opts.matmul_path == MatmulPath::Scalar, "--matmul-path sets option");
		const char *bad[] = {"prog", "--matmul-path", "nope"};
		i = 1;
		CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(bad), i, opts, st) == -1,
		      "--matmul-path nope rejected");
	}

	CHECK(kWmmaMinTokens == 8u && kMoeGroupMinTokens == 8u, "min-token thresholds");

	auto cpu = create_cpu_backend();
	CHECK(cpu != nullptr, "create_cpu_backend");
	CHECK(cpu->active_matmul_path() == MatmulPath::Scalar, "CPU active path is Scalar");
	CHECK(cpu->set_matmul_path(MatmulPath::Auto) == 0, "CPU accepts Auto");
	CHECK(cpu->set_matmul_path(MatmulPath::Scalar) == 0, "CPU accepts Scalar");
	CHECK(cpu->set_matmul_path(MatmulPath::Wmma) == -ENOTSUP, "CPU rejects Wmma");
	CHECK(cpu->set_matmul_path(MatmulPath::Mpp) == -ENOTSUP, "CPU rejects Mpp");
	CHECK(cpu->active_matmul_path() == MatmulPath::Scalar, "rejected set leaves path Scalar");
}

void test_max_group_tiles()
{
	CHECK(moe_max_group_tiles(0u, 2u, 8u, 16u) == 0u, "zero tokens");
	CHECK(moe_max_group_tiles(4u, 0u, 8u, 16u) == 0u, "zero top_k");
	CHECK(moe_max_group_tiles(4u, 2u, 0u, 16u) == 0u, "zero experts");
	CHECK(moe_max_group_tiles(4u, 2u, 8u, 0u) == 0u, "zero tile_m");
	CHECK(moe_max_group_tiles(1u, 1u, 8u, 16u) == 1u, "1 token x top_k 1");

	/* T <= n_local: every entry may land in its own expert -> T tiles */
	CHECK(moe_max_group_tiles(3u, 2u, 64u, 16u) == 6u, "uniform spread -> T");

	/* Concentrated: all T entries in one expert needs ceil(T / tile_m) tiles */
	for (uint32_t T = 1u; T <= 1024u; T += 7u) {
		const uint32_t bound = moe_max_group_tiles(T, 1u, 8u, 16u);
		const uint32_t need  = (T + 15u) / 16u;
		CHECK(bound >= need, "concentrated routing fits in bound");
	}

	/* Closed-form upper bound min(T, n_local + floor(T / tile_m)) for these inputs */
	CHECK(moe_max_group_tiles(32u, 2u, 8u, 16u) == 12u, "n_local + T/tile_m = 8 + 4");
	CHECK(moe_max_group_tiles(32u, 2u, 2u, 16u) == 6u, "n_local + T/tile_m = 2 + 4");

	/* uint32 overflow safety: products and sums are computed in 64 bits */
	CHECK(moe_max_group_tiles(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 1u) == 0xFFFFFFFFu,
	      "overflowing product clamps to UINT32_MAX");
	CHECK(moe_max_group_tiles(0x80000000u, 4u, 8u, 16u) == 8u + (1u << 29),
	      "T = 2^33 computed in 64 bits");
	CHECK(moe_max_group_tiles(0xFFFFFFFFu, 16u, 256u, 128u) == 536871167u,
	      "T ~ 2^36 computed in 64 bits");
	CHECK(moe_max_group_tiles(0x10000u, 0x10000u, 4u, 0xFFFFFFFFu) == 4u + 1u,
	      "T = 2^32 does not wrap to zero (4 + 1 tiles)");
}

void check_invariants(const std::vector<int32_t> &ids,
		      uint32_t n_tokens, uint32_t top_k,
		      uint32_t exp_start, uint32_t exp_end, uint32_t tile_m,
		      const MoeGroupCpuResult &r)
{
	const uint32_t n_local = exp_end - exp_start;
	CHECK(r.expert_counts.size() == n_local, "counts size");
	CHECK(r.expert_offsets.size() == n_local + 1u, "offsets size");
	CHECK(r.tok_slot_to_sorted.size() == static_cast<size_t>(n_tokens) * top_k, "tok_slot size");

	uint32_t sum = 0u;
	for (uint32_t e = 0u; e < n_local; e++) {
		CHECK(r.expert_offsets[e] == sum, "offsets are exclusive prefix sum");
		CHECK(r.expert_offsets[e] <= r.expert_offsets[e + 1u], "offsets monotonic");
		sum += r.expert_counts[e];
	}
	CHECK(r.expert_offsets[n_local] == sum, "final offset equals total");
	CHECK(r.total_routed == sum, "total_routed == sum(counts)");
	CHECK(r.sorted_tok_idx.size() == r.total_routed, "sorted_tok_idx size");
	CHECK(r.sorted_k_slot.size() == r.total_routed, "sorted_k_slot size");
	CHECK(r.tile_map.size() <= moe_max_group_tiles(n_tokens, top_k, n_local, tile_m),
	      "tile_count within moe_max_group_tiles");

	/* Bijection between sorted rows and valid (token, slot) pairs */
	std::set<uint32_t> seen;
	uint32_t valid = 0u;
	for (uint32_t t = 0u; t < n_tokens; t++) {
		for (uint32_t k = 0u; k < top_k; k++) {
			const size_t s = static_cast<size_t>(t) * top_k + k;
			const int64_t eid = ids[s];
			const bool local = eid >= exp_start && eid < exp_end;
			const uint32_t pos = r.tok_slot_to_sorted[s];
			if (!local) {
				CHECK(pos == kMoeInvalidSortedIdx, "non-local entry is invalid");
				continue;
			}
			valid++;
			CHECK(pos < r.total_routed, "valid entry maps inside sorted range");
			CHECK(seen.insert(pos).second, "sorted rows are unique");
			CHECK(r.sorted_tok_idx[pos] == t && r.sorted_k_slot[pos] == k,
			      "sorted row inverts tok_slot_to_sorted");
			const uint32_t le = static_cast<uint32_t>(eid - exp_start);
			CHECK(pos >= r.expert_offsets[le] && pos < r.expert_offsets[le + 1u],
			      "sorted row lies inside its expert's segment");
		}
	}
	CHECK(valid == r.total_routed, "every local entry routed exactly once");

	/* Within an expert, rows are in ascending (token, slot) order */
	for (uint32_t e = 0u; e < n_local; e++) {
		for (uint32_t i = r.expert_offsets[e] + 1u; i < r.expert_offsets[e + 1u]; i++) {
			const uint64_t a = static_cast<uint64_t>(r.sorted_tok_idx[i - 1u]) * top_k + r.sorted_k_slot[i - 1u];
			const uint64_t b = static_cast<uint64_t>(r.sorted_tok_idx[i]) * top_k + r.sorted_k_slot[i];
			CHECK(a < b, "stable (token, slot) order within expert");
		}
	}

	/* Tiles: contiguous, expert-ordered, cover every sorted row once, each <= tile_m */
	uint32_t next_row = 0u;
	for (const MoeGroupTileDesc &td : r.tile_map) {
		CHECK(td.m_len >= 1u && td.m_len <= tile_m, "tile length in [1, tile_m]");
		CHECK(td.local_exp < n_local, "tile expert in range");
		CHECK(td.m_start == next_row, "tiles are contiguous over sorted rows");
		CHECK(td.m_start >= r.expert_offsets[td.local_exp] &&
		      td.m_start + td.m_len <= r.expert_offsets[td.local_exp + 1u],
		      "tile stays inside its expert segment");
		CHECK(td.pad == 0u, "tile pad is zero");
		next_row += td.m_len;
	}
	CHECK(next_row == r.total_routed, "tiles cover all routed rows");
}

/* Naive MoE: out[t] = sum_k w[t,k] * f(expert, t). */
double expert_fn(int32_t e, uint32_t t)
{
	return static_cast<double>(e + 1) * 0.25 + static_cast<double>(t) * 0.5;
}

void test_group_skewed_single_device()
{
	const uint32_t T = 32u, K = 2u, tile_m = 16u;
	const auto ids = make_skewed_ids(T, K);
	MoeGroupCpuResult r;
	CHECK(moe_group_tokens_cpu(ids.data(), T, K, 0u, 8u, tile_m, r) == 0, "group ok");
	check_invariants(ids, T, K, 0u, 8u, tile_m, r);
	if (g_fails) return;

	CHECK(r.expert_counts[0] == 35u, "expert 0 gets 35 entries");
	CHECK(r.expert_counts[3] == 0u, "expert 3 gets 0 entries");
	CHECK(r.expert_counts[7] == 16u, "expert 7 gets 16 entries");
	CHECK(r.total_routed == 64u, "all 64 entries routed");

	std::vector<uint32_t> e0, e3, e7;
	for (const auto &td : r.tile_map) {
		if (td.local_exp == 0u) e0.push_back(td.m_len);
		if (td.local_exp == 3u) e3.push_back(td.m_len);
		if (td.local_exp == 7u) e7.push_back(td.m_len);
	}
	CHECK((e0 == std::vector<uint32_t>{16u, 16u, 3u}), "expert 0 tiles are 16,16,3");
	CHECK(e3.empty(), "expert 3 has no tiles");
	CHECK((e7 == std::vector<uint32_t>{16u}), "expert 7 has one exact tile");

	/* Scatter-gather reconstruction vs naive per-token reference */
	std::vector<double> w(ids.size());
	for (size_t i = 0u; i < w.size(); i++)
		w[i] = 0.125 * static_cast<double>((i % 7u) + 1u);
	std::vector<double> ref(T, 0.0), got(T, 0.0), sorted_out(r.total_routed, 0.0);
	for (uint32_t t = 0u; t < T; t++)
		for (uint32_t k = 0u; k < K; k++)
			ref[t] += w[static_cast<size_t>(t) * K + k] * expert_fn(ids[static_cast<size_t>(t) * K + k], t);
	for (const auto &td : r.tile_map)
		for (uint32_t m = 0u; m < td.m_len; m++) {
			const uint32_t row = td.m_start + m;
			sorted_out[row] = expert_fn(static_cast<int32_t>(td.local_exp), r.sorted_tok_idx[row]);
		}
	for (uint32_t t = 0u; t < T; t++)
		for (uint32_t k = 0u; k < K; k++) {
			const uint32_t pos = r.tok_slot_to_sorted[static_cast<size_t>(t) * K + k];
			CHECK(pos != kMoeInvalidSortedIdx, "single-device entry is routed");
			got[t] += w[static_cast<size_t>(t) * K + k] * sorted_out[pos];
		}
	for (uint32_t t = 0u; t < T; t++)
		CHECK(got[t] == ref[t], "grouped scatter-gather matches naive reference exactly");
}

void test_group_expert_split()
{
	const uint32_t T = 32u, K = 2u, tile_m = 16u;
	const auto ids = make_skewed_ids(T, K);
	MoeGroupCpuResult r;
	CHECK(moe_group_tokens_cpu(ids.data(), T, K, 4u, 8u, tile_m, r) == 0, "split ok");
	check_invariants(ids, T, K, 4u, 8u, tile_m, r);
	if (g_fails) return;

	uint32_t expect = 0u;
	for (int32_t e : ids)
		if (e >= 4 && e < 8)
			expect++;
	CHECK(r.total_routed == expect, "only local entries routed");
	CHECK(r.expert_counts.size() == 4u, "4 local experts");
	CHECK(r.expert_counts[3] == 16u, "global expert 7 is local expert 3");
	for (size_t s = 0u; s < ids.size(); s++)
		if (ids[s] < 4 || ids[s] >= 8)
			CHECK(r.tok_slot_to_sorted[s] == kMoeInvalidSortedIdx, "out-of-range entry invalid");
}

void test_group_empty_and_edges()
{
	/* All entries outside the local slice */
	{
		const uint32_t T = 8u, K = 2u;
		std::vector<int32_t> ids(static_cast<size_t>(T) * K, 1);
		ids[3] = -1; /* negative ids are never local */
		MoeGroupCpuResult r;
		CHECK(moe_group_tokens_cpu(ids.data(), T, K, 4u, 8u, 16u, r) == 0, "empty slice ok");
		CHECK(r.total_routed == 0u && r.tile_map.empty(), "empty slice routes nothing");
		CHECK(r.sorted_tok_idx.empty() && r.sorted_k_slot.empty(), "empty sorted arrays");
		for (uint32_t v : r.tok_slot_to_sorted)
			CHECK(v == kMoeInvalidSortedIdx, "all entries invalid");
		check_invariants(ids, T, K, 4u, 8u, 16u, r);
	}
	/* Zero tokens with null ids is valid */
	{
		MoeGroupCpuResult r;
		CHECK(moe_group_tokens_cpu(nullptr, 0u, 2u, 0u, 8u, 16u, r) == 0, "zero tokens ok");
		CHECK(r.total_routed == 0u && r.tile_map.empty() && r.tok_slot_to_sorted.empty(),
		      "zero tokens yields empty result");
		CHECK(r.expert_counts.size() == 8u && r.expert_offsets.size() == 9u, "sized per n_local");
	}
	/* Empty expert range */
	{
		const int32_t ids[2] = {0, 1};
		MoeGroupCpuResult r;
		CHECK(moe_group_tokens_cpu(ids, 1u, 2u, 3u, 3u, 16u, r) == 0, "empty range ok");
		CHECK(r.total_routed == 0u && r.expert_counts.empty() && r.expert_offsets.size() == 1u,
		      "empty range routes nothing");
	}
	/* Exact multiples and tile_m == 1 */
	{
		const int32_t ids[6] = {2, 2, 2, 2, 2, 2};
		MoeGroupCpuResult r;
		CHECK(moe_group_tokens_cpu(ids, 6u, 1u, 0u, 4u, 1u, r) == 0, "tile_m 1 ok");
		CHECK(r.tile_map.size() == 6u, "one tile per row at tile_m == 1");
		check_invariants(std::vector<int32_t>(ids, ids + 6), 6u, 1u, 0u, 4u, 1u, r);
	}
	/* Result object is reset on reuse */
	{
		const int32_t ids[2] = {0, 0};
		MoeGroupCpuResult r;
		CHECK(moe_group_tokens_cpu(ids, 2u, 1u, 0u, 2u, 16u, r) == 0, "first use");
		CHECK(moe_group_tokens_cpu(ids, 1u, 1u, 0u, 2u, 16u, r) == 0, "reuse");
		CHECK(r.total_routed == 1u && r.tile_map.size() == 1u && r.tok_slot_to_sorted.size() == 1u,
		      "reuse starts from a clean result");
	}
}

void test_group_negative()
{
	const int32_t ids[4] = {0, 1, 2, 3};
	MoeGroupCpuResult r;
	CHECK(moe_group_tokens_cpu(nullptr, 2u, 2u, 0u, 4u, 16u, r) == -EINVAL, "null ids rejected");
	CHECK(moe_group_tokens_cpu(ids, 2u, 2u, 5u, 4u, 16u, r) == -EINVAL, "exp_start > exp_end rejected");
	CHECK(moe_group_tokens_cpu(ids, 2u, 2u, 0u, 4u, 0u, r) == -EINVAL, "tile_m == 0 rejected");
	CHECK(moe_group_tokens_cpu(nullptr, 2u, 0u, 0u, 4u, 16u, r) == 0, "null ids with top_k 0 is ok");
	/* n_tokens * top_k = 2^32 does not fit 32-bit counts/offsets and would collide with
	 * kMoeInvalidSortedIdx; rejected before ids are read or any output is allocated. */
	CHECK(moe_group_tokens_cpu(ids, 0x10000000u, 16u, 0u, 4u, 16u, r) == -EINVAL,
	      "n_slots >= kMoeInvalidSortedIdx rejected");
	CHECK(moe_group_tokens_cpu(ids, 0xFFFFFFFFu, 1u, 0u, 4u, 16u, r) == -EINVAL,
	      "n_slots == kMoeInvalidSortedIdx rejected");
}

} /* namespace */

int main()
{
	test_matmul_path();
	test_max_group_tiles();
	test_group_skewed_single_device();
	test_group_expert_split();
	test_group_empty_and_edges();
	test_group_negative();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_moe_grouping: %d FAILED\n", g_fails);
		return 1;
	}
	std::printf("test_engine_moe_grouping: ALL PASS\n");
	return 0;
}
