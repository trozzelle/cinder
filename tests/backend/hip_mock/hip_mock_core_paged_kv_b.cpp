#include "backend/hip_mock/hip_mock_suites.h"
#include "backend/hip_mock/hip_mock_synth_gguf.h"
#include "backend/hip_mock/hip_mock_wmma_helpers.h"
#include "backend/hip_mock/hip_mock_graph_helpers.h"
#include "base/artifact_paths.h"
#include "base/json.h"
#include "core/rope_math.h"
#include "core/scope_types.h"
#include "fit/cli_options.h"
#include "fit/head_screen.h"
#include "formats/lora.h"
#include "harness/mini_gguf.h"
#include "quant/quant_awq_gptq.h"
#include "quant/quant_exl3.h"
#include "quant/quant_fitq.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/spec/spec_drafter.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace cinder::hip_mock_test
{

void run_core_paged_kv_tests_b(const HipMockContext &ctx)
{
	const std::string &mock_lib_path = ctx.mock_lib_path;
	const auto get_state = ctx.get_state;
	const auto reset_state = ctx.reset_state;
	struct PathRef {
		const std::string &path;
	};
	const PathRef elf_hsaco{ctx.elf_hsaco_path};
	const PathRef bundle_hsaco{ctx.bundle_hsaco_path};
	const PathRef ccob_hsaco{ctx.ccob_hsaco_path};
	const PathRef bad_hsaco{ctx.bad_hsaco_path};
	const PathRef short_elf_hsaco{ctx.short_elf_hsaco_path};
	const PathRef short_ccob_hsaco{ctx.short_ccob_hsaco_path};
	(void)bundle_hsaco;
	(void)ccob_hsaco;
	(void)bad_hsaco;
	(void)short_elf_hsaco;
	(void)short_ccob_hsaco;

	/* 12e. CoW prefix sharing + restore_state_snapshot_slot(..., skip_kv_blocks) on hybrid Qwen3.5 */
	TempFile q35_hd64_tf;
	write_minimal_qwen35_gguf(q35_hd64_tf, 64u);
	GgufFile q35_hd64_gguf;
	ModelConfig q35_hd64_cfg;
	CHECK(q35_hd64_gguf.open(q35_hd64_tf.path) == 0);
	CHECK(q35_hd64_gguf.parse_model_config(q35_hd64_cfg) == 0);

	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q35_hd64_gguf, q35_hd64_cfg, 0u, q35_hd64_cfg.n_layers, true,
		                      true) == 0);

		KvPoolConfig hyb_cfg{64u, 4u, 128u, KvCacheType::Q8_0, KvCacheType::Q4_0};
		CHECK(hip->alloc_state_paged(hyb_cfg) == 0);

		std::vector<int32_t> prompt37(37u);
		for (uint32_t i = 0u; i < 37u; i++)
			prompt37[i] = static_cast<int32_t>((i % 15u) + 1u);
		CHECK(hip->embed_tokens(prompt37.data(), 37u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 0u, 0u, 37u) == 0);
		CHECK(hip->commit_full_kv_blocks(0u, prompt37.data(), 0u, 37u) == 0);
		CHECK(hip->kv_pool_stats().used_blocks ==
		      3u); /* 2 full sealed + 1 partial trailing */

		StateSnapshot snap37;
		CHECK(hip->capture_state_snapshot_slot(0u, 37u, 0u, snap37) == 0);
		CHECK(snap37.payload.size() >= sizeof(StateSnapshotHeader));
		StateSnapshotHeader hdr37{};
		std::memcpy(&hdr37, snap37.payload.data(), sizeof(hdr37));
		CHECK(hdr37.magic == kSnapMagicHip && hdr37.version == 2u);
		CHECK(hdr37.kv_type_k == static_cast<uint32_t>(KvCacheType::Q8_0));
		CHECK(hdr37.kv_type_v == static_cast<uint32_t>(KvCacheType::Q4_0));

		/* Read-only count_matching_prefix_blocks does not mutate stats or refcounts */
		CHECK(hip->count_matching_prefix_blocks(prompt37.data(), 37u) == 2u);
		CHECK(hip->kv_pool_stats().shared_block_hits == 0u);
		CHECK(hip->kv_pool_stats().used_blocks == 3u);

		/* CoW write-guards reject overwriting committed blocks 0..1 on slot 0 */
		{
			const int32_t tok1 = 1;
			CHECK(hip->embed_tokens(&tok1, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 0u, 16u, 1u) ==
			      -EINVAL);
			const int32_t toks2[2] = {1, 2};
			CHECK(hip->embed_tokens(toks2, 2u) == 0);
			const BatchItem cow_bad[2] = {{2u, 0u}, {0u, 16u}};
			CHECK(hip->run_layer_range_batched(0u, q35_hd64_cfg.n_layers, cow_bad,
			                                   2u) == -EINVAL);
			CHECK(hip->kv_pool_stats().used_blocks == 3u); /* slot 2 was NOT mutated */
		}

		/* Pin 2 full blocks (32 tokens) on slot 1 via CoW prefix sharing */
		uint32_t matched = 0u;
		CHECK(hip->match_and_pin_prefix_blocks(1u, prompt37.data(), 32u, matched) == 0);
		CHECK(matched == 32u);
		CHECK(hip->kv_pool_stats().shared_block_hits == 2u);
		CHECK(hip->kv_pool_stats().used_blocks == 3u); /* blocks 0 & 1 shared! */

		/* Invalid skip_kv_blocks > pinned rejected without mutating slot 1 */
		CHECK(hip->restore_state_snapshot_slot(1u, snap37, 37u, 3u) == -EINVAL);
		CHECK(hip->kv_pool_stats().used_blocks == 3u);

		/* Restore with skip_kv_blocks=2 skips pinned blocks 0 & 1:
			 * copies ONLY block 2 (1 K + 1 V) + 2 linear recurrent buffers = 4 H2D memcpys! */
		mock_hip_state *st = get_state();
		const int h2d_before_skip = st->h2d_memcpy_count;
		CHECK(hip->restore_state_snapshot_slot(1u, snap37, 37u, 2u) == 0);
		CHECK(st->h2d_memcpy_count == h2d_before_skip + 4);
		CHECK(hip->kv_pool_stats().used_blocks == 4u); /* 2 shared + 2 private trailing */

		/* Compare against full restore (skip_kv_blocks=0) on slot 2:
			 * copies all 3 blocks (3 K + 3 V) + 2 linear recurrent buffers = 8 H2D memcpys! */
		const int h2d_before_full = st->h2d_memcpy_count;
		CHECK(hip->restore_state_snapshot_slot(2u, snap37, 37u, 0u) == 0);
		CHECK(st->h2d_memcpy_count == h2d_before_full + 8);
		CHECK(hip->kv_pool_stats().used_blocks == 7u);

		/* Truncating slot 1 releases its private trailing block and decrements shared refcount */
		hip->truncate_slot_kv_blocks(1u, 1u);
		CHECK(hip->kv_pool_stats().used_blocks == 6u);

		/* match_and_pin_prefix_blocks with n_tokens == 0 clears prior blocks on slot 2 */
		uint32_t matched_zero = 99u;
		CHECK(hip->match_and_pin_prefix_blocks(2u, nullptr, 0u, matched_zero) == 0);
		CHECK(matched_zero == 0u);
		CHECK(hip->kv_pool_stats().used_blocks == 3u);

		/* Mid-transfer fail_memcpy_after on capture_state_snapshot_slot & restore_state_snapshot_slot
			 * drains all pending async ops before freeing outer-scope staging vectors */
		{
			StateSnapshot snap_fail;
			st->fail_memcpy_after = 1; /* block 0 K D2H succeeds, block 0 V D2H fails */
			CHECK(hip->capture_state_snapshot_slot(0u, 37u, 0u, snap_fail) == -EIO);
			st->fail_memcpy_after = -1;
			CHECK(st->pending_async_ops == 0);
			CHECK(snap_fail.empty());

			st->fail_memcpy_after = 1; /* block 0 K H2D succeeds, block 0 V H2D fails */
			CHECK(hip->restore_state_snapshot_slot(2u, snap37, 37u, 0u) == -EIO);
			st->fail_memcpy_after = -1;
			CHECK(st->pending_async_ops == 0);
			hip->reset_slot(2u);
		}

		/* [C1] Regression: restore_state_snapshot_slot(..., skip_kv_blocks) when
			 * 0 < skip_kv_blocks < cur_blks MUST release shared logical block [skip_kv_blocks]
			 * and allocate a fresh private block rather than overwriting peer slot 0's shared block! */
		{
			CHECK(hip->alloc_state_paged(hyb_cfg) == 0); /* fresh 8-block pool */
			std::vector<int32_t> prompt48(48u);
			for (uint32_t i = 0u; i < 48u; i++)
				prompt48[i] = static_cast<int32_t>((i % 13u) + 1u);
			CHECK(hip->embed_tokens(prompt48.data(), 48u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 0u, 0u, 48u) ==
			      0);
			StateSnapshot snap48_pat;
			CHECK(hip->capture_state_snapshot_slot(0u, 48u, 0u, snap48_pat) == 0);
			/* Paint distinctive non-zero bytes after header so in-place clobber is unmistakable */
			for (size_t i = sizeof(StateSnapshotHeader); i < snap48_pat.payload.size();
			     i++)
				snap48_pat.payload[i] =
					static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
			CHECK(hip->restore_state_snapshot_slot(0u, snap48_pat, 48u, 0u) == 0);
			CHECK(hip->commit_full_kv_blocks(0u, prompt48.data(), 0u, 48u) == 0);
			CHECK(hip->kv_pool_stats().used_blocks == 3u);

			StateSnapshot snap48_before;
			CHECK(hip->capture_state_snapshot_slot(0u, 48u, 0u, snap48_before) == 0);
			CHECK(snap48_before.payload == snap48_pat.payload);

			/* Pin ALL 3 blocks (cur_blks = 3, sharing physical block 2 with slot 0!) on slot 1 */
			uint32_t m48 = 0u;
			CHECK(hip->match_and_pin_prefix_blocks(1u, prompt48.data(), 48u, m48) == 0);
			CHECK(m48 == 48u);
			CHECK(hip->kv_pool_stats().used_blocks == 3u);

			/* Build alternate 37-token snapshot filled with 0xA7 after header */
			StateSnapshot snap37_alt = snap37;
			for (size_t i = sizeof(StateSnapshotHeader); i < snap37_alt.payload.size();
			     i++)
				snap37_alt.payload[i] = 0xA7u;

			/* Restore slot 1 with skip_kv_blocks=2 (< cur_blks=3) and copy_seq=37 (need_blks=3):
				 * MUST release shared block 2 and allocate a fresh private block 2! */
			CHECK(hip->restore_state_snapshot_slot(1u, snap37_alt, 37u, 2u) == 0);
			CHECK(hip->kv_pool_stats().used_blocks == 4u);

			/* Slot 0's shared block 2 MUST remain byte-for-byte identical! */
			StateSnapshot snap48_after;
			CHECK(hip->capture_state_snapshot_slot(0u, 48u, 0u, snap48_after) == 0);
			CHECK(snap48_after.payload == snap48_before.payload);

			/* Slot 1's snapshot must carry Slot 0's bytes on blocks 0..1 and 0xA7 on tokens 32..36 */
			StateSnapshot snap37_slot1;
			CHECK(hip->capture_state_snapshot_slot(1u, 37u, 0u, snap37_slot1) == 0);
			const size_t rec_bytes = snap48_before.payload.size() -
			                         sizeof(StateSnapshotHeader) -
			                         48u * q35_hd64_cfg.n_kv_heads *
			                                 (kv_row_bytes(KvCacheType::Q8_0, 64u) +
			                                  kv_row_bytes(KvCacheType::Q4_0, 64u));
			const size_t k_off_s1 = sizeof(StateSnapshotHeader) + rec_bytes;
			const size_t k_tok_b =
				q35_hd64_cfg.n_kv_heads * kv_row_bytes(KvCacheType::Q8_0, 64u);
			/* Layer 0 recurrent bytes updated to 0xA7 */
			for (size_t i = sizeof(StateSnapshotHeader); i < k_off_s1; i++)
				CHECK(snap37_slot1.payload[i] == 0xA7u);
			/* Layer 1 K tokens 0..31 match pinned Slot 0 bytes; tokens 32..36 match 0xA7 */
			CHECK(std::memcmp(snap37_slot1.payload.data() + k_off_s1,
			                  snap48_before.payload.data() + k_off_s1,
			                  32u * k_tok_b) == 0);
			for (size_t i = 32u * k_tok_b; i < 37u * k_tok_b; i++)
				CHECK(snap37_slot1.payload[k_off_s1 + i] == 0xA7u);

			/* [C1] -ENOSPC atomicity for BOTH skip_kv_blocks > 0 AND skip_kv_blocks == 0:
				 * Tight 4-block pool: Slot 0 owns 3 sealed blocks, Slot 1 shares all 3, Slot 2 owns 1 -> 0 free */
			KvPoolConfig tight4{64u, 4u, 64u, KvCacheType::Q8_0, KvCacheType::Q4_0};
			CHECK(hip->alloc_state_paged(tight4) == 0);
			CHECK(hip->kv_pool_stats().total_blocks == 4u);
			CHECK(hip->restore_state_snapshot_slot(0u, snap48_pat, 48u, 0u) == 0);
			CHECK(hip->commit_full_kv_blocks(0u, prompt48.data(), 0u, 48u) == 0);
			CHECK(hip->match_and_pin_prefix_blocks(1u, prompt48.data(), 48u, m48) == 0);
			CHECK(m48 == 48u);

			/* Populate slot 2 with 1 block (16 tokens) + distinctive recurrent bytes */
			const std::vector<int32_t> tok16(16u, 3);
			CHECK(hip->embed_tokens(tok16.data(), 16u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_hd64_cfg.n_layers, 2u, 0u, 16u) ==
			      0);
			StateSnapshot snap16_s2;
			CHECK(hip->capture_state_snapshot_slot(2u, 16u, 0u, snap16_s2) == 0);
			for (size_t i = sizeof(StateSnapshotHeader); i < snap16_s2.payload.size();
			     i++)
				snap16_s2.payload[i] = 0x5Du;
			CHECK(hip->restore_state_snapshot_slot(2u, snap16_s2, 16u, 0u) == 0);
			CHECK(hip->kv_pool_stats().used_blocks == 4u);
			CHECK(hip->kv_pool_stats().free_blocks == 0u);

			/* Case A: skip_kv_blocks > 0 on full pool (slot 1's block 2 is shared, so reclaimable == 0)
				 * -> -ENOSPC with ZERO mutation to slot 1 */
			CHECK(hip->restore_state_snapshot_slot(1u, snap37_alt, 37u, 2u) == -ENOSPC);
			CHECK(hip->kv_pool_stats().used_blocks == 4u);
			CHECK(hip->kv_pool_stats().free_blocks == 0u);
			StateSnapshot check_s1;
			CHECK(hip->capture_state_snapshot_slot(1u, 48u, 0u, check_s1) == 0);

			/* Case B: skip_kv_blocks == 0 on full pool (slot 2 has 1 exclusive block, needs 3 -> short by 2)
				 * -> -ENOSPC with ZERO mutation to slot 2's KV AND recurrent state! */
			CHECK(hip->restore_state_snapshot_slot(2u, snap48_pat, 48u, 0u) == -ENOSPC);
			CHECK(hip->kv_pool_stats().used_blocks == 4u);
			CHECK(hip->kv_pool_stats().free_blocks == 0u);
			StateSnapshot snap16_s2_after;
			CHECK(hip->capture_state_snapshot_slot(2u, 16u, 0u, snap16_s2_after) == 0);
			CHECK(snap16_s2_after.payload == snap16_s2.payload);

			/* ExpertSplit begin on hybrid layer 0 (LinearAttention) with has_paged_kv_ == true:
				 * MUST reject -ENOSPC and CoW -EINVAL BEFORE launching any LinearAttention kernels! */
			macrdna_metal_ctx_t *hmctx = nullptr;
			macrdna_metal_buf_t *hshared = nullptr;
			CHECK(macrdna_metal_ctx_create(&hmctx) == 0);
			CHECK(macrdna_metal_hip_alloc(hmctx, hip->hip_alloc_fns(), 65536u,
			                              MACRDNA_METAL_FLAG_ALLOW_STAGED,
			                              &hshared) == 0);
			uint32_t rem_act = 99u;
			const int launches_before = st->launch_count;
			const int32_t t1 = 1;
			CHECK(hip->embed_tokens(&t1, 1u) == 0);
			/* Slot 3 needs 1 block on full pool -> -ENOSPC before LinearAttention runs */
			CHECK(hip->run_layer_split_moe_begin_slot(0u, 3u, 0u, 1u, 0u, 2u, hshared,
			                                          0u, 4096u, true,
			                                          &rem_act) == -ENOSPC);
			CHECK(st->launch_count ==
			      launches_before + 1); /* only embed_tokens launched */
			/* Batched on layer 0 with slot 3 needing a block -> -ENOSPC before LinearAttention runs */
			const BatchItem split_oom[2] = {{2u, 0u}, {3u, 0u}};
			const int32_t t2[2] = {1, 2};
			CHECK(hip->embed_tokens(t2, 2u) == 0);
			const int launches_b2 = st->launch_count;
			CHECK(hip->run_layer_split_moe_begin_batched(0u, split_oom, 2u, 0u, 2u,
			                                             hshared, 0u, 4096u, true,
			                                             &rem_act) == -ENOSPC);
			CHECK(st->launch_count == launches_b2);
			/* CoW write-guard on layer 0 targeting slot 0's committed block 1 -> -EINVAL */
			CHECK(hip->run_layer_split_moe_begin_slot(0u, 0u, 16u, 1u, 0u, 2u, hshared,
			                                          0u, 4096u, true,
			                                          &rem_act) == -EINVAL);
			CHECK(st->launch_count == launches_b2);
			CHECK(macrdna_metal_buf_destroy(hshared) == 0);
			macrdna_metal_ctx_destroy(hmctx);
		}

		/* Mismatched KV type snapshot rejected cleanly with -EINVAL */
		KvPoolConfig f16_cfg{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16};
		CHECK(hip->alloc_state_paged(f16_cfg) == 0);
		CHECK(hip->restore_state_snapshot_slot(0u, snap37, 37u, 0u) == -EINVAL);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 12g. Paged QSA (launch_gqa_sparse > 0 with Q8_0/Q4_0 @ hd=64) & ExpertSplit MoE -ENOSPC atomicity */
	TempFile q4_qsa64_tf;
	write_minimal_qwen4exp_ple_qsa_gguf(q4_qsa64_tf, 64u);
	GgufFile q4_qsa64_gguf;
	ModelConfig q4_qsa64_cfg;
	CHECK(q4_qsa64_gguf.open(q4_qsa64_tf.path) == 0);
	CHECK(q4_qsa64_gguf.parse_model_config(q4_qsa64_cfg) == 0);

	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		ExpertSlice trunk_slice{};
		trunk_slice.exp_start = 2u;
		trunk_slice.exp_end = 4u;
		CHECK(hip->load_model(q4_qsa64_gguf, q4_qsa64_cfg, 0u, 1u, true, true,
		                      trunk_slice) == 0);

		/* Tight 2-block pool with Q8_0 K / Q4_0 V at head_dim = 64 */
		KvPoolConfig qsa_cfg{64u, 3u, 32u, KvCacheType::Q8_0, KvCacheType::Q4_0};
		CHECK(hip->alloc_state_paged(qsa_cfg) == 0);
		CHECK(hip->kv_pool_stats().total_blocks == 2u);

		mock_hip_state *qst = get_state();
		const std::vector<int32_t> tok4(4u, 2);
		qst->launch_gqa_sparse = 0;
		qst->launch_kv_write_paged = 0;
		CHECK(hip->set_ple_tokens_slot(0u, tok4.data(), 0u, 4u) == 0);
		CHECK(hip->embed_tokens(tok4.data(), 4u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 4u) == 0);
		CHECK(qst->launch_kv_write_paged == 1);
		CHECK(qst->launch_gqa_sparse == 1);
		CHECK(hip->kv_pool_stats().used_blocks == 1u);

		/* Batched QSA decode across slots 0 (@pos=4, sparse) & 1 (@pos=0, dense) exercises mixed dispatch */
		const BatchItem qsa_batch[2] = {{0u, 4u}, {1u, 0u}};
		const int32_t btoks[2] = {3, 4};
		qst->launch_gqa_sparse = 0;
		qst->launch_gqa_paged = 0;
		qst->launch_kv_write_paged = 0;
		CHECK(hip->set_ple_tokens_batched(qsa_batch, btoks, 2u) == 0);
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		CHECK(hip->run_layer_range_batched(0u, 1u, qsa_batch, 2u) == 0);
		CHECK(qst->launch_kv_write_paged == 1);
		CHECK(qst->launch_gqa_sparse == 1); /* slot 0 sparse */
		CHECK(qst->launch_gqa_paged == 1);  /* slot 1 dense */
		CHECK(hip->kv_pool_stats().used_blocks == 2u);
		CHECK(hip->kv_pool_stats().free_blocks == 0u);

		/* ExpertSplit MoE begin_slot & begin_batched on full pool -> atomic -ENOSPC BEFORE PLE/attention! */
		macrdna_metal_ctx_t *qmctx = nullptr;
		macrdna_metal_buf_t *qshared = nullptr;
		CHECK(macrdna_metal_ctx_create(&qmctx) == 0);
		CHECK(macrdna_metal_hip_alloc(qmctx, hip->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &qshared) == 0);
		uint32_t remote_active = 99u;
		const int32_t one_tok = 5;
		CHECK(hip->set_ple_tokens_slot(2u, &one_tok, 0u, 1u) == 0);
		CHECK(hip->embed_tokens(&one_tok, 1u) == 0);
		const int launches_before_slot = qst->launch_count;
		CHECK(hip->run_layer_split_moe_begin_slot(0u, 2u, 0u, 1u, 0u, 2u, qshared, 0u,
		                                          4096u, true, &remote_active) == -ENOSPC);
		CHECK(qst->launch_count == launches_before_slot);
		CHECK(hip->kv_pool_stats().used_blocks == 2u);

		const BatchItem moe_oom[2] = {{0u, 5u}, {2u, 0u}};
		CHECK(hip->set_ple_tokens_batched(moe_oom, btoks, 2u) == 0);
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		const int launches_before_batch = qst->launch_count;
		CHECK(hip->run_layer_split_moe_begin_batched(0u, moe_oom, 2u, 0u, 2u, qshared, 0u,
		                                             4096u, true,
		                                             &remote_active) == -ENOSPC);
		CHECK(qst->launch_count == launches_before_batch);
		CHECK(hip->kv_pool_stats().used_blocks == 2u);

		/* Existing slots 0 & 1 within their already-allocated blocks still succeed cleanly */
		const BatchItem moe_ok[2] = {{0u, 5u}, {1u, 5u}};
		CHECK(hip->set_ple_tokens_batched(moe_ok, btoks, 2u) == 0);
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		qst->launch_gqa_sparse = 0;
		CHECK(hip->run_layer_split_moe_begin_batched(0u, moe_ok, 2u, 0u, 2u, qshared, 0u,
		                                             4096u, true, &remote_active) == 0);
		CHECK(qst->launch_gqa_sparse == 2);

		CHECK(macrdna_metal_buf_destroy(qshared) == 0);
		macrdna_metal_ctx_destroy(qmctx);
	}
	CHECK(get_state()->active_allocs == 0);
}

} /* namespace cinder::hip_mock_test */
