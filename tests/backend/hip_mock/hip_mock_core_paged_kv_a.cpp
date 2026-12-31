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

void run_core_paged_kv_tests_a(const HipMockContext &ctx)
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

	/* 12a. head_dim = 48 (not multiple of 32): F16 succeeds, Q8_0 / Q4_0 rejected with -EINVAL */
	TempFile q3_hd48_tf;
	write_minimal_qwen3_gguf(q3_hd48_tf, 48u);
	GgufFile q3_hd48_gguf;
	ModelConfig q3_hd48_cfg;
	CHECK(q3_hd48_gguf.open(q3_hd48_tf.path) == 0);
	CHECK(q3_hd48_gguf.parse_model_config(q3_hd48_cfg) == 0);

	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_hd48_gguf, q3_hd48_cfg, 0u, q3_hd48_cfg.n_layers, true,
		                      true) == 0);

		KvPoolConfig bad_q8{64u, 2u, 64u, KvCacheType::Q8_0, KvCacheType::F16};
		KvPoolConfig bad_q4{64u, 2u, 64u, KvCacheType::F16, KvCacheType::Q4_0};
		CHECK(hip->alloc_state_paged(bad_q8) == -EINVAL);
		CHECK(hip->alloc_state_paged(bad_q4) == -EINVAL);

		KvPoolConfig ok_f16{64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16};
		CHECK(hip->alloc_state_paged(ok_f16) == 0);
		const KvPoolStats ks = hip->kv_pool_stats();
		CHECK(ks.block_size == kKvBlockSize);
		CHECK(ks.total_blocks == 4u);
		CHECK(ks.free_blocks == 4u);
		CHECK(ks.kv_type_k == KvCacheType::F16);
		CHECK(ks.kv_type_v == KvCacheType::F16);

		/* Exercises use_group32 == 0 fallback path in kv_cache_write_paged */
		const int32_t tok = 1;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_hd48_cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK(get_state()->launch_kv_write_paged == 2);
		CHECK(get_state()->launch_gqa_paged == 2);
	}
	CHECK(get_state()->active_allocs == 0);

	/* 12b. head_dim = 64: F16 / Q8_0 / Q4_0 / mixed + Exhaustive OOM injection across EVERY hipMalloc */
	TempFile q3_hd64_tf;
	write_minimal_qwen3_gguf(q3_hd64_tf, 64u);
	GgufFile q3_hd64_gguf;
	ModelConfig q3_hd64_cfg;
	CHECK(q3_hd64_gguf.open(q3_hd64_tf.path) == 0);
	CHECK(q3_hd64_gguf.parse_model_config(q3_hd64_cfg) == 0);

	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(q3_hd64_gguf, q3_hd64_cfg, 0u, q3_hd64_cfg.n_layers, true,
		                      true) == 0);

		mock_hip_state *st = get_state();
		const int base_allocs = st->active_allocs;

		/* Probe every hipMalloc site inside alloc_state_paged (block_table_buf_, splitk_o_buf_,
			 * splitk_ml_buf_, layer 0 k_pool/v_pool, layer 1 k_pool/v_pool) */
		const KvPoolConfig q8_cfg{128u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q4_0};
		int oom_sites = 0;
		for (int fail_at = 0; fail_at < 12; fail_at++) {
			st->free_while_async_pending = 0;
			st->fail_malloc_after = fail_at;
			const int rc = hip->alloc_state_paged(q8_cfg);
			st->fail_malloc_after = -1;
			if (rc == -ENOMEM) {
				oom_sites++;
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->active_allocs == base_allocs); /* 0 leaked allocations! */
				CHECK(hip->kv_pool_stats().total_blocks == 0u);
			} else {
				CHECK(rc == 0);
				break;
			}
		}
		/* Expect 7 hipMalloc sites: block_table + splitk_o + splitk_ml + 2 layers * (k_pool + v_pool) */
		CHECK(oom_sites == 7);

		/* Invalid KvCacheType enum value rejected with -EINVAL */
		KvPoolConfig bad_enum{64u, 2u, 64u, static_cast<KvCacheType>(99), KvCacheType::F16};
		CHECK(hip->alloc_state_paged(bad_enum) == -EINVAL);

		/* Initial block_table_buf_ H2D upload failure inside alloc_state_paged drains cleanly with 0 leaks */
		st->free_while_async_pending = 0;
		st->fail_memcpy_after = 0;
		CHECK(hip->alloc_state_paged(q8_cfg) == -EIO);
		st->fail_memcpy_after = -1;
		CHECK(st->free_while_async_pending == 0);
		CHECK(st->pending_async_ops == 0);
		CHECK(st->active_allocs == base_allocs);
		CHECK(hip->kv_pool_stats().total_blocks == 0u);

		/* Default pool sizing on alloc_state_slots(20, 4) (max_seq_len % 16 != 0):
			 * must allocate max_slots * ceil(20 / 16) = 4 * 2 = 8 blocks (NOT ceil(80 / 16) = 5)
			 * so all 4 concurrent slots can advance to pos=19 without hitting -ENOSPC. */
		CHECK(hip->alloc_state_slots(20u, 4u) == 0);
		CHECK(hip->kv_pool_stats().total_blocks == 8u);
		CHECK(hip->kv_pool_stats().free_blocks == 8u);
		{
			const std::vector<int32_t> tok20_slot(20u, 1);
			CHECK(hip->embed_tokens(tok20_slot.data(), 20u) == 0);
			for (uint32_t s = 0u; s < 4u; s++)
				CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, s, 0u,
				                                20u) == 0);
			CHECK(hip->kv_pool_stats().used_blocks == 8u);
			CHECK(hip->kv_pool_stats().free_blocks == 0u);
		}

		/* Verify all 3 quant formats succeed cleanly and report exact row sizes */
		const KvCacheType types[3] = {KvCacheType::F16, KvCacheType::Q8_0,
		                              KvCacheType::Q4_0};
		for (KvCacheType kt : types) {
			KvPoolConfig pcfg{64u, 2u, 64u, kt, kt};
			CHECK(hip->alloc_state_paged(pcfg) == 0);
			const KvPoolStats ks = hip->kv_pool_stats();
			CHECK(ks.kv_type_k == kt && ks.kv_type_v == kt);
			CHECK(ks.total_blocks == 4u && ks.free_blocks == 4u);
			const size_t exp_bytes =
				10u * q3_hd64_cfg.n_kv_heads * 2u * kv_row_bytes(kt, 64u);
			CHECK(hip->layer_state_bytes(0u, 10u) == exp_bytes);
		}

		/* 12c. Dirty block-table H2D sync ONLY on block boundaries + Adaptive Split-K (< 512 vs >= 512) */
		KvPoolConfig long_cfg{768u, 2u, 1536u, KvCacheType::Q8_0, KvCacheType::Q8_0};
		CHECK(hip->alloc_state_paged(long_cfg) == 0);

		const int32_t tok = 2;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);

		/* Step pos=0: allocates block 0 -> 1 block-table H2D (4 bytes), short seq -> gqa_attention_paged */
		st->h2d_memcpy_count = 0;
		st->launch_kv_write_paged = 0;
		st->launch_gqa_paged = 0;
		st->launch_gqa_paged_splitk = 0;
		st->launch_gqa_splitk_reduce = 0;
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 0u, 1u) == 0);
		CHECK(st->h2d_memcpy_count == 1);
		CHECK(st->last_h2d_bytes == sizeof(uint32_t));
		CHECK(st->launch_kv_write_paged == 2);
		CHECK(st->launch_gqa_paged == 2);
		CHECK(st->launch_gqa_paged_splitk == 0);
		CHECK(st->launch_gqa_splitk_reduce == 0);

		/* Steps pos=1..15 (same 16-token block 0): ZERO H2D block-table copies! */
		const int h2d_after_blk0 = st->h2d_memcpy_count;
		for (uint32_t p = 1u; p < kKvBlockSize; p++) {
			CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, p, 1u) == 0);
		}
		CHECK(st->h2d_memcpy_count ==
		      h2d_after_blk0); /* 0 block-table H2D copies on steps 1..15! */
		CHECK(st->launch_gqa_paged_splitk == 0);

		/* Step pos=16 (crosses into block 1): exactly 1 dirty H2D copy of 4 bytes,
			 * and drains prior block_table_pending_ cleanly if another boundary follows immediately! */
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 16u, 1u) == 0);
		CHECK(st->h2d_memcpy_count == h2d_after_blk0 + 1);
		CHECK(st->last_h2d_bytes == sizeof(uint32_t));

		/* Step pos=32 without intervening sync() exercises drain-before-overwrite on block_table_pending_ */
		const int syncs_before_blk2 = st->event_sync_count;
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 32u, 1u) == 0);
		CHECK(st->event_sync_count == syncs_before_blk2 + 1);
		CHECK(st->h2d_memcpy_count == h2d_after_blk0 + 2);

		/* Partial failure inside sync_block_tables(): slot 0 & slot 1 both dirty,
			 * fail 2nd H2D -> drains pending async ops, keeps dirty flags, retry succeeds */
		CHECK(hip->sync() == 0);
		const BatchItem grow_both[2] = {{0u, 48u}, {1u, 0u}};
		CHECK(hip->reserve_batch_kv_blocks(grow_both, 2u) == 0);
		/* Upload batch meta once via clean call or trigger fail on 4th memcpy (2 batch meta + 1st bt ok, 2nd bt fail) */
		const int32_t toks2[2] = {2, 3};
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		CHECK(hip->sync() == 0);
		st->fail_memcpy_after =
			3; /* batch_slots ok, batch_pos ok, slot0 bt ok, slot1 bt FAILS */
		CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, grow_both, 2u) ==
		      -EIO);
		CHECK(st->pending_async_ops == 0);
		st->fail_memcpy_after = -1;
		CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, grow_both, 2u) == 0);

		/* Boundary check: pos=510 (seq_len=511 < 512) stays single-pass gqa_attention_paged */
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		st->launch_gqa_paged = 0;
		st->launch_gqa_paged_splitk = 0;
		st->launch_gqa_splitk_reduce = 0;
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 510u, 1u) == 0);
		CHECK(st->launch_gqa_paged == 2);
		CHECK(st->launch_gqa_paged_splitk == 0);
		CHECK(st->launch_gqa_splitk_reduce == 0);

		/* Long sequence pos=600 (seq_len=601 >= 512): dispatches gqa_attention_paged_splitk + gqa_splitk_reduce! */
		st->launch_gqa_paged = 0;
		st->launch_gqa_paged_splitk = 0;
		st->launch_gqa_splitk_reduce = 0;
		st->last_splitk_gz = 0u;
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 600u, 1u) == 0);
		CHECK(st->launch_gqa_paged == 0);
		CHECK(st->launch_gqa_paged_splitk == 2);
		CHECK(st->launch_gqa_splitk_reduce == 2);
		CHECK(st->last_splitk_gz >= 2u);

		/* Batched long sequence (slot 0 @ 600, slot 1 @ 600): also dispatches Split-K */
		CHECK(hip->embed_tokens(toks2, 2u) == 0);
		st->launch_gqa_paged = 0;
		st->launch_gqa_paged_splitk = 0;
		st->launch_gqa_splitk_reduce = 0;
		const BatchItem long_batch[2] = {{0u, 600u}, {1u, 600u}};
		CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, long_batch, 2u) == 0);
		CHECK(st->launch_gqa_paged == 0);
		CHECK(st->launch_gqa_paged_splitk == 2);
		CHECK(st->launch_gqa_splitk_reduce == 2);
		CHECK(st->last_splitk_gz >= 2u);

		/* splitk_max_items_ prefill fallback: n_tokens (4) > max_slots (2) at pos=512 (seq_len=516 >= 512)
			 * must fall back to single-pass gqa_attention_paged without overrunning Split-K scratch! */
		const int32_t toks4[4] = {2, 3, 4, 5};
		CHECK(hip->embed_tokens(toks4, 4u) == 0);
		st->launch_gqa_paged = 0;
		st->launch_gqa_paged_splitk = 0;
		st->launch_gqa_splitk_reduce = 0;
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 512u, 4u) == 0);
		CHECK(st->launch_gqa_paged == 2);
		CHECK(st->launch_gqa_paged_splitk == 0);
		CHECK(st->launch_gqa_splitk_reduce == 0);

		/* 12d. reserve_batch_kv_blocks & forward -ENOSPC atomicity on tight pool */
		KvPoolConfig tight_cfg{64u, 4u, 48u, KvCacheType::Q8_0,
		                       KvCacheType::Q8_0}; /* 3 blocks total */
		CHECK(hip->alloc_state_paged(tight_cfg) == 0);
		CHECK(hip->kv_pool_stats().total_blocks == 3u);
		CHECK(hip->kv_pool_stats().free_blocks == 3u);

		const std::vector<int32_t> tok20(20u, 1);
		CHECK(hip->embed_tokens(tok20.data(), 20u) == 0);
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 0u, 0u, 20u) == 0);
		CHECK(hip->kv_pool_stats().used_blocks == 2u);
		CHECK(hip->kv_pool_stats().free_blocks == 1u);

		/* Needs 2 blocks across slots 1 & 2 when only 1 block is free -> atomic -ENOSPC */
		const BatchItem oom_batch[2] = {{1u, 0u}, {2u, 0u}};
		CHECK(!hip->can_reserve_batch_kv_blocks(oom_batch, 2u));
		CHECK(hip->kv_pool_stats().used_blocks == 2u);
		CHECK(hip->kv_pool_stats().free_blocks == 1u);
		const BatchItem ok_batch[1] = {{1u, 0u}};
		CHECK(hip->can_reserve_batch_kv_blocks(ok_batch, 1u));
		CHECK(hip->kv_pool_stats().used_blocks == 2u);
		CHECK(hip->kv_pool_stats().free_blocks == 1u);
		CHECK(hip->reserve_batch_kv_blocks(oom_batch, 2u) == -ENOSPC);
		CHECK(hip->kv_pool_stats().used_blocks == 2u);
		CHECK(hip->kv_pool_stats().free_blocks == 1u);
		CHECK(hip->run_layer_range_batched(0u, q3_hd64_cfg.n_layers, oom_batch, 2u) ==
		      -ENOSPC);
		CHECK(hip->kv_pool_stats().used_blocks == 2u);
		CHECK(hip->kv_pool_stats().free_blocks == 1u);

		/* Single-slot prefill exceeding remaining capacity -> -ENOSPC without mutation */
		CHECK(hip->run_layer_range_slot(0u, q3_hd64_cfg.n_layers, 1u, 0u, 20u) == -ENOSPC);
		CHECK(hip->kv_pool_stats().used_blocks == 2u);
		CHECK(hip->kv_pool_stats().free_blocks == 1u);

		/* 12f. Paged PrefillDecode export_layer_state / import_layer_state across 2 blocks + partial slice */
		KvPoolConfig xfer_cfg{64u, 2u, 64u, KvCacheType::Q8_0, KvCacheType::Q4_0};
		CHECK(hip->alloc_state_paged(xfer_cfg) == 0);
		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		struct macrdna_metal_buf_info bi{};
		CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);

		/* Exporting unallocated blocks fails with -EINVAL */
		CHECK(hip->export_layer_state(0u, 0u, 20u, shared, 0u) == -EINVAL);

		/* Write distinctive byte pattern across 20 tokens (2 blocks) via import, then export & verify exact bytes */
		const size_t bytes_20 = hip->layer_state_bytes(0u, 20u);
		std::vector<uint8_t> pattern20(bytes_20);
		for (size_t i = 0; i < bytes_20; i++)
			pattern20[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
		std::memcpy(bi.cpu_ptr, pattern20.data(), bytes_20);
		CHECK(hip->import_layer_state(0u, 0u, 20u, shared, 0u) == 0);
		CHECK(hip->kv_pool_stats().used_blocks == 2u);

		std::memset(bi.cpu_ptr, 0, bytes_20);
		CHECK(hip->export_layer_state(0u, 0u, 20u, shared, 0u) == 0);
		CHECK(std::memcmp(bi.cpu_ptr, pattern20.data(), bytes_20) == 0);

		/* Unaligned partial-block import [5..20) must preserve tokens [0..5) in block 0! */
		const size_t bytes_15 = hip->layer_state_bytes(0u, 15u);
		std::vector<uint8_t> patch15(bytes_15, 0xA5u);
		std::memcpy(bi.cpu_ptr, patch15.data(), bytes_15);
		CHECK(hip->import_layer_state(0u, 5u, 15u, shared, 0u) == 0);

		std::memset(bi.cpu_ptr, 0, bytes_20);
		CHECK(hip->export_layer_state(0u, 0u, 20u, shared, 0u) == 0);
		const size_t k_tok_bytes =
			q3_hd64_cfg.n_kv_heads * kv_row_bytes(KvCacheType::Q8_0, 64u);
		const size_t v_tok_bytes =
			q3_hd64_cfg.n_kv_heads * kv_row_bytes(KvCacheType::Q4_0, 64u);
		const auto *exp_ptr = static_cast<const uint8_t *>(bi.cpu_ptr);
		/* Tokens 0..4 preserved identically; tokens 5..19 updated to 0xA5 */
		CHECK(std::memcmp(exp_ptr, pattern20.data(), 5u * k_tok_bytes) == 0);
		for (size_t i = 5u * k_tok_bytes; i < 20u * k_tok_bytes; i++)
			CHECK(exp_ptr[i] == 0xA5u);
		const uint8_t *exp_v = exp_ptr + 20u * k_tok_bytes;
		const uint8_t *pat_v = pattern20.data() + 20u * k_tok_bytes;
		CHECK(std::memcmp(exp_v, pat_v, 5u * v_tok_bytes) == 0);
		for (size_t i = 5u * v_tok_bytes; i < 20u * v_tok_bytes; i++)
			CHECK(exp_v[i] == 0xA5u);

		/* Mid-transfer fail_memcpy_after inside import_layer_state drains pending async ops cleanly
			 * on both full-block [0..20) and unaligned partial-block scatter [5..20) paths */
		std::memcpy(bi.cpu_ptr, pattern20.data(), bytes_20);
		st->fail_memcpy_after = 1; /* block 0 K succeeds, block 0 V fails */
		CHECK(hip->import_layer_state(0u, 0u, 20u, shared, 0u) == -EIO);
		st->fail_memcpy_after = -1;
		CHECK(st->pending_async_ops == 0);

		std::memcpy(bi.cpu_ptr, patch15.data(), bytes_15);
		st->fail_memcpy_after = 1; /* partial block head 0 K succeeds, head 0 V fails */
		CHECK(hip->import_layer_state(0u, 5u, 15u, shared, 0u) == -EIO);
		st->fail_memcpy_after = -1;
		CHECK(st->pending_async_ops == 0);

		/* CoW write-guard on import_layer_state: committed block 0 cannot be overwritten */
		std::vector<int32_t> commit16(16u, 7);
		CHECK(hip->commit_full_kv_blocks(0u, commit16.data(), 0u, 16u) == 0);
		CHECK(hip->import_layer_state(0u, 0u, 16u, shared, 0u) == -EINVAL);
		CHECK(hip->import_layer_state(0u, 5u, 15u, shared, 0u) == -EINVAL);
		/* Uncommitted block 1 [16..20) remains writable */
		CHECK(hip->import_layer_state(0u, 16u, 4u, shared, 0u) == 0);

		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
	}
	CHECK(get_state()->active_allocs == 0);
}

} /* namespace cinder::hip_mock_test */
