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

void run_core_multislot_tests(const HipMockContext &ctx)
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

	/* 10. Stage 2b.2 MoE expert-split, history ring, native MTP, 4-byte wire_f32 guard, & standalone qwen4exp MTP */
	{
		TempFile moe_tf;
		write_minimal_qwen35moe_gguf(moe_tf);
		GgufFile moe_gguf;
		ModelConfig moe_cfg;
		CHECK(moe_gguf.open(moe_tf.path) == 0);
		CHECK(moe_gguf.parse_model_config(moe_cfg) == 0);

		auto hip_trunk = create_hip_backend(mock_lib_path, elf_hsaco.path);
		auto hip_worker = create_hip_backend(mock_lib_path, elf_hsaco.path);
		CHECK(hip_trunk != nullptr && hip_worker != nullptr);

		ExpertSlice trunk_sl{};
		trunk_sl.exp_start = 2u;
		trunk_sl.exp_end = moe_cfg.n_experts;
		trunk_sl.load_mtp = true;
		CHECK(hip_trunk->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true, true,
		                            trunk_sl) == 0);
		CHECK(hip_trunk->alloc_state(32u) == 0);

		ExpertSlice worker_sl{};
		worker_sl.exp_start = 0u;
		worker_sl.exp_end = 2u;
		worker_sl.experts_only = true;
		CHECK(hip_worker->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, false, false,
		                             worker_sl) == 0);
		CHECK(hip_worker->alloc_state(32u) == 0);

		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, hip_trunk->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);

		/* 4-byte wire_f32 alignment check rejects unaligned byte offsets */
		const int32_t toks[2] = {1, 2};
		CHECK(hip_trunk->embed_tokens(toks, 2u) == 0);
		uint32_t remote_active = 0u;
		CHECK(hip_trunk->run_layer_split_moe_begin(0u, 0u, 2u, 0u, 2u, shared, 2u, 4096u,
		                                           true, &remote_active) == -EINVAL);
		CHECK(hip_trunk->run_layer_split_moe_begin(0u, 0u, 2u, 0u, 2u, shared, 0u, 4096u,
		                                           true, &remote_active) == 0);
		CHECK(hip_trunk->run_layer_split_moe_local(0u, 2u) == 0);
		CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 2u, true, true) ==
		      -EINVAL);
		CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 8192u, false, true) ==
		      0);

		/* Worker unaligned wire_f32 rejected; valid route header executes cleanly */
		struct macrdna_metal_buf_info bi{};
		CHECK(macrdna_metal_buf_get_info(shared, &bi) == 0);
		MoeRouteHeader hdr{};
		hdr.n_tokens = 2u;
		hdr.top_k = moe_cfg.n_experts_used;
		std::memcpy(static_cast<uint8_t *>(bi.cpu_ptr) + 4096u, &hdr, sizeof(hdr));
		CHECK(hip_worker->run_moe_experts_from_shared(0u, 2u, shared, 2u, 4096u, 8192u,
		                                              true) == -EINVAL);
		CHECK(hip_worker->run_moe_experts_from_shared(0u, 2u, shared, 0u, 4096u, 8192u,
		                                              true) == 0);

		/* History mode & MTP export/step (batched -> chained) */
		CHECK(hip_trunk->set_recurrent_history_mode(true, 4u) == 0);
		CHECK(hip_trunk->commit_recurrent_slot(0u) == 0);
		CHECK(hip_trunk->set_recurrent_history_mode(false, 0u) == 0);

		CHECK(hip_trunk->export_mtp_hidden(shared, 2u, 1u, true) == -EINVAL);
		CHECK(hip_trunk->export_mtp_hidden(shared, 0u, 2u, true) == 0);
		CHECK(hip_trunk->run_mtp_step(toks, 0u, 2u, shared, 0u, true, nullptr) == 0);
		std::vector<float> logits(moe_cfg.vocab_size, 0.0f);
		const int32_t dec_tok = 3;
		CHECK(hip_trunk->run_mtp_step(&dec_tok, 2u, 1u, nullptr, 0u, true, logits.data()) ==
		      0);

		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);

		/* Standalone qwen4exp MTP: output_norm fallback succeeds; malformed output_hc_norm returns -EINVAL;
		 * oversized standalone MTP head_dim rejected by post-load LDS check */
		TempFile q4_ok_tf;
		write_minimal_qwen4exp_mtp_gguf(q4_ok_tf, /*bad_hc_head_norm=*/false);
		GgufFile q4_ok_gguf;
		ModelConfig q4_ok_cfg;
		CHECK(q4_ok_gguf.open(q4_ok_tf.path) == 0);
		CHECK(q4_ok_gguf.parse_model_config(q4_ok_cfg) == 0);
		ExpertSlice mtp_only{};
		mtp_only.load_mtp = true;
		CHECK(hip_trunk->load_model(q4_ok_gguf, q4_ok_cfg, 0u, 0u, true, true, mtp_only) ==
		      0);

		TempFile q4_bad_hc_tf;
		write_minimal_qwen4exp_mtp_gguf(q4_bad_hc_tf, /*bad_hc_head_norm=*/true);
		GgufFile q4_bad_hc_gguf;
		ModelConfig q4_bad_hc_cfg;
		CHECK(q4_bad_hc_gguf.open(q4_bad_hc_tf.path) == 0);
		CHECK(q4_bad_hc_gguf.parse_model_config(q4_bad_hc_cfg) == 0);
		CHECK(hip_trunk->load_model(q4_bad_hc_gguf, q4_bad_hc_cfg, 0u, 0u, true, true,
		                            mtp_only) == -EINVAL);

		TempFile q4_lds_tf;
		write_minimal_qwen4exp_mtp_gguf(q4_lds_tf, /*bad_hc_head_norm=*/false,
		                                /*hd=*/4100u);
		GgufFile q4_lds_gguf;
		ModelConfig q4_lds_cfg;
		CHECK(q4_lds_gguf.open(q4_lds_tf.path) == 0);
		CHECK(q4_lds_gguf.parse_model_config(q4_lds_cfg) == 0);
		CHECK(hip_trunk->load_model(q4_lds_gguf, q4_lds_cfg, 0u, 0u, true, true,
		                            mtp_only) == -EINVAL);
	}

	/* 11. Stage 2b.3b multi-slot state, batched decode, upload_batch_meta caching/partial-fail, & slot snapshots */
	{
		/* 11a. init() OOM on dummy_buf_ (alloc #1, after EXL3 optional scratch #0),
		 *      batch_slots_buf_ (alloc #2), and batch_positions_buf_ (alloc #3) */
		for (int fail_idx : {1, 2, 3}) {
			reset_state();
			get_state()->fail_malloc_after = fail_idx;
			CHECK(create_hip_backend(mock_lib_path, elf_hsaco.path) == nullptr);
			CHECK(get_state()->active_allocs == 0);
		}
		get_state()->fail_malloc_after = -1;
		/* 11b. Qwen3.5 hybrid (LinearAttention + FullAttention): alloc_state_slots, batch_meta, snapshots */
		TempFile q35_tf;
		write_minimal_qwen35_gguf(q35_tf);
		GgufFile q35_gguf;
		ModelConfig q35_cfg;
		CHECK(q35_gguf.open(q35_tf.path) == 0);
		CHECK(q35_gguf.parse_model_config(q35_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			CHECK(hip->max_slots() == 1u); /* contract: >= 1 before alloc_state_slots */

			CHECK(hip->load_model(q35_gguf, q35_cfg, 0u, q35_cfg.n_layers, true,
			                      true) == 0);
			CHECK(hip->max_slots() == 1u);

			/* Validation of alloc_state_slots() bounds */
			CHECK(hip->alloc_state_slots(0u, 4u) == -EINVAL);
			CHECK(hip->alloc_state_slots(32u, 0u) == -EINVAL);
			CHECK(hip->alloc_state_slots(32u, kMaxBatchSlots + 1u) == -EINVAL);

			/* Mid-way OOM during multi-slot alloc_state_slots() drains async memsets before hipFree */
			mock_hip_state *st = get_state();
			st->free_while_async_pending = 0;
			st->fail_malloc_after = 2;
			CHECK(hip->alloc_state_slots(32u, 4u) == -ENOMEM);
			CHECK(st->free_while_async_pending == 0);
			CHECK(hip->max_slots() == 1u); /* rolled back cleanly */
			st->fail_malloc_after = -1;

			/* Allocate 4 slots cleanly */
			CHECK(hip->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip->max_slots() == 4u);

			/* Contract checks: set_ple_tokens_* on non-PLE model still validate null/zero */
			const int32_t ple_toks[2] = {1, 2};
			const BatchItem ple_items[2] = {{0u, 0u}, {2u, 0u}};
			CHECK(hip->set_ple_tokens_slot(0u, nullptr, 0u, 0u) == 0);
			CHECK(hip->set_ple_tokens_slot(0u, nullptr, 0u, 1u) == -EINVAL);
			CHECK(hip->set_ple_tokens_slot(0u, ple_toks, 0u, 2u) == 0);
			CHECK(hip->set_ple_tokens_batched(nullptr, nullptr, 0u) == 0);
			CHECK(hip->set_ple_tokens_batched(nullptr, ple_toks, 1u) == -EINVAL);
			CHECK(hip->set_ple_tokens_batched(ple_items, nullptr, 1u) == -EINVAL);
			CHECK(hip->set_ple_tokens_batched(ple_items, ple_toks, 2u) == 0);

			/* Single-slot run_layer_range_slot() across LinearAttention + FullAttention */
			const int32_t toks2[2] = {1, 2};
			CHECK(hip->embed_tokens(toks2, 2u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_cfg.n_layers, 0u, 0u, 2u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_cfg.n_layers, 2u, 0u, 2u) == 0);
			CHECK(hip->run_layer_range_slot(0u, q35_cfg.n_layers, 4u, 0u, 2u) ==
			      -EINVAL);

			/* Batched negative & edge contract checks */
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, nullptr, 0u) == 0);
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, nullptr, 1u) ==
			      -EINVAL);
			const BatchItem dup_items[2] = {{1u, 0u}, {1u, 1u}};
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, dup_items, 2u) ==
			      -EINVAL);
			const BatchItem oob_slot_items[2] = {{0u, 0u}, {4u, 0u}};
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, oob_slot_items,
			                                   2u) == -EINVAL);
			const BatchItem oob_pos_items[2] = {{0u, 0u}, {2u, 32u}};
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, oob_pos_items,
			                                   2u) == -EINVAL);

			/* Back-to-back run_layer_range_batched():
			 * 1) First call uploads batch_slots + batch_positions (2 memcpys).
			 * 2) Identical metadata on next layer range hits cache (0 extra memcpys, 0 extra syncs).
			 * 3) Changed metadata drains batch_meta_pending_ via sync() before mutating host_batch_*! */
			const BatchItem items_a[2] = {{0u, 2u}, {2u, 2u}};
			const int mc_before_a0 = st->memcpy_count;
			CHECK(hip->run_layer_range_batched(0u, 1u, items_a, 2u) == 0);
			CHECK(st->memcpy_count == mc_before_a0 + 2);

			const int mc_before_a1 = st->memcpy_count;
			const int sync_before_a1 = st->event_sync_count;
			CHECK(hip->run_layer_range_batched(1u, 2u, items_a, 2u) == 0);
			CHECK(st->memcpy_count == mc_before_a1);
			CHECK(st->event_sync_count == sync_before_a1);

			const BatchItem items_b[2] = {{0u, 3u}, {2u, 3u}};
			const int mc_before_b = st->memcpy_count;
			const int sync_before_b = st->event_sync_count;
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_b, 2u) == 0);
			CHECK(st->event_sync_count ==
			      sync_before_b + 1); /* drained batch_meta_pending_ */
			CHECK(st->memcpy_count == mc_before_b + 2);

			/* Failure on 1st memcpy_async inside upload_batch_meta() (fail_memcpy_after = 0)
			 * drains any prior pending batch metadata and leaves pending_async_ops == 0 */
			const BatchItem items_c0[2] = {{1u, 1u}, {3u, 0u}};
			st->fail_memcpy_after = 0; /* slots H2D fails immediately */
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c0, 2u) ==
			      -EIO);
			CHECK(st->pending_async_ops == 0);
			st->fail_memcpy_after = -1;

			/* Cache was invalidated so retry uploads both batch-meta buffers (2 H2D) plus
			 * dirty block-table entries for newly allocated slots 1 & 3 (2 H2D) */
			const int mc_before_retry0 = st->memcpy_count;
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c0, 2u) ==
			      0);
			CHECK(st->memcpy_count == mc_before_retry0 + 4);

			/* Partial failure inside upload_batch_meta(): 1st memcpy_async succeeds,
			 * 2nd memcpy_async fails -> MUST sync() before returning so pending_async_ops == 0! */
			const BatchItem items_c[2] = {{1u, 0u}, {3u, 1u}};
			CHECK(hip->sync() == 0);
			st->fail_memcpy_after = 1; /* slots H2D succeeds, positions H2D fails */
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c, 2u) ==
			      -EIO);
			CHECK(st->pending_async_ops == 0); /* drained before returning! */
			st->fail_memcpy_after = -1;

			/* Cache was invalidated on partial failure so retry uploads both buffers and succeeds */
			const int mc_before_retry = st->memcpy_count;
			CHECK(hip->run_layer_range_batched(0u, q35_cfg.n_layers, items_c, 2u) == 0);
			CHECK(st->memcpy_count == mc_before_retry + 2);

			/* Dense-layer (!lw.is_moe) split-MoE begin returns 0 and zeros out_remote_active */
			{
				macrdna_metal_ctx_t *dmctx = nullptr;
				macrdna_metal_buf_t *dshared = nullptr;
				CHECK(macrdna_metal_ctx_create(&dmctx) == 0);
				CHECK(macrdna_metal_hip_alloc(dmctx, hip->hip_alloc_fns(), 65536u,
				                              MACRDNA_METAL_FLAG_ALLOW_STAGED,
				                              &dshared) == 0);

				uint32_t dense_remote = 77u;
				CHECK(hip->run_layer_split_moe_begin_slot(0u, 2u, 2u, 2u, 0u, 2u,
				                                          dshared, 0u, 4096u, true,
				                                          &dense_remote) == 0);
				CHECK(dense_remote == 0u);

				dense_remote = 88u;
				const BatchItem dense_split_items[2] = {{0u, 4u}, {2u, 4u}};
				CHECK(hip->run_layer_split_moe_begin_batched(
					      1u, dense_split_items, 2u, 0u, 2u, dshared, 0u, 4096u,
					      true, &dense_remote) == 0);
				CHECK(dense_remote == 0u);

				CHECK(macrdna_metal_buf_destroy(dshared) == 0);
				macrdna_metal_ctx_destroy(dmctx);
			}

			/* Slot-specific capture & restore on slot 0 and slot 2 (Linear + FullAttention) */
			StateSnapshot snap0, snap2;
			CHECK(hip->capture_state_snapshot_slot(4u, 2u, 0u, snap0) == -EINVAL);
			CHECK(hip->capture_state_snapshot_slot(0u, 2u, 0u, snap0) == 0);
			CHECK(!snap0.empty());
			CHECK(hip->capture_state_snapshot_slot(2u, 2u, 0u, snap2) == 0);
			CHECK(!snap2.empty());

			CHECK(hip->restore_state_snapshot_slot(4u, snap0) == -EINVAL);
			CHECK(hip->restore_state_snapshot_slot(0u, snap0) == 0);
			CHECK(hip->restore_state_snapshot_slot(2u, snap2) == 0);

			/* Truncated snapshot payload must fail BEFORE reset_slot() (zero memsets/memcpys) */
			StateSnapshot trunc_snap2 = snap2;
			trunc_snap2.payload.pop_back();
			const int memset_before_trunc = st->memset_count;
			const int memcpy_before_trunc = st->memcpy_count;
			CHECK(hip->restore_state_snapshot_slot(2u, trunc_snap2) == -EINVAL);
			CHECK(st->memset_count == memset_before_trunc);
			CHECK(st->memcpy_count == memcpy_before_trunc);

			/* Partial copy failure during capture_state_snapshot_slot drains async ops */
			StateSnapshot bad_snap;
			st->fail_memcpy_after = 1;
			CHECK(hip->capture_state_snapshot_slot(2u, 2u, 0u, bad_snap) == -EIO);
			CHECK(bad_snap.empty());
			CHECK(st->pending_async_ops == 0);
			st->fail_memcpy_after = -1;

			/* Partial copy failure during restore_state_snapshot_slot drains async ops */
			st->fail_memcpy_after = 1;
			CHECK(hip->restore_state_snapshot_slot(2u, snap2) == -EIO);
			CHECK(st->pending_async_ops == 0);
			st->fail_memcpy_after = -1;

			/* Recurrent history mode enabled before load_model() is reset on reload,
			 * while enabling before alloc_state_slots() preserves & allocates buffers */
			CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
			CHECK(hip->commit_recurrent_slot(0u) == 0);
			CHECK(hip->load_model(q35_gguf, q35_cfg, 0u, q35_cfg.n_layers, true,
			                      true) == 0);
			CHECK(hip->commit_recurrent_slot(0u) == -EINVAL);
			CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
			CHECK(hip->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip->commit_recurrent_slot(0u) == 0);
		}
		CHECK(get_state()->active_allocs == 0);

		/* 11c. MoE split-begin batched + reset_slot(0) vs reset_slot(2) vs OOB + mtp_h_tokens_ clearing */
		TempFile moe_tf;
		write_minimal_qwen35moe_gguf(moe_tf);
		GgufFile moe_gguf;
		ModelConfig moe_cfg;
		CHECK(moe_gguf.open(moe_tf.path) == 0);
		CHECK(moe_gguf.parse_model_config(moe_cfg) == 0);

		reset_state();
		{
			auto hip_trunk = create_hip_backend(mock_lib_path, elf_hsaco.path);
			auto hip_worker = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip_trunk != nullptr && hip_worker != nullptr);

			ExpertSlice trunk_sl{};
			trunk_sl.exp_start = 2u;
			trunk_sl.exp_end = moe_cfg.n_experts;
			trunk_sl.load_mtp = true;
			CHECK(hip_trunk->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, true,
			                            true, trunk_sl) == 0);
			CHECK(hip_trunk->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip_trunk->max_slots() == 4u);

			ExpertSlice worker_sl{};
			worker_sl.exp_start = 0u;
			worker_sl.exp_end = 2u;
			worker_sl.experts_only = true;
			CHECK(hip_worker->load_model(moe_gguf, moe_cfg, 0u, moe_cfg.n_layers, false,
			                             false, worker_sl) == 0);
			CHECK(hip_worker->alloc_state_slots(32u, 4u) == 0);
			CHECK(hip_worker->max_slots() == 4u);

			/* Experts-only snapshot capture/restore on non-zero slot */
			StateSnapshot wsnap;
			CHECK(hip_worker->capture_state_snapshot_slot(2u, 2u, 0u, wsnap) == 0);
			CHECK(hip_worker->restore_state_snapshot_slot(2u, wsnap) == 0);

			macrdna_metal_ctx_t *mctx = nullptr;
			macrdna_metal_buf_t *shared = nullptr;
			CHECK(macrdna_metal_ctx_create(&mctx) == 0);
			CHECK(macrdna_metal_hip_alloc(mctx, hip_trunk->hip_alloc_fns(), 65536u,
			                              MACRDNA_METAL_FLAG_ALLOW_STAGED,
			                              &shared) == 0);

			const int32_t toks[2] = {1, 2};
			CHECK(hip_trunk->embed_tokens(toks, 2u) == 0);

			/* run_layer_split_moe_begin_batched: n_items == 0 no-op zeros out_remote_active */
			uint32_t remote_active = 99u;
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(0u, nullptr, 0u, 0u, 2u,
			                                                   shared, 0u, 4096u, true,
			                                                   &remote_active) == 0);
			CHECK(remote_active == 0u);

			/* Rejects duplicate slot_id and OOB slot/pos */
			const BatchItem dup_moe[2] = {{2u, 0u}, {2u, 1u}};
			const BatchItem oob_moe[2] = {{0u, 0u}, {4u, 0u}};
			const BatchItem pos_moe[2] = {{0u, 0u}, {2u, 32u}};
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, dup_moe, 2u, 0u, 2u, shared, 0u, 4096u, true,
				      &remote_active) == -EINVAL);
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, oob_moe, 2u, 0u, 2u, shared, 0u, 4096u, true,
				      &remote_active) == -EINVAL);
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, pos_moe, 2u, 0u, 2u, shared, 0u, 4096u, true,
				      &remote_active) == -EINVAL);

			/* Valid split-MoE single-slot (slot 2) and batched (slots 0 & 2) */
			CHECK(hip_trunk->run_layer_split_moe_begin_slot(0u, 2u, 0u, 2u, 0u, 2u,
			                                                shared, 0u, 4096u, true,
			                                                &remote_active) == 0);
			CHECK(hip_trunk->run_layer_split_moe_local(0u, 2u) == 0);
			CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 8192u, false,
			                                            true) == 0);

			const BatchItem moe_batch[2] = {{0u, 0u}, {2u, 2u}};
			CHECK(hip_trunk->run_layer_split_moe_begin_batched(
				      0u, moe_batch, 2u, 0u, 2u, shared, 0u, 4096u, true,
				      &remote_active) == 0);
			CHECK(hip_trunk->run_layer_split_moe_local(0u, 2u) == 0);
			CHECK(hip_trunk->run_layer_split_moe_finish(0u, 2u, shared, 8192u, false,
			                                            true) == 0);

			/* reset_slot(2u) and OOB reset_slot(99u) must NOT clear slot-0 MTP state,
			 * while reset_slot(0u) MUST clear mtp_h_tokens_ so chained run_mtp_step fails */
			CHECK(hip_trunk->export_mtp_hidden(shared, 0u, 2u, true) == 0);
			CHECK(hip_trunk->run_mtp_step(toks, 0u, 2u, shared, 0u, true, nullptr) ==
			      0);
			std::vector<float> logits(moe_cfg.vocab_size, 0.0f);
			const int32_t dec_tok = 3;

			hip_trunk->reset_slot(2u);
			hip_trunk->reset_slot(99u); /* OOB no-op */
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 2u, 1u, nullptr, 0u, true,
			                              logits.data()) == 0);

			/* Truncated slot-0 snapshot must NOT reset slot 0 or clear active mtp_h_tokens_ */
			StateSnapshot moe_snap0;
			CHECK(hip_trunk->capture_state_snapshot_slot(0u, 2u, 2u, moe_snap0) == 0);
			CHECK(moe_snap0.mtp_seq_len == 2u);
			StateSnapshot trunc_moe_snap0 = moe_snap0;
			trunc_moe_snap0.payload.pop_back();
			mock_hip_state *mst = get_state();
			const int memset_before_moe_trunc = mst->memset_count;
			const int memcpy_before_moe_trunc = mst->memcpy_count;
			CHECK(hip_trunk->restore_state_snapshot_slot(0u, trunc_moe_snap0) ==
			      -EINVAL);
			CHECK(mst->memset_count == memset_before_moe_trunc);
			CHECK(mst->memcpy_count == memcpy_before_moe_trunc);
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 3u, 1u, nullptr, 0u, true,
			                              logits.data()) == 0);

			/* Cross-slot restore: restoring slot-0 snapshot (with mtp_seq_len > 0) into slot 2
			 * skips MTP KV bytes (only 2 main-layer KV memcpys) and preserves slot-0 mtp_h_tokens_ */
			const int memcpy_before_xslot = mst->memcpy_count;
			CHECK(hip_trunk->restore_state_snapshot_slot(2u, moe_snap0) == 0);
			CHECK(mst->memcpy_count == memcpy_before_xslot + 2);
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 4u, 1u, nullptr, 0u, true,
			                              logits.data()) == 0);

			hip_trunk->reset_slot(0u);
			CHECK(hip_trunk->run_mtp_step(&dec_tok, 5u, 1u, nullptr, 0u, true,
			                              logits.data()) == -EINVAL);

			CHECK(macrdna_metal_buf_destroy(shared) == 0);
			macrdna_metal_ctx_destroy(mctx);
		}
		CHECK(get_state()->active_allocs == 0);

		/* 11d. Batched PLE (mHC + single-stream conv1d) + QSA (dense & mixed dense/sparse) mock dispatch */
		TempFile q4_ple_tf;
		write_minimal_qwen4exp_ple_qsa_gguf(q4_ple_tf);
		GgufFile q4_ple_gguf;
		ModelConfig q4_ple_cfg;
		CHECK(q4_ple_gguf.open(q4_ple_tf.path) == 0);
		CHECK(q4_ple_gguf.parse_model_config(q4_ple_cfg) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, elf_hsaco.path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(q4_ple_gguf, q4_ple_cfg, 0u, q4_ple_cfg.n_layers,
			                      true, true) == 0);
			CHECK(hip->alloc_state_slots(32u, 4u) == 0);

			const int32_t ple_toks[2] = {4, 7};
			const BatchItem bad_ple[2] = {{0u, 0u}, {4u, 0u}};
			CHECK(hip->set_ple_tokens_batched(bad_ple, ple_toks, 2u) == -EINVAL);
			CHECK(hip->set_ple_tokens_slot(0u, ple_toks, 0u, 2u) == 0);
			CHECK(hip->set_ple_tokens_slot(2u, ple_toks, 0u, 2u) == 0);

			/* Dense-only QSA batch (pos <= indexer_top_k=2) + single-stream PLE mhc_mean_collapse */
			const BatchItem dense_batch[2] = {{0u, 0u}, {2u, 1u}};
			CHECK(hip->set_ple_tokens_batched(dense_batch, ple_toks, 2u) == 0);
			CHECK(hip->embed_tokens(ple_toks, 2u) == 0);
			CHECK(hip->run_layer_range_batched(0u, q4_ple_cfg.n_layers, dense_batch,
			                                   2u) == 0);

			/* Mixed dense + sparse QSA batch (slot 0 pos=1 -> dense, slot 2 pos=4 -> sparse > top_k=2) */
			const BatchItem mixed_batch[2] = {{0u, 1u}, {2u, 4u}};
			CHECK(hip->set_ple_tokens_batched(mixed_batch, ple_toks, 2u) == 0);
			CHECK(hip->embed_tokens(ple_toks, 2u) == 0);
			CHECK(hip->run_layer_range_batched(0u, q4_ple_cfg.n_layers, mixed_batch,
			                                   2u) == 0);

			/* PLE + QSA cross-slot snapshot capture, restore (re-pools QSA), & truncated non-corruption */
			StateSnapshot q4_snap2;
			CHECK(hip->capture_state_snapshot_slot(2u, 4u, 0u, q4_snap2) == 0);
			CHECK(!q4_snap2.empty());
			CHECK(q4_snap2.ple_tail_tokens.size() == 4u);
			CHECK(hip->restore_state_snapshot_slot(2u, q4_snap2) == 0);

			StateSnapshot q4_trunc = q4_snap2;
			q4_trunc.payload.pop_back();
			mock_hip_state *qst = get_state();
			const int memset_before_q4 = qst->memset_count;
			const int memcpy_before_q4 = qst->memcpy_count;
			CHECK(hip->restore_state_snapshot_slot(2u, q4_trunc) == -EINVAL);
			CHECK(qst->memset_count == memset_before_q4);
			CHECK(qst->memcpy_count == memcpy_before_q4);

			/* Kernel launch failure inside run_qsa_pool_range() during restore drains async ops */
			qst->fail_launch_after = 0;
			CHECK(hip->restore_state_snapshot_slot(2u, q4_snap2) == -EIO);
			CHECK(qst->pending_async_ops == 0);
			qst->fail_launch_after = -1;
		}
	}
}

} /* namespace cinder::hip_mock_test */
