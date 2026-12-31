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
#include "backend/hip_mock/hip_mock_glm5_helpers.h"

namespace cinder::hip_mock_test
{

/*
 * Glm5Next on the mock device. Kernels never execute, so the assertions pin the dispatch: which kernels launch with which
 * geometry and arguments for prefill / decode / batched decode / history / snapshots / MTP, the clamped per-expert MoE
 * grouping (the router outputs are poked into the mock device memory), state sizing and allocation-failure rollback.
 */
void test_hip_glm5(const std::string &mock_lib_path, const std::string &hsaco_path,
                   mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	auto set_sig = reinterpret_cast<int (*)(const char *, const char *)>(
		dlsym(mock, "mock_hip_set_signature"));
	CHECK(function_name != nullptr && set_sig != nullptr);
	/* Launch-argument layouts asserted below: p pointer, u uint32_t, f float, in kernel parameter order. */
	static const struct {
		const char *name;
		const char *sig;
	} kSigs[] = {
		{"moe_router_noaux_tc", "ppppuuuuuuuuf"},
		{"mla_kv_commit", "ppppppuuuuuuuuuuuf"},
		{"mla_decode_splitk_p1", "ppppppppuuuuuuuuuuuuuuf"},
		{"mla_swiglu_limit", "pppuf"},
		{"glm5_hc_mix_dot", "ppppuuu"},
		{"glm5_hc_pre", "ppppppppuuuuff"},
		{"glm5_hc_post", "pppuuu"},
		{"kda_decay_gate", "ppppuuuf"},
		{"kda_conv_silu", "ppppppuuuuuuuuu"},
		{"kda_decode_step", "pppppppppuuuuuuuuffu"},
		{"kda_chunk_wy_prep", "pppppppppppuuuuff"},
		{"kda_chunk_wy_state", "ppppppppuuuuuu"},
		{"kda_o_norm_gate", "pppuuuf"},
		{"dsa_k_norm_rope_commit", "ppppppppuuuuuuuuuuf"},
		{"dsa_kpool_compress", "pppuuuu"},
		{"dsa_index_score", "ppppppuuuuuuuuuuf"},
		{"dsa_topk_select", "ppppuuuuuu"},
		{"mla_decode_sparse_splitk_p1", "ppppppppppuuuuuuuuuuuuuuuuf"},
		{"mla_decode_sparse_splitk_p2", "pppuuuuu"},
		{"glm5_moe_gather_rows", "pppuu"},
		{"glm5_moe_scatter_add", "ppppuu"},
		{"glm5_swiglu_limit_fused", "ppuuf"},
	};
	for (const auto &e : kSigs)
		CHECK(set_sig(e.name, e.sig) == 0);

	const Glm5HipSpec spec;
	TempDir td("glm5");
	CHECK(!td.path.empty());
	write_glm5_hip_checkpoint(td.path, spec);
	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(td.path.string(), store, &err) == 0);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0);
	CHECK(cfg.is_glm5());
	CHECK_EQ(cfg.n_layers, 4);
	const unsigned H = cfg.n_heads;
	std::vector<int32_t> toks(128u);
	for (size_t i = 0u; i < toks.size(); i++)
		toks[i] = static_cast<int32_t>((i * 7u + 1u) % spec.vocab);
	ExpertSlice mtp_slice{};
	mtp_slice.load_mtp = true;
	const size_t kv_row_bytes = static_cast<size_t>(cfg.mla.kv_row_elems()) * sizeof(uint16_t);
	const size_t idx_row_bytes =
		static_cast<size_t>(2u) * cfg.glm5.dsa.head_dim * sizeof(float);
	const size_t kda_bytes =
		(cfg.glm5.kda.conv_state_elems() + cfg.glm5.kda.delta_state_elems()) *
		sizeof(float);

	/* 1. Every Glm5Next kernel symbol is required: a missing one fails creation with the module unloaded. */
	static const char *const kGlm5Kernels[] = {
		"glm5_hc_mix_dot",
		"glm5_hc_pre",
		"glm5_hc_post",
		"kda_decay_gate",
		"kda_conv_silu",
		"kda_decode_step",
		"kda_chunk_wy_prep",
		"kda_chunk_wy_state",
		"kda_o_norm_gate",
		"dsa_k_norm_rope_commit",
		"dsa_kpool_compress",
		"dsa_index_score",
		"dsa_topk_select",
		"mla_decode_sparse_splitk_p1",
		"mla_decode_sparse_splitk_p2",
		"glm5_moe_gather_rows",
		"glm5_moe_scatter_add",
		"glm5_swiglu_limit_fused",
	};
	reset_state();
	std::vector<int> fn_slots;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		for (const char *want : kGlm5Kernels) {
			int found = -1;
			for (int i = 0; i < get_state()->get_fn_calls; i++) {
				if (std::strcmp(function_name(i), want) == 0)
					found = i;
			}
			CHECK(found >= 0);
			fn_slots.push_back(found);
		}
	}
	for (int slot : fn_slots) {
		reset_state();
		get_state()->fail_get_fn_index = slot;
		CHECK(create_hip_backend(mock_lib_path, hsaco_path) == nullptr);
		CHECK_EQ(get_state()->module_unload_count, 1);
		CHECK_EQ(get_state()->active_allocs, 0);
	}

	/* 2. Dispatch of the three layer kinds, the clamped experts, batched decode, snapshots and snapshot restore. */
	reset_state();
	int total_mallocs = 0;
	int total_h2d = 0;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		/* DFlash2 taps are only defined for plain trunks and the Qwen4Exp mHC variant: a GLM-5 mHC trunk is refused. */
		CHECK(hip->set_hidden_tap_layers({0u, 1u}) == -ENOTSUP);
		mock_hip_state *st = get_state();

		/* 80-token prefill of slot 0: mHC around all 8 sublayers; chunked WY KDA; DSA with the first 65 tokens dense
		 * (every block selected) and the 15 later ones through the indexer / top-k / sparse Split-K attention. */
		CHECK(hip->embed_tokens(toks.data(), 80u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 80u) == 0);
		CHECK(s1b_all_launches(st, "glm5_hc_mix_dot", 8, 24u, 80u, 256u));
		CHECK_EQ(s1b_count(st, "glm5_hc_pre"), 8);
		CHECK_EQ(s1b_count(st, "glm5_hc_post"), 8);
		CHECK(s1b_all_launches(st, "kda_chunk_wy_prep", 2, 3u, spec.kh, 256u));
		CHECK(s1b_all_launches(st, "kda_chunk_wy_state", 2, spec.kh, (spec.kd + 15u) / 16u,
		                       128u));
		CHECK_EQ(s1b_count(st, "kda_decode_step"), 0);
		CHECK_EQ(s1b_count(st, "kda_decay_gate"), 2);
		CHECK_EQ(s1b_count(st, "kda_conv_silu"), 2);
		CHECK_EQ(s1b_count(st, "kda_o_norm_gate"), 2);
		CHECK(s1b_all_launches(st, "dsa_k_norm_rope_commit", 2, 80u, 1u, 256u));
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 40u, 1u, 256u));
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 2);
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 1u, 15u, 256u));
		CHECK(s1b_all_launches(st, "dsa_topk_select", 2, 15u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_decode_sparse_splitk_p2", 2, H, 15u, 128u));
		CHECK(s1b_all_launches(st, "moe_router_noaux_tc", 2, 80u, 1u, 128u));
		const mock_hip_launch_record *ck = mla_find(st, "dsa_k_norm_rope_commit");
		CHECK(ck != nullptr);
		CHECK_EQ(ck->args[16],
		         1); /* compressed indexer: the key-pool gate half is committed */
		const mock_hip_launch_record *cp = mla_find(st, "dsa_kpool_compress");
		CHECK(cp != nullptr);
		CHECK_EQ(cp->args[3], 0); /* first block */
		CHECK_EQ(cp->args[4], spec.kpool);
		CHECK_EQ(cp->args[5], spec.id);
		CHECK_EQ(cp->args[6], 1); /* gated pooling */

		/* Router outputs are poked into the mock device memory (no kernel runs): token t picks experts t % 8 and
		 * (t + 3) % 8 with weights 0.25 / 0.5, so each of the 8 experts of the two MoE layers serves exactly 20 rows. */
		const mock_hip_launch_record *router = mla_find(st, "moe_router_noaux_tc");
		CHECK(router != nullptr);
		uint32_t *ids_dev =
			reinterpret_cast<uint32_t *>(static_cast<uintptr_t>(router->args[2]));
		float *w_dev = reinterpret_cast<float *>(static_cast<uintptr_t>(router->args[3]));
		for (uint32_t t = 0u; t < 80u; t++) {
			for (uint32_t k = 0u; k < spec.top_k; k++) {
				ids_dev[t * spec.top_k + k] = (t + 3u * k) % spec.n_exp;
				w_dev[t * spec.top_k + k] = 0.25f * static_cast<float>(k + 1u);
			}
		}
		CHECK(hip->embed_tokens(toks.data(), 80u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 80u) == 0);
		CHECK(s1b_all_launches(st, "glm5_moe_gather_rows", 16, 1u, 20u, 256u));
		CHECK(s1b_all_launches(st, "glm5_moe_scatter_add", 16, 1u, 20u, 256u));
		/* dense FFN of layers 0 / 1 + shared expert of layers 2 / 3 + 16 routed (expert, layer) pairs */
		CHECK_EQ(s1b_count(st, "mla_swiglu_limit") +
		                 s1b_count(st, "glm5_swiglu_limit_fused"),
		         2 + 2 + 16);
		const mock_hip_launch_record *g0 = mla_find(st, "glm5_moe_gather_rows");
		const mock_hip_launch_record *s0 = mla_find(st, "glm5_moe_scatter_add");
		CHECK(g0 != nullptr && s0 != nullptr);
		CHECK_EQ(g0->args[4], cfg.d_model);
		const uint32_t *rows0 =
			reinterpret_cast<const uint32_t *>(static_cast<uintptr_t>(g0->args[1]));
		const float *wts0 =
			reinterpret_cast<const float *>(static_cast<uintptr_t>(s0->args[2]));
		static const uint32_t kExpert0Rows[4] = {
			0u, 5u, 8u, 13u}; /* tokens routing to expert 0, ascending */
		for (int i = 0; i < 4; i++) {
			CHECK_EQ(rows0[i], kExpert0Rows[i]);
			CHECK(wts0[i] == ((i & 1) ? 0.5f : 0.25f));
		}

		/* decode of slot 0 at position 80: 40 pooled blocks exceed the 32 selectable, so it is sparse; block 40 is not
		 * complete yet (no pooling); the KDA layers step the recurrence once */
		const int32_t one = 3;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 80u, 1u) == 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 0);
		CHECK_EQ(s1b_count(st, "dsa_kpool_compress"), 0);
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 1u, 1u, 256u));
		CHECK(s1b_all_launches(st, "dsa_topk_select", 2, 1u, 1u, 256u));
		CHECK(s1b_all_launches(st, "mla_decode_sparse_splitk_p2", 2, H, 1u, 128u));
		CHECK_EQ(s1b_count(st, "mla_prefill_flash"), 0);
		CHECK_EQ(s1b_count(st, "mla_decode_splitk_p1"), 0);
		const mock_hip_launch_record *sp1 = mla_find(st, "mla_decode_sparse_splitk_p1");
		CHECK(sp1 != nullptr);
		CHECK(sp1->args[4] != 0u && sp1->args[5] != 0u); /* block selection / count */
		CHECK(sp1->args[6] != 0u && sp1->args[7] != 0u); /* Split-K partials */
		CHECK_EQ(sp1->args[22], 0);                      /* paged cache */
		CHECK_EQ(sp1->args[24], spec.kpool);
		CHECK_EQ(sp1->args[25], spec.topk / spec.kpool);
		/* position 81 completes block 40: one block is pooled per DSA layer */
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 81u, 1u) == 0);
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 1u, 1u, 256u));
		CHECK_EQ(mla_find(st, "dsa_kpool_compress")->args[3], 40);

		/* batched decode of slots 0 (position 82) and 1 (position 80): one launch per kernel covers both items */
		const BatchItem items[2] = {{0u, 82u}, {1u, 80u}};
		const int32_t btoks[2] = {4, 5};
		CHECK(hip->embed_tokens(btoks, 2u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 2u, 128u));
		CHECK(s1b_all_launches(st, "dsa_k_norm_rope_commit", 2, 2u, 1u, 256u));
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 1u, 2u, 256u));
		CHECK(s1b_all_launches(st, "mla_decode_sparse_splitk_p2", 2, H, 2u, 128u));
		CHECK_EQ(s1b_count(st, "dsa_kpool_compress"), 0);
		CHECK_EQ(mla_find(st, "kda_decode_step")->args[13], 1); /* batched */

		/* snapshots: the K plane and the indexer rows scale with the sequence, the KDA state does not */
		StateSnapshot snap80, snap40;
		CHECK(hip->capture_state_snapshot_slot(1u, 80u, 0u, snap80) == 0);
		CHECK(hip->capture_state_snapshot_slot(1u, 40u, 0u, snap40) == 0);
		CHECK_EQ(snap80.payload.size() - snap40.payload.size(),
		         40u * 2u * (kv_row_bytes + idx_row_bytes));
		CHECK_EQ(snap80.payload.size(), sizeof(StateSnapshotHeader) +
		                                        2u * 80u * (kv_row_bytes + idx_row_bytes) +
		                                        2u * kda_bytes);
		/* a restored slot re-pools every complete block from the restored indexer rows */
		CHECK(hip->restore_state_snapshot_slot(2u, snap80, 0u, 0u) == 0);
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 2u, 80u, 1u) == 0);
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 40u, 1u, 256u));
		CHECK_EQ(mla_find(st, "dsa_kpool_compress")->args[3], 0);
		CHECK(hip->sync() == 0);
		total_mallocs = st->malloc_count;
		total_h2d = st->memcpy_count;
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 3. A hipMalloc / hipMemcpyAsync failure at any step of load + state + prefill leaks nothing (strided sweep). */
	CHECK(total_mallocs > 40);
	for (int mode = 0; mode < 2; mode++) {
		const int limit = mode == 0 ? total_mallocs : total_h2d;
		const int stride = std::max(1, limit / 150);
		for (int k = 0; k < limit; k += stride) {
			reset_state();
			if (mode == 0)
				get_state()->fail_malloc_after = k;
			else
				get_state()->fail_memcpy_after = k;
			{
				auto hip = create_hip_backend(mock_lib_path, hsaco_path);
				if (hip) {
					int rc = hip->load_model(*store, cfg, 0u, cfg.n_layers,
					                         true, true);
					if (rc == 0)
						rc = hip->alloc_state_slots(128u, 4u);
					if (rc == 0)
						rc = hip->embed_tokens(toks.data(), 16u);
					if (rc == 0)
						rc = hip->run_layer_range(0u, cfg.n_layers, 0u,
						                          16u);
					if (rc != 0)
						CHECK(rc < 0);
					(void)hip->sync();
				}
			}
			CHECK_EQ(get_state()->active_allocs, 0);
		}
	}

	/* 4. Recurrent-history mode: slot 0's KDA layers step token by token and record each step's state. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
		mock_hip_state *st = get_state();
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg.n_layers, 0u, 16u) == 0);
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		const mock_hip_launch_record *rec = mla_find(st, "kda_decode_step");
		CHECK(rec != nullptr);
		CHECK_EQ(rec->args[9], 16); /* the 16 tokens step inside one launch */
		CHECK_EQ(rec->args[14], 1); /* record_history */
		CHECK_EQ(rec->args[15], 4); /* history slots */
		/* the other slots are not recorded: they take the chunked form */
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 16u) == 0);
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 2);
		CHECK_EQ(s1b_count(st, "kda_decode_step"), 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 5. HIP Graph decode stays eager for Glm5Next: no capture is attempted even with graphs enabled. */
	{
		ScopedGraphEnv on(nullptr);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
		CHECK(hip->alloc_state(128u) == 0);
		mock_hip_state *st = get_state();
		for (uint32_t pos = 0u; pos < 3u; pos++) {
			const int32_t tok = static_cast<int32_t>(pos + 1u);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0);
		}
		CHECK_EQ(st->capture_begin_calls, 0);
		CHECK_EQ(st->captures, 0);
		CHECK_EQ(st->graph_launches, 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 6. Geometry the kernels cannot serve (KDA head_dim above one wave's registers, more indexer heads than the score
	 *    kernel stages) fails with -ENOTSUP before any device state changes; the supported checkpoint still loads. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		mock_hip_state *st = get_state();
		const int mallocs = st->malloc_count;
		const int copies = st->memcpy_count;
		for (int which = 0; which < 2; which++) {
			Glm5HipSpec over = spec;
			if (which == 0)
				over.kd = 160u;
			else
				over.ih = 72u;
			TempDir td_o("glm5o");
			CHECK(!td_o.path.empty());
			write_glm5_hip_checkpoint(td_o.path, over);
			std::unique_ptr<ModelStore> store_o;
			CHECK(open_model_store(td_o.path.string(), store_o, &err) == 0);
			ModelConfig cfg_o;
			CHECK(store_o->parse_model_config(cfg_o, &err) == 0);
			CHECK(hip->load_model(*store_o, cfg_o, 0u, cfg_o.n_layers, true, true) ==
			      -ENOTSUP);
		}
		CHECK_EQ(st->malloc_count, mallocs);
		CHECK_EQ(st->memcpy_count, copies);
		CHECK(hip->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 7. Embedded MTP block: it commits into its own contiguous F16 cache, reaches the sparse path past 65 tokens, and
	 *    its K plane and indexer rows join the snapshot. */
	reset_state();
	{
		auto trunk = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(trunk != nullptr);
		CHECK(trunk->load_model(*store, cfg, 0u, cfg.n_layers, true, true, mtp_slice) == 0);
		CHECK(trunk->alloc_state(128u) == 0);
		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, trunk->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();
		CHECK(trunk->embed_tokens(toks.data(), 70u) == 0);
		CHECK(trunk->run_layer_range(0u, cfg.n_layers, 0u, 70u) == 0);
		CHECK(trunk->export_mtp_hidden(shared, 0u, 70u, true) == 0);
		st->launch_log_count = 0;
		const int step_rc =
			trunk->run_mtp_step(toks.data(), 0u, 70u, shared, 0u, true, nullptr);
		StateSnapshot msnap;
		const int snap_rc = trunk->capture_state_snapshot_slot(0u, 70u, 70u, msnap);
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(step_rc, 0);
		CHECK_EQ(s1b_count(st, "glm5_hc_pre"),
		         0); /* the MTP block has no hyper-connections */
		const mock_hip_launch_record *mc = mla_find(st, "mla_kv_commit");
		CHECK(mc != nullptr);
		CHECK_EQ(mc->args[16], 1); /* contiguous FP16 MTP cache, not the paged pool */
		CHECK_EQ(s1b_count(st, "dsa_index_score"), 1);
		const mock_hip_launch_record *msp = mla_find(st, "mla_decode_sparse_splitk_p1");
		CHECK(msp != nullptr);
		CHECK_EQ(msp->args[22], 1);
		CHECK(snap_rc == 0);
		CHECK_EQ(msnap.payload.size(), sizeof(StateSnapshotHeader) +
		                                       3u * 70u * (kv_row_bytes + idx_row_bytes) +
		                                       2u * kda_bytes);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 8. A standalone MTP block ([0, 0) trunk range, no paged KV pool) still owns its Split-K / DSA scratch. */
	reset_state();
	{
		auto mtp_only = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(mtp_only != nullptr);
		CHECK(mtp_only->load_model(*store, cfg, 0u, 0u, true, true, mtp_slice) == 0);
		CHECK(mtp_only->alloc_state(128u) == 0);
		macrdna_metal_ctx_t *mctx = nullptr;
		macrdna_metal_buf_t *shared = nullptr;
		CHECK(macrdna_metal_ctx_create(&mctx) == 0);
		CHECK(macrdna_metal_hip_alloc(mctx, mtp_only->hip_alloc_fns(), 65536u,
		                              MACRDNA_METAL_FLAG_ALLOW_STAGED, &shared) == 0);
		mock_hip_state *st = get_state();
		std::vector<float> logits(static_cast<size_t>(70u) * cfg.vocab_size,
		                          0.0f); /* [n_tokens][vocab] */
		st->launch_log_count = 0;
		const int short_rc = mtp_only->run_mtp_step(toks.data(), 0u, 1u, shared, 0u, true,
		                                            logits.data());
		CHECK_EQ(short_rc, 0);
		const mock_hip_launch_record *dp1 = mla_find(st, "mla_decode_splitk_p1");
		CHECK(dp1 != nullptr);
		CHECK(dp1->args[4] != 0u && dp1->args[5] != 0u); /* splitk_o / splitk_ml scratch */
		CHECK_EQ(dp1->args[20], 1);                      /* contiguous latent cache */
		CHECK_EQ(s1b_count(st, "dsa_index_score"), 0);
		st->launch_log_count = 0;
		const int long_rc = mtp_only->run_mtp_step(toks.data(), 0u, 70u, shared, 0u, true,
		                                           logits.data());
		CHECK(macrdna_metal_buf_destroy(shared) == 0);
		macrdna_metal_ctx_destroy(mctx);
		CHECK_EQ(long_rc, 0);
		CHECK_EQ(s1b_count(st, "dsa_index_score"), 1);
		const mock_hip_launch_record *sp1 = mla_find(st, "mla_decode_sparse_splitk_p1");
		CHECK(sp1 != nullptr);
		CHECK(sp1->args[4] != 0u && sp1->args[5] != 0u && sp1->args[6] != 0u &&
		      sp1->args[7] != 0u);
		CHECK_EQ(sp1->args[22], 1);
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 9. An uncompressed indexer (kpool == 1): the block is its own pooled key; no gate half is committed or pooled. */
	{
		Glm5HipSpec uncompressed = spec;
		uncompressed.kpool = 1u;
		uncompressed.compress = false;
		TempDir td_u("glm5u");
		CHECK(!td_u.path.empty());
		write_glm5_hip_checkpoint(td_u.path, uncompressed);
		std::unique_ptr<ModelStore> store_u;
		CHECK(open_model_store(td_u.path.string(), store_u, &err) == 0);
		ModelConfig cfg_u;
		CHECK(store_u->parse_model_config(cfg_u, &err) == 0);
		CHECK_EQ(cfg_u.glm5.dsa.kpool, 1);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store_u, cfg_u, 0u, cfg_u.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		mock_hip_state *st = get_state();
		CHECK(hip->embed_tokens(toks.data(), 70u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_u.n_layers, 0u, 70u) == 0);
		const mock_hip_launch_record *ck = mla_find(st, "dsa_k_norm_rope_commit");
		CHECK(ck != nullptr);
		CHECK_EQ(ck->args[16], 0); /* no gate half */
		CHECK(s1b_all_launches(st, "dsa_kpool_compress", 2, 70u, 1u, 256u));
		const mock_hip_launch_record *cp = mla_find(st, "dsa_kpool_compress");
		CHECK(cp != nullptr);
		CHECK_EQ(cp->args[4], 1);
		CHECK_EQ(cp->args[6], 0); /* pooled key = the key itself */
		/* limit seq = 64: the first 64 tokens are dense, the last 6 sparse over 70 single-token blocks (2 score tiles) */
		CHECK(s1b_all_launches(st, "dsa_index_score", 2, 2u, 6u, 256u));
		CHECK(s1b_all_launches(st, "dsa_topk_select", 2, 6u, 1u, 256u));
	}
	CHECK_EQ(get_state()->active_allocs, 0);

	/* 10. A one-tap KDA convolution (short_conv_kernel_size == 1) keeps no convolution history: its layers hold no
	 *     conv_state and no conv history ring, yet prefill, decode and history recording still run, the delta-rule
	 *     state is still recorded and rolled back, and the convolution kernel still receives a valid state pointer. */
	{
		Glm5HipSpec one_tap = spec;
		one_tap.conv = 1u;
		TempDir td_c("glm5c");
		CHECK(!td_c.path.empty());
		write_glm5_hip_checkpoint(td_c.path, one_tap);
		std::unique_ptr<ModelStore> store_c;
		CHECK(open_model_store(td_c.path.string(), store_c, &err) == 0);
		ModelConfig cfg_c;
		CHECK(store_c->parse_model_config(cfg_c, &err) == 0);
		CHECK_EQ(cfg_c.glm5.kda.conv_kernel, 1);
		CHECK_EQ(cfg_c.glm5.kda.conv_state_elems(), 0);
		const size_t s_bytes = cfg_c.glm5.kda.delta_state_elems() * sizeof(float);
		reset_state();
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(*store_c, cfg_c, 0u, cfg_c.n_layers, true, true) == 0);
		CHECK(hip->alloc_state_slots(128u, 4u) == 0);
		mock_hip_state *st = get_state();

		/* chunked prefill and per-token decode: every convolution launch carries one tap and a non-null state pointer */
		CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_c.n_layers, 0u, 16u) == 0);
		CHECK(s1b_all_launches(st, "kda_conv_silu", 2, 1u, 3u, 256u));
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 2);
		for (int i = 0; i < 2; i++) {
			const mock_hip_launch_record *cv = mla_find(st, "kda_conv_silu", i);
			CHECK(cv != nullptr);
			CHECK(cv->args[2] !=
			      0u); /* conv_state: a valid scratch pointer although no history is kept */
			CHECK_EQ(cv->args[8], 1); /* one tap */
			CHECK_EQ(cv->args[12], 0);
		}
		const int32_t one = 3;
		CHECK(hip->embed_tokens(&one, 1u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_c.n_layers, 16u, 1u) == 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		CHECK_EQ(mla_find(st, "kda_decode_step")->args[14], 0); /* history off */

		/* history mode: each step's delta-rule state is recorded although there is no convolution history, and the
		 * rollback restores it from the ring */
		CHECK(hip->set_recurrent_history_mode(true, 4u) == 0);
		CHECK(hip->embed_tokens(toks.data(), 4u) == 0);
		st->launch_log_count = 0;
		CHECK(hip->run_layer_range(0u, cfg_c.n_layers, 0u, 4u) == 0);
		CHECK_EQ(s1b_count(st, "kda_chunk_wy_prep"), 0);
		CHECK(s1b_all_launches(st, "kda_decode_step", 2, spec.kh, 1u, 128u));
		uint64_t state_ptr[2] = {0u, 0u};
		uint64_t ring_ptr[2] = {0u, 0u};
		for (int i = 0; i < 2; i++) {
			const mock_hip_launch_record *cv = mla_find(st, "kda_conv_silu", i);
			const mock_hip_launch_record *ds = mla_find(st, "kda_decode_step", i);
			CHECK(cv != nullptr && ds != nullptr);
			CHECK(cv->args[2] != 0u);
			CHECK_EQ(cv->args[12],
			         1); /* recording (a zero-length ring: nothing is written) */
			CHECK_EQ(ds->args[14], 1); /* the delta state is recorded */
			CHECK_EQ(ds->args[15], 4);
			CHECK(ds->args[7] != 0u);
			state_ptr[i] = ds->args[5];
			ring_ptr[i] = ds->args[7];
		}
		st->copy_log_count = 0;
		CHECK(hip->commit_recurrent_slot(2u) == 0);
		for (int i = 0; i < 2; i++) {
			/* ring entry 2 of the layer's history copies back over its slot-0 state; no convolution copy exists */
			int hits = 0;
			for (int k = 0; k < st->copy_log_count; k++) {
				const mock_hip_copy_record &c = st->copy_log[k];
				if (c.kind == MOCK_HIP_COPY_D2D && c.bytes == s_bytes &&
				    reinterpret_cast<uintptr_t>(c.dst) == state_ptr[i] &&
				    reinterpret_cast<uintptr_t>(c.src) ==
				            ring_ptr[i] + 2u * s_bytes)
					hits++;
			}
			CHECK_EQ(hits, 1);
		}
		CHECK_EQ(st->copy_log_count, 2);

		/* snapshot round trip: the absent convolution state contributes nothing to the payload and breaks nothing */
		StateSnapshot snap_c;
		CHECK(hip->capture_state_snapshot_slot(0u, 17u, 0u, snap_c) == 0);
		CHECK_EQ(snap_c.payload.size(), sizeof(StateSnapshotHeader) +
		                                        2u * 17u * (kv_row_bytes + idx_row_bytes) +
		                                        2u * s_bytes);
		CHECK(hip->restore_state_snapshot_slot(2u, snap_c, 0u, 0u) == 0);
	}
	CHECK_EQ(get_state()->active_allocs, 0);
}

} /* namespace cinder::hip_mock_test */
