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
#include "backend/hip_mock/hip_mock_ws1d_helpers.h"

namespace cinder::hip_mock_test
{

void test_hip_mock_ws1d_part2(const std::string &lib, const std::string &hsaco,
                              mock_hip_state *(*get_state)(), void (*reset_state)(),
                              const char *(*function_name)(int))
{
	(void)function_name;
	/* 3. Cohere Command-R: layernorm_rows_f32, layernorm_heads_2d_f32, par_norm_buf_ forwarding
	 *    (single-slot & batched), add_residual_rmsnorm suppression, vec_scale before
	 *    logit_softcap across head paths, HeadScreen host-side scale->softcap order,
	 *    par_norm_buf_ OOM rollback, and HIP Graph capture. */
	{
		const uint32_t d = 128u, nh = 4u, nkv = 2u, hd = 32u, d_ff = 192u, vocab = 4096u;
		const float logit_scale = 0.0625f;
		const float softcap = 30.0f;
		TempFile cr_tf;
		ws1d_mock::write_command_r_gguf(cr_tf.path, d, nh, nkv, hd, d_ff, vocab, 2u,
		                                logit_scale);
		GgufFile cr_gguf;
		ModelConfig cr_cfg;
		CHECK_EQ(cr_gguf.open(cr_tf.path), 0);
		CHECK_EQ(cr_gguf.parse_model_config(cr_cfg), 0);
		CHECK(cr_cfg.arch == ArchKind::Cohere);
		CHECK(cr_cfg.use_layer_norm);
		CHECK(cr_cfg.qk_norm_per_head_layernorm);
		CHECK(cr_cfg.parallel_attn_ffn);
		CHECK(cr_cfg.has_logit_scale());
		/* Exercise logit_scale strictly before final_logit_softcap on all head paths. */
		ModelConfig cr_cap_cfg = cr_cfg;
		cr_cap_cfg.final_logit_softcap = softcap;

		/* 3a. Eager single-slot + batched par_norm_buf_ forwarding, suppression, head paths. */
		{
			ScopedGraphEnv off("1");
			reset_state();
			mock_hip_state *st = get_state();
			st->total_vram_bytes = 512ULL << 20;
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			hip->set_head_screen_mode(HeadScreenMode::On);
			CHECK_EQ(hip->load_model(cr_gguf, cr_cap_cfg, 0u, cr_cap_cfg.n_layers, true,
			                         true),
			         0);
			hip->prepare_head_screen(0u);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);

			auto verify_cohere_layer_range = [&](uint32_t expected_toks) {
				const mock_hip_launch_record *log = st->launch_log;
				const int n = st->launch_log_count;
				CHECK_EQ(ws1d_mock::count_log(log, n, "add_residual_rmsnorm"), 0);
				CHECK_EQ(ws1d_mock::count_log(log, n, "layernorm_rows_f32"), 2);
				CHECK_EQ(ws1d_mock::count_log(log, n, "layernorm_heads_2d_f32"), 4);

				int ln2d_q = 0, ln2d_k = 0;
				unsigned long long par_norm_ptr = 0u;
				int matmuls_using_par_norm = 0;
				int ffn_gate_up_using_par_norm = 0;
				for (int i = 0; i < n; i++) {
					const auto &r = log[i];
					if (std::strcmp(r.name, "layernorm_rows_f32") == 0) {
						CHECK(r.n_args >= 6);
						CHECK_EQ(r.args[2], 0u); /* no bias */
						CHECK_EQ(r.args[4], expected_toks);
						CHECK_EQ(r.args[5], d);
						if (par_norm_ptr == 0u)
							par_norm_ptr = r.args[3];
						else
							CHECK_EQ(r.args[3], par_norm_ptr);
					} else if (std::strcmp(r.name, "layernorm_heads_2d_f32") ==
					           0) {
						CHECK(r.n_args >= 5);
						CHECK_EQ(r.args[2], expected_toks);
						CHECK_EQ(r.args[4], hd);
						if (r.args[3] == nh) {
							CHECK_EQ(r.gx, expected_toks * nh);
							ln2d_q++;
						} else if (r.args[3] == nkv) {
							CHECK_EQ(r.gx, expected_toks * nkv);
							ln2d_k++;
						}
					} else if (std::strcmp(r.name, "matmul_f32") == 0) {
						if (par_norm_ptr != 0u && r.args[0] == par_norm_ptr)
							matmuls_using_par_norm++;
					} else if (std::strcmp(r.name,
					                       "matmul_gate_up_swiglu_f32") == 0) {
						CHECK(par_norm_ptr != 0u);
						CHECK_EQ(r.args[0], par_norm_ptr);
						ffn_gate_up_using_par_norm++;
					}
				}
				CHECK(par_norm_ptr != 0u);
				CHECK_EQ(ln2d_q, 2);
				CHECK_EQ(ln2d_k, 2);
				/* Per layer: Q, K, V matmuls (3 * 2 layers = 6) + fused or unfused
				 * FFN gate/up read par_norm_buf_ directly. */
				CHECK(matmuls_using_par_norm >= 6);
				CHECK(ffn_gate_up_using_par_norm == 2 ||
				      matmuls_using_par_norm >= 10);
			};

			/* Prefill (n_tokens=3) */
			const int32_t prefill_toks[3] = {1, 2, 3};
			st->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(prefill_toks, 3u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, cr_cap_cfg.n_layers, 0u, 0u, 3u), 0);
			verify_cohere_layer_range(3u);

			/* Single-slot decode (n_tokens=1) */
			const int32_t dec_tok = 4;
			st->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(&dec_tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, cr_cap_cfg.n_layers, 0u, 3u, 1u), 0);
			verify_cohere_layer_range(1u);

			/* 2-slot batched decode (n_items=2): verifies par_norm_buf_ forwarding
			 * into run_full_attention_batched AND FFN. */
			const BatchItem bitems[2] = {{0u, 4u}, {1u, 0u}};
			const int32_t btoks[2] = {5, 6};
			st->launch_log_count = 0;
			CHECK_EQ(hip->embed_tokens(btoks, 2u), 0);
			CHECK_EQ(hip->run_layer_range_batched(0u, cr_cap_cfg.n_layers, bitems, 2u),
			         0);
			verify_cohere_layer_range(2u);

			/* Head path 1: final_norm_and_lm_head -> layernorm_rows_f32, matmul_f32,
			 * vec_scale BEFORE logit_softcap. */
			uint32_t expected_scale_bits = 0u;
			std::memcpy(&expected_scale_bits, &logit_scale,
			            sizeof(expected_scale_bits));
			std::vector<float> logits(vocab, 0.0f);
			st->launch_log_count = 0;
			CHECK_EQ(hip->final_norm_and_lm_head(1u, true, logits.data()), 0);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "layernorm_rows_f32"),
			         1);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "rmsnorm"),
			         0);
			const int idx_scale_lm = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "vec_scale");
			const int idx_cap_lm = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "logit_softcap");
			CHECK(idx_scale_lm >= 0 && idx_cap_lm > idx_scale_lm);
			CHECK_EQ(st->launch_log[idx_scale_lm].args[1], vocab);
			CHECK_EQ(static_cast<uint32_t>(st->launch_log[idx_scale_lm].args[2]),
			         expected_scale_bits);

			/* Head path 2: project_hidden_to_logits (2 rows) -> layernorm_rows_f32,
			 * vec_scale BEFORE logit_softcap. */
			std::vector<float> probe_h(2u * d, 0.25f);
			std::vector<float> proj_logits(2u * vocab, 0.0f);
			st->launch_log_count = 0;
			CHECK(hip->scope_capability() != nullptr);
			CHECK_EQ(hip->scope_capability()->project_hidden_to_logits(
					 probe_h.data(), 2u, proj_logits.data()),
			         0);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "layernorm_rows_f32"),
			         1);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "rmsnorm"),
			         0);
			const int idx_scale_proj = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "vec_scale");
			const int idx_cap_proj = ws1d_mock::first_log_index(
				st->launch_log, st->launch_log_count, "logit_softcap");
			CHECK(idx_scale_proj >= 0 && idx_cap_proj > idx_scale_proj);
			CHECK_EQ(st->launch_log[idx_scale_proj].args[1], 2u * vocab);
			CHECK_EQ(static_cast<uint32_t>(st->launch_log[idx_scale_proj].args[2]),
			         expected_scale_bits);

			/* Head path 3: extract_last_hidden uses layernorm_rows_f32, never rmsnorm. */
			std::vector<float> hidden_out(d, 0.0f);
			st->launch_log_count = 0;
			CHECK_EQ(hip->extract_last_hidden(1u, hidden_out.data()), 0);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "layernorm_rows_f32"),
			         1);
			CHECK_EQ(ws1d_mock::count_log(st->launch_log, st->launch_log_count,
			                              "rmsnorm"),
			         0);

			/* Head path 4: head_screen_topk uses layernorm_rows_f32 and applies
			 * logit_scale strictly BEFORE final_logit_softcap on gathered rows. */
			st->launch_log_count = 0;
			st->copy_log_count = 0;
			CompactLogitRow hs_row{};
			CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &hs_row), 0);
			CHECK(st->launch_log_count >= 1);
			CHECK_EQ_STR(st->launch_log[0].name, "layernorm_rows_f32");
			const void *hs_dev_rows = nullptr;
			for (int c = 0; c < st->copy_log_count; c++) {
				if (st->copy_log[c].kind == MOCK_HIP_COPY_D2H &&
				    st->copy_log[c].bytes == sizeof(CompactLogitRow))
					hs_dev_rows = st->copy_log[c].src;
			}
			CHECK(hs_dev_rows != nullptr);
			/* Plant known raw logits into the mock device row buffer and re-run to
			 * confirm scale-before-softcap math: cap * tanh((x * sc) / cap). */
			CompactLogitRow seeded{};
			seeded.count = 2u;
			seeded.ids[0] = 10;
			seeded.ids[1] = 20;
			seeded.logits[0] = 400.0f;
			seeded.logits[1] = -600.0f;
			std::memcpy(const_cast<void *>(hs_dev_rows), &seeded, sizeof(seeded));
			CompactLogitRow hs_row2{};
			CHECK_EQ(hip->final_norm_and_lm_head_topk(1u, true, 4u, &hs_row2), 0);
			CHECK_EQ(hs_row2.count, 2u);
			const float exp0 = softcap * std::tanh((400.0f * logit_scale) / softcap);
			const float exp1 = softcap * std::tanh((-600.0f * logit_scale) / softcap);
			CHECK(std::fabs(hs_row2.logits[0] - exp0) < 1e-4f);
			CHECK(std::fabs(hs_row2.logits[1] - exp1) < 1e-4f);

			hip.reset();
			CHECK_EQ(get_state()->active_allocs, 0);
		}

		/* 3b. par_norm_buf_ OOM rollback: sweep every allocation inside ensure_scratch(). */
		{
			reset_state();
			mock_hip_state *st = get_state();
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(cr_gguf, cr_cfg, 0u, cr_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 2u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);
			const int mallocs_before = st->malloc_count;
			const int32_t tok = 1;
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			const int scratch_mallocs = st->malloc_count - mallocs_before;
			CHECK(scratch_mallocs >= 10);
			hip.reset();
			CHECK_EQ(st->active_allocs, 0);

			/* Fail the last several allocations of ensure_scratch() (including
			 * par_norm_buf_ near the end) plus the first allocation. */
			std::vector<int> fail_indices = {0};
			for (int k = std::max(1, scratch_mallocs - 6); k < scratch_mallocs; k++)
				fail_indices.push_back(k);
			for (int k : fail_indices) {
				reset_state();
				st = get_state();
				st->copy_skip_h2d_data = 1;
				auto h = create_hip_backend(lib, hsaco);
				CHECK(h != nullptr);
				CHECK_EQ(h->load_model(cr_gguf, cr_cfg, 0u, cr_cfg.n_layers, true,
				                       true),
				         0);
				CHECK_EQ(h->alloc_state_paged(KvPoolConfig{
						 64u, 2u, 64u, KvCacheType::F16, KvCacheType::F16}),
				         0);
				st->fail_malloc_after = k;
				CHECK_EQ(h->embed_tokens(&tok, 1u), -ENOMEM);
				st->fail_malloc_after = -1;
				h.reset();
				CHECK_EQ(st->active_allocs, 0);
				CHECK_EQ(st->free_while_async_pending, 0);
			}
		}

		/* 3c. Cohere Command-R HIP Graph capture + replay. */
		{
			ScopedGraphEnv on(nullptr);
			reset_state();
			mock_hip_state *st = get_state();
			st->copy_skip_h2d_data = 1;
			auto hip = create_hip_backend(lib, hsaco);
			CHECK(hip != nullptr);
			CHECK_EQ(hip->load_model(cr_gguf, cr_cfg, 0u, cr_cfg.n_layers, true, true),
			         0);
			CHECK_EQ(hip->alloc_state_paged(KvPoolConfig{64u, 1u, 64u, KvCacheType::F16,
			                                             KvCacheType::F16}),
			         0);
			for (uint32_t step = 0u; step < 2u; step++) {
				const int32_t tok = static_cast<int32_t>(2u + step);
				CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
				CHECK_EQ(hip->run_layer_range_slot(0u, cr_cfg.n_layers, 0u, step,
				                                   1u),
				         0);
			}
			CHECK_EQ(st->captures, 1);
			CHECK(st->graph_launches >= 1);
			CHECK_EQ(st->illegal_capture_ops, 0);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "layernorm_rows_f32"),
			         2);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "layernorm_heads_2d_f32"),
			         4);
			CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
			                              "add_residual_rmsnorm"),
			         0);
			hip.reset();
			CHECK_EQ(st->active_allocs, 0);
		}
	}

	/* 4. Cohere Command-A (cohere2): SWA+RoPE on layers 0..2, Full+NoPE on layer 3,
	 *    HIP Graph capture + replay, zero-leak teardown. */
	{
		TempFile ca_tf;
		ws1d_mock::write_command_a_gguf(ca_tf.path);
		GgufFile ca_gguf;
		ModelConfig ca_cfg;
		CHECK_EQ(ca_gguf.open(ca_tf.path), 0);
		CHECK_EQ(ca_gguf.parse_model_config(ca_cfg), 0);
		CHECK(ca_cfg.arch == ArchKind::Cohere);
		CHECK(ca_cfg.is_swa_layer(0u) && ca_cfg.is_swa_layer(2u) &&
		      !ca_cfg.is_swa_layer(3u));
		CHECK(ca_cfg.layer_uses_rope(0u) && !ca_cfg.layer_uses_rope(3u));

		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *st = get_state();
		auto hip = create_hip_backend(lib, hsaco);
		CHECK(hip != nullptr);
		CHECK_EQ(hip->load_model(ca_gguf, ca_cfg, 0u, ca_cfg.n_layers, true, true), 0);
		CHECK_EQ(hip->alloc_state_paged(
				 KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}),
		         0);
		for (uint32_t step = 0u; step < 2u; step++) {
			const int32_t tok = static_cast<int32_t>(3u + step);
			CHECK_EQ(hip->embed_tokens(&tok, 1u), 0);
			CHECK_EQ(hip->run_layer_range_slot(0u, ca_cfg.n_layers, 0u, step, 1u), 0);
		}
		CHECK_EQ(st->captures, 1);
		CHECK(st->graph_launches >= 1);
		CHECK_EQ(st->illegal_capture_ops, 0);
		CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
		                              "layernorm_rows_f32"),
		         4);
		CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
		                              "rope_apply_ind"),
		         6);
		CHECK_EQ(ws1d_mock::count_log(st->graph_node_log, st->graph_node_log_count,
		                              "add_residual_rmsnorm"),
		         0);
		hip.reset();
		CHECK_EQ(st->active_allocs, 0);
	}
}

} /* namespace cinder::hip_mock_test */
