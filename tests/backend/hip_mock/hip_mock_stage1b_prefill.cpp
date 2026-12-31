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

void test_hip_stage1b_prefill_dispatch(const std::string &mock_lib_path,
                                       const std::string &hsaco_path,
                                       mock_hip_state *(*get_state)(), void (*reset_state)())
{
	const MatmulPath paths[3] = {MatmulPath::Auto, MatmulPath::Wmma, MatmulPath::Scalar};

	/* 1. FlashAttention: head_dim 64 / 128 / 256, every matmul path, token counts around the 16-token floor */
	for (const uint32_t hd : {64u, 128u, 256u}) {
		TempFile tf;
		write_minimal_qwen3_gguf(tf, hd);
		GgufFile g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		CHECK_EQ(c.head_dim, hd);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			mock_hip_state *st = get_state();
			for (const MatmulPath path : paths) {
				CHECK(hip->set_matmul_path(path) == 0);
				for (const uint32_t n : {15u, 16u, 40u, 100u}) {
					CHECK(hip->alloc_state(128u) == 0);
					const std::vector<int32_t> toks(n, 2);
					CHECK(hip->embed_tokens(toks.data(), n) == 0);
					st->launch_log_count = 0;
					CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u,
					                                n) == 0);
					const bool want_flash =
						path != MatmulPath::Scalar && n >= 16u;
					if (!s1b_attention_ok(st, hd, want_flash,
					                      static_cast<int>(c.n_layers),
					                      c.n_heads, n))
						std::fprintf(stderr, "  [hd=%u path=%d n=%u]\n", hd,
						             static_cast<int>(path), n);
					CHECK(s1b_attention_ok(st, hd, want_flash,
					                       static_cast<int>(c.n_layers),
					                       c.n_heads, n));
				}
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 2. Chunked WY DeltaNet (+ FlashAttention on the hybrid's full-attention layer): k_dim 64 / 128 */
	struct DnCase {
		uint32_t kd, vd;
	};
	const DnCase dn_cases[2] = {{64u, 32u}, {128u, 64u}};
	for (const DnCase &dc : dn_cases) {
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, dc.kd, dc.vd);
		GgufFile g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		CHECK_EQ(c.ssm_key_dim, dc.kd);
		CHECK_EQ(c.ssm_val_dim, dc.vd);
		CHECK_EQ(c.head_dim, 64u);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			mock_hip_state *st = get_state();
			for (const MatmulPath path : paths) {
				CHECK(hip->set_matmul_path(path) == 0);
				for (const uint32_t n : {31u, 32u, 100u}) {
					for (const bool history : {false, true}) {
						CHECK(hip->alloc_state(128u) == 0);
						CHECK(hip->set_recurrent_history_mode(
							      history, history ? 4u : 0u) == 0);
						const std::vector<int32_t> toks(n, 2);
						CHECK(hip->embed_tokens(toks.data(), n) == 0);
						st->launch_log_count = 0;
						CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u,
						                                0u, n) == 0);
						const bool want_chunk =
							path != MatmulPath::Scalar && n >= 32u &&
							!history;
						const bool ok_dn =
							s1b_deltanet_ok(st, want_chunk, 1, dc.kd,
						                        dc.vd, c.ssm_val_heads, n);
						if (!ok_dn)
							std::fprintf(stderr,
							             "  [kd=%u path=%d n=%u "
							             "history=%d]\n",
							             dc.kd, static_cast<int>(path),
							             n, history ? 1 : 0);
						CHECK(ok_dn);
						CHECK(s1b_attention_ok(st, 64u,
						                       path != MatmulPath::Scalar &&
						                               n >= 16u,
						                       1, c.n_heads, n));
					}
				}
			}
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 3. Batched decode never takes either prefill path, even with >= 16 items */
	{
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, 64u, 32u);
		GgufFile g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			CHECK(hip->alloc_state_slots(32u, 16u) == 0);
			BatchItem items[16];
			std::vector<int32_t> toks(16u, 2);
			for (uint32_t i = 0u; i < 16u; i++)
				items[i] = BatchItem{i, 0u};
			CHECK(hip->reserve_batch_kv_blocks(items, 16u) == 0);
			CHECK(hip->embed_tokens(toks.data(), 16u) == 0);
			mock_hip_state *st = get_state();
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_batched(0u, c.n_layers, items, 16u) == 0);
			CHECK(s1b_attention_ok(st, 64u, false, 1, c.n_heads, 16u));
			CHECK_EQ(s1b_count(st, "deltanet_recurrence_norm_batched"), 1);
			CHECK_EQ(s1b_count(st, "deltanet_recurrence_norm"), 0);
			CHECK_EQ(s1b_count(st, "deltanet_chunk_wy_prep"), 0);
			CHECK_EQ(s1b_count(st, "deltanet_rms_norm_gate"), 0);
		}
		CHECK(get_state()->active_allocs == 0);
	}

	/* 4. Token-scratch OOM at EVERY hipMalloc of the first pass (including the 6 dn_* Chunked DeltaNet buffers,
	 *    the last six allocations of this hybrid model): clean -ENOMEM, zero leaked allocations, and a retry
	 *    rebuilds a complete scratch set that drives the chunked pipeline. */
	{
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, 64u, 32u);
		GgufFile g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		const std::vector<int32_t> toks(40u, 2);

		int sites = 0;
		for (int fail_at = 0; fail_at < 64; fail_at++) {
			reset_state();
			{
				auto hip = create_hip_backend(mock_lib_path, hsaco_path);
				CHECK(hip != nullptr);
				CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
				CHECK(hip->alloc_state(128u) == 0);
				mock_hip_state *st = get_state();
				const int base_allocs = st->active_allocs;
				st->free_while_async_pending = 0;
				st->fail_malloc_after = fail_at;
				const int rc = hip->embed_tokens(toks.data(), 40u);
				st->fail_malloc_after = -1;
				if (rc == 0) {
					/* Past the last scratch allocation: the pass allocated exactly `fail_at` buffers. */
					CHECK_EQ(st->active_allocs - base_allocs, fail_at);
					sites = fail_at;
					break;
				}
				CHECK_EQ(rc, -ENOMEM);
				CHECK(st->free_while_async_pending == 0);
				CHECK(st->active_allocs ==
				      base_allocs); /* nothing leaked, including any dn_* buffer */

				CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
				st->launch_log_count = 0;
				CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
				CHECK(s1b_deltanet_ok(st, true, 1, 64u, 32u, c.ssm_val_heads, 40u));
			}
			CHECK(get_state()->active_allocs == 0);
		}
		CHECK(sites >=
		      6 + 4); /* the 6 dn_* buffers plus the shared prefill scratch were all probed */
	}

	/* 5. dn_* scratch policy: the Scalar path never provisions the 6 Chunked DeltaNet buffers (exactly 6 fewer
	 *    hipMallocs than Wmma on the same first pass); Scalar -> Wmma lazily provisions them on the next pass and
	 *    drives the chunked pipeline; Wmma -> Scalar keeps them but dispatches sequentially; teardown leaks nothing. */
	{
		TempFile tf;
		write_minimal_qwen35_gguf(tf, 64u, 64u, 32u);
		GgufFile g;
		ModelConfig c;
		CHECK(g.open(tf.path) == 0);
		CHECK(g.parse_model_config(c) == 0);
		CHECK(c.ssm_val_heads > 0u);
		const std::vector<int32_t> toks(40u, 2);

		/* Out-parameter (CHECK returns void); stays -1 if any step fails. */
		auto first_pass_allocs = [&](MatmulPath path, int &out_allocs) {
			out_allocs = -1;
			reset_state();
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			CHECK(hip->alloc_state(128u) == 0);
			CHECK(hip->set_matmul_path(path) == 0);
			const int before = get_state()->malloc_count;
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			out_allocs = get_state()->malloc_count - before;
		};
		int dn_scalar = -1;
		int dn_wmma = -1;
		first_pass_allocs(MatmulPath::Scalar, dn_scalar);
		CHECK(get_state()->active_allocs == 0);
		first_pass_allocs(MatmulPath::Wmma, dn_wmma);
		CHECK(get_state()->active_allocs == 0);
		CHECK(dn_scalar > 0);
		CHECK_EQ(dn_wmma - dn_scalar, 6);

		reset_state();
		{
			auto hip = create_hip_backend(mock_lib_path, hsaco_path);
			CHECK(hip != nullptr);
			CHECK(hip->load_model(g, c, 0u, c.n_layers, true, true) == 0);
			CHECK(hip->alloc_state(128u) == 0);
			mock_hip_state *st = get_state();
			CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
			CHECK(s1b_deltanet_ok(st, false, 1, 64u, 32u, c.ssm_val_heads, 40u));
			const int base = st->active_allocs;

			CHECK(hip->set_matmul_path(MatmulPath::Wmma) == 0);
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			CHECK_EQ(st->active_allocs - base, 6);
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
			CHECK(s1b_deltanet_ok(st, true, 1, 64u, 32u, c.ssm_val_heads, 40u));

			CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0);
			CHECK(hip->embed_tokens(toks.data(), 40u) == 0);
			CHECK_EQ(st->active_allocs - base,
			         6); /* already-provisioned scratch is kept, not reallocated */
			st->launch_log_count = 0;
			CHECK(hip->run_layer_range_slot(0u, c.n_layers, 0u, 0u, 40u) == 0);
			CHECK(s1b_deltanet_ok(st, false, 1, 64u, 32u, c.ssm_val_heads, 40u));
		}
		CHECK(get_state()->active_allocs == 0);
	}
	CHECK(get_state()->active_allocs == 0);
}

} /* namespace cinder::hip_mock_test */
