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

/* Every event that can change a buffer, weight or kernel choice a graph froze destroys all graphs. */
void test_hip_graph_invalidation(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	ScopedGraphEnv on(nullptr);
	reset_state();
	mock_hip_state *s = get_state();
	auto hip = fx.backend(256u, 2u);
	CHECK(hip != nullptr);

	int captures = 0;
	/* A decode step on slot `slot` that must (re)capture. */
	auto capture = [&](uint32_t slot) {
		CHECK_EQ(fx.decode(*hip, slot, 0u), 0);
		captures++;
		CHECK_EQ(s->captures, captures);
		CHECK(s->live_graph_execs >= 1);
	};
	auto all_destroyed = [&]() {
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
	};

	capture(0u);
	capture(1u);
	CHECK_EQ(s->live_graph_execs, 2);

	hip->reset_slot(1u); /* a slot's state was rewritten: every graph goes, not only its own */
	all_destroyed();
	capture(0u);

	hip->reset_state();
	all_destroyed();
	capture(1u);

	CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0); /* another kernel family */
	all_destroyed();
	capture(0u);

	/* The paged KV state (block table, pools, Split-K scratch) is reallocated. */
	CHECK(hip->alloc_state_paged(
		      KvPoolConfig{128u, 2u, 256u, KvCacheType::F16, KvCacheType::F16}) == 0);
	all_destroyed();
	capture(0u);

	/* The token scratch regrows past its capacity: every scratch pointer a graph froze moved. */
	{
		std::vector<int32_t> big(130u);
		for (size_t i = 0u; i < big.size(); i++)
			big[i] = static_cast<int32_t>(i % fx.cfg.vocab_size);
		CHECK(hip->embed_tokens(big.data(), static_cast<uint32_t>(big.size())) == 0);
		all_destroyed();
		capture(0u);
	}

	/* A new model replaces the weights (and with them the state). */
	CHECK(hip->load_model(fx.gguf, fx.cfg, 0u, fx.cfg.n_layers, true, true) == 0);
	all_destroyed();
	CHECK(hip->alloc_state_paged(
		      KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);
	capture(0u);

	hip.reset();
	all_destroyed();
	CHECK_EQ(s->active_allocs, 0);
}

/* A failed capture, instantiate or launch never fails inference: the token runs eagerly and nothing leaks. */
void test_hip_graph_eager_fallback(const std::string &mock_lib_path, const std::string &hsaco_path,
                                   mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	mock_hip_state *s = get_state();
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));

	struct Case {
		const char *name;
		int mock_hip_state::*knob;
		int captures; /* completed captures the injected failure still allows */
	};
	const Case cases[] = {
		{"hipStreamBeginCapture", &mock_hip_state::fail_capture, 0},
		{"hipStreamEndCapture", &mock_hip_state::fail_end_capture, 0},
		{"hipGraphInstantiate", &mock_hip_state::fail_instantiate, 1},
		{"hipGraphLaunch", &mock_hip_state::fail_graph_launch, 1},
	};
	ScopedGraphEnv on(nullptr);
	for (const Case &c : cases) {
		reset_state();
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		s->*(c.knob) = 1;
		s->launch_log_count = 0;
		const int launches = s->launch_count;
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->captures, c.captures);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
		/* The whole token ran for real, through the indirect kernels the failed graph would have replayed. */
		CHECK_EQ(static_cast<size_t>(s->launch_count - launches), eager.launches.size());
		CHECK_EQ(count_kernel(host_launches(s), "rope_apply_ind"), 4);
		CHECK_EQ(count_kernel(host_launches(s), "gqa_attention_paged_ind"), 2);
		CHECK_EQ(s->pending_async_ops, 0);

		/* Later tokens do not retry the capture on every step. */
		const int begins = s->capture_begin_calls;
		CHECK_EQ(fx.decode(*hip, 0u, 1u), 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->live_graph_execs, 0);

		/* A new request (the slot is reset) tries again, and succeeds once the runtime does. */
		s->*(c.knob) = 0;
		hip->reset_slot(0u);
		const int captures = s->captures;
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->captures, captures + 1);
		CHECK_EQ(s->live_graph_execs, 1);
		CHECK_EQ(s->illegal_capture_ops, 0);
		hip.reset();
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* A replay that fails to launch drops its graph and runs that token eagerly. */
	reset_state();
	{
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->live_graph_execs, 1);
		s->fail_graph_launch = 1;
		s->launch_log_count = 0;
		const int launches = s->launch_count;
		CHECK_EQ(fx.decode(*hip, 0u, 1u), 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(static_cast<size_t>(s->launch_count - launches), eager.launches.size());
		CHECK_EQ(s->graph_bad_destroys, 0);
	}
	CHECK_EQ(s->active_allocs, 0);
}

/* Graphs stay off when asked to, when the runtime or HSACO lacks what they need, and for steps they cannot freeze. */
void test_hip_graph_disabled_and_ineligible(const std::string &mock_lib_path,
                                            const std::string &hsaco_path,
                                            mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	auto function_name =
		reinterpret_cast<const char *(*)(int)>(dlsym(mock, "mock_hip_function_name"));
	CHECK(function_name != nullptr);
	GraphDecodeFixture fx;
	fx.lib = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	mock_hip_state *s = get_state();
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));

	/* Decodes one token and checks it ran the ordinary eager kernels, with no capture attempt. */
	auto expect_eager_token = [&](ComputeBackend &hip, uint32_t pos) {
		s->launch_log_count = 0;
		const int begins = s->capture_begin_calls;
		CHECK_EQ(fx.decode(hip, 0u, pos), 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->live_graph_execs, 0);
		const auto launched = host_launches(s);
		CHECK_EQ(launched.size(), eager.launches.size());
		for (size_t i = 0u; i < launched.size(); i++)
			CHECK_EQ_STR(launched[i].name, eager.launches[i].name);
	};

	/* 1. CINDER_NO_HIP_GRAPH=1 keeps the eager launches and the step buffer away. */
	{
		ScopedGraphEnv off("1");
		reset_state();
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		expect_eager_token(*hip, 0u);
		expect_eager_token(*hip, 1u);
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->graph_launches, 0);
	}
	CHECK_EQ(s->active_allocs, 0);
	{
		ScopedGraphEnv zero("0"); /* "0" does not disable */
		reset_state();
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
		CHECK_EQ(s->captures, 1);
	}

	ScopedGraphEnv on(nullptr);

	/* 2. An HSACO without the indirect decode kernels: graphs are off, inference runs on the eager kernels. */
	reset_state();
	std::vector<int> core_ind_slots;
	std::vector<int> qsa_ind_slots;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		for (int i = 0; i < s->get_fn_calls; i++) {
			const std::string nm = function_name(i);
			if (legacy_kernel_name(nm) != nm) {
				if (nm.rfind("qsa_", 0) == 0 ||
				    nm.rfind("gqa_attention_sparse", 0) == 0)
					qsa_ind_slots.push_back(i);
				else
					core_ind_slots.push_back(i);
			}
		}
	}
	CHECK_EQ(
		core_ind_slots.size(),
		6u); /* rope, q_temp_scale, KV write, attention, Split-K attention, GQA Split-K attention */
	CHECK_EQ(qsa_ind_slots.size(),
	         5u); /* qsa write/pool/select, sparse attn, sparse Split-K attn */
	for (int slot : core_ind_slots) {
		reset_state();
		s->fail_get_fn_index = slot;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK_EQ(fx.attach(*hip, 64u, 1u), 0);
		expect_eager_token(*hip, 0u);
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. The step buffer is the last allocation of backend creation: when it fails, graphs are off, nothing leaks. */
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
	}
	const int creation_mallocs = s->malloc_count;
	reset_state();
	s->fail_malloc_after = creation_mallocs - 1;
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		s->fail_malloc_after = -1;
		CHECK_EQ(s->active_allocs, eager.created_allocs);
		CHECK_EQ(fx.attach(*hip, 64u, 1u), 0);
		expect_eager_token(*hip, 0u);
	}
	CHECK_EQ(s->active_allocs, 0);

	/* 4. Recurrent history rings advance a cursor kernel argument on the host every step: no graphs while recording. */
	reset_state();
	{
		auto hip = fx.backend(64u, 1u);
		CHECK(hip != nullptr);
		CHECK(hip->set_recurrent_history_mode(true, 2u) == 0);
		expect_eager_token(*hip, 0u);
		CHECK(hip->set_recurrent_history_mode(false, 0u) == 0);
		CHECK_EQ(fx.decode(*hip, 0u, 1u), 0);
		CHECK_EQ(s->captures, 1);
	}

	/*
	 * 5. QSA + PLE layers capture via indirect QSA decode kernels: dense steps (pos + 1 <= indexer_top_k)
	 *    share one captured graph, crossing indexer_top_k captures a sparse-mode graph that replays on
	 *    subsequent tokens, and missing any indirect QSA kernel falls back to eager decode cleanly.
	 */
	TempFile qsa_tf;
	write_minimal_qwen4exp_ple_qsa_gguf(qsa_tf, 64u);
	GgufFile qsa_gguf;
	ModelConfig qsa_cfg;
	CHECK(qsa_gguf.open(qsa_tf.path) == 0);
	CHECK(qsa_gguf.parse_model_config(qsa_cfg) == 0);
	reset_state();
	{
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(qsa_gguf, qsa_cfg, 0u, 1u, true, true) == 0);
		CHECK(hip->alloc_state_paged(
			      KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);
		const int32_t tok = 5;
		/* pos = 0, 1: end_pos <= indexer_top_k (2) -> dense QSA graph (capture once, replay once). */
		for (uint32_t pos = 0u; pos < 2u; pos++) {
			s->launch_log_count = 0;
			s->graph_node_log_count = 0;
			CHECK(hip->set_ple_tokens_slot(0u, &tok, pos, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, pos, 1u) == 0);
			CHECK_EQ(s->captures, 1);
			CHECK_EQ(s->graph_launches, static_cast<int>(pos + 1u));
			if (pos == 0u) {
				const auto nodes = graph_nodes(s);
				CHECK_EQ(count_kernel(nodes, "qsa_write_raw_k_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_pool_keys_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_select_blocks_ind"), 0);
				CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), 2);
			} else {
				CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 0);
			}
		}
		/* pos = 2, 3: end_pos > indexer_top_k (2) -> sparse QSA graph (capture once, replay once). */
		for (uint32_t pos = 2u; pos < 4u; pos++) {
			s->launch_log_count = 0;
			s->graph_node_log_count = 0;
			CHECK(hip->set_ple_tokens_slot(0u, &tok, pos, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, pos, 1u) == 0);
			CHECK_EQ(s->captures, 2);
			CHECK_EQ(s->graph_launches, static_cast<int>(pos + 1u));
			if (pos == 2u) {
				const auto nodes = graph_nodes(s);
				CHECK_EQ(count_kernel(nodes, "qsa_write_raw_k_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_pool_keys_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "qsa_select_blocks_ind"), 1);
				CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), 3);
				CHECK_EQ(count_kernel(nodes, "gqa_attention_sparse_ind") +
				                 count_kernel(nodes,
				                              "gqa_attention_sparse_splitk_ind"),
				         1);
			}
		}
		/* Scope disable_lookup disables HIP Graph capture for both slot and 1-item batched decode. */
		{
			cinder::scope::ScopePlan no_lookup{};
			no_lookup.disable_lookup = true;
			const int prev_captures = s->captures;
			const int prev_launches = s->graph_launches;

			auto *hip_scope = hip->scope_capability();
			CHECK(hip_scope != nullptr);
			hip_scope->set_scope_context(&no_lookup, nullptr);
			s->launch_log_count = 0;
			CHECK(hip->set_ple_tokens_slot(0u, &tok, 4u, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 4u, 1u) == 0);
			CHECK_EQ(s->captures, prev_captures);
			CHECK_EQ(s->graph_launches, prev_launches);
			CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 1);

			hip_scope->set_scope_context(nullptr, nullptr);
			const cinder::scope::ScopePlan *bplans[1] = {&no_lookup};
			cinder::scope::ScopeStepCapture *bcaps[1] = {nullptr};
			hip_scope->set_scope_context_batched(bplans, bcaps, 1u);
			const BatchItem item{0u, 5u};
			s->launch_log_count = 0;
			CHECK(hip->set_ple_tokens_batched(&item, &tok, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_batched(0u, 1u, &item, 1u) == 0);
			CHECK_EQ(s->captures, prev_captures);
			CHECK_EQ(s->graph_launches, prev_launches);
			CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 1);

			hip_scope->set_scope_context_batched(nullptr, nullptr, 0u);
			const BatchItem item_ok{0u, 6u};
			s->launch_log_count = 0;
			CHECK(hip->set_ple_tokens_batched(&item_ok, &tok, 1u) == 0);
			CHECK(hip->embed_tokens(&tok, 1u) == 0);
			CHECK(hip->run_layer_range_batched(0u, 1u, &item_ok, 1u) == 0);
			CHECK_EQ(s->captures, prev_captures);
			CHECK_EQ(s->graph_launches, prev_launches + 1);
		}
		CHECK(hip->sync() == 0);
	}
	CHECK_EQ(s->active_allocs, 0);

	/* Missing any indirect QSA kernel leaves QSA layers eager while keeping non-QSA graphs working. */
	for (int slot : qsa_ind_slots) {
		reset_state();
		s->fail_get_fn_index = slot;
		auto hip = create_hip_backend(mock_lib_path, hsaco_path);
		CHECK(hip != nullptr);
		CHECK(hip->load_model(qsa_gguf, qsa_cfg, 0u, 1u, true, true) == 0);
		CHECK(hip->alloc_state_paged(
			      KvPoolConfig{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16}) == 0);
		const int32_t tok = 5;
		s->launch_log_count = 0;
		CHECK(hip->set_ple_tokens_slot(0u, &tok, 0u, 1u) == 0);
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		CHECK(hip->run_layer_range_slot(0u, 1u, 0u, 0u, 1u) == 0);
		CHECK_EQ(s->capture_begin_calls, 0);
		CHECK_EQ(count_kernel(host_launches(s), "qsa_write_raw_k"), 1);
		CHECK_EQ(count_kernel(host_launches(s), "rope_apply_ind"), 0);
		CHECK(hip->sync() == 0);
	}
	CHECK_EQ(s->active_allocs, 0);
}

/*
 * EngineOptions::enable_hip_graph reaches every HIP backend through ComputeBackend::set_hip_graph_enabled: the
 * switch belongs to one backend, never to the process, and never goes through CINDER_NO_HIP_GRAPH.
 */
void test_hip_graph_per_backend_option(const std::string &mock_lib_path,
                                       const std::string &hsaco_path,
                                       mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));
	GraphDecodeFixture fx;
	fx.lib = mock_lib_path;
	fx.hsaco = hsaco_path;
	CHECK(fx.open());
	mock_hip_state *s = get_state();
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));

	ScopedGraphEnv on(nullptr);
	/* Decodes one token and checks it ran the ordinary eager kernels, with no capture attempt. */
	auto expect_eager_token = [&](ComputeBackend &hip, uint32_t pos) {
		s->launch_log_count = 0;
		const int begins = s->capture_begin_calls;
		CHECK_EQ(fx.decode(hip, 0u, pos), 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		const auto launched = host_launches(s);
		CHECK_EQ(launched.size(), eager.launches.size());
		for (size_t i = 0u; i < launched.size(); i++)
			CHECK_EQ_STR(launched[i].name, eager.launches[i].name);
	};

	/* 1. A backend switched off before its first token never records, and the switch leaves the environment alone. */
	reset_state();
	auto off = fx.backend(64u, 1u);
	CHECK(off != nullptr);
	off->set_hip_graph_enabled(false);
	CHECK(std::getenv(kHipGraphDisableEnv) == nullptr);
	CHECK(!hip_graph_disabled_by_env());
	expect_eager_token(*off, 0u);
	expect_eager_token(*off, 1u);
	CHECK_EQ(s->captures, 0);
	CHECK_EQ(s->graph_launches, 0);

	/* 2. Another backend of the same process still records and replays: the switch is per backend. */
	auto live = fx.backend(64u, 1u);
	CHECK(live != nullptr);
	CHECK_EQ(fx.decode(*live, 0u, 0u), 0);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(fx.decode(*live, 0u, 1u), 0);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_launches, 2);
	expect_eager_token(
		*off, 2u); /* the switched-off backend stays eager while the other one replays */
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_launches, 2);

	/* 3. Switching a backend off while it holds graphs destroys them and returns it to the eager kernels. */
	live->set_hip_graph_enabled(false);
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	expect_eager_token(*live, 2u);
	CHECK_EQ(s->captures, 1);

	/* 4. Switching a backend back on records again, without touching the other backend. */
	off->set_hip_graph_enabled(true);
	CHECK_EQ(fx.decode(*off, 0u, 3u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(fx.decode(*off, 0u, 4u), 0);
	CHECK_EQ(s->captures, 2);
	expect_eager_token(*live, 3u);
	CHECK(std::getenv(kHipGraphDisableEnv) == nullptr);

	live.reset();
	off.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	CHECK_EQ(s->active_allocs, 0);
}

} /* namespace cinder::hip_mock_test */
