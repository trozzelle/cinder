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

void test_hip_graph_decode(const std::string &mock_lib_path, const std::string &hsaco_path,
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

	/* 1. The eager reference: one decode token of the 2-layer model with graphs off. */
	EagerReference eager;
	CHECK(eager_reference(fx, s, reset_state, eager));
	const std::vector<NodeView> &ref = eager.launches;
	CHECK(ref.size() > kEagerHead + kEagerTail);
	CHECK_EQ_STR(ref.front().name, "embed_lookup");
	CHECK_EQ_STR(ref[ref.size() - 2u].name, "rmsnorm");
	CHECK(ref.back().name.rfind("matmul_", 0u) == 0u);
	CHECK_EQ(count_kernel(ref, "rope_apply"), 4);
	CHECK_EQ(count_kernel(ref, "kv_cache_write_paged"), 2);
	CHECK_EQ(count_kernel(ref, "gqa_attention_paged"), 2);
	const size_t body = ref.size() - kEagerHead - kEagerTail;

	/* 2. Graphs on: the first decode token captures its layer range once; the rest of the token stays eager. */
	ScopedGraphEnv on(nullptr);
	reset_state();
	auto hip = create_hip_backend(mock_lib_path, hsaco_path);
	CHECK(hip != nullptr);
	CHECK_EQ(s->active_allocs,
	         eager.created_allocs + 1); /* the 64-byte DecodeStepArgs buffer */
	CHECK_EQ(fx.attach(*hip, 768u, 2u), 0);
	s->launch_log_count = 0;
	s->copy_log_count = 0;
	const int launches0 = s->launch_count;
	CHECK_EQ(fx.decode(*hip, 0u, 0u), 0);
	CHECK_EQ(s->capture_begin_calls, 1);
	CHECK_EQ(s->captures, 1);
	CHECK_EQ(s->graph_instantiates, 1);
	CHECK_EQ(s->graph_launches, 1);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->live_graph_execs, 1);
	CHECK_EQ(s->capture_active, 0);
	CHECK_EQ(s->illegal_capture_ops,
	         0); /* no host copy, sync or allocation inside the captured body */
	CHECK_EQ(s->pending_async_ops, 0);
	CHECK_EQ(s->launch_count - launches0, static_cast<int>(kEagerHead + kEagerTail));
	CHECK_EQ(s->captured_kernel_nodes, static_cast<int>(body));
	CHECK_EQ(s->graph_replayed_nodes, static_cast<int>(body));
	{
		/* Same kernels in the same order and geometry as the eager body, the position-dependent ones indirect. */
		const auto nodes = graph_nodes(s);
		CHECK_EQ(nodes.size(), body);
		for (size_t i = 0u; i < body; i++) {
			CHECK_EQ_STR(legacy_kernel_name(nodes[i].name), ref[kEagerHead + i].name);
			for (int k = 0; k < 3; k++) {
				CHECK_EQ(nodes[i].g[k], ref[kEagerHead + i].g[k]);
				CHECK_EQ(nodes[i].b[k], ref[kEagerHead + i].b[k]);
			}
		}
		CHECK_EQ(count_kernel(nodes, "rope_apply_ind"), 4);
		CHECK_EQ(count_kernel(nodes, "kv_cache_write_paged_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "rope_apply") +
		                 count_kernel(nodes, "kv_cache_write_paged") +
		                 count_kernel(nodes, "gqa_attention_paged") +
		                 count_kernel(nodes, "gqa_attention_paged_splitk"),
		         0);
		/* DecodeStepArgs reach the device before the graph, outside the capture, and every indirect kernel reads them. */
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		for (const NodeView &n : nodes) {
			if (n.name == "rope_apply_ind")
				CHECK_EQ(n.a[kRopeStepArg], reinterpret_cast<uintptr_t>(dev));
			else if (n.name == "kv_cache_write_paged_ind")
				CHECK_EQ(n.a[kKvWriteStepArg], reinterpret_cast<uintptr_t>(dev));
			else if (n.name == "gqa_attention_paged_ind")
				CHECK_EQ(n.a[kAttnStepArg], reinterpret_cast<uintptr_t>(dev));
		}
		CHECK_EQ(dev->pos, 0u);
		CHECK_EQ(dev->n_kv, 1u);
		CHECK_EQ(dev->slot_id, 0u);
		CHECK_EQ(dev->flags, 0u);
	}

	/* 3. Tokens 1..17 replay it: no recapture (also across the KV block boundary at position 16), one graph launch
	 * per token, only the eager head and tail kernels enqueued, and the step args follow the position. */
	for (uint32_t pos = 1u; pos <= 17u; pos++) {
		s->copy_log_count = 0;
		const int launches = s->launch_count;
		const int h2d = s->h2d_memcpy_count;
		CHECK_EQ(fx.decode(*hip, 0u, pos), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, static_cast<int>(pos) + 1);
		CHECK_EQ(s->launch_count - launches, static_cast<int>(kEagerHead + kEagerTail));
		CHECK_EQ(s->h2d_memcpy_count - h2d,
		         (pos % kKvBlockSize == 0u) ? 2 : 1); /* step args (+ the new block) */
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		CHECK_EQ(dev->pos, pos);
		CHECK_EQ(dev->n_kv, pos + 1u);
		CHECK_EQ(dev->slot_id, 0u);
		CHECK_EQ(s->illegal_capture_ops, 0);
		CHECK_EQ(s->pending_async_ops, 0);
	}
	CHECK_EQ(s->graph_node_log_count, static_cast<int>(body)); /* nothing was recorded again */
	CHECK_EQ(s->live_graph_execs, 1);

	/* 4. Another slot has its own state buffers, hence its own graph; the first slot's graph stays valid. */
	s->copy_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 1u, 0u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->live_graph_execs, 2);
	{
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		CHECK_EQ(dev->slot_id, 1u);
		CHECK_EQ(dev->pos, 0u);
	}
	CHECK_EQ(fx.decode(*hip, 0u, 18u), 0);
	CHECK_EQ(fx.decode(*hip, 1u, 1u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->graph_launches, 18 + 1 + 2);

	/* 5. A prefill chunk (n_tokens > 1) never takes the graph path: it runs the ordinary position-argument kernels. */
	{
		const int captures = s->captures;
		const int begins = s->capture_begin_calls;
		const std::vector<int32_t> chunk(3u, 2);
		CHECK(hip->embed_tokens(chunk.data(), 3u) == 0);
		s->launch_log_count = 0;
		CHECK(hip->run_layer_range_slot(0u, fx.cfg.n_layers, 0u, 100u, 3u) == 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->captures, captures);
		const auto launched = host_launches(s);
		CHECK_EQ(count_kernel(launched, "rope_apply"), 4);
		CHECK_EQ(count_kernel(launched, "rope_apply_ind"), 0);
		CHECK(hip->sync() == 0);
	}

	/* 6. A batch of one is a single-token decode too (the engine's decode loop calls the batched entry point): it
	 * replays slot 0's graph, while a batch of two keeps the batched kernels. */
	{
		const int captures = s->captures;
		const int replays = s->graph_launches;
		const int32_t tok = 3;
		CHECK(hip->embed_tokens(&tok, 1u) == 0);
		const BatchItem one[1] = {{0u, 19u}};
		s->launch_log_count = 0;
		s->copy_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, fx.cfg.n_layers, one, 1u) == 0);
		CHECK(hip->sync() == 0);
		CHECK_EQ(s->captures, captures);
		CHECK_EQ(s->graph_launches, replays + 1);
		CHECK_EQ(host_launches(s).size(),
		         0u); /* the layer range is one graph launch, nothing else enqueued */
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		CHECK_EQ(dev->pos, 19u);
		CHECK_EQ(dev->slot_id, 0u);

		const std::vector<int32_t> two_tok(2u, 3);
		const BatchItem two[2] = {{0u, 20u}, {1u, 2u}};
		CHECK(hip->embed_tokens(two_tok.data(), 2u) == 0);
		const int begins = s->capture_begin_calls;
		s->launch_log_count = 0;
		CHECK(hip->run_layer_range_batched(0u, fx.cfg.n_layers, two, 2u) == 0);
		CHECK(hip->sync() == 0);
		CHECK_EQ(s->capture_begin_calls, begins);
		CHECK_EQ(s->graph_launches, replays + 1);
		const auto launched = host_launches(s);
		CHECK_EQ(count_kernel(launched, "rope_apply_batched"), 4);
		CHECK_EQ(count_kernel(launched, "rope_apply_ind"), 0);
	}

	hip.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
	CHECK_EQ(s->active_allocs, 0);
}

/* The attention split count is baked into the recorded grid, so a step with another count records its own graph. */
void test_hip_graph_split_k_shapes(const std::string &mock_lib_path, const std::string &hsaco_path,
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
	auto hip = fx.backend(1024u, 1u);
	CHECK(hip != nullptr);

	/* Fewer than 512 KV rows: one attention pass. */
	s->graph_node_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u, 10u), 0);
	CHECK_EQ(s->captures, 1);
	{
		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 0);
		CHECK_EQ(count_kernel(nodes, "gqa_splitk_reduce"), 0);
	}

	/* 601 KV rows: two attention splits (grid z) merged by the reduce kernel. */
	s->graph_node_log_count = 0;
	s->copy_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
	CHECK_EQ(s->captures, 2);
	const DecodeStepArgs *dev = uploaded_step_args(s);
	CHECK(dev != nullptr);
	{
		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_ind"), 0);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 2);
		CHECK_EQ(count_kernel(nodes, "gqa_splitk_reduce"), 2);
		for (const NodeView &n : nodes) {
			if (n.name != "gqa_attention_paged_splitk_ind")
				continue;
			CHECK_EQ(n.g[2], 2u);
			CHECK_EQ(n.a[16], 2u); /* n_splits */
			CHECK_EQ(n.a[kAttnStepArg], reinterpret_cast<uintptr_t>(dev));
		}
	}

	/* Positions with the same split count replay their graph. */
	CHECK_EQ(fx.decode(*hip, 0u, 11u), 0);
	CHECK_EQ(fx.decode(*hip, 0u, 601u), 0);
	CHECK_EQ(s->captures, 2);
	CHECK_EQ(s->graph_launches, 4);
	CHECK_EQ(s->live_graph_execs, 2);

	/* 801 KV rows: three splits. */
	s->graph_node_log_count = 0;
	CHECK_EQ(fx.decode(*hip, 0u, 800u), 0);
	CHECK_EQ(s->captures, 3);
	CHECK_EQ(s->live_graph_execs, 3);
	{
		const auto nodes = graph_nodes(s);
		CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 2);
		for (const NodeView &n : nodes) {
			if (n.name == "gqa_attention_paged_splitk_ind") {
				CHECK_EQ(n.g[2], 3u);
				CHECK_EQ(n.a[16], 3u);
			}
		}
	}
	CHECK_EQ(s->illegal_capture_ops, 0);

	hip.reset();
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->active_allocs, 0);
}

/* GQA-grouped Split-K FlashDecoding: eager & graph dispatch across group sizes / head_dims, 64-split cap, and fallbacks. */
void test_hip_gqa_splitk_grouped(const std::string &mock_lib_path, const std::string &hsaco_path,
                                 mock_hip_state *(*get_state)(), void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	CHECK(register_graph_signatures(mock));

	auto count_launches = [](const mock_hip_state *s, const char *name) -> int {
		int n = 0;
		for (int i = 0; i < s->launch_log_count; i++) {
			if (std::strcmp(s->launch_log[i].name, name) == 0)
				n++;
		}
		return n;
	};

	/* 1. Eager GQA 4:1 (nh=8, nkv=2, hd=128): grouped Split-K with gx=2, gz=4 at pos=600, capped at 64 at pos=16383. */
	{
		GraphDecodeFixture fx;
		fx.lib = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(128u, 8u, 2u));
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(16384u, 1u);
		CHECK(hip != nullptr);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 510u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged"), 2);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk"), 0);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 2);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk"), 0);
		CHECK_EQ(count_launches(s, "gqa_splitk_reduce"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk_gqa") == 0) {
				CHECK_EQ(r.gx, 2u);
				CHECK_EQ(r.gy, 1u);
				CHECK_EQ(r.gz, 4u); /* 601 / 128 = 4 */
				CHECK_EQ(r.bx, 128u);
				CHECK_EQ(r.shared, 4u * 128u * sizeof(float));
			} else if (std::strcmp(r.name, "gqa_splitk_reduce") == 0) {
				CHECK_EQ(r.gx, 8u);
				CHECK_EQ(r.gy, 1u);
			}
		}

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 16383u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk_gqa") == 0) {
				CHECK_EQ(r.gx, 2u);
				CHECK_EQ(r.gz, 64u); /* kMaxGqaSplitK */
			}
		}

		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 2. Group-size selection across GQA ratios and head_dims: (nh=16,nkv=2,hd=64 -> gx=4), (nh=6,nkv=1,hd=256 -> gx=2). */
	struct GroupCase {
		uint32_t hd, nh, nkv, exp_gx;
	};
	const GroupCase cases[] = {
		{64u, 16u, 2u, 4u}, /* gqa_ratio=8 -> grp_sz=4 -> 4 groups */
		{256u, 6u, 1u, 2u}, /* gqa_ratio=6 -> grp_sz=3 -> 2 groups */
	};
	for (const GroupCase &c : cases) {
		GraphDecodeFixture fx;
		fx.lib = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(c.hd, c.nh, c.nkv));
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(1024u, 1u);
		CHECK(hip != nullptr);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk_gqa") == 0) {
				CHECK_EQ(r.gx, c.exp_gx);
				CHECK_EQ(r.shared, 4u * c.hd * sizeof(float));
			}
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. Non-standard head_dim=96 with GQA 4:1 falls back to ungrouped gqa_attention_paged_splitk. */
	{
		GraphDecodeFixture fx;
		fx.lib = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(96u, 8u, 2u));
		ScopedGraphEnv off("1");
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(1024u, 1u);
		CHECK(hip != nullptr);

		s->launch_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk_gqa"), 0);
		CHECK_EQ(count_launches(s, "gqa_attention_paged_splitk"), 2);
		for (int i = 0; i < s->launch_log_count; i++) {
			const auto &r = s->launch_log[i];
			if (std::strcmp(r.name, "gqa_attention_paged_splitk") == 0) {
				CHECK_EQ(r.gx, 8u);
				CHECK_EQ(r.gz, 2u); /* ungrouped 601 / 256 = 2 */
			}
		}
		hip.reset();
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 4. HIP Graph capture & replay with gqa_attention_paged_splitk_gqa_ind (nh=8, nkv=2, hd=128). */
	{
		GraphDecodeFixture fx;
		fx.lib = mock_lib_path;
		fx.hsaco = hsaco_path;
		CHECK(fx.open(128u, 8u, 2u));
		ScopedGraphEnv on(nullptr);
		reset_state();
		mock_hip_state *s = get_state();
		auto hip = fx.backend(1024u, 1u);
		CHECK(hip != nullptr);

		s->graph_node_log_count = 0;
		s->copy_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 600u), 0);
		CHECK_EQ(s->captures, 1);
		const DecodeStepArgs *dev = uploaded_step_args(s);
		CHECK(dev != nullptr);
		{
			const auto nodes = graph_nodes(s);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_gqa_ind"), 2);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_ind"), 0);
			CHECK_EQ(count_kernel(nodes, "gqa_splitk_reduce"), 2);
			for (const NodeView &n : nodes) {
				if (n.name != "gqa_attention_paged_splitk_gqa_ind")
					continue;
				CHECK_EQ(n.g[0], 2u);
				CHECK_EQ(n.g[2], 4u);
				CHECK_EQ(n.a[16], 4u); /* n_splits */
				CHECK_EQ(n.a[kAttnStepArg], reinterpret_cast<uintptr_t>(dev));
			}
		}

		/* Same split count (602 / 128 = 4) replays cached graph; 769 / 128 = 6 re-captures. */
		CHECK_EQ(fx.decode(*hip, 0u, 601u), 0);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_launches, 2);

		s->graph_node_log_count = 0;
		CHECK_EQ(fx.decode(*hip, 0u, 768u), 0);
		CHECK_EQ(s->captures, 2);
		{
			const auto nodes = graph_nodes(s);
			CHECK_EQ(count_kernel(nodes, "gqa_attention_paged_splitk_gqa_ind"), 2);
			for (const NodeView &n : nodes) {
				if (n.name == "gqa_attention_paged_splitk_gqa_ind") {
					CHECK_EQ(n.g[0], 2u);
					CHECK_EQ(n.g[2], 6u);
					CHECK_EQ(n.a[16], 6u);
				}
			}
		}
		CHECK_EQ(s->illegal_capture_ops, 0);

		hip.reset();
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->active_allocs, 0);
	}
}

} /* namespace cinder::hip_mock_test */
