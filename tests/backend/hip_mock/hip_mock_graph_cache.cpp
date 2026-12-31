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

void test_hip_graph_api_and_env(const std::string &mock_lib_path)
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	const HipGraphApi api = load_hip_graph_api(mock);
	CHECK(api.available());

	/* A runtime without graph support (libSystem exports none of the six entry points) resolves to nothing. */
	void *sys = dlopen("/usr/lib/libSystem.B.dylib", RTLD_NOW | RTLD_LOCAL);
	CHECK(sys != nullptr);
	const HipGraphApi none = load_hip_graph_api(sys);
	CHECK(!none.available());
	CHECK(none.stream_begin_capture == nullptr && none.stream_end_capture == nullptr &&
	      none.graph_instantiate == nullptr && none.graph_launch == nullptr &&
	      none.graph_destroy == nullptr && none.graph_exec_destroy == nullptr);
	CHECK(!HipGraphApi{}.available());

	/* A single missing entry point disables graphs: a half-resolved API could capture but never replay or free. */
	for (int missing = 0; missing < 6; missing++) {
		HipGraphApi part = api;
		switch (missing) {
		case 0:
			part.stream_begin_capture = nullptr;
			break;
		case 1:
			part.stream_end_capture = nullptr;
			break;
		case 2:
			part.graph_instantiate = nullptr;
			break;
		case 3:
			part.graph_launch = nullptr;
			break;
		case 4:
			part.graph_destroy = nullptr;
			break;
		default:
			part.graph_exec_destroy = nullptr;
			break;
		}
		CHECK(!part.available());
	}

	/* CINDER_NO_HIP_GRAPH: unset, empty and "0" leave graphs on, anything else turns them off. */
	ScopedGraphEnv env(nullptr);
	CHECK(!hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "", 1);
	CHECK(!hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "0", 1);
	CHECK(!hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "1", 1);
	CHECK(hip_graph_disabled_by_env());
	::setenv(kHipGraphDisableEnv, "true", 1);
	CHECK(hip_graph_disabled_by_env());
	::unsetenv(kHipGraphDisableEnv);
}

void test_hip_graph_cache(const std::string &mock_lib_path, mock_hip_state *(*get_state)(),
                          void (*reset_state)())
{
	void *mock = dlopen(mock_lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	CHECK(mock != nullptr);
	const HipGraphApi api = load_hip_graph_api(mock);
	CHECK(api.available());
	GraphStepRig rig;
	mock_hip_state *s = get_state();
	const HipGraphKey key{0u, 4u, 1u, 2u, 7u, 0u};
	constexpr int kKernels = 5;

	/* 1. One capture, then every step replays: a single hipGraphLaunch and no per-kernel launches. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		CHECK(cache.needs_capture(key));
		CHECK(!cache.contains(key));
		for (int i = 0; i < 10; i++) {
			bool used = false;
			uint64_t aux = 0u;
			CHECK_EQ(cache.run_or_capture(key, rig.stream,
			                              rig.step(kKernels, &aux, 0xC0FFEEu), &used,
			                              &aux),
			         0);
			CHECK(used);
			CHECK_EQ(aux, 0xC0FFEEu); /* recorded once, restored on every replay */
		}
		CHECK_EQ(rig.runs, 1);
		CHECK_EQ(s->capture_begin_calls, 1);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->graph_instantiates, 1);
		CHECK_EQ(s->graph_launches, 10);
		CHECK_EQ(s->live_graphs,
		         0); /* the source graph is destroyed right after instantiation */
		CHECK_EQ(s->live_graph_execs, 1);
		CHECK_EQ(s->launch_count,
		         0); /* the recording executes nothing and replays enqueue no kernel */
		CHECK_EQ(s->captured_kernel_nodes, kKernels);
		CHECK_EQ(s->graph_replayed_nodes, 10 * kKernels);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(s->graph_node_log_count, kKernels);
		for (int i = 0; i < kKernels; i++) {
			CHECK_EQ_STR(s->graph_node_log[i].name, "graph_step_kernel");
			CHECK_EQ(s->graph_node_log[i].gx, static_cast<unsigned int>(i) + 1u);
		}
		CHECK_EQ(cache.size(), 1u);
		CHECK(cache.contains(key));
		CHECK(!cache.needs_capture(key));
		cache.invalidate_all();
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(s->live_graph_execs, 0);
		cache.invalidate_all(); /* idempotent */
		CHECK_EQ(s->graph_bad_destroys, 0);
		CHECK(cache.needs_capture(key));
	}
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);

	/* 2. Every key field selects its own graph; the original key still hits. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		HipGraphKey variants[7] = {key, key, key, key, key, key, key};
		variants[1].v_start++;
		variants[2].v_end++;
		variants[3].slot_id++;
		variants[4].matmul_path++;
		variants[5].kv_gen++;
		variants[6].shape++;
		for (const HipGraphKey &k : variants)
			CHECK_EQ(cache.run_or_capture(k, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->captures, 7);
		CHECK_EQ(cache.size(), 7u);
		for (const HipGraphKey &k : variants)
			CHECK_EQ(cache.run_or_capture(k, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->captures, 7); /* all replays */
		CHECK_EQ(s->graph_launches, 14);
		CHECK_EQ(rig.runs, 7);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 3. Beyond kMaxEntries the least recently used graph is evicted and its executable destroyed. */
	reset_state();
	CHECK(rig.init(mock));
	{
		static_assert(HipGraphDecodeCache::kMaxEntries == 8u,
		              "the eviction walk below assumes 8 entries");
		HipGraphDecodeCache cache;
		cache.init(api);
		auto key_n = [&](uint32_t n) {
			HipGraphKey k = key;
			k.shape = n;
			return k;
		};
		for (uint32_t n = 0u; n < 8u; n++)
			CHECK_EQ(cache.run_or_capture(key_n(n), rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(cache.size(), 8u);
		CHECK_EQ(s->live_graph_execs, 8);
		CHECK_EQ(cache.run_or_capture(key_n(0u), rig.stream, rig.step(kKernels)),
		         0); /* touch key 0 */
		CHECK_EQ(s->captures, 8);
		CHECK_EQ(cache.run_or_capture(key_n(8u), rig.stream, rig.step(kKernels)),
		         0); /* evicts key 1, not key 0 */
		CHECK_EQ(s->captures, 9);
		CHECK_EQ(cache.size(), 8u);
		CHECK_EQ(s->live_graph_execs, 8);
		CHECK(cache.contains(key_n(0u)));
		CHECK(!cache.contains(key_n(1u)));
		CHECK(cache.contains(key_n(2u)) && cache.contains(key_n(8u)));
		CHECK_EQ(cache.run_or_capture(key_n(1u), rig.stream, rig.step(kKernels)),
		         0); /* re-capture, evicts key 2 */
		CHECK_EQ(s->captures, 10);
		CHECK(!cache.contains(key_n(2u)) && cache.contains(key_n(0u)));
		CHECK_EQ(s->live_graph_execs, 8);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 4a. hipStreamBeginCapture fails: the step runs eagerly, graphs stay off until the cache is invalidated. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_capture = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 1);
		CHECK_EQ(s->launch_count, kKernels); /* the step really ran, kernel by kernel */
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK(!cache.needs_capture(
			key)); /* a failed capture is not retried on every step */
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 1);
		CHECK_EQ(s->launch_count, 2 * kKernels);
		s->fail_capture = 0;
		cache.invalidate_all(); /* re-enables capturing */
		CHECK(cache.needs_capture(key));
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(used);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->launch_count, 2 * kKernels);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 4b. hipGraphInstantiate fails after a complete capture: the graph is destroyed, the step runs eagerly. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_instantiate = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 2); /* recorded once, then run for real */
		CHECK_EQ(s->captured_kernel_nodes, kKernels);
		CHECK_EQ(s->launch_count, kKernels);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->graph_bad_destroys, 0);
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 1); /* no retry until invalidate_all() */
	}
	CHECK_EQ(s->live_graphs, 0);

	/* 4c. hipStreamEndCapture fails (invalidated capture): nothing leaks and the stream is no longer capturing. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_end_capture = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 2);
		CHECK_EQ(s->captures, 0);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(s->launch_count, kKernels);
	}

	/* 4d. hipGraphLaunch fails, both right after a capture and on a cached graph: the entry is dropped and the
	 * step runs eagerly. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_graph_launch = 1;
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->captures, 1);
		CHECK_EQ(s->launch_count, kKernels);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(cache.size(), 0u);
		s->fail_graph_launch = 0;
		cache.invalidate_all();
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(used);
		CHECK_EQ(s->live_graph_execs, 1);
		const int launches = s->launch_count;
		s->fail_graph_launch = 1;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used),
		         0); /* cached replay fails */
		CHECK(!used);
		CHECK_EQ(s->launch_count, launches + kKernels);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(s->graph_bad_destroys, 0);
	}

	/* 4e. The step itself fails while capturing: the capture is closed without a leaked graph and the error of
	 * the eager retry is returned. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		s->fail_launch_after = 2; /* the third kernel launch (and every later one) fails */
		bool used = true;
		CHECK(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used) != 0);
		CHECK(!used);
		CHECK_EQ(s->live_graphs, 0);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(s->capture_active, 0);
		CHECK_EQ(cache.size(), 0u);
		s->fail_launch_after = -1;
		cache.invalidate_all();
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(used);
	}
	CHECK_EQ(s->live_graph_execs, 0);

	/* 5. Without a usable API (none, or only part of it) and without a stream the step simply runs eagerly. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(HipGraphApi{});
		CHECK(!cache.needs_capture(key));
		bool used = true;
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(rig.runs, 1);
		CHECK_EQ(s->launch_count, kKernels);
		CHECK_EQ(s->capture_begin_calls, 0);

		HipGraphApi part = api;
		part.graph_exec_destroy = nullptr;
		cache.init(part);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 0);

		cache.init(api);
		CHECK_EQ(cache.run_or_capture(key, nullptr, rig.step(kKernels), &used), 0);
		CHECK(!used);
		CHECK_EQ(s->capture_begin_calls, 0);
	}

	/* 6. Re-installing the API and destroying the cache drop every executable. */
	reset_state();
	CHECK(rig.init(mock));
	{
		HipGraphDecodeCache cache;
		cache.init(api);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->live_graph_execs, 1);
		cache.init(api);
		CHECK_EQ(s->live_graph_execs, 0);
		CHECK_EQ(cache.size(), 0u);
		CHECK_EQ(cache.run_or_capture(key, rig.stream, rig.step(kKernels)), 0);
		CHECK_EQ(s->live_graph_execs, 1);
	}
	CHECK_EQ(s->live_graph_execs, 0);
	CHECK_EQ(s->live_graphs, 0);
	CHECK_EQ(s->graph_bad_destroys, 0);
}

} /* namespace cinder::hip_mock_test */
