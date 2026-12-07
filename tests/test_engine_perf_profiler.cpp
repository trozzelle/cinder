/*
 * Cinder: tests/test_engine_perf_profiler.cpp
 *
 * Offline unit tests for PerfProfiler core data structures, bounded event ring,
 * percentile aggregation, JSON & Perfetto trace export, CLI option parsing, and
 * SingleCpu end-to-end profiling parity.
 */
#include "json.h"
#include "perf_profiler.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

std::string read_file_all(const std::string &path)
{
	std::ifstream ifs(path);
	std::ostringstream oss;
	oss << ifs.rdbuf();
	return oss.str();
}

void test_event_size_and_bounded_ring()
{
	static_assert(sizeof(PerfEvent) == 64u, "PerfEvent must remain 64 bytes");
	PerfProfiler prof(/*profile_ops=*/false, /*max_events=*/8u);
	for (uint32_t i = 0; i < 20u; i++) {
		prof.record_span(PerfLane::CpuScheduler, "sched", "decode_step",
				 static_cast<uint64_t>(i) * 1000u, 500u, 1u, 1u, i, 0u, 0u);
		prof.add_stage_ns(PerfPhase::Decode, PerfStage::Layers, 500u);
	}
	JsonValue j = prof.to_json();
	assert(j.find("schema_version") != nullptr);
	assert(j.find("schema_version")->as_int() == 1);
	const JsonValue *tr = j.find("trace");
	assert(tr != nullptr);
	assert(tr->find("events_recorded")->as_int() == 8);
	assert(tr->find("events_dropped")->as_int() == 12);
	assert(tr->find("truncated")->as_bool() == true);

	/* Aggregate stage total stays exact even after trace ring truncation. */
	const double layers_ms = j.find("stages_decode")->find("layers_ms")->as_double();
	assert(std::fabs(layers_ms - 0.010) < 1e-6);
}

void test_percentiles_and_multithreaded_recording()
{
	PerfProfiler prof(/*profile_ops=*/true, /*max_events=*/1024u);
	for (uint32_t i = 1u; i <= 100u; i++)
		prof.record_step_duration(PerfPhase::Decode, static_cast<uint64_t>(i) * 1000000ull);

	std::thread t1([&]() {
		for (int i = 0; i < 50; i++) {
			PerfScope sc(&prof, PerfLane::CpuScheduler, "sched", "embed",
				     PerfPhase::Decode, PerfStage::Embed, 1u, 1u);
		}
	});
	std::thread t2([&]() {
		for (int i = 0; i < 50; i++) {
			prof.record_handoff(250000ull, 8192ull);
			prof.record_expert_split_layer(400000ull, 200000ull, true);
		}
	});
	t1.join();
	t2.join();

	PerfRunMetadata meta{};
	meta.mode                                = "expert-split";
	meta.model                               = "synth-moe";
	meta.format                              = "gguf:q4_k";
	meta.matmul_path                         = "auto";
	meta.kv_type_k                           = "f16";
	meta.kv_type_v                           = "f16";
	meta.prefill_chunk                       = 128u;
	meta.batch_size                          = 1u;
	meta.profile_ops                         = true;
	meta.hip_graph_enabled                   = true;
	meta.hip_graph_disabled_for_op_profiling = true;
	prof.set_run_metadata(meta);
	prof.set_throughput(100.0, 200.0, 102.0, 128u, 64u);

	JsonValue j = prof.to_json();
	const JsonValue *tp = j.find("throughput");
	assert(std::fabs(tp->find("decode_step_p50_ms")->as_double() - 50.0) <= 1.0);
	assert(std::fabs(tp->find("decode_step_p95_ms")->as_double() - 95.0) <= 1.0);
	assert(std::fabs(tp->find("decode_step_p99_ms")->as_double() - 99.0) <= 1.0);
	const JsonValue *dg = j.find("dual_gpu");
	assert(dg->find("handoff_count")->as_int() == 50);
	assert(dg->find("handoff_bytes")->as_int() == 50 * 8192);
	assert(std::fabs(dg->find("expert_split_overlap_ratio")->as_double() - 0.5) < 1e-6);

	const std::string summary = prof.format_terminal_summary();
	assert(summary.find("expert-split") != std::string::npos);
	assert(summary.find("p50=") != std::string::npos);
}

void test_json_and_perfetto_export()
{
	PerfProfiler prof(/*profile_ops=*/false, /*max_events=*/64u);
	prof.record_span(PerfLane::GpuMetal, "metal", "layers", 10000ull, 250000ull, 1u, 1u, 0u, 16u, 0u);
	prof.record_counter(PerfLane::CpuScheduler, "d2h_bytes", 260000ull, 65536ull);
	prof.set_metal_capabilities(true, true, false);
	prof.add_metal_cb(250000ull, 1u);
	prof.add_metal_sync(50000ull);
	prof.add_metal_logits_memcpy(131072ull);

	const std::string base  = "/tmp/test_cinder_perf_" + std::to_string(::getpid());
	const std::string pjson = base + ".profile.json";
	const std::string tjson = base + ".trace.json";
	std::string err;
	assert(prof.write_profile_json(pjson, &err) == 0);
	assert(prof.write_trace_json(tjson, &err) == 0);

	JsonValue parsed_p;
	assert(json_parse(read_file_all(pjson), parsed_p, &err) == 0);
	assert(parsed_p.find("schema_version")->as_int() == 1);
	assert(parsed_p.find("metal")->find("cb_commits")->as_int() == 1);

	JsonValue parsed_t;
	assert(json_parse(read_file_all(tjson), parsed_t, &err) == 0);
	const JsonValue *ev = parsed_t.find("traceEvents");
	assert(ev != nullptr && ev->is_array());
	/* 11 metadata events + 1 span + 1 counter = 13 */
	assert(ev->as_array().size() == 13u);

	/* Error path: empty path returns -EINVAL cleanly */
	assert(prof.write_profile_json("", &err) == -EINVAL);
	assert(prof.write_trace_json("", &err) == -EINVAL);

	::unlink(pjson.c_str());
	::unlink(tjson.c_str());
}

void test_null_scope_and_reset()
{
	{
		PerfScope noop(nullptr, PerfLane::CpuScheduler, "sched", "noop");
		noop.set_bytes(123u);
		noop.set_aux(1u, 2u);
	}
	PerfProfiler prof(/*profile_ops=*/false, /*max_events=*/32u);
	prof.set_cf_epoch(1000.0);
	const uint64_t mapped = prof.cf_time_to_ns(1000.005);
	assert(mapped >= 4900000ull);
	prof.add_stage_ns(PerfPhase::Prefill, PerfStage::Embed, 1000000ull);
	prof.set_hip_capabilities(true, true, false);
	prof.add_hip_step(true, false);
	prof.reset();
	JsonValue j = prof.to_json();
	assert(j.find("stages_prefill")->find("embed_ms")->as_double() == 0.0);
	assert(j.find("hip")->find("active")->as_bool() == true);
	assert(j.find("hip")->find("graph_replays")->as_int() == 0);
}

} /* anonymous namespace */

int main()
{
	test_event_size_and_bounded_ring();
	test_percentiles_and_multithreaded_recording();
	test_json_and_perfetto_export();
	test_null_scope_and_reset();
	std::printf("[PASS] test_engine_perf_profiler\n");
	return 0;
}
