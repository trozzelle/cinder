/*
 * Cinder: tests/test_engine_perf_profiler.cpp
 *
 * Offline unit tests for PerfProfiler core data structures, bounded event ring,
 * percentile aggregation, JSON & Perfetto trace export, CLI option parsing, and
 * SingleCpu end-to-end profiling parity.
 */
#include "json.h"
#include "cli_options.h"
#include "gguf.h"
#include "scheduler.h"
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

static void write_u32_le(std::vector<uint8_t> &b, uint32_t v)
{
	for (int i = 0; i < 4; i++)
		b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

static void write_u64_le(std::vector<uint8_t> &b, uint64_t v)
{
	for (int i = 0; i < 8; i++)
		b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
}

static void write_f32_le(std::vector<uint8_t> &b, float v)
{
	uint32_t bits = 0u;
	std::memcpy(&bits, &v, sizeof(bits));
	write_u32_le(b, bits);
}

static void write_gguf_str(std::vector<uint8_t> &b, const std::string &s)
{
	write_u64_le(b, s.size());
	b.insert(b.end(), s.begin(), s.end());
}

static void build_tiny_gguf(const std::string &path)
{
	const uint32_t d = 16u, nh = 2u, nkvh = 2u, hd = 8u, dff = 32u, V = 16u;
	std::vector<uint8_t> buf;
	buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
	write_u32_le(buf, 3u);

	struct TDef {
		std::string name;
		std::vector<uint64_t> dims;
		std::vector<float> data;
	};
	auto make_mat = [&](const std::string &name, uint64_t d0, uint64_t d1, float scale) {
		TDef t{name, {d0, d1}, std::vector<float>(static_cast<size_t>(d0 * d1), 0.0f)};
		for (size_t i = 0; i < t.data.size(); i++)
			t.data[i] = scale * static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.1f;
		return t;
	};
	auto make_vec = [&](const std::string &name, uint64_t n, float val) {
		return TDef{name, {n}, std::vector<float>(static_cast<size_t>(n), val)};
	};

	std::vector<TDef> tensors = {
		make_mat("token_embd.weight", d, V, 1.0f),
		make_vec("blk.0.attn_norm.weight", d, 1.0f),
		make_mat("blk.0.attn_q.weight", d, nh * hd, 0.5f),
		make_mat("blk.0.attn_k.weight", d, nkvh * hd, 0.5f),
		make_mat("blk.0.attn_v.weight", d, nkvh * hd, 0.5f),
		make_mat("blk.0.attn_output.weight", nh * hd, d, 0.5f),
		make_vec("blk.0.ffn_norm.weight", d, 1.0f),
		make_mat("blk.0.ffn_gate.weight", d, dff, 0.5f),
		make_mat("blk.0.ffn_up.weight", d, dff, 0.5f),
		make_mat("blk.0.ffn_down.weight", dff, d, 0.5f),
		make_vec("output_norm.weight", d, 1.0f),
		make_mat("output.weight", d, V, 0.5f),
	};

	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		write_gguf_str(buf, k);
		write_u32_le(buf, 8u); /* GGUF_TYPE_STRING */
		write_gguf_str(buf, v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		write_gguf_str(buf, k);
		write_u32_le(buf, 4u); /* GGUF_TYPE_UINT32 */
		write_u32_le(buf, v);
	};
	auto add_kv_f32 = [&](const std::string &k, float v) {
		write_gguf_str(buf, k);
		write_u32_le(buf, 6u); /* GGUF_TYPE_FLOAT32 */
		write_f32_le(buf, v);
	};

	const uint64_t n_kv = 13u;
	write_u64_le(buf, tensors.size());
	write_u64_le(buf, n_kv);

	add_kv_str("general.architecture", "llama");
	add_kv_u32("llama.block_count", 1u);
	add_kv_u32("llama.embedding_length", d);
	add_kv_u32("llama.attention.head_count", nh);
	add_kv_u32("llama.attention.head_count_kv", nkvh);
	add_kv_u32("llama.feed_forward_length", dff);
	add_kv_u32("llama.context_length", 64u);
	add_kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
	add_kv_f32("llama.rope.freq_base", 10000.0f);
	add_kv_str("tokenizer.ggml.model", "gpt2");
	add_kv_u32("tokenizer.ggml.bos_token_id", 1u);
	add_kv_u32("tokenizer.ggml.eos_token_id", 2u);
	/* tokenizer.ggml.tokens array of V strings */
	write_gguf_str(buf, "tokenizer.ggml.tokens");
	write_u32_le(buf, 9u); /* GGUF_TYPE_ARRAY */
	write_u32_le(buf, 8u); /* GGUF_TYPE_STRING */
	write_u64_le(buf, V);
	for (uint32_t i = 0; i < V; i++)
		write_gguf_str(buf, "t" + std::to_string(i));

	uint64_t offset = 0u;
	for (const auto &t : tensors) {
		write_gguf_str(buf, t.name);
		write_u32_le(buf, static_cast<uint32_t>(t.dims.size()));
		for (uint64_t dm : t.dims)
			write_u64_le(buf, dm);
		write_u32_le(buf, 0u); /* F32 */
		write_u64_le(buf, offset);
		const uint64_t nbytes = t.data.size() * sizeof(float);
		offset += (nbytes + 31u) & ~31ull;
	}

	while ((buf.size() & 31u) != 0u)
		buf.push_back(0u);

	for (const auto &t : tensors) {
		for (float f : t.data)
			write_f32_le(buf, f);
		while ((buf.size() & 31u) != 0u)
			buf.push_back(0u);
	}

	std::ofstream ofs(path, std::ios::binary);
	ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
	assert(ofs.good());
}

void test_cli_flag_parsing()
{
	EngineOptions opts;
	cli::EngineCliState st;
	const char *args[] = {
		"prog", "--profile-ops", "--profile-json", "/tmp/p.json",
		"--trace", "/tmp/t.json", "--metal-capture", "/tmp/x.gputrace",
		"--metal-capture-step", "prefill"
	};
	int argc = static_cast<int>(sizeof(args) / sizeof(args[0]));
	char **argv = const_cast<char **>(args);
	for (int i = 1; i < argc; i++) {
		int r = cli::try_parse_engine_flag(argc, argv, i, opts, st);
		assert(r == 1);
	}
	assert(opts.profile);
	assert(opts.profile_ops);
	assert(opts.profile_json_path == "/tmp/p.json");
	assert(opts.trace_json_path == "/tmp/t.json");
	assert(opts.metal_capture_path == "/tmp/x.gputrace");
	assert(opts.metal_capture_step == -1);
	assert(st.metal_capture_step_set);

	const char *bad[] = {"prog", "--metal-capture-step", "notanumber"};
	int i = 1;
	assert(cli::try_parse_engine_flag(3, const_cast<char **>(bad), i, opts, st) == -1);
}

void test_single_cpu_engine_profiling_and_parity()
{
	const std::string gguf_path = "/tmp/test_cinder_perf_model_" + std::to_string(::getpid()) + ".gguf";
	build_tiny_gguf(gguf_path);

	auto run_once = [&](bool enable_prof, RunStats &out_stats, JsonValue &out_json) {
		EngineOptions opts;
		opts.mode               = ExecMode::SingleCpu;
		opts.model_path         = gguf_path;
		opts.context_len        = 64u;
		opts.max_tokens         = 5u;
		opts.temperature        = 0.0f;
		opts.prefix_cache_slots = 0u;
		opts.profile            = enable_prof;

		DualGpuEngine eng;
		std::string err;
		assert(eng.init(opts, &err) == 0);
		assert((eng.perf_profiler() != nullptr) == enable_prof);
		GenerateRequest req;
		req.prompt_ids = {1, 3, 4, 5};
		req.max_tokens = 5u;
		assert(eng.generate(req, out_stats, nullptr, &err) == 0);
		if (enable_prof)
			out_json = eng.perf_profiler()->to_json();
		eng.shutdown();
	};

	RunStats st_off{}, st_on{};
	JsonValue j_off, j_on;
	run_once(false, st_off, j_off);
	run_once(true, st_on, j_on);

	assert(!st_off.generated_ids.empty());
	assert(st_off.generated_ids == st_on.generated_ids);
	assert(j_on.find("schema_version")->as_int() == 1);
	assert(j_on.find("run")->find("mode")->as_string() == "single-cpu");
	assert(j_on.find("run")->find("format")->as_string() == "gguf:F32");
	assert(j_on.find("stages_prefill")->find("layers_ms")->as_double() >= 0.0);
	assert(j_on.find("stages_decode")->find("layers_ms")->as_double() > 0.0);
	assert(j_on.find("stages_decode")->find("lm_head_ms")->as_double() > 0.0);
	assert(j_on.find("stages_decode")->find("sample_ms")->as_double() >= 0.0);
	assert(j_on.find("trace")->find("events_recorded")->as_int() > 0);

	::unlink(gguf_path.c_str());
}
} /* anonymous namespace */

int main()
{
	test_event_size_and_bounded_ring();
	test_percentiles_and_multithreaded_recording();
	test_json_and_perfetto_export();
	test_null_scope_and_reset();
	test_cli_flag_parsing();
	test_single_cpu_engine_profiling_and_parity();
	std::printf("[PASS] test_engine_perf_profiler\n");
	return 0;
}
