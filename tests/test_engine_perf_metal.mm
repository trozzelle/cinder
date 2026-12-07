/*
 * Cinder: tests/test_engine_perf_metal.mm
 *
 * Apple Silicon Metal backend profiling checks (engine/perf_profiler.h):
 *   - --profile on a 2-layer synthetic Llama-style checkpoint changes no generated token and reports
 *     command-buffer GPU timing, encoder / commit counts and the D2H logits copy.
 *   - --profile-ops changes no generated token and, when the device exposes dispatch-boundary
 *     timestamp counters, attributes decode GPU time to op buckets.
 *   - configure_metal_capture validates the .gputrace path and reports a missing
 *     MTL_CAPTURE_ENABLED=1 as -ENOTSUP instead of failing later.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend.h"
#include "inkling2_synth.h"
#include "json.h"
#include "perf_profiler.h"
#include "scheduler.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
				     std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

void add_f32(ink2_synth::GgufWriter &w, const std::string &name, std::vector<uint64_t> dims,
	     std::mt19937 &rng, float amp, bool norm)
{
	size_t n = 1u;
	for (uint64_t d : dims)
		n *= static_cast<size_t>(d);
	std::uniform_real_distribution<float> u(norm ? 0.85f : -amp, norm ? 1.15f : amp);
	std::vector<float> vals(n);
	for (float &x : vals)
		x = u(rng);
	std::vector<uint8_t> raw(n * sizeof(float));
	std::memcpy(raw.data(), vals.data(), raw.size());
	w.tensor(name, std::move(dims), ink2_synth::kTypeF32, std::move(raw));
}

bool write_tiny_llama(const std::string &path)
{
	constexpr uint32_t kL = 2u, kD = 64u, kH = 4u, kHkv = 2u, kFf = 128u, kV = 64u;
	constexpr uint32_t kHd = kD / kH, kKvd = kHkv * kHd;
	ink2_synth::GgufWriter w;
	w.str("general.architecture", "llama");
	w.str("general.name", "tiny-llama-perf");
	w.u32("llama.block_count", kL);
	w.u32("llama.embedding_length", kD);
	w.u32("llama.feed_forward_length", kFf);
	w.u32("llama.attention.head_count", kH);
	w.u32("llama.attention.head_count_kv", kHkv);
	w.u32("llama.context_length", 64u);
	w.f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
	w.f32("llama.rope.freq_base", 10000.0f);
	std::vector<std::string> vocab(kV);
	for (uint32_t i = 0u; i < kV; i++)
		vocab[i] = "t" + std::to_string(i);
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.bos_token_id", 1u);
	w.u32("tokenizer.ggml.eos_token_id", 2u);

	std::mt19937 rng(20260);
	add_f32(w, "token_embd.weight", {kD, kV}, rng, 0.25f, false);
	add_f32(w, "output_norm.weight", {kD}, rng, 0.0f, true);
	add_f32(w, "output.weight", {kD, kV}, rng, 0.25f, false);
	for (uint32_t l = 0u; l < kL; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		add_f32(w, p + "attn_norm.weight", {kD}, rng, 0.0f, true);
		add_f32(w, p + "attn_q.weight", {kD, kD}, rng, 0.2f, false);
		add_f32(w, p + "attn_k.weight", {kD, kKvd}, rng, 0.2f, false);
		add_f32(w, p + "attn_v.weight", {kD, kKvd}, rng, 0.2f, false);
		add_f32(w, p + "attn_output.weight", {kD, kD}, rng, 0.2f, false);
		add_f32(w, p + "ffn_norm.weight", {kD}, rng, 0.0f, true);
		add_f32(w, p + "ffn_gate.weight", {kD, kFf}, rng, 0.2f, false);
		add_f32(w, p + "ffn_up.weight", {kD, kFf}, rng, 0.2f, false);
		add_f32(w, p + "ffn_down.weight", {kFf, kD}, rng, 0.2f, false);
	}
	return w.write(path);
}

struct RunResult {
	std::vector<int32_t> ids;
	JsonValue            json;
	bool                 profiled = false;
};

void run_engine(const std::string &model, bool profile, bool profile_ops, RunResult &out,
		const std::string &capture_path = std::string(), int32_t capture_step = 0,
		bool dump_logits = false)
{
	EngineOptions opts;
	opts.mode               = ExecMode::SingleMetal;
	opts.model_path         = model;
	opts.context_len        = 64u;
	opts.max_tokens         = 6u;
	opts.temperature        = 0.0f;
	opts.dump_logits        = dump_logits;
	opts.prefix_cache_slots = 0u;
	opts.profile            = profile;
	opts.profile_ops        = profile_ops;
	opts.metal_capture_path = capture_path;
	opts.metal_capture_step = capture_step;
	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);
	CHECK((eng.perf_profiler() != nullptr) == (profile || profile_ops),
	      "profiler must exist exactly when profiling is requested");

	GenerateRequest req;
	for (int32_t t = 3; t < 19; t++) /* prompt_len = 16 */
		req.prompt_ids.push_back(t);
	req.max_tokens  = 6u;
	req.temperature = 0.0f;
	RunStats stats;
	CHECK(eng.generate(req, stats, nullptr, &err) == 0, "generate failed: " + err);
	out.ids = stats.generated_ids;
	if (eng.perf_profiler() != nullptr) {
		out.json     = eng.perf_profiler()->to_json();
		out.profiled = true;
	}
	eng.shutdown();
}

double sum_buckets(const JsonValue &j, const char *section)
{
	const JsonValue *s = j.find(section);
	double total = 0.0;
	if (s == nullptr)
		return total;
	for (const char *k : {"attn_qkv_proj_ms", "attn_core_ms", "attn_out_proj_ms", "ffn_router_ms",
			      "ffn_mlp_or_experts_ms", "layer_glue_ms"}) {
		const JsonValue *v = s->find(k);
		if (v != nullptr)
			total += v->as_double();
	}
	return total;
}

void test_profile_parity_and_counters(const std::string &model)
{
	RunResult off, on, on_dump;
	run_engine(model, false, false, off);
	run_engine(model, true, false, on);
	run_engine(model, true, false, on_dump, std::string(), 0, /*dump_logits=*/true);
	CHECK(!off.ids.empty(), "expected generated tokens");
	CHECK(off.ids == on.ids, "--profile must not change generated tokens");
	CHECK(off.ids == on_dump.ids, "--dump-logits host fallback must match GPU sampling tokens");
	CHECK(on.profiled, "profiled run must expose a profiler");

	const JsonValue *m = on.json.find("metal");
	CHECK(m != nullptr, "metal section missing");
	CHECK(m->find("active")->as_bool(), "metal.active");
	CHECK(m->find("gpu_timing_available")->as_bool(), "metal.gpu_timing_available");
	CHECK(m->find("cb_commits")->as_int() > 0, "metal.cb_commits must be > 0");
	CHECK(m->find("encoders")->as_int() > 0, "metal.encoders must be > 0");
	CHECK(m->find("gpu_active_ms")->as_double() > 0.0, "metal.gpu_active_ms must be > 0");
	CHECK(m->find("logits_memcpy_bytes")->as_int() == 0,
	      "GPU-sampled greedy run must avoid host logits memcpy");
	CHECK(!m->find("op_timing_available")->as_bool(), "op timing must stay off without --profile-ops");
	CHECK(on.json.find("stages_decode")->find("d2h_logits_ms") != nullptr, "d2h_logits stage missing");

	const JsonValue *md = on_dump.json.find("metal");
	CHECK(md != nullptr && md->find("logits_memcpy_bytes")->as_int() > 0,
	      "dump_logits run must account host logits memcpy bytes");
}

void test_profile_ops_parity_and_buckets(const std::string &model)
{
	RunResult off, ops;
	run_engine(model, false, false, off);
	run_engine(model, true, true, ops);
	CHECK(off.ids == ops.ids, "--profile-ops must not change generated tokens");
	CHECK(ops.profiled, "profile-ops run must expose a profiler");

	const JsonValue *m = ops.json.find("metal");
	CHECK(m != nullptr && m->find("active")->as_bool(), "metal.active");
	if (m->find("op_timing_available")->as_bool()) {
		const double decode_ms = sum_buckets(ops.json, "op_buckets_decode");
		const double total_ms  = decode_ms + sum_buckets(ops.json, "op_buckets_prefill");
		const double gpu_ms    = m->find("gpu_active_ms")->as_double();
		CHECK(decode_ms > 0.0, "decode op buckets must be attributed when op timing is available");
		/* Encoder busy time is a subset of command-buffer time; a bad tick calibration breaks this. */
		CHECK(total_ms <= gpu_ms * 1.25, "op bucket time must not exceed total GPU active time");
		std::printf("[INFO] per-op GPU timing available: op buckets %.3f ms (decode %.3f ms) of %.3f ms GPU active\n",
			    total_ms, decode_ms, gpu_ms);
	} else {
		std::printf("[INFO] per-op GPU timing unavailable on this device; command-buffer timing only\n");
	}
}

void test_capture_configuration()
{
	std::unique_ptr<ComputeBackend> be = create_metal_backend(nullptr);
	CHECK(be != nullptr, "create_metal_backend failed");

	CHECK(be->configure_metal_capture("/tmp/cinder_perf_capture.txt", 0) == -EINVAL,
	      "capture path without .gputrace suffix must be -EINVAL");
	CHECK(be->configure_metal_capture(".gputrace", 0) == -EINVAL,
	      "capture path without a stem must be -EINVAL");

	const std::string path = "/tmp/cinder_perf_capture_" + std::to_string(::getpid()) + ".gputrace";
	CHECK(be->configure_metal_capture(path, -2) == -EINVAL, "capture step below -1 must be -EINVAL");

	const int rc = be->configure_metal_capture(path, 0);
	const char *env = std::getenv("MTL_CAPTURE_ENABLED");
	if (env == nullptr || std::strcmp(env, "1") != 0)
		CHECK(rc == -ENOTSUP, "capture without MTL_CAPTURE_ENABLED=1 must be -ENOTSUP");
	else
		CHECK(rc == 0 || rc == -ENOTSUP, "capture configuration must succeed or be -ENOTSUP");

	/* A stale trace bundle at the destination: removed on a supported configuration, untouched when rejected. */
	namespace fs = std::filesystem;
	const fs::path stale = fs::temp_directory_path() /
			       ("cinder_perf_stale_" + std::to_string(::getpid()) + ".gputrace");
	fs::remove_all(stale);
	fs::create_directories(stale / "inner");
	{
		std::FILE *f = std::fopen((stale / "inner" / "stale_marker").c_str(), "wb");
		CHECK(f != nullptr, "could not create stale trace marker");
		std::fclose(f);
	}
	const int stale_rc = be->configure_metal_capture(stale.string(), -1);
	if (stale_rc == 0)
		CHECK(!fs::exists(stale), "configure_metal_capture must remove a pre-existing .gputrace");
	else
		CHECK(stale_rc == -ENOTSUP && fs::exists(stale / "inner" / "stale_marker"),
		      "a rejected capture request must leave the existing path untouched");
	fs::remove_all(stale);
}

/* Needs MTL_CAPTURE_ENABLED=1 in the environment; otherwise the capture request is rejected up front. */
void test_capture_end_to_end(const std::string &model)
{
	const char *env = std::getenv("MTL_CAPTURE_ENABLED");
	if (env == nullptr || std::strcmp(env, "1") != 0) {
		std::printf("[INFO] MTL_CAPTURE_ENABLED=1 not set; skipping end-to-end .gputrace capture\n");
		return;
	}
	namespace fs = std::filesystem;
	RunResult plain;
	run_engine(model, false, false, plain);
	for (int32_t step : {-1, 1}) {
		const fs::path trace = fs::temp_directory_path() /
				       ("cinder_perf_e2e_" + std::to_string(::getpid()) + "_" +
					std::to_string(step + 1) + ".gputrace");
		fs::remove_all(trace);
		fs::create_directories(trace); /* stale trace from an earlier run must not block the capture */
		{
			std::FILE *f = std::fopen((trace / "stale_marker").c_str(), "wb");
			CHECK(f != nullptr, "could not create stale trace marker");
			std::fclose(f);
		}
		RunResult captured;
		run_engine(model, false, false, captured, trace.string(), step);
		CHECK(captured.ids == plain.ids, "GPU capture must not change generated tokens");
		CHECK(fs::exists(trace), "capture step " + std::to_string(step) + " must write a .gputrace document");
		CHECK(!fs::exists(trace / "stale_marker"), "a pre-existing trace must be replaced, not reused");
		fs::remove_all(trace);
	}
}

} /* namespace */

int main()
{
	@autoreleasepool {
		const std::string model = "/tmp/test_cinder_perf_metal_" + std::to_string(::getpid()) + ".gguf";
		if (!write_tiny_llama(model)) {
			std::fprintf(stderr, "[FAIL] could not write synthetic checkpoint\n");
			return 1;
		}
		test_profile_parity_and_counters(model);
		test_profile_ops_parity_and_buckets(model);
		test_capture_configuration();
		test_capture_end_to_end(model);
		::unlink(model.c_str());
	}
	if (g_fails != 0) {
		std::fprintf(stderr, "[FAIL] test_engine_perf_metal: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_perf_metal\n");
	return 0;
}
