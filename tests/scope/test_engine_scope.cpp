/*
 * Cinder Scope: tests/test_engine_scope.cpp
 *
 * Offline CPU unit & DualGpuEngine tests for Wave 1 PR 1.1:
 *   - ScopePlan active / intervention predicates
 *   - Shannon entropy math inside compute_token_logprob()
 *   - ComputeBackend default no-op / -ENOTSUP scope hooks
 *   - DualGpuEngine prefill & per-token scope observer callbacks
 *   - Decoupled scope top-10 runners-up when client include_logprobs == false
 *     and exact top_logprobs trimming when client requests smaller top_logprobs
 *   - StopSequenceFilter holdback alignment for scope token events
 */
#include "backend/common/backend.h"
#include "harness/inkling2_synth.h"
#include "base/json.h"
#include "formats/model_store.h"
#include "text/sampling.h"
#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_lens.h"
#include "core/scope_types.h"
#include "text/tokenizer.h"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, std::string(msg).c_str()); \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

class ScopedTempFile {
public:
	explicit ScopedTempFile(std::string p) : path_(std::move(p)) {}
	~ScopedTempFile()
	{
		if (!path_.empty())
			::unlink(path_.c_str());
	}
	const std::string &path() const { return path_; }

private:
	std::string path_;
};

void test_scope_plan_predicates()
{
	scope::ScopePlan empty;
	CHECK(!empty.active(), "default ScopePlan must be inactive");
	CHECK(!empty.has_intervention(), "default ScopePlan must have no intervention");

	scope::ScopePlan traced;
	traced.flags = scope::kScopeCaptureTokenStats;
	CHECK(traced.active(), "traced plan must be active");
	CHECK(!traced.has_intervention(), "trace-only plan must not be an intervention");

	scope::ScopePlan steered;
	scope::SteerOp op;
	op.layer = 3u;
	op.add_vec = {0.5f, -0.5f};
	steered.steer_ops.push_back(op);
	steered.steer_signature = 0x1234u;
	CHECK(steered.active(), "steered plan must be active");
	CHECK(steered.has_intervention(), "steered plan must mark intervention");

	scope::ScopePlan nolookup;
	nolookup.disable_lookup = true;
	CHECK(nolookup.active(), "disable_lookup plan must be active");
	CHECK(nolookup.has_intervention(), "disable_lookup must mark intervention");
}

void test_entropy_computation()
{
	const float inf = std::numeric_limits<float>::infinity();
	const float logits_uniform[5] = {1.0f, 1.0f, 1.0f, 1.0f, -inf};
	TokenLogprob lp = compute_token_logprob(logits_uniform, 5u, 0, 4u);
	const float expected_h = std::log(4.0f);
	CHECK(std::fabs(lp.entropy - expected_h) < 1e-5f,
	      "uniform 4-way entropy must equal ln(4), got " + std::to_string(lp.entropy));
	CHECK(std::fabs(lp.logprob - (-std::log(4.0f))) < 1e-5f, "uniform logprob must equal -ln(4)");

	const float logits_peaked[3] = {50.0f, 0.0f, 0.0f};
	TokenLogprob lp2 = compute_token_logprob(logits_peaked, 3u, 0, 3u);
	CHECK(lp2.entropy >= 0.0f && lp2.entropy < 1e-5f, "peaked entropy must be ~0");
}

void test_backend_default_scope_hooks()
{
	auto cpu = create_cpu_backend();
	auto *cpu_scope = cpu->scope_capability();
	CHECK(cpu_scope != nullptr, "CpuRefBackend must provide ScopeCapability");
	CHECK(cpu->moe_cache_capability() == nullptr,
	      "CpuRefBackend must return nullptr for MoeCacheCapability");

	scope::ScopePlan plan;
	scope::ScopeStepCapture cap;
	cpu_scope->set_scope_context(&plan, &cap);
	cpu_scope->set_scope_context(nullptr, nullptr);

	const scope::ScopePlan *plans[1] = {&plan};
	scope::ScopeStepCapture *caps[1] = {&cap};
	cpu_scope->set_scope_context_batched(plans, caps, 1u);

	float dummy_in[4] = {0.0f};
	float dummy_out[4] = {0.0f};
	CHECK(cpu_scope->collapse_hc_hidden(dummy_in, 1u, dummy_out) == -ENOTSUP,
	      "default collapse_hc_hidden must return -ENOTSUP");
	CHECK(cpu_scope->project_hidden_to_logits(dummy_in, 1u, dummy_out) == -ENOTSUP,
	      "default project_hidden_to_logits must return -ENOTSUP");
}

void test_engine_scope_callbacks()
{
	const std::string model_path =
		(fs::temp_directory_path() / ("cinder_scope_test_" + std::to_string(::getpid()) + ".gguf")).string();
	ScopedTempFile tmp(model_path);
	CHECK(!ink2_synth::write_model(model_path, 42u).empty(), "failed to write synthetic model");

	EngineOptions opts;
	opts.mode          = ExecMode::SingleCpu;
	opts.model_path    = model_path;
	opts.context_len   = 64u;
	opts.max_tokens    = 8u;
	opts.prefill_chunk = 2u; /* force multiple prefill chunks */
	opts.temperature   = 0.0f;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);

	/* 1. Traced request with include_logprobs == false: client on_logprob must NOT fire;
	 *    scope prefill & token callbacks must fire with exact stats & 10 runners-up. */
	auto plan = std::make_shared<scope::ScopePlan>();
	plan->flags = scope::kScopeCaptureTokenStats;

	std::vector<uint32_t> prefill_reads;
	std::vector<scope::ScopeTokenEvent> scope_events;
	std::vector<int32_t> emitted_ids;
	int client_lp_calls = 0;
	bool done = false;
	int done_rc = -1;

	BatchSubmitItem item;
	item.req.prompt_ids       = {1, 2, 3, 4, 5};
	item.req.max_tokens       = 4u;
	item.req.temperature      = 0.0f;
	item.req.include_logprobs = false;
	item.req.top_logprobs     = 0u;
	item.req.scope_plan       = plan;
	item.on_token = [&](int32_t tid, const std::string &) {
		if (tid >= 0 && !eng.tokenizer().is_eos(tid))
			emitted_ids.push_back(tid);
	};
	item.on_logprob = [&](int32_t, const TokenLogprob &) {
		client_lp_calls++;
	};
	item.on_scope_prefill = [&](uint32_t read) {
		prefill_reads.push_back(read);
	};
	item.on_scope_token = [&](const scope::ScopeTokenEvent &ev) {
		scope_events.push_back(ev);
	};
	item.on_done = [&](int rc, const RunStats &, const std::string &) {
		done    = true;
		done_rc = rc;
	};

	CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit_batch_request failed");
	while (!done)
		(void)eng.step_batch(&err);

	CHECK(done_rc == 0, "generation failed: " + err);
	CHECK(client_lp_calls == 0, "client on_logprob must not fire when include_logprobs == false");
	CHECK(prefill_reads.size() >= 2u, "expected multiple prefill progress callbacks");
	CHECK(prefill_reads.back() == 5u, "final prefill count must equal prompt length 5");
	for (size_t i = 1u; i < prefill_reads.size(); i++)
		CHECK(prefill_reads[i] > prefill_reads[i - 1u], "prefill counts must strictly increase");

	CHECK(!scope_events.empty(), "expected at least one scope token event");
	CHECK(scope_events.size() == emitted_ids.size(), "scope token count must match emitted tokens");
	for (size_t i = 0u; i < scope_events.size(); i++) {
		const auto &ev = scope_events[i];
		CHECK(ev.index == i, "scope event index must be sequential");
		CHECK(ev.token_id == emitted_ids[i], "scope event token_id must match emitted token");
		CHECK(ev.n_layers == eng.config().inkling2.n_visits(eng.config().n_layers),
		      "n_layers must match Inkling2 visit depth");
		CHECK(ev.prob > 0.0f && ev.prob <= 1.0001f, "prob must be in (0, 1]");
		CHECK(ev.entropy >= 0.0f && std::isfinite(ev.entropy), "entropy must be finite non-negative");
		CHECK(ev.alts.size() == 10u, "expected 10 runner-up alts, got " + std::to_string(ev.alts.size()));
		for (size_t a = 0u; a < ev.alts.size(); a++) {
			CHECK(ev.alts[a].first != ev.token_id, "alts must exclude sampled token");
			if (a > 0u)
				CHECK(ev.alts[a - 1u].second >= ev.alts[a].second - 1e-6f,
				      "alts must be sorted by descending probability");
		}
	}

	/* 2. Traced request WITH client include_logprobs == true, top_logprobs == 2:
	 *    client must receive exactly 2 top entries while scope still receives 10 alts. */
	std::vector<TokenLogprob> client_lps;
	std::vector<scope::ScopeTokenEvent> scope_events2;
	bool done2 = false;
	int done2_rc = -1;

	BatchSubmitItem item2;
	item2.req.prompt_ids       = {1, 2, 3};
	item2.req.max_tokens       = 2u;
	item2.req.temperature      = 0.0f;
	item2.req.include_logprobs = true;
	item2.req.top_logprobs     = 2u;
	item2.req.scope_plan       = plan;
	item2.on_logprob = [&](int32_t, const TokenLogprob &lp) {
		client_lps.push_back(lp);
	};
	item2.on_scope_token = [&](const scope::ScopeTokenEvent &ev) {
		scope_events2.push_back(ev);
	};
	item2.on_done = [&](int rc, const RunStats &, const std::string &) {
		done2    = true;
		done2_rc = rc;
	};

	CHECK(eng.submit_batch_request(std::move(item2)) == 0, "submit item2 failed");
	while (!done2)
		(void)eng.step_batch(&err);

	CHECK(done2_rc == 0, "item2 generation failed");
	CHECK(!client_lps.empty() && client_lps.size() == scope_events2.size(),
	      "client logprobs and scope events must align");
	for (size_t i = 0u; i < client_lps.size(); i++) {
		CHECK(client_lps[i].top.size() == 2u, "client top_logprobs must stay trimmed to 2");
		CHECK(scope_events2[i].alts.size() == 10u, "scope alts must still hold 10 runners-up");
	}

	/* 3. Stop-sequence holdback: stop on the 3rd emitted token's text and verify
	 *    scope events stay strictly aligned with released visible tokens. */
	if (scope_events.size() >= 3u && !scope_events[2].text.empty()) {
		std::vector<scope::ScopeTokenEvent> scope_events3;
		std::string visible_text;
		bool done3 = false;
		int done3_rc = -1;

		BatchSubmitItem item3;
		item3.req.prompt_ids   = {1, 2, 3, 4, 5};
		item3.req.max_tokens   = 4u;
		item3.req.temperature  = 0.0f;
		item3.req.stop_strings = {scope_events[2].text};
		item3.req.scope_plan   = plan;
		item3.on_token = [&](int32_t, const std::string &piece) {
			visible_text += piece;
		};
		item3.on_scope_token = [&](const scope::ScopeTokenEvent &ev) {
			scope_events3.push_back(ev);
		};
		item3.on_done = [&](int rc, const RunStats &, const std::string &) {
			done3    = true;
			done3_rc = rc;
		};

		CHECK(eng.submit_batch_request(std::move(item3)) == 0, "submit item3 failed");
		while (!done3)
			(void)eng.step_batch(&err);

		CHECK(done3_rc == 0, "item3 generation failed");
		CHECK(scope_events3.size() == 2u,
		      "stop-sequence must suppress swallowed token from scope events, got " +
			      std::to_string(scope_events3.size()));
		CHECK(scope_events3[0].index == 0u && scope_events3[1].index == 1u,
		      "stop-filtered scope indices must remain sequential");
		CHECK(visible_text == scope_events[0].text + scope_events[1].text,
		      "visible output must match the two released scope tokens");
	}

	/* 4. PrefixCache & CoW KV isolation: an intervened / non-zero steer_signature plan
	 *    must neither hit existing cached prefixes nor publish steered entries. */
	{
		eng.clear_prefix_cache();
		auto run_one = [&](std::shared_ptr<const scope::ScopePlan> sp, RunStats &out_st) {
			bool d = false;
			int r = -1;
			BatchSubmitItem it;
			it.req.prompt_ids            = {1, 2, 3, 4, 5, 6};
			it.req.prefix_checkpoint_pos = 4u;
			it.req.max_tokens            = 1u;
			it.req.temperature           = 0.0f;
			it.req.scope_plan            = std::move(sp);
			it.on_done = [&](int rc, const RunStats &st, const std::string &) {
				d = true;
				r = rc;
				out_st = st;
			};
			CHECK(eng.submit_batch_request(std::move(it)) == 0, "submit isolation test failed");
			while (!d)
				(void)eng.step_batch(&err);
			CHECK(r == 0, "isolation test run failed");
		};

		auto steered_plan = std::make_shared<scope::ScopePlan>();
		steered_plan->steer_signature = 0xCAFEu;
		steered_plan->disable_lookup  = true;

		RunStats st_steered;
		run_one(steered_plan, st_steered);
		CHECK(!st_steered.prefix_cache_hit, "intervened request must not hit prefix cache");
		CHECK(eng.prefix_cache_stats().entries == 0u,
		      "intervened request must not insert into shared PrefixCache");

		/* Unsteered traced request populates PrefixCache */
		RunStats st_plain1;
		run_one(plan, st_plain1);
		CHECK(eng.prefix_cache_stats().entries > 0u,
		      "unsteered traced request should populate PrefixCache");

		/* Subsequent intervened request must NOT hit the unsteered cached prefix */
		RunStats st_steered2;
		run_one(steered_plan, st_steered2);
		CHECK(!st_steered2.prefix_cache_hit,
		      "intervened request must bypass existing unsteered PrefixCache entries");
		CHECK(st_steered2.cached_prompt_tokens == 0u,
		      "intervened request must not reuse cached prompt tokens");
	}
}


std::string write_mini_llama_gguf(const std::string &path, uint32_t seed)
{
	constexpr uint32_t kL = 2u, kD = 32u, kH = 4u, kHkv = 2u, kFf = 64u, kV = 32u;
	ink2_synth::GgufWriter w;
	w.str("general.architecture", "llama");
	w.str("general.name", "mini-llama-scope");
	w.u32("llama.block_count", kL);
	w.u32("llama.embedding_length", kD);
	w.u32("llama.feed_forward_length", kFf);
	w.u32("llama.attention.head_count", kH);
	w.u32("llama.attention.head_count_kv", kHkv);
	w.u32("llama.context_length", 64u);
	w.f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
	w.f32("llama.rope.freq_base", 10000.0f);

	std::vector<std::string> toks;
	toks.reserve(kV);
	for (uint32_t i = 0u; i < kV; i++)
		toks.push_back("t" + std::to_string(i));
	w.str_arr("tokenizer.ggml.tokens", toks);
	w.u32("tokenizer.ggml.bos_token_id", 1u);
	w.u32("tokenizer.ggml.eos_token_id", 2u);

	std::mt19937 rng(seed);
	std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
	auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, const std::vector<float> &vals) {
		std::vector<uint8_t> raw(vals.size() * sizeof(float));
		std::memcpy(raw.data(), vals.data(), raw.size());
		w.tensor(name, std::move(dims), ink2_synth::kTypeF32, std::move(raw));
	};
	auto rand_f32 = [&](size_t n) {
		std::vector<float> v(n);
		for (float &x : v)
			x = dist(rng);
		return v;
	};
	auto ones_f32 = [](size_t n) { return std::vector<float>(n, 1.0f); };

	add_f32("token_embd.weight", {kD, kV}, rand_f32(static_cast<size_t>(kD) * kV));
	add_f32("output_norm.weight", {kD}, ones_f32(kD));
	add_f32("output.weight", {kD, kV}, rand_f32(static_cast<size_t>(kD) * kV));

	const uint32_t hd  = kD / kH;
	const uint32_t kvd = kHkv * hd;
	for (uint32_t l = 0u; l < kL; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		add_f32(p + "attn_norm.weight", {kD}, ones_f32(kD));
		add_f32(p + "attn_q.weight", {kD, kD}, rand_f32(static_cast<size_t>(kD) * kD));
		add_f32(p + "attn_k.weight", {kD, kvd}, rand_f32(static_cast<size_t>(kD) * kvd));
		add_f32(p + "attn_v.weight", {kD, kvd}, rand_f32(static_cast<size_t>(kD) * kvd));
		add_f32(p + "attn_output.weight", {kD, kD}, rand_f32(static_cast<size_t>(kD) * kD));
		add_f32(p + "ffn_norm.weight", {kD}, ones_f32(kD));
		add_f32(p + "ffn_gate.weight", {kD, kFf}, rand_f32(static_cast<size_t>(kD) * kFf));
		add_f32(p + "ffn_up.weight", {kD, kFf}, rand_f32(static_cast<size_t>(kD) * kFf));
		add_f32(p + "ffn_down.weight", {kFf, kD}, rand_f32(static_cast<size_t>(kFf) * kD));
	}
	return w.write(path) ? path : "";
}

void test_scope_lens_unit()
{
	/* Lens stride steps */
	auto steps32 = scope::build_lens_steps(32u);
	CHECK(steps32.size() == 3u, "expected 3 lens steps");
	CHECK(steps32[0].name == "small" && steps32[0].n == 8u && steps32[0].layers.back() == 31u,
	      "small lens step mismatch");
	CHECK(steps32[1].name == "medium" && steps32[1].n == 16u && steps32[1].layers.back() == 31u,
	      "medium lens step mismatch");
	CHECK(steps32[2].name == "large" && steps32[2].n == 32u && steps32[2].layers.back() == 31u,
	      "large lens step mismatch");

	/* Quantized log-prob bytes */
	CHECK(scope::quantize_prob_byte(1.0f) == 0u, "p=1 must quantize to 0");
	CHECK(scope::quantize_prob_byte(0.0f) == 255u, "p=0 must quantize to 255");
	const uint8_t qb_half = scope::quantize_prob_byte(0.5f);
	CHECK(qb_half == 14u, "p=0.5 must quantize to round(-ln(0.5)*20)=14");

	/* Top-10 lens extraction + pack_lens10 + pack_lens_top1 */
	const float logits[4] = {1.0f, 4.0f, 2.0f, 3.0f};
	scope::TokenLensRow row;
	scope::extract_top10_lens_row(5u, logits, 4u, row);
	CHECK(row.layer == 5u && row.top_k == 4u, "extract_top10_lens_row header mismatch");
	CHECK(row.ids[0] == 1 && row.ids[1] == 3 && row.ids[2] == 2 && row.ids[3] == 0,
	      "extract_top10_lens_row ordering mismatch");
	CHECK(row.prob_bytes[0] <= row.prob_bytes[1] && row.prob_bytes[1] <= row.prob_bytes[2],
	      "prob_bytes must be non-decreasing");

	Tokenizer tok;
	JsonValue packed10, packed1;
	CHECK(scope::pack_lens10({row}, tok, packed10), "pack_lens10 failed");
	CHECK(packed10.find("k")->as_int() == 4 && packed10.find("l")->as_array().size() == 1u &&
		      packed10.find("i")->as_array().size() == 4u &&
		      packed10.find("c")->as_array().size() == 4u &&
		      packed10.find("p")->as_array().size() == 4u,
	      "pack_lens10 wire fields mismatch");
	CHECK(scope::pack_lens_top1({row}, tok, packed1) && packed1.as_array().size() == 1u,
	      "pack_lens_top1 failed");

	/* Safetensors roundtrip + apply_jlens_row */
	const fs::path jdir = fs::temp_directory_path() / ("cinder_scope_jlens_unit_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(jdir, ec);
	fs::create_directories(jdir, ec);
	std::map<std::string, scope::ScopeTensor> tensors;
	scope::ScopeTensor J;
	J.shape = {3u, 3u};
	J.data  = {2.0f, 0.0f, 0.0f,
		   0.0f, 3.0f, 0.0f,
		   0.0f, 0.0f, 4.0f};
	scope::ScopeTensor b;
	b.shape = {3u};
	b.data  = {0.5f, -0.5f, 1.0f};
	tensors["J_1"] = J;
	tensors["b_1"] = b;
	std::string err;
	CHECK(scope::write_scope_safetensors((jdir / "jlens.safetensors").string(), tensors, &err) == 0,
	      "write_scope_safetensors failed: " + err);
	scope::LoadedJlens jl;
	CHECK(jl.load_from_dir(jdir.string(), 4u, 3u, &err) == 0, "LoadedJlens::load_from_dir failed: " + err);
	CHECK(jl.loaded() && jl.fitted_layer_count() == 1u, "expected 1 fitted layer");
	const float in_v[3] = {1.0f, 2.0f, 3.0f};
	float out_v[3] = {0.0f, 0.0f, 0.0f};
	scope::apply_jlens_row(jl, 1u, in_v, out_v);
	CHECK(std::fabs(out_v[0] - 2.5f) < 1e-5f &&
		      std::fabs(out_v[1] - 5.5f) < 1e-5f &&
		      std::fabs(out_v[2] - 13.0f) < 1e-5f,
	      "apply_jlens_row affine transform mismatch");
	fs::remove_all(jdir, ec);
}

void test_inkling2_scope_telemetry_and_jlens()
{
	const std::string model_path =
		(fs::temp_directory_path() / ("cinder_scope_ink2_tel_" + std::to_string(::getpid()) + ".gguf")).string();
	ScopedTempFile tmp(model_path);
	CHECK(!ink2_synth::write_model(model_path, 77u).empty(), "failed to write synthetic Inkling2 model");

	EngineOptions opts;
	opts.mode          = ExecMode::SingleCpu;
	opts.model_path    = model_path;
	opts.context_len   = 64u;
	opts.max_tokens    = 4u;
	opts.prefill_chunk = 3u;
	opts.temperature   = 0.0f;
	opts.max_batch_size = 2u;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);

	const uint32_t n_visits = eng.config().inkling2.n_visits(eng.config().n_layers);
	const uint32_t d_model  = eng.config().d_model;

	auto plan = std::make_shared<scope::ScopePlan>();
	plan->flags = scope::kScopeCaptureTokenStats | scope::kScopeCaptureWrites |
		      scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	plan->lens_layers = {0u, n_visits / 2u, n_visits - 1u};

	/* Run batched (slot 0 traced + slot 1 untraced) to verify per-slot capture isolation */
	std::vector<scope::ScopeTokenEvent> traced_evs;
	bool done0 = false, done1 = false;
	int rc0 = -1, rc1 = -1;

	BatchSubmitItem it0;
	it0.req.prompt_ids  = {1, 2, 3, 4};
	it0.req.max_tokens  = 3u;
	it0.req.temperature = 0.0f;
	it0.req.scope_plan  = plan;
	it0.on_scope_token  = [&](const scope::ScopeTokenEvent &ev) { traced_evs.push_back(ev); };
	it0.on_done         = [&](int rc, const RunStats &, const std::string &) { done0 = true; rc0 = rc; };

	BatchSubmitItem it1;
	it1.req.prompt_ids  = {1, 5, 6};
	it1.req.max_tokens  = 3u;
	it1.req.temperature = 0.0f;
	it1.on_done         = [&](int rc, const RunStats &, const std::string &) { done1 = true; rc1 = rc; };

	CHECK(eng.submit_batch_request(std::move(it0)) == 0, "submit traced ink2 item failed");
	CHECK(eng.submit_batch_request(std::move(it1)) == 0, "submit untraced ink2 item failed");
	while (!done0 || !done1)
		(void)eng.step_batch(&err);
	CHECK(rc0 == 0 && rc1 == 0, "batched ink2 run failed");
	CHECK(traced_evs.size() == 3u, "expected 3 traced tokens, got " + std::to_string(traced_evs.size()));

	for (const auto &ev : traced_evs) {
		CHECK(ev.n_layers == n_visits, "Inkling2 n_layers must equal n_visits");
		CHECK(ev.step.write_k == 1u && ev.step.writes.size() == n_visits && ev.step.shares.size() == n_visits,
		      "writes/shares size mismatch");
		CHECK(ev.step.shares[0] == 0.0f, "layer 0 share must be 0");
		bool any_write = false;
		for (float w : ev.step.writes) {
			CHECK(std::isfinite(w) && w >= 0.0f, "write norm must be finite non-negative");
			if (w > 0.0f)
				any_write = true;
		}
		CHECK(any_write, "expected non-zero writes");
		CHECK(ev.step.read_k > 0u && ev.step.reads.size() == static_cast<size_t>(n_visits) * ev.step.read_k,
		      "Inkling2 AttnRes reads size mismatch");
		for (uint32_t v = 0u; v < n_visits; v++) {
			float rsum = 0.0f;
			for (uint32_t j = 0u; j < ev.step.read_k; j++)
				rsum += ev.step.reads[static_cast<size_t>(v) * ev.step.read_k + j];
			CHECK(std::fabs(rsum - 1.0f) < 1e-3f, "AttnRes read weights must sum to ~1");
		}
		CHECK(ev.step.n_moe_layers == n_visits && ev.step.expert_k == ink2_synth::kTopK,
		      "MoE routing geometry mismatch");
		CHECK(ev.step.expert_ids.size() == static_cast<size_t>(n_visits) * ink2_synth::kTopK &&
			      ev.step.expert_shares.size() == static_cast<size_t>(n_visits) * ink2_synth::kTopK,
		      "MoE routing vector sizes mismatch");
		for (uint32_t v = 0u; v < n_visits; v++) {
			uint32_t ssum = 0u;
			for (uint32_t k = 0u; k < ink2_synth::kTopK; k++) {
				CHECK(ev.step.expert_ids[v * ink2_synth::kTopK + k] < ink2_synth::kExperts,
				      "expert_id out of range");
				ssum += ev.step.expert_shares[v * ink2_synth::kTopK + k];
			}
			CHECK(ssum >= 253u && ssum <= 257u, "expert_shares must sum to ~255");
		}
		CHECK(ev.step.lens_captured.size() == 3u &&
			      ev.step.lens_captured[0] == 1u && ev.step.lens_captured[1] == 1u &&
			      ev.step.lens_captured[2] == 1u,
		      "all requested lens layers must be captured");
		CHECK(!ev.lens_is_jlens && ev.lens_active.size() == 3u && ev.lens_logit.empty(),
		      "logit-only lens rows mismatch");
		for (size_t li = 0u; li < ev.lens_active.size(); li++) {
			CHECK(ev.lens_active[li].layer == plan->lens_layers[li] && ev.lens_active[li].top_k == 10u,
			      "lens row layer/top_k mismatch");
		}
	}

	/* Hot-attach a synthetic J-lens (with a strong non-zero bias on layer 0) and verify dual lens output */
	auto jlens = std::make_shared<scope::LoadedJlens>();
	jlens->name     = "synth-jlens";
	jlens->n_layers = n_visits;
	jlens->d_model  = d_model;
	jlens->weights.assign(n_visits, {});
	jlens->biases.assign(n_visits, {});
	jlens->has_layer.assign(n_visits, 0u);
	jlens->weights[0].assign(static_cast<size_t>(d_model) * d_model, 0.0f);
	for (uint32_t i = 0u; i < d_model; i++)
		jlens->weights[0][static_cast<size_t>(i) * d_model + i] = -1.0f;
	jlens->biases[0].assign(d_model, 0.5f);
	jlens->has_layer[0] = 1u;
	eng.set_active_jlens(jlens);

	std::vector<scope::ScopeTokenEvent> jl_evs;
	bool jl_done = false;
	int jl_rc = -1;
	BatchSubmitItem it_jl;
	it_jl.req.prompt_ids  = {1, 2, 3, 4};
	it_jl.req.max_tokens  = 2u;
	it_jl.req.temperature = 0.0f;
	it_jl.req.scope_plan  = plan;
	it_jl.on_scope_token  = [&](const scope::ScopeTokenEvent &ev) { jl_evs.push_back(ev); };
	it_jl.on_done         = [&](int rc, const RunStats &, const std::string &) { jl_done = true; jl_rc = rc; };
	CHECK(eng.submit_batch_request(std::move(it_jl)) == 0, "submit jlens run failed");
	while (!jl_done)
		(void)eng.step_batch(&err);
	CHECK(jl_rc == 0 && jl_evs.size() == 2u, "jlens run failed");
	CHECK(jl_evs[0].lens_is_jlens && jl_evs[0].lens_active.size() == 3u && jl_evs[0].lens_logit.size() == 3u,
	      "J-lens run must emit both lens_active and lens_logit");
	/* Layer 0 had J_0 = -I + 0.5, so J-lens probabilities must differ from raw logit lens */
	CHECK(jl_evs[0].lens_logit[0].ids[0] == traced_evs[0].lens_active[0].ids[0],
	      "lens_logit alongside J-lens must match raw logit lens");
	CHECK(jl_evs[0].lens_active[0].ids[0] != jl_evs[0].lens_logit[0].ids[0] ||
		      jl_evs[0].lens_active[0].prob_bytes[0] != jl_evs[0].lens_logit[0].prob_bytes[0],
	      "J-lens layer 0 must reflect transformed hidden state");
}

void test_cpu_ref_scope_telemetry_and_head_parity()
{
	const std::string model_path =
		(fs::temp_directory_path() / ("cinder_scope_llama_" + std::to_string(::getpid()) + ".gguf")).string();
	ScopedTempFile tmp(model_path);
	CHECK(!write_mini_llama_gguf(model_path, 99u).empty(), "failed to write mini llama GGUF");

	/* 1. Direct CpuRefBackend test: project_hidden_to_logits(collapse_hc_hidden(h_last)) == final_norm_and_lm_head */
	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(model_path, store, &err) == 0 && store != nullptr,
	      "open_model_store failed: " + err);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config failed: " + err);

	auto cpu = create_cpu_backend();
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0,
	      "CpuRefBackend::load_model failed");
	CHECK(cpu->alloc_state(32u) == 0, "CpuRefBackend::alloc_state failed");

	scope::ScopePlan plan;
	plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, 1u};
	auto *cpu_scope = cpu->scope_capability();
	CHECK(cpu_scope != nullptr, "CpuRefBackend must provide ScopeCapability");
	scope::ScopeStepCapture cap;
	cpu_scope->set_scope_context(&plan, &cap);

	const int32_t toks[2] = {1, 5};
	CHECK(cpu->embed_tokens(toks, 2u) == 0, "embed_tokens failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0, "run_layer_range_slot failed");
	cpu_scope->set_scope_context(nullptr, nullptr);

	std::vector<float> final_logits(cfg.vocab_size, 0.0f);
	CHECK(cpu->final_norm_and_lm_head(2u, true, final_logits.data()) == 0, "final_norm_and_lm_head failed");

	CHECK(cap.writes.size() == cfg.n_layers && cap.shares.size() == cfg.n_layers, "CpuRef writes/shares size mismatch");
	CHECK(cap.shares[0] == 0.0f && cap.writes[0] > 0.0f && cap.writes[1] > 0.0f && cap.shares[1] > 0.0f,
	      "CpuRef writes/shares values invalid");
	CHECK(cap.lens_captured.size() == 2u && cap.lens_captured[0] == 1u && cap.lens_captured[1] == 1u,
	      "CpuRef lens_captured mismatch");

	/* Project the last layer's captured hidden state through collapse_hc_hidden + project_hidden_to_logits */
	std::vector<float> collapsed(cfg.d_model, 0.0f);
	const float *h_last = cap.lens_hidden.data() + static_cast<size_t>(cfg.residual_dim());
	CHECK(cpu_scope->collapse_hc_hidden(h_last, 1u, collapsed.data()) == 0,
	      "collapse_hc_hidden failed");
	std::vector<float> proj_logits(cfg.vocab_size, 0.0f);
	CHECK(cpu_scope->project_hidden_to_logits(collapsed.data(), 1u, proj_logits.data()) == 0,
	      "project_hidden_to_logits failed");
	float max_diff = 0.0f;
	for (uint32_t i = 0u; i < cfg.vocab_size; i++)
		max_diff = std::max(max_diff, std::fabs(proj_logits[i] - final_logits[i]));
	CHECK(max_diff < 1e-5f,
	      "project_hidden_to_logits must match final_norm_and_lm_head, max_diff=" + std::to_string(max_diff));
}

void test_multigpu_cpu_split_scope_capture()
{
	const std::string model_path =
		(fs::temp_directory_path() / ("cinder_scope_split_" + std::to_string(::getpid()) + ".gguf")).string();
	ScopedTempFile tmp(model_path);
	CHECK(!ink2_synth::write_model(model_path, 123u).empty(), "failed to write Inkling2 model for split test");

	auto run_mode = [&](ExecMode mode, std::vector<scope::ScopeTokenEvent> &evs_out) -> bool {
		EngineOptions opts;
		opts.mode          = mode;
		opts.model_path    = model_path;
		opts.first_gpu     = GpuChoice::Cpu;
		opts.second_gpu    = GpuChoice::Cpu;
		opts.split_layer   = 3u;
		opts.expert_ratio  = 0.5f;
		opts.wire_f32      = true;
		opts.context_len   = 64u;
		opts.max_tokens    = 3u;
		opts.prefill_chunk = 2u; /* force multi-chunk solo LayerSplit pipeline */
		opts.temperature   = 0.0f;

		DualGpuEngine eng;
		std::string err;
		if (eng.init(opts, &err) != 0) {
			std::fprintf(stderr, "init failed for mode %d: %s\n", static_cast<int>(mode), err.c_str());
			return false;
		}

		const uint32_t n_visits = eng.config().inkling2.n_visits(eng.config().n_layers);
		auto plan = std::make_shared<scope::ScopePlan>();
		plan->flags = scope::kScopeCaptureTokenStats | scope::kScopeCaptureWrites |
			      scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		plan->lens_layers = {0u, 2u, n_visits - 1u};

		bool done = false;
		int drc = -1;
		BatchSubmitItem it;
		it.req.prompt_ids  = {1, 2, 3, 4, 5};
		it.req.max_tokens  = 3u;
		it.req.temperature = 0.0f;
		it.req.scope_plan  = plan;
		it.on_scope_token  = [&](const scope::ScopeTokenEvent &ev) { evs_out.push_back(ev); };
		it.on_done         = [&](int rc, const RunStats &, const std::string &) { done = true; drc = rc; };

		if (eng.submit_batch_request(std::move(it)) != 0)
			return false;
		while (!done)
			(void)eng.step_batch(&err);
		return drc == 0;
	};

	std::vector<scope::ScopeTokenEvent> ref_evs, ls_evs, es_evs;
	CHECK(run_mode(ExecMode::SingleCpu, ref_evs), "SingleCpu reference failed");
	CHECK(run_mode(ExecMode::LayerSplit, ls_evs), "LayerSplit(Cpu+Cpu) failed");
	CHECK(run_mode(ExecMode::ExpertSplit, es_evs), "ExpertSplit(Cpu+Cpu) failed");
	CHECK(ref_evs.size() == 3u && ls_evs.size() == 3u && es_evs.size() == 3u,
	      "split mode token counts must match SingleCpu");

	auto verify_against_ref = [&](const char *label, const std::vector<scope::ScopeTokenEvent> &got) {
		for (size_t i = 0u; i < ref_evs.size(); i++) {
			const auto &a = ref_evs[i];
			const auto &b = got[i];
			CHECK(a.token_id == b.token_id, std::string(label) + ": token_id mismatch at " + std::to_string(i));
			CHECK(a.step.writes.size() == b.step.writes.size(), std::string(label) + ": writes size mismatch");
			for (size_t j = 0u; j < a.step.writes.size(); j++) {
				CHECK(std::fabs(a.step.writes[j] - b.step.writes[j]) < 1e-4f,
				      std::string(label) + ": write mismatch at layer " + std::to_string(j));
			}
			CHECK(a.step.shares.size() == b.step.shares.size(), std::string(label) + ": shares size mismatch");
			for (size_t j = 0u; j < a.step.shares.size(); j++) {
				CHECK(std::fabs(a.step.shares[j] - b.step.shares[j]) < 1e-4f,
				      std::string(label) + ": share mismatch at layer " + std::to_string(j));
			}
			CHECK(a.step.reads.size() == b.step.reads.size(), std::string(label) + ": reads size mismatch");
			for (size_t j = 0u; j < a.step.reads.size(); j++) {
				CHECK(std::fabs(a.step.reads[j] - b.step.reads[j]) < 1e-4f,
				      std::string(label) + ": read mismatch");
			}
			CHECK(a.step.expert_ids == b.step.expert_ids, std::string(label) + ": expert_ids mismatch");
			CHECK(a.step.expert_shares == b.step.expert_shares, std::string(label) + ": expert_shares mismatch");
			CHECK(a.lens_active.size() == b.lens_active.size() && a.lens_active.size() == 3u,
			      std::string(label) + ": lens_active count mismatch");
			for (size_t li = 0u; li < a.lens_active.size(); li++) {
				CHECK(a.lens_active[li].layer == b.lens_active[li].layer &&
					      a.lens_active[li].ids[0] == b.lens_active[li].ids[0],
				      std::string(label) + ": lens top-1 mismatch at row " + std::to_string(li));
			}
		}
	};

	verify_against_ref("LayerSplit(Cpu+Cpu)", ls_evs);
	verify_against_ref("ExpertSplit(Cpu+Cpu)", es_evs);
}

void test_jlens_validation_and_inplace_safety()
{
	const fs::path base =
		fs::temp_directory_path() / ("cinder_jlens_hardening_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(base, ec);
	fs::create_directories(base, ec);
	struct DirCleanup {
		fs::path p;
		~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
	} cleanup{base};

	const uint32_t D = 4u;
	const uint32_t L = 3u;

	/* 1) Mid-loop shape mismatch must return -EINVAL and leave loaded() == false */
	{
		const fs::path dir = base / "partial_bad";
		fs::create_directories(dir, ec);
		std::map<std::string, scope::ScopeTensor> ts;
		ts["layer_0.weight"] = scope::ScopeTensor{
			{D, D},
			{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1}};
		ts["layer_1.weight"] = scope::ScopeTensor{{D, D + 1u}, std::vector<float>(D * (D + 1u), 0.0f)};
		CHECK(scope::write_scope_safetensors((dir / "jlens.safetensors").string(), ts) == 0,
		      "write partial_bad jlens failed");
		scope::LoadedJlens jl;
		CHECK(jl.load_from_dir(dir.string(), L, D) == -EINVAL,
		      "mid-loop bad weight shape must return -EINVAL");
		CHECK(!jl.loaded() && jl.weights.empty(),
		      "failed load_from_dir must not leave partial loaded() == true state");
	}

	/* 2) Deeper-model J-lens (layer_5 >= expected_n_layers) must be rejected, not silently truncated */
	{
		const fs::path dir = base / "too_deep";
		fs::create_directories(dir, ec);
		std::map<std::string, scope::ScopeTensor> ts;
		ts["layer_0.weight"] = scope::ScopeTensor{{D, D}, std::vector<float>(D * D, 0.25f)};
		ts["layer_5.weight"] = scope::ScopeTensor{{D, D}, std::vector<float>(D * D, 0.25f)};
		CHECK(scope::write_scope_safetensors((dir / "jlens.safetensors").string(), ts) == 0,
		      "write too_deep jlens failed");
		scope::LoadedJlens jl;
		CHECK(jl.load_from_dir(dir.string(), L, D) == -EINVAL,
		      "layer index >= expected_n_layers must return -EINVAL");
		CHECK(!jl.loaded(), "too_deep rejected load must stay unloaded");
	}

	/* 3) Mismatched meta.json n_layers must be rejected */
	{
		const fs::path dir = base / "meta_mismatch";
		fs::create_directories(dir, ec);
		std::map<std::string, scope::ScopeTensor> ts;
		ts["layer_0.weight"] = scope::ScopeTensor{{D, D}, std::vector<float>(D * D, 0.5f)};
		CHECK(scope::write_scope_safetensors((dir / "jlens.safetensors").string(), ts) == 0,
		      "write meta_mismatch jlens failed");
		std::ofstream ofs(dir / "meta.json");
		ofs << "{\"name\":\"meta_mismatch\",\"n_layers\":12,\"d_model\":4}";
		ofs.close();
		scope::LoadedJlens jl;
		CHECK(jl.load_from_dir(dir.string(), L, D) == -EINVAL,
		      "meta.json n_layers mismatch must return -EINVAL");
	}

	/* 4) In-place apply_jlens_row matches out-of-place and handles malformed short weight safely */
	{
		scope::LoadedJlens jl;
		jl.n_layers = 2u;
		jl.d_model  = D;
		jl.weights.resize(2u);
		jl.biases.resize(2u);
		jl.weights[0] = {
			 0.5f, -1.0f,  2.0f,  0.25f,
			 1.5f,  0.0f, -0.5f,  1.0f,
			-0.25f, 3.0f,  1.0f, -2.0f,
			 0.0f,  0.5f,  0.5f,  2.0f
		};
		jl.biases[0] = {0.1f, -0.2f, 0.3f, -0.4f};
		jl.weights[1] = {1.0f, 2.0f}; /* intentionally malformed (< D*D) */

		const std::vector<float> src = {1.2f, -0.7f, 0.4f, 2.1f};
		std::vector<float> out_oop(D, 0.0f);
		std::vector<float> buf_ip = src;
		scope::apply_jlens_row(jl, 0u, src.data(), out_oop.data());
		scope::apply_jlens_row(jl, 0u, buf_ip.data(), buf_ip.data());
		for (uint32_t i = 0u; i < D; i++) {
			CHECK(std::fabs(out_oop[i] - buf_ip[i]) < 1e-5f,
			      "in-place apply_jlens_row must match out-of-place");
		}

		std::vector<float> fallback(D, 0.0f);
		scope::apply_jlens_row(jl, 1u, src.data(), fallback.data());
		for (uint32_t i = 0u; i < D; i++) {
			CHECK(fallback[i] == src[i], "malformed short weight must fall back to identity");
		}
	}

	/* 5) Active J-lens with mismatched n_layers (same d_model) is ignored by DualGpuEngine */
	{
		const std::string model_path = (base / "ink2_mismatch.gguf").string();
		CHECK(!ink2_synth::write_model(model_path, 77u).empty(), "failed to write Inkling2 model");
		EngineOptions opts;
		opts.mode        = ExecMode::SingleCpu;
		opts.model_path  = model_path;
		opts.context_len = 32u;
		opts.max_tokens  = 1u;
		opts.temperature = 0.0f;
		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, "DualGpuEngine init failed: " + err);

		auto run_one = [&](std::shared_ptr<const scope::LoadedJlens> jl_ptr, scope::ScopeTokenEvent &ev_out) {
			eng.set_active_jlens(std::move(jl_ptr));
			auto plan = std::make_shared<scope::ScopePlan>();
			plan->flags = scope::kScopeCaptureLens;
			plan->lens_layers = {0u};
			bool done = false;
			BatchSubmitItem it;
			it.req.prompt_ids  = {1, 2};
			it.req.max_tokens  = 1u;
			it.req.temperature = 0.0f;
			it.req.scope_plan  = plan;
			it.on_scope_token  = [&](const scope::ScopeTokenEvent &ev) { ev_out = ev; };
			it.on_done         = [&](int, const RunStats &, const std::string &) { done = true; };
			(void)eng.submit_batch_request(std::move(it));
			while (!done)
				(void)eng.step_batch(&err);
		};

		scope::ScopeTokenEvent base_ev, bad_ev;
		run_one(nullptr, base_ev);

		const uint32_t d_model = eng.config().d_model;
		auto wrong_depth = std::make_shared<scope::LoadedJlens>();
		wrong_depth->name     = "wrong_depth";
		wrong_depth->n_layers = 2u; /* != n_visits (10) */
		wrong_depth->d_model  = d_model;
		wrong_depth->weights.resize(2u);
		wrong_depth->weights[0].assign(static_cast<size_t>(d_model) * d_model, 0.0f);
		wrong_depth->biases.resize(2u);
		wrong_depth->biases[0].assign(d_model, 5.0f);
		run_one(wrong_depth, bad_ev);

		CHECK(!bad_ev.lens_is_jlens && base_ev.lens_active.size() == 1u && bad_ev.lens_active.size() == 1u,
		      "mismatched-n_layers active J-lens must not set lens_is_jlens");
		CHECK(base_ev.lens_active[0].top_k == bad_ev.lens_active[0].top_k &&
			      std::memcmp(base_ev.lens_active[0].ids, bad_ev.lens_active[0].ids,
					  sizeof(base_ev.lens_active[0].ids)) == 0 &&
			      std::memcmp(base_ev.lens_active[0].prob_bytes, bad_ev.lens_active[0].prob_bytes,
					  sizeof(base_ev.lens_active[0].prob_bytes)) == 0,
		      "mismatched-n_layers active J-lens must be ignored in favor of logit lens");
	}
}
} /* namespace */

int main()
{
	test_scope_plan_predicates();
	test_entropy_computation();
	test_backend_default_scope_hooks();
	test_engine_scope_callbacks();
	test_scope_lens_unit();
	test_inkling2_scope_telemetry_and_jlens();
	test_cpu_ref_scope_telemetry_and_head_parity();
	test_multigpu_cpu_split_scope_capture();
	test_jlens_validation_and_inplace_safety();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_scope: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_engine_scope: PASS\n");
	return 0;
}
