/*
 * Cinder: tests/test_engine_eagle3_e2e.cpp
 *
 * End-to-end tests for WS-3E PR 3 (--draft-mode eagle3 --eagle3-model <dir>):
 *   1. CLI option parsing & model_fit estimate_eagle3_drafter_bytes() sizing.
 *   2. DualGpuEngine::init validation (missing checkpoint, cross-GPU rejection, bad path).
 *   3. Solo EAGLE-3 speculative decoding on CPU (and live Metal when not --cpu-only):
 *      - Greedy output matches SingleCpu / SingleMetal token-for-token with compressed d2t
 *        vocab, with and without hybrid prompt-copy (--draft-hybrid-agree 0 / 1), and with
 *        empirical hold_costs adaptive depth enabled.
 *      - Prefix-cache restore keeps drafting active and output exact.
 *      - Option 2 multi-slot switch disables taps cleanly and re-arms on the next solo request.
 *      - Stochastic sampling is reproducible and grammar-constrained decoding stays legal.
 *      - Mid-request drafter failure (NaN logits) falls back to plain decode cleanly.
 */

#include "fit/cli_options.h"
#include "formats/eagle3_model.h"
#include "text/grammar.h"
#include "harness/mini_gguf.h"
#include "fit/model_fit.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct TempFile {
	std::string path;
	explicit TempFile(std::string p) : path(std::move(p)) {}
	~TempFile()
	{
		if (!path.empty())
			(void)unlink(path.c_str());
	}
};

struct TempDir {
	std::string path;
	explicit TempDir(const std::string &tag)
	{
		path = "/tmp/cinder_eagle3_e2e_" + tag + "_" + std::to_string(getpid());
		std::filesystem::remove_all(path);
		std::filesystem::create_directories(path);
	}
	~TempDir()
	{
		if (!path.empty())
			std::filesystem::remove_all(path);
	}
};

struct RawStTensor {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

bool write_safetensors_file(const std::string &path, const std::vector<RawStTensor> &tensors)
{
	std::string hdr = "{";
	uint64_t off = 0u;
	for (size_t i = 0u; i < tensors.size(); i++) {
		const auto &t = tensors[i];
		if (i > 0u)
			hdr += ",";
		hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
		for (size_t s = 0u; s < t.shape.size(); s++) {
			if (s > 0u)
				hdr += ",";
			hdr += std::to_string(t.shape[s]);
		}
		const uint64_t end = off + t.bytes.size();
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) +
		       "]}";
		off = end;
	}
	hdr += "}";

	std::ofstream ofs(path, std::ios::out | std::ios::binary | std::ios::trunc);
	if (!ofs)
		return false;
	const uint64_t hdr_len = hdr.size();
	ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
	ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const auto &t : tensors) {
		if (!t.bytes.empty())
			ofs.write(reinterpret_cast<const char *>(t.bytes.data()),
			          static_cast<std::streamsize>(t.bytes.size()));
	}
	return static_cast<bool>(ofs);
}

RawStTensor make_f32_st(const std::string &name, const std::vector<uint64_t> &shape,
                        const std::vector<float> &vals)
{
	RawStTensor t;
	t.name = name;
	t.dtype = "F32";
	t.shape = shape;
	t.bytes.resize(vals.size() * sizeof(float));
	if (!vals.empty())
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	return t;
}

RawStTensor make_i64_st(const std::string &name, const std::vector<int64_t> &vals)
{
	RawStTensor t;
	t.name = name;
	t.dtype = "I64";
	t.shape = {vals.size()};
	t.bytes.resize(vals.size() * sizeof(int64_t));
	if (!vals.empty())
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	return t;
}

std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> out(n);
	for (size_t i = 0u; i < n; i++)
		out[i] = dist(rng);
	return out;
}

/*
 * Write a synthetic EAGLE-3 checkpoint matching the cycle GGUF model (d_model=64, n_layers=2,
 * vocab_size=64 by default in cinder::test_synth::write_cycle_model).
 */
void write_cycle_eagle3_ckpt(const std::string &dir, uint32_t V = 48u, uint32_t DV = 24u,
                             uint32_t H = 32u, uint32_t I = 64u, uint32_t NH = 4u,
                             uint32_t NKV = 2u, const std::vector<uint32_t> &tap_ids = {0u, 1u},
                             bool include_embed = true, bool include_head = true,
                             bool poison_head_nan = false, uint32_t seed = 31337u)
{
	std::string taps_json = "[";
	for (size_t i = 0u; i < tap_ids.size(); i++) {
		if (i > 0u)
			taps_json += ",";
		taps_json += std::to_string(tap_ids[i]);
	}
	taps_json += "]";

	const std::string cfg_json = "{\n"
	                             "  \"hidden_size\": " +
	                             std::to_string(H) +
	                             ",\n"
	                             "  \"intermediate_size\": " +
	                             std::to_string(I) +
	                             ",\n"
	                             "  \"num_hidden_layers\": 1,\n"
	                             "  \"num_attention_heads\": " +
	                             std::to_string(NH) +
	                             ",\n"
	                             "  \"num_key_value_heads\": " +
	                             std::to_string(NKV) +
	                             ",\n"
	                             "  \"vocab_size\": " +
	                             std::to_string(V) +
	                             ",\n"
	                             "  \"draft_vocab_size\": " +
	                             std::to_string(DV) +
	                             ",\n"
	                             "  \"rms_norm_eps\": 1e-6,\n"
	                             "  \"rope_theta\": 10000.0,\n"
	                             "  \"eagle_config\": {\n"
	                             "    \"aux_hidden_state_layer_ids\": " +
	                             taps_json +
	                             "\n"
	                             "  }\n"
	                             "}\n";
	{
		std::ofstream ofs(dir + "/config.json", std::ios::out | std::ios::trunc);
		ofs << cfg_json;
	}

	std::mt19937 rng(seed);
	const uint32_t head_dim = H / NH;
	const uint32_t q_dim = NH * head_dim;
	const uint32_t kv_dim = NKV * head_dim;
	const uint32_t fc_in = static_cast<uint32_t>(tap_ids.size()) * H;
	std::vector<float> ones_h(H, 1.0f);

	std::vector<RawStTensor> tensors;
	tensors.push_back(make_f32_st("fc.weight", {H, fc_in},
	                              rand_vec(rng, static_cast<size_t>(H) * fc_in, 0.1f)));
	tensors.push_back(make_f32_st("midlayer.input_layernorm.weight", {H}, ones_h));
	tensors.push_back(make_f32_st("midlayer.hidden_norm.weight", {H}, ones_h));
	tensors.push_back(make_f32_st("midlayer.post_attention_layernorm.weight", {H}, ones_h));
	tensors.push_back(make_f32_st("midlayer.self_attn.q_proj.weight", {q_dim, 2u * H},
	                              rand_vec(rng, static_cast<size_t>(q_dim) * 2u * H, 0.08f)));
	tensors.push_back(make_f32_st("midlayer.self_attn.k_proj.weight", {kv_dim, 2u * H},
	                              rand_vec(rng, static_cast<size_t>(kv_dim) * 2u * H, 0.08f)));
	tensors.push_back(make_f32_st("midlayer.self_attn.v_proj.weight", {kv_dim, 2u * H},
	                              rand_vec(rng, static_cast<size_t>(kv_dim) * 2u * H, 0.08f)));
	tensors.push_back(make_f32_st("midlayer.self_attn.o_proj.weight", {H, q_dim},
	                              rand_vec(rng, static_cast<size_t>(H) * q_dim, 0.08f)));
	tensors.push_back(make_f32_st("midlayer.mlp.gate_proj.weight", {I, H},
	                              rand_vec(rng, static_cast<size_t>(I) * H, 0.08f)));
	tensors.push_back(make_f32_st("midlayer.mlp.up_proj.weight", {I, H},
	                              rand_vec(rng, static_cast<size_t>(I) * H, 0.08f)));
	tensors.push_back(make_f32_st("midlayer.mlp.down_proj.weight", {H, I},
	                              rand_vec(rng, static_cast<size_t>(H) * I, 0.08f)));
	tensors.push_back(make_f32_st("norm.weight", {H}, ones_h));
	if (include_embed) {
		tensors.push_back(make_f32_st("embed_tokens.weight", {V, H},
		                              rand_vec(rng, static_cast<size_t>(V) * H, 0.1f)));
	}
	if (include_head) {
		std::vector<float> head_w =
			poison_head_nan
				? std::vector<float>(static_cast<size_t>(DV) * H,
		                                     std::numeric_limits<float>::quiet_NaN())
				: rand_vec(rng, static_cast<size_t>(DV) * H, 0.1f);
		tensors.push_back(make_f32_st("lm_head.weight", {DV, H}, head_w));
	}
	if (DV < V) {
		/* Map draft index i -> target token (5 + i) using upstream delta encoding d2t[i] = target - i. */
		std::vector<int64_t> d2t(DV);
		for (uint32_t i = 0u; i < DV; i++) {
			const uint32_t target_id = std::min<uint32_t>(5u + i, V - 1u);
			d2t[i] = static_cast<int64_t>(target_id) - static_cast<int64_t>(i);
		}
		tensors.push_back(make_i64_st("d2t", d2t));
	}
	CHECK(write_safetensors_file(dir + "/model.safetensors", tensors),
	      "write synthetic EAGLE-3 safetensors");
}

cinder::EngineOptions e3_engine_opts(const std::string &model, const std::string &eagle3_dir,
                                     cinder::GpuChoice gpu)
{
	cinder::EngineOptions o{};
	o.model_path = model;
	o.mode = cinder::ExecMode::Speculative;
	o.draft_mode = cinder::DraftMode::Eagle3;
	o.eagle3_model_path = eagle3_dir;
	o.target_gpu = gpu;
	o.draft_gpu = gpu;
	o.draft_tokens = 4u;
	o.draft_tokens_explicit = true;
	o.context_len = 128u;
	o.max_batch_size = 2u;
	o.prefill_chunk = 32u;
	o.prefix_cache_slots = 0u;
	o.prefix_cache_mb = 0u;
	o.kv_type_k = cinder::KvCacheType::F16;
	o.kv_type_v = cinder::KvCacheType::F16;
	o.adaptive_draft.enabled = false;
	o.adaptive_draft_explicit = true;
	return o;
}

std::vector<int32_t> cycle_prompt()
{
	std::vector<int32_t> p;
	for (int32_t t = 5; t < 37; t++)
		p.push_back(t);
	for (int32_t t = 5; t < 14; t++)
		p.push_back(t);
	return p;
}

struct TestSampling {
	float temperature = -1.0f;
	float top_p = -1.0f;
	uint64_t seed = 0u;
	bool has_seed = false;
};

int run_request(cinder::DualGpuEngine &eng, const std::vector<int32_t> &prompt, uint32_t max_tokens,
                uint32_t ckpt_pos, cinder::RunStats &st, const TestSampling *samp = nullptr,
                std::shared_ptr<cinder::TokenConstraint> constraint = nullptr)
{
	bool done = false;
	int rc_out = -EIO;
	cinder::BatchSubmitItem item{};
	item.req.prompt_ids = prompt;
	item.req.max_tokens = max_tokens;
	item.req.prefix_checkpoint_pos = ckpt_pos;
	if (samp) {
		item.req.temperature = samp->temperature;
		item.req.top_p = samp->top_p;
		item.req.seed = samp->seed;
		item.req.has_seed = samp->has_seed;
	}
	item.req.constraint = std::move(constraint);
	item.on_done = [&](int rc, const cinder::RunStats &s, const std::string &) {
		rc_out = rc;
		st = s;
		done = true;
	};
	const int src = eng.submit_batch_request(std::move(item));
	if (src != 0)
		return src;
	std::string err;
	uint32_t guard = 0u;
	while (eng.step_batch(&err) && guard++ < 512u) {}
	return done ? rc_out : -EIO;
}

cinder::RunStats single_reference(const std::string &model, cinder::GpuChoice gpu,
                                  const std::vector<int32_t> &prompt, uint32_t max_tokens)
{
	cinder::EngineOptions ro = e3_engine_opts(model, "", gpu);
	ro.mode = (gpu == cinder::GpuChoice::Metal) ? cinder::ExecMode::SingleMetal
	                                            : cinder::ExecMode::SingleCpu;
	ro.draft_mode = cinder::DraftMode::External;
	cinder::DualGpuEngine eng;
	std::string err;
	cinder::RunStats ref{};
	if (eng.init(ro, &err) != 0 || eng.generate(prompt, max_tokens, ref, nullptr, &err) != 0) {
		std::fprintf(stderr, "FAIL: single reference failed: %s\n", err.c_str());
		g_failures++;
	}
	return ref;
}

void test_cli_and_model_fit()
{
	cinder::DraftMode dm = cinder::DraftMode::External;
	CHECK(cinder::cli::parse_draft_mode("eagle3", dm) && dm == cinder::DraftMode::Eagle3,
	      "parse_draft_mode recognizes 'eagle3'");

	cinder::EngineOptions opts{};
	cinder::cli::EngineCliState st{};
	std::vector<std::string> args = {"--mode", "speculative",    "--draft-mode",
	                                 "eagle3", "--eagle3-model", "/tmp/my_e3"};
	std::vector<char *> argv;
	for (auto &s : args)
		argv.push_back(s.data());
	for (int i = 0; i < static_cast<int>(argv.size()); i++) {
		CHECK(cinder::cli::try_parse_engine_flag(static_cast<int>(argv.size()), argv.data(),
		                                         i, opts, st) == 1,
		      "CLI parses --draft-mode eagle3 and --eagle3-model");
	}
	CHECK(opts.draft_mode == cinder::DraftMode::Eagle3, "CLI sets DraftMode::Eagle3");
	CHECK(opts.eagle3_model_path == "/tmp/my_e3", "CLI sets eagle3_model_path");
	CHECK(cinder::spec_max_verify_rows(opts) == 17u,
	      "spec_max_verify_rows widens to hybrid max_verify_window + 1 for EAGLE-3");

	TempFile gguf(
		cinder::test_synth::write_cycle_model(971u, 32u, /*with_mtp=*/false, "e3_fit"));
	TempDir ckpt("fit");
	write_cycle_eagle3_ckpt(ckpt.path);

	cinder::Eagle3Config e3_cfg;
	std::string err;
	CHECK(cinder::parse_eagle3_config(ckpt.path, e3_cfg, &err) == 0,
	      ("parse cfg: " + err).c_str());
	cinder::ModelConfig target_cfg{};
	target_cfg.d_model = 32u;
	target_cfg.n_layers = 2u;
	target_cfg.vocab_size = 48u;
	const cinder::EngineOptions fit_opts =
		e3_engine_opts(gguf.path, ckpt.path, cinder::GpuChoice::Metal);
	const uint64_t kv_per_tok = cinder::estimate_eagle3_kv_bytes_per_token(e3_cfg);
	CHECK(kv_per_tok == 1ull * 2ull * (2ull * 8ull) * 4ull,
	      "estimate_eagle3_kv_bytes_per_token matches L * 2 * kvd * 4");
	const uint64_t fixed_bytes =
		cinder::estimate_eagle3_drafter_bytes(e3_cfg, target_cfg, fit_opts, ckpt.path);
	cinder::EngineOptions auto_opts = fit_opts;
	auto_opts.context_len = 0u;
	const uint64_t auto_fixed_bytes =
		cinder::estimate_eagle3_drafter_bytes(e3_cfg, target_cfg, auto_opts, ckpt.path);
	CHECK(fixed_bytes == auto_fixed_bytes + 128ull * kv_per_tok,
	      "context_len=0 omits context KV from fixed bytes so auto-context charges it per "
	      "token");
	const uint64_t min_scratch_and_logits =
		17ull * 24ull * 4ull +
		128ull * (8ull * 32ull + 2ull * 32ull + 2ull * 16ull + 2ull * 64ull) * 4ull +
		2ull * 32ull * 4ull;
	CHECK(auto_fixed_bytes > min_scratch_and_logits,
	      "estimate_eagle3_drafter_bytes accounts for multi-step logits and full Metal/HIP "
	      "scratch");

	/* Auto-context FitPlan must charge EAGLE-3 per-token KV when shrinking context_len. */
	cinder::ModelFootprint fp{};
	fp.total_weight_bytes = 100ull * 1024ull * 1024ull;
	fp.runtime_overhead_bytes = 32ull * 1024ull * 1024ull;
	fp.kv_bytes_per_token = 4096ull;
	fp.max_model_context = 32768u;
	cinder::HardwareProfile hw{};
	hw.metal_working_set_bytes = 512ull * 1024ull * 1024ull;
	cinder::FitRequest req{};
	req.mode_explicit = true;
	req.explicit_mode = cinder::FitExecMode::Speculative;
	req.has_first_gpu = true;
	req.first_gpu = cinder::GpuChoice::Metal;
	req.has_second_gpu = true;
	req.second_gpu = cinder::GpuChoice::Metal;
	req.requested_context_len = 0u;
	req.max_batch_size = 1u;
	req.spec_draft_sized = true;
	req.spec_draft_fixed_bytes = 64ull * 1024ull * 1024ull;
	req.spec_draft_kv_bytes_per_token = 0u;
	const cinder::FitPlan plan_no_kv = cinder::plan_model_fit(fp, hw, req);
	req.spec_draft_kv_bytes_per_token = 16384ull;
	const cinder::FitPlan plan_with_kv = cinder::plan_model_fit(fp, hw, req);
	CHECK(plan_no_kv.fits && plan_with_kv.fits, "auto-context EAGLE-3 fit plans succeed");
	CHECK(plan_with_kv.resolved_context_len < plan_no_kv.resolved_context_len,
	      "auto-context FitPlan shrinks resolved_context_len when charging EAGLE-3 per-token "
	      "KV");
}

void test_init_validation()
{
	TempFile gguf(
		cinder::test_synth::write_cycle_model(972u, 32u, /*with_mtp=*/false, "e3_val"));
	TempDir ckpt("val");
	write_cycle_eagle3_ckpt(ckpt.path);

	{
		cinder::EngineOptions o = e3_engine_opts(gguf.path, "", cinder::GpuChoice::Cpu);
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == -EINVAL, "missing --eagle3-model fails with -EINVAL");
	}
	{
		cinder::EngineOptions o =
			e3_engine_opts(gguf.path, ckpt.path, cinder::GpuChoice::Cpu);
		o.draft_gpu = cinder::GpuChoice::Metal;
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == -ENOTSUP, "cross-GPU EAGLE-3 fails with -ENOTSUP");
	}
	{
		cinder::EngineOptions o = e3_engine_opts(
			gguf.path, "/tmp/cinder_no_such_eagle3_dir_999999", cinder::GpuChoice::Cpu);
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) != 0, "nonexistent EAGLE-3 checkpoint fails init");
	}
}

void run_backend_suite(cinder::GpuChoice gpu, const char *label)
{
	const std::string tag = std::string(label);
	const std::string model_tag = "e3_e2e_" + tag;
	TempFile gguf(
		cinder::test_synth::write_cycle_model(gpu == cinder::GpuChoice::Metal ? 973u : 974u,
	                                              32u, /*with_mtp=*/false, model_tag.c_str()));
	TempDir ckpt("suite_" + tag);
	write_cycle_eagle3_ckpt(ckpt.path);

	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 20u;
	const cinder::RunStats ref = single_reference(gguf.path, gpu, prompt, kMaxTokens);
	CHECK(ref.generated_ids.size() == kMaxTokens && ref.generated_ids[0] == 14 &&
	              ref.generated_ids[1] == 15,
	      (tag + ": cycle reference generated expected sequence").c_str());

	/* 1. Greedy parity: drafter-only, hybrid agree=1, hybrid agree=0, and adaptive hold_costs. */
	struct Case {
		const char *name;
		bool copy;
		uint32_t agree;
		bool adaptive;
	};
	const Case cases[] = {
		{"drafter only", false, 1u, false},
		{"hybrid agree=1", true, 1u, false},
		{"hybrid agree=0", true, 0u, false},
		{"adaptive hold_costs", true, 1u, true},
	};
	for (const Case &c : cases) {
		cinder::EngineOptions o = e3_engine_opts(gguf.path, ckpt.path, gpu);
		o.hybrid_draft.enable_prompt_copy = c.copy;
		o.hybrid_draft.copy_agree_tokens = c.agree;
		o.adaptive_draft.enabled = c.adaptive;
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, (tag + " " + c.name + ": init: " + err).c_str());
		cinder::RunStats st{};
		CHECK(run_request(eng, prompt, kMaxTokens, 0u, st) == 0,
		      (tag + " " + c.name + ": request").c_str());
		CHECK(st.generated_ids == ref.generated_ids,
		      (tag + " " + c.name + ": matches single-backend greedy decode").c_str());
		CHECK(st.spec_rounds > 0u && st.spec_drafted > 0u,
		      (tag + " " + c.name + ": drafter ran speculative rounds").c_str());
		if (c.copy && c.agree == 0u) {
			CHECK(st.spec_drafted > o.draft_tokens * st.spec_rounds &&
			              st.spec_accepted > o.draft_tokens * st.spec_rounds,
			      (tag + ": hybrid prompt-copy widened round and was accepted")
			              .c_str());
		}
	}

	/* 2. Prefix-cache restore keeps EAGLE-3 drafting exact. */
	{
		cinder::EngineOptions o = e3_engine_opts(gguf.path, ckpt.path, gpu);
		o.hybrid_draft.copy_agree_tokens = 0u;
		o.prefix_cache_slots = 4u;
		o.prefix_cache_mb = 16u;
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, (tag + " prefix: init: " + err).c_str());

		cinder::RunStats cold{}, hit{};
		CHECK(run_request(eng, prompt, kMaxTokens, 36u, cold) == 0,
		      (tag + " prefix: cold").c_str());
		CHECK(!cold.prefix_cache_hit && cold.generated_ids == ref.generated_ids,
		      (tag + " prefix: cold matches reference").c_str());
		CHECK(run_request(eng, prompt, kMaxTokens, 0u, hit) == 0,
		      (tag + " prefix: hit").c_str());
		CHECK(hit.prefix_cache_hit && hit.cached_prompt_tokens == 36u,
		      (tag + " prefix: restored 36-token checkpoint").c_str());
		CHECK(hit.generated_ids == ref.generated_ids,
		      (tag + " prefix: restored request matches reference").c_str());
		CHECK(hit.spec_rounds > 0u,
		      (tag + " prefix: restored request drafted speculatively").c_str());
	}

	/* 3. Mid-request drafter failure (NaN lm_head) falls back cleanly to plain decode. */
	{
		TempDir bad_ckpt("nan_" + tag);
		write_cycle_eagle3_ckpt(bad_ckpt.path, 48u, 24u, 32u, 64u, 4u, 2u, {0u, 1u}, true,
		                        true,
		                        /*poison_head_nan=*/true);
		cinder::EngineOptions o = e3_engine_opts(gguf.path, bad_ckpt.path, gpu);
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, (tag + " fallback: init: " + err).c_str());
		cinder::RunStats st{};
		CHECK(run_request(eng, prompt, 12u, 0u, st) == 0,
		      (tag + " fallback: failing draft chain does not fail request").c_str());
		std::vector<int32_t> ref12(ref.generated_ids.begin(),
		                           ref.generated_ids.begin() + 12u);
		CHECK(st.generated_ids == ref12,
		      (tag + " fallback: output matches plain greedy decode").c_str());
		CHECK(st.spec_rounds == 0u,
		      (tag + " fallback: zero speculative rounds completed").c_str());
	}
}

void test_cpu_stochastic_grammar_and_option2_switch()
{
	TempFile gguf(
		cinder::test_synth::write_cycle_model(975u, 32u, /*with_mtp=*/false, "e3_extra"));
	TempDir ckpt("extra");
	write_cycle_eagle3_ckpt(ckpt.path);

	const std::vector<int32_t> prompt = cycle_prompt();
	constexpr uint32_t kMaxTokens = 16u;
	const cinder::RunStats ref_a =
		single_reference(gguf.path, cinder::GpuChoice::Cpu, prompt, kMaxTokens);

	/* 1. Stochastic sampling reproducibility under EAGLE-3. */
	{
		TestSampling samp{};
		samp.temperature = 0.8f;
		samp.top_p = 0.95f;
		samp.seed = 424242ull;
		samp.has_seed = true;
		cinder::RunStats s1{}, s2{};
		for (int run = 0; run < 2; run++) {
			cinder::EngineOptions o =
				e3_engine_opts(gguf.path, ckpt.path, cinder::GpuChoice::Cpu);
			cinder::DualGpuEngine eng;
			std::string err;
			CHECK(eng.init(o, &err) == 0, ("stochastic init: " + err).c_str());
			cinder::RunStats &dst = (run == 0) ? s1 : s2;
			CHECK(run_request(eng, prompt, kMaxTokens, 0u, dst, &samp) == 0,
			      "stochastic EAGLE-3 request succeeds");
		}
		CHECK(s1.generated_ids.size() == kMaxTokens && s1.generated_ids == s2.generated_ids,
		      "stochastic EAGLE-3 sampling is deterministic for identical seeds");
		CHECK(s1.spec_rounds > 0u, "stochastic EAGLE-3 ran speculative rounds");
	}

	/* 2. Grammar-constrained decoding preserves constraint legality under EAGLE-3. */
	{
		struct EvenTokenConstraint : cinder::TokenConstraint {
			std::vector<int32_t> accepted;
			size_t saved_len = 0u;
			void mask_logits(float *logits, uint32_t vocab_size) override
			{
				for (uint32_t i = 0u; i < vocab_size; i++) {
					if ((i % 2u) != 0u)
						logits[i] = -std::numeric_limits<float>::infinity();
				}
			}
			bool accept_token(int32_t tok) override
			{
				if (tok < 0 || (tok % 2) != 0)
					return false;
				accepted.push_back(tok);
				return true;
			}
			void save_checkpoint() override
			{
				saved_len = accepted.size();
			}
			void restore_checkpoint() override
			{
				if (saved_len < accepted.size())
					accepted.resize(saved_len);
			}
		};

		auto grammar = std::make_shared<EvenTokenConstraint>();
		cinder::EngineOptions o =
			e3_engine_opts(gguf.path, ckpt.path, cinder::GpuChoice::Cpu);
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, ("grammar init: " + err).c_str());
		cinder::RunStats st{};
		CHECK(run_request(eng, prompt, 10u, 0u, st, nullptr, grammar) == 0,
		      "grammar-constrained EAGLE-3 request succeeds");
		CHECK(st.generated_ids.size() == 10u,
		      "grammar-constrained EAGLE-3 produced 10 tokens");
		for (int32_t tok : st.generated_ids)
			CHECK((tok % 2) == 0, "every emitted token obeys the grammar mask");
	}

	/* 3. Option 2 multi-slot switch disables EAGLE-3 taps cleanly and re-arms on next solo request. */
	{
		std::vector<int32_t> prompt_b;
		for (int32_t t = 12; t < 26; t++)
			prompt_b.push_back(t);
		const cinder::RunStats ref_b =
			single_reference(gguf.path, cinder::GpuChoice::Cpu, prompt_b, kMaxTokens);

		cinder::EngineOptions o =
			e3_engine_opts(gguf.path, ckpt.path, cinder::GpuChoice::Cpu);
		cinder::DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(o, &err) == 0, ("option2 init: " + err).c_str());

		bool done_a = false, done_b = false;
		int rc_a = -EIO, rc_b = -EIO;
		cinder::RunStats st_a{}, st_b{};

		cinder::BatchSubmitItem item_a{};
		item_a.req.prompt_ids = prompt;
		item_a.req.max_tokens = kMaxTokens;
		item_a.on_done = [&](int rc, const cinder::RunStats &s, const std::string &) {
			rc_a = rc;
			st_a = s;
			done_a = true;
		};
		CHECK(eng.submit_batch_request(std::move(item_a)) == 0, "submit A");
		CHECK(eng.step_batch(&err), "step A prefill");
		CHECK(eng.step_batch(&err), "step A speculative round");

		cinder::BatchSubmitItem item_b{};
		item_b.req.prompt_ids = prompt_b;
		item_b.req.max_tokens = kMaxTokens;
		item_b.on_done = [&](int rc, const cinder::RunStats &s, const std::string &) {
			rc_b = rc;
			st_b = s;
			done_b = true;
		};
		CHECK(eng.submit_batch_request(std::move(item_b)) == 0, "submit B mid-flight");

		uint32_t guard = 0u;
		while (eng.step_batch(&err) && guard++ < 512u) {}
		CHECK(done_a && rc_a == 0 && st_a.generated_ids == ref_a.generated_ids,
		      "request A stayed exact across Option 2 switch");
		CHECK(done_b && rc_b == 0 && st_b.generated_ids == ref_b.generated_ids,
		      "request B matched reference");

		cinder::RunStats solo{};
		CHECK(run_request(eng, prompt, kMaxTokens, 0u, solo) == 0,
		      "subsequent solo request");
		CHECK(solo.generated_ids == ref_a.generated_ids && solo.spec_rounds > 0u,
		      "EAGLE-3 re-arms cleanly once engine is solo again");
	}
}

} /* namespace */

int main(int argc, char **argv)
{
	bool cpu_only = false;
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			cpu_only = true;
	}

	test_cli_and_model_fit();
	test_init_validation();
	run_backend_suite(cinder::GpuChoice::Cpu, "cpu");
	test_cpu_stochastic_grammar_and_option2_switch();
	if (!cpu_only)
		run_backend_suite(cinder::GpuChoice::Metal, "metal");

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_eagle3_e2e: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_eagle3_e2e (%s)\n", cpu_only ? "cpu-only" : "cpu+metal");
	return 0;
}
