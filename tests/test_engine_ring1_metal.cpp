/*
 * Cinder: tests/test_engine_ring1_metal.cpp
 *
 * Metal Ring 1 GPU sampling & single-CB decode tests:
 *   (a) Direct Metal final_norm_and_sample() parity vs gpu_sample_reference() and
 *       sample_token_u() across greedy (ties, NaN, +/-inf) and stochastic
 *       (top_k = 1, 5, 40, 64; top_p = 0.5, 0.95, 1.0) on small & large vocabs,
 *       plus negative validation (-ENOTSUP / -EINVAL) and batched sampling.
 *   (b) DualGpuEngine SingleMetal B=1 and B=4 (dense, hybrid qwen35, MoE qwen35moe)
 *       exact token parity vs SingleCpu, verifying cb_commits drops to ~1/step
 *       (<= 2 + n_gen for B=1) and logits_memcpy_bytes == 0 during GPU sampling.
 *   (c) --profile-ops attributes non-zero GPU op buckets on single-CB decode.
 */
#include "backend.h"
#include "json.h"
#include "perf_profiler.h"
#include "sampling.h"
#include "scheduler.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <utility>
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

struct TempFile {
	std::string path;
	explicit TempFile(const std::string &tag)
	{
		std::string tmpl = "/tmp/cinder_ring1_metal_" + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		int fd = ::mkstemp(buf.data());
		if (fd < 0)
			std::abort();
		::close(fd);
		path.assign(buf.data());
	}
	~TempFile()
	{
		if (!path.empty())
			::unlink(path.c_str());
	}
	TempFile(const TempFile &) = delete;
	TempFile &operator=(const TempFile &) = delete;
};

class MiniGgufWriter {
public:
	void add_str(const std::string &k, const std::string &v)
	{
		KV kv;
		kv.key = k;
		kv.type = 8u;
		kv.sval = v;
		kvs_.push_back(std::move(kv));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		KV kv;
		kv.key = k;
		kv.type = 4u;
		kv.u32 = v;
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		KV kv;
		kv.key = k;
		kv.type = 6u;
		kv.f32 = v;
		kvs_.push_back(std::move(kv));
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		KV kv;
		kv.key = k;
		kv.type = 9u;
		kv.arr_elem_type = 8u;
		kv.sarr = v;
		kvs_.push_back(std::move(kv));
	}

	void add_f32_tensor(const std::string &name,
			    const std::vector<uint64_t> &dims,
			    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.type = 0u; /* F32 */
		t.raw.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(t.raw.data(), vals.data(), t.raw.size());
		tensors_.push_back(std::move(t));
	}

	bool write(const std::string &path) const
	{
		std::FILE *f = std::fopen(path.c_str(), "wb");
		if (!f)
			return false;
		auto w_u32 = [&](uint32_t v) { std::fwrite(&v, sizeof(v), 1, f); };
		auto w_u64 = [&](uint64_t v) { std::fwrite(&v, sizeof(v), 1, f); };
		auto w_f32 = [&](float v) { std::fwrite(&v, sizeof(v), 1, f); };
		auto w_str = [&](const std::string &s) {
			w_u64(static_cast<uint64_t>(s.size()));
			if (!s.empty())
				std::fwrite(s.data(), 1, s.size(), f);
		};

		w_u32(0x46554747u); /* GGUF */
		w_u32(3u);
		w_u64(static_cast<uint64_t>(tensors_.size()));
		w_u64(static_cast<uint64_t>(kvs_.size()));

		for (const auto &kv : kvs_) {
			w_str(kv.key);
			w_u32(kv.type);
			if (kv.type == 8u) {
				w_str(kv.sval);
			} else if (kv.type == 4u) {
				w_u32(kv.u32);
			} else if (kv.type == 6u) {
				w_f32(kv.f32);
			} else if (kv.type == 9u) {
				w_u32(kv.arr_elem_type);
				w_u64(static_cast<uint64_t>(kv.sarr.size()));
				for (const auto &s : kv.sarr)
					w_str(s);
			}
		}

		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			w_str(t.name);
			w_u32(static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				w_u64(d);
			w_u32(t.type);
			w_u64(off);
			off = (off + t.raw.size() + 31ull) & ~31ull;
		}

		const long pos = std::ftell(f);
		const size_t pad = (32u - (static_cast<size_t>(pos) % 32u)) % 32u;
		for (size_t i = 0u; i < pad; i++)
			std::fputc(0, f);

		for (const auto &t : tensors_) {
			if (!t.raw.empty())
				std::fwrite(t.raw.data(), 1, t.raw.size(), f);
			const size_t tpad = (32u - (t.raw.size() % 32u)) % 32u;
			for (size_t i = 0u; i < tpad; i++)
				std::fputc(0, f);
		}
		std::fclose(f);
		return true;
	}

private:
	struct KV {
		std::string              key;
		uint32_t                 type = 0u;
		uint32_t                 u32 = 0u;
		float                    f32 = 0.0f;
		std::string              sval;
		uint32_t                 arr_elem_type = 0u;
		std::vector<std::string> sarr;
	};
	struct Tensor {
		std::string           name;
		std::vector<uint64_t> dims;
		uint32_t              type = 0u;
		std::vector<uint8_t>  raw;
	};
	std::vector<KV>     kvs_;
	std::vector<Tensor> tensors_;
};

std::vector<std::string> make_vocab(uint32_t V)
{
	std::vector<std::string> v(V);
	for (uint32_t i = 0u; i < V; i++)
		v[i] = "t" + std::to_string(i);
	return v;
}

std::vector<float> rand_vec(std::mt19937 &rng, size_t n, float amp)
{
	std::uniform_real_distribution<float> dist(-amp, amp);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

std::vector<float> norm_vec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.85f, 1.15f);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}
enum class SynthArch { DenseQwen3, HybridQwen35, MoeQwen35 };

bool write_synth_model(const std::string &path,
		       SynthArch arch,
		       uint32_t V,
		       uint32_t seed)
{
	const uint32_t D   = 64u;
	const uint32_t NH  = 4u;
	const uint32_t NKV = 2u;
	const uint32_t HD  = 16u;
	const uint32_t FF  = 128u;
	const uint32_t L   = 2u;
	std::mt19937 rng(seed);
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	MiniGgufWriter w;
	const std::string a = (arch == SynthArch::DenseQwen3) ? "qwen3"
			      : (arch == SynthArch::HybridQwen35) ? "qwen35" : "qwen35moe";
	w.add_str("general.architecture", a);
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
	w.add_u32(a + ".block_count", L);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".attention.head_count", NH);
	w.add_u32(a + ".attention.head_count_kv", NKV);
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".rope.dimension_count", (arch == SynthArch::DenseQwen3) ? HD : (HD / 2u));
	w.add_u32(a + ".context_length", 128u);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(a + ".rope.freq_base", 10000.0f);

	const uint32_t conv_k = 4u, ssm_kh = 2u, ssm_vh = 2u, ssm_kd = HD, ssm_vd = HD;
	const uint32_t ssm_in = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv = 2u * ssm_kh * ssm_kd + ssm_in;
	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;

	if (arch == SynthArch::MoeQwen35) {
		w.add_u32(a + ".expert_count", NE);
		w.add_u32(a + ".expert_used_count", TOPK);
		w.add_u32(a + ".expert_feed_forward_length", DFF_E);
		w.add_u32(a + ".expert_shared_feed_forward_length", DFF_S);
	} else {
		w.add_u32(a + ".feed_forward_length", FF);
	}
	if (arch != SynthArch::DenseQwen3) {
		w.add_u32(a + ".full_attention_interval", 2u);
		w.add_u32(a + ".ssm.conv_kernel", conv_k);
		w.add_u32(a + ".ssm.state_size", ssm_kd);
		w.add_u32(a + ".ssm.group_count", ssm_kh);
		w.add_u32(a + ".ssm.time_step_rank", ssm_vh);
		w.add_u32(a + ".ssm.inner_size", ssm_in);
	}

	w.add_f32_tensor("token_embd.weight", {D, V}, rand_vec(rng, static_cast<size_t>(V) * D, 0.25f));
	w.add_f32_tensor("output_norm.weight", {D}, norm_vec(rng, D));
	w.add_f32_tensor("output.weight", {D, V}, rand_vec(rng, static_cast<size_t>(V) * D, s * 2.0f));

	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, norm_vec(rng, D));
		w.add_f32_tensor(p + ((arch == SynthArch::DenseQwen3) ? "ffn_norm.weight" : "post_attention_norm.weight"),
				 {D}, norm_vec(rng, D));
		const bool is_lin = (arch != SynthArch::DenseQwen3) && (l == 0u);
		if (is_lin) {
			w.add_f32_tensor(p + "attn_qkv.weight", {D, ssm_qkv}, rand_vec(rng, D * ssm_qkv, s));
			w.add_f32_tensor(p + "attn_gate.weight", {D, ssm_in}, rand_vec(rng, D * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, ssm_vh}, rand_vec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, ssm_vh}, rand_vec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {ssm_vh}, rand_vec(rng, ssm_vh, 0.2f));
			w.add_f32_tensor(p + "ssm_a", {ssm_vh}, std::vector<float>(ssm_vh, -0.45f));
			w.add_f32_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, rand_vec(rng, conv_k * ssm_qkv, 0.25f));
			w.add_f32_tensor(p + "ssm_norm.weight", {ssm_vd}, norm_vec(rng, ssm_vd));
			w.add_f32_tensor(p + "ssm_out.weight", {ssm_in, D}, rand_vec(rng, ssm_in * D, s * 2.0f));
		} else {
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, norm_vec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, norm_vec(rng, HD));
			const uint32_t q_out = (arch == SynthArch::DenseQwen3) ? (NH * HD) : (2u * NH * HD);
			w.add_f32_tensor(p + "attn_q.weight", {D, q_out}, rand_vec(rng, D * q_out, s));
			w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rand_vec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rand_vec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rand_vec(rng, NH * HD * D, s * 2.0f));
		}
		if (arch == SynthArch::MoeQwen35) {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rand_vec(rng, D * NE, 0.25f));
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rand_vec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rand_vec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rand_vec(rng, DFF_E * D * NE, s * 2.0f));
			w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rand_vec(rng, D, 0.2f));
			w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rand_vec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rand_vec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rand_vec(rng, DFF_S * D, s * 2.0f));
		} else {
			w.add_f32_tensor(p + "ffn_gate.weight", {D, FF}, rand_vec(rng, D * FF, s));
			w.add_f32_tensor(p + "ffn_up.weight", {D, FF}, rand_vec(rng, D * FF, s));
			w.add_f32_tensor(p + "ffn_down.weight", {FF, D}, rand_vec(rng, FF * D, s * 2.0f));
		}
	}
	return w.write(path);
}

/* Build a GGUF whose output.weight row `r` directly encodes desired logit `desired[r]`. */
bool write_exact_logit_gguf(const std::string &path,
			    const std::vector<float> &desired_logits)
{
	const uint32_t V = static_cast<uint32_t>(desired_logits.size());
	const uint32_t D = 16u;
	MiniGgufWriter w;
	w.add_str("general.architecture", "qwen3");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
	w.add_u32("qwen3.block_count", 1u);
	w.add_u32("qwen3.embedding_length", D);
	w.add_u32("qwen3.feed_forward_length", 32u);
	w.add_u32("qwen3.attention.head_count", 2u);
	w.add_u32("qwen3.attention.head_count_kv", 1u);
	w.add_u32("qwen3.attention.key_length", 8u);
	w.add_u32("qwen3.rope.dimension_count", 8u);
	w.add_u32("qwen3.context_length", 16u);
	w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("qwen3.rope.freq_base", 10000.0f);

	std::vector<float> emb(static_cast<size_t>(V) * D, 0.0f);
	for (uint32_t t = 0u; t < V; t++)
		emb[static_cast<size_t>(t) * D] = 1.0f;
	w.add_f32_tensor("token_embd.weight", {D, V}, emb);
	w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));

	/* rmsnorm({1, 0, ...}) puts inv = 1/sqrt(1/D + 1e-6) at index 0, 0 elsewhere. */
	const float norm0 = 1.0f / std::sqrt(1.0f / static_cast<float>(D) + 1e-6f);
	std::vector<float> out_w(static_cast<size_t>(V) * D, 0.0f);
	for (uint32_t r = 0u; r < V; r++) {
		const float d = desired_logits[r];
		out_w[static_cast<size_t>(r) * D] = std::isfinite(d) ? (d / norm0) : d;
	}
	w.add_f32_tensor("output.weight", {D, V}, out_w);

	w.add_f32_tensor("blk.0.attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
	w.add_f32_tensor("blk.0.ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
	w.add_f32_tensor("blk.0.attn_q_norm.weight", {8u}, std::vector<float>(8u, 1.0f));
	w.add_f32_tensor("blk.0.attn_k_norm.weight", {8u}, std::vector<float>(8u, 1.0f));
	w.add_f32_tensor("blk.0.attn_q.weight", {D, D}, std::vector<float>(D * D, 0.0f));
	w.add_f32_tensor("blk.0.attn_k.weight", {D, 8u}, std::vector<float>(D * 8u, 0.0f));
	w.add_f32_tensor("blk.0.attn_v.weight", {D, 8u}, std::vector<float>(D * 8u, 0.0f));
	w.add_f32_tensor("blk.0.attn_output.weight", {D, D}, std::vector<float>(D * D, 0.0f));
	w.add_f32_tensor("blk.0.ffn_gate.weight", {D, 32u}, std::vector<float>(D * 32u, 0.0f));
	w.add_f32_tensor("blk.0.ffn_up.weight", {D, 32u}, std::vector<float>(D * 32u, 0.0f));
	w.add_f32_tensor("blk.0.ffn_down.weight", {32u, D}, std::vector<float>(32u * D, 0.0f));
	return w.write(path);
}

void verify_sampling_cases_on_vocab(uint32_t V, uint32_t seed)
{
	TempFile tf("sample_v" + std::to_string(V));
	CHECK(write_synth_model(tf.path, SynthArch::DenseQwen3, V, seed), "write_synth_model failed");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      "open_model_store: " + err);

	auto be = create_metal_backend(nullptr);
	CHECK(be != nullptr, "create_metal_backend failed");
	CHECK(be->supports_gpu_sample(), "MetalBackend::supports_gpu_sample() must be true");
	CHECK(be->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load_model failed");
	CHECK(be->alloc_state_slots(16u, 4u) == 0, "alloc_state_slots failed");

	/* Negative contract validation */
	{
		int32_t tok = 0;
		const GpuSampleSpec bad_topk0{1.0f, 0u, 1.0f, 0.5f};
		const GpuSampleSpec bad_topk65{1.0f, 65u, 1.0f, 0.5f};
		const GpuSampleSpec bad_temp{1e-5f, 5u, 1.0f, 0.5f};
		const int32_t prompt[1] = {0};
		CHECK(be->embed_tokens(prompt, 1u) == 0, "embed_tokens failed");
		CHECK(be->sync() == 0, "sync failed");
		CHECK(be->final_norm_and_sample(1u, true, &bad_topk0, &tok) == -ENOTSUP,
		      "top_k=0 stochastic must return -ENOTSUP");
		CHECK(be->final_norm_and_sample(1u, true, &bad_topk65, &tok) == -ENOTSUP,
		      "top_k=65 stochastic must return -ENOTSUP");
		CHECK(be->final_norm_and_sample(1u, true, &bad_temp, &tok) == -ENOTSUP,
		      "temperature < 1e-4 must return -ENOTSUP");
		CHECK(be->final_norm_and_sample(1u, true, nullptr, &tok) == -EINVAL,
		      "null specs must return -EINVAL");
		const GpuSampleSpec ok_spec{0.0f, 0u, 1.0f, 0.0f};
		CHECK(be->final_norm_and_sample(1u, true, &ok_spec, nullptr) == -EINVAL,
		      "null tokens_out must return -EINVAL");
	}

	/* Run 4 tokens into hidden_buf_ and verify logits vs final_norm_and_sample */
	const int32_t batch_toks[4] = {0, 1, static_cast<int32_t>(V / 3u), static_cast<int32_t>(V - 1u)};
	CHECK(be->embed_tokens(batch_toks, 4u) == 0, "embed_tokens(4) failed");
	CHECK(be->sync() == 0, "sync failed");
	std::vector<float> logits(static_cast<size_t>(4u) * V);
	CHECK(be->final_norm_and_lm_head(4u, false, logits.data()) == 0, "final_norm_and_lm_head(4) failed");

	/* Greedy parity (0.0, -1.0, NaN) */
	const float greedy_temps[] = {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN()};
	for (float gt : greedy_temps) {
		const GpuSampleSpec specs[4] = {
			{gt, 0u, 1.0f, 0.0f},
			{gt, 10u, 0.5f, 0.9f},
			{gt, 64u, 0.95f, 0.1f},
			{gt, 1u, 1.0f, 0.5f},
		};
		int32_t gpu_toks[4]{-1, -1, -1, -1};
		CHECK(be->final_norm_and_sample(4u, false, specs, gpu_toks) == 0, "greedy batched sample failed");
		for (uint32_t r = 0u; r < 4u; r++) {
			const int32_t ref = gpu_sample_reference(logits.data() + static_cast<size_t>(r) * V, V, specs[r]);
			CHECK(gpu_toks[r] == ref, "greedy mismatch at row " + std::to_string(r));
		}
	}

	/* Stochastic parity across top_k in {1, 5, 40, 64}, top_p in {0.5, 0.95, 1.0} */
	const uint32_t ks[]  = {1u, 5u, 40u, 64u};
	const float    ps[]  = {0.5f, 0.95f, 1.0f};
	const float    us[]  = {0.0f, 0.01f, 0.25f, 0.5f, 0.77f, 0.999f};
	for (uint32_t k : ks) {
		for (float p : ps) {
			for (float u : us) {
				const GpuSampleSpec specs[4] = {
					{0.7f, k, p, u},
					{1.0f, k, p, u},
					{0.35f, k, p, u},
					{0.0f, 0u, 1.0f, 0.0f}, /* mixed greedy + stochastic */
				};
				int32_t gpu_toks[4]{-1, -1, -1, -1};
				CHECK(be->final_norm_and_sample(4u, false, specs, gpu_toks) == 0,
				      "stochastic batched sample failed");
				for (uint32_t r = 0u; r < 4u; r++) {
					const float *row = logits.data() + static_cast<size_t>(r) * V;
					const int32_t ref = gpu_sample_reference(row, V, specs[r]);
					CHECK(gpu_toks[r] == ref,
					      "stochastic mismatch V=" + std::to_string(V) +
					      " k=" + std::to_string(k) + " p=" + std::to_string(p) +
					      " u=" + std::to_string(u) + " gpu=" + std::to_string(gpu_toks[r]) +
					      " ref=" + std::to_string(ref));
					EngineOptions eo;
					eo.temperature = specs[r].temperature;
					eo.top_k       = specs[r].top_k;
					eo.top_p       = specs[r].top_p;
					const int32_t su = sample_token_u(row, V, eo, specs[r].u);
					CHECK(gpu_toks[r] == su,
					      "sample_token_u mismatch V=" + std::to_string(V) +
					      " k=" + std::to_string(k) + " p=" + std::to_string(p) +
					      " u=" + std::to_string(u));
				}
			}
		}
	}

	/* Single-row last_token_only = true */
	{
		const GpuSampleSpec sp{0.8f, 40u, 0.95f, 0.42f};
		int32_t tok = -1;
		CHECK(be->final_norm_and_sample(4u, true, &sp, &tok) == 0, "last_token_only sample failed");
		const int32_t ref = gpu_sample_reference(logits.data() + 3u * static_cast<size_t>(V), V, sp);
		CHECK(tok == ref, "last_token_only mismatch");
	}
}

void test_exact_ties_nan_inf_edge_cases()
{
	const float kNaN = std::numeric_limits<float>::quiet_NaN();
	const float kInf = std::numeric_limits<float>::infinity();
	const float kNInf = -std::numeric_limits<float>::infinity();

	auto run_case = [&](const std::string &label,
			    const std::vector<float> &desired,
			    const std::vector<GpuSampleSpec> &specs) {
		TempFile tf("edge_" + label);
		CHECK(write_exact_logit_gguf(tf.path, desired), "write_exact_logit_gguf failed");
		std::unique_ptr<ModelStore> store;
		ModelConfig cfg;
		std::string err;
		CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
		      "open_model_store: " + err);
		auto be = create_metal_backend(nullptr);
		CHECK(be != nullptr, "create_metal_backend failed");
		CHECK(be->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load_model failed");
		CHECK(be->alloc_state(8u) == 0, "alloc_state failed");

		const int32_t tok0 = 0;
		CHECK(be->embed_tokens(&tok0, 1u) == 0, "embed_tokens failed");
		CHECK(be->sync() == 0, "sync failed");
		std::vector<float> actual_logits(desired.size(), 0.0f);
		CHECK(be->final_norm_and_lm_head(1u, true, actual_logits.data()) == 0, "lm_head failed");

		for (const auto &sp : specs) {
			int32_t got = -1;
			CHECK(be->final_norm_and_sample(1u, true, &sp, &got) == 0, label + " sample failed");
			const int32_t ref = gpu_sample_reference(actual_logits.data(),
								 static_cast<uint32_t>(actual_logits.size()),
								 sp);
			CHECK(got == ref,
			      label + ": got=" + std::to_string(got) + " ref=" + std::to_string(ref));
		}
	};

	/* 1. Large vocab exact ties across distant blocks + leading NaNs */
	{
		const uint32_t V = 16384u;
		std::vector<float> l(V, -5.0f);
		l[0]     = kNaN;
		l[17]    = kNaN;
		l[1234]  = 3.5f; /* block 4 */
		l[9999]  = 3.5f; /* block 39 */
		l[16383] = 3.5f; /* block 63 */
		run_case("ties_nan_large", l, {
			{0.0f, 0u, 1.0f, 0.0f},
			{1.0f, 5u, 1.0f, 0.01f},
			{1.0f, 5u, 1.0f, 0.50f},
			{1.0f, 5u, 1.0f, 0.90f},
		});
	}

	/* 2. All NaN -> fallback 0 */
	{
		std::vector<float> l(256u, kNaN);
		run_case("all_nan", l, {
			{0.0f, 0u, 1.0f, 0.0f},
			{1.0f, 5u, 0.9f, 0.5f},
		});
	}

	/* 3. All -inf + NaN -> lowest -inf index */
	{
		std::vector<float> l(300u, kNaN);
		l[77]  = kNInf;
		l[205] = kNInf;
		run_case("ninf_nan", l, {
			{0.0f, 0u, 1.0f, 0.0f},
			{1.0f, 8u, 1.0f, 0.5f},
		});
	}

	/* 4. +inf ties with stochastic + greedy */
	{
		std::vector<float> l(1024u, 1.0f);
		l[0]   = kNaN;
		l[33]  = kInf;
		l[700] = kInf;
		run_case("pos_inf_ties", l, {
			{0.0f, 0u, 1.0f, 0.0f},
			{1.0f, 5u, 1.0f, 0.1f},
			{1.0f, 5u, 1.0f, 0.7f},
		});
	}
}

void test_direct_single_cb_and_sync_telemetry()
{
	TempFile tf("direct_cb");
	const uint32_t V = 64u;
	CHECK(write_synth_model(tf.path, SynthArch::DenseQwen3, V, 777u), "write_synth_model failed");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      "open_model_store: " + err);

	auto be = create_metal_backend(nullptr);
	CHECK(be != nullptr, "create_metal_backend failed");
	CHECK(be->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "load_model failed");
	CHECK(be->alloc_state_slots(32u, 4u) == 0, "alloc_state_slots failed");

	PerfProfiler prof(/*profile_ops=*/false);
	be->set_perf_profiler(&prof);

	/* Contract validation on run_decode_step_batched */
	{
		const int32_t toks[2] = {2, 3};
		const BatchItem items[2] = {{0u, 0u}, {1u, 0u}};
		const GpuSampleSpec specs[2] = {{0.0f, 0u, 1.0f, 0.0f}, {0.0f, 0u, 1.0f, 0.0f}};
		int32_t out_toks[2]{};
		std::vector<float> out_logits(2u * V);
		CHECK(be->run_decode_step_batched(toks, items, 2u, specs, out_toks, out_logits.data()) == -EINVAL,
		      "both tokens_out and logits_out must return -EINVAL");
		CHECK(be->run_decode_step_batched(toks, items, 2u, nullptr, nullptr, nullptr) == -EINVAL,
		      "neither tokens_out nor logits_out must return -EINVAL");
		CHECK(be->run_decode_step_batched(toks, items, 2u, specs, nullptr, out_logits.data()) == -EINVAL,
		      "sample_specs with logits_out must return -EINVAL");
		const BatchItem dup[2] = {{0u, 0u}, {0u, 1u}};
		CHECK(be->run_decode_step_batched(toks, dup, 2u, specs, out_toks, nullptr) == -EINVAL,
		      "duplicate slot_ids must return -EINVAL");
		const int32_t bad_tok[2] = {2, static_cast<int32_t>(V)};
		CHECK(be->run_decode_step_batched(bad_tok, items, 2u, specs, out_toks, nullptr) == -EINVAL,
		      "out-of-range token_id must return -EINVAL");
		const GpuSampleSpec bad_sp[2] = {{0.0f, 0u, 1.0f, 0.0f}, {0.5f, 0u, 1.0f, 0.2f}};
		CHECK(be->run_decode_step_batched(toks, items, 2u, bad_sp, out_toks, nullptr) == -ENOTSUP,
		      "unsupported sample_spec must return -ENOTSUP");
	}

	/* No-op sync() must NOT increment sync_calls */
	CHECK(be->sync() == 0, "empty sync() failed");
	{
		JsonValue j = prof.to_json();
		CHECK(j.find("metal")->find("sync_calls")->as_int() == 0,
		      "empty sync() must not increment sync_calls");
	}

	/* Direct single-CB decode with tokens_out == 1 CB, 0 logits_memcpy_bytes */
	const int32_t step_toks[2] = {4, 7};
	const BatchItem step_items[2] = {{0u, 0u}, {1u, 0u}};
	const GpuSampleSpec step_specs[2] = {{0.0f, 0u, 1.0f, 0.0f}, {0.8f, 16u, 0.95f, 0.37f}};
	int32_t fused_toks[2]{-1, -1};
	CHECK(be->run_decode_step_batched(step_toks, step_items, 2u, step_specs, fused_toks, nullptr) == 0,
	      "run_decode_step_batched(tokens_out) failed");
	CHECK(be->sync() == 0, "post-fused empty sync() failed");

	{
		JsonValue j = prof.to_json();
		const JsonValue *m = j.find("metal");
		CHECK(m->find("cb_commits")->as_int() == 1, "expected exactly 1 CB commit");
		CHECK(m->find("sync_calls")->as_int() == 1, "expected exactly 1 sync_call (empty sync skipped)");
		CHECK(m->find("logits_memcpy_bytes")->as_int() == 0, "expected 0 logits_memcpy_bytes");
	}

	/* Compare against separate primitives on slots 2 and 3 (logits_out mode) */
	std::vector<float> fused_logits(2u * V, 0.0f);
	const BatchItem items_b[2] = {{2u, 0u}, {3u, 0u}};
	CHECK(be->run_decode_step_batched(step_toks, items_b, 2u, nullptr, nullptr, fused_logits.data()) == 0,
	      "run_decode_step_batched(logits_out) failed");
	{
		JsonValue j = prof.to_json();
		const JsonValue *m = j.find("metal");
		CHECK(m->find("cb_commits")->as_int() == 2, "expected 2 CB commits total");
		CHECK(m->find("logits_memcpy_bytes")->as_int() == static_cast<int64_t>(2u * V * sizeof(float)),
		      "logits_out mode must record logits_memcpy_bytes");
	}

	for (uint32_t r = 0u; r < 2u; r++) {
		const int32_t ref = gpu_sample_reference(fused_logits.data() + static_cast<size_t>(r) * V,
							 V, step_specs[r]);
		CHECK(fused_toks[r] == ref, "fused GPU sample token mismatch vs logits");
	}
}

struct EngineRun {
	std::vector<std::vector<int32_t>> seqs;
	JsonValue                         prof_json;
};

void run_engine_b1(const std::string &model_path,
		   ExecMode mode,
		   float temperature,
		   uint32_t top_k,
		   float top_p,
		   uint32_t n_gen,
		   bool profile,
		   bool profile_ops,
		   EngineRun &out)
{
	EngineOptions opts;
	opts.mode               = mode;
	opts.model_path         = model_path;
	opts.context_len        = 64u;
	opts.max_tokens         = n_gen;
	opts.temperature        = temperature;
	opts.top_k              = top_k;
	opts.top_p              = top_p;
	opts.seed               = 12345u;
	opts.prefix_cache_slots = 0u;
	opts.profile            = profile;
	opts.profile_ops        = profile_ops;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);

	GenerateRequest req;
	req.prompt_ids = {2, 3, 4, 5, 6, 7};
	req.max_tokens = n_gen;
	req.seed       = 12345u;
	req.has_seed   = true;
	RunStats stats;
	CHECK(eng.generate(req, stats, nullptr, &err) == 0, "generate failed: " + err);
	out.seqs.push_back(stats.generated_ids);
	if (eng.perf_profiler() != nullptr)
		out.prof_json = eng.perf_profiler()->to_json();
	eng.shutdown();
}

void run_engine_b4(const std::string &model_path,
		   ExecMode mode,
		   float temperature,
		   uint32_t top_k,
		   float top_p,
		   uint32_t n_gen,
		   bool profile,
		   EngineRun &out)
{
	EngineOptions opts;
	opts.mode               = mode;
	opts.model_path         = model_path;
	opts.context_len        = 64u;
	opts.max_tokens         = n_gen;
	opts.max_batch_size     = 4u;
	opts.temperature        = temperature;
	opts.top_k              = top_k;
	opts.top_p              = top_p;
	opts.seed               = 12345u;
	opts.prefix_cache_slots = 0u;
	opts.profile            = profile;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init(B=4) failed: " + err);

	out.seqs.resize(4u);
	bool done_ok[4]{};
	for (uint32_t i = 0u; i < 4u; i++) {
		BatchSubmitItem item;
		item.req.prompt_ids = {
			static_cast<int32_t>(2u + i),
			static_cast<int32_t>(3u + i),
			static_cast<int32_t>(4u + i),
			static_cast<int32_t>(5u + i),
			static_cast<int32_t>(6u + i),
		};
		item.req.max_tokens  = n_gen;
		item.req.temperature = temperature;
		item.req.top_k       = static_cast<int32_t>(top_k);
		item.req.top_p       = top_p;
		item.req.seed        = 1000u + i;
		item.req.has_seed    = true;
		item.on_done = [&, i](int rc, const RunStats &st, const std::string &e) {
			if (rc == 0) {
				out.seqs[i] = st.generated_ids;
				done_ok[i] = true;
			} else {
				std::fprintf(stderr, "slot %u failed rc=%d: %s\n", i, rc, e.c_str());
			}
		};
		CHECK(eng.submit_batch_request(std::move(item)) == 0, "submit_batch_request failed");
	}
	while (eng.step_batch(&err)) {
	}
	CHECK(err.empty(), "step_batch error: " + err);
	for (uint32_t i = 0u; i < 4u; i++)
		CHECK(done_ok[i], "batch request did not finish cleanly");

	if (eng.perf_profiler() != nullptr)
		out.prof_json = eng.perf_profiler()->to_json();
	eng.shutdown();
}

void test_e2e_parity_and_telemetry(SynthArch arch, const std::string &label, uint32_t seed)
{
	TempFile tf("e2e_" + label);
	CHECK(write_synth_model(tf.path, arch, 64u, seed), "write_synth_model failed");
	const uint32_t n_gen = 6u;

	/* B=1 greedy */
	{
		EngineRun cpu, mtl;
		run_engine_b1(tf.path, ExecMode::SingleCpu, 0.0f, 40u, 0.95f, n_gen, false, false, cpu);
		run_engine_b1(tf.path, ExecMode::SingleMetal, 0.0f, 40u, 0.95f, n_gen, true, false, mtl);
		CHECK(cpu.seqs[0].size() == n_gen, label + " B=1 cpu gen len");
		CHECK(mtl.seqs[0] == cpu.seqs[0], label + " B=1 greedy Metal vs CPU parity");
		const JsonValue *m = mtl.prof_json.find("metal");
		CHECK(m != nullptr && m->find("active")->as_bool(), label + " metal.active");
		const int64_t cbs = m->find("cb_commits")->as_int();
		const int64_t lmb = m->find("logits_memcpy_bytes")->as_int();
		CHECK(cbs > 0 && cbs <= static_cast<int64_t>(2u + n_gen),
		      label + " B=1 cb_commits expected <= " + std::to_string(2u + n_gen) +
		      ", got " + std::to_string(cbs));
		CHECK(lmb == 0, label + " B=1 logits_memcpy_bytes expected 0, got " + std::to_string(lmb));
		std::printf("[INFO] %s B=1 greedy: cb_commits=%lld, logits_memcpy_bytes=%lld\n",
			    label.c_str(), static_cast<long long>(cbs), static_cast<long long>(lmb));
	}

	/* B=1 stochastic */
	{
		EngineRun cpu, mtl;
		run_engine_b1(tf.path, ExecMode::SingleCpu, 0.8f, 16u, 0.9f, n_gen, false, false, cpu);
		run_engine_b1(tf.path, ExecMode::SingleMetal, 0.8f, 16u, 0.9f, n_gen, true, false, mtl);
		CHECK(mtl.seqs[0] == cpu.seqs[0], label + " B=1 stochastic Metal vs CPU parity");
		const JsonValue *m = mtl.prof_json.find("metal");
		CHECK(m->find("cb_commits")->as_int() <= static_cast<int64_t>(2u + n_gen),
		      label + " B=1 stochastic cb_commits");
		CHECK(m->find("logits_memcpy_bytes")->as_int() == 0,
		      label + " B=1 stochastic logits_memcpy_bytes == 0");
	}

	/* B=4 greedy */
	{
		EngineRun cpu, mtl;
		run_engine_b4(tf.path, ExecMode::SingleCpu, 0.0f, 40u, 0.95f, n_gen, false, cpu);
		run_engine_b4(tf.path, ExecMode::SingleMetal, 0.0f, 40u, 0.95f, n_gen, true, mtl);
		for (uint32_t i = 0u; i < 4u; i++) {
			CHECK(cpu.seqs[i].size() == n_gen, label + " B=4 cpu gen len");
			CHECK(mtl.seqs[i] == cpu.seqs[i],
			      label + " B=4 greedy Metal vs CPU parity slot " + std::to_string(i));
		}
		const JsonValue *m = mtl.prof_json.find("metal");
		const int64_t cbs = m->find("cb_commits")->as_int();
		const int64_t lmb = m->find("logits_memcpy_bytes")->as_int();
		/* 4 prefills * 3 CBs + (n_gen - 1 + 3) batched decode CBs <= 4 * 4 + n_gen - 2 */
		const int64_t max_cbs = static_cast<int64_t>(4u * 4u + n_gen - 2u);
		CHECK(cbs > 0 && cbs <= max_cbs,
		      label + " B=4 cb_commits expected <= " + std::to_string(max_cbs) +
		      ", got " + std::to_string(cbs));
		CHECK(lmb == 0, label + " B=4 logits_memcpy_bytes expected 0, got " + std::to_string(lmb));
		std::printf("[INFO] %s B=4 greedy: cb_commits=%lld, logits_memcpy_bytes=%lld\n",
			    label.c_str(), static_cast<long long>(cbs), static_cast<long long>(lmb));
	}

	/* B=4 stochastic */
	{
		EngineRun cpu, mtl;
		run_engine_b4(tf.path, ExecMode::SingleCpu, 0.8f, 16u, 0.9f, n_gen, false, cpu);
		run_engine_b4(tf.path, ExecMode::SingleMetal, 0.8f, 16u, 0.9f, n_gen, true, mtl);
		for (uint32_t i = 0u; i < 4u; i++) {
			CHECK(mtl.seqs[i] == cpu.seqs[i],
			      label + " B=4 stochastic Metal vs CPU parity slot " + std::to_string(i));
		}
		const JsonValue *m = mtl.prof_json.find("metal");
		CHECK(m->find("logits_memcpy_bytes")->as_int() == 0,
		      label + " B=4 stochastic logits_memcpy_bytes == 0");
	}
}

void test_profile_ops_single_cb()
{
	TempFile tf("profile_ops");
	CHECK(write_synth_model(tf.path, SynthArch::DenseQwen3, 64u, 909u), "write_synth_model failed");
	const uint32_t n_gen = 6u;

	EngineRun plain, ops;
	run_engine_b1(tf.path, ExecMode::SingleMetal, 0.0f, 40u, 0.95f, n_gen, false, false, plain);
	run_engine_b1(tf.path, ExecMode::SingleMetal, 0.0f, 40u, 0.95f, n_gen, true, true, ops);
	CHECK(plain.seqs[0] == ops.seqs[0], "--profile-ops must preserve tokens on single-CB decode");

	const JsonValue *m = ops.prof_json.find("metal");
	CHECK(m != nullptr && m->find("active")->as_bool(), "metal.active");
	CHECK(m->find("cb_commits")->as_int() <= static_cast<int64_t>(2u + n_gen),
	      "--profile-ops single-CB cb_commits <= 2 + n_gen");
	CHECK(m->find("logits_memcpy_bytes")->as_int() == 0,
	      "--profile-ops GPU-sampled logits_memcpy_bytes == 0");

	if (m->find("op_timing_available")->as_bool()) {
		const JsonValue *dec = ops.prof_json.find("op_buckets_decode");
		CHECK(dec != nullptr, "op_buckets_decode missing");
		double total_dec = 0.0;
		for (const char *k : {"attn_qkv_proj_ms", "attn_core_ms", "attn_out_proj_ms",
				      "ffn_router_ms", "ffn_mlp_or_experts_ms", "layer_glue_ms"}) {
			const JsonValue *v = dec->find(k);
			if (v != nullptr)
				total_dec += v->as_double();
		}
		CHECK(total_dec > 0.0, "op_buckets_decode must be > 0.0 on single-CB decode");
		CHECK(dec->find("attn_qkv_proj_ms")->as_double() > 0.0,
		      "op_buckets_decode.attn_qkv_proj_ms must be > 0.0");
		CHECK(dec->find("ffn_mlp_or_experts_ms")->as_double() > 0.0,
		      "op_buckets_decode.ffn_mlp_or_experts_ms must be > 0.0");
		std::printf("[INFO] single-CB --profile-ops decode buckets: %.3f ms\n", total_dec);
	} else {
		std::printf("[INFO] op timing unavailable on this device\n");
	}
}

} /* namespace */

int main()
{
	verify_sampling_cases_on_vocab(48u, 1001u);
	verify_sampling_cases_on_vocab(16384u, 2002u);
	test_exact_ties_nan_inf_edge_cases();
	test_direct_single_cb_and_sync_telemetry();
	test_e2e_parity_and_telemetry(SynthArch::DenseQwen3, "dense_qwen3", 3003u);
	test_e2e_parity_and_telemetry(SynthArch::HybridQwen35, "hybrid_qwen35", 4004u);
	test_e2e_parity_and_telemetry(SynthArch::MoeQwen35, "moe_qwen35", 5005u);
	test_profile_ops_single_cb();

	if (g_fails != 0) {
		std::fprintf(stderr, "[FAIL] test_engine_ring1_metal: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_ring1_metal\n");
	return 0;
}
