/*
 * Cinder Stage 2b.3b: tests/test_engine_batch.cpp
 *
 * Offline multi-slot & continuous-batching parity tests across:
 *   - qwen3     (pure GQA FullAttention + RoPE)
 *   - qwen35    (hybrid Gated DeltaNet + gated FullAttention)
 *   - qwen35moe (hybrid GDN + FullAttention + routed top-K & shared MoE)
 *   - qwen4exp  (4-stream mHC + QSA sparse indexer + PLE + GDN + MoE)
 *   - Multi-slot StateSnapshot isolation & slot bounds validation
 */
#include "backend.h"
#include "gguf.h"
#include "model_config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg) do {                                             \
	if (!(cond)) {                                                    \
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                \
			     __FILE__, __LINE__, (msg));                  \
		g_fails++;                                                \
		return;                                                   \
	}                                                                 \
} while (0)

class MiniGgufWriter {
public:
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv e{k, 4u, {}, {}};
		e.raw.resize(4u);
		std::memcpy(e.raw.data(), &v, 4u);
		kvs_.push_back(std::move(e));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv e{k, 6u, {}, {}};
		e.raw.resize(4u);
		std::memcpy(e.raw.data(), &v, 4u);
		kvs_.push_back(std::move(e));
	}
	void add_str(const std::string &k, const std::string &s)
	{
		Kv e{k, 8u, {}, {}};
		append_u64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void add_u32_arr(const std::string &k, const std::vector<uint32_t> &v)
	{
		Kv e{k, 9u, {}, {}};
		append_u32(e.raw, 4u);
		append_u64(e.raw, v.size());
		for (uint32_t x : v)
			append_u32(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void add_u64_arr(const std::string &k, const std::vector<uint64_t> &v)
	{
		Kv e{k, 9u, {}, {}};
		append_u32(e.raw, 10u);
		append_u64(e.raw, v.size());
		for (uint64_t x : v)
			append_u64(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		Kv e{k, 9u, {}, {}};
		append_u32(e.raw, 8u);
		append_u64(e.raw, v.size());
		for (const auto &s : v) {
			append_u64(e.raw, s.size());
			e.raw.insert(e.raw.end(), s.begin(), s.end());
		}
		kvs_.push_back(std::move(e));
	}
	void add_f32_tensor(const std::string &name,
			    const std::vector<uint64_t> &dims,
			    const std::vector<float> &vals)
	{
		T t{name, dims, 0u, std::vector<uint8_t>(vals.size() * 4u)};
		std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
		tensors_.push_back(std::move(t));
	}

	bool write(const std::string &path) const
	{
		std::vector<uint8_t> hdr;
		hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
		append_u32(hdr, 3u);
		append_u64(hdr, tensors_.size());
		append_u64(hdr, kvs_.size());
		for (const auto &kv : kvs_) {
			append_u64(hdr, kv.key.size());
			hdr.insert(hdr.end(), kv.key.begin(), kv.key.end());
			append_u32(hdr, kv.vtype);
			hdr.insert(hdr.end(), kv.raw.begin(), kv.raw.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			append_u64(hdr, t.name.size());
			hdr.insert(hdr.end(), t.name.begin(), t.name.end());
			append_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				append_u64(hdr, d);
			append_u32(hdr, t.ggml_type);
			append_u64(hdr, off);
			off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
		}
		while ((hdr.size() & 31u) != 0u)
			hdr.push_back(0u);

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
			size_t pad = ((t.bytes.size() + 31u) & ~size_t(31u)) - t.bytes.size();
			if (pad > 0u) {
				uint8_t z[32]{};
				f.write(reinterpret_cast<const char *>(z), static_cast<std::streamsize>(pad));
			}
		}
		return f.good();
	}

private:
	struct Kv {
		std::string          key;
		uint32_t             vtype;
		std::vector<uint8_t> raw;
		std::vector<uint8_t> pad;
	};
	struct T {
		std::string           name;
		std::vector<uint64_t> dims;
		uint32_t              ggml_type;
		std::vector<uint8_t>  bytes;
	};
	static void append_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		size_t p = b.size();
		b.resize(p + 4u);
		std::memcpy(b.data() + p, &v, 4u);
	}
	static void append_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		size_t p = b.size();
		b.resize(p + 8u);
		std::memcpy(b.data() + p, &v, 8u);
	}
	std::vector<Kv> kvs_;
	std::vector<T>  tensors_;
};

std::vector<float> rvec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

std::vector<float> nvec(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.85f, 1.15f);
	std::vector<float> v(n);
	for (float &x : v)
		x = dist(rng);
	return v;
}

std::vector<std::string> make_vocab(uint32_t V)
{
	std::vector<std::string> v(V);
	for (uint32_t i = 0; i < V; i++)
		v[i] = "t" + std::to_string(i);
	return v;
}

std::string write_tiny_model(ArchKind arch, uint32_t seed)
{
	const uint32_t V = 48u, D = 64u, FF = 64u, NH = 4u, NKV = 2u, HD = 16u;
	const uint32_t R = 16u;
	std::mt19937 rng(seed);
	MiniGgufWriter w;
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	std::string a = (arch == ArchKind::Qwen3)     ? "qwen3" :
			(arch == ArchKind::Qwen35)    ? "qwen35" :
			(arch == ArchKind::Qwen35Moe) ? "qwen35moe" : "qwen4exp";
	w.add_str("general.architecture", a);
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	const uint32_t n_layers = 2u; /* layer 0 linear (for hybrid), layer 1 full */
	w.add_u32(a + ".block_count", n_layers);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".attention.head_count", NH);
	w.add_u32(a + ".attention.head_count_kv", NKV);
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".rope.dimension_count", (arch == ArchKind::Qwen3) ? R : 8u);
	w.add_u32(a + ".context_length", 128u);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(a + ".rope.freq_base", 10000.0f);

	const uint32_t conv_k = 4u, ssm_kh = 2u, ssm_vh = 2u, ssm_kd = 16u, ssm_vd = 16u;
	const uint32_t ssm_in = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv = 2u * ssm_kh * ssm_kd + ssm_in;
	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;

	const uint32_t hc_mult = 2u, hc_lr = 16u, hc_dim = D * hc_mult;
	const uint32_t idx_nh = 2u, idx_hd = 16u, idx_topk = 2u, idx_kpool = 2u;
	const uint32_t ple_ng = 3u, ple_hpg = 2u, ple_nh = 4u, ple_hd = 16u, ple_in = ple_nh * ple_hd;
	const uint32_t ple_ck = 4u, ple_rows = 128u;

	if (arch == ArchKind::Qwen3 || arch == ArchKind::Qwen35) {
		w.add_u32(a + ".feed_forward_length", FF);
	} else {
		w.add_u32(a + ".expert_count", NE);
		w.add_u32(a + ".expert_used_count", TOPK);
		w.add_u32(a + ".expert_feed_forward_length", DFF_E);
		w.add_u32(a + ".expert_shared_feed_forward_length", DFF_S);
	}

	if (arch != ArchKind::Qwen3) {
		w.add_u32(a + ".full_attention_interval", 2u);
		w.add_u32(a + ".ssm.conv_kernel", conv_k);
		w.add_u32(a + ".ssm.state_size", ssm_kd);
		w.add_u32(a + ".ssm.group_count", ssm_kh);
		w.add_u32(a + ".ssm.time_step_rank", ssm_vh);
		w.add_u32(a + ".ssm.inner_size", ssm_in);
	}

	if (arch == ArchKind::Qwen4Exp) {
		w.add_u32(a + ".hyper_connection.count", hc_mult);
		w.add_u32(a + ".hyper_connection.low_rank", hc_lr);
		w.add_u32(a + ".attention.indexer.head_count", idx_nh);
		w.add_u32(a + ".attention.indexer.key_length", idx_hd);
		w.add_u32(a + ".attention.indexer.top_k", idx_topk);
		w.add_u32_arr(a + ".attention.compress_ratios", {0u, idx_kpool});
		w.add_u32_arr(a + ".ple.layers", {0u});
		w.add_u32(a + ".ple.ngram_size", ple_ng);
		w.add_u32(a + ".ple.heads_per_ngram", ple_hpg);
		w.add_u32(a + ".ple.conv_kernel", ple_ck);
		w.add_u32(a + ".ple.eos_token_id", 1u);
		w.add_u32(a + ".ple.image_token_id", 2u);
		w.add_u32(a + ".embedding_length_per_layer_input", ple_hd);
		w.add_u64_arr(a + ".ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
		w.add_u64_arr(a + ".ple.head_offsets", {0ull, 31ull, 61ull, 91ull});
		w.add_u64_arr(a + ".ple.head_vocab_sizes", {31ull, 29ull, 29ull, 31ull});
	}

	w.add_f32_tensor("token_embd.weight", {D, V}, rvec(rng, D * V, 0.25f));
	if (arch == ArchKind::Qwen4Exp) {
		const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
		w.add_f32_tensor("output_hc_norm.weight", {hc_dim}, nvec(rng, hc_dim));
		w.add_f32_tensor("output_hc_down.weight", {hc_dim, hc_lr}, rvec(rng, hc_dim * hc_lr, shc));
		w.add_f32_tensor("output_hc_up.weight", {hc_lr, hc_dim}, rvec(rng, hc_lr * hc_dim, 0.15f));
		w.add_f32_tensor("output.weight", {D, V}, rvec(rng, D * V, s * 2.0f));
		w.add_f32_tensor("per_layer_token_embd.weight", {ple_hd, ple_rows}, rvec(rng, ple_hd * ple_rows, 0.25f));
	} else {
		w.add_f32_tensor("output_norm.weight", {D}, nvec(rng, D));
		w.add_f32_tensor("output.weight", {D, V}, rvec(rng, D * V, s * 2.0f));
	}

	for (uint32_t l = 0; l < n_layers; l++) {
		std::string p = "blk." + std::to_string(l) + ".";
		if (arch == ArchKind::Qwen4Exp) {
			const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
			w.add_f32_tensor(p + "hc_attn_norm.weight", {hc_dim}, nvec(rng, hc_dim));
			w.add_f32_tensor(p + "hc_attn_down.weight", {hc_dim, hc_lr}, rvec(rng, hc_dim * hc_lr, shc));
			w.add_f32_tensor(p + "hc_attn_up.weight", {hc_lr, hc_dim}, rvec(rng, hc_lr * hc_dim, 0.15f));
			w.add_f32_tensor(p + "hc_attn_inject.weight", {hc_dim, hc_mult}, rvec(rng, hc_dim * hc_mult, shc));
			w.add_f32_tensor(p + "hc_ffn_norm.weight", {hc_dim}, nvec(rng, hc_dim));
			w.add_f32_tensor(p + "hc_ffn_down.weight", {hc_dim, hc_lr}, rvec(rng, hc_dim * hc_lr, shc));
			w.add_f32_tensor(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, rvec(rng, hc_lr * hc_dim, 0.15f));
			w.add_f32_tensor(p + "hc_ffn_inject.weight", {hc_dim, hc_mult}, rvec(rng, hc_dim * hc_mult, shc));
			if (l == 0u) {
				w.add_f32_tensor(p + "ple_key.weight", {ple_in, hc_dim}, rvec(rng, ple_in * hc_dim, s));
				w.add_f32_tensor(p + "ple_value.weight", {ple_in, D}, rvec(rng, ple_in * D, s));
				w.add_f32_tensor(p + "ple_norm_key.weight", {hc_dim}, nvec(rng, hc_dim));
				w.add_f32_tensor(p + "ple_norm_query.weight", {hc_dim}, nvec(rng, hc_dim));
				w.add_f32_tensor(p + "ple_norm_conv.weight", {hc_dim}, nvec(rng, hc_dim));
				w.add_f32_tensor(p + "ple_conv1d.weight", {ple_ck, hc_dim}, rvec(rng, ple_ck * hc_dim, 0.25f));
			}
		} else {
			w.add_f32_tensor(p + "attn_norm.weight", {D}, nvec(rng, D));
			w.add_f32_tensor(p + ((arch == ArchKind::Qwen3) ? "ffn_norm.weight" : "post_attention_norm.weight"),
					 {D}, nvec(rng, D));
		}

		bool is_lin = (arch != ArchKind::Qwen3) && (l == 0u);
		if (is_lin) {
			w.add_f32_tensor(p + "attn_qkv.weight", {D, ssm_qkv}, rvec(rng, D * ssm_qkv, s));
			w.add_f32_tensor(p + "attn_gate.weight", {D, ssm_in}, rvec(rng, D * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, ssm_vh}, rvec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, ssm_vh}, rvec(rng, D * ssm_vh, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {ssm_vh}, rvec(rng, ssm_vh, 0.2f));
			w.add_f32_tensor(p + "ssm_a", {ssm_vh}, {-0.35f, -0.50f});
			w.add_f32_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, rvec(rng, conv_k * ssm_qkv, 0.25f));
			w.add_f32_tensor(p + "ssm_norm.weight", {ssm_vd}, nvec(rng, ssm_vd));
			w.add_f32_tensor(p + "ssm_out.weight", {ssm_in, D}, rvec(rng, ssm_in * D, s * 2.0f));
		} else {
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, nvec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, nvec(rng, HD));
			uint32_t q_out = (arch == ArchKind::Qwen3) ? (NH * HD) : (2u * NH * HD);
			w.add_f32_tensor(p + "attn_q.weight", {D, q_out}, rvec(rng, D * q_out, s));
			w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
			w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rvec(rng, NH * HD * D, s * 2.0f));
			if (arch == ArchKind::Qwen4Exp) {
				w.add_f32_tensor(p + "indexer.q_proj.weight", {D, idx_nh * idx_hd}, rvec(rng, D * idx_nh * idx_hd, s));
				w.add_f32_tensor(p + "indexer.k_proj.weight", {D, idx_hd}, rvec(rng, D * idx_hd, s));
				w.add_f32_tensor(p + "indexer.q_norm.weight", {idx_hd}, nvec(rng, idx_hd));
				w.add_f32_tensor(p + "indexer.k_norm.weight", {idx_hd}, nvec(rng, idx_hd));
			}
		}

		if (arch == ArchKind::Qwen3 || arch == ArchKind::Qwen35) {
			w.add_f32_tensor(p + "ffn_gate.weight", {D, FF}, rvec(rng, D * FF, s));
			w.add_f32_tensor(p + "ffn_up.weight", {D, FF}, rvec(rng, D * FF, s));
			w.add_f32_tensor(p + "ffn_down.weight", {FF, D}, rvec(rng, FF * D, s * 2.0f));
		} else {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rvec(rng, D * NE, 0.25f));
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rvec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rvec(rng, D * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rvec(rng, DFF_E * D * NE, s * 2.0f));
			w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rvec(rng, D, 0.2f));
			w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rvec(rng, D * DFF_S, s));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rvec(rng, DFF_S * D, s * 2.0f));
		}
	}

	std::string path = "/tmp/cinder_batch_test_" + a + "_" + std::to_string(getpid()) + ".gguf";
	if (!w.write(path))
		std::abort();
	return path;
}

int32_t argmax_row(const float *logits, uint32_t V)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < V; i++) {
		if (logits[i] > logits[best])
			best = i;
	}
	return static_cast<int32_t>(best);
}

/* Run single-slot reference sequence: prefill prompt, then greedy decode n_steps, returning final logits */
void run_single_ref(ComputeBackend &be,
		    const ModelConfig &cfg,
		    const std::vector<int32_t> &prompt,
		    uint32_t n_steps,
		    std::vector<int32_t> &gen_out,
		    std::vector<float> &last_logits)
{
	be.reset_state();
	const uint32_t V = cfg.vocab_size;
	last_logits.assign(V, 0.0f);
	gen_out.clear();

	CHECK(be.set_ple_tokens(prompt.data(), 0u, static_cast<uint32_t>(prompt.size())) == 0, "ref set_ple");
	CHECK(be.embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0, "ref embed");
	CHECK(be.run_layer_range(0u, cfg.n_layers, 0u, static_cast<uint32_t>(prompt.size())) == 0, "ref prefill");
	CHECK(be.final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true, last_logits.data()) == 0, "ref head");
	CHECK(be.sync() == 0, "ref sync");

	int32_t tok = argmax_row(last_logits.data(), V);
	gen_out.push_back(tok);
	uint32_t pos = static_cast<uint32_t>(prompt.size());
	for (uint32_t s = 1u; s < n_steps; s++) {
		CHECK(be.set_ple_tokens(&tok, pos, 1u) == 0, "ref dec ple");
		CHECK(be.embed_tokens(&tok, 1u) == 0, "ref dec embed");
		CHECK(be.run_layer_range(0u, cfg.n_layers, pos, 1u) == 0, "ref dec layers");
		CHECK(be.final_norm_and_lm_head(1u, true, last_logits.data()) == 0, "ref dec head");
		CHECK(be.sync() == 0, "ref dec sync");
		tok = argmax_row(last_logits.data(), V);
		gen_out.push_back(tok);
		pos++;
	}
}

void run_multislot_suite(const char *label,
			 ComputeBackend &ref_be,
			 ComputeBackend &batch_be,
			 const ModelConfig &cfg,
			 float tol)
{
	const uint32_t V = cfg.vocab_size;
	const std::vector<std::vector<int32_t>> prompts = {
		{3, 7, 11},
		{4, 9, 15, 22, 6},
		{8, 19},
		{5, 12, 17, 29},
		{10, 21, 33, 41}, /* re-admitted into slot 2 after eviction */
	};
	const uint32_t kSteps = 5u;

	/* 1. Compute single-slot references for all 5 prompts */
	std::vector<std::vector<int32_t>> ref_gen(5);
	std::vector<std::vector<float>>   ref_logits(5);
	for (size_t i = 0; i < 5u; i++)
		run_single_ref(ref_be, cfg, prompts[i], kSteps, ref_gen[i], ref_logits[i]);

	/* 2. Prefill slots 0..3 with prompts 0..3 via run_layer_range_slot */
	batch_be.reset_state();
	std::vector<int32_t>  cur_tok(4, 0);
	std::vector<uint32_t> cur_pos(4, 0);
	std::vector<std::vector<int32_t>> got_gen(5);
	std::vector<std::vector<float>>   got_logits(5, std::vector<float>(V, 0.0f));
	std::vector<size_t>   slot_req = {0u, 1u, 2u, 3u};

	auto prefill_slot = [&](uint32_t s, size_t req_i) {
		batch_be.reset_slot(s);
		const auto &pr = prompts[req_i];
		const uint32_t n = static_cast<uint32_t>(pr.size());
		std::vector<float> lg(V, 0.0f);
		CHECK(batch_be.set_ple_tokens_slot(s, pr.data(), 0u, n) == 0, "slot ple");
		CHECK(batch_be.embed_tokens(pr.data(), n) == 0, "slot embed");
		CHECK(batch_be.run_layer_range_slot(0u, cfg.n_layers, s, 0u, n) == 0, "slot prefill");
		CHECK(batch_be.final_norm_and_lm_head(n, true, lg.data()) == 0, "slot head");
		CHECK(batch_be.sync() == 0, "slot sync");
		cur_tok[s] = argmax_row(lg.data(), V);
		cur_pos[s] = n;
		got_gen[req_i].push_back(cur_tok[s]);
		got_logits[req_i] = lg;
	};

	for (uint32_t s = 0u; s < 4u; s++)
		prefill_slot(s, s);

	/* 3. Batched decode for 2 steps, then evict slot 2 and re-admit prompt 4, then finish */
	auto decode_active = [&](const std::vector<uint32_t> &active_slots) {
		const uint32_t B = static_cast<uint32_t>(active_slots.size());
		std::vector<int32_t>   toks(B);
		std::vector<BatchItem> items(B);
		for (uint32_t i = 0u; i < B; i++) {
			uint32_t s = active_slots[i];
			toks[i]  = cur_tok[s];
			items[i] = BatchItem{s, cur_pos[s]};
		}
		std::vector<float> logits(static_cast<size_t>(B) * V, 0.0f);
		CHECK(batch_be.set_ple_tokens_batched(items.data(), toks.data(), B) == 0, "batch ple");
		CHECK(batch_be.embed_tokens(toks.data(), B) == 0, "batch embed");
		CHECK(batch_be.run_layer_range_batched(0u, cfg.n_layers, items.data(), B) == 0, "batch layers");
		CHECK(batch_be.final_norm_and_lm_head(B, false, logits.data()) == 0, "batch head");
		CHECK(batch_be.sync() == 0, "batch sync");
		for (uint32_t i = 0u; i < B; i++) {
			uint32_t s = active_slots[i];
			size_t ri = slot_req[s];
			const float *row = logits.data() + static_cast<size_t>(i) * V;
			cur_tok[s] = argmax_row(row, V);
			cur_pos[s]++;
			got_gen[ri].push_back(cur_tok[s]);
			got_logits[ri].assign(row, row + V);
		}
	};

	/* Steps 1 & 2 on slots {0,1,2,3} */
	decode_active({0u, 1u, 2u, 3u});
	decode_active({0u, 1u, 2u, 3u});

	/* Finish slot 2 (steps 3 & 4) alongside {0,1,3} */
	decode_active({0u, 1u, 2u, 3u});
	decode_active({0u, 1u, 2u, 3u});

	/* Evict slot 2 and re-admit prompt 4; decode slot 2 alone + verify against ref 4 */
	slot_req[2] = 4u;
	prefill_slot(2u, 4u);
	for (uint32_t st = 1u; st < kSteps; st++)
		decode_active({2u});

	float worst = 0.0f;
	for (size_t i = 0; i < 5u; i++) {
		CHECK(got_gen[i] == ref_gen[i], "batched greedy tokens diverged from single-slot ref");
		for (uint32_t v = 0u; v < V; v++)
			worst = std::max(worst, std::fabs(got_logits[i][v] - ref_logits[i][v]));
	}
	CHECK(worst < tol, "batched logit error exceeded tolerance");
	std::printf("[PASS] %s (4-slot staggered + evict/readmit): max_err=%.3e\n", label, worst);
}

void test_arch_cpu(ArchKind arch, const char *name)
{
	std::string path = write_tiny_model(arch, 100u + static_cast<uint32_t>(arch));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(path, &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	auto ref = create_cpu_backend();
	auto bat = create_cpu_backend();
	CHECK(ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref->alloc_state(64u) == 0, "cpu ref init");
	CHECK(bat->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      bat->alloc_state_slots(64u, 4u) == 0 && bat->max_slots() == 4u, "cpu batch init");

	run_multislot_suite(name, *ref, *bat, cfg, 1e-5f);
	unlink(path.c_str());
}

void test_cpu_snapshot_isolation_and_bounds()
{
	std::string path = write_tiny_model(ArchKind::Qwen35, 999u);
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(path, &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	auto be = create_cpu_backend();
	CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "load");

	/* Bounds checks */
	CHECK(be->alloc_state_slots(64u, 0u) == -EINVAL, "0 slots must fail");
	CHECK(be->alloc_state_slots(64u, kMaxBatchSlots + 1u) == -EINVAL, ">max slots must fail");
	CHECK(be->alloc_state_slots(64u, 3u) == 0 && be->max_slots() == 3u, "3 slots alloc");

	std::vector<int32_t> p0 = {3, 7, 11};
	std::vector<int32_t> p1 = {5, 13, 19, 23};
	CHECK(be->embed_tokens(p0.data(), 3u) == 0, "embed p0");
	CHECK(be->run_layer_range_slot(0u, cfg.n_layers, 3u, 0u, 3u) == -EINVAL, "oob slot_id must fail");
	CHECK(be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "prefill slot 0");

	StateSnapshot snap0;
	CHECK(be->capture_state_snapshot_slot(0u, 3u, 0u, snap0) == 0 && !snap0.empty(), "capture slot 0");

	/* Prefill slot 1 */
	CHECK(be->embed_tokens(p1.data(), 4u) == 0 &&
	      be->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 4u) == 0, "prefill slot 1");

	/* Restore snap0 into slot 2; must NOT perturb slot 1 */
	CHECK(be->restore_state_snapshot_slot(2u, snap0) == 0, "restore into slot 2");

	/* Decode same next token on slot 0 and slot 2 + another token on slot 1 */
	int32_t next_toks[3] = {15, 21, 15};
	BatchItem items[3] = {{0u, 3u}, {1u, 4u}, {2u, 3u}};
	std::vector<float> lg(3u * cfg.vocab_size, 0.0f);
	CHECK(be->embed_tokens(next_toks, 3u) == 0 &&
	      be->run_layer_range_batched(0u, cfg.n_layers, items, 3u) == 0 &&
	      be->final_norm_and_lm_head(3u, false, lg.data()) == 0, "decode 0/1/2");

	float diff_02 = 0.0f;
	for (uint32_t v = 0u; v < cfg.vocab_size; v++)
		diff_02 = std::max(diff_02, std::fabs(lg[v] - lg[2u * cfg.vocab_size + v]));
	CHECK(diff_02 < 1e-6f, "slot 2 restored from slot 0 snapshot must match slot 0");

	/* Verify slot 1 matches clean single-slot ref for p1 + {21} */
	auto ref = create_cpu_backend();
	CHECK(ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
	      ref->alloc_state(64u) == 0, "ref init");
	std::vector<float> ref_lg(cfg.vocab_size, 0.0f);
	int32_t t1 = 21;
	CHECK(ref->embed_tokens(p1.data(), 4u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 0u, 4u) == 0 &&
	      ref->embed_tokens(&t1, 1u) == 0 &&
	      ref->run_layer_range(0u, cfg.n_layers, 4u, 1u) == 0 &&
	      ref->final_norm_and_lm_head(1u, true, ref_lg.data()) == 0, "ref p1");

	float diff_1 = 0.0f;
	for (uint32_t v = 0u; v < cfg.vocab_size; v++)
		diff_1 = std::max(diff_1, std::fabs(lg[cfg.vocab_size + v] - ref_lg[v]));
	CHECK(diff_1 < 1e-6f, "slot 1 must remain unperturbed by slot 2 restore");

	std::printf("[PASS] cpu_multislot_snapshot_isolation_and_bounds: diff_02=%.3e diff_1=%.3e\n",
		    diff_02, diff_1);
	unlink(path.c_str());
}

} /* namespace */

int main()
{
	test_arch_cpu(ArchKind::Qwen3,     "cpu qwen3");
	test_arch_cpu(ArchKind::Qwen35,    "cpu qwen35");
	test_arch_cpu(ArchKind::Qwen35Moe, "cpu qwen35moe");
	test_arch_cpu(ArchKind::Qwen4Exp,  "cpu qwen4exp");
	test_cpu_snapshot_isolation_and_bounds();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_batch: %d FAILURES\n", g_fails);
		return 1;
	}
	std::printf("test_engine_batch: ALL TESTS PASSED\n");
	return 0;
}
