/*
 * Cinder Scope Wave 3 (PR 3.1): tests/test_scope_steer.cpp
 *
 * Offline CPU & ASan test suite for:
 *   - X-Scope-Steer & X-Scope-Edit wire grammar parsers
 *   - Orthonormal removal basis, deterministic steer signatures, matched random controls
 *   - J-lens word-vector synthesis via Accelerate cblas_sgemv
 *   - ScopeStore concept catalog, word-vector storage & 409 collision, safe delete, lookup_cache
 *   - CpuRefBackend (2-stream mHC + PLE + MoE) & Inkling2CpuBackend steering + disable_lookup
 *   - DualGpuEngine dual-layer PrefixCache & paged KV CoW isolation
 *   - DualGpuEngine::extract_lm_head_row() and score_sequence() (including disable_lookup & cancel)
 */
#include "backend/common/backend.h"
#include "harness/inkling2_synth.h"
#include "base/json.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"
#include "scope/store/scope_lens.h"
#include "scope/store/scope_steer.h"
#include "scope/store/scope_store.h"
#include "core/scope_types.h"

#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                   \
	do {                                                                               \
		if (!(cond)) {                                                             \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,     \
				     std::string(msg).c_str());                            \
			g_fails++;                                                         \
			return;                                                            \
		}                                                                          \
	} while (0)

class ScopedTempDir {
public:
	explicit ScopedTempDir(const std::string &tag)
	{
		static std::atomic<uint64_t> seq{0u};
		path_ = fs::temp_directory_path() /
			("cinder_scope_steer_" + tag + "_" + std::to_string(::getpid()) + "_" +
			 std::to_string(seq.fetch_add(1u)));
		std::error_code ec;
		fs::remove_all(path_, ec);
		fs::create_directories(path_, ec);
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		fs::remove_all(path_, ec);
	}
	const fs::path &path() const { return path_; }

private:
	fs::path path_;
};

/* Minimal GGUF v3 writer for self-contained Llama & qwen4exp (mHC + PLE + MoE) fixtures. */
class MiniGgufWriter {
public:
	void str(const std::string &k, const std::string &v)
	{
		Kv e{k, 8u, {}};
		append_str(e.val, v);
		kvs_.push_back(std::move(e));
	}
	void u32(const std::string &k, uint32_t v)
	{
		Kv e{k, 4u, {}};
		append_pod(e.val, v);
		kvs_.push_back(std::move(e));
	}
	void f32(const std::string &k, float v)
	{
		Kv e{k, 6u, {}};
		append_pod(e.val, v);
		kvs_.push_back(std::move(e));
	}
	void u32_arr(const std::string &k, const std::vector<uint32_t> &arr)
	{
		Kv e{k, 9u, {}};
		append_pod(e.val, uint32_t(4u));
		append_pod(e.val, uint64_t(arr.size()));
		for (uint32_t v : arr)
			append_pod(e.val, v);
		kvs_.push_back(std::move(e));
	}
	void u64_arr(const std::string &k, const std::vector<uint64_t> &arr)
	{
		Kv e{k, 9u, {}};
		append_pod(e.val, uint32_t(10u));
		append_pod(e.val, uint64_t(arr.size()));
		for (uint64_t v : arr)
			append_pod(e.val, v);
		kvs_.push_back(std::move(e));
	}
	void str_arr(const std::string &k, const std::vector<std::string> &arr)
	{
		Kv e{k, 9u, {}};
		append_pod(e.val, uint32_t(8u));
		append_pod(e.val, uint64_t(arr.size()));
		for (const auto &s : arr)
			append_str(e.val, s);
		kvs_.push_back(std::move(e));
	}
	void f32_tensor(const std::string &name,
			std::vector<uint64_t> dims,
			const std::vector<float> &data)
	{
		Tensor t;
		t.name = name;
		t.dims = std::move(dims);
		t.data.resize(data.size() * sizeof(float));
		if (!data.empty())
			std::memcpy(t.data.data(), data.data(), t.data.size());
		tensors_.push_back(std::move(t));
	}
	bool write(const std::string &path) const
	{
		std::vector<uint8_t> buf;
		buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
		append_pod(buf, uint32_t(3u));
		append_pod(buf, uint64_t(tensors_.size()));
		append_pod(buf, uint64_t(kvs_.size()));
		for (const auto &kv : kvs_) {
			append_str(buf, kv.key);
			append_pod(buf, kv.type);
			buf.insert(buf.end(), kv.val.begin(), kv.val.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			append_str(buf, t.name);
			append_pod(buf, uint32_t(t.dims.size()));
			for (uint64_t d : t.dims)
				append_pod(buf, d);
			append_pod(buf, uint32_t(0u)); /* GGML_TYPE_F32 */
			append_pod(buf, off);
			off = align32(off + t.data.size());
		}
		pad32(buf);
		for (const auto &t : tensors_) {
			buf.insert(buf.end(), t.data.begin(), t.data.end());
			pad32(buf);
		}
		std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
		if (!ofs)
			return false;
		ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
		return ofs.good();
	}

private:
	struct Kv {
		std::string          key;
		uint32_t             type;
		std::vector<uint8_t> val;
	};
	struct Tensor {
		std::string           name;
		std::vector<uint64_t> dims;
		std::vector<uint8_t>  data;
	};
	std::vector<Kv>     kvs_;
	std::vector<Tensor> tensors_;

	template <typename T>
	static void append_pod(std::vector<uint8_t> &b, T v)
	{
		const auto *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + sizeof(T));
	}
	static void append_str(std::vector<uint8_t> &b, const std::string &s)
	{
		append_pod(b, uint64_t(s.size()));
		b.insert(b.end(), s.begin(), s.end());
	}
	static uint64_t align32(uint64_t x) { return (x + 31u) & ~uint64_t(31u); }
	static void     pad32(std::vector<uint8_t> &b)
	{
		while ((b.size() & 31u) != 0u)
			b.push_back(0u);
	}
};

std::vector<std::string> make_vocab(uint32_t v)
{
	std::vector<std::string> out;
	out.reserve(v);
	out.push_back("<unk>");
	out.push_back("</s>");
	for (uint32_t i = 2u; i < v; i++)
		out.push_back("tok_" + std::to_string(i));
	return out;
}

std::vector<float> rand_f32(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float>                    out(n);
	for (float &x : out)
		x = dist(rng);
	return out;
}

std::vector<float> norm_f32(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.8f, 1.2f);
	std::vector<float>                    out(n);
	for (float &x : out)
		x = dist(rng);
	return out;
}

std::string write_mini_llama_gguf(const std::string &path,
				  uint32_t seed,
				  std::vector<float> *out_lm_head = nullptr,
				  std::vector<float> *out_norm    = nullptr)
{
	const uint32_t L = 2u, D = 32u, NH = 4u, NKV = 2u, HD = 8u, DFF = 64u, V = 48u;
	std::mt19937   rng(seed);
	const float    s = 1.0f / std::sqrt(static_cast<float>(D));

	MiniGgufWriter w;
	w.str("general.architecture", "llama");
	w.str("tokenizer.ggml.model", "gpt2");
	w.str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.u32("tokenizer.ggml.eos_token_id", 1u);
	w.u32("llama.block_count", L);
	w.u32("llama.embedding_length", D);
	w.u32("llama.feed_forward_length", DFF);
	w.u32("llama.attention.head_count", NH);
	w.u32("llama.attention.head_count_kv", NKV);
	w.u32("llama.attention.key_length", HD);
	w.u32("llama.rope.dimension_count", HD);
	w.u32("llama.context_length", 128u);
	w.f32("llama.attention.layer_norm_rms_epsilon", 1e-6f);
	w.f32("llama.rope.freq_base", 10000.0f);

	auto emb   = rand_f32(rng, static_cast<size_t>(D) * V, 0.25f);
	auto onorm = norm_f32(rng, D);
	auto head  = rand_f32(rng, static_cast<size_t>(D) * V, s * 2.0f);
	if (out_lm_head)
		*out_lm_head = head;
	if (out_norm)
		*out_norm = onorm;

	w.f32_tensor("token_embd.weight", {D, V}, emb);
	w.f32_tensor("output_norm.weight", {D}, onorm);
	w.f32_tensor("output.weight", {D, V}, head);

	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.f32_tensor(p + "attn_norm.weight", {D}, norm_f32(rng, D));
		w.f32_tensor(p + "ffn_norm.weight", {D}, norm_f32(rng, D));
		w.f32_tensor(p + "attn_q.weight", {D, NH * HD}, rand_f32(rng, D * NH * HD, s));
		w.f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rand_f32(rng, D * NKV * HD, s));
		w.f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rand_f32(rng, D * NKV * HD, s));
		w.f32_tensor(p + "attn_output.weight", {NH * HD, D}, rand_f32(rng, NH * HD * D, s));
		w.f32_tensor(p + "ffn_gate.weight", {D, DFF}, rand_f32(rng, D * DFF, s));
		w.f32_tensor(p + "ffn_up.weight", {D, DFF}, rand_f32(rng, D * DFF, s));
		w.f32_tensor(p + "ffn_down.weight", {DFF, D}, rand_f32(rng, DFF * D, s));
	}
	return w.write(path) ? path : "";
}

std::string write_qwen4exp_ple_gguf(const std::string &path, uint32_t seed)
{
	const uint32_t NH = 4u, NKV = 2u, HD = 16u, D = NH * HD, V = 48u;
	const uint32_t conv_k = 4u, ssm_kh = 2u, ssm_vh = 2u, ssm_kd = HD, ssm_vd = HD;
	const uint32_t ssm_in = ssm_vh * ssm_vd, ssm_qkv = 2u * ssm_kh * ssm_kd + ssm_in;
	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;
	const uint32_t hc_mult = 2u, hc_lr = 16u, hc_dim = D * hc_mult;
	const uint32_t idx_nh = 2u, idx_hd = 16u, idx_topk = 2u, idx_kpool = 2u;
	const uint32_t ple_ng = 3u, ple_nh = 4u, ple_hd = 16u, ple_in = ple_nh * ple_hd;
	const uint32_t ple_ck = 4u, ple_rows = 128u;
	const float    s = 1.0f / std::sqrt(static_cast<float>(D));

	MiniGgufWriter    w;
	const std::string a = "qwen4exp";
	w.str("general.architecture", a);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str_arr("tokenizer.ggml.tokens", make_vocab(V));
	w.u32("tokenizer.ggml.eos_token_id", 1u);

	const uint32_t n_layers = 2u;
	w.u32(a + ".block_count", n_layers);
	w.u32(a + ".embedding_length", D);
	w.u32(a + ".attention.head_count", NH);
	w.u32(a + ".attention.head_count_kv", NKV);
	w.u32(a + ".attention.key_length", HD);
	w.u32(a + ".rope.dimension_count", HD / 2u);
	w.u32(a + ".context_length", 128u);
	w.f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.f32(a + ".rope.freq_base", 10000.0f);
	w.u32(a + ".expert_count", NE);
	w.u32(a + ".expert_used_count", TOPK);
	w.u32(a + ".expert_feed_forward_length", DFF_E);
	w.u32(a + ".expert_shared_feed_forward_length", DFF_S);
	w.u32(a + ".full_attention_interval", 2u);
	w.u32(a + ".ssm.conv_kernel", conv_k);
	w.u32(a + ".ssm.state_size", ssm_kd);
	w.u32(a + ".ssm.group_count", ssm_kh);
	w.u32(a + ".ssm.time_step_rank", ssm_vh);
	w.u32(a + ".ssm.inner_size", ssm_in);
	w.u32(a + ".hyper_connection.count", hc_mult);
	w.u32(a + ".hyper_connection.low_rank", hc_lr);
	w.u32(a + ".attention.indexer.head_count", idx_nh);
	w.u32(a + ".attention.indexer.key_length", idx_hd);
	w.u32(a + ".attention.indexer.top_k", idx_topk);
	w.u32_arr(a + ".attention.compress_ratios", {0u, idx_kpool});
	w.u32_arr(a + ".ple.layers", {0u});
	w.u32(a + ".ple.ngram_size", ple_ng);
	w.u32(a + ".ple.heads_per_ngram", 2u);
	w.u32(a + ".ple.conv_kernel", ple_ck);
	w.u32(a + ".ple.eos_token_id", 1u);
	w.u32(a + ".ple.image_token_id", 2u);
	w.u32(a + ".embedding_length_per_layer_input", ple_hd);
	w.u64_arr(a + ".ple.layer_multipliers", {23703573157769ull, 20109073645365ull, 8052911324071ull});
	w.u64_arr(a + ".ple.head_offsets", {0ull, 31ull, 61ull, 91ull});
	w.u64_arr(a + ".ple.head_vocab_sizes", {31ull, 29ull, 29ull, 31ull});

	std::mt19937 rng(seed);
	const float  shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
	w.f32_tensor("token_embd.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, 0.25f));
	w.f32_tensor("output_hc_norm.weight", {hc_dim}, norm_f32(rng, hc_dim));
	w.f32_tensor("output_hc_down.weight", {hc_dim, hc_lr}, rand_f32(rng, hc_dim * hc_lr, shc));
	w.f32_tensor("output_hc_up.weight", {hc_lr, hc_dim}, rand_f32(rng, hc_lr * hc_dim, 0.15f));
	w.f32_tensor("output.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, s * 2.0f));
	/* Strong PLE embeddings so disable_lookup produces an unambiguous logit delta. */
	w.f32_tensor("per_layer_token_embd.weight", {ple_hd, ple_rows},
		     rand_f32(rng, ple_hd * ple_rows, 0.65f));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.f32_tensor(p + "hc_attn_norm.weight", {hc_dim}, norm_f32(rng, hc_dim));
		w.f32_tensor(p + "hc_attn_down.weight", {hc_dim, hc_lr}, rand_f32(rng, hc_dim * hc_lr, shc));
		w.f32_tensor(p + "hc_attn_up.weight", {hc_lr, hc_dim}, rand_f32(rng, hc_lr * hc_dim, 0.15f));
		w.f32_tensor(p + "hc_attn_inject.weight", {hc_dim, hc_mult}, rand_f32(rng, hc_dim * hc_mult, shc));
		w.f32_tensor(p + "hc_ffn_norm.weight", {hc_dim}, norm_f32(rng, hc_dim));
		w.f32_tensor(p + "hc_ffn_down.weight", {hc_dim, hc_lr}, rand_f32(rng, hc_dim * hc_lr, shc));
		w.f32_tensor(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, rand_f32(rng, hc_lr * hc_dim, 0.15f));
		w.f32_tensor(p + "hc_ffn_inject.weight", {hc_dim, hc_mult}, rand_f32(rng, hc_dim * hc_mult, shc));
		if (l == 0u) {
			w.f32_tensor(p + "ple_key.weight", {ple_in, hc_dim}, rand_f32(rng, ple_in * hc_dim, s * 2.0f));
			w.f32_tensor(p + "ple_value.weight", {ple_in, D}, rand_f32(rng, ple_in * D, s * 2.0f));
			w.f32_tensor(p + "ple_norm_key.weight", {hc_dim}, norm_f32(rng, hc_dim));
			w.f32_tensor(p + "ple_norm_query.weight", {hc_dim}, norm_f32(rng, hc_dim));
			w.f32_tensor(p + "ple_norm_conv.weight", {hc_dim}, norm_f32(rng, hc_dim));
			w.f32_tensor(p + "ple_conv1d.weight", {ple_ck, hc_dim}, rand_f32(rng, ple_ck * hc_dim, 0.35f));

			w.f32_tensor(p + "attn_qkv.weight", {D, ssm_qkv}, rand_f32(rng, D * ssm_qkv, s));
			w.f32_tensor(p + "attn_gate.weight", {D, ssm_in}, rand_f32(rng, D * ssm_in, s));
			w.f32_tensor(p + "ssm_alpha.weight", {D, ssm_vh}, rand_f32(rng, D * ssm_vh, s));
			w.f32_tensor(p + "ssm_beta.weight", {D, ssm_vh}, rand_f32(rng, D * ssm_vh, s));
			w.f32_tensor(p + "ssm_dt.bias", {ssm_vh}, rand_f32(rng, ssm_vh, 0.2f));
			std::vector<float> a_vals(ssm_vh);
			for (uint32_t i = 0u; i < ssm_vh; i++)
				a_vals[i] = -0.35f - 0.15f * static_cast<float>(i);
			w.f32_tensor(p + "ssm_a", {ssm_vh}, a_vals);
			w.f32_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, rand_f32(rng, conv_k * ssm_qkv, 0.25f));
			w.f32_tensor(p + "ssm_norm.weight", {ssm_vd}, norm_f32(rng, ssm_vd));
			w.f32_tensor(p + "ssm_out.weight", {ssm_in, D}, rand_f32(rng, ssm_in * D, s * 2.0f));
		} else {
			w.f32_tensor(p + "attn_q_norm.weight", {HD}, norm_f32(rng, HD));
			w.f32_tensor(p + "attn_k_norm.weight", {HD}, norm_f32(rng, HD));
			const uint32_t q_out = 2u * NH * HD;
			w.f32_tensor(p + "attn_q.weight", {D, q_out}, rand_f32(rng, D * q_out, s));
			w.f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rand_f32(rng, D * NKV * HD, s));
			w.f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rand_f32(rng, D * NKV * HD, s));
			w.f32_tensor(p + "attn_output.weight", {NH * HD, D}, rand_f32(rng, NH * HD * D, s * 2.0f));
			w.f32_tensor(p + "indexer.q_proj.weight", {D, idx_nh * idx_hd}, rand_f32(rng, D * idx_nh * idx_hd, s));
			w.f32_tensor(p + "indexer.k_proj.weight", {D, idx_hd}, rand_f32(rng, D * idx_hd, s));
			w.f32_tensor(p + "indexer.q_norm.weight", {idx_hd}, norm_f32(rng, idx_hd));
			w.f32_tensor(p + "indexer.k_norm.weight", {idx_hd}, norm_f32(rng, idx_hd));
		}
		w.f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rand_f32(rng, D * NE, 0.25f));
		w.f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rand_f32(rng, D * DFF_E * NE, s));
		w.f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rand_f32(rng, D * DFF_E * NE, s));
		w.f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rand_f32(rng, DFF_E * D * NE, s * 2.0f));
		w.f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rand_f32(rng, D, 0.2f));
		w.f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rand_f32(rng, D * DFF_S, s));
		w.f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rand_f32(rng, D * DFF_S, s));
		w.f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rand_f32(rng, DFF_S * D, s * 2.0f));
	}
	return w.write(path) ? path : "";
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return std::numeric_limits<float>::infinity();
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

void test_parse_steer_and_edit_headers()
{
	scope::ParsedSteerSpec parsed;
	std::string            err;

	/* Empty string -> explicit no-steer */
	CHECK(scope::parse_steer_header("   ", parsed, &err) == 0, "empty steer must succeed");
	CHECK(parsed.clauses.empty() && parsed.canonical_label.empty(), "empty steer must yield 0 clauses");

	/* Multi-clause wire grammar: Add + Random + Remove band + CLI L<layer> */
	CHECK(scope::parse_steer_header("angry@0.4/24+random~calm@-0.25/12+remove~tok104495/20-35+bold@1.5 L7",
					parsed, &err) == 0,
	      "valid multi-clause steer must parse: " + err);
	CHECK(parsed.clauses.size() == 4u, "expected 4 clauses");
	CHECK(parsed.clauses[0].kind == scope::SteerClause::Kind::Add &&
	      parsed.clauses[0].name == "angry" &&
	      std::fabs(parsed.clauses[0].dose - 0.4f) < 1e-6f &&
	      parsed.clauses[0].layer == 24u,
	      "clause 0 mismatch");
	CHECK(parsed.clauses[1].kind == scope::SteerClause::Kind::Random &&
	      parsed.clauses[1].name == "calm" &&
	      std::fabs(parsed.clauses[1].dose + 0.25f) < 1e-6f &&
	      parsed.clauses[1].layer == 12u,
	      "clause 1 mismatch");
	CHECK(parsed.clauses[2].kind == scope::SteerClause::Kind::Remove &&
	      parsed.clauses[2].name == "tok104495" &&
	      parsed.clauses[2].band_lo == 20u &&
	      parsed.clauses[2].band_hi == 35u,
	      "clause 2 mismatch");
	CHECK(parsed.clauses[3].kind == scope::SteerClause::Kind::Add &&
	      parsed.clauses[3].name == "bold" &&
	      std::fabs(parsed.clauses[3].dose - 1.5f) < 1e-6f &&
	      parsed.clauses[3].layer == 7u,
	      "clause 3 CLI L<layer> mismatch");
	CHECK(parsed.canonical_label == "angry@0.4/24+random~calm@-0.25/12+remove~tok104495/20-35+bold@1.5/7",
	      "canonical label mismatch: " + parsed.canonical_label);

	/* Max 8 clauses ok; 9 rejected */
	CHECK(scope::parse_steer_header("a@1/0+b@1/0+c@1/0+d@1/0+e@1/0+f@1/0+g@1/0+h@1/0", parsed, &err) == 0,
	      "8 clauses must succeed");
	CHECK(scope::parse_steer_header("a@1/0+b@1/0+c@1/0+d@1/0+e@1/0+f@1/0+g@1/0+h@1/0+i@1/0", parsed, &err) != 0,
	      "9 clauses must fail");

	/* Invalid cases: NaN, bad range, empty around +, path traversal */
	CHECK(scope::parse_steer_header("angry@nan/1", parsed, &err) != 0, "nan dose must fail");
	CHECK(scope::parse_steer_header("angry@inf/1", parsed, &err) != 0, "inf dose must fail");
	CHECK(scope::parse_steer_header("remove~tok1/10-5", parsed, &err) != 0, "inverted band must fail");
	CHECK(scope::parse_steer_header("angry@0.4/1+", parsed, &err) != 0, "trailing + must fail");
	CHECK(scope::parse_steer_header("../evil@0.4/1", parsed, &err) != 0, "path traversal must fail");

	/* X-Scope-Edit */
	scope::ParsedEditHeader ed;
	CHECK(scope::parse_edit_header("r-42@17 remove~tok100/2-5+tok200@0.7/3", ed, &err) == 0,
	      "valid edit header must parse: " + err);
	CHECK(ed.rid == "r-42" && ed.at == 17u && ed.steer.clauses.size() == 2u, "parsed edit fields mismatch");
	CHECK(scope::parse_edit_header("r-42@17", ed, &err) != 0, "edit without steer must fail");
	CHECK(scope::parse_edit_header("@17 a@1/0", ed, &err) != 0, "edit without rid must fail");
	CHECK(scope::parse_edit_header("r-42@-1 a@1/0", ed, &err) != 0, "negative edit index must fail");

	std::printf("[PASS] test_parse_steer_and_edit_headers\n");
}

void test_orthonormalize_signature_and_random()
{
	std::vector<std::vector<float>> basis = {
		{3.0f, 4.0f, 0.0f, 0.0f},
		{6.0f, 8.0f, 0.0f, 0.0f},   /* collinear -> dropped */
		{1.0f, 1.0f, 1.0f, 0.0f},   /* independent -> orthogonalized */
		{0.0f, 0.0f, 0.0f, 0.0f},   /* zero -> dropped */
	};
	scope::orthonormalize_remove_basis(basis, 4u);
	CHECK(basis.size() == 2u, "expected 2 orthonormal basis vectors, got " + std::to_string(basis.size()));
	for (size_t i = 0u; i < basis.size(); i++) {
		double nsq = 0.0;
		for (float x : basis[i])
			nsq += static_cast<double>(x) * static_cast<double>(x);
		CHECK(std::fabs(std::sqrt(nsq) - 1.0) < 1e-5, "basis vector not unit length");
		for (size_t j = i + 1u; j < basis.size(); j++) {
			double dot = 0.0;
			for (size_t k = 0u; k < 4u; k++)
				dot += static_cast<double>(basis[i][k]) * static_cast<double>(basis[j][k]);
			CHECK(std::fabs(dot) < 1e-5, "basis vectors not orthogonal");
		}
	}

	/* Signature invariants */
	CHECK(scope::compute_steer_signature({}, false) == 0u, "unsteered signature must be 0");
	const uint64_t sig_dl = scope::compute_steer_signature({}, true);
	CHECK(sig_dl != 0u, "disable_lookup signature must be non-zero");

	scope::SteerOp op;
	op.layer   = 1u;
	op.add_vec = {0.1f, -0.2f, 0.3f, 0.4f};
	const uint64_t sig1 = scope::compute_steer_signature({op}, false);
	const uint64_t sig2 = scope::compute_steer_signature({op}, false);
	op.add_vec[0]       = 0.2f;
	const uint64_t sig3 = scope::compute_steer_signature({op}, false);
	CHECK(sig1 != 0u && sig1 == sig2 && sig1 != sig3 && sig1 != sig_dl, "steer signature mismatch");

	/* Random control determinism & unit norm */
	std::vector<float> r1, r2, r3;
	scope::make_random_control_vec("angry", 5u, 64u, r1);
	scope::make_random_control_vec("angry", 5u, 64u, r2);
	scope::make_random_control_vec("angry", 6u, 64u, r3);
	CHECK(r1 == r2 && r1 != r3, "random control determinism check failed");
	double rnsq = 0.0;
	for (float x : r1)
		rnsq += static_cast<double>(x) * static_cast<double>(x);
	CHECK(std::fabs(std::sqrt(rnsq) - 1.0) < 1e-5, "random control vector not unit length");

	std::printf("[PASS] test_orthonormalize_signature_and_random\n");
}

void test_word_vector_synthesis()
{
	scope::LoadedJlens jl;
	jl.name          = "test_jlens";
	jl.n_layers      = 4u;
	jl.d_model       = 3u;
	jl.has_edit_band = true;
	jl.edit_band_lo  = 1u;
	jl.edit_band_hi  = 2u;
	jl.has_layer     = {0u, 1u, 1u, 0u};
	jl.weights.resize(4u);
	jl.biases.resize(4u);
	/* Layer 1: J_1 = diag(2, 0, 1) -> J_1^T * (w_norm * w_tok) */
	jl.weights[1] = {
		2.0f, 0.0f, 0.0f,
		0.0f, 0.0f, 0.0f,
		0.0f, 0.0f, 1.0f,
	};
	/* Layer 2: J_2 = permutation matrix swapping 0 and 2 -> J_2^T swaps 0 and 2 */
	jl.weights[2] = {
		0.0f, 0.0f, 1.0f,
		0.0f, 1.0f, 0.0f,
		1.0f, 0.0f, 0.0f,
	};

	const float lm_row[3] = {1.0f, 5.0f, 2.0f};
	const float norm_w[3] = {1.5f, 1.0f, 2.0f};
	/* g = (1.5, 5.0, 4.0)
	 * L1: J_1^T * g = (3.0, 0.0, 4.0) -> unit = (0.6, 0.0, 0.8)
	 * L2: J_2^T * g = (4.0, 5.0, 1.5) -> unit = (4, 5, 1.5) / sqrt(43.25)
	 */
	std::map<std::string, scope::ScopeTensor> tensors;
	std::pair<uint32_t, uint32_t>             band{};
	std::string                               err;
	CHECK(scope::synthesize_word_vectors(jl, lm_row, norm_w, 3u, tensors, band, &err) == 0,
	      "synthesize_word_vectors failed: " + err);
	CHECK(band.first == 1u && band.second == 2u, "edit band mismatch");
	CHECK(tensors.size() == 2u && tensors.count("layer_1") == 1u && tensors.count("layer_2") == 1u,
	      "expected layer_1 and layer_2 tensors");
	const auto &v1 = tensors["layer_1"].data;
	CHECK(std::fabs(v1[0] - 0.6f) < 1e-5f && std::fabs(v1[1]) < 1e-5f && std::fabs(v1[2] - 0.8f) < 1e-5f,
	      "layer_1 synthesized vector mismatch");
	const auto &v2   = tensors["layer_2"].data;
	const float inv2 = 1.0f / std::sqrt(43.25f);
	CHECK(std::fabs(v2[0] - 4.0f * inv2) < 1e-5f &&
	      std::fabs(v2[1] - 5.0f * inv2) < 1e-5f &&
	      std::fabs(v2[2] - 1.5f * inv2) < 1e-5f,
	      "layer_2 synthesized vector mismatch");

	std::printf("[PASS] test_word_vector_synthesis\n");
}

void test_scope_store_concepts_words_and_lookup_cache()
{
	ScopedTempDir     tmp("store");
	scope::ScopeStore store;
	std::string       err;
	CHECK(store.open(tmp.path().string(), &err) == 0, "store open failed: " + err);

	scope::ScopeModelRecord m;
	m.model_id      = "test-model";
	m.checkpoint_id = "test-ckpt";
	m.n_layers      = 4u;
	m.d_model       = 4u;
	CHECK(store.upsert_model(m, &err) == 0, "upsert_model failed: " + err);

	/* Write a concept directory with vectors + profile + calibration + chats */
	const fs::path cdir = tmp.path() / "checkpoints" / "test-ckpt" / "concepts" / "pirate";
	fs::create_directories(cdir);
	std::map<std::string, scope::ScopeTensor> cvec;
	cvec["layer_1"]     = {{4u}, {1.0f, 0.0f, 0.0f, 0.0f}};
	cvec["layer_norms"] = {{4u}, {10.0f, 20.0f, 30.0f, 40.0f}};
	CHECK(scope::write_scope_safetensors((cdir / "vectors.safetensors").string(), cvec, &err) == 0,
	      "write concept vectors failed: " + err);
	{
		std::ofstream(cdir / "profile.json")
			<< R"({"title":"Pirate","description":"Speak like a pirate","model":"test-model","reader":{"layer":1,"strength":0.5,"concept":1.1,"control":-0.2}})";
		std::ofstream(cdir / "chats.json") << R"({"dose":0.5,"conversations":[]})";
	}

	bool missing_norms = true;
	auto concepts      = store.list_concepts("test-model", &missing_norms);
	CHECK(concepts.size() == 1u && concepts[0].name == "pirate" && concepts[0].title == "Pirate" &&
	      concepts[0].has_vectors && concepts[0].has_layer_norms && !missing_norms,
	      "list_concepts mismatch");

	std::string chats_json;
	CHECK(store.get_concept_chats_json("test-model", "pirate", chats_json, &err) == 0 &&
	      chats_json.find("conversations") != std::string::npos,
	      "get_concept_chats_json failed");

	/* Save word vectors: collision with existing learned concept 'pirate' must return -EEXIST */
	std::map<std::string, scope::ScopeTensor> wvec;
	wvec["layer_1"] = {{4u}, {0.0f, 1.0f, 0.0f, 0.0f}};
	wvec["layer_2"] = {{4u}, {0.0f, 0.0f, 1.0f, 0.0f}};
	CHECK(store.save_word_vectors("test-model", "pirate", "pirate", 10, 1u, 2u, wvec, &err) == -EEXIST,
	      "word vector colliding with learned concept must return -EEXIST");
	CHECK(store.save_word_vectors("test-model", "tok42", "hello", 42, 1u, 2u, wvec, &err) == 0,
	      "save_word_vectors tok42 failed: " + err);

	/* Ensure word vector does NOT pollute list_concepts or count_concepts */
	CHECK(store.count_concepts("test-model") == 1u, "word vector must not increment count_concepts");

	/* Compile combined steer spec: pirate@0.5/1 + remove~tok42/1-2 */
	scope::ParsedSteerSpec spec;
	CHECK(scope::parse_steer_header("pirate@0.5/1+remove~tok42/1-2", spec, &err) == 0, "parse failed");
	std::vector<scope::SteerOp> ops;
	CHECK(scope::compile_steer_spec(store, "test-model", 4u, 4u, spec, /*only_at_pos=*/7, ops, &err) == 0,
	      "compile_steer_spec failed: " + err);
	CHECK(ops.size() == 2u, "expected 2 layer ops (L1 and L2)");
	/* L1: add_vec = 0.5 * layer_norms[1](20) * (1,0,0,0) = (10,0,0,0), remove_basis = [(0,1,0,0)] */
	CHECK(ops[0].layer == 1u && ops[0].only_at_pos == 7 &&
	      ops[0].add_vec.size() == 4u && std::fabs(ops[0].add_vec[0] - 10.0f) < 1e-4f &&
	      ops[0].remove_basis.size() == 1u && std::fabs(ops[0].remove_basis[0][1] - 1.0f) < 1e-5f,
	      "compiled L1 steer op mismatch");
	CHECK(ops[1].layer == 2u && ops[1].add_vec.empty() && ops[1].remove_basis.size() == 1u,
	      "compiled L2 steer op mismatch");

	/* Delete concept & verify invalid name rejected */
	CHECK(store.delete_concept("test-model", "../escape", nullptr, &err) == -EINVAL,
	      "invalid concept name delete must fail");
	std::string canon_out;
	CHECK(store.delete_concept("test-model", "pirate", &canon_out, &err) == 0 && canon_out == "test-ckpt",
	      "delete_concept failed: " + err);
	CHECK(store.count_concepts("test-model") == 0u, "count_concepts after delete must be 0");

	/* Lookup cache round-trip */
	uint32_t    cached_ng = 0u;
	std::string cached_payload;
	CHECK(store.get_lookup_cache("tr-1", cached_ng, cached_payload) == -ENOENT, "empty cache must miss");
	CHECK(store.put_lookup_cache("tr-1", 3u, R"({"trace":"tr-1","ngram":3})") == 0, "put_lookup_cache failed");
	CHECK(store.get_lookup_cache("tr-1", cached_ng, cached_payload) == 0 &&
	      cached_ng == 3u && cached_payload == R"({"trace":"tr-1","ngram":3})",
	      "get_lookup_cache round-trip mismatch");

	store.close();
	std::printf("[PASS] test_scope_store_concepts_words_and_lookup_cache\n");
}

void test_cpu_steering_and_disable_lookup_qwen4exp()
{
	ScopedTempDir     tmp("qwen4exp");
	const std::string model_path = (tmp.path() / "qwen4exp.gguf").string();
	CHECK(!write_qwen4exp_ple_gguf(model_path, 77u).empty(), "failed to write qwen4exp fixture");

	std::unique_ptr<ModelStore> store;
	std::string                 err;
	CHECK(open_model_store(model_path, store, &err) == 0, "open_model_store failed: " + err);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config failed: " + err);
	CHECK(cfg.has_ple() && cfg.hc_mult == 2u, "fixture must have PLE and hc_mult==2");

	auto cpu = create_cpu_backend();
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load_model failed");
	CHECK(cpu->alloc_state_slots(64u, 2u) == 0, "alloc_state_slots failed");

	const std::vector<int32_t> prompt = {5, 11, 17, 23, 29};
	const uint32_t             V      = cfg.vocab_size;
	const uint32_t             D      = cfg.d_model;

	auto run_one = [&](const scope::ScopePlan *plan,
			   scope::ScopeStepCapture *cap,
			   std::vector<float> &logits_out) {
		cpu->reset_slot(0u);
		const BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		assert(cpu->reserve_batch_kv_blocks(&bi, 1u) == 0);
		auto *sc = cpu->scope_capability();
		assert(sc != nullptr);
		sc->set_scope_context(plan, cap);
		assert(cpu->set_ple_tokens_slot(0u, prompt.data(), 0u, static_cast<uint32_t>(prompt.size())) == 0);
		assert(cpu->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0);
		assert(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(prompt.size())) == 0);
		logits_out.resize(V);
		assert(cpu->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true, logits_out.data()) == 0);
		sc->set_scope_context(nullptr, nullptr);
	};

	std::vector<float> logits_base, logits_nolookup, logits_steered, logits_edit_miss, logits_edit_hit;
	scope::ScopePlan   cap_only;
	cap_only.flags       = scope::kScopeCaptureLens;
	cap_only.lens_layers = {0u};
	scope::ScopeStepCapture cap_base, cap_steered;
	run_one(&cap_only, &cap_base, logits_base);

	/* 1. disable_lookup must produce a measurable logit delta on PLE model */
	scope::ScopePlan dl_plan;
	dl_plan.disable_lookup = true;
	run_one(&dl_plan, nullptr, logits_nolookup);
	CHECK(max_abs_diff(logits_base, logits_nolookup) > 1e-3f,
	      "disable_lookup must alter logits on PLE model");

	/* 2. Steering (remove_basis + add_vec) at layer 0 applies identically to both mHC streams */
	scope::ScopePlan steer_plan = cap_only;
	scope::SteerOp   op;
	op.layer = 0u;
	std::vector<float> u(D, 0.0f);
	u[0] = 1.0f;
	op.remove_basis.push_back(u);
	op.add_vec.assign(D, 0.0f);
	op.add_vec[1] = 2.5f;
	steer_plan.steer_ops.push_back(op);
	run_one(&steer_plan, &cap_steered, logits_steered);
	CHECK(max_abs_diff(logits_base, logits_steered) > 1e-3f, "steering must alter logits");
	/* Verify lens_hidden at layer 0 matches applying steer op to unsteered layer 0 hidden on BOTH streams */
	std::vector<float> expected_h = cap_base.lens_hidden;
	scope::apply_steer_ops_cpu(steer_plan.steer_ops, 0u, static_cast<int64_t>(prompt.size() - 1u),
				   D, cfg.hc_mult, expected_h.data());
	CHECK(max_abs_diff(expected_h, cap_steered.lens_hidden) < 1e-5f,
	      "2-stream mHC layer 0 steered hidden did not match CPU oracle");

	/* 3. only_at_pos: position outside prompt does NOT change logits; last prompt pos DOES */
	scope::ScopePlan edit_miss = steer_plan;
	edit_miss.steer_ops[0].only_at_pos = 99;
	run_one(&edit_miss, nullptr, logits_edit_miss);
	CHECK(max_abs_diff(logits_base, logits_edit_miss) < 1e-6f,
	      "only_at_pos outside prompt must leave logits identical");

	scope::ScopePlan edit_hit = steer_plan;
	edit_hit.steer_ops[0].only_at_pos = static_cast<int64_t>(prompt.size() - 1u);
	run_one(&edit_hit, nullptr, logits_edit_hit);
	CHECK(max_abs_diff(logits_base, logits_edit_hit) > 1e-3f,
	      "only_at_pos at last prompt token must alter logits");

	/* 4. Batched mixed decode: slot 0 unsteered vs slot 1 disable_lookup + steered */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	const BatchItem b0{0u, 0u}, b1{1u, 0u};
	const BatchItem items[2] = {b0, b1};
	const int32_t   toks[2]  = {5, 5};
	CHECK(cpu->reserve_batch_kv_blocks(items, 2u) == 0, "batched reserve failed");
	const scope::ScopePlan  *bplans[2] = {nullptr, &steer_plan};
	scope::ScopeStepCapture *bcaps[2]  = {nullptr, nullptr};
	auto *cpu_sc = cpu->scope_capability();
	CHECK(cpu_sc != nullptr, "ScopeCapability expected");
	cpu_sc->set_scope_context_batched(bplans, bcaps, 2u);
	CHECK(cpu->set_ple_tokens_batched(items, toks, 2u) == 0, "batched ple failed");
	CHECK(cpu->embed_tokens(toks, 2u) == 0, "batched embed failed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0, "batched run failed");
	std::vector<float> batch_logits(2u * V);
	CHECK(cpu->final_norm_and_lm_head(2u, false, batch_logits.data()) == 0, "batched head failed");
	cpu_sc->set_scope_context(nullptr, nullptr);

	std::vector<float> row0(batch_logits.begin(), batch_logits.begin() + V);
	std::vector<float> row1(batch_logits.begin() + V, batch_logits.end());
	CHECK(max_abs_diff(row0, row1) > 1e-3f, "batched steered item must differ from unsteered sibling");

	std::printf("[PASS] test_cpu_steering_and_disable_lookup_qwen4exp\n");
}

void test_inkling2_cpu_steering()
{
	ScopedTempDir     tmp("ink2");
	const std::string model_path = (tmp.path() / "ink2.gguf").string();
	CHECK(!ink2_synth::write_model(model_path, 31u).empty(), "failed to write synthetic inkling2 model");

	std::unique_ptr<ModelStore> store;
	std::string                 err;
	CHECK(open_model_store(model_path, store, &err) == 0, "open_model_store failed: " + err);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config failed: " + err);

	auto cpu = create_inkling2_cpu_backend();
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "ink2 cpu load_model failed");
	CHECK(cpu->alloc_state_slots(64u, 2u) == 0, "ink2 alloc_state_slots failed");

	const std::vector<int32_t> prompt = {3, 4, 5};
	const uint32_t             V      = cfg.vocab_size;
	const uint32_t             D      = cfg.d_model;

	auto run_ink = [&](const scope::ScopePlan *plan, std::vector<float> &logits_out) {
		cpu->reset_slot(0u);
		const BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		assert(cpu->reserve_batch_kv_blocks(&bi, 1u) == 0);
		auto *sc = cpu->scope_capability();
		assert(sc != nullptr);
		sc->set_scope_context(plan, nullptr);
		assert(cpu->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0);
		assert(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(prompt.size())) == 0);
		logits_out.resize(V);
		assert(cpu->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true, logits_out.data()) == 0);
		sc->set_scope_context(nullptr, nullptr);
	};

	std::vector<float> base_l, steer_l, miss_l;
	run_ink(nullptr, base_l);

	scope::ScopePlan sp;
	scope::SteerOp   op;
	op.layer = 1u;
	op.add_vec.assign(D, 0.0f);
	op.add_vec[0] = 3.0f;
	op.only_at_pos = static_cast<int64_t>(prompt.size() - 1u);
	sp.steer_ops.push_back(op);
	run_ink(&sp, steer_l);
	CHECK(max_abs_diff(base_l, steer_l) > 1e-3f, "inkling2 steering must alter logits");

	sp.steer_ops[0].only_at_pos = 100;
	run_ink(&sp, miss_l);
	CHECK(max_abs_diff(base_l, miss_l) < 1e-6f, "inkling2 only_at_pos miss must keep logits identical");

	std::printf("[PASS] test_inkling2_cpu_steering\n");
}

void test_engine_kv_isolation_score_sequence_and_lm_head()
{
	ScopedTempDir      tmp("engine");
	const std::string  llama_path = (tmp.path() / "llama.gguf").string();
	std::vector<float> ref_lm_head, ref_onorm;
	CHECK(!write_mini_llama_gguf(llama_path, 123u, &ref_lm_head, &ref_onorm).empty(),
	      "failed to write mini llama fixture");

	EngineOptions opts;
	opts.mode            = ExecMode::SingleCpu;
	opts.model_path      = llama_path;
	opts.context_len     = 128u;
	opts.prefill_chunk   = 4u; /* force multi-chunk prefill & scoring */
	opts.max_tokens      = 4u;
	opts.temperature     = 0.0f;
	opts.prefix_cache_slots = 4u;
	opts.dump_logits        = true;
	opts.kv_pool_tokens  = 128u;
	opts.max_batch_size  = 2u;

	DualGpuEngine eng;
	std::string   err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine init failed: " + err);
	const uint32_t D = eng.config().d_model;

	/* 1. extract_lm_head_row matches exact GGUF row & output_norm */
	std::vector<float> lm_row, onorm_row;
	CHECK(eng.extract_lm_head_row(7, lm_row, onorm_row, &err) == 0, "extract_lm_head_row failed: " + err);
	CHECK(lm_row.size() == D && onorm_row.size() == D, "extracted row sizes mismatch");
	std::vector<float> expected_row(ref_lm_head.begin() + 7u * D, ref_lm_head.begin() + 8u * D);
	CHECK(max_abs_diff(lm_row, expected_row) < 1e-6f, "extract_lm_head_row data mismatch");
	CHECK(max_abs_diff(onorm_row, ref_onorm) < 1e-6f, "extract_lm_head_row output_norm mismatch");

	/* 2. Dual-layer PrefixCache + paged KV CoW isolation */
	std::vector<int32_t> long_prompt(24u);
	for (uint32_t i = 0u; i < 24u; i++)
		long_prompt[i] = static_cast<int32_t>(3u + (i % 20u));

	/* 2a. Steered request FIRST: must NOT populate PrefixCache or paged KV prefix table */
	auto steer_plan = std::make_shared<scope::ScopePlan>();
	scope::SteerOp op;
	op.layer = 0u;
	op.add_vec.assign(D, 0.0f);
	op.add_vec[0] = 5.0f;
	steer_plan->steer_ops.push_back(op);
	steer_plan->steer_signature = scope::compute_steer_signature(steer_plan->steer_ops, false);

	GenerateRequest req_steered;
	req_steered.prompt_ids = long_prompt;
	req_steered.max_tokens = 1u;
	req_steered.scope_plan = steer_plan;
	RunStats st_steered;
	CHECK(eng.generate(req_steered, st_steered, nullptr, &err) == 0, "steered generate failed: " + err);
	CHECK(!st_steered.prefix_cache_hit, "steered request must never hit prefix cache");
	CHECK(eng.prefix_cache_stats().entries == 0u, "steered request must never insert into PrefixCache");
	CHECK(eng.kv_pool_stats().pool.warm_blocks == 0u, "steered request must never commit paged KV prefix blocks");

	/* 2b. Clean unsteered request populates caches */
	GenerateRequest req_clean;
	req_clean.prompt_ids = long_prompt;
	req_clean.max_tokens = 1u;
	RunStats st_clean;
	CHECK(eng.generate(req_clean, st_clean, nullptr, &err) == 0, "clean generate failed: " + err);
	CHECK(max_abs_diff(st_steered.last_logits, st_clean.last_logits) > 1e-2f,
	      "steered multi-chunk prefill must alter output logits");
	CHECK(eng.kv_pool_stats().pool.warm_blocks > 0u || eng.prefix_cache_stats().entries > 0u,
	      "clean request should populate prefix caches");

	/* 2c. Second steered request must NOT hit the clean cached prefix */
	RunStats st_steered2;
	CHECK(eng.generate(req_steered, st_steered2, nullptr, &err) == 0, "second steered generate failed");
	CHECK(!st_steered2.prefix_cache_hit && st_steered2.cached_prompt_tokens == 0u,
	      "steered request must bypass cached clean prefix");
	CHECK(max_abs_diff(st_steered.last_logits, st_steered2.last_logits) < 1e-5f,
	      "repeated steered request must match first steered logits");

	/* 2d. Traced-only (no intervention) request STILL gets prefix cache hit and exact clean logits */
	auto trace_plan = std::make_shared<scope::ScopePlan>();
	trace_plan->flags = scope::kScopeCaptureTokenStats;
	GenerateRequest req_traced = req_clean;
	req_traced.scope_plan      = trace_plan;
	RunStats st_traced;
	CHECK(eng.generate(req_traced, st_traced, nullptr, &err) == 0, "traced generate failed");
	CHECK(st_traced.cached_prompt_tokens > 0u, "traced-only request must keep prefix cache hits");
	CHECK(max_abs_diff(st_clean.last_logits, st_traced.last_logits) < 1e-5f,
	      "clean prefix cache must remain uncontaminated after steered requests");

	/* 3. score_sequence exact logprobs vs greedy step-by-step forward pass + progress + cancel */
	const std::vector<int32_t> seq = {3, 6, 9, 12, 15, 18, 21, 24, 27}; /* P=5 prompt + R=4 reply */
	ScoreSequenceOptions       sopt;
	sopt.score_start_pos = 4u; /* score positions 4, 5, 6, 7 predicting seq[5..8] */
	sopt.top_k           = 5u;
	uint32_t progress_calls = 0u;
	sopt.on_progress        = [&](uint32_t done, uint32_t next, uint32_t total) {
		assert(done <= next && next <= total && total == 8u);
		progress_calls++;
	};
	ScoreSequenceResult sres;
	CHECK(eng.score_sequence(seq, sopt, sres, &err) == 0, "score_sequence failed: " + err);
	CHECK(progress_calls >= 2u, "expected chunk progress callbacks");
	CHECK(sres.target_ids.size() == 4u && sres.target_logprobs.size() == 4u &&
	      sres.top_ids.size() == 4u && sres.top_logprobs.size() == 4u,
	      "score_sequence output sizes mismatch");

	/* Verify position 4 (predicting seq[5]) matches generate() on prefix seq[0..4] */
	GenerateRequest ref_req;
	ref_req.prompt_ids = std::vector<int32_t>(seq.begin(), seq.begin() + 5);
	ref_req.max_tokens = 1u;
	RunStats ref_st;
	CHECK(eng.generate(ref_req, ref_st, nullptr, &err) == 0, "ref generate failed");
	const float max_l = *std::max_element(ref_st.last_logits.begin(), ref_st.last_logits.end());
	double      sum_e = 0.0;
	for (float lv : ref_st.last_logits)
		sum_e += std::exp(static_cast<double>(lv - max_l));
	const float expected_lp0 = static_cast<float>(
		static_cast<double>(ref_st.last_logits[static_cast<size_t>(seq[5])]) -
		(static_cast<double>(max_l) + std::log(sum_e)));
	CHECK(sres.target_ids[0] == seq[5] && std::fabs(sres.target_logprobs[0] - expected_lp0) < 1e-4f,
	      "score_sequence logprob[0] mismatch");
	CHECK(sres.top_ids[0].size() == 5u && sres.top_logprobs[0][0] >= sres.top_logprobs[0][1],
	      "score_sequence top-k not sorted descending");

	/* Cancellation check */
	std::atomic<bool> cancel{true};
	sopt.cancel_flag = &cancel;
	ScoreSequenceResult cancelled_res;
	CHECK(eng.score_sequence(seq, sopt, cancelled_res, &err) == -ECANCELED,
	      "cancelled score_sequence must return -ECANCELED");
	eng.shutdown();

	/* 4. score_sequence with disable_lookup on qwen4exp PLE model */
	const std::string qwen_path = (tmp.path() / "qwen4exp.gguf").string();
	CHECK(!write_qwen4exp_ple_gguf(qwen_path, 88u).empty(), "failed to write qwen4exp fixture");
	EngineOptions qopts;
	qopts.mode          = ExecMode::SingleCpu;
	qopts.model_path    = qwen_path;
	qopts.context_len   = 64u;
	qopts.prefill_chunk = 4u;
	qopts.kv_pool_tokens = 64u;
	DualGpuEngine qeng;
	CHECK(qeng.init(qopts, &err) == 0, "qwen4exp DualGpuEngine init failed: " + err);

	ScoreSequenceOptions on_opts;
	on_opts.score_start_pos = 3u;
	on_opts.top_k           = 5u;
	ScoreSequenceResult on_res, off_res;
	CHECK(qeng.score_sequence(seq, on_opts, on_res, &err) == 0, "qwen score_sequence (on) failed: " + err);

	auto off_plan            = std::make_shared<scope::ScopePlan>();
	off_plan->disable_lookup = true;
	ScoreSequenceOptions off_opts = on_opts;
	off_opts.scope_plan           = off_plan;
	CHECK(qeng.score_sequence(seq, off_opts, off_res, &err) == 0, "qwen score_sequence (off) failed: " + err);
	CHECK(max_abs_diff(on_res.target_logprobs, off_res.target_logprobs) > 1e-3f,
	      "score_sequence disable_lookup must change PLE logprobs");
	qeng.shutdown();

	std::printf("[PASS] test_engine_kv_isolation_score_sequence_and_lm_head\n");
}

void test_round1_regressions()
{
	/* 1. Signed / scientific doses with '+' inside dose do not split clauses */
	scope::ParsedSteerSpec parsed;
	std::string            err;
	CHECK(scope::parse_steer_header("alpha@+0.5/1+beta@1e+2/2", parsed, &err) == 0,
	      "signed/scientific '+' dose must parse: " + err);
	CHECK(parsed.clauses.size() == 2u &&
	      std::fabs(parsed.clauses[0].dose - 0.5f) < 1e-6f &&
	      std::fabs(parsed.clauses[1].dose - 100.0f) < 1e-4f,
	      "parsed signed/scientific doses mismatch");

	/* 2. random~<nonexistent> must succeed without polluting *err */
	ScopedTempDir     tmp("reg");
	scope::ScopeStore store;
	CHECK(store.open(tmp.path().string(), &err) == 0, "store open failed");
	scope::ScopeModelRecord m;
	m.model_id      = "m";
	m.checkpoint_id = "ckpt";
	m.n_layers      = 4u;
	m.d_model       = 4u;
	CHECK(store.upsert_model(m, &err) == 0, "upsert failed");

	scope::ParsedSteerSpec rspec;
	CHECK(scope::parse_steer_header("random~ghost@0.5/1", rspec, &err) == 0, "parse random failed");
	std::vector<scope::SteerOp> rops;
	err.clear();
	CHECK(scope::compile_steer_spec(store, "m", 4u, 4u, rspec, -1, rops, &err) == 0,
	      "random~ghost must succeed");
	CHECK(err.empty(), "random~ghost must not pollute err, got: " + err);
	CHECK(rops.size() == 1u && rops[0].add_vec.size() == 4u, "random~ghost op missing");

	/* 3. delete_concept refuses nested subdirectory; save_word_vectors refuses symlinked words dir */
	const fs::path nested_cdir = tmp.path() / "checkpoints" / "ckpt" / "concepts" / "nested";
	fs::create_directories(nested_cdir / "subdir");
	CHECK(store.delete_concept("m", "nested", nullptr, &err) == -EPERM,
	      "delete_concept must refuse nested subdirectories");

	const fs::path outside_dir = tmp.path() / "outside";
	fs::create_directories(outside_dir);
	const fs::path words_link = tmp.path() / "checkpoints" / "ckpt" / "words";
	std::error_code ec;
	fs::create_directory_symlink(outside_dir, words_link, ec);
	CHECK(!ec, "failed to create test symlink");
	std::map<std::string, scope::ScopeTensor> wvec;
	wvec["layer_1"] = {{4u}, {1.0f, 0.0f, 0.0f, 0.0f}};
	CHECK(store.save_word_vectors("m", "tok1", "a", 1, 1u, 1u, wvec, &err) != 0,
	      "save_word_vectors must refuse symlinked words directory");
	CHECK(!fs::exists(outside_dir / "tok1", ec),
	      "save_word_vectors must not create directories through symlink");
	store.close();

	/* 4. set_scope_context_batched(plans, nullptr, 2) applies steering & skips PLE history for disable_lookup */
	const std::string qpath = (tmp.path() / "qwen4exp.gguf").string();
	CHECK(!write_qwen4exp_ple_gguf(qpath, 91u).empty(), "write qwen4exp failed");
	std::unique_ptr<ModelStore> mstore;
	CHECK(open_model_store(qpath, mstore, &err) == 0, "open qwen4exp failed");
	ModelConfig cfg;
	CHECK(mstore->parse_model_config(cfg, &err) == 0, "parse cfg failed");
	auto cpu = create_cpu_backend();
	CHECK(cpu->load_model(*mstore, cfg, 0u, cfg.n_layers, true, true) == 0, "load failed");
	CHECK(cpu->alloc_state_slots(64u, 2u) == 0, "alloc_state_slots failed");

	/* Seed slot 0 & slot 1 identically; step 0 sets token 5 on slot 0 (lookup ON) and skips slot 1 (disable_lookup) */
	const BatchItem items0[2] = {{0u, 0u}, {1u, 0u}};
	const int32_t   toks0[2]  = {5, 5};
	CHECK(cpu->reserve_batch_kv_blocks(items0, 2u) == 0, "reserve 0 failed");
	scope::ScopePlan dl_plan;
	dl_plan.disable_lookup = true;
	scope::ScopePlan steer_plan;
	scope::SteerOp   sop;
	sop.layer = 0u;
	sop.add_vec.assign(cfg.d_model, 0.0f);
	sop.add_vec[0] = 4.0f;
	steer_plan.steer_ops.push_back(sop);
	const scope::ScopePlan *bplans_nullcap[2] = {&steer_plan, &dl_plan};
	/* Explicitly pass nullptr for captures to test Major #2 */
	auto *cpu_scope = cpu->scope_capability();
	CHECK(cpu_scope != nullptr, "ScopeCapability expected");
	cpu_scope->set_scope_context_batched(bplans_nullcap, nullptr, 2u);
	CHECK(cpu->set_ple_tokens_batched(items0, toks0, 2u) == 0, "set_ple_tokens_batched failed");
	CHECK(cpu->embed_tokens(toks0, 2u) == 0, "embed 0 failed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, items0, 2u) == 0, "run batched nullcap failed");
	std::vector<float> logits_nullcap(2u * cfg.vocab_size);
	CHECK(cpu->final_norm_and_lm_head(2u, false, logits_nullcap.data()) == 0, "head 0 failed");
	cpu_scope->set_scope_context(nullptr, nullptr);

	/* Compare slot 0 against unsteered baseline on slot 0 */
	cpu->reset_slot(0u);
	const BatchItem bi0{0u, 0u};
	CHECK(cpu->reserve_batch_kv_blocks(&bi0, 1u) == 0, "reserve base failed");
	CHECK(cpu->set_ple_tokens_slot(0u, &toks0[0], 0u, 1u) == 0, "ple base failed");
	CHECK(cpu->embed_tokens(&toks0[0], 1u) == 0, "embed base failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 1u) == 0, "run base failed");
	std::vector<float> logits_base(cfg.vocab_size);
	CHECK(cpu->final_norm_and_lm_head(1u, true, logits_base.data()) == 0, "head base failed");
	std::vector<float> row0_nullcap(logits_nullcap.begin(), logits_nullcap.begin() + cfg.vocab_size);
	CHECK(max_abs_diff(row0_nullcap, logits_base) > 1e-2f,
	      "set_scope_context_batched(plans, nullptr, n) must still apply steering");

	/* 5. Inkling2 extract_lm_head_row works with vocab_padded + output_norm */
	const std::string ipath = (tmp.path() / "ink2.gguf").string();
	CHECK(!ink2_synth::write_model(ipath, 55u).empty(), "write ink2 failed");
	EngineOptions iopts;
	iopts.mode        = ExecMode::SingleCpu;
	iopts.model_path  = ipath;
	iopts.context_len = 64u;
	DualGpuEngine ieng;
	CHECK(ieng.init(iopts, &err) == 0, "ink2 engine init failed: " + err);
	std::vector<float> ilm, inorm;
	CHECK(ieng.extract_lm_head_row(2, ilm, inorm, &err) == 0,
	      "ink2 extract_lm_head_row failed: " + err);
	CHECK(ilm.size() == ieng.config().d_model && inorm.size() == ieng.config().d_model,
	      "ink2 extracted row/norm size mismatch");
	ieng.shutdown();

	std::printf("[PASS] test_round1_regressions\n");
}

} /* anonymous namespace */

int main()
{
	test_parse_steer_and_edit_headers();
	test_orthonormalize_signature_and_random();
	test_word_vector_synthesis();
	test_scope_store_concepts_words_and_lookup_cache();
	test_cpu_steering_and_disable_lookup_qwen4exp();
	test_inkling2_cpu_steering();
	test_engine_kv_isolation_score_sequence_and_lm_head();
	test_round1_regressions();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_scope_steer: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_scope_steer: all tests passed\n");
	return 0;
}
