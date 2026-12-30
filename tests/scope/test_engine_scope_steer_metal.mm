/*
 * Cinder Scope: tests/test_engine_scope_steer_metal.mm
 *
 * Apple Silicon Metal 4 vs CPU reference oracle parity tests for Wave 3
 * activation steering, PLE disable_lookup, and null-capture batched scope:
 *   1. Standard dense model (Llama): add_vec + multi-vector remove_basis +
 *      only_at_pos hit/miss + steered writes/lens capture parity + null-capture
 *      slot & batched parity.
 *   2. 2-stream mHC + PLE + MoE (qwen4exp): hc_mult == 2 steering parity,
 *      disable_lookup parity (slot + batched mixed items + history isolation),
 *      and split-MoE (slot & batched) steering parity.
 *   3. Inkling-2 (inkling2_loop): visit steering + only_at_pos + null-capture
 *      batched parity + split-MoE visit steering parity.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "harness/inkling2_synth.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "core/scope_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n",                                 \
				     __FILE__, __LINE__, std::string(msg).c_str());                \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

class ScopedTempDir {
public:
	explicit ScopedTempDir(std::string prefix)
	{
		dir_ = fs::temp_directory_path() /
		       (prefix + "_" + std::to_string(::getpid()));
		std::error_code ec;
		fs::remove_all(dir_, ec);
		fs::create_directories(dir_, ec);
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		fs::remove_all(dir_, ec);
	}
	const fs::path &path() const { return dir_; }

private:
	fs::path dir_;
};

class ScopedSharedBuf {
public:
	ScopedSharedBuf() = default;
	~ScopedSharedBuf()
	{
		if (buf_)
			(void)macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
	}
	ScopedSharedBuf(const ScopedSharedBuf &) = delete;
	ScopedSharedBuf &operator=(const ScopedSharedBuf &) = delete;

	bool init(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz = ((std::max<size_t>(min_bytes, MACRDNA_METAL_PAGE_SIZE) +
				    MACRDNA_METAL_PAGE_SIZE - 1u) /
				   MACRDNA_METAL_PAGE_SIZE) *
				  MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &buf_) != 0 ||
		    !buf_) {
			std::free(raw);
			return false;
		}
		return true;
	}
	macrdna_metal_buf_t *buf() const { return buf_; }

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
};

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return std::numeric_limits<float>::infinity();
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}


float max_rel_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return std::numeric_limits<float>::infinity();
	double m    = 0.0;
	double rmax = 1.0;
	for (size_t i = 0u; i < a.size(); i++) {
		m    = std::max(m, static_cast<double>(std::fabs(a[i] - b[i])));
		rmax = std::max(rmax, static_cast<double>(std::fabs(b[i])));
	}
	return static_cast<float>(m / rmax);
}
void check_captures_match(const char *label,
			  const scope::ScopeStepCapture &got,
			  const scope::ScopeStepCapture &ref,
			  float tol = 1e-4f)
{
	CHECK(got.write_k == ref.write_k, std::string(label) + ": write_k mismatch");
	CHECK(got.writes.size() == ref.writes.size(), std::string(label) + ": writes size mismatch");
	CHECK(max_rel_diff(got.writes, ref.writes) < tol,
	      std::string(label) + ": writes rel_diff=" + std::to_string(max_rel_diff(got.writes, ref.writes)));
	CHECK(got.shares.size() == ref.shares.size(), std::string(label) + ": shares size mismatch");
	CHECK(max_abs_diff(got.shares, ref.shares) < tol,
	      std::string(label) + ": shares diff=" + std::to_string(max_abs_diff(got.shares, ref.shares)));

	CHECK(got.read_k == ref.read_k, std::string(label) + ": read_k mismatch");
	CHECK(got.reads.size() == ref.reads.size(), std::string(label) + ": reads size mismatch");
	CHECK(max_abs_diff(got.reads, ref.reads) < tol,
	      std::string(label) + ": reads diff=" + std::to_string(max_abs_diff(got.reads, ref.reads)));

	CHECK(got.n_moe_layers == ref.n_moe_layers && got.expert_k == ref.expert_k,
	      std::string(label) + ": MoE routing shape mismatch");
	CHECK(got.expert_ids == ref.expert_ids, std::string(label) + ": expert_ids mismatch");

	CHECK(got.lens_captured == ref.lens_captured, std::string(label) + ": lens_captured mismatch");
	CHECK(got.lens_hidden.size() == ref.lens_hidden.size(),
	      std::string(label) + ": lens_hidden size mismatch");
	CHECK(max_rel_diff(got.lens_hidden, ref.lens_hidden) < tol,
	      std::string(label) + ": lens_hidden rel_diff=" +
		      std::to_string(max_rel_diff(got.lens_hidden, ref.lens_hidden)));
}

/* ------------------------------------------------------------------------ */
/* Synthetic GGUF builders                                                  */
/* ------------------------------------------------------------------------ */

class MiniGgufWriter {
public:
	void u32(const std::string &k, uint32_t v)
	{
		std::vector<uint8_t> raw(4u);
		std::memcpy(raw.data(), &v, 4u);
		kvs_.push_back({k, 4u, std::move(raw)});
	}
	void f32(const std::string &k, float v)
	{
		std::vector<uint8_t> raw(4u);
		std::memcpy(raw.data(), &v, 4u);
		kvs_.push_back({k, 6u, std::move(raw)});
	}
	void str(const std::string &k, const std::string &v)
	{
		std::vector<uint8_t> raw;
		append_str(raw, v);
		kvs_.push_back({k, 8u, std::move(raw)});
	}
	void u32_arr(const std::string &k, const std::vector<uint32_t> &v)
	{
		std::vector<uint8_t> raw;
		append_pod(raw, uint32_t(4u));
		append_pod(raw, uint64_t(v.size()));
		for (uint32_t x : v)
			append_pod(raw, x);
		kvs_.push_back({k, 9u, std::move(raw)});
	}
	void u64_arr(const std::string &k, const std::vector<uint64_t> &v)
	{
		std::vector<uint8_t> raw;
		append_pod(raw, uint32_t(10u));
		append_pod(raw, uint64_t(v.size()));
		for (uint64_t x : v)
			append_pod(raw, x);
		kvs_.push_back({k, 9u, std::move(raw)});
	}
	void str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		std::vector<uint8_t> raw;
		append_pod(raw, uint32_t(8u));
		append_pod(raw, uint64_t(v.size()));
		for (const auto &s : v)
			append_str(raw, s);
		kvs_.push_back({k, 9u, std::move(raw)});
	}
	void f32_tensor(const std::string &name,
			const std::vector<uint64_t> &dims,
			const std::vector<float> &vals)
	{
		std::vector<uint8_t> data(vals.size() * sizeof(float));
		std::memcpy(data.data(), vals.data(), data.size());
		tensors_.push_back({name, dims, std::move(data)});
	}
	bool write(const std::string &path) const
	{
		std::vector<uint8_t> buf{'G', 'G', 'U', 'F'};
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
	static void pad32(std::vector<uint8_t> &b)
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
	std::vector<float> out(n);
	for (float &x : out)
		x = dist(rng);
	return out;
}

std::vector<float> norm_f32(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> dist(0.8f, 1.2f);
	std::vector<float> out(n);
	for (float &x : out)
		x = dist(rng);
	return out;
}

std::string write_dense_llama_gguf(const std::string &path, uint32_t seed)
{
	const uint32_t L = 2u, D = 64u, NH = 4u, NKV = 2u, HD = 16u, DFF = 128u, V = 48u;
	std::mt19937 rng(seed);
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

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

	w.f32_tensor("token_embd.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, 0.35f));
	w.f32_tensor("output_norm.weight", {D}, norm_f32(rng, D));
	w.f32_tensor("output.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, s * 2.0f));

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
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	MiniGgufWriter w;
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
	const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
	w.f32_tensor("token_embd.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, 0.25f));
	w.f32_tensor("output_hc_norm.weight", {hc_dim}, norm_f32(rng, hc_dim));
	w.f32_tensor("output_hc_down.weight", {hc_dim, hc_lr}, rand_f32(rng, hc_dim * hc_lr, shc));
	w.f32_tensor("output_hc_up.weight", {hc_lr, hc_dim}, rand_f32(rng, hc_lr * hc_dim, 0.15f));
	w.f32_tensor("output.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, s * 2.0f));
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

std::vector<std::vector<float>> make_orthonormal_basis(uint32_t d, uint32_t k, uint32_t seed)
{
	std::mt19937 rng(seed);
	std::vector<std::vector<float>> basis;
	basis.reserve(k);
	for (uint32_t j = 0u; j < k; j++) {
		std::vector<float> v = rand_f32(rng, d, 1.0f);
		for (const auto &prev : basis) {
			double dot = 0.0;
			for (uint32_t i = 0u; i < d; i++)
				dot += static_cast<double>(v[i]) * static_cast<double>(prev[i]);
			for (uint32_t i = 0u; i < d; i++)
				v[i] -= static_cast<float>(dot) * prev[i];
		}
		double nsq = 0.0;
		for (float x : v)
			nsq += static_cast<double>(x) * static_cast<double>(x);
		const float inv = 1.0f / static_cast<float>(std::sqrt(std::max(nsq, 1e-12)));
		for (float &x : v)
			x *= inv;
		basis.push_back(std::move(v));
	}
	return basis;
}

/* ------------------------------------------------------------------------ */
/* Test 1: Dense Llama steering + multi-vector remove_basis + only_at_pos   */
/* ------------------------------------------------------------------------ */

void test_dense_llama_steering_metal_vs_cpu()
{
	ScopedTempDir tmp("cinder_scope_steer_metal_llama");
	const std::string model_path = (tmp.path() / "llama.gguf").string();
	CHECK(!write_dense_llama_gguf(model_path, 101u).empty(), "write_dense_llama_gguf failed");

	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(model_path, store, &err) == 0 && store != nullptr, "open_model_store failed");
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config failed");

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "backend creation failed");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load failed");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl load failed");
	CHECK(cpu->alloc_state_slots(64u, 2u) == 0 && mtl->alloc_state_slots(64u, 2u) == 0,
	      "alloc_state_slots failed");

	const uint32_t D = cfg.d_model;
	const uint32_t V = cfg.vocab_size;
	const std::vector<int32_t> prompt = {4, 9, 15, 22};

	auto run_slot = [&](ComputeBackend &be,
			    const scope::ScopePlan *plan,
			    scope::ScopeStepCapture *cap,
			    std::vector<float> &logits_out) {
		be.reset_slot(0u);
		const BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(be.reserve_batch_kv_blocks(&bi, 1u) == 0, "reserve failed");
		be.scope_capability()->set_scope_context(plan, cap);
		CHECK(be.embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0, "embed failed");
		CHECK(be.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
					      static_cast<uint32_t>(prompt.size())) == 0,
		      "run_layer_range_slot failed");
		logits_out.resize(V);
		CHECK(be.final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
						logits_out.data()) == 0,
		      "final_norm_and_lm_head failed");
		be.scope_capability()->set_scope_context(nullptr, nullptr);
	};

	std::vector<float> base_cpu, base_mtl;
	run_slot(*cpu, nullptr, nullptr, base_cpu);
	run_slot(*mtl, nullptr, nullptr, base_mtl);
	CHECK(max_abs_diff(base_mtl, base_cpu) < 1e-4f, "baseline llama parity failed");

	/* Multi-vector remove_basis (2 orthonormal vectors) + add_vec across layers 0 & 1 */
	scope::ScopePlan steer_cap_plan;
	steer_cap_plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
	steer_cap_plan.lens_layers = {0u, 1u};

	scope::SteerOp op0;
	op0.layer        = 0u;
	op0.remove_basis = make_orthonormal_basis(D, 2u, 202u);
	op0.add_vec.assign(D, 0.0f);
	op0.add_vec[3] = 1.75f;
	op0.add_vec[17] = -1.25f;

	scope::SteerOp op1;
	op1.layer       = 1u;
	op1.only_at_pos = static_cast<int64_t>(prompt.size() - 1u);
	op1.add_vec.assign(D, 0.0f);
	op1.add_vec[5] = 0.85f;

	steer_cap_plan.steer_ops = {op0, op1};

	scope::ScopeStepCapture cap_cpu, cap_mtl;
	std::vector<float> steer_cpu, steer_mtl;
	run_slot(*cpu, &steer_cap_plan, &cap_cpu, steer_cpu);
	run_slot(*mtl, &steer_cap_plan, &cap_mtl, steer_mtl);
	CHECK(max_abs_diff(steer_mtl, base_mtl) > 1e-3f, "steering must change logits");
	CHECK(max_abs_diff(steer_mtl, steer_cpu) < 1e-4f,
	      "llama steered logits diff=" + std::to_string(max_abs_diff(steer_mtl, steer_cpu)));
	check_captures_match("llama_steered_capture", cap_mtl, cap_cpu);

	/* Steered-only fast path (capture == nullptr): single MTLCommandBuffer */
	scope::ScopePlan steer_only_plan;
	steer_only_plan.steer_ops = steer_cap_plan.steer_ops;
	std::vector<float> fast_mtl;
	run_slot(*mtl, &steer_only_plan, nullptr, fast_mtl);
	CHECK(max_abs_diff(fast_mtl, steer_cpu) < 1e-4f,
	      "llama steered-only (null capture) logits diff=" +
		      std::to_string(max_abs_diff(fast_mtl, steer_cpu)));

	/* only_at_pos miss must keep logits identical to unsteered baseline */
	scope::ScopePlan miss_plan;
	scope::SteerOp op_miss = op0;
	op_miss.only_at_pos = 77;
	miss_plan.steer_ops.push_back(op_miss);
	std::vector<float> miss_mtl;
	run_slot(*mtl, &miss_plan, nullptr, miss_mtl);
	CHECK(max_abs_diff(miss_mtl, base_mtl) < 1e-5f,
	      "llama only_at_pos miss must match baseline");

	/* Null-capture batched parity: slot 0 steered at pos 0, slot 1 only_at_pos miss */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	const BatchItem bitems[2] = {{0u, 0u}, {1u, 0u}};
	const int32_t btoks[2] = {6, 12};
	CHECK(cpu->reserve_batch_kv_blocks(bitems, 2u) == 0 &&
		      mtl->reserve_batch_kv_blocks(bitems, 2u) == 0,
	      "batched reserve failed");
	scope::ScopePlan slot0_plan;
	scope::SteerOp b_op0 = op0;
	b_op0.only_at_pos = 0;
	slot0_plan.steer_ops.push_back(b_op0);
	const scope::ScopePlan *bplans[2] = {&slot0_plan, &miss_plan};
	cpu->scope_capability()->set_scope_context_batched(bplans, nullptr, 2u);
	mtl->scope_capability()->set_scope_context_batched(bplans, nullptr, 2u);
	CHECK(cpu->embed_tokens(btoks, 2u) == 0 && mtl->embed_tokens(btoks, 2u) == 0, "batched embed failed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
		      mtl->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0,
	      "batched run failed");
	std::vector<float> blog_cpu(2u * V), blog_mtl(2u * V);
	CHECK(cpu->final_norm_and_lm_head(2u, false, blog_cpu.data()) == 0 &&
		      mtl->final_norm_and_lm_head(2u, false, blog_mtl.data()) == 0,
	      "batched head failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	CHECK(max_abs_diff(blog_mtl, blog_cpu) < 1e-4f,
	      "llama batched null-capture diff=" + std::to_string(max_abs_diff(blog_mtl, blog_cpu)));

	std::printf("[PASS] test_dense_llama_steering_metal_vs_cpu\n");
}

/* ------------------------------------------------------------------------ */
/* Test 2: 2-stream mHC + PLE + MoE (qwen4exp) steering & disable_lookup    */
/* ------------------------------------------------------------------------ */

void test_qwen4exp_mhc_ple_moe_steering_and_disable_lookup()
{
	ScopedTempDir tmp("cinder_scope_steer_metal_qwen4exp");
	const std::string model_path = (tmp.path() / "qwen4exp.gguf").string();
	CHECK(!write_qwen4exp_ple_gguf(model_path, 303u).empty(), "write_qwen4exp_ple_gguf failed");

	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(model_path, store, &err) == 0 && store != nullptr, "open_model_store failed");
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config failed");
	CHECK(cfg.has_ple() && cfg.hc_mult == 2u && cfg.is_moe(), "fixture must have PLE, hc_mult==2, MoE");

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "backend creation failed");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load failed");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl load failed");
	CHECK(cpu->alloc_state_slots(64u, 2u) == 0 && mtl->alloc_state_slots(64u, 2u) == 0,
	      "alloc_state_slots failed");

	const uint32_t D = cfg.d_model;
	const uint32_t V = cfg.vocab_size;
	const std::vector<int32_t> prompt = {5, 11, 17, 23};

	auto run_slot = [&](ComputeBackend &be,
			    const scope::ScopePlan *plan,
			    scope::ScopeStepCapture *cap,
			    std::vector<float> &logits_out) {
		be.reset_slot(0u);
		const BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(be.reserve_batch_kv_blocks(&bi, 1u) == 0, "reserve failed");
		be.scope_capability()->set_scope_context(plan, cap);
		CHECK(be.set_ple_tokens_slot(0u, prompt.data(), 0u,
					     static_cast<uint32_t>(prompt.size())) == 0,
		      "set_ple_tokens_slot failed");
		CHECK(be.embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0, "embed failed");
		CHECK(be.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
					      static_cast<uint32_t>(prompt.size())) == 0,
		      "run_layer_range_slot failed");
		logits_out.resize(V);
		CHECK(be.final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
						logits_out.data()) == 0,
		      "final_norm_and_lm_head failed");
		be.scope_capability()->set_scope_context(nullptr, nullptr);
	};

	std::vector<float> base_cpu, base_mtl;
	run_slot(*cpu, nullptr, nullptr, base_cpu);
	run_slot(*mtl, nullptr, nullptr, base_mtl);
	CHECK(max_abs_diff(base_mtl, base_cpu) < 1e-4f, "qwen4exp baseline parity failed");

	/* 1. hc_mult == 2 steering parity (capture + null-capture) */
	scope::ScopePlan steer_plan;
	steer_plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	steer_plan.lens_layers = {0u, 1u};
	scope::SteerOp mhc_op;
	mhc_op.layer        = 0u;
	mhc_op.remove_basis = make_orthonormal_basis(D, 2u, 404u);
	mhc_op.add_vec.assign(D, 0.0f);
	mhc_op.add_vec[1] = 2.0f;
	mhc_op.add_vec[9] = -1.5f;
	steer_plan.steer_ops.push_back(mhc_op);

	scope::ScopeStepCapture cap_cpu, cap_mtl;
	std::vector<float> steer_cpu, steer_mtl, steer_null_mtl;
	run_slot(*cpu, &steer_plan, &cap_cpu, steer_cpu);
	run_slot(*mtl, &steer_plan, &cap_mtl, steer_mtl);
	CHECK(max_abs_diff(steer_mtl, base_mtl) > 1e-3f, "qwen4exp steering must change logits");
	CHECK(max_abs_diff(steer_mtl, steer_cpu) < 1e-4f,
	      "qwen4exp steered logits diff=" + std::to_string(max_abs_diff(steer_mtl, steer_cpu)));
	check_captures_match("qwen4exp_steered_capture", cap_mtl, cap_cpu);

	scope::ScopePlan steer_null_plan;
	steer_null_plan.steer_ops = steer_plan.steer_ops;
	run_slot(*mtl, &steer_null_plan, nullptr, steer_null_mtl);
	CHECK(max_abs_diff(steer_null_mtl, steer_cpu) < 1e-4f,
	      "qwen4exp steered null-capture logits diff=" +
		      std::to_string(max_abs_diff(steer_null_mtl, steer_cpu)));

	/* 2. Slot disable_lookup parity */
	scope::ScopePlan dl_plan;
	dl_plan.disable_lookup = true;
	std::vector<float> dl_cpu, dl_mtl;
	run_slot(*cpu, &dl_plan, nullptr, dl_cpu);
	run_slot(*mtl, &dl_plan, nullptr, dl_mtl);
	CHECK(max_abs_diff(dl_mtl, base_mtl) > 1e-3f, "disable_lookup must change PLE logits");
	CHECK(max_abs_diff(dl_mtl, dl_cpu) < 1e-4f,
	      "qwen4exp disable_lookup logits diff=" + std::to_string(max_abs_diff(dl_mtl, dl_cpu)));

	/* 2b. Verify set_ple_tokens_slot with disable_lookup=true does not overwrite PLE history */
	{
		auto seed_and_follow = [&](bool run_dl_middle, std::vector<float> &out_logits) {
			mtl->reset_slot(0u);
			const BatchItem bi{0u, 3u};
			CHECK(mtl->reserve_batch_kv_blocks(&bi, 1u) == 0, "ple slot hist reserve failed");
			const int32_t init_toks[3] = {5, 11, 17};
			mtl->scope_capability()->set_scope_context(nullptr, nullptr);
			CHECK(mtl->set_ple_tokens_slot(0u, init_toks, 0u, 3u) == 0, "init ple slot failed");
			CHECK(mtl->embed_tokens(init_toks, 3u) == 0, "init embed failed");
			CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "init run failed");
			if (run_dl_middle) {
				scope::ScopePlan dl_mid;
				dl_mid.disable_lookup = true;
				const int32_t bogus = 41;
				mtl->scope_capability()->set_scope_context(&dl_mid, nullptr);
				CHECK(mtl->set_ple_tokens_slot(0u, &bogus, 2u, 1u) == 0, "dl ple slot failed");
				mtl->scope_capability()->set_scope_context(nullptr, nullptr);
			}
			const int32_t tok3 = 23;
			CHECK(mtl->set_ple_tokens_slot(0u, &tok3, 3u, 1u) == 0, "step3 ple slot failed");
			CHECK(mtl->embed_tokens(&tok3, 1u) == 0, "step3 embed failed");
			CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 3u, 1u) == 0, "step3 run failed");
			out_logits.resize(V);
			CHECK(mtl->final_norm_and_lm_head(1u, true, out_logits.data()) == 0, "step3 head failed");
		};
		std::vector<float> clean_logits, after_dl_logits;
		seed_and_follow(false, clean_logits);
		seed_and_follow(true, after_dl_logits);
		CHECK(max_abs_diff(clean_logits, after_dl_logits) < 1e-6f,
		      "set_ple_tokens_slot with disable_lookup=true must not overwrite PLE history");
	}

	/* 3. Mixed batched decode: slot 0 lookup ON + steered, slot 1 disable_lookup + null captures */
	auto run_mixed_batch = [&](bool with_captures) {
		cpu->reset_slot(0u);
		cpu->reset_slot(1u);
		mtl->reset_slot(0u);
		mtl->reset_slot(1u);

		/* Seed both slots at pos 0..1 identically with lookup ON */
		const BatchItem seed_items[2] = {{0u, 0u}, {1u, 0u}};
		const int32_t seed_tok0[2] = {5, 5};
		const int32_t seed_tok1[2] = {11, 11};
		CHECK(cpu->reserve_batch_kv_blocks(seed_items, 2u) == 0 &&
			      mtl->reserve_batch_kv_blocks(seed_items, 2u) == 0,
		      "seed reserve failed");
		for (uint32_t p = 0u; p < 2u; p++) {
			const BatchItem step_items[2] = {{0u, p}, {1u, p}};
			const int32_t *toks = (p == 0u) ? seed_tok0 : seed_tok1;
			CHECK(cpu->set_ple_tokens_batched(step_items, toks, 2u) == 0 &&
				      mtl->set_ple_tokens_batched(step_items, toks, 2u) == 0,
			      "seed ple failed");
			CHECK(cpu->embed_tokens(toks, 2u) == 0 && mtl->embed_tokens(toks, 2u) == 0,
			      "seed embed failed");
			CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, step_items, 2u) == 0 &&
				      mtl->run_layer_range_batched(0u, cfg.n_layers, step_items, 2u) == 0,
			      "seed run failed");
		}

		/* Step at pos=2: slot 0 has lookup ON + steer; slot 1 has disable_lookup = true */
		scope::ScopePlan p0, p1;
		if (with_captures) {
			p0.flags = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
			p0.lens_layers = {0u};
			p1.flags = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
			p1.lens_layers = {0u};
		}
		scope::SteerOp bop;
		bop.layer       = 0u;
		bop.only_at_pos = 2;
		bop.add_vec.assign(D, 0.0f);
		bop.add_vec[4] = 2.25f;
		p0.steer_ops.push_back(bop);
		p1.disable_lookup = true;

		const scope::ScopePlan *bplans[2] = {&p0, &p1};
		scope::ScopeStepCapture bcap_cpu[2], bcap_mtl[2];
		scope::ScopeStepCapture *bcaps_cpu[2] = {&bcap_cpu[0], &bcap_cpu[1]};
		scope::ScopeStepCapture *bcaps_mtl[2] = {&bcap_mtl[0], &bcap_mtl[1]};

		cpu->scope_capability()->set_scope_context_batched(
			bplans, with_captures ? bcaps_cpu : nullptr, 2u);
		mtl->scope_capability()->set_scope_context_batched(
			bplans, with_captures ? bcaps_mtl : nullptr, 2u);

		const BatchItem dec_items[2] = {{0u, 2u}, {1u, 2u}};
		const int32_t dec_toks[2] = {17, 39};
		CHECK(cpu->set_ple_tokens_batched(dec_items, dec_toks, 2u) == 0 &&
			      mtl->set_ple_tokens_batched(dec_items, dec_toks, 2u) == 0,
		      "mixed ple failed");
		CHECK(cpu->embed_tokens(dec_toks, 2u) == 0 && mtl->embed_tokens(dec_toks, 2u) == 0,
		      "mixed embed failed");
		CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, dec_items, 2u) == 0 &&
			      mtl->run_layer_range_batched(0u, cfg.n_layers, dec_items, 2u) == 0,
		      "mixed run failed");
		std::vector<float> log_cpu(2u * V), log_mtl(2u * V);
		CHECK(cpu->final_norm_and_lm_head(2u, false, log_cpu.data()) == 0 &&
			      mtl->final_norm_and_lm_head(2u, false, log_mtl.data()) == 0,
		      "mixed head failed");
		cpu->scope_capability()->set_scope_context(nullptr, nullptr);
		mtl->scope_capability()->set_scope_context(nullptr, nullptr);

		CHECK(max_abs_diff(log_mtl, log_cpu) < 1e-4f,
		      std::string("mixed batched ") + (with_captures ? "captured" : "nullcap") +
			      " logits diff=" + std::to_string(max_abs_diff(log_mtl, log_cpu)));
		if (with_captures) {
			check_captures_match("qwen4exp_mixed_batch_0", bcap_mtl[0], bcap_cpu[0]);
			check_captures_match("qwen4exp_mixed_batch_1", bcap_mtl[1], bcap_cpu[1]);
		}

		/*
		 * Verify slot 1 PLE token history at pos=2 was NOT overwritten by tok=39
		 * during disable_lookup: next step at pos=3 (lookup ON) has ngram covering pos=2.
		 */
		const BatchItem next_items[2] = {{0u, 3u}, {1u, 3u}};
		const int32_t next_toks[2] = {23, 23};
		CHECK(cpu->set_ple_tokens_batched(next_items, next_toks, 2u) == 0 &&
			      mtl->set_ple_tokens_batched(next_items, next_toks, 2u) == 0,
		      "post-dl ple failed");
		CHECK(cpu->embed_tokens(next_toks, 2u) == 0 && mtl->embed_tokens(next_toks, 2u) == 0,
		      "post-dl embed failed");
		CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, next_items, 2u) == 0 &&
			      mtl->run_layer_range_batched(0u, cfg.n_layers, next_items, 2u) == 0,
		      "post-dl run failed");
		std::vector<float> post_cpu(2u * V), post_mtl(2u * V);
		CHECK(cpu->final_norm_and_lm_head(2u, false, post_cpu.data()) == 0 &&
			      mtl->final_norm_and_lm_head(2u, false, post_mtl.data()) == 0,
		      "post-dl head failed");
		CHECK(max_abs_diff(post_mtl, post_cpu) < 1e-4f,
		      "post disable_lookup PLE history parity diff=" +
			      std::to_string(max_abs_diff(post_mtl, post_cpu)));
	};
	run_mixed_batch(false);
	run_mixed_batch(true);

	/* 4. Split-MoE steering parity (slot and batched, with capture & null capture) */
	ScopedSharedBuf shared_cpu, shared_mtl;
	CHECK(shared_cpu.init(64u * 1024u) && shared_mtl.init(64u * 1024u), "shared init failed");

	scope::ScopePlan split_plan;
	split_plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	split_plan.lens_layers = {0u, 1u};
	scope::SteerOp sop1;
	sop1.layer        = 1u;
	sop1.only_at_pos  = 1;
	sop1.remove_basis = make_orthonormal_basis(D, 2u, 505u);
	sop1.add_vec.assign(D, 0.0f);
	sop1.add_vec[7] = -1.75f;
	split_plan.steer_ops = {mhc_op, sop1};

	auto run_split_slot = [&](bool with_cap) {
		cpu->reset_slot(0u);
		mtl->reset_slot(0u);
		const BatchItem bi{0u, 1u};
		CHECK(cpu->reserve_batch_kv_blocks(&bi, 1u) == 0 &&
			      mtl->reserve_batch_kv_blocks(&bi, 1u) == 0,
		      "split slot reserve failed");
		scope::ScopeStepCapture scpu, smtl;
		scope::ScopePlan p = split_plan;
		if (!with_cap) {
			p.flags = 0u;
			p.lens_layers.clear();
		}
		cpu->scope_capability()->set_scope_context(&p, with_cap ? &scpu : nullptr);
		mtl->scope_capability()->set_scope_context(&p, with_cap ? &smtl : nullptr);
		const int32_t toks[2] = {5, 11};
		CHECK(cpu->set_ple_tokens_slot(0u, toks, 0u, 2u) == 0 &&
			      mtl->set_ple_tokens_slot(0u, toks, 0u, 2u) == 0,
		      "split slot ple failed");
		CHECK(cpu->embed_tokens(toks, 2u) == 0 && mtl->embed_tokens(toks, 2u) == 0,
		      "split slot embed failed");
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			uint32_t rc_cpu = 0u, rc_mtl = 0u;
			CHECK(cpu->run_layer_split_moe_begin_slot(l, 0u, 0u, 2u, cfg.n_experts, cfg.n_experts,
								  shared_cpu.buf(), 0u, 4096u, true, &rc_cpu) == 0 &&
				      mtl->run_layer_split_moe_begin_slot(l, 0u, 0u, 2u, cfg.n_experts, cfg.n_experts,
									  shared_mtl.buf(), 0u, 4096u, true, &rc_mtl) == 0,
			      "split slot begin failed");
			CHECK(cpu->run_layer_split_moe_local(l, 2u) == 0 &&
				      mtl->run_layer_split_moe_local(l, 2u) == 0,
			      "split slot local failed");
			CHECK(cpu->run_layer_split_moe_finish(l, 2u, shared_cpu.buf(), 8192u, false, true) == 0 &&
				      mtl->run_layer_split_moe_finish(l, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
			      "split slot finish failed");
		}
		std::vector<float> lc(V), lm(V);
		CHECK(cpu->final_norm_and_lm_head(2u, true, lc.data()) == 0 &&
			      mtl->final_norm_and_lm_head(2u, true, lm.data()) == 0,
		      "split slot head failed");
		cpu->scope_capability()->set_scope_context(nullptr, nullptr);
		mtl->scope_capability()->set_scope_context(nullptr, nullptr);
		CHECK(max_abs_diff(lm, lc) < 1e-4f,
		      "qwen4exp split slot steered logits diff=" + std::to_string(max_abs_diff(lm, lc)));
		if (with_cap)
			check_captures_match("qwen4exp_split_slot", smtl, scpu);
	};
	run_split_slot(true);
	run_split_slot(false);

	/* Split-MoE batched steering parity with null captures + disable_lookup */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	const BatchItem sbitems[2] = {{0u, 0u}, {1u, 0u}};
	const int32_t sbtoks[2] = {8, 14};
	CHECK(cpu->reserve_batch_kv_blocks(sbitems, 2u) == 0 &&
		      mtl->reserve_batch_kv_blocks(sbitems, 2u) == 0,
	      "split batch reserve failed");
	scope::ScopePlan sb_p0;
	sb_p0.steer_ops.push_back(mhc_op);
	scope::ScopePlan sb_p1;
	sb_p1.disable_lookup = true;
	scope::SteerOp sb_op1 = sop1;
	sb_op1.only_at_pos = 0;
	sb_p1.steer_ops.push_back(sb_op1);
	const scope::ScopePlan *sb_plans[2] = {&sb_p0, &sb_p1};
	cpu->scope_capability()->set_scope_context_batched(sb_plans, nullptr, 2u);
	mtl->scope_capability()->set_scope_context_batched(sb_plans, nullptr, 2u);
	CHECK(cpu->set_ple_tokens_batched(sbitems, sbtoks, 2u) == 0 &&
		      mtl->set_ple_tokens_batched(sbitems, sbtoks, 2u) == 0,
	      "split batch ple failed");
	CHECK(cpu->embed_tokens(sbtoks, 2u) == 0 && mtl->embed_tokens(sbtoks, 2u) == 0,
	      "split batch embed failed");
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		uint32_t rc_cpu = 0u, rc_mtl = 0u;
		CHECK(cpu->run_layer_split_moe_begin_batched(l, sbitems, 2u, cfg.n_experts, cfg.n_experts,
							     shared_cpu.buf(), 0u, 4096u, true, &rc_cpu) == 0 &&
			      mtl->run_layer_split_moe_begin_batched(l, sbitems, 2u, cfg.n_experts, cfg.n_experts,
								     shared_mtl.buf(), 0u, 4096u, true, &rc_mtl) == 0,
		      "split batch begin failed");
		CHECK(cpu->run_layer_split_moe_local(l, 2u) == 0 &&
			      mtl->run_layer_split_moe_local(l, 2u) == 0,
		      "split batch local failed");
		CHECK(cpu->run_layer_split_moe_finish(l, 2u, shared_cpu.buf(), 8192u, false, true) == 0 &&
			      mtl->run_layer_split_moe_finish(l, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
		      "split batch finish failed");
	}
	std::vector<float> sbl_cpu(2u * V), sbl_mtl(2u * V);
	CHECK(cpu->final_norm_and_lm_head(2u, false, sbl_cpu.data()) == 0 &&
		      mtl->final_norm_and_lm_head(2u, false, sbl_mtl.data()) == 0,
	      "split batch head failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	CHECK(max_abs_diff(sbl_mtl, sbl_cpu) < 1e-4f,
	      "qwen4exp split batch null-capture logits diff=" +
		      std::to_string(max_abs_diff(sbl_mtl, sbl_cpu)));

	std::printf("[PASS] test_qwen4exp_mhc_ple_moe_steering_and_disable_lookup\n");
}

/* ------------------------------------------------------------------------ */
/* Test 3: Inkling-2 visit steering + only_at_pos + null-capture batched    */
/* ------------------------------------------------------------------------ */

void test_inkling2_steering_metal_vs_cpu()
{
	ScopedTempDir tmp("cinder_scope_steer_metal_ink2");
	const std::string model_path = (tmp.path() / "inkling2.gguf").string();
	CHECK(!ink2_synth::write_model(model_path, 707u).empty(), "ink2_synth::write_model failed");

	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(model_path, store, &err) == 0 && store != nullptr, "open_model_store failed");
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config failed");

	auto cpu = create_inkling2_cpu_backend();
	auto mtl = create_inkling2_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "inkling2 backend creation failed");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load ink2 failed");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl load ink2 failed");
	CHECK(cpu->alloc_state_slots(64u, 2u) == 0 && mtl->alloc_state_slots(64u, 2u) == 0,
	      "alloc_state_slots ink2 failed");

	const uint32_t D = cfg.d_model;
	const uint32_t V = cfg.vocab_size;
	const uint32_t NV = cfg.inkling2.n_visits(cfg.n_layers);
	const std::vector<int32_t> prompt = {2, 5, 9};

	auto run_slot = [&](ComputeBackend &be,
			    const scope::ScopePlan *plan,
			    scope::ScopeStepCapture *cap,
			    std::vector<float> &logits_out) {
		be.reset_slot(0u);
		const BatchItem bi{0u, static_cast<uint32_t>(prompt.size() - 1u)};
		CHECK(be.reserve_batch_kv_blocks(&bi, 1u) == 0, "ink2 reserve failed");
		be.scope_capability()->set_scope_context(plan, cap);
		CHECK(be.embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0, "ink2 embed failed");
		CHECK(be.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
					      static_cast<uint32_t>(prompt.size())) == 0,
		      "ink2 run failed");
		logits_out.resize(V);
		CHECK(be.final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true,
						logits_out.data()) == 0,
		      "ink2 head failed");
		be.scope_capability()->set_scope_context(nullptr, nullptr);
	};

	std::vector<float> base_cpu, base_mtl;
	run_slot(*cpu, nullptr, nullptr, base_cpu);
	run_slot(*mtl, nullptr, nullptr, base_mtl);
	CHECK(max_abs_diff(base_mtl, base_cpu) < 1e-4f, "ink2 baseline parity failed");

	/* Visit steering + capture & null-capture + only_at_pos */
	scope::ScopePlan plan;
	plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, 1u, NV - 1u};

	scope::SteerOp vop0;
	vop0.layer        = 0u;
	vop0.remove_basis = make_orthonormal_basis(D, 2u, 808u);
	vop0.add_vec.assign(D, 0.0f);
	vop0.add_vec[2] = 2.0f;

	scope::SteerOp vop1;
	vop1.layer       = 1u;
	vop1.only_at_pos = static_cast<int64_t>(prompt.size() - 1u);
	vop1.add_vec.assign(D, 0.0f);
	vop1.add_vec[5] = -1.25f;
	plan.steer_ops = {vop0, vop1};

	scope::ScopeStepCapture cap_cpu, cap_mtl;
	std::vector<float> steer_cpu, steer_mtl, fast_mtl;
	run_slot(*cpu, &plan, &cap_cpu, steer_cpu);
	run_slot(*mtl, &plan, &cap_mtl, steer_mtl);
	CHECK(max_abs_diff(steer_mtl, base_mtl) > 1e-3f, "ink2 steering must alter logits");
	CHECK(max_abs_diff(steer_mtl, steer_cpu) < 1e-4f,
	      "ink2 steered logits diff=" + std::to_string(max_abs_diff(steer_mtl, steer_cpu)));
	check_captures_match("ink2_steered_capture", cap_mtl, cap_cpu);

	scope::ScopePlan fast_plan;
	fast_plan.steer_ops = plan.steer_ops;
	run_slot(*mtl, &fast_plan, nullptr, fast_mtl);
	CHECK(max_abs_diff(fast_mtl, steer_cpu) < 1e-4f,
	      "ink2 steered null-capture logits diff=" + std::to_string(max_abs_diff(fast_mtl, steer_cpu)));

	scope::ScopePlan miss_plan;
	scope::SteerOp miss_op = vop0;
	miss_op.only_at_pos = 99;
	miss_plan.steer_ops.push_back(miss_op);
	std::vector<float> miss_mtl;
	run_slot(*mtl, &miss_plan, nullptr, miss_mtl);
	CHECK(max_abs_diff(miss_mtl, base_mtl) < 1e-5f, "ink2 only_at_pos miss must match baseline");

	/* Null-capture batched parity (slot 0 steered, slot 1 only_at_pos miss) */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	const BatchItem bitems[2] = {{0u, 0u}, {1u, 0u}};
	const int32_t btoks[2] = {4, 7};
	CHECK(cpu->reserve_batch_kv_blocks(bitems, 2u) == 0 &&
		      mtl->reserve_batch_kv_blocks(bitems, 2u) == 0,
	      "ink2 batch reserve failed");
	scope::ScopePlan bp0;
	scope::SteerOp bop0 = vop0;
	bop0.only_at_pos = 0;
	bp0.steer_ops.push_back(bop0);
	const scope::ScopePlan *bplans[2] = {&bp0, &miss_plan};
	cpu->scope_capability()->set_scope_context_batched(bplans, nullptr, 2u);
	mtl->scope_capability()->set_scope_context_batched(bplans, nullptr, 2u);
	CHECK(cpu->embed_tokens(btoks, 2u) == 0 && mtl->embed_tokens(btoks, 2u) == 0, "ink2 batch embed failed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
		      mtl->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0,
	      "ink2 batch run failed");
	std::vector<float> blog_cpu(2u * V), blog_mtl(2u * V);
	CHECK(cpu->final_norm_and_lm_head(2u, false, blog_cpu.data()) == 0 &&
		      mtl->final_norm_and_lm_head(2u, false, blog_mtl.data()) == 0,
	      "ink2 batch head failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	CHECK(max_abs_diff(blog_mtl, blog_cpu) < 1e-4f,
	      "ink2 batched null-capture logits diff=" + std::to_string(max_abs_diff(blog_mtl, blog_cpu)));

	/* Mixed capture batched parity (slot 0 captured+steered, slot 1 null-capture+steered) */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	CHECK(cpu->reserve_batch_kv_blocks(bitems, 2u) == 0 &&
		      mtl->reserve_batch_kv_blocks(bitems, 2u) == 0,
	      "ink2 mixed reserve failed");
	scope::ScopePlan mp0 = plan;
	mp0.steer_ops = {bop0};
	scope::ScopePlan mp1;
	scope::SteerOp bop1 = vop1;
	bop1.only_at_pos = 0;
	mp1.steer_ops.push_back(bop1);
	const scope::ScopePlan *mplans[2] = {&mp0, &mp1};
	scope::ScopeStepCapture mcap_cpu0, mcap_mtl0;
	scope::ScopeStepCapture *mcaps_cpu[2] = {&mcap_cpu0, nullptr};
	scope::ScopeStepCapture *mcaps_mtl[2] = {&mcap_mtl0, nullptr};
	cpu->scope_capability()->set_scope_context_batched(mplans, mcaps_cpu, 2u);
	mtl->scope_capability()->set_scope_context_batched(mplans, mcaps_mtl, 2u);
	CHECK(cpu->embed_tokens(btoks, 2u) == 0 && mtl->embed_tokens(btoks, 2u) == 0, "ink2 mixed embed failed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
		      mtl->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0,
	      "ink2 mixed run failed");
	std::vector<float> mlog_cpu(2u * V), mlog_mtl(2u * V);
	CHECK(cpu->final_norm_and_lm_head(2u, false, mlog_cpu.data()) == 0 &&
		      mtl->final_norm_and_lm_head(2u, false, mlog_mtl.data()) == 0,
	      "ink2 mixed head failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	CHECK(max_abs_diff(mlog_mtl, mlog_cpu) < 1e-4f,
	      "ink2 mixed capture+nullcap batched logits diff=" +
		      std::to_string(max_abs_diff(mlog_mtl, mlog_cpu)));
	check_captures_match("ink2_mixed_batch_0", mcap_mtl0, mcap_cpu0);

	/* Split-MoE visit steering parity (slot & batched, with capture & null capture) */
	ScopedSharedBuf shared_cpu, shared_mtl;
	CHECK(shared_cpu.init(64u * 1024u) && shared_mtl.init(64u * 1024u), "ink2 shared init failed");

	cpu->reset_slot(0u);
	mtl->reset_slot(0u);
	const BatchItem sbi{0u, 1u};
	CHECK(cpu->reserve_batch_kv_blocks(&sbi, 1u) == 0 &&
		      mtl->reserve_batch_kv_blocks(&sbi, 1u) == 0,
	      "ink2 split slot reserve failed");
	scope::ScopeStepCapture scpu, smtl;
	cpu->scope_capability()->set_scope_context(&plan, &scpu);
	mtl->scope_capability()->set_scope_context(&plan, &smtl);
	const int32_t stoks[2] = {3, 7};
	CHECK(cpu->embed_tokens(stoks, 2u) == 0 && mtl->embed_tokens(stoks, 2u) == 0, "ink2 split embed failed");
	for (uint32_t v = 0u; v < NV; v++) {
		uint32_t rc_cpu = 0u, rc_mtl = 0u;
		CHECK(cpu->run_layer_split_moe_begin_slot(v, 0u, 1u, 2u, cfg.n_experts, cfg.n_experts,
							  shared_cpu.buf(), 0u, 4096u, true, &rc_cpu) == 0 &&
			      mtl->run_layer_split_moe_begin_slot(v, 0u, 1u, 2u, cfg.n_experts, cfg.n_experts,
								  shared_mtl.buf(), 0u, 4096u, true, &rc_mtl) == 0,
		      "ink2 split begin failed");
		CHECK(cpu->run_layer_split_moe_local(v, 2u) == 0 &&
			      mtl->run_layer_split_moe_local(v, 2u) == 0,
		      "ink2 split local failed");
		CHECK(cpu->run_layer_split_moe_finish(v, 2u, shared_cpu.buf(), 8192u, false, true) == 0 &&
			      mtl->run_layer_split_moe_finish(v, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
		      "ink2 split finish failed");
	}
	std::vector<float> sl_cpu(V), sl_mtl(V);
	CHECK(cpu->final_norm_and_lm_head(2u, true, sl_cpu.data()) == 0 &&
		      mtl->final_norm_and_lm_head(2u, true, sl_mtl.data()) == 0,
	      "ink2 split head failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	CHECK(max_abs_diff(sl_mtl, sl_cpu) < 1e-4f,
	      "ink2 split slot logits diff=" + std::to_string(max_abs_diff(sl_mtl, sl_cpu)));
	check_captures_match("ink2_split_slot", smtl, scpu);

	/* Split-MoE batched with null captures */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	CHECK(cpu->reserve_batch_kv_blocks(bitems, 2u) == 0 &&
		      mtl->reserve_batch_kv_blocks(bitems, 2u) == 0,
	      "ink2 split batch reserve failed");
	cpu->scope_capability()->set_scope_context_batched(mplans, nullptr, 2u);
	mtl->scope_capability()->set_scope_context_batched(mplans, nullptr, 2u);
	CHECK(cpu->embed_tokens(stoks, 2u) == 0 && mtl->embed_tokens(stoks, 2u) == 0, "ink2 split batch embed failed");
	for (uint32_t v = 0u; v < NV; v++) {
		uint32_t rc_cpu = 0u, rc_mtl = 0u;
		CHECK(cpu->run_layer_split_moe_begin_batched(v, bitems, 2u, cfg.n_experts, cfg.n_experts,
							     shared_cpu.buf(), 0u, 4096u, true, &rc_cpu) == 0 &&
			      mtl->run_layer_split_moe_begin_batched(v, bitems, 2u, cfg.n_experts, cfg.n_experts,
								     shared_mtl.buf(), 0u, 4096u, true, &rc_mtl) == 0,
		      "ink2 split batch begin failed");
		CHECK(cpu->run_layer_split_moe_local(v, 2u) == 0 &&
			      mtl->run_layer_split_moe_local(v, 2u) == 0,
		      "ink2 split batch local failed");
		CHECK(cpu->run_layer_split_moe_finish(v, 2u, shared_cpu.buf(), 8192u, false, true) == 0 &&
			      mtl->run_layer_split_moe_finish(v, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
		      "ink2 split batch finish failed");
	}
	std::vector<float> sbl_cpu(2u * V), sbl_mtl(2u * V);
	CHECK(cpu->final_norm_and_lm_head(2u, false, sbl_cpu.data()) == 0 &&
		      mtl->final_norm_and_lm_head(2u, false, sbl_mtl.data()) == 0,
	      "ink2 split batch head failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	CHECK(max_rel_diff(sbl_mtl, sbl_cpu) < 1e-4f,
	      "ink2 split batch null-capture logits rel_diff=" +
		      std::to_string(max_rel_diff(sbl_mtl, sbl_cpu)));

	std::printf("[PASS] test_inkling2_steering_metal_vs_cpu\n");
}

} /* namespace */

int main()
{
	test_dense_llama_steering_metal_vs_cpu();
	test_qwen4exp_mhc_ple_moe_steering_and_disable_lookup();
	test_inkling2_steering_metal_vs_cpu();

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_scope_steer_metal: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_engine_scope_steer_metal: all tests passed\n");
	return 0;
}
