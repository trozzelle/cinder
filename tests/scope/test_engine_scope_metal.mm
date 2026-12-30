/*
 * Cinder Scope: tests/test_engine_scope_metal.mm
 *
 * Apple Silicon Metal 4 vs CPU reference oracle parity tests for Wave 2
 * mechanistic telemetry capture (cinder::scope):
 *   - Standard dense model (Llama): decode, multi-token prefill, 2-slot batched
 *     decode (including mixed traced/untraced batch), untraced zero-overhead check,
 *     collapse_hc_hidden, project_hidden_to_logits (single & batched), and
 *     compute_step_lens_rows(), plus non-mutation of hidden/KV state.
 *   - Standard MoE model (qwen35moe): direct run_layer_range_slot (decode &
 *     n_tokens >= 8 grouped MoE path) and split-MoE (begin_slot/begin_batched,
 *     local, finish) parity on expert_ids, expert_shares, writes, shares, lens.
 *   - 2-stream mHC model (qwen4exp): write_k, read_k, reads, writes, shares,
 *     expert_ids, expert_shares, lens_hidden, non-GLM-5 hc_head collapse, and
 *     direct lm_head projection without output_norm.
 *   - GLM-5.3-Flash model (glm5_next): generalized mHC read shares, first_k_dense_replace
 *     MoE routing, writes, shares, lens_hidden, mean collapse + output_norm projection.
 *   - Inkling-2 model (inkling2_loop): decode, prefill, 2-slot batched decode,
 *     split-MoE (begin_slot/begin_batched, local, finish) parity on writes, shares,
 *     read_k/reads, expert_ids/expert_shares, lens_hidden/lens_captured,
 *     collapse_hc_hidden, and project_hidden_to_logits (with softcap).
 *   - End-to-end DualGpuEngine (ExecMode::SingleMetal) traced vs untraced greedy
 *     token identity and live ScopeTokenEvent parity against SingleCpu.
 *   - Error-path checks (-ENOTSUP without head or experts_only, -EINVAL on null/0-row).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "quant/ggml_dequant.h"
#include "core/glm5_model.h"
#include "harness/inkling2_synth.h"
#include "base/json.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"
#include "runtime/session/scope_lens_exec.h"
#include "core/scope_types.h"
#include "scope/scope_fit.h"
#include "scope/scope_jobs.h"
#include "scope/store/scope_store.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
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
	explicit ScopedTempDir(fs::path dir) : dir_(std::move(dir))
	{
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

/* ------------------------------------------------------------------------ */
/* Shared numeric comparison helpers                                        */
/* ------------------------------------------------------------------------ */

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return INFINITY;
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); i++) {
		const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
		m = std::isfinite(d) ? std::max(m, d) : INFINITY;
	}
	return m;
}

double max_rel_diff(const std::vector<float> &got, const std::vector<float> &ref)
{
	if (got.size() != ref.size())
		return INFINITY;
	double m = 0.0, rmax = 1.0;
	for (size_t i = 0u; i < got.size(); i++) {
		const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
		m    = std::isfinite(d) ? std::max(m, d) : INFINITY;
		rmax = std::max(rmax, std::fabs(static_cast<double>(ref[i])));
	}
	return m / rmax;
}

void check_captures_match(const char *label,
			  const scope::ScopeStepCapture &got,
			  const scope::ScopeStepCapture &ref,
			  double tol = 1e-3,
			  uint8_t max_share_diff = 1u)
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
	CHECK(got.expert_shares.size() == ref.expert_shares.size(),
	      std::string(label) + ": expert_shares size mismatch");
	for (size_t i = 0u; i < got.expert_shares.size(); i++) {
		const int diff = std::abs(static_cast<int>(got.expert_shares[i]) -
					  static_cast<int>(ref.expert_shares[i]));
		CHECK(diff <= static_cast<int>(max_share_diff),
		      std::string(label) + ": expert_shares diff=" + std::to_string(diff));
	}

	CHECK(got.lens_captured == ref.lens_captured, std::string(label) + ": lens_captured mismatch");
	CHECK(got.lens_hidden.size() == ref.lens_hidden.size(),
	      std::string(label) + ": lens_hidden size mismatch");
	CHECK(max_rel_diff(got.lens_hidden, ref.lens_hidden) < tol,
	      std::string(label) + ": lens_hidden rel_diff=" +
		      std::to_string(max_rel_diff(got.lens_hidden, ref.lens_hidden)));
}

/* ------------------------------------------------------------------------ */
/* Synthetic GGUF builders (Llama, qwen35moe, qwen4exp)                     */
/* ------------------------------------------------------------------------ */

class ScopeGgufWriter {
public:
	void u32(const std::string &k, uint32_t v) { scalar(k, 4u, &v, 4u); }
	void f32(const std::string &k, float v) { scalar(k, 6u, &v, 4u); }
	void boolean(const std::string &k, bool v)
	{
		uint8_t b = v ? 1u : 0u;
		scalar(k, 7u, &b, 1u);
	}
	void str(const std::string &k, const std::string &s)
	{
		Kv e{k, 8u, {}};
		app64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void u32_arr(const std::string &k, const std::vector<uint32_t> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 4u);
		app64(e.raw, v.size());
		for (uint32_t x : v)
			app32(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void u64_arr(const std::string &k, const std::vector<uint64_t> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 10u);
		app64(e.raw, v.size());
		for (uint64_t x : v)
			app64(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		Kv e{k, 9u, {}};
		app32(e.raw, 8u);
		app64(e.raw, v.size());
		for (const auto &s : v) {
			app64(e.raw, s.size());
			e.raw.insert(e.raw.end(), s.begin(), s.end());
		}
		kvs_.push_back(std::move(e));
	}
	void tensor(const std::string &name, std::vector<uint64_t> dims, uint32_t type,
		    std::vector<uint8_t> bytes)
	{
		tensors_.push_back({name, std::move(dims), type, std::move(bytes)});
	}
	bool write(const std::string &path) const
	{
		std::vector<uint8_t> h{'G', 'G', 'U', 'F'};
		app32(h, 3u);
		app64(h, tensors_.size());
		app64(h, kvs_.size());
		for (const auto &kv : kvs_) {
			app64(h, kv.key.size());
			h.insert(h.end(), kv.key.begin(), kv.key.end());
			app32(h, kv.type);
			h.insert(h.end(), kv.raw.begin(), kv.raw.end());
		}
		uint64_t off = 0u;
		for (const auto &t : tensors_) {
			app64(h, t.name.size());
			h.insert(h.end(), t.name.begin(), t.name.end());
			app32(h, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				app64(h, d);
			app32(h, t.type);
			app64(h, off);
			off = (off + t.bytes.size() + 31u) & ~uint64_t(31u);
		}
		while (h.size() % 32u)
			h.push_back(0u);
		std::ofstream f(path, std::ios::binary);
		f.write(reinterpret_cast<const char *>(h.data()), static_cast<std::streamsize>(h.size()));
		for (const auto &t : tensors_) {
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
			const size_t pad = ((t.bytes.size() + 31u) & ~size_t(31u)) - t.bytes.size();
			const uint8_t z[32]{};
			f.write(reinterpret_cast<const char *>(z), static_cast<std::streamsize>(pad));
		}
		return f.good();
	}

private:
	struct Kv {
		std::string key;
		uint32_t type;
		std::vector<uint8_t> raw;
	};
	struct T {
		std::string name;
		std::vector<uint64_t> dims;
		uint32_t type;
		std::vector<uint8_t> bytes;
	};
	static void app32(std::vector<uint8_t> &b, uint32_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 4);
	}
	static void app64(std::vector<uint8_t> &b, uint64_t v)
	{
		const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
		b.insert(b.end(), p, p + 8);
	}
	void scalar(const std::string &k, uint32_t type, const void *v, size_t n)
	{
		Kv e{k, type, std::vector<uint8_t>(n)};
		std::memcpy(e.raw.data(), v, n);
		kvs_.push_back(std::move(e));
	}
	std::vector<Kv> kvs_;
	std::vector<T> tensors_;
};

std::vector<float> rand_f32(std::mt19937 &rng, size_t n, float amp)
{
	std::uniform_real_distribution<float> u(-amp, amp);
	std::vector<float> v(n);
	for (float &x : v)
		x = u(rng);
	return v;
}

std::vector<float> norm_f32(std::mt19937 &rng, size_t n)
{
	std::uniform_real_distribution<float> u(0.85f, 1.15f);
	std::vector<float> v(n);
	for (float &x : v)
		x = u(rng);
	return v;
}

template <typename Writer>
void add_f32_tensor(Writer &w,
		    const std::string &name,
		    std::vector<uint64_t> dims,
		    const std::vector<float> &vals)
{
	std::vector<uint8_t> raw(vals.size() * sizeof(float));
	std::memcpy(raw.data(), vals.data(), raw.size());
	w.tensor(name, std::move(dims), ink2_synth::kTypeF32, std::move(raw));
}

std::vector<std::string> make_vocab(uint32_t V)
{
	std::vector<std::string> v(V);
	for (uint32_t i = 0u; i < V; i++)
		v[i] = "t" + std::to_string(i);
	return v;
}

std::string write_mini_llama_gguf(const std::string &path, uint32_t seed)
{
	constexpr uint32_t kL = 3u, kD = 32u, kH = 4u, kHkv = 2u, kFf = 64u, kV = 32u;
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
	w.str_arr("tokenizer.ggml.tokens", make_vocab(kV));
	w.u32("tokenizer.ggml.bos_token_id", 1u);
	w.u32("tokenizer.ggml.eos_token_id", 2u);

	std::mt19937 rng(seed);
	add_f32_tensor(w, "token_embd.weight", {kD, kV}, rand_f32(rng, static_cast<size_t>(kD) * kV, 0.25f));
	add_f32_tensor(w, "output_norm.weight", {kD}, norm_f32(rng, kD));
	add_f32_tensor(w, "output.weight", {kD, kV}, rand_f32(rng, static_cast<size_t>(kD) * kV, 0.25f));

	const uint32_t hd  = kD / kH;
	const uint32_t kvd = kHkv * hd;
	for (uint32_t l = 0u; l < kL; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		add_f32_tensor(w, p + "attn_norm.weight", {kD}, norm_f32(rng, kD));
		add_f32_tensor(w, p + "attn_q.weight", {kD, kD}, rand_f32(rng, static_cast<size_t>(kD) * kD, 0.2f));
		add_f32_tensor(w, p + "attn_k.weight", {kD, kvd}, rand_f32(rng, static_cast<size_t>(kD) * kvd, 0.2f));
		add_f32_tensor(w, p + "attn_v.weight", {kD, kvd}, rand_f32(rng, static_cast<size_t>(kD) * kvd, 0.2f));
		add_f32_tensor(w, p + "attn_output.weight", {kD, kD}, rand_f32(rng, static_cast<size_t>(kD) * kD, 0.2f));
		add_f32_tensor(w, p + "ffn_norm.weight", {kD}, norm_f32(rng, kD));
		add_f32_tensor(w, p + "ffn_gate.weight", {kD, kFf}, rand_f32(rng, static_cast<size_t>(kD) * kFf, 0.2f));
		add_f32_tensor(w, p + "ffn_up.weight", {kD, kFf}, rand_f32(rng, static_cast<size_t>(kD) * kFf, 0.2f));
		add_f32_tensor(w, p + "ffn_down.weight", {kFf, kD}, rand_f32(rng, static_cast<size_t>(kFf) * kD, 0.2f));
	}
	return w.write(path) ? path : "";
}

std::string write_qwen_scope_gguf(const std::string &path, bool with_mhc, uint32_t seed)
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

	ScopeGgufWriter w;
	const std::string a = with_mhc ? "qwen4exp" : "qwen35moe";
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

	if (with_mhc) {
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
	}

	std::mt19937 rng(seed);
	add_f32_tensor(w, "token_embd.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, 0.25f));
	if (with_mhc) {
		const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
		add_f32_tensor(w, "output_hc_norm.weight", {hc_dim}, norm_f32(rng, hc_dim));
		add_f32_tensor(w, "output_hc_down.weight", {hc_dim, hc_lr}, rand_f32(rng, hc_dim * hc_lr, shc));
		add_f32_tensor(w, "output_hc_up.weight", {hc_lr, hc_dim}, rand_f32(rng, hc_lr * hc_dim, 0.15f));
		add_f32_tensor(w, "output.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, s * 2.0f));
		add_f32_tensor(w, "per_layer_token_embd.weight", {ple_hd, ple_rows},
			       rand_f32(rng, ple_hd * ple_rows, 0.25f));
	} else {
		add_f32_tensor(w, "output_norm.weight", {D}, norm_f32(rng, D));
		add_f32_tensor(w, "output.weight", {D, V}, rand_f32(rng, static_cast<size_t>(D) * V, s * 2.0f));
	}

	for (uint32_t l = 0u; l < n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		if (with_mhc) {
			const float shc = 1.0f / std::sqrt(static_cast<float>(hc_dim));
			add_f32_tensor(w, p + "hc_attn_norm.weight", {hc_dim}, norm_f32(rng, hc_dim));
			add_f32_tensor(w, p + "hc_attn_down.weight", {hc_dim, hc_lr}, rand_f32(rng, hc_dim * hc_lr, shc));
			add_f32_tensor(w, p + "hc_attn_up.weight", {hc_lr, hc_dim}, rand_f32(rng, hc_lr * hc_dim, 0.15f));
			add_f32_tensor(w, p + "hc_attn_inject.weight", {hc_dim, hc_mult},
				       rand_f32(rng, hc_dim * hc_mult, shc));
			add_f32_tensor(w, p + "hc_ffn_norm.weight", {hc_dim}, norm_f32(rng, hc_dim));
			add_f32_tensor(w, p + "hc_ffn_down.weight", {hc_dim, hc_lr}, rand_f32(rng, hc_dim * hc_lr, shc));
			add_f32_tensor(w, p + "hc_ffn_up.weight", {hc_lr, hc_dim}, rand_f32(rng, hc_lr * hc_dim, 0.15f));
			add_f32_tensor(w, p + "hc_ffn_inject.weight", {hc_dim, hc_mult},
				       rand_f32(rng, hc_dim * hc_mult, shc));
			if (l == 0u) {
				add_f32_tensor(w, p + "ple_key.weight", {ple_in, hc_dim},
					       rand_f32(rng, ple_in * hc_dim, s));
				add_f32_tensor(w, p + "ple_value.weight", {ple_in, D}, rand_f32(rng, ple_in * D, s));
				add_f32_tensor(w, p + "ple_norm_key.weight", {hc_dim}, norm_f32(rng, hc_dim));
				add_f32_tensor(w, p + "ple_norm_query.weight", {hc_dim}, norm_f32(rng, hc_dim));
				add_f32_tensor(w, p + "ple_norm_conv.weight", {hc_dim}, norm_f32(rng, hc_dim));
				add_f32_tensor(w, p + "ple_conv1d.weight", {ple_ck, hc_dim},
					       rand_f32(rng, ple_ck * hc_dim, 0.25f));
			}
		} else {
			add_f32_tensor(w, p + "attn_norm.weight", {D}, norm_f32(rng, D));
			add_f32_tensor(w, p + "post_attention_norm.weight", {D}, norm_f32(rng, D));
		}

		if (l == 0u) {
			add_f32_tensor(w, p + "attn_qkv.weight", {D, ssm_qkv}, rand_f32(rng, D * ssm_qkv, s));
			add_f32_tensor(w, p + "attn_gate.weight", {D, ssm_in}, rand_f32(rng, D * ssm_in, s));
			add_f32_tensor(w, p + "ssm_alpha.weight", {D, ssm_vh}, rand_f32(rng, D * ssm_vh, s));
			add_f32_tensor(w, p + "ssm_beta.weight", {D, ssm_vh}, rand_f32(rng, D * ssm_vh, s));
			add_f32_tensor(w, p + "ssm_dt.bias", {ssm_vh}, rand_f32(rng, ssm_vh, 0.2f));
			std::vector<float> a_vals(ssm_vh);
			for (uint32_t i = 0u; i < ssm_vh; i++)
				a_vals[i] = -0.35f - 0.15f * static_cast<float>(i);
			add_f32_tensor(w, p + "ssm_a", {ssm_vh}, a_vals);
			add_f32_tensor(w, p + "ssm_conv1d.weight", {conv_k, ssm_qkv},
				       rand_f32(rng, conv_k * ssm_qkv, 0.25f));
			add_f32_tensor(w, p + "ssm_norm.weight", {ssm_vd}, norm_f32(rng, ssm_vd));
			add_f32_tensor(w, p + "ssm_out.weight", {ssm_in, D}, rand_f32(rng, ssm_in * D, s * 2.0f));
		} else {
			add_f32_tensor(w, p + "attn_q_norm.weight", {HD}, norm_f32(rng, HD));
			add_f32_tensor(w, p + "attn_k_norm.weight", {HD}, norm_f32(rng, HD));
			const uint32_t q_out = 2u * NH * HD;
			add_f32_tensor(w, p + "attn_q.weight", {D, q_out}, rand_f32(rng, D * q_out, s));
			add_f32_tensor(w, p + "attn_k.weight", {D, NKV * HD}, rand_f32(rng, D * NKV * HD, s));
			add_f32_tensor(w, p + "attn_v.weight", {D, NKV * HD}, rand_f32(rng, D * NKV * HD, s));
			add_f32_tensor(w, p + "attn_output.weight", {NH * HD, D}, rand_f32(rng, NH * HD * D, s * 2.0f));
			if (with_mhc) {
				add_f32_tensor(w, p + "indexer.q_proj.weight", {D, idx_nh * idx_hd},
					       rand_f32(rng, D * idx_nh * idx_hd, s));
				add_f32_tensor(w, p + "indexer.k_proj.weight", {D, idx_hd}, rand_f32(rng, D * idx_hd, s));
				add_f32_tensor(w, p + "indexer.q_norm.weight", {idx_hd}, norm_f32(rng, idx_hd));
				add_f32_tensor(w, p + "indexer.k_norm.weight", {idx_hd}, norm_f32(rng, idx_hd));
			}
		}

		add_f32_tensor(w, p + "ffn_gate_inp.weight", {D, NE}, rand_f32(rng, D * NE, 0.25f));
		add_f32_tensor(w, p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rand_f32(rng, D * DFF_E * NE, s));
		add_f32_tensor(w, p + "ffn_up_exps.weight", {D, DFF_E, NE}, rand_f32(rng, D * DFF_E * NE, s));
		add_f32_tensor(w, p + "ffn_down_exps.weight", {DFF_E, D, NE}, rand_f32(rng, DFF_E * D * NE, s * 2.0f));
		add_f32_tensor(w, p + "ffn_gate_inp_shexp.weight", {D}, rand_f32(rng, D, 0.2f));
		add_f32_tensor(w, p + "ffn_gate_shexp.weight", {D, DFF_S}, rand_f32(rng, D * DFF_S, s));
		add_f32_tensor(w, p + "ffn_up_shexp.weight", {D, DFF_S}, rand_f32(rng, D * DFF_S, s));
		add_f32_tensor(w, p + "ffn_down_shexp.weight", {DFF_S, D}, rand_f32(rng, DFF_S * D, s * 2.0f));
	}
	return w.write(path) ? path : "";
}

/* ------------------------------------------------------------------------ */
/* Synthetic GLM-5.3-Flash safetensors builder                              */
/* ------------------------------------------------------------------------ */

struct SfTensor {
	std::string           name;
	std::string           dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t>  bytes;
};

void write_sf_f32(std::vector<SfTensor> &ts,
		  const std::string &name,
		  std::vector<uint64_t> shape,
		  const std::vector<float> &vals)
{
	SfTensor t;
	t.name  = name;
	t.dtype = "F32";
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * sizeof(float));
	std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
	ts.push_back(std::move(t));
}

bool write_glm5_dir(const fs::path &dir, uint32_t seed)
{
	constexpr uint32_t D = 64u, V = 32u, L = 2u, HC = 2u, FIRST_DENSE = 1u;
	constexpr uint32_t KH = 2u, KD = 32u, KW = KH * KD, CONV = 4u;
	constexpr uint32_t H = 4u, NOPE = 32u, VH = 32u, KVL = 32u, QLORA = 32u;
	constexpr uint32_t IH = 4u, ID = 32u, KPOOL = 2u, TOPK = 64u;
	constexpr uint32_t DENSE_FF = 64u, N_EXP = 4u, TOP_K = 2u, DFF_EXP = 32u;
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	std::mt19937 rng(seed);
	std::vector<SfTensor> ts;
	const std::string root = "model.language_model.";
	write_sf_f32(ts, root + "embed_tokens.weight", {V, D}, rand_f32(rng, static_cast<size_t>(V) * D, 0.25f));
	write_sf_f32(ts, root + "norm.weight", {D}, norm_f32(rng, D));
	write_sf_f32(ts, "lm_head.weight", {V, D}, rand_f32(rng, static_cast<size_t>(V) * D, s * 2.0f));

	const uint32_t hc_rows = (2u + HC) * HC;
	for (uint32_t l = 0u; l < L; l++) {
		const std::string p = root + "layers." + std::to_string(l) + ".";
		write_sf_f32(ts, p + "input_layernorm.weight", {D}, norm_f32(rng, D));
		write_sf_f32(ts, p + "post_attention_layernorm.weight", {D}, norm_f32(rng, D));
		for (const char *site : {"attn", "ffn"}) {
			const std::string hb = p + "hc_" + site + "_";
			write_sf_f32(ts, hb + "fn", {hc_rows, HC * D}, rand_f32(rng, hc_rows * HC * D, s));
			write_sf_f32(ts, hb + "base", {hc_rows}, rand_f32(rng, hc_rows, 0.25f));
			write_sf_f32(ts, hb + "scale", {3u}, {0.5f, 0.5f, 0.5f});
		}

		const std::string a = p + "self_attn.";
		if (l == 0u) {
			write_sf_f32(ts, a + "q_proj.weight", {KW, D}, rand_f32(rng, KW * D, s));
			write_sf_f32(ts, a + "k_proj.weight", {KW, D}, rand_f32(rng, KW * D, s));
			write_sf_f32(ts, a + "v_proj.weight", {KW, D}, rand_f32(rng, KW * D, s));
			write_sf_f32(ts, a + "o_proj.weight", {D, KW}, rand_f32(rng, D * KW, s * 2.0f));
			write_sf_f32(ts, a + "g_a_proj.weight", {KD, D}, rand_f32(rng, KD * D, s));
			write_sf_f32(ts, a + "g_b_proj.weight", {KW, KD}, rand_f32(rng, KW * KD, s));
			write_sf_f32(ts, a + "b_proj.weight", {KH, D}, rand_f32(rng, KH * D, s));
			write_sf_f32(ts, a + "o_norm.weight", {KD}, norm_f32(rng, KD));
			write_sf_f32(ts, a + "f_a_proj.weight", {KD, D}, rand_f32(rng, KD * D, s));
			write_sf_f32(ts, a + "f_b_proj.weight", {KW, KD}, rand_f32(rng, KW * KD, s));
			std::vector<float> alog(KH);
			for (uint32_t h = 0u; h < KH; h++)
				alog[h] = -0.35f - 0.15f * static_cast<float>(h);
			write_sf_f32(ts, a + "A_log", {1u, 1u, KH, 1u}, alog);
			write_sf_f32(ts, a + "dt_bias", {KW}, rand_f32(rng, KW, 0.2f));
			write_sf_f32(ts, a + "q_conv1d.weight", {KW, 1u, CONV}, rand_f32(rng, KW * CONV, 0.25f));
			write_sf_f32(ts, a + "k_conv1d.weight", {KW, 1u, CONV}, rand_f32(rng, KW * CONV, 0.25f));
			write_sf_f32(ts, a + "v_conv1d.weight", {KW, 1u, CONV}, rand_f32(rng, KW * CONV, 0.25f));
		} else {
			write_sf_f32(ts, a + "q_a_proj.weight", {QLORA, D}, rand_f32(rng, QLORA * D, s));
			write_sf_f32(ts, a + "q_a_layernorm.weight", {QLORA}, norm_f32(rng, QLORA));
			write_sf_f32(ts, a + "q_b_proj.weight", {H * NOPE, QLORA}, rand_f32(rng, H * NOPE * QLORA, s));
			write_sf_f32(ts, a + "kv_a_proj_with_mqa.weight", {KVL, D}, rand_f32(rng, KVL * D, s));
			write_sf_f32(ts, a + "kv_a_layernorm.weight", {KVL}, norm_f32(rng, KVL));
			write_sf_f32(ts, a + "kv_b_proj.weight", {H * (NOPE + VH), KVL},
				     rand_f32(rng, H * (NOPE + VH) * KVL, s));
			write_sf_f32(ts, a + "o_proj.weight", {D, H * VH}, rand_f32(rng, D * H * VH, s * 2.0f));
			const std::string ix = a + "indexer.";
			write_sf_f32(ts, ix + "wq_b.weight", {IH * ID, QLORA}, rand_f32(rng, IH * ID * QLORA, s));
			write_sf_f32(ts, ix + "wk.weight", {ID, D}, rand_f32(rng, ID * D, s));
			write_sf_f32(ts, ix + "weights_proj.weight", {IH, D}, rand_f32(rng, IH * D, s));
			write_sf_f32(ts, ix + "k_norm.weight", {ID}, norm_f32(rng, ID));
			write_sf_f32(ts, ix + "k_norm.bias", {ID}, rand_f32(rng, ID, 0.1f));
			write_sf_f32(ts, ix + "index_kpool_compress_ape", {KPOOL, ID}, rand_f32(rng, KPOOL * ID, 0.1f));
			write_sf_f32(ts, ix + "index_kpool_compress_gate", {ID, D}, rand_f32(rng, ID * D, s));
		}

		if (l < FIRST_DENSE) {
			write_sf_f32(ts, p + "mlp.gate_proj.weight", {DENSE_FF, D}, rand_f32(rng, DENSE_FF * D, s));
			write_sf_f32(ts, p + "mlp.up_proj.weight", {DENSE_FF, D}, rand_f32(rng, DENSE_FF * D, s));
			write_sf_f32(ts, p + "mlp.down_proj.weight", {D, DENSE_FF}, rand_f32(rng, D * DENSE_FF, s * 2.0f));
		} else {
			write_sf_f32(ts, p + "mlp.gate.weight", {N_EXP, D}, rand_f32(rng, N_EXP * D, 0.25f));
			write_sf_f32(ts, p + "mlp.gate.e_score_correction_bias", {N_EXP}, rand_f32(rng, N_EXP, 0.2f));
			for (uint32_t e = 0u; e < N_EXP; e++) {
				const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
				write_sf_f32(ts, ep + "gate_proj.weight", {DFF_EXP, D}, rand_f32(rng, DFF_EXP * D, s));
				write_sf_f32(ts, ep + "up_proj.weight", {DFF_EXP, D}, rand_f32(rng, DFF_EXP * D, s));
				write_sf_f32(ts, ep + "down_proj.weight", {D, DFF_EXP}, rand_f32(rng, D * DFF_EXP, s * 2.0f));
			}
			write_sf_f32(ts, p + "mlp.shared_experts.gate_proj.weight", {DFF_EXP, D},
				     rand_f32(rng, DFF_EXP * D, s));
			write_sf_f32(ts, p + "mlp.shared_experts.up_proj.weight", {DFF_EXP, D},
				     rand_f32(rng, DFF_EXP * D, s));
			write_sf_f32(ts, p + "mlp.shared_experts.down_proj.weight", {D, DFF_EXP},
				     rand_f32(rng, D * DFF_EXP, s * 2.0f));
		}
	}

	/* Write model.safetensors */
	{
		JsonValue hdr = JsonValue::make_object();
		size_t off = 0u;
		for (const auto &t : ts) {
			JsonValue entry = JsonValue::make_object();
			entry["dtype"] = t.dtype;
			JsonValue sh = JsonValue::make_array();
			for (uint64_t dv : t.shape)
				sh.push_back(static_cast<int64_t>(dv));
			entry["shape"] = std::move(sh);
			JsonValue offs = JsonValue::make_array();
			offs.push_back(static_cast<int64_t>(off));
			offs.push_back(static_cast<int64_t>(off + t.bytes.size()));
			entry["data_offsets"] = std::move(offs);
			hdr[t.name] = std::move(entry);
			off += t.bytes.size();
		}
		std::string hstr = json_stringify(hdr);
		while ((hstr.size() % 8u) != 0u)
			hstr.push_back(' ');
		std::ofstream f(dir / "model.safetensors", std::ios::binary);
		if (!f)
			return false;
		const uint64_t hlen = hstr.size();
		f.write(reinterpret_cast<const char *>(&hlen), 8);
		f.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
		for (const auto &t : ts)
			f.write(reinterpret_cast<const char *>(t.bytes.data()),
				static_cast<std::streamsize>(t.bytes.size()));
		if (!f.good())
			return false;
	}

	/* Write config.json */
	{
		JsonValue t = JsonValue::make_object();
		t["model_type"] = "glm5_next_text";
		t["vocab_size"] = static_cast<int64_t>(V);
		t["hidden_size"] = static_cast<int64_t>(D);
		t["intermediate_size"] = static_cast<int64_t>(DENSE_FF);
		t["moe_intermediate_size"] = static_cast<int64_t>(DFF_EXP);
		t["num_hidden_layers"] = static_cast<int64_t>(L);
		t["num_attention_heads"] = static_cast<int64_t>(H);
		t["num_key_value_heads"] = static_cast<int64_t>(H);
		t["head_dim"] = 0;
		t["n_routed_experts"] = static_cast<int64_t>(N_EXP);
		t["n_shared_experts"] = 1;
		t["num_experts_per_tok"] = static_cast<int64_t>(TOP_K);
		t["first_k_dense_replace"] = static_cast<int64_t>(FIRST_DENSE);
		t["n_group"] = 1;
		t["topk_group"] = 1;
		t["routed_scaling_factor"] = 1.5;
		t["norm_topk_prob"] = true;
		t["scoring_func"] = "sigmoid";
		t["topk_method"] = "noaux_tc";
		t["q_lora_rank"] = static_cast<int64_t>(QLORA);
		t["kv_lora_rank"] = static_cast<int64_t>(KVL);
		t["qk_nope_head_dim"] = static_cast<int64_t>(NOPE);
		t["v_head_dim"] = static_cast<int64_t>(VH);
		t["qk_rope_head_dim"] = 0;
		t["mla_use_nope"] = true;
		t["rope_theta"] = 10000.0;
		t["index_n_heads"] = static_cast<int64_t>(IH);
		t["index_head_dim"] = static_cast<int64_t>(ID);
		t["index_topk"] = static_cast<int64_t>(TOPK);
		t["index_kpool"] = static_cast<int64_t>(KPOOL);
		t["index_kpool_compress"] = true;
		t["index_kpool_always_select_tail"] = true;
		t["indexer_rope_interleave"] = true;
		t["mhc"] = true;
		t["hc_mult"] = static_cast<int64_t>(HC);
		t["hc_eps"] = 1e-6;
		t["hc_sinkhorn_iters"] = 4;
		t["rms_norm_eps"] = 1e-5;
		t["max_position_embeddings"] = 128;
		t["tie_word_embeddings"] = false;
		t["num_nextn_predict_layers"] = 0;

		JsonValue lac = JsonValue::make_object();
		lac["num_heads"] = static_cast<int64_t>(KH);
		lac["head_dim"] = static_cast<int64_t>(KD);
		lac["short_conv_kernel_size"] = static_cast<int64_t>(CONV);
		lac["gate_lower_bound"] = -5.0;
		JsonValue full = JsonValue::make_array(), kda = JsonValue::make_array();
		JsonValue types = JsonValue::make_array(), mlp = JsonValue::make_array(), indexer = JsonValue::make_array();
		kda.push_back(static_cast<int64_t>(0));
		full.push_back(static_cast<int64_t>(1));
		types.push_back("linear_attention");
		types.push_back("deepseek_sparse_attention");
		mlp.push_back("dense");
		mlp.push_back("sparse");
		indexer.push_back("full");
		indexer.push_back("full");
		lac["full_attn_layers"] = std::move(full);
		lac["kda_layers"] = std::move(kda);
		t["linear_attn_config"] = std::move(lac);
		t["layer_types"] = std::move(types);
		t["mlp_layer_types"] = std::move(mlp);
		t["indexer_types"] = std::move(indexer);

		JsonValue root = JsonValue::make_object();
		root["model_type"] = "glm5_next";
		root["tie_word_embeddings"] = false;
		root["text_config"] = std::move(t);

		std::ofstream f(dir / "config.json", std::ios::binary);
		if (!f)
			return false;
		f << json_stringify(root);
		if (!f.good())
			return false;
	}

	/* Write tokenizer.json */
	{
		JsonValue vocab = JsonValue::make_object();
		for (uint32_t i = 0u; i < V; i++)
			vocab["t" + std::to_string(i)] = static_cast<int64_t>(i);
		JsonValue model = JsonValue::make_object();
		model["type"]   = "BPE";
		model["vocab"]  = std::move(vocab);
		model["merges"] = JsonValue::make_array();
		JsonValue root  = JsonValue::make_object();
		root["model"]   = std::move(model);
		std::ofstream f(dir / "tokenizer.json", std::ios::binary);
		if (!f)
			return false;
		f << json_stringify(root);
		if (!f.good())
			return false;
	}
	return true;
}

/* ------------------------------------------------------------------------ */
/* Test 1: Dense standard model (Llama) Metal vs CPU                        */
/* ------------------------------------------------------------------------ */

void test_dense_standard_metal_vs_cpu()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_dense_" + std::to_string(::getpid())));
	const std::string model_path = (tmp.path() / "llama.gguf").string();
	CHECK(!write_mini_llama_gguf(model_path, 11u).empty(), "write_mini_llama_gguf failed");

	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(model_path, store, &err) == 0 && store != nullptr,
	      "open_model_store failed: " + err);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config failed: " + err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "backend creation failed");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load_model failed");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl load_model failed");
	CHECK(cpu->alloc_state_slots(32u, 2u) == 0 && mtl->alloc_state_slots(32u, 2u) == 0, "alloc_state_slots failed");

	scope::ScopePlan plan;
	plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, 1u, 2u};

	/* 1. Multi-token prefill (n_tokens = 4) */
	scope::ScopeStepCapture cap_cpu, cap_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &cap_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &cap_mtl);
	const int32_t prompt[4] = {1, 5, 9, 13};
	CHECK(cpu->embed_tokens(prompt, 4u) == 0 && mtl->embed_tokens(prompt, 4u) == 0, "embed prefill failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "cpu prefill failed");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "mtl prefill failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("dense_prefill", cap_mtl, cap_cpu);

	/* 2. Verify compute_step_lens_rows + non-mutation of hidden_buf_/KV state */
	std::vector<float> logits_before(cfg.vocab_size, 0.0f);
	CHECK(mtl->final_norm_and_lm_head(4u, true, logits_before.data()) == 0, "mtl head before lens failed");

	std::vector<scope::TokenLensRow> lens_cpu, lens_cpu_logit, lens_mtl, lens_mtl_logit;
	bool jl_cpu = false, jl_mtl = false;
	CHECK(scope::compute_step_lens_rows(*cpu, cfg.d_model, cfg.residual_dim(), cfg.vocab_size,
					    plan, cap_cpu, nullptr, lens_cpu, lens_cpu_logit, jl_cpu) == 0,
	      "cpu compute_step_lens_rows failed");
	CHECK(scope::compute_step_lens_rows(*mtl, cfg.d_model, cfg.residual_dim(), cfg.vocab_size,
					    plan, cap_mtl, nullptr, lens_mtl, lens_mtl_logit, jl_mtl) == 0,
	      "mtl compute_step_lens_rows failed");
	CHECK(!jl_cpu && !jl_mtl && lens_mtl.size() == 3u && lens_cpu.size() == 3u,
	      "lens row count mismatch");
	for (size_t i = 0u; i < lens_mtl.size(); i++) {
		CHECK(lens_mtl[i].layer == lens_cpu[i].layer && lens_mtl[i].top_k == lens_cpu[i].top_k,
		      "dense lens header mismatch");
		CHECK(std::memcmp(lens_mtl[i].ids, lens_cpu[i].ids, sizeof(lens_mtl[i].ids)) == 0,
		      "dense lens top-10 ids mismatch");
		for (uint32_t k = 0u; k < lens_mtl[i].top_k; k++) {
			CHECK(std::abs(static_cast<int>(lens_mtl[i].prob_bytes[k]) -
				       static_cast<int>(lens_cpu[i].prob_bytes[k])) <= 1,
			      "dense lens prob_bytes mismatch");
		}
	}

	std::vector<float> logits_after(cfg.vocab_size, 0.0f);
	CHECK(mtl->final_norm_and_lm_head(4u, true, logits_after.data()) == 0, "mtl head after lens failed");
	CHECK(max_abs_diff(logits_after, logits_before) == 0.0,
	      "project_hidden_to_logits must not mutate hidden_buf_");

	/* 3. Single-token decode + untraced zero-overhead check (TokenStats-only) */
	scope::ScopeStepCapture dec_cpu, dec_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &dec_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &dec_mtl);
	const int32_t dtok = 7;
	CHECK(cpu->embed_tokens(&dtok, 1u) == 0 && mtl->embed_tokens(&dtok, 1u) == 0, "embed decode failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0, "cpu decode failed");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0, "mtl decode failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("dense_decode", dec_mtl, dec_cpu);

	scope::ScopePlan stats_only;
	stats_only.flags = scope::kScopeCaptureTokenStats;
	scope::ScopeStepCapture stats_cap;
	mtl->scope_capability()->set_scope_context(&stats_only, &stats_cap);
	const int32_t utok = 3;
	CHECK(mtl->embed_tokens(&utok, 1u) == 0 && mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 5u, 1u) == 0,
	      "untraced stats-only run failed");
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	CHECK(stats_cap.writes.empty() && stats_cap.shares.empty() && stats_cap.lens_hidden.empty(),
	      "TokenStats-only plan must not allocate or populate layer telemetry");

	/* 4. Batched 2-slot decode (including mixed traced + untraced) */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	const int32_t p0[2] = {1, 4}, p1[3] = {2, 6, 8};
	CHECK(cpu->embed_tokens(p0, 2u) == 0 && cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0,
	      "cpu slot 0 prefill failed");
	CHECK(mtl->embed_tokens(p0, 2u) == 0 && mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0,
	      "mtl slot 0 prefill failed");
	CHECK(cpu->embed_tokens(p1, 3u) == 0 && cpu->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 3u) == 0,
	      "cpu slot 1 prefill failed");
	CHECK(mtl->embed_tokens(p1, 3u) == 0 && mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 3u) == 0,
	      "mtl slot 1 prefill failed");

	scope::ScopePlan plan0, plan1;
	plan0.flags = scope::kScopeCaptureWrites | scope::kScopeCaptureLens;
	plan0.lens_layers = {0u, 2u};
	plan1.flags = scope::kScopeCaptureLens;
	plan1.lens_layers = {1u};
	scope::ScopeStepCapture bcap_cpu0, bcap_cpu1, bcap_mtl0, bcap_mtl1;
	const scope::ScopePlan *plans[2] = {&plan0, &plan1};
	scope::ScopeStepCapture *caps_cpu[2] = {&bcap_cpu0, &bcap_cpu1};
	scope::ScopeStepCapture *caps_mtl[2] = {&bcap_mtl0, &bcap_mtl1};
	cpu->scope_capability()->set_scope_context_batched(plans, caps_cpu, 2u);
	mtl->scope_capability()->set_scope_context_batched(plans, caps_mtl, 2u);
	const int32_t btoks[2] = {11, 15};
	const BatchItem items[2] = {{0u, 2u}, {1u, 3u}};
	CHECK(cpu->embed_tokens(btoks, 2u) == 0 && mtl->embed_tokens(btoks, 2u) == 0, "embed batch failed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0, "cpu batched failed");
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0, "mtl batched failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("dense_batch_0", bcap_mtl0, bcap_cpu0);
	check_captures_match("dense_batch_1", bcap_mtl1, bcap_cpu1);

	std::printf("[PASS] test_dense_standard_metal_vs_cpu\n");
}

/* ------------------------------------------------------------------------ */
/* Test 2: MoE standard model (qwen35moe) direct + grouped + split-MoE      */
/* ------------------------------------------------------------------------ */

void test_moe_standard_metal_vs_cpu()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_moe_" + std::to_string(::getpid())));
	const std::string model_path = (tmp.path() / "qwen35moe.gguf").string();
	CHECK(!write_qwen_scope_gguf(model_path, /*with_mhc=*/false, 22u).empty(),
	      "write_qwen_scope_gguf(qwen35moe) failed");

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
	CHECK(cpu->alloc_state_slots(32u, 2u) == 0 && mtl->alloc_state_slots(32u, 2u) == 0, "alloc_state_slots failed");

	scope::ScopePlan plan;
	plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, 1u};

	/* 1. Multi-token prefill (n_tokens = 8 -> exercises grouped MoE path when enabled) */
	scope::ScopeStepCapture cap_cpu, cap_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &cap_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &cap_mtl);
	const int32_t toks[8] = {1, 3, 5, 7, 9, 11, 13, 15};
	CHECK(cpu->embed_tokens(toks, 8u) == 0 && mtl->embed_tokens(toks, 8u) == 0, "embed failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 8u) == 0, "cpu prefill failed");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 8u) == 0, "mtl prefill failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("moe_prefill_8", cap_mtl, cap_cpu);

	/* 2. Split-MoE slot (layer 0 direct + layer 1 split-MoE begin/local/finish) */
	cpu->reset_slot(0u);
	mtl->reset_slot(0u);
	ScopedSharedBuf shared_cpu, shared_mtl;
	CHECK(shared_cpu.init(64u * 1024u) && shared_mtl.init(64u * 1024u), "shared buf init failed");

	scope::ScopeStepCapture scap_cpu, scap_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &scap_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &scap_mtl);
	const int32_t dtoks[2] = {2, 6};
	CHECK(cpu->embed_tokens(dtoks, 2u) == 0 && mtl->embed_tokens(dtoks, 2u) == 0, "embed failed");
	CHECK(cpu->run_layer_range_slot(0u, 1u, 0u, 0u, 2u) == 0, "cpu layer 0 failed");
	CHECK(mtl->run_layer_range_slot(0u, 1u, 0u, 0u, 2u) == 0, "mtl layer 0 failed");

	uint32_t rem_cpu = 0u, rem_mtl = 0u;
	CHECK(cpu->run_layer_split_moe_begin_slot(1u, 0u, 0u, 2u, cfg.n_experts, cfg.n_experts,
						  shared_cpu.buf(), 0u, 4096u, true, &rem_cpu) == 0,
	      "cpu split begin failed");
	CHECK(mtl->run_layer_split_moe_begin_slot(1u, 0u, 0u, 2u, cfg.n_experts, cfg.n_experts,
						  shared_mtl.buf(), 0u, 4096u, true, &rem_mtl) == 0,
	      "mtl split begin failed");
	CHECK(cpu->run_layer_split_moe_local(1u, 2u) == 0 && mtl->run_layer_split_moe_local(1u, 2u) == 0,
	      "split local failed");
	CHECK(cpu->run_layer_split_moe_finish(1u, 2u, shared_cpu.buf(), 8192u, false, true) == 0,
	      "cpu split finish failed");
	CHECK(mtl->run_layer_split_moe_finish(1u, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
	      "mtl split finish failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("moe_split_slot", scap_mtl, scap_cpu);

	/* 3. Split-MoE batched (2 slots) */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	scope::ScopeStepCapture bcpu0, bcpu1, bmtl0, bmtl1;
	const scope::ScopePlan *bplans[2] = {&plan, &plan};
	scope::ScopeStepCapture *bcaps_cpu[2] = {&bcpu0, &bcpu1};
	scope::ScopeStepCapture *bcaps_mtl[2] = {&bmtl0, &bmtl1};
	cpu->scope_capability()->set_scope_context_batched(bplans, bcaps_cpu, 2u);
	mtl->scope_capability()->set_scope_context_batched(bplans, bcaps_mtl, 2u);
	const BatchItem items[2] = {{0u, 0u}, {1u, 0u}};
	CHECK(cpu->embed_tokens(dtoks, 2u) == 0 && mtl->embed_tokens(dtoks, 2u) == 0, "embed failed");
	CHECK(cpu->run_layer_range_batched(0u, 1u, items, 2u) == 0 &&
		      mtl->run_layer_range_batched(0u, 1u, items, 2u) == 0,
	      "batched layer 0 failed");
	CHECK(cpu->run_layer_split_moe_begin_batched(1u, items, 2u, cfg.n_experts, cfg.n_experts,
						     shared_cpu.buf(), 0u, 4096u, true, &rem_cpu) == 0 &&
		      mtl->run_layer_split_moe_begin_batched(1u, items, 2u, cfg.n_experts, cfg.n_experts,
							     shared_mtl.buf(), 0u, 4096u, true, &rem_mtl) == 0,
	      "batched split begin failed");
	CHECK(cpu->run_layer_split_moe_local(1u, 2u) == 0 && mtl->run_layer_split_moe_local(1u, 2u) == 0,
	      "batched split local failed");
	CHECK(cpu->run_layer_split_moe_finish(1u, 2u, shared_cpu.buf(), 8192u, false, true) == 0 &&
		      mtl->run_layer_split_moe_finish(1u, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
	      "batched split finish failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("moe_split_batch_0", bmtl0, bcpu0);
	check_captures_match("moe_split_batch_1", bmtl1, bcpu1);

	std::printf("[PASS] test_moe_standard_metal_vs_cpu\n");
}

/* ------------------------------------------------------------------------ */
/* Test 3: 2-stream mHC model (qwen4exp) Metal vs CPU                       */
/* ------------------------------------------------------------------------ */

void test_mhc_qwen4exp_metal_vs_cpu()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_mhc_" + std::to_string(::getpid())));
	const std::string model_path = (tmp.path() / "qwen4exp.gguf").string();
	CHECK(!write_qwen_scope_gguf(model_path, /*with_mhc=*/true, 33u).empty(),
	      "write_qwen_scope_gguf(qwen4exp) failed");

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
	CHECK(cpu->alloc_state(32u) == 0 && mtl->alloc_state(32u) == 0, "alloc_state failed");

	scope::ScopePlan plan;
	plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, 1u};

	scope::ScopeStepCapture cap_cpu, cap_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &cap_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &cap_mtl);
	const int32_t toks[3] = {1, 4, 9};
	CHECK(cpu->embed_tokens(toks, 3u) == 0 && mtl->embed_tokens(toks, 3u) == 0, "embed failed");
	CHECK(cpu->set_ple_tokens_slot(0u, toks, 0u, 3u) == 0 && mtl->set_ple_tokens_slot(0u, toks, 0u, 3u) == 0,
	      "set_ple_tokens_slot failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "cpu forward failed");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 3u) == 0, "mtl forward failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);

	CHECK(cap_mtl.write_k == 2u && cap_mtl.read_k == 2u, "mHC write_k/read_k must be 2");
	check_captures_match("mhc_qwen4exp", cap_mtl, cap_cpu);

	/* Verify non-GLM-5 mHC collapse_hc_hidden + project_hidden_to_logits == final_norm_and_lm_head */
	std::vector<float> final_cpu(cfg.vocab_size, 0.0f), final_mtl(cfg.vocab_size, 0.0f);
	CHECK(cpu->final_norm_and_lm_head(3u, true, final_cpu.data()) == 0, "cpu final_norm_and_lm_head failed");
	CHECK(mtl->final_norm_and_lm_head(3u, true, final_mtl.data()) == 0, "mtl final_norm_and_lm_head failed");
	CHECK(max_rel_diff(final_mtl, final_cpu) < 1e-3, "mHC final logits mismatch");

	const float *h_last = cap_mtl.lens_hidden.data() + cfg.residual_dim();
	std::vector<float> col_cpu(cfg.d_model, 0.0f), col_mtl(cfg.d_model, 0.0f);
	CHECK(cpu->scope_capability()->collapse_hc_hidden(h_last, 1u, col_cpu.data()) == 0,
	      "cpu collapse failed");
	CHECK(mtl->scope_capability()->collapse_hc_hidden(h_last, 1u, col_mtl.data()) == 0,
	      "mtl collapse failed");
	CHECK(max_rel_diff(col_mtl, col_cpu) < 1e-3, "mHC collapse_hc_hidden mismatch");

	std::vector<float> proj_mtl(cfg.vocab_size, 0.0f);
	CHECK(mtl->scope_capability()->project_hidden_to_logits(col_mtl.data(), 1u,
	                                                        proj_mtl.data()) == 0,
	      "mtl project failed");
	CHECK(max_rel_diff(proj_mtl, final_mtl) < 1e-4,
	      "mHC project_hidden_to_logits(collapse_hc_hidden(last)) must match final_norm_and_lm_head");

	std::printf("[PASS] test_mhc_qwen4exp_metal_vs_cpu\n");
}

/* ------------------------------------------------------------------------ */
/* Test 4: GLM-5.3-Flash model (glm5_next) Metal vs CPU                     */
/* ------------------------------------------------------------------------ */

void test_glm5_metal_vs_cpu()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_glm5_" + std::to_string(::getpid())));
	CHECK(write_glm5_dir(tmp.path(), 44u), "write_glm5_dir failed");

	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(tmp.path().string(), store, &err) == 0 && store != nullptr,
	      "open_model_store(glm5) failed: " + err);
	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse_model_config(glm5) failed: " + err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "backend creation failed");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load glm5 failed");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, "mtl load glm5 failed");
	CHECK(cpu->alloc_state(32u) == 0 && mtl->alloc_state(32u) == 0, "alloc_state glm5 failed");

	scope::ScopePlan plan;
	plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, 1u};

	scope::ScopeStepCapture cap_cpu, cap_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &cap_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &cap_mtl);
	const int32_t toks[2] = {1, 5};
	CHECK(cpu->embed_tokens(toks, 2u) == 0 && mtl->embed_tokens(toks, 2u) == 0, "embed glm5 failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0, "cpu forward glm5 failed");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0, "mtl forward glm5 failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);

	CHECK(cap_mtl.write_k == 2u && cap_mtl.read_k == 2u && cap_mtl.n_moe_layers == 1u,
	      "glm5 write_k/read_k/n_moe_layers mismatch");
	check_captures_match("glm5_next", cap_mtl, cap_cpu);

	std::vector<float> final_mtl(cfg.vocab_size, 0.0f);
	CHECK(mtl->final_norm_and_lm_head(2u, true, final_mtl.data()) == 0, "mtl glm5 head failed");

	const float *h_last = cap_mtl.lens_hidden.data() + cfg.residual_dim();
	std::vector<float> col_cpu(cfg.d_model, 0.0f), col_mtl(cfg.d_model, 0.0f);
	CHECK(cpu->scope_capability()->collapse_hc_hidden(h_last, 1u, col_cpu.data()) == 0 &&
	              mtl->scope_capability()->collapse_hc_hidden(h_last, 1u, col_mtl.data()) == 0,
	      "glm5 collapse failed");
	CHECK(max_abs_diff(col_mtl, col_cpu) < 1e-4, "glm5 collapse_hc_hidden mismatch");

	std::vector<float> proj_mtl(cfg.vocab_size, 0.0f);
	CHECK(mtl->scope_capability()->project_hidden_to_logits(col_mtl.data(), 1u,
	                                                        proj_mtl.data()) == 0,
	      "glm5 project failed");
	CHECK(max_rel_diff(proj_mtl, final_mtl) < 1e-4,
	      "glm5 project_hidden_to_logits(collapse_hc_hidden(last)) must match final_norm_and_lm_head");

	std::printf("[PASS] test_glm5_metal_vs_cpu\n");
}

/* ------------------------------------------------------------------------ */
/* Test 5: Inkling-2 model (inkling2_loop) Metal vs CPU                     */
/* ------------------------------------------------------------------------ */

void test_inkling2_metal_vs_cpu()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_ink2_" + std::to_string(::getpid())));
	const std::string model_path = (tmp.path() / "inkling2.gguf").string();
	CHECK(!ink2_synth::write_model(model_path, 55u).empty(), "ink2_synth::write_model failed");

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
	CHECK(cpu->alloc_state_slots(32u, 2u) == 0 && mtl->alloc_state_slots(32u, 2u) == 0, "alloc_state_slots ink2 failed");

	const uint32_t V = cfg.inkling2.n_visits(cfg.n_layers);
	scope::ScopePlan plan;
	plan.flags       = scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
	plan.lens_layers = {0u, 2u, V - 1u};

	/* 1. Multi-token prefill (n_tokens = 4) */
	scope::ScopeStepCapture cap_cpu, cap_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &cap_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &cap_mtl);
	const int32_t prompt[4] = {1, 3, 5, 7};
	CHECK(cpu->embed_tokens(prompt, 4u) == 0 && mtl->embed_tokens(prompt, 4u) == 0, "embed ink2 failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "cpu ink2 prefill failed");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == 0, "mtl ink2 prefill failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("ink2_prefill", cap_mtl, cap_cpu);

	/* 2. Batched collapse_hc_hidden + project_hidden_to_logits (including final_logit_softcap) */
	std::vector<float> col_cpu(3u * cfg.d_model, 0.0f), col_mtl(3u * cfg.d_model, 0.0f);
	CHECK(cpu->scope_capability()->collapse_hc_hidden(cap_cpu.lens_hidden.data(), 3u,
	                                                  col_cpu.data()) == 0,
	      "cpu ink2 collapse failed");
	CHECK(mtl->scope_capability()->collapse_hc_hidden(cap_mtl.lens_hidden.data(), 3u,
	                                                  col_mtl.data()) == 0,
	      "mtl ink2 collapse failed");
	CHECK(max_rel_diff(col_mtl, col_cpu) < 1e-3, "ink2 collapse_hc_hidden mismatch");

	std::vector<float> proj_cpu(3u * cfg.vocab_size, 0.0f), proj_mtl(3u * cfg.vocab_size, 0.0f);
	CHECK(cpu->scope_capability()->project_hidden_to_logits(col_cpu.data(), 3u,
	                                                        proj_cpu.data()) == 0,
	      "cpu ink2 project failed");
	CHECK(mtl->scope_capability()->project_hidden_to_logits(col_mtl.data(), 3u,
	                                                        proj_mtl.data()) == 0,
	      "mtl ink2 project failed");
	CHECK(max_rel_diff(proj_mtl, proj_cpu) < 1e-3, "ink2 project_hidden_to_logits mismatch");

	/* 3. Single-token decode */
	scope::ScopeStepCapture dec_cpu, dec_mtl;
	cpu->scope_capability()->set_scope_context(&plan, &dec_cpu);
	mtl->scope_capability()->set_scope_context(&plan, &dec_mtl);
	const int32_t dtok = 9;
	CHECK(cpu->embed_tokens(&dtok, 1u) == 0 && mtl->embed_tokens(&dtok, 1u) == 0, "embed ink2 decode failed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0, "cpu ink2 decode failed");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 4u, 1u) == 0, "mtl ink2 decode failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("ink2_decode", dec_mtl, dec_cpu);

	/* 4. Batched 2-slot decode + split-MoE across all visits */
	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	const int32_t p0[2] = {1, 2}, p1[3] = {4, 5, 6};
	CHECK(cpu->embed_tokens(p0, 2u) == 0 && cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0,
	      "cpu slot 0 prefill failed");
	CHECK(mtl->embed_tokens(p0, 2u) == 0 && mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 2u) == 0,
	      "mtl slot 0 prefill failed");
	CHECK(cpu->embed_tokens(p1, 3u) == 0 && cpu->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 3u) == 0,
	      "cpu slot 1 prefill failed");
	CHECK(mtl->embed_tokens(p1, 3u) == 0 && mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 3u) == 0,
	      "mtl slot 1 prefill failed");

	scope::ScopeStepCapture bcpu0, bcpu1, bmtl0, bmtl1;
	const scope::ScopePlan *bplans[2] = {&plan, &plan};
	scope::ScopeStepCapture *bcaps_cpu[2] = {&bcpu0, &bcpu1};
	scope::ScopeStepCapture *bcaps_mtl[2] = {&bmtl0, &bmtl1};
	cpu->scope_capability()->set_scope_context_batched(bplans, bcaps_cpu, 2u);
	mtl->scope_capability()->set_scope_context_batched(bplans, bcaps_mtl, 2u);
	const int32_t btoks[2] = {8, 10};
	const BatchItem items[2] = {{0u, 2u}, {1u, 3u}};
	CHECK(cpu->embed_tokens(btoks, 2u) == 0 && mtl->embed_tokens(btoks, 2u) == 0, "embed batch failed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0, "cpu ink2 batched failed");
	CHECK(mtl->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0, "mtl ink2 batched failed");
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("ink2_batch_0", bmtl0, bcpu0);
	check_captures_match("ink2_batch_1", bmtl1, bcpu1);

	/* 5. Inkling-2 split-MoE visit-by-visit (single slot and batched) */
	cpu->reset_slot(0u);
	mtl->reset_slot(0u);
	ScopedSharedBuf shared_cpu, shared_mtl;
	CHECK(shared_cpu.init(64u * 1024u) && shared_mtl.init(64u * 1024u), "shared init failed");

	scope::ScopeStepCapture scpu, smtl;
	cpu->scope_capability()->set_scope_context(&plan, &scpu);
	mtl->scope_capability()->set_scope_context(&plan, &smtl);
	const int32_t stoks[2] = {3, 7};
	CHECK(cpu->embed_tokens(stoks, 2u) == 0 && mtl->embed_tokens(stoks, 2u) == 0, "embed split failed");
	for (uint32_t v = 0u; v < V; v++) {
		uint32_t rc_cpu = 0u, rc_mtl = 0u;
		CHECK(cpu->run_layer_split_moe_begin_slot(v, 0u, 0u, 2u, cfg.n_experts, cfg.n_experts,
							  shared_cpu.buf(), 0u, 4096u, true, &rc_cpu) == 0,
		      "cpu ink2 split begin failed");
		CHECK(mtl->run_layer_split_moe_begin_slot(v, 0u, 0u, 2u, cfg.n_experts, cfg.n_experts,
							  shared_mtl.buf(), 0u, 4096u, true, &rc_mtl) == 0,
		      "mtl ink2 split begin failed");
		CHECK(cpu->run_layer_split_moe_local(v, 2u) == 0 && mtl->run_layer_split_moe_local(v, 2u) == 0,
		      "ink2 split local failed");
		CHECK(cpu->run_layer_split_moe_finish(v, 2u, shared_cpu.buf(), 8192u, false, true) == 0 &&
			      mtl->run_layer_split_moe_finish(v, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
		      "ink2 split finish failed");
	}
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("ink2_split_slot", smtl, scpu);

	cpu->reset_slot(0u);
	cpu->reset_slot(1u);
	mtl->reset_slot(0u);
	mtl->reset_slot(1u);
	scope::ScopeStepCapture sbcpu0, sbcpu1, sbmtl0, sbmtl1;
	scope::ScopeStepCapture *sbcaps_cpu[2] = {&sbcpu0, &sbcpu1};
	scope::ScopeStepCapture *sbcaps_mtl[2] = {&sbmtl0, &sbmtl1};
	cpu->scope_capability()->set_scope_context_batched(bplans, sbcaps_cpu, 2u);
	mtl->scope_capability()->set_scope_context_batched(bplans, sbcaps_mtl, 2u);
	const BatchItem bitems[2] = {{0u, 0u}, {1u, 0u}};
	CHECK(cpu->embed_tokens(stoks, 2u) == 0 && mtl->embed_tokens(stoks, 2u) == 0, "embed split batch failed");
	for (uint32_t v = 0u; v < V; v++) {
		uint32_t rc_cpu = 0u, rc_mtl = 0u;
		CHECK(cpu->run_layer_split_moe_begin_batched(v, bitems, 2u, cfg.n_experts, cfg.n_experts,
							     shared_cpu.buf(), 0u, 4096u, true, &rc_cpu) == 0 &&
			      mtl->run_layer_split_moe_begin_batched(v, bitems, 2u, cfg.n_experts, cfg.n_experts,
								     shared_mtl.buf(), 0u, 4096u, true, &rc_mtl) == 0,
		      "ink2 split begin batched failed");
		CHECK(cpu->run_layer_split_moe_local(v, 2u) == 0 && mtl->run_layer_split_moe_local(v, 2u) == 0,
		      "ink2 split local batched failed");
		CHECK(cpu->run_layer_split_moe_finish(v, 2u, shared_cpu.buf(), 8192u, false, true) == 0 &&
			      mtl->run_layer_split_moe_finish(v, 2u, shared_mtl.buf(), 8192u, false, true) == 0,
		      "ink2 split finish batched failed");
	}
	cpu->scope_capability()->set_scope_context(nullptr, nullptr);
	mtl->scope_capability()->set_scope_context(nullptr, nullptr);
	check_captures_match("ink2_split_batch_0", sbmtl0, sbcpu0);
	check_captures_match("ink2_split_batch_1", sbmtl1, sbcpu1);

	std::printf("[PASS] test_inkling2_metal_vs_cpu\n");
}

/* ------------------------------------------------------------------------ */
/* Test 6: End-to-end DualGpuEngine SingleMetal traced vs untraced & CPU    */
/* ------------------------------------------------------------------------ */

void test_dual_gpu_engine_single_metal_scope()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_eng_" + std::to_string(::getpid())));
	const std::string model_path = (tmp.path() / "inkling2.gguf").string();
	CHECK(!ink2_synth::write_model(model_path, 77u).empty(), "ink2_synth::write_model failed");

	auto run_eng = [&](ExecMode mode, bool traced,
			   std::vector<int32_t> &toks_out,
			   std::vector<scope::ScopeTokenEvent> &evs_out) {
		EngineOptions opts;
		opts.mode        = mode;
		opts.model_path  = model_path;
		opts.context_len = 64u;
		opts.max_tokens  = 4u;
		opts.temperature = 0.0f;

		DualGpuEngine eng;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);

		const uint32_t n_visits = eng.config().inkling2.n_visits(eng.config().n_layers);
		std::shared_ptr<scope::ScopePlan> plan;
		if (traced) {
			plan = std::make_shared<scope::ScopePlan>();
			plan->flags = scope::kScopeCaptureTokenStats | scope::kScopeCaptureWrites |
				      scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
			plan->lens_layers = {0u, 2u, n_visits - 1u};
		}

		bool done = false;
		int drc = -1;
		BatchSubmitItem it;
		it.req.prompt_ids  = {1, 2, 3, 4, 5};
		it.req.max_tokens  = 4u;
		it.req.temperature = 0.0f;
		it.req.scope_plan  = plan;
		it.on_token = [&](int32_t tid, const std::string &) {
			if (tid >= 0 && !eng.tokenizer().is_eos(tid))
				toks_out.push_back(tid);
		};
		if (traced)
			it.on_scope_token = [&](const scope::ScopeTokenEvent &ev) { evs_out.push_back(ev); };
		it.on_done        = [&](int rc, const RunStats &, const std::string &e) {
			done = true;
			drc = rc;
			if (rc != 0)
				err = e;
		};
		CHECK(eng.submit_batch_request(std::move(it)) == 0, "submit_batch_request failed");
		while (!done)
			(void)eng.step_batch(&err);
		CHECK(drc == 0, "generation failed: " + err);
	};

	std::vector<int32_t> cpu_toks, mtl_untraced_toks, mtl_traced_toks;
	std::vector<scope::ScopeTokenEvent> cpu_evs, mtl_untraced_evs, mtl_traced_evs;
	run_eng(ExecMode::SingleCpu, true, cpu_toks, cpu_evs);
	run_eng(ExecMode::SingleMetal, false, mtl_untraced_toks, mtl_untraced_evs);
	run_eng(ExecMode::SingleMetal, true, mtl_traced_toks, mtl_traced_evs);

	CHECK(!mtl_traced_toks.empty(), "expected generated tokens");
	CHECK(mtl_traced_toks == mtl_untraced_toks, "traced vs untraced SingleMetal greedy tokens must match");
	CHECK(mtl_traced_toks == cpu_toks, "SingleMetal greedy tokens must match SingleCpu");
	CHECK(mtl_untraced_evs.empty(), "untraced request must emit zero ScopeTokenEvents");
	CHECK(mtl_traced_evs.size() == cpu_evs.size() && mtl_traced_evs.size() == mtl_traced_toks.size(),
	      "scope event count mismatch");

	for (size_t i = 0u; i < mtl_traced_evs.size(); i++) {
		const auto &got = mtl_traced_evs[i];
		const auto &ref = cpu_evs[i];
		CHECK(got.token_id == ref.token_id, "event token_id mismatch");
		CHECK(std::fabs(got.prob - ref.prob) < 1e-3f, "event prob mismatch");
		CHECK(std::fabs(got.entropy - ref.entropy) < 1e-3f, "event entropy mismatch");
		check_captures_match("engine_single_metal", got.step, ref.step);
		CHECK(got.lens_active.size() == 3u && ref.lens_active.size() == 3u,
		      "engine lens_active size mismatch");
		for (size_t li = 0u; li < got.lens_active.size(); li++) {
			CHECK(got.lens_active[li].layer == ref.lens_active[li].layer &&
				      got.lens_active[li].ids[0] == ref.lens_active[li].ids[0],
			      "engine lens_active top-1 mismatch");
		}
	}

	std::printf("[PASS] test_dual_gpu_engine_single_metal_scope\n");
}

void test_dual_gpu_engine_multi_topology_scope()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_topo_" + std::to_string(::getpid())));
	const std::string moe_path = (tmp.path() / "qwen35moe.gguf").string();
	CHECK(!write_qwen_scope_gguf(moe_path, false, 79u).empty(), "write_qwen_scope_gguf failed");

	auto run_topo = [&](const char                          *label,
	                    const EngineOptions                 &base_opts,
	                    std::vector<int32_t>                &toks_out,
	                    std::vector<scope::ScopeTokenEvent> &evs_out) {
		EngineOptions opts = base_opts;
		opts.model_path    = moe_path;
		opts.context_len   = 64u;
		opts.max_tokens    = 4u;
		opts.temperature   = 0.0f;

		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(opts, &err) == 0, std::string(label) + ": DualGpuEngine::init failed: " + err);

		auto plan         = std::make_shared<scope::ScopePlan>();
		plan->flags       = scope::kScopeCaptureTokenStats | scope::kScopeCaptureWrites |
		                    scope::kScopeCaptureRouting | scope::kScopeCaptureLens;
		plan->lens_layers = {0u, 1u};

		bool            done = false;
		int             drc  = -1;
		BatchSubmitItem it;
		it.req.prompt_ids  = {3, 5, 7, 9};
		it.req.max_tokens  = 4u;
		it.req.temperature = 0.0f;
		it.req.scope_plan  = plan;
		it.on_token        = [&](int32_t tid, const std::string &) {
			if (tid >= 0 && !eng.tokenizer().is_eos(tid))
				toks_out.push_back(tid);
		};
		it.on_scope_token = [&](const scope::ScopeTokenEvent &ev) { evs_out.push_back(ev); };
		it.on_done        = [&](int rc, const RunStats &, const std::string &e) {
			done = true;
			drc  = rc;
			if (rc != 0)
				err = e;
		};
		CHECK(eng.submit_batch_request(std::move(it)) == 0, std::string(label) + ": submit failed");
		while (!done)
			(void)eng.step_batch(&err);
		CHECK(drc == 0, std::string(label) + ": generation failed: " + err);
	};

	EngineOptions cpu_opts;
	cpu_opts.mode = ExecMode::SingleCpu;

	EngineOptions ls_opts;
	ls_opts.mode        = ExecMode::LayerSplit;
	ls_opts.first_gpu   = GpuChoice::Metal;
	ls_opts.second_gpu  = GpuChoice::Cpu;
	ls_opts.split_layer = 1u;
	ls_opts.wire_f32    = true;

	EngineOptions es_opts;
	es_opts.mode         = ExecMode::ExpertSplit;
	es_opts.first_gpu    = GpuChoice::Metal;
	es_opts.second_gpu   = GpuChoice::Cpu;
	es_opts.expert_ratio = 0.5f;
	es_opts.wire_f32     = true;

	EngineOptions pd_opts;
	pd_opts.mode        = ExecMode::PrefillDecode;
	pd_opts.prefill_gpu = GpuChoice::Metal;
	pd_opts.decode_gpu  = GpuChoice::Cpu;

	std::vector<int32_t>                cpu_toks, ls_toks, es_toks, pd_toks;
	std::vector<scope::ScopeTokenEvent> cpu_evs, ls_evs, es_evs, pd_evs;
	run_topo("SingleCpu", cpu_opts, cpu_toks, cpu_evs);
	run_topo("LayerSplit", ls_opts, ls_toks, ls_evs);
	run_topo("ExpertSplit", es_opts, es_toks, es_evs);
	run_topo("PrefillDecode", pd_opts, pd_toks, pd_evs);

	CHECK(!cpu_evs.empty(), "expected non-empty SingleCpu scope events");

	auto verify_topo = [&](const char                                *label,
	                       const std::vector<int32_t>                &toks,
	                       const std::vector<scope::ScopeTokenEvent> &evs) {
		CHECK(toks == cpu_toks, std::string(label) + ": greedy tokens mismatch vs SingleCpu");
		CHECK(evs.size() == cpu_evs.size(), std::string(label) + ": scope event count mismatch");
		for (size_t i = 0u; i < evs.size(); ++i) {
			const auto &got = evs[i];
			const auto &ref = cpu_evs[i];
			CHECK(got.token_id == ref.token_id, std::string(label) + ": token_id mismatch");
			CHECK(std::fabs(got.prob - ref.prob) < 1e-3f, std::string(label) + ": prob mismatch");
			CHECK(std::fabs(got.entropy - ref.entropy) < 1e-3f, std::string(label) + ": entropy mismatch");
			check_captures_match(label, got.step, ref.step);
			CHECK(got.lens_active.size() == 2u && ref.lens_active.size() == 2u,
			      std::string(label) + ": lens_active size mismatch");
			for (size_t li = 0u; li < got.lens_active.size(); ++li) {
				CHECK(got.lens_active[li].layer == ref.lens_active[li].layer &&
				      got.lens_active[li].ids[0] == ref.lens_active[li].ids[0],
				      std::string(label) + ": lens_active top-1 mismatch");
			}
		}
	};

	verify_topo("LayerSplit", ls_toks, ls_evs);
	verify_topo("ExpertSplit", es_toks, es_evs);
	verify_topo("PrefillDecode", pd_toks, pd_evs);

	std::printf("[PASS] test_dual_gpu_engine_multi_topology_scope\n");
}

void test_dual_gpu_engine_multi_topology_steer_and_lookup()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_w3topo_" + std::to_string(::getpid())));
	const std::string moe_path = (tmp.path() / "qwen35moe.gguf").string();
	const std::string ple_path = (tmp.path() / "qwen4exp.gguf").string();
	CHECK(!write_qwen_scope_gguf(moe_path, false, 83u).empty(), "write qwen35moe failed");
	CHECK(!write_qwen_scope_gguf(ple_path, true, 89u).empty(), "write qwen4exp failed");

	/* 1. Multi-topology steering parity (whole-reply + single-token only_at_pos) */
	auto make_steer_plan = [&](int64_t only_at) {
		auto plan = std::make_shared<scope::ScopePlan>();
		std::mt19937 rng(42u);
		for (uint32_t l = 0u; l < 2u; ++l) {
			scope::SteerOp op;
			op.layer       = l;
			op.only_at_pos = only_at;
			op.add_vec     = rand_f32(rng, 64u, 0.35f);
			std::vector<float> rem = rand_f32(rng, 64u, 1.0f);
			float n2 = 0.0f;
			for (float x : rem)
				n2 += x * x;
			float inv = 1.0f / std::sqrt(n2);
			for (float &x : rem)
				x *= inv;
			op.remove_basis.push_back(std::move(rem));
			plan->steer_ops.push_back(std::move(op));
		}
		plan->steer_signature = 0xA5A5ull ^ static_cast<uint64_t>(only_at + 1);
		return plan;
	};

	auto run_steer_topo = [&](const char *label, const EngineOptions &base_opts, int64_t only_at,
				  std::vector<int32_t> &toks_out, std::vector<float> &probs_out) {
		EngineOptions opts = base_opts;
		opts.model_path    = moe_path;
		opts.context_len   = 64u;
		opts.max_tokens    = 4u;
		opts.temperature   = 0.0f;

		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(opts, &err) == 0, std::string(label) + ": init failed: " + err);
		auto plan = make_steer_plan(only_at);
		plan->flags = scope::kScopeCaptureTokenStats;

		bool            done = false;
		int             drc  = -1;
		BatchSubmitItem it;
		it.req.prompt_ids  = {3, 5, 7, 9};
		it.req.max_tokens  = 4u;
		it.req.temperature = 0.0f;
		it.req.scope_plan  = plan;
		it.on_token        = [&](int32_t tid, const std::string &) {
			if (tid >= 0 && !eng.tokenizer().is_eos(tid))
				toks_out.push_back(tid);
		};
		it.on_scope_token = [&](const scope::ScopeTokenEvent &ev) { probs_out.push_back(ev.prob); };
		it.on_done        = [&](int rc, const RunStats &, const std::string &e) {
			done = true;
			drc  = rc;
			if (rc != 0)
				err = e;
		};
		CHECK(eng.submit_batch_request(std::move(it)) == 0, std::string(label) + ": submit failed");
		while (!done)
			(void)eng.step_batch(&err);
		CHECK(drc == 0, std::string(label) + ": gen failed: " + err);
	};

	EngineOptions cpu_opts;
	cpu_opts.mode = ExecMode::SingleCpu;
	EngineOptions mtl_opts;
	mtl_opts.mode = ExecMode::SingleMetal;
	EngineOptions ls_opts;
	ls_opts.mode        = ExecMode::LayerSplit;
	ls_opts.first_gpu   = GpuChoice::Metal;
	ls_opts.second_gpu  = GpuChoice::Cpu;
	ls_opts.split_layer = 1u;
	ls_opts.wire_f32    = true;
	EngineOptions es_opts;
	es_opts.mode         = ExecMode::ExpertSplit;
	es_opts.first_gpu    = GpuChoice::Metal;
	es_opts.second_gpu   = GpuChoice::Cpu;
	es_opts.expert_ratio = 0.5f;
	es_opts.wire_f32     = true;
	EngineOptions pd_opts;
	pd_opts.mode        = ExecMode::PrefillDecode;
	pd_opts.prefill_gpu = GpuChoice::Metal;
	pd_opts.decode_gpu  = GpuChoice::Cpu;

	for (int64_t only_at : {int64_t(-1), int64_t(3)}) {
		std::vector<int32_t> c_t, m_t, l_t, e_t, p_t;
		std::vector<float>   c_p, m_p, l_p, e_p, p_p;
		run_steer_topo("SingleCpu", cpu_opts, only_at, c_t, c_p);
		run_steer_topo("SingleMetal", mtl_opts, only_at, m_t, m_p);
		run_steer_topo("LayerSplit", ls_opts, only_at, l_t, l_p);
		run_steer_topo("ExpertSplit", es_opts, only_at, e_t, e_p);
		run_steer_topo("PrefillDecode", pd_opts, only_at, p_t, p_p);
		auto check_sp = [&](const char *lbl, const std::vector<int32_t> &t, const std::vector<float> &p) {
			CHECK(t == c_t, std::string(lbl) + ": steered tokens mismatch vs SingleCpu");
			CHECK(p.size() == c_p.size(), std::string(lbl) + ": steered prob count mismatch");
			for (size_t i = 0u; i < p.size(); ++i)
				CHECK(std::fabs(p[i] - c_p[i]) < 1e-3f, std::string(lbl) + ": steered prob mismatch");
		};
		check_sp("SingleMetal", m_t, m_p);
		check_sp("LayerSplit", l_t, l_p);
		check_sp("ExpertSplit", e_t, e_p);
		check_sp("PrefillDecode", p_t, p_p);
	}

	/* 2. Multi-topology PLE score_sequence (disable_lookup=false & true) parity */
	auto run_score_topo = [&](const char *label, const EngineOptions &base_opts,
				  ScoreSequenceResult &on_out, ScoreSequenceResult &off_out) {
		EngineOptions opts = base_opts;
		opts.model_path    = ple_path;
		opts.context_len   = 64u;
		opts.prefill_chunk = 4u;
		opts.kv_pool_tokens = 64u;
		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(opts, &err) == 0, std::string(label) + ": ple init failed: " + err);
		const std::vector<int32_t> seq = {3, 4, 5, 6, 7, 8, 9, 10};
		ScoreSequenceOptions o_on;
		o_on.score_start_pos = 3u;
		o_on.top_k           = 5u;
		CHECK(eng.score_sequence(seq, o_on, on_out, &err) == 0,
		      std::string(label) + ": score_sequence(on) failed: " + err);
		auto off_plan             = std::make_shared<scope::ScopePlan>();
		off_plan->disable_lookup  = true;
		off_plan->steer_signature = 0xB6B6ull;
		ScoreSequenceOptions o_off;
		o_off.scope_plan      = std::move(off_plan);
		o_off.score_start_pos = 3u;
		o_off.top_k           = 5u;
		CHECK(eng.score_sequence(seq, o_off, off_out, &err) == 0,
		      std::string(label) + ": score_sequence(off) failed: " + err);
	};

	ScoreSequenceResult c_on, c_off, m_on, m_off, l_on, l_off, e_on, e_off, p_on, p_off;
	run_score_topo("SingleCpu", cpu_opts, c_on, c_off);
	run_score_topo("SingleMetal", mtl_opts, m_on, m_off);
	run_score_topo("LayerSplit", ls_opts, l_on, l_off);
	run_score_topo("ExpertSplit", es_opts, e_on, e_off);
	run_score_topo("PrefillDecode", pd_opts, p_on, p_off);

	CHECK(c_on.target_logprobs.size() == 4u && c_off.target_logprobs.size() == 4u,
	      "score_sequence expected 4 rows");
	float ple_delta = 0.0f;
	for (size_t i = 0u; i < c_on.target_logprobs.size(); ++i)
		ple_delta = std::max(ple_delta, std::fabs(c_on.target_logprobs[i] - c_off.target_logprobs[i]));
	CHECK(ple_delta > 1e-4f, "PLE disable_lookup produced no delta on qwen4exp");

	auto check_sc = [&](const char *lbl, const ScoreSequenceResult &got, const ScoreSequenceResult &ref) {
		CHECK(got.target_ids == ref.target_ids, std::string(lbl) + ": target_ids mismatch");
		CHECK(got.target_logprobs.size() == ref.target_logprobs.size(), std::string(lbl) + ": lp size mismatch");
		for (size_t i = 0u; i < got.target_logprobs.size(); ++i) {
			CHECK(std::fabs(got.target_logprobs[i] - ref.target_logprobs[i]) < 2e-3f,
			      std::string(lbl) + ": target_logprobs mismatch vs SingleCpu");
			CHECK(got.top_ids[i].size() == ref.top_ids[i].size() &&
			      got.top_ids[i][0] == ref.top_ids[i][0],
			      std::string(lbl) + ": top-1 id mismatch vs SingleCpu");
		}
	};
	check_sc("SingleMetal(on)", m_on, c_on);
	check_sc("SingleMetal(off)", m_off, c_off);
	check_sc("LayerSplit(on)", l_on, c_on);
	check_sc("LayerSplit(off)", l_off, c_off);
	check_sc("ExpertSplit(on)", e_on, c_on);
	check_sc("ExpertSplit(off)", e_off, c_off);
	check_sc("PrefillDecode(on)", p_on, c_on);
	check_sc("PrefillDecode(off)", p_off, c_off);

	std::printf("[PASS] test_dual_gpu_engine_multi_topology_steer_and_lookup\n");
}

/* ------------------------------------------------------------------------ */
/* Test 7: Error paths & batched lens projection (>1 row)                   */
/* ------------------------------------------------------------------------ */

void test_error_paths_and_batched_lens()
{
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_err_" + std::to_string(::getpid())));
	const std::string llama_path = (tmp.path() / "llama.gguf").string();
	const std::string moe_path   = (tmp.path() / "moe.gguf").string();
	const std::string ink2_path  = (tmp.path() / "ink2.gguf").string();
	CHECK(!write_mini_llama_gguf(llama_path, 88u).empty(), "write llama failed");
	CHECK(!write_qwen_scope_gguf(moe_path, false, 89u).empty(), "write moe failed");
	CHECK(!ink2_synth::write_model(ink2_path, 90u).empty(), "write ink2 failed");

	std::string err;
	std::unique_ptr<ModelStore> s_llama, s_moe, s_ink2;
	ModelConfig c_llama, c_moe, c_ink2;
	CHECK(open_model_store(llama_path, s_llama, &err) == 0 && s_llama->parse_model_config(c_llama, &err) == 0,
	      "llama store failed");
	CHECK(open_model_store(moe_path, s_moe, &err) == 0 && s_moe->parse_model_config(c_moe, &err) == 0,
	      "moe store failed");
	CHECK(open_model_store(ink2_path, s_ink2, &err) == 0 && s_ink2->parse_model_config(c_ink2, &err) == 0,
	      "ink2 store failed");

	float buf_in[64]{}, buf_out[64]{};

	/* 1. !has_head_ -> -ENOTSUP */
	{
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl->load_model(*s_llama, c_llama, 0u, 1u, false, false) == 0, "nohead load failed");
		CHECK(mtl->scope_capability()->collapse_hc_hidden(buf_in, 1u, buf_out) == -ENOTSUP,
		      "MetalBackend !has_head_ collapse must return -ENOTSUP");
		CHECK(mtl->scope_capability()->project_hidden_to_logits(buf_in, 1u, buf_out) ==
		              -ENOTSUP,
		      "MetalBackend !has_head_ project must return -ENOTSUP");

		auto ink = create_inkling2_metal_backend(nullptr);
		CHECK(ink->load_model(*s_ink2, c_ink2, 0u, 1u, false, false) == 0, "ink2 nohead load failed");
		CHECK(ink->scope_capability()->collapse_hc_hidden(buf_in, 1u, buf_out) == -ENOTSUP,
		      "Inkling2MetalBackend !has_head_ collapse must return -ENOTSUP");
		CHECK(ink->scope_capability()->project_hidden_to_logits(buf_in, 1u, buf_out) ==
		              -ENOTSUP,
		      "Inkling2MetalBackend !has_head_ project must return -ENOTSUP");
	}

	/* 2. experts_only_ -> -ENOTSUP */
	{
		auto mtl = create_metal_backend(nullptr);
		CHECK(mtl->load_model(*s_moe, c_moe, 0u, 1u, false, false, ExpertSlice{0u, 2u}) == 0,
		      "experts_only load failed");
		CHECK(mtl->scope_capability()->collapse_hc_hidden(buf_in, 1u, buf_out) == -ENOTSUP,
		      "MetalBackend experts_only collapse must return -ENOTSUP");
		CHECK(mtl->scope_capability()->project_hidden_to_logits(buf_in, 1u, buf_out) ==
		              -ENOTSUP,
		      "MetalBackend experts_only project must return -ENOTSUP");

		auto ink = create_inkling2_metal_backend(nullptr);
		CHECK(ink->load_model(*s_ink2, c_ink2, 0u, 1u, false, false, ExpertSlice{0u, 2u}) == 0,
		      "ink2 experts_only load failed");
		CHECK(ink->scope_capability()->collapse_hc_hidden(buf_in, 1u, buf_out) == -ENOTSUP,
		      "Inkling2MetalBackend experts_only collapse must return -ENOTSUP");
		CHECK(ink->scope_capability()->project_hidden_to_logits(buf_in, 1u, buf_out) ==
		              -ENOTSUP,
		      "Inkling2MetalBackend experts_only project must return -ENOTSUP");
	}

	/* 3. Invalid args (-EINVAL) + batched n_rows > 1 parity on MetalBackend */
	{
		auto cpu = create_cpu_backend();
		auto mtl = create_metal_backend(nullptr);
		CHECK(cpu->load_model(*s_llama, c_llama, 0u, c_llama.n_layers, true, true) == 0 &&
			      mtl->load_model(*s_llama, c_llama, 0u, c_llama.n_layers, true, true) == 0,
		      "llama full load failed");
		CHECK(mtl->scope_capability()->collapse_hc_hidden(nullptr, 1u, buf_out) == -EINVAL,
		      "null res_rows -> -EINVAL");
		CHECK(mtl->scope_capability()->collapse_hc_hidden(buf_in, 1u, nullptr) == -EINVAL,
		      "null d_model_out -> -EINVAL");
		CHECK(mtl->scope_capability()->collapse_hc_hidden(buf_in, 0u, buf_out) == -EINVAL,
		      "0 rows collapse -> -EINVAL");
		CHECK(mtl->scope_capability()->project_hidden_to_logits(nullptr, 1u, buf_out) ==
		              -EINVAL,
		      "null d_model_rows -> -EINVAL");
		CHECK(mtl->scope_capability()->project_hidden_to_logits(buf_in, 1u, nullptr) ==
		              -EINVAL,
		      "null logits_out -> -EINVAL");
		CHECK(mtl->scope_capability()->project_hidden_to_logits(buf_in, 0u, buf_out) ==
		              -EINVAL,
		      "0 rows project -> -EINVAL");

		auto ink = create_inkling2_metal_backend(nullptr);
		CHECK(ink->load_model(*s_ink2, c_ink2, 0u, c_ink2.n_layers, true, true) == 0, "ink2 full load failed");
		CHECK(ink->scope_capability()->collapse_hc_hidden(nullptr, 1u, buf_out) == -EINVAL,
		      "ink2 null res_rows -> -EINVAL");
		CHECK(ink->scope_capability()->collapse_hc_hidden(buf_in, 0u, buf_out) == -EINVAL,
		      "ink2 0 rows collapse -> -EINVAL");
		CHECK(ink->scope_capability()->project_hidden_to_logits(nullptr, 1u, buf_out) ==
		              -EINVAL,
		      "ink2 null d_model -> -EINVAL");
		CHECK(ink->scope_capability()->project_hidden_to_logits(buf_in, 0u, buf_out) ==
		              -EINVAL,
		      "ink2 0 rows project -> -EINVAL");

		std::mt19937 rng(91u);
		const uint32_t n_rows = 5u;
		const std::vector<float> rows = rand_f32(rng, static_cast<size_t>(n_rows) * c_llama.d_model, 0.5f);
		std::vector<float> logits_cpu(static_cast<size_t>(n_rows) * c_llama.vocab_size, 0.0f);
		std::vector<float> logits_mtl(static_cast<size_t>(n_rows) * c_llama.vocab_size, 0.0f);
		CHECK(cpu->scope_capability()->project_hidden_to_logits(rows.data(), n_rows,
		                                                        logits_cpu.data()) == 0,
		      "cpu batched project failed");
		CHECK(mtl->scope_capability()->project_hidden_to_logits(rows.data(), n_rows,
		                                                        logits_mtl.data()) == 0,
		      "mtl batched project failed");
		CHECK(max_rel_diff(logits_mtl, logits_cpu) < 1e-4, "batched project_hidden_to_logits mismatch");
	}

	std::printf("[PASS] test_error_paths_and_batched_lens\n");
}

/* ------------------------------------------------------------------------ */
/* Test 8: Wave 4 harvest_hidden_sequence & project_hidden_to_logits        */
/*         across Metal 4 topologies (Dense, MoE ExpertSplit, Inkling2)     */
/* ------------------------------------------------------------------------ */

bool write_gpt2_llama_gguf(const std::string &path, uint32_t n_layers, uint32_t seed)
{
	using namespace ink2_synth;
	const uint32_t D = 32u, H = 2u, Hkv = 2u, FF = 64u;
	std::vector<std::string> vocab;
	for (char c = 'a'; c <= 'z'; ++c)
		vocab.emplace_back(1u, c);
	for (char c = '0'; c <= '9'; ++c)
		vocab.emplace_back(1u, c);
	vocab.push_back("\xC4\xA0");
	vocab.push_back("\xC4\x8A");
	vocab.push_back(":");
	vocab.push_back(".");
	vocab.push_back(",");
	vocab.push_back("<|eos|>");
	const uint32_t V = static_cast<uint32_t>(vocab.size());

	Synth      s(seed);
	GgufWriter w;
	w.str("general.architecture", "llama");
	w.u32("llama.block_count", n_layers);
	w.u32("llama.context_length", 256u);
	w.u32("llama.embedding_length", D);
	w.u32("llama.feed_forward_length", FF);
	w.u32("llama.attention.head_count", H);
	w.u32("llama.attention.head_count_kv", Hkv);
	w.f32("llama.attention.layer_norm_rms_epsilon", 1e-5f);
	w.str("tokenizer.ggml.model", "gpt2");
	w.str_arr("tokenizer.ggml.tokens", vocab);
	w.u32("tokenizer.ggml.eos_token_id", V - 1u);

	w.tensor("token_embd.weight", {D, V}, kTypeF32, s.f32(D * V, 0.25f));
	w.tensor("output_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
	w.tensor("output.weight", {D, V}, kTypeF32, s.f32(D * V, 0.25f));
	for (uint32_t l = 0u; l < n_layers; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.tensor(p + "attn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
		w.tensor(p + "attn_q.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "attn_k.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "attn_v.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "attn_output.weight", {D, D}, kTypeF32, s.f32(D * D, 0.12f));
		w.tensor(p + "ffn_norm.weight", {D}, kTypeF32, s.f32(D, 0.05f, 1.0f));
		w.tensor(p + "ffn_gate.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.12f));
		w.tensor(p + "ffn_up.weight", {D, FF}, kTypeF32, s.f32(D * FF, 0.12f));
		w.tensor(p + "ffn_down.weight", {FF, D}, kTypeF32, s.f32(FF * D, 0.12f));
	}
	return w.write(path);
}

void test_metal_harvest_and_project_multi_topology()
{
	const int fails_before = g_fails;
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_harvest_" + std::to_string(::getpid())));
	const std::string llama_path = (tmp.path() / "llama.gguf").string();
	const std::string moe_path   = (tmp.path() / "moe.gguf").string();
	const std::string ink2_path  = (tmp.path() / "ink2.gguf").string();
	const std::string mhc_path   = (tmp.path() / "qwen4exp.gguf").string();
	CHECK(!write_mini_llama_gguf(llama_path, 101u).empty(), "write llama failed");
	CHECK(!write_qwen_scope_gguf(moe_path, false, 102u).empty(), "write moe failed");
	CHECK(!ink2_synth::write_model(ink2_path, 103u).empty(), "write ink2 failed");
	CHECK(!write_qwen_scope_gguf(mhc_path, true, 104u).empty(), "write qwen4exp failed");
	if (g_fails != fails_before)
		return;

	struct HarvestOut {
		uint32_t                        n_depth = 0u;
		uint32_t                        d_model = 0u;
		uint32_t                        vocab   = 0u;
		uint32_t                        hc_mult = 1u;
		std::vector<uint32_t>           pos;
		std::vector<std::vector<float>> h;
		std::vector<std::vector<float>> logits;
		std::vector<float>              proj;
	};

	auto run_harvest = [&](const char *label,
			       const EngineOptions &base_opts,
			       const std::string &model_path,
			       const std::vector<int32_t> &seq,
			       uint32_t start_pos,
			       uint32_t stride,
			       HarvestOut &out) {
		out = HarvestOut{};
		EngineOptions opts  = base_opts;
		opts.model_path     = model_path;
		opts.context_len    = 64u;
		opts.prefill_chunk  = 4u;
		opts.kv_pool_tokens = 64u;

		DualGpuEngine eng;
		std::string   err;
		CHECK(eng.init(opts, &err) == 0, std::string(label) + ": init failed: " + err);
		out.n_depth = eng.config().is_inkling2()
				  ? eng.config().inkling2.n_visits(eng.config().n_layers)
				  : eng.config().n_layers;
		out.d_model = eng.config().d_model;
		out.vocab   = eng.config().vocab_size;
		out.hc_mult = eng.config().hc_mult;

		DualGpuEngine::HarvestHiddenOptions hopts;
		hopts.harvest_start_pos = start_pos;
		hopts.stride            = stride;
		hopts.need_logits       = true;

		int rc = eng.harvest_hidden_sequence(
		    seq, hopts,
		    [&](uint32_t pos, int32_t, const float *h_ld, const float *logits) -> bool {
			    out.pos.push_back(pos);
			    out.h.emplace_back(h_ld, h_ld + static_cast<size_t>(out.n_depth) * out.d_model);
			    if (logits)
				    out.logits.emplace_back(logits, logits + out.vocab);
			    return true;
		    },
		    &err);
		CHECK(rc == 0, std::string(label) + ": harvest_hidden_sequence failed: " + err);
		CHECK(!out.pos.empty(), std::string(label) + ": empty harvest output");
		CHECK(out.logits.size() == out.pos.size(), std::string(label) + ": missing logits");

		/* Project all harvested final-layer rows in one batch and verify against step logits */
		const uint32_t     n_rows = static_cast<uint32_t>(out.h.size());
		std::vector<float> last_rows(static_cast<size_t>(n_rows) * out.d_model, 0.0f);
		for (uint32_t r = 0u; r < n_rows; ++r) {
			const float *src = out.h[r].data() + static_cast<size_t>(out.n_depth - 1u) * out.d_model;
			std::memcpy(last_rows.data() + static_cast<size_t>(r) * out.d_model,
				    src, static_cast<size_t>(out.d_model) * sizeof(float));
		}
		out.proj.assign(static_cast<size_t>(n_rows) * out.vocab, 0.0f);
		CHECK(eng.project_hidden_to_logits(last_rows.data(), n_rows, out.proj.data(), &err) == 0,
		      std::string(label) + ": project_hidden_to_logits failed: " + err);
		if (!eng.config().is_inkling2()) {
			for (uint32_t r = 0u; r < n_rows; ++r) {
				std::vector<float> got_row(out.proj.begin() + static_cast<ptrdiff_t>(r * out.vocab),
							   out.proj.begin() + static_cast<ptrdiff_t>((r + 1u) * out.vocab));
				const double diff = max_rel_diff(got_row, out.logits[r]);
				CHECK(diff < 1e-4, std::string(label) + ": project vs harvest logits rel_diff=" + std::to_string(diff));
			}
		}
		eng.shutdown();
	};

	auto check_harvest_parity = [&](const char *label, const HarvestOut &got, const HarvestOut &ref) {
		CHECK(got.n_depth == ref.n_depth, std::string(label) + ": n_depth mismatch");
		CHECK(got.pos == ref.pos, std::string(label) + ": harvested positions mismatch");
		CHECK(got.h.size() == ref.h.size(), std::string(label) + ": row count mismatch");
		CHECK(got.logits.size() == got.h.size() && ref.logits.size() == ref.h.size(),
		      std::string(label) + ": logits count mismatch");
		double worst_h = 0.0, worst_l = 0.0;
		for (size_t i = 0u; i < got.h.size(); ++i) {
			worst_h = std::max(worst_h, max_rel_diff(got.h[i], ref.h[i]));
			worst_l = std::max(worst_l, max_rel_diff(got.logits[i], ref.logits[i]));
		}
		const double worst_p = max_rel_diff(got.proj, ref.proj);
		CHECK(worst_h < 1e-3, std::string(label) + ": hidden rel_diff=" + std::to_string(worst_h));
		CHECK(worst_l < 1e-3, std::string(label) + ": logits rel_diff=" + std::to_string(worst_l));
		CHECK(worst_p < 1e-3, std::string(label) + ": project rel_diff=" + std::to_string(worst_p));
	};

	EngineOptions cpu_opts;
	cpu_opts.mode = ExecMode::SingleCpu;
	EngineOptions mtl_opts;
	mtl_opts.mode = ExecMode::SingleMetal;
	EngineOptions ls_opts;
	ls_opts.mode        = ExecMode::LayerSplit;
	ls_opts.first_gpu   = GpuChoice::Metal;
	ls_opts.second_gpu  = GpuChoice::Cpu;
	ls_opts.split_layer = 1u;
	ls_opts.wire_f32    = true;
	EngineOptions es_opts;
	es_opts.mode         = ExecMode::ExpertSplit;
	es_opts.first_gpu    = GpuChoice::Metal;
	es_opts.second_gpu   = GpuChoice::Cpu;
	es_opts.expert_ratio = 0.5f;
	es_opts.wire_f32     = true;
	EngineOptions pd_opts;
	pd_opts.mode        = ExecMode::PrefillDecode;
	pd_opts.prefill_gpu = GpuChoice::Metal;
	pd_opts.decode_gpu  = GpuChoice::Cpu;

	/* 1. Dense Llama across SingleMetal, LayerSplit, PrefillDecode + stride=2 */
	{
		const std::vector<int32_t> seq = {1, 3, 5, 7, 9, 11, 13, 15};
		HarvestOut c1, m1, l1, p1;
		run_harvest("llama_cpu", cpu_opts, llama_path, seq, 2u, 1u, c1);
		run_harvest("llama_metal", mtl_opts, llama_path, seq, 2u, 1u, m1);
		run_harvest("llama_layersplit", ls_opts, llama_path, seq, 2u, 1u, l1);
		run_harvest("llama_prefilldecode", pd_opts, llama_path, seq, 2u, 1u, p1);
		if (g_fails != fails_before)
			return;
		CHECK(c1.pos == std::vector<uint32_t>({2u, 3u, 4u, 5u, 6u, 7u}), "llama stride=1 positions");
		check_harvest_parity("llama_SingleMetal", m1, c1);
		check_harvest_parity("llama_LayerSplit", l1, c1);
		check_harvest_parity("llama_PrefillDecode", p1, c1);
		if (g_fails != fails_before)
			return;

		HarvestOut c2, m2;
		run_harvest("llama_cpu_s2", cpu_opts, llama_path, seq, 2u, 2u, c2);
		run_harvest("llama_metal_s2", mtl_opts, llama_path, seq, 2u, 2u, m2);
		if (g_fails != fails_before)
			return;
		CHECK(c2.pos == std::vector<uint32_t>({2u, 4u, 6u}), "llama stride=2 positions");
		check_harvest_parity("llama_SingleMetal_stride2", m2, c2);
		for (size_t i = 0u; i < m2.h.size(); ++i)
			CHECK(max_rel_diff(m2.h[i], c1.h[i * 2u]) < 1e-3, "stride=2 hidden vs stride=1 slice");
		if (g_fails != fails_before)
			return;
	}

	/* 2. MoE ExpertSplit (Metal + CPU) + stride=2 */
	{
		const std::vector<int32_t> seq = {2, 4, 6, 8, 10, 12, 14, 16};
		HarvestOut c1, e1, c2, e2;
		run_harvest("moe_cpu", cpu_opts, moe_path, seq, 2u, 1u, c1);
		run_harvest("moe_expertsplit", es_opts, moe_path, seq, 2u, 1u, e1);
		if (g_fails != fails_before)
			return;
		check_harvest_parity("moe_ExpertSplit", e1, c1);
		run_harvest("moe_cpu_s2", cpu_opts, moe_path, seq, 2u, 2u, c2);
		run_harvest("moe_expertsplit_s2", es_opts, moe_path, seq, 2u, 2u, e2);
		if (g_fails != fails_before)
			return;
		CHECK(c2.pos == std::vector<uint32_t>({2u, 4u, 6u}), "moe stride=2 positions");
		check_harvest_parity("moe_ExpertSplit_stride2", e2, c2);
		if (g_fails != fails_before)
			return;
	}

	/* 3. Inkling2 (SingleMetal & LayerSplit) verifying depth visits n_depth = n_visits(n_layers) */
	{
		const std::vector<int32_t> seq = {0, 1, 2, 3, 4, 5, 6, 7};
		EngineOptions ink_ls = ls_opts;
		ink_ls.split_layer   = 2u;
		HarvestOut c1, m1, l1, c2, m2;
		run_harvest("ink2_cpu", cpu_opts, ink2_path, seq, 3u, 1u, c1);
		run_harvest("ink2_metal", mtl_opts, ink2_path, seq, 3u, 1u, m1);
		run_harvest("ink2_layersplit", ink_ls, ink2_path, seq, 3u, 1u, l1);
		if (g_fails != fails_before)
			return;
		CHECK(c1.n_depth == ink2_synth::kLayers + (ink2_synth::kPasses - 1u) * (ink2_synth::kLoopEnd - ink2_synth::kLoopStart),
		      "ink2 unexpected depth visit count");
		CHECK(c1.pos == std::vector<uint32_t>({3u, 4u, 5u, 6u, 7u}), "ink2 positions");
		check_harvest_parity("ink2_SingleMetal", m1, c1);
		check_harvest_parity("ink2_LayerSplit", l1, c1);
		if (g_fails != fails_before)
			return;

		run_harvest("ink2_cpu_s2", cpu_opts, ink2_path, seq, 2u, 2u, c2);
		run_harvest("ink2_metal_s2", mtl_opts, ink2_path, seq, 2u, 2u, m2);
		if (g_fails != fails_before)
			return;
		CHECK(c2.pos == std::vector<uint32_t>({2u, 4u, 6u}), "ink2 stride=2 positions");
		check_harvest_parity("ink2_SingleMetal_stride2", m2, c2);
		if (g_fails != fails_before)
			return;
	}

	/* 4. 2-stream mHC qwen4exp (hc_mult > 1) across SingleMetal & LayerSplit (Metal + CPU) */
	{
		const std::vector<int32_t> seq = {1, 2, 3, 4, 5, 6, 7, 8};
		HarvestOut c1, m1, l1, c2, m2;
		run_harvest("mhc_cpu", cpu_opts, mhc_path, seq, 2u, 1u, c1);
		run_harvest("mhc_metal", mtl_opts, mhc_path, seq, 2u, 1u, m1);
		run_harvest("mhc_layersplit", ls_opts, mhc_path, seq, 2u, 1u, l1);
		if (g_fails != fails_before)
			return;
		CHECK(c1.hc_mult > 1u, "expected qwen4exp hc_mult > 1");
		CHECK(c1.pos == std::vector<uint32_t>({2u, 3u, 4u, 5u, 6u, 7u}), "mhc stride=1 positions");
		check_harvest_parity("mhc_SingleMetal", m1, c1);
		check_harvest_parity("mhc_LayerSplit", l1, c1);
		if (g_fails != fails_before)
			return;

		run_harvest("mhc_cpu_s2", cpu_opts, mhc_path, seq, 2u, 2u, c2);
		run_harvest("mhc_metal_s2", mtl_opts, mhc_path, seq, 2u, 2u, m2);
		if (g_fails != fails_before)
			return;
		CHECK(c2.pos == std::vector<uint32_t>({2u, 4u, 6u}), "mhc stride=2 positions");
		check_harvest_parity("mhc_SingleMetal_stride2", m2, c2);
		if (g_fails != fails_before)
			return;
	}

	if (g_fails == fails_before)
		std::printf("[PASS] test_metal_harvest_and_project_multi_topology\n");
}

/* ------------------------------------------------------------------------ */
/* Test 9: Wave 4 live Metal 4 J-lens learn + Concept learn/calibrate jobs  */
/* ------------------------------------------------------------------------ */

void test_metal_wave4_jlens_and_concept_jobs()
{
	const int fails_before = g_fails;
	ScopedTempDir tmp(fs::temp_directory_path() / ("cinder_scope_metal_wave4_" + std::to_string(::getpid())));
	const fs::path model_p   = tmp.path() / "llama2.gguf";
	const fs::path scope_mtl = tmp.path() / "scope_mtl";
	const fs::path scope_cpu = tmp.path() / "scope_cpu";
	CHECK(write_gpt2_llama_gguf(model_p.string(), 2u, 33u), "write_gpt2_llama_gguf failed");
	auto init_env = [&](ExecMode mode, const fs::path &scope_dir, const std::string &model_id,
			    DualGpuEngine &eng, std::shared_ptr<scope::ScopeStore> &store,
			    std::mutex &mu, scope::ScopeJobManager &mgr) {
		EngineOptions eopts;
		eopts.model_path     = model_p.string();
		eopts.mode           = mode;
		eopts.context_len    = 128u;
		eopts.prefill_chunk  = 8u;
		eopts.kv_pool_tokens = 128u;
		std::string err;
		CHECK(eng.init(eopts, &err) == 0, "DualGpuEngine::init failed: " + err);

		store = std::make_shared<scope::ScopeStore>();
		CHECK(store->open(scope_dir.string(), &err) == 0, "ScopeStore::open failed: " + err);
		scope::ScopeModelRecord mrec;
		mrec.model_id      = model_id;
		mrec.checkpoint_id = model_id;
		mrec.n_layers      = eng.config().n_layers;
		mrec.d_model       = eng.config().d_model;
		CHECK(store->upsert_model(mrec, &err) == 0, "upsert_model failed: " + err);

		auto excl = [&](const std::string &,
				std::function<int(DualGpuEngine &, std::string *)> fn,
				std::atomic<bool> *,
				std::string *rerr) -> int {
			std::lock_guard<std::mutex> lk(mu);
			return fn(eng, rerr);
		};
		auto gen = [&](const GenerateRequest &req, std::string &text_out, std::string *rerr) -> int {
			std::lock_guard<std::mutex> lk(mu);
			text_out.clear();
			RunStats st;
			return eng.generate(
			    req, st,
			    [&](int32_t, const std::string &piece) { text_out.append(piece); },
			    rerr);
		};
		mgr.bind(&eng, store, model_id, excl, gen);
	};

	DualGpuEngine                      eng_mtl, eng_cpu;
	std::shared_ptr<scope::ScopeStore> store_mtl, store_cpu;
	std::mutex                         mu_mtl, mu_cpu;
	scope::ScopeJobManager             mgr_mtl, mgr_cpu;
	init_env(ExecMode::SingleMetal, scope_mtl, "synth-w4-mtl", eng_mtl, store_mtl, mu_mtl, mgr_mtl);
	init_env(ExecMode::SingleCpu, scope_cpu, "synth-w4-cpu", eng_cpu, store_cpu, mu_cpu, mgr_cpu);
	if (g_fails != fails_before)
		return;

	std::string err;

	/* 1. plan_lens_learn + start_lens_learn (2 windows, stride 2) on Metal 4 vs CPU */
	JsonValue jplan_mtl, jplan_cpu;
	CHECK(mgr_mtl.plan_lens_learn("synth-w4-mtl", "", "", 2u, 16u, jplan_mtl, &err) == 0,
	      "plan_lens_learn(metal) failed: " + err);
	CHECK(mgr_cpu.plan_lens_learn("synth-w4-cpu", "", "", 2u, 16u, jplan_cpu, &err) == 0,
	      "plan_lens_learn(cpu) failed: " + err);
	CHECK(jplan_mtl["kind"].as_string() == "default" && jplan_mtl["resume"].as_int() == 0,
	      "unexpected plan_lens_learn metadata");

	scope::LensLearnRequest lreq_mtl, lreq_cpu;
	lreq_mtl.model         = "synth-w4-mtl";
	lreq_mtl.windows       = 2u;
	lreq_mtl.window_tokens = 16u;
	lreq_mtl.stride        = 2u;
	lreq_cpu.model         = "synth-w4-cpu";
	lreq_cpu.windows       = 2u;
	lreq_cpu.window_tokens = 16u;
	lreq_cpu.stride        = 2u;

	std::string jid_mtl, jid_cpu;
	CHECK(mgr_mtl.start_lens_learn(lreq_mtl, jid_mtl, &err) == 0, "start_lens_learn(metal) failed: " + err);
	mgr_mtl.wait_idle();
	CHECK(mgr_cpu.start_lens_learn(lreq_cpu, jid_cpu, &err) == 0, "start_lens_learn(cpu) failed: " + err);
	mgr_cpu.wait_idle();

	JsonValue snap_mtl = mgr_mtl.get_jobs_json();
	CHECK(snap_mtl["latest"].is_object() && snap_mtl["latest"]["job"].as_string() == jid_mtl,
	      "latest metal jlens job mismatch");
	CHECK(snap_mtl["latest"]["outcome"].as_string() == "done", "metal jlens outcome != done");
	CHECK(snap_mtl["latest"]["eta"].is_null(), "metal jlens completed job eta must be null");
	CHECK(snap_mtl["latest"]["result"]["windows"].as_int() == 2, "metal jlens windows != 2");
	CHECK(snap_mtl["latest"]["result"]["heldout"]["hit10"].is_number(), "metal jlens missing hit10");
	const double hit10 = snap_mtl["latest"]["result"]["heldout"]["hit10"].as_double();
	CHECK(std::isfinite(hit10) && hit10 >= 0.0 && hit10 <= 1.0, "metal jlens hit10 out of [0,1]");

	const auto lenses_mtl = store_mtl->list_lenses("synth-w4-mtl", eng_mtl.config().n_layers, eng_mtl.config().d_model);
	const auto lenses_cpu = store_cpu->list_lenses("synth-w4-cpu", eng_cpu.config().n_layers, eng_cpu.config().d_model);
	CHECK(!lenses_mtl.empty() && !lenses_cpu.empty(), "missing saved learned lenses");
	CHECK(fs::is_regular_file(fs::path(lenses_mtl.front().dir) / "jlens.safetensors"),
	      "jlens.safetensors missing on disk");

	scope::LoadedJlens jl_mtl, jl_cpu;
	CHECK(jl_mtl.load_from_dir(lenses_mtl.front().dir, eng_mtl.config().n_layers, eng_mtl.config().d_model, &err) == 0,
	      "jl_mtl load_from_dir failed: " + err);
	CHECK(jl_cpu.load_from_dir(lenses_cpu.front().dir, eng_cpu.config().n_layers, eng_cpu.config().d_model, &err) == 0,
	      "jl_cpu load_from_dir failed: " + err);
	CHECK(jl_mtl.has_edit_band, "jl_mtl missing edit_band");
	CHECK(jl_mtl.fitted_layer_count() == eng_mtl.config().n_layers, "jl_mtl incomplete layer fit");

	/* Compare fitted J-lens matrices and transformed predictions against CPU-fitted oracle */
	const uint32_t L = eng_mtl.config().n_layers;
	const uint32_t D = eng_mtl.config().d_model;
	const uint32_t V = eng_mtl.config().vocab_size;
	for (uint32_t l = 0u; l < L; ++l) {
		const double wdiff = max_rel_diff(jl_mtl.weights[l], jl_cpu.weights[l]);
		CHECK(wdiff < 5e-3, "J-lens matrix layer " + std::to_string(l) + " rel_diff=" + std::to_string(wdiff));
	}
	std::vector<float> probe_h_mtl, probe_h_cpu;
	DualGpuEngine::HarvestHiddenOptions hopts;
	hopts.harvest_start_pos = 3u;
	CHECK(eng_mtl.harvest_hidden_sequence({0, 1, 2, 3}, hopts,
					      [&](uint32_t, int32_t, const float *h_ld, const float *) {
						      probe_h_mtl.assign(h_ld, h_ld + static_cast<size_t>(L) * D);
						      return true;
					      },
					      &err) == 0,
	      "probe harvest metal failed");
	CHECK(eng_cpu.harvest_hidden_sequence({0, 1, 2, 3}, hopts,
					      [&](uint32_t, int32_t, const float *h_ld, const float *) {
						      probe_h_cpu.assign(h_ld, h_ld + static_cast<size_t>(L) * D);
						      return true;
					      },
					      &err) == 0,
	      "probe harvest cpu failed");
	std::vector<float> pred_h_mtl(static_cast<size_t>(L) * D, 0.0f);
	std::vector<float> pred_h_cpu(static_cast<size_t>(L) * D, 0.0f);
	for (uint32_t l = 0u; l < L; ++l) {
		scope::apply_jlens_row(jl_mtl, l, probe_h_mtl.data() + static_cast<size_t>(l) * D,
				       pred_h_mtl.data() + static_cast<size_t>(l) * D);
		scope::apply_jlens_row(jl_cpu, l, probe_h_cpu.data() + static_cast<size_t>(l) * D,
				       pred_h_cpu.data() + static_cast<size_t>(l) * D);
	}
	CHECK(max_rel_diff(pred_h_mtl, pred_h_cpu) < 5e-3,
	      "J-lens hidden prediction rel_diff=" + std::to_string(max_rel_diff(pred_h_mtl, pred_h_cpu)));
	std::vector<float> pred_logits_mtl(static_cast<size_t>(L) * V, 0.0f);
	std::vector<float> pred_logits_cpu(static_cast<size_t>(L) * V, 0.0f);
	CHECK(eng_mtl.project_hidden_to_logits(pred_h_mtl.data(), L, pred_logits_mtl.data(), &err) == 0,
	      "metal J-lens project failed");
	CHECK(eng_cpu.project_hidden_to_logits(pred_h_cpu.data(), L, pred_logits_cpu.data(), &err) == 0,
	      "cpu J-lens project failed");
	CHECK(max_rel_diff(pred_logits_mtl, pred_logits_cpu) < 5e-3,
	      "J-lens logit prediction rel_diff=" + std::to_string(max_rel_diff(pred_logits_mtl, pred_logits_cpu)));
	CHECK(std::fabs(jl_mtl.hit10 - jl_cpu.hit10) < 1e-3f, "J-lens heldout hit10 mismatch vs CPU");

	/* 2. plan_concept_learn + start_concept_learn + standalone start_concept_calibrate on Metal 4 vs CPU */
	const fs::path corpus_file = tmp.path() / "warm_corpus.json";
	{
		std::ofstream ofs(corpus_file);
		ofs << R"({"description":"warm friendly tone","pairs":[)"
		    << R"({"prompt":"hello","positive":"hello warm friend glad to help","neutral":"ok done"},)"
		    << R"({"prompt":"thanks","positive":"so happy to assist you warmly","neutral":"acknowledged"},)"
		    << R"({"prompt":"help","positive":"gladly here with warm care","neutral":"proceed"},)"
		    << R"({"prompt":"bye","positive":"wishing you a wonderful bright day","neutral":"end"}]})";
	}
	JsonValue cplan_mtl, cplan_cpu;
	CHECK(mgr_mtl.plan_concept_learn("warm", "synth-w4-mtl", corpus_file.string(), cplan_mtl, &err) == 0,
	      "plan_concept_learn(metal) failed: " + err);
	CHECK(mgr_cpu.plan_concept_learn("warm", "synth-w4-cpu", corpus_file.string(), cplan_cpu, &err) == 0,
	      "plan_concept_learn(cpu) failed: " + err);
	CHECK(cplan_mtl["source"].as_string() == "corpus", "expected metal source=corpus");
	CHECK(cplan_mtl["taken"].is_null(), "expected metal taken=null");
	CHECK(cplan_cpu["source"].as_string() == "corpus", "expected cpu source=corpus");
	CHECK(cplan_cpu["taken"].is_null(), "expected cpu taken=null");

	scope::ConceptLearnRequest creq_mtl;
	creq_mtl.name        = "warm";
	creq_mtl.description = "warm friendly tone";
	creq_mtl.model       = "synth-w4-mtl";
	creq_mtl.corpus_path = corpus_file.string();
	scope::ConceptLearnRequest creq_cpu = creq_mtl;
	creq_cpu.model                      = "synth-w4-cpu";

	std::string cid_mtl, cid_cpu;
	CHECK(mgr_mtl.start_concept_learn(creq_mtl, cid_mtl, &err) == 0, "start_concept_learn(metal) failed: " + err);
	mgr_mtl.wait_idle();
	CHECK(mgr_cpu.start_concept_learn(creq_cpu, cid_cpu, &err) == 0, "start_concept_learn(cpu) failed: " + err);
	mgr_cpu.wait_idle();

	auto check_learn_snap = [&](const char *tag, JsonValue snap, const std::string &cid) {
		CHECK(snap["latest"]["job"].as_string() == cid, std::string(tag) + ": concept learn job id mismatch");
		CHECK(snap["latest"]["outcome"].as_string() == "done", std::string(tag) + ": concept learn outcome != done");
		CHECK(snap["latest"]["eta"].is_null(), std::string(tag) + ": concept learn completed job eta must be null");
		CHECK(snap["latest"]["result"]["steerable"].is_bool(), std::string(tag) + ": steerable must be bool");
		CHECK(snap["latest"]["result"]["steerable"].as_bool(), std::string(tag) + ": expected concept steerable");
		CHECK(snap["latest"]["result"]["calibration"]["version"].as_int() == scope::kCalibrationVersion,
		      std::string(tag) + ": concept learn calibration version mismatch");
	};
	check_learn_snap("metal", mgr_mtl.get_jobs_json(), cid_mtl);
	check_learn_snap("cpu", mgr_cpu.get_jobs_json(), cid_cpu);

	const fs::path cdir_mtl = fs::path(store_mtl->checkpoint_dir("synth-w4-mtl")) / "concepts" / "warm";
	const fs::path cdir_cpu = fs::path(store_cpu->checkpoint_dir("synth-w4-cpu")) / "concepts" / "warm";
	if (g_fails == fails_before) {
		auto check_dir_files = [&](const char *tag, const fs::path &cdir) {
			CHECK(fs::is_regular_file(cdir / "vectors.safetensors"), std::string(tag) + ": vectors.safetensors missing");
			CHECK(fs::is_regular_file(cdir / "profile.json"), std::string(tag) + ": profile.json missing");
			CHECK(fs::is_regular_file(cdir / "calibration.json"), std::string(tag) + ": calibration.json missing");
			CHECK(fs::is_regular_file(cdir / "chats.json"), std::string(tag) + ": chats.json missing");
		};
		check_dir_files("metal", cdir_mtl);
		check_dir_files("cpu", cdir_cpu);

		std::map<std::string, scope::ScopeTensor> vecs_mtl, vecs_cpu;
		CHECK(scope::read_scope_safetensors((cdir_mtl / "vectors.safetensors").string(), vecs_mtl, &err) == 0,
		      "read_scope_safetensors(metal) failed: " + err);
		CHECK(scope::read_scope_safetensors((cdir_cpu / "vectors.safetensors").string(), vecs_cpu, &err) == 0,
		      "read_scope_safetensors(cpu) failed: " + err);

		auto check_vectors_store = [&](const char *tag, const std::map<std::string, scope::ScopeTensor> &vecs) {
			for (uint32_t l = 0u; l < L; ++l) {
				const std::string lname = "layer_" + std::to_string(l);
				auto it = vecs.find(lname);
				CHECK(it != vecs.end(), std::string(tag) + ": missing " + lname);
				CHECK(it->second.shape == std::vector<uint64_t>({D}) && it->second.data.size() == D,
				      std::string(tag) + ": unexpected shape for " + lname);
				double nsq = 0.0;
				for (float x : it->second.data) {
					CHECK(std::isfinite(x), std::string(tag) + ": non-finite value in " + lname);
					nsq += static_cast<double>(x) * static_cast<double>(x);
				}
				const double l2 = std::sqrt(nsq);
				CHECK(std::fabs(l2 - 1.0) < 1e-4,
				      std::string(tag) + ": non-unit L2 norm in " + lname + ": " + std::to_string(l2));
			}
			auto nit = vecs.find("layer_norms");
			CHECK(nit != vecs.end(), std::string(tag) + ": missing layer_norms");
			CHECK(nit->second.shape == std::vector<uint64_t>({L}) && nit->second.data.size() == L,
			      std::string(tag) + ": unexpected shape for layer_norms");
			for (float x : nit->second.data) {
				CHECK(std::isfinite(x) && x > 0.0f,
				      std::string(tag) + ": non-positive/non-finite layer_norm");
			}
		};
		check_vectors_store("metal", vecs_mtl);
		check_vectors_store("cpu", vecs_cpu);
		if (g_fails == fails_before) {
			for (uint32_t l = 0u; l < L; ++l) {
				const std::string lname = "layer_" + std::to_string(l);
				const double vdiff = max_rel_diff(vecs_mtl.at(lname).data, vecs_cpu.at(lname).data);
				CHECK(vdiff < 5e-3, "concept vector " + lname + " rel_diff=" + std::to_string(vdiff));
			}
			const double ndiff = max_rel_diff(vecs_mtl.at("layer_norms").data, vecs_cpu.at("layer_norms").data);
			CHECK(ndiff < 5e-3, "concept layer_norms rel_diff=" + std::to_string(ndiff));
		}

		auto parse_json_file = [&](const fs::path &p, JsonValue &out) {
			std::ifstream ifs(p);
			std::string   str((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
			CHECK(json_parse(str, out) == 0 && out.is_object(), "invalid json file: " + p.string());
		};

		JsonValue p_mtl, p_cpu;
		parse_json_file(cdir_mtl / "profile.json", p_mtl);
		parse_json_file(cdir_cpu / "profile.json", p_cpu);
		if (g_fails == fails_before) {
			CHECK(p_mtl["name"].as_string() == "warm" && p_cpu["name"].as_string() == "warm",
			      "invalid profile.json name");
			CHECK(p_mtl["reader"].is_object() && p_cpu["reader"].is_object() &&
			      p_mtl["generation"].is_object() && p_cpu["generation"].is_object(),
			      "profile.json missing reader or generation object");
			CHECK(p_mtl["reader"]["layer"].as_int() == p_cpu["reader"]["layer"].as_int(),
			      "profile.json reader.layer mismatch between Metal and CPU");
			CHECK(std::fabs(p_mtl["reader"]["concept"].as_double() - p_cpu["reader"]["concept"].as_double()) < 5e-3,
			      "profile.json reader.concept mismatch between Metal and CPU");
			CHECK(std::fabs(p_mtl["reader"]["control"].as_double() - p_cpu["reader"]["control"].as_double()) < 5e-3,
			      "profile.json reader.control mismatch between Metal and CPU");
			CHECK(std::fabs(p_mtl["generation"]["edge"].as_double() - p_cpu["generation"]["edge"].as_double()) < 1e-6,
			      "profile.json generation.edge mismatch between Metal and CPU");
		}

		auto check_cal_parity = [&](const char *stage) {
			const int cal_fails_before = g_fails;
			JsonValue c_mtl, c_cpu;
			parse_json_file(cdir_mtl / "calibration.json", c_mtl);
			parse_json_file(cdir_cpu / "calibration.json", c_cpu);
			if (g_fails != cal_fails_before)
				return;
			CHECK(c_mtl["version"].as_int() == scope::kCalibrationVersion &&
			      c_cpu["version"].as_int() == scope::kCalibrationVersion,
			      std::string(stage) + ": calibration.json version != 4");
			CHECK(c_mtl["layer"].as_int() == c_cpu["layer"].as_int(),
			      std::string(stage) + ": calibration.json layer mismatch");
			CHECK(std::fabs(c_mtl["default_dose"].as_double() - c_cpu["default_dose"].as_double()) < 1e-6,
			      std::string(stage) + ": calibration.json default_dose mismatch");
			CHECK(c_mtl["good"].as_int() == c_cpu["good"].as_int(),
			      std::string(stage) + ": calibration.json good mismatch");
			CHECK(c_mtl["turns"].as_int() > 0 &&
			      c_mtl["turns"].as_int() == c_cpu["turns"].as_int(),
			      std::string(stage) + ": calibration.json turns mismatch");
		};
		check_cal_parity("learn");

		JsonValue ch_mtl, ch_cpu;
		parse_json_file(cdir_mtl / "chats.json", ch_mtl);
		parse_json_file(cdir_cpu / "chats.json", ch_cpu);
		CHECK(ch_mtl["by_dose"].is_object() && ch_cpu["by_dose"].is_object(),
		      "chats.json missing by_dose object");

		scope::ConceptCalibrateRequest cal_req_mtl;
		cal_req_mtl.name  = "warm";
		cal_req_mtl.model = "synth-w4-mtl";
		scope::ConceptCalibrateRequest cal_req_cpu;
		cal_req_cpu.name  = "warm";
		cal_req_cpu.model = "synth-w4-cpu";

		std::string cal_jid_mtl, cal_jid_cpu;
		CHECK(mgr_mtl.start_concept_calibrate(cal_req_mtl, cal_jid_mtl, &err) == 0,
		      "start_concept_calibrate(metal) failed: " + err);
		mgr_mtl.wait_idle();
		CHECK(mgr_cpu.start_concept_calibrate(cal_req_cpu, cal_jid_cpu, &err) == 0,
		      "start_concept_calibrate(cpu) failed: " + err);
		mgr_cpu.wait_idle();

		auto check_cal_snap = [&](const char *tag, JsonValue snap, const std::string &jid) {
			CHECK(snap["latest"]["job"].as_string() == jid, std::string(tag) + ": concept calibrate job id mismatch");
			CHECK(snap["latest"]["outcome"].as_string() == "done", std::string(tag) + ": concept calibrate outcome != done");
			CHECK(snap["latest"]["eta"].is_null(), std::string(tag) + ": concept calibrate completed job eta must be null");
			CHECK(snap["latest"]["result"]["calibration"]["version"].as_int() == scope::kCalibrationVersion,
			      std::string(tag) + ": concept calibrate version != 4");
		};
		check_cal_snap("metal", mgr_mtl.get_jobs_json(), cal_jid_mtl);
		check_cal_snap("cpu", mgr_cpu.get_jobs_json(), cal_jid_cpu);
		check_cal_parity("calibrate");

		std::string chats_json_mtl, chats_json_cpu;
		CHECK(store_mtl->get_concept_chats_json("synth-w4-mtl", "warm", chats_json_mtl, &err) == 0,
		      "get_concept_chats_json(metal) failed: " + err);
		CHECK(store_cpu->get_concept_chats_json("synth-w4-cpu", "warm", chats_json_cpu, &err) == 0,
		      "get_concept_chats_json(cpu) failed: " + err);
		CHECK(chats_json_mtl.find("by_dose") != std::string::npos &&
		      chats_json_cpu.find("by_dose") != std::string::npos,
		      "chats.json missing by_dose");
	}

	mgr_mtl.unbind();
	mgr_cpu.unbind();
	store_mtl->close();
	store_cpu->close();
	eng_mtl.shutdown();
	eng_cpu.shutdown();
	if (g_fails == fails_before)
		std::printf("[PASS] test_metal_wave4_jlens_and_concept_jobs\n");
}

} /* namespace */

int main()
{
	test_dense_standard_metal_vs_cpu();
	test_moe_standard_metal_vs_cpu();
	test_mhc_qwen4exp_metal_vs_cpu();
	test_glm5_metal_vs_cpu();
	test_inkling2_metal_vs_cpu();
	test_dual_gpu_engine_single_metal_scope();
	test_dual_gpu_engine_multi_topology_scope();
	test_dual_gpu_engine_multi_topology_steer_and_lookup();
	test_error_paths_and_batched_lens();
	test_metal_harvest_and_project_multi_topology();
	test_metal_wave4_jlens_and_concept_jobs();
	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_scope_metal: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("test_engine_scope_metal: PASS\n");
	return 0;
}
