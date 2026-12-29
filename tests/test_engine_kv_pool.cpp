/*
 * Cinder Stage 2b.4: tests/test_engine_kv_pool.cpp
 *
 * Unit & integration tests for:
 *   - Standalone KvBlockPool (alloc/free/truncate/dirty ranges, CoW prefix
 *     sharing, token-content mismatch verification, warm LRU eviction,
 *     concurrent & warm block deduplication, incremental pos_start > 0 commit,
 *     atomic prepare_restore_blocks & batch -ENOSPC reservation)
 *   - Reference F16/Q8_0/Q4_0 quantization row primitives (zeros, negative-max,
 *     alternating signs, NaN clamping) and ComputeBackend defaults / v2 headers
 *   - CpuRefBackend paged KV & F16/Q8_0/Q4_0/mixed quantization oracle:
 *     * Logit parity across F16/Q8_0/Q4_0/mixed + head_dim % 32 & enum validation
 *     * alloc_state_slots non-multiple-of-16 multi-slot pool sizing
 *     * CoW shared prefix bit-exact logits & immutability write-guards
 *     * Hybrid qwen35 StateSnapshot v2 + skip_kv_blocks CoW protection & -ENOSPC atomicity
 *     * PrefillDecode full & chunked cross-boundary export/import in F16/Q8_0/Q4_0
 *     * qwen4exp QSA sparse attention over paged Q8_0 KV
 *     * Tight kv_pool_tokens -ENOSPC slot & recurrent-state preservation
 */

#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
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

class ScopedTempFile {
public:
	explicit ScopedTempFile(std::string p) : path_(std::move(p)) {}
	~ScopedTempFile()
	{
		if (!path_.empty())
			::unlink(path_.c_str());
	}
	ScopedTempFile(const ScopedTempFile &) = delete;
	ScopedTempFile &operator=(const ScopedTempFile &) = delete;
	const std::string &path() const { return path_; }

private:
	std::string path_;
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
				   MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		size_ = sz;
		return true;
	}

	macrdna_metal_buf_t *buf() const { return buf_; }
	size_t size() const { return size_; }

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
	size_t              size_ = 0u;
};

class MiniGgufWriter {
public:
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Uint32), {}};
		e.raw.resize(4u);
		std::memcpy(e.raw.data(), &v, 4u);
		kvs_.push_back(std::move(e));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Float32), {}};
		e.raw.resize(4u);
		std::memcpy(e.raw.data(), &v, 4u);
		kvs_.push_back(std::move(e));
	}
	void add_str(const std::string &k, const std::string &s)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::String), {}};
		append_u64(e.raw, s.size());
		e.raw.insert(e.raw.end(), s.begin(), s.end());
		kvs_.push_back(std::move(e));
	}
	void add_u32_arr(const std::string &k, const std::vector<uint32_t> &v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Array), {}};
		append_u32(e.raw, static_cast<uint32_t>(GgufValType::Uint32));
		append_u64(e.raw, v.size());
		for (uint32_t x : v)
			append_u32(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void add_u64_arr(const std::string &k, const std::vector<uint64_t> &v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Array), {}};
		append_u32(e.raw, static_cast<uint32_t>(GgufValType::Uint64));
		append_u64(e.raw, v.size());
		for (uint64_t x : v)
			append_u64(e.raw, x);
		kvs_.push_back(std::move(e));
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &v)
	{
		Kv e{k, static_cast<uint32_t>(GgufValType::Array), {}};
		append_u32(e.raw, static_cast<uint32_t>(GgufValType::String));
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
		T t{name, dims, static_cast<uint32_t>(GgmlType::F32),
		    std::vector<uint8_t>(vals.size() * 4u)};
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

std::string write_tiny_model(ArchKind arch,
			     uint32_t seed,
			     uint32_t head_dim = 64u,
			     uint32_t idx_topk = 16u,
			     uint32_t idx_kpool = 4u,
			     uint32_t context_len = 128u,
			     uint32_t n_heads = 4u,
			     uint32_t n_kv_heads = 2u)
{
	const uint32_t NH = n_heads, NKV = n_kv_heads;
	const uint32_t HD = head_dim;
	const uint32_t D  = NH * HD;
	const uint32_t FF = D;
	const uint32_t V  = 48u;
	std::mt19937 rng(seed);
	MiniGgufWriter w;
	const float s = 1.0f / std::sqrt(static_cast<float>(D));

	std::string a = (arch == ArchKind::Qwen3)  ? "qwen3" :
			(arch == ArchKind::Qwen35) ? "qwen35" : "qwen4exp";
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
	w.add_u32(a + ".rope.dimension_count", (arch == ArchKind::Qwen3) ? HD : (HD / 2u));
	w.add_u32(a + ".context_length", context_len);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(a + ".rope.freq_base", 10000.0f);

	const uint32_t conv_k = 4u;
	const uint32_t ssm_kh = 2u, ssm_vh = 2u;
	const uint32_t ssm_kd = 16u, ssm_vd = 16u;
	const uint32_t ssm_in = ssm_vh * ssm_vd;
	const uint32_t ssm_qkv = 2u * ssm_kh * ssm_kd + ssm_in;
	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;

	const uint32_t hc_mult = 2u, hc_lr = 16u, hc_dim = D * hc_mult;
	const uint32_t idx_nh = 2u, idx_hd = 16u;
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

	for (uint32_t l = 0u; l < n_layers; l++) {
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
			std::vector<float> a_vals(ssm_vh);
			for (uint32_t i = 0u; i < ssm_vh; i++)
				a_vals[i] = -0.35f - 0.15f * static_cast<float>(i);
			w.add_f32_tensor(p + "ssm_a", {ssm_vh}, a_vals);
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

	std::string tmpl = "/tmp/cinder_kvpool_test_" + a + "_XXXXXX";
	std::vector<char> path_buf(tmpl.begin(), tmpl.end());
	path_buf.push_back('\0');
	int fd = ::mkstemp(path_buf.data());
	if (fd < 0)
		std::abort();
	::close(fd);
	std::string path(path_buf.data());
	if (!w.write(path)) {
		::unlink(path.c_str());
		std::abort();
	}
	return path;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0; i < a.size(); i++) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return 1e9f;
		m = std::max(m, std::fabs(a[i] - b[i]));
	}
	return m;
}

int32_t argmax_vec(const std::vector<float> &v)
{
	int32_t best = 0;
	for (size_t i = 1; i < v.size(); i++) {
		if (v[i] > v[static_cast<size_t>(best)])
			best = static_cast<int32_t>(i);
	}
	return best;
}

/* -------------------------------------------------------------------------- */
/* Standalone KvBlockPool unit tests                                          */
/* -------------------------------------------------------------------------- */

void test_pool_basic_alloc_and_free()
{
	KvBlockPool pool;
	CHECK(pool.init(0u, 64u, 8u) == -EINVAL, "init max_slots==0");
	CHECK(pool.init(kMaxBatchSlots + 1u, 64u, 8u) == -EINVAL, "init max_slots>max");
	CHECK(pool.init(4u, 0u, 8u) == -EINVAL, "init max_seq==0");
	CHECK(pool.init(4u, 64u, 0u) == -EINVAL, "init num_blocks==0");

	CHECK(pool.init(4u, 64u, 8u, KvCacheType::Q8_0, KvCacheType::Q4_0) == 0, "pool init");
	CHECK(pool.max_slots() == 4u && pool.max_seq_len() == 64u &&
	      pool.max_blocks_per_slot() == 4u && pool.total_blocks() == 8u,
	      "pool geometry");
	CHECK(!pool.any_dirty(), "clean after init");
	CHECK(pool.stats().free_blocks == 8u && pool.stats().used_blocks == 0u &&
	      pool.stats().warm_blocks == 0u &&
	      pool.stats().kv_type_k == KvCacheType::Q8_0 &&
	      pool.stats().kv_type_v == KvCacheType::Q4_0, "initial stats");

	CHECK(pool.ensure_slot_blocks(0u, 1u) == 0, "alloc first block");
	CHECK(pool.slot_num_blocks(0u) == 1u, "slot 0 has 1 block");
	CHECK(pool.lookup_block(0u, 0u) != kInvalidKvBlock, "blk 0 valid");
	CHECK(pool.lookup_block(0u, 1u) == kInvalidKvBlock, "blk 1 invalid");
	CHECK(pool.any_dirty(), "dirty after alloc");
	uint32_t lo = 0u, hi = 0u;
	CHECK(pool.slot_dirty_range(0u, lo, hi) && lo == 0u && hi == 1u, "dirty range [0,1)");
	CHECK(!pool.slot_dirty_range(1u, lo, hi), "slot 1 not dirty");

	pool.clear_dirty();
	CHECK(!pool.any_dirty(), "clean after clear_dirty");

	CHECK(pool.ensure_slot_blocks(0u, 16u) == 0, "stay within block 0");
	CHECK(pool.slot_num_blocks(0u) == 1u, "still 1 block");
	CHECK(!pool.any_dirty(), "no extra alloc -> not dirty");

	CHECK(pool.ensure_slot_blocks(0u, 17u) == 0, "alloc 2nd block");
	CHECK(pool.slot_num_blocks(0u) == 2u, "slot 0 has 2 blocks");
	CHECK(pool.any_dirty(), "dirty after 2nd block");
	CHECK(pool.slot_dirty_range(0u, lo, hi) && lo == 1u && hi == 2u, "dirty range [1,2)");

	pool.clear_dirty();
	pool.truncate_slot(0u, 1u);
	CHECK(pool.slot_num_blocks(0u) == 1u && pool.lookup_block(0u, 1u) == kInvalidKvBlock,
	      "truncate_slot releases tail block");
	CHECK(pool.slot_dirty_range(0u, lo, hi) && lo == 1u && hi == 2u, "truncate marks released block dirty");
	CHECK(pool.stats().free_blocks == 7u && pool.stats().used_blocks == 1u, "1 block returned to free_list");

	pool.free_slot(0u);
	CHECK(pool.slot_num_blocks(0u) == 0u, "slot 0 freed");
	CHECK(pool.lookup_block(0u, 0u) == kInvalidKvBlock, "blk 0 invalidated");
	const auto st = pool.stats();
	CHECK(st.free_blocks == 8u && st.used_blocks == 0u && st.warm_blocks == 0u,
	      "all unhashed blocks returned to free_list");

	/* Hash determinism & sensitivity */
	int32_t t_a[kKvBlockSize]{}, t_b[kKvBlockSize]{};
	for (uint32_t i = 0u; i < kKvBlockSize; i++) {
		t_a[i] = static_cast<int32_t>(i + 1u);
		t_b[i] = static_cast<int32_t>(i + 1u);
	}
	t_b[15] ^= 1;
	CHECK(hash_kv_block(kKvHashSeed, t_a) == hash_kv_block(kKvHashSeed, t_a), "hash deterministic");
	CHECK(hash_kv_block(kKvHashSeed, t_a) != hash_kv_block(kKvHashSeed, t_b), "hash token sensitive");
	CHECK(hash_kv_block(kKvHashSeed, t_a) != hash_kv_block(kKvHashSeed + 1u, t_a), "hash parent sensitive");

	/* Validation checks */
	CHECK(pool.ensure_slot_blocks(4u, 1u) == -EINVAL, "invalid slot_id");
	CHECK(pool.ensure_slot_blocks(0u, 65u) == -EINVAL, "end_pos > max_seq_len");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::F16, 48u), "F16 accepts hd=48");
	CHECK(!kv_type_valid_for_head_dim(KvCacheType::Q8_0, 48u), "Q8_0 rejects hd=48");
	CHECK(!kv_type_valid_for_head_dim(KvCacheType::Q4_0, 48u), "Q4_0 rejects hd=48");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::Q8_0, 64u) &&
	      kv_row_bytes(KvCacheType::Q8_0, 64u) == 68u, "Q8_0 hd=64 -> 68 B");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::Q4_0, 64u) &&
	      kv_row_bytes(KvCacheType::Q4_0, 64u) == 36u, "Q4_0 hd=64 -> 36 B");
	CHECK(kv_row_bytes(KvCacheType::F16, 64u) == 128u, "F16 hd=64 -> 128 B");
	CHECK(std::strcmp(kv_cache_type_name(KvCacheType::F16), "f16") == 0 &&
	      std::strcmp(kv_cache_type_name(KvCacheType::Q8_0), "q8_0") == 0 &&
	      std::strcmp(kv_cache_type_name(KvCacheType::Q4_0), "q4_0") == 0, "type names");

	std::printf("[PASS] test_pool_basic_alloc_and_free\n");
}

void test_pool_cow_prefix_share_and_warm_lru()
{
	KvBlockPool pool;
	CHECK(pool.init(4u, 128u, 8u) == 0, "pool init");

	std::vector<int32_t> toks(32u);
	for (uint32_t i = 0u; i < 32u; i++)
		toks[i] = static_cast<int32_t>(100u + i);

	CHECK(pool.ensure_slot_blocks(0u, 32u) == 0, "slot 0 alloc 2 blocks");
	pool.commit_full_blocks(0u, toks.data(), 0u, 32u);
	const uint32_t p0 = pool.lookup_block(0u, 0u);
	const uint32_t p1 = pool.lookup_block(0u, 1u);
	CHECK(p0 != kInvalidKvBlock && p1 != kInvalidKvBlock && p0 != p1, "slot 0 blocks valid");

	const uint32_t matched = pool.match_and_pin_prefix(1u, toks.data(), 32u);
	CHECK(matched == 32u, "slot 1 pinned 32 tokens");
	CHECK(pool.lookup_block(1u, 0u) == p0 && pool.lookup_block(1u, 1u) == p1,
	      "slot 1 shares physical blocks with slot 0");
	auto st = pool.stats();
	CHECK(st.used_blocks == 2u && st.free_blocks == 6u && st.warm_blocks == 0u &&
	      st.shared_block_hits == 2u, "shared active stats");

	std::vector<int32_t> diff_toks = toks;
	diff_toks[20] ^= 1;
	const uint32_t m_partial = pool.match_and_pin_prefix(3u, diff_toks.data(), 32u);
	CHECK(m_partial == 16u, "mismatched block 1 only matches block 0");
	CHECK(pool.lookup_block(3u, 0u) == p0 && pool.lookup_block(3u, 1u) == kInvalidKvBlock,
	      "slot 3 pinned only blk 0");
	pool.free_slot(3u);

	pool.free_slot(0u);
	st = pool.stats();
	CHECK(st.used_blocks == 2u && st.warm_blocks == 0u && st.free_blocks == 6u,
	      "blocks remain active while slot 1 holds refs");

	pool.free_slot(1u);
	st = pool.stats();
	CHECK(st.used_blocks == 0u && st.warm_blocks == 2u && st.free_blocks == 6u,
	      "blocks transition to warm when refcount hits 0");

	CHECK(pool.ensure_slot_blocks(2u, 7u * kKvBlockSize) == 0, "slot 2 alloc 7 blocks");
	st = pool.stats();
	CHECK(st.used_blocks == 7u && st.free_blocks == 0u && st.warm_blocks == 1u &&
	      st.block_evictions == 1u, "evicted 1 warm block");

	const uint32_t m_after = pool.match_and_pin_prefix(0u, toks.data(), 32u);
	CHECK(m_after == 16u, "root block 0 still warm and pinnable after 1 eviction");
	CHECK(pool.lookup_block(0u, 0u) == p0, "promoted warm root block 0");
	st = pool.stats();
	CHECK(st.used_blocks == 8u && st.warm_blocks == 0u && st.free_blocks == 0u,
	      "promoted warm block back to active");

	pool.reset_all();
	st = pool.stats();
	CHECK(st.used_blocks == 0u && st.warm_blocks == 0u && st.free_blocks == 8u,
	      "reset_all restores all blocks to free_list");

	std::printf("[PASS] test_pool_cow_prefix_share_and_warm_lru\n");
}

void test_pool_concurrent_dedup()
{
	KvBlockPool pool;
	CHECK(pool.init(4u, 64u, 8u) == 0, "pool init");

	std::vector<int32_t> toks(16u);
	for (uint32_t i = 0u; i < 16u; i++)
		toks[i] = static_cast<int32_t>(500u + i);

	CHECK(pool.ensure_slot_blocks(0u, 16u) == 0, "slot 0 alloc");
	CHECK(pool.ensure_slot_blocks(1u, 16u) == 0, "slot 1 alloc");
	const uint32_t p0 = pool.lookup_block(0u, 0u);
	const uint32_t p1 = pool.lookup_block(1u, 0u);
	CHECK(p0 != p1, "distinct private blocks before commit");
	CHECK(pool.stats().used_blocks == 2u, "2 used blocks before dedup");

	pool.clear_dirty();
	pool.commit_full_blocks(0u, toks.data(), 0u, 16u);
	CHECK(!pool.any_dirty(), "first commit seals in-place without changing table");

	pool.commit_full_blocks(1u, toks.data(), 0u, 16u);
	CHECK(pool.lookup_block(1u, 0u) == p0, "slot 1 deduplicated onto slot 0 physical block");
	uint32_t lo = 0u, hi = 0u;
	CHECK(pool.any_dirty() && pool.slot_dirty_range(1u, lo, hi) && lo == 0u && hi == 1u,
	      "dedup marked slot 1 dirty");
	const auto st = pool.stats();
	CHECK(st.used_blocks == 1u && st.free_blocks == 7u && st.warm_blocks == 0u,
	      "duplicate physical block returned to free_list");

	std::printf("[PASS] test_pool_concurrent_dedup\n");
}

void test_pool_enospc_atomicity()
{
	KvBlockPool pool;
	CHECK(pool.init(4u, 64u, 3u) == 0, "pool init with 3 blocks");

	CHECK(pool.ensure_slot_blocks(0u, 32u) == 0, "slot 0 takes 2 blocks");
	CHECK(pool.stats().free_blocks == 1u, "1 free block left");
	pool.clear_dirty();

	const BatchItem items[2] = {{1u, 0u}, {2u, 0u}};
	CHECK(pool.ensure_batch_blocks(items, 2u) == -ENOSPC, "batch -ENOSPC");
	CHECK(pool.slot_num_blocks(1u) == 0u && pool.slot_num_blocks(2u) == 0u,
	      "zero partial allocation on -ENOSPC");
	CHECK(pool.stats().free_blocks == 1u && pool.stats().used_blocks == 2u,
	      "pool counts unchanged after -ENOSPC");
	CHECK(!pool.any_dirty(), "dirty flags unchanged after -ENOSPC");

	const BatchItem same_slot[2] = {{1u, 0u}, {1u, 15u}};
	CHECK(pool.ensure_batch_blocks(same_slot, 2u) == 0,
	      "repeated slot_id within same block needs only 1 block");
	CHECK(pool.slot_num_blocks(1u) == 1u && pool.stats().free_blocks == 0u,
	      "slot 1 got the last block");

	std::printf("[PASS] test_pool_enospc_atomicity\n");
}

/* -------------------------------------------------------------------------- */
/* CpuRefBackend paged KV & quantization oracle tests                         */
/* -------------------------------------------------------------------------- */

void test_cpu_quant_parity_and_head_dim_validation()
{
	/* 1. head_dim = 64: compare F16 vs Q8_0, Q4_0, mixed (Q8_0, F16), mixed (F16, Q4_0) */
	ScopedTempFile tmp64(write_tiny_model(ArchKind::Qwen3, 42u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp64.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> prompt(24u);
	for (uint32_t i = 0u; i < 24u; i++)
		prompt[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));

	auto run_config = [&](KvCacheType tk, KvCacheType tv,
			      const std::vector<int32_t> *forced_decode,
			      std::vector<float> &logits_out,
			      std::vector<int32_t> &gen_out) -> bool {
		auto be = create_cpu_backend();
		if (be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) != 0)
			return false;
		KvPoolConfig pcfg{64u, 2u, 0u, tk, tv};
		if (be->alloc_state_paged(pcfg) != 0)
			return false;
		if (be->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) != 0 ||
		    be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(prompt.size())) != 0)
			return false;

		logits_out.resize(cfg.vocab_size);
		if (be->final_norm_and_lm_head(static_cast<uint32_t>(prompt.size()), true, logits_out.data()) != 0)
			return false;

		gen_out.clear();
		int32_t cur = argmax_vec(logits_out);
		gen_out.push_back(cur);
		uint32_t pos = static_cast<uint32_t>(prompt.size());
		for (uint32_t step = 0u; step < 3u; step++) {
			const int32_t in_tok = forced_decode ? (*forced_decode)[step] : cur;
			if (be->embed_tokens(&in_tok, 1u) != 0 ||
			    be->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) != 0 ||
			    be->final_norm_and_lm_head(1u, true, logits_out.data()) != 0)
				return false;
			cur = argmax_vec(logits_out);
			gen_out.push_back(cur);
			pos++;
		}
		const auto st = be->kv_pool_stats();
		return st.kv_type_k == tk && st.kv_type_v == tv && st.used_blocks == 2u;
	};

	std::vector<float> lg_f16, lg_q8, lg_q4, lg_mix_kf, lg_mix_fq4;
	std::vector<int32_t> gen_f16, gen_q8, gen_q4, gen_mix_kf, gen_mix_fq4;

	/* Free-running greedy F16 baseline, plus Q8_0 and mixed (K=Q8_0, V=F16) */
	CHECK(run_config(KvCacheType::F16,  KvCacheType::F16,  nullptr,  lg_f16,    gen_f16),    "cpu F16 run");
	CHECK(run_config(KvCacheType::Q8_0, KvCacheType::Q8_0, nullptr,  lg_q8,     gen_q8),     "cpu Q8_0 run");
	CHECK(run_config(KvCacheType::Q8_0, KvCacheType::F16,  nullptr,  lg_mix_kf, gen_mix_kf), "cpu mixed K=Q8_0 V=F16 run");
	/* Teacher-forced Q4_0 and mixed (K=F16, V=Q4_0) on identical decode tokens to measure pure KV quant error */
	CHECK(run_config(KvCacheType::Q4_0, KvCacheType::Q4_0, &gen_f16, lg_q4,      gen_q4),      "cpu Q4_0 run");
	CHECK(run_config(KvCacheType::F16,  KvCacheType::Q4_0, &gen_f16, lg_mix_fq4, gen_mix_fq4), "cpu mixed K=F16 V=Q4_0 run");

	const float err_q8      = max_abs_diff(lg_f16, lg_q8);
	const float err_q4      = max_abs_diff(lg_f16, lg_q4);
	const float err_mix_kf  = max_abs_diff(lg_f16, lg_mix_kf);
	const float err_mix_fq4 = max_abs_diff(lg_f16, lg_mix_fq4);

	CHECK(err_q8 < 0.05f, "Q8_0 vs F16 logits max_abs_diff < 0.05");
	CHECK(gen_q8 == gen_f16, "Q8_0 vs F16 100% greedy match");
	CHECK(err_mix_kf < 0.05f, "mixed (K=Q8_0, V=F16) max_abs_diff < 0.05");
	CHECK(gen_mix_kf == gen_f16, "mixed (K=Q8_0, V=F16) 100% greedy match");
	CHECK(err_q4 < 0.5f, "Q4_0 vs F16 teacher-forced logits bounded");
	CHECK(err_mix_fq4 < 0.5f, "mixed (K=F16, V=Q4_0) teacher-forced logits bounded");

	/* 2. head_dim = 48 (not multiple of 32): F16 succeeds, Q8_0/Q4_0 return -EINVAL */
	ScopedTempFile tmp48(write_tiny_model(ArchKind::Qwen3, 99u, 48u));
	GgufFile gguf48;
	CHECK(gguf48.open(tmp48.path(), &err) == 0, err.c_str());
	ModelConfig cfg48;
	CHECK(gguf48.parse_model_config(cfg48, &err) == 0, err.c_str());

	auto be48 = create_cpu_backend();
	CHECK(be48->load_model(gguf48, cfg48, 0u, cfg48.n_layers, true, true) == 0, "load hd=48");
	CHECK(be48->alloc_state_paged({64u, 2u, 0u, KvCacheType::Q8_0, KvCacheType::F16}) == -EINVAL,
	      "hd=48 rejects K=Q8_0");
	CHECK(be48->alloc_state_paged({64u, 2u, 0u, KvCacheType::F16, KvCacheType::Q8_0}) == -EINVAL,
	      "hd=48 rejects V=Q8_0");
	CHECK(be48->alloc_state_paged({64u, 2u, 0u, KvCacheType::Q4_0, KvCacheType::F16}) == -EINVAL,
	      "hd=48 rejects K=Q4_0");
	CHECK(be48->alloc_state_paged({64u, 2u, 0u, KvCacheType::F16, KvCacheType::Q4_0}) == -EINVAL,
	      "hd=48 rejects V=Q4_0");
	CHECK(be48->alloc_state_paged({64u, 2u, 0u, KvCacheType::F16, KvCacheType::F16}) == 0,
	      "hd=48 accepts F16");
	std::vector<float> lg48(cfg48.vocab_size);
	CHECK(be48->embed_tokens(prompt.data(), 18u) == 0 &&
	      be48->run_layer_range_slot(0u, cfg48.n_layers, 0u, 0u, 18u) == 0 &&
	      be48->final_norm_and_lm_head(18u, true, lg48.data()) == 0,
	      "hd=48 F16 forward runs cleanly");
	CHECK(std::isfinite(lg48[0]), "hd=48 F16 finite logits");

	std::printf("[PASS] test_cpu_quant_parity_and_head_dim_validation: q8_err=%.3e mix_err=%.3e q4_err=%.3e\n",
		    err_q8, err_mix_kf, err_q4);
}

void test_cpu_cow_bit_exact_logits()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 123u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> prompt(35u);
	for (uint32_t i = 0u; i < 35u; i++)
		prompt[i] = static_cast<int32_t>(2u + (i * 7u) % (cfg.vocab_size - 3u));
	const int32_t next_tok = 9;

	const KvCacheType types[3] = {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0};
	for (KvCacheType kt : types) {
		auto be = create_cpu_backend();
		CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "load qwen3");
		CHECK(be->alloc_state_paged({64u, 3u, 128u, kt, kt}) == 0, "alloc paged");

		/* Slot 0 prefills 35 tokens (2 full blocks = 32 + 3 partial) and commits full blocks */
		CHECK(be->embed_tokens(prompt.data(), 35u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 35u) == 0, "slot 0 prefill");
		CHECK(be->commit_full_kv_blocks(0u, prompt.data(), 0u, 35u) == 0, "commit slot 0 blocks");

		/* Slot 1 pins shared prefix [0..32), then prefills only trailing 3 tokens [32..35) */
		uint32_t matched = 0u;
		CHECK(be->match_and_pin_prefix_blocks(1u, prompt.data(), 34u, matched) == 0 &&
		      matched == 32u, "slot 1 pinned 32 prefix tokens");
		CHECK(be->embed_tokens(prompt.data() + 32u, 3u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 1u, 32u, 3u) == 0,
		      "slot 1 prefill trailing 3 tokens");

		/* Verify physical sharing: 2 shared + 2 private trailing blocks = 4 total used (not 6!) */
		const auto st = be->kv_pool_stats();
		CHECK(st.used_blocks == 4u && st.shared_block_hits == 2u,
		      "CoW shares 2 prefix blocks (4 used instead of 6)");

		/* Batched decode of next_tok on both slots simultaneously -> bit-exact logits */
		const int32_t batch_toks[2] = {next_tok, next_tok};
		const BatchItem items[2]    = {{0u, 35u}, {1u, 35u}};
		std::vector<float> lg_both(2u * cfg.vocab_size);
		CHECK(be->embed_tokens(batch_toks, 2u) == 0 &&
		      be->run_layer_range_batched(0u, cfg.n_layers, items, 2u) == 0 &&
		      be->final_norm_and_lm_head(2u, false, lg_both.data()) == 0,
		      "batched decode on shared CoW slots");

		std::vector<float> lg0(lg_both.begin(), lg_both.begin() + cfg.vocab_size);
		std::vector<float> lg1(lg_both.begin() + cfg.vocab_size, lg_both.end());
		CHECK(max_abs_diff(lg0, lg1) == 0.0f, "CoW slot 1 logits bit-exact vs slot 0");
	}

	std::printf("[PASS] test_cpu_cow_bit_exact_logits (F16/Q8_0/Q4_0: max_err=0.000e+00)\n");
}

void test_cpu_hybrid_qwen35_skip_kv_blocks_restore()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 321u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> prompt(37u);
	for (uint32_t i = 0u; i < 37u; i++)
		prompt[i] = static_cast<int32_t>(4u + (i * 11u) % (cfg.vocab_size - 5u));
	const int32_t next_tok = 17;

	const KvCacheType types[2] = {KvCacheType::F16, KvCacheType::Q8_0};
	for (KvCacheType kt : types) {
		auto be = create_cpu_backend();
		CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "load qwen35");
		CHECK(be->alloc_state_paged({64u, 4u, 192u, kt, kt}) == 0, "alloc qwen35 paged");

		/* Slot 0 prefills 37 tokens (2 full blocks + 5 partial), seals full blocks, captures snapshot */
		CHECK(be->embed_tokens(prompt.data(), 37u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 37u) == 0, "qwen35 slot 0 prefill");
		CHECK(be->commit_full_kv_blocks(0u, prompt.data(), 0u, 37u) == 0, "qwen35 commit full blocks");

		StateSnapshot snap;
		CHECK(be->capture_state_snapshot_slot(0u, 37u, 0u, snap) == 0, "qwen35 capture snap");
		StateSnapshotHeader hdr{};
		CHECK(snap.payload.size() >= sizeof(hdr), "snap header size");
		std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
		CHECK(hdr.version == 2u && hdr.kv_type_k == static_cast<uint32_t>(kt) &&
		      hdr.kv_type_v == static_cast<uint32_t>(kt), "v2 header kv types match");

		/* Cross-quant mismatch rejected with -EINVAL */
		if (kt == KvCacheType::Q8_0) {
			auto be_f16 = create_cpu_backend();
			CHECK(be_f16->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      be_f16->alloc_state_paged({64u, 2u, 128u, KvCacheType::F16, KvCacheType::F16}) == 0,
			      "init F16 mismatch check");
			CHECK(be_f16->restore_state_snapshot_slot(0u, snap, 37u, 0u) == -EINVAL,
			      "Q8_0 snapshot rejected by F16 backend");
		}

		/* Slot 1: full restore (skip_kv_blocks = 0) */
		CHECK(be->restore_state_snapshot_slot(1u, snap, 37u, 0u) == 0, "slot 1 full restore");

		/* Slot 2: pin 2 shared blocks (32 tokens), then partial restore with skip_kv_blocks = 2 */
		uint32_t pinned = 0u;
		CHECK(be->match_and_pin_prefix_blocks(2u, prompt.data(), 32u, pinned) == 0 &&
		      pinned == 32u, "slot 2 pin 2 full blocks");
		/* Out-of-range skip_kv_blocks must fail without unpinning slot 2 */
		CHECK(be->restore_state_snapshot_slot(2u, snap, 37u, 3u) == -EINVAL,
		      "skip_kv_blocks > pinned rejected");
		CHECK(be->restore_state_snapshot_slot(2u, snap, 37u, 2u) == 0,
		      "slot 2 partial restore with skip_kv_blocks=2");

		/* Slot 0 uses 3 blks, slot 1 uses 3 private blks, slot 2 shares 2 from slot 0 + 1 private -> 7 total */
		const auto st = be->kv_pool_stats();
		CHECK(st.used_blocks == 7u && st.shared_block_hits == 2u,
		      "skip_kv_blocks=2 kept 2 pinned blocks shared");

		/* Decode next_tok on slot 1 and slot 2 -> bit-exact logits! */
		std::vector<float> lg1(cfg.vocab_size), lg2(cfg.vocab_size);
		CHECK(be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 1u, 37u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg1.data()) == 0, "slot 1 decode");
		CHECK(be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 2u, 37u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg2.data()) == 0, "slot 2 decode");
		CHECK(max_abs_diff(lg1, lg2) == 0.0f,
		      "hybrid qwen35 skip_kv_blocks=2 restore matches full restore bit-for-bit");
	}

	std::printf("[PASS] test_cpu_hybrid_qwen35_skip_kv_blocks_restore (F16/Q8_0: max_err=0.000e+00)\n");
}

void test_cpu_prefill_decode_export_import_quant()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 555u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> prompt(25u);
	for (uint32_t i = 0u; i < 25u; i++)
		prompt[i] = static_cast<int32_t>(3u + (i * 13u) % (cfg.vocab_size - 4u));

	ScopedSharedBuf shared;
	CHECK(shared.init(256u * 1024u), "init shared transfer buf");

	size_t f16_full_bytes = 0u;
	size_t q8_full_bytes  = 0u;
	size_t q4_full_bytes  = 0u;

	const std::pair<KvCacheType, KvCacheType> configs[4] = {
		{KvCacheType::F16,  KvCacheType::F16},
		{KvCacheType::Q8_0, KvCacheType::Q8_0},
		{KvCacheType::Q4_0, KvCacheType::Q4_0},
		{KvCacheType::Q8_0, KvCacheType::Q4_0},
	};

	for (const auto &[tk, tv] : configs) {
		auto prefill_be = create_cpu_backend();
		auto decode_be  = create_cpu_backend();
		CHECK(prefill_be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      decode_be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load prefill/decode backends");
		CHECK(prefill_be->alloc_state_paged({64u, 1u, 64u, tk, tv}) == 0 &&
		      decode_be->alloc_state_paged({64u, 1u, 64u, tk, tv}) == 0,
		      "alloc prefill/decode paged");

		const size_t full_bytes = prefill_be->layer_state_bytes(1u, 25u);
		if (tk == KvCacheType::F16 && tv == KvCacheType::F16)
			f16_full_bytes = full_bytes;
		else if (tk == KvCacheType::Q8_0 && tv == KvCacheType::Q8_0)
			q8_full_bytes = full_bytes;
		else if (tk == KvCacheType::Q4_0 && tv == KvCacheType::Q4_0)
			q4_full_bytes = full_bytes;

		CHECK(prefill_be->embed_tokens(prompt.data(), 25u) == 0 &&
		      prefill_be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 25u) == 0,
		      "prefill 25 tokens");

		/* Export every layer from prefill_be and import into decode_be */
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			CHECK(prefill_be->export_layer_state(l, 0u, 25u, shared.buf(), 0u) == 0,
			      "export_layer_state");
			CHECK(decode_be->import_layer_state(l, 0u, 25u, shared.buf(), 0u) == 0,
			      "import_layer_state");
		}

		/* Decode 3 tokens on both backends -> bit-exact logits */
		int32_t tok = 12;
		uint32_t pos = 25u;
		std::vector<float> lg_p(cfg.vocab_size), lg_d(cfg.vocab_size);
		for (uint32_t step = 0u; step < 3u; step++) {
			CHECK(prefill_be->embed_tokens(&tok, 1u) == 0 &&
			      prefill_be->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
			      prefill_be->final_norm_and_lm_head(1u, true, lg_p.data()) == 0,
			      "prefill_be decode step");
			CHECK(decode_be->embed_tokens(&tok, 1u) == 0 &&
			      decode_be->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
			      decode_be->final_norm_and_lm_head(1u, true, lg_d.data()) == 0,
			      "decode_be decode step");
			CHECK(max_abs_diff(lg_p, lg_d) == 0.0f,
			      "PrefillDecode paged export/import bit-exact");
			tok = argmax_vec(lg_p);
			pos++;
		}
	}

	CHECK(q8_full_bytes < f16_full_bytes && q4_full_bytes < q8_full_bytes,
	      "quantized layer_state_bytes strictly shrinks: Q4_0 < Q8_0 < F16");

	std::printf("[PASS] test_cpu_prefill_decode_export_import_quant (F16=%zu B Q8_0=%zu B Q4_0=%zu B)\n",
		    f16_full_bytes, q8_full_bytes, q4_full_bytes);
}

void test_cpu_prefill_decode_multislot_export_import()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 559u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> prompt(22u);
	for (uint32_t i = 0u; i < 22u; i++)
		prompt[i] = static_cast<int32_t>(3u + (i * 11u) % (cfg.vocab_size - 4u));
	const std::vector<int32_t> slot1_prompt = {4, 5, 6, 7, 8, 9};

	ScopedSharedBuf shared;
	CHECK(shared.init(256u * 1024u), "init shared transfer buf");

	const KvCacheType kv_types[] = {
		KvCacheType::F16,  KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::Q8_0,
		KvCacheType::Q4_0, KvCacheType::TQ4,  KvCacheType::TQ3,
	};

	for (KvCacheType kt : kv_types) {
		auto prod = create_cpu_backend();
		auto cons = create_cpu_backend();
		CHECK(prod->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		              cons->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load multislot prod/cons backends");
		const KvPoolConfig pcfg{64u,
		                        1u,
		                        64u,
		                        kt,
		                        kt,
		                        RecurrentStateFormat::Bf16,
		                        RecurrentStateFormat::Q8_0};
		const KvPoolConfig ccfg{64u,
		                        4u,
		                        256u,
		                        kt,
		                        kt,
		                        RecurrentStateFormat::Bf16,
		                        RecurrentStateFormat::Q8_0};
		CHECK(prod->alloc_state_paged(pcfg) == 0 && cons->alloc_state_paged(ccfg) == 0,
		      "alloc multislot prod/cons paged");

		/* Populate consumer slot 1 with an unrelated sequence and capture its reference next-token logits */
		auto ref_s1 = create_cpu_backend();
		CHECK(ref_s1->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		              ref_s1->alloc_state_paged(pcfg) == 0,
		      "init ref_s1");
		CHECK(cons->embed_tokens(slot1_prompt.data(), 6u) == 0 &&
		              cons->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 6u) == 0,
		      "prefill consumer slot 1");
		CHECK(ref_s1->embed_tokens(slot1_prompt.data(), 6u) == 0 &&
		              ref_s1->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 6u) == 0,
		      "prefill ref_s1");

		/* Prefill prompt on producer slot 0 */
		CHECK(prod->embed_tokens(prompt.data(), 22u) == 0 &&
		              prod->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 22u) == 0,
		      "prefill prod slot 0");

		/* Stream producer slot 0 -> consumer slot 2 across all layers */
		for (uint32_t l = 0u; l < cfg.n_layers; l++) {
			CHECK(prod->export_layer_state_slot(0u, l, 0u, 22u, shared.buf(), 0u) == 0,
			      "export_layer_state_slot(0)");
			CHECK(cons->import_layer_state_slot(2u, l, 0u, 22u, shared.buf(), 0u) == 0,
			      "import_layer_state_slot(2)");
		}
		/* Out-of-range slot ID rejected */
		CHECK(cons->import_layer_state_slot(4u, 0u, 0u, 22u, shared.buf(), 0u) == -EINVAL,
		      "import_layer_state_slot rejects out-of-range slot_id");
		CHECK(prod->export_layer_state_slot(1u, 0u, 0u, 22u, shared.buf(), 0u) == -EINVAL,
		      "export_layer_state_slot rejects out-of-range slot_id");

		/* Consumer slot 2 must match producer slot 0 bit-exact on subsequent decode */
		const int32_t dec_tok = 11;
		std::vector<float> lg_p(cfg.vocab_size), lg_c2(cfg.vocab_size);
		CHECK(prod->embed_tokens(&dec_tok, 1u) == 0 &&
		              prod->run_layer_range_slot(0u, cfg.n_layers, 0u, 22u, 1u) == 0 &&
		              prod->final_norm_and_lm_head(1u, true, lg_p.data()) == 0,
		      "prod decode");
		CHECK(cons->embed_tokens(&dec_tok, 1u) == 0 &&
		              cons->run_layer_range_slot(0u, cfg.n_layers, 2u, 22u, 1u) == 0 &&
		              cons->final_norm_and_lm_head(1u, true, lg_c2.data()) == 0,
		      "cons slot 2 decode");
		CHECK(max_abs_diff(lg_p, lg_c2) == 0.0f,
		      "slot0->slot2 export/import decode bit-exact across KV/recurrent types");

		/* Consumer slot 1 must remain completely undisturbed (bit-exact vs ref_s1) */
		const int32_t s1_tok = 15;
		std::vector<float> lg_s1(cfg.vocab_size), lg_ref1(cfg.vocab_size);
		CHECK(cons->embed_tokens(&s1_tok, 1u) == 0 &&
		              cons->run_layer_range_slot(0u, cfg.n_layers, 1u, 6u, 1u) == 0 &&
		              cons->final_norm_and_lm_head(1u, true, lg_s1.data()) == 0,
		      "cons slot 1 decode");
		CHECK(ref_s1->embed_tokens(&s1_tok, 1u) == 0 &&
		              ref_s1->run_layer_range_slot(0u, cfg.n_layers, 0u, 6u, 1u) == 0 &&
		              ref_s1->final_norm_and_lm_head(1u, true, lg_ref1.data()) == 0,
		      "ref_s1 decode");
		CHECK(max_abs_diff(lg_s1, lg_ref1) == 0.0f,
		      "consumer slot 1 undisturbed by slot 2 import");
	}

	std::printf("[PASS] test_cpu_prefill_decode_multislot_export_import (7 KV types + "
	            "BF16/Q8_0 recurrent)\n");
}

void test_state_snapshot_prefix_slice_restore()
{
	/* Hybrid Qwen3.5 (2 layers: layer 0 GDN, layer 1 FullAttention) -> test both v2 (FP32) and v3 (Q8_0) */
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 561u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());
	CHECK(cfg.n_layers == 2u, "expected 2-layer synthetic qwen35");

	std::vector<int32_t> prompt(20u);
	for (uint32_t i = 0u; i < 20u; i++)
		prompt[i] = static_cast<int32_t>(3u + (i * 7u) % (cfg.vocab_size - 4u));
	const int32_t next_tok = 10;

	const RecurrentStateFormat cached_fmts[2] = {RecurrentStateFormat::Fp32,
	                                             RecurrentStateFormat::Q8_0};
	for (RecurrentStateFormat cfmt : cached_fmts) {
		auto full_be = create_cpu_backend();
		auto part_be = create_cpu_backend();
		auto tail_be = create_cpu_backend();
		CHECK(full_be->load_model(gguf, cfg, 0u, 2u, true, true) == 0 &&
		              part_be->load_model(gguf, cfg, 0u, 1u, true, false) == 0 &&
		              tail_be->load_model(gguf, cfg, 1u, 2u, false, true) == 0,
		      "load full / prefix / tail backends");

		const KvPoolConfig kv_cfg{64u,
		                          2u,
		                          128u,
		                          KvCacheType::Q8_0,
		                          KvCacheType::Q8_0,
		                          RecurrentStateFormat::Fp32,
		                          cfmt};
		CHECK(full_be->alloc_state_paged(kv_cfg) == 0 &&
		              part_be->alloc_state_paged(kv_cfg) == 0 &&
		              tail_be->alloc_state_paged(kv_cfg) == 0,
		      "alloc full / prefix / tail paged");

		CHECK(full_be->embed_tokens(prompt.data(), 20u) == 0 &&
		              full_be->run_layer_range_slot(0u, 2u, 0u, 0u, 20u) == 0,
		      "prefill full_be");

		StateSnapshot full_snap;
		CHECK(full_be->capture_state_snapshot_slot(0u, 20u, 0u, full_snap) == 0,
		      "capture full_snap");

		/* Simulate cross-backend snapshot captured on Metal (kSnapMagicMetal) */
		StateSnapshot xbe_snap = full_snap;
		StateSnapshotHeader hdr{};
		std::memcpy(&hdr, xbe_snap.payload.data(), sizeof(hdr));
		hdr.magic = kSnapMagicMetal;
		std::memcpy(xbe_snap.payload.data(), &hdr, sizeof(hdr));

		/* Partial [0, 1) backend restores directly from full [0, 2) cross-backend snapshot */
		CHECK(part_be->restore_state_snapshot_prefix_slot(0u, xbe_snap, 20u, 0u) == 0,
		      "restore_state_snapshot_prefix_slot [0, 1) from [0, 2) cross-backend snap");

		/* Full [0, 2) backend also restores directly from cross-backend snapshot */
		auto full_peer = create_cpu_backend();
		CHECK(full_peer->load_model(gguf, cfg, 0u, 2u, true, true) == 0 &&
		              full_peer->alloc_state_paged(kv_cfg) == 0,
		      "init full_peer");
		CHECK(full_peer->restore_state_snapshot_prefix_slot(1u, xbe_snap, 20u, 0u) == 0,
		      "restore_state_snapshot_prefix_slot [0, 2) into slot 1");

		/* Compare next-token logits: full_be (restored cleanly) vs full_peer slot 1 */
		auto full_ref = create_cpu_backend();
		CHECK(full_ref->load_model(gguf, cfg, 0u, 2u, true, true) == 0 &&
		              full_ref->alloc_state_paged(kv_cfg) == 0 &&
		              full_ref->restore_state_snapshot_slot(0u, full_snap, 20u, 0u) == 0,
		      "full_ref exact restore");
		std::vector<float> lg_ref(cfg.vocab_size), lg_peer(cfg.vocab_size);
		CHECK(full_ref->embed_tokens(&next_tok, 1u) == 0 &&
		              full_ref->run_layer_range_slot(0u, 2u, 0u, 20u, 1u) == 0 &&
		              full_ref->final_norm_and_lm_head(1u, true, lg_ref.data()) == 0,
		      "full_ref step");
		CHECK(full_peer->embed_tokens(&next_tok, 1u) == 0 &&
		              full_peer->run_layer_range_slot(0u, 2u, 1u, 20u, 1u) == 0 &&
		              full_peer->final_norm_and_lm_head(1u, true, lg_peer.data()) == 0,
		      "full_peer step");
		CHECK(max_abs_diff(lg_ref, lg_peer) == 0.0f,
		      "cross-backend prefix-slice restore matches exact restore bit-for-bit");

		/* Verify part_be [0, 1) hidden output matches full_ref layer 0 bit-for-bit */
		ScopedSharedBuf hbuf_part, hbuf_ref;
		CHECK(hbuf_part.init(64u * 1024u) && hbuf_ref.init(64u * 1024u), "hbuf");
		auto ref_l0 = create_cpu_backend();
		CHECK(ref_l0->load_model(gguf, cfg, 0u, 2u, true, true) == 0 &&
		              ref_l0->alloc_state_paged(kv_cfg) == 0 &&
		              ref_l0->restore_state_snapshot_slot(0u, full_snap, 20u, 0u) == 0,
		      "ref_l0 exact restore");
		CHECK(part_be->embed_tokens(&next_tok, 1u) == 0 &&
		              part_be->run_layer_range_slot(0u, 1u, 0u, 20u, 1u) == 0 &&
		              part_be->write_hidden_to_shared(hbuf_part.buf(), 0u, 1u, true) == 0,
		      "part_be layer 0");
		CHECK(ref_l0->embed_tokens(&next_tok, 1u) == 0 &&
		              ref_l0->run_layer_range_slot(0u, 1u, 0u, 20u, 1u) == 0 &&
		              ref_l0->write_hidden_to_shared(hbuf_ref.buf(), 0u, 1u, true) == 0,
		      "ref_l0 layer 0");
		struct macrdna_metal_buf_info ip{}, ir{};
		CHECK(macrdna_metal_buf_get_info(hbuf_part.buf(), &ip) == 0 &&
		              ip.cpu_ptr != nullptr &&
		              macrdna_metal_buf_get_info(hbuf_ref.buf(), &ir) == 0 &&
		              ir.cpu_ptr != nullptr,
		      "hbuf info");
		const float *hp = static_cast<const float *>(ip.cpu_ptr);
		const float *hr = static_cast<const float *>(ir.cpu_ptr);
		std::vector<float> v_part(hp, hp + cfg.residual_dim());
		std::vector<float> v_ref(hr, hr + cfg.residual_dim());
		CHECK(max_abs_diff(v_part, v_ref) == 0.0f,
		      "part_be [0, 1) hidden output matches full_ref layer 0 bit-for-bit");
		/* Also verify negative checks: non-zero layer_start rejected, truncated payload rejected */
		CHECK(tail_be->restore_state_snapshot_prefix_slot(0u, xbe_snap, 20u, 0u) == -EINVAL,
		      "non-zero layer_start backend rejected by prefix-slice restore");
		StateSnapshot trunc_snap = xbe_snap;
		trunc_snap.payload.resize(sizeof(StateSnapshotHeader) + 4u);
		CHECK(part_be->restore_state_snapshot_prefix_slot(0u, trunc_snap, 20u, 0u) ==
		              -EINVAL,
		      "truncated snapshot rejected by prefix-slice restore");
		/* Verify state format mismatch rejected */
		auto mismatch_be = create_cpu_backend();
		const RecurrentStateFormat other_fmt = (cfmt == RecurrentStateFormat::Fp32)
		                                               ? RecurrentStateFormat::Q8_0
		                                               : RecurrentStateFormat::Fp32;
		const KvPoolConfig bad_cfg{64u,
		                           1u,
		                           64u,
		                           KvCacheType::Q8_0,
		                           KvCacheType::Q8_0,
		                           RecurrentStateFormat::Fp32,
		                           other_fmt};
		CHECK(mismatch_be->load_model(gguf, cfg, 0u, 1u, true, false) == 0 &&
		              mismatch_be->alloc_state_paged(bad_cfg) == 0,
		      "init mismatch_be");
		CHECK(mismatch_be->restore_state_snapshot_prefix_slot(0u, xbe_snap, 20u, 0u) ==
		              -EINVAL,
		      "mismatched cached_state_format rejected by prefix-slice restore");
	}

	/* Pure-KV Llama: prefix-slice restore with skip_kv_blocks = 1 (16 tokens skipped) */
	{
		ScopedTempFile tmp_llama(write_tiny_model(ArchKind::Qwen3, 563u, 64u));
		GgufFile gguf_l;
		CHECK(gguf_l.open(tmp_llama.path(), &err) == 0, err.c_str());
		ModelConfig cfg_l;
		CHECK(gguf_l.parse_model_config(cfg_l, &err) == 0, err.c_str());
		auto full_l = create_cpu_backend();
		auto part_l = create_cpu_backend();
		const KvPoolConfig lcfg{64u, 1u, 64u, KvCacheType::F16, KvCacheType::F16};
		CHECK(full_l->load_model(gguf_l, cfg_l, 0u, cfg_l.n_layers, true, true) == 0 &&
		              full_l->alloc_state_paged(lcfg) == 0 &&
		              part_l->load_model(gguf_l, cfg_l, 0u, 1u, true, false) == 0 &&
		              part_l->alloc_state_paged(lcfg) == 0,
		      "load pure-KV llama");
		CHECK(full_l->embed_tokens(prompt.data(), 20u) == 0 &&
		              full_l->run_layer_range_slot(0u, cfg_l.n_layers, 0u, 0u, 20u) == 0,
		      "prefill full_l");
		StateSnapshot lsnap;
		CHECK(full_l->capture_state_snapshot_slot(0u, 20u, 0u, lsnap) == 0,
		      "capture lsnap");
		/* Pre-populate block 0 on part_l and commit it, then skip_kv_blocks=1 restore */
		CHECK(part_l->embed_tokens(prompt.data(), 16u) == 0 &&
		              part_l->run_layer_range_slot(0u, 1u, 0u, 0u, 16u) == 0 &&
		              part_l->commit_full_kv_blocks(0u, prompt.data(), 0u, 16u) == 0,
		      "commit block 0");
		part_l->reset_slot(0u);
		uint32_t matched = 0u;
		CHECK(part_l->match_and_pin_prefix_blocks(0u, prompt.data(), 20u, matched) == 0 &&
		              matched == 16u,
		      "pin block 0 on part_l");
		CHECK(part_l->restore_state_snapshot_prefix_slot(0u, lsnap, 20u, 1u) == 0,
		      "prefix-slice restore with skip_kv_blocks=1");
		/* Verify part_l layer-0 hidden output after skip_kv_blocks=1 restore matches full_l bit-for-bit */
		ScopedSharedBuf lbuf_part, lbuf_ref;
		CHECK(lbuf_part.init(64u * 1024u) && lbuf_ref.init(64u * 1024u), "lbuf");
		CHECK(part_l->embed_tokens(&next_tok, 1u) == 0 &&
		              part_l->run_layer_range_slot(0u, 1u, 0u, 20u, 1u) == 0 &&
		              part_l->write_hidden_to_shared(lbuf_part.buf(), 0u, 1u, true) == 0,
		      "part_l step");
		CHECK(full_l->embed_tokens(&next_tok, 1u) == 0 &&
		              full_l->run_layer_range_slot(0u, 1u, 0u, 20u, 1u) == 0 &&
		              full_l->write_hidden_to_shared(lbuf_ref.buf(), 0u, 1u, true) == 0,
		      "full_l step");
		struct macrdna_metal_buf_info ilp{}, ilr{};
		CHECK(macrdna_metal_buf_get_info(lbuf_part.buf(), &ilp) == 0 &&
		              ilp.cpu_ptr != nullptr &&
		              macrdna_metal_buf_get_info(lbuf_ref.buf(), &ilr) == 0 &&
		              ilr.cpu_ptr != nullptr,
		      "lbuf info");
		const float *lp = static_cast<const float *>(ilp.cpu_ptr);
		const float *lr = static_cast<const float *>(ilr.cpu_ptr);
		std::vector<float> vl_part(lp, lp + cfg_l.residual_dim());
		std::vector<float> vl_ref(lr, lr + cfg_l.residual_dim());
		CHECK(max_abs_diff(vl_part, vl_ref) == 0.0f,
		      "pure-KV skip_kv_blocks=1 prefix-slice restore matches full_l bit-for-bit");
	}

	std::printf("[PASS] test_state_snapshot_prefix_slice_restore (v2/v3 cross-backend + "
	            "skip_kv_blocks)\n");
}

void test_cpu_qsa_paged_and_tight_pool_enospc()
{
	/* 1. qwen4exp QSA sparse attention over paged Q8_0 KV + snapshot round-trip */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen4Exp, 777u, 64u, /*idx_topk=*/12u, /*idx_kpool=*/4u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto be = create_cpu_backend();
		CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      be->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "init qwen4exp paged Q8_0");

		std::vector<int32_t> prompt(24u); /* > idx_topk=12 -> triggers QSA sparse path! */
		for (uint32_t i = 0u; i < 24u; i++)
			prompt[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));

		CHECK(be->set_ple_tokens_slot(0u, prompt.data(), 0u, 24u) == 0 &&
		      be->embed_tokens(prompt.data(), 24u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 24u) == 0,
		      "qwen4exp sparse Q8_0 prefill");
		CHECK(be->commit_full_kv_blocks(0u, prompt.data(), 0u, 24u) == 0, "qwen4exp commit");

		StateSnapshot snap;
		CHECK(be->capture_state_snapshot_slot(0u, 24u, 0u, snap) == 0, "qwen4exp capture");

		uint32_t pinned = 0u;
		CHECK(be->match_and_pin_prefix_blocks(1u, prompt.data(), 16u, pinned) == 0 &&
		      pinned == 16u, "qwen4exp pin 1 block");
		CHECK(be->restore_state_snapshot_slot(1u, snap, 24u, 1u) == 0,
		      "qwen4exp restore with skip_kv_blocks=1");

		const int32_t next_tok = 7;
		std::vector<float> lg0(cfg.vocab_size), lg1(cfg.vocab_size);
		CHECK(be->set_ple_tokens_slot(0u, &next_tok, 24u, 1u) == 0 &&
		      be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 24u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg0.data()) == 0, "qwen4exp slot 0 decode");
		CHECK(be->set_ple_tokens_slot(1u, &next_tok, 24u, 1u) == 0 &&
		      be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 1u, 24u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg1.data()) == 0, "qwen4exp slot 1 decode");
		CHECK(max_abs_diff(lg0, lg1) == 0.0f, "qwen4exp QSA paged Q8_0 skip_kv_blocks bit-exact");
	}

	/* 2. Tight pool (kv_pool_tokens = 32 -> 2 blocks) -ENOSPC preserves existing slot 0 state */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 888u, 64u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto be_tight = create_cpu_backend();
		auto be_ref   = create_cpu_backend();
		CHECK(be_tight->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      be_ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "load qwen35");
		CHECK(be_tight->alloc_state_paged({64u, 2u, 32u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      be_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "alloc tight (2 blocks) & ref backends");

		std::vector<int32_t> prompt(20u);
		for (uint32_t i = 0u; i < 20u; i++)
			prompt[i] = static_cast<int32_t>(2u + (i * 3u) % (cfg.vocab_size - 3u));

		/* Slot 0 consumes both physical blocks (20 tokens -> 2 blocks) */
		CHECK(be_tight->embed_tokens(prompt.data(), 20u) == 0 &&
		      be_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 20u) == 0,
		      "tight slot 0 prefill 20 tokens");
		CHECK(be_ref->embed_tokens(prompt.data(), 20u) == 0 &&
		      be_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 20u) == 0,
		      "ref slot 0 prefill 20 tokens");
		CHECK(be_tight->kv_pool_stats().free_blocks == 0u &&
		      be_tight->kv_pool_stats().used_blocks == 2u, "tight pool full");

		/* Slot 1 prefill must fail with -ENOSPC */
		CHECK(be_tight->embed_tokens(prompt.data(), 4u) == 0 &&
		      be_tight->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 4u) == -ENOSPC,
		      "slot 1 prefill returns -ENOSPC on full pool");

		/* Batched reserve & batched forward including slot 0 + slot 1 must fail atomically
		 * BEFORE mutating slot 0's DeltaNet layer 0 recurrent state! */
		const int32_t btoks[2] = {10, 11};
		const BatchItem bitems[2] = {{0u, 20u}, {1u, 0u}};
		CHECK(be_tight->reserve_batch_kv_blocks(bitems, 2u) == -ENOSPC,
		      "reserve_batch_kv_blocks returns -ENOSPC");
		CHECK(be_tight->embed_tokens(btoks, 2u) == 0 &&
		      be_tight->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == -ENOSPC,
		      "run_layer_range_batched returns -ENOSPC without mutating slot 0 DeltaNet");

		/* Slot 0 continues decoding within block 1 (pos 20..22) -> bit-exact vs undisturbed ref! */
		std::vector<float> lg_t(cfg.vocab_size), lg_r(cfg.vocab_size);
		for (uint32_t step = 0u; step < 3u; step++) {
			const int32_t tok = static_cast<int32_t>(10u + step);
			const uint32_t pos = 20u + step;
			CHECK(be_tight->embed_tokens(&tok, 1u) == 0 &&
			      be_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
			      be_tight->final_norm_and_lm_head(1u, true, lg_t.data()) == 0,
			      "tight slot 0 decode after -ENOSPC");
			CHECK(be_ref->embed_tokens(&tok, 1u) == 0 &&
			      be_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
			      be_ref->final_norm_and_lm_head(1u, true, lg_r.data()) == 0,
			      "ref slot 0 decode");
			CHECK(max_abs_diff(lg_t, lg_r) == 0.0f,
			      "slot 0 state completely uncorrupted after -ENOSPC");
		}
	}

	std::printf("[PASS] test_cpu_qsa_paged_and_tight_pool_enospc\n");
}

void test_pool_incremental_commit_warm_dedup_and_helpers()
{
	/* Static sizing & enum validation helpers */
	CHECK(KvBlockPool::blocks_for_tokens(0u) == 0u, "blocks_for_tokens(0)==0");
	CHECK(KvBlockPool::blocks_for_tokens(1u) == 1u, "blocks_for_tokens(1)==1");
	CHECK(KvBlockPool::blocks_for_tokens(16u) == 1u, "blocks_for_tokens(16)==1");
	CHECK(KvBlockPool::blocks_for_tokens(17u) == 2u, "blocks_for_tokens(17)==2");
	CHECK(KvBlockPool::blocks_for_tokens(0xFFFFFFFFu) == 0x10000000u,
	      "blocks_for_tokens 64-bit overflow safe");
	CHECK(KvBlockPool::default_pool_blocks(4u, 20u, 0u) == 8u,
	      "default_pool_blocks(4, 20, 0) == 8");
	CHECK(KvBlockPool::default_pool_blocks(16u, 1u, 0u) == 16u,
	      "default_pool_blocks(16, 1, 0) == 16");
	CHECK(KvBlockPool::default_pool_blocks(4u, 64u, 32u) == 2u,
	      "default_pool_blocks explicit budget 32 -> 2");
	CHECK(KvBlockPool::default_pool_blocks(4u, 64u, 1u) == 1u,
	      "default_pool_blocks explicit budget 1 -> 1");

	const auto bad_type = static_cast<KvCacheType>(99u);
	CHECK(!kv_type_is_valid(bad_type), "invalid KvCacheType enum rejected by kv_type_is_valid");
	CHECK(!kv_type_valid_for_head_dim(bad_type, 64u),
	      "invalid KvCacheType enum rejected even when head_dim % 32 == 0");

	KvBlockPool pool;
	CHECK(pool.init(4u, 64u, 8u, bad_type, KvCacheType::F16) == -EINVAL,
	      "KvBlockPool::init rejects invalid kv_type_k");
	CHECK(pool.init(4u, 64u, 8u, KvCacheType::F16, bad_type) == -EINVAL,
	      "KvBlockPool::init rejects invalid kv_type_v");
	CHECK(pool.init(4u, 64u, 8u) == 0, "pool init");

	std::vector<int32_t> toks(48u);
	for (uint32_t i = 0u; i < 48u; i++)
		toks[i] = static_cast<int32_t>(1000u + i);

	/* 1. Chunked prefill crossing block boundaries with pos_start > 0 */
	CHECK(pool.ensure_slot_blocks(0u, 10u) == 0, "slot 0 chunk [0..10)");
	CHECK(pool.is_block_writable(0u, 0u), "uncommitted private blk 0 writable");
	CHECK(!pool.is_block_writable(0u, 1u), "unallocated blk 1 not writable");
	pool.commit_full_blocks(0u, toks.data(), 0u, 10u);
	CHECK(pool.is_block_writable(0u, 0u), "incomplete blk 0 stays writable");
	CHECK(pool.count_matching_prefix_blocks(toks.data(), 48u) == 0u, "no full blocks yet");

	CHECK(pool.ensure_slot_blocks(0u, 22u) == 0, "slot 0 chunk [10..22)");
	pool.commit_full_blocks(0u, toks.data(), 10u, 12u);
	CHECK(!pool.is_block_writable(0u, 0u), "completed blk 0 sealed & immutable");
	CHECK(pool.is_block_writable(0u, 1u), "partial blk 1 still writable");
	CHECK(pool.count_matching_prefix_blocks(toks.data(), 48u) == 1u, "1 full block resident");

	CHECK(pool.ensure_slot_blocks(0u, 32u) == 0, "slot 0 chunk [22..32)");
	pool.commit_full_blocks(0u, toks.data(), 22u, 10u);
	CHECK(!pool.is_block_writable(0u, 1u), "completed blk 1 sealed via pos_start=22");
	CHECK(pool.count_matching_prefix_blocks(toks.data(), 48u) == 2u, "2 full blocks resident");

	/* 2. Single-token decode completing a block (pos_start = 15, n_tokens = 1) */
	std::vector<int32_t> toks_b(32u);
	for (uint32_t i = 0u; i < 32u; i++)
		toks_b[i] = static_cast<int32_t>(2000u + i);
	CHECK(pool.ensure_slot_blocks(1u, 16u) == 0, "slot 1 alloc blk 0");
	pool.commit_full_blocks(1u, toks_b.data(), 15u, 1u);
	CHECK(!pool.is_block_writable(1u, 0u), "pos_start=15, n_tokens=1 seals blk 0");
	CHECK(pool.count_matching_prefix_blocks(toks_b.data(), 32u) == 1u, "toks_b blk 0 resident");

	/* 3. Pin blk 0 on slot 2, extend and commit blk 1 via pos_start = 16 */
	CHECK(pool.match_and_pin_prefix(2u, toks_b.data(), 16u) == 16u, "slot 2 pin blk 0");
	CHECK(!pool.is_block_writable(2u, 0u), "pinned blk 0 not writable");
	CHECK(pool.ensure_slot_blocks(2u, 32u) == 0, "slot 2 alloc blk 1");
	CHECK(pool.is_block_writable(2u, 1u), "fresh blk 1 writable");
	pool.commit_full_blocks(2u, toks_b.data(), 16u, 16u);
	CHECK(!pool.is_block_writable(2u, 1u), "blk 1 sealed after pinning blk 0");
	CHECK(pool.count_matching_prefix_blocks(toks_b.data(), 32u) == 2u, "toks_b 2 blocks resident");

	/* 4. match_and_pin_prefix(slot, nullptr, 0u) frees existing blocks consistently */
	CHECK(pool.match_and_pin_prefix(2u, nullptr, 0u) == 0u, "match_and_pin 0 tokens");
	CHECK(pool.slot_num_blocks(2u) == 0u, "match_and_pin 0 tokens freed slot 2");

	/* 5. Warm-block deduplication */
	pool.reset_all();
	CHECK(pool.ensure_slot_blocks(0u, 16u) == 0, "warm dedup slot 0 alloc");
	const uint32_t p_warm = pool.lookup_block(0u, 0u);
	pool.commit_full_blocks(0u, toks.data(), 0u, 16u);
	pool.free_slot(0u);
	auto st = pool.stats();
	CHECK(st.used_blocks == 0u && st.warm_blocks == 1u && st.free_blocks == 7u,
	      "blk 0 moved to warm_list");
	/* count_matching_prefix_blocks sees warm block without promoting it */
	const uint64_t hits_before = pool.stats().shared_block_hits;
	CHECK(pool.count_matching_prefix_blocks(toks.data(), 16u) == 1u,
	      "count_matching_prefix_blocks sees warm block");
	CHECK(pool.stats().warm_blocks == 1u && pool.stats().used_blocks == 0u &&
	      pool.stats().shared_block_hits == hits_before,
	      "count_matching_prefix_blocks is strictly read-only");

	CHECK(pool.ensure_slot_blocks(1u, 16u) == 0, "warm dedup slot 1 private alloc");
	CHECK(pool.lookup_block(1u, 0u) != p_warm, "slot 1 took free block (not warm)");
	pool.commit_full_blocks(1u, toks.data(), 0u, 16u);
	CHECK(pool.lookup_block(1u, 0u) == p_warm, "slot 1 deduplicated onto warm physical block");
	st = pool.stats();
	CHECK(st.used_blocks == 1u && st.warm_blocks == 0u && st.free_blocks == 7u &&
	      st.used_blocks + st.warm_blocks + st.free_blocks == st.total_blocks,
	      "warm dedup conserves used + warm + free == total");

	/* 6. can_ensure_batch_blocks read-only preflight + prepare_restore_blocks atomicity */
	KvBlockPool tight;
	CHECK(tight.init(3u, 64u, 4u) == 0, "tight pool 4 blocks");
	CHECK(tight.ensure_slot_blocks(0u, 48u) == 0, "slot 0 takes 3 blocks");
	tight.commit_full_blocks(0u, toks.data(), 0u, 48u);
	const uint32_t s0_b0 = tight.lookup_block(0u, 0u);
	const uint32_t s0_b1 = tight.lookup_block(0u, 1u);
	const uint32_t s0_b2 = tight.lookup_block(0u, 2u);
	CHECK(tight.avail_blocks() == 1u, "1 block available");

	const BatchItem ok_batch[1]  = {{1u, 0u}};
	const BatchItem bad_batch[2] = {{1u, 0u}, {2u, 0u}};
	tight.clear_dirty();
	CHECK(tight.can_ensure_batch_blocks(ok_batch, 1u), "can_ensure true for 1 needed");
	CHECK(!tight.can_ensure_batch_blocks(bad_batch, 2u), "can_ensure false for 2 needed");
	CHECK(!tight.any_dirty() && tight.avail_blocks() == 1u, "can_ensure is read-only");

	/* Slot 1 pins all 3 shared blocks [0, 1, 2]; prepare_restore_blocks(1, skip=2, copy_seq=37)
	 * must NOT overwrite s0_b2, must allocate the 1 free block as private writable blk 2! */
	CHECK(tight.match_and_pin_prefix(1u, toks.data(), 48u) == 48u, "slot 1 pins 3 shared blks");
	CHECK(tight.lookup_block(1u, 2u) == s0_b2, "slot 1 shares blk 2 before restore");
	CHECK(tight.prepare_restore_blocks(1u, 2u, 37u) == 0, "prepare_restore_blocks succeeds");
	CHECK(tight.lookup_block(1u, 0u) == s0_b0 && tight.lookup_block(1u, 1u) == s0_b1,
	      "skip_kv_blocks=2 preserved pinned [0, 1]");
	CHECK(tight.lookup_block(1u, 2u) != s0_b2 && tight.is_block_writable(1u, 2u),
	      "blk 2 replaced with fresh private writable block");
	CHECK(tight.lookup_block(0u, 2u) == s0_b2 && !tight.is_block_writable(0u, 2u),
	      "slot 0 shared blk 2 untouched & still sealed");

	/* Now avail_blocks()==0; slot 1 holds [s0_b0(rc=2), s0_b1(rc=2), priv(rc=1)].
	 * prepare_restore_blocks(1, skip=0, copy_seq=32) needs 2 blocks but only 1 is reclaimable -> -ENOSPC
	 * with zero mutation! */
	CHECK(tight.avail_blocks() == 0u, "pool full");
	const uint32_t s1_priv = tight.lookup_block(1u, 2u);
	CHECK(tight.prepare_restore_blocks(1u, 0u, 32u) == -ENOSPC,
	      "prepare_restore_blocks(skip=0) rejects -ENOSPC without mutating slot 1");
	CHECK(tight.slot_num_blocks(1u) == 3u && tight.lookup_block(1u, 2u) == s1_priv,
	      "slot 1 unchanged after -ENOSPC");

	/* Reclaiming slot 1's own exclusive block allows copy_seq=16 (needs 1 block) to succeed! */
	CHECK(tight.prepare_restore_blocks(1u, 0u, 16u) == 0,
	      "prepare_restore_blocks reclaims slot 1 exclusive block");
	CHECK(tight.slot_num_blocks(1u) == 1u && tight.is_block_writable(1u, 0u),
	      "slot 1 now has 1 private writable block");

	std::printf("[PASS] test_pool_incremental_commit_warm_dedup_and_helpers\n");
}

void test_quant_row_edge_cases()
{
	const uint32_t hd = 64u;
	std::vector<float> q_ones(hd, 1.0f);

	/* 1. All-zero groups across F16, Q8_0, Q4_0 */
	std::vector<float> zeros(hd, 0.0f);
	for (KvCacheType kt : {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0}) {
		std::vector<uint8_t> row(kv_row_bytes(kt, hd), 0xAAu);
		quantize_kv_row(kt, zeros.data(), row.data(), hd);
		CHECK(dot_kv_row(kt, row.data(), q_ones.data(), hd) == 0.0f,
		      "all-zero row dot == 0");
		std::vector<float> acc(hd, 0.0f);
		axpy_kv_row(kt, row.data(), 1.0f, acc.data(), hd);
		for (float v : acc)
			CHECK(v == 0.0f, "all-zero row axpy == 0");
	}

	/* 2. Negative-max Q4_0 group (amax_signed < 0) */
	{
		std::vector<float> neg_max(hd, 0.0f);
		neg_max[0]  = -4.0f;
		neg_max[17] =  3.5f;
		neg_max[32] = -2.0f;
		neg_max[49] =  1.75f;
		std::vector<uint8_t> row(kv_row_bytes(KvCacheType::Q4_0, hd), 0u);
		quantize_kv_row(KvCacheType::Q4_0, neg_max.data(), row.data(), hd);
		std::vector<float> deq(hd, 0.0f);
		axpy_kv_row(KvCacheType::Q4_0, row.data(), 1.0f, deq.data(), hd);
		CHECK(std::fabs(deq[0]  - (-4.0f)) < 1e-3f, "Q4_0 neg-max lane 0 exact");
		CHECK(std::fabs(deq[17] -   3.5f ) < 1e-3f, "Q4_0 neg-max lane 17 exact");
		CHECK(std::fabs(deq[32] - (-2.0f)) < 1e-3f, "Q4_0 neg-max lane 32 exact");
		CHECK(std::fabs(deq[49] -  1.75f ) < 1e-3f, "Q4_0 neg-max lane 49 exact");
		const float dot_ref = -4.0f + 3.5f - 2.0f + 1.75f;
		CHECK(std::fabs(dot_kv_row(KvCacheType::Q4_0, row.data(), q_ones.data(), hd) - dot_ref) < 1e-2f,
		      "Q4_0 neg-max dot matches");
	}

	/* 3. Alternating signs across split-half nibbles in Q8_0 and Q4_0 */
	{
		std::vector<float> alt(hd);
		for (uint32_t i = 0u; i < hd; i++)
			alt[i] = (i & 1u) ? -2.0f : 2.0f;
		for (KvCacheType kt : {KvCacheType::Q8_0, KvCacheType::Q4_0}) {
			std::vector<uint8_t> row(kv_row_bytes(kt, hd), 0u);
			quantize_kv_row(kt, alt.data(), row.data(), hd);
			std::vector<float> deq(hd, 0.0f);
			axpy_kv_row(kt, row.data(), 1.0f, deq.data(), hd);
			const float tol = (kt == KvCacheType::Q8_0) ? 0.05f : 0.30f;
			for (uint32_t i = 0u; i < hd; i++) {
				CHECK(std::isfinite(deq[i]) && std::fabs(deq[i] - alt[i]) <= tol,
				      "alternating sign dequant within tol");
				CHECK((alt[i] > 0.0f) == (deq[i] > 0.0f), "alternating sign preserved");
			}
		}
	}

	/* 4. NaN clamping (all-NaN and mixed finite + NaN): zero UB, strictly finite outputs */
	{
		const float qnan = std::numeric_limits<float>::quiet_NaN();
		std::vector<float> all_nan(hd, qnan);
		std::vector<float> mix_nan(hd, 1.0f);
		mix_nan[3]  = qnan;
		mix_nan[19] = qnan;
		mix_nan[40] = qnan;
		for (KvCacheType kt : {KvCacheType::Q8_0, KvCacheType::Q4_0}) {
			std::vector<uint8_t> r1(kv_row_bytes(kt, hd), 0u);
			std::vector<uint8_t> r2(kv_row_bytes(kt, hd), 0u);
			quantize_kv_row(kt, all_nan.data(), r1.data(), hd);
			quantize_kv_row(kt, mix_nan.data(), r2.data(), hd);
			CHECK(std::isfinite(dot_kv_row(kt, r1.data(), q_ones.data(), hd)),
			      "all-NaN row dot finite");
			CHECK(std::isfinite(dot_kv_row(kt, r2.data(), q_ones.data(), hd)),
			      "mixed-NaN row dot finite");
			std::vector<float> a1(hd, 0.0f), a2(hd, 0.0f);
			axpy_kv_row(kt, r1.data(), 1.0f, a1.data(), hd);
			axpy_kv_row(kt, r2.data(), 1.0f, a2.data(), hd);
			for (uint32_t i = 0u; i < hd; i++) {
				CHECK(std::isfinite(a1[i]) && std::isfinite(a2[i]),
				      "NaN row axpy finite");
			}
		}
	}

	std::printf("[PASS] test_quant_row_edge_cases\n");
}

void test_cpu_cow_protection_restore_atomicity_and_alloc_compat()
{
	ScopedTempFile tmp_q3(write_tiny_model(ArchKind::Qwen3, 404u, 64u));
	GgufFile gguf_q3;
	std::string err;
	CHECK(gguf_q3.open(tmp_q3.path(), &err) == 0, err.c_str());
	ModelConfig cfg_q3;
	CHECK(gguf_q3.parse_model_config(cfg_q3, &err) == 0, err.c_str());

	/* 1. alloc_state_slots(20, 4) & (1, 16) backward compatibility (C2 regression) */
	{
		auto be = create_cpu_backend();
		CHECK(be->load_model(gguf_q3, cfg_q3, 0u, cfg_q3.n_layers, true, true) == 0, "load q3");
		CHECK(be->alloc_state_paged({64u, 2u, 0u, static_cast<KvCacheType>(99u), KvCacheType::F16}) == -EINVAL,
		      "CpuRefBackend rejects invalid KvCacheType enum");

		CHECK(be->alloc_state_slots(20u, 4u) == 0, "alloc_state_slots(20, 4)");
		CHECK(be->kv_pool_stats().total_blocks == 8u, "alloc_state_slots(20, 4) allocates 4*2=8 blocks");
		std::vector<int32_t> p20(20u, 5);
		for (uint32_t s = 0u; s < 4u; s++) {
			CHECK(be->embed_tokens(p20.data(), 20u) == 0 &&
			      be->run_layer_range_slot(0u, cfg_q3.n_layers, s, 0u, 20u) == 0,
			      "all 4 slots reach max_seq_len=20 without -ENOSPC");
		}
		CHECK(be->kv_pool_stats().used_blocks == 8u && be->kv_pool_stats().free_blocks == 0u,
		      "all 8 blocks used cleanly");

		CHECK(be->alloc_state_slots(1u, 16u) == 0, "alloc_state_slots(1, 16)");
		CHECK(be->kv_pool_stats().total_blocks == 16u, "alloc_state_slots(1, 16) allocates 16 blocks");
	}

	/* 2. CoW write-guard + match_and_pin(n=0) + restore with 0 < skip_kv_blocks < cur_blks (C1) */
	{
		auto be = create_cpu_backend();
		auto be_ref = create_cpu_backend();
		CHECK(be->load_model(gguf_q3, cfg_q3, 0u, cfg_q3.n_layers, true, true) == 0 &&
		      be_ref->load_model(gguf_q3, cfg_q3, 0u, cfg_q3.n_layers, true, true) == 0, "load q3");
		CHECK(be->alloc_state_paged({64u, 4u, 256u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      be_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "alloc paged");

		std::vector<int32_t> prompt_a(48u), prompt_b(37u);
		for (uint32_t i = 0u; i < 48u; i++)
			prompt_a[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg_q3.vocab_size - 4u));
		for (uint32_t i = 0u; i < 32u; i++)
			prompt_b[i] = prompt_a[i];
		for (uint32_t i = 32u; i < 37u; i++)
			prompt_b[i] = static_cast<int32_t>(4u + ((i * 7u + 11u) % (cfg_q3.vocab_size - 5u)));

		/* Slot 0 prefills 48 tokens (3 full blocks) and seals all 3 blocks */
		CHECK(be->embed_tokens(prompt_a.data(), 48u) == 0 &&
		      be->run_layer_range_slot(0u, cfg_q3.n_layers, 0u, 0u, 48u) == 0 &&
		      be->commit_full_kv_blocks(0u, prompt_a.data(), 0u, 48u) == 0, "slot 0 prefill & commit");
		CHECK(be_ref->embed_tokens(prompt_a.data(), 48u) == 0 &&
		      be_ref->run_layer_range_slot(0u, cfg_q3.n_layers, 0u, 0u, 48u) == 0, "ref prefill A");
		CHECK(be->count_matching_prefix_blocks(prompt_a.data(), 48u) == 3u,
		      "CpuRefBackend::count_matching_prefix_blocks == 3");

		/* CoW immutability write-guard: writing into committed block 0 or 2 must fail with -EINVAL */
		const int32_t dummy_tok = 6;
		CHECK(be->embed_tokens(&dummy_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg_q3.n_layers, 0u, 15u, 1u) == -EINVAL,
		      "CoW write-guard rejects run_layer_range_slot on committed blk 0");
		const int32_t btoks2[2] = {6, 7};
		const BatchItem bitems2[2] = {{0u, 47u}, {3u, 0u}};
		CHECK(be->embed_tokens(btoks2, 2u) == 0 &&
		      be->run_layer_range_batched(0u, cfg_q3.n_layers, bitems2, 2u) == -EINVAL,
		      "CoW write-guard rejects run_layer_range_batched on committed blk 2");
		CHECK(be->kv_pool_stats().used_blocks == 3u,
		      "batched CoW rejection did not allocate blocks for slot 3");

		/* import_layer_state over committed slot 0 block 0 must fail with -EINVAL */
		ScopedSharedBuf sbuf;
		CHECK(sbuf.init(64u * 1024u), "init shared buf");
		CHECK(be->export_layer_state(0u, 0u, 16u, sbuf.buf(), 0u) == 0, "export committed blk 0 ok");
		CHECK(be->import_layer_state(0u, 0u, 16u, sbuf.buf(), 0u) == -EINVAL,
		      "CoW write-guard rejects import_layer_state onto committed blk 0");
		CHECK(be->export_layer_state(0u, 48u, 4u, sbuf.buf(), 0u) == -EINVAL,
		      "export_layer_state upfront check rejects unallocated range");

		/* Slot 1 prefills prompt_b (37 tokens, shares [0..32), diverges [32..37)) and captures snap_b */
		CHECK(be->embed_tokens(prompt_b.data(), 37u) == 0 &&
		      be->run_layer_range_slot(0u, cfg_q3.n_layers, 1u, 0u, 37u) == 0, "slot 1 prefill B");
		StateSnapshot snap_b;
		CHECK(be->capture_state_snapshot_slot(1u, 37u, 0u, snap_b) == 0, "capture snap_b");

		/* C1 test: Slot 2 pins ALL 3 blocks [0, 1, 2] of prompt_a, then restores snap_b with skip_kv_blocks=2! */
		uint32_t matched = 0u;
		CHECK(be->match_and_pin_prefix_blocks(2u, prompt_a.data(), 48u, matched) == 0 &&
		      matched == 48u, "slot 2 pins 3 shared blocks");
		CHECK(be->restore_state_snapshot_slot(2u, snap_b, 37u, 2u) == 0,
		      "restore snap_b onto slot 2 with 0 < skip_kv_blocks(2) < cur_blks(3)");

		/* Verify BOTH slot 2 matches slot 1 AND slot 0's shared block 2 was NOT corrupted! */
		const int32_t next_tok = 11;
		std::vector<float> lg0(cfg_q3.vocab_size), lg0_ref(cfg_q3.vocab_size);
		std::vector<float> lg1(cfg_q3.vocab_size), lg2(cfg_q3.vocab_size);
		CHECK(be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg_q3.n_layers, 0u, 48u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg0.data()) == 0, "slot 0 decode");
		CHECK(be_ref->embed_tokens(&next_tok, 1u) == 0 &&
		      be_ref->run_layer_range_slot(0u, cfg_q3.n_layers, 0u, 48u, 1u) == 0 &&
		      be_ref->final_norm_and_lm_head(1u, true, lg0_ref.data()) == 0, "ref slot 0 decode");
		CHECK(max_abs_diff(lg0, lg0_ref) == 0.0f,
		      "C1: slot 0 shared block 2 completely uncorrupted after slot 2 restore");

		CHECK(be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg_q3.n_layers, 1u, 37u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg1.data()) == 0, "slot 1 decode");
		CHECK(be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg_q3.n_layers, 2u, 37u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg2.data()) == 0, "slot 2 decode");
		CHECK(max_abs_diff(lg1, lg2) == 0.0f,
		      "C1: slot 2 restored trailing [32..37) matches slot 1 bit-exact");

		/* Truncated Qwen3 restore at exact block boundary copy_seq == skip_kv_blocks * 16 */
		CHECK(be->match_and_pin_prefix_blocks(3u, prompt_a.data(), 48u, matched) == 0 &&
		      matched == 48u, "slot 3 pins 3 blocks");
		CHECK(be->restore_state_snapshot_slot(3u, snap_b, 32u, 2u) == 0,
		      "truncated Qwen3 restore with copy_seq == skip_kv_blocks * 16");
		std::vector<float> lg3(cfg_q3.vocab_size), lg3_ref(cfg_q3.vocab_size);
		CHECK(be->embed_tokens(&next_tok, 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg_q3.n_layers, 3u, 32u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, lg3.data()) == 0, "slot 3 decode at pos 32");
		CHECK(be_ref->embed_tokens(prompt_a.data(), 32u) == 0 &&
		      be_ref->run_layer_range_slot(0u, cfg_q3.n_layers, 1u, 0u, 32u) == 0 &&
		      be_ref->embed_tokens(&next_tok, 1u) == 0 &&
		      be_ref->run_layer_range_slot(0u, cfg_q3.n_layers, 1u, 32u, 1u) == 0 &&
		      be_ref->final_norm_and_lm_head(1u, true, lg3_ref.data()) == 0, "ref pos 32 decode");
		CHECK(max_abs_diff(lg3, lg3_ref) == 0.0f, "truncated exact-boundary restore bit-exact");

		/* match_and_pin_prefix_blocks(slot, nullptr, 0) frees slot; (nullptr, 16) returns -EINVAL */
		CHECK(be->match_and_pin_prefix_blocks(3u, nullptr, 16u, matched) == -EINVAL,
		      "nullptr with n_tokens>0 returns -EINVAL");
		CHECK(be->match_and_pin_prefix_blocks(3u, nullptr, 0u, matched) == 0 && matched == 0u,
		      "n_tokens==0 with nullptr clears slot 3");
	}

	/* 3. Hybrid Qwen35 restore -ENOSPC atomicity for both skip_kv_blocks == 0 and > 0 (I2 regression) */
	{
		ScopedTempFile tmp_q35(write_tiny_model(ArchKind::Qwen35, 606u, 64u));
		GgufFile gguf_q35;
		CHECK(gguf_q35.open(tmp_q35.path(), &err) == 0, err.c_str());
		ModelConfig cfg_q35;
		CHECK(gguf_q35.parse_model_config(cfg_q35, &err) == 0, err.c_str());

		auto be_src   = create_cpu_backend();
		auto be_tight = create_cpu_backend();
		auto be_ref   = create_cpu_backend();
		CHECK(be_src->load_model(gguf_q35, cfg_q35, 0u, cfg_q35.n_layers, true, true) == 0 &&
		      be_tight->load_model(gguf_q35, cfg_q35, 0u, cfg_q35.n_layers, true, true) == 0 &&
		      be_ref->load_model(gguf_q35, cfg_q35, 0u, cfg_q35.n_layers, true, true) == 0,
		      "load qwen35");
		CHECK(be_src->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      be_tight->alloc_state_paged({64u, 2u, 32u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      be_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "alloc qwen35 tight=2 blocks");

		std::vector<int32_t> p37(37u);
		for (uint32_t i = 0u; i < 37u; i++)
			p37[i] = static_cast<int32_t>(3u + (i * 9u) % (cfg_q35.vocab_size - 4u));
		CHECK(be_src->embed_tokens(p37.data(), 37u) == 0 &&
		      be_src->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 0u, 37u) == 0, "src prefill 37");
		StateSnapshot snap_3blk;
		CHECK(be_src->capture_state_snapshot_slot(0u, 37u, 0u, snap_3blk) == 0, "capture 3-blk snap");

		/* Fill both blocks in be_tight: slot 0 has 16 tokens (committed), slot 1 has 10 tokens */
		CHECK(be_tight->embed_tokens(p37.data(), 16u) == 0 &&
		      be_tight->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 0u, 16u) == 0 &&
		      be_tight->commit_full_kv_blocks(0u, p37.data(), 0u, 16u) == 0, "tight slot 0 prefill 16");
		CHECK(be_ref->embed_tokens(p37.data(), 16u) == 0 &&
		      be_ref->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 0u, 16u) == 0, "ref slot 0 prefill 16");
		CHECK(be_tight->embed_tokens(p37.data(), 10u) == 0 &&
		      be_tight->run_layer_range_slot(0u, cfg_q35.n_layers, 1u, 0u, 10u) == 0, "tight slot 1 prefill 10");
		CHECK(be_tight->kv_pool_stats().free_blocks == 0u, "tight pool full (2/2)");

		const BatchItem probe_fail[1] = {{0u, 16u}};
		CHECK(!be_tight->can_reserve_batch_kv_blocks(probe_fail, 1u),
		      "can_reserve_batch_kv_blocks false when pool full");

		/* Restore needing 3 blocks with skip_kv_blocks == 0 -> -ENOSPC with ZERO mutation of slot 0! */
		CHECK(be_tight->restore_state_snapshot_slot(0u, snap_3blk, 37u, 0u) == -ENOSPC,
		      "I2: restore(skip=0) returns -ENOSPC");
		/* Restore needing 2 more blocks with skip_kv_blocks == 1 -> -ENOSPC with ZERO mutation! */
		CHECK(be_tight->restore_state_snapshot_slot(0u, snap_3blk, 37u, 1u) == -ENOSPC,
		      "I2: restore(skip=1) returns -ENOSPC");

		/* Free slot 1 so slot 0 can decode pos 16; if slot 0's KV or DeltaNet state was wiped,
		 * logits at pos 16 would diverge from be_ref! */
		be_tight->reset_slot(1u);
		const int32_t tok16 = 13;
		std::vector<float> lg_t(cfg_q35.vocab_size), lg_r(cfg_q35.vocab_size);
		CHECK(be_tight->embed_tokens(&tok16, 1u) == 0 &&
		      be_tight->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 16u, 1u) == 0 &&
		      be_tight->final_norm_and_lm_head(1u, true, lg_t.data()) == 0, "tight slot 0 decode");
		CHECK(be_ref->embed_tokens(&tok16, 1u) == 0 &&
		      be_ref->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 16u, 1u) == 0 &&
		      be_ref->final_norm_and_lm_head(1u, true, lg_r.data()) == 0, "ref slot 0 decode");
		CHECK(max_abs_diff(lg_t, lg_r) == 0.0f,
		      "I2: slot 0 KV + DeltaNet state completely intact after -ENOSPC restore(skip=0 & 1)");
	}

	/* 4. Chunked export/import across a 16-token block boundary + -ENOSPC on import */
	{
		ScopedTempFile tmp_q35(write_tiny_model(ArchKind::Qwen35, 707u, 64u));
		GgufFile gguf_q35;
		CHECK(gguf_q35.open(tmp_q35.path(), &err) == 0, err.c_str());
		ModelConfig cfg_q35;
		CHECK(gguf_q35.parse_model_config(cfg_q35, &err) == 0, err.c_str());

		auto p_be   = create_cpu_backend();
		auto d_be   = create_cpu_backend();
		auto tiny_d = create_cpu_backend();
		CHECK(p_be->load_model(gguf_q35, cfg_q35, 0u, cfg_q35.n_layers, true, true) == 0 &&
		      d_be->load_model(gguf_q35, cfg_q35, 0u, cfg_q35.n_layers, true, true) == 0 &&
		      tiny_d->load_model(gguf_q35, cfg_q35, 0u, cfg_q35.n_layers, true, true) == 0,
		      "load chunked export/import backends");
		CHECK(p_be->alloc_state_paged({64u, 1u, 64u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      d_be->alloc_state_paged({64u, 1u, 64u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      tiny_d->alloc_state_paged({64u, 1u, 16u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "alloc chunked backends (tiny_d has 1 block)");

		std::vector<int32_t> p25(25u);
		for (uint32_t i = 0u; i < 25u; i++)
			p25[i] = static_cast<int32_t>(2u + (i * 11u) % (cfg_q35.vocab_size - 3u));
		CHECK(p_be->embed_tokens(p25.data(), 25u) == 0 &&
		      p_be->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 0u, 25u) == 0, "prefill 25");

		ScopedSharedBuf sbuf;
		CHECK(sbuf.init(128u * 1024u), "shared buf");
		/* Export/import layer 0 (recurrent) once, layer 1 (full attn) in two chunks [0..12) and [12..25) */
		CHECK(p_be->export_layer_state(0u, 0u, 25u, sbuf.buf(), 0u) == 0 &&
		      d_be->import_layer_state(0u, 0u, 25u, sbuf.buf(), 0u) == 0, "layer 0 transfer");
		CHECK(p_be->export_layer_state(1u, 0u, 12u, sbuf.buf(), 0u) == 0 &&
		      d_be->import_layer_state(1u, 0u, 12u, sbuf.buf(), 0u) == 0, "layer 1 chunk [0..12)");
		CHECK(p_be->export_layer_state(1u, 12u, 13u, sbuf.buf(), 0u) == 0 &&
		      d_be->import_layer_state(1u, 12u, 13u, sbuf.buf(), 0u) == 0, "layer 1 chunk [12..25)");

		/* tiny_d (1 block) must fail with -ENOSPC importing chunk [12..25) */
		CHECK(tiny_d->import_layer_state(1u, 12u, 13u, sbuf.buf(), 0u) == -ENOSPC,
		      "import_layer_state returns -ENOSPC when target pool too small");

		const int32_t tok25 = 15;
		std::vector<float> lg_p(cfg_q35.vocab_size), lg_d(cfg_q35.vocab_size);
		CHECK(p_be->embed_tokens(&tok25, 1u) == 0 &&
		      p_be->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 25u, 1u) == 0 &&
		      p_be->final_norm_and_lm_head(1u, true, lg_p.data()) == 0, "p_be decode");
		CHECK(d_be->embed_tokens(&tok25, 1u) == 0 &&
		      d_be->run_layer_range_slot(0u, cfg_q35.n_layers, 0u, 25u, 1u) == 0 &&
		      d_be->final_norm_and_lm_head(1u, true, lg_d.data()) == 0, "d_be decode");
		CHECK(max_abs_diff(lg_p, lg_d) == 0.0f, "chunked cross-boundary export/import bit-exact");
	}

	std::printf("[PASS] test_cpu_cow_protection_restore_atomicity_and_alloc_compat\n");
}

void test_backend_defaults_and_snapshot_v2_validation()
{
	class StubBackend final : public ComputeBackend {
	public:
		KvPoolConfig last_alloc_cfg{};
		BackendKind kind() const override { return BackendKind::Cpu; }
		std::string device_name() const override { return "stub"; }
		int load_model(const ModelStore &, const ModelConfig &, uint32_t, uint32_t,
			       bool, bool, const ExpertSlice &) override { return 0; }
		int alloc_state_paged(const KvPoolConfig &cfg) override
		{
			last_alloc_cfg = cfg;
			return 0;
		}
		void reset_state() override {}
		int snapshot_recurrent_state() override { return 0; }
		int rollback_recurrent_state() override { return 0; }
		int embed_tokens(const int32_t *, uint32_t) override { return 0; }
		int run_layer_range_slot(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override { return 0; }
		int final_norm_and_lm_head(uint32_t, bool, float *) override { return 0; }
		int write_hidden_to_shared(macrdna_metal_buf_t *, size_t, uint32_t, bool) override { return 0; }
		int read_hidden_from_shared(macrdna_metal_buf_t *, size_t, uint32_t, bool) override { return 0; }
		size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
		int export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t,
		                            macrdna_metal_buf_t *, size_t) override
		{
			return 0;
		}
		int import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t,
		                            macrdna_metal_buf_t *, size_t) override
		{
			return 0;
		}
		int sync() override { return 0; }
	};

	StubBackend stub;
	CHECK(stub.alloc_state_slots(0u, 1u) == -EINVAL,
	      "base alloc_state_slots rejects max_seq_len==0");
	CHECK(stub.alloc_state_slots(32u, 0u) == -EINVAL,
	      "base alloc_state_slots rejects max_slots==0");
	CHECK(stub.alloc_state_slots(32u, kMaxBatchSlots + 1u) == -EINVAL,
	      "base alloc_state_slots rejects max_slots > kMaxBatchSlots");
	CHECK(stub.alloc_state(32u) == 0 &&
	      stub.last_alloc_cfg.max_seq_len == 32u &&
	      stub.last_alloc_cfg.max_slots == 1u &&
	      stub.last_alloc_cfg.kv_type_k == KvCacheType::F16 &&
	      stub.last_alloc_cfg.kv_type_v == KvCacheType::F16,
	      "base alloc_state forwards non-virtually to alloc_state_paged");
	CHECK(stub.can_reserve_batch_kv_blocks(nullptr, 0u), "base can_reserve_batch_kv_blocks default true");
	CHECK(stub.reserve_batch_kv_blocks(nullptr, 0u) == 0, "base reserve_batch_kv_blocks default 0");
	CHECK(stub.count_matching_prefix_blocks(nullptr, 0u) == 0u, "base count_matching_prefix_blocks default 0");
	uint32_t m = 99u;
	CHECK(stub.match_and_pin_prefix_blocks(0u, nullptr, 0u, m) == 0 && m == 0u,
	      "base match_and_pin_prefix_blocks resets matched=0");
	CHECK(stub.commit_full_kv_blocks(0u, nullptr, 0u, 0u) == 0, "base commit_full_kv_blocks default 0");
	CHECK(stub.kv_pool_stats().total_blocks == 0u, "base kv_pool_stats default empty");

	StateSnapshot dummy_snap;
	CHECK(stub.restore_state_snapshot(dummy_snap, 0u) == -ENOSYS,
	      "base restore_state_snapshot forwards to restore_state_snapshot_slot (-ENOSYS)");
	CHECK(stub.restore_state_snapshot_slot(0u, dummy_snap, 0u, 1u) == -ENOSYS,
	      "base restore_state_snapshot_slot default -ENOSYS");

	/* MetalBackend now implements paged KV & skip_kv_blocks > 0 natively;
	 * verify invalid KvCacheType enum is still rejected with -EINVAL. */
	macrdna_metal_ctx_t *mctx = nullptr;
	if (macrdna_metal_ctx_create(&mctx) == 0 && mctx) {
		auto metal_be = create_metal_backend(mctx);
		if (metal_be) {
			CHECK(metal_be->alloc_state_paged({32u, 1u, 0u, static_cast<KvCacheType>(99u), KvCacheType::F16}) == -EINVAL,
			      "MetalBackend rejects invalid KvCacheType enum with -EINVAL");
		}
		metal_be.reset();
		macrdna_metal_ctx_destroy(mctx);
	}

	/* validate_state_snapshot_header: reject v1, K-only mismatch, V-only mismatch; accept v2 */
	auto make_snap = [](uint32_t ver, KvCacheType tk, KvCacheType tv) {
		StateSnapshot s;
		StateSnapshotHeader h{kSnapMagicCpu, ver, 0u, 2u, 16u, 0u, 0u, 0u,
				      static_cast<uint32_t>(tk), static_cast<uint32_t>(tv)};
		s.payload.resize(sizeof(h));
		std::memcpy(s.payload.data(), &h, sizeof(h));
		return s;
	};
	StateSnapshotHeader hdr_out{};
	uint32_t copy_seq = 0u, mtp_copy = 0u;
	CHECK(validate_state_snapshot_header(make_snap(1u, KvCacheType::F16, KvCacheType::F16),
					     kSnapMagicCpu, 0u, 2u, false, false, false, 64u, 0u,
					     hdr_out, copy_seq, mtp_copy, true,
					     KvCacheType::F16, KvCacheType::F16) == -EINVAL,
	      "v1 snapshot rejected");
	CHECK(validate_state_snapshot_header(make_snap(2u, KvCacheType::Q8_0, KvCacheType::F16),
					     kSnapMagicCpu, 0u, 2u, false, false, false, 64u, 0u,
					     hdr_out, copy_seq, mtp_copy, true,
					     KvCacheType::F16, KvCacheType::F16) == -EINVAL,
	      "kv_type_k mismatch rejected");
	CHECK(validate_state_snapshot_header(make_snap(2u, KvCacheType::F16, KvCacheType::Q4_0),
					     kSnapMagicCpu, 0u, 2u, false, false, false, 64u, 0u,
					     hdr_out, copy_seq, mtp_copy, true,
					     KvCacheType::F16, KvCacheType::F16) == -EINVAL,
	      "kv_type_v mismatch rejected");
	CHECK(validate_state_snapshot_header(make_snap(2u, KvCacheType::Q8_0, KvCacheType::Q4_0),
					     kSnapMagicCpu, 0u, 2u, false, false, false, 64u, 0u,
					     hdr_out, copy_seq, mtp_copy, true,
					     KvCacheType::Q8_0, KvCacheType::Q4_0) == 0 &&
	      copy_seq == 16u, "matching v2 snapshot accepted");

	std::printf("[PASS] test_backend_defaults_and_snapshot_v2_validation\n");
}

/* -------------------------------------------------------------------------- */
/* Direct BackendStateCoordinator test suite against an in-memory fake seam   */
/* (zero GPUs, zero GGUF files, deterministic fault injection)                */
/* -------------------------------------------------------------------------- */
void test_backend_state_coordinator_with_fake_adapter()
{
	class FakeDeviceStateAdapter final : public DeviceStateAdapter {
	public:
		int      fail_alloc_rc       = 0;
		int      fail_transfer_rc    = 0;
		uint32_t transfer_calls      = 0u;
		uint32_t reset_slot_calls    = 0u;
		uint32_t reset_all_calls     = 0u;
		uint32_t qsa_repool_calls    = 0u;
		uint32_t last_qsa_pool_start = 0u;
		uint32_t last_qsa_pool_end   = 0u;

		/* Backing memory for 2 layers: layer 0 FullAttention + QSA + PLE, layer 1 Linear + PLE */
		std::vector<uint8_t>              k_pool;
		std::vector<uint8_t>              v_pool;
		std::vector<std::vector<uint8_t>> qsa_idx;
		std::vector<std::vector<uint8_t>> conv_st;
		std::vector<std::vector<uint8_t>> delta_s;
		std::vector<std::vector<uint8_t>> ple_l0;
		std::vector<std::vector<uint8_t>> ple_l1;
		std::vector<uint8_t>              mtp_k;
		std::vector<uint8_t>              mtp_v;
		std::vector<std::vector<int32_t>> ple_hist;

		int alloc_device_state(const DeviceStateAllocPlan &plan,
				       const KvBlockPool & /*initial_pool*/) override
		{
			if (fail_alloc_rc != 0)
				return fail_alloc_rc;
			k_pool.assign(plan.k_pool_bytes, 0u);
			v_pool.assign(plan.v_pool_bytes, 0u);
			qsa_idx.assign(plan.max_slots, std::vector<uint8_t>(plan.max_seq_len * 8u * sizeof(float), 0u));
			conv_st.assign(plan.max_slots, std::vector<uint8_t>(64u, 0u));
			delta_s.assign(plan.max_slots,
				       std::vector<uint8_t>(recurrent_state_bytes(plan.live_state_format, 32u), 0u));
			ple_l0.assign(plan.max_slots, std::vector<uint8_t>(32u, 0u));
			ple_l1.assign(plan.max_slots, std::vector<uint8_t>(32u, 0u));
			mtp_k.assign(plan.max_seq_len * 2u * 32u * sizeof(uint16_t), 0u);
			mtp_v.assign(plan.max_seq_len * 2u * 32u * sizeof(uint16_t), 0u);
			ple_hist.assign(plan.max_slots, std::vector<int32_t>(plan.max_seq_len, -1));
			return 0;
		}

		void reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/) override
		{
			reset_slot_calls++;
			if (slot_id < qsa_idx.size()) {
				std::fill(qsa_idx[slot_id].begin(), qsa_idx[slot_id].end(), 0u);
				std::fill(conv_st[slot_id].begin(), conv_st[slot_id].end(), 0u);
				std::fill(delta_s[slot_id].begin(), delta_s[slot_id].end(), 0u);
				std::fill(ple_l0[slot_id].begin(), ple_l0[slot_id].end(), 0u);
				std::fill(ple_l1[slot_id].begin(), ple_l1[slot_id].end(), 0u);
				std::fill(ple_hist[slot_id].begin(), ple_hist[slot_id].end(), -1);
			}
			if (slot_id == 0u) {
				std::fill(mtp_k.begin(), mtp_k.end(), 0u);
				std::fill(mtp_v.begin(), mtp_v.end(), 0u);
			}
		}

		void reset_all_non_kv() override
		{
			reset_all_calls++;
			for (uint32_t s = 0u; s < qsa_idx.size(); s++)
				reset_slot_non_kv(s, false);
		}

		int transfer_batch(const StateTransferBatch &batch) override
		{
			transfer_calls++;
			if (fail_transfer_rc != 0)
				return fail_transfer_rc;
			for (const auto &op : batch.ops) {
				if (op.kind == StateTransferKind::KvRange) {
					transfer_kv_range_direct(batch, op, k_pool.data(), v_pool.data());
				} else if (op.kind == StateTransferKind::AuxSlice) {
					std::vector<uint8_t> *vec = nullptr;
					switch (op.aux_kind) {
					case StateAuxKind::QsaIdxK:   vec = &qsa_idx[op.slot_id]; break;
					case StateAuxKind::ConvState: vec = &conv_st[op.slot_id]; break;
					case StateAuxKind::DeltaS:    vec = &delta_s[op.slot_id]; break;
					case StateAuxKind::PleConv:
						vec = (op.layer_idx == 0u) ? &ple_l0[op.slot_id] : &ple_l1[op.slot_id];
						break;
					case StateAuxKind::MtpK: vec = &mtp_k; break;
					case StateAuxKind::MtpV: vec = &mtp_v; break;
					case StateAuxKind::DsaIdx:
					case StateAuxKind::MtpDsaIdx: break; /* this fake models no DSA indexer state */
					}
					if (!vec || !op.host_ptr || op.dev_byte_offset + op.bytes > vec->size())
						return -EINVAL;
					if (batch.is_read)
						std::memcpy(op.host_ptr, vec->data() + op.dev_byte_offset, op.bytes);
					else
						std::memcpy(vec->data() + op.dev_byte_offset, op.host_ptr, op.bytes);
				} else if (op.kind == StateTransferKind::QsaRepool) {
					qsa_repool_calls++;
					last_qsa_pool_start = op.pool_start;
					last_qsa_pool_end   = op.pool_end;
				}
			}
			return 0;
		}

		void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
					 std::vector<int32_t> &out) const override
		{
			if (slot_id < ple_hist.size() && seq_len <= ple_hist[slot_id].size())
				out.assign(ple_hist[slot_id].begin(), ple_hist[slot_id].begin() + seq_len);
		}

		void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
					 const std::vector<int32_t> &tokens) override
		{
			if (slot_id >= ple_hist.size())
				return;
			size_t n = std::min<size_t>(copy_seq, tokens.size());
			std::memcpy(ple_hist[slot_id].data(), tokens.data(), n * sizeof(int32_t));
		}
	};

	BackendStateCoordinator coord;
	FakeDeviceStateAdapter  fake;

	BackendStateGeometry geom{};
	geom.magic            = kSnapMagicCpu;
	geom.layer_start      = 0u;
	geom.layer_end        = 2u;
	geom.n_kv_heads       = 2u;
	geom.head_dim         = 32u;
	geom.indexer_head_dim = 8u;
	geom.has_mtp          = true;
	geom.has_ple          = true;
	geom.require_4b_align = true;
	geom.layers = {
		StateLayerDesc{LayerKind::FullAttention, true, 4u, 0u, 0u, 32u},
		StateLayerDesc{LayerKind::LinearAttention, false, 0u, 64u, 32u, 32u},
	};
	coord.configure(geom);

	CHECK(coord.alloc_state_paged({0u, 2u, 0u, KvCacheType::Q8_0, KvCacheType::Q4_0}, fake) == -EINVAL,
	      "coord rejects max_seq_len==0");
	CHECK(coord.alloc_state_paged({36u, 2u, 0u, static_cast<KvCacheType>(99u), KvCacheType::F16}, fake) == -EINVAL,
	      "coord rejects invalid KvCacheType enum");
	CHECK(coord.alloc_state_paged({36u, 2u, 0u, KvCacheType::Q8_0, KvCacheType::Q4_0}, fake) == 0 &&
	      coord.kv_pool_stats().total_blocks == 6u,
	      "coord allocates exact 2*ceil(36/16)=6 blocks for Q8_0/Q4_0");
	fake.fail_alloc_rc = -EINVAL;
	CHECK(coord.alloc_state_paged({36u, 2u, 0u, KvCacheType::F16, KvCacheType::F16}, fake) == -EINVAL &&
	      coord.is_allocated() && coord.kv_pool_stats().total_blocks == 6u,
	      "coord preserves prior allocation on adapter -EINVAL");
	fake.fail_alloc_rc = -ENOMEM;
	CHECK(coord.alloc_state_paged({36u, 2u, 0u, KvCacheType::F16, KvCacheType::F16}, fake) == -ENOMEM &&
	      !coord.is_allocated(),
	      "coord clears allocation on adapter -ENOMEM");
	fake.fail_alloc_rc = 0;

	CHECK(coord.alloc_state_paged({64u, 2u, 64u, KvCacheType::Q8_0, KvCacheType::Q4_0}, fake) == 0 &&
	      coord.kv_pool_stats().total_blocks == 4u,
	      "coord allocates tight 4-block Q8_0/Q4_0 pool");

	std::vector<int32_t> toks(32u);
	for (uint32_t t = 0u; t < 32u; t++)
		toks[t] = 100 + static_cast<int32_t>(t);
	CHECK(coord.ensure_writable_slot_blocks(0u, 0u, 32u) == 0, "reserve 2 blocks on slot 0");
	for (uint32_t b = 0u; b < 2u; b++) {
		uint32_t phys = coord.kv_pool().lookup_block(0u, b);
		for (uint32_t kvh = 0u; kvh < 2u; kvh++) {
			for (uint32_t off = 0u; off < kKvBlockSize; off++) {
				uint8_t tag = static_cast<uint8_t>(17u + b * 40u + kvh * 16u + off);
				std::memset(fake.k_pool.data() + kv_pool_row_offset(phys, kvh, off, 2u, coord.k_row_bytes()),
					    tag, coord.k_row_bytes());
				std::memset(fake.v_pool.data() + kv_pool_row_offset(phys, kvh, off, 2u, coord.v_row_bytes()),
					    static_cast<uint8_t>(tag ^ 0x5Au), coord.v_row_bytes());
			}
		}
	}
	std::memset(fake.qsa_idx[0].data(), 0x31, 32u * 8u * sizeof(float));
	std::memset(fake.conv_st[0].data(), 0x42, 64u);
	std::memset(fake.delta_s[0].data(), 0x53, 128u);
	std::memset(fake.ple_l0[0].data(), 0x64, 32u);
	std::memset(fake.ple_l1[0].data(), 0x75, 32u);
	std::memset(fake.mtp_k.data(), 0x86, 16u * 2u * 32u * sizeof(uint16_t));
	std::memset(fake.mtp_v.data(), 0x97, 16u * 2u * 32u * sizeof(uint16_t));
	for (uint32_t t = 0u; t < 32u; t++)
		fake.ple_hist[0][t] = toks[t];

	CHECK(coord.commit_full_kv_blocks(0u, toks.data(), 0u, 32u) == 0, "commit 2 full blocks");
	CHECK(coord.ensure_writable_slot_blocks(0u, 0u, 4u) == -EINVAL,
	      "coord blocks overwrite of sealed CoW block");

	fake.transfer_calls = 0u;
	StateSnapshot snap;
	CHECK(coord.capture_state_snapshot_slot(0u, 32u, 16u, snap, fake) == 0 &&
	      fake.transfer_calls == 1u &&
	      snap.ple_tail_tokens.size() == 32u,
	      "capture_state_snapshot_slot executes in 1 atomic transfer_batch");

	fake.fail_transfer_rc = -EIO;
	StateSnapshot bad_snap;
	CHECK(coord.capture_state_snapshot_slot(0u, 32u, 16u, bad_snap, fake) == -EIO &&
	      bad_snap.payload.empty(),
	      "capture failure clears snapshot payload");
	fake.fail_transfer_rc = 0;

	uint32_t matched = 0u;
	CHECK(coord.match_and_pin_prefix_blocks(1u, toks.data(), 32u, matched) == 0 && matched == 32u,
	      "slot 1 pins 32 shared CoW tokens");
	const uint32_t shared_blk1_phys = coord.kv_pool().lookup_block(0u, 1u);
	fake.transfer_calls   = 0u;
	fake.qsa_repool_calls = 0u;
	CHECK(coord.restore_state_snapshot_slot(1u, snap, 32u, /*skip_kv_blocks=*/1u, fake) == 0 &&
	      fake.transfer_calls == 1u &&
	      fake.qsa_repool_calls == 1u &&
	      fake.last_qsa_pool_start == 0u && fake.last_qsa_pool_end == 8u,
	      "restore with skip_kv_blocks=1 succeeds in 1 batch and repools QSA [0..8)");
	CHECK(coord.kv_pool().lookup_block(1u, 1u) != shared_blk1_phys,
	      "restore with 0 < skip_kv_blocks < cur_blks allocated fresh private block 1");
	CHECK(fake.conv_st[1][0] == 0x42 && fake.delta_s[1][0] == 0x53 &&
	      fake.ple_l0[1][0] == 0x64 && fake.ple_l1[1][0] == 0x75 &&
	      fake.ple_hist[1][31] == toks[31],
	      "restore populated all aux buffers and PLE history on slot 1");

	/* Exhaust the remaining 1 free block on slot 0 (block 2) so slot 0 holds 3 blocks
	 * and slot 1 holds [shared blk 0, private blk 1] (only 1 exclusive reclaimable block).
	 * Restoring 32-token snapshot (2 blocks) onto slot 1 with skip_kv_blocks=0 must return -ENOSPC
	 * with zero mutation to slot 1's non-KV state. */
	CHECK(coord.ensure_writable_slot_blocks(0u, 32u, 16u) == 0 &&
	      coord.kv_pool_stats().free_blocks == 0u,
	      "pool exhausted (0 free blocks)");
	fake.conv_st[1][0] = 0xAA;
	const uint32_t pre_reset_calls = fake.reset_slot_calls;
	CHECK(coord.restore_state_snapshot_slot(1u, snap, 32u, 0u, fake) == -ENOSPC &&
	      fake.reset_slot_calls == pre_reset_calls &&
	      fake.conv_st[1][0] == 0xAA,
	      "restore -ENOSPC leaves slot 1 non-KV state untouched");

	std::printf("[PASS] test_backend_state_coordinator_with_fake_adapter (0 GPUs, 1-batch atomic transfer + fault injection)\n");
}

/* -------------------------------------------------------------------------- */
/* MetalBackend GPU paged KV, quantization, Split-K, CoW & QSA tests          */
/* -------------------------------------------------------------------------- */

void test_metal_paged_quant_parity(macrdna_metal_ctx_t *mctx)
{
	/* 1. head_dim = 64: Metal vs CPU across F16, Q8_0, Q4_0, and mixed (K, V) */
	ScopedTempFile tmp64(write_tiny_model(ArchKind::Qwen3, 420u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp64.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> prompt0(26u), prompt1(19u);
	for (uint32_t i = 0u; i < prompt0.size(); i++)
		prompt0[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));
	for (uint32_t i = 0u; i < prompt1.size(); i++)
		prompt1[i] = static_cast<int32_t>(7u + (i * 9u) % (cfg.vocab_size - 8u));

	const std::pair<KvCacheType, KvCacheType> configs[5] = {
		{KvCacheType::F16,  KvCacheType::F16},
		{KvCacheType::Q8_0, KvCacheType::Q8_0},
		{KvCacheType::Q4_0, KvCacheType::Q4_0},
		{KvCacheType::Q8_0, KvCacheType::F16},
		{KvCacheType::F16,  KvCacheType::Q4_0},
	};

	float worst_f16 = 0.0f;
	float worst_q   = 0.0f;
	for (const auto &[tk, tv] : configs) {
		auto cpu = create_cpu_backend();
		auto mtl = create_metal_backend(mctx);
		CHECK(cpu && mtl, "create cpu & metal backends");
		CHECK(cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load qwen3 hd=64");
		KvPoolConfig pcfg{64u, 2u, 0u, tk, tv};
		CHECK(cpu->alloc_state_paged(pcfg) == 0 && mtl->alloc_state_paged(pcfg) == 0,
		      "alloc paged cpu & metal");

		/* Prefill slot 0 and slot 1 independently */
		CHECK(cpu->embed_tokens(prompt0.data(), static_cast<uint32_t>(prompt0.size())) == 0 &&
		      cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(prompt0.size())) == 0 &&
		      mtl->embed_tokens(prompt0.data(), static_cast<uint32_t>(prompt0.size())) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(prompt0.size())) == 0,
		      "slot 0 prefill");
		CHECK(cpu->embed_tokens(prompt1.data(), static_cast<uint32_t>(prompt1.size())) == 0 &&
		      cpu->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, static_cast<uint32_t>(prompt1.size())) == 0 &&
		      mtl->embed_tokens(prompt1.data(), static_cast<uint32_t>(prompt1.size())) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, static_cast<uint32_t>(prompt1.size())) == 0,
		      "slot 1 prefill");

		/* Batched decode 3 steps across slot 0 & slot 1 */
		uint32_t pos0 = static_cast<uint32_t>(prompt0.size());
		uint32_t pos1 = static_cast<uint32_t>(prompt1.size());
		int32_t tok0 = 11, tok1 = 23;
		std::vector<float> lg_c(2u * cfg.vocab_size), lg_m(2u * cfg.vocab_size);
		for (uint32_t step = 0u; step < 3u; step++) {
			const int32_t btoks[2]    = {tok0, tok1};
			const BatchItem bitems[2] = {{0u, pos0}, {1u, pos1}};
			CHECK(cpu->embed_tokens(btoks, 2u) == 0 &&
			      cpu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
			      cpu->final_norm_and_lm_head(2u, false, lg_c.data()) == 0,
			      "cpu batched decode");
			CHECK(mtl->embed_tokens(btoks, 2u) == 0 &&
			      mtl->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
			      mtl->final_norm_and_lm_head(2u, false, lg_m.data()) == 0,
			      "metal batched decode");

			const float diff = max_abs_diff(lg_c, lg_m);
			const float tol  = (tk == KvCacheType::F16 && tv == KvCacheType::F16) ? 1e-3f : 5e-3f;
			CHECK(diff < tol, "metal vs cpu paged quant logits parity");
			if (tk == KvCacheType::F16 && tv == KvCacheType::F16)
				worst_f16 = std::max(worst_f16, diff);
			else
				worst_q = std::max(worst_q, diff);

			std::vector<float> c0(lg_c.begin(), lg_c.begin() + cfg.vocab_size);
			std::vector<float> m0(lg_m.begin(), lg_m.begin() + cfg.vocab_size);
			std::vector<float> c1(lg_c.begin() + cfg.vocab_size, lg_c.end());
			std::vector<float> m1(lg_m.begin() + cfg.vocab_size, lg_m.end());
			CHECK(argmax_vec(c0) == argmax_vec(m0) && argmax_vec(c1) == argmax_vec(m1),
			      "metal vs cpu 100% greedy argmax match");
			tok0 = argmax_vec(c0);
			tok1 = argmax_vec(c1);
			pos0++;
			pos1++;
		}
		const auto st = mtl->kv_pool_stats();
		CHECK(st.kv_type_k == tk && st.kv_type_v == tv && st.used_blocks == 4u,
		      "metal kv_pool_stats types & block count");
	}

	/* 2. head_dim = 48 (non-multiple of 32): rejects Q8_0/Q4_0, runs F16 element-per-thread fallback */
	ScopedTempFile tmp48(write_tiny_model(ArchKind::Qwen3, 480u, 48u));
	GgufFile gguf48;
	CHECK(gguf48.open(tmp48.path(), &err) == 0, err.c_str());
	ModelConfig cfg48;
	CHECK(gguf48.parse_model_config(cfg48, &err) == 0, err.c_str());

	auto cpu48 = create_cpu_backend();
	auto mtl48 = create_metal_backend(mctx);
	CHECK(cpu48 && mtl48, "create hd=48 backends");
	CHECK(cpu48->load_model(gguf48, cfg48, 0u, cfg48.n_layers, true, true) == 0 &&
	      mtl48->load_model(gguf48, cfg48, 0u, cfg48.n_layers, true, true) == 0,
	      "load hd=48");
	CHECK(mtl48->alloc_state_paged({64u, 2u, 0u, KvCacheType::Q8_0, KvCacheType::F16}) == -EINVAL &&
	      mtl48->alloc_state_paged({64u, 2u, 0u, KvCacheType::F16, KvCacheType::Q8_0}) == -EINVAL &&
	      mtl48->alloc_state_paged({64u, 2u, 0u, KvCacheType::Q4_0, KvCacheType::F16}) == -EINVAL &&
	      mtl48->alloc_state_paged({64u, 2u, 0u, KvCacheType::F16, KvCacheType::Q4_0}) == -EINVAL,
	      "metal hd=48 rejects Q8_0/Q4_0");
	CHECK(cpu48->alloc_state_paged({64u, 2u, 0u, KvCacheType::F16, KvCacheType::F16}) == 0 &&
	      mtl48->alloc_state_paged({64u, 2u, 0u, KvCacheType::F16, KvCacheType::F16}) == 0,
	      "metal hd=48 accepts F16");

	std::vector<float> lg_c48(cfg48.vocab_size), lg_m48(cfg48.vocab_size);
	CHECK(cpu48->embed_tokens(prompt0.data(), 20u) == 0 &&
	      cpu48->run_layer_range_slot(0u, cfg48.n_layers, 0u, 0u, 20u) == 0 &&
	      cpu48->final_norm_and_lm_head(20u, true, lg_c48.data()) == 0, "cpu hd=48 forward");
	CHECK(mtl48->embed_tokens(prompt0.data(), 20u) == 0 &&
	      mtl48->run_layer_range_slot(0u, cfg48.n_layers, 0u, 0u, 20u) == 0 &&
	      mtl48->final_norm_and_lm_head(20u, true, lg_m48.data()) == 0, "metal hd=48 forward");
	const float err48 = max_abs_diff(lg_c48, lg_m48);
	CHECK(err48 < 1e-3f && argmax_vec(lg_c48) == argmax_vec(lg_m48),
	      "metal hd=48 F16 fallback matches CPU");

	/* 3. head_dim = 320 (> 256): exercises multi-iteration i += 128 / i += 32 loops & dynamic tg_o */
	ScopedTempFile tmp320(write_tiny_model(ArchKind::Qwen3, 3201u, 320u, 16u, 4u, 128u, 2u, 1u));
	GgufFile gguf320;
	CHECK(gguf320.open(tmp320.path(), &err) == 0, err.c_str());
	ModelConfig cfg320;
	CHECK(gguf320.parse_model_config(cfg320, &err) == 0, err.c_str());

	float worst_320 = 0.0f;
	const KvCacheType types320[3] = {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0};
	for (KvCacheType kt : types320) {
		auto cpu320 = create_cpu_backend();
		auto mtl320 = create_metal_backend(mctx);
		CHECK(cpu320 && mtl320, "create hd=320 backends");
		CHECK(cpu320->load_model(gguf320, cfg320, 0u, cfg320.n_layers, true, true) == 0 &&
		      mtl320->load_model(gguf320, cfg320, 0u, cfg320.n_layers, true, true) == 0 &&
		      cpu320->alloc_state_paged({64u, 2u, 0u, kt, kt}) == 0 &&
		      mtl320->alloc_state_paged({64u, 2u, 0u, kt, kt}) == 0,
		      "init hd=320 backends");
		CHECK(cpu320->embed_tokens(prompt0.data(), 24u) == 0 &&
		      cpu320->run_layer_range_slot(0u, cfg320.n_layers, 0u, 0u, 24u) == 0 &&
		      mtl320->embed_tokens(prompt0.data(), 24u) == 0 &&
		      mtl320->run_layer_range_slot(0u, cfg320.n_layers, 0u, 0u, 24u) == 0,
		      "hd=320 prefill 24");
		const int32_t tok = 13;
		std::vector<float> lg_c320(cfg320.vocab_size), lg_m320(cfg320.vocab_size);
		CHECK(cpu320->embed_tokens(&tok, 1u) == 0 &&
		      cpu320->run_layer_range_slot(0u, cfg320.n_layers, 0u, 24u, 1u) == 0 &&
		      cpu320->final_norm_and_lm_head(1u, true, lg_c320.data()) == 0, "cpu hd=320 decode");
		CHECK(mtl320->embed_tokens(&tok, 1u) == 0 &&
		      mtl320->run_layer_range_slot(0u, cfg320.n_layers, 0u, 24u, 1u) == 0 &&
		      mtl320->final_norm_and_lm_head(1u, true, lg_m320.data()) == 0, "metal hd=320 decode");
		const float e320 = max_abs_diff(lg_c320, lg_m320);
		const float tol320 = (kt == KvCacheType::F16) ? 1e-3f : 5e-3f;
		CHECK(e320 < tol320 && argmax_vec(lg_c320) == argmax_vec(lg_m320),
		      "metal hd=320 (>256) paged parity matches CPU");
		worst_320 = std::max(worst_320, e320);
	}

	std::printf("[PASS] test_metal_paged_quant_parity (f16=%.3e quant=%.3e hd48=%.3e hd320=%.3e)\n",
		    worst_f16, worst_q, err48, worst_320);
}

void test_metal_splitk_exactness(macrdna_metal_ctx_t *mctx)
{
	/* Test both ungated FullAttention (qwen3) and gated FullAttention (qwen35)
	 * at seq_len = 640 (>= kSplitKMinSeq = 512, triggers 2-pass Split-K FlashDecoding!) */
	const ArchKind archs[2] = {ArchKind::Qwen3, ArchKind::Qwen35};
	const KvCacheType types[3] = {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0};

	float worst_single = 0.0f;
	float worst_batch  = 0.0f;
	float worst_sk_sp  = 0.0f;

	for (uint32_t ai = 0u; ai < 2u; ai++) {
		const ArchKind arch = archs[ai];
		ScopedTempFile tmp(write_tiny_model(arch, 640u + ai * 37u, 64u, 16u, 4u, /*context_len=*/768u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		std::vector<int32_t> long_prompt(640u);
		for (uint32_t i = 0u; i < 640u; i++)
			long_prompt[i] = static_cast<int32_t>(2u + (i * 13u + 5u) % (cfg.vocab_size - 3u));
		/* 10 tokens -> pos=10, seq_len=11 -> total_blks=1 so split=1 genuinely enters b0 >= total_blks! */
		std::vector<int32_t> short_prompt(10u);
		for (uint32_t i = 0u; i < 10u; i++)
			short_prompt[i] = static_cast<int32_t>(4u + (i * 7u) % (cfg.vocab_size - 5u));

		for (KvCacheType kt : types) {
			auto cpu = create_cpu_backend();
			auto mtl = create_metal_backend(mctx);
			CHECK(cpu && mtl, "create splitk backends");
			CHECK(cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
			      "load splitk model");
			KvPoolConfig pcfg{768u, 2u, 0u, kt, kt};
			CHECK(cpu->alloc_state_paged(pcfg) == 0 && mtl->alloc_state_paged(pcfg) == 0,
			      "alloc splitk paged");

			/* Chunked prefill 640 tokens on slot 0 (chunks of 128) */
			for (uint32_t off = 0u; off < 640u; off += 128u) {
				CHECK(cpu->embed_tokens(long_prompt.data() + off, 128u) == 0 &&
				      cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, off, 128u) == 0,
				      "cpu prefill chunk");
				CHECK(mtl->embed_tokens(long_prompt.data() + off, 128u) == 0 &&
				      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, off, 128u) == 0,
				      "metal prefill chunk");
			}
			/* Pre-dirty splitk_o_buf_ for item t=1 via a 2-slot long Split-K step before resetting slot 1
			 * to 10 tokens so stale data in empty split 1 would immediately surface if unguarded. */
			{
				StateSnapshot snap640;
				CHECK(mtl->capture_state_snapshot_slot(0u, 640u, 0u, snap640) == 0 &&
				      mtl->restore_state_snapshot_slot(1u, snap640, 640u, 0u) == 0,
				      "mirror slot 0 -> slot 1 to pre-dirty splitk_o_buf_[t=1]");
				const int32_t dt[2] = {5, 6};
				const BatchItem dirty_items[2] = {{0u, 640u}, {1u, 640u}};
				CHECK(mtl->embed_tokens(dt, 2u) == 0 &&
				      mtl->run_layer_range_batched(0u, cfg.n_layers, dirty_items, 2u) == 0,
				      "pre-dirty splitk_o_buf_ across both batch items");
				/* Restore slot 0 back to exact seq_len=640 and reset slot 1 for 10-token prompt */
				CHECK(mtl->restore_state_snapshot_slot(0u, snap640, 640u, 0u) == 0,
				      "restore slot 0 to seq_len=640");
				mtl->reset_slot(1u);
			}

			/* Short prompt (10 tokens -> total_blks=1) on slot 1 to genuinely exercise b0 >= total_blks */
			CHECK(cpu->embed_tokens(short_prompt.data(), 10u) == 0 &&
			      cpu->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 10u) == 0 &&
			      mtl->embed_tokens(short_prompt.data(), 10u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 10u) == 0,
			      "short slot 1 prefill (10 tokens, 1 block)");

			/* Single-slot decode at pos = 640 (triggers Split-K!) */
			const int32_t tok0 = 15;
			std::vector<float> lg_c(cfg.vocab_size), lg_m(cfg.vocab_size);
			CHECK(cpu->embed_tokens(&tok0, 1u) == 0 &&
			      cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 640u, 1u) == 0 &&
			      cpu->final_norm_and_lm_head(1u, true, lg_c.data()) == 0,
			      "cpu splitk single decode");
			CHECK(mtl->embed_tokens(&tok0, 1u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 640u, 1u) == 0 &&
			      mtl->final_norm_and_lm_head(1u, true, lg_m.data()) == 0,
			      "metal splitk single decode");

			const float d_single = max_abs_diff(lg_c, lg_m);
			const float tol = (kt == KvCacheType::F16) ? 1e-3f : 2e-3f;
			CHECK(d_single < tol && argmax_vec(lg_c) == argmax_vec(lg_m),
			      "metal Split-K single decode matches CPU oracle");
			worst_single = std::max(worst_single, d_single);

			/* Batched decode with slot 0 (pos=641, n_splits=2) & slot 1 (pos=10, total_blks=1 -> empty split 1!) */
			const int32_t btoks[2]    = {argmax_vec(lg_c), 19};
			const BatchItem bitems[2] = {{0u, 641u}, {1u, 10u}};
			std::vector<float> blg_c(2u * cfg.vocab_size), blg_m(2u * cfg.vocab_size);
			CHECK(cpu->embed_tokens(btoks, 2u) == 0 &&
			      cpu->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
			      cpu->final_norm_and_lm_head(2u, false, blg_c.data()) == 0,
			      "cpu splitk batched decode");
			CHECK(mtl->embed_tokens(btoks, 2u) == 0 &&
			      mtl->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
			      mtl->final_norm_and_lm_head(2u, false, blg_m.data()) == 0,
			      "metal splitk batched decode");

			const float d_batch = max_abs_diff(blg_c, blg_m);
			CHECK(d_batch < tol, "metal Split-K mixed-length batched decode matches CPU");
			worst_batch = std::max(worst_batch, d_batch);

			std::vector<float> c0(blg_c.begin(), blg_c.begin() + cfg.vocab_size);
			std::vector<float> m0(blg_m.begin(), blg_m.begin() + cfg.vocab_size);
			std::vector<float> c1(blg_c.begin() + cfg.vocab_size, blg_c.end());
			std::vector<float> m1(blg_m.begin() + cfg.vocab_size, blg_m.end());
			CHECK(argmax_vec(c0) == argmax_vec(m0) && argmax_vec(c1) == argmax_vec(m1),
			      "metal Split-K batched argmax parity (long + short empty-split slots)");
		}
	}

	/* Direct Metal Split-K (n_splits >= 2) vs Metal single-pass (n_splits == 1) exactness (< 1e-5)
	 * on identical GPU-quantized seq_len=640 KV caches (NH=16, NKV=4, HD=32: B=1 -> wg=16 < 160 -> Split-K;
	 * B=10 -> wg=160 >= 160 -> single-pass!). Tests both ungated (Qwen3) and gated (Qwen35). */
	for (uint32_t ai = 0u; ai < 2u; ai++) {
		const ArchKind arch = archs[ai];
		ScopedTempFile tmp(write_tiny_model(arch, 1640u + ai * 29u, /*head_dim=*/32u,
						    16u, 4u, /*context_len=*/768u,
						    /*n_heads=*/16u, /*n_kv_heads=*/4u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		std::vector<int32_t> prompt640(640u);
		for (uint32_t i = 0u; i < 640u; i++)
			prompt640[i] = static_cast<int32_t>(2u + (i * 11u + 3u) % (cfg.vocab_size - 3u));

		for (KvCacheType kt : types) {
			auto mtl_sk = create_metal_backend(mctx);
			auto mtl_sp = create_metal_backend(mctx);
			CHECK(mtl_sk && mtl_sp, "create Split-K vs single-pass Metal backends");
			CHECK(mtl_sk->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_sp->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_sk->alloc_state_paged({768u, 2u, 1024u, kt, kt}) == 0 &&
			      mtl_sp->alloc_state_paged({768u, 10u, 1024u, kt, kt}) == 0,
			      "init Split-K vs single-pass Metal backends");

			for (uint32_t off = 0u; off < 640u; off += 128u) {
				CHECK(mtl_sk->embed_tokens(prompt640.data() + off, 128u) == 0 &&
				      mtl_sk->run_layer_range_slot(0u, cfg.n_layers, 0u, off, 128u) == 0,
				      "prefill 640 on mtl_sk");
			}
			/* Copy bit-identical GPU KV + recurrent state to mtl_sp slot 0 */
			StateSnapshot snap640;
			CHECK(mtl_sk->capture_state_snapshot_slot(0u, 640u, 0u, snap640) == 0 &&
			      mtl_sp->restore_state_snapshot_slot(0u, snap640, 640u, 0u) == 0,
			      "mirror GPU state to single-pass backend");

			const int32_t dec_tok = 17;
			std::vector<float> lg_sk(cfg.vocab_size);
			CHECK(mtl_sk->embed_tokens(&dec_tok, 1u) == 0 &&
			      mtl_sk->run_layer_range_slot(0u, cfg.n_layers, 0u, 640u, 1u) == 0 &&
			      mtl_sk->final_norm_and_lm_head(1u, true, lg_sk.data()) == 0,
			      "Metal Split-K (B=1, wg=16, n_splits=2) decode at pos=640");

			int32_t btoks10[10];
			BatchItem bitems10[10];
			btoks10[0]  = dec_tok;
			bitems10[0] = {0u, 640u};
			for (uint32_t s = 1u; s < 10u; s++) {
				btoks10[s]  = static_cast<int32_t>(3u + s);
				bitems10[s] = {s, 0u};
			}
			std::vector<float> lg_sp_all(10u * cfg.vocab_size);
			CHECK(mtl_sp->embed_tokens(btoks10, 10u) == 0 &&
			      mtl_sp->run_layer_range_batched(0u, cfg.n_layers, bitems10, 10u) == 0 &&
			      mtl_sp->final_norm_and_lm_head(10u, false, lg_sp_all.data()) == 0,
			      "Metal single-pass (B=10, wg=160, n_splits=1) decode at pos=640");

			std::vector<float> lg_sp(lg_sp_all.begin(), lg_sp_all.begin() + cfg.vocab_size);
			const float sk_sp_diff = max_abs_diff(lg_sk, lg_sp);
			CHECK(sk_sp_diff < 1e-5f,
			      "Metal Split-K vs Metal single-pass max abs diff < 1e-5 at seq_len=640");
			worst_sk_sp = std::max(worst_sk_sp, sk_sp_diff);
		}
	}

	std::printf("[PASS] test_metal_splitk_exactness (seq=640, qwen3+qwen35, F16/Q8_0/Q4_0: single=%.3e batch=%.3e sk_vs_sp=%.3e)\n",
		    worst_single, worst_batch, worst_sk_sp);
}

void test_metal_cow_and_snapshot_skip_kv_blocks(macrdna_metal_ctx_t *mctx)
{
	/* 1. CoW prefix sharing across slots 0 & 1 on Metal (F16, Q8_0, Q4_0) -> bit-exact logits */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 1234u, 64u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		std::vector<int32_t> prompt(35u);
		for (uint32_t i = 0u; i < 35u; i++)
			prompt[i] = static_cast<int32_t>(2u + (i * 7u) % (cfg.vocab_size - 3u));
		const int32_t next_tok = 9;

		const KvCacheType types[3] = {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0};
		for (KvCacheType kt : types) {
			auto mtl = create_metal_backend(mctx);
			CHECK(mtl && mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl->alloc_state_paged({64u, 3u, 128u, kt, kt}) == 0, "init metal CoW");

			CHECK(mtl->embed_tokens(prompt.data(), 35u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 35u) == 0 &&
			      mtl->commit_full_kv_blocks(0u, prompt.data(), 0u, 35u) == 0,
			      "metal slot 0 prefill & commit");

			uint32_t matched = 0u;
			CHECK(mtl->match_and_pin_prefix_blocks(1u, prompt.data(), 34u, matched) == 0 &&
			      matched == 32u, "metal slot 1 pinned 32 prefix tokens");
			CHECK(mtl->embed_tokens(prompt.data() + 32u, 3u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 32u, 3u) == 0,
			      "metal slot 1 trailing 3 tokens");

			const auto st = mtl->kv_pool_stats();
			CHECK(st.used_blocks == 4u && st.shared_block_hits == 2u,
			      "metal CoW shares 2 prefix blocks");

			const int32_t btoks[2] = {next_tok, next_tok};
			const BatchItem bitems[2] = {{0u, 35u}, {1u, 35u}};
			std::vector<float> lg_both(2u * cfg.vocab_size);
			CHECK(mtl->embed_tokens(btoks, 2u) == 0 &&
			      mtl->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
			      mtl->final_norm_and_lm_head(2u, false, lg_both.data()) == 0,
			      "metal CoW batched decode");

			std::vector<float> lg0(lg_both.begin(), lg_both.begin() + cfg.vocab_size);
			std::vector<float> lg1(lg_both.begin() + cfg.vocab_size, lg_both.end());
			CHECK(max_abs_diff(lg0, lg1) == 0.0f,
			      "metal CoW slot 1 logits bit-exact vs slot 0");
		}
	}

	/* 2. Hybrid qwen35 StateSnapshot v2 + skip_kv_blocks = 2 on Metal */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 3210u, 64u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		std::vector<int32_t> prompt(37u);
		for (uint32_t i = 0u; i < 37u; i++)
			prompt[i] = static_cast<int32_t>(4u + (i * 11u) % (cfg.vocab_size - 5u));
		const int32_t next_tok = 17;

		const KvCacheType types[3] = {KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0};
		for (KvCacheType kt : types) {
			auto mtl = create_metal_backend(mctx);
			CHECK(mtl && mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl->alloc_state_paged({64u, 4u, 192u, kt, kt}) == 0, "init metal qwen35");

			CHECK(mtl->embed_tokens(prompt.data(), 37u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 37u) == 0 &&
			      mtl->commit_full_kv_blocks(0u, prompt.data(), 0u, 37u) == 0,
			      "metal qwen35 prefill & commit");

			StateSnapshot snap;
			CHECK(mtl->capture_state_snapshot_slot(0u, 37u, 0u, snap) == 0, "metal capture snap");
			StateSnapshotHeader hdr{};
			CHECK(snap.payload.size() >= sizeof(hdr), "metal snap header size");
			std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
			CHECK(hdr.magic == kSnapMagicMetal && hdr.version == 2u &&
			      hdr.kv_type_k == static_cast<uint32_t>(kt) &&
			      hdr.kv_type_v == static_cast<uint32_t>(kt), "metal v2 header");

			if (kt == KvCacheType::Q8_0) {
				auto mtl_f16 = create_metal_backend(mctx);
				CHECK(mtl_f16 &&
				      mtl_f16->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
				      mtl_f16->alloc_state_paged({64u, 2u, 128u, KvCacheType::F16, KvCacheType::F16}) == 0,
				      "init metal F16 mismatch");
				CHECK(mtl_f16->restore_state_snapshot_slot(0u, snap, 37u, 0u) == -EINVAL,
				      "metal Q8_0 snapshot rejected by F16 backend");
			}

			CHECK(mtl->restore_state_snapshot_slot(1u, snap, 37u, 0u) == 0, "metal slot 1 full restore");

			uint32_t pinned = 0u;
			CHECK(mtl->match_and_pin_prefix_blocks(2u, prompt.data(), 32u, pinned) == 0 &&
			      pinned == 32u, "metal slot 2 pin 2 blocks");
			CHECK(mtl->restore_state_snapshot_slot(2u, snap, 37u, 3u) == -EINVAL,
			      "metal skip_kv_blocks > pinned rejected");
			CHECK(mtl->restore_state_snapshot_slot(2u, snap, 37u, 2u) == 0,
			      "metal slot 2 partial restore skip_kv_blocks=2");

			const auto st = mtl->kv_pool_stats();
			CHECK(st.used_blocks == 7u && st.shared_block_hits == 2u,
			      "metal skip_kv_blocks=2 kept 2 blocks shared");

			std::vector<float> lg1(cfg.vocab_size), lg2(cfg.vocab_size);
			CHECK(mtl->embed_tokens(&next_tok, 1u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 37u, 1u) == 0 &&
			      mtl->final_norm_and_lm_head(1u, true, lg1.data()) == 0, "metal slot 1 decode");
			CHECK(mtl->embed_tokens(&next_tok, 1u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 2u, 37u, 1u) == 0 &&
			      mtl->final_norm_and_lm_head(1u, true, lg2.data()) == 0, "metal slot 2 decode");
			CHECK(max_abs_diff(lg1, lg2) == 0.0f,
			      "metal qwen35 skip_kv_blocks=2 matches full restore bit-for-bit");
		}
	}

	/* 3. Concurrent commit_full_kv_blocks dedup + dirty block-table sync + truncate_slot_kv_blocks on Metal */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 4321u, 64u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		std::vector<int32_t> prompt(35u);
		for (uint32_t i = 0u; i < 35u; i++)
			prompt[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));
		std::vector<int32_t> alt_suffix(8u);
		for (uint32_t i = 0u; i < 8u; i++)
			alt_suffix[i] = static_cast<int32_t>(12u + (i * 7u) % (cfg.vocab_size - 13u));

		auto mtl = create_metal_backend(mctx);
		CHECK(mtl && mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl->alloc_state_paged({64u, 3u, 192u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "init metal dedup/truncate");

		/* Both slots prefill independently without prior prefix matching */
		CHECK(mtl->embed_tokens(prompt.data(), 35u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 35u) == 0 &&
		      mtl->embed_tokens(prompt.data(), 35u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 35u) == 0,
		      "metal independent prefill slot 0 & slot 1");
		CHECK(mtl->kv_pool_stats().used_blocks == 6u, "6 blocks used before dedup");

		/* Slot 0 commits -> seals [0..2); slot 1 commits -> deduplicates [0..2) and marks dirty! */
		CHECK(mtl->commit_full_kv_blocks(0u, prompt.data(), 0u, 35u) == 0 &&
		      mtl->commit_full_kv_blocks(1u, prompt.data(), 0u, 35u) == 0,
		      "metal concurrent commit dedup");
		const auto st_dedup = mtl->kv_pool_stats();
		CHECK(st_dedup.used_blocks == 4u && st_dedup.free_blocks == st_dedup.total_blocks - 4u,
		      "metal concurrent commit deduplicated 2 blocks (6 -> 4 used)");
		CHECK(mtl->count_matching_prefix_blocks(prompt.data(), 35u) == 2u,
		      "metal count_matching_prefix_blocks reports 2 blocks");

		/* Batched decode triggers dirty block-table upload to GPU; logits must match bit-for-bit */
		const int32_t btoks[2] = {9, 9};
		const BatchItem bitems[2] = {{0u, 35u}, {1u, 35u}};
		std::vector<float> lg_both(2u * cfg.vocab_size);
		CHECK(mtl->embed_tokens(btoks, 2u) == 0 &&
		      mtl->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
		      mtl->final_norm_and_lm_head(2u, false, lg_both.data()) == 0,
		      "metal post-dedup dirty-sync batched decode");
		std::vector<float> lg0(lg_both.begin(), lg_both.begin() + cfg.vocab_size);
		std::vector<float> lg1(lg_both.begin() + cfg.vocab_size, lg_both.end());
		CHECK(max_abs_diff(lg0, lg1) == 0.0f,
		      "metal concurrent dedup + dirty block-table sync bit-exact");

		/* truncate_slot_kv_blocks(1, 1) releases blocks [1..3) on slot 1, then re-allocate & decode */
		mtl->truncate_slot_kv_blocks(1u, 1u);
		CHECK(mtl->kv_pool_stats().used_blocks == 3u,
		      "metal truncate_slot_kv_blocks released slot 1 private block");
		CHECK(mtl->embed_tokens(alt_suffix.data(), 8u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 16u, 8u) == 0,
		      "metal slot 1 re-allocate after truncate");

		std::vector<int32_t> ref_seq(prompt.begin(), prompt.begin() + 16u);
		ref_seq.insert(ref_seq.end(), alt_suffix.begin(), alt_suffix.end());
		CHECK(mtl->embed_tokens(ref_seq.data(), 24u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 2u, 0u, 24u) == 0,
		      "metal slot 2 fresh reference prefill");

		const int32_t tok24 = 15;
		std::vector<float> lg_t1(cfg.vocab_size), lg_t2(cfg.vocab_size);
		CHECK(mtl->embed_tokens(&tok24, 1u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 24u, 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, lg_t1.data()) == 0, "metal slot 1 decode");
		CHECK(mtl->embed_tokens(&tok24, 1u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 2u, 24u, 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, lg_t2.data()) == 0, "metal slot 2 decode");
		CHECK(max_abs_diff(lg_t1, lg_t2) < 1e-5f,
		      "metal truncate_slot_kv_blocks + re-alloc matches fresh prefill");

		/* match_and_pin_prefix_blocks(slot, nullptr, 0) frees slot; (nullptr, 16) returns -EINVAL */
		uint32_t matched = 99u;
		CHECK(mtl->match_and_pin_prefix_blocks(2u, nullptr, 16u, matched) == -EINVAL,
		      "metal nullptr with n_tokens>0 returns -EINVAL");
		CHECK(mtl->match_and_pin_prefix_blocks(2u, nullptr, 0u, matched) == 0 && matched == 0u,
		      "metal n_tokens==0 with nullptr clears slot 2");
	}

	/* 4. Warm-block LRU eviction & physical block reuse on Metal (zero stale KV leak) */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 5432u, 64u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto mtl     = create_metal_backend(mctx);
		auto mtl_ref = create_metal_backend(mctx);
		CHECK(mtl && mtl_ref &&
		      mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl_ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl->alloc_state_paged({64u, 1u, 48u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      mtl_ref->alloc_state_paged({64u, 1u, 64u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "init metal warm-evict (3 blocks) & ref");

		std::vector<int32_t> prompt_a(32u), prompt_b(47u);
		for (uint32_t i = 0u; i < 32u; i++)
			prompt_a[i] = static_cast<int32_t>(2u + (i * 3u) % (cfg.vocab_size - 3u));
		for (uint32_t i = 0u; i < 47u; i++)
			prompt_b[i] = static_cast<int32_t>(7u + (i * 11u) % (cfg.vocab_size - 8u));

		/* Fill 2 blocks with prompt A, commit, reset -> 2 warm blocks + 1 free block */
		CHECK(mtl->embed_tokens(prompt_a.data(), 32u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 32u) == 0 &&
		      mtl->commit_full_kv_blocks(0u, prompt_a.data(), 0u, 32u) == 0,
		      "metal warm-evict prefill prompt A");
		mtl->reset_slot(0u);
		const auto st_warm = mtl->kv_pool_stats();
		CHECK(st_warm.warm_blocks == 2u && st_warm.free_blocks == 1u && st_warm.used_blocks == 0u,
		      "metal 2 warm blocks + 1 free block after reset");

		/* Prefill 47 tokens (3 blocks) of prompt B -> forces eviction of BOTH warm blocks! */
		CHECK(mtl->embed_tokens(prompt_b.data(), 47u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 47u) == 0 &&
		      mtl_ref->embed_tokens(prompt_b.data(), 47u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 47u) == 0,
		      "metal prefill prompt B forcing warm LRU eviction");
		const auto st_evict = mtl->kv_pool_stats();
		CHECK(st_evict.block_evictions >= 2u && st_evict.used_blocks == 3u && st_evict.warm_blocks == 0u,
		      "metal warm LRU evicted 2 blocks for physical reuse");

		const int32_t tok47 = 19;
		std::vector<float> lg_ev(cfg.vocab_size), lg_rf(cfg.vocab_size);
		CHECK(mtl->embed_tokens(&tok47, 1u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 47u, 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, lg_ev.data()) == 0, "metal evicted-block decode");
		CHECK(mtl_ref->embed_tokens(&tok47, 1u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 47u, 1u) == 0 &&
		      mtl_ref->final_norm_and_lm_head(1u, true, lg_rf.data()) == 0, "metal ref decode");
		CHECK(max_abs_diff(lg_ev, lg_rf) == 0.0f,
		      "metal warm LRU eviction & physical block reuse bit-exact (zero stale KV leak)");
	}

	std::printf("[PASS] test_metal_cow_and_snapshot_skip_kv_blocks (max_err=0.000e+00)\n");
}

void test_metal_qsa_prefill_decode_and_enospc(macrdna_metal_ctx_t *mctx)
{
	/* 1. qwen4exp QSA paged sparse attention (F16/Q8_0/Q4_0) vs CPU + skip_kv_blocks restore */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen4Exp, 7770u, 64u, /*idx_topk=*/12u, /*idx_kpool=*/4u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		std::vector<int32_t> prompt(24u);
		for (uint32_t i = 0u; i < 24u; i++)
			prompt[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));
		const int32_t next_tok = 7;

		const KvCacheType types[7] = {
			KvCacheType::F16, KvCacheType::BF16, KvCacheType::F8_E4M3,
			KvCacheType::Q8_0, KvCacheType::Q4_0, KvCacheType::TQ4, KvCacheType::TQ3,
		};
		for (KvCacheType kt : types) {
			auto cpu = create_cpu_backend();
			auto mtl = create_metal_backend(mctx);
			CHECK(cpu && mtl, "create qwen4exp backends");
			CHECK(cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      cpu->alloc_state_paged({64u, 2u, 128u, kt, kt}) == 0 &&
			      mtl->alloc_state_paged({64u, 2u, 128u, kt, kt}) == 0,
			      "init qwen4exp cpu & metal");

			CHECK(cpu->set_ple_tokens_slot(0u, prompt.data(), 0u, 24u) == 0 &&
			      cpu->embed_tokens(prompt.data(), 24u) == 0 &&
			      cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 24u) == 0,
			      "cpu qwen4exp prefill");
			CHECK(mtl->set_ple_tokens_slot(0u, prompt.data(), 0u, 24u) == 0 &&
			      mtl->embed_tokens(prompt.data(), 24u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 24u) == 0 &&
			      mtl->commit_full_kv_blocks(0u, prompt.data(), 0u, 24u) == 0,
			      "metal qwen4exp prefill & commit");

			StateSnapshot snap;
			CHECK(mtl->capture_state_snapshot_slot(0u, 24u, 0u, snap) == 0, "metal qwen4exp capture");
			uint32_t pinned = 0u;
			CHECK(mtl->match_and_pin_prefix_blocks(1u, prompt.data(), 16u, pinned) == 0 &&
			      pinned == 16u, "metal qwen4exp pin 1 block");
			CHECK(mtl->restore_state_snapshot_slot(1u, snap, 24u, 1u) == 0,
			      "metal qwen4exp restore skip_kv_blocks=1");

			std::vector<float> lg_c(cfg.vocab_size), lg_m0(cfg.vocab_size), lg_m1(cfg.vocab_size);
			CHECK(cpu->set_ple_tokens_slot(0u, &next_tok, 24u, 1u) == 0 &&
			      cpu->embed_tokens(&next_tok, 1u) == 0 &&
			      cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 24u, 1u) == 0 &&
			      cpu->final_norm_and_lm_head(1u, true, lg_c.data()) == 0, "cpu qwen4exp decode");
			CHECK(mtl->set_ple_tokens_slot(0u, &next_tok, 24u, 1u) == 0 &&
			      mtl->embed_tokens(&next_tok, 1u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 24u, 1u) == 0 &&
			      mtl->final_norm_and_lm_head(1u, true, lg_m0.data()) == 0, "metal qwen4exp slot 0 decode");
			CHECK(mtl->set_ple_tokens_slot(1u, &next_tok, 24u, 1u) == 0 &&
			      mtl->embed_tokens(&next_tok, 1u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 24u, 1u) == 0 &&
			      mtl->final_norm_and_lm_head(1u, true, lg_m1.data()) == 0, "metal qwen4exp slot 1 decode");

			const float tol = (kt == KvCacheType::F16 || kt == KvCacheType::BF16) ? 1e-3f : 2e-2f;
			CHECK(max_abs_diff(lg_c, lg_m0) < tol && argmax_vec(lg_c) == argmax_vec(lg_m0),
			      "metal qwen4exp QSA paged matches CPU oracle");
			CHECK(max_abs_diff(lg_m0, lg_m1) == 0.0f,
			      "metal qwen4exp skip_kv_blocks=1 bit-exact vs slot 0");
		}

		/* QSA Split-K sparse attention (seq >= 512) with rotated TQ4/TQ3 */
		std::vector<int32_t> long_qsa(520u);
		for (uint32_t i = 0u; i < 520u; i++)
			long_qsa[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));
		for (KvCacheType kt : {KvCacheType::TQ4, KvCacheType::TQ3}) {
			auto cpu = create_cpu_backend();
			auto mtl = create_metal_backend(mctx);
			CHECK(cpu && mtl, "create qwen4exp splitk backends");
			CHECK(cpu->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      cpu->alloc_state_paged({560u, 1u, 560u, kt, kt}) == 0 &&
			      mtl->alloc_state_paged({560u, 1u, 560u, kt, kt}) == 0,
			      "init qwen4exp splitk");
			CHECK(cpu->set_ple_tokens_slot(0u, long_qsa.data(), 0u, 520u) == 0 &&
			      cpu->embed_tokens(long_qsa.data(), 520u) == 0 &&
			      cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 520u) == 0 &&
			      mtl->set_ple_tokens_slot(0u, long_qsa.data(), 0u, 520u) == 0 &&
			      mtl->embed_tokens(long_qsa.data(), 520u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 520u) == 0,
			      "qwen4exp splitk prefill");
			std::vector<float> lg_c(cfg.vocab_size), lg_m(cfg.vocab_size);
			CHECK(cpu->set_ple_tokens_slot(0u, &next_tok, 520u, 1u) == 0 &&
			      cpu->embed_tokens(&next_tok, 1u) == 0 &&
			      cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 520u, 1u) == 0 &&
			      cpu->final_norm_and_lm_head(1u, true, lg_c.data()) == 0 &&
			      mtl->set_ple_tokens_slot(0u, &next_tok, 520u, 1u) == 0 &&
			      mtl->embed_tokens(&next_tok, 1u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 520u, 1u) == 0 &&
			      mtl->final_norm_and_lm_head(1u, true, lg_m.data()) == 0,
			      "qwen4exp splitk decode");
			CHECK(max_abs_diff(lg_c, lg_m) < 2e-2f,
			      "metal qwen4exp QSA Split-K TQ4/TQ3 matches CPU oracle");
		}
	}

	/* 2. PrefillDecode export_layer_state / import_layer_state (Metal->Metal & Metal->CPU) */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 5550u, 64u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		std::vector<int32_t> prompt(25u);
		for (uint32_t i = 0u; i < 25u; i++)
			prompt[i] = static_cast<int32_t>(3u + (i * 13u) % (cfg.vocab_size - 4u));

		ScopedSharedBuf shared;
		CHECK(shared.init(256u * 1024u), "init metal transfer shared buf");

		size_t f16_b = 0u, q8_b = 0u, q4_b = 0u;
		const std::pair<KvCacheType, KvCacheType> configs[4] = {
			{KvCacheType::F16,  KvCacheType::F16},
			{KvCacheType::Q8_0, KvCacheType::Q8_0},
			{KvCacheType::Q4_0, KvCacheType::Q4_0},
			{KvCacheType::Q8_0, KvCacheType::Q4_0},
		};
		for (const auto &[tk, tv] : configs) {
			auto mtl_pre = create_metal_backend(mctx);
			auto mtl_dec = create_metal_backend(mctx);
			auto cpu_dec = create_cpu_backend();
			CHECK(mtl_pre && mtl_dec && cpu_dec, "create transfer backends");
			CHECK(mtl_pre->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_dec->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      cpu_dec->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_pre->alloc_state_paged({64u, 1u, 64u, tk, tv}) == 0 &&
			      mtl_dec->alloc_state_paged({64u, 1u, 64u, tk, tv}) == 0 &&
			      cpu_dec->alloc_state_paged({64u, 1u, 64u, tk, tv}) == 0,
			      "init transfer backends");

			const size_t lb = mtl_pre->layer_state_bytes(1u, 25u);
			if (tk == KvCacheType::F16 && tv == KvCacheType::F16) f16_b = lb;
			else if (tk == KvCacheType::Q8_0 && tv == KvCacheType::Q8_0) q8_b = lb;
			else if (tk == KvCacheType::Q4_0 && tv == KvCacheType::Q4_0) q4_b = lb;

			CHECK(mtl_pre->embed_tokens(prompt.data(), 25u) == 0 &&
			      mtl_pre->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 25u) == 0,
			      "metal prefill 25 tokens");
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				CHECK(mtl_pre->export_layer_state(l, 0u, 25u, shared.buf(), 0u) == 0 &&
				      mtl_dec->import_layer_state(l, 0u, 25u, shared.buf(), 0u) == 0 &&
				      cpu_dec->import_layer_state(l, 0u, 25u, shared.buf(), 0u) == 0,
				      "export metal -> import metal & cpu");
			}

			int32_t tok = 12;
			std::vector<float> lg_p(cfg.vocab_size), lg_m(cfg.vocab_size), lg_c(cfg.vocab_size);
			CHECK(mtl_pre->embed_tokens(&tok, 1u) == 0 &&
			      mtl_pre->run_layer_range_slot(0u, cfg.n_layers, 0u, 25u, 1u) == 0 &&
			      mtl_pre->final_norm_and_lm_head(1u, true, lg_p.data()) == 0, "mtl_pre decode");
			CHECK(mtl_dec->embed_tokens(&tok, 1u) == 0 &&
			      mtl_dec->run_layer_range_slot(0u, cfg.n_layers, 0u, 25u, 1u) == 0 &&
			      mtl_dec->final_norm_and_lm_head(1u, true, lg_m.data()) == 0, "mtl_dec decode");
			CHECK(cpu_dec->embed_tokens(&tok, 1u) == 0 &&
			      cpu_dec->run_layer_range_slot(0u, cfg.n_layers, 0u, 25u, 1u) == 0 &&
			      cpu_dec->final_norm_and_lm_head(1u, true, lg_c.data()) == 0, "cpu_dec decode");

			CHECK(max_abs_diff(lg_p, lg_m) == 0.0f, "Metal->Metal PrefillDecode export/import bit-exact");
			const float xfer_err = max_abs_diff(lg_p, lg_c);
			CHECK(xfer_err < 1e-4f && argmax_vec(lg_p) == argmax_vec(lg_c),
			      "Metal->CPU cross-backend quantized export/import exact parity (< 1e-4)");
		}
		CHECK(q4_b < q8_b && q8_b < f16_b, "metal layer_state_bytes shrinks Q4_0 < Q8_0 < F16");
	}

	/* 3. Tight-pool -ENOSPC slot & recurrent-state preservation on Metal */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 8880u, 64u));
		GgufFile gguf;
		std::string err;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto mtl_tight = create_metal_backend(mctx);
		auto mtl_ref   = create_metal_backend(mctx);
		CHECK(mtl_tight && mtl_ref, "create metal tight/ref");
		CHECK(mtl_tight->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl_ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl_tight->alloc_state_paged({64u, 2u, 32u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      mtl_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "alloc metal tight (2 blocks) & ref");

		std::vector<int32_t> prompt(20u);
		for (uint32_t i = 0u; i < 20u; i++)
			prompt[i] = static_cast<int32_t>(2u + (i * 3u) % (cfg.vocab_size - 3u));

		CHECK(mtl_tight->embed_tokens(prompt.data(), 20u) == 0 &&
		      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 20u) == 0 &&
		      mtl_ref->embed_tokens(prompt.data(), 20u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 20u) == 0,
		      "metal slot 0 prefill 20 tokens");
		CHECK(mtl_tight->kv_pool_stats().free_blocks == 0u &&
		      mtl_tight->kv_pool_stats().used_blocks == 2u, "metal tight pool full");

		CHECK(mtl_tight->embed_tokens(prompt.data(), 4u) == 0 &&
		      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 4u) == -ENOSPC,
		      "metal slot 1 prefill returns -ENOSPC");

		const int32_t btoks[2] = {10, 11};
		const BatchItem bitems[2] = {{0u, 20u}, {1u, 0u}};
		CHECK(mtl_tight->reserve_batch_kv_blocks(bitems, 2u) == -ENOSPC,
		      "metal reserve_batch_kv_blocks returns -ENOSPC");
		CHECK(mtl_tight->embed_tokens(btoks, 2u) == 0 &&
		      mtl_tight->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == -ENOSPC,
		      "metal run_layer_range_batched returns -ENOSPC without mutating slot 0 DeltaNet");

		std::vector<float> lg_t(cfg.vocab_size), lg_r(cfg.vocab_size);
		for (uint32_t step = 0u; step < 3u; step++) {
			const int32_t tok  = static_cast<int32_t>(10u + step);
			const uint32_t pos = 20u + step;
			CHECK(mtl_tight->embed_tokens(&tok, 1u) == 0 &&
			      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
			      mtl_tight->final_norm_and_lm_head(1u, true, lg_t.data()) == 0,
			      "metal tight slot 0 decode after -ENOSPC");
			CHECK(mtl_ref->embed_tokens(&tok, 1u) == 0 &&
			      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
			      mtl_ref->final_norm_and_lm_head(1u, true, lg_r.data()) == 0,
			      "metal ref slot 0 decode");
			CHECK(max_abs_diff(lg_t, lg_r) == 0.0f,
			      "metal slot 0 state completely uncorrupted after -ENOSPC");
		}
	}

	std::printf("[PASS] test_metal_qsa_prefill_decode_and_enospc\n");
}

void test_metal_cow_safety_restore_atomicity_and_split_moe(macrdna_metal_ctx_t *mctx)
{
	std::string err;

	/* 1. alloc_state_slots default pool sizing (max_seq_len % 16 != 0 never under-allocates) */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 9101u, 64u));
		GgufFile gguf;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto mtl = create_metal_backend(mctx);
		CHECK(mtl && mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl->alloc_state_slots(20u, 4u) == 0, "metal alloc_state_slots(20, 4)");
		CHECK(mtl->kv_pool_stats().total_blocks == 8u,
		      "metal alloc_state_slots(20, 4) allocates 4 * ceil(20/16) = 8 blocks");

		std::vector<int32_t> p20(20u);
		for (uint32_t i = 0u; i < 20u; i++)
			p20[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));
		for (uint32_t s = 0u; s < 4u; s++) {
			CHECK(mtl->embed_tokens(p20.data(), 20u) == 0 &&
			      mtl->run_layer_range_slot(0u, cfg.n_layers, s, 0u, 20u) == 0,
			      "metal all 4 slots prefill full max_seq_len=20 without -ENOSPC");
		}
		CHECK(mtl->kv_pool_stats().used_blocks == 8u && mtl->kv_pool_stats().free_blocks == 0u,
		      "metal 4 slots consume all 8 blocks cleanly");
	}

	/* 2. [C-1] & [I-2]: restore_state_snapshot_slot(0 < skip_kv_blocks < cur_blks) CoW protection,
	 *    run_layer_range CoW write guard, export upfront validation, and import -EINVAL CoW guard */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 9202u, 64u));
		GgufFile gguf;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto mtl     = create_metal_backend(mctx);
		auto mtl_ref = create_metal_backend(mctx);
		CHECK(mtl && mtl_ref &&
		      mtl->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl_ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl->alloc_state_paged({64u, 4u, 192u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      mtl_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "init metal C-1 CoW restore test");

		std::vector<int32_t> prompt_a(48u), prompt_b(40u);
		for (uint32_t i = 0u; i < 48u; i++)
			prompt_a[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));
		for (uint32_t i = 0u; i < 32u; i++)
			prompt_b[i] = prompt_a[i];
		for (uint32_t i = 32u; i < 40u; i++)
			prompt_b[i] = static_cast<int32_t>(17u + (i * 7u) % (cfg.vocab_size - 18u));

		/* Slot 0 prefills & commits 3 blocks of prompt_a; mtl_ref slot 0 mirrors prompt_a, slot 1 prompt_b */
		CHECK(mtl->embed_tokens(prompt_a.data(), 48u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 48u) == 0 &&
		      mtl->commit_full_kv_blocks(0u, prompt_a.data(), 0u, 48u) == 0,
		      "metal slot 0 prefill & commit 3 blocks");
		CHECK(mtl_ref->embed_tokens(prompt_a.data(), 48u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 48u) == 0 &&
		      mtl_ref->embed_tokens(prompt_b.data(), 40u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 40u) == 0,
		      "metal ref prefill prompt_a & prompt_b");

		StateSnapshot snap_b;
		CHECK(mtl_ref->capture_state_snapshot_slot(1u, 40u, 0u, snap_b) == 0, "capture metal snap_b");

		/* Slot 1 pins all 3 blocks [0, 1, 2] of prompt_a, then restores snap_b(seq=40) with skip_kv_blocks=2
		 * (0 < skip_kv_blocks < cur_blks == 3). Must allocate fresh private block 2, NEVER corrupt slot 0! */
		uint32_t matched = 0u;
		CHECK(mtl->match_and_pin_prefix_blocks(1u, prompt_a.data(), 48u, matched) == 0 &&
		      matched == 48u, "metal slot 1 pins all 3 blocks");
		CHECK(mtl->restore_state_snapshot_slot(1u, snap_b, 40u, 2u) == 0,
		      "C-1: metal restore_state_snapshot_slot(skip=2 < cur_blks=3) succeeds");

		const int32_t dec_tok = 11;
		std::vector<float> lg0(cfg.vocab_size), lg0_ref(cfg.vocab_size);
		std::vector<float> lg1(cfg.vocab_size), lg1_ref(cfg.vocab_size);
		CHECK(mtl->embed_tokens(&dec_tok, 1u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 48u, 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, lg0.data()) == 0, "metal slot 0 decode");
		CHECK(mtl_ref->embed_tokens(&dec_tok, 1u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 48u, 1u) == 0 &&
		      mtl_ref->final_norm_and_lm_head(1u, true, lg0_ref.data()) == 0, "metal ref slot 0 decode");
		CHECK(max_abs_diff(lg0, lg0_ref) == 0.0f,
		      "C-1: slot 0 shared block 2 completely uncorrupted in VRAM");

		CHECK(mtl->embed_tokens(&dec_tok, 1u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 1u, 40u, 1u) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, lg1.data()) == 0, "metal slot 1 decode");
		CHECK(mtl_ref->embed_tokens(&dec_tok, 1u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 1u, 40u, 1u) == 0 &&
		      mtl_ref->final_norm_and_lm_head(1u, true, lg1_ref.data()) == 0, "metal ref slot 1 decode");
		CHECK(max_abs_diff(lg1, lg1_ref) == 0.0f,
		      "C-1: slot 1 restored prompt_b bit-exact");

		/* CoW write guard: run_layer_range_slot overwriting committed block 0 returns -EINVAL */
		CHECK(mtl->embed_tokens(prompt_b.data(), 4u) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 4u) == -EINVAL,
		      "I-2: metal run_layer_range_slot rejects overwrite of sealed block");

		/* [I-2] export_layer_state upfront block validation (zero bytes mutated on failure)
		 * and import_layer_state -EINVAL guard when overwriting sealed/shared slot 0 blocks */
		ScopedSharedBuf sbuf;
		CHECK(sbuf.init(128u * 1024u), "init shared buf for I-2");
		struct macrdna_metal_buf_info sinfo{};
		CHECK(macrdna_metal_buf_get_info(sbuf.buf(), &sinfo) == 0 && sinfo.cpu_ptr != nullptr,
		      "get shared buf info");
		std::memset(sinfo.cpu_ptr, 0xA5, 4096u);
		/* Slot 0 has 4 blocks (pos 0..48 -> 49 tokens -> 4 blocks), requesting 65 tokens (5 blocks > 4) fails upfront */
		CHECK(mtl->export_layer_state(0u, 0u, 64u, sbuf.buf(), 0u) == 0, "export 64 fits 4 blocks");
		/* Now test a fresh slot 0 with only 1 block (16 tokens) trying to export 32 tokens (2 blocks) */
		mtl_ref->reset_slot(0u);
		CHECK(mtl_ref->embed_tokens(prompt_a.data(), 16u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 16u) == 0,
		      "mtl_ref slot 0 prefill 16");
		std::memset(sinfo.cpu_ptr, 0x5A, 4096u);
		CHECK(mtl_ref->export_layer_state(0u, 0u, 32u, sbuf.buf(), 0u) == -EINVAL,
		      "I-2: metal export_layer_state rejects out-of-range block count upfront");
		const auto *sbytes = static_cast<const uint8_t *>(sinfo.cpu_ptr);
		bool sentinel_intact = true;
		for (size_t i = 0u; i < 4096u; i++) {
			if (sbytes[i] != 0x5Au) {
				sentinel_intact = false;
				break;
			}
		}
		CHECK(sentinel_intact, "I-2: failed export_layer_state wrote zero bytes to shared buffer");

		/* import_layer_state onto mtl slot 0 (whose blocks [0..3) are sealed/shared!) returns -EINVAL */
		CHECK(mtl->import_layer_state(0u, 0u, 16u, sbuf.buf(), 0u) == -EINVAL,
		      "I-2: metal import_layer_state returns -EINVAL on sealed/shared block");
	}

	/* 3. [C-1] Hybrid Qwen35 restore -ENOSPC atomicity (skip_kv_blocks == 0 and == 1) on Metal */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 9303u, 64u));
		GgufFile gguf;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		auto mtl_src   = create_metal_backend(mctx);
		auto mtl_tight = create_metal_backend(mctx);
		auto mtl_ref   = create_metal_backend(mctx);
		CHECK(mtl_src && mtl_tight && mtl_ref &&
		      mtl_src->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl_tight->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl_ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
		      mtl_src->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      mtl_tight->alloc_state_paged({64u, 2u, 32u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
		      mtl_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
		      "init metal hybrid restore -ENOSPC test");

		std::vector<int32_t> p37(37u);
		for (uint32_t i = 0u; i < 37u; i++)
			p37[i] = static_cast<int32_t>(3u + (i * 9u) % (cfg.vocab_size - 4u));
		CHECK(mtl_src->embed_tokens(p37.data(), 37u) == 0 &&
		      mtl_src->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 37u) == 0, "src prefill 37");
		StateSnapshot snap_3blk;
		CHECK(mtl_src->capture_state_snapshot_slot(0u, 37u, 0u, snap_3blk) == 0, "capture metal 3-blk snap");

		CHECK(mtl_tight->embed_tokens(p37.data(), 16u) == 0 &&
		      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 16u) == 0 &&
		      mtl_tight->commit_full_kv_blocks(0u, p37.data(), 0u, 16u) == 0, "tight slot 0 prefill 16");
		CHECK(mtl_ref->embed_tokens(p37.data(), 16u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 16u) == 0, "ref slot 0 prefill 16");
		CHECK(mtl_tight->embed_tokens(p37.data(), 10u) == 0 &&
		      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 10u) == 0, "tight slot 1 prefill 10");
		CHECK(mtl_tight->kv_pool_stats().free_blocks == 0u, "metal tight pool full (2/2)");

		const BatchItem probe_fail[1] = {{0u, 16u}};
		CHECK(!mtl_tight->can_reserve_batch_kv_blocks(probe_fail, 1u),
		      "metal can_reserve_batch_kv_blocks false when pool full");
		CHECK(mtl_tight->restore_state_snapshot_slot(0u, snap_3blk, 37u, 0u) == -ENOSPC,
		      "C-1: metal restore(skip=0) returns -ENOSPC atomically");
		CHECK(mtl_tight->restore_state_snapshot_slot(0u, snap_3blk, 37u, 1u) == -ENOSPC,
		      "C-1: metal restore(skip=1) returns -ENOSPC atomically");

		mtl_tight->reset_slot(1u);
		const int32_t tok16 = 13;
		std::vector<float> lg_t(cfg.vocab_size), lg_r(cfg.vocab_size);
		CHECK(mtl_tight->embed_tokens(&tok16, 1u) == 0 &&
		      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, 16u, 1u) == 0 &&
		      mtl_tight->final_norm_and_lm_head(1u, true, lg_t.data()) == 0, "tight slot 0 decode");
		CHECK(mtl_ref->embed_tokens(&tok16, 1u) == 0 &&
		      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 16u, 1u) == 0 &&
		      mtl_ref->final_norm_and_lm_head(1u, true, lg_r.data()) == 0, "ref slot 0 decode");
		CHECK(max_abs_diff(lg_t, lg_r) == 0.0f,
		      "C-1: metal slot 0 KV + DeltaNet completely intact after -ENOSPC restore(skip=0 & 1)");
	}

	/* 4. [I-3] ExpertSplit (run_layer_split_moe_begin_slot / _batched) paged Q8_0 parity
	 *    + atomic -ENOSPC on hybrid MoE layer 0 (LinearAttention + PLE) on Metal */
	{
		ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen4Exp, 9404u, 64u, /*idx_topk=*/12u, /*idx_kpool=*/4u));
		GgufFile gguf;
		CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
		ModelConfig cfg;
		CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

		ScopedSharedBuf sbuf;
		CHECK(sbuf.init(256u * 1024u), "init ExpertSplit shared buf");

		/* 4a. Paged Q8_0 ExpertSplit single-slot & batched parity vs run_layer_range */
		{
			auto mtl_es  = create_metal_backend(mctx);
			auto mtl_ref = create_metal_backend(mctx);
			CHECK(mtl_es && mtl_ref &&
			      mtl_es->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_es->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
			      mtl_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
			      "init metal ExpertSplit parity");

			std::vector<int32_t> p0(20u), p1(18u);
			for (uint32_t i = 0u; i < 20u; i++)
				p0[i] = static_cast<int32_t>(3u + (i * 5u) % (cfg.vocab_size - 4u));
			for (uint32_t i = 0u; i < 18u; i++)
				p1[i] = static_cast<int32_t>(7u + (i * 9u) % (cfg.vocab_size - 8u));

			auto run_es_slot = [&](uint32_t sid, const int32_t *toks, uint32_t pos, uint32_t n) {
				CHECK(mtl_es->set_ple_tokens_slot(sid, toks, pos, n) == 0 &&
				      mtl_es->embed_tokens(toks, n) == 0, "es embed");
				for (uint32_t l = 0u; l < cfg.n_layers; l++) {
					uint32_t rem = 99u;
					CHECK(mtl_es->run_layer_split_moe_begin_slot(
						      l, sid, pos, n, cfg.n_experts, cfg.n_experts,
						      sbuf.buf(), 0u, 65536u, false, &rem) == 0 &&
					      rem == 0u &&
					      mtl_es->run_layer_split_moe_local(l, n) == 0 &&
					      mtl_es->run_layer_split_moe_finish(l, n, nullptr, 0u, false, false) == 0,
					      "es slot layer");
				}
			};
			run_es_slot(0u, p0.data(), 0u, 20u);
			run_es_slot(1u, p1.data(), 0u, 18u);

			CHECK(mtl_ref->set_ple_tokens_slot(0u, p0.data(), 0u, 20u) == 0 &&
			      mtl_ref->embed_tokens(p0.data(), 20u) == 0 &&
			      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 20u) == 0 &&
			      mtl_ref->set_ple_tokens_slot(1u, p1.data(), 0u, 18u) == 0 &&
			      mtl_ref->embed_tokens(p1.data(), 18u) == 0 &&
			      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 18u) == 0,
			      "ref prefill");

			const int32_t btoks[2] = {11, 14};
			const BatchItem bitems[2] = {{0u, 20u}, {1u, 18u}};
			CHECK(mtl_es->set_ple_tokens_slot(0u, &btoks[0], 20u, 1u) == 0 &&
			      mtl_es->set_ple_tokens_slot(1u, &btoks[1], 18u, 1u) == 0 &&
			      mtl_es->embed_tokens(btoks, 2u) == 0, "es batch embed");
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				uint32_t rem = 99u;
				CHECK(mtl_es->run_layer_split_moe_begin_batched(
					      l, bitems, 2u, cfg.n_experts, cfg.n_experts,
					      sbuf.buf(), 0u, 65536u, false, &rem) == 0 &&
				      rem == 0u &&
				      mtl_es->run_layer_split_moe_local(l, 2u) == 0 &&
				      mtl_es->run_layer_split_moe_finish(l, 2u, nullptr, 0u, false, false) == 0,
				      "es batch layer");
			}
			std::vector<float> lg_es(2u * cfg.vocab_size), lg_ref(2u * cfg.vocab_size);
			CHECK(mtl_es->final_norm_and_lm_head(2u, false, lg_es.data()) == 0, "es batch lm_head");

			CHECK(mtl_ref->set_ple_tokens_slot(0u, &btoks[0], 20u, 1u) == 0 &&
			      mtl_ref->set_ple_tokens_slot(1u, &btoks[1], 18u, 1u) == 0 &&
			      mtl_ref->embed_tokens(btoks, 2u) == 0 &&
			      mtl_ref->run_layer_range_batched(0u, cfg.n_layers, bitems, 2u) == 0 &&
			      mtl_ref->final_norm_and_lm_head(2u, false, lg_ref.data()) == 0, "ref batch");
			CHECK(max_abs_diff(lg_es, lg_ref) < 1e-5f,
			      "I-3: metal ExpertSplit paged Q8_0 single & batched parity");
		}

		/* 4b. Tight-pool -ENOSPC on layer 0 (LinearAttention + PLE) leaves slot 0 recurrent state intact */
		{
			auto mtl_tight = create_metal_backend(mctx);
			auto mtl_ref   = create_metal_backend(mctx);
			CHECK(mtl_tight && mtl_ref &&
			      mtl_tight->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_ref->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0 &&
			      mtl_tight->alloc_state_paged({64u, 2u, 32u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0 &&
			      mtl_ref->alloc_state_paged({64u, 2u, 128u, KvCacheType::Q8_0, KvCacheType::Q8_0}) == 0,
			      "init metal ExpertSplit tight (2 blocks)");

			std::vector<int32_t> p20(20u);
			for (uint32_t i = 0u; i < 20u; i++)
				p20[i] = static_cast<int32_t>(3u + (i * 3u) % (cfg.vocab_size - 4u));
			CHECK(mtl_tight->set_ple_tokens_slot(0u, p20.data(), 0u, 20u) == 0 &&
			      mtl_tight->embed_tokens(p20.data(), 20u) == 0 &&
			      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 20u) == 0 &&
			      mtl_ref->set_ple_tokens_slot(0u, p20.data(), 0u, 20u) == 0 &&
			      mtl_ref->embed_tokens(p20.data(), 20u) == 0 &&
			      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 20u) == 0,
			      "metal tight slot 0 prefill 20 (fills 2/2 blocks)");

			/* Call run_layer_split_moe_begin_* on layer 0 (LinearAttention + PLE!) */
			uint32_t rem = 0u;
			CHECK(mtl_tight->set_ple_tokens_slot(1u, p20.data(), 0u, 4u) == 0 &&
			      mtl_tight->embed_tokens(p20.data(), 4u) == 0 &&
			      mtl_tight->run_layer_split_moe_begin_slot(
				      0u, 1u, 0u, 4u, cfg.n_experts, cfg.n_experts,
				      sbuf.buf(), 0u, 65536u, false, &rem) == -ENOSPC,
			      "I-3: run_layer_split_moe_begin_slot fails atomically on LinearAttention layer 0");

			const int32_t btoks[2] = {10, 11};
			const BatchItem bitems[2] = {{0u, 20u}, {1u, 0u}};
			CHECK(mtl_tight->set_ple_tokens_slot(0u, &btoks[0], 20u, 1u) == 0 &&
			      mtl_tight->set_ple_tokens_slot(1u, &btoks[1], 0u, 1u) == 0 &&
			      mtl_tight->embed_tokens(btoks, 2u) == 0 &&
			      mtl_tight->run_layer_split_moe_begin_batched(
				      0u, bitems, 2u, cfg.n_experts, cfg.n_experts,
				      sbuf.buf(), 0u, 65536u, false, &rem) == -ENOSPC,
			      "I-3: run_layer_split_moe_begin_batched fails atomically on layer 0 without mutating slot 0");

			std::vector<float> lg_t(cfg.vocab_size), lg_r(cfg.vocab_size);
			for (uint32_t step = 0u; step < 3u; step++) {
				const int32_t tok  = static_cast<int32_t>(10u + step);
				const uint32_t pos = 20u + step;
				CHECK(mtl_tight->set_ple_tokens_slot(0u, &tok, pos, 1u) == 0 &&
				      mtl_tight->embed_tokens(&tok, 1u) == 0 &&
				      mtl_tight->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
				      mtl_tight->final_norm_and_lm_head(1u, true, lg_t.data()) == 0,
				      "tight slot 0 decode after ExpertSplit -ENOSPC");
				CHECK(mtl_ref->set_ple_tokens_slot(0u, &tok, pos, 1u) == 0 &&
				      mtl_ref->embed_tokens(&tok, 1u) == 0 &&
				      mtl_ref->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0 &&
				      mtl_ref->final_norm_and_lm_head(1u, true, lg_r.data()) == 0,
				      "ref slot 0 decode");
				CHECK(max_abs_diff(lg_t, lg_r) == 0.0f,
				      "I-3: slot 0 DeltaNet + PLE state 100% intact after layer-0 ExpertSplit -ENOSPC");
			}
		}
	}

	std::printf("[PASS] test_metal_cow_safety_restore_atomicity_and_split_moe\n");
}

void test_kv_types_extended_metadata_and_codecs()
{
	CHECK(std::strcmp(kv_cache_type_name(KvCacheType::BF16), "bf16") == 0, "BF16 name");
	CHECK(std::strcmp(kv_cache_type_name(KvCacheType::F8_E4M3), "f8_e4m3") == 0, "F8_E4M3 name");
	CHECK(std::strcmp(kv_cache_type_name(KvCacheType::TQ4), "tq4") == 0, "TQ4 name");
	CHECK(std::strcmp(kv_cache_type_name(KvCacheType::TQ3), "tq3") == 0, "TQ3 name");

	CHECK(!kv_type_is_rotated(KvCacheType::F16) && !kv_type_is_rotated(KvCacheType::BF16) &&
	      !kv_type_is_rotated(KvCacheType::F8_E4M3) && !kv_type_is_rotated(KvCacheType::Q8_0) &&
	      !kv_type_is_rotated(KvCacheType::Q4_0), "non-rotated types");
	CHECK(kv_type_is_rotated(KvCacheType::TQ4) && kv_type_is_rotated(KvCacheType::TQ3), "rotated types");
	CHECK(!kv_type_uses_group32(KvCacheType::F16) && !kv_type_uses_group32(KvCacheType::BF16) &&
	      !kv_type_uses_group32(KvCacheType::F8_E4M3), "element-wise types");
	CHECK(kv_type_uses_group32(KvCacheType::Q8_0) && kv_type_uses_group32(KvCacheType::Q4_0) &&
	      kv_type_uses_group32(KvCacheType::TQ4) && kv_type_uses_group32(KvCacheType::TQ3), "group32 types");

	CHECK(kv_type_valid_for_head_dim(KvCacheType::BF16, 48u), "BF16 allows head_dim=48");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::F8_E4M3, 48u), "F8_E4M3 allows head_dim=48");
	CHECK(!kv_type_valid_for_head_dim(KvCacheType::TQ4, 48u), "TQ4 requires head_dim%32==0");
	CHECK(!kv_type_valid_for_head_dim(KvCacheType::TQ3, 48u), "TQ3 requires head_dim%32==0");
	CHECK(kv_type_valid_for_head_dim(KvCacheType::TQ4, 96u) &&
	      kv_type_valid_for_head_dim(KvCacheType::TQ3, 96u), "TQ4/TQ3 allow head_dim=96");

	CHECK(kv_row_bytes(KvCacheType::BF16, 128u) == 256u, "BF16 row bytes");
	CHECK(kv_row_bytes(KvCacheType::F8_E4M3, 128u) == 128u, "F8_E4M3 row bytes");
	CHECK(kv_row_bytes(KvCacheType::TQ4, 128u) == 72u, "TQ4 row bytes");
	CHECK(kv_row_bytes(KvCacheType::TQ3, 128u) == 56u, "TQ3 row bytes");

	CHECK(recurrent_state_format_is_valid_live(RecurrentStateFormat::Fp32) &&
	      recurrent_state_format_is_valid_live(RecurrentStateFormat::Bf16) &&
	      !recurrent_state_format_is_valid_live(RecurrentStateFormat::Q8_0), "live state format validity");
	CHECK(recurrent_state_format_is_valid_cached(RecurrentStateFormat::Fp32) &&
	      recurrent_state_format_is_valid_cached(RecurrentStateFormat::Bf16) &&
	      recurrent_state_format_is_valid_cached(RecurrentStateFormat::Q8_0), "cached state format validity");
	CHECK(recurrent_state_bytes(RecurrentStateFormat::Fp32, 64u) == 256u &&
	      recurrent_state_bytes(RecurrentStateFormat::Bf16, 64u) == 128u &&
	      recurrent_state_bytes(RecurrentStateFormat::Q8_0, 64u) == 68u, "recurrent_state_bytes");
	CHECK(!recurrent_state_valid_for_elems(RecurrentStateFormat::Q8_0, 48u), "Q8_0 requires elems%32==0");

	/* 1. RHT32 exact orthonormality */
	float q[64], k[64], qr[64], kr[64];
	double dot_orig = 0.0;
	for (uint32_t i = 0u; i < 64u; i++) {
		q[i] = std::sin(static_cast<float>(i) * 0.37f) * 2.5f + (i == 3u ? 17.0f : 0.0f);
		k[i] = std::cos(static_cast<float>(i) * 0.23f) * 1.8f + (i == 0u ? -25.0f : 0.0f);
		qr[i] = q[i];
		kr[i] = k[i];
		dot_orig += static_cast<double>(q[i]) * static_cast<double>(k[i]);
	}
	kv_rht32_forward(qr, 64u);
	kv_rht32_forward(kr, 64u);
	double dot_rot = 0.0;
	for (uint32_t i = 0u; i < 64u; i++)
		dot_rot += static_cast<double>(qr[i]) * static_cast<double>(kr[i]);
	CHECK(std::fabs(dot_orig - dot_rot) < 1e-3, "RHT32 preserves inner product");

	float inv[64];
	std::memcpy(inv, kr, sizeof(inv));
	kv_rht32_inverse(inv, 64u);
	float max_inv_err = 0.0f;
	for (uint32_t i = 0u; i < 64u; i++)
		max_inv_err = std::max(max_inv_err, std::fabs(inv[i] - k[i]));
	CHECK(max_inv_err < 1e-4f, "RHT32 inverse round-trip exact");

	/* 2. BF16 preserves values > 65504 without FP16 overflow */
	float big[32];
	for (uint32_t i = 0u; i < 32u; i++)
		big[i] = (i == 0u) ? 100000.0f : ((i == 1u) ? -120000.0f : static_cast<float>(i) * 0.25f);
	std::vector<uint8_t> buf(kv_row_bytes(KvCacheType::BF16, 32u));
	quantize_kv_row(KvCacheType::BF16, big, buf.data(), 32u);
	float dec[32];
	dequantize_kv_row(KvCacheType::BF16, buf.data(), dec, 32u);
	CHECK(std::isfinite(dec[0]) && std::fabs(dec[0] - 100000.0f) < 512.0f &&
	      std::isfinite(dec[1]) && std::fabs(dec[1] + 120000.0f) < 512.0f,
	      "BF16 preserves large dynamic range");

	/* 3. F8_E4M3 saturates >448 and +/-Inf, maps NaN -> 0.0, preserves min subnormal */
	float edge[32] = {};
	edge[0] = 500.0f;
	edge[1] = -999.0f;
	edge[2] = std::numeric_limits<float>::infinity();
	edge[3] = -std::numeric_limits<float>::infinity();
	edge[4] = std::numeric_limits<float>::quiet_NaN();
	edge[5] = 0.001953125f;
	buf.resize(kv_row_bytes(KvCacheType::F8_E4M3, 32u));
	quantize_kv_row(KvCacheType::F8_E4M3, edge, buf.data(), 32u);
	dequantize_kv_row(KvCacheType::F8_E4M3, buf.data(), dec, 32u);
	CHECK(dec[0] == 448.0f && dec[1] == -448.0f && dec[2] == 448.0f && dec[3] == -448.0f &&
	      dec[4] == 0.0f && !std::isnan(dec[4]) && std::fabs(dec[5] - 0.001953125f) < 1e-6f,
	      "F8_E4M3 edge cases");

	/* 4. Rotated dot/axpy matches explicit dequantize_kv_row across all 7 formats */
	const KvCacheType all_types[] = {
		KvCacheType::F16, KvCacheType::Q8_0, KvCacheType::Q4_0,
		KvCacheType::BF16, KvCacheType::F8_E4M3, KvCacheType::TQ4, KvCacheType::TQ3,
	};
	for (KvCacheType t : all_types) {
		std::vector<uint8_t> row(kv_row_bytes(t, 64u));
		quantize_kv_row(t, k, row.data(), 64u);
		float dec64[64];
		dequantize_kv_row(t, row.data(), dec64, 64u);
		float ref_dot = 0.0f;
		for (uint32_t i = 0u; i < 64u; i++)
			ref_dot += q[i] * dec64[i];
		const float d_unrot = dot_kv_row(t, row.data(), q, 64u);
		const float d_rot   = dot_kv_row_rotated(t, row.data(), kv_type_is_rotated(t) ? qr : q, 64u);
		CHECK(std::fabs(d_unrot - ref_dot) < 1e-3f && std::fabs(d_rot - ref_dot) < 1e-3f,
		      "dot_kv_row_rotated matches dequantize_kv_row");

		float acc_rot[64] = {};
		axpy_kv_row_rotated(t, row.data(), 0.75f, acc_rot, 64u);
		if (kv_type_is_rotated(t))
			kv_rht32_inverse(acc_rot, 64u);
		float max_axpy = 0.0f;
		for (uint32_t i = 0u; i < 64u; i++)
			max_axpy = std::max(max_axpy, std::fabs(acc_rot[i] - 0.75f * dec64[i]));
		CHECK(max_axpy < 1e-3f, "axpy_kv_row_rotated + inverse RHT32 matches dequantize_kv_row");
	}

	/* 5. TQ4 beats Q4_0 MSE on realistic K/V vector with normal channels + outliers */
	float outlier[64];
	for (uint32_t i = 0u; i < 64u; i++)
		outlier[i] = std::sin(static_cast<float>(i) * 0.7f) * 1.2f +
			     std::cos(static_cast<float>(i) * 1.9f) * 0.8f;
	outlier[5]  = 12.0f;
	outlier[19] = -9.5f;
	outlier[37] = -14.0f;
	outlier[51] = 10.5f;
	std::vector<uint8_t> r_q4(kv_row_bytes(KvCacheType::Q4_0, 64u));
	std::vector<uint8_t> r_tq4(kv_row_bytes(KvCacheType::TQ4, 64u));
	quantize_kv_row(KvCacheType::Q4_0, outlier, r_q4.data(), 64u);
	quantize_kv_row(KvCacheType::TQ4, outlier, r_tq4.data(), 64u);
	float d_q4[64], d_tq4[64];
	dequantize_kv_row(KvCacheType::Q4_0, r_q4.data(), d_q4, 64u);
	dequantize_kv_row(KvCacheType::TQ4, r_tq4.data(), d_tq4, 64u);
	double mse_q4 = 0.0, mse_tq4 = 0.0;
	for (uint32_t i = 0u; i < 64u; i++) {
		const double e0 = static_cast<double>(d_q4[i]) - static_cast<double>(outlier[i]);
		const double e1 = static_cast<double>(d_tq4[i]) - static_cast<double>(outlier[i]);
		mse_q4  += e0 * e0;
		mse_tq4 += e1 * e1;
	}
	std::printf("  [info] outlier MSE: Q4_0=%.4f TQ4=%.4f (ratio=%.2fx)\n",
		    mse_q4 / 64.0, mse_tq4 / 64.0, mse_q4 / std::max(mse_tq4, 1e-12));
	CHECK(mse_tq4 < mse_q4 * 0.65, "TQ4 beats Q4_0 MSE on heavy-outlier vector");

	/* 6. Zero-vector and TQ3 all-32-lanes bit-packing check */
	float zeros[32] = {};
	for (KvCacheType t : {KvCacheType::TQ4, KvCacheType::TQ3}) {
		std::vector<uint8_t> zrow(kv_row_bytes(t, 32u), 0xFFu);
		quantize_kv_row(t, zeros, zrow.data(), 32u);
		dequantize_kv_row(t, zrow.data(), dec, 32u);
		bool all_zero = true;
		for (uint32_t i = 0u; i < 32u; i++)
			all_zero &= (dec[i] == 0.0f);
		CHECK(all_zero, "TQ4/TQ3 zero-vector guard");
	}

	/* 7. Direct f32_to_fp8_e4m3fn RNE & special-value checks (no FE_INVALID on NaN) */
	{
		const float qnan = std::numeric_limits<float>::quiet_NaN();
		const float inf  = std::numeric_limits<float>::infinity();
		CHECK(f32_to_fp8_e4m3fn(qnan) == 0x7Fu &&
		      f32_to_fp8_e4m3fn(-qnan) == 0xFFu,
		      "f32_to_fp8_e4m3fn preserves signed NaN");
		CHECK(f32_to_fp8_e4m3fn(inf) == 0x7Eu &&
		      f32_to_fp8_e4m3fn(-inf) == 0xFEu,
		      "f32_to_fp8_e4m3fn saturates +/-Inf to +/-448");
		CHECK(f32_to_fp8_e4m3fn(0.0f) == 0x00u &&
		      f32_to_fp8_e4m3fn(-0.0f) == 0x80u,
		      "f32_to_fp8_e4m3fn preserves signed zero");
		/* Subnormal RNE ties: 1/1024 -> 0, 1.5/512 -> 2, 6.5/512 -> 6, 7.5/512 -> 8 (min normal) */
		CHECK(f32_to_fp8_e4m3fn(1.0f / 1024.0f) == 0x00u &&
		      f32_to_fp8_e4m3fn(1.5f / 512.0f) == 0x02u &&
		      f32_to_fp8_e4m3fn(6.5f / 512.0f) == 0x06u &&
		      f32_to_fp8_e4m3fn(7.5f / 512.0f) == 0x08u,
		      "f32_to_fp8_e4m3fn subnormal RNE ties");
		/* Normal tie to 448 (0x7E) and saturation past 448 */
		CHECK(f32_to_fp8_e4m3fn(432.0f) == 0x7Eu &&
		      f32_to_fp8_e4m3fn(464.0f) == 0x7Eu &&
		      f32_to_fp8_e4m3fn(-464.0f) == 0xFEu,
		      "f32_to_fp8_e4m3fn normal RNE and saturation ties");
	}

	/* 8. TQ4/TQ3 large-finite (> 65504) and FLT_MAX inputs stay finite (never encode FP16 +Inf) */
	{
		float huge1[32], huge2[32];
		for (uint32_t i = 0u; i < 32u; i++) {
			huge1[i] = (i & 1u) ? -120000.0f : 100000.0f;
			huge2[i] = (i & 1u) ? -std::numeric_limits<float>::max()
					    : std::numeric_limits<float>::max();
		}
		float q_rot[32];
		for (uint32_t i = 0u; i < 32u; i++)
			q_rot[i] = (i & 1u) ? -0.5f : 0.5f;
		for (const float *vec : {huge1, huge2}) {
			for (KvCacheType t : {KvCacheType::TQ4, KvCacheType::TQ3}) {
				std::vector<uint8_t> hrow(kv_row_bytes(t, 32u));
				quantize_kv_row(t, vec, hrow.data(), 32u);
				const uint16_t d_bits = static_cast<uint16_t>(hrow[0] | (hrow[1] << 8));
				CHECK(d_bits <= 0x7BFFu, "TQ4/TQ3 scale clamped to finite FP16");
				dequantize_kv_row(t, hrow.data(), dec, 32u);
				bool all_fin = true;
				for (uint32_t i = 0u; i < 32u; i++)
					all_fin &= std::isfinite(dec[i]);
				CHECK(all_fin, "TQ4/TQ3 dequant finite on huge inputs");
				CHECK(std::isfinite(dot_kv_row_rotated(t, hrow.data(), q_rot, 32u)),
				      "TQ4/TQ3 dot finite on huge inputs");
				float acc[32] = {};
				axpy_kv_row_rotated(t, hrow.data(), 0.0f, acc, 32u);
				bool acc_fin = true;
				for (uint32_t i = 0u; i < 32u; i++)
					acc_fin &= std::isfinite(acc[i]);
				CHECK(acc_fin, "TQ4/TQ3 zero-weight axpy produces no NaN on huge inputs");
			}
		}
	}

	std::printf("[PASS] test_kv_types_extended_metadata_and_codecs\n");
}

void test_coordinator_recurrent_state_v3_and_codec()
{
	class SmallFakeAdapter final : public DeviceStateAdapter {
	public:
		size_t                            s_elems = 64u;
		std::vector<uint8_t>              k_pool;
		std::vector<uint8_t>              v_pool;
		std::vector<std::vector<uint8_t>> conv_st;
		std::vector<std::vector<uint8_t>> delta_s;

		int alloc_device_state(const DeviceStateAllocPlan &plan,
				       const KvBlockPool & /*initial_pool*/) override
		{
			k_pool.assign(plan.k_pool_bytes, 0u);
			v_pool.assign(plan.v_pool_bytes, 0u);
			conv_st.assign(plan.max_slots, std::vector<uint8_t>(32u, 0u));
			delta_s.assign(plan.max_slots,
				       std::vector<uint8_t>(recurrent_state_bytes(plan.live_state_format, s_elems), 0u));
			return 0;
		}
		void reset_slot_non_kv(uint32_t slot_id, bool /*do_sync*/) override
		{
			if (slot_id < conv_st.size()) {
				std::fill(conv_st[slot_id].begin(), conv_st[slot_id].end(), 0u);
				std::fill(delta_s[slot_id].begin(), delta_s[slot_id].end(), 0u);
			}
		}
		void reset_all_non_kv() override
		{
			for (uint32_t s = 0u; s < conv_st.size(); s++)
				reset_slot_non_kv(s, false);
		}
		int transfer_batch(const StateTransferBatch &batch) override
		{
			for (const auto &op : batch.ops) {
				if (op.kind == StateTransferKind::KvRange) {
					transfer_kv_range_direct(batch, op, k_pool.data(), v_pool.data());
				} else if (op.kind == StateTransferKind::AuxSlice) {
					auto *vec = (op.aux_kind == StateAuxKind::ConvState)
							    ? &conv_st[op.slot_id]
							    : &delta_s[op.slot_id];
					if (!op.host_ptr || op.dev_byte_offset + op.bytes > vec->size())
						return -EINVAL;
					if (batch.is_read)
						std::memcpy(op.host_ptr, vec->data() + op.dev_byte_offset, op.bytes);
					else
						std::memcpy(vec->data() + op.dev_byte_offset, op.host_ptr, op.bytes);
				}
			}
			return 0;
		}
		void capture_ple_history(uint32_t, uint32_t, std::vector<int32_t> &) const override {}
		void restore_ple_history(uint32_t, uint32_t, const std::vector<int32_t> &) override {}
	};

	BackendStateGeometry geom{};
	geom.magic       = kSnapMagicCpu;
	geom.layer_start = 0u;
	geom.layer_end   = 2u;
	geom.n_kv_heads  = 1u;
	geom.head_dim    = 32u;
	geom.layers      = {
		StateLayerDesc{LayerKind::FullAttention, false, 0u, 0u, 0u, 0u},
		StateLayerDesc{LayerKind::LinearAttention, false, 0u, 32u, 64u, 0u},
	};

	SmallFakeAdapter fake;
	BackendStateCoordinator coord;
	coord.configure(geom);

	/* Invalid live Q8_0 rejected */
	CHECK(coord.alloc_state_paged({32u, 2u, 0u, KvCacheType::F16, KvCacheType::F16,
				       RecurrentStateFormat::Q8_0, RecurrentStateFormat::Q8_0}, fake) == -EINVAL,
	      "coord rejects Q8_0 live recurrent state");

	/* Non-multiple-of-32 s_elems rejected for cached Q8_0 */
	BackendStateGeometry bad_geom = geom;
	bad_geom.layers[1].s_elems = 48u;
	BackendStateCoordinator bad_coord;
	bad_coord.configure(bad_geom);
	CHECK(bad_coord.alloc_state_paged({32u, 2u, 0u, KvCacheType::F16, KvCacheType::F16,
					   RecurrentStateFormat::Fp32, RecurrentStateFormat::Q8_0}, fake) == -EINVAL,
	      "coord rejects s_elems%32!=0 with cached Q8_0");

	std::vector<float> ref_s(64u);
	for (size_t i = 0u; i < 64u; i++)
		ref_s[i] = std::sin(static_cast<float>(i) * 0.41f) * 3.0f;

	const RecurrentStateFormat lives[2]   = {RecurrentStateFormat::Fp32, RecurrentStateFormat::Bf16};
	const RecurrentStateFormat cacheds[3] = {RecurrentStateFormat::Fp32, RecurrentStateFormat::Bf16,
						 RecurrentStateFormat::Q8_0};

	StateSnapshot v2_fp32_snap;
	for (RecurrentStateFormat live : lives) {
		for (RecurrentStateFormat cached : cacheds) {
			CHECK(coord.alloc_state_paged({32u, 2u, 0u, KvCacheType::TQ4, KvCacheType::TQ3,
						       live, cached}, fake) == 0,
			      "alloc 6-pair live x cached");
			CHECK(coord.layer_live_s_bytes(1u) == recurrent_state_bytes(live, 64u) &&
			      coord.layer_cached_s_bytes(1u) == recurrent_state_bytes(cached, 64u),
			      "layer live/cached s_bytes exact");

			/* Seed slot 0 delta_s */
			convert_recurrent_state(RecurrentStateFormat::Fp32,
						reinterpret_cast<const uint8_t *>(ref_s.data()),
						live, fake.delta_s[0].data(), 64u);
			StateSnapshot snap;
			CHECK(coord.capture_state_snapshot_slot(0u, 0u, 0u, snap, fake) == 0,
			      "capture recurrent snapshot");

			StateSnapshotHeader hdr{};
			std::memcpy(&hdr, snap.payload.data(), sizeof(hdr));
			const uint32_t exp_ver = (cached == RecurrentStateFormat::Fp32) ? 2u : 3u;
			const size_t   exp_hdr = (cached == RecurrentStateFormat::Fp32) ? 40u : 48u;
			const size_t   exp_len = exp_hdr + 32u + recurrent_state_bytes(cached, 64u);
			CHECK(hdr.version == exp_ver && snap.payload.size() == exp_len,
			      "snapshot version and compressed payload size exact");
			if (live == RecurrentStateFormat::Fp32 && cached == RecurrentStateFormat::Fp32)
				v2_fp32_snap = snap;

			/* Restore into slot 1 and verify accuracy */
			CHECK(coord.restore_state_snapshot_slot(1u, snap, 0u, 0u, fake) == 0,
			      "restore recurrent snapshot into slot 1");
			std::vector<float> got(64u);
			convert_recurrent_state(live, fake.delta_s[1].data(),
						RecurrentStateFormat::Fp32,
						reinterpret_cast<uint8_t *>(got.data()), 64u);
			const float tol = (cached == RecurrentStateFormat::Q8_0) ? 0.04f
					  : ((live == RecurrentStateFormat::Bf16 || cached == RecurrentStateFormat::Bf16)
						     ? 0.03f
						     : 0.0f);
			CHECK(max_abs_diff(got, ref_s) <= tol, "restored recurrent state within precision tolerance");

			/* Truncated v3 / mismatched state_format rejected with zero mutation of slot 1 */
			if (cached != RecurrentStateFormat::Fp32) {
				const std::vector<uint8_t> before = fake.delta_s[1];
				StateSnapshot bad = snap;
				bad.payload.pop_back();
				CHECK(coord.restore_state_snapshot_slot(1u, bad, 0u, 0u, fake) == -EINVAL &&
				      fake.delta_s[1] == before,
				      "truncated v3 snapshot rejected without mutation");

				StateSnapshot wrong_fmt = snap;
				StateSnapshotHeaderV3Ext ext{static_cast<uint32_t>(RecurrentStateFormat::Fp32), 0u};
				std::memcpy(wrong_fmt.payload.data() + sizeof(StateSnapshotHeader), &ext, sizeof(ext));
				CHECK(coord.restore_state_snapshot_slot(1u, wrong_fmt, 0u, 0u, fake) == -EINVAL &&
				      fake.delta_s[1] == before,
				      "mismatched v3 state_format rejected without mutation");
			}
		}
	}

	/* Legacy v2 Fp32 snapshot restores cleanly into live=Bf16, cached=Fp32 */
	CHECK(coord.alloc_state_paged({32u, 2u, 0u, KvCacheType::TQ4, KvCacheType::TQ3,
				       RecurrentStateFormat::Bf16, RecurrentStateFormat::Fp32}, fake) == 0 &&
	      coord.restore_state_snapshot_slot(0u, v2_fp32_snap, 0u, 0u, fake) == 0,
	      "legacy v2 Fp32 snapshot restores into live Bf16 backend");


	/* Odd non-zero seq_len misaligned DeltaS payload offset (50 B/tok * 3 = 150 B, mod 4 == 2) */
	{
		for (RecurrentStateFormat live : {RecurrentStateFormat::Bf16, RecurrentStateFormat::Fp32}) {
			const RecurrentStateFormat cached = (live == RecurrentStateFormat::Bf16)
								    ? RecurrentStateFormat::Fp32
								    : RecurrentStateFormat::Bf16;
			CHECK(coord.alloc_state_paged({32u, 2u, 0u, KvCacheType::F8_E4M3, KvCacheType::TQ4,
						       live, cached}, fake) == 0,
			      "alloc asymmetric KV for odd seq_len alignment check");
			CHECK(coord.ensure_writable_slot_blocks(0u, 0u, 3u) == 0, "reserve 3 tokens slot 0");
			convert_recurrent_state(RecurrentStateFormat::Fp32,
						reinterpret_cast<const uint8_t *>(ref_s.data()),
						live, fake.delta_s[0].data(), 64u);
			/* Self-copy no-op guard */
			convert_recurrent_state(live, fake.delta_s[0].data(),
						live, fake.delta_s[0].data(), 64u);
			StateSnapshot misaligned_snap;
			CHECK(coord.capture_state_snapshot_slot(0u, 3u, 0u, misaligned_snap, fake) == 0,
			      "capture odd seq_len misaligned DeltaS offset");
			CHECK(coord.restore_state_snapshot_slot(1u, misaligned_snap, 0u, 0u, fake) == 0,
			      "restore odd seq_len misaligned DeltaS offset");
			std::vector<float> got(64u);
			convert_recurrent_state(live, fake.delta_s[1].data(),
						RecurrentStateFormat::Fp32,
						reinterpret_cast<uint8_t *>(got.data()), 64u);
			CHECK(max_abs_diff(got, ref_s) <= 0.03f,
			      "odd seq_len misaligned Fp32<->Bf16 snapshot round-trip accurate");
		}
	}

	/* validate_state_snapshot_header rejects v3 for v2-only / non-recurrent / FP32 callers */
	{
		CHECK(coord.alloc_state_paged({32u, 2u, 0u, KvCacheType::TQ4, KvCacheType::TQ3,
					       RecurrentStateFormat::Bf16, RecurrentStateFormat::Bf16}, fake) == 0,
		      "alloc v3 bf16");
		StateSnapshot v3_snap;
		CHECK(coord.capture_state_snapshot_slot(0u, 0u, 0u, v3_snap, fake) == 0, "capture v3 bf16");
		StateSnapshotHeader hdr{};
		uint32_t            copy_seq  = 0u;
		uint32_t            mtp_copy  = 0u;
		size_t              hdr_bytes = 0u;
		/* Null header_bytes_out rejected */
		CHECK(validate_state_snapshot_header(v3_snap, kSnapMagicCpu, 0u, 2u, false, false, true,
						     32u, 0u, hdr, copy_seq, mtp_copy, false,
						     KvCacheType::TQ4, KvCacheType::TQ3,
						     false, RecurrentStateFormat::Bf16, nullptr) == -EINVAL,
		      "v3 rejected when header_bytes_out is null");
		/* Non-recurrent caller rejected */
		CHECK(validate_state_snapshot_header(v3_snap, kSnapMagicCpu, 0u, 2u, false, false, false,
						     32u, 0u, hdr, copy_seq, mtp_copy, false,
						     KvCacheType::TQ4, KvCacheType::TQ3,
						     false, RecurrentStateFormat::Bf16, &hdr_bytes) == -EINVAL,
		      "v3 rejected when has_owned_recurrent is false");
		/* FP32 expected_state_fmt rejected even if extension bytes zeroed */
		StateSnapshot v3_zero = v3_snap;
		StateSnapshotHeaderV3Ext zero_ext{0u, 0u};
		std::memcpy(v3_zero.payload.data() + sizeof(StateSnapshotHeader), &zero_ext, sizeof(zero_ext));
		CHECK(validate_state_snapshot_header(v3_zero, kSnapMagicCpu, 0u, 2u, false, false, true,
						     32u, 0u, hdr, copy_seq, mtp_copy, false,
						     KvCacheType::TQ4, KvCacheType::TQ3,
						     false, RecurrentStateFormat::Fp32, &hdr_bytes) == -EINVAL,
		      "v3 rejected when expected_state_fmt is Fp32");
	}
	std::printf("[PASS] test_coordinator_recurrent_state_v3_and_codec\n");
}

void test_cpu_extended_kv_and_live_bf16_recurrent()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen35, 777u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> prompt(24u);
	for (uint32_t i = 0u; i < 24u; i++)
		prompt[i] = static_cast<int32_t>(3u + (i * 7u) % (cfg.vocab_size - 4u));
	const int32_t dec_toks[3] = {9, 13, 21};

	auto run_combo = [&](KvCacheType kt, KvCacheType vt,
			     RecurrentStateFormat live_s, RecurrentStateFormat cached_s,
			     std::vector<float> &out_logits, bool check_snap_and_hist) {
		auto be = create_cpu_backend();
		CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0, "load cpu qwen35");
		CHECK(be->alloc_state_paged({64u, 2u, 128u, kt, vt, live_s, cached_s}) == 0, "alloc cpu combo");
		CHECK(be->embed_tokens(prompt.data(), static_cast<uint32_t>(prompt.size())) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, static_cast<uint32_t>(prompt.size())) == 0,
		      "prefill combo");
		if (check_snap_and_hist) {
			StateSnapshot snap;
			CHECK(be->capture_state_snapshot_slot(0u, static_cast<uint32_t>(prompt.size()), 0u, snap) == 0 &&
			      be->restore_state_snapshot_slot(1u, snap, static_cast<uint32_t>(prompt.size()), 0u) == 0,
			      "snapshot capture/restore with compressed recurrent state");
			/* Exercise history ring commit + snapshot/rollback on slot 0 */
			CHECK(be->snapshot_recurrent_state() == 0, "snapshot_recurrent_state bf16");
			CHECK(be->set_recurrent_history_mode(true, 4u) == 0, "enable hist ring bf16");
			CHECK(be->embed_tokens(dec_toks, 3u) == 0 &&
			      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 24u, 3u) == 0 &&
			      be->commit_recurrent_slot(0u) == 0 &&
			      be->set_recurrent_history_mode(false, 0u) == 0,
			      "history ring commit slot 0 bf16");
			CHECK(be->rollback_recurrent_state() == 0, "rollback_recurrent_state bf16");
		}
		out_logits.assign(cfg.vocab_size, 0.0f);
		CHECK(be->embed_tokens(&dec_toks[0], 1u) == 0 &&
		      be->run_layer_range_slot(0u, cfg.n_layers, 0u, 24u, 1u) == 0 &&
		      be->final_norm_and_lm_head(1u, true, out_logits.data()) == 0,
		      "decode combo");
	};

	std::vector<float> ref_logits;
	run_combo(KvCacheType::F16, KvCacheType::F16,
		  RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32, ref_logits, false);

	const struct Combo {
		KvCacheType          kt;
		KvCacheType          vt;
		RecurrentStateFormat live_s;
		RecurrentStateFormat cached_s;
		float                max_diff_tol;
		bool                 check_snap;
	} combos[] = {
		{KvCacheType::BF16,    KvCacheType::BF16,    RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32, 0.05f, false},
		{KvCacheType::F8_E4M3, KvCacheType::F8_E4M3, RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32, 0.10f, false},
		{KvCacheType::TQ4,     KvCacheType::TQ4,     RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32, 0.18f, false},
		{KvCacheType::TQ3,     KvCacheType::TQ3,     RecurrentStateFormat::Fp32, RecurrentStateFormat::Fp32, 0.35f, false},
		{KvCacheType::Q8_0,    KvCacheType::TQ4,     RecurrentStateFormat::Bf16, RecurrentStateFormat::Q8_0, 0.18f, true},
		{KvCacheType::F8_E4M3, KvCacheType::TQ3,     RecurrentStateFormat::Bf16, RecurrentStateFormat::Bf16, 0.35f, true},
	};

	for (const auto &c : combos) {
		std::vector<float> lg;
		run_combo(c.kt, c.vt, c.live_s, c.cached_s, lg, c.check_snap);
		bool all_fin = true;
		for (float v : lg)
			all_fin &= std::isfinite(v);
		const float err_v = max_abs_diff(lg, ref_logits);
		std::printf("  [info] cpu combo k=%s v=%s live=%s cached=%s max_diff=%.4e (tol=%.4e)\n",
			    kv_cache_type_name(c.kt), kv_cache_type_name(c.vt),
			    recurrent_state_format_name(c.live_s),
			    recurrent_state_format_name(c.cached_s),
			    err_v, c.max_diff_tol);
		CHECK(all_fin && err_v <= c.max_diff_tol,
		      "CPU extended KV + live Bf16/cached Q8_0 logits match F16/Fp32 reference");
	}

	std::printf("[PASS] test_cpu_extended_kv_and_live_bf16_recurrent\n");
}

void test_pool_grow_preserves_cow_and_lru()
{
	KvBlockPool pool;
	CHECK(pool.init(2u, 128u, 8u, KvCacheType::F16, KvCacheType::F16, 4u) == -EINVAL,
	      "reject max_blocks < num_blocks");
	CHECK(pool.init(2u, 128u, 4u, KvCacheType::F16, KvCacheType::F16, 12u) == 0,
	      "init growable pool");

	KvPoolStats st = pool.stats();
	CHECK(st.initial_blocks == 4u && st.total_blocks == 4u && st.max_blocks == 12u &&
	              st.grow_count == 0u,
	      "initial grow stats");

	std::vector<int32_t> s0_toks(32u), s1_toks(32u);
	for (uint32_t i = 0u; i < 32u; i++) {
		s0_toks[i] = static_cast<int32_t>(100u + i);
		s1_toks[i] = static_cast<int32_t>(200u + i);
	}
	CHECK(pool.ensure_slot_blocks(0u, 32u) == 0, "reserve slot 0");
	pool.commit_full_blocks(0u, s0_toks.data(), 0u, 32u);
	const uint32_t s0_b0 = pool.lookup_block(0u, 0u);
	const uint32_t s0_b1 = pool.lookup_block(0u, 1u);

	CHECK(pool.ensure_slot_blocks(1u, 32u) == 0, "reserve slot 1");
	pool.commit_full_blocks(1u, s1_toks.data(), 0u, 32u);
	pool.free_slot(1u); /* 2 warm blocks */

	CHECK(pool.grow(4u) == -EINVAL && pool.grow(3u) == -EINVAL && pool.grow(13u) == -EINVAL,
	      "reject out-of-range grow targets");
	CHECK(pool.grow(8u) == 0, "grow 4 -> 8 blocks");

	st = pool.stats();
	CHECK(st.total_blocks == 8u && st.initial_blocks == 4u && st.max_blocks == 12u &&
	              st.used_blocks == 2u && st.warm_blocks == 2u && st.free_blocks == 4u &&
	              st.grow_count == 1u,
	      "post-grow counts accurate");
	CHECK(pool.lookup_block(0u, 0u) == s0_b0 && pool.lookup_block(0u, 1u) == s0_b1,
	      "slot 0 physical block IDs preserved across grow");
	CHECK(pool.match_and_pin_prefix(1u, s1_toks.data(), 32u) == 32u,
	      "warm prefix blocks survive grow intact");
	CHECK(pool.ensure_slot_blocks(0u, 96u) == 0, "newly appended blocks allocatable");

	pool.clamp_max_blocks(8u);
	CHECK(pool.max_blocks() == 8u && pool.grow(10u) == -EINVAL,
	      "clamp_max_blocks enforces ceiling");
	pool.clamp_max_blocks(2u);
	CHECK(pool.max_blocks() == 8u, "clamp_max_blocks never drops below total_blocks");
	std::printf("[PASS] test_pool_grow_preserves_cow_and_lru\n");
}

void test_coordinator_grow_and_enomem_clamp()
{
	struct GrowFakeAdapter : DeviceStateAdapter {
		uint32_t last_blocks = 0u;
		size_t last_k_bytes = 0u;
		size_t last_v_bytes = 0u;
		int next_grow_rc = 0;

		int alloc_device_state(const DeviceStateAllocPlan &plan,
		                       const KvBlockPool & /*initial_pool*/) override
		{
			last_blocks = plan.num_blocks;
			last_k_bytes = plan.k_pool_bytes;
			last_v_bytes = plan.v_pool_bytes;
			return 0;
		}
		int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
		                 size_t new_v_pool_bytes) override
		{
			if (next_grow_rc != 0)
				return next_grow_rc;
			last_blocks = new_num_blocks;
			last_k_bytes = new_k_pool_bytes;
			last_v_bytes = new_v_pool_bytes;
			return 0;
		}
		void reset_slot_non_kv(uint32_t, bool) override {}
		void reset_all_non_kv() override {}
		int transfer_batch(const StateTransferBatch &) override
		{
			return 0;
		}
	};

	BackendStateGeometry geom{};
	geom.magic = kSnapMagicCpu;
	geom.layer_start = 0u;
	geom.layer_end = 2u;
	geom.n_kv_heads = 2u;
	geom.head_dim = 32u;
	geom.layers.resize(2u);

	BackendStateCoordinator coord;
	coord.configure(geom);
	GrowFakeAdapter ad;

	KvPoolConfig cfg{};
	cfg.max_seq_len = 128u;
	cfg.max_slots = 2u;
	cfg.kv_pool_tokens = 64u;      /* 4 blocks */
	cfg.kv_pool_max_tokens = 256u; /* 16 blocks */
	cfg.kv_type_k = KvCacheType::F16;
	cfg.kv_type_v = KvCacheType::F16;
	CHECK(coord.alloc_state_paged(cfg, ad) == 0,
	      "coordinator alloc_state_paged with max_tokens");
	CHECK(coord.kv_pool_stats().total_blocks == 4u && coord.kv_pool_stats().max_blocks == 16u,
	      "coordinator initial & max blocks");

	CHECK(coord.grow_kv_pool(8u, ad) == 0, "coordinator grow 4 -> 8");
	const size_t expect_bytes = 8u * 2u * kKvBlockSize * (32u * sizeof(uint16_t));
	CHECK(ad.last_blocks == 8u && ad.last_k_bytes == expect_bytes &&
	              ad.last_v_bytes == expect_bytes,
	      "coordinator passes exact K/V byte sizes to adapter");
	CHECK(coord.kv_pool_stats().total_blocks == 8u && coord.kv_pool_stats().grow_count == 1u,
	      "coordinator committed grow");

	ad.next_grow_rc = -ENOMEM;
	CHECK(coord.grow_kv_pool(16u, ad) == -ENOMEM, "adapter -ENOMEM propagated");
	CHECK(coord.kv_pool_stats().total_blocks == 8u && coord.kv_pool_stats().max_blocks == 8u,
	      "adapter -ENOMEM clamps max_blocks without mutating pool");
	std::printf("[PASS] test_coordinator_grow_and_enomem_clamp\n");
}

void test_cpu_backend_grow_mid_generation_exact_parity()
{
	ScopedTempFile tmp(write_tiny_model(ArchKind::Qwen3, 456u, 64u));
	GgufFile gguf;
	std::string err;
	CHECK(gguf.open(tmp.path(), &err) == 0, err.c_str());
	ModelConfig cfg;
	CHECK(gguf.parse_model_config(cfg, &err) == 0, err.c_str());

	std::vector<int32_t> p0(35u), p1(35u);
	for (uint32_t i = 0u; i < 35u; i++) {
		p0[i] = static_cast<int32_t>(2u + (i * 5u) % (cfg.vocab_size - 3u));
		p1[i] = static_cast<int32_t>(3u + (i * 11u) % (cfg.vocab_size - 4u));
	}

	auto run_cpu = [&](bool dynamic_grow, std::vector<float> &out_lg) {
		auto be = create_cpu_backend();
		CHECK(be->load_model(gguf, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "load cpu model");
		KvPoolConfig pcfg{};
		pcfg.max_seq_len = 128u;
		pcfg.max_slots = 2u;
		pcfg.kv_pool_tokens = dynamic_grow ? 64u : 256u; /* 4 vs 16 blocks */
		pcfg.kv_pool_max_tokens = dynamic_grow ? 256u : 0u;
		pcfg.kv_type_k = KvCacheType::F16;
		pcfg.kv_type_v = KvCacheType::F16;
		CHECK(be->alloc_state_paged(pcfg) == 0, "alloc_state_paged");

		/* Slot 0 prefills 35 tokens (3 blocks) and commits 2 full prefix blocks. */
		CHECK(be->embed_tokens(p0.data(), 35u) == 0 &&
		              be->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, 35u) == 0,
		      "slot 0 prefill");
		CHECK(be->commit_full_kv_blocks(0u, p0.data(), 0u, 35u) == 0, "commit slot 0");

		if (dynamic_grow) {
			/* Pool has only 1 free block left; slot 1 needs 3 -> grow 4 -> 16 mid-generation! */
			CHECK(be->grow_kv_pool(16u) == 0, "cpu grow_kv_pool 4 -> 16 mid-gen");
			CHECK(be->kv_pool_stats().grow_count == 1u &&
			              be->kv_pool_stats().total_blocks == 16u,
			      "cpu grow_kv_pool stats");
		}

		/* Slot 1 prefills 35 tokens, then 4 batched decode steps on both slots. */
		CHECK(be->embed_tokens(p1.data(), 35u) == 0 &&
		              be->run_layer_range_slot(0u, cfg.n_layers, 1u, 0u, 35u) == 0,
		      "slot 1 prefill");
		int32_t t0 = 5, t1 = 7;
		out_lg.assign(2u * cfg.vocab_size, 0.0f);
		for (uint32_t step = 0u; step < 4u; step++) {
			const int32_t toks[2] = {t0, t1};
			const BatchItem items[2] = {{0u, 35u + step}, {1u, 35u + step}};
			CHECK(be->embed_tokens(toks, 2u) == 0 &&
			              be->run_layer_range_batched(0u, cfg.n_layers, items, 2u) ==
			                      0 &&
			              be->final_norm_and_lm_head(2u, false, out_lg.data()) == 0,
			      "batched decode step");
			t0 = (t0 + 1) % static_cast<int32_t>(cfg.vocab_size);
			t1 = (t1 + 2) % static_cast<int32_t>(cfg.vocab_size);
		}
	};

	std::vector<float> ref_lg, grow_lg;
	run_cpu(false, ref_lg);
	run_cpu(true, grow_lg);
	CHECK(max_abs_diff(ref_lg, grow_lg) == 0.0f,
	      "CPU dynamic KV grow mid-generation logits are bit-exact vs fixed pool");
	std::printf("[PASS] test_cpu_backend_grow_mid_generation_exact_parity\n");
}

} /* anonymous namespace */

int main(int argc, char **argv)
{
#if defined(__SANITIZE_ADDRESS__)
	bool cpu_only = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
	bool cpu_only = true;
#else
	bool cpu_only = false;
#endif
#else
	bool cpu_only = false;
#endif
	for (int i = 1; i < argc; i++) {
		if (std::strcmp(argv[i], "--cpu-only") == 0)
			cpu_only = true;
	}

	test_pool_basic_alloc_and_free();
	test_pool_cow_prefix_share_and_warm_lru();
	test_pool_concurrent_dedup();
	test_pool_enospc_atomicity();
	test_pool_incremental_commit_warm_dedup_and_helpers();
	test_quant_row_edge_cases();
	test_cpu_quant_parity_and_head_dim_validation();
	test_cpu_cow_bit_exact_logits();
	test_cpu_hybrid_qwen35_skip_kv_blocks_restore();
	test_cpu_prefill_decode_export_import_quant();
	test_cpu_prefill_decode_multislot_export_import();
	test_state_snapshot_prefix_slice_restore();
	test_cpu_qsa_paged_and_tight_pool_enospc();
	test_cpu_cow_protection_restore_atomicity_and_alloc_compat();
	test_backend_defaults_and_snapshot_v2_validation();
	test_backend_state_coordinator_with_fake_adapter();
	test_kv_types_extended_metadata_and_codecs();
	test_coordinator_recurrent_state_v3_and_codec();
	test_cpu_extended_kv_and_live_bf16_recurrent();
	test_pool_grow_preserves_cow_and_lru();
	test_coordinator_grow_and_enomem_clamp();
	test_cpu_backend_grow_mid_generation_exact_parity();

	if (!cpu_only) {
		macrdna_metal_ctx_t *mctx = nullptr;
		if (macrdna_metal_ctx_create(&mctx) != 0 || !mctx) {
			std::fprintf(stderr, "test_engine_kv_pool: failed to create Metal context\n");
			return 1;
		}
		test_metal_paged_quant_parity(mctx);
		test_metal_splitk_exactness(mctx);
		test_metal_cow_and_snapshot_skip_kv_blocks(mctx);
		test_metal_qsa_prefill_decode_and_enospc(mctx);
		test_metal_cow_safety_restore_atomicity_and_split_moe(mctx);
		macrdna_metal_ctx_destroy(mctx);
	}

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_kv_pool: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("ALL test_engine_kv_pool tests PASSED!\n");
	return 0;
}
