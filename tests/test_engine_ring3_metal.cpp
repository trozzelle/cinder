/*
 * Cinder: tests/test_engine_ring3_metal.cpp
 *
 * Metal Ring 3 attn_core hot-kernel parity & telemetry tests:
 *   (a) Paged GQA decode across F16 / Q8_0 / Q4_0 KV caches, hd=64/128/256
 *       (plus non-multiple-of-4 hd=10 and fallback hd=320), gqa_ratio=1,3,4,6,8,
 *       ctx=32/128/600 (non-split and Split-K), B=1 and B=4 batched decode,
 *       gated & ungated full attention.
 *   (b) Tiled paged FlashAttention prefill (diagonal-matrix O rescale, half4
 *       KV staging, per-simdgroup causal skip) across F16/Q8_0/Q4_0 KV,
 *       hd=64/128/256, prompt_len=64, 192, and partial-tile 53 + chunked pos > 0.
 *   (c) Single-pass register-tiled DeltaNet decode (k_dim=64/128, k_dim=32,
 *       and >128 fallback): B=1, B=4 batched, with & without recurrent history
 *       recording + commit_recurrent_slot, and chunked WY prefill.
 *   (d) E2E DualGpuEngine parity (SingleMetal vs SingleCpu) on dense, hybrid
 *       (with --profile-ops AttnQkvProj / AttnCore / AttnOutProj bucket checks),
 *       and MoE checkpoints.
 */
#include "backend.h"
#include "json.h"
#include "kv_block_pool.h"
#include "perf_profiler.h"
#include "scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
		std::string tmpl = "/tmp/cinder_ring3_metal_" + tag + "_XXXXXX";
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

		w_u32(0x46554747u);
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

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return INFINITY;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

uint32_t argmax_vec(const std::vector<float> &v)
{
	uint32_t best = 0u;
	for (uint32_t i = 1u; i < static_cast<uint32_t>(v.size()); i++) {
		if (v[i] > v[best])
			best = i;
	}
	return best;
}

struct DenseShape {
	uint32_t n_layers   = 1u;
	uint32_t n_heads    = 4u;
	uint32_t n_kv_heads = 1u;
	uint32_t head_dim   = 64u;
	uint32_t d_model    = 256u;
	uint32_t d_ff       = 128u;
	uint32_t max_seq    = 768u;
	uint32_t vocab      = 64u;
	bool     qwen3      = false; /* Q/K RMSNorm + NeoX RoPE */
};

bool write_dense_model(const std::string &path, const DenseShape &sh, uint32_t seed)
{
	std::mt19937 rng(seed);
	const uint32_t D   = sh.d_model;
	const uint32_t NH  = sh.n_heads;
	const uint32_t NKV = sh.n_kv_heads;
	const uint32_t HD  = sh.head_dim;
	const uint32_t QDIM = NH * HD;
	const uint32_t KVDIM = NKV * HD;
	const float    s   = 1.0f / std::sqrt(static_cast<float>(D));
	const std::string a = sh.qwen3 ? "qwen3" : "llama";

	MiniGgufWriter w;
	w.add_str("general.architecture", a);
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(sh.vocab));
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
	w.add_u32(a + ".block_count", sh.n_layers);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".feed_forward_length", sh.d_ff);
	w.add_u32(a + ".attention.head_count", NH);
	w.add_u32(a + ".attention.head_count_kv", NKV);
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".rope.dimension_count", HD);
	w.add_u32(a + ".context_length", sh.max_seq);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(a + ".rope.freq_base", 10000.0f);

	w.add_f32_tensor("token_embd.weight", {D, sh.vocab}, rand_vec(rng, static_cast<size_t>(sh.vocab) * D, 0.35f));
	w.add_f32_tensor("output_norm.weight", {D}, norm_vec(rng, D));
	w.add_f32_tensor("output.weight", {D, sh.vocab}, rand_vec(rng, static_cast<size_t>(sh.vocab) * D, s * 2.0f));

	for (uint32_t l = 0u; l < sh.n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, norm_vec(rng, D));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, norm_vec(rng, D));
		w.add_f32_tensor(p + "attn_q.weight", {D, QDIM}, rand_vec(rng, static_cast<size_t>(D) * QDIM, s));
		w.add_f32_tensor(p + "attn_k.weight", {D, KVDIM}, rand_vec(rng, static_cast<size_t>(D) * KVDIM, s));
		w.add_f32_tensor(p + "attn_v.weight", {D, KVDIM}, rand_vec(rng, static_cast<size_t>(D) * KVDIM, s));
		w.add_f32_tensor(p + "attn_output.weight", {QDIM, D}, rand_vec(rng, static_cast<size_t>(QDIM) * D, s));
		if (sh.qwen3) {
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, norm_vec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, norm_vec(rng, HD));
		}
		w.add_f32_tensor(p + "ffn_gate.weight", {D, sh.d_ff}, rand_vec(rng, static_cast<size_t>(D) * sh.d_ff, s));
		w.add_f32_tensor(p + "ffn_up.weight", {D, sh.d_ff}, rand_vec(rng, static_cast<size_t>(D) * sh.d_ff, s));
		w.add_f32_tensor(p + "ffn_down.weight", {sh.d_ff, D}, rand_vec(rng, static_cast<size_t>(sh.d_ff) * D, s));
	}
	return w.write(path);
}

struct HybridShape {
	uint32_t n_layers   = 2u;
	uint32_t d_model    = 256u;
	uint32_t d_ff       = 128u;
	uint32_t n_heads    = 4u;
	uint32_t n_kv_heads = 1u;
	uint32_t head_dim   = 64u;
	uint32_t ssm_kh     = 2u;
	uint32_t ssm_vh     = 2u;
	uint32_t ssm_kd     = 64u;
	uint32_t ssm_vd     = 64u;
	uint32_t max_seq    = 256u;
	uint32_t vocab      = 64u;
	bool     is_moe     = false;
};

bool write_hybrid_model(const std::string &path, const HybridShape &sh, uint32_t seed)
{
	std::mt19937 rng(seed);
	const uint32_t D    = sh.d_model;
	const uint32_t NH   = sh.n_heads;
	const uint32_t NKV  = sh.n_kv_heads;
	const uint32_t HD   = sh.head_dim;
	const uint32_t conv_k = 4u;
	const uint32_t ssm_in = sh.ssm_vh * sh.ssm_vd;
	const uint32_t ssm_qkv = 2u * sh.ssm_kh * sh.ssm_kd + ssm_in;
	const float    s    = 1.0f / std::sqrt(static_cast<float>(D));
	const std::string a = sh.is_moe ? "qwen35moe" : "qwen35";

	MiniGgufWriter w;
	w.add_str("general.architecture", a);
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_str_arr("tokenizer.ggml.tokens", make_vocab(sh.vocab));
	w.add_u32("tokenizer.ggml.bos_token_id", 0u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);
	w.add_u32(a + ".block_count", sh.n_layers);
	w.add_u32(a + ".embedding_length", D);
	w.add_u32(a + ".attention.head_count", NH);
	w.add_u32(a + ".attention.head_count_kv", NKV);
	w.add_u32(a + ".attention.key_length", HD);
	w.add_u32(a + ".rope.dimension_count", HD / 2u);
	w.add_u32(a + ".context_length", sh.max_seq);
	w.add_f32(a + ".attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32(a + ".rope.freq_base", 10000.0f);
	w.add_u32(a + ".full_attention_interval", 2u);
	w.add_u32(a + ".ssm.conv_kernel", conv_k);
	w.add_u32(a + ".ssm.state_size", sh.ssm_kd);
	w.add_u32(a + ".ssm.group_count", sh.ssm_kh);
	w.add_u32(a + ".ssm.time_step_rank", sh.ssm_vh);
	w.add_u32(a + ".ssm.inner_size", ssm_in);

	const uint32_t NE = 4u, TOPK = 2u, DFF_E = 32u, DFF_S = 32u;
	if (sh.is_moe) {
		w.add_u32(a + ".expert_count", NE);
		w.add_u32(a + ".expert_used_count", TOPK);
		w.add_u32(a + ".expert_feed_forward_length", DFF_E);
		w.add_u32(a + ".expert_shared_feed_forward_length", DFF_S);
	} else {
		w.add_u32(a + ".feed_forward_length", sh.d_ff);
	}

	w.add_f32_tensor("token_embd.weight", {D, sh.vocab}, rand_vec(rng, static_cast<size_t>(sh.vocab) * D, 0.35f));
	w.add_f32_tensor("output_norm.weight", {D}, norm_vec(rng, D));
	w.add_f32_tensor("output.weight", {D, sh.vocab}, rand_vec(rng, static_cast<size_t>(sh.vocab) * D, s * 2.0f));

	for (uint32_t l = 0u; l < sh.n_layers; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, norm_vec(rng, D));
		w.add_f32_tensor(p + "post_attention_norm.weight", {D}, norm_vec(rng, D));
		if ((l % 2u) == 0u) {
			w.add_f32_tensor(p + "attn_qkv.weight", {D, ssm_qkv}, rand_vec(rng, static_cast<size_t>(D) * ssm_qkv, s));
			w.add_f32_tensor(p + "attn_gate.weight", {D, ssm_in}, rand_vec(rng, static_cast<size_t>(D) * ssm_in, s));
			w.add_f32_tensor(p + "ssm_alpha.weight", {D, sh.ssm_vh}, rand_vec(rng, static_cast<size_t>(D) * sh.ssm_vh, s));
			w.add_f32_tensor(p + "ssm_beta.weight", {D, sh.ssm_vh}, rand_vec(rng, static_cast<size_t>(D) * sh.ssm_vh, s));
			w.add_f32_tensor(p + "ssm_dt.bias", {sh.ssm_vh}, rand_vec(rng, sh.ssm_vh, 0.2f));
			std::vector<float> a_neg(sh.ssm_vh);
			for (uint32_t i = 0u; i < sh.ssm_vh; i++)
				a_neg[i] = -0.1f - 0.05f * static_cast<float>(i);
			w.add_f32_tensor(p + "ssm_a", {sh.ssm_vh}, a_neg);
			w.add_f32_tensor(p + "ssm_conv1d.weight", {conv_k, ssm_qkv}, rand_vec(rng, static_cast<size_t>(conv_k) * ssm_qkv, 0.2f));
			w.add_f32_tensor(p + "ssm_norm.weight", {sh.ssm_vd}, norm_vec(rng, sh.ssm_vd));
			w.add_f32_tensor(p + "ssm_out.weight", {ssm_in, D}, rand_vec(rng, static_cast<size_t>(ssm_in) * D, s));
		} else {
			w.add_f32_tensor(p + "attn_q.weight", {D, 2u * NH * HD}, rand_vec(rng, static_cast<size_t>(D) * 2u * NH * HD, s));
			w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rand_vec(rng, static_cast<size_t>(D) * NKV * HD, s));
			w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rand_vec(rng, static_cast<size_t>(D) * NKV * HD, s));
			w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rand_vec(rng, static_cast<size_t>(NH) * HD * D, s));
			w.add_f32_tensor(p + "attn_q_norm.weight", {HD}, norm_vec(rng, HD));
			w.add_f32_tensor(p + "attn_k_norm.weight", {HD}, norm_vec(rng, HD));
		}
		if (sh.is_moe) {
			w.add_f32_tensor(p + "ffn_gate_inp.weight", {D, NE}, rand_vec(rng, static_cast<size_t>(D) * NE, s));
			w.add_f32_tensor(p + "ffn_gate_exps.weight", {D, DFF_E, NE}, rand_vec(rng, static_cast<size_t>(D) * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_up_exps.weight", {D, DFF_E, NE}, rand_vec(rng, static_cast<size_t>(D) * DFF_E * NE, s));
			w.add_f32_tensor(p + "ffn_down_exps.weight", {DFF_E, D, NE}, rand_vec(rng, static_cast<size_t>(DFF_E) * D * NE, s));
			w.add_f32_tensor(p + "ffn_gate_shexp.weight", {D, DFF_S}, rand_vec(rng, static_cast<size_t>(D) * DFF_S, s));
			w.add_f32_tensor(p + "ffn_up_shexp.weight", {D, DFF_S}, rand_vec(rng, static_cast<size_t>(D) * DFF_S, s));
			w.add_f32_tensor(p + "ffn_down_shexp.weight", {DFF_S, D}, rand_vec(rng, static_cast<size_t>(DFF_S) * D, s));
			w.add_f32_tensor(p + "ffn_gate_inp_shexp.weight", {D}, rand_vec(rng, D, 0.2f));
		} else {
			w.add_f32_tensor(p + "ffn_gate.weight", {D, sh.d_ff}, rand_vec(rng, static_cast<size_t>(D) * sh.d_ff, s));
			w.add_f32_tensor(p + "ffn_up.weight", {D, sh.d_ff}, rand_vec(rng, static_cast<size_t>(D) * sh.d_ff, s));
			w.add_f32_tensor(p + "ffn_down.weight", {sh.d_ff, D}, rand_vec(rng, static_cast<size_t>(sh.d_ff) * D, s));
		}
	}
	return w.write(path);
}

std::vector<int32_t> make_tokens(uint32_t n, uint32_t vocab, uint32_t offset)
{
	std::vector<int32_t> toks(n);
	for (uint32_t i = 0u; i < n; i++)
		toks[i] = static_cast<int32_t>(2u + ((i * 7u + offset) % (vocab - 2u)));
	return toks;
}

/*
 * (a) Paged GQA decode parity vs CpuRefBackend across KV cache formats, head_dims,
 *     GQA ratios (including 1, 3, 4, 6, 8), ctx=32/128/600, and B=1 / B=4 decode.
 */
void test_paged_gqa_decode_case(uint32_t hd,
				uint32_t n_heads,
				uint32_t n_kv_heads,
				KvCacheType kv_k,
				KvCacheType kv_v,
				uint32_t seed)
{
	const uint32_t gqa_ratio = n_heads / n_kv_heads;
	const std::string tag = "gqa_hd" + std::to_string(hd) + "_r" + std::to_string(gqa_ratio) +
				"_" + kv_cache_type_name(kv_k) + "_" + kv_cache_type_name(kv_v);

	DenseShape sh;
	sh.n_layers   = 1u;
	sh.n_heads    = n_heads;
	sh.n_kv_heads = n_kv_heads;
	sh.head_dim   = hd;
	sh.d_model    = std::min<uint32_t>(256u, std::max<uint32_t>(64u, hd));
	sh.d_ff       = 64u;
	sh.max_seq    = 768u;
	sh.vocab      = 64u;
	sh.qwen3      = (hd >= 32u); /* test Q/K norm when hd is clean, plain llama for edge hd */

	TempFile tf(tag);
	CHECK(write_dense_model(tf.path, sh, seed), tag + ": write_dense_model");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      tag + ": open_model_store: " + err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, tag + ": create backends");
	CHECK(mtl->set_matmul_path(MatmulPath::Auto) == 0, tag + ": set_matmul_path");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, tag + ": cpu load");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, tag + ": mtl load");

	const KvPoolConfig kpc{sh.max_seq, 4u, 0u, kv_k, kv_v};
	CHECK(cpu->alloc_state_paged(kpc) == 0, tag + ": cpu alloc_state_paged");
	CHECK(mtl->alloc_state_paged(kpc) == 0, tag + ": mtl alloc_state_paged");

	const float tol = (kv_k == KvCacheType::F16 && kv_v == KvCacheType::F16) ? 1.5e-3f : 5.0e-3f;

	/* Slot 0: prefill 31 tokens -> decode at pos=31 (ctx=32, non-split),
	 * then prefill 96 tokens -> decode at pos=127 (ctx=128, split-K boundary),
	 * then prefill 472 tokens -> decode at pos=599 (ctx=600, multi-split-K). */
	auto run_prefill_chunk = [&](uint32_t slot, uint32_t pos, uint32_t len, uint32_t tok_off) {
		auto toks = make_tokens(len, sh.vocab, tok_off);
		CHECK(cpu->embed_tokens(toks.data(), len) == 0, tag + ": cpu embed chunk");
		CHECK(mtl->embed_tokens(toks.data(), len) == 0, tag + ": mtl embed chunk");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, slot, pos, len) == 0, tag + ": cpu prefill chunk");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, slot, pos, len) == 0, tag + ": mtl prefill chunk");
	};
	auto check_b1_decode = [&](uint32_t pos, int32_t tok, const char *ctx_label) {
		std::vector<float> cl(sh.vocab), ml(sh.vocab);
		CHECK(cpu->embed_tokens(&tok, 1u) == 0, tag + ": cpu b1 embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u) == 0, tag + ": cpu b1 layers");
		CHECK(cpu->final_norm_and_lm_head(1u, true, cl.data()) == 0, tag + ": cpu b1 head");
		const BatchItem bi{0u, pos};
		CHECK(mtl->run_decode_step_batched(&tok, &bi, 1u, nullptr, nullptr, ml.data()) == 0,
		      tag + ": mtl b1 decode");
		const float d = max_abs_diff(cl, ml);
		CHECK(d < tol && argmax_vec(cl) == argmax_vec(ml),
		      tag + " " + ctx_label + " B=1 diff=" + std::to_string(d));
	};
	const int prev_fails = g_fails;
	run_prefill_chunk(0u, 0u, 31u, 1u);
	if (g_fails != prev_fails) return;
	check_b1_decode(31u, 11, "ctx=32");
	if (g_fails != prev_fails) return;
	run_prefill_chunk(0u, 32u, 95u, 40u);
	if (g_fails != prev_fails) return;
	check_b1_decode(127u, 19, "ctx=128");
	if (g_fails != prev_fails) return;

	/* Short multi-token continuation (n_items=10 < FlashAttn threshold 16) at pos=128 (>= kSplitKMinSeq).
	 * For nh=32, nkv=4 (grid_x=8), n_items=10 exceeds ceil(256/nh)=8 so Split-K engages only when
	 * splitk_cap_items is sized from GQA-grouped grid_x. */
	{
		const uint32_t short_len = 10u;
		auto toks = make_tokens(short_len, sh.vocab, 77u);
		std::vector<float> cl(short_len * sh.vocab), ml(short_len * sh.vocab);
		CHECK(cpu->embed_tokens(toks.data(), short_len) == 0 && mtl->embed_tokens(toks.data(), short_len) == 0,
		      tag + ": embed short multi-token");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 128u, short_len) == 0,
		      tag + ": cpu short multi-token layers");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 128u, short_len) == 0,
		      tag + ": mtl short multi-token layers");
		CHECK(cpu->final_norm_and_lm_head(short_len, false, cl.data()) == 0 &&
		      mtl->final_norm_and_lm_head(short_len, false, ml.data()) == 0,
		      tag + ": short multi-token logits");
		const float d_short = max_abs_diff(cl, ml);
		CHECK(d_short < tol, tag + " short_multi(len=10,pos=128) diff=" + std::to_string(d_short));
	}

	run_prefill_chunk(0u, 138u, 461u, 90u);
	if (g_fails != prev_fails) return;
	check_b1_decode(599u, 27, "ctx=600");
	if (g_fails != prev_fails) return;

	/* Slots 1..3: heterogeneous lengths (31, 127, 255) for B=4 batched decode with slot 0 at 600 */
	run_prefill_chunk(1u, 0u, 31u, 13u);
	if (g_fails != prev_fails) return;
	run_prefill_chunk(2u, 0u, 127u, 23u);
	if (g_fails != prev_fails) return;
	run_prefill_chunk(3u, 0u, 255u, 33u);
	if (g_fails != prev_fails) return;
	const int32_t b4_toks[4] = {15, 21, 29, 37};
	const BatchItem b4_items[4] = {
		{0u, 600u},
		{1u, 31u},
		{2u, 127u},
		{3u, 255u},
	};
	std::vector<float> cb4(4u * sh.vocab), mb4(4u * sh.vocab);
	CHECK(cpu->embed_tokens(b4_toks, 4u) == 0, tag + ": cpu b4 embed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, b4_items, 4u) == 0, tag + ": cpu b4 layers");
	CHECK(cpu->final_norm_and_lm_head(4u, false, cb4.data()) == 0, tag + ": cpu b4 head");
	CHECK(mtl->run_decode_step_batched(b4_toks, b4_items, 4u, nullptr, nullptr, mb4.data()) == 0,
	      tag + ": mtl b4 decode");
	const float d_b4 = max_abs_diff(cb4, mb4);
	CHECK(d_b4 < tol, tag + " B=4 diff=" + std::to_string(d_b4));
	for (uint32_t s = 0u; s < 4u; s++) {
		std::vector<float> cs(cb4.begin() + s * sh.vocab, cb4.begin() + (s + 1u) * sh.vocab);
		std::vector<float> ms(mb4.begin() + s * sh.vocab, mb4.begin() + (s + 1u) * sh.vocab);
		CHECK(argmax_vec(cs) == argmax_vec(ms), tag + " B=4 argmax mismatch slot " + std::to_string(s));
	}

	std::printf("[PASS] %s (B=1 ctx=32/128/600 + B=4 diff=%.2e)\n", tag.c_str(), d_b4);
}

void test_all_paged_gqa_decode()
{
	/* F16 / Q8_0 / Q4_0 across hd=64/128/256 and gqa_ratio=1,3,4,6,8 */
	test_paged_gqa_decode_case(64u,  4u, 4u, KvCacheType::F16,  KvCacheType::F16,  1001u); /* r=1 fallback */
	test_paged_gqa_decode_case(64u,  4u, 1u, KvCacheType::F16,  KvCacheType::F16,  1002u); /* r=4 F16 */
	test_paged_gqa_decode_case(64u,  8u, 1u, KvCacheType::Q8_0, KvCacheType::Q8_0, 1003u); /* r=8 Q8_0 */
	test_paged_gqa_decode_case(64u,  3u, 1u, KvCacheType::Q4_0, KvCacheType::Q4_0, 1004u); /* r=3 Q4_0 non-pow2 */

	test_paged_gqa_decode_case(128u, 4u, 4u, KvCacheType::Q8_0, KvCacheType::Q4_0, 1005u); /* r=1 mixed */
	test_paged_gqa_decode_case(128u, 4u, 1u, KvCacheType::F16,  KvCacheType::F16,  1006u); /* r=4 F16 */
	test_paged_gqa_decode_case(128u, 6u, 1u, KvCacheType::Q8_0, KvCacheType::Q8_0, 1007u); /* r=6 Q8_0 non-pow2 */
	test_paged_gqa_decode_case(128u, 8u, 1u, KvCacheType::Q4_0, KvCacheType::Q4_0, 1008u); /* r=8 Q4_0 */

	test_paged_gqa_decode_case(256u, 2u, 2u, KvCacheType::F16,  KvCacheType::F16,  1009u); /* r=1 hd=256 */
	test_paged_gqa_decode_case(256u, 3u, 1u, KvCacheType::Q8_0, KvCacheType::Q8_0, 1010u); /* r=3 hd=256 */
	test_paged_gqa_decode_case(256u, 4u, 1u, KvCacheType::Q4_0, KvCacheType::Q4_0, 1011u); /* r=4 hd=256 */

	/* Edge cases: non-multiple-of-4 hd=10 (scalar q_reg/o_reg), hd=320 (>256 fallback),
	 * and high-head-count GQA (nh=32, nkv=4 -> grid_x=8 < nh) exercising grid_x-sized splitk_cap_items. */
	test_paged_gqa_decode_case(10u,  4u, 1u, KvCacheType::F16,  KvCacheType::F16,  1012u);
	test_paged_gqa_decode_case(320u, 4u, 1u, KvCacheType::F16,  KvCacheType::F16,  1013u);
	test_paged_gqa_decode_case(128u, 32u, 4u, KvCacheType::F16, KvCacheType::F16,  1014u);
}

/*
 * (b) FlashAttention prefill parity across F16 / Q8_0 / Q4_0 KV, hd=64/128/256,
 *     prompt_len=64, 192, and partial-tile 53 + second chunk pos > 0.
 */
void test_flash_attn_prefill_case(uint32_t hd, KvCacheType kv_k, KvCacheType kv_v, uint32_t seed)
{
	const std::string tag = "flash_hd" + std::to_string(hd) + "_" +
				kv_cache_type_name(kv_k) + "_" + kv_cache_type_name(kv_v);

	DenseShape sh;
	sh.n_layers   = 1u;
	sh.n_heads    = 4u;
	sh.n_kv_heads = 1u;
	sh.head_dim   = hd;
	sh.d_model    = std::min<uint32_t>(256u, hd);
	sh.d_ff       = 64u;
	sh.max_seq    = 320u;
	sh.vocab      = 64u;
	sh.qwen3      = true;

	TempFile tf(tag);
	CHECK(write_dense_model(tf.path, sh, seed), tag + ": write_dense_model");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      tag + ": open_model_store: " + err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, tag + ": create backends");
	CHECK(mtl->set_matmul_path(MatmulPath::Auto) == 0, tag + ": set_matmul_path");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, tag + ": cpu load");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, tag + ": mtl load");

	const KvPoolConfig kpc{sh.max_seq, 3u, 0u, kv_k, kv_v};
	CHECK(cpu->alloc_state_paged(kpc) == 0, tag + ": cpu alloc");
	CHECK(mtl->alloc_state_paged(kpc) == 0, tag + ": mtl alloc");

	const float tol = (kv_k == KvCacheType::F16 && kv_v == KvCacheType::F16) ? 2.0e-3f : 6.0e-3f;

	auto check_prefill = [&](uint32_t slot, uint32_t pos, uint32_t len, uint32_t off) {
		auto toks = make_tokens(len, sh.vocab, off);
		CHECK(cpu->embed_tokens(toks.data(), len) == 0 && mtl->embed_tokens(toks.data(), len) == 0,
		      tag + ": embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, slot, pos, len) == 0, tag + ": cpu layers");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, slot, pos, len) == 0, tag + ": mtl layers");

		std::vector<float> ch(len * sh.d_model), mh(len * sh.d_model);
		CHECK(cpu->extract_last_hidden(len, ch.data()) == 0 &&
		      mtl->extract_last_hidden(len, mh.data()) == 0, tag + ": hidden");
		const float hd_diff = max_abs_diff(ch, mh);

		std::vector<float> cl(len * sh.vocab), ml(len * sh.vocab);
		CHECK(cpu->final_norm_and_lm_head(len, false, cl.data()) == 0 &&
		      mtl->final_norm_and_lm_head(len, false, ml.data()) == 0, tag + ": logits");
		const float l_diff = max_abs_diff(cl, ml);
		CHECK(hd_diff < tol && l_diff < tol,
		      tag + " len=" + std::to_string(len) + " pos=" + std::to_string(pos) +
		      " h_diff=" + std::to_string(hd_diff) + " l_diff=" + std::to_string(l_diff));
	};

	const int prev_fails = g_fails;
	check_prefill(0u, 0u, 64u, 5u);
	if (g_fails != prev_fails) return;
	check_prefill(0u, 64u, 53u, 17u); /* chunked pos_base > 0 + non-multiple-of-32 rows */
	if (g_fails != prev_fails) return;
	check_prefill(1u, 0u, 192u, 29u);
	if (g_fails != prev_fails) return;
	std::printf("[PASS] %s (len=64, 64+53, 192)\n", tag.c_str());
}

void test_all_flash_attn_prefill()
{
	for (uint32_t hd : {64u, 128u, 256u}) {
		test_flash_attn_prefill_case(hd, KvCacheType::F16,  KvCacheType::F16,  2000u + hd);
		test_flash_attn_prefill_case(hd, KvCacheType::Q8_0, KvCacheType::Q8_0, 2100u + hd);
		test_flash_attn_prefill_case(hd, KvCacheType::Q4_0, KvCacheType::Q4_0, 2200u + hd);
	}
}

/*
 * (c) DeltaNet decode (B=1, B=4, with & without history recording + commit_recurrent_slot)
 *     and chunked WY prefill across k_dim=32, 64, 128, and >128 fallback.
 */
void test_deltanet_case(uint32_t kd, uint32_t vd, bool test_chunk_prefill, uint32_t seed)
{
	const std::string tag = "deltanet_k" + std::to_string(kd) + "_v" + std::to_string(vd);

	HybridShape sh;
	sh.n_layers   = 2u;
	sh.d_model    = 128u;
	sh.d_ff       = 128u;
	sh.n_heads    = 4u;
	sh.n_kv_heads = 1u;
	sh.head_dim   = 64u;
	sh.ssm_kh     = 2u;
	sh.ssm_vh     = 4u;
	sh.ssm_kd     = kd;
	sh.ssm_vd     = vd;
	sh.max_seq    = 128u;
	sh.vocab      = 64u;
	sh.is_moe     = false;

	TempFile tf(tag);
	CHECK(write_hybrid_model(tf.path, sh, seed), tag + ": write_hybrid_model");

	std::unique_ptr<ModelStore> store;
	ModelConfig cfg;
	std::string err;
	CHECK(open_model_store(tf.path, store, &err) == 0 && store->parse_model_config(cfg, &err) == 0,
	      tag + ": open_model_store: " + err);

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, tag + ": create backends");
	CHECK(mtl->set_matmul_path(MatmulPath::Auto) == 0, tag + ": set_matmul_path");
	CHECK(cpu->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, tag + ": cpu load");
	CHECK(mtl->load_model(*store, cfg, 0u, cfg.n_layers, true, true) == 0, tag + ": mtl load");

	const KvPoolConfig kpc{sh.max_seq, 4u, 0u, KvCacheType::F16, KvCacheType::F16};
	CHECK(cpu->alloc_state_paged(kpc) == 0, tag + ": cpu alloc");
	CHECK(mtl->alloc_state_paged(kpc) == 0, tag + ": mtl alloc");
	const float prefill_tol = test_chunk_prefill ? 5.0e-3f : 1.0e-3f;
	const float tol         = 1.0e-3f;

	/* 1. Chunked prefill (when eligible) or step prefill on slot 0 */
	const uint32_t P = test_chunk_prefill ? 48u : 6u;
	auto p_toks = make_tokens(P, sh.vocab, 3u);
	CHECK(cpu->embed_tokens(p_toks.data(), P) == 0 && mtl->embed_tokens(p_toks.data(), P) == 0,
	      tag + ": prefill embed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, P) == 0, tag + ": cpu prefill");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, P) == 0, tag + ": mtl prefill");
	{
		std::vector<float> cl(P * sh.vocab), ml(P * sh.vocab);
		CHECK(cpu->final_norm_and_lm_head(P, false, cl.data()) == 0 &&
		      mtl->final_norm_and_lm_head(P, false, ml.data()) == 0, tag + ": prefill head");
		const float d = max_abs_diff(cl, ml);
		CHECK(d < prefill_tol, tag + ": prefill diff=" + std::to_string(d));
	}
	/* 2. B=1 decode without history recording */
	for (uint32_t s = 0u; s < 3u; s++) {
		const int32_t tok = static_cast<int32_t>(10u + s);
		const BatchItem bi{0u, P + s};
		std::vector<float> cl(sh.vocab), ml(sh.vocab);
		CHECK(cpu->embed_tokens(&tok, 1u) == 0, tag + ": cpu b1 embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, P + s, 1u) == 0, tag + ": cpu b1");
		CHECK(cpu->final_norm_and_lm_head(1u, true, cl.data()) == 0, tag + ": cpu b1 head");
		CHECK(mtl->run_decode_step_batched(&tok, &bi, 1u, nullptr, nullptr, ml.data()) == 0,
		      tag + ": mtl b1");
		const float d = max_abs_diff(cl, ml);
		CHECK(d < tol && argmax_vec(cl) == argmax_vec(ml),
		      tag + ": B=1 decode diff=" + std::to_string(d));
	}

	/* 3. Multi-token speculative verify WITH recurrent history recording + commit_recurrent_slot */
	CHECK(cpu->set_recurrent_history_mode(true, 6u) == 0, tag + ": cpu hist mode");
	CHECK(mtl->set_recurrent_history_mode(true, 6u) == 0, tag + ": mtl hist mode");
	const int32_t ver_toks[4] = {17, 19, 23, 29};
	CHECK(cpu->embed_tokens(ver_toks, 4u) == 0 && mtl->embed_tokens(ver_toks, 4u) == 0,
	      tag + ": hist embed");
	CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, P + 3u, 4u) == 0, tag + ": cpu hist verify");
	CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, P + 3u, 4u) == 0, tag + ": mtl hist verify");
	{
		std::vector<float> cl(4u * sh.vocab), ml(4u * sh.vocab);
		CHECK(cpu->final_norm_and_lm_head(4u, false, cl.data()) == 0 &&
		      mtl->final_norm_and_lm_head(4u, false, ml.data()) == 0, tag + ": hist head");
		const float d = max_abs_diff(cl, ml);
		CHECK(d < tol, tag + ": hist verify diff=" + std::to_string(d));
	}
	/* Commit slot index 1 (second of the 4 verified tokens) and disable history mode */
	CHECK(cpu->commit_recurrent_slot(1u) == 0 && mtl->commit_recurrent_slot(1u) == 0,
	      tag + ": commit_recurrent_slot");
	CHECK(cpu->set_recurrent_history_mode(false, 0u) == 0 &&
	      mtl->set_recurrent_history_mode(false, 0u) == 0, tag + ": disable hist");
	{
		const int32_t post_tok = 31;
		const uint32_t post_pos = P + 5u;
		std::vector<float> cl(sh.vocab), ml(sh.vocab);
		CHECK(cpu->embed_tokens(&post_tok, 1u) == 0 && mtl->embed_tokens(&post_tok, 1u) == 0,
		      tag + ": post-commit embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, post_pos, 1u) == 0, tag + ": cpu post");
		CHECK(mtl->run_layer_range_slot(0u, cfg.n_layers, 0u, post_pos, 1u) == 0, tag + ": mtl post");
		CHECK(cpu->final_norm_and_lm_head(1u, true, cl.data()) == 0 &&
		      mtl->final_norm_and_lm_head(1u, true, ml.data()) == 0, tag + ": post head");
		const float d = max_abs_diff(cl, ml);
		CHECK(d < tol, tag + ": post-commit diff=" + std::to_string(d));
	}

	/* 4. B=4 batched decode across slots 0..3 */
	for (uint32_t s = 1u; s < 4u; s++) {
		auto stoks = make_tokens(3u + s, sh.vocab, 10u + s);
		const uint32_t sn = static_cast<uint32_t>(stoks.size());
		CHECK(cpu->embed_tokens(stoks.data(), sn) == 0 && mtl->embed_tokens(stoks.data(), sn) == 0,
		      tag + ": slot prefill embed");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, s, 0u, sn) == 0 &&
		      mtl->run_layer_range_slot(0u, cfg.n_layers, s, 0u, sn) == 0, tag + ": slot prefill");
	}
	const int32_t b4_toks[4] = {41, 42, 43, 44};
	const BatchItem b4_items[4] = {
		{0u, P + 6u},
		{1u, 4u},
		{2u, 5u},
		{3u, 6u},
	};
	std::vector<float> cb4(4u * sh.vocab), mb4(4u * sh.vocab);
	CHECK(cpu->embed_tokens(b4_toks, 4u) == 0, tag + ": cpu b4 embed");
	CHECK(cpu->run_layer_range_batched(0u, cfg.n_layers, b4_items, 4u) == 0, tag + ": cpu b4 layers");
	CHECK(cpu->final_norm_and_lm_head(4u, false, cb4.data()) == 0, tag + ": cpu b4 head");
	CHECK(mtl->run_decode_step_batched(b4_toks, b4_items, 4u, nullptr, nullptr, mb4.data()) == 0,
	      tag + ": mtl b4 decode");
	const float d_b4 = max_abs_diff(cb4, mb4);
	CHECK(d_b4 < tol, tag + ": B=4 diff=" + std::to_string(d_b4));

	std::printf("[PASS] %s (prefill + B=1 + hist + B=4 diff=%.2e)\n", tag.c_str(), d_b4);
}

void test_all_deltanet()
{
	test_deltanet_case(64u,  64u,  true,  3001u); /* fixed <16u> reg-tile + chunked prefill */
	test_deltanet_case(128u, 128u, true,  3002u); /* fixed <32u> reg-tile + chunked prefill */
	test_deltanet_case(36u,  48u,  false, 3003u); /* general <=128 reg-tile */
	test_deltanet_case(160u, 160u, false, 3004u); /* >128 generic fallback */
}

/*
 * (d) E2E DualGpuEngine parity on dense, hybrid (+ --profile-ops DeltaNet bucket check),
 *     and MoE checkpoints across B=1 and B=4.
 */
struct EngineRun {
	std::vector<std::vector<int32_t>> seqs;
	JsonValue                         prof_json;
};

void run_engine_b1(const std::string &model_path,
		   ExecMode mode,
		   bool profile_ops,
		   uint32_t prompt_len,
		   uint32_t n_gen,
		   KvCacheType kv_k,
		   KvCacheType kv_v,
		   EngineRun &out)
{
	EngineOptions opts;
	opts.mode               = mode;
	opts.model_path         = model_path;
	opts.context_len        = 256u;
	opts.max_tokens         = n_gen;
	opts.temperature        = 0.0f;
	opts.seed               = 12345u;
	opts.prefix_cache_slots = 0u;
	opts.profile            = profile_ops;
	opts.profile_ops        = profile_ops;
	opts.kv_type_k          = kv_k;
	opts.kv_type_v          = kv_v;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init failed: " + err);

	GenerateRequest req;
	req.prompt_ids = make_tokens(prompt_len, 64u, 7u);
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
		   uint32_t n_gen,
		   KvCacheType kv_k,
		   KvCacheType kv_v,
		   EngineRun &out)
{
	EngineOptions opts;
	opts.mode               = mode;
	opts.model_path         = model_path;
	opts.context_len        = 256u;
	opts.max_tokens         = n_gen;
	opts.max_batch_size     = 4u;
	opts.temperature        = 0.0f;
	opts.seed               = 12345u;
	opts.prefix_cache_slots = 0u;
	opts.kv_type_k          = kv_k;
	opts.kv_type_v          = kv_v;

	DualGpuEngine eng;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "DualGpuEngine::init(B=4) failed: " + err);

	out.seqs.resize(4u);
	bool done_ok[4]{};
	for (uint32_t i = 0u; i < 4u; i++) {
		BatchSubmitItem item;
		item.req.prompt_ids  = make_tokens(20u + i * 16u, 64u, 3u + i);
		item.req.max_tokens  = n_gen;
		item.req.temperature = 0.0f;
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
	eng.shutdown();
}

void test_e2e_suite()
{
	const uint32_t n_gen = 6u;

	/* 1. Dense Qwen3 hd=128 r=4 with FlashAttention prompt_len=64 + Q8_0/Q4_0 KV */
	{
		DenseShape sh;
		sh.n_layers   = 2u;
		sh.n_heads    = 4u;
		sh.n_kv_heads = 1u;
		sh.head_dim   = 128u;
		sh.d_model    = 256u;
		sh.d_ff       = 128u;
		sh.max_seq    = 256u;
		sh.vocab      = 64u;
		sh.qwen3      = true;

		TempFile tf("e2e_dense");
		CHECK(write_dense_model(tf.path, sh, 4001u), "e2e dense write");

		const int prev_fails = g_fails;
		EngineRun cpu_b1, mtl_b1;
		run_engine_b1(tf.path, ExecMode::SingleCpu, false, 64u, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q4_0, cpu_b1);
		run_engine_b1(tf.path, ExecMode::SingleMetal, false, 64u, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q4_0, mtl_b1);
		if (g_fails != prev_fails) return;
		CHECK(mtl_b1.seqs[0] == cpu_b1.seqs[0], "e2e dense B=1 token mismatch");

		EngineRun cpu_b4, mtl_b4;
		run_engine_b4(tf.path, ExecMode::SingleCpu, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q4_0, cpu_b4);
		run_engine_b4(tf.path, ExecMode::SingleMetal, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q4_0, mtl_b4);
		if (g_fails != prev_fails) return;
		for (uint32_t i = 0u; i < 4u; i++)
			CHECK(mtl_b4.seqs[i] == cpu_b4.seqs[i], "e2e dense B=4 mismatch");

		std::printf("[PASS] e2e parity (dense hd=128 Q8_0/Q4_0): B=1 + B=4\n");
	}

	/* 2. Hybrid Qwen3.5 (DeltaNet k=128, v=128 + gated FullAttention) + --profile-ops bucket check */
	{
		HybridShape sh;
		sh.n_layers   = 2u;
		sh.d_model    = 256u;
		sh.d_ff       = 128u;
		sh.n_heads    = 4u;
		sh.n_kv_heads = 1u;
		sh.head_dim   = 64u;
		sh.ssm_kh     = 2u;
		sh.ssm_vh     = 2u;
		sh.ssm_kd     = 128u;
		sh.ssm_vd     = 128u;
		sh.max_seq    = 256u;
		sh.vocab      = 64u;
		sh.is_moe     = false;

		TempFile tf("e2e_hybrid");
		CHECK(write_hybrid_model(tf.path, sh, 4002u), "e2e hybrid write");

		const int prev_fails = g_fails;
		/* prompt_len=136 >= kSplitKMinSeq(128) exercises gated Split-K (has_output_gate=1) on decode */
		EngineRun cpu_b1, mtl_b1, mtl_ops;
		run_engine_b1(tf.path, ExecMode::SingleCpu, false, 136u, n_gen,
			      KvCacheType::F16, KvCacheType::F16, cpu_b1);
		run_engine_b1(tf.path, ExecMode::SingleMetal, false, 136u, n_gen,
			      KvCacheType::F16, KvCacheType::F16, mtl_b1);
		run_engine_b1(tf.path, ExecMode::SingleMetal, true, 136u, n_gen,
			      KvCacheType::F16, KvCacheType::F16, mtl_ops);
		if (g_fails != prev_fails) return;
		CHECK(mtl_b1.seqs[0] == cpu_b1.seqs[0], "e2e hybrid B=1 token mismatch");
		CHECK(mtl_ops.seqs[0] == cpu_b1.seqs[0], "e2e hybrid --profile-ops token mismatch");
		const JsonValue *m = mtl_ops.prof_json.find("metal");
		if (m != nullptr && m->find("op_timing_available")->as_bool()) {
			const JsonValue *dec = mtl_ops.prof_json.find("op_buckets_decode");
			CHECK(dec != nullptr, "op_buckets_decode missing");
			CHECK(dec->find("attn_qkv_proj_ms")->as_double() > 0.0,
			      "hybrid op_buckets_decode.attn_qkv_proj_ms must be > 0");
			CHECK(dec->find("attn_core_ms")->as_double() > 0.0,
			      "hybrid op_buckets_decode.attn_core_ms must be > 0");
			CHECK(dec->find("attn_out_proj_ms")->as_double() > 0.0,
			      "hybrid op_buckets_decode.attn_out_proj_ms must be > 0");
		}

		/* Pure 1-layer LinearAttention (zero FullAttention layers) isolates DeltaNet perf_mark buckets */
		{
			HybridShape lin_sh = sh;
			lin_sh.n_layers = 1u;
			TempFile lin_tf("e2e_deltanet_ops");
			CHECK(write_hybrid_model(lin_tf.path, lin_sh, 4004u), "e2e deltanet ops write");
			EngineRun lin_ops;
			run_engine_b1(lin_tf.path, ExecMode::SingleMetal, true, 32u, n_gen,
				      KvCacheType::F16, KvCacheType::F16, lin_ops);
			if (g_fails != prev_fails) return;
			const JsonValue *lm = lin_ops.prof_json.find("metal");
			if (lm != nullptr && lm->find("op_timing_available")->as_bool()) {
				const JsonValue *dec = lin_ops.prof_json.find("op_buckets_decode");
				CHECK(dec != nullptr, "deltanet-only op_buckets_decode missing");
				CHECK(dec->find("attn_qkv_proj_ms")->as_double() > 0.0,
				      "deltanet-only op_buckets_decode.attn_qkv_proj_ms must be > 0");
				CHECK(dec->find("attn_core_ms")->as_double() > 0.0,
				      "deltanet-only op_buckets_decode.attn_core_ms must be > 0");
				CHECK(dec->find("attn_out_proj_ms")->as_double() > 0.0,
				      "deltanet-only op_buckets_decode.attn_out_proj_ms must be > 0");
			}
		}

		EngineRun cpu_b4, mtl_b4;
		run_engine_b4(tf.path, ExecMode::SingleCpu, n_gen,
			      KvCacheType::F16, KvCacheType::F16, cpu_b4);
		run_engine_b4(tf.path, ExecMode::SingleMetal, n_gen,
			      KvCacheType::F16, KvCacheType::F16, mtl_b4);
		if (g_fails != prev_fails) return;
		for (uint32_t i = 0u; i < 4u; i++)
			CHECK(mtl_b4.seqs[i] == cpu_b4.seqs[i], "e2e hybrid B=4 mismatch");
		std::printf("[PASS] e2e parity (hybrid qwen35 k128/v128): B=1 + B=4 + --profile-ops\n");
	}

	/* 3. Hybrid MoE Qwen3.5-MoE */
	{
		HybridShape sh;
		sh.n_layers   = 2u;
		sh.d_model    = 128u;
		sh.n_heads    = 4u;
		sh.n_kv_heads = 1u;
		sh.head_dim   = 64u;
		sh.ssm_kh     = 2u;
		sh.ssm_vh     = 2u;
		sh.ssm_kd     = 64u;
		sh.ssm_vd     = 64u;
		sh.max_seq    = 256u;
		sh.vocab      = 64u;
		sh.is_moe     = true;

		TempFile tf("e2e_moe");
		CHECK(write_hybrid_model(tf.path, sh, 4003u), "e2e moe write");

		const int prev_fails = g_fails;
		EngineRun cpu_b1, mtl_b1;
		run_engine_b1(tf.path, ExecMode::SingleCpu, false, 48u, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q8_0, cpu_b1);
		run_engine_b1(tf.path, ExecMode::SingleMetal, false, 48u, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q8_0, mtl_b1);
		if (g_fails != prev_fails) return;
		CHECK(mtl_b1.seqs[0] == cpu_b1.seqs[0], "e2e moe B=1 token mismatch");

		EngineRun cpu_b4, mtl_b4;
		run_engine_b4(tf.path, ExecMode::SingleCpu, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q8_0, cpu_b4);
		run_engine_b4(tf.path, ExecMode::SingleMetal, n_gen,
			      KvCacheType::Q8_0, KvCacheType::Q8_0, mtl_b4);
		if (g_fails != prev_fails) return;
		for (uint32_t i = 0u; i < 4u; i++)
			CHECK(mtl_b4.seqs[i] == cpu_b4.seqs[i], "e2e moe B=4 mismatch");
		std::printf("[PASS] e2e parity (moe qwen35moe Q8_0): B=1 + B=4\n");
	}
}

} /* namespace */

int main()
{
	test_all_paged_gqa_decode();
	test_all_flash_attn_prefill();
	test_all_deltanet();
	test_e2e_suite();

	if (g_fails != 0) {
		std::fprintf(stderr, "[FAIL] test_engine_ring3_metal: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_ring3_metal\n");
	return 0;
}
