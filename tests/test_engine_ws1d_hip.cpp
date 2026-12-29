/*
 * Cinder: tests/test_engine_ws1d_hip.cpp
 *
 * Live AMD R9700 (gfx1201) HIP 7 parity tests for WS-1D against the FP32 CPU reference oracle:
 *   1. MiniMax-M2 (ArchKind::MiniMaxM2): full-dim QK-norm, partial NeoX RoPE,
 *      sigmoid + e_score_correction_bias MoE routing (noaux_tc), prefill +
 *      eager/HIP-Graph decode + PrefixCache (RAM & .cpx SSD) + ExpertSplit.
 *   2. Cohere Command-R (ArchKind::Cohere): no-bias LayerNorm, per-head 2D-weight
 *      LayerNorm QK-norm, interleaved RoPE, parallel attention + SwiGLU MLP
 *      (no ffn_norm), tied embeddings, logit_scale, extract_last_hidden,
 *      project_hidden_to_logits, HeadScreen top-k parity, HIP Graph capture.
 *   3. Cohere Command-A (cohere2): hybrid SWA + RoPE vs. full attention + NoPE
 *      across pos > sliding_window, LayerSplit, and HIP Graph capture.
 *
 * Skips with exit 0 when no live R9700 HIP device is attached unless CINDER_REQUIRE_HIP=1.
 */

#include "backend/common/backend.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

namespace
{

int g_failures = 0;

void check_impl(bool cond, const std::string &msg, const char *file, int line)
{
	if (!cond) {
		std::fprintf(stderr, "[FAIL] %s:%d: %s\n", file, line, msg.c_str());
		g_failures++;
	}
}

#define CHECK(cond, msg) check_impl((cond), (msg), __FILE__, __LINE__)

struct ScopedGraphEnv {
	bool had = false;
	std::string prev;
	explicit ScopedGraphEnv(const char *val)
	{
		if (const char *cur = std::getenv("CINDER_NO_HIP_GRAPH")) {
			had = true;
			prev = cur;
		}
		if (val)
			::setenv("CINDER_NO_HIP_GRAPH", val, 1);
		else
			::unsetenv("CINDER_NO_HIP_GRAPH");
	}
	~ScopedGraphEnv()
	{
		if (had)
			::setenv("CINDER_NO_HIP_GRAPH", prev.c_str(), 1);
		else
			::unsetenv("CINDER_NO_HIP_GRAPH");
	}
};

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		static uint64_t seq = 0u;
		path = fs::temp_directory_path() /
		       ("cinder_ws1d_hip_" + std::string(tag) + "_" + std::to_string(::getpid()) +
		        "_" + std::to_string(seq++));
		fs::remove_all(path);
		fs::create_directories(path);
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.10f)
{
	std::vector<float> out(n);
	uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) << 17);
	for (size_t i = 0u; i < n; i++) {
		st ^= st >> 12;
		st ^= st << 25;
		st ^= st >> 27;
		const uint64_t r = st * 2685821657736338717ULL;
		const float u = static_cast<float>((r >> 40) & 0xFFFFFFu) / 16777216.0f;
		out[i] = (u * 2.0f - 1.0f) * scale;
	}
	return out;
}

std::vector<float> det_pos_weights(size_t n, uint32_t seed, float lo = 0.7f, float hi = 1.3f)
{
	std::vector<float> v = det_weights(n, seed, 1.0f);
	for (float &x : v)
		x = lo + (x * 0.5f + 0.5f) * (hi - lo);
	return v;
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9f;
	float m = 0.0f;
	for (size_t i = 0u; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

std::unique_ptr<ComputeBackend> make_hip()
{
	const char *hip_lib = std::getenv("CINDER_HIP_LIB");
	const char *hsaco = std::getenv("CINDER_HSACO");
	return create_hip_backend(hip_lib ? hip_lib : "", hsaco ? hsaco : "");
}

class MiniGgufWriter
{
public:
	struct Kv {
		std::string key;
		uint32_t type = 0u;
		std::vector<uint8_t> payload;
	};
	struct Tensor {
		std::string name;
		std::vector<uint64_t> dims;
		uint32_t ggml_type = 0u;
		std::vector<uint8_t> data;
	};

	static void push_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++)
			b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
	}
	static void push_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0u;
		std::memcpy(&u, &v, 4u);
		push_u32(b, u);
	}
	static void push_str(std::vector<uint8_t> &b, const std::string &s)
	{
		push_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_string(const std::string &k, const std::string &v)
	{
		Kv kv{k, 8u, {}};
		push_str(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		Kv kv{k, 4u, {}};
		push_u32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_f32(const std::string &k, float v)
	{
		Kv kv{k, 6u, {}};
		push_f32(kv.payload, v);
		kvs_.push_back(std::move(kv));
	}
	void add_str_array(const std::string &k, const std::vector<std::string> &vals)
	{
		Kv kv{k, 9u, {}};
		push_u32(kv.payload, 8u);
		push_u64(kv.payload, vals.size());
		for (const auto &s : vals)
			push_str(kv.payload, s);
		kvs_.push_back(std::move(kv));
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims,
	                    const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.ggml_type = 0u; /* F32 */
		t.data.resize(vals.size() * sizeof(float));
		std::memcpy(t.data.data(), vals.data(), t.data.size());
		tensors_.push_back(std::move(t));
	}

	bool write(const fs::path &path) const
	{
		std::vector<uint8_t> hdr;
		hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
		push_u32(hdr, 3u);
		push_u64(hdr, tensors_.size());
		push_u64(hdr, kvs_.size());
		for (const auto &kv : kvs_) {
			push_str(hdr, kv.key);
			push_u32(hdr, kv.type);
			hdr.insert(hdr.end(), kv.payload.begin(), kv.payload.end());
		}

		constexpr uint64_t kAlign = 32u;
		std::vector<uint64_t> offsets(tensors_.size(), 0u);
		uint64_t cur = 0u;
		for (size_t i = 0u; i < tensors_.size(); i++) {
			cur = (cur + kAlign - 1u) & ~(kAlign - 1u);
			offsets[i] = cur;
			cur += tensors_[i].data.size();
		}
		for (size_t i = 0u; i < tensors_.size(); i++) {
			const auto &t = tensors_[i];
			push_str(hdr, t.name);
			push_u32(hdr, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims)
				push_u64(hdr, d);
			push_u32(hdr, t.ggml_type);
			push_u64(hdr, offsets[i]);
		}
		while ((hdr.size() % kAlign) != 0u)
			hdr.push_back(0u);

		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(hdr.data()),
		        static_cast<std::streamsize>(hdr.size()));
		uint64_t written = 0u;
		for (size_t i = 0u; i < tensors_.size(); i++) {
			while (written < offsets[i]) {
				char z = 0;
				f.write(&z, 1);
				written++;
			}
			f.write(reinterpret_cast<const char *>(tensors_[i].data.data()),
			        static_cast<std::streamsize>(tensors_[i].data.size()));
			written += tensors_[i].data.size();
		}
		return static_cast<bool>(f);
	}

private:
	std::vector<Kv> kvs_;
	std::vector<Tensor> tensors_;
};

void add_basic_gguf_vocab(MiniGgufWriter &g, uint32_t vocab_size)
{
	std::vector<std::string> toks;
	toks.reserve(vocab_size);
	for (uint32_t i = 0u; i < vocab_size; ++i) {
		if (i == 0u)
			toks.push_back("<bos>");
		else if (i == 1u)
			toks.push_back("<eos>");
		else
			toks.push_back("t" + std::to_string(i));
	}
	g.add_string("tokenizer.ggml.model", "gpt2");
	g.add_str_array("tokenizer.ggml.tokens", toks);
	g.add_u32("tokenizer.ggml.bos_token_id", 0u);
	g.add_u32("tokenizer.ggml.eos_token_id", 1u);
}

int load_and_alloc(ComputeBackend &b, const ModelStore &store, const ModelConfig &cfg,
                   uint32_t max_seq, uint32_t max_slots, uint32_t chunk, KvCacheType kv)
{
	int rc = b.load_model(store, cfg, 0u, cfg.n_layers, true, true);
	if (rc != 0)
		return rc;
	KvPoolConfig pc{};
	pc.max_slots = max_slots;
	pc.max_seq_len = max_seq;
	pc.kv_type_k = kv;
	pc.kv_type_v = kv;
	pc.prefill_chunk = chunk;
	return b.alloc_state_paged(pc);
}

int run_prefill_and_decode(ComputeBackend &b, const ModelConfig &cfg,
                           const std::vector<int32_t> &prefill_toks,
                           const std::vector<int32_t> &decode_toks,
                           std::vector<float> &prefill_logits, std::vector<float> &decode_logits,
                           std::vector<float> *last_hidden = nullptr)
{
	const uint32_t np = static_cast<uint32_t>(prefill_toks.size());
	std::vector<BatchItem> items(np);
	for (uint32_t i = 0u; i < np; i++)
		items[i] = BatchItem{0u, i};
	int rc = b.reserve_batch_kv_blocks(items.data(), np);
	if (rc != 0)
		return rc;
	rc = b.embed_tokens(prefill_toks.data(), np);
	if (rc != 0)
		return rc;
	rc = b.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, np);
	if (rc != 0)
		return rc;
	prefill_logits.resize(cfg.vocab_size);
	rc = b.final_norm_and_lm_head(np, true, prefill_logits.data());
	if (rc != 0)
		return rc;

	uint32_t pos = np;
	for (size_t i = 0u; i < decode_toks.size(); i++) {
		BatchItem di{0u, pos};
		rc = b.reserve_batch_kv_blocks(&di, 1u);
		if (rc != 0)
			return rc;
		rc = b.embed_tokens(&decode_toks[i], 1u);
		if (rc != 0)
			return rc;
		rc = b.run_layer_range_slot(0u, cfg.n_layers, 0u, pos, 1u);
		if (rc != 0)
			return rc;
		pos++;
	}
	if (last_hidden) {
		last_hidden->resize(cfg.d_model);
		rc = b.extract_last_hidden(1u, last_hidden->data());
		if (rc != 0)
			return rc;
	}
	decode_logits.resize(cfg.vocab_size);
	return b.final_norm_and_lm_head(1u, true, decode_logits.data());
}

int run_two_slot_batched_decode(ComputeBackend &b, const ModelConfig &cfg,
                                const std::vector<int32_t> &slot0_prefill,
                                const std::vector<int32_t> &slot1_prefill,
                                const std::vector<std::pair<int32_t, int32_t>> &batched_steps,
                                std::vector<float> &batched_logits)
{
	auto prefill_slot = [&](uint32_t slot, const std::vector<int32_t> &toks) -> int {
		const uint32_t np = static_cast<uint32_t>(toks.size());
		std::vector<BatchItem> items(np);
		for (uint32_t i = 0u; i < np; i++)
			items[i] = BatchItem{slot, i};
		int rc = b.reserve_batch_kv_blocks(items.data(), np);
		if (rc != 0)
			return rc;
		rc = b.embed_tokens(toks.data(), np);
		if (rc != 0)
			return rc;
		return b.run_layer_range_slot(0u, cfg.n_layers, slot, 0u, np);
	};

	int rc = prefill_slot(0u, slot0_prefill);
	if (rc != 0)
		return rc;
	rc = prefill_slot(1u, slot1_prefill);
	if (rc != 0)
		return rc;

	uint32_t pos0 = static_cast<uint32_t>(slot0_prefill.size());
	uint32_t pos1 = static_cast<uint32_t>(slot1_prefill.size());
	for (const auto &step : batched_steps) {
		const BatchItem items[2] = {{0u, pos0}, {1u, pos1}};
		const int32_t toks[2] = {step.first, step.second};
		rc = b.reserve_batch_kv_blocks(items, 2u);
		if (rc != 0)
			return rc;
		rc = b.embed_tokens(toks, 2u);
		if (rc != 0)
			return rc;
		rc = b.run_layer_range_batched(0u, cfg.n_layers, items, 2u);
		if (rc != 0)
			return rc;
		pos0++;
		pos1++;
	}

	batched_logits.resize(2u * static_cast<size_t>(cfg.vocab_size));
	return b.final_norm_and_lm_head(2u, false, batched_logits.data());
}

/* -------------------------------------------------------------------------- */
/* Test 1: MiniMax-M2 (full-dim QK-norm, partial NeoX RoPE, noaux_tc MoE,     */
/*         HIP Graph capture, PrefixCache, ExpertSplit)                       */
/* -------------------------------------------------------------------------- */

void write_minimax_gguf(const fs::path &path, uint32_t vocab, uint32_t n_layers, uint32_t d_model,
                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                        uint32_t rotary_dim, uint32_t n_experts, uint32_t top_k, uint32_t d_ff_exp)
{
	MiniGgufWriter g;
	g.add_string("general.architecture", "minimax-m2");
	g.add_string("general.name", "minimax-m2-hip-test");
	g.add_u32("minimax-m2.block_count", n_layers);
	g.add_u32("minimax-m2.embedding_length", d_model);
	g.add_u32("minimax-m2.context_length", 128u);
	g.add_u32("minimax-m2.attention.head_count", n_heads);
	g.add_u32("minimax-m2.attention.head_count_kv", n_kv_heads);
	g.add_u32("minimax-m2.attention.key_length", head_dim);
	g.add_u32("minimax-m2.attention.value_length", head_dim);
	g.add_u32("minimax-m2.rope.dimension_count", rotary_dim);
	g.add_f32("minimax-m2.rope.freq_base", 5000000.0f);
	g.add_f32("minimax-m2.attention.layer_norm_rms_epsilon", 1e-6f);
	g.add_u32("minimax-m2.expert_count", n_experts);
	g.add_u32("minimax-m2.expert_used_count", top_k);
	g.add_u32("minimax-m2.expert_feed_forward_length", d_ff_exp);
	add_basic_gguf_vocab(g, vocab);

	const uint32_t q_dim = n_heads * head_dim;
	const uint32_t kv_dim = n_kv_heads * head_dim;
	g.add_f32_tensor("token_embd.weight", {d_model, vocab},
	                 det_weights(static_cast<size_t>(vocab) * d_model, 1001u, 0.10f));
	g.add_f32_tensor("output_norm.weight", {d_model}, det_pos_weights(d_model, 1002u));
	g.add_f32_tensor("output.weight", {d_model, vocab},
	                 det_weights(static_cast<size_t>(vocab) * d_model, 1003u, 0.08f));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const uint32_t ls = 1100u + l * 100u;
		const std::string bp = "blk." + std::to_string(l) + ".";
		g.add_f32_tensor(bp + "attn_norm.weight", {d_model},
		                 det_pos_weights(d_model, ls + 1u));
		g.add_f32_tensor(bp + "ffn_norm.weight", {d_model},
		                 det_pos_weights(d_model, ls + 2u));
		g.add_f32_tensor(bp + "attn_q.weight", {d_model, q_dim},
		                 det_weights(static_cast<size_t>(q_dim) * d_model, ls + 3u, 0.06f));
		g.add_f32_tensor(
			bp + "attn_k.weight", {d_model, kv_dim},
			det_weights(static_cast<size_t>(kv_dim) * d_model, ls + 4u, 0.06f));
		g.add_f32_tensor(
			bp + "attn_v.weight", {d_model, kv_dim},
			det_weights(static_cast<size_t>(kv_dim) * d_model, ls + 5u, 0.06f));
		g.add_f32_tensor(bp + "attn_output.weight", {q_dim, d_model},
		                 det_weights(static_cast<size_t>(d_model) * q_dim, ls + 6u, 0.06f));
		g.add_f32_tensor(bp + "attn_q_norm.weight", {q_dim},
		                 det_pos_weights(q_dim, ls + 7u));
		g.add_f32_tensor(bp + "attn_k_norm.weight", {kv_dim},
		                 det_pos_weights(kv_dim, ls + 8u));
		g.add_f32_tensor(
			bp + "ffn_gate_inp.weight", {d_model, n_experts},
			det_weights(static_cast<size_t>(n_experts) * d_model, ls + 9u, 0.15f));
		g.add_f32_tensor(bp + "exp_probs_b.bias", {n_experts},
		                 det_weights(n_experts, ls + 10u, 0.25f));
		g.add_f32_tensor(bp + "ffn_gate_exps.weight", {d_model, d_ff_exp, n_experts},
		                 det_weights(static_cast<size_t>(n_experts) * d_ff_exp * d_model,
		                             ls + 11u, 0.05f));
		g.add_f32_tensor(bp + "ffn_up_exps.weight", {d_model, d_ff_exp, n_experts},
		                 det_weights(static_cast<size_t>(n_experts) * d_ff_exp * d_model,
		                             ls + 12u, 0.05f));
		g.add_f32_tensor(bp + "ffn_down_exps.weight", {d_ff_exp, d_model, n_experts},
		                 det_weights(static_cast<size_t>(n_experts) * d_model * d_ff_exp,
		                             ls + 13u, 0.05f));
	}
	CHECK(g.write(path), "write MiniMax-M2 GGUF");
}

void test_minimax_m2_hip()
{
	TempDir dir("minimax");
	const fs::path gguf_path = dir.path / "minimax_m2.gguf";
	const uint32_t vocab = 64u, n_layers = 2u, d_model = 64u;
	const uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 16u, rotary_dim = 8u;
	const uint32_t n_experts = 8u, top_k = 2u, d_ff_exp = 32u;
	write_minimax_gguf(gguf_path, vocab, n_layers, d_model, n_heads, n_kv_heads, head_dim,
	                   rotary_dim, n_experts, top_k, d_ff_exp);

	std::unique_ptr<ModelStore> store;
	std::string err;
	ModelConfig cfg{};
	CHECK(open_model_store(gguf_path.string(), store, &err) == 0 && store,
	      "open MiniMax-M2 GGUF: " + err);
	if (!store)
		return;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse MiniMax-M2 cfg: " + err);
	CHECK(cfg.arch == ArchKind::MiniMaxM2 && cfg.qk_norm_full_dim && cfg.uses_noaux_tc_router(),
	      "MiniMax-M2 flags parsed");

	const std::vector<int32_t> prefill_toks = {3, 7, 12, 19, 25, 31};
	const std::vector<int32_t> decode_toks = {4, 15, 28, 41};

	auto cpu = create_cpu_backend();
	CHECK(cpu && load_and_alloc(*cpu, *store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
	      "CPU load MiniMax-M2");
	std::vector<float> cpu_prefill, cpu_decode, cpu_hidden;
	CHECK(run_prefill_and_decode(*cpu, cfg, prefill_toks, decode_toks, cpu_prefill, cpu_decode,
	                             &cpu_hidden) == 0,
	      "CPU run MiniMax-M2");

	for (bool graphs : {false, true}) {
		ScopedGraphEnv graph_env(graphs ? nullptr : "1");
		auto hip = make_hip();
		CHECK(hip != nullptr, "create HIP backend for MiniMax-M2");
		if (!hip)
			continue;
		hip->set_hip_graph_enabled(graphs);
		CHECK(load_and_alloc(*hip, *store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
		      "HIP load MiniMax-M2");
		std::vector<float> hip_prefill, hip_decode, hip_hidden;
		CHECK(run_prefill_and_decode(*hip, cfg, prefill_toks, decode_toks, hip_prefill,
		                             hip_decode, &hip_hidden) == 0,
		      "HIP run MiniMax-M2");
		const float ep = max_abs_diff(hip_prefill, cpu_prefill);
		const float ed = max_abs_diff(hip_decode, cpu_decode);
		const float eh = max_abs_diff(hip_hidden, cpu_hidden);
		CHECK(ep < 1e-3f, std::string("MiniMax-M2 prefill parity (graphs=") +
		                          (graphs ? "1" : "0") + ", diff=" + std::to_string(ep) +
		                          ")");
		CHECK(ed < 1e-3f, std::string("MiniMax-M2 decode parity (graphs=") +
		                          (graphs ? "1" : "0") + ", diff=" + std::to_string(ed) +
		                          ")");
		CHECK(eh < 1e-3f, std::string("MiniMax-M2 extract_last_hidden parity (diff=") +
		                          std::to_string(eh) + ")");
	}

	/* 2-slot batched decode parity (distinct sequence positions) */
	{
		const std::vector<int32_t> s0 = {3, 7, 15, 29};
		const std::vector<int32_t> s1 = {11, 41};
		const std::vector<std::pair<int32_t, int32_t>> steps = {{5, 19}, {31, 47}};
		auto cpu_b = create_cpu_backend();
		auto hip_b = make_hip();
		CHECK(cpu_b && hip_b, "create CPU/HIP backends for MiniMax-M2 batched parity");
		if (cpu_b && hip_b) {
			CHECK(load_and_alloc(*cpu_b, *store, cfg, 128u, 2u, 16u,
			                     KvCacheType::F16) == 0,
			      "CPU load MiniMax-M2 batched");
			CHECK(load_and_alloc(*hip_b, *store, cfg, 128u, 2u, 16u,
			                     KvCacheType::F16) == 0,
			      "HIP load MiniMax-M2 batched");
			std::vector<float> cpu_bl, hip_bl;
			CHECK(run_two_slot_batched_decode(*cpu_b, cfg, s0, s1, steps, cpu_bl) == 0,
			      "CPU run MiniMax-M2 2-slot batched");
			CHECK(run_two_slot_batched_decode(*hip_b, cfg, s0, s1, steps, hip_bl) == 0,
			      "HIP run MiniMax-M2 2-slot batched");
			const float eb = max_abs_diff(hip_bl, cpu_bl);
			CHECK(eb < 1e-3f, "MiniMax-M2 2-slot batched decode parity (diff=" +
			                          std::to_string(eb) + ")");
		}
	}

	/* DualGpuEngine: SingleHip (with HIP Graph) + PrefixCache (RAM & SSD) + ExpertSplit */
	std::vector<int32_t> p1(24u), p2(24u), p3(24u);
	for (size_t i = 0u; i < 24u; i++)
		p1[i] = static_cast<int32_t>(3u + (i * 5u + 1u) % (vocab - 3u));
	p2 = p1;
	p3 = p1;
	for (size_t i = 16u; i < 24u; i++) {
		p2[i] = static_cast<int32_t>(3u + (i * 7u + 3u) % (vocab - 3u));
		p3[i] = static_cast<int32_t>(3u + (i * 11u + 2u) % (vocab - 3u));
	}

	EngineOptions cpu_opts{};
	cpu_opts.model_path = gguf_path.string();
	cpu_opts.mode = ExecMode::SingleCpu;
	cpu_opts.context_len = 128u;
	cpu_opts.prefill_chunk = 16u;
	cpu_opts.temperature = 0.0f;

	RunStats cpu_p1, cpu_p2, cpu_p3;
	{
		DualGpuEngine eng;
		CHECK(eng.init(cpu_opts, &err) == 0 &&
		              eng.generate(p1, 4u, cpu_p1, nullptr, &err) == 0 &&
		              eng.generate(p2, 4u, cpu_p2, nullptr, &err) == 0 &&
		              eng.generate(p3, 4u, cpu_p3, nullptr, &err) == 0,
		      "MiniMax-M2 DualGpuEngine CPU baseline: " + err);
	}

	{
		const fs::path cache_dir = dir.path / "hip_cpx_cache";
		EngineOptions hip_opts = cpu_opts;
		hip_opts.mode = ExecMode::SingleHip;
		hip_opts.enable_hip_graph = true;
		hip_opts.prefix_cache_slots = 4u;
		hip_opts.prefix_cache_disk_mb = 32u;
		hip_opts.prefix_cache_dir = cache_dir.string();

		{
			DualGpuEngine eng1;
			CHECK(eng1.init(hip_opts, &err) == 0,
			      "MiniMax-M2 SingleHip PrefixCache init: " + err);
			GenerateRequest req1{};
			req1.prompt_ids = p1;
			req1.max_tokens = 4u;
			req1.prefix_checkpoint_pos = 16u;
			RunStats st1, st_ram;
			CHECK(eng1.generate(req1, st1, nullptr, &err) == 0,
			      "MiniMax-M2 SingleHip cold p1: " + err);
			CHECK(st1.generated_ids == cpu_p1.generated_ids,
			      "MiniMax-M2 SingleHip tokens match CPU");
			CHECK(eng1.generate(p2, 4u, st_ram, nullptr, &err) == 0,
			      "MiniMax-M2 SingleHip RAM hit p2: " + err);
			CHECK(st_ram.prefix_cache_hit && st_ram.cached_prompt_tokens == 16u,
			      "MiniMax-M2 SingleHip RAM prefix cache hit 16 tokens");
			CHECK(st_ram.generated_ids == cpu_p2.generated_ids,
			      "MiniMax-M2 SingleHip RAM prefix cache hit matches CPU");
		}
		{
			DualGpuEngine eng2;
			CHECK(eng2.init(hip_opts, &err) == 0,
			      "MiniMax-M2 SingleHip SSD PrefixCache init: " + err);
			RunStats st_ssd;
			CHECK(eng2.generate(p3, 4u, st_ssd, nullptr, &err) == 0,
			      "MiniMax-M2 SingleHip SSD hit p3: " + err);
			CHECK(st_ssd.prefix_cache_hit && st_ssd.cached_prompt_tokens == 16u,
			      "MiniMax-M2 SingleHip .cpx SSD prefix cache hit 16 tokens");
			CHECK(st_ssd.generated_ids == cpu_p3.generated_ids,
			      "MiniMax-M2 SingleHip .cpx SSD prefix cache hit matches CPU");
		}
	}

	/* ExpertSplit: both Hip(primary)+Cpu(worker) and Cpu(primary)+Hip(worker) */
	for (bool hip_primary : {true, false}) {
		EngineOptions es = cpu_opts;
		es.mode = ExecMode::ExpertSplit;
		es.first_gpu = hip_primary ? GpuChoice::Hip : GpuChoice::Cpu;
		es.second_gpu = hip_primary ? GpuChoice::Cpu : GpuChoice::Hip;
		es.expert_ratio = 0.5f;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(es, &err) == 0 && eng.generate(p1, 4u, st, nullptr, &err) == 0,
		      std::string("MiniMax-M2 ExpertSplit (hip_primary=") +
		              (hip_primary ? "1" : "0") + "): " + err);
		CHECK(st.generated_ids == cpu_p1.generated_ids,
		      std::string("MiniMax-M2 ExpertSplit matches CPU (hip_primary=") +
		              (hip_primary ? "1" : "0") + ")");
	}
}

/* -------------------------------------------------------------------------- */
/* Test 2: Cohere Command-R (2D QK-LN, parallel attn+FFN, logit_scale,        */
/*         tied embeddings, HeadScreen parity, project_hidden_to_logits)      */
/* -------------------------------------------------------------------------- */

void write_command_r_gguf(const fs::path &path, uint32_t vocab, uint32_t n_layers, uint32_t d_model,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t d_ff,
                          float logit_scale)
{
	MiniGgufWriter g;
	g.add_string("general.architecture", "command-r");
	g.add_string("general.name", "command-r-hip-test");
	g.add_u32("command-r.block_count", n_layers);
	g.add_u32("command-r.embedding_length", d_model);
	g.add_u32("command-r.feed_forward_length", d_ff);
	g.add_u32("command-r.context_length", 128u);
	g.add_u32("command-r.attention.head_count", n_heads);
	g.add_u32("command-r.attention.head_count_kv", n_kv_heads);
	g.add_u32("command-r.attention.key_length", head_dim);
	g.add_u32("command-r.attention.value_length", head_dim);
	g.add_u32("command-r.rope.dimension_count", head_dim);
	g.add_f32("command-r.rope.freq_base", 500000.0f);
	g.add_f32("command-r.attention.layer_norm_epsilon", 1e-5f);
	g.add_f32("command-r.logit_scale", logit_scale);
	add_basic_gguf_vocab(g, vocab);

	const uint32_t q_dim = n_heads * head_dim;
	const uint32_t kv_dim = n_kv_heads * head_dim;
	/* Tied embeddings: no output.weight */
	g.add_f32_tensor("token_embd.weight", {d_model, vocab},
	                 det_weights(static_cast<size_t>(vocab) * d_model, 2001u, 0.12f));
	g.add_f32_tensor("output_norm.weight", {d_model}, det_pos_weights(d_model, 2002u));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const uint32_t ls = 2100u + l * 100u;
		const std::string bp = "blk." + std::to_string(l) + ".";
		g.add_f32_tensor(bp + "attn_norm.weight", {d_model},
		                 det_pos_weights(d_model, ls + 1u));
		/* Deliberately NO ffn_norm.weight (parallel_attn_ffn) */
		g.add_f32_tensor(bp + "attn_q.weight", {d_model, q_dim},
		                 det_weights(static_cast<size_t>(q_dim) * d_model, ls + 2u, 0.06f));
		g.add_f32_tensor(
			bp + "attn_k.weight", {d_model, kv_dim},
			det_weights(static_cast<size_t>(kv_dim) * d_model, ls + 3u, 0.06f));
		g.add_f32_tensor(
			bp + "attn_v.weight", {d_model, kv_dim},
			det_weights(static_cast<size_t>(kv_dim) * d_model, ls + 4u, 0.06f));
		g.add_f32_tensor(bp + "attn_output.weight", {q_dim, d_model},
		                 det_weights(static_cast<size_t>(d_model) * q_dim, ls + 5u, 0.06f));
		g.add_f32_tensor(bp + "attn_q_norm.weight", {head_dim, n_heads},
		                 det_pos_weights(q_dim, ls + 6u));
		g.add_f32_tensor(bp + "attn_k_norm.weight", {head_dim, n_kv_heads},
		                 det_pos_weights(kv_dim, ls + 7u));
		g.add_f32_tensor(bp + "ffn_gate.weight", {d_model, d_ff},
		                 det_weights(static_cast<size_t>(d_ff) * d_model, ls + 8u, 0.06f));
		g.add_f32_tensor(bp + "ffn_up.weight", {d_model, d_ff},
		                 det_weights(static_cast<size_t>(d_ff) * d_model, ls + 9u, 0.06f));
		g.add_f32_tensor(bp + "ffn_down.weight", {d_ff, d_model},
		                 det_weights(static_cast<size_t>(d_model) * d_ff, ls + 10u, 0.06f));
	}
	CHECK(g.write(path), "write Command-R GGUF");
}

void test_command_r_hip()
{
	TempDir dir("command_r");
	const fs::path gguf_path = dir.path / "command_r.gguf";
	/* d_model=128 and vocab=4096 exercise HeadScreen 4-bit + 2-bit refine + logit_scale. */
	const uint32_t vocab = 4096u, n_layers = 2u, d_model = 128u;
	const uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 32u, d_ff = 192u;
	const float logit_scale = 0.0625f;
	write_command_r_gguf(gguf_path, vocab, n_layers, d_model, n_heads, n_kv_heads, head_dim,
	                     d_ff, logit_scale);

	std::unique_ptr<ModelStore> store;
	std::string err;
	ModelConfig cfg{};
	CHECK(open_model_store(gguf_path.string(), store, &err) == 0 && store,
	      "open Command-R GGUF: " + err);
	if (!store)
		return;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse Command-R cfg: " + err);
	CHECK(cfg.arch == ArchKind::Cohere && cfg.use_layer_norm &&
	              cfg.qk_norm_per_head_layernorm && cfg.parallel_attn_ffn &&
	              cfg.has_logit_scale(),
	      "Command-R flags parsed");

	const std::vector<int32_t> prefill_toks = {5, 19, 102, 411, 900, 1500};
	const std::vector<int32_t> decode_toks = {27, 255, 1024, 3001};

	auto cpu = create_cpu_backend();
	CHECK(cpu && load_and_alloc(*cpu, *store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
	      "CPU load Command-R");
	std::vector<float> cpu_prefill, cpu_decode, cpu_hidden;
	CHECK(run_prefill_and_decode(*cpu, cfg, prefill_toks, decode_toks, cpu_prefill, cpu_decode,
	                             &cpu_hidden) == 0,
	      "CPU run Command-R");

	for (bool graphs : {false, true}) {
		ScopedGraphEnv graph_env(graphs ? nullptr : "1");
		auto hip = make_hip();
		CHECK(hip != nullptr, "create HIP backend for Command-R");
		if (!hip)
			continue;
		hip->set_hip_graph_enabled(graphs);
		hip->set_head_screen_mode(HeadScreenMode::On);
		CHECK(load_and_alloc(*hip, *store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
		      "HIP load Command-R");
		hip->prepare_head_screen(0u);

		std::vector<float> hip_prefill, hip_decode, hip_hidden;
		CHECK(run_prefill_and_decode(*hip, cfg, prefill_toks, decode_toks, hip_prefill,
		                             hip_decode, &hip_hidden) == 0,
		      "HIP run Command-R");
		const float ep = max_abs_diff(hip_prefill, cpu_prefill);
		const float ed = max_abs_diff(hip_decode, cpu_decode);
		const float eh = max_abs_diff(hip_hidden, cpu_hidden);
		CHECK(ep < 1e-3f, std::string("Command-R prefill parity (graphs=") +
		                          (graphs ? "1" : "0") + ", diff=" + std::to_string(ep) +
		                          ")");
		CHECK(ed < 1e-3f, std::string("Command-R decode parity (graphs=") +
		                          (graphs ? "1" : "0") + ", diff=" + std::to_string(ed) +
		                          ")");
		CHECK(eh < 1e-3f, std::string("Command-R extract_last_hidden parity (diff=") +
		                          std::to_string(eh) + ")");

		/* project_hidden_to_logits parity (use_layer_norm + logit_scale + tied lm_head) */
		const std::vector<float> probe_h = det_weights(2u * d_model, 2999u, 0.25f);
		std::vector<float> cpu_proj(2u * vocab), hip_proj(2u * vocab);
		auto *cpu_scope = cpu->scope_capability();
		auto *hip_scope = hip->scope_capability();
		CHECK(cpu_scope != nullptr && hip_scope != nullptr &&
		              cpu_scope->project_hidden_to_logits(probe_h.data(), 2u,
		                                                  cpu_proj.data()) == 0 &&
		              hip_scope->project_hidden_to_logits(probe_h.data(), 2u,
		                                                  hip_proj.data()) == 0,
		      "project_hidden_to_logits Command-R");
		const float eproj = max_abs_diff(hip_proj, cpu_proj);
		CHECK(eproj < 1e-3f, "Command-R project_hidden_to_logits parity (diff=" +
		                             std::to_string(eproj) + ")");

		/* HeadScreen top-k parity with logit_scale on the last decoded token */
		CompactLogitRow hs_row{};
		const int hsrc = hip->final_norm_and_lm_head_topk(1u, true, 8u, &hs_row);
		CHECK(hsrc == 0 && hs_row.count > 0u && hs_row.count <= 8u,
		      "Command-R HeadScreen top-k succeeded");
		if (hsrc == 0) {
			float hs_err = 0.0f;
			for (uint32_t i = 0u; i < hs_row.count; i++) {
				const int32_t id = hs_row.ids[i];
				CHECK(id >= 0 && static_cast<uint32_t>(id) < vocab,
				      "Command-R HeadScreen id in range");
				if (id >= 0 && static_cast<uint32_t>(id) < vocab) {
					hs_err = std::max(
						hs_err,
						std::fabs(hs_row.logits[i] -
					                  cpu_decode[static_cast<size_t>(id)]));
				}
			}
			CHECK(hs_err < 1e-3f, "Command-R HeadScreen logit_scale parity (diff=" +
			                              std::to_string(hs_err) + ")");
		}
	}

	/* 2-slot batched decode parity (distinct positions, par_norm_buf_ -> run_full_attention_batched) */
	{
		const std::vector<int32_t> s0 = {5, 19, 102, 411, 900};
		const std::vector<int32_t> s1 = {27, 255};
		const std::vector<std::pair<int32_t, int32_t>> steps = {{1024, 3001}, {1500, 77}};
		auto cpu_b = create_cpu_backend();
		auto hip_b = make_hip();
		CHECK(cpu_b && hip_b, "create CPU/HIP backends for Command-R batched parity");
		if (cpu_b && hip_b) {
			CHECK(load_and_alloc(*cpu_b, *store, cfg, 128u, 2u, 16u,
			                     KvCacheType::F16) == 0,
			      "CPU load Command-R batched");
			CHECK(load_and_alloc(*hip_b, *store, cfg, 128u, 2u, 16u,
			                     KvCacheType::F16) == 0,
			      "HIP load Command-R batched");
			std::vector<float> cpu_bl, hip_bl;
			CHECK(run_two_slot_batched_decode(*cpu_b, cfg, s0, s1, steps, cpu_bl) == 0,
			      "CPU run Command-R 2-slot batched");
			CHECK(run_two_slot_batched_decode(*hip_b, cfg, s0, s1, steps, hip_bl) == 0,
			      "HIP run Command-R 2-slot batched");
			const float eb = max_abs_diff(hip_bl, cpu_bl);
			CHECK(eb < 1e-3f, "Command-R 2-slot batched decode parity (diff=" +
			                          std::to_string(eb) + ")");
		}
	}
}

/* -------------------------------------------------------------------------- */
/* Test 3: Cohere Command-A (cohere2 SWA + NoPE across pos > sliding_window,    */
/*         LayerSplit, HIP Graph capture)                                     */
/* -------------------------------------------------------------------------- */

void write_command_a_gguf(const fs::path &path, uint32_t vocab, uint32_t n_layers, uint32_t d_model,
                          uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t d_ff,
                          uint32_t sliding_window, uint32_t swa_pattern, float logit_scale)
{
	MiniGgufWriter g;
	g.add_string("general.architecture", "cohere2");
	g.add_string("general.name", "cohere2-hip-test");
	g.add_u32("cohere2.block_count", n_layers);
	g.add_u32("cohere2.embedding_length", d_model);
	g.add_u32("cohere2.feed_forward_length", d_ff);
	g.add_u32("cohere2.context_length", 128u);
	g.add_u32("cohere2.attention.head_count", n_heads);
	g.add_u32("cohere2.attention.head_count_kv", n_kv_heads);
	g.add_u32("cohere2.attention.key_length", head_dim);
	g.add_u32("cohere2.attention.value_length", head_dim);
	g.add_u32("cohere2.rope.dimension_count", head_dim);
	g.add_f32("cohere2.rope.freq_base", 10000.0f);
	g.add_f32("cohere2.attention.layer_norm_epsilon", 1e-5f);
	g.add_f32("cohere2.logit_scale", logit_scale);
	g.add_u32("cohere2.attention.sliding_window", sliding_window);
	g.add_u32("cohere2.attention.sliding_window_pattern", swa_pattern);
	add_basic_gguf_vocab(g, vocab);

	const uint32_t q_dim = n_heads * head_dim;
	const uint32_t kv_dim = n_kv_heads * head_dim;
	g.add_f32_tensor("token_embd.weight", {d_model, vocab},
	                 det_weights(static_cast<size_t>(vocab) * d_model, 3001u, 0.10f));
	g.add_f32_tensor("output_norm.weight", {d_model}, det_pos_weights(d_model, 3002u));
	g.add_f32_tensor("output.weight", {d_model, vocab},
	                 det_weights(static_cast<size_t>(vocab) * d_model, 3003u, 0.10f));

	for (uint32_t l = 0u; l < n_layers; l++) {
		const uint32_t ls = 3100u + l * 100u;
		const std::string bp = "blk." + std::to_string(l) + ".";
		g.add_f32_tensor(bp + "attn_norm.weight", {d_model},
		                 det_pos_weights(d_model, ls + 1u));
		g.add_f32_tensor(bp + "attn_q.weight", {d_model, q_dim},
		                 det_weights(static_cast<size_t>(q_dim) * d_model, ls + 2u, 0.08f));
		g.add_f32_tensor(
			bp + "attn_k.weight", {d_model, kv_dim},
			det_weights(static_cast<size_t>(kv_dim) * d_model, ls + 3u, 0.08f));
		g.add_f32_tensor(
			bp + "attn_v.weight", {d_model, kv_dim},
			det_weights(static_cast<size_t>(kv_dim) * d_model, ls + 4u, 0.08f));
		g.add_f32_tensor(bp + "attn_output.weight", {q_dim, d_model},
		                 det_weights(static_cast<size_t>(d_model) * q_dim, ls + 5u, 0.08f));
		g.add_f32_tensor(bp + "ffn_gate.weight", {d_model, d_ff},
		                 det_weights(static_cast<size_t>(d_ff) * d_model, ls + 6u, 0.08f));
		g.add_f32_tensor(bp + "ffn_up.weight", {d_model, d_ff},
		                 det_weights(static_cast<size_t>(d_ff) * d_model, ls + 7u, 0.08f));
		g.add_f32_tensor(bp + "ffn_down.weight", {d_ff, d_model},
		                 det_weights(static_cast<size_t>(d_model) * d_ff, ls + 8u, 0.08f));
	}
	CHECK(g.write(path), "write Command-A GGUF");
}

void test_command_a_hip()
{
	TempDir dir("command_a");
	const fs::path gguf_path = dir.path / "command_a.gguf";
	const uint32_t vocab = 64u, n_layers = 4u, d_model = 64u;
	const uint32_t n_heads = 4u, n_kv_heads = 2u, head_dim = 16u, d_ff = 96u;
	const uint32_t sliding_window = 4u, swa_pattern = 4u;
	const float logit_scale = 0.125f;
	write_command_a_gguf(gguf_path, vocab, n_layers, d_model, n_heads, n_kv_heads, head_dim,
	                     d_ff, sliding_window, swa_pattern, logit_scale);

	std::unique_ptr<ModelStore> store;
	std::string err;
	ModelConfig cfg{};
	CHECK(open_model_store(gguf_path.string(), store, &err) == 0 && store,
	      "open Command-A GGUF: " + err);
	if (!store)
		return;
	CHECK(store->parse_model_config(cfg, &err) == 0, "parse Command-A cfg: " + err);
	CHECK(cfg.arch == ArchKind::Cohere && cfg.is_swa_layer(0u) && cfg.is_swa_layer(2u) &&
	              !cfg.is_swa_layer(3u) && cfg.layer_uses_rope(0u) && !cfg.layer_uses_rope(3u),
	      "Command-A SWA+RoPE / Full+NoPE pattern parsed");

	/* 6 prefill + 4 decode = 10 positions (> sliding_window = 4) */
	const std::vector<int32_t> prefill_toks = {4, 9, 14, 21, 27, 33};
	const std::vector<int32_t> decode_toks = {6, 17, 39, 52};

	auto cpu = create_cpu_backend();
	CHECK(cpu && load_and_alloc(*cpu, *store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
	      "CPU load Command-A");
	std::vector<float> cpu_prefill, cpu_decode;
	CHECK(run_prefill_and_decode(*cpu, cfg, prefill_toks, decode_toks, cpu_prefill,
	                             cpu_decode) == 0,
	      "CPU run Command-A");

	for (bool graphs : {false, true}) {
		ScopedGraphEnv graph_env(graphs ? nullptr : "1");
		auto hip = make_hip();
		CHECK(hip != nullptr, "create HIP backend for Command-A");
		if (!hip)
			continue;
		hip->set_hip_graph_enabled(graphs);
		CHECK(load_and_alloc(*hip, *store, cfg, 128u, 1u, 16u, KvCacheType::F16) == 0,
		      "HIP load Command-A");
		std::vector<float> hip_prefill, hip_decode;
		CHECK(run_prefill_and_decode(*hip, cfg, prefill_toks, decode_toks, hip_prefill,
		                             hip_decode) == 0,
		      "HIP run Command-A");
		const float ep = max_abs_diff(hip_prefill, cpu_prefill);
		const float ed = max_abs_diff(hip_decode, cpu_decode);
		CHECK(ep < 1e-3f, std::string("Command-A prefill parity (graphs=") +
		                          (graphs ? "1" : "0") + ", diff=" + std::to_string(ep) +
		                          ")");
		CHECK(ed < 1e-3f, std::string("Command-A SWA+NoPE decode parity (graphs=") +
		                          (graphs ? "1" : "0") + ", diff=" + std::to_string(ed) +
		                          ")");
	}

	/* 2-slot batched decode parity with slot 0 past sliding_window (pos=6 > 4) and slot 1 inside (pos=2 < 4) */
	{
		const std::vector<int32_t> s0 = {4, 9, 14, 21, 27, 33};
		const std::vector<int32_t> s1 = {6, 17};
		const std::vector<std::pair<int32_t, int32_t>> steps = {{39, 52}, {12, 45}};
		auto cpu_b = create_cpu_backend();
		auto hip_b = make_hip();
		CHECK(cpu_b && hip_b, "create CPU/HIP backends for Command-A batched parity");
		if (cpu_b && hip_b) {
			CHECK(load_and_alloc(*cpu_b, *store, cfg, 128u, 2u, 16u,
			                     KvCacheType::F16) == 0,
			      "CPU load Command-A batched");
			CHECK(load_and_alloc(*hip_b, *store, cfg, 128u, 2u, 16u,
			                     KvCacheType::F16) == 0,
			      "HIP load Command-A batched");
			std::vector<float> cpu_bl, hip_bl;
			CHECK(run_two_slot_batched_decode(*cpu_b, cfg, s0, s1, steps, cpu_bl) == 0,
			      "CPU run Command-A 2-slot batched");
			CHECK(run_two_slot_batched_decode(*hip_b, cfg, s0, s1, steps, hip_bl) == 0,
			      "HIP run Command-A 2-slot batched");
			const float eb = max_abs_diff(hip_bl, cpu_bl);
			CHECK(eb < 1e-3f, "Command-A 2-slot batched decode parity (diff=" +
			                          std::to_string(eb) + ")");
		}
	}

	/* DualGpuEngine LayerSplit (both Hip->Cpu and Cpu->Hip) across pos > sliding_window */
	std::vector<int32_t> prompt = {4, 9, 14, 21, 27, 33, 6, 17};
	EngineOptions cpu_opts{};
	cpu_opts.model_path = gguf_path.string();
	cpu_opts.mode = ExecMode::SingleCpu;
	cpu_opts.context_len = 128u;
	cpu_opts.prefill_chunk = 16u;
	cpu_opts.temperature = 0.0f;
	RunStats cpu_st;
	{
		DualGpuEngine eng;
		CHECK(eng.init(cpu_opts, &err) == 0 &&
		              eng.generate(prompt, 4u, cpu_st, nullptr, &err) == 0,
		      "Command-A CPU baseline: " + err);
	}
	for (bool hip_first : {true, false}) {
		EngineOptions ls = cpu_opts;
		ls.mode = ExecMode::LayerSplit;
		ls.first_gpu = hip_first ? GpuChoice::Hip : GpuChoice::Cpu;
		ls.second_gpu = hip_first ? GpuChoice::Cpu : GpuChoice::Hip;
		ls.split_layer = 2u;
		ls.enable_hip_graph = true;
		DualGpuEngine eng;
		RunStats st;
		CHECK(eng.init(ls, &err) == 0 && eng.generate(prompt, 4u, st, nullptr, &err) == 0,
		      std::string("Command-A LayerSplit (hip_first=") + (hip_first ? "1" : "0") +
		              "): " + err);
		CHECK(st.generated_ids == cpu_st.generated_ids,
		      std::string("Command-A LayerSplit matches CPU (hip_first=") +
		              (hip_first ? "1" : "0") + ")");
	}
}

} /* namespace */

int main()
{
	std::printf("=== test_engine_ws1d_hip ===\n");
	{
		auto probe = make_hip();
		if (!probe) {
			const char *req = std::getenv("CINDER_REQUIRE_HIP");
			if (req && req[0] && std::strcmp(req, "0") != 0) {
				std::fprintf(stderr, "[FAIL] CINDER_REQUIRE_HIP=1 set but no live "
				                     "R9700 HIP device is available\n");
				return 1;
			}
			std::printf("[SKIP] No live R9700 HIP device available (set "
			            "CINDER_REQUIRE_HIP=1 to fail).\n");
			return 0;
		}
	}

	test_minimax_m2_hip();
	std::printf("  [done] MiniMax-M2 HIP parity (QK-norm, partial NeoX RoPE, noaux_tc, "
	            "PrefixCache, ExpertSplit, HIP Graph)\n");

	test_command_r_hip();
	std::printf("  [done] Command-R HIP parity (2D QK-LN, parallel attn+FFN, logit_scale, "
	            "HeadScreen, tied embeddings, HIP Graph)\n");

	test_command_a_hip();
	std::printf("  [done] Command-A HIP parity (cohere2 SWA+NoPE, LayerSplit, HIP Graph)\n");

	if (g_failures != 0) {
		std::fprintf(stderr, "[FAIL] test_engine_ws1d_hip: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_ws1d_hip: all WS-1D R9700 HIP parity tests passed\n");
	return 0;
}
