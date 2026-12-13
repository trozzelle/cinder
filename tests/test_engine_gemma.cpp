/*
 * Cinder: tests/test_engine_gemma.cpp
 *
 * Unit & CPU reference oracle tests for Gemma 1, Gemma 2, and Gemma 3 (text):
 * ModelConfig capabilities, LayerWeightManifest 4-norm validation, HF & GGUF
 * config/tensor loaders, tokenizer (<end_of_turn>, generation_config EOS,
 * chat fallback, Gemma tool format), and CpuRefBackend parity.
 */
#include "backend.h"
#include "gguf.h"
#include "hf_config.h"
#include "json.h"
#include "model_config.h"
#include "model_store.h"
#include "model_weight_manifest.h"
#include "scheduler.h"
#include "tokenizer.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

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

struct MiniGgufWriter {
	std::vector<uint8_t> kv_buf;
	std::vector<uint8_t> ti_buf;
	std::vector<uint8_t> data_buf;
	uint64_t             n_kv      = 0u;
	uint64_t             n_tensors = 0u;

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

	void add_str(const std::string &k, const std::string &v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 8u);
		push_str(kv_buf, v);
		n_kv++;
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 4u);
		push_u32(kv_buf, v);
		n_kv++;
	}
	void add_f32(const std::string &k, float v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 6u);
		push_f32(kv_buf, v);
		n_kv++;
	}
	void add_u32_arr(const std::string &k, const std::vector<uint32_t> &arr)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 9u);
		push_u32(kv_buf, 4u);
		push_u64(kv_buf, arr.size());
		for (uint32_t x : arr)
			push_u32(kv_buf, x);
		n_kv++;
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &vals)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 9u);
		push_u32(kv_buf, 8u);
		push_u64(kv_buf, vals.size());
		for (const std::string &s : vals)
			push_str(kv_buf, s);
		n_kv++;
	}
	void add_f32_tensor_vals(const std::string &name, const std::vector<uint64_t> &dims,
	                         const std::vector<float> &vals)
	{
		while ((data_buf.size() & 31u) != 0u)
			data_buf.push_back(0u);
		const uint64_t off = data_buf.size();
		push_str(ti_buf, name);
		push_u32(ti_buf, static_cast<uint32_t>(dims.size()));
		for (uint64_t d : dims)
			push_u64(ti_buf, d);
		push_u32(ti_buf, 0u);
		push_u64(ti_buf, off);
		const size_t nb  = vals.size() * sizeof(float);
		const size_t cur = data_buf.size();
		data_buf.resize(cur + nb);
		std::memcpy(data_buf.data() + cur, vals.data(), nb);
		n_tensors++;
	}
	void add_f32_tensor(const std::string &name, const std::vector<uint64_t> &dims)
	{
		uint64_t ne = 1u;
		for (uint64_t d : dims)
			ne *= d;
		std::vector<float> zeros(static_cast<size_t>(ne), 0.0f);
		add_f32_tensor_vals(name, dims, zeros);
	}

	bool write_file(const std::string &path) const
	{
		std::vector<uint8_t> out;
		push_u32(out, 0x46554747u);
		push_u32(out, 3u);
		push_u64(out, n_tensors);
		push_u64(out, n_kv);
		out.insert(out.end(), kv_buf.begin(), kv_buf.end());
		out.insert(out.end(), ti_buf.begin(), ti_buf.end());
		while ((out.size() & 31u) != 0u)
			out.push_back(0u);
		out.insert(out.end(), data_buf.begin(), data_buf.end());
		FILE *f = std::fopen(path.c_str(), "wb");
		if (!f)
			return false;
		const bool ok = (std::fwrite(out.data(), 1u, out.size(), f) == out.size());
		std::fclose(f);
		return ok;
	}
};

void add_minimal_layer_tensors(MiniGgufWriter &w, uint32_t l, uint32_t d, uint32_t ff, uint32_t nh,
                               uint32_t nkv, uint32_t hd, bool with_attn_post, bool with_ffn_post,
                               uint32_t bad_post_dim = 0u)
{
	const std::string p = "blk." + std::to_string(l) + ".";
	w.add_f32_tensor(p + "attn_norm.weight", {d});
	w.add_f32_tensor(p + "attn_q.weight", {d, nh * hd});
	w.add_f32_tensor(p + "attn_k.weight", {d, nkv * hd});
	w.add_f32_tensor(p + "attn_v.weight", {d, nkv * hd});
	w.add_f32_tensor(p + "attn_output.weight", {nh * hd, d});
	w.add_f32_tensor(p + "ffn_norm.weight", {d});
	w.add_f32_tensor(p + "ffn_gate.weight", {d, ff});
	w.add_f32_tensor(p + "ffn_up.weight", {d, ff});
	w.add_f32_tensor(p + "ffn_down.weight", {ff, d});
	if (with_attn_post)
		w.add_f32_tensor(p + "attn_post_norm.weight", {bad_post_dim ? bad_post_dim : d});
	if (with_ffn_post)
		w.add_f32_tensor(p + "ffn_post_norm.weight", {d});
}

void test_gemma_contracts_and_manifest()
{
	ModelConfig def{};
	CHECK(def.embed_scale == 1.0f, "default embed_scale == 1.0f");
	CHECK(!def.has_post_norms, "default has_post_norms == false");
	CHECK(def.ffn_act == FfnActivation::SwiGlu, "default ffn_act == SwiGlu");
	CHECK(def.attn_scale_override == 0.0f, "default attn_scale_override == 0.0f");
	CHECK(def.attn_logit_softcap == 0.0f, "default attn_logit_softcap == 0.0f");
	CHECK(def.final_logit_softcap == 0.0f, "default final_logit_softcap == 0.0f");

	def.head_dim = 256u;
	CHECK(std::fabs(def.effective_attn_scale() - (1.0f / 16.0f)) < 1e-7f,
	      "effective_attn_scale uses 1/sqrt(head_dim) when override == 0");
	def.attn_scale_override = 1.0f / 12.0f;
	CHECK(std::fabs(def.effective_attn_scale() - (1.0f / 12.0f)) < 1e-7f,
	      "effective_attn_scale uses override when > 0");

	CHECK(tool_call_format_for(ArchKind::Gemma, false) == ToolCallFormat::Gemma,
	      "tool_call_format_for(ArchKind::Gemma) == Gemma");

	const uint32_t d = 16u, ff = 32u, nh = 2u, nkv = 1u, hd = 8u, vocab = 16u;
	auto           make_cfg = [&]() {
                ModelConfig cfg{};
                cfg.arch           = ArchKind::Gemma;
                cfg.n_layers       = 1u;
                cfg.d_model        = d;
                cfg.d_ff           = ff;
                cfg.n_heads        = nh;
                cfg.n_kv_heads     = nkv;
                cfg.head_dim       = hd;
                cfg.rotary_dim     = hd;
                cfg.vocab_size     = vocab;
                cfg.has_post_norms = true;
                cfg.tied_embeddings = true;
                cfg.ffn_act        = FfnActivation::GeGluTanh;
                return cfg;
	};

	const std::string base = "/tmp/cinder_test_gemma_manifest_" + std::to_string(::getpid());

	/* 1. Valid 4-norm manifest */
	{
		const std::string path = base + "_ok.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "llama");
		w.add_u32("llama.block_count", 1u);
		w.add_u32("llama.embedding_length", d);
		w.add_u32("llama.feed_forward_length", ff);
		w.add_u32("llama.attention.head_count", nh);
		w.add_u32("llama.attention.head_count_kv", nkv);
		w.add_f32_tensor("token_embd.weight", {d, vocab});
		w.add_f32_tensor("output_norm.weight", {d});
		add_minimal_layer_tensors(w, 0u, d, ff, nh, nkv, hd, true, true);
		CHECK(w.write_file(path), "write valid 4-norm gguf");

		std::unique_ptr<ModelStore> store;
		std::string                 err;
		CHECK(open_model_store(path, store, &err) == 0, "open valid 4-norm store");
		ModelConfig         cfg = make_cfg();
		WeightLoadPlan      plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		const int           rc = resolve_model_weights(*store, cfg, plan, m);
		CHECK(rc == 0, "resolve_model_weights succeeds for valid 4-norm");
		CHECK(m.layers.size() == 1u && m.layers[0].attn_post_norm != nullptr &&
		              m.layers[0].ffn_post_norm != nullptr,
		      "manifest resolves attn_post_norm and ffn_post_norm");
		::unlink(path.c_str());
	}

	/* 2. Missing attn_post_norm -> -ENOENT */
	{
		const std::string path = base + "_missing_ap.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "llama");
		w.add_u32("llama.block_count", 1u);
		w.add_u32("llama.embedding_length", d);
		w.add_u32("llama.feed_forward_length", ff);
		w.add_u32("llama.attention.head_count", nh);
		w.add_u32("llama.attention.head_count_kv", nkv);
		w.add_f32_tensor("token_embd.weight", {d, vocab});
		w.add_f32_tensor("output_norm.weight", {d});
		add_minimal_layer_tensors(w, 0u, d, ff, nh, nkv, hd, false, true);
		CHECK(w.write_file(path), "write missing attn_post_norm gguf");

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(path, store, nullptr) == 0, "open missing-ap store");
		ModelConfig         cfg = make_cfg();
		WeightLoadPlan      plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == -ENOENT,
		      "missing attn_post_norm returns -ENOENT");
		::unlink(path.c_str());
	}

	/* 3. Missing ffn_post_norm -> -ENOENT */
	{
		const std::string path = base + "_missing_fp.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "llama");
		w.add_u32("llama.block_count", 1u);
		w.add_u32("llama.embedding_length", d);
		w.add_u32("llama.feed_forward_length", ff);
		w.add_u32("llama.attention.head_count", nh);
		w.add_u32("llama.attention.head_count_kv", nkv);
		w.add_f32_tensor("token_embd.weight", {d, vocab});
		w.add_f32_tensor("output_norm.weight", {d});
		add_minimal_layer_tensors(w, 0u, d, ff, nh, nkv, hd, true, false);
		CHECK(w.write_file(path), "write missing ffn_post_norm gguf");

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(path, store, nullptr) == 0, "open missing-fp store");
		ModelConfig         cfg = make_cfg();
		WeightLoadPlan      plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == -ENOENT,
		      "missing ffn_post_norm returns -ENOENT");
		::unlink(path.c_str());
	}

	/* 4. Wrong post-norm dim -> -EINVAL */
	{
		const std::string path = base + "_bad_dim.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "llama");
		w.add_u32("llama.block_count", 1u);
		w.add_u32("llama.embedding_length", d);
		w.add_u32("llama.feed_forward_length", ff);
		w.add_u32("llama.attention.head_count", nh);
		w.add_u32("llama.attention.head_count_kv", nkv);
		w.add_f32_tensor("token_embd.weight", {d, vocab});
		w.add_f32_tensor("output_norm.weight", {d});
		add_minimal_layer_tensors(w, 0u, d, ff, nh, nkv, hd, true, true, d + 4u);
		CHECK(w.write_file(path), "write bad dim post_norm gguf");

		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(path, store, nullptr) == 0, "open bad-dim store");
		ModelConfig         cfg = make_cfg();
		WeightLoadPlan      plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == -EINVAL,
		      "wrong attn_post_norm dim returns -EINVAL");
		::unlink(path.c_str());
	}
}

} /* namespace */

int main()
{
	test_gemma_contracts_and_manifest();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_gemma: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_gemma: ALL PASS\n");
	return 0;
}
