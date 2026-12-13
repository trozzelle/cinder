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
#include <sys/stat.h>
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

void test_gemma_hf_loaders()
{
	auto parse_json_cfg = [](const std::string &raw, ModelConfig &cfg, std::string *err) -> int {
		JsonValue j;
		if (json_parse(raw, j, err) != 0)
			return -EINVAL;
		return hf_parse_model_config_json(j, cfg, err);
	};

	/* 1. HF Gemma 1 (2-norm, tied embeddings default, embed_scale = sqrt(d_model)) */
	{
		const std::string raw = R"({
			"model_type": "gemma",
			"vocab_size": 256000,
			"num_hidden_layers": 18,
			"hidden_size": 2048,
			"intermediate_size": 16384,
			"num_attention_heads": 8,
			"num_key_value_heads": 1,
			"head_dim": 256,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0
		})";
		ModelConfig       cfg{};
		std::string       err;
		CHECK(parse_json_cfg(raw, cfg, &err) == 0, "HF gemma parse succeeds");
		CHECK(cfg.arch == ArchKind::Gemma, "HF gemma arch == Gemma");
		CHECK(!cfg.has_post_norms, "HF gemma has_post_norms == false");
		CHECK(cfg.ffn_act == FfnActivation::GeGluTanh, "HF gemma ffn_act == GeGluTanh");
		CHECK(cfg.tied_embeddings, "HF gemma tied_embeddings defaults true");
		CHECK(std::fabs(cfg.embed_scale - std::sqrt(2048.0f)) < 1e-4f,
		      "HF gemma embed_scale == sqrt(2048)");
		CHECK(cfg.attn_scale_override == 0.0f, "HF gemma attn_scale_override == 0");
		CHECK(cfg.attn_logit_softcap == 0.0f && cfg.final_logit_softcap == 0.0f,
		      "HF gemma softcaps == 0");
		CHECK(cfg.rope_neox, "HF gemma rope_neox == true");

		std::string canon;
		CHECK(hf_map_to_canonical("layers.0.post_attention_layernorm.weight", cfg, canon) &&
		              canon == "blk.0.post_attention_norm.weight",
		      "HF gemma 2-norm post_attention_layernorm -> post_attention_norm");
		CHECK(hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.attn_norm.weight"),
		      "Gemma attn_norm zero-centered");
		CHECK(hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.post_attention_norm.weight"),
		      "Gemma post_attention_norm zero-centered");
		CHECK(hf_is_zero_centered_norm(ArchKind::Gemma, "output_norm.weight"),
		      "Gemma output_norm zero-centered");
	}

	/* 2. HF Gemma 2 (27B geometry: 4-norm, query_pre_attn_scalar=144, softcaps, 1:1 SWA) */
	{
		const std::string raw = R"({
			"model_type": "gemma2",
			"vocab_size": 256000,
			"num_hidden_layers": 4,
			"hidden_size": 4608,
			"intermediate_size": 36864,
			"num_attention_heads": 32,
			"num_key_value_heads": 16,
			"head_dim": 128,
			"query_pre_attn_scalar": 144,
			"attn_logit_softcapping": 50.0,
			"final_logit_softcapping": 30.0,
			"sliding_window": 4096,
			"rms_norm_eps": 1e-6,
			"rope_theta": 10000.0
		})";
		ModelConfig       cfg{};
		std::string       err;
		CHECK(parse_json_cfg(raw, cfg, &err) == 0, "HF gemma2 parse succeeds");
		CHECK(cfg.arch == ArchKind::Gemma, "HF gemma2 arch == Gemma");
		CHECK(cfg.has_post_norms, "HF gemma2 has_post_norms == true");
		CHECK(cfg.ffn_act == FfnActivation::GeGluTanh, "HF gemma2 GeGluTanh");
		CHECK(std::fabs(cfg.embed_scale - std::sqrt(4608.0f)) < 1e-4f,
		      "HF gemma2 embed_scale == sqrt(4608)");
		CHECK(std::fabs(cfg.attn_scale_override - (1.0f / 12.0f)) < 1e-6f,
		      "HF gemma2 query_pre_attn_scalar=144 -> 1/12");
		CHECK(std::fabs(cfg.effective_attn_scale() - (1.0f / 12.0f)) < 1e-6f,
		      "HF gemma2 effective_attn_scale == 1/12");
		CHECK(cfg.attn_logit_softcap == 50.0f && cfg.final_logit_softcap == 30.0f,
		      "HF gemma2 softcaps 50 / 30");
		CHECK(cfg.layer_sliding_windows.size() == 4u &&
		              cfg.layer_sliding_window(0u) == 4096u &&
		              cfg.layer_sliding_window(1u) == 0u &&
		              cfg.layer_sliding_window(2u) == 4096u &&
		              cfg.layer_sliding_window(3u) == 0u,
		      "HF gemma2 alternating even=SWA / odd=full");

		std::string canon;
		CHECK(hf_map_to_canonical("layers.0.input_layernorm.weight", cfg, canon) &&
		              canon == "blk.0.attn_norm.weight",
		      "HF gemma2 input_layernorm -> attn_norm");
		CHECK(hf_map_to_canonical("layers.0.post_attention_layernorm.weight", cfg, canon) &&
		              canon == "blk.0.attn_post_norm.weight",
		      "HF gemma2 post_attention_layernorm -> attn_post_norm");
		CHECK(hf_map_to_canonical("layers.0.pre_feedforward_layernorm.weight", cfg, canon) &&
		              canon == "blk.0.ffn_norm.weight",
		      "HF gemma2 pre_feedforward_layernorm -> ffn_norm");
		CHECK(hf_map_to_canonical("layers.0.post_feedforward_layernorm.weight", cfg, canon) &&
		              canon == "blk.0.ffn_post_norm.weight",
		      "HF gemma2 post_feedforward_layernorm -> ffn_post_norm");
		CHECK(hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.attn_post_norm.weight") &&
		              hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.ffn_norm.weight") &&
		              hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.ffn_post_norm.weight"),
		      "Gemma 4-norm weights zero-centered");
	}

	/* 3. HF Gemma 3 multimodal wrapper (27B geometry: text_config + 5:1 SWA + Linear RoPE + null softcaps) */
	{
		const std::string raw = R"({
			"model_type": "gemma3",
			"vision_config": {"hidden_size": 1152},
			"text_config": {
				"model_type": "gemma3_text",
				"vocab_size": 262208,
				"num_hidden_layers": 6,
				"hidden_size": 5376,
				"intermediate_size": 21504,
				"num_attention_heads": 32,
				"num_key_value_heads": 16,
				"head_dim": 128,
				"query_pre_attn_scalar": 168,
				"attn_logit_softcapping": null,
				"final_logit_softcapping": null,
				"sliding_window": 1024,
				"rope_theta": 1000000.0,
				"rope_scaling": {"rope_type": "linear", "factor": 8.0}
			}
		})";
		ModelConfig       cfg{};
		std::string       err;
		CHECK(parse_json_cfg(raw, cfg, &err) == 0, "HF gemma3 multimodal parse succeeds");
		CHECK(cfg.arch == ArchKind::Gemma && cfg.has_post_norms, "HF gemma3 arch & 4-norm");
		CHECK(cfg.layer_sliding_windows.size() == 6u &&
		              cfg.layer_sliding_window(0u) == 1024u &&
		              cfg.layer_sliding_window(4u) == 1024u &&
		              cfg.layer_sliding_window(5u) == 0u,
		      "HF gemma3 5:1 SWA schedule");
		CHECK(cfg.rope_theta == 1000000.0f && cfg.rope_theta_local == 10000.0f,
		      "HF gemma3 global 1e6 & default local 10000");
		CHECK(cfg.rope_scaling.type == RopeScalingType::Linear &&
		              cfg.rope_scaling.factor == 8.0f,
		      "HF gemma3 Linear RoPE factor 8");
		CHECK(std::fabs(cfg.attn_scale_override - (1.0f / std::sqrt(168.0f))) < 1e-6f,
		      "HF gemma3 27B query_pre_attn_scalar=168");
		CHECK(cfg.attn_logit_softcap == 0.0f && cfg.final_logit_softcap == 0.0f,
		      "HF gemma3 null softcaps == 0");
		CHECK(hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.attn_q_norm.weight") &&
		              hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.attn_k_norm.weight"),
		      "Gemma3 q_norm & k_norm zero-centered");
		CHECK(hf_strip_prefix("language_model.model.layers.0.self_attn.q_proj.weight") ==
		              "layers.0.self_attn.q_proj.weight",
		      "HF gemma3 language_model.model. prefix stripped");
		CHECK(hf_is_vision_key("vision_tower.vision_model.embeddings.patch_embedding.weight"),
		      "HF gemma3 vision_tower key skipped");
	}

	/* 4. HF gemma3n explicitly rejected with -ENOTSUP */
	{
		ModelConfig cfg{};
		std::string err;
		CHECK(parse_json_cfg(R"({"model_type":"gemma3n","text_config":{"model_type":"gemma3n_text","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"num_attention_heads":2}})",
		                     cfg, &err) == -ENOTSUP,
		      "HF gemma3n rejected with -ENOTSUP");
	}

	/* 5. Validation errors: negative softcap or non-positive query_pre_attn_scalar -> -EINVAL */
	{
		ModelConfig cfg{};
		CHECK(parse_json_cfg(R"({"model_type":"gemma2","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"head_dim":8,"attn_logit_softcapping":-5.0})",
		                     cfg, nullptr) == -EINVAL,
		      "HF negative attn_logit_softcapping returns -EINVAL");
		CHECK(parse_json_cfg(R"({"model_type":"gemma2","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"head_dim":8,"final_logit_softcapping":-1.0})",
		                     cfg, nullptr) == -EINVAL,
		      "HF negative final_logit_softcapping returns -EINVAL");
		CHECK(parse_json_cfg(R"({"model_type":"gemma2","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"head_dim":8,"query_pre_attn_scalar":0.0})",
		                     cfg, nullptr) == -EINVAL,
		      "HF zero query_pre_attn_scalar returns -EINVAL");
	}
}

void test_gemma_gguf_loaders()
{
	const std::string base = "/tmp/cinder_test_gemma_gguf_" + std::to_string(::getpid());

	/* 1. GGUF gemma (Gemma 1) */
	{
		const std::string path = base + "_g1.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "gemma");
		w.add_u32("gemma.block_count", 2u);
		w.add_u32("gemma.embedding_length", 64u);
		w.add_u32("gemma.feed_forward_length", 128u);
		w.add_u32("gemma.attention.head_count", 4u);
		w.add_u32("gemma.attention.head_count_kv", 1u);
		w.add_u32("gemma.attention.key_length", 16u);
		w.add_f32("gemma.attention.layer_norm_rms_epsilon", 1e-6f);
		w.add_f32_tensor("token_embd.weight", {64u, 32u});
		w.add_f32_tensor("output_norm.weight", {64u});
		CHECK(w.write_file(path), "write g1 gguf");

		GgufFile    g;
		ModelConfig cfg{};
		std::string err;
		CHECK(g.open(path, &err) == 0 && g.parse_model_config(cfg, &err) == 0,
		      "GGUF gemma parse succeeds");
		CHECK(cfg.arch == ArchKind::Gemma && cfg.rope_neox && !cfg.has_post_norms &&
		              cfg.ffn_act == FfnActivation::GeGluTanh && cfg.tied_embeddings,
		      "GGUF gemma fields match");
		CHECK(std::fabs(cfg.embed_scale - 8.0f) < 1e-5f, "GGUF gemma embed_scale == sqrt(64)");
		::unlink(path.c_str());
	}

	/* 2. GGUF gemma2 (27B fallback scale 1/sqrt(144), softcaps, alternating SWA, llama.cpp post_attention_norm + post_ffw_norm) */
	{
		const std::string path = base + "_g2.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "gemma2");
		w.add_u32("gemma2.block_count", 4u);
		w.add_u32("gemma2.embedding_length", 4608u);
		w.add_u32("gemma2.feed_forward_length", 36864u);
		w.add_u32("gemma2.attention.head_count", 32u);
		w.add_u32("gemma2.attention.head_count_kv", 16u);
		w.add_u32("gemma2.attention.key_length", 128u);
		w.add_f32("gemma2.attention.layer_norm_rms_epsilon", 1e-6f);
		w.add_f32("gemma2.attn_logit_softcapping", 50.0f);
		w.add_f32("gemma2.final_logit_softcapping", 30.0f);
		w.add_u32("gemma2.attention.sliding_window", 4096u);
		w.add_u32("gemma2.vocab_size", 256000u);
		CHECK(w.write_file(path), "write g2 27b metadata gguf");

		GgufFile    g;
		ModelConfig cfg{};
		std::string err;
		CHECK(g.open(path, &err) == 0 && g.parse_model_config(cfg, &err) == 0,
		      "GGUF gemma2 27B parse succeeds");
		CHECK(cfg.arch == ArchKind::Gemma && cfg.has_post_norms && cfg.rope_neox,
		      "GGUF gemma2 flags");
		CHECK(cfg.attn_logit_softcap == 50.0f && cfg.final_logit_softcap == 30.0f,
		      "GGUF gemma2 softcaps");
		CHECK(std::fabs(cfg.attn_scale_override - (1.0f / 12.0f)) < 1e-6f,
		      "GGUF gemma2 27B fallback scale == 1/sqrt(144)");
		CHECK(cfg.layer_sliding_window(0u) == 4096u && cfg.layer_sliding_window(1u) == 0u &&
		              cfg.layer_sliding_window(2u) == 4096u &&
		              cfg.layer_sliding_window(3u) == 0u,
		      "GGUF gemma2 alternating SWA default");
		::unlink(path.c_str());
	}

	/* 3. GGUF gemma2 2B (2304/8/256): no 27B fallback override */
	{
		const std::string path = base + "_g2_2b.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "gemma2");
		w.add_u32("gemma2.block_count", 2u);
		w.add_u32("gemma2.embedding_length", 2304u);
		w.add_u32("gemma2.feed_forward_length", 9216u);
		w.add_u32("gemma2.attention.head_count", 8u);
		w.add_u32("gemma2.attention.head_count_kv", 4u);
		w.add_u32("gemma2.attention.key_length", 256u);
		w.add_f32("gemma2.attention.layer_norm_rms_epsilon", 1e-6f);
		w.add_u32("gemma2.vocab_size", 256000u);
		CHECK(w.write_file(path), "write g2 2b gguf");

		GgufFile    g;
		ModelConfig cfg{};
		CHECK(g.open(path, nullptr) == 0 && g.parse_model_config(cfg, nullptr) == 0,
		      "GGUF gemma2 2B parse succeeds");
		CHECK(cfg.attn_scale_override == 0.0f &&
		              std::fabs(cfg.effective_attn_scale() - (1.0f / 16.0f)) < 1e-6f,
		      "GGUF gemma2 2B uses 1/sqrt(256)");
		::unlink(path.c_str());
	}

	/* 4. GGUF gemma3 27B (5376/32/128 -> 1/sqrt(168), 5:1 SWA, rope.freq_base_swa default 10000) */
	{
		const std::string path = base + "_g3_27b.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "gemma3");
		w.add_u32("gemma3.block_count", 6u);
		w.add_u32("gemma3.embedding_length", 5376u);
		w.add_u32("gemma3.feed_forward_length", 21504u);
		w.add_u32("gemma3.attention.head_count", 32u);
		w.add_u32("gemma3.attention.head_count_kv", 16u);
		w.add_u32("gemma3.attention.key_length", 128u);
		w.add_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
		w.add_f32("gemma3.rope.freq_base", 1000000.0f);
		w.add_u32("gemma3.attention.sliding_window", 1024u);
		w.add_u32("gemma3.vocab_size", 262208u);
		CHECK(w.write_file(path), "write g3 27b gguf");

		GgufFile    g;
		ModelConfig cfg{};
		std::string err;
		CHECK(g.open(path, &err) == 0 && g.parse_model_config(cfg, &err) == 0,
		      "GGUF gemma3 27B parse succeeds");
		CHECK(cfg.arch == ArchKind::Gemma && cfg.has_post_norms && cfg.rope_neox,
		      "GGUF gemma3 flags");
		CHECK(std::fabs(cfg.attn_scale_override - (1.0f / std::sqrt(168.0f))) < 1e-6f,
		      "GGUF gemma3 27B fallback scale == 1/sqrt(168)");
		CHECK(cfg.rope_theta == 1000000.0f && cfg.rope_theta_local == 10000.0f,
		      "GGUF gemma3 default local theta == 10000");
		CHECK(cfg.layer_sliding_window(0u) == 1024u && cfg.layer_sliding_window(4u) == 1024u &&
		              cfg.layer_sliding_window(5u) == 0u,
		      "GGUF gemma3 5:1 SWA default");
		::unlink(path.c_str());
	}

	/* 5. GGUF gemma3 real llama.cpp 4-norm tensor names (post_attention_norm + post_ffw_norm) + explicit rope.freq_base_swa */
	{
		const std::string path = base + "_g3_llamacpp_norms.gguf";
		const uint32_t    d = 16u, ff = 32u, nh = 2u, nkv = 1u, hd = 8u, vocab = 16u;
		MiniGgufWriter    w;
		w.add_str("general.architecture", "gemma3");
		w.add_u32("gemma3.block_count", 1u);
		w.add_u32("gemma3.embedding_length", d);
		w.add_u32("gemma3.feed_forward_length", ff);
		w.add_u32("gemma3.attention.head_count", nh);
		w.add_u32("gemma3.attention.head_count_kv", nkv);
		w.add_u32("gemma3.attention.key_length", hd);
		w.add_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
		w.add_f32("gemma3.rope.freq_base", 1000000.0f);
		w.add_f32("gemma3.rope.freq_base_swa", 12345.0f);
		w.add_u32("gemma3.attention.sliding_window", 512u);
		w.add_f32_tensor("token_embd.weight", {d, vocab});
		w.add_f32_tensor("output_norm.weight", {d});
		w.add_f32_tensor("blk.0.attn_norm.weight", {d});
		w.add_f32_tensor("blk.0.post_attention_norm.weight", {d});
		w.add_f32_tensor("blk.0.ffn_norm.weight", {d});
		w.add_f32_tensor("blk.0.post_ffw_norm.weight", {d});
		w.add_f32_tensor("blk.0.attn_q.weight", {d, nh * hd});
		w.add_f32_tensor("blk.0.attn_k.weight", {d, nkv * hd});
		w.add_f32_tensor("blk.0.attn_v.weight", {d, nkv * hd});
		w.add_f32_tensor("blk.0.attn_output.weight", {nh * hd, d});
		w.add_f32_tensor("blk.0.ffn_gate.weight", {d, ff});
		w.add_f32_tensor("blk.0.ffn_up.weight", {d, ff});
		w.add_f32_tensor("blk.0.ffn_down.weight", {ff, d});
		CHECK(w.write_file(path), "write g3 llamacpp norms gguf");

		std::unique_ptr<ModelStore> store;
		std::string                 err;
		CHECK(open_model_store(path, store, &err) == 0, "open g3 llamacpp store");
		ModelConfig cfg{};
		CHECK(store->parse_model_config(cfg, &err) == 0, "parse g3 llamacpp cfg");
		CHECK(cfg.rope_theta_local == 12345.0f, "explicit rope.freq_base_swa parsed");
		WeightLoadPlan      plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == 0,
		      "resolve llama.cpp post_attention_norm + post_ffw_norm");
		CHECK(m.layers.size() == 1u && m.layers[0].attn_post_norm &&
		              m.layers[0].attn_post_norm->name == "blk.0.post_attention_norm.weight" &&
		              m.layers[0].ffn_post_norm &&
		              m.layers[0].ffn_post_norm->name == "blk.0.post_ffw_norm.weight" &&
		              m.layers[0].ffn_norm &&
		              m.layers[0].ffn_norm->name == "blk.0.ffn_norm.weight",
		      "llama.cpp 4-norm tensors bound distinctly");
		::unlink(path.c_str());
	}

	/* 6. GGUF negative softcap rejected with -EINVAL */
	{
		const std::string path = base + "_bad_sc.gguf";
		MiniGgufWriter    w;
		w.add_str("general.architecture", "gemma2");
		w.add_u32("gemma2.block_count", 1u);
		w.add_u32("gemma2.embedding_length", 16u);
		w.add_u32("gemma2.feed_forward_length", 32u);
		w.add_u32("gemma2.attention.head_count", 2u);
		w.add_u32("gemma2.attention.head_count_kv", 1u);
		w.add_f32("gemma2.attention.layer_norm_rms_epsilon", 1e-6f);
		w.add_f32("gemma2.attn_logit_softcapping", -1.0f);
		w.add_u32("gemma2.vocab_size", 16u);
		CHECK(w.write_file(path), "write bad softcap gguf");

		GgufFile    g;
		ModelConfig cfg{};
		CHECK(g.open(path, nullptr) == 0 && g.parse_model_config(cfg, nullptr) == -EINVAL,
		      "GGUF negative softcap returns -EINVAL");
		::unlink(path.c_str());
	}
}

void test_gemma_tokenizer()
{
	/* 1. GGUF tokenizer marks <end_of_turn> as EOS and formats Gemma chat fallback */
	{
		const std::string path =
			"/tmp/cinder_test_gemma_tok_" + std::to_string(::getpid()) + ".gguf";
		MiniGgufWriter w;
		w.add_str("general.architecture", "gemma2");
		w.add_str("tokenizer.ggml.model", "llama");
		w.add_str_arr("tokenizer.ggml.tokens",
		              {"<pad>", "<eos>", "<bos>", "hi", "<start_of_turn>", "<end_of_turn>"});
		w.add_u32("tokenizer.ggml.bos_token_id", 2u);
		w.add_u32("tokenizer.ggml.eos_token_id", 1u);
		CHECK(w.write_file(path), "write gemma tok gguf");

		GgufFile    g;
		Tokenizer   tok;
		std::string err;
		CHECK(g.open(path, &err) == 0 && tok.load_from_gguf(g, &err) == 0,
		      "load gemma gguf tokenizer");
		CHECK(tok.is_eos(1), "gguf eos_token_id 1 is EOS");
		CHECK(tok.is_eos(5), "gguf <end_of_turn> id 5 is EOS");
		CHECK(!tok.is_eos(3), "ordinary token is not EOS");
		CHECK(tok.format_chat_prompt(ArchKind::Gemma, "Hi", "Be brief.") ==
		              "<start_of_turn>user\nBe brief.\n\nHi<end_of_turn>\n<start_of_turn>model\n",
		      "Gemma chat prompt with system");
		CHECK(tok.format_chat_prompt(ArchKind::Gemma, "Hi", "") ==
		              "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n",
		      "Gemma chat prompt without system");
		::unlink(path.c_str());
	}

	/* 2. HF directory with config.json + generation_config.json array EOS + <end_of_turn> */
	{
		const std::string dir =
			"/tmp/cinder_test_gemma_hf_tok_" + std::to_string(::getpid());
		::mkdir(dir.c_str(), 0755);
		auto write_txt = [&](const std::string &name, const std::string &body) {
			FILE *f = std::fopen((dir + "/" + name).c_str(), "wb");
			CHECK(f != nullptr, "open hf tok file");
			if (f) {
				std::fwrite(body.data(), 1u, body.size(), f);
				std::fclose(f);
			}
		};
		write_txt("tokenizer.json", R"({
			"model": {
				"type": "BPE",
				"vocab": {
					"<pad>": 0,
					"<eos>": 1,
					"<bos>": 2,
					"hello": 3,
					"<custom_stop>": 4,
					"<end_of_turn>": 5
				},
				"merges": []
			},
			"added_tokens": [
				{"id": 1, "content": "<eos>", "special": true},
				{"id": 2, "content": "<bos>", "special": true},
				{"id": 4, "content": "<custom_stop>", "special": true},
				{"id": 5, "content": "<end_of_turn>", "special": true}
			]
		})");
		write_txt("config.json", R"({"bos_token_id": 2, "eos_token_id": 1})");
		write_txt("generation_config.json", R"({"eos_token_id": [1, 4]})");

		Tokenizer   tok;
		std::string err;
		CHECK(tok.load_from_hf_json(dir, &err) == 0, "load HF gemma tokenizer");
		CHECK(tok.is_eos(1), "HF config.json eos_token_id 1 is EOS");
		CHECK(tok.is_eos(4), "HF generation_config.json array eos_token_id 4 is EOS");
		CHECK(tok.is_eos(5), "HF <end_of_turn> id 5 is EOS");
		CHECK(!tok.is_eos(3), "HF normal token is not EOS");

		::unlink((dir + "/tokenizer.json").c_str());
		::unlink((dir + "/config.json").c_str());
		::unlink((dir + "/generation_config.json").c_str());
		::rmdir(dir.c_str());
	}
}

} /* namespace */

int main()
{
	test_gemma_contracts_and_manifest();
	test_gemma_hf_loaders();
	test_gemma_gguf_loaders();
	test_gemma_tokenizer();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_gemma: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_gemma: ALL PASS\n");
	return 0;
}
