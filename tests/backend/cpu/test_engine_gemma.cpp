/*
 * Cinder: tests/test_engine_gemma.cpp
 *
 * Unit & CPU reference oracle tests for Gemma 1, Gemma 2, and Gemma 3 (text):
 * ModelConfig capabilities, LayerWeightManifest 4-norm validation, HF & GGUF
 * config/tensor loaders, tokenizer (<end_of_turn>, generation_config EOS,
 * chat fallback, Gemma tool format), and CpuRefBackend parity.
 */
#include "backend/common/backend.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "backend/common/kv_block_pool.h"
#include "fit/model_fit.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "core/rope_math.h"
#include "runtime/scheduler/scheduler.h"
#include "text/tokenizer.h"
#include "text/tool_call.h"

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
	uint64_t n_kv = 0u;
	uint64_t n_tensors = 0u;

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
		const size_t nb = vals.size() * sizeof(float);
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
	auto make_cfg = [&]() {
		ModelConfig cfg{};
		cfg.arch = ArchKind::Gemma;
		cfg.n_layers = 1u;
		cfg.d_model = d;
		cfg.d_ff = ff;
		cfg.n_heads = nh;
		cfg.n_kv_heads = nkv;
		cfg.head_dim = hd;
		cfg.rotary_dim = hd;
		cfg.vocab_size = vocab;
		cfg.has_post_norms = true;
		cfg.tied_embeddings = true;
		cfg.ffn_act = FfnActivation::GeGluTanh;
		return cfg;
	};

	const std::string base = "/tmp/cinder_test_gemma_manifest_" + std::to_string(::getpid());

	/* 1. Valid 4-norm manifest */
	{
		const std::string path = base + "_ok.gguf";
		MiniGgufWriter w;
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
		std::string err;
		CHECK(open_model_store(path, store, &err) == 0, "open valid 4-norm store");
		ModelConfig cfg = make_cfg();
		WeightLoadPlan plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		const int rc = resolve_model_weights(*store, cfg, plan, m);
		CHECK(rc == 0, "resolve_model_weights succeeds for valid 4-norm");
		CHECK(m.layers.size() == 1u && m.layers[0].attn_post_norm != nullptr &&
		              m.layers[0].ffn_post_norm != nullptr,
		      "manifest resolves attn_post_norm and ffn_post_norm");
		::unlink(path.c_str());
	}

	/* 2. Missing attn_post_norm -> -ENOENT */
	{
		const std::string path = base + "_missing_ap.gguf";
		MiniGgufWriter w;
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
		ModelConfig cfg = make_cfg();
		WeightLoadPlan plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == -ENOENT,
		      "missing attn_post_norm returns -ENOENT");
		::unlink(path.c_str());
	}

	/* 3. Missing ffn_post_norm -> -ENOENT */
	{
		const std::string path = base + "_missing_fp.gguf";
		MiniGgufWriter w;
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
		ModelConfig cfg = make_cfg();
		WeightLoadPlan plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == -ENOENT,
		      "missing ffn_post_norm returns -ENOENT");
		::unlink(path.c_str());
	}

	/* 4. Wrong post-norm dim -> -EINVAL */
	{
		const std::string path = base + "_bad_dim.gguf";
		MiniGgufWriter w;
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
		ModelConfig cfg = make_cfg();
		WeightLoadPlan plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == -EINVAL,
		      "wrong attn_post_norm dim returns -EINVAL");
		::unlink(path.c_str());
	}
}

void test_gemma_hf_loaders()
{
	auto parse_json_cfg = [](const std::string &raw, ModelConfig &cfg,
	                         std::string *err) -> int {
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
		ModelConfig cfg{};
		std::string err;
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
		ModelConfig cfg{};
		std::string err;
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
		CHECK(hf_map_to_canonical("layers.0.pre_feedforward_layernorm.weight", cfg,
		                          canon) &&
		              canon == "blk.0.ffn_norm.weight",
		      "HF gemma2 pre_feedforward_layernorm -> ffn_norm");
		CHECK(hf_map_to_canonical("layers.0.post_feedforward_layernorm.weight", cfg,
		                          canon) &&
		              canon == "blk.0.ffn_post_norm.weight",
		      "HF gemma2 post_feedforward_layernorm -> ffn_post_norm");
		CHECK(hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.attn_post_norm.weight") &&
		              hf_is_zero_centered_norm(ArchKind::Gemma, "blk.0.ffn_norm.weight") &&
		              hf_is_zero_centered_norm(ArchKind::Gemma,
		                                       "blk.0.ffn_post_norm.weight"),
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
		ModelConfig cfg{};
		std::string err;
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
		CHECK(hf_is_vision_key(
			      "vision_tower.vision_model.embeddings.patch_embedding.weight"),
		      "HF gemma3 vision_tower key skipped");
	}

	/* 4. HF gemma3n routes cleanly to ArchKind::Gemma3n */
	{
		ModelConfig cfg{};
		std::string err;
		CHECK(parse_json_cfg(
			      R"({"model_type":"gemma3n","text_config":{"model_type":"gemma3n_text","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"num_attention_heads":2}})",
			      cfg, &err) == 0 &&
		              cfg.arch == ArchKind::Gemma3n,
		      "HF gemma3n parses as ArchKind::Gemma3n");
	}

	/* 5. Validation errors: negative softcap or non-positive query_pre_attn_scalar -> -EINVAL */
	{
		ModelConfig cfg{};
		CHECK(parse_json_cfg(
			      R"({"model_type":"gemma2","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"head_dim":8,"attn_logit_softcapping":-5.0})",
			      cfg, nullptr) == -EINVAL,
		      "HF negative attn_logit_softcapping returns -EINVAL");
		CHECK(parse_json_cfg(
			      R"({"model_type":"gemma2","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"head_dim":8,"final_logit_softcapping":-1.0})",
			      cfg, nullptr) == -EINVAL,
		      "HF negative final_logit_softcapping returns -EINVAL");
		CHECK(parse_json_cfg(
			      R"({"model_type":"gemma2","vocab_size":16,"num_hidden_layers":1,"hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"head_dim":8,"query_pre_attn_scalar":0.0})",
			      cfg, nullptr) == -EINVAL,
		      "HF zero query_pre_attn_scalar returns -EINVAL");
	}

	/* 6. Sparse official Gemma 3 4B & 12B HF text_config defaults (omitting vocab_size, head counts, head_dim) */
	{
		const std::string raw_4b = R"({
			"model_type": "gemma3",
			"text_config": {
				"model_type": "gemma3_text",
				"hidden_size": 2560,
				"intermediate_size": 10240,
				"num_hidden_layers": 34,
				"sliding_window": 1024,
				"rope_scaling": {"rope_type": "linear", "factor": 8.0}
			}
		})";
		ModelConfig cfg4{};
		std::string err;
		CHECK(parse_json_cfg(raw_4b, cfg4, &err) == 0, "sparse Gemma 3 4B config parses");
		CHECK(cfg4.vocab_size == 262208u && cfg4.n_layers == 34u && cfg4.n_heads == 8u &&
		              cfg4.n_kv_heads == 4u && cfg4.head_dim == 256u &&
		              cfg4.max_seq_len == 131072u && cfg4.rope_theta == 1000000.0f &&
		              cfg4.rope_theta_local == 10000.0f &&
		              cfg4.rope_scaling.type == RopeScalingType::Linear &&
		              cfg4.rope_scaling.factor == 8.0f,
		      "sparse Gemma 3 4B defaults match HF Gemma3TextConfig");

		const std::string raw_12b = R"({
			"model_type": "gemma3",
			"text_config": {
				"model_type": "gemma3_text",
				"hidden_size": 3840,
				"intermediate_size": 15360,
				"num_attention_heads": 16,
				"num_key_value_heads": 8,
				"num_hidden_layers": 48,
				"sliding_window": 1024,
				"rope_scaling": {"rope_type": "linear", "factor": 8.0}
			}
		})";
		ModelConfig cfg12{};
		CHECK(parse_json_cfg(raw_12b, cfg12, &err) == 0,
		      "sparse Gemma 3 12B config parses");
		CHECK(cfg12.vocab_size == 262208u && cfg12.head_dim == 256u &&
		              cfg12.n_heads == 16u && cfg12.n_kv_heads == 8u,
		      "sparse Gemma 3 12B preserves head_dim=256 instead of 3840/16=240");
	}

	/* 7. Transformers v5 nested rope_parameters (full_attention + sliding_attention) */
	{
		const std::string raw_v5 = R"({
			"model_type": "gemma3",
			"text_config": {
				"model_type": "gemma3_text",
				"hidden_size": 2560,
				"intermediate_size": 10240,
				"num_hidden_layers": 6,
				"sliding_window": 1024,
				"rope_parameters": {
					"full_attention": {
						"rope_type": "linear",
						"factor": 8.0,
						"rope_theta": 1000000.0
					},
					"sliding_attention": {
						"rope_type": "default",
						"rope_theta": 15000.0
					}
				}
			}
		})";
		ModelConfig cfg5{};
		std::string err;
		CHECK(parse_json_cfg(raw_v5, cfg5, &err) == 0,
		      "transformers v5 nested rope_parameters parses");
		CHECK(cfg5.rope_theta == 1000000.0f && cfg5.rope_theta_local == 15000.0f &&
		              cfg5.rope_scaling.type == RopeScalingType::Linear &&
		              cfg5.rope_scaling.factor == 8.0f,
		      "transformers v5 nested full_attention linear 8x and sliding_attention theta "
		      "parsed");
	}
}

void test_gemma_gguf_loaders()
{
	const std::string base = "/tmp/cinder_test_gemma_gguf_" + std::to_string(::getpid());

	/* 1. GGUF gemma (Gemma 1) */
	{
		const std::string path = base + "_g1.gguf";
		MiniGgufWriter w;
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

		GgufFile g;
		ModelConfig cfg{};
		std::string err;
		CHECK(g.open(path, &err) == 0 && g.parse_model_config(cfg, &err) == 0,
		      "GGUF gemma parse succeeds");
		CHECK(cfg.arch == ArchKind::Gemma && cfg.rope_neox && !cfg.has_post_norms &&
		              cfg.ffn_act == FfnActivation::GeGluTanh && cfg.tied_embeddings,
		      "GGUF gemma fields match");
		CHECK(std::fabs(cfg.embed_scale - 8.0f) < 1e-5f,
		      "GGUF gemma embed_scale == sqrt(64)");
		::unlink(path.c_str());
	}

	/* 2. GGUF gemma2 (27B fallback scale 1/sqrt(144), softcaps, alternating SWA, llama.cpp post_attention_norm + post_ffw_norm) */
	{
		const std::string path = base + "_g2.gguf";
		MiniGgufWriter w;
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

		GgufFile g;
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
		MiniGgufWriter w;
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

		GgufFile g;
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
		MiniGgufWriter w;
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

		GgufFile g;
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
		CHECK(cfg.layer_sliding_window(0u) == 1024u &&
		              cfg.layer_sliding_window(4u) == 1024u &&
		              cfg.layer_sliding_window(5u) == 0u,
		      "GGUF gemma3 5:1 SWA default");
		::unlink(path.c_str());
	}

	/* 5. GGUF gemma3 real llama.cpp 4-norm tensor names (post_attention_norm + post_ffw_norm) + explicit rope.freq_base_swa */
	{
		const std::string path = base + "_g3_llamacpp_norms.gguf";
		const uint32_t d = 16u, ff = 32u, nh = 2u, nkv = 1u, hd = 8u, vocab = 16u;
		MiniGgufWriter w;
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
		std::string err;
		CHECK(open_model_store(path, store, &err) == 0, "open g3 llamacpp store");
		ModelConfig cfg{};
		CHECK(store->parse_model_config(cfg, &err) == 0, "parse g3 llamacpp cfg");
		CHECK(cfg.rope_theta_local == 12345.0f, "explicit rope.freq_base_swa parsed");
		WeightLoadPlan plan{0u, 1u, true, true, {}};
		ModelWeightManifest m;
		CHECK(resolve_model_weights(*store, cfg, plan, m) == 0,
		      "resolve llama.cpp post_attention_norm + post_ffw_norm");
		CHECK(m.layers.size() == 1u && m.layers[0].attn_post_norm &&
		              m.layers[0].attn_post_norm->name ==
		                      "blk.0.post_attention_norm.weight" &&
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
		MiniGgufWriter w;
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

		GgufFile g;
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
		w.add_str_arr("tokenizer.ggml.tokens", {"<pad>", "<eos>", "<bos>", "hi",
		                                        "<start_of_turn>", "<end_of_turn>"});
		w.add_u32("tokenizer.ggml.bos_token_id", 2u);
		w.add_u32("tokenizer.ggml.eos_token_id", 1u);
		CHECK(w.write_file(path), "write gemma tok gguf");

		GgufFile g;
		Tokenizer tok;
		std::string err;
		CHECK(g.open(path, &err) == 0 && tok.load_from_gguf(g, &err) == 0,
		      "load gemma gguf tokenizer");
		CHECK(tok.is_eos(1), "gguf eos_token_id 1 is EOS");
		CHECK(tok.is_eos(5), "gguf <end_of_turn> id 5 is EOS");
		CHECK(!tok.is_eos(3), "ordinary token is not EOS");
		CHECK(tok.format_chat_prompt(ArchKind::Gemma, "Hi", "Be brief.") ==
		              "<start_of_turn>user\nBe "
		              "brief.\n\nHi<end_of_turn>\n<start_of_turn>model\n",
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

		Tokenizer tok;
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

struct SyntheticGemmaLayer {
	std::vector<float> attn_norm;
	std::vector<float> attn_post_norm;
	std::vector<float> ffn_norm;
	std::vector<float> ffn_post_norm;
	std::vector<float> q_norm;
	std::vector<float> k_norm;
	/* Row-major [out_dim, in_dim] matching GGUF dims {in_dim, out_dim} and HF shape [out_dim, in_dim] */
	std::vector<float> wq;
	std::vector<float> wk;
	std::vector<float> wv;
	std::vector<float> wo;
	std::vector<float> wgate;
	std::vector<float> wup;
	std::vector<float> wdown;
};

struct SyntheticGemmaWeights {
	std::vector<float> embd; /* [vocab, d] */
	std::vector<float> out_norm;
	std::vector<SyntheticGemmaLayer> layers;
};

SyntheticGemmaWeights make_deterministic_gemma_weights(const ModelConfig &cfg, uint32_t seed)
{
	auto next_f = [&seed](float scale) -> float {
		seed = seed * 1664525u + 1013904223u;
		const float u = static_cast<float>((seed >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
		return u * scale;
	};
	auto fill_mat = [&](size_t n, float scale) {
		std::vector<float> v(n);
		for (size_t i = 0; i < n; i++)
			v[i] = next_f(scale);
		return v;
	};
	auto fill_norm = [&](size_t n) {
		std::vector<float> v(n);
		for (size_t i = 0; i < n; i++)
			v[i] = 1.0f + next_f(0.15f); /* effective weight (1 + raw) */
		return v;
	};

	const size_t d = cfg.d_model;
	const size_t ff = cfg.d_ff;
	const size_t qd = static_cast<size_t>(cfg.n_heads) * cfg.head_dim;
	const size_t kvd = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;

	SyntheticGemmaWeights w;
	w.embd = fill_mat(static_cast<size_t>(cfg.vocab_size) * d, 0.25f);
	w.out_norm = fill_norm(d);
	w.layers.resize(cfg.n_layers);
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		auto &lw = w.layers[l];
		lw.attn_norm = fill_norm(d);
		lw.ffn_norm = fill_norm(d);
		if (cfg.has_post_norms) {
			lw.attn_post_norm = fill_norm(d);
			lw.ffn_post_norm = fill_norm(d);
		}
		if (cfg.has_qk_norm) {
			lw.q_norm = fill_norm(cfg.head_dim);
			lw.k_norm = fill_norm(cfg.head_dim);
		}
		lw.wq = fill_mat(qd * d, 0.22f);
		lw.wk = fill_mat(kvd * d, 0.22f);
		lw.wv = fill_mat(kvd * d, 0.22f);
		lw.wo = fill_mat(d * qd, 0.22f);
		lw.wgate = fill_mat(ff * d, 0.22f);
		lw.wup = fill_mat(ff * d, 0.22f);
		lw.wdown = fill_mat(d * ff, 0.22f);
	}
	return w;
}

/* Independent naive FP32 Gemma 1/2/3 forward oracle (F16 KV rounding matches CPU paged F16 cache). */
void naive_gemma_forward(const ModelConfig &cfg, const SyntheticGemmaWeights &w,
                         const std::vector<int32_t> &toks, std::vector<float> &out_last_hidden,
                         std::vector<float> &out_last_logits)
{
	auto f32_to_f16_rt = [](float f) -> float {
		const __fp16 h = static_cast<__fp16>(f);
		return static_cast<float>(h);
	};
	auto rmsnorm = [](const float *x, const float *wt, float *y, uint32_t n, float eps) {
		float ss = 0.0f;
		for (uint32_t i = 0; i < n; i++)
			ss += x[i] * x[i];
		const float inv = 1.0f / std::sqrtf(ss / static_cast<float>(n) + eps);
		for (uint32_t i = 0; i < n; i++)
			y[i] = x[i] * inv * wt[i];
	};
	auto matvec = [](const float *x, const std::vector<float> &mat, uint32_t out_d,
	                 uint32_t in_d, float *y) {
		for (uint32_t r = 0; r < out_d; r++) {
			float acc = 0.0f;
			const float *row = mat.data() + static_cast<size_t>(r) * in_d;
			for (uint32_t c = 0; c < in_d; c++)
				acc += row[c] * x[c];
			y[r] = acc;
		}
	};
	auto gelu_tanh = [](float x) -> float {
		return 0.5f * x *
		       (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
	};

	const uint32_t T = static_cast<uint32_t>(toks.size());
	const uint32_t d = cfg.d_model;
	const uint32_t ff = cfg.d_ff;
	const uint32_t nh = cfg.n_heads;
	const uint32_t nkv = cfg.n_kv_heads;
	const uint32_t hd = cfg.head_dim;
	const uint32_t rd = (cfg.rotary_dim > 0u) ? cfg.rotary_dim : hd;
	const uint32_t gqa = nh / nkv;

	std::vector<float> h(static_cast<size_t>(T) * d, 0.0f);
	for (uint32_t t = 0; t < T; t++) {
		const float *row = w.embd.data() + static_cast<size_t>(toks[t]) * d;
		for (uint32_t i = 0; i < d; i++)
			h[static_cast<size_t>(t) * d + i] = row[i] * cfg.embed_scale;
	}

	std::vector<float> inv_global, inv_local;
	float ms_global = 1.0f, ms_local = 1.0f;
	compute_rope_inv_freq(rd, cfg.rope_theta, cfg.rope_scaling, inv_global, ms_global);
	if (cfg.rope_theta_local > 0.0f) {
		RopeScalingParams none{};
		compute_rope_inv_freq(rd, cfg.rope_theta_local, none, inv_local, ms_local);
	}

	const float attn_scale = cfg.effective_attn_scale();

	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		const auto &lw = w.layers[l];
		const uint32_t win = cfg.layer_sliding_window(l);
		const bool use_loc = rope_uses_local_table(cfg, l);
		const std::vector<float> &inv_freq = use_loc ? inv_local : inv_global;
		const float mscale = use_loc ? ms_local : ms_global;

		std::vector<float> q_all(static_cast<size_t>(T) * nh * hd);
		std::vector<float> k_all(static_cast<size_t>(T) * nkv * hd);
		std::vector<float> v_all(static_cast<size_t>(T) * nkv * hd);
		std::vector<float> xn(d);

		for (uint32_t t = 0; t < T; t++) {
			rmsnorm(h.data() + static_cast<size_t>(t) * d, lw.attn_norm.data(),
			        xn.data(), d, cfg.rms_eps);
			float *qt = q_all.data() + static_cast<size_t>(t) * nh * hd;
			float *kt = k_all.data() + static_cast<size_t>(t) * nkv * hd;
			float *vt = v_all.data() + static_cast<size_t>(t) * nkv * hd;
			matvec(xn.data(), lw.wq, nh * hd, d, qt);
			matvec(xn.data(), lw.wk, nkv * hd, d, kt);
			matvec(xn.data(), lw.wv, nkv * hd, d, vt);

			if (cfg.has_qk_norm) {
				for (uint32_t hh = 0; hh < nh; hh++)
					rmsnorm(qt + hh * hd, lw.q_norm.data(), qt + hh * hd, hd,
					        cfg.rms_eps);
				for (uint32_t hh = 0; hh < nkv; hh++)
					rmsnorm(kt + hh * hd, lw.k_norm.data(), kt + hh * hd, hd,
					        cfg.rms_eps);
			}

			auto apply_rope_neox = [&](float *vec) {
				const uint32_t half = rd / 2u;
				for (uint32_t i = 0; i < half; i++) {
					const float ang = static_cast<float>(t) * inv_freq[i];
					const float cs = std::cosf(ang) * mscale;
					const float sn = std::sinf(ang) * mscale;
					const float x0 = vec[i];
					const float x1 = vec[i + half];
					vec[i] = x0 * cs - x1 * sn;
					vec[i + half] = x0 * sn + x1 * cs;
				}
			};
			for (uint32_t hh = 0; hh < nh; hh++)
				apply_rope_neox(qt + hh * hd);
			for (uint32_t hh = 0; hh < nkv; hh++)
				apply_rope_neox(kt + hh * hd);

			/* Round K, V through F16 just like F16 KV pool */
			for (uint32_t i = 0; i < nkv * hd; i++) {
				kt[i] = f32_to_f16_rt(kt[i]);
				vt[i] = f32_to_f16_rt(vt[i]);
			}
		}

		std::vector<float> aout(nh * hd);
		std::vector<float> proj(d);
		for (uint32_t t = 0; t < T; t++) {
			const uint32_t seq_len = t + 1u;
			const uint32_t min_pos = (win > 0u && seq_len > win) ? (seq_len - win) : 0u;
			for (uint32_t hh = 0; hh < nh; hh++) {
				const uint32_t kvh = hh / gqa;
				const float *qh =
					q_all.data() + (static_cast<size_t>(t) * nh + hh) * hd;
				std::vector<float> sc(seq_len - min_pos);
				float mx = -std::numeric_limits<float>::infinity();
				for (uint32_t s = min_pos; s < seq_len; s++) {
					const float *ks = k_all.data() +
					                  (static_cast<size_t>(s) * nkv + kvh) * hd;
					float dot = 0.0f;
					for (uint32_t i = 0; i < hd; i++)
						dot += qh[i] * ks[i];
					float v = dot * attn_scale;
					if (cfg.attn_logit_softcap > 0.0f)
						v = cfg.attn_logit_softcap *
						    std::tanh(v / cfg.attn_logit_softcap);
					sc[s - min_pos] = v;
					if (v > mx)
						mx = v;
				}
				float se = 0.0f;
				for (float &v : sc) {
					v = std::expf(v - mx);
					se += v;
				}
				float *oh = aout.data() + hh * hd;
				std::memset(oh, 0, hd * sizeof(float));
				for (uint32_t s = min_pos; s < seq_len; s++) {
					const float p = sc[s - min_pos] / se;
					const float *vs = v_all.data() +
					                  (static_cast<size_t>(s) * nkv + kvh) * hd;
					for (uint32_t i = 0; i < hd; i++)
						oh[i] += p * vs[i];
				}
			}
			matvec(aout.data(), lw.wo, d, nh * hd, proj.data());
			if (cfg.has_post_norms)
				rmsnorm(proj.data(), lw.attn_post_norm.data(), proj.data(), d,
				        cfg.rms_eps);
			float *ht = h.data() + static_cast<size_t>(t) * d;
			for (uint32_t i = 0; i < d; i++)
				ht[i] += proj[i];

			/* FFN */
			rmsnorm(ht, lw.ffn_norm.data(), xn.data(), d, cfg.rms_eps);
			std::vector<float> gate(ff), up(ff);
			matvec(xn.data(), lw.wgate, ff, d, gate.data());
			matvec(xn.data(), lw.wup, ff, d, up.data());
			for (uint32_t i = 0; i < ff; i++)
				gate[i] = gelu_tanh(gate[i]) * up[i];
			matvec(gate.data(), lw.wdown, d, ff, proj.data());
			if (cfg.has_post_norms)
				rmsnorm(proj.data(), lw.ffn_post_norm.data(), proj.data(), d,
				        cfg.rms_eps);
			for (uint32_t i = 0; i < d; i++)
				ht[i] += proj[i];
		}
	}

	out_last_hidden.resize(d);
	rmsnorm(h.data() + static_cast<size_t>(T - 1u) * d, w.out_norm.data(),
	        out_last_hidden.data(), d, cfg.rms_eps);
	out_last_logits.resize(cfg.vocab_size);
	matvec(out_last_hidden.data(), w.embd, cfg.vocab_size, d, out_last_logits.data());
	if (cfg.final_logit_softcap > 0.0f) {
		for (float &v : out_last_logits)
			v = cfg.final_logit_softcap * std::tanh(v / cfg.final_logit_softcap);
	}
}

void write_synthetic_gemma_gguf(const std::string &path, const std::string &arch_name,
                                const ModelConfig &cfg, const SyntheticGemmaWeights &w,
                                bool use_llamacpp_post_names)
{
	MiniGgufWriter g;
	g.add_str("general.architecture", arch_name);
	const std::string p = arch_name + ".";
	g.add_u32(p + "block_count", cfg.n_layers);
	g.add_u32(p + "embedding_length", cfg.d_model);
	g.add_u32(p + "feed_forward_length", cfg.d_ff);
	g.add_u32(p + "attention.head_count", cfg.n_heads);
	g.add_u32(p + "attention.head_count_kv", cfg.n_kv_heads);
	g.add_u32(p + "attention.key_length", cfg.head_dim);
	g.add_f32(p + "attention.layer_norm_rms_epsilon", cfg.rms_eps);
	g.add_f32(p + "rope.freq_base", cfg.rope_theta);
	if (cfg.rope_theta_local > 0.0f)
		g.add_f32(p + "rope.freq_base_swa", cfg.rope_theta_local);
	if (cfg.sliding_window > 0u)
		g.add_u32(p + "attention.sliding_window", cfg.sliding_window);
	if (cfg.attn_logit_softcap > 0.0f)
		g.add_f32(p + "attn_logit_softcapping", cfg.attn_logit_softcap);
	if (cfg.final_logit_softcap > 0.0f)
		g.add_f32(p + "final_logit_softcapping", cfg.final_logit_softcap);
	if (cfg.attn_scale_override > 0.0f)
		g.add_f32(p + "attention.scale", cfg.attn_scale_override);
	if (cfg.rope_scaling.type == RopeScalingType::Linear) {
		g.add_str(p + "rope.scaling.type", "linear");
		g.add_f32(p + "rope.scaling.factor", cfg.rope_scaling.factor);
	}

	const uint64_t d = cfg.d_model;
	const uint64_t ff = cfg.d_ff;
	const uint64_t qd = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
	const uint64_t kvd = static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;

	g.add_f32_tensor_vals("token_embd.weight", {d, cfg.vocab_size}, w.embd);
	g.add_f32_tensor_vals("output_norm.weight", {d}, w.out_norm);
	for (uint32_t l = 0u; l < cfg.n_layers; l++) {
		const std::string lp = "blk." + std::to_string(l) + ".";
		const auto &lw = w.layers[l];
		g.add_f32_tensor_vals(lp + "attn_norm.weight", {d}, lw.attn_norm);
		g.add_f32_tensor_vals(lp + "ffn_norm.weight", {d}, lw.ffn_norm);
		if (cfg.has_post_norms) {
			g.add_f32_tensor_vals(lp + (use_llamacpp_post_names
			                                    ? "post_attention_norm.weight"
			                                    : "attn_post_norm.weight"),
			                      {d}, lw.attn_post_norm);
			g.add_f32_tensor_vals(lp + (use_llamacpp_post_names
			                                    ? "post_ffw_norm.weight"
			                                    : "ffn_post_norm.weight"),
			                      {d}, lw.ffn_post_norm);
		}
		if (cfg.has_qk_norm) {
			g.add_f32_tensor_vals(lp + "attn_q_norm.weight", {cfg.head_dim}, lw.q_norm);
			g.add_f32_tensor_vals(lp + "attn_k_norm.weight", {cfg.head_dim}, lw.k_norm);
		}
		g.add_f32_tensor_vals(lp + "attn_q.weight", {d, qd}, lw.wq);
		g.add_f32_tensor_vals(lp + "attn_k.weight", {d, kvd}, lw.wk);
		g.add_f32_tensor_vals(lp + "attn_v.weight", {d, kvd}, lw.wv);
		g.add_f32_tensor_vals(lp + "attn_output.weight", {qd, d}, lw.wo);
		g.add_f32_tensor_vals(lp + "ffn_gate.weight", {d, ff}, lw.wgate);
		g.add_f32_tensor_vals(lp + "ffn_up.weight", {d, ff}, lw.wup);
		g.add_f32_tensor_vals(lp + "ffn_down.weight", {ff, d}, lw.wdown);
	}
	CHECK(g.write_file(path), "write synthetic gemma gguf");
}

struct MiniSafetensorsWriter {
	struct Entry {
		std::string name;
		std::vector<uint64_t> shape;
		std::vector<float> vals;
	};
	std::vector<Entry> entries;

	void add_f32(const std::string &name, const std::vector<uint64_t> &shape,
	             const std::vector<float> &vals)
	{
		entries.push_back(Entry{name, shape, vals});
	}

	bool write_file(const std::string &path) const
	{
		std::string hdr = "{";
		uint64_t off = 0u;
		for (size_t i = 0; i < entries.size(); i++) {
			const auto &e = entries[i];
			if (i > 0)
				hdr += ",";
			const uint64_t nb = static_cast<uint64_t>(e.vals.size()) * 4u;
			hdr += "\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
			for (size_t s = 0; s < e.shape.size(); s++) {
				if (s > 0)
					hdr += ",";
				hdr += std::to_string(e.shape[s]);
			}
			hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
			       std::to_string(off + nb) + "]}";
			off += nb;
		}
		hdr += "}";
		while ((hdr.size() & 7u) != 0u)
			hdr.push_back(' ');

		FILE *f = std::fopen(path.c_str(), "wb");
		if (!f)
			return false;
		uint64_t hlen = hdr.size();
		bool ok = (std::fwrite(&hlen, 8u, 1u, f) == 1u);
		ok = ok && (std::fwrite(hdr.data(), 1u, hdr.size(), f) == hdr.size());
		for (const auto &e : entries) {
			const size_t nb = e.vals.size() * sizeof(float);
			ok = ok && (std::fwrite(e.vals.data(), 1u, nb, f) == nb);
		}
		std::fclose(f);
		return ok;
	}
};

void run_cpu_chunks(ComputeBackend &be, const std::vector<int32_t> &toks, uint32_t chunk,
                    uint32_t n_layers, uint32_t slot_id, uint32_t vocab_size,
                    std::vector<float> &out_logits, std::vector<float> *out_hidden = nullptr)
{
	out_logits.assign(vocab_size, 0.0f);
	uint32_t pos = 0u;
	while (pos < toks.size()) {
		const uint32_t n = std::min(chunk, static_cast<uint32_t>(toks.size()) - pos);
		CHECK(be.embed_tokens(toks.data() + pos, n) == 0, "cpu embed_tokens");
		CHECK(be.run_layer_range_slot(0u, n_layers, slot_id, pos, n) == 0,
		      "cpu run_layer_range_slot");
		pos += n;
		if (pos == toks.size()) {
			if (out_hidden) {
				std::vector<float> all_h(static_cast<size_t>(n) *
				                         out_hidden->size());
				CHECK(be.extract_last_hidden(n, all_h.data()) == 0,
				      "cpu extract_last_hidden");
				const size_t d = out_hidden->size();
				std::memcpy(out_hidden->data(),
				            all_h.data() + static_cast<size_t>(n - 1u) * d,
				            d * sizeof(float));
			}
			CHECK(be.final_norm_and_lm_head(n, true, out_logits.data()) == 0,
			      "cpu final_norm_and_lm_head");
		}
	}
}

void test_gemma_cpu_oracle()
{
	const std::string base = "/tmp/cinder_test_gemma_cpu_" + std::to_string(::getpid());

	/* 1. Gemma 1 (2-norm, embed_scale, GeGluTanh, tied lm_head) */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Gemma;
		cfg.n_layers = 2u;
		cfg.d_model = 16u;
		cfg.d_ff = 32u;
		cfg.n_heads = 2u;
		cfg.n_kv_heads = 1u;
		cfg.head_dim = 8u;
		cfg.rotary_dim = 8u;
		cfg.vocab_size = 24u;
		cfg.rms_eps = 1e-6f;
		cfg.rope_theta = 10000.0f;
		cfg.rope_neox = true;
		cfg.tied_embeddings = true;
		cfg.embed_scale = std::sqrt(16.0f);
		cfg.has_post_norms = false;
		cfg.ffn_act = FfnActivation::GeGluTanh;

		const auto w = make_deterministic_gemma_weights(cfg, 101u);
		const std::string path = base + "_g1.gguf";
		write_synthetic_gemma_gguf(path, "gemma", cfg, w, false);

		std::unique_ptr<ModelStore> store;
		ModelConfig loaded_cfg{};
		CHECK(open_model_store(path, store, nullptr) == 0 &&
		              store->parse_model_config(loaded_cfg, nullptr) == 0,
		      "open & parse g1 gguf");

		auto be = create_cpu_backend();
		CHECK(be->load_model(*store, loaded_cfg, 0u, loaded_cfg.n_layers, true, true) == 0,
		      "load g1 cpu");
		KvPoolConfig kv{64u,
		                1u,
		                0u,
		                KvCacheType::F16,
		                KvCacheType::F16,
		                RecurrentStateFormat::Fp32,
		                RecurrentStateFormat::Fp32,
		                8u};
		CHECK(be->alloc_state_paged(kv) == 0, "alloc g1 kv");

		const std::vector<int32_t> toks = {2, 5, 11, 3, 17, 9, 4};
		std::vector<float> cpu_logits, ref_hidden, ref_logits;
		std::vector<float> cpu_hidden(cfg.d_model, 0.0f);
		run_cpu_chunks(*be, toks, 3u, loaded_cfg.n_layers, 0u, cfg.vocab_size, cpu_logits,
		               &cpu_hidden);
		naive_gemma_forward(loaded_cfg, w, toks, ref_hidden, ref_logits);

		float max_diff = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++)
			max_diff = std::max(max_diff, std::fabs(cpu_logits[v] - ref_logits[v]));
		CHECK(max_diff < 1e-4f, "Gemma 1 CpuRefBackend matches naive FP32 oracle");
		::unlink(path.c_str());
	}

	/* 2. Gemma 2 (4-norm, custom attn scale, attn & final softcaps, 1:1 SWA, chunk=1 vs chunk=7 past 3*W+11, extract_last_hidden pre-softcap) */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Gemma;
		cfg.n_layers = 2u;
		cfg.d_model = 16u;
		cfg.d_ff = 32u;
		cfg.n_heads = 2u;
		cfg.n_kv_heads = 1u;
		cfg.head_dim = 8u;
		cfg.rotary_dim = 8u;
		cfg.vocab_size = 24u;
		cfg.rms_eps = 1e-6f;
		cfg.rope_theta = 10000.0f;
		cfg.rope_neox = true;
		cfg.tied_embeddings = true;
		cfg.embed_scale = std::sqrt(16.0f);
		cfg.has_post_norms = true;
		cfg.ffn_act = FfnActivation::GeGluTanh;
		cfg.attn_scale_override = 1.0f / std::sqrt(12.0f); /* != 1/sqrt(8) */
		cfg.attn_logit_softcap = 50.0f;
		cfg.final_logit_softcap = 30.0f;
		cfg.sliding_window = 4u;
		cfg.layer_sliding_windows = {4u, 0u};

		const auto w = make_deterministic_gemma_weights(cfg, 202u);
		const std::string path = base + "_g2.gguf";
		write_synthetic_gemma_gguf(path, "gemma2", cfg, w, true);

		std::unique_ptr<ModelStore> store;
		ModelConfig loaded_cfg{};
		CHECK(open_model_store(path, store, nullptr) == 0 &&
		              store->parse_model_config(loaded_cfg, nullptr) == 0,
		      "open & parse g2 gguf");

		std::vector<int32_t> toks;
		for (int i = 0; i < 23; i++) /* 3 * W + 11 = 23 */
			toks.push_back((i * 7 + 3) % static_cast<int>(cfg.vocab_size));

		auto be1 = create_cpu_backend();
		auto be7 = create_cpu_backend();
		CHECK(be1->load_model(*store, loaded_cfg, 0u, loaded_cfg.n_layers, true, true) ==
		                      0 &&
		              be7->load_model(*store, loaded_cfg, 0u, loaded_cfg.n_layers, true,
		                              true) == 0,
		      "load g2 cpu");
		KvPoolConfig kv{64u,
		                1u,
		                0u,
		                KvCacheType::F16,
		                KvCacheType::F16,
		                RecurrentStateFormat::Fp32,
		                RecurrentStateFormat::Fp32,
		                8u};
		CHECK(be1->alloc_state_paged(kv) == 0 && be7->alloc_state_paged(kv) == 0,
		      "alloc g2 kv");

		std::vector<float> logits1, logits7, ref_hidden, ref_logits;
		std::vector<float> hidden1(cfg.d_model, 0.0f), hidden7(cfg.d_model, 0.0f);
		run_cpu_chunks(*be1, toks, 1u, loaded_cfg.n_layers, 0u, cfg.vocab_size, logits1,
		               &hidden1);
		run_cpu_chunks(*be7, toks, 7u, loaded_cfg.n_layers, 0u, cfg.vocab_size, logits7,
		               &hidden7);
		naive_gemma_forward(loaded_cfg, w, toks, ref_hidden, ref_logits);

		float max_d1 = 0.0f, max_d7 = 0.0f, max_hd = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++) {
			max_d1 = std::max(max_d1, std::fabs(logits1[v] - ref_logits[v]));
			max_d7 = std::max(max_d7, std::fabs(logits7[v] - ref_logits[v]));
		}
		for (uint32_t i = 0u; i < cfg.d_model; i++)
			max_hd = std::max(max_hd, std::fabs(hidden7[i] - ref_hidden[i]));
		CHECK(max_d1 < 1e-4f, "Gemma 2 chunk=1 matches naive FP32 oracle past 3*W+11");
		CHECK(max_d7 < 1e-4f, "Gemma 2 chunk=7 matches naive FP32 oracle past 3*W+11");
		CHECK(max_hd < 1e-4f,
		      "Gemma 2 extract_last_hidden matches pre-head post-norm oracle");
		::unlink(path.c_str());
	}

	/* 3. Gemma 3 (6 layers 5:1 SWA, QK-norm, local 10k vs global 1e6 + Linear 8x, GGUF vs HF multimodal safetensors parity + StateSnapshot) */
	{
		ModelConfig cfg{};
		cfg.arch = ArchKind::Gemma;
		cfg.n_layers = 6u;
		cfg.d_model = 16u;
		cfg.d_ff = 32u;
		cfg.n_heads = 2u;
		cfg.n_kv_heads = 1u;
		cfg.head_dim = 8u;
		cfg.rotary_dim = 8u;
		cfg.vocab_size = 24u;
		cfg.rms_eps = 1e-6f;
		cfg.rope_theta = 1000000.0f;
		cfg.rope_theta_local = 10000.0f;
		cfg.rope_scaling.type = RopeScalingType::Linear;
		cfg.rope_scaling.factor = 8.0f;
		cfg.rope_neox = true;
		cfg.tied_embeddings = true;
		cfg.has_qk_norm = true;
		cfg.embed_scale = std::sqrt(16.0f);
		cfg.has_post_norms = true;
		cfg.ffn_act = FfnActivation::GeGluTanh;
		cfg.sliding_window = 4u;
		cfg.layer_sliding_windows = {4u, 4u, 4u, 4u, 4u, 0u};

		const auto w = make_deterministic_gemma_weights(cfg, 303u);
		const std::string gguf_path = base + "_g3.gguf";
		write_synthetic_gemma_gguf(gguf_path, "gemma3", cfg, w, true);

		const std::string hf_dir = base + "_g3_hf";
		::mkdir(hf_dir.c_str(), 0755);
		{
			const std::string cfg_json = R"({
				"model_type": "gemma3",
				"vision_config": {"hidden_size": 8},
				"text_config": {
					"model_type": "gemma3_text",
					"vocab_size": 24,
					"num_hidden_layers": 6,
					"hidden_size": 16,
					"intermediate_size": 32,
					"num_attention_heads": 2,
					"num_key_value_heads": 1,
					"head_dim": 8,
					"rms_norm_eps": 1e-6,
					"rope_theta": 1000000.0,
					"rope_local_base_freq": 10000.0,
					"rope_scaling": {"rope_type": "linear", "factor": 8.0},
					"sliding_window": 4,
					"attn_logit_softcapping": null,
					"final_logit_softcapping": null
				}
			})";
			FILE *f = std::fopen((hf_dir + "/config.json").c_str(), "wb");
			CHECK(f != nullptr, "open g3 hf config.json");
			if (f) {
				std::fwrite(cfg_json.data(), 1u, cfg_json.size(), f);
				std::fclose(f);
			}

			auto sub_one = [](const std::vector<float> &in) {
				std::vector<float> out(in.size());
				for (size_t i = 0; i < in.size(); i++)
					out[i] = in[i] - 1.0f;
				return out;
			};

			MiniSafetensorsWriter sw;
			const uint64_t d = cfg.d_model;
			const uint64_t ff = cfg.d_ff;
			const uint64_t qd = static_cast<uint64_t>(cfg.n_heads) * cfg.head_dim;
			const uint64_t kvd = static_cast<uint64_t>(cfg.n_kv_heads) * cfg.head_dim;
			sw.add_f32("vision_tower.vision_model.dummy.weight", {8u},
			           std::vector<float>(8u, 0.5f));
			sw.add_f32("language_model.model.embed_tokens.weight", {cfg.vocab_size, d},
			           w.embd);
			sw.add_f32("language_model.model.norm.weight", {d}, sub_one(w.out_norm));
			for (uint32_t l = 0u; l < cfg.n_layers; l++) {
				const std::string lp =
					"language_model.model.layers." + std::to_string(l) + ".";
				const auto &lw = w.layers[l];
				sw.add_f32(lp + "input_layernorm.weight", {d},
				           sub_one(lw.attn_norm));
				sw.add_f32(lp + "post_attention_layernorm.weight", {d},
				           sub_one(lw.attn_post_norm));
				sw.add_f32(lp + "pre_feedforward_layernorm.weight", {d},
				           sub_one(lw.ffn_norm));
				sw.add_f32(lp + "post_feedforward_layernorm.weight", {d},
				           sub_one(lw.ffn_post_norm));
				sw.add_f32(lp + "self_attn.q_norm.weight", {cfg.head_dim},
				           sub_one(lw.q_norm));
				sw.add_f32(lp + "self_attn.k_norm.weight", {cfg.head_dim},
				           sub_one(lw.k_norm));
				sw.add_f32(lp + "self_attn.q_proj.weight", {qd, d}, lw.wq);
				sw.add_f32(lp + "self_attn.k_proj.weight", {kvd, d}, lw.wk);
				sw.add_f32(lp + "self_attn.v_proj.weight", {kvd, d}, lw.wv);
				sw.add_f32(lp + "self_attn.o_proj.weight", {d, qd}, lw.wo);
				sw.add_f32(lp + "mlp.gate_proj.weight", {ff, d}, lw.wgate);
				sw.add_f32(lp + "mlp.up_proj.weight", {ff, d}, lw.wup);
				sw.add_f32(lp + "mlp.down_proj.weight", {d, ff}, lw.wdown);
			}
			CHECK(sw.write_file(hf_dir + "/model.safetensors"),
			      "write g3 hf safetensors");
		}

		std::unique_ptr<ModelStore> store_gguf, store_hf;
		ModelConfig cfg_gguf{}, cfg_hf{};
		std::string err;
		CHECK(open_model_store(gguf_path, store_gguf, &err) == 0 &&
		              store_gguf->parse_model_config(cfg_gguf, &err) == 0,
		      "open & parse g3 gguf");
		CHECK(open_model_store(hf_dir, store_hf, &err) == 0 &&
		              store_hf->parse_model_config(cfg_hf, &err) == 0,
		      "open & parse g3 hf safetensors");
		CHECK(cfg_gguf.has_qk_norm && cfg_hf.has_qk_norm, "both g3 stores have QK-norm");

		auto be_gguf = create_cpu_backend();
		auto be_hf = create_cpu_backend();
		CHECK(be_gguf->load_model(*store_gguf, cfg_gguf, 0u, cfg.n_layers, true, true) ==
		                      0 &&
		              be_hf->load_model(*store_hf, cfg_hf, 0u, cfg.n_layers, true, true) ==
		                      0,
		      "load g3 gguf & hf cpu backends");

		KvPoolConfig kv{64u,
		                2u,
		                0u,
		                KvCacheType::F16,
		                KvCacheType::F16,
		                RecurrentStateFormat::Fp32,
		                RecurrentStateFormat::Fp32,
		                8u};
		CHECK(be_gguf->alloc_state_paged(kv) == 0 && be_hf->alloc_state_paged(kv) == 0,
		      "alloc g3 kv");

		std::vector<int32_t> toks;
		for (int i = 0; i < 19; i++)
			toks.push_back((i * 5 + 1) % static_cast<int>(cfg.vocab_size));

		std::vector<float> l_gguf, l_hf, ref_hidden, ref_logits;
		run_cpu_chunks(*be_gguf, toks, 5u, cfg.n_layers, 0u, cfg.vocab_size, l_gguf);
		run_cpu_chunks(*be_hf, toks, 5u, cfg.n_layers, 0u, cfg.vocab_size, l_hf);
		naive_gemma_forward(cfg_gguf, w, toks, ref_hidden, ref_logits);

		float diff_gh = 0.0f, diff_ref = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++) {
			diff_gh = std::max(diff_gh, std::fabs(l_gguf[v] - l_hf[v]));
			diff_ref = std::max(diff_ref, std::fabs(l_gguf[v] - ref_logits[v]));
		}
		CHECK(diff_gh < 1e-5f,
		      "Gemma 3 GGUF and HF multimodal safetensors produce identical logits");
		CHECK(diff_ref < 1e-4f, "Gemma 3 CpuRefBackend matches naive FP32 oracle");

		/* StateSnapshot capture/restore parity past 3*W */
		StateSnapshot snap;
		const uint32_t seq_len = static_cast<uint32_t>(toks.size());
		CHECK(be_gguf->capture_state_snapshot_slot(0u, seq_len, 0u, snap) == 0,
		      "capture g3 snapshot");
		CHECK(be_gguf->restore_state_snapshot_slot(1u, snap, seq_len, 0u) == 0,
		      "restore g3 snapshot");
		const int32_t next_tok = 7;
		std::vector<float> d0(cfg.vocab_size), d1(cfg.vocab_size);
		CHECK(be_gguf->embed_tokens(&next_tok, 1u) == 0 &&
		              be_gguf->run_layer_range_slot(0u, cfg.n_layers, 0u, seq_len, 1u) ==
		                      0 &&
		              be_gguf->final_norm_and_lm_head(1u, true, d0.data()) == 0,
		      "decode g3 slot 0");
		CHECK(be_gguf->embed_tokens(&next_tok, 1u) == 0 &&
		              be_gguf->run_layer_range_slot(0u, cfg.n_layers, 1u, seq_len, 1u) ==
		                      0 &&
		              be_gguf->final_norm_and_lm_head(1u, true, d1.data()) == 0,
		      "decode g3 slot 1");
		float snap_diff = 0.0f;
		for (uint32_t v = 0u; v < cfg.vocab_size; v++)
			snap_diff = std::max(snap_diff, std::fabs(d0[v] - d1[v]));
		CHECK(snap_diff == 0.0f, "Gemma 3 snapshot restore continues bit-exact decode");

		::unlink(gguf_path.c_str());
		::unlink((hf_dir + "/config.json").c_str());
		::unlink((hf_dir + "/model.safetensors").c_str());
		::rmdir(hf_dir.c_str());
	}
}

void test_gemma_model_fit_and_tool_call()
{
	/* 1. model_fit bounded SWA ring sizing for Gemma 2 (1:1 SWA/full) and Gemma 3 (5:1 SWA/full) */
	class EmptyStore : public ModelStore
	{
	public:
		bool is_open() const override
		{
			return true;
		}
		size_t file_size() const override
		{
			return 0u;
		}
		size_t shard_count() const override
		{
			return 1u;
		}
		int parse_model_config(ModelConfig &, std::string *) const override
		{
			return -ENOTSUP;
		}
		const TensorView *find_tensor(const std::string &) const override
		{
			return nullptr;
		}
		void for_each_tensor(const std::function<void(const std::string &,
		                                              const TensorView &)> &) const override
		{
		}
		int materialize_tensor(const TensorView &, std::vector<uint8_t> &, const uint8_t **,
		                       size_t *, std::string *) const override
		{
			return -ENOTSUP;
		}
	};
	EmptyStore store;

	/* Gemma 2 27B: 46 layers, alternating 23 SWA (W=4096) + 23 full */
	{
		ModelConfig g2{};
		g2.arch = ArchKind::Gemma;
		g2.n_layers = 46u;
		g2.d_model = 4608u;
		g2.d_ff = 36864u;
		g2.n_heads = 32u;
		g2.n_kv_heads = 16u;
		g2.head_dim = 128u;
		g2.max_seq_len = 8192u;
		g2.sliding_window = 4096u;
		g2.layer_sliding_windows.resize(46u, 0u);
		for (uint32_t l = 0u; l < 46u; l++)
			g2.layer_sliding_windows[l] = ((l & 1u) == 0u) ? 4096u : 0u;

		ModelFootprint fp{};
		CHECK(inspect_model_footprint_store(store, g2, KvCacheType::F16, KvCacheType::F16,
		                                    fp) == 0,
		      "model_fit Gemma 2 27B footprint succeeds");
		const uint64_t row_bytes = 16ull * (256ull + 256ull);
		CHECK(fp.kv_bytes_per_token == 23ull * row_bytes,
		      "Gemma 2 27B charges kv_bytes_per_token only for 23 full-attention layers");
		const uint64_t exp_rblks =
			KvBlockPool::swa_ring_blocks_for(4096u, 8192u, kDefaultPrefillChunk);
		CHECK(exp_rblks == 265u && exp_rblks < KvBlockPool::blocks_for_tokens(8192u),
		      "Gemma 2 27B SWA ring bounded at 265 blocks (< 512 full-context blocks)");
		CHECK(fp.recurrent_state_per_slot == 23ull * exp_rblks * kKvBlockSize * row_bytes,
		      "Gemma 2 27B bounds 23 SWA layers in recurrent_state_per_slot");
	}

	/* Gemma 3 27B: 62 layers, 5:1 SWA (52 SWA W=1024 + 10 full), 128K context */
	{
		ModelConfig g3{};
		g3.arch = ArchKind::Gemma;
		g3.n_layers = 62u;
		g3.d_model = 5376u;
		g3.d_ff = 21504u;
		g3.n_heads = 32u;
		g3.n_kv_heads = 16u;
		g3.head_dim = 128u;
		g3.max_seq_len = 131072u;
		g3.sliding_window = 1024u;
		g3.layer_sliding_windows.resize(62u, 0u);
		uint64_t n_full = 0u, n_swa = 0u;
		for (uint32_t l = 0u; l < 62u; l++) {
			const bool is_full = (((l + 1u) % 6u) == 0u);
			g3.layer_sliding_windows[l] = is_full ? 0u : 1024u;
			if (is_full)
				n_full++;
			else
				n_swa++;
		}
		CHECK(n_full == 10u && n_swa == 52u,
		      "Gemma 3 27B 62-layer 5:1 split = 52 SWA + 10 full");

		ModelFootprint fp{};
		CHECK(inspect_model_footprint_store(store, g3, KvCacheType::F16, KvCacheType::F16,
		                                    fp) == 0,
		      "model_fit Gemma 3 27B footprint succeeds");
		const uint64_t row_bytes = 16ull * (256ull + 256ull);
		CHECK(fp.kv_bytes_per_token == n_full * row_bytes,
		      "Gemma 3 27B charges kv_bytes_per_token only for 10 full-attention layers");
		const uint64_t exp_rblks =
			KvBlockPool::swa_ring_blocks_for(1024u, 131072u, kDefaultPrefillChunk);
		CHECK(exp_rblks == 73u && exp_rblks < KvBlockPool::blocks_for_tokens(131072u),
		      "Gemma 3 27B SWA ring bounded at 73 blocks (< 8192 full-context blocks)");
		CHECK(fp.recurrent_state_per_slot == n_swa * exp_rblks * kKvBlockSize * row_bytes,
		      "Gemma 3 27B bounds 52 SWA layers in recurrent_state_per_slot");
	}

	/* 2. Gemma <start_function_call> tool-call auto-detection & incremental parser round-trip */
	{
		Tokenizer tok;
		const ResolvedToolFormat rf =
			resolve_tool_call_format("auto", "", tok, ArchKind::Gemma);
		CHECK(rf.format == ToolCallFormat::Gemma,
		      "resolve_tool_call_format auto-selects Gemma for ArchKind::Gemma");

		std::vector<ToolFunction> tools;
		ToolFunction tf{};
		tf.name = "get_weather";
		tf.description = "Fetch current weather";
		tools.push_back(tf);

		ToolCallStreamParser parser(rf.format, &tools);
		const std::string stream =
			"<start_function_call>call:get_weather{city:<escape>Paris, FR<escape>,"
			"units:<escape>celsius<escape>}<end_function_call>";
		std::string content;
		std::vector<ParsedToolCall> calls;
		for (size_t off = 0u; off < stream.size(); off += 7u) {
			const size_t n = std::min<size_t>(7u, stream.size() - off);
			parser.feed(std::string_view(stream.data() + off, n), content, calls);
		}
		parser.finish(content, calls);

		CHECK(parser.saw_tool_call(), "Gemma parser saw tool call");
		CHECK(content.empty(), "Gemma tool call emits no spurious prose content");
		CHECK(calls.size() == 1u && calls[0].name == "get_weather",
		      "Gemma tool call name parsed");
		if (calls.size() == 1u) {
			JsonValue args;
			CHECK(json_parse(calls[0].arguments, args, nullptr) == 0 &&
			              args.is_object(),
			      "Gemma tool call arguments valid JSON object");
			const JsonValue *city = args.find("city");
			const JsonValue *units = args.find("units");
			CHECK(city && city->is_string() && city->as_string() == "Paris, FR",
			      "Gemma <escape> city unescaped");
			CHECK(units && units->is_string() && units->as_string() == "celsius",
			      "Gemma <escape> units unescaped");
		}
	}
}

} /* namespace */

int main()
{
	test_gemma_contracts_and_manifest();
	test_gemma_hf_loaders();
	test_gemma_gguf_loaders();
	test_gemma_tokenizer();
	test_gemma_cpu_oracle();
	test_gemma_model_fit_and_tool_call();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_gemma: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_gemma: ALL PASS\n");
	return 0;
}
