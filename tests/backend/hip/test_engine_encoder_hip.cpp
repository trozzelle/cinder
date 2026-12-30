/*
 * Cinder: tests/test_engine_encoder_hip.cpp
 *
 * Live R9700 HIP parity of the dedicated embedding / bidirectional encoder family against the CpuRefBackend FP32
 * oracle: BERT, XLM-RoBERTa, ModernBERT (fused Wqkv / Wi, dual-theta RoPE, global + local sliding window),
 * bidirectional EmbeddingGemma (+ SentenceTransformers Dense stack) and headless Qwen3-Embedding, each at
 * N = 1, 7, 33 and 140 tokens. Asserts per-model max |diff| < 1e-4, cosine similarity > 0.9999, a KV-block-free
 * pool for the bidirectional models and -ENOTSUP from the LM head of every headless checkpoint.
 *
 * Skips (exit 0) when no live R9700 device is attached unless CINDER_REQUIRE_HIP=1. Honors CINDER_HIP_LIB and
 * CINDER_HSACO like the other live HIP suites.
 */
#include "backend/common/backend.h"
#include "formats/encoder_model.h"
#include "backend/common/kv_block_pool.h"
#include "core/model_config.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cerrno>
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

std::string env_or(const char *name, const char *fallback)
{
	const char *v = std::getenv(name);
	return (v && v[0]) ? std::string(v) : std::string(fallback);
}

std::unique_ptr<ComputeBackend> make_hip()
{
	return create_hip_backend(env_or("CINDER_HIP_LIB", ""), env_or("CINDER_HSACO", ""));
}

struct ScopedTempDir {
	std::string path;
	explicit ScopedTempDir(const std::string &tag)
	{
		path = "/tmp/cinder_test_enc_hip_" + tag + "_" + std::to_string(::getpid());
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
		std::filesystem::create_directories(path, ec);
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
	}
};

bool write_text(const std::string &path, const std::string &body)
{
	std::error_code ec;
	std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
	std::ofstream f(path, std::ios::binary | std::ios::trunc);
	if (!f)
		return false;
	f.write(body.data(), static_cast<std::streamsize>(body.size()));
	return static_cast<bool>(f);
}

/* Minimal deterministic F32 safetensors writer */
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
		entries.push_back({name, shape, vals});
	}

	void add_det(const std::string &name, const std::vector<uint64_t> &shape, uint32_t seed,
	             float scale = 0.1f)
	{
		uint64_t ne = 1u;
		for (uint64_t d : shape)
			ne *= d;
		std::vector<float> vals(static_cast<size_t>(ne));
		uint32_t s = seed ? seed : 1u;
		for (size_t i = 0; i < vals.size(); i++) {
			s = s * 1664525u + 1013904223u;
			const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
			vals[i] = u * scale;
		}
		entries.push_back({name, shape, std::move(vals)});
	}

	bool write_file(const std::string &path) const
	{
		std::error_code ec;
		std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
		std::string hdr = "{";
		uint64_t off = 0u;
		for (size_t i = 0; i < entries.size(); i++) {
			const Entry &e = entries[i];
			const uint64_t nb = static_cast<uint64_t>(e.vals.size()) * sizeof(float);
			if (i > 0)
				hdr += ",";
			hdr += "\"" + e.name + "\":{\"dtype\":\"F32\",\"shape\":[";
			for (size_t j = 0; j < e.shape.size(); j++) {
				if (j > 0)
					hdr += ",";
				hdr += std::to_string(e.shape[j]);
			}
			hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
			       std::to_string(off + nb) + "]}";
			off += nb;
		}
		hdr += "}";
		const uint64_t hlen = hdr.size();
		std::ofstream f(path, std::ios::binary | std::ios::trunc);
		if (!f)
			return false;
		f.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
		f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
		for (const Entry &e : entries) {
			f.write(reinterpret_cast<const char *>(e.vals.data()),
			        static_cast<std::streamsize>(e.vals.size() * sizeof(float)));
		}
		return static_cast<bool>(f);
	}
};

constexpr uint32_t kV = 64u, kD = 32u, kF = 64u, kL = 2u;
constexpr uint32_t kMaxPos = 256u;

void write_bert_like_dir(const std::string &dir, bool is_roberta, uint32_t D = kD, uint32_t H = 4u,
                         uint32_t F = kF)
{
	const std::string model_type = is_roberta ? "xlm-roberta" : "bert";
	const std::string arch = is_roberta ? "XLMRobertaModel" : "BertModel";
	const uint32_t pos_rows = is_roberta ? kMaxPos + 2u : kMaxPos;
	const std::string pfx = is_roberta ? "roberta." : "bert.";
	std::string cfg = "{";
	cfg += "\"model_type\":\"" + model_type + "\",";
	cfg += "\"architectures\":[\"" + arch + "\"],";
	cfg += "\"hidden_size\":" + std::to_string(D) +
	       ",\"num_hidden_layers\":2,\"num_attention_heads\":" + std::to_string(H) + ",";
	cfg += "\"intermediate_size\":" + std::to_string(F) + ",\"vocab_size\":64,";
	cfg += "\"max_position_embeddings\":" + std::to_string(pos_rows) + ",";
	cfg += "\"type_vocab_size\":" + std::string(is_roberta ? "1" : "2") + ",";
	if (is_roberta)
		cfg += "\"pad_token_id\":1,";
	cfg += "\"layer_norm_eps\":1e-5,\"hidden_act\":\"gelu\"}";
	CHECK(write_text(dir + "/config.json", cfg), "write bert-like config.json");

	MiniSafetensorsWriter w;
	w.add_det(pfx + "embeddings.word_embeddings.weight", {kV, D}, 101u);
	w.add_det(pfx + "embeddings.position_embeddings.weight", {pos_rows, D}, 102u);
	w.add_det(pfx + "embeddings.token_type_embeddings.weight", {is_roberta ? 1u : 2u, D}, 103u);
	w.add_det(pfx + "embeddings.LayerNorm.weight", {D}, 105u, 0.3f);
	w.add_det(pfx + "embeddings.LayerNorm.bias", {D}, 104u, 0.05f);
	for (uint32_t l = 0; l < kL; l++) {
		const std::string lp = pfx + "encoder.layer." + std::to_string(l) + ".";
		const uint32_t s = 200u + l * 30u;
		w.add_det(lp + "attention.self.query.weight", {D, D}, s + 1u);
		w.add_det(lp + "attention.self.query.bias", {D}, s + 2u, 0.05f);
		w.add_det(lp + "attention.self.key.weight", {D, D}, s + 3u);
		w.add_det(lp + "attention.self.key.bias", {D}, s + 4u, 0.05f);
		w.add_det(lp + "attention.self.value.weight", {D, D}, s + 5u);
		w.add_det(lp + "attention.self.value.bias", {D}, s + 6u, 0.05f);
		w.add_det(lp + "attention.output.dense.weight", {D, D}, s + 7u);
		w.add_det(lp + "attention.output.dense.bias", {D}, s + 8u, 0.05f);
		w.add_det(lp + "attention.output.LayerNorm.weight", {D}, s + 15u, 0.3f);
		w.add_det(lp + "attention.output.LayerNorm.bias", {D}, s + 9u, 0.05f);
		w.add_det(lp + "intermediate.dense.weight", {F, D}, s + 10u);
		w.add_det(lp + "intermediate.dense.bias", {F}, s + 11u, 0.05f);
		w.add_det(lp + "output.dense.weight", {D, F}, s + 12u);
		w.add_det(lp + "output.dense.bias", {D}, s + 13u, 0.05f);
		w.add_det(lp + "output.LayerNorm.weight", {D}, s + 16u, 0.3f);
		w.add_det(lp + "output.LayerNorm.bias", {D}, s + 14u, 0.05f);
	}
	CHECK(w.write_file(dir + "/model.safetensors"), "write bert-like safetensors");
}

void write_modernbert_dir(const std::string &dir)
{
	const std::string cfg = R"({
		"model_type": "modernbert",
		"architectures": ["ModernBertModel"],
		"hidden_size": 32,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"intermediate_size": 64,
		"vocab_size": 64,
		"max_position_embeddings": 256,
		"norm_eps": 1e-5,
		"global_rope_theta": 160000.0,
		"local_rope_theta": 10000.0,
		"global_attn_every_n_layers": 2,
		"local_attention": 4
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write modernbert config.json");

	MiniSafetensorsWriter w;
	w.add_det("model.embeddings.tok_embeddings.weight", {kV, kD}, 301u);
	w.add_det("model.embeddings.norm.weight", {kD}, 302u, 0.3f);
	for (uint32_t l = 0; l < kL; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 400u + l * 20u;
		if (l > 0u)
			w.add_det(lp + "attn_norm.weight", {kD}, s + 5u, 0.3f);
		w.add_det(lp + "attn.Wqkv.weight", {3u * kD, kD}, s + 1u);
		w.add_det(lp + "attn.Wo.weight", {kD, kD}, s + 2u);
		w.add_det(lp + "mlp_norm.weight", {kD}, s + 6u, 0.3f);
		w.add_det(lp + "mlp.Wi.weight", {2u * kF, kD}, s + 3u);
		w.add_det(lp + "mlp.Wo.weight", {kD, kF}, s + 4u);
	}
	w.add_det("model.final_norm.weight", {kD}, 495u, 0.3f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write modernbert safetensors");
}

void write_embeddinggemma_dir(const std::string &dir)
{
	const uint32_t H = 4u, KV = 2u, HD = 8u;
	const std::string cfg = R"({
		"model_type": "gemma3_text",
		"architectures": ["Gemma3TextModel"],
		"use_bidirectional_attention": true,
		"hidden_size": 32,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 8,
		"intermediate_size": 64,
		"vocab_size": 64,
		"max_position_embeddings": 256,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0,
		"rope_local_base_freq": 10000.0,
		"sliding_window": 3,
		"sliding_window_pattern": 2,
		"query_pre_attn_scalar": 8.0
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write gemma3 config.json");

	const std::string modules = R"([
		{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
		{"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
		{"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"},
		{"idx": 3, "name": "3", "path": "3_Dense", "type": "sentence_transformers.models.Dense"},
		{"idx": 4, "name": "4", "path": "4_Normalize", "type": "sentence_transformers.models.Normalize"}
	])";
	CHECK(write_text(dir + "/modules.json", modules), "write modules.json");
	CHECK(write_text(dir + "/1_Pooling/config.json",
	                 R"({"pooling_mode_mean_tokens": true, "pooling_mode_cls_token": false})"),
	      "write 1_Pooling/config.json");
	CHECK(write_text(
		      dir + "/2_Dense/config.json",
		      R"({"in_features": 32, "out_features": 24, "bias": false, "activation_function": "torch.nn.modules.linear.Identity"})"),
	      "write 2_Dense/config.json");
	CHECK(write_text(
		      dir + "/3_Dense/config.json",
		      R"({"in_features": 24, "out_features": 16, "bias": false, "activation_function": "torch.nn.modules.linear.Identity"})"),
	      "write 3_Dense/config.json");
	MiniSafetensorsWriter d2, d3;
	d2.add_det("linear.weight", {24u, 32u}, 580u);
	d3.add_det("linear.weight", {16u, 24u}, 581u);
	CHECK(d2.write_file(dir + "/2_Dense/model.safetensors"), "write 2_Dense/model.safetensors");
	CHECK(d3.write_file(dir + "/3_Dense/model.safetensors"), "write 3_Dense/model.safetensors");

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {kV, kD}, 501u);
	for (uint32_t l = 0; l < kL; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 510u + l * 20u;
		w.add_det(lp + "input_layernorm.weight", {kD}, s + 11u, 0.1f);
		w.add_det(lp + "post_attention_layernorm.weight", {kD}, s + 12u, 0.1f);
		w.add_det(lp + "pre_feedforward_layernorm.weight", {kD}, s + 13u, 0.1f);
		w.add_det(lp + "post_feedforward_layernorm.weight", {kD}, s + 14u, 0.1f);
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, kD}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, kD}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, kD}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {kD, H * HD}, s + 4u);
		w.add_det(lp + "self_attn.q_norm.weight", {HD}, s + 15u, 0.1f);
		w.add_det(lp + "self_attn.k_norm.weight", {HD}, s + 16u, 0.1f);
		w.add_det(lp + "mlp.gate_proj.weight", {kF, kD}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {kF, kD}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {kD, kF}, s + 7u);
	}
	w.add_det("model.norm.weight", {kD}, 599u, 0.1f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write gemma3 safetensors");
}

void write_embeddinggemma_hd256_dir(const std::string &dir)
{
	const uint32_t D = 256u, H = 4u, KV = 2u, HD = 256u, F = 128u;
	const std::string cfg = R"({
		"model_type": "gemma3_text",
		"architectures": ["Gemma3TextModel"],
		"use_bidirectional_attention": true,
		"hidden_size": 256,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 256,
		"intermediate_size": 128,
		"vocab_size": 64,
		"max_position_embeddings": 256,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0,
		"rope_local_base_freq": 10000.0,
		"sliding_window": 9,
		"sliding_window_pattern": 2,
		"query_pre_attn_scalar": 256.0
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write gemma3 hd256 config.json");

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {kV, D}, 701u);
	for (uint32_t l = 0; l < kL; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 710u + l * 20u;
		w.add_det(lp + "input_layernorm.weight", {D}, s + 11u, 0.1f);
		w.add_det(lp + "post_attention_layernorm.weight", {D}, s + 12u, 0.1f);
		w.add_det(lp + "pre_feedforward_layernorm.weight", {D}, s + 13u, 0.1f);
		w.add_det(lp + "post_feedforward_layernorm.weight", {D}, s + 14u, 0.1f);
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, D}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, D}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, D}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {D, H * HD}, s + 4u);
		w.add_det(lp + "self_attn.q_norm.weight", {HD}, s + 15u, 0.1f);
		w.add_det(lp + "self_attn.k_norm.weight", {HD}, s + 16u, 0.1f);
		w.add_det(lp + "mlp.gate_proj.weight", {F, D}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {F, D}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {D, F}, s + 7u);
	}
	w.add_det("model.norm.weight", {D}, 799u, 0.1f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write gemma3 hd256 safetensors");
}

void write_headless_qwen3_dir(const std::string &dir)
{
	const uint32_t H = 4u, KV = 2u, HD = 8u;
	const std::string cfg = R"({
		"model_type": "qwen3",
		"architectures": ["Qwen3Model"],
		"tie_word_embeddings": false,
		"hidden_size": 32,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 8,
		"intermediate_size": 64,
		"vocab_size": 64,
		"max_position_embeddings": 256,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write headless qwen3 config.json");

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {kV, kD}, 601u);
	for (uint32_t l = 0; l < kL; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 610u + l * 20u;
		w.add_det(lp + "input_layernorm.weight", {kD}, s + 11u, 0.3f);
		w.add_det(lp + "post_attention_layernorm.weight", {kD}, s + 12u, 0.3f);
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, kD}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, kD}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, kD}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {kD, H * HD}, s + 4u);
		w.add_det(lp + "self_attn.q_norm.weight", {HD}, s + 13u, 0.3f);
		w.add_det(lp + "self_attn.k_norm.weight", {HD}, s + 14u, 0.3f);
		w.add_det(lp + "mlp.gate_proj.weight", {kF, kD}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {kF, kD}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {kD, kF}, s + 7u);
	}
	w.add_det("model.norm.weight", {kD}, 699u, 0.3f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write headless qwen3 safetensors");
}

struct ParityStats {
	double max_abs_diff = 0.0;
	double cosine = 0.0;
};

ParityStats compare(const std::vector<float> &a, const std::vector<float> &b)
{
	ParityStats st{};
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0; i < a.size(); i++) {
		st.max_abs_diff =
			std::max(st.max_abs_diff, std::fabs(static_cast<double>(a[i]) - b[i]));
		dot += static_cast<double>(a[i]) * b[i];
		na += static_cast<double>(a[i]) * a[i];
		nb += static_cast<double>(b[i]) * b[i];
	}
	st.cosine = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
	return st;
}

struct Backends {
	std::unique_ptr<ComputeBackend> cpu;
	std::unique_ptr<ComputeBackend> hip;
};

bool run_hidden(ComputeBackend &be, const ModelConfig &cfg, const std::vector<int32_t> &tokens,
                const std::vector<int32_t> &types, bool use_types, std::vector<float> &out,
                const char *tag)
{
	const uint32_t N = static_cast<uint32_t>(tokens.size());
	const int erc = use_types ? be.embed_tokens_with_types(tokens.data(), types.data(), N)
	                          : be.embed_tokens(tokens.data(), N);
	if (erc != 0) {
		std::fprintf(stderr, "%s: embed failed rc=%d\n", tag, erc);
		g_failures++;
		return false;
	}
	const int rrc = be.run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, N);
	if (rrc != 0) {
		std::fprintf(stderr, "%s: run_layer_range_slot failed rc=%d\n", tag, rrc);
		g_failures++;
		return false;
	}
	out.assign(static_cast<size_t>(N) * cfg.d_model, 0.0f);
	const int xrc = be.extract_last_hidden(N, out.data());
	if (xrc != 0) {
		std::fprintf(stderr, "%s: extract_last_hidden failed rc=%d\n", tag, xrc);
		g_failures++;
		return false;
	}
	return true;
}

void run_model(const char *name, const std::string &dir, bool use_types, bool bidirectional,
               bool check_dense)
{
	std::string err;
	std::unique_ptr<ModelStore> st;
	if (open_model_store(dir, st, &err) != 0) {
		std::fprintf(stderr, "%s: open_model_store failed: %s\n", name, err.c_str());
		g_failures++;
		return;
	}
	ModelConfig cfg{};
	if (st->parse_model_config(cfg, &err) != 0) {
		std::fprintf(stderr, "%s: parse_model_config failed: %s\n", name, err.c_str());
		g_failures++;
		return;
	}
	CHECK(cfg.is_bidirectional() == bidirectional, "bidirectional flag");

	auto cpu = create_cpu_backend();
	auto hip = make_hip();
	if (!hip) {
		std::fprintf(stderr, "%s: HIP backend vanished\n", name);
		g_failures++;
		return;
	}
	/* FP32 parity gate: keep the causal (headless Qwen3) projections off the FP16 matrix-core tiles too. */
	CHECK(hip->set_matmul_path(MatmulPath::Scalar) == 0, "hip scalar matmul path");
	KvPoolConfig kpc{};
	kpc.max_seq_len = cfg.max_seq_len;
	kpc.max_slots = 1u;
	int rc = cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true);
	CHECK(rc == 0, "cpu load_model");
	rc = hip->load_model(*st, cfg, 0u, cfg.n_layers, true, true);
	if (rc != 0) {
		std::fprintf(stderr, "%s: hip load_model failed rc=%d\n", name, rc);
		g_failures++;
		return;
	}
	CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state_paged");
	rc = hip->alloc_state_paged(kpc);
	if (rc != 0) {
		std::fprintf(stderr, "%s: hip alloc_state_paged failed rc=%d\n", name, rc);
		g_failures++;
		return;
	}
	if (bidirectional)
		CHECK(hip->kv_pool_stats().total_blocks == 0u,
		      "bidirectional model owns no KV blocks");

	std::vector<float> logits(cfg.vocab_size);
	CHECK(hip->final_norm_and_lm_head(1u, true, logits.data()) == -ENOTSUP,
	      "headless LM head -> ENOTSUP");

	if (use_types) {
		const int32_t tok_one = 3;
		const int32_t bad_hi = static_cast<int32_t>(cfg.encoder.type_vocab_size);
		const int32_t bad_neg = -1;
		CHECK(hip->embed_tokens_with_types(&tok_one, &bad_hi, 1u) == -EINVAL,
		      "out-of-range type_id >= type_vocab_size -> -EINVAL");
		CHECK(hip->embed_tokens_with_types(&tok_one, &bad_neg, 1u) == -EINVAL,
		      "negative type_id -> -EINVAL");
		std::vector<int32_t> too_many_toks(kMaxPos + 1u, 3);
		std::vector<int32_t> too_many_types(kMaxPos + 1u, 0);
		CHECK(hip->embed_tokens_with_types(too_many_toks.data(), too_many_types.data(),
		                                   kMaxPos + 1u) == -EINVAL,
		      "pos_embd_offset + N > position_rows -> -EINVAL");
	}

	EncoderHeadWeights hw{};
	if (check_dense)
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, "load ST dense head");

	for (const uint32_t N : {1u, 7u, 33u, 140u}) {
		std::vector<int32_t> tokens(N), types(N);
		for (uint32_t i = 0u; i < N; i++) {
			tokens[i] = static_cast<int32_t>((i * 7u + 3u) % kV);
			types[i] = (cfg.encoder.type_vocab_size > 1u && i >= N / 2u) ? 1 : 0;
		}
		std::vector<float> ref, got;
		if (!run_hidden(*cpu, cfg, tokens, types, use_types, ref, "cpu") ||
		    !run_hidden(*hip, cfg, tokens, types, use_types, got, "hip"))
			continue;
		ParityStats ps = compare(ref, got);
		std::printf("  %-12s N=%-3u max_abs_diff=%.3e cosine=%.8f\n", name, N,
		            ps.max_abs_diff, ps.cosine);
		CHECK(ps.max_abs_diff < 1e-4, "hidden max_abs_diff < 1e-4");
		CHECK(ps.cosine > 0.9999, "hidden cosine similarity > 0.9999");

		if (check_dense) {
			std::vector<float> pr, pg, dr, dg;
			CHECK(encoder_pool_hidden(ref.data(), N, cfg.d_model, EmbedPoolMode::Mean,
			                          pr) == 0,
			      "pool cpu");
			CHECK(encoder_pool_hidden(got.data(), N, cfg.d_model, EmbedPoolMode::Mean,
			                          pg) == 0,
			      "pool hip");
			CHECK(encoder_apply_st_dense(hw, cfg, pr, dr, &err) == 0, "dense cpu");
			CHECK(encoder_apply_st_dense(hw, cfg, pg, dg, &err) == 0, "dense hip");
			encoder_l2_normalize(dr);
			encoder_l2_normalize(dg);
			ParityStats pd = compare(dr, dg);
			std::printf(
				"  %-12s N=%-3u dense-embedding max_abs_diff=%.3e cosine=%.8f\n",
				name, N, pd.max_abs_diff, pd.cosine);
			CHECK(pd.max_abs_diff < 1e-4, "dense embedding max_abs_diff < 1e-4");
			CHECK(pd.cosine > 0.9999, "dense embedding cosine similarity > 0.9999");
		}
	}
}

} /* namespace */

int main()
{
	{
		auto probe = make_hip();
		if (!probe) {
			const char *req = std::getenv("CINDER_REQUIRE_HIP");
			if (req && req[0] == '1') {
				std::fprintf(stderr, "[FAIL] CINDER_REQUIRE_HIP=1 set but no live "
				                     "R9700 HIP device is available\n");
				return 1;
			}
			std::printf("[SKIP] No live R9700 HIP device available (set "
			            "CINDER_REQUIRE_HIP=1 to fail).\n");
			return 0;
		}
	}

	ScopedTempDir td("parity");
	{
		const std::string dir = td.path + "/bert";
		write_bert_like_dir(dir, false);
		run_model("bert", dir, true, true, false);
	}
	{
		const std::string dir = td.path + "/bert_hd64";
		write_bert_like_dir(dir, false, 256u, 4u, 128u);
		run_model("bert-hd64", dir, true, true, false);
	}
	{
		const std::string dir = td.path + "/xlmr";
		write_bert_like_dir(dir, true);
		run_model("xlm-roberta", dir, true, true, false);
	}
	{
		const std::string dir = td.path + "/modernbert";
		write_modernbert_dir(dir);
		run_model("modernbert", dir, false, true, false);
	}
	{
		const std::string dir = td.path + "/embeddinggemma";
		write_embeddinggemma_dir(dir);
		run_model("embgemma", dir, false, true, true);
	}
	{
		const std::string dir = td.path + "/embeddinggemma_hd256";
		write_embeddinggemma_hd256_dir(dir);
		run_model("embgemma-hd256", dir, false, true, false);
	}
	{
		const std::string dir = td.path + "/qwen3_embedding";
		write_headless_qwen3_dir(dir);
		run_model("qwen3-embed", dir, false, false, false);
	}

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_encoder_hip\n");
	return 0;
}
