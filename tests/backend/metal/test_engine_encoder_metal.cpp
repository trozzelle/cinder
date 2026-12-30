/*
 * Cinder: tests/test_engine_encoder_metal.cpp
 *
 * MetalBackend vs CpuRefBackend parity for dedicated embedding models on synthetic F32 checkpoints:
 * BERT, XLM-RoBERTa, ModernBERT (global + local sliding-window layers), bidirectional EmbeddingGemma
 * (pre + post norms, QK-norm, dual-theta RoPE, sliding window, SentenceTransformers Dense stack) and the
 * headless causal Qwen3-Embedding trunk, each at N = 1, 7, 33 and 140 tokens.
 *
 * Every model must match the CPU reference within max_abs_diff < 1e-4 (5e-4 for the FP16-KV causal trunk) and cosine similarity > 0.9999,
 * bidirectional models must own no KV blocks, and every model without an LM head must report -ENOTSUP
 * from final_norm_and_lm_head().
 */
#include "backend/common/backend.h"
#include "formats/encoder_model.h"
#include "core/model_config.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

struct ScopedTempDir {
	std::string path;
	explicit ScopedTempDir(const std::string &tag)
	{
		path = "/tmp/cinder_test_enc_metal_" + tag + "_" + std::to_string(::getpid());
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

/* Minimal deterministic F32 safetensors writer. */
struct MiniSafetensorsWriter {
	struct Entry {
		std::string name;
		std::vector<uint64_t> shape;
		std::vector<float> vals;
	};
	std::vector<Entry> entries;

	void add_const(const std::string &name, const std::vector<uint64_t> &shape, float value)
	{
		uint64_t ne = 1u;
		for (uint64_t d : shape)
			ne *= d;
		entries.push_back(
			{name, shape, std::vector<float>(static_cast<size_t>(ne), value)});
	}

	void add_det(const std::string &name, const std::vector<uint64_t> &shape, uint32_t seed,
	             float scale = 0.1f)
	{
		uint64_t ne = 1u;
		for (uint64_t d : shape)
			ne *= d;
		std::vector<float> vals(static_cast<size_t>(ne));
		uint32_t s = seed ? seed : 1u;
		for (float &v : vals) {
			s = s * 1664525u + 1013904223u;
			v = (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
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

constexpr uint32_t kVocab = 64u;
constexpr uint32_t kMaxPos = 256u;

void write_bert_like_dir(const std::string &dir, bool is_roberta)
{
	const uint32_t D = 64u, F = 128u, L = 2u;
	const std::string pfx = is_roberta ? "roberta." : "bert.";
	std::string cfg = "{";
	cfg += std::string("\"model_type\":\"") + (is_roberta ? "xlm-roberta" : "bert") + "\",";
	cfg += std::string("\"architectures\":[\"") +
	       (is_roberta ? "XLMRobertaModel" : "BertModel") + "\"],";
	cfg += "\"hidden_size\":64,\"num_hidden_layers\":2,\"num_attention_heads\":4,";
	cfg += "\"intermediate_size\":128,\"vocab_size\":64,";
	cfg += "\"max_position_embeddings\":" + std::to_string(kMaxPos) + ",";
	cfg += std::string("\"type_vocab_size\":") + (is_roberta ? "1" : "2") + ",";
	if (is_roberta)
		cfg += "\"pad_token_id\":1,";
	cfg += "\"layer_norm_eps\":1e-5,\"hidden_act\":\"gelu\"}";
	CHECK(write_text(dir + "/config.json", cfg), "write bert-like config.json");

	MiniSafetensorsWriter w;
	w.add_det(pfx + "embeddings.word_embeddings.weight", {kVocab, D}, 101u);
	w.add_det(pfx + "embeddings.position_embeddings.weight", {kMaxPos, D}, 102u);
	w.add_det(pfx + "embeddings.token_type_embeddings.weight", {is_roberta ? 1u : 2u, D}, 103u);
	w.add_const(pfx + "embeddings.LayerNorm.weight", {D}, 1.0f);
	w.add_det(pfx + "embeddings.LayerNorm.bias", {D}, 104u, 0.05f);
	for (uint32_t l = 0; l < L; l++) {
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
		w.add_const(lp + "attention.output.LayerNorm.weight", {D}, 1.0f);
		w.add_det(lp + "attention.output.LayerNorm.bias", {D}, s + 9u, 0.05f);
		w.add_det(lp + "intermediate.dense.weight", {F, D}, s + 10u);
		w.add_det(lp + "intermediate.dense.bias", {F}, s + 11u, 0.05f);
		w.add_det(lp + "output.dense.weight", {D, F}, s + 12u);
		w.add_det(lp + "output.dense.bias", {D}, s + 13u, 0.05f);
		w.add_const(lp + "output.LayerNorm.weight", {D}, 1.0f);
		w.add_det(lp + "output.LayerNorm.bias", {D}, s + 14u, 0.05f);
	}
	CHECK(w.write_file(dir + "/model.safetensors"), "write bert-like safetensors");
}

void write_modernbert_dir(const std::string &dir, const char *hidden_act = nullptr)
{
	const uint32_t D = 64u, F = 96u, L = 3u;
	const std::string act_field =
		hidden_act ? (std::string("\t\t\"hidden_activation\": \"") + hidden_act + "\",\n")
			   : std::string();
	const std::string cfg = "{\n"
	                        "\t\t\"model_type\": \"modernbert\",\n"
	                        "\t\t\"architectures\": [\"ModernBertModel\"],\n" +
	                        act_field +
	                        "\t\t\"hidden_size\": 64,\n"
	                        "\t\t\"num_hidden_layers\": 3,\n"
	                        "\t\t\"num_attention_heads\": 4,\n"
	                        "\t\t\"intermediate_size\": 96,\n"
	                        "\t\t\"vocab_size\": 64,\n"
	                        "\t\t\"max_position_embeddings\": 256,\n"
	                        "\t\t\"norm_eps\": 1e-5,\n"
	                        "\t\t\"global_rope_theta\": 160000.0,\n"
	                        "\t\t\"local_rope_theta\": 10000.0,\n"
	                        "\t\t\"global_attn_every_n_layers\": 2,\n"
	                        "\t\t\"local_attention\": 16,\n"
	                        "\t\t\"classifier_pooling\": \"mean\"\n"
	                        "\t}";
	CHECK(write_text(dir + "/config.json", cfg), "write modernbert config.json");

	MiniSafetensorsWriter w;
	w.add_det("model.embeddings.tok_embeddings.weight", {kVocab, D}, 301u);
	w.add_const("model.embeddings.norm.weight", {D}, 1.0f);
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 400u + l * 20u;
		if (l > 0u)
			w.add_const(lp + "attn_norm.weight", {D}, 1.0f);
		w.add_det(lp + "attn.Wqkv.weight", {3u * D, D}, s + 1u);
		w.add_det(lp + "attn.Wo.weight", {D, D}, s + 2u);
		w.add_const(lp + "mlp_norm.weight", {D}, 1.0f);
		w.add_det(lp + "mlp.Wi.weight", {2u * F, D}, s + 3u);
		w.add_det(lp + "mlp.Wo.weight", {D, F}, s + 4u);
	}
	w.add_const("model.final_norm.weight", {D}, 1.0f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write modernbert safetensors");
}

void write_gemma_like_layers(MiniSafetensorsWriter &w, uint32_t D, uint32_t H, uint32_t KV,
                             uint32_t HD, uint32_t F, uint32_t L, uint32_t seed_base,
                             bool post_norms)
{
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = seed_base + l * 20u;
		w.add_const(lp + "input_layernorm.weight", {D}, post_norms ? 0.05f : 1.0f);
		w.add_const(lp + "post_attention_layernorm.weight", {D}, post_norms ? 0.04f : 1.0f);
		if (post_norms) {
			w.add_const(lp + "pre_feedforward_layernorm.weight", {D}, 0.03f);
			w.add_const(lp + "post_feedforward_layernorm.weight", {D}, 0.02f);
		}
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, D}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, D}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, D}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {D, H * HD}, s + 4u);
		w.add_const(lp + "self_attn.q_norm.weight", {HD}, post_norms ? 0.01f : 1.0f);
		w.add_const(lp + "self_attn.k_norm.weight", {HD}, post_norms ? 0.01f : 1.0f);
		w.add_det(lp + "mlp.gate_proj.weight", {F, D}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {F, D}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {D, F}, s + 7u);
	}
}

void write_embeddinggemma_dir(const std::string &dir)
{
	const uint32_t D = 64u, H = 4u, KV = 2u, HD = 16u, F = 128u, L = 2u;
	const std::string cfg = R"({
		"model_type": "gemma3_text",
		"architectures": ["Gemma3TextModel"],
		"use_bidirectional_attention": true,
		"hidden_size": 64,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"intermediate_size": 128,
		"vocab_size": 64,
		"max_position_embeddings": 256,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0,
		"rope_local_base_freq": 10000.0,
		"sliding_window": 9,
		"sliding_window_pattern": 2,
		"query_pre_attn_scalar": 16.0
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write gemma3 config.json");

	CHECK(write_text(dir + "/modules.json", R"([
		{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
		{"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
		{"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"},
		{"idx": 3, "name": "3", "path": "3_Dense", "type": "sentence_transformers.models.Dense"},
		{"idx": 4, "name": "4", "path": "4_Normalize", "type": "sentence_transformers.models.Normalize"}
	])"),
	      "write modules.json");
	CHECK(write_text(dir + "/1_Pooling/config.json",
	                 R"({"pooling_mode_mean_tokens": true, "pooling_mode_cls_token": false})"),
	      "write 1_Pooling/config.json");
	CHECK(write_text(
		      dir + "/2_Dense/config.json",
		      R"({"in_features": 64, "out_features": 48, "bias": false, "activation_function": "torch.nn.modules.linear.Identity"})"),
	      "write 2_Dense/config.json");
	CHECK(write_text(
		      dir + "/3_Dense/config.json",
		      R"({"in_features": 48, "out_features": 32, "bias": false, "activation_function": "torch.nn.modules.linear.Identity"})"),
	      "write 3_Dense/config.json");
	MiniSafetensorsWriter d2, d3;
	d2.add_det("linear.weight", {48u, 64u}, 580u);
	d3.add_det("linear.weight", {32u, 48u}, 581u);
	CHECK(d2.write_file(dir + "/2_Dense/model.safetensors"), "write 2_Dense weights");
	CHECK(d3.write_file(dir + "/3_Dense/model.safetensors"), "write 3_Dense weights");

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {kVocab, D}, 501u);
	write_gemma_like_layers(w, D, H, KV, HD, F, L, 510u, /*post_norms=*/true);
	w.add_const("model.norm.weight", {D}, 0.06f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write gemma3 safetensors");
}

void write_embeddinggemma_hd256_dir(const std::string &dir)
{
	const uint32_t D = 256u, H = 2u, KV = 1u, HD = 256u, F = 128u, L = 2u;
	const std::string cfg = R"({
		"model_type": "gemma3_text",
		"architectures": ["Gemma3TextModel"],
		"use_bidirectional_attention": true,
		"hidden_size": 256,
		"num_hidden_layers": 2,
		"num_attention_heads": 2,
		"num_key_value_heads": 1,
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
	w.add_det("model.embed_tokens.weight", {kVocab, D}, 701u);
	write_gemma_like_layers(w, D, H, KV, HD, F, L, 710u, /*post_norms=*/true);
	w.add_const("model.norm.weight", {D}, 0.06f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write gemma3 hd256 safetensors");
}

void write_headless_qwen3_dir(const std::string &dir)
{
	const uint32_t D = 64u, H = 4u, KV = 2u, HD = 16u, F = 128u, L = 2u;
	const std::string cfg = R"({
		"model_type": "qwen3",
		"architectures": ["Qwen3Model"],
		"tie_word_embeddings": false,
		"hidden_size": 64,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"num_key_value_heads": 2,
		"head_dim": 16,
		"intermediate_size": 128,
		"vocab_size": 64,
		"max_position_embeddings": 256,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write headless qwen3 config.json");

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {kVocab, D}, 601u);
	write_gemma_like_layers(w, D, H, KV, HD, F, L, 610u, /*post_norms=*/false);
	w.add_const("model.norm.weight", {D}, 1.0f);
	CHECK(w.write_file(dir + "/model.safetensors"), "write headless qwen3 safetensors");
}

struct Parity {
	double max_abs_diff = 0.0;
	double cosine = 1.0;
};

Parity compare_rows(const std::vector<float> &a, const std::vector<float> &b)
{
	Parity p;
	double dot = 0.0, na = 0.0, nb = 0.0;
	for (size_t i = 0; i < a.size(); i++) {
		const double x = a[i], y = b[i];
		p.max_abs_diff = std::max(p.max_abs_diff, std::fabs(x - y));
		dot += x * y;
		na += x * x;
		nb += y * y;
	}
	p.cosine = (na > 0.0 && nb > 0.0) ? dot / std::sqrt(na * nb) : 0.0;
	if (!std::isfinite(p.max_abs_diff))
		p.max_abs_diff = 1e30;
	return p;
}

struct ModelRun {
	const char *name;
	bool bidirectional;
	bool has_types;
	/*
	 * Hidden-state tolerance. Bidirectional encoders keep K / V in FP32 (1e-4). The causal headless trunk
	 * stores K / V in the FP16 paged cache on both backends, so a last-bit difference in a pre-cache FP32
	 * value can flip an FP16 rounding step (relative 2^-11) and moves a few outputs by a few 1e-4.
	 */
	double tol;
};

bool run_backend(ComputeBackend &be, const ModelRun &mr, const std::vector<int32_t> &tokens,
                 const std::vector<int32_t> &types, uint32_t d_model, uint32_t n_layers,
                 std::vector<float> &hidden, bool &lm_head_enotsup)
{
	const uint32_t N = static_cast<uint32_t>(tokens.size());
	be.reset_slot(0u);
	int rc = mr.has_types ? be.embed_tokens_with_types(tokens.data(), types.data(), N)
	                      : be.embed_tokens(tokens.data(), N);
	if (rc != 0) {
		std::fprintf(stderr, "  %s: embed rc=%d\n", mr.name, rc);
		return false;
	}
	rc = be.run_layer_range_slot(0u, n_layers, 0u, 0u, N);
	if (rc != 0) {
		std::fprintf(stderr, "  %s: run_layer_range_slot rc=%d\n", mr.name, rc);
		return false;
	}
	hidden.assign(static_cast<size_t>(N) * d_model, 0.0f);
	rc = be.extract_last_hidden(N, hidden.data());
	if (rc != 0) {
		std::fprintf(stderr, "  %s: extract_last_hidden rc=%d\n", mr.name, rc);
		return false;
	}
	std::vector<float> logits(kVocab, 0.0f);
	lm_head_enotsup = (be.final_norm_and_lm_head(N, true, logits.data()) == -ENOTSUP);
	return true;
}

void run_model(const ModelRun &mr, const std::string &dir)
{
	std::string err;
	std::unique_ptr<ModelStore> st;
	CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
	if (!st)
		return;
	ModelConfig cfg{};
	CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
	CHECK(cfg.is_bidirectional() == mr.bidirectional,
	      "bidirectional flag matches the model family");

	auto cpu = create_cpu_backend();
	auto mtl = create_metal_backend(nullptr);
	CHECK(cpu != nullptr && mtl != nullptr, "backends created");
	if (!cpu || !mtl)
		return;
	CHECK(cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load_model");
	CHECK(mtl->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0, "metal load_model");

	KvPoolConfig kpc{};
	kpc.max_seq_len = cfg.max_seq_len;
	kpc.max_slots = 1u;
	CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state_paged");
	CHECK(mtl->alloc_state_paged(kpc) == 0, "metal alloc_state_paged");
	if (mr.bidirectional) {
		CHECK(cpu->kv_pool_stats().total_blocks == 0u,
		      "cpu bidirectional model owns no KV blocks");
		CHECK(mtl->kv_pool_stats().total_blocks == 0u,
		      "metal bidirectional model owns no KV blocks");
	}

	EncoderHeadWeights hw{};
	const bool has_dense = !cfg.encoder.st_dense_layers.empty();
	if (has_dense)
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, err.c_str());

	for (uint32_t N : {1u, 7u, 33u, 140u}) {
		std::vector<int32_t> tokens(N), types(N);
		uint32_t s = 7u + N;
		for (uint32_t t = 0; t < N; t++) {
			s = s * 1664525u + 1013904223u;
			tokens[t] = static_cast<int32_t>(2u + ((s >> 10) % (kVocab - 2u)));
			types[t] = (t >= N / 2u && cfg.encoder.type_vocab_size > 1u) ? 1 : 0;
		}

		std::vector<float> hc, hm;
		bool cpu_enotsup = false, mtl_enotsup = false;
		const bool ok_c = run_backend(*cpu, mr, tokens, types, cfg.d_model, cfg.n_layers,
		                              hc, cpu_enotsup);
		const bool ok_m = run_backend(*mtl, mr, tokens, types, cfg.d_model, cfg.n_layers,
		                              hm, mtl_enotsup);
		CHECK(ok_c && ok_m, "cpu and metal forward passes ran");
		if (!ok_c || !ok_m)
			continue;
		CHECK(cpu_enotsup && mtl_enotsup,
		      "final_norm_and_lm_head is -ENOTSUP without an LM head");

		const Parity p = compare_rows(hm, hc);
		std::printf("[PARITY] %-22s N=%-3u max_abs_diff=%.3e cosine=%.8f\n", mr.name, N,
		            p.max_abs_diff, p.cosine);
		CHECK(p.max_abs_diff < mr.tol,
		      "Metal hidden states match the CPU reference within the model tolerance");
		CHECK(p.cosine > 0.9999,
		      "Metal hidden states match the CPU reference (cosine > 0.9999)");

		if (has_dense) {
			std::vector<float> pc, pm, ec, em;
			CHECK(encoder_pool_hidden(hc.data(), N, cfg.d_model, EmbedPoolMode::Mean,
			                          pc) == 0,
			      "pool cpu");
			CHECK(encoder_pool_hidden(hm.data(), N, cfg.d_model, EmbedPoolMode::Mean,
			                          pm) == 0,
			      "pool metal");
			CHECK(encoder_apply_st_dense(hw, cfg, pc, ec, &err) == 0, err.c_str());
			CHECK(encoder_apply_st_dense(hw, cfg, pm, em, &err) == 0, err.c_str());
			const Parity ep = compare_rows(em, ec);
			std::printf("[PARITY] %-22s N=%-3u dense-embedding max_abs_diff=%.3e "
			            "cosine=%.8f\n",
			            mr.name, N, ep.max_abs_diff, ep.cosine);
			CHECK(ep.max_abs_diff < 1e-4,
			      "ST Dense embedding matches the CPU reference");
			CHECK(ep.cosine > 0.9999,
			      "ST Dense embedding cosine matches the CPU reference");
		}
	}
}

} /* namespace */

int main()
{
	ScopedTempDir td("parity");
	const std::string bert = td.path + "/bert";
	const std::string xlmr = td.path + "/xlmr";
	const std::string mbert = td.path + "/modernbert";
	const std::string mbert_silu = td.path + "/modernbert_silu";
	const std::string gemma = td.path + "/embeddinggemma";
	const std::string gemma256 = td.path + "/embeddinggemma_hd256";
	const std::string qwen = td.path + "/qwen3_embedding";
	write_bert_like_dir(bert, false);
	write_bert_like_dir(xlmr, true);
	write_modernbert_dir(mbert);
	write_modernbert_dir(mbert_silu, "silu");
	write_embeddinggemma_dir(gemma);
	write_embeddinggemma_hd256_dir(gemma256);
	write_headless_qwen3_dir(qwen);

	run_model({"BERT", true, true, 1e-4}, bert);
	run_model({"XLM-RoBERTa", true, true, 1e-4}, xlmr);
	run_model({"ModernBERT", true, false, 1e-4}, mbert);
	run_model({"ModernBERT-SiLU", true, false, 1e-4}, mbert_silu);
	run_model({"EmbeddingGemma+STDense", true, false, 1e-4}, gemma);
	run_model({"EmbeddingGemma-HD256", true, false, 1e-4}, gemma256);
	run_model({"Qwen3-Embedding", false, false, 5e-4}, qwen);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_encoder_metal: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_encoder_metal: PASS\n");
	return 0;
}
