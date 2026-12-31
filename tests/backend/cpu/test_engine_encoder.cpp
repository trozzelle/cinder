/*
 * Cinder: tests/test_engine_encoder.cpp
 *
 * Unit & oracle tests for dedicated embedding models, bidirectional encoders
 * (BERT, XLM-RoBERTa / BGE-M3, ModernBERT, EmbeddingGemma), cross-encoder
 * rerankers, causal yes/no rerankers (Qwen3-Reranker), WordPiece tokenization,
 * HF safetensors / SentenceTransformers / GGUF loaders, ModelWeightManifest,
 * and CpuRefBackend exact FP32 execution.
 */
#include "backend/common/backend.h"
#include "formats/encoder_model.h"
#include "text/encoder_tokenizer.h"
#include "quant/ggml_dequant.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "text/tokenizer.h"
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

#define CHECK_NEAR(a, b, tol, msg)                                                                 \
	do {                                                                                       \
		const double _va = static_cast<double>(a);                                         \
		const double _vb = static_cast<double>(b);                                         \
		if (!(std::fabs(_va - _vb) <= static_cast<double>(tol))) {                         \
			std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.8f, expected %.8f)\n",       \
			             __FILE__, __LINE__, (msg), _va, _vb);                         \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct ScopedTempDir {
	std::string path;
	explicit ScopedTempDir(const std::string &tag)
	{
		path = "/tmp/cinder_test_enc_" + tag + "_" + std::to_string(::getpid());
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

/* Minimal synthetic GGUF v3 writer for tokenizer & encoder loader tests */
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
		push_u32(kv_buf, 8u); /* GGUF_TYPE_STRING */
		push_str(kv_buf, v);
		n_kv++;
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 4u); /* GGUF_TYPE_UINT32 */
		push_u32(kv_buf, v);
		n_kv++;
	}
	void add_f32(const std::string &k, float v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 6u); /* GGUF_TYPE_FLOAT32 */
		push_f32(kv_buf, v);
		n_kv++;
	}
	void add_bool(const std::string &k, bool v)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 7u); /* GGUF_TYPE_BOOL */
		kv_buf.push_back(v ? 1u : 0u);
		n_kv++;
	}
	void add_str_arr(const std::string &k, const std::vector<std::string> &vals)
	{
		push_str(kv_buf, k);
		push_u32(kv_buf, 9u); /* GGUF_TYPE_ARRAY */
		push_u32(kv_buf, 8u); /* STRING */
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
		push_u32(ti_buf, 0u); /* F32 */
		push_u64(ti_buf, off);
		const size_t nb = vals.size() * sizeof(float);
		const size_t cur = data_buf.size();
		data_buf.resize(cur + nb);
		std::memcpy(data_buf.data() + cur, vals.data(), nb);
		n_tensors++;
	}

	bool write_file(const std::string &path) const
	{
		std::vector<uint8_t> out;
		push_u32(out, 0x46554747u); /* GGUF */
		push_u32(out, 3u);          /* v3 */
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

void test_encoder_hf_config_parsing()
{
	/* 1. BERT */
	{
		const std::string raw = R"({
			"model_type": "bert",
			"architectures": ["BertForSequenceClassification"],
			"hidden_size": 768,
			"num_hidden_layers": 12,
			"num_attention_heads": 12,
			"intermediate_size": 3072,
			"vocab_size": 30522,
			"max_position_embeddings": 512,
			"type_vocab_size": 2,
			"layer_norm_eps": 1e-12,
			"hidden_act": "gelu",
			"num_labels": 1
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(raw, root, &err) == 0, "parse bert config json");
		ModelConfig cfg{};
		CHECK(encoder_parse_hf_config(root, nullptr, cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Bert, "bert arch");
		CHECK(cfg.is_bert() && cfg.is_bidirectional() && cfg.is_encoder_only(),
		      "bert flags");
		CHECK(cfg.encoder.task == ModelTask::CrossEncoderRerank, "bert cross-encoder task");
		CHECK(cfg.encoder.classifier_kind == ClassifierHeadKind::BertPooler,
		      "bert pooler head");
		CHECK(cfg.encoder.use_layer_norm && cfg.encoder.norm_has_bias &&
		              cfg.encoder.post_norm,
		      "bert norm flags");
		CHECK(!cfg.encoder.use_rope && cfg.encoder.has_pos_embd &&
		              cfg.encoder.pos_embd_offset == 0u,
		      "bert pos embd");
		CHECK(cfg.encoder.type_vocab_size == 2u && !cfg.encoder.is_roberta_framing,
		      "bert framing");
		CHECK(cfg.encoder.ffn_act == FfnActivation::GeluExact, "bert gelu exact");
		CHECK(cfg.layer_state_bytes(0u, 512u) == 0u,
		      "bidirectional layer_state_bytes == 0");
		CHECK(encoder_swa_radius(cfg, 0u) == 0u, "bert full attention");
	}

	/* 2. XLM-RoBERTa (BGE-M3 / bge-reranker-v2-m3) */
	{
		const std::string raw = R"({
			"model_type": "xlm-roberta",
			"architectures": ["XLMRobertaModel"],
			"hidden_size": 1024,
			"num_hidden_layers": 24,
			"num_attention_heads": 16,
			"intermediate_size": 4096,
			"vocab_size": 250002,
			"max_position_embeddings": 8194,
			"type_vocab_size": 1,
			"pad_token_id": 1,
			"layer_norm_eps": 1e-5,
			"hidden_act": "gelu"
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(raw, root, &err) == 0, "parse xlm-r config json");
		ModelConfig cfg{};
		CHECK(encoder_parse_hf_config(root, nullptr, cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Bert, "xlm-r maps to ArchKind::Bert");
		CHECK(cfg.encoder.task == ModelTask::Embedding, "xlm-r embedding task");
		CHECK(cfg.encoder.pos_embd_offset == 2u,
		      "xlm-r pos_embd_offset = pad_token_id + 1");
		CHECK(cfg.encoder.is_roberta_framing, "xlm-r roberta framing");
		CHECK(cfg.encoder.default_pool == EmbedPoolMode::Cls, "xlm-r default CLS pooling");
		CHECK(cfg.max_seq_len == 8192u,
		      "xlm-r max_seq_len = max_position_embeddings - offset");
	}

	/* 3. ModernBERT */
	{
		const std::string raw = R"({
			"model_type": "modernbert",
			"architectures": ["ModernBertModel"],
			"hidden_size": 768,
			"num_hidden_layers": 6,
			"num_attention_heads": 12,
			"intermediate_size": 1152,
			"vocab_size": 50368,
			"max_position_embeddings": 8192,
			"norm_eps": 1e-5,
			"global_rope_theta": 160000.0,
			"local_rope_theta": 10000.0,
			"global_attn_every_n_layers": 3,
			"local_attention": 128
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(raw, root, &err) == 0, "parse modernbert config json");
		ModelConfig cfg{};
		CHECK(encoder_parse_hf_config(root, nullptr, cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::ModernBert, "modernbert arch");
		CHECK(cfg.is_modernbert() && cfg.is_bidirectional(), "modernbert flags");
		CHECK(cfg.encoder.use_layer_norm && !cfg.encoder.norm_has_bias &&
		              !cfg.encoder.post_norm,
		      "modernbert pre-ln no-bias");
		CHECK(cfg.encoder.skip_layer0_attn_norm, "modernbert skip layer 0 attn_norm");
		CHECK(cfg.encoder.ffn_act == FfnActivation::GeGluExact, "modernbert GeGLU exact");
		CHECK(cfg.rope_neox && cfg.encoder.use_rope, "modernbert NeoX RoPE");
		CHECK_NEAR(cfg.rope_theta, 160000.0f, 1e-2f, "modernbert global rope theta");
		CHECK_NEAR(cfg.rope_theta_local, 10000.0f, 1e-2f, "modernbert local rope theta");
		CHECK(cfg.encoder.swa_inclusive_half, "modernbert swa_inclusive_half");
		CHECK(encoder_swa_radius(cfg, 0u) == 0u, "modernbert layer 0 global");
		CHECK(encoder_swa_radius(cfg, 1u) == 64u, "modernbert layer 1 local radius 64");
		CHECK(encoder_swa_radius(cfg, 2u) == 64u, "modernbert layer 2 local radius 64");
		CHECK(encoder_swa_radius(cfg, 3u) == 0u, "modernbert layer 3 global");
		CHECK(cfg.layer_state_bytes(1u, 1024u) == 0u, "modernbert bidirectional kv=0");
	}

	/* 4. EmbeddingGemma (gemma3_text bidirectional) */
	{
		const std::string raw = R"({
			"model_type": "gemma3_text",
			"architectures": ["Gemma3TextModel"],
			"use_bidirectional_attention": true,
			"hidden_size": 768,
			"num_hidden_layers": 6,
			"num_attention_heads": 3,
			"num_key_value_heads": 1,
			"head_dim": 256,
			"intermediate_size": 1152,
			"vocab_size": 262144,
			"max_position_embeddings": 2048,
			"rms_norm_eps": 1e-6,
			"rope_theta": 1000000.0,
			"rope_local_base_freq": 10000.0,
			"sliding_window": 512,
			"sliding_window_pattern": 6,
			"query_pre_attn_scalar": 256.0
		})";
		JsonValue root;
		std::string err;
		CHECK(json_parse(raw, root, &err) == 0, "parse gemma3 config json");
		ModelConfig cfg{};
		CHECK(encoder_parse_hf_config(root, nullptr, cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Gemma3, "gemma3 arch");
		CHECK(cfg.is_gemma3() && cfg.is_bidirectional(), "gemma3 bidir flags");
		CHECK(!cfg.encoder.use_layer_norm && cfg.encoder.has_post_sublayer_norm,
		      "gemma3 rms + post sublayer norm");
		CHECK(cfg.encoder.ffn_act == FfnActivation::GeGluTanh, "gemma3 GeGluTanh");
		CHECK(cfg.has_qk_norm, "gemma3 qk_norm");
		CHECK_NEAR(cfg.encoder.embed_scale, std::sqrt(768.0f), 1e-4f,
		           "gemma3 embed_scale = sqrt(d_model)");
		CHECK_NEAR(cfg.encoder.attn_scale_override, 1.0f / std::sqrt(256.0f), 1e-6f,
		           "gemma3 attn_scale_override");
		CHECK(encoder_swa_radius(cfg, 0u) == 256u, "gemma3 layer 0 SWA radius = 256");
		CHECK(encoder_swa_radius(cfg, 4u) == 256u, "gemma3 layer 4 SWA radius = 256");
		CHECK(encoder_swa_radius(cfg, 5u) == 0u, "gemma3 layer 5 global");
	}
}

void test_pooling_dense_and_classifier_heads()
{
	/* Pooling modes: 3 tokens x 4 dims */
	const float hidden[12] = {
		1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f,
	};
	std::vector<float> out;
	CHECK(encoder_pool_hidden(hidden, 3u, 4u, EmbedPoolMode::Cls, out) == 0, "CLS pool");
	CHECK(out.size() == 4u, "CLS pool dim");
	CHECK_NEAR(out[0], 1.0f, 1e-6f, "CLS[0]");
	CHECK_NEAR(out[3], 4.0f, 1e-6f, "CLS[3]");

	CHECK(encoder_pool_hidden(hidden, 3u, 4u, EmbedPoolMode::Mean, out) == 0, "Mean pool");
	CHECK_NEAR(out[0], 5.0f, 1e-6f, "Mean[0]");
	CHECK_NEAR(out[3], 8.0f, 1e-6f, "Mean[3]");

	CHECK(encoder_pool_hidden(hidden, 3u, 4u, EmbedPoolMode::LastToken, out) == 0,
	      "LastToken pool");
	CHECK_NEAR(out[0], 9.0f, 1e-6f, "Last[0]");
	CHECK_NEAR(out[3], 12.0f, 1e-6f, "Last[3]");

	encoder_l2_normalize(out);
	double norm2 = 0.0;
	for (float v : out)
		norm2 += static_cast<double>(v) * v;
	CHECK_NEAR(norm2, 1.0, 1e-5, "L2 normalized unit length");

	/* SentenceTransformers 2-layer Dense stack: (4 -> 3 Tanh) -> (3 -> 2 Identity) */
	ModelConfig cfg{};
	cfg.d_model = 4u;
	cfg.encoder.st_dense_layers.push_back({4u, 3u, true, StDenseActivation::Tanh});
	cfg.encoder.st_dense_layers.push_back({3u, 2u, false, StDenseActivation::Identity});
	CHECK(encoder_output_dim(cfg) == 2u, "encoder_output_dim reflects ST dense stack");

	EncoderHeadWeights hw{};
	EncoderLinearF32 d0{};
	d0.in_dim = 4u;
	d0.out_dim = 3u;
	d0.weight = {
		0.5f, -0.25f, 0.1f, 0.2f, -0.3f, 0.4f, 0.5f, -0.1f, 0.2f, 0.2f, -0.4f, 0.3f,
	};
	d0.bias = {0.1f, -0.2f, 0.05f};
	EncoderLinearF32 d1{};
	d1.in_dim = 3u;
	d1.out_dim = 2u;
	d1.weight = {
		1.0f, -0.5f, 0.25f, -0.75f, 0.5f, 1.25f,
	};
	hw.st_dense = {d0, d1};

	const std::vector<float> in_vec = {1.0f, -2.0f, 0.5f, 1.5f};
	std::vector<float> proj;
	std::string err;
	CHECK(encoder_apply_st_dense(hw, cfg, in_vec, proj, &err) == 0, err.c_str());
	CHECK(proj.size() == 2u, "st dense out dim");
	/* Manual FP64 check */
	double h0[3];
	for (int r = 0; r < 3; r++) {
		double s = d0.bias[r];
		for (int c = 0; c < 4; c++)
			s += d0.weight[r * 4 + c] * in_vec[c];
		h0[r] = std::tanh(s);
	}
	for (int r = 0; r < 2; r++) {
		double s = 0.0;
		for (int c = 0; c < 3; c++)
			s += d1.weight[r * 3 + c] * h0[c];
		CHECK_NEAR(proj[r], s, 1e-5, "st dense layer output");
	}

	/* Classifier heads: BertPooler (1-logit sigmoid & raw) + Roberta (2-logit softmax) + ModernBert + Linear */
	{
		ModelConfig bcfg{};
		bcfg.d_model = 2u;
		bcfg.encoder.classifier_kind = ClassifierHeadKind::BertPooler;
		bcfg.encoder.num_labels = 1u;
		EncoderHeadWeights bhw{};
		bhw.cls_pooler = {2u, 2u, {0.5f, -0.5f, 0.25f, 0.75f}, {0.1f, -0.1f}};
		bhw.cls_output = {2u, 1u, {1.2f, -0.8f}, {0.3f}};
		const std::vector<float> p = {0.4f, -0.6f};
		float raw = 0.0f, prob = 0.0f;
		CHECK(encoder_apply_classifier_head(bhw, bcfg, p, true, raw, &err) == 0,
		      err.c_str());
		CHECK(encoder_apply_classifier_head(bhw, bcfg, p, false, prob, &err) == 0,
		      err.c_str());
		const double t0 = std::tanh(0.5 * 0.4 + (-0.5) * (-0.6) + 0.1);
		const double t1 = std::tanh(0.25 * 0.4 + 0.75 * (-0.6) - 0.1);
		const double exp_raw = 1.2 * t0 - 0.8 * t1 + 0.3;
		const double exp_prob = 1.0 / (1.0 + std::exp(-exp_raw));
		CHECK_NEAR(raw, exp_raw, 1e-5, "BertPooler raw logit");
		CHECK_NEAR(prob, exp_prob, 1e-5, "BertPooler sigmoid score");
	}
	{
		ModelConfig rcfg{};
		rcfg.d_model = 2u;
		rcfg.encoder.classifier_kind = ClassifierHeadKind::Roberta;
		rcfg.encoder.num_labels = 2u;
		EncoderHeadWeights rhw{};
		rhw.cls_pooler = {2u, 2u, {1.0f, 0.0f, 0.0f, 1.0f}, {0.0f, 0.0f}};
		rhw.cls_output = {2u, 2u, {0.2f, 0.1f, 0.9f, -0.3f}, {0.0f, 0.2f}};
		const std::vector<float> p = {0.5f, 0.25f};
		float raw = 0.0f, prob = 0.0f;
		CHECK(encoder_apply_classifier_head(rhw, rcfg, p, true, raw, &err) == 0,
		      err.c_str());
		CHECK(encoder_apply_classifier_head(rhw, rcfg, p, false, prob, &err) == 0,
		      err.c_str());
		const double h_0 = std::tanh(0.5);
		const double h_1 = std::tanh(0.25);
		const double l0 = 0.2 * h_0 + 0.1 * h_1;
		const double l1 = 0.9 * h_0 - 0.3 * h_1 + 0.2;
		const double sm1 = 1.0 / (1.0 + std::exp(l0 - l1));
		CHECK_NEAR(raw, l1 - l0, 1e-5, "Roberta 2-logit raw margin");
		CHECK_NEAR(prob, sm1, 1e-5, "Roberta 2-logit softmax[1]");
	}
	{
		ModelConfig mcfg{};
		mcfg.d_model = 2u;
		mcfg.rms_eps = 1e-5f;
		mcfg.encoder.classifier_kind = ClassifierHeadKind::ModernBert;
		mcfg.encoder.num_labels = 1u;
		EncoderHeadWeights mhw{};
		mhw.cls_pooler = {2u, 2u, {0.6f, -0.4f, -0.2f, 0.8f}, {}};
		mhw.cls_norm_w = {1.1f, 0.9f};
		mhw.cls_output = {2u, 1u, {0.7f, -0.5f}, {0.1f}};
		const std::vector<float> p = {1.0f, -0.5f};
		float raw = 0.0f;
		CHECK(encoder_apply_classifier_head(mhw, mcfg, p, true, raw, &err) == 0,
		      err.c_str());
		double z0 = encoder_gelu_exact(0.6f * 1.0f + (-0.4f) * (-0.5f));
		double z1 = encoder_gelu_exact(-0.2f * 1.0f + 0.8f * (-0.5f));
		double mean = 0.5 * (z0 + z1);
		double var = 0.5 * ((z0 - mean) * (z0 - mean) + (z1 - mean) * (z1 - mean));
		double inv = 1.0 / std::sqrt(var + 1e-5);
		double n0 = (z0 - mean) * inv * 1.1;
		double n1 = (z1 - mean) * inv * 0.9;
		CHECK_NEAR(raw, 0.7 * n0 - 0.5 * n1 + 0.1, 1e-5, "ModernBert classifier head");
	}
	{
		ModelConfig lcfg{};
		lcfg.d_model = 2u;
		lcfg.encoder.classifier_kind = ClassifierHeadKind::Linear;
		lcfg.encoder.num_labels = 1u;
		EncoderHeadWeights lhw{};
		lhw.cls_output = {2u, 1u, {2.0f, -1.0f}, {0.5f}};
		float raw = 0.0f;
		CHECK(encoder_apply_classifier_head(lhw, lcfg, {0.25f, 0.5f}, true, raw, &err) == 0,
		      err.c_str());
		CHECK_NEAR(raw, 0.5f, 1e-6f, "Linear classifier head");
	}
}

void test_wordpiece_tokenizer_and_framing()
{
	/* 1. HF WordPiece tokenizer.json */
	ScopedTempDir td("wp_hf");
	const std::string tok_json = R"({
		"version": "1.0",
		"normalizer": {
			"type": "BertNormalizer",
			"clean_text": true,
			"handle_chinese_chars": true,
			"strip_accents": true,
			"lowercase": true
		},
		"model": {
			"type": "WordPiece",
			"unk_token": "[UNK]",
			"continuing_subword_prefix": "##",
			"max_input_chars_per_word": 12,
			"vocab": {
				"[PAD]": 0,
				"[UNK]": 100,
				"[CLS]": 101,
				"[SEP]": 102,
				"hello": 1,
				"world": 2,
				"play": 3,
				"##ing": 4,
				"cafe": 5,
				",": 6,
				"!": 7,
				"中": 8,
				"文": 9,
				"query": 10,
				"doc": 11,
				"yes": 12,
				"no": 13
			}
		}
	})";
	const std::string tc_json = R"({
		"cls_token": "[CLS]",
		"sep_token": "[SEP]",
		"pad_token": "[PAD]",
		"unk_token": "[UNK]"
	})";
	CHECK(write_text(td.path + "/tokenizer.json", tok_json), "write wp tokenizer.json");
	CHECK(write_text(td.path + "/tokenizer_config.json", tc_json),
	      "write wp tokenizer_config.json");

	Tokenizer tok;
	std::string err;
	CHECK(tok.load_from_hf_json(td.path, &err) == 0, err.c_str());
	CHECK(tok.is_wordpiece(), "tok.is_wordpiece()");
	CHECK(tok.cls_id() == 101, "cls_id == 101");
	CHECK(tok.sep_id() == 102, "sep_id == 102");
	CHECK(tok.pad_id() == 0, "pad_id == 0");
	CHECK(tok.unk_id() == 100, "unk_id == 100");

	/* Café, Playing! -> cafe , play ##ing ! */
	{
		const auto ids = tok.encode("Caf\xC3\xA9, Playing!", false, false);
		const std::vector<int32_t> expected = {5, 6, 3, 4, 7};
		CHECK(ids == expected, "WordPiece accents + lowercase + punctuation + ##subword");
	}
	/* CJK isolation: hello中文world -> hello 中 文 world */
	{
		const auto ids = tok.encode("hello\xE4\xB8\xAD\xE6\x96\x87world", false, false);
		const std::vector<int32_t> expected = {1, 8, 9, 2};
		CHECK(ids == expected, "WordPiece CJK isolation");
	}
	/* Unknown word & > max_input_chars_per_word -> [UNK] */
	{
		const auto ids = tok.encode("supercalifragilistic hello xyz", false, false);
		const std::vector<int32_t> expected = {100, 1, 100};
		CHECK(ids == expected,
		      "WordPiece max_input_chars_per_word and missing piece -> [UNK]");
	}

	/* 2. Synthetic BERT GGUF tokenizer */
	{
		MiniGgufWriter w;
		w.add_str("tokenizer.ggml.model", "bert");
		std::vector<std::string> vocab(103, "");
		vocab[0] = "[PAD]";
		vocab[1] = "hello";
		vocab[2] = "play";
		vocab[3] = "##ing";
		vocab[100] = "[UNK]";
		vocab[101] = "[CLS]";
		vocab[102] = "[SEP]";
		for (size_t i = 0; i < vocab.size(); i++) {
			if (vocab[i].empty())
				vocab[i] = "<unused_" + std::to_string(i) + ">";
		}
		w.add_str_arr("tokenizer.ggml.tokens", vocab);
		w.add_u32("tokenizer.ggml.cls_token_id", 101u);
		w.add_u32("tokenizer.ggml.sep_token_id", 102u);
		w.add_u32("tokenizer.ggml.padding_token_id", 0u);
		w.add_u32("tokenizer.ggml.unknown_token_id", 100u);
		const std::string gp = td.path + "/bert_tok.gguf";
		CHECK(w.write_file(gp), "write bert tok gguf");
		GgufFile gf;
		CHECK(gf.open(gp, &err) == 0, err.c_str());
		Tokenizer gtok;
		CHECK(gtok.load_from_gguf(gf, &err) == 0, err.c_str());
		CHECK(gtok.is_wordpiece(), "gguf bert is_wordpiece");
		CHECK(gtok.cls_id() == 101 && gtok.sep_id() == 102 && gtok.pad_id() == 0 &&
		              gtok.unk_id() == 100,
		      "gguf bert special token IDs");
		const auto ids = gtok.encode("Hello Playing", false, false);
		const std::vector<int32_t> expected = {1, 2, 3};
		CHECK(ids == expected, "gguf bert WordPiece encoding");
	}

	/* 3. BERT embedding & pair framing + truncation priority */
	{
		ModelConfig bcfg{};
		bcfg.arch = ArchKind::Bert;
		bcfg.encoder.bidirectional = true;
		bcfg.encoder.is_roberta_framing = false;
		bcfg.encoder.has_token_type_embd = true;
		bcfg.encoder.type_vocab_size = 2u;

		std::vector<int32_t> ids, types;
		CHECK(encode_embedding_sequence(tok, bcfg, "hello world", 16u, ids, types, false) ==
		              0,
		      "bert embed seq");
		CHECK(ids == (std::vector<int32_t>{101, 1, 2, 102}),
		      "bert embed [CLS] hello world [SEP]");
		CHECK(types == (std::vector<int32_t>{0, 0, 0, 0}), "bert embed type_ids all 0");

		/* Short query + long doc -> query preserved intact, doc truncated */
		CHECK(encode_rerank_pair(tok, bcfg, "query", "doc doc doc doc doc doc", 7u, ids,
		                         types) == 0,
		      "bert pair truncation");
		/* [CLS] query [SEP] doc doc doc [SEP] -> len 7 */
		CHECK(ids == (std::vector<int32_t>{101, 10, 102, 11, 11, 11, 102}),
		      "bert pair preserves query and truncates doc");
		CHECK(types == (std::vector<int32_t>{0, 0, 0, 1, 1, 1, 1}),
		      "bert pair type_ids 0 for query segment and 1 for doc segment");

		/* Both query and doc long -> longest-first truncation stays <= max_len */
		CHECK(encode_rerank_pair(tok, bcfg, "query query query query", "doc doc doc doc",
		                         7u, ids, types) == 0,
		      "bert pair both long");
		CHECK(ids.size() == 7u && ids.front() == 101 && ids.back() == 102,
		      "bert pair fits max_len=7");
	}

	/* 4. RoBERTa / XLM-R framing: <s> q </s> </s> d </s> with all-0 type_ids */
	{
		ModelConfig rcfg{};
		rcfg.arch = ArchKind::Bert;
		rcfg.encoder.bidirectional = true;
		rcfg.encoder.is_roberta_framing = true;
		rcfg.encoder.has_token_type_embd = false;
		rcfg.encoder.type_vocab_size = 1u;

		std::vector<int32_t> ids, types;
		CHECK(encode_rerank_pair(tok, rcfg, "query", "doc world", 16u, ids, types) == 0,
		      "roberta pair");
		CHECK(ids == (std::vector<int32_t>{101, 10, 102, 102, 11, 2, 102}),
		      "roberta pair uses double SEP separator");
		CHECK(types == (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0}),
		      "roberta type_ids all 0");
	}

	/* 5. Causal rerank prompt framing & yes/no token resolution */
	{
		int32_t yid = -1, nid = -1;
		CHECK(encoder_resolve_yes_no_tokens(tok, yid, nid), "resolve yes/no tokens");
		CHECK(yid == 12 && nid == 13, "yes=12, no=13");

		ModelConfig qcfg{};
		qcfg.arch = ArchKind::Qwen3;
		qcfg.encoder.task = ModelTask::CausalRerank;
		std::vector<int32_t> pfx, sfx;
		CHECK(encode_causal_rerank_prompt(tok, qcfg, "", "hello", "world", 256u, pfx,
		                                  sfx) == 0,
		      "causal rerank prompt");
		CHECK(!pfx.empty() && !sfx.empty(), "causal rerank prefix and suffix non-empty");
		CHECK(pfx.size() + sfx.size() <= 256u, "causal rerank respects max_len");
	}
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

void write_bert_like_dir(const std::string &dir, const std::string &model_type,
                         const std::string &arch_str, bool is_roberta, bool with_cls)
{
	const uint32_t V = 64u, D = 32u, H = 4u, F = 64u, L = 2u;
	const uint32_t max_pos = is_roberta ? 34u : 32u;
	const std::string pfx = is_roberta ? "roberta." : "bert.";
	std::string cfg = "{";
	cfg += "\"model_type\":\"" + model_type + "\",";
	cfg += "\"architectures\":[\"" + arch_str + "\"],";
	cfg += "\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,";
	cfg += "\"intermediate_size\":64,\"vocab_size\":64,";
	cfg += "\"max_position_embeddings\":" + std::to_string(max_pos) + ",";
	cfg += "\"type_vocab_size\":" + std::string(is_roberta ? "1" : "2") + ",";
	if (is_roberta)
		cfg += "\"pad_token_id\":1,";
	cfg += "\"layer_norm_eps\":1e-5,\"hidden_act\":\"gelu\"";
	if (with_cls)
		cfg += ",\"num_labels\":1";
	cfg += "}";
	CHECK(write_text(dir + "/config.json", cfg), "write bert-like config.json");

	MiniSafetensorsWriter w;
	w.add_det(pfx + "embeddings.word_embeddings.weight", {V, D}, 101u);
	w.add_det(pfx + "embeddings.position_embeddings.weight", {max_pos, D}, 102u);
	w.add_det(pfx + "embeddings.token_type_embeddings.weight", {is_roberta ? 1u : 2u, D}, 103u);
	w.add_f32(pfx + "embeddings.LayerNorm.weight", {D}, std::vector<float>(D, 1.0f));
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
		w.add_f32(lp + "attention.output.LayerNorm.weight", {D},
		          std::vector<float>(D, 1.0f));
		w.add_det(lp + "attention.output.LayerNorm.bias", {D}, s + 9u, 0.05f);
		w.add_det(lp + "intermediate.dense.weight", {F, D}, s + 10u);
		w.add_det(lp + "intermediate.dense.bias", {F}, s + 11u, 0.05f);
		w.add_det(lp + "output.dense.weight", {D, F}, s + 12u);
		w.add_det(lp + "output.dense.bias", {D}, s + 13u, 0.05f);
		w.add_f32(lp + "output.LayerNorm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_det(lp + "output.LayerNorm.bias", {D}, s + 14u, 0.05f);
	}
	if (with_cls) {
		if (is_roberta) {
			w.add_det("classifier.dense.weight", {D, D}, 901u);
			w.add_det("classifier.dense.bias", {D}, 902u, 0.05f);
			w.add_det("classifier.out_proj.weight", {1, D}, 903u);
			w.add_det("classifier.out_proj.bias", {1}, 904u, 0.05f);
		} else {
			w.add_det(pfx + "pooler.dense.weight", {D, D}, 901u);
			w.add_det(pfx + "pooler.dense.bias", {D}, 902u, 0.05f);
			w.add_det("classifier.weight", {1, D}, 903u);
			w.add_det("classifier.bias", {1}, 904u, 0.05f);
		}
	}
	CHECK(w.write_file(dir + "/model.safetensors"), "write bert-like safetensors");
	(void)H;
}

void write_modernbert_dir(const std::string &dir, bool with_cls)
{
	const uint32_t V = 64u, D = 32u, F = 64u, L = 2u;
	std::string cfg = R"({
		"model_type": "modernbert",
		"architectures": [)" +
	                  std::string(with_cls ? "\"ModernBertForSequenceClassification\""
	                                       : "\"ModernBertModel\"") +
	                  R"(],
		"hidden_size": 32,
		"num_hidden_layers": 2,
		"num_attention_heads": 4,
		"intermediate_size": 64,
		"vocab_size": 64,
		"max_position_embeddings": 128,
		"norm_eps": 1e-5,
		"global_rope_theta": 160000.0,
		"local_rope_theta": 10000.0,
		"global_attn_every_n_layers": 2,
		"local_attention": 4,
		"classifier_pooling": "mean"
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write modernbert config.json");

	MiniSafetensorsWriter w;
	w.add_det("model.embeddings.tok_embeddings.weight", {V, D}, 301u);
	w.add_f32("model.embeddings.norm.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 400u + l * 20u;
		if (l > 0u)
			w.add_f32(lp + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_det(lp + "attn.Wqkv.weight", {3u * D, D}, s + 1u);
		w.add_det(lp + "attn.Wo.weight", {D, D}, s + 2u);
		w.add_f32(lp + "mlp_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_det(lp + "mlp.Wi.weight", {2u * F, D}, s + 3u);
		w.add_det(lp + "mlp.Wo.weight", {D, F}, s + 4u);
	}
	w.add_f32("model.final_norm.weight", {D}, std::vector<float>(D, 1.0f));
	if (with_cls) {
		w.add_det("head.dense.weight", {D, D}, 490u);
		w.add_f32("head.norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_det("classifier.weight", {1, D}, 491u);
		w.add_det("classifier.bias", {1}, 492u, 0.05f);
	}
	CHECK(w.write_file(dir + "/model.safetensors"), "write modernbert safetensors");
}

void write_embeddinggemma_dir(const std::string &dir)
{
	const uint32_t V = 64u, D = 32u, H = 4u, KV = 2u, HD = 8u, F = 64u, L = 2u;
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
		"max_position_embeddings": 128,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0,
		"rope_local_base_freq": 10000.0,
		"sliding_window": 4,
		"sliding_window_pattern": 2,
		"query_pre_attn_scalar": 8.0
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write gemma3 config.json");

	/* SentenceTransformers modules.json + 1_Pooling + 2_Dense + 3_Dense */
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
	w.add_det("model.embed_tokens.weight", {V, D}, 501u);
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 510u + l * 20u;
		/* Zero-centered norm weights (store 0.05 -> runtime adds 1.0 -> 1.05) */
		w.add_f32(lp + "input_layernorm.weight", {D}, std::vector<float>(D, 0.05f));
		w.add_f32(lp + "post_attention_layernorm.weight", {D},
		          std::vector<float>(D, 0.04f));
		w.add_f32(lp + "pre_feedforward_layernorm.weight", {D},
		          std::vector<float>(D, 0.03f));
		w.add_f32(lp + "post_feedforward_layernorm.weight", {D},
		          std::vector<float>(D, 0.02f));
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, D}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, D}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, D}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {D, H * HD}, s + 4u);
		w.add_f32(lp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 0.01f));
		w.add_f32(lp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 0.01f));
		w.add_det(lp + "mlp.gate_proj.weight", {F, D}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {F, D}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {D, F}, s + 7u);
	}
	w.add_f32("model.norm.weight", {D}, std::vector<float>(D, 0.06f));
	CHECK(w.write_file(dir + "/model.safetensors"), "write gemma3 safetensors");
}

void write_headless_qwen3_dir(const std::string &dir)
{
	const uint32_t V = 64u, D = 32u, H = 4u, KV = 2u, HD = 8u, F = 64u, L = 2u;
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
		"max_position_embeddings": 128,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0
	})";
	CHECK(write_text(dir + "/config.json", cfg), "write headless qwen3 config.json");

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {V, D}, 601u);
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 610u + l * 20u;
		w.add_f32(lp + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32(lp + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, D}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, D}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, D}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {D, H * HD}, s + 4u);
		w.add_f32(lp + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		w.add_f32(lp + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		w.add_det(lp + "mlp.gate_proj.weight", {F, D}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {F, D}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {D, F}, s + 7u);
	}
	w.add_f32("model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	CHECK(w.write_file(dir + "/model.safetensors"), "write headless qwen3 safetensors");
}

void test_encoder_loaders_and_manifests()
{
	ScopedTempDir td("loaders");
	std::string err;

	/* 1. BERT ForSequenceClassification */
	{
		const std::string dir = td.path + "/bert_cls";
		write_bert_like_dir(dir, "bert", "BertForSequenceClassification", false, true);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Bert &&
		              cfg.encoder.task == ModelTask::CrossEncoderRerank,
		      "bert cls task");
		CHECK(cfg.encoder.classifier_kind == ClassifierHeadKind::BertPooler,
		      "bert pooler head kind");
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		ModelWeightManifest m{};
		CHECK(resolve_model_weights(*st, cfg, plan, m) == 0, "bert cls manifest");
		CHECK(!m.has_lm_head && m.lm_head == nullptr, "bert cls headless");
		CHECK(m.position_embd != nullptr && m.token_type_embd != nullptr &&
		              m.token_embd_norm != nullptr,
		      "bert embd tables");
		CHECK(m.layers[0].attn_post_norm != nullptr && m.layers[0].ffn_post_norm != nullptr,
		      "bert post norms");
		CHECK(m.cls_pooler != nullptr && m.cls_output != nullptr, "bert cls head tensors");
		EncoderHeadWeights hw{};
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, err.c_str());
		CHECK(hw.cls_pooler.valid() && hw.cls_output.valid(), "bert cls head loaded");
	}

	/* 2. XLM-RoBERTa embedding & cross-encoder */
	{
		const std::string dir = td.path + "/xlmr_emb";
		write_bert_like_dir(dir, "xlm-roberta", "XLMRobertaModel", true, false);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Bert && cfg.encoder.task == ModelTask::Embedding,
		      "xlmr embed task");
		CHECK(cfg.encoder.pos_embd_offset == 2u && cfg.encoder.is_roberta_framing,
		      "xlmr offset & framing");
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		ModelWeightManifest m{};
		CHECK(resolve_model_weights(*st, cfg, plan, m) == 0, "xlmr embed manifest");
		CHECK(!m.has_lm_head, "xlmr embed headless");
	}

	/* 3. ModernBERT (fused Wqkv + Wi + layer-0 norm skip) */
	{
		const std::string dir = td.path + "/modernbert_cls";
		write_modernbert_dir(dir, true);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::ModernBert &&
		              cfg.encoder.task == ModelTask::CrossEncoderRerank,
		      "modernbert cls");
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		ModelWeightManifest m{};
		CHECK(resolve_model_weights(*st, cfg, plan, m) == 0, "modernbert manifest");
		CHECK(m.layers[0].attn_norm == nullptr && m.layers[1].attn_norm != nullptr,
		      "modernbert layer-0 attn_norm skip");
		CHECK(m.layers[0].full_attn.qkv != nullptr &&
		              m.layers[0].dense_ffn.gate_up != nullptr,
		      "modernbert fused Wqkv/Wi");
		CHECK(m.cls_pooler != nullptr && m.cls_norm != nullptr && m.cls_output != nullptr,
		      "modernbert cls head");
	}

	/* 4. EmbeddingGemma (gemma3_text + zero-centered norm +1.0 + ST Dense modules) */
	{
		const std::string dir = td.path + "/embeddinggemma";
		write_embeddinggemma_dir(dir);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Gemma3 && cfg.is_bidirectional(),
		      "embeddinggemma arch");
		CHECK(cfg.encoder.st_dense_layers.size() == 2u, "embeddinggemma 2 ST dense layers");
		CHECK(encoder_output_dim(cfg) == 16u, "embeddinggemma projected dim == 16");
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		ModelWeightManifest m{};
		CHECK(resolve_model_weights(*st, cfg, plan, m) == 0, "embeddinggemma manifest");
		CHECK(m.layers[0].attn_post_norm != nullptr && m.layers[0].ffn_post_norm != nullptr,
		      "gemma3 4 norms");
		/* Verify zero-centered norm +1.0 materialization */
		std::vector<uint8_t> scratch;
		const uint8_t *ptr = nullptr;
		size_t nb = 0u;
		CHECK(st->materialize_tensor(*m.output_norm, scratch, &ptr, &nb, &err) == 0,
		      err.c_str());
		CHECK(nb == cfg.d_model * sizeof(float), "gemma3 output_norm materialized f32");
		float first_val = 0.0f;
		std::memcpy(&first_val, ptr, sizeof(float));
		CHECK_NEAR(first_val, 1.06f, 1e-5f, "gemma3 zero-centered norm adds +1.0");
		EncoderHeadWeights hw{};
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, err.c_str());
		CHECK(hw.st_dense.size() == 2u && hw.st_dense[0].out_dim == 24u &&
		              hw.st_dense[1].out_dim == 16u,
		      "embeddinggemma ST dense weights loaded");
	}

	/* 5. Headless Qwen3-Embedding */
	{
		const std::string dir = td.path + "/qwen3_embed";
		write_headless_qwen3_dir(dir);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Qwen3 && cfg.encoder.task == ModelTask::Embedding,
		      "qwen3 embed task");
		CHECK(!cfg.tied_embeddings && cfg.encoder.default_pool == EmbedPoolMode::LastToken,
		      "qwen3 embed pool/untied");
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		ModelWeightManifest m{};
		CHECK(resolve_model_weights(*st, cfg, plan, m) == 0, "qwen3 headless manifest");
		CHECK(!m.has_lm_head && m.lm_head == nullptr && m.output_norm != nullptr,
		      "qwen3 headless manifest fields");
	}

	/* 6. Synthetic BERT GGUF */
	{
		const uint32_t V = 32u, D = 16u, F = 32u;
		MiniGgufWriter w;
		w.add_str("general.architecture", "bert");
		w.add_u32("bert.block_count", 1u);
		w.add_u32("bert.embedding_length", D);
		w.add_u32("bert.feed_forward_length", F);
		w.add_u32("bert.attention.head_count", 2u);
		w.add_u32("bert.context_length", 64u);
		w.add_f32("bert.attention.layer_norm_epsilon", 1e-12f);
		w.add_u32("bert.pooling_type", 2u);
		w.add_f32_tensor_vals("token_embd.weight", {D, V},
		                      std::vector<float>(D * V, 0.01f));
		w.add_f32_tensor_vals("position_embd.weight", {D, 64u},
		                      std::vector<float>(D * 64u, 0.01f));
		w.add_f32_tensor_vals("token_types.weight", {D, 2u},
		                      std::vector<float>(D * 2u, 0.01f));
		w.add_f32_tensor_vals("token_embd_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor_vals("token_embd_norm.bias", {D}, std::vector<float>(D, 0.0f));
		w.add_f32_tensor_vals("blk.0.attn_q.weight", {D, D},
		                      std::vector<float>(D * D, 0.01f));
		w.add_f32_tensor_vals("blk.0.attn_k.weight", {D, D},
		                      std::vector<float>(D * D, 0.01f));
		w.add_f32_tensor_vals("blk.0.attn_v.weight", {D, D},
		                      std::vector<float>(D * D, 0.01f));
		w.add_f32_tensor_vals("blk.0.attn_output.weight", {D, D},
		                      std::vector<float>(D * D, 0.01f));
		w.add_f32_tensor_vals("blk.0.attn_output_norm.weight", {D},
		                      std::vector<float>(D, 1.0f));
		w.add_f32_tensor_vals("blk.0.ffn_up.weight", {D, F},
		                      std::vector<float>(D * F, 0.01f));
		w.add_f32_tensor_vals("blk.0.ffn_down.weight", {F, D},
		                      std::vector<float>(F * D, 0.01f));
		w.add_f32_tensor_vals("blk.0.layer_output_norm.weight", {D},
		                      std::vector<float>(D, 1.0f));
		const std::string gp = td.path + "/bert_synth.gguf";
		CHECK(w.write_file(gp), "write bert synth gguf");
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(gp, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::Bert && cfg.is_bidirectional(), "bert gguf arch");
		CHECK(cfg.encoder.default_pool == EmbedPoolMode::Cls,
		      "bert gguf pooling_type=2 -> CLS");
		WeightLoadPlan plan{0u, cfg.n_layers, true, true, {}};
		ModelWeightManifest m{};
		CHECK(resolve_model_weights(*st, cfg, plan, m) == 0, "bert gguf manifest");
		CHECK(m.layers[0].attn_post_norm != nullptr && m.layers[0].ffn_post_norm != nullptr,
		      "bert gguf attn_output_norm/layer_output_norm aliases");
	}
}

/* Independent naive FP64 forward helpers (zero shared code with backend_cpu.cpp) */
std::vector<double> load_f64_tensor(const ModelStore &st, const std::string &name)
{
	const TensorView *tv = st.find_tensor(name);
	if (!tv)
		return {};
	std::vector<uint8_t> scratch;
	const uint8_t *ptr = nullptr;
	size_t nb = 0u;
	if (st.materialize_tensor(*tv, scratch, &ptr, &nb, nullptr) != 0)
		return {};
	const size_t n = nb / sizeof(float);
	std::vector<double> out(n);
	for (size_t i = 0; i < n; i++) {
		float v = 0.0f;
		std::memcpy(&v, ptr + i * sizeof(float), sizeof(float));
		out[i] = static_cast<double>(v);
	}
	return out;
}

std::vector<double> fp64_mm(const std::vector<double> &x, uint32_t N, uint32_t K, uint32_t R,
                            const std::vector<double> &w, const std::vector<double> &b)
{
	std::vector<double> y(static_cast<size_t>(N) * R, 0.0);
	for (uint32_t t = 0; t < N; t++) {
		for (uint32_t r = 0; r < R; r++) {
			double acc = b.empty() ? 0.0 : b[r];
			for (uint32_t k = 0; k < K; k++)
				acc += x[static_cast<size_t>(t) * K + k] *
				       w[static_cast<size_t>(r) * K + k];
			y[static_cast<size_t>(t) * R + r] = acc;
		}
	}
	return y;
}

void fp64_ln(std::vector<double> &x, uint32_t N, uint32_t D, const std::vector<double> &w,
             const std::vector<double> &b, double eps)
{
	for (uint32_t t = 0; t < N; t++) {
		double mean = 0.0;
		for (uint32_t i = 0; i < D; i++)
			mean += x[static_cast<size_t>(t) * D + i];
		mean /= static_cast<double>(D);
		double var = 0.0;
		for (uint32_t i = 0; i < D; i++) {
			double diff = x[static_cast<size_t>(t) * D + i] - mean;
			var += diff * diff;
		}
		var /= static_cast<double>(D);
		const double inv = 1.0 / std::sqrt(var + eps);
		for (uint32_t i = 0; i < D; i++) {
			double v = (x[static_cast<size_t>(t) * D + i] - mean) * inv;
			if (!w.empty())
				v *= w[i];
			if (!b.empty())
				v += b[i];
			x[static_cast<size_t>(t) * D + i] = v;
		}
	}
}

void fp64_rms(std::vector<double> &x, uint32_t N, uint32_t D, const std::vector<double> &w,
              double eps)
{
	for (uint32_t t = 0; t < N; t++) {
		double ss = 0.0;
		for (uint32_t i = 0; i < D; i++) {
			double v = x[static_cast<size_t>(t) * D + i];
			ss += v * v;
		}
		const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + eps);
		for (uint32_t i = 0; i < D; i++)
			x[static_cast<size_t>(t) * D + i] *= inv * w[i];
	}
}

void fp64_rope_neox(double *v, uint32_t HD, uint32_t pos, double theta)
{
	const uint32_t half = HD / 2u;
	for (uint32_t i = 0; i < half; i++) {
		const double inv_f = 1.0 / std::pow(theta, static_cast<double>(2u * i) /
		                                                   static_cast<double>(HD));
		const double ang = static_cast<double>(pos) * inv_f;
		const double c = std::cos(ang);
		const double s = std::sin(ang);
		const double x0 = v[i];
		const double x1 = v[i + half];
		v[i] = x0 * c - x1 * s;
		v[i + half] = x0 * s + x1 * c;
	}
}

double fp64_gelu_exact(double x)
{
	return 0.5 * x * (1.0 + std::erf(x * 0.70710678118654752440));
}

double fp64_gelu_tanh(double x)
{
	return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

double fp64_silu(double x)
{
	return x / (1.0 + std::exp(-x));
}

std::vector<double> fp64_attn(const std::vector<double> &q, const std::vector<double> &k,
                              const std::vector<double> &v, uint32_t N, uint32_t H, uint32_t KV,
                              uint32_t HD, double scale, uint32_t swa_r, bool causal)
{
	const uint32_t gqa = H / KV;
	std::vector<double> out(static_cast<size_t>(N) * H * HD, 0.0);
	for (uint32_t qt = 0; qt < N; qt++) {
		const uint32_t k0 = (swa_r > 0u && qt > swa_r) ? (qt - swa_r) : 0u;
		const uint32_t k1 =
			causal ? qt
			       : ((swa_r > 0u) ? std::min<uint32_t>(N - 1u, qt + swa_r) : (N - 1u));
		for (uint32_t h = 0; h < H; h++) {
			const uint32_t kvh = h / gqa;
			std::vector<double> sc(N, 0.0);
			double mx = -1e300;
			for (uint32_t kt = k0; kt <= k1; kt++) {
				double dot = 0.0;
				for (uint32_t i = 0; i < HD; i++)
					dot += q[(qt * H + h) * HD + i] *
					       k[(kt * KV + kvh) * HD + i];
				sc[kt] = dot * scale;
				if (sc[kt] > mx)
					mx = sc[kt];
			}
			double sum = 0.0;
			for (uint32_t kt = k0; kt <= k1; kt++) {
				sc[kt] = std::exp(sc[kt] - mx);
				sum += sc[kt];
			}
			for (uint32_t kt = k0; kt <= k1; kt++) {
				const double w = sc[kt] / sum;
				for (uint32_t i = 0; i < HD; i++)
					out[(qt * H + h) * HD + i] +=
						w * v[(kt * KV + kvh) * HD + i];
			}
		}
	}
	return out;
}

double max_abs_diff_f32_f64(const std::vector<float> &a, const std::vector<double> &b)
{
	if (a.size() != b.size())
		return 1e9;
	double mx = 0.0;
	for (size_t i = 0; i < a.size(); i++)
		mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
	return mx;
}

void test_cpu_forward_oracles()
{
	ScopedTempDir td("cpu_oracles");
	std::string err;
	const std::vector<int32_t> tokens = {2, 5, 11, 17, 23, 3};
	const std::vector<int32_t> types = {0, 0, 0, 1, 1, 1};
	const uint32_t N = static_cast<uint32_t>(tokens.size());

	/* 1. BERT Cross-Encoder Oracle */
	{
		const std::string dir = td.path + "/bert_oracle";
		write_bert_like_dir(dir, "bert", "BertForSequenceClassification", false, true);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "cpu load bert");
		KvPoolConfig kpc{};
		kpc.max_seq_len = cfg.max_seq_len;
		kpc.max_slots = 1u;
		CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state bert");
		CHECK(cpu->kv_pool_stats().total_blocks == 0u, "bert kv_pool total_blocks == 0");
		CHECK(cpu->embed_tokens_with_types(tokens.data(), types.data(), N) == 0,
		      "cpu embed bert");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, N) == 0, "cpu run bert");
		std::vector<float> got_h(static_cast<size_t>(N) * cfg.d_model);
		CHECK(cpu->extract_last_hidden(N, got_h.data()) == 0, "cpu extract bert");
		std::vector<float> dummy_logits(cfg.vocab_size);
		CHECK(cpu->final_norm_and_lm_head(N, true, dummy_logits.data()) == -ENOTSUP,
		      "bert lm_head -> ENOTSUP");

		/* Independent FP64 oracle */
		const uint32_t D = cfg.d_model, H = cfg.n_heads, HD = cfg.head_dim, F = cfg.d_ff;
		auto te = load_f64_tensor(*st, "token_embd.weight");
		auto pe = load_f64_tensor(*st, "position_embd.weight");
		auto tt = load_f64_tensor(*st, "token_type_embd.weight");
		auto enw = load_f64_tensor(*st, "token_embd_norm.weight");
		auto enb = load_f64_tensor(*st, "token_embd_norm.bias");
		std::vector<double> h(static_cast<size_t>(N) * D);
		for (uint32_t t = 0; t < N; t++) {
			for (uint32_t i = 0; i < D; i++) {
				h[t * D + i] = te[tokens[t] * D + i] + pe[t * D + i] +
				               tt[types[t] * D + i];
			}
		}
		fp64_ln(h, N, D, enw, enb, cfg.rms_eps);
		for (uint32_t l = 0; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			auto q = fp64_mm(h, N, D, D, load_f64_tensor(*st, p + "attn_q.weight"),
			                 load_f64_tensor(*st, p + "attn_q.bias"));
			auto k = fp64_mm(h, N, D, D, load_f64_tensor(*st, p + "attn_k.weight"),
			                 load_f64_tensor(*st, p + "attn_k.bias"));
			auto v = fp64_mm(h, N, D, D, load_f64_tensor(*st, p + "attn_v.weight"),
			                 load_f64_tensor(*st, p + "attn_v.bias"));
			auto ao = fp64_attn(q, k, v, N, H, H, HD,
			                    1.0 / std::sqrt(static_cast<double>(HD)), 0u, false);
			auto po =
				fp64_mm(ao, N, D, D, load_f64_tensor(*st, p + "attn_output.weight"),
			                load_f64_tensor(*st, p + "attn_output.bias"));
			for (size_t i = 0; i < h.size(); i++)
				h[i] += po[i];
			fp64_ln(h, N, D, load_f64_tensor(*st, p + "attn_post_norm.weight"),
			        load_f64_tensor(*st, p + "attn_post_norm.bias"), cfg.rms_eps);
			auto up = fp64_mm(h, N, D, F, load_f64_tensor(*st, p + "ffn_up.weight"),
			                  load_f64_tensor(*st, p + "ffn_up.bias"));
			for (double &x : up)
				x = fp64_gelu_exact(x);
			auto dn = fp64_mm(up, N, F, D, load_f64_tensor(*st, p + "ffn_down.weight"),
			                  load_f64_tensor(*st, p + "ffn_down.bias"));
			for (size_t i = 0; i < h.size(); i++)
				h[i] += dn[i];
			fp64_ln(h, N, D, load_f64_tensor(*st, p + "ffn_post_norm.weight"),
			        load_f64_tensor(*st, p + "ffn_post_norm.bias"), cfg.rms_eps);
		}
		CHECK(max_abs_diff_f32_f64(got_h, h) < 1e-5,
		      "BERT CPU hidden matches FP64 oracle < 1e-5");
	}

	/* 2. XLM-RoBERTa (pos_embd_offset = 2) Oracle */
	{
		const std::string dir = td.path + "/xlmr_oracle";
		write_bert_like_dir(dir, "xlm-roberta", "XLMRobertaModel", true, false);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "cpu load xlmr");
		KvPoolConfig kpc{};
		kpc.max_seq_len = cfg.max_seq_len;
		kpc.max_slots = 1u;
		CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state xlmr");
		CHECK(cpu->kv_pool_stats().total_blocks == 0u, "xlmr kv_pool total_blocks == 0");
		std::vector<int32_t> ztypes(N, 0);
		CHECK(cpu->embed_tokens_with_types(tokens.data(), ztypes.data(), N) == 0,
		      "cpu embed xlmr");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, N) == 0, "cpu run xlmr");
		std::vector<float> got_h(static_cast<size_t>(N) * cfg.d_model);
		CHECK(cpu->extract_last_hidden(N, got_h.data()) == 0, "cpu extract xlmr");

		const uint32_t D = cfg.d_model, H = cfg.n_heads, HD = cfg.head_dim, F = cfg.d_ff;
		auto te = load_f64_tensor(*st, "token_embd.weight");
		auto pe = load_f64_tensor(*st, "position_embd.weight");
		auto tt = load_f64_tensor(*st, "token_type_embd.weight");
		auto enw = load_f64_tensor(*st, "token_embd_norm.weight");
		auto enb = load_f64_tensor(*st, "token_embd_norm.bias");
		std::vector<double> h(static_cast<size_t>(N) * D);
		for (uint32_t t = 0; t < N; t++) {
			for (uint32_t i = 0; i < D; i++) {
				h[t * D + i] = te[tokens[t] * D + i] + pe[(t + 2u) * D + i] + tt[i];
			}
		}
		fp64_ln(h, N, D, enw, enb, cfg.rms_eps);
		for (uint32_t l = 0; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			auto q = fp64_mm(h, N, D, D, load_f64_tensor(*st, p + "attn_q.weight"),
			                 load_f64_tensor(*st, p + "attn_q.bias"));
			auto k = fp64_mm(h, N, D, D, load_f64_tensor(*st, p + "attn_k.weight"),
			                 load_f64_tensor(*st, p + "attn_k.bias"));
			auto v = fp64_mm(h, N, D, D, load_f64_tensor(*st, p + "attn_v.weight"),
			                 load_f64_tensor(*st, p + "attn_v.bias"));
			auto ao = fp64_attn(q, k, v, N, H, H, HD,
			                    1.0 / std::sqrt(static_cast<double>(HD)), 0u, false);
			auto po =
				fp64_mm(ao, N, D, D, load_f64_tensor(*st, p + "attn_output.weight"),
			                load_f64_tensor(*st, p + "attn_output.bias"));
			for (size_t i = 0; i < h.size(); i++)
				h[i] += po[i];
			fp64_ln(h, N, D, load_f64_tensor(*st, p + "attn_post_norm.weight"),
			        load_f64_tensor(*st, p + "attn_post_norm.bias"), cfg.rms_eps);
			auto up = fp64_mm(h, N, D, F, load_f64_tensor(*st, p + "ffn_up.weight"),
			                  load_f64_tensor(*st, p + "ffn_up.bias"));
			for (double &x : up)
				x = fp64_gelu_exact(x);
			auto dn = fp64_mm(up, N, F, D, load_f64_tensor(*st, p + "ffn_down.weight"),
			                  load_f64_tensor(*st, p + "ffn_down.bias"));
			for (size_t i = 0; i < h.size(); i++)
				h[i] += dn[i];
			fp64_ln(h, N, D, load_f64_tensor(*st, p + "ffn_post_norm.weight"),
			        load_f64_tensor(*st, p + "ffn_post_norm.bias"), cfg.rms_eps);
		}
		CHECK(max_abs_diff_f32_f64(got_h, h) < 1e-5,
		      "XLM-R CPU hidden matches FP64 oracle < 1e-5");
	}

	/* 3. ModernBERT (layer-0 skip, fused Wqkv, fused Wi, dual-theta RoPE, SWA radius 2 on layer 1) */
	{
		const std::string dir = td.path + "/modernbert_oracle";
		write_modernbert_dir(dir, true);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "cpu load modernbert");
		KvPoolConfig kpc{};
		kpc.max_seq_len = cfg.max_seq_len;
		kpc.max_slots = 1u;
		CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state modernbert");
		CHECK(cpu->kv_pool_stats().total_blocks == 0u,
		      "modernbert kv_pool total_blocks == 0");
		CHECK(cpu->embed_tokens(tokens.data(), N) == 0, "cpu embed modernbert");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, N) == 0,
		      "cpu run modernbert");
		std::vector<float> got_h(static_cast<size_t>(N) * cfg.d_model);
		CHECK(cpu->extract_last_hidden(N, got_h.data()) == 0, "cpu extract modernbert");

		const uint32_t D = cfg.d_model, H = cfg.n_heads, HD = cfg.head_dim, F = cfg.d_ff;
		auto te = load_f64_tensor(*st, "token_embd.weight");
		std::vector<double> h(static_cast<size_t>(N) * D);
		for (uint32_t t = 0; t < N; t++)
			for (uint32_t i = 0; i < D; i++)
				h[t * D + i] = te[tokens[t] * D + i];
		fp64_ln(h, N, D, load_f64_tensor(*st, "token_embd_norm.weight"), {}, cfg.rms_eps);
		for (uint32_t l = 0; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			std::vector<double> ain = h;
			if (l > 0u)
				fp64_ln(ain, N, D, load_f64_tensor(*st, p + "attn_norm.weight"), {},
				        cfg.rms_eps);
			auto qkv = fp64_mm(ain, N, D, 3u * D,
			                   load_f64_tensor(*st, p + "attn_qkv.weight"), {});
			std::vector<double> q(N * D), k(N * D), v(N * D);
			for (uint32_t t = 0; t < N; t++) {
				for (uint32_t i = 0; i < D; i++) {
					q[t * D + i] = qkv[t * 3u * D + i];
					k[t * D + i] = qkv[t * 3u * D + D + i];
					v[t * D + i] = qkv[t * 3u * D + 2u * D + i];
				}
			}
			const double th = (l == 0u) ? 160000.0 : 10000.0;
			for (uint32_t t = 0; t < N; t++) {
				for (uint32_t hh = 0; hh < H; hh++) {
					fp64_rope_neox(&q[(t * H + hh) * HD], HD, t, th);
					fp64_rope_neox(&k[(t * H + hh) * HD], HD, t, th);
				}
			}
			const uint32_t swa_r = (l == 0u) ? 0u : 2u;
			auto ao = fp64_attn(q, k, v, N, H, H, HD,
			                    1.0 / std::sqrt(static_cast<double>(HD)), swa_r, false);
			auto po = fp64_mm(ao, N, D, D,
			                  load_f64_tensor(*st, p + "attn_output.weight"), {});
			for (size_t i = 0; i < h.size(); i++)
				h[i] += po[i];

			std::vector<double> fin = h;
			fp64_ln(fin, N, D, load_f64_tensor(*st, p + "ffn_norm.weight"), {},
			        cfg.rms_eps);
			auto gu = fp64_mm(fin, N, D, 2u * F,
			                  load_f64_tensor(*st, p + "ffn_gate_up.weight"), {});
			std::vector<double> act(N * F);
			for (uint32_t t = 0; t < N; t++)
				for (uint32_t j = 0; j < F; j++)
					act[t * F + j] = fp64_gelu_exact(gu[t * 2u * F + j]) *
					                 gu[t * 2u * F + F + j];
			auto dn = fp64_mm(act, N, F, D, load_f64_tensor(*st, p + "ffn_down.weight"),
			                  {});
			for (size_t i = 0; i < h.size(); i++)
				h[i] += dn[i];
		}
		fp64_ln(h, N, D, load_f64_tensor(*st, "output_norm.weight"), {}, cfg.rms_eps);
		CHECK(max_abs_diff_f32_f64(got_h, h) < 1e-5,
		      "ModernBERT CPU hidden matches FP64 oracle < 1e-5");
	}

	/* 4. EmbeddingGemma (bidirectional Gemma 3 + ST Dense stack) Oracle */
	{
		const std::string dir = td.path + "/gemma3_oracle";
		write_embeddinggemma_dir(dir);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "cpu load gemma3");
		KvPoolConfig kpc{};
		kpc.max_seq_len = cfg.max_seq_len;
		kpc.max_slots = 1u;
		CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state gemma3");
		CHECK(cpu->kv_pool_stats().total_blocks == 0u, "gemma3 kv_pool total_blocks == 0");
		CHECK(cpu->embed_tokens(tokens.data(), N) == 0, "cpu embed gemma3");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, N) == 0,
		      "cpu run gemma3");
		std::vector<float> got_h(static_cast<size_t>(N) * cfg.d_model);
		CHECK(cpu->extract_last_hidden(N, got_h.data()) == 0, "cpu extract gemma3");

		const uint32_t D = cfg.d_model, H = cfg.n_heads, KV = cfg.n_kv_heads,
			       HD = cfg.head_dim, F = cfg.d_ff;
		auto te = load_f64_tensor(*st, "token_embd.weight");
		std::vector<double> h(static_cast<size_t>(N) * D);
		const double escale = std::sqrt(static_cast<double>(D));
		for (uint32_t t = 0; t < N; t++)
			for (uint32_t i = 0; i < D; i++)
				h[t * D + i] = te[tokens[t] * D + i] * escale;
		for (uint32_t l = 0; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			std::vector<double> ain = h;
			fp64_rms(ain, N, D, load_f64_tensor(*st, p + "attn_norm.weight"),
			         cfg.rms_eps);
			auto q = fp64_mm(ain, N, D, H * HD,
			                 load_f64_tensor(*st, p + "attn_q.weight"), {});
			auto k = fp64_mm(ain, N, D, KV * HD,
			                 load_f64_tensor(*st, p + "attn_k.weight"), {});
			auto v = fp64_mm(ain, N, D, KV * HD,
			                 load_f64_tensor(*st, p + "attn_v.weight"), {});
			fp64_rms(q, N * H, HD, load_f64_tensor(*st, p + "attn_q_norm.weight"),
			         cfg.rms_eps);
			fp64_rms(k, N * KV, HD, load_f64_tensor(*st, p + "attn_k_norm.weight"),
			         cfg.rms_eps);
			const double th = (l == 0u) ? 10000.0 : 1000000.0;
			for (uint32_t t = 0; t < N; t++) {
				for (uint32_t hh = 0; hh < H; hh++)
					fp64_rope_neox(&q[(t * H + hh) * HD], HD, t, th);
				for (uint32_t hh = 0; hh < KV; hh++)
					fp64_rope_neox(&k[(t * KV + hh) * HD], HD, t, th);
			}
			const uint32_t swa_r = (l == 0u) ? 2u : 0u;
			auto ao = fp64_attn(q, k, v, N, H, KV, HD, 1.0 / std::sqrt(8.0), swa_r,
			                    false);
			auto po = fp64_mm(ao, N, H * HD, D,
			                  load_f64_tensor(*st, p + "attn_output.weight"), {});
			fp64_rms(po, N, D, load_f64_tensor(*st, p + "attn_post_norm.weight"),
			         cfg.rms_eps);
			for (size_t i = 0; i < h.size(); i++)
				h[i] += po[i];

			std::vector<double> fin = h;
			fp64_rms(fin, N, D, load_f64_tensor(*st, p + "ffn_norm.weight"),
			         cfg.rms_eps);
			auto gate = fp64_mm(fin, N, D, F,
			                    load_f64_tensor(*st, p + "ffn_gate.weight"), {});
			auto up = fp64_mm(fin, N, D, F, load_f64_tensor(*st, p + "ffn_up.weight"),
			                  {});
			std::vector<double> act(N * F);
			for (size_t i = 0; i < act.size(); i++)
				act[i] = fp64_gelu_tanh(gate[i]) * up[i];
			auto dn = fp64_mm(act, N, F, D, load_f64_tensor(*st, p + "ffn_down.weight"),
			                  {});
			fp64_rms(dn, N, D, load_f64_tensor(*st, p + "ffn_post_norm.weight"),
			         cfg.rms_eps);
			for (size_t i = 0; i < h.size(); i++)
				h[i] += dn[i];
		}
		fp64_rms(h, N, D, load_f64_tensor(*st, "output_norm.weight"), cfg.rms_eps);
		CHECK(max_abs_diff_f32_f64(got_h, h) < 1e-5,
		      "EmbeddingGemma CPU hidden matches FP64 oracle < 1e-5");

		/* Also verify Mean pool + 2-layer ST Dense stack matches FP64 */
		std::vector<float> pooled, proj;
		EncoderHeadWeights hw{};
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, err.c_str());
		CHECK(encoder_pool_hidden(got_h.data(), N, D, EmbedPoolMode::Mean, pooled) == 0,
		      "gemma3 mean pool");
		CHECK(encoder_apply_st_dense(hw, cfg, pooled, proj, &err) == 0, err.c_str());
		std::vector<double> ref_pool(D, 0.0);
		for (uint32_t t = 0; t < N; t++)
			for (uint32_t i = 0; i < D; i++)
				ref_pool[i] += h[t * D + i] / static_cast<double>(N);
		auto ref_d0 = fp64_mm(ref_pool, 1u, 32u, 24u,
		                      load_f64_tensor(*st, "st_dense.0.weight"), {});
		auto ref_d1 = fp64_mm(ref_d0, 1u, 24u, 16u,
		                      load_f64_tensor(*st, "st_dense.1.weight"), {});
		CHECK(max_abs_diff_f32_f64(proj, ref_d1) < 1e-5,
		      "EmbeddingGemma ST Dense projection matches FP64 < 1e-5");
	}

	/* 5. Headless Qwen3-Embedding (causal, no lm_head) */
	{
		const std::string dir = td.path + "/qwen3_embed_oracle";
		write_headless_qwen3_dir(dir);
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(dir, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());

		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0,
		      "cpu load headless qwen3");
		KvPoolConfig kpc{};
		kpc.max_seq_len = cfg.max_seq_len;
		kpc.max_slots = 1u;
		CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc_state headless qwen3");
		CHECK(cpu->embed_tokens(tokens.data(), N) == 0, "cpu embed headless qwen3");
		CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u, N) == 0,
		      "cpu run headless qwen3");
		std::vector<float> got_h(static_cast<size_t>(N) * cfg.d_model);
		CHECK(cpu->extract_last_hidden(N, got_h.data()) == 0, "cpu extract headless qwen3");
		std::vector<float> dummy_logits(cfg.vocab_size);
		CHECK(cpu->final_norm_and_lm_head(N, true, dummy_logits.data()) == -ENOTSUP,
		      "headless qwen3 final_norm_and_lm_head -> -ENOTSUP");

		const uint32_t D = cfg.d_model, H = cfg.n_heads, KV = cfg.n_kv_heads,
			       HD = cfg.head_dim, F = cfg.d_ff;
		auto te = load_f64_tensor(*st, "token_embd.weight");
		std::vector<double> h(static_cast<size_t>(N) * D);
		for (uint32_t t = 0; t < N; t++)
			for (uint32_t i = 0; i < D; i++)
				h[t * D + i] = te[tokens[t] * D + i];
		for (uint32_t l = 0; l < cfg.n_layers; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			std::vector<double> ain = h;
			fp64_rms(ain, N, D, load_f64_tensor(*st, p + "attn_norm.weight"),
			         cfg.rms_eps);
			auto q = fp64_mm(ain, N, D, H * HD,
			                 load_f64_tensor(*st, p + "attn_q.weight"), {});
			auto k = fp64_mm(ain, N, D, KV * HD,
			                 load_f64_tensor(*st, p + "attn_k.weight"), {});
			auto v = fp64_mm(ain, N, D, KV * HD,
			                 load_f64_tensor(*st, p + "attn_v.weight"), {});
			fp64_rms(q, N * H, HD, load_f64_tensor(*st, p + "attn_q_norm.weight"),
			         cfg.rms_eps);
			fp64_rms(k, N * KV, HD, load_f64_tensor(*st, p + "attn_k_norm.weight"),
			         cfg.rms_eps);
			for (uint32_t t = 0; t < N; t++) {
				for (uint32_t hh = 0; hh < H; hh++)
					fp64_rope_neox(&q[(t * H + hh) * HD], HD, t, 1000000.0);
				for (uint32_t hh = 0; hh < KV; hh++)
					fp64_rope_neox(&k[(t * KV + hh) * HD], HD, t, 1000000.0);
			}
			for (double &x : k)
				x = static_cast<double>(
					f16_to_f32(f32_to_f16(static_cast<float>(x))));
			for (double &x : v)
				x = static_cast<double>(
					f16_to_f32(f32_to_f16(static_cast<float>(x))));
			auto ao = fp64_attn(q, k, v, N, H, KV, HD,
			                    1.0 / std::sqrt(static_cast<double>(HD)), 0u, true);
			auto po = fp64_mm(ao, N, H * HD, D,
			                  load_f64_tensor(*st, p + "attn_output.weight"), {});
			for (size_t i = 0; i < h.size(); i++)
				h[i] += po[i];

			std::vector<double> fin = h;
			fp64_rms(fin, N, D, load_f64_tensor(*st, p + "post_attention_norm.weight"),
			         cfg.rms_eps);
			auto gate = fp64_mm(fin, N, D, F,
			                    load_f64_tensor(*st, p + "ffn_gate.weight"), {});
			auto up = fp64_mm(fin, N, D, F, load_f64_tensor(*st, p + "ffn_up.weight"),
			                  {});
			std::vector<double> act(N * F);
			for (size_t i = 0; i < act.size(); i++)
				act[i] = fp64_silu(gate[i]) * up[i];
			auto dn = fp64_mm(act, N, F, D, load_f64_tensor(*st, p + "ffn_down.weight"),
			                  {});
			for (size_t i = 0; i < h.size(); i++)
				h[i] += dn[i];
		}
		fp64_rms(h, N, D, load_f64_tensor(*st, "output_norm.weight"), cfg.rms_eps);
		CHECK(max_abs_diff_f32_f64(got_h, h) < 1e-5,
		      "Headless Qwen3-Embedding CPU hidden matches FP64 oracle < 1e-5");
	}
}

void test_round1_review_regressions()
{
	ScopedTempDir td("r1_reg");
	std::string err;

	/* M5: Causal Gemma3TextModel (without use_bidirectional_attention) is rejected */
	{
		JsonValue root;
		CHECK(json_parse(
			      R"({"model_type":"gemma3_text","architectures":["Gemma3TextModel"],"hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":64,"vocab_size":64,"max_position_embeddings":128})",
			      root, &err) == 0,
		      "parse causal gemma3");
		ModelConfig cfg{};
		CHECK(encoder_parse_hf_config(root, nullptr, cfg, &err) == -ENOTSUP,
		      "causal gemma3_text rejected");
	}

	/* I4 & M5: nomic-bert, jina-bert-v2, and causal gemma3 GGUF rejected */
	for (const char *bad_arch : {"nomic-bert", "jina-bert-v2"}) {
		MiniGgufWriter w;
		w.add_str("general.architecture", bad_arch);
		w.add_u32(std::string(bad_arch) + ".block_count", 1u);
		const std::string gp = td.path + "/" + bad_arch + ".gguf";
		CHECK(w.write_file(gp), "write bad arch gguf");
		GgufFile gf;
		CHECK(gf.open(gp, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(gf.parse_model_config(cfg, &err) == -ENOTSUP,
		      "unsupported encoder GGUF rejected");
	}
	{
		MiniGgufWriter w;
		w.add_str("general.architecture", "gemma3");
		w.add_u32("gemma3.block_count", 1u);
		w.add_u32("gemma3.embedding_length", 16u);
		w.add_u32("gemma3.feed_forward_length", 32u);
		w.add_u32("gemma3.attention.head_count", 2u);
		w.add_u32("gemma3.attention.head_count_kv", 2u);
		w.add_u32("gemma3.attention.key_length", 8u);
		w.add_u32("gemma3.vocab_size", 32u);
		w.add_bool("gemma3.attention.causal", true);
		w.add_u32("gemma3.pooling_type", 1u);
		const std::string gp = td.path + "/causal_gemma3.gguf";
		CHECK(w.write_file(gp), "write causal gemma3 gguf");
		GgufFile gf;
		CHECK(gf.open(gp, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(gf.parse_model_config(cfg, &err) == 0,
		      "causal gemma3 GGUF parses as causal Gemma");
		CHECK(cfg.arch == ArchKind::Gemma && !cfg.is_bidirectional(),
		      "causal gemma3 GGUF does not route to bidirectional EmbeddingGemma");
	}

	/* I1 & I2: llama.cpp modern-bert GGUF (fused ffn_up 2*d_ff, rope.freq_base_swa, dense-first SWA, cls+cls.output) */
	{
		const uint32_t V = 32u, D = 16u, F = 32u;
		MiniGgufWriter w;
		w.add_str("general.architecture", "modern-bert");
		w.add_u32("modern-bert.block_count", 3u);
		w.add_u32("modern-bert.embedding_length", D);
		w.add_u32("modern-bert.feed_forward_length", F);
		w.add_u32("modern-bert.attention.head_count", 2u);
		w.add_u32("modern-bert.context_length", 64u);
		w.add_f32("modern-bert.attention.layer_norm_epsilon", 1e-5f);
		w.add_f32("modern-bert.rope.freq_base", 160000.0f);
		w.add_f32("modern-bert.rope.freq_base_swa", 10000.0f);
		w.add_u32("modern-bert.attention.sliding_window", 128u);
		w.add_u32("modern-bert.attention.global_attn_every_n_layers", 3u);
		w.add_f32_tensor_vals("token_embd.weight", {D, V},
		                      std::vector<float>(D * V, 0.01f));
		w.add_f32_tensor_vals("token_embd_norm.weight", {D}, std::vector<float>(D, 1.0f));
		for (uint32_t l = 0; l < 3u; l++) {
			const std::string p = "blk." + std::to_string(l) + ".";
			if (l > 0u)
				w.add_f32_tensor_vals(p + "attn_norm.weight", {D},
				                      std::vector<float>(D, 1.0f));
			w.add_f32_tensor_vals(p + "attn_qkv.weight", {D, 3u * D},
			                      std::vector<float>(D * 3u * D, 0.01f));
			w.add_f32_tensor_vals(p + "attn_output.weight", {D, D},
			                      std::vector<float>(D * D, 0.01f));
			w.add_f32_tensor_vals(p + "ffn_norm.weight", {D},
			                      std::vector<float>(D, 1.0f));
			w.add_f32_tensor_vals(p + "ffn_up.weight", {D, 2u * F},
			                      std::vector<float>(D * 2u * F, 0.01f));
			w.add_f32_tensor_vals(p + "ffn_down.weight", {F, D},
			                      std::vector<float>(F * D, 0.01f));
		}
		w.add_f32_tensor_vals("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor_vals("cls.weight", {D, D}, std::vector<float>(D * D, 0.01f));
		w.add_f32_tensor_vals("cls.norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor_vals("cls.output.weight", {D, 1u}, std::vector<float>(D, 0.01f));
		const std::string gp = td.path + "/modern_bert.gguf";
		CHECK(w.write_file(gp), "write modern-bert gguf");
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(gp, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.arch == ArchKind::ModernBert, "modern-bert GGUF arch");
		CHECK(encoder_swa_radius(cfg, 0u) == 0u && encoder_swa_radius(cfg, 1u) == 64u &&
		              encoder_swa_radius(cfg, 2u) == 64u,
		      "modern-bert GGUF dense-first SWA");
		CHECK(cfg.encoder.classifier_kind == ClassifierHeadKind::ModernBert,
		      "modern-bert GGUF cls+cls.norm+cls.output -> ModernBert head");
		ModelWeightManifest m{};
		CHECK(resolve_model_weights(*st, cfg, {0u, 3u, true, true, {}}, m) == 0,
		      "modern-bert GGUF manifest");
		CHECK(m.layers[0].dense_ffn.gate_up != nullptr && m.cls_pooler != nullptr &&
		              m.cls_output != nullptr,
		      "modern-bert GGUF fused ffn_up and cls_pooler resolved");
		EncoderHeadWeights hw{};
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, err.c_str());
		CHECK(hw.cls_pooler.valid() && hw.cls_output.valid() && !hw.cls_norm_w.empty(),
		      "modern-bert GGUF head weights loaded");
	}

	/* I3: llama.cpp phantom-space BERT GGUF tokenizer + I5: XLM-R GGUF framing */
	{
		MiniGgufWriter w;
		w.add_str("tokenizer.ggml.model", "bert");
		std::vector<std::string> vocab = {"[PAD]",
		                                  "[UNK]",
		                                  "[CLS]",
		                                  "[SEP]",
		                                  "\xE2\x96\x81hello",
		                                  "\xE2\x96\x81play",
		                                  "ing",
		                                  "\xE2\x96\x81"
		                                  "c",
		                                  "\xE2\x96\x81o",
		                                  "\xE2\x96\x81\xCE\xB1",
		                                  "\xE2\x96\x81\xD0\xBF",
		                                  "\xE2\x96\x81\xC2\xBF"};
		w.add_str_arr("tokenizer.ggml.tokens", vocab);
		w.add_u32("tokenizer.ggml.cls_token_id", 2u);
		w.add_u32("tokenizer.ggml.sep_token_id", 3u);
		w.add_u32("tokenizer.ggml.padding_token_id", 0u);
		w.add_u32("tokenizer.ggml.unknown_token_id", 1u);
		const std::string gp = td.path + "/bert_phantom.gguf";
		CHECK(w.write_file(gp), "write phantom-space bert gguf");
		GgufFile gf;
		CHECK(gf.open(gp, &err) == 0, err.c_str());
		Tokenizer ptok;
		CHECK(ptok.load_from_gguf(gf, &err) == 0, err.c_str());
		/* Tests I3 (phantom space) + I7 (Latin-Ext-A č/ő, Greek Α, Cyrillic П, ¿, U+200B removal) */
		const auto ids = ptok.encode(
			"Hello\xE2\x80\x8B Playing \xC4\x8D \xC5\x91 \xCE\x91 \xD0\x9F \xC2\xBF",
			false, false);
		const std::vector<int32_t> expected = {4, 5, 6, 7, 8, 9, 10, 11};
		CHECK(ids == expected, "phantom-space BERT GGUF + Unicode normalizer (I3 + I7)");
	}

	/* I6: Qwen3-Embedding appends <|endoftext|> (not <|im_end|>) */
	{
		const std::string qdir = td.path + "/q3_eot_tok";
		CHECK(write_text(qdir + "/tokenizer.json", R"({
			"version": "1.0",
			"added_tokens": [
				{"id": 0, "content": "<|endoftext|>", "special": true},
				{"id": 1, "content": "<|im_end|>", "special": true}
			],
			"model": {"type": "BPE", "vocab": {"<|endoftext|>": 0, "<|im_end|>": 1, "a": 2}, "merges": []}
		})"),
		      "write q3 tok");
		CHECK(write_text(qdir + "/tokenizer_config.json", R"({
			"eos_token": "<|im_end|>",
			"pad_token": "<|endoftext|>"
		})"),
		      "write q3 tc");
		Tokenizer qtok;
		CHECK(qtok.load_from_hf_json(qdir, &err) == 0, err.c_str());
		ModelConfig qcfg{};
		qcfg.arch = ArchKind::Qwen3;
		qcfg.encoder.append_eos_for_embed = true;
		std::vector<int32_t> ids, types;
		CHECK(encode_embedding_sequence(qtok, qcfg, "a", 16u, ids, types, false) == 0,
		      "q3 embed seq");
		CHECK(ids.size() == 2u && ids[0] == 2 && ids[1] == 0,
		      "I6: Qwen3-Embedding appends <|endoftext|> (id 0), not <|im_end|>");
	}

	/* M2 & M3: modules.json without Normalize sets normalize_embeddings=false; parent path 'embeddings/' ignored */
	{
		const std::string pdir = td.path + "/embeddings/Qwen3-8B";
		CHECK(write_text(pdir + "/dummy.txt", "x"), "create parent embeddings/Qwen3-8B");
		ModelConfig qcfg{};
		qcfg.arch = ArchKind::Qwen3;
		encoder_discover_st_modules(pdir, qcfg, nullptr);
		CHECK(qcfg.encoder.task == ModelTask::Generation,
		      "M3: parent folder name does not flip Qwen3 task");

		const std::string mdir = td.path + "/no_norm_mod";
		CHECK(write_text(
			      mdir + "/modules.json",
			      R"([{"idx":0,"name":"0","path":"","type":"sentence_transformers.models.Transformer"}])"),
		      "write modules.json without Normalize");
		ModelConfig bcfg{};
		bcfg.arch = ArchKind::Bert;
		bcfg.encoder.normalize_embeddings = true;
		encoder_discover_st_modules(mdir, bcfg, nullptr);
		CHECK(!bcfg.encoder.normalize_embeddings,
		      "M2: modules.json without Normalize disables L2 normalization");
	}

	/* R2-1: GGUF gemma-embedding dense_2 / dense_3 discovery and head loading */
	{
		const uint32_t V = 32u, D = 16u, F = 32u;
		MiniGgufWriter w;
		w.add_str("general.architecture", "gemma-embedding");
		w.add_u32("gemma-embedding.block_count", 1u);
		w.add_u32("gemma-embedding.embedding_length", D);
		w.add_u32("gemma-embedding.feed_forward_length", F);
		w.add_u32("gemma-embedding.attention.head_count", 2u);
		w.add_u32("gemma-embedding.context_length", 64u);
		w.add_f32_tensor_vals("token_embd.weight", {D, V},
		                      std::vector<float>(D * V, 0.01f));
		w.add_f32_tensor_vals("dense_2.weight", {D, 24u},
		                      std::vector<float>(D * 24u, 0.02f));
		w.add_f32_tensor_vals("dense_3.weight", {24u, 8u},
		                      std::vector<float>(24u * 8u, 0.03f));
		const std::string gp = td.path + "/gemma_dense.gguf";
		CHECK(w.write_file(gp), "write gemma-embedding dense gguf");
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(gp, st, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.encoder.st_dense_layers.size() == 2u && encoder_output_dim(cfg) == 8u,
		      "R2-1: GGUF dense_2/dense_3 discovered");
		EncoderHeadWeights hw{};
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, err.c_str());
		CHECK(hw.st_dense.size() == 2u && hw.st_dense[1].out_dim == 8u,
		      "R2-1: GGUF dense_2/dense_3 loaded");
	}

	/* R2-2: Qwen3 GGUF pooling_type=3 sets append_eos_for_embed; pooling_type=4 untied cls.output rejected */
	{
		const uint32_t V = 32u, D = 16u, F = 32u;
		MiniGgufWriter w;
		w.add_str("general.architecture", "qwen3");
		w.add_u32("qwen3.block_count", 1u);
		w.add_u32("qwen3.embedding_length", D);
		w.add_u32("qwen3.feed_forward_length", F);
		w.add_u32("qwen3.attention.head_count", 2u);
		w.add_u32("qwen3.context_length", 64u);
		w.add_u32("qwen3.pooling_type", 3u);
		w.add_f32_tensor_vals("token_embd.weight", {D, V},
		                      std::vector<float>(D * V, 0.01f));
		const std::string gp = td.path + "/q3_emb.gguf";
		CHECK(w.write_file(gp), "write q3 emb gguf");
		GgufFile gf;
		CHECK(gf.open(gp, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(gf.parse_model_config(cfg, &err) == 0, err.c_str());
		CHECK(cfg.encoder.task == ModelTask::Embedding && cfg.encoder.append_eos_for_embed,
		      "R2-2: Qwen3 GGUF pooling_type=3 sets append_eos_for_embed");
	}
	{
		const uint32_t V = 32u, D = 16u, F = 32u;
		MiniGgufWriter w;
		w.add_str("general.architecture", "qwen3");
		w.add_u32("qwen3.block_count", 1u);
		w.add_u32("qwen3.embedding_length", D);
		w.add_u32("qwen3.feed_forward_length", F);
		w.add_u32("qwen3.attention.head_count", 2u);
		w.add_u32("qwen3.context_length", 64u);
		w.add_u32("qwen3.pooling_type", 4u);
		w.add_f32_tensor_vals("token_embd.weight", {D, V},
		                      std::vector<float>(D * V, 0.01f));
		w.add_f32_tensor_vals("cls.output.weight", {D, 1u}, std::vector<float>(D, 0.01f));
		const std::string gp = td.path + "/q3_rank_bad.gguf";
		CHECK(w.write_file(gp), "write q3 rank bad gguf");
		GgufFile gf;
		CHECK(gf.open(gp, &err) == 0, err.c_str());
		ModelConfig cfg{};
		CHECK(gf.parse_model_config(cfg, &err) == -ENOTSUP,
		      "R2-2: Qwen3 GGUF pooling_type=4 with untied cls.output rejected");
	}

	/* R2-4: ModernBERT hidden_activation=silu maps to SwiGlu */
	{
		JsonValue root;
		CHECK(json_parse(
			      R"({"model_type":"modernbert","hidden_activation":"silu","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":64,"vocab_size":64,"max_position_embeddings":128})",
			      root, &err) == 0,
		      "parse modernbert silu");
		ModelConfig cfg{};
		CHECK(encoder_parse_hf_config(root, nullptr, cfg, &err) == 0, err.c_str());
		CHECK(cfg.encoder.ffn_act == FfnActivation::SwiGlu,
		      "R2-4: ModernBERT silu -> SwiGlu");
	}
}

} /* namespace */

int main()
{
	test_encoder_hf_config_parsing();
	test_pooling_dense_and_classifier_heads();
	test_wordpiece_tokenizer_and_framing();
	test_encoder_loaders_and_manifests();
	test_cpu_forward_oracles();
	test_round1_review_regressions();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_encoder: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_encoder: PASS\n");
	return 0;
}
