/*
 * Cinder: tests/test_engine_encoder.cpp
 *
 * Unit & oracle tests for dedicated embedding models, bidirectional encoders
 * (BERT, XLM-RoBERTa / BGE-M3, ModernBERT, EmbeddingGemma), cross-encoder
 * rerankers, causal yes/no rerankers (Qwen3-Reranker), WordPiece tokenization,
 * HF safetensors / SentenceTransformers / GGUF loaders, ModelWeightManifest,
 * and CpuRefBackend exact FP32 execution.
 */
#include "backend.h"
#include "encoder_model.h"
#include "gguf.h"
#include "hf_config.h"
#include "json.h"
#include "model_config.h"
#include "model_store.h"
#include "model_weight_manifest.h"
#include "tokenizer.h"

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

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                        \
	do {                                                                                    \
		if (!(cond)) {                                                                  \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
			g_failures++;                                                           \
		}                                                                               \
	} while (0)

#define CHECK_NEAR(a, b, tol, msg)                                                              \
	do {                                                                                    \
		const double _va = static_cast<double>(a);                                      \
		const double _vb = static_cast<double>(b);                                      \
		if (!(std::fabs(_va - _vb) <= static_cast<double>(tol))) {                      \
			std::fprintf(stderr, "FAIL [%s:%d]: %s (got %.8f, expected %.8f)\n",   \
				     __FILE__, __LINE__, (msg), _va, _vb);                      \
			g_failures++;                                                           \
		}                                                                               \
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
	void add_f32_tensor_vals(const std::string &name,
				 const std::vector<uint64_t> &dims,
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
		CHECK(cfg.is_bert() && cfg.is_bidirectional() && cfg.is_encoder_only(), "bert flags");
		CHECK(cfg.encoder.task == ModelTask::CrossEncoderRerank, "bert cross-encoder task");
		CHECK(cfg.encoder.classifier_kind == ClassifierHeadKind::BertPooler, "bert pooler head");
		CHECK(cfg.encoder.use_layer_norm && cfg.encoder.norm_has_bias && cfg.encoder.post_norm, "bert norm flags");
		CHECK(!cfg.encoder.use_rope && cfg.encoder.has_pos_embd && cfg.encoder.pos_embd_offset == 0u, "bert pos embd");
		CHECK(cfg.encoder.type_vocab_size == 2u && !cfg.encoder.is_roberta_framing, "bert framing");
		CHECK(cfg.encoder.ffn_act == FfnActivation::GeluExact, "bert gelu exact");
		CHECK(cfg.layer_state_bytes(0u, 512u) == 0u, "bidirectional layer_state_bytes == 0");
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
		CHECK(cfg.encoder.pos_embd_offset == 2u, "xlm-r pos_embd_offset = pad_token_id + 1");
		CHECK(cfg.encoder.is_roberta_framing, "xlm-r roberta framing");
		CHECK(cfg.encoder.default_pool == EmbedPoolMode::Cls, "xlm-r default CLS pooling");
		CHECK(cfg.max_seq_len == 8192u, "xlm-r max_seq_len = max_position_embeddings - offset");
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
		CHECK(cfg.encoder.use_layer_norm && !cfg.encoder.norm_has_bias && !cfg.encoder.post_norm, "modernbert pre-ln no-bias");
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
		CHECK(!cfg.encoder.use_layer_norm && cfg.encoder.has_post_sublayer_norm, "gemma3 rms + post sublayer norm");
		CHECK(cfg.encoder.ffn_act == FfnActivation::GeGluTanh, "gemma3 GeGluTanh");
		CHECK(cfg.has_qk_norm, "gemma3 qk_norm");
		CHECK_NEAR(cfg.encoder.embed_scale, std::sqrt(768.0f), 1e-4f, "gemma3 embed_scale = sqrt(d_model)");
		CHECK_NEAR(cfg.encoder.attn_scale_override, 1.0f / std::sqrt(256.0f), 1e-6f, "gemma3 attn_scale_override");
		CHECK(encoder_swa_radius(cfg, 0u) == 511u, "gemma3 layer 0 SWA radius = 511");
		CHECK(encoder_swa_radius(cfg, 4u) == 511u, "gemma3 layer 4 SWA radius = 511");
		CHECK(encoder_swa_radius(cfg, 5u) == 0u, "gemma3 layer 5 global");
	}
}

void test_pooling_dense_and_classifier_heads()
{
	/* Pooling modes: 3 tokens x 4 dims */
	const float hidden[12] = {
		1.0f, 2.0f, 3.0f, 4.0f,
		5.0f, 6.0f, 7.0f, 8.0f,
		9.0f, 10.0f, 11.0f, 12.0f,
	};
	std::vector<float> out;
	CHECK(encoder_pool_hidden(hidden, 3u, 4u, EmbedPoolMode::Cls, out) == 0, "CLS pool");
	CHECK(out.size() == 4u, "CLS pool dim");
	CHECK_NEAR(out[0], 1.0f, 1e-6f, "CLS[0]");
	CHECK_NEAR(out[3], 4.0f, 1e-6f, "CLS[3]");

	CHECK(encoder_pool_hidden(hidden, 3u, 4u, EmbedPoolMode::Mean, out) == 0, "Mean pool");
	CHECK_NEAR(out[0], 5.0f, 1e-6f, "Mean[0]");
	CHECK_NEAR(out[3], 8.0f, 1e-6f, "Mean[3]");

	CHECK(encoder_pool_hidden(hidden, 3u, 4u, EmbedPoolMode::LastToken, out) == 0, "LastToken pool");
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
		0.5f, -0.25f, 0.1f, 0.2f,
		-0.3f, 0.4f, 0.5f, -0.1f,
		0.2f, 0.2f, -0.4f, 0.3f,
	};
	d0.bias = {0.1f, -0.2f, 0.05f};
	EncoderLinearF32 d1{};
	d1.in_dim = 3u;
	d1.out_dim = 2u;
	d1.weight = {
		1.0f, -0.5f, 0.25f,
		-0.75f, 0.5f, 1.25f,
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
		CHECK(encoder_apply_classifier_head(bhw, bcfg, p, true, raw, &err) == 0, err.c_str());
		CHECK(encoder_apply_classifier_head(bhw, bcfg, p, false, prob, &err) == 0, err.c_str());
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
		CHECK(encoder_apply_classifier_head(rhw, rcfg, p, true, raw, &err) == 0, err.c_str());
		CHECK(encoder_apply_classifier_head(rhw, rcfg, p, false, prob, &err) == 0, err.c_str());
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
		CHECK(encoder_apply_classifier_head(mhw, mcfg, p, true, raw, &err) == 0, err.c_str());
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
		CHECK(encoder_apply_classifier_head(lhw, lcfg, {0.25f, 0.5f}, true, raw, &err) == 0, err.c_str());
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
	CHECK(write_text(td.path + "/tokenizer_config.json", tc_json), "write wp tokenizer_config.json");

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
		CHECK(ids == expected, "WordPiece max_input_chars_per_word and missing piece -> [UNK]");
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
		CHECK(gtok.cls_id() == 101 && gtok.sep_id() == 102 && gtok.pad_id() == 0 && gtok.unk_id() == 100,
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
		CHECK(encode_embedding_sequence(tok, bcfg, "hello world", 16u, ids, types, false) == 0, "bert embed seq");
		CHECK(ids == (std::vector<int32_t>{101, 1, 2, 102}), "bert embed [CLS] hello world [SEP]");
		CHECK(types == (std::vector<int32_t>{0, 0, 0, 0}), "bert embed type_ids all 0");

		/* Short query + long doc -> query preserved intact, doc truncated */
		CHECK(encode_rerank_pair(tok, bcfg, "query", "doc doc doc doc doc doc", 7u, ids, types) == 0,
		      "bert pair truncation");
		/* [CLS] query [SEP] doc doc doc [SEP] -> len 7 */
		CHECK(ids == (std::vector<int32_t>{101, 10, 102, 11, 11, 11, 102}),
		      "bert pair preserves query and truncates doc");
		CHECK(types == (std::vector<int32_t>{0, 0, 0, 1, 1, 1, 1}),
		      "bert pair type_ids 0 for query segment and 1 for doc segment");

		/* Both query and doc long -> longest-first truncation stays <= max_len */
		CHECK(encode_rerank_pair(tok, bcfg, "query query query query", "doc doc doc doc", 7u, ids, types) == 0,
		      "bert pair both long");
		CHECK(ids.size() == 7u && ids.front() == 101 && ids.back() == 102, "bert pair fits max_len=7");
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
		CHECK(encode_rerank_pair(tok, rcfg, "query", "doc world", 16u, ids, types) == 0, "roberta pair");
		CHECK(ids == (std::vector<int32_t>{101, 10, 102, 102, 11, 2, 102}),
		      "roberta pair uses double SEP separator");
		CHECK(types == (std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0}), "roberta type_ids all 0");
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
		CHECK(encode_causal_rerank_prompt(tok, qcfg, "", "hello", "world", 256u, pfx, sfx) == 0,
		      "causal rerank prompt");
		CHECK(!pfx.empty() && !sfx.empty(), "causal rerank prefix and suffix non-empty");
		CHECK(pfx.size() + sfx.size() <= 256u, "causal rerank respects max_len");
	}
}

} /* namespace */

int main()
{
	test_encoder_hf_config_parsing();
	test_pooling_dense_and_classifier_heads();
	test_wordpiece_tokenizer_and_framing();
	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_encoder: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_encoder: PASS\n");
	return 0;
}
