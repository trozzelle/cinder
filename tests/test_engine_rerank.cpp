/*
 * Cinder WS-3C: tests/test_engine_rerank.cpp
 *
 * Offline end-to-end tests for:
 *   - DualGpuEngine::embed_sequence (Auto/Cls/Mean/LastToken, ST Dense heads, L2 norm, headless Qwen3)
 *   - DualGpuEngine::rerank_documents (BERT/XLM-R/ModernBERT cross-encoders & Qwen3 causal shared-prefix KV reuse)
 *   - CinderServer HTTP POST /v1/rerank, POST /rerank, upgraded /v1/embeddings, task guards, /v1/models, /metrics
 *   - ModelFootprint bidirectional/task accounting, router.toml `role` validation,
 *     DevicePoolManager smart auto-Metal placement, and CinderRouterServer /v1/rerank + /rerank proxying
 */
#include "backend.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"
#include "encoder_model.h"
#include "json.h"
#include "model_config.h"
#include "model_fit.h"
#include "model_store.h"
#include "scheduler.h"
#include "server.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::cli;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__,             \
			             std::string(msg).c_str());                                    \
			++g_failures;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct ScopedTempDir {
	fs::path path;
	explicit ScopedTempDir(const char *tag)
	{
		char tmpl[128];
		std::snprintf(tmpl, sizeof(tmpl), "/tmp/cinder_rerank_%s_XXXXXX", tag);
		char *d = ::mkdtemp(tmpl);
		if (d)
			path = d;
	}
	~ScopedTempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
};

bool write_text(const fs::path &p, const std::string &s)
{
	std::error_code ec;
	fs::create_directories(p.parent_path(), ec);
	std::ofstream f(p, std::ios::binary);
	if (!f)
		return false;
	f.write(s.data(), static_cast<std::streamsize>(s.size()));
	return static_cast<bool>(f);
}

struct MiniSafetensorsWriter {
	struct Entry {
		std::string name;
		std::vector<uint64_t> shape;
		std::vector<float> vals;
	};
	std::vector<Entry> entries;

	static std::vector<float> det_vals(size_t n, uint32_t seed, float scale = 0.08f)
	{
		std::vector<float> v(n);
		uint32_t s = seed ? seed : 1u;
		for (size_t i = 0; i < n; i++) {
			s = s * 1664525u + 1013904223u;
			const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
			v[i] = u * scale;
		}
		return v;
	}

	void add_det(const std::string &name, std::vector<uint64_t> shape, uint32_t seed,
	             float scale = 0.08f)
	{
		size_t n = 1u;
		for (uint64_t d : shape)
			n *= static_cast<size_t>(d);
		entries.push_back({name, std::move(shape), det_vals(n, seed, scale)});
	}

	void add_const(const std::string &name, std::vector<uint64_t> shape, float val)
	{
		size_t n = 1u;
		for (uint64_t d : shape)
			n *= static_cast<size_t>(d);
		entries.push_back({name, std::move(shape), std::vector<float>(n, val)});
	}

	bool write_file(const fs::path &path) const
	{
		std::error_code ec;
		fs::create_directories(path.parent_path(), ec);
		JsonValue hdr = JsonValue::make_object();
		size_t off = 0u;
		for (const Entry &e : entries) {
			JsonValue obj = JsonValue::make_object();
			obj["dtype"] = "F32";
			JsonValue sh = JsonValue::make_array();
			for (uint64_t d : e.shape)
				sh.push_back(static_cast<int64_t>(d));
			obj["shape"] = std::move(sh);
			JsonValue offs = JsonValue::make_array();
			offs.push_back(static_cast<int64_t>(off));
			offs.push_back(static_cast<int64_t>(off + e.vals.size() * sizeof(float)));
			obj["data_offsets"] = std::move(offs);
			hdr[e.name] = std::move(obj);
			off += e.vals.size() * sizeof(float);
		}
		std::string hs = json_stringify(hdr);
		while ((hs.size() % 8u) != 0u)
			hs.push_back(' ');
		std::ofstream f(path, std::ios::binary);
		if (!f)
			return false;
		const uint64_t hlen = hs.size();
		f.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
		f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
		for (const Entry &e : entries) {
			f.write(reinterpret_cast<const char *>(e.vals.data()),
			        static_cast<std::streamsize>(e.vals.size() * sizeof(float)));
		}
		return static_cast<bool>(f);
	}
};

constexpr uint32_t kVocab = 64u;

/* Small WordPiece tokenizer covering query/document words for synthetic encoder tests. */
void write_wordpiece_tokenizer(const fs::path &dir, bool roberta_specials = false)
{
	const std::string cls_tok = roberta_specials ? "<s>" : "[CLS]";
	const std::string sep_tok = roberta_specials ? "</s>" : "[SEP]";
	const std::string pad_tok = roberta_specials ? "<pad>" : "[PAD]";
	const std::string unk_tok = roberta_specials ? "<unk>" : "[UNK]";

	JsonValue vocab = JsonValue::make_object();
	vocab[pad_tok] = int64_t(0);
	vocab[cls_tok] = int64_t(1);
	vocab[sep_tok] = int64_t(2);
	vocab[unk_tok] = int64_t(3);
	const char *words[] = {"hello", "world",  "paris", "france", "capital",  "river", "seine",
	                       "tokyo", "japan",  "apple", "metal",  "radeon",   "gpu",   "cinder",
	                       "fast",  "search", "query", "doc",    "document", "yes",   "no",
	                       "cat",   "dog",    "sun",   "moon",   "code",     "rust",  "cpp",
	                       "test",  "alpha",  "beta",  "gamma",  "delta",    "##s",   "##ing",
	                       "##ed",  ",",      ".",     "!",      "?"};
	int64_t id = 4;
	for (const char *w : words)
		vocab[w] = id++;
	while (id < static_cast<int64_t>(kVocab)) {
		vocab["tok" + std::to_string(id)] = id;
		id++;
	}

	JsonValue model = JsonValue::make_object();
	model["type"] = "WordPiece";
	model["unk_token"] = unk_tok;
	model["continuing_subword_prefix"] = "##";
	model["max_input_chars_per_word"] = int64_t(100);
	model["vocab"] = std::move(vocab);

	JsonValue norm = JsonValue::make_object();
	norm["type"] = "BertNormalizer";
	norm["lowercase"] = true;
	norm["strip_accents"] = true;

	JsonValue root = JsonValue::make_object();
	root["normalizer"] = std::move(norm);
	root["model"] = std::move(model);

	JsonValue tc = JsonValue::make_object();
	tc["cls_token"] = cls_tok;
	tc["sep_token"] = sep_tok;
	tc["pad_token"] = pad_tok;
	tc["unk_token"] = unk_tok;
	tc["bos_token"] = cls_tok;
	tc["eos_token"] = sep_tok;

	(void)write_text(dir / "tokenizer.json", json_stringify(root));
	(void)write_text(dir / "tokenizer_config.json", json_stringify(tc));
}

/* Byte-level BPE tokenizer with Qwen3 special tokens + "yes"/"no" tokens for causal reranking. */
void write_qwen_bpe_tokenizer(const fs::path &dir)
{
	JsonValue vocab = JsonValue::make_object();
	const char *toks[] = {"<|endoftext|>",
	                      "<|im_start|>",
	                      "<|im_end|>",
	                      "<think>",
	                      "</think>",
	                      "yes",
	                      "no",
	                      "ye",
	                      "a",
	                      "b",
	                      "c",
	                      "d",
	                      "e",
	                      "f",
	                      "g",
	                      "h",
	                      "i",
	                      "j",
	                      "k",
	                      "l",
	                      "m",
	                      "n",
	                      "o",
	                      "p",
	                      "q",
	                      "r",
	                      "s",
	                      "t",
	                      "u",
	                      "v",
	                      "w",
	                      "x",
	                      "y",
	                      "z",
	                      "A",
	                      "B",
	                      "C",
	                      "D",
	                      "E",
	                      "F",
	                      "G",
	                      "H",
	                      "I",
	                      "J",
	                      "K",
	                      "L",
	                      "M",
	                      "N",
	                      "O",
	                      "P",
	                      "Q",
	                      "R",
	                      "S",
	                      "T",
	                      "U",
	                      "V",
	                      "W",
	                      "\xC4\xA0",
	                      "\xC4\x8A",
	                      ":",
	                      "<",
	                      ">",
	                      ".",
	                      "\""};
	int64_t id = 0;
	for (const char *t : toks) {
		if (id < static_cast<int64_t>(kVocab))
			vocab[t] = id++;
	}
	while (id < static_cast<int64_t>(kVocab)) {
		vocab["x" + std::to_string(id)] = id;
		id++;
	}

	JsonValue added = JsonValue::make_array();
	auto add_sp = [&](int64_t tid, const char *content) {
		JsonValue e = JsonValue::make_object();
		e["id"] = tid;
		e["content"] = content;
		e["special"] = true;
		added.push_back(std::move(e));
	};
	add_sp(0, "<|endoftext|>");
	add_sp(1, "<|im_start|>");
	add_sp(2, "<|im_end|>");
	add_sp(3, "<think>");
	add_sp(4, "</think>");

	JsonValue merges = JsonValue::make_array();
	merges.push_back("y e");
	merges.push_back("ye s");
	merges.push_back("n o");
	JsonValue model = JsonValue::make_object();
	model["type"] = "BPE";
	model["vocab"] = std::move(vocab);
	model["merges"] = std::move(merges);

	JsonValue pre = JsonValue::make_object();
	pre["type"] = "ByteLevel";

	JsonValue root = JsonValue::make_object();
	root["added_tokens"] = std::move(added);
	root["pre_tokenizer"] = std::move(pre);
	root["model"] = std::move(model);

	JsonValue tc = JsonValue::make_object();
	tc["bos_token"] = "<|im_start|>";
	tc["eos_token"] = "<|im_end|>";
	tc["pad_token"] = "<|endoftext|>";

	(void)write_text(dir / "tokenizer.json", json_stringify(root));
	(void)write_text(dir / "tokenizer_config.json", json_stringify(tc));
}

void write_bert_reranker_dir(const fs::path &dir, bool is_roberta, uint32_t num_labels = 1u)
{
	const uint32_t D = 32u, F = 64u, L = 2u, max_pos = is_roberta ? 130u : 128u;
	const std::string mtype = is_roberta ? "xlm-roberta" : "bert";
	const std::string arch = is_roberta ? "XLMRobertaForSequenceClassification"
	                                    : "BertForSequenceClassification";
	const std::string pfx = is_roberta ? "roberta." : "bert.";

	std::string cfg = "{";
	cfg += "\"model_type\":\"" + mtype + "\",";
	cfg += "\"architectures\":[\"" + arch + "\"],";
	cfg += "\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,";
	cfg += "\"intermediate_size\":64,\"vocab_size\":64,\"num_labels\":" +
	       std::to_string(num_labels) + ",";
	cfg += "\"max_position_embeddings\":" + std::to_string(max_pos) + ",";
	cfg += "\"type_vocab_size\":" + std::string(is_roberta ? "1" : "2") + ",";
	if (is_roberta)
		cfg += "\"pad_token_id\":1,";
	cfg += "\"layer_norm_eps\":1e-5,\"hidden_act\":\"gelu\"}";
	(void)write_text(dir / "config.json", cfg);
	write_wordpiece_tokenizer(dir, is_roberta);

	MiniSafetensorsWriter w;
	w.add_det(pfx + "embeddings.word_embeddings.weight", {kVocab, D}, 101u);
	w.add_det(pfx + "embeddings.position_embeddings.weight", {max_pos, D}, 102u);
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
	if (is_roberta) {
		w.add_det("classifier.dense.weight", {D, D}, 301u);
		w.add_det("classifier.dense.bias", {D}, 302u, 0.05f);
		w.add_det("classifier.out_proj.weight", {num_labels, D}, 303u, 0.2f);
		w.add_det("classifier.out_proj.bias", {num_labels}, 304u, 0.05f);
	} else {
		w.add_det("bert.pooler.dense.weight", {D, D}, 311u);
		w.add_det("bert.pooler.dense.bias", {D}, 312u, 0.05f);
		w.add_det("classifier.weight", {num_labels, D}, 313u, 0.2f);
		w.add_det("classifier.bias", {num_labels}, 314u, 0.05f);
	}
	(void)w.write_file(dir / "model.safetensors");
}

void write_modernbert_reranker_dir(const fs::path &dir)
{
	const uint32_t D = 32u, F = 64u, L = 2u;
	const std::string cfg = R"({
		"model_type": "modernbert",
		"architectures": ["ModernBertForSequenceClassification"],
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
		"local_attention": 8,
		"classifier_pooling": "mean",
		"num_labels": 1
	})";
	(void)write_text(dir / "config.json", cfg);
	write_wordpiece_tokenizer(dir, false);

	MiniSafetensorsWriter w;
	w.add_det("model.embeddings.tok_embeddings.weight", {kVocab, D}, 401u);
	w.add_const("model.embeddings.norm.weight", {D}, 1.0f);
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 410u + l * 20u;
		if (l > 0u)
			w.add_const(lp + "attn_norm.weight", {D}, 1.0f);
		w.add_det(lp + "attn.Wqkv.weight", {3u * D, D}, s + 1u);
		w.add_det(lp + "attn.Wo.weight", {D, D}, s + 2u);
		w.add_const(lp + "mlp_norm.weight", {D}, 1.0f);
		w.add_det(lp + "mlp.Wi.weight", {2u * F, D}, s + 3u);
		w.add_det(lp + "mlp.Wo.weight", {D, F}, s + 4u);
	}
	w.add_const("model.final_norm.weight", {D}, 1.0f);
	w.add_det("head.dense.weight", {D, D}, 480u);
	w.add_const("head.norm.weight", {D}, 1.0f);
	w.add_det("classifier.weight", {1u, D}, 482u, 0.25f);
	w.add_det("classifier.bias", {1u}, 483u, 0.05f);
	(void)w.write_file(dir / "model.safetensors");
}

void write_embeddinggemma_dir(const fs::path &dir)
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
		"max_position_embeddings": 128,
		"rms_norm_eps": 1e-6,
		"rope_theta": 1000000.0,
		"rope_local_base_freq": 10000.0,
		"sliding_window": 9,
		"sliding_window_pattern": 2,
		"query_pre_attn_scalar": 16.0
	})";
	(void)write_text(dir / "config.json", cfg);
	write_wordpiece_tokenizer(dir, false);
	(void)write_text(dir / "modules.json", R"([
		{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
		{"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
		{"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"},
		{"idx": 3, "name": "3", "path": "3_Dense", "type": "sentence_transformers.models.Dense"},
		{"idx": 4, "name": "4", "path": "4_Normalize", "type": "sentence_transformers.models.Normalize"}
	])");
	(void)write_text(dir / "1_Pooling/config.json",
	                 R"({"pooling_mode_mean_tokens": true, "pooling_mode_cls_token": false})");
	(void)write_text(
		dir / "2_Dense/config.json",
		R"({"in_features": 64, "out_features": 48, "bias": false, "activation_function": "torch.nn.modules.linear.Identity"})");
	(void)write_text(
		dir / "3_Dense/config.json",
		R"({"in_features": 48, "out_features": 32, "bias": false, "activation_function": "torch.nn.modules.linear.Identity"})");
	MiniSafetensorsWriter d2, d3;
	d2.add_det("linear.weight", {48u, 64u}, 580u);
	d3.add_det("linear.weight", {32u, 48u}, 581u);
	(void)d2.write_file(dir / "2_Dense/model.safetensors");
	(void)d3.write_file(dir / "3_Dense/model.safetensors");

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {kVocab, D}, 501u);
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 510u + l * 20u;
		w.add_const(lp + "input_layernorm.weight", {D}, 0.05f);
		w.add_const(lp + "post_attention_layernorm.weight", {D}, 0.04f);
		w.add_const(lp + "pre_feedforward_layernorm.weight", {D}, 0.03f);
		w.add_const(lp + "post_feedforward_layernorm.weight", {D}, 0.02f);
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, D}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, D}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, D}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {D, H * HD}, s + 4u);
		w.add_const(lp + "self_attn.q_norm.weight", {HD}, 0.01f);
		w.add_const(lp + "self_attn.k_norm.weight", {HD}, 0.01f);
		w.add_det(lp + "mlp.gate_proj.weight", {F, D}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {F, D}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {D, F}, s + 7u);
	}
	w.add_const("model.norm.weight", {D}, 0.06f);
	(void)w.write_file(dir / "model.safetensors");
}

void write_qwen3_dir(const fs::path &dir, bool headless_embed, bool tag_reranker)
{
	const uint32_t D = 32u, H = 4u, KV = 2u, HD = 8u, F = 64u, L = 2u;
	std::string cfg = "{";
	cfg += "\"model_type\":\"qwen3\",";
	cfg += "\"architectures\":[\"" +
	       std::string(headless_embed ? "Qwen3Model" : "Qwen3ForCausalLM") + "\"],";
	if (tag_reranker)
		cfg += "\"_name_or_path\":\"Qwen/Qwen3-Reranker-0.6B\",";
	cfg += "\"tie_word_embeddings\":false,";
	cfg += "\"hidden_size\":32,\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_"
	       "value_heads\":2,";
	cfg += "\"head_dim\":8,\"intermediate_size\":64,\"vocab_size\":64,\"max_position_"
	       "embeddings\":256,";
	cfg += "\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0}";
	(void)write_text(dir / "config.json", cfg);
	write_qwen_bpe_tokenizer(dir);

	MiniSafetensorsWriter w;
	w.add_det("model.embed_tokens.weight", {kVocab, D}, 601u);
	for (uint32_t l = 0; l < L; l++) {
		const std::string lp = "model.layers." + std::to_string(l) + ".";
		const uint32_t s = 610u + l * 20u;
		w.add_const(lp + "input_layernorm.weight", {D}, 1.0f);
		w.add_const(lp + "post_attention_layernorm.weight", {D}, 1.0f);
		w.add_det(lp + "self_attn.q_proj.weight", {H * HD, D}, s + 1u);
		w.add_det(lp + "self_attn.k_proj.weight", {KV * HD, D}, s + 2u);
		w.add_det(lp + "self_attn.v_proj.weight", {KV * HD, D}, s + 3u);
		w.add_det(lp + "self_attn.o_proj.weight", {D, H * HD}, s + 4u);
		w.add_const(lp + "self_attn.q_norm.weight", {HD}, 1.0f);
		w.add_const(lp + "self_attn.k_norm.weight", {HD}, 1.0f);
		w.add_det(lp + "mlp.gate_proj.weight", {F, D}, s + 5u);
		w.add_det(lp + "mlp.up_proj.weight", {F, D}, s + 6u);
		w.add_det(lp + "mlp.down_proj.weight", {D, F}, s + 7u);
	}
	w.add_const("model.norm.weight", {D}, 1.0f);
	if (!headless_embed)
		w.add_det("lm_head.weight", {kVocab, D}, 699u, 0.25f);
	(void)w.write_file(dir / "model.safetensors");
}

/* ---- HTTP loopback helper ---- */

struct HttpReply {
	int status = 0;
	std::string body;
	std::string raw;
};

HttpReply http_request(uint16_t port, const std::string &method, const std::string &path,
                       const std::string &body = "")
{
	HttpReply rep;
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return rep;
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return rep;
	}
	std::string req =
		method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
	if (!body.empty()) {
		req += "Content-Type: application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n";
	}
	req += "\r\n" + body;
	size_t sent = 0u;
	while (sent < req.size()) {
		ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
		if (n <= 0)
			break;
		sent += static_cast<size_t>(n);
	}
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n > 0)
			rep.raw.append(buf, static_cast<size_t>(n));
		else if (n < 0 && errno == EINTR)
			continue;
		else
			break;
	}
	::close(fd);
	const size_t sp1 = rep.raw.find(' ');
	if (sp1 != std::string::npos)
		rep.status = std::atoi(rep.raw.c_str() + sp1 + 1u);
	const size_t hdr_end = rep.raw.find("\r\n\r\n");
	if (hdr_end != std::string::npos)
		rep.body = rep.raw.substr(hdr_end + 4u);
	return rep;
}

bool wait_server_ready(uint16_t port)
{
	for (int i = 0; i < 200; i++) {
		HttpReply r = http_request(port, "GET", "/health");
		if (r.status == 200)
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(15));
	}
	return false;
}

/* ---- Task 9 tests: DualGpuEngine embed_sequence & rerank_documents ---- */

void test_engine_embedding_and_heads(const fs::path &root)
{
	const fs::path gemma_dir = root / "embeddinggemma";
	write_embeddinggemma_dir(gemma_dir);

	DualGpuEngine eng;
	EngineOptions opts{};
	opts.mode = ExecMode::SingleCpu;
	opts.model_path = gemma_dir.string();
	opts.context_len = 128u;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "EmbeddingGemma init failed: " + err);
	CHECK(eng.model_task() == ModelTask::Embedding, "EmbeddingGemma task == Embedding");
	CHECK(eng.embedding_dim() == 32u, "EmbeddingGemma embedding_dim == 32 (post st_dense)");
	CHECK(eng.kv_pool_stats().pool.total_blocks == 0u,
	      "bidirectional model allocates 0 KV blocks");

	std::vector<int32_t> ids, tids;
	CHECK(encode_embedding_sequence(eng.tokenizer(), eng.config(), "paris capital france", 128u,
	                                ids, tids) == 0,
	      "encode_embedding_sequence");
	std::vector<float> emb_auto, emb_cls;
	CHECK(eng.embed_sequence(ids, EmbedPoolMode::Auto, true, emb_auto, &err, &tids) == 0,
	      "embed_sequence Auto: " + err);
	CHECK(emb_auto.size() == 32u, "post-dense embedding size == 32");
	double norm_sq = 0.0;
	for (float x : emb_auto)
		norm_sq += static_cast<double>(x) * x;
	CHECK(std::fabs(std::sqrt(norm_sq) - 1.0) < 1e-5, "post-dense L2 norm == 1.0");

	CHECK(eng.embed_sequence(ids, EmbedPoolMode::Cls, true, emb_cls, &err, &tids) == 0,
	      "embed_sequence Cls: " + err);
	CHECK(emb_cls.size() == 32u, "Cls embedding size == 32");

	/* Embedding model must reject generation and reranking cleanly. */
	RunStats st{};
	CHECK(eng.generate(ids, 4u, st, nullptr, &err) == -ENOTSUP,
	      "embedding generate -> -ENOTSUP");
	RerankResult rr{};
	CHECK(eng.rerank_documents("paris", {"france"}, RerankOptions{}, rr, &err) == -ENOTSUP,
	      "embedding rerank -> -ENOTSUP");

	/* Headless Qwen3-Embedding */
	const fs::path qwen_dir = root / "qwen3_embed";
	write_qwen3_dir(qwen_dir, /*headless_embed=*/true, /*tag_reranker=*/false);
	DualGpuEngine qeng;
	opts.model_path = qwen_dir.string();
	CHECK(qeng.init(opts, &err) == 0, "Qwen3-Embedding init failed: " + err);
	CHECK(qeng.model_task() == ModelTask::Embedding, "Qwen3-Embedding task == Embedding");
	std::vector<int32_t> qids, qtids;
	CHECK(encode_embedding_sequence(qeng.tokenizer(), qeng.config(), "hello world", 128u, qids,
	                                qtids) == 0,
	      "encode Qwen3-Embedding");
	std::vector<float> qemb_auto, qemb_last;
	CHECK(qeng.embed_sequence(qids, EmbedPoolMode::Auto, true, qemb_auto, &err) == 0,
	      "Qwen3 embed Auto");
	CHECK(qeng.embed_sequence(qids, EmbedPoolMode::LastToken, true, qemb_last, &err) == 0,
	      "Qwen3 embed Last");
	CHECK(qemb_auto.size() == qeng.config().d_model, "Qwen3 embed dim");
	for (size_t i = 0; i < qemb_auto.size(); i++)
		CHECK(std::fabs(qemb_auto[i] - qemb_last[i]) < 1e-6f, "Qwen3 Auto == LastToken");
	CHECK(qeng.generate(qids, 2u, st, nullptr, &err) == -ENOTSUP,
	      "headless Qwen3 generate -> -ENOTSUP");
	CHECK(qeng.rerank_documents("q", {"d"}, RerankOptions{}, rr, &err) == -ENOTSUP,
	      "headless Qwen3 rerank -> -ENOTSUP");
	std::printf("[PASS] test_engine_embedding_and_heads\n");
}

void test_engine_cross_encoder_rerankers(const fs::path &root)
{
	struct Case {
		const char *name;
		fs::path dir;
	};
	const fs::path bert_dir = root / "bert_cls";
	const fs::path xlmr_dir = root / "xlmr_cls";
	const fs::path mbert_dir = root / "mbert_cls";
	write_bert_reranker_dir(bert_dir, false, 1u);
	write_bert_reranker_dir(xlmr_dir, true, 2u);
	write_modernbert_reranker_dir(mbert_dir);

	const std::vector<std::string> docs = {"paris is the capital of france",
	                                       "tokyo is the capital of japan",
	                                       "apple metal and radeon gpu search"};

	for (const Case &c : {Case{"BERT-cls", bert_dir}, Case{"XLMR-cls2", xlmr_dir},
	                      Case{"ModernBERT-cls", mbert_dir}}) {
		DualGpuEngine eng;
		EngineOptions opts{};
		opts.mode = ExecMode::SingleCpu;
		opts.model_path = c.dir.string();
		opts.context_len = 128u;
		std::string err;
		CHECK(eng.init(opts, &err) == 0, std::string(c.name) + " init failed: " + err);
		CHECK(eng.model_task() == ModelTask::CrossEncoderRerank,
		      std::string(c.name) + " task == CrossEncoderRerank");

		RerankOptions ro_prob{};
		ro_prob.raw_scores = false;
		RerankOptions ro_raw{};
		ro_raw.raw_scores = true;

		RerankResult r_prob, r_raw;
		CHECK(eng.rerank_documents("paris capital", docs, ro_prob, r_prob, &err) == 0,
		      std::string(c.name) + " rerank prob: " + err);
		CHECK(eng.rerank_documents("paris capital", docs, ro_raw, r_raw, &err) == 0,
		      std::string(c.name) + " rerank raw: " + err);
		CHECK(r_prob.scores.size() == docs.size() && r_raw.scores.size() == docs.size(),
		      std::string(c.name) + " score count");
		CHECK(r_prob.prompt_tokens > 0u && r_prob.prompt_tokens == r_raw.prompt_tokens,
		      std::string(c.name) + " prompt_tokens");
		for (size_t i = 0; i < docs.size(); i++) {
			const float expected = encoder_sigmoid(r_raw.scores[i]);
			CHECK(std::fabs(r_prob.scores[i] - expected) < 1e-6f,
			      std::string(c.name) + " sigmoid(raw) == prob");
		}

		/* Verify exact match against direct CpuRefBackend + encoder_apply_classifier_head oracle. */
		std::unique_ptr<ModelStore> st;
		CHECK(open_model_store(c.dir.string(), st, &err) == 0, "open store for oracle");
		ModelConfig cfg{};
		CHECK(st->parse_model_config(cfg, &err) == 0, "parse cfg for oracle");
		EncoderHeadWeights hw{};
		CHECK(encoder_load_head_weights(*st, cfg, hw, &err) == 0, "load heads for oracle");
		auto cpu = create_cpu_backend();
		CHECK(cpu->load_model(*st, cfg, 0u, cfg.n_layers, true, true) == 0, "cpu load");
		KvPoolConfig kpc{};
		kpc.max_seq_len = 128u;
		kpc.max_slots = 1u;
		CHECK(cpu->alloc_state_paged(kpc) == 0, "cpu alloc");

		for (size_t i = 0; i < docs.size(); i++) {
			std::vector<int32_t> ids, tids;
			CHECK(encode_rerank_pair(eng.tokenizer(), cfg, "paris capital", docs[i],
			                         128u, ids, tids) == 0,
			      "oracle pair encode");
			CHECK(cpu->embed_tokens_with_types(ids.data(),
			                                   tids.empty() ? nullptr : tids.data(),
			                                   static_cast<uint32_t>(ids.size())) == 0,
			      "oracle embed");
			CHECK(cpu->run_layer_range_slot(0u, cfg.n_layers, 0u, 0u,
			                                static_cast<uint32_t>(ids.size())) == 0,
			      "oracle forward");
			std::vector<float> rows(ids.size() * cfg.d_model);
			CHECK(cpu->extract_last_hidden(static_cast<uint32_t>(ids.size()),
			                               rows.data()) == 0,
			      "oracle extract");
			std::vector<float> pooled;
			CHECK(encoder_pool_hidden(
				      rows.data(), static_cast<uint32_t>(ids.size()), cfg.d_model,
				      encoder_resolve_pool_mode(cfg, EmbedPoolMode::Auto),
				      pooled) == 0,
			      "oracle pool");
			float oracle_raw = 0.0f;
			CHECK(encoder_apply_classifier_head(hw, cfg, pooled, true, oracle_raw,
			                                    &err) == 0,
			      "oracle head");
			CHECK(std::fabs(oracle_raw - r_raw.scores[i]) < 1e-5f,
			      std::string(c.name) + " oracle exactness");
		}
	}
	std::printf("[PASS] test_engine_cross_encoder_rerankers\n");
}

void test_engine_causal_reranker_prefix_reuse(const fs::path &root)
{
	const fs::path qdir = root / "qwen3_reranker";
	write_qwen3_dir(qdir, /*headless_embed=*/false, /*tag_reranker=*/true);

	DualGpuEngine eng;
	EngineOptions opts{};
	opts.mode = ExecMode::SingleCpu;
	opts.model_path = qdir.string();
	opts.context_len = 256u;
	std::string err;
	CHECK(eng.init(opts, &err) == 0, "Qwen3-Reranker init failed: " + err);
	CHECK(eng.model_task() == ModelTask::CausalRerank, "Qwen3-Reranker task == CausalRerank");

	const std::vector<std::string> docs = {"alpha beta gamma", "delta alpha",
	                                       "beta gamma delta alpha beta", "gamma"};
	RerankOptions ro{};
	ro.instruction = "Judge relevance";
	ro.raw_scores = true;

	/* Multi-doc batch uses shared-query KV prefix reuse on slot 0. */
	RerankResult batch_raw, batch_prob;
	CHECK(eng.rerank_documents("alpha query", docs, ro, batch_raw, &err) == 0,
	      "causal batch rerank raw: " + err);
	ro.raw_scores = false;
	CHECK(eng.rerank_documents("alpha query", docs, ro, batch_prob, &err) == 0,
	      "causal batch rerank prob: " + err);
	CHECK(batch_raw.scores.size() == docs.size(), "causal score count");
	CHECK(batch_raw.prompt_tokens > 0u, "causal prompt_tokens > 0");

	/* Compare against independent single-document forwards (zero prefix reuse across docs). */
	uint64_t sum_tokens = 0u;
	ro.raw_scores = true;
	for (size_t i = 0; i < docs.size(); i++) {
		RerankResult single;
		CHECK(eng.rerank_documents("alpha query", {docs[i]}, ro, single, &err) == 0,
		      "causal single doc rerank: " + err);
		CHECK(single.scores.size() == 1u, "single score count");
		sum_tokens += single.prompt_tokens;
		CHECK(std::fabs(batch_raw.scores[i] - single.scores[0]) < 1e-4f,
		      "shared-query KV prefix reuse matches independent forward within 1e-4");
		CHECK(std::fabs(batch_prob.scores[i] - encoder_sigmoid(single.scores[0])) < 1e-5f,
		      "causal prob == sigmoid(raw)");
	}
	CHECK(batch_raw.prompt_tokens == sum_tokens,
	      "prompt_tokens matches sum of per-doc prompt lengths");

	/* Cancellation mid-request returns -ECANCELED cleanly and resets slot 0. */
	std::atomic<bool> cancel_now{true};
	ro.cancel_flag = &cancel_now;
	RerankResult cancelled_res;
	CHECK(eng.rerank_documents("alpha query", docs, ro, cancelled_res, &err) == -ECANCELED,
	      "pre-cancelled causal rerank returns -ECANCELED");
	ro.cancel_flag = nullptr;
	RerankResult after_cancel;
	CHECK(eng.rerank_documents("alpha query", {docs[0]}, ro, after_cancel, &err) == 0,
	      "engine remains usable after cancelled rerank");
	std::printf("[PASS] test_engine_causal_reranker_prefix_reuse\n");
}

/* ---- Task 10 tests: CinderServer /v1/rerank, /v1/embeddings & task guards ---- */

void test_server_rerank_and_guards(const fs::path &root)
{
	const fs::path bert_dir = root / "bert_cls";
	const fs::path gemma_dir = root / "embeddinggemma";

	/* 1. Cross-encoder reranker server */
	{
		ServerOptions sopts{};
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "bge-rerank-synth";
		sopts.engine.mode = ExecMode::SingleCpu;
		sopts.engine.model_path = bert_dir.string();
		sopts.engine.context_len = 128u;

		CinderServer srv;
		std::string serr;
		CHECK(srv.start(sopts, &serr) == 0, "rerank server start: " + serr);
		const uint16_t port = srv.bound_port();
		CHECK(wait_server_ready(port), "rerank server ready");

		/* /v1/models reports "task": "rerank" */
		HttpReply mr = http_request(port, "GET", "/v1/models");
		CHECK(mr.status == 200, "GET /v1/models 200");
		JsonValue mj;
		CHECK(json_parse(mr.body, mj, &serr) == 0, "parse /v1/models JSON");
		CHECK(mj["data"].as_array()[0]["task"].as_string() == "rerank",
		      "/v1/models task == rerank");

		/* Generation endpoints return HTTP 400 on cross-encoder reranker */
		CHECK(http_request(
			      port, "POST", "/v1/chat/completions",
			      R"({"model":"bge-rerank-synth","messages":[{"role":"user","content":"hi"}]})")
		                      .status == 400,
		      "chat/completions on reranker -> 400");
		CHECK(http_request(port, "POST", "/v1/completions",
		                   R"({"model":"bge-rerank-synth","prompt":"hi"})")
		                      .status == 400,
		      "completions on reranker -> 400");
		CHECK(http_request(
			      port, "POST", "/v1/messages",
			      R"({"model":"bge-rerank-synth","max_tokens":8,"messages":[{"role":"user","content":"hi"}]})")
		                      .status == 400,
		      "/v1/messages on reranker -> 400");
		CHECK(http_request(port, "POST", "/v1/responses",
		                   R"({"model":"bge-rerank-synth","input":"hi"})")
		                      .status == 400,
		      "/v1/responses on reranker -> 400");
		CHECK(http_request(
			      port, "POST", "/api/chat",
			      R"({"model":"bge-rerank-synth","messages":[{"role":"user","content":"hi"}]})")
		                      .status == 400,
		      "/api/chat on reranker -> 400");
		CHECK(http_request(port, "POST", "/api/generate",
		                   R"({"model":"bge-rerank-synth","prompt":"hi"})")
		                      .status == 400,
		      "/api/generate on reranker -> 400");

		/* POST /v1/rerank with top_n=2, return_documents=true */
		HttpReply rr = http_request(
			port, "POST", "/v1/rerank",
			R"({"query":"paris capital","documents":["paris france","tokyo japan","seine river"],"top_n":2,"return_documents":true})");
		CHECK(rr.status == 200, "POST /v1/rerank 200: " + rr.body);
		JsonValue rj;
		CHECK(json_parse(rr.body, rj, &serr) == 0, "parse /v1/rerank JSON");
		CHECK(rj["model"].as_string() == "bge-rerank-synth", "rerank model field");
		CHECK(rj["results"].is_array() && rj["results"].as_array().size() == 2u, "top_n=2");
		const double s0 = rj["results"].as_array()[0]["relevance_score"].as_double();
		const double s1 = rj["results"].as_array()[1]["relevance_score"].as_double();
		CHECK(s0 >= s1, "results sorted descending");
		CHECK(rj["results"].as_array()[0].find("document") != nullptr &&
		              rj["results"].as_array()[0]["document"]["text"].is_string(),
		      "return_documents includes document.text");
		CHECK(rj["usage"]["prompt_tokens"].as_int() > 0, "rerank usage prompt_tokens > 0");

		/* POST /rerank alias with object documents and return_documents=false */
		HttpReply r2 = http_request(
			port, "POST", "/rerank",
			R"({"query":"paris","documents":[{"text":"paris france"},{"text":"tokyo"}],"return_documents":false})");
		CHECK(r2.status == 200, "POST /rerank alias 200");
		JsonValue r2j;
		CHECK(json_parse(r2.body, r2j, &serr) == 0, "parse /rerank JSON");
		CHECK(r2j["results"].as_array().size() == 2u, "all 2 docs returned");
		CHECK(r2j["results"].as_array()[0].find("document") == nullptr,
		      "document omitted when return_documents=false");

		/* Empty documents array -> 200 with empty results */
		HttpReply re = http_request(port, "POST", "/v1/rerank",
		                            R"({"query":"paris","documents":[]})");
		CHECK(re.status == 200, "empty documents -> 200");
		JsonValue rej;
		CHECK(json_parse(re.body, rej, &serr) == 0, "parse empty rerank JSON");
		CHECK(rej["results"].as_array().empty() &&
		              rej["usage"]["prompt_tokens"].as_int() == 0,
		      "empty documents -> empty results and 0 tokens");

		/* Malformed requests -> 400 */
		CHECK(http_request(port, "POST", "/v1/rerank", R"({"query":"","documents":["a"]})")
		                      .status == 400,
		      "empty query -> 400");
		CHECK(http_request(port, "POST", "/v1/rerank",
		                   R"({"query":"a","documents":["b"],"top_n":0})")
		                      .status == 400,
		      "top_n=0 -> 400");

		/* /metrics increments cinder_serve_rerank_requests_total */
		HttpReply met = http_request(port, "GET", "/metrics");
		CHECK(met.status == 200, "GET /metrics 200");
		CHECK(met.body.find("cinder_serve_rerank_requests_total 3") != std::string::npos,
		      "cinder_serve_rerank_requests_total == 3");

		srv.stop();
	}

	/* 2. EmbeddingGemma server: /v1/embeddings (cls + auto + Matryoshka) & rerank/chat rejection */
	{
		ServerOptions sopts{};
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "embgemma-synth";
		sopts.engine.mode = ExecMode::SingleCpu;
		sopts.engine.model_path = gemma_dir.string();
		sopts.engine.context_len = 128u;

		CinderServer srv;
		std::string serr;
		CHECK(srv.start(sopts, &serr) == 0, "embed server start: " + serr);
		const uint16_t port = srv.bound_port();
		CHECK(wait_server_ready(port), "embed server ready");

		HttpReply mr = http_request(port, "GET", "/v1/models");
		JsonValue mj;
		CHECK(mr.status == 200 && json_parse(mr.body, mj, &serr) == 0,
		      "parse embed /v1/models");
		CHECK(mj["data"].as_array()[0]["task"].as_string() == "embedding",
		      "/v1/models task == embedding");

		CHECK(http_request(
			      port, "POST", "/v1/chat/completions",
			      R"({"model":"embgemma-synth","messages":[{"role":"user","content":"hi"}]})")
		                      .status == 400,
		      "chat on embedding model -> 400");
		CHECK(http_request(port, "POST", "/v1/rerank",
		                   R"({"query":"paris","documents":["france"]})")
		                      .status == 400,
		      "/v1/rerank on embedding model -> 400");

		/* Upgraded /v1/embeddings: pooling="cls" + Matryoshka dimensions=16 after 64->48->32 st_dense */
		HttpReply er = http_request(
			port, "POST", "/v1/embeddings",
			R"({"input":"paris capital","pooling":"cls","dimensions":16})");
		CHECK(er.status == 200, "POST /v1/embeddings cls+dims16 200: " + er.body);
		JsonValue ej;
		CHECK(json_parse(er.body, ej, &serr) == 0, "parse /v1/embeddings JSON");
		const auto &vec = ej["data"].as_array()[0]["embedding"].as_array();
		CHECK(vec.size() == 16u, "Matryoshka dims == 16");
		double ss = 0.0;
		for (const JsonValue &x : vec)
			ss += x.as_double() * x.as_double();
		CHECK(std::fabs(std::sqrt(ss) - 1.0) < 1e-4, "Matryoshka embedding re-normalized");

		/* dimensions > embedding_dim() (32) rejected with 400 even though d_model is 64 */
		CHECK(http_request(port, "POST", "/v1/embeddings",
		                   R"({"input":"paris","dimensions":33})")
		                      .status == 400,
		      "dimensions > st_dense out_features -> 400");

		srv.stop();
	}
	std::printf("[PASS] test_server_rerank_and_guards\n");
}

/* ---- Task 11 tests: ModelFootprint, router.toml role, auto-Metal placement, /v1/rerank proxy ---- */

HardwareProfile make_test_hw()
{
	constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
	constexpr uint64_t kMiB = 1024ull * 1024ull;
	HardwareProfile hw;
	hw.host_ram_bytes = 64ull * kGiB;
	hw.metal_working_set_bytes = 48ull * kGiB;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull * kGiB;
	hw.hip_vram_free_bytes = 31ull * kGiB;
	hw.hip_dart_pool_bytes = 2047ull * kMiB;
	return hw;
}

void test_footprint_and_router_config(const fs::path &root)
{
	const fs::path gemma_dir = root / "embeddinggemma";
	const fs::path bert_dir = root / "bert_cls";
	ModelFootprint fp;
	std::string err;
	CHECK(inspect_model_footprint(gemma_dir.string(), KvCacheType::F16, KvCacheType::F16, fp,
	                              &err) == 0,
	      "inspect EmbeddingGemma footprint: " + err);
	CHECK(fp.bidirectional, "EmbeddingGemma footprint bidirectional == true");
	CHECK(fp.task == ModelTask::Embedding, "EmbeddingGemma footprint task == Embedding");
	CHECK(fp.kv_bytes_per_token == 0u, "EmbeddingGemma kv_bytes_per_token == 0");

	ModelFootprint bfp;
	CHECK(inspect_model_footprint(bert_dir.string(), KvCacheType::F16, KvCacheType::F16, bfp,
	                              &err) == 0,
	      "inspect BERT reranker footprint: " + err);
	CHECK(bfp.bidirectional && bfp.task == ModelTask::CrossEncoderRerank &&
	              bfp.kv_bytes_per_token == 0u,
	      "BERT reranker footprint fields");

	/* Bidirectional footprint never plans dual-GPU LayerSplit/ExpertSplit, and JSON preserves n_layers. */
	{
		constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
		HardwareProfile hw = make_test_hw();
		ModelFootprint big_bidir = bfp;
		big_bidir.n_layers = 24u;
		big_bidir.total_weight_bytes =
			50ull *
			kGiB; /* exceeds both 43.2 GiB Metal and 23.5 GiB HIP individually, fits combined */
		big_bidir.shared_trunk_bytes = 50ull * kGiB;
		big_bidir.per_layer_bytes.assign(24u, (50ull * kGiB) / 24u);

		FitRequest freq{};
		freq.policy = AutoPolicy::MetalFirst;
		FitPlan p_auto = plan_model_fit(big_bidir, hw, freq);
		CHECK(!p_auto.fits,
		      "oversized bidirectional encoder must NOT fall back to LayerSplit");

		FitRequest fexp{};
		fexp.mode_explicit = true;
		fexp.explicit_mode = FitExecMode::LayerSplit;
		FitPlan p_exp = plan_model_fit(bfp, hw, fexp);
		CHECK(!p_exp.fits, "explicit LayerSplit rejected for bidirectional encoder");

		FitRequest fok{};
		fok.policy = AutoPolicy::MetalFirst;
		FitPlan p_ok = plan_model_fit(bfp, hw, fok);
		CHECK(p_ok.fits, "small bidirectional encoder fits Metal");
		const std::string fjson = format_fit_plan_json(bfp, hw, p_ok);
		JsonValue fj;
		CHECK(json_parse(fjson, fj, &err) == 0, "parse fit plan JSON");
		CHECK(fj["model"]["n_layers"].as_int() == static_cast<int64_t>(bfp.n_layers),
		      "fit plan JSON preserves model.n_layers");
		CHECK(fj["model"]["task"].as_string() == "rerank" &&
		              fj["model"]["bidirectional"].as_bool(),
		      "fit plan JSON includes task and bidirectional");
	}

	/* Valid role values in router.toml */
	const fs::path ok_toml = root / "router_ok.toml";
	const std::string ok_cfg = "[router]\ndiscover_cache = false\n"
	                           "[[models]]\nid = \"e\"\nmodel = \"" +
	                           gemma_dir.string() +
	                           "\"\nrole = \"embed\"\n"
	                           "[[models]]\nid = \"r\"\nmodel = \"" +
	                           bert_dir.string() +
	                           "\"\nrole = \"rerank\"\n"
	                           "[[models]]\nid = \"c\"\nmodel = \"" +
	                           gemma_dir.string() +
	                           "\"\nrole = \"chat\"\n"
	                           "[[models]]\nid = \"a\"\nmodel = \"" +
	                           bert_dir.string() + "\"\nrole = \"auto\"\n";
	CHECK(write_text(ok_toml, ok_cfg), "write router_ok.toml");
	RouterConfig rc_ok;
	CHECK(load_router_config(ok_toml.string(), "", false, rc_ok, &err) == 0,
	      "load_router_config valid roles: " + err);
	CHECK(rc_ok.models.size() == 4u, "4 models parsed");
	CHECK(rc_ok.models[0].role == RouterModelRole::Embed, "role embed");
	CHECK(rc_ok.models[1].role == RouterModelRole::Rerank, "role rerank");
	CHECK(rc_ok.models[2].role == RouterModelRole::Chat, "role chat");
	CHECK(rc_ok.models[3].role == RouterModelRole::Auto, "role auto");

	/* Invalid role value rejected with <path>:<line>: */
	const fs::path bad_toml = root / "router_bad.toml";
	CHECK(write_text(bad_toml, "[router]\ndiscover_cache = false\n"
	                           "[[models]]\nid = \"e\"\nmodel = \"" +
	                                   gemma_dir.string() + "\"\nrole = \"bogus\"\n"),
	      "write router_bad.toml");
	RouterConfig rc_bad;
	err.clear();
	CHECK(load_router_config(bad_toml.string(), "", false, rc_bad, &err) == -EINVAL,
	      "invalid role -> -EINVAL");
	CHECK(err.find(bad_toml.string() + ":6:") != std::string::npos,
	      "invalid role diagnostic includes <path>:<line>:, got: " + err);
	std::printf("[PASS] test_footprint_and_router_config\n");
}

void test_device_pool_auto_metal_placement()
{
	constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
	auto make_fp = [](uint64_t w, ModelTask task, bool bidir) {
		ModelFootprint fp;
		fp.arch = bidir ? ArchKind::Bert : ArchKind::Qwen3;
		fp.task = task;
		fp.bidirectional = bidir;
		fp.n_layers = 16u;
		fp.max_model_context = 4096u;
		fp.total_weight_bytes = w;
		fp.shared_trunk_bytes = w;
		fp.per_layer_bytes.assign(16u, w / 16u);
		return fp;
	};

	std::map<std::string, ModelFootprint> fps;
	fps["/m/llm"] = make_fp(20ull * kGiB, ModelTask::Generation, false);
	fps["/m/embed"] = make_fp(1ull * kGiB, ModelTask::Embedding, true);
	fps["/m/rerank_xenc"] = make_fp(1ull * kGiB, ModelTask::CrossEncoderRerank, true);
	fps["/m/rerank_causal"] = make_fp(1ull * kGiB, ModelTask::Generation, false);
	fps["/m/embed_hip"] = make_fp(1ull * kGiB, ModelTask::Embedding, true);
	fps["/m/embed_polhip"] = make_fp(1ull * kGiB, ModelTask::Embedding, true);

	std::mutex mu;
	std::vector<std::string> stopped;
	std::atomic<pid_t> next_pid{1000};
	std::atomic<uint16_t> next_port{21000};
	std::map<pid_t, std::string> pid_to_id;

	ChildProcessOps ops{};
	ops.now_ms = []() { return int64_t(1000000); };
	ops.probe_hardware = []() { return make_test_hw(); };
	ops.inspect_model = [&](const std::string &path, KvCacheType, KvCacheType,
	                        ModelFootprint &out, std::string *) {
		auto it = fps.find(path);
		if (it == fps.end())
			return -ENOENT;
		out = it->second;
		return 0;
	};
	ops.spawn_and_wait_ready = [&](const RouterModelConfig &m, const FitPlan &,
	                               const std::string &, uint16_t &out_port, pid_t &out_pid,
	                               std::string &) {
		out_pid = next_pid.fetch_add(1);
		out_port = next_port.fetch_add(1);
		std::lock_guard<std::mutex> lk(mu);
		pid_to_id[out_pid] = m.id;
		return 0;
	};
	ops.stop_and_reap = [&](pid_t pid) {
		std::lock_guard<std::mutex> lk(mu);
		if (auto it = pid_to_id.find(pid); it != pid_to_id.end()) {
			stopped.push_back(it->second);
			pid_to_id.erase(it);
		}
	};
	ops.is_alive = [&](pid_t pid) {
		std::lock_guard<std::mutex> lk(mu);
		return pid_to_id.count(pid) > 0u;
	};
	RouterConfig cfg{};
	cfg.auto_policy = AutoPolicy::HipFirst;
	cfg.max_loaded = 8u;
	auto add_m = [&](const char *id, const char *path, RouterModelRole role, bool mode_auto,
	                 FitExecMode mode, std::optional<AutoPolicy> ap = std::nullopt) {
		RouterModelConfig m;
		m.id = id;
		m.model = path;
		m.model_path = path;
		m.role = role;
		m.mode_auto = mode_auto;
		m.mode = mode;
		m.auto_policy = ap;
		cfg.models.push_back(std::move(m));
	};
	add_m("llm", "/m/llm", RouterModelRole::Auto, true, FitExecMode::SingleMetal);
	add_m("embed", "/m/embed", RouterModelRole::Auto, true, FitExecMode::SingleMetal);
	add_m("rerank-xenc", "/m/rerank_xenc", RouterModelRole::Auto, true,
	      FitExecMode::SingleMetal);
	add_m("rerank-causal", "/m/rerank_causal", RouterModelRole::Rerank, true,
	      FitExecMode::SingleMetal);
	add_m("embed-hip", "/m/embed_hip", RouterModelRole::Auto, false, FitExecMode::SingleHip);
	add_m("embed-polhip", "/m/embed_polhip", RouterModelRole::Auto, true,
	      FitExecMode::SingleMetal, AutoPolicy::HipFirst);

	DevicePoolManager pool(ops);
	std::string err;
	CHECK(pool.init(cfg, &err) == 0, "pool.init: " + err);

	/* 1. Resident 20 GiB LLM lands on HIP under global hip-first */
	AcquireResult r_llm = pool.acquire("llm", 5000u);
	CHECK(r_llm.ok(), "acquire llm: " + r_llm.message);
	CHECK(r_llm.plan.chosen_mode == FitExecMode::SingleHip, "LLM placed on SingleHip");
	r_llm.lease.release();

	/* 2. Auto-detected Embedding & CrossEncoderRerank land on Metal WITHOUT evicting LLM */
	AcquireResult r_emb = pool.acquire("embed", 5000u);
	CHECK(r_emb.ok(), "acquire embed: " + r_emb.message);
	CHECK(r_emb.plan.chosen_mode == FitExecMode::SingleMetal,
	      "auto Embedding placed on SingleMetal");
	r_emb.lease.release();

	AcquireResult r_xenc = pool.acquire("rerank-xenc", 5000u);
	CHECK(r_xenc.ok(), "acquire rerank-xenc: " + r_xenc.message);
	CHECK(r_xenc.plan.chosen_mode == FitExecMode::SingleMetal,
	      "auto CrossEncoderRerank placed on SingleMetal");
	r_xenc.lease.release();

	/* 3. Causal model tagged role="rerank" lands on Metal */
	AcquireResult r_cr = pool.acquire("rerank-causal", 5000u);
	CHECK(r_cr.ok(), "acquire rerank-causal: " + r_cr.message);
	CHECK(r_cr.plan.chosen_mode == FitExecMode::SingleMetal,
	      "role=rerank causal model placed on SingleMetal");
	r_cr.lease.release();

	{
		std::lock_guard<std::mutex> lk(mu);
		CHECK(stopped.empty(), "20 GiB resident HIP LLM was NOT evicted");
	}

	/* 4. Explicit mode="single-hip" and explicit auto_policy="hip-first" override auto-Metal */
	AcquireResult r_eh = pool.acquire("embed-hip", 5000u);
	CHECK(r_eh.ok(), "acquire embed-hip: " + r_eh.message);
	CHECK(r_eh.plan.chosen_mode == FitExecMode::SingleHip,
	      "explicit mode=single-hip overrides auto-Metal");
	r_eh.lease.release();

	AcquireResult r_ep = pool.acquire("embed-polhip", 5000u);
	CHECK(r_ep.ok(), "acquire embed-polhip: " + r_ep.message);
	CHECK(r_ep.plan.chosen_mode == FitExecMode::SingleHip,
	      "explicit auto_policy=hip-first overrides auto-Metal");
	r_ep.lease.release();

	pool.shutdown_all();

	/* 5. Global auto_policy = "metal-only" is preserved even when HIP is available and Metal is full */
	{
		RouterConfig mo_cfg{};
		mo_cfg.auto_policy = AutoPolicy::MetalOnly;
		mo_cfg.max_loaded = 4u;
		RouterModelConfig em;
		em.id = "big-embed";
		em.model = "/m/big_embed";
		em.model_path = "/m/big_embed";
		em.role = RouterModelRole::Embed;
		em.mode_auto = true;
		mo_cfg.models.push_back(em);
		/* Make Metal too small (10 GiB) while HIP has 23.5 GiB available */
		fps["/m/big_embed"] = make_fp(15ull * kGiB, ModelTask::Embedding, true);
		ChildProcessOps mo_ops = ops;
		mo_ops.probe_hardware = []() {
			HardwareProfile hw = make_test_hw();
			hw.metal_working_set_bytes =
				10ull * kGiB; /* 9 GiB budget < 15 GiB, while HIP has 23.5 GiB */
			return hw;
		};
		DevicePoolManager mo_pool(mo_ops);
		CHECK(mo_pool.init(mo_cfg, &err) == 0, "metal-only pool.init: " + err);
		AcquireResult r_mo = mo_pool.acquire("big-embed", 5000u);
		CHECK(!r_mo.ok() && r_mo.error == AcquireError::ModelTooLarge,
		      "metal-only router must NOT fall back to HIP for embed model");
		mo_pool.shutdown_all();
	}
	std::printf("[PASS] test_device_pool_auto_metal_placement\n");
}

void test_router_proxy_rerank()
{
	/* Start a lightweight in-process loopback fake child that echoes /v1/rerank and /rerank. */
	int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
	CHECK(listen_fd >= 0, "fake child socket");
	int one = 1;
	(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = 0;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	CHECK(::bind(listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0,
	      "fake child bind");
	CHECK(::listen(listen_fd, 8) == 0, "fake child listen");
	socklen_t alen = sizeof(addr);
	CHECK(::getsockname(listen_fd, reinterpret_cast<sockaddr *>(&addr), &alen) == 0,
	      "fake child getsockname");
	const uint16_t child_port = ntohs(addr.sin_port);

	std::atomic<bool> child_stop{false};
	std::mutex seen_mu;
	std::vector<std::string> seen_paths;
	std::thread child_thr([&]() {
		while (!child_stop.load(std::memory_order_acquire)) {
			pollfd pfd{listen_fd, POLLIN, 0};
			if (::poll(&pfd, 1, 20) <= 0)
				continue;
			int cfd = ::accept(listen_fd, nullptr, nullptr);
			if (cfd < 0)
				continue;
			std::string req;
			char buf[4096];
			size_t content_len = 0u;
			size_t hdr_end = std::string::npos;
			for (;;) {
				ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				req.append(buf, static_cast<size_t>(n));
				if (hdr_end == std::string::npos) {
					hdr_end = req.find("\r\n\r\n");
					if (hdr_end != std::string::npos) {
						const size_t cl = req.find("Content-Length:");
						if (cl != std::string::npos && cl < hdr_end)
							content_len = static_cast<size_t>(
								std::strtoull(req.c_str() + cl + 15,
							                      nullptr, 10));
					}
				}
				if (hdr_end != std::string::npos &&
				    req.size() >= hdr_end + 4u + content_len)
					break;
			}
			const size_t sp1 = req.find(' ');
			const size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1u)
			                                              : std::string::npos;
			const std::string path =
				(sp1 != std::string::npos && sp2 != std::string::npos)
					? req.substr(sp1 + 1u, sp2 - sp1 - 1u)
					: "";
			{
				std::lock_guard<std::mutex> lk(seen_mu);
				seen_paths.push_back(path);
			}
			const std::string resp_body =
				R"({"model":"reranker","results":[{"index":0,"relevance_score":0.95}],"usage":{"prompt_tokens":12,"total_tokens":12}})";
			const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: "
			                         "application/json\r\nContent-Length: " +
			                         std::to_string(resp_body.size()) +
			                         "\r\nConnection: close\r\n\r\n" + resp_body;
			(void)::send(cfd, resp.data(), resp.size(), 0);
			::close(cfd);
		}
	});

	constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
	ChildProcessOps ops{};
	ops.now_ms = []() { return int64_t(1000000); };
	ops.probe_hardware = []() { return make_test_hw(); };
	ops.inspect_model = [&](const std::string &, KvCacheType, KvCacheType, ModelFootprint &out,
	                        std::string *) {
		out.arch = ArchKind::Bert;
		out.task = ModelTask::CrossEncoderRerank;
		out.bidirectional = true;
		out.n_layers = 4u;
		out.max_model_context = 512u;
		out.total_weight_bytes = kGiB;
		out.shared_trunk_bytes = kGiB;
		out.per_layer_bytes.assign(4u, kGiB / 4u);
		return 0;
	};
	std::atomic<bool> alive{false};
	ops.spawn_and_wait_ready = [&](const RouterModelConfig &, const FitPlan &,
	                               const std::string &, uint16_t &out_port, pid_t &out_pid,
	                               std::string &) {
		out_pid = 4242;
		out_port = child_port;
		alive.store(true);
		return 0;
	};
	ops.stop_and_reap = [&](pid_t) { alive.store(false); };
	ops.is_alive = [&](pid_t) { return alive.load(); };
	RouterConfig rcfg{};
	rcfg.host = "127.0.0.1";
	rcfg.port = 0u;
	rcfg.auto_policy = AutoPolicy::HipFirst;
	RouterModelConfig m;
	m.id = "reranker";
	m.aliases = {"rr"};
	m.model = "/m/rr";
	m.model_path = "/m/rr";
	m.mode_auto = true;
	rcfg.models.push_back(m);

	RouterServerOptions ropts{};
	ropts.config = rcfg;
	ropts.enable_daemon_telemetry = false;
	CinderRouterServer router(InstallPaths{}, ropts, ops);
	std::string err;
	CHECK(router.start(&err) == 0, "router.start: " + err);
	const uint16_t rport = router.bound_port();

	/* Proxy POST /v1/rerank via alias "rr" */
	HttpReply r1 =
		http_request(rport, "POST", "/v1/rerank",
	                     R"({"model":"rr","query":"paris","documents":["paris france"]})");
	CHECK(r1.status == 200, "router POST /v1/rerank 200: " + r1.body);
	JsonValue j1;
	CHECK(json_parse(r1.body, j1, &err) == 0, "parse router /v1/rerank response");
	CHECK(j1["results"].as_array()[0]["relevance_score"].as_double() > 0.9,
	      "proxied relevance_score");
	HttpReply r2 = http_request(
		rport, "POST", "/rerank",
		R"({"model":"reranker","query":"paris","documents":["paris france"]})");
	CHECK(r2.status == 200, "router POST /rerank 200: " + r2.body);

	router.stop();
	child_stop.store(true, std::memory_order_release);
	child_thr.join();
	::close(listen_fd);

	{
		std::lock_guard<std::mutex> lk(seen_mu);
		CHECK(seen_paths.size() == 2u && seen_paths[0] == "/v1/rerank" &&
		              seen_paths[1] == "/rerank",
		      "router forwarded both /v1/rerank and /rerank to child");
	}
	std::printf("[PASS] test_router_proxy_rerank\n");
}

} /* namespace */

int main()
{
	ScopedTempDir td("ws3c");
	if (td.path.empty()) {
		std::fprintf(stderr, "[FAIL] failed to create temp dir\n");
		return 1;
	}

	test_engine_embedding_and_heads(td.path);
	test_engine_cross_encoder_rerankers(td.path);
	test_engine_causal_reranker_prefix_reuse(td.path);
	test_server_rerank_and_guards(td.path);
	test_footprint_and_router_config(td.path);
	test_device_pool_auto_metal_placement();
	test_router_proxy_rerank();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_rerank: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_rerank: ALL TESTS PASSED\n");
	return 0;
}
