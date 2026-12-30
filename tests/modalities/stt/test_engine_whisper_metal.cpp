/*
 * Cinder: tests/test_engine_whisper_metal.cpp
 *
 * MetalWhisperBackend vs CpuWhisperBackend parity and validation suite
 * (run through `macrdna gpu run --device metal`):
 *   - Synthetic multi-layer Whisper checkpoints via open_model_store():
 *     1) 80-mel / untied proj_out (with >8 encoder layers exercising CB chunking)
 *     2) 128-mel / tied embeddings (with sinusoidal enc_pos_emb & MLX layout)
 *   - Encoder hidden states parity (max_abs < 5e-3)
 *   - Multi-token prefill (>= 8 tokens -> GEMM) + single-token multi-step decode
 *     (GEMV) logits parity (max_abs < 5e-3) and exact greedy argmax match
 *   - reset_decoder_kv() preserves cross-attention K/V and yields deterministic replay
 *   - Invalid input and bounds checks (-EINVAL)
 */
#include "core/audio_config.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "modalities/stt/whisper/whisper_backend.h"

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
#include <utility>
#include <vector>

using namespace cinder;

static int g_failures = 0;
static bool g_skip_metal = false;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECKF(cond, ...)                                                                          \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);       \
			std::fprintf(stderr, __VA_ARGS__);                                         \
			std::fprintf(stderr, "\n");                                                \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_whisper_mtl_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *res = mkdtemp(buf.data());
		if (res)
			path = res;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

void write_text_file(const std::filesystem::path &p, const std::string &content)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

struct SafetensorsEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_safetensors_file(const std::filesystem::path &p,
                            const std::vector<SafetensorsEntry> &entries)
{
	JsonValue header = JsonValue::make_object();
	uint64_t offset = 0u;
	for (const auto &e : entries) {
		JsonValue info = JsonValue::make_object();
		info["dtype"] = e.dtype;
		JsonValue shape = JsonValue::make_array();
		for (uint64_t d : e.shape)
			shape.push_back(JsonValue(static_cast<int64_t>(d)));
		info["shape"] = std::move(shape);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(offset)));
		offset += e.bytes.size();
		offs.push_back(JsonValue(static_cast<int64_t>(offset)));
		info["data_offsets"] = std::move(offs);
		header[e.name] = std::move(info);
	}
	const std::string hdr_str = json_stringify(header);
	const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const auto &e : entries) {
		if (!e.bytes.empty()) {
			f.write(reinterpret_cast<const char *>(e.bytes.data()),
			        static_cast<std::streamsize>(e.bytes.size()));
		}
	}
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(float));
	if (!v.empty())
		std::memcpy(out.data(), v.data(), out.size());
	return out;
}

uint16_t float_to_f16(float x)
{
	uint32_t u = 0u;
	std::memcpy(&u, &x, sizeof(u));
	const uint32_t sign = (u >> 16u) & 0x8000u;
	int32_t exp = static_cast<int32_t>((u >> 23u) & 0xffu) - 127 + 15;
	uint32_t mant = u & 0x7fffffu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7c00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

std::vector<uint8_t> f16_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
	for (size_t i = 0u; i < v.size(); ++i) {
		const uint16_t h = float_to_f16(v[i]);
		std::memcpy(out.data() + i * 2u, &h, 2u);
	}
	return out;
}

void add_mlx_q4_linear(std::vector<SafetensorsEntry> &entries, const std::string &prefix,
                       uint32_t rows, uint32_t cols, const std::vector<float> &mat)
{
	constexpr uint32_t kGs = 32u;
	const uint32_t n_words = cols / 8u;
	const uint32_t n_groups = cols / kGs;
	std::vector<uint32_t> qwords(static_cast<size_t>(rows) * n_words, 0u);
	std::vector<float> scales(static_cast<size_t>(rows) * n_groups, 1.0f);
	std::vector<float> biases(static_cast<size_t>(rows) * n_groups, 0.0f);

	for (uint32_t r = 0u; r < rows; ++r) {
		for (uint32_t g = 0u; g < n_groups; ++g) {
			const float *src = mat.data() + static_cast<size_t>(r) * cols + g * kGs;
			float mn = src[0];
			float mx = src[0];
			for (uint32_t i = 1u; i < kGs; ++i) {
				mn = std::min(mn, src[i]);
				mx = std::max(mx, src[i]);
			}
			float sc = (mx - mn) / 15.0f;
			if (sc < 1e-6f)
				sc = 1e-4f;
			scales[static_cast<size_t>(r) * n_groups + g] = sc;
			biases[static_cast<size_t>(r) * n_groups + g] = mn;
			for (uint32_t i = 0u; i < kGs; ++i) {
				const int q = std::clamp(
					static_cast<int>(std::lround((src[i] - mn) / sc)), 0, 15);
				const uint32_t col = g * kGs + i;
				qwords[static_cast<size_t>(r) * n_words + (col / 8u)] |=
					(static_cast<uint32_t>(q) << ((col % 8u) * 4u));
			}
		}
	}

	std::vector<uint8_t> wb(qwords.size() * sizeof(uint32_t));
	std::memcpy(wb.data(), qwords.data(), wb.size());
	entries.push_back(
		SafetensorsEntry{prefix + ".weight", "U32", {rows, n_words}, std::move(wb)});
	entries.push_back(
		SafetensorsEntry{prefix + ".scales", "F16", {rows, n_groups}, f16_bytes(scales)});
	entries.push_back(
		SafetensorsEntry{prefix + ".biases", "F16", {rows, n_groups}, f16_bytes(biases)});
}

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> v(n, 0.0f);
	uint32_t x = seed * 2654435761u + 17u;
	for (size_t i = 0u; i < n; ++i) {
		x ^= x << 13u;
		x ^= x >> 17u;
		x ^= x << 5u;
		const float u = static_cast<float>(x & 0xffffu) / 32768.0f - 1.0f;
		v[i] = u * scale;
	}
	return v;
}

void write_whisper_vocab_files(const std::filesystem::path &dir, uint32_t vocab_size,
                               bool use_tokenizer_config_decoder)
{
	JsonValue vocab = JsonValue::make_object();
	for (uint32_t i = 0u; i < 40u; ++i)
		vocab["tok_" + std::to_string(i)] = static_cast<int64_t>(i);
	write_text_file(dir / "vocab.json", json_stringify(vocab));
	write_text_file(dir / "merges.txt", "#version: 0.2\n");

	std::vector<std::pair<std::string, int32_t>> specials = {
		{"<|endoftext|>", 40},  {"<|startoftranscript|>", 41}, {"<|en|>", 42},
		{"<|transcribe|>", 43}, {"<|notimestamps|>", 44},
	};
	for (uint32_t id = 45u; id < vocab_size; ++id)
		specials.push_back({"<|sp_" + std::to_string(id) + "|>", static_cast<int32_t>(id)});

	if (!use_tokenizer_config_decoder) {
		JsonValue added = JsonValue::make_object();
		for (const auto &kv : specials)
			added[kv.first] = static_cast<int64_t>(kv.second);
		write_text_file(dir / "added_tokens.json", json_stringify(added));
	} else {
		JsonValue tc = JsonValue::make_object();
		JsonValue dec = JsonValue::make_object();
		for (const auto &kv : specials) {
			JsonValue entry = JsonValue::make_object();
			entry["content"] = kv.first;
			entry["special"] = true;
			dec[std::to_string(kv.second)] = std::move(entry);
		}
		tc["added_tokens_decoder"] = std::move(dec);
		write_text_file(dir / "tokenizer_config.json", json_stringify(tc));
	}
}

void write_synthetic_whisper(const std::filesystem::path &dir, bool mlx_layout, bool tied,
                             uint32_t n_mels, uint32_t d_model, uint32_t ffn_dim, uint32_t n_heads,
                             uint32_t enc_layers, uint32_t dec_layers, uint32_t max_src_pos,
                             uint32_t max_tgt_pos, uint32_t vocab_size)
{
	write_whisper_vocab_files(dir, vocab_size, mlx_layout);

	if (!mlx_layout) {
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "whisper";
		cfg["num_mel_bins"] = static_cast<int64_t>(n_mels);
		cfg["d_model"] = static_cast<int64_t>(d_model);
		cfg["encoder_layers"] = static_cast<int64_t>(enc_layers);
		cfg["decoder_layers"] = static_cast<int64_t>(dec_layers);
		cfg["encoder_attention_heads"] = static_cast<int64_t>(n_heads);
		cfg["decoder_attention_heads"] = static_cast<int64_t>(n_heads);
		cfg["encoder_ffn_dim"] = static_cast<int64_t>(ffn_dim);
		cfg["decoder_ffn_dim"] = static_cast<int64_t>(ffn_dim);
		cfg["vocab_size"] = static_cast<int64_t>(vocab_size);
		cfg["max_source_positions"] = static_cast<int64_t>(max_src_pos);
		cfg["max_target_positions"] = static_cast<int64_t>(max_tgt_pos);
		cfg["tie_word_embeddings"] = tied;
		write_text_file(dir / "config.json", json_stringify(cfg));
	} else {
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "whisper";
		cfg["n_mels"] = static_cast<int64_t>(n_mels);
		cfg["n_audio_state"] = static_cast<int64_t>(d_model);
		cfg["n_audio_layer"] = static_cast<int64_t>(enc_layers);
		cfg["n_audio_head"] = static_cast<int64_t>(n_heads);
		cfg["n_text_state"] = static_cast<int64_t>(d_model);
		cfg["n_text_layer"] = static_cast<int64_t>(dec_layers);
		cfg["n_text_head"] = static_cast<int64_t>(n_heads);
		cfg["n_vocab"] = static_cast<int64_t>(vocab_size);
		cfg["n_audio_ctx"] = static_cast<int64_t>(max_src_pos);
		cfg["n_text_ctx"] = static_cast<int64_t>(max_tgt_pos);
		cfg["tie_word_embeddings"] = tied;
		JsonValue q = JsonValue::make_object();
		q["bits"] = static_cast<int64_t>(4);
		q["group_size"] = static_cast<int64_t>(32);
		cfg["quantization"] = std::move(q);
		write_text_file(dir / "config.json", json_stringify(cfg));
	}

	JsonValue prep = JsonValue::make_object();
	prep["feature_size"] = static_cast<int64_t>(n_mels);
	prep["n_fft"] = static_cast<int64_t>(400);
	prep["hop_length"] = static_cast<int64_t>(160);
	prep["chunk_length"] = static_cast<int64_t>(30);
	prep["sampling_rate"] = static_cast<int64_t>(16000);
	write_text_file(dir / "preprocessor_config.json", json_stringify(prep));

	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 100u;

	auto add_f32_t = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                     const std::vector<float> &vals) {
		entries.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
	};
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                   bool add_bias) {
		const auto w = det_vec(static_cast<size_t>(out_d) * in_d, seed++);
		if (mlx_layout && (in_d % 32u == 0u))
			add_mlx_q4_linear(entries, prefix, out_d, in_d, w);
		else
			add_f32_t(prefix + ".weight", {out_d, in_d}, w);
		if (add_bias)
			add_f32_t(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};

	if (!mlx_layout) {
		add_f32_t("model.encoder.conv1.weight", {d_model, n_mels, 3u},
		          det_vec(static_cast<size_t>(d_model) * n_mels * 3u, seed++));
		add_f32_t("model.encoder.conv1.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
		add_f32_t("model.encoder.conv2.weight", {d_model, d_model, 3u},
		          det_vec(static_cast<size_t>(d_model) * d_model * 3u, seed++));
		add_f32_t("model.encoder.conv2.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
		add_f32_t("model.encoder.embed_positions.weight", {max_src_pos, d_model},
		          det_vec(static_cast<size_t>(max_src_pos) * d_model, seed++));
		for (uint32_t l = 0u; l < enc_layers; ++l) {
			const std::string p = "model.encoder.layers." + std::to_string(l);
			add_f32_t(p + ".self_attn_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".self_attn_layer_norm.bias", {d_model},
			          det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".self_attn.q_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.k_proj", d_model, d_model, false);
			add_lin(p + ".self_attn.v_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.out_proj", d_model, d_model, true);
			add_f32_t(p + ".final_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".final_layer_norm.bias", {d_model},
			          det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".fc1", ffn_dim, d_model, true);
			add_lin(p + ".fc2", d_model, ffn_dim, true);
		}
		add_f32_t("model.encoder.layer_norm.weight", {d_model},
		          std::vector<float>(d_model, 1.0f));
		add_f32_t("model.encoder.layer_norm.bias", {d_model},
		          det_vec(d_model, seed++, 0.01f));

		add_f32_t("model.decoder.embed_tokens.weight", {vocab_size, d_model},
		          det_vec(static_cast<size_t>(vocab_size) * d_model, seed++, 0.2f));
		add_f32_t("model.decoder.embed_positions.weight", {max_tgt_pos, d_model},
		          det_vec(static_cast<size_t>(max_tgt_pos) * d_model, seed++));
		for (uint32_t l = 0u; l < dec_layers; ++l) {
			const std::string p = "model.decoder.layers." + std::to_string(l);
			add_f32_t(p + ".self_attn_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".self_attn_layer_norm.bias", {d_model},
			          det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".self_attn.q_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.k_proj", d_model, d_model, false);
			add_lin(p + ".self_attn.v_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.out_proj", d_model, d_model, true);
			add_f32_t(p + ".encoder_attn_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".encoder_attn_layer_norm.bias", {d_model},
			          det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".encoder_attn.q_proj", d_model, d_model, true);
			add_lin(p + ".encoder_attn.k_proj", d_model, d_model, false);
			add_lin(p + ".encoder_attn.v_proj", d_model, d_model, true);
			add_lin(p + ".encoder_attn.out_proj", d_model, d_model, true);
			add_f32_t(p + ".final_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".final_layer_norm.bias", {d_model},
			          det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".fc1", ffn_dim, d_model, true);
			add_lin(p + ".fc2", d_model, ffn_dim, true);
		}
		add_f32_t("model.decoder.layer_norm.weight", {d_model},
		          std::vector<float>(d_model, 1.0f));
		add_f32_t("model.decoder.layer_norm.bias", {d_model},
		          det_vec(d_model, seed++, 0.01f));
		if (!tied) {
			add_f32_t("proj_out.weight", {vocab_size, d_model},
			          det_vec(static_cast<size_t>(vocab_size) * d_model, seed++, 0.2f));
		}
	} else {
		add_f32_t("encoder.conv1.weight", {d_model, 3u, n_mels},
		          det_vec(static_cast<size_t>(d_model) * 3u * n_mels, seed++));
		add_f32_t("encoder.conv1.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
		add_f32_t("encoder.conv2.weight", {d_model, 3u, d_model},
		          det_vec(static_cast<size_t>(d_model) * 3u * d_model, seed++));
		add_f32_t("encoder.conv2.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
		for (uint32_t l = 0u; l < enc_layers; ++l) {
			const std::string p = "encoder.blocks." + std::to_string(l);
			add_f32_t(p + ".attn_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".attn_ln.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".attn.query", d_model, d_model, true);
			add_lin(p + ".attn.key", d_model, d_model, false);
			add_lin(p + ".attn.value", d_model, d_model, true);
			add_lin(p + ".attn.out", d_model, d_model, true);
			add_f32_t(p + ".mlp_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".mlp_ln.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".mlp1", ffn_dim, d_model, true);
			add_lin(p + ".mlp2", d_model, ffn_dim, true);
		}
		add_f32_t("encoder.ln_post.weight", {d_model}, std::vector<float>(d_model, 1.0f));
		add_f32_t("encoder.ln_post.bias", {d_model}, det_vec(d_model, seed++, 0.01f));

		add_lin("decoder.token_embedding", vocab_size, d_model, false);
		add_f32_t("decoder.positional_embedding", {max_tgt_pos, d_model},
		          det_vec(static_cast<size_t>(max_tgt_pos) * d_model, seed++));
		for (uint32_t l = 0u; l < dec_layers; ++l) {
			const std::string p = "decoder.blocks." + std::to_string(l);
			add_f32_t(p + ".attn_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".attn_ln.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".attn.query", d_model, d_model, true);
			add_lin(p + ".attn.key", d_model, d_model, false);
			add_lin(p + ".attn.value", d_model, d_model, true);
			add_lin(p + ".attn.out", d_model, d_model, true);
			add_f32_t(p + ".cross_attn_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".cross_attn_ln.bias", {d_model},
			          det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".cross_attn.query", d_model, d_model, true);
			add_lin(p + ".cross_attn.key", d_model, d_model, false);
			add_lin(p + ".cross_attn.value", d_model, d_model, true);
			add_lin(p + ".cross_attn.out", d_model, d_model, true);
			add_f32_t(p + ".mlp_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".mlp_ln.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
			add_lin(p + ".mlp1", ffn_dim, d_model, true);
			add_lin(p + ".mlp2", d_model, ffn_dim, true);
		}
		add_f32_t("decoder.ln.weight", {d_model}, std::vector<float>(d_model, 1.0f));
		add_f32_t("decoder.ln.bias", {d_model}, det_vec(d_model, seed++, 0.01f));
	}

	write_safetensors_file(dir / "model.safetensors", entries);
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return INFINITY;
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); ++i) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return INFINITY;
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	}
	return m;
}

int32_t argmax(const std::vector<float> &v)
{
	return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

void run_parity_suite(const std::string &label, bool mlx_layout, bool tied, uint32_t n_mels,
                      uint32_t d_model, uint32_t ffn_dim, uint32_t n_heads, uint32_t enc_layers,
                      uint32_t dec_layers, uint32_t max_src_pos, uint32_t vocab_size,
                      uint32_t n_mel_frames, uint32_t second_n_mel_frames = 0u)
{
	TempDir td(label.c_str());
	constexpr uint32_t kMaxTgtPos = 48u;
	write_synthetic_whisper(td.path, mlx_layout, tied, n_mels, d_model, ffn_dim, n_heads,
	                        enc_layers, dec_layers, max_src_pos, kMaxTgtPos, vocab_size);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECKF(open_model_store(td.path.string(), store, &err) == 0, "%s: open_model_store: %s",
	       label.c_str(), err.c_str());
	if (!store)
		return;

	ModelConfig mc{};
	CHECKF(store->parse_model_config(mc, &err) == 0, "%s: parse_model_config: %s",
	       label.c_str(), err.c_str());
	CHECK(mc.arch == ArchKind::Whisper);
	CHECK(mc.whisper.num_mel_bins == n_mels);
	CHECK(mc.whisper.tied_embeddings == tied);

	auto cpu = create_cpu_whisper_backend();
	CHECK(cpu != nullptr);
	CHECKF(cpu->init(*store, mc.whisper, &err) == 0, "%s: cpu init: %s", label.c_str(),
	       err.c_str());

	const std::vector<float> mel =
		det_vec(static_cast<size_t>(n_mels) * n_mel_frames, 777u, 0.5f);
	CHECKF(cpu->encode_mel(mel.data(), n_mels, n_mel_frames, &err) == 0, "%s: cpu encode: %s",
	       label.c_str(), err.c_str());

	std::vector<float> cpu_enc;
	CHECK(cpu->debug_copy_encoder_hidden(cpu_enc, &err) == 0);
	CHECK(!cpu_enc.empty());

	/* Multi-token prefill (10 tokens >= 8 -> GEMM) + 3 decode steps (1 token -> GEMV) */
	const std::vector<int32_t> prefill = {41, 42, 43, 44, 5, 12, 19, 25, 31, 7};
	const std::vector<int32_t> steps = {14, 22, 9};

	std::vector<float> cpu_prefill_logits;
	CHECK(cpu->decode_tokens(prefill.data(), static_cast<uint32_t>(prefill.size()), 0u,
	                         cpu_prefill_logits, &err) == 0);
	std::vector<std::vector<float>> cpu_step_logits(steps.size());
	for (size_t s = 0u; s < steps.size(); ++s) {
		const uint32_t pos = static_cast<uint32_t>(prefill.size() + s);
		CHECK(cpu->decode_tokens(&steps[s], 1u, pos, cpu_step_logits[s], &err) == 0);
	}

	if (g_skip_metal)
		return;

	auto mtl = create_metal_whisper_backend();
	CHECKF(mtl != nullptr, "%s: create_metal_whisper_backend returned null", label.c_str());
	if (!mtl)
		return;
	CHECK(std::string(mtl->name()) == "metal");
	CHECKF(mtl->init(*store, mc.whisper, &err) == 0, "%s: metal init: %s", label.c_str(),
	       err.c_str());

	/* Invalid state & bounds checks */
	{
		std::vector<float> dummy_out;
		CHECK(mtl->debug_copy_encoder_hidden(dummy_out, &err) == -EINVAL);
		CHECK(mtl->decode_tokens(prefill.data(), 1u, 0u, dummy_out, &err) == -EINVAL);
		CHECK(mtl->encode_mel(nullptr, n_mels, n_mel_frames, &err) == -EINVAL);
		CHECK(mtl->encode_mel(mel.data(), n_mels + 1u, n_mel_frames, &err) == -EINVAL);
		CHECK(mtl->encode_mel(mel.data(), n_mels, 0u, &err) == -EINVAL);
		CHECK(mtl->encode_mel(mel.data(), n_mels, max_src_pos * 2u + 2u, &err) == -EINVAL);
	}

	CHECKF(mtl->encode_mel(mel.data(), n_mels, n_mel_frames, &err) == 0, "%s: metal encode: %s",
	       label.c_str(), err.c_str());

	std::vector<float> mtl_enc;
	CHECK(mtl->debug_copy_encoder_hidden(mtl_enc, &err) == 0);
	const double enc_diff = max_abs_diff(mtl_enc, cpu_enc);
	CHECKF(enc_diff < 5e-3, "%s: encoder hidden max_abs=%.3e (>= 5e-3)", label.c_str(),
	       enc_diff);

	/* Invalid decoder args after encode_mel */
	{
		std::vector<float> dummy_out;
		const int32_t neg_tok = -1;
		const int32_t oob_tok = static_cast<int32_t>(vocab_size);
		CHECK(mtl->decode_tokens(nullptr, 1u, 0u, dummy_out, &err) == -EINVAL);
		CHECK(mtl->decode_tokens(prefill.data(), 0u, 0u, dummy_out, &err) == -EINVAL);
		CHECK(mtl->decode_tokens(prefill.data(), 1u, kMaxTgtPos, dummy_out, &err) ==
		      -EINVAL);
		CHECK(mtl->decode_tokens(&neg_tok, 1u, 0u, dummy_out, &err) == -EINVAL);
		CHECK(mtl->decode_tokens(&oob_tok, 1u, 0u, dummy_out, &err) == -EINVAL);
	}

	std::vector<float> mtl_prefill_logits;
	CHECKF(mtl->decode_tokens(prefill.data(), static_cast<uint32_t>(prefill.size()), 0u,
	                          mtl_prefill_logits, &err) == 0,
	       "%s: metal prefill: %s", label.c_str(), err.c_str());
	const double prefill_diff = max_abs_diff(mtl_prefill_logits, cpu_prefill_logits);
	CHECKF(prefill_diff < 5e-3, "%s: prefill logits max_abs=%.3e (>= 5e-3)", label.c_str(),
	       prefill_diff);
	CHECKF(argmax(mtl_prefill_logits) == argmax(cpu_prefill_logits),
	       "%s: prefill argmax mismatch (%d vs %d)", label.c_str(), argmax(mtl_prefill_logits),
	       argmax(cpu_prefill_logits));

	std::vector<std::vector<float>> mtl_step_logits(steps.size());
	for (size_t s = 0u; s < steps.size(); ++s) {
		const uint32_t pos = static_cast<uint32_t>(prefill.size() + s);
		CHECKF(mtl->decode_tokens(&steps[s], 1u, pos, mtl_step_logits[s], &err) == 0,
		       "%s: metal step %zu: %s", label.c_str(), s, err.c_str());
		const double step_diff = max_abs_diff(mtl_step_logits[s], cpu_step_logits[s]);
		CHECKF(step_diff < 5e-3, "%s: step %zu logits max_abs=%.3e (>= 5e-3)",
		       label.c_str(), s, step_diff);
		CHECKF(argmax(mtl_step_logits[s]) == argmax(cpu_step_logits[s]),
		       "%s: step %zu argmax mismatch (%d vs %d)", label.c_str(), s,
		       argmax(mtl_step_logits[s]), argmax(cpu_step_logits[s]));
	}

	/* reset_decoder_kv() keeps cross-attention K/V intact and replays deterministically */
	mtl->reset_decoder_kv();
	std::vector<float> replay_prefill;
	CHECK(mtl->decode_tokens(prefill.data(), static_cast<uint32_t>(prefill.size()), 0u,
	                         replay_prefill, &err) == 0);
	CHECKF(max_abs_diff(replay_prefill, mtl_prefill_logits) < 1e-6,
	       "%s: reset_decoder_kv replay prefill diverged", label.c_str());
	for (size_t s = 0u; s < steps.size(); ++s) {
		const uint32_t pos = static_cast<uint32_t>(prefill.size() + s);
		std::vector<float> replay_step;
		CHECK(mtl->decode_tokens(&steps[s], 1u, pos, replay_step, &err) == 0);
		CHECKF(max_abs_diff(replay_step, mtl_step_logits[s]) < 1e-6,
		       "%s: reset_decoder_kv replay step %zu diverged", label.c_str(), s);
	}

	/* Optional second encode_mel on the same backend instance (scratch realloc + cross-K/V overwrite) */
	if (second_n_mel_frames > 0u) {
		const std::vector<float> mel2 =
			det_vec(static_cast<size_t>(n_mels) * second_n_mel_frames, 888u, 0.5f);
		CHECKF(cpu->encode_mel(mel2.data(), n_mels, second_n_mel_frames, &err) == 0,
		       "%s: cpu encode2: %s", label.c_str(), err.c_str());
		std::vector<float> cpu_enc2;
		CHECK(cpu->debug_copy_encoder_hidden(cpu_enc2, &err) == 0);

		std::vector<float> cpu_prefill2;
		CHECK(cpu->decode_tokens(prefill.data(), static_cast<uint32_t>(prefill.size()), 0u,
		                         cpu_prefill2, &err) == 0);
		std::vector<std::vector<float>> cpu_steps2(steps.size());
		for (size_t s = 0u; s < steps.size(); ++s) {
			const uint32_t pos = static_cast<uint32_t>(prefill.size() + s);
			CHECK(cpu->decode_tokens(&steps[s], 1u, pos, cpu_steps2[s], &err) == 0);
		}

		CHECKF(mtl->encode_mel(mel2.data(), n_mels, second_n_mel_frames, &err) == 0,
		       "%s: metal encode2: %s", label.c_str(), err.c_str());
		std::vector<float> mtl_enc2;
		CHECK(mtl->debug_copy_encoder_hidden(mtl_enc2, &err) == 0);
		const double enc2_diff = max_abs_diff(mtl_enc2, cpu_enc2);
		CHECKF(enc2_diff < 5e-3, "%s: encode2 hidden max_abs=%.3e (>= 5e-3)", label.c_str(),
		       enc2_diff);

		std::vector<float> mtl_prefill2;
		CHECKF(mtl->decode_tokens(prefill.data(), static_cast<uint32_t>(prefill.size()), 0u,
		                          mtl_prefill2, &err) == 0,
		       "%s: metal prefill2: %s", label.c_str(), err.c_str());
		const double prefill2_diff = max_abs_diff(mtl_prefill2, cpu_prefill2);
		CHECKF(prefill2_diff < 5e-3, "%s: prefill2 logits max_abs=%.3e (>= 5e-3)",
		       label.c_str(), prefill2_diff);
		CHECKF(argmax(mtl_prefill2) == argmax(cpu_prefill2),
		       "%s: prefill2 argmax mismatch (%d vs %d)", label.c_str(),
		       argmax(mtl_prefill2), argmax(cpu_prefill2));

		for (size_t s = 0u; s < steps.size(); ++s) {
			const uint32_t pos = static_cast<uint32_t>(prefill.size() + s);
			std::vector<float> mtl_step2;
			CHECKF(mtl->decode_tokens(&steps[s], 1u, pos, mtl_step2, &err) == 0,
			       "%s: metal step2 %zu: %s", label.c_str(), s, err.c_str());
			const double step2_diff = max_abs_diff(mtl_step2, cpu_steps2[s]);
			CHECKF(step2_diff < 5e-3, "%s: step2 %zu logits max_abs=%.3e (>= 5e-3)",
			       label.c_str(), s, step2_diff);
			CHECKF(argmax(mtl_step2) == argmax(cpu_steps2[s]),
			       "%s: step2 %zu argmax mismatch (%d vs %d)", label.c_str(), s,
			       argmax(mtl_step2), argmax(cpu_steps2[s]));
		}
	}
}

} /* namespace */

int main()
{
	const char *skip_env = std::getenv("CINDER_TEST_SKIP_METAL");
	g_skip_metal = (skip_env && std::strcmp(skip_env, "1") == 0);

	/* 1. 80-mel / untied proj_out, 10 encoder & 9 decoder layers (CB chunking), odd vocab 131 */
	run_parity_suite("80mel_untied", /*mlx_layout=*/false, /*tied=*/false, /*n_mels=*/80u,
	                 /*d_model=*/64u, /*ffn_dim=*/256u, /*n_heads=*/4u, /*enc_layers=*/10u,
	                 /*dec_layers=*/9u, /*max_src_pos=*/1500u, /*vocab_size=*/131u,
	                 /*n_mel_frames=*/32u);

	/* 2. 128-mel / tied embeddings, MLX quantized layout + sinusoidal encoder pos_emb */
	run_parity_suite("128mel_tied_mlx", /*mlx_layout=*/true, /*tied=*/true, /*n_mels=*/128u,
	                 /*d_model=*/64u, /*ffn_dim=*/256u, /*n_heads=*/4u, /*enc_layers=*/2u,
	                 /*dec_layers=*/2u, /*max_src_pos=*/1500u, /*vocab_size=*/131u,
	                 /*n_mel_frames=*/30u);

	/* 3. Sequential short -> long (>= 520 mel frames -> >= 260 enc frames > 2*128 TG) realloc &
	 * multi-tile online-softmax rescaling + 9 decoder layers + odd vocab 131 */
	run_parity_suite("long_seq_realloc", /*mlx_layout=*/false, /*tied=*/true, /*n_mels=*/80u,
	                 /*d_model=*/64u, /*ffn_dim=*/256u, /*n_heads=*/4u, /*enc_layers=*/2u,
	                 /*dec_layers=*/9u, /*max_src_pos=*/1500u, /*vocab_size=*/131u,
	                 /*n_mel_frames=*/32u, /*second_n_mel_frames=*/524u);

	if (g_failures == 0)
		std::printf("test_engine_whisper_metal: PASS%s\n",
		            g_skip_metal ? " (CPU-only)" : "");
	else
		std::fprintf(stderr, "test_engine_whisper_metal: %d failure(s)\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
