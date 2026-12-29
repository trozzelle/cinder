/*
 * Cinder: tests/test_engine_whisper_cpu.cpp
 *
 * Offline CPU + ASan/UBSan test suite for Whisper STT PR 1:
 *   - WhisperConfig / HF config.json / preprocessor_config.json / generation_config.json
 *   - MLX OpenAI-keyed Whisper config.json & tensor name mapping
 *   - Tokenizer vocab.json + merges.txt + added_tokens fallback
 *   - Slaney Mel filterbank & exact Whisper log-Mel spectrogram (FFT vs naive DFT)
 *   - Binary-safe RFC 7578 multipart/form-data parser
 *   - ADR 0002 ModelStore + CpuWhisperBackend (HF F32 & MLX 4-bit affine + channels-last conv1d)
 *   - WhisperEngine decoding rules, zlib compression_ratio, temperature fallback,
 *     long-form sliding-window seek, streaming deltas, cancellation, and output formatters
 */
#include "core/audio_config.h"
#include "modalities/audio/audio_mel.h"
#include "formats/hf_config.h"
#include "base/http_multipart.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "text/tokenizer.h"
#include "modalities/stt/whisper/whisper_backend.h"
#include "modalities/stt/whisper/whisper_model.h"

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

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_NEAR(a, b, eps)                                                                      \
	do {                                                                                       \
		const double _a = static_cast<double>(a);                                          \
		const double _b = static_cast<double>(b);                                          \
		if (!std::isfinite(_a) || !std::isfinite(_b) || std::fabs(_a - _b) > (eps)) {      \
			std::fprintf(stderr, "FAIL %s:%d: %s (%.6f) != %s (%.6f), eps=%.6f\n",     \
			             __FILE__, __LINE__, #a, _a, #b, _b,                           \
			             static_cast<double>(eps));                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_whisper_") + tag + "_XXXXXX";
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

/* Pack an [rows, cols] float matrix into MLX 4-bit affine (group_size = 32):
 * w_u32: [rows, cols/8], scales_f16: [rows, cols/32], biases_f16: [rows, cols/32]. */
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

/* Build a minimal Whisper vocab.json + merges.txt + added_tokens.json with real special tokens. */
void write_whisper_vocab_files(const std::filesystem::path &dir, uint32_t &out_vocab_size,
                               bool use_tokenizer_config_decoder = false)
{
	JsonValue vocab = JsonValue::make_object();
	/* Base ASCII / word pieces: IDs 0..29 */
	const std::vector<std::string> base_toks = {"!",
	                                            " ",
	                                            "a",
	                                            "b",
	                                            "c",
	                                            "d",
	                                            "e",
	                                            "f",
	                                            "g",
	                                            "h",
	                                            "i",
	                                            "l",
	                                            "n",
	                                            "o",
	                                            "r",
	                                            "s",
	                                            "t",
	                                            "u",
	                                            "w",
	                                            "y",
	                                            "\xc4\xa0"
	                                            "hello",
	                                            "\xc4\xa0"
	                                            "world",
	                                            "\xc4\xa0"
	                                            "test",
	                                            "\xc4\xa0"
	                                            "again",
	                                            "Hello",
	                                            "World",
	                                            "Test",
	                                            ".",
	                                            ",",
	                                            "?"};
	for (size_t i = 0u; i < base_toks.size(); ++i)
		vocab[base_toks[i]] = static_cast<int64_t>(i);
	write_text_file(dir / "vocab.json", json_stringify(vocab));
	write_text_file(dir / "merges.txt", "#version: 0.2\nh e\nl o\n");

	/* Added special tokens starting at ID 30 */
	std::vector<std::pair<std::string, int32_t>> specials;
	int32_t id = 30;
	specials.push_back({"<|endoftext|>", id++});
	specials.push_back({"<|startoftranscript|>", id++});
	specials.push_back({"<|en|>", id++});
	specials.push_back({"<|fr|>", id++});
	specials.push_back({"<|de|>", id++});
	specials.push_back({"<|translate|>", id++});
	specials.push_back({"<|transcribe|>", id++});
	specials.push_back({"<|startofprev|>", id++});
	specials.push_back({"<|nospeech|>", id++});
	specials.push_back({"<|notimestamps|>", id++});
	/* Timestamps 0.00 .. 30.00 in 0.02s increments -> 1501 tokens */
	for (int ts = 0; ts <= 1500; ++ts) {
		char buf[32];
		std::snprintf(buf, sizeof(buf), "<|%.2f|>", static_cast<double>(ts) * 0.02);
		specials.push_back({buf, id++});
	}
	out_vocab_size = static_cast<uint32_t>(id);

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

/* Build a complete synthetic Whisper safetensors checkpoint (either standard HF F32 or MLX 4-bit). */
void write_synthetic_whisper_checkpoint(const std::filesystem::path &dir, bool mlx_layout,
                                        uint32_t n_mels, uint32_t d_model, uint32_t ffn_dim,
                                        uint32_t n_heads, uint32_t enc_layers, uint32_t dec_layers,
                                        uint32_t max_src_pos, uint32_t max_tgt_pos,
                                        uint32_t &out_vocab_size)
{
	write_whisper_vocab_files(dir, out_vocab_size, mlx_layout);
	const uint32_t V = out_vocab_size;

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
		cfg["vocab_size"] = static_cast<int64_t>(V);
		cfg["max_source_positions"] = static_cast<int64_t>(max_src_pos);
		cfg["max_target_positions"] = static_cast<int64_t>(max_tgt_pos);
		cfg["tie_word_embeddings"] = false;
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
		cfg["n_vocab"] = static_cast<int64_t>(V);
		cfg["n_audio_ctx"] = static_cast<int64_t>(max_src_pos);
		cfg["n_text_ctx"] = static_cast<int64_t>(max_tgt_pos);
		cfg["tie_word_embeddings"] = true;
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

	JsonValue gen = JsonValue::make_object();
	gen["no_timestamps_token_id"] = static_cast<int64_t>(39);
	JsonValue sup = JsonValue::make_array();
	sup.push_back(JsonValue(static_cast<int64_t>(0)));
	gen["suppress_tokens"] = std::move(sup);
	JsonValue bsup = JsonValue::make_array();
	bsup.push_back(JsonValue(static_cast<int64_t>(1)));
	gen["begin_suppress_tokens"] = std::move(bsup);
	write_text_file(dir / "generation_config.json", json_stringify(gen));

	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 1u;

	auto add_f32_t = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                     const std::vector<float> &vals) {
		entries.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
	};
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                   bool add_bias) {
		const auto w = det_vec(static_cast<size_t>(out_d) * in_d, seed++);
		if (mlx_layout && (in_d % 32u == 0u)) {
			add_mlx_q4_linear(entries, prefix, out_d, in_d, w);
		} else {
			add_f32_t(prefix + ".weight", {out_d, in_d}, w);
		}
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
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".self_attn.q_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.k_proj", d_model, d_model,
			        false); /* omitted k bias */
			add_lin(p + ".self_attn.v_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.out_proj", d_model, d_model, true);
			add_f32_t(p + ".final_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".final_layer_norm.bias", {d_model},
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".fc1", ffn_dim, d_model, true);
			add_lin(p + ".fc2", d_model, ffn_dim, true);
		}
		add_f32_t("model.encoder.layer_norm.weight", {d_model},
		          std::vector<float>(d_model, 1.0f));
		add_f32_t("model.encoder.layer_norm.bias", {d_model},
		          std::vector<float>(d_model, 0.0f));

		add_f32_t("model.decoder.embed_tokens.weight", {V, d_model},
		          det_vec(static_cast<size_t>(V) * d_model, seed++));
		add_f32_t("model.decoder.embed_positions.weight", {max_tgt_pos, d_model},
		          det_vec(static_cast<size_t>(max_tgt_pos) * d_model, seed++));
		for (uint32_t l = 0u; l < dec_layers; ++l) {
			const std::string p = "model.decoder.layers." + std::to_string(l);
			add_f32_t(p + ".self_attn_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".self_attn_layer_norm.bias", {d_model},
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".self_attn.q_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.k_proj", d_model, d_model, false);
			add_lin(p + ".self_attn.v_proj", d_model, d_model, true);
			add_lin(p + ".self_attn.out_proj", d_model, d_model, true);
			add_f32_t(p + ".encoder_attn_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".encoder_attn_layer_norm.bias", {d_model},
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".encoder_attn.q_proj", d_model, d_model, true);
			add_lin(p + ".encoder_attn.k_proj", d_model, d_model, false);
			add_lin(p + ".encoder_attn.v_proj", d_model, d_model, true);
			add_lin(p + ".encoder_attn.out_proj", d_model, d_model, true);
			add_f32_t(p + ".final_layer_norm.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".final_layer_norm.bias", {d_model},
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".fc1", ffn_dim, d_model, true);
			add_lin(p + ".fc2", d_model, ffn_dim, true);
		}
		add_f32_t("model.decoder.layer_norm.weight", {d_model},
		          std::vector<float>(d_model, 1.0f));
		add_f32_t("model.decoder.layer_norm.bias", {d_model},
		          std::vector<float>(d_model, 0.0f));
		add_f32_t("proj_out.weight", {V, d_model},
		          det_vec(static_cast<size_t>(V) * d_model, seed++));
	} else {
		/* MLX channels-last Conv1d: [out, k, in]; omit encoder.positional_embedding to test sinusoidal synthesis; tied proj_out */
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
			add_f32_t(p + ".attn_ln.bias", {d_model},
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".attn.query", d_model, d_model, true);
			add_lin(p + ".attn.key", d_model, d_model, false);
			add_lin(p + ".attn.value", d_model, d_model, true);
			add_lin(p + ".attn.out", d_model, d_model, true);
			add_f32_t(p + ".mlp_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".mlp_ln.bias", {d_model}, std::vector<float>(d_model, 0.0f));
			add_lin(p + ".mlp1", ffn_dim, d_model, true);
			add_lin(p + ".mlp2", d_model, ffn_dim, true);
		}
		add_f32_t("encoder.ln_post.weight", {d_model}, std::vector<float>(d_model, 1.0f));
		add_f32_t("encoder.ln_post.bias", {d_model}, std::vector<float>(d_model, 0.0f));

		add_lin("decoder.token_embedding", V, d_model, false);
		add_f32_t("decoder.positional_embedding", {max_tgt_pos, d_model},
		          det_vec(static_cast<size_t>(max_tgt_pos) * d_model, seed++));
		for (uint32_t l = 0u; l < dec_layers; ++l) {
			const std::string p = "decoder.blocks." + std::to_string(l);
			add_f32_t(p + ".attn_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".attn_ln.bias", {d_model},
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".attn.query", d_model, d_model, true);
			add_lin(p + ".attn.key", d_model, d_model, false);
			add_lin(p + ".attn.value", d_model, d_model, true);
			add_lin(p + ".attn.out", d_model, d_model, true);
			add_f32_t(p + ".cross_attn_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".cross_attn_ln.bias", {d_model},
			          std::vector<float>(d_model, 0.0f));
			add_lin(p + ".cross_attn.query", d_model, d_model, true);
			add_lin(p + ".cross_attn.key", d_model, d_model, false);
			add_lin(p + ".cross_attn.value", d_model, d_model, true);
			add_lin(p + ".cross_attn.out", d_model, d_model, true);
			add_f32_t(p + ".mlp_ln.weight", {d_model},
			          std::vector<float>(d_model, 1.0f));
			add_f32_t(p + ".mlp_ln.bias", {d_model}, std::vector<float>(d_model, 0.0f));
			add_lin(p + ".mlp1", ffn_dim, d_model, true);
			add_lin(p + ".mlp2", d_model, ffn_dim, true);
		}
		add_f32_t("decoder.ln.weight", {d_model}, std::vector<float>(d_model, 1.0f));
		add_f32_t("decoder.ln.bias", {d_model}, std::vector<float>(d_model, 0.0f));
	}

	write_safetensors_file(dir / "model.safetensors", entries);
}

/* Deterministic scripted WhisperBackend for testing WhisperEngine orchestration. */
class ScriptedWhisperBackend : public WhisperBackend
{
public:
	struct WindowScript {
		int32_t lang_token = 32; /* <|en|> */
		float nospeech_logit = -5.0f;
		std::vector<std::vector<int32_t>> attempts; /* per temperature fallback attempt */
	};

	std::vector<WindowScript> scripts;
	uint32_t vocab_size_ = 0u;
	size_t window_idx_ = 0u;
	size_t attempt_idx_ = 0u;
	size_t step_in_attempt_ = 0u;
	bool saw_lang_probe_ = false;
	std::vector<std::vector<int32_t>> recorded_prompts;
	int encode_calls = 0;

	const char *name() const override
	{
		return "scripted-whisper";
	}
	size_t memory_bytes() const override
	{
		return 0u;
	}
	void unload() override {}

	int init(const ModelStore &, const WhisperConfig &cfg, std::string *) override
	{
		vocab_size_ = cfg.vocab_size;
		return 0;
	}

	int encode_mel(const float *, uint32_t, uint32_t, std::string *) override
	{
		if (encode_calls > 0)
			window_idx_++;
		encode_calls++;
		attempt_idx_ = 0u;
		step_in_attempt_ = 0u;
		return 0;
	}

	void reset_decoder_kv() override
	{
		if (step_in_attempt_ > 0u)
			attempt_idx_++;
		step_in_attempt_ = 0u;
	}

	int decode_tokens(const int32_t *tokens, uint32_t n_tokens, uint32_t pos_offset,
	                  std::vector<float> &logits_out, std::string *) override
	{
		logits_out.assign(vocab_size_, -20.0f);
		const size_t wi = std::min(window_idx_, scripts.size() - 1u);
		const auto &ws = scripts[wi];

		/* Language detection probe: single SOT token at pos_offset == 0 */
		if (pos_offset == 0u && n_tokens == 1u) {
			saw_lang_probe_ = true;
			if (ws.lang_token >= 0 &&
			    static_cast<uint32_t>(ws.lang_token) < vocab_size_)
				logits_out[static_cast<size_t>(ws.lang_token)] = 10.0f;
			return 0;
		}

		if (pos_offset == 0u) {
			recorded_prompts.emplace_back(tokens, tokens + n_tokens);
			/* Set nospeech probability on first step */
			if (38u < vocab_size_)
				logits_out[38] = ws.nospeech_logit;
		}

		const size_t ai = std::min(attempt_idx_, ws.attempts.size() - 1u);
		const auto &seq = ws.attempts[ai];
		int32_t tok = 30; /* <|endoftext|> */
		if (step_in_attempt_ < seq.size())
			tok = seq[step_in_attempt_];
		step_in_attempt_++;
		if (tok >= 0 && static_cast<uint32_t>(tok) < vocab_size_)
			logits_out[static_cast<size_t>(tok)] = 12.0f;
		return 0;
	}
};

void test_whisper_config_and_sidecars()
{
	/* Standard HF v3-turbo */
	JsonValue root;
	std::string err;
	const char *v3_json = R"({
		"model_type": "whisper",
		"num_mel_bins": 128,
		"d_model": 1280,
		"encoder_layers": 32,
		"decoder_layers": 4,
		"encoder_attention_heads": 20,
		"decoder_attention_heads": 20,
		"encoder_ffn_dim": 5120,
		"decoder_ffn_dim": 5120,
		"vocab_size": 51866,
		"max_source_positions": 1500,
		"max_target_positions": 448,
		"activation_function": "gelu",
		"scale_embedding": false
	})";
	CHECK(json_parse(v3_json, root, &err) == 0);
	ModelConfig mc{};
	CHECK(hf_parse_model_config_json(root, mc, &err) == 0);
	CHECK(mc.arch == ArchKind::Whisper);
	CHECK(mc.encoder.task == ModelTask::SpeechToText);
	CHECK(mc.is_whisper());
	CHECK(mc.whisper.valid());
	CHECK(mc.whisper.num_mel_bins == 128u);
	CHECK(mc.whisper.d_model == 1280u);
	CHECK(mc.whisper.encoder_layers == 32u);
	CHECK(mc.whisper.decoder_layers == 4u);
	CHECK(mc.whisper.encoder_head_dim() == 64u);
	CHECK(mc.whisper.mel_frames_per_chunk() == 3000u);

	/* MLX OpenAI-keyed config */
	const char *mlx_json = R"({
		"architectures": ["WhisperForConditionalGeneration"],
		"n_mels": 80,
		"n_audio_state": 512,
		"n_audio_head": 8,
		"n_audio_layer": 6,
		"n_text_state": 512,
		"n_text_head": 8,
		"n_text_layer": 6,
		"n_vocab": 51865,
		"n_audio_ctx": 1500,
		"n_text_ctx": 448
	})";
	JsonValue mlx_root;
	CHECK(json_parse(mlx_json, mlx_root, &err) == 0);
	ModelConfig mc2{};
	CHECK(hf_parse_model_config_json(mlx_root, mc2, &err) == 0);
	CHECK(mc2.arch == ArchKind::Whisper);
	CHECK(mc2.whisper.num_mel_bins == 80u);
	CHECK(mc2.whisper.d_model == 512u);
	CHECK(mc2.whisper.encoder_ffn_dim == 2048u);
	CHECK(mc2.whisper.decoder_ffn_dim == 2048u);

	/* Invalid config rejection */
	WhisperConfig bad = mc.whisper;
	bad.encoder_attention_heads = 7u; /* 1280 % 7 != 0 */
	CHECK(!bad.valid());
	bad = mc.whisper;
	bad.hop_length = 0u;
	CHECK(!bad.valid());
	bad = mc.whisper;
	bad.layer_norm_eps = 0.0f;
	CHECK(!bad.valid());
	bad = mc.whisper;
	bad.layer_norm_eps = std::numeric_limits<float>::quiet_NaN();
	CHECK(!bad.valid());
	bad = mc.whisper;
	bad.n_fft = 401u;
	CHECK(!bad.valid());
	bad = mc.whisper;
	bad.max_target_positions = 7u;
	CHECK(!bad.valid());
	bad = mc.whisper;
	bad.max_source_positions = 1499u;
	CHECK(!bad.valid());

	/* Sidecars */
	TempDir td("sidecars");
	write_text_file(
		td.path / "preprocessor_config.json",
		R"({"feature_size":128,"n_fft":400,"hop_length":160,"chunk_length":30,"sampling_rate":16000})");
	write_text_file(
		td.path / "generation_config.json",
		R"({"no_timestamps_token_id":50364,"suppress_tokens":[1,2,7],"begin_suppress_tokens":[220,50257],"lang_to_id":{"<|en|>":50259},"task_to_id":{"transcribe":50360}})");
	WhisperConfig sc = mc2.whisper;
	CHECK(hf_parse_whisper_sidecars(td.path.string(), sc, &err) == 0);
	CHECK(sc.num_mel_bins == 128u);
	CHECK(sc.no_timestamps_token_id == 50364);
	CHECK(sc.suppress_tokens.size() == 3u);
	CHECK(sc.begin_suppress_tokens.size() == 2u);

	/* Language normalization */
	CHECK(whisper_normalize_language("en") == "en");
	CHECK(whisper_normalize_language("English") == "en");
	CHECK(whisper_normalize_language("CASTILIAN") == "es");
	CHECK(whisper_normalize_language("mandarin") == "zh");
	CHECK(whisper_normalize_language("klingon").empty());
}

void test_whisper_tensor_name_mapping()
{
	std::string c;
	CHECK(hf_map_whisper_tensor_name("model.encoder.conv1.weight", c) &&
	      c == "whisper.encoder.conv1.weight");
	CHECK(hf_map_whisper_tensor_name("model.encoder.embed_positions.weight", c) &&
	      c == "whisper.encoder.embed_positions.weight");
	CHECK(hf_map_whisper_tensor_name("model.encoder.layers.3.self_attn.k_proj.weight", c) &&
	      c == "whisper.encoder.layers.3.self_attn.k_proj.weight");
	CHECK(hf_map_whisper_tensor_name("model.encoder.layers.3.fc2.bias", c) &&
	      c == "whisper.encoder.layers.3.fc2.bias");
	CHECK(hf_map_whisper_tensor_name("model.encoder.layer_norm.weight", c) &&
	      c == "whisper.encoder.layer_norm.weight");
	CHECK(hf_map_whisper_tensor_name("model.decoder.embed_tokens.weight", c) &&
	      c == "whisper.decoder.embed_tokens.weight");
	CHECK(hf_map_whisper_tensor_name("model.decoder.layers.1.encoder_attn.v_proj.bias", c) &&
	      c == "whisper.decoder.layers.1.encoder_attn.v_proj.bias");
	CHECK(hf_map_whisper_tensor_name("proj_out.weight", c) && c == "whisper.proj_out.weight");

	/* MLX Whisper naming */
	CHECK(hf_map_whisper_tensor_name("encoder.positional_embedding", c) &&
	      c == "whisper.encoder.embed_positions.weight");
	CHECK(hf_map_whisper_tensor_name("encoder.blocks.0.attn.query.weight", c) &&
	      c == "whisper.encoder.layers.0.self_attn.q_proj.weight");
	CHECK(hf_map_whisper_tensor_name("encoder.blocks.0.attn.out.bias", c) &&
	      c == "whisper.encoder.layers.0.self_attn.out_proj.bias");
	CHECK(hf_map_whisper_tensor_name("encoder.blocks.0.mlp1.weight", c) &&
	      c == "whisper.encoder.layers.0.fc1.weight");
	CHECK(hf_map_whisper_tensor_name("encoder.ln_post.bias", c) &&
	      c == "whisper.encoder.layer_norm.bias");
	CHECK(hf_map_whisper_tensor_name("decoder.token_embedding.weight", c) &&
	      c == "whisper.decoder.embed_tokens.weight");
	CHECK(hf_map_whisper_tensor_name("decoder.blocks.2.cross_attn.key.weight", c) &&
	      c == "whisper.decoder.layers.2.encoder_attn.k_proj.weight");
	CHECK(hf_map_whisper_tensor_name("decoder.blocks.2.cross_attn_ln.weight", c) &&
	      c == "whisper.decoder.layers.2.encoder_attn_layer_norm.weight");
	CHECK(hf_map_whisper_tensor_name("decoder.ln.weight", c) &&
	      c == "whisper.decoder.layer_norm.weight");

	CHECK(!hf_map_whisper_tensor_name("model.layers.0.self_attn.q_proj.weight", c));
	CHECK(whisper_is_canonical_tensor("whisper.encoder.conv1.weight"));
	CHECK(!whisper_is_canonical_tensor("blk.0.attn_q.weight"));
}

void test_tokenizer_vocab_merges_fallback()
{
	for (bool use_tc : {false, true}) {
		TempDir td(use_tc ? "tok_tc" : "tok_added");
		uint32_t V = 0u;
		write_whisper_vocab_files(td.path, V, use_tc);

		Tokenizer tok;
		std::string err;
		CHECK(tok.load_from_hf_json(td.path.string(), &err) == 0);
		CHECK(tok.vocab_size() == V);

		WhisperConfig ids{};
		ids.eos_token_id = -1;
		ids.decoder_start_token_id = -1;
		whisper_resolve_tokenizer_ids(tok, ids);
		CHECK(ids.eos_token_id == 30);
		CHECK(ids.decoder_start_token_id == 31);
		CHECK(ids.translate_token_id == 35);
		CHECK(ids.transcribe_token_id == 36);
		CHECK(ids.startofprev_token_id == 37);
		CHECK(ids.no_speech_token_id == 38);
		CHECK(ids.no_timestamps_token_id == 39);
		CHECK(ids.timestamp_begin_id == 40);
		CHECK(ids.lang_to_id.at("en") == 32);
		CHECK(ids.lang_to_id.at("fr") == 33);

		const std::vector<int32_t> enc = tok.encode("Hello");
		CHECK(!enc.empty());
		const std::string dec = tok.decode({20, 21});
		CHECK(dec == " hello world");
	}

	/* merges.txt `#` rule (only leading #version skipped) + added_tokens_decoder special:false priority */
	{
		TempDir td("tok_hash_merge");
		JsonValue vocab = JsonValue::make_object();
		vocab["#"] = 0;
		vocab["##"] = 1;
		vocab["a"] = 2;
		write_text_file(td.path / "vocab.json", json_stringify(vocab));
		write_text_file(td.path / "merges.txt", "#version: 0.2\n# #\n");

		JsonValue added = JsonValue::make_object();
		added["custom_tok"] = 3;
		added["<|sp|>"] = 4;
		write_text_file(td.path / "added_tokens.json", json_stringify(added));

		JsonValue tc = JsonValue::make_object();
		JsonValue atd = JsonValue::make_object();
		JsonValue entry = JsonValue::make_object();
		entry["content"] = "custom_tok";
		entry["special"] = false;
		atd["3"] = std::move(entry);
		tc["added_tokens_decoder"] = std::move(atd);
		write_text_file(td.path / "tokenizer_config.json", json_stringify(tc));

		Tokenizer tok;
		std::string err;
		CHECK(tok.load_from_hf_json(td.path.string(), &err) == 0);
		const std::vector<int32_t> hash_ids =
			tok.encode("##", /*add_bos=*/false, /*parse_special=*/false);
		CHECK(hash_ids.size() == 1u && hash_ids[0] == 1);
		CHECK(!tok.is_control_token(3));
		CHECK(tok.is_control_token(4));
		CHECK(tok.decode({3}) == "custom_tok");
	}

	/* .en-style vocab resolution overriding multilingual defaults on WhisperConfig{} */
	{
		TempDir td("tok_en");
		JsonValue vocab = JsonValue::make_object();
		vocab["a"] = 0;
		write_text_file(td.path / "vocab.json", json_stringify(vocab));
		write_text_file(td.path / "merges.txt", "#version: 0.2\n");
		JsonValue added = JsonValue::make_object();
		added["<|endoftext|>"] = 50256;
		added["<|startoftranscript|>"] = 50257;
		added["<|en|>"] = 50258;
		write_text_file(td.path / "added_tokens.json", json_stringify(added));

		Tokenizer tok;
		std::string err;
		CHECK(tok.load_from_hf_json(td.path.string(), &err) == 0);

		WhisperConfig en_cfg{};
		whisper_resolve_tokenizer_ids(tok, en_cfg);
		CHECK(en_cfg.eos_token_id == 50256);
		CHECK(en_cfg.decoder_start_token_id == 50257);
		CHECK(en_cfg.bos_token_id == 50256);
		CHECK(en_cfg.pad_token_id == 50256);
		CHECK(en_cfg.lang_to_id.at("en") == 50258);
	}
}

void test_slaney_mel_and_log_mel()
{
	std::string err;
	for (uint32_t n_mels : {80u, 128u}) {
		std::vector<float> filters;
		CHECK(audio_build_slaney_mel_filters(400u, n_mels, 16000u, filters, &err) == 0);
		CHECK(filters.size() == static_cast<size_t>(n_mels) * 201u);
		for (uint32_t m = 0u; m < n_mels; ++m) {
			float sum = 0.0f;
			for (uint32_t b = 0u; b < 201u; ++b) {
				const float v = filters[static_cast<size_t>(m) * 201u + b];
				CHECK(std::isfinite(v) && v >= 0.0f);
				sum += v;
			}
			CHECK(sum > 0.0f);
		}
	}
	{
		std::vector<float> filters;
		CHECK(audio_build_slaney_mel_filters(400u, 0u, 16000u, filters, &err) != 0);
	}

	/* Generate 1 s 1000 Hz sine wave at 16 kHz and verify peak Mel bin & FFT vs naive DFT */
	constexpr uint32_t kSr = 16000u;
	std::vector<float> pcm(kSr, 0.0f);
	constexpr double kTwoPi = 6.28318530717958647692;
	for (uint32_t i = 0u; i < kSr; ++i)
		pcm[i] = std::sin(kTwoPi * 1000.0 * static_cast<double>(i) /
		                  static_cast<double>(kSr));

	std::vector<float> mel;
	CHECK(audio_compute_log_mel(pcm.data(), pcm.size(), 16000u, 80u, 400u, 160u, 3000u, mel,
	                            &err) == 0);
	CHECK(mel.size() == 80u * 3000u);

	/* Find peak Mel bin at frame 50 (0.5 s, well inside the 1 s sine wave) */
	uint32_t peak_bin = 0u;
	float peak_val = -1e9f;
	for (uint32_t m = 0u; m < 80u; ++m) {
		const float v = mel[static_cast<size_t>(m) * 3000u + 50u];
		CHECK(std::isfinite(v));
		if (v > peak_val) {
			peak_val = v;
			peak_bin = m;
		}
	}
	/* In Slaney 80-mel [0..8000 Hz], 1000 Hz is bin ~25 */
	CHECK(peak_bin >= 23u && peak_bin <= 27u);

	/* Exact parity check: compare frame 50 fast 400-pt FFT power spectrum against naive O(N^2) DFT */
	std::vector<float> filters;
	CHECK(audio_build_slaney_mel_filters(400u, 80u, 16000u, filters, &err) == 0);
	std::vector<float> hann(400u, 0.0f);
	for (uint32_t i = 0u; i < 400u; ++i)
		hann[i] = static_cast<float>(0.5 - 0.5 * std::cos(kTwoPi * i / 400.0));
	/* Frame 50 corresponds to center = 50 * 160 = 8000, window = [7800 .. 8200) */
	std::vector<double> dft_pow(201u, 0.0);
	for (uint32_t k = 0u; k <= 200u; ++k) {
		double re = 0.0, im = 0.0;
		for (uint32_t n = 0u; n < 400u; ++n) {
			const double s = static_cast<double>(pcm[7800u + n]) * hann[n];
			const double a = -kTwoPi * static_cast<double>(k * n) / 400.0;
			re += s * std::cos(a);
			im += s * std::sin(a);
		}
		dft_pow[k] = re * re + im * im;
	}
	/* Compute global max over mel to undo the max-8 clamp reference */
	double max_abs_diff = 0.0;
	double ref_max_log = -1e30;
	std::vector<double> ref_log(80u, 0.0);
	for (uint32_t m = 0u; m < 80u; ++m) {
		double acc = 0.0;
		for (uint32_t k = 0u; k <= 200u; ++k)
			acc += static_cast<double>(filters[static_cast<size_t>(m) * 201u + k]) *
			       dft_pow[k];
		ref_log[m] = std::log10(std::max(acc, 1e-10));
		ref_max_log = std::max(ref_max_log, ref_log[m]);
	}
	/* Since all frames 10..90 are identical steady-state 1 kHz sine, global max == frame 50 max */
	for (uint32_t m = 0u; m < 80u; ++m) {
		const double clamped = std::max(ref_log[m], ref_max_log - 8.0);
		const double expected = (clamped + 4.0) / 4.0;
		const double got = static_cast<double>(mel[static_cast<size_t>(m) * 3000u + 50u]);
		max_abs_diff = std::max(max_abs_diff, std::fabs(expected - got));
	}
	CHECK(max_abs_diff < 1e-4);

	/* 128-mel + edge cases: empty and short (<200 samples) audio */
	CHECK(audio_compute_log_mel(pcm.data(), pcm.size(), 16000u, 128u, 400u, 160u, 3000u, mel,
	                            &err) == 0);
	CHECK(mel.size() == 128u * 3000u);

	CHECK(audio_compute_log_mel(nullptr, 0u, 16000u, 128u, 400u, 160u, 3000u, mel, &err) == 0);
	CHECK(mel.size() == 128u * 3000u);
	CHECK(std::isfinite(mel[0]));

	std::vector<float> tiny(50u, 0.25f);
	CHECK(audio_compute_log_mel(tiny.data(), tiny.size(), 16000u, 128u, 400u, 160u, 3000u, mel,
	                            &err) == 0);
	CHECK(mel.size() == 128u * 3000u);
	CHECK(std::isfinite(mel[0]));

	/* Modular bounce reflect-padding when chunk_samples < n_fft / 2 (pad = 200) */
	{
		std::vector<float> one(1u, 1.0f);
		std::vector<float> four(4u, 1.0f);
		std::vector<float> mel_one, mel_four;
		CHECK(audio_compute_log_mel(one.data(), one.size(), 16000u, 80u, 400u, 1u, 1u,
		                            mel_one, &err) == 0);
		CHECK(audio_compute_log_mel(four.data(), four.size(), 16000u, 80u, 400u, 4u, 1u,
		                            mel_four, &err) == 0);
		CHECK(mel_one.size() == 80u && mel_four.size() == 80u);
		for (size_t m = 0u; m < 80u; ++m)
			CHECK_NEAR(mel_one[m], mel_four[m], 1e-5);

		std::vector<float> tiny_wave = {1.0f, -1.0f, 0.5f, -0.5f};
		std::vector<float> mel_wave;
		CHECK(audio_compute_log_mel(tiny_wave.data(), tiny_wave.size(), 16000u, 80u, 400u,
		                            2u, 2u, mel_wave, &err) == 0);
		CHECK(mel_wave.size() == 160u);
		for (float v : mel_wave)
			CHECK(std::isfinite(v));
	}
}

void test_http_multipart_parser()
{
	std::string boundary;
	std::string err;
	CHECK(parse_multipart_content_type(
		      "multipart/form-data; boundary=----WebKitFormBoundary123", boundary, &err) ==
	      0);
	CHECK(boundary == "----WebKitFormBoundary123");

	CHECK(parse_multipart_content_type(
		      "Multipart/Form-Data; charset=utf-8; boundary=\"abc 123\"", boundary, &err) ==
	      0);
	CHECK(boundary == "abc 123");

	CHECK(parse_multipart_content_type("application/json", boundary, &err) != 0);
	CHECK(parse_multipart_content_type("multipart/form-data", boundary, &err) != 0);

	/* Binary payload with embedded NUL bytes and CRLF */
	std::string bin_payload("RIFF\x00\x01\x02\r\n--notaboundary\x00WAVE", 28u);
	std::string body;
	body += "--BOUND\r\n";
	body += "Content-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n";
	body += "Content-Type: audio/wav\r\n\r\n";
	body += bin_payload;
	body += "\r\n--BOUND\r\n";
	body += "Content-Disposition: form-data; name=\"model\"\r\n\r\n";
	body += "whisper-tiny";
	body += "\r\n--BOUND\r\n";
	body += "Content-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\n";
	body += "segment";
	body += "\r\n--BOUND--\r\n";

	std::vector<MultipartPart> parts;
	CHECK(parse_multipart_form_data(body, "BOUND", parts, &err) == 0);
	CHECK(parts.size() == 3u);
	if (parts.size() == 3u) {
		CHECK(parts[0].name == "file");
		CHECK(parts[0].filename == "clip.wav");
		CHECK(parts[0].content_type == "audio/wav");
		CHECK(parts[0].data == bin_payload);
		CHECK(parts[1].name == "model" && parts[1].data == "whisper-tiny");
		CHECK(parts[2].name == "timestamp_granularities[]" && parts[2].data == "segment");
	}

	/* Reject missing closing boundary */
	std::string unclosed =
		"--BOUND\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nhi\r\n";
	CHECK(parse_multipart_form_data(unclosed, "BOUND", parts, &err) != 0);

	/* Reject > 64 parts */
	std::string too_many;
	for (int i = 0; i < 66; ++i) {
		too_many += "--B\r\nContent-Disposition: form-data; name=\"f" + std::to_string(i) +
		            "\"\r\n\r\nx\r\n";
	}
	too_many += "--B--\r\n";
	CHECK(parse_multipart_form_data(too_many, "B", parts, &err) == -EINVAL);

	/* Reject > 16 KiB part header */
	std::string big_hdr = "--B\r\nContent-Disposition: form-data; name=\"a\"\r\nX-Pad: " +
	                      std::string(17000u, 'A') + "\r\n\r\nx\r\n--B--\r\n";
	CHECK(parse_multipart_form_data(big_hdr, "B", parts, &err) == -EINVAL);

	/* False boundary prefix matches inside preamble and binary payload */
	{
		std::string tricky_bin = "head\r\n--BOUNDxyz\r\nmid\r\n--BOUND--xyz\r\ntail";
		std::string tricky_body = "preamble\r\n--BOUNDxyz\r\n--BOUND\r\n"
		                          "Content-Disposition: form-data; flag; name=\"file\"; "
		                          "filename=\"my\\\"clip.wav\"\r\n\r\n" +
		                          tricky_bin + "\r\n--BOUND--\r\n";
		CHECK(parse_multipart_form_data(tricky_body, "BOUND", parts, &err) == 0);
		CHECK(parts.size() == 1u);
		if (parts.size() == 1u) {
			CHECK(parts[0].name == "file");
			CHECK(parts[0].filename == "my\"clip.wav");
			CHECK(parts[0].data == tricky_bin);
		}
	}

	/* Reject invalid closing boundary line ending */
	{
		std::string bad_close =
			"--BOUND\r\nContent-Disposition: form-data; name=\"a\"\r\n\r\nhi\r\n"
			"--BOUND--xyz\r\n";
		CHECK(parse_multipart_form_data(bad_close, "BOUND", parts, &err) != 0);
	}

	/* Reject empty header block (headerless part smuggling) and colon-less header line */
	{
		std::string smuggled =
			"--BOUND\r\n\r\nfake\r\n--BOUND\r\n"
			"Content-Disposition: form-data; name=\"a\"\r\n\r\nreal\r\n--BOUND--\r\n";
		CHECK(parse_multipart_form_data(smuggled, "BOUND", parts, &err) != 0);

		std::string colonless =
			"--BOUND\r\nX-Ok: 1\r\n--BOUND\r\n"
			"Content-Disposition: form-data; name=\"a\"\r\n\r\nreal\r\n--BOUND--\r\n";
		CHECK(parse_multipart_form_data(colonless, "BOUND", parts, &err) != 0);
	}

	/* Header parameter edge cases: bare flag param, unclosed quote, trailing garbage */
	{
		std::string b;
		CHECK(parse_multipart_content_type(
			      "multipart/form-data; charset=utf-8; flag; boundary=\"goodB\"", b,
			      &err) == 0 &&
		      b == "goodB");
		CHECK(parse_multipart_content_type("multipart/form-data; boundary=\"unclosed", b,
		                                   &err) != 0);
		CHECK(parse_multipart_content_type("multipart/form-data; boundary=\"abc\"garbage",
		                                   b, &err) != 0);
		CHECK(parse_multipart_content_type("multipart/form-data; boundary=\"a\\\"b\"", b,
		                                   &err) != 0);

		std::string bad_cd1 =
			"--B\r\nContent-Disposition: form-data; name=\"a\"; filename=\"unclosed"
			"\r\n\r\nx\r\n--B--\r\n";
		CHECK(parse_multipart_form_data(bad_cd1, "B", parts, &err) != 0);

		std::string bad_cd2 =
			"--B\r\nContent-Disposition: form-data; name=\"a\"garbage\r\n\r\nx\r\n"
			"--B--\r\n";
		CHECK(parse_multipart_form_data(bad_cd2, "B", parts, &err) != 0);
	}
}

void test_whisper_cpu_hf_and_mlx_checkpoints()
{
	for (bool mlx_layout : {false, true}) {
		TempDir td(mlx_layout ? "mlx_ckpt" : "hf_ckpt");
		uint32_t vocab_size = 0u;
		/* d_model = 32 (divisible by MLX group_size=32 and n_heads=4), ffn = 128 (= 4 * d_model) */
		write_synthetic_whisper_checkpoint(
			td.path, mlx_layout,
			/*n_mels=*/16u, /*d_model=*/32u, /*ffn_dim=*/128u,
			/*n_heads=*/4u, /*enc_layers=*/2u, /*dec_layers=*/2u,
			/*max_src_pos=*/1500u, /*max_tgt_pos=*/32u, vocab_size);

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(td.path.string(), store, &err) == 0);
		if (!store)
			continue;

		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0);
		CHECK(mc.arch == ArchKind::Whisper);
		CHECK(mc.whisper.d_model == 32u);
		CHECK(mc.whisper.num_mel_bins == 16u);
		CHECK(mc.whisper.vocab_size == vocab_size);

		auto backend = create_cpu_whisper_backend();
		CHECK(backend != nullptr);
		const int irc = backend->init(*store, mc.whisper, &err);
		if (irc != 0)
			std::fprintf(stderr, "backend->init failed (mlx=%d): %s\n",
			             mlx_layout ? 1 : 0, err.c_str());
		CHECK(irc == 0);
		if (irc != 0)
			continue;

		/* Encode a 32-frame synthetic mel (stride-2 conv2 -> 16 encoder frames) */
		const std::vector<float> mel = det_vec(16u * 32u, 77u, 0.5f);
		CHECK(backend->encode_mel(mel.data(), 16u, 32u, &err) == 0);

		std::vector<float> enc_hidden;
		CHECK(backend->debug_copy_encoder_hidden(enc_hidden) == 0);
		CHECK(enc_hidden.size() == 16u * 32u);
		for (float v : enc_hidden)
			CHECK(std::isfinite(v));

		/* Prefill-vs-stepwise decoder exactness */
		const std::vector<int32_t> prompt = {31, 32, 36, 40};
		std::vector<float> logits_prefill;
		backend->reset_decoder_kv();
		CHECK(backend->decode_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()),
		                             0u, logits_prefill, &err) == 0);
		CHECK(logits_prefill.size() == vocab_size);

		std::vector<float> logits_step;
		backend->reset_decoder_kv();
		for (uint32_t i = 0u; i < prompt.size(); ++i) {
			CHECK(backend->decode_tokens(&prompt[i], 1u, i, logits_step, &err) == 0);
		}
		float max_diff = 0.0f;
		for (uint32_t v = 0u; v < vocab_size; ++v) {
			CHECK(std::isfinite(logits_prefill[v]));
			max_diff =
				std::max(max_diff, std::fabs(logits_prefill[v] - logits_step[v]));
		}
		CHECK(max_diff < 1e-4f);

		/* Replay determinism after reset_decoder_kv() */
		std::vector<float> logits_replay;
		backend->reset_decoder_kv();
		CHECK(backend->decode_tokens(prompt.data(), static_cast<uint32_t>(prompt.size()),
		                             0u, logits_replay, &err) == 0);
		for (uint32_t v = 0u; v < vocab_size; ++v)
			CHECK_NEAR(logits_prefill[v], logits_replay[v], 1e-6f);

		/* Error paths */
		const int32_t bad_tok = static_cast<int32_t>(vocab_size) + 5;
		CHECK(backend->decode_tokens(&bad_tok, 1u, 0u, logits_replay, &err) == -EINVAL);
		CHECK(backend->encode_mel(mel.data(), 15u, 32u, &err) == -EINVAL);
	}
}

void test_whisper_engine_decode_rules_heuristics_and_formats()
{
	/* Compression ratio */
	std::string rep_text = "the cat sat on the mat the cat sat on the mat ";
	rep_text += "the cat sat on the mat the cat sat on the mat";
	const float rep = whisper_compression_ratio(rep_text);
	const float varied = whisper_compression_ratio("Quick brown fox jumps over 12 lazy dogs!");
	CHECK(rep > 2.4f);
	CHECK(varied < 2.0f);
	CHECK_NEAR(whisper_compression_ratio(""), 1.0f, 1e-6f);

	/* Build tokenizer + config */
	TempDir td("engine_mock");
	uint32_t V = 0u;
	write_whisper_vocab_files(td.path, V, false);
	Tokenizer tok;
	std::string err;
	CHECK(tok.load_from_hf_json(td.path.string(), &err) == 0);

	WhisperConfig wcfg{};
	wcfg.num_mel_bins = 80u;
	wcfg.d_model = 32u;
	wcfg.encoder_layers = 1u;
	wcfg.decoder_layers = 1u;
	wcfg.encoder_attention_heads = 4u;
	wcfg.decoder_attention_heads = 4u;
	wcfg.encoder_ffn_dim = 128u;
	wcfg.decoder_ffn_dim = 128u;
	wcfg.max_source_positions = 1500u;
	wcfg.max_target_positions = 448u;
	wcfg.vocab_size = V;
	wcfg.eos_token_id = -1;
	wcfg.decoder_start_token_id = -1;
	wcfg.suppress_tokens = {0};
	wcfg.begin_suppress_tokens = {1};
	wcfg.no_timestamps_token_id = 39;
	whisper_resolve_tokenizer_ids(tok, wcfg);

	/* Logit rules check */
	{
		std::vector<float> logits(V, 0.0f);
		std::vector<int32_t> generated;
		whisper_apply_logit_rules(wcfg, generated, true, 50u, logits);
		/* At step 0 with timestamps enabled: begin_suppress (1), suppress (0), and all non-timestamps suppressed */
		CHECK(std::isinf(logits[0]) && logits[0] < 0.0f);
		CHECK(std::isinf(logits[1]) && logits[1] < 0.0f);
		CHECK(std::isinf(logits[20]) && logits[20] < 0.0f);
		/* Timestamp 0.00 (40) up to max_initial_timestamp (1.00 -> 40+50=90) allowed; 2.00 (140) suppressed */
		CHECK(std::isfinite(logits[40]));
		CHECK(std::isfinite(logits[90]));
		CHECK(std::isinf(logits[140]) && logits[140] < 0.0f);
	}
	{
		/* Monotonic timestamps after <|0.00|>, " hello", <|1.00|> */
		std::vector<float> logits(V, 0.0f);
		std::vector<int32_t> generated = {40, 20, 90};
		whisper_apply_logit_rules(wcfg, generated, true, 50u, logits);
		/* After closing timestamp 90 (<|1.00|>), must emit timestamp >= 90 or EOT */
		CHECK(std::isinf(logits[20]) && logits[20] < 0.0f);
		CHECK(std::isinf(logits[89]) && logits[89] < 0.0f);
		CHECK(std::isfinite(logits[90]));
		CHECK(std::isfinite(logits[30])); /* EOT */
	}
	{
		/* Control special tokens, padded vocab rows, !timestamps_enabled, and UINT32_MAX max_initial_timestamp_idx */
		WhisperConfig lcfg = wcfg;
		lcfg.startoflm_token_id = 29;
		const uint32_t V_pad = V + 8u;
		std::vector<float> logits(V_pad, 0.0f);
		whisper_apply_logit_rules(lcfg, {40, 20}, /*timestamps_enabled=*/true, 50u, logits);
		for (int32_t ctrl : {29, 31, 32, 33, 34, 35, 36, 37, 38, 39})
			CHECK(std::isinf(logits[static_cast<size_t>(ctrl)]) &&
			      logits[static_cast<size_t>(ctrl)] < 0.0f);
		for (uint32_t i = V; i < V_pad; ++i)
			CHECK(std::isinf(logits[i]) && logits[i] < 0.0f);

		logits.assign(V_pad, 0.0f);
		whisper_apply_logit_rules(lcfg, {}, /*timestamps_enabled=*/false, 50u, logits);
		for (int32_t ctrl : {29, 31, 32, 33, 34, 35, 36, 37, 38, 39})
			CHECK(std::isinf(logits[static_cast<size_t>(ctrl)]) &&
			      logits[static_cast<size_t>(ctrl)] < 0.0f);
		for (uint32_t i = 40u; i < V_pad; ++i)
			CHECK(std::isinf(logits[i]) && logits[i] < 0.0f);
		CHECK(std::isfinite(logits[20]));

		logits.assign(V_pad, 0.0f);
		whisper_apply_logit_rules(lcfg, {}, /*timestamps_enabled=*/true, UINT32_MAX,
		                          logits);
		CHECK(std::isfinite(logits[40]));
		CHECK(std::isfinite(logits[V - 1u]));
		CHECK(std::isinf(logits[V]) && logits[V] < 0.0f);
	}

	/* End-to-end WhisperEngine: auto language, prompt conditioning, temperature fallback, long-form 45s audio */
	auto scripted = std::make_unique<ScriptedWhisperBackend>();
	scripted->vocab_size_ = V;
	/* Window 0 (0..30s):
	 *   Attempt 0 (temp=0.0): highly repetitive text -> fails compression_ratio threshold
	 *   Attempt 1 (temp=0.2): clean segment [0.00..25.00] " hello world" + trailing <|25.00|> (triggers seek to 25.0s)
	 */
	ScriptedWhisperBackend::WindowScript w0;
	w0.lang_token = 33; /* <|fr|> */
	std::vector<int32_t> bad_rep;
	bad_rep.push_back(40); /* <|0.00|> */
	for (int i = 0; i < 40; ++i)
		bad_rep.push_back(20); /* " hello" x 40 */
	bad_rep.push_back(40 + 500);   /* <|10.00|> */
	bad_rep.push_back(30);         /* EOT */
	w0.attempts.push_back(bad_rep);
	w0.attempts.push_back({40, 20, 21, 40 + 1250, 40 + 1250,
	                       30}); /* <|0.00|> hello world <|25.00|> <|25.00|> EOT */

	/* Window 1 (25..45s): clean segment [0.00..5.00] " test again" */
	ScriptedWhisperBackend::WindowScript w1;
	w1.lang_token = 33;
	w1.attempts.push_back({40, 22, 23, 40 + 250, 30}); /* <|0.00|> test again <|5.00|> EOT */

	scripted->scripts.push_back(w0);
	scripted->scripts.push_back(w1);

	ScriptedWhisperBackend *raw_mock = scripted.get();
	WhisperEngine eng;
	const int eirc = eng.init(std::move(scripted), wcfg, tok, &err);
	CHECK(eirc == 0);
	if (eirc != 0)
		return;

	/* 45 seconds of silence/low-level PCM at 16 kHz */
	std::vector<float> pcm45(45u * 16000u, 0.001f);
	WhisperRequest opt{};
	opt.prompt = "Hello";
	std::string streamed;
	opt.on_text_delta = [&](std::string_view delta) {
		streamed.append(delta.data(), delta.size());
		return true;
	};

	WhisperResult res{};
	CHECK(eng.transcribe(pcm45.data(), pcm45.size(), opt, res, &err) == 0);
	CHECK(raw_mock->saw_lang_probe_);
	CHECK(res.language == "fr");
	CHECK(res.task == "transcribe");
	CHECK_NEAR(res.duration_sec, 45.0, 1e-3);
	CHECK(res.segments.size() == 2u);
	if (res.segments.size() == 2u) {
		CHECK_NEAR(res.segments[0].start_sec, 0.0, 1e-3);
		CHECK_NEAR(res.segments[0].end_sec, 25.0, 1e-3);
		CHECK(res.segments[0].temperature > 0.0f); /* fell back from temp=0.0 */
		CHECK_NEAR(res.segments[1].start_sec, 25.0, 1e-3);
		CHECK_NEAR(res.segments[1].end_sec, 30.0, 1e-3);
	}
	CHECK(res.text.find("hello world") != std::string::npos);
	CHECK(res.text.find("test again") != std::string::npos);
	CHECK(streamed.find("hello world") != std::string::npos);
	/* Verify <|startofprev|> was included in initial prompt */
	CHECK(!raw_mock->recorded_prompts.empty() && raw_mock->recorded_prompts[0][0] == 37);

	/* Formatters */
	const std::string js = whisper_format_json(res);
	JsonValue jval;
	CHECK(json_parse(js, jval, &err) == 0 && jval.find("text") != nullptr);

	const std::string vj = whisper_format_verbose_json(res);
	JsonValue vjval;
	CHECK(json_parse(vj, vjval, &err) == 0);
	CHECK(vjval.find("segments") != nullptr && vjval["segments"].as_array().size() == 2u);
	CHECK(vjval["language"].as_string() == "fr");

	const std::string srt = whisper_format_srt(res);
	CHECK(srt.find("00:00:00,000 --> 00:00:25,000") != std::string::npos);
	CHECK(srt.find("00:00:25,000 --> 00:00:30,000") != std::string::npos);

	const std::string vtt = whisper_format_vtt(res);
	CHECK(vtt.rfind("WEBVTT\n\n", 0u) == 0u);
	CHECK(vtt.find("00:00:00.000 --> 00:00:25.000") != std::string::npos);

	const std::string txt = whisper_format_text(res);
	CHECK(txt == res.text + "\n");

	/* Streaming cancellation -> -ECANCELED */
	raw_mock->encode_calls = 0;
	raw_mock->window_idx_ = 0u;
	WhisperRequest cancel_opt{};
	cancel_opt.language = "en";
	cancel_opt.on_text_delta = [&](std::string_view) { return false; };
	WhisperResult cancel_res{};
	CHECK(eng.transcribe(pcm45.data(), 16000u, cancel_opt, cancel_res, &err) == -ECANCELED);

	/* Clean single-timestamp ending in Window 0 advances full 30.0s (no seek back to 5.0s) */
	{
		auto sb = std::make_unique<ScriptedWhisperBackend>();
		sb->vocab_size_ = V;
		ScriptedWhisperBackend::WindowScript sw0;
		sw0.attempts.push_back({40, 20, 40 + 250, 30}); /* <|0.00|> hello <|5.00|> EOT */
		ScriptedWhisperBackend::WindowScript sw1;
		sw1.attempts.push_back({40, 21, 40 + 100, 30}); /* <|0.00|> world <|2.00|> EOT */
		sb->scripts = {sw0, sw1};

		WhisperEngine e2;
		CHECK(e2.init(std::move(sb), wcfg, tok, &err) == 0);
		WhisperRequest r2{};
		r2.language = "en";
		r2.temperature_fallback = false;
		WhisperResult out2{};
		CHECK(e2.transcribe(pcm45.data(), pcm45.size(), r2, out2, &err) == 0);
		CHECK(out2.segments.size() == 2u);
		if (out2.segments.size() == 2u) {
			CHECK_NEAR(out2.segments[0].start_sec, 0.0, 1e-3);
			CHECK_NEAR(out2.segments[0].end_sec, 5.0, 1e-3);
			CHECK_NEAR(out2.segments[1].start_sec, 30.0, 1e-3);
			CHECK_NEAR(out2.segments[1].end_sec, 32.0, 1e-3);
			CHECK(out2.segments[1].seek == 3000u);
		}
	}

	/* Unclosed trailing segment on seek: neither leaked to prev_tokens nor duplicated in on_text_delta */
	{
		auto sb = std::make_unique<ScriptedWhisperBackend>();
		sb->vocab_size_ = V;
		ScriptedWhisperBackend::WindowScript sw0;
		/* Window 0 commits [0.00..25.00] " hello" and leaves unclosed <|25.00|> " world" */
		sw0.attempts.push_back({40, 20, 40 + 1250, 40 + 1250, 21, 30});
		ScriptedWhisperBackend::WindowScript sw1;
		/* Window 1 starts at 25.0s and commits " world" */
		sw1.attempts.push_back({40, 21, 40 + 250, 30});
		sb->scripts = {sw0, sw1};
		ScriptedWhisperBackend *raw_sb = sb.get();

		WhisperEngine e3;
		CHECK(e3.init(std::move(sb), wcfg, tok, &err) == 0);
		std::string deltas;
		WhisperRequest r3{};
		r3.language = "en";
		r3.temperature_fallback = false;
		r3.on_text_delta = [&](std::string_view d) {
			deltas.append(d.data(), d.size());
			return true;
		};
		WhisperResult out3{};
		CHECK(e3.transcribe(pcm45.data(), pcm45.size(), r3, out3, &err) == 0);
		CHECK(out3.text == "hello world");
		CHECK(deltas == " hello world");
		CHECK(raw_sb->recorded_prompts.size() == 2u);
		if (raw_sb->recorded_prompts.size() == 2u) {
			const auto &p1 = raw_sb->recorded_prompts[1];
			CHECK(p1[0] == 37); /* <|startofprev|> */
			CHECK(std::find(p1.begin(), p1.end(), 20) != p1.end());
			CHECK(std::find(p1.begin(), p1.end(), 21) == p1.end());
		}
	}

	/* chosen.temp >= 0.5f clears prev_tokens; small max_target_positions < 32 avoids underflow */
	{
		auto sb = std::make_unique<ScriptedWhisperBackend>();
		sb->vocab_size_ = V;
		/* Window 0 (0..30s): succeeds at temp=0.0 -> puts token 20 in prev_tokens */
		ScriptedWhisperBackend::WindowScript sw0;
		sw0.attempts.push_back({40, 20, 40 + 1250, 40 + 1250, 30});
		/* Window 1 (25..55s): temp 0.0, 0.2, 0.4 repeat token 20 -> fallback to temp=0.6 */
		ScriptedWhisperBackend::WindowScript sw1;
		sw1.attempts.push_back(bad_rep);
		sw1.attempts.push_back(bad_rep);
		sw1.attempts.push_back(bad_rep);
		sw1.attempts.push_back({40, 21, 40 + 1250, 40 + 1250, 30});
		/* Window 2 (50..70s): should NOT have <|startofprev|> because Window 1 used temp=0.6 >= 0.5 */
		ScriptedWhisperBackend::WindowScript sw2;
		sw2.attempts.push_back({40, 22, 40 + 100, 30});
		sb->scripts = {sw0, sw1, sw2};
		ScriptedWhisperBackend *raw_sb = sb.get();

		WhisperEngine e4;
		CHECK(e4.init(std::move(sb), wcfg, tok, &err) == 0);
		std::vector<float> pcm70(70u * 16000u, 0.001f);
		WhisperRequest r4{};
		r4.language = "en";
		WhisperResult out4{};
		CHECK(e4.transcribe(pcm70.data(), pcm70.size(), r4, out4, &err) == 0);
		CHECK(raw_sb->recorded_prompts.size() == 6u);
		if (raw_sb->recorded_prompts.size() == 6u) {
			CHECK(raw_sb->recorded_prompts[1][0] == 37);
			CHECK(raw_sb->recorded_prompts.back()[0] == 31); /* no <|startofprev|> */
		}

		/* Small max_target_positions < 32 with prompt (half <= 16 -> max_prev == 0, no underflow) */
		WhisperConfig small_tgt = wcfg;
		small_tgt.max_target_positions = 16u;
		auto sb_small = std::make_unique<ScriptedWhisperBackend>();
		sb_small->vocab_size_ = V;
		sb_small->scripts = {sw2};
		WhisperEngine e5;
		CHECK(e5.init(std::move(sb_small), small_tgt, tok, &err) == 0);
		WhisperRequest r5{};
		r5.language = "en";
		r5.prompt = "Hello";
		r5.temperature_fallback = false;
		WhisperResult out5{};
		CHECK(e5.transcribe(pcm45.data(), 16000u, r5, out5, &err) == 0);
	}

	/* EOS logprob is included in avg_logprob */
	{
		class EosLogprobBackend final : public WhisperBackend
		{
		public:
			uint32_t V_ = 0u;
			int step_ = 0;
			const char *name() const override
			{
				return "eos-lp";
			}
			size_t memory_bytes() const override
			{
				return 0u;
			}
			void unload() override {}
			int init(const ModelStore &, const WhisperConfig &cfg,
			         std::string *) override
			{
				V_ = cfg.vocab_size;
				return 0;
			}
			int encode_mel(const float *, uint32_t, uint32_t, std::string *) override
			{
				return 0;
			}
			void reset_decoder_kv() override
			{
				step_ = 0;
			}
			int decode_tokens(const int32_t *, uint32_t, uint32_t,
			                  std::vector<float> &logits_out, std::string *) override
			{
				logits_out.assign(V_, -40.0f);
				if (step_ == 0) {
					logits_out[40] = 12.0f; /* <|0.00|> */
				} else if (step_ == 1) {
					logits_out[20] = 12.0f; /* " hello" */
				} else {
					/* At EOS step: EOS=1.0, competitor=0.0 -> logprob = -log(1 + e^-1) = -0.3132617 */
					logits_out[30] = 1.0f;
					logits_out[21] = 0.0f;
				}
				step_++;
				return 0;
			}
		};
		auto eb = std::make_unique<EosLogprobBackend>();
		eb->V_ = V;
		WhisperEngine e6;
		CHECK(e6.init(std::move(eb), wcfg, tok, &err) == 0);
		WhisperRequest r6{};
		r6.language = "en";
		r6.temperature_fallback = false;
		WhisperResult out6{};
		CHECK(e6.transcribe(pcm45.data(), 16000u, r6, out6, &err) == 0);
		CHECK(out6.segments.size() == 1u);
		if (out6.segments.size() == 1u) {
			const double expected_avg = -std::log1p(std::exp(-1.0)) / 3.0;
			CHECK_NEAR(out6.segments[0].avg_logprob, expected_avg, 1e-4);
		}
	}
}

} /* namespace */

int main()
{
	test_whisper_config_and_sidecars();
	test_whisper_tensor_name_mapping();
	test_tokenizer_vocab_merges_fallback();
	test_slaney_mel_and_log_mel();
	test_http_multipart_parser();
	test_whisper_cpu_hf_and_mlx_checkpoints();
	test_whisper_engine_decode_rules_heuristics_and_formats();

	if (g_failures == 0) {
		std::printf("PASS test_engine_whisper_cpu (all checks passed)\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL test_engine_whisper_cpu (%d failures)\n", g_failures);
	return 1;
}
