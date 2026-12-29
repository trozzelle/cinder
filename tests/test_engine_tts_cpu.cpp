/*
 * Cinder: tests/test_engine_tts_cpu.cpp
 *
 * Offline CPU + ASan/UBSan test suite for Qwen3-TTS PR 1:
 *   - Qwen3TtsConfig parsing (0.6B CustomVoice, 1.7B VoiceDesign, sidecars) & validation
 *   - Voice alias resolution & ISO-639-1 language normalization
 *   - ADR 0002 ModelStore loading (HF BF16, HF F32 w/ small_to_mtp_projection, MLX 4-bit affine)
 *   - CpuTtsBackend exactness (Talker KV parity & reset, CodePredictor 3-group determinism &
 *     reset isolation across 0.6B/1.7B, 12 Hz decoder finite [-1, 1], causal invariance, -EINVAL)
 *   - Qwen3TtsEngine end-to-end (CustomVoice, VoiceDesign, Base +/- speaker_embedding & icl_ref,
 *     seeded determinism, streaming vs batch parity, cancellation, invalid input rejections)
 *   - AudioWsola time-scaling (1.0x bypass + NaN/Inf clamping, 0.5x/2.0x 440 Hz pitch preservation,
 *     streaming chunked smoothness) & audio_encode_pcm (WAV header, S16LE clamping, rejections)
 */
#include "base/audio_encode_pcm.h"
#include "modalities/audio/audio_wsola.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "modalities/tts/qwen3/qwen3_tts_model.h"
#include "text/tokenizer.h"
#include "modalities/tts/core/tts_backend.h"
#include "core/tts_config.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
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
		std::string tmpl = std::string("/tmp/cinder_tts_") + tag + "_XXXXXX";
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

uint16_t float_to_f16(float f)
{
	uint32_t x = 0u;
	std::memcpy(&x, &f, 4u);
	const uint32_t sign = (x >> 16u) & 0x8000u;
	const int32_t exp = static_cast<int32_t>((x >> 23u) & 0xffu) - 127 + 15;
	const uint32_t mant = x & 0x7fffffu;
	if (exp <= 0)
		return static_cast<uint16_t>(sign);
	if (exp >= 31)
		return static_cast<uint16_t>(sign | 0x7c00u);
	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

uint16_t float_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	if ((u & 0x7fffffffu) > 0x7f800000u)
		return static_cast<uint16_t>((u >> 16u) | 0x0040u);
	const uint32_t lsb = (u >> 16u) & 1u;
	u += 0x7fffu + lsb;
	return static_cast<uint16_t>(u >> 16u);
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

std::vector<uint8_t> bf16_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
	for (size_t i = 0u; i < v.size(); ++i) {
		const uint16_t h = float_to_bf16(v[i]);
		std::memcpy(out.data() + i * 2u, &h, 2u);
	}
	return out;
}

/* Pack an [rows, cols] float matrix into MLX 4-bit or 8-bit affine. */
void add_mlx_affine_linear(std::vector<SafetensorsEntry> &entries, const std::string &prefix,
                           uint32_t rows, uint32_t cols, const std::vector<float> &mat,
                           uint32_t bits, uint32_t group_size)
{
	const uint32_t pack = 32u / bits;
	const uint32_t qmax = (1u << bits) - 1u;
	const uint32_t n_words = cols / pack;
	const uint32_t n_groups = cols / group_size;
	std::vector<uint32_t> qwords(static_cast<size_t>(rows) * n_words, 0u);
	std::vector<float> scales(static_cast<size_t>(rows) * n_groups, 1.0f);
	std::vector<float> biases(static_cast<size_t>(rows) * n_groups, 0.0f);

	for (uint32_t r = 0u; r < rows; ++r) {
		for (uint32_t g = 0u; g < n_groups; ++g) {
			const float *src =
				mat.data() + static_cast<size_t>(r) * cols + g * group_size;
			float mn = src[0];
			float mx = src[0];
			for (uint32_t i = 1u; i < group_size; ++i) {
				mn = std::min(mn, src[i]);
				mx = std::max(mx, src[i]);
			}
			float sc = (mx - mn) / static_cast<float>(qmax);
			if (sc < 1e-6f)
				sc = 1e-4f;
			scales[static_cast<size_t>(r) * n_groups + g] = sc;
			biases[static_cast<size_t>(r) * n_groups + g] = mn;
			for (uint32_t i = 0u; i < group_size; ++i) {
				const int q = std::clamp(
					static_cast<int>(std::lround((src[i] - mn) / sc)), 0,
					static_cast<int>(qmax));
				const uint32_t col = g * group_size + i;
				qwords[static_cast<size_t>(r) * n_words + (col / pack)] |=
					(static_cast<uint32_t>(q) << ((col % pack) * bits));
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

std::vector<float> det_pos_vec(size_t n, uint32_t seed, float lo, float hi)
{
	std::vector<float> v(n, lo);
	uint32_t x = seed * 2246822519u + 31u;
	for (size_t i = 0u; i < n; ++i) {
		x ^= x << 13u;
		x ^= x >> 17u;
		x ^= x << 5u;
		const float u = static_cast<float>(x & 0xffffu) / 65535.0f;
		v[i] = lo + u * (hi - lo);
	}
	return v;
}

/* Build a minimal GPT-2 ByteLevel BPE tokenizer covering printable ASCII, space, and newline. */
void write_tts_vocab_files(const std::filesystem::path &dir, uint32_t text_vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	int32_t id = 0;
	for (int ch = '!'; ch <= '~'; ++ch) {
		std::string s(1u, static_cast<char>(ch));
		vocab[s] = static_cast<int64_t>(id++);
	}
	/* ByteLevel BPE symbols: ' ' (0x20) -> U+0120 (Ġ), '\n' (0x0A) -> U+010A (Ċ) */
	vocab["\xc4\xa0"] = static_cast<int64_t>(id++);
	vocab["\xc4\x8a"] = static_cast<int64_t>(id++);
	write_text_file(dir / "vocab.json", json_stringify(vocab));
	write_text_file(dir / "merges.txt", "#version: 0.2\nh e\nl o\n");

	JsonValue added = JsonValue::make_object();
	added["<|im_start|>"] = static_cast<int64_t>(100);
	added["<|im_end|>"] = static_cast<int64_t>(101);
	added["assistant"] = static_cast<int64_t>(102);
	added["<|tts_bos|>"] = static_cast<int64_t>(103);
	added["<|tts_eos|>"] = static_cast<int64_t>(104);
	added["<|tts_pad|>"] = static_cast<int64_t>(105);
	write_text_file(dir / "added_tokens.json", json_stringify(added));
	CHECK(text_vocab_size >= 106u);
}

enum class TtsCkptDtype : uint8_t {
	F32 = 0,
	BF16 = 1,
	MlxQ4 = 2,
	MlxQ8 = 3,
};

struct SyntheticTtsSpec {
	std::string mode_str = "custom_voice";
	std::string model_size = "0b6";
	TtsCkptDtype dtype = TtsCkptDtype::BF16;

	/* Talker */
	uint32_t hidden = 32u;
	uint32_t text_hidden = 32u;
	uint32_t ffn = 64u;
	uint32_t talker_layers = 2u;
	uint32_t q_heads = 2u;
	uint32_t kv_heads = 1u;
	uint32_t head_dim = 16u;
	uint32_t vocab_size = 1064u;
	uint32_t text_vocab_size = 128u;
	uint32_t max_pos = 128u;

	/* CodePredictor */
	uint32_t cp_hidden = 32u;
	uint32_t cp_ffn = 64u;
	uint32_t cp_layers = 2u;
	uint32_t cp_q_heads = 2u;
	uint32_t cp_kv_heads = 1u;
	uint32_t cp_head_dim = 16u;
	uint32_t cp_vocab_size = 32u;
	uint32_t num_code_groups = 4u;

	/* Speech Tokenizer 12 Hz Decoder */
	uint32_t dec_codebook_dim = 16u;
	uint32_t dec_codebook_size = 40u;
	uint32_t dec_latent_dim = 16u;
	uint32_t dec_decoder_dim = 32u;
	uint32_t dec_hidden = 16u;
	uint32_t dec_ffn = 32u;
	uint32_t dec_layers = 2u;
	uint32_t dec_q_heads = 2u;
	uint32_t dec_kv_heads = 2u;
	uint32_t dec_head_dim = 8u;
	uint32_t dec_sliding_window = 4u;
	std::vector<uint32_t> upsampling_ratios = {2u};
	std::vector<uint32_t> upsample_rates = {2u, 2u};
	uint32_t decode_upsample_rate = 8u;
	uint32_t output_sample_rate = 24000u;

	/* Generation */
	uint32_t max_new_tokens = 14u;
	bool zero_eos_head_row = true;
};

void write_synthetic_tts_checkpoint(const std::filesystem::path &dir, const SyntheticTtsSpec &sp)
{
	std::filesystem::create_directories(dir / "speech_tokenizer");
	write_tts_vocab_files(dir, sp.text_vocab_size);

	/* 1. Root config.json */
	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3_tts";
	cfg["tts_model_type"] = sp.mode_str;
	cfg["tts_model_size"] = sp.model_size;
	cfg["im_start_token_id"] = static_cast<int64_t>(100);
	cfg["im_end_token_id"] = static_cast<int64_t>(101);
	cfg["assistant_token_id"] = static_cast<int64_t>(102);
	cfg["tts_bos_token_id"] = static_cast<int64_t>(103);
	cfg["tts_eos_token_id"] = static_cast<int64_t>(104);
	cfg["tts_pad_token_id"] = static_cast<int64_t>(105);

	if (sp.dtype == TtsCkptDtype::MlxQ4 || sp.dtype == TtsCkptDtype::MlxQ8) {
		JsonValue q = JsonValue::make_object();
		q["group_size"] = static_cast<int64_t>(sp.dtype == TtsCkptDtype::MlxQ8 ? 64 : 32);
		q["bits"] = static_cast<int64_t>(sp.dtype == TtsCkptDtype::MlxQ8 ? 8 : 4);
		q["mode"] = "affine";
		cfg["quantization"] = std::move(q);
	}

	JsonValue tk = JsonValue::make_object();
	tk["hidden_size"] = static_cast<int64_t>(sp.hidden);
	tk["text_hidden_size"] = static_cast<int64_t>(sp.text_hidden);
	tk["intermediate_size"] = static_cast<int64_t>(sp.ffn);
	tk["num_hidden_layers"] = static_cast<int64_t>(sp.talker_layers);
	tk["num_attention_heads"] = static_cast<int64_t>(sp.q_heads);
	tk["num_key_value_heads"] = static_cast<int64_t>(sp.kv_heads);
	tk["head_dim"] = static_cast<int64_t>(sp.head_dim);
	tk["vocab_size"] = static_cast<int64_t>(sp.vocab_size);
	tk["text_vocab_size"] = static_cast<int64_t>(sp.text_vocab_size);
	tk["max_position_embeddings"] = static_cast<int64_t>(sp.max_pos);
	tk["num_code_groups"] = static_cast<int64_t>(sp.num_code_groups);
	tk["rms_norm_eps"] = 1e-6;
	tk["rope_theta"] = 1000000.0;

	JsonValue rs = JsonValue::make_object();
	rs["interleaved"] = true;
	JsonValue msec = JsonValue::make_array();
	msec.push_back(JsonValue(static_cast<int64_t>(4)));
	msec.push_back(JsonValue(static_cast<int64_t>(2)));
	msec.push_back(JsonValue(static_cast<int64_t>(2)));
	rs["mrope_section"] = std::move(msec);
	tk["rope_scaling"] = std::move(rs);

	tk["codec_pad_id"] = static_cast<int64_t>(40);
	tk["codec_bos_id"] = static_cast<int64_t>(41);
	tk["codec_eos_token_id"] = static_cast<int64_t>(42);
	tk["codec_think_id"] = static_cast<int64_t>(43);
	tk["codec_nothink_id"] = static_cast<int64_t>(44);
	tk["codec_think_bos_id"] = static_cast<int64_t>(45);
	tk["codec_think_eos_id"] = static_cast<int64_t>(46);

	if (sp.mode_str == "custom_voice") {
		JsonValue spk = JsonValue::make_object();
		spk["Vivian"] = static_cast<int64_t>(50);
		spk["Ryan"] = static_cast<int64_t>(51);
		spk["Serena"] = static_cast<int64_t>(52);
		spk["Uncle_Fu"] = static_cast<int64_t>(53);
		spk["Aiden"] = static_cast<int64_t>(54);
		spk["Ono_Anna"] = static_cast<int64_t>(55);
		spk["Dylan"] = static_cast<int64_t>(56);
		spk["Sohee"] = static_cast<int64_t>(57);
		spk["Eric"] = static_cast<int64_t>(58);
		tk["spk_id"] = std::move(spk);
		JsonValue dial = JsonValue::make_object();
		dial["Eric"] = "Sichuan";
		tk["spk_is_dialect"] = std::move(dial);
	} else {
		tk["spk_id"] = JsonValue::make_object();
	}

	JsonValue lang = JsonValue::make_object();
	lang["English"] = static_cast<int64_t>(60);
	lang["Chinese"] = static_cast<int64_t>(61);
	lang["Japanese"] = static_cast<int64_t>(62);
	lang["Korean"] = static_cast<int64_t>(63);
	lang["German"] = static_cast<int64_t>(64);
	lang["French"] = static_cast<int64_t>(65);
	lang["Spanish"] = static_cast<int64_t>(66);
	lang["Italian"] = static_cast<int64_t>(67);
	lang["Portuguese"] = static_cast<int64_t>(68);
	lang["Russian"] = static_cast<int64_t>(69);
	lang["Sichuan"] = static_cast<int64_t>(70);
	tk["codec_language_id"] = std::move(lang);

	JsonValue cp = JsonValue::make_object();
	cp["hidden_size"] = static_cast<int64_t>(sp.cp_hidden);
	cp["intermediate_size"] = static_cast<int64_t>(sp.cp_ffn);
	cp["num_hidden_layers"] = static_cast<int64_t>(sp.cp_layers);
	cp["num_attention_heads"] = static_cast<int64_t>(sp.cp_q_heads);
	cp["num_key_value_heads"] = static_cast<int64_t>(sp.cp_kv_heads);
	cp["head_dim"] = static_cast<int64_t>(sp.cp_head_dim);
	cp["vocab_size"] = static_cast<int64_t>(sp.cp_vocab_size);
	cp["num_code_groups"] = static_cast<int64_t>(sp.num_code_groups);
	cp["rms_norm_eps"] = 1e-6;
	cp["rope_theta"] = 1000000.0;
	tk["code_predictor_config"] = std::move(cp);
	cfg["talker_config"] = std::move(tk);
	write_text_file(dir / "config.json", json_stringify(cfg));

	/* 2. generation_config.json */
	JsonValue gen = JsonValue::make_object();
	gen["temperature"] = 0.9;
	gen["top_p"] = 1.0;
	gen["top_k"] = static_cast<int64_t>(20);
	gen["repetition_penalty"] = 1.05;
	gen["subtalker_temperature"] = 0.9;
	gen["subtalker_top_p"] = 1.0;
	gen["subtalker_top_k"] = static_cast<int64_t>(20);
	gen["max_new_tokens"] = static_cast<int64_t>(sp.max_new_tokens);
	write_text_file(dir / "generation_config.json", json_stringify(gen));

	/* 3. speech_tokenizer/config.json */
	JsonValue sc = JsonValue::make_object();
	sc["output_sample_rate"] = static_cast<int64_t>(sp.output_sample_rate);
	sc["decode_upsample_rate"] = static_cast<int64_t>(sp.decode_upsample_rate);
	JsonValue dc = JsonValue::make_object();
	dc["codebook_dim"] = static_cast<int64_t>(sp.dec_codebook_dim);
	dc["codebook_size"] = static_cast<int64_t>(sp.dec_codebook_size);
	dc["latent_dim"] = static_cast<int64_t>(sp.dec_latent_dim);
	dc["decoder_dim"] = static_cast<int64_t>(sp.dec_decoder_dim);
	dc["hidden_size"] = static_cast<int64_t>(sp.dec_hidden);
	dc["intermediate_size"] = static_cast<int64_t>(sp.dec_ffn);
	dc["num_hidden_layers"] = static_cast<int64_t>(sp.dec_layers);
	dc["num_attention_heads"] = static_cast<int64_t>(sp.dec_q_heads);
	dc["num_key_value_heads"] = static_cast<int64_t>(sp.dec_kv_heads);
	dc["head_dim"] = static_cast<int64_t>(sp.dec_head_dim);
	dc["sliding_window"] = static_cast<int64_t>(sp.dec_sliding_window);
	dc["rms_norm_eps"] = 1e-5;
	dc["rope_theta"] = 10000.0;
	JsonValue urat = JsonValue::make_array();
	for (uint32_t r : sp.upsampling_ratios)
		urat.push_back(JsonValue(static_cast<int64_t>(r)));
	dc["upsampling_ratios"] = std::move(urat);
	JsonValue ur = JsonValue::make_array();
	for (uint32_t r : sp.upsample_rates)
		ur.push_back(JsonValue(static_cast<int64_t>(r)));
	dc["upsample_rates"] = std::move(ur);
	sc["decoder_config"] = std::move(dc);
	write_text_file(dir / "speech_tokenizer" / "config.json", json_stringify(sc));

	/* 4. talker.* model.safetensors */
	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 101u;

	auto add_float_tensor = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                            const std::vector<float> &vals) {
		if (sp.dtype == TtsCkptDtype::BF16) {
			entries.push_back(SafetensorsEntry{name, "BF16", shape, bf16_bytes(vals)});
		} else if (sp.dtype == TtsCkptDtype::MlxQ4) {
			entries.push_back(SafetensorsEntry{name, "F16", shape, f16_bytes(vals)});
		} else {
			entries.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
		}
	};

	auto add_2d_weight = [&](const std::string &prefix, uint32_t rows, uint32_t cols,
	                         const std::vector<float> &vals) {
		if (sp.dtype == TtsCkptDtype::MlxQ4 && (cols % 32u == 0u)) {
			add_mlx_affine_linear(entries, prefix, rows, cols, vals, 4u, 32u);
		} else if (sp.dtype == TtsCkptDtype::MlxQ8 && (cols % 64u == 0u)) {
			add_mlx_affine_linear(entries, prefix, rows, cols, vals, 8u, 64u);
		} else {
			add_float_tensor(prefix + ".weight", {rows, cols}, vals);
		}
	};

	auto add_linear = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d, bool bias) {
		add_2d_weight(prefix, out_d, in_d,
		              det_vec(static_cast<size_t>(out_d) * in_d, seed++, 0.05f));
		if (bias) {
			add_float_tensor(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
		}
	};

	add_2d_weight(
		"talker.model.text_embedding", sp.text_vocab_size, sp.text_hidden,
		det_vec(static_cast<size_t>(sp.text_vocab_size) * sp.text_hidden, seed++, 0.05f));
	add_linear("talker.text_projection.linear_fc1", sp.text_hidden, sp.text_hidden, true);
	add_linear("talker.text_projection.linear_fc2", sp.hidden, sp.text_hidden, true);
	add_2d_weight("talker.model.codec_embedding", sp.vocab_size, sp.hidden,
	              det_vec(static_cast<size_t>(sp.vocab_size) * sp.hidden, seed++, 0.05f));

	for (uint32_t g = 0u; g < sp.num_code_groups - 1u; ++g) {
		const std::string p =
			"talker.code_predictor.model.codec_embedding." + std::to_string(g);
		add_2d_weight(
			p, sp.cp_vocab_size, sp.hidden,
			det_vec(static_cast<size_t>(sp.cp_vocab_size) * sp.hidden, seed++, 0.05f));
	}

	const uint32_t t_qdim = sp.q_heads * sp.head_dim;
	const uint32_t t_kvdim = sp.kv_heads * sp.head_dim;
	for (uint32_t l = 0u; l < sp.talker_layers; ++l) {
		const std::string p = "talker.model.layers." + std::to_string(l) + ".";
		add_float_tensor(p + "input_layernorm.weight", {sp.hidden},
		                 det_pos_vec(sp.hidden, seed++, 0.8f, 1.2f));
		add_float_tensor(p + "post_attention_layernorm.weight", {sp.hidden},
		                 det_pos_vec(sp.hidden, seed++, 0.8f, 1.2f));
		add_float_tensor(p + "self_attn.q_norm.weight", {sp.head_dim},
		                 det_pos_vec(sp.head_dim, seed++, 0.8f, 1.2f));
		add_float_tensor(p + "self_attn.k_norm.weight", {sp.head_dim},
		                 det_pos_vec(sp.head_dim, seed++, 0.8f, 1.2f));
		add_linear(p + "self_attn.q_proj", t_qdim, sp.hidden, false);
		add_linear(p + "self_attn.k_proj", t_kvdim, sp.hidden, false);
		add_linear(p + "self_attn.v_proj", t_kvdim, sp.hidden, false);
		add_linear(p + "self_attn.o_proj", sp.hidden, t_qdim, false);
		add_linear(p + "mlp.gate_proj", sp.ffn, sp.hidden, false);
		add_linear(p + "mlp.up_proj", sp.ffn, sp.hidden, false);
		add_linear(p + "mlp.down_proj", sp.hidden, sp.ffn, false);
	}
	add_float_tensor("talker.model.norm.weight", {sp.hidden},
	                 det_pos_vec(sp.hidden, seed++, 0.8f, 1.2f));

	{
		auto head_w =
			det_vec(static_cast<size_t>(sp.vocab_size) * sp.hidden, seed++, 0.08f);
		if (sp.zero_eos_head_row) {
			std::fill_n(head_w.begin() + static_cast<size_t>(42u) * sp.hidden,
			            sp.hidden, 0.0f);
		}
		add_2d_weight("talker.codec_head", sp.vocab_size, sp.hidden, head_w);
	}

	if (sp.hidden != sp.cp_hidden) {
		add_linear("talker.code_predictor.small_to_mtp_projection", sp.cp_hidden, sp.hidden,
		           true);
	}

	const uint32_t cp_qdim = sp.cp_q_heads * sp.cp_head_dim;
	const uint32_t cp_kvdim = sp.cp_kv_heads * sp.cp_head_dim;
	for (uint32_t l = 0u; l < sp.cp_layers; ++l) {
		const std::string p =
			"talker.code_predictor.model.layers." + std::to_string(l) + ".";
		add_float_tensor(p + "input_layernorm.weight", {sp.cp_hidden},
		                 det_pos_vec(sp.cp_hidden, seed++, 0.8f, 1.2f));
		add_float_tensor(p + "post_attention_layernorm.weight", {sp.cp_hidden},
		                 det_pos_vec(sp.cp_hidden, seed++, 0.8f, 1.2f));
		add_float_tensor(p + "self_attn.q_norm.weight", {sp.cp_head_dim},
		                 det_pos_vec(sp.cp_head_dim, seed++, 0.8f, 1.2f));
		add_float_tensor(p + "self_attn.k_norm.weight", {sp.cp_head_dim},
		                 det_pos_vec(sp.cp_head_dim, seed++, 0.8f, 1.2f));
		add_linear(p + "self_attn.q_proj", cp_qdim, sp.cp_hidden, false);
		add_linear(p + "self_attn.k_proj", cp_kvdim, sp.cp_hidden, false);
		add_linear(p + "self_attn.v_proj", cp_kvdim, sp.cp_hidden, false);
		add_linear(p + "self_attn.o_proj", sp.cp_hidden, cp_qdim, false);
		add_linear(p + "mlp.gate_proj", sp.cp_ffn, sp.cp_hidden, false);
		add_linear(p + "mlp.up_proj", sp.cp_ffn, sp.cp_hidden, false);
		add_linear(p + "mlp.down_proj", sp.cp_hidden, sp.cp_ffn, false);
	}
	add_float_tensor("talker.code_predictor.model.norm.weight", {sp.cp_hidden},
	                 det_pos_vec(sp.cp_hidden, seed++, 0.8f, 1.2f));
	for (uint32_t g = 0u; g < sp.num_code_groups - 1u; ++g) {
		add_linear("talker.code_predictor.lm_head." + std::to_string(g), sp.cp_vocab_size,
		           sp.cp_hidden, false);
	}
	write_safetensors_file(dir / "model.safetensors", entries);

	/* 5. speech_tokenizer/model.safetensors (F32, or BF16 for BF16 checkpoint) */
	std::vector<SafetensorsEntry> dec_entries;
	const bool dec_bf16 = (sp.dtype == TtsCkptDtype::BF16);
	auto add_dec_t = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                     const std::vector<float> &vals) {
		if (dec_bf16) {
			dec_entries.push_back(
				SafetensorsEntry{name, "BF16", shape, bf16_bytes(vals)});
		} else {
			dec_entries.push_back(
				SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
		}
	};
	auto add_dec_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                       bool bias) {
		add_dec_t(prefix + ".weight", {out_d, in_d},
		          det_vec(static_cast<size_t>(out_d) * in_d, seed++, 0.04f));
		if (bias)
			add_dec_t(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};
	auto add_dec_conv1d = [&](const std::string &prefix, uint32_t out_c, uint32_t in_c_grp,
	                          uint32_t k) {
		add_dec_t(prefix + ".weight", {out_c, in_c_grp, k},
		          det_vec(static_cast<size_t>(out_c) * in_c_grp * k, seed++, 0.04f));
		add_dec_t(prefix + ".bias", {out_c}, det_vec(out_c, seed++, 0.01f));
	};
	auto add_dec_conv_t = [&](const std::string &prefix, uint32_t in_c, uint32_t out_c,
	                          uint32_t k) {
		add_dec_t(prefix + ".weight", {in_c, out_c, k},
		          det_vec(static_cast<size_t>(in_c) * out_c * k, seed++, 0.04f));
		add_dec_t(prefix + ".bias", {out_c}, det_vec(out_c, seed++, 0.01f));
	};
	auto add_dec_snake = [&](const std::string &prefix, uint32_t c) {
		add_dec_t(prefix + ".alpha", {c}, det_vec(c, seed++, 0.25f));
		add_dec_t(prefix + ".beta", {c}, det_vec(c, seed++, 0.25f));
	};

	const uint32_t vq_dim = sp.dec_codebook_dim / 2u;
	add_dec_t("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
	          {sp.dec_codebook_size, vq_dim},
	          det_vec(static_cast<size_t>(sp.dec_codebook_size) * vq_dim, seed++, 0.2f));
	add_dec_t("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage",
	          {sp.dec_codebook_size}, det_pos_vec(sp.dec_codebook_size, seed++, 1.0f, 3.0f));
	add_dec_t("decoder.quantizer.rvq_first.output_proj.weight",
	          {sp.dec_codebook_dim, vq_dim, 1u},
	          det_vec(static_cast<size_t>(sp.dec_codebook_dim) * vq_dim, seed++, 0.05f));

	for (uint32_t g = 0u; g < sp.num_code_groups - 1u; ++g) {
		const std::string p =
			"decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.";
		add_dec_t(
			p + "embedding_sum", {sp.dec_codebook_size, vq_dim},
			det_vec(static_cast<size_t>(sp.dec_codebook_size) * vq_dim, seed++, 0.2f));
		add_dec_t(p + "cluster_usage", {sp.dec_codebook_size},
		          det_pos_vec(sp.dec_codebook_size, seed++, 1.0f, 3.0f));
	}
	add_dec_t("decoder.quantizer.rvq_rest.output_proj.weight",
	          {sp.dec_codebook_dim, vq_dim, 1u},
	          det_vec(static_cast<size_t>(sp.dec_codebook_dim) * vq_dim, seed++, 0.05f));

	add_dec_conv1d("decoder.pre_conv.conv", sp.dec_latent_dim, sp.dec_codebook_dim, 3u);

	add_dec_lin("decoder.pre_transformer.input_proj", sp.dec_hidden, sp.dec_latent_dim, true);
	add_dec_lin("decoder.pre_transformer.output_proj", sp.dec_latent_dim, sp.dec_hidden, true);
	add_dec_t("decoder.pre_transformer.norm.weight", {sp.dec_hidden},
	          det_pos_vec(sp.dec_hidden, seed++, 0.8f, 1.2f));

	const uint32_t pt_qdim = sp.dec_q_heads * sp.dec_head_dim;
	const uint32_t pt_kvdim = sp.dec_kv_heads * sp.dec_head_dim;
	for (uint32_t l = 0u; l < sp.dec_layers; ++l) {
		const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
		add_dec_t(p + "input_layernorm.weight", {sp.dec_hidden},
		          det_pos_vec(sp.dec_hidden, seed++, 0.8f, 1.2f));
		add_dec_t(p + "post_attention_layernorm.weight", {sp.dec_hidden},
		          det_pos_vec(sp.dec_hidden, seed++, 0.8f, 1.2f));
		add_dec_lin(p + "self_attn.q_proj", pt_qdim, sp.dec_hidden, false);
		add_dec_lin(p + "self_attn.k_proj", pt_kvdim, sp.dec_hidden, false);
		add_dec_lin(p + "self_attn.v_proj", pt_kvdim, sp.dec_hidden, false);
		add_dec_lin(p + "self_attn.o_proj", sp.dec_hidden, pt_qdim, false);
		add_dec_lin(p + "mlp.gate_proj", sp.dec_ffn, sp.dec_hidden, false);
		add_dec_lin(p + "mlp.up_proj", sp.dec_ffn, sp.dec_hidden, false);
		add_dec_lin(p + "mlp.down_proj", sp.dec_hidden, sp.dec_ffn, false);
		add_dec_t(p + "self_attn_layer_scale.scale", {sp.dec_hidden},
		          det_pos_vec(sp.dec_hidden, seed++, 0.4f, 0.9f));
		add_dec_t(p + "mlp_layer_scale.scale", {sp.dec_hidden},
		          det_pos_vec(sp.dec_hidden, seed++, 0.4f, 0.9f));
	}

	const uint32_t lat = sp.dec_latent_dim;
	for (size_t i = 0u; i < sp.upsampling_ratios.size(); ++i) {
		const std::string p = "decoder.upsample." + std::to_string(i) + ".";
		add_dec_conv_t(p + "0.conv", lat, lat, sp.upsampling_ratios[i]);
		add_dec_conv1d(p + "1.dwconv.conv", lat, 1u, 7u);
		add_dec_t(p + "1.norm.weight", {lat}, det_pos_vec(lat, seed++, 0.8f, 1.2f));
		add_dec_t(p + "1.norm.bias", {lat}, det_vec(lat, seed++, 0.02f));
		add_dec_lin(p + "1.pwconv1", lat * 4u, lat, true);
		add_dec_lin(p + "1.pwconv2", lat, lat * 4u, true);
		add_dec_t(p + "1.gamma", {lat}, det_pos_vec(lat, seed++, 0.5f, 1.0f));
	}

	add_dec_conv1d("decoder.decoder.0.conv", sp.dec_decoder_dim, lat, 7u);
	const size_t n_blocks = sp.upsample_rates.size();
	for (size_t b = 0u; b < n_blocks; ++b) {
		const uint32_t c_in = sp.dec_decoder_dim >> b;
		const uint32_t c_out = c_in >> 1;
		const uint32_t r = sp.upsample_rates[b];
		const std::string bp = "decoder.decoder." + std::to_string(b + 1u) + ".block.";
		add_dec_snake(bp + "0", c_in);
		add_dec_conv_t(bp + "1.conv", c_in, c_out, 2u * r);
		for (size_t u = 0u; u < 3u; ++u) {
			const std::string rp = bp + std::to_string(2u + u) + ".";
			add_dec_snake(rp + "act1", c_out);
			add_dec_conv1d(rp + "conv1.conv", c_out, c_out, 7u);
			add_dec_snake(rp + "act2", c_out);
			add_dec_conv1d(rp + "conv2.conv", c_out, c_out, 1u);
		}
	}
	const uint32_t out_dim = sp.dec_decoder_dim >> n_blocks;
	add_dec_snake("decoder.decoder." + std::to_string(1u + n_blocks), out_dim);
	add_dec_conv1d("decoder.decoder." + std::to_string(2u + n_blocks) + ".conv", 1u, out_dim,
	               7u);
	write_safetensors_file(dir / "speech_tokenizer" / "model.safetensors", dec_entries);
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return std::numeric_limits<double>::infinity();
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); ++i)
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	return m;
}

uint16_t read_u16_le(const uint8_t *p)
{
	return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const uint8_t *p)
{
	return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
	       (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

double goertzel_power(const float *x, size_t n, uint32_t sr, double freq_hz)
{
	constexpr double kTwoPi = 6.28318530717958647692;
	const double omega = kTwoPi * freq_hz / static_cast<double>(sr);
	const double coeff = 2.0 * std::cos(omega);
	double s_prev = 0.0;
	double s_prev2 = 0.0;
	for (size_t i = 0u; i < n; ++i) {
		const double s = static_cast<double>(x[i]) + coeff * s_prev - s_prev2;
		s_prev2 = s_prev;
		s_prev = s;
	}
	return s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2;
}

/* ---- 1. Config parsing, voice/language resolution, and validation ---- */
void test_config_parsing_and_validation()
{
	/* 0.6B CustomVoice config + generation_config + speech_tokenizer/config */
	TempDir dir06("cfg06");
	SyntheticTtsSpec sp06;
	sp06.mode_str = "custom_voice";
	sp06.model_size = "0b6";
	sp06.dtype = TtsCkptDtype::BF16;
	write_synthetic_tts_checkpoint(dir06.path, sp06);

	std::string raw_cfg;
	{
		std::ifstream f(dir06.path / "config.json");
		raw_cfg.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
	}
	JsonValue j06;
	std::string err;
	CHECK(json_parse(raw_cfg, j06, &err) == 0);
	ModelConfig mc06;
	CHECK(hf_parse_model_config_json(j06, mc06, &err) == 0);
	CHECK(mc06.arch == ArchKind::Qwen3Tts);
	CHECK(hf_parse_qwen3_tts_sidecars(dir06.path.string(), mc06.tts, &err) == 0);
	CHECK(mc06.tts.valid());
	CHECK(mc06.tts.is_custom_voice());
	CHECK(!mc06.tts.is_voice_design());
	CHECK(!mc06.tts.is_base());
	CHECK(mc06.tts.model_size == "0b6");
	CHECK(!mc06.tts.has_small_to_mtp_projection);
	CHECK(mc06.tts.hidden_size == 32u);
	CHECK(mc06.tts.cp_hidden_size == 32u);
	CHECK(mc06.tts.num_code_groups == 4u);
	CHECK(mc06.tts.decode_upsample_rate == 8u);
	CHECK(mc06.tts.output_sample_rate == 24000u);
	CHECK_NEAR(mc06.tts.default_temperature, 0.9, 1e-6);
	CHECK_NEAR(mc06.tts.default_repetition_penalty, 1.05, 1e-6);
	CHECK(mc06.tts.default_top_k == 20);
	CHECK(mc06.tts.default_max_new_tokens == 14u);
	CHECK_NEAR(mc06.tts.frame_rate_hz(), 3000.0, 1e-6);

	/* Voice alias resolution, case-insensitivity, trimming, default, unknown */
	std::string resolved;
	CHECK(mc06.tts.resolve_speaker_id("alloy", &resolved) == 50);
	CHECK(resolved == "vivian");
	CHECK(mc06.tts.resolve_speaker_id("  ECHO ", &resolved) == 51);
	CHECK(resolved == "ryan");
	CHECK(mc06.tts.resolve_speaker_id("Fable", &resolved) == 52);
	CHECK(resolved == "serena");
	CHECK(mc06.tts.resolve_speaker_id("onyx", &resolved) == 53);
	CHECK(resolved == "uncle_fu");
	CHECK(mc06.tts.resolve_speaker_id("nova", &resolved) == 54);
	CHECK(resolved == "aiden");
	CHECK(mc06.tts.resolve_speaker_id("shimmer", &resolved) == 55);
	CHECK(resolved == "ono_anna");
	CHECK(mc06.tts.resolve_speaker_id("ash", &resolved) == 56);
	CHECK(resolved == "dylan");
	CHECK(mc06.tts.resolve_speaker_id("coral", &resolved) == 57);
	CHECK(resolved == "sohee");
	CHECK(mc06.tts.resolve_speaker_id("sage", &resolved) == 58);
	CHECK(resolved == "eric");
	CHECK(mc06.tts.resolve_speaker_id("RYAN", &resolved) == 51);
	CHECK(resolved == "ryan");
	CHECK(mc06.tts.resolve_speaker_id("", &resolved) == 50);
	CHECK(resolved == "vivian");
	CHECK(mc06.tts.resolve_speaker_id("does_not_exist", &resolved) == -1);
	CHECK(mc06.tts.supported_voices().size() == 9u);

	/* ISO-639-1 language normalization */
	bool lang_ok = false;
	CHECK(mc06.tts.resolve_language_id("en", lang_ok, &resolved) == 60);
	CHECK(lang_ok && resolved == "english");
	CHECK(mc06.tts.resolve_language_id("  EN-US ", lang_ok, &resolved) == 60);
	CHECK(lang_ok && resolved == "english");
	CHECK(mc06.tts.resolve_language_id("zh", lang_ok, &resolved) == 61);
	CHECK(lang_ok && resolved == "chinese");
	CHECK(mc06.tts.resolve_language_id("ZH-HANS", lang_ok, &resolved) == 61);
	CHECK(lang_ok && resolved == "chinese");
	CHECK(mc06.tts.resolve_language_id("ja", lang_ok, &resolved) == 62);
	CHECK(lang_ok && resolved == "japanese");
	CHECK(mc06.tts.resolve_language_id("ko", lang_ok, &resolved) == 63);
	CHECK(lang_ok && resolved == "korean");
	CHECK(mc06.tts.resolve_language_id("de", lang_ok, &resolved) == 64);
	CHECK(lang_ok && resolved == "german");
	CHECK(mc06.tts.resolve_language_id("fr", lang_ok, &resolved) == 65);
	CHECK(lang_ok && resolved == "french");
	CHECK(mc06.tts.resolve_language_id("es", lang_ok, &resolved) == 66);
	CHECK(lang_ok && resolved == "spanish");
	CHECK(mc06.tts.resolve_language_id("it", lang_ok, &resolved) == 67);
	CHECK(lang_ok && resolved == "italian");
	CHECK(mc06.tts.resolve_language_id("pt-br", lang_ok, &resolved) == 68);
	CHECK(lang_ok && resolved == "portuguese");
	CHECK(mc06.tts.resolve_language_id("ru", lang_ok, &resolved) == 69);
	CHECK(lang_ok && resolved == "russian");
	CHECK(mc06.tts.resolve_language_id("auto", lang_ok, &resolved) == -1);
	CHECK(lang_ok && resolved == "auto");
	CHECK(mc06.tts.resolve_language_id("", lang_ok, &resolved) == -1);
	CHECK(lang_ok && resolved == "auto");
	CHECK(mc06.tts.resolve_language_id("klingon", lang_ok, &resolved) == -1);
	CHECK(!lang_ok);

	/* 1.7B VoiceDesign config: hidden_size != cp_hidden_size -> has_small_to_mtp_projection */
	TempDir dir17("cfg17");
	SyntheticTtsSpec sp17;
	sp17.mode_str = "voice_design";
	sp17.model_size = "1b7";
	sp17.dtype = TtsCkptDtype::F32;
	sp17.cp_hidden = 16u;
	sp17.cp_ffn = 32u;
	sp17.cp_head_dim = 8u;
	write_synthetic_tts_checkpoint(dir17.path, sp17);

	std::string raw_cfg17;
	{
		std::ifstream f(dir17.path / "config.json");
		raw_cfg17.assign(std::istreambuf_iterator<char>(f),
		                 std::istreambuf_iterator<char>());
	}
	JsonValue j17;
	CHECK(json_parse(raw_cfg17, j17, &err) == 0);
	ModelConfig mc17;
	CHECK(hf_parse_model_config_json(j17, mc17, &err) == 0);
	CHECK(hf_parse_qwen3_tts_sidecars(dir17.path.string(), mc17.tts, &err) == 0);
	CHECK(mc17.tts.valid());
	CHECK(mc17.tts.is_voice_design());
	CHECK(mc17.tts.has_small_to_mtp_projection);
	CHECK(mc17.tts.hidden_size == 32u);
	CHECK(mc17.tts.cp_hidden_size == 16u);

	/* Invalid configs rejected by Qwen3TtsConfig::valid() */
	const Qwen3TtsConfig base = mc06.tts;
	{
		Qwen3TtsConfig bad = base;
		bad.hidden_size = 0u;
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.cp_hidden_size = 0u;
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.dec_hidden_size = 0u;
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.decode_upsample_rate = 16u; /* product is 2 * 2 * 2 = 8 */
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.codec_eos_token_id = static_cast<int32_t>(bad.vocab_size);
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.codec_bos_id = -1;
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.codec_pad_id = static_cast<int32_t>(bad.vocab_size) + 5;
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.tts_eos_token_id = static_cast<int32_t>(bad.text_vocab_size);
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.rms_norm_eps = std::numeric_limits<float>::quiet_NaN();
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.rope_theta = std::numeric_limits<float>::infinity();
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.dec_rms_norm_eps = 0.0f;
		CHECK(!bad.valid());
	}
	{
		Qwen3TtsConfig bad = base;
		bad.dec_rope_theta = -1.0f;
		CHECK(!bad.valid());
	}
	{
		JsonValue bad_j;
		CHECK(json_parse("{\"model_type\":\"qwen3_tts\"}", bad_j, &err) == 0);
		ModelConfig bad_mc;
		CHECK(hf_parse_model_config_json(bad_j, bad_mc, &err) != 0);
	}
}

/* Helper bundle for an opened synthetic checkpoint */
struct LoadedTtsFixture {
	std::unique_ptr<TempDir> dir;
	std::unique_ptr<ModelStore> store;
	ModelConfig mc;
	Tokenizer tok;
};

void open_fixture(const char *tag, const SyntheticTtsSpec &sp, LoadedTtsFixture &fx)
{
	fx.dir = std::make_unique<TempDir>(tag);
	write_synthetic_tts_checkpoint(fx.dir->path, sp);
	std::string err;
	const int rc = open_model_store(fx.dir->path.string(), fx.store, &err);
	CHECK(rc == 0);
	CHECK(fx.store != nullptr && fx.store->is_open());
	CHECK(fx.store->parse_model_config(fx.mc, &err) == 0);
	CHECK(fx.mc.arch == ArchKind::Qwen3Tts);
	CHECK(fx.mc.tts.valid());
	CHECK(fx.tok.load_from_store(*fx.store, &err) == 0);
}

/* ---- 2 & 3. ModelStore loading + CpuTtsBackend exactness & edge cases ---- */
void test_backend_exactness_and_checkpoints()
{
	/* Checkpoint A: 0.6B-style HF BF16 */
	SyntheticTtsSpec sp_a;
	sp_a.mode_str = "custom_voice";
	sp_a.model_size = "0b6";
	sp_a.dtype = TtsCkptDtype::BF16;
	LoadedTtsFixture fx_a;
	open_fixture("ckpt_a", sp_a, fx_a);
	CHECK(!fx_a.mc.tts.has_small_to_mtp_projection);

	auto be_a = create_cpu_tts_backend();
	std::string err;
	CHECK(be_a->init(*fx_a.store, fx_a.mc.tts, &err) == 0);

	/* Talker prefill vs step-by-step KV parity & reset_talker_kv() determinism */
	const uint32_t H = fx_a.mc.tts.hidden_size;
	const uint32_t n_tok = 5u;
	const std::vector<float> embeds = det_vec(static_cast<size_t>(n_tok) * H, 77u, 0.25f);

	std::vector<float> h_prefill;
	std::vector<float> l_prefill;
	be_a->reset_talker_kv();
	CHECK(be_a->talker_forward(embeds.data(), n_tok, 0u, h_prefill, l_prefill, &err) == 0);
	CHECK(h_prefill.size() == H);
	CHECK(l_prefill.size() == fx_a.mc.tts.vocab_size);

	be_a->reset_talker_kv();
	std::vector<float> h_step;
	std::vector<float> l_step;
	for (uint32_t t = 0u; t < n_tok; ++t) {
		CHECK(be_a->talker_forward(embeds.data() + static_cast<size_t>(t) * H, 1u, t,
		                           h_step, l_step, &err) == 0);
	}
	CHECK(max_abs_diff(h_prefill, h_step) < 1e-5);
	CHECK(max_abs_diff(l_prefill, l_step) < 1e-5);

	/* Pollute Talker KV cache then verify reset_talker_kv() restores bit-identical output */
	const std::vector<float> noise = det_vec(static_cast<size_t>(4u) * H, 999u, 0.4f);
	std::vector<float> h_tmp;
	std::vector<float> l_tmp;
	be_a->reset_talker_kv();
	CHECK(be_a->talker_forward(noise.data(), 4u, 0u, h_tmp, l_tmp, &err) == 0);
	be_a->reset_talker_kv();
	std::vector<float> h_prefill2;
	std::vector<float> l_prefill2;
	CHECK(be_a->talker_forward(embeds.data(), n_tok, 0u, h_prefill2, l_prefill2, &err) == 0);
	CHECK(h_prefill2 == h_prefill);
	CHECK(l_prefill2 == l_prefill);

	/* CodePredictor 3-group determinism & reset_code_predictor_kv() isolation (Checkpoint A) */
	auto run_cp_seq = [&](TtsBackend &be, uint32_t seed_base,
	                      std::array<std::vector<float>, 3> &out_logits) {
		be.reset_code_predictor_kv();
		const std::vector<float> cp_in2 = det_vec(2u * H, seed_base, 0.2f);
		const std::vector<float> cp_g1 = det_vec(H, seed_base + 1u, 0.2f);
		const std::vector<float> cp_g2 = det_vec(H, seed_base + 2u, 0.2f);
		CHECK(be.code_predictor_step(cp_in2.data(), 2u, 0u, 0u, out_logits[0], &err) == 0);
		CHECK(be.code_predictor_step(cp_g1.data(), 1u, 2u, 1u, out_logits[1], &err) == 0);
		CHECK(be.code_predictor_step(cp_g2.data(), 1u, 3u, 2u, out_logits[2], &err) == 0);
	};

	std::array<std::vector<float>, 3> cp_a1;
	std::array<std::vector<float>, 3> cp_a_noise;
	std::array<std::vector<float>, 3> cp_a2;
	run_cp_seq(*be_a, 300u, cp_a1);
	run_cp_seq(*be_a, 777u, cp_a_noise);
	run_cp_seq(*be_a, 300u, cp_a2);
	for (size_t g = 0u; g < 3u; ++g) {
		CHECK(cp_a1[g].size() == fx_a.mc.tts.cp_vocab_size);
		CHECK(cp_a1[g] == cp_a2[g]);
		for (float v : cp_a1[g])
			CHECK(std::isfinite(v));
	}
	/* CodePredictor prefill-2-tokens vs step-by-step parity */
	{
		const std::vector<float> cp_in2 = det_vec(2u * H, 300u, 0.2f);
		std::vector<float> cp_step_0;
		std::vector<float> cp_step_1;
		be_a->reset_code_predictor_kv();
		CHECK(be_a->code_predictor_step(cp_in2.data(), 1u, 0u, 0u, cp_step_0, &err) == 0);
		CHECK(be_a->code_predictor_step(cp_in2.data() + H, 1u, 1u, 0u, cp_step_1, &err) ==
		      0);
		CHECK(max_abs_diff(cp_a1[0], cp_step_1) < 1e-5);
	}
	/* Out-of-range group_idx & token limit errors */
	{
		const std::vector<float> one(H, 0.1f);
		std::vector<float> bad_logits;
		CHECK(be_a->code_predictor_step(one.data(), 1u, 0u, 3u, bad_logits, &err) ==
		      -EINVAL);
		CHECK(be_a->code_predictor_step(one.data(), 1u, 64u, 0u, bad_logits, &err) ==
		      -EINVAL);
	}

	/* Checkpoint B: 1.7B-style HF F32 with small_to_mtp_projection */
	SyntheticTtsSpec sp_b;
	sp_b.mode_str = "voice_design";
	sp_b.model_size = "1b7";
	sp_b.dtype = TtsCkptDtype::F32;
	sp_b.cp_hidden = 16u;
	sp_b.cp_ffn = 32u;
	sp_b.cp_head_dim = 8u;
	LoadedTtsFixture fx_b;
	open_fixture("ckpt_b", sp_b, fx_b);
	CHECK(fx_b.mc.tts.has_small_to_mtp_projection);

	auto be_b = create_cpu_tts_backend();
	CHECK(be_b->init(*fx_b.store, fx_b.mc.tts, &err) == 0);
	std::array<std::vector<float>, 3> cp_b1;
	std::array<std::vector<float>, 3> cp_b_noise;
	std::array<std::vector<float>, 3> cp_b2;
	run_cp_seq(*be_b, 400u, cp_b1);
	run_cp_seq(*be_b, 888u, cp_b_noise);
	run_cp_seq(*be_b, 400u, cp_b2);
	for (size_t g = 0u; g < 3u; ++g) {
		CHECK(cp_b1[g].size() == fx_b.mc.tts.cp_vocab_size);
		CHECK(cp_b1[g] == cp_b2[g]);
		for (float v : cp_b1[g])
			CHECK(std::isfinite(v));
	}

	/* 12 Hz Speech Tokenizer Decoder: output length, [-1, 1] range, causal invariance, -EINVAL */
	const uint32_t G = fx_a.mc.tts.num_code_groups;
	const uint32_t up = fx_a.mc.tts.decode_upsample_rate;
	const uint32_t prefix_frames = 5u; /* > sliding_window (4) */
	const uint32_t total_frames = 9u;
	std::vector<int32_t> codes(static_cast<size_t>(total_frames) * G, 0);
	for (uint32_t t = 0u; t < total_frames; ++t) {
		codes[t * G] = static_cast<int32_t>((t * 7u + 3u) % fx_a.mc.tts.dec_codebook_size);
		for (uint32_t g = 1u; g < G; ++g)
			codes[t * G + g] =
				static_cast<int32_t>((t * 5u + g * 3u) % fx_a.mc.tts.cp_vocab_size);
	}

	std::vector<float> pcm_prefix;
	std::vector<float> pcm_full;
	CHECK(be_a->decode_audio_codes(codes.data(), prefix_frames, pcm_prefix, &err) == 0);
	CHECK(be_a->decode_audio_codes(codes.data(), total_frames, pcm_full, &err) == 0);
	CHECK(pcm_prefix.size() == static_cast<size_t>(prefix_frames) * up);
	CHECK(pcm_full.size() == static_cast<size_t>(total_frames) * up);

	for (float s : pcm_full)
		CHECK(std::isfinite(s) && s >= -1.0f && s <= 1.0f);

	std::vector<float> pcm_full_head(
		pcm_full.begin(), pcm_full.begin() + static_cast<ptrdiff_t>(pcm_prefix.size()));
	CHECK(max_abs_diff(pcm_prefix, pcm_full_head) < 1e-5);

	/* Out-of-range code IDs rejected with -EINVAL */
	{
		std::vector<int32_t> bad_codes = codes;
		bad_codes[0] = -1;
		std::vector<float> bad_pcm;
		CHECK(be_a->decode_audio_codes(bad_codes.data(), 2u, bad_pcm, &err) == -EINVAL);
		bad_codes[0] = static_cast<int32_t>(fx_a.mc.tts.dec_codebook_size);
		CHECK(be_a->decode_audio_codes(bad_codes.data(), 2u, bad_pcm, &err) == -EINVAL);
		CHECK(be_a->decode_audio_codes(codes.data(), 0u, bad_pcm, &err) == -EINVAL);
		CHECK(be_a->decode_audio_codes(nullptr, 2u, bad_pcm, &err) == -EINVAL);
	}

	/* Checkpoint C: MLX 4-bit affine talker.* + F32 speech_tokenizer/model.safetensors */
	SyntheticTtsSpec sp_c;
	sp_c.mode_str = "custom_voice";
	sp_c.model_size = "0b6";
	sp_c.dtype = TtsCkptDtype::MlxQ4;
	LoadedTtsFixture fx_c;
	open_fixture("ckpt_c", sp_c, fx_c);
	const TensorView *q_tv =
		fx_c.store->find_tensor("talker.model.layers.0.self_attn.q_proj.weight");
	CHECK(q_tv != nullptr && q_tv->format == WeightFormat::MlxAffine);
	auto be_c = create_cpu_tts_backend();
	CHECK(be_c->init(*fx_c.store, fx_c.mc.tts, &err) == 0);
	std::vector<float> h_c;
	std::vector<float> l_c;
	be_c->reset_talker_kv();
	CHECK(be_c->talker_forward(embeds.data(), n_tok, 0u, h_c, l_c, &err) == 0);
	CHECK(h_c.size() == H && l_c.size() == fx_c.mc.tts.vocab_size);
	for (float v : l_c)
		CHECK(std::isfinite(v));

	/* Talker NeoX rotate_half parity: mrope_interleaved=true matches mrope_interleaved=false bit-for-bit */
	{
		CHECK(fx_a.mc.tts.mrope_interleaved);
		Qwen3TtsConfig cfg_neox = fx_a.mc.tts;
		cfg_neox.mrope_interleaved = false;
		auto be_neox = create_cpu_tts_backend();
		CHECK(be_neox->init(*fx_a.store, cfg_neox, &err) == 0);

		const std::vector<float> tok_next = det_vec(H, 123u, 0.25f);
		std::vector<float> h_t0, l_t0, h_t1, l_t1;
		be_a->reset_talker_kv();
		CHECK(be_a->talker_forward(embeds.data(), n_tok, 0u, h_t0, l_t0, &err) == 0);
		CHECK(be_a->talker_forward(tok_next.data(), 1u, n_tok, h_t1, l_t1, &err) == 0);

		std::vector<float> h_f0, l_f0, h_f1, l_f1;
		be_neox->reset_talker_kv();
		CHECK(be_neox->talker_forward(embeds.data(), n_tok, 0u, h_f0, l_f0, &err) == 0);
		CHECK(be_neox->talker_forward(tok_next.data(), 1u, n_tok, h_f1, l_f1, &err) == 0);

		CHECK(h_t0 == h_f0);
		CHECK(l_t0 == l_f0);
		CHECK(h_t1 == h_f1);
		CHECK(l_t1 == l_f1);
	}

	/* Failed re-init on CpuTtsBackend clears initialized_ and leaves backend uninitialized */
	{
		auto be_reinit = create_cpu_tts_backend();
		CHECK(be_reinit->init(*fx_a.store, fx_a.mc.tts, &err) == 0);
		std::vector<float> h_ok, l_ok;
		be_reinit->reset_talker_kv();
		CHECK(be_reinit->talker_forward(embeds.data(), 1u, 0u, h_ok, l_ok, &err) == 0);

		Qwen3TtsConfig bad_cfg = fx_a.mc.tts;
		bad_cfg.hidden_size = 0u;
		CHECK(be_reinit->init(*fx_a.store, bad_cfg, &err) == -EINVAL);
		CHECK(be_reinit->talker_forward(embeds.data(), 1u, 0u, h_ok, l_ok, &err) ==
		      -EINVAL);
		CHECK(be_reinit->code_predictor_step(embeds.data(), 1u, 0u, 0u, l_ok, &err) ==
		      -EINVAL);
		std::vector<float> bad_pcm;
		CHECK(be_reinit->decode_audio_codes(codes.data(), 1u, bad_pcm, &err) == -EINVAL);

		/* Also verify failure during weight loading leaves initialized_ == false */
		CHECK(be_reinit->init(*fx_a.store, fx_a.mc.tts, &err) == 0);
		CHECK(be_reinit->init(*fx_b.store, fx_a.mc.tts, &err) != 0);
		CHECK(be_reinit->talker_forward(embeds.data(), 1u, 0u, h_ok, l_ok, &err) ==
		      -EINVAL);
	}

	/* Checkpoint D: MLX 8-bit affine (group_size = 64) talker.* + F32 decoder */
	{
		SyntheticTtsSpec sp_q8;
		sp_q8.mode_str = "custom_voice";
		sp_q8.model_size = "0b6";
		sp_q8.dtype = TtsCkptDtype::MlxQ8;
		sp_q8.hidden = 64u;
		sp_q8.text_hidden = 64u;
		sp_q8.ffn = 128u;
		sp_q8.q_heads = 4u;
		sp_q8.kv_heads = 2u;
		sp_q8.head_dim = 16u;
		sp_q8.cp_hidden = 64u;
		sp_q8.cp_ffn = 128u;
		sp_q8.cp_q_heads = 4u;
		sp_q8.cp_kv_heads = 2u;
		sp_q8.cp_head_dim = 16u;
		LoadedTtsFixture fx_q8;
		open_fixture("ckpt_q8", sp_q8, fx_q8);
		const TensorView *q8_tv =
			fx_q8.store->find_tensor("talker.model.layers.0.self_attn.q_proj.weight");
		CHECK(q8_tv != nullptr && q8_tv->format == WeightFormat::MlxAffine);
		CHECK(q8_tv->bundle.bits == 8u && q8_tv->bundle.group_size == 64u);

		auto be_q8 = create_cpu_tts_backend();
		CHECK(be_q8->init(*fx_q8.store, fx_q8.mc.tts, &err) == 0);
		const std::vector<float> q8_emb =
			det_vec(static_cast<size_t>(n_tok) * sp_q8.hidden, 515u, 0.2f);
		std::vector<float> h_q8, l_q8;
		be_q8->reset_talker_kv();
		CHECK(be_q8->talker_forward(q8_emb.data(), n_tok, 0u, h_q8, l_q8, &err) == 0);
		CHECK(h_q8.size() == sp_q8.hidden && l_q8.size() == fx_q8.mc.tts.vocab_size);
		for (float v : l_q8)
			CHECK(std::isfinite(v));
		std::vector<float> cp_q8;
		be_q8->reset_code_predictor_kv();
		CHECK(be_q8->code_predictor_step(q8_emb.data(), 2u, 0u, 0u, cp_q8, &err) == 0);
		CHECK(cp_q8.size() == fx_q8.mc.tts.cp_vocab_size);
		for (float v : cp_q8)
			CHECK(std::isfinite(v));
	}
}

/* ---- 4. Qwen3TtsEngine end-to-end ---- */
void test_tts_engine_e2e()
{
	std::string err;

	/* A. CustomVoice on BF16 (Checkpoint A) */
	SyntheticTtsSpec sp_a;
	sp_a.mode_str = "custom_voice";
	sp_a.dtype = TtsCkptDtype::BF16;
	LoadedTtsFixture fx_a;
	open_fixture("eng_a", sp_a, fx_a);

	Qwen3TtsEngine eng_a;
	CHECK(eng_a.init(*fx_a.store, fx_a.mc.tts, fx_a.tok, create_cpu_tts_backend(), &err) == 0);
	CHECK(eng_a.is_ready());
	CHECK(std::string(eng_a.backend_name()) == "cpu");

	/* Deterministic seeded generation: same seed -> bit-identical PCM */
	TtsRequest req_det;
	req_det.input = "Hello world!";
	req_det.voice = "alloy";
	req_det.language = "en";
	req_det.temperature = 0.8f;
	req_det.top_k = 10;
	req_det.top_p = 0.9f;
	req_det.has_seed = true;
	req_det.seed = 12345ull;

	TtsResult res1;
	TtsResult res2;
	CHECK(eng_a.synthesize(req_det, res1, &err) == 0);
	CHECK(eng_a.synthesize(req_det, res2, &err) == 0);
	CHECK(!res1.cancelled);
	CHECK(res1.resolved_voice == "vivian");
	CHECK(res1.resolved_language == "english");
	CHECK(res1.sample_rate == 24000u);
	CHECK(res1.n_codec_frames == 14u);
	CHECK(res1.pcm_24k.size() ==
	      static_cast<size_t>(res1.n_codec_frames) * fx_a.mc.tts.decode_upsample_rate);
	CHECK(res1.pcm_24k == res2.pcm_24k);
	for (float s : res1.pcm_24k)
		CHECK(std::isfinite(s) && s >= -1.0f && s <= 1.0f);

	/* Streaming (on_pcm_chunk) vs non-streaming exact PCM parity when speed == 1.0 */
	std::vector<float> streamed_pcm;
	size_t chunk_count = 0u;
	TtsRequest req_stream = req_det;
	req_stream.on_pcm_chunk = [&](const float *pcm, size_t n) -> bool {
		++chunk_count;
		streamed_pcm.insert(streamed_pcm.end(), pcm, pcm + n);
		return true;
	};
	TtsResult res_stream;
	CHECK(eng_a.synthesize(req_stream, res_stream, &err) == 0);
	CHECK(chunk_count >= 2u);
	CHECK(res_stream.n_codec_frames == res1.n_codec_frames);
	CHECK(streamed_pcm == res1.pcm_24k);
	CHECK(res_stream.pcm_24k == res1.pcm_24k);

	/* Non-1.0 speed WSOLA path through Qwen3TtsEngine */
	{
		TtsRequest req_fast = req_det;
		req_fast.speed = 2.0f;
		TtsResult res_fast;
		CHECK(eng_a.synthesize(req_fast, res_fast, &err) == 0);
		CHECK(res_fast.n_codec_frames == res1.n_codec_frames);
		CHECK(!res_fast.pcm_24k.empty());
		CHECK(res_fast.pcm_24k.size() < res1.pcm_24k.size());
		for (float s : res_fast.pcm_24k)
			CHECK(std::isfinite(s));
	}

	/* Mid-utterance cancellation via should_cancel */
	{
		size_t poll_cnt = 0u;
		TtsRequest req_cancel = req_det;
		req_cancel.should_cancel = [&]() -> bool {
			++poll_cnt;
			return poll_cnt >= 3u;
		};
		TtsResult res_cancel;
		CHECK(eng_a.synthesize(req_cancel, res_cancel, &err) == -ECANCELED);
		CHECK(res_cancel.cancelled);
	}

	/* Mid-utterance cancellation via on_pcm_chunk returning false */
	{
		size_t cb_cnt = 0u;
		TtsRequest req_cancel_cb = req_det;
		req_cancel_cb.on_pcm_chunk = [&](const float *, size_t) -> bool {
			++cb_cnt;
			return cb_cnt < 2u;
		};
		TtsResult res_cancel_cb;
		CHECK(eng_a.synthesize(req_cancel_cb, res_cancel_cb, &err) == -ECANCELED);
		CHECK(res_cancel_cb.cancelled);
		CHECK(cb_cnt == 2u);
	}

	/* Invalid input rejections */
	{
		TtsResult bad_res;
		TtsRequest bad = req_det;
		bad.input = "";
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);

		bad.input = "   \t\n  ";
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);

		bad = req_det;
		bad.voice = "nonexistent_speaker";
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);

		bad = req_det;
		bad.language = "klingon";
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);

		bad = req_det;
		bad.speed = 0.24f;
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);

		bad.speed = 4.01f;
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);

		bad.speed = std::numeric_limits<float>::quiet_NaN();
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);

		bad = req_det;
		bad.temperature = std::numeric_limits<float>::infinity();
		CHECK(eng_a.synthesize(bad, bad_res, &err) == -EINVAL);
	}

	/* B. VoiceDesign on 1.7B HF F32 (Checkpoint B) */
	SyntheticTtsSpec sp_b;
	sp_b.mode_str = "voice_design";
	sp_b.model_size = "1b7";
	sp_b.dtype = TtsCkptDtype::F32;
	sp_b.cp_hidden = 16u;
	sp_b.cp_ffn = 32u;
	sp_b.cp_head_dim = 8u;
	LoadedTtsFixture fx_b;
	open_fixture("eng_b", sp_b, fx_b);

	Qwen3TtsEngine eng_b;
	CHECK(eng_b.init(*fx_b.store, fx_b.mc.tts, fx_b.tok, create_cpu_tts_backend(), &err) == 0);
	{
		TtsRequest req_vd;
		req_vd.input = "Good morning!";
		req_vd.instructions = "Warm, expressive narrator.";
		req_vd.language = "auto";
		req_vd.has_seed = true;
		req_vd.seed = 99ull;
		TtsResult res_vd;
		CHECK(eng_b.synthesize(req_vd, res_vd, &err) == 0);
		CHECK(res_vd.resolved_voice == "voice_design");
		CHECK(res_vd.resolved_language == "auto");
		CHECK(res_vd.n_codec_frames > 0u);
		CHECK(!res_vd.pcm_24k.empty());
	}

	/* C. MLX 4-bit affine CustomVoice end-to-end (Checkpoint C) */
	SyntheticTtsSpec sp_c;
	sp_c.mode_str = "custom_voice";
	sp_c.dtype = TtsCkptDtype::MlxQ4;
	LoadedTtsFixture fx_c;
	open_fixture("eng_c", sp_c, fx_c);

	Qwen3TtsEngine eng_c;
	CHECK(eng_c.init(*fx_c.store, fx_c.mc.tts, fx_c.tok, create_cpu_tts_backend(), &err) == 0);
	{
		TtsRequest req_c;
		req_c.input = "Testing quantized talker.";
		req_c.voice = "echo";
		req_c.language = "zh";
		req_c.has_seed = true;
		req_c.seed = 7ull;
		TtsResult res_c;
		CHECK(eng_c.synthesize(req_c, res_c, &err) == 0);
		CHECK(res_c.resolved_voice == "ryan");
		CHECK(res_c.resolved_language == "chinese");
		CHECK(res_c.n_codec_frames > 0u);
		CHECK(!res_c.pcm_24k.empty());
	}

	/* D. Base mode: -ENOTSUP without speaker_embedding vs success WITH speaker_embedding & icl_ref */
	SyntheticTtsSpec sp_base;
	sp_base.mode_str = "base";
	sp_base.dtype = TtsCkptDtype::F32;
	LoadedTtsFixture fx_base;
	open_fixture("eng_base", sp_base, fx_base);

	Qwen3TtsEngine eng_base;
	CHECK(eng_base.init(*fx_base.store, fx_base.mc.tts, fx_base.tok, create_cpu_tts_backend(),
	                    &err) == 0);
	{
		TtsRequest req_no_spk;
		req_no_spk.input = "Base voice test.";
		TtsResult res_no_spk;
		CHECK(eng_base.synthesize(req_no_spk, res_no_spk, &err) == -ENOTSUP);

		TtsRequest req_bad_dim = req_no_spk;
		req_bad_dim.speaker_embedding = std::vector<float>(16u, 0.1f);
		CHECK(eng_base.synthesize(req_bad_dim, res_no_spk, &err) == -EINVAL);

		TtsRequest req_spk = req_no_spk;
		req_spk.speaker_embedding = det_vec(fx_base.mc.tts.hidden_size, 55u, 0.2f);
		req_spk.has_seed = true;
		req_spk.seed = 11ull;
		TtsResult res_spk;
		CHECK(eng_base.synthesize(req_spk, res_spk, &err) == 0);
		CHECK(!res_spk.pcm_24k.empty());

		TtsIclRef icl;
		icl.ref_text_ids = fx_base.tok.encode("Hi", false, false);
		icl.n_ref_frames = 3u;
		icl.ref_codec_frames = {
			1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
		};
		TtsRequest req_icl = req_spk;
		req_icl.icl_ref = icl;
		TtsResult res_icl;
		CHECK(eng_base.synthesize(req_icl, res_icl, &err) == 0);
		CHECK(!res_icl.pcm_24k.empty());

		/* Out-of-range icl_ref code rejected */
		TtsRequest req_bad_icl = req_icl;
		req_bad_icl.icl_ref->ref_codec_frames[1] =
			static_cast<int32_t>(fx_base.mc.tts.cp_vocab_size);
		CHECK(eng_base.synthesize(req_bad_icl, res_icl, &err) == -EINVAL);

		/* codec_0 >= dec_codebook_size (even when < vocab_size) rejected upfront */
		TtsRequest req_bad_c0 = req_icl;
		req_bad_c0.icl_ref->ref_codec_frames[0] =
			static_cast<int32_t>(fx_base.mc.tts.dec_codebook_size);
		CHECK(fx_base.mc.tts.dec_codebook_size < fx_base.mc.tts.vocab_size);
		CHECK(eng_base.synthesize(req_bad_c0, res_icl, &err) == -EINVAL);
	}

	/* E. CustomVoice spk_is_dialect override ("eric"/"sage" -> "sichuan" on auto/zh/chinese, unchanged on en) */
	{
		TtsRequest req_dial = req_det;
		req_dial.voice = "eric";
		req_dial.language = "auto";
		TtsResult res_dial;
		CHECK(eng_a.synthesize(req_dial, res_dial, &err) == 0);
		CHECK(res_dial.resolved_voice == "eric");
		CHECK(res_dial.resolved_language == "sichuan");

		req_dial.voice = "sage";
		req_dial.language = "zh";
		CHECK(eng_a.synthesize(req_dial, res_dial, &err) == 0);
		CHECK(res_dial.resolved_voice == "eric");
		CHECK(res_dial.resolved_language == "sichuan");

		req_dial.voice = "eric";
		req_dial.language = "chinese";
		CHECK(eng_a.synthesize(req_dial, res_dial, &err) == 0);
		CHECK(res_dial.resolved_voice == "eric");
		CHECK(res_dial.resolved_language == "sichuan");

		/* Explicit non-Chinese language is preserved */
		req_dial.language = "en";
		CHECK(eng_a.synthesize(req_dial, res_dial, &err) == 0);
		CHECK(res_dial.resolved_voice == "eric");
		CHECK(res_dial.resolved_language == "english");

		/* Non-dialect speaker keeps "auto" */
		req_dial.voice = "vivian";
		req_dial.language = "auto";
		CHECK(eng_a.synthesize(req_dial, res_dial, &err) == 0);
		CHECK(res_dial.resolved_voice == "vivian");
		CHECK(res_dial.resolved_language == "auto");
	}

	/* F. >= 36-frame streaming synthesis exercising ctx_start > 0 past kVocoderLeftContextFrames (25) */
	{
		SyntheticTtsSpec sp_long;
		sp_long.mode_str = "custom_voice";
		sp_long.dtype = TtsCkptDtype::F32;
		sp_long.max_pos = 256u;
		sp_long.max_new_tokens = 40u;
		LoadedTtsFixture fx_long;
		open_fixture("eng_long", sp_long, fx_long);

		Qwen3TtsEngine eng_long;
		CHECK(eng_long.init(*fx_long.store, fx_long.mc.tts, fx_long.tok,
		                    create_cpu_tts_backend(), &err) == 0);

		TtsRequest req_long;
		req_long.input = "Long utterance streaming context test.";
		req_long.voice = "vivian";
		req_long.language = "en";
		req_long.temperature = 0.0f;
		req_long.has_seed = true;
		req_long.seed = 42ull;

		TtsResult res_batch;
		CHECK(eng_long.synthesize(req_long, res_batch, &err) == 0);
		CHECK(res_batch.n_codec_frames >= 36u);

		std::vector<float> streamed_long;
		size_t long_chunks = 0u;
		TtsRequest req_long_s = req_long;
		req_long_s.on_pcm_chunk = [&](const float *pcm, size_t n) -> bool {
			++long_chunks;
			streamed_long.insert(streamed_long.end(), pcm, pcm + n);
			return true;
		};
		TtsResult res_long_s;
		CHECK(eng_long.synthesize(req_long_s, res_long_s, &err) == 0);
		CHECK(long_chunks >= 5u);
		CHECK(res_long_s.n_codec_frames == res_batch.n_codec_frames);
		CHECK(streamed_long.size() == res_batch.pcm_24k.size());
		CHECK(max_abs_diff(streamed_long, res_batch.pcm_24k) < 1e-4);
	}

	/* G. Spy TtsBackend verifying ICL prompt order/length, vocoder left-context prepending/trim, and fr[0] check */
	{
		struct SpyTalkerCall {
			std::vector<float> embeds;
			uint32_t n_tokens = 0u;
			uint32_t start_pos = 0u;
		};
		struct SpyDecodeCall {
			std::vector<int32_t> codes;
			uint32_t n_frames = 0u;
		};
		struct SpyState {
			Qwen3TtsConfig cfg;
			TtsHostWeights embs;
			uint32_t target_frames = 4u;
			uint32_t gen_step = 0u;
			std::vector<SpyTalkerCall> talker_calls;
			std::vector<SpyDecodeCall> decode_calls;
		};
		class SpyTtsBackend final : public TtsBackend
		{
		public:
			explicit SpyTtsBackend(std::shared_ptr<SpyState> st) : st_(std::move(st)) {}
			const char *name() const override
			{
				return "spy";
			}
			size_t memory_bytes() const override
			{
				return 0u;
			}
			void unload() override {}
			int init(const ModelStore &store, const Qwen3TtsConfig &cfg,
			         std::string *err) override
			{
				st_->cfg = cfg;
				return tts_load_embedding_tables(store, cfg, st_->embs, err);
			}
			void reset_talker_kv() override
			{
				st_->gen_step = 0u;
			}
			void reset_code_predictor_kv() override {}
			int talker_forward(const float *inputs_embeds, uint32_t n_tokens,
			                   uint32_t start_pos, std::vector<float> &out_last_hidden,
			                   std::vector<float> &out_logits, std::string *) override
			{
				const uint32_t H = st_->cfg.hidden_size;
				st_->talker_calls.push_back(SpyTalkerCall{
					std::vector<float>(
						inputs_embeds,
						inputs_embeds + static_cast<size_t>(n_tokens) * H),
					n_tokens, start_pos});
				out_last_hidden.assign(H, 0.0f);
				out_logits.assign(st_->cfg.vocab_size, -10.0f);
				if (st_->gen_step < st_->target_frames) {
					const uint32_t tok = 10u + st_->gen_step;
					out_logits[tok] = 10.0f;
					++st_->gen_step;
				} else {
					out_logits[static_cast<size_t>(
						st_->cfg.codec_eos_token_id)] = 10.0f;
				}
				return 0;
			}
			int code_predictor_step(const float *, uint32_t, uint32_t,
			                        uint32_t group_idx, std::vector<float> &out_logits,
			                        std::string *) override
			{
				out_logits.assign(st_->cfg.cp_vocab_size, -10.0f);
				out_logits[(group_idx + 1u) % st_->cfg.cp_vocab_size] = 10.0f;
				return 0;
			}
			int decode_audio_codes(const int32_t *codes, uint32_t n_frames,
			                       std::vector<float> &out_pcm_24k,
			                       std::string *) override
			{
				const uint32_t G = st_->cfg.num_code_groups;
				const uint32_t up = st_->cfg.decode_upsample_rate;
				st_->decode_calls.push_back(SpyDecodeCall{
					std::vector<int32_t>(
						codes, codes + static_cast<size_t>(n_frames) * G),
					n_frames});
				out_pcm_24k.resize(static_cast<size_t>(n_frames) * up);
				for (uint32_t t = 0u; t < n_frames; ++t) {
					const float val =
						0.001f * static_cast<float>(
								 codes[static_cast<size_t>(t) * G]);
					std::fill_n(out_pcm_24k.data() +
					                    static_cast<size_t>(t) * up,
					            up, val);
				}
				return 0;
			}

		private:
			std::shared_ptr<SpyState> st_;
		};

		auto spy_st = std::make_shared<SpyState>();
		Qwen3TtsEngine eng_spy;
		CHECK(eng_spy.init(*fx_base.store, fx_base.mc.tts, fx_base.tok,
		                   std::make_unique<SpyTtsBackend>(spy_st), &err) == 0);

		const uint32_t H = fx_base.mc.tts.hidden_size;
		const uint32_t G = fx_base.mc.tts.num_code_groups;
		const uint32_t up = fx_base.mc.tts.decode_upsample_rate;

		TtsIclRef icl;
		icl.ref_text_ids = fx_base.tok.encode("Ok", false, false);
		icl.n_ref_frames = 3u;
		icl.ref_codec_frames = {
			21, 1, 2, 3, 22, 4, 5, 6, 23, 7, 8, 9,
		};

		TtsRequest req_spy;
		req_spy.input = "Hi";
		req_spy.language = "en";
		req_spy.temperature = 0.0f;
		req_spy.subtalker_temperature = 0.0f;
		req_spy.speaker_embedding = det_vec(H, 66u, 0.2f);
		req_spy.icl_ref = icl;

		/* Reject fr[0] >= dec_codebook_size before talker_forward is called */
		{
			TtsRequest req_bad = req_spy;
			req_bad.icl_ref->ref_codec_frames[0] =
				static_cast<int32_t>(fx_base.mc.tts.dec_codebook_size);
			TtsResult res_bad;
			CHECK(eng_spy.synthesize(req_bad, res_bad, &err) == -EINVAL);
			CHECK(spy_st->talker_calls.empty());
		}

		/* Batch synthesis: check exact prompt length, codec_bos before ref_codec_frames, and vocoder left-context */
		TtsResult res_spy;
		CHECK(eng_spy.synthesize(req_spy, res_spy, &err) == 0);
		CHECK(res_spy.n_codec_frames == 4u);
		CHECK(!spy_st->talker_calls.empty());

		const std::vector<int32_t> tgt_ids = fx_base.tok.encode("Hi", false, false);
		const std::vector<int32_t> nl_ids = fx_base.tok.encode("\n", false, false);
		const size_t role_len = 2u + nl_ids.size();
		const size_t codec_prefix_len =
			6u; /* think, think_bos, lang, think_eos, spk, pad */
		const size_t expected_prompt = role_len + codec_prefix_len +
		                               icl.ref_text_ids.size() + tgt_ids.size() + 1u + 1u +
		                               icl.n_ref_frames;
		CHECK(spy_st->talker_calls[0].start_pos == 0u);
		CHECK(spy_st->talker_calls[0].n_tokens == expected_prompt);

		/* Verify slot before ref_codec_frames is (tts_pad + codec_bos), and next slot is (tts_pad + ref_frame_0) */
		auto text_proj = [&](int32_t tid) {
			const uint32_t T = fx_base.mc.tts.text_hidden_size;
			const float *x = &spy_st->embs.text_embedding[static_cast<size_t>(tid) * T];
			std::vector<float> mid(T, 0.0f);
			for (uint32_t o = 0u; o < T; ++o) {
				double acc = spy_st->embs.text_proj_fc1.bias[o];
				for (uint32_t i = 0u; i < T; ++i)
					acc += static_cast<double>(spy_st->embs.text_proj_fc1
					                                   .weight[o * T + i]) *
					       x[i];
				mid[o] = static_cast<float>(acc / (1.0 + std::exp(-acc)));
			}
			std::vector<float> out(H, 0.0f);
			for (uint32_t o = 0u; o < H; ++o) {
				double acc = spy_st->embs.text_proj_fc2.bias[o];
				for (uint32_t i = 0u; i < T; ++i)
					acc += static_cast<double>(spy_st->embs.text_proj_fc2
					                                   .weight[o * T + i]) *
					       mid[i];
				out[o] = static_cast<float>(acc);
			}
			return out;
		};
		const std::vector<float> pad_t = text_proj(fx_base.mc.tts.tts_pad_token_id);
		const size_t bos_id = static_cast<size_t>(fx_base.mc.tts.codec_bos_id);
		const float *bos_c = &spy_st->embs.talker_codec_embedding[bos_id * H];
		const size_t bos_slot =
			role_len + codec_prefix_len + icl.ref_text_ids.size() + tgt_ids.size() + 1u;
		for (uint32_t d = 0u; d < H; ++d) {
			CHECK_NEAR(spy_st->talker_calls[0].embeds[bos_slot * H + d],
			           pad_t[d] + bos_c[d], 1e-5);
		}
		const size_t ref0_slot = bos_slot + 1u;
		const float *ref0_c0 =
			&spy_st->embs.talker_codec_embedding[static_cast<size_t>(21u) * H];
		for (uint32_t d = 0u; d < H; ++d) {
			float ref0_c = ref0_c0[d];
			for (uint32_t g = 0u; g < G - 1u; ++g) {
				const size_t cg_id =
					static_cast<size_t>(icl.ref_codec_frames[g + 1u]);
				ref0_c += spy_st->embs.cp_codec_embeddings[g][cg_id * H + d];
			}
			CHECK_NEAR(spy_st->talker_calls[0].embeds[ref0_slot * H + d],
			           pad_t[d] + ref0_c, 1e-5);
		}

		/* Verify vocoder prepended 3 ref frames and trimmed 3 * upsample leading samples */
		CHECK(spy_st->decode_calls.size() == 1u);
		CHECK(spy_st->decode_calls[0].n_frames == 7u);
		CHECK(spy_st->decode_calls[0].codes[0 * G] == 21);
		CHECK(spy_st->decode_calls[0].codes[1 * G] == 22);
		CHECK(spy_st->decode_calls[0].codes[2 * G] == 23);
		CHECK(spy_st->decode_calls[0].codes[3 * G] == 10);
		CHECK(spy_st->decode_calls[0].codes[6 * G] == 13);
		CHECK(res_spy.pcm_24k.size() == static_cast<size_t>(4u) * up);
		CHECK_NEAR(res_spy.pcm_24k[0], 0.010f, 1e-6);
		CHECK_NEAR(res_spy.pcm_24k[3u * up], 0.013f, 1e-6);

		/* Streaming ICL with n_ref_frames = 10 and 30 generated frames (crosses kVocoderLeftContextFrames=25) */
		Qwen3TtsConfig cfg_spy_long = fx_base.mc.tts;
		cfg_spy_long.default_max_new_tokens = 40u;
		cfg_spy_long.max_position_embeddings = 256u;
		spy_st->talker_calls.clear();
		spy_st->decode_calls.clear();
		spy_st->target_frames = 30u;
		CHECK(eng_spy.init(*fx_base.store, cfg_spy_long, fx_base.tok,
		                   std::make_unique<SpyTtsBackend>(spy_st), &err) == 0);
		TtsIclRef icl_long;
		icl_long.ref_text_ids = icl.ref_text_ids;
		icl_long.n_ref_frames = 10u;
		icl_long.ref_codec_frames.resize(static_cast<size_t>(10u) * G, 1);
		for (uint32_t f = 0u; f < 10u; ++f)
			icl_long.ref_codec_frames[static_cast<size_t>(f) * G] =
				static_cast<int32_t>(30u + f);
		TtsRequest req_spy_stream = req_spy;
		req_spy_stream.icl_ref = icl_long;
		std::vector<float> spy_stream_pcm;
		req_spy_stream.on_pcm_chunk = [&](const float *pcm, size_t n) -> bool {
			spy_stream_pcm.insert(spy_stream_pcm.end(), pcm, pcm + n);
			return true;
		};
		TtsResult res_spy_stream;
		CHECK(eng_spy.synthesize(req_spy_stream, res_spy_stream, &err) == 0);
		CHECK(res_spy_stream.n_codec_frames == 30u);
		CHECK(spy_st->decode_calls.size() == 5u);
		if (spy_st->decode_calls.size() == 5u) {
			/* Chunk 4 [20, 28): ref_ctx = min(25 - 20, 10) = 5 trailing ref frames (35..39) */
			CHECK(spy_st->decode_calls[3].n_frames == 5u + 28u);
			CHECK(spy_st->decode_calls[3].codes[0] == 35);
			CHECK(spy_st->decode_calls[3].codes[4u * G] == 39);
			CHECK(spy_st->decode_calls[3].codes[5u * G] == 10);
			/* Chunk 5 [28, 30): start_frame >= 25 -> ref_ctx = 0, ctx_start = 3, frames = 27 */
			CHECK(spy_st->decode_calls[4].n_frames == 27u);
			CHECK(spy_st->decode_calls[4].codes[0] == 13);
		}
		CHECK(spy_stream_pcm.size() == static_cast<size_t>(30u) * up);
		if (spy_stream_pcm.size() == static_cast<size_t>(30u) * up) {
			for (uint32_t f = 0u; f < 30u; ++f) {
				CHECK_NEAR(spy_stream_pcm[static_cast<size_t>(f) * up],
				           0.001f * static_cast<float>(10u + f), 1e-6);
			}
		}
	}

	/* H. model_fit blocks dual-GPU split/speculative modes for ArchKind::Qwen3Tts */
	{
		ModelFootprint fp;
		CHECK(inspect_model_footprint_store(*fx_a.store, fx_a.mc, KvCacheType::F16,
		                                    KvCacheType::F16, fp) == 0);
		CHECK(fp.arch == ArchKind::Qwen3Tts);
		CHECK(fp.n_layers == fx_a.mc.tts.num_hidden_layers);

		HardwareProfile hw;
		hw.host_ram_bytes = 64ull * 1024ull * 1024ull * 1024ull;
		hw.metal_working_set_bytes = 48ull * 1024ull * 1024ull * 1024ull;
		hw.hip_available = true;
		hw.hip_vram_total_bytes = 32ull * 1024ull * 1024ull * 1024ull;
		hw.hip_vram_free_bytes = 31ull * 1024ull * 1024ull * 1024ull;

		for (FitExecMode m :
		     {FitExecMode::SingleCpu, FitExecMode::SingleMetal, FitExecMode::SingleHip}) {
			FitRequest r;
			r.mode_explicit = true;
			r.explicit_mode = m;
			const FitPlan p = plan_model_fit(fp, hw, r);
			CHECK(p.fits);
		}
		for (FitExecMode m :
		     {FitExecMode::LayerSplit, FitExecMode::ExpertSplit, FitExecMode::PrefillAccel,
		      FitExecMode::PrefillDecode, FitExecMode::Speculative}) {
			FitRequest r;
			r.mode_explicit = true;
			r.explicit_mode = m;
			const FitPlan p = plan_model_fit(fp, hw, r);
			CHECK(!p.fits);
			CHECK(p.reason.find("Qwen3-TTS text-to-speech models") !=
			      std::string::npos);
		}
		/* Auto policy never picks LayerSplit/ExpertSplit even if weights exceed one device */
		ModelFootprint fp_big = fp;
		fp_big.total_weight_bytes = 30ull * 1024ull * 1024ull * 1024ull;
		fp_big.shared_trunk_bytes = fp_big.total_weight_bytes;
		FitRequest r_auto;
		r_auto.policy = AutoPolicy::HipFirst;
		const FitPlan p_auto = plan_model_fit(fp_big, hw, r_auto);
		CHECK(p_auto.fits);
		CHECK(p_auto.chosen_mode == FitExecMode::SingleMetal);
	}
}

/* ---- 5. AudioWsola & audio_encode_pcm ---- */
void test_wsola_and_audio_encode()
{
	constexpr uint32_t kSr = 24000u;
	constexpr double kTwoPi = 6.28318530717958647692;

	/* 1. speed == 1.0 exact bypass with NaN/Inf sanitization */
	{
		AudioWsola w;
		w.reset(kSr, 1.0f);
		const std::vector<float> in = {
			0.25f,
			-0.5f,
			std::numeric_limits<float>::quiet_NaN(),
			std::numeric_limits<float>::infinity(),
			-std::numeric_limits<float>::infinity(),
			0.75f,
		};
		std::vector<float> out;
		w.process(in.data(), in.size(), out);
		CHECK(out.size() == in.size());
		CHECK(out[0] == 0.25f && out[1] == -0.5f && out[2] == 0.0f && out[3] == 0.0f &&
		      out[4] == 0.0f && out[5] == 0.75f);
		std::vector<float> tail;
		w.flush(tail);
		CHECK(tail.empty());
	}

	/* 2. speed == 0.5 (~2x duration) and speed == 2.0 (~0.5x duration) preserving 440 Hz pitch */
	const size_t n_in = kSr; /* 1.0 second */
	std::vector<float> sine(n_in, 0.0f);
	for (size_t i = 0u; i < n_in; ++i)
		sine[i] = 0.6f * static_cast<float>(std::sin(kTwoPi * 440.0 * i / kSr));

	auto check_pitch_and_len = [&](float speed, double expected_ratio) {
		AudioWsola w;
		w.reset(kSr, speed);
		std::vector<float> out;
		std::vector<float> tail;
		w.process(sine.data(), sine.size(), out);
		w.flush(tail);
		out.insert(out.end(), tail.begin(), tail.end());

		const double expected_len = static_cast<double>(n_in) * expected_ratio;
		CHECK(std::fabs(static_cast<double>(out.size()) - expected_len) <
		      expected_len * 0.06);
		for (float s : out)
			CHECK(std::isfinite(s) && std::fabs(s) <= 1.2f);

		const size_t margin = 600u;
		CHECK(out.size() > margin * 2u + 1000u);
		const float *mid = out.data() + margin;
		const size_t mid_n = out.size() - margin * 2u;

		double best_freq = 0.0;
		double best_pow = -1.0;
		for (int f = 100; f <= 1600; f += 10) {
			const double p = goertzel_power(mid, mid_n, kSr, static_cast<double>(f));
			if (p > best_pow) {
				best_pow = p;
				best_freq = static_cast<double>(f);
			}
		}
		CHECK(std::fabs(best_freq - 440.0) <= 15.0);
		const double p440 = goertzel_power(mid, mid_n, kSr, 440.0);
		const double p220 = goertzel_power(mid, mid_n, kSr, 220.0);
		const double p880 = goertzel_power(mid, mid_n, kSr, 880.0);
		CHECK(p440 > p220 * 20.0);
		CHECK(p440 > p880 * 20.0);
	};

	check_pitch_and_len(0.5f, 2.0);
	check_pitch_and_len(2.0f, 0.5);

	/* 3. Streaming chunked AudioWsola process() + flush() parity & smoothness */
	{
		AudioWsola batch_w;
		batch_w.reset(kSr, 0.75f);
		std::vector<float> batch_out;
		std::vector<float> batch_tail;
		batch_w.process(sine.data(), sine.size(), batch_out);
		batch_w.flush(batch_tail);
		batch_out.insert(batch_out.end(), batch_tail.begin(), batch_tail.end());

		AudioWsola stream_w;
		stream_w.reset(kSr, 0.75f);
		std::vector<float> stream_out;
		std::vector<float> chunk_out;
		const std::array<size_t, 7> chunk_sizes = {17u, 113u, 480u, 333u, 71u, 1024u, 509u};
		size_t pos = 0u;
		size_t ci = 0u;
		while (pos < sine.size()) {
			const size_t take =
				std::min(chunk_sizes[ci % chunk_sizes.size()], sine.size() - pos);
			stream_w.process(sine.data() + pos, take, chunk_out);
			stream_out.insert(stream_out.end(), chunk_out.begin(), chunk_out.end());
			pos += take;
			++ci;
		}
		stream_w.flush(chunk_out);
		stream_out.insert(stream_out.end(), chunk_out.begin(), chunk_out.end());

		CHECK(stream_out == batch_out);
		double max_delta = 0.0;
		for (size_t i = 1u; i < stream_out.size(); ++i) {
			const double d = std::fabs(static_cast<double>(stream_out[i]) -
			                           static_cast<double>(stream_out[i - 1u]));
			max_delta = std::max(max_delta, d);
		}
		CHECK(max_delta < 0.25);
	}

	/* 4. audio_encode_pcm: format parsing, WAV headers, S16LE clamping, rejections */
	{
		TtsAudioFormat fmt = TtsAudioFormat::Wav;
		CHECK(parse_tts_audio_format("wav", fmt) && fmt == TtsAudioFormat::Wav);
		CHECK(parse_tts_audio_format("  PCM ", fmt) && fmt == TtsAudioFormat::Pcm);
		CHECK(parse_tts_audio_format("FlAc", fmt) && fmt == TtsAudioFormat::Flac);
		CHECK(parse_tts_audio_format("aac", fmt) && fmt == TtsAudioFormat::Aac);
		CHECK(!parse_tts_audio_format("mp3", fmt));
		CHECK(!parse_tts_audio_format("opus", fmt));
		CHECK(!parse_tts_audio_format("", fmt));

		CHECK(std::string(tts_audio_mime_type(TtsAudioFormat::Wav)) == "audio/wav");
		CHECK(std::string(tts_audio_mime_type(TtsAudioFormat::Pcm)) == "audio/pcm");
		CHECK(std::string(tts_audio_format_name(TtsAudioFormat::Flac)) == "flac");
		CHECK(std::string(tts_audio_format_name(TtsAudioFormat::Aac)) == "aac");

		std::vector<uint8_t> hdr;
		audio_write_wav_header(24000u, 1u, 100u, false, hdr);
		CHECK(hdr.size() == 44u);
		CHECK(std::memcmp(hdr.data(), "RIFF", 4u) == 0);
		CHECK(read_u32_le(hdr.data() + 4) == 136u);
		CHECK(std::memcmp(hdr.data() + 8, "WAVEfmt ", 8u) == 0);
		CHECK(read_u32_le(hdr.data() + 16) == 16u);
		CHECK(read_u16_le(hdr.data() + 20) == 1u); /* PCM */
		CHECK(read_u16_le(hdr.data() + 22) == 1u); /* mono */
		CHECK(read_u32_le(hdr.data() + 24) == 24000u);
		CHECK(read_u32_le(hdr.data() + 28) == 48000u);
		CHECK(read_u16_le(hdr.data() + 32) == 2u);
		CHECK(read_u16_le(hdr.data() + 34) == 16u);
		CHECK(std::memcmp(hdr.data() + 36, "data", 4u) == 0);
		CHECK(read_u32_le(hdr.data() + 40) == 100u);

		std::vector<uint8_t> hdr_stream;
		audio_write_wav_header(24000u, 1u, 0u, true, hdr_stream);
		CHECK(hdr_stream.size() == 44u);
		CHECK(read_u32_le(hdr_stream.data() + 4) == 0xFFFFFFFFu);
		CHECK(read_u32_le(hdr_stream.data() + 40) == 0xFFFFFFFFu);

		const std::vector<float> pcm_in = {
			0.0f,
			1.0f,
			-1.0f,
			2.5f,
			-3.0f,
			std::numeric_limits<float>::quiet_NaN(),
			std::numeric_limits<float>::infinity(),
		};
		std::vector<uint8_t> pcm_bytes;
		std::string err;
		CHECK(audio_encode_wav_or_pcm(pcm_in.data(), pcm_in.size(), 24000u,
		                              TtsAudioFormat::Pcm, pcm_bytes, &err) == 0);
		CHECK(pcm_bytes.size() == pcm_in.size() * 2u);
		auto s16_at = [&](size_t idx) -> int16_t {
			return static_cast<int16_t>(read_u16_le(pcm_bytes.data() + idx * 2u));
		};
		CHECK(s16_at(0) == 0);
		CHECK(s16_at(1) == 32767);
		CHECK(s16_at(2) == -32767);
		CHECK(s16_at(3) == 32767);
		CHECK(s16_at(4) == -32767);
		CHECK(s16_at(5) == 0);
		CHECK(s16_at(6) == 0);

		std::vector<uint8_t> wav_bytes;
		CHECK(audio_encode_wav_or_pcm(pcm_in.data(), pcm_in.size(), 24000u,
		                              TtsAudioFormat::Wav, wav_bytes, &err) == 0);
		CHECK(wav_bytes.size() == 44u + pcm_bytes.size());
		CHECK(read_u32_le(wav_bytes.data() + 4) == 36u + pcm_bytes.size());
		CHECK(read_u32_le(wav_bytes.data() + 40) == pcm_bytes.size());
		CHECK(std::memcmp(wav_bytes.data() + 44, pcm_bytes.data(), pcm_bytes.size()) == 0);

		std::vector<uint8_t> unsupported_out;
		CHECK(audio_encode_wav_or_pcm(pcm_in.data(), pcm_in.size(), 24000u,
		                              TtsAudioFormat::Flac, unsupported_out,
		                              &err) == -ENOTSUP);
		CHECK(audio_encode_wav_or_pcm(pcm_in.data(), pcm_in.size(), 24000u,
		                              TtsAudioFormat::Aac, unsupported_out,
		                              &err) == -ENOTSUP);
	}
}

} /* namespace */

int main()
{
	test_config_parsing_and_validation();
	test_backend_exactness_and_checkpoints();
	test_tts_engine_e2e();
	test_wsola_and_audio_encode();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_tts_cpu: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("test_engine_tts_cpu: ALL PASS\n");
	return 0;
}
