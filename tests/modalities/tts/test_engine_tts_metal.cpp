/*
 * Cinder: tests/test_engine_tts_metal.cpp
 *
 * MetalTtsBackend vs CpuTtsBackend parity and validation suite
 * (run through `macrdna gpu run --device metal`):
 *   - Synthetic 0.6B (MLX 4-bit talker + F32 12 Hz decoder, >8 layers CB chunking)
 *     and 1.7B (HF BF16 with small_to_mtp_projection, odd vocab/channel tail dims)
 *   - Talker prefill + multi-step decode (including kv_len > 128 multi-tile online softmax)
 *     -> max_abs < 5e-3, exact argmax match
 *   - CodePredictor multi-group step on 0.6B and 1.7B -> max_abs < 5e-3, exact argmax match
 *   - 12 Hz Speech Tokenizer Decoder (n_frames > sliding_window & short->long realloc)
 *     -> max_abs < 5e-4
 *   - Full Qwen3TtsEngine synthesis CPU vs Metal parity
 *   - reset_talker_kv() / reset_code_predictor_kv() isolation & invalid input rejections (-EINVAL)
 */
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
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
static bool g_skip_metal = false;
static double g_worst_talker_diff = 0.0;
static double g_worst_cp_diff = 0.0;
static double g_worst_dec_diff = 0.0;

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
		std::string tmpl = std::string("/tmp/cinder_tts_mtl_") + tag + "_XXXXXX";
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

void write_tts_vocab_files(const std::filesystem::path &dir, uint32_t text_vocab_size)
{
	JsonValue vocab = JsonValue::make_object();
	int32_t id = 0;
	for (int ch = '!'; ch <= '~'; ++ch) {
		std::string s(1u, static_cast<char>(ch));
		vocab[s] = static_cast<int64_t>(id++);
	}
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
};

struct SyntheticTtsSpec {
	std::string mode_str = "custom_voice";
	std::string model_size = "0b6";
	TtsCkptDtype dtype = TtsCkptDtype::MlxQ4;
	bool mrope_interleaved = true;

	/* Talker */
	uint32_t hidden = 64u;
	uint32_t text_hidden = 64u;
	uint32_t ffn = 128u;
	uint32_t talker_layers = 10u;
	uint32_t q_heads = 4u;
	uint32_t kv_heads = 2u;
	uint32_t head_dim = 16u;
	uint32_t vocab_size = 1067u;
	uint32_t text_vocab_size = 128u;
	uint32_t max_pos = 320u;

	/* CodePredictor */
	uint32_t cp_hidden = 64u;
	uint32_t cp_ffn = 128u;
	uint32_t cp_layers = 2u;
	uint32_t cp_q_heads = 4u;
	uint32_t cp_kv_heads = 2u;
	uint32_t cp_head_dim = 16u;
	uint32_t cp_vocab_size = 35u;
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
	uint32_t dec_kv_heads = 1u;
	uint32_t dec_head_dim = 8u;
	uint32_t dec_sliding_window = 4u;
	std::vector<uint32_t> upsampling_ratios = {2u};
	std::vector<uint32_t> upsample_rates = {2u, 2u};
	uint32_t decode_upsample_rate = 8u;
	uint32_t output_sample_rate = 24000u;

	/* Generation */
	uint32_t max_new_tokens = 6u;
};

void write_synthetic_tts_checkpoint(const std::filesystem::path &dir, const SyntheticTtsSpec &sp)
{
	std::filesystem::create_directories(dir / "speech_tokenizer");
	write_tts_vocab_files(dir, sp.text_vocab_size);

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

	if (sp.dtype == TtsCkptDtype::MlxQ4) {
		JsonValue q = JsonValue::make_object();
		q["group_size"] = static_cast<int64_t>(32);
		q["bits"] = static_cast<int64_t>(4);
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
	rs["interleaved"] = sp.mrope_interleaved;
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
		tk["spk_id"] = std::move(spk);
	} else {
		tk["spk_id"] = JsonValue::make_object();
	}
	JsonValue lang = JsonValue::make_object();
	lang["English"] = static_cast<int64_t>(60);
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

	JsonValue gen = JsonValue::make_object();
	gen["temperature"] = 0.0;
	gen["top_p"] = 1.0;
	gen["top_k"] = static_cast<int64_t>(20);
	gen["repetition_penalty"] = 1.0;
	gen["subtalker_temperature"] = 0.0;
	gen["subtalker_top_p"] = 1.0;
	gen["subtalker_top_k"] = static_cast<int64_t>(20);
	gen["max_new_tokens"] = static_cast<int64_t>(sp.max_new_tokens);
	write_text_file(dir / "generation_config.json", json_stringify(gen));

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

	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 201u;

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
			add_mlx_q4_linear(entries, prefix, rows, cols, vals);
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
		/* Suppress EOS row so greedy generation emits full frames deterministically */
		std::fill_n(head_w.begin() + static_cast<size_t>(42u) * sp.hidden, sp.hidden, 0.0f);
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

	/* Speech Tokenizer 12 Hz Decoder (F32) */
	std::vector<SafetensorsEntry> dec_entries;
	auto add_dec_t = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                     const std::vector<float> &vals) {
		dec_entries.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
	};
	auto add_dec_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                       bool bias) {
		add_dec_t(prefix + ".weight", {out_d, in_d},
		          det_vec(static_cast<size_t>(out_d) * in_d, seed++, 0.05f));
		if (bias)
			add_dec_t(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};
	auto add_dec_conv1d = [&](const std::string &prefix, uint32_t out_c, uint32_t in_c,
	                          uint32_t k) {
		add_dec_t(prefix + ".weight", {out_c, in_c, k},
		          det_vec(static_cast<size_t>(out_c) * in_c * k, seed++, 0.04f));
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
	for (size_t i = 0u; i < a.size(); ++i) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return std::numeric_limits<double>::infinity();
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	}
	return m;
}

int argmax(const std::vector<float> &v)
{
	int best = 0;
	float bv = -std::numeric_limits<float>::infinity();
	for (size_t i = 0u; i < v.size(); ++i) {
		if (v[i] > bv) {
			bv = v[i];
			best = static_cast<int>(i);
		}
	}
	return best;
}

void run_parity_suite(const std::string &label, const SyntheticTtsSpec &sp,
                      uint32_t talker_prefill_n)
{
	TempDir dir(label.c_str());
	write_synthetic_tts_checkpoint(dir.path, sp);

	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(dir.path.string(), store, &err) == 0);
	CHECK(store != nullptr && store->is_open());

	ModelConfig mc;
	CHECK(store->parse_model_config(mc, &err) == 0);
	CHECK(mc.arch == ArchKind::Qwen3Tts);
	CHECK(mc.tts.valid());

	Tokenizer tok;
	CHECK(tok.load_from_store(*store, &err) == 0);

	auto cpu = create_cpu_tts_backend();
	CHECK(cpu != nullptr);
	CHECKF(cpu->init(*store, mc.tts, &err) == 0, "%s: cpu init: %s", label.c_str(),
	       err.c_str());

	if (g_skip_metal)
		return;

	auto mtl = create_metal_tts_backend();
	CHECKF(mtl != nullptr, "%s: create_metal_tts_backend failed", label.c_str());
	if (!mtl)
		return;
	CHECK(std::string(mtl->name()) == "metal");

	/* Invalid-before-init checks */
	{
		const std::vector<float> dummy_in(mc.tts.hidden_size, 0.1f);
		const std::vector<int32_t> dummy_codes(mc.tts.num_code_groups, 0);
		std::vector<float> vh, vl;
		CHECK(mtl->talker_forward(dummy_in.data(), 1u, 0u, vh, vl, &err) == -EINVAL);
		CHECK(mtl->code_predictor_step(dummy_in.data(), 1u, 0u, 0u, vl, &err) == -EINVAL);
		CHECK(mtl->decode_audio_codes(dummy_codes.data(), 1u, vl, &err) == -EINVAL);
	}

	CHECKF(mtl->init(*store, mc.tts, &err) == 0, "%s: metal init: %s", label.c_str(),
	       err.c_str());

	/* 1. Talker prefill (including kv_len > 128) + multi-step decode */
	const uint32_t H = mc.tts.hidden_size;
	const std::vector<float> tk_prefill =
		det_vec(static_cast<size_t>(talker_prefill_n) * H, 1001u, 0.25f);
	const uint32_t n_steps = 4u;
	const std::vector<float> tk_steps = det_vec(static_cast<size_t>(n_steps) * H, 1002u, 0.25f);

	std::vector<float> cpu_h_pre, cpu_l_pre;
	cpu->reset_talker_kv();
	CHECK(cpu->talker_forward(tk_prefill.data(), talker_prefill_n, 0u, cpu_h_pre, cpu_l_pre,
	                          &err) == 0);

	std::vector<std::vector<float>> cpu_h_steps(n_steps), cpu_l_steps(n_steps);
	for (uint32_t s = 0u; s < n_steps; ++s) {
		CHECK(cpu->talker_forward(tk_steps.data() + static_cast<size_t>(s) * H, 1u,
		                          talker_prefill_n + s, cpu_h_steps[s], cpu_l_steps[s],
		                          &err) == 0);
	}

	std::vector<float> mtl_h_pre, mtl_l_pre;
	mtl->reset_talker_kv();
	CHECKF(mtl->talker_forward(tk_prefill.data(), talker_prefill_n, 0u, mtl_h_pre, mtl_l_pre,
	                           &err) == 0,
	       "%s: metal talker prefill: %s", label.c_str(), err.c_str());

	const double tk_pre_h_diff = max_abs_diff(mtl_h_pre, cpu_h_pre);
	const double tk_pre_l_diff = max_abs_diff(mtl_l_pre, cpu_l_pre);
	g_worst_talker_diff = std::max({g_worst_talker_diff, tk_pre_h_diff, tk_pre_l_diff});
	CHECKF(tk_pre_h_diff < 5e-3, "%s: talker prefill hidden max_abs=%.3e", label.c_str(),
	       tk_pre_h_diff);
	CHECKF(tk_pre_l_diff < 5e-3, "%s: talker prefill logits max_abs=%.3e", label.c_str(),
	       tk_pre_l_diff);
	CHECKF(argmax(mtl_l_pre) == argmax(cpu_l_pre),
	       "%s: talker prefill argmax mismatch (%d vs %d)", label.c_str(), argmax(mtl_l_pre),
	       argmax(cpu_l_pre));

	std::vector<std::vector<float>> mtl_h_steps(n_steps), mtl_l_steps(n_steps);
	for (uint32_t s = 0u; s < n_steps; ++s) {
		CHECKF(mtl->talker_forward(tk_steps.data() + static_cast<size_t>(s) * H, 1u,
		                           talker_prefill_n + s, mtl_h_steps[s], mtl_l_steps[s],
		                           &err) == 0,
		       "%s: metal talker step %u: %s", label.c_str(), s, err.c_str());
		const double hd = max_abs_diff(mtl_h_steps[s], cpu_h_steps[s]);
		const double ld = max_abs_diff(mtl_l_steps[s], cpu_l_steps[s]);
		g_worst_talker_diff = std::max({g_worst_talker_diff, hd, ld});
		CHECKF(hd < 5e-3, "%s: talker step %u hidden max_abs=%.3e", label.c_str(), s, hd);
		CHECKF(ld < 5e-3, "%s: talker step %u logits max_abs=%.3e", label.c_str(), s, ld);
		CHECKF(argmax(mtl_l_steps[s]) == argmax(cpu_l_steps[s]),
		       "%s: talker step %u argmax mismatch (%d vs %d)", label.c_str(), s,
		       argmax(mtl_l_steps[s]), argmax(cpu_l_steps[s]));
	}

	/* reset_talker_kv() hygiene: pollute KV then replay and verify identical output */
	{
		const std::vector<float> noise = det_vec(4u * H, 7777u, 0.5f);
		std::vector<float> nh, nl;
		mtl->reset_talker_kv();
		CHECK(mtl->talker_forward(noise.data(), 4u, 0u, nh, nl, &err) == 0);
		mtl->reset_talker_kv();
		std::vector<float> rh, rl;
		CHECK(mtl->talker_forward(tk_prefill.data(), talker_prefill_n, 0u, rh, rl, &err) ==
		      0);
		CHECKF(max_abs_diff(rh, mtl_h_pre) < 1e-6, "%s: talker reset hidden diverged",
		       label.c_str());
		CHECKF(max_abs_diff(rl, mtl_l_pre) < 1e-6, "%s: talker reset logits diverged",
		       label.c_str());
	}

	/* 2. CodePredictor multi-group step */
	const std::vector<float> cp_in2 = det_vec(2u * H, 2001u, 0.2f);
	const std::vector<float> cp_g1 = det_vec(H, 2002u, 0.2f);
	const std::vector<float> cp_g2 = det_vec(H, 2003u, 0.2f);

	std::array<std::vector<float>, 3> cpu_cp, mtl_cp;
	cpu->reset_code_predictor_kv();
	CHECK(cpu->code_predictor_step(cp_in2.data(), 2u, 0u, 0u, cpu_cp[0], &err) == 0);
	CHECK(cpu->code_predictor_step(cp_g1.data(), 1u, 2u, 1u, cpu_cp[1], &err) == 0);
	CHECK(cpu->code_predictor_step(cp_g2.data(), 1u, 3u, 2u, cpu_cp[2], &err) == 0);

	mtl->reset_code_predictor_kv();
	CHECK(mtl->code_predictor_step(cp_in2.data(), 2u, 0u, 0u, mtl_cp[0], &err) == 0);
	CHECK(mtl->code_predictor_step(cp_g1.data(), 1u, 2u, 1u, mtl_cp[1], &err) == 0);
	CHECK(mtl->code_predictor_step(cp_g2.data(), 1u, 3u, 2u, mtl_cp[2], &err) == 0);

	for (size_t g = 0u; g < 3u; ++g) {
		const double d = max_abs_diff(mtl_cp[g], cpu_cp[g]);
		g_worst_cp_diff = std::max(g_worst_cp_diff, d);
		CHECKF(d < 5e-3, "%s: cp group %zu max_abs=%.3e", label.c_str(), g, d);
		CHECKF(argmax(mtl_cp[g]) == argmax(cpu_cp[g]),
		       "%s: cp group %zu argmax mismatch (%d vs %d)", label.c_str(), g,
		       argmax(mtl_cp[g]), argmax(cpu_cp[g]));
	}

	/* reset_code_predictor_kv() hygiene */
	{
		const std::vector<float> noise = det_vec(2u * H, 8888u, 0.4f);
		std::vector<float> nl;
		mtl->reset_code_predictor_kv();
		CHECK(mtl->code_predictor_step(noise.data(), 2u, 0u, 0u, nl, &err) == 0);
		mtl->reset_code_predictor_kv();
		std::vector<float> r0, r1;
		CHECK(mtl->code_predictor_step(cp_in2.data(), 2u, 0u, 0u, r0, &err) == 0);
		CHECK(mtl->code_predictor_step(cp_g1.data(), 1u, 2u, 1u, r1, &err) == 0);
		CHECKF(max_abs_diff(r0, mtl_cp[0]) < 1e-6, "%s: cp reset g0 diverged",
		       label.c_str());
		CHECKF(max_abs_diff(r1, mtl_cp[1]) < 1e-6, "%s: cp reset g1 diverged",
		       label.c_str());
	}

	/* 3. 12 Hz Speech Tokenizer Decoder (short -> long > sliding_window -> shorter -> longer) */
	for (uint32_t n_frames : {1u, 12u, 3u, 20u}) {
		const uint32_t G = mc.tts.num_code_groups;
		std::vector<int32_t> codes(static_cast<size_t>(n_frames) * G, 0);
		for (uint32_t t = 0u; t < n_frames; ++t) {
			for (uint32_t g = 0u; g < G; ++g) {
				codes[static_cast<size_t>(t) * G + g] = static_cast<int32_t>(
					(t * 7u + g * 13u + 3u) % mc.tts.dec_codebook_size);
			}
		}

		std::vector<float> cpu_pcm, mtl_pcm;
		CHECK(cpu->decode_audio_codes(codes.data(), n_frames, cpu_pcm, &err) == 0);
		CHECKF(mtl->decode_audio_codes(codes.data(), n_frames, mtl_pcm, &err) == 0,
		       "%s: metal decode n_frames=%u: %s", label.c_str(), n_frames, err.c_str());
		CHECK(mtl_pcm.size() ==
		      static_cast<size_t>(n_frames) * mc.tts.decode_upsample_rate);
		for (float s : mtl_pcm) {
			if (!std::isfinite(s) || s < -1.0f || s > 1.0f) {
				CHECK(false);
				break;
			}
		}
		const double pcm_diff = max_abs_diff(mtl_pcm, cpu_pcm);
		g_worst_dec_diff = std::max(g_worst_dec_diff, pcm_diff);
		CHECKF(pcm_diff < 5e-4, "%s: decoder n_frames=%u max_abs=%.3e (>= 5e-4)",
		       label.c_str(), n_frames, pcm_diff);
	}

	/* 4. Full Qwen3TtsEngine synthesis CPU vs Metal parity */
	{
		Qwen3TtsEngine eng_cpu, eng_mtl;
		CHECK(eng_cpu.init(*store, mc.tts, tok, create_cpu_tts_backend(), &err) == 0);
		CHECK(eng_mtl.init(*store, mc.tts, tok, create_metal_tts_backend(), &err) == 0);
		CHECK(std::string(eng_mtl.backend_name()) == "metal");

		TtsRequest req;
		req.input = "Hello world!";
		req.voice = sp.mode_str == "custom_voice" ? "vivian" : "";
		req.instructions = sp.mode_str == "voice_design" ? "Warm steady voice." : "";
		req.language = "en";
		req.temperature = 0.0f;
		req.subtalker_temperature = 0.0f;
		req.repetition_penalty = 1.0f;
		req.has_seed = true;
		req.seed = 42u;

		TtsResult res_cpu, res_mtl;
		CHECKF(eng_cpu.synthesize(req, res_cpu, &err) == 0, "%s: cpu synth: %s",
		       label.c_str(), err.c_str());
		CHECKF(eng_mtl.synthesize(req, res_mtl, &err) == 0, "%s: metal synth: %s",
		       label.c_str(), err.c_str());

		CHECK(res_mtl.sample_rate == mc.tts.output_sample_rate);
		CHECK(res_mtl.n_codec_frames == res_cpu.n_codec_frames);
		CHECK(res_mtl.pcm_24k.size() == res_cpu.pcm_24k.size());
		const double e2e_diff = max_abs_diff(res_mtl.pcm_24k, res_cpu.pcm_24k);
		g_worst_dec_diff = std::max(g_worst_dec_diff, e2e_diff);
		CHECKF(e2e_diff < 5e-4, "%s: engine synthesize max_abs=%.3e (>= 5e-4)",
		       label.c_str(), e2e_diff);
	}

	/* 5. Invalid input rejections (-EINVAL) */
	{
		const std::vector<float> one(H, 0.1f);
		std::vector<float> vh, vl;
		CHECK(mtl->talker_forward(nullptr, 1u, 0u, vh, vl, &err) == -EINVAL);
		CHECK(mtl->talker_forward(one.data(), 0u, 0u, vh, vl, &err) == -EINVAL);
		CHECK(mtl->talker_forward(one.data(), 1u, mc.tts.max_position_embeddings, vh, vl,
		                          &err) == -EINVAL);

		CHECK(mtl->code_predictor_step(nullptr, 1u, 0u, 0u, vl, &err) == -EINVAL);
		CHECK(mtl->code_predictor_step(one.data(), 0u, 0u, 0u, vl, &err) == -EINVAL);
		CHECK(mtl->code_predictor_step(one.data(), 1u, 64u, 0u, vl, &err) == -EINVAL);
		CHECK(mtl->code_predictor_step(one.data(), 1u, 0u, mc.tts.num_code_groups - 1u, vl,
		                               &err) == -EINVAL);

		std::vector<int32_t> bad_codes(mc.tts.num_code_groups, 0);
		CHECK(mtl->decode_audio_codes(nullptr, 1u, vl, &err) == -EINVAL);
		CHECK(mtl->decode_audio_codes(bad_codes.data(), 0u, vl, &err) == -EINVAL);
		CHECK(mtl->decode_audio_codes(bad_codes.data(), 0x10000000u, vl, &err) == -EINVAL);
		bad_codes[0] = -1;
		CHECK(mtl->decode_audio_codes(bad_codes.data(), 1u, vl, &err) == -EINVAL);
		bad_codes[0] = static_cast<int32_t>(mc.tts.dec_codebook_size);
		CHECK(mtl->decode_audio_codes(bad_codes.data(), 1u, vl, &err) == -EINVAL);
	}

	/* 6. Re-init on already-initialized MetalTtsBackend (clean unload + preserved parity) */
	{
		CHECKF(mtl->init(*store, mc.tts, &err) == 0, "%s: metal re-init: %s", label.c_str(),
		       err.c_str());

		std::vector<float> re_h, re_l;
		CHECK(mtl->talker_forward(tk_prefill.data(), talker_prefill_n, 0u, re_h, re_l,
		                          &err) == 0);
		CHECKF(max_abs_diff(re_h, cpu_h_pre) < 5e-3,
		       "%s: re-init talker hidden max_abs=%.3e", label.c_str(),
		       max_abs_diff(re_h, cpu_h_pre));
		CHECKF(max_abs_diff(re_l, cpu_l_pre) < 5e-3,
		       "%s: re-init talker logits max_abs=%.3e", label.c_str(),
		       max_abs_diff(re_l, cpu_l_pre));

		std::vector<float> re_cp;
		CHECK(mtl->code_predictor_step(cp_in2.data(), 2u, 0u, 0u, re_cp, &err) == 0);
		CHECKF(max_abs_diff(re_cp, cpu_cp[0]) < 5e-3, "%s: re-init cp logits max_abs=%.3e",
		       label.c_str(), max_abs_diff(re_cp, cpu_cp[0]));

		const uint32_t n_frames = 4u;
		const uint32_t G = mc.tts.num_code_groups;
		std::vector<int32_t> codes(static_cast<size_t>(n_frames) * G, 1);
		std::vector<float> cpu_dec_re, mtl_dec_re;
		CHECK(cpu->decode_audio_codes(codes.data(), n_frames, cpu_dec_re, &err) == 0);
		CHECK(mtl->decode_audio_codes(codes.data(), n_frames, mtl_dec_re, &err) == 0);
		CHECKF(max_abs_diff(mtl_dec_re, cpu_dec_re) < 5e-4,
		       "%s: re-init decoder max_abs=%.3e", label.c_str(),
		       max_abs_diff(mtl_dec_re, cpu_dec_re));
	}
}

} /* namespace */

int main()
{
	const char *skip_env = std::getenv("CINDER_TEST_SKIP_METAL");
	g_skip_metal = (skip_env && std::strcmp(skip_env, "1") == 0);

	/* 1. 0.6B-style MLX 4-bit Talker (10 layers -> CB chunking, kv_len > 128) + F32 12 Hz Decoder */
	SyntheticTtsSpec sp_06;
	sp_06.mode_str = "custom_voice";
	sp_06.model_size = "0b6";
	sp_06.dtype = TtsCkptDtype::MlxQ4;
	sp_06.mrope_interleaved = true;
	sp_06.talker_layers = 10u;
	sp_06.max_pos = 320u;
	run_parity_suite("0b6_mlx_q4_long_kv", sp_06, /*talker_prefill_n=*/140u);

	/* 2. 1.7B-style HF BF16 with small_to_mtp_projection, NeoX RoPE, and odd dims */
	SyntheticTtsSpec sp_17;
	sp_17.mode_str = "voice_design";
	sp_17.model_size = "1b7";
	sp_17.dtype = TtsCkptDtype::BF16;
	sp_17.mrope_interleaved = false;
	sp_17.hidden = 48u;
	sp_17.text_hidden = 48u;
	sp_17.ffn = 96u;
	sp_17.talker_layers = 2u;
	sp_17.q_heads = 3u;
	sp_17.kv_heads = 1u;
	sp_17.head_dim = 16u;
	sp_17.vocab_size = 1075u;
	sp_17.max_pos = 128u;
	sp_17.cp_hidden = 36u;
	sp_17.cp_ffn = 72u;
	sp_17.cp_layers = 2u;
	sp_17.cp_q_heads = 3u;
	sp_17.cp_kv_heads = 1u;
	sp_17.cp_head_dim = 12u;
	sp_17.cp_vocab_size = 37u;
	sp_17.dec_codebook_dim = 18u;
	sp_17.dec_codebook_size = 43u;
	sp_17.dec_latent_dim = 18u;
	sp_17.dec_decoder_dim = 48u;
	sp_17.dec_hidden = 20u;
	sp_17.dec_ffn = 40u;
	sp_17.dec_layers = 2u;
	sp_17.dec_q_heads = 2u;
	sp_17.dec_kv_heads = 1u;
	sp_17.dec_head_dim = 10u;
	sp_17.dec_sliding_window = 6u;
	sp_17.upsampling_ratios = {2u, 2u};
	sp_17.upsample_rates = {3u, 2u};
	sp_17.decode_upsample_rate = 24u;
	run_parity_suite("1b7_bf16_odd", sp_17, /*talker_prefill_n=*/12u);

	if (g_failures == 0) {
		std::printf("test_engine_tts_metal: PASS%s (worst max_abs: talker=%.3e, "
		            "code_predictor=%.3e, decoder=%.3e)\n",
		            g_skip_metal ? " (CPU-only)" : "", g_worst_talker_diff, g_worst_cp_diff,
		            g_worst_dec_diff);
	} else {
		std::fprintf(stderr, "test_engine_tts_metal: %d failure(s)\n", g_failures);
	}
	return g_failures == 0 ? 0 : 1;
}
