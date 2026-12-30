/*
 * Cinder: tests/test_engine_tts_hip.cpp
 *
 * Mock-HIP (offline ASan/UBSan) and live-R9700 parity tests for HipTtsBackend:
 *   - Synthetic 0.6B-style (BF16, no small_to_mtp_projection) and 1.7B-style
 *     (F32, with small_to_mtp_projection) Qwen3-TTS checkpoints + 12 Hz decoder
 *   - Verification of all 17 tts_* kernel resolutions, decoded launch args,
 *     Talker prefill/decode/reset_talker_kv, CodePredictor small_to_mtp +
 *     per-group cp_lm_heads + reset_code_predictor_kv, and 12 Hz Decoder
 *     (RVQ, pre_conv, sliding-window pre_transformer, upsample ConvNeXt,
 *     BigVGAN SnakeBeta + dilated ResUnits + clamp)
 *   - Scratch growth & reuse (no reallocation on smaller shapes)
 *   - Fault injection rollback (hipMalloc, hipModuleGetFunction, hipMemsetAsync,
 *     hipModuleLaunchKernel) with zero leaks / zero pending async ops
 *   - Live R9700 CPU-vs-HIP numerical parity when an R9700 is attached
 */

#include "formats/hf_config.h"
#include "base/json.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"
#include "formats/model_store.h"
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
#include <dlfcn.h>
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

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(a, b)                                                                             \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(a);                                    \
		const long long b_ = static_cast<long long>(b);                                    \
		if (a_ != b_) {                                                                    \
			std::fprintf(stderr, "FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__,    \
			             __LINE__, #a, #b, a_, b_);                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_tts_hip_") + tag + "_XXXXXX";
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

std::vector<uint8_t> bf16_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(uint16_t));
	for (size_t i = 0u; i < v.size(); ++i) {
		const uint16_t h = float_to_bf16(v[i]);
		std::memcpy(out.data() + i * 2u, &h, 2u);
	}
	return out;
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

void write_tts_vocab_files(const std::filesystem::path &dir)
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
}

struct SyntheticTtsSpec {
	std::string mode_str = "custom_voice";
	std::string model_size = "0b6";
	bool bf16 = true;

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
	bool mrope_interleaved = true;

	uint32_t cp_hidden = 32u;
	uint32_t cp_ffn = 64u;
	uint32_t cp_layers = 2u;
	uint32_t cp_q_heads = 2u;
	uint32_t cp_kv_heads = 1u;
	uint32_t cp_head_dim = 16u;
	uint32_t cp_vocab_size = 32u;
	uint32_t num_code_groups = 4u;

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
};

void write_synthetic_tts_checkpoint(const std::filesystem::path &dir, const SyntheticTtsSpec &sp)
{
	std::filesystem::create_directories(dir / "speech_tokenizer");
	write_tts_vocab_files(dir);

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

	JsonValue spk = JsonValue::make_object();
	if (sp.mode_str == "custom_voice")
		spk["Vivian"] = static_cast<int64_t>(50);
	tk["spk_id"] = std::move(spk);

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
	gen["temperature"] = 0.9;
	gen["top_p"] = 1.0;
	gen["top_k"] = static_cast<int64_t>(20);
	gen["repetition_penalty"] = 1.05;
	gen["subtalker_temperature"] = 0.9;
	gen["subtalker_top_p"] = 1.0;
	gen["subtalker_top_k"] = static_cast<int64_t>(20);
	gen["max_new_tokens"] = static_cast<int64_t>(16);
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

	uint32_t seed = 100u;
	std::vector<SafetensorsEntry> entries;
	auto add_t = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                 const std::vector<float> &vals) {
		if (sp.bf16) {
			entries.push_back(SafetensorsEntry{name, "BF16", shape, bf16_bytes(vals)});
		} else {
			entries.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
		}
	};
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d, bool bias) {
		add_t(prefix + ".weight", {out_d, in_d},
		      det_vec(static_cast<size_t>(out_d) * in_d, seed++, 0.05f));
		if (bias)
			add_t(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};

	add_t("talker.model.text_embedding.weight", {sp.text_vocab_size, sp.text_hidden},
	      det_vec(static_cast<size_t>(sp.text_vocab_size) * sp.text_hidden, seed++, 0.05f));
	add_lin("talker.text_projection.linear_fc1", sp.text_hidden, sp.text_hidden, true);
	add_lin("talker.text_projection.linear_fc2", sp.hidden, sp.text_hidden, true);
	add_t("talker.model.codec_embedding.weight", {sp.vocab_size, sp.hidden},
	      det_vec(static_cast<size_t>(sp.vocab_size) * sp.hidden, seed++, 0.05f));

	for (uint32_t g = 0u; g < sp.num_code_groups - 1u; ++g) {
		add_t("talker.code_predictor.model.codec_embedding." + std::to_string(g) +
		              ".weight",
		      {sp.cp_vocab_size, sp.hidden},
		      det_vec(static_cast<size_t>(sp.cp_vocab_size) * sp.hidden, seed++, 0.05f));
	}

	const uint32_t t_qdim = sp.q_heads * sp.head_dim;
	const uint32_t t_kvdim = sp.kv_heads * sp.head_dim;
	for (uint32_t l = 0u; l < sp.talker_layers; ++l) {
		const std::string p = "talker.model.layers." + std::to_string(l) + ".";
		add_t(p + "input_layernorm.weight", {sp.hidden},
		      det_pos_vec(sp.hidden, seed++, 0.8f, 1.2f));
		add_t(p + "post_attention_layernorm.weight", {sp.hidden},
		      det_pos_vec(sp.hidden, seed++, 0.8f, 1.2f));
		add_t(p + "self_attn.q_norm.weight", {sp.head_dim},
		      det_pos_vec(sp.head_dim, seed++, 0.8f, 1.2f));
		add_t(p + "self_attn.k_norm.weight", {sp.head_dim},
		      det_pos_vec(sp.head_dim, seed++, 0.8f, 1.2f));
		add_lin(p + "self_attn.q_proj", t_qdim, sp.hidden, false);
		add_lin(p + "self_attn.k_proj", t_kvdim, sp.hidden, false);
		add_lin(p + "self_attn.v_proj", t_kvdim, sp.hidden, false);
		add_lin(p + "self_attn.o_proj", sp.hidden, t_qdim, false);
		add_lin(p + "mlp.gate_proj", sp.ffn, sp.hidden, false);
		add_lin(p + "mlp.up_proj", sp.ffn, sp.hidden, false);
		add_lin(p + "mlp.down_proj", sp.hidden, sp.ffn, false);
	}
	add_t("talker.model.norm.weight", {sp.hidden}, det_pos_vec(sp.hidden, seed++, 0.8f, 1.2f));
	add_lin("talker.codec_head", sp.vocab_size, sp.hidden, false);

	if (sp.hidden != sp.cp_hidden) {
		add_lin("talker.code_predictor.small_to_mtp_projection", sp.cp_hidden, sp.hidden,
		        true);
	}

	const uint32_t cp_qdim = sp.cp_q_heads * sp.cp_head_dim;
	const uint32_t cp_kvdim = sp.cp_kv_heads * sp.cp_head_dim;
	for (uint32_t l = 0u; l < sp.cp_layers; ++l) {
		const std::string p =
			"talker.code_predictor.model.layers." + std::to_string(l) + ".";
		add_t(p + "input_layernorm.weight", {sp.cp_hidden},
		      det_pos_vec(sp.cp_hidden, seed++, 0.8f, 1.2f));
		add_t(p + "post_attention_layernorm.weight", {sp.cp_hidden},
		      det_pos_vec(sp.cp_hidden, seed++, 0.8f, 1.2f));
		add_t(p + "self_attn.q_norm.weight", {sp.cp_head_dim},
		      det_pos_vec(sp.cp_head_dim, seed++, 0.8f, 1.2f));
		add_t(p + "self_attn.k_norm.weight", {sp.cp_head_dim},
		      det_pos_vec(sp.cp_head_dim, seed++, 0.8f, 1.2f));
		add_lin(p + "self_attn.q_proj", cp_qdim, sp.cp_hidden, false);
		add_lin(p + "self_attn.k_proj", cp_kvdim, sp.cp_hidden, false);
		add_lin(p + "self_attn.v_proj", cp_kvdim, sp.cp_hidden, false);
		add_lin(p + "self_attn.o_proj", sp.cp_hidden, cp_qdim, false);
		add_lin(p + "mlp.gate_proj", sp.cp_ffn, sp.cp_hidden, false);
		add_lin(p + "mlp.up_proj", sp.cp_ffn, sp.cp_hidden, false);
		add_lin(p + "mlp.down_proj", sp.cp_hidden, sp.cp_ffn, false);
	}
	add_t("talker.code_predictor.model.norm.weight", {sp.cp_hidden},
	      det_pos_vec(sp.cp_hidden, seed++, 0.8f, 1.2f));
	for (uint32_t g = 0u; g < sp.num_code_groups - 1u; ++g) {
		add_lin("talker.code_predictor.lm_head." + std::to_string(g), sp.cp_vocab_size,
		        sp.cp_hidden, false);
	}
	write_safetensors_file(dir / "model.safetensors", entries);

	/* speech_tokenizer/model.safetensors */
	std::vector<SafetensorsEntry> dec_entries;
	auto add_dec_t = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                     const std::vector<float> &vals) {
		if (sp.bf16) {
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

struct TtsCase {
	std::string name;
	std::unique_ptr<TempDir> dir;
	std::unique_ptr<ModelStore> store;
	ModelConfig mc;
	std::vector<float> talker_embeds;
	std::vector<float> talker_step;
	std::vector<float> cp_embeds2;
	std::vector<float> cp_step1;
	std::vector<int32_t> codes;
	uint32_t talker_prefill_len = 5u;
	uint32_t dec_frames = 6u;
};

std::unique_ptr<TtsCase> make_tts_case(const char *tag, const SyntheticTtsSpec &sp)
{
	auto c = std::make_unique<TtsCase>();
	c->name = tag;
	c->dir = std::make_unique<TempDir>(tag);
	write_synthetic_tts_checkpoint(c->dir->path, sp);
	std::string err;
	const int rc = open_model_store(c->dir->path.string(), c->store, &err);
	if (rc != 0 || !c->store || !c->store->is_open() ||
	    c->store->parse_model_config(c->mc, &err) != 0) {
		std::fprintf(stderr, "FAIL make_tts_case(%s): %s\n", tag, err.c_str());
		g_failures++;
		return c;
	}
	if (!c->mc.tts.valid()) {
		std::fprintf(stderr, "FAIL make_tts_case(%s): invalid tts config\n", tag);
		g_failures++;
	}
	c->talker_embeds =
		det_vec(static_cast<size_t>(c->talker_prefill_len) * sp.hidden, 501u, 0.2f);
	c->talker_step = det_vec(sp.hidden, 502u, 0.2f);
	c->cp_embeds2 = det_vec(static_cast<size_t>(2u) * sp.hidden, 503u, 0.2f);
	c->cp_step1 = det_vec(sp.hidden, 504u, 0.2f);
	c->codes.resize(static_cast<size_t>(c->dec_frames) * sp.num_code_groups);
	for (uint32_t t = 0u; t < c->dec_frames; ++t) {
		for (uint32_t g = 0u; g < sp.num_code_groups; ++g) {
			c->codes[static_cast<size_t>(t) * sp.num_code_groups + g] =
				static_cast<int32_t>((t * 7u + g * 5u + 3u) % sp.dec_codebook_size);
		}
	}
	return c;
}

struct MockCtx {
	void *dl = nullptr;
	mock_hip_state *(*get_state)() = nullptr;
	void (*reset_state)() = nullptr;
	const char *(*function_name)(int) = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;
};

template <typename Fn> bool load_mock_sym(void *dl, const char *name, Fn &out)
{
	void *sym = dlsym(dl, name);
	if (!sym) {
		std::fprintf(stderr, "FAIL: missing mock symbol '%s'\n", name);
		g_failures++;
		return false;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

void register_tts_signatures(const MockCtx &mc)
{
	struct SigSpec {
		const char *name;
		const char *sig;
	};
	static const SigSpec kSigs[] = {
		{"tts_rmsnorm_f32", "pppuuf"},
		{"tts_qk_norm_rope_f32", "ppppppuuuuufu"},
		{"tts_gemm_f16", "ppppuuuuu"},
		{"tts_gemv_f16", "ppppuuuu"},
		{"tts_gemm_f32", "ppppuuuuu"},
		{"tts_swiglu_f32", "pppQ"},
		{"tts_gqa_attn_f32", "ppppuuuuuuu"},
		{"tts_layer_scale_add_f32", "pppuu"},
		{"tts_rvq_lookup_f32", "pppppuuuu"},
		{"tts_transpose_f32", "ppuu"},
		{"tts_causal_conv1d_f32", "ppppuuuuuuu"},
		{"tts_causal_conv_transpose1d_f32", "ppppuuuuuu"},
		{"tts_snake_beta_f32", "ppppuu"},
		{"tts_layernorm_f32", "ppppuuf"},
		{"tts_gelu_exact_f32", "ppQ"},
		{"tts_gamma_res_add_f32", "pppuu"},
		{"tts_clamp_f32", "ppQff"},
	};
	for (const auto &s : kSigs)
		CHECK_EQ(mc.set_signature(s.name, s.sig), 0);
}

std::vector<const mock_hip_launch_record *> find_launches(const mock_hip_state *s, const char *name)
{
	std::vector<const mock_hip_launch_record *> out;
	for (int i = 0; i < s->launch_log_count; ++i) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			out.push_back(&s->launch_log[i]);
	}
	return out;
}

bool function_resolved(const MockCtx &mc, const char *name)
{
	const mock_hip_state *s = mc.get_state();
	for (int i = 0; i < s->get_fn_calls; ++i) {
		if (std::strcmp(mc.function_name(i), name) == 0)
			return true;
	}
	return false;
}

uint32_t f32_bits(float v)
{
	uint32_t u = 0u;
	std::memcpy(&u, &v, sizeof(u));
	return u;
}

void write_dummy_hsaco(const std::filesystem::path &p)
{
	std::vector<uint8_t> buf(128u, 0u);
	buf[0] = 0x7Fu;
	buf[1] = 'E';
	buf[2] = 'L';
	buf[3] = 'F';
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(buf.data()),
	        static_cast<std::streamsize>(buf.size()));
}

void run_mock_case(const MockCtx &mc, TtsCase &c, bool expect_mtp)
{
	std::printf("[mock] HipTtsBackend: %s (mtp=%d, interleaved=%d)\n", c.name.c_str(),
	            expect_mtp ? 1 : 0, c.mc.tts.mrope_interleaved ? 1 : 0);

	mc.reset_state();
	mock_hip_state *s = mc.get_state();
	std::string err;

	auto be = create_hip_tts_backend();
	REQUIRE(be != nullptr);
	CHECK(std::strcmp(be->name(), "hip") == 0);

	/* Pre-init calls reject with -EINVAL */
	{
		std::vector<float> h_out;
		std::vector<float> logits;
		std::vector<float> pcm;
		CHECK_EQ(be->talker_forward(c.talker_embeds.data(), 1u, 0u, h_out, logits, &err),
		         -EINVAL);
		CHECK_EQ(be->code_predictor_step(c.cp_step1.data(), 1u, 0u, 0u, logits, &err),
		         -EINVAL);
		CHECK_EQ(be->decode_audio_codes(c.codes.data(), 1u, pcm, &err), -EINVAL);
	}

	REQUIRE(be->init(*c.store, c.mc.tts, &err) == 0);
	CHECK_EQ(s->module_load_count, 1);
	CHECK(s->active_allocs > 0);
	CHECK(s->h2d_memcpy_count > 0);
	CHECK(s->h2d_memcpy_bytes > 0u);
	CHECK_EQ(s->pending_async_ops, 0);

	static const char *const kExpectedKernels[] = {
		"tts_rmsnorm_f32",       "tts_qk_norm_rope_f32",
		"tts_gemm_f16",          "tts_gemv_f16",
		"tts_gemm_f32",          "tts_swiglu_f32",
		"tts_gqa_attn_f32",      "tts_layer_scale_add_f32",
		"tts_rvq_lookup_f32",    "tts_transpose_f32",
		"tts_causal_conv1d_f32", "tts_causal_conv_transpose1d_f32",
		"tts_snake_beta_f32",    "tts_layernorm_f32",
		"tts_gelu_exact_f32",    "tts_gamma_res_add_f32",
		"tts_clamp_f32",
	};
	for (const char *kname : kExpectedKernels)
		CHECK(function_resolved(mc, kname));

	/* 1. Talker prefill (n_tokens = 5, start_pos = 0) */
	std::vector<float> tk_h;
	std::vector<float> tk_logits;
	s->launch_log_count = 0;
	REQUIRE(be->talker_forward(c.talker_embeds.data(), c.talker_prefill_len, 0u, tk_h,
	                           tk_logits, &err) == 0);
	CHECK_EQ(tk_h.size(), c.mc.tts.hidden_size);
	CHECK_EQ(tk_logits.size(), c.mc.tts.vocab_size);
	CHECK_EQ(s->pending_async_ops, 0);

	const auto tk_rope = find_launches(s, "tts_qk_norm_rope_f32");
	const auto tk_gqa = find_launches(s, "tts_gqa_attn_f32");
	const auto tk_gemm = find_launches(s, "tts_gemm_f16");
	const auto tk_gemv = find_launches(s, "tts_gemv_f16");
	const auto tk_swiglu = find_launches(s, "tts_swiglu_f32");
	REQUIRE(tk_rope.size() == c.mc.tts.num_hidden_layers);
	REQUIRE(tk_gqa.size() == c.mc.tts.num_hidden_layers);
	REQUIRE(tk_swiglu.size() == c.mc.tts.num_hidden_layers);
	CHECK_EQ(tk_gemm.size(), static_cast<size_t>(c.mc.tts.num_hidden_layers * 7u));
	CHECK_EQ(tk_gemv.size(), 1u); /* talker_codec_head */

	std::vector<unsigned long long> tk_k_ptrs(c.mc.tts.num_hidden_layers);
	std::vector<unsigned long long> tk_v_ptrs(c.mc.tts.num_hidden_layers);
	for (uint32_t l = 0u; l < c.mc.tts.num_hidden_layers; ++l) {
		CHECK_EQ(tk_rope[l]->n_args, 13);
		CHECK(tk_rope[l]->args[3] != 0ull); /* q_norm non-null */
		CHECK(tk_rope[l]->args[4] != 0ull); /* k_norm non-null */
		CHECK_EQ(tk_rope[l]->args[6], c.talker_prefill_len);
		CHECK_EQ(tk_rope[l]->args[7], 0u);
		CHECK_EQ(tk_rope[l]->args[8], c.mc.tts.num_attention_heads);
		CHECK_EQ(tk_rope[l]->args[9], c.mc.tts.num_key_value_heads);
		CHECK_EQ(tk_rope[l]->args[10], c.mc.tts.head_dim);
		CHECK_EQ(tk_rope[l]->args[12], 0u); /* NeoX half-split RoPE */

		CHECK_EQ(tk_gqa[l]->n_args, 11);
		tk_k_ptrs[l] = tk_gqa[l]->args[1];
		tk_v_ptrs[l] = tk_gqa[l]->args[2];
		CHECK_EQ(tk_rope[l]->args[2], tk_k_ptrs[l]);
		CHECK_EQ(tk_gqa[l]->args[4], c.talker_prefill_len);
		CHECK_EQ(tk_gqa[l]->args[5], 0u);
		CHECK_EQ(tk_gqa[l]->args[6], c.talker_prefill_len);
		CHECK_EQ(tk_gqa[l]->args[7], c.mc.tts.num_attention_heads);
		CHECK_EQ(tk_gqa[l]->args[8], c.mc.tts.num_key_value_heads);
		CHECK_EQ(tk_gqa[l]->args[9], c.mc.tts.head_dim);
		CHECK_EQ(tk_gqa[l]->args[10], 0u);
	}

	/* 2. Talker single-step decode (start_pos = 5) uses GEMV fast path */
	s->launch_log_count = 0;
	const int tk_allocs_before_step = s->malloc_count;
	REQUIRE(be->talker_forward(c.talker_step.data(), 1u, c.talker_prefill_len, tk_h, tk_logits,
	                           &err) == 0);
	CHECK_EQ(s->malloc_count, tk_allocs_before_step);
	const auto step_rope = find_launches(s, "tts_qk_norm_rope_f32");
	const auto step_gqa = find_launches(s, "tts_gqa_attn_f32");
	const auto step_gemm = find_launches(s, "tts_gemm_f16");
	const auto step_gemv = find_launches(s, "tts_gemv_f16");
	CHECK_EQ(step_gemm.size(), 0u);
	CHECK_EQ(step_gemv.size(), static_cast<size_t>(c.mc.tts.num_hidden_layers * 7u + 1u));
	REQUIRE(step_rope.size() == c.mc.tts.num_hidden_layers);
	REQUIRE(step_gqa.size() == c.mc.tts.num_hidden_layers);
	for (uint32_t l = 0u; l < c.mc.tts.num_hidden_layers; ++l) {
		CHECK_EQ(step_rope[l]->args[6], 1u);
		CHECK_EQ(step_rope[l]->args[7], c.talker_prefill_len);
		CHECK_EQ(step_gqa[l]->args[1], tk_k_ptrs[l]);
		CHECK_EQ(step_gqa[l]->args[2], tk_v_ptrs[l]);
		CHECK_EQ(step_gqa[l]->args[4], 1u);
		CHECK_EQ(step_gqa[l]->args[5], c.talker_prefill_len);
		CHECK_EQ(step_gqa[l]->args[6], c.talker_prefill_len + 1u);
	}

	/* 3. reset_talker_kv() + replay */
	const int memset_before_tk_reset = s->memset_count;
	be->reset_talker_kv();
	CHECK_EQ(s->memset_count - memset_before_tk_reset,
	         static_cast<int>(c.mc.tts.num_hidden_layers * 2u));
	CHECK_EQ(s->pending_async_ops, 0);
	s->launch_log_count = 0;
	REQUIRE(be->talker_forward(c.talker_embeds.data(), c.talker_prefill_len, 0u, tk_h,
	                           tk_logits, &err) == 0);
	CHECK_EQ(s->malloc_count, tk_allocs_before_step);
	const auto replay_gqa = find_launches(s, "tts_gqa_attn_f32");
	REQUIRE(replay_gqa.size() == c.mc.tts.num_hidden_layers);
	for (uint32_t l = 0u; l < c.mc.tts.num_hidden_layers; ++l) {
		CHECK_EQ(replay_gqa[l]->args[1], tk_k_ptrs[l]);
		CHECK_EQ(replay_gqa[l]->args[2], tk_v_ptrs[l]);
		CHECK_EQ(replay_gqa[l]->args[5], 0u);
		CHECK_EQ(replay_gqa[l]->args[6], c.talker_prefill_len);
	}

	/* Invalid talker_forward inputs */
	CHECK_EQ(be->talker_forward(nullptr, 1u, 0u, tk_h, tk_logits, &err), -EINVAL);
	CHECK_EQ(be->talker_forward(c.talker_step.data(), 0u, 0u, tk_h, tk_logits, &err), -EINVAL);
	CHECK_EQ(be->talker_forward(c.talker_step.data(), 1u, c.mc.tts.max_position_embeddings,
	                            tk_h, tk_logits, &err),
	         -EINVAL);

	/* 4. CodePredictor: prefill 2 tokens (group 0) -> single steps (groups 1, 2) -> reset */
	be->reset_code_predictor_kv();
	std::vector<float> cp_logits;
	std::vector<unsigned long long> cp_head_ptrs(c.mc.tts.num_code_groups - 1u);
	std::vector<unsigned long long> cp_k_ptrs(c.mc.tts.cp_num_hidden_layers);

	s->launch_log_count = 0;
	REQUIRE(be->code_predictor_step(c.cp_embeds2.data(), 2u, 0u, 0u, cp_logits, &err) == 0);
	CHECK_EQ(cp_logits.size(), c.mc.tts.cp_vocab_size);
	const auto cp0_gemm = find_launches(s, "tts_gemm_f16");
	const auto cp0_gemv = find_launches(s, "tts_gemv_f16");
	const auto cp0_rope = find_launches(s, "tts_qk_norm_rope_f32");
	const auto cp0_gqa = find_launches(s, "tts_gqa_attn_f32");
	CHECK_EQ(cp0_gemm.size(),
	         static_cast<size_t>(c.mc.tts.cp_num_hidden_layers * 7u + (expect_mtp ? 1u : 0u)));
	if (expect_mtp) {
		CHECK_EQ(cp0_gemm[0]->args[4], 2u);
		CHECK_EQ(cp0_gemm[0]->args[5], c.mc.tts.cp_hidden_size);
		CHECK_EQ(cp0_gemm[0]->args[6], c.mc.tts.hidden_size);
		CHECK_EQ(cp0_gemm[0]->args[7], 1u); /* bias */
	}
	REQUIRE(cp0_gemv.size() == 1u);
	cp_head_ptrs[0] = cp0_gemv[0]->args[1];
	CHECK_EQ(cp0_gemv[0]->args[4], c.mc.tts.cp_vocab_size);
	CHECK_EQ(cp0_gemv[0]->args[5], c.mc.tts.cp_hidden_size);
	REQUIRE(cp0_rope.size() == c.mc.tts.cp_num_hidden_layers);
	REQUIRE(cp0_gqa.size() == c.mc.tts.cp_num_hidden_layers);
	for (uint32_t l = 0u; l < c.mc.tts.cp_num_hidden_layers; ++l) {
		cp_k_ptrs[l] = cp0_gqa[l]->args[1];
		CHECK_EQ(cp0_rope[l]->args[12], 0u); /* NeoX RoPE on CodePredictor */
		CHECK_EQ(cp0_gqa[l]->args[6], 2u);
	}

	for (uint32_t g = 1u; g < c.mc.tts.num_code_groups - 1u; ++g) {
		s->launch_log_count = 0;
		REQUIRE(be->code_predictor_step(c.cp_step1.data(), 1u, 1u + g, g, cp_logits,
		                                &err) == 0);
		const auto cpg_gemv = find_launches(s, "tts_gemv_f16");
		const auto cpg_gqa = find_launches(s, "tts_gqa_attn_f32");
		CHECK_EQ(cpg_gemv.size(), static_cast<size_t>(c.mc.tts.cp_num_hidden_layers * 7u +
		                                              1u + (expect_mtp ? 1u : 0u)));
		cp_head_ptrs[g] = cpg_gemv.back()->args[1];
		CHECK(cp_head_ptrs[g] != cp_head_ptrs[g - 1u]);
		for (uint32_t l = 0u; l < c.mc.tts.cp_num_hidden_layers; ++l) {
			CHECK_EQ(cpg_gqa[l]->args[1], cp_k_ptrs[l]);
			CHECK_EQ(cpg_gqa[l]->args[5], 1u + g);
			CHECK_EQ(cpg_gqa[l]->args[6], 2u + g);
		}
	}

	const int memset_before_cp_reset = s->memset_count;
	be->reset_code_predictor_kv();
	CHECK_EQ(s->memset_count - memset_before_cp_reset,
	         static_cast<int>(c.mc.tts.cp_num_hidden_layers * 2u));
	CHECK_EQ(s->pending_async_ops, 0);

	/* Invalid code_predictor_step args */
	CHECK_EQ(be->code_predictor_step(nullptr, 1u, 0u, 0u, cp_logits, &err), -EINVAL);
	CHECK_EQ(be->code_predictor_step(c.cp_step1.data(), 0u, 0u, 0u, cp_logits, &err), -EINVAL);
	CHECK_EQ(be->code_predictor_step(c.cp_step1.data(), 1u, 64u, 0u, cp_logits, &err), -EINVAL);
	CHECK_EQ(be->code_predictor_step(c.cp_step1.data(), 1u, 0u, c.mc.tts.num_code_groups - 1u,
	                                 cp_logits, &err),
	         -EINVAL);

	/* 5. 12 Hz Speech Tokenizer Decoder */
	std::vector<float> pcm;
	s->launch_log_count = 0;
	REQUIRE(be->decode_audio_codes(c.codes.data(), c.dec_frames, pcm, &err) == 0);
	CHECK_EQ(pcm.size(), static_cast<size_t>(c.dec_frames) * c.mc.tts.decode_upsample_rate);
	CHECK_EQ(s->pending_async_ops, 0);

	const auto rvq_l = find_launches(s, "tts_rvq_lookup_f32");
	const auto pt_rope = find_launches(s, "tts_qk_norm_rope_f32");
	const auto pt_gqa = find_launches(s, "tts_gqa_attn_f32");
	const auto pt_ls = find_launches(s, "tts_layer_scale_add_f32");
	const auto conv1d_l = find_launches(s, "tts_causal_conv1d_f32");
	const auto convt_l = find_launches(s, "tts_causal_conv_transpose1d_f32");
	const auto ln_l = find_launches(s, "tts_layernorm_f32");
	const auto gelu_l = find_launches(s, "tts_gelu_exact_f32");
	const auto gamma_l = find_launches(s, "tts_gamma_res_add_f32");
	const auto snake_l = find_launches(s, "tts_snake_beta_f32");
	const auto clamp_l = find_launches(s, "tts_clamp_f32");
	const auto gemm32_l = find_launches(s, "tts_gemm_f32");

	REQUIRE(rvq_l.size() == 1u);
	CHECK_EQ(rvq_l[0]->args[5], c.dec_frames);
	CHECK_EQ(rvq_l[0]->args[6], c.mc.tts.num_code_groups);
	CHECK_EQ(rvq_l[0]->args[7], c.mc.tts.dec_codebook_size);
	CHECK_EQ(rvq_l[0]->args[8], c.mc.tts.dec_codebook_dim / 2u);

	REQUIRE(pt_rope.size() == c.mc.tts.dec_num_hidden_layers);
	REQUIRE(pt_gqa.size() == c.mc.tts.dec_num_hidden_layers);
	CHECK_EQ(pt_ls.size(), static_cast<size_t>(c.mc.tts.dec_num_hidden_layers * 2u));
	for (uint32_t l = 0u; l < c.mc.tts.dec_num_hidden_layers; ++l) {
		CHECK_EQ(pt_rope[l]->args[3], 0ull); /* pre_transformer has no q_norm */
		CHECK_EQ(pt_rope[l]->args[4], 0ull); /* pre_transformer has no k_norm */
		CHECK_EQ(pt_rope[l]->args[12], 0u);  /* NeoX RoPE */
		CHECK_EQ(pt_gqa[l]->args[10], c.mc.tts.dec_sliding_window);
	}

	CHECK_EQ(ln_l.size(), c.mc.tts.dec_upsampling_ratios.size());
	CHECK_EQ(gelu_l.size(), c.mc.tts.dec_upsampling_ratios.size());
	CHECK_EQ(gamma_l.size(), c.mc.tts.dec_upsampling_ratios.size());
	CHECK_EQ(convt_l.size(),
	         c.mc.tts.dec_upsampling_ratios.size() + c.mc.tts.dec_upsample_rates.size());
	CHECK_EQ(snake_l.size(), c.mc.tts.dec_upsample_rates.size() * 7u + 1u);
	CHECK_EQ(conv1d_l.size(), 1u + c.mc.tts.dec_upsampling_ratios.size() + 1u +
	                                  c.mc.tts.dec_upsample_rates.size() * 6u + 1u);
	REQUIRE(clamp_l.size() == 1u);
	CHECK_EQ(clamp_l[0]->args[2],
	         static_cast<unsigned long long>(c.dec_frames) * c.mc.tts.decode_upsample_rate);
	CHECK_EQ(clamp_l[0]->args[3], f32_bits(-1.0f));
	CHECK_EQ(clamp_l[0]->args[4], f32_bits(1.0f));
	CHECK(gemm32_l.size() >= 4u);

	/* Invalid decode_audio_codes inputs */
	CHECK_EQ(be->decode_audio_codes(nullptr, 1u, pcm, &err), -EINVAL);
	CHECK_EQ(be->decode_audio_codes(c.codes.data(), 0u, pcm, &err), -EINVAL);
	err.clear();
	CHECK_EQ(be->decode_audio_codes(
			 c.codes.data(),
			 std::numeric_limits<uint32_t>::max() / c.mc.tts.decode_upsample_rate + 1u,
			 pcm, &err),
	         -EINVAL);
	CHECK(!err.empty());
	CHECK(pcm.empty());
	err.clear();
	CHECK_EQ(be->decode_audio_codes(c.codes.data(),
	                                (std::numeric_limits<uint32_t>::max() - 255u) /
	                                                c.mc.tts.decode_upsample_rate +
	                                        1u,
	                                pcm, &err),
	         -EINVAL);
	CHECK(!err.empty());
	CHECK(pcm.empty());
	std::vector<int32_t> bad_codes = c.codes;
	bad_codes[0] = -1;
	CHECK_EQ(be->decode_audio_codes(bad_codes.data(), c.dec_frames, pcm, &err), -EINVAL);
	bad_codes[0] = static_cast<int32_t>(c.mc.tts.dec_codebook_size);
	CHECK_EQ(be->decode_audio_codes(bad_codes.data(), c.dec_frames, pcm, &err), -EINVAL);

	/* 6. Scratch growth & reuse */
	{
		const uint32_t big_tk = c.talker_prefill_len + 8u;
		const std::vector<float> big_tk_emb =
			det_vec(static_cast<size_t>(big_tk) * c.mc.tts.hidden_size, 701u, 0.2f);
		be->reset_talker_kv();
		const int m0 = s->malloc_count;
		const int f0 = s->free_count;
		const int a0 = s->active_allocs;
		REQUIRE(be->talker_forward(big_tk_emb.data(), big_tk, 0u, tk_h, tk_logits, &err) ==
		        0);
		CHECK(s->malloc_count > m0);
		CHECK(s->free_count > f0);
		CHECK_EQ(s->active_allocs, a0);
		CHECK_EQ(s->free_while_async_pending, 0);

		const int m_grown = s->malloc_count;
		const int f_grown = s->free_count;
		be->reset_talker_kv();
		REQUIRE(be->talker_forward(c.talker_embeds.data(), c.talker_prefill_len, 0u, tk_h,
		                           tk_logits, &err) == 0);
		CHECK_EQ(s->malloc_count, m_grown);
		CHECK_EQ(s->free_count, f_grown);

		const uint32_t big_frames = c.dec_frames + 6u;
		std::vector<int32_t> big_codes(
			static_cast<size_t>(big_frames) * c.mc.tts.num_code_groups, 1);
		const int dm0 = s->malloc_count;
		const int df0 = s->free_count;
		const int da0 = s->active_allocs;
		REQUIRE(be->decode_audio_codes(big_codes.data(), big_frames, pcm, &err) == 0);
		CHECK(s->malloc_count > dm0);
		CHECK(s->free_count > df0);
		CHECK_EQ(s->active_allocs, da0);
		CHECK_EQ(s->free_while_async_pending, 0);

		const int dm_grown = s->malloc_count;
		const int df_grown = s->free_count;
		REQUIRE(be->decode_audio_codes(c.codes.data(), c.dec_frames, pcm, &err) == 0);
		CHECK_EQ(s->malloc_count, dm_grown);
		CHECK_EQ(s->free_count, df_grown);
	}

	be.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);
	CHECK_EQ(s->free_while_async_pending, 0);
}

void run_mock_error_rollback(const MockCtx &mc, TtsCase &c)
{
	std::printf("[mock] HipTtsBackend: error rollback & fault injection\n");
	mock_hip_state *s = mc.get_state();
	std::string err;

	/* Invalid config & head_dim > 256 */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		Qwen3TtsConfig bad = c.mc.tts;
		bad.hidden_size = 0u;
		CHECK_EQ(be->init(*c.store, bad, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);

		Qwen3TtsConfig big_hd = c.mc.tts;
		big_hd.head_dim = 512u;
		CHECK_EQ(be->init(*c.store, big_hd, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* Injected hipMalloc failures mid-init */
	for (int fail_at : {0, 1, 5, 25}) {
		mc.reset_state();
		auto be = create_hip_tts_backend();
		s->fail_malloc_after = fail_at;
		CHECK(be->init(*c.store, c.mc.tts, &err) != 0);
		s->fail_malloc_after = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* Injected hipModuleGetFunction failure */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		s->fail_get_fn_index = 6;
		CHECK(be->init(*c.store, c.mc.tts, &err) != 0);
		s->fail_get_fn_index = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* Injected hipMalloc failure during reserve() in forward/decoder */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		REQUIRE(be->init(*c.store, c.mc.tts, &err) == 0);
		s->fail_malloc_after = 2;
		std::vector<float> h_out, logits, pcm;
		CHECK(be->talker_forward(c.talker_embeds.data(), c.talker_prefill_len, 0u, h_out,
		                         logits, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK(h_out.empty() && logits.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_malloc_after = 1;
		CHECK(be->code_predictor_step(c.cp_embeds2.data(), 2u, 0u, 0u, logits, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK(logits.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_malloc_after = 3;
		CHECK(be->decode_audio_codes(c.codes.data(), c.dec_frames, pcm, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK(pcm.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
		CHECK_EQ(s->free_while_async_pending, 0);
	}

	/* Injected hipMemsetAsync failure during reset_talker_kv / reset_code_predictor_kv / forward */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		REQUIRE(be->init(*c.store, c.mc.tts, &err) == 0);

		s->fail_memset_after = 1;
		be->reset_talker_kv();
		s->fail_memset_after = -1;
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_memset_after = 1;
		be->reset_code_predictor_kv();
		s->fail_memset_after = -1;
		CHECK_EQ(s->pending_async_ops, 0);

		/* Partial memset failure during Talker gap zeroing */
		std::vector<float> h_out, logits;
		s->fail_memset_after = 0;
		CHECK(be->talker_forward(c.talker_step.data(), 1u, 2u, h_out, logits, &err) != 0);
		s->fail_memset_after = -1;
		CHECK(h_out.empty() && logits.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
		CHECK_EQ(s->free_while_async_pending, 0);
	}

	/* Injected hipModuleLaunchKernel failure across all 3 stages */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		REQUIRE(be->init(*c.store, c.mc.tts, &err) == 0);

		std::vector<float> h_out, logits, pcm;
		s->fail_launch_after = 4;
		CHECK(be->talker_forward(c.talker_embeds.data(), c.talker_prefill_len, 0u, h_out,
		                         logits, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(h_out.empty() && logits.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 3;
		CHECK(be->code_predictor_step(c.cp_embeds2.data(), 2u, 0u, 0u, logits, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(logits.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 5;
		CHECK(be->decode_audio_codes(c.codes.data(), c.dec_frames, pcm, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(pcm.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
		CHECK_EQ(s->free_while_async_pending, 0);
	}
}

void run_mock_talker_kv_grow(const MockCtx &mc)
{
	std::printf("[mock] HipTtsBackend: Talker KV cache grow & fault injection\n");
	SyntheticTtsSpec sp;
	sp.mode_str = "custom_voice";
	sp.model_size = "0b6";
	sp.bf16 = true;
	sp.max_pos = 2048u;
	auto c = make_tts_case("kv_grow", sp);

	mock_hip_state *s = mc.get_state();
	std::string err;

	/* Normal KV grow (> kInitialTalkerKvCap = 1024) preserves prefix via D2D copy */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		REQUIRE(be->init(*c->store, c->mc.tts, &err) == 0);

		std::vector<float> tk_h;
		std::vector<float> tk_logits;
		s->launch_log_count = 0;
		REQUIRE(be->talker_forward(c->talker_embeds.data(), c->talker_prefill_len, 0u, tk_h,
		                           tk_logits, &err) == 0);
		const auto pre_gqa = find_launches(s, "tts_gqa_attn_f32");
		REQUIRE(pre_gqa.size() == c->mc.tts.num_hidden_layers);
		std::vector<unsigned long long> pre_k(c->mc.tts.num_hidden_layers);
		std::vector<unsigned long long> pre_v(c->mc.tts.num_hidden_layers);
		for (uint32_t l = 0u; l < c->mc.tts.num_hidden_layers; ++l) {
			pre_k[l] = pre_gqa[l]->args[1];
			pre_v[l] = pre_gqa[l]->args[2];
		}

		s->copy_log_count = 0;
		s->launch_log_count = 0;
		REQUIRE(be->talker_forward(c->talker_step.data(), 1u, 1024u, tk_h, tk_logits,
		                           &err) == 0);

		int d2d_copies = 0;
		const size_t expected_copy_bytes = static_cast<size_t>(c->talker_prefill_len) *
		                                   c->mc.tts.num_key_value_heads *
		                                   c->mc.tts.head_dim * sizeof(float);
		for (int i = 0; i < s->copy_log_count; ++i) {
			if (s->copy_log[i].kind == MOCK_HIP_COPY_D2D) {
				CHECK_EQ(s->copy_log[i].bytes, expected_copy_bytes);
				d2d_copies++;
			}
		}
		CHECK_EQ(d2d_copies, static_cast<int>(c->mc.tts.num_hidden_layers * 2u));
		CHECK_EQ(s->free_while_async_pending, 0);
		CHECK_EQ(s->pending_async_ops, 0);

		const auto grow_gqa = find_launches(s, "tts_gqa_attn_f32");
		REQUIRE(grow_gqa.size() == c->mc.tts.num_hidden_layers);
		for (uint32_t l = 0u; l < c->mc.tts.num_hidden_layers; ++l) {
			CHECK(grow_gqa[l]->args[1] != pre_k[l]);
			CHECK(grow_gqa[l]->args[2] != pre_v[l]);
			CHECK_EQ(grow_gqa[l]->args[6], 1025u);
		}

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->pending_async_ops, 0);
		CHECK_EQ(s->free_while_async_pending, 0);
	}

	/* Mid-grow fault injection: hipMalloc, hipMemcpyAsync, hipMemsetAsync, and sync() */
	auto run_grow_fault = [&](auto configure_fault) {
		mc.reset_state();
		auto be = create_hip_tts_backend();
		REQUIRE(be->init(*c->store, c->mc.tts, &err) == 0);

		std::vector<float> tk_h;
		std::vector<float> tk_logits;
		REQUIRE(be->talker_forward(c->talker_embeds.data(), c->talker_prefill_len, 0u, tk_h,
		                           tk_logits, &err) == 0);

		err.clear();
		configure_fault();
		const int rc =
			be->talker_forward(c->talker_step.data(), 1u, 1024u, tk_h, tk_logits, &err);
		s->fail_malloc_after = -1;
		s->fail_memcpy_after = -1;
		s->fail_memset_after = -1;
		s->fail_event_sync_after = -1;
		CHECK(rc != 0);
		CHECK(!err.empty());
		CHECK(tk_h.empty() && tk_logits.empty());
		CHECK_EQ(s->pending_async_ops, 0);
		CHECK_EQ(s->free_while_async_pending, 0);

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->pending_async_ops, 0);
		CHECK_EQ(s->free_while_async_pending, 0);
	};

	for (int fail_at : {0, 1, 2})
		run_grow_fault([&]() { s->fail_malloc_after = fail_at; });
	for (int fail_at : {0, 1})
		run_grow_fault([&]() { s->fail_memcpy_after = fail_at; });
	run_grow_fault([&]() { s->fail_memset_after = 0; });
	for (int fail_at : {0, 1})
		run_grow_fault([&]() { s->fail_event_sync_after = fail_at; });
}

void test_mock(const std::string &mock_path)
{
	MockCtx mc;
	mc.dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_LOCAL);
	REQUIRE(mc.dl != nullptr);
	if (!load_mock_sym(mc.dl, "mock_hip_get_state", mc.get_state) ||
	    !load_mock_sym(mc.dl, "mock_hip_reset_state", mc.reset_state) ||
	    !load_mock_sym(mc.dl, "mock_hip_function_name", mc.function_name) ||
	    !load_mock_sym(mc.dl, "mock_hip_set_signature", mc.set_signature)) {
		return;
	}
	register_tts_signatures(mc);

	TempDir hsaco_dir("hsaco");
	const std::filesystem::path hsaco_path = hsaco_dir.path / "dummy.hsaco";
	write_dummy_hsaco(hsaco_path);
	setenv("CINDER_HIP_LIB", mock_path.c_str(), 1);
	setenv("CINDER_HSACO", hsaco_path.string().c_str(), 1);

	SyntheticTtsSpec sp06;
	sp06.mode_str = "custom_voice";
	sp06.model_size = "0b6";
	sp06.bf16 = true;
	auto c06 = make_tts_case("0b6", sp06);
	run_mock_case(mc, *c06, false);

	SyntheticTtsSpec sp17;
	sp17.mode_str = "voice_design";
	sp17.model_size = "1b7";
	sp17.bf16 = false;
	sp17.cp_hidden = 16u;
	sp17.cp_ffn = 32u;
	sp17.cp_head_dim = 8u;
	auto c17 = make_tts_case("1b7", sp17);
	run_mock_case(mc, *c17, true);

	run_mock_error_rollback(mc, *c06);
	run_mock_talker_kv_grow(mc);
}

void check_parity(const char *label, const std::vector<float> &got, const std::vector<float> &ref,
                  float tol, bool check_argmax)
{
	REQUIRE(got.size() == ref.size());
	REQUIRE(!got.empty());
	float max_abs = 0.0f;
	uint32_t arg_got = 0u;
	uint32_t arg_ref = 0u;
	for (size_t i = 0u; i < got.size(); ++i) {
		CHECK(std::isfinite(got[i]));
		CHECK(std::isfinite(ref[i]));
		const float d = std::fabs(got[i] - ref[i]);
		if (d > max_abs)
			max_abs = d;
		if (got[i] > got[arg_got])
			arg_got = static_cast<uint32_t>(i);
		if (ref[i] > ref[arg_ref])
			arg_ref = static_cast<uint32_t>(i);
	}
	if (max_abs >= tol) {
		std::fprintf(stderr, "FAIL parity [%s]: max_abs=%.6f >= %.6f\n", label, max_abs,
		             tol);
		g_failures++;
	} else {
		std::printf("[parity] %-32s max_abs=%.6f (< %.6f)\n", label, max_abs, tol);
	}
	if (check_argmax)
		CHECK_EQ(arg_got, arg_ref);
}

bool run_live_case(TtsCase &c)
{
	std::string err;
	auto cpu = create_cpu_tts_backend();
	auto hip = create_hip_tts_backend();
	if (!cpu || !hip) {
		g_failures++;
		return false;
	}

	const int hip_rc = hip->init(*c.store, c.mc.tts, &err);
	if (hip_rc == -ENODEV) {
		std::printf("[SKIP] R9700 not attached (%s)\n", err.c_str());
		return false;
	}
	if (hip_rc != 0) {
		std::fprintf(stderr, "FAIL live hip->init(%s): %s\n", c.name.c_str(), err.c_str());
		g_failures++;
		return true;
	}
	if (cpu->init(*c.store, c.mc.tts, &err) != 0) {
		std::fprintf(stderr, "FAIL live cpu->init(%s): %s\n", c.name.c_str(), err.c_str());
		g_failures++;
		return true;
	}

	std::vector<float> h_cpu, l_cpu, h_hip, l_hip;
	cpu->reset_talker_kv();
	hip->reset_talker_kv();
	CHECK(cpu->talker_forward(c.talker_embeds.data(), c.talker_prefill_len, 0u, h_cpu, l_cpu,
	                          &err) == 0);
	CHECK(hip->talker_forward(c.talker_embeds.data(), c.talker_prefill_len, 0u, h_hip, l_hip,
	                          &err) == 0);
	check_parity((c.name + " talker prefill h").c_str(), h_hip, h_cpu, 5e-3f, false);
	check_parity((c.name + " talker prefill logits").c_str(), l_hip, l_cpu, 5e-3f, true);

	CHECK(cpu->talker_forward(c.talker_step.data(), 1u, c.talker_prefill_len, h_cpu, l_cpu,
	                          &err) == 0);
	CHECK(hip->talker_forward(c.talker_step.data(), 1u, c.talker_prefill_len, h_hip, l_hip,
	                          &err) == 0);
	check_parity((c.name + " talker step h").c_str(), h_hip, h_cpu, 5e-3f, false);
	check_parity((c.name + " talker step logits").c_str(), l_hip, l_cpu, 5e-3f, true);

	cpu->reset_code_predictor_kv();
	hip->reset_code_predictor_kv();
	CHECK(cpu->code_predictor_step(c.cp_embeds2.data(), 2u, 0u, 0u, l_cpu, &err) == 0);
	CHECK(hip->code_predictor_step(c.cp_embeds2.data(), 2u, 0u, 0u, l_hip, &err) == 0);
	check_parity((c.name + " cp g0").c_str(), l_hip, l_cpu, 5e-3f, true);
	for (uint32_t g = 1u; g < c.mc.tts.num_code_groups - 1u; ++g) {
		CHECK(cpu->code_predictor_step(c.cp_step1.data(), 1u, 1u + g, g, l_cpu, &err) == 0);
		CHECK(hip->code_predictor_step(c.cp_step1.data(), 1u, 1u + g, g, l_hip, &err) == 0);
		check_parity((c.name + " cp g" + std::to_string(g)).c_str(), l_hip, l_cpu, 5e-3f,
		             true);
	}

	std::vector<float> pcm_cpu, pcm_hip;
	CHECK(cpu->decode_audio_codes(c.codes.data(), c.dec_frames, pcm_cpu, &err) == 0);
	CHECK(hip->decode_audio_codes(c.codes.data(), c.dec_frames, pcm_hip, &err) == 0);
	check_parity((c.name + " decoder pcm").c_str(), pcm_hip, pcm_cpu, 5e-4f, false);
	for (float s : pcm_hip)
		CHECK(s >= -1.0f && s <= 1.0f);
	return true;
}

} /* namespace */

int main(int argc, char **argv)
{
	std::string mock_path;
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], "--mock") == 0 && i + 1 < argc) {
			mock_path = argv[++i];
		} else {
			std::fprintf(stderr, "usage: %s [--mock <test_mock_hip.dylib>]\n", argv[0]);
			return 2;
		}
	}

	if (!mock_path.empty()) {
		test_mock(mock_path);
		if (g_failures > 0) {
			std::fprintf(stderr, "FAIL test_engine_tts_hip --mock (%d failures)\n",
			             g_failures);
			return 1;
		}
		std::printf("[PASS] test_engine_tts_hip --mock: lifecycle, kernels, rollback, "
		            "zero leaks\n");
		return 0;
	}

	SyntheticTtsSpec sp06;
	sp06.mode_str = "custom_voice";
	sp06.model_size = "0b6";
	sp06.bf16 = true;
	auto c06 = make_tts_case("0b6_live", sp06);
	if (!run_live_case(*c06))
		return 0;

	SyntheticTtsSpec sp17;
	sp17.mode_str = "voice_design";
	sp17.model_size = "1b7";
	sp17.bf16 = false;
	sp17.cp_hidden = 16u;
	sp17.cp_ffn = 32u;
	sp17.cp_head_dim = 8u;
	auto c17 = make_tts_case("1b7_live", sp17);
	run_live_case(*c17);

	if (g_failures > 0) {
		std::fprintf(stderr, "FAIL test_engine_tts_hip (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_tts_hip: live R9700 HIP-vs-CPU parity passed\n");
	return 0;
}
