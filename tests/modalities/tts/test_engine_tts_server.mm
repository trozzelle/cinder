/*
 * Cinder: tests/test_engine_tts_server.mm
 *
 * Offline CPU + ASan/UBSan end-to-end integration tests for Qwen3-TTS PR 3:
 *   - model_fit Qwen3-TTS footprint sizing, batch-size invariance, single-device constraint
 *   - CinderServer /v1/audio/speech (wav, pcm, flac, aac, OpenAI voice aliases, native
 *     speakers, instructions, language, speed=1.25 WSOLA, seed determinism, chunked
 *     stream=true / stream_format="audio" for pcm & wav with 0xFFFFFFFF streaming header)
 *   - /v1/models ("task": "audio_speech", "tts": true, "voices"), /v1/status, /metrics
 *     (cinder_serve_tts_requests_total), Ollama /api/tags, /api/ps, /api/show, and
 *     dormancy/wake lifecycle (POST /v1/memory/release)
 *   - Validation & cross-task guards (400 on empty/oversized input, unknown voice, mp3/opus,
 *     stream+flac/aac, out-of-range speed, TTS server on chat/completions/embeddings/rerank/
 *     transcriptions, non-TTS server on /v1/audio/speech)
 *   - CinderRouterServer role="tts" config, Metal-first auto placement, child argv forwarding,
 *     role guards, and live fixed-Content-Length + chunked binary audio proxying
 *   - cinder speak CLI parsing, JSON builder, live --server wav/pcm/--stream, IPv6 [::1],
 *     CRLF/URL rejection, chunked overflow/truncation cleanup, and early 413/400 on EPIPE
 */
#include "modalities/audio/audio_decode.h"
#include "modalities/audio/audio_encode.h"
#include "base/audio_encode_pcm.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"
#include "cli/cinder_speak.h"
#include "base/json.h"
#include "fit/model_fit.h"
#include "harness/scripted_qwen3_synth.h"
#include "server/server.h"
#include "core/tts_config.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::cli;

namespace
{

constexpr uint64_t kTestGiB = 1024ull * 1024ull * 1024ull;
int g_fails = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE %s\n", __FILE__, __LINE__,     \
			             #cond);                                                       \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_tts_srv_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *d = ::mkdtemp(buf.data());
		if (!d)
			std::abort();
		path = d;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
};

void write_text_file(const fs::path &p, const std::string &content)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

std::string read_file_bytes(const fs::path &p)
{
	std::ifstream f(p, std::ios::binary);
	return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct SafetensorsEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_safetensors_file(const fs::path &p, const std::vector<SafetensorsEntry> &entries)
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

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(float));
	if (!v.empty())
		std::memcpy(out.data(), v.data(), out.size());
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

uint32_t read_u32_le(const uint8_t *p)
{
	return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
	       (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

/*
 * Write a tiny CustomVoice Qwen3-TTS checkpoint (BF16 talker + F32 12 Hz decoder).
 * Produces 24 frames * 128 upsample = 3072 samples (128 ms @ 24 kHz) — fast under ASan
 * while long enough for WSOLA speed scaling and AudioToolbox FLAC/AAC framing.
 */
void write_tiny_tts_checkpoint(const fs::path &dir)
{
	constexpr uint32_t kHidden = 32u;
	constexpr uint32_t kTextHidden = 32u;
	constexpr uint32_t kFfn = 64u;
	constexpr uint32_t kTalkerLayers = 2u;
	constexpr uint32_t kQHeads = 2u;
	constexpr uint32_t kKvHeads = 1u;
	constexpr uint32_t kHeadDim = 16u;
	constexpr uint32_t kVocab = 1064u;
	constexpr uint32_t kTextVocab = 128u;
	constexpr uint32_t kMaxPos = 128u;

	constexpr uint32_t kCpHidden = 32u;
	constexpr uint32_t kCpFfn = 64u;
	constexpr uint32_t kCpLayers = 2u;
	constexpr uint32_t kCpQHeads = 2u;
	constexpr uint32_t kCpKvHeads = 1u;
	constexpr uint32_t kCpHeadDim = 16u;
	constexpr uint32_t kCpVocab = 32u;
	constexpr uint32_t kCodeGroups = 4u;

	constexpr uint32_t kDecCbDim = 16u;
	constexpr uint32_t kDecCbSize = 40u;
	constexpr uint32_t kDecLatent = 16u;
	constexpr uint32_t kDecDim = 32u;
	constexpr uint32_t kDecHidden = 16u;
	constexpr uint32_t kDecFfn = 32u;
	constexpr uint32_t kDecLayers = 1u;
	constexpr uint32_t kDecQHeads = 2u;
	constexpr uint32_t kDecKvHeads = 2u;
	constexpr uint32_t kDecHeadDim = 8u;
	constexpr uint32_t kDecSwa = 4u;
	const std::vector<uint32_t> kUpRatios = {2u};
	const std::vector<uint32_t> kUpRates = {4u, 4u, 4u};
	constexpr uint32_t kUpsampleRate = 128u;
	constexpr uint32_t kMaxNewTokens = 24u;

	fs::create_directories(dir / "speech_tokenizer");

	/* Tokenizer files */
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

	/* Root config.json */
	{
		JsonValue cfg = JsonValue::make_object();
		cfg["model_type"] = "qwen3_tts";
		cfg["tts_model_type"] = "custom_voice";
		cfg["tts_model_size"] = "0b6";
		cfg["im_start_token_id"] = static_cast<int64_t>(100);
		cfg["im_end_token_id"] = static_cast<int64_t>(101);
		cfg["assistant_token_id"] = static_cast<int64_t>(102);
		cfg["tts_bos_token_id"] = static_cast<int64_t>(103);
		cfg["tts_eos_token_id"] = static_cast<int64_t>(104);
		cfg["tts_pad_token_id"] = static_cast<int64_t>(105);

		JsonValue tk = JsonValue::make_object();
		tk["hidden_size"] = static_cast<int64_t>(kHidden);
		tk["text_hidden_size"] = static_cast<int64_t>(kTextHidden);
		tk["intermediate_size"] = static_cast<int64_t>(kFfn);
		tk["num_hidden_layers"] = static_cast<int64_t>(kTalkerLayers);
		tk["num_attention_heads"] = static_cast<int64_t>(kQHeads);
		tk["num_key_value_heads"] = static_cast<int64_t>(kKvHeads);
		tk["head_dim"] = static_cast<int64_t>(kHeadDim);
		tk["vocab_size"] = static_cast<int64_t>(kVocab);
		tk["text_vocab_size"] = static_cast<int64_t>(kTextVocab);
		tk["max_position_embeddings"] = static_cast<int64_t>(kMaxPos);
		tk["num_code_groups"] = static_cast<int64_t>(kCodeGroups);
		tk["rms_norm_eps"] = 1e-6;
		tk["rope_theta"] = 1000000.0;
		tk["codec_pad_id"] = static_cast<int64_t>(40);
		tk["codec_bos_id"] = static_cast<int64_t>(41);
		tk["codec_eos_token_id"] = static_cast<int64_t>(42);
		tk["codec_think_id"] = static_cast<int64_t>(43);
		tk["codec_nothink_id"] = static_cast<int64_t>(44);
		tk["codec_think_bos_id"] = static_cast<int64_t>(45);
		tk["codec_think_eos_id"] = static_cast<int64_t>(46);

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

		JsonValue lang = JsonValue::make_object();
		lang["English"] = static_cast<int64_t>(60);
		lang["Chinese"] = static_cast<int64_t>(61);
		lang["Japanese"] = static_cast<int64_t>(62);
		tk["codec_language_id"] = std::move(lang);

		JsonValue cp = JsonValue::make_object();
		cp["hidden_size"] = static_cast<int64_t>(kCpHidden);
		cp["intermediate_size"] = static_cast<int64_t>(kCpFfn);
		cp["num_hidden_layers"] = static_cast<int64_t>(kCpLayers);
		cp["num_attention_heads"] = static_cast<int64_t>(kCpQHeads);
		cp["num_key_value_heads"] = static_cast<int64_t>(kCpKvHeads);
		cp["head_dim"] = static_cast<int64_t>(kCpHeadDim);
		cp["vocab_size"] = static_cast<int64_t>(kCpVocab);
		cp["num_code_groups"] = static_cast<int64_t>(kCodeGroups);
		cp["rms_norm_eps"] = 1e-6;
		cp["rope_theta"] = 1000000.0;
		tk["code_predictor_config"] = std::move(cp);

		cfg["talker_config"] = std::move(tk);
		write_text_file(dir / "config.json", json_stringify(cfg));
	}

	/* generation_config.json */
	{
		JsonValue gen = JsonValue::make_object();
		gen["temperature"] = 0.9;
		gen["top_p"] = 1.0;
		gen["top_k"] = static_cast<int64_t>(4);
		gen["repetition_penalty"] = 1.05;
		gen["subtalker_temperature"] = 0.9;
		gen["subtalker_top_p"] = 1.0;
		gen["subtalker_top_k"] = static_cast<int64_t>(20);
		gen["max_new_tokens"] = static_cast<int64_t>(kMaxNewTokens);
		write_text_file(dir / "generation_config.json", json_stringify(gen));
	}

	/* speech_tokenizer/config.json */
	{
		JsonValue sc = JsonValue::make_object();
		sc["output_sample_rate"] = static_cast<int64_t>(24000);
		sc["decode_upsample_rate"] = static_cast<int64_t>(kUpsampleRate);
		JsonValue dc = JsonValue::make_object();
		dc["codebook_dim"] = static_cast<int64_t>(kDecCbDim);
		dc["codebook_size"] = static_cast<int64_t>(kDecCbSize);
		dc["latent_dim"] = static_cast<int64_t>(kDecLatent);
		dc["decoder_dim"] = static_cast<int64_t>(kDecDim);
		dc["hidden_size"] = static_cast<int64_t>(kDecHidden);
		dc["intermediate_size"] = static_cast<int64_t>(kDecFfn);
		dc["num_hidden_layers"] = static_cast<int64_t>(kDecLayers);
		dc["num_attention_heads"] = static_cast<int64_t>(kDecQHeads);
		dc["num_key_value_heads"] = static_cast<int64_t>(kDecKvHeads);
		dc["head_dim"] = static_cast<int64_t>(kDecHeadDim);
		dc["sliding_window"] = static_cast<int64_t>(kDecSwa);
		dc["rms_norm_eps"] = 1e-5;
		dc["rope_theta"] = 10000.0;
		JsonValue urat = JsonValue::make_array();
		for (uint32_t r : kUpRatios)
			urat.push_back(JsonValue(static_cast<int64_t>(r)));
		dc["upsampling_ratios"] = std::move(urat);
		JsonValue ur = JsonValue::make_array();
		for (uint32_t r : kUpRates)
			ur.push_back(JsonValue(static_cast<int64_t>(r)));
		dc["upsample_rates"] = std::move(ur);
		sc["decoder_config"] = std::move(dc);
		write_text_file(dir / "speech_tokenizer" / "config.json", json_stringify(sc));
	}

	/* model.safetensors (BF16 talker) */
	uint32_t seed = 101u;
	std::vector<SafetensorsEntry> entries;
	auto add_bf16 = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                    const std::vector<float> &vals) {
		entries.push_back(SafetensorsEntry{name, "BF16", shape, bf16_bytes(vals)});
	};
	auto add_lin = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d, bool bias) {
		add_bf16(prefix + ".weight", {out_d, in_d},
		         det_vec(static_cast<size_t>(out_d) * in_d, seed++, 0.05f));
		if (bias)
			add_bf16(prefix + ".bias", {out_d}, det_vec(out_d, seed++, 0.01f));
	};

	add_bf16("talker.model.text_embedding.weight", {kTextVocab, kTextHidden},
	         det_vec(static_cast<size_t>(kTextVocab) * kTextHidden, seed++, 0.05f));
	add_lin("talker.text_projection.linear_fc1", kTextHidden, kTextHidden, true);
	add_lin("talker.text_projection.linear_fc2", kHidden, kTextHidden, true);
	add_bf16("talker.model.codec_embedding.weight", {kVocab, kHidden},
	         det_vec(static_cast<size_t>(kVocab) * kHidden, seed++, 0.05f));
	for (uint32_t g = 0u; g < kCodeGroups - 1u; ++g) {
		add_bf16("talker.code_predictor.model.codec_embedding." + std::to_string(g) +
		                 ".weight",
		         {kCpVocab, kHidden},
		         det_vec(static_cast<size_t>(kCpVocab) * kHidden, seed++, 0.05f));
	}

	const uint32_t t_qdim = kQHeads * kHeadDim;
	const uint32_t t_kvdim = kKvHeads * kHeadDim;
	for (uint32_t l = 0u; l < kTalkerLayers; ++l) {
		const std::string p = "talker.model.layers." + std::to_string(l) + ".";
		add_bf16(p + "input_layernorm.weight", {kHidden},
		         det_pos_vec(kHidden, seed++, 0.8f, 1.2f));
		add_bf16(p + "post_attention_layernorm.weight", {kHidden},
		         det_pos_vec(kHidden, seed++, 0.8f, 1.2f));
		add_bf16(p + "self_attn.q_norm.weight", {kHeadDim},
		         det_pos_vec(kHeadDim, seed++, 0.8f, 1.2f));
		add_bf16(p + "self_attn.k_norm.weight", {kHeadDim},
		         det_pos_vec(kHeadDim, seed++, 0.8f, 1.2f));
		add_lin(p + "self_attn.q_proj", t_qdim, kHidden, false);
		add_lin(p + "self_attn.k_proj", t_kvdim, kHidden, false);
		add_lin(p + "self_attn.v_proj", t_kvdim, kHidden, false);
		add_lin(p + "self_attn.o_proj", kHidden, t_qdim, false);
		add_lin(p + "mlp.gate_proj", kFfn, kHidden, false);
		add_lin(p + "mlp.up_proj", kFfn, kHidden, false);
		add_lin(p + "mlp.down_proj", kHidden, kFfn, false);
	}
	add_bf16("talker.model.norm.weight", {kHidden}, det_pos_vec(kHidden, seed++, 0.8f, 1.2f));
	{
		auto head_w = det_vec(static_cast<size_t>(kVocab) * kHidden, seed++, 0.4f);
		/* Keep codec_eos_token_id (42) below top-k so all 24 frames emit reliably. */
		std::fill_n(head_w.begin() + static_cast<size_t>(42u) * kHidden, kHidden, 0.0f);
		add_bf16("talker.codec_head.weight", {kVocab, kHidden}, head_w);
	}

	const uint32_t cp_qdim = kCpQHeads * kCpHeadDim;
	const uint32_t cp_kvdim = kCpKvHeads * kCpHeadDim;
	for (uint32_t l = 0u; l < kCpLayers; ++l) {
		const std::string p =
			"talker.code_predictor.model.layers." + std::to_string(l) + ".";
		add_bf16(p + "input_layernorm.weight", {kCpHidden},
		         det_pos_vec(kCpHidden, seed++, 0.8f, 1.2f));
		add_bf16(p + "post_attention_layernorm.weight", {kCpHidden},
		         det_pos_vec(kCpHidden, seed++, 0.8f, 1.2f));
		add_bf16(p + "self_attn.q_norm.weight", {kCpHeadDim},
		         det_pos_vec(kCpHeadDim, seed++, 0.8f, 1.2f));
		add_bf16(p + "self_attn.k_norm.weight", {kCpHeadDim},
		         det_pos_vec(kCpHeadDim, seed++, 0.8f, 1.2f));
		add_lin(p + "self_attn.q_proj", cp_qdim, kCpHidden, false);
		add_lin(p + "self_attn.k_proj", cp_kvdim, kCpHidden, false);
		add_lin(p + "self_attn.v_proj", cp_kvdim, kCpHidden, false);
		add_lin(p + "self_attn.o_proj", kCpHidden, cp_qdim, false);
		add_lin(p + "mlp.gate_proj", kCpFfn, kCpHidden, false);
		add_lin(p + "mlp.up_proj", kCpFfn, kCpHidden, false);
		add_lin(p + "mlp.down_proj", kCpHidden, kCpFfn, false);
	}
	add_bf16("talker.code_predictor.model.norm.weight", {kCpHidden},
	         det_pos_vec(kCpHidden, seed++, 0.8f, 1.2f));
	for (uint32_t g = 0u; g < kCodeGroups - 1u; ++g) {
		add_lin("talker.code_predictor.lm_head." + std::to_string(g), kCpVocab, kCpHidden,
		        false);
	}
	write_safetensors_file(dir / "model.safetensors", entries);

	/* speech_tokenizer/model.safetensors (F32) */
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
	auto add_dec_conv1d = [&](const std::string &prefix, uint32_t out_c, uint32_t in_c_grp,
	                          uint32_t k) {
		add_dec_t(prefix + ".weight", {out_c, in_c_grp, k},
		          det_vec(static_cast<size_t>(out_c) * in_c_grp * k, seed++, 0.08f));
		add_dec_t(prefix + ".bias", {out_c}, det_vec(out_c, seed++, 0.02f));
	};
	auto add_dec_conv_t = [&](const std::string &prefix, uint32_t in_c, uint32_t out_c,
	                          uint32_t k) {
		add_dec_t(prefix + ".weight", {in_c, out_c, k},
		          det_vec(static_cast<size_t>(in_c) * out_c * k, seed++, 0.08f));
		add_dec_t(prefix + ".bias", {out_c}, det_vec(out_c, seed++, 0.02f));
	};
	auto add_dec_snake = [&](const std::string &prefix, uint32_t c) {
		add_dec_t(prefix + ".alpha", {c}, det_vec(c, seed++, 0.25f));
		add_dec_t(prefix + ".beta", {c}, det_vec(c, seed++, 0.25f));
	};

	const uint32_t vq_dim = kDecCbDim / 2u;
	add_dec_t("decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
	          {kDecCbSize, vq_dim},
	          det_vec(static_cast<size_t>(kDecCbSize) * vq_dim, seed++, 0.25f));
	add_dec_t("decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", {kDecCbSize},
	          det_pos_vec(kDecCbSize, seed++, 1.0f, 2.0f));
	add_dec_t("decoder.quantizer.rvq_first.output_proj.weight", {kDecCbDim, vq_dim, 1u},
	          det_vec(static_cast<size_t>(kDecCbDim) * vq_dim, seed++, 0.08f));

	for (uint32_t g = 0u; g < kCodeGroups - 1u; ++g) {
		const std::string p =
			"decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.";
		add_dec_t(p + "embedding_sum", {kDecCbSize, vq_dim},
		          det_vec(static_cast<size_t>(kDecCbSize) * vq_dim, seed++, 0.25f));
		add_dec_t(p + "cluster_usage", {kDecCbSize},
		          det_pos_vec(kDecCbSize, seed++, 1.0f, 2.0f));
	}
	add_dec_t("decoder.quantizer.rvq_rest.output_proj.weight", {kDecCbDim, vq_dim, 1u},
	          det_vec(static_cast<size_t>(kDecCbDim) * vq_dim, seed++, 0.08f));

	add_dec_conv1d("decoder.pre_conv.conv", kDecLatent, kDecCbDim, 3u);
	add_dec_lin("decoder.pre_transformer.input_proj", kDecHidden, kDecLatent, true);
	add_dec_lin("decoder.pre_transformer.output_proj", kDecLatent, kDecHidden, true);
	add_dec_t("decoder.pre_transformer.norm.weight", {kDecHidden},
	          det_pos_vec(kDecHidden, seed++, 0.8f, 1.2f));

	const uint32_t pt_qdim = kDecQHeads * kDecHeadDim;
	const uint32_t pt_kvdim = kDecKvHeads * kDecHeadDim;
	for (uint32_t l = 0u; l < kDecLayers; ++l) {
		const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
		add_dec_t(p + "input_layernorm.weight", {kDecHidden},
		          det_pos_vec(kDecHidden, seed++, 0.8f, 1.2f));
		add_dec_t(p + "post_attention_layernorm.weight", {kDecHidden},
		          det_pos_vec(kDecHidden, seed++, 0.8f, 1.2f));
		add_dec_lin(p + "self_attn.q_proj", pt_qdim, kDecHidden, false);
		add_dec_lin(p + "self_attn.k_proj", pt_kvdim, kDecHidden, false);
		add_dec_lin(p + "self_attn.v_proj", pt_kvdim, kDecHidden, false);
		add_dec_lin(p + "self_attn.o_proj", kDecHidden, pt_qdim, false);
		add_dec_lin(p + "mlp.gate_proj", kDecFfn, kDecHidden, false);
		add_dec_lin(p + "mlp.up_proj", kDecFfn, kDecHidden, false);
		add_dec_lin(p + "mlp.down_proj", kDecHidden, kDecFfn, false);
		add_dec_t(p + "self_attn_layer_scale.scale", {kDecHidden},
		          det_pos_vec(kDecHidden, seed++, 0.4f, 0.9f));
		add_dec_t(p + "mlp_layer_scale.scale", {kDecHidden},
		          det_pos_vec(kDecHidden, seed++, 0.4f, 0.9f));
	}

	for (size_t i = 0u; i < kUpRatios.size(); ++i) {
		const std::string p = "decoder.upsample." + std::to_string(i) + ".";
		add_dec_conv_t(p + "0.conv", kDecLatent, kDecLatent, kUpRatios[i]);
		add_dec_conv1d(p + "1.dwconv.conv", kDecLatent, 1u, 7u);
		add_dec_t(p + "1.norm.weight", {kDecLatent},
		          det_pos_vec(kDecLatent, seed++, 0.8f, 1.2f));
		add_dec_t(p + "1.norm.bias", {kDecLatent}, det_vec(kDecLatent, seed++, 0.02f));
		add_dec_lin(p + "1.pwconv1", kDecLatent * 4u, kDecLatent, true);
		add_dec_lin(p + "1.pwconv2", kDecLatent, kDecLatent * 4u, true);
		add_dec_t(p + "1.gamma", {kDecLatent}, det_pos_vec(kDecLatent, seed++, 0.5f, 1.0f));
	}

	add_dec_conv1d("decoder.decoder.0.conv", kDecDim, kDecLatent, 7u);
	const size_t n_blocks = kUpRates.size();
	for (size_t b = 0u; b < n_blocks; ++b) {
		const uint32_t c_in = kDecDim >> b;
		const uint32_t c_out = c_in >> 1;
		const uint32_t r = kUpRates[b];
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
	const uint32_t out_dim = kDecDim >> n_blocks;
	add_dec_snake("decoder.decoder." + std::to_string(1u + n_blocks), out_dim);
	add_dec_conv1d("decoder.decoder." + std::to_string(2u + n_blocks) + ".conv", 1u, out_dim,
	               7u);
	write_safetensors_file(dir / "speech_tokenizer" / "model.safetensors", dec_entries);
}

/* ---- Minimal HTTP client helpers ---- */

bool send_all(int fd, const char *p, size_t n)
{
	while (n > 0u) {
		const ssize_t w = ::send(fd, p, n, 0);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (w == 0)
			return false;
		p += static_cast<size_t>(w);
		n -= static_cast<size_t>(w);
	}
	return true;
}

std::string decode_chunked_body(const std::string &raw)
{
	std::string out;
	size_t pos = 0u;
	while (pos < raw.size()) {
		const size_t eol = raw.find("\r\n", pos);
		if (eol == std::string::npos)
			break;
		std::string sz_str = raw.substr(pos, eol - pos);
		if (const size_t semi = sz_str.find(';'); semi != std::string::npos)
			sz_str.resize(semi);
		const size_t sz = std::strtoull(sz_str.c_str(), nullptr, 16);
		pos = eol + 2u;
		if (sz == 0u)
			break;
		if (pos + sz > raw.size())
			break;
		out.append(raw.data() + pos, sz);
		pos += sz + 2u;
	}
	return out;
}

struct HttpResp {
	int status = 0;
	std::string headers;
	std::string raw_body;
	std::string body;
	bool chunked = false;
};

HttpResp http_request(uint16_t port, const std::string &method, const std::string &path,
                      const std::string &content_type, const std::string &body,
                      const std::string &bearer = "")
{
	HttpResp resp;
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return resp;
	struct timeval tv;
	std::memset(&tv, 0, sizeof(tv));
	tv.tv_sec = 30;
	(void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
	(void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

	struct sockaddr_in addr;
	std::memset(&addr, 0, sizeof(addr));
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return resp;
	}

	std::ostringstream req;
	req << method << " " << path << " HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << port << "\r\n";
	if (!bearer.empty())
		req << "Authorization: Bearer " << bearer << "\r\n";
	if (!content_type.empty())
		req << "Content-Type: " << content_type << "\r\n";
	if (!body.empty() || method == "POST")
		req << "Content-Length: " << body.size() << "\r\n";
	req << "Connection: close\r\n\r\n";
	const std::string hdr = req.str();
	if (!send_all(fd, hdr.data(), hdr.size()) ||
	    (!body.empty() && !send_all(fd, body.data(), body.size()))) {
		::close(fd);
		return resp;
	}

	std::string raw;
	char buf[16384];
	for (;;) {
		const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			break;
		raw.append(buf, static_cast<size_t>(r));
	}
	::close(fd);

	const size_t sep = raw.find("\r\n\r\n");
	if (sep == std::string::npos)
		return resp;
	resp.headers = raw.substr(0u, sep);
	resp.raw_body = raw.substr(sep + 4u);
	if (const size_t sp = resp.headers.find(' '); sp != std::string::npos)
		resp.status = std::atoi(resp.headers.c_str() + sp + 1u);
	resp.chunked = (resp.headers.find("Transfer-Encoding: chunked") != std::string::npos ||
	                resp.headers.find("transfer-encoding: chunked") != std::string::npos);
	resp.body = resp.chunked ? decode_chunked_body(resp.raw_body) : resp.raw_body;
	return resp;
}

/* ---- 1. model_fit sizing & placement ---- */

void test_tts_model_fit(const fs::path &ckpt_dir)
{
	std::printf("[test] model_fit Qwen3-TTS sizing & single-device placement...\n");
	ModelFootprint fp;
	std::string err;
	REQUIRE(inspect_model_footprint(ckpt_dir.string(), KvCacheType::F16, KvCacheType::F16, fp,
	                                &err) == 0);
	CHECK(fp.arch == ArchKind::Qwen3Tts);
	CHECK(fp.task == ModelTask::TextToSpeech);
	CHECK(fp.total_weight_bytes > 0u);
	CHECK(fp.runtime_overhead_bytes >= 128ull * 1024ull * 1024ull);
	CHECK(fp.recurrent_state_per_slot == 0u);

	HardwareProfile hw;
	hw.host_ram_bytes = 64ull * kTestGiB;
	hw.metal_working_set_bytes = 32ull * kTestGiB;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull * kTestGiB;
	hw.hip_vram_free_bytes = 28ull * kTestGiB;

	/* Batch-size invariance: TTS uses single-instance scratch regardless of max_batch_size */
	FitRequest req1;
	req1.policy = AutoPolicy::MetalFirst;
	req1.max_batch_size = 1u;
	FitRequest req8 = req1;
	req8.max_batch_size = 8u;
	const FitPlan p1 = plan_model_fit(fp, hw, req1);
	const FitPlan p8 = plan_model_fit(fp, hw, req8);
	CHECK(p1.fits);
	CHECK(p8.fits);
	CHECK(p1.chosen_mode == FitExecMode::SingleMetal);
	CHECK(p8.chosen_mode == FitExecMode::SingleMetal);
	CHECK(p1.metal_bytes == p8.metal_bytes);

	/* Explicit single-device modes succeed */
	for (FitExecMode m :
	     {FitExecMode::SingleCpu, FitExecMode::SingleMetal, FitExecMode::SingleHip}) {
		FitRequest r;
		r.mode_explicit = true;
		r.explicit_mode = m;
		const FitPlan pl = plan_model_fit(fp, hw, r);
		CHECK(pl.fits);
		CHECK(pl.chosen_mode == m);
	}

	/* Multi-GPU / speculative / PD modes are rejected cleanly */
	for (FitExecMode m : {FitExecMode::LayerSplit, FitExecMode::ExpertSplit,
	                      FitExecMode::Speculative, FitExecMode::PrefillDecode}) {
		FitRequest r;
		r.mode_explicit = true;
		r.explicit_mode = m;
		const FitPlan pl = plan_model_fit(fp, hw, r);
		CHECK(!pl.fits);
		CHECK(!pl.reason.empty());
	}
}

/* ---- 2. Live CinderServer + Ollama + Dormancy + CinderRouterServer + cmd_speak ---- */

void test_tts_server_and_router(const fs::path &ckpt_dir)
{
	std::printf(
		"[test] CinderServer /v1/audio/speech, Ollama, dormancy, router, cmd_speak...\n");
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "qwen3-tts-tiny";
	sopts.api_key = "test-tts-token";
	sopts.engine.model_path = ckpt_dir.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.auto_mode = false;
	sopts.engine.max_tts_chars = 256u;
	sopts.engine.max_tts_seconds = 30u;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	REQUIRE(port > 0u);

	/* 2a. GET /v1/models */
	{
		const auto r = http_request(port, "GET", "/v1/models", "", "", "test-tts-token");
		CHECK(r.status == 200);
		JsonValue j;
		REQUIRE(json_parse(r.body, j) == 0);
		REQUIRE(j.find("data") && j["data"].is_array() &&
		        j["data"].as_array().size() == 1u);
		JsonValue &m = j["data"].as_array()[0];
		CHECK(m.find("id") && m["id"].as_string() == "qwen3-tts-tiny");
		CHECK(m.find("task") && m["task"].as_string() == "audio_speech");
		CHECK(m.find("tts") && m["tts"].is_bool() && m["tts"].as_bool());
		CHECK(m.find("audio") && m["audio"].is_bool() && !m["audio"].as_bool());
		REQUIRE(m.find("voices") && m["voices"].is_array());
		bool saw_vivian = false;
		bool saw_ryan = false;
		for (const JsonValue &v : m["voices"].as_array()) {
			if (v.is_string() && v.as_string() == "vivian")
				saw_vivian = true;
			if (v.is_string() && v.as_string() == "ryan")
				saw_ryan = true;
		}
		CHECK(saw_vivian && saw_ryan);
	}

	/* 2b. GET /v1/status & Ollama /api/tags, /api/ps, /api/show */
	{
		const auto st = http_request(port, "GET", "/v1/status", "", "", "test-tts-token");
		CHECK(st.status == 200);
		JsonValue sj;
		REQUIRE(json_parse(st.body, sj) == 0);
		REQUIRE(sj.find("data") && sj["data"].is_array() && !sj["data"].as_array().empty());
		JsonValue &c0 = sj["data"].as_array()[0];
		CHECK(c0.find("cinder") && c0["cinder"].find("tts") &&
		      c0["cinder"]["tts"].as_bool());

		const auto tags = http_request(port, "GET", "/api/tags", "", "", "test-tts-token");
		CHECK(tags.status == 200);
		CHECK(tags.body.find("qwen3-tts-tiny") != std::string::npos);

		const auto ps = http_request(port, "GET", "/api/ps", "", "", "test-tts-token");
		CHECK(ps.status == 200);
		CHECK(ps.body.find("qwen3-tts-tiny") != std::string::npos);

		const auto show = http_request(port, "POST", "/api/show", "application/json",
		                               R"({"model":"qwen3-tts-tiny"})", "test-tts-token");
		CHECK(show.status == 200);
		JsonValue sh;
		REQUIRE(json_parse(show.body, sh) == 0);
		REQUIRE(sh.find("capabilities") && sh["capabilities"].is_array());
		bool has_audio_speech = false;
		for (const JsonValue &c : sh["capabilities"].as_array()) {
			if (c.is_string() && c.as_string() == "audio_speech")
				has_audio_speech = true;
		}
		CHECK(has_audio_speech);
	}

	/* 2c. POST /v1/audio/speech across wav, pcm, flac, aac + OpenAI alias + native speaker */
	std::string pcm_seed42;
	{
		/* WAV with OpenAI alias "alloy" + seed 42 */
		const auto r_wav = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"alloy","response_format":"wav","seed":42})",
			"test-tts-token");
		CHECK(r_wav.status == 200);
		CHECK(r_wav.headers.find("audio/wav") != std::string::npos);
		REQUIRE(r_wav.body.size() > 44u);
		const size_t expected_pcm_bytes = r_wav.body.size() - 44u;
		CHECK(expected_pcm_bytes >= 8u * 128u * 2u);
		CHECK(expected_pcm_bytes % (128u * 2u) == 0u);
		CHECK(r_wav.body.compare(0u, 4u, "RIFF") == 0);
		CHECK(r_wav.body.compare(8u, 4u, "WAVE") == 0);
		const uint32_t data_sz =
			read_u32_le(reinterpret_cast<const uint8_t *>(r_wav.body.data() + 40u));
		CHECK(data_sz == expected_pcm_bytes);
		DecodedAudio dec_wav;
		std::string derr;
		AudioDecodeOptions dopt;
		dopt.target_sample_rate = 24000u;
		CHECK(audio_decode_bytes(reinterpret_cast<const uint8_t *>(r_wav.body.data()),
		                         r_wav.body.size(), "speech.wav", dopt, dec_wav,
		                         &derr) == 0);
		CHECK(dec_wav.pcm.size() == expected_pcm_bytes / 2u);

		/* PCM with native speaker "vivian" + seed 42 -> exact match with WAV payload */
		const auto r_pcm1 = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"vivian","response_format":"pcm","seed":42})",
			"test-tts-token");
		CHECK(r_pcm1.status == 200);
		CHECK(r_pcm1.headers.find("audio/pcm") != std::string::npos);
		CHECK(r_pcm1.body.size() == expected_pcm_bytes);
		CHECK(r_pcm1.body == r_wav.body.substr(44u));
		pcm_seed42 = r_pcm1.body;

		/* Seed determinism check */
		const auto r_pcm2 = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"alloy","response_format":"pcm","seed":42})",
			"test-tts-token");
		CHECK(r_pcm2.status == 200);
		CHECK(r_pcm2.body == pcm_seed42);

		/* Native speaker "ryan" + instructions + language + speed = 1.25 */
		const auto r_fast = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"ryan","instructions":"Warm tone","language":"en","response_format":"pcm","speed":1.25,"seed":7})",
			"test-tts-token");
		CHECK(r_fast.status == 200);
		CHECK(!r_fast.body.empty());
		CHECK(r_fast.body.size() < pcm_seed42.size());

		/* FLAC via AudioToolbox + roundtrip decode */
		const auto r_nova_pcm = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"nova","response_format":"pcm","seed":42})",
			"test-tts-token");
		CHECK(r_nova_pcm.status == 200);
		CHECK(!r_nova_pcm.body.empty());
		const auto r_flac = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"nova","response_format":"flac","seed":42})",
			"test-tts-token");
		CHECK(r_flac.status == 200);
		CHECK(r_flac.headers.find("audio/flac") != std::string::npos);
		REQUIRE(r_flac.body.size() > 8u);
		CHECK(r_flac.body.compare(0u, 4u, "fLaC") == 0);
		DecodedAudio dec_flac;
		CHECK(audio_decode_bytes(reinterpret_cast<const uint8_t *>(r_flac.body.data()),
		                         r_flac.body.size(), "speech.flac", dopt, dec_flac,
		                         &derr) == 0);
		CHECK(dec_flac.pcm.size() == r_nova_pcm.body.size() / 2u);

		/* AAC (M4A) via AudioToolbox + roundtrip decode */
		const auto r_aac = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"echo","response_format":"aac","seed":42})",
			"test-tts-token");
		CHECK(r_aac.status == 200);
		CHECK(r_aac.headers.find("audio/aac") != std::string::npos);
		REQUIRE(r_aac.body.size() > 16u);
		CHECK(r_aac.body.find("ftyp") != std::string::npos);
		DecodedAudio dec_aac;
		CHECK(audio_decode_bytes(reinterpret_cast<const uint8_t *>(r_aac.body.data()),
		                         r_aac.body.size(), "speech.m4a", dopt, dec_aac,
		                         &derr) == 0);
		CHECK(!dec_aac.pcm.empty());
	}

	/* 2d. Chunked streaming: stream=true (pcm & wav) and stream_format="audio" */
	{
		const auto s_pcm = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"alloy","response_format":"pcm","stream":true,"seed":42})",
			"test-tts-token");
		CHECK(s_pcm.status == 200);
		CHECK(s_pcm.chunked);
		CHECK(s_pcm.headers.find("audio/pcm") != std::string::npos);
		CHECK(s_pcm.body.size() == pcm_seed42.size());

		const auto s_wav = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"alloy","response_format":"wav","stream_format":"audio","seed":42})",
			"test-tts-token");
		CHECK(s_wav.status == 200);
		CHECK(s_wav.chunked);
		CHECK(s_wav.headers.find("audio/wav") != std::string::npos);
		REQUIRE(s_wav.body.size() == 44u + pcm_seed42.size());
		CHECK(s_wav.body.compare(0u, 4u, "RIFF") == 0);
		CHECK(s_wav.body.compare(8u, 4u, "WAVE") == 0);
		const uint32_t riff_sz =
			read_u32_le(reinterpret_cast<const uint8_t *>(s_wav.body.data() + 4u));
		const uint32_t data_sz =
			read_u32_le(reinterpret_cast<const uint8_t *>(s_wav.body.data() + 40u));
		CHECK(riff_sz == 0xFFFFFFFFu);
		CHECK(data_sz == 0xFFFFFFFFu);
	}

	/* 2e. /metrics counter */
	{
		const auto met = http_request(port, "GET", "/metrics", "", "", "test-tts-token");
		CHECK(met.status == 200);
		CHECK(met.body.find("cinder_serve_tts_requests_total") != std::string::npos);
	}

	/* 2f. Validation & cross-task error rejections */
	{
		/* Empty / missing / oversized input */
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":""})", "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"voice":"alloy"})", "test-tts-token")
		              .status == 400);
		const std::string big_text(300u, 'a');
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   "{\"input\":\"" + big_text + "\"}", "test-tts-token")
		              .status == 400);

		/* Unknown voice */
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":"hi","voice":"nonexistent_speaker"})",
		                   "test-tts-token")
		              .status == 400);

		/* Unsupported formats mp3 / opus */
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":"hi","response_format":"mp3"})", "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":"hi","response_format":"opus"})", "test-tts-token")
		              .status == 400);

		/* stream=true + flac / aac */
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":"hi","response_format":"flac","stream":true})",
		                   "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":"hi","response_format":"aac","stream":true})",
		                   "test-tts-token")
		              .status == 400);

		/* Out-of-range speed */
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":"hi","speed":0.1})", "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   R"({"input":"hi","speed":5.0})", "test-tts-token")
		              .status == 400);

		/* Cross-task guards on TTS server */
		CHECK(http_request(port, "POST", "/v1/chat/completions", "application/json",
		                   R"({"messages":[{"role":"user","content":"hi"}]})",
		                   "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/completions", "application/json",
		                   R"({"prompt":"hi"})", "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/embeddings", "application/json",
		                   R"({"input":"hi"})", "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/rerank", "application/json",
		                   R"({"query":"q","documents":["a"]})", "test-tts-token")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/audio/transcriptions", "application/json",
		                   "{}", "test-tts-token")
		              .status == 400);
	}

	/* 2g. Dormancy (POST /v1/memory/release) & transparent wake */
	{
		const auto rel =
			http_request(port, "POST", "/v1/memory/release", "", "", "test-tts-token");
		CHECK(rel.status == 200);
		const auto st = http_request(port, "GET", "/v1/status", "", "", "test-tts-token");
		CHECK(st.status == 200);
		CHECK(st.body.find("\"dormant\"") != std::string::npos);

		const auto wake = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"qwen3-tts-tiny","input":"Waking up","voice":"alloy","response_format":"wav","seed":42})",
			"test-tts-token");
		CHECK(wake.status == 200);
		CHECK(wake.body.compare(0u, 4u, "RIFF") == 0);
	}

	/* 2h. Live cmd_speak against CinderServer (wav, pcm, --stream) */
	{
		TempDir cli_td("speak_live");
		const std::string srv_url = "http://127.0.0.1:" + std::to_string(port);

		const fs::path wav_out = cli_td.path / "out.wav";
		CHECK(cmd_speak(InstallPaths{},
		                {"Hello world", "--server", srv_url, "--api-key", "test-tts-token",
		                 "--voice", "alloy", "--format", "wav", "--seed", "42", "--output",
		                 wav_out.string()}) == 0);
		const std::string wav_bytes = read_file_bytes(wav_out);
		CHECK(wav_bytes.size() == 44u + pcm_seed42.size());
		CHECK(wav_bytes.compare(0u, 4u, "RIFF") == 0);
		CHECK(wav_bytes.substr(44u) == pcm_seed42);

		const fs::path pcm_out = cli_td.path / "out.pcm";
		CHECK(cmd_speak(InstallPaths{},
		                {"Hello world", "--server", srv_url, "--api-key", "test-tts-token",
		                 "--voice", "alloy", "--format", "pcm", "--stream", "--seed", "42",
		                 "--output", pcm_out.string()}) == 0);
		CHECK(read_file_bytes(pcm_out).size() == pcm_seed42.size());

		const fs::path swav_out = cli_td.path / "out_stream.wav";
		CHECK(cmd_speak(InstallPaths{},
		                {"Hello world", "--server", srv_url, "--api-key", "test-tts-token",
		                 "--voice", "alloy", "--format", "wav", "--stream", "--seed", "42",
		                 "--output", swav_out.string()}) == 0);
		const std::string swav_bytes = read_file_bytes(swav_out);
		CHECK(swav_bytes.size() == 44u + pcm_seed42.size());
		CHECK(swav_bytes.compare(0u, 4u, "RIFF") == 0);
		CHECK(read_u32_le(reinterpret_cast<const uint8_t *>(swav_bytes.data() + 40u)) ==
		      0xFFFFFFFFu);
	}

	/* 2i. CinderRouterServer role="tts" config, Metal-first auto, role guards & live proxy */
	{
		TempDir rtd("router_tts");
		const std::string toml = "[router]\n"
		                         "discover_cache = false\n"
		                         "auto_policy = \"hip-first\"\n\n"
		                         "[[models]]\n"
		                         "id = \"qwen3-tts-tiny\"\n"
		                         "model = \"" +
		                         ckpt_dir.string() +
		                         "\"\n"
		                         "role = \"tts\"\n"
		                         "mode = \"single-cpu\"\n"
		                         "max_tts_chars = 2048\n"
		                         "max_tts_seconds = 120\n\n"
		                         "[[models]]\n"
		                         "id = \"chat-dummy\"\n"
		                         "model = \"" +
		                         ckpt_dir.string() +
		                         "\"\n"
		                         "role = \"chat\"\n"
		                         "mode = \"single-cpu\"\n";
		const fs::path toml_path = rtd.path / "router.toml";
		write_text_file(toml_path, toml);

		RouterConfig rcfg;
		std::string rerr;
		REQUIRE(load_router_config(toml_path.string(), "", false, rcfg, &rerr) == 0);
		REQUIRE(rcfg.models.size() == 2u);
		CHECK(rcfg.models[0].role == RouterModelRole::Tts);
		CHECK(rcfg.models[0].max_tts_chars.has_value() &&
		      *rcfg.models[0].max_tts_chars == 2048u);
		CHECK(rcfg.models[0].max_tts_seconds.has_value() &&
		      *rcfg.models[0].max_tts_seconds == 120u);

		/* Verify child argv forwarding includes --max-tts-chars & --max-tts-seconds */
		FitPlan fake_plan;
		fake_plan.fits = true;
		fake_plan.chosen_mode = FitExecMode::SingleCpu;
		const auto argv = build_child_serve_args(rcfg.models[0], fake_plan, "/tmp/p.port");
		bool saw_chars = false;
		bool saw_secs = false;
		for (size_t i = 0u; i + 1u < argv.size(); ++i) {
			if (argv[i] == "--max-tts-chars" && argv[i + 1u] == "2048")
				saw_chars = true;
			if (argv[i] == "--max-tts-seconds" && argv[i + 1u] == "120")
				saw_secs = true;
		}
		CHECK(saw_chars);
		CHECK(saw_secs);

		/* Reserved extra_args guard for --max-tts-chars / --max-tts-seconds */
		{
			const std::string bad_toml =
				"[router]\ndiscover_cache = false\n\n[[models]]\nid = "
				"\"t\"\nmodel = \"" +
				ckpt_dir.string() +
				"\"\nextra_args = [\"--max-tts-chars\", \"512\"]\n";
			const fs::path bad_path = rtd.path / "bad.toml";
			write_text_file(bad_path, bad_toml);
			RouterConfig bad_cfg;
			CHECK(load_router_config(bad_path.string(), "", false, bad_cfg, &rerr) !=
			      0);
		}

		/* Start a no-auth child CinderServer for router forwarding */
		ServerOptions child_opts = sopts;
		child_opts.api_key.clear();
		CinderServer child_srv;
		REQUIRE(child_srv.start(child_opts, &err) == 0);
		REQUIRE(child_srv.wait_ready(15000u, &err) == 0);
		const uint16_t child_port = child_srv.bound_port();

		ChildProcessOps ops;
		ops.probe_hardware = []() {
			HardwareProfile hw;
			hw.host_ram_bytes = 64ull * kTestGiB;
			hw.metal_working_set_bytes = 32ull * kTestGiB;
			hw.hip_available = true;
			hw.hip_vram_total_bytes = 32ull * kTestGiB;
			hw.hip_vram_free_bytes = 28ull * kTestGiB;
			return hw;
		};
		ops.inspect_model = [](const std::string &path, KvCacheType k, KvCacheType v,
		                       ModelFootprint &out, std::string *e) {
			return inspect_model_footprint(path, k, v, out, e);
		};
		ops.spawn_and_wait_ready = [child_port](const RouterModelConfig &, const FitPlan &,
		                                        const std::string &, uint16_t &out_port,
		                                        pid_t &out_pid, std::string &) -> int {
			out_port = child_port;
			out_pid = 4243;
			return 0;
		};
		ops.stop_and_reap = [](pid_t) {};
		ops.is_alive = [](pid_t) { return true; };

		RouterServerOptions rsopts;
		rsopts.config = rcfg;
		rsopts.config.port = 0u;
		CinderRouterServer router(InstallPaths{}, rsopts, ops);
		REQUIRE(router.start(&rerr) == 0);
		const uint16_t rport = router.bound_port();
		REQUIRE(rport > 0u);

		/* Forwarded fixed-Content-Length binary WAV response */
		{
			const auto r = http_request(
				rport, "POST", "/v1/audio/speech", "application/json",
				R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"alloy","response_format":"wav","seed":42})");
			CHECK(r.status == 200);
			CHECK(!r.chunked);
			CHECK(r.headers.find("audio/wav") != std::string::npos);
			CHECK(r.body.size() == 44u + pcm_seed42.size());
			CHECK(r.body.compare(0u, 4u, "RIFF") == 0);
		}

		/* Forwarded chunked streaming WAV response */
		{
			const auto r = http_request(
				rport, "POST", "/v1/audio/speech", "application/json",
				R"({"model":"qwen3-tts-tiny","input":"Hello world","voice":"alloy","response_format":"wav","stream":true,"seed":42})");
			CHECK(r.status == 200);
			CHECK(r.chunked);
			CHECK(r.headers.find("audio/wav") != std::string::npos);
			CHECK(r.body.size() == 44u + pcm_seed42.size());
			CHECK(r.body.compare(0u, 4u, "RIFF") == 0);
		}

		/* Role guards: chat model rejects /v1/audio/speech; tts model rejects chat; lora rejected */
		{
			CHECK(http_request(rport, "POST", "/v1/audio/speech", "application/json",
			                   R"({"model":"chat-dummy","input":"hi"})")
			              .status == 400);
			CHECK(http_request(
				      rport, "POST", "/v1/chat/completions", "application/json",
				      R"({"model":"qwen3-tts-tiny","messages":[{"role":"user","content":"hi"}]})")
			              .status == 400);
			CHECK(http_request(
				      rport, "POST", "/v1/audio/speech", "application/json",
				      R"({"model":"qwen3-tts-tiny","input":"hi","lora":"adapter1"})")
			              .status == 400);
		}

		router.stop();
		child_srv.stop();
	}

	srv.stop();
}

/* ---- 3. Non-TTS server rejects /v1/audio/speech & keeps 64 MiB HTTP body cap ---- */

void test_non_tts_server_guards()
{
	std::printf("[test] Non-TTS server /v1/audio/speech guard & 64 MiB body cap...\n");
	EngineOptions eo;
	CHECK(compute_max_http_body_bytes(eo, false, false) == 64u * 1024u * 1024u);

	TempDir td("non_tts");
	REQUIRE(scripted_synth::create_scripted_qwen3_dir(td.path, {"o", "k"}, {}));
	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "qwen3-tiny";
	sopts.engine.model_path = td.path.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.auto_mode = false;
	sopts.engine.context_len = 512u;
	sopts.engine.max_tokens = 16u;
	sopts.engine.max_batch_size = 1u;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	REQUIRE(port > 0u);

	const auto r = http_request(port, "POST", "/v1/audio/speech", "application/json",
	                            R"({"input":"hello","voice":"alloy"})");
	CHECK(r.status == 400);

	srv.stop();
}

/* ---- 4. cmd_speak CLI parsing & remote HTTP edge cases ---- */

int start_oneshot_mock_server(bool ipv6, uint16_t &out_port,
                              std::function<void(int, const std::string &)> handler,
                              std::thread &out_thread)
{
	const int sfd = ::socket(ipv6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
	if (sfd < 0)
		return -errno;
	const int one = 1;
	(void)::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	if (ipv6) {
		struct sockaddr_in6 addr6;
		std::memset(&addr6, 0, sizeof(addr6));
		addr6.sin6_family = AF_INET6;
		addr6.sin6_addr = in6addr_loopback;
		addr6.sin6_port = htons(0);
		if (::bind(sfd, reinterpret_cast<struct sockaddr *>(&addr6), sizeof(addr6)) != 0 ||
		    ::listen(sfd, 4) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		socklen_t len = sizeof(addr6);
		if (::getsockname(sfd, reinterpret_cast<struct sockaddr *>(&addr6), &len) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		out_port = ntohs(addr6.sin6_port);
	} else {
		struct sockaddr_in addr4;
		std::memset(&addr4, 0, sizeof(addr4));
		addr4.sin_family = AF_INET;
		addr4.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr4.sin_port = htons(0);
		if (::bind(sfd, reinterpret_cast<struct sockaddr *>(&addr4), sizeof(addr4)) != 0 ||
		    ::listen(sfd, 4) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		socklen_t len = sizeof(addr4);
		if (::getsockname(sfd, reinterpret_cast<struct sockaddr *>(&addr4), &len) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		out_port = ntohs(addr4.sin_port);
	}

	out_thread = std::thread([sfd, handler = std::move(handler)]() {
		const int cfd = ::accept(sfd, nullptr, nullptr);
		::close(sfd);
		if (cfd < 0)
			return;
		struct timeval tv;
		std::memset(&tv, 0, sizeof(tv));
		tv.tv_sec = 5;
		(void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
		std::string req;
		char buf[4096];
		while (req.find("\r\n\r\n") == std::string::npos) {
			const ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
			if (r <= 0)
				break;
			req.append(buf, static_cast<size_t>(r));
		}
		handler(cfd, req);
		::close(cfd);
	});
	return 0;
}

void test_speak_cli_and_edge_cases()
{
	std::printf("[test] cinder speak CLI parsing, IPv6, chunked errors & early EPIPE...\n");

	/* 4a. Argument parsing & JSON request builder */
	{
		SpeakCliOptions opts;
		std::string err;
		CHECK(parse_speak_cli_args({"Hello Cinder",
		                            "--server",
		                            "http://127.0.0.1:18080",
		                            "--model",
		                            "qwen3-tts",
		                            "--voice",
		                            "vivian",
		                            "--instructions",
		                            "Warm tone",
		                            "--language",
		                            "en",
		                            "--format",
		                            "pcm",
		                            "--speed",
		                            "1.25",
		                            "--stream",
		                            "--seed",
		                            "99",
		                            "--output",
		                            "out.pcm"},
		                           opts, err) == 0);
		CHECK(opts.text == "Hello Cinder");
		CHECK(opts.server_url == "http://127.0.0.1:18080");
		CHECK(opts.model == "qwen3-tts");
		CHECK(opts.voice == "vivian");
		CHECK(opts.instructions == "Warm tone");
		CHECK(opts.language == "en");
		CHECK(opts.format == "pcm");
		CHECK(std::fabs(opts.speed - 1.25f) < 1e-5f);
		CHECK(opts.stream);
		CHECK(opts.has_seed && opts.seed == 99u);
		CHECK(opts.output_path == "out.pcm");

		JsonValue payload = build_speech_request_json(opts, opts.text);
		CHECK(payload["model"].as_string() == "qwen3-tts");
		CHECK(payload["input"].as_string() == "Hello Cinder");
		CHECK(payload["voice"].as_string() == "vivian");
		CHECK(payload["response_format"].as_string() == "pcm");
		CHECK(payload["stream"].as_bool());
		CHECK(payload["stream_format"].as_string() == "audio");
		CHECK(payload["seed"].as_int() == 99);

		/* Reject invalid options, CRLF, bare IPv6, stream+flac/aac, stream without server */
		SpeakCliOptions bad;
		CHECK(parse_speak_cli_args({"hi"}, bad, err) != 0);
		CHECK(parse_speak_cli_args({"--server", "http://127.0.0.1:18080"}, bad, err) != 0);
		CHECK(parse_speak_cli_args({"hi", "--model", "m", "--format", "mp3"}, bad, err) !=
		      0);
		CHECK(parse_speak_cli_args({"hi", "--model", "m", "--speed", "0.1"}, bad, err) !=
		      0);
		CHECK(parse_speak_cli_args({"hi", "--model", "m", "--stream"}, bad, err) != 0);
		CHECK(parse_speak_cli_args({"hi", "--server", "http://127.0.0.1:18080", "--format",
		                            "flac", "--stream"},
		                           bad, err) != 0);
		CHECK(parse_speak_cli_args({"hi", "--server", "http://127.0.0.1:18080", "--format",
		                            "aac", "--stream"},
		                           bad, err) != 0);
		CHECK(parse_speak_cli_args(
			      {"hi", "--server", "http://127.0.0.1:18080\r\nX-Inject: 1"}, bad,
			      err) != 0);
		CHECK(parse_speak_cli_args(
			      {"hi", "--server", "http://[::1]:18080", "--api-key", "bad\r\nkey"},
			      bad, err) != 0);
		CHECK(parse_speak_cli_args({"hi", "--server", "http://::1:18080"}, bad, err) != 0);
		CHECK(parse_speak_cli_args({"hi", "--server", "http://127.0.0.1:18080?x=1"}, bad,
		                           err) != 0);
	}

	TempDir td("speak_edge");

	/* 4b. IPv6 [::1] Host header formatting + chunked audio with extension & trailer */
	{
		uint16_t port = 0u;
		std::string seen_req;
		std::thread th;
		const int rc = start_oneshot_mock_server(
			true, port,
			[&](int cfd, const std::string &req_hdr) {
				seen_req = req_hdr;
				const std::string resp =
					"HTTP/1.1 200 OK\r\n"
					"Content-Type: audio/pcm\r\n"
					"Transfer-Encoding: chunked\r\n"
					"Connection: close\r\n\r\n"
					"4;ext=1\r\n\x01\x02\x03\x04\r\n0\r\nX-Trailer: 1\r\n\r\n";
				(void)send_all(cfd, resp.data(), resp.size());
			},
			th);
		if (rc == 0) {
			const fs::path out_p = td.path / "ipv6.pcm";
			const std::string url = "http://[::1]:" + std::to_string(port);
			CHECK(cmd_speak(InstallPaths{},
			                {"hello", "--server", url, "--format", "pcm", "--stream",
			                 "--output", out_p.string()}) == 0);
			th.join();
			const std::string expected_host =
				"Host: [::1]:" + std::to_string(port) + "\r\n";
			CHECK(seen_req.find(expected_host) != std::string::npos);
			CHECK(read_file_bytes(out_p) == std::string("\x01\x02\x03\x04", 4u));
		}
	}

	/* 4c. Chunked overflow size rejected and partial output unlinked */
	{
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string resp = "HTTP/1.1 200 OK\r\n"
								 "Content-Type: audio/pcm\r\n"
								 "Transfer-Encoding: chunked\r\n"
								 "Connection: close\r\n\r\n"
								 "ffffffffffffffff\r\n";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "overflow.pcm";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_speak(InstallPaths{}, {"hello", "--server", url, "--format", "pcm",
		                                 "--stream", "--output", out_p.string()}) == 1);
		th.join();
		CHECK(!fs::exists(out_p));
	}

	/* 4d. Truncated chunked stream rejected and partial output unlinked */
	{
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string resp = "HTTP/1.1 200 OK\r\n"
								 "Content-Type: audio/pcm\r\n"
								 "Transfer-Encoding: chunked\r\n"
								 "Connection: close\r\n\r\n"
								 "4\r\nabcd\r\n";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "trunc.pcm";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_speak(InstallPaths{}, {"hello", "--server", url, "--format", "pcm",
		                                 "--stream", "--output", out_p.string()}) == 1);
		th.join();
		CHECK(!fs::exists(out_p));
	}

	/* 4e. Early 413 response while sending large body (SO_NOSIGPIPE + read response on EPIPE) */
	{
		const fs::path big_txt = td.path / "big.txt";
		write_text_file(big_txt, std::string(100000u, 'x'));
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string resp =
						"HTTP/1.1 413 Payload Too Large\r\n"
						"Content-Type: application/json\r\n"
						"Content-Length: 27\r\n"
						"Connection: close\r\n\r\n"
						R"({"error":{"message":"big"}})";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "early_413.wav";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_speak(InstallPaths{}, {"--input-file", big_txt.string(), "--server", url,
		                                 "--output", out_p.string()}) == 1);
		th.join();
		CHECK(!fs::exists(out_p));
	}
}

} /* namespace */

int main()
{
	TempDir td("tts_ckpt");
	write_tiny_tts_checkpoint(td.path);

	test_tts_model_fit(td.path);
	test_tts_server_and_router(td.path);
	test_non_tts_server_guards();
	test_speak_cli_and_edge_cases();

	if (g_fails == 0) {
		std::printf("PASS test_engine_tts_server (all checks passed)\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL test_engine_tts_server (%d failures)\n", g_fails);
	return 1;
}
