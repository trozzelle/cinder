/*
 * Cinder: tests/test_engine_tts_extra_server.mm
 *
 * End-to-end integration tests for Orpheus-3B (+ SNAC 24 kHz) & Kokoro-82M serving, CLI, and fit:
 *   - model_fit sizing & placement: Kokoro (~350 MiB single-device only) and
 *     OrpheusTts (Llama-3.2 3B + SNAC 24 kHz ~80 MiB, single-device & dual-GPU backbone)
 *   - CLI flag parsing (--snac-model, --tts-arch) for cinder speak + cinder-infer/cinder-serve
 *   - CinderServer HTTP POST /v1/audio/speech for Orpheus-3B and Kokoro-82M:
 *     wav, pcm, flac, aac, streaming WAV/PCM (chunked + 0xFFFFFFFF header),
 *     OpenAI aliases, Kokoro voice blends, dormancy/wake, cross-task 400 guards
 *   - GET /v1/audio/voices (architecture-specific voice lists + non-TTS 400 guard)
 *   - POST /api/show ("audio_speech", "tts", "voices" capabilities + voice list)
 *   - HTTP 400 with supported voice list on unknown voice (non-streaming & streaming)
 *   - Live Metal 4 CinderServer parity when run without ASan (`make test-engine-tts-extra-server`)
 */
#include "modalities/audio/audio_decode.h"
#include "modalities/audio/audio_encode.h"
#include "base/audio_encode_pcm.h"
#include "cli/cinder_speak.h"
#include "fit/cli_options.h"
#include "base/json.h"
#include "core/kokoro_config.h"
#include "fit/model_fit.h"
#include "core/orpheus_config.h"
#include "runtime/scheduler/scheduler.h"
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
#include <memory>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__has_feature)
#define CINDER_TEST_HAS_ASAN __has_feature(address_sanitizer)
#elif defined(__SANITIZE_ADDRESS__)
#define CINDER_TEST_HAS_ASAN 1
#else
#define CINDER_TEST_HAS_ASAN 0
#endif

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::cli;

namespace
{

constexpr uint64_t kTestGiB = 1024ull * 1024ull * 1024ull;
constexpr uint64_t kTestMiB = 1024ull * 1024ull;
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
		std::string tmpl = std::string("/tmp/cinder_tts_extra_srv_") + tag + "_XXXXXX";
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
	fs::create_directories(p.parent_path());
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_bytes_file(const fs::path &p, const std::vector<uint8_t> &bytes)
{
	fs::create_directories(p.parent_path());
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(bytes.data()),
	        static_cast<std::streamsize>(bytes.size()));
}

struct SafetensorsEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_safetensors_file(const fs::path &p, const std::vector<SafetensorsEntry> &entries)
{
	fs::create_directories(p.parent_path());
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
	const uint64_t hdr_len = hdr_str.size();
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

uint16_t float_to_bf16(float x)
{
	uint32_t u = 0u;
	std::memcpy(&u, &x, sizeof(u));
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

void add_mlx_affine_f32_sb(std::vector<SafetensorsEntry> &entries, const std::string &prefix,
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
		SafetensorsEntry{prefix + ".scales", "F32", {rows, n_groups}, f32_bytes(scales)});
	entries.push_back(
		SafetensorsEntry{prefix + ".biases", "F32", {rows, n_groups}, f32_bytes(biases)});
}

std::vector<uint8_t> make_uncompressed_pt_zip(const std::vector<float> &vals)
{
	const std::string entry_name = "archive/data/0";
	const uint32_t data_sz = static_cast<uint32_t>(vals.size() * sizeof(float));
	const uint16_t name_len = static_cast<uint16_t>(entry_name.size());
	std::vector<uint8_t> out(30u + name_len + data_sz, 0u);
	out[0] = 0x50u;
	out[1] = 0x4bu;
	out[2] = 0x03u;
	out[3] = 0x04u;
	out[4] = 20u;
	out[18] = static_cast<uint8_t>(data_sz & 0xffu);
	out[19] = static_cast<uint8_t>((data_sz >> 8u) & 0xffu);
	out[20] = static_cast<uint8_t>((data_sz >> 16u) & 0xffu);
	out[21] = static_cast<uint8_t>((data_sz >> 24u) & 0xffu);
	std::memcpy(out.data() + 22u, out.data() + 18u, 4u);
	out[26] = static_cast<uint8_t>(name_len & 0xffu);
	out[27] = static_cast<uint8_t>((name_len >> 8u) & 0xffu);
	std::memcpy(out.data() + 30u, entry_name.data(), name_len);
	if (data_sz > 0u)
		std::memcpy(out.data() + 30u + name_len, vals.data(), data_sz);
	return out;
}

void write_snac_checkpoint(const fs::path &dir)
{
	JsonValue cfg = JsonValue::make_object();
	cfg["sampling_rate"] = 24000;
	cfg["encoder_dim"] = 2; /* latent_dim = 32 */
	cfg["decoder_dim"] = 32;
	cfg["codebook_size"] = 16;
	cfg["codebook_dim"] = 4;
	JsonValue dr = JsonValue::make_array();
	dr.push_back(4);
	dr.push_back(4);
	dr.push_back(2);
	dr.push_back(2); /* decoder_hop = 64; samples_per_frame = 256 */
	cfg["decoder_rates"] = std::move(dr);
	JsonValue vq = JsonValue::make_array();
	vq.push_back(4);
	vq.push_back(2);
	vq.push_back(1);
	cfg["vq_strides"] = std::move(vq);
	cfg["noise"] = true;
	cfg["depthwise"] = true;
	write_text_file(dir / "config.json", json_stringify(cfg));

	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 100u;

	auto add_wn_conv = [&](const std::string &pfx, uint32_t d0, uint32_t chan, uint32_t k,
	                       bool has_bias) {
		const std::vector<float> g = det_pos_vec(d0, ++seed, 0.4f, 0.8f);
		const std::vector<float> v =
			det_vec(static_cast<size_t>(d0) * chan * k, ++seed, 0.1f);
		entries.push_back(
			SafetensorsEntry{pfx + ".weight_g", "F32", {d0, 1, 1}, f32_bytes(g)});
		entries.push_back(
			SafetensorsEntry{pfx + ".weight_v", "F32", {d0, k, chan}, f32_bytes(v)});
		if (has_bias)
			entries.push_back(SafetensorsEntry{
				pfx + ".bias", "F32", {d0}, f32_bytes(det_vec(d0, ++seed, 0.02f))});
	};

	const uint32_t L = 32u;
	const uint32_t D = 32u;
	for (uint32_t q = 0u; q < 3u; ++q) {
		const std::string qp = "quantizer.quantizers." + std::to_string(q);
		entries.push_back(SafetensorsEntry{qp + ".codebook.weight",
		                                   "F32",
		                                   {16u, 4u},
		                                   f32_bytes(det_vec(16u * 4u, ++seed, 0.2f))});
		add_wn_conv(qp + ".out_proj", L, 4u, 1u, true);
	}
	add_wn_conv("decoder.model.layers.0", L, 1u, 7u, true);
	add_wn_conv("decoder.model.layers.1", D, L, 1u, true);

	const uint32_t rates[4] = {4u, 4u, 2u, 2u};
	for (uint32_t b = 0u; b < 4u; ++b) {
		const uint32_t idx = 2u + b;
		const uint32_t c_in = D >> b;
		const uint32_t c_out = c_in >> 1u;
		const std::string bm =
			"decoder.model.layers." + std::to_string(idx) + ".block.layers.";
		entries.push_back(
			SafetensorsEntry{bm + "0.alpha",
		                         "F32",
		                         {1u, c_in, 1u},
		                         f32_bytes(det_pos_vec(c_in, ++seed, 0.5f, 1.5f))});
		const uint32_t k_t = 2u * rates[b];
		entries.push_back(
			SafetensorsEntry{bm + "1.weight_g",
		                         "F32",
		                         {c_in, 1, 1},
		                         f32_bytes(det_pos_vec(c_in, ++seed, 0.4f, 0.8f))});
		entries.push_back(SafetensorsEntry{
			bm + "1.weight_v",
			"F32",
			{c_in, k_t, c_out},
			f32_bytes(det_vec(static_cast<size_t>(c_in) * k_t * c_out, ++seed, 0.1f))});
		entries.push_back(SafetensorsEntry{
			bm + "1.bias", "F32", {c_out}, f32_bytes(det_vec(c_out, ++seed, 0.02f))});
		add_wn_conv(bm + "2.linear", c_out, c_out, 1u, false);
		for (uint32_t r = 0u; r < 3u; ++r) {
			const uint32_t r_idx = 3u + r;
			const std::string rm = bm + std::to_string(r_idx) + ".block.layers.";
			entries.push_back(SafetensorsEntry{
				rm + "0.alpha",
				"F32",
				{1u, c_out, 1u},
				f32_bytes(det_pos_vec(c_out, ++seed, 0.5f, 1.5f))});
			add_wn_conv(rm + "1", c_out, 1u, 7u, true);
			entries.push_back(SafetensorsEntry{
				rm + "2.alpha",
				"F32",
				{1u, c_out, 1u},
				f32_bytes(det_pos_vec(c_out, ++seed, 0.5f, 1.5f))});
			add_wn_conv(rm + "3", c_out, c_out, 1u, true);
		}
	}
	const uint32_t c_final = D >> 4u;
	entries.push_back(SafetensorsEntry{"decoder.model.layers.6.alpha",
	                                   "F32",
	                                   {1u, c_final, 1u},
	                                   f32_bytes(det_pos_vec(c_final, ++seed, 0.5f, 1.5f))});
	add_wn_conv("decoder.model.layers.7", 1u, c_final, 7u, true);
	write_safetensors_file(dir / "model.safetensors", entries);
}

/*
 * Write a tiny Orpheus-3B checkpoint whose embed_tokens + lm_head state machine
 * deterministically emits 5 valid 7-token SNAC frames (35 audio tokens) followed by
 * <custom_token_2> (128258) whenever prompted with kOrpheusStartOfSpeechId (128257).
 */
void write_tiny_orpheus_checkpoint(const fs::path &dir, bool include_custom_markers = true)
{
	constexpr uint32_t kD = 64u;
	constexpr uint32_t kI = 128u;
	constexpr uint32_t kLayers = 2u;
	constexpr uint32_t kQHeads = 4u;
	constexpr uint32_t kKvHeads = 2u;
	constexpr uint32_t kHeadDim = 16u;
	constexpr uint32_t kVocab = 156940u;

	JsonValue lcfg = JsonValue::make_object();
	lcfg["model_type"] = "llama";
	lcfg["vocab_size"] = static_cast<int64_t>(kVocab);
	lcfg["hidden_size"] = static_cast<int64_t>(kD);
	lcfg["intermediate_size"] = static_cast<int64_t>(kI);
	lcfg["num_hidden_layers"] = static_cast<int64_t>(kLayers);
	lcfg["num_attention_heads"] = static_cast<int64_t>(kQHeads);
	lcfg["num_key_value_heads"] = static_cast<int64_t>(kKvHeads);
	lcfg["head_dim"] = static_cast<int64_t>(kHeadDim);
	lcfg["max_position_embeddings"] = 512;
	lcfg["rms_norm_eps"] = 1e-6;
	lcfg["rope_theta"] = 500000.0;
	lcfg["tie_word_embeddings"] = false;
	write_text_file(dir / "config.json", json_stringify(lcfg));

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

	JsonValue tok_cfg = JsonValue::make_object();
	tok_cfg["bos_token"] = "<|begin_of_text|>";
	tok_cfg["eos_token"] = "<|eot_id|>";
	if (include_custom_markers) {
		JsonValue dec = JsonValue::make_object();
		auto add_sp = [&](int32_t tid, const char *content) {
			JsonValue obj = JsonValue::make_object();
			obj["content"] = content;
			obj["special"] = false;
			dec[std::to_string(tid)] = std::move(obj);
		};
		add_sp(kOrpheusBosTokenId, "<|begin_of_text|>");
		add_sp(kOrpheusEosTokenId, "<|end_of_text|>");
		add_sp(kOrpheusEotTokenId, "<|eot_id|>");
		add_sp(kOrpheusStartOfSpeechId, "<custom_token_1>");
		add_sp(kOrpheusEndOfSpeechId, "<custom_token_2>");
		add_sp(kOrpheusStartOfHumanId, "<custom_token_3>");
		add_sp(kOrpheusEndOfHumanId, "<custom_token_4>");
		add_sp(kOrpheusStartOfAiId, "<custom_token_5>");
		add_sp(kOrpheusEndOfAiId, "<custom_token_6>");
		add_sp(kOrpheusFirstAudioMarkerId, "<custom_token_10>");
		tok_cfg["added_tokens_decoder"] = std::move(dec);
	}
	write_text_file(dir / "tokenizer_config.json", json_stringify(tok_cfg));

	JsonValue gen_cfg = JsonValue::make_object();
	gen_cfg["temperature"] = 0.6;
	gen_cfg["top_p"] = 0.9;
	gen_cfg["repetition_penalty"] = 1.1;
	write_text_file(dir / "generation_config.json", json_stringify(gen_cfg));

	std::vector<float> emb(static_cast<size_t>(kVocab) * kD, 0.0f);
	std::vector<float> head(static_cast<size_t>(kVocab) * kD, 0.0f);

	/* 5 frames * 7 slots = 35 unique audio tokens with codes in [0..15] */
	std::vector<int32_t> seq;
	seq.reserve(37u);
	seq.push_back(kOrpheusStartOfSpeechId);
	for (uint32_t f = 0u; f < 5u; ++f) {
		for (uint32_t s = 0u; s < 7u; ++s) {
			const int32_t code = static_cast<int32_t>((f * 3u + s) % 16u);
			const int32_t tok =
				kOrpheusAudioTokenBase + static_cast<int32_t>(s * 4096u) + code;
			seq.push_back(tok);
		}
	}
	seq.push_back(kOrpheusEndOfSpeechId);
	for (size_t step = 0u; step + 1u < seq.size(); ++step) {
		const size_t dim = step % kD;
		const int32_t cur = seq[step];
		const int32_t nxt = seq[step + 1u];
		emb[static_cast<size_t>(cur) * kD + dim] = 8.0f;
		head[static_cast<size_t>(nxt) * kD + dim] = 20.0f;
	}

	std::vector<SafetensorsEntry> entries;
	entries.push_back(SafetensorsEntry{
		"model.embed_tokens.weight", "BF16", {kVocab, kD}, bf16_bytes(emb)});
	entries.push_back(
		SafetensorsEntry{"lm_head.weight", "BF16", {kVocab, kD}, bf16_bytes(head)});
	entries.push_back(SafetensorsEntry{
		"model.norm.weight", "BF16", {kD}, bf16_bytes(std::vector<float>(kD, 1.0f))});

	const uint32_t qdim = kQHeads * kHeadDim;
	const uint32_t kvdim = kKvHeads * kHeadDim;
	for (uint32_t l = 0u; l < kLayers; ++l) {
		const std::string p = "model.layers." + std::to_string(l) + ".";
		entries.push_back(SafetensorsEntry{p + "input_layernorm.weight",
		                                   "BF16",
		                                   {kD},
		                                   bf16_bytes(std::vector<float>(kD, 1.0f))});
		entries.push_back(SafetensorsEntry{p + "post_attention_layernorm.weight",
		                                   "BF16",
		                                   {kD},
		                                   bf16_bytes(std::vector<float>(kD, 1.0f))});
		entries.push_back(
			SafetensorsEntry{p + "self_attn.q_proj.weight",
		                         "BF16",
		                         {qdim, kD},
		                         bf16_bytes(std::vector<float>(qdim * kD, 0.0f))});
		entries.push_back(
			SafetensorsEntry{p + "self_attn.k_proj.weight",
		                         "BF16",
		                         {kvdim, kD},
		                         bf16_bytes(std::vector<float>(kvdim * kD, 0.0f))});
		entries.push_back(
			SafetensorsEntry{p + "self_attn.v_proj.weight",
		                         "BF16",
		                         {kvdim, kD},
		                         bf16_bytes(std::vector<float>(kvdim * kD, 0.0f))});
		entries.push_back(
			SafetensorsEntry{p + "self_attn.o_proj.weight",
		                         "BF16",
		                         {kD, qdim},
		                         bf16_bytes(std::vector<float>(kD * qdim, 0.0f))});
		entries.push_back(SafetensorsEntry{p + "mlp.gate_proj.weight",
		                                   "BF16",
		                                   {kI, kD},
		                                   bf16_bytes(std::vector<float>(kI * kD, 0.0f))});
		entries.push_back(SafetensorsEntry{p + "mlp.up_proj.weight",
		                                   "BF16",
		                                   {kI, kD},
		                                   bf16_bytes(std::vector<float>(kI * kD, 0.0f))});
		entries.push_back(SafetensorsEntry{p + "mlp.down_proj.weight",
		                                   "BF16",
		                                   {kD, kI},
		                                   bf16_bytes(std::vector<float>(kD * kI, 0.0f))});
	}
	write_safetensors_file(dir / "model.safetensors", entries);
}

JsonValue make_kokoro_vocab_json()
{
	JsonValue v = JsonValue::make_object();
	v[";"] = 1;
	v[":"] = 2;
	v[","] = 3;
	v["."] = 4;
	v["!"] = 5;
	v["?"] = 6;
	v[" "] = 16;
	v["\xe2\x80\x94"] = 7;
	v["\xe2\x80\xa6"] = 8;
	v["\xcb\x88"] = 156;
	v["\xcb\x8c"] = 157;
	int32_t id = 20;
	for (char c = 'a'; c <= 'z'; ++c) {
		std::string s(1u, c);
		v[s] = static_cast<int64_t>(id++);
	}
	const char *ipa_syms[] = {
		"\xc9\x91", "\xc3\xa6", "\xc9\x99", "\xc9\x9a", "\xc9\x9b", "\xc9\x9c", "\xc9\xaa",
		"\xc9\x94", "\xca\x8a", "\xca\x8c", "\xc9\xb9", "\xca\x83", "\xca\x92", "\xce\xb8",
		"\xc3\xb0", "\xc5\x8b", "\xc9\xa1", "\xca\xa7", "\xca\xa4",
	};
	for (const char *sym : ipa_syms)
		v[sym] = static_cast<int64_t>(id++);
	return v;
}

void write_kokoro_checkpoint(const fs::path &dir, bool mlx_layout, uint32_t mlx_bits)
{
	constexpr uint32_t emb_sz = 64u;
	constexpr uint32_t bert_h = 64u;
	constexpr uint32_t bert_heads = 4u;
	constexpr uint32_t bert_inter = 128u;
	constexpr uint32_t hidden_dim = 64u;
	constexpr uint32_t style_dim = 64u;
	constexpr uint32_t max_conv_dim = 64u;
	constexpr uint32_t dim_in = 16u;
	constexpr uint32_t up_init = 32u;

	JsonValue cfg = JsonValue::make_object();
	cfg["dim_in"] = static_cast<int64_t>(dim_in);
	cfg["hidden_dim"] = static_cast<int64_t>(hidden_dim);
	cfg["max_conv_dim"] = static_cast<int64_t>(max_conv_dim);
	cfg["max_dur"] = 8;
	cfg["multispeaker"] = true;
	cfg["n_layer"] = 2;
	cfg["n_mels"] = 80;
	cfg["n_token"] = 178;
	cfg["style_dim"] = static_cast<int64_t>(style_dim);
	cfg["text_encoder_kernel_size"] = 5;

	JsonValue pb = JsonValue::make_object();
	pb["embedding_size"] = static_cast<int64_t>(emb_sz);
	pb["hidden_size"] = static_cast<int64_t>(bert_h);
	pb["num_attention_heads"] = static_cast<int64_t>(bert_heads);
	pb["intermediate_size"] = static_cast<int64_t>(bert_inter);
	pb["max_position_embeddings"] = 512;
	pb["num_hidden_layers"] = 2;
	cfg["plbert"] = std::move(pb);

	JsonValue ist = JsonValue::make_object();
	JsonValue ur = JsonValue::make_array();
	ur.push_back(4);
	ur.push_back(2);
	ist["upsample_rates"] = std::move(ur);
	JsonValue uk = JsonValue::make_array();
	uk.push_back(8);
	uk.push_back(4);
	ist["upsample_kernel_sizes"] = std::move(uk);
	ist["gen_istft_hop_size"] = 2;
	ist["gen_istft_n_fft"] = 8;
	JsonValue rk = JsonValue::make_array();
	rk.push_back(3);
	rk.push_back(5);
	ist["resblock_kernel_sizes"] = std::move(rk);
	JsonValue rd = JsonValue::make_array();
	for (int r = 0; r < 2; ++r) {
		JsonValue d = JsonValue::make_array();
		d.push_back(1);
		d.push_back(3);
		d.push_back(5);
		rd.push_back(std::move(d));
	}
	ist["resblock_dilation_sizes"] = std::move(rd);
	ist["upsample_initial_channel"] = static_cast<int64_t>(up_init);
	cfg["istftnet"] = std::move(ist);
	cfg["vocab"] = make_kokoro_vocab_json();
	write_text_file(dir / "config.json", json_stringify(cfg));

	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 900u;

	auto add_mat = [&](const std::string &name_no_suffix, uint32_t rows, uint32_t cols,
	                   float scale = 0.05f) {
		const std::vector<float> mat =
			det_vec(static_cast<size_t>(rows) * cols, ++seed, scale);
		if (mlx_layout && (cols % 64u) == 0u) {
			add_mlx_affine_f32_sb(entries, name_no_suffix, rows, cols, mat, mlx_bits,
			                      64u);
		} else {
			entries.push_back(SafetensorsEntry{
				name_no_suffix + ".weight", "F32", {rows, cols}, f32_bytes(mat)});
		}
	};
	auto add_vec = [&](const std::string &name, uint32_t len, float val_lo, float val_hi) {
		entries.push_back(SafetensorsEntry{
			name, "F32", {len}, f32_bytes(det_pos_vec(len, ++seed, val_lo, val_hi))});
	};
	auto add_linear = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d,
	                      bool has_bias = true) {
		add_mat(prefix, out_d, in_d);
		if (has_bias)
			add_vec(prefix + ".bias", out_d, -0.02f, 0.02f);
	};
	auto add_ln = [&](const std::string &prefix, uint32_t dim, bool pt_gamma_beta) {
		const char *wk = (pt_gamma_beta && !mlx_layout) ? ".gamma" : ".weight";
		const char *bk = (pt_gamma_beta && !mlx_layout) ? ".beta" : ".bias";
		add_vec(prefix + wk, dim, 0.8f, 1.2f);
		add_vec(prefix + bk, dim, -0.02f, 0.02f);
	};
	auto add_conv = [&](const std::string &prefix, uint32_t d0, uint32_t chan, uint32_t k,
	                    bool wn, bool has_bias) {
		std::vector<uint64_t> sh = mlx_layout ? std::vector<uint64_t>{d0, k, chan}
		                                      : std::vector<uint64_t>{d0, chan, k};
		if (wn) {
			entries.push_back(
				SafetensorsEntry{prefix + ".weight_g",
			                         "F32",
			                         {d0, 1, 1},
			                         f32_bytes(det_pos_vec(d0, ++seed, 0.4f, 0.8f))});
			entries.push_back(SafetensorsEntry{
				prefix + ".weight_v", "F32", sh,
				f32_bytes(det_vec(static_cast<size_t>(d0) * chan * k, ++seed,
			                          0.05f))});
		} else {
			entries.push_back(SafetensorsEntry{
				prefix + ".weight", "F32", sh,
				f32_bytes(det_vec(static_cast<size_t>(d0) * chan * k, ++seed,
			                          0.05f))});
		}
		if (has_bias)
			add_vec(prefix + ".bias", d0, -0.02f, 0.02f);
	};
	auto add_conv_t = [&](const std::string &prefix, uint32_t d0, uint32_t chan_pg, uint32_t k,
	                      uint32_t bias_len) {
		std::vector<uint64_t> sh = mlx_layout ? std::vector<uint64_t>{d0, k, chan_pg}
		                                      : std::vector<uint64_t>{d0, chan_pg, k};
		entries.push_back(SafetensorsEntry{prefix + ".weight_g",
		                                   "F32",
		                                   {d0, 1, 1},
		                                   f32_bytes(det_pos_vec(d0, ++seed, 0.4f, 0.8f))});
		entries.push_back(SafetensorsEntry{
			prefix + ".weight_v", "F32", sh,
			f32_bytes(det_vec(static_cast<size_t>(d0) * chan_pg * k, ++seed, 0.05f))});
		add_vec(prefix + ".bias", bias_len, -0.02f, 0.02f);
	};
	auto add_bilstm = [&](const std::string &prefix, uint32_t in_d, uint32_t h_d) {
		const uint32_t g4 = 4u * h_d;
		if (!mlx_layout) {
			for (const char *suf : {"_l0", "_l0_reverse"}) {
				entries.push_back(SafetensorsEntry{
					prefix + ".weight_ih" + suf,
					"F32",
					{g4, in_d},
					f32_bytes(det_vec(static_cast<size_t>(g4) * in_d, ++seed,
				                          0.03f))});
				entries.push_back(SafetensorsEntry{
					prefix + ".weight_hh" + suf,
					"F32",
					{g4, h_d},
					f32_bytes(det_vec(static_cast<size_t>(g4) * h_d, ++seed,
				                          0.03f))});
				add_vec(prefix + ".bias_ih" + suf, g4, -0.02f, 0.02f);
				add_vec(prefix + ".bias_hh" + suf, g4, -0.02f, 0.02f);
			}
		} else {
			for (const char *suf : {"_forward", "_backward"}) {
				entries.push_back(SafetensorsEntry{
					prefix + ".Wx" + suf,
					"F32",
					{g4, in_d},
					f32_bytes(det_vec(static_cast<size_t>(g4) * in_d, ++seed,
				                          0.03f))});
				entries.push_back(SafetensorsEntry{
					prefix + ".Wh" + suf,
					"F32",
					{g4, h_d},
					f32_bytes(det_vec(static_cast<size_t>(g4) * h_d, ++seed,
				                          0.03f))});
				add_vec(prefix + ".bias" + suf, g4, -0.02f, 0.02f);
			}
		}
	};
	auto add_adain_blk = [&](const std::string &prefix, uint32_t d_in, uint32_t d_out,
	                         bool up) {
		add_linear(prefix + ".norm1.fc", 2u * d_in, style_dim);
		add_linear(prefix + ".norm2.fc", 2u * d_out, style_dim);
		add_conv(prefix + ".conv1", d_out, d_in, 3u, true, true);
		add_conv(prefix + ".conv2", d_out, d_out, 3u, true, true);
		if (d_in != d_out)
			add_conv(prefix + ".conv1x1", d_out, d_in, 1u, true, false);
		if (up)
			add_conv_t(prefix + ".pool", d_in, 1u, 3u, d_in);
	};
	auto add_resblock1 = [&](const std::string &prefix, uint32_t ch, uint32_t k) {
		for (uint32_t m = 0u; m < 3u; ++m) {
			const std::string ms = std::to_string(m);
			add_conv(prefix + ".convs1." + ms, ch, ch, k, true, true);
			add_conv(prefix + ".convs2." + ms, ch, ch, k, true, true);
			add_linear(prefix + ".adain1." + ms + ".fc", 2u * ch, style_dim);
			add_linear(prefix + ".adain2." + ms + ".fc", 2u * ch, style_dim);
			entries.push_back(
				SafetensorsEntry{prefix + ".alpha1." + ms,
			                         "F32",
			                         {1u, ch, 1u},
			                         f32_bytes(det_pos_vec(ch, ++seed, 0.5f, 1.5f))});
			entries.push_back(
				SafetensorsEntry{prefix + ".alpha2." + ms,
			                         "F32",
			                         {1u, ch, 1u},
			                         f32_bytes(det_pos_vec(ch, ++seed, 0.5f, 1.5f))});
		}
	};

	add_mat("bert.embeddings.word_embeddings", 178u, emb_sz);
	add_mat("bert.embeddings.position_embeddings", 512u, emb_sz);
	add_mat("bert.embeddings.token_type_embeddings", 2u, emb_sz);
	add_ln("bert.embeddings.LayerNorm", emb_sz, false);
	add_linear("bert.encoder.embedding_hidden_mapping_in", bert_h, emb_sz);
	const std::string ap = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
	add_linear(ap + "attention.query", bert_h, bert_h);
	add_linear(ap + "attention.key", bert_h, bert_h);
	add_linear(ap + "attention.value", bert_h, bert_h);
	add_linear(ap + "attention.dense", bert_h, bert_h);
	add_ln(ap + "attention.LayerNorm", bert_h, false);
	add_linear(ap + "ffn", bert_inter, bert_h);
	add_linear(ap + "ffn_output", bert_h, bert_inter);
	add_ln(ap + "full_layer_layer_norm", bert_h, false);
	add_linear("bert_encoder", hidden_dim, bert_h);

	add_mat("text_encoder.embedding", 178u, hidden_dim);
	for (uint32_t i = 0u; i < 2u; ++i) {
		const std::string cp = "text_encoder.cnn." + std::to_string(i) + ".";
		add_conv(cp + "0", hidden_dim, hidden_dim, 5u, true, true);
		add_ln(cp + "1", hidden_dim, true);
	}
	add_bilstm("text_encoder.lstm", hidden_dim, hidden_dim / 2u);

	for (uint32_t i = 0u; i < 3u; ++i) {
		add_bilstm("predictor.text_encoder.lstms." + std::to_string(i * 2u),
		           hidden_dim + style_dim, hidden_dim / 2u);
		add_linear("predictor.text_encoder.lstms." + std::to_string(i * 2u + 1u) + ".fc",
		           2u * hidden_dim, style_dim);
	}
	add_bilstm("predictor.lstm", hidden_dim + style_dim, hidden_dim / 2u);
	add_linear("predictor.duration_proj.linear_layer", 8u, hidden_dim);
	add_bilstm("predictor.shared", hidden_dim + style_dim, hidden_dim / 2u);

	add_adain_blk("predictor.F0.0", hidden_dim, hidden_dim, false);
	add_adain_blk("predictor.F0.1", hidden_dim, hidden_dim / 2u, true);
	add_adain_blk("predictor.F0.2", hidden_dim / 2u, hidden_dim / 2u, false);
	add_conv("predictor.F0_proj", 1u, hidden_dim / 2u, 1u, false, true);

	add_adain_blk("predictor.N.0", hidden_dim, hidden_dim, false);
	add_adain_blk("predictor.N.1", hidden_dim, hidden_dim / 2u, true);
	add_adain_blk("predictor.N.2", hidden_dim / 2u, hidden_dim / 2u, false);
	add_conv("predictor.N_proj", 1u, hidden_dim / 2u, 1u, false, true);

	add_conv("decoder.F0_conv", 1u, 1u, 3u, true, true);
	add_conv("decoder.N_conv", 1u, 1u, 3u, true, true);
	add_conv("decoder.asr_res.0", dim_in, hidden_dim, 1u, true, true);
	/* Decoder width is 2 * hidden_dim (upstream istftnet.Decoder), not max_conv_dim. */
	constexpr uint32_t dec_mid = 2u * hidden_dim;
	add_adain_blk("decoder.encode", hidden_dim + 2u, dec_mid, false);
	for (uint32_t b = 0u; b < 3u; ++b)
		add_adain_blk("decoder.decode." + std::to_string(b), dec_mid + dim_in + 2u, dec_mid,
		              false);
	add_adain_blk("decoder.decode.3", dec_mid + dim_in + 2u, up_init, true);

	add_linear("decoder.generator.m_source.l_linear", 1u, 9u);
	const uint32_t u_rates[2] = {4u, 2u};
	const uint32_t u_kerns[2] = {8u, 4u};
	const uint32_t rb_kerns[2] = {3u, 5u};
	const uint32_t har_ch = 10u; /* n_fft(8) + 2 */
	for (uint32_t i = 0u; i < 2u; ++i) {
		const uint32_t ch_in = up_init >> i;
		const uint32_t ch_out = ch_in >> 1u;
		add_conv_t("decoder.generator.ups." + std::to_string(i), ch_in, ch_out, u_kerns[i],
		           ch_out);
		const uint32_t nc_k = (i == 0u) ? (2u * u_rates[1]) : 1u;
		add_conv("decoder.generator.noise_convs." + std::to_string(i), ch_out, har_ch, nc_k,
		         false, true);
		add_resblock1("decoder.generator.noise_res." + std::to_string(i), ch_out,
		              (i == 0u) ? 7u : 11u);
		for (uint32_t j = 0u; j < 2u; ++j)
			add_resblock1("decoder.generator.resblocks." + std::to_string(i * 2u + j),
			              ch_out, rb_kerns[j]);
	}
	add_conv("decoder.generator.conv_post", har_ch, up_init >> 2u, 7u, true, true);

	write_safetensors_file(dir / "kokoro-v1_0.safetensors", entries);

	const std::vector<float> vp_heart = det_vec(16u * 2u * style_dim, 777u, 0.1f);
	const std::vector<float> vp_bella = det_vec(16u * 2u * style_dim, 888u, 0.1f);
	write_safetensors_file(
		dir / "voices/af_heart.safetensors",
		{SafetensorsEntry{"voice", "F32", {16u, 1u, 2u * style_dim}, f32_bytes(vp_heart)}});
	write_bytes_file(dir / "voices/af_bella.pt", make_uncompressed_pt_zip(vp_bella));
}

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

void test_tts_extra_model_fit(const fs::path &kokoro_pt_dir, const fs::path &kokoro_mlx4_dir,
                              const fs::path &orpheus_dir, const fs::path &snac_dir)
{
	std::printf("[test] model_fit Kokoro (~350 MiB single-device) & OrpheusTts (Llama + "
	            "SNAC)...\n");

	HardwareProfile hw;
	hw.host_ram_bytes = 64ull * kTestGiB;
	hw.metal_working_set_bytes = 32ull * kTestGiB;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull * kTestGiB;
	hw.hip_vram_free_bytes = 28ull * kTestGiB;

	/* Kokoro: PT F32 vs MLX 4-bit both size weights in FP32 and disallow multi-GPU */
	{
		ModelFootprint fp_pt, fp_m4;
		std::string err;
		REQUIRE(inspect_model_footprint(kokoro_pt_dir.string(), KvCacheType::F16,
		                                KvCacheType::F16, fp_pt, &err) == 0);
		REQUIRE(inspect_model_footprint(kokoro_mlx4_dir.string(), KvCacheType::F16,
		                                KvCacheType::F16, fp_m4, &err) == 0);
		CHECK(fp_pt.arch == ArchKind::Kokoro);
		CHECK(fp_m4.arch == ArchKind::Kokoro);
		CHECK(fp_pt.task == ModelTask::TextToSpeech);
		CHECK(fp_pt.kv_bytes_per_token == 0u);
		CHECK(fp_pt.runtime_overhead_bytes >= 16ull * kTestMiB);
		/* MLX 4-bit weights dequantize to FP32 like PT F32 (only BiLSTM bias_ih+bias_hh fusion differs). */
		const uint64_t diff_bytes =
			(fp_pt.total_weight_bytes > fp_m4.total_weight_bytes)
				? (fp_pt.total_weight_bytes - fp_m4.total_weight_bytes)
				: (fp_m4.total_weight_bytes - fp_pt.total_weight_bytes);
		CHECK(diff_bytes < 64u * 1024u);
		CHECK(fp_m4.total_weight_bytes > 100u * 1024u);

		for (FitExecMode m :
		     {FitExecMode::SingleCpu, FitExecMode::SingleMetal, FitExecMode::SingleHip}) {
			FitRequest r;
			r.mode_explicit = true;
			r.explicit_mode = m;
			const FitPlan pl = plan_model_fit(fp_pt, hw, r);
			CHECK(pl.fits);
			CHECK(pl.chosen_mode == m);
		}
		for (FitExecMode m :
		     {FitExecMode::LayerSplit, FitExecMode::ExpertSplit, FitExecMode::Speculative,
		      FitExecMode::PrefillDecode, FitExecMode::PrefillAccel}) {
			FitRequest r;
			r.mode_explicit = true;
			r.explicit_mode = m;
			const FitPlan pl = plan_model_fit(fp_pt, hw, r);
			CHECK(!pl.fits);
			CHECK(!pl.reason.empty());
		}

		/* Real-scale Kokoro-82M (~312 MiB FP32 weights + ~40 MiB overhead -> ~352 MiB) */
		ModelFootprint real_k = fp_pt;
		real_k.total_weight_bytes = 312ull * kTestMiB;
		real_k.runtime_overhead_bytes = 40ull * kTestMiB;
		FitRequest rm;
		rm.mode_explicit = true;
		rm.explicit_mode = FitExecMode::SingleMetal;
		const FitPlan rpl = plan_model_fit(real_k, hw, rm);
		CHECK(rpl.fits);
		CHECK(rpl.metal_bytes >= 340ull * kTestMiB && rpl.metal_bytes <= 380ull * kTestMiB);
	}

	/* OrpheusTts: Llama backbone + SNAC 24 kHz (~80 MiB fallback when unset, or measured) */
	{
		ModelFootprint fp_fallback;
		std::string err;
		REQUIRE(inspect_model_footprint(orpheus_dir.string(), KvCacheType::F16,
		                                KvCacheType::F16, fp_fallback, &err) == 0);
		CHECK(fp_fallback.arch == ArchKind::OrpheusTts);
		CHECK(fp_fallback.task == ModelTask::TextToSpeech);
		CHECK(fp_fallback.kv_bytes_per_token > 0u);
		CHECK(fp_fallback.total_weight_bytes >= 80ull * kTestMiB);

		std::unique_ptr<ModelStore> store;
		REQUIRE(open_model_store(orpheus_dir.string(), store, &err,
		                         ModelStoreOpenMode::Metadata) == 0);
		ModelConfig cfg{};
		REQUIRE(store->parse_model_config(cfg, &err) == 0);
		REQUIRE(tts_apply_arch_override(TtsArchOverride::Auto, cfg, orpheus_dir.string(),
		                                snac_dir.string(), &err) == 0);
		ModelFootprint fp_measured;
		REQUIRE(inspect_model_footprint_store(*store, cfg, KvCacheType::F16,
		                                      KvCacheType::F16, fp_measured) == 0);
		CHECK(fp_measured.total_weight_bytes < fp_fallback.total_weight_bytes);
		CHECK(fp_measured.total_weight_bytes > 0u);

		/* Single-device and dual-GPU backbone placements succeed */
		for (FitExecMode m :
		     {FitExecMode::SingleCpu, FitExecMode::SingleMetal, FitExecMode::SingleHip,
		      FitExecMode::LayerSplit, FitExecMode::PrefillDecode}) {
			FitRequest r;
			r.mode_explicit = true;
			r.explicit_mode = m;
			const FitPlan pl = plan_model_fit(fp_fallback, hw, r);
			CHECK(pl.fits);
			CHECK(pl.chosen_mode == m);
		}
	}
}

/* ---- 2. CLI parsing tests ---- */

void test_tts_extra_cli_parsing()
{
	std::printf("[test] CLI flag parsing (--snac-model, --tts-arch)...\n");

	SpeakCliOptions opts;
	std::string err;
	REQUIRE(parse_speak_cli_args({"hello", "--model", "/tmp/orph", "--snac-model", "/tmp/snac",
	                              "--tts-arch", "orpheus", "-o", "/tmp/out.wav"},
	                             opts, err) == 0);
	CHECK(opts.snac_model == "/tmp/snac");
	CHECK(opts.tts_arch == "orpheus");

	const auto argv = build_speak_infer_args(opts, "/tmp/orph", "/tmp/snac");
	bool saw_snac = false;
	bool saw_arch = false;
	for (size_t i = 0u; i + 1u < argv.size(); ++i) {
		if (argv[i] == "--snac-model" && argv[i + 1u] == "/tmp/snac")
			saw_snac = true;
		if (argv[i] == "--tts-arch" && argv[i + 1u] == "orpheus")
			saw_arch = true;
	}
	CHECK(saw_snac);
	CHECK(saw_arch);

	SpeakCliOptions eq_opts;
	REQUIRE(parse_speak_cli_args({"hi", "--model=/tmp/k", "--snac-model=/tmp/s",
	                              "--tts-arch=kokoro", "--stdout"},
	                             eq_opts, err) == 0);
	CHECK(eq_opts.snac_model == "/tmp/s");
	CHECK(eq_opts.tts_arch == "kokoro");

	SpeakCliOptions bad_opts;
	CHECK(parse_speak_cli_args({"hi", "--model", "/tmp/m", "--snac-model=", "--stdout"},
	                           bad_opts, err) != 0);
	CHECK(parse_speak_cli_args({"hi", "--model", "/tmp/m", "--tts-arch", "unknown", "--stdout"},
	                           bad_opts, err) != 0);

	/* Shared engine flag parser (cinder-infer & cinder-serve) */
	EngineOptions eo;
	EngineCliState st;
	const char *raw_args[] = {"prog", "--snac-model", "/tmp/snac_24khz", "--tts-arch",
	                          "orpheus"};
	for (int i = 1; i < 5; ++i) {
		CHECK(cli::try_parse_engine_flag(5, const_cast<char **>(raw_args), i, eo, st) == 1);
	}
	CHECK(eo.snac_model_path == "/tmp/snac_24khz");
	CHECK(eo.tts_arch == TtsArchOverride::Orpheus);

	const char *bad_raw[] = {"prog", "--tts-arch", "bogus"};
	int bi = 1;
	CHECK(cli::try_parse_engine_flag(3, const_cast<char **>(bad_raw), bi, eo, st) == -1);
}

/* ---- 3. Orpheus-3B CinderServer HTTP integration ---- */

void test_orpheus_server(const fs::path &orpheus_dir, const fs::path &snac_dir, ExecMode mode,
                         const char *label)
{
	std::printf("[test] CinderServer Orpheus-3B (%s)...\n", label);

	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "orpheus-3b-tiny";
	sopts.api_key = "orpheus-tok";
	sopts.engine.model_path = orpheus_dir.string();
	sopts.engine.snac_model_path = snac_dir.string();
	sopts.engine.tts_arch = TtsArchOverride::Orpheus;
	sopts.engine.mode = mode;
	sopts.engine.auto_mode = false;
	sopts.engine.context_len = 512u;
	sopts.engine.max_tts_chars = 512u;
	sopts.engine.max_tts_seconds = 30u;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	REQUIRE(port > 0u);

	/* GET /v1/models */
	{
		const auto r = http_request(port, "GET", "/v1/models", "", "", "orpheus-tok");
		CHECK(r.status == 200);
		JsonValue j;
		REQUIRE(json_parse(r.body, j) == 0);
		REQUIRE(j.find("data") && j["data"].is_array() &&
		        j["data"].as_array().size() == 1u);
		JsonValue &m = j["data"].as_array()[0];
		CHECK(m.find("architecture") && m["architecture"].as_string() == "orpheus_tts");
		CHECK(m.find("task") && m["task"].as_string() == "audio_speech");
		CHECK(m.find("tts") && m["tts"].as_bool());
		REQUIRE(m.find("voices") && m["voices"].is_array());
		CHECK(m["voices"].as_array().size() == 8u);
	}

	/* /v1/audio/voices: 401 without API key, 405 on unsupported method, 400 on POST (non-cloning) */
	{
		const auto r = http_request(port, "GET", "/v1/audio/voices", "", "", "");
		CHECK(r.status == 401);
		const auto r2 = http_request(port, "PUT", "/v1/audio/voices", "application/json",
		                             "{}", "orpheus-tok");
		CHECK(r2.status == 405);
		const auto r3 = http_request(port, "POST", "/v1/audio/voices", "application/json",
		                             "{}", "orpheus-tok");
		CHECK(r3.status == 400);
	}

	/* GET /v1/audio/voices */
	{
		const auto r = http_request(port, "GET", "/v1/audio/voices", "", "", "orpheus-tok");
		CHECK(r.status == 200);
		JsonValue j;
		REQUIRE(json_parse(r.body, j) == 0);
		CHECK(j.find("architecture") && j["architecture"].as_string() == "orpheus_tts");
		CHECK(j.find("mode") && j["mode"].as_string() == "orpheus");
		REQUIRE(j.find("voices") && j["voices"].is_array());
		CHECK(j["voices"].as_array().size() == 8u);
		bool saw_tara = false, saw_zoe = false;
		for (const JsonValue &v : j["voices"].as_array()) {
			if (v.is_string() && v.as_string() == "tara")
				saw_tara = true;
			if (v.is_string() && v.as_string() == "zoe")
				saw_zoe = true;
		}
		CHECK(saw_tara && saw_zoe);
		REQUIRE(j.find("data") && j["data"].is_array());
		CHECK(j["data"].as_array().size() == 8u);
	}

	/* POST /api/show advertises audio_speech, tts, voices */
	{
		const auto r = http_request(port, "POST", "/api/show", "application/json",
		                            R"({"model":"orpheus-3b-tiny"})", "orpheus-tok");
		CHECK(r.status == 200);
		JsonValue sh;
		REQUIRE(json_parse(r.body, sh) == 0);
		REQUIRE(sh.find("capabilities") && sh["capabilities"].is_array());
		bool has_as = false, has_tts = false, has_voices = false;
		for (const JsonValue &c : sh["capabilities"].as_array()) {
			if (c.is_string() && c.as_string() == "audio_speech")
				has_as = true;
			if (c.is_string() && c.as_string() == "tts")
				has_tts = true;
			if (c.is_string() && c.as_string() == "voices")
				has_voices = true;
		}
		CHECK(has_as && has_tts && has_voices);
	}

	/* POST /v1/audio/speech: WAV, PCM, FLAC, AAC */
	std::string expected_pcm;
	{
		const auto r_wav = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"orpheus-3b-tiny","input":"Hello Orpheus","voice":"alloy","response_format":"wav","seed":42})",
			"orpheus-tok");
		CHECK(r_wav.status == 200);
		CHECK(r_wav.headers.find("audio/wav") != std::string::npos);
		REQUIRE(r_wav.body.size() == 44u + 5u * 256u * 2u);
		CHECK(r_wav.body.compare(0u, 4u, "RIFF") == 0);
		CHECK(r_wav.body.compare(8u, 4u, "WAVE") == 0);
		expected_pcm = r_wav.body.substr(44u);

		DecodedAudio dec;
		AudioDecodeOptions dopt;
		dopt.target_sample_rate = 24000u;
		std::string derr;
		CHECK(audio_decode_bytes(reinterpret_cast<const uint8_t *>(r_wav.body.data()),
		                         r_wav.body.size(), "speech.wav", dopt, dec, &derr) == 0);
		CHECK(dec.pcm.size() == 5u * 256u);

		const auto r_pcm = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"orpheus-3b-tiny","input":"Hello Orpheus","voice":"zoe","response_format":"pcm","seed":42})",
			"orpheus-tok");
		CHECK(r_pcm.status == 200);
		CHECK(r_pcm.headers.find("audio/pcm") != std::string::npos);
		CHECK(r_pcm.body == expected_pcm);

		const auto r_flac = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"orpheus-3b-tiny","input":"Hello Orpheus","voice":"tara","response_format":"flac","seed":42})",
			"orpheus-tok");
		CHECK(r_flac.status == 200);
		CHECK(r_flac.headers.find("audio/flac") != std::string::npos);
		CHECK(r_flac.body.size() > 8u && r_flac.body.compare(0u, 4u, "fLaC") == 0);

		const auto r_aac = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"orpheus-3b-tiny","input":"Hello Orpheus","voice":"tara","response_format":"aac","seed":42})",
			"orpheus-tok");
		CHECK(r_aac.status == 200);
		CHECK(r_aac.headers.find("audio/aac") != std::string::npos);
		CHECK(!r_aac.body.empty());
	}

	/* Streaming WAV and PCM */
	{
		const auto r_spcm = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"orpheus-3b-tiny","input":"Hello Orpheus","voice":"tara","response_format":"pcm","stream":true,"seed":42})",
			"orpheus-tok");
		CHECK(r_spcm.status == 200);
		CHECK(r_spcm.chunked);
		CHECK(r_spcm.body == expected_pcm);

		const auto r_swav = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"orpheus-3b-tiny","input":"Hello Orpheus","voice":"tara","response_format":"wav","stream":true,"seed":42})",
			"orpheus-tok");
		CHECK(r_swav.status == 200);
		CHECK(r_swav.chunked);
		REQUIRE(r_swav.body.size() == 44u + expected_pcm.size());
		CHECK(read_u32_le(reinterpret_cast<const uint8_t *>(r_swav.body.data() + 40u)) ==
		      0xFFFFFFFFu);
		CHECK(r_swav.body.substr(44u) == expected_pcm);
	}

	/* Unknown voice -> 400 listing supported voices (batch and streaming) */
	{
		const auto bad = http_request(port, "POST", "/v1/audio/speech", "application/json",
		                              R"({"input":"Hi","voice":"no_such_orpheus_voice"})",
		                              "orpheus-tok");
		CHECK(bad.status == 400);
		CHECK(bad.body.find("tara") != std::string::npos);
		CHECK(bad.body.find("zoe") != std::string::npos);

		const auto bad_s = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"input":"Hi","voice":"no_such_orpheus_voice","response_format":"pcm","stream":true})",
			"orpheus-tok");
		CHECK(bad_s.status == 400);
		CHECK(bad_s.body.find("tara") != std::string::npos);
	}

	/* Cross-task guard + dormancy/wake */
	{
		CHECK(http_request(port, "POST", "/v1/chat/completions", "application/json",
		                   R"({"messages":[{"role":"user","content":"hi"}]})",
		                   "orpheus-tok")
		              .status == 400);
		CHECK(http_request(port, "POST", "/v1/memory/release", "", "", "orpheus-tok")
		              .status == 200);
		const auto wake = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"input":"Waking Orpheus","voice":"tara","response_format":"pcm","seed":42})",
			"orpheus-tok");
		CHECK(wake.status == 200);
		CHECK(wake.body == expected_pcm);
	}

	srv.stop();
}

/* ---- 4. Kokoro-82M CinderServer HTTP integration ---- */

void test_kokoro_server(const fs::path &kokoro_dir, ExecMode mode, const char *label)
{
	std::printf("[test] CinderServer Kokoro-82M (%s)...\n", label);

	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "kokoro-82m-tiny";
	sopts.api_key = "kokoro-tok";
	sopts.engine.model_path = kokoro_dir.string();
	sopts.engine.tts_arch = TtsArchOverride::Kokoro;
	sopts.engine.mode = mode;
	sopts.engine.auto_mode = false;
	sopts.engine.max_tts_chars = 512u;
	sopts.engine.max_tts_seconds = 30u;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	REQUIRE(port > 0u);

	/* GET /v1/models */
	{
		const auto r = http_request(port, "GET", "/v1/models", "", "", "kokoro-tok");
		CHECK(r.status == 200);
		JsonValue j;
		REQUIRE(json_parse(r.body, j) == 0);
		REQUIRE(j.find("data") && j["data"].is_array() &&
		        j["data"].as_array().size() == 1u);
		JsonValue &m = j["data"].as_array()[0];
		CHECK(m.find("architecture") && m["architecture"].as_string() == "kokoro");
		CHECK(m.find("task") && m["task"].as_string() == "audio_speech");
		CHECK(m.find("tts") && m["tts"].as_bool());
		REQUIRE(m.find("voices") && m["voices"].is_array());
		CHECK(m["voices"].as_array().size() == 2u);
	}

	/* GET /v1/audio/voices */
	{
		const auto r = http_request(port, "GET", "/v1/audio/voices", "", "", "kokoro-tok");
		CHECK(r.status == 200);
		JsonValue j;
		REQUIRE(json_parse(r.body, j) == 0);
		CHECK(j.find("architecture") && j["architecture"].as_string() == "kokoro");
		CHECK(j.find("mode") && j["mode"].as_string() == "kokoro");
		REQUIRE(j.find("voices") && j["voices"].is_array());
		bool saw_bella = false, saw_heart = false;
		for (const JsonValue &v : j["voices"].as_array()) {
			if (v.is_string() && v.as_string() == "af_bella")
				saw_bella = true;
			if (v.is_string() && v.as_string() == "af_heart")
				saw_heart = true;
		}
		CHECK(saw_bella && saw_heart);
	}

	/* POST /api/show */
	{
		const auto r = http_request(port, "POST", "/api/show", "application/json",
		                            R"({"model":"kokoro-82m-tiny"})", "kokoro-tok");
		CHECK(r.status == 200);
		JsonValue sh;
		REQUIRE(json_parse(r.body, sh) == 0);
		REQUIRE(sh.find("capabilities") && sh["capabilities"].is_array());
		bool has_as = false, has_tts = false, has_voices = false;
		for (const JsonValue &c : sh["capabilities"].as_array()) {
			if (c.is_string() && c.as_string() == "audio_speech")
				has_as = true;
			if (c.is_string() && c.as_string() == "tts")
				has_tts = true;
			if (c.is_string() && c.as_string() == "voices")
				has_voices = true;
		}
		CHECK(has_as && has_tts && has_voices);
	}

	/* POST /v1/audio/speech: WAV, PCM blend, FLAC, AAC, streaming WAV/PCM */
	std::string pcm_heart;
	{
		const auto r_wav = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"kokoro-82m-tiny","input":"Hello Kokoro world.","voice":"alloy","response_format":"wav","seed":42})",
			"kokoro-tok");
		CHECK(r_wav.status == 200);
		CHECK(r_wav.headers.find("audio/wav") != std::string::npos);
		REQUIRE(r_wav.body.size() > 44u);
		CHECK(r_wav.body.compare(0u, 4u, "RIFF") == 0);
		pcm_heart = r_wav.body.substr(44u);

		const auto r_blend = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"kokoro-82m-tiny","input":"Hello Kokoro world.","voice":"af_bella:0.6,af_heart:0.4","response_format":"pcm","seed":42})",
			"kokoro-tok");
		CHECK(r_blend.status == 200);
		CHECK(r_blend.headers.find("audio/pcm") != std::string::npos);
		CHECK(!r_blend.body.empty());

		const auto r_flac = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"kokoro-82m-tiny","input":"Hello Kokoro world.","voice":"af_heart","response_format":"flac","seed":42})",
			"kokoro-tok");
		CHECK(r_flac.status == 200);
		CHECK(r_flac.headers.find("audio/flac") != std::string::npos);
		CHECK(r_flac.body.size() > 8u && r_flac.body.compare(0u, 4u, "fLaC") == 0);

		const auto r_aac = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"kokoro-82m-tiny","input":"Hello Kokoro world.","voice":"af_heart","response_format":"aac","seed":42})",
			"kokoro-tok");
		CHECK(r_aac.status == 200);
		CHECK(r_aac.headers.find("audio/aac") != std::string::npos);
		CHECK(!r_aac.body.empty());

		const auto r_spcm = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"kokoro-82m-tiny","input":"Hello Kokoro world.","voice":"af_heart","response_format":"pcm","stream":true,"seed":42})",
			"kokoro-tok");
		CHECK(r_spcm.status == 200);
		CHECK(r_spcm.chunked);
		CHECK(r_spcm.body == pcm_heart);

		const auto r_swav = http_request(
			port, "POST", "/v1/audio/speech", "application/json",
			R"({"model":"kokoro-82m-tiny","input":"Hello Kokoro world.","voice":"af_heart","response_format":"wav","stream":true,"seed":42})",
			"kokoro-tok");
		CHECK(r_swav.status == 200);
		CHECK(r_swav.chunked);
		REQUIRE(r_swav.body.size() == 44u + pcm_heart.size());
		CHECK(read_u32_le(reinterpret_cast<const uint8_t *>(r_swav.body.data() + 40u)) ==
		      0xFFFFFFFFu);
		CHECK(r_swav.body.substr(44u) == pcm_heart);
	}

	/* Unknown voice -> 400 listing supported voices */
	{
		const auto bad = http_request(port, "POST", "/v1/audio/speech", "application/json",
		                              R"({"input":"Hi","voice":"no_such_kokoro_voice"})",
		                              "kokoro-tok");
		CHECK(bad.status == 400);
		CHECK(bad.body.find("af_bella") != std::string::npos);
		CHECK(bad.body.find("af_heart") != std::string::npos);
	}

	srv.stop();
}

void test_non_tts_voices_guard()
{
	std::printf("[test] GET /v1/audio/voices rejected (400) on non-TTS server...\n");
	TempDir td("non_tts");
	const fs::path mdir = td.path / "llama";

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "llama";
	cfg["vocab_size"] = 64;
	cfg["hidden_size"] = 32;
	cfg["intermediate_size"] = 64;
	cfg["num_hidden_layers"] = 1;
	cfg["num_attention_heads"] = 2;
	cfg["num_key_value_heads"] = 2;
	cfg["max_position_embeddings"] = 64;
	cfg["tie_word_embeddings"] = true;
	write_text_file(mdir / "config.json", json_stringify(cfg));

	JsonValue vocab = JsonValue::make_object();
	vocab["a"] = 0;
	vocab["b"] = 1;
	write_text_file(mdir / "vocab.json", json_stringify(vocab));
	write_text_file(mdir / "merges.txt", "#version: 0.2\na b\n");

	std::vector<SafetensorsEntry> ts;
	ts.push_back(SafetensorsEntry{"model.embed_tokens.weight",
	                              "BF16",
	                              {64u, 32u},
	                              bf16_bytes(std::vector<float>(64u * 32u, 0.01f))});
	ts.push_back(SafetensorsEntry{
		"model.norm.weight", "BF16", {32u}, bf16_bytes(std::vector<float>(32u, 1.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.input_layernorm.weight",
	                              "BF16",
	                              {32u},
	                              bf16_bytes(std::vector<float>(32u, 1.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.post_attention_layernorm.weight",
	                              "BF16",
	                              {32u},
	                              bf16_bytes(std::vector<float>(32u, 1.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.self_attn.q_proj.weight",
	                              "BF16",
	                              {32u, 32u},
	                              bf16_bytes(std::vector<float>(32u * 32u, 0.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.self_attn.k_proj.weight",
	                              "BF16",
	                              {32u, 32u},
	                              bf16_bytes(std::vector<float>(32u * 32u, 0.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.self_attn.v_proj.weight",
	                              "BF16",
	                              {32u, 32u},
	                              bf16_bytes(std::vector<float>(32u * 32u, 0.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.self_attn.o_proj.weight",
	                              "BF16",
	                              {32u, 32u},
	                              bf16_bytes(std::vector<float>(32u * 32u, 0.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.mlp.gate_proj.weight",
	                              "BF16",
	                              {64u, 32u},
	                              bf16_bytes(std::vector<float>(64u * 32u, 0.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.mlp.up_proj.weight",
	                              "BF16",
	                              {64u, 32u},
	                              bf16_bytes(std::vector<float>(64u * 32u, 0.0f))});
	ts.push_back(SafetensorsEntry{"model.layers.0.mlp.down_proj.weight",
	                              "BF16",
	                              {32u, 64u},
	                              bf16_bytes(std::vector<float>(32u * 64u, 0.0f))});
	write_safetensors_file(mdir / "model.safetensors", ts);

	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.engine.model_path = mdir.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.auto_mode = false;
	sopts.engine.context_len = 64u;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	CHECK(http_request(port, "GET", "/v1/audio/voices", "", "").status == 400);
	srv.stop();
}

} /* namespace */

int main()
{
	TempDir td("ckpts");
	const fs::path kokoro_pt = td.path / "kokoro_pt";
	const fs::path kokoro_m4 = td.path / "kokoro_mlx4";
	const fs::path orpheus_dir = td.path / "orpheus";
	const fs::path snac_dir = td.path / "snac";

	write_kokoro_checkpoint(kokoro_pt, false, 0u);
	write_kokoro_checkpoint(kokoro_m4, true, 4u);
	write_tiny_orpheus_checkpoint(orpheus_dir, true);
	write_snac_checkpoint(snac_dir);

	test_tts_extra_model_fit(kokoro_pt, kokoro_m4, orpheus_dir, snac_dir);
	test_tts_extra_cli_parsing();
	test_orpheus_server(orpheus_dir, snac_dir, ExecMode::SingleCpu, "cpu");
	test_kokoro_server(kokoro_m4, ExecMode::SingleCpu, "cpu");
	test_non_tts_voices_guard();

#if !CINDER_TEST_HAS_ASAN
	test_orpheus_server(orpheus_dir, snac_dir, ExecMode::SingleMetal, "metal");
	test_kokoro_server(kokoro_m4, ExecMode::SingleMetal, "metal");
#endif

	if (g_fails == 0) {
		std::printf("PASS test_engine_tts_extra_server (all checks passed)\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL test_engine_tts_extra_server (%d failures)\n", g_fails);
	return 1;
}
