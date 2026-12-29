/*
 * Cinder: tests/test_engine_tts_extra_cpu.cpp
 *
 * Offline CPU + ASan/UBSan test suite for WS-5D.3 PR 1:
 *   - Polymorphic TtsEngine interface across Qwen3TtsEngine, OrpheusTtsEngine, KokoroTtsEngine
 *   - ArchKind::{Kokoro, OrpheusTts} config & sidecar detection (HF JSON + GGUF)
 *   - Orpheus prompt builder, 7-token SNAC frame unpacker (incl. code 0), stop tokens,
 *     CpuSnacDecoderBackend (MLX + PT layouts), sliding-window streaming, WSOLA speed, cancel
 *   - Kokoro zero-Python G2P (normalizer, [[...]] IPA passthrough, lexicon + LTS fallback,
 *     optional libespeak-ng dlopen probe, <=510 chunking), voicepack (.safetensors + .pt +
 *     blend + row clamp), CpuKokoroBackend (PT F32 + MLX 8-bit/4-bit without config
 *     quantization block), and KokoroTtsEngine end-to-end
 */
#include "formats/gguf.h"
#include "formats/gguf_writer.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "modalities/tts/kokoro/kokoro_backend.h"
#include "core/kokoro_config.h"
#include "modalities/tts/kokoro/kokoro_g2p.h"
#include "modalities/tts/kokoro/kokoro_tts_model.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "core/orpheus_config.h"
#include "modalities/tts/orpheus/orpheus_tts_model.h"
#include "modalities/tts/qwen3/qwen3_tts_model.h"
#include "formats/safetensors_hf.h"
#include "modalities/tts/snac/snac_decoder_backend.h"
#include "text/tokenizer.h"
#include "modalities/tts/tts_engine.h"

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
		std::string tmpl = std::string("/tmp/cinder_tts_extra_") + tag + "_XXXXXX";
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
	std::filesystem::create_directories(p.parent_path());
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_bytes_file(const std::filesystem::path &p, const std::vector<uint8_t> &bytes)
{
	std::filesystem::create_directories(p.parent_path());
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

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(float));
	if (!v.empty())
		std::memcpy(out.data(), v.data(), out.size());
	return out;
}

void write_safetensors_file(const std::filesystem::path &p,
                            const std::vector<SafetensorsEntry> &entries)
{
	std::filesystem::create_directories(p.parent_path());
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
		if (!e.bytes.empty())
			f.write(reinterpret_cast<const char *>(e.bytes.data()),
			        static_cast<std::streamsize>(e.bytes.size()));
	}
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

/* Write a minimal uncompressed ZIP `.pt` voicepack containing `archive/data/0`. */
std::vector<uint8_t> make_uncompressed_pt_zip(const std::vector<float> &vals)
{
	const std::string entry_name = "archive/data/0";
	const uint32_t data_sz = static_cast<uint32_t>(vals.size() * sizeof(float));
	const uint16_t name_len = static_cast<uint16_t>(entry_name.size());
	std::vector<uint8_t> out(30u + name_len + data_sz, 0u);
	/* PK\x03\x04 local file header */
	out[0] = 0x50u;
	out[1] = 0x4bu;
	out[2] = 0x03u;
	out[3] = 0x04u;
	out[4] = 20u; /* version needed */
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

void write_orpheus_tokenizer_files(const std::filesystem::path &dir, bool include_custom_markers)
{
	JsonValue vocab = JsonValue::make_object();
	int32_t id = 0;
	for (int ch = '!'; ch <= '~'; ++ch) {
		std::string s(1u, static_cast<char>(ch));
		vocab[s] = static_cast<int64_t>(id++);
	}
	vocab["\xc4\xa0"] = static_cast<int64_t>(id++); /* ' ' -> Ġ */
	vocab["\xc4\x8a"] = static_cast<int64_t>(id++); /* '\n' -> Ċ */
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
	v["\xe2\x80\x94"] = 7; /* — */
	v["\xe2\x80\xa6"] = 8; /* … */
	v["\xcb\x88"] = 156;   /* ˈ */
	v["\xcb\x8c"] = 157;   /* ˌ */
	int32_t id = 20;
	for (char c = 'a'; c <= 'z'; ++c) {
		std::string s(1u, c);
		v[s] = static_cast<int64_t>(id++);
	}
	/* Common IPA symbols used by lexicon & LTS */
	const char *ipa_syms[] = {
		"\xc9\x91", /* ɑ */
		"\xc3\xa6", /* æ */
		"\xc9\x99", /* ə */
		"\xc9\x9a", /* ɚ */
		"\xc9\x9b", /* ɛ */
		"\xc9\x9c", /* ɜ */
		"\xc9\xaa", /* ɪ */
		"\xc9\x94", /* ɔ */
		"\xca\x8a", /* ʊ */
		"\xca\x8c", /* ʌ */
		"\xc9\xb9", /* ɹ */
		"\xca\x83", /* ʃ */
		"\xca\x92", /* ʒ */
		"\xce\xb8", /* θ */
		"\xc3\xb0", /* ð */
		"\xc5\x8b", /* ŋ */
		"\xc9\xa1", /* ɡ */
		"\xca\xa7", /* ʧ */
		"\xca\xa4", /* ʤ */
	};
	for (const char *sym : ipa_syms)
		v[sym] = static_cast<int64_t>(id++);
	return v;
}

JsonValue make_kokoro_config_json(uint32_t emb_sz, uint32_t bert_h, uint32_t bert_heads,
                                  uint32_t bert_inter, uint32_t hidden_dim, uint32_t style_dim,
                                  uint32_t max_conv_dim, uint32_t dim_in, uint32_t up_init)
{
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
	return cfg;
}

void build_synthetic_snac_checkpoint(const std::filesystem::path &dir, bool mlx_layout)
{
	JsonValue cfg = JsonValue::make_object();
	cfg["sampling_rate"] = 24000;
	cfg["encoder_dim"] = 2; /* latent_dim = 2 * 16 = 32 */
	cfg["decoder_dim"] = 32;
	cfg["codebook_size"] = 16;
	cfg["codebook_dim"] = 4;
	JsonValue dr = JsonValue::make_array();
	dr.push_back(4);
	dr.push_back(4);
	dr.push_back(2);
	dr.push_back(2); /* decoder_hop = 64; samples_per_frame = 64 * 4 = 256 */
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

	auto add_wn_conv = [&](const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t d0,
	                       uint32_t chan, uint32_t k, bool has_bias) {
		const std::string &pfx = mlx_layout ? pfx_mlx : pfx_pt;
		const std::vector<float> g = det_pos_vec(d0, ++seed, 0.4f, 0.8f);
		/* Stored in canonical [d0, chan, k], then transposed to [d0, k, chan] if MLX */
		const std::vector<float> v_canon =
			det_vec(static_cast<size_t>(d0) * chan * k, ++seed, 0.1f);
		std::vector<float> v_out = v_canon;
		std::vector<uint64_t> v_shape;
		if (mlx_layout) {
			v_shape = {d0, k, chan};
			for (uint32_t o = 0u; o < d0; ++o) {
				for (uint32_t kk = 0u; kk < k; ++kk) {
					for (uint32_t c = 0u; c < chan; ++c) {
						v_out[static_cast<size_t>(o) * k * chan +
						      kk * chan + c] =
							v_canon[static_cast<size_t>(o) * chan * k +
						                c * k + kk];
					}
				}
			}
		} else {
			v_shape = {d0, chan, k};
		}
		entries.push_back(
			SafetensorsEntry{mlx_layout ? (pfx + ".weight_g")
		                                    : (pfx + ".parametrizations.weight.original0"),
		                         "F32",
		                         {d0, 1, 1},
		                         f32_bytes(g)});
		entries.push_back(
			SafetensorsEntry{mlx_layout ? (pfx + ".weight_v")
		                                    : (pfx + ".parametrizations.weight.original1"),
		                         "F32", v_shape, f32_bytes(v_out)});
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
		add_wn_conv(qp + ".out_proj", qp + ".out_proj", L, 4u, 1u, true);
	}

	add_wn_conv("decoder.model.layers.0", "decoder.model.0", L, 1u, 7u, true);
	add_wn_conv("decoder.model.layers.1", "decoder.model.1", D, L, 1u, true);

	const uint32_t rates[4] = {4u, 4u, 2u, 2u};
	const uint32_t dils[3] = {1u, 3u, 9u};
	for (uint32_t b = 0u; b < 4u; ++b) {
		const uint32_t idx = 2u + b;
		const uint32_t c_in = D >> b;
		const uint32_t c_out = c_in >> 1u;
		const std::string bm =
			"decoder.model.layers." + std::to_string(idx) + ".block.layers.";
		const std::string bp = "decoder.model." + std::to_string(idx) + ".block.";

		entries.push_back(
			SafetensorsEntry{mlx_layout ? (bm + "0.alpha") : (bp + "0.alpha"),
		                         "F32",
		                         {1u, c_in, 1u},
		                         f32_bytes(det_pos_vec(c_in, ++seed, 0.5f, 1.5f))});

		/* ConvTranspose1d: [c_in, c_out, 2*stride] -> if MLX [c_in, 2*stride, c_out] */
		const std::string ct_pfx = mlx_layout ? (bm + "1") : (bp + "1");
		const uint32_t k_t = 2u * rates[b];
		const std::vector<float> ct_g = det_pos_vec(c_in, ++seed, 0.4f, 0.8f);
		const std::vector<float> ct_v =
			det_vec(static_cast<size_t>(c_in) * c_out * k_t, ++seed, 0.1f);
		std::vector<float> ct_v_out = ct_v;
		if (mlx_layout) {
			for (uint32_t o = 0u; o < c_in; ++o) {
				for (uint32_t kk = 0u; kk < k_t; ++kk) {
					for (uint32_t c = 0u; c < c_out; ++c) {
						ct_v_out[static_cast<size_t>(o) * k_t * c_out +
						         kk * c_out + c] =
							ct_v[static_cast<size_t>(o) * c_out * k_t +
						             c * k_t + kk];
					}
				}
			}
		}
		entries.push_back(SafetensorsEntry{
			mlx_layout ? (ct_pfx + ".weight_g")
				   : (ct_pfx + ".parametrizations.weight.original0"),
			"F32",
			{c_in, 1, 1},
			f32_bytes(ct_g)});
		entries.push_back(SafetensorsEntry{
			mlx_layout ? (ct_pfx + ".weight_v")
				   : (ct_pfx + ".parametrizations.weight.original1"),
			"F32",
			mlx_layout ? std::vector<uint64_t>{c_in, k_t, c_out}
				   : std::vector<uint64_t>{c_in, c_out, k_t},
			f32_bytes(ct_v_out)});
		entries.push_back(SafetensorsEntry{ct_pfx + ".bias",
		                                   "F32",
		                                   {c_out},
		                                   f32_bytes(det_vec(c_out, ++seed, 0.02f))});

		add_wn_conv(bm + "2.linear", bp + "2.linear", c_out, c_out, 1u, false);

		for (uint32_t r = 0u; r < 3u; ++r) {
			const uint32_t r_idx = 3u + r;
			const std::string rm = bm + std::to_string(r_idx) + ".block.layers.";
			const std::string rp = bp + std::to_string(r_idx) + ".block.";
			entries.push_back(SafetensorsEntry{
				mlx_layout ? (rm + "0.alpha") : (rp + "0.alpha"),
				"F32",
				{1u, c_out, 1u},
				f32_bytes(det_pos_vec(c_out, ++seed, 0.5f, 1.5f))});
			add_wn_conv(rm + "1", rp + "1", c_out, 1u, 7u, true);
			entries.push_back(SafetensorsEntry{
				mlx_layout ? (rm + "2.alpha") : (rp + "2.alpha"),
				"F32",
				{1u, c_out, 1u},
				f32_bytes(det_pos_vec(c_out, ++seed, 0.5f, 1.5f))});
			add_wn_conv(rm + "3", rp + "3", c_out, c_out, 1u, true);
			(void)dils[r];
		}
	}

	const uint32_t c_final = D >> 4u;
	entries.push_back(SafetensorsEntry{mlx_layout ? "decoder.model.layers.6.alpha"
	                                              : "decoder.model.6.alpha",
	                                   "F32",
	                                   {1u, c_final, 1u},
	                                   f32_bytes(det_pos_vec(c_final, ++seed, 0.5f, 1.5f))});
	add_wn_conv("decoder.model.layers.7", "decoder.model.7", 1u, c_final, 7u, true);

	write_safetensors_file(dir / "model.safetensors", entries);
}

/* Build a synthetic Kokoro checkpoint in PT F32 or MLX 8-bit/4-bit affine layout (no config quantization block). */
void build_synthetic_kokoro_checkpoint(const std::filesystem::path &dir, bool mlx_layout,
                                       uint32_t mlx_bits)
{
	/* Multiple-of-64 dimensions so MLX Affine group_size=64 tests cleanly! */
	constexpr uint32_t emb_sz = 64u;
	constexpr uint32_t bert_h = 64u;
	constexpr uint32_t bert_heads = 4u;
	constexpr uint32_t bert_inter = 128u;
	constexpr uint32_t hidden_dim = 64u;
	constexpr uint32_t style_dim = 64u;
	constexpr uint32_t max_conv_dim = 32u; /* != 2 * hidden_dim, like Kokoro-82M */
	constexpr uint32_t dim_in = 16u;
	constexpr uint32_t up_init = 32u;

	JsonValue cfg = make_kokoro_config_json(emb_sz, bert_h, bert_heads, bert_inter, hidden_dim,
	                                        style_dim, max_conv_dim, dim_in, up_init);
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

	/* ALBERT */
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

	/* TextEncoder */
	add_mat("text_encoder.embedding", 178u, hidden_dim);
	for (uint32_t i = 0u; i < 2u; ++i) {
		const std::string cp = "text_encoder.cnn." + std::to_string(i) + ".";
		add_conv(cp + "0", hidden_dim, hidden_dim, 5u, true, true);
		add_ln(cp + "1", hidden_dim, true);
	}
	add_bilstm("text_encoder.lstm", hidden_dim, hidden_dim / 2u);

	/* ProsodyPredictor */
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

	/* Decoder & Generator */
	add_conv("decoder.F0_conv", 1u, 1u, 3u, true, true);
	add_conv("decoder.N_conv", 1u, 1u, 3u, true, true);
	add_conv("decoder.asr_res.0", dim_in, hidden_dim, 1u, true, true);
	/* Upstream istftnet.Decoder: width is 2 * hidden_dim, independent of max_conv_dim. */
	const uint32_t dec_mid = 2u * hidden_dim;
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

	/* Write voices: af_heart.safetensors and af_bella.pt */
	std::vector<float> vp_heart = det_vec(16u * 2u * style_dim, ++seed, 0.25f);
	write_safetensors_file(
		dir / "voices/af_heart.safetensors",
		{SafetensorsEntry{"voice", "F32", {16u, 1u, 2u * style_dim}, f32_bytes(vp_heart)}});
	std::vector<float> vp_bella = det_vec(12u * 2u * style_dim, ++seed, 0.25f);
	write_bytes_file(dir / "voices/af_bella.pt", make_uncompressed_pt_zip(vp_bella));
}

/* ---- Test Sections ---- */

void test_config_detection()
{
	std::printf("[test] config_detection (Kokoro + Orpheus HF & GGUF)\n");
	TempDir tmp("cfg");

	/* 1. Kokoro config.json with zero model_type/architectures */
	{
		JsonValue kcfg = make_kokoro_config_json(128u, 768u, 12u, 2048u, 512u, 128u, 512u,
		                                         64u, 512u);
		ModelConfig mc{};
		std::string err;
		CHECK(hf_parse_model_config_json(kcfg, mc, &err) == 0);
		CHECK(mc.arch == ArchKind::Kokoro);
		CHECK(mc.is_tts());
		CHECK(mc.is_kokoro());
		CHECK(!mc.is_orpheus_tts());
		CHECK(mc.encoder.task == ModelTask::TextToSpeech);
		CHECK(mc.kokoro.n_token == 178u);
		CHECK(mc.kokoro.hidden_dim == 512u);
		CHECK(mc.kokoro.style_dim == 128u);
		CHECK(mc.kokoro.plbert.hidden_size == 768u);
		CHECK(mc.kokoro.istftnet.upsample_initial_channel == 512u);
		CHECK(mc.kokoro.vocab.at(";") == 1);

		/* Missing vocab -> rejected */
		JsonValue bad = kcfg;
		bad["vocab"] = JsonValue::make_object();
		CHECK(hf_parse_model_config_json(bad, mc, &err) != 0);
	}

	/* 2. Orpheus HF sidecar detection vs plain Llama */
	{
		const auto orph_dir = tmp.path / "orpheus_hf";
		const auto llama_dir = tmp.path / "plain_llama";
		JsonValue lcfg = JsonValue::make_object();
		lcfg["model_type"] = "llama";
		lcfg["vocab_size"] = 156940;
		lcfg["hidden_size"] = 3072;
		lcfg["intermediate_size"] = 8192;
		lcfg["num_hidden_layers"] = 28;
		lcfg["num_attention_heads"] = 24;
		lcfg["num_key_value_heads"] = 8;
		lcfg["max_position_embeddings"] = 131072;
		lcfg["rope_theta"] = 500000.0;
		lcfg["tie_word_embeddings"] = true;

		write_text_file(orph_dir / "config.json", json_stringify(lcfg));
		write_orpheus_tokenizer_files(orph_dir, true);
		write_safetensors_file(
			orph_dir / "model.safetensors",
			{SafetensorsEntry{"model.norm.weight",
		                          "F32",
		                          {3072u},
		                          f32_bytes(std::vector<float>(3072u, 1.0f))}});

		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(orph_dir.string(), store, &err) == 0);
		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0);
		CHECK(mc.arch == ArchKind::OrpheusTts);
		CHECK(mc.is_tts());
		CHECK(mc.is_orpheus_tts());
		CHECK(!mc.rope_neox);
		CHECK(mc.orpheus.has_custom_token_markers);

		/* Plain Llama with same vocab_size but NO <custom_token_1/10> stays ArchKind::Llama */
		write_text_file(llama_dir / "config.json", json_stringify(lcfg));
		write_orpheus_tokenizer_files(llama_dir, false);
		write_safetensors_file(
			llama_dir / "model.safetensors",
			{SafetensorsEntry{"model.norm.weight",
		                          "F32",
		                          {3072u},
		                          f32_bytes(std::vector<float>(3072u, 1.0f))}});
		std::unique_ptr<ModelStore> lstore;
		CHECK(open_model_store(llama_dir.string(), lstore, &err) == 0);
		ModelConfig lmc{};
		CHECK(lstore->parse_model_config(lmc, &err) == 0);
		CHECK(lmc.arch == ArchKind::Llama);
		CHECK(!lmc.is_tts());
	}

	/* 3. Orpheus GGUF detection */
	{
		const std::string gguf_path = (tmp.path / "orpheus.gguf").string();
		GgufWriter w;
		w.set_string("general.architecture", "llama");
		w.set_u32("llama.block_count", 1u);
		w.set_u32("llama.context_length", 131072u);
		w.set_u32("llama.embedding_length", 64u);
		w.set_u32("llama.feed_forward_length", 128u);
		w.set_u32("llama.attention.head_count", 4u);
		w.set_u32("llama.attention.head_count_kv", 2u);
		w.set_u32("llama.rope.dimension_count", 16u);

		GgufMetaEntry toks;
		toks.type = GgufValType::Array;
		toks.elem_type = GgufValType::String;
		toks.str_arr.assign(156940u, "x");
		toks.str_arr[kOrpheusStartOfSpeechId] = "<custom_token_1>";
		toks.str_arr[kOrpheusFirstAudioMarkerId] = "<custom_token_10>";
		w.set_meta("tokenizer.ggml.tokens", toks);

		CHECK(w.add_tensor("output_norm.weight", {64u}, GgmlType::F32, 64u * 4u) == 0);
		std::string err;
		CHECK(w.begin_file(gguf_path, 32u, &err) == 0);
		std::vector<float> ones(64u, 1.0f);
		CHECK(w.write_tensor_bytes(ones.data(), ones.size() * 4u, &err) == 0);
		CHECK(w.finish_tensor(&err) == 0);
		CHECK(w.finish(&err) == 0);

		GgufFile gf;
		CHECK(gf.open(gguf_path, &err) == 0);
		ModelConfig gmc{};
		CHECK(gf.parse_model_config(gmc, &err) == 0);
		CHECK(gmc.arch == ArchKind::OrpheusTts);
		CHECK(gmc.is_tts());
		CHECK(gmc.is_orpheus_tts());
		CHECK(!gmc.rope_neox);
	}
}

void test_orpheus_snac_cpu()
{
	std::printf("[test] orpheus prompt/unpack + CpuSnacDecoderBackend + OrpheusTtsEngine\n");
	TempDir tmp("orpheus");

	/* 1. Unpacker & stop tokens */
	CHECK(orpheus_is_stop_token(kOrpheusEndOfSpeechId));
	CHECK(orpheus_is_stop_token(kOrpheusEosTokenId));
	CHECK(orpheus_is_stop_token(kOrpheusEotTokenId));
	CHECK(!orpheus_is_stop_token(kOrpheusAudioTokenBase));

	int32_t raw_toks[7]{};
	int32_t codes[7]{};
	for (int s = 0; s < 7; ++s)
		raw_toks[s] = kOrpheusAudioTokenBase + s * 4096 + (s == 0 ? 0 : s * 13);
	CHECK(orpheus_unpack_frame(raw_toks, codes));
	CHECK(codes[0] == 0);
	CHECK(codes[6] == 78);

	raw_toks[3] = kOrpheusAudioTokenBase + 3 * 4096 + 4096; /* code 4096 out of range */
	CHECK(!orpheus_unpack_frame(raw_toks, codes));

	/* 2. MLX vs PyTorch SNAC 24 kHz layout parity */
	const auto snac_mlx = tmp.path / "snac_mlx";
	const auto snac_pt = tmp.path / "snac_pt";
	build_synthetic_snac_checkpoint(snac_mlx, true);
	build_synthetic_snac_checkpoint(snac_pt, false);

	auto dec_mlx = create_cpu_snac_decoder_backend();
	auto dec_pt = create_cpu_snac_decoder_backend();
	std::string err;
	CHECK(dec_mlx->init(snac_mlx.string(), &err) == 0);
	CHECK(dec_pt->init(snac_pt.string(), &err) == 0);
	CHECK(dec_mlx->is_ready());
	CHECK(dec_mlx->output_sample_rate() == 24000u);
	CHECK(dec_mlx->samples_per_frame() == 256u);

	const int32_t test_frames[3 * 7] = {
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 14, 13, 12, 11, 10, 9,
	};
	std::vector<float> pcm_mlx, pcm_pt;
	CHECK(dec_mlx->decode_frames(test_frames, 3u, pcm_mlx, true, 0u, &err) == 0);
	CHECK(dec_pt->decode_frames(test_frames, 3u, pcm_pt, true, 0u, &err) == 0);
	CHECK(pcm_mlx.size() == 3u * 256u);
	CHECK(pcm_pt.size() == pcm_mlx.size());
	double max_diff = 0.0;
	for (size_t i = 0u; i < pcm_mlx.size(); ++i) {
		CHECK(std::isfinite(pcm_mlx[i]) && pcm_mlx[i] >= -1.0f && pcm_mlx[i] <= 1.0f);
		max_diff = std::max<double>(max_diff, std::fabs(pcm_mlx[i] - pcm_pt[i]));
	}
	CHECK(max_diff < 1e-5);

	/* Invalid code rejected */
	const int32_t bad_frame[7] = {0, 1, 2, 99, 4, 5, 6};
	std::vector<float> bad_pcm;
	CHECK(dec_mlx->decode_frames(bad_frame, 1u, bad_pcm, true, 0u, &err) != 0);

	/* 3. SNAC discovery order */
	const auto orph_dir = tmp.path / "orpheus_model";
	std::filesystem::create_directories(orph_dir);
	std::string found_snac;
	CHECK(snac_resolve_model_path("", orph_dir.string(), found_snac, &err) != 0 ||
	      !found_snac.empty());
	build_synthetic_snac_checkpoint(orph_dir / "snac_24khz", true);
	CHECK(snac_resolve_model_path("", orph_dir.string(), found_snac, &err) == 0);
	CHECK(found_snac == (orph_dir / "snac_24khz").string());

	/* 4. OrpheusTtsEngine polymorphic + streaming + WSOLA + cancel */
	write_orpheus_tokenizer_files(orph_dir, true);
	Tokenizer tok;
	CHECK(tok.load_from_hf_json(orph_dir.string(), &err) == 0);

	OrpheusTtsConfig ocfg;
	std::vector<int32_t> stream_tokens;
	for (int f = 0; f < 5; ++f) {
		for (int s = 0; s < 7; ++s)
			stream_tokens.push_back(kOrpheusAudioTokenBase + s * 4096 + ((f + s) % 16));
	}
	stream_tokens.push_back(kOrpheusEndOfSpeechId);

	OrpheusGenParams captured_gp;
	auto stream_fn = [&](const OrpheusGenParams &gp, const std::function<void(int32_t)> &on_tok,
	                     bool &out_cancelled, std::string *) -> int {
		captured_gp = gp;
		for (int32_t t : stream_tokens) {
			if (gp.cancel_flag && gp.cancel_flag->load(std::memory_order_relaxed)) {
				out_cancelled = true;
				break;
			}
			on_tok(t);
		}
		return 0;
	};

	auto engine = std::make_unique<OrpheusTtsEngine>();
	CHECK(engine->init_with_token_stream(tok, ocfg, std::move(dec_mlx), stream_fn, "cpu",
	                                     &err) == 0);
	std::unique_ptr<TtsEngine> poly = std::move(engine);
	CHECK(std::string(poly->arch_name()) == "orpheus_tts");
	CHECK(std::string(poly->mode_name()) == "orpheus");
	CHECK(std::string(poly->backend_name()) == "cpu");
	CHECK(poly->output_sample_rate() == 24000u);
	CHECK(!poly->supports_voice_cloning());
	CHECK(poly->register_voice_profile("x", nullptr, 0, "", false, &err) == -ENOTSUP);

	std::vector<float> streamed;
	size_t chunk_calls = 0u;
	TtsRequest req;
	req.input = "hello";
	req.voice = "alloy"; /* alias -> tara */
	req.has_seed = true;
	req.seed = 42u;
	req.on_pcm_chunk = [&](const float *pcm, size_t n) {
		++chunk_calls;
		streamed.insert(streamed.end(), pcm, pcm + n);
		return true;
	};
	TtsResult res;
	CHECK(poly->synthesize(req, res, &err) == 0);
	CHECK(!res.cancelled);
	CHECK(res.resolved_voice == "tara");
	CHECK(res.n_codec_frames == 5u);
	CHECK(res.pcm_24k.size() == 5u * 256u);
	CHECK(streamed == res.pcm_24k);
	CHECK(chunk_calls >= 3u);

	/* Verify prompt framing: [128259, 128000, ...body..., 128009, 128260, 128261, 128257] */
	CHECK(captured_gp.prompt_ids.size() >= 7u);
	CHECK(captured_gp.prompt_ids[0] == kOrpheusStartOfHumanId);
	CHECK(captured_gp.prompt_ids[1] == kOrpheusBosTokenId);
	CHECK(captured_gp.prompt_ids[captured_gp.prompt_ids.size() - 4u] == kOrpheusEotTokenId);
	CHECK(captured_gp.prompt_ids[captured_gp.prompt_ids.size() - 3u] == kOrpheusEndOfHumanId);
	CHECK(captured_gp.prompt_ids[captured_gp.prompt_ids.size() - 2u] == kOrpheusStartOfAiId);
	CHECK(captured_gp.prompt_ids[captured_gp.prompt_ids.size() - 1u] ==
	      kOrpheusStartOfSpeechId);

	/* Speed scaling 1.5x produces shorter output */
	TtsRequest fast_req;
	fast_req.input = "hello";
	fast_req.voice = "tara";
	fast_req.speed = 1.5f;
	fast_req.has_seed = true;
	TtsResult fast_res;
	CHECK(poly->synthesize(fast_req, fast_res, &err) == 0);
	CHECK(fast_res.pcm_24k.size() < res.pcm_24k.size());

	/* Unknown voice & cancellation */
	TtsRequest bad_v;
	bad_v.input = "hello";
	bad_v.voice = "nonexistent_voice";
	CHECK(poly->synthesize(bad_v, res, &err) == -EINVAL);

	TtsRequest can_req;
	can_req.input = "hello";
	can_req.on_pcm_chunk = [](const float *, size_t) { return false; };
	TtsResult can_res;
	CHECK(poly->synthesize(can_req, can_res, &err) == 0);
	CHECK(can_res.cancelled);
}

void test_kokoro_g2p_and_cpu()
{
	std::printf("[test] KokoroG2P + voicepack + CpuKokoroBackend (PT + MLX 8bit/4bit) + "
	            "KokoroTtsEngine\n");
	TempDir tmp("kokoro");

	/* 1. Text normalization & IPA passthrough */
	const std::string norm =
		KokoroG2P::normalize_text("Mr. Smith paid $12.50 on the 21st, 50% off.");
	CHECK(norm.find("Mister") != std::string::npos);
	CHECK(norm.find("twelve dollars and fifty cents") != std::string::npos);
	CHECK(norm.find("twenty first") != std::string::npos);
	CHECK(norm.find("fifty percent") != std::string::npos);

	const std::string ipa_mixed =
		KokoroG2P::text_to_phonemes("Hello [[həloʊ]] $5!", "en-us", /*allow_espeak=*/false);
	CHECK(ipa_mixed.find("həloʊ") != std::string::npos);
	CHECK(ipa_mixed.find("fˈaɪv") != std::string::npos);

	/* Probe optional libespeak-ng.dylib cleanly (never crashes whether installed or absent) */
	(void)KokoroG2P::is_espeak_available();

	/* Chunker enforces <= 510 phoneme tokens per chunk and [0, ..., 0] <= 512 */
	KokoroConfig kcfg;
	kcfg.vocab = [&]() {
		std::unordered_map<std::string, int32_t> m;
		const JsonValue vj = make_kokoro_vocab_json();
		for (const auto &kv : vj.as_object())
			m[kv.first] = static_cast<int32_t>(kv.second.as_int(0));
		return m;
	}();
	std::string long_text;
	for (int i = 0; i < 160; ++i)
		long_text += "hello world, ";
	const auto chunks = KokoroG2P::process(kcfg, long_text, "en-us", false);
	CHECK(chunks.size() >= 2u);
	for (const auto &ch : chunks) {
		CHECK(!ch.phoneme_ids.empty());
		CHECK(ch.phoneme_ids.size() <= kKokoroMaxPhonemeTokens);
		CHECK(ch.input_ids.size() == ch.phoneme_ids.size() + 2u);
		CHECK(ch.input_ids.front() == 0);
		CHECK(ch.input_ids.back() == 0);
	}

	/* 2. Synthetic Kokoro checkpoints: PyTorch F32, MLX 8-bit, MLX 4-bit (NO quantization block!) */
	const auto pt_dir = tmp.path / "kokoro_pt";
	const auto mlx8_dir = tmp.path / "kokoro_mlx8";
	const auto mlx4_dir = tmp.path / "kokoro_mlx4";
	build_synthetic_kokoro_checkpoint(pt_dir, false, 0u);
	build_synthetic_kokoro_checkpoint(mlx8_dir, true, 8u);
	build_synthetic_kokoro_checkpoint(mlx4_dir, true, 4u);

	auto run_kokoro_dir = [&](const std::filesystem::path &dir, const char *label) {
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(dir.string(), store, &err) == 0);
		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0);
		CHECK(mc.arch == ArchKind::Kokoro);
		CHECK(mc.is_kokoro());
		CHECK(mc.is_tts());

		/* Voicepack tests: .safetensors, .pt ZIP fallback, OpenAI alias, blend, row clamp */
		KokoroVoicePack vp;
		std::string rv;
		CHECK(kokoro_load_voicepack(dir.string(), "alloy", vp, rv, &err,
		                            2u * mc.kokoro.style_dim) == 0);
		CHECK(rv == "af_heart");
		CHECK(vp.rows == 16u);
		CHECK(vp.row_for_phoneme_count(1000u) ==
		      vp.data.data() + 15u * 2u * mc.kokoro.style_dim);

		KokoroVoicePack vp_pt;
		CHECK(kokoro_load_voicepack(dir.string(), "af_bella", vp_pt, rv, &err,
		                            2u * mc.kokoro.style_dim) == 0);
		CHECK(vp_pt.rows == 12u);

		KokoroVoicePack vp_blend;
		CHECK(kokoro_load_voicepack(dir.string(), "af_bella:0.6,af_heart:0.4", vp_blend, rv,
		                            &err, 2u * mc.kokoro.style_dim) == 0);
		CHECK(vp_blend.rows == 12u);
		CHECK_NEAR(vp_blend.data[0], 0.6f * vp_pt.data[0] + 0.4f * vp.data[0], 1e-5);

		auto eng = std::make_unique<KokoroTtsEngine>();
		CHECK(eng->init(*store, mc.kokoro, create_cpu_kokoro_backend(), &err) == 0);
		std::unique_ptr<TtsEngine> poly = std::move(eng);
		CHECK(std::string(poly->arch_name()) == "kokoro");
		CHECK(std::string(poly->mode_name()) == "kokoro");
		CHECK(std::string(poly->backend_name()) == "cpu");
		CHECK(poly->output_sample_rate() == 24000u);
		CHECK(!poly->supports_voice_cloning());

		TtsRequest req;
		req.input = "Hello [[həloʊ]] world!";
		req.voice = "af_heart";
		req.has_seed = true;
		req.seed = 7u;
		TtsResult res1, res2;
		CHECK(poly->synthesize(req, res1, &err) == 0);
		CHECK(poly->synthesize(req, res2, &err) == 0);
		CHECK(!res1.pcm_24k.empty());
		CHECK(res1.pcm_24k == res2.pcm_24k);
		for (float s : res1.pcm_24k)
			CHECK(std::isfinite(s) && s >= -1.0f && s <= 1.0f);

		/* A request seed seeds the source noise: same seed repeats, different seeds differ. */
		TtsRequest req8 = req;
		req8.seed = 8u;
		TtsResult res8;
		CHECK(poly->synthesize(req8, res8, &err) == 0);
		CHECK(res8.pcm_24k.size() == res1.pcm_24k.size());
		CHECK(res8.pcm_24k != res1.pcm_24k);

		/* Speed scaling check */
		TtsRequest slow_req = req;
		slow_req.speed = 0.5f;
		TtsRequest fast_req = req;
		fast_req.speed = 2.0f;
		TtsResult slow_res, fast_res;
		CHECK(poly->synthesize(slow_req, slow_res, &err) == 0);
		CHECK(poly->synthesize(fast_req, fast_res, &err) == 0);
		CHECK(slow_res.pcm_24k.size() >= fast_res.pcm_24k.size());

		/* Error paths */
		TtsRequest empty_req;
		empty_req.input = "   ";
		CHECK(poly->synthesize(empty_req, res1, &err) == -EINVAL);
		TtsRequest bad_spd = req;
		bad_spd.speed = 10.0f;
		CHECK(poly->synthesize(bad_spd, res1, &err) == -EINVAL);
		TtsRequest bad_v = req;
		bad_v.voice = "missing_voice";
		CHECK(poly->synthesize(bad_v, res1, &err) != 0);
		(void)label;
	};

	run_kokoro_dir(pt_dir, "pt");
	run_kokoro_dir(mlx8_dir, "mlx8");
	run_kokoro_dir(mlx4_dir, "mlx4");
}

void test_round1_review_regressions()
{
	std::printf("[test] PR #320 round-1 regressions\n");

	/* Kokoro-82M decoder widths: 514->1024, 1090->1024, decode[3] 1090->512. */
	KokoroConfig k82;
	k82.hidden_dim = 512u;
	k82.max_conv_dim = 512u;
	k82.dim_in = 64u;
	k82.istftnet.upsample_initial_channel = 512u;
	CHECK((k82.decoder_encode_in_dim()) == 514u);
	CHECK((k82.decoder_mid_dim()) == 1024u);
	CHECK((2u * k82.decoder_mid_dim()) == 2048u); /* decoder.encode.norm2.fc rows */
	CHECK((k82.decoder_block_in_dim()) == 1090u);
	CHECK((k82.decoder_block_out_dim(0u)) == 1024u);
	CHECK((k82.decoder_block_out_dim(2u)) == 1024u);
	CHECK((k82.decoder_block_out_dim(3u)) == 512u);

	/* Large numbers never index past the word tables. */
	const std::string huge = KokoroG2P::normalize_text("call 99999999999999999999 now");
	CHECK(huge.find("nine nine nine") != std::string::npos);
	const std::string dollars = KokoroG2P::normalize_text("$999999999999999");
	CHECK(dollars.find("dollars") != std::string::npos);
	const std::string ord = KokoroG2P::normalize_text("2000000000000th");
	CHECK(ord.find("two trillionth") != std::string::npos);
	const std::string tri = KokoroG2P::normalize_text("1500000000000");
	CHECK(tri.find("one trillion five hundred billion") != std::string::npos);

	/* eSpeak affricates at end of string are mapped. */
	CHECK(KokoroG2P::map_espeak_ipa("m\xcc\x83\xca\x8c"
	                                "t\xca\x83") == std::string("m\xcc\x83\xca\x8c\xca\xa7"));
	CHECK(KokoroG2P::map_espeak_ipa("d\xca\x92") == std::string("\xca\xa4"));
	CHECK(KokoroG2P::map_espeak_ipa("t\xca\x83"
	                                "a") == std::string("\xca\xa7"
	                                                    "a"));

	/* Voice blends: capped at 8 distinct terms, duplicates merged. */
	std::vector<KokoroVoiceBlendTerm> terms;
	CHECK(KokoroConfig::parse_voice_blend("af_heart,af_heart,af_bella", terms));
	CHECK((terms.size()) == 2u);
	CHECK_NEAR(terms[0].weight, 2.0f / 3.0f, 1e-6);
	std::string many;
	for (int i = 0; i < 9; ++i)
		many += (i ? ",v" : "v") + std::to_string(i);
	CHECK(!KokoroConfig::parse_voice_blend(many, terms));
	many.clear();
	for (int i = 0; i < 8; ++i)
		many += (i ? ",v" : "v") + std::to_string(i);
	CHECK(KokoroConfig::parse_voice_blend(many, terms));
	CHECK((terms.size()) == 8u);

	/* SNAC NoiseBlock: caller seed changes noise; same seed repeats; zero_noise differs. */
	TempDir tmp("snac_seed");
	build_synthetic_snac_checkpoint(tmp.path / "snac", true);
	auto dec = create_cpu_snac_decoder_backend();
	std::string err;
	CHECK(dec->init((tmp.path / "snac").string(), &err) == 0);
	const int32_t fr[7] = {1, 2, 3, 4, 5, 6, 7};
	std::vector<float> a1, a2, b, z;
	CHECK(dec->decode_frames(fr, 1u, a1, false, 1u, &err) == 0);
	CHECK(dec->decode_frames(fr, 1u, a2, false, 1u, &err) == 0);
	CHECK(dec->decode_frames(fr, 1u, b, false, 2u, &err) == 0);
	CHECK(dec->decode_frames(fr, 1u, z, true, 1u, &err) == 0);
	CHECK(a1 == a2);
	CHECK(a1 != b);
	CHECK(a1 != z);
}

void test_qwen3_tts_polymorphic()
{
	std::printf("[test] Qwen3TtsEngine : public TtsEngine polymorphism\n");
	std::unique_ptr<TtsEngine> q = std::make_unique<Qwen3TtsEngine>();
	CHECK(std::string(q->arch_name()) == "qwen3_tts");
	CHECK(!q->is_ready());
	CHECK(q->output_sample_rate() == 24000u);
	CHECK(!q->supports_voice_cloning());
	TtsRequest req;
	req.input = "hello";
	TtsResult res;
	std::string err;
	CHECK(q->synthesize(req, res, &err) == -EINVAL);
}

} /* namespace */

static void test_espeak_span_stitching()
{
	/* Stub phonemizer: records spans and maps each to "<span>" so grouping is observable. */
	std::vector<std::string> spans;
	auto stub = [&spans](std::string_view span, std::string &dst) {
		spans.emplace_back(span);
		if (span == "zzz")
			return false;
		dst += "<" + std::string(span) + ">";
		return true;
	};
	std::string out;

	/* Multi-word spans go to eSpeak in one call, trailing punctuation kept. */
	CHECK(KokoroG2P::phonemize_preserving_punct("hello big world.", stub, out));
	CHECK(out == "<hello big world>.");
	CHECK(spans.size() == 1u);
	CHECK(spans[0] == "hello big world");

	/* Spaces around opening/closing marks stay verbatim, not glued to the previous word. */
	spans.clear();
	CHECK(KokoroG2P::phonemize_preserving_punct("said \"hi\" (ok)", stub, out));
	CHECK(out == "<said> \"<hi>\" (<ok>)");
	CHECK(spans.size() == 3u);

	/* Comma splits spans; the space after it is kept. */
	spans.clear();
	CHECK(KokoroG2P::phonemize_preserving_punct("one two, three four!", stub, out));
	CHECK(out == "<one two>, <three four>!");

	/* Empty-output spans are skipped, not fatal. */
	spans.clear();
	CHECK(KokoroG2P::phonemize_preserving_punct("zzz, hello", stub, out));
	CHECK(out == ", <hello>");

	/* Whitespace-only / punctuation-only text yields no phonemes: false, out untouched. */
	spans.clear();
	out = "keep";
	CHECK(!KokoroG2P::phonemize_preserving_punct("  ...  ", stub, out));
	CHECK(out == "keep");
	CHECK(spans.empty());
	CHECK(!KokoroG2P::phonemize_preserving_punct("zzz", stub, out));
	CHECK(out == "keep");
}

void test_shared_host_weight_loaders()
{
	std::printf("[test] shared snac_load_host_weights + kokoro_load_host_weights\n");
	TempDir tmp("host_loaders");
	std::string err;

	auto rewrite_safetensors = [&](const std::filesystem::path &src_file,
	                               const std::filesystem::path &dst_file,
	                               const std::vector<std::string> &drop_names,
	                               const std::vector<SafetensorsEntry> &add_entries) {
		SafetensorsHfArchive ar;
		std::string local_err;
		CHECK(ar.open_weights_only(src_file.string(), &local_err) == 0);
		std::vector<SafetensorsEntry> entries;
		entries.reserve(ar.raw_tensors().size() + add_entries.size());
		for (const auto &kv : ar.raw_tensors()) {
			if (std::find(drop_names.begin(), drop_names.end(), kv.first) !=
			    drop_names.end())
				continue;
			CHECK(kv.second.dtype == PlaneDtype::F32);
			std::vector<uint8_t> bytes(kv.second.nbytes);
			if (kv.second.nbytes > 0u)
				std::memcpy(bytes.data(), kv.second.data, kv.second.nbytes);
			entries.push_back(SafetensorsEntry{kv.first, "F32", kv.second.shape,
			                                   std::move(bytes)});
		}
		for (const auto &e : add_entries)
			entries.push_back(e);
		write_safetensors_file(dst_file, entries);
	};

	const auto snac_mlx = tmp.path / "snac_mlx";
	const auto snac_pt = tmp.path / "snac_pt";
	build_synthetic_snac_checkpoint(snac_mlx, true);
	build_synthetic_snac_checkpoint(snac_pt, false);

	/* 1. SNAC: MLX vs PyTorch layouts produce identical canonical host weights + weight-norm folding. */
	{

		SnacConfig cfg_mlx, cfg_pt;
		SnacHostWeights hw_mlx, hw_pt;
		CHECK(snac_load_host_weights(snac_mlx.string(), cfg_mlx, hw_mlx, &err) == 0);
		CHECK(snac_load_host_weights(snac_pt.string(), cfg_pt, hw_pt, &err) == 0);

		CHECK(cfg_mlx.sampling_rate == 24000u);
		CHECK(cfg_mlx.latent_dim() == 32u);
		CHECK(cfg_mlx.decoder_dim == 32u);
		CHECK(cfg_mlx.samples_per_frame() == 256u);
		CHECK(cfg_mlx.sampling_rate == cfg_pt.sampling_rate);
		CHECK(cfg_mlx.decoder_dim == cfg_pt.decoder_dim);

		auto check_vec_eq = [&](const std::vector<float> &a, const std::vector<float> &b) {
			CHECK(a.size() == b.size());
			CHECK(!a.empty());
			for (size_t i = 0u; i < std::min(a.size(), b.size()); ++i)
				CHECK_NEAR(a[i], b[i], 1e-6);
		};
		auto check_conv_eq = [&](const TtsConv1dF32 &a, const TtsConv1dF32 &b) {
			CHECK(a.out_channels == b.out_channels);
			CHECK(a.in_channels == b.in_channels);
			CHECK(a.kernel_size == b.kernel_size);
			CHECK(a.stride == b.stride);
			CHECK(a.dilation == b.dilation);
			CHECK(a.groups == b.groups);
			check_vec_eq(a.weight, b.weight);
			if (!a.bias.empty() || !b.bias.empty())
				check_vec_eq(a.bias, b.bias);
		};
		auto check_convt_eq = [&](const TtsConvTranspose1dF32 &a,
		                          const TtsConvTranspose1dF32 &b) {
			CHECK(a.in_channels == b.in_channels);
			CHECK(a.out_channels == b.out_channels);
			CHECK(a.kernel_size == b.kernel_size);
			CHECK(a.stride == b.stride);
			check_vec_eq(a.weight, b.weight);
			check_vec_eq(a.bias, b.bias);
		};

		for (uint32_t q = 0u; q < 3u; ++q) {
			check_vec_eq(hw_mlx.codebooks[q], hw_pt.codebooks[q]);
			check_conv_eq(hw_mlx.out_proj[q], hw_pt.out_proj[q]);
		}
		check_conv_eq(hw_mlx.stem_conv0, hw_pt.stem_conv0);
		check_conv_eq(hw_mlx.stem_conv1, hw_pt.stem_conv1);
		for (uint32_t b = 0u; b < 4u; ++b) {
			CHECK(hw_mlx.blocks[b].stride == hw_pt.blocks[b].stride);
			CHECK(hw_mlx.blocks[b].in_channels == hw_pt.blocks[b].in_channels);
			CHECK(hw_mlx.blocks[b].out_channels == hw_pt.blocks[b].out_channels);
			check_vec_eq(hw_mlx.blocks[b].snake_alpha, hw_pt.blocks[b].snake_alpha);
			check_convt_eq(hw_mlx.blocks[b].conv_t, hw_pt.blocks[b].conv_t);
			check_conv_eq(hw_mlx.blocks[b].noise_linear, hw_pt.blocks[b].noise_linear);
			for (uint32_t r = 0u; r < 3u; ++r) {
				CHECK(hw_mlx.blocks[b].res[r].dilation ==
				      hw_pt.blocks[b].res[r].dilation);
				check_vec_eq(hw_mlx.blocks[b].res[r].act1_alpha,
				             hw_pt.blocks[b].res[r].act1_alpha);
				check_conv_eq(hw_mlx.blocks[b].res[r].conv1,
				              hw_pt.blocks[b].res[r].conv1);
				check_vec_eq(hw_mlx.blocks[b].res[r].act2_alpha,
				             hw_pt.blocks[b].res[r].act2_alpha);
				check_conv_eq(hw_mlx.blocks[b].res[r].conv2,
				              hw_pt.blocks[b].res[r].conv2);
			}
		}
		check_vec_eq(hw_mlx.head_alpha, hw_pt.head_alpha);
		check_conv_eq(hw_mlx.head_conv, hw_pt.head_conv);

		/* Verify exact weight_norm folding + MLX [O,K,I] -> [O,I,K] transpose math. */
		SafetensorsHfArchive ar_mlx;
		CHECK(ar_mlx.open_weights_only(snac_mlx.string(), &err) == 0);
		const auto &raw_mlx = ar_mlx.raw_tensors();
		const auto it_g = raw_mlx.find("decoder.model.layers.1.weight_g");
		const auto it_v = raw_mlx.find("decoder.model.layers.1.weight_v");
		CHECK(it_g != raw_mlx.end() && it_v != raw_mlx.end());
		if (it_g != raw_mlx.end() && it_v != raw_mlx.end()) {
			const uint32_t d0 = 32u;
			const uint32_t chan = 32u;
			for (uint32_t o = 0u; o < d0; ++o) {
				float g_o = 0.0f;
				std::memcpy(&g_o, it_g->second.data + o * sizeof(float),
				            sizeof(float));
				double norm_sq = 0.0;
				for (uint32_t c = 0u; c < chan; ++c) {
					const float val =
						hw_mlx.stem_conv1
							.weight[static_cast<size_t>(o) * chan + c];
					norm_sq +=
						static_cast<double>(val) * static_cast<double>(val);
				}
				CHECK_NEAR(std::sqrt(norm_sq), g_o, 1e-5);
			}
		}
	}

	/* 2. SNAC error paths: missing path, invalid JSON, bad config values, truncated weights. */
	{
		SnacConfig cfg;
		SnacHostWeights hw;
		err.clear();
		CHECK(snac_load_host_weights((tmp.path / "nonexistent_snac").string(), cfg, hw,
		                             &err) != 0);
		CHECK(!err.empty());

		const auto bad_json_dir = tmp.path / "snac_bad_json";
		write_text_file(bad_json_dir / "config.json", "{not json");
		err.clear();
		CHECK(snac_load_host_weights(bad_json_dir.string(), cfg, hw, &err) == -EINVAL);
		CHECK(!err.empty());

		const auto bad_cfg_dir = tmp.path / "snac_bad_cfg";
		write_text_file(bad_cfg_dir / "config.json", "{\"decoder_dim\": 7}");
		err.clear();
		CHECK(snac_load_host_weights(bad_cfg_dir.string(), cfg, hw, &err) == -EINVAL);
		CHECK(!err.empty());

		const auto trunc_dir = tmp.path / "snac_trunc";
		write_text_file(trunc_dir / "config.json",
		                "{\"sampling_rate\":24000,\"encoder_dim\":2,\"decoder_dim\":32,"
		                "\"codebook_size\":16,\"codebook_dim\":4}");
		write_safetensors_file(
			trunc_dir / "model.safetensors",
			{SafetensorsEntry{"quantizer.quantizers.0.codebook.weight",
		                          "F32",
		                          {16u, 4u},
		                          f32_bytes(std::vector<float>(16u * 4u, 0.1f))}});
		err.clear();
		CHECK(snac_load_host_weights(trunc_dir.string(), cfg, hw, &err) == -ENOENT);
		CHECK(!err.empty());

		const auto bad_len_dir = tmp.path / "snac_bad_len";
		build_synthetic_snac_checkpoint(bad_len_dir, true);
		write_safetensors_file(
			bad_len_dir / "model.safetensors",
			{SafetensorsEntry{"quantizer.quantizers.0.codebook.weight",
		                          "F32",
		                          {16u, 3u}, /* expected 16 * 4 = 64 */
		                          f32_bytes(std::vector<float>(16u * 3u, 0.1f))}});
		err.clear();
		CHECK(snac_load_host_weights(bad_len_dir.string(), cfg, hw, &err) == -EINVAL);
		CHECK(!err.empty());

		/* Orphan .weight_v without .weight_g or .weight -> -ENOENT, leaving out untouched. */
		const auto snac_orphan_v_dir = tmp.path / "snac_orphan_v";
		std::filesystem::create_directories(snac_orphan_v_dir);
		std::filesystem::copy_file(snac_mlx / "config.json",
		                           snac_orphan_v_dir / "config.json");
		rewrite_safetensors(snac_mlx / "model.safetensors",
		                    snac_orphan_v_dir / "model.safetensors",
		                    {"quantizer.quantizers.0.out_proj.weight_g"}, {});
		SnacHostWeights keep_hw;
		keep_hw.head_alpha = {42.0f};
		err.clear();
		CHECK(snac_load_host_weights(snac_orphan_v_dir.string(), cfg, keep_hw, &err) ==
		      -ENOENT);
		CHECK(!err.empty());
		CHECK(keep_hw.head_alpha.size() == 1u && keep_hw.head_alpha[0] == 42.0f);

		/* Orphan valid .weight_v + shape-mismatched .weight -> -EINVAL (must validate .weight, not .weight_v). */
		const auto snac_bad_w_dir = tmp.path / "snac_orphan_v_bad_w";
		std::filesystem::create_directories(snac_bad_w_dir);
		std::filesystem::copy_file(snac_mlx / "config.json",
		                           snac_bad_w_dir / "config.json");
		rewrite_safetensors(
			snac_mlx / "model.safetensors", snac_bad_w_dir / "model.safetensors",
			{"quantizer.quantizers.0.out_proj.weight_g"},
			{SafetensorsEntry{"quantizer.quantizers.0.out_proj.weight",
		                          "F32",
		                          {32u, 2u, 4u},
		                          f32_bytes(std::vector<float>(32u * 2u * 4u, 0.2f))}});
		err.clear();
		CHECK(snac_load_host_weights(snac_bad_w_dir.string(), cfg, hw, &err) == -EINVAL);
		CHECK(!err.empty());

		/* Orphan bad-shaped .weight_v + valid .weight -> succeeds using .weight. */
		const auto snac_good_w_dir = tmp.path / "snac_orphan_v_good_w";
		std::filesystem::create_directories(snac_good_w_dir);
		std::filesystem::copy_file(snac_mlx / "config.json",
		                           snac_good_w_dir / "config.json");
		const std::vector<float> snac_w_vals = det_vec(32u * 4u, 777u, 0.25f);
		rewrite_safetensors(snac_mlx / "model.safetensors",
		                    snac_good_w_dir / "model.safetensors",
		                    {"quantizer.quantizers.0.out_proj.weight_g",
		                     "quantizer.quantizers.0.out_proj.weight_v"},
		                    {SafetensorsEntry{"quantizer.quantizers.0.out_proj.weight_v",
		                                      "F32",
		                                      {1u, 1u, 1u},
		                                      f32_bytes({1.0f})},
		                     SafetensorsEntry{"quantizer.quantizers.0.out_proj.weight",
		                                      "F32",
		                                      {32u, 1u, 4u},
		                                      f32_bytes(snac_w_vals)}});
		SnacHostWeights good_w_hw;
		CHECK(snac_load_host_weights(snac_good_w_dir.string(), cfg, good_w_hw, &err) == 0);
		CHECK(good_w_hw.out_proj[0].weight.size() == snac_w_vals.size());
		for (size_t i = 0u; i < snac_w_vals.size(); ++i)
			CHECK_NEAR(good_w_hw.out_proj[0].weight[i], snac_w_vals[i], 1e-6);
	}

	/* 3. Kokoro: PT F32 + MLX 8-bit/4-bit conv layout normalization & weight-norm folding. */
	{
		const auto pt_dir = tmp.path / "kokoro_pt";
		const auto mlx8_dir = tmp.path / "kokoro_mlx8";
		const auto mlx4_dir = tmp.path / "kokoro_mlx4";
		build_synthetic_kokoro_checkpoint(pt_dir, false, 0u);
		build_synthetic_kokoro_checkpoint(mlx8_dir, true, 8u);
		build_synthetic_kokoro_checkpoint(mlx4_dir, true, 4u);

		auto load_dir = [&](const std::filesystem::path &dir, KokoroConfig &out_cfg,
		                    KokoroHostWeights &out_hw) {
			std::unique_ptr<ModelStore> store;
			CHECK(open_model_store(dir.string(), store, &err) == 0);
			ModelConfig mc{};
			CHECK(store->parse_model_config(mc, &err) == 0);
			out_cfg = mc.kokoro;
			CHECK(kokoro_load_host_weights(*store, out_cfg, out_hw, &err) == 0);
		};

		KokoroConfig pt_cfg, mlx8_cfg, mlx4_cfg;
		KokoroHostWeights pt_hw, mlx8_hw, mlx4_hw;
		load_dir(pt_dir, pt_cfg, pt_hw);
		load_dir(mlx8_dir, mlx8_cfg, mlx8_hw);
		load_dir(mlx4_dir, mlx4_cfg, mlx4_hw);

		/* Verify quantized 2D tensor dequantization closeness (MLX 8-bit/4-bit vs PT F32). */
		CHECK(pt_hw.bert_word_emb.size() == 178u * 64u);
		CHECK(mlx8_hw.bert_word_emb.size() == pt_hw.bert_word_emb.size());
		CHECK(mlx4_hw.bert_word_emb.size() == pt_hw.bert_word_emb.size());
		for (size_t i = 0u; i < pt_hw.bert_word_emb.size(); ++i) {
			CHECK_NEAR(mlx8_hw.bert_word_emb[i], pt_hw.bert_word_emb[i], 1e-3);
			CHECK_NEAR(mlx4_hw.bert_word_emb[i], pt_hw.bert_word_emb[i], 5e-3);
		}
		CHECK(pt_hw.bert_q.weight.size() == 64u * 64u);
		CHECK(mlx8_hw.bert_q.weight.size() == pt_hw.bert_q.weight.size());
		CHECK(mlx4_hw.bert_q.weight.size() == pt_hw.bert_q.weight.size());
		for (size_t i = 0u; i < pt_hw.bert_q.weight.size(); ++i) {
			CHECK_NEAR(mlx8_hw.bert_q.weight[i], pt_hw.bert_q.weight[i], 1e-3);
			CHECK_NEAR(mlx4_hw.bert_q.weight[i], pt_hw.bert_q.weight[i], 5e-3);
		}

		/* text_encoder.cnn.* precedes the BiLSTM divergence in build_synthetic_kokoro_checkpoint
		 * and shares the exact flat raw array across PT [O,I,K] and MLX [O,K,I]:
		 * verify MLX8 == MLX4 and exact [O,K,I] -> [O,I,K] transpose against PT. */
		CHECK(pt_hw.te_cnn.size() == 2u);
		CHECK(mlx8_hw.te_cnn.size() == 2u);
		CHECK(mlx4_hw.te_cnn.size() == 2u);
		for (size_t i = 0u; i < 2u; ++i) {
			CHECK(pt_hw.te_cnn[i].out_channels == 64u);
			CHECK(pt_hw.te_cnn[i].in_channels == 64u);
			CHECK(pt_hw.te_cnn[i].kernel_size == 5u);
			CHECK(pt_hw.te_cnn[i].weight.size() == 64u * 64u * 5u);
			CHECK(mlx8_hw.te_cnn[i].weight.size() == pt_hw.te_cnn[i].weight.size());
			CHECK(mlx4_hw.te_cnn[i].weight.size() == pt_hw.te_cnn[i].weight.size());
			for (size_t idx = 0u; idx < pt_hw.te_cnn[i].weight.size(); ++idx) {
				CHECK_NEAR(mlx8_hw.te_cnn[i].weight[idx],
				           mlx4_hw.te_cnn[i].weight[idx], 1e-6);
			}
			for (uint32_t o = 0u; o < 64u; ++o) {
				for (uint32_t c = 0u; c < 64u; ++c) {
					for (uint32_t k = 0u; k < 5u; ++k) {
						const size_t mlx_idx =
							(static_cast<size_t>(o) * 64u + c) * 5u + k;
						const size_t pt_idx =
							(static_cast<size_t>(o) * 5u + k) * 64u + c;
						CHECK_NEAR(mlx8_hw.te_cnn[i].weight[mlx_idx],
						           pt_hw.te_cnn[i].weight[pt_idx], 1e-6);
					}
				}
			}
		}

		/* Check generator conv_transpose + resblocks + conv_post shapes & finiteness. */
		CHECK(mlx4_hw.gen_ups.size() == 2u);
		CHECK(mlx4_hw.gen_ups[0].in_channels == 32u);
		CHECK(mlx4_hw.gen_ups[0].out_channels == 16u);
		CHECK(mlx4_hw.gen_ups[0].kernel_size == 8u);
		CHECK(mlx4_hw.gen_ups[0].stride == 4u);
		CHECK(mlx4_hw.gen_resblocks.size() == 4u);
		CHECK(mlx4_hw.gen_conv_post.out_channels == 10u);
		CHECK(mlx4_hw.gen_conv_post.in_channels == 8u);
		CHECK(mlx4_hw.gen_conv_post.kernel_size == 7u);
		for (float v : mlx4_hw.gen_conv_post.weight)
			CHECK(std::isfinite(v));

		/* Verify exact weight_norm folding norm on gen_conv_post in MLX checkpoint. */
		SafetensorsHfArchive ar_mlx4;
		CHECK(ar_mlx4.open_weights_only((mlx4_dir / "kokoro-v1_0.safetensors").string(),
		                                &err) == 0);
		const auto it_post_g =
			ar_mlx4.raw_tensors().find("decoder.generator.conv_post.weight_g");
		CHECK(it_post_g != ar_mlx4.raw_tensors().end());
		if (it_post_g != ar_mlx4.raw_tensors().end()) {
			const size_t slice = 8u * 7u;
			for (uint32_t o = 0u; o < 10u; ++o) {
				float g_o = 0.0f;
				std::memcpy(&g_o, it_post_g->second.data + o * sizeof(float),
				            sizeof(float));
				double sq = 0.0;
				for (size_t k = 0u; k < slice; ++k) {
					const float v =
						mlx4_hw.gen_conv_post
							.weight[static_cast<size_t>(o) * slice + k];
					sq += static_cast<double>(v) * static_cast<double>(v);
				}
				CHECK_NEAR(std::sqrt(sq), g_o, 1e-5);
			}
		}

		/* 4. Kokoro error paths: unopened store, invalid config, missing tensor. */
		KokoroHostWeights err_hw;
		std::unique_ptr<ModelStore> pt_store;
		CHECK(open_model_store(pt_dir.string(), pt_store, &err) == 0);

		KokoroConfig bad_cfg = pt_cfg;
		bad_cfg.hidden_dim = 0u;
		err.clear();
		CHECK(kokoro_load_host_weights(*pt_store, bad_cfg, err_hw, &err) == -EINVAL);
		CHECK(!err.empty());

		const auto empty_dir = tmp.path / "kokoro_missing_tensor";
		write_text_file(empty_dir / "config.json",
		                json_stringify(make_kokoro_config_json(64u, 64u, 4u, 128u, 64u, 64u,
		                                                       32u, 16u, 32u)));
		write_safetensors_file(
			empty_dir / "kokoro-v1_0.safetensors",
			{SafetensorsEntry{"bert.embeddings.word_embeddings.weight",
		                          "F32",
		                          {178u, 64u},
		                          f32_bytes(std::vector<float>(178u * 64u, 0.0f))}});
		std::unique_ptr<ModelStore> trunc_store;
		CHECK(open_model_store(empty_dir.string(), trunc_store, &err) == 0);
		err.clear();
		CHECK(kokoro_load_host_weights(*trunc_store, pt_cfg, err_hw, &err) == -ENOENT);
		CHECK(!err.empty());

		/* Orphan .weight_v without .weight_g or .weight -> -ENOENT, leaving out untouched. */
		const auto kokoro_orphan_v_dir = tmp.path / "kokoro_orphan_v";
		std::filesystem::create_directories(kokoro_orphan_v_dir);
		std::filesystem::copy_file(pt_dir / "config.json",
		                           kokoro_orphan_v_dir / "config.json");
		rewrite_safetensors(pt_dir / "kokoro-v1_0.safetensors",
		                    kokoro_orphan_v_dir / "kokoro-v1_0.safetensors",
		                    {"text_encoder.cnn.0.0.weight_g"}, {});
		std::unique_ptr<ModelStore> orphan_v_store;
		CHECK(open_model_store(kokoro_orphan_v_dir.string(), orphan_v_store, &err) == 0);
		KokoroHostWeights keep_kokoro_hw;
		keep_kokoro_hw.bert_word_emb = {99.0f};
		err.clear();
		CHECK(kokoro_load_host_weights(*orphan_v_store, pt_cfg, keep_kokoro_hw, &err) ==
		      -ENOENT);
		CHECK(!err.empty());
		CHECK(keep_kokoro_hw.bert_word_emb.size() == 1u &&
		      keep_kokoro_hw.bert_word_emb[0] == 99.0f);

		/* Orphan valid .weight_v + shape-mismatched .weight -> -EINVAL (must validate .weight, not .weight_v). */
		const auto kokoro_bad_w_dir = tmp.path / "kokoro_orphan_v_bad_w";
		std::filesystem::create_directories(kokoro_bad_w_dir);
		std::filesystem::copy_file(pt_dir / "config.json",
		                           kokoro_bad_w_dir / "config.json");
		rewrite_safetensors(
			pt_dir / "kokoro-v1_0.safetensors",
			kokoro_bad_w_dir / "kokoro-v1_0.safetensors",
			{"text_encoder.cnn.0.0.weight_g"},
			{SafetensorsEntry{"text_encoder.cnn.0.0.weight",
		                          "F32",
		                          {64u, 64u, 3u},
		                          f32_bytes(std::vector<float>(64u * 64u * 3u, 0.2f))}});
		std::unique_ptr<ModelStore> bad_w_store;
		CHECK(open_model_store(kokoro_bad_w_dir.string(), bad_w_store, &err) == 0);
		err.clear();
		CHECK(kokoro_load_host_weights(*bad_w_store, pt_cfg, err_hw, &err) == -EINVAL);
		CHECK(!err.empty());

		/* Orphan bad-shaped .weight_v + valid .weight -> succeeds using .weight. */
		const auto kokoro_good_w_dir = tmp.path / "kokoro_orphan_v_good_w";
		std::filesystem::create_directories(kokoro_good_w_dir);
		std::filesystem::copy_file(pt_dir / "config.json",
		                           kokoro_good_w_dir / "config.json");
		const std::vector<float> kokoro_w_vals = det_vec(64u * 64u * 5u, 888u, 0.05f);
		rewrite_safetensors(
			pt_dir / "kokoro-v1_0.safetensors",
			kokoro_good_w_dir / "kokoro-v1_0.safetensors",
			{"text_encoder.cnn.0.0.weight_g", "text_encoder.cnn.0.0.weight_v"},
			{SafetensorsEntry{"text_encoder.cnn.0.0.weight_v",
		                          "F32",
		                          {1u, 1u, 1u},
		                          f32_bytes({1.0f})},
		         SafetensorsEntry{"text_encoder.cnn.0.0.weight",
		                          "F32",
		                          {64u, 64u, 5u},
		                          f32_bytes(kokoro_w_vals)}});
		std::unique_ptr<ModelStore> good_w_store;
		CHECK(open_model_store(kokoro_good_w_dir.string(), good_w_store, &err) == 0);
		KokoroHostWeights good_kokoro_hw;
		CHECK(kokoro_load_host_weights(*good_w_store, pt_cfg, good_kokoro_hw, &err) == 0);
		CHECK(good_kokoro_hw.te_cnn[0].weight.size() == kokoro_w_vals.size());
		for (size_t i = 0u; i < kokoro_w_vals.size(); ++i)
			CHECK_NEAR(good_kokoro_hw.te_cnn[0].weight[i], kokoro_w_vals[i], 1e-6);
	}
}

int main()
{
	test_config_detection();
	test_orpheus_snac_cpu();
	test_kokoro_g2p_and_cpu();
	test_round1_review_regressions();
	test_espeak_span_stitching();
	test_qwen3_tts_polymorphic();
	test_shared_host_weight_loaders();

	if (g_failures > 0) {
		std::fprintf(stderr, "FAILED %d checks\n", g_failures);
		return 1;
	}
	std::printf("ALL PASSED\n");
	return 0;
}
