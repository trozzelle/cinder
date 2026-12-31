/*
 * Cinder: tests/test_engine_tts_extra_metal.cpp
 *
 * MetalSnacDecoderBackend vs CpuSnacDecoderBackend and
 * MetalKokoroBackend vs CpuKokoroBackend parity + lifecycle/error test suite
 * (run through `macrdna gpu run --device metal`):
 *   - SNAC 24 kHz parity (MLX + PyTorch layouts, deterministic & seeded noise,
 *     short -> long frame count reallocation, OrpheusTtsEngine end-to-end):
 *     max_abs < 5e-3, SNR > 55 dB
 *   - Kokoro-82M parity (PyTorch F32, MLX 8-bit, MLX 4-bit without config
 *     quantization block, short -> longer chunks, speed scaling, deterministic &
 *     seeded noise, KokoroTtsEngine end-to-end):
 *     max_abs < 5e-3, SNR > 55 dB
 *   - Lifecycle, re-initialization, and invalid-input error paths (-EINVAL / -ENOENT)
 */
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
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;

static int g_failures = 0;
static bool g_skip_metal = false;
static double g_worst_snac_diff = 0.0;
static double g_min_snac_snr = 999.0;
static double g_worst_kokoro_diff = 0.0;
static double g_min_kokoro_snr = 999.0;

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
		std::string tmpl = std::string("/tmp/cinder_tts_extra_mtl_") + tag + "_XXXXXX";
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
		if (!e.bytes.empty()) {
			f.write(reinterpret_cast<const char *>(e.bytes.data()),
			        static_cast<std::streamsize>(e.bytes.size()));
		}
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

void write_orpheus_tokenizer_files(const std::filesystem::path &dir)
{
	JsonValue vocab = JsonValue::make_object();
	vocab["<|begin_of_text|>"] = 0;
	vocab["h"] = 1;
	vocab["e"] = 2;
	vocab["l"] = 3;
	vocab["o"] = 4;
	vocab["t"] = 5;
	vocab["a"] = 6;
	vocab["r"] = 7;
	vocab[":"] = 8;
	vocab[" "] = 9;
	write_text_file(dir / "vocab.json", json_stringify(vocab));
	write_text_file(dir / "merges.txt", "#version: 0.2\nh e\nl o\n");

	JsonValue added = JsonValue::make_object();
	added["<|begin_of_text|>"] = kOrpheusBosTokenId;
	added["<|end_of_text|>"] = kOrpheusEosTokenId;
	added["<|eot_id|>"] = kOrpheusEotTokenId;
	added["<custom_token_1>"] = kOrpheusStartOfSpeechId;
	added["<custom_token_2>"] = kOrpheusEndOfSpeechId;
	added["<custom_token_3>"] = kOrpheusStartOfHumanId;
	added["<custom_token_4>"] = kOrpheusEndOfHumanId;
	added["<custom_token_5>"] = kOrpheusStartOfAiId;
	added["<custom_token_6>"] = kOrpheusEndOfAiId;
	added["<custom_token_10>"] = kOrpheusFirstAudioMarkerId;
	write_text_file(dir / "added_tokens.json", json_stringify(added));
}

JsonValue make_kokoro_vocab_json()
{
	JsonValue vocab = JsonValue::make_object();
	vocab[";"] = 1;
	vocab[":"] = 2;
	vocab[","] = 3;
	vocab["."] = 4;
	vocab["!"] = 5;
	vocab["?"] = 6;
	vocab[" "] = 16;
	int64_t next_id = 40;
	for (int ch = 'a'; ch <= 'z'; ++ch)
		vocab[std::string(1u, static_cast<char>(ch))] = next_id++;
	vocab["\xc9\x99"] = next_id++;
	vocab["\xca\x8a"] = next_id++;
	vocab["\xcb\x88"] = next_id++;
	vocab["\xc9\xaa"] = next_id++;
	vocab["\xc9\x9b"] = next_id++;
	vocab["\xc9\x91"] = next_id++;
	return vocab;
}

/* iSTFTNet generator geometry of a synthetic Kokoro checkpoint. */
struct KokoroGeom {
	uint32_t rates[2];
	uint32_t kerns[2];
	uint32_t hop;
	uint32_t n_fft;
};

/* Small, fast geometry (hop = 2). */
constexpr KokoroGeom kGeomSmall{{4u, 2u}, {8u, 4u}, 2u, 8u};
/* Kokoro-82M generator geometry (upsample [10, 6], hop = 5, n_fft = 20). */
constexpr KokoroGeom kGeomProd{{10u, 6u}, {20u, 12u}, 5u, 20u};

JsonValue make_kokoro_config_json(const KokoroGeom &geom, uint32_t emb_sz, uint32_t bert_h,
                                  uint32_t bert_heads, uint32_t bert_inter, uint32_t hidden_dim,
                                  uint32_t style_dim, uint32_t max_conv_dim, uint32_t dim_in,
                                  uint32_t up_init)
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
	ur.push_back(static_cast<int64_t>(geom.rates[0]));
	ur.push_back(static_cast<int64_t>(geom.rates[1]));
	ist["upsample_rates"] = std::move(ur);
	JsonValue uk = JsonValue::make_array();
	uk.push_back(static_cast<int64_t>(geom.kerns[0]));
	uk.push_back(static_cast<int64_t>(geom.kerns[1]));
	ist["upsample_kernel_sizes"] = std::move(uk);
	ist["gen_istft_hop_size"] = static_cast<int64_t>(geom.hop);
	ist["gen_istft_n_fft"] = static_cast<int64_t>(geom.n_fft);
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
	cfg["encoder_dim"] = 2;
	cfg["decoder_dim"] = 32;
	cfg["codebook_size"] = 16;
	cfg["codebook_dim"] = 4;
	JsonValue dr = JsonValue::make_array();
	dr.push_back(4);
	dr.push_back(4);
	dr.push_back(2);
	dr.push_back(2);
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

void build_synthetic_kokoro_checkpoint(const std::filesystem::path &dir, bool mlx_layout,
                                       uint32_t mlx_bits, const KokoroGeom &geom = kGeomSmall,
                                       float ffn_scale = 1.0f)
{
	constexpr uint32_t emb_sz = 64u;
	constexpr uint32_t bert_h = 64u;
	constexpr uint32_t bert_heads = 4u;
	constexpr uint32_t bert_inter = 128u;
	constexpr uint32_t hidden_dim = 64u;
	constexpr uint32_t style_dim = 64u;
	constexpr uint32_t max_conv_dim = 32u; /* != 2 * hidden_dim, like Kokoro-82M */
	constexpr uint32_t dim_in = 16u;
	constexpr uint32_t up_init = 32u;

	JsonValue cfg =
		make_kokoro_config_json(geom, emb_sz, bert_h, bert_heads, bert_inter, hidden_dim,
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
	/* ffn_scale > 1 drives pre-GELU activations far beyond +-11 (fast-math tanh overflow). */
	add_mat(ap + "ffn", bert_inter, bert_h, 0.05f * ffn_scale);
	add_vec(ap + "ffn.bias", bert_inter, -0.02f * ffn_scale, 0.02f * ffn_scale);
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
	/* Upstream istftnet.Decoder: width is 2 * hidden_dim, independent of max_conv_dim. */
	const uint32_t dec_mid = 2u * hidden_dim;
	add_adain_blk("decoder.encode", hidden_dim + 2u, dec_mid, false);
	for (uint32_t b = 0u; b < 3u; ++b)
		add_adain_blk("decoder.decode." + std::to_string(b), dec_mid + dim_in + 2u, dec_mid,
		              false);
	add_adain_blk("decoder.decode.3", dec_mid + dim_in + 2u, up_init, true);

	add_linear("decoder.generator.m_source.l_linear", 1u, 9u);
	const uint32_t *u_rates = geom.rates;
	const uint32_t *u_kerns = geom.kerns;
	const uint32_t rb_kerns[2] = {3u, 5u};
	const uint32_t har_ch = geom.n_fft + 2u;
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

	std::vector<float> vp_heart = det_vec(16u * 2u * style_dim, ++seed, 0.25f);
	write_safetensors_file(
		dir / "voices/af_heart.safetensors",
		{SafetensorsEntry{"voice", "F32", {16u, 1u, 2u * style_dim}, f32_bytes(vp_heart)}});
}

void compute_diff_and_snr(const std::vector<float> &ref, const std::vector<float> &got,
                          double &out_max_abs, double &out_snr_db)
{
	out_max_abs = 0.0;
	double sig_p = 0.0;
	double err_p = 0.0;
	const size_t n = std::min(ref.size(), got.size());
	for (size_t i = 0u; i < n; ++i) {
		const double r = static_cast<double>(ref[i]);
		const double g = static_cast<double>(got[i]);
		const double d = g - r;
		out_max_abs = std::max(out_max_abs, std::fabs(d));
		sig_p += r * r;
		err_p += d * d;
	}
	if (err_p <= 1e-30) {
		out_snr_db = 160.0;
	} else {
		const double eff_sig = std::max(sig_p, 1e-12);
		out_snr_db = 10.0 * std::log10(eff_sig / err_p);
	}
}

void test_snac_metal_parity()
{
	std::printf("[test] MetalSnacDecoderBackend parity + lifecycle\n");
	TempDir tmp("snac");

	const auto snac_mlx = tmp.path / "snac_mlx";
	const auto snac_pt = tmp.path / "snac_pt";
	build_synthetic_snac_checkpoint(snac_mlx, true);
	build_synthetic_snac_checkpoint(snac_pt, false);

	if (g_skip_metal)
		return;

	auto metal_dec = create_metal_snac_decoder_backend();
	CHECK(metal_dec != nullptr);
	if (!metal_dec)
		return;
	CHECK(std::string(metal_dec->name()) == "metal");
	CHECK(!metal_dec->is_ready());

	/* Error paths before init */
	std::string err;
	std::vector<float> tmp_pcm;
	const int32_t one_frame[7] = {0, 1, 2, 3, 4, 5, 6};
	CHECK(metal_dec->decode_frames(one_frame, 1u, tmp_pcm, true, 0u, &err) == -EINVAL);
	CHECK(metal_dec->init((tmp.path / "missing_snac").string(), &err) != 0);

	auto run_layout = [&](const std::filesystem::path &ckpt_dir, const char *label) {
		auto cpu_dec = create_cpu_snac_decoder_backend();
		CHECK(cpu_dec->init(ckpt_dir.string(), &err) == 0);
		CHECK(metal_dec->init(ckpt_dir.string(), &err) == 0);
		CHECK(metal_dec->is_ready());
		CHECK(metal_dec->output_sample_rate() == 24000u);
		CHECK(metal_dec->samples_per_frame() == cpu_dec->samples_per_frame());

		/* Invalid decode_frames args */
		CHECK(metal_dec->decode_frames(nullptr, 1u, tmp_pcm, true, 0u, &err) == -EINVAL);
		CHECK(metal_dec->decode_frames(one_frame, 0u, tmp_pcm, true, 0u, &err) == -EINVAL);
		const int32_t bad_hi[7] = {0, 1, 2, 16, 4, 5, 6};
		const int32_t bad_lo[7] = {0, -1, 2, 3, 4, 5, 6};
		CHECK(metal_dec->decode_frames(bad_hi, 1u, tmp_pcm, true, 0u, &err) == -EINVAL);
		CHECK(metal_dec->decode_frames(bad_lo, 1u, tmp_pcm, true, 0u, &err) == -EINVAL);

		/* Short (1 frame) -> longer (5 frames) -> seeded noise */
		const int32_t frames_5[5 * 7] = {
			0,  1,  2, 3, 4, 5, 6, 7,  8,  9,  10, 11, 12, 13, 15, 14, 13, 12,
			11, 10, 9, 2, 4, 6, 8, 10, 12, 14, 1,  3,  5,  7,  9,  11, 13,
		};

		for (uint32_t nf : {1u, 5u}) {
			struct NoiseMode {
				bool zero;
				uint64_t seed;
			};
			std::vector<float> seeded_prev;
			for (const NoiseMode nm : {NoiseMode{true, 0u}, NoiseMode{false, 0u},
			                           NoiseMode{false, 0x1234567890abcdefull}}) {
				const bool det_noise = nm.zero;
				std::vector<float> cpu_pcm, mtl_pcm;
				CHECK(cpu_dec->decode_frames(frames_5, nf, cpu_pcm, nm.zero,
				                             nm.seed, &err) == 0);
				CHECK(metal_dec->decode_frames(frames_5, nf, mtl_pcm, nm.zero,
				                               nm.seed, &err) == 0);
				if (!nm.zero) {
					/* Different seeds must change the output. */
					if (!seeded_prev.empty())
						CHECK(seeded_prev != mtl_pcm);
					seeded_prev = mtl_pcm;
				}
				CHECK(cpu_pcm.size() == mtl_pcm.size());
				for (float s : mtl_pcm)
					CHECK(std::isfinite(s) && s >= -1.0f && s <= 1.0f);
				double max_abs = 0.0;
				double snr_db = 0.0;
				compute_diff_and_snr(cpu_pcm, mtl_pcm, max_abs, snr_db);
				g_worst_snac_diff = std::max(g_worst_snac_diff, max_abs);
				g_min_snac_snr = std::min(g_min_snac_snr, snr_db);
				std::printf("  [snac:%s nf=%u det=%d seed=%llu] max_abs=%.3e "
				            "snr=%.2f dB\n",
				            label, nf, det_noise ? 1 : 0,
				            static_cast<unsigned long long>(nm.seed), max_abs,
				            snr_db);
				CHECKF(max_abs < 5e-3, "max_abs=%.3e", max_abs);
				CHECKF(snr_db > 55.0, "snr=%.2f", snr_db);
			}
		}
	};

	run_layout(snac_mlx, "mlx");
	run_layout(snac_pt, "pt");

	/* End-to-end OrpheusTtsEngine parity (CPU vs Metal SNAC decoder) */
	const auto orph_dir = tmp.path / "orpheus_tok";
	write_orpheus_tokenizer_files(orph_dir);
	Tokenizer tok;
	CHECK(tok.load_from_hf_json(orph_dir.string(), &err) == 0);

	std::vector<int32_t> stream_tokens;
	for (int f = 0; f < 5; ++f) {
		for (int s = 0; s < 7; ++s)
			stream_tokens.push_back(kOrpheusAudioTokenBase + s * 4096 + ((f + s) % 16));
	}
	stream_tokens.push_back(kOrpheusEndOfSpeechId);

	auto stream_fn = [&](const OrpheusGenParams &, const std::function<void(int32_t)> &on_tok,
	                     bool &, std::string *) -> int {
		for (int32_t t : stream_tokens)
			on_tok(t);
		return 0;
	};

	auto cpu_snac = create_cpu_snac_decoder_backend();
	auto mtl_snac = create_metal_snac_decoder_backend();
	CHECK(cpu_snac->init(snac_mlx.string(), &err) == 0);
	CHECK(mtl_snac->init(snac_mlx.string(), &err) == 0);

	OrpheusTtsConfig ocfg;
	OrpheusTtsEngine cpu_eng;
	OrpheusTtsEngine mtl_eng;
	CHECK(cpu_eng.init_with_token_stream(tok, ocfg, std::move(cpu_snac), stream_fn, "cpu",
	                                     &err) == 0);
	CHECK(mtl_eng.init_with_token_stream(tok, ocfg, std::move(mtl_snac), stream_fn, "metal",
	                                     &err) == 0);
	CHECK(std::string(mtl_eng.backend_name()) == "metal");

	TtsRequest req;
	req.input = "hello";
	req.voice = "tara";
	req.has_seed = true;
	req.seed = 42u;
	TtsResult cpu_res, mtl_res;
	CHECK(cpu_eng.synthesize(req, cpu_res, &err) == 0);
	CHECK(mtl_eng.synthesize(req, mtl_res, &err) == 0);
	CHECK(cpu_res.pcm_24k.size() == mtl_res.pcm_24k.size());
	double e2e_abs = 0.0;
	double e2e_snr = 0.0;
	compute_diff_and_snr(cpu_res.pcm_24k, mtl_res.pcm_24k, e2e_abs, e2e_snr);
	g_worst_snac_diff = std::max(g_worst_snac_diff, e2e_abs);
	g_min_snac_snr = std::min(g_min_snac_snr, e2e_snr);
	std::printf("  [orpheus_e2e] max_abs=%.3e snr=%.2f dB\n", e2e_abs, e2e_snr);
	CHECKF(e2e_abs < 5e-3, "max_abs=%.3e", e2e_abs);
	CHECKF(e2e_snr > 55.0, "snr=%.2f", e2e_snr);
}

void test_kokoro_metal_parity()
{
	std::printf(
		"[test] MetalKokoroBackend parity (PT F32 + MLX 8bit + MLX 4bit) + lifecycle\n");
	TempDir tmp("kokoro");

	const auto pt_dir = tmp.path / "kokoro_pt";
	const auto mlx8_dir = tmp.path / "kokoro_mlx8";
	const auto mlx4_dir = tmp.path / "kokoro_mlx4";
	build_synthetic_kokoro_checkpoint(pt_dir, false, 0u);
	build_synthetic_kokoro_checkpoint(mlx8_dir, true, 8u);
	build_synthetic_kokoro_checkpoint(mlx4_dir, true, 4u);

	if (g_skip_metal)
		return;

	auto metal_kb = create_metal_kokoro_backend();
	CHECK(metal_kb != nullptr);
	if (!metal_kb)
		return;
	CHECK(std::string(metal_kb->name()) == "metal");
	CHECK(!metal_kb->is_ready());

	/* Error path before init */
	std::string err;
	std::vector<float> tmp_pcm;
	const int32_t ids_short[6] = {0, 40, 41, 42, 43, 0};
	const int32_t ids_long[16] = {0, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 0};
	const std::vector<float> style(128u, 0.1f);
	CHECK(metal_kb->synthesize_chunk(ids_short, 6u, style.data(), 1.0f, true, 0u, tmp_pcm,
	                                 &err) == -EINVAL);

	auto run_variant = [&](const std::filesystem::path &dir, const char *label) {
		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(dir.string(), store, &err) == 0);
		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0);

		auto cpu_kb = create_cpu_kokoro_backend();
		CHECK(cpu_kb->init(*store, mc.kokoro, &err) == 0);
		CHECK(metal_kb->init(*store, mc.kokoro, &err) == 0);
		CHECK(metal_kb->is_ready());

		/* Invalid arguments rejected cleanly */
		CHECK(metal_kb->synthesize_chunk(nullptr, 6u, style.data(), 1.0f, true, 0u, tmp_pcm,
		                                 &err) == -EINVAL);
		CHECK(metal_kb->synthesize_chunk(ids_short, 0u, style.data(), 1.0f, true, 0u,
		                                 tmp_pcm, &err) == -EINVAL);
		CHECK(metal_kb->synthesize_chunk(ids_short, 600u, style.data(), 1.0f, true, 0u,
		                                 tmp_pcm, &err) == -EINVAL);
		CHECK(metal_kb->synthesize_chunk(ids_short, 6u, nullptr, 1.0f, true, 0u, tmp_pcm,
		                                 &err) == -EINVAL);
		CHECK(metal_kb->synthesize_chunk(ids_short, 6u, style.data(), 10.0f, true, 0u,
		                                 tmp_pcm, &err) == -EINVAL);
		const int32_t bad_id[3] = {0, 999, 0};
		CHECK(metal_kb->synthesize_chunk(bad_id, 3u, style.data(), 1.0f, true, 0u, tmp_pcm,
		                                 &err) == -EINVAL);

		KokoroVoicePack vp;
		std::string rv;
		CHECK(kokoro_load_voicepack(dir.string(), "af_heart", vp, rv, &err,
		                            2u * mc.kokoro.style_dim) == 0);
		const float *s_row = vp.row_for_phoneme_count(14u);
		CHECK(s_row != nullptr);

		struct Case {
			const int32_t *ids;
			uint32_t n;
			float speed;
			bool det;
			uint64_t seed;
		};
		const Case cases[] = {
			{ids_short, 6u, 1.0f, true, 0u},
			{ids_long, 16u, 1.0f, true, 0u},
			{ids_long, 16u, 1.35f, false, 0u},
			{ids_long, 16u, 1.0f, false, 7u},
			{ids_long, 16u, 1.0f, false, 0xfeedfacecafebeefull},
		};
		std::vector<float> seeded_prev;
		for (const Case &c : cases) {
			std::vector<float> cpu_pcm, mtl_pcm;
			CHECK(cpu_kb->synthesize_chunk(c.ids, c.n, s_row, c.speed, c.det, c.seed,
			                               cpu_pcm, &err) == 0);
			CHECK(metal_kb->synthesize_chunk(c.ids, c.n, s_row, c.speed, c.det, c.seed,
			                                 mtl_pcm, &err) == 0);
			if (!c.det && c.speed == 1.0f) {
				/* Different seeds must change the output. */
				if (!seeded_prev.empty())
					CHECK(seeded_prev != mtl_pcm);
				seeded_prev = mtl_pcm;
			}
			CHECK(cpu_pcm.size() == mtl_pcm.size());
			CHECK(!mtl_pcm.empty());
			for (float s : mtl_pcm)
				CHECK(std::isfinite(s) && s >= -1.0f && s <= 1.0f);

			double max_abs = 0.0;
			double snr_db = 0.0;
			compute_diff_and_snr(cpu_pcm, mtl_pcm, max_abs, snr_db);
			g_worst_kokoro_diff = std::max(g_worst_kokoro_diff, max_abs);
			g_min_kokoro_snr = std::min(g_min_kokoro_snr, snr_db);
			std::printf("  [kokoro:%s T=%u spd=%.2f det=%d seed=%llu] max_abs=%.3e "
			            "snr=%.2f dB\n",
			            label, c.n, c.speed, c.det ? 1 : 0,
			            static_cast<unsigned long long>(c.seed), max_abs, snr_db);
			CHECKF(max_abs < 5e-3, "max_abs=%.3e", max_abs);
			CHECKF(snr_db > 55.0, "snr=%.2f", snr_db);
		}
	};

	run_variant(pt_dir, "pt_f32");
	run_variant(mlx8_dir, "mlx_8bit");
	run_variant(mlx4_dir, "mlx_4bit");

	/*
	 * Regression: production-like generator geometry (hop = 5, upsample [10, 6]). The iSTFT
	 * writes l_audio = 600 * t_aln samples, far beyond the page-rounded size of a scratch
	 * buffer sized in generator frames (120 * t_aln + 1 floats).
	 */
	{
		const auto prod_dir = tmp.path / "kokoro_prod_geom";
		build_synthetic_kokoro_checkpoint(prod_dir, false, 0u, kGeomProd);
		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(prod_dir.string(), store, &err) == 0);
		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0);
		CHECK(mc.kokoro.istftnet.gen_istft_hop_size == 5u);
		CHECK(mc.kokoro.decoder_mid_dim() != mc.kokoro.max_conv_dim);

		auto cpu_kb = create_cpu_kokoro_backend();
		auto mtl_kb = create_metal_kokoro_backend();
		CHECK(cpu_kb->init(*store, mc.kokoro, &err) == 0);
		CHECK(mtl_kb->init(*store, mc.kokoro, &err) == 0);

		KokoroVoicePack vp;
		std::string rv;
		CHECK(kokoro_load_voicepack(prod_dir.string(), "af_heart", vp, rv, &err,
		                            2u * mc.kokoro.style_dim) == 0);
		const float *s_row = vp.row_for_phoneme_count(14u);
		CHECK(s_row != nullptr);

		std::vector<float> seeded_prev;
		for (const auto &mode :
		     {std::pair<bool, uint64_t>{true, 0u}, std::pair<bool, uint64_t>{false, 1u},
		      std::pair<bool, uint64_t>{false, 2u}}) {
			std::vector<float> cpu_pcm, mtl_pcm;
			CHECK(cpu_kb->synthesize_chunk(ids_long, 16u, s_row, 1.0f, mode.first,
			                               mode.second, cpu_pcm, &err) == 0);
			CHECK(mtl_kb->synthesize_chunk(ids_long, 16u, s_row, 1.0f, mode.first,
			                               mode.second, mtl_pcm, &err) == 0);
			CHECK(cpu_pcm.size() == mtl_pcm.size());
			/* Output must be much larger than a frame-sized, page-rounded buffer. */
			CHECKF(mtl_pcm.size() * sizeof(float) > 4u * 16384u, "out bytes=%zu",
			       mtl_pcm.size() * sizeof(float));
			for (float s : mtl_pcm)
				CHECK(std::isfinite(s) && s >= -1.0f && s <= 1.0f);
			double max_abs = 0.0;
			double snr_db = 0.0;
			compute_diff_and_snr(cpu_pcm, mtl_pcm, max_abs, snr_db);
			g_worst_kokoro_diff = std::max(g_worst_kokoro_diff, max_abs);
			g_min_kokoro_snr = std::min(g_min_kokoro_snr, snr_db);
			std::printf("  [kokoro:hop5 out=%zu zero=%d seed=%llu] max_abs=%.3e "
			            "snr=%.2f dB\n",
			            mtl_pcm.size(), mode.first ? 1 : 0,
			            static_cast<unsigned long long>(mode.second), max_abs, snr_db);
			CHECKF(max_abs < 5e-3, "max_abs=%.3e", max_abs);
			CHECKF(snr_db > 55.0, "snr=%.2f", snr_db);
			if (!mode.first) {
				if (!seeded_prev.empty())
					CHECK(seeded_prev != mtl_pcm);
				seeded_prev = mtl_pcm;
			}
		}
	}

	/*
	 * Regression: PLBERT feed-forward pre-GELU activations of +-15..+-150 must stay finite
	 * (fast-math tanh returned NaN for |arg| beyond ~11) and match the CPU reference.
	 */
	for (const float ffn_scale : {10.0f, 60.0f}) {
		const auto big_dir =
			tmp.path / ("kokoro_big_ffn_" + std::to_string(int(ffn_scale)));
		build_synthetic_kokoro_checkpoint(big_dir, false, 0u, kGeomSmall, ffn_scale);
		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(big_dir.string(), store, &err) == 0);
		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0);
		auto cpu_kb = create_cpu_kokoro_backend();
		auto mtl_kb = create_metal_kokoro_backend();
		CHECK(cpu_kb->init(*store, mc.kokoro, &err) == 0);
		CHECK(mtl_kb->init(*store, mc.kokoro, &err) == 0);
		KokoroVoicePack vp;
		std::string rv;
		CHECK(kokoro_load_voicepack(big_dir.string(), "af_heart", vp, rv, &err,
		                            2u * mc.kokoro.style_dim) == 0);
		const float *s_row = vp.row_for_phoneme_count(14u);
		CHECK(s_row != nullptr);
		std::vector<float> cpu_pcm, mtl_pcm;
		CHECK(cpu_kb->synthesize_chunk(ids_long, 16u, s_row, 1.0f, true, 0u, cpu_pcm,
		                               &err) == 0);
		CHECK(mtl_kb->synthesize_chunk(ids_long, 16u, s_row, 1.0f, true, 0u, mtl_pcm,
		                               &err) == 0);
		CHECK(cpu_pcm.size() == mtl_pcm.size());
		CHECK(!mtl_pcm.empty());
		for (float s : cpu_pcm)
			CHECK(std::isfinite(s));
		for (float s : mtl_pcm)
			CHECK(std::isfinite(s) && s >= -1.0f && s <= 1.0f);
		double max_abs = 0.0;
		double snr_db = 0.0;
		compute_diff_and_snr(cpu_pcm, mtl_pcm, max_abs, snr_db);
		g_worst_kokoro_diff = std::max(g_worst_kokoro_diff, max_abs);
		g_min_kokoro_snr = std::min(g_min_kokoro_snr, snr_db);
		std::printf("  [kokoro:big_ffn x%.0f] max_abs=%.3e snr=%.2f dB\n", ffn_scale,
		            max_abs, snr_db);
		CHECKF(max_abs < 5e-3, "max_abs=%.3e", max_abs);
		CHECKF(snr_db > 55.0, "snr=%.2f", snr_db);
	}

	/* Full KokoroTtsEngine end-to-end CPU vs Metal parity */
	{
		std::unique_ptr<ModelStore> store;
		CHECK(open_model_store(mlx4_dir.string(), store, &err) == 0);
		ModelConfig mc{};
		CHECK(store->parse_model_config(mc, &err) == 0);

		KokoroTtsEngine cpu_eng;
		KokoroTtsEngine mtl_eng;
		CHECK(cpu_eng.init(*store, mc.kokoro, create_cpu_kokoro_backend(), &err) == 0);
		CHECK(mtl_eng.init(*store, mc.kokoro, create_metal_kokoro_backend(), &err) == 0);
		CHECK(std::string(mtl_eng.backend_name()) == "metal");

		TtsRequest req;
		req.input = "Hello [[həloʊ]] world!";
		req.voice = "af_heart";
		req.has_seed = true;
		req.seed = 7u;
		TtsResult cpu_res, mtl_res;
		CHECK(cpu_eng.synthesize(req, cpu_res, &err) == 0);
		CHECK(mtl_eng.synthesize(req, mtl_res, &err) == 0);
		CHECK(cpu_res.pcm_24k.size() == mtl_res.pcm_24k.size());
		double e2e_abs = 0.0;
		double e2e_snr = 0.0;
		compute_diff_and_snr(cpu_res.pcm_24k, mtl_res.pcm_24k, e2e_abs, e2e_snr);
		g_worst_kokoro_diff = std::max(g_worst_kokoro_diff, e2e_abs);
		g_min_kokoro_snr = std::min(g_min_kokoro_snr, e2e_snr);
		std::printf("  [kokoro_e2e] max_abs=%.3e snr=%.2f dB\n", e2e_abs, e2e_snr);
		CHECKF(e2e_abs < 5e-3, "max_abs=%.3e", e2e_abs);
		CHECKF(e2e_snr > 55.0, "snr=%.2f", e2e_snr);
	}
}

} /* namespace */

int main()
{
	const char *skip_env = std::getenv("CINDER_TEST_SKIP_METAL");
	g_skip_metal = (skip_env && std::strcmp(skip_env, "1") == 0);

	test_snac_metal_parity();
	test_kokoro_metal_parity();

	if (g_failures == 0) {
		std::printf("test_engine_tts_extra_metal: PASS%s "
		            "(snac: worst max_abs=%.3e min_snr=%.2f dB; "
		            "kokoro: worst max_abs=%.3e min_snr=%.2f dB)\n",
		            g_skip_metal ? " (CPU-only)" : "", g_worst_snac_diff, g_min_snac_snr,
		            g_worst_kokoro_diff, g_min_kokoro_snr);
	} else {
		std::fprintf(stderr, "test_engine_tts_extra_metal: %d failure(s)\n", g_failures);
	}
	return g_failures == 0 ? 0 : 1;
}
