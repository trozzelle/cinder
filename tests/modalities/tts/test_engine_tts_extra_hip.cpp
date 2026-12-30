/*
 * Cinder: tests/test_engine_tts_extra_hip.cpp
 *
 * Mock-HIP (offline ASan/UBSan) and live-R9700 parity tests for
 * HipSnacDecoderBackend (SNAC 24 kHz) and HipKokoroBackend (Kokoro-82M):
 *   - SNAC MLX (.layers., [O,K,I], weight_g/weight_v) and PyTorch ([O,I,K],
 *     parametrizations.weight.original{0,1}) checkpoints
 *   - Kokoro PyTorch F32 and MLX 8-bit / 4-bit (no quantization block)
 *   - Kernel resolution, launch counts, and decoded scalar/pointer arguments
 *   - Scratch growth & reuse (zero reallocation on smaller/equal shapes)
 *   - Fault injection rollback (hipMalloc, hipModuleGetFunction, hipMemcpyAsync,
 *     hipModuleLaunchKernel) with zero leaks / zero pending async ops
 *   - Live R9700 CPU-vs-HIP numerical parity when an R9700 is attached
 */

#include "formats/hf_config.h"
#include "base/json.h"
#include "modalities/tts/kokoro/kokoro_backend.h"
#include "core/kokoro_config.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "modalities/tts/snac/snac_decoder_backend.h"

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
		std::string tmpl = std::string("/tmp/cinder_tts_extra_hip_") + tag + "_XXXXXX";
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

std::vector<uint8_t> u32_bytes(const std::vector<uint32_t> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(uint32_t));
	if (!v.empty())
		std::memcpy(out.data(), v.data(), out.size());
	return out;
}

void write_safetensors_file(const std::filesystem::path &p,
                            const std::vector<SafetensorsEntry> &entries, bool mlx_meta = false)
{
	std::filesystem::create_directories(p.parent_path());
	JsonValue header = JsonValue::make_object();
	if (mlx_meta) {
		JsonValue meta = JsonValue::make_object();
		meta["format"] = "mlx";
		header["__metadata__"] = std::move(meta);
	}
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
	std::string hjson = json_stringify(header);
	while ((hjson.size() % 8u) != 0u)
		hjson.push_back(' ');
	uint64_t hlen = hjson.size();

	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hlen), 8);
	f.write(hjson.data(), static_cast<std::streamsize>(hjson.size()));
	for (const auto &e : entries)
		f.write(reinterpret_cast<const char *>(e.bytes.data()),
		        static_cast<std::streamsize>(e.bytes.size()));
}

std::vector<float> det_vec(size_t n, uint32_t seed, float scale)
{
	std::vector<float> v(n);
	uint32_t x = seed * 747796405u + 2891336453u;
	for (size_t i = 0u; i < n; ++i) {
		x = x * 1664525u + 1013904223u;
		const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
		v[i] = u * scale;
	}
	return v;
}

std::vector<float> det_pos_vec(size_t n, uint32_t seed, float lo, float hi)
{
	std::vector<float> v(n);
	uint32_t x = seed * 747796405u + 2891336453u;
	for (size_t i = 0u; i < n; ++i) {
		x = x * 1664525u + 1013904223u;
		const float u = static_cast<float>(x & 0xFFFFu) / 65535.0f;
		v[i] = lo + (hi - lo) * u;
	}
	return v;
}

void pack_mlx_affine_matrix(const std::vector<float> &w, uint32_t rows, uint32_t cols,
                            uint32_t bits, uint32_t group_size, std::vector<uint32_t> &qwords,
                            std::vector<float> &scales, std::vector<float> &biases)
{
	const uint32_t ng = cols / group_size;
	const uint32_t elems_per_word = 32u / bits;
	const uint32_t words_per_row = cols / elems_per_word;
	const uint32_t qmax = (1u << bits) - 1u;

	qwords.assign(static_cast<size_t>(rows) * words_per_row, 0u);
	scales.resize(static_cast<size_t>(rows) * ng);
	biases.resize(static_cast<size_t>(rows) * ng);

	for (uint32_t r = 0u; r < rows; ++r) {
		for (uint32_t g = 0u; g < ng; ++g) {
			float mn = w[static_cast<size_t>(r) * cols + g * group_size];
			float mx = mn;
			for (uint32_t k = 1u; k < group_size; ++k) {
				const float v =
					w[static_cast<size_t>(r) * cols + g * group_size + k];
				mn = std::min(mn, v);
				mx = std::max(mx, v);
			}
			const float sc = std::max((mx - mn) / static_cast<float>(qmax), 1e-6f);
			scales[static_cast<size_t>(r) * ng + g] = sc;
			biases[static_cast<size_t>(r) * ng + g] = mn;
			for (uint32_t k = 0u; k < group_size; ++k) {
				const uint32_t c = g * group_size + k;
				const float v = w[static_cast<size_t>(r) * cols + c];
				const uint32_t q = static_cast<uint32_t>(std::clamp<long>(
					std::lround((v - mn) / sc), 0L, static_cast<long>(qmax)));
				const uint32_t widx = c / elems_per_word;
				const uint32_t sh = (c % elems_per_word) * bits;
				qwords[static_cast<size_t>(r) * words_per_row + widx] |= (q << sh);
			}
		}
	}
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
			const std::string rm = bm + std::to_string(3u + r) + ".block.layers.";
			const std::string rp = bp + std::to_string(3u + r) + ".block.";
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

	write_safetensors_file(dir / "model.safetensors", entries, mlx_layout);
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
	int32_t id = 20;
	for (char c = 'a'; c <= 'z'; ++c) {
		std::string s(1u, c);
		v[s] = static_cast<int64_t>(id++);
	}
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

void build_synthetic_kokoro_checkpoint(const std::filesystem::path &dir, bool mlx,
                                       uint32_t quant_bits)
{
	const uint32_t emb_sz = 64u;
	const uint32_t bert_h = 64u;
	const uint32_t bert_heads = 4u;
	const uint32_t bert_inter = 128u;
	const uint32_t hidden_dim = 64u;
	const uint32_t style_dim = 64u;
	/* Upstream ratio: the text/predictor width (max_conv_dim) is not the decoder width. */
	const uint32_t max_conv_dim = 48u;
	const uint32_t dec_dim = 2u * hidden_dim;
	const uint32_t dim_in = 16u;
	const uint32_t up_init = 32u;
	const uint32_t gs = 64u;

	write_text_file(dir / "config.json",
	                json_stringify(make_kokoro_config_json(emb_sz, bert_h, bert_heads,
	                                                       bert_inter, hidden_dim, style_dim,
	                                                       max_conv_dim, dim_in, up_init)));

	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 300u;

	auto add_mat = [&](const std::string &prefix, uint32_t rows, uint32_t cols) {
		const std::vector<float> w =
			det_vec(static_cast<size_t>(rows) * cols, ++seed, 0.08f);
		if (quant_bits > 0u && (cols % gs) == 0u) {
			std::vector<uint32_t> qw;
			std::vector<float> sc;
			std::vector<float> bi;
			pack_mlx_affine_matrix(w, rows, cols, quant_bits, gs, qw, sc, bi);
			const uint32_t words_per_row = cols / (32u / quant_bits);
			entries.push_back(SafetensorsEntry{
				prefix + ".weight", "U32", {rows, words_per_row}, u32_bytes(qw)});
			entries.push_back(SafetensorsEntry{
				prefix + ".scales", "F32", {rows, cols / gs}, f32_bytes(sc)});
			entries.push_back(SafetensorsEntry{
				prefix + ".biases", "F32", {rows, cols / gs}, f32_bytes(bi)});
		} else {
			entries.push_back(SafetensorsEntry{
				prefix + ".weight", "F32", {rows, cols}, f32_bytes(w)});
		}
	};
	auto add_linear = [&](const std::string &prefix, uint32_t out_d, uint32_t in_d) {
		add_mat(prefix, out_d, in_d);
		entries.push_back(SafetensorsEntry{prefix + ".bias",
		                                   "F32",
		                                   {out_d},
		                                   f32_bytes(det_vec(out_d, ++seed, 0.02f))});
	};
	auto add_ln = [&](const std::string &prefix, uint32_t dim, bool gamma_beta_pt) {
		const std::string wname =
			(!mlx && gamma_beta_pt) ? (prefix + ".gamma") : (prefix + ".weight");
		const std::string bname =
			(!mlx && gamma_beta_pt) ? (prefix + ".beta") : (prefix + ".bias");
		entries.push_back(SafetensorsEntry{
			wname, "F32", {dim}, f32_bytes(det_pos_vec(dim, ++seed, 0.8f, 1.2f))});
		entries.push_back(SafetensorsEntry{
			bname, "F32", {dim}, f32_bytes(det_vec(dim, ++seed, 0.02f))});
	};
	auto add_conv = [&](const std::string &prefix, uint32_t d0, uint32_t chan, uint32_t k,
	                    bool wn, bool bias) {
		std::vector<float> v = det_vec(static_cast<size_t>(d0) * chan * k, ++seed, 0.06f);
		std::vector<uint64_t> shp = {d0, chan, k};
		if (mlx) {
			shp = {d0, k, chan};
			std::vector<float> tr(v.size());
			for (uint32_t o = 0u; o < d0; ++o)
				for (uint32_t kk = 0u; kk < k; ++kk)
					for (uint32_t c = 0u; c < chan; ++c)
						tr[static_cast<size_t>(o) * k * chan + kk * chan +
						   c] = v[static_cast<size_t>(o) * chan * k +
						          c * k + kk];
			v = std::move(tr);
		}
		if (wn) {
			entries.push_back(
				SafetensorsEntry{prefix + ".weight_g",
			                         "F32",
			                         {d0, 1u, 1u},
			                         f32_bytes(det_pos_vec(d0, ++seed, 0.4f, 0.9f))});
			entries.push_back(
				SafetensorsEntry{prefix + ".weight_v", "F32", shp, f32_bytes(v)});
		} else {
			entries.push_back(
				SafetensorsEntry{prefix + ".weight", "F32", shp, f32_bytes(v)});
		}
		if (bias)
			entries.push_back(SafetensorsEntry{prefix + ".bias",
			                                   "F32",
			                                   {d0},
			                                   f32_bytes(det_vec(d0, ++seed, 0.02f))});
	};
	auto add_conv_t = [&](const std::string &prefix, uint32_t d0, uint32_t chan, uint32_t k,
	                      uint32_t bias_len) {
		std::vector<float> v = det_vec(static_cast<size_t>(d0) * chan * k, ++seed, 0.06f);
		std::vector<uint64_t> shp = {d0, chan, k};
		if (mlx) {
			shp = {d0, k, chan};
			std::vector<float> tr(v.size());
			for (uint32_t o = 0u; o < d0; ++o)
				for (uint32_t kk = 0u; kk < k; ++kk)
					for (uint32_t c = 0u; c < chan; ++c)
						tr[static_cast<size_t>(o) * k * chan + kk * chan +
						   c] = v[static_cast<size_t>(o) * chan * k +
						          c * k + kk];
			v = std::move(tr);
		}
		entries.push_back(SafetensorsEntry{prefix + ".weight_g",
		                                   "F32",
		                                   {d0, 1u, 1u},
		                                   f32_bytes(det_pos_vec(d0, ++seed, 0.4f, 0.9f))});
		entries.push_back(SafetensorsEntry{prefix + ".weight_v", "F32", shp, f32_bytes(v)});
		entries.push_back(SafetensorsEntry{prefix + ".bias",
		                                   "F32",
		                                   {bias_len},
		                                   f32_bytes(det_vec(bias_len, ++seed, 0.02f))});
	};
	auto add_bilstm = [&](const std::string &prefix, uint32_t in_d, uint32_t h_half) {
		const uint32_t g4 = 4u * h_half;
		if (!mlx) {
			for (const char *suf : {"_l0", "_l0_reverse"}) {
				entries.push_back(SafetensorsEntry{
					prefix + ".weight_ih" + suf,
					"F32",
					{g4, in_d},
					f32_bytes(det_vec(g4 * in_d, ++seed, 0.05f))});
				entries.push_back(SafetensorsEntry{
					prefix + ".weight_hh" + suf,
					"F32",
					{g4, h_half},
					f32_bytes(det_vec(g4 * h_half, ++seed, 0.05f))});
				entries.push_back(
					SafetensorsEntry{prefix + ".bias_ih" + suf,
				                         "F32",
				                         {g4},
				                         f32_bytes(det_vec(g4, ++seed, 0.01f))});
				entries.push_back(
					SafetensorsEntry{prefix + ".bias_hh" + suf,
				                         "F32",
				                         {g4},
				                         f32_bytes(det_vec(g4, ++seed, 0.01f))});
			}
		} else {
			for (const char *suf : {"_forward", "_backward"}) {
				entries.push_back(SafetensorsEntry{
					prefix + ".Wx" + suf,
					"F32",
					{g4, in_d},
					f32_bytes(det_vec(g4 * in_d, ++seed, 0.05f))});
				entries.push_back(SafetensorsEntry{
					prefix + ".Wh" + suf,
					"F32",
					{g4, h_half},
					f32_bytes(det_vec(g4 * h_half, ++seed, 0.05f))});
				entries.push_back(
					SafetensorsEntry{prefix + ".bias" + suf,
				                         "F32",
				                         {g4},
				                         f32_bytes(det_vec(g4, ++seed, 0.02f))});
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
	add_adain_blk("decoder.encode", hidden_dim + 2u, dec_dim, false);
	for (uint32_t b = 0u; b < 3u; ++b)
		add_adain_blk("decoder.decode." + std::to_string(b), dec_dim + dim_in + 2u, dec_dim,
		              false);
	add_adain_blk("decoder.decode.3", dec_dim + dim_in + 2u, up_init, true);

	add_linear("decoder.generator.m_source.l_linear", 1u, 9u);
	const uint32_t u_rates[2] = {4u, 2u};
	const uint32_t u_kerns[2] = {8u, 4u};
	const uint32_t rb_kerns[2] = {3u, 5u};
	const uint32_t har_ch = 10u;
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

	write_safetensors_file(dir / "kokoro-v1_0.safetensors", entries, mlx);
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

void register_extra_tts_signatures(const MockCtx &mc)
{
	struct SigSpec {
		const char *name;
		const char *sig;
	};
	static const SigSpec kSigs[] = {
		{"layernorm_rows_f32", "ppppuuf"},
		{"bidir_gqa_attention_f32", "ppppuuuufu"},
		{"tts_gemm_f32", "ppppuuuuu"},
		{"tts_transpose_f32", "ppuu"},
		{"tts_extra_gelu_new_f32", "ppQ"},
		{"tts_layernorm_f32", "ppppuuf"},
		{"tts_extra_conv1d_f32", "ppppuuuuuuuuuu"},
		{"tts_extra_conv_transpose1d_f32", "ppppuuuuuuuu"},
		{"tts_extra_snake1d_f32", "pppuuu"},
		{"tts_extra_leaky_relu_f32", "ppQf"},
		{"tts_extra_tanh_f32", "ppQ"},
		{"tts_extra_snac_vq_embed_f32", "pppppppuu"},
		{"tts_extra_repeat_add_f32", "ppuuuu"},
		{"tts_extra_snac_noise_add_f32", "pppuu"},
		{"tts_extra_kokoro_bert_embed_f32", "pppppuu"},
		{"tts_extra_embed_ct_f32", "pppuu"},
		{"tts_extra_kokoro_bilstm_f32", "pppppuu"},
		{"tts_extra_adaln_ct_f32", "ppuuf"},
		{"tts_extra_adain1d_ct_f32", "pppuuf"},
		{"tts_extra_concat_style_f32", "pppuuu"},
		{"tts_extra_kokoro_align_gather_f32", "pppppuuu"},
		{"tts_extra_upsample_2x_f32", "ppuu"},
		{"tts_extra_add_scale_f32", "pppQf"},
		{"tts_extra_reflect_pad_left1_f32", "ppuu"},
		{"tts_extra_add_ct_prefix_f32", "ppuuuu"},
		{"tts_extra_accum_scale_f32", "ppQfu"},
		{"tts_extra_kokoro_sine_phase_f32", "ppuuu"},
		{"tts_extra_kokoro_sinegen_f32", "ppppppuuuu"},
		{"tts_extra_kokoro_stft_f32", "ppppuuuu"},
		{"tts_extra_kokoro_istft_ola_f32", "ppuuuu"},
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

/* Byte size of the newest logged device allocation at `ptr` (0 when unknown). */
size_t alloc_bytes_for(const mock_hip_state *s, unsigned long long ptr)
{
	for (int i = std::min(s->alloc_log_count, MOCK_HIP_ALLOC_LOG_CAP) - 1; i >= 0; --i) {
		if (reinterpret_cast<unsigned long long>(s->alloc_log[i].ptr) == ptr)
			return s->alloc_log[i].bytes;
	}
	return 0u;
}

std::vector<float> read_host_floats(unsigned long long ptr, size_t n)
{
	std::vector<float> v(n);
	std::memcpy(v.data(), reinterpret_cast<const void *>(ptr), n * sizeof(float));
	return v;
}

bool floats_equal(const std::vector<float> &a, const std::vector<float> &b)
{
	return a.size() == b.size() &&
	       std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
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

void run_mock_snac(const MockCtx &mc, const std::filesystem::path &ckpt_dir, const char *label)
{
	std::printf("[mock] HipSnacDecoderBackend (%s)\n", label);
	mc.reset_state();
	mock_hip_state *s = mc.get_state();
	std::string err;

	auto be = create_hip_snac_decoder_backend();
	REQUIRE(be != nullptr);
	CHECK(std::strcmp(be->name(), "hip") == 0);
	CHECK(!be->is_ready());

	std::vector<float> pcm;
	const std::vector<int32_t> frames = {
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
	};
	CHECK_EQ(be->decode_frames(frames.data(), 2u, pcm, true, 0u, &err), -EINVAL);

	REQUIRE(be->init(ckpt_dir.string(), &err) == 0);
	CHECK(be->is_ready());
	CHECK_EQ(be->output_sample_rate(), 24000u);
	CHECK_EQ(be->samples_per_frame(), 256u);
	CHECK_EQ(s->module_load_count, 1);
	CHECK(s->active_allocs > 0);
	CHECK(s->h2d_memcpy_count > 0);

	const char *snac_kernels[] = {
		"tts_extra_snac_vq_embed_f32",
		"tts_extra_conv1d_f32",
		"tts_extra_conv_transpose1d_f32",
		"tts_extra_repeat_add_f32",
		"tts_extra_snake1d_f32",
		"tts_extra_snac_noise_add_f32",
		"tts_extra_tanh_f32",
	};
	for (const char *kn : snac_kernels)
		CHECK(function_resolved(mc, kn));

	/* 1. Deterministic noise path */
	s->launch_log_count = 0;
	REQUIRE(be->decode_frames(frames.data(), 2u, pcm, true, 0u, &err) == 0);
	CHECK_EQ(pcm.size(), 512u);
	CHECK_EQ(s->pending_async_ops, 0);

	const auto vq_l = find_launches(s, "tts_extra_snac_vq_embed_f32");
	const auto rep_l = find_launches(s, "tts_extra_repeat_add_f32");
	const auto snk_l = find_launches(s, "tts_extra_snake1d_f32");
	const auto ct_l = find_launches(s, "tts_extra_conv_transpose1d_f32");
	const auto ns_l = find_launches(s, "tts_extra_snac_noise_add_f32");
	const auto th_l = find_launches(s, "tts_extra_tanh_f32");
	REQUIRE(vq_l.size() == 1u);
	CHECK_EQ(vq_l[0]->args[7], 2u); /* n_frames */
	CHECK_EQ(vq_l[0]->args[8], 4u); /* cb_dim */
	REQUIRE(rep_l.size() == 3u);
	CHECK_EQ(rep_l[0]->args[5], 1u); /* clear_dst = 1 on lvl 0 */
	CHECK_EQ(rep_l[1]->args[5], 0u);
	CHECK_EQ(rep_l[2]->args[5], 0u);
	CHECK_EQ(snk_l.size(), 29u); /* 4 * (1 + 3*2) + 1 */
	for (const auto *rec : snk_l)
		CHECK_EQ(rec->args[5], 0u); /* SNAC snake mode = 0 */
	CHECK_EQ(ct_l.size(), 4u);
	CHECK_EQ(ns_l.size(), 0u); /* deterministic_noise = true */
	REQUIRE(th_l.size() == 1u);
	CHECK_EQ(th_l[0]->args[2], 512u);

	/* 2. Stochastic noise path */
	s->launch_log_count = 0;
	REQUIRE(be->decode_frames(frames.data(), 2u, pcm, false, 0u, &err) == 0);
	CHECK_EQ(pcm.size(), 512u);
	CHECK_EQ(find_launches(s, "tts_extra_snac_noise_add_f32").size(), 4u);

	/* 2b. Noise follows noise_seed: same seed repeats, a different seed differs. */
	auto snac_noise = [&](uint64_t seed) {
		s->launch_log_count = 0;
		CHECK(be->decode_frames(frames.data(), 2u, pcm, false, seed, &err) == 0);
		const auto n = find_launches(s, "tts_extra_snac_noise_add_f32");
		if (n.size() != 4u) {
			g_failures++;
			return std::vector<float>();
		}
		return read_host_floats(n[0]->args[2], 16u);
	};
	const auto sn_a = snac_noise(7u);
	const auto sn_b = snac_noise(7u);
	const auto sn_c = snac_noise(8u);
	CHECK(floats_equal(sn_a, sn_b));
	CHECK(!floats_equal(sn_a, sn_c));

	/* 3. Invalid inputs */
	CHECK_EQ(be->decode_frames(nullptr, 1u, pcm, true, 0u, &err), -EINVAL);
	CHECK_EQ(be->decode_frames(frames.data(), 0u, pcm, true, 0u, &err), -EINVAL);
	CHECK_EQ(be->decode_frames(frames.data(), std::numeric_limits<uint32_t>::max() / 256u + 1u,
	                           pcm, true, 0u, &err),
	         -EINVAL);
	std::vector<int32_t> bad = frames;
	bad[0] = -1;
	CHECK_EQ(be->decode_frames(bad.data(), 2u, pcm, true, 0u, &err), -EINVAL);
	bad[0] = 16;
	CHECK_EQ(be->decode_frames(bad.data(), 2u, pcm, true, 0u, &err), -EINVAL);

	/* 4. Scratch growth & reuse */
	std::vector<int32_t> big_frames(6u * 7u, 1);
	const int m0 = s->malloc_count;
	const int f0 = s->free_count;
	const int a0 = s->active_allocs;
	REQUIRE(be->decode_frames(big_frames.data(), 6u, pcm, false, 0u, &err) == 0);
	CHECK(s->malloc_count > m0);
	CHECK(s->free_count > f0);
	CHECK_EQ(s->active_allocs, a0);
	CHECK_EQ(s->free_while_async_pending, 0);

	const int m_grown = s->malloc_count;
	const int f_grown = s->free_count;
	REQUIRE(be->decode_frames(frames.data(), 2u, pcm, false, 0u, &err) == 0);
	CHECK_EQ(s->malloc_count, m_grown);
	CHECK_EQ(s->free_count, f_grown);

	be.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);
	CHECK_EQ(s->free_while_async_pending, 0);

	/* 5. Fault injection rollback */
	for (int fail_at : {0, 1, 5, 15}) {
		mc.reset_state();
		auto fb = create_hip_snac_decoder_backend();
		s->fail_malloc_after = fail_at;
		CHECK(fb->init(ckpt_dir.string(), &err) != 0);
		s->fail_malloc_after = -1;
		fb.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}
	{
		mc.reset_state();
		auto fb = create_hip_snac_decoder_backend();
		s->fail_get_fn_index = 3;
		CHECK(fb->init(ckpt_dir.string(), &err) != 0);
		s->fail_get_fn_index = -1;
		fb.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}
	{
		mc.reset_state();
		auto fb = create_hip_snac_decoder_backend();
		REQUIRE(fb->init(ckpt_dir.string(), &err) == 0);
		s->fail_malloc_after = 2;
		CHECK(fb->decode_frames(frames.data(), 2u, pcm, true, 0u, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK(pcm.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 4;
		CHECK(fb->decode_frames(frames.data(), 2u, pcm, true, 0u, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(pcm.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		fb.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}
}

void run_mock_kokoro(const MockCtx &mc, const std::filesystem::path &ckpt_dir, const char *label)
{
	std::printf("[mock] HipKokoroBackend (%s)\n", label);
	mc.reset_state();
	mock_hip_state *s = mc.get_state();
	std::string err;

	std::unique_ptr<ModelStore> store;
	if (open_model_store(ckpt_dir.string(), store, &err) != 0) {
		std::fprintf(stderr, "open_model_store(%s) failed: %s\n", label, err.c_str());
		g_failures++;
		return;
	}
	ModelConfig mcfg{};
	if (store->parse_model_config(mcfg, &err) != 0) {
		std::fprintf(stderr, "parse_model_config(%s) failed: %s\n", label, err.c_str());
		g_failures++;
		return;
	}
	REQUIRE(mcfg.arch == ArchKind::Kokoro);

	auto be = create_hip_kokoro_backend();
	REQUIRE(be != nullptr);
	CHECK(std::strcmp(be->name(), "hip") == 0);
	CHECK(!be->is_ready());

	const std::vector<int32_t> ids = {0, 20, 21, 22, 0};
	const std::vector<float> style = det_vec(2u * mcfg.kokoro.style_dim, 901u, 0.2f);
	std::vector<float> pcm;
	CHECK_EQ(be->synthesize_chunk(ids.data(), static_cast<uint32_t>(ids.size()), style.data(),
	                              1.0f, true, 0u, pcm, &err),
	         -EINVAL);

	if (be->init(*store, mcfg.kokoro, &err) != 0) {
		std::fprintf(stderr, "HipKokoroBackend::init(%s) failed: %s\n", label, err.c_str());
		g_failures++;
		return;
	}
	CHECK(be->is_ready());
	CHECK_EQ(s->module_load_count, 1);
	CHECK(s->active_allocs > 0);
	CHECK(s->h2d_memcpy_count > 0);

	const char *kokoro_kernels[] = {
		"layernorm_rows_f32",
		"bidir_gqa_attention_f32",
		"tts_gemm_f32",
		"tts_transpose_f32",
		"tts_extra_gelu_new_f32",
		"tts_layernorm_f32",
		"tts_extra_conv1d_f32",
		"tts_extra_conv_transpose1d_f32",
		"tts_extra_snake1d_f32",
		"tts_extra_leaky_relu_f32",
		"tts_extra_kokoro_bert_embed_f32",
		"tts_extra_embed_ct_f32",
		"tts_extra_kokoro_bilstm_f32",
		"tts_extra_adaln_ct_f32",
		"tts_extra_adain1d_ct_f32",
		"tts_extra_concat_style_f32",
		"tts_extra_kokoro_align_gather_f32",
		"tts_extra_upsample_2x_f32",
		"tts_extra_add_scale_f32",
		"tts_extra_reflect_pad_left1_f32",
		"tts_extra_add_ct_prefix_f32",
		"tts_extra_accum_scale_f32",
		"tts_extra_kokoro_sine_phase_f32",
		"tts_extra_kokoro_sinegen_f32",
		"tts_extra_kokoro_stft_f32",
		"tts_extra_kokoro_istft_ola_f32",
	};
	for (const char *kn : kokoro_kernels)
		CHECK(function_resolved(mc, kn));

	/* 1. Synthesize with deterministic_noise = true */
	s->launch_log_count = 0;
	REQUIRE(be->synthesize_chunk(ids.data(), static_cast<uint32_t>(ids.size()), style.data(),
	                             1.0f, true, 0u, pcm, &err) == 0);
	CHECK(!pcm.empty());
	CHECK_EQ(s->pending_async_ops, 0);

	CHECK_EQ(find_launches(s, "tts_extra_kokoro_bert_embed_f32").size(), 1u);
	CHECK_EQ(find_launches(s, "bidir_gqa_attention_f32").size(),
	         mcfg.kokoro.plbert.num_hidden_layers);
	CHECK_EQ(find_launches(s, "tts_extra_embed_ct_f32").size(), 1u);
	CHECK_EQ(find_launches(s, "tts_extra_kokoro_bilstm_f32").size(), 6u);
	CHECK_EQ(find_launches(s, "tts_extra_adaln_ct_f32").size(), 3u);
	CHECK_EQ(find_launches(s, "tts_extra_kokoro_align_gather_f32").size(), 1u);
	CHECK_EQ(find_launches(s, "tts_extra_reflect_pad_left1_f32").size(), 1u);
	const auto sg_l = find_launches(s, "tts_extra_kokoro_sinegen_f32");
	REQUIRE(sg_l.size() == 1u);
	CHECK_EQ(sg_l[0]->args[4], 0ull); /* noise_9 = nullptr when deterministic */
	CHECK_EQ(find_launches(s, "tts_extra_kokoro_sine_phase_f32").size(), 1u);
	CHECK_EQ(find_launches(s, "tts_extra_kokoro_stft_f32").size(), 1u);
	CHECK_EQ(find_launches(s, "tts_extra_kokoro_istft_ola_f32").size(), 1u);
	{
		/* Style projection scratch covers every AdaIN/AdaLN launch (2 * C floats). */
		const uint32_t dec_dim = mcfg.kokoro.decoder_mid_dim();
		CHECK(dec_dim != mcfg.kokoro.max_conv_dim);
		const uint32_t widest = dec_dim + mcfg.kokoro.dim_in + 2u;
		bool saw_widest = false;
		for (const auto *rec : find_launches(s, "tts_extra_adain1d_ct_f32")) {
			CHECK(alloc_bytes_for(s, rec->args[1]) >=
			      2u * rec->args[3] * sizeof(float));
			saw_widest = saw_widest || rec->args[3] == widest;
		}
		CHECK(saw_widest);
		for (const auto *rec : find_launches(s, "tts_extra_adaln_ct_f32"))
			CHECK(alloc_bytes_for(s, rec->args[1]) >=
			      2u * rec->args[2] * sizeof(float));
		/* PCM scratch holds the full out_len floats. */
		const auto ola = find_launches(s, "tts_extra_kokoro_istft_ola_f32");
		CHECK(alloc_bytes_for(s, ola[0]->args[1]) >= ola[0]->args[5] * sizeof(float));
		CHECK_EQ(pcm.size(), ola[0]->args[5]);
	}
	for (const auto *rec : find_launches(s, "tts_extra_snake1d_f32"))
		CHECK_EQ(rec->args[5], 1u); /* Kokoro snake mode = 1 */

	/* 2. Synthesize with deterministic_noise = false */
	s->launch_log_count = 0;
	REQUIRE(be->synthesize_chunk(ids.data(), static_cast<uint32_t>(ids.size()), style.data(),
	                             1.0f, false, 0u, pcm, &err) == 0);
	const auto sg_stoc = find_launches(s, "tts_extra_kokoro_sinegen_f32");
	REQUIRE(sg_stoc.size() == 1u);
	CHECK(sg_stoc[0]->args[4] != 0ull);

	/* 2b. Noise follows noise_seed: same seed repeats, a different seed differs. */
	auto kokoro_noise = [&](uint64_t seed) {
		s->launch_log_count = 0;
		CHECK(be->synthesize_chunk(ids.data(), static_cast<uint32_t>(ids.size()),
		                           style.data(), 1.0f, false, seed, pcm, &err) == 0);
		const auto sg = find_launches(s, "tts_extra_kokoro_sinegen_f32");
		if (sg.size() != 1u) {
			g_failures++;
			return std::vector<float>();
		}
		return read_host_floats(sg[0]->args[4], 16u);
	};
	const auto kn_a = kokoro_noise(11u);
	const auto kn_b = kokoro_noise(11u);
	const auto kn_c = kokoro_noise(12u);
	CHECK(floats_equal(kn_a, kn_b));
	CHECK(!floats_equal(kn_a, kn_c));

	/* 3. Invalid inputs */
	CHECK_EQ(be->synthesize_chunk(nullptr, 2u, style.data(), 1.0f, true, 0u, pcm, &err),
	         -EINVAL);
	CHECK_EQ(be->synthesize_chunk(ids.data(), 0u, style.data(), 1.0f, true, 0u, pcm, &err),
	         -EINVAL);
	CHECK_EQ(be->synthesize_chunk(ids.data(), 513u, style.data(), 1.0f, true, 0u, pcm, &err),
	         -EINVAL);
	CHECK_EQ(be->synthesize_chunk(ids.data(), 5u, nullptr, 1.0f, true, 0u, pcm, &err), -EINVAL);
	CHECK_EQ(be->synthesize_chunk(ids.data(), 5u, style.data(), 0.1f, true, 0u, pcm, &err),
	         -EINVAL);
	CHECK_EQ(be->synthesize_chunk(ids.data(), 5u, style.data(), 5.0f, true, 0u, pcm, &err),
	         -EINVAL);
	CHECK_EQ(be->synthesize_chunk(ids.data(), 5u, style.data(),
	                              std::numeric_limits<float>::quiet_NaN(), true, 0u, pcm, &err),
	         -EINVAL);
	std::vector<int32_t> bad_ids = ids;
	bad_ids[1] = -1;
	CHECK_EQ(be->synthesize_chunk(bad_ids.data(), 5u, style.data(), 1.0f, true, 0u, pcm, &err),
	         -EINVAL);
	bad_ids[1] = 178;
	CHECK_EQ(be->synthesize_chunk(bad_ids.data(), 5u, style.data(), 1.0f, true, 0u, pcm, &err),
	         -EINVAL);

	/* 4. Scratch growth & reuse */
	std::vector<int32_t> big_ids = {0, 20, 21, 22, 23, 24, 25, 26, 27, 0};
	const int m0 = s->malloc_count;
	const int f0 = s->free_count;
	const int a0 = s->active_allocs;
	REQUIRE(be->synthesize_chunk(big_ids.data(), static_cast<uint32_t>(big_ids.size()),
	                             style.data(), 1.0f, false, 0u, pcm, &err) == 0);
	CHECK(s->malloc_count > m0);
	CHECK(s->free_count > f0);
	CHECK_EQ(s->active_allocs, a0);
	CHECK_EQ(s->free_while_async_pending, 0);

	const int m_grown = s->malloc_count;
	const int f_grown = s->free_count;
	REQUIRE(be->synthesize_chunk(ids.data(), static_cast<uint32_t>(ids.size()), style.data(),
	                             1.0f, false, 0u, pcm, &err) == 0);
	CHECK_EQ(s->malloc_count, m_grown);
	CHECK_EQ(s->free_count, f_grown);

	be.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);
	CHECK_EQ(s->free_while_async_pending, 0);

	/* 5. Fault injection rollback */
	{
		mc.reset_state();
		auto fb = create_hip_kokoro_backend();
		KokoroConfig bad_cfg = mcfg.kokoro;
		bad_cfg.hidden_dim = 0u;
		CHECK_EQ(fb->init(*store, bad_cfg, &err), -EINVAL);
		bad_cfg.hidden_dim = 4096u;
		CHECK_EQ(fb->init(*store, bad_cfg, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);
	}
	for (int fail_at : {0, 1, 10, 40}) {
		mc.reset_state();
		auto fb = create_hip_kokoro_backend();
		s->fail_malloc_after = fail_at;
		CHECK(fb->init(*store, mcfg.kokoro, &err) != 0);
		s->fail_malloc_after = -1;
		fb.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}
	{
		mc.reset_state();
		auto fb = create_hip_kokoro_backend();
		s->fail_get_fn_index = 8;
		CHECK(fb->init(*store, mcfg.kokoro, &err) != 0);
		s->fail_get_fn_index = -1;
		fb.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}
	{
		mc.reset_state();
		auto fb = create_hip_kokoro_backend();
		REQUIRE(fb->init(*store, mcfg.kokoro, &err) == 0);
		s->fail_malloc_after = 3;
		CHECK(fb->synthesize_chunk(ids.data(), 5u, style.data(), 1.0f, true, 0u, pcm,
		                           &err) != 0);
		s->fail_malloc_after = -1;
		CHECK(pcm.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 8;
		CHECK(fb->synthesize_chunk(ids.data(), 5u, style.data(), 1.0f, true, 0u, pcm,
		                           &err) != 0);
		s->fail_launch_after = -1;
		CHECK(pcm.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_memcpy_after = 1;
		CHECK(fb->synthesize_chunk(ids.data(), 5u, style.data(), 1.0f, true, 0u, pcm,
		                           &err) != 0);
		s->fail_memcpy_after = -1;
		CHECK(pcm.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		fb.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}
}

void test_mock(const std::string &mock_path)
{
	MockCtx mc;
	mc.dl = dlopen(mock_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
	REQUIRE(mc.dl != nullptr);
	REQUIRE(load_mock_sym(mc.dl, "mock_hip_get_state", mc.get_state));
	REQUIRE(load_mock_sym(mc.dl, "mock_hip_reset_state", mc.reset_state));
	REQUIRE(load_mock_sym(mc.dl, "mock_hip_function_name", mc.function_name));
	REQUIRE(load_mock_sym(mc.dl, "mock_hip_set_signature", mc.set_signature));
	register_extra_tts_signatures(mc);

	TempDir tmp("mock");
	const auto hsaco = tmp.path / "r9700_ops.hsaco";
	write_dummy_hsaco(hsaco);
	setenv("CINDER_HIP_LIB", mock_path.c_str(), 1);
	setenv("CINDER_HSACO", hsaco.string().c_str(), 1);

	const auto snac_mlx = tmp.path / "snac_mlx";
	const auto snac_pt = tmp.path / "snac_pt";
	build_synthetic_snac_checkpoint(snac_mlx, true);
	build_synthetic_snac_checkpoint(snac_pt, false);
	run_mock_snac(mc, snac_mlx, "mlx");
	run_mock_snac(mc, snac_pt, "pt");

	const auto kokoro_pt = tmp.path / "kokoro_pt";
	const auto kokoro_mlx8 = tmp.path / "kokoro_mlx8";
	const auto kokoro_mlx4 = tmp.path / "kokoro_mlx4";
	build_synthetic_kokoro_checkpoint(kokoro_pt, false, 0u);
	build_synthetic_kokoro_checkpoint(kokoro_mlx8, true, 8u);
	build_synthetic_kokoro_checkpoint(kokoro_mlx4, true, 4u);
	run_mock_kokoro(mc, kokoro_pt, "pt_f32");
	run_mock_kokoro(mc, kokoro_mlx8, "mlx_8bit");
	run_mock_kokoro(mc, kokoro_mlx4, "mlx_4bit");
}

void check_parity(const char *label, const std::vector<float> &got, const std::vector<float> &ref,
                  float tol)
{
	REQUIRE(got.size() == ref.size());
	REQUIRE(!got.empty());
	float max_abs = 0.0f;
	for (size_t i = 0u; i < got.size(); ++i) {
		CHECK(std::isfinite(got[i]));
		CHECK(std::isfinite(ref[i]));
		CHECK(got[i] >= -1.0f && got[i] <= 1.0f);
		max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
	}
	if (max_abs >= tol) {
		std::fprintf(stderr, "FAIL parity [%s]: max_abs=%.6f >= %.6f\n", label, max_abs,
		             tol);
		g_failures++;
	} else {
		std::printf("[parity] %-32s max_abs=%.6f (< %.6f)\n", label, max_abs, tol);
	}
}

bool run_live_snac_case(const std::filesystem::path &dir, const char *label)
{
	std::string err;
	auto cpu = create_cpu_snac_decoder_backend();
	auto hip = create_hip_snac_decoder_backend();
	if (!cpu || !hip) {
		g_failures++;
		return false;
	}

	const int hip_rc = hip->init(dir.string(), &err);
	if (hip_rc == -ENODEV) {
		std::printf("[SKIP] R9700 not attached (%s)\n", err.c_str());
		return false;
	}
	if (hip_rc != 0) {
		std::fprintf(stderr, "FAIL live snac hip->init(%s): %s\n", label, err.c_str());
		g_failures++;
		return true;
	}
	if (cpu->init(dir.string(), &err) != 0) {
		std::fprintf(stderr, "FAIL live snac cpu->init(%s): %s\n", label, err.c_str());
		g_failures++;
		return true;
	}

	const std::vector<int32_t> frames = {
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 2, 4, 6, 8,
	};
	for (bool det : {true, false}) {
		std::vector<float> pcm_cpu, pcm_hip;
		CHECK(cpu->decode_frames(frames.data(), 3u, pcm_cpu, det, 0u, &err) == 0);
		CHECK(hip->decode_frames(frames.data(), 3u, pcm_hip, det, 0u, &err) == 0);
		check_parity((std::string("snac_") + label + (det ? "_det" : "_noise")).c_str(),
		             pcm_hip, pcm_cpu, 5e-4f);
	}
	return true;
}

bool run_live_kokoro_case(const std::filesystem::path &dir, const char *label)
{
	std::string err;
	std::unique_ptr<ModelStore> store;
	if (open_model_store(dir.string(), store, &err) != 0) {
		g_failures++;
		return true;
	}
	ModelConfig mcfg{};
	if (store->parse_model_config(mcfg, &err) != 0) {
		g_failures++;
		return true;
	}

	auto cpu = create_cpu_kokoro_backend();
	auto hip = create_hip_kokoro_backend();
	if (!cpu || !hip) {
		g_failures++;
		return false;
	}

	const int hip_rc = hip->init(*store, mcfg.kokoro, &err);
	if (hip_rc == -ENODEV) {
		std::printf("[SKIP] R9700 not attached (%s)\n", err.c_str());
		return false;
	}
	if (hip_rc != 0) {
		std::fprintf(stderr, "FAIL live kokoro hip->init(%s): %s\n", label, err.c_str());
		g_failures++;
		return true;
	}
	if (cpu->init(*store, mcfg.kokoro, &err) != 0) {
		std::fprintf(stderr, "FAIL live kokoro cpu->init(%s): %s\n", label, err.c_str());
		g_failures++;
		return true;
	}

	const std::vector<int32_t> ids = {0, 20, 21, 22, 23, 0};
	const std::vector<float> style = det_vec(2u * mcfg.kokoro.style_dim, 901u, 0.2f);
	for (bool det : {true, false}) {
		std::vector<float> pcm_cpu, pcm_hip;
		CHECK(cpu->synthesize_chunk(ids.data(), static_cast<uint32_t>(ids.size()),
		                            style.data(), 1.0f, det, 0u, pcm_cpu, &err) == 0);
		CHECK(hip->synthesize_chunk(ids.data(), static_cast<uint32_t>(ids.size()),
		                            style.data(), 1.0f, det, 0u, pcm_hip, &err) == 0);
		check_parity((std::string("kokoro_") + label + (det ? "_det" : "_noise")).c_str(),
		             pcm_hip, pcm_cpu, 5e-3f);
	}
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
			std::fprintf(stderr,
			             "FAIL test_engine_tts_extra_hip --mock (%d failures)\n",
			             g_failures);
			return 1;
		}
		std::printf("[PASS] test_engine_tts_extra_hip --mock: lifecycle, kernels, "
		            "rollback, zero leaks\n");
		return 0;
	}

	TempDir tmp("live");
	const auto snac_mlx = tmp.path / "snac_mlx";
	const auto snac_pt = tmp.path / "snac_pt";
	build_synthetic_snac_checkpoint(snac_mlx, true);
	build_synthetic_snac_checkpoint(snac_pt, false);
	if (!run_live_snac_case(snac_mlx, "mlx"))
		return 0;
	run_live_snac_case(snac_pt, "pt");

	const auto kokoro_pt = tmp.path / "kokoro_pt";
	const auto kokoro_mlx8 = tmp.path / "kokoro_mlx8";
	const auto kokoro_mlx4 = tmp.path / "kokoro_mlx4";
	build_synthetic_kokoro_checkpoint(kokoro_pt, false, 0u);
	build_synthetic_kokoro_checkpoint(kokoro_mlx8, true, 8u);
	build_synthetic_kokoro_checkpoint(kokoro_mlx4, true, 4u);
	run_live_kokoro_case(kokoro_pt, "pt_f32");
	run_live_kokoro_case(kokoro_mlx8, "mlx_8bit");
	run_live_kokoro_case(kokoro_mlx4, "mlx_4bit");

	if (g_failures > 0) {
		std::fprintf(stderr, "FAIL test_engine_tts_extra_hip (%d failures)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_tts_extra_hip: live R9700 HIP-vs-CPU parity passed\n");
	return 0;
}
