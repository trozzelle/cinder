/*
 * Cinder: tests/test_engine_parakeet_metal.cpp
 *
 * Parity + lifecycle test suite comparing MetalParakeetBackend against the
 * CpuParakeetBackend oracle across:
 *   - 8x dw_striding Conv2d subsampling + pre_out projection (GEMV & GEMM)
 *   - FastConformer encoder layers (FFN1/FFN2 half-step, RelPos MHSA with
 *     pos_bias_u/v and multi-tile online softmax, ConvModule + folded BN, xscaling)
 *   - 2-layer LSTM prediction network + reset_decoder_state() replay
 *   - Joint ReLU network + end-to-end ParakeetEngine text & timestamps parity
 *   - MLX channels-last, PyTorch channels-first, and MLX 4-bit quantized weights
 */
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "modalities/stt/parakeet/parakeet_backend.h"
#include "core/parakeet_config.h"
#include "modalities/stt/parakeet/parakeet_model.h"
#include "modalities/stt/stt_engine.h"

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
		std::string tmpl = std::string("/tmp/cinder_parakeet_mtl_") + tag + "_XXXXXX";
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

SafetensorsEntry make_f32_tensor(const std::string &name, const std::vector<uint64_t> &shape,
                                 const std::vector<float> &vals)
{
	std::vector<uint8_t> bytes(vals.size() * sizeof(float));
	if (!vals.empty())
		std::memcpy(bytes.data(), vals.data(), bytes.size());
	return SafetensorsEntry{name, "F32", shape, std::move(bytes)};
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

void add_mlx_q4_linear(std::vector<SafetensorsEntry> &entries, const std::string &prefix,
                       uint32_t rows, uint32_t cols, const std::vector<float> &mat)
{
	constexpr uint32_t kGs = 32u;
	const uint32_t n_words = cols / 8u;
	const uint32_t n_groups = cols / kGs;
	std::vector<uint32_t> qwords(static_cast<size_t>(rows) * n_words, 0u);
	std::vector<uint16_t> scales(static_cast<size_t>(rows) * n_groups, 0u);
	std::vector<uint16_t> biases(static_cast<size_t>(rows) * n_groups, 0u);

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
			scales[static_cast<size_t>(r) * n_groups + g] = float_to_f16(sc);
			biases[static_cast<size_t>(r) * n_groups + g] = float_to_f16(mn);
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
	std::vector<uint8_t> sb(scales.size() * sizeof(uint16_t));
	std::memcpy(sb.data(), scales.data(), sb.size());
	std::vector<uint8_t> bb(biases.size() * sizeof(uint16_t));
	std::memcpy(bb.data(), biases.data(), bb.size());

	entries.push_back(
		SafetensorsEntry{prefix + ".weight", "U32", {rows, n_words}, std::move(wb)});
	entries.push_back(
		SafetensorsEntry{prefix + ".scales", "F16", {rows, n_groups}, std::move(sb)});
	entries.push_back(
		SafetensorsEntry{prefix + ".biases", "F16", {rows, n_groups}, std::move(bb)});
}

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.15f)
{
	std::vector<float> v(n);
	uint32_t s = seed + 1u;
	for (size_t i = 0u; i < n; ++i) {
		s = s * 1664525u + 1013904223u;
		const float u =
			static_cast<float>(static_cast<int32_t>(s >> 16) - 32768) / 32768.0f;
		v[i] = u * scale;
	}
	return v;
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e9;
	double mx = 0.0;
	for (size_t i = 0u; i < a.size(); ++i) {
		if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
			return 1e9;
		mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	}
	return mx;
}

int argmax(const std::vector<float> &v)
{
	if (v.empty())
		return -1;
	size_t best = 0u;
	for (size_t i = 1u; i < v.size(); ++i) {
		if (v[i] > v[best])
			best = i;
	}
	return static_cast<int>(best);
}

std::string build_vocab_json_array(uint32_t vocab_size)
{
	static const char *kWords[] = {"<unk>", "\xE2\x96\x81hello",    "\xE2\x96\x81world",
	                               ".",     "\xE2\x96\x81parakeet", "!"};
	std::string out = "[";
	for (uint32_t i = 0u; i < vocab_size; ++i) {
		if (i > 0u)
			out += ",";
		if (i < 6u) {
			out += "\"";
			out += kWords[i];
			out += "\"";
		} else {
			out += "\"\xE2\x96\x81tok" + std::to_string(i) + "\"";
		}
	}
	out += "]";
	return out;
}

std::string make_parakeet_config_json(uint32_t feat_in, uint32_t C, uint32_t d_model,
                                      uint32_t n_heads, uint32_t n_layers, uint32_t conv_k,
                                      uint32_t vocab_size, uint32_t pred_hidden,
                                      uint32_t pred_layers, uint32_t joint_hidden,
                                      uint32_t pos_emb_max_len, bool use_bias, bool xscaling,
                                      bool mlx_q4)
{
	std::string qblock;
	if (mlx_q4)
		qblock = R"("quantization": { "bits": 4, "group_size": 32 },)";
	return std::string(R"({
		"target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
		"sample_rate": 16000,
		)") +
	       qblock + R"(
		"preprocessor": {
			"sample_rate": 16000,
			"normalize": "per_feature",
			"window_size": 0.025,
			"window_stride": 0.01,
			"window": "hann",
			"features": )" +
	       std::to_string(feat_in) + R"(,
			"n_fft": 512,
			"log": true,
			"preemph": 0.97,
			"log_zero_guard_value": 5.9604645e-8
		},
		"encoder": {
			"feat_in": )" +
	       std::to_string(feat_in) + R"(,
			"n_layers": )" +
	       std::to_string(n_layers) + R"(,
			"d_model": )" +
	       std::to_string(d_model) + R"(,
			"n_heads": )" +
	       std::to_string(n_heads) + R"(,
			"ff_expansion_factor": 4,
			"subsampling": "dw_striding",
			"subsampling_factor": 8,
			"subsampling_conv_channels": )" +
	       std::to_string(C) + R"(,
			"conv_kernel_size": )" +
	       std::to_string(conv_k) + R"(,
			"conv_norm_type": "batch_norm",
			"self_attention_model": "rel_pos",
			"pos_emb_max_len": )" +
	       std::to_string(pos_emb_max_len) + R"(,
			"use_bias": )" +
	       (use_bias ? "true" : "false") + R"(,
			"xscaling": )" +
	       (xscaling ? "true" : "false") + R"(
		},
		"decoder": {
			"vocab_size": )" +
	       std::to_string(vocab_size) + R"(,
			"blank_as_pad": true,
			"prednet": {
				"pred_hidden": )" +
	       std::to_string(pred_hidden) + R"(,
				"pred_rnn_layers": )" +
	       std::to_string(pred_layers) + R"(
			}
		},
		"joint": {
			"num_classes": )" +
	       std::to_string(vocab_size) + R"(,
			"num_extra_outputs": 5,
			"vocabulary": )" +
	       build_vocab_json_array(vocab_size) + R"(,
			"jointnet": {
				"joint_hidden": )" +
	       std::to_string(joint_hidden) + R"(,
				"encoder_hidden": )" +
	       std::to_string(d_model) + R"(,
				"pred_hidden": )" +
	       std::to_string(pred_hidden) + R"(,
				"activation": "relu"
			}
		},
		"decoding": {
			"durations": [0, 1, 2, 3, 4]
		}
	})";
}

std::vector<SafetensorsEntry> build_synthetic_parakeet_weights(const ParakeetConfig &cfg,
                                                               bool pytorch_layout, bool mlx_q4,
                                                               bool bias_for_e2e)
{
	std::vector<SafetensorsEntry> entries;
	const uint32_t C = cfg.subsampling_conv_channels;
	const uint32_t d = cfg.d_model;
	const uint32_t d_ff = cfg.d_ff();
	const uint32_t K = cfg.conv_kernel_size;
	const uint32_t ph = cfg.pred_hidden;
	const uint32_t jh = cfg.joint_hidden;
	uint32_t seed = 100u;

	auto add_conv2d = [&](const std::string &name, uint32_t out_ch, uint32_t in_ch, uint32_t kh,
	                      uint32_t kw) {
		std::vector<float> w_oihw =
			det_vec(static_cast<size_t>(out_ch) * in_ch * kh * kw, seed++, 0.12f);
		if (!pytorch_layout) {
			std::vector<float> w_ohwi(w_oihw.size(), 0.0f);
			for (uint32_t o = 0u; o < out_ch; ++o) {
				for (uint32_t ic = 0u; ic < in_ch; ++ic) {
					for (uint32_t h = 0u; h < kh; ++h) {
						for (uint32_t w = 0u; w < kw; ++w) {
							const size_t s_i =
								((static_cast<size_t>(o) * in_ch +
							          ic) * kh +
							         h) * kw +
								w;
							const size_t d_i =
								((static_cast<size_t>(o) * kh + h) *
							                 kw +
							         w) * in_ch +
								ic;
							w_ohwi[d_i] = w_oihw[s_i];
						}
					}
				}
			}
			entries.push_back(
				make_f32_tensor(name + ".weight", {out_ch, kh, kw, in_ch}, w_ohwi));
		} else {
			entries.push_back(
				make_f32_tensor(name + ".weight", {out_ch, in_ch, kh, kw}, w_oihw));
		}
		entries.push_back(
			make_f32_tensor(name + ".bias", {out_ch}, det_vec(out_ch, seed++, 0.03f)));
	};

	auto add_lin_2d = [&](const std::string &prefix, uint32_t out_r, uint32_t in_c,
	                      bool add_bias, float scale = 0.1f) {
		const std::vector<float> w =
			det_vec(static_cast<size_t>(out_r) * in_c, seed++, scale);
		if (mlx_q4 && (in_c % 32u) == 0u)
			add_mlx_q4_linear(entries, prefix, out_r, in_c, w);
		else
			entries.push_back(make_f32_tensor(prefix + ".weight", {out_r, in_c}, w));
		if (add_bias)
			entries.push_back(make_f32_tensor(prefix + ".bias", {out_r},
			                                  det_vec(out_r, seed++, 0.02f)));
	};

	add_conv2d("encoder.pre_encode.conv.0", C, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.2", C, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.3", C, C, 1u, 1u);
	add_conv2d("encoder.pre_encode.conv.5", C, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.6", C, C, 1u, 1u);
	add_lin_2d("encoder.pre_encode.out", d, cfg.pre_encode_out_in_dim(), true, 0.08f);

	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		const std::string p = "encoder.layers." + std::to_string(l) + ".";
		auto add_ln = [&](const std::string &sub) {
			std::vector<float> w(d, 1.0f);
			for (uint32_t i = 0u; i < d; ++i)
				w[i] = 0.85f + 0.1f * static_cast<float>(i % 4u);
			entries.push_back(make_f32_tensor(p + sub + ".weight", {d}, w));
			entries.push_back(
				make_f32_tensor(p + sub + ".bias", {d}, det_vec(d, seed++, 0.02f)));
		};

		add_ln("norm_feed_forward1");
		add_lin_2d(p + "feed_forward1.linear1", d_ff, d, cfg.use_bias, 0.08f);
		add_lin_2d(p + "feed_forward1.linear2", d, d_ff, cfg.use_bias, 0.08f);

		add_ln("norm_self_att");
		add_lin_2d(p + "self_attn.linear_q", d, d, cfg.use_bias, 0.08f);
		add_lin_2d(p + "self_attn.linear_k", d, d, cfg.use_bias, 0.08f);
		add_lin_2d(p + "self_attn.linear_v", d, d, cfg.use_bias, 0.08f);
		add_lin_2d(p + "self_attn.linear_pos", d, d, cfg.use_bias, 0.08f);
		add_lin_2d(p + "self_attn.linear_out", d, d, cfg.use_bias, 0.08f);
		entries.push_back(make_f32_tensor(p + "self_attn.pos_bias_u",
		                                  {cfg.n_heads, cfg.head_dim()},
		                                  det_vec(d, seed++, 0.08f)));
		entries.push_back(make_f32_tensor(p + "self_attn.pos_bias_v",
		                                  {cfg.n_heads, cfg.head_dim()},
		                                  det_vec(d, seed++, 0.08f)));

		add_ln("norm_conv");
		std::vector<float> pw1 = det_vec(static_cast<size_t>(2u * d) * d, seed++, 0.08f);
		std::vector<float> dw = det_vec(static_cast<size_t>(d) * K, seed++, 0.12f);
		std::vector<float> pw2 = det_vec(static_cast<size_t>(d) * d, seed++, 0.08f);
		if (!pytorch_layout) {
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv1.weight",
			                                  {2u * d, 1u, d}, pw1));
			entries.push_back(
				make_f32_tensor(p + "conv.depthwise_conv.weight", {d, K, 1u}, dw));
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv2.weight",
			                                  {d, 1u, d}, pw2));
		} else {
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv1.weight",
			                                  {2u * d, d, 1u}, pw1));
			entries.push_back(
				make_f32_tensor(p + "conv.depthwise_conv.weight", {d, 1u, K}, dw));
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv2.weight",
			                                  {d, d, 1u}, pw2));
		}
		if (cfg.use_bias) {
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv1.bias", {2u * d},
			                                  det_vec(2u * d, seed++, 0.02f)));
			entries.push_back(make_f32_tensor(p + "conv.pointwise_conv2.bias", {d},
			                                  det_vec(d, seed++, 0.02f)));
		}

		std::vector<float> bn_w(d), bn_b(d), bn_m(d), bn_v(d);
		for (uint32_t c = 0u; c < d; ++c) {
			bn_w[c] = 0.8f + 0.25f * static_cast<float>((c + 1u) % 4u);
			bn_b[c] = -0.1f + 0.04f * static_cast<float>(c % 5u);
			bn_m[c] = 0.12f * static_cast<float>(static_cast<int>(c % 3u) - 1);
			bn_v[c] = 0.5f + 0.35f * static_cast<float>(c % 4u);
		}
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.weight", {d}, bn_w));
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.bias", {d}, bn_b));
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.running_mean", {d}, bn_m));
		entries.push_back(make_f32_tensor(p + "conv.batch_norm.running_var", {d}, bn_v));

		add_ln("norm_feed_forward2");
		add_lin_2d(p + "feed_forward2.linear1", d_ff, d, cfg.use_bias, 0.08f);
		add_lin_2d(p + "feed_forward2.linear2", d, d_ff, cfg.use_bias, 0.08f);
		add_ln("norm_out");
	}

	/* Prediction network */
	std::vector<float> emb =
		det_vec(static_cast<size_t>(cfg.vocab_size + 1u) * ph, seed++, 0.2f);
	if (cfg.blank_as_pad)
		std::fill(emb.begin() + static_cast<ptrdiff_t>(cfg.vocab_size) * ph, emb.end(),
		          0.0f);
	entries.push_back(
		make_f32_tensor("decoder.prediction.embed.weight", {cfg.vocab_size + 1u, ph}, emb));

	for (uint32_t l = 0u; l < cfg.pred_rnn_layers; ++l) {
		std::vector<float> wx = det_vec(static_cast<size_t>(4u * ph) * ph, seed++, 0.12f);
		std::vector<float> wh = det_vec(static_cast<size_t>(4u * ph) * ph, seed++, 0.12f);
		std::vector<float> b = det_vec(4u * ph, seed++, 0.05f);
		if (!pytorch_layout) {
			const std::string p =
				"decoder.prediction.dec_rnn.lstm." + std::to_string(l) + ".";
			entries.push_back(make_f32_tensor(p + "Wx", {4u * ph, ph}, wx));
			entries.push_back(make_f32_tensor(p + "Wh", {4u * ph, ph}, wh));
			entries.push_back(make_f32_tensor(p + "bias", {4u * ph}, b));
		} else {
			const std::string p = "decoder.prediction.dec_rnn.lstm.";
			const std::string ls = std::to_string(l);
			entries.push_back(
				make_f32_tensor(p + "weight_ih_l" + ls, {4u * ph, ph}, wx));
			entries.push_back(
				make_f32_tensor(p + "weight_hh_l" + ls, {4u * ph, ph}, wh));
			std::vector<float> bih(4u * ph), bhh(4u * ph);
			for (size_t i = 0u; i < 4u * ph; ++i) {
				bih[i] = b[i] * 0.4f;
				bhh[i] = b[i] * 0.6f;
			}
			entries.push_back(make_f32_tensor(p + "bias_ih_l" + ls, {4u * ph}, bih));
			entries.push_back(make_f32_tensor(p + "bias_hh_l" + ls, {4u * ph}, bhh));
		}
	}

	/* Joint network */
	add_lin_2d("joint.enc", jh, d, true, bias_for_e2e ? 0.25f : 0.12f);
	add_lin_2d("joint.pred", jh, ph, true, bias_for_e2e ? 0.25f : 0.12f);
	const uint32_t jout = cfg.joint_out_dim();
	entries.push_back(make_f32_tensor(
		"joint.joint_net.2.weight", {jout, jh},
		det_vec(static_cast<size_t>(jout) * jh, seed++, bias_for_e2e ? 0.25f : 0.1f)));
	std::vector<float> jbias = det_vec(jout, seed++, 0.02f);
	if (bias_for_e2e) {
		jbias[1] = 1.8f;
		if (cfg.vocab_size > 2u)
			jbias[2] = 1.6f;
		jbias[cfg.blank_id] = 1.75f;
		jbias[cfg.vocab_size + 2u] = 2.5f; /* favor duration=1 */
	}
	entries.push_back(make_f32_tensor("joint.joint_net.2.bias", {jout}, jbias));

	return entries;
}

void run_parity_suite(const std::string &label, bool pytorch_layout, bool mlx_q4, bool use_bias,
                      bool xscaling, uint32_t feat_in, uint32_t C, uint32_t d_model,
                      uint32_t n_heads, uint32_t n_layers, uint32_t conv_k, uint32_t vocab_size,
                      uint32_t pred_hidden, uint32_t pred_layers, uint32_t joint_hidden,
                      uint32_t pos_emb_max_len, uint32_t n_mel_frames,
                      uint32_t second_n_mel_frames = 0u)
{
	TempDir dir(label.c_str());
	const std::string cfg_str = make_parakeet_config_json(
		feat_in, C, d_model, n_heads, n_layers, conv_k, vocab_size, pred_hidden,
		pred_layers, joint_hidden, pos_emb_max_len, use_bias, xscaling, mlx_q4);
	write_text_file(dir.path / "config.json", cfg_str);

	JsonValue root;
	std::string err;
	CHECKF(json_parse(cfg_str, root, &err) == 0, "%s: json_parse: %s", label.c_str(),
	       err.c_str());
	ModelConfig mc{};
	CHECKF(hf_parse_model_config_json(root, mc, &err) == 0, "%s: hf_parse: %s", label.c_str(),
	       err.c_str());

	write_safetensors_file(
		dir.path / "model.safetensors",
		build_synthetic_parakeet_weights(mc.parakeet, pytorch_layout, mlx_q4, false));

	std::unique_ptr<ModelStore> store;
	CHECKF(open_model_store(dir.path.string(), store, &err) == 0, "%s: open_model_store: %s",
	       label.c_str(), err.c_str());

	auto cpu = create_cpu_parakeet_backend();
	CHECK(cpu != nullptr);
	CHECKF(cpu->init(*store, mc.parakeet, &err) == 0, "%s: cpu init: %s", label.c_str(),
	       err.c_str());

	const std::vector<float> mel =
		det_vec(static_cast<size_t>(feat_in) * n_mel_frames, 777u, 0.5f);
	uint32_t cpu_enc_frames = 0u;
	CHECKF(cpu->encode_mel(mel.data(), feat_in, n_mel_frames, cpu_enc_frames, &err) == 0,
	       "%s: cpu encode: %s", label.c_str(), err.c_str());
	CHECK(cpu_enc_frames == mc.parakeet.subsampled_frames(n_mel_frames));

	std::vector<float> cpu_enc;
	CHECK(cpu->debug_copy_encoder_hidden(cpu_enc, &err) == 0);
	CHECK(cpu_enc.size() == static_cast<size_t>(cpu_enc_frames) * d_model);

	const std::vector<int32_t> dec_tokens = {-1, mc.parakeet.blank_id, 1, 2, 0};
	cpu->reset_decoder_state();
	std::vector<std::vector<float>> cpu_preds(dec_tokens.size());
	for (size_t s = 0u; s < dec_tokens.size(); ++s) {
		CHECKF(cpu->predict_step(dec_tokens[s], cpu_preds[s], &err) == 0,
		       "%s: cpu predict %zu: %s", label.c_str(), s, err.c_str());
	}

	const std::vector<uint32_t> test_frames = {0u, cpu_enc_frames / 2u, cpu_enc_frames - 1u};
	std::vector<std::vector<float>> cpu_logits(test_frames.size());
	for (size_t i = 0u; i < test_frames.size(); ++i) {
		const auto &pred = cpu_preds[i % cpu_preds.size()];
		CHECKF(cpu->joint_step(test_frames[i], pred.data(), pred_hidden, cpu_logits[i],
		                       &err) == 0,
		       "%s: cpu joint %zu: %s", label.c_str(), i, err.c_str());
	}

	if (g_skip_metal)
		return;

	auto mtl = create_metal_parakeet_backend();
	if (!mtl) {
		std::printf("%s: skipping Metal checks (no Metal device available)\n",
		            label.c_str());
		return;
	}
	CHECK(std::string(mtl->name()) == "metal");
	CHECKF(mtl->init(*store, mc.parakeet, &err) == 0, "%s: metal init: %s", label.c_str(),
	       err.c_str());

	/* Invalid state & bounds checks before encode_mel */
	{
		std::vector<float> dummy_out;
		uint32_t dummy_frames = 0u;
		std::vector<float> dummy_pred(pred_hidden, 0.0f);
		CHECK(mtl->debug_copy_encoder_hidden(dummy_out, &err) == -EINVAL);
		CHECK(mtl->joint_step(0u, dummy_pred.data(), pred_hidden, dummy_out, &err) ==
		      -EINVAL);
		CHECK(mtl->encode_mel(nullptr, feat_in, n_mel_frames, dummy_frames, &err) ==
		      -EINVAL);
		CHECK(mtl->encode_mel(mel.data(), feat_in + 1u, n_mel_frames, dummy_frames, &err) ==
		      -EINVAL);
		CHECK(mtl->encode_mel(mel.data(), feat_in, 0u, dummy_frames, &err) == -EINVAL);
		CHECK(mtl->encode_mel(mel.data(), feat_in, pos_emb_max_len * 8u + 16u, dummy_frames,
		                      &err) == -EINVAL);
	}

	uint32_t mtl_enc_frames = 0u;
	CHECKF(mtl->encode_mel(mel.data(), feat_in, n_mel_frames, mtl_enc_frames, &err) == 0,
	       "%s: metal encode: %s", label.c_str(), err.c_str());
	CHECK(mtl_enc_frames == cpu_enc_frames);

	std::vector<float> mtl_enc;
	CHECK(mtl->debug_copy_encoder_hidden(mtl_enc, &err) == 0);
	const double enc_diff = max_abs_diff(mtl_enc, cpu_enc);
	CHECKF(enc_diff < 5e-3, "%s: encoder hidden max_abs=%.3e (>= 5e-3)", label.c_str(),
	       enc_diff);

	/* Invalid decoder / joint args after encode_mel */
	{
		std::vector<float> dummy_out;
		std::vector<float> dummy_pred(pred_hidden, 0.0f);
		CHECK(mtl->predict_step(static_cast<int32_t>(vocab_size) + 1, dummy_out, &err) ==
		      -EINVAL);
		CHECK(mtl->joint_step(mtl_enc_frames, dummy_pred.data(), pred_hidden, dummy_out,
		                      &err) == -EINVAL);
		CHECK(mtl->joint_step(0u, nullptr, pred_hidden, dummy_out, &err) == -EINVAL);
		CHECK(mtl->joint_step(0u, dummy_pred.data(), pred_hidden + 1u, dummy_out, &err) ==
		      -EINVAL);
	}

	mtl->reset_decoder_state();
	std::vector<std::vector<float>> mtl_preds(dec_tokens.size());
	for (size_t s = 0u; s < dec_tokens.size(); ++s) {
		CHECKF(mtl->predict_step(dec_tokens[s], mtl_preds[s], &err) == 0,
		       "%s: metal predict %zu: %s", label.c_str(), s, err.c_str());
		const double pdiff = max_abs_diff(mtl_preds[s], cpu_preds[s]);
		CHECKF(pdiff < 5e-3, "%s: predict_step %zu max_abs=%.3e (>= 5e-3)", label.c_str(),
		       s, pdiff);
	}

	for (size_t i = 0u; i < test_frames.size(); ++i) {
		const auto &pred = mtl_preds[i % mtl_preds.size()];
		std::vector<float> mtl_log;
		CHECKF(mtl->joint_step(test_frames[i], pred.data(), pred_hidden, mtl_log, &err) ==
		               0,
		       "%s: metal joint %zu: %s", label.c_str(), i, err.c_str());
		const double jdiff = max_abs_diff(mtl_log, cpu_logits[i]);
		CHECKF(jdiff < 5e-3, "%s: joint_step %zu max_abs=%.3e (>= 5e-3)", label.c_str(), i,
		       jdiff);
		CHECKF(argmax(mtl_log) == argmax(cpu_logits[i]),
		       "%s: joint_step %zu argmax mismatch (%d vs %d)", label.c_str(), i,
		       argmax(mtl_log), argmax(cpu_logits[i]));
	}

	/* reset_decoder_state() deterministic replay */
	mtl->reset_decoder_state();
	for (size_t s = 0u; s < dec_tokens.size(); ++s) {
		std::vector<float> replay_pred;
		CHECK(mtl->predict_step(dec_tokens[s], replay_pred, &err) == 0);
		CHECKF(max_abs_diff(replay_pred, mtl_preds[s]) < 1e-6,
		       "%s: reset_decoder_state replay step %zu diverged", label.c_str(), s);
	}

	/* Second encode_mel on same instance (scratch realloc / buffer reuse) */
	if (second_n_mel_frames > 0u) {
		const std::vector<float> mel2 =
			det_vec(static_cast<size_t>(feat_in) * second_n_mel_frames, 888u, 0.5f);
		uint32_t cpu_f2 = 0u, mtl_f2 = 0u;
		CHECK(cpu->encode_mel(mel2.data(), feat_in, second_n_mel_frames, cpu_f2, &err) ==
		      0);
		CHECK(mtl->encode_mel(mel2.data(), feat_in, second_n_mel_frames, mtl_f2, &err) ==
		      0);
		CHECK(mtl_f2 == cpu_f2);

		std::vector<float> cpu_enc2, mtl_enc2;
		CHECK(cpu->debug_copy_encoder_hidden(cpu_enc2, &err) == 0);
		CHECK(mtl->debug_copy_encoder_hidden(mtl_enc2, &err) == 0);
		const double enc2_diff = max_abs_diff(mtl_enc2, cpu_enc2);
		CHECKF(enc2_diff < 5e-3, "%s: encode2 hidden max_abs=%.3e (>= 5e-3)", label.c_str(),
		       enc2_diff);

		std::vector<float> cpu_j2, mtl_j2;
		CHECK(cpu->joint_step(cpu_f2 - 1u, cpu_preds.back().data(), pred_hidden, cpu_j2,
		                      &err) == 0);
		CHECK(mtl->joint_step(mtl_f2 - 1u, mtl_preds.back().data(), pred_hidden, mtl_j2,
		                      &err) == 0);
		const double j2_diff = max_abs_diff(mtl_j2, cpu_j2);
		CHECKF(j2_diff < 5e-3, "%s: joint2 max_abs=%.3e (>= 5e-3)", label.c_str(), j2_diff);
		CHECKF(argmax(mtl_j2) == argmax(cpu_j2), "%s: joint2 argmax mismatch (%d vs %d)",
		       label.c_str(), argmax(mtl_j2), argmax(cpu_j2));
	}

	/* Repeated init() on the same instance releases and rebuilds all state */
	CHECKF(mtl->init(*store, mc.parakeet, &err) == 0, "%s: metal re-init: %s", label.c_str(),
	       err.c_str());
	uint32_t reinit_frames = 0u;
	CHECKF(mtl->encode_mel(mel.data(), feat_in, n_mel_frames, reinit_frames, &err) == 0,
	       "%s: metal encode after re-init: %s", label.c_str(), err.c_str());
	CHECK(reinit_frames == cpu_enc_frames);
	std::vector<float> reinit_enc;
	CHECK(mtl->debug_copy_encoder_hidden(reinit_enc, &err) == 0);
	CHECKF(max_abs_diff(reinit_enc, cpu_enc) < 5e-3, "%s: re-init encoder hidden diverged",
	       label.c_str());
}

/* Pre-init() error guards and unsupported head_dim rejection. */
void run_lifecycle_checks()
{
	if (g_skip_metal)
		return;
	auto mtl = create_metal_parakeet_backend();
	if (!mtl) {
		std::printf("lifecycle: skipping Metal checks (no Metal device available)\n");
		return;
	}

	std::string err;
	std::vector<float> out;
	uint32_t frames = 0u;
	const std::vector<float> mel(16u * 8u, 0.1f);
	const std::vector<float> pred(4u, 0.0f);
	CHECK(mtl->encode_mel(mel.data(), 16u, 8u, frames, &err) == -EINVAL);
	CHECK(mtl->debug_copy_encoder_hidden(out, &err) == -EINVAL);
	CHECK(mtl->predict_step(0, out, &err) == -EINVAL);
	CHECK(mtl->joint_step(0u, pred.data(), 4u, out, &err) == -EINVAL);

	/* head_dim = 520 > 512 must be rejected by init() */
	TempDir dir("parakeet_metal_headdim");
	const std::string cfg_str = make_parakeet_config_json(16u, 4u, 520u, 1u, 1u, 3u, 6u, 4u, 1u,
	                                                      4u, 128u, false, false, false);
	write_text_file(dir.path / "config.json", cfg_str);
	JsonValue root;
	CHECKF(json_parse(cfg_str, root, &err) == 0, "lifecycle: json_parse: %s", err.c_str());
	ModelConfig mc{};
	CHECKF(hf_parse_model_config_json(root, mc, &err) == 0, "lifecycle: hf_parse: %s",
	       err.c_str());
	write_safetensors_file(dir.path / "model.safetensors",
	                       build_synthetic_parakeet_weights(mc.parakeet, false, false, false));
	std::unique_ptr<ModelStore> store;
	CHECKF(open_model_store(dir.path.string(), store, &err) == 0,
	       "lifecycle: open_model_store: %s", err.c_str());
	CHECK(mtl->init(*store, mc.parakeet, &err) != 0);
	CHECK(mtl->encode_mel(mel.data(), 16u, 8u, frames, &err) == -EINVAL);
}

void run_e2e_engine_parity()
{
	const std::string cfg_str = make_parakeet_config_json(
		/*feat_in=*/32u, /*C=*/8u, /*d_model=*/32u, /*n_heads=*/4u, /*n_layers=*/2u,
		/*conv_k=*/5u, /*vocab_size=*/6u, /*pred_hidden=*/16u, /*pred_layers=*/2u,
		/*joint_hidden=*/16u, /*pos_emb_max_len=*/256u, /*use_bias=*/true,
		/*xscaling=*/true, /*mlx_q4=*/false);
	TempDir dir("e2e");
	write_text_file(dir.path / "config.json", cfg_str);

	JsonValue root;
	std::string err;
	CHECK(json_parse(cfg_str, root, &err) == 0);
	ModelConfig mc{};
	CHECK(hf_parse_model_config_json(root, mc, &err) == 0);

	write_safetensors_file(dir.path / "model.safetensors",
	                       build_synthetic_parakeet_weights(mc.parakeet, false, false, true));

	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(dir.path.string(), store, &err) == 0);

	auto cpu_be = create_cpu_parakeet_backend();
	CHECK(cpu_be->init(*store, mc.parakeet, &err) == 0);
	ParakeetEngine cpu_eng;
	CHECK(cpu_eng.init(std::move(cpu_be), mc.parakeet, &err) == 0);

	std::vector<float> pcm(16000u, 0.0f);
	for (size_t i = 0u; i < pcm.size(); ++i) {
		const double t = static_cast<double>(i) / 16000.0;
		pcm[i] = static_cast<float>(0.30 * std::sin(2.0 * M_PI * 300.0 * t) +
		                            0.15 * std::cos(2.0 * M_PI * 750.0 * t));
	}

	SttRequest req;
	SttResult cpu_res;
	CHECK(cpu_eng.transcribe(pcm.data(), pcm.size(), req, cpu_res, &err) == 0);
	CHECK(cpu_res.decode_tokens > 0u);

	if (g_skip_metal)
		return;

	auto mtl_be = create_metal_parakeet_backend();
	if (!mtl_be)
		return;
	CHECK(mtl_be->init(*store, mc.parakeet, &err) == 0);
	ParakeetEngine mtl_eng;
	CHECK(mtl_eng.init(std::move(mtl_be), mc.parakeet, &err) == 0);
	CHECK(std::string(mtl_eng.backend_name()) == "metal");

	SttResult mtl_res;
	CHECK(mtl_eng.transcribe(pcm.data(), pcm.size(), req, mtl_res, &err) == 0);

	CHECKF(mtl_res.text == cpu_res.text, "e2e text mismatch: '%s' vs '%s'",
	       mtl_res.text.c_str(), cpu_res.text.c_str());
	CHECK(mtl_res.decode_tokens == cpu_res.decode_tokens);
	CHECK(mtl_res.segments.size() == cpu_res.segments.size());
	for (size_t i = 0u; i < std::min(mtl_res.segments.size(), cpu_res.segments.size()); ++i) {
		const auto &ms = mtl_res.segments[i];
		const auto &cs = cpu_res.segments[i];
		CHECKF(ms.text == cs.text, "segment %zu text mismatch: '%s' vs '%s'", i,
		       ms.text.c_str(), cs.text.c_str());
		CHECK(ms.tokens == cs.tokens);
		CHECKF(std::fabs(ms.start_sec - cs.start_sec) < 1e-9,
		       "segment %zu start_sec mismatch: %.6f vs %.6f", i, ms.start_sec,
		       cs.start_sec);
		CHECKF(std::fabs(ms.end_sec - cs.end_sec) < 1e-9,
		       "segment %zu end_sec mismatch: %.6f vs %.6f", i, ms.end_sec, cs.end_sec);
	}
}

} /* namespace */

int main()
{
	const char *skip_env = std::getenv("CINDER_TEST_SKIP_METAL");
	g_skip_metal = (skip_env && std::strcmp(skip_env, "1") == 0);

	/* 1. Tiny MLX layout: T_enc=3 (<8 -> GEMV) -> realloc to T_enc=10 (>=8 -> GEMM) */
	run_parity_suite("tiny_mlx_gemv_gemm", /*pytorch_layout=*/false, /*mlx_q4=*/false,
	                 /*use_bias=*/false, /*xscaling=*/false, /*feat_in=*/16u, /*C=*/4u,
	                 /*d_model=*/8u, /*n_heads=*/2u, /*n_layers=*/2u, /*conv_k=*/3u,
	                 /*vocab_size=*/6u, /*pred_hidden=*/4u, /*pred_layers=*/2u,
	                 /*joint_hidden=*/4u, /*pos_emb_max_len=*/128u, /*n_mel_frames=*/24u,
	                 /*second_n_mel_frames=*/80u);

	/* 2. PyTorch layout + biases + xscaling + 10 layers (CB split) + non-pow2 head count (3) */
	run_parity_suite("pytorch_bias_xscaling", /*pytorch_layout=*/true, /*mlx_q4=*/false,
	                 /*use_bias=*/true, /*xscaling=*/true, /*feat_in=*/32u, /*C=*/16u,
	                 /*d_model=*/48u, /*n_heads=*/3u, /*n_layers=*/10u, /*conv_k=*/9u,
	                 /*vocab_size=*/13u, /*pred_hidden=*/20u, /*pred_layers=*/2u,
	                 /*joint_hidden=*/24u, /*pos_emb_max_len=*/256u, /*n_mel_frames=*/96u,
	                 /*second_n_mel_frames=*/144u);

	/* 3. MLX 4-bit quantized + long sequence T_enc=130 (>128 -> multi-tile RelPos attention) */
	run_parity_suite("mlx_q4_multitile", /*pytorch_layout=*/false, /*mlx_q4=*/true,
	                 /*use_bias=*/false, /*xscaling=*/false, /*feat_in=*/32u, /*C=*/8u,
	                 /*d_model=*/32u, /*n_heads=*/4u, /*n_layers=*/2u, /*conv_k=*/5u,
	                 /*vocab_size=*/8u, /*pred_hidden=*/32u, /*pred_layers=*/2u,
	                 /*joint_hidden=*/32u, /*pos_emb_max_len=*/256u, /*n_mel_frames=*/1040u);

	/* 3b. d_model > 256 (LayerNorm stride loop), head_dim > 128 (multi-accumulator
	 * RelPos attention) and K % 4 != 0 (scalar GEMV fallback: d_model=290 single head, pred_hidden=18) */
	run_parity_suite("wide_unaligned", /*pytorch_layout=*/false, /*mlx_q4=*/false,
	                 /*use_bias=*/true, /*xscaling=*/false, /*feat_in=*/16u, /*C=*/4u,
	                 /*d_model=*/290u, /*n_heads=*/1u, /*n_layers=*/1u, /*conv_k=*/5u,
	                 /*vocab_size=*/6u, /*pred_hidden=*/18u, /*pred_layers=*/2u,
	                 /*joint_hidden=*/10u, /*pos_emb_max_len=*/128u, /*n_mel_frames=*/24u,
	                 /*second_n_mel_frames=*/80u);

	/* 3c. Pre-init guards and head_dim > 512 rejection */
	run_lifecycle_checks();

	/* 4. End-to-end ParakeetEngine text + timestamps parity */
	run_e2e_engine_parity();

	if (g_failures == 0)
		std::printf("test_engine_parakeet_metal: PASS%s\n",
		            g_skip_metal ? " (CPU-only)" : "");
	else
		std::fprintf(stderr, "test_engine_parakeet_metal: %d failure(s)\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
