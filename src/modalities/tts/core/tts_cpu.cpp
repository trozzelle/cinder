/*
 * Cinder: engine/tts_cpu.cpp
 *
 * Shared ADR 0002 Qwen3-TTS host weight loader (`talker.*` via ModelStore::materialize_bundle()
 * + dequant_weight_row(), `decoder.*` via SafetensorsHfArchive) and exact FP32 CPU reference
 * oracle (`CpuTtsBackend`) for Talker, CodePredictor, and 12 Hz Speech Tokenizer Decoder.
 */
#include "modalities/tts/core/tts_backend.h"

#include "quant/ggml_dequant.h"
#include "formats/hf_config.h"
#include "quant/quant_format.h"
#include "formats/safetensors_hf.h"
#include "formats/weight_materializer.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kCodePredictorMaxTokens = 64u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint32_t tts_cpu_threads()
{
	static const uint32_t n = []() {
		const unsigned hc = std::thread::hardware_concurrency();
		return static_cast<uint32_t>(std::clamp<unsigned>(hc == 0u ? 1u : hc, 1u, 16u));
	}();
	return n;
}

template <class F> void par_for(size_t n, size_t min_per_thread, F &&fn)
{
	if (n == 0u)
		return;
	const size_t nt =
		std::min<size_t>(tts_cpu_threads(), n / std::max<size_t>(min_per_thread, 1u));
	if (nt <= 1u) {
		fn(static_cast<size_t>(0u), n);
		return;
	}
	std::vector<std::thread> th;
	th.reserve(nt - 1u);
	for (size_t t = 1u; t < nt; ++t) {
		const size_t b = n * t / nt;
		const size_t e = n * (t + 1u) / nt;
		th.emplace_back([&fn, b, e]() { fn(b, e); });
	}
	fn(static_cast<size_t>(0u), n / nt);
	for (auto &t : th)
		t.join();
}

inline float gelu_exact(float x)
{
	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

/* ---- ModelStore (talker.*) dequantization helpers ---- */

int load_store_1d(const ModelStore &store, const std::string &name, uint64_t expected_len,
                  bool optional, std::vector<float> &dst, std::string *err)
{
	return load_f32_1d(store, name, static_cast<size_t>(expected_len), dst, optional, err);
}

int load_store_2d(const ModelStore &store, const std::string &name, uint64_t expected_rows,
                  uint64_t expected_cols, bool optional, std::vector<float> &dst, std::string *err)
{
	if (optional && !store.find_tensor(name)) {
		dst.clear();
		return 0;
	}
	return load_f32_2d(store, name, static_cast<size_t>(expected_rows),
	                   static_cast<size_t>(expected_cols), dst, err);
}

[[maybe_unused]] int load_store_3d(const ModelStore &store, const std::string &name, uint64_t d0,
                                   uint64_t d1, uint64_t d2, bool optional, std::vector<float> &dst,
                                   std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing qwen3-tts tensor: " + name);
		return -ENOENT;
	}
	if (tv->ndims != 3u || tv->dims[2] != d0 || tv->dims[1] != d1 || tv->dims[0] != d2) {
		set_err(err, "qwen3-tts 3D tensor " + name + " has unexpected shape");
		return -EINVAL;
	}
	uint64_t rows = 0u;
	if (__builtin_mul_overflow(d0, d1, &rows)) {
		set_err(err, "qwen3-tts 3D tensor " + name + " row count overflow");
		return -EINVAL;
	}
	return materialize_f32_rows(store, *tv, static_cast<size_t>(rows), static_cast<size_t>(d2),
	                            dst, err);
}

int load_store_linear(const ModelStore &store, const std::string &prefix, uint32_t out_dim,
                      uint32_t in_dim, bool bias_required, TtsLinearF32 &dst, std::string *err)
{
	dst = TtsLinearF32();
	dst.out_dim = out_dim;
	dst.in_dim = in_dim;
	int rc = load_store_2d(store, prefix + ".weight", out_dim, in_dim, false, dst.weight, err);
	if (rc != 0)
		return rc;
	return load_store_1d(store, prefix + ".bias", out_dim, !bias_required, dst.bias, err);
}

int load_store_qwen3_layers(const ModelStore &store, const std::string &prefix, uint32_t n_layers,
                            uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads,
                            uint32_t head_dim, uint32_t inter,
                            std::vector<TtsQwen3LayerWeights> &layers, std::string *err)
{
	const uint64_t q_out = static_cast<uint64_t>(n_heads) * head_dim;
	const uint64_t kv_out = static_cast<uint64_t>(n_kv_heads) * head_dim;
	if (q_out > std::numeric_limits<uint32_t>::max() ||
	    kv_out > std::numeric_limits<uint32_t>::max()) {
		set_err(err, "qwen3-tts attention projection width overflow");
		return -EINVAL;
	}
	const uint32_t q_dim = static_cast<uint32_t>(q_out);
	const uint32_t kv_dim = static_cast<uint32_t>(kv_out);

	layers.resize(n_layers);
	for (uint32_t l = 0u; l < n_layers; ++l) {
		const std::string p = prefix + std::to_string(l) + ".";
		TtsQwen3LayerWeights &lw = layers[l];
		int rc = 0;
		if ((rc = load_store_1d(store, p + "input_layernorm.weight", hidden, false,
		                        lw.input_ln, err)) != 0 ||
		    (rc = load_store_1d(store, p + "post_attention_layernorm.weight", hidden, false,
		                        lw.post_attn_ln, err)) != 0 ||
		    (rc = load_store_1d(store, p + "self_attn.q_norm.weight", head_dim, false,
		                        lw.q_norm, err)) != 0 ||
		    (rc = load_store_1d(store, p + "self_attn.k_norm.weight", head_dim, false,
		                        lw.k_norm, err)) != 0 ||
		    (rc = load_store_linear(store, p + "self_attn.q_proj", q_dim, hidden, false,
		                            lw.q_proj, err)) != 0 ||
		    (rc = load_store_linear(store, p + "self_attn.k_proj", kv_dim, hidden, false,
		                            lw.k_proj, err)) != 0 ||
		    (rc = load_store_linear(store, p + "self_attn.v_proj", kv_dim, hidden, false,
		                            lw.v_proj, err)) != 0 ||
		    (rc = load_store_linear(store, p + "self_attn.o_proj", hidden, q_dim, false,
		                            lw.o_proj, err)) != 0 ||
		    (rc = load_store_linear(store, p + "mlp.gate_proj", inter, hidden, false,
		                            lw.gate_proj, err)) != 0 ||
		    (rc = load_store_linear(store, p + "mlp.up_proj", inter, hidden, false,
		                            lw.up_proj, err)) != 0 ||
		    (rc = load_store_linear(store, p + "mlp.down_proj", hidden, inter, false,
		                            lw.down_proj, err)) != 0) {
			return rc;
		}
	}
	return 0;
}

/* ---- SafetensorsHfArchive (decoder.*) loading helpers ---- */

int decode_safetensors_f32(const SafetensorsRawTensor &rt, std::vector<float> &out,
                           std::string *err)
{
	uint64_t nelem64 = 1u;
	for (uint64_t d : rt.shape) {
		if (__builtin_mul_overflow(nelem64, d, &nelem64)) {
			set_err(err, "tensor element count overflow on '" + rt.raw_name + "'");
			return -EINVAL;
		}
	}
	if (nelem64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
		set_err(err, "tensor size overflow on '" + rt.raw_name + "'");
		return -EINVAL;
	}
	const size_t n = static_cast<size_t>(nelem64);
	out.resize(n);

	if (rt.dtype == PlaneDtype::F32) {
		if (rt.nbytes != n * 4u) {
			set_err(err, "F32 byte mismatch on '" + rt.raw_name + "'");
			return -EINVAL;
		}
		if (n > 0u)
			std::memcpy(out.data(), rt.data, n * 4u);
	} else if (rt.dtype == PlaneDtype::F16) {
		if (rt.nbytes != n * 2u) {
			set_err(err, "F16 byte mismatch on '" + rt.raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; ++i)
			out[i] = f16_to_f32(read_u16_le(rt.data + i * 2u));
	} else if (rt.dtype == PlaneDtype::BF16) {
		if (rt.nbytes != n * 2u) {
			set_err(err, "BF16 byte mismatch on '" + rt.raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; ++i)
			out[i] = bf16_to_f32(read_u16_le(rt.data + i * 2u));
	} else {
		set_err(err, "unsupported safetensors dtype on '" + rt.raw_name +
		                     "' (expected F32/F16/BF16)");
		return -ENOTSUP;
	}

	for (float v : out) {
		if (!std::isfinite(v)) {
			set_err(err,
			        "decoder tensor '" + rt.raw_name + "' contains non-finite values");
			out.clear();
			return -EINVAL;
		}
	}
	return 0;
}

const SafetensorsRawTensor *
find_st_tensor(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
               const std::string &name)
{
	auto it = raw.find(name);
	if (it == raw.end())
		return nullptr;
	return &it->second;
}

std::string format_shape(const std::vector<uint64_t> &shape)
{
	std::string s = "[";
	for (size_t i = 0u; i < shape.size(); ++i) {
		if (i > 0u)
			s += ", ";
		s += std::to_string(shape[i]);
	}
	s += "]";
	return s;
}

int load_st_tensor(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                   const std::string &name, const std::vector<uint64_t> &expected_shape,
                   std::vector<float> &out, std::string *err)
{
	out.clear();
	const SafetensorsRawTensor *rt = find_st_tensor(raw, name);
	if (!rt) {
		set_err(err, "missing speech_tokenizer tensor: " + name);
		return -ENOENT;
	}
	if (rt->shape != expected_shape) {
		set_err(err, "speech_tokenizer tensor '" + name + "' has unexpected shape " +
		                     format_shape(rt->shape) + ", expected " +
		                     format_shape(expected_shape));
		return -EINVAL;
	}
	return decode_safetensors_f32(*rt, out, err);
}

int load_st_linear(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                   const std::string &prefix, uint32_t out_dim, uint32_t in_dim, bool bias_required,
                   TtsLinearF32 &dst, std::string *err)
{
	dst = TtsLinearF32();
	dst.out_dim = out_dim;
	dst.in_dim = in_dim;
	int rc = load_st_tensor(raw, prefix + ".weight", {out_dim, in_dim}, dst.weight, err);
	if (rc != 0)
		return rc;
	if (bias_required) {
		return load_st_tensor(raw, prefix + ".bias", {out_dim}, dst.bias, err);
	}
	if (find_st_tensor(raw, prefix + ".bias") != nullptr) {
		return load_st_tensor(raw, prefix + ".bias", {out_dim}, dst.bias, err);
	}
	return 0;
}

int load_st_conv1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                   const std::string &prefix, uint32_t out_ch, uint32_t in_ch_per_group,
                   uint32_t ksize, uint32_t stride, uint32_t dilation, uint32_t groups,
                   TtsConv1dF32 &dst, std::string *err)
{
	dst = TtsConv1dF32();
	dst.out_channels = out_ch;
	dst.in_channels = in_ch_per_group;
	dst.kernel_size = ksize;
	dst.stride = stride;
	dst.dilation = dilation;
	dst.groups = groups;
	int rc = load_st_tensor(raw, prefix + ".weight", {out_ch, in_ch_per_group, ksize},
	                        dst.weight, err);
	if (rc != 0)
		return rc;
	return load_st_tensor(raw, prefix + ".bias", {out_ch}, dst.bias, err);
}

int load_st_conv_transpose1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                             const std::string &prefix, uint32_t in_ch, uint32_t out_ch,
                             uint32_t ksize, uint32_t stride, TtsConvTranspose1dF32 &dst,
                             std::string *err)
{
	dst = TtsConvTranspose1dF32();
	dst.in_channels = in_ch;
	dst.out_channels = out_ch;
	dst.kernel_size = ksize;
	dst.stride = stride;
	int rc = load_st_tensor(raw, prefix + ".weight", {in_ch, out_ch, ksize}, dst.weight, err);
	if (rc != 0)
		return rc;
	return load_st_tensor(raw, prefix + ".bias", {out_ch}, dst.bias, err);
}

int load_st_snake(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                  const std::string &prefix, uint32_t channels, TtsSnakeBetaF32 &dst,
                  std::string *err)
{
	dst = TtsSnakeBetaF32();
	int rc = load_st_tensor(raw, prefix + ".alpha", {channels}, dst.alpha, err);
	if (rc != 0)
		return rc;
	return load_st_tensor(raw, prefix + ".beta", {channels}, dst.beta, err);
}

int load_st_codebook(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                     const std::string &prefix, uint32_t codebook_size, uint32_t expected_vq_dim,
                     uint32_t &out_vq_dim, std::vector<float> &out_cb, std::string *err)
{
	out_cb.clear();
	const std::string emb_name = prefix + "._codebook.embedding_sum";
	const SafetensorsRawTensor *emb_rt = find_st_tensor(raw, emb_name);
	if (!emb_rt) {
		set_err(err, "missing speech_tokenizer tensor: " + emb_name);
		return -ENOENT;
	}
	if (emb_rt->shape.size() != 2u || emb_rt->shape[0] != codebook_size ||
	    emb_rt->shape[1] == 0u || emb_rt->shape[1] > std::numeric_limits<uint32_t>::max()) {
		set_err(err, "speech_tokenizer tensor '" + emb_name + "' has unexpected shape " +
		                     format_shape(emb_rt->shape));
		return -EINVAL;
	}
	const uint32_t vq_dim = static_cast<uint32_t>(emb_rt->shape[1]);
	if (expected_vq_dim != 0u && vq_dim != expected_vq_dim) {
		set_err(err, "speech_tokenizer tensor '" + emb_name +
		                     "' vq_dim=" + std::to_string(vq_dim) +
		                     ", expected=" + std::to_string(expected_vq_dim));
		return -EINVAL;
	}

	std::vector<float> emb_sum;
	int rc = decode_safetensors_f32(*emb_rt, emb_sum, err);
	if (rc != 0)
		return rc;

	std::vector<float> usage;
	rc = load_st_tensor(raw, prefix + "._codebook.cluster_usage", {codebook_size}, usage, err);
	if (rc != 0)
		return rc;

	out_vq_dim = vq_dim;
	out_cb.resize(static_cast<size_t>(codebook_size) * vq_dim);
	for (uint32_t k = 0u; k < codebook_size; ++k) {
		const float denom = std::max(usage[k], 1e-5f);
		const float *src_row = emb_sum.data() + static_cast<size_t>(k) * vq_dim;
		float *dst_row = out_cb.data() + static_cast<size_t>(k) * vq_dim;
		for (uint32_t d = 0u; d < vq_dim; ++d) {
			const float v = src_row[d] / denom;
			if (!std::isfinite(v)) {
				set_err(err, "non-finite codebook entry on '" + emb_name + "'");
				out_cb.clear();
				return -EINVAL;
			}
			dst_row[d] = v;
		}
	}
	return 0;
}

int load_st_rvq_out_proj(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                         const std::string &prefix, uint32_t codebook_dim, uint32_t vq_dim,
                         TtsLinearF32 &dst, std::string *err)
{
	dst = TtsLinearF32();
	dst.out_dim = codebook_dim;
	dst.in_dim = vq_dim;
	int rc = load_st_tensor(raw, prefix + ".weight", {codebook_dim, vq_dim, 1u}, dst.weight,
	                        err);
	if (rc != 0)
		return rc;
	if (find_st_tensor(raw, prefix + ".bias") != nullptr) {
		return load_st_tensor(raw, prefix + ".bias", {codebook_dim}, dst.bias, err);
	}
	return 0;
}

int load_speech_decoder_weights(const Qwen3TtsConfig &cfg, TtsSpeechDecoderWeights &out,
                                std::string *err)
{
	out = TtsSpeechDecoderWeights();
	if (cfg.speech_tokenizer_dir.empty()) {
		set_err(err, "Qwen3TtsConfig.speech_tokenizer_dir is empty");
		return -EINVAL;
	}
	const std::string st_path = hf_join_path(cfg.speech_tokenizer_dir, "model.safetensors");
	SafetensorsHfArchive archive;
	int rc = archive.open_weights_only(st_path, err);
	if (rc != 0)
		return rc;

	const auto &raw = archive.raw_tensors();

	/* 1. RVQ codebooks & output projections */
	uint32_t vq_dim = 0u;
	rc = load_st_codebook(raw, "decoder.quantizer.rvq_first.vq.layers.0", cfg.dec_codebook_size,
	                      0u, vq_dim, out.rvq_first_codebook, err);
	if (rc != 0)
		return rc;
	if (vq_dim != cfg.dec_codebook_dim / 2u) {
		set_err(err, "speech_tokenizer rvq_first vq_dim (" + std::to_string(vq_dim) +
		                     ") does not match dec_codebook_dim / 2 (" +
		                     std::to_string(cfg.dec_codebook_dim / 2u) + ")");
		return -EINVAL;
	}
	out.vq_dim = vq_dim;

	if ((rc = load_st_rvq_out_proj(raw, "decoder.quantizer.rvq_first.output_proj",
	                               cfg.dec_codebook_dim, vq_dim, out.rvq_first_out_proj,
	                               err)) != 0) {
		return rc;
	}

	const uint32_t n_rest = cfg.num_code_groups - 1u;
	out.rvq_rest_codebooks.resize(n_rest);
	for (uint32_t g = 0u; g < n_rest; ++g) {
		uint32_t got_vq = 0u;
		const std::string p = "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g);
		rc = load_st_codebook(raw, p, cfg.dec_codebook_size, vq_dim, got_vq,
		                      out.rvq_rest_codebooks[g], err);
		if (rc != 0)
			return rc;
	}
	if ((rc = load_st_rvq_out_proj(raw, "decoder.quantizer.rvq_rest.output_proj",
	                               cfg.dec_codebook_dim, vq_dim, out.rvq_rest_out_proj, err)) !=
	    0) {
		return rc;
	}

	/* 2. Pre-conv */
	if ((rc = load_st_conv1d(raw, "decoder.pre_conv.conv", cfg.dec_latent_dim,
	                         cfg.dec_codebook_dim, 3u, 1u, 1u, 1u, out.pre_conv, err)) != 0) {
		return rc;
	}

	/* 3. Pre-transformer */
	if ((rc = load_st_linear(raw, "decoder.pre_transformer.input_proj", cfg.dec_hidden_size,
	                         cfg.dec_latent_dim, true, out.pre_tf_in_proj, err)) != 0 ||
	    (rc = load_st_linear(raw, "decoder.pre_transformer.output_proj", cfg.dec_latent_dim,
	                         cfg.dec_hidden_size, true, out.pre_tf_out_proj, err)) != 0 ||
	    (rc = load_st_tensor(raw, "decoder.pre_transformer.norm.weight", {cfg.dec_hidden_size},
	                         out.pre_tf_norm, err)) != 0) {
		return rc;
	}

	const uint64_t pt_q64 =
		static_cast<uint64_t>(cfg.dec_num_attention_heads) * cfg.dec_head_dim;
	const uint64_t pt_kv64 =
		static_cast<uint64_t>(cfg.dec_num_key_value_heads) * cfg.dec_head_dim;
	if (pt_q64 > std::numeric_limits<uint32_t>::max() ||
	    pt_kv64 > std::numeric_limits<uint32_t>::max()) {
		set_err(err, "pre_transformer attention projection width overflow");
		return -EINVAL;
	}
	const uint32_t pt_q = static_cast<uint32_t>(pt_q64);
	const uint32_t pt_kv = static_cast<uint32_t>(pt_kv64);

	out.pre_tf_layers.resize(cfg.dec_num_hidden_layers);
	for (uint32_t l = 0u; l < cfg.dec_num_hidden_layers; ++l) {
		const std::string p = "decoder.pre_transformer.layers." + std::to_string(l) + ".";
		TtsQwen3LayerWeights &lw = out.pre_tf_layers[l];
		if ((rc = load_st_tensor(raw, p + "input_layernorm.weight", {cfg.dec_hidden_size},
		                         lw.input_ln, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "post_attention_layernorm.weight",
		                         {cfg.dec_hidden_size}, lw.post_attn_ln, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.q_proj", pt_q, cfg.dec_hidden_size,
		                         false, lw.q_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.k_proj", pt_kv, cfg.dec_hidden_size,
		                         false, lw.k_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.v_proj", pt_kv, cfg.dec_hidden_size,
		                         false, lw.v_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.o_proj", cfg.dec_hidden_size, pt_q,
		                         false, lw.o_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "mlp.gate_proj", cfg.dec_intermediate_size,
		                         cfg.dec_hidden_size, false, lw.gate_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "mlp.up_proj", cfg.dec_intermediate_size,
		                         cfg.dec_hidden_size, false, lw.up_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "mlp.down_proj", cfg.dec_hidden_size,
		                         cfg.dec_intermediate_size, false, lw.down_proj, err)) !=
		            0 ||
		    (rc = load_st_tensor(raw, p + "self_attn_layer_scale.scale",
		                         {cfg.dec_hidden_size}, lw.attn_scale, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "mlp_layer_scale.scale", {cfg.dec_hidden_size},
		                         lw.mlp_scale, err)) != 0) {
			return rc;
		}
	}

	/* 4. Upsample stages (ConvTranspose1d + ConvNeXtBlock) */
	const uint32_t lat = cfg.dec_latent_dim;
	const uint64_t lat4_64 = static_cast<uint64_t>(lat) * 4u;
	if (lat4_64 > std::numeric_limits<uint32_t>::max()) {
		set_err(err, "decoder latent_dim * 4 overflow");
		return -EINVAL;
	}
	const uint32_t lat4 = static_cast<uint32_t>(lat4_64);

	out.upsample.resize(cfg.dec_upsampling_ratios.size());
	for (size_t i = 0u; i < cfg.dec_upsampling_ratios.size(); ++i) {
		const uint32_t factor = cfg.dec_upsampling_ratios[i];
		const std::string p = "decoder.upsample." + std::to_string(i) + ".";
		TtsUpsampleStageWeights &st = out.upsample[i];
		if ((rc = load_st_conv_transpose1d(raw, p + "0.conv", lat, lat, factor, factor,
		                                   st.conv_t, err)) != 0 ||
		    (rc = load_st_conv1d(raw, p + "1.dwconv.conv", lat, 1u, 7u, 1u, 1u, lat,
		                         st.convnext.dwconv, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "1.norm.weight", {lat}, st.convnext.norm_w,
		                         err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "1.norm.bias", {lat}, st.convnext.norm_b, err)) !=
		            0 ||
		    (rc = load_st_linear(raw, p + "1.pwconv1", lat4, lat, true, st.convnext.pwconv1,
		                         err)) != 0 ||
		    (rc = load_st_linear(raw, p + "1.pwconv2", lat, lat4, true, st.convnext.pwconv2,
		                         err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "1.gamma", {lat}, st.convnext.gamma, err)) != 0) {
			return rc;
		}
	}

	/* 5. Decoder blocks (SnakeBeta + ConvTranspose1d + 3 dilated ResUnits) */
	if ((rc = load_st_conv1d(raw, "decoder.decoder.0.conv", cfg.dec_decoder_dim, lat, 7u, 1u,
	                         1u, 1u, out.dec_in_conv, err)) != 0) {
		return rc;
	}

	const size_t n_blocks = cfg.dec_upsample_rates.size();
	out.dec_blocks.resize(n_blocks);
	static constexpr std::array<uint32_t, 3> kResDilations = {1u, 3u, 9u};
	for (size_t b = 0u; b < n_blocks; ++b) {
		const uint32_t c_in = cfg.dec_decoder_dim >> b;
		const uint32_t c_out = c_in >> 1;
		const uint32_t r = cfg.dec_upsample_rates[b];
		const std::string bp = "decoder.decoder." + std::to_string(b + 1u) + ".block.";
		TtsDecoderBlockWeights &blk = out.dec_blocks[b];
		if ((rc = load_st_snake(raw, bp + "0", c_in, blk.snake, err)) != 0 ||
		    (rc = load_st_conv_transpose1d(raw, bp + "1.conv", c_in, c_out, 2u * r, r,
		                                   blk.conv_t, err)) != 0) {
			return rc;
		}
		for (size_t u = 0u; u < 3u; ++u) {
			const uint32_t dil = kResDilations[u];
			const std::string rp = bp + std::to_string(2u + u) + ".";
			TtsDecoderResUnitWeights &ru = blk.res_units[u];
			if ((rc = load_st_snake(raw, rp + "act1", c_out, ru.act1, err)) != 0 ||
			    (rc = load_st_conv1d(raw, rp + "conv1.conv", c_out, c_out, 7u, 1u, dil,
			                         1u, ru.conv1, err)) != 0 ||
			    (rc = load_st_snake(raw, rp + "act2", c_out, ru.act2, err)) != 0 ||
			    (rc = load_st_conv1d(raw, rp + "conv2.conv", c_out, c_out, 1u, 1u, 1u,
			                         1u, ru.conv2, err)) != 0) {
				return rc;
			}
		}
	}

	const uint32_t out_dim = cfg.dec_decoder_dim >> n_blocks;
	if ((rc = load_st_snake(raw, "decoder.decoder." + std::to_string(1u + n_blocks), out_dim,
	                        out.dec_out_snake, err)) != 0 ||
	    (rc = load_st_conv1d(raw, "decoder.decoder." + std::to_string(2u + n_blocks) + ".conv",
	                         1u, out_dim, 7u, 1u, 1u, 1u, out.dec_out_conv, err)) != 0) {
		return rc;
	}
	return 0;
}

/* ---- Exact FP32 CPU ops ---- */

void rmsnorm_vec(const float *x, const float *w, float *y, uint32_t n, float eps)
{
	double ss = 0.0;
	for (uint32_t i = 0u; i < n; ++i) {
		const double v = static_cast<double>(x[i]);
		ss += v * v;
	}
	const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + static_cast<double>(eps));
	for (uint32_t i = 0u; i < n; ++i)
		y[i] = static_cast<float>(static_cast<double>(x[i]) * inv *
		                          static_cast<double>(w[i]));
}

void rmsnorm_rows(const float *x, uint32_t n_rows, uint32_t d, const std::vector<float> &w,
                  float eps, float *y)
{
	const float *wp = w.data();
	par_for(n_rows, 16u, [&](size_t b, size_t e) {
		for (size_t r = b; r < e; ++r)
			rmsnorm_vec(x + r * d, wp, y + r * d, d, eps);
	});
}

void layernorm_channels_to_tc(const float *in_ct, uint32_t C, uint32_t T,
                              const std::vector<float> &w, const std::vector<float> &b, float eps,
                              float *out_tc)
{
	const float *wp = w.data();
	const float *bp = b.data();
	par_for(T, 32u, [&](size_t tb, size_t te) {
		for (size_t t = tb; t < te; ++t) {
			double mean = 0.0;
			for (uint32_t c = 0u; c < C; ++c)
				mean += static_cast<double>(in_ct[static_cast<size_t>(c) * T + t]);
			mean /= static_cast<double>(C);
			double var = 0.0;
			for (uint32_t c = 0u; c < C; ++c) {
				const double diff =
					static_cast<double>(in_ct[static_cast<size_t>(c) * T + t]) -
					mean;
				var += diff * diff;
			}
			var /= static_cast<double>(C);
			const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
			float *yt = out_tc + t * C;
			for (uint32_t c = 0u; c < C; ++c) {
				const double val =
					static_cast<double>(in_ct[static_cast<size_t>(c) * T + t]);
				const double norm = (val - mean) * inv_std;
				yt[c] = static_cast<float>(norm * static_cast<double>(wp[c]) +
				                           static_cast<double>(bp[c]));
			}
		}
	});
}

void linear_rows(const float *x, uint32_t n_rows, const TtsLinearF32 &lin, float *y,
                 bool add_residual = false, const float *scale = nullptr)
{
	const uint32_t out_d = lin.out_dim;
	const uint32_t in_d = lin.in_dim;
	const float *W = lin.weight.data();
	const float *B = lin.bias.empty() ? nullptr : lin.bias.data();
	if (n_rows >= 4u) {
		par_for(n_rows, 4u, [&](size_t b, size_t e) {
			for (size_t r = b; r < e; ++r) {
				const float *xr = x + r * in_d;
				float *yr = y + r * out_d;
				for (uint32_t o = 0u; o < out_d; ++o) {
					const float *wo = W + static_cast<size_t>(o) * in_d;
					float acc = B ? B[o] : 0.0f;
					for (uint32_t i = 0u; i < in_d; ++i)
						acc += xr[i] * wo[i];
					if (scale)
						acc *= scale[o];
					yr[o] = add_residual ? (yr[o] + acc) : acc;
				}
			}
		});
	} else {
		par_for(out_d, 64u, [&](size_t ob, size_t oe) {
			for (uint32_t r = 0u; r < n_rows; ++r) {
				const float *xr = x + static_cast<size_t>(r) * in_d;
				float *yr = y + static_cast<size_t>(r) * out_d;
				for (size_t o = ob; o < oe; ++o) {
					const float *wo = W + o * in_d;
					float acc = B ? B[o] : 0.0f;
					for (uint32_t i = 0u; i < in_d; ++i)
						acc += xr[i] * wo[i];
					if (scale)
						acc *= scale[o];
					yr[o] = add_residual ? (yr[o] + acc) : acc;
				}
			}
		});
	}
}

void apply_rope_vec(float *vec, uint32_t head_dim, uint32_t pos, float theta)
{
	const uint32_t half = head_dim / 2u;
	const double dpos = static_cast<double>(pos);
	const double dtheta = static_cast<double>(theta);
	const double ddim = static_cast<double>(head_dim);
	for (uint32_t i = 0u; i < half; ++i) {
		const double inv_freq = 1.0 / std::pow(dtheta, static_cast<double>(2u * i) / ddim);
		const double ang = dpos * inv_freq;
		const float c = static_cast<float>(std::cos(ang));
		const float s = static_cast<float>(std::sin(ang));
		const uint32_t i0 = i;
		const uint32_t i1 = i + half;
		const float x0 = vec[i0];
		const float x1 = vec[i1];
		vec[i0] = x0 * c - x1 * s;
		vec[i1] = x0 * s + x1 * c;
	}
}

void gqa_causal_f32(const float *Q, const float *K_cache, const float *V_cache, uint32_t n_tokens,
                    uint32_t start_pos, uint32_t kv_len, uint32_t n_heads, uint32_t n_kv_heads,
                    uint32_t head_dim, uint32_t sliding_window, float *O)
{
	const uint32_t q_stride = n_heads * head_dim;
	const uint32_t kv_stride = n_kv_heads * head_dim;
	const uint32_t group_size = n_heads / n_kv_heads;
	const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
	const size_t total_tasks = static_cast<size_t>(n_tokens) * n_heads;

	par_for(total_tasks, 8u, [&](size_t tb, size_t te) {
		std::vector<float> scores(kv_len, 0.0f);
		for (size_t task = tb; task < te; ++task) {
			const uint32_t qi = static_cast<uint32_t>(task / n_heads);
			const uint32_t h = static_cast<uint32_t>(task % n_heads);
			const uint32_t kh = h / group_size;
			const uint32_t q_pos = start_pos + qi;
			uint32_t min_ki = 0u;
			if (sliding_window > 0u)
				min_ki = swa_min_key_pos(q_pos, sliding_window, false);
			const uint32_t max_ki = std::min<uint32_t>(kv_len, q_pos + 1u);
			const float *qh = Q + static_cast<size_t>(qi) * q_stride +
			                  static_cast<size_t>(h) * head_dim;
			float *oh = O + static_cast<size_t>(qi) * q_stride +
			            static_cast<size_t>(h) * head_dim;
			if (min_ki >= max_ki) {
				std::fill(oh, oh + head_dim, 0.0f);
				continue;
			}

			float max_s = -std::numeric_limits<float>::infinity();
			for (uint32_t ki = min_ki; ki < max_ki; ++ki) {
				const float *kvec = K_cache + static_cast<size_t>(ki) * kv_stride +
				                    static_cast<size_t>(kh) * head_dim;
				float dot = 0.0f;
				for (uint32_t j = 0u; j < head_dim; ++j)
					dot += qh[j] * kvec[j];
				const float s = dot * scale;
				scores[ki] = s;
				if (s > max_s)
					max_s = s;
			}
			double sum = 0.0;
			for (uint32_t ki = min_ki; ki < max_ki; ++ki) {
				const float e = std::exp(scores[ki] - max_s);
				scores[ki] = e;
				sum += static_cast<double>(e);
			}
			const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
			std::fill(oh, oh + head_dim, 0.0f);
			for (uint32_t ki = min_ki; ki < max_ki; ++ki) {
				const float p = scores[ki] * inv_sum;
				const float *vvec = V_cache + static_cast<size_t>(ki) * kv_stride +
				                    static_cast<size_t>(kh) * head_dim;
				for (uint32_t j = 0u; j < head_dim; ++j)
					oh[j] += p * vvec[j];
			}
		}
	});
}

struct Qwen3BlockWorkspace {
	std::vector<float> norm;
	std::vector<float> q;
	std::vector<float> k;
	std::vector<float> v;
	std::vector<float> attn_out;
	std::vector<float> gate;
	std::vector<float> up;
};

void run_qwen3_layer(const TtsQwen3LayerWeights &lw, uint32_t n_tokens, uint32_t start_pos,
                     uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                     uint32_t inter, float rms_eps, float rope_theta, uint32_t sliding_window,
                     float *h, float *k_cache, float *v_cache, Qwen3BlockWorkspace &ws)
{
	const uint32_t q_dim = n_heads * head_dim;
	const uint32_t kv_dim = n_kv_heads * head_dim;
	const uint32_t kv_len = start_pos + n_tokens;

	ws.norm.resize(static_cast<size_t>(n_tokens) * hidden);
	ws.q.resize(static_cast<size_t>(n_tokens) * q_dim);
	ws.k.resize(static_cast<size_t>(n_tokens) * kv_dim);
	ws.v.resize(static_cast<size_t>(n_tokens) * kv_dim);
	ws.attn_out.resize(static_cast<size_t>(n_tokens) * q_dim);
	ws.gate.resize(static_cast<size_t>(n_tokens) * inter);
	ws.up.resize(static_cast<size_t>(n_tokens) * inter);

	/* 1. Pre-attention RMSNorm + Q/K/V projections */
	rmsnorm_rows(h, n_tokens, hidden, lw.input_ln, rms_eps, ws.norm.data());
	linear_rows(ws.norm.data(), n_tokens, lw.q_proj, ws.q.data());
	linear_rows(ws.norm.data(), n_tokens, lw.k_proj, ws.k.data());
	linear_rows(ws.norm.data(), n_tokens, lw.v_proj, ws.v.data());

	/* 2. Optional per-head Q/K RMSNorm (before RoPE) + RoPE */
	par_for(n_tokens, 8u, [&](size_t tb, size_t te) {
		for (size_t t = tb; t < te; ++t) {
			const uint32_t pos = start_pos + static_cast<uint32_t>(t);
			float *qt = ws.q.data() + t * q_dim;
			float *kt = ws.k.data() + t * kv_dim;
			for (uint32_t hd = 0u; hd < n_heads; ++hd) {
				float *qh = qt + static_cast<size_t>(hd) * head_dim;
				if (!lw.q_norm.empty())
					rmsnorm_vec(qh, lw.q_norm.data(), qh, head_dim, rms_eps);
				apply_rope_vec(qh, head_dim, pos, rope_theta);
			}
			for (uint32_t kh = 0u; kh < n_kv_heads; ++kh) {
				float *kh_p = kt + static_cast<size_t>(kh) * head_dim;
				if (!lw.k_norm.empty())
					rmsnorm_vec(kh_p, lw.k_norm.data(), kh_p, head_dim,
					            rms_eps);
				apply_rope_vec(kh_p, head_dim, pos, rope_theta);
			}
		}
	});

	/* 3. Write K/V into cache at [start_pos, start_pos + n_tokens) */
	std::memcpy(k_cache + static_cast<size_t>(start_pos) * kv_dim, ws.k.data(),
	            static_cast<size_t>(n_tokens) * kv_dim * sizeof(float));
	std::memcpy(v_cache + static_cast<size_t>(start_pos) * kv_dim, ws.v.data(),
	            static_cast<size_t>(n_tokens) * kv_dim * sizeof(float));

	/* 4. Causal GQA + o_proj + optional LayerScale + residual */
	gqa_causal_f32(ws.q.data(), k_cache, v_cache, n_tokens, start_pos, kv_len, n_heads,
	               n_kv_heads, head_dim, sliding_window, ws.attn_out.data());
	const float *attn_scale = lw.attn_scale.empty() ? nullptr : lw.attn_scale.data();
	linear_rows(ws.attn_out.data(), n_tokens, lw.o_proj, h, /*add_residual=*/true, attn_scale);

	/* 5. Post-attention RMSNorm + SwiGLU + optional LayerScale + residual */
	rmsnorm_rows(h, n_tokens, hidden, lw.post_attn_ln, rms_eps, ws.norm.data());
	linear_rows(ws.norm.data(), n_tokens, lw.gate_proj, ws.gate.data());
	linear_rows(ws.norm.data(), n_tokens, lw.up_proj, ws.up.data());
	const size_t mid_elems = static_cast<size_t>(n_tokens) * inter;
	par_for(mid_elems, 2048u, [&](size_t b, size_t e) {
		for (size_t i = b; i < e; ++i)
			ws.gate[i] = silu_f32(ws.gate[i]) * ws.up[i];
	});
	const float *mlp_scale = lw.mlp_scale.empty() ? nullptr : lw.mlp_scale.data();
	linear_rows(ws.gate.data(), n_tokens, lw.down_proj, h, /*add_residual=*/true, mlp_scale);
}

/* CausalConv1d: in [total_in_ch, T], out [out_ch, T], left_pad = (kernel_size - 1) * dilation. */
void causal_conv1d_f32(const float *in, uint32_t T, const TtsConv1dF32 &conv, float *out)
{
	const uint32_t out_ch = conv.out_channels;
	const uint32_t in_per_grp = conv.in_channels;
	const uint32_t ksize = conv.kernel_size;
	const uint32_t dil = conv.dilation;
	const uint32_t groups = conv.groups;
	const uint32_t out_per_grp = out_ch / groups;
	const float *W = conv.weight.data();
	const float *B = conv.bias.empty() ? nullptr : conv.bias.data();

	auto compute_channel_range = [&](uint32_t o, size_t tb, size_t te) {
		const uint32_t g = o / out_per_grp;
		const uint32_t ic_base = g * in_per_grp;
		const float bias = B ? B[o] : 0.0f;
		const float *wo = W + static_cast<size_t>(o) * in_per_grp * ksize;
		float *yo = out + static_cast<size_t>(o) * T;
		for (size_t t = tb; t < te; ++t) {
			float acc = bias;
			for (uint32_t ic = 0u; ic < in_per_grp; ++ic) {
				const float *xin = in + static_cast<size_t>(ic_base + ic) * T;
				const float *wic = wo + static_cast<size_t>(ic) * ksize;
				for (uint32_t k = 0u; k < ksize; ++k) {
					const int64_t in_t =
						static_cast<int64_t>(t) -
						static_cast<int64_t>(ksize - 1u - k) * dil;
					if (in_t >= 0 && in_t < static_cast<int64_t>(T))
						acc += xin[in_t] * wic[k];
				}
			}
			yo[t] = acc;
		}
	};

	if (out_ch >= 16u) {
		par_for(out_ch, 4u, [&](size_t ob, size_t oe) {
			for (size_t o = ob; o < oe; ++o)
				compute_channel_range(static_cast<uint32_t>(o), 0u, T);
		});
	} else {
		for (uint32_t o = 0u; o < out_ch; ++o) {
			par_for(T, 1024u,
			        [&](size_t tb, size_t te) { compute_channel_range(o, tb, te); });
		}
	}
}

/* CausalConvTranspose1d: in [in_ch, T_in], out [out_ch, T_out] with T_out = (T_in - 1)*S + K - right_trim. */
void causal_conv_transpose1d_f32(const float *in, uint32_t T_in, const TtsConvTranspose1dF32 &conv,
                                 uint32_t right_trim, float *out)
{
	const uint32_t in_ch = conv.in_channels;
	const uint32_t out_ch = conv.out_channels;
	const uint32_t ksize = conv.kernel_size;
	const uint32_t stride = conv.stride;
	const uint32_t T_raw = (T_in - 1u) * stride + ksize;
	const uint32_t T_out = T_raw - right_trim;
	const float *W = conv.weight.data();
	const float *B = conv.bias.empty() ? nullptr : conv.bias.data();

	par_for(out_ch, 4u, [&](size_t ob, size_t oe) {
		for (size_t o = ob; o < oe; ++o) {
			const float bias = B ? B[o] : 0.0f;
			float *yo = out + o * T_out;
			for (uint32_t t_out = 0u; t_out < T_out; ++t_out) {
				float acc = bias;
				const uint32_t k0 = t_out % stride;
				for (uint32_t k = k0; k < ksize; k += stride) {
					if (k > t_out)
						break;
					const uint32_t t_in = (t_out - k) / stride;
					if (t_in >= T_in)
						continue;
					for (uint32_t ic = 0u; ic < in_ch; ++ic) {
						const float xv =
							in[static_cast<size_t>(ic) * T_in + t_in];
						const size_t w_row =
							static_cast<size_t>(ic) * out_ch + o;
						const float wv = W[w_row * ksize + k];
						acc += xv * wv;
					}
				}
				yo[t_out] = acc;
			}
		}
	});
}

void snake_beta_f32(const float *in, uint32_t C, uint32_t T, const TtsSnakeBetaF32 &sb, float *out)
{
	par_for(C, 8u, [&](size_t cb, size_t ce) {
		for (size_t c = cb; c < ce; ++c) {
			const float a = std::exp(sb.alpha[c]);
			const float inv_b = 1.0f / (std::exp(sb.beta[c]) + 1e-9f);
			const float *xc = in + c * T;
			float *yc = out + c * T;
			for (uint32_t t = 0u; t < T; ++t) {
				const float x = xc[t];
				const float s = std::sin(a * x);
				yc[t] = x + (s * s) * inv_b;
			}
		}
	});
}

void transpose_ct_to_tc(const float *in_ct, uint32_t C, uint32_t T, float *out_tc)
{
	par_for(T, 64u, [&](size_t tb, size_t te) {
		for (size_t t = tb; t < te; ++t) {
			float *dst = out_tc + t * C;
			for (uint32_t c = 0u; c < C; ++c)
				dst[c] = in_ct[static_cast<size_t>(c) * T + t];
		}
	});
}

void transpose_tc_to_ct(const float *in_tc, uint32_t T, uint32_t C, float *out_ct)
{
	par_for(C, 16u, [&](size_t cb, size_t ce) {
		for (size_t c = cb; c < ce; ++c) {
			float *dst = out_ct + c * T;
			for (uint32_t t = 0u; t < T; ++t)
				dst[t] = in_tc[static_cast<size_t>(t) * C + c];
		}
	});
}

class CpuTtsBackend final : public TtsBackend
{
public:
	const char *name() const override
	{
		return "cpu";
	}

	size_t memory_bytes() const override
	{
		if (!initialized_)
			return 0u;
		size_t n = w_.text_embedding.size() + w_.text_proj_fc1.weight.size() +
		           w_.text_proj_fc1.bias.size() + w_.text_proj_fc2.weight.size() +
		           w_.text_proj_fc2.bias.size() + w_.talker_codec_embedding.size() +
		           w_.talker_norm.size() + w_.talker_codec_head.weight.size() +
		           w_.talker_codec_head.bias.size() + w_.small_to_mtp_proj.weight.size() +
		           w_.small_to_mtp_proj.bias.size() + w_.cp_norm.size();
		auto add_lin = [&n](const TtsLinearF32 &l) {
			n += l.weight.size() + l.bias.size();
		};
		auto add_q3 = [&](const std::vector<TtsQwen3LayerWeights> &layers) {
			for (const auto &l : layers) {
				n += l.input_ln.size() + l.post_attn_ln.size() + l.q_norm.size() +
				     l.k_norm.size() + l.attn_scale.size() + l.mlp_scale.size();
				add_lin(l.q_proj);
				add_lin(l.k_proj);
				add_lin(l.v_proj);
				add_lin(l.o_proj);
				add_lin(l.gate_proj);
				add_lin(l.up_proj);
				add_lin(l.down_proj);
			}
		};
		for (const auto &v : w_.cp_codec_embeddings)
			n += v.size();
		add_q3(w_.talker_layers);
		add_q3(w_.cp_layers);
		for (const auto &h : w_.cp_lm_heads)
			add_lin(h);
		const auto &dec = w_.decoder;
		n += dec.rvq_first_codebook.size() + dec.pre_conv.weight.size() +
		     dec.pre_conv.bias.size() + dec.pre_tf_norm.size() +
		     dec.dec_in_conv.weight.size() + dec.dec_in_conv.bias.size() +
		     dec.dec_out_snake.alpha.size() + dec.dec_out_snake.beta.size() +
		     dec.dec_out_conv.weight.size() + dec.dec_out_conv.bias.size();
		add_lin(dec.rvq_first_out_proj);
		for (const auto &v : dec.rvq_rest_codebooks)
			n += v.size();
		add_lin(dec.rvq_rest_out_proj);
		add_lin(dec.pre_tf_in_proj);
		add_q3(dec.pre_tf_layers);
		add_lin(dec.pre_tf_out_proj);
		for (const auto &u : dec.upsample) {
			n += u.conv_t.weight.size() + u.conv_t.bias.size() +
			     u.convnext.dwconv.weight.size() + u.convnext.dwconv.bias.size() +
			     u.convnext.norm_w.size() + u.convnext.norm_b.size() +
			     u.convnext.gamma.size();
			add_lin(u.convnext.pwconv1);
			add_lin(u.convnext.pwconv2);
		}
		for (const auto &b : dec.dec_blocks) {
			n += b.snake.alpha.size() + b.snake.beta.size() + b.conv_t.weight.size() +
			     b.conv_t.bias.size();
			for (const auto &r : b.res_units) {
				n += r.act1.alpha.size() + r.act1.beta.size() +
				     r.conv1.weight.size() + r.conv1.bias.size() +
				     r.act2.alpha.size() + r.act2.beta.size() +
				     r.conv2.weight.size() + r.conv2.bias.size();
			}
		}
		for (const auto &v : talker_k_)
			n += v.size();
		for (const auto &v : talker_v_)
			n += v.size();
		for (const auto &v : cp_k_)
			n += v.size();
		for (const auto &v : cp_v_)
			n += v.size();
		return n * sizeof(float);
	}

	void unload() override
	{
		initialized_ = false;
		cfg_ = Qwen3TtsConfig();
		w_ = TtsHostWeights();
		talker_k_.clear();
		talker_v_.clear();
		talker_kv_cap_ = 0u;
		talker_kv_len_ = 0u;
		cp_k_.clear();
		cp_v_.clear();
	}

	int init(const ModelStore &store, const Qwen3TtsConfig &cfg, std::string *err) override
	{
		initialized_ = false;
		cfg_ = Qwen3TtsConfig();
		w_ = TtsHostWeights();
		talker_kv_cap_ = 0u;
		talker_kv_len_ = 0u;
		talker_k_.clear();
		talker_v_.clear();
		cp_k_.clear();
		cp_v_.clear();

		if (!cfg.valid()) {
			set_err(err, "invalid Qwen3TtsConfig");
			return -EINVAL;
		}
		cfg_ = cfg;
		const int rc = tts_load_host_weights(store, cfg_, w_, err);
		if (rc != 0)
			return rc;

		const uint64_t cp_kv_dim =
			static_cast<uint64_t>(cfg_.cp_num_key_value_heads) * cfg_.cp_head_dim;
		const uint64_t cp_cache_elems =
			static_cast<uint64_t>(kCodePredictorMaxTokens) * cp_kv_dim;
		if (cp_cache_elems > std::numeric_limits<size_t>::max()) {
			set_err(err, "CodePredictor KV cache size overflow");
			return -EINVAL;
		}
		cp_k_.assign(cfg_.cp_num_hidden_layers,
		             std::vector<float>(static_cast<size_t>(cp_cache_elems), 0.0f));
		cp_v_.assign(cfg_.cp_num_hidden_layers,
		             std::vector<float>(static_cast<size_t>(cp_cache_elems), 0.0f));

		talker_k_.assign(cfg_.num_hidden_layers, {});
		talker_v_.assign(cfg_.num_hidden_layers, {});
		talker_kv_cap_ = 0u;
		talker_kv_len_ = 0u;

		initialized_ = true;
		return 0;
	}

	void reset_talker_kv() override
	{
		for (auto &buf : talker_k_)
			std::fill(buf.begin(), buf.end(), 0.0f);
		for (auto &buf : talker_v_)
			std::fill(buf.begin(), buf.end(), 0.0f);
		talker_kv_len_ = 0u;
	}

	void reset_code_predictor_kv() override
	{
		for (auto &buf : cp_k_)
			std::fill(buf.begin(), buf.end(), 0.0f);
		for (auto &buf : cp_v_)
			std::fill(buf.begin(), buf.end(), 0.0f);
	}

	int talker_forward(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                   std::vector<float> &out_last_hidden, std::vector<float> &out_logits,
	                   std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "CpuTtsBackend not initialized");
			return -EINVAL;
		}
		if (!inputs_embeds || n_tokens == 0u) {
			set_err(err, "CpuTtsBackend::talker_forward invalid input");
			return -EINVAL;
		}
		if (static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_position_embeddings) {
			set_err(err,
			        "CpuTtsBackend::talker_forward exceeds max_position_embeddings");
			return -EINVAL;
		}

		const uint32_t needed_len = start_pos + n_tokens;
		const uint32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
		if (needed_len > talker_kv_cap_) {
			uint32_t new_cap = std::max<uint32_t>(needed_len, 64u);
			if (talker_kv_cap_ > 0u &&
			    talker_kv_cap_ <= cfg_.max_position_embeddings / 2u)
				new_cap = std::max<uint32_t>(new_cap, talker_kv_cap_ * 2u);
			new_cap = std::min<uint32_t>(new_cap, cfg_.max_position_embeddings);
			const size_t new_elems = static_cast<size_t>(new_cap) * kv_dim;
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				talker_k_[l].resize(new_elems, 0.0f);
				talker_v_[l].resize(new_elems, 0.0f);
			}
			talker_kv_cap_ = new_cap;
		}
		if (start_pos > talker_kv_len_) {
			const size_t gap_off = static_cast<size_t>(talker_kv_len_) * kv_dim;
			const size_t gap_cnt =
				static_cast<size_t>(start_pos - talker_kv_len_) * kv_dim;
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				std::fill_n(talker_k_[l].data() + gap_off, gap_cnt, 0.0f);
				std::fill_n(talker_v_[l].data() + gap_off, gap_cnt, 0.0f);
			}
		}

		const uint32_t hidden = cfg_.hidden_size;
		std::vector<float> h(inputs_embeds,
		                     inputs_embeds + static_cast<size_t>(n_tokens) * hidden);
		Qwen3BlockWorkspace ws;
		for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
			run_qwen3_layer(w_.talker_layers[l], n_tokens, start_pos, hidden,
			                cfg_.num_attention_heads, cfg_.num_key_value_heads,
			                cfg_.head_dim, cfg_.intermediate_size, cfg_.rms_norm_eps,
			                cfg_.rope_theta, 0u, h.data(), talker_k_[l].data(),
			                talker_v_[l].data(), ws);
		}
		talker_kv_len_ = std::max<uint32_t>(talker_kv_len_, needed_len);

		out_last_hidden.resize(hidden);
		rmsnorm_vec(h.data() + static_cast<size_t>(n_tokens - 1u) * hidden,
		            w_.talker_norm.data(), out_last_hidden.data(), hidden,
		            cfg_.rms_norm_eps);

		out_logits.resize(cfg_.vocab_size);
		linear_rows(out_last_hidden.data(), 1u, w_.talker_codec_head, out_logits.data());
		return 0;
	}

	int code_predictor_step(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                        uint32_t group_idx, std::vector<float> &out_logits,
	                        std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "CpuTtsBackend not initialized");
			return -EINVAL;
		}
		if (!inputs_embeds || n_tokens == 0u) {
			set_err(err, "CpuTtsBackend::code_predictor_step invalid input");
			return -EINVAL;
		}
		if (static_cast<uint64_t>(start_pos) + n_tokens > kCodePredictorMaxTokens) {
			set_err(err, "CpuTtsBackend::code_predictor_step exceeds 64-token limit");
			return -EINVAL;
		}
		if (group_idx >= cfg_.num_code_groups - 1u) {
			set_err(err, "CpuTtsBackend::code_predictor_step group_idx out of range");
			return -EINVAL;
		}

		const uint32_t cp_h = cfg_.cp_hidden_size;
		std::vector<float> h(static_cast<size_t>(n_tokens) * cp_h);
		if (w_.has_small_to_mtp) {
			linear_rows(inputs_embeds, n_tokens, w_.small_to_mtp_proj, h.data());
		} else {
			if (cfg_.hidden_size != cp_h) {
				set_err(err, "hidden_size != cp_hidden_size without "
				             "small_to_mtp_projection");
				return -EINVAL;
			}
			std::memcpy(h.data(), inputs_embeds, h.size() * sizeof(float));
		}

		Qwen3BlockWorkspace ws;
		for (uint32_t l = 0u; l < cfg_.cp_num_hidden_layers; ++l) {
			run_qwen3_layer(w_.cp_layers[l], n_tokens, start_pos, cp_h,
			                cfg_.cp_num_attention_heads, cfg_.cp_num_key_value_heads,
			                cfg_.cp_head_dim, cfg_.cp_intermediate_size,
			                cfg_.cp_rms_norm_eps, cfg_.cp_rope_theta, 0u, h.data(),
			                cp_k_[l].data(), cp_v_[l].data(), ws);
		}

		std::vector<float> last_norm(cp_h);
		rmsnorm_vec(h.data() + static_cast<size_t>(n_tokens - 1u) * cp_h, w_.cp_norm.data(),
		            last_norm.data(), cp_h, cfg_.cp_rms_norm_eps);

		out_logits.resize(cfg_.cp_vocab_size);
		linear_rows(last_norm.data(), 1u, w_.cp_lm_heads[group_idx], out_logits.data());
		return 0;
	}

	int decode_audio_codes(const int32_t *codes, uint32_t n_frames,
	                       std::vector<float> &out_pcm_24k, std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "CpuTtsBackend not initialized");
			return -EINVAL;
		}
		if (!codes || n_frames == 0u) {
			set_err(err, "CpuTtsBackend::decode_audio_codes invalid input");
			return -EINVAL;
		}

		const uint32_t G = cfg_.num_code_groups;
		uint64_t total_codes = 0u;
		uint64_t total_pcm = 0u;
		if (__builtin_mul_overflow(static_cast<uint64_t>(n_frames),
		                           static_cast<uint64_t>(G), &total_codes) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(n_frames),
		                           static_cast<uint64_t>(cfg_.decode_upsample_rate),
		                           &total_pcm) ||
		    total_pcm > std::numeric_limits<size_t>::max()) {
			set_err(err, "decode_audio_codes length overflow");
			return -EINVAL;
		}

		for (uint64_t i = 0u; i < total_codes; ++i) {
			const int32_t c = codes[i];
			if (c < 0 || static_cast<uint32_t>(c) >= cfg_.dec_codebook_size) {
				set_err(err, "decode_audio_codes codec ID out of range at index " +
				                     std::to_string(i));
				return -EINVAL;
			}
		}

		const auto &dec = w_.decoder;
		const uint32_t vq_dim = dec.vq_dim;
		const uint32_t cb_dim = cfg_.dec_codebook_dim;
		const uint32_t T = n_frames;

		/* 1. RVQ dequantization -> z [cb_dim, T] */
		std::vector<float> first_tc(static_cast<size_t>(T) * vq_dim, 0.0f);
		std::vector<float> rest_tc(static_cast<size_t>(T) * vq_dim, 0.0f);
		for (uint32_t t = 0u; t < T; ++t) {
			const int32_t *frame = codes + static_cast<size_t>(t) * G;
			const uint32_t c0 = static_cast<uint32_t>(frame[0]);
			const float *cb0 =
				dec.rvq_first_codebook.data() + static_cast<size_t>(c0) * vq_dim;
			float *f_dst = first_tc.data() + static_cast<size_t>(t) * vq_dim;
			std::memcpy(f_dst, cb0, vq_dim * sizeof(float));

			float *r_dst = rest_tc.data() + static_cast<size_t>(t) * vq_dim;
			for (uint32_t g = 1u; g < G; ++g) {
				const uint32_t cg = static_cast<uint32_t>(frame[g]);
				const float *cbg = dec.rvq_rest_codebooks[g - 1u].data() +
				                   static_cast<size_t>(cg) * vq_dim;
				for (uint32_t d = 0u; d < vq_dim; ++d)
					r_dst[d] += cbg[d];
			}
		}

		std::vector<float> proj_first_tc(static_cast<size_t>(T) * cb_dim);
		std::vector<float> proj_rest_tc(static_cast<size_t>(T) * cb_dim);
		linear_rows(first_tc.data(), T, dec.rvq_first_out_proj, proj_first_tc.data());
		linear_rows(rest_tc.data(), T, dec.rvq_rest_out_proj, proj_rest_tc.data());
		for (size_t i = 0u; i < proj_first_tc.size(); ++i)
			proj_first_tc[i] += proj_rest_tc[i];

		std::vector<float> z_ct(static_cast<size_t>(cb_dim) * T);
		transpose_tc_to_ct(proj_first_tc.data(), T, cb_dim, z_ct.data());

		/* 2. Pre-conv (causal k=3, left_pad=2) -> [latent_dim, T] */
		const uint32_t lat = cfg_.dec_latent_dim;
		std::vector<float> pre_ct(static_cast<size_t>(lat) * T);
		causal_conv1d_f32(z_ct.data(), T, dec.pre_conv, pre_ct.data());

		/* 3. Pre-transformer: [T, latent] -> [T, dec_hidden] -> 8 causal SWA layers -> [T, latent] */
		std::vector<float> pt_in(static_cast<size_t>(T) * lat);
		transpose_ct_to_tc(pre_ct.data(), lat, T, pt_in.data());

		const uint32_t pt_h = cfg_.dec_hidden_size;
		std::vector<float> pt_state(static_cast<size_t>(T) * pt_h);
		linear_rows(pt_in.data(), T, dec.pre_tf_in_proj, pt_state.data());

		const uint32_t pt_kv_dim = cfg_.dec_num_key_value_heads * cfg_.dec_head_dim;
		std::vector<float> pt_k_cache(static_cast<size_t>(T) * pt_kv_dim);
		std::vector<float> pt_v_cache(static_cast<size_t>(T) * pt_kv_dim);
		Qwen3BlockWorkspace ws;
		for (uint32_t l = 0u; l < cfg_.dec_num_hidden_layers; ++l) {
			run_qwen3_layer(dec.pre_tf_layers[l], T, /*start_pos=*/0u, pt_h,
			                cfg_.dec_num_attention_heads, cfg_.dec_num_key_value_heads,
			                cfg_.dec_head_dim, cfg_.dec_intermediate_size,
			                cfg_.dec_rms_norm_eps, cfg_.dec_rope_theta,
			                cfg_.dec_sliding_window, pt_state.data(), pt_k_cache.data(),
			                pt_v_cache.data(), ws);
		}

		std::vector<float> pt_norm(static_cast<size_t>(T) * pt_h);
		rmsnorm_rows(pt_state.data(), T, pt_h, dec.pre_tf_norm, cfg_.dec_rms_norm_eps,
		             pt_norm.data());

		std::vector<float> pt_out(static_cast<size_t>(T) * lat);
		linear_rows(pt_norm.data(), T, dec.pre_tf_out_proj, pt_out.data());

		std::vector<float> cur(static_cast<size_t>(lat) * T);
		transpose_tc_to_ct(pt_out.data(), T, lat, cur.data());

		/* 4. Upsample stages: CausalConvTranspose1d + ConvNeXtBlock */
		uint32_t cur_T = T;
		for (size_t i = 0u; i < dec.upsample.size(); ++i) {
			const TtsUpsampleStageWeights &st = dec.upsample[i];
			const uint32_t next_T = cur_T * st.conv_t.stride;
			std::vector<float> up(static_cast<size_t>(lat) * next_T);
			causal_conv_transpose1d_f32(cur.data(), cur_T, st.conv_t, /*right_trim=*/0u,
			                            up.data());

			/* ConvNeXtBlock: dwconv -> LayerNorm(1e-6) -> pwconv1 -> exact GELU -> pwconv2 -> * gamma + res */
			std::vector<float> dw(static_cast<size_t>(lat) * next_T);
			causal_conv1d_f32(up.data(), next_T, st.convnext.dwconv, dw.data());

			std::vector<float> ln_tc(static_cast<size_t>(next_T) * lat);
			layernorm_channels_to_tc(dw.data(), lat, next_T, st.convnext.norm_w,
			                         st.convnext.norm_b, 1e-6f, ln_tc.data());

			std::vector<float> pw1(static_cast<size_t>(next_T) * (4u * lat));
			linear_rows(ln_tc.data(), next_T, st.convnext.pwconv1, pw1.data());
			par_for(pw1.size(), 2048u, [&](size_t b, size_t e) {
				for (size_t idx = b; idx < e; ++idx)
					pw1[idx] = gelu_exact(pw1[idx]);
			});

			std::vector<float> pw2(static_cast<size_t>(next_T) * lat);
			linear_rows(pw1.data(), next_T, st.convnext.pwconv2, pw2.data());

			const float *gamma = st.convnext.gamma.data();
			par_for(lat, 16u, [&](size_t cb, size_t ce) {
				for (size_t c = cb; c < ce; ++c) {
					const float g = gamma[c];
					float *dst = up.data() + c * next_T;
					for (uint32_t t = 0u; t < next_T; ++t)
						dst[t] += g * pw2[static_cast<size_t>(t) * lat + c];
				}
			});
			cur = std::move(up);
			cur_T = next_T;
		}

		/* 5. Decoder: initial CausalConv1d(k=7) -> N BigVGAN blocks -> final SnakeBeta + CausalConv1d(k=7) */
		uint32_t cur_C = cfg_.dec_decoder_dim;
		std::vector<float> dec_buf(static_cast<size_t>(cur_C) * cur_T);
		causal_conv1d_f32(cur.data(), cur_T, dec.dec_in_conv, dec_buf.data());
		cur = std::move(dec_buf);

		for (size_t b = 0u; b < dec.dec_blocks.size(); ++b) {
			const TtsDecoderBlockWeights &blk = dec.dec_blocks[b];
			const uint32_t r = blk.conv_t.stride;
			const uint32_t c_out = blk.conv_t.out_channels;
			const uint32_t next_T = cur_T * r;

			std::vector<float> act(cur.size());
			snake_beta_f32(cur.data(), cur_C, cur_T, blk.snake, act.data());

			std::vector<float> next_buf(static_cast<size_t>(c_out) * next_T);
			causal_conv_transpose1d_f32(act.data(), cur_T, blk.conv_t, /*right_trim=*/r,
			                            next_buf.data());
			cur = std::move(next_buf);
			cur_C = c_out;
			cur_T = next_T;

			std::vector<float> y1(cur.size());
			std::vector<float> y2(cur.size());
			for (size_t u = 0u; u < 3u; ++u) {
				const TtsDecoderResUnitWeights &ru = blk.res_units[u];
				snake_beta_f32(cur.data(), cur_C, cur_T, ru.act1, y1.data());
				causal_conv1d_f32(y1.data(), cur_T, ru.conv1, y2.data());
				snake_beta_f32(y2.data(), cur_C, cur_T, ru.act2, y1.data());
				causal_conv1d_f32(y1.data(), cur_T, ru.conv2, y2.data());
				par_for(cur.size(), 4096u, [&](size_t ib, size_t ie) {
					for (size_t idx = ib; idx < ie; ++idx)
						cur[idx] += y2[idx];
				});
			}
		}

		std::vector<float> final_act(cur.size());
		snake_beta_f32(cur.data(), cur_C, cur_T, dec.dec_out_snake, final_act.data());

		out_pcm_24k.resize(cur_T);
		causal_conv1d_f32(final_act.data(), cur_T, dec.dec_out_conv, out_pcm_24k.data());
		par_for(out_pcm_24k.size(), 4096u, [&](size_t ib, size_t ie) {
			for (size_t idx = ib; idx < ie; ++idx)
				out_pcm_24k[idx] = std::clamp(out_pcm_24k[idx], -1.0f, 1.0f);
		});
		return 0;
	}

	bool supports_voice_cloning() const override
	{
		return initialized_ && w_.has_speaker_encoder && w_.has_speech_encoder;
	}

	int extract_speaker_embedding(const float *pcm_24k, size_t n_samples,
	                              std::vector<float> &out_embedding,
	                              std::string *err = nullptr) override
	{
		if (!initialized_) {
			set_err(err, "CpuTtsBackend is not initialized");
			return -EINVAL;
		}
		if (!w_.has_speaker_encoder) {
			set_err(err, "speaker_encoder weights are not loaded (Base checkpoint "
			             "required)");
			return -ENOTSUP;
		}
		return tts_cpu_extract_speaker_embedding(cfg_, w_.speaker_encoder, pcm_24k,
		                                         n_samples, out_embedding, err);
	}

	int encode_audio_codes(const float *pcm_24k, size_t n_samples,
	                       std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
	                       std::string *err = nullptr) override
	{
		if (!initialized_) {
			set_err(err, "CpuTtsBackend is not initialized");
			return -EINVAL;
		}
		if (!w_.has_speech_encoder) {
			set_err(err, "speech_tokenizer encoder weights are not loaded (Base "
			             "checkpoint required)");
			return -ENOTSUP;
		}
		return tts_cpu_encode_audio_codes(cfg_, w_.speech_encoder, pcm_24k, n_samples,
		                                  out_codes, out_n_frames, err);
	}

private:
	bool initialized_ = false;
	Qwen3TtsConfig cfg_;
	TtsHostWeights w_;
	std::vector<std::vector<float>> talker_k_;
	std::vector<std::vector<float>> talker_v_;
	uint32_t talker_kv_cap_ = 0u;
	uint32_t talker_kv_len_ = 0u;
	std::vector<std::vector<float>> cp_k_;
	std::vector<std::vector<float>> cp_v_;
};

} /* namespace */

int tts_load_embedding_tables(const ModelStore &store, const Qwen3TtsConfig &cfg,
                              TtsHostWeights &out, std::string *err)
{
	out = TtsHostWeights();
	if (!store.is_open()) {
		set_err(err, "ModelStore is not open");
		return -EINVAL;
	}
	if (!cfg.valid()) {
		set_err(err, "invalid Qwen3TtsConfig");
		return -EINVAL;
	}

	int rc = 0;
	if ((rc = load_store_2d(store, "talker.model.text_embedding.weight", cfg.text_vocab_size,
	                        cfg.text_hidden_size, false, out.text_embedding, err)) != 0 ||
	    (rc = load_store_linear(store, "talker.text_projection.linear_fc1",
	                            cfg.text_hidden_size, cfg.text_hidden_size, true,
	                            out.text_proj_fc1, err)) != 0 ||
	    (rc = load_store_linear(store, "talker.text_projection.linear_fc2", cfg.hidden_size,
	                            cfg.text_hidden_size, true, out.text_proj_fc2, err)) != 0 ||
	    (rc = load_store_2d(store, "talker.model.codec_embedding.weight", cfg.vocab_size,
	                        cfg.hidden_size, false, out.talker_codec_embedding, err)) != 0) {
		out = TtsHostWeights();
		return rc;
	}

	const uint32_t n_cp_emb = cfg.num_code_groups - 1u;
	out.cp_codec_embeddings.resize(n_cp_emb);
	for (uint32_t g = 0u; g < n_cp_emb; ++g) {
		const std::string name = "talker.code_predictor.model.codec_embedding." +
		                         std::to_string(g) + ".weight";
		rc = load_store_2d(store, name, cfg.cp_vocab_size, cfg.hidden_size, false,
		                   out.cp_codec_embeddings[g], err);
		if (rc != 0) {
			out = TtsHostWeights();
			return rc;
		}
	}
	return 0;
}

int tts_load_host_weights(const ModelStore &store, const Qwen3TtsConfig &cfg, TtsHostWeights &out,
                          std::string *err, bool load_clone_encoders)
{
	int rc = tts_load_embedding_tables(store, cfg, out, err);
	if (rc != 0)
		return rc;

	auto fail = [&](int err_code) {
		out = TtsHostWeights();
		return err_code;
	};

	/* Talker layers, norm, codec_head */
	if ((rc = load_store_qwen3_layers(store, "talker.model.layers.", cfg.num_hidden_layers,
	                                  cfg.hidden_size, cfg.num_attention_heads,
	                                  cfg.num_key_value_heads, cfg.head_dim,
	                                  cfg.intermediate_size, out.talker_layers, err)) != 0 ||
	    (rc = load_store_1d(store, "talker.model.norm.weight", cfg.hidden_size, false,
	                        out.talker_norm, err)) != 0 ||
	    (rc = load_store_linear(store, "talker.codec_head", cfg.vocab_size, cfg.hidden_size,
	                            false, out.talker_codec_head, err)) != 0) {
		return fail(rc);
	}

	/* Optional small_to_mtp_projection (required when hidden_size != cp_hidden_size or flag set) */
	const bool require_mtp_proj =
		(cfg.hidden_size != cfg.cp_hidden_size) || cfg.has_small_to_mtp_projection;
	const std::string mtp_name = "talker.code_predictor.small_to_mtp_projection.weight";
	const bool has_mtp_tensor = (store.find_tensor(mtp_name) != nullptr);
	if (require_mtp_proj || has_mtp_tensor) {
		out.has_small_to_mtp = true;
		rc = load_store_linear(store, "talker.code_predictor.small_to_mtp_projection",
		                       cfg.cp_hidden_size, cfg.hidden_size, true,
		                       out.small_to_mtp_proj, err);
		if (rc != 0)
			return fail(rc);
	} else {
		out.has_small_to_mtp = false;
	}

	/* CodePredictor layers, norm, lm_heads */
	if ((rc = load_store_qwen3_layers(
		     store, "talker.code_predictor.model.layers.", cfg.cp_num_hidden_layers,
		     cfg.cp_hidden_size, cfg.cp_num_attention_heads, cfg.cp_num_key_value_heads,
		     cfg.cp_head_dim, cfg.cp_intermediate_size, out.cp_layers, err)) != 0 ||
	    (rc = load_store_1d(store, "talker.code_predictor.model.norm.weight",
	                        cfg.cp_hidden_size, false, out.cp_norm, err)) != 0) {
		return fail(rc);
	}

	const uint32_t n_heads_cp = cfg.num_code_groups - 1u;
	out.cp_lm_heads.resize(n_heads_cp);
	for (uint32_t g = 0u; g < n_heads_cp; ++g) {
		rc = load_store_linear(store, "talker.code_predictor.lm_head." + std::to_string(g),
		                       cfg.cp_vocab_size, cfg.cp_hidden_size, false,
		                       out.cp_lm_heads[g], err);
		if (rc != 0)
			return fail(rc);
	}

	/* 12 Hz Speech Tokenizer Decoder */
	rc = load_speech_decoder_weights(cfg, out.decoder, err);
	if (rc != 0)
		return fail(rc);

	/* Optional Base voice-cloning encoders (speaker_encoder.* + speech_tokenizer encoder.*) */
	if (load_clone_encoders && cfg.is_base() &&
	    store.find_tensor("speaker_encoder.blocks.0.conv.weight") != nullptr) {
		rc = tts_load_speaker_encoder_weights(store, cfg, out.speaker_encoder, err);
		if (rc != 0)
			return fail(rc);
		out.has_speaker_encoder = true;
	}
	if (load_clone_encoders && cfg.is_base() && !cfg.speech_tokenizer_dir.empty()) {
		SafetensorsHfArchive enc_probe;
		const std::string st_path =
			hf_join_path(cfg.speech_tokenizer_dir, "model.safetensors");
		if (enc_probe.open_weights_only(st_path, nullptr) == 0 &&
		    enc_probe.raw_tensors().find("encoder.encoder.layers.0.conv.weight") !=
		            enc_probe.raw_tensors().end()) {
			rc = tts_load_speech_encoder_weights(cfg, out.speech_encoder, err);
			if (rc != 0)
				return fail(rc);
			out.has_speech_encoder = true;
		}
	}

	return 0;
}

std::unique_ptr<TtsBackend> create_cpu_tts_backend()
{
	return std::make_unique<CpuTtsBackend>();
}

} /* namespace cinder */
