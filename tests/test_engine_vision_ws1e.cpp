/*
 * Cinder: tests/test_engine_vision_ws1e.cpp
 *
 * Offline CPU + ASan/UBSan test suite for WS-1E PR 1 (Gemma 4 & Llama 4 Vision Towers +
 * exact blockwise bidirectional SWA attention masking):
 *   1. Gemma 4 & Llama 4 HF/MLX tensor name mapping & config parsing
 *   2. Gemma 4 aspect-ratio-preserving resize & HWC/CHW patch packing
 *   3. Llama 4 multi-tile + global-tile preprocessing & geometry
 *   4. Gemma 4 ViT CPU oracle parity (unclipped + ClippableLinear + GGUF gemma4v mmproj)
 *   5. Llama 4 ViT CPU oracle parity (single-tile + multi-tile + GGUF llama4 mmproj)
 *   6. Gemma 4 text-decoder SWA blockwise bidirectional vs global causal attention
 */
#include "backend.h"
#include "gguf.h"
#include "hf_config.h"
#include "json.h"
#include "model_config.h"
#include "model_store.h"
#include "vision_backend.h"
#include "vision_config.h"
#include "vision_preprocess.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <unordered_map>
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

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.25f)
{
	std::vector<float> v(n);
	uint32_t x = seed ? seed : 1u;
	for (size_t i = 0u; i < n; i++) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
		v[i] = u * scale;
	}
	return v;
}

class SyntheticStore : public ModelStore
{
public:
	ModelConfig model_cfg;
	VisionConfig vis_cfg;
	bool has_vis = false;

	void add_f32(const std::string &name, const std::vector<uint64_t> &dims,
	             std::vector<float> vals)
	{
		Entry e;
		e.bytes.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
		e.tv.name = name;
		e.tv.format = WeightFormat::GgmlBlock;
		e.tv.type = GgmlType::F32;
		e.tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0u; i < dims.size() && i < 4u; i++)
			e.tv.dims[i] = dims[i];
		e.tv.nbytes = e.bytes.size();
		entries_[name] = std::move(e);
		entries_[name].tv.data = entries_[name].bytes.data();
	}

	bool is_open() const override
	{
		return true;
	}
	size_t file_size() const override
	{
		return 1024u;
	}
	size_t shard_count() const override
	{
		return 1u;
	}
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = entries_.find(name);
		return (it != entries_.end()) ? &it->second.tv : nullptr;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		for (const auto &kv : entries_)
			fn(kv.first, kv.second.tv);
	}
	int parse_model_config(ModelConfig &out, std::string * /*err*/) const override
	{
		out = model_cfg;
		return 0;
	}
	bool has_vision_weights() const override
	{
		return has_vis;
	}
	int parse_vision_config(VisionConfig &out, std::string *err) const override
	{
		if (!has_vis) {
			if (err)
				*err = "no vision";
			return -ENOTSUP;
		}
		out = vis_cfg;
		return 0;
	}
	int resolve_tokenizer_source(TokenizerSource & /*tok*/, std::string *err) const override
	{
		if (err)
			*err = "not implemented";
		return -ENOTSUP;
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> & /*scratch*/,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string * /*err*/) const override
	{
		*out_ptr = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	struct Entry {
		std::vector<uint8_t> bytes;
		TensorView tv;
	};
	std::unordered_map<std::string, Entry> entries_;
};

/* ---- Minimal safetensors writer for testing real HF/MLX loader paths ---- */
struct StTensor {
	std::string name;
	std::vector<uint64_t> shape;
	std::vector<float> data;
};

bool write_safetensors_file(const std::string &path, const std::vector<StTensor> &tensors)
{
	std::string hdr = "{";
	size_t off = 0u;
	for (size_t i = 0u; i < tensors.size(); i++) {
		if (i > 0u)
			hdr += ",";
		const size_t nbytes = tensors[i].data.size() * sizeof(float);
		hdr += "\"" + tensors[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
		for (size_t d = 0u; d < tensors[i].shape.size(); d++) {
			if (d > 0u)
				hdr += ",";
			hdr += std::to_string(tensors[i].shape[d]);
		}
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
		       std::to_string(off + nbytes) + "]}";
		off += nbytes;
	}
	hdr += "}";
	const uint64_t hlen = hdr.size();
	std::ofstream ofs(path, std::ios::binary);
	if (!ofs)
		return false;
	ofs.write(reinterpret_cast<const char *>(&hlen), 8);
	ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const auto &t : tensors) {
		if (!t.data.empty())
			ofs.write(reinterpret_cast<const char *>(t.data.data()),
			          static_cast<std::streamsize>(t.data.size() * sizeof(float)));
	}
	return ofs.good();
}

/* ---- Minimal GGUF v3 writer for testing mmproj (gemma4v / llama4) ---- */
struct GgufKv {
	std::string key;
	uint32_t vtype; /* 4=u32, 6=f32, 7=bool, 8=string */
	uint32_t u32_val = 0u;
	float f32_val = 0.0f;
	uint8_t b_val = 0u;
	std::string str_val;
};

struct GgufTensor {
	std::string name;
	std::vector<uint64_t> dims; /* GGML order: ne0, ne1, ... */
	std::vector<float> data;
};

bool write_gguf_v3(const std::string &path, const std::vector<GgufKv> &kvs,
                   const std::vector<GgufTensor> &tensors)
{
	std::vector<uint8_t> buf;
	auto put_bytes = [&](const void *p, size_t n) {
		const auto *b = static_cast<const uint8_t *>(p);
		buf.insert(buf.end(), b, b + n);
	};
	auto put_u32 = [&](uint32_t v) { put_bytes(&v, 4); };
	auto put_u64 = [&](uint64_t v) { put_bytes(&v, 8); };
	auto put_str = [&](const std::string &s) {
		put_u64(s.size());
		put_bytes(s.data(), s.size());
	};

	put_bytes("GGUF", 4);
	put_u32(3u); /* version */
	put_u64(tensors.size());
	put_u64(kvs.size());

	for (const auto &kv : kvs) {
		put_str(kv.key);
		put_u32(kv.vtype);
		if (kv.vtype == 4u)
			put_u32(kv.u32_val);
		else if (kv.vtype == 6u)
			put_bytes(&kv.f32_val, 4);
		else if (kv.vtype == 7u)
			put_bytes(&kv.b_val, 1);
		else if (kv.vtype == 8u)
			put_str(kv.str_val);
	}

	uint64_t data_off = 0u;
	for (const auto &t : tensors) {
		put_str(t.name);
		put_u32(static_cast<uint32_t>(t.dims.size()));
		for (uint64_t d : t.dims)
			put_u64(d);
		put_u32(0u); /* GGML_TYPE_F32 */
		put_u64(data_off);
		const uint64_t nb = static_cast<uint64_t>(t.data.size()) * sizeof(float);
		data_off += ((nb + 31u) / 32u) * 32u;
	}
	while ((buf.size() % 32u) != 0u)
		buf.push_back(0u);
	for (const auto &t : tensors) {
		put_bytes(t.data.data(), t.data.size() * sizeof(float));
		while ((buf.size() % 32u) != 0u)
			buf.push_back(0u);
	}
	std::ofstream ofs(path, std::ios::binary);
	if (!ofs)
		return false;
	ofs.write(reinterpret_cast<const char *>(buf.data()),
	          static_cast<std::streamsize>(buf.size()));
	return ofs.good();
}

DecodedImage make_test_image(uint32_t w, uint32_t h)
{
	DecodedImage img;
	img.width = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	for (uint32_t y = 0u; y < h; y++) {
		for (uint32_t x = 0u; x < w; x++) {
			const size_t i = (static_cast<size_t>(y) * w + x) * 3u;
			img.rgb[i + 0u] = static_cast<uint8_t>((x * 7u + y * 3u) & 0xFFu);
			img.rgb[i + 1u] = static_cast<uint8_t>((x * 5u + y * 11u + 40u) & 0xFFu);
			img.rgb[i + 2u] = static_cast<uint8_t>((x * 13u + y * 2u + 90u) & 0xFFu);
		}
	}
	return img;
}

/* ---- Independent FP64 math helpers for oracle verification ---- */
float gelu_tanh_ref(float x)
{
	const double xd = x;
	return static_cast<float>(
		0.5 * xd * (1.0 + std::tanh(0.7978845608028654 * (xd + 0.044715 * xd * xd * xd))));
}
float gelu_erf_ref(float x)
{
	return static_cast<float>(0.5 * x * (1.0 + std::erf(x * 0.7071067811865476)));
}
float clamp_val(float v, float lo, float hi)
{
	return std::min(hi, std::max(lo, v));
}

std::vector<float> matmul_ref(const std::vector<float> &X, size_t N, size_t K,
                              const std::vector<float> &W, const std::vector<float> &b, size_t M)
{
	std::vector<float> Y(N * M, 0.0f);
	for (size_t n = 0u; n < N; n++) {
		for (size_t m = 0u; m < M; m++) {
			double acc = b.empty() ? 0.0 : static_cast<double>(b[m]);
			for (size_t k = 0u; k < K; k++)
				acc += static_cast<double>(X[n * K + k]) * W[m * K + k];
			Y[n * M + m] = static_cast<float>(acc);
		}
	}
	return Y;
}

std::vector<float> rmsnorm_ref(const std::vector<float> &X, size_t N, size_t D,
                               const std::vector<float> &w, float eps)
{
	std::vector<float> Y(N * D);
	for (size_t n = 0u; n < N; n++) {
		double ss = 0.0;
		for (size_t d = 0u; d < D; d++)
			ss += static_cast<double>(X[n * D + d]) * X[n * D + d];
		const double inv = 1.0 / std::sqrt(ss / static_cast<double>(D) + eps);
		for (size_t d = 0u; d < D; d++)
			Y[n * D + d] =
				static_cast<float>(X[n * D + d] * inv * (w.empty() ? 1.0 : w[d]));
	}
	return Y;
}

std::vector<float> layernorm_ref(const std::vector<float> &X, size_t N, size_t D,
                                 const std::vector<float> &w, const std::vector<float> &b,
                                 float eps)
{
	std::vector<float> Y(N * D);
	for (size_t n = 0u; n < N; n++) {
		double mean = 0.0;
		for (size_t d = 0u; d < D; d++)
			mean += X[n * D + d];
		mean /= static_cast<double>(D);
		double var = 0.0;
		for (size_t d = 0u; d < D; d++) {
			const double diff = X[n * D + d] - mean;
			var += diff * diff;
		}
		var /= static_cast<double>(D);
		const double inv = 1.0 / std::sqrt(var + eps);
		for (size_t d = 0u; d < D; d++)
			Y[n * D + d] =
				static_cast<float>((X[n * D + d] - mean) * inv * w[d] + b[d]);
	}
	return Y;
}

/* ================================================================== */
/* Test 1: HF/MLX tensor mapping & config parsing                      */
/* ================================================================== */
void test_hf_mapping_and_config()
{
	std::string c;
	/* Gemma 4 tensor mapping (with & without model. prefix and .linear wrapper) */
	CHECK(hf_map_vision_tensor_name("vision_tower.patch_embedder.input_proj.weight", c) &&
	      c == "vision.patch_embed.weight");
	CHECK(hf_map_vision_tensor_name(
		      "model.vision_tower.patch_embedder.position_embedding_table", c) &&
	      c == "vision.pos_embed.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.std_bias", c) && c == "vision.std_bias");
	CHECK(hf_map_vision_tensor_name("vision_tower.std_scale", c) && c == "vision.std_scale");
	CHECK(hf_map_vision_tensor_name("embed_vision.embedding_projection.weight", c) &&
	      c == "vision.merger.input_proj.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.encoder.layers.3.input_layernorm.weight",
	                                c) &&
	      c == "vision.blk.3.ln1.weight");
	CHECK(hf_map_vision_tensor_name(
		      "vision_tower.encoder.layers.3.post_attention_layernorm.weight", c) &&
	      c == "vision.blk.3.post_attn_ln.weight");
	CHECK(hf_map_vision_tensor_name(
		      "vision_tower.encoder.layers.3.pre_feedforward_layernorm.weight", c) &&
	      c == "vision.blk.3.ln2.weight");
	CHECK(hf_map_vision_tensor_name(
		      "vision_tower.encoder.layers.3.post_feedforward_layernorm.weight", c) &&
	      c == "vision.blk.3.post_ffn_ln.weight");
	CHECK(hf_map_vision_tensor_name(
		      "vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight", c) &&
	      c == "vision.blk.0.attn_q.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.encoder.layers.0.self_attn.q_proj.input_min",
	                                c) &&
	      c == "vision.blk.0.attn_q.input_min");
	CHECK(hf_map_vision_tensor_name("vision_tower.encoder.layers.0.self_attn.q_proj.output_max",
	                                c) &&
	      c == "vision.blk.0.attn_q.output_max");
	CHECK(hf_map_vision_tensor_name("vision_tower.encoder.layers.0.self_attn.q_norm.weight",
	                                c) &&
	      c == "vision.blk.0.attn_q_norm.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.encoder.layers.0.self_attn.k_norm.weight",
	                                c) &&
	      c == "vision.blk.0.attn_k_norm.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight",
	                                c) &&
	      c == "vision.blk.0.mlp_gate.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.encoder.layers.0.mlp.down_proj.output_min",
	                                c) &&
	      c == "vision.blk.0.mlp_fc2.output_min");

	/* Llama 4 tensor mapping (zero collision between adapter.mlp.fc1 and multi_modal_projector.linear_1) */
	CHECK(hf_map_vision_tensor_name("vision_model.patch_embedding.linear.weight", c) &&
	      c == "vision.patch_embed.weight");
	CHECK(hf_map_vision_tensor_name("vision_model.class_embedding", c) &&
	      c == "vision.class_embed.weight");
	CHECK(hf_map_vision_tensor_name("vision_model.positional_embedding_vlm", c) &&
	      c == "vision.pos_embed.weight");
	CHECK(hf_map_vision_tensor_name("vision_model.layernorm_pre.weight", c) &&
	      c == "vision.pre_ln.weight");
	CHECK(hf_map_vision_tensor_name("vision_model.layernorm_post.bias", c) &&
	      c == "vision.post_ln.bias");
	CHECK(hf_map_vision_tensor_name("vision_model.model.layers.5.self_attn.q_proj.weight", c) &&
	      c == "vision.blk.5.attn_q.weight");
	CHECK(hf_map_vision_tensor_name("vision_model.vision_adapter.mlp.fc1.weight", c) &&
	      c == "vision.adapter.fc1.weight");
	CHECK(hf_map_vision_tensor_name("vision_model.vision_adapter.mlp.fc2.weight", c) &&
	      c == "vision.adapter.fc2.weight");
	CHECK(hf_map_vision_tensor_name("multi_modal_projector.linear_1.weight", c) &&
	      c == "vision.merger.fc1.weight");

	/* Gemma 4 config parsing */
	JsonValue gj;
	const std::string g_json = R"({
		"model_type": "gemma4",
		"image_token_id": 258880,
		"boi_token_id": 255999,
		"eoi_token_id": 258882,
		"text_config": { "hidden_size": 2816 },
		"vision_config": {
			"model_type": "gemma4_vision",
			"num_hidden_layers": 27,
			"hidden_size": 1152,
			"intermediate_size": 4304,
			"num_attention_heads": 16,
			"patch_size": 16,
			"pooling_kernel_size": 3,
			"default_output_length": 280,
			"position_embedding_size": 10240,
			"rms_norm_eps": 1e-6,
			"rope_parameters": { "rope_theta": 100.0 },
			"standardize": true,
			"use_clipped_linears": false
		}
	})";
	CHECK(json_parse(g_json, gj, nullptr) == 0);
	VisionConfig gv{};
	CHECK(hf_parse_vision_config("", gj, gv, nullptr) == 0);
	CHECK(gv.arch == VisionArch::Gemma4);
	CHECK(gv.norm_kind == VisionNormKind::RmsNorm);
	CHECK(gv.act_kind == VisionActKind::GeluTanhGated);
	CHECK(gv.pos_embed_kind == VisionPosEmbedKind::Learned2DAxialSum);
	CHECK(gv.projector_kind == VisionProjectorKind::Gemma4PoolRmsProj);
	CHECK(gv.has_4_norms && gv.has_qk_norm && gv.has_v_norm_weightless);
	CHECK(gv.standardize && !gv.use_clipped_linears);
	CHECK(gv.patch_embed_channels_last && gv.use_bidir_image_attn_swa);
	CHECK(gv.pooling_kernel_size == 3u && gv.default_output_length == 280u);
	CHECK(gv.num_position_embeddings == 10240u && gv.out_hidden_size == 2816u);
	CHECK(gv.image_token_id == 258880 && gv.vision_start_token_id == 255999 &&
	      gv.vision_end_token_id == 258882);
	CHECK_NEAR(gv.rope_theta, 100.0f, 1e-5f);
	CHECK_NEAR(gv.attn_scale_override, 1.0f, 1e-5f);

	/* Llama 4 config parsing */
	JsonValue lj;
	const std::string l_json = R"({
		"model_type": "llama4",
		"image_token_index": 200092,
		"text_config": { "hidden_size": 5120 },
		"vision_config": {
			"model_type": "llama4_vision_model",
			"num_hidden_layers": 34,
			"hidden_size": 1408,
			"intermediate_size": 5632,
			"num_attention_heads": 16,
			"image_size": 336,
			"patch_size": 14,
			"pixel_shuffle_ratio": 0.5,
			"vision_output_dim": 4096,
			"rope_theta": 10000.0
		}
	})";
	CHECK(json_parse(l_json, lj, nullptr) == 0);
	VisionConfig lv{};
	CHECK(hf_parse_vision_config("", lj, lv, nullptr) == 0);
	CHECK(lv.arch == VisionArch::Llama4);
	CHECK(lv.norm_kind == VisionNormKind::LayerNorm);
	CHECK(lv.act_kind == VisionActKind::GeluExact);
	CHECK(lv.pos_embed_kind == VisionPosEmbedKind::LearnedFixed1D);
	CHECK(lv.projector_kind == VisionProjectorKind::Llama4PixelShuffleProj);
	CHECK(lv.has_pre_norm && lv.has_post_norm && lv.has_cls_token_end);
	CHECK(lv.spatial_merge_size == 2u && lv.num_position_embeddings == 577u);
	CHECK(lv.out_hidden_size == 5120u && lv.image_token_id == 200092);
}

/* ================================================================== */
/* Test 2: Gemma 4 & Llama 4 preprocessors                             */
/* ================================================================== */
void test_preprocessors()
{
	/* Gemma 4 aspect-preserving resize */
	VisionConfig gcfg{};
	gcfg.arch = VisionArch::Gemma4;
	gcfg.patch_size = 16u;
	gcfg.pooling_kernel_size = 3u;
	gcfg.spatial_merge_size = 3u;
	gcfg.default_output_length = 280u;
	gcfg.in_channels = 3u;

	VisionGridGeometry g{};
	/* Square 1024x1024 with 280 soft tokens -> floor(sqrt(280)) = 16 -> 16*48 = 768 -> 256 soft tokens */
	CHECK(vision_compute_grid(gcfg, 1024u, 1024u, VisionDetailLevel::Auto, g) == 0);
	CHECK(g.resized_w == 768u && g.resized_h == 768u);
	CHECK(g.grid_w == 48u && g.grid_h == 48u);
	CHECK(g.merged_w == 16u && g.merged_h == 16u && g.n_visual_tokens == 256u);

	/* Wide 1920x1080 -> 16:9 aspect preserved, <= 280 soft tokens */
	CHECK(vision_compute_grid(gcfg, 1920u, 1080u, VisionDetailLevel::Auto, g) == 0);
	CHECK((g.resized_w % 48u) == 0u && (g.resized_h % 48u) == 0u);
	CHECK(g.resized_w > g.resized_h && g.n_visual_tokens <= 280u && g.n_visual_tokens > 0u);

	/* Extreme aspect 4000x50 -> clamps height to side_mult (48) without collapsing */
	CHECK(vision_compute_grid(gcfg, 4000u, 50u, VisionDetailLevel::Auto, g) == 0);
	CHECK(g.resized_h == 48u && g.resized_w >= 48u && g.n_visual_tokens <= 280u);

	/* Detail Low (<= 70) & High (<= 1120) */
	CHECK(vision_compute_grid(gcfg, 1024u, 1024u, VisionDetailLevel::Low, g) == 0);
	CHECK(g.n_visual_tokens <= 70u && g.n_visual_tokens == 64u); /* 8x8 */
	CHECK(vision_compute_grid(gcfg, 2048u, 2048u, VisionDetailLevel::High, g) == 0);
	CHECK(g.n_visual_tokens <= 1120u && g.n_visual_tokens == 1089u); /* 33x33 */

	/* Pixel scaling range [-1, 1] */
	DecodedImage img_g = make_test_image(96u, 96u);
	PreprocessedImage pg;
	CHECK(vision_preprocess_image(gcfg, img_g, VisionDetailLevel::Low, pg) == 0);
	float pmin = 1e9f, pmax = -1e9f;
	for (float v : pg.patches) {
		pmin = std::min(pmin, v);
		pmax = std::max(pmax, v);
	}
	CHECK(pmin >= -1.001f && pmax <= 1.001f && pmin < 0.0f && pmax > 0.0f);

	/* Llama 4 multi-tile + global tile */
	VisionConfig lcfg{};
	lcfg.arch = VisionArch::Llama4;
	lcfg.image_size = 336u;
	lcfg.patch_size = 14u;
	lcfg.spatial_merge_size = 2u;
	lcfg.max_tiles = 16u;
	lcfg.use_bilinear_resize = true;
	lcfg.in_channels = 3u;

	/* Small 200x200 fits in 1x1 tile -> no global tile (grid_t = 1) */
	CHECK(vision_compute_grid(lcfg, 200u, 200u, VisionDetailLevel::Auto, g) == 0);
	CHECK(g.tile_rows == 1u && g.tile_cols == 1u && g.grid_t == 1u);
	CHECK(g.n_visual_tokens == 144u && g.n_prompt_tokens == 147u);

	/* 672x336 -> 1x2 local tiles + 1 global tile = 3 tiles */
	CHECK(vision_compute_grid(lcfg, 672u, 336u, VisionDetailLevel::Auto, g) == 0);
	CHECK(g.tile_rows == 1u && g.tile_cols == 2u && g.grid_t == 3u);
	CHECK(g.n_visual_tokens == 432u);
	/* 3 framing + 144 global + 2*144 local + 1*(2-1) x_sep + 1 y_sep = 437 */
	CHECK(g.n_prompt_tokens == 437u);

	/* 672x672 -> 2x2 local + 1 global = 5 tiles */
	CHECK(vision_compute_grid(lcfg, 672u, 672u, VisionDetailLevel::Auto, g) == 0);
	CHECK(g.tile_rows == 2u && g.tile_cols == 2u && g.grid_t == 5u);
	CHECK(g.n_visual_tokens == 720u);

	/* Verify bottom-right zero padding on non-exact aspect (500x200 -> 1x2 = 336x672, fit=269x672) */
	DecodedImage img_l = make_test_image(500u, 200u);
	PreprocessedImage pl;
	CHECK(vision_preprocess_image(lcfg, img_l, VisionDetailLevel::Auto, pl) == 0);
	CHECK(pl.geom.tile_rows == 1u && pl.geom.tile_cols == 2u && pl.geom.grid_t == 3u);
	CHECK(pl.patches.size() == static_cast<size_t>(pl.geom.n_patches) * pl.patch_dim);
	/* Bottom-right pixel of tile 0 (row 23, col 0, py=13, px=0) lies in zero-padded region -> (0-0.5)/0.5 = -1.0 */
	const size_t pad_patch_idx = 23u * 24u + 0u;
	CHECK_NEAR(pl.patches[pad_patch_idx * pl.patch_dim + 13u * 14u + 0u], -1.0f, 1e-5f);
}

/* ================================================================== */
/* Test 3: Gemma 4 ViT CPU oracle (unclipped, clipped, HF + GGUF)     */
/* ================================================================== */
void test_gemma4_vit_oracle(bool use_clipped)
{
	const uint32_t P = 4u, K = 2u, D = 16u, I = 24u, O = 12u, H = 2u, hd = 8u;
	const uint32_t pos_size = 16u;
	const uint32_t patch_dim = 3u * P * P; /* 48 */

	/* Synthetic weights */
	auto patch_w_chw = det_vec(D * patch_dim, 101u);
	/* Build HWC version for HF input_proj */
	std::vector<float> patch_w_hwc(D * patch_dim);
	for (uint32_t d = 0u; d < D; d++)
		for (uint32_t py = 0u; py < P; py++)
			for (uint32_t px = 0u; px < P; px++)
				for (uint32_t c = 0u; c < 3u; c++)
					patch_w_hwc[d * patch_dim + (py * P + px) * 3u + c] =
						patch_w_chw[d * patch_dim + (c * P + py) * P + px];

	auto pos_table = det_vec(2u * pos_size * D, 102u);
	auto ln1_w = det_vec(D, 103u, 0.5f);
	for (float &v : ln1_w)
		v += 1.0f;
	auto post_attn_ln_w = det_vec(D, 104u, 0.5f);
	for (float &v : post_attn_ln_w)
		v += 1.0f;
	auto ln2_w = det_vec(D, 105u, 0.5f);
	for (float &v : ln2_w)
		v += 1.0f;
	auto post_ffn_ln_w = det_vec(D, 106u, 0.5f);
	for (float &v : post_ffn_ln_w)
		v += 1.0f;
	auto q_w = det_vec(D * D, 107u);
	auto k_w = det_vec(D * D, 108u);
	auto v_w = det_vec(D * D, 109u);
	auto o_w = det_vec(D * D, 110u);
	auto qn_w = det_vec(hd, 111u, 0.4f);
	for (float &v : qn_w)
		v += 1.0f;
	auto kn_w = det_vec(hd, 112u, 0.4f);
	for (float &v : kn_w)
		v += 1.0f;
	auto gate_w = det_vec(I * D, 113u);
	auto up_w = det_vec(I * D, 114u);
	auto down_w = det_vec(D * I, 115u);
	auto std_b = det_vec(D, 116u, 0.1f);
	auto std_s = det_vec(D, 117u, 0.2f);
	for (float &v : std_s)
		v += 1.0f;
	auto proj_w = det_vec(O * D, 118u);

	const float q_in_lo = -0.3f, q_in_hi = 0.3f, q_out_lo = -0.4f, q_out_hi = 0.4f;
	const float k_in_lo = -0.25f, k_in_hi = 0.25f, k_out_lo = -0.35f, k_out_hi = 0.35f;
	const float g_in_lo = -0.5f, g_in_hi = 0.5f, d_out_lo = -0.6f, d_out_hi = 0.6f;

	/* Populate SyntheticStore (GGUF-like CHW patch_w) */
	SyntheticStore store;
	store.has_vis = true;
	store.vis_cfg.arch = VisionArch::Gemma4;
	store.vis_cfg.norm_kind = VisionNormKind::RmsNorm;
	store.vis_cfg.act_kind = VisionActKind::GeluTanhGated;
	store.vis_cfg.pos_embed_kind = VisionPosEmbedKind::Learned2DAxialSum;
	store.vis_cfg.projector_kind = VisionProjectorKind::Gemma4PoolRmsProj;
	store.vis_cfg.has_4_norms = true;
	store.vis_cfg.has_qk_norm = true;
	store.vis_cfg.has_v_norm_weightless = true;
	store.vis_cfg.has_qkv_bias = false;
	store.vis_cfg.has_mlp_bias = false;
	store.vis_cfg.has_patch_bias = false;
	store.vis_cfg.use_clipped_linears = use_clipped;
	store.vis_cfg.standardize = true;
	store.vis_cfg.patch_embed_channels_last = true; /* test HWC -> CHW load permute */
	store.vis_cfg.depth = 1u;
	store.vis_cfg.hidden_size = D;
	store.vis_cfg.intermediate_size = I;
	store.vis_cfg.out_hidden_size = O;
	store.vis_cfg.num_heads = H;
	store.vis_cfg.patch_size = P;
	store.vis_cfg.pooling_kernel_size = K;
	store.vis_cfg.spatial_merge_size = K;
	store.vis_cfg.default_output_length = 4u; /* 2x2 pooled tokens -> 4x4 patches (16x16 px) */
	store.vis_cfg.num_position_embeddings = pos_size;
	store.vis_cfg.rope_theta = 100.0f;
	store.vis_cfg.norm_eps = 1e-6f;
	store.vis_cfg.attn_scale_override = 1.0f;

	store.add_f32("vision.patch_embed.weight", {patch_dim, D}, patch_w_hwc);
	store.add_f32("vision.pos_embed.weight", {D, 2u * pos_size}, pos_table);
	store.add_f32("vision.blk.0.ln1.weight", {D}, ln1_w);
	store.add_f32("vision.blk.0.post_attn_ln.weight", {D}, post_attn_ln_w);
	store.add_f32("vision.blk.0.ln2.weight", {D}, ln2_w);
	store.add_f32("vision.blk.0.post_ffn_ln.weight", {D}, post_ffn_ln_w);
	store.add_f32("vision.blk.0.attn_q.weight", {D, D}, q_w);
	store.add_f32("vision.blk.0.attn_k.weight", {D, D}, k_w);
	store.add_f32("vision.blk.0.attn_v.weight", {D, D}, v_w);
	store.add_f32("vision.blk.0.attn_out.weight", {D, D}, o_w);
	store.add_f32("vision.blk.0.attn_q_norm.weight", {hd}, qn_w);
	store.add_f32("vision.blk.0.attn_k_norm.weight", {hd}, kn_w);
	store.add_f32("vision.blk.0.mlp_gate.weight", {D, I}, gate_w);
	store.add_f32("vision.blk.0.mlp_up.weight", {D, I}, up_w);
	store.add_f32("vision.blk.0.mlp_fc2.weight", {I, D}, down_w);
	store.add_f32("vision.std_bias", {D}, std_b);
	store.add_f32("vision.std_scale", {D}, std_s);
	store.add_f32("vision.merger.input_proj.weight", {D, O}, proj_w);
	if (use_clipped) {
		store.add_f32("vision.blk.0.attn_q.input_min", {1u}, {q_in_lo});
		store.add_f32("vision.blk.0.attn_q.input_max", {1u}, {q_in_hi});
		store.add_f32("vision.blk.0.attn_q.output_min", {1u}, {q_out_lo});
		store.add_f32("vision.blk.0.attn_q.output_max", {1u}, {q_out_hi});
		store.add_f32("vision.blk.0.attn_k.input_min", {1u}, {k_in_lo});
		store.add_f32("vision.blk.0.attn_k.input_max", {1u}, {k_in_hi});
		store.add_f32("vision.blk.0.attn_k.output_min", {1u}, {k_out_lo});
		store.add_f32("vision.blk.0.attn_k.output_max", {1u}, {k_out_hi});
		store.add_f32("vision.blk.0.mlp_gate.input_min", {1u}, {g_in_lo});
		store.add_f32("vision.blk.0.mlp_gate.input_max", {1u}, {g_in_hi});
		store.add_f32("vision.blk.0.mlp_fc2.output_min", {1u}, {d_out_lo});
		store.add_f32("vision.blk.0.mlp_fc2.output_max", {1u}, {d_out_hi});
	}

	DecodedImage img = make_test_image(16u, 16u);
	PreprocessedImage prep;
	std::string err;
	CHECK(vision_preprocess_image(store.vis_cfg, img, VisionDetailLevel::Auto, prep, &err) ==
	      0);
	CHECK(prep.geom.grid_h == 4u && prep.geom.grid_w == 4u && prep.geom.n_visual_tokens == 4u);

	auto be = create_cpu_vision_backend();
	CHECK(be->load(store, store.vis_cfg, &err) == 0);
	VisionOutput out;
	CHECK(be->encode(prep, out, &err) == 0);
	CHECK(out.n_tokens == 4u && out.d_model == O && out.grid_h == 2u && out.grid_w == 2u);

	/* Independent mathematical oracle */
	const size_t N = 16u;
	auto x = matmul_ref(prep.patches, N, patch_dim, patch_w_chw, {}, D);
	for (uint32_t h = 0u; h < 4u; h++)
		for (uint32_t w = 0u; w < 4u; w++)
			for (uint32_t d = 0u; d < D; d++)
				x[(h * 4u + w) * D + d] +=
					pos_table[w * D + d] + pos_table[(pos_size + h) * D + d];

	auto h1 = rmsnorm_ref(x, N, D, ln1_w, 1e-6f);
	auto hq_in = h1, hk_in = h1;
	if (use_clipped) {
		for (float &v : hq_in)
			v = clamp_val(v, q_in_lo, q_in_hi);
		for (float &v : hk_in)
			v = clamp_val(v, k_in_lo, k_in_hi);
	}
	auto Q = matmul_ref(hq_in, N, D, q_w, {}, D);
	auto K_m = matmul_ref(hk_in, N, D, k_w, {}, D);
	auto V = matmul_ref(h1, N, D, v_w, {}, D);
	if (use_clipped) {
		for (float &v : Q)
			v = clamp_val(v, q_out_lo, q_out_hi);
		for (float &v : K_m)
			v = clamp_val(v, k_out_lo, k_out_hi);
	}
	/* Per-head Q/K/V RMSNorm */
	Q = rmsnorm_ref(Q, N * H, hd, qn_w, 1e-6f);
	K_m = rmsnorm_ref(K_m, N * H, hd, kn_w, 1e-6f);
	V = rmsnorm_ref(V, N * H, hd, {}, 1e-6f);
	/* 2D axial NeoX RoPE (spatial_dim = 4, pairs = 2, theta = 100) */
	auto apply_g4_rope = [&](std::vector<float> &T) {
		const size_t sp = hd / 2u, pr = sp / 2u;
		for (uint32_t py = 0u; py < 4u; py++) {
			for (uint32_t px = 0u; px < 4u; px++) {
				const size_t tok = py * 4u + px;
				for (uint32_t hh = 0u; hh < H; hh++) {
					float *v = &T[(tok * H + hh) * hd];
					for (size_t i = 0u; i < pr; i++) {
						const double inv = std::pow(
							100.0, -2.0 * i / static_cast<double>(sp));
						const float cx =
							static_cast<float>(std::cos(px * inv));
						const float sx =
							static_cast<float>(std::sin(px * inv));
						const float ax = v[i], bx = v[i + pr];
						v[i] = ax * cx - bx * sx;
						v[i + pr] = bx * cx + ax * sx;

						const float cy =
							static_cast<float>(std::cos(py * inv));
						const float sy =
							static_cast<float>(std::sin(py * inv));
						const float ay = v[sp + i], by = v[sp + i + pr];
						v[sp + i] = ay * cy - by * sy;
						v[sp + i + pr] = by * cy + ay * sy;
					}
				}
			}
		}
	};
	apply_g4_rope(Q);
	apply_g4_rope(K_m);

	/* Bidirectional MHA, scale = 1.0 */
	std::vector<float> ctx(N * D, 0.0f);
	for (size_t qi = 0u; qi < N; qi++) {
		for (size_t hh = 0u; hh < H; hh++) {
			std::vector<double> sc(N);
			double mx = -1e30;
			for (size_t ki = 0u; ki < N; ki++) {
				double s = 0.0;
				for (size_t d = 0u; d < hd; d++)
					s += Q[(qi * H + hh) * hd + d] *
					     K_m[(ki * H + hh) * hd + d];
				sc[ki] = s; /* scale = 1.0 */
				mx = std::max(mx, s);
			}
			double sum = 0.0;
			for (size_t ki = 0u; ki < N; ki++) {
				sc[ki] = std::exp(sc[ki] - mx);
				sum += sc[ki];
			}
			for (size_t ki = 0u; ki < N; ki++) {
				const double p = sc[ki] / sum;
				for (size_t d = 0u; d < hd; d++)
					ctx[(qi * H + hh) * hd + d] +=
						static_cast<float>(p * V[(ki * H + hh) * hd + d]);
			}
		}
	}
	auto attn_out = rmsnorm_ref(matmul_ref(ctx, N, D, o_w, {}, D), N, D, post_attn_ln_w, 1e-6f);
	for (size_t i = 0u; i < x.size(); i++)
		x[i] += attn_out[i];

	auto h2 = rmsnorm_ref(x, N, D, ln2_w, 1e-6f);
	auto hg_in = h2;
	if (use_clipped)
		for (float &v : hg_in)
			v = clamp_val(v, g_in_lo, g_in_hi);
	auto mg = matmul_ref(hg_in, N, D, gate_w, {}, I);
	auto mu = matmul_ref(h2, N, D, up_w, {}, I);
	std::vector<float> mact(N * I);
	for (size_t i = 0u; i < N * I; i++)
		mact[i] = gelu_tanh_ref(mg[i]) * mu[i];
	auto md = matmul_ref(mact, N, I, down_w, {}, D);
	if (use_clipped)
		for (float &v : md)
			v = clamp_val(v, d_out_lo, d_out_hi);
	auto ffn_out = rmsnorm_ref(md, N, D, post_ffn_ln_w, 1e-6f);
	for (size_t i = 0u; i < x.size(); i++)
		x[i] += ffn_out[i];

	/* 2x2 avg pool * sqrt(D) -> standardize -> weightless RMSNorm -> proj */
	std::vector<float> pooled(4u * D, 0.0f);
	const float sp = std::sqrt(static_cast<float>(D)) / 4.0f;
	for (uint32_t ph = 0u; ph < 2u; ph++)
		for (uint32_t pw = 0u; pw < 2u; pw++)
			for (uint32_t d = 0u; d < D; d++) {
				double s = 0.0;
				for (uint32_t kh = 0u; kh < 2u; kh++)
					for (uint32_t kw = 0u; kw < 2u; kw++)
						s += x[((ph * 2u + kh) * 4u + (pw * 2u + kw)) * D +
						       d];
				pooled[(ph * 2u + pw) * D + d] =
					(static_cast<float>(s) * sp - std_b[d]) * std_s[d];
			}
	auto ref_emb = matmul_ref(rmsnorm_ref(pooled, 4u, D, {}, 1e-6f), 4u, D, proj_w, {}, O);

	double max_diff = 0.0;
	for (size_t i = 0u; i < ref_emb.size(); i++)
		max_diff = std::max(max_diff,
		                    std::fabs(static_cast<double>(out.embeddings[i]) - ref_emb[i]));
	CHECK(max_diff < 1e-4);

	/* Also verify GGUF gemma4v mmproj loader produces identical output when !use_clipped */
	if (!use_clipped) {
		const std::string gpath =
			"/tmp/cinder_ws1e_gemma4v_" + std::to_string(::getpid()) + ".gguf";
		std::vector<GgufKv> kvs = {
			{"general.architecture", 8u, 0, 0, 0, "clip"},
			{"clip.has_vision_encoder", 7u, 0, 0, 1, ""},
			{"clip.projector_type", 8u, 0, 0, 0, "gemma4v"},
			{"clip.vision.block_count", 4u, 1u, 0, 0, ""},
			{"clip.vision.embedding_length", 4u, D, 0, 0, ""},
			{"clip.vision.feed_forward_length", 4u, I, 0, 0, ""},
			{"clip.vision.projection_dim", 4u, O, 0, 0, ""},
			{"clip.vision.attention.head_count", 4u, H, 0, 0, ""},
			{"clip.vision.patch_size", 4u, P, 0, 0, ""},
			{"clip.vision.projection_scale_factor", 4u, K, 0, 0, ""},
			{"clip.vision.mm_tokens_per_image", 4u, 4u, 0, 0, ""},
			{"clip.vision.rope_theta", 6u, 0, 100.0f, 0, ""},
		};
		std::vector<GgufTensor> gts = {
			{"v.patch_embd.weight", {P, P, 3u, D}, patch_w_chw},
			{"v.position_embd.weight", {D, pos_size, 2u}, pos_table},
			{"v.blk.0.ln1.weight", {D}, ln1_w},
			{"v.blk.0.attn_post_norm.weight", {D}, post_attn_ln_w},
			{"v.blk.0.ln2.weight", {D}, ln2_w},
			{"v.blk.0.ffn_post_norm.weight", {D}, post_ffn_ln_w},
			{"v.blk.0.attn_q.weight", {D, D}, q_w},
			{"v.blk.0.attn_k.weight", {D, D}, k_w},
			{"v.blk.0.attn_v.weight", {D, D}, v_w},
			{"v.blk.0.attn_out.weight", {D, D}, o_w},
			{"v.blk.0.attn_q_norm.weight", {hd}, qn_w},
			{"v.blk.0.attn_k_norm.weight", {hd}, kn_w},
			{"v.blk.0.ffn_gate.weight", {D, I}, gate_w},
			{"v.blk.0.ffn_up.weight", {D, I}, up_w},
			{"v.blk.0.ffn_down.weight", {I, D}, down_w},
			{"v.std_bias", {D}, std_b},
			{"v.std_scale", {D}, std_s},
			{"mm.input_projection.weight", {D, O}, proj_w},
		};
		CHECK(write_gguf_v3(gpath, kvs, gts));
		GgufFile gf;
		CHECK(gf.open(gpath, &err) == 0);
		CHECK(gf.has_vision_weights());
		VisionConfig gvc{};
		CHECK(gf.parse_vision_config(gvc, &err) == 0);
		CHECK(gvc.arch == VisionArch::Gemma4 && !gvc.patch_embed_channels_last &&
		      gvc.standardize);
		auto be2 = create_cpu_vision_backend();
		CHECK(be2->load(gf, gvc, &err) == 0);
		VisionOutput out2;
		CHECK(be2->encode(prep, out2, &err) == 0);
		double diff_gguf = 0.0;
		for (size_t i = 0u; i < ref_emb.size(); i++)
			diff_gguf = std::max(
				diff_gguf,
				std::fabs(static_cast<double>(out2.embeddings[i]) - ref_emb[i]));
		CHECK(diff_gguf < 1e-4);
		std::filesystem::remove(gpath);
	}
}

/* ================================================================== */
/* Test 4: Llama 4 ViT CPU oracle (multi-tile + GGUF llama4 mmproj)   */
/* ================================================================== */
void test_llama4_vit_oracle()
{
	const uint32_t S = 16u, P = 4u, m = 2u, D = 16u, I = 24u, H = 2u, hd = 8u;
	const uint32_t tile_grid = S / P;                 /* 4 */
	const uint32_t patch_seg = tile_grid * tile_grid; /* 16 */
	const uint32_t seg_len = patch_seg + 1u;          /* 17 (+CLS) */
	const uint32_t patch_dim = 3u * P * P;            /* 48 */
	const uint32_t ad_in = m * m * D;                 /* 64 */
	const uint32_t ad_mid = 20u;
	const uint32_t ad_out = 18u;
	const uint32_t O = 14u;

	auto patch_w = det_vec(D * patch_dim, 201u);
	auto cls_w = det_vec(D, 202u);
	auto pos_w = det_vec(seg_len * D, 203u);
	auto pre_w = det_vec(D, 204u, 0.3f);
	for (float &v : pre_w)
		v += 1.0f;
	auto pre_b = det_vec(D, 205u, 0.1f);
	auto post_w = det_vec(D, 206u, 0.3f);
	for (float &v : post_w)
		v += 1.0f;
	auto post_b = det_vec(D, 207u, 0.1f);
	auto ln1_w = det_vec(D, 208u, 0.3f);
	for (float &v : ln1_w)
		v += 1.0f;
	auto ln1_b = det_vec(D, 209u, 0.1f);
	auto ln2_w = det_vec(D, 210u, 0.3f);
	for (float &v : ln2_w)
		v += 1.0f;
	auto ln2_b = det_vec(D, 211u, 0.1f);
	auto q_w = det_vec(D * D, 212u), q_b = det_vec(D, 213u, 0.1f);
	auto k_w = det_vec(D * D, 214u), k_b = det_vec(D, 215u, 0.1f);
	auto v_w = det_vec(D * D, 216u), v_b = det_vec(D, 217u, 0.1f);
	auto o_w = det_vec(D * D, 218u), o_b = det_vec(D, 219u, 0.1f);
	auto fc1_w = det_vec(I * D, 220u), fc1_b = det_vec(I, 221u, 0.1f);
	auto fc2_w = det_vec(D * I, 222u), fc2_b = det_vec(D, 223u, 0.1f);
	auto ad1_w = det_vec(ad_mid * ad_in, 224u);
	auto ad2_w = det_vec(ad_out * ad_mid, 225u);
	auto mp_w = det_vec(O * ad_out, 226u);

	const std::string gpath = "/tmp/cinder_ws1e_llama4_" + std::to_string(::getpid()) + ".gguf";
	std::vector<GgufKv> kvs = {
		{"general.architecture", 8u, 0, 0, 0, "clip"},
		{"clip.has_vision_encoder", 7u, 0, 0, 1, ""},
		{"clip.projector_type", 8u, 0, 0, 0, "llama4"},
		{"clip.vision.block_count", 4u, 1u, 0, 0, ""},
		{"clip.vision.embedding_length", 4u, D, 0, 0, ""},
		{"clip.vision.feed_forward_length", 4u, I, 0, 0, ""},
		{"clip.vision.projection_dim", 4u, O, 0, 0, ""},
		{"clip.vision.attention.head_count", 4u, H, 0, 0, ""},
		{"clip.vision.patch_size", 4u, P, 0, 0, ""},
		{"clip.vision.image_size", 4u, S, 0, 0, ""},
		{"clip.vision.projection_scale_factor", 4u, m, 0, 0, ""},
		{"clip.vision.rope_theta", 6u, 0, 10000.0f, 0, ""},
	};
	std::vector<GgufTensor> gts = {
		{"v.patch_embd.weight", {P, P, 3u, D}, patch_w},
		{"v.class_embd", {D}, cls_w},
		{"v.position_embd.weight", {D, seg_len}, pos_w},
		{"v.pre_ln.weight", {D}, pre_w},
		{"v.pre_ln.bias", {D}, pre_b},
		{"v.post_ln.weight", {D}, post_w},
		{"v.post_ln.bias", {D}, post_b},
		{"v.blk.0.ln1.weight", {D}, ln1_w},
		{"v.blk.0.ln1.bias", {D}, ln1_b},
		{"v.blk.0.ln2.weight", {D}, ln2_w},
		{"v.blk.0.ln2.bias", {D}, ln2_b},
		{"v.blk.0.attn_q.weight", {D, D}, q_w},
		{"v.blk.0.attn_q.bias", {D}, q_b},
		{"v.blk.0.attn_k.weight", {D, D}, k_w},
		{"v.blk.0.attn_k.bias", {D}, k_b},
		{"v.blk.0.attn_v.weight", {D, D}, v_w},
		{"v.blk.0.attn_v.bias", {D}, v_b},
		{"v.blk.0.attn_out.weight", {D, D}, o_w},
		{"v.blk.0.attn_out.bias", {D}, o_b},
		{"v.blk.0.ffn_up.weight", {D, I}, fc1_w},
		{"v.blk.0.ffn_up.bias", {I}, fc1_b},
		{"v.blk.0.ffn_down.weight", {I, D}, fc2_w},
		{"v.blk.0.ffn_down.bias", {D}, fc2_b},
		{"mm.model.mlp.1.weight", {ad_in, ad_mid}, ad1_w},
		{"mm.model.mlp.2.weight", {ad_mid, ad_out}, ad2_w},
		{"mm.model.fc.weight", {ad_out, O}, mp_w},
	};
	CHECK(write_gguf_v3(gpath, kvs, gts));

	GgufFile gf;
	std::string err;
	CHECK(gf.open(gpath, &err) == 0);
	VisionConfig vcfg{};
	CHECK(gf.parse_vision_config(vcfg, &err) == 0);
	CHECK(vcfg.arch == VisionArch::Llama4 && vcfg.has_cls_token_end && vcfg.has_pre_norm &&
	      vcfg.has_post_norm);

	/* 32x16 image -> 1x2 local tiles + 1 global tile = 3 tiles -> 3 * 4 = 12 visual tokens */
	DecodedImage img = make_test_image(32u, 16u);
	PreprocessedImage prep;
	CHECK(vision_preprocess_image(vcfg, img, VisionDetailLevel::Auto, prep, &err) == 0);
	CHECK(prep.geom.grid_t == 3u && prep.geom.tile_rows == 1u && prep.geom.tile_cols == 2u);
	CHECK(prep.geom.n_visual_tokens == 12u);

	auto be = create_cpu_vision_backend();
	CHECK(be->load(gf, vcfg, &err) == 0);
	VisionOutput out;
	CHECK(be->encode(prep, out, &err) == 0);
	CHECK(out.n_tokens == 12u && out.d_model == O && out.grid_t == 3u && out.grid_h == 2u &&
	      out.grid_w == 2u);

	/* Independent per-tile mathematical oracle */
	const size_t n_tiles = 3u;
	std::vector<float> ref_emb;
	ref_emb.reserve(n_tiles * 4u * O);
	for (size_t t = 0u; t < n_tiles; t++) {
		std::vector<float> tpatches(prep.patches.begin() + t * patch_seg * patch_dim,
		                            prep.patches.begin() +
		                                    (t + 1u) * patch_seg * patch_dim);
		auto xp = matmul_ref(tpatches, patch_seg, patch_dim, patch_w, {}, D);
		std::vector<float> x(seg_len * D);
		std::memcpy(x.data(), xp.data(), patch_seg * D * sizeof(float));
		std::memcpy(x.data() + patch_seg * D, cls_w.data(), D * sizeof(float));
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += pos_w[i];
		x = layernorm_ref(x, seg_len, D, pre_w, pre_b, 1e-5f);

		auto h1 = layernorm_ref(x, seg_len, D, ln1_w, ln1_b, 1e-5f);
		auto Q = matmul_ref(h1, seg_len, D, q_w, q_b, D);
		auto Km = matmul_ref(h1, seg_len, D, k_w, k_b, D);
		auto V = matmul_ref(h1, seg_len, D, v_w, v_b, D);

		/* Llama 4 2D complex interleaved RoPE: 1-based (x+1, y+1), 0 on CLS */
		auto apply_l4_rope = [&](std::vector<float> &T) {
			const size_t fdim = hd / 2u, np = fdim / 2u;
			for (size_t tok = 0u; tok < seg_len; tok++) {
				const uint32_t px =
					(tok < patch_seg)
						? static_cast<uint32_t>((tok % tile_grid) + 1u)
						: 0u;
				const uint32_t py =
					(tok < patch_seg)
						? static_cast<uint32_t>((tok / tile_grid) + 1u)
						: 0u;
				for (size_t hh = 0u; hh < H; hh++) {
					float *v = &T[(tok * H + hh) * hd];
					for (size_t j = 0u; j < hd / 2u; j++) {
						const size_t k = (j < np) ? j : (j - np);
						const double inv = std::pow(
							10000.0,
							-2.0 * k / static_cast<double>(fdim));
						const double ang = ((j < np) ? px : py) * inv;
						const float c = static_cast<float>(std::cos(ang));
						const float s = static_cast<float>(std::sin(ang));
						const float a = v[2u * j], b = v[2u * j + 1u];
						v[2u * j] = a * c - b * s;
						v[2u * j + 1u] = a * s + b * c;
					}
				}
			}
		};
		apply_l4_rope(Q);
		apply_l4_rope(Km);

		const double sc_scale = 1.0 / std::sqrt(static_cast<double>(hd));
		std::vector<float> ctx(seg_len * D, 0.0f);
		for (size_t qi = 0u; qi < seg_len; qi++) {
			for (size_t hh = 0u; hh < H; hh++) {
				std::vector<double> sc(seg_len);
				double mx = -1e30;
				for (size_t ki = 0u; ki < seg_len; ki++) {
					double s = 0.0;
					for (size_t d = 0u; d < hd; d++)
						s += Q[(qi * H + hh) * hd + d] *
						     Km[(ki * H + hh) * hd + d];
					sc[ki] = s * sc_scale;
					mx = std::max(mx, sc[ki]);
				}
				double sum = 0.0;
				for (size_t ki = 0u; ki < seg_len; ki++) {
					sc[ki] = std::exp(sc[ki] - mx);
					sum += sc[ki];
				}
				for (size_t ki = 0u; ki < seg_len; ki++) {
					const double p = sc[ki] / sum;
					for (size_t d = 0u; d < hd; d++)
						ctx[(qi * H + hh) * hd + d] += static_cast<float>(
							p * V[(ki * H + hh) * hd + d]);
				}
			}
		}
		auto ao = matmul_ref(ctx, seg_len, D, o_w, o_b, D);
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += ao[i];

		auto h2 = layernorm_ref(x, seg_len, D, ln2_w, ln2_b, 1e-5f);
		auto m1 = matmul_ref(h2, seg_len, D, fc1_w, fc1_b, I);
		for (float &v : m1)
			v = gelu_erf_ref(v);
		auto m2 = matmul_ref(m1, seg_len, I, fc2_w, fc2_b, D);
		for (size_t i = 0u; i < x.size(); i++)
			x[i] += m2[i];
		x = layernorm_ref(x, seg_len, D, post_w, post_b, 1e-5f);

		/* Drop CLS, PixelShuffle(0.5), fc1 -> GELU -> fc2 -> GELU -> linear_1 */
		std::vector<float> shuf(4u * ad_in);
		for (uint32_t bh = 0u; bh < 2u; bh++)
			for (uint32_t bw = 0u; bw < 2u; bw++)
				for (uint32_t kh = 0u; kh < 2u; kh++)
					for (uint32_t kw = 0u; kw < 2u; kw++)
						std::memcpy(shuf.data() + ((bh * 2u + bw) * 4u +
						                           (kh * 2u + kw)) *
						                                  D,
						            x.data() + ((bh * 2u + kh) * 4u +
						                        (bw * 2u + kw)) *
						                               D,
						            D * sizeof(float));
		auto a1 = matmul_ref(shuf, 4u, ad_in, ad1_w, {}, ad_mid);
		for (float &v : a1)
			v = gelu_erf_ref(v);
		auto a2 = matmul_ref(a1, 4u, ad_mid, ad2_w, {}, ad_out);
		for (float &v : a2)
			v = gelu_erf_ref(v);
		auto proj = matmul_ref(a2, 4u, ad_out, mp_w, {}, O);
		ref_emb.insert(ref_emb.end(), proj.begin(), proj.end());
	}

	double max_diff = 0.0;
	for (size_t i = 0u; i < ref_emb.size(); i++)
		max_diff = std::max(max_diff,
		                    std::fabs(static_cast<double>(out.embeddings[i]) - ref_emb[i]));
	CHECK(max_diff < 1e-4);
	std::filesystem::remove(gpath);
}

/* ================================================================== */
/* Test 5: Gemma 4 safetensors end-to-end store loading (no strip!)    */
/* ================================================================== */
void test_safetensors_gemma4_vision_not_stripped()
{
	const std::string dir = "/tmp/cinder_ws1e_g4st_" + std::to_string(::getpid());
	std::filesystem::create_directories(dir);
	const uint32_t D = 16u, I = 24u, O = 16u, P = 4u, pos_size = 8u, V = 32u;

	const std::string cfg_json = R"({
		"model_type": "gemma4",
		"image_token_id": 10,
		"boi_token_id": 8,
		"eoi_token_id": 9,
		"text_config": {
			"model_type": "gemma4_text",
			"vocab_size": 32,
			"hidden_size": 16,
			"intermediate_size": 24,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 1,
			"head_dim": 8,
			"global_head_dim": 8,
			"layer_types": ["full_attention"],
			"rms_norm_eps": 1e-6,
			"tie_word_embeddings": true
		},
		"vision_config": {
			"model_type": "gemma4_vision",
			"num_hidden_layers": 1,
			"hidden_size": 16,
			"intermediate_size": 24,
			"num_attention_heads": 2,
			"patch_size": 4,
			"pooling_kernel_size": 2,
			"default_output_length": 4,
			"position_embedding_size": 8,
			"rms_norm_eps": 1e-6,
			"rope_parameters": { "rope_theta": 100.0 },
			"standardize": true,
			"use_clipped_linears": false
		}
	})";
	{
		std::ofstream ofs(dir + "/config.json");
		ofs << cfg_json;
	}
	std::vector<StTensor> ts = {
		{"model.language_model.embed_tokens.weight", {V, O}, det_vec(V * O, 1u)},
		{"model.language_model.norm.weight", {O}, std::vector<float>(O, 1.0f)},
		{"model.language_model.layers.0.input_layernorm.weight",
	         {O},
	         std::vector<float>(O, 1.0f)},
		{"model.language_model.layers.0.post_attention_layernorm.weight",
	         {O},
	         std::vector<float>(O, 1.0f)},
		{"model.language_model.layers.0.pre_feedforward_layernorm.weight",
	         {O},
	         std::vector<float>(O, 1.0f)},
		{"model.language_model.layers.0.post_feedforward_layernorm.weight",
	         {O},
	         std::vector<float>(O, 1.0f)},
		{"model.language_model.layers.0.self_attn.q_proj.weight",
	         {16u, O},
	         det_vec(16u * O, 2u)},
		{"model.language_model.layers.0.self_attn.k_proj.weight",
	         {8u, O},
	         det_vec(8u * O, 3u)},
		{"model.language_model.layers.0.self_attn.v_proj.weight",
	         {8u, O},
	         det_vec(8u * O, 4u)},
		{"model.language_model.layers.0.self_attn.o_proj.weight",
	         {O, 16u},
	         det_vec(O * 16u, 5u)},
		{"model.language_model.layers.0.self_attn.q_norm.weight",
	         {8u},
	         std::vector<float>(8u, 1.0f)},
		{"model.language_model.layers.0.self_attn.k_norm.weight",
	         {8u},
	         std::vector<float>(8u, 1.0f)},
		{"model.language_model.layers.0.mlp.gate_proj.weight", {I, O}, det_vec(I * O, 6u)},
		{"model.language_model.layers.0.mlp.up_proj.weight", {I, O}, det_vec(I * O, 7u)},
		{"model.language_model.layers.0.mlp.down_proj.weight", {O, I}, det_vec(O * I, 8u)},
		{"vision_tower.patch_embedder.input_proj.weight",
	         {D, 3u * P * P},
	         det_vec(D * 3u * P * P, 9u)},
		{"vision_tower.patch_embedder.position_embedding_table",
	         {2u, pos_size, D},
	         det_vec(2u * pos_size * D, 10u)},
		{"vision_tower.std_bias", {D}, std::vector<float>(D, 0.0f)},
		{"vision_tower.std_scale", {D}, std::vector<float>(D, 1.0f)},
		{"vision_tower.encoder.layers.0.input_layernorm.weight",
	         {D},
	         std::vector<float>(D, 1.0f)},
		{"vision_tower.encoder.layers.0.post_attention_layernorm.weight",
	         {D},
	         std::vector<float>(D, 1.0f)},
		{"vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight",
	         {D},
	         std::vector<float>(D, 1.0f)},
		{"vision_tower.encoder.layers.0.post_feedforward_layernorm.weight",
	         {D},
	         std::vector<float>(D, 1.0f)},
		{"vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
	         {D, D},
	         det_vec(D * D, 11u)},
		{"vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight",
	         {D, D},
	         det_vec(D * D, 12u)},
		{"vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight",
	         {D, D},
	         det_vec(D * D, 13u)},
		{"vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight",
	         {D, D},
	         det_vec(D * D, 14u)},
		{"vision_tower.encoder.layers.0.self_attn.q_norm.weight",
	         {8u},
	         std::vector<float>(8u, 1.0f)},
		{"vision_tower.encoder.layers.0.self_attn.k_norm.weight",
	         {8u},
	         std::vector<float>(8u, 1.0f)},
		{"vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight",
	         {I, D},
	         det_vec(I * D, 15u)},
		{"vision_tower.encoder.layers.0.mlp.up_proj.linear.weight",
	         {I, D},
	         det_vec(I * D, 16u)},
		{"vision_tower.encoder.layers.0.mlp.down_proj.linear.weight",
	         {D, I},
	         det_vec(D * I, 17u)},
		{"embed_vision.embedding_projection.weight", {O, D}, det_vec(O * D, 18u)},
	};
	CHECK(write_safetensors_file(dir + "/model.safetensors", ts));

	std::string err;
	std::unique_ptr<ModelStore> st;
	CHECK(open_model_store(dir, st, &err) == 0 && st != nullptr);
	if (st) {
		CHECK(st->has_vision_weights());
		VisionConfig vcfg{};
		CHECK(st->parse_vision_config(vcfg, &err) == 0);
		CHECK(vcfg.arch == VisionArch::Gemma4 && vcfg.patch_embed_channels_last);
		auto be = create_cpu_vision_backend();
		CHECK(be->load(*st, vcfg, &err) == 0);
		PreprocessedImage prep;
		CHECK(vision_preprocess_image(vcfg, make_test_image(16u, 16u),
		                              VisionDetailLevel::Auto, prep, &err) == 0);
		VisionOutput out;
		CHECK(be->encode(prep, out, &err) == 0);
		CHECK(out.n_tokens == 4u && out.d_model == O);
	}
	std::filesystem::remove_all(dir);
}

/* ================================================================== */
/* Test 6: Gemma 4 text-decoder SWA blockwise bidirectional attention  */
/* ================================================================== */
void test_cpu_swa_bidirectional_mask()
{
	auto run_case = [](uint32_t sliding_window, const std::vector<uint32_t> &bidir_max_k,
	                   float perturb_tok3, std::vector<float> &out_h1,
	                   std::vector<float> &out_h0) {
		const uint32_t D = 16u, I = 24u, V = 32u, H = 2u, KVH = 1u, hd = 8u;
		SyntheticStore st;
		st.model_cfg.arch = ArchKind::Gemma4;
		st.model_cfg.n_layers = 1u;
		st.model_cfg.d_model = D;
		st.model_cfg.d_ff = I;
		st.model_cfg.vocab_size = V;
		st.model_cfg.n_heads = H;
		st.model_cfg.n_kv_heads = KVH;
		st.model_cfg.head_dim = hd;
		st.model_cfg.max_seq_len = 64u;
		st.model_cfg.rms_eps = 1e-6f;
		st.model_cfg.rope_theta = 10000.0f;
		st.model_cfg.rope_neox = true;
		st.model_cfg.has_qk_norm = true;
		st.model_cfg.has_v_norm_weightless = true;
		st.model_cfg.has_post_norms = true;
		st.model_cfg.ffn_act = FfnActivation::GeGluTanh;
		st.model_cfg.attn_scale_override = 1.0f;
		st.model_cfg.embed_scale = std::sqrt(static_cast<float>(D));
		st.model_cfg.sliding_window = sliding_window;
		st.model_cfg.layer_sliding_windows = {sliding_window};
		st.model_cfg.layer_kinds = {LayerKind::FullAttention};

		st.add_f32("token_embd.weight", {D, V}, det_vec(V * D, 301u));
		st.add_f32("output.weight", {D, V}, det_vec(V * D, 309u));
		st.add_f32("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("blk.0.attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("blk.0.post_attention_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("blk.0.ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("blk.0.post_ffw_norm.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32("blk.0.attn_q.weight", {D, H * hd}, det_vec(H * hd * D, 302u));
		st.add_f32("blk.0.attn_k.weight", {D, KVH * hd}, det_vec(KVH * hd * D, 303u));
		st.add_f32("blk.0.attn_v.weight", {D, KVH * hd}, det_vec(KVH * hd * D, 304u));
		st.add_f32("blk.0.attn_output.weight", {H * hd, D}, det_vec(D * H * hd, 305u));
		st.add_f32("blk.0.attn_q_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		st.add_f32("blk.0.attn_k_norm.weight", {hd}, std::vector<float>(hd, 1.0f));
		st.add_f32("blk.0.ffn_gate.weight", {D, I}, det_vec(I * D, 306u));
		st.add_f32("blk.0.ffn_up.weight", {D, I}, det_vec(I * D, 307u));
		st.add_f32("blk.0.ffn_down.weight", {I, D}, det_vec(D * I, 308u));

		auto be = create_cpu_backend();
		const int lrc = be->load_model(st, st.model_cfg, 0u, 1u, true, true);
		if (lrc != 0)
			std::fprintf(stderr, "load_model rc=%d\n", lrc);
		CHECK(lrc == 0);
		CHECK(be->alloc_state(64u) == 0);

		const int32_t toks[6] = {1, 2, 3, 4, 5, 6};
		CHECK(be->embed_tokens(toks, 6u) == 0);
		if (perturb_tok3 != 0.0f) {
			const uint32_t idx = 3u;
			std::vector<float> emb(D, perturb_tok3);
			CHECK(be->inject_token_embeddings(6u, &idx, emb.data(), 1u) == 0);
		}
		if (!bidir_max_k.empty())
			CHECK(be->set_bidir_attention_spans(bidir_max_k.data(), 6u) == 0);
		CHECK(be->run_layer_range_slot(0u, 1u, 0u, 0u, 6u) == 0);

		std::vector<float> logits(6u * V);
		CHECK(be->final_norm_and_lm_head(6u, false, logits.data()) == 0);
		out_h0.assign(logits.begin(), logits.begin() + V);
		out_h1.assign(logits.begin() + V, logits.begin() + 2u * V);
	};

	const std::vector<uint32_t> mask = {0u, 3u, 3u, 3u, 4u, 5u}; /* span [1, 4) */
	std::vector<float> h1_base, h0_base, h1_pert, h0_pert;

	/* SWA layer (W=32) with bidirectional mask: perturbing token 3 MUST affect token 1, NOT token 0 */
	run_case(32u, mask, 0.0f, h1_base, h0_base);
	run_case(32u, mask, 2.5f, h1_pert, h0_pert);
	double d0_swa = 0.0, d1_swa = 0.0;
	for (size_t i = 0u; i < h0_base.size(); i++) {
		d0_swa = std::max<double>(d0_swa, std::fabs(h0_base[i] - h0_pert[i]));
		d1_swa = std::max<double>(d1_swa, std::fabs(h1_base[i] - h1_pert[i]));
	}
	CHECK(d0_swa == 0.0);
	CHECK(d1_swa > 1e-3);

	/* Global layer (W=0) with same mask: MUST remain strictly causal (token 1 unchanged!) */
	run_case(0u, mask, 0.0f, h1_base, h0_base);
	run_case(0u, mask, 2.5f, h1_pert, h0_pert);
	double d1_glob = 0.0;
	for (size_t i = 0u; i < h1_base.size(); i++)
		d1_glob = std::max<double>(d1_glob, std::fabs(h1_base[i] - h1_pert[i]));
	CHECK(d1_glob == 0.0);

	/* SWA layer WITHOUT bidirectional mask: strictly causal (token 1 unchanged!) */
	run_case(32u, {}, 0.0f, h1_base, h0_base);
	run_case(32u, {}, 2.5f, h1_pert, h0_pert);
	double d1_causal = 0.0;
	for (size_t i = 0u; i < h1_base.size(); i++)
		d1_causal = std::max<double>(d1_causal, std::fabs(h1_base[i] - h1_pert[i]));
	CHECK(d1_causal == 0.0);
}

void test_remediation_guards()
{
	/* 1. Overflow protection in vision_compute_grid (Llama 4 max_tiles = UINT32_MAX,
	 *    Gemma 4 default_output_length = UINT32_MAX). */
	{
		VisionConfig lcfg{};
		lcfg.arch = VisionArch::Llama4;
		lcfg.patch_size = 14u;
		lcfg.image_size = 336u;
		lcfg.spatial_merge_size = 2u;
		lcfg.max_tiles = std::numeric_limits<uint32_t>::max();
		VisionGridGeometry g{};
		std::string err;
		/* Must terminate promptly (clamped) and produce a valid bounded grid. */
		CHECK(vision_compute_grid(lcfg, 4096u, 4096u, VisionDetailLevel::High, g, &err) ==
		      0);
		CHECK(g.tile_rows * g.tile_cols <= 64u);
	}
	{
		VisionConfig gcfg{};
		gcfg.arch = VisionArch::Gemma4;
		gcfg.patch_size = 16u;
		gcfg.pooling_kernel_size = 3u;
		gcfg.spatial_merge_size = 3u;
		gcfg.default_output_length = std::numeric_limits<uint32_t>::max();
		VisionGridGeometry g{};
		std::string err;
		CHECK(vision_compute_grid(gcfg, 1024u, 1024u, VisionDetailLevel::Auto, g, &err) !=
		      0);
	}

	/* 2. Official GGUF omni-modal keys: clip.vision.projector_type +
	 *    clip.vision.projector.scale_factor (when clip.projector_type is omitted). */
	{
		const std::string gguf_path =
			"/tmp/cinder_ws1e_omni_keys_" + std::to_string(getpid()) + ".gguf";
		std::vector<GgufKv> kvs = {
			{"general.architecture", 8u, 0, 0, 0, "clip"},
			{"clip.has_vision_encoder", 7u, 0, 0, 1, ""},
			{"clip.vision.projector_type", 8u, 0, 0, 0, "gemma4v"},
			{"clip.vision.block_count", 4u, 1u, 0, 0, ""},
			{"clip.vision.embedding_length", 4u, 16u, 0, 0, ""},
			{"clip.vision.feed_forward_length", 4u, 32u, 0, 0, ""},
			{"clip.vision.projection_dim", 4u, 8u, 0, 0, ""},
			{"clip.vision.attention.head_count", 4u, 2u, 0, 0, ""},
			{"clip.vision.patch_size", 4u, 4u, 0, 0, ""},
			{"clip.vision.projector.scale_factor", 4u, 3u, 0, 0, ""},
			{"clip.vision.mm_tokens_per_image", 4u, 280u, 0, 0, ""},
			{"clip.vision.rope_theta", 6u, 0, 100.0f, 0, ""},
		};
		std::vector<GgufTensor> gts = {
			{"v.patch_embd.weight",
		         {4u, 4u, 3u, 16u},
		         std::vector<float>(4u * 4u * 3u * 16u, 0.01f)},
		};
		CHECK(write_gguf_v3(gguf_path, kvs, gts));
		GgufFile gf;
		std::string err;
		CHECK(gf.open(gguf_path, &err) == 0);
		VisionConfig vcfg{};
		CHECK(gf.parse_vision_config(vcfg, &err) == 0);
		CHECK(vcfg.arch == VisionArch::Gemma4);
		CHECK(vcfg.pooling_kernel_size == 3u);
		CHECK(vcfg.spatial_merge_size == 3u);
		CHECK(vcfg.projector_kind == VisionProjectorKind::Gemma4PoolRmsProj);
		std::remove(gguf_path.c_str());
	}
}

} /* namespace */

int main()
{
	test_hf_mapping_and_config();
	test_preprocessors();
	test_gemma4_vit_oracle(false);
	test_gemma4_vit_oracle(true);
	test_llama4_vit_oracle();
	test_safetensors_gemma4_vision_not_stripped();
	test_cpu_swa_bidirectional_mask();
	test_remediation_guards();

	if (g_failures > 0) {
		std::fprintf(stderr, "[FAIL] test_engine_vision_ws1e: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_vision_ws1e: all Gemma 4 & Llama 4 vision + SWA bidir "
	            "checks passed\n");
	return 0;
}
