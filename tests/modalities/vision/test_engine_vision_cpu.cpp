/*
 * Cinder: tests/test_engine_vision_cpu.cpp
 *
 * Offline CPU + ASan/UBSan test suite for PR 1 Multimodal Vision:
 *   - VisionConfig / MropeParams / ModelStore contracts
 *   - Canonical vision.* mapping across Safetensors & GGUF --mmproj (Qwen3-VL, Pixtral, SigLIP)
 *   - ImageIO PNG + CGPDFDocument PDF decoding, base64, and SSRF IP blocklist
 *   - Per-family ViT preprocessing and 3D interleaved/contiguous MRoPE
 *   - CpuVisionBackend (Qwen3-VL + DeepStack, Pixtral, SigLIP) and VisionEmbedCache
 *   - CpuRefBackend inject_token_embeddings, set_deepstack_embeddings, 3D MRoPE, and mrope_delta
 */
#include "backend/common/backend.h"
#include "formats/gguf.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "runtime/cache/prefix_disk_store.h"
#include "modalities/vision/vision_backend.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_embed_cache.h"
#include "modalities/vision/vision_image.h"
#include "modalities/vision/vision_preprocess.h"

#include <arpa/inet.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include <macrdna/metal.h>

namespace cinder {
}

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
				     __FILE__, __LINE__, #a, _a, #b, _b, static_cast<double>(eps));\
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

/* ---- Minimal in-memory ModelStore for synthetic F32 ViT & LLM tests ---- */
class SyntheticStore : public ModelStore {
public:
	ModelConfig  model_cfg;
	VisionConfig vis_cfg;
	bool         has_vis = false;

	void add_f32(const std::string &name,
		     const std::vector<uint64_t> &dims,
		     std::vector<float> vals)
	{
		Entry e;
		e.bytes.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
		e.tv.name   = name;
		e.tv.type   = GgmlType::F32;
		e.tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0; i < dims.size() && i < 4u; i++)
			e.tv.dims[i] = dims[i];
		e.tv.nbytes = e.bytes.size();
		entries_[name] = std::move(e);
		entries_[name].tv.data = entries_[name].bytes.data();
	}

	bool   is_open() const override { return true; }
	size_t file_size() const override { return 1024u; }
	size_t shard_count() const override { return 1u; }
	const TensorView *find_tensor(const std::string &name) const override
	{
		auto it = entries_.find(name);
		return (it != entries_.end()) ? &it->second.tv : nullptr;
	}
	void for_each_tensor(
		const std::function<void(const std::string &, const TensorView &)> &fn) const override
	{
		for (const auto &kv : entries_)
			fn(kv.first, kv.second.tv);
	}
	int parse_model_config(ModelConfig &out, std::string * /*err*/) const override
	{
		out = model_cfg;
		return 0;
	}
	bool has_vision_weights() const override { return has_vis; }
	int  parse_vision_config(VisionConfig &out, std::string *err) const override
	{
		if (!has_vis) {
			if (err)
				*err = "no vision";
			return -ENOTSUP;
		}
		out = vis_cfg;
		return 0;
	}
	int materialize_tensor(const TensorView &tv,
			       std::vector<uint8_t> & /*scratch*/,
			       const uint8_t **out_ptr,
			       size_t *out_nbytes,
			       std::string * /*err*/) const override
	{
		*out_ptr    = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	struct Entry {
		std::vector<uint8_t> bytes;
		TensorView           tv;
	};
	std::unordered_map<std::string, Entry> entries_;
};

static std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> v(n);
	uint32_t s = seed ^ 0x9E3779B9u;
	for (size_t i = 0; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		float f = static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
			  static_cast<float>(1 << 23);
		v[i] = f * scale;
	}
	return v;
}

/* ---- Minimal valid uncompressed RGBA PNG generator (standard CRC32 + Adler32) ---- */
static uint32_t png_crc32(const uint8_t *buf, size_t len)
{
	uint32_t c = 0xFFFFFFFFu;
	for (size_t i = 0; i < len; i++) {
		c ^= buf[i];
		for (int b = 0; b < 8; b++)
			c = (c >> 1) ^ (0xEDB88320u & (~(c & 1u) + 1u));
	}
	return c ^ 0xFFFFFFFFu;
}

static void push_be32(std::vector<uint8_t> &out, uint32_t v)
{
	out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
	out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
	out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
	out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

static void push_png_chunk(std::vector<uint8_t> &out, const char type[4], const std::vector<uint8_t> &data)
{
	push_be32(out, static_cast<uint32_t>(data.size()));
	const size_t start = out.size();
	out.insert(out.end(), type, type + 4);
	out.insert(out.end(), data.begin(), data.end());
	push_be32(out, png_crc32(out.data() + start, out.size() - start));
}

static std::vector<uint8_t> make_test_rgba_png(uint32_t w, uint32_t h,
					       uint8_t r, uint8_t g, uint8_t b, uint8_t a)
{
	std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
	std::vector<uint8_t> ihdr;
	push_be32(ihdr, w);
	push_be32(ihdr, h);
	ihdr.push_back(8); /* bit depth */
	ihdr.push_back(6); /* RGBA */
	ihdr.push_back(0);
	ihdr.push_back(0);
	ihdr.push_back(0);
	push_png_chunk(png, "IHDR", ihdr);

	std::vector<uint8_t> raw;
	for (uint32_t y = 0; y < h; y++) {
		raw.push_back(0); /* filter None */
		for (uint32_t x = 0; x < w; x++) {
			raw.push_back(r);
			raw.push_back(g);
			raw.push_back(b);
			raw.push_back(a);
		}
	}
	/* Zlib stored block (no compression) */
	std::vector<uint8_t> zlib;
	zlib.push_back(0x78);
	zlib.push_back(0x01);
	zlib.push_back(0x01); /* final stored block */
	const uint16_t len = static_cast<uint16_t>(raw.size());
	const uint16_t nlen = static_cast<uint16_t>(~len);
	zlib.push_back(static_cast<uint8_t>(len & 0xFFu));
	zlib.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
	zlib.push_back(static_cast<uint8_t>(nlen & 0xFFu));
	zlib.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFFu));
	zlib.insert(zlib.end(), raw.begin(), raw.end());
	uint32_t s1 = 1u, s2 = 0u;
	for (uint8_t byte : raw) {
		s1 = (s1 + byte) % 65521u;
		s2 = (s2 + s1) % 65521u;
	}
	push_be32(zlib, (s2 << 16) | s1);
	push_png_chunk(png, "IDAT", zlib);
	push_png_chunk(png, "IEND", {});
	return png;
}

static std::string make_test_two_page_pdf()
{
	/* Minimal valid 2-page PDF with exact xref offsets. */
	std::string pdf = "%PDF-1.4\n";
	std::vector<size_t> offs;
	auto add_obj = [&](const std::string &body) {
		offs.push_back(pdf.size());
		pdf += std::to_string(offs.size()) + " 0 obj\n" + body + "\nendobj\n";
	};
	add_obj("<< /Type /Catalog /Pages 2 0 R >>");
	add_obj("<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
	add_obj("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 72 72] /Contents 5 0 R >>");
	add_obj("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 144 72] /Contents 5 0 R >>");
	add_obj("<< /Length 0 >>\nstream\n\nendstream");
	const size_t xref_off = pdf.size();
	pdf += "xref\n0 " + std::to_string(offs.size() + 1u) + "\n";
	pdf += "0000000000 65535 f \n";
	for (size_t off : offs) {
		char line[32];
		std::snprintf(line, sizeof(line), "%010zu 00000 n \n", off);
		pdf += line;
	}
	pdf += "trailer\n<< /Size " + std::to_string(offs.size() + 1u) + " /Root 1 0 R >>\n";
	pdf += "startxref\n" + std::to_string(xref_off) + "\n%%EOF\n";
	return pdf;
}

static std::string make_test_pdf_page(const std::string &media_box, const std::string &extra,
				      const std::string &content)
{
	std::string pdf = "%PDF-1.4\n";
	std::vector<size_t> offs;
	auto add_obj = [&](const std::string &body) {
		offs.push_back(pdf.size());
		pdf += std::to_string(offs.size()) + " 0 obj\n" + body + "\nendobj\n";
	};
	add_obj("<< /Type /Catalog /Pages 2 0 R >>");
	add_obj("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
	add_obj("<< /Type /Page /Parent 2 0 R /MediaBox " + media_box + " " + extra + " /Contents 4 0 R >>");
	add_obj("<< /Length " + std::to_string(content.size()) + " >>\nstream\n" + content + "\nendstream");
	const size_t xref_off = pdf.size();
	pdf += "xref\n0 " + std::to_string(offs.size() + 1u) + "\n";
	pdf += "0000000000 65535 f \n";
	for (size_t off : offs) {
		char line[32];
		std::snprintf(line, sizeof(line), "%010zu 00000 n \n", off);
		pdf += line;
	}
	pdf += "trailer\n<< /Size " + std::to_string(offs.size() + 1u) + " /Root 1 0 R >>\n";
	pdf += "startxref\n" + std::to_string(xref_off) + "\n%%EOF\n";
	return pdf;
}

static std::string base64_encode(const uint8_t *data, size_t len)
{
	static const char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((len + 2u) / 3u) * 4u);
	for (size_t i = 0; i < len; i += 3u) {
		uint32_t v = static_cast<uint32_t>(data[i]) << 16;
		if (i + 1u < len) v |= static_cast<uint32_t>(data[i + 1u]) << 8;
		if (i + 2u < len) v |= static_cast<uint32_t>(data[i + 2u]);
		out.push_back(kTab[(v >> 18) & 63u]);
		out.push_back(kTab[(v >> 12) & 63u]);
		out.push_back((i + 1u < len) ? kTab[(v >> 6) & 63u] : '=');
		out.push_back((i + 2u < len) ? kTab[v & 63u] : '=');
	}
	return out;
}

/* ---- Minimal GGUF v3 writer for --mmproj & MRoPE tests ---- */
struct GgufWriter {
	struct Meta {
		std::string key;
		uint32_t    type;
		std::vector<uint8_t> payload;
	};
	struct Tensor {
		std::string           name;
		std::vector<uint64_t> dims;
		uint32_t              ggml_type;
		std::vector<uint8_t>  data;
	};
	std::vector<Meta>   metas;
	std::vector<Tensor> tensors;

	static void append_u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void append_i32(std::vector<uint8_t> &b, int32_t v)
	{
		append_u32(b, static_cast<uint32_t>(v));
	}
	static void append_u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void append_f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0;
		std::memcpy(&u, &v, 4);
		append_u32(b, u);
	}
	static void append_str(std::vector<uint8_t> &b, const std::string &s)
	{
		append_u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}

	void add_str(const std::string &k, const std::string &v)
	{
		Meta m{k, 8u, {}};
		append_str(m.payload, v);
		metas.push_back(std::move(m));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		Meta m{k, 4u, {}};
		append_u32(m.payload, v);
		metas.push_back(std::move(m));
	}
	void add_f32(const std::string &k, float v)
	{
		Meta m{k, 6u, {}};
		append_f32(m.payload, v);
		metas.push_back(std::move(m));
	}
	void add_bool(const std::string &k, bool v)
	{
		Meta m{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}};
		metas.push_back(std::move(m));
	}
	void add_f32_arr(const std::string &k, const std::vector<float> &vals)
	{
		Meta m{k, 9u, {}};
		append_u32(m.payload, 6u);
		append_u64(m.payload, vals.size());
		for (float f : vals) append_f32(m.payload, f);
		metas.push_back(std::move(m));
	}
	void add_i32_arr(const std::string &k, const std::vector<int32_t> &vals)
	{
		Meta m{k, 9u, {}};
		append_u32(m.payload, 5u);
		append_u64(m.payload, vals.size());
		for (int32_t x : vals) append_i32(m.payload, x);
		metas.push_back(std::move(m));
	}
	void add_tensor_f32(const std::string &name, const std::vector<uint64_t> &dims,
			    const std::vector<float> &vals)
	{
		Tensor t;
		t.name      = name;
		t.dims      = dims;
		t.ggml_type = 0u; /* F32 */
		t.data.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(t.data.data(), vals.data(), t.data.size());
		tensors.push_back(std::move(t));
	}

	bool write(const std::string &path) const
	{
		std::vector<uint8_t> out;
		out.insert(out.end(), {'G', 'G', 'U', 'F'});
		append_u32(out, 3u); /* version 3 */
		append_u64(out, tensors.size());
		append_u64(out, metas.size());
		for (const auto &m : metas) {
			append_str(out, m.key);
			append_u32(out, m.type);
			out.insert(out.end(), m.payload.begin(), m.payload.end());
		}
		uint64_t data_off = 0u;
		std::vector<uint64_t> offsets;
		for (const auto &t : tensors) {
			offsets.push_back(data_off);
			data_off = ((data_off + t.data.size()) + 31u) & ~31ull;
		}
		for (size_t i = 0; i < tensors.size(); i++) {
			const auto &t = tensors[i];
			append_str(out, t.name);
			append_u32(out, static_cast<uint32_t>(t.dims.size()));
			for (uint64_t d : t.dims) append_u64(out, d);
			append_u32(out, t.ggml_type);
			append_u64(out, offsets[i]);
		}
		while ((out.size() & 31u) != 0u) out.push_back(0u);
		const size_t data_start = out.size();
		for (size_t i = 0; i < tensors.size(); i++) {
			while (out.size() < data_start + offsets[i]) out.push_back(0u);
			out.insert(out.end(), tensors[i].data.begin(), tensors[i].data.end());
		}
		std::ofstream f(path, std::ios::binary);
		if (!f) return false;
		f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
		return f.good();
	}
};

/* ---- Test 1: Contracts, HF Mapping, and Config Parsing ---- */
static void test_contracts_and_hf_mapping()
{
	VisionConfig vc;
	CHECK(!vc.valid());
	CHECK(is_vision_canonical_name("vision.patch_embed.weight"));
	CHECK(!is_vision_canonical_name("blk.0.attn_q.weight"));
	CHECK(std::strcmp(vision_arch_name(VisionArch::Qwen3Vl), "qwen3_vl") == 0);
	CHECK(std::strcmp(vision_arch_name(VisionArch::Pixtral), "pixtral") == 0);
	CHECK(std::strcmp(vision_arch_name(VisionArch::SigLip), "siglip") == 0);

	std::string canon;
	/* Qwen3 / 3.5 / 3.6 / 4 */
	CHECK(hf_map_vision_tensor_name("vision_tower.patch_embed.proj.weight", canon) &&
	      canon == "vision.patch_embed.weight");
	CHECK(hf_map_vision_tensor_name("model.visual.patch_embed.proj.bias", canon) &&
	      canon == "vision.patch_embed.bias");
	CHECK(hf_map_vision_tensor_name("vision_tower.pos_embed.weight", canon) &&
	      canon == "vision.pos_embed.weight");
	CHECK(hf_map_vision_tensor_name("model.visual.blocks.3.attn.qkv.weight", canon) &&
	      canon == "vision.blk.3.attn_qkv.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.blocks.12.attn.proj.bias", canon) &&
	      canon == "vision.blk.12.attn_out.bias");
	CHECK(hf_map_vision_tensor_name("vision_tower.blocks.0.mlp.linear_fc1.weight", canon) &&
	      canon == "vision.blk.0.mlp_fc1.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.blocks.0.mlp.linear_fc2.bias", canon) &&
	      canon == "vision.blk.0.mlp_fc2.bias");
	CHECK(hf_map_vision_tensor_name("vision_tower.merger.norm.weight", canon) &&
	      canon == "vision.merger.norm.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.merger.linear_fc1.weight", canon) &&
	      canon == "vision.merger.fc1.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.merger.linear_fc2.bias", canon) &&
	      canon == "vision.merger.fc2.bias");
	CHECK(hf_map_vision_tensor_name("vision_tower.deepstack_merger_list.1.norm.weight", canon) &&
	      canon == "vision.deepstack.1.norm.weight");

	/* Pixtral */
	CHECK(hf_map_vision_tensor_name("vision_tower.patch_conv.weight", canon) &&
	      canon == "vision.patch_embed.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.ln_pre.weight", canon) &&
	      canon == "vision.pre_ln.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.transformer.layers.2.attention.q_proj.weight", canon) &&
	      canon == "vision.blk.2.attn_q.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.transformer.layers.2.feed_forward.gate_proj.weight", canon) &&
	      canon == "vision.blk.2.mlp_gate.weight");
	CHECK(hf_map_vision_tensor_name("multi_modal_projector.patch_merger.merging_layer.weight", canon) &&
	      canon == "vision.merger.patch_merger.weight");
	CHECK(hf_map_vision_tensor_name("multi_modal_projector.linear_1.weight", canon) &&
	      canon == "vision.merger.fc1.weight");
	CHECK(hf_map_vision_tensor_name("multi_modal_projector.linear_2.bias", canon) &&
	      canon == "vision.merger.fc2.bias");

	/* SigLIP / Gemma 3 */
	CHECK(hf_map_vision_tensor_name("vision_tower.vision_model.embeddings.patch_embedding.weight", canon) &&
	      canon == "vision.patch_embed.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.vision_model.embeddings.position_embedding.weight", canon) &&
	      canon == "vision.pos_embed.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.vision_model.encoder.layers.1.self_attn.k_proj.weight", canon) &&
	      canon == "vision.blk.1.attn_k.weight");
	CHECK(hf_map_vision_tensor_name("vision_tower.vision_model.post_layernorm.weight", canon) &&
	      canon == "vision.post_ln.weight");
	CHECK(hf_map_vision_tensor_name("multi_modal_projector.mm_soft_emb_norm.weight", canon) &&
	      canon == "vision.merger.soft_emb_norm.weight");
	CHECK(hf_map_vision_tensor_name("multi_modal_projector.mm_input_projection_weight", canon) &&
	      canon == "vision.merger.input_proj.weight");

	/* MRoPE + vision_config JSON parsing */
	const std::string qwen_json = R"({
		"model_type": "qwen3_5_moe",
		"image_token_id": 248056,
		"text_config": {
			"model_type": "qwen3_5_moe_text",
			"vocab_size": 248320,
			"hidden_size": 2048,
			"num_hidden_layers": 4,
			"num_attention_heads": 16,
			"num_key_value_heads": 2,
			"head_dim": 256,
			"partial_rotary_factor": 0.25,
			"full_attention_interval": 4,
			"linear_num_key_heads": 16,
			"linear_num_value_heads": 32,
			"linear_key_head_dim": 128,
			"linear_value_head_dim": 128,
			"num_experts": 8,
			"num_experts_per_tok": 2,
			"moe_intermediate_size": 512,
			"shared_expert_intermediate_size": 512,
			"rope_parameters": {
				"mrope_interleaved": true,
				"mrope_section": [11, 11, 10],
				"partial_rotary_factor": 0.25,
				"rope_theta": 10000000
			}
		},
		"vision_config": {
			"depth": 27,
			"hidden_size": 1152,
			"intermediate_size": 4304,
			"num_heads": 16,
			"out_hidden_size": 2048,
			"patch_size": 16,
			"temporal_patch_size": 2,
			"spatial_merge_size": 2,
			"num_position_embeddings": 2304,
			"deepstack_visual_indexes": [8, 16]
		}
	})";
	JsonValue root;
	std::string err;
	CHECK(json_parse(qwen_json, root, &err) == 0);
	ModelConfig mc;
	CHECK(hf_parse_model_config_json(root, mc, &err) == 0);
	CHECK(mc.has_mrope());
	CHECK(mc.mrope.interleaved);
	CHECK(mc.mrope.section[0] == 11u && mc.mrope.section[1] == 11u && mc.mrope.section[2] == 10u);
	CHECK(mc.image_token_id == 248056);

	VisionConfig qvc;
	CHECK(hf_parse_vision_config("", root, qvc, &err) == 0);
	CHECK(qvc.valid());
	CHECK(qvc.arch == VisionArch::Qwen3Vl);
	CHECK(qvc.depth == 27u && qvc.hidden_size == 1152u && qvc.out_hidden_size == 2048u);
	CHECK(qvc.deepstack_visual_indexes.size() == 2u && qvc.deepstack_visual_indexes[0] == 8u);
	CHECK(qvc.image_token_id == 248056);
}

/* ---- Test 2: GGUF --mmproj (clip) & MRoPE metadata ---- */
static void test_gguf_mmproj()
{
	const std::string path = "/tmp/cinder_test_mmproj_" + std::to_string(getpid()) + ".gguf";
	GgufWriter w;
	w.add_str("general.architecture", "clip");
	w.add_bool("clip.has_vision_encoder", true);
	w.add_str("clip.projector_type", "qwen3vl");
	w.add_u32("clip.vision.block_count", 1u);
	w.add_u32("clip.vision.embedding_length", 16u);
	w.add_u32("clip.vision.feed_forward_length", 32u);
	w.add_u32("clip.vision.projection_dim", 24u);
	w.add_u32("clip.vision.attention.head_count", 2u);
	w.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
	w.add_u32("clip.vision.patch_size", 4u);
	w.add_u32("clip.vision.spatial_merge_size", 2u);
	w.add_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
	w.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

	/* Split Conv3D patch_embd [kw=4, kh=4, c=3, out=16] x 2 */
	w.add_tensor_f32("v.patch_embd.weight", {4u, 4u, 3u, 16u}, det_weights(4u * 4u * 3u * 16u, 1u));
	w.add_tensor_f32("v.patch_embd.weight.1", {4u, 4u, 3u, 16u}, det_weights(4u * 4u * 3u * 16u, 2u));
	w.add_tensor_f32("v.patch_embd.bias", {16u}, det_weights(16u, 3u));
	w.add_tensor_f32("v.position_embd.weight", {16u, 16u}, det_weights(16u * 16u, 4u));
	w.add_tensor_f32("v.blk.0.ln1.weight", {16u}, std::vector<float>(16u, 1.0f));
	w.add_tensor_f32("v.blk.0.ln1.bias", {16u}, std::vector<float>(16u, 0.0f));
	w.add_tensor_f32("v.blk.0.attn_qkv.weight", {16u, 48u}, det_weights(16u * 48u, 5u));
	w.add_tensor_f32("v.blk.0.attn_qkv.bias", {48u}, det_weights(48u, 6u));
	w.add_tensor_f32("v.blk.0.attn_out.weight", {16u, 16u}, det_weights(16u * 16u, 7u));
	w.add_tensor_f32("v.blk.0.attn_out.bias", {16u}, det_weights(16u, 8u));
	w.add_tensor_f32("v.blk.0.ln2.weight", {16u}, std::vector<float>(16u, 1.0f));
	w.add_tensor_f32("v.blk.0.ln2.bias", {16u}, std::vector<float>(16u, 0.0f));
	w.add_tensor_f32("v.blk.0.ffn_up.weight", {16u, 32u}, det_weights(16u * 32u, 9u));
	w.add_tensor_f32("v.blk.0.ffn_up.bias", {32u}, det_weights(32u, 10u));
	w.add_tensor_f32("v.blk.0.ffn_down.weight", {32u, 16u}, det_weights(32u * 16u, 11u));
	w.add_tensor_f32("v.blk.0.ffn_down.bias", {16u}, det_weights(16u, 12u));
	w.add_tensor_f32("v.post_ln.weight", {16u}, std::vector<float>(16u, 1.0f));
	w.add_tensor_f32("v.post_ln.bias", {16u}, std::vector<float>(16u, 0.0f));
	w.add_tensor_f32("mm.0.weight", {64u, 64u}, det_weights(64u * 64u, 13u));
	w.add_tensor_f32("mm.0.bias", {64u}, det_weights(64u, 14u));
	w.add_tensor_f32("mm.2.weight", {64u, 24u}, det_weights(64u * 24u, 15u));
	w.add_tensor_f32("mm.2.bias", {24u}, det_weights(24u, 16u));
	CHECK(w.write(path));

	GgufFile g;
	std::string err;
	CHECK(g.open(path, &err) == 0);
	CHECK(g.has_vision_weights());
	VisionConfig vc;
	CHECK(g.parse_vision_config(vc, &err) == 0);
	CHECK(vc.valid());
	CHECK(vc.arch == VisionArch::Qwen3Vl);
	CHECK(vc.hidden_size == 16u && vc.out_hidden_size == 24u && vc.temporal_patch_size == 2u);
	CHECK(g.find_tensor("vision.patch_embed.weight") != nullptr);
	CHECK(g.find_tensor("vision.patch_embed.weight.1") != nullptr);
	CHECK(g.find_tensor("vision.blk.0.attn_qkv.weight") != nullptr);
	CHECK(g.find_tensor("vision.merger.fc2.weight") != nullptr);

	/* Verify CpuVisionBackend loads and runs directly on the GGUF --mmproj! */
	auto vb = create_cpu_vision_backend();
	CHECK(vb->load(g, vc, &err) == 0);
	DecodedImage img;
	img.width  = 8u;
	img.height = 8u;
	img.rgb.assign(8u * 8u * 3u, 128u);
	vision_compute_image_sha256(img);
	PreprocessedImage prep;
	CHECK(vision_preprocess_image(vc, img, VisionDetailLevel::Auto, prep, &err) == 0);
	VisionOutput vout;
	CHECK(vb->encode(prep, vout, &err) == 0);
	CHECK(vout.n_tokens == prep.geom.n_visual_tokens);
	CHECK(vout.d_model == 24u);
	CHECK(vout.embeddings.size() == static_cast<size_t>(vout.n_tokens) * 24u);
	for (float f : vout.embeddings) CHECK(std::isfinite(f));

	g.close();
	std::remove(path.c_str());
}


/* ---- Test 2b: Synthetic Safetensors VLM store via open_model_store() ---- */
static void test_safetensors_vlm_store(bool channels_last)
{
	const std::string dir = "/tmp/cinder_test_vlm_st_" + std::to_string(getpid()) + (channels_last ? "_cl" : "");
	std::error_code ec;
	std::filesystem::remove_all(dir, ec);
	std::filesystem::create_directories(dir, ec);

	/* Write config.json with Qwen3-VL text_config + vision_config */
	{
		std::ofstream f(dir + "/config.json");
		f << R"({
			"model_type": "qwen3_vl",
			"architectures": ["Qwen3VLForConditionalGeneration"],
			"image_token_id": 151655,
			"text_config": {
				"model_type": "qwen3",
				"vocab_size": 32,
				"hidden_size": 24,
				"intermediate_size": 48,
				"num_hidden_layers": 1,
				"num_attention_heads": 2,
				"num_key_value_heads": 2,
				"head_dim": 12,
				"max_position_embeddings": 64,
				"rms_norm_eps": 1e-6,
				"rope_theta": 10000.0,
				"rope_scaling": { "rope_type": "mrope", "mrope_section": [2, 2, 2], "mrope_interleaved": true }
			},
			"vision_config": {
				"model_type": "qwen3_vl",
				"depth": 1,
				"hidden_size": 16,
				"intermediate_size": 32,
				"out_hidden_size": 24,
				"num_heads": 2,
				"in_channels": 3,
				"patch_size": 4,
				"temporal_patch_size": 2,
				"spatial_merge_size": 2,
				"num_position_embeddings": 16
			}
		})";
	}

	/* Write model.safetensors containing text embed + 5D vision patch_embed.proj.weight */
	{
		const std::vector<float> emb = det_weights(32u * 24u, 11u);
		const std::vector<float> patch = det_weights(16u * 3u * 2u * 4u * 4u, 12u);
		const std::vector<float> norm(24u, 1.0f);
		const size_t b0 = emb.size() * sizeof(float);
		const size_t b1 = patch.size() * sizeof(float);
		const size_t b2 = norm.size() * sizeof(float);
		const std::string hdr =
			"{\"model.language_model.embed_tokens.weight\":{\"dtype\":\"F32\",\"shape\":[32,24],\"data_offsets\":[0," +
			std::to_string(b0) + "]},"
			"\"model.visual.patch_embed.proj.weight\":{\"dtype\":\"F32\",\"shape\":" +
			std::string(channels_last ? "[16,2,4,4,3]" : "[16,3,2,4,4]") + ",\"data_offsets\":[" +
			std::to_string(b0) + "," + std::to_string(b0 + b1) + "]},"
			"\"model.language_model.norm.weight\":{\"dtype\":\"F32\",\"shape\":[24],\"data_offsets\":[" +
			std::to_string(b0 + b1) + "," + std::to_string(b0 + b1 + b2) + "]}}";
		std::ofstream f(dir + "/model.safetensors", std::ios::binary);
		uint64_t hlen = hdr.size();
		f.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
		f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
		f.write(reinterpret_cast<const char *>(emb.data()), static_cast<std::streamsize>(b0));
		f.write(reinterpret_cast<const char *>(patch.data()), static_cast<std::streamsize>(b1));
		f.write(reinterpret_cast<const char *>(norm.data()), static_cast<std::streamsize>(b2));
	}

	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(dir, store, &err) == 0);
	CHECK(store != nullptr);
	if (store) {
		CHECK(store->has_vision_weights());
		VisionConfig vcfg;
		CHECK(store->parse_vision_config(vcfg, &err) == 0);
		CHECK(vcfg.valid());
		CHECK(vcfg.arch == VisionArch::Qwen3Vl);
		CHECK(vcfg.hidden_size == 16u && vcfg.out_hidden_size == 24u);
		CHECK(vcfg.patch_embed_channels_last == channels_last);
		const TensorView *pw = store->find_tensor("vision.patch_embed.weight");
		CHECK(pw != nullptr);
		if (pw) {
			CHECK(pw->ndims == 2u);
			CHECK(pw->dims[0] == 96u);
			CHECK(pw->dims[1] == 16u);
		}
	}
	std::filesystem::remove_all(dir, ec);
}
/* ---- Test 3: Media Decoder (ImageIO PNG + CGPDFDocument PDF + Base64 + SSRF) ---- */
static void test_media_decoder_and_ssrf()
{
	/* Base64 valid & invalid */
	std::vector<uint8_t> dec;
	std::string err;
	CHECK(vision_decode_base64("SGVs\nbG8=", dec, 64u, &err) == 0);
	CHECK(dec.size() == 5u && std::memcmp(dec.data(), "Hello", 5u) == 0);
	CHECK(vision_decode_base64("SGVsbG8=", dec, 3u, &err) != 0); /* max_bytes cap */
	CHECK(vision_decode_base64("!!!invalid!!!", dec, 64u, &err) != 0);

	/* PNG decode with semi-transparent red (200, 0, 0, alpha=128) composited onto white -> ~(227, 127, 127) */
	const auto png = make_test_rgba_png(4u, 4u, 200u, 0u, 0u, 128u);
	const std::string data_uri = "data:image/png;base64," + base64_encode(png.data(), png.size());
	MediaLoadOptions opt;
	std::vector<DecodedImage> imgs;
	CHECK(vision_load_media_uri(data_uri, opt, imgs, &err) == 0);
	CHECK(imgs.size() == 1u);
	if (imgs.size() == 1u) {
		CHECK(imgs[0].width == 4u && imgs[0].height == 4u);
		CHECK(imgs[0].rgb.size() == 4u * 4u * 3u);
		/* White background compositing ensures G/B are ~127, NOT 0 (black). */
		CHECK(imgs[0].rgb[0] >= 215u && imgs[0].rgb[0] <= 240u);
		CHECK(imgs[0].rgb[1] >= 115u && imgs[0].rgb[1] <= 140u);
		CHECK(imgs[0].rgb[2] >= 115u && imgs[0].rgb[2] <= 140u);
	}

	/* 2-page PDF rasterization + max_pdf_pages truncation */
	const std::string pdf = make_test_two_page_pdf();
	std::vector<DecodedImage> pdf_pages;
	opt.pdf_dpi       = 72u;
	opt.max_pdf_pages = 4u;
	CHECK(vision_decode_bytes(reinterpret_cast<const uint8_t *>(pdf.data()), pdf.size(),
				  "application/pdf", opt, pdf_pages, &err) == 0);
	CHECK(pdf_pages.size() == 2u);
	if (pdf_pages.size() == 2u) {
		CHECK(pdf_pages[0].width == 72u && pdf_pages[0].height == 72u);
		CHECK(pdf_pages[1].width == 144u && pdf_pages[1].height == 72u);
		/* Blank PDF page composited on white -> pixel (0,0) is white (255,255,255) */
		CHECK(pdf_pages[0].rgb[0] == 255u && pdf_pages[0].rgb[1] == 255u && pdf_pages[0].rgb[2] == 255u);
	}
	pdf_pages.clear();
	opt.max_pdf_pages = 1u;
	CHECK(vision_decode_bytes(reinterpret_cast<const uint8_t *>(pdf.data()), pdf.size(),
				  "application/pdf", opt, pdf_pages, &err) == 0);
	CHECK(pdf_pages.size() == 1u);

	/* PDF at 144 DPI must upscale the page full-bleed (no 72-DPI render surrounded by white). */
	{
		const std::string red = make_test_pdf_page("[0 0 72 72]", "", "1 0 0 rg 0 0 72 72 re f");
		std::vector<DecodedImage> pages;
		MediaLoadOptions o2;
		o2.pdf_dpi = 144u;
		CHECK(vision_decode_bytes(reinterpret_cast<const uint8_t *>(red.data()), red.size(),
					  "application/pdf", o2, pages, &err) == 0);
		CHECK(pages.size() == 1u);
		if (pages.size() == 1u) {
			CHECK(pages[0].width == 144u && pages[0].height == 144u);
			auto px = [&](uint32_t x, uint32_t y, int c) {
				return pages[0].rgb[(static_cast<size_t>(y) * pages[0].width + x) * 3u + c];
			};
			CHECK(px(140u, 140u, 0) == 255u && px(140u, 140u, 1) == 0u && px(140u, 140u, 2) == 0u);
			CHECK(px(2u, 2u, 0) == 255u && px(2u, 2u, 1) == 0u && px(2u, 2u, 2) == 0u);
		}
		/* /Rotate 90 (clockwise): left half of the unrotated page lands on the top. */
		const std::string rot = make_test_pdf_page("[0 0 144 72]", "/Rotate 90", "1 0 0 rg 0 0 72 72 re f");
		pages.clear();
		CHECK(vision_decode_bytes(reinterpret_cast<const uint8_t *>(rot.data()), rot.size(),
					  "application/pdf", opt, pages, &err) == 0);
		CHECK(pages.size() == 1u);
		if (pages.size() == 1u) {
			CHECK(pages[0].width == 72u && pages[0].height == 144u);
			auto px = [&](uint32_t x, uint32_t y, int c) {
				return pages[0].rgb[(static_cast<size_t>(y) * pages[0].width + x) * 3u + c];
			};
			CHECK(px(36u, 10u, 0) == 255u && px(36u, 10u, 1) == 0u);
			CHECK(px(36u, 130u, 0) == 255u && px(36u, 130u, 1) == 255u && px(36u, 130u, 2) == 255u);
		}
	}

	/* Streaming SHA-256 matches the one-shot digest over (w_le32, h_le32, rgb). */
	{
		DecodedImage di;
		di.width  = 3u;
		di.height = 2u;
		di.rgb.resize(3u * 2u * 3u);
		for (size_t i = 0; i < di.rgb.size(); i++)
			di.rgb[i] = static_cast<uint8_t>(i * 11u + 5u);
		vision_compute_image_sha256(di);
		std::vector<uint8_t> flat = {3u, 0u, 0u, 0u, 2u, 0u, 0u, 0u};
		flat.insert(flat.end(), di.rgb.begin(), di.rgb.end());
		CHECK(di.sha256 == sha256_bytes(flat.data(), flat.size()));
	}

	/* Remote URL disabled by default -> -EPERM */
	std::vector<DecodedImage> dummy;
	CHECK(vision_load_media_uri("https://example.com/test.png", opt, dummy, &err) == -EPERM);

	/* SSRF IP blocklist verification */
	auto check_v4 = [](const char *ip, bool expect_blocked) {
		sockaddr_in sin{};
		sin.sin_family = AF_INET;
		CHECK(inet_pton(AF_INET, ip, &sin.sin_addr) == 1);
		CHECK(vision_is_ip_ssrf_blocked(reinterpret_cast<const sockaddr *>(&sin)) == expect_blocked);
	};
	check_v4("127.0.0.1", true);
	check_v4("10.0.0.1", true);
	check_v4("172.16.0.1", true);
	check_v4("192.168.1.10", true);
	check_v4("169.254.169.254", true);
	check_v4("100.64.0.1", true);
	check_v4("0.0.0.0", true);
	check_v4("198.18.0.1", true);
	check_v4("198.19.255.255", true);
	check_v4("198.20.0.1", false);
	check_v4("192.0.0.1", true);
	check_v4("192.0.1.1", false);
	check_v4("93.184.216.34", false);

	auto check_v6 = [](const char *ip, bool expect_blocked) {
		sockaddr_in6 sin6{};
		sin6.sin6_family = AF_INET6;
		CHECK(inet_pton(AF_INET6, ip, &sin6.sin6_addr) == 1);
		CHECK(vision_is_ip_ssrf_blocked(reinterpret_cast<const sockaddr *>(&sin6)) == expect_blocked);
	};
	check_v6("::1", true);
	check_v6("::", true);
	check_v6("fe80::1", true);
	check_v6("fc00::1", true);
	check_v6("::ffff:127.0.0.1", true);
	check_v6("::ffff:169.254.169.254", true);
	check_v6("2606:2800:220:1::1", false);
	/* Embedded IPv4: NAT64, 6to4, IPv4-compatible. */
	check_v6("64:ff9b::a9fe:a9fe", true);   /* 169.254.169.254 */
	check_v6("64:ff9b::7f00:1", true);      /* 127.0.0.1 */
	check_v6("64:ff9b::5db8:d822", false);  /* 93.184.216.34 */
	check_v6("2002:7f00:0001::1", true);    /* 6to4 of 127.0.0.1 */
	check_v6("2002:a9fe:a9fe::1", true);    /* 6to4 of 169.254.169.254 */
	check_v6("2002:5db8:d822::1", false);   /* 6to4 of 93.184.216.34 */
	check_v6("::127.0.0.1", true);
	check_v6("::10.0.0.1", true);
	check_v6("::93.184.216.34", false);
}

/* ---- Test 4: Preprocessing & 3D MRoPE helpers ---- */
static void test_preprocess_and_mrope()
{
	/* Interleaved MRoPE LUT matching Qwen3.5/3.6/4 [11, 11, 10] with rotary_dim=64 (half_r=32) */
	MropeParams mp;
	mp.enabled     = true;
	mp.interleaved = true;
	mp.section[0]  = 11u;
	mp.section[1]  = 11u;
	mp.section[2]  = 10u;
	std::vector<uint8_t> lut;
	vision_build_mrope_axis_lut(mp, 64u, lut);
	CHECK(lut.size() == 32u);
	uint32_t cnt[3] = {0, 0, 0};
	for (uint32_t i = 0; i < 32u; i++) {
		CHECK(lut[i] < 3u);
		cnt[lut[i]]++;
	}
	CHECK(cnt[0] == 11u && cnt[1] == 11u && cnt[2] == 10u);
	CHECK(lut[0] == 0u && lut[1] == 1u && lut[2] == 2u && lut[3] == 0u && lut[4] == 1u && lut[5] == 2u);
	CHECK(lut[31] == 1u); /* 1 + 3*10 = 31 -> H */

	/* Contiguous MRoPE LUT */
	mp.interleaved = false;
	vision_build_mrope_axis_lut(mp, 64u, lut);
	CHECK(lut[0] == 0u && lut[10] == 0u && lut[11] == 1u && lut[21] == 1u && lut[22] == 2u && lut[31] == 2u);

	/* 3D MRoPE positions for: 2 text + 1 image (2x3=6 tokens) + 1 text = 9 tokens */
	VisionImageSpan span;
	span.token_offset = 2u;
	span.n_tokens     = 6u;
	span.grid_t       = 1u;
	span.grid_h       = 2u;
	span.grid_w       = 3u;
	std::vector<int32_t> pos3d;
	int32_t delta = 0;
	std::string err;
	CHECK(vision_build_mrope_positions(9u, {span}, pos3d, delta, &err) == 0);
	CHECK(pos3d.size() == 27u);
	/* text[0]=(0,0,0), text[1]=(1,1,1) */
	CHECK(pos3d[0] == 0 && pos3d[1] == 0 && pos3d[2] == 0);
	CHECK(pos3d[3] == 1 && pos3d[4] == 1 && pos3d[5] == 1);
	/* img(h=0,w=0)=(2,2,2), img(h=0,w=2)=(2,2,4), img(h=1,w=2)=(2,3,4) */
	CHECK(pos3d[6] == 2 && pos3d[7] == 2 && pos3d[8] == 2);
	CHECK(pos3d[12] == 2 && pos3d[13] == 2 && pos3d[14] == 4);
	CHECK(pos3d[21] == 2 && pos3d[22] == 3 && pos3d[23] == 4);
	/* trailing text[8]: cur = 2 + max(1, 2, 3) = 5 -> (5,5,5); next cur = 6 -> delta = 6 - 9 = -3 */
	CHECK(pos3d[24] == 5 && pos3d[25] == 5 && pos3d[26] == 5);
	CHECK(delta == -3);
}

/* ---- Test 5: CpuVisionBackend across Qwen3-VL (+DeepStack), Pixtral, SigLIP + EmbedCache ---- */
static void populate_common_vit_blocks(SyntheticStore &st, const VisionConfig &vc, bool split_qkv)
{
	const uint32_t D = vc.hidden_size;
	const uint32_t I = vc.intermediate_size;
	const uint32_t K = vc.patch_input_dim();
	st.add_f32("vision.patch_embed.weight", {K, D}, det_weights(static_cast<size_t>(D) * K, 100u));
	if (vc.has_patch_bias)
		st.add_f32("vision.patch_embed.bias", {D}, det_weights(D, 101u));
	if (vc.num_position_embeddings > 0u)
		st.add_f32("vision.pos_embed.weight", {D, vc.num_position_embeddings},
			   det_weights(static_cast<size_t>(vc.num_position_embeddings) * D, 102u));
	if (vc.has_pre_norm)
		st.add_f32("vision.pre_ln.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0; l < vc.depth; l++) {
		const std::string p = "vision.blk." + std::to_string(l) + ".";
		st.add_f32(p + "ln1.weight", {D}, std::vector<float>(D, 1.0f));
		if (vc.norm_kind == VisionNormKind::LayerNorm)
			st.add_f32(p + "ln1.bias", {D}, std::vector<float>(D, 0.0f));
		if (split_qkv) {
			st.add_f32(p + "attn_q.weight", {D, D}, det_weights(D * D, 200u + l * 20u));
			st.add_f32(p + "attn_k.weight", {D, D}, det_weights(D * D, 201u + l * 20u));
			st.add_f32(p + "attn_v.weight", {D, D}, det_weights(D * D, 202u + l * 20u));
			if (vc.has_qkv_bias) {
				st.add_f32(p + "attn_q.bias", {D}, det_weights(D, 203u + l * 20u));
				st.add_f32(p + "attn_k.bias", {D}, det_weights(D, 204u + l * 20u));
				st.add_f32(p + "attn_v.bias", {D}, det_weights(D, 205u + l * 20u));
			}
		} else {
			st.add_f32(p + "attn_qkv.weight", {D, 3u * D}, det_weights(3u * D * D, 200u + l * 20u));
			if (vc.has_qkv_bias)
				st.add_f32(p + "attn_qkv.bias", {3u * D}, det_weights(3u * D, 203u + l * 20u));
		}
		st.add_f32(p + "attn_out.weight", {D, D}, det_weights(D * D, 206u + l * 20u));
		if (vc.has_qkv_bias)
			st.add_f32(p + "attn_out.bias", {D}, det_weights(D, 207u + l * 20u));
		st.add_f32(p + "ln2.weight", {D}, std::vector<float>(D, 1.0f));
		if (vc.norm_kind == VisionNormKind::LayerNorm)
			st.add_f32(p + "ln2.bias", {D}, std::vector<float>(D, 0.0f));
		if (vc.act_kind == VisionActKind::SiluGated) {
			st.add_f32(p + "mlp_gate.weight", {D, I}, det_weights(D * I, 208u + l * 20u));
			st.add_f32(p + "mlp_up.weight", {D, I}, det_weights(D * I, 209u + l * 20u));
		} else {
			st.add_f32(p + "mlp_fc1.weight", {D, I}, det_weights(D * I, 208u + l * 20u));
			if (vc.has_mlp_bias)
				st.add_f32(p + "mlp_fc1.bias", {I}, det_weights(I, 210u + l * 20u));
		}
		st.add_f32(p + "mlp_fc2.weight", {I, D}, det_weights(I * D, 211u + l * 20u));
		if (vc.has_mlp_bias)
			st.add_f32(p + "mlp_fc2.bias", {D}, det_weights(D, 212u + l * 20u));
	}
	if (vc.has_post_norm) {
		st.add_f32("vision.post_ln.weight", {D}, std::vector<float>(D, 1.0f));
		if (vc.norm_kind == VisionNormKind::LayerNorm)
			st.add_f32("vision.post_ln.bias", {D}, std::vector<float>(D, 0.0f));
	}
}

static void test_cpu_vision_backends_and_cache()
{
	DecodedImage img;
	img.width  = 16u;
	img.height = 16u;
	img.rgb.resize(16u * 16u * 3u);
	for (size_t i = 0; i < img.rgb.size(); i++)
		img.rgb[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
	vision_compute_image_sha256(img);

	/* 1. Qwen3-VL with DeepStack */
	{
		SyntheticStore st;
		VisionConfig vc;
		vc.arch                    = VisionArch::Qwen3Vl;
		vc.norm_kind               = VisionNormKind::LayerNorm;
		vc.act_kind                = VisionActKind::GeluTanh;
		vc.pos_embed_kind          = VisionPosEmbedKind::Learned2DBilinear;
		vc.projector_kind          = VisionProjectorKind::QwenSpatialMerger;
		vc.depth                   = 2u;
		vc.hidden_size             = 16u;
		vc.intermediate_size       = 32u;
		vc.out_hidden_size         = 24u;
		vc.num_heads               = 2u;
		vc.patch_size              = 4u;
		vc.temporal_patch_size     = 2u;
		vc.spatial_merge_size      = 2u;
		vc.num_position_embeddings = 16u; /* 4x4 grid */
		vc.min_pixels              = 64u;
		vc.max_pixels              = 1024u;
		vc.deepstack_visual_indexes = {0u, 1u};
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_common_vit_blocks(st, vc, false);
		const uint32_t MD = 16u * 4u;
		st.add_f32("vision.merger.norm.weight", {16u}, std::vector<float>(16u, 1.0f));
		st.add_f32("vision.merger.norm.bias", {16u}, std::vector<float>(16u, 0.0f));
		st.add_f32("vision.merger.fc1.weight", {MD, MD}, det_weights(MD * MD, 500u));
		st.add_f32("vision.merger.fc1.bias", {MD}, det_weights(MD, 501u));
		st.add_f32("vision.merger.fc2.weight", {MD, 24u}, det_weights(MD * 24u, 502u));
		st.add_f32("vision.merger.fc2.bias", {24u}, det_weights(24u, 503u));
		for (uint32_t ds = 0; ds < 2u; ds++) {
			const std::string p = "vision.deepstack." + std::to_string(ds) + ".";
			st.add_f32(p + "norm.weight", {MD}, std::vector<float>(MD, 1.0f));
			st.add_f32(p + "norm.bias", {MD}, std::vector<float>(MD, 0.0f));
			st.add_f32(p + "fc1.weight", {MD, MD}, det_weights(MD * MD, 510u + ds * 10u));
			st.add_f32(p + "fc1.bias", {MD}, det_weights(MD, 511u + ds * 10u));
			st.add_f32(p + "fc2.weight", {MD, 24u}, det_weights(MD * 24u, 512u + ds * 10u));
			st.add_f32(p + "fc2.bias", {24u}, det_weights(24u, 513u + ds * 10u));
		}

		PreprocessedImage prep;
		std::string err;
		CHECK(vision_preprocess_image(vc, img, VisionDetailLevel::Auto, prep, &err) == 0);
		CHECK(prep.geom.grid_h == 4u && prep.geom.grid_w == 4u && prep.geom.n_visual_tokens == 4u);

		auto vb = create_cpu_vision_backend();
		CHECK(vb->load(st, vc, &err) == 0);
		VisionOutput out;
		CHECK(vb->encode(prep, out, &err) == 0);
		CHECK(out.n_tokens == 4u && out.d_model == 24u);
		CHECK(out.deepstack.size() == 2u);
		CHECK(out.deepstack[0].first == 0u && out.deepstack[1].first == 1u);
		for (float f : out.embeddings) CHECK(std::isfinite(f));

		/* VisionEmbedCache hit & LRU eviction */
		VisionEmbedCache cache(out.byte_size() * 2u);
		VisionEmbedCacheKey k1{{1}, img.sha256, 16u, 16u};
		VisionEmbedCacheKey k2{{2}, img.sha256, 16u, 16u};
		VisionEmbedCacheKey k3{{3}, img.sha256, 16u, 16u};
		CHECK(cache.get(k1) == nullptr);
		cache.put(k1, std::make_shared<VisionOutput>(out));
		CHECK(cache.get(k1) != nullptr);
		cache.put(k2, std::make_shared<VisionOutput>(out));
		cache.put(k3, std::make_shared<VisionOutput>(out)); /* evicts k2 (k1 was touched) or k1 */
		const auto cs = cache.stats();
		CHECK(cs.entries <= 2u && cs.evictions >= 1u && cs.hits == 1u);
	}

	/* 2. Pixtral (RMSNorm, 2D RoPE, SwiGLU, spatial patch merger + GELU MLP) */
	{
		SyntheticStore st;
		VisionConfig vc;
		vc.arch                     = VisionArch::Pixtral;
		vc.norm_kind                = VisionNormKind::RmsNorm;
		vc.act_kind                 = VisionActKind::SiluGated;
		vc.pos_embed_kind           = VisionPosEmbedKind::None;
		vc.projector_kind           = VisionProjectorKind::PixtralMergerMlp;
		vc.has_pre_norm             = true;
		vc.has_qkv_bias             = false;
		vc.has_mlp_bias             = false;
		vc.has_patch_bias           = false;
		vc.has_spatial_patch_merger = true;
		vc.depth                    = 2u;
		vc.hidden_size              = 16u;
		vc.intermediate_size        = 32u;
		vc.out_hidden_size          = 24u;
		vc.num_heads                = 2u;
		vc.patch_size               = 4u;
		vc.temporal_patch_size      = 1u;
		vc.spatial_merge_size       = 2u;
		vc.image_size               = 16u;
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_common_vit_blocks(st, vc, true);
		st.add_f32("vision.merger.norm.weight", {16u}, std::vector<float>(16u, 1.0f));
		st.add_f32("vision.merger.patch_merger.weight", {64u, 16u}, det_weights(64u * 16u, 600u));
		st.add_f32("vision.merger.fc1.weight", {16u, 24u}, det_weights(16u * 24u, 601u));
		st.add_f32("vision.merger.fc1.bias", {24u}, det_weights(24u, 602u));
		st.add_f32("vision.merger.fc2.weight", {24u, 24u}, det_weights(24u * 24u, 603u));
		st.add_f32("vision.merger.fc2.bias", {24u}, det_weights(24u, 604u));

		PreprocessedImage prep;
		std::string err;
		CHECK(vision_preprocess_image(vc, img, VisionDetailLevel::Auto, prep, &err) == 0);
		auto vb = create_cpu_vision_backend();
		CHECK(vb->load(st, vc, &err) == 0);
		VisionOutput out;
		CHECK(vb->encode(prep, out, &err) == 0);
		CHECK(out.n_tokens == 4u && out.d_model == 24u);
		for (float f : out.embeddings) CHECK(std::isfinite(f));
	}

	/* 3. SigLIP (Gemma 3 AvgPoolRms + 1+w RMSNorm + transposed input_proj) */
	{
		SyntheticStore st;
		VisionConfig vc;
		vc.arch                    = VisionArch::SigLip;
		vc.norm_kind               = VisionNormKind::LayerNorm;
		vc.act_kind                = VisionActKind::GeluTanh;
		vc.pos_embed_kind          = VisionPosEmbedKind::Learned2DBicubic;
		vc.projector_kind          = VisionProjectorKind::SigLipAvgPoolRms;
		vc.has_post_norm           = true;
		vc.depth                   = 2u;
		vc.hidden_size             = 16u;
		vc.intermediate_size       = 32u;
		vc.out_hidden_size         = 24u;
		vc.num_heads               = 2u;
		vc.patch_size              = 4u;
		vc.temporal_patch_size     = 1u;
		vc.spatial_merge_size      = 1u;
		vc.image_size              = 16u;
		vc.num_position_embeddings = 16u;
		vc.mm_tokens_per_image     = 4u; /* 4x4 patches -> 2x2 avg-pool -> 4 tokens */
		st.vis_cfg = vc;
		st.has_vis = true;
		populate_common_vit_blocks(st, vc, true);
		st.add_f32("vision.merger.soft_emb_norm.weight", {16u}, std::vector<float>(16u, 0.0f));
		st.add_f32("vision.merger.input_proj.weight", {16u, 24u}, det_weights(16u * 24u, 700u));

		PreprocessedImage prep;
		std::string err;
		CHECK(vision_preprocess_image(vc, img, VisionDetailLevel::Auto, prep, &err) == 0);
		CHECK(prep.geom.n_visual_tokens == 4u);
		auto vb = create_cpu_vision_backend();
		CHECK(vb->load(st, vc, &err) == 0);
		VisionOutput out;
		CHECK(vb->encode(prep, out, &err) == 0);
		CHECK(out.n_tokens == 4u && out.d_model == 24u);
		for (float f : out.embeddings) CHECK(std::isfinite(f));
	}
}

/* ---- Test 6: CpuRefBackend inject_token_embeddings, DeepStack, 3D MRoPE, StateSnapshot ---- */
static void test_cpu_backend_multimodal_hooks()
{
	SyntheticStore st;
	ModelConfig &cfg = st.model_cfg;
	cfg.arch        = ArchKind::Qwen3;
	cfg.arch_name   = "qwen3";
	cfg.vocab_size  = 32u;
	cfg.n_layers    = 2u;
	cfg.d_model     = 16u;
	cfg.d_ff        = 32u;
	cfg.n_heads     = 2u;
	cfg.n_kv_heads  = 2u;
	cfg.head_dim    = 8u;
	cfg.rotary_dim  = 8u;
	cfg.max_seq_len = 64u;
	cfg.rope_theta  = 10000.0f;
	cfg.rope_neox   = true;
	cfg.mrope.enabled     = true;
	cfg.mrope.interleaved = true;
	cfg.mrope.section[0]  = 2u;
	cfg.mrope.section[1]  = 1u;
	cfg.mrope.section[2]  = 1u;

	st.add_f32("token_embd.weight", {16u, 32u}, det_weights(16u * 32u, 800u));
	st.add_f32("output_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
	st.add_f32("output.weight", {16u, 32u}, det_weights(16u * 32u, 801u));
	for (uint32_t l = 0; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		st.add_f32(p + "attn_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
		st.add_f32(p + "attn_q.weight", {16u, 16u}, det_weights(256u, 810u + l * 10u));
		st.add_f32(p + "attn_k.weight", {16u, 16u}, det_weights(256u, 811u + l * 10u));
		st.add_f32(p + "attn_v.weight", {16u, 16u}, det_weights(256u, 812u + l * 10u));
		st.add_f32(p + "attn_output.weight", {16u, 16u}, det_weights(256u, 813u + l * 10u));
		st.add_f32(p + "ffn_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
		st.add_f32(p + "ffn_gate.weight", {16u, 32u}, det_weights(512u, 814u + l * 10u));
		st.add_f32(p + "ffn_up.weight", {16u, 32u}, det_weights(512u, 815u + l * 10u));
		st.add_f32(p + "ffn_down.weight", {32u, 16u}, det_weights(512u, 816u + l * 10u));
	}

	auto cpu = create_cpu_backend();
	CHECK(cpu->load_model(st, cfg, 0u, 2u, true, true) == 0);
	CHECK(cpu->alloc_state(64u) == 0);

	/* 1. Verify degenerate 3D MRoPE (t=h=w=0,1,2,3) matches 1D RoPE bit-for-bit */
	const int32_t toks[4] = {1, 2, 3, 4};
	std::vector<float> logits_1d(32u), logits_3d(32u);
	CHECK(cpu->embed_tokens(toks, 4u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	CHECK(cpu->final_norm_and_lm_head(4u, true, logits_1d.data()) == 0);

	cpu->reset_state();
	const int32_t pos_linear[12] = {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3};
	CHECK(cpu->embed_tokens(toks, 4u) == 0);
	CHECK(cpu->set_mrope_positions(pos_linear, 4u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	CHECK(cpu->final_norm_and_lm_head(4u, true, logits_3d.data()) == 0);
	for (size_t i = 0; i < 32u; i++) CHECK_NEAR(logits_1d[i], logits_3d[i], 1e-6);

	/* 2. Verify inject_token_embeddings + DeepStack + 2D MRoPE + mrope_delta + StateSnapshot */
	cpu->reset_state();
	const uint32_t rows[2] = {1u, 2u};
	const auto vis_emb = det_weights(2u * 16u, 900u, 0.25f);
	const auto ds_emb  = det_weights(2u * 16u, 901u, 0.10f);
	const int32_t pos_img[12] = {0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3};
	CHECK(cpu->embed_tokens(toks, 4u) == 0);
	CHECK(cpu->inject_token_embeddings(4u, rows, vis_emb.data(), 2u) == 0);
	CHECK(cpu->set_deepstack_embeddings(0u, 4u, rows, ds_emb.data(), 2u) == 0);
	CHECK(cpu->set_mrope_positions(pos_img, 4u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	cpu->set_slot_mrope_delta(0u, -1);
	CHECK(cpu->slot_mrope_delta(0u) == -1);

	StateSnapshot snap;
	CHECK(cpu->capture_state_snapshot(4u, 0u, snap) == 0);
	CHECK(snap.mrope_delta == -1);

	const int32_t dec_tok = 5;
	std::vector<float> dec_a(32u), dec_b(32u);
	CHECK(cpu->embed_tokens(&dec_tok, 1u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 4u, 1u) == 0);
	CHECK(cpu->final_norm_and_lm_head(1u, true, dec_a.data()) == 0);

	/* Restore snapshot and confirm decode with restored mrope_delta matches bit-for-bit */
	cpu->reset_state();
	CHECK(cpu->slot_mrope_delta(0u) == 0);
	CHECK(cpu->restore_state_snapshot(snap, 4u) == 0);
	CHECK(cpu->slot_mrope_delta(0u) == -1);
	CHECK(cpu->embed_tokens(&dec_tok, 1u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 4u, 1u) == 0);
	CHECK(cpu->final_norm_and_lm_head(1u, true, dec_b.data()) == 0);
	for (size_t i = 0; i < 32u; i++) CHECK_NEAR(dec_a[i], dec_b[i], 1e-6);
}

/* ---- Test 7: PR 1 Round 1 review regressions ---- */
static DecodedImage make_pattern_image(uint32_t w, uint32_t h)
{
	DecodedImage img;
	img.width  = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	for (size_t i = 0; i < img.rgb.size(); i++)
		img.rgb[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
	vision_compute_image_sha256(img);
	return img;
}

static float max_abs_diff_f(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return 1e30f;
	float m = 0.0f;
	for (size_t i = 0; i < a.size(); i++)
		m = std::max(m, std::fabs(a[i] - b[i]));
	return m;
}

static VisionConfig make_siglip_cfg(uint32_t depth, bool avgpool)
{
	VisionConfig vc;
	vc.arch                    = VisionArch::SigLip;
	vc.norm_kind               = VisionNormKind::LayerNorm;
	vc.act_kind                = VisionActKind::GeluTanh;
	vc.pos_embed_kind          = VisionPosEmbedKind::Learned2DBicubic;
	vc.projector_kind          = avgpool ? VisionProjectorKind::SigLipAvgPoolRms
					     : VisionProjectorKind::Mlp2LayerGelu;
	vc.has_post_norm           = avgpool;
	vc.depth                   = depth;
	vc.hidden_size             = 16u;
	vc.intermediate_size       = 32u;
	vc.out_hidden_size         = 24u;
	vc.num_heads               = 2u;
	vc.patch_size              = 4u;
	vc.spatial_merge_size      = 1u;
	vc.image_size              = 16u;
	vc.num_position_embeddings = 16u;
	if (avgpool)
		vc.mm_tokens_per_image = 4u;
	return vc;
}

static int encode_with(SyntheticStore &st, const VisionConfig &vc, const DecodedImage &img,
		       VisionOutput &out)
{
	PreprocessedImage prep;
	std::string err;
	int rc = vision_preprocess_image(vc, img, VisionDetailLevel::Auto, prep, &err);
	if (rc != 0)
		return rc;
	auto vb = create_cpu_vision_backend();
	rc = vb->load(st, vc, &err);
	if (rc != 0)
		return rc;
	return vb->encode(prep, out, &err);
}

static void write_text_file(const std::string &path, const std::string &text)
{
	std::ofstream f(path);
	f << text;
}

static void test_review_round1_vision_configs()
{
	const DecodedImage img = make_pattern_image(16u, 16u);
	std::string err;

	/* 1. Gemma 3: GGUF bakes +1 into mm.soft_emb_norm.weight; HF stores w and applies (1 + w). */
	{
		const std::string path = "/tmp/cinder_test_gemma3_" + std::to_string(getpid()) + ".gguf";
		GgufWriter w;
		w.add_str("general.architecture", "clip");
		w.add_bool("clip.has_vision_encoder", true);
		w.add_str("clip.projector_type", "gemma3");
		w.add_u32("clip.vision.block_count", 2u);
		w.add_u32("clip.vision.embedding_length", 16u);
		w.add_u32("clip.vision.feed_forward_length", 32u);
		w.add_u32("clip.vision.projection_dim", 24u);
		w.add_u32("clip.vision.attention.head_count", 2u);
		w.add_u32("clip.vision.patch_size", 4u);
		w.add_u32("clip.vision.image_size", 16u);
		w.add_u32("clip.vision.mm_tokens_per_image", 4u);
		w.add_u32("clip.vision.image_min_pixels", 1234u);
		w.add_u32("clip.vision.image_max_pixels", 99999u);
		w.add_tensor_f32("v.patch_embd.weight", {4u, 4u, 3u, 16u}, det_weights(4u * 4u * 3u * 16u, 1u));
		CHECK(w.write(path));
		GgufFile g;
		CHECK(g.open(path, &err) == 0);
		VisionConfig gv;
		CHECK(g.parse_vision_config(gv, &err) == 0);
		CHECK(gv.projector_kind == VisionProjectorKind::SigLipAvgPoolRms);
		CHECK(gv.soft_emb_norm_offset_applied);
		CHECK(gv.use_bilinear_resize);
		CHECK(!gv.vision_rope_interleaved);
		CHECK(gv.min_pixels == 1234u && gv.max_pixels == 99999u);
		g.close();
		std::remove(path.c_str());
	}
	{
		auto build = [&](SyntheticStore &st, const VisionConfig &vc, float soft_shift) {
			st.vis_cfg = vc;
			st.has_vis = true;
			populate_common_vit_blocks(st, vc, true);
			std::vector<float> sw = det_weights(16u, 710u, 0.3f);
			for (float &x : sw)
				x += soft_shift;
			st.add_f32("vision.merger.soft_emb_norm.weight", {16u}, sw);
			st.add_f32("vision.merger.input_proj.weight", {16u, 24u}, det_weights(16u * 24u, 700u));
		};
		VisionConfig hf = make_siglip_cfg(2u, true);
		VisionConfig gg = hf;
		gg.soft_emb_norm_offset_applied = true;
		SyntheticStore s_hf, s_gg, s_bad;
		build(s_hf, hf, 0.0f);   /* HF weight w, applied as 1 + w */
		build(s_gg, gg, 1.0f);   /* GGUF weight w + 1, applied as-is */
		build(s_bad, hf, 1.0f);  /* GGUF-style weight with the HF flag: double offset */
		VisionOutput o_hf, o_gg, o_bad;
		CHECK(encode_with(s_hf, hf, img, o_hf) == 0);
		CHECK(encode_with(s_gg, gg, img, o_gg) == 0);
		CHECK(encode_with(s_bad, hf, img, o_bad) == 0);
		CHECK(max_abs_diff_f(o_hf.embeddings, o_gg.embeddings) < 1e-5f);
		CHECK(max_abs_diff_f(o_hf.embeddings, o_bad.embeddings) > 1e-3f);
	}

	/* 2. Pixtral GGUF: interleaved RoPE flag, mm.input_norm alias, image break/end IDs. */
	{
		const std::string path = "/tmp/cinder_test_pixtral_" + std::to_string(getpid()) + ".gguf";
		GgufWriter w;
		w.add_str("general.architecture", "clip");
		w.add_bool("clip.has_vision_encoder", true);
		w.add_str("clip.projector_type", "pixtral");
		w.add_u32("clip.vision.block_count", 2u);
		w.add_u32("clip.vision.embedding_length", 16u);
		w.add_u32("clip.vision.feed_forward_length", 32u);
		w.add_u32("clip.vision.projection_dim", 24u);
		w.add_u32("clip.vision.attention.head_count", 2u);
		w.add_u32("clip.vision.patch_size", 4u);
		w.add_u32("clip.vision.image_size", 16u);
		w.add_u32("clip.vision.image_break_token_id", 12u);
		w.add_u32("clip.vision.image_end_token_id", 13u);
		w.add_tensor_f32("v.patch_embd.weight", {4u, 4u, 3u, 16u}, det_weights(4u * 4u * 3u * 16u, 1u));
		w.add_tensor_f32("mm.input_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
		CHECK(w.write(path));
		GgufFile g;
		CHECK(g.open(path, &err) == 0);
		VisionConfig pv;
		CHECK(g.parse_vision_config(pv, &err) == 0);
		CHECK(pv.arch == VisionArch::Pixtral);
		CHECK(pv.vision_rope_interleaved);
		CHECK(!pv.soft_emb_norm_offset_applied);
		CHECK(pv.image_break_token_id == 12 && pv.image_end_token_id == 13);
		CHECK(g.find_tensor("vision.merger.norm.weight") != nullptr);
		g.close();
		std::remove(path.c_str());
	}
	{
		auto make = [&](SyntheticStore &st, VisionConfig &vc, bool interleave_weights) {
			vc.arch                     = VisionArch::Pixtral;
			vc.norm_kind                = VisionNormKind::RmsNorm;
			vc.act_kind                 = VisionActKind::SiluGated;
			vc.pos_embed_kind           = VisionPosEmbedKind::None;
			vc.projector_kind           = VisionProjectorKind::PixtralMergerMlp;
			vc.has_pre_norm             = true;
			vc.has_qkv_bias             = false;
			vc.has_mlp_bias             = false;
			vc.has_patch_bias           = false;
			vc.has_spatial_patch_merger = true;
			vc.depth                    = 2u;
			vc.hidden_size              = 16u;
			vc.intermediate_size        = 32u;
			vc.out_hidden_size          = 24u;
			vc.num_heads                = 2u;
			vc.patch_size               = 4u;
			vc.spatial_merge_size       = 2u;
			vc.image_size               = 16u;
			st.vis_cfg = vc;
			st.has_vis = true;
			populate_common_vit_blocks(st, vc, true);
			{ /* Large Q/K so attention is sharply position-sensitive. */
				const uint32_t D = 16u, hd = 8u;
				for (uint32_t l = 0u; l < 2u; l++) {
					const char *names[2] = {"attn_q", "attn_k"};
					for (int which = 0; which < 2; which++) {
						const std::vector<float> canon =
							det_weights(D * D, 200u + which + l * 20u, 3.0f);
						std::vector<float> perm = canon;
						for (uint32_t h = 0u; h < 2u && interleave_weights; h++)
							for (uint32_t k = 0u; k < hd / 2u; k++) {
								std::memcpy(&perm[(h * hd + 2u * k) * D], &canon[(h * hd + k) * D],
									    D * sizeof(float));
								std::memcpy(&perm[(h * hd + 2u * k + 1u) * D],
									    &canon[(h * hd + hd / 2u + k) * D], D * sizeof(float));
							}
						st.add_f32("vision.blk." + std::to_string(l) + "." + names[which] + ".weight",
							   {D, D}, perm);
					}
				}
			}
			st.add_f32("vision.merger.norm.weight", {16u}, std::vector<float>(16u, 1.0f));
			st.add_f32("vision.merger.patch_merger.weight", {64u, 16u}, det_weights(64u * 16u, 600u));
			st.add_f32("vision.merger.fc1.weight", {16u, 24u}, det_weights(16u * 24u, 601u));
			st.add_f32("vision.merger.fc1.bias", {24u}, det_weights(24u, 602u));
			st.add_f32("vision.merger.fc2.weight", {24u, 24u}, det_weights(24u * 24u, 603u));
			st.add_f32("vision.merger.fc2.bias", {24u}, det_weights(24u, 604u));
		};
		SyntheticStore s_ref, s_gguf, s_bad;
		VisionConfig v_ref, v_gguf, v_bad;
		make(s_ref, v_ref, false);
		make(s_gguf, v_gguf, true);
		v_gguf.vision_rope_interleaved = true;
		s_gguf.vis_cfg = v_gguf;
		make(s_bad, v_bad, true); /* interleaved weights but flag unset -> must differ */
		VisionOutput o_ref, o_gguf, o_bad;
		CHECK(encode_with(s_ref, v_ref, img, o_ref) == 0);
		CHECK(encode_with(s_gguf, v_gguf, img, o_gguf) == 0);
		CHECK(encode_with(s_bad, v_bad, img, o_bad) == 0);
		CHECK(max_abs_diff_f(o_ref.embeddings, o_gguf.embeddings) < 1e-6f);
		float mag = 0.0f;
		for (float x : o_ref.embeddings)
			mag = std::max(mag, std::fabs(x));
		CHECK(max_abs_diff_f(o_ref.embeddings, o_bad.embeddings) > 1e-4f * mag);
	}

	/* 3. MLX channels-last patch embedding [out, (t,) py, px, c] vs PyTorch (c, t, py, px). */
	{
		VisionConfig vc;
		vc.arch                    = VisionArch::Qwen3Vl;
		vc.norm_kind               = VisionNormKind::LayerNorm;
		vc.act_kind                = VisionActKind::GeluTanh;
		vc.pos_embed_kind          = VisionPosEmbedKind::Learned2DBilinear;
		vc.projector_kind          = VisionProjectorKind::QwenSpatialMerger;
		vc.depth                   = 1u;
		vc.hidden_size             = 16u;
		vc.intermediate_size       = 32u;
		vc.out_hidden_size         = 24u;
		vc.num_heads               = 2u;
		vc.patch_size              = 4u;
		vc.temporal_patch_size     = 2u;
		vc.spatial_merge_size      = 2u;
		vc.num_position_embeddings = 16u;
		vc.min_pixels              = 64u;
		vc.max_pixels              = 1024u;
		auto build = [&](SyntheticStore &st, const VisionConfig &c, bool channels_last) {
			st.vis_cfg = c;
			st.has_vis = true;
			populate_common_vit_blocks(st, c, false);
			const uint32_t D = 16u, T = 2u, P = 4u, C = 3u, K = C * T * P * P;
			const std::vector<float> canon = det_weights(static_cast<size_t>(D) * K, 100u);
			std::vector<float> w = canon;
			if (channels_last) {
				for (uint32_t d = 0u; d < D; d++)
					for (uint32_t c = 0u; c < C; c++)
						for (uint32_t t = 0u; t < T; t++)
							for (uint32_t py = 0u; py < P; py++)
								for (uint32_t px = 0u; px < P; px++)
									w[d * K + ((t * P + py) * P + px) * C + c] =
										canon[d * K + ((c * T + t) * P + py) * P + px];
			}
			st.add_f32("vision.patch_embed.weight", {K, D}, w);
			const uint32_t MD = 64u;
			st.add_f32("vision.merger.norm.weight", {16u}, std::vector<float>(16u, 1.0f));
			st.add_f32("vision.merger.norm.bias", {16u}, std::vector<float>(16u, 0.0f));
			st.add_f32("vision.merger.fc1.weight", {MD, MD}, det_weights(MD * MD, 500u));
			st.add_f32("vision.merger.fc1.bias", {MD}, det_weights(MD, 501u));
			st.add_f32("vision.merger.fc2.weight", {MD, 24u}, det_weights(MD * 24u, 502u));
			st.add_f32("vision.merger.fc2.bias", {24u}, det_weights(24u, 503u));
		};
		VisionConfig cl = vc;
		cl.patch_embed_channels_last = true;
		SyntheticStore s_pt, s_mlx, s_bad;
		build(s_pt, vc, false);
		build(s_mlx, cl, true);
		build(s_bad, vc, true); /* channels-last weights, flag unset */
		VisionOutput o_pt, o_mlx, o_bad;
		CHECK(encode_with(s_pt, vc, img, o_pt) == 0);
		CHECK(encode_with(s_mlx, cl, img, o_mlx) == 0);
		CHECK(encode_with(s_bad, vc, img, o_bad) == 0);
		CHECK(max_abs_diff_f(o_pt.embeddings, o_mlx.embeddings) < 1e-5f);
		CHECK(max_abs_diff_f(o_pt.embeddings, o_bad.embeddings) > 1e-4f);
	}

	/* 4. LLaVA-SigLIP: vision_feature_layer = -2 (stop before final block) and no post-norm. */
	{
		const std::string dir = "/tmp/cinder_test_llava_cfg_" + std::to_string(getpid());
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
		std::filesystem::create_directories(dir, ec);
		const std::string cfg_json = R"({
			"model_type": "llava",
			"architectures": ["LlavaForConditionalGeneration"],
			"vision_feature_layer": -2,
			"image_token_index": 32000,
			"text_config": { "model_type": "llama", "hidden_size": 24 },
			"vision_config": {
				"model_type": "siglip_vision_model",
				"hidden_size": 16, "intermediate_size": 32,
				"num_hidden_layers": 3, "num_attention_heads": 2,
				"patch_size": 4, "image_size": 16
			}
		})";
		write_text_file(dir + "/config.json", cfg_json);
		JsonValue root;
		CHECK(json_parse(cfg_json, root, &err) == 0);
		VisionConfig lv;
		CHECK(hf_parse_vision_config(dir, root, lv, &err) == 0);
		CHECK(lv.arch == VisionArch::SigLip);
		CHECK(lv.projector_kind == VisionProjectorKind::Mlp2LayerGelu);
		CHECK(lv.vision_feature_layer == -2);
		CHECK(!lv.has_post_norm);
		CHECK(!lv.use_bilinear_resize);
		CHECK(!lv.soft_emb_norm_offset_applied);
		/* preprocessor_config.json resample == 2 (PIL BILINEAR) selects the bilinear resizer. */
		write_text_file(dir + "/preprocessor_config.json", R"({ "resample": 2 })");
		VisionConfig lv2;
		CHECK(hf_parse_vision_config(dir, root, lv2, &err) == 0);
		CHECK(lv2.use_bilinear_resize);
		std::filesystem::remove_all(dir, ec);

		/* Gemma 3 HF config: bilinear by default, offset not baked in. */
		JsonValue groot;
		CHECK(json_parse(R"({
			"model_type": "gemma3",
			"architectures": ["Gemma3ForConditionalGeneration"],
			"mm_tokens_per_image": 4,
			"image_token_index": 262144,
			"text_config": { "model_type": "gemma3_text", "hidden_size": 24 },
			"vision_config": {
				"model_type": "siglip_vision_model",
				"hidden_size": 16, "intermediate_size": 32,
				"num_hidden_layers": 2, "num_attention_heads": 2,
				"patch_size": 4, "image_size": 16
			}
		})", groot, &err) == 0);
		VisionConfig gv;
		CHECK(hf_parse_vision_config("", groot, gv, &err) == 0);
		CHECK(gv.projector_kind == VisionProjectorKind::SigLipAvgPoolRms);
		CHECK(gv.use_bilinear_resize);
		CHECK(gv.has_post_norm);
		CHECK(!gv.soft_emb_norm_offset_applied);
		CHECK(gv.vision_feature_layer == -1);

		/* Numeric: -2 over 3 blocks == 2-block encoder; -1 differs. */
		auto build = [&](SyntheticStore &st, const VisionConfig &c) {
			st.vis_cfg = c;
			st.has_vis = true;
			populate_common_vit_blocks(st, c, true);
			st.add_f32("vision.merger.fc1.weight", {16u, 32u}, det_weights(16u * 32u, 800u));
			st.add_f32("vision.merger.fc1.bias", {32u}, det_weights(32u, 801u));
			st.add_f32("vision.merger.fc2.weight", {32u, 24u}, det_weights(32u * 24u, 802u));
			st.add_f32("vision.merger.fc2.bias", {24u}, det_weights(24u, 803u));
		};
		VisionConfig c3 = make_siglip_cfg(3u, false);
		c3.vision_feature_layer = -2;
		VisionConfig c3_last = make_siglip_cfg(3u, false);
		VisionConfig c2 = make_siglip_cfg(2u, false);
		SyntheticStore s3, s3_last, s2;
		build(s3, c3);
		build(s3_last, c3_last);
		build(s2, c2);
		VisionOutput o3, o3_last, o2;
		CHECK(encode_with(s3, c3, img, o3) == 0);
		CHECK(encode_with(s3_last, c3_last, img, o3_last) == 0);
		CHECK(encode_with(s2, c2, img, o2) == 0);
		CHECK(max_abs_diff_f(o3.embeddings, o2.embeddings) < 1e-6f);
		CHECK(max_abs_diff_f(o3.embeddings, o3_last.embeddings) > 1e-4f);
	}
}

static void test_review_round1_preprocess()
{
	std::string err;
	/* Qwen smart_resize rejects extreme aspect ratios (> 200:1) but accepts 200:1. */
	VisionConfig qc;
	qc.arch                = VisionArch::Qwen3Vl;
	qc.patch_size          = 4u;
	qc.spatial_merge_size  = 2u;
	qc.temporal_patch_size = 2u;
	qc.min_pixels          = 64u;
	qc.max_pixels          = 1u << 20;
	VisionGridGeometry g;
	CHECK(vision_compute_grid(qc, 1000u, 4u, VisionDetailLevel::Auto, g, &err) == -EINVAL);
	CHECK(vision_compute_grid(qc, 4u, 1000u, VisionDetailLevel::Auto, g, &err) == -EINVAL);
	CHECK(vision_compute_grid(qc, 1000u, 5u, VisionDetailLevel::Auto, g, &err) == 0);

	/* Deterministic separable bilinear (triangle) resampler vs bicubic. */
	VisionConfig sc = make_siglip_cfg(1u, true);
	sc.image_size = 8u;
	const DecodedImage img = make_pattern_image(16u, 16u);
	PreprocessedImage cubic, linear;
	CHECK(vision_preprocess_image(sc, img, VisionDetailLevel::Auto, cubic, &err) == 0);
	sc.use_bilinear_resize = true;
	CHECK(vision_preprocess_image(sc, img, VisionDetailLevel::Auto, linear, &err) == 0);
	CHECK(max_abs_diff_f(cubic.patches, linear.patches) > 1e-3f);
	/* Interior 2x downscale: out[i] = (.25 p[2i-1] + .75 p[2i] + .75 p[2i+1] + .25 p[2i+2]) / 2 per axis. */
	{
		auto src = [&](int x, int y, int c) {
			return static_cast<double>(img.rgb[(static_cast<size_t>(y) * 16u + x) * 3u + c]);
		};
		const double wx[4] = {0.25, 0.75, 0.75, 0.25};
		double acc = 0.0;
		/* output pixel (1,1) covers source rows/cols 1..4 */
		for (int ky = 0; ky < 4; ky++)
			for (int kx = 0; kx < 4; kx++)
				acc += wx[ky] * wx[kx] * src(1 + kx, 1 + ky, 0) / 4.0;
		const double expect = (std::round(acc) / 255.0 - sc.image_mean[0]) / sc.image_std[0];
		/* patch (0,0), channel 0, py = px = 1 */
		CHECK_NEAR(linear.patches[(0u * 4u + 1u) * 4u + 1u], expect, 0.02);
	}
}

class ScopedSharedBuf {
public:
	~ScopedSharedBuf()
	{
		if (buf_)
			(void)macrdna_metal_buf_destroy(buf_);
		if (mctx_)
			macrdna_metal_ctx_destroy(mctx_);
	}
	bool init(size_t min_bytes)
	{
		if (macrdna_metal_ctx_create(&mctx_) != 0 || !mctx_)
			return false;
		const size_t sz = ((std::max<size_t>(min_bytes, MACRDNA_METAL_PAGE_SIZE) +
				    MACRDNA_METAL_PAGE_SIZE - 1u) / MACRDNA_METAL_PAGE_SIZE) * MACRDNA_METAL_PAGE_SIZE;
		void *raw = nullptr;
		if (posix_memalign(&raw, MACRDNA_METAL_PAGE_SIZE, sz) != 0 || !raw)
			return false;
		std::memset(raw, 0, sz);
		auto free_raw = [](void *, void *ptr, size_t) { std::free(ptr); };
		if (macrdna_metal_buf_wrap(mctx_, raw, 0u, sz, MACRDNA_METAL_FLAG_ALLOW_STAGED,
					  free_raw, nullptr, &buf_) != 0 || !buf_) {
			std::free(raw);
			return false;
		}
		return true;
	}
	macrdna_metal_buf_t *buf() const { return buf_; }

private:
	macrdna_metal_ctx_t *mctx_ = nullptr;
	macrdna_metal_buf_t *buf_  = nullptr;
};

static void test_review_round1_cpu_split_moe_multimodal()
{
	SyntheticStore st;
	ModelConfig &cfg = st.model_cfg;
	cfg.arch        = ArchKind::Qwen3;
	cfg.arch_name   = "qwen3";
	cfg.vocab_size  = 32u;
	cfg.n_layers    = 2u;
	cfg.d_model     = 16u;
	cfg.d_ff        = 32u;
	cfg.n_heads     = 2u;
	cfg.n_kv_heads  = 2u;
	cfg.head_dim    = 8u;
	cfg.rotary_dim  = 8u;
	cfg.max_seq_len = 64u;
	cfg.rope_theta  = 10000.0f;
	cfg.rope_neox   = true;
	cfg.mrope.enabled     = true;
	cfg.mrope.interleaved = true;
	cfg.mrope.section[0]  = 2u;
	cfg.mrope.section[1]  = 1u;
	cfg.mrope.section[2]  = 1u;
	st.add_f32("token_embd.weight", {16u, 32u}, det_weights(16u * 32u, 800u));
	st.add_f32("output_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
	st.add_f32("output.weight", {16u, 32u}, det_weights(16u * 32u, 801u));
	for (uint32_t l = 0; l < 2u; l++) {
		const std::string p = "blk." + std::to_string(l) + ".";
		st.add_f32(p + "attn_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
		st.add_f32(p + "attn_q.weight", {16u, 16u}, det_weights(256u, 810u + l * 10u));
		st.add_f32(p + "attn_k.weight", {16u, 16u}, det_weights(256u, 811u + l * 10u));
		st.add_f32(p + "attn_v.weight", {16u, 16u}, det_weights(256u, 812u + l * 10u));
		st.add_f32(p + "attn_output.weight", {16u, 16u}, det_weights(256u, 813u + l * 10u));
		st.add_f32(p + "ffn_norm.weight", {16u}, std::vector<float>(16u, 1.0f));
		st.add_f32(p + "ffn_gate.weight", {16u, 32u}, det_weights(512u, 814u + l * 10u));
		st.add_f32(p + "ffn_up.weight", {16u, 32u}, det_weights(512u, 815u + l * 10u));
		st.add_f32(p + "ffn_down.weight", {32u, 16u}, det_weights(512u, 816u + l * 10u));
	}
	auto cpu = create_cpu_backend();
	CHECK(cpu->load_model(st, cfg, 0u, 2u, true, true) == 0);
	CHECK(cpu->alloc_state(64u) == 0);
	ScopedSharedBuf sh;
	CHECK(sh.init(64u * 1024u));
	const size_t in_off = 0u, route_off = 8192u, out_off = 16384u;

	const int32_t toks[4] = {1, 2, 3, 4};
	const uint32_t rows[2] = {1u, 2u};
	const auto vis_emb = det_weights(2u * 16u, 900u, 0.25f);
	const auto ds_emb  = det_weights(2u * 16u, 901u, 0.10f);
	const int32_t pos_img[12] = {0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 3, 3};
	auto prep = [&]() {
		cpu->reset_state();
		CHECK(cpu->embed_tokens(toks, 4u) == 0);
		CHECK(cpu->inject_token_embeddings(4u, rows, vis_emb.data(), 2u) == 0);
		CHECK(cpu->set_deepstack_embeddings(0u, 4u, rows, ds_emb.data(), 2u) == 0);
		CHECK(cpu->set_mrope_positions(pos_img, 4u) == 0);
	};

	std::vector<float> plain(32u), ref(32u), split(32u), after(32u);
	cpu->reset_state();
	CHECK(cpu->embed_tokens(toks, 4u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	CHECK(cpu->final_norm_and_lm_head(4u, true, plain.data()) == 0);

	prep();
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	CHECK(cpu->final_norm_and_lm_head(4u, true, ref.data()) == 0);
	CHECK(max_abs_diff_f(plain, ref) > 1e-4f);

	/* Split path must consume MRoPE + DeepStack exactly like run_layer_range_slot. */
	prep();
	for (uint32_t l = 0u; l < 2u; l++) {
		uint32_t rem = 99u;
		CHECK(cpu->run_layer_split_moe_begin_slot(l, 0u, 0u, 4u, 0u, 0u, sh.buf(), in_off, route_off,
							  true, &rem) == 0);
		CHECK(cpu->run_layer_split_moe_local(l, 4u) == 0);
		CHECK(cpu->run_layer_split_moe_finish(l, 4u, sh.buf(), out_off, false, true) == 0);
	}
	CHECK(cpu->final_norm_and_lm_head(4u, true, split.data()) == 0);
	CHECK(max_abs_diff_f(ref, split) < 1e-5f);

	/* Pending multimodal inputs are cleared after the last layer: a following plain chunk is plain. */
	cpu->reset_state();
	CHECK(cpu->embed_tokens(toks, 4u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	CHECK(cpu->final_norm_and_lm_head(4u, true, after.data()) == 0);
	CHECK(max_abs_diff_f(plain, after) < 1e-6f);

	/* MRoPE size mismatch is rejected by the split-begin path. */
	prep();
	{
		uint32_t rem = 0u;
		CHECK(cpu->run_layer_split_moe_begin_slot(0u, 0u, 0u, 3u, 0u, 0u, sh.buf(), in_off, route_off,
							  true, &rem) == -EINVAL);
	}

	/* begin_batched drops stale single-slot multimodal inputs. */
	cpu->reset_state();
	CHECK(cpu->embed_tokens(toks, 4u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	CHECK(cpu->set_deepstack_embeddings(0u, 4u, rows, ds_emb.data(), 2u) == 0);
	CHECK(cpu->set_mrope_positions(pos_img, 4u) == 0);
	{
		const int32_t dec = 5;
		const BatchItem it[1] = {{0u, 4u}};
		uint32_t rem = 0u;
		CHECK(cpu->embed_tokens(&dec, 1u) == 0);
		CHECK(cpu->run_layer_split_moe_begin_batched(0u, it, 1u, 0u, 0u, sh.buf(), in_off, route_off,
							     true, &rem) == 0);
		CHECK(cpu->run_layer_split_moe_local(0u, 1u) == 0);
		CHECK(cpu->run_layer_split_moe_finish(0u, 1u, sh.buf(), out_off, false, true) == 0);
	}
	cpu->reset_state();
	CHECK(cpu->embed_tokens(toks, 4u) == 0);
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	CHECK(cpu->final_norm_and_lm_head(4u, true, after.data()) == 0);
	CHECK(max_abs_diff_f(plain, after) < 1e-6f);

	/* Prefix restore carries mrope_delta. */
	prep();
	CHECK(cpu->run_layer_range(0u, 2u, 0u, 4u) == 0);
	cpu->set_slot_mrope_delta(0u, -3);
	StateSnapshot snap;
	CHECK(cpu->capture_state_snapshot(4u, 0u, snap) == 0);
	CHECK(snap.mrope_delta == -3);
	cpu->reset_state();
	CHECK(cpu->slot_mrope_delta(0u) == 0);
	CHECK(cpu->restore_state_snapshot_prefix_slot(0u, snap, 4u, 0u) == 0);
	CHECK(cpu->slot_mrope_delta(0u) == -3);
}

int main()
{
	test_contracts_and_hf_mapping();
	test_gguf_mmproj();
	test_safetensors_vlm_store(false);
	test_safetensors_vlm_store(true);
	test_media_decoder_and_ssrf();
	test_preprocess_and_mrope();
	test_cpu_vision_backends_and_cache();
	test_cpu_backend_multimodal_hooks();
	test_review_round1_vision_configs();
	test_review_round1_preprocess();
	test_review_round1_cpu_split_moe_multimodal();

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_vision_cpu: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_vision_cpu: all PR 1 multimodal vision checks passed\n");
	return 0;
}
