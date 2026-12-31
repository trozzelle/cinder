/*
 * Cinder PR 3: tests/test_engine_vision_server.cpp
 *
 * Offline CPU/ASan/UBSan tests for the multimodal integration layer:
 *   1. .cpx v1/v2 persistence of the MRoPE decode delta (PrefixDiskStore) and PrefixCache two-tier reuse
 *   2. Tokenizer: multimodal chat rendering (built-in + Jinja2) and expand_multimodal_prompt() for
 *      Qwen3-VL, Pixtral (row breaks, explicit offsets) and SigLIP / Gemma 3
 *   3. DualGpuEngine (SingleCpu, synthetic Qwen3-VL-shaped model + external mmproj): multimodal generation,
 *      VisionEmbedCache reuse, collision-free PrefixCache keys, --no-vision rejection
 *   4. CinderServer HTTP: OpenAI chat / responses, Anthropic messages + count_tokens, Ollama chat / generate,
 *      PDFs, error cases (text-only server, remote URLs off, >32 images), /v1/models + /v1/status vision fields
 *   5. CLI flags, model_fit vision accounting, router.toml vision keys and cinder chat image helpers
 */
#include "cli/cinder_chat.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router_config.h"
#include "fit/cli_options.h"
#include "formats/gguf.h"
#include "base/json.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "runtime/cache/prefix_cache.h"
#include "runtime/cache/prefix_disk_store.h"
#include "runtime/scheduler/scheduler.h"
#include "harness/scripted_qwen3_synth.h"
#include "server/server.h"
#include "text/tokenizer.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_image.h"
#include "modalities/vision/vision_preprocess.h"

#include <arpa/inet.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <fstream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace {

int g_fails = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define CHECK_MSG(cond, msg)                                                                       \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s -- %s\n", __FILE__, __LINE__, #cond,  \
				     std::string(msg).c_str());                                    \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s (aborting this test)\n", __FILE__,  \
				     __LINE__, #cond);                                             \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

/* ------------------------------------------------------------------------------------------------ */
/* Media builders                                                                                   */
/* ------------------------------------------------------------------------------------------------ */

uint32_t png_crc32(const uint8_t *buf, size_t len)
{
	uint32_t c = 0xFFFFFFFFu;
	for (size_t i = 0; i < len; i++) {
		c ^= buf[i];
		for (int b = 0; b < 8; b++)
			c = (c >> 1) ^ (0xEDB88320u & (~(c & 1u) + 1u));
	}
	return c ^ 0xFFFFFFFFu;
}

void push_be32(std::vector<uint8_t> &out, uint32_t v)
{
	out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
	out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
	out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
	out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void push_png_chunk(std::vector<uint8_t> &out, const char type[4], const std::vector<uint8_t> &data)
{
	push_be32(out, static_cast<uint32_t>(data.size()));
	const size_t start = out.size();
	out.insert(out.end(), type, type + 4);
	out.insert(out.end(), data.begin(), data.end());
	push_be32(out, png_crc32(out.data() + start, out.size() - start));
}

/* Valid RGBA PNG (zlib stored block), so the raw size must stay below 64 KiB. */
std::vector<uint8_t> make_png(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b)
{
	std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
	std::vector<uint8_t> ihdr;
	push_be32(ihdr, w);
	push_be32(ihdr, h);
	ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
	push_png_chunk(png, "IHDR", ihdr);

	std::vector<uint8_t> raw;
	for (uint32_t y = 0; y < h; y++) {
		raw.push_back(0);
		for (uint32_t x = 0; x < w; x++) {
			/* A mild gradient keeps different-colored images from being constant tensors. */
			raw.push_back(static_cast<uint8_t>(r + x));
			raw.push_back(static_cast<uint8_t>(g + y));
			raw.push_back(b);
			raw.push_back(255);
		}
	}
	std::vector<uint8_t> zlib = {0x78, 0x01, 0x01};
	const uint16_t len  = static_cast<uint16_t>(raw.size());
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

/* Grayscale PNG of w x h zero pixels, deflated with fixed Huffman (len 258 / dist 1 runs): tiny in bytes, huge decoded. */
std::vector<uint8_t> make_zero_gray_png(uint32_t w, uint32_t h)
{
	std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
	std::vector<uint8_t> ihdr;
	push_be32(ihdr, w);
	push_be32(ihdr, h);
	ihdr.insert(ihdr.end(), {8, 0, 0, 0, 0});
	push_png_chunk(png, "IHDR", ihdr);

	std::vector<uint8_t> z = {0x78, 0x01};
	uint32_t             acc = 0u;
	int                  nb  = 0;
	auto put_bits = [&](uint32_t v, int n, bool msb_first) {
		for (int i = 0; i < n; i++) {
			const uint32_t bit = msb_first ? ((v >> (n - 1 - i)) & 1u) : ((v >> i) & 1u);
			acc |= bit << nb;
			if (++nb == 8) {
				z.push_back(static_cast<uint8_t>(acc));
				acc = 0u;
				nb  = 0;
			}
		}
	};
	const uint64_t total = static_cast<uint64_t>(h) * (static_cast<uint64_t>(w) + 1u);
	put_bits(1u, 1, false); /* BFINAL */
	put_bits(1u, 2, false); /* BTYPE = fixed Huffman */
	put_bits(0x30u, 8, true); /* literal 0 */
	uint64_t left = total - 1u;
	while (left >= 258u) {
		put_bits(0xC5u, 8, true); /* length symbol 285 = 258 */
		put_bits(0u, 5, true);    /* distance 1 */
		left -= 258u;
	}
	while (left > 0u) {
		put_bits(0x30u, 8, true);
		left--;
	}
	put_bits(0u, 7, true); /* end of block */
	if (nb != 0)
		z.push_back(static_cast<uint8_t>(acc));
	push_be32(z, ((static_cast<uint32_t>(total % 65521u)) << 16) | 1u);
	push_png_chunk(png, "IDAT", z);
	push_png_chunk(png, "IEND", {});
	return png;
}

std::string make_two_page_pdf()
{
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

std::string base64_encode(const uint8_t *data, size_t len)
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

std::string b64(const std::vector<uint8_t> &v) { return base64_encode(v.data(), v.size()); }
std::string b64(const std::string &s)
{
	return base64_encode(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}

std::string png_uri(const std::vector<uint8_t> &png) { return "data:image/png;base64," + b64(png); }

DecodedImage make_image(uint32_t w, uint32_t h, uint32_t seed)
{
	DecodedImage img;
	img.width  = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	uint32_t s = seed * 2654435761u + 12345u;
	for (auto &px : img.rgb) {
		s  = s * 1664525u + 1013904223u;
		px = static_cast<uint8_t>(s >> 24);
	}
	vision_compute_image_sha256(img);
	return img;
}

/* ------------------------------------------------------------------------------------------------ */
/* Synthetic multimodal checkpoint                                                                  */
/* ------------------------------------------------------------------------------------------------ */

/* Minimal GGUF v3 writer for the external mmproj. */
struct GgufWriter {
	struct Meta {
		std::string          key;
		uint32_t             type;
		std::vector<uint8_t> payload;
	};
	struct Tensor {
		std::string           name;
		std::vector<uint64_t> dims;
		std::vector<uint8_t>  data;
	};
	std::vector<Meta>   metas;
	std::vector<Tensor> tensors;

	static void u32(std::vector<uint8_t> &b, uint32_t v)
	{
		for (int i = 0; i < 4; i++) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void u64(std::vector<uint8_t> &b, uint64_t v)
	{
		for (int i = 0; i < 8; i++) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
	}
	static void f32(std::vector<uint8_t> &b, float v)
	{
		uint32_t u = 0;
		std::memcpy(&u, &v, 4);
		u32(b, u);
	}
	static void str(std::vector<uint8_t> &b, const std::string &s)
	{
		u64(b, s.size());
		b.insert(b.end(), s.begin(), s.end());
	}
	void add_str(const std::string &k, const std::string &v)
	{
		Meta m{k, 8u, {}};
		str(m.payload, v);
		metas.push_back(std::move(m));
	}
	void add_u32(const std::string &k, uint32_t v)
	{
		Meta m{k, 4u, {}};
		u32(m.payload, v);
		metas.push_back(std::move(m));
	}
	void add_f32(const std::string &k, float v)
	{
		Meta m{k, 6u, {}};
		f32(m.payload, v);
		metas.push_back(std::move(m));
	}
	void add_bool(const std::string &k, bool v)
	{
		metas.push_back(Meta{k, 7u, {static_cast<uint8_t>(v ? 1u : 0u)}});
	}
	void add_f32_arr(const std::string &k, const std::vector<float> &vals)
	{
		Meta m{k, 9u, {}};
		u32(m.payload, 6u);
		u64(m.payload, vals.size());
		for (float f : vals) f32(m.payload, f);
		metas.push_back(std::move(m));
	}
	void add_tensor(const std::string &name, const std::vector<uint64_t> &dims, const std::vector<float> &vals)
	{
		Tensor t;
		t.name = name;
		t.dims = dims;
		t.data.resize(vals.size() * sizeof(float));
		if (!vals.empty())
			std::memcpy(t.data.data(), vals.data(), t.data.size());
		tensors.push_back(std::move(t));
	}
	bool write(const std::string &path) const
	{
		std::vector<uint8_t> out = {'G', 'G', 'U', 'F'};
		u32(out, 3u);
		u64(out, tensors.size());
		u64(out, metas.size());
		for (const auto &m : metas) {
			str(out, m.key);
			u32(out, m.type);
			out.insert(out.end(), m.payload.begin(), m.payload.end());
		}
		uint64_t              data_off = 0u;
		std::vector<uint64_t> offsets;
		for (const auto &t : tensors) {
			offsets.push_back(data_off);
			data_off = ((data_off + t.data.size()) + 31u) & ~31ull;
		}
		for (size_t i = 0; i < tensors.size(); i++) {
			str(out, tensors[i].name);
			u32(out, static_cast<uint32_t>(tensors[i].dims.size()));
			for (uint64_t d : tensors[i].dims) u64(out, d);
			u32(out, 0u); /* F32 */
			u64(out, offsets[i]);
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

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> v(n);
	uint32_t s = seed ^ 0x9E3779B9u;
	for (size_t i = 0; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		v[i] = (static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) / static_cast<float>(1 << 23)) * scale;
	}
	return v;
}

constexpr uint32_t kTextD = 64u; /* text model hidden size == mmproj projection_dim */

/*
 * Qwen3-VL ViT projector (1 block, hidden 16, patch 4, merge 2) projecting to the text model's 64-dim space.
 * Pixel budget [64, 4096] keeps every test image at a handful of visual tokens: a 16x16 image is 2x2 = 4 tokens,
 * a 32x32 image 4x4 = 16.
 */
bool write_mmproj(const std::string &path, uint32_t seed_bias = 0u)
{
	GgufWriter w;
	w.add_str("general.architecture", "clip");
	w.add_bool("clip.has_vision_encoder", true);
	w.add_str("clip.projector_type", "qwen3vl");
	w.add_u32("clip.vision.block_count", 1u);
	w.add_u32("clip.vision.embedding_length", 16u);
	w.add_u32("clip.vision.feed_forward_length", 32u);
	w.add_u32("clip.vision.projection_dim", kTextD);
	w.add_u32("clip.vision.attention.head_count", 2u);
	w.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
	w.add_u32("clip.vision.patch_size", 4u);
	w.add_u32("clip.vision.spatial_merge_size", 2u);
	w.add_u32("clip.vision.image_min_pixels", 64u);
	w.add_u32("clip.vision.image_max_pixels", 4096u);
	w.add_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
	w.add_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

	w.add_tensor("v.patch_embd.weight", {4u, 4u, 3u, 16u}, det_weights(4u * 4u * 3u * 16u, 1u));
	w.add_tensor("v.patch_embd.weight.1", {4u, 4u, 3u, 16u}, det_weights(4u * 4u * 3u * 16u, 2u));
	w.add_tensor("v.patch_embd.bias", {16u}, det_weights(16u, 3u));
	w.add_tensor("v.position_embd.weight", {16u, 16u}, det_weights(16u * 16u, 4u));
	w.add_tensor("v.blk.0.ln1.weight", {16u}, std::vector<float>(16u, 1.0f));
	w.add_tensor("v.blk.0.ln1.bias", {16u}, std::vector<float>(16u, 0.0f));
	w.add_tensor("v.blk.0.attn_qkv.weight", {16u, 48u}, det_weights(16u * 48u, 5u));
	w.add_tensor("v.blk.0.attn_qkv.bias", {48u}, det_weights(48u, 6u));
	w.add_tensor("v.blk.0.attn_out.weight", {16u, 16u}, det_weights(16u * 16u, 7u));
	w.add_tensor("v.blk.0.attn_out.bias", {16u}, det_weights(16u, 8u));
	w.add_tensor("v.blk.0.ln2.weight", {16u}, std::vector<float>(16u, 1.0f));
	w.add_tensor("v.blk.0.ln2.bias", {16u}, std::vector<float>(16u, 0.0f));
	w.add_tensor("v.blk.0.ffn_up.weight", {16u, 32u}, det_weights(16u * 32u, 9u));
	w.add_tensor("v.blk.0.ffn_up.bias", {32u}, det_weights(32u, 10u));
	w.add_tensor("v.blk.0.ffn_down.weight", {32u, 16u}, det_weights(32u * 16u, 11u));
	w.add_tensor("v.blk.0.ffn_down.bias", {16u}, det_weights(16u, 12u));
	w.add_tensor("v.post_ln.weight", {16u}, std::vector<float>(16u, 1.0f));
	w.add_tensor("v.post_ln.bias", {16u}, std::vector<float>(16u, 0.0f));
	w.add_tensor("mm.0.weight", {64u, 64u}, det_weights(64u * 64u, 13u));
	w.add_tensor("mm.0.bias", {64u}, det_weights(64u, 14u));
	w.add_tensor("mm.2.weight", {64u, kTextD}, det_weights(64u * kTextD, 15u + seed_bias));
	w.add_tensor("mm.2.bias", {kTextD}, det_weights(kTextD, 16u));
	return w.write(path);
}

/*
 * Text half of the VLM: the scripted Qwen3 of tests/scripted_qwen3_synth.h (every attention / MLP weight zero, greedy
 * output "ok" after the final newline of the prompt, whatever the prompt holds) plus the three Qwen-VL framing tokens and
 * an MRoPE rope_scaling block, so the engine builds 3-D positions and a decode delta for image requests.
 */
bool create_vlm_text_dir(const fs::path &dir)
{
	using namespace scripted_synth;
	fs::create_directories(dir);
	const std::vector<std::string> pieces = json_vocab_pieces();
	const uint32_t n_pieces = static_cast<uint32_t>(pieces.size());
	const char *const added[] = {"<|im_start|>",    "<|im_end|>", "<think>",        "</think>",
				     "<tool_call>",     "</tool_call>", "<|vision_start|>", "<|image_pad|>",
				     "<|vision_end|>"};
	const uint32_t V = n_pieces + 9u, D = kTextD, FF = 64u, NH = 2u, NKV = 1u, HD = 32u;

	std::vector<int32_t> chain;
	auto piece_id = [&](const std::string &p) -> int32_t {
		for (uint32_t i = 0; i < n_pieces; i++)
			if (pieces[i] == p)
				return static_cast<int32_t>(i);
		return -1;
	};
	chain.push_back(piece_id("\n"));
	chain.push_back(piece_id("o"));
	chain.push_back(piece_id("k"));
	chain.push_back(static_cast<int32_t>(n_pieces + 1u)); /* <|im_end|> */

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"]            = "qwen3";
	cfg["vocab_size"]            = static_cast<int64_t>(V);
	cfg["num_hidden_layers"]     = 2;
	cfg["hidden_size"]           = static_cast<int64_t>(D);
	cfg["intermediate_size"]     = static_cast<int64_t>(FF);
	cfg["num_attention_heads"]   = static_cast<int64_t>(NH);
	cfg["num_key_value_heads"]   = static_cast<int64_t>(NKV);
	cfg["head_dim"]              = static_cast<int64_t>(HD);
	cfg["rms_norm_eps"]          = 1e-6;
	cfg["rope_theta"]            = 10000.0;
	cfg["tie_word_embeddings"]   = false;
	cfg["image_token_id"]        = static_cast<int64_t>(n_pieces + 7u);
	cfg["vision_start_token_id"] = static_cast<int64_t>(n_pieces + 6u);
	cfg["vision_end_token_id"]   = static_cast<int64_t>(n_pieces + 8u);
	JsonValue rs = JsonValue::make_object();
	rs["rope_type"] = "mrope";
	JsonValue sect = JsonValue::make_array();
	for (int s : {6, 5, 5})
		sect.push_back(static_cast<int64_t>(s));
	rs["mrope_section"]     = std::move(sect);
	rs["mrope_interleaved"] = true;
	cfg["rope_scaling"]     = std::move(rs);
	write_text(dir / "config.json", json_stringify(cfg));

	/* Tokenizer: byte-level BPE with the nine added tokens. */
	JsonValue vocab = JsonValue::make_object();
	for (size_t i = 0; i < pieces.size(); i++)
		vocab[gpt2_spell(pieces[i])] = static_cast<int64_t>(i);
	JsonValue add_arr = JsonValue::make_array();
	int64_t   id      = static_cast<int64_t>(n_pieces);
	for (const char *s : added) {
		JsonValue a = JsonValue::make_object();
		a["id"]      = id++;
		a["content"] = s;
		const std::string_view sv(s);
		a["special"] = (sv == "<|im_start|>" || sv == "<|im_end|>" || sv == "<|vision_start|>" ||
				sv == "<|image_pad|>" || sv == "<|vision_end|>");
		add_arr.push_back(std::move(a));
	}
	JsonValue m = JsonValue::make_object();
	m["type"]   = "BPE";
	m["vocab"]  = std::move(vocab);
	m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"]        = std::move(m);
	tj["added_tokens"] = std::move(add_arr);
	tj["decoder"]      = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	std::vector<float> emb(static_cast<size_t>(V) * D, 0.0f), head(static_cast<size_t>(V) * D, 0.0f);
	for (size_t i = 0u; i + 1u < chain.size(); i++) {
		emb[static_cast<size_t>(chain[i]) * D + i]       = 4.0f;
		head[static_cast<size_t>(chain[i + 1u]) * D + i] = 2.0f;
	}
	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "lm_head.weight", {V, D}, head);
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0; l < 2u; l++) {
		const std::string pl = "model.layers." + std::to_string(l) + ".";
		auto zeros = [](size_t n) { return std::vector<float>(n, 0.0f); };
		add_bf16(ts, pl + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "post_attention_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.q_proj.weight", {NH * HD, D}, zeros(NH * HD * D));
		add_bf16(ts, pl + "self_attn.k_proj.weight", {NKV * HD, D}, zeros(NKV * HD * D));
		add_bf16(ts, pl + "self_attn.v_proj.weight", {NKV * HD, D}, zeros(NKV * HD * D));
		add_bf16(ts, pl + "self_attn.o_proj.weight", {D, NH * HD}, zeros(D * NH * HD));
		add_bf16(ts, pl + "mlp.gate_proj.weight", {FF, D}, zeros(FF * D));
		add_bf16(ts, pl + "mlp.up_proj.weight", {FF, D}, zeros(FF * D));
		add_bf16(ts, pl + "mlp.down_proj.weight", {D, FF}, zeros(D * FF));
	}
	write_sf(dir / "model.safetensors", ts);
	return true;
}

struct VlmFixture {
	fs::path    root;
	fs::path    model_dir;
	fs::path    text_dir; /* text-only scripted Qwen3 */
	std::string mmproj;
	VisionConfig vcfg; /* parsed from the mmproj */
	bool         ok = false;
};

VlmFixture make_vlm_fixture(const fs::path &root)
{
	VlmFixture f;
	f.root      = root;
	f.model_dir = root / "vlm";
	f.text_dir  = root / "text";
	f.mmproj    = (root / "mmproj.gguf").string();
	fs::create_directories(root);
	if (!create_vlm_text_dir(f.model_dir) || !write_mmproj(f.mmproj) ||
	    !scripted_synth::create_scripted_qwen3_dir(f.text_dir, {"o", "k"}, {}))
		return f;
	GgufFile    g;
	std::string err;
	if (g.open(f.mmproj, &err) != 0 || g.parse_vision_config(f.vcfg, &err) != 0 || !f.vcfg.valid()) {
		std::fprintf(stderr, "[FAIL] mmproj fixture: %s\n", err.c_str());
		g_fails++;
		return f;
	}
	f.ok = true;
	return f;
}

/* ------------------------------------------------------------------------------------------------ */
/* 1. .cpx v1/v2 and PrefixCache                                                                    */
/* ------------------------------------------------------------------------------------------------ */

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_vs_") + tag + "_XXXXXX";
		char       *d    = ::mkdtemp(tmpl.data());
		if (!d) {
			std::fprintf(stderr, "mkdtemp failed\n");
			std::abort();
		}
		path = d;
	}
	~TempDir()
	{
		std::error_code ec;
		fs::remove_all(path, ec);
	}
	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
};

StateSnapshot synth_snap(uint32_t seq_len, size_t bytes, uint8_t seed, int32_t mrope_delta)
{
	StateSnapshot s;
	s.seq_len = seq_len;
	s.payload.resize(bytes);
	for (size_t i = 0; i < bytes; ++i)
		s.payload[i] = static_cast<uint8_t>((i * 31u + seed) & 0xFFu);
	s.mrope_delta = mrope_delta;
	return s;
}

std::vector<int32_t> seq_tokens(size_t n, int32_t base)
{
	std::vector<int32_t> v(n);
	for (size_t i = 0; i < n; ++i)
		v[i] = base + static_cast<int32_t>(i);
	return v;
}

uint16_t read_u16(const std::string &bytes, size_t off)
{
	uint16_t v = 0;
	std::memcpy(&v, bytes.data() + off, sizeof(v));
	return v;
}

int32_t read_i32(const std::string &bytes, size_t off)
{
	int32_t v = 0;
	std::memcpy(&v, bytes.data() + off, sizeof(v));
	return v;
}

std::string slurp(const fs::path &p)
{
	std::ifstream f(p, std::ios::binary);
	return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

fs::path only_cpx(const fs::path &cache_dir, const PrefixDiskConfig &cfg, const std::string &filename)
{
	return cache_dir / hex_encode(cfg.namespace_hash.data(), cfg.namespace_hash.size()) / filename;
}

void test_cpx_v1_v2_round_trip()
{
	TempDir td("cpx");
	PrefixDiskConfig cfg;
	cfg.dir              = (td.path / "cache").string();
	cfg.namespace_hash   = sha256_prefix16("vision-ns", 9u);
	cfg.portable_pure_kv = true;
	cfg.max_disk_bytes   = 16ull * 1024ull * 1024ull;

	PrefixDiskStore store;
	std::vector<ColdIndexEntry> idx;
	std::string err;
	REQUIRE(store.open(cfg, idx, &err) == 0);

	struct Case {
		int32_t     pri, sec;
		bool        expect_v2;
		const char *name;
	};
	const Case cases[] = {
		{0, 0, false, "text-only"},
		{-17, 0, true, "negative primary"},
		{0, -5, true, "negative secondary"},
		{-1234, 321, true, "mixed sign"},
	};
	int base = 100;
	for (const Case &c : cases) {
		const auto tokens = seq_tokens(32u, base);
		base += 1000;
		const StateSnapshot pri = synth_snap(32u, 2048u, 7u, c.pri);
		const StateSnapshot sec = synth_snap(32u, 512u, 9u, c.sec);
		ColdIndexEntry meta{};
		bool           skipped = false;
		REQUIRE(store.put(tokens, pri, sec, meta, skipped) == 0);
		REQUIRE(!skipped);

		const std::string raw = slurp(only_cpx(td.path / "cache", cfg, meta.filename));
		REQUIRE(raw.size() > sizeof(CpxFileHeader) + sizeof(CpxFileHeaderV2Ext));
		const uint16_t version = read_u16(raw, 4u);
		CHECK_MSG(version == (c.expect_v2 ? kCpxVersionV2 : kCpxVersion), c.name);
		if (c.expect_v2) {
			CHECK_MSG(read_i32(raw, sizeof(CpxFileHeader)) == c.pri, c.name);
			CHECK_MSG(read_i32(raw, sizeof(CpxFileHeader) + 4u) == c.sec, c.name);
		}

		StateSnapshot got_pri, got_sec;
		bool          corrupt = false;
		CHECK_MSG(store.get(meta.filename, tokens, got_pri, got_sec, corrupt) == 0 && !corrupt, c.name);
		CHECK_MSG(got_pri.mrope_delta == c.pri && got_sec.mrope_delta == c.sec, c.name);
		CHECK_MSG(got_pri.payload == pri.payload && got_sec.payload == sec.payload, c.name);
	}

	/* A reopened store (fresh process) still reads every file and reports the same deltas. */
	PrefixDiskStore reopened;
	std::vector<ColdIndexEntry> idx2;
	REQUIRE(reopened.open(cfg, idx2, &err) == 0);
	CHECK(idx2.size() == 4u);
	size_t seen_negative = 0;
	for (const auto &e : idx2) {
		StateSnapshot p, s;
		bool          corrupt = false;
		CHECK(reopened.get(e.filename, e.tokens, p, s, corrupt) == 0 && !corrupt);
		if (p.mrope_delta < 0)
			seen_negative++;
	}
	CHECK(seen_negative == 2u);

	/* A truncated v2 extension is detected as corruption and purged. */
	{
		const auto tokens = seq_tokens(32u, 90000);
		ColdIndexEntry meta{};
		bool skipped = false;
		REQUIRE(store.put(tokens, synth_snap(32u, 1024u, 1u, -3), synth_snap(32u, 256u, 2u, 0), meta, skipped) == 0);
		const fs::path p = only_cpx(td.path / "cache", cfg, meta.filename);
		fs::resize_file(p, sizeof(CpxFileHeader) + 8u);
		StateSnapshot a, b;
		bool corrupt = false;
		CHECK(store.get(meta.filename, tokens, a, b, corrupt) != 0 && corrupt);
	}
}

void test_prefix_cache_negative_keys_and_mrope_delta_ssd()
{
	TempDir td("pcache");
	PrefixCacheConfig cfg;
	cfg.max_slots             = 4u;
	cfg.max_bytes             = 8ull * 1024ull * 1024ull;
	cfg.history_spacing       = 0u;
	cfg.min_cold_match_tokens = 1u;
	cfg.is_hybrid             = false;
	cfg.disk.dir              = (td.path / "cache").string();
	cfg.disk.namespace_hash   = sha256_prefix16("vision-pc", 9u);
	cfg.disk.portable_pure_kv = true;
	cfg.disk.max_disk_bytes   = 16ull * 1024ull * 1024ull;

	/* Prompt = 6 text rows, 4 image rows keyed by the image content hash (negative ids), 10 text rows. */
	auto key_for = [](int32_t image_key) {
		std::vector<int32_t> k;
		for (int32_t i = 0; i < 6; i++) k.push_back(100 + i);
		for (int32_t i = 0; i < 4; i++) k.push_back(-(image_key * 16 + i + 1));
		for (int32_t i = 0; i < 10; i++) k.push_back(200 + i);
		return k;
	};
	const auto key_a = key_for(1);
	const auto key_b = key_for(2); /* same prompt text and image size, different image */

	{
		std::string derr;
		PrefixCache pc(cfg, &derr);
		REQUIRE(pc.disk_enabled());
		CHECK(pc.insert(key_a, synth_snap(20u, 4096u, 3u, -7), StateSnapshot{}));

		uint32_t len = 0;
		auto hit = pc.find_best_match(key_b, false, len);
		/* B shares only the 6 leading text rows with A. */
		CHECK(len <= 6u);
		CHECK(len == 0u || (hit && hit->tokens == key_a));

		std::vector<int32_t> repeat = key_a;
		repeat.push_back(999); /* a lookup needs one uncached token past the cached boundary */
		len                = 0;
		hit                = pc.find_best_match(repeat, false, len);
		REQUIRE(hit != nullptr);
		CHECK(len == key_a.size());
		CHECK(hit->primary_snap.mrope_delta == -7);
		CHECK(pc.flush_to_disk(0u) >= 1u);
	}
	/* New process: the entry is promoted from SSD with its decode delta intact. */
	{
		std::string derr;
		PrefixCache pc(cfg, &derr);
		REQUIRE(pc.disk_enabled());
		std::vector<int32_t> repeat = key_a;
		repeat.push_back(999);
		uint32_t len = 0;
		auto     hit = pc.find_best_match(repeat, false, len);
		REQUIRE(hit != nullptr);
		CHECK(len == key_a.size());
		CHECK(hit->primary_snap.mrope_delta == -7);

		std::vector<int32_t> other = key_b;
		other.push_back(999);
		len     = 0;
		auto h2 = pc.find_best_match(other, false, len);
		CHECK(len <= 6u);
		(void)h2;
	}
}

/* ------------------------------------------------------------------------------------------------ */
/* 2. Tokenizer: multimodal rendering and placeholder expansion                                     */
/* ------------------------------------------------------------------------------------------------ */

void write_tokenizer_dir(const fs::path &dir, const std::vector<std::string> &added,
			 const std::string &chat_template = std::string())
{
	using namespace scripted_synth;
	fs::create_directories(dir);
	const std::vector<std::string> pieces = json_vocab_pieces();
	JsonValue vocab = JsonValue::make_object();
	for (size_t i = 0; i < pieces.size(); i++)
		vocab[gpt2_spell(pieces[i])] = static_cast<int64_t>(i);
	JsonValue add_arr = JsonValue::make_array();
	int64_t   id      = static_cast<int64_t>(pieces.size());
	for (const std::string &s : added) {
		JsonValue a = JsonValue::make_object();
		a["id"]      = id++;
		a["content"] = s;
		a["special"] = true;
		add_arr.push_back(std::move(a));
	}
	JsonValue m = JsonValue::make_object();
	m["type"]   = "BPE";
	m["vocab"]  = std::move(vocab);
	m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"]        = std::move(m);
	tj["added_tokens"] = std::move(add_arr);
	tj["decoder"]      = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));
	if (!chat_template.empty())
		write_text(dir / "chat_template.jinja", chat_template);
}

size_t count_id(const std::vector<int32_t> &v, int32_t id)
{
	return static_cast<size_t>(std::count(v.begin(), v.end(), id));
}

VisionGridGeometry make_geom(uint32_t merged_h, uint32_t merged_w)
{
	VisionGridGeometry g;
	g.grid_t          = 1u;
	g.merged_h        = merged_h;
	g.merged_w        = merged_w;
	g.grid_h          = merged_h * 2u;
	g.grid_w          = merged_w * 2u;
	g.n_visual_tokens = merged_h * merged_w;
	g.n_prompt_tokens = g.n_visual_tokens;
	return g;
}

void check_qwen_expansion(const Tokenizer &tok, const std::vector<int32_t> &ids, const std::string &what)
{
	const int32_t start = tok.find_special_token_id("<|vision_start|>");
	const int32_t pad   = tok.find_special_token_id("<|image_pad|>");
	const int32_t end   = tok.find_special_token_id("<|vision_end|>");
	REQUIRE(start >= 0 && pad >= 0 && end >= 0);
	CHECK_MSG(count_id(ids, pad) == 2u, what + ": two placeholders rendered");
	CHECK_MSG(count_id(ids, start) == 2u && count_id(ids, end) == 2u, what + ": framing tokens");

	VisionConfig vc;
	vc.arch = VisionArch::Qwen3Vl;
	const std::vector<VisionGridGeometry> geoms = {make_geom(2u, 2u), make_geom(3u, 3u)};
	std::vector<int32_t>                  out;
	std::vector<VisionImageSpan>          spans;
	std::string                           err;
	REQUIRE(tok.expand_multimodal_prompt(vc, geoms, ids, out, spans, &err) == 0);
	CHECK_MSG(out.size() == ids.size() - 2u + 4u + 9u, what + ": expanded length");
	REQUIRE(spans.size() == 2u);
	const uint32_t n[2] = {4u, 9u};
	for (size_t i = 0; i < 2u; i++) {
		CHECK(spans[i].image_index == i);
		CHECK(spans[i].n_tokens == n[i]);
		CHECK(spans[i].explicit_token_offsets.empty());
		CHECK(spans[i].grid_h * spans[i].grid_w == n[i]);
		REQUIRE(spans[i].token_offset >= 1u && spans[i].token_offset + n[i] < out.size());
		CHECK(out[spans[i].token_offset - 1u] == start);
		CHECK(out[spans[i].token_offset + n[i]] == end);
		for (uint32_t k = 0; k < n[i]; k++)
			CHECK(out[spans[i].token_offset + k] == pad);
	}
	CHECK(spans[1].token_offset > spans[0].token_offset + n[0]);
	CHECK(count_id(out, pad) == 13u);
}

void test_tokenizer_multimodal(const fs::path &root)
{
	/* --- Qwen3-VL: built-in template and an explicit Jinja2 template --- */
	const std::vector<std::string> qwen_added = {"<|im_start|>", "<|im_end|>",     "<think>",
						     "</think>",     "<|vision_start|>", "<|image_pad|>",
						     "<|vision_end|>"};
	ChatMessage user;
	user.role = "user";
	user.parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", 0u});
	user.parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, "hi", 0u});
	user.parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", 1u});

	{
		const fs::path dir = root / "tok_qwen_builtin";
		write_tokenizer_dir(dir, qwen_added);
		Tokenizer   tok;
		std::string err;
		REQUIRE(tok.load_from_hf_json(dir.string(), &err) == 0);
		CHECK(tok.find_special_token_id("<|image_pad|>") >= 0);
		CHECK(tok.find_special_token_id("<|no_such_token|>") == -1);
		std::vector<int32_t> ids;
		REQUIRE(tok.format_messages(ArchKind::Qwen3, {user}, true, true, ids, nullptr, nullptr, nullptr, &err) == 0);
		check_qwen_expansion(tok, ids, "built-in");

		/* Text-only turns are untouched by the multimodal path. */
		ChatMessage        plain{"user", "hi"};
		std::vector<int32_t> ids2;
		REQUIRE(tok.format_messages(ArchKind::Qwen3, {plain}, true, true, ids2, nullptr, nullptr, nullptr, &err) == 0);
		CHECK(count_id(ids2, tok.find_special_token_id("<|image_pad|>")) == 0u);
	}
	{
		const std::string tmpl =
			"{% for m in messages %}<|im_start|>{{ m.role }}\n"
			"{% for p in m.content %}{% if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
			"{% else %}{{ p.text }}{% endif %}{% endfor %}<|im_end|>\n{% endfor %}"
			"{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
		const fs::path dir = root / "tok_qwen_jinja";
		write_tokenizer_dir(dir, qwen_added, tmpl);
		Tokenizer   tok;
		std::string err;
		REQUIRE(tok.load_from_hf_json(dir.string(), &err) == 0);
		CHECK(!tok.chat_template().empty());
		std::vector<int32_t> ids;
		REQUIRE(tok.format_messages(ArchKind::Qwen3, {user}, true, true, ids, nullptr, nullptr, nullptr, &err) == 0);
		check_qwen_expansion(tok, ids, "jinja2");
		/* "hi" survives between the two images. */
		const std::string text = tok.decode(ids);
		CHECK(text.find("hi") != std::string::npos);
	}

	/* --- Pixtral: row breaks, [IMG_END], explicit offsets --- */
	{
		const fs::path dir = root / "tok_pixtral";
		write_tokenizer_dir(dir, {"[INST]", "[/INST]", "[IMG]", "[IMG_BREAK]", "[IMG_END]"});
		Tokenizer   tok;
		std::string err;
		REQUIRE(tok.load_from_hf_json(dir.string(), &err) == 0);
		const int32_t img = tok.find_special_token_id("[IMG]");
		const int32_t brk = tok.find_special_token_id("[IMG_BREAK]");
		const int32_t end = tok.find_special_token_id("[IMG_END]");
		REQUIRE(img >= 0 && brk >= 0 && end >= 0);
		const std::vector<int32_t> head = tok.encode("ab", false);
		const std::vector<int32_t> tail = tok.encode("c", false);
		std::vector<int32_t>       raw  = head;
		raw.push_back(img);
		raw.insert(raw.end(), tail.begin(), tail.end());

		VisionConfig vc;
		vc.arch = VisionArch::Pixtral;
		std::vector<int32_t>         out;
		std::vector<VisionImageSpan> spans;
		REQUIRE(tok.expand_multimodal_prompt(vc, {make_geom(2u, 3u)}, raw, out, spans, &err) == 0);
		REQUIRE(spans.size() == 1u);
		const size_t a = head.size();
		/* IMG IMG IMG BREAK IMG IMG IMG END */
		const std::vector<int32_t> block = {img, img, img, brk, img, img, img, end};
		REQUIRE(out.size() == head.size() + block.size() + tail.size());
		CHECK(std::equal(block.begin(), block.end(), out.begin() + static_cast<ptrdiff_t>(a)));
		CHECK(std::equal(tail.begin(), tail.end(), out.begin() + static_cast<ptrdiff_t>(a + block.size())));
		CHECK(spans[0].n_tokens == 6u);
		CHECK(spans[0].token_offset == a);
		const std::vector<uint32_t> want = {static_cast<uint32_t>(a),     static_cast<uint32_t>(a + 1u),
						    static_cast<uint32_t>(a + 2u), static_cast<uint32_t>(a + 4u),
						    static_cast<uint32_t>(a + 5u), static_cast<uint32_t>(a + 6u)};
		CHECK(spans[0].explicit_token_offsets == want);
		for (uint32_t off : spans[0].explicit_token_offsets)
			CHECK(out[off] == img);
	}

	/* --- SigLIP / Gemma 3: <start_of_image> <image_soft_token> x N <end_of_image> --- */
	{
		const fs::path dir = root / "tok_gemma";
		write_tokenizer_dir(dir, {"<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<image_soft_token>",
					  "<end_of_image>"});
		Tokenizer   tok;
		std::string err;
		REQUIRE(tok.load_from_hf_json(dir.string(), &err) == 0);
		const int32_t soft  = tok.find_special_token_id("<image_soft_token>");
		const int32_t start = tok.find_special_token_id("<start_of_image>");
		const int32_t end   = tok.find_special_token_id("<end_of_image>");
		REQUIRE(soft >= 0 && start >= 0 && end >= 0);
		VisionConfig vc;
		vc.arch = VisionArch::SigLip;
		const std::vector<int32_t> raw = {start, soft, end};
		std::vector<int32_t>         out;
		std::vector<VisionImageSpan> spans;
		VisionGridGeometry           g = make_geom(2u, 2u);
		REQUIRE(tok.expand_multimodal_prompt(vc, {g}, raw, out, spans, &err) == 0);
		CHECK(out == (std::vector<int32_t>{start, soft, soft, soft, soft, end}));
		REQUIRE(spans.size() == 1u);
		CHECK(spans[0].token_offset == 1u && spans[0].n_tokens == 4u && spans[0].explicit_token_offsets.empty());

		/* A configured placeholder id overrides vocabulary lookup. */
		vc.image_token_id = soft;
		out.clear();
		spans.clear();
		CHECK(tok.expand_multimodal_prompt(vc, {g}, raw, out, spans, &err) == 0 && out.size() == 6u);

		/* The number of placeholders must equal the number of images. */
		out.clear();
		spans.clear();
		err.clear();
		CHECK(tok.expand_multimodal_prompt(vc, {g, g}, raw, out, spans, &err) == -EINVAL);
		CHECK(err.find("placeholders") != std::string::npos);
		CHECK(tok.expand_multimodal_prompt(vc, {}, raw, out, spans, &err) == -EINVAL);

		/* A vocabulary without the family's placeholder cannot expand. */
		VisionConfig other;
		other.arch = VisionArch::Pixtral;
		CHECK(tok.expand_multimodal_prompt(other, {g}, raw, out, spans, &err) == -EINVAL);
	}

	/* --- Official Gemma 3 Jinja template: a bare <start_of_image> per image, no soft tokens, no end token --- */
	{
		const std::string tmpl =
			"{% for message in messages %}<start_of_turn>{{ message['role'] }}\n"
			"{% for item in message['content'] %}{% if item['type'] == 'image' %}<start_of_image>"
			"{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}{% endfor %}"
			"<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}";
		const fs::path dir = root / "tok_gemma_jinja";
		write_tokenizer_dir(dir, {"<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<image_soft_token>",
					  "<end_of_image>"}, tmpl);
		Tokenizer   tok;
		std::string err;
		REQUIRE(tok.load_from_hf_json(dir.string(), &err) == 0);
		const int32_t soft  = tok.find_special_token_id("<image_soft_token>");
		const int32_t start = tok.find_special_token_id("<start_of_image>");
		const int32_t end   = tok.find_special_token_id("<end_of_image>");
		REQUIRE(soft >= 0 && start >= 0 && end >= 0);
		ChatMessage gu;
		gu.role = "user";
		gu.parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", 0u});
		gu.parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, "hi", 0u});
		gu.parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", 1u});
		std::vector<int32_t> raw;
		REQUIRE(tok.format_messages(ArchKind::Qwen3, {gu}, true, true, raw, nullptr, nullptr, nullptr, &err) == 0);
		CHECK(count_id(raw, start) == 2u);
		CHECK(count_id(raw, soft) == 0u);
		CHECK(count_id(raw, end) == 0u);

		VisionConfig vc;
		vc.arch = VisionArch::SigLip;
		const std::vector<VisionGridGeometry> geoms = {make_geom(2u, 2u), make_geom(1u, 3u)};
		std::vector<int32_t>         out;
		std::vector<VisionImageSpan> spans;
		REQUIRE(tok.expand_multimodal_prompt(vc, geoms, raw, out, spans, &err) == 0);
		REQUIRE(spans.size() == 2u);
		CHECK(count_id(out, start) == 2u);
		CHECK(count_id(out, end) == 2u);
		CHECK(count_id(out, soft) == 4u + 3u);
		for (size_t k = 0u; k < spans.size(); k++) {
			const VisionImageSpan &sp = spans[k];
			CHECK(sp.image_index == k && sp.explicit_token_offsets.empty());
			CHECK(sp.n_tokens == geoms[k].n_visual_tokens);
			REQUIRE(sp.token_offset >= 1u && sp.token_offset + sp.n_tokens < out.size());
			CHECK(out[sp.token_offset - 1u] == start);
			for (uint32_t j = 0u; j < sp.n_tokens; j++)
				CHECK(out[sp.token_offset + j] == soft);
			CHECK(out[sp.token_offset + sp.n_tokens] == end);
		}
		/* "hi" still sits between the two images. */
		CHECK(tok.decode(out).find("hi") != std::string::npos);
		CHECK(spans[0].token_offset + spans[0].n_tokens < spans[1].token_offset);

		/* The count of images must still match the bare markers. */
		out.clear();
		spans.clear();
		CHECK(tok.expand_multimodal_prompt(vc, {geoms[0]}, raw, out, spans, &err) == -EINVAL);
	}
}

/* ------------------------------------------------------------------------------------------------ */
/* 3. DualGpuEngine multimodal                                                                      */
/* ------------------------------------------------------------------------------------------------ */

EngineOptions vlm_engine_options(const VlmFixture &fx)
{
	EngineOptions eo;
	eo.model_path        = fx.model_dir.string();
	eo.mmproj_path       = fx.mmproj;
	eo.mode              = ExecMode::SingleCpu;
	eo.context_len       = 2048u;
	eo.max_tokens        = 8u;
	eo.temperature       = 0.0f;
	eo.max_batch_size    = 1u;
	eo.prefill_chunk     = 256u;
	eo.prefix_cache_slots = 4u;
	eo.prefix_cache_mb    = 64u;
	return eo;
}

struct ImageRequest {
	GenerateRequest req;
	uint32_t        first_visual = 0u;
	uint32_t        visual_end   = 0u;
};

bool build_image_request(DualGpuEngine &engine, const std::string &text,
			 const std::vector<DecodedImage> &images, ImageRequest &out)
{
	const Tokenizer &tok = engine.tokenizer();
	ChatMessage      user;
	user.role = "user";
	user.content = text;
	for (size_t i = 0; i < images.size(); i++)
		user.parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", i});
	user.parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, text, 0u});
	std::vector<int32_t> raw;
	std::string          err;
	if (tok.format_messages(engine.config().arch, {user}, true, true, raw, nullptr, nullptr, nullptr, &err) != 0)
		return false;
	std::vector<VisionGridGeometry> geoms(images.size());
	for (size_t i = 0; i < images.size(); i++)
		if (vision_compute_grid(engine.vision_config(), images[i].width, images[i].height,
					VisionDetailLevel::Auto, geoms[i], &err) != 0)
			return false;
	out.req = GenerateRequest{};
	if (tok.expand_multimodal_prompt(engine.vision_config(), geoms, raw, out.req.prompt_ids,
					 out.req.image_spans, &err) != 0)
		return false;
	out.req.images        = images;
	out.req.image_details.assign(images.size(), VisionDetailLevel::Auto);
	out.req.max_tokens    = 4u;
	out.first_visual      = out.req.image_spans.front().token_offset;
	out.visual_end        = out.req.image_spans.back().token_offset + out.req.image_spans.back().n_tokens;
	return true;
}

void test_engine_multimodal(const VlmFixture &fx)
{
	DualGpuEngine engine;
	std::string   err;
	REQUIRE(engine.init(vlm_engine_options(fx), &err) == 0);
	REQUIRE(engine.has_vision());
	CHECK(engine.vision_config().arch == VisionArch::Qwen3Vl);
	CHECK(!engine.vision_device_name().empty());
	CHECK(engine.vision_memory_bytes() > 0u);
	CHECK(engine.config().has_mrope());

	const DecodedImage img_a = make_image(16u, 16u, 1u);
	const DecodedImage img_b = make_image(16u, 16u, 2u); /* same size, different pixels */
	ImageRequest ra, rb;
	REQUIRE(build_image_request(engine, "describe", {img_a}, ra));
	REQUIRE(build_image_request(engine, "describe", {img_b}, rb));
	CHECK(ra.req.prompt_ids == rb.req.prompt_ids);
	REQUIRE(ra.req.image_spans.size() == 1u);
	CHECK(ra.req.image_spans[0].n_tokens == 4u);
	CHECK(ra.visual_end + 2u < ra.req.prompt_ids.size());

	auto run = [&](const GenerateRequest &req, RunStats &st) {
		std::string e;
		std::string text;
		const int   rc = engine.generate(req, st, [&](int32_t, const std::string &p) { text += p; }, &e);
		CHECK_MSG(rc == 0, e);
		return text;
	};

	/* 1. End-to-end generation (the scripted model answers "ok" whatever the pixels are). */
	RunStats s1;
	const std::string t1 = run(ra.req, s1);
	CHECK(s1.generated_tokens > 0u);
	CHECK(s1.prompt_tokens == ra.req.prompt_ids.size());
	CHECK(t1.find("ok") != std::string::npos);
	CHECK(!s1.prefix_cache_hit);
	CHECK(engine.vision_embed_cache_stats().misses >= 1u);

	/* 2. Same image again: whole-prompt PrefixCache hit past the image span. */
	RunStats s2;
	run(ra.req, s2);
	CHECK(s2.prefix_cache_hit);
	CHECK(s2.cached_prompt_tokens >= ra.visual_end);
	CHECK(engine.vision_embed_cache_stats().hits >= 1u);

	/* 3. Same prompt and image size, different pixels: never reuse the first image's K/V rows. */
	RunStats s3;
	run(rb.req, s3);
	CHECK(s3.cached_prompt_tokens <= ra.first_visual);
	CHECK(s3.prefill_tokens_computed >= ra.req.prompt_ids.size() - ra.first_visual);

	/* 4. Repeat of the second image: hit again, past its span. */
	RunStats s4;
	run(rb.req, s4);
	CHECK(s4.prefix_cache_hit);
	CHECK(s4.cached_prompt_tokens >= rb.visual_end);

	/* 5. After the PrefixCache is cleared the encoder output still comes from VisionEmbedCache. */
	engine.clear_prefix_cache();
	const VisionEmbedCacheStats before = engine.vision_embed_cache_stats();
	RunStats s5;
	run(ra.req, s5);
	const VisionEmbedCacheStats after = engine.vision_embed_cache_stats();
	CHECK(!s5.prefix_cache_hit);
	CHECK(s5.cached_prompt_tokens == 0u);
	CHECK(after.hits > before.hits);
	CHECK(after.misses == before.misses);

	/* 6. A text-only request on the same engine still works and shares nothing with image rows. */
	GenerateRequest text_req;
	text_req.prompt_ids = engine.tokenizer().encode("hello", false);
	text_req.max_tokens = 2u;
	RunStats s6;
	CHECK(engine.generate(text_req, s6, nullptr, &err) == 0);

	/* 7. Images without spans, or spans past the prompt, are rejected before any compute. */
	{
		GenerateRequest bad = ra.req;
		bad.image_spans.clear();
		RunStats st;
		CHECK(engine.generate(bad, st, nullptr, &err) == -EINVAL);
		bad                         = ra.req;
		bad.image_spans[0].token_offset = static_cast<uint32_t>(bad.prompt_ids.size());
		CHECK(engine.generate(bad, st, nullptr, &err) == -EINVAL);
	}
	engine.shutdown();
}

/* Different mmproj files under one text model and one image must never share image prefix-cache rows. */
void test_prefix_keys_bind_mmproj(const VlmFixture &fx, const fs::path &root)
{
	const std::string mmproj_b = (root / "mmproj_b.gguf").string();
	REQUIRE(write_mmproj(mmproj_b, 100u));
	const fs::path ssd = root / "ssd_keys";
	fs::create_directories(ssd);
	const DecodedImage img = make_image(16u, 16u, 7u);

	auto run = [&](const std::string &mmproj, RunStats &st, uint32_t &first_visual) {
		EngineOptions eo         = vlm_engine_options(fx);
		eo.mmproj_path           = mmproj;
		eo.prefix_cache_disk_mb  = 64u;
		eo.prefix_cache_dir      = ssd.string();
		DualGpuEngine engine;
		std::string   err;
		bool          ok = engine.init(eo, &err) == 0;
		CHECK_MSG(ok, err);
		if (!ok)
			return;
		ImageRequest ir;
		ok = build_image_request(engine, "describe", {img}, ir);
		CHECK(ok);
		if (ok) {
			first_visual = ir.first_visual;
			CHECK(engine.generate(ir.req, st, nullptr, &err) == 0);
		}
		engine.shutdown();
	};
	RunStats a1, a2, b1;
	uint32_t fv = 0u;
	run(fx.mmproj, a1, fv);
	run(fx.mmproj, a2, fv);
	/* Control: the same mmproj reuses the persisted rows past the image... */
	CHECK(a2.cached_prompt_tokens > fv);
	/* ...a different mmproj, same text model and image, starts at most at the image. */
	run(mmproj_b, b1, fv);
	CHECK(b1.cached_prompt_tokens <= fv);
}

void test_engine_no_vision(const VlmFixture &fx)
{
	EngineOptions eo = vlm_engine_options(fx);
	eo.vision_gpu    = VisionGpuChoice::Disabled;
	DualGpuEngine engine;
	std::string   err;
	REQUIRE(engine.init(eo, &err) == 0);
	CHECK(!engine.has_vision());
	CHECK(engine.vision_device_name().empty());
	CHECK(engine.vision_memory_bytes() == 0u);

	GenerateRequest req;
	req.prompt_ids = engine.tokenizer().encode("hello", false);
	req.images.push_back(make_image(16u, 16u, 3u));
	VisionImageSpan sp;
	sp.token_offset = 0u;
	sp.n_tokens     = 1u;
	sp.grid_h = sp.grid_w = 1u;
	req.image_spans.push_back(sp);
	req.max_tokens = 2u;
	RunStats st;
	CHECK(engine.generate(req, st, nullptr, &err) == -ENOTSUP);

	/* Text still generates with the encoder disabled. */
	GenerateRequest text_req;
	text_req.prompt_ids = req.prompt_ids;
	text_req.max_tokens = 2u;
	CHECK(engine.generate(text_req, st, nullptr, &err) == 0);
	engine.shutdown();
}

/* ------------------------------------------------------------------------------------------------ */
/* 4. HTTP servers                                                                                  */
/* ------------------------------------------------------------------------------------------------ */

std::string http_request(uint16_t port, const std::string &raw_req)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	struct sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port   = htons(port);
	inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return "";
	}
	size_t sent = 0;
	while (sent < raw_req.size()) {
		const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
		if (n <= 0)
			break;
		sent += static_cast<size_t>(n);
	}
	std::string resp;
	char        buf[8192];
	for (;;) {
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

std::string http_body(const std::string &resp)
{
	const size_t p = resp.find("\r\n\r\n");
	return p == std::string::npos ? "" : resp.substr(p + 4u);
}

std::string post(uint16_t port, const std::string &path, const std::string &body, const std::string &extra = "")
{
	return http_request(port, "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n" +
					  extra + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}

std::string get(uint16_t port, const std::string &path)
{
	return http_request(port, "GET " + path + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
}

const char *const kAnthropicHeaders = "anthropic-version: 2023-06-01\r\nx-api-key: test-key\r\n";

bool is_status(const std::string &resp, int code)
{
	return resp.rfind("HTTP/1.1 " + std::to_string(code), 0u) == 0u;
}

JsonValue parse_body(const std::string &resp)
{
	JsonValue j;
	if (json_parse(http_body(resp), j) != 0)
		return JsonValue(nullptr);
	return j;
}

const JsonValue *find_deep(const JsonValue &v, const std::string &key)
{
	if (v.is_object()) {
		if (const JsonValue *f = v.find(key))
			return f;
		for (const auto &kv : v.as_object())
			if (const JsonValue *r = find_deep(kv.second, key))
				return r;
	} else if (v.is_array()) {
		for (const auto &e : v.as_array())
			if (const JsonValue *r = find_deep(e, key))
				return r;
	}
	return nullptr;
}

int64_t int_at(const JsonValue &v, const std::string &key, int64_t def = -1)
{
	const JsonValue *f = find_deep(v, key);
	return f && f->is_number() ? f->as_int(def) : def;
}

ServerOptions vlm_server_options(const VlmFixture &fx, const fs::path &dir, const char *alias)
{
	ServerOptions s;
	s.host                  = "127.0.0.1";
	s.port                  = 0u;
	s.model_alias           = alias;
	s.engine.model_path     = dir.string();
	s.engine.mode           = ExecMode::SingleCpu;
	s.engine.context_len    = 2048u;
	s.engine.max_tokens     = 8u;
	s.engine.max_batch_size = 2u;
	s.engine.prefill_chunk  = 256u;
	s.engine.temperature    = 0.0f;
	if (&dir == &fx.model_dir)
		s.engine.mmproj_path = fx.mmproj;
	return s;
}

/* Tokens one decoded image adds to a prompt: placeholders plus the two framing tokens. */
uint32_t visual_prompt_tokens(const VisionConfig &vc, const std::vector<DecodedImage> &imgs)
{
	uint32_t total = 0u;
	for (const DecodedImage &img : imgs) {
		VisionGridGeometry g;
		std::string        err;
		if (vision_compute_grid(vc, img.width, img.height, VisionDetailLevel::Auto, g, &err) != 0)
			return 0u;
		total += g.n_visual_tokens + 2u;
	}
	return total;
}

std::vector<DecodedImage> decode_media(const uint8_t *data, size_t len, const char *mime)
{
	std::vector<DecodedImage> out;
	MediaLoadOptions          opt;
	std::string               err;
	if (vision_decode_bytes(data, len, mime, opt, out, &err) != 0) {
		std::fprintf(stderr, "[FAIL] decode_media: %s\n", err.c_str());
		g_fails++;
		out.clear();
	}
	return out;
}

int64_t usage_prompt_tokens(const JsonValue &j)
{
	const JsonValue *u = j.find("usage");
	if (!u)
		return -1;
	int64_t total = 0;
	bool    any   = false;
	for (const char *k : {"prompt_tokens", "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"}) {
		if (const JsonValue *f = u->find(k); f && f->is_number()) {
			total += f->as_int();
			any = true;
		}
	}
	return any ? total : -1;
}

std::string chat_body(const std::string &parts_json, uint32_t max_tokens = 4u)
{
	return R"({"model":"vlm","temperature":0,"max_tokens":)" + std::to_string(max_tokens) +
	       R"(,"messages":[{"role":"user","content":)" + parts_json + "}]}";
}

std::string image_part(const std::string &uri, const std::string &detail = "")
{
	std::string p = R"({"type":"image_url","image_url":{"url":")" + uri + "\"";
	if (!detail.empty())
		p += R"(,"detail":")" + detail + "\"";
	return p + "}}";
}

void test_http_vision(const VlmFixture &fx)
{
	CinderServer srv;
	std::string  err;
	REQUIRE(srv.start(vlm_server_options(fx, fx.model_dir, "vlm"), &err) == 0);
	REQUIRE(srv.wait_ready(30000u, &err) == 0);
	const uint16_t port = srv.bound_port();

	const std::vector<uint8_t> png16 = make_png(16u, 16u, 10u, 20u, 30u);
	const std::vector<uint8_t> png32 = make_png(32u, 32u, 90u, 60u, 30u);
	const std::string          pdf   = make_two_page_pdf();
	const std::string          png16_uri = png_uri(png16);
	const std::string          pdf_uri   = "data:application/pdf;base64," + b64(pdf);
	const auto                 dec16 = decode_media(png16.data(), png16.size(), "image/png");
	const auto                 dec32 = decode_media(png32.data(), png32.size(), "image/png");
	const auto                 decpdf = decode_media(reinterpret_cast<const uint8_t *>(pdf.data()), pdf.size(),
							 "application/pdf");
	REQUIRE(dec16.size() == 1u && dec32.size() == 1u && decpdf.size() == 2u);
	const uint32_t add16  = visual_prompt_tokens(fx.vcfg, dec16);
	const uint32_t add32  = visual_prompt_tokens(fx.vcfg, dec32);
	const uint32_t addpdf = visual_prompt_tokens(fx.vcfg, decpdf);
	REQUIRE(add16 == 6u && add32 == 18u && addpdf > 0u);

	/* /v1/models and /v1/status advertise the encoder. */
	for (const char *path : {"/v1/models", "/v1/status"}) {
		const std::string r = get(port, path);
		CHECK_MSG(is_status(r, 200), path);
		const JsonValue j = parse_body(r);
		const JsonValue *vis = find_deep(j, "vision");
		CHECK_MSG(vis && vis->is_bool() && vis->as_bool(), std::string(path) + ": vision flag: " + http_body(r));
		const JsonValue *arch = find_deep(j, "vision_arch");
		CHECK_MSG(arch && arch->is_string() && !arch->as_string().empty(), std::string(path) + ": vision_arch");
		const JsonValue *dev = find_deep(j, "vision_device");
		CHECK_MSG(dev && dev->is_string() && !dev->as_string().empty(), std::string(path) + ": vision_device");
		const JsonValue *mb = find_deep(j, "vision_memory_mb");
		CHECK_MSG(mb && mb->is_number(), std::string(path) + ": vision_memory_mb");
	}

	/* Text-only baseline. */
	const std::string text_part = R"({"type":"text","text":"describe"})";
	const std::string base = post(port, "/v1/chat/completions", chat_body("[" + text_part + "]"));
	REQUIRE(is_status(base, 200));
	const int64_t base_tokens = usage_prompt_tokens(parse_body(base));
	REQUIRE(base_tokens > 0);

	/* OpenAI chat: PNG data URI at both detail levels. */
	for (const char *detail : {"low", "high", ""}) {
		const std::string r = post(port, "/v1/chat/completions",
					   chat_body("[" + image_part(png16_uri, detail) + "," + text_part + "]"));
		CHECK_MSG(is_status(r, 200), std::string("chat detail=") + detail + ": " + http_body(r));
		const JsonValue j = parse_body(r);
		const JsonValue *ch = j.find("choices");
		CHECK(ch && ch->is_array() && !ch->as_array().empty());
		CHECK_MSG(usage_prompt_tokens(j) == base_tokens + add16, std::string("chat detail=") + detail);
	}
	/* A larger image costs more tokens: the count tracks image geometry. */
	{
		const std::string r = post(port, "/v1/chat/completions",
					   chat_body("[" + image_part(png_uri(png32)) + "," + text_part + "]"));
		CHECK(is_status(r, 200));
		CHECK(usage_prompt_tokens(parse_body(r)) == base_tokens + add32);
	}
	/* Bare string image_url form and two images in one turn. */
	{
		const std::string bare = R"({"type":"image_url","image_url":")" + png16_uri + "\"}";
		const std::string r = post(port, "/v1/chat/completions",
					   chat_body("[" + bare + "," + image_part(png_uri(png32)) + "," + text_part + "]"));
		CHECK_MSG(is_status(r, 200), http_body(r));
		CHECK(usage_prompt_tokens(parse_body(r)) == base_tokens + add16 + add32);
	}
	/* A 2-page PDF file part is rasterized to two images. */
	{
		const std::string file = R"({"type":"file","file":{"filename":"doc.pdf","file_data":")" + pdf_uri + "\"}}";
		const std::string r = post(port, "/v1/chat/completions", chat_body("[" + file + "," + text_part + "]"));
		CHECK_MSG(is_status(r, 200), http_body(r));
		CHECK_MSG(usage_prompt_tokens(parse_body(r)) == base_tokens + addpdf, http_body(r));
	}

	/* OpenAI Responses: input_image and input_file. */
	{
		const std::string body =
			R"({"model":"vlm","max_output_tokens":4,"temperature":0,"input":[{"role":"user","content":[)"
			R"({"type":"input_image","image_url":")" + png16_uri + R"("},)"
			R"({"type":"input_text","text":"describe"}]}]})";
		const std::string r = post(port, "/v1/responses", body);
		CHECK_MSG(is_status(r, 200), http_body(r));
		const JsonValue j = parse_body(r);
		CHECK(j.find("output") != nullptr);
		CHECK(usage_prompt_tokens(j) >= base_tokens + add16 - 4);
		const std::string fbody =
			R"({"model":"vlm","max_output_tokens":4,"temperature":0,"input":[{"role":"user","content":[)"
			R"({"type":"input_file","filename":"doc.pdf","file_data":")" + pdf_uri + R"("},)"
			R"({"type":"input_text","text":"describe"}]}]})";
		const std::string rf = post(port, "/v1/responses", fbody);
		CHECK_MSG(is_status(rf, 200), http_body(rf));
	}

	/* Anthropic Messages: base64 image + PDF document, and exact count_tokens without running the encoder. */
	{
		const std::string img_block = R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":")" +
					      b64(png16) + R"("}})";
		const std::string doc_block = R"({"type":"document","source":{"type":"base64","media_type":"application/pdf","data":")" +
					      b64(pdf) + R"("}})";
		const std::string txt_block = R"({"type":"text","text":"describe"})";
		auto body = [&](const std::string &content) {
			return R"({"model":"vlm","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":[)" +
			       content + "]}]}";
		};
		auto count = [&](const std::string &content) -> int64_t {
			const std::string r = post(port, "/v1/messages/count_tokens", body(content), kAnthropicHeaders);
			if (!is_status(r, 200)) {
				std::fprintf(stderr, "count_tokens: %s\n", http_body(r).c_str());
				return -1;
			}
			return int_at(parse_body(r), "input_tokens");
		};
		const int64_t c_text = count(txt_block);
		const int64_t c_img  = count(img_block + "," + txt_block);
		const int64_t c_pdf  = count(doc_block + "," + txt_block);
		CHECK_MSG(c_text > 0, "text count");
		CHECK_MSG(c_img == c_text + add16, "image count " + std::to_string(c_img) + " vs " + std::to_string(c_text + add16));
		CHECK_MSG(c_pdf == c_text + addpdf, "pdf count " + std::to_string(c_pdf));

		const std::string r = post(port, "/v1/messages", body(img_block + "," + txt_block), kAnthropicHeaders);
		CHECK_MSG(is_status(r, 200), http_body(r));
		CHECK_MSG(usage_prompt_tokens(parse_body(r)) == c_img, "messages usage matches count_tokens");
		const std::string rp = post(port, "/v1/messages", body(doc_block + "," + txt_block), kAnthropicHeaders);
		CHECK_MSG(is_status(rp, 200), http_body(rp));
		CHECK_MSG(usage_prompt_tokens(parse_body(rp)) == c_pdf, "pdf usage matches count_tokens");

		/* count_tokens of an undecodable image is a 400, not a guess. */
		const std::string bad_block = R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}})";
		const std::string rb = post(port, "/v1/messages/count_tokens", body(bad_block + "," + txt_block), kAnthropicHeaders);
		CHECK(is_status(rb, 400));
	}

	/* Ollama chat and generate with images: [<base64>]. */
	{
		const std::string chat = R"({"model":"vlm","stream":false,"options":{"num_predict":4,"temperature":0},)"
					 R"("messages":[{"role":"user","content":"describe","images":[")" + b64(png16) + R"("]}]})";
		const std::string r = post(port, "/api/chat", chat);
		CHECK_MSG(is_status(r, 200), http_body(r));
		const JsonValue j = parse_body(r);
		CHECK(j.find("message") != nullptr);
		CHECK(int_at(j, "prompt_eval_count") >= add16);

		const std::string gen = R"({"model":"vlm","stream":false,"prompt":"describe","options":{"num_predict":4,"temperature":0},)"
					R"("images":[")" + b64(png16) + R"("]})";
		const std::string rg = post(port, "/api/generate", gen);
		CHECK_MSG(is_status(rg, 200), http_body(rg));
		CHECK(int_at(parse_body(rg), "prompt_eval_count") >= add16);

		const std::string bad = R"({"model":"vlm","stream":false,"messages":[{"role":"user","content":"x","images":["not base64 !!"]}]})";
		CHECK(is_status(post(port, "/api/chat", bad), 400));
	}

	/* Error cases. */
	{
		/* Remote URLs are off unless --allow-image-urls. */
		for (const char *url : {"https://example.com/cat.png", "http://example.com/cat.png"}) {
			const std::string r = post(port, "/v1/chat/completions",
						   chat_body("[" + image_part(url) + "," + text_part + "]"));
			CHECK_MSG(is_status(r, 400), std::string(url) + ": " + r.substr(0, 120));
		}
		/* Local files are never read by the server. */
		const std::string local = post(port, "/v1/chat/completions",
					       chat_body("[" + image_part("file:///etc/hosts") + "," + text_part + "]"));
		CHECK(is_status(local, 400));
		const std::string local2 = post(port, "/v1/chat/completions",
						chat_body("[" + image_part("/etc/hosts") + "," + text_part + "]"));
		CHECK(is_status(local2, 400));
		/* Corrupt image bytes. */
		const std::string corrupt = post(port, "/v1/chat/completions",
						 chat_body("[" + image_part("data:image/png;base64,AAAAAAAA") + "," + text_part + "]"));
		CHECK(is_status(corrupt, 400));
		/* More than 32 images in one request. */
		const std::string tiny = png_uri(make_png(8u, 8u, 1u, 2u, 3u));
		std::string       many = "[";
		for (int i = 0; i < 33; i++)
			many += image_part(tiny) + ",";
		many += text_part + "]";
		const std::string r33 = post(port, "/v1/chat/completions", chat_body(many));
		CHECK_MSG(is_status(r33, 400), r33.substr(0, 200));
		/* Exactly 32 images is accepted. */
		std::string ok32 = "[";
		for (int i = 0; i < 32; i++)
			ok32 += image_part(tiny) + ",";
		ok32 += text_part + "]";
		CHECK(is_status(post(port, "/v1/chat/completions", chat_body(ok32, 2u)), 200));
	}
	/* One request may decode at most 64 MP in total: 4 x (4096 x 4096) = 64 MP + the first pixel past it. */
	{
		const std::string big = png_uri(make_zero_gray_png(4096u, 4096u));
		const std::string small = png_uri(make_png(8u, 8u, 1u, 2u, 3u));
		std::string       parts = "[";
		for (int i = 0; i < 4; i++)
			parts += image_part(big) + ",";
		parts += image_part(small) + "," + text_part + "]";
		const std::string r = post(port, "/v1/chat/completions", chat_body(parts));
		CHECK_MSG(is_status(r, 400), r.substr(0, 200));
		CHECK_MSG(http_body(r).find("pixel") != std::string::npos, http_body(r));
	}

	/* Anthropic: an image block in an assistant turn is rejected for its position, not as a missing vision model. */
	{
		const std::string img_block = R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":")" +
					      b64(png16) + R"("}})";
		const std::string abody =
			R"({"model":"vlm","max_tokens":4,"messages":[{"role":"user","content":"hi"},)"
			R"({"role":"assistant","content":[)" + img_block + R"(]},{"role":"user","content":"again"}]})";
		const std::string r = post(port, "/v1/messages", abody, kAnthropicHeaders);
		CHECK_MSG(is_status(r, 400), r.substr(0, 200));
		const std::string msg = http_body(r);
		CHECK_MSG(msg.find("assistant") != std::string::npos && msg.find("vision-capable") == std::string::npos, msg);
	}
	srv.stop();
}

void test_http_text_only_and_no_vision(const VlmFixture &fx)
{
	const std::vector<uint8_t> png = make_png(16u, 16u, 5u, 6u, 7u);
	const std::string text_part = R"({"type":"text","text":"describe"})";
	const std::string body = chat_body("[" + image_part(png_uri(png)) + "," + text_part + "]");
	/* Both servers must refuse images with 400 and still answer text. */
	struct Variant {
		const char *name;
		fs::path    dir;
		bool        disable_vision;
		bool        advertises_vision;
	};
	const Variant variants[] = {
		{"text-only", fx.text_dir, false, false},
		{"--no-vision", fx.model_dir, true, false},
	};
	for (const Variant &v : variants) {
		ServerOptions so = vlm_server_options(fx, v.dir, "txt");
		if (v.disable_vision) {
			so.engine.mmproj_path = fx.mmproj;
			so.engine.vision_gpu  = VisionGpuChoice::Disabled;
		}
		CinderServer srv;
		std::string  err;
		REQUIRE(srv.start(so, &err) == 0);
		REQUIRE(srv.wait_ready(30000u, &err) == 0);
		const uint16_t port = srv.bound_port();

		const std::string r = post(port, "/v1/chat/completions", body);
		CHECK_MSG(is_status(r, 400), std::string(v.name) + ": " + r.substr(0, 200));
		const std::string ra = post(port, "/v1/messages",
					    R"({"model":"txt","max_tokens":4,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":")" +
						    b64(png) + R"("}},{"type":"text","text":"hi"}]}]})",
					    kAnthropicHeaders);
		CHECK_MSG(is_status(ra, 400), std::string(v.name) + " anthropic");
		const std::string ro = post(port, "/api/chat",
					    R"({"model":"txt","stream":false,"messages":[{"role":"user","content":"hi","images":[")" +
						    b64(png) + R"("]}]})");
		CHECK_MSG(is_status(ro, 400), std::string(v.name) + " ollama");

		const std::string rt = post(port, "/v1/chat/completions", chat_body("[" + text_part + "]", 2u));
		CHECK_MSG(is_status(rt, 200), std::string(v.name) + " text still served");

		const JsonValue st = parse_body(get(port, "/v1/status"));
		const JsonValue *vis = find_deep(st, "vision");
		CHECK_MSG(vis == nullptr || (vis->is_bool() && !vis->as_bool()), std::string(v.name) + ": vision not advertised");
		srv.stop();
	}
}

/* ------------------------------------------------------------------------------------------------ */
/* 5. CLI, model_fit, router.toml, cinder chat                                                      */
/* ------------------------------------------------------------------------------------------------ */

int parse_flags(std::vector<std::string> args, EngineOptions &opts, cli::EngineCliState &state)
{
	std::vector<char *> argv;
	argv.push_back(const_cast<char *>("prog"));
	for (auto &a : args)
		argv.push_back(a.data());
	int      i  = 1;
	int      rc = 0;
	while (i < static_cast<int>(argv.size())) {
		rc = cli::try_parse_engine_flag(static_cast<int>(argv.size()), argv.data(), i, opts, state);
		if (rc != 1)
			return rc;
		i++;
	}
	return rc;
}

void test_cli_flags()
{
	VisionGpuChoice c{};
	CHECK(parse_vision_gpu("auto", c) && c == VisionGpuChoice::Auto);
	CHECK(parse_vision_gpu("metal", c) && c == VisionGpuChoice::Metal);
	CHECK(parse_vision_gpu("hip", c) && c == VisionGpuChoice::Hip);
	CHECK(parse_vision_gpu("r9700", c) && c == VisionGpuChoice::Hip);
	CHECK(parse_vision_gpu("cpu", c) && c == VisionGpuChoice::Cpu);
	for (const char *off : {"none", "off", "disabled"})
		CHECK(parse_vision_gpu(off, c) && c == VisionGpuChoice::Disabled);
	c = VisionGpuChoice::Metal;
	CHECK(!parse_vision_gpu("cuda", c) && !parse_vision_gpu("", c) && !parse_vision_gpu("AUTO", c));
	CHECK(c == VisionGpuChoice::Metal);

	EngineOptions       o;
	cli::EngineCliState st;
	CHECK(o.vision_gpu == VisionGpuChoice::Auto && o.mmproj_path.empty() && !o.allow_image_urls);
	CHECK(parse_flags({"--mmproj", "/tmp/mm.gguf", "--vision-gpu", "hip", "--vision-cache-mb", "128",
			   "--max-pdf-pages", "32", "--pdf-dpi", "300", "--allow-image-urls"}, o, st) == 1);
	CHECK(o.mmproj_path == "/tmp/mm.gguf");
	CHECK(o.vision_gpu == VisionGpuChoice::Hip);
	CHECK(o.vision_cache_mb == 128u);
	CHECK(o.max_pdf_pages == 32u && o.pdf_dpi == 300u);
	CHECK(o.allow_image_urls);

	CHECK(parse_flags({"--no-vision"}, o, st) == 1 && o.vision_gpu == VisionGpuChoice::Disabled);
	CHECK(parse_flags({"--vision-gpu", "off"}, o, st) == 1 && o.vision_gpu == VisionGpuChoice::Disabled);
	CHECK(parse_flags({"--vision-gpu", "metal"}, o, st) == 1 && o.vision_gpu == VisionGpuChoice::Metal);
	CHECK(parse_flags({"--vision-cache-mb", "0"}, o, st) == 1 && o.vision_cache_mb == 0u);
	CHECK(parse_flags({"--max-pdf-pages", "1", "--pdf-dpi", "72"}, o, st) == 1 && o.max_pdf_pages == 1u &&
	      o.pdf_dpi == 72u);

	/* Invalid values are rejected and leave the option untouched or in range. */
	EngineOptions       b;
	cli::EngineCliState bs;
	CHECK(parse_flags({"--max-pdf-pages", "0"}, b, bs) == -1);
	CHECK(parse_flags({"--max-pdf-pages", "33"}, b, bs) == -1);
	CHECK(parse_flags({"--max-pdf-pages", "x"}, b, bs) == -1);
	CHECK(parse_flags({"--pdf-dpi", "71"}, b, bs) == -1);
	CHECK(parse_flags({"--pdf-dpi", "301"}, b, bs) == -1);
	CHECK(parse_flags({"--vision-gpu", "tpu"}, b, bs) == -1);
	CHECK(parse_flags({"--vision-gpu"}, b, bs) == -1);
	CHECK(parse_flags({"--vision-cache-mb", "-1"}, b, bs) == -1);
	CHECK(parse_flags({"--mmproj"}, b, bs) == -1);
	CHECK(b.max_pdf_pages >= 1u && b.max_pdf_pages <= 32u && b.pdf_dpi >= 72u && b.pdf_dpi <= 300u);
	CHECK(!b.allow_image_urls);
}

void test_model_fit_vision()
{
	constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
	HardwareProfile hw;
	hw.host_ram_bytes          = 64ull * kGiB;
	hw.metal_working_set_bytes = 48ull * kGiB;
	hw.hip_available           = true;
	hw.hip_vram_total_bytes    = 32ull * kGiB;
	hw.hip_vram_free_bytes     = 31ull * kGiB;
	hw.hip_dart_pool_bytes     = 2047ull * 1024ull * 1024ull;

	ModelFootprint fp;
	fp.arch                   = ArchKind::Qwen3;
	fp.weight_format_label    = "ggml";
	fp.n_layers               = 32u;
	fp.max_model_context      = 65536u;
	fp.total_weight_bytes     = 16ull * kGiB;
	fp.shared_trunk_bytes     = fp.total_weight_bytes;
	fp.per_layer_bytes.assign(32u, (fp.total_weight_bytes * 9u / 10u) / 32u);
	fp.kv_bytes_per_token     = 128ull * 1024ull;
	fp.runtime_overhead_bytes = 512ull * 1024ull * 1024ull;

	FitRequest req;
	req.policy        = AutoPolicy::MetalOnly;
	req.mode_explicit = true;
	req.explicit_mode = FitExecMode::SingleMetal;
	req.requested_context_len = 4096u;

	const FitPlan text = plan_model_fit(fp, hw, req);
	REQUIRE(text.fits);

	ModelFootprint vfp  = fp;
	vfp.has_vision      = true;
	vfp.vision_bytes    = 3ull * kGiB;
	/* Auto and Metal pin the tower on Metal. */
	for (VisionGpuChoice c : {VisionGpuChoice::Auto, VisionGpuChoice::Metal}) {
		FitRequest r = req;
		r.vision_gpu = c;
		const FitPlan p = plan_model_fit(vfp, hw, r);
		REQUIRE(p.fits);
		CHECK(p.metal_bytes == text.metal_bytes + vfp.vision_bytes);
		CHECK(p.hip_bytes == text.hip_bytes);
	}
	/* Cpu and Disabled charge no GPU memory. */
	for (VisionGpuChoice c : {VisionGpuChoice::Cpu, VisionGpuChoice::Disabled}) {
		FitRequest r = req;
		r.vision_gpu = c;
		const FitPlan p = plan_model_fit(vfp, hw, r);
		REQUIRE(p.fits);
		CHECK(p.metal_bytes == text.metal_bytes && p.hip_bytes == text.hip_bytes);
	}
	/* A model without a tower is unaffected by vision_gpu. */
	{
		FitRequest r = req;
		r.vision_gpu = VisionGpuChoice::Metal;
		const FitPlan p = plan_model_fit(fp, hw, r);
		CHECK(p.metal_bytes == text.metal_bytes);
	}
	/* An R9700-placed model with --vision-gpu hip pays on the R9700; Metal stays untouched. */
	{
		FitRequest r = req;
		r.explicit_mode = FitExecMode::SingleHip;
		const FitPlan hip_text = plan_model_fit(fp, hw, r);
		REQUIRE(hip_text.fits);
		r.vision_gpu = VisionGpuChoice::Hip;
		const FitPlan hip_vis = plan_model_fit(vfp, hw, r);
		REQUIRE(hip_vis.fits);
		CHECK(hip_vis.hip_bytes == hip_text.hip_bytes + vfp.vision_bytes);
		CHECK(hip_vis.metal_bytes == hip_text.metal_bytes);
		/* Default placement keeps the R9700 text-only and spends Metal memory on the tower. */
		r.vision_gpu = VisionGpuChoice::Auto;
		const FitPlan hip_auto = plan_model_fit(vfp, hw, r);
		REQUIRE(hip_auto.fits);
		CHECK(hip_auto.hip_bytes == hip_text.hip_bytes);
		CHECK(hip_auto.metal_bytes == hip_text.metal_bytes + vfp.vision_bytes);
	}
	/* A tower that does not fit next to the text model on Metal fails the plan instead of overcommitting. */
	{
		ModelFootprint huge = vfp;
		huge.vision_bytes   = 60ull * kGiB;
		FitRequest r        = req;
		r.vision_gpu        = VisionGpuChoice::Metal;
		CHECK(!plan_model_fit(huge, hw, r).fits);
		r.vision_gpu = VisionGpuChoice::Cpu;
		CHECK(plan_model_fit(huge, hw, r).fits);
	}
}

void test_model_fit_mmproj_and_vision_gpu(const VlmFixture &fx)
{
	constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
	/* build_engine_fit_request carries --vision-gpu / --no-vision into the plan. */
	{
		std::unique_ptr<ModelStore> store;
		std::string                 err;
		REQUIRE(open_model_store(fx.model_dir.string(), store, &err, ModelStoreOpenMode::Metadata) == 0 && store);
		ModelConfig cfg;
		REQUIRE(store->parse_model_config(cfg, &err) == 0);
		for (VisionGpuChoice c : {VisionGpuChoice::Auto, VisionGpuChoice::Metal, VisionGpuChoice::Hip,
					  VisionGpuChoice::Cpu, VisionGpuChoice::Disabled}) {
			EngineOptions eo;
			eo.mode       = ExecMode::SingleMetal;
			eo.vision_gpu = c;
			FitRequest r;
			REQUIRE(build_engine_fit_request(eo, *store, cfg, r, &err) == 0);
			CHECK(r.vision_gpu == c);
			eo.auto_mode = true;
			REQUIRE(build_engine_fit_request(eo, *store, cfg, r, &err) == 0);
			CHECK(r.vision_gpu == c);
		}
	}

	/* An external --mmproj charges its tower even though the text checkpoint has none. */
	uint64_t mm_bytes = 0u;
	std::string err;
	{ const int mrc = inspect_mmproj_vision_bytes(fx.mmproj, mm_bytes, &err); CHECK_MSG(mrc == 0, err); REQUIRE(mrc == 0); }
	CHECK(mm_bytes > 128ull * 1024ull * 1024ull);
	CHECK(inspect_mmproj_vision_bytes((fx.root / "no_such.gguf").string(), mm_bytes, &err) != 0);

	ModelFootprint fp;
	REQUIRE(inspect_model_footprint(fx.model_dir.string(), KvCacheType::F16, KvCacheType::F16, fp, &err) == 0);
	CHECK(!fp.has_vision);
	REQUIRE(apply_mmproj_footprint("", fp, &err) == 0 && !fp.has_vision);
	REQUIRE(apply_mmproj_footprint(fx.mmproj, fp, &err) == 0);
	CHECK(fp.has_vision && fp.vision_bytes == mm_bytes);

	HardwareProfile hw;
	hw.host_ram_bytes          = 64ull * kGiB;
	hw.metal_working_set_bytes = 48ull * kGiB;
	hw.hip_available           = true;
	hw.hip_vram_total_bytes    = 32ull * kGiB;
	hw.hip_vram_free_bytes     = 31ull * kGiB;
	hw.hip_dart_pool_bytes     = 2047ull * 1024ull * 1024ull;
	FitRequest req;
	req.policy                = AutoPolicy::MetalOnly;
	req.mode_explicit         = true;
	req.explicit_mode         = FitExecMode::SingleMetal;
	req.requested_context_len = 256u;
	ModelFootprint text_fp    = fp;
	text_fp.has_vision        = false;
	text_fp.vision_bytes      = 0u;
	const FitPlan base        = plan_model_fit(text_fp, hw, req);
	REQUIRE(base.fits);

	FitRequest r = req;
	r.vision_gpu = VisionGpuChoice::Auto;
	CHECK(plan_model_fit(fp, hw, r).metal_bytes == base.metal_bytes + mm_bytes);
	r.vision_gpu = VisionGpuChoice::Disabled;
	CHECK(plan_model_fit(fp, hw, r).metal_bytes == base.metal_bytes);
	r.vision_gpu = VisionGpuChoice::Cpu;
	CHECK(plan_model_fit(fp, hw, r).metal_bytes == base.metal_bytes);
	/* An R9700-placed model with --vision-gpu hip pays on the R9700. */
	FitRequest h = req;
	h.explicit_mode = FitExecMode::SingleHip;
	const FitPlan hip_text = plan_model_fit(text_fp, hw, h);
	REQUIRE(hip_text.fits);
	h.vision_gpu = VisionGpuChoice::Hip;
	const FitPlan hip_vis = plan_model_fit(fp, hw, h);
	REQUIRE(hip_vis.fits);
	CHECK(hip_vis.hip_bytes == hip_text.hip_bytes + mm_bytes);
	/* single-cpu with vision left on Auto keeps the tower off the GPUs. */
	FitRequest c = req;
	c.explicit_mode = FitExecMode::SingleCpu;
	c.vision_gpu    = VisionGpuChoice::Auto;
	const FitPlan cpu_plan = plan_model_fit(fp, hw, c);
	REQUIRE(cpu_plan.fits);
	CHECK(cpu_plan.metal_bytes == 0u && cpu_plan.hip_bytes == 0u);
}

void test_model_fit_from_checkpoint(const VlmFixture &fx)
{
	std::string    err;
	ModelFootprint fp;
	/* Vision weights ride in the mmproj, not the text checkpoint: the text footprint has none. */
	REQUIRE(inspect_model_footprint(fx.model_dir.string(), KvCacheType::F16, KvCacheType::F16, fp, &err) == 0);
	CHECK(!fp.has_vision && fp.vision_bytes == 0u);
	CHECK(fp.total_weight_bytes > 0u);
	/* MetadataOnlyStore must forward has_vision_weights() and parse_vision_config() for embedded/mmproj vision. */
	std::unique_ptr<ModelStore> meta_vis;
	REQUIRE(open_model_store(fx.mmproj, meta_vis, &err, ModelStoreOpenMode::Metadata) == 0);
	CHECK(meta_vis->has_vision_weights());
	VisionConfig mvcfg;
	CHECK(meta_vis->parse_vision_config(mvcfg, &err) == 0 && mvcfg.valid());
}

bool has_flag(const std::vector<std::string> &a, const std::string &f)
{
	return std::find(a.begin(), a.end(), f) != a.end();
}

std::string flag_value(const std::vector<std::string> &a, const std::string &f)
{
	for (size_t i = 0; i + 1u < a.size(); i++)
		if (a[i] == f)
			return a[i + 1u];
	return "<absent>";
}

void write_file(const fs::path &p, const std::string &s)
{
	fs::create_directories(p.parent_path());
	std::ofstream f(p, std::ios::binary);
	f << s;
}

void test_router_toml_vision()
{
	TempDir      td("router");
	const fs::path conf = td.path / "conf";
	const fs::path cache = td.path / "cache";
	fs::create_directories(cache);
	write_file(conf / "m.gguf", "x");
	write_file(conf / "mmproj.gguf", "x");
	write_file(conf / "router.toml",
		   "[[models]]\n"
		   "id = \"vlm\"\n"
		   "model = \"./m.gguf\"\n"
		   "mmproj = \"./mmproj.gguf\"\n"
		   "vision_gpu = \"hip\"\n"
		   "allow_image_urls = true\n"
		   "max_pdf_pages = 8\n"
		   "pdf_dpi = 200\n"
		   "\n"
		   "[[models]]\n"
		   "id = \"novis\"\n"
		   "model = \"./m.gguf\"\n"
		   "vision_gpu = \"none\"\n"
		   "\n"
		   "[[models]]\n"
		   "id = \"plain\"\n"
		   "model = \"./m.gguf\"\n");
	cli::RouterConfig cfg;
	std::string       err;
	REQUIRE(cli::load_router_config((conf / "router.toml").string(), cache.string(), false, cfg, &err) == 0);
	const cli::RouterModelConfig *vlm = nullptr, *novis = nullptr, *plain = nullptr;
	for (const auto &m : cfg.models) {
		if (m.id == "vlm") vlm = &m;
		if (m.id == "novis") novis = &m;
		if (m.id == "plain") plain = &m;
	}
	REQUIRE(vlm && novis && plain);
	CHECK(vlm->mmproj == "./mmproj.gguf");
	CHECK(vlm->mmproj_path == (conf / "mmproj.gguf").string() || fs::equivalent(vlm->mmproj_path, conf / "mmproj.gguf"));
	CHECK(vlm->vision_gpu == "hip");
	CHECK(vlm->allow_image_urls && *vlm->allow_image_urls);
	CHECK(vlm->max_pdf_pages && *vlm->max_pdf_pages == 8u);
	CHECK(vlm->pdf_dpi && *vlm->pdf_dpi == 200u);
	CHECK(novis->vision_gpu == "disabled");
	CHECK(plain->mmproj.empty() && plain->mmproj_path.empty() && plain->vision_gpu.empty());
	CHECK(!plain->allow_image_urls && !plain->max_pdf_pages && !plain->pdf_dpi);

	FitPlan plan;
	plan.chosen_mode          = FitExecMode::SingleMetal;
	plan.resolved_context_len = 4096u;
	const auto a = cli::build_child_serve_args(*vlm, plan, "/run/vlm.port");
	CHECK(flag_value(a, "--mmproj") == vlm->mmproj_path);
	CHECK(flag_value(a, "--vision-gpu") == "hip");
	CHECK(has_flag(a, "--allow-image-urls"));
	CHECK(flag_value(a, "--max-pdf-pages") == "8");
	CHECK(flag_value(a, "--pdf-dpi") == "200");
	CHECK(!has_flag(a, "--no-vision"));
	/* The generated argv parses back into the same engine options. */
	{
		std::vector<std::string> flags;
		for (size_t i = 0; i < a.size(); i++) {
			const std::string &s = a[i];
			if (s == "--mmproj" || s == "--vision-gpu" || s == "--max-pdf-pages" || s == "--pdf-dpi") {
				flags.push_back(s);
				flags.push_back(a[++i]);
			} else if (s == "--allow-image-urls") {
				flags.push_back(s);
			}
		}
		EngineOptions       o;
		cli::EngineCliState st;
		CHECK(parse_flags(flags, o, st) == 1);
		CHECK(o.mmproj_path == vlm->mmproj_path && o.vision_gpu == VisionGpuChoice::Hip);
		CHECK(o.max_pdf_pages == 8u && o.pdf_dpi == 200u && o.allow_image_urls);
	}

	const auto d = cli::build_child_serve_args(*novis, plan, "/run/n.port");
	CHECK(has_flag(d, "--no-vision"));
	CHECK(!has_flag(d, "--vision-gpu") && !has_flag(d, "--mmproj"));

	const auto p = cli::build_child_serve_args(*plain, plan, "/run/p.port");
	for (const char *f : {"--mmproj", "--vision-gpu", "--no-vision", "--allow-image-urls", "--max-pdf-pages", "--pdf-dpi"})
		CHECK_MSG(!has_flag(p, f), f);

	/* Validation: ranges, enum and reserved extra_args. */
	struct Bad {
		const char *toml;
		const char *what;
	};
	const Bad bad[] = {
		{"max_pdf_pages = 0", "pages 0"},
		{"max_pdf_pages = 33", "pages 33"},
		{"pdf_dpi = 71", "dpi 71"},
		{"pdf_dpi = 301", "dpi 301"},
		{"vision_gpu = \"cuda\"", "gpu"},
		{"allow_image_urls = \"yes\"", "bool type"},
		{"mmproj = \"./missing.gguf\"", "mmproj missing"},
		{"extra_args = [\"--mmproj\", \"x.gguf\"]", "reserved --mmproj"},
		{"extra_args = [\"--no-vision\"]", "reserved --no-vision"},
		{"extra_args = [\"--allow-image-urls\"]", "reserved --allow-image-urls"},
	};
	for (const Bad &b : bad) {
		write_file(conf / "bad.toml", std::string("[[models]]\nid = \"x\"\nmodel = \"./m.gguf\"\n") + b.toml + "\n");
		cli::RouterConfig c2;
		std::string       e2;
		CHECK_MSG(cli::load_router_config((conf / "bad.toml").string(), cache.string(), false, c2, &e2) != 0, b.what);
	}
	/* Boundary values are accepted. */
	write_file(conf / "edge.toml",
		   "[[models]]\nid = \"x\"\nmodel = \"./m.gguf\"\nmax_pdf_pages = 32\npdf_dpi = 72\nvision_gpu = \"auto\"\n");
	cli::RouterConfig c3;
	CHECK(cli::load_router_config((conf / "edge.toml").string(), cache.string(), false, c3, &err) == 0);
}

void test_chat_image_helpers()
{
	TempDir td("chat");
	const std::vector<uint8_t> png = make_png(8u, 8u, 1u, 2u, 3u);
	const std::string          pdf = make_two_page_pdf();
	const fs::path             png_path = td.path / "pic.png";
	const fs::path             noext    = td.path / "blob";
	const fs::path             pdf_path = td.path / "doc.pdf";
	const fs::path             junk     = td.path / "notes.txt";
	write_file(png_path, std::string(png.begin(), png.end()));
	write_file(noext, std::string(png.begin(), png.end())); /* detected from magic bytes, not the name */
	write_file(pdf_path, pdf);
	write_file(junk, "plain text");

	std::string uri, err;
	REQUIRE(cli::encode_image_file_as_data_uri(png_path.string(), uri, err) == 0);
	CHECK(uri.rfind("data:image/png;base64,", 0u) == 0u);
	{
		std::vector<uint8_t> back;
		CHECK(vision_decode_base64(std::string_view(uri).substr(std::strlen("data:image/png;base64,")), back,
					   1u << 20, nullptr) == 0);
		CHECK(back == png);
	}
	CHECK(cli::encode_image_file_as_data_uri(noext.string(), uri, err) == 0 && uri.rfind("data:image/png;base64,", 0u) == 0u);
	std::string pdf_uri_s;
	CHECK(cli::encode_image_file_as_data_uri(pdf_path.string(), pdf_uri_s, err) == 0 &&
	      pdf_uri_s.rfind("data:application/pdf;base64,", 0u) == 0u);
	CHECK(cli::encode_image_file_as_data_uri(junk.string(), uri, err) == -EINVAL && uri.empty());
	CHECK(cli::encode_image_file_as_data_uri((td.path / "missing.png").string(), uri, err) == -ENOENT);

	/* The data URI is accepted by the server-side decoder. */
	{
		std::string png_uri_s;
		REQUIRE(cli::encode_image_file_as_data_uri(png_path.string(), png_uri_s, err) == 0);
		std::vector<DecodedImage> out;
		MediaLoadOptions          opt;
		CHECK(vision_load_media_uri(png_uri_s, opt, out, &err) == 0 && out.size() == 1u && out[0].width == 8u);
		out.clear();
		CHECK(vision_load_media_uri(pdf_uri_s, opt, out, &err) == 0 && out.size() == 2u);
	}

	/* Request body: media parts precede the text, PDFs use "file", text-only turns stay plain strings. */
	cli::ChatOptions opts;
	std::string      png_uri_s;
	REQUIRE(cli::encode_image_file_as_data_uri(png_path.string(), png_uri_s, err) == 0);
	std::vector<cli::ChatMessage> history;
	history.push_back(cli::ChatMessage{"user", "what is this?", {png_uri_s, pdf_uri_s}});
	history.push_back(cli::ChatMessage{"assistant", "a picture"});
	history.push_back(cli::ChatMessage{"user", "thanks"});
	const std::string body = cli::build_chat_request_json("vlm", opts, "be brief", history);
	JsonValue         j;
	REQUIRE(json_parse(body, j) == 0);
	const JsonValue *msgs = j.find("messages");
	REQUIRE(msgs && msgs->is_array() && msgs->as_array().size() == 4u); /* system + 3 */
	const JsonValue &first = msgs->as_array()[1];
	const JsonValue *content = first.find("content");
	REQUIRE(content && content->is_array() && content->as_array().size() == 3u);
	const auto &parts = content->as_array();
	CHECK(parts[0].find("type")->as_string() == "image_url");
	CHECK(parts[0].find("image_url")->find("url")->as_string() == png_uri_s);
	CHECK(parts[1].find("type")->as_string() == "file");
	CHECK(parts[1].find("file")->find("file_data")->as_string() == pdf_uri_s);
	CHECK(parts[2].find("type")->as_string() == "text" && parts[2].find("text")->as_string() == "what is this?");
	CHECK(msgs->as_array()[2].find("content")->is_string());
	CHECK(msgs->as_array()[3].find("content")->is_string() && msgs->as_array()[3].find("content")->as_string() == "thanks");

	/* The produced body is what the server accepts: parts survive a round trip through cli::parse_chat_args too. */
	cli::ChatOptions parsed;
	std::string      perr;
	CHECK(cli::parse_chat_args({"--model", "x", "--image", "a.png", "--image=b.pdf"}, parsed, perr) == 0);
	CHECK(parsed.images == (std::vector<std::string>{"a.png", "b.pdf"}));
	cli::ChatOptions empty_img;
	CHECK(cli::parse_chat_args({"--model", "x", "--image="}, empty_img, perr) == -EINVAL);
}

} /* namespace */

int main()
{
	const fs::path root = fs::temp_directory_path() / ("cinder_vision_server_" + std::to_string(::getpid()));
	fs::remove_all(root);
	fs::create_directories(root / "scope");
	::setenv("CINDER_SCOPE_DIR", (root / "scope").c_str(), 1);
	::setenv("CINDER_PREFIX_CACHE_DIR", (root / "prefix").c_str(), 1);
	struct Guard {
		const fs::path &p;
		~Guard()
		{
			std::error_code ec;
			fs::remove_all(p, ec);
		}
	} guard{root};

	std::printf("== cpx / PrefixCache\n");
	test_cpx_v1_v2_round_trip();
	test_prefix_cache_negative_keys_and_mrope_delta_ssd();

	std::printf("== tokenizer\n");
	test_tokenizer_multimodal(root);

	std::printf("== CLI / model_fit / router / chat\n");
	test_cli_flags();
	test_model_fit_vision();
	test_router_toml_vision();
	test_chat_image_helpers();

	std::printf("== fixture\n");
	const VlmFixture fx = make_vlm_fixture(root / "fixture");
	if (!fx.ok) {
		std::fprintf(stderr, "[FAIL] synthetic VLM fixture\n");
		return 1;
	}
	test_model_fit_from_checkpoint(fx);
	test_model_fit_mmproj_and_vision_gpu(fx);

	std::printf("== engine\n");
	test_engine_multimodal(fx);
	test_prefix_keys_bind_mmproj(fx, root);
	test_engine_no_vision(fx);

	std::printf("== http\n");
	test_http_vision(fx);
	test_http_text_only_and_no_vision(fx);

	if (g_fails != 0) {
		std::fprintf(stderr, "%d check(s) failed\n", g_fails);
		return 1;
	}
	std::printf("ALL PASS\n");
	return 0;
}
