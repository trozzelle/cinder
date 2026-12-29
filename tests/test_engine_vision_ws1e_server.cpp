/*
 * Cinder: tests/test_engine_vision_ws1e_server.cpp
 *
 * Offline CPU + ASan/UBSan integration tests for WS-1E PR 3:
 *   1. Tokenizer prompt expansion & chat template fallback for Gemma 4 and Llama 4
 *      (including multi-tile Llama 4 explicit_token_offsets and mixed Gemma 4 audio+image shifting)
 *   2. model_fit vision VRAM footprint accounting (Gemma 4 & Llama 4 256 MiB scratch headroom)
 *   3. DualGpuEngine Gemma 4 bidirectional chunk boundary alignment (chunked == single-chunk logits)
 *   4. DualGpuEngine Gemma 4 PrefixCache + VRAM CoW span-boundary snapping & reuse
 *   5. CinderServer HTTP E2E (/v1/status, /v1/chat/completions, /v1/responses) for Gemma 4 & Llama 4
 */
#include "base/json.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"
#include "text/tokenizer.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_image.h"
#include "modalities/vision/vision_preprocess.h"

#include <arpa/inet.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace
{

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
			std::fprintf(stderr, "[FAIL] %s:%d: %s -- %s\n", __FILE__, __LINE__,       \
			             #cond, std::string(msg).c_str());                             \
			g_fails++;                                                                 \
		}                                                                                  \
	} while (0)

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s (aborting test)\n", __FILE__,       \
			             __LINE__, #cond);                                             \
			g_fails++;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.08f)
{
	std::vector<float> v(n);
	uint32_t s = seed ? seed : 1u;
	for (size_t i = 0u; i < n; i++) {
		s ^= s << 13;
		s ^= s >> 17;
		s ^= s << 5;
		v[i] = (static_cast<float>(s & 0xFFFFu) / 32767.5f - 1.0f) * scale;
	}
	return v;
}

/* ---- Minimal safetensors writer ---- */
struct StTensor {
	std::string name;
	std::vector<uint64_t> shape;
	std::vector<float> data;
};

bool write_safetensors(const std::string &path, const std::vector<StTensor> &ts)
{
	std::string hdr = "{";
	uint64_t off = 0u;
	for (size_t i = 0u; i < ts.size(); i++) {
		if (i > 0u)
			hdr += ",";
		const uint64_t nb = ts[i].data.size() * sizeof(float);
		hdr += "\"" + ts[i].name + "\":{\"dtype\":\"F32\",\"shape\":[";
		for (size_t j = 0u; j < ts[i].shape.size(); j++) {
			if (j > 0u)
				hdr += ",";
			hdr += std::to_string(ts[i].shape[j]);
		}
		hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
		       std::to_string(off + nb) + "]}";
		off += nb;
	}
	hdr += "}";
	std::ofstream ofs(path, std::ios::binary);
	if (!ofs)
		return false;
	const uint64_t hlen = hdr.size();
	ofs.write(reinterpret_cast<const char *>(&hlen), 8);
	ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
	for (const auto &t : ts) {
		if (!t.data.empty())
			ofs.write(reinterpret_cast<const char *>(t.data.data()),
			          static_cast<std::streamsize>(t.data.size() * sizeof(float)));
	}
	return ofs.good();
}

/* ---- Minimal PNG + Base64 ---- */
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
			raw.push_back(static_cast<uint8_t>(r + x * 7u));
			raw.push_back(static_cast<uint8_t>(g + y * 11u));
			raw.push_back(static_cast<uint8_t>(b + (x ^ y) * 5u));
			raw.push_back(255);
		}
	}
	std::vector<uint8_t> zlib = {0x78, 0x01, 0x01};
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

DecodedImage make_decoded_image(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b,
                                const std::string &tag)
{
	DecodedImage img{};
	img.width = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	for (uint32_t y = 0u; y < h; ++y) {
		for (uint32_t x = 0u; x < w; ++x) {
			const size_t idx = (static_cast<size_t>(y) * w + x) * 3u;
			img.rgb[idx + 0u] = static_cast<uint8_t>(r + x * 9u);
			img.rgb[idx + 1u] = static_cast<uint8_t>(g + y * 13u);
			img.rgb[idx + 2u] = static_cast<uint8_t>(b + (x + y) * 5u);
		}
	}
	std::memset(img.sha256.data(), 0, img.sha256.size());
	for (size_t i = 0u; i < tag.size() && i < img.sha256.size(); ++i)
		img.sha256[i] = static_cast<uint8_t>(tag[i]);
	return img;
}

std::string b64_encode(const std::vector<uint8_t> &in)
{
	static const char kTbl[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((in.size() + 2u) / 3u) * 4u);
	for (size_t i = 0u; i < in.size(); i += 3u) {
		const uint32_t a = in[i];
		const uint32_t b = (i + 1u < in.size()) ? in[i + 1u] : 0u;
		const uint32_t c = (i + 2u < in.size()) ? in[i + 2u] : 0u;
		const uint32_t n = (a << 16) | (b << 8) | c;
		out.push_back(kTbl[(n >> 18) & 63u]);
		out.push_back(kTbl[(n >> 12) & 63u]);
		out.push_back((i + 1u < in.size()) ? kTbl[(n >> 6) & 63u] : '=');
		out.push_back((i + 2u < in.size()) ? kTbl[n & 63u] : '=');
	}
	return out;
}

/* ---- Minimal HTTP loopback client ---- */
std::string http_request(uint16_t port, const std::string &method, const std::string &path,
                         const std::string &body = "")
{
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return "";
	sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port = htons(port);
	::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<struct sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return "";
	}
	std::string req =
		method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
	if (!body.empty()) {
		req += "Content-Type: application/json\r\nContent-Length: " +
		       std::to_string(body.size()) + "\r\n";
	}
	req += "\r\n" + body;
	size_t sent = 0u;
	while (sent < req.size()) {
		const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
		if (n <= 0)
			break;
		sent += static_cast<size_t>(n);
	}
	std::string resp;
	char buf[4096];
	for (;;) {
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

bool is_http_status(const std::string &resp, int code)
{
	return resp.find("HTTP/1.1 " + std::to_string(code)) == 0u;
}

std::string http_body(const std::string &resp)
{
	const size_t pos = resp.find("\r\n\r\n");
	return (pos == std::string::npos) ? std::string() : resp.substr(pos + 4u);
}

/* ---- Build a minimal HF tokenizer.json with custom special tokens ---- */
bool write_tokenizer_json(const std::string &dir, const std::vector<std::string> &specials,
                          int32_t bos_id, int32_t eos_id)
{
	/* Vocab: 0=<pad>, 1=<bos>, 2=<eos>, 3..15 single letters/words, 16.. specials */
	std::string vocab = R"("<pad>":0,"<bos>":1,"<eos>":2,)";
	const char *base_toks[] = {"hello", "world", "describe", "this", "image", "please",
	                           "the",   "cat",   "dog",      "a",    "b",     "c",
	                           " ",     "\n",    ":",        "?"};
	int id = 3;
	for (const char *t : base_toks) {
		std::string esc;
		for (const char *p = t; *p; ++p) {
			if (*p == '\n')
				esc += "\\n";
			else
				esc.push_back(*p);
		}
		vocab += "\"" + esc + "\":" + std::to_string(id++) + ",";
	}
	std::string added = "[";
	for (size_t i = 0u; i < specials.size(); ++i) {
		const int sid = id++;
		vocab += "\"" + specials[i] + "\":" + std::to_string(sid);
		if (i + 1u < specials.size())
			vocab += ",";
		if (i > 0u)
			added += ",";
		added += "{\"id\":" + std::to_string(sid) + ",\"content\":\"" + specials[i] +
		         "\",\"special\":true}";
	}
	added += "]";
	const std::string tj =
		"{\"version\":\"1.0\",\"added_tokens\":" + added +
		",\"model\":{\"type\":\"WordLevel\",\"vocab\":{" + vocab +
		"},\"unk_token\":\"<pad>\"},\"pre_tokenizer\":{\"type\":\"WhitespaceSplit\"}}";
	{
		std::ofstream ofs(dir + "/tokenizer.json");
		ofs << tj;
		if (!ofs.good())
			return false;
	}
	const std::string tc = "{\"bos_token\":\"<bos>\",\"eos_token\":\"<eos>\","
	                       "\"bos_token_id\":" +
	                       std::to_string(bos_id) +
	                       ",\"eos_token_id\":" + std::to_string(eos_id) + "}";
	{
		std::ofstream ofs(dir + "/tokenizer_config.json");
		ofs << tc;
		if (!ofs.good())
			return false;
	}
	return true;
}

/* ================================================================== */
/* Test 1: Gemma 4 & Llama 4 tokenizer expansion & chat fallback      */
/* ================================================================== */
void test_tokenizer_gemma4_and_llama4()
{
	const std::string tmp = "/tmp/cinder_ws1e_tok_" + std::to_string(getpid());
	fs::remove_all(tmp);
	fs::create_directories(tmp);

	/* --- 1a. Gemma 4 official tokens (<|image>, <|image|>, <image|>) + audio shifting --- */
	{
		const std::string gdir = tmp + "/gemma4";
		fs::create_directories(gdir);
		const std::vector<std::string> sp = {"<|turn>",          "<turn|>",
		                                     "<|image>",         "<|image|>",
		                                     "<image|>",         "<|audio>",
		                                     "<|audio|>",        "<audio|>",
		                                     "<start_of_image>", "<image_soft_token>",
		                                     "<end_of_image>"};
		REQUIRE(write_tokenizer_json(gdir, sp, 1, 2));
		Tokenizer tok;
		std::string err;
		REQUIRE(tok.load_from_hf_json(gdir, &err) == 0);

		const int32_t boi = tok.find_special_token_id("<|image>");
		const int32_t img = tok.find_special_token_id("<|image|>");
		const int32_t eoi = tok.find_special_token_id("<image|>");
		const int32_t boa = tok.find_special_token_id("<|audio>");
		const int32_t aud = tok.find_special_token_id("<|audio|>");
		const int32_t eoa = tok.find_special_token_id("<audio|>");
		REQUIRE(boi >= 0 && img >= 0 && eoi >= 0 && boa >= 0 && aud >= 0 && eoa >= 0);

		VisionConfig vcfg{};
		vcfg.arch = VisionArch::Gemma4;
		vcfg.vision_start_token_id = boi;
		vcfg.image_token_id = img;
		vcfg.vision_end_token_id = eoi;

		VisionGridGeometry g{};
		g.grid_t = 1u;
		g.merged_h = 2u;
		g.merged_w = 3u;
		g.n_visual_tokens = 6u;
		g.n_prompt_tokens = 6u;

		/* Bare <|image|> expands to <|image> + 6 * <|image|> + <image|> */
		std::vector<int32_t> raw = {1, 3, aud, 4, img, 5};
		std::vector<int32_t> exp_img;
		std::vector<VisionImageSpan> vspans;
		CHECK(tok.expand_multimodal_prompt(vcfg, {g}, raw, exp_img, vspans, &err) == 0);
		REQUIRE(vspans.size() == 1u);
		/* Layout: [1, 3, aud, 4, boi, img*6, eoi, 5] => offset=5, n_tokens=6 */
		CHECK(vspans[0].token_offset == 5u);
		CHECK(vspans[0].n_tokens == 6u);
		CHECK(vspans[0].explicit_token_offsets.empty());
		REQUIRE(exp_img.size() == 13u);
		CHECK(exp_img[4] == boi);
		for (size_t k = 0u; k < 6u; ++k)
			CHECK(exp_img[5u + k] == img);
		CHECK(exp_img[11] == eoi);
		CHECK(exp_img[12] == 5);

		/* Pre-wrapped <|image><|image|><image|> does NOT duplicate delimiters */
		std::vector<int32_t> wrapped = {1, boi, img, eoi, 5};
		std::vector<int32_t> exp_wrap;
		std::vector<VisionImageSpan> wspans;
		CHECK(tok.expand_multimodal_prompt(vcfg, {g}, wrapped, exp_wrap, wspans, &err) ==
		      0);
		REQUIRE(wspans.size() == 1u);
		CHECK(wspans[0].token_offset == 2u);
		CHECK(exp_wrap.size() == 10u);
		CHECK(exp_wrap[1] == boi);
		CHECK(exp_wrap[8] == eoi);

		/* Mixed audio + image: expanding audio (4 soft tokens) before image shifts vspan */
		AudioVlmConfig acfg{};
		acfg.arch = AudioVlmArch::Gemma4Conformer;
		acfg.audio_token_id = aud;
		acfg.boa_token_id = boa;
		acfg.eoa_token_id = eoa;
		std::vector<int32_t> exp_both;
		std::vector<AudioVlmSpan> aspans;
		CHECK(tok.expand_audio_prompt(acfg, {4u}, exp_img, exp_both, aspans, &vspans,
		                              &err) == 0);
		REQUIRE(aspans.size() == 1u);
		CHECK(aspans[0].prompt_offset == 2u);
		CHECK(aspans[0].n_tokens == 4u);
		/* Audio replaced 1 token with 4 tokens (+3 shift): image span moves from 5 -> 8 */
		CHECK(vspans[0].token_offset == 8u);
		CHECK(exp_both[7] == boi);
		CHECK(exp_both[8] == img);
		CHECK(exp_both[14] == eoi);

		/* Built-in (non-Jinja) chat fallback emits Gemma 4 image marker */
		ChatMessage cm;
		cm.role = "user";
		cm.parts = {ChatContentPart{ChatContentPart::Kind::Image, ""},
		            ChatContentPart{ChatContentPart::Kind::Text, "describe"}};
		std::vector<int32_t> fids;
		CHECK(tok.format_messages(ArchKind::Gemma4, {cm}, true, false, fids, nullptr,
		                          nullptr, nullptr, &err) == 0);
		CHECK(std::find(fids.begin(), fids.end(), img) != fids.end());
	}

	/* --- 1b. Llama 4 single-tile & multi-tile (2x2 + global = 5 tiles) --- */
	{
		const std::string ldir = tmp + "/llama4";
		fs::create_directories(ldir);
		const std::vector<std::string> sp = {
			"<|header_start|>", "<|header_end|>",       "<|eot|>",
			"<|image_start|>",  "<|image_end|>",        "<|image|>",
			"<|patch|>",        "<|tile_x_separator|>", "<|tile_y_separator|>"};
		REQUIRE(write_tokenizer_json(ldir, sp, 1, 2));
		Tokenizer tok;
		std::string err;
		REQUIRE(tok.load_from_hf_json(ldir, &err) == 0);

		const int32_t img_start = tok.find_special_token_id("<|image_start|>");
		const int32_t img_end = tok.find_special_token_id("<|image_end|>");
		const int32_t img_tok = tok.find_special_token_id("<|image|>");
		const int32_t patch_tok = tok.find_special_token_id("<|patch|>");
		const int32_t tile_x = tok.find_special_token_id("<|tile_x_separator|>");
		const int32_t tile_y = tok.find_special_token_id("<|tile_y_separator|>");
		REQUIRE(img_start >= 0 && img_end >= 0 && img_tok >= 0 && patch_tok >= 0 &&
		        tile_x >= 0 && tile_y >= 0);

		VisionConfig vcfg{};
		vcfg.arch = VisionArch::Llama4;
		vcfg.vision_start_token_id = img_start;
		vcfg.vision_end_token_id = img_end;
		vcfg.image_token_id = img_tok;
		vcfg.patch_token_id = patch_tok;
		vcfg.tile_x_sep_token_id = tile_x;
		vcfg.tile_y_sep_token_id = tile_y;

		/* Multi-tile 2x2 local + 1 global = 5 tiles, 2x2 = 4 tokens/tile => 20 visual tokens */
		VisionGridGeometry g{};
		g.tile_rows = 2u;
		g.tile_cols = 2u;
		g.grid_t = 5u;
		g.merged_h = 2u;
		g.merged_w = 2u;
		g.n_visual_tokens = 20u;
		g.n_prompt_tokens = 3u + 4u + 4u * 4u + 2u * 1u + 2u; /* 27 tokens */

		std::vector<int32_t> raw = {1, 3, img_tok, 4};
		std::vector<int32_t> exp;
		std::vector<VisionImageSpan> spans;
		CHECK(tok.expand_multimodal_prompt(vcfg, {g}, raw, exp, spans, &err) == 0);
		REQUIRE(spans.size() == 1u);
		CHECK(spans[0].n_tokens == 20u);
		REQUIRE(spans[0].explicit_token_offsets.size() == 20u);
		/* Total expanded length = 3 non-img tokens + 27 prompt tokens = 30 */
		REQUIRE(exp.size() == 30u);
		CHECK(exp[2] == img_start);
		CHECK(exp[7] == tile_x);
		CHECK(exp[12] == tile_y);
		CHECK(exp[17] == tile_x);
		CHECK(exp[22] == tile_y);
		CHECK(exp[23] == img_tok);
		CHECK(exp[28] == img_end);
		CHECK(exp[29] == 4);
		/* Every explicit offset must point strictly to a <|patch|> token, strictly increasing */
		for (size_t k = 0u; k < 20u; ++k) {
			const uint32_t off = spans[0].explicit_token_offsets[k];
			CHECK(off < exp.size() && exp[off] == patch_tok);
			if (k > 0u)
				CHECK(off > spans[0].explicit_token_offsets[k - 1u]);
		}
		CHECK(spans[0].token_offset == spans[0].explicit_token_offsets.front());

		/* Single-tile 1x1 + pre-wrapped <|image_start|><|image|><|image_end|> collapse */
		VisionGridGeometry g1{};
		g1.tile_rows = 1u;
		g1.tile_cols = 1u;
		g1.grid_t = 1u;
		g1.merged_h = 2u;
		g1.merged_w = 2u;
		g1.n_visual_tokens = 4u;
		g1.n_prompt_tokens = 7u;
		std::vector<int32_t> raw1 = {1, img_start, img_tok, img_end, 4};
		std::vector<int32_t> exp1;
		std::vector<VisionImageSpan> spans1;
		CHECK(tok.expand_multimodal_prompt(vcfg, {g1}, raw1, exp1, spans1, &err) == 0);
		/* [1, img_start, img_tok, patch*4, img_end, 4] = 9 tokens */
		REQUIRE(exp1.size() == 9u);
		CHECK(exp1[1] == img_start);
		CHECK(exp1[2] == img_tok);
		CHECK(exp1[7] == img_end);
		REQUIRE(spans1.size() == 1u && spans1[0].explicit_token_offsets.size() == 4u);
		CHECK(spans1[0].explicit_token_offsets[0] == 3u);
		CHECK(spans1[0].explicit_token_offsets[3] == 6u);
	}

	fs::remove_all(tmp);
}

/* ================================================================== */
/* Synthetic HF Safetensors checkpoint builders (Gemma 4 & Llama 4)   */
/* ================================================================== */
bool build_synthetic_gemma4_vlm_dir(const std::string &dir)
{
	fs::remove_all(dir);
	fs::create_directories(dir);

	const std::vector<std::string> sp = {"<|turn>", "<turn|>", "<|image>", "<|image|>",
	                                     "<image|>"};
	if (!write_tokenizer_json(dir, sp, 1, 2))
		return false;

	/* Vocab = 3 + 16 + 5 = 24; boi=21, img=22, eoi=23 */
	const uint32_t V = 24u;
	const uint32_t O = 16u;
	const uint32_t I_txt = 24u;
	const uint32_t D = 16u;
	const uint32_t I_vis = 24u;
	const uint32_t P = 4u;
	const uint32_t pos_size = 8u;

	const std::string cfg_json = R"({
		"model_type": "gemma4",
		"boi_token_id": 21,
		"image_token_id": 22,
		"eoi_token_id": 23,
		"text_config": {
			"model_type": "gemma4_text",
			"vocab_size": 24,
			"hidden_size": 16,
			"intermediate_size": 24,
			"num_hidden_layers": 2,
			"num_attention_heads": 2,
			"num_key_value_heads": 1,
			"head_dim": 8,
			"global_head_dim": 8,
			"sliding_window": 32,
			"layer_types": ["sliding_attention", "full_attention"],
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
		{"model.language_model.embed_tokens.weight", {V, O}, det_vec(V * O, 101u)},
		{"model.language_model.norm.weight", {O}, std::vector<float>(O, 1.0f)},
	};
	for (uint32_t l = 0u; l < 2u; ++l) {
		const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
		const uint32_t base = 200u + l * 30u;
		ts.push_back({lp + "input_layernorm.weight", {O}, std::vector<float>(O, 1.0f)});
		ts.push_back(
			{lp + "post_attention_layernorm.weight", {O}, std::vector<float>(O, 1.0f)});
		ts.push_back({lp + "pre_feedforward_layernorm.weight",
		              {O},
		              std::vector<float>(O, 1.0f)});
		ts.push_back({lp + "post_feedforward_layernorm.weight",
		              {O},
		              std::vector<float>(O, 1.0f)});
		ts.push_back(
			{lp + "self_attn.q_proj.weight", {16u, O}, det_vec(16u * O, base + 1u)});
		ts.push_back({lp + "self_attn.k_proj.weight", {8u, O}, det_vec(8u * O, base + 2u)});
		ts.push_back({lp + "self_attn.v_proj.weight", {8u, O}, det_vec(8u * O, base + 3u)});
		ts.push_back(
			{lp + "self_attn.o_proj.weight", {O, 16u}, det_vec(O * 16u, base + 4u)});
		ts.push_back({lp + "self_attn.q_norm.weight", {8u}, std::vector<float>(8u, 1.0f)});
		ts.push_back({lp + "self_attn.k_norm.weight", {8u}, std::vector<float>(8u, 1.0f)});
		ts.push_back(
			{lp + "mlp.gate_proj.weight", {I_txt, O}, det_vec(I_txt * O, base + 5u)});
		ts.push_back(
			{lp + "mlp.up_proj.weight", {I_txt, O}, det_vec(I_txt * O, base + 6u)});
		ts.push_back(
			{lp + "mlp.down_proj.weight", {O, I_txt}, det_vec(O * I_txt, base + 7u)});
	}
	/* Vision tower weights */
	ts.push_back({"vision_tower.patch_embedder.input_proj.weight",
	              {D, 3u * P * P},
	              det_vec(D * 3u * P * P, 401u)});
	ts.push_back({"vision_tower.patch_embedder.position_embedding_table",
	              {2u, pos_size, D},
	              det_vec(2u * pos_size * D, 402u)});
	ts.push_back({"vision_tower.std_bias", {D}, std::vector<float>(D, 0.0f)});
	ts.push_back({"vision_tower.std_scale", {D}, std::vector<float>(D, 1.0f)});
	ts.push_back({"vision_tower.encoder.layers.0.input_layernorm.weight",
	              {D},
	              std::vector<float>(D, 1.0f)});
	ts.push_back({"vision_tower.encoder.layers.0.post_attention_layernorm.weight",
	              {D},
	              std::vector<float>(D, 1.0f)});
	ts.push_back({"vision_tower.encoder.layers.0.pre_feedforward_layernorm.weight",
	              {D},
	              std::vector<float>(D, 1.0f)});
	ts.push_back({"vision_tower.encoder.layers.0.post_feedforward_layernorm.weight",
	              {D},
	              std::vector<float>(D, 1.0f)});
	ts.push_back({"vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight",
	              {D, D},
	              det_vec(D * D, 403u)});
	ts.push_back({"vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight",
	              {D, D},
	              det_vec(D * D, 404u)});
	ts.push_back({"vision_tower.encoder.layers.0.self_attn.v_proj.linear.weight",
	              {D, D},
	              det_vec(D * D, 405u)});
	ts.push_back({"vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight",
	              {D, D},
	              det_vec(D * D, 406u)});
	ts.push_back({"vision_tower.encoder.layers.0.self_attn.q_norm.weight",
	              {8u},
	              std::vector<float>(8u, 1.0f)});
	ts.push_back({"vision_tower.encoder.layers.0.self_attn.k_norm.weight",
	              {8u},
	              std::vector<float>(8u, 1.0f)});
	ts.push_back({"vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight",
	              {I_vis, D},
	              det_vec(I_vis * D, 407u)});
	ts.push_back({"vision_tower.encoder.layers.0.mlp.up_proj.linear.weight",
	              {I_vis, D},
	              det_vec(I_vis * D, 408u)});
	ts.push_back({"vision_tower.encoder.layers.0.mlp.down_proj.linear.weight",
	              {D, I_vis},
	              det_vec(D * I_vis, 409u)});
	ts.push_back({"embed_vision.embedding_projection.weight", {O, D}, det_vec(O * D, 410u)});

	return write_safetensors(dir + "/model.safetensors", ts);
}

bool build_synthetic_llama4_vlm_dir(const std::string &dir)
{
	fs::remove_all(dir);
	fs::create_directories(dir);

	const std::vector<std::string> sp = {
		"<|header_start|>", "<|header_end|>",       "<|eot|>",
		"<|image_start|>",  "<|image_end|>",        "<|image|>",
		"<|patch|>",        "<|tile_x_separator|>", "<|tile_y_separator|>"};
	if (!write_tokenizer_json(dir, sp, 1, 2))
		return false;

	/* Vocab = 3 + 16 + 9 = 28; image_token_id=24 (<|image|>), patch=25 */
	const uint32_t V = 28u;
	const uint32_t O = 16u;
	const uint32_t I_txt = 24u;
	const uint32_t D = 16u;
	const uint32_t I_vis = 24u;
	const uint32_t A_hid = 12u;
	const uint32_t P = 4u;
	const uint32_t S = 16u; /* tile_grid = 4, patch_seg = 16, seg_len = 17 */
	const uint32_t seg_len = (S / P) * (S / P) + 1u;
	const uint32_t m = 2u;

	const std::string cfg_json = R"({
		"model_type": "llama4",
		"image_token_index": 24,
		"text_config": {
			"model_type": "llama4_text",
			"vocab_size": 28,
			"hidden_size": 16,
			"intermediate_size": 24,
			"intermediate_size_mlp": 24,
			"num_hidden_layers": 1,
			"num_attention_heads": 2,
			"num_key_value_heads": 1,
			"head_dim": 8,
			"no_rope_layers": [0],
			"use_qk_norm": false,
			"num_local_experts": 1,
			"num_experts_per_tok": 1,
			"interleave_moe_layer_step": 100,
			"rms_norm_eps": 1e-5,
			"rope_theta": 10000.0
		},
		"vision_config": {
			"model_type": "llama4_vision_model",
			"num_hidden_layers": 1,
			"hidden_size": 16,
			"intermediate_size": 24,
			"projector_input_dim": 16,
			"projector_output_dim": 16,
			"vision_output_dim": 16,
			"num_attention_heads": 2,
			"patch_size": 4,
			"image_size": 16,
			"pixel_shuffle_ratio": 0.5,
			"norm_eps": 1e-5,
			"rope_theta": 10000.0
		}
	})";
	{
		std::ofstream ofs(dir + "/config.json");
		ofs << cfg_json;
	}

	std::vector<StTensor> ts = {
		{"language_model.model.embed_tokens.weight", {V, O}, det_vec(V * O, 501u)},
		{"language_model.lm_head.weight", {V, O}, det_vec(V * O, 502u)},
		{"language_model.model.norm.weight", {O}, std::vector<float>(O, 1.0f)},
		{"language_model.model.layers.0.input_layernorm.weight",
	         {O},
	         std::vector<float>(O, 1.0f)},
		{"language_model.model.layers.0.post_attention_layernorm.weight",
	         {O},
	         std::vector<float>(O, 1.0f)},
		{"language_model.model.layers.0.self_attn.q_proj.weight",
	         {16u, O},
	         det_vec(16u * O, 503u)},
		{"language_model.model.layers.0.self_attn.k_proj.weight",
	         {8u, O},
	         det_vec(8u * O, 504u)},
		{"language_model.model.layers.0.self_attn.v_proj.weight",
	         {8u, O},
	         det_vec(8u * O, 505u)},
		{"language_model.model.layers.0.self_attn.o_proj.weight",
	         {O, 16u},
	         det_vec(O * 16u, 506u)},
		{"language_model.model.layers.0.feed_forward.gate_proj.weight",
	         {I_txt, O},
	         det_vec(I_txt * O, 507u)},
		{"language_model.model.layers.0.feed_forward.up_proj.weight",
	         {I_txt, O},
	         det_vec(I_txt * O, 508u)},
		{"language_model.model.layers.0.feed_forward.down_proj.weight",
	         {O, I_txt},
	         det_vec(O * I_txt, 509u)},
		/* Llama 4 Vision Tower */
		{"vision_model.patch_embedding.linear.weight",
	         {D, 3u * P * P},
	         det_vec(D * 3u * P * P, 601u)},
		{"vision_model.class_embedding", {D}, det_vec(D, 602u)},
		{"vision_model.positional_embedding_vlm", {seg_len, D}, det_vec(seg_len * D, 603u)},
		{"vision_model.layernorm_pre.weight", {D}, std::vector<float>(D, 1.0f)},
		{"vision_model.layernorm_pre.bias", {D}, std::vector<float>(D, 0.0f)},
		{"vision_model.layernorm_post.weight", {D}, std::vector<float>(D, 1.0f)},
		{"vision_model.layernorm_post.bias", {D}, std::vector<float>(D, 0.0f)},
		{"vision_model.model.layers.0.input_layernorm.weight",
	         {D},
	         std::vector<float>(D, 1.0f)},
		{"vision_model.model.layers.0.input_layernorm.bias",
	         {D},
	         std::vector<float>(D, 0.0f)},
		{"vision_model.model.layers.0.post_attention_layernorm.weight",
	         {D},
	         std::vector<float>(D, 1.0f)},
		{"vision_model.model.layers.0.post_attention_layernorm.bias",
	         {D},
	         std::vector<float>(D, 0.0f)},
		{"vision_model.model.layers.0.self_attn.q_proj.weight",
	         {D, D},
	         det_vec(D * D, 604u)},
		{"vision_model.model.layers.0.self_attn.q_proj.bias", {D}, det_vec(D, 605u)},
		{"vision_model.model.layers.0.self_attn.k_proj.weight",
	         {D, D},
	         det_vec(D * D, 606u)},
		{"vision_model.model.layers.0.self_attn.k_proj.bias", {D}, det_vec(D, 607u)},
		{"vision_model.model.layers.0.self_attn.v_proj.weight",
	         {D, D},
	         det_vec(D * D, 608u)},
		{"vision_model.model.layers.0.self_attn.v_proj.bias", {D}, det_vec(D, 609u)},
		{"vision_model.model.layers.0.self_attn.o_proj.weight",
	         {D, D},
	         det_vec(D * D, 610u)},
		{"vision_model.model.layers.0.self_attn.o_proj.bias", {D}, det_vec(D, 611u)},
		{"vision_model.model.layers.0.mlp.fc1.weight",
	         {I_vis, D},
	         det_vec(I_vis * D, 612u)},
		{"vision_model.model.layers.0.mlp.fc1.bias", {I_vis}, det_vec(I_vis, 613u)},
		{"vision_model.model.layers.0.mlp.fc2.weight",
	         {D, I_vis},
	         det_vec(D * I_vis, 614u)},
		{"vision_model.model.layers.0.mlp.fc2.bias", {D}, det_vec(D, 615u)},
		{"vision_model.vision_adapter.mlp.fc1.weight",
	         {A_hid, D * m * m},
	         det_vec(A_hid * D * m * m, 616u)},
		{"vision_model.vision_adapter.mlp.fc2.weight",
	         {D, A_hid},
	         det_vec(D * A_hid, 617u)},
		{"multi_modal_projector.linear_1.weight", {O, D}, det_vec(O * D, 618u)},
	};
	return write_safetensors(dir + "/model.safetensors", ts);
}

/* ================================================================== */
/* Test 2: Gemma 4 chunk alignment, PrefixCache snapping, HTTP E2E    */
/* ================================================================== */
void test_gemma4_scheduler_and_server()
{
	const std::string dir = "/tmp/cinder_ws1e_gemma4_srv_" + std::to_string(getpid());
	REQUIRE(build_synthetic_gemma4_vlm_dir(dir));

	/* 2a. model_fit accounts for Gemma 4 vision tower with 256 MiB scratch */
	{
		ModelFootprint fp{};
		std::string err;
		CHECK(inspect_model_footprint(dir, KvCacheType::F16, KvCacheType::F16, fp, &err) ==
		      0);
		CHECK(fp.has_vision);
		CHECK(fp.vision_bytes >= 256ull * 1024ull * 1024ull);
	}

	/* 2b. Bidirectional chunk alignment: chunk_size=10 (would split span [8, 12) without
	 *     alignment) MUST produce identical logits to single-chunk prefill (chunk_size=64). */
	auto run_gemma4_logits = [&](uint32_t prefill_chunk, uint32_t prefix_mb,
	                             const std::vector<int32_t> &raw_ids, const DecodedImage &img,
	                             std::vector<float> &out_logits, uint32_t *out_cached = nullptr,
	                             DualGpuEngine *reuse_eng = nullptr,
	                             uint32_t ckpt_pos = 0u) -> bool {
		DualGpuEngine local_eng;
		DualGpuEngine *eng = reuse_eng ? reuse_eng : &local_eng;
		std::string err;
		if (!reuse_eng) {
			EngineOptions opts;
			opts.model_path = dir;
			opts.mode = ExecMode::SingleCpu;
			opts.vision_gpu = VisionGpuChoice::Cpu;
			opts.context_len = 128u;
			opts.prefill_chunk = prefill_chunk;
			opts.prefill_chunk_explicit = true;
			opts.prefix_cache_mb = prefix_mb;
			opts.dump_logits = true;
			if (eng->init(opts, &err) != 0) {
				std::fprintf(stderr, "init failed: %s\n", err.c_str());
				return false;
			}
		}
		VisionGridGeometry geom{};
		if (vision_compute_grid(eng->vision_config(), img.width, img.height,
		                        VisionDetailLevel::Auto, geom, &err) != 0)
			return false;
		GenerateRequest req;
		req.max_tokens = 0u;
		req.prefix_checkpoint_pos = ckpt_pos;
		req.images = {img};
		req.image_details = {VisionDetailLevel::Auto};
		if (eng->tokenizer().expand_multimodal_prompt(eng->vision_config(), {geom}, raw_ids,
		                                              req.prompt_ids, req.image_spans,
		                                              &err) != 0)
			return false;
		RunStats st;
		if (eng->generate(req, st, nullptr, &err) != 0) {
			std::fprintf(stderr, "generate failed: %s\n", err.c_str());
			return false;
		}
		out_logits = st.last_logits;
		if (out_cached)
			*out_cached = st.cached_prompt_tokens;
		return !out_logits.empty();
	};

	const DecodedImage imgA = make_decoded_image(16u, 16u, 30u, 80u, 140u, "imgA");
	const DecodedImage imgB = make_decoded_image(16u, 16u, 200u, 40u, 20u, "imgB");

	/* Prompt: 7 text tokens + <|image> + 4 soft tokens [8..12) + <image|> + 4 tail tokens */
	const std::vector<int32_t> prompt_chunk = {1, 3, 4, 5, 6, 7, 8, 22, 9, 10, 11, 12};
	std::vector<float> logits_single, logits_chunked;
	REQUIRE(run_gemma4_logits(64u, 0u, prompt_chunk, imgA, logits_single));
	REQUIRE(run_gemma4_logits(10u, 0u, prompt_chunk, imgA, logits_chunked));
	REQUIRE(logits_single.size() == logits_chunked.size());
	double max_diff = 0.0;
	for (size_t i = 0u; i < logits_single.size(); ++i)
		max_diff =
			std::max<double>(max_diff, std::fabs(logits_single[i] - logits_chunked[i]));
	CHECK_MSG(max_diff < 1e-5,
	          "chunked vs single-chunk Gemma 4 max_diff=" + std::to_string(max_diff));

	/* 2c. SWA hybrid PrefixCache span-boundary checkpoint snapping and full-span reuse:
	 *     17 prefix tokens -> <|image> at 17, 4 soft tokens [18, 22), <image|> at 22, tail. */
	/* Prompt A has a mid-span checkpoint request at pos 20 (inside [18, 22)): scheduler
	 * MUST snap the checkpoint to 18 (span start) and also cache full A (len 25).
	 * Prompt B (different image) reuses the snapped prefix at 18 without corrupting [18, 22);
	 * Prompt C (same image A + extended tail) reuses the full 25-token prefix. */
	const std::vector<int32_t> p_A = {1,  3,  4,  5,  6,  7,  8,  9,  10, 11,
	                                  12, 13, 14, 15, 16, 17, 18, 22, 3,  4};
	const std::vector<int32_t> p_B = {1,  3,  4,  5,  6,  7,  8,  9,  10, 11,
	                                  12, 13, 14, 15, 16, 17, 18, 22, 5,  6};
	const std::vector<int32_t> p_C = {1,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12,
	                                  13, 14, 15, 16, 17, 18, 22, 3, 4,  7,  8};
	std::vector<float> cold_B, cold_C;
	REQUIRE(run_gemma4_logits(64u, 0u, p_B, imgB, cold_B));
	REQUIRE(run_gemma4_logits(64u, 0u, p_C, imgA, cold_C));

	DualGpuEngine cached_eng;
	{
		EngineOptions opts;
		opts.model_path = dir;
		opts.mode = ExecMode::SingleCpu;
		opts.vision_gpu = VisionGpuChoice::Cpu;
		opts.context_len = 128u;
		opts.prefill_chunk = 64u;
		opts.prefix_cache_mb = 32u;
		opts.dump_logits = true;
		std::string err;
		REQUIRE(cached_eng.init(opts, &err) == 0);
	}
	std::vector<float> warm_A, warm_B, warm_C;
	uint32_t cached_B = 0u, cached_C = 0u;
	REQUIRE(run_gemma4_logits(64u, 32u, p_A, imgA, warm_A, nullptr, &cached_eng, 20u));
	REQUIRE(run_gemma4_logits(64u, 32u, p_B, imgB, warm_B, &cached_B, &cached_eng));
	REQUIRE(run_gemma4_logits(64u, 32u, p_C, imgA, warm_C, &cached_C, &cached_eng));

	double diff_B = 0.0, diff_C = 0.0;
	for (size_t i = 0u; i < cold_B.size(); ++i) {
		diff_B = std::max<double>(diff_B, std::fabs(cold_B[i] - warm_B[i]));
		diff_C = std::max<double>(diff_C, std::fabs(cold_C[i] - warm_C[i]));
	}
	CHECK_MSG(cached_B == 18u, "imgB snapped cached_len=" + std::to_string(cached_B));
	CHECK_MSG(diff_B < 1e-5, "imgB warm vs cold diff=" + std::to_string(diff_B));
	CHECK_MSG(cached_C == 25u, "imgA full reuse cached_len=" + std::to_string(cached_C));
	CHECK_MSG(diff_C < 1e-5, "imgC warm vs cold diff=" + std::to_string(diff_C));
	cached_eng.shutdown();

	/* 2d. PrefillDecode remote-prefill bidirectional chunk alignment parity:
	 *     chunk_size=10 across remote prefill (pd_min_prompt_tokens=1) must match single-chunk
	 *     logits_single to < 1e-5 without splitting span [8, 12). */
	{
		DualGpuEngine pd_eng;
		EngineOptions opts;
		opts.model_path = dir;
		opts.mode = ExecMode::PrefillDecode;
		opts.prefill_gpu = BackendKind::Cpu;
		opts.decode_gpu = BackendKind::Cpu;
		opts.vision_gpu = VisionGpuChoice::Cpu;
		opts.pd_min_prompt_tokens = 1u;
		opts.context_len = 128u;
		opts.prefill_chunk = 10u;
		opts.prefill_chunk_explicit = true;
		opts.wire_f32 = true;
		opts.dump_logits = true;
		std::string err;
		REQUIRE(pd_eng.init(opts, &err) == 0);
		std::vector<float> pd_logits;
		REQUIRE(run_gemma4_logits(10u, 0u, prompt_chunk, imgA, pd_logits, nullptr,
		                          &pd_eng));
		REQUIRE(pd_logits.size() == logits_single.size());
		double pd_diff = 0.0;
		for (size_t i = 0u; i < logits_single.size(); ++i)
			pd_diff = std::max<double>(pd_diff,
			                           std::fabs(logits_single[i] - pd_logits[i]));
		CHECK_MSG(pd_diff < 1e-5,
		          "PrefillDecode chunked vs single-chunk Gemma 4 max_diff=" +
		                  std::to_string(pd_diff));
		pd_eng.shutdown();
	}

	/* 2e. CinderServer HTTP E2E for Gemma 4 */
	{
		ServerOptions sopts;
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "gemma4-synth";
		sopts.engine.model_path = dir;
		sopts.engine.mode = ExecMode::SingleCpu;
		sopts.engine.vision_gpu = VisionGpuChoice::Cpu;
		sopts.engine.context_len = 128u;
		sopts.engine.prefill_chunk = 64u;
		std::string err;
		CinderServer srv;
		REQUIRE(srv.start(sopts, &err) == 0);
		REQUIRE(srv.wait_ready(15000u, &err) == 0);
		const uint16_t port = srv.bound_port();

		const std::string st_resp = http_request(port, "GET", "/v1/status");
		CHECK_MSG(is_http_status(st_resp, 200), st_resp);
		CHECK_MSG(http_body(st_resp).find("\"vision_arch\":\"gemma4\"") !=
		                  std::string::npos,
		          http_body(st_resp));

		const std::string png_uri =
			"data:image/png;base64," + b64_encode(make_png(16u, 16u, 40u, 90u, 150u));
		const std::string chat_body =
			R"({"model":"gemma4-synth","max_tokens":3,"temperature":0,"messages":[{"role":"user","content":[)"
			R"({"type":"image_url","image_url":{"url":")" +
			png_uri + R"("}},{"type":"text","text":"describe"}]}]})";
		const std::string chat_resp =
			http_request(port, "POST", "/v1/chat/completions", chat_body);
		CHECK_MSG(is_http_status(chat_resp, 200), http_body(chat_resp));

		const std::string resp_body =
			R"({"model":"gemma4-synth","max_output_tokens":3,"temperature":0,"input":[{"role":"user","content":[)"
			R"({"type":"input_image","image_url":")" +
			png_uri + R"("},{"type":"input_text","text":"describe"}]}]})";
		const std::string resp_http =
			http_request(port, "POST", "/v1/responses", resp_body);
		CHECK_MSG(is_http_status(resp_http, 200), http_body(resp_http));

		srv.stop();
	}

	fs::remove_all(dir);
}

/* ================================================================== */
/* Test 3: Llama 4 model_fit & CinderServer HTTP E2E                  */
/* ================================================================== */
void test_llama4_server()
{
	const std::string dir = "/tmp/cinder_ws1e_llama4_srv_" + std::to_string(getpid());
	REQUIRE(build_synthetic_llama4_vlm_dir(dir));

	/* 3a. model_fit accounts for Llama 4 vision tower with 256 MiB scratch */
	{
		ModelFootprint fp{};
		std::string err;
		CHECK(inspect_model_footprint(dir, KvCacheType::F16, KvCacheType::F16, fp, &err) ==
		      0);
		CHECK(fp.has_vision);
		CHECK(fp.vision_bytes >= 256ull * 1024ull * 1024ull);
	}

	/* 3b. CinderServer HTTP E2E with multi-tile (32x16 -> 1x2 + global = 3 tiles) PNG */
	{
		ServerOptions sopts;
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "llama4-synth";
		sopts.engine.model_path = dir;
		sopts.engine.mode = ExecMode::SingleCpu;
		sopts.engine.vision_gpu = VisionGpuChoice::Cpu;
		sopts.engine.context_len = 128u;
		sopts.engine.prefill_chunk = 64u;
		std::string err;
		CinderServer srv;
		REQUIRE(srv.start(sopts, &err) == 0);
		REQUIRE(srv.wait_ready(15000u, &err) == 0);
		const uint16_t port = srv.bound_port();

		const std::string st_resp = http_request(port, "GET", "/v1/status");
		CHECK_MSG(is_http_status(st_resp, 200), st_resp);
		CHECK_MSG(http_body(st_resp).find("\"vision_arch\":\"llama4\"") !=
		                  std::string::npos,
		          http_body(st_resp));

		const std::string png_uri =
			"data:image/png;base64," + b64_encode(make_png(32u, 16u, 50u, 120u, 200u));
		const std::string chat_body =
			R"({"model":"llama4-synth","max_tokens":3,"temperature":0,"messages":[{"role":"user","content":[)"
			R"({"type":"image_url","image_url":{"url":")" +
			png_uri + R"("}},{"type":"text","text":"describe"}]}]})";
		const std::string chat_resp =
			http_request(port, "POST", "/v1/chat/completions", chat_body);
		CHECK_MSG(is_http_status(chat_resp, 200), http_body(chat_resp));

		srv.stop();
	}

	fs::remove_all(dir);
}

} /* namespace */

int main()
{
	test_tokenizer_gemma4_and_llama4();
	test_gemma4_scheduler_and_server();
	test_llama4_server();

	if (g_fails > 0) {
		std::fprintf(stderr, "[FAIL] test_engine_vision_ws1e_server: %d failure(s)\n",
		             g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_vision_ws1e_server: Gemma 4 & Llama 4 tokenizer, "
	            "bidirectional chunking, prefix cache, and HTTP server checks passed\n");
	return 0;
}
