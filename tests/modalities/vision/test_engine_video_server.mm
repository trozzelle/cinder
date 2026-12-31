/*
 * Cinder: tests/test_engine_video_server.mm
 *
 * Offline CPU + ASan/UBSan end-to-end integration tests for WS-5a PR 3:
 *   - /v1/models and /v1/status `"video"` capability flag (vision vs text-only)
 *   - /v1/chat/completions `type: "video_url"` (object + bare string, fps/max_frames/detail)
 *     on synthetic Qwen3-VL (native temporal tubelets + <t seconds>) and SigLIP (frame expansion)
 *   - /v1/responses `type: "input_video"` (MP4 + animated GIF)
 *   - Error rejections: system-role video, invalid fps/max_frames, remote URL blocked, non-vision 400
 *   - CLI flags (--video-fps, --max-video-frames, --max-video-bytes), cinder chat --video / data URI,
 *     and router.toml video keys + child argv forwarding
 */
#include "cli/cinder_chat.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"
#include "fit/cli_options.h"
#include "base/json.h"
#include "runtime/scheduler/scheduler.h"
#include "harness/scripted_qwen3_synth.h"
#include "server/server.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_video.h"

#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include <arpa/inet.h>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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
		std::string tmpl = std::string("/tmp/cinder_vid_srv_") + tag + "_XXXXXX";
		char *d = ::mkdtemp(tmpl.data());
		if (!d)
			std::abort();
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

void write_text(const fs::path &p, const std::string &s)
{
	fs::create_directories(p.parent_path());
	std::ofstream ofs(p, std::ios::binary);
	ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

std::string slurp(const fs::path &p)
{
	std::ifstream f(p, std::ios::binary);
	return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

std::string b64_encode(const uint8_t *data, size_t n)
{
	static constexpr char kTab[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((n + 2u) / 3u) * 4u);
	size_t i = 0u;
	while (i + 3u <= n) {
		const uint32_t v =
			(uint32_t(data[i]) << 16) | (uint32_t(data[i + 1u]) << 8) | data[i + 2u];
		out.push_back(kTab[(v >> 18) & 63u]);
		out.push_back(kTab[(v >> 12) & 63u]);
		out.push_back(kTab[(v >> 6) & 63u]);
		out.push_back(kTab[v & 63u]);
		i += 3u;
	}
	if (i < n) {
		uint32_t v = uint32_t(data[i]) << 16;
		if (i + 1u < n)
			v |= uint32_t(data[i + 1u]) << 8;
		out.push_back(kTab[(v >> 18) & 63u]);
		out.push_back(kTab[(v >> 12) & 63u]);
		out.push_back((i + 1u < n) ? kTab[(v >> 6) & 63u] : '=');
		out.push_back('=');
	}
	return out;
}

/* ---- In-process synthetic MP4 (AVAssetWriter) & animated GIF (ImageIO) ---- */

bool write_synthetic_mp4(const fs::path &out_path, uint32_t w, uint32_t h, int fps, int n_frames)
{
	@autoreleasepool {
		NSString *nsPath = [NSString stringWithUTF8String:out_path.c_str()];
		NSURL *url = [NSURL fileURLWithPath:nsPath];
		[[NSFileManager defaultManager] removeItemAtURL:url error:nil];

		NSError *err = nil;
		AVAssetWriter *writer = [[AVAssetWriter alloc] initWithURL:url
								  fileType:AVFileTypeMPEG4
								     error:&err];
		if (!writer || err) {
			[writer release];
			return false;
		}
		NSDictionary *settings = @{
			AVVideoCodecKey : AVVideoCodecTypeH264,
			AVVideoWidthKey : @(w),
			AVVideoHeightKey : @(h),
		};
		AVAssetWriterInput *input =
			[[AVAssetWriterInput alloc] initWithMediaType:AVMediaTypeVideo
						       outputSettings:settings];
		input.expectsMediaDataInRealTime = NO;
		NSDictionary *pbAttrs = @{
			(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA),
			(id)kCVPixelBufferWidthKey : @(w),
			(id)kCVPixelBufferHeightKey : @(h),
		};
		AVAssetWriterInputPixelBufferAdaptor *adaptor =
			[[AVAssetWriterInputPixelBufferAdaptor alloc]
				   initWithAssetWriterInput:input
				sourcePixelBufferAttributes:pbAttrs];
		[writer addInput:input];
		if (![writer startWriting]) {
			[adaptor release];
			[input release];
			[writer release];
			return false;
		}
		[writer startSessionAtSourceTime:kCMTimeZero];

		const uint8_t palette[3][3] = {{220, 30, 30}, {30, 220, 30}, {30, 30, 220}};
		for (int i = 0; i < n_frames; ++i) {
			while (!input.readyForMoreMediaData)
				::usleep(1000);
			CVPixelBufferRef pb = nullptr;
			if (CVPixelBufferCreate(kCFAllocatorDefault, w, h,
			                        kCVPixelFormatType_32BGRA, nullptr,
			                        &pb) != kCVReturnSuccess ||
			    !pb) {
				[adaptor release];
				[input release];
				[writer release];
				return false;
			}
			CVPixelBufferLockBaseAddress(pb, 0);
			uint8_t *base = static_cast<uint8_t *>(CVPixelBufferGetBaseAddress(pb));
			const size_t stride = CVPixelBufferGetBytesPerRow(pb);
			const int sec = std::min(i / fps, 2);
			for (uint32_t y = 0u; y < h; ++y) {
				uint8_t *row = base + y * stride;
				for (uint32_t x = 0u; x < w; ++x) {
					row[x * 4u + 0u] = palette[sec][2]; /* B */
					row[x * 4u + 1u] = palette[sec][1]; /* G */
					row[x * 4u + 2u] = palette[sec][0]; /* R */
					row[x * 4u + 3u] = 255u;
				}
			}
			CVPixelBufferUnlockBaseAddress(pb, 0);
			const CMTime pts = CMTimeMake(i, fps);
			const BOOL ok = [adaptor appendPixelBuffer:pb withPresentationTime:pts];
			CVPixelBufferRelease(pb);
			if (!ok) {
				[adaptor release];
				[input release];
				[writer release];
				return false;
			}
		}
		[input markAsFinished];
		dispatch_semaphore_t sem = dispatch_semaphore_create(0);
		[writer finishWritingWithCompletionHandler:^{ dispatch_semaphore_signal(sem); }];
		dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
		dispatch_release(sem);
		const BOOL done = (writer.status == AVAssetWriterStatusCompleted);
		[adaptor release];
		[input release];
		[writer release];
		return done == YES;
	}
}

bool write_synthetic_gif(const fs::path &out_path, uint32_t w, uint32_t h, int n_frames,
                         double delay_sec)
{
	@autoreleasepool {
		NSURL *url =
			[NSURL fileURLWithPath:[NSString stringWithUTF8String:out_path.c_str()]];
		CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
			(__bridge CFURLRef)url, CFSTR("com.compuserve.gif"),
			static_cast<size_t>(n_frames), nullptr);
		if (!dst)
			return false;
		NSDictionary *fileProps = @{
			(id)
			kCGImagePropertyGIFDictionary : @{(id)kCGImagePropertyGIFLoopCount : @0},
		};
		CGImageDestinationSetProperties(dst, (__bridge CFDictionaryRef)fileProps);
		CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
		for (int i = 0; i < n_frames; ++i) {
			std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 4u, 255u);
			const uint8_t r = static_cast<uint8_t>((i * 60) % 256);
			const uint8_t g = static_cast<uint8_t>((255 - i * 40) % 256);
			const uint8_t b = static_cast<uint8_t>((i * 90 + 30) % 256);
			for (size_t p = 0u; p < static_cast<size_t>(w) * h; ++p) {
				buf[p * 4u + 0u] = r;
				buf[p * 4u + 1u] = g;
				buf[p * 4u + 2u] = b;
				buf[p * 4u + 3u] = 255u;
			}
			CGContextRef ctx = CGBitmapContextCreate(
				buf.data(), w, h, 8u, static_cast<size_t>(w) * 4u, cs,
				static_cast<uint32_t>(kCGImageAlphaNoneSkipLast) |
					static_cast<uint32_t>(kCGBitmapByteOrder32Big));
			CGImageRef img = CGBitmapContextCreateImage(ctx);
			NSDictionary *frameProps = @{
				(id)kCGImagePropertyGIFDictionary : @{
					(id)kCGImagePropertyGIFDelayTime : @(delay_sec),
					(id)kCGImagePropertyGIFUnclampedDelayTime : @(delay_sec),
				},
			};
			CGImageDestinationAddImage(dst, img, (__bridge CFDictionaryRef)frameProps);
			CGImageRelease(img);
			CGContextRelease(ctx);
		}
		CGColorSpaceRelease(cs);
		const bool ok = CGImageDestinationFinalize(dst);
		CFRelease(dst);
		return ok;
	}
}

/* ---- Minimal safetensors writer & HF VLM checkpoint builders ---- */

struct SfT {
	std::string name;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

uint16_t f32_to_bf16(float f)
{
	uint32_t u = 0u;
	std::memcpy(&u, &f, 4u);
	return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void add_bf16(std::vector<SfT> &ts, const std::string &name, std::vector<uint64_t> shape,
              const std::vector<float> &vals)
{
	SfT t;
	t.name = name;
	t.shape = std::move(shape);
	t.bytes.resize(vals.size() * 2u);
	for (size_t i = 0u; i < vals.size(); ++i) {
		const uint16_t b = f32_to_bf16(vals[i]);
		std::memcpy(t.bytes.data() + i * 2u, &b, 2u);
	}
	ts.push_back(std::move(t));
}

void write_sf(const fs::path &path, const std::vector<SfT> &ts)
{
	JsonValue hdr = JsonValue::make_object();
	uint64_t off = 0u;
	for (const SfT &t : ts) {
		JsonValue entry = JsonValue::make_object();
		entry["dtype"] = "BF16";
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : t.shape)
			sh.push_back(static_cast<int64_t>(d));
		entry["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(static_cast<int64_t>(off));
		off += t.bytes.size();
		offs.push_back(static_cast<int64_t>(off));
		entry["data_offsets"] = std::move(offs);
		hdr[t.name] = std::move(entry);
	}
	std::string hstr = json_stringify(hdr);
	while (hstr.size() % 8u != 0u)
		hstr.push_back(' ');
	const uint64_t hlen = hstr.size();
	fs::create_directories(path.parent_path());
	std::ofstream ofs(path, std::ios::binary);
	ofs.write(reinterpret_cast<const char *>(&hlen), 8);
	ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const SfT &t : ts)
		ofs.write(reinterpret_cast<const char *>(t.bytes.data()),
		          static_cast<std::streamsize>(t.bytes.size()));
}

void write_byte_bpe_tokenizer(const fs::path &dir, const std::vector<std::string> &specials,
                              const std::string &chat_template = "")
{
	JsonValue vocab = JsonValue::make_object();
	int64_t id = 0;
	for (int ch = 32; ch < 127; ++ch) {
		std::string s = (ch == ' ') ? std::string("\xC4\xA0")
		                            : std::string(1u, static_cast<char>(ch));
		vocab[s] = id++;
	}
	vocab["\xC4\x8A"] = id++; /* newline */
	JsonValue add_arr = JsonValue::make_array();
	for (const std::string &sp : specials) {
		vocab[sp] = id;
		JsonValue a = JsonValue::make_object();
		a["id"] = id++;
		a["content"] = sp;
		a["special"] = true;
		add_arr.push_back(std::move(a));
	}
	JsonValue m = JsonValue::make_object();
	m["type"] = "BPE";
	m["vocab"] = std::move(vocab);
	m["merges"] = JsonValue::make_array();
	JsonValue pre = JsonValue::make_object();
	pre["type"] = "ByteLevel";
	pre["add_prefix_space"] = false;
	JsonValue dec = JsonValue::make_object();
	dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["version"] = "1.0";
	tj["added_tokens"] = std::move(add_arr);
	tj["pre_tokenizer"] = std::move(pre);
	tj["decoder"] = std::move(dec);
	tj["model"] = std::move(m);
	write_text(dir / "tokenizer.json", json_stringify(tj));
	write_text(dir / "tokenizer_config.json", R"({"bos_token":null,"eos_token":"<|im_end|>"})");
	if (!chat_template.empty())
		write_text(dir / "chat_template.jinja", chat_template);
}

/* Tiny embedded Qwen3-VL HF checkpoint (native temporal video support: temporal_patch_size=2). */
void create_qwen3vl_dir(const fs::path &dir)
{
	constexpr uint32_t D = 32u, FF = 64u, NH = 2u, NKV = 2u, HD = 16u;
	constexpr uint32_t VD = 16u, VI = 32u, VNH = 2u, VP = 4u, VT = 2u, VM = 2u;
	const std::vector<std::string> specials = {
		"<|im_start|>",  "<|im_end|>",    "<|vision_start|>",
		"<|image_pad|>", "<|video_pad|>", "<|vision_end|>",
	};
	const uint32_t V = 96u + static_cast<uint32_t>(specials.size());
	const int32_t eos_id = 96 + 1;
	const int32_t vs_id = 96 + 2;
	const int32_t img_id = 96 + 3;
	const int32_t vid_id = 96 + 4;
	const int32_t ve_id = 96 + 5;

	const std::string tpl =
		"{%- for message in messages -%}"
		"<|im_start|>{{ message.role }}\n"
		"{%- if message.content is string -%}{{ message.content }}"
		"{%- else -%}"
		"{%- for item in message.content -%}"
		"{%- if item.type == 'image' -%}<|vision_start|><|image_pad|><|vision_end|>"
		"{%- elif item.type == 'video' -%}<|vision_start|><|video_pad|><|vision_end|>"
		"{%- elif item.type == 'text' -%}{{ item.text }}"
		"{%- endif -%}"
		"{%- endfor -%}"
		"{%- endif -%}<|im_end|>\n"
		"{%- endfor -%}<|im_start|>assistant\n";
	write_byte_bpe_tokenizer(dir, specials, tpl);

	write_text(
		dir / "config.json",
		std::string(R"({"model_type":"qwen3_vl","vocab_size":)") + std::to_string(V) +
			R"(,"eos_token_id":)" + std::to_string(eos_id) + R"(,"image_token_id":)" +
			std::to_string(img_id) + R"(,"video_token_id":)" + std::to_string(vid_id) +
			R"(,"vision_start_token_id":)" + std::to_string(vs_id) +
			R"(,"vision_end_token_id":)" + std::to_string(ve_id) +
			R"(,"text_config":{"model_type":"qwen3","vocab_size":)" +
			std::to_string(V) +
			R"(,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,)"
			R"("num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"rms_norm_eps":1e-6,)"
			R"("rope_theta":10000.0,"rope_scaling":{"mrope_section":[2,3,3],"mrope_interleaved":true}},)"
			R"("vision_config":{"model_type":"qwen3_vl_vision","depth":1,"hidden_size":16,"intermediate_size":32,"num_heads":2,)"
			R"("patch_size":4,"temporal_patch_size":2,"spatial_merge_size":2,"num_position_embeddings":16,)"
			R"("out_hidden_size":32,"deepstack_visual_indexes":[]}})");
	write_text(
		dir / "processor_config.json",
		R"({"image_processor":{"min_pixels":64,"max_pixels":1024,"patch_size":4,"merge_size":2,"temporal_patch_size":2},)"
		R"("video_processor":{"min_pixels":64,"max_pixels":2048,"patch_size":4,"merge_size":2,"temporal_patch_size":2}})");

	std::vector<SfT> ts;
	auto z = [](size_t n) { return std::vector<float>(n, 0.0f); };
	auto o = [](size_t n) { return std::vector<float>(n, 1.0f); };
	/* Bias lm_head toward ASCII 'o' (id = 'o' - 32 = 79) so decode emits a deterministic token. */
	std::vector<float> head(static_cast<size_t>(V) * D, 0.0f);
	head[static_cast<size_t>('o' - 32) * D] = 2.0f;
	std::vector<float> emb(static_cast<size_t>(V) * D, 0.01f);
	add_bf16(ts, "model.language_model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "lm_head.weight", {V, D}, head);
	add_bf16(ts, "model.language_model.norm.weight", {D}, o(D));
	add_bf16(ts, "model.language_model.layers.0.input_layernorm.weight", {D}, o(D));
	add_bf16(ts, "model.language_model.layers.0.post_attention_layernorm.weight", {D}, o(D));
	add_bf16(ts, "model.language_model.layers.0.self_attn.q_norm.weight", {HD}, o(HD));
	add_bf16(ts, "model.language_model.layers.0.self_attn.k_norm.weight", {HD}, o(HD));
	add_bf16(ts, "model.language_model.layers.0.self_attn.q_proj.weight", {NH * HD, D},
	         z(NH * HD * D));
	add_bf16(ts, "model.language_model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
	         z(NKV * HD * D));
	add_bf16(ts, "model.language_model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
	         z(NKV * HD * D));
	add_bf16(ts, "model.language_model.layers.0.self_attn.o_proj.weight", {D, NH * HD},
	         z(D * NH * HD));
	add_bf16(ts, "model.language_model.layers.0.mlp.gate_proj.weight", {FF, D}, z(FF * D));
	add_bf16(ts, "model.language_model.layers.0.mlp.up_proj.weight", {FF, D}, z(FF * D));
	add_bf16(ts, "model.language_model.layers.0.mlp.down_proj.weight", {D, FF}, z(D * FF));

	/* Qwen3-VL ViT weights */
	const uint32_t Pdim = 3u * VT * VP * VP;
	const uint32_t m2D = VM * VM * VD;
	(void)VNH;
	add_bf16(ts, "model.visual.patch_embed.proj.weight", {VD, 3u, VT, VP, VP},
	         std::vector<float>(VD * Pdim, 0.01f));
	add_bf16(ts, "model.visual.patch_embed.proj.bias", {VD}, z(VD));
	add_bf16(ts, "model.visual.pos_embed.weight", {16u, VD}, z(16u * VD));
	add_bf16(ts, "model.visual.blocks.0.norm1.weight", {VD}, o(VD));
	add_bf16(ts, "model.visual.blocks.0.norm1.bias", {VD}, z(VD));
	add_bf16(ts, "model.visual.blocks.0.attn.qkv.weight", {3u * VD, VD}, z(3u * VD * VD));
	add_bf16(ts, "model.visual.blocks.0.attn.qkv.bias", {3u * VD}, z(3u * VD));
	add_bf16(ts, "model.visual.blocks.0.attn.proj.weight", {VD, VD}, z(VD * VD));
	add_bf16(ts, "model.visual.blocks.0.attn.proj.bias", {VD}, z(VD));
	add_bf16(ts, "model.visual.blocks.0.norm2.weight", {VD}, o(VD));
	add_bf16(ts, "model.visual.blocks.0.norm2.bias", {VD}, z(VD));
	add_bf16(ts, "model.visual.blocks.0.mlp.linear_fc1.weight", {VI, VD}, z(VI * VD));
	add_bf16(ts, "model.visual.blocks.0.mlp.linear_fc1.bias", {VI}, z(VI));
	add_bf16(ts, "model.visual.blocks.0.mlp.linear_fc2.weight", {VD, VI}, z(VD * VI));
	add_bf16(ts, "model.visual.blocks.0.mlp.linear_fc2.bias", {VD}, z(VD));
	add_bf16(ts, "model.visual.merger.norm.weight", {VD}, o(VD));
	add_bf16(ts, "model.visual.merger.norm.bias", {VD}, z(VD));
	add_bf16(ts, "model.visual.merger.linear_fc1.weight", {m2D, m2D}, z(m2D * m2D));
	add_bf16(ts, "model.visual.merger.linear_fc1.bias", {m2D}, z(m2D));
	add_bf16(ts, "model.visual.merger.linear_fc2.weight", {D, m2D}, z(D * m2D));
	add_bf16(ts, "model.visual.merger.linear_fc2.bias", {D}, z(D));
	write_sf(dir / "model.safetensors", ts);
}

/* Tiny SigLIP VLM (Gemma 3 multimodal shape: temporal_patch_size=1 -> frame expansion fallback). */
void create_siglip_vlm_dir(const fs::path &dir)
{
	constexpr uint32_t D = 32u, FF = 64u, NH = 2u, NKV = 2u, HD = 16u;
	constexpr uint32_t VD = 16u, VI = 32u, VP = 8u,
			   IMG = 16u; /* 2x2 patches = 4 visual tokens */
	const std::vector<std::string> specials = {
		"<|im_start|>",       "<|im_end|>",     "<start_of_image>",
		"<image_soft_token>", "<end_of_image>",
	};
	const uint32_t V = 96u + static_cast<uint32_t>(specials.size());
	const int32_t eos_id = 96 + 1;
	const int32_t soi_id = 96 + 2;
	const int32_t img_id = 96 + 3;
	const int32_t eoi_id = 96 + 4;

	write_byte_bpe_tokenizer(dir, specials);
	write_text(
		dir / "config.json",
		std::string(R"({"model_type":"gemma3","vocab_size":)") + std::to_string(V) +
			R"(,"eos_token_id":)" + std::to_string(eos_id) +
			R"(,"image_token_index":)" + std::to_string(img_id) +
			R"(,"vision_start_token_id":)" + std::to_string(soi_id) +
			R"(,"vision_end_token_id":)" + std::to_string(eoi_id) +
			R"(,"mm_tokens_per_image":4,)"
			R"("text_config":{"model_type":"gemma3_text","vocab_size":)" +
			std::to_string(V) +
			R"(,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":2,)"
			R"("num_key_value_heads":2,"head_dim":16,"max_position_embeddings":512,"rms_norm_eps":1e-6,)"
			R"("rope_theta":10000.0,"rope_local_base_freq":10000.0,"sliding_window":64,"sliding_window_pattern":6},)"
			R"("vision_config":{"model_type":"siglip_vision_model","num_hidden_layers":1,"hidden_size":16,)"
			R"("intermediate_size":32,"num_attention_heads":2,"patch_size":8,"image_size":16,"out_hidden_size":32}})");

	std::vector<SfT> ts;
	auto z = [](size_t n) { return std::vector<float>(n, 0.0f); };
	std::vector<float> emb(static_cast<size_t>(V) * D, 0.01f);
	add_bf16(ts, "language_model.model.embed_tokens.weight", {V, D}, emb);
	add_bf16(ts, "language_model.model.norm.weight", {D}, z(D));
	add_bf16(ts, "language_model.model.layers.0.input_layernorm.weight", {D}, z(D));
	add_bf16(ts, "language_model.model.layers.0.post_attention_layernorm.weight", {D}, z(D));
	add_bf16(ts, "language_model.model.layers.0.pre_feedforward_layernorm.weight", {D}, z(D));
	add_bf16(ts, "language_model.model.layers.0.post_feedforward_layernorm.weight", {D}, z(D));
	add_bf16(ts, "language_model.model.layers.0.self_attn.q_norm.weight", {HD}, z(HD));
	add_bf16(ts, "language_model.model.layers.0.self_attn.k_norm.weight", {HD}, z(HD));
	add_bf16(ts, "language_model.model.layers.0.self_attn.q_proj.weight", {NH * HD, D},
	         z(NH * HD * D));
	add_bf16(ts, "language_model.model.layers.0.self_attn.k_proj.weight", {NKV * HD, D},
	         z(NKV * HD * D));
	add_bf16(ts, "language_model.model.layers.0.self_attn.v_proj.weight", {NKV * HD, D},
	         z(NKV * HD * D));
	add_bf16(ts, "language_model.model.layers.0.self_attn.o_proj.weight", {D, NH * HD},
	         z(D * NH * HD));
	add_bf16(ts, "language_model.model.layers.0.mlp.gate_proj.weight", {FF, D}, z(FF * D));
	add_bf16(ts, "language_model.model.layers.0.mlp.up_proj.weight", {FF, D}, z(FF * D));
	add_bf16(ts, "language_model.model.layers.0.mlp.down_proj.weight", {D, FF}, z(D * FF));

	const uint32_t Pdim = 3u * VP * VP;
	(void)IMG;
	add_bf16(ts, "vision_tower.vision_model.embeddings.patch_embedding.weight",
	         {VD, 3u, VP, VP}, std::vector<float>(VD * Pdim, 0.01f));
	add_bf16(ts, "vision_tower.vision_model.embeddings.patch_embedding.bias", {VD}, z(VD));
	add_bf16(ts, "vision_tower.vision_model.embeddings.position_embedding.weight", {4u, VD},
	         z(4u * VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.layer_norm1.weight", {VD},
	         std::vector<float>(VD, 1.0f));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.layer_norm1.bias", {VD}, z(VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight", {VD, VD},
	         z(VD * VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.bias", {VD},
	         z(VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.weight", {VD, VD},
	         z(VD * VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.k_proj.bias", {VD},
	         z(VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.weight", {VD, VD},
	         z(VD * VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.v_proj.bias", {VD},
	         z(VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight",
	         {VD, VD}, z(VD * VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.bias", {VD},
	         z(VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.layer_norm2.weight", {VD},
	         std::vector<float>(VD, 1.0f));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.layer_norm2.bias", {VD}, z(VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight", {VI, VD},
	         z(VI * VD));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.mlp.fc1.bias", {VI}, z(VI));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.mlp.fc2.weight", {VD, VI},
	         z(VD * VI));
	add_bf16(ts, "vision_tower.vision_model.encoder.layers.0.mlp.fc2.bias", {VD}, z(VD));
	add_bf16(ts, "vision_tower.vision_model.post_layernorm.weight", {VD},
	         std::vector<float>(VD, 1.0f));
	add_bf16(ts, "vision_tower.vision_model.post_layernorm.bias", {VD}, z(VD));
	add_bf16(ts, "multi_modal_projector.mm_soft_emb_norm.weight", {VD}, z(VD));
	add_bf16(ts, "multi_modal_projector.mm_input_projection_weight", {VD, D}, z(VD * D));
	write_sf(dir / "model.safetensors", ts);
}

/* ---- Minimal loopback HTTP helpers ---- */

std::string http_request(uint16_t port, const std::string &raw)
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return {};
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return {};
	}
	size_t off = 0u;
	while (off < raw.size()) {
		ssize_t n = ::send(fd, raw.data() + off, raw.size() - off, 0);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}
	std::string resp;
	char buf[4096];
	for (;;) {
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		resp.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return resp;
}

std::string http_get(uint16_t port, const std::string &path)
{
	return http_request(
		port, "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
}

std::string http_post(uint16_t port, const std::string &path, const std::string &body)
{
	return http_request(
		port, "POST " + path +
			      " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
			      "Content-Length: " +
			      std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
}

bool is_status(const std::string &resp, int code)
{
	return resp.rfind("HTTP/1.1 " + std::to_string(code) + " ", 0u) == 0u;
}

std::string http_body(const std::string &resp)
{
	const size_t p = resp.find("\r\n\r\n");
	return (p == std::string::npos) ? std::string() : resp.substr(p + 4u);
}

JsonValue parse_body(const std::string &resp)
{
	JsonValue v;
	json_parse(http_body(resp), v, nullptr);
	return v;
}

ServerOptions make_cpu_server_opts(const fs::path &model_dir, const std::string &alias)
{
	ServerOptions so;
	so.host = "127.0.0.1";
	so.port = 0u;
	so.model_alias = alias;
	so.engine.model_path = model_dir.string();
	so.engine.mode = ExecMode::SingleCpu;
	so.engine.vision_gpu = VisionGpuChoice::Cpu;
	so.engine.context_len = 512u;
	so.engine.kv_pool_tokens = 512u;
	so.engine.max_tokens = 4u;
	so.engine.prefix_cache_slots = 2u;
	so.engine.max_video_frames = 8u;
	so.engine.video_fps = 1.0;
	return so;
}

void test_qwen3vl_http_video(const fs::path &model_dir, const std::string &mp4_uri,
                             const std::string &gif_uri)
{
	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(make_cpu_server_opts(model_dir, "qwen-vid"), &err) == 0);
	CHECK_MSG(srv.wait_ready(30000u, &err) == 0, err);
	if (g_fails > 0)
		return;
	const uint16_t port = srv.bound_port();

	/* /v1/models advertises "video": true alongside "vision": true. */
	{
		const std::string r = http_get(port, "/v1/models");
		CHECK_MSG(is_status(r, 200), r);
		const JsonValue j = parse_body(r);
		const JsonValue *data = j.find("data");
		REQUIRE(data && data->is_array() && !data->as_array().empty());
		const JsonValue &m = data->as_array()[0];
		const JsonValue *vis = m.find("vision");
		const JsonValue *vid = m.find("video");
		CHECK(vis && vis->is_bool() && vis->as_bool());
		CHECK(vid && vid->is_bool() && vid->as_bool());
	}

	/* Text-only baseline token count. */
	int64_t base_tokens = 0;
	{
		const std::string body = R"({"model":"qwen-vid","max_tokens":2,"temperature":0,)"
					 R"("messages":[{"role":"user","content":"describe"}]})";
		const std::string r = http_post(port, "/v1/chat/completions", body);
		REQUIRE(is_status(r, 200));
		JsonValue j = parse_body(r);
		base_tokens = j["usage"]["prompt_tokens"].as_int(0);
		REQUIRE(base_tokens > 0);
	}

	/* /v1/chat/completions: video_url object form with fps, max_frames, detail. */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":[)"
			R"({"type":"video_url","video_url":{"url":")" +
			mp4_uri +
			R"(","fps":1.0,"max_frames":4,"detail":"low"}},)"
			R"({"type":"text","text":"describe"}]}]})";
		const std::string r = http_post(port, "/v1/chat/completions", body);
		CHECK_MSG(is_status(r, 200), http_body(r));
		JsonValue j = parse_body(r);
		CHECK(j["usage"]["prompt_tokens"].as_int(0) > base_tokens);
	}

	/* /v1/chat/completions: bare string video_url form with animated GIF. */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":[)"
			R"({"type":"video_url","video_url":")" +
			gif_uri +
			R"("},)"
			R"({"type":"text","text":"describe"}]}]})";
		const std::string r = http_post(port, "/v1/chat/completions", body);
		CHECK_MSG(is_status(r, 200), http_body(r));
	}

	/* /v1/responses: input_video (MP4 + GIF). */
	for (const std::string &uri : {mp4_uri, gif_uri}) {
		const std::string body =
			R"({"model":"qwen-vid","max_output_tokens":2,"temperature":0,"input":[{"role":"user","content":[)"
			R"({"type":"input_video","video_url":")" +
			uri +
			R"(","fps":1.0,"max_frames":4},)"
			R"({"type":"input_text","text":"describe"}]}]})";
		const std::string r = http_post(port, "/v1/responses", body);
		CHECK_MSG(is_status(r, 200), http_body(r));
	}

	/* Error cases -> 400. */
	/* 1. video_url in system message */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_tokens":2,"messages":[{"role":"system","content":[)"
			R"({"type":"video_url","video_url":{"url":")" +
			mp4_uri +
			R"("}}]},)"
			R"({"role":"user","content":"hi"}]})";
		CHECK_MSG(is_status(http_post(port, "/v1/chat/completions", body), 400),
		          "system video_url");
	}
	/* 2. input_video in system message */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_output_tokens":2,"input":[{"role":"system","content":[)"
			R"({"type":"input_video","video_url":")" +
			mp4_uri +
			R"("}]},)"
			R"({"role":"user","content":"hi"}]})";
		CHECK_MSG(is_status(http_post(port, "/v1/responses", body), 400),
		          "system input_video");
	}
	/* 3. invalid fps (0 and 99) */
	for (const char *bad_fps : {"0", "99"}) {
		const std::string body =
			std::string(
				R"({"model":"qwen-vid","max_tokens":2,"messages":[{"role":"user","content":[)") +
			R"({"type":"video_url","video_url":{"url":")" + mp4_uri + R"(","fps":)" +
			bad_fps + R"(}}]}]})";
		CHECK_MSG(is_status(http_post(port, "/v1/chat/completions", body), 400),
		          std::string("bad fps ") + bad_fps);
	}
	/* 4. max_frames > server cap (server cap = 8) */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_tokens":2,"messages":[{"role":"user","content":[)"
			R"({"type":"video_url","video_url":{"url":")" +
			mp4_uri + R"(","max_frames":99}}]}]})";
		CHECK_MSG(is_status(http_post(port, "/v1/chat/completions", body), 400),
		          "excess max_frames");
	}
	/* 5. remote http:// URL rejected when --allow-image-urls is off */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_tokens":2,"messages":[{"role":"user","content":[)"
			R"({"type":"video_url","video_url":{"url":"http://127.0.0.1/clip.mp4"}}]}]})";
		CHECK_MSG(is_status(http_post(port, "/v1/chat/completions", body), 400),
		          "remote url off");
	}
	/* 6. assistant-role video_url rejected before decode with role error */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_tokens":2,"messages":[{"role":"assistant","content":[)"
			R"({"type":"video_url","video_url":{"url":"data:video/mp4;base64,NOT_VALID_VIDEO"}}]},)"
			R"({"role":"user","content":"hi"}]})";
		const std::string r = http_post(port, "/v1/chat/completions", body);
		CHECK_MSG(is_status(r, 400), http_body(r));
		CHECK_MSG(http_body(r).find("only user messages can contain videos") !=
		                  std::string::npos,
		          http_body(r));
	}
	/* 7. assistant-role input_video on /v1/responses rejected with role error (not missing-vision error) */
	{
		const std::string body =
			R"({"model":"qwen-vid","max_output_tokens":2,"input":[{"role":"assistant","content":[)"
			R"({"type":"input_video","video_url":")" +
			mp4_uri +
			R"("}]},)"
			R"({"role":"user","content":"hi"}]})";
		const std::string r = http_post(port, "/v1/responses", body);
		CHECK_MSG(is_status(r, 400), http_body(r));
		CHECK_MSG(http_body(r).find("assistant messages cannot contain input_video") !=
		                  std::string::npos,
		          http_body(r));
		CHECK_MSG(http_body(r).find("vision-capable") == std::string::npos, http_body(r));
	}

	srv.stop();
}

void test_siglip_frame_expansion(const fs::path &siglip_dir, const std::string &gif_uri)
{
	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(make_cpu_server_opts(siglip_dir, "siglip-vid"), &err) == 0);
	CHECK_MSG(srv.wait_ready(30000u, &err) == 0, err);
	if (g_fails > 0)
		return;
	const uint16_t port = srv.bound_port();

	const std::string body =
		R"({"model":"siglip-vid","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":[)"
		R"({"type":"video_url","video_url":{"url":")" +
		gif_uri +
		R"(","fps":1.0,"max_frames":3}},)"
		R"({"type":"text","text":"describe"}]}]})";
	const std::string r = http_post(port, "/v1/chat/completions", body);
	CHECK_MSG(is_status(r, 200), http_body(r));

	/* Remaining-slot clamping & fail-fast on non-native video expansion (kMaxRequestImages = 32):
	 * 31 single-frame GIFs leave 1 slot -> unspecified max_frames clamps to 1 and succeeds;
	 * 32 images + 1 video fails fast before decode; explicit max_frames > remaining fails fast. */
	auto build_gif_img_parts = [&](size_t count) {
		std::string s;
		for (size_t i = 0u; i < count; ++i) {
			if (i > 0u)
				s += ",";
			s += R"({"type":"image_url","image_url":{"url":")" + gif_uri + R"("}})";
		}
		return s;
	};
	{
		const std::string b =
			R"({"model":"siglip-vid","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":[)" +
			build_gif_img_parts(31u) + R"(,{"type":"video_url","video_url":{"url":")" +
			gif_uri +
			R"("}},)"
			R"({"type":"text","text":"describe"}]}]})";
		const std::string r31 = http_post(port, "/v1/chat/completions", b);
		CHECK_MSG(is_status(r31, 200), http_body(r31));
	}
	{
		const std::string b =
			R"({"model":"siglip-vid","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":[)" +
			build_gif_img_parts(32u) +
			R"(,{"type":"video_url","video_url":{"url":"data:video/mp4;base64,NOT_DECODED"}}]}]})";
		const std::string r32 = http_post(port, "/v1/chat/completions", b);
		CHECK_MSG(is_status(r32, 400), http_body(r32));
		CHECK_MSG(http_body(r32).find("too many images/frames") != std::string::npos,
		          http_body(r32));
	}
	{
		const std::string b =
			R"({"model":"siglip-vid","max_tokens":2,"temperature":0,"messages":[{"role":"user","content":[)" +
			build_gif_img_parts(30u) +
			R"(,{"type":"video_url","video_url":{"url":"data:video/mp4;base64,NOT_DECODED","max_frames":4}}]}]})";
		const std::string r30 = http_post(port, "/v1/chat/completions", b);
		CHECK_MSG(is_status(r30, 400), http_body(r30));
		CHECK_MSG(http_body(r30).find("too many images/frames") != std::string::npos,
		          http_body(r30));
	}

	srv.stop();
}

void test_text_only_rejects_video(const fs::path &text_dir, const std::string &mp4_uri)
{
	CinderServer srv;
	std::string err;
	ServerOptions so = make_cpu_server_opts(text_dir, "text-only");
	so.engine.vision_gpu = VisionGpuChoice::Disabled;
	REQUIRE(srv.start(so, &err) == 0);
	CHECK_MSG(srv.wait_ready(30000u, &err) == 0, err);
	if (g_fails > 0)
		return;
	const uint16_t port = srv.bound_port();

	JsonValue mj = parse_body(http_get(port, "/v1/models"));
	const JsonValue *mdata = mj.find("data");
	REQUIRE(mdata && mdata->is_array() && !mdata->as_array().empty());
	const JsonValue *mvid = mdata->as_array()[0].find("video");
	CHECK(mvid && mvid->is_bool() && !mvid->as_bool());

	const std::string chat =
		R"({"model":"text-only","max_tokens":2,"messages":[{"role":"user","content":[)"
		R"({"type":"video_url","video_url":{"url":")" +
		mp4_uri + R"("}}]}]})";
	CHECK_MSG(is_status(http_post(port, "/v1/chat/completions", chat), 400),
	          "text-only video_url");

	const std::string resp =
		R"({"model":"text-only","max_output_tokens":2,"input":[{"role":"user","content":[)"
		R"({"type":"input_video","video_url":")" +
		mp4_uri + R"("}]}]})";
	CHECK_MSG(is_status(http_post(port, "/v1/responses", resp), 400), "text-only input_video");

	srv.stop();
}

void test_cli_chat_and_router_video(const fs::path &root, const fs::path &mp4_path,
                                    const fs::path &model_dir)
{
	/* Engine CLI flags */
	{
		EngineOptions eo;
		cli::EngineCliState st;
		const char *argv[] = {"prog", "--video-fps",       "2.5",     "--max-video-frames",
		                      "16",   "--max-video-bytes", "33554432"};
		int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
		for (int i = 1; i < argc; ++i)
			CHECK(cli::try_parse_engine_flag(argc, const_cast<char **>(argv), i, eo,
			                                 st) == 1);
		CHECK(std::fabs(eo.video_fps - 2.5) < 1e-9);
		CHECK(eo.max_video_frames == 16u);
		CHECK(eo.max_video_bytes == 33554432u);
	}

	/* cinder chat --video parsing, data URI encoding, and JSON payload */
	{
		cli::ChatOptions opts;
		std::string err;
		CHECK(cli::parse_chat_args(
			      {"my-model", "--video", mp4_path.string(), "--prompt", "hi"}, opts,
			      err) == 0);
		CHECK(opts.videos.size() == 1u && opts.videos[0] == mp4_path.string());

		std::string uri;
		CHECK(cli::encode_video_file_as_data_uri(mp4_path.string(), uri, err) == 0);
		CHECK(uri.rfind("data:video/mp4;base64,", 0u) == 0u);

		/* Reject still-image / document magic bytes even when misnamed .mp4 */
		{
			std::string bad_uri;
			const fs::path fake_png = root / "not_a_video.mp4";
			const std::string png_hdr("\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR", 16u);
			write_text(fake_png, png_hdr);
			CHECK(cli::encode_video_file_as_data_uri(fake_png.string(), bad_uri, err) ==
			      -EINVAL);

			const fs::path fake_heic = root / "photo_as_mp4.mp4";
			const std::string heic_hdr("\x00\x00\x00\x18"
			                           "ftypheic\x00\x00\x00\x00mif1",
			                           20u);
			write_text(fake_heic, heic_hdr);
			CHECK(cli::encode_video_file_as_data_uri(fake_heic.string(), bad_uri,
			                                         err) == -EINVAL);
		}

		std::vector<cli::ChatMessage> hist;
		hist.push_back(cli::ChatMessage{"user", "what happens?", {}, {uri}});
		const std::string body = cli::build_chat_request_json("my-model", opts, "", hist);
		JsonValue j;
		CHECK(json_parse(body, j, nullptr) == 0);
		const JsonValue &part0 = j["messages"].as_array()[0]["content"].as_array()[0];
		CHECK(part0.find("type") && part0.find("type")->as_string() == "video_url");
		CHECK(part0.find("video_url") &&
		      part0.find("video_url")->find("url")->as_string() == uri);
	}

	/* router.toml video keys + reserved extra_args rejection + child argv forwarding */
	{
		const fs::path cfg_path = root / "router.toml";
		write_text(cfg_path,
		           "[router]\ndiscover_cache = false\n\n[[models]]\nid = \"vlm\"\n"
		           "model = \"" +
		                   model_dir.string() +
		                   "\"\nmode = \"single-cpu\"\n"
		                   "video_fps = 2.0\nmax_video_frames = 24\nmax_video_bytes = "
		                   "16777216\n");
		cli::RouterConfig rc;
		std::string err;
		CHECK_MSG(cli::load_router_config(cfg_path.string(), "", false, rc, &err) == 0,
		          err);
		REQUIRE(rc.models.size() == 1u);
		CHECK(rc.models[0].video_fps && std::fabs(*rc.models[0].video_fps - 2.0) < 1e-9);
		CHECK(rc.models[0].max_video_frames && *rc.models[0].max_video_frames == 24u);
		CHECK(rc.models[0].max_video_bytes && *rc.models[0].max_video_bytes == 16777216u);

		FitPlan plan;
		plan.chosen_mode = FitExecMode::SingleCpu;
		const std::vector<std::string> argv =
			cli::build_child_serve_args(rc.models[0], plan, "/tmp/cinder_port_unused");
		auto has_pair = [&](const std::string &k, const std::string &v) {
			for (size_t i = 0u; i + 1u < argv.size(); ++i)
				if (argv[i] == k && argv[i + 1u] == v)
					return true;
			return false;
		};
		CHECK(has_pair("--video-fps", "2"));
		CHECK(has_pair("--max-video-frames", "24"));
		CHECK(has_pair("--max-video-bytes", "16777216"));

		/* extra_args must reject --video-fps */
		const fs::path bad_cfg = root / "router_bad.toml";
		write_text(bad_cfg, "[router]\ndiscover_cache = false\n\n[[models]]\nid = \"vlm\"\n"
		                    "model = \"" +
		                            model_dir.string() +
		                            "\"\nextra_args = [\"--video-fps\", \"2\"]\n");
		cli::RouterConfig bad_rc;
		CHECK(cli::load_router_config(bad_cfg.string(), "", false, bad_rc, &err) != 0);

		/* Dynamic router HTTP body cap scales above 128 MiB for max_video_bytes > 96 MiB and updates on reload. */
		{
			cli::RouterServerOptions rso;
			rso.config.host = "127.0.0.1";
			rso.config.port = 0u;
			rso.config.discover_cache = false;
			rso.enable_daemon_telemetry = false;
			cli::RouterModelConfig rm;
			rm.id = "vlm-big";
			rm.model = model_dir.string();
			rm.model_path = model_dir.string();
			rm.mode = FitExecMode::SingleCpu;
			rm.mode_auto = false;
			rm.max_video_bytes = 256ull * 1024ull * 1024ull;
			rso.config.models.push_back(rm);

			cli::ChildProcessOps mock_ops;
			mock_ops.spawn_and_wait_ready = [](const cli::RouterModelConfig &,
			                                   const FitPlan &, const std::string &,
			                                   uint16_t &, pid_t &,
			                                   std::string &) { return -ENOTSUP; };
			mock_ops.stop_and_reap = [](pid_t) {};
			mock_ops.is_alive = [](pid_t) { return false; };
			mock_ops.probe_hardware = []() {
				HardwareProfile hw;
				hw.host_ram_bytes = 16ull * 1024ull * 1024ull * 1024ull;
				return hw;
			};
			mock_ops.inspect_model = [](const std::string &p, KvCacheType k,
			                            KvCacheType v, ModelFootprint &fp,
			                            std::string *e) {
				return inspect_model_footprint(p, k, v, fp, e);
			};

			cli::CinderRouterServer router(cli::InstallPaths{}, rso, mock_ops);
			std::string rerr;
			REQUIRE(router.start(&rerr) == 0);
			const size_t expected_256m =
				(((256ull * 1024ull * 1024ull) + 2ull) / 3ull) * 4ull +
				4ull * 1024ull * 1024ull;
			CHECK(router.max_request_body_bytes() == expected_256m);
			CHECK(router.max_request_body_bytes() > 128u * 1024u * 1024u);

			/* Reload with smaller max_video_bytes shrinks back down to the 128 MiB floor. */
			cli::RouterConfig smaller = rso.config;
			smaller.models[0].max_video_bytes = 64ull * 1024ull * 1024ull;
			CHECK_MSG(router.reload_config(smaller, &rerr) == 0, rerr);
			CHECK(router.max_request_body_bytes() == 128u * 1024u * 1024u);

			/* Disk-backed reload_config(&rerr) (used by POST /v1/router/reload and SIGHUP) also updates the cap. */
			const fs::path dyn_cfg = root / "router_dyn.toml";
			write_text(
				dyn_cfg,
				"[router]\ndiscover_cache = false\n\n[[models]]\nid = \"vlm-big\"\n"
				"model = \"" +
					model_dir.string() +
					"\"\nmode = \"single-cpu\"\n"
					"max_video_bytes = 268435456\n");
			cli::RouterConfig with_path = smaller;
			with_path.config_path = dyn_cfg.string();
			CHECK_MSG(router.reload_config(with_path, &rerr) == 0, rerr);
			CHECK(router.max_request_body_bytes() == 128u * 1024u * 1024u);
			CHECK_MSG(router.reload_config(&rerr) == 0, rerr);
			CHECK(router.max_request_body_bytes() == expected_256m);

			write_text(
				dyn_cfg,
				"[router]\ndiscover_cache = false\n\n[[models]]\nid = \"vlm-big\"\n"
				"model = \"" +
					model_dir.string() +
					"\"\nmode = \"single-cpu\"\n"
					"max_video_bytes = 67108864\n");
			CHECK_MSG(router.reload_config(&rerr) == 0, rerr);
			CHECK(router.max_request_body_bytes() == 128u * 1024u * 1024u);
			router.stop();
		}
	}
}

} /* namespace */

int main()
{
	TempDir td("all");
	const fs::path mp4_path = td.path / "clip.mp4";
	const fs::path gif_path = td.path / "anim.gif";
	const fs::path qwen_dir = td.path / "qwen3vl";
	const fs::path siglip_dir = td.path / "siglip";
	const fs::path text_dir = td.path / "text";

	if (!write_synthetic_mp4(mp4_path, 64u, 48u, 10, 30)) {
		std::fprintf(stderr, "FAIL: write_synthetic_mp4 failed\n");
		return 1;
	}
	if (!write_synthetic_gif(gif_path, 32u, 32u, 6, 0.5)) {
		std::fprintf(stderr, "FAIL: write_synthetic_gif failed\n");
		return 1;
	}
	create_qwen3vl_dir(qwen_dir);
	create_siglip_vlm_dir(siglip_dir);
	if (!scripted_synth::create_scripted_qwen3_dir(text_dir, {"o", "k"}, {})) {
		std::fprintf(stderr, "FAIL: create_scripted_qwen3_dir failed\n");
		return 1;
	}

	const std::string mp4_bytes = slurp(mp4_path);
	const std::string gif_bytes = slurp(gif_path);
	const std::string mp4_uri =
		"data:video/mp4;base64," +
		b64_encode(reinterpret_cast<const uint8_t *>(mp4_bytes.data()), mp4_bytes.size());
	const std::string gif_uri =
		"data:image/gif;base64," +
		b64_encode(reinterpret_cast<const uint8_t *>(gif_bytes.data()), gif_bytes.size());

	test_qwen3vl_http_video(qwen_dir, mp4_uri, gif_uri);
	test_siglip_frame_expansion(siglip_dir, gif_uri);
	test_text_only_rejects_video(text_dir, mp4_uri);
	test_cli_chat_and_router_video(td.path, mp4_path, qwen_dir);

	if (g_fails > 0) {
		std::fprintf(stderr, "test_engine_video_server: %d failure(s)\n", g_fails);
		return 1;
	}
	std::printf("[PASS] test_engine_video_server: /v1/models video, chat video_url, responses "
	            "input_video, "
	            "SigLIP expansion, CLI/router options\n");
	return 0;
}
