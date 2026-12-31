/*
 * Cinder: tests/test_engine_video_core.cpp
 *
 * Offline CPU + ASan/UBSan unit tests for WS-5a PR 1 Video Core:
 *   - VisionConfig video metadata & hf_parse_vision_config() video_processor parsing
 *   - VisionEmbedCacheKey::grid_t isolation & pixel budget guard
 *   - vision_plan_video_sample_times(), vision_video_slice_timestamps(), vision_compute_video_sha256()
 *   - Qwen3-VL vision_compute_video_grid() & vision_preprocess_video() tubelet packing
 *   - Tokenizer ChatContentPart::Kind::Video rendering (Jinja + fallback), interleaved
 *     expand_multimodal_prompt() with <t seconds> wrapper collapse, and 3D MRoPE positions
 *   - CpuVisionBackend batched grid_t=3 vs per-slice grid_t=1 exactness (with DeepStack)
 */
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "text/tokenizer.h"
#include "modalities/vision/vision_backend.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_embed_cache.h"
#include "modalities/vision/vision_image.h"
#include "modalities/vision/vision_preprocess.h"
#include "modalities/vision/vision_video.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace cinder;
namespace fs = std::filesystem;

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

void write_text_file(const fs::path &p, const std::string &content)
{
	fs::create_directories(p.parent_path());
	std::ofstream ofs(p, std::ios::binary);
	ofs << content;
}

DecodedImage make_solid_frame(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b)
{
	DecodedImage img;
	img.width = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	for (size_t i = 0u; i < static_cast<size_t>(w) * h; ++i) {
		img.rgb[i * 3u + 0u] = r;
		img.rgb[i * 3u + 1u] = g;
		img.rgb[i * 3u + 2u] = b;
	}
	vision_compute_image_sha256(img);
	return img;
}

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.1f)
{
	std::vector<float> v(n);
	uint32_t x = seed ? seed : 1u;
	for (size_t i = 0u; i < n; ++i) {
		x ^= x << 13;
		x ^= x >> 17;
		x ^= x << 5;
		v[i] = (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * scale;
	}
	return v;
}

class SyntheticVisionStore : public ModelStore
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
		e.tv.type = GgmlType::F32;
		e.tv.ndims = static_cast<uint32_t>(dims.size());
		for (size_t i = 0u; i < dims.size() && i < 4u; ++i)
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
		return it == entries_.end() ? nullptr : &it->second.tv;
	}
	void for_each_tensor(const std::function<void(const std::string &, const TensorView &)> &fn)
		const override
	{
		for (const auto &kv : entries_)
			fn(kv.first, kv.second.tv);
	}
	int parse_model_config(ModelConfig &out, std::string * = nullptr) const override
	{
		out = model_cfg;
		return 0;
	}
	bool has_vision_weights() const override
	{
		return has_vis;
	}
	int parse_vision_config(VisionConfig &out, std::string *err = nullptr) const override
	{
		if (!has_vis) {
			if (err)
				*err = "no vision";
			return -ENOTSUP;
		}
		out = vis_cfg;
		return 0;
	}
	int materialize_tensor(const TensorView &tv, std::vector<uint8_t> &scratch,
	                       const uint8_t **out_ptr, size_t *out_nbytes,
	                       std::string * = nullptr) const override
	{
		scratch.clear();
		*out_ptr = tv.data;
		*out_nbytes = tv.nbytes;
		return 0;
	}

private:
	struct Entry {
		TensorView tv;
		std::vector<uint8_t> bytes;
	};
	std::unordered_map<std::string, Entry> entries_;
};

void write_qwen_video_tokenizer(const fs::path &dir, const std::string &chat_template = "")
{
	/* Printable ASCII byte-level vocab + Qwen multimodal special tokens. */
	std::string vocab = "{";
	int id = 0;
	for (int ch = 32; ch < 127; ++ch) {
		if (id > 0)
			vocab += ",";
		std::string s;
		if (ch == ' ')
			s = "\xC4\xA0"; /* GPT-2 byte-level space */
		else if (ch == '"')
			s = "\\\"";
		else if (ch == '\\')
			s = "\\\\";
		else
			s.push_back(static_cast<char>(ch));
		vocab += "\"" + s + "\":" + std::to_string(id++);
	}
	vocab += ",\"\xC4\x8A\":" + std::to_string(id++); /* newline */
	const std::vector<std::string> specials = {
		"<|im_start|>",  "<|im_end|>",    "<|vision_start|>",
		"<|image_pad|>", "<|video_pad|>", "<|vision_end|>",
	};
	std::string added = "[";
	for (size_t i = 0u; i < specials.size(); ++i) {
		if (i > 0u)
			added += ",";
		const int sid = id++;
		vocab += ",\"" + specials[i] + "\":" + std::to_string(sid);
		added += "{\"id\":" + std::to_string(sid) + ",\"content\":\"" + specials[i] +
		         "\",\"special\":true}";
	}
	vocab += "}";
	added += "]";

	const std::string tj =
		"{\"version\":\"1.0\",\"added_tokens\":" + added +
		",\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false},"
		"\"decoder\":{\"type\":\"ByteLevel\"},"
		"\"model\":{\"type\":\"BPE\",\"vocab\":" +
		vocab + ",\"merges\":[]}}";
	write_text_file(dir / "tokenizer.json", tj);
	std::string tc = "{\"bos_token\":null,\"eos_token\":\"<|im_end|>\"}";
	write_text_file(dir / "tokenizer_config.json", tc);
	if (!chat_template.empty())
		write_text_file(dir / "chat_template.jinja", chat_template);
}

void test_hf_config_and_cache_contracts(const fs::path &root)
{
	const fs::path dir = root / "hf_qwen_vid";
	write_text_file(dir / "config.json", R"({
		"model_type": "qwen3_vl",
		"image_token_id": 248056,
		"video_token_id": 248057,
		"vision_start_token_id": 248053,
		"vision_end_token_id": 248054,
		"text_config": { "hidden_size": 1024 },
		"vision_config": {
			"depth": 2,
			"hidden_size": 128,
			"intermediate_size": 256,
			"num_heads": 4,
			"patch_size": 16,
			"spatial_merge_size": 2,
			"temporal_patch_size": 2,
			"out_hidden_size": 1024
		}
	})");
	write_text_file(dir / "processor_config.json", R"({
		"image_processor": { "min_pixels": 65536, "max_pixels": 16777216, "patch_size": 16, "merge_size": 2, "temporal_patch_size": 2 },
		"video_processor": { "min_pixels": 4096, "max_pixels": 25165824, "patch_size": 16, "merge_size": 2, "temporal_patch_size": 2 }
	})");

	JsonValue cfg_root;
	std::ifstream ifs(dir / "config.json");
	std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
	CHECK(json_parse(raw, cfg_root, nullptr) == 0);

	VisionConfig vc;
	std::string err;
	CHECK(hf_parse_vision_config(dir.string(), cfg_root, vc, &err) == 0);
	CHECK(vc.arch == VisionArch::Qwen3Vl);
	CHECK(vc.image_token_id == 248056);
	CHECK(vc.video_token_id == 248057);
	CHECK(vc.video_min_pixels == 4096u);
	CHECK(vc.video_max_pixels == 25165824u);
	CHECK(vision_uses_native_video(vc));

	/* Standalone video_preprocessor_config.json (transformers v5 style) when processor_config lacks video_processor */
	{
		const fs::path dir2 = root / "hf_qwen_vid_v5";
		write_text_file(dir2 / "config.json", raw);
		write_text_file(dir2 / "processor_config.json",
		                R"({"processor_class": "Qwen4VLProcessor"})");
		write_text_file(dir2 / "video_preprocessor_config.json", R"({
			"size": { "shortest_edge": 8192, "longest_edge": 12582912 },
			"patch_size": 16,
			"temporal_patch_size": 2,
			"merge_size": 2
		})");
		VisionConfig vc2;
		CHECK(hf_parse_vision_config(dir2.string(), cfg_root, vc2, &err) == 0);
		CHECK(vc2.video_min_pixels == 8192u);
		CHECK(vc2.video_max_pixels == 12582912u);
		CHECK(vc2.temporal_patch_size == 2u);
	}

	VisionConfig pix;
	pix.arch = VisionArch::Pixtral;
	pix.temporal_patch_size = 1u;
	CHECK(!vision_uses_native_video(pix));

	VisionConfig sig;
	sig.arch = VisionArch::SigLip;
	sig.temporal_patch_size = 1u;
	CHECK(!vision_uses_native_video(sig));

	/* VisionEmbedCacheKey::grid_t isolates still-image vs video entries. */
	VisionEmbedCache cache(1024u * 1024u);
	VisionEmbedCacheKey k1;
	k1.model_fp[0] = 7u;
	k1.image_sha256[0] = 9u;
	k1.resized_w = 64u;
	k1.resized_h = 64u;
	k1.grid_t = 1u;
	VisionEmbedCacheKey k3 = k1;
	k3.grid_t = 3u;

	auto v1 = std::make_shared<VisionOutput>();
	v1->n_tokens = 4u;
	v1->d_model = 8u;
	v1->grid_t = 1u;
	v1->embeddings.assign(32u, 1.0f);

	auto v3 = std::make_shared<VisionOutput>();
	v3->n_tokens = 12u;
	v3->d_model = 8u;
	v3->grid_t = 3u;
	v3->embeddings.assign(96u, 3.0f);

	cache.put(k1, v1);
	cache.put(k3, v3);
	auto g1 = cache.get(k1);
	auto g3 = cache.get(k3);
	CHECK(g1 != nullptr && g1->grid_t == 1u && g1->n_tokens == 4u);
	CHECK(g3 != nullptr && g3->grid_t == 3u && g3->n_tokens == 12u);

	/* Pixel budget guard across existing images + existing videos + incoming video. */
	DecodedVideo vid;
	vid.frames.push_back(make_solid_frame(100u, 100u, 1u, 2u, 3u));
	vid.frames.push_back(make_solid_frame(100u, 100u, 4u, 5u, 6u));
	CHECK(vision_decoded_video_pixels_within_budget({}, {}, vid, 20000u));
	CHECK(!vision_decoded_video_pixels_within_budget({}, {}, vid, 19999u));
	std::vector<DecodedImage> existing_imgs = {make_solid_frame(100u, 100u, 0u, 0u, 0u)};
	CHECK(!vision_decoded_video_pixels_within_budget(existing_imgs, {}, vid, 25000u));
}

void test_sample_times_and_slice_timestamps()
{
	/* Zero duration -> single frame at 0.0 */
	auto t0 = vision_plan_video_sample_times(0.0, 24.0, 0u, 1.0, 2u, 32u);
	CHECK(t0.size() == 1u && t0[0] == 0.0);

	/* 10s @ 1 fps -> 10 uniform samples in [0, 10) */
	auto t10 = vision_plan_video_sample_times(10.0, 25.0, 250u, 1.0, 2u, 32u);
	CHECK(t10.size() == 10u);
	CHECK_NEAR(t10.front(), 0.0, 1e-9);
	CHECK(t10.back() < 10.0 && t10.back() > 9.9);
	for (size_t i = 1u; i < t10.size(); ++i)
		CHECK(t10[i] > t10[i - 1u]);

	/* Short clip clamped up to min_frames=2, strictly increasing even when 0.5/source_fps > duration */
	auto tshort = vision_plan_video_sample_times(0.4, 30.0, 12u, 1.0, 2u, 32u);
	CHECK(tshort.size() == 2u && tshort[1] > tshort[0]);
	auto tlowfps = vision_plan_video_sample_times(0.4, 1.0, 4u, 1.0, 2u, 32u);
	CHECK(tlowfps.size() == 2u && tlowfps[0] == 0.0 && tlowfps[1] > 0.0 && tlowfps[1] < 0.4);

	/* Long clip clamped down to max_frames=32 */
	auto tlong = vision_plan_video_sample_times(120.0, 30.0, 3600u, 2.0, 2u, 32u);
	CHECK(tlong.size() == 32u);

	/* Single-frame clip cannot exceed total_frames=1 */
	auto t1 = vision_plan_video_sample_times(5.0, 1.0, 1u, 1.0, 2u, 32u);
	CHECK(t1.size() == 1u && t1[0] == 0.0);

	/* Slice midpoint timestamps: even, odd, single */
	auto s_even = vision_video_slice_timestamps({0.0, 1.0, 2.0, 3.0}, 2u);
	CHECK(s_even.size() == 2u);
	CHECK_NEAR(s_even[0], 0.5, 1e-9);
	CHECK_NEAR(s_even[1], 2.5, 1e-9);

	auto s_odd = vision_video_slice_timestamps({0.0, 1.0, 2.0}, 2u);
	CHECK(s_odd.size() == 2u);
	CHECK_NEAR(s_odd[0], 0.5, 1e-9);
	CHECK_NEAR(s_odd[1], 2.0, 1e-9);

	auto s_one = vision_video_slice_timestamps({0.0}, 2u);
	CHECK(s_one.size() == 1u);
	CHECK_NEAR(s_one[0], 0.0, 1e-9);
}

void test_video_grid_and_tubelet_packing()
{
	VisionConfig vc;
	vc.arch = VisionArch::Qwen3Vl;
	vc.patch_size = 16u;
	vc.spatial_merge_size = 2u;
	vc.temporal_patch_size = 2u;
	vc.video_min_pixels = 4096u;
	vc.video_max_pixels = 25165824u;

	VisionGridGeometry g;
	std::string err;
	CHECK(vision_compute_video_grid(vc, 4u, 640u, 360u, VisionDetailLevel::Auto, g, &err) == 0);
	CHECK(g.grid_t == 2u);
	CHECK(g.resized_w % 32u == 0u && g.resized_h % 32u == 0u);
	CHECK(g.n_patches == g.grid_t * g.grid_h * g.grid_w);
	CHECK(g.n_visual_tokens == g.grid_t * g.merged_h * g.merged_w);

	/* Odd frame count pads to temporal_patch_size */
	CHECK(vision_compute_video_grid(vc, 5u, 640u, 360u, VisionDetailLevel::Auto, g, &err) == 0);
	CHECK(g.grid_t == 3u);

	/* Single frame pads cleanly to grid_t=1 */
	CHECK(vision_compute_video_grid(vc, 1u, 128u, 128u, VisionDetailLevel::Auto, g, &err) == 0);
	CHECK(g.grid_t == 1u);

	/* Low detail caps per-frame tokens <= 256 */
	VisionGridGeometry glow;
	CHECK(vision_compute_video_grid(vc, 4u, 1920u, 1080u, VisionDetailLevel::Low, glow, &err) ==
	      0);
	CHECK(glow.merged_h * glow.merged_w <= 256u);

	/* Aspect ratio > 200 rejected; non-Qwen3Vl rejected; huge dims scale down without 32/64-bit wrap */
	CHECK(vision_compute_video_grid(vc, 4u, 20000u, 16u, VisionDetailLevel::Auto, g, &err) ==
	      -EINVAL);
	VisionConfig non_qwen = vc;
	non_qwen.arch = VisionArch::SigLip;
	CHECK(vision_compute_video_grid(non_qwen, 4u, 64u, 64u, VisionDetailLevel::Auto, g, &err) ==
	      -EINVAL);
	{
		VisionGridGeometry ghuge;
		CHECK(vision_compute_video_grid(vc, 4u, 2147483648u, 2147483648u,
		                                VisionDetailLevel::Auto, ghuge, &err) == 0);
		CHECK(ghuge.resized_w > 32u && ghuge.resized_h > 32u);
		CHECK(static_cast<uint64_t>(ghuge.resized_w) * ghuge.resized_h <=
		      768ull * 32u * 32u);
	}
	{
		VisionConfig ov = vc;
		ov.patch_size = 1024u;
		ov.temporal_patch_size = 4096u;
		CHECK(!ov.valid());
		DecodedVideo dummy;
		dummy.frames.push_back(make_solid_frame(16u, 16u, 1u, 2u, 3u));
		PreprocessedImage dummy_pre;
		CHECK(vision_preprocess_video(ov, dummy, VisionDetailLevel::Auto, dummy_pre,
		                              &err) == -EINVAL);

		/* 3-way 64-bit wraparound vector in n_patches/n_vis */
		VisionConfig gwrap = vc;
		gwrap.video_min_pixels = 4611686018427387904ull;
		gwrap.video_max_pixels = 4611686018427387904ull;
		VisionGridGeometry gwrap_out;
		CHECK(vision_compute_video_grid(gwrap, 8192u, 2147483648u, 2147483648u,
		                                VisionDetailLevel::Auto, gwrap_out,
		                                &err) == -EINVAL);

		/* 3-way 64-bit wraparound vector in patch_dim (3 * T * P^2 wraps mod 2^64) */
		VisionConfig pwrap = vc;
		pwrap.patch_size = 40960u;
		pwrap.temporal_patch_size = 3665038760u;
		CHECK(!pwrap.valid());
		CHECK(vision_preprocess_video(pwrap, dummy, VisionDetailLevel::Auto, dummy_pre,
		                              &err) == -EINVAL);
	}

	/* Tubelet packing check: 3 solid 64x64 frames -> R, G, B (frame 2 duplicated into t=0,1 of slice 1) */
	DecodedVideo vid;
	vid.frames.push_back(make_solid_frame(64u, 64u, 255u, 0u, 0u));
	vid.frames.push_back(make_solid_frame(64u, 64u, 0u, 255u, 0u));
	vid.frames.push_back(make_solid_frame(64u, 64u, 0u, 0u, 255u));
	vid.timestamps_sec = {0.0, 1.0, 2.0};
	vision_compute_video_sha256(vid);

	const auto h_orig = vid.sha256;
	vision_compute_video_sha256(vid);
	CHECK(vid.sha256 == h_orig);

	PreprocessedImage pre;
	CHECK(vision_preprocess_video(vc, vid, VisionDetailLevel::Auto, pre, &err) == 0);
	CHECK(pre.geom.grid_t == 2u);
	CHECK(pre.patch_dim == 3u * 2u * 16u * 16u);
	CHECK(pre.patches.size() == static_cast<size_t>(pre.geom.n_patches) * pre.patch_dim);
	CHECK(pre.image_sha256 == vid.sha256);

	const size_t slice_patches = static_cast<size_t>(pre.geom.grid_h) * pre.geom.grid_w;
	const size_t pp = 16u * 16u;
	/* Patch 0 of slice 0: layout [c][t][py][px] */
	const float *p0 = pre.patches.data();
	CHECK_NEAR(p0[(0u * 2u + 0u) * pp], 1.0f, 1e-5);  /* c=0(R), t=0 -> 255 -> +1 */
	CHECK_NEAR(p0[(0u * 2u + 1u) * pp], -1.0f, 1e-5); /* c=0(R), t=1 -> 0   -> -1 */
	CHECK_NEAR(p0[(1u * 2u + 0u) * pp], -1.0f, 1e-5); /* c=1(G), t=0 -> 0   -> -1 */
	CHECK_NEAR(p0[(1u * 2u + 1u) * pp], 1.0f, 1e-5);  /* c=1(G), t=1 -> 255 -> +1 */
	CHECK_NEAR(p0[(2u * 2u + 0u) * pp], -1.0f, 1e-5); /* c=2(B), t=0 -> 0   -> -1 */
	CHECK_NEAR(p0[(2u * 2u + 1u) * pp], -1.0f, 1e-5); /* c=2(B), t=1 -> 0   -> -1 */

	/* Patch 0 of slice 1: frame 2 (blue) duplicated across t=0 and t=1 */
	const float *p1 = pre.patches.data() + slice_patches * pre.patch_dim;
	CHECK_NEAR(p1[(0u * 2u + 0u) * pp], -1.0f, 1e-5);
	CHECK_NEAR(p1[(0u * 2u + 1u) * pp], -1.0f, 1e-5);
	CHECK_NEAR(p1[(2u * 2u + 0u) * pp], 1.0f, 1e-5);
	CHECK_NEAR(p1[(2u * 2u + 1u) * pp], 1.0f, 1e-5);

	/* SHA-256 changes when frame pixels change */
	DecodedVideo vid2 = vid;
	vid2.frames[2] = make_solid_frame(64u, 64u, 0u, 0u, 254u);
	vision_compute_video_sha256(vid2);
	CHECK(vid2.sha256 != h_orig);
}

void test_tokenizer_video_expansion_and_mrope(const fs::path &root)
{
	const std::string jinja_tpl =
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

	for (bool use_jinja : {false, true}) {
		const fs::path dir = root / (use_jinja ? "tok_jinja" : "tok_fallback");
		write_qwen_video_tokenizer(dir, use_jinja ? jinja_tpl : "");
		Tokenizer tok;
		std::string err;
		CHECK(tok.load_from_hf_json(dir.string(), &err) == 0);

		const int32_t vis_start = tok.find_special_token_id("<|vision_start|>");
		const int32_t img_pad = tok.find_special_token_id("<|image_pad|>");
		const int32_t vid_pad = tok.find_special_token_id("<|video_pad|>");
		const int32_t vis_end = tok.find_special_token_id("<|vision_end|>");
		CHECK(vis_start >= 0 && img_pad >= 0 && vid_pad >= 0 && vis_end >= 0);

		/* Interleaved: image 0, video 0 (2 slices), image 1, text */
		ChatMessage u;
		u.role = "user";
		u.parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", 0u, 0u});
		u.parts.push_back(ChatContentPart{ChatContentPart::Kind::Video, "", 0u, 0u});
		u.parts.push_back(ChatContentPart{ChatContentPart::Kind::Image, "", 1u, 0u});
		u.parts.push_back(ChatContentPart{ChatContentPart::Kind::Text, "describe", 0u, 0u});

		std::vector<int32_t> raw_ids;
		CHECK(tok.format_messages(ArchKind::Qwen3, {u}, true, false, raw_ids, nullptr,
		                          nullptr, nullptr, &err) == 0);
		CHECK(std::count(raw_ids.begin(), raw_ids.end(), img_pad) == 2);
		CHECK(std::count(raw_ids.begin(), raw_ids.end(), vid_pad) == 1);

		VisionConfig vc;
		vc.arch = VisionArch::Qwen3Vl;
		vc.image_token_id = img_pad;
		vc.video_token_id = vid_pad;
		vc.vision_start_token_id = vis_start;
		vc.vision_end_token_id = vis_end;

		VisionGridGeometry ig0;
		ig0.grid_t = 1u;
		ig0.merged_h = 2u;
		ig0.merged_w = 2u;
		ig0.n_visual_tokens = 4u;
		VisionGridGeometry ig1;
		ig1.grid_t = 1u;
		ig1.merged_h = 2u;
		ig1.merged_w = 3u;
		ig1.n_visual_tokens = 6u;

		VideoPromptSpec vspec;
		vspec.geom.grid_t = 2u;
		vspec.geom.merged_h = 2u;
		vspec.geom.merged_w = 2u;
		vspec.geom.n_visual_tokens = 8u;
		vspec.slice_timestamps_sec = {0.5, 2.0};

		std::vector<int32_t> out_ids;
		std::vector<VisionImageSpan> spans;
		CHECK(tok.expand_multimodal_prompt(vc, {ig0, ig1}, {vspec}, raw_ids, out_ids, spans,
		                                   &err) == 0);
		CHECK(spans.size() == 4u);

		/* Span 0: image 0 */
		CHECK(!spans[0].is_video && spans[0].image_index == 0u && spans[0].n_tokens == 4u &&
		      spans[0].slice_offset == 0u);
		/* Span 1: video 0 slice 0 (<0.5 seconds>) */
		CHECK(spans[1].is_video && spans[1].video_index == 0u && spans[1].grid_t == 1u &&
		      spans[1].n_tokens == 4u && spans[1].slice_offset == 0u);
		CHECK(out_ids[spans[1].token_offset - 1u] == vis_start);
		CHECK(out_ids[spans[1].token_offset + 4u] == vis_end);
		/* Span 2: video 0 slice 1 (<2.0 seconds>) */
		CHECK(spans[2].is_video && spans[2].video_index == 0u && spans[2].grid_t == 1u &&
		      spans[2].n_tokens == 4u && spans[2].slice_offset == 4u);
		CHECK(out_ids[spans[2].token_offset - 1u] == vis_start);
		CHECK(out_ids[spans[2].token_offset + 4u] == vis_end);
		/* Span 3: image 1 */
		CHECK(!spans[3].is_video && spans[3].image_index == 1u && spans[3].n_tokens == 6u &&
		      spans[3].slice_offset == 0u);

		/* Outer wrapper collapsed: total vision_start/end tokens == 4 (1 per image + 1 per video slice) */
		CHECK(std::count(out_ids.begin(), out_ids.end(), vis_start) == 4);
		CHECK(std::count(out_ids.begin(), out_ids.end(), vis_end) == 4);

		/* Verify <0.5 seconds> and <2.0 seconds> appear in decoded prompt */
		const std::string decoded = tok.decode(out_ids);
		CHECK(decoded.find("<0.5 seconds>") != std::string::npos);
		CHECK(decoded.find("<2.0 seconds>") != std::string::npos);

		/* MRoPE positions succeed over interleaved image + video slice spans */
		std::vector<int32_t> pos3d;
		int32_t delta = 0;
		CHECK(vision_build_mrope_positions(static_cast<uint32_t>(out_ids.size()), spans,
		                                   pos3d, delta, &err) == 0);
		CHECK(pos3d.size() == out_ids.size() * 3u);
		/* Slice 0 visual tokens share constant T, varying H/W */
		const uint32_t s1 = spans[1].token_offset;
		CHECK(pos3d[s1 * 3u + 0u] == pos3d[(s1 + 3u) * 3u + 0u]);
		CHECK(pos3d[(s1 + 1u) * 3u + 2u] == pos3d[s1 * 3u + 2u] + 1);
		CHECK(pos3d[(s1 + 2u) * 3u + 1u] == pos3d[s1 * 3u + 1u] + 1);
		/* Slice 1 starts strictly after slice 0 + <2.0 seconds> text tokens */
		CHECK(pos3d[spans[2].token_offset * 3u + 0u] > pos3d[s1 * 3u + 0u]);

		/* Mismatch, non-Qwen3Vl, and non-finite/huge timestamp handling */
		CHECK(tok.expand_multimodal_prompt(vc, {ig0, ig1}, {}, raw_ids, out_ids, spans,
		                                   &err) == -EINVAL);
		VideoPromptSpec bad_ts = vspec;
		bad_ts.slice_timestamps_sec = {0.5};
		CHECK(tok.expand_multimodal_prompt(vc, {ig0, ig1}, {bad_ts}, raw_ids, out_ids,
		                                   spans, &err) == -EINVAL);
		VisionConfig sig_vc = vc;
		sig_vc.arch = VisionArch::SigLip;
		CHECK(tok.expand_multimodal_prompt(sig_vc, {ig0, ig1}, {vspec}, raw_ids, out_ids,
		                                   spans, &err) == -EINVAL);
		VideoPromptSpec inf_ts = vspec;
		inf_ts.slice_timestamps_sec = {INFINITY, 1e60};
		std::vector<int32_t> san_ids;
		std::vector<VisionImageSpan> san_spans;
		CHECK(tok.expand_multimodal_prompt(vc, {ig0, ig1}, {inf_ts}, raw_ids, san_ids,
		                                   san_spans, &err) == 0);
		const std::string san_dec = tok.decode(san_ids);
		CHECK(san_dec.find("<0.0 seconds>") != std::string::npos);
		CHECK(san_dec.find("inf") == std::string::npos);
	}
}

void test_cpu_vit_batched_grid_t_parity()
{
	VisionConfig vc;
	vc.arch = VisionArch::Qwen3Vl;
	vc.norm_kind = VisionNormKind::LayerNorm;
	vc.act_kind = VisionActKind::GeluTanh;
	vc.pos_embed_kind = VisionPosEmbedKind::Learned2DBilinear;
	vc.projector_kind = VisionProjectorKind::QwenSpatialMerger;
	vc.depth = 2u;
	vc.hidden_size = 16u;
	vc.intermediate_size = 32u;
	vc.out_hidden_size = 12u;
	vc.num_heads = 2u;
	vc.patch_size = 4u;
	vc.temporal_patch_size = 2u;
	vc.spatial_merge_size = 2u;
	vc.num_position_embeddings = 16u; /* 4x4 */
	vc.deepstack_visual_indexes = {0u};

	SyntheticVisionStore st;
	st.vis_cfg = vc;
	st.has_vis = true;
	const uint32_t D = vc.hidden_size, I = vc.intermediate_size, O = vc.out_hidden_size;
	const uint32_t Pdim = vc.patch_input_dim();
	st.add_f32("vision.patch_embed.weight", {Pdim, D},
	           det_weights(static_cast<size_t>(Pdim) * D, 11u));
	st.add_f32("vision.patch_embed.bias", {D}, det_weights(D, 12u));
	st.add_f32("vision.pos_embed.weight", {D, vc.num_position_embeddings},
	           det_weights(static_cast<size_t>(D) * vc.num_position_embeddings, 13u));
	for (uint32_t l = 0u; l < vc.depth; ++l) {
		const std::string p = "vision.blk." + std::to_string(l) + ".";
		st.add_f32(p + "ln1.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32(p + "ln1.bias", {D}, std::vector<float>(D, 0.0f));
		st.add_f32(p + "attn_qkv.weight", {D, 3u * D},
		           det_weights(static_cast<size_t>(D) * 3u * D, 100u + l));
		st.add_f32(p + "attn_qkv.bias", {3u * D}, det_weights(3u * D, 110u + l));
		st.add_f32(p + "attn_out.weight", {D, D},
		           det_weights(static_cast<size_t>(D) * D, 120u + l));
		st.add_f32(p + "attn_out.bias", {D}, det_weights(D, 130u + l));
		st.add_f32(p + "ln2.weight", {D}, std::vector<float>(D, 1.0f));
		st.add_f32(p + "ln2.bias", {D}, std::vector<float>(D, 0.0f));
		st.add_f32(p + "mlp_fc1.weight", {D, I},
		           det_weights(static_cast<size_t>(D) * I, 140u + l));
		st.add_f32(p + "mlp_fc1.bias", {I}, det_weights(I, 150u + l));
		st.add_f32(p + "mlp_fc2.weight", {I, D},
		           det_weights(static_cast<size_t>(I) * D, 160u + l));
		st.add_f32(p + "mlp_fc2.bias", {D}, det_weights(D, 170u + l));
	}
	const uint32_t m2D = vc.spatial_merge_size * vc.spatial_merge_size * D;
	st.add_f32("vision.merger.norm.weight", {D}, std::vector<float>(D, 1.0f));
	st.add_f32("vision.merger.norm.bias", {D}, std::vector<float>(D, 0.0f));
	st.add_f32("vision.merger.fc1.weight", {m2D, m2D},
	           det_weights(static_cast<size_t>(m2D) * m2D, 200u));
	st.add_f32("vision.merger.fc1.bias", {m2D}, det_weights(m2D, 201u));
	st.add_f32("vision.merger.fc2.weight", {m2D, O},
	           det_weights(static_cast<size_t>(m2D) * O, 202u));
	st.add_f32("vision.merger.fc2.bias", {O}, det_weights(O, 203u));
	st.add_f32("vision.deepstack.0.norm.weight", {m2D}, std::vector<float>(m2D, 1.0f));
	st.add_f32("vision.deepstack.0.norm.bias", {m2D}, std::vector<float>(m2D, 0.0f));
	st.add_f32("vision.deepstack.0.fc1.weight", {m2D, m2D},
	           det_weights(static_cast<size_t>(m2D) * m2D, 210u));
	st.add_f32("vision.deepstack.0.fc1.bias", {m2D}, det_weights(m2D, 211u));
	st.add_f32("vision.deepstack.0.fc2.weight", {m2D, O},
	           det_weights(static_cast<size_t>(m2D) * O, 212u));
	st.add_f32("vision.deepstack.0.fc2.bias", {O}, det_weights(O, 213u));

	auto cpu = create_cpu_vision_backend();
	std::string err;
	CHECK(cpu->load(st, vc, &err) == 0);

	/* Batched grid_t=3 encode (4x6 patches per slice -> 2x3 = 6 merged tokens per slice) */
	PreprocessedImage batch;
	batch.geom.grid_t = 3u;
	batch.geom.grid_h = 4u;
	batch.geom.grid_w = 6u;
	batch.geom.merged_h = 2u;
	batch.geom.merged_w = 3u;
	batch.geom.n_patches = 3u * 24u;
	batch.geom.n_visual_tokens = 3u * 6u;
	batch.patch_dim = Pdim;
	batch.patches = det_weights(static_cast<size_t>(batch.geom.n_patches) * Pdim, 999u, 0.5f);

	VisionOutput batch_out;
	CHECK(cpu->encode(batch, batch_out, &err) == 0);
	CHECK(batch_out.grid_t == 3u && batch_out.n_tokens == 18u && batch_out.d_model == O);
	CHECK(batch_out.deepstack.size() == 1u);

	/* Each slice encoded independently (grid_t=1) must match the corresponding slice of batch_out */
	const size_t slice_patch_floats = 24u * static_cast<size_t>(Pdim);
	const size_t slice_out_floats = 6u * static_cast<size_t>(O);
	for (uint32_t ti = 0u; ti < 3u; ++ti) {
		PreprocessedImage one;
		one.geom = batch.geom;
		one.geom.grid_t = 1u;
		one.geom.n_patches = 24u;
		one.geom.n_visual_tokens = 6u;
		one.patch_dim = Pdim;
		one.patches.assign(batch.patches.begin() + ti * slice_patch_floats,
		                   batch.patches.begin() + (ti + 1u) * slice_patch_floats);
		VisionOutput single_out;
		CHECK(cpu->encode(one, single_out, &err) == 0);
		CHECK(single_out.n_tokens == 6u && single_out.deepstack.size() == 1u);
		for (size_t k = 0u; k < slice_out_floats; ++k) {
			CHECK_NEAR(batch_out.embeddings[ti * slice_out_floats + k],
			           single_out.embeddings[k], 1e-5);
			CHECK_NEAR(batch_out.deepstack[0].second[ti * slice_out_floats + k],
			           single_out.deepstack[0].second[k], 1e-5);
		}
	}
}

} /* namespace */

int main()
{
	const fs::path root =
		fs::temp_directory_path() / ("cinder_video_core_" + std::to_string(::getpid()));
	std::error_code ec;
	fs::remove_all(root, ec);

	test_hf_config_and_cache_contracts(root);
	test_sample_times_and_slice_timestamps();
	test_video_grid_and_tubelet_packing();
	test_tokenizer_video_expansion_and_mrope(root);
	test_cpu_vit_batched_grid_t_parity();

	fs::remove_all(root, ec);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_video_core: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_video_core: video config, tubelets, timestamps, expansion, "
	            "MRoPE, grid_t parity\n");
	return 0;
}
