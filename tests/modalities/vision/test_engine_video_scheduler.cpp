/*
 * Cinder: tests/test_engine_video_scheduler.cpp
 *
 * Offline CPU + ASan/UBSan tests for WS-5a PR 2b (Scheduler Video Ingestion):
 *   - Synthetic Qwen3-VL ModelStore (2-layer MRoPE text + 1-layer ViT with DeepStack {0},
 *     patch_size=4, spatial_merge_size=2, temporal_patch_size=2) running on SingleCpu
 *   - Test 1: 4-frame DecodedVideo (grid_t=2, 2 timestamped spans), finite logits/tokens,
 *     VisionEmbedCache records 1 miss / 1 entry (single batched ViT call across slices)
 *   - Test 2: Re-submit identical video -> VisionEmbedCache hit, 0 extra encodes, identical greedy output
 *   - Test 3: Perturb frame 3 pixels & recompute sha256 -> cache miss & prefix keys differ
 *   - Test 4: Interleaved [image_0, video_0, image_1] request succeeds end-to-end
 *   - Test 5: Invalid slice_offset out of range or missing video_index fails cleanly with -EINVAL
 */
#include "base/json.h"
#include "runtime/scheduler/scheduler.h"
#include "harness/scripted_qwen3_synth.h"
#include "text/tokenizer.h"
#include "core/vision_config.h"
#include "modalities/vision/vision_embed_cache.h"
#include "modalities/vision/vision_image.h"
#include "modalities/vision/vision_preprocess.h"
#include "modalities/vision/vision_video.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECK_MSG(cond, msg)                                                                       \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s -- %s\n", __FILE__, __LINE__, #cond,  \
			             std::string(msg).c_str());                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s (aborting test)\n", __FILE__,         \
			             __LINE__, #cond);                                             \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> v(n);
	uint32_t s = seed ^ 0x9E3779B9u;
	for (size_t i = 0u; i < n; i++) {
		s = s * 1664525u + 1013904223u;
		v[i] = (static_cast<float>(static_cast<int32_t>(s >> 8) - (1 << 23)) /
		        static_cast<float>(1 << 23)) *
		       scale;
	}
	return v;
}

bool create_qwen3_vl_synth_dir(const fs::path &dir)
{
	using namespace scripted_synth;
	fs::create_directories(dir);

	const std::vector<std::string> &pieces = json_vocab_pieces();
	const uint32_t n_pieces = static_cast<uint32_t>(pieces.size());
	const char *const added[] = {
		"<|im_start|>",  "<|im_end|>",     "<think>",          "</think>",
		"<tool_call>",   "</tool_call>",   "<|vision_start|>", "<|image_pad|>",
		"<|video_pad|>", "<|vision_end|>",
	};
	const uint32_t n_added = static_cast<uint32_t>(sizeof(added) / sizeof(added[0]));
	const uint32_t V = n_pieces + n_added;

	/* Text model dimensions: 2 layers with MRoPE. */
	const uint32_t D = 64u;
	const uint32_t FF = 64u;
	const uint32_t NH = 2u;
	const uint32_t NKV = 1u;
	const uint32_t HD = 32u;

	/* Vision model dimensions: 1-layer Qwen3-VL ViT with DeepStack {0}. */
	const uint32_t DV = 16u;
	const uint32_t IV = 32u;
	const uint32_t NHV = 2u;
	const uint32_t P = 4u;
	const uint32_t T = 2u;
	const uint32_t M = 2u;
	const uint32_t NPOS = 16u; /* 4x4 learned pos_embed */
	const uint32_t M2DV = M * M * DV;

	const int64_t vis_start_id = static_cast<int64_t>(n_pieces + 6u);
	const int64_t image_id = static_cast<int64_t>(n_pieces + 7u);
	const int64_t video_id = static_cast<int64_t>(n_pieces + 8u);
	const int64_t vis_end_id = static_cast<int64_t>(n_pieces + 9u);

	JsonValue tc = JsonValue::make_object();
	tc["model_type"] = "qwen3";
	tc["vocab_size"] = static_cast<int64_t>(V);
	tc["num_hidden_layers"] = 2;
	tc["hidden_size"] = static_cast<int64_t>(D);
	tc["intermediate_size"] = static_cast<int64_t>(FF);
	tc["num_attention_heads"] = static_cast<int64_t>(NH);
	tc["num_key_value_heads"] = static_cast<int64_t>(NKV);
	tc["head_dim"] = static_cast<int64_t>(HD);
	tc["rms_norm_eps"] = 1e-6;
	tc["rope_theta"] = 10000.0;
	tc["tie_word_embeddings"] = false;
	JsonValue rs = JsonValue::make_object();
	rs["rope_type"] = "mrope";
	JsonValue sect = JsonValue::make_array();
	for (int s : {6, 5, 5})
		sect.push_back(static_cast<int64_t>(s));
	rs["mrope_section"] = std::move(sect);
	rs["mrope_interleaved"] = true;
	tc["rope_scaling"] = std::move(rs);

	JsonValue vc = JsonValue::make_object();
	vc["model_type"] = "qwen3_vl";
	vc["depth"] = 1;
	vc["hidden_size"] = static_cast<int64_t>(DV);
	vc["intermediate_size"] = static_cast<int64_t>(IV);
	vc["num_heads"] = static_cast<int64_t>(NHV);
	vc["in_channels"] = 3;
	vc["patch_size"] = static_cast<int64_t>(P);
	vc["temporal_patch_size"] = static_cast<int64_t>(T);
	vc["spatial_merge_size"] = static_cast<int64_t>(M);
	vc["num_position_embeddings"] = static_cast<int64_t>(NPOS);
	vc["out_hidden_size"] = static_cast<int64_t>(D);
	vc["layer_norm_eps"] = 1e-6;
	JsonValue ds = JsonValue::make_array();
	ds.push_back(0);
	vc["deepstack_visual_indexes"] = std::move(ds);

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "qwen3";
	cfg["image_token_id"] = image_id;
	cfg["video_token_id"] = video_id;
	cfg["vision_start_token_id"] = vis_start_id;
	cfg["vision_end_token_id"] = vis_end_id;
	cfg["text_config"] = std::move(tc);
	cfg["vision_config"] = std::move(vc);
	write_text(dir / "config.json", json_stringify(cfg));

	JsonValue ip = JsonValue::make_object();
	ip["min_pixels"] = 64;
	ip["max_pixels"] = 4096;
	ip["patch_size"] = static_cast<int64_t>(P);
	ip["merge_size"] = static_cast<int64_t>(M);
	ip["temporal_patch_size"] = static_cast<int64_t>(T);
	JsonValue vp = JsonValue::make_object();
	vp["min_pixels"] = 64;
	vp["max_pixels"] = 4096;
	vp["patch_size"] = static_cast<int64_t>(P);
	vp["merge_size"] = static_cast<int64_t>(M);
	vp["temporal_patch_size"] = static_cast<int64_t>(T);
	JsonValue pc = JsonValue::make_object();
	pc["image_processor"] = std::move(ip);
	pc["video_processor"] = std::move(vp);
	write_text(dir / "processor_config.json", json_stringify(pc));

	/* Tokenizer: byte-level BPE with Qwen3-VL special tokens. */
	JsonValue vocab = JsonValue::make_object();
	for (size_t i = 0u; i < pieces.size(); i++)
		vocab[gpt2_spell(pieces[i])] = static_cast<int64_t>(i);
	JsonValue add_arr = JsonValue::make_array();
	int64_t id = static_cast<int64_t>(n_pieces);
	for (uint32_t i = 0u; i < n_added; i++) {
		JsonValue a = JsonValue::make_object();
		a["id"] = id++;
		a["content"] = added[i];
		const std::string_view sv(added[i]);
		a["special"] =
			(sv == "<|im_start|>" || sv == "<|im_end|>" || sv == "<|vision_start|>" ||
		         sv == "<|image_pad|>" || sv == "<|video_pad|>" || sv == "<|vision_end|>");
		add_arr.push_back(std::move(a));
	}
	JsonValue m = JsonValue::make_object();
	m["type"] = "BPE";
	m["vocab"] = std::move(vocab);
	m["merges"] = JsonValue::make_array();
	JsonValue dec = JsonValue::make_object();
	dec["type"] = "ByteLevel";
	JsonValue tj = JsonValue::make_object();
	tj["model"] = std::move(m);
	tj["added_tokens"] = std::move(add_arr);
	tj["decoder"] = std::move(dec);
	write_text(dir / "tokenizer.json", json_stringify(tj));

	JsonValue tok_cfg = JsonValue::make_object();
	tok_cfg["bos_token"] = JsonValue(nullptr);
	tok_cfg["eos_token"] = "<|im_end|>";
	write_text(dir / "tokenizer_config.json", json_stringify(tok_cfg));

	/* Weights: deterministic small non-zero LLM + ViT + DeepStack {0}. */
	std::vector<SfT> ts;
	add_bf16(ts, "model.embed_tokens.weight", {V, D},
	         det_weights(static_cast<size_t>(V) * D, 1u, 0.25f));
	add_bf16(ts, "lm_head.weight", {V, D}, det_weights(static_cast<size_t>(V) * D, 2u, 0.25f));
	add_bf16(ts, "model.norm.weight", {D}, std::vector<float>(D, 1.0f));
	for (uint32_t l = 0u; l < 2u; l++) {
		const std::string pl = "model.layers." + std::to_string(l) + ".";
		add_bf16(ts, pl + "input_layernorm.weight", {D}, std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "post_attention_layernorm.weight", {D},
		         std::vector<float>(D, 1.0f));
		add_bf16(ts, pl + "self_attn.q_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.k_norm.weight", {HD}, std::vector<float>(HD, 1.0f));
		add_bf16(ts, pl + "self_attn.q_proj.weight", {NH * HD, D},
		         det_weights(NH * HD * D, 10u + l));
		add_bf16(ts, pl + "self_attn.k_proj.weight", {NKV * HD, D},
		         det_weights(NKV * HD * D, 20u + l));
		add_bf16(ts, pl + "self_attn.v_proj.weight", {NKV * HD, D},
		         det_weights(NKV * HD * D, 30u + l));
		add_bf16(ts, pl + "self_attn.o_proj.weight", {D, NH * HD},
		         det_weights(D * NH * HD, 40u + l));
		add_bf16(ts, pl + "mlp.gate_proj.weight", {FF, D}, det_weights(FF * D, 50u + l));
		add_bf16(ts, pl + "mlp.up_proj.weight", {FF, D}, det_weights(FF * D, 60u + l));
		add_bf16(ts, pl + "mlp.down_proj.weight", {D, FF}, det_weights(D * FF, 70u + l));
	}

	add_f32(ts, "model.visual.patch_embed.proj.weight", {DV, 3u, T, P, P},
	        det_weights(static_cast<size_t>(DV) * 3u * T * P * P, 101u));
	add_f32(ts, "model.visual.patch_embed.proj.bias", {DV}, det_weights(DV, 102u));
	add_f32(ts, "model.visual.pos_embed.weight", {NPOS, DV}, det_weights(NPOS * DV, 103u));
	add_f32(ts, "model.visual.blocks.0.norm1.weight", {DV}, std::vector<float>(DV, 1.0f));
	add_f32(ts, "model.visual.blocks.0.norm1.bias", {DV}, std::vector<float>(DV, 0.0f));
	add_f32(ts, "model.visual.blocks.0.attn.qkv.weight", {3u * DV, DV},
	        det_weights(3u * DV * DV, 104u));
	add_f32(ts, "model.visual.blocks.0.attn.qkv.bias", {3u * DV}, det_weights(3u * DV, 105u));
	add_f32(ts, "model.visual.blocks.0.attn.proj.weight", {DV, DV}, det_weights(DV * DV, 106u));
	add_f32(ts, "model.visual.blocks.0.attn.proj.bias", {DV}, det_weights(DV, 107u));
	add_f32(ts, "model.visual.blocks.0.norm2.weight", {DV}, std::vector<float>(DV, 1.0f));
	add_f32(ts, "model.visual.blocks.0.norm2.bias", {DV}, std::vector<float>(DV, 0.0f));
	add_f32(ts, "model.visual.blocks.0.mlp.linear_fc1.weight", {IV, DV},
	        det_weights(IV * DV, 108u));
	add_f32(ts, "model.visual.blocks.0.mlp.linear_fc1.bias", {IV}, det_weights(IV, 109u));
	add_f32(ts, "model.visual.blocks.0.mlp.linear_fc2.weight", {DV, IV},
	        det_weights(DV * IV, 110u));
	add_f32(ts, "model.visual.blocks.0.mlp.linear_fc2.bias", {DV}, det_weights(DV, 111u));
	add_f32(ts, "model.visual.merger.norm.weight", {DV}, std::vector<float>(DV, 1.0f));
	add_f32(ts, "model.visual.merger.norm.bias", {DV}, std::vector<float>(DV, 0.0f));
	add_f32(ts, "model.visual.merger.linear_fc1.weight", {M2DV, M2DV},
	        det_weights(M2DV * M2DV, 112u));
	add_f32(ts, "model.visual.merger.linear_fc1.bias", {M2DV}, det_weights(M2DV, 113u));
	add_f32(ts, "model.visual.merger.linear_fc2.weight", {D, M2DV},
	        det_weights(D * M2DV, 114u));
	add_f32(ts, "model.visual.merger.linear_fc2.bias", {D}, det_weights(D, 115u));
	add_f32(ts, "model.visual.deepstack_merger_list.0.norm.weight", {M2DV},
	        std::vector<float>(M2DV, 1.0f));
	add_f32(ts, "model.visual.deepstack_merger_list.0.norm.bias", {M2DV},
	        std::vector<float>(M2DV, 0.0f));
	add_f32(ts, "model.visual.deepstack_merger_list.0.linear_fc1.weight", {M2DV, M2DV},
	        det_weights(M2DV * M2DV, 116u));
	add_f32(ts, "model.visual.deepstack_merger_list.0.linear_fc1.bias", {M2DV},
	        det_weights(M2DV, 117u));
	add_f32(ts, "model.visual.deepstack_merger_list.0.linear_fc2.weight", {D, M2DV},
	        det_weights(D * M2DV, 118u));
	add_f32(ts, "model.visual.deepstack_merger_list.0.linear_fc2.bias", {D},
	        det_weights(D, 119u));

	write_sf(dir / "model.safetensors", ts);
	return true;
}

DecodedImage make_image(uint32_t w, uint32_t h, uint32_t seed)
{
	DecodedImage img;
	img.width = w;
	img.height = h;
	img.rgb.resize(static_cast<size_t>(w) * h * 3u);
	uint32_t s = seed * 2654435761u + 12345u;
	for (auto &px : img.rgb) {
		s = s * 1664525u + 1013904223u;
		px = static_cast<uint8_t>(s >> 24);
	}
	vision_compute_image_sha256(img);
	return img;
}

DecodedVideo make_video(uint32_t n_frames, uint32_t w, uint32_t h, uint32_t seed_base)
{
	DecodedVideo vid;
	vid.source_fps = 1.0;
	vid.duration_sec = static_cast<double>(n_frames);
	vid.frames.reserve(n_frames);
	vid.timestamps_sec.reserve(n_frames);
	for (uint32_t i = 0u; i < n_frames; i++) {
		vid.frames.push_back(make_image(w, h, seed_base + i * 17u));
		vid.timestamps_sec.push_back(static_cast<double>(i));
	}
	vision_compute_video_sha256(vid);
	return vid;
}

bool all_finite(const std::vector<float> &v)
{
	for (float x : v) {
		if (!std::isfinite(x))
			return false;
	}
	return !v.empty();
}

bool build_video_request(DualGpuEngine &engine, const std::string &text,
                         const std::vector<DecodedImage> &images,
                         const std::vector<DecodedVideo> &videos,
                         const std::vector<ChatContentPart> &parts, GenerateRequest &out_req,
                         std::string *err)
{
	const Tokenizer &tok = engine.tokenizer();
	const VisionConfig &vcfg = engine.vision_config();

	ChatMessage user;
	user.role = "user";
	user.content = text;
	user.parts = parts;

	std::vector<int32_t> raw_ids;
	if (tok.format_messages(engine.config().arch, {user}, true, true, raw_ids, nullptr, nullptr,
	                        nullptr, err) != 0)
		return false;

	std::vector<VisionGridGeometry> image_geoms(images.size());
	for (size_t i = 0u; i < images.size(); i++) {
		if (vision_compute_grid(vcfg, images[i].width, images[i].height,
		                        VisionDetailLevel::Auto, image_geoms[i], err) != 0)
			return false;
	}

	std::vector<VideoPromptSpec> video_specs(videos.size());
	for (size_t i = 0u; i < videos.size(); i++) {
		if (videos[i].frames.empty())
			return false;
		if (vision_compute_video_grid(vcfg, static_cast<uint32_t>(videos[i].frames.size()),
		                              videos[i].frames[0].width, videos[i].frames[0].height,
		                              VisionDetailLevel::Auto, video_specs[i].geom,
		                              err) != 0)
			return false;
		video_specs[i].slice_timestamps_sec = vision_video_slice_timestamps(
			videos[i].timestamps_sec, vcfg.temporal_patch_size);
	}

	out_req = GenerateRequest{};
	if (tok.expand_multimodal_prompt(vcfg, image_geoms, video_specs, raw_ids,
	                                 out_req.prompt_ids, out_req.image_spans, err) != 0)
		return false;
	out_req.images = images;
	out_req.image_details.assign(images.size(), VisionDetailLevel::Auto);
	out_req.videos = videos;
	out_req.video_details.assign(videos.size(), VisionDetailLevel::Auto);
	out_req.max_tokens = 4u;
	return true;
}

void run_tests(const fs::path &model_dir)
{
	EngineOptions eo;
	eo.model_path = model_dir.string();
	eo.mode = ExecMode::SingleCpu;
	eo.context_len = 2048u;
	eo.max_tokens = 4u;
	eo.temperature = 0.0f;
	eo.max_batch_size = 1u;
	eo.prefill_chunk = 128u;
	eo.prefix_cache_slots = 4u;
	eo.prefix_cache_mb = 64u;
	eo.vision_cache_mb = 64u;
	eo.dump_logits = true;

	DualGpuEngine engine;
	std::string err;
	REQUIRE(engine.init(eo, &err) == 0);
	REQUIRE(engine.has_vision());
	CHECK(engine.vision_config().arch == VisionArch::Qwen3Vl);
	CHECK(engine.vision_config().deepstack_visual_indexes == std::vector<uint32_t>{0u});
	CHECK(engine.config().has_mrope());

	const DecodedVideo vid_a = make_video(4u, 16u, 16u, 1u);
	const std::vector<ChatContentPart> vid_parts = {
		ChatContentPart{ChatContentPart::Kind::Video, "", 0u, 0u},
		ChatContentPart{ChatContentPart::Kind::Text, "describe", 0u, 0u},
	};

	GenerateRequest req_a;
	REQUIRE(build_video_request(engine, "describe", {}, {vid_a}, vid_parts, req_a, &err));
	REQUIRE(req_a.image_spans.size() == 2u);
	CHECK(req_a.image_spans[0].is_video && req_a.image_spans[0].video_index == 0u &&
	      req_a.image_spans[0].slice_offset == 0u && req_a.image_spans[0].n_tokens == 4u);
	CHECK(req_a.image_spans[1].is_video && req_a.image_spans[1].video_index == 0u &&
	      req_a.image_spans[1].slice_offset == 4u && req_a.image_spans[1].n_tokens == 4u);

	const uint32_t first_visual = req_a.image_spans.front().token_offset;
	const uint32_t visual_end =
		req_a.image_spans.back().token_offset + req_a.image_spans.back().n_tokens;

	/* Test 1: 4-frame video (grid_t=2, 2 timestamped spans) -> 1 ViT miss / 1 entry, finite logits & tokens. */
	RunStats s1;
	CHECK_MSG(engine.generate(req_a, s1, nullptr, &err) == 0, err);
	CHECK(s1.generated_tokens > 0u);
	CHECK(!s1.generated_ids.empty());
	CHECK(s1.last_logits.size() == engine.config().vocab_size);
	CHECK(all_finite(s1.last_logits));
	CHECK(!s1.prefix_cache_hit);
	{
		const VisionEmbedCacheStats cs = engine.vision_embed_cache_stats();
		CHECK(cs.misses == 1u);
		CHECK(cs.hits == 0u);
		CHECK(cs.entries == 1u);
	}

	/* Test 2: Re-submit identical video -> VisionEmbedCache hit (0 extra encodes), identical greedy output. */
	RunStats s2;
	CHECK_MSG(engine.generate(req_a, s2, nullptr, &err) == 0, err);
	CHECK(s2.generated_ids == s1.generated_ids);
	CHECK(s2.last_logits.size() == engine.config().vocab_size);
	CHECK(all_finite(s2.last_logits));
	CHECK(s2.prefix_cache_hit);
	CHECK(s2.cached_prompt_tokens >= visual_end);
	{
		const VisionEmbedCacheStats cs = engine.vision_embed_cache_stats();
		CHECK(cs.misses == 1u);
		CHECK(cs.hits == 1u);
		CHECK(cs.entries == 1u);
	}

	/* Clearing PrefixCache still hits VisionEmbedCache (0 extra ViT encodes) and matches s1 exactly. */
	engine.clear_prefix_cache();
	RunStats s2b;
	CHECK_MSG(engine.generate(req_a, s2b, nullptr, &err) == 0, err);
	CHECK(!s2b.prefix_cache_hit);
	CHECK(s2b.generated_ids == s1.generated_ids);
	CHECK(s2b.last_logits == s1.last_logits);
	{
		const VisionEmbedCacheStats cs = engine.vision_embed_cache_stats();
		CHECK(cs.misses == 1u);
		CHECK(cs.hits == 2u);
		CHECK(cs.entries == 1u);
	}

	/* Test 3: Perturb frame 3 pixels & recompute sha256 -> cache miss and prefix keys differ. */
	DecodedVideo vid_b = vid_a;
	vid_b.frames[3].rgb[0] ^= 0x5Au;
	vid_b.frames[3].rgb[17] ^= 0x3Cu;
	vision_compute_image_sha256(vid_b.frames[3]);
	vision_compute_video_sha256(vid_b);
	CHECK(vid_b.sha256 != vid_a.sha256);

	GenerateRequest req_b;
	REQUIRE(build_video_request(engine, "describe", {}, {vid_b}, vid_parts, req_b, &err));
	CHECK(req_b.prompt_ids == req_a.prompt_ids);
	RunStats s3;
	CHECK_MSG(engine.generate(req_b, s3, nullptr, &err) == 0, err);
	CHECK(s3.generated_tokens > 0u);
	CHECK(all_finite(s3.last_logits));
	CHECK(s3.last_logits != s1.last_logits);
	CHECK(s3.cached_prompt_tokens <= first_visual);
	{
		const VisionEmbedCacheStats cs = engine.vision_embed_cache_stats();
		CHECK(cs.misses == 2u);
		CHECK(cs.hits == 2u);
		CHECK(cs.entries == 2u);
	}

	/* Re-running vid_b hits vid_b's own prefix-cache entry and VisionEmbedCache entry. */
	RunStats s3b;
	CHECK_MSG(engine.generate(req_b, s3b, nullptr, &err) == 0, err);
	CHECK(s3b.generated_ids == s3.generated_ids);
	CHECK(s3b.prefix_cache_hit);
	CHECK(s3b.cached_prompt_tokens >= visual_end);
	{
		const VisionEmbedCacheStats cs = engine.vision_embed_cache_stats();
		CHECK(cs.misses == 2u);
		CHECK(cs.hits == 3u);
		CHECK(cs.entries == 2u);
	}

	/* Test 4: Interleaved [image_0, video_0, image_1] request succeeds end-to-end. */
	const DecodedImage img0 = make_image(16u, 16u, 700u);
	const DecodedImage img1 = make_image(16u, 16u, 800u);
	const std::vector<ChatContentPart> mixed_parts = {
		ChatContentPart{ChatContentPart::Kind::Image, "", 0u, 0u},
		ChatContentPart{ChatContentPart::Kind::Video, "", 0u, 0u},
		ChatContentPart{ChatContentPart::Kind::Image, "", 1u, 0u},
		ChatContentPart{ChatContentPart::Kind::Text, "compare", 0u, 0u},
	};
	GenerateRequest req_mixed;
	REQUIRE(build_video_request(engine, "compare", {img0, img1}, {vid_a}, mixed_parts,
	                            req_mixed, &err));
	REQUIRE(req_mixed.image_spans.size() == 4u);
	CHECK(!req_mixed.image_spans[0].is_video && req_mixed.image_spans[0].image_index == 0u);
	CHECK(req_mixed.image_spans[1].is_video && req_mixed.image_spans[1].video_index == 0u &&
	      req_mixed.image_spans[1].slice_offset == 0u);
	CHECK(req_mixed.image_spans[2].is_video && req_mixed.image_spans[2].video_index == 0u &&
	      req_mixed.image_spans[2].slice_offset == 4u);
	CHECK(!req_mixed.image_spans[3].is_video && req_mixed.image_spans[3].image_index == 1u);

	const VisionEmbedCacheStats before_mixed = engine.vision_embed_cache_stats();
	RunStats s4;
	CHECK_MSG(engine.generate(req_mixed, s4, nullptr, &err) == 0, err);
	CHECK(s4.generated_tokens > 0u);
	CHECK(all_finite(s4.last_logits));
	{
		/* img0 + img1 miss (2 new entries), while vid_a hits the existing cached video entry. */
		const VisionEmbedCacheStats after_mixed = engine.vision_embed_cache_stats();
		CHECK(after_mixed.misses == before_mixed.misses + 2u);
		CHECK(after_mixed.hits == before_mixed.hits + 1u);
		CHECK(after_mixed.entries == before_mixed.entries + 2u);
	}

	/* Test 5: Invalid slice_offset out of range or missing video_index fails cleanly with -EINVAL. */
	{
		GenerateRequest bad_slice = req_a;
		bad_slice.image_spans[1].slice_offset = 6u; /* 6 + 4 > 8 */
		RunStats st;
		CHECK(engine.generate(bad_slice, st, nullptr, &err) == -EINVAL);
	}
	{
		GenerateRequest bad_slice_oob = req_a;
		bad_slice_oob.image_spans[0].slice_offset = 100u;
		RunStats st;
		CHECK(engine.generate(bad_slice_oob, st, nullptr, &err) == -EINVAL);
	}
	{
		GenerateRequest bad_idx = req_a;
		bad_idx.image_spans[0].video_index = 1u; /* only 1 video */
		RunStats st;
		CHECK(engine.generate(bad_idx, st, nullptr, &err) == -EINVAL);
	}
	/* Test 5b: Malformed video span geometry, alignment, token count, and frame buffer checks return -EINVAL. */
	{
		GenerateRequest bad_grid = req_a;
		bad_grid.image_spans[0].grid_h = 1u;
		bad_grid.image_spans[0].grid_w =
			4u; /* product matches n_tokens=4, but grid_h/w mismatch 2x2 */
		RunStats st;
		CHECK(engine.generate(bad_grid, st, nullptr, &err) == -EINVAL);
	}
	{
		GenerateRequest bad_align = req_a;
		bad_align.image_spans[0].slice_offset =
			2u; /* 2 + 4 <= 8, but not a multiple of slice_tokens=4 */
		RunStats st;
		CHECK(engine.generate(bad_align, st, nullptr, &err) == -EINVAL);
	}
	{
		GenerateRequest bad_ntok = req_a;
		bad_ntok.image_spans[0].n_tokens = 2u; /* != grid_t(1) * slice_tokens(4) */
		RunStats st;
		CHECK(engine.generate(bad_ntok, st, nullptr, &err) == -EINVAL);
	}
	{
		GenerateRequest bad_gt = req_a;
		bad_gt.image_spans[0].grid_t = 0u;
		RunStats st;
		CHECK(engine.generate(bad_gt, st, nullptr, &err) == -EINVAL);
	}
	{
		GenerateRequest bad_rgb = req_a;
		bad_rgb.videos[0].frames[1].rgb.pop_back();
		RunStats st;
		CHECK(engine.generate(bad_rgb, st, nullptr, &err) == -EINVAL);
	}

	/* Test 6: Multi-chunk (prefill_chunk = 5u) parity against unchunked execution across mid-slice and cross-slice boundaries. */
	{
		EngineOptions eo_chunk = eo;
		eo_chunk.prefill_chunk = 5u;
		eo_chunk.prefill_chunk_explicit = true;
		eo_chunk.prefix_cache_slots = 0u;
		eo_chunk.prefix_cache_mb = 0u;

		DualGpuEngine chunk_engine;
		REQUIRE(chunk_engine.init(eo_chunk, &err) == 0);

		RunStats s_chunk;
		CHECK_MSG(chunk_engine.generate(req_a, s_chunk, nullptr, &err) == 0, err);
		CHECK(s_chunk.generated_ids == s1.generated_ids);
		REQUIRE(s_chunk.last_logits.size() == s1.last_logits.size());
		float max_diff_a = 0.0f;
		for (size_t i = 0u; i < s_chunk.last_logits.size(); i++)
			max_diff_a = std::max(
				max_diff_a, std::fabs(s_chunk.last_logits[i] - s1.last_logits[i]));
		CHECK(max_diff_a <= 1e-5f);

		/* Also build a compact multi-slice prompt where slice 0 and slice 1 are 1 token apart so one 5-token chunk spans both slices. */
		GenerateRequest req_cross;
		const int32_t video_pad_id =
			engine.tokenizer().find_special_token_id("<|video_pad|>");
		const int32_t vis_start_id =
			engine.tokenizer().find_special_token_id("<|vision_start|>");
		const int32_t vis_end_id =
			engine.tokenizer().find_special_token_id("<|vision_end|>");
		REQUIRE(video_pad_id >= 0 && vis_start_id >= 0 && vis_end_id >= 0);

		req_cross.prompt_ids = {
			vis_start_id, video_pad_id, video_pad_id, video_pad_id,
			video_pad_id, vis_end_id,   video_pad_id, video_pad_id,
			video_pad_id, video_pad_id, vis_end_id,
		};
		const std::vector<int32_t> tail_ids = engine.tokenizer().encode("describe", false);
		req_cross.prompt_ids.insert(req_cross.prompt_ids.end(), tail_ids.begin(),
		                            tail_ids.end());

		VisionImageSpan sp0;
		sp0.token_offset = 1u;
		sp0.n_tokens = 4u;
		sp0.grid_t = 1u;
		sp0.grid_h = 2u;
		sp0.grid_w = 2u;
		sp0.is_video = true;
		sp0.video_index = 0u;
		sp0.slice_offset = 0u;

		VisionImageSpan sp1 = sp0;
		sp1.token_offset =
			6u; /* Chunk [5, 10) covers vis_end(5) + sp1[0..3](6..9), while [0,5) covers sp0[0..3](1..4) */
		sp1.slice_offset = 4u;

		/* Also shift by 2 prefix tokens so chunk [5, 10) straddles sp0[2..3](5..6), vis_end(7), sp1[0..1](8..9). */
		req_cross.prompt_ids.insert(req_cross.prompt_ids.begin(),
		                            {vis_start_id, vis_start_id});
		sp0.token_offset += 2u;
		sp1.token_offset += 2u;

		req_cross.image_spans = {sp0, sp1};
		req_cross.videos = {vid_a};
		req_cross.video_details = {VisionDetailLevel::Auto};
		req_cross.max_tokens = 4u;

		engine.clear_prefix_cache();
		RunStats s_unchunked_cross;
		CHECK_MSG(engine.generate(req_cross, s_unchunked_cross, nullptr, &err) == 0, err);
		RunStats s_chunked_cross;
		CHECK_MSG(chunk_engine.generate(req_cross, s_chunked_cross, nullptr, &err) == 0,
		          err);
		CHECK(s_chunked_cross.generated_ids == s_unchunked_cross.generated_ids);
		REQUIRE(s_chunked_cross.last_logits.size() == s_unchunked_cross.last_logits.size());
		float max_diff_cross = 0.0f;
		for (size_t i = 0u; i < s_chunked_cross.last_logits.size(); i++) {
			max_diff_cross = std::max(max_diff_cross,
			                          std::fabs(s_chunked_cross.last_logits[i] -
			                                    s_unchunked_cross.last_logits[i]));
		}
		CHECK(max_diff_cross <= 1e-5f);

		chunk_engine.shutdown();
	}

	/* Test 7: All-zero sha256 auto-hash & image-vs-video cache/prefix-key domain separation. */
	{
		EngineOptions eo_iso = eo;
		eo_iso.prefix_cache_slots = 4u;
		eo_iso.prefix_cache_mb = 64u;
		eo_iso.vision_cache_mb = 64u;
		DualGpuEngine iso_engine;
		REQUIRE(iso_engine.init(eo_iso, &err) == 0);

		const DecodedImage img_same = make_image(16u, 16u, 901u);
		DecodedVideo vid_1f;
		vid_1f.source_fps = 1.0;
		vid_1f.duration_sec = 1.0;
		vid_1f.frames = {img_same};
		vid_1f.timestamps_sec = {0.0};
		vision_compute_video_sha256(vid_1f);

		const std::vector<ChatContentPart> img_parts = {
			ChatContentPart{ChatContentPart::Kind::Image, "", 0u, 0u},
			ChatContentPart{ChatContentPart::Kind::Text, "what is this", 0u, 0u},
		};
		const std::vector<ChatContentPart> vid1_parts = {
			ChatContentPart{ChatContentPart::Kind::Video, "", 0u, 0u},
			ChatContentPart{ChatContentPart::Kind::Text, "what is this", 0u, 0u},
		};

		GenerateRequest req_img;
		REQUIRE(build_video_request(iso_engine, "what is this", {img_same}, {}, img_parts,
		                            req_img, &err));

		GenerateRequest req_img_zero = req_img;
		req_img_zero.images[0].sha256.fill(0u);

		RunStats si1;
		CHECK_MSG(iso_engine.generate(req_img, si1, nullptr, &err) == 0, err);
		{
			const VisionEmbedCacheStats cs = iso_engine.vision_embed_cache_stats();
			CHECK(cs.misses == 1u);
			CHECK(cs.hits == 0u);
			CHECK(cs.entries == 1u);
		}

		/* All-zero image sha256 auto-hashes identically and hits both VisionEmbedCache and PrefixCache. */
		RunStats si_zero;
		CHECK_MSG(iso_engine.generate(req_img_zero, si_zero, nullptr, &err) == 0, err);
		CHECK(si_zero.prefix_cache_hit);
		CHECK(si_zero.generated_ids == si1.generated_ids);
		{
			const VisionEmbedCacheStats cs = iso_engine.vision_embed_cache_stats();
			CHECK(cs.misses == 1u);
			CHECK(cs.hits == 1u);
			CHECK(cs.entries == 1u);
		}

		/* 1-frame video of the exact same pixels (grid_t == 1, n_tokens == 4) must NOT collide with still image. */
		GenerateRequest req_vid1;
		REQUIRE(build_video_request(iso_engine, "what is this", {}, {vid_1f}, vid1_parts,
		                            req_vid1, &err));
		RunStats sv1;
		CHECK_MSG(iso_engine.generate(req_vid1, sv1, nullptr, &err) == 0, err);
		{
			const VisionEmbedCacheStats cs = iso_engine.vision_embed_cache_stats();
			CHECK(cs.misses == 2u);
			CHECK(cs.hits == 1u);
			CHECK(cs.entries == 2u);
		}

		/* All-zero video sha256 + all-zero frame sha256 auto-hashes identically and hits the video cache entries. */
		GenerateRequest req_vid1_zero = req_vid1;
		req_vid1_zero.videos[0].sha256.fill(0u);
		req_vid1_zero.videos[0].frames[0].sha256.fill(0u);
		RunStats sv_zero;
		CHECK_MSG(iso_engine.generate(req_vid1_zero, sv_zero, nullptr, &err) == 0, err);
		CHECK(sv_zero.prefix_cache_hit);
		CHECK(sv_zero.generated_ids == sv1.generated_ids);
		{
			const VisionEmbedCacheStats cs = iso_engine.vision_embed_cache_stats();
			CHECK(cs.misses == 2u);
			CHECK(cs.hits == 2u);
			CHECK(cs.entries == 2u);
		}

		/* Even with identical prompt_ids and forced equal sha256, image vs. video spans must never alias in either cache. */
		iso_engine.clear_prefix_cache();
		GenerateRequest req_alias_img = req_img;
		GenerateRequest req_alias_vid = req_img;
		req_alias_vid.images.clear();
		req_alias_vid.image_details.clear();
		DecodedVideo forced_vid = vid_1f;
		forced_vid.sha256 = img_same.sha256;
		req_alias_vid.videos = {forced_vid};
		req_alias_vid.video_details = {VisionDetailLevel::Auto};
		req_alias_vid.image_spans[0].is_video = true;
		req_alias_vid.image_spans[0].image_index = 0u;
		req_alias_vid.image_spans[0].video_index = 0u;
		req_alias_vid.image_spans[0].grid_t = 1u;

		/* Populate fresh image cache under a distinct pixel seed so neither cache already holds it. */
		const DecodedImage img_fresh = make_image(16u, 16u, 902u);
		req_alias_img.images[0] = img_fresh;
		req_alias_vid.videos[0].frames[0] = img_fresh;
		req_alias_vid.videos[0].sha256 = img_fresh.sha256;

		const VisionEmbedCacheStats before_alias = iso_engine.vision_embed_cache_stats();
		RunStats sa_img, sa_vid;
		CHECK_MSG(iso_engine.generate(req_alias_img, sa_img, nullptr, &err) == 0, err);
		CHECK_MSG(iso_engine.generate(req_alias_vid, sa_vid, nullptr, &err) == 0, err);
		{
			const VisionEmbedCacheStats after_alias =
				iso_engine.vision_embed_cache_stats();
			CHECK(after_alias.misses == before_alias.misses + 2u);
			CHECK(after_alias.hits == before_alias.hits);
			CHECK(after_alias.entries == before_alias.entries + 2u);
		}
		CHECK(sa_vid.cached_prompt_tokens <= req_alias_img.image_spans[0].token_offset);

		iso_engine.shutdown();
	}

	engine.shutdown();
}

} /* namespace */

int main()
{
	std::string tmpl = "/tmp/cinder_video_sched_XXXXXX";
	char *d = ::mkdtemp(tmpl.data());
	if (!d) {
		std::fprintf(stderr, "mkdtemp failed\n");
		return 1;
	}
	const fs::path root(d);
	const fs::path model_dir = root / "qwen3_vl_synth";

	if (!create_qwen3_vl_synth_dir(model_dir)) {
		std::fprintf(stderr, "failed to create synthetic Qwen3-VL model\n");
		std::error_code ec;
		fs::remove_all(root, ec);
		return 1;
	}

	run_tests(model_dir);

	std::error_code ec;
	fs::remove_all(root, ec);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_video_scheduler: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_video_scheduler: video scheduler, DeepStack slices, cache, "
	            "prefix keys, interleaved & validation\n");
	return 0;
}
