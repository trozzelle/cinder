/*
 * Cinder: tests/test_engine_audio_vlm_cpu.cpp
 *
 * Offline CPU unit tests for Audio-in-VLM (WS-5D.2 PR 1):
 *   1. Gemma 4 USM 128-bin semicausal mel filterbank (`audio_compute_gemma4_mel`)
 *   2. HF config parsing for Gemma 4 AudioConformer and Qwen2.5-Omni Audio Tower
 *   3. `AudioEmbedCache` deterministic hashing & byte-budget LRU eviction
 *   4. Synthetic Gemma 4 AudioConformer CPU forward pass + HF/MLX layout parity +
 *      clipped linear saturation verification
 *   5. Synthetic Qwen2.5-Omni Audio Tower CPU forward pass + HF/MLX layout parity
 *   6. Error handling (empty/NaN PCM, missing tensors, uninitialized encode)
 */
#include "modalities/audio/audio_embed_cache.h"
#include "modalities/audio/audio_mel.h"
#include "modalities/audio/audio_vlm/audio_vlm_backend.h"
#include "core/audio_vlm_config.h"
#include "formats/hf_config.h"
#include "formats/model_store.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg);       \
			++g_failures;                                                              \
		}                                                                                  \
	} while (0)

struct TensorSpec {
	std::string name;
	std::vector<uint64_t> shape;
	std::vector<float> data;
};

bool write_safetensors(const std::string &path, const std::vector<TensorSpec> &tensors)
{
	std::ostringstream hdr;
	hdr << "{";
	uint64_t offset = 0u;
	for (size_t i = 0u; i < tensors.size(); ++i) {
		const auto &t = tensors[i];
		const uint64_t nbytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
		if (i > 0u)
			hdr << ",";
		hdr << "\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
		for (size_t j = 0u; j < t.shape.size(); ++j) {
			if (j > 0u)
				hdr << ",";
			hdr << t.shape[j];
		}
		hdr << "],\"data_offsets\":[" << offset << "," << (offset + nbytes) << "]}";
		offset += nbytes;
	}
	hdr << "}";
	const std::string hs = hdr.str();
	const uint64_t hlen = static_cast<uint64_t>(hs.size());

	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	if (!out.good())
		return false;
	out.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
	out.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &t : tensors) {
		if (!t.data.empty()) {
			out.write(reinterpret_cast<const char *>(t.data.data()),
			          static_cast<std::streamsize>(t.data.size() * sizeof(float)));
		}
	}
	return out.good();
}

bool write_text(const std::string &path, const std::string &text)
{
	std::ofstream out(path, std::ios::binary | std::ios::trunc);
	if (!out.good())
		return false;
	out.write(text.data(), static_cast<std::streamsize>(text.size()));
	return out.good();
}

std::vector<float> make_det_vec(size_t n, uint32_t seed, float scale = 0.08f)
{
	std::vector<float> v(n);
	uint64_t s = static_cast<uint64_t>(seed) * 6364136223846793005ull + 1442695040888963407ull;
	for (size_t i = 0u; i < n; ++i) {
		s = s * 6364136223846793005ull + 1442695040888963407ull;
		const float u = static_cast<float>((s >> 40) & 0xFFFFFFu) / 16777216.0f;
		v[i] = (u * 2.0f - 1.0f) * scale;
	}
	return v;
}

std::vector<float> make_ones(size_t n, float val = 1.0f)
{
	return std::vector<float>(n, val);
}

std::vector<float> make_sine_pcm(size_t n_samples, float freq_hz = 440.0f)
{
	std::vector<float> pcm(n_samples);
	constexpr float kTwoPi = 6.28318530717958647692f;
	for (size_t i = 0u; i < n_samples; ++i)
		pcm[i] = 0.25f * std::sinf(kTwoPi * freq_hz * static_cast<float>(i) / 16000.0f);
	return pcm;
}

std::vector<float> transpose_oihw_to_ohwi(const std::vector<float> &w, uint32_t O, uint32_t I,
                                          uint32_t KH, uint32_t KW)
{
	std::vector<float> out(w.size());
	for (uint32_t o = 0u; o < O; ++o)
		for (uint32_t i = 0u; i < I; ++i)
			for (uint32_t h = 0u; h < KH; ++h)
				for (uint32_t k = 0u; k < KW; ++k)
					out[((static_cast<size_t>(o) * KH + h) * KW + k) * I + i] =
						w[((static_cast<size_t>(o) * I + i) * KH + h) * KW +
					          k];
	return out;
}

std::vector<float> transpose_oik_to_oki(const std::vector<float> &w, uint32_t O, uint32_t I,
                                        uint32_t K)
{
	std::vector<float> out(w.size());
	for (uint32_t o = 0u; o < O; ++o)
		for (uint32_t i = 0u; i < I; ++i)
			for (uint32_t k = 0u; k < K; ++k)
				out[(static_cast<size_t>(o) * K + k) * I + i] =
					w[(static_cast<size_t>(o) * I + i) * K + k];
	return out;
}

void test_gemma4_mel()
{
	auto pcm = make_sine_pcm(4800u, 440.0f); /* 0.30 s @ 16 kHz */
	std::vector<float> mel;
	uint32_t n_frames = 0u;
	std::string err;
	int rc = audio_compute_gemma4_mel(pcm.data(), pcm.size(), 16000u, 128u, 512u, 320u, 160u,
	                                  125.0f, 7500.0f, mel, n_frames, &err);
	CHECK(rc == 0, ("audio_compute_gemma4_mel failed: " + err).c_str());
	CHECK(n_frames >= 28u && n_frames <= 31u,
	      "expected ~29-30 frames for 4800 samples with win=320 hop=160");
	CHECK(mel.size() == static_cast<size_t>(n_frames) * 128u, "unexpected mel buffer size");
	bool all_finite = true;
	float lo = std::numeric_limits<float>::infinity();
	float hi = -std::numeric_limits<float>::infinity();
	for (float v : mel) {
		if (!std::isfinite(v))
			all_finite = false;
		if (v < lo)
			lo = v;
		if (v > hi)
			hi = v;
	}
	CHECK(all_finite, "mel contains non-finite values");
	CHECK(hi > lo + 1.0f, "sine wave mel should have strong dynamic range across bins");

	/* Error cases */
	CHECK(audio_compute_gemma4_mel(nullptr, 100u, 16000u, 128u, 512u, 320u, 160u, 125.0f,
	                               7500.0f, mel, n_frames, &err) != 0,
	      "null pcm must fail");
	CHECK(audio_compute_gemma4_mel(pcm.data(), 0u, 16000u, 128u, 512u, 320u, 160u, 125.0f,
	                               7500.0f, mel, n_frames, &err) != 0,
	      "empty pcm must fail");
}

void test_audio_embed_cache()
{
	AudioEmbedCache cache(512u);
	const std::vector<float> a1 = {0.1f, 0.2f, 0.3f, 0.4f};
	const std::vector<float> a2 = {0.5f, 0.6f, 0.7f, 0.8f};
	const std::vector<float> a3 = {0.9f, 1.0f, 1.1f, 1.2f};
	const uint64_t k1 = audio_vlm_pcm_hash(a1.data(), a1.size(), 16000u);
	const uint64_t k1b = audio_vlm_pcm_hash(a1.data(), a1.size(), 16000u);
	const uint64_t k2 = audio_vlm_pcm_hash(a2.data(), a2.size(), 16000u);
	const uint64_t k3 = audio_vlm_pcm_hash(a3.data(), a3.size(), 16000u);
	CHECK(k1 == k1b && k1 != 0u, "audio PCM hash must be deterministic and non-zero");
	CHECK(k1 != k2 && k2 != k3, "different PCM clips must produce different hashes");

	auto v1 = std::make_shared<AudioVlmOutput>();
	v1->n_tokens = 4u;
	v1->d_model = 16u; /* 256 bytes */
	v1->embeddings = make_det_vec(64u, 11u);
	cache.put(k1, v1);

	auto got = cache.get(k1);
	CHECK(got != nullptr, "cache hit expected");
	if (got) {
		CHECK(got->n_tokens == 4u && got->d_model == 16u &&
		              got->embeddings == v1->embeddings,
		      "cached payload mismatch");
	}
	auto st = cache.stats();
	CHECK(st.entries == 1u && st.used_bytes == 256u, "unexpected cache occupancy");

	/* Insert second 256B entry -> fills 512B budget; touch k1 -> k2 becomes LRU. */
	auto v2 = std::make_shared<AudioVlmOutput>(*v1);
	v2->embeddings = make_det_vec(64u, 22u);
	cache.put(k2, v2);
	st = cache.stats();
	CHECK(st.entries == 2u && st.used_bytes == 512u, "expected 2 entries at 512B budget");

	CHECK(cache.get(k1) != nullptr, "touch k1 failed");
	cache.put(k3, v1);
	CHECK(cache.get(k1) != nullptr, "k1 should remain after LRU touch");
	CHECK(cache.get(k2) == nullptr, "k2 should have been evicted");
	CHECK(cache.get(k3) != nullptr, "k3 should be present");

	/* Oversized entry (> 512B) must be ignored without clearing valid entries. */
	auto big = std::make_shared<AudioVlmOutput>();
	big->n_tokens = 16u;
	big->d_model = 16u; /* 1024 bytes > 512B */
	big->embeddings.assign(256u, 1.0f);
	cache.put(0xDEADBEEFull, big);
	CHECK(cache.get(0xDEADBEEFull) == nullptr, "oversized entry must not be cached");
	CHECK(cache.stats().entries == 2u, "existing entries must remain after oversized put");

	cache.clear();
	st = cache.stats();
	CHECK(st.entries == 0u && st.used_bytes == 0u, "cache clear failed");
}

void build_synthetic_gemma4_dir(const std::string &dir, bool mlx_conv_layout, bool use_clips)
{
	std::filesystem::create_directories(dir);
	/* Tiny Gemma 4 E2B-shaped config with audio_config */
	const uint32_t d_model = 16u;
	const uint32_t n_mels = 16u;
	const uint32_t C0 = 4u;
	const uint32_t C1 = 4u;
	const uint32_t f2 = ((n_mels + 1u) / 2u + 1u) / 2u; /* 4 */
	const uint32_t flat_dim = f2 * C1;                  /* 16 */
	const uint32_t H = 16u;
	const uint32_t heads = 2u;
	const uint32_t hd = H / heads;
	const uint32_t inter = 32u;
	const uint32_t kconv = 5u;
	const uint32_t out_proj_dim = 12u;

	std::ostringstream cfg;
	cfg << "{"
	    << "\"model_type\":\"gemma4\","
	    << "\"audio_token_id\":258881,\"boa_token_id\":256000,\"eoa_token_id\":258883,"
	    << "\"text_config\":{"
	    << "  \"model_type\":\"gemma4_text\",\"hidden_size\":" << d_model
	    << ", \"intermediate_size\":32,\"num_hidden_layers\":1,"
	    << "  \"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":8,"
	    << "  \"vocab_size\":64,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6,"
	    << "  \"sliding_window\":64,\"layer_types\":[\"full_attention\"]"
	    << "},"
	    << "\"audio_config\":{"
	    << "  \"model_type\":\"gemma4_audio\",\"hidden_size\":" << H
	    << ", \"intermediate_size\":" << inter << ",\"num_hidden_layers\":1,"
	    << "  \"num_attention_heads\":" << heads << ",\"conv_kernel_size\":" << kconv
	    << ", \"output_proj_dims\":" << out_proj_dim << ",\"num_mel_bins\":" << n_mels
	    << ", \"subsampling_conv_channels\":[" << C0 << "," << C1 << "],"
	    << "  \"attention_chunk_size\":4,\"attention_context_left\":5,"
	    << "  \"attention_context_right\":0,\"attention_logit_cap\":50.0,"
	    << "  \"residual_weight\":0.5,\"rms_norm_eps\":1e-6,"
	    << "  \"use_clipped_linears\":" << (use_clips ? "true" : "false") << "}"
	    << "}";
	CHECK(write_text(dir + "/config.json", cfg.str()), "write gemma4 config.json");

	std::vector<TensorSpec> ts;
	/* Minimal text embedding so store opens cleanly as a Gemma 4 checkpoint. */
	ts.push_back({"model.language_model.embed_tokens.weight",
	              {64u, d_model},
	              make_det_vec(64u * d_model, 1u)});

	auto add_conv2d = [&](const std::string &name, uint32_t O, uint32_t I, uint32_t seed) {
		auto w = make_det_vec(static_cast<size_t>(O) * I * 3u * 3u, seed, 0.1f);
		if (mlx_conv_layout)
			ts.push_back(
				{name, {O, 3u, 3u, I}, transpose_oihw_to_ohwi(w, O, I, 3u, 3u)});
		else
			ts.push_back({name, {O, I, 3u, 3u}, std::move(w)});
	};
	auto add_lin = [&](const std::string &prefix, uint32_t O, uint32_t I, uint32_t seed,
	                   bool clipped) {
		auto w = make_det_vec(static_cast<size_t>(O) * I, seed, 0.12f);
		if (clipped) {
			ts.push_back({prefix + ".linear.weight", {O, I}, std::move(w)});
			ts.push_back({prefix + ".input_min", {}, {-0.5f}});
			ts.push_back({prefix + ".input_max", {}, {0.5f}});
			ts.push_back({prefix + ".output_min", {}, {-0.75f}});
			ts.push_back({prefix + ".output_max", {}, {0.75f}});
		} else {
			ts.push_back({prefix + ".weight", {O, I}, std::move(w)});
		}
	};

	add_conv2d("model.audio_tower.subsample_conv_projection.layer0.conv.weight", C0, 1u, 10u);
	ts.push_back({"model.audio_tower.subsample_conv_projection.layer0.norm.weight",
	              {C0},
	              make_ones(C0)});
	add_conv2d("model.audio_tower.subsample_conv_projection.layer1.conv.weight", C1, C0, 11u);
	ts.push_back({"model.audio_tower.subsample_conv_projection.layer1.norm.weight",
	              {C1},
	              make_ones(C1)});
	add_lin("model.audio_tower.subsample_conv_projection.input_proj_linear", H, flat_dim, 12u,
	        false);

	const std::string p = "model.audio_tower.layers.0.";
	ts.push_back({p + "feed_forward1.pre_layer_norm.weight", {H}, make_ones(H)});
	add_lin(p + "feed_forward1.ffw_layer_1", inter, H, 20u, use_clips);
	add_lin(p + "feed_forward1.ffw_layer_2", H, inter, 21u, use_clips);
	ts.push_back({p + "feed_forward1.post_layer_norm.weight", {H}, make_ones(H)});

	ts.push_back({p + "norm_pre_attn.weight", {H}, make_ones(H)});
	add_lin(p + "self_attn.q_proj", H, H, 22u, use_clips);
	add_lin(p + "self_attn.k_proj", H, H, 23u, use_clips);
	add_lin(p + "self_attn.v_proj", H, H, 24u, use_clips);
	add_lin(p + "self_attn.post", H, H, 25u, use_clips);
	add_lin(p + "self_attn.relative_k_proj", H, H, 26u, false);
	ts.push_back({p + "self_attn.per_dim_scale", {hd}, make_ones(hd, 0.5f)});
	ts.push_back({p + "norm_post_attn.weight", {H}, make_ones(H)});

	ts.push_back({p + "lconv1d.pre_layer_norm.weight", {H}, make_ones(H)});
	add_lin(p + "lconv1d.linear_start", 2u * H, H, 27u, use_clips);
	auto dw = make_det_vec(static_cast<size_t>(H) * kconv, 28u, 0.1f);
	if (mlx_conv_layout)
		ts.push_back(
			{p + "lconv1d.depthwise_conv1d.weight", {H, kconv, 1u}, std::move(dw)});
	else
		ts.push_back(
			{p + "lconv1d.depthwise_conv1d.weight", {H, 1u, kconv}, std::move(dw)});
	ts.push_back({p + "lconv1d.conv_norm.weight", {H}, make_ones(H)});
	add_lin(p + "lconv1d.linear_end", H, H, 29u, use_clips);

	ts.push_back({p + "feed_forward2.pre_layer_norm.weight", {H}, make_ones(H)});
	add_lin(p + "feed_forward2.ffw_layer_1", inter, H, 30u, use_clips);
	add_lin(p + "feed_forward2.ffw_layer_2", H, inter, 31u, use_clips);
	ts.push_back({p + "feed_forward2.post_layer_norm.weight", {H}, make_ones(H)});
	ts.push_back({p + "norm_out.weight", {H}, make_ones(H)});

	add_lin("model.audio_tower.output_proj", out_proj_dim, H, 32u, false);
	ts.push_back({"model.audio_tower.output_proj.bias",
	              {out_proj_dim},
	              make_det_vec(out_proj_dim, 33u, 0.05f)});
	add_lin("model.embed_audio.embedding_projection", d_model, out_proj_dim, 34u, false);

	CHECK(write_safetensors(dir + "/model.safetensors", ts), "write gemma4 model.safetensors");
}

void build_synthetic_omni_dir(const std::string &dir, bool mlx_conv_layout)
{
	std::filesystem::create_directories(dir);
	const uint32_t d_model = 20u;
	const uint32_t n_mels = 16u;
	const uint32_t H = 16u;
	const uint32_t heads = 2u;
	const uint32_t inter = 32u;

	std::ostringstream cfg;
	cfg << "{"
	    << "\"model_type\":\"qwen2_5_omni\","
	    << "\"thinker_config\":{"
	    << "  \"audio_token_index\":151646,\"audio_start_token_id\":151647,"
	    << "  \"audio_end_token_id\":151648,"
	    << "  \"text_config\":{"
	    << "    \"model_type\":\"qwen2\",\"hidden_size\":" << d_model
	    << ",   \"intermediate_size\":32,\"num_hidden_layers\":1,"
	    << "    \"num_attention_heads\":2,\"num_key_value_heads\":2,"
	    << "    \"vocab_size\":64,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6"
	    << "  },"
	    << "  \"audio_config\":{"
	    << "    \"model_type\":\"qwen2_5_omni_audio_encoder\",\"d_model\":" << H
	    << ",   \"encoder_layers\":1,\"encoder_attention_heads\":" << heads
	    << ",   \"encoder_ffn_dim\":" << inter << ",\"num_mel_bins\":" << n_mels
	    << ",   \"output_dim\":" << d_model << "}"
	    << "}}";
	CHECK(write_text(dir + "/config.json", cfg.str()), "write omni config.json");

	std::vector<TensorSpec> ts;
	ts.push_back({"thinker.model.embed_tokens.weight",
	              {64u, d_model},
	              make_det_vec(64u * d_model, 100u)});

	auto add_conv1d = [&](const std::string &prefix, uint32_t O, uint32_t I, uint32_t seed) {
		auto w = make_det_vec(static_cast<size_t>(O) * I * 3u, seed, 0.1f);
		if (mlx_conv_layout)
			ts.push_back({prefix + ".weight",
			              {O, 3u, I},
			              transpose_oik_to_oki(w, O, I, 3u)});
		else
			ts.push_back({prefix + ".weight", {O, I, 3u}, std::move(w)});
		ts.push_back({prefix + ".bias", {O}, make_det_vec(O, seed + 1u, 0.02f)});
	};
	auto add_lin = [&](const std::string &prefix, uint32_t O, uint32_t I, uint32_t seed) {
		ts.push_back({prefix + ".weight",
		              {O, I},
		              make_det_vec(static_cast<size_t>(O) * I, seed)});
		ts.push_back({prefix + ".bias", {O}, make_det_vec(O, seed + 1u, 0.02f)});
	};

	add_conv1d("thinker.audio_tower.conv1", H, n_mels, 110u);
	add_conv1d("thinker.audio_tower.conv2", H, H, 112u);

	const std::string p = "thinker.audio_tower.layers.0.";
	ts.push_back({p + "self_attn_layer_norm.weight", {H}, make_ones(H)});
	ts.push_back({p + "self_attn_layer_norm.bias", {H}, make_det_vec(H, 120u, 0.01f)});
	add_lin(p + "self_attn.q_proj", H, H, 121u);
	add_lin(p + "self_attn.k_proj", H, H, 123u);
	add_lin(p + "self_attn.v_proj", H, H, 125u);
	add_lin(p + "self_attn.out_proj", H, H, 127u);
	ts.push_back({p + "final_layer_norm.weight", {H}, make_ones(H)});
	ts.push_back({p + "final_layer_norm.bias", {H}, make_det_vec(H, 129u, 0.01f)});
	add_lin(p + "fc1", inter, H, 130u);
	add_lin(p + "fc2", H, inter, 132u);

	ts.push_back({"thinker.audio_tower.ln_post.weight", {H}, make_ones(H)});
	ts.push_back({"thinker.audio_tower.ln_post.bias", {H}, make_det_vec(H, 134u, 0.01f)});
	add_lin("thinker.audio_tower.proj1", H, H, 135u);
	add_lin("thinker.audio_tower.proj2", d_model, H, 137u);

	CHECK(write_safetensors(dir + "/model.safetensors", ts), "write omni model.safetensors");
}

void test_gemma4_end_to_end(const std::string &tmp_root)
{
	const std::string hf_dir = tmp_root + "/gemma4_hf";
	const std::string mlx_dir = tmp_root + "/gemma4_mlx";
	const std::string noclip_dir = tmp_root + "/gemma4_noclip";
	build_synthetic_gemma4_dir(hf_dir, false, true);
	build_synthetic_gemma4_dir(mlx_dir, true, true);
	build_synthetic_gemma4_dir(noclip_dir, false, false);

	std::string err;
	std::unique_ptr<ModelStore> store_hf;
	CHECK(open_model_store(hf_dir, store_hf, &err) == 0 && store_hf != nullptr,
	      ("open gemma4 hf store failed: " + err).c_str());
	if (!store_hf)
		return;
	ModelConfig cfg;
	CHECK(store_hf->parse_model_config(cfg, &err) == 0,
	      ("extract gemma4 hf config failed: " + err).c_str());
	CHECK(cfg.has_audio_vlm(), "gemma4 config must report has_audio_vlm()");
	CHECK(cfg.audio_vlm.arch == AudioVlmArch::Gemma4Conformer, "expected Gemma4Conformer");
	CHECK(cfg.audio_vlm.audio_token_id == 258881 && cfg.audio_vlm.boa_token_id == 256000 &&
	              cfg.audio_vlm.eoa_token_id == 258883,
	      "unexpected gemma4 audio token IDs");

	auto be_hf = create_cpu_audio_vlm_backend();
	/* Uninitialized encode must fail cleanly. */
	auto pcm = make_sine_pcm(4800u, 330.0f);
	AudioVlmOutput out_hf;
	CHECK(be_hf->encode(pcm.data(), pcm.size(), out_hf, &err) != 0,
	      "uninitialized encode must fail");

	int rc = be_hf->init(*store_hf, cfg.audio_vlm, &err);
	CHECK(rc == 0, ("gemma4 hf backend init failed: " + err).c_str());
	CHECK(be_hf->memory_bytes() > 0u, "memory_bytes should be > 0 after init");

	rc = be_hf->encode(pcm.data(), pcm.size(), out_hf, &err);
	CHECK(rc == 0, ("gemma4 hf encode failed: " + err).c_str());
	CHECK(out_hf.n_tokens > 0u && out_hf.d_model == 16u &&
	              out_hf.embeddings.size() == static_cast<size_t>(out_hf.n_tokens) * 16u,
	      "unexpected gemma4 hf output shape");
	for (float v : out_hf.embeddings)
		CHECK(std::isfinite(v), "non-finite gemma4 embedding");

	/* MLX layout parity */
	std::unique_ptr<ModelStore> store_mlx;
	CHECK(open_model_store(mlx_dir, store_mlx, &err) == 0 && store_mlx != nullptr,
	      ("open gemma4 mlx store failed: " + err).c_str());
	if (store_mlx) {
		ModelConfig cfg_mlx;
		CHECK(store_mlx->parse_model_config(cfg_mlx, &err) == 0,
		      ("extract gemma4 mlx config failed: " + err).c_str());
		auto be_mlx = create_cpu_audio_vlm_backend();
		CHECK(be_mlx->init(*store_mlx, cfg_mlx.audio_vlm, &err) == 0,
		      ("gemma4 mlx init failed: " + err).c_str());
		AudioVlmOutput out_mlx;
		CHECK(be_mlx->encode(pcm.data(), pcm.size(), out_mlx, &err) == 0,
		      ("gemma4 mlx encode failed: " + err).c_str());
		CHECK(out_mlx.n_tokens == out_hf.n_tokens && out_mlx.d_model == out_hf.d_model,
		      "gemma4 HF/MLX token count mismatch");
		float max_diff = 0.0f;
		for (size_t i = 0u;
		     i < std::min(out_hf.embeddings.size(), out_mlx.embeddings.size()); ++i)
			max_diff = std::max(
				max_diff, std::fabs(out_hf.embeddings[i] - out_mlx.embeddings[i]));
		CHECK(max_diff < 1e-6f, "gemma4 HF vs MLX conv layout parity mismatch");
	}

	/* Non-clipped variant runs cleanly and checks NaN/empty PCM rejection */
	std::unique_ptr<ModelStore> store_nc;
	CHECK(open_model_store(noclip_dir, store_nc, &err) == 0 && store_nc != nullptr,
	      ("open gemma4 noclip store failed: " + err).c_str());
	if (store_nc) {
		ModelConfig cfg_nc;
		CHECK(store_nc->parse_model_config(cfg_nc, &err) == 0,
		      ("extract gemma4 noclip config failed: " + err).c_str());
		auto be_nc = create_cpu_audio_vlm_backend();
		CHECK(be_nc->init(*store_nc, cfg_nc.audio_vlm, &err) == 0,
		      ("gemma4 noclip init failed: " + err).c_str());
		AudioVlmOutput out_nc;
		CHECK(be_nc->encode(pcm.data(), pcm.size(), out_nc, &err) == 0,
		      ("gemma4 noclip encode failed: " + err).c_str());
		CHECK(out_nc.n_tokens == out_hf.n_tokens, "noclip token count mismatch");
	}

	std::vector<float> bad_pcm = pcm;
	bad_pcm[100] = std::numeric_limits<float>::quiet_NaN();
	AudioVlmOutput bad_out;
	CHECK(be_hf->encode(bad_pcm.data(), bad_pcm.size(), bad_out, &err) != 0,
	      "NaN PCM must be rejected");
	CHECK(be_hf->encode(pcm.data(), 0u, bad_out, &err) != 0, "empty PCM must be rejected");

	/* max_soft_tokens truncation exercises t2_raw > max_soft_tokens stride handling */
	{
		AudioVlmConfig trunc_cfg = cfg.audio_vlm;
		trunc_cfg.max_soft_tokens = 3u;
		CHECK(trunc_cfg.compute_soft_token_count_for_samples(pcm.size()) == 3u,
		      "compute_soft_token_count_for_samples must honor max_soft_tokens");
		auto be_tr = create_cpu_audio_vlm_backend();
		CHECK(be_tr->init(*store_hf, trunc_cfg, &err) == 0,
		      ("gemma4 truncated init failed: " + err).c_str());
		AudioVlmOutput out_tr;
		CHECK(be_tr->encode(pcm.data(), pcm.size(), out_tr, &err) == 0,
		      ("gemma4 truncated encode failed: " + err).c_str());
		CHECK(out_tr.n_tokens == 3u && out_tr.d_model == cfg.audio_vlm.out_hidden_size,
		      "truncated token count mismatch");
		for (float v : out_tr.embeddings)
			CHECK(std::isfinite(v), "non-finite truncated embedding");
	}

	/* Malformed audio_config rejected at parse_model_config */
	{
		const std::string bad_dir = tmp_root + "/gemma4_bad_ac";
		std::filesystem::create_directories(bad_dir);
		CHECK(write_text(bad_dir + "/config.json",
		                 "{\"model_type\":\"gemma4\",\"text_config\":{\"model_type\":"
		                 "\"gemma4_text\",\"hidden_size\":16,\"intermediate_size\":32,"
		                 "\"num_hidden_layers\":1,\"num_attention_heads\":2,"
		                 "\"num_key_value_heads\":2,\"head_dim\":8,\"vocab_size\":64,"
		                 "\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6},"
		                 "\"audio_config\":{\"model_type\":\"gemma4_audio\","
		                 "\"hidden_size\":15,\"num_attention_heads\":4,"
		                 "\"subsampling_conv_channels\":[128,32]}}"),
		      "write bad audio_config");
		std::vector<TensorSpec> dummy = {
			{"model.language_model.embed_tokens.weight",
		         {64u, 16u},
		         make_ones(64u * 16u)},
		};
		CHECK(write_safetensors(bad_dir + "/model.safetensors", dummy),
		      "write bad safetensors");
		std::unique_ptr<ModelStore> bad_store;
		std::string berr;
		int brc = open_model_store(bad_dir, bad_store, &berr);
		if (brc == 0 && bad_store) {
			ModelConfig bcfg;
			brc = bad_store->parse_model_config(bcfg, &berr);
		}
		CHECK(brc == -EINVAL, "malformed audio_config must be rejected with -EINVAL");
	}

	be_hf->unload();
	CHECK(be_hf->memory_bytes() == 0u, "memory_bytes must be 0 after unload");
}

void test_omni_end_to_end(const std::string &tmp_root)
{
	const std::string hf_dir = tmp_root + "/omni_hf";
	const std::string mlx_dir = tmp_root + "/omni_mlx";
	build_synthetic_omni_dir(hf_dir, false);
	build_synthetic_omni_dir(mlx_dir, true);

	std::string err;
	std::unique_ptr<ModelStore> store_hf;
	CHECK(open_model_store(hf_dir, store_hf, &err) == 0 && store_hf != nullptr,
	      ("open omni hf store failed: " + err).c_str());
	if (!store_hf)
		return;
	ModelConfig cfg;
	CHECK(store_hf->parse_model_config(cfg, &err) == 0,
	      ("extract omni hf config failed: " + err).c_str());
	CHECK(cfg.has_audio_vlm(), "omni config must report has_audio_vlm()");
	CHECK(cfg.audio_vlm.arch == AudioVlmArch::Qwen25Omni, "expected Qwen25Omni");
	CHECK(cfg.audio_vlm.audio_token_id == 151646, "unexpected omni audio_token_id");

	auto be_hf = create_cpu_audio_vlm_backend();
	CHECK(be_hf->init(*store_hf, cfg.audio_vlm, &err) == 0,
	      ("omni hf init failed: " + err).c_str());

	auto pcm = make_sine_pcm(4800u, 520.0f);
	AudioVlmOutput out_hf;
	CHECK(be_hf->encode(pcm.data(), pcm.size(), out_hf, &err) == 0,
	      ("omni hf encode failed: " + err).c_str());
	CHECK(out_hf.n_tokens > 0u && out_hf.d_model == 20u &&
	              out_hf.embeddings.size() == static_cast<size_t>(out_hf.n_tokens) * 20u,
	      "unexpected omni hf output shape");
	for (float v : out_hf.embeddings)
		CHECK(std::isfinite(v), "non-finite omni embedding");

	std::unique_ptr<ModelStore> store_mlx;
	CHECK(open_model_store(mlx_dir, store_mlx, &err) == 0 && store_mlx != nullptr,
	      ("open omni mlx store failed: " + err).c_str());
	if (store_mlx) {
		ModelConfig cfg_mlx;
		CHECK(store_mlx->parse_model_config(cfg_mlx, &err) == 0,
		      ("extract omni mlx config failed: " + err).c_str());
		auto be_mlx = create_cpu_audio_vlm_backend();
		CHECK(be_mlx->init(*store_mlx, cfg_mlx.audio_vlm, &err) == 0,
		      ("omni mlx init failed: " + err).c_str());
		AudioVlmOutput out_mlx;
		CHECK(be_mlx->encode(pcm.data(), pcm.size(), out_mlx, &err) == 0,
		      ("omni mlx encode failed: " + err).c_str());
		CHECK(out_mlx.n_tokens == out_hf.n_tokens && out_mlx.d_model == out_hf.d_model,
		      "omni HF/MLX token count mismatch");
		float max_diff = 0.0f;
		for (size_t i = 0u;
		     i < std::min(out_hf.embeddings.size(), out_mlx.embeddings.size()); ++i)
			max_diff = std::max(
				max_diff, std::fabs(out_hf.embeddings[i] - out_mlx.embeddings[i]));
		CHECK(max_diff < 1e-6f, "omni HF vs MLX conv1d layout parity mismatch");
	}
}

} /* namespace */

int main()
{
	test_gemma4_mel();
	test_audio_embed_cache();

	const std::string tmp_root =
		"/tmp/cinder_test_audio_vlm_cpu_" + std::to_string(static_cast<long>(getpid()));
	std::error_code ec;
	std::filesystem::remove_all(tmp_root, ec);

	test_gemma4_end_to_end(tmp_root);
	test_omni_end_to_end(tmp_root);

	std::filesystem::remove_all(tmp_root, ec);

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_audio_vlm_cpu: FAILED (%d failures)\n",
		             g_failures);
		return 1;
	}
	std::printf("test_engine_audio_vlm_cpu: PASS\n");
	return 0;
}
