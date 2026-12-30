/*
 * Cinder: tests/test_engine_audio_vlm_metal.cpp
 *
 * Live Apple Silicon Metal 4 parity and lifecycle tests for MetalAudioVlmBackend:
 *   - Google Gemma 4 USM AudioConformer (multi-layer, clipped & unclipped, HF & MLX layouts)
 *   - Qwen2.5-Omni Audio Tower (multi-layer, HF & MLX layouts)
 *   - CPU vs Metal 4 parity: max abs diff < 5e-3, cosine similarity >= 0.9999
 *   - Variable-length scratch growth & reuse across multiple encode() calls
 *   - Non-finite / empty PCM rejection and unload() memory accounting
 */
#include "modalities/audio/audio_vlm/audio_vlm_backend.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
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
	std::string hstr = hdr.str();
	while ((hstr.size() % 8u) != 0u)
		hstr.push_back(' ');

	std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
	if (!ofs)
		return false;
	const uint64_t hlen = hstr.size();
	ofs.write(reinterpret_cast<const char *>(&hlen), 8);
	ofs.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
	for (const auto &t : tensors) {
		if (!t.data.empty()) {
			ofs.write(reinterpret_cast<const char *>(t.data.data()),
			          static_cast<std::streamsize>(t.data.size() * sizeof(float)));
		}
	}
	return static_cast<bool>(ofs);
}

bool write_text(const std::string &path, const std::string &txt)
{
	std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
	if (!ofs)
		return false;
	ofs.write(txt.data(), static_cast<std::streamsize>(txt.size()));
	return static_cast<bool>(ofs);
}

std::vector<float> make_det_vec(size_t n, uint32_t seed, float scale = 0.08f)
{
	std::vector<float> v(n);
	uint32_t s = seed ^ 0x9e3779b9u;
	for (size_t i = 0u; i < n; ++i) {
		s = s * 1664525u + 1013904223u;
		const float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
		v[i] = u * scale;
	}
	return v;
}

std::vector<float> make_ones(size_t n)
{
	return std::vector<float>(n, 1.0f);
}

std::vector<float> make_sine_pcm(size_t n, float freq_hz)
{
	std::vector<float> pcm(n);
	constexpr double kTwoPi = 6.28318530717958647692;
	for (size_t i = 0u; i < n; ++i) {
		pcm[i] =
			static_cast<float>(0.35 * std::sin(kTwoPi * freq_hz * i / 16000.0) +
		                           0.15 * std::cos(kTwoPi * (freq_hz * 1.7) * i / 16000.0));
	}
	return pcm;
}

std::vector<float> transpose_oihw_to_ohwi(const std::vector<float> &src, uint32_t O, uint32_t I,
                                          uint32_t KH, uint32_t KW)
{
	std::vector<float> dst(src.size());
	for (uint32_t o = 0u; o < O; ++o)
		for (uint32_t i = 0u; i < I; ++i)
			for (uint32_t h = 0u; h < KH; ++h)
				for (uint32_t w = 0u; w < KW; ++w)
					dst[((static_cast<size_t>(o) * KH + h) * KW + w) * I + i] =
						src[((static_cast<size_t>(o) * I + i) * KH + h) *
					                    KW +
					            w];
	return dst;
}

std::vector<float> transpose_oik_to_oki(const std::vector<float> &src, uint32_t O, uint32_t I,
                                        uint32_t K)
{
	std::vector<float> dst(src.size());
	for (uint32_t o = 0u; o < O; ++o)
		for (uint32_t i = 0u; i < I; ++i)
			for (uint32_t k = 0u; k < K; ++k)
				dst[(static_cast<size_t>(o) * K + k) * I + i] =
					src[(static_cast<size_t>(o) * I + i) * K + k];
	return dst;
}

void check_parity(const AudioVlmOutput &cpu, const AudioVlmOutput &gpu, const char *label)
{
	CHECK(cpu.n_tokens == gpu.n_tokens && cpu.d_model == gpu.d_model &&
	              cpu.embeddings.size() == gpu.embeddings.size(),
	      label);
	if (cpu.embeddings.size() != gpu.embeddings.size() || cpu.embeddings.empty())
		return;
	double dot = 0.0, na = 0.0, nb = 0.0;
	float max_abs = 0.0f;
	for (size_t i = 0u; i < cpu.embeddings.size(); ++i) {
		const float a = cpu.embeddings[i];
		const float b = gpu.embeddings[i];
		CHECK(std::isfinite(b), label);
		max_abs = std::max(max_abs, std::fabs(a - b));
		dot += static_cast<double>(a) * static_cast<double>(b);
		na += static_cast<double>(a) * static_cast<double>(a);
		nb += static_cast<double>(b) * static_cast<double>(b);
	}
	const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
	if (max_abs >= 5e-3f || cos_sim < 0.9999) {
		std::fprintf(stderr, "PARITY FAIL [%s]: max_abs=%.6g cos=%.8f\n", label, max_abs,
		             cos_sim);
		++g_failures;
	}
}

void build_synthetic_gemma4_dir(const std::string &dir, bool mlx_conv_layout, bool use_clips,
                                uint32_t n_layers)
{
	std::filesystem::create_directories(dir);
	const uint32_t d_model = 48u;
	const uint32_t n_mels = 16u;
	const uint32_t c0 = 16u;
	const uint32_t c1 = 8u;
	const uint32_t H = 64u;
	const uint32_t heads = 4u;
	const uint32_t hd = H / heads;
	const uint32_t inter = 128u;
	const uint32_t out_proj_dim = 48u;
	const uint32_t f2 = ((n_mels + 1u) / 2u + 1u) / 2u;

	std::ostringstream cfg;
	cfg << "{"
	    << "\"model_type\":\"gemma4\","
	    << "\"audio_token_id\":256001,\"boa_token_id\":256000,\"eoa_token_id\":256002,"
	    << "\"text_config\":{"
	    << "  \"model_type\":\"gemma4_text\",\"hidden_size\":" << d_model
	    << ", \"intermediate_size\":64,\"num_hidden_layers\":1,"
	    << "  \"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":24,"
	    << "  \"vocab_size\":64,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6"
	    << "},"
	    << "\"audio_config\":{"
	    << "  \"model_type\":\"gemma4_audio\",\"hidden_size\":" << H
	    << ", \"num_hidden_layers\":" << n_layers << ", \"num_attention_heads\":" << heads
	    << ", \"intermediate_size\":" << inter << ", \"conv_kernel_size\":5"
	    << ", \"output_proj_dims\":" << out_proj_dim << ", \"attention_chunk_size\":6"
	    << ", \"attention_context_left\":6,\"attention_context_right\":2"
	    << ", \"attention_logit_cap\":50.0,\"residual_weight\":0.5,\"rms_norm_eps\":1e-6"
	    << ", \"use_clipped_linears\":" << (use_clips ? "true" : "false")
	    << ", \"subsampling_conv_channels\":[" << c0 << "," << c1 << "]"
	    << ", \"num_mel_bins\":" << n_mels << "}}";
	CHECK(write_text(dir + "/config.json", cfg.str()), "write gemma4 config.json");

	std::vector<TensorSpec> ts;
	ts.push_back({"model.language_model.embed_tokens.weight",
	              {64u, d_model},
	              make_det_vec(64u * d_model, 1u)});

	auto add_conv2d = [&](const std::string &prefix, uint32_t O, uint32_t I, uint32_t seed) {
		auto w = make_det_vec(static_cast<size_t>(O) * I * 9u, seed, 0.08f);
		if (mlx_conv_layout) {
			ts.push_back({prefix + ".weight",
			              {O, 3u, 3u, I},
			              transpose_oihw_to_ohwi(w, O, I, 3u, 3u)});
		} else {
			ts.push_back({prefix + ".weight", {O, I, 3u, 3u}, std::move(w)});
		}
		ts.push_back({prefix + ".bias", {O}, make_det_vec(O, seed + 1u, 0.02f)});
	};
	auto add_lin = [&](const std::string &prefix, uint32_t O, uint32_t I, uint32_t seed,
	                   bool clipped) {
		const std::string wname =
			clipped ? (prefix + ".linear.weight") : (prefix + ".weight");
		ts.push_back(
			{wname, {O, I}, make_det_vec(static_cast<size_t>(O) * I, seed, 0.06f)});
		if (clipped) {
			ts.push_back({prefix + ".input_min", {1u}, {-4.0f}});
			ts.push_back({prefix + ".input_max", {1u}, {4.0f}});
			ts.push_back({prefix + ".output_min", {1u}, {-4.0f}});
			ts.push_back({prefix + ".output_max", {1u}, {4.0f}});
		}
	};

	add_conv2d("model.audio_tower.subsample_conv_projection.layer0.conv", c0, 1u, 10u);
	ts.push_back({"model.audio_tower.subsample_conv_projection.layer0.norm.weight",
	              {c0},
	              make_ones(c0)});
	add_conv2d("model.audio_tower.subsample_conv_projection.layer1.conv", c1, c0, 12u);
	ts.push_back({"model.audio_tower.subsample_conv_projection.layer1.norm.weight",
	              {c1},
	              make_ones(c1)});
	add_lin("model.audio_tower.subsample_conv_projection.input_proj_linear", H, f2 * c1, 14u,
	        false);

	for (uint32_t l = 0u; l < n_layers; ++l) {
		const std::string p = "model.audio_tower.layers." + std::to_string(l) + ".";
		const uint32_t s0 = 100u + l * 40u;
		ts.push_back({p + "feed_forward1.pre_layer_norm.weight", {H}, make_ones(H)});
		add_lin(p + "feed_forward1.ffw_layer_1", inter, H, s0 + 1u, use_clips);
		add_lin(p + "feed_forward1.ffw_layer_2", H, inter, s0 + 2u, use_clips);
		ts.push_back({p + "feed_forward1.post_layer_norm.weight", {H}, make_ones(H)});

		ts.push_back({p + "norm_pre_attn.weight", {H}, make_ones(H)});
		add_lin(p + "self_attn.q_proj", H, H, s0 + 3u, use_clips);
		add_lin(p + "self_attn.k_proj", H, H, s0 + 4u, use_clips);
		add_lin(p + "self_attn.v_proj", H, H, s0 + 5u, use_clips);
		add_lin(p + "self_attn.post", H, H, s0 + 6u, use_clips);
		add_lin(p + "self_attn.relative_k_proj", H, H, s0 + 7u, false);
		ts.push_back(
			{p + "self_attn.per_dim_scale", {hd}, make_det_vec(hd, s0 + 8u, 0.2f)});
		ts.push_back({p + "norm_post_attn.weight", {H}, make_ones(H)});

		ts.push_back({p + "lconv1d.pre_layer_norm.weight", {H}, make_ones(H)});
		add_lin(p + "lconv1d.linear_start", 2u * H, H, s0 + 9u, use_clips);
		auto dw = make_det_vec(static_cast<size_t>(H) * 5u, s0 + 10u, 0.1f);
		if (mlx_conv_layout) {
			ts.push_back({p + "lconv1d.depthwise_conv1d.weight",
			              {H, 5u, 1u},
			              transpose_oik_to_oki(dw, H, 1u, 5u)});
		} else {
			ts.push_back({p + "lconv1d.depthwise_conv1d.weight",
			              {H, 1u, 5u},
			              std::move(dw)});
		}
		ts.push_back({p + "lconv1d.conv_norm.weight", {H}, make_ones(H)});
		add_lin(p + "lconv1d.linear_end", H, H, s0 + 11u, use_clips);

		ts.push_back({p + "feed_forward2.pre_layer_norm.weight", {H}, make_ones(H)});
		add_lin(p + "feed_forward2.ffw_layer_1", inter, H, s0 + 12u, use_clips);
		add_lin(p + "feed_forward2.ffw_layer_2", H, inter, s0 + 13u, use_clips);
		ts.push_back({p + "feed_forward2.post_layer_norm.weight", {H}, make_ones(H)});
		ts.push_back({p + "norm_out.weight", {H}, make_ones(H)});
	}

	add_lin("model.audio_tower.output_proj", out_proj_dim, H, 320u, false);
	ts.push_back({"model.audio_tower.output_proj.bias",
	              {out_proj_dim},
	              make_det_vec(out_proj_dim, 321u, 0.05f)});
	add_lin("model.embed_audio.embedding_projection", d_model, out_proj_dim, 322u, false);

	CHECK(write_safetensors(dir + "/model.safetensors", ts), "write gemma4 model.safetensors");
}

void build_synthetic_omni_dir(const std::string &dir, bool mlx_conv_layout, uint32_t n_layers)
{
	std::filesystem::create_directories(dir);
	const uint32_t d_model = 48u;
	const uint32_t n_mels = 16u;
	const uint32_t H = 64u;
	const uint32_t heads = 4u;
	const uint32_t inter = 128u;

	std::ostringstream cfg;
	cfg << "{"
	    << "\"model_type\":\"qwen2_5_omni\","
	    << "\"thinker_config\":{"
	    << "  \"audio_token_index\":151646,\"audio_start_token_id\":151647,"
	    << "  \"audio_end_token_id\":151648,"
	    << "  \"text_config\":{"
	    << "    \"model_type\":\"qwen2_5_omni_text\",\"hidden_size\":" << d_model
	    << ",   \"intermediate_size\":64,\"num_hidden_layers\":1,"
	    << "    \"num_attention_heads\":2,\"num_key_value_heads\":2,"
	    << "    \"vocab_size\":64,\"max_position_embeddings\":128,\"rms_norm_eps\":1e-6"
	    << "  },"
	    << "  \"audio_config\":{"
	    << "    \"model_type\":\"qwen2_5_omni_audio_encoder\",\"d_model\":" << H
	    << ",   \"encoder_layers\":" << n_layers << ",\"encoder_attention_heads\":" << heads
	    << ",   \"encoder_ffn_dim\":" << inter << ",\"num_mel_bins\":" << n_mels
	    << ",   \"output_dim\":" << d_model << "}"
	    << "}}";
	CHECK(write_text(dir + "/config.json", cfg.str()), "write omni config.json");

	std::vector<TensorSpec> ts;
	ts.push_back({"thinker.model.embed_tokens.weight",
	              {64u, d_model},
	              make_det_vec(64u * d_model, 400u)});

	auto add_conv1d = [&](const std::string &prefix, uint32_t O, uint32_t I, uint32_t seed) {
		auto w = make_det_vec(static_cast<size_t>(O) * I * 3u, seed, 0.08f);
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
		              make_det_vec(static_cast<size_t>(O) * I, seed, 0.06f)});
		ts.push_back({prefix + ".bias", {O}, make_det_vec(O, seed + 1u, 0.02f)});
	};

	add_conv1d("thinker.audio_tower.conv1", H, n_mels, 410u);
	add_conv1d("thinker.audio_tower.conv2", H, H, 412u);

	for (uint32_t l = 0u; l < n_layers; ++l) {
		const std::string p = "thinker.audio_tower.layers." + std::to_string(l) + ".";
		const uint32_t s0 = 420u + l * 20u;
		ts.push_back({p + "self_attn_layer_norm.weight", {H}, make_ones(H)});
		ts.push_back({p + "self_attn_layer_norm.bias", {H}, make_det_vec(H, s0, 0.01f)});
		add_lin(p + "self_attn.q_proj", H, H, s0 + 1u);
		add_lin(p + "self_attn.k_proj", H, H, s0 + 3u);
		add_lin(p + "self_attn.v_proj", H, H, s0 + 5u);
		add_lin(p + "self_attn.out_proj", H, H, s0 + 7u);
		ts.push_back({p + "final_layer_norm.weight", {H}, make_ones(H)});
		ts.push_back({p + "final_layer_norm.bias", {H}, make_det_vec(H, s0 + 9u, 0.01f)});
		add_lin(p + "fc1", inter, H, s0 + 10u);
		add_lin(p + "fc2", H, inter, s0 + 12u);
	}

	ts.push_back({"thinker.audio_tower.ln_post.weight", {H}, make_ones(H)});
	ts.push_back({"thinker.audio_tower.ln_post.bias", {H}, make_det_vec(H, 500u, 0.01f)});
	add_lin("thinker.audio_tower.proj1", H, H, 501u);
	add_lin("thinker.audio_tower.proj2", d_model, H, 503u);

	CHECK(write_safetensors(dir + "/model.safetensors", ts), "write omni model.safetensors");
}

void run_parity_case(const std::string &dir, const char *label)
{
	std::string err;
	std::unique_ptr<ModelStore> store;
	CHECK(open_model_store(dir, store, &err) == 0 && store != nullptr,
	      (std::string(label) + ": open_model_store failed: " + err).c_str());
	if (!store)
		return;

	ModelConfig cfg;
	CHECK(store->parse_model_config(cfg, &err) == 0,
	      (std::string(label) + ": parse_model_config failed: " + err).c_str());
	CHECK(cfg.has_audio_vlm(), label);

	auto cpu = create_cpu_audio_vlm_backend();
	auto mtl = create_metal_audio_vlm_backend();
	CHECK(std::strcmp(mtl->device_name(), "metal") == 0, "device_name must be metal");
	CHECK(cpu->init(*store, cfg.audio_vlm, &err) == 0,
	      (std::string(label) + ": cpu init failed: " + err).c_str());
	CHECK(mtl->init(*store, cfg.audio_vlm, &err) == 0,
	      (std::string(label) + ": metal init failed: " + err).c_str());
	CHECK(mtl->memory_bytes() > 0u, "metal memory_bytes must be > 0 after init");

	/* Short clip then longer clip to exercise scratch growth & reuse */
	for (size_t n_samples : {3200u, 9600u, 4800u}) {
		auto pcm = make_sine_pcm(n_samples, 440.0f);
		AudioVlmOutput out_cpu, out_mtl;
		CHECK(cpu->encode(pcm.data(), pcm.size(), out_cpu, &err) == 0,
		      (std::string(label) + ": cpu encode failed: " + err).c_str());
		CHECK(mtl->encode(pcm.data(), pcm.size(), out_mtl, &err) == 0,
		      (std::string(label) + ": metal encode failed: " + err).c_str());
		check_parity(out_cpu, out_mtl, label);
	}

	/* max_soft_tokens truncation parity (exercises t2_raw > max_soft_tokens stride) */
	{
		AudioVlmConfig trunc_cfg = cfg.audio_vlm;
		trunc_cfg.max_soft_tokens = 3u;
		auto cpu_tr = create_cpu_audio_vlm_backend();
		auto mtl_tr = create_metal_audio_vlm_backend();
		CHECK(cpu_tr->init(*store, trunc_cfg, &err) == 0,
		      (std::string(label) + ": cpu trunc init failed: " + err).c_str());
		CHECK(mtl_tr->init(*store, trunc_cfg, &err) == 0,
		      (std::string(label) + ": metal trunc init failed: " + err).c_str());
		auto pcm_tr = make_sine_pcm(6400u, 440.0f);
		AudioVlmOutput oc_tr, om_tr;
		CHECK(cpu_tr->encode(pcm_tr.data(), pcm_tr.size(), oc_tr, &err) == 0, label);
		CHECK(mtl_tr->encode(pcm_tr.data(), pcm_tr.size(), om_tr, &err) == 0, label);
		CHECK(oc_tr.n_tokens == 3u && om_tr.n_tokens == 3u, "truncated token count");
		check_parity(oc_tr, om_tr, (std::string(label) + "_trunc").c_str());
	}

	/* Error paths */
	std::vector<float> bad = make_sine_pcm(1600u, 300.0f);
	bad[42] = std::numeric_limits<float>::quiet_NaN();
	AudioVlmOutput bad_out;
	CHECK(mtl->encode(bad.data(), bad.size(), bad_out, &err) != 0, "NaN PCM must be rejected");
	CHECK(mtl->encode(bad.data(), 0u, bad_out, &err) != 0, "empty PCM must be rejected");

	mtl->unload();
	CHECK(mtl->memory_bytes() == 0u, "metal memory_bytes must be 0 after unload");
	CHECK(mtl->encode(bad.data(), 100u, bad_out, &err) != 0,
	      "encode after unload must be rejected");
}

} /* namespace */

int main()
{
	const std::string tmp_root =
		"/tmp/cinder_test_audio_vlm_metal_" + std::to_string(::getpid());
	std::filesystem::remove_all(tmp_root);
	std::filesystem::create_directories(tmp_root);

	build_synthetic_gemma4_dir(tmp_root + "/gemma4_hf_clip", false, true, 2u);
	build_synthetic_gemma4_dir(tmp_root + "/gemma4_mlx_noclip", true, false, 2u);
	build_synthetic_omni_dir(tmp_root + "/omni_hf", false, 2u);
	build_synthetic_omni_dir(tmp_root + "/omni_mlx", true, 2u);

	run_parity_case(tmp_root + "/gemma4_hf_clip", "gemma4_hf_clip");
	run_parity_case(tmp_root + "/gemma4_mlx_noclip", "gemma4_mlx_noclip");
	run_parity_case(tmp_root + "/omni_hf", "omni_hf");
	run_parity_case(tmp_root + "/omni_mlx", "omni_mlx");

	std::filesystem::remove_all(tmp_root);

	if (g_failures != 0) {
		std::fprintf(stderr, "test_engine_audio_vlm_metal: FAILED (%d failures)\n",
		             g_failures);
		return 1;
	}
	std::printf("test_engine_audio_vlm_metal: PASS\n");
	return 0;
}
