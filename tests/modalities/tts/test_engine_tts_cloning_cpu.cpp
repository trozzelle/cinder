/*
 * Cinder: tests/test_engine_tts_cloning_cpu.cpp
 *
 * Offline CPU + ASan/UBSan test suite for WS-5c.2 Qwen3-TTS Base Voice Cloning PR 1:
 *   - Base speaker_encoder_config & speech_tokenizer encoder_config parsing & validation
 *   - 24 kHz Qwen3-TTS speaker log-Mel spectrogram (radix-2 1024-pt FFT, determinism, bounds)
 *   - ADR 0002 speaker_encoder.* loading in both HF [O,I,K] and MLX [O,K,I] Conv1d layouts
 *   - ECAPA-TDNN CPU reference extraction (determinism, layout invariance, distinct audio)
 *   - Mimi 12 Hz speech_tokenizer encoder.* loading & split RVQ encoding (exact frame count)
 *   - TtsVoiceCache (SHA-256 keys, LRU eviction, named profile CRUD & validation)
 *   - End-to-end Qwen3TtsEngine Base cloning (x-vector, full ICL, cache hits, named voices)
 */
#include "modalities/audio/audio_mel.h"
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "modalities/tts/qwen3/qwen3_tts_model.h"
#include "text/tokenizer.h"
#include "modalities/tts/core/tts_backend.h"
#include "core/tts_config.h"
#include "modalities/tts/core/tts_voice_cache.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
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

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_tts_clone_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *res = mkdtemp(buf.data());
		if (res)
			path = res;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

void write_text_file(const std::filesystem::path &p, const std::string &content)
{
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(content.data(), static_cast<std::streamsize>(content.size()));
}

struct StEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_safetensors(const std::filesystem::path &p, const std::vector<StEntry> &entries)
{
	JsonValue header = JsonValue::make_object();
	uint64_t off = 0u;
	for (const auto &e : entries) {
		JsonValue info = JsonValue::make_object();
		info["dtype"] = e.dtype;
		JsonValue sh = JsonValue::make_array();
		for (uint64_t d : e.shape)
			sh.push_back(JsonValue(static_cast<int64_t>(d)));
		info["shape"] = std::move(sh);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(off)));
		off += e.bytes.size();
		offs.push_back(JsonValue(static_cast<int64_t>(off)));
		info["data_offsets"] = std::move(offs);
		header[e.name] = std::move(info);
	}
	const std::string hs = json_stringify(header);
	const uint64_t hl = static_cast<uint64_t>(hs.size());
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hl), 8);
	f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
	for (const auto &e : entries) {
		if (!e.bytes.empty())
			f.write(reinterpret_cast<const char *>(e.bytes.data()),
			        static_cast<std::streamsize>(e.bytes.size()));
	}
}

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.05f)
{
	std::vector<float> out(n);
	uint32_t s = seed ? seed : 1u;
	for (size_t i = 0u; i < n; ++i) {
		s = s * 1664525u + 1013904223u;
		const float u = static_cast<float>(s >> 8) / static_cast<float>(1u << 24);
		out[i] = (u * 2.0f - 1.0f) * scale;
	}
	return out;
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(float));
	if (!v.empty())
		std::memcpy(out.data(), v.data(), out.size());
	return out;
}

void push_f32(std::vector<StEntry> &list, const std::string &name,
              const std::vector<uint64_t> &shape, const std::vector<float> &v)
{
	list.push_back({name, "F32", shape, f32_bytes(v)});
}

/* Transpose [O, I, K] -> [O, K, I] for MLX Conv1d layout testing. */
std::vector<float> transpose_oik_to_oki(const std::vector<float> &oik, uint32_t O, uint32_t I,
                                        uint32_t K)
{
	std::vector<float> oki(oik.size());
	for (uint32_t o = 0u; o < O; ++o) {
		for (uint32_t i = 0u; i < I; ++i) {
			for (uint32_t k = 0u; k < K; ++k) {
				oki[(static_cast<size_t>(o) * K + k) * I + i] =
					oik[(static_cast<size_t>(o) * I + i) * K + k];
			}
		}
	}
	return oki;
}

void push_conv(std::vector<StEntry> &list, const std::string &prefix, uint32_t O, uint32_t I,
               uint32_t K, bool mlx_layout, uint32_t &seed, bool with_bias = true)
{
	auto w = det_vec(static_cast<size_t>(O) * I * K, seed++, 0.04f);
	if (mlx_layout) {
		auto wt = transpose_oik_to_oki(w, O, I, K);
		push_f32(list, prefix + ".weight", {O, K, I}, wt);
	} else {
		push_f32(list, prefix + ".weight", {O, I, K}, w);
	}
	if (with_bias)
		push_f32(list, prefix + ".bias", {O}, det_vec(O, seed++, 0.01f));
}

void push_lin(std::vector<StEntry> &list, const std::string &prefix, uint32_t O, uint32_t I,
              bool with_bias, uint32_t &seed)
{
	push_f32(list, prefix + ".weight", {O, I}, det_vec(static_cast<size_t>(O) * I, seed++));
	if (with_bias)
		push_f32(list, prefix + ".bias", {O}, det_vec(O, seed++, 0.01f));
}

/* Build a complete tiny synthetic Qwen3-TTS Base checkpoint (Talker + CP + SpeakerEnc + Mimi Enc/Dec). */
void build_tiny_base_checkpoint(const std::filesystem::path &dir, bool mlx_spk_conv_layout,
                                bool is_base_mode = true)
{
	std::filesystem::create_directories(dir / "speech_tokenizer");

	/* Tiny dimensions that satisfy Qwen3TtsConfig::valid() cleanly */
	const uint32_t H = 16u;
	const uint32_t TH = 16u;
	const uint32_t INTER = 32u;
	const uint32_t NL = 1u;
	const uint32_t NH = 2u;
	const uint32_t NKV = 2u;
	const uint32_t HD = 8u;
	const uint32_t VOCAB = 1040u;
	const uint32_t TVOCAB = 64u;
	const uint32_t CP_VOCAB = 16u;
	const uint32_t G = 3u; /* 1 semantic + 2 acoustic codebooks */

	/* Speaker encoder tiny dims */
	const uint32_t SPK_MEL = 8u;
	const uint32_t SPK_C = 8u;
	const uint32_t SPK_C4 = 24u;
	const uint32_t SPK_SCALE = 4u;
	const uint32_t SPK_SE = 4u;
	const uint32_t SPK_ATTN = 6u;

	/* Speech tokenizer tiny dims: decode upsample = 2 * (4 * 2) = 16; encode downsample = (4 * 2) * 2 = 16 */
	const uint32_t DEC_CB_DIM = 8u;
	const uint32_t DEC_VQ_DIM = 4u;
	const uint32_t DEC_CB_SZ = 16u;
	const uint32_t DEC_LAT = 8u;
	const uint32_t DEC_DIM = 16u;
	const uint32_t DEC_H = 8u;
	const uint32_t DEC_INTER = 16u;

	const uint32_t ENC_FILTERS = 4u;
	const uint32_t ENC_COMP = 2u;
	const uint32_t ENC_H = 8u;
	const uint32_t ENC_INTER = 16u;
	const uint32_t ENC_CB_DIM = 4u;
	const uint32_t ENC_CB_SZ = 16u;

	/* config.json */
	std::string mode_str = is_base_mode ? "base" : "custom_voice";
	std::string cfg_json = R"({
  "model_type": "qwen3_tts",
  "tts_model_type": ")" + mode_str +
	                       R"(",
  "tts_model_size": "0b6",
  "im_start_token_id": 1,
  "im_end_token_id": 2,
  "assistant_token_id": 3,
  "tts_bos_token_id": 4,
  "tts_eos_token_id": 5,
  "tts_pad_token_id": 6,
  "speaker_encoder_config": {
    "enc_dim": 16,
    "sample_rate": 24000,
    "mel_dim": 8,
    "enc_channels": [8, 8, 8, 8, 24],
    "enc_kernel_sizes": [5, 3, 3, 3, 1],
    "enc_dilations": [1, 2, 3, 4, 1],
    "enc_attention_channels": 6,
    "enc_res2net_scale": 4,
    "enc_se_channels": 4
  },
  "talker_config": {
    "hidden_size": 16,
    "text_hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "vocab_size": 1040,
    "text_vocab_size": 64,
    "max_position_embeddings": 256,
    "num_code_groups": 3,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "codec_pad_id": 1024,
    "codec_bos_id": 1025,
    "codec_eos_token_id": 1026,
    "codec_think_id": 1027,
    "codec_nothink_id": 1028,
    "codec_think_bos_id": 1029,
    "codec_think_eos_id": 1030,
    "spk_id": {"vivian": 1031},
    "codec_language_id": {"english": 1032},
    "code_predictor_config": {
      "hidden_size": 16,
      "intermediate_size": 32,
      "num_hidden_layers": 1,
      "num_attention_heads": 2,
      "num_key_value_heads": 2,
      "head_dim": 8,
      "vocab_size": 16,
      "num_code_groups": 3,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000.0
    }
  }
})";
	write_text_file(dir / "config.json", cfg_json);

	/* Minimal tokenizer.json */
	std::string tok_json = R"({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {
      "<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "assistant": 3,
      "<tts_bos>": 4, "<tts_eos>": 5, "<tts_pad>": 6, "\n": 7,
      "h": 8, "e": 9, "l": 10, "o": 11, " ": 12, "w": 13, "r": 14, "d": 15,
      "a": 16, "b": 17, "c": 18, "u": 19, "s": 20, "t": 21
    },
    "merges": []
  },
  "added_tokens": []
})";
	write_text_file(dir / "tokenizer.json", tok_json);

	/* speech_tokenizer/config.json */
	std::string st_cfg = R"({
  "output_sample_rate": 24000,
  "decode_upsample_rate": 16,
  "input_sample_rate": 24000,
  "encode_downsample_rate": 16,
  "encoder_valid_num_quantizers": 3,
  "decoder_config": {
    "codebook_dim": 8,
    "codebook_size": 16,
    "latent_dim": 8,
    "decoder_dim": 16,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "sliding_window": 16,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "upsampling_ratios": [2],
    "upsample_rates": [4, 2]
  },
  "encoder_config": {
    "sampling_rate": 24000,
    "num_semantic_quantizers": 1,
    "codebook_size": 16,
    "codebook_dim": 4,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "num_filters": 4,
    "compress": 2,
    "kernel_size": 7,
    "last_kernel_size": 3,
    "residual_kernel_size": 3,
    "sliding_window": 16,
    "norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "upsampling_ratios": [4, 2]
  }
})";
	write_text_file(dir / "speech_tokenizer" / "config.json", st_cfg);

	/* Main model.safetensors: talker.* + speaker_encoder.* */
	std::vector<StEntry> main_st;
	uint32_t seed = 100u;
	push_f32(main_st, "talker.model.text_embedding.weight", {TVOCAB, TH},
	         det_vec(static_cast<size_t>(TVOCAB) * TH, seed++));
	push_lin(main_st, "talker.text_projection.linear_fc1", TH, TH, true, seed);
	push_lin(main_st, "talker.text_projection.linear_fc2", H, TH, true, seed);
	push_f32(main_st, "talker.model.codec_embedding.weight", {VOCAB, H},
	         det_vec(static_cast<size_t>(VOCAB) * H, seed++));
	for (uint32_t l = 0u; l < NL; ++l) {
		const std::string p = "talker.model.layers." + std::to_string(l) + ".";
		push_f32(main_st, p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
		push_f32(main_st, p + "post_attention_layernorm.weight", {H},
		         std::vector<float>(H, 1.0f));
		push_f32(main_st, p + "self_attn.q_norm.weight", {HD},
		         std::vector<float>(HD, 1.0f));
		push_f32(main_st, p + "self_attn.k_norm.weight", {HD},
		         std::vector<float>(HD, 1.0f));
		push_lin(main_st, p + "self_attn.q_proj", NH * HD, H, false, seed);
		push_lin(main_st, p + "self_attn.k_proj", NKV * HD, H, false, seed);
		push_lin(main_st, p + "self_attn.v_proj", NKV * HD, H, false, seed);
		push_lin(main_st, p + "self_attn.o_proj", H, NH * HD, false, seed);
		push_lin(main_st, p + "mlp.gate_proj", INTER, H, false, seed);
		push_lin(main_st, p + "mlp.up_proj", INTER, H, false, seed);
		push_lin(main_st, p + "mlp.down_proj", H, INTER, false, seed);
	}
	push_f32(main_st, "talker.model.norm.weight", {H}, std::vector<float>(H, 1.0f));
	push_lin(main_st, "talker.codec_head", VOCAB, H, false, seed);

	for (uint32_t g = 0u; g < G - 1u; ++g) {
		push_f32(main_st,
		         "talker.code_predictor.model.codec_embedding." + std::to_string(g) +
		                 ".weight",
		         {CP_VOCAB, H}, det_vec(static_cast<size_t>(CP_VOCAB) * H, seed++));
		push_lin(main_st, "talker.code_predictor.lm_head." + std::to_string(g), CP_VOCAB, H,
		         false, seed);
	}
	{
		const std::string p = "talker.code_predictor.model.layers.0.";
		push_f32(main_st, p + "input_layernorm.weight", {H}, std::vector<float>(H, 1.0f));
		push_f32(main_st, p + "post_attention_layernorm.weight", {H},
		         std::vector<float>(H, 1.0f));
		push_f32(main_st, p + "self_attn.q_norm.weight", {HD},
		         std::vector<float>(HD, 1.0f));
		push_f32(main_st, p + "self_attn.k_norm.weight", {HD},
		         std::vector<float>(HD, 1.0f));
		push_lin(main_st, p + "self_attn.q_proj", NH * HD, H, false, seed);
		push_lin(main_st, p + "self_attn.k_proj", NKV * HD, H, false, seed);
		push_lin(main_st, p + "self_attn.v_proj", NKV * HD, H, false, seed);
		push_lin(main_st, p + "self_attn.o_proj", H, NH * HD, false, seed);
		push_lin(main_st, p + "mlp.gate_proj", INTER, H, false, seed);
		push_lin(main_st, p + "mlp.up_proj", INTER, H, false, seed);
		push_lin(main_st, p + "mlp.down_proj", H, INTER, false, seed);
		push_f32(main_st, "talker.code_predictor.model.norm.weight", {H},
		         std::vector<float>(H, 1.0f));
	}

	if (is_base_mode) {
		uint32_t spk_seed = 777u;
		push_conv(main_st, "speaker_encoder.blocks.0.conv", SPK_C, SPK_MEL, 5u,
		          mlx_spk_conv_layout, spk_seed);
		for (uint32_t b = 1u; b <= 3u; ++b) {
			const std::string p = "speaker_encoder.blocks." + std::to_string(b) + ".";
			push_conv(main_st, p + "tdnn1.conv", SPK_C, SPK_C, 1u, mlx_spk_conv_layout,
			          spk_seed);
			const uint32_t cc = SPK_C / SPK_SCALE;
			for (uint32_t s = 0u; s < SPK_SCALE - 1u; ++s) {
				push_conv(main_st,
				          p + "res2net_block.blocks." + std::to_string(s) + ".conv",
				          cc, cc, 3u, mlx_spk_conv_layout, spk_seed);
			}
			push_conv(main_st, p + "tdnn2.conv", SPK_C, SPK_C, 1u, mlx_spk_conv_layout,
			          spk_seed);
			push_conv(main_st, p + "se_block.conv1", SPK_SE, SPK_C, 1u,
			          mlx_spk_conv_layout, spk_seed);
			push_conv(main_st, p + "se_block.conv2", SPK_C, SPK_SE, 1u,
			          mlx_spk_conv_layout, spk_seed);
		}
		push_conv(main_st, "speaker_encoder.mfa.conv", SPK_C4, SPK_C4, 1u,
		          mlx_spk_conv_layout, spk_seed);
		push_conv(main_st, "speaker_encoder.asp.tdnn.conv", SPK_ATTN, 3u * SPK_C4, 1u,
		          mlx_spk_conv_layout, spk_seed);
		push_conv(main_st, "speaker_encoder.asp.conv", SPK_C4, SPK_ATTN, 1u,
		          mlx_spk_conv_layout, spk_seed);
		push_conv(main_st, "speaker_encoder.fc", H, 2u * SPK_C4, 1u, mlx_spk_conv_layout,
		          spk_seed);
	}
	write_safetensors(dir / "model.safetensors", main_st);

	/* speech_tokenizer/model.safetensors: decoder.* + encoder.* */
	std::vector<StEntry> st;
	uint32_t dseed = 2000u;

	/* Decoder weights */
	push_f32(st, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
	         {DEC_CB_SZ, DEC_VQ_DIM}, det_vec(DEC_CB_SZ * DEC_VQ_DIM, dseed++));
	push_f32(st, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", {DEC_CB_SZ},
	         std::vector<float>(DEC_CB_SZ, 1.0f));
	push_f32(st, "decoder.quantizer.rvq_first.output_proj.weight", {DEC_CB_DIM, DEC_VQ_DIM, 1u},
	         det_vec(DEC_CB_DIM * DEC_VQ_DIM, dseed++));
	for (uint32_t g = 0u; g < G - 1u; ++g) {
		const std::string p =
			"decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.";
		push_f32(st, p + "embedding_sum", {DEC_CB_SZ, DEC_VQ_DIM},
		         det_vec(DEC_CB_SZ * DEC_VQ_DIM, dseed++));
		push_f32(st, p + "cluster_usage", {DEC_CB_SZ}, std::vector<float>(DEC_CB_SZ, 1.0f));
	}
	push_f32(st, "decoder.quantizer.rvq_rest.output_proj.weight", {DEC_CB_DIM, DEC_VQ_DIM, 1u},
	         det_vec(DEC_CB_DIM * DEC_VQ_DIM, dseed++));
	push_conv(st, "decoder.pre_conv.conv", DEC_LAT, DEC_CB_DIM, 3u, false, dseed);
	push_lin(st, "decoder.pre_transformer.input_proj", DEC_H, DEC_LAT, true, dseed);
	push_lin(st, "decoder.pre_transformer.output_proj", DEC_LAT, DEC_H, true, dseed);
	push_f32(st, "decoder.pre_transformer.norm.weight", {DEC_H},
	         std::vector<float>(DEC_H, 1.0f));
	{
		const std::string p = "decoder.pre_transformer.layers.0.";
		push_f32(st, p + "input_layernorm.weight", {DEC_H},
		         std::vector<float>(DEC_H, 1.0f));
		push_f32(st, p + "post_attention_layernorm.weight", {DEC_H},
		         std::vector<float>(DEC_H, 1.0f));
		push_lin(st, p + "self_attn.q_proj", DEC_H, DEC_H, false, dseed);
		push_lin(st, p + "self_attn.k_proj", DEC_H, DEC_H, false, dseed);
		push_lin(st, p + "self_attn.v_proj", DEC_H, DEC_H, false, dseed);
		push_lin(st, p + "self_attn.o_proj", DEC_H, DEC_H, false, dseed);
		push_lin(st, p + "mlp.gate_proj", DEC_INTER, DEC_H, false, dseed);
		push_lin(st, p + "mlp.up_proj", DEC_INTER, DEC_H, false, dseed);
		push_lin(st, p + "mlp.down_proj", DEC_H, DEC_INTER, false, dseed);
		push_f32(st, p + "self_attn_layer_scale.scale", {DEC_H},
		         std::vector<float>(DEC_H, 0.1f));
		push_f32(st, p + "mlp_layer_scale.scale", {DEC_H}, std::vector<float>(DEC_H, 0.1f));
	}
	/* Upsample stage 0 (factor 2) */
	push_f32(st, "decoder.upsample.0.0.conv.weight", {DEC_LAT, DEC_LAT, 2u},
	         det_vec(DEC_LAT * DEC_LAT * 2u, dseed++));
	push_f32(st, "decoder.upsample.0.0.conv.bias", {DEC_LAT}, det_vec(DEC_LAT, dseed++));
	push_f32(st, "decoder.upsample.0.1.dwconv.conv.weight", {DEC_LAT, 1u, 7u},
	         det_vec(DEC_LAT * 7u, dseed++));
	push_f32(st, "decoder.upsample.0.1.dwconv.conv.bias", {DEC_LAT}, det_vec(DEC_LAT, dseed++));
	push_f32(st, "decoder.upsample.0.1.norm.weight", {DEC_LAT},
	         std::vector<float>(DEC_LAT, 1.0f));
	push_f32(st, "decoder.upsample.0.1.norm.bias", {DEC_LAT},
	         std::vector<float>(DEC_LAT, 0.0f));
	push_lin(st, "decoder.upsample.0.1.pwconv1", 4u * DEC_LAT, DEC_LAT, true, dseed);
	push_lin(st, "decoder.upsample.0.1.pwconv2", DEC_LAT, 4u * DEC_LAT, true, dseed);
	push_f32(st, "decoder.upsample.0.1.gamma", {DEC_LAT}, std::vector<float>(DEC_LAT, 0.1f));

	/* Decoder blocks: rates [4, 2] */
	push_conv(st, "decoder.decoder.0.conv", DEC_DIM, DEC_LAT, 7u, false, dseed);
	const std::array<uint32_t, 2> rates = {4u, 2u};
	for (size_t b = 0u; b < 2u; ++b) {
		const uint32_t ci = DEC_DIM >> b;
		const uint32_t co = ci >> 1;
		const uint32_t r = rates[b];
		const std::string bp = "decoder.decoder." + std::to_string(b + 1u) + ".block.";
		push_f32(st, bp + "0.alpha", {ci}, std::vector<float>(ci, 0.0f));
		push_f32(st, bp + "0.beta", {ci}, std::vector<float>(ci, 0.0f));
		push_f32(st, bp + "1.conv.weight", {ci, co, 2u * r},
		         det_vec(ci * co * 2u * r, dseed++));
		push_f32(st, bp + "1.conv.bias", {co}, det_vec(co, dseed++));
		for (size_t u = 0u; u < 3u; ++u) {
			const std::string rp = bp + std::to_string(2u + u) + ".";
			push_f32(st, rp + "act1.alpha", {co}, std::vector<float>(co, 0.0f));
			push_f32(st, rp + "act1.beta", {co}, std::vector<float>(co, 0.0f));
			push_conv(st, rp + "conv1.conv", co, co, 7u, false, dseed);
			push_f32(st, rp + "act2.alpha", {co}, std::vector<float>(co, 0.0f));
			push_f32(st, rp + "act2.beta", {co}, std::vector<float>(co, 0.0f));
			push_conv(st, rp + "conv2.conv", co, co, 1u, false, dseed);
		}
	}
	const uint32_t out_c = DEC_DIM >> 2;
	push_f32(st, "decoder.decoder.3.alpha", {out_c}, std::vector<float>(out_c, 0.0f));
	push_f32(st, "decoder.decoder.3.beta", {out_c}, std::vector<float>(out_c, 0.0f));
	push_conv(st, "decoder.decoder.4.conv", 1u, out_c, 7u, false, dseed);

	/* Encoder weights (Mimi SEANet + transformer + downsample + split RVQ) */
	uint32_t eseed = 5000u;
	push_conv(st, "encoder.encoder.layers.0.conv", ENC_FILTERS, 1u, 7u, false, eseed);
	const std::array<uint32_t, 2> enc_ratios = {2u, 4u}; /* reversed [4, 2] */
	uint32_t cur_c = ENC_FILTERS;
	for (size_t s = 0u; s < enc_ratios.size(); ++s) {
		const uint32_t r = enc_ratios[s];
		const uint32_t mid_c = cur_c / ENC_COMP;
		const uint32_t next_c = cur_c * 2u;
		const std::string rp =
			"encoder.encoder.layers." + std::to_string(1u + 3u * s) + ".";
		push_conv(st, rp + "block.1.conv", mid_c, cur_c, 3u, false, eseed);
		push_conv(st, rp + "block.3.conv", cur_c, mid_c, 1u, false, eseed);
		push_conv(st, "encoder.encoder.layers." + std::to_string(3u + 3u * s) + ".conv",
		          next_c, cur_c, 2u * r, false, eseed);
		cur_c = next_c;
	}
	push_conv(st, "encoder.encoder.layers.8.conv", ENC_H, cur_c, 3u, false, eseed);

	{
		const std::string p = "encoder.encoder_transformer.layers.0.";
		push_f32(st, p + "input_layernorm.weight", {ENC_H},
		         std::vector<float>(ENC_H, 1.0f));
		push_f32(st, p + "input_layernorm.bias", {ENC_H}, std::vector<float>(ENC_H, 0.0f));
		push_f32(st, p + "post_attention_layernorm.weight", {ENC_H},
		         std::vector<float>(ENC_H, 1.0f));
		push_f32(st, p + "post_attention_layernorm.bias", {ENC_H},
		         std::vector<float>(ENC_H, 0.0f));
		push_f32(st, p + "self_attn_layer_scale.scale", {ENC_H},
		         std::vector<float>(ENC_H, 0.1f));
		push_f32(st, p + "mlp_layer_scale.scale", {ENC_H}, std::vector<float>(ENC_H, 0.1f));
		push_lin(st, p + "self_attn.q_proj", ENC_H, ENC_H, false, eseed);
		push_lin(st, p + "self_attn.k_proj", ENC_H, ENC_H, false, eseed);
		push_lin(st, p + "self_attn.v_proj", ENC_H, ENC_H, false, eseed);
		push_lin(st, p + "self_attn.o_proj", ENC_H, ENC_H, false, eseed);
		push_lin(st, p + "mlp.fc1", ENC_INTER, ENC_H, false, eseed);
		push_lin(st, p + "mlp.fc2", ENC_H, ENC_INTER, false, eseed);
	}
	push_conv(st, "encoder.downsample.conv", ENC_H, ENC_H, 4u, false, eseed,
	          /*with_bias=*/false);

	push_f32(st, "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight",
	         {ENC_CB_DIM, ENC_H, 1u}, det_vec(ENC_CB_DIM * ENC_H, eseed++));
	push_f32(st,
	         "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook."
	         "embed_sum",
	         {ENC_CB_SZ, ENC_CB_DIM}, det_vec(ENC_CB_SZ * ENC_CB_DIM, eseed++, 0.25f));
	push_f32(st,
	         "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook."
	         "cluster_usage",
	         {ENC_CB_SZ}, std::vector<float>(ENC_CB_SZ, 1.0f));

	push_f32(st, "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight",
	         {ENC_CB_DIM, ENC_H, 1u}, det_vec(ENC_CB_DIM * ENC_H, eseed++));
	for (uint32_t g = 0u; g < G - 1u; ++g) {
		const std::string p =
			"encoder.quantizer.acoustic_residual_vector_quantizer.layers." +
			std::to_string(g) + ".codebook.";
		push_f32(st, p + "embed_sum", {ENC_CB_SZ, ENC_CB_DIM},
		         det_vec(ENC_CB_SZ * ENC_CB_DIM, eseed++, 0.25f));
		push_f32(st, p + "cluster_usage", {ENC_CB_SZ}, std::vector<float>(ENC_CB_SZ, 1.0f));
	}

	write_safetensors(dir / "speech_tokenizer" / "model.safetensors", st);
}

std::vector<float> make_sine_pcm(size_t n_samples, float freq_hz, uint32_t sr = 24000u)
{
	std::vector<float> pcm(n_samples);
	for (size_t i = 0u; i < n_samples; ++i) {
		pcm[i] = 0.25f * std::sinf(2.0f * 3.14159265f * freq_hz * static_cast<float>(i) /
		                           static_cast<float>(sr));
	}
	return pcm;
}

void test_spk_mel_frontend()
{
	const auto pcm = make_sine_pcm(24000u, 440.0f);
	std::vector<float> mel1, mel2;
	uint32_t frames1 = 0u, frames2 = 0u;
	std::string err;
	CHECK(audio_compute_qwen3_spk_mel(pcm.data(), pcm.size(), 24000u, 128u, 1024u, 256u, 1024u,
	                                  0.0f, 12000.0f, mel1, frames1, &err) == 0);
	CHECK(frames1 > 80u && frames1 < 110u);
	CHECK(mel1.size() == static_cast<size_t>(128u) * frames1);
	for (float v : mel1)
		CHECK(std::isfinite(v));

	CHECK(audio_compute_qwen3_spk_mel(pcm.data(), pcm.size(), 24000u, 128u, 1024u, 256u, 1024u,
	                                  0.0f, 12000.0f, mel2, frames2, &err) == 0);
	CHECK(frames1 == frames2);
	CHECK(mel1 == mel2);

	/* Silence hits ln(1e-5) floor cleanly */
	std::vector<float> zeros(2048u, 0.0f);
	std::vector<float> zmel;
	uint32_t zf = 0u;
	CHECK(audio_compute_qwen3_spk_mel(zeros.data(), zeros.size(), 24000u, 16u, 256u, 64u, 256u,
	                                  0.0f, 12000.0f, zmel, zf, &err) == 0);
	CHECK(zf > 0u);
	const float expected_floor = std::log(1e-5f);
	for (float v : zmel)
		CHECK(v >= expected_floor - 1e-4f);

	/* Empty PCM rejected */
	CHECK(audio_compute_qwen3_spk_mel(nullptr, 0u, 24000u, 128u, 1024u, 256u, 1024u, 0.0f,
	                                  12000.0f, zmel, zf, &err) != 0);
}

void test_voice_cache()
{
	const auto a = make_sine_pcm(4096u, 220.0f);
	const auto b = make_sine_pcm(4096u, 440.0f);
	const std::string k1 = tts_voice_cache_key(a.data(), a.size(), "hello", false);
	const std::string k1_dup = tts_voice_cache_key(a.data(), a.size(), "hello", false);
	const std::string k2 = tts_voice_cache_key(a.data(), a.size(), "hello", true);
	const std::string k3 = tts_voice_cache_key(b.data(), b.size(), "hello", false);
	CHECK(k1.size() == 64u);
	CHECK(k1 == k1_dup);
	CHECK(k1 != k2);
	CHECK(k1 != k3);

	CHECK(tts_valid_voice_profile_name("alice_01"));
	CHECK(tts_valid_voice_profile_name("my-voice"));
	CHECK(!tts_valid_voice_profile_name(""));
	CHECK(!tts_valid_voice_profile_name("../bad"));
	CHECK(!tts_valid_voice_profile_name("has space"));

	auto p1 = std::make_shared<TtsVoiceProfile>();
	p1->name = "v1";
	p1->speaker_embedding.assign(64u, 1.0f); /* 256 bytes */
	auto p2 = std::make_shared<TtsVoiceProfile>();
	p2->name = "v2";
	p2->speaker_embedding.assign(64u, 2.0f);

	TtsVoiceCache cache(300u); /* fits only 1 LRU entry */
	CHECK(cache.lookup_lru(k1) == nullptr);
	cache.insert_lru(k1, p1);
	CHECK(cache.lookup_lru(k1) == p1);
	cache.insert_lru(k2, p2);
	CHECK(cache.lookup_lru(k1) == nullptr);
	CHECK(cache.lookup_lru(k2) == p2);
	const auto st = cache.stats();
	CHECK(st.hits == 2u);
	CHECK(st.misses == 2u);
	CHECK(st.evictions == 1u);

	std::string err;
	CHECK(cache.register_named("Alice", p1, &err) == 0);
	CHECK(cache.lookup_named("alice") == p1);
	CHECK(cache.list_named().size() == 1u);
	CHECK(cache.remove_named("ALICE"));
	CHECK(cache.lookup_named("alice") == nullptr);
	CHECK(cache.register_named("bad/name", p1, &err) == -EINVAL);
}

void test_hf_and_mlx_layout_parity_and_encoders()
{
	TempDir dir_hf("hf");
	TempDir dir_mlx("mlx");
	build_tiny_base_checkpoint(dir_hf.path, /*mlx_spk_conv_layout=*/false, true);
	build_tiny_base_checkpoint(dir_mlx.path, /*mlx_spk_conv_layout=*/true, true);

	std::unique_ptr<ModelStore> store_hf, store_mlx;
	std::string err;
	CHECK(open_model_store(dir_hf.path.string(), store_hf, &err) == 0);
	CHECK(open_model_store(dir_mlx.path.string(), store_mlx, &err) == 0);

	ModelConfig cfg_hf{}, cfg_mlx{};
	CHECK(store_hf->parse_model_config(cfg_hf, &err) == 0);
	CHECK(store_mlx->parse_model_config(cfg_mlx, &err) == 0);
	CHECK(cfg_hf.is_tts() && cfg_hf.tts.is_base());
	CHECK(cfg_hf.tts.resolved_spk_enc_dim() == 16u);
	CHECK(cfg_hf.tts.resolved_enc_downsample_stride() == 2u);

	auto b_hf = create_cpu_tts_backend();
	auto b_mlx = create_cpu_tts_backend();
	CHECK(b_hf->init(*store_hf, cfg_hf.tts, &err) == 0);
	CHECK(b_mlx->init(*store_mlx, cfg_mlx.tts, &err) == 0);
	CHECK(b_hf->supports_voice_cloning());
	CHECK(b_mlx->supports_voice_cloning());

	const auto pcm_a = make_sine_pcm(12800u, 300.0f); /* 0.533 s */
	const auto pcm_b = make_sine_pcm(12800u, 900.0f);
	std::vector<float> emb_hf, emb_mlx, emb_b;
	CHECK(b_hf->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), emb_hf, &err) == 0);
	CHECK(b_mlx->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), emb_mlx, &err) == 0);
	CHECK(b_hf->extract_speaker_embedding(pcm_b.data(), pcm_b.size(), emb_b, &err) == 0);
	CHECK(emb_hf.size() == 16u);
	CHECK(emb_mlx.size() == 16u);
	float max_diff = 0.0f;
	float diff_ab = 0.0f;
	for (size_t i = 0u; i < emb_hf.size(); ++i) {
		CHECK(std::isfinite(emb_hf[i]));
		max_diff = std::max(max_diff, std::fabs(emb_hf[i] - emb_mlx[i]));
		diff_ab = std::max(diff_ab, std::fabs(emb_hf[i] - emb_b[i]));
	}
	CHECK_NEAR(max_diff, 0.0f, 1e-6f);
	CHECK(diff_ab > 1e-5f);

	/* Mimi speech tokenizer encoder */
	std::vector<int32_t> codes1, codes2;
	uint32_t nf1 = 0u, nf2 = 0u;
	/* 640 samples / 16 downsample = exactly 40 frames */
	CHECK(b_hf->encode_audio_codes(pcm_a.data(), 640u, codes1, nf1, &err) == 0);
	CHECK(nf1 == 40u);
	CHECK(codes1.size() == static_cast<size_t>(40u) * 3u);
	for (int32_t c : codes1)
		CHECK(c >= 0 && c < 16);

	/* Non-multiple length: 641 samples -> ceil(641/16) = 41 frames */
	CHECK(b_hf->encode_audio_codes(pcm_a.data(), 641u, codes2, nf2, &err) == 0);
	CHECK(nf2 == 41u);
}

TtsConv1dF32 make_conv(uint32_t out_c, uint32_t in_c, uint32_t k, uint32_t stride,
                       std::vector<float> weight, std::vector<float> bias)
{
	TtsConv1dF32 c;
	c.out_channels = out_c;
	c.in_channels = in_c;
	c.kernel_size = k;
	c.stride = stride;
	c.weight = std::move(weight);
	c.bias = std::move(bias);
	return c;
}

/*
 * Single-channel Mimi encoder with identity convs, no residual stack and no transformer, so
 * the latent equals the downsample conv output and code 0 is round(latent).
 */
void test_mimi_downsample_replicate_padding()
{
	Qwen3TtsConfig cfg;
	cfg.enc_hidden_size = 1u;
	cfg.enc_num_hidden_layers = 0u;
	cfg.enc_codebook_dim = 1u;
	cfg.enc_codebook_size = 64u;
	cfg.num_code_groups = 2u;

	TtsSpeechEncoderWeights w;
	w.in_conv = make_conv(1u, 1u, 1u, 1u, {1.0f}, {0.0f});
	w.out_conv = make_conv(1u, 1u, 1u, 1u, {1.0f}, {0.0f});
	w.has_downsample = true;
	w.downsample = make_conv(1u, 1u, 4u, 2u, {1.0f, 1.0f, 1.0f, 1.0f}, {0.0f});
	w.sem_in_proj.out_dim = 1u;
	w.sem_in_proj.in_dim = 1u;
	w.sem_in_proj.weight = {1.0f};
	w.ac_in_proj = w.sem_in_proj;
	w.ac_in_proj.weight = {0.0f};
	std::vector<float> cb(64u);
	for (size_t i = 0u; i < cb.size(); ++i)
		cb[i] = static_cast<float>(i);
	w.sem_codebook = cb;
	w.ac_codebooks = {cb};

	/* T=5 is not a multiple of the stride: out_T=3, taps for t=0 start at -2, t=2 ends at 5. */
	const std::vector<float> pcm = {2.0f, 1.0f, 1.0f, 1.0f, 3.0f};
	std::vector<int32_t> codes;
	uint32_t nf = 0u;
	std::string err;
	CHECK(tts_cpu_encode_audio_codes(cfg, w, pcm.data(), pcm.size(), codes, nf, &err) == 0);
	CHECK(nf == 3u);
	CHECK(codes.size() == 6u);
	if (codes.size() == 6u) {
		/* Replicate: first = 2+2+2+1, middle = 2+1+1+1, last = 1+1+3+3. Zero pad gives 5/5/5. */
		CHECK(codes[0] == 7);
		CHECK(codes[2] == 5);
		CHECK(codes[4] == 8);
	}

	/* Non-finite PCM is rejected instead of producing arbitrary codes. */
	std::vector<float> bad = pcm;
	bad[2] = std::numeric_limits<float>::quiet_NaN();
	CHECK(tts_cpu_encode_audio_codes(cfg, w, bad.data(), bad.size(), codes, nf, &err) ==
	      -EINVAL);
	bad[2] = std::numeric_limits<float>::infinity();
	CHECK(tts_cpu_encode_audio_codes(cfg, w, bad.data(), bad.size(), codes, nf, &err) ==
	      -EINVAL);
}

/*
 * One-channel ECAPA stack whose pooled mean depends on the attention logits only through
 * tanh(relu(tdnn(.))). Blocks are identity (zero convs), so m(t) = relu(mel(t) + offset).
 */
void test_asp_relu_before_tanh()
{
	Qwen3TtsConfig cfg;
	cfg.spk_mel_dim = 1u;
	cfg.spk_n_fft = 256u;
	cfg.spk_hop_length = 64u;
	cfg.spk_win_length = 256u;
	cfg.spk_channels = {1u, 1u, 1u, 1u, 3u};
	cfg.spk_res2net_scale = 1u;
	cfg.spk_se_channels = 1u;
	cfg.spk_attention_channels = 1u;
	cfg.spk_enc_dim = 1u;

	const float offset = 20.0f;
	TtsSpeakerEncoderWeights w;
	w.block0 = make_conv(1u, 1u, 1u, 1u, {1.0f}, {offset});
	for (auto &b : w.blocks) {
		b.tdnn1 = make_conv(1u, 1u, 1u, 1u, {0.0f}, {0.0f});
		b.tdnn2 = make_conv(1u, 1u, 1u, 1u, {0.0f}, {0.0f});
		b.se_conv1 = make_conv(1u, 1u, 1u, 1u, {0.0f}, {0.0f});
		b.se_conv2 = make_conv(1u, 1u, 1u, 1u, {0.0f}, {0.0f});
	}
	w.mfa = make_conv(3u, 3u, 1u, 1u, {1, 0, 0, 0, 1, 0, 0, 0, 1}, {0, 0, 0});

	/* Rising amplitude envelope so the log-mel energy varies across frames. */
	auto pcm = make_sine_pcm(8192u, 300.0f);
	for (size_t i = 0u; i < pcm.size(); ++i)
		pcm[i] *= static_cast<float>(i) / static_cast<float>(pcm.size()) + 1e-3f;
	std::vector<float> mel;
	uint32_t T = 0u;
	std::string err;
	CHECK(audio_compute_qwen3_spk_mel(pcm.data(), pcm.size(), 24000u, 1u, 256u, 64u, 256u, 0.0f,
	                                  12000.0f, mel, T, &err) == 0);
	CHECK(T > 8u);
	std::vector<double> m(T);
	double mean = 0.0;
	for (uint32_t t = 0u; t < T; ++t) {
		m[t] = std::max(0.0, static_cast<double>(mel[t]) + offset);
		mean += m[t];
	}
	mean /= T;

	/* attention logit = tanh(h) with h = m0 - mean(m0), so h has both signs */
	w.asp_tdnn =
		make_conv(1u, 9u, 1u, 1u, {1, 0, 0, 0, 0, 0, 0, 0, 0}, {static_cast<float>(-mean)});
	w.asp_conv = make_conv(3u, 1u, 1u, 1u, {1.0f, 1.0f, 1.0f}, {0, 0, 0});
	w.fc = make_conv(1u, 6u, 1u, 1u, {1, 0, 0, 0, 0, 0}, {0.0f});

	auto weighted_mean = [&](bool with_relu) {
		std::vector<double> e(T);
		double sum = 0.0;
		for (uint32_t t = 0u; t < T; ++t) {
			double h = static_cast<double>(static_cast<float>(m[t] - mean));
			if (with_relu)
				h = std::max(0.0, h);
			e[t] = std::exp(std::tanh(h));
			sum += e[t];
		}
		double r = 0.0;
		for (uint32_t t = 0u; t < T; ++t)
			r += e[t] / sum * m[t];
		return r;
	};
	const double expect_relu = weighted_mean(true);
	const double expect_plain = weighted_mean(false);
	CHECK(std::fabs(expect_relu - expect_plain) > 1e-2);

	std::vector<float> emb;
	CHECK(tts_cpu_extract_speaker_embedding(cfg, w, pcm.data(), pcm.size(), emb, &err) == 0);
	CHECK(emb.size() == 1u);
	if (emb.size() == 1u)
		CHECK_NEAR(emb[0], expect_relu, 2e-3);

	std::vector<float> bad = pcm;
	bad[10] = std::numeric_limits<float>::infinity();
	CHECK(tts_cpu_extract_speaker_embedding(cfg, w, bad.data(), bad.size(), emb, &err) ==
	      -EINVAL);
}

void test_engine_end_to_end_cloning()
{
	TempDir dir_base("e2e_base");
	build_tiny_base_checkpoint(dir_base.path, false, true);

	std::unique_ptr<ModelStore> store;
	std::string err;
	CHECK(open_model_store(dir_base.path.string(), store, &err) == 0);
	ModelConfig cfg{};
	CHECK(store->parse_model_config(cfg, &err) == 0);
	Tokenizer tok;
	CHECK(tok.load_from_store(*store, &err) == 0);

	Qwen3TtsEngine eng;
	CHECK(eng.init(*store, cfg.tts, tok, create_cpu_tts_backend(), &err) == 0);
	CHECK(eng.supports_voice_cloning());

	/* 0.6 s reference audio at 24 kHz */
	const auto ref_pcm = make_sine_pcm(14400u, 330.0f);

	/* 1. Too short reference audio (< 0.5 s) rejected */
	{
		TtsRequest req;
		req.input = "hello";
		req.ref_audio_pcm_24k = make_sine_pcm(1000u, 330.0f);
		req.x_vector_only = true;
		TtsResult res;
		CHECK(eng.synthesize(req, res, &err) == -EINVAL);
	}

	/* 2. x-vector-only cloning + LRU cache hit on second call */
	{
		TtsRequest req;
		req.input = "hello";
		req.ref_audio_pcm_24k = ref_pcm;
		req.x_vector_only = true;
		req.max_audio_seconds = 1u;
		req.seed = 42u;
		req.has_seed = true;
		TtsResult res1, res2;
		int rc1 = eng.synthesize(req, res1, &err);
		if (rc1 != 0)
			std::fprintf(stderr, "synth1 err=%s (rc=%d)\n", err.c_str(), rc1);
		CHECK(rc1 == 0);
		CHECK(!res1.pcm_24k.empty());
		const auto st1 = eng.voice_cache_stats();
		CHECK(st1.misses == 1u && st1.hits == 0u);

		CHECK(eng.synthesize(req, res2, &err) == 0);
		const auto st2 = eng.voice_cache_stats();
		CHECK(st2.hits == 1u);
		CHECK(res1.pcm_24k == res2.pcm_24k);
	}

	/* 3. Full ICL cloning (ref_audio + ref_text) */
	{
		/* Keep ref audio short enough for tiny 256-token max_position_embeddings:
		 * 12000 samples (0.5 s) / 16 = 750 frames would exceed 256 pos on tiny cfg,
		 * so test with register_voice_profile + custom tiny sample rate or short ref_pcm. */
		TtsRequest req;
		req.input = "hello";
		/* Use a dedicated tiny-sr config clone test below for full ICL; here verify
		 * named x-vector registration and reuse without re-sending ref_audio. */
		CHECK(eng.register_voice_profile("narrator", ref_pcm.data(), ref_pcm.size(), "",
		                                 true, &err) == 0);
		CHECK(eng.list_voice_profiles().size() == 1u);

		req.voice = "narrator";
		req.max_audio_seconds = 1u;
		req.seed = 99u;
		req.has_seed = true;
		TtsResult res;
		CHECK(eng.synthesize(req, res, &err) == 0);
		CHECK(res.resolved_voice == "narrator");
		CHECK(!res.pcm_24k.empty());

		CHECK(eng.remove_voice_profile("narrator"));
		CHECK(eng.synthesize(req, res, &err) == -EINVAL);
	}

	/* 4. Full ICL cloning end-to-end with max_position_embeddings fitting ref frames */
	{
		ModelConfig icl_cfg = cfg;
		icl_cfg.tts.max_position_embeddings = 2048u;
		icl_cfg.tts.default_max_new_tokens = 4u;
		Qwen3TtsEngine icl_eng;
		CHECK(icl_eng.init(*store, icl_cfg.tts, tok, create_cpu_tts_backend(), &err) == 0);

		TtsRequest req;
		req.input = "hello";
		req.ref_audio_pcm_24k = ref_pcm; /* 14400 / 16 = 900 ref frames < 2048 */
		req.ref_text = "world";
		req.x_vector_only = false;
		req.max_audio_seconds = 1u;
		req.seed = 123u;
		req.has_seed = true;
		TtsResult res;
		CHECK(icl_eng.synthesize(req, res, &err) == 0);
		CHECK(res.n_codec_frames > 0u);
		CHECK(!res.pcm_24k.empty());

		CHECK(icl_eng.register_voice_profile("icl_alice", ref_pcm.data(), ref_pcm.size(),
		                                     "world", false, &err) == 0);
		TtsRequest req2;
		req2.input = "hello";
		req2.voice = "icl_alice";
		req2.max_audio_seconds = 1u;
		req2.seed = 123u;
		req2.has_seed = true;
		TtsResult res2;
		CHECK(icl_eng.synthesize(req2, res2, &err) == 0);
		CHECK(res2.pcm_24k == res.pcm_24k);
	}

	/* 5. CustomVoice checkpoint rejects ref_audio cleanly */
	{
		TempDir dir_cv("cv");
		build_tiny_base_checkpoint(dir_cv.path, false, /*is_base_mode=*/false);
		std::unique_ptr<ModelStore> cv_store;
		CHECK(open_model_store(dir_cv.path.string(), cv_store, &err) == 0);
		ModelConfig cv_cfg{};
		CHECK(cv_store->parse_model_config(cv_cfg, &err) == 0);
		Tokenizer cv_tok;
		CHECK(cv_tok.load_from_store(*cv_store, &err) == 0);
		Qwen3TtsEngine cv_eng;
		CHECK(cv_eng.init(*cv_store, cv_cfg.tts, cv_tok, create_cpu_tts_backend(), &err) ==
		      0);
		CHECK(!cv_eng.supports_voice_cloning());

		TtsRequest req;
		req.input = "hello";
		req.ref_audio_pcm_24k = ref_pcm;
		TtsResult res;
		CHECK(cv_eng.synthesize(req, res, &err) == -EINVAL);
	}
}

} /* namespace */

int main()
{
	test_spk_mel_frontend();
	test_voice_cache();
	test_hf_and_mlx_layout_parity_and_encoders();
	test_mimi_downsample_replicate_padding();
	test_asp_relu_before_tanh();
	test_engine_end_to_end_cloning();
	if (g_failures == 0) {
		std::printf("PASS: test_engine_tts_cloning_cpu\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL: test_engine_tts_cloning_cpu (%d failures)\n", g_failures);
	return 1;
}
