/*
 * Cinder: tests/test_engine_tts_cloning_metal.cpp
 *
 * Metal 4 vs CPU parity & ASan/UBSan test suite for WS-5c.2 Qwen3-TTS Base
 * Voice Cloning (ECAPA-TDNN speaker_encoder + Mimi 12 Hz speech_tokenizer encoder):
 *   - Base HF [O,I,K] and MLX [O,K,I] Conv1d layout parity vs CpuTtsBackend
 *   - Speaker embedding cosine >= 0.9999 and max_abs < 5e-3
 *   - Mimi 12 Hz encoder frame counts & codec IDs parity (>= 99% agreement)
 *   - Scratch buffer grow/reuse across short/unaligned/long audio calls
 *   - End-to-end Qwen3TtsEngine cloning (x-vector & full ICL) parity vs CPU
 *   - CustomVoice invariance (supports_voice_cloning() == false, -ENOTSUP,
 *     synthesis parity unaffected) & clean re-init unload
 */
#include "formats/hf_config.h"
#include "base/json.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "modalities/tts/qwen3/qwen3_tts_model.h"
#include "text/tokenizer.h"
#include "modalities/tts/core/tts_backend.h"
#include "core/tts_config.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace cinder;

static int g_failures = 0;
static bool g_skip_metal = false;
static double g_worst_spk_cos = 1.0;
static double g_worst_spk_diff = 0.0;
static double g_worst_enc_agree = 1.0;
static double g_worst_e2e_diff = 0.0;

#define CHECK(cond)                                                                                \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

#define CHECKF(cond, ...)                                                                          \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);       \
			std::fprintf(stderr, __VA_ARGS__);                                         \
			std::fprintf(stderr, "\n");                                                \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_tts_clone_mtl_") + tag + "_XXXXXX";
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

/*
 * enc_cb_sz sets the speech_tokenizer encoder codebook size; enc_cb_identical makes every
 * codebook row equal so each frame ties across all rows (lowest index must win).
 */
void build_tiny_checkpoint(const std::filesystem::path &dir, bool mlx_spk_conv_layout,
                           bool is_base_mode, uint32_t enc_cb_sz = 16u,
                           bool enc_cb_identical = false, bool negative_asp_tdnn = false)
{
	std::filesystem::create_directories(dir / "speech_tokenizer");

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
	const uint32_t G = 3u;

	const uint32_t SPK_MEL = 8u;
	const uint32_t SPK_C = 8u;
	const uint32_t SPK_C4 = 24u;
	const uint32_t SPK_SCALE = 4u;
	const uint32_t SPK_SE = 4u;
	const uint32_t SPK_ATTN = 6u;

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
	const uint32_t ENC_LAYERS = 2u;
	const uint32_t ENC_CB_DIM = 4u;
	const uint32_t ENC_CB_SZ = enc_cb_sz;

	const std::string mode_str = is_base_mode ? "base" : "custom_voice";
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
    "max_position_embeddings": 2048,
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
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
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
	{
		const std::string key =
			"\"num_semantic_quantizers\": 1,\n    \"codebook_size\": 16";
		const size_t pos = st_cfg.find(key);
		if (pos != std::string::npos)
			st_cfg.replace(pos, key.size(),
			               "\"num_semantic_quantizers\": 1,\n    \"codebook_size\": " +
			                       std::to_string(ENC_CB_SZ));
	}
	write_text_file(dir / "speech_tokenizer" / "config.json", st_cfg);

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
			const std::string bp = "speaker_encoder.blocks." + std::to_string(b) + ".";
			push_conv(main_st, bp + "tdnn1.conv", SPK_C, SPK_C, 1u, mlx_spk_conv_layout,
			          spk_seed);
			const uint32_t ch_c = SPK_C / SPK_SCALE;
			for (uint32_t s = 0u; s < SPK_SCALE - 1u; ++s) {
				push_conv(main_st,
				          bp + "res2net_block.blocks." + std::to_string(s) +
				                  ".conv",
				          ch_c, ch_c, 3u, mlx_spk_conv_layout, spk_seed);
			}
			push_conv(main_st, bp + "tdnn2.conv", SPK_C, SPK_C, 1u, mlx_spk_conv_layout,
			          spk_seed);
			push_conv(main_st, bp + "se_block.conv1", SPK_SE, SPK_C, 1u,
			          mlx_spk_conv_layout, spk_seed);
			push_conv(main_st, bp + "se_block.conv2", SPK_C, SPK_SE, 1u,
			          mlx_spk_conv_layout, spk_seed);
		}
		push_conv(main_st, "speaker_encoder.mfa.conv", SPK_C4, 3u * SPK_C, 1u,
		          mlx_spk_conv_layout, spk_seed);
		push_conv(main_st, "speaker_encoder.asp.tdnn.conv", SPK_ATTN, 3u * SPK_C4, 1u,
		          mlx_spk_conv_layout, spk_seed);
		if (negative_asp_tdnn) {
			/* Strongly negative pre-activations on half the channels so the ReLU that
			 * precedes tanh decides the output (tanh(x) vs tanh(max(x, 0))). */
			std::vector<float> bias(SPK_ATTN);
			for (uint32_t o = 0u; o < SPK_ATTN; ++o)
				bias[o] = (o % 2u == 0u) ? -2.0f : 0.5f;
			main_st.back().bytes = f32_bytes(bias);
		}
		push_conv(main_st, "speaker_encoder.asp.conv", SPK_C4, SPK_ATTN, 1u,
		          mlx_spk_conv_layout, spk_seed);
		if (negative_asp_tdnn) {
			/* Amplify the attention logits so the softmax weights are sensitive to asp_h. */
			auto &w = main_st[main_st.size() - 2u].bytes;
			auto *f = reinterpret_cast<float *>(w.data());
			for (size_t i = 0u; i < w.size() / sizeof(float); ++i)
				f[i] *= 3000.0f;
		}
		push_conv(main_st, "speaker_encoder.fc", H, 2u * SPK_C4, 1u, mlx_spk_conv_layout,
		          spk_seed);
		if (negative_asp_tdnn) {
			/* Lift the embedding out of the noise floor so a ReLU mismatch is visible. */
			auto &w = main_st[main_st.size() - 2u].bytes;
			auto *f = reinterpret_cast<float *>(w.data());
			for (size_t i = 0u; i < w.size() / sizeof(float); ++i)
				f[i] *= 1000.0f;
		}
	}
	write_safetensors(dir / "model.safetensors", main_st);

	/* speech_tokenizer/model.safetensors */
	auto enc_codebook = [&](uint32_t sd) {
		if (!enc_cb_identical)
			return det_vec(static_cast<size_t>(ENC_CB_SZ) * ENC_CB_DIM, sd, 0.25f);
		const std::vector<float> row = det_vec(ENC_CB_DIM, sd, 0.25f);
		std::vector<float> cb;
		cb.reserve(static_cast<size_t>(ENC_CB_SZ) * ENC_CB_DIM);
		for (uint32_t i = 0u; i < ENC_CB_SZ; ++i)
			cb.insert(cb.end(), row.begin(), row.end());
		return cb;
	};
	std::vector<StEntry> st_st;
	uint32_t dec_seed = 2000u;
	push_f32(st_st, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum",
	         {DEC_CB_SZ, DEC_VQ_DIM}, det_vec(DEC_CB_SZ * DEC_VQ_DIM, dec_seed++, 0.2f));
	push_f32(st_st, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage",
	         {DEC_CB_SZ}, std::vector<float>(DEC_CB_SZ, 1.0f));
	push_f32(st_st, "decoder.quantizer.rvq_first.output_proj.weight",
	         {DEC_CB_DIM, DEC_VQ_DIM, 1u}, det_vec(DEC_CB_DIM * DEC_VQ_DIM, dec_seed++));
	for (uint32_t g = 0u; g < G - 1u; ++g) {
		const std::string p =
			"decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.";
		push_f32(st_st, p + "embedding_sum", {DEC_CB_SZ, DEC_VQ_DIM},
		         det_vec(DEC_CB_SZ * DEC_VQ_DIM, dec_seed++, 0.2f));
		push_f32(st_st, p + "cluster_usage", {DEC_CB_SZ},
		         std::vector<float>(DEC_CB_SZ, 1.0f));
	}
	push_f32(st_st, "decoder.quantizer.rvq_rest.output_proj.weight",
	         {DEC_CB_DIM, DEC_VQ_DIM, 1u}, det_vec(DEC_CB_DIM * DEC_VQ_DIM, dec_seed++));
	push_conv(st_st, "decoder.pre_conv.conv", DEC_LAT, DEC_CB_DIM, 3u, false, dec_seed);
	push_lin(st_st, "decoder.pre_transformer.input_proj", DEC_H, DEC_LAT, true, dec_seed);
	push_lin(st_st, "decoder.pre_transformer.output_proj", DEC_LAT, DEC_H, true, dec_seed);
	push_f32(st_st, "decoder.pre_transformer.norm.weight", {DEC_H},
	         std::vector<float>(DEC_H, 1.0f));
	{
		const std::string p = "decoder.pre_transformer.layers.0.";
		push_f32(st_st, p + "input_layernorm.weight", {DEC_H},
		         std::vector<float>(DEC_H, 1.0f));
		push_f32(st_st, p + "post_attention_layernorm.weight", {DEC_H},
		         std::vector<float>(DEC_H, 1.0f));
		push_lin(st_st, p + "self_attn.q_proj", 8u, DEC_H, false, dec_seed);
		push_lin(st_st, p + "self_attn.k_proj", 8u, DEC_H, false, dec_seed);
		push_lin(st_st, p + "self_attn.v_proj", 8u, DEC_H, false, dec_seed);
		push_lin(st_st, p + "self_attn.o_proj", DEC_H, 8u, false, dec_seed);
		push_lin(st_st, p + "mlp.gate_proj", DEC_INTER, DEC_H, false, dec_seed);
		push_lin(st_st, p + "mlp.up_proj", DEC_INTER, DEC_H, false, dec_seed);
		push_lin(st_st, p + "mlp.down_proj", DEC_H, DEC_INTER, false, dec_seed);
		push_f32(st_st, p + "self_attn_layer_scale.scale", {DEC_H},
		         std::vector<float>(DEC_H, 0.1f));
		push_f32(st_st, p + "mlp_layer_scale.scale", {DEC_H},
		         std::vector<float>(DEC_H, 0.1f));
	}
	push_f32(st_st, "decoder.upsample.0.0.conv.weight", {DEC_LAT, DEC_LAT, 2u},
	         det_vec(DEC_LAT * DEC_LAT * 2u, dec_seed++));
	push_f32(st_st, "decoder.upsample.0.0.conv.bias", {DEC_LAT},
	         det_vec(DEC_LAT, dec_seed++, 0.01f));
	push_conv(st_st, "decoder.upsample.0.1.dwconv.conv", DEC_LAT, 1u, 7u, false, dec_seed);
	push_f32(st_st, "decoder.upsample.0.1.norm.weight", {DEC_LAT},
	         std::vector<float>(DEC_LAT, 1.0f));
	push_f32(st_st, "decoder.upsample.0.1.norm.bias", {DEC_LAT},
	         std::vector<float>(DEC_LAT, 0.0f));
	push_lin(st_st, "decoder.upsample.0.1.pwconv1", 4u * DEC_LAT, DEC_LAT, true, dec_seed);
	push_lin(st_st, "decoder.upsample.0.1.pwconv2", DEC_LAT, 4u * DEC_LAT, true, dec_seed);
	push_f32(st_st, "decoder.upsample.0.1.gamma", {DEC_LAT}, std::vector<float>(DEC_LAT, 0.1f));

	push_conv(st_st, "decoder.decoder.0.conv", DEC_DIM, DEC_LAT, 7u, false, dec_seed);
	const std::array<uint32_t, 2> rates = {4u, 2u};
	for (size_t b = 0u; b < 2u; ++b) {
		const uint32_t cin = DEC_DIM >> b;
		const uint32_t cout = cin >> 1;
		const std::string bp = "decoder.decoder." + std::to_string(b + 1u) + ".block.";
		push_f32(st_st, bp + "0.alpha", {cin}, std::vector<float>(cin, 0.0f));
		push_f32(st_st, bp + "0.beta", {cin}, std::vector<float>(cin, 0.0f));
		push_f32(st_st, bp + "1.conv.weight", {cin, cout, 2u * rates[b]},
		         det_vec(cin * cout * 2u * rates[b], dec_seed++));
		push_f32(st_st, bp + "1.conv.bias", {cout}, det_vec(cout, dec_seed++, 0.01f));
		for (size_t u = 0u; u < 3u; ++u) {
			const std::string rp = bp + std::to_string(2u + u) + ".";
			push_f32(st_st, rp + "act1.alpha", {cout}, std::vector<float>(cout, 0.0f));
			push_f32(st_st, rp + "act1.beta", {cout}, std::vector<float>(cout, 0.0f));
			push_conv(st_st, rp + "conv1.conv", cout, cout, 7u, false, dec_seed);
			push_f32(st_st, rp + "act2.alpha", {cout}, std::vector<float>(cout, 0.0f));
			push_f32(st_st, rp + "act2.beta", {cout}, std::vector<float>(cout, 0.0f));
			push_conv(st_st, rp + "conv2.conv", cout, cout, 1u, false, dec_seed);
		}
	}
	const uint32_t dec_out_c = DEC_DIM >> 2;
	push_f32(st_st, "decoder.decoder.3.alpha", {dec_out_c},
	         std::vector<float>(dec_out_c, 0.0f));
	push_f32(st_st, "decoder.decoder.3.beta", {dec_out_c}, std::vector<float>(dec_out_c, 0.0f));
	push_conv(st_st, "decoder.decoder.4.conv", 1u, dec_out_c, 7u, false, dec_seed);

	if (is_base_mode) {
		uint32_t enc_seed = 4000u;
		push_conv(st_st, "encoder.encoder.layers.0.conv", ENC_FILTERS, 1u, 7u, false,
		          enc_seed);
		const std::array<uint32_t, 2> enc_ratios = {2u, 4u};
		uint32_t cur_c = ENC_FILTERS;
		for (size_t s = 0u; s < 2u; ++s) {
			const uint32_t r = enc_ratios[s];
			const uint32_t mid_c = cur_c / ENC_COMP;
			const uint32_t next_c = cur_c * 2u;
			const std::string rp =
				"encoder.encoder.layers." + std::to_string(1u + 3u * s) + ".";
			const std::string dp =
				"encoder.encoder.layers." + std::to_string(3u + 3u * s) + ".conv";
			push_conv(st_st, rp + "block.1.conv", mid_c, cur_c, 3u, false, enc_seed);
			push_conv(st_st, rp + "block.3.conv", cur_c, mid_c, 1u, false, enc_seed);
			push_conv(st_st, dp, next_c, cur_c, 2u * r, false, enc_seed);
			cur_c = next_c;
		}
		push_conv(st_st, "encoder.encoder.layers.8.conv", ENC_H, cur_c, 3u, false,
		          enc_seed);

		for (uint32_t l = 0u; l < ENC_LAYERS; ++l) {
			const std::string p =
				"encoder.encoder_transformer.layers." + std::to_string(l) + ".";
			push_f32(st_st, p + "input_layernorm.weight", {ENC_H},
			         std::vector<float>(ENC_H, 1.0f));
			push_f32(st_st, p + "input_layernorm.bias", {ENC_H},
			         std::vector<float>(ENC_H, 0.0f));
			push_f32(st_st, p + "post_attention_layernorm.weight", {ENC_H},
			         std::vector<float>(ENC_H, 1.0f));
			push_f32(st_st, p + "post_attention_layernorm.bias", {ENC_H},
			         std::vector<float>(ENC_H, 0.0f));
			push_f32(st_st, p + "self_attn_layer_scale.scale", {ENC_H},
			         std::vector<float>(ENC_H, 0.1f));
			push_f32(st_st, p + "mlp_layer_scale.scale", {ENC_H},
			         std::vector<float>(ENC_H, 0.1f));
			push_lin(st_st, p + "self_attn.q_proj", 8u, ENC_H, false, enc_seed);
			push_lin(st_st, p + "self_attn.k_proj", 4u, ENC_H, false, enc_seed);
			push_lin(st_st, p + "self_attn.v_proj", 4u, ENC_H, false, enc_seed);
			push_lin(st_st, p + "self_attn.o_proj", ENC_H, 8u, false, enc_seed);
			push_lin(st_st, p + "mlp.fc1", ENC_INTER, ENC_H, false, enc_seed);
			push_lin(st_st, p + "mlp.fc2", ENC_H, ENC_INTER, false, enc_seed);
		}
		push_conv(st_st, "encoder.downsample.conv", ENC_H, ENC_H, 4u, false, enc_seed,
		          false);

		push_f32(st_st,
		         "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight",
		         {ENC_CB_DIM, ENC_H, 1u}, det_vec(ENC_CB_DIM * ENC_H, enc_seed++));
		push_f32(st_st,
		         "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook."
		         "embed_sum",
		         {ENC_CB_SZ, ENC_CB_DIM}, enc_codebook(enc_seed++));
		push_f32(st_st,
		         "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook."
		         "cluster_usage",
		         {ENC_CB_SZ}, std::vector<float>(ENC_CB_SZ, 1.0f));
		push_f32(st_st,
		         "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight",
		         {ENC_CB_DIM, ENC_H, 1u}, det_vec(ENC_CB_DIM * ENC_H, enc_seed++));
		for (uint32_t g = 0u; g < G - 1u; ++g) {
			const std::string p =
				"encoder.quantizer.acoustic_residual_vector_quantizer.layers." +
				std::to_string(g) + ".codebook.";
			push_f32(st_st, p + "embed_sum", {ENC_CB_SZ, ENC_CB_DIM},
			         enc_codebook(enc_seed++));
			push_f32(st_st, p + "cluster_usage", {ENC_CB_SZ},
			         std::vector<float>(ENC_CB_SZ, 1.0f));
		}
	}
	write_safetensors(dir / "speech_tokenizer" / "model.safetensors", st_st);
}

std::vector<float> make_sine_pcm(size_t n_samples, float freq_hz)
{
	std::vector<float> pcm(n_samples);
	for (size_t i = 0u; i < n_samples; ++i) {
		const float t = static_cast<float>(i) / 24000.0f;
		pcm[i] = 0.25f * std::sinf(2.0f * 3.14159265f * freq_hz * t) +
		         0.10f * std::cosf(2.0f * 3.14159265f * (freq_hz * 1.7f) * t);
	}
	return pcm;
}

double cosine_sim(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size() || a.empty())
		return 0.0;
	double dot = 0.0;
	double na = 0.0;
	double nb = 0.0;
	for (size_t i = 0u; i < a.size(); ++i) {
		dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
		na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
		nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
	}
	const double denom = std::sqrt(na) * std::sqrt(nb);
	return denom > 0.0 ? (dot / denom) : 0.0;
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
	if (a.size() != b.size())
		return std::numeric_limits<double>::infinity();
	double m = 0.0;
	for (size_t i = 0u; i < a.size(); ++i)
		m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
	return m;
}

void test_cloning_backend_parity()
{
	TempDir dir_hf("hf");
	TempDir dir_mlx("mlx");
	build_tiny_checkpoint(dir_hf.path, false, true);
	build_tiny_checkpoint(dir_mlx.path, true, true);

	std::unique_ptr<ModelStore> store_hf, store_mlx;
	std::string err;
	CHECK(open_model_store(dir_hf.path.string(), store_hf, &err) == 0);
	CHECK(open_model_store(dir_mlx.path.string(), store_mlx, &err) == 0);

	ModelConfig cfg_hf{}, cfg_mlx{};
	CHECK(store_hf->parse_model_config(cfg_hf, &err) == 0);
	CHECK(store_mlx->parse_model_config(cfg_mlx, &err) == 0);

	auto cpu_hf = create_cpu_tts_backend();
	auto cpu_mlx = create_cpu_tts_backend();
	CHECKF(cpu_hf && cpu_hf->init(*store_hf, cfg_hf.tts, &err) == 0, "cpu hf init: %s",
	       err.c_str());
	CHECKF(cpu_mlx && cpu_mlx->init(*store_mlx, cfg_mlx.tts, &err) == 0, "cpu mlx init: %s",
	       err.c_str());

	if (g_skip_metal)
		return;

	auto mtl_hf = create_metal_tts_backend();
	auto mtl_mlx = create_metal_tts_backend();
	CHECK(mtl_hf != nullptr);
	CHECK(mtl_mlx != nullptr);
	if (!mtl_hf || !mtl_mlx)
		return;
	CHECK(std::string(mtl_hf->name()) == "metal");

	/* Invalid-before-init checks */
	{
		const auto probe_pcm = make_sine_pcm(1280u, 220.0f);
		std::vector<float> emb;
		std::vector<int32_t> codes;
		uint32_t nf = 0u;
		CHECK(!mtl_hf->supports_voice_cloning());
		CHECK(mtl_hf->extract_speaker_embedding(probe_pcm.data(), probe_pcm.size(), emb,
		                                        &err) == -EINVAL);
		CHECK(mtl_hf->encode_audio_codes(probe_pcm.data(), probe_pcm.size(), codes, nf,
		                                 &err) == -EINVAL);
	}

	CHECKF(mtl_hf->init(*store_hf, cfg_hf.tts, &err) == 0, "metal hf init: %s", err.c_str());
	CHECKF(mtl_mlx->init(*store_mlx, cfg_mlx.tts, &err) == 0, "metal mlx init: %s",
	       err.c_str());
	CHECK(mtl_hf->supports_voice_cloning());
	CHECK(mtl_mlx->supports_voice_cloning());

	const auto pcm_a = make_sine_pcm(14400u, 220.0f);
	const auto pcm_b = make_sine_pcm(14400u, 660.0f);

	/* 1. Speaker embedding parity (HF + MLX layouts, short -> long -> shorter) */
	std::vector<float> cpu_emb_hf, cpu_emb_mlx, mtl_emb_hf, mtl_emb_mlx;
	CHECK(cpu_hf->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), cpu_emb_hf, &err) == 0);
	CHECK(cpu_mlx->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), cpu_emb_mlx, &err) ==
	      0);
	CHECKF(mtl_hf->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), mtl_emb_hf, &err) == 0,
	       "metal hf spk: %s", err.c_str());
	CHECKF(mtl_mlx->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), mtl_emb_mlx, &err) ==
	               0,
	       "metal mlx spk: %s", err.c_str());

	const double cos_hf = cosine_sim(mtl_emb_hf, cpu_emb_hf);
	const double diff_hf = max_abs_diff(mtl_emb_hf, cpu_emb_hf);
	const double cos_mlx = cosine_sim(mtl_emb_mlx, cpu_emb_mlx);
	const double diff_mlx = max_abs_diff(mtl_emb_mlx, cpu_emb_mlx);
	g_worst_spk_cos = std::min({g_worst_spk_cos, cos_hf, cos_mlx});
	g_worst_spk_diff = std::max({g_worst_spk_diff, diff_hf, diff_mlx});
	CHECKF(cos_hf >= 0.9999, "hf speaker embedding cos=%.6f", cos_hf);
	CHECKF(diff_hf < 5e-3, "hf speaker embedding max_abs=%.3e", diff_hf);
	CHECKF(cos_mlx >= 0.9999, "mlx speaker embedding cos=%.6f", cos_mlx);
	CHECKF(diff_mlx < 5e-3, "mlx speaker embedding max_abs=%.3e", diff_mlx);
	CHECKF(max_abs_diff(mtl_emb_hf, mtl_emb_mlx) < 1e-6, "metal hf vs mlx layout mismatch");

	/* Distinct audio -> distinct embedding & short/reuse parity */
	std::vector<float> cpu_emb_b, mtl_emb_b, cpu_emb_short, mtl_emb_short;
	CHECK(cpu_hf->extract_speaker_embedding(pcm_b.data(), pcm_b.size(), cpu_emb_b, &err) == 0);
	CHECK(mtl_hf->extract_speaker_embedding(pcm_b.data(), pcm_b.size(), mtl_emb_b, &err) == 0);
	CHECK(cosine_sim(mtl_emb_b, cpu_emb_b) >= 0.9999);
	CHECK(max_abs_diff(mtl_emb_b, cpu_emb_b) < 5e-3);
	CHECK(max_abs_diff(mtl_emb_hf, mtl_emb_b) > 1e-4);

	CHECK(cpu_hf->extract_speaker_embedding(pcm_a.data(), 1024u, cpu_emb_short, &err) == 0);
	CHECK(mtl_hf->extract_speaker_embedding(pcm_a.data(), 1024u, mtl_emb_short, &err) == 0);
	CHECK(cosine_sim(mtl_emb_short, cpu_emb_short) >= 0.9999);
	CHECK(max_abs_diff(mtl_emb_short, cpu_emb_short) < 5e-3);

	/* 1b. Speaker scratch grow-and-reallocate on a fresh backend: short -> long -> shorter */
	{
		auto mtl_scr = create_metal_tts_backend();
		CHECK(mtl_scr && mtl_scr->init(*store_hf, cfg_hf.tts, &err) == 0);
		if (mtl_scr) {
			for (size_t n_samp : {size_t{1024u}, size_t{14400u}, size_t{4000u}}) {
				std::vector<float> ce, me;
				CHECK(cpu_hf->extract_speaker_embedding(pcm_a.data(), n_samp, ce,
				                                        &err) == 0);
				CHECKF(mtl_scr->extract_speaker_embedding(pcm_a.data(), n_samp, me,
				                                          &err) == 0,
				       "metal scratch spk n=%zu: %s", n_samp, err.c_str());
				CHECKF(cosine_sim(me, ce) >= 0.9999, "scratch spk n=%zu cos=%.6f",
				       n_samp, cosine_sim(me, ce));
				CHECKF(max_abs_diff(me, ce) < 5e-3,
				       "scratch spk n=%zu max_abs=%.3e", n_samp,
				       max_abs_diff(me, ce));
			}
		}
	}

	/* 2. Mimi 12 Hz speech_tokenizer encoder parity (short -> long -> unaligned) */
	for (size_t n_samp : {size_t{1280u}, size_t{14400u}, size_t{641u}}) {
		std::vector<int32_t> cpu_codes, mtl_codes;
		uint32_t cpu_nf = 0u, mtl_nf = 0u;
		CHECK(cpu_hf->encode_audio_codes(pcm_a.data(), n_samp, cpu_codes, cpu_nf, &err) ==
		      0);
		CHECKF(mtl_hf->encode_audio_codes(pcm_a.data(), n_samp, mtl_codes, mtl_nf, &err) ==
		               0,
		       "metal encode n=%zu: %s", n_samp, err.c_str());
		CHECK(mtl_nf == cpu_nf);
		CHECK(mtl_codes.size() == cpu_codes.size());
		size_t matches = 0u;
		for (size_t i = 0u; i < cpu_codes.size(); ++i) {
			if (mtl_codes[i] == cpu_codes[i])
				matches++;
		}
		const double agree = cpu_codes.empty() ? 0.0
		                                       : (static_cast<double>(matches) /
		                                          static_cast<double>(cpu_codes.size()));
		g_worst_enc_agree = std::min(g_worst_enc_agree, agree);
		CHECKF(agree >= 0.99, "encoder n=%zu agreement=%.4f (< 0.99)", n_samp, agree);
	}

	/* 3. Invalid inputs return -EINVAL */
	{
		std::vector<float> emb;
		std::vector<int32_t> codes;
		uint32_t nf = 0u;
		CHECK(mtl_hf->extract_speaker_embedding(nullptr, 100u, emb, &err) == -EINVAL);
		CHECK(mtl_hf->extract_speaker_embedding(pcm_a.data(), 0u, emb, &err) == -EINVAL);
		CHECK(mtl_hf->encode_audio_codes(nullptr, 100u, codes, nf, &err) == -EINVAL);
		CHECK(mtl_hf->encode_audio_codes(pcm_a.data(), 0u, codes, nf, &err) == -EINVAL);
		const size_t too_many =
			static_cast<size_t>(kMaxMaxRefAudioSec) * cfg_hf.tts.enc_input_sample_rate +
			1u;
		CHECK(mtl_hf->encode_audio_codes(pcm_a.data(), too_many, codes, nf, &err) ==
		      -EINVAL);

		/* Non-finite reference PCM is rejected by both encoders */
		for (float bad : {std::numeric_limits<float>::quiet_NaN(),
		                  std::numeric_limits<float>::infinity(),
		                  -std::numeric_limits<float>::infinity()}) {
			std::vector<float> pcm_bad = pcm_a;
			pcm_bad[pcm_bad.size() / 2u] = bad;
			CHECK(mtl_hf->extract_speaker_embedding(pcm_bad.data(), pcm_bad.size(), emb,
			                                        &err) == -EINVAL);
			CHECK(mtl_hf->encode_audio_codes(pcm_bad.data(), pcm_bad.size(), codes, nf,
			                                 &err) == -EINVAL);
			CHECK(codes.empty() && nf == 0u);
		}
	}

	/* 4. End-to-end Qwen3TtsEngine Base cloning parity (x-vector & full ICL) */
	{
		Tokenizer tok;
		CHECK(tok.load_from_store(*store_hf, &err) == 0);
		ModelConfig e2e_cfg = cfg_hf;
		e2e_cfg.tts.default_max_new_tokens = 4u;

		Qwen3TtsEngine eng_cpu, eng_mtl;
		CHECK(eng_cpu.init(*store_hf, e2e_cfg.tts, tok, create_cpu_tts_backend(), &err) ==
		      0);
		CHECK(eng_mtl.init(*store_hf, e2e_cfg.tts, tok, create_metal_tts_backend(), &err) ==
		      0);
		CHECK(eng_mtl.supports_voice_cloning());
		CHECK(std::string(eng_mtl.backend_name()) == "metal");

		/* x-vector only */
		{
			TtsRequest req;
			req.input = "hello";
			req.ref_audio_pcm_24k = pcm_a;
			req.x_vector_only = true;
			req.temperature = 0.0f;
			req.subtalker_temperature = 0.0f;
			req.repetition_penalty = 1.0f;
			req.has_seed = true;
			req.seed = 42u;

			TtsResult res_cpu, res_mtl;
			CHECKF(eng_cpu.synthesize(req, res_cpu, &err) == 0, "cpu xvec: %s",
			       err.c_str());
			CHECKF(eng_mtl.synthesize(req, res_mtl, &err) == 0, "mtl xvec: %s",
			       err.c_str());
			CHECK(res_mtl.n_codec_frames == res_cpu.n_codec_frames);
			const double diff = max_abs_diff(res_mtl.pcm_24k, res_cpu.pcm_24k);
			g_worst_e2e_diff = std::max(g_worst_e2e_diff, diff);
			CHECKF(diff < 5e-4, "e2e xvec max_abs=%.3e", diff);

			/* Cache hit */
			TtsResult res_mtl2;
			CHECK(eng_mtl.synthesize(req, res_mtl2, &err) == 0);
			CHECK(eng_mtl.voice_cache_stats().hits == 1u);
			CHECK(res_mtl2.pcm_24k == res_mtl.pcm_24k);
		}

		/* Full ICL */
		{
			TtsRequest req;
			req.input = "hello";
			req.ref_audio_pcm_24k = pcm_a;
			req.ref_text = "world";
			req.x_vector_only = false;
			req.temperature = 0.0f;
			req.subtalker_temperature = 0.0f;
			req.repetition_penalty = 1.0f;
			req.has_seed = true;
			req.seed = 123u;

			TtsResult res_cpu, res_mtl;
			CHECKF(eng_cpu.synthesize(req, res_cpu, &err) == 0, "cpu icl: %s",
			       err.c_str());
			CHECKF(eng_mtl.synthesize(req, res_mtl, &err) == 0, "mtl icl: %s",
			       err.c_str());
			CHECK(res_mtl.n_codec_frames == res_cpu.n_codec_frames);
			const double diff = max_abs_diff(res_mtl.pcm_24k, res_cpu.pcm_24k);
			g_worst_e2e_diff = std::max(g_worst_e2e_diff, diff);
			CHECKF(diff < 5e-4, "e2e icl max_abs=%.3e", diff);
		}
	}

	/* 5. CustomVoice checkpoint invariance & clean re-init unload */
	{
		TempDir dir_cv("cv");
		build_tiny_checkpoint(dir_cv.path, false, /*is_base_mode=*/false);
		std::unique_ptr<ModelStore> store_cv;
		CHECK(open_model_store(dir_cv.path.string(), store_cv, &err) == 0);
		ModelConfig cfg_cv{};
		CHECK(store_cv->parse_model_config(cfg_cv, &err) == 0);
		Tokenizer tok_cv;
		CHECK(tok_cv.load_from_store(*store_cv, &err) == 0);

		/* Re-init Base backend with CustomVoice -> cloning cleanly disabled */
		CHECK(mtl_hf->init(*store_cv, cfg_cv.tts, &err) == 0);
		CHECK(!mtl_hf->supports_voice_cloning());
		std::vector<float> emb;
		std::vector<int32_t> codes;
		uint32_t nf = 0u;
		CHECK(mtl_hf->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), emb, &err) ==
		      -ENOTSUP);
		CHECK(mtl_hf->encode_audio_codes(pcm_a.data(), pcm_a.size(), codes, nf, &err) ==
		      -ENOTSUP);

		/* CustomVoice synthesis parity unaffected */
		Qwen3TtsEngine cv_cpu, cv_mtl;
		CHECK(cv_cpu.init(*store_cv, cfg_cv.tts, tok_cv, create_cpu_tts_backend(), &err) ==
		      0);
		CHECK(cv_mtl.init(*store_cv, cfg_cv.tts, tok_cv, create_metal_tts_backend(),
		                  &err) == 0);
		CHECK(!cv_mtl.supports_voice_cloning());

		TtsRequest req;
		req.input = "hello";
		req.voice = "vivian";
		req.language = "en";
		req.temperature = 0.0f;
		req.subtalker_temperature = 0.0f;
		req.repetition_penalty = 1.0f;
		req.has_seed = true;
		req.seed = 42u;
		TtsResult res_cpu, res_mtl;
		CHECK(cv_cpu.synthesize(req, res_cpu, &err) == 0);
		CHECK(cv_mtl.synthesize(req, res_mtl, &err) == 0);
		CHECK(max_abs_diff(res_mtl.pcm_24k, res_cpu.pcm_24k) < 5e-4);

		/* Re-init back to Base -> cloning works cleanly again */
		CHECK(mtl_hf->init(*store_hf, cfg_hf.tts, &err) == 0);
		CHECK(mtl_hf->supports_voice_cloning());
		CHECK(mtl_hf->extract_speaker_embedding(pcm_a.data(), pcm_a.size(), emb, &err) ==
		      0);
		CHECK(cosine_sim(emb, cpu_emb_hf) >= 0.9999);
	}
}

/*
 * Codebook larger than one threadgroup pass (> 256 entries): rows are strided across
 * simdgroups, so the argmin and its lowest-index tie-break must reduce across simdgroups.
 */
std::vector<float> make_modulated_chirp_pcm(size_t n_samples)
{
	std::vector<float> pcm(n_samples);
	uint32_t s = 12345u;
	for (size_t i = 0u; i < n_samples; ++i) {
		const float t = static_cast<float>(i) / 24000.0f;
		s = s * 1664525u + 1013904223u;
		const float noise =
			(static_cast<float>(s >> 8) / static_cast<float>(1u << 24)) - 0.5f;
		const float amp =
			0.1f + 0.3f * (0.5f + 0.5f * std::sinf(2.0f * 3.14159265f * 3.0f * t));
		const float phase = 2.0f * 3.14159265f * (150.0f * t + 1500.0f * t * t);
		pcm[i] = amp * std::sinf(phase) + 0.05f * noise;
	}
	return pcm;
}

/* ASP tdnn is tanh(relu(conv)); negative pre-activations must clamp to zero before tanh. */
void test_asp_relu_before_tanh_parity()
{
	if (g_skip_metal)
		return;
	const auto pcm = make_modulated_chirp_pcm(14400u);
	for (const bool mlx_layout : {false, true}) {
		TempDir dir("asp_relu");
		build_tiny_checkpoint(dir.path, mlx_layout, true, 16u, false, true);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(dir.path.string(), store, &err) == 0);
		ModelConfig cfg{};
		CHECK(store->parse_model_config(cfg, &err) == 0);

		auto cpu = create_cpu_tts_backend();
		auto mtl = create_metal_tts_backend();
		CHECKF(cpu && cpu->init(*store, cfg.tts, &err) == 0, "cpu asp init: %s",
		       err.c_str());
		CHECKF(mtl && mtl->init(*store, cfg.tts, &err) == 0, "metal asp init: %s",
		       err.c_str());
		if (!cpu || !mtl)
			return;

		std::vector<float> ce, me;
		CHECK(cpu->extract_speaker_embedding(pcm.data(), pcm.size(), ce, &err) == 0);
		CHECKF(mtl->extract_speaker_embedding(pcm.data(), pcm.size(), me, &err) == 0,
		       "metal asp embed: %s", err.c_str());
		const double cs = cosine_sim(me, ce);
		const double md = max_abs_diff(me, ce);
		double nrm = 0.0;
		for (float v : ce)
			nrm = std::max(nrm, std::fabs(static_cast<double>(v)));
		std::printf("asp_relu parity (mlx=%d): cos=%.8f max_abs=%.3e (|emb|max=%.3e)\n",
		            mlx_layout ? 1 : 0, cs, md, nrm);
		CHECKF(cs >= 0.99999, "asp relu cos=%.8f", cs);
		CHECKF(md < 1e-4, "asp relu max_abs=%.3e", md);
	}
}

void test_large_codebook_parity()
{
	if (g_skip_metal)
		return;
	const auto pcm = make_sine_pcm(14400u, 220.0f);
	for (const bool identical : {false, true}) {
		TempDir dir("cb512");
		build_tiny_checkpoint(dir.path, false, true, 512u, identical);
		std::unique_ptr<ModelStore> store;
		std::string err;
		CHECK(open_model_store(dir.path.string(), store, &err) == 0);
		ModelConfig cfg{};
		CHECK(store->parse_model_config(cfg, &err) == 0);
		CHECK(cfg.tts.enc_codebook_size == 512u);

		auto cpu = create_cpu_tts_backend();
		auto mtl = create_metal_tts_backend();
		CHECKF(cpu && cpu->init(*store, cfg.tts, &err) == 0, "cpu cb512 init: %s",
		       err.c_str());
		CHECKF(mtl && mtl->init(*store, cfg.tts, &err) == 0, "metal cb512 init: %s",
		       err.c_str());
		if (!cpu || !mtl)
			return;

		std::vector<int32_t> cc, mc;
		uint32_t cn = 0u, mn = 0u;
		CHECK(cpu->encode_audio_codes(pcm.data(), pcm.size(), cc, cn, &err) == 0);
		CHECKF(mtl->encode_audio_codes(pcm.data(), pcm.size(), mc, mn, &err) == 0,
		       "metal cb512 encode: %s", err.c_str());
		CHECK(cn == mn);
		CHECK(cc.size() == mc.size());
		size_t matches = 0u;
		bool in_range = true;
		for (size_t i = 0u; i < cc.size() && i < mc.size(); ++i) {
			matches += (cc[i] == mc[i]) ? 1u : 0u;
			in_range = in_range && mc[i] >= 0 && mc[i] < 512;
		}
		CHECK(in_range);
		const double agree =
			cc.empty() ? 0.0
				   : static_cast<double>(matches) / static_cast<double>(cc.size());
		g_worst_enc_agree = std::min(g_worst_enc_agree, agree);
		CHECKF(identical ? matches == cc.size() : agree >= 0.99,
		       "cb512 identical=%d agreement=%.4f", identical ? 1 : 0, agree);
		if (identical) {
			for (int32_t c : mc)
				CHECK(c == 0);
		}
	}
}

} /* namespace */

int main()
{
	const char *skip_env = std::getenv("CINDER_TEST_SKIP_METAL");
	g_skip_metal = (skip_env && std::strcmp(skip_env, "1") == 0);

	test_cloning_backend_parity();
	test_large_codebook_parity();
	test_asp_relu_before_tanh_parity();

	if (g_failures == 0) {
		std::printf("test_engine_tts_cloning_metal: PASS%s (min_spk_cos=%.6f, "
		            "max_spk_diff=%.3e, min_enc_agree=%.4f, max_e2e_diff=%.3e)\n",
		            g_skip_metal ? " (CPU-only)" : "", g_worst_spk_cos, g_worst_spk_diff,
		            g_worst_enc_agree, g_worst_e2e_diff);
		return 0;
	}
	std::fprintf(stderr, "test_engine_tts_cloning_metal: %d failure(s)\n", g_failures);
	return 1;
}
