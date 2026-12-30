/*
 * Cinder: tests/test_engine_tts_cloning_hip.cpp
 *
 * Mock-HIP (offline ASan/UBSan) and optional live-R9700 parity tests
 * (CINDER_TEST_LIVE_HIP=1) for WS-5c.2 Qwen3-TTS Base Voice Cloning on
 * HipTtsBackend:
 *   - Base 0.6B-style (HF [O,I,K] speaker_encoder, downsample=true) and
 *     1.7B-style (MLX [O,K,I] speaker_encoder, downsample=false) loading
 *   - Non-Base CustomVoice rejection (-ENOTSUP) for voice-cloning methods
 *   - Verification of all 27 tts_* kernel resolutions and decoded launch args
 *     across ECAPA-TDNN speaker_encoder and Mimi 12 Hz speech_tokenizer encoder
 *   - Scratch growth & reuse (zero allocations on shorter subsequent clips)
 *   - Fault injection rollback (hipMalloc, hipMemcpyAsync, hipModuleLaunchKernel,
 *     enc_head_dim > 256) with zero leaks / zero pending async ops
 *   - Live R9700 CPU-vs-HIP numerical parity when CINDER_TEST_LIVE_HIP=1
 */

#include "formats/hf_config.h"
#include "base/json.h"
#include "harness/mock_hip.h"
#include "core/model_config.h"
#include "formats/model_store.h"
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
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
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

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
			g_failures++;                                                              \
			return;                                                                    \
		}                                                                                  \
	} while (0)

#define CHECK_EQ(a, b)                                                                             \
	do {                                                                                       \
		const long long a_ = static_cast<long long>(a);                                    \
		const long long b_ = static_cast<long long>(b);                                    \
		if (a_ != b_) {                                                                    \
			std::fprintf(stderr, "FAIL %s:%d: %s == %s (%lld vs %lld)\n", __FILE__,    \
			             __LINE__, #a, #b, a_, b_);                                    \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

namespace
{

struct TempDir {
	std::filesystem::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_tts_clone_hip_") + tag + "_XXXXXX";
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
		if (!e.bytes.empty()) {
			f.write(reinterpret_cast<const char *>(e.bytes.data()),
			        static_cast<std::streamsize>(e.bytes.size()));
		}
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
	std::vector<uint8_t> b(v.size() * sizeof(float));
	if (!v.empty())
		std::memcpy(b.data(), v.data(), b.size());
	return b;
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

struct CloneCaseSpec {
	std::string name;
	std::string model_size = "0b6";
	bool is_base = true;
	bool mlx_spk_conv_layout = false;
	bool has_downsample = true;
	uint32_t hidden = 16u;
	uint32_t cp_hidden = 16u;
	uint32_t spk_c1 = 8u; /* test equal vs unequal residual channels across block 1 */
	uint32_t enc_head_dim = 4u;
};

struct CloneCase {
	CloneCaseSpec spec;
	std::unique_ptr<TempDir> dir;
	ModelConfig mc;
	std::unique_ptr<ModelStore> store;
	std::vector<float> pcm_short;
	std::vector<float> pcm_long;
};

std::unique_ptr<CloneCase> make_clone_case(const CloneCaseSpec &sp)
{
	auto c = std::make_unique<CloneCase>();
	c->spec = sp;
	c->dir = std::make_unique<TempDir>(sp.name.c_str());
	const auto &dir = c->dir->path;
	std::filesystem::create_directories(dir / "speech_tokenizer");

	const uint32_t H = sp.hidden;
	const uint32_t TH = 16u;
	const uint32_t INTER = 32u;
	const uint32_t NL = 1u;
	const uint32_t NH = 2u;
	const uint32_t NKV = 2u;
	const uint32_t HD = 8u;
	const uint32_t CP_H = sp.cp_hidden;
	const uint32_t CP_INTER = 32u;
	const uint32_t CP_HD = 8u;
	const uint32_t VOCAB = 1040u;
	const uint32_t TVOCAB = 64u;
	const uint32_t CP_VOCAB = 16u;
	const uint32_t G = 3u;

	const uint32_t SPK_MEL = 8u;
	const uint32_t SPK_C0 = 8u;
	const uint32_t SPK_C1 = sp.spk_c1;
	const uint32_t SPK_C2 = 8u;
	const uint32_t SPK_C3 = 8u;
	const uint32_t SPK_C4 = SPK_C1 + SPK_C2 + SPK_C3;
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
	const uint32_t ENC_CB_DIM = 4u;
	const uint32_t ENC_CB_SZ = 16u;
	const uint32_t ENC_DS_RATE = sp.has_downsample ? 16u : 8u;

	const std::string mode_str = sp.is_base ? "base" : "custom_voice";
	std::string cfg_json = "{\n"
	                       "  \"model_type\": \"qwen3_tts\",\n"
	                       "  \"tts_model_type\": \"" +
	                       mode_str +
	                       "\",\n"
	                       "  \"tts_model_size\": \"" +
	                       sp.model_size +
	                       "\",\n"
	                       "  \"im_start_token_id\": 1,\n"
	                       "  \"im_end_token_id\": 2,\n"
	                       "  \"assistant_token_id\": 3,\n"
	                       "  \"tts_bos_token_id\": 4,\n"
	                       "  \"tts_eos_token_id\": 5,\n"
	                       "  \"tts_pad_token_id\": 6,\n"
	                       "  \"speaker_encoder_config\": {\n"
	                       "    \"enc_dim\": " +
	                       std::to_string(H) +
	                       ",\n"
	                       "    \"sample_rate\": 24000,\n"
	                       "    \"mel_dim\": " +
	                       std::to_string(SPK_MEL) +
	                       ",\n"
	                       "    \"enc_channels\": [" +
	                       std::to_string(SPK_C0) + ", " + std::to_string(SPK_C1) + ", " +
	                       std::to_string(SPK_C2) + ", " + std::to_string(SPK_C3) + ", " +
	                       std::to_string(SPK_C4) +
	                       "],\n"
	                       "    \"enc_kernel_sizes\": [5, 3, 3, 3, 1],\n"
	                       "    \"enc_dilations\": [1, 2, 3, 4, 1],\n"
	                       "    \"enc_attention_channels\": " +
	                       std::to_string(SPK_ATTN) +
	                       ",\n"
	                       "    \"enc_res2net_scale\": " +
	                       std::to_string(SPK_SCALE) +
	                       ",\n"
	                       "    \"enc_se_channels\": " +
	                       std::to_string(SPK_SE) +
	                       "\n"
	                       "  },\n"
	                       "  \"talker_config\": {\n"
	                       "    \"hidden_size\": " +
	                       std::to_string(H) +
	                       ",\n"
	                       "    \"text_hidden_size\": " +
	                       std::to_string(TH) +
	                       ",\n"
	                       "    \"intermediate_size\": " +
	                       std::to_string(INTER) +
	                       ",\n"
	                       "    \"num_hidden_layers\": " +
	                       std::to_string(NL) +
	                       ",\n"
	                       "    \"num_attention_heads\": " +
	                       std::to_string(NH) +
	                       ",\n"
	                       "    \"num_key_value_heads\": " +
	                       std::to_string(NKV) +
	                       ",\n"
	                       "    \"head_dim\": " +
	                       std::to_string(HD) +
	                       ",\n"
	                       "    \"vocab_size\": " +
	                       std::to_string(VOCAB) +
	                       ",\n"
	                       "    \"text_vocab_size\": " +
	                       std::to_string(TVOCAB) +
	                       ",\n"
	                       "    \"max_position_embeddings\": 256,\n"
	                       "    \"num_code_groups\": " +
	                       std::to_string(G) +
	                       ",\n"
	                       "    \"rms_norm_eps\": 1e-6,\n"
	                       "    \"rope_theta\": 10000.0,\n"
	                       "    \"codec_pad_id\": 1024,\n"
	                       "    \"codec_bos_id\": 1025,\n"
	                       "    \"codec_eos_token_id\": 1026,\n"
	                       "    \"codec_think_id\": 1027,\n"
	                       "    \"codec_nothink_id\": 1028,\n"
	                       "    \"codec_think_bos_id\": 1029,\n"
	                       "    \"codec_think_eos_id\": 1030,\n"
	                       "    \"spk_id\": {\"vivian\": 1031},\n"
	                       "    \"codec_language_id\": {\"english\": 1032},\n"
	                       "    \"code_predictor_config\": {\n"
	                       "      \"hidden_size\": " +
	                       std::to_string(CP_H) +
	                       ",\n"
	                       "      \"intermediate_size\": " +
	                       std::to_string(CP_INTER) +
	                       ",\n"
	                       "      \"num_hidden_layers\": 1,\n"
	                       "      \"num_attention_heads\": 2,\n"
	                       "      \"num_key_value_heads\": 2,\n"
	                       "      \"head_dim\": " +
	                       std::to_string(CP_HD) +
	                       ",\n"
	                       "      \"vocab_size\": " +
	                       std::to_string(CP_VOCAB) +
	                       ",\n"
	                       "      \"num_code_groups\": " +
	                       std::to_string(G) +
	                       ",\n"
	                       "      \"rms_norm_eps\": 1e-6,\n"
	                       "      \"rope_theta\": 10000.0\n"
	                       "    }\n"
	                       "  }\n"
	                       "}\n";
	write_text_file(dir / "config.json", cfg_json);

	std::string tok_json = R"({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {
      "<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "assistant": 3,
      "<tts_bos|>": 4, "<tts_eos|>": 5, "<tts_pad>": 6, "\n": 7
    },
    "merges": []
  },
  "added_tokens": []
})";
	write_text_file(dir / "tokenizer.json", tok_json);

	std::string st_cfg = "{\n"
	                     "  \"output_sample_rate\": 24000,\n"
	                     "  \"decode_upsample_rate\": 16,\n"
	                     "  \"input_sample_rate\": 24000,\n"
	                     "  \"encode_downsample_rate\": " +
	                     std::to_string(ENC_DS_RATE) +
	                     ",\n"
	                     "  \"encoder_valid_num_quantizers\": 3,\n"
	                     "  \"decoder_config\": {\n"
	                     "    \"codebook_dim\": 8,\n"
	                     "    \"codebook_size\": 16,\n"
	                     "    \"latent_dim\": 8,\n"
	                     "    \"decoder_dim\": 16,\n"
	                     "    \"hidden_size\": 8,\n"
	                     "    \"intermediate_size\": 16,\n"
	                     "    \"num_hidden_layers\": 1,\n"
	                     "    \"num_attention_heads\": 2,\n"
	                     "    \"num_key_value_heads\": 2,\n"
	                     "    \"head_dim\": 4,\n"
	                     "    \"sliding_window\": 16,\n"
	                     "    \"rms_norm_eps\": 1e-5,\n"
	                     "    \"rope_theta\": 10000.0,\n"
	                     "    \"upsampling_ratios\": [2],\n"
	                     "    \"upsample_rates\": [4, 2]\n"
	                     "  },\n"
	                     "  \"encoder_config\": {\n"
	                     "    \"sampling_rate\": 24000,\n"
	                     "    \"num_semantic_quantizers\": 1,\n"
	                     "    \"codebook_size\": 16,\n"
	                     "    \"codebook_dim\": 4,\n"
	                     "    \"hidden_size\": 8,\n"
	                     "    \"intermediate_size\": 16,\n"
	                     "    \"num_hidden_layers\": 1,\n"
	                     "    \"num_attention_heads\": 2,\n"
	                     "    \"num_key_value_heads\": 2,\n"
	                     "    \"head_dim\": " +
	                     std::to_string(sp.enc_head_dim) +
	                     ",\n"
	                     "    \"num_filters\": 4,\n"
	                     "    \"compress\": 2,\n"
	                     "    \"kernel_size\": 7,\n"
	                     "    \"last_kernel_size\": 3,\n"
	                     "    \"residual_kernel_size\": 3,\n"
	                     "    \"sliding_window\": 16,\n"
	                     "    \"norm_eps\": 1e-5,\n"
	                     "    \"rope_theta\": 10000.0,\n"
	                     "    \"upsampling_ratios\": [4, 2]\n"
	                     "  }\n"
	                     "}\n";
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

	if (H != CP_H)
		push_lin(main_st, "talker.code_predictor.small_to_mtp_projection", CP_H, H, true,
		         seed);

	for (uint32_t g = 0u; g < G - 1u; ++g) {
		push_f32(main_st,
		         "talker.code_predictor.model.codec_embedding." + std::to_string(g) +
		                 ".weight",
		         {CP_VOCAB, H}, det_vec(static_cast<size_t>(CP_VOCAB) * H, seed++));
		push_lin(main_st, "talker.code_predictor.lm_head." + std::to_string(g), CP_VOCAB,
		         CP_H, false, seed);
	}
	{
		const std::string p = "talker.code_predictor.model.layers.0.";
		push_f32(main_st, p + "input_layernorm.weight", {CP_H},
		         std::vector<float>(CP_H, 1.0f));
		push_f32(main_st, p + "post_attention_layernorm.weight", {CP_H},
		         std::vector<float>(CP_H, 1.0f));
		push_f32(main_st, p + "self_attn.q_norm.weight", {CP_HD},
		         std::vector<float>(CP_HD, 1.0f));
		push_f32(main_st, p + "self_attn.k_norm.weight", {CP_HD},
		         std::vector<float>(CP_HD, 1.0f));
		push_lin(main_st, p + "self_attn.q_proj", 2u * CP_HD, CP_H, false, seed);
		push_lin(main_st, p + "self_attn.k_proj", 2u * CP_HD, CP_H, false, seed);
		push_lin(main_st, p + "self_attn.v_proj", 2u * CP_HD, CP_H, false, seed);
		push_lin(main_st, p + "self_attn.o_proj", CP_H, 2u * CP_HD, false, seed);
		push_lin(main_st, p + "mlp.gate_proj", CP_INTER, CP_H, false, seed);
		push_lin(main_st, p + "mlp.up_proj", CP_INTER, CP_H, false, seed);
		push_lin(main_st, p + "mlp.down_proj", CP_H, CP_INTER, false, seed);
		push_f32(main_st, "talker.code_predictor.model.norm.weight", {CP_H},
		         std::vector<float>(CP_H, 1.0f));
	}

	if (sp.is_base) {
		uint32_t spk_seed = 777u;
		push_conv(main_st, "speaker_encoder.blocks.0.conv", SPK_C0, SPK_MEL, 5u,
		          sp.mlx_spk_conv_layout, spk_seed);
		const std::array<uint32_t, 3> spk_cs = {SPK_C1, SPK_C2, SPK_C3};
		uint32_t prev_c = SPK_C0;
		for (uint32_t b = 0u; b < 3u; ++b) {
			const uint32_t cc_out = spk_cs[b];
			const std::string p =
				"speaker_encoder.blocks." + std::to_string(b + 1u) + ".";
			push_conv(main_st, p + "tdnn1.conv", cc_out, prev_c, 1u,
			          sp.mlx_spk_conv_layout, spk_seed);
			const uint32_t chunk_c = cc_out / SPK_SCALE;
			for (uint32_t s = 0u; s < SPK_SCALE - 1u; ++s) {
				push_conv(main_st,
				          p + "res2net_block.blocks." + std::to_string(s) + ".conv",
				          chunk_c, chunk_c, 3u, sp.mlx_spk_conv_layout, spk_seed);
			}
			push_conv(main_st, p + "tdnn2.conv", cc_out, cc_out, 1u,
			          sp.mlx_spk_conv_layout, spk_seed);
			push_conv(main_st, p + "se_block.conv1", SPK_SE, cc_out, 1u,
			          sp.mlx_spk_conv_layout, spk_seed);
			push_conv(main_st, p + "se_block.conv2", cc_out, SPK_SE, 1u,
			          sp.mlx_spk_conv_layout, spk_seed);
			prev_c = cc_out;
		}
		push_conv(main_st, "speaker_encoder.mfa.conv", SPK_C4, SPK_C4, 1u,
		          sp.mlx_spk_conv_layout, spk_seed);
		push_conv(main_st, "speaker_encoder.asp.tdnn.conv", SPK_ATTN, 3u * SPK_C4, 1u,
		          sp.mlx_spk_conv_layout, spk_seed);
		push_conv(main_st, "speaker_encoder.asp.conv", SPK_C4, SPK_ATTN, 1u,
		          sp.mlx_spk_conv_layout, spk_seed);
		push_conv(main_st, "speaker_encoder.fc", H, 2u * SPK_C4, 1u, sp.mlx_spk_conv_layout,
		          spk_seed);
	}
	write_safetensors(dir / "model.safetensors", main_st);

	std::vector<StEntry> st;
	uint32_t dseed = 2000u;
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

	uint32_t eseed = 5000u;
	push_conv(st, "encoder.encoder.layers.0.conv", ENC_FILTERS, 1u, 7u, false, eseed);
	const std::array<uint32_t, 2> enc_ratios = {2u, 4u};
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
		const uint32_t q_dim = 2u * sp.enc_head_dim;
		const uint32_t kv_dim = 2u * sp.enc_head_dim;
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
		push_lin(st, p + "self_attn.q_proj", q_dim, ENC_H, false, eseed);
		push_lin(st, p + "self_attn.k_proj", kv_dim, ENC_H, false, eseed);
		push_lin(st, p + "self_attn.v_proj", kv_dim, ENC_H, false, eseed);
		push_lin(st, p + "self_attn.o_proj", ENC_H, q_dim, false, eseed);
		push_lin(st, p + "mlp.fc1", ENC_INTER, ENC_H, false, eseed);
		push_lin(st, p + "mlp.fc2", ENC_H, ENC_INTER, false, eseed);
	}
	if (sp.has_downsample) {
		push_conv(st, "encoder.downsample.conv", ENC_H, ENC_H, 4u, false, eseed,
		          /*with_bias=*/false);
	}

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

	std::string err;
	if (open_model_store(dir.string(), c->store, &err) != 0 || !c->store) {
		std::fprintf(stderr, "open_model_store failed (%s): %s\n", sp.name.c_str(),
		             err.c_str());
		g_failures++;
		return nullptr;
	}
	if (c->store->parse_model_config(c->mc, &err) != 0) {
		std::fprintf(stderr, "parse_model_config failed (%s): %s\n", sp.name.c_str(),
		             err.c_str());
		g_failures++;
		return nullptr;
	}

	auto make_sine = [](size_t n_samples, float freq) {
		std::vector<float> pcm(n_samples);
		for (size_t i = 0u; i < n_samples; ++i) {
			pcm[i] = 0.25f * std::sinf(2.0f * 3.14159265f * freq *
			                           static_cast<float>(i) / 24000.0f);
		}
		return pcm;
	};
	c->pcm_short = make_sine(2400u, 330.0f); /* 0.1 s */
	c->pcm_long = make_sine(4800u, 440.0f);  /* 0.2 s */
	return c;
}

struct MockCtx {
	void *dl = nullptr;
	struct mock_hip_state *(*get_state)(void) = nullptr;
	void (*reset_state)(void) = nullptr;
	const char *(*function_name)(int) = nullptr;
	int (*set_signature)(const char *, const char *) = nullptr;

	~MockCtx()
	{
		if (dl)
			dlclose(dl);
	}
};

bool open_mock_ctx(const std::string &path, MockCtx &out)
{
	out.dl = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
	if (!out.dl) {
		std::fprintf(stderr, "dlopen(%s) failed: %s\n", path.c_str(), dlerror());
		g_failures++;
		return false;
	}
	auto load_fn = [&](const char *name, auto &dst) -> bool {
		void *sym = dlsym(out.dl, name);
		if (!sym) {
			std::fprintf(stderr, "dlsym(%s) failed\n", name);
			g_failures++;
			return false;
		}
		std::memcpy(&dst, &sym, sizeof(dst));
		return true;
	};
	return load_fn("mock_hip_get_state", out.get_state) &&
	       load_fn("mock_hip_reset_state", out.reset_state) &&
	       load_fn("mock_hip_function_name", out.function_name) &&
	       load_fn("mock_hip_set_signature", out.set_signature);
}

void register_all_tts_signatures(const MockCtx &mc)
{
	struct SigSpec {
		const char *name;
		const char *sig;
	};
	static const SigSpec kSigs[] = {
		{"tts_rmsnorm_f32", "pppuuf"},
		{"tts_qk_norm_rope_f32", "ppppppuuuuufu"},
		{"tts_gemm_f16", "ppppuuuuu"},
		{"tts_gemv_f16", "ppppuuuu"},
		{"tts_gemm_f32", "ppppuuuuu"},
		{"tts_swiglu_f32", "pppQ"},
		{"tts_gqa_attn_f32", "ppppuuuuuuu"},
		{"tts_layer_scale_add_f32", "pppuu"},
		{"tts_rvq_lookup_f32", "pppppuuuu"},
		{"tts_transpose_f32", "ppuu"},
		{"tts_causal_conv1d_f32", "ppppuuuuuuu"},
		{"tts_causal_conv_transpose1d_f32", "ppppuuuuuu"},
		{"tts_snake_beta_f32", "ppppuu"},
		{"tts_layernorm_f32", "ppppuuf"},
		{"tts_gelu_exact_f32", "ppQ"},
		{"tts_gamma_res_add_f32", "pppuu"},
		{"tts_clamp_f32", "ppQff"},
		{"tts_conv1d_reflect_f32", "ppppuuuuuu"},
		{"tts_vec_add_f32", "pppQ"},
		{"tts_se_mean_f32", "ppuu"},
		{"tts_se_gate_res_f32", "pppuu"},
		{"tts_asp_cat_f32", "ppuu"},
		{"tts_asp_pool_f32", "pppuu"},
		{"tts_mimi_causal_conv1d_f32", "ppppuuuuuuuu"},
		{"tts_elu_f32", "ppQ"},
		{"tts_layernorm_rows_f32", "ppppuuf"},
		{"tts_rvq_nearest_l2_f32", "pppuuuuuu"},
	};
	for (const auto &s : kSigs)
		CHECK_EQ(mc.set_signature(s.name, s.sig), 0);
}

std::vector<const mock_hip_launch_record *> find_launches(const mock_hip_state *s, const char *name)
{
	std::vector<const mock_hip_launch_record *> out;
	for (int i = 0; i < s->launch_log_count; ++i) {
		if (std::strcmp(s->launch_log[i].name, name) == 0)
			out.push_back(&s->launch_log[i]);
	}
	return out;
}

bool function_resolved(const MockCtx &mc, const char *name)
{
	const mock_hip_state *s = mc.get_state();
	for (int i = 0; i < s->get_fn_calls; ++i) {
		if (std::strcmp(mc.function_name(i), name) == 0)
			return true;
	}
	return false;
}

void write_dummy_hsaco(const std::filesystem::path &p)
{
	std::vector<uint8_t> buf(128u, 0u);
	buf[0] = 0x7Fu;
	buf[1] = 'E';
	buf[2] = 'L';
	buf[3] = 'F';
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(buf.data()),
	        static_cast<std::streamsize>(buf.size()));
}

void run_mock_base_case(const MockCtx &mc, CloneCase &c)
{
	std::printf("[mock] HipTtsBackend Base cloning: %s (mlx=%d, downsample=%d)\n",
	            c.spec.name.c_str(), c.spec.mlx_spk_conv_layout ? 1 : 0,
	            c.spec.has_downsample ? 1 : 0);

	mc.reset_state();
	mock_hip_state *s = mc.get_state();
	std::string err;

	auto be = create_hip_tts_backend();
	REQUIRE(be != nullptr);
	CHECK(!be->supports_voice_cloning());

	/* Pre-init calls reject with -EINVAL */
	{
		std::vector<float> emb;
		std::vector<int32_t> codes;
		uint32_t nf = 0u;
		CHECK_EQ(be->extract_speaker_embedding(c.pcm_short.data(), c.pcm_short.size(), emb,
		                                       &err),
		         -EINVAL);
		CHECK_EQ(be->encode_audio_codes(c.pcm_short.data(), c.pcm_short.size(), codes, nf,
		                                &err),
		         -EINVAL);
	}

	REQUIRE(be->init(*c.store, c.mc.tts, &err) == 0);
	CHECK(be->supports_voice_cloning());
	CHECK_EQ(s->module_load_count, 1);
	CHECK(s->active_allocs > 0);
	CHECK(s->h2d_memcpy_count > 0);
	CHECK_EQ(s->pending_async_ops, 0);

	static const char *const kAllKernels[] = {
		"tts_rmsnorm_f32",
		"tts_qk_norm_rope_f32",
		"tts_gemm_f16",
		"tts_gemv_f16",
		"tts_gemm_f32",
		"tts_swiglu_f32",
		"tts_gqa_attn_f32",
		"tts_layer_scale_add_f32",
		"tts_rvq_lookup_f32",
		"tts_transpose_f32",
		"tts_causal_conv1d_f32",
		"tts_causal_conv_transpose1d_f32",
		"tts_snake_beta_f32",
		"tts_layernorm_f32",
		"tts_gelu_exact_f32",
		"tts_gamma_res_add_f32",
		"tts_clamp_f32",
		"tts_conv1d_reflect_f32",
		"tts_vec_add_f32",
		"tts_se_mean_f32",
		"tts_se_gate_res_f32",
		"tts_asp_cat_f32",
		"tts_asp_pool_f32",
		"tts_mimi_causal_conv1d_f32",
		"tts_elu_f32",
		"tts_layernorm_rows_f32",
		"tts_rvq_nearest_l2_f32",
	};
	for (const char *kname : kAllKernels)
		CHECK(function_resolved(mc, kname));

	/* 1. ECAPA-TDNN Speaker Encoder on short PCM */
	std::vector<float> emb;
	s->launch_log_count = 0;
	s->copy_log_count = 0;
	REQUIRE(be->extract_speaker_embedding(c.pcm_short.data(), c.pcm_short.size(), emb, &err) ==
	        0);
	CHECK_EQ(emb.size(), c.mc.tts.resolved_spk_enc_dim());
	CHECK_EQ(s->pending_async_ops, 0);

	const auto conv_ref = find_launches(s, "tts_conv1d_reflect_f32");
	const auto vec_add = find_launches(s, "tts_vec_add_f32");
	const auto se_mean = find_launches(s, "tts_se_mean_f32");
	const auto se_gate = find_launches(s, "tts_se_gate_res_f32");
	const auto asp_cat = find_launches(s, "tts_asp_cat_f32");
	const auto asp_pool = find_launches(s, "tts_asp_pool_f32");

	/*
	 * Conv1d calls per utterance:
	 *   block0 (1) + 3 * (tdnn1 (1) + 3 res2 + tdnn2 (1) + se_conv1 (1) + se_conv2 (1))
	 *   + mfa (1) + asp_tdnn (1) + asp_conv (1) + fc (1) = 1 + 3*7 + 4 = 26
	 */
	CHECK_EQ(conv_ref.size(), 26u);
	CHECK_EQ(vec_add.size(), 3u * (c.mc.tts.spk_res2net_scale - 2u));
	CHECK_EQ(se_mean.size(), 3u);
	CHECK_EQ(se_gate.size(), 3u);
	CHECK_EQ(asp_cat.size(), 1u);
	CHECK_EQ(asp_pool.size(), 1u);

	/* Verify Res2Net chunk-0 D2D copies (1 per SE-Res2Net block) */
	int spk_d2d = 0;
	for (int i = 0; i < s->copy_log_count; ++i) {
		if (s->copy_log[i].kind == MOCK_HIP_COPY_D2D)
			spk_d2d++;
	}
	CHECK_EQ(spk_d2d, 3);

	/* Check block0 ReLU, asp_tdnn ReLU-then-tanh, fc none + T=1 */
	CHECK_EQ(conv_ref.front()->args[9], 1u);
	CHECK_EQ(conv_ref[conv_ref.size() - 3u]->args[9], 3u); /* asp_tdnn: ReLU then tanh */
	CHECK_EQ(conv_ref.back()->args[6], 1u);                /* fc: T=1 */
	CHECK_EQ(conv_ref.back()->args[9], 0u);                /* fc: no act */

	/* Check SE residual pointer (0 when C_in != C_out, non-0 when equal) */
	if (c.spec.spk_c1 != c.mc.tts.spk_channels[0]) {
		CHECK_EQ(se_gate[0]->args[2], 0ull);
		CHECK_EQ(se_gate[1]->args[2], 0ull);
		CHECK(se_gate[2]->args[2] != 0ull);
	} else {
		CHECK(se_gate[0]->args[2] != 0ull);
		CHECK(se_gate[1]->args[2] != 0ull);
		CHECK(se_gate[2]->args[2] != 0ull);
	}

	/* Scratch growth & reuse for Speaker Encoder */
	const int m_spk_short = s->malloc_count;
	const int f_spk_short = s->free_count;
	REQUIRE(be->extract_speaker_embedding(c.pcm_long.data(), c.pcm_long.size(), emb, &err) ==
	        0);
	CHECK(s->malloc_count > m_spk_short);
	CHECK(s->free_count > f_spk_short);
	const int m_spk_long = s->malloc_count;
	const int f_spk_long = s->free_count;
	REQUIRE(be->extract_speaker_embedding(c.pcm_short.data(), c.pcm_short.size(), emb, &err) ==
	        0);
	CHECK_EQ(s->malloc_count, m_spk_long);
	CHECK_EQ(s->free_count, f_spk_long);

	/* Invalid inputs to extract_speaker_embedding */
	CHECK_EQ(be->extract_speaker_embedding(nullptr, 100u, emb, &err), -EINVAL);
	CHECK_EQ(be->extract_speaker_embedding(c.pcm_short.data(), 0u, emb, &err), -EINVAL);

	/* 2. Mimi 12 Hz Speech Tokenizer Encoder */
	std::vector<int32_t> codes;
	uint32_t n_frames = 0u;
	s->launch_log_count = 0;
	REQUIRE(be->encode_audio_codes(c.pcm_short.data(), c.pcm_short.size(), codes, n_frames,
	                               &err) == 0);
	const uint32_t expected_frames =
		static_cast<uint32_t>((c.pcm_short.size() + c.mc.tts.encode_downsample_rate - 1u) /
	                              c.mc.tts.encode_downsample_rate);
	CHECK_EQ(n_frames, expected_frames);
	CHECK_EQ(codes.size(), static_cast<size_t>(expected_frames) * c.mc.tts.num_code_groups);
	CHECK_EQ(s->pending_async_ops, 0);

	const auto mimi_conv = find_launches(s, "tts_mimi_causal_conv1d_f32");
	const auto elu_l = find_launches(s, "tts_elu_f32");
	const auto transp_l = find_launches(s, "tts_transpose_f32");
	const auto ln_rows = find_launches(s, "tts_layernorm_rows_f32");
	const auto gemm32 = find_launches(s, "tts_gemm_f32");
	const auto rope_l = find_launches(s, "tts_qk_norm_rope_f32");
	const auto gqa_l = find_launches(s, "tts_gqa_attn_f32");
	const auto ls_l = find_launches(s, "tts_layer_scale_add_f32");
	const auto gelu_l = find_launches(s, "tts_gelu_exact_f32");
	const auto rvq_l = find_launches(s, "tts_rvq_nearest_l2_f32");

	const size_t n_stages = c.mc.tts.enc_upsampling_ratios.size();
	const size_t expected_mimi_convs =
		1u + 3u * n_stages + 1u + (c.spec.has_downsample ? 1u : 0u);
	CHECK_EQ(mimi_conv.size(), expected_mimi_convs);
	CHECK_EQ(elu_l.size(), 3u * n_stages + 1u);
	/* Only the optional 25 -> 12.5 Hz downsample (last mimi conv) uses replicate padding */
	for (size_t i = 0u; i < mimi_conv.size(); ++i) {
		const bool is_ds = c.spec.has_downsample && i + 1u == mimi_conv.size();
		CHECK_EQ(mimi_conv[i]->args[11], is_ds ? 1u : 0u);
	}
	CHECK_EQ(transp_l.size(), c.spec.has_downsample ? 3u : 1u);
	CHECK_EQ(ln_rows.size(), static_cast<size_t>(c.mc.tts.enc_num_hidden_layers * 2u));
	CHECK_EQ(rope_l.size(), static_cast<size_t>(c.mc.tts.enc_num_hidden_layers));
	CHECK_EQ(gqa_l.size(), static_cast<size_t>(c.mc.tts.enc_num_hidden_layers));
	CHECK_EQ(ls_l.size(), static_cast<size_t>(c.mc.tts.enc_num_hidden_layers * 2u));
	CHECK_EQ(gelu_l.size(), static_cast<size_t>(c.mc.tts.enc_num_hidden_layers));
	CHECK_EQ(gemm32.size(), static_cast<size_t>(c.mc.tts.enc_num_hidden_layers * 6u + 2u));
	REQUIRE(rvq_l.size() == c.mc.tts.num_code_groups);

	/* Transformer RoPE & SWA args */
	for (uint32_t l = 0u; l < c.mc.tts.enc_num_hidden_layers; ++l) {
		CHECK_EQ(rope_l[l]->args[3], 0ull); /* no q_norm */
		CHECK_EQ(rope_l[l]->args[4], 0ull); /* no k_norm */
		CHECK_EQ(rope_l[l]->args[12], 0u);  /* NeoX RoPE */
		CHECK_EQ(gqa_l[l]->args[10], c.mc.tts.enc_sliding_window);
	}

	/* RVQ: group 0 (semantic) subtract_residual=0, acoustic groups subtract_residual=1 */
	CHECK_EQ(rvq_l[0]->args[3], expected_frames);
	CHECK_EQ(rvq_l[0]->args[4], c.mc.tts.enc_codebook_size);
	CHECK_EQ(rvq_l[0]->args[5], c.mc.tts.enc_codebook_dim);
	CHECK_EQ(rvq_l[0]->args[6], c.mc.tts.num_code_groups);
	CHECK_EQ(rvq_l[0]->args[7], 0u);
	CHECK_EQ(rvq_l[0]->args[8], 0u);
	for (uint32_t g = 1u; g < c.mc.tts.num_code_groups; ++g) {
		CHECK_EQ(rvq_l[g]->args[7], g);
		CHECK_EQ(rvq_l[g]->args[8], 1u);
	}

	/* Scratch growth & reuse for Speech Encoder */
	const int m_enc_short = s->malloc_count;
	const int f_enc_short = s->free_count;
	REQUIRE(be->encode_audio_codes(c.pcm_long.data(), c.pcm_long.size(), codes, n_frames,
	                               &err) == 0);
	CHECK(s->malloc_count > m_enc_short);
	CHECK(s->free_count > f_enc_short);
	const int m_enc_long = s->malloc_count;
	const int f_enc_long = s->free_count;
	REQUIRE(be->encode_audio_codes(c.pcm_short.data(), c.pcm_short.size(), codes, n_frames,
	                               &err) == 0);
	CHECK_EQ(s->malloc_count, m_enc_long);
	CHECK_EQ(s->free_count, f_enc_long);

	/* Invalid inputs to encode_audio_codes */
	CHECK_EQ(be->encode_audio_codes(nullptr, 100u, codes, n_frames, &err), -EINVAL);
	CHECK_EQ(be->encode_audio_codes(c.pcm_short.data(), 0u, codes, n_frames, &err), -EINVAL);
	CHECK_EQ(be->encode_audio_codes(c.pcm_short.data(),
	                                static_cast<size_t>(kMaxMaxRefAudioSec) *
	                                                c.mc.tts.enc_input_sample_rate +
	                                        1u,
	                                codes, n_frames, &err),
	         -EINVAL);
	{
		/* Non-finite PCM must be rejected before any device work. */
		std::vector<float> bad = c.pcm_short;
		const auto launches_before = s->launch_count;
		for (float v : {std::numeric_limits<float>::quiet_NaN(),
		                std::numeric_limits<float>::infinity()}) {
			bad[bad.size() / 2u] = v;
			CHECK_EQ(be->encode_audio_codes(bad.data(), bad.size(), codes, n_frames,
			                                &err),
			         -EINVAL);
			CHECK(codes.empty());
			CHECK_EQ(n_frames, 0u);
		}
		CHECK_EQ(s->launch_count, launches_before);
	}

	be.reset();
	CHECK_EQ(s->active_allocs, 0);
	CHECK_EQ(s->module_unload_count, s->module_load_count);
	CHECK_EQ(s->free_while_async_pending, 0);
}

void run_mock_non_base_and_errors(const MockCtx &mc, CloneCase &base_case, CloneCase &cv_case)
{
	std::printf("[mock] HipTtsBackend Base cloning: non-Base & fault injection\n");
	mock_hip_state *s = mc.get_state();
	std::string err;

	/* 1. CustomVoice checkpoint rejects voice cloning with -ENOTSUP */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		REQUIRE(be->init(*cv_case.store, cv_case.mc.tts, &err) == 0);
		CHECK(!be->supports_voice_cloning());

		std::vector<float> emb;
		std::vector<int32_t> codes;
		uint32_t nf = 0u;
		CHECK_EQ(be->extract_speaker_embedding(cv_case.pcm_short.data(),
		                                       cv_case.pcm_short.size(), emb, &err),
		         -ENOTSUP);
		CHECK_EQ(be->encode_audio_codes(cv_case.pcm_short.data(), cv_case.pcm_short.size(),
		                                codes, nf, &err),
		         -ENOTSUP);
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* 2. enc_head_dim > 256 rejected cleanly before device allocations */
	{
		mc.reset_state();
		CloneCaseSpec bad_sp;
		bad_sp.name = "bad_enc_hd";
		bad_sp.enc_head_dim = 512u;
		auto bad_c = make_clone_case(bad_sp);
		REQUIRE(bad_c != nullptr);
		auto be = create_hip_tts_backend();
		CHECK_EQ(be->init(*bad_c->store, bad_c->mc.tts, &err), -EINVAL);
		CHECK_EQ(s->active_allocs, 0);
	}

	/* 3. Mid-init hipMalloc failure during Base encoder weights upload rolls back cleanly */
	for (int fail_at : {10, 40, 80, 120}) {
		mc.reset_state();
		auto be = create_hip_tts_backend();
		s->fail_malloc_after = fail_at;
		CHECK(be->init(*base_case.store, base_case.mc.tts, &err) != 0);
		s->fail_malloc_after = -1;
		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
	}

	/* 4. Runtime failures during extract_speaker_embedding & encode_audio_codes */
	{
		mc.reset_state();
		auto be = create_hip_tts_backend();
		REQUIRE(be->init(*base_case.store, base_case.mc.tts, &err) == 0);

		std::vector<float> emb;
		std::vector<int32_t> codes;
		uint32_t nf = 0u;

		s->fail_malloc_after = 2;
		CHECK(be->extract_speaker_embedding(base_case.pcm_short.data(),
		                                    base_case.pcm_short.size(), emb, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK(emb.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_malloc_after = 2;
		CHECK(be->encode_audio_codes(base_case.pcm_short.data(), base_case.pcm_short.size(),
		                             codes, nf, &err) != 0);
		s->fail_malloc_after = -1;
		CHECK(codes.empty());
		CHECK_EQ(nf, 0u);
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_memcpy_after = 0;
		CHECK(be->extract_speaker_embedding(base_case.pcm_short.data(),
		                                    base_case.pcm_short.size(), emb, &err) != 0);
		s->fail_memcpy_after = -1;
		CHECK(emb.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_memcpy_after = 0;
		CHECK(be->encode_audio_codes(base_case.pcm_short.data(), base_case.pcm_short.size(),
		                             codes, nf, &err) != 0);
		s->fail_memcpy_after = -1;
		CHECK(codes.empty());
		CHECK_EQ(nf, 0u);
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 5;
		CHECK(be->extract_speaker_embedding(base_case.pcm_short.data(),
		                                    base_case.pcm_short.size(), emb, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(emb.empty());
		CHECK_EQ(s->pending_async_ops, 0);

		s->fail_launch_after = 5;
		CHECK(be->encode_audio_codes(base_case.pcm_short.data(), base_case.pcm_short.size(),
		                             codes, nf, &err) != 0);
		s->fail_launch_after = -1;
		CHECK(codes.empty());
		CHECK_EQ(nf, 0u);
		CHECK_EQ(s->pending_async_ops, 0);

		be.reset();
		CHECK_EQ(s->active_allocs, 0);
		CHECK_EQ(s->module_unload_count, s->module_load_count);
		CHECK_EQ(s->free_while_async_pending, 0);
	}
}

void test_mock(const std::string &mock_path)
{
	TempDir hsaco_dir("hsaco");
	const std::filesystem::path hsaco_path = hsaco_dir.path / "dummy.hsaco";
	write_dummy_hsaco(hsaco_path);

	setenv("CINDER_HIP_LIB", mock_path.c_str(), 1);
	setenv("CINDER_HSACO", hsaco_path.c_str(), 1);

	MockCtx mc;
	REQUIRE(open_mock_ctx(mock_path, mc));
	register_all_tts_signatures(mc);

	CloneCaseSpec sp06;
	sp06.name = "0b6_hf_ds";
	sp06.model_size = "0b6";
	sp06.is_base = true;
	sp06.mlx_spk_conv_layout = false;
	sp06.has_downsample = true;
	sp06.hidden = 16u;
	sp06.cp_hidden = 16u;
	sp06.spk_c1 = 12u; /* exercises C_in != C_out residual skip in block 1 */
	auto c06 = make_clone_case(sp06);
	REQUIRE(c06 != nullptr);
	run_mock_base_case(mc, *c06);

	CloneCaseSpec sp17;
	sp17.name = "1b7_mlx_nods";
	sp17.model_size = "1b7";
	sp17.is_base = true;
	sp17.mlx_spk_conv_layout = true;
	sp17.has_downsample = false;
	sp17.hidden = 24u;
	sp17.cp_hidden = 16u;
	sp17.spk_c1 = 8u; /* exercises C_in == C_out residual add in block 1 */
	auto c17 = make_clone_case(sp17);
	REQUIRE(c17 != nullptr);
	run_mock_base_case(mc, *c17);

	CloneCaseSpec sp_cv;
	sp_cv.name = "cv_non_base";
	sp_cv.is_base = false;
	auto c_cv = make_clone_case(sp_cv);
	REQUIRE(c_cv != nullptr);
	run_mock_non_base_and_errors(mc, *c06, *c_cv);
}

void check_vec_parity(const char *label, const std::vector<float> &got,
                      const std::vector<float> &ref, float tol)
{
	REQUIRE(got.size() == ref.size());
	REQUIRE(!got.empty());
	float max_abs = 0.0f;
	for (size_t i = 0u; i < got.size(); ++i) {
		CHECK(std::isfinite(got[i]));
		CHECK(std::isfinite(ref[i]));
		const float d = std::fabs(got[i] - ref[i]);
		if (d > max_abs)
			max_abs = d;
	}
	if (max_abs >= tol) {
		std::fprintf(stderr, "FAIL parity [%s]: max_abs=%.6f >= %.6f\n", label, max_abs,
		             tol);
		g_failures++;
	} else {
		std::printf("[parity] %-36s max_abs=%.6f (< %.6f)\n", label, max_abs, tol);
	}
}

bool run_live_case(CloneCase &c)
{
	std::string err;
	auto cpu = create_cpu_tts_backend();
	auto hip = create_hip_tts_backend();
	if (!cpu || !hip) {
		std::fprintf(stderr, "FAIL live backend factory returned null (cpu=%d hip=%d)\n",
		             cpu ? 1 : 0, hip ? 1 : 0);
		g_failures++;
		return true;
	}

	const int hip_rc = hip->init(*c.store, c.mc.tts, &err);
	if (hip_rc == -ENODEV) {
		std::printf("[SKIP] R9700 not attached (%s)\n", err.c_str());
		return false;
	}
	if (hip_rc != 0) {
		std::fprintf(stderr, "FAIL live hip->init(%s): %s\n", c.spec.name.c_str(),
		             err.c_str());
		g_failures++;
		return true;
	}
	if (cpu->init(*c.store, c.mc.tts, &err) != 0) {
		std::fprintf(stderr, "FAIL live cpu->init(%s): %s\n", c.spec.name.c_str(),
		             err.c_str());
		g_failures++;
		return true;
	}

	CHECK(cpu->supports_voice_cloning());
	CHECK(hip->supports_voice_cloning());

	std::vector<float> emb_cpu, emb_hip;
	CHECK(cpu->extract_speaker_embedding(c.pcm_long.data(), c.pcm_long.size(), emb_cpu, &err) ==
	      0);
	CHECK(hip->extract_speaker_embedding(c.pcm_long.data(), c.pcm_long.size(), emb_hip, &err) ==
	      0);
	check_vec_parity((c.spec.name + " speaker_embedding").c_str(), emb_hip, emb_cpu, 1e-4f);

	std::vector<int32_t> codes_cpu, codes_hip;
	uint32_t nf_cpu = 0u, nf_hip = 0u;
	CHECK(cpu->encode_audio_codes(c.pcm_long.data(), c.pcm_long.size(), codes_cpu, nf_cpu,
	                              &err) == 0);
	CHECK(hip->encode_audio_codes(c.pcm_long.data(), c.pcm_long.size(), codes_hip, nf_hip,
	                              &err) == 0);
	CHECK_EQ(nf_hip, nf_cpu);
	CHECK_EQ(codes_hip.size(), codes_cpu.size());
	for (size_t i = 0u; i < std::min(codes_hip.size(), codes_cpu.size()); ++i)
		CHECK_EQ(codes_hip[i], codes_cpu[i]);
	std::printf("[parity] %-36s frames=%u exact=%zu/%zu\n",
	            (c.spec.name + " encode_audio_codes").c_str(), nf_hip, codes_hip.size(),
	            codes_cpu.size());
	return true;
}

} /* namespace */

int main(int argc, char **argv)
{
	std::string mock_path;
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], "--mock") == 0 && i + 1 < argc) {
			mock_path = argv[++i];
		} else {
			std::fprintf(stderr, "usage: %s [--mock <test_mock_hip.dylib>]\n", argv[0]);
			return 2;
		}
	}

	if (!mock_path.empty()) {
		test_mock(mock_path);
		if (g_failures > 0) {
			std::fprintf(stderr,
			             "FAIL test_engine_tts_cloning_hip --mock (%d failures)\n",
			             g_failures);
			return 1;
		}
		std::printf("[PASS] test_engine_tts_cloning_hip --mock: Base cloning kernels, "
		            "lifecycle, rollback, zero leaks\n");
		return 0;
	}

	const char *live_env = std::getenv("CINDER_TEST_LIVE_HIP");
	if (!live_env || std::strcmp(live_env, "1") != 0) {
		std::printf("[SKIP] live R9700 parity skipped (set CINDER_TEST_LIVE_HIP=1 to "
		            "run)\n");
		return 0;
	}

	CloneCaseSpec sp06;
	sp06.name = "0b6_hf_ds_live";
	sp06.model_size = "0b6";
	sp06.is_base = true;
	sp06.mlx_spk_conv_layout = false;
	sp06.has_downsample = true;
	sp06.spk_c1 = 12u;
	auto c06 = make_clone_case(sp06);
	if (!c06)
		return 1;
	if (!run_live_case(*c06))
		return 0;

	CloneCaseSpec sp17;
	sp17.name = "1b7_mlx_nods_live";
	sp17.model_size = "1b7";
	sp17.is_base = true;
	sp17.mlx_spk_conv_layout = true;
	sp17.has_downsample = false;
	sp17.hidden = 24u;
	sp17.cp_hidden = 16u;
	auto c17 = make_clone_case(sp17);
	if (!c17)
		return 1;
	run_live_case(*c17);

	if (g_failures > 0) {
		std::fprintf(stderr, "FAIL test_engine_tts_cloning_hip (%d failures)\n",
		             g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_tts_cloning_hip: live R9700 HIP-vs-CPU parity passed\n");
	return 0;
}
