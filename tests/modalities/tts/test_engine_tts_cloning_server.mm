/*
 * Cinder: tests/test_engine_tts_cloning_server.mm
 *
 * Offline CPU + ASan/UBSan integration tests for WS-5c.2 Qwen3-TTS Base Voice Cloning PR 3:
 *   - model_fit Base voice-cloning footprint & scratch sizing
 *   - CinderServer POST /v1/audio/speech with JSON base64 `ref_audio` (x-vector & full ICL),
 *     multipart/form-data `ref_audio` upload, and error rejections (invalid base64, short audio)
 *   - CinderServer /v1/audio/voices CRUD (POST multipart/JSON, GET list, synthesize via named
 *     voice without re-uploading ref_audio, DELETE, 404 after delete)
 *   - cinder speak CLI parsing (--ref-audio, --ref-text, --x-vector-only), JSON & multipart
 *     request builders
 */
#include "base/audio_encode_pcm.h"
#include "cli/cinder_speak.h"
#include "base/json.h"
#include "fit/model_fit.h"
#include "formats/model_store.h"
#include "server/server.h"
#include "core/tts_config.h"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::cli;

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
		std::string tmpl = std::string("/tmp/cinder_tts_clone_srv_") + tag + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *d = ::mkdtemp(buf.data());
		if (!d)
			std::abort();
		path = d;
	}
	~TempDir()
	{
		if (!path.empty()) {
			std::error_code ec;
			fs::remove_all(path, ec);
		}
	}
};

void write_text_file(const fs::path &p, const std::string &content)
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

void write_safetensors(const fs::path &p, const std::vector<StEntry> &entries)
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

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.04f)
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

void push_conv(std::vector<StEntry> &list, const std::string &prefix, uint32_t O, uint32_t I,
               uint32_t K, uint32_t &seed, bool with_bias = true)
{
	push_f32(list, prefix + ".weight", {O, I, K},
	         det_vec(static_cast<size_t>(O) * I * K, seed++, 0.04f));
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

std::string b64_encode(const uint8_t *data, size_t n)
{
	static constexpr char kTbl[] =
		"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	std::string out;
	out.reserve(((n + 2u) / 3u) * 4u);
	for (size_t i = 0u; i < n; i += 3u) {
		const uint32_t a = data[i];
		const uint32_t b = (i + 1u < n) ? data[i + 1u] : 0u;
		const uint32_t c = (i + 2u < n) ? data[i + 2u] : 0u;
		const uint32_t v = (a << 16) | (b << 8) | c;
		out.push_back(kTbl[(v >> 18) & 63u]);
		out.push_back(kTbl[(v >> 12) & 63u]);
		out.push_back((i + 1u < n) ? kTbl[(v >> 6) & 63u] : '=');
		out.push_back((i + 2u < n) ? kTbl[v & 63u] : '=');
	}
	return out;
}

std::vector<uint8_t> make_ref_wav_bytes(double sec = 0.6)
{
	const size_t n = static_cast<size_t>(sec * 24000.0);
	std::vector<float> pcm(n);
	for (size_t i = 0u; i < n; ++i)
		pcm[i] = 0.25f *
		         std::sinf(2.0f * 3.14159265f * 330.0f * static_cast<float>(i) / 24000.0f);
	std::vector<uint8_t> wav;
	std::string err;
	(void)audio_encode_wav_or_pcm(pcm.data(), pcm.size(), 24000u, TtsAudioFormat::Wav, wav,
	                              &err);
	return wav;
}

void build_tiny_base_model(const fs::path &dir)
{
	fs::create_directories(dir / "speech_tokenizer");
	const uint32_t H = 16u, TH = 16u, INTER = 32u, NH = 2u, NKV = 2u, HD = 8u;
	const uint32_t VOCAB = 1040u, TVOCAB = 64u, CP_VOCAB = 16u, G = 3u;
	const uint32_t SPK_MEL = 8u, SPK_C = 8u, SPK_C4 = 24u, SPK_SCALE = 4u;
	const uint32_t SPK_SE = 4u, SPK_ATTN = 6u;
	const uint32_t DEC_CB_DIM = 8u, DEC_VQ_DIM = 4u, DEC_CB_SZ = 16u;
	const uint32_t DEC_LAT = 8u, DEC_DIM = 16u, DEC_H = 8u, DEC_INTER = 16u;
	const uint32_t ENC_FILTERS = 4u, ENC_COMP = 2u, ENC_H = 8u, ENC_INTER = 16u;
	const uint32_t ENC_CB_DIM = 4u, ENC_CB_SZ = 16u;

	write_text_file(dir / "config.json", R"({
  "model_type": "qwen3_tts",
  "tts_model_type": "base",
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
    "spk_id": {},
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
})");

	write_text_file(dir / "generation_config.json", R"({"max_new_tokens": 3})");

	write_text_file(dir / "tokenizer.json", R"({
  "version": "1.0",
  "model": {
    "type": "BPE",
    "vocab": {
      "<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "assistant": 3,
      "<tts_bos>": 4, "<tts_eos>": 5, "<tts_pad>": 6, "\n": 7,
      "h": 8, "e": 9, "l": 10, "o": 11, " ": 12, "w": 13, "r": 14, "d": 15
    },
    "merges": []
  },
  "added_tokens": []
})");

	write_text_file(dir / "speech_tokenizer" / "config.json", R"({
  "output_sample_rate": 24000,
  "decode_upsample_rate": 16,
  "input_sample_rate": 24000,
  "encode_downsample_rate": 16,
  "encoder_valid_num_quantizers": 3,
  "decoder_config": {
    "codebook_dim": 8, "codebook_size": 16, "latent_dim": 8, "decoder_dim": 16,
    "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
    "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
    "sliding_window": 16, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
    "upsampling_ratios": [2], "upsample_rates": [4, 2]
  },
  "encoder_config": {
    "sampling_rate": 24000, "num_semantic_quantizers": 1, "codebook_size": 16,
    "codebook_dim": 4, "hidden_size": 8, "intermediate_size": 16,
    "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
    "head_dim": 4, "num_filters": 4, "compress": 2, "kernel_size": 7,
    "last_kernel_size": 3, "residual_kernel_size": 3, "sliding_window": 16,
    "norm_eps": 1e-5, "rope_theta": 10000.0, "upsampling_ratios": [4, 2]
  }
})");

	std::vector<StEntry> main_st;
	uint32_t seed = 100u;
	push_f32(main_st, "talker.model.text_embedding.weight", {TVOCAB, TH},
	         det_vec(TVOCAB * TH, seed++));
	push_lin(main_st, "talker.text_projection.linear_fc1", TH, TH, true, seed);
	push_lin(main_st, "talker.text_projection.linear_fc2", H, TH, true, seed);
	push_f32(main_st, "talker.model.codec_embedding.weight", {VOCAB, H},
	         det_vec(VOCAB * H, seed++));
	{
		const std::string p = "talker.model.layers.0.";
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
		         {CP_VOCAB, H}, det_vec(CP_VOCAB * H, seed++));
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
	push_conv(main_st, "speaker_encoder.blocks.0.conv", SPK_C, SPK_MEL, 5u, seed);
	for (uint32_t b = 1u; b <= 3u; ++b) {
		const std::string p = "speaker_encoder.blocks." + std::to_string(b) + ".";
		push_conv(main_st, p + "tdnn1.conv", SPK_C, SPK_C, 1u, seed);
		const uint32_t cc = SPK_C / SPK_SCALE;
		for (uint32_t s = 0u; s < SPK_SCALE - 1u; ++s)
			push_conv(main_st,
			          p + "res2net_block.blocks." + std::to_string(s) + ".conv", cc, cc,
			          3u, seed);
		push_conv(main_st, p + "tdnn2.conv", SPK_C, SPK_C, 1u, seed);
		push_conv(main_st, p + "se_block.conv1", SPK_SE, SPK_C, 1u, seed);
		push_conv(main_st, p + "se_block.conv2", SPK_C, SPK_SE, 1u, seed);
	}
	push_conv(main_st, "speaker_encoder.mfa.conv", SPK_C4, SPK_C4, 1u, seed);
	push_conv(main_st, "speaker_encoder.asp.tdnn.conv", SPK_ATTN, 3u * SPK_C4, 1u, seed);
	push_conv(main_st, "speaker_encoder.asp.conv", SPK_C4, SPK_ATTN, 1u, seed);
	push_conv(main_st, "speaker_encoder.fc", H, 2u * SPK_C4, 1u, seed);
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
	push_conv(st, "decoder.pre_conv.conv", DEC_LAT, DEC_CB_DIM, 3u, dseed);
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
	push_conv(st, "decoder.decoder.0.conv", DEC_DIM, DEC_LAT, 7u, dseed);
	const std::array<uint32_t, 2> rates = {4u, 2u};
	for (size_t b = 0u; b < 2u; ++b) {
		const uint32_t ci = DEC_DIM >> b, co = ci >> 1, r = rates[b];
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
			push_conv(st, rp + "conv1.conv", co, co, 7u, dseed);
			push_f32(st, rp + "act2.alpha", {co}, std::vector<float>(co, 0.0f));
			push_f32(st, rp + "act2.beta", {co}, std::vector<float>(co, 0.0f));
			push_conv(st, rp + "conv2.conv", co, co, 1u, dseed);
		}
	}
	const uint32_t out_c = DEC_DIM >> 2;
	push_f32(st, "decoder.decoder.3.alpha", {out_c}, std::vector<float>(out_c, 0.0f));
	push_f32(st, "decoder.decoder.3.beta", {out_c}, std::vector<float>(out_c, 0.0f));
	push_conv(st, "decoder.decoder.4.conv", 1u, out_c, 7u, dseed);

	uint32_t eseed = 5000u;
	push_conv(st, "encoder.encoder.layers.0.conv", ENC_FILTERS, 1u, 7u, eseed);
	const std::array<uint32_t, 2> enc_ratios = {2u, 4u};
	uint32_t cur_c = ENC_FILTERS;
	for (size_t s = 0u; s < enc_ratios.size(); ++s) {
		const uint32_t r = enc_ratios[s], mid_c = cur_c / ENC_COMP, next_c = cur_c * 2u;
		const std::string rp =
			"encoder.encoder.layers." + std::to_string(1u + 3u * s) + ".";
		push_conv(st, rp + "block.1.conv", mid_c, cur_c, 3u, eseed);
		push_conv(st, rp + "block.3.conv", cur_c, mid_c, 1u, eseed);
		push_conv(st, "encoder.encoder.layers." + std::to_string(3u + 3u * s) + ".conv",
		          next_c, cur_c, 2u * r, eseed);
		cur_c = next_c;
	}
	push_conv(st, "encoder.encoder.layers.8.conv", ENC_H, cur_c, 3u, eseed);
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
	push_conv(st, "encoder.downsample.conv", ENC_H, ENC_H, 4u, eseed, false);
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

struct HttpResp {
	int status = 0;
	std::string body;
};

HttpResp http_request(uint16_t port, const std::string &method, const std::string &path,
                      const std::string &content_type, const std::string &body)
{
	HttpResp out;
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return out;
	struct sockaddr_in sin;
	std::memset(&sin, 0, sizeof(sin));
	sin.sin_family = AF_INET;
	sin.sin_port = htons(port);
	sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<const struct sockaddr *>(&sin), sizeof(sin)) != 0) {
		::close(fd);
		return out;
	}
	std::ostringstream req;
	req << method << " " << path << " HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << port << "\r\n";
	if (!content_type.empty())
		req << "Content-Type: " << content_type << "\r\n";
	req << "Content-Length: " << body.size() << "\r\n"
	    << "Connection: close\r\n\r\n"
	    << body;
	const std::string wire = req.str();
	size_t sent = 0u;
	while (sent < wire.size()) {
		const ssize_t w = ::send(fd, wire.data() + sent, wire.size() - sent, 0);
		if (w <= 0)
			break;
		sent += static_cast<size_t>(w);
	}
	std::string raw;
	char buf[8192];
	for (;;) {
		const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
		if (r <= 0)
			break;
		raw.append(buf, static_cast<size_t>(r));
	}
	::close(fd);
	const size_t sep = raw.find("\r\n\r\n");
	if (sep == std::string::npos)
		return out;
	const size_t sp1 = raw.find(' ');
	if (sp1 != std::string::npos)
		out.status = std::atoi(raw.c_str() + sp1 + 1u);
	out.body = raw.substr(sep + 4u);
	return out;
}

void test_speak_cli_cloning_args_and_multipart()
{
	SpeakCliOptions opts;
	std::string err;
	CHECK(parse_speak_cli_args({"hello world", "--server", "http://127.0.0.1:18080",
	                            "--ref-audio", "/tmp/ref.wav", "--ref-text", "hello",
	                            "--x-vector-only", "--output", "/tmp/out.wav"},
	                           opts, err) == 0);
	CHECK(opts.ref_audio_path == "/tmp/ref.wav");
	CHECK(opts.ref_text == "hello");
	CHECK(opts.x_vector_only);
	CHECK(!opts.voice_explicit);

	std::string ct, body;
	const std::string fake_wav = "RIFF\x24\x00\x00\x00WAVEfmt ";
	CHECK(build_speech_multipart_request(opts, "hello world", "ref\"bad.wav", fake_wav, ct,
	                                     body, &err) == 0);
	CHECK(ct.find("multipart/form-data; boundary=") == 0u);
	CHECK(body.find("name=\"input\"\r\n\r\nhello world") != std::string::npos);
	CHECK(body.find("name=\"ref_text\"\r\n\r\nhello") != std::string::npos);
	CHECK(body.find("name=\"x_vector_only\"\r\n\r\ntrue") != std::string::npos);
	CHECK(body.find("filename=\"refbad.wav\"") != std::string::npos);
}

void test_server_base_cloning_and_voices_crud()
{
	TempDir dir("base");
	build_tiny_base_model(dir.path);

	/* Verify model_fit includes Base cloning scratch cleanly */
	{
		std::unique_ptr<ModelStore> st;
		std::string err;
		REQUIRE(open_model_store(dir.path.string(), st, &err) == 0);
		ModelConfig cfg{};
		REQUIRE(st->parse_model_config(cfg, &err) == 0);
		ModelFootprint fp{};
		REQUIRE(inspect_model_footprint_store(*st, cfg, KvCacheType::F16, KvCacheType::F16,
		                                      fp) == 0);
		CHECK(fp.total_weight_bytes > 0u);
	}

	ServerOptions sopts;
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.engine.model_path = dir.path.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.auto_mode = false;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	REQUIRE(port != 0u);

	const auto wav_bytes = make_ref_wav_bytes(0.6);
	const std::string wav_b64 = b64_encode(wav_bytes.data(), wav_bytes.size());

	/* 1. GET /v1/audio/voices initially empty on Base */
	{
		const auto r = http_request(port, "GET", "/v1/audio/voices", "", "");
		CHECK(r.status == 200);
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0);
		CHECK(j["mode"].as_string() == "base");
		CHECK(j["voice_cloning"].as_bool());
		CHECK(j["data"].as_array().empty());
	}

	/* 2. POST /v1/audio/speech with JSON data URI ref_audio (x-vector-only) */
	{
		JsonValue req = JsonValue::make_object();
		req["input"] = "hello";
		req["ref_audio"] = "data:audio/wav;base64," + wav_b64;
		req["x_vector_only"] = true;
		req["response_format"] = "wav";
		req["seed"] = 7;
		const auto r = http_request(port, "POST", "/v1/audio/speech", "application/json",
		                            json_stringify(req));
		CHECK(r.status == 200);
		CHECK(r.body.size() > 44u);
		CHECK(r.body.compare(0u, 4u, "RIFF") == 0);
	}

	/* 3. POST /v1/audio/speech with multipart/form-data ref_audio + ref_text (full ICL) */
	{
		SpeakCliOptions copts;
		copts.ref_text = "world";
		copts.format = "wav";
		copts.seed = 9u;
		copts.has_seed = true;
		std::string ct, body;
		std::string ref_str(reinterpret_cast<const char *>(wav_bytes.data()),
		                    wav_bytes.size());
		REQUIRE(build_speech_multipart_request(copts, "hello", "ref.wav", ref_str, ct, body,
		                                       &err) == 0);
		const auto r = http_request(port, "POST", "/v1/audio/speech", ct, body);
		CHECK(r.status == 200);
		CHECK(r.body.size() > 44u);
		CHECK(r.body.compare(0u, 4u, "RIFF") == 0);
	}

	/* 4. POST /v1/audio/voices register named profile -> GET -> synthesize by name -> DELETE */
	{
		JsonValue reg = JsonValue::make_object();
		reg["name"] = "narrator_1";
		reg["ref_audio"] = wav_b64;
		reg["ref_text"] = "world";
		const auto cr = http_request(port, "POST", "/v1/audio/voices", "application/json",
		                             json_stringify(reg));
		CHECK(cr.status == 201);

		const auto ls = http_request(port, "GET", "/v1/audio/voices", "", "");
		CHECK(ls.status == 200);
		JsonValue lj;
		CHECK(json_parse(ls.body, lj) == 0);
		CHECK(lj["data"].as_array().size() == 1u);

		JsonValue syn = JsonValue::make_object();
		syn["input"] = "hello";
		syn["voice"] = "narrator_1";
		syn["response_format"] = "pcm";
		syn["seed"] = 9;
		const auto sr = http_request(port, "POST", "/v1/audio/speech", "application/json",
		                             json_stringify(syn));
		CHECK(sr.status == 200);
		CHECK(!sr.body.empty());

		const auto dr = http_request(port, "DELETE", "/v1/audio/voices/narrator_1", "", "");
		CHECK(dr.status == 200);

		const auto dr2 =
			http_request(port, "DELETE", "/v1/audio/voices/narrator_1", "", "");
		CHECK(dr2.status == 404);
	}

	/* 5. Invalid base64 returns 400 */
	{
		JsonValue bad = JsonValue::make_object();
		bad["input"] = "hello";
		bad["ref_audio"] = "!!!not-base64!!!";
		const auto br = http_request(port, "POST", "/v1/audio/speech", "application/json",
		                             json_stringify(bad));
		CHECK(br.status == 400);
	}

	/* 6. Size/duration caps map to 413 on every ref_audio path (speech + voices; JSON/multipart) */
	{
		/* >16 MiB decoded base64 */
		const std::string huge_b64(((kDefaultMaxRefAudioBytes + 1024u) / 3u + 1u) * 4u,
		                           'A');
		JsonValue sp = JsonValue::make_object();
		sp["input"] = "hello";
		sp["ref_audio"] = huge_b64;
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   json_stringify(sp))
		              .status == 413);
		JsonValue vr = JsonValue::make_object();
		vr["name"] = "too_big";
		vr["ref_audio"] = "data:audio/wav;base64," + huge_b64;
		CHECK(http_request(port, "POST", "/v1/audio/voices", "application/json",
		                   json_stringify(vr))
		              .status == 413);

		/* >30 s reference clip */
		const auto long_wav =
			make_ref_wav_bytes(static_cast<double>(kDefaultMaxRefAudioSec) + 2.0);
		const std::string long_b64 = b64_encode(long_wav.data(), long_wav.size());
		sp["ref_audio"] = long_b64;
		CHECK(http_request(port, "POST", "/v1/audio/speech", "application/json",
		                   json_stringify(sp))
		              .status == 413);
		vr["ref_audio"] = long_b64;
		CHECK(http_request(port, "POST", "/v1/audio/voices", "application/json",
		                   json_stringify(vr))
		              .status == 413);
	}

	/* 7. Registry full (256 named voices) returns 429, and succeeds again after a delete */
	{
		JsonValue reg = JsonValue::make_object();
		reg["ref_audio"] = wav_b64;
		reg["x_vector_only"] = true;
		for (int i = 0; i < 256; ++i) {
			reg["name"] = "v" + std::to_string(i);
			const auto r = http_request(port, "POST", "/v1/audio/voices",
			                            "application/json", json_stringify(reg));
			REQUIRE(r.status == 201);
		}
		reg["name"] = "overflow";
		CHECK(http_request(port, "POST", "/v1/audio/voices", "application/json",
		                   json_stringify(reg))
		              .status == 429);
		CHECK(http_request(port, "DELETE", "/v1/audio/voices/v0", "", "").status == 200);
		CHECK(http_request(port, "POST", "/v1/audio/voices", "application/json",
		                   json_stringify(reg))
		              .status == 201);
	}

	srv.stop();
}

} /* namespace */

int main()
{
	test_speak_cli_cloning_args_and_multipart();
	test_server_base_cloning_and_voices_crud();
	if (g_fails == 0) {
		std::printf("PASS: test_engine_tts_cloning_server\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL: test_engine_tts_cloning_server (%d failures)\n", g_fails);
	return 1;
}
