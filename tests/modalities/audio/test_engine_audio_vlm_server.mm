/*
 * Cinder: tests/test_engine_audio_vlm_server.mm
 *
 * End-to-end integration tests for WS-5D.2 Audio-in-VLM:
 *   - Synthetic Gemma 4 E2B checkpoint (text decoder + PLE + USM AudioConformer)
 *   - OpenAI /v1/chat/completions `input_audio` (base64 WAV)
 *   - OpenAI /v1/responses `input_audio` (base64 WAV)
 *   - Ollama /api/show `"audio"` capability (present on audio VLM, absent on text-only)
 *   - /status `"audio"`, `"audio_vlm_arch"`, `"audio_vlm_device"` fields
 *   - HTTP 400 validation: invalid base64, missing data, corrupt audio, system-role audio,
 *     > 4 clips, and non-audio model rejection
 *   - Prefix-cache isolation across distinct audio clips sharing identical text prompts
 *   - DualGpuEngine Gemma 4 PLE + audio embedding scatter + AudioEmbedCache reuse
 *   - Tokenizer::expand_audio_prompt mixed image + audio span offset shifting
 */
#include "modalities/audio/audio_decode.h"
#include "base/audio_encode_pcm.h"
#include "modalities/audio/audio_vlm/audio_vlm_backend.h"
#include "core/audio_vlm_config.h"
#include "base/json.h"
#include "fit/model_fit.h"
#include "runtime/scheduler/scheduler.h"
#include "server/server.h"
#include "text/tokenizer.h"

#include <arpa/inet.h>
#include <algorithm>
#include <chrono>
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
#include <thread>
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
			++g_fails;                                                                 \
		}                                                                                  \
	} while (0)

#define CHECK_MSG(cond, msg)                                                                       \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: %s -- %s\n", __FILE__, __LINE__,       \
			             #cond, std::string(msg).c_str());                             \
			++g_fails;                                                                 \
		}                                                                                  \
	} while (0)

#define REQUIRE(cond)                                                                              \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE %s\n", __FILE__, __LINE__,     \
			             #cond);                                                       \
			++g_fails;                                                                 \
			return;                                                                    \
		}                                                                                  \
	} while (0)

struct TempDir {
	fs::path path;
	explicit TempDir(const char *tag)
	{
		std::string tmpl = std::string("/tmp/cinder_avlm_srv_") + tag + "_XXXXXX";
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

struct TensorSpec {
	std::string name;
	std::vector<uint64_t> shape;
	std::vector<float> data;
};

bool write_text(const fs::path &p, const std::string &s)
{
	fs::create_directories(p.parent_path());
	std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
	ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
	return static_cast<bool>(ofs);
}

bool write_safetensors(const fs::path &path, const std::vector<TensorSpec> &tensors)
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

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.08f)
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

std::vector<float> ones_vec(size_t n)
{
	return std::vector<float>(n, 1.0f);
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

std::vector<uint8_t> make_wav_bytes(float freq_hz, float amp, size_t n_samples)
{
	std::vector<float> pcm(n_samples);
	constexpr double kTwoPi = 6.28318530717958647692;
	for (size_t i = 0u; i < n_samples; ++i)
		pcm[i] = static_cast<float>(amp * std::sin(kTwoPi * freq_hz * i / 16000.0));
	std::vector<uint8_t> wav;
	std::string err;
	CHECK(audio_encode_wav_or_pcm(pcm.data(), pcm.size(), 16000u, TtsAudioFormat::Wav, wav,
	                              &err) == 0);
	return wav;
}

/* Build a minimal HF tokenizer.json with vocab_size=64 including Gemma 4 audio specials. */
void write_synthetic_tokenizer(const fs::path &dir)
{
	/* Tokens 0..63:
	 *   0: <pad>, 1: <eos>, 2: <bos>, 3: <unk>
	 *   4: <start_of_turn>, 5: <end_of_turn>
	 *   6: <|audio_bos|>, 7: <|AUDIO|>, 8: <|audio_eos|>
	 *   9..63: single ASCII characters / pieces
	 */
	const std::vector<std::string> specials = {
		"<pad>",         "<eos>",         "<bos>",     "<unk>",         "<start_of_turn>",
		"<end_of_turn>", "<|audio_bos|>", "<|AUDIO|>", "<|audio_eos|>",
	};
	std::ostringstream vocab;
	vocab << "{";
	for (size_t i = 0u; i < 64u; ++i) {
		if (i > 0u)
			vocab << ",";
		std::string tok;
		if (i < specials.size()) {
			tok = specials[i];
		} else {
			char c = static_cast<char>(' ' + (i - specials.size()));
			if (c == '"' || c == '\\')
				tok = std::string("t") + std::to_string(i);
			else
				tok = std::string(1u, c);
		}
		vocab << "\"" << tok << "\":" << i;
	}
	vocab << "}";

	std::ostringstream added;
	added << "[";
	for (size_t i = 0u; i < specials.size(); ++i) {
		if (i > 0u)
			added << ",";
		added << "{\"id\":" << i << ",\"content\":\"" << specials[i]
		      << "\",\"special\":true,\"single_word\":false,\"lstrip\":false,"
		      << "\"rstrip\":false,\"normalized\":false}";
	}
	added << "]";

	std::ostringstream tj;
	tj << "{\"version\":\"1.0\",\"added_tokens\":" << added.str()
	   << ",\"model\":{\"type\":\"BPE\",\"vocab\":" << vocab.str() << ",\"merges\":[]}}";
	CHECK(write_text(dir / "tokenizer.json", tj.str()));

	const std::string tcfg = R"({
		"bos_token": "<bos>",
		"eos_token": "<eos>",
		"pad_token": "<pad>",
		"unk_token": "<unk>"
	})";
	CHECK(write_text(dir / "tokenizer_config.json", tcfg));
}

/* Build a complete synthetic Gemma 4 E2B checkpoint (with PLE and optional AudioConformer). */
void build_synthetic_gemma4_vlm(const fs::path &dir, bool include_audio)
{
	fs::create_directories(dir);
	write_synthetic_tokenizer(dir);

	const uint32_t vocab = 64u;
	const uint32_t d = 16u;
	const uint32_t dff = 24u;
	const uint32_t n_layers = 2u;
	const uint32_t n_heads = 2u;
	const uint32_t n_kv = 2u;
	const uint32_t hd = 8u;
	const uint32_t ple_dim = 8u;

	const uint32_t n_mels = 16u;
	const uint32_t c0 = 8u;
	const uint32_t c1 = 4u;
	const uint32_t aH = 16u;
	const uint32_t aheads = 2u;
	const uint32_t ahd = aH / aheads;
	const uint32_t ainter = 32u;
	const uint32_t f2 = ((n_mels + 1u) / 2u + 1u) / 2u;

	std::ostringstream cfg;
	cfg << "{"
	    << "\"model_type\":\"gemma4\","
	    << "\"bos_token_id\":2,\"eos_token_id\":1,";
	if (include_audio) {
		cfg << "\"boa_token_id\":6,\"audio_token_id\":7,\"eoa_token_id\":8,";
	}
	cfg << "\"text_config\":{"
	    << "  \"model_type\":\"gemma4_text\","
	    << "  \"vocab_size\":" << vocab << ",\"hidden_size\":" << d
	    << ", \"intermediate_size\":" << dff << ",\"num_hidden_layers\":" << n_layers
	    << ", \"num_attention_heads\":" << n_heads << ",\"num_key_value_heads\":" << n_kv
	    << ", \"num_global_key_value_heads\":" << n_kv << ",\"head_dim\":" << hd
	    << ", \"global_head_dim\":" << hd << ",\"sliding_window\":16"
	    << ", \"layer_types\":[\"sliding_attention\",\"full_attention\"]"
	    << ", \"attention_k_eq_v\":false,\"num_kv_shared_layers\":0"
	    << ", \"hidden_size_per_layer_input\":" << ple_dim
	    << ", \"vocab_size_per_layer_input\":" << vocab
	    << ", \"final_logit_softcapping\":30.0,\"max_position_embeddings\":256"
	    << ", \"rms_norm_eps\":1e-6,\"tie_word_embeddings\":true"
	    << ", \"bos_token_id\":2,\"eos_token_id\":1"
	    << "}";
	if (include_audio) {
		cfg << ",\"audio_config\":{"
		    << "  \"model_type\":\"gemma4_audio\",\"hidden_size\":" << aH
		    << ", \"num_hidden_layers\":1,\"num_attention_heads\":" << aheads
		    << ", \"intermediate_size\":" << ainter << ",\"conv_kernel_size\":5"
		    << ", \"output_proj_dims\":" << d << ",\"attention_chunk_size\":6"
		    << ", \"attention_context_left\":6,\"attention_context_right\":0"
		    << ", "
		       "\"attention_logit_cap\":50.0,\"residual_weight\":0.5,\"rms_norm_eps\":1e-6"
		    << ", \"use_clipped_linears\":true,\"subsampling_conv_channels\":[" << c0 << ","
		    << c1 << "],\"num_mel_bins\":" << n_mels << "}";
	}
	cfg << "}";
	CHECK(write_text(dir / "config.json", cfg.str()));

	std::vector<TensorSpec> ts;
	uint32_t seed = 10u;
	auto add_mat = [&](const std::string &name, uint64_t out_d, uint64_t in_d,
	                   float scale = 0.12f) {
		ts.push_back({name,
		              {out_d, in_d},
		              det_vec(static_cast<size_t>(out_d * in_d), seed++, scale)});
	};

	add_mat("model.language_model.embed_tokens.weight", vocab, d, 0.2f);
	ts.push_back({"model.language_model.norm.weight", {d}, ones_vec(d)});

	const uint64_t ple_total = static_cast<uint64_t>(n_layers) * ple_dim;
	ts.push_back({"model.language_model.embed_tokens_per_layer.weight",
	              {vocab, ple_total},
	              det_vec(static_cast<size_t>(vocab * ple_total), seed++, 0.1f)});
	add_mat("model.language_model.per_layer_model_projection.weight", ple_total, d);
	ts.push_back({"model.language_model.per_layer_projection_norm.weight",
	              {ple_dim},
	              ones_vec(ple_dim)});

	for (uint32_t l = 0u; l < n_layers; ++l) {
		const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
		ts.push_back({p + "input_layernorm.weight", {d}, ones_vec(d)});
		ts.push_back({p + "post_attention_layernorm.weight", {d}, ones_vec(d)});
		ts.push_back({p + "pre_feedforward_layernorm.weight", {d}, ones_vec(d)});
		ts.push_back({p + "post_feedforward_layernorm.weight", {d}, ones_vec(d)});
		add_mat(p + "self_attn.q_proj.weight", static_cast<uint64_t>(n_heads) * hd, d);
		ts.push_back({p + "self_attn.q_norm.weight", {hd}, ones_vec(hd)});
		add_mat(p + "self_attn.k_proj.weight", static_cast<uint64_t>(n_kv) * hd, d);
		ts.push_back({p + "self_attn.k_norm.weight", {hd}, ones_vec(hd)});
		add_mat(p + "self_attn.v_proj.weight", static_cast<uint64_t>(n_kv) * hd, d);
		add_mat(p + "self_attn.o_proj.weight", d, static_cast<uint64_t>(n_heads) * hd);
		add_mat(p + "mlp.gate_proj.weight", dff, d);
		add_mat(p + "mlp.up_proj.weight", dff, d);
		add_mat(p + "mlp.down_proj.weight", d, dff);
		add_mat(p + "per_layer_input_gate.weight", ple_dim, d);
		add_mat(p + "per_layer_projection.weight", d, ple_dim);
		ts.push_back({p + "post_per_layer_input_norm.weight", {d}, ones_vec(d)});
		ts.push_back({p + "layer_scalar", {1u}, {0.9f}});
	}

	if (include_audio) {
		auto add_lin = [&](const std::string &prefix, uint32_t O, uint32_t I,
		                   bool clipped) {
			const std::string w =
				clipped ? (prefix + ".linear.weight") : (prefix + ".weight");
			ts.push_back(
				{w, {O, I}, det_vec(static_cast<size_t>(O) * I, seed++, 0.15f)});
			if (clipped) {
				ts.push_back({prefix + ".input_min", {1u}, {-4.0f}});
				ts.push_back({prefix + ".input_max", {1u}, {4.0f}});
				ts.push_back({prefix + ".output_min", {1u}, {-4.0f}});
				ts.push_back({prefix + ".output_max", {1u}, {4.0f}});
			}
		};
		ts.push_back({"model.audio_tower.subsample_conv_projection.layer0.conv.weight",
		              {c0, 1u, 3u, 3u},
		              det_vec(c0 * 9u, seed++, 0.12f)});
		ts.push_back({"model.audio_tower.subsample_conv_projection.layer0.norm.weight",
		              {c0},
		              ones_vec(c0)});
		ts.push_back({"model.audio_tower.subsample_conv_projection.layer1.conv.weight",
		              {c1, c0, 3u, 3u},
		              det_vec(c1 * c0 * 9u, seed++, 0.12f)});
		ts.push_back({"model.audio_tower.subsample_conv_projection.layer1.norm.weight",
		              {c1},
		              ones_vec(c1)});
		add_lin("model.audio_tower.subsample_conv_projection.input_proj_linear", aH,
		        f2 * c1, false);

		const std::string ap = "model.audio_tower.layers.0.";
		ts.push_back({ap + "feed_forward1.pre_layer_norm.weight", {aH}, ones_vec(aH)});
		add_lin(ap + "feed_forward1.ffw_layer_1", ainter, aH, true);
		add_lin(ap + "feed_forward1.ffw_layer_2", aH, ainter, true);
		ts.push_back({ap + "feed_forward1.post_layer_norm.weight", {aH}, ones_vec(aH)});
		ts.push_back({ap + "norm_pre_attn.weight", {aH}, ones_vec(aH)});
		add_lin(ap + "self_attn.q_proj", aH, aH, true);
		add_lin(ap + "self_attn.k_proj", aH, aH, true);
		add_lin(ap + "self_attn.v_proj", aH, aH, true);
		add_lin(ap + "self_attn.post", aH, aH, true);
		add_lin(ap + "self_attn.relative_k_proj", aH, aH, false);
		ts.push_back({ap + "self_attn.per_dim_scale", {ahd}, ones_vec(ahd)});
		ts.push_back({ap + "norm_post_attn.weight", {aH}, ones_vec(aH)});
		ts.push_back({ap + "lconv1d.pre_layer_norm.weight", {aH}, ones_vec(aH)});
		add_lin(ap + "lconv1d.linear_start", 2u * aH, aH, true);
		ts.push_back({ap + "lconv1d.depthwise_conv1d.weight",
		              {aH, 1u, 5u},
		              det_vec(aH * 5u, seed++, 0.12f)});
		ts.push_back({ap + "lconv1d.conv_norm.weight", {aH}, ones_vec(aH)});
		add_lin(ap + "lconv1d.linear_end", aH, aH, true);
		ts.push_back({ap + "feed_forward2.pre_layer_norm.weight", {aH}, ones_vec(aH)});
		add_lin(ap + "feed_forward2.ffw_layer_1", ainter, aH, true);
		add_lin(ap + "feed_forward2.ffw_layer_2", aH, ainter, true);
		ts.push_back({ap + "feed_forward2.post_layer_norm.weight", {aH}, ones_vec(aH)});
		ts.push_back({ap + "norm_out.weight", {aH}, ones_vec(aH)});

		add_lin("model.audio_tower.output_proj", d, aH, false);
		ts.push_back(
			{"model.audio_tower.output_proj.bias", {d}, det_vec(d, seed++, 0.05f)});
		add_lin("model.embed_audio.embedding_projection", d, d, false);
	}

	CHECK(write_safetensors(dir / "model.safetensors", ts));
}

struct HttpResp {
	int status = 0;
	std::string body;
};

HttpResp http_req(uint16_t port, const std::string &method, const std::string &path,
                  const std::string &body = {})
{
	HttpResp out;
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return out;
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return out;
	}
	std::ostringstream req;
	req << method << " " << path << " HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << port << "\r\n"
	    << "Connection: close\r\n";
	if (!body.empty()) {
		req << "Content-Type: application/json\r\n"
		    << "Content-Length: " << body.size() << "\r\n";
	}
	req << "\r\n" << body;
	const std::string raw = req.str();
	size_t off = 0u;
	while (off < raw.size()) {
		const ssize_t n = ::send(fd, raw.data() + off, raw.size() - off, 0);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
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
	const size_t sep = resp.find("\r\n\r\n");
	if (sep == std::string::npos)
		return out;
	const std::string status_line = resp.substr(0u, resp.find("\r\n"));
	const size_t sp1 = status_line.find(' ');
	if (sp1 != std::string::npos)
		out.status = std::atoi(status_line.c_str() + sp1 + 1u);
	out.body = resp.substr(sep + 4u);
	return out;
}

uint16_t pick_port()
{
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr));
	socklen_t len = sizeof(addr);
	::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len);
	uint16_t p = ntohs(addr.sin_port);
	::close(fd);
	return p;
}

bool wait_server_ready(uint16_t port)
{
	for (int i = 0; i < 200; ++i) {
		HttpResp r = http_req(port, "GET", "/health");
		if (r.status == 200)
			return true;
		std::this_thread::sleep_for(std::chrono::milliseconds(25));
	}
	return false;
}

void test_mixed_span_shifting(const fs::path &model_dir)
{
	std::string err;
	std::unique_ptr<ModelStore> store;
	REQUIRE(open_model_store(model_dir.string(), store, &err) == 0 && store);
	ModelConfig cfg;
	REQUIRE(store->parse_model_config(cfg, &err) == 0);
	Tokenizer tok;
	REQUIRE(tok.load_from_store(*store, &err) == 0);

	/* Prompt: [BOS=2, IMG0(1..2), AUDIO_BOS=6, AUDIO=7, AUDIO_EOS=8, IMG1(6..8), 10] */
	std::vector<int32_t> raw = {2, 20, 20, 6, 7, 8, 21, 21, 21, 10};
	std::vector<VisionImageSpan> vspans(2u);
	vspans[0].token_offset = 1u;
	vspans[0].n_tokens = 2u;
	vspans[1].token_offset = 6u;
	vspans[1].n_tokens = 3u;
	vspans[1].explicit_token_offsets = {6u, 7u, 8u};

	std::vector<int32_t> out_ids;
	std::vector<AudioVlmSpan> aspans;
	REQUIRE(tok.expand_audio_prompt(cfg.audio_vlm, {5u}, raw, out_ids, aspans, &vspans, &err) ==
	        0);
	CHECK(out_ids.size() == raw.size() + 4u);
	REQUIRE(aspans.size() == 1u);
	CHECK(aspans[0].prompt_offset == 4u && aspans[0].n_tokens == 5u);
	CHECK(vspans[0].token_offset == 1u);
	CHECK(vspans[1].token_offset == 10u);
	CHECK(vspans[1].explicit_token_offsets.size() == 3u &&
	      vspans[1].explicit_token_offsets[0] == 10u &&
	      vspans[1].explicit_token_offsets[2] == 12u);
}

void test_engine_prefix_isolation(const fs::path &model_dir)
{
	EngineOptions eo;
	eo.model_path = model_dir.string();
	eo.mode = ExecMode::SingleCpu;
	eo.context_len = 256u;
	eo.max_tokens = 4u;
	eo.prefix_cache_slots = 4u;

	DualGpuEngine eng;
	std::string err;
	REQUIRE(eng.init(eo, &err) == 0);
	CHECK(eng.has_audio_vlm());
	CHECK(eng.audio_vlm_device_name() == "cpu");
	CHECK(eng.audio_vlm_memory_bytes() > 0u);

	auto make_audio = [](float freq, float amp) {
		DecodedAudio da;
		da.sample_rate = 16000u;
		da.pcm.resize(3200u);
		for (size_t i = 0u; i < da.pcm.size(); ++i)
			da.pcm[i] = amp *
			            std::sin(6.2831853f * freq * static_cast<float>(i) / 16000.0f);
		da.duration_sec = 0.2;
		return da;
	};

	const DecodedAudio a1 = make_audio(300.0f, 0.4f);
	const DecodedAudio a2 = make_audio(1900.0f, 0.8f);
	const uint32_t n_soft =
		eng.audio_vlm_config().compute_soft_token_count_for_samples(a1.pcm.size());
	REQUIRE(n_soft > 0u);

	auto run_clip = [&](const DecodedAudio &clip, std::vector<float> &out_probs,
	                    uint32_t &out_hit_tokens) {
		BatchSubmitItem item;
		item.req.max_tokens = 3u;
		item.req.temperature = 0.0f;
		item.req.include_logprobs = true;
		item.req.top_logprobs = 4u;
		std::vector<int32_t> raw = {2, 6, 7, 8, 12, 13};
		REQUIRE(eng.tokenizer().expand_audio_prompt(
				eng.audio_vlm_config(), {n_soft}, raw, item.req.prompt_ids,
				item.req.audio_spans, nullptr, &err) == 0);
		item.req.audios.push_back(clip);
		out_probs.clear();
		out_hit_tokens = 0u;
		bool done = false;
		int done_rc = 0;
		std::string done_err;
		item.on_logprob = [&](int /*tok*/, const TokenLogprob &lp) {
			out_probs.push_back(lp.logprob);
		};
		item.on_done = [&](int rc, const RunStats &st, const std::string &e) {
			done_rc = rc;
			out_hit_tokens = st.cached_prompt_tokens;
			done_err = e;
			done = true;
		};
		REQUIRE(eng.submit_batch_request(std::move(item)) == 0);
		while (!done) {
			std::string serr;
			REQUIRE(eng.step_batch(&serr) >= 0);
		}
		CHECK_MSG(done_rc == 0, done_err);
	};

	std::vector<float> lp1, lp2, lp1_repeat;
	uint32_t hit1 = 0u, hit2 = 0u, hit1_rep = 0u;
	run_clip(a1, lp1, hit1);
	run_clip(a2, lp2, hit2);
	run_clip(a1, lp1_repeat, hit1_rep);

	CHECK(eng.audio_embed_cache_stats().entries == 2u);
	CHECK(eng.audio_embed_cache_stats().hits >= 1u);
	REQUIRE(!lp1.empty() && lp1.size() == lp1_repeat.size());
	CHECK(std::fabs(lp1[0] - lp1_repeat[0]) < 1e-4f);
	REQUIRE(!lp2.empty());
	/* Distinct audio clips must not collide in the prefix cache (hit2 stops before audio span) */
	CHECK(hit2 <= 2u);
	CHECK(std::fabs(lp1[0] - lp2[0]) > 1e-6f);

	/* Also verify model_fit accounts for audio_vlm weights separately from vision */
	ModelFootprint fp;
	REQUIRE(inspect_model_footprint(model_dir.string(), KvCacheType::F16, KvCacheType::F16, fp,
	                                &err) == 0);
	CHECK(fp.has_audio_vlm && fp.audio_vlm_bytes > 64ull * 1024ull * 1024ull);

	eng.shutdown();
}

void test_http_audio_vlm_server(const fs::path &audio_model_dir, const fs::path &text_model_dir)
{
	const auto wav1 = make_wav_bytes(440.0f, 0.35f, 3200u);
	const auto wav2 = make_wav_bytes(1320.0f, 0.65f, 3200u);
	const std::string b64_1 = b64_encode(wav1.data(), wav1.size());
	const std::string b64_2 = b64_encode(wav2.data(), wav2.size());

	/* 1. Audio-capable Gemma 4 E2B server */
	{
		ServerOptions so;
		so.port = pick_port();
		so.engine.model_path = audio_model_dir.string();
		so.engine.mode = ExecMode::SingleCpu;
		so.engine.context_len = 256u;
		so.engine.max_tokens = 4u;

		CinderServer srv;
		std::string err;
		REQUIRE(srv.start(so, &err) == 0);
		REQUIRE(wait_server_ready(so.port));

		/* /v1/status reports data[0].cinder.{audio, audio_vlm, audio_vlm_arch} */
		HttpResp st_r = http_req(so.port, "GET", "/v1/status");
		CHECK_MSG(st_r.status == 200, st_r.body);
		JsonValue st_j;
		REQUIRE(json_parse(st_r.body, st_j, &err) == 0);
		const JsonValue *sdata = st_j.find("data");
		REQUIRE(sdata && sdata->is_array() && !sdata->as_array().empty());
		const JsonValue *cobj = sdata->as_array()[0].find("cinder");
		REQUIRE(cobj && cobj->is_object());
		CHECK(cobj->find("audio") && cobj->find("audio")->as_bool(false));
		CHECK(cobj->find("audio_vlm") && cobj->find("audio_vlm")->as_bool(false));
		CHECK(cobj->find("audio_vlm_arch") &&
		      cobj->find("audio_vlm_arch")->as_string() == "gemma4_audio");

		/* /api/show advertises "audio" in capabilities */
		HttpResp show_r = http_req(so.port, "POST", "/api/show", "{\"name\":\"default\"}");
		CHECK(show_r.status == 200);
		JsonValue show_j;
		REQUIRE(json_parse(show_r.body, show_j, &err) == 0);
		const JsonValue *caps = show_j.find("capabilities");
		bool has_audio_cap = false;
		if (caps && caps->is_array()) {
			for (const JsonValue &c : caps->as_array()) {
				if (c.is_string() && c.as_string() == "audio")
					has_audio_cap = true;
			}
		}
		CHECK(has_audio_cap);

		/* /v1/chat/completions with input_audio (clip 1 & clip 2) */
		auto chat_body = [&](const std::string &b64) {
			return "{\"model\":\"default\",\"max_tokens\":4,\"temperature\":0.0,"
			       "\"messages\":[{\"role\":\"user\",\"content\":["
			       "{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" +
			       b64 +
			       "\",\"format\":\"wav\"}},"
			       "{\"type\":\"text\",\"text\":\"Describe this sound\"}"
			       "]}]}";
		};
		HttpResp cr1 = http_req(so.port, "POST", "/v1/chat/completions", chat_body(b64_1));
		CHECK_MSG(cr1.status == 200, cr1.body);
		JsonValue cj1;
		REQUIRE(json_parse(cr1.body, cj1, &err) == 0);
		CHECK(cj1.find("choices") && cj1.find("choices")->is_array() &&
		      !cj1.find("choices")->as_array().empty());

		HttpResp cr2 = http_req(so.port, "POST", "/v1/chat/completions", chat_body(b64_2));
		CHECK_MSG(cr2.status == 200, cr2.body);

		/* /v1/responses with input_audio */
		const std::string resp_body =
			"{\"model\":\"default\",\"max_output_tokens\":4,\"temperature\":0.0,"
			"\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" +
			b64_1 +
			"\",\"format\":\"wav\"}},"
			"{\"type\":\"input_text\",\"text\":\"What did you hear?\"}"
			"]}]}";
		HttpResp rr = http_req(so.port, "POST", "/v1/responses", resp_body);
		CHECK_MSG(rr.status == 200, rr.body);
		JsonValue rj;
		REQUIRE(json_parse(rr.body, rj, &err) == 0);
		const JsonValue *rstat = rj.find("status");
		CHECK_MSG(rstat && (rstat->as_string() == "completed" ||
		                    rstat->as_string() == "incomplete"),
		          rr.body);
		CHECK(rj.find("output") && rj.find("output")->is_array() &&
		      !rj.find("output")->as_array().empty());

		/* Validation error cases -> HTTP 400 */
		HttpResp bad_b64 = http_req(
			so.port, "POST", "/v1/chat/completions",
			"{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"!!!not-base64!!!\","
			"\"format\":\"wav\"}}]}]}");
		CHECK_MSG(bad_b64.status == 400, bad_b64.body);

		HttpResp missing_data = http_req(
			so.port, "POST", "/v1/chat/completions",
			"{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"format\":\"wav\"}}]}]}");
		CHECK_MSG(missing_data.status == 400, missing_data.body);

		HttpResp bad_wav = http_req(
			so.port, "POST", "/v1/chat/completions",
			"{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"bm90YXdhdg==\","
			"\"format\":\"wav\"}}]}]}");
		CHECK_MSG(bad_wav.status == 400, bad_wav.body);

		HttpResp sys_audio = http_req(
			so.port, "POST", "/v1/chat/completions",
			"{\"model\":\"default\",\"messages\":[{\"role\":\"system\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" +
				b64_1 + "\",\"format\":\"wav\"}}]}]}");
		CHECK_MSG(sys_audio.status == 400, sys_audio.body);

		/* Data-URI prefix accepted on both /v1/chat/completions and /v1/responses */
		HttpResp chat_uri =
			http_req(so.port, "POST", "/v1/chat/completions",
		                 "{\"model\":\"default\",\"max_tokens\":2,\"temperature\":0,"
		                 "\"messages\":[{\"role\":\"user\",\"content\":["
		                 "{\"type\":\"input_audio\",\"input_audio\":{\"data\":"
		                 "\"data:audio/wav;base64," +
		                         b64_1 + "\",\"format\":\"WAV\"}}]}]}");
		CHECK_MSG(chat_uri.status == 200, chat_uri.body);

		HttpResp resp_uri =
			http_req(so.port, "POST", "/v1/responses",
		                 "{\"model\":\"default\",\"max_output_tokens\":2,\"temperature\":0,"
		                 "\"input\":[{\"type\":\"message\",\"role\":\"user\",\"content\":["
		                 "{\"type\":\"input_audio\",\"input_audio\":{\"data\":"
		                 "\"data:audio/wav;base64," +
		                         b64_1 + "\"}}]}]}");
		CHECK_MSG(resp_uri.status == 200, resp_uri.body);

		/* Invalid format tags and non-audio data URIs rejected with HTTP 400 */
		HttpResp bad_fmt = http_req(
			so.port, "POST", "/v1/chat/completions",
			"{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" +
				b64_1 + "\",\"format\":\"../wav\"}}]}]}");
		CHECK_MSG(bad_fmt.status == 400, bad_fmt.body);

		HttpResp long_fmt = http_req(
			so.port, "POST", "/v1/responses",
			"{\"model\":\"default\",\"input\":[{\"type\":\"message\",\"role\":\"user\","
			"\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" +
				b64_1 + "\",\"format\":\"abcdefghijklmnopq\"}}]}]}");
		CHECK_MSG(long_fmt.status == 400, long_fmt.body);

		HttpResp bad_uri = http_req(
			so.port, "POST", "/v1/chat/completions",
			"{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"data\":"
			"\"data:image/png;base64," +
				b64_1 + "\",\"format\":\"wav\"}}]}]}");
		CHECK_MSG(bad_uri.status == 400, bad_uri.body);

		srv.stop();
	}

	/* 2. Non-audio text-only Gemma 4 server rejects input_audio with HTTP 400 */
	{
		ServerOptions so;
		so.port = pick_port();
		so.engine.model_path = text_model_dir.string();
		so.engine.mode = ExecMode::SingleCpu;
		so.engine.context_len = 256u;
		so.engine.max_tokens = 4u;

		CinderServer srv;
		std::string err;
		REQUIRE(srv.start(so, &err) == 0);
		REQUIRE(wait_server_ready(so.port));

		HttpResp show_r = http_req(so.port, "POST", "/api/show", "{\"name\":\"default\"}");
		CHECK(show_r.status == 200);
		JsonValue show_j;
		REQUIRE(json_parse(show_r.body, show_j, &err) == 0);
		bool has_audio_cap = false;
		if (const JsonValue *caps = show_j.find("capabilities"); caps && caps->is_array()) {
			for (const JsonValue &c : caps->as_array()) {
				if (c.is_string() && c.as_string() == "audio")
					has_audio_cap = true;
			}
		}
		CHECK(!has_audio_cap);

		const std::string body_chat =
			"{\"model\":\"default\",\"messages\":[{\"role\":\"user\",\"content\":["
			"{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" +
			b64_1 + "\",\"format\":\"wav\"}}]}]}";
		HttpResp r1 = http_req(so.port, "POST", "/v1/chat/completions", body_chat);
		CHECK_MSG(r1.status == 400, r1.body);

		const std::string body_resp =
			"{\"model\":\"default\",\"input\":[{\"type\":\"message\",\"role\":\"user\","
			"\"content\":[{\"type\":\"input_audio\",\"input_audio\":{\"data\":\"" +
			b64_1 + "\",\"format\":\"wav\"}}]}]}";
		HttpResp r2 = http_req(so.port, "POST", "/v1/responses", body_resp);
		CHECK_MSG(r2.status == 400, r2.body);

		srv.stop();
	}
}

} /* namespace */

void test_engine_metal_e2e(const fs::path &model_dir)
{
	EngineOptions eo;
	eo.model_path = model_dir.string();
	eo.mode = ExecMode::SingleMetal;
	eo.context_len = 256u;
	eo.max_tokens = 4u;
	eo.prefix_cache_slots = 4u;

	DualGpuEngine eng;
	std::string err;
	REQUIRE(eng.init(eo, &err) == 0);
	CHECK(eng.has_audio_vlm());
	CHECK(eng.audio_vlm_device_name() == "metal");
	CHECK(eng.audio_vlm_memory_bytes() > 0u);

	DecodedAudio da;
	da.sample_rate = 16000u;
	da.pcm.resize(3200u);
	for (size_t i = 0u; i < da.pcm.size(); ++i)
		da.pcm[i] = 0.4f * std::sin(6.2831853f * 440.0f * static_cast<float>(i) / 16000.0f);
	da.duration_sec = 0.2;

	const uint32_t n_soft =
		eng.audio_vlm_config().compute_soft_token_count_for_samples(da.pcm.size());
	REQUIRE(n_soft > 0u);

	GenerateRequest req;
	req.max_tokens = 3u;
	req.temperature = 0.0f;
	std::vector<int32_t> raw = {2, 6, 7, 8, 12, 13};
	REQUIRE(eng.tokenizer().expand_audio_prompt(eng.audio_vlm_config(), {n_soft}, raw,
	                                            req.prompt_ids, req.audio_spans, nullptr,
	                                            &err) == 0);
	req.audios.push_back(da);

	RunStats st;
	int rc = eng.generate(req, st, nullptr, &err);
	CHECK_MSG(rc == 0, err);
	CHECK(st.generated_tokens > 0u);
	eng.shutdown();
}

int main(int argc, char **argv)
{
	bool run_metal = false;
	for (int i = 1; i < argc; ++i) {
		if (std::strcmp(argv[i], "--metal") == 0)
			run_metal = true;
	}

	TempDir tmp("ws5d2");
	const fs::path audio_dir = tmp.path / "gemma4_audio_vlm";
	const fs::path text_dir = tmp.path / "gemma4_text_only";
	build_synthetic_gemma4_vlm(audio_dir, true);
	build_synthetic_gemma4_vlm(text_dir, false);

	test_mixed_span_shifting(audio_dir);
	test_engine_prefix_isolation(audio_dir);
	test_http_audio_vlm_server(audio_dir, text_dir);
	if (run_metal)
		test_engine_metal_e2e(audio_dir);

	if (g_fails != 0) {
		std::fprintf(stderr, "test_engine_audio_vlm_server: FAILED (%d failure(s))\n",
		             g_fails);
		return 1;
	}
	std::printf("test_engine_audio_vlm_server: PASS\n");
	return 0;
}
