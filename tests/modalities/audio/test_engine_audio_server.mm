/*
 * Cinder: tests/test_engine_audio_server.mm
 *
 * Offline CPU + ASan/UBSan end-to-end integration tests for Whisper STT PR 3:
 *   - model_fit Whisper FP16+FP32 footprint & single-device-only placement
 *   - CinderServer /v1/audio/transcriptions & /v1/audio/translations (json, text,
 *     srt, vtt, verbose_json, segment granularity, stream=true SSE)
 *   - /v1/models "task": "audio_transcription" + "audio": true, /v1/status,
 *     /metrics cinder_serve_audio_requests_total, and dormancy/wake lifecycle
 *   - Cross-task guards (400 on chat/embed/rerank/messages/responses/ollama for STT,
 *     400 on /v1/audio endpoints for non-STT, 400 on word granularity, 413 on oversized file)
 *   - CinderRouterServer role="stt"|"audio", max_audio_bytes body cap scaling,
 *     child argv forwarding, and live multipart/form-data JSON + SSE proxy forwarding
 *   - cinder transcribe CLI argument parsing & binary-safe multipart request builder
 */
#include "core/audio_config.h"
#include "modalities/audio/audio_decode.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"
#include "cli/cinder_transcribe.h"
#include "base/http_multipart.h"
#include "base/json.h"
#include "fit/model_fit.h"
#include "harness/scripted_qwen3_synth.h"
#include "server/server.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace cinder;
using namespace cinder::cli;

namespace
{

constexpr uint64_t kTestGiB = 1024ull * 1024ull * 1024ull;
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
		std::string tmpl = std::string("/tmp/cinder_aud_srv_") + tag + "_XXXXXX";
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

struct SafetensorsEntry {
	std::string name;
	std::string dtype;
	std::vector<uint64_t> shape;
	std::vector<uint8_t> bytes;
};

void write_safetensors_file(const fs::path &p, const std::vector<SafetensorsEntry> &entries)
{
	JsonValue header = JsonValue::make_object();
	uint64_t offset = 0u;
	for (const auto &e : entries) {
		JsonValue info = JsonValue::make_object();
		info["dtype"] = e.dtype;
		JsonValue shape = JsonValue::make_array();
		for (uint64_t d : e.shape)
			shape.push_back(JsonValue(static_cast<int64_t>(d)));
		info["shape"] = std::move(shape);
		JsonValue offs = JsonValue::make_array();
		offs.push_back(JsonValue(static_cast<int64_t>(offset)));
		offset += e.bytes.size();
		offs.push_back(JsonValue(static_cast<int64_t>(offset)));
		info["data_offsets"] = std::move(offs);
		header[e.name] = std::move(info);
	}
	const std::string hdr_str = json_stringify(header);
	const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());
	std::ofstream f(p, std::ios::binary | std::ios::trunc);
	f.write(reinterpret_cast<const char *>(&hdr_len), 8);
	f.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	for (const auto &e : entries) {
		if (!e.bytes.empty()) {
			f.write(reinterpret_cast<const char *>(e.bytes.data()),
			        static_cast<std::streamsize>(e.bytes.size()));
		}
	}
}

std::vector<uint8_t> f32_bytes(const std::vector<float> &v)
{
	std::vector<uint8_t> out(v.size() * sizeof(float));
	if (!v.empty())
		std::memcpy(out.data(), v.data(), out.size());
	return out;
}

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.02f)
{
	std::vector<float> v(n, 0.0f);
	uint32_t x = seed * 2654435761u + 19u;
	for (size_t i = 0u; i < n; ++i) {
		x ^= x << 13u;
		x ^= x >> 17u;
		x ^= x << 5u;
		v[i] = (static_cast<float>(x & 0xffffu) / 32768.0f - 1.0f) * scale;
	}
	return v;
}

/* Synthesize a compact HF Whisper checkpoint whose decoder emits a clean short transcript and EOT quickly. */
void write_tiny_whisper_checkpoint(const fs::path &dir)
{
	constexpr uint32_t kMels = 80u;
	constexpr uint32_t kDModel = 32u;
	constexpr uint32_t kFfn = 64u;
	constexpr uint32_t kHeads = 4u;
	constexpr uint32_t kMaxSrc = 1500u;
	constexpr uint32_t kMaxTgt = 32u;

	/* Build vocab.json + merges.txt + added_tokens.json */
	JsonValue vocab = JsonValue::make_object();
	const std::vector<std::string> base = {"!",
	                                       " ",
	                                       "a",
	                                       "b",
	                                       "\xc4\xa0"
	                                       "hello",
	                                       "\xc4\xa0"
	                                       "world"};
	for (size_t i = 0u; i < base.size(); ++i)
		vocab[base[i]] = static_cast<int64_t>(i);
	write_text_file(dir / "vocab.json", json_stringify(vocab));
	write_text_file(dir / "merges.txt", "#version: 0.2\n");

	JsonValue added = JsonValue::make_object();
	int32_t id = static_cast<int32_t>(base.size());
	const int32_t kEot = id++;
	const int32_t kSot = id++;
	const int32_t kEn = id++;
	const int32_t kFr = id++;
	const int32_t kTranslate = id++;
	const int32_t kTranscribe = id++;
	const int32_t kSotPrev = id++;
	const int32_t kNoSpeech = id++;
	const int32_t kNoTs = id++;
	const int32_t kTsBegin = id;
	added["<|endoftext|>"] = static_cast<int64_t>(kEot);
	added["<|startoftranscript|>"] = static_cast<int64_t>(kSot);
	added["<|en|>"] = static_cast<int64_t>(kEn);
	added["<|fr|>"] = static_cast<int64_t>(kFr);
	added["<|translate|>"] = static_cast<int64_t>(kTranslate);
	added["<|transcribe|>"] = static_cast<int64_t>(kTranscribe);
	added["<|startofprev|>"] = static_cast<int64_t>(kSotPrev);
	added["<|nospeech|>"] = static_cast<int64_t>(kNoSpeech);
	added["<|notimestamps|>"] = static_cast<int64_t>(kNoTs);
	for (int ts = 0; ts <= 1500; ++ts) {
		char buf[32];
		std::snprintf(buf, sizeof(buf), "<|%.2f|>", static_cast<double>(ts) * 0.02);
		added[buf] = static_cast<int64_t>(id++);
	}
	const uint32_t V = static_cast<uint32_t>(id);
	write_text_file(dir / "added_tokens.json", json_stringify(added));

	JsonValue cfg = JsonValue::make_object();
	cfg["model_type"] = "whisper";
	cfg["num_mel_bins"] = static_cast<int64_t>(kMels);
	cfg["d_model"] = static_cast<int64_t>(kDModel);
	cfg["encoder_layers"] = static_cast<int64_t>(1);
	cfg["decoder_layers"] = static_cast<int64_t>(1);
	cfg["encoder_attention_heads"] = static_cast<int64_t>(kHeads);
	cfg["decoder_attention_heads"] = static_cast<int64_t>(kHeads);
	cfg["encoder_ffn_dim"] = static_cast<int64_t>(kFfn);
	cfg["decoder_ffn_dim"] = static_cast<int64_t>(kFfn);
	cfg["vocab_size"] = static_cast<int64_t>(V);
	cfg["max_source_positions"] = static_cast<int64_t>(kMaxSrc);
	cfg["max_target_positions"] = static_cast<int64_t>(kMaxTgt);
	cfg["eos_token_id"] = static_cast<int64_t>(kEot);
	cfg["decoder_start_token_id"] = static_cast<int64_t>(kSot);
	cfg["is_multilingual"] = true;
	cfg["tie_word_embeddings"] = false;
	write_text_file(dir / "config.json", json_stringify(cfg));

	JsonValue prep = JsonValue::make_object();
	prep["feature_size"] = static_cast<int64_t>(kMels);
	prep["n_fft"] = static_cast<int64_t>(400);
	prep["hop_length"] = static_cast<int64_t>(160);
	prep["chunk_length"] = static_cast<int64_t>(30);
	prep["sampling_rate"] = static_cast<int64_t>(16000);
	write_text_file(dir / "preprocessor_config.json", json_stringify(prep));

	std::vector<SafetensorsEntry> entries;
	uint32_t seed = 3u;
	auto add_f32 = [&](const std::string &name, const std::vector<uint64_t> &shape,
	                   const std::vector<float> &vals) {
		entries.push_back(SafetensorsEntry{name, "F32", shape, f32_bytes(vals)});
	};
	auto add_lin = [&](const std::string &p, uint32_t o, uint32_t i) {
		add_f32(p + ".weight", {o, i}, det_vec(static_cast<size_t>(o) * i, seed++, 0.01f));
		add_f32(p + ".bias", {o}, std::vector<float>(o, 0.0f));
	};

	add_f32("model.encoder.conv1.weight", {kDModel, kMels, 3u},
	        det_vec(static_cast<size_t>(kDModel) * kMels * 3u, seed++, 0.01f));
	add_f32("model.encoder.conv1.bias", {kDModel}, std::vector<float>(kDModel, 0.0f));
	add_f32("model.encoder.conv2.weight", {kDModel, kDModel, 3u},
	        det_vec(static_cast<size_t>(kDModel) * kDModel * 3u, seed++, 0.01f));
	add_f32("model.encoder.conv2.bias", {kDModel}, std::vector<float>(kDModel, 0.0f));
	add_f32("model.encoder.embed_positions.weight", {kMaxSrc, kDModel},
	        std::vector<float>(static_cast<size_t>(kMaxSrc) * kDModel, 0.0f));
	add_f32("model.encoder.layers.0.self_attn_layer_norm.weight", {kDModel},
	        std::vector<float>(kDModel, 1.0f));
	add_f32("model.encoder.layers.0.self_attn_layer_norm.bias", {kDModel},
	        std::vector<float>(kDModel, 0.0f));
	add_lin("model.encoder.layers.0.self_attn.q_proj", kDModel, kDModel);
	add_lin("model.encoder.layers.0.self_attn.k_proj", kDModel, kDModel);
	add_lin("model.encoder.layers.0.self_attn.v_proj", kDModel, kDModel);
	add_lin("model.encoder.layers.0.self_attn.out_proj", kDModel, kDModel);
	add_f32("model.encoder.layers.0.final_layer_norm.weight", {kDModel},
	        std::vector<float>(kDModel, 1.0f));
	add_f32("model.encoder.layers.0.final_layer_norm.bias", {kDModel},
	        std::vector<float>(kDModel, 0.0f));
	add_lin("model.encoder.layers.0.fc1", kFfn, kDModel);
	add_lin("model.encoder.layers.0.fc2", kDModel, kFfn);
	add_f32("model.encoder.layer_norm.weight", {kDModel}, std::vector<float>(kDModel, 1.0f));
	add_f32("model.encoder.layer_norm.bias", {kDModel}, std::vector<float>(kDModel, 0.0f));

	/* Craft decoder embeddings & proj_out so greedy decode deterministically emits:
	 *   pos 3 (<|transcribe|>) -> <|0.00|> (kTsBegin)
	 *   pos 4 (<|0.00|>)       -> " hello" (id 4)
	 *   pos 5 (" hello")       -> " world" (id 5)
	 *   pos 6 (" world")       -> <|1.00|> (kTsBegin + 50)
	 *   pos 7 (<|1.00|>)       -> <|endoftext|> (kEot)
	 * by placing unit basis vectors in dec_pos_emb and matching rows in proj_out while keeping
	 * attention/FFN weights near zero! */
	std::vector<float> dec_tok_emb(static_cast<size_t>(V) * kDModel, 0.0f);
	std::vector<float> dec_pos_emb(static_cast<size_t>(kMaxTgt) * kDModel, 0.0f);
	std::vector<float> proj_out(static_cast<size_t>(V) * kDModel, 0.0f);

	auto set_pos_target = [&](uint32_t pos, int32_t target_tok, uint32_t dim) {
		dec_pos_emb[static_cast<size_t>(pos) * kDModel + dim] = 4.0f;
		proj_out[static_cast<size_t>(target_tok) * kDModel + dim] = 4.0f;
	};
	/* Position 0 (language probe SOT): emit <|en|> */
	set_pos_target(0u, kEn, 0u);
	/* Prompt is [SOT, lang, task] -> length 3 (last pos = 2); next positions 3..6 */
	set_pos_target(2u, kTsBegin, 1u);
	set_pos_target(3u, 4, 2u);             /* " hello" */
	set_pos_target(4u, 5, 3u);             /* " world" */
	set_pos_target(5u, kTsBegin + 50, 4u); /* <|1.00|> */
	set_pos_target(6u, kEot, 5u);

	add_f32("model.decoder.embed_tokens.weight", {V, kDModel}, dec_tok_emb);
	add_f32("model.decoder.embed_positions.weight", {kMaxTgt, kDModel}, dec_pos_emb);
	add_f32("model.decoder.layers.0.self_attn_layer_norm.weight", {kDModel},
	        std::vector<float>(kDModel, 1.0f));
	add_f32("model.decoder.layers.0.self_attn_layer_norm.bias", {kDModel},
	        std::vector<float>(kDModel, 0.0f));
	auto add_zero_lin = [&](const std::string &p, uint32_t o, uint32_t i) {
		add_f32(p + ".weight", {o, i},
		        std::vector<float>(static_cast<size_t>(o) * i, 0.0f));
		add_f32(p + ".bias", {o}, std::vector<float>(o, 0.0f));
	};
	add_zero_lin("model.decoder.layers.0.self_attn.q_proj", kDModel, kDModel);
	add_zero_lin("model.decoder.layers.0.self_attn.k_proj", kDModel, kDModel);
	add_zero_lin("model.decoder.layers.0.self_attn.v_proj", kDModel, kDModel);
	add_zero_lin("model.decoder.layers.0.self_attn.out_proj", kDModel, kDModel);
	add_f32("model.decoder.layers.0.encoder_attn_layer_norm.weight", {kDModel},
	        std::vector<float>(kDModel, 1.0f));
	add_f32("model.decoder.layers.0.encoder_attn_layer_norm.bias", {kDModel},
	        std::vector<float>(kDModel, 0.0f));
	add_zero_lin("model.decoder.layers.0.encoder_attn.q_proj", kDModel, kDModel);
	add_zero_lin("model.decoder.layers.0.encoder_attn.k_proj", kDModel, kDModel);
	add_zero_lin("model.decoder.layers.0.encoder_attn.v_proj", kDModel, kDModel);
	add_zero_lin("model.decoder.layers.0.encoder_attn.out_proj", kDModel, kDModel);
	add_f32("model.decoder.layers.0.final_layer_norm.weight", {kDModel},
	        std::vector<float>(kDModel, 1.0f));
	add_f32("model.decoder.layers.0.final_layer_norm.bias", {kDModel},
	        std::vector<float>(kDModel, 0.0f));
	add_zero_lin("model.decoder.layers.0.fc1", kFfn, kDModel);
	add_zero_lin("model.decoder.layers.0.fc2", kDModel, kFfn);
	add_f32("model.decoder.layer_norm.weight", {kDModel}, std::vector<float>(kDModel, 1.0f));
	add_f32("model.decoder.layer_norm.bias", {kDModel}, std::vector<float>(kDModel, 0.0f));
	add_f32("proj_out.weight", {V, kDModel}, proj_out);

	write_safetensors_file(dir / "model.safetensors", entries);
}

/* Synthesize a valid 16 kHz mono PCM16 WAV buffer (duration_sec seconds of 440 Hz tone). */
std::string make_wav_pcm16(uint32_t sample_rate, float duration_sec)
{
	const uint32_t n_samples = static_cast<uint32_t>(sample_rate * duration_sec);
	const uint32_t data_bytes = n_samples * 2u;
	const uint32_t riff_size = 36u + data_bytes;
	std::string out;
	out.reserve(44u + data_bytes);
	auto put_u16 = [&](uint16_t v) {
		out.push_back(static_cast<char>(v & 0xffu));
		out.push_back(static_cast<char>((v >> 8u) & 0xffu));
	};
	auto put_u32 = [&](uint32_t v) {
		out.push_back(static_cast<char>(v & 0xffu));
		out.push_back(static_cast<char>((v >> 8u) & 0xffu));
		out.push_back(static_cast<char>((v >> 16u) & 0xffu));
		out.push_back(static_cast<char>((v >> 24u) & 0xffu));
	};
	out.append("RIFF", 4u);
	put_u32(riff_size);
	out.append("WAVEfmt ", 8u);
	put_u32(16u);
	put_u16(1u); /* PCM */
	put_u16(1u); /* mono */
	put_u32(sample_rate);
	put_u32(sample_rate * 2u);
	put_u16(2u);
	put_u16(16u);
	out.append("data", 4u);
	put_u32(data_bytes);
	for (uint32_t i = 0u; i < n_samples; ++i) {
		const double s = std::sin(6.283185307179586 * 440.0 * i / sample_rate);
		const int16_t v = static_cast<int16_t>(s * 12000.0);
		put_u16(static_cast<uint16_t>(v));
	}
	return out;
}

struct RawHttpResponse {
	int status = 0;
	std::string headers;
	std::string body;
};

bool send_all(int fd, const void *buf, size_t len)
{
	const char *p = static_cast<const char *>(buf);
	size_t n = 0u;
	while (n < len) {
		const ssize_t w = ::send(fd, p + n, len - n, 0);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (w == 0)
			return false;
		n += static_cast<size_t>(w);
	}
	return true;
}

RawHttpResponse http_request(uint16_t port, const std::string &method, const std::string &path,
                             const std::string &content_type, const std::string &body,
                             const std::string &bearer = "")
{
	RawHttpResponse resp;
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return resp;
	sockaddr_in addr{};
	addr.sin_family = AF_INET;
	addr.sin_port = htons(port);
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
		::close(fd);
		return resp;
	}
	std::ostringstream req;
	req << method << " " << path << " HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << port << "\r\n";
	if (!content_type.empty())
		req << "Content-Type: " << content_type << "\r\n";
	if (!bearer.empty())
		req << "Authorization: Bearer " << bearer << "\r\n";
	if (!body.empty() || method == "POST")
		req << "Content-Length: " << body.size() << "\r\n";
	req << "Connection: close\r\n\r\n";
	const std::string hdr = req.str();
	if (!send_all(fd, hdr.data(), hdr.size()) ||
	    (!body.empty() && !send_all(fd, body.data(), body.size()))) {
		::close(fd);
		return resp;
	}
	std::string raw;
	char buf[8192];
	for (;;) {
		const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
		if (r < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (r == 0)
			break;
		raw.append(buf, static_cast<size_t>(r));
	}
	::close(fd);

	const size_t sep = raw.find("\r\n\r\n");
	if (sep == std::string::npos)
		return resp;
	resp.headers = raw.substr(0u, sep);
	resp.body = raw.substr(sep + 4u);
	const size_t sp = resp.headers.find(' ');
	if (sp != std::string::npos)
		resp.status = std::atoi(resp.headers.c_str() + sp + 1u);
	return resp;
}

void test_whisper_model_fit(const fs::path &ckpt_dir)
{
	ModelFootprint fp{};
	std::string err;
	REQUIRE(inspect_model_footprint(ckpt_dir.string(), KvCacheType::F16, KvCacheType::F16, fp,
	                                &err) == 0);
	CHECK(fp.arch == ArchKind::Whisper);
	CHECK(fp.task == ModelTask::SpeechToText);
	CHECK(fp.total_weight_bytes > 0u);
	CHECK(fp.recurrent_state_per_slot == 0u);
	CHECK(fp.runtime_overhead_bytes > 128ull * 1024ull * 1024ull);
	CHECK(fp.max_model_context == 32u);

	HardwareProfile hw{};
	hw.host_ram_bytes = 64ull * kTestGiB;
	hw.metal_working_set_bytes = 32ull * kTestGiB;
	hw.hip_available = true;
	hw.hip_vram_total_bytes = 32ull * kTestGiB;
	hw.hip_vram_free_bytes = 30ull * kTestGiB;

	/* Single-device placements succeed & footprint stays invariant across max_batch_size */
	for (FitExecMode m :
	     {FitExecMode::SingleCpu, FitExecMode::SingleMetal, FitExecMode::SingleHip}) {
		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = m;
		req.max_batch_size = 1u;
		const FitPlan p1 = plan_model_fit(fp, hw, req);
		req.max_batch_size = 16u;
		const FitPlan p16 = plan_model_fit(fp, hw, req);
		CHECK(p1.fits && p16.fits);
		CHECK(p1.chosen_mode == m);
		CHECK(p1.metal_bytes == p16.metal_bytes);
		CHECK(p1.hip_bytes == p16.hip_bytes);
	}
	/* Split / speculative / PD modes rejected cleanly */
	for (FitExecMode m :
	     {FitExecMode::LayerSplit, FitExecMode::ExpertSplit, FitExecMode::Speculative,
	      FitExecMode::PrefillDecode, FitExecMode::PrefillAccel}) {
		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = m;
		const FitPlan p = plan_model_fit(fp, hw, req);
		CHECK(!p.fits);
		CHECK(p.reason.find("Whisper") != std::string::npos);
	}
	/* Auto never chooses a dual-GPU split even when model exceeds each GPU individually
	 * but would fit across Metal + HIP combined. */
	ModelFootprint huge_fp = fp;
	huge_fp.total_weight_bytes = 24ull * kTestGiB;
	huge_fp.shared_trunk_bytes = 24ull * kTestGiB;
	HardwareProfile split_hw = hw;
	split_hw.metal_working_set_bytes = 16ull * kTestGiB;
	split_hw.hip_vram_total_bytes = 16ull * kTestGiB;
	split_hw.hip_vram_free_bytes = 15ull * kTestGiB;
	FitRequest auto_req{};
	auto_req.mode_explicit = false;
	const FitPlan auto_p = plan_model_fit(huge_fp, split_hw, auto_req);
	CHECK(!auto_p.fits);
}

void test_whisper_server_and_router(const fs::path &ckpt_dir)
{
	ServerOptions sopts{};
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "whisper-tiny";
	sopts.api_key = "test-child-token";
	sopts.engine.model_path = ckpt_dir.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.auto_mode = false;
	sopts.engine.max_audio_bytes = 2u * 1024u * 1024u;
	sopts.engine.max_audio_seconds = 60u;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	REQUIRE(port > 0u);

	/* 1. /v1/models & /v1/status metadata */
	{
		const auto r = http_request(port, "GET", "/v1/models", "", "", "test-child-token");
		CHECK(r.status == 200);
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0);
		REQUIRE(j.find("data") && j["data"].is_array() && !j["data"].as_array().empty());
		const JsonValue &m0 = j["data"].as_array()[0];
		CHECK(m0.find("task") && m0.find("task")->as_string() == "audio_transcription");
		CHECK(m0.find("audio") && m0.find("audio")->as_bool(false));
	}
	{
		const auto r = http_request(port, "GET", "/v1/status", "", "", "test-child-token");
		CHECK(r.status == 200);
		CHECK(r.body.find("\"audio\":true") != std::string::npos);
	}

	const std::string wav = make_wav_pcm16(16000u, 0.5f);

	auto post_audio = [&](uint16_t target_port, const std::string &path,
	                      const TranscribeCliOptions &topts, const std::string &payload,
	                      const std::string &tok, const std::string &extra_part_name = "",
	                      const std::string &extra_part_val = "") -> RawHttpResponse {
		std::string ct, body;
		if (build_multipart_audio_request(topts, "clip.wav", payload, ct, body) != 0)
			return RawHttpResponse{};
		if (!extra_part_name.empty()) {
			const std::string bnd = ct.substr(ct.find("boundary=") + 9u);
			const std::string closing = "--" + bnd + "--\r\n";
			const size_t pos = body.rfind(closing);
			if (pos != std::string::npos) {
				std::string ins =
					"--" + bnd + "\r\nContent-Disposition: form-data; name=\"" +
					extra_part_name + "\"\r\n\r\n" + extra_part_val + "\r\n";
				body.insert(pos, ins);
			}
		}
		return http_request(target_port, "POST", path, ct, body, tok);
	};

	/* 2. All 5 response formats + segment granularity + /v1/audio/translations */
	for (const char *fmt : {"json", "text", "srt", "vtt", "verbose_json"}) {
		TranscribeCliOptions topts{};
		topts.model = "whisper-tiny";
		topts.format = fmt;
		const char *ep = "/v1/audio/transcriptions";
		const char *gk = "timestamp_granularities[]";
		const auto r = post_audio(port, ep, topts, wav, "test-child-token", gk, "segment");
		CHECK(r.status == 200);
		CHECK(r.body.find("hello world") != std::string::npos);
		if (std::strcmp(fmt, "json") == 0) {
			JsonValue j;
			CHECK(json_parse(r.body, j) == 0);
			CHECK(j["text"].as_string() == "hello world");
		} else if (std::strcmp(fmt, "verbose_json") == 0) {
			JsonValue j;
			CHECK(json_parse(r.body, j) == 0);
			CHECK(j["task"].as_string() == "transcribe");
			CHECK(j["language"].as_string() == "en");
			CHECK(j["segments"].as_array().size() >= 1u);
		} else if (std::strcmp(fmt, "vtt") == 0) {
			CHECK(r.body.rfind("WEBVTT\n\n", 0u) == 0u);
		} else if (std::strcmp(fmt, "srt") == 0) {
			CHECK(r.body.find(" --> ") != std::string::npos);
		}
	}

	{
		TranscribeCliOptions topts{};
		topts.model = "whisper-tiny";
		topts.format = "verbose_json";
		topts.translate = true;
		const auto r =
			post_audio(port, "/v1/audio/translations", topts, wav, "test-child-token");
		CHECK(r.status == 200);
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0);
		CHECK(j["task"].as_string() == "translate");
	}

	/* 3. SSE streaming */
	{
		TranscribeCliOptions topts{};
		topts.model = "whisper-tiny";
		topts.format = "json";
		topts.stream = true;
		const auto r = post_audio(port, "/v1/audio/transcriptions", topts, wav,
		                          "test-child-token");
		CHECK(r.status == 200);
		CHECK(r.headers.find("text/event-stream") != std::string::npos);
		CHECK(r.body.find("event: transcript.text.delta") != std::string::npos);
		CHECK(r.body.find("event: transcript.text.done") != std::string::npos);
		CHECK(r.body.find("hello world") != std::string::npos);
	}

	/* 4. Prometheus metrics counter */
	{
		const auto r = http_request(port, "GET", "/metrics", "", "", "test-child-token");
		CHECK(r.status == 200);
		CHECK(r.body.find("cinder_serve_audio_requests_total 7") != std::string::npos);
	}

	/* 5. Dormancy + automatic wake on next transcription */
	{
		const auto rel = http_request(port, "POST", "/v1/memory/release",
		                              "application/json", "{}", "test-child-token");
		CHECK(rel.status == 200);
		const auto h = http_request(port, "GET", "/health", "", "", "");
		CHECK(h.status == 200);
		CHECK(h.body.find("\"dormant\"") != std::string::npos);

		TranscribeCliOptions topts{};
		topts.model = "whisper-tiny";
		topts.format = "json";
		const auto r = post_audio(port, "/v1/audio/transcriptions", topts, wav,
		                          "test-child-token");
		CHECK(r.status == 200);
		CHECK(r.body.find("hello world") != std::string::npos);
	}

	/* 6. Error guards */
	{
		/* Non-multipart Content-Type */
		const auto r = http_request(port, "POST", "/v1/audio/transcriptions",
		                            "application/json", "{}", "test-child-token");
		CHECK(r.status == 400);
	}
	{
		/* Missing file part */
		const std::string body = "--B\r\nContent-Disposition: form-data; "
					 "name=\"model\"\r\n\r\nwhisper-tiny\r\n--B--\r\n";
		const char *ep = "/v1/audio/transcriptions";
		const char *ct = "multipart/form-data; boundary=B";
		const auto r = http_request(port, "POST", ep, ct, body, "test-child-token");
		CHECK(r.status == 400);
	}
	{
		/* Unsupported word timestamp granularity */
		TranscribeCliOptions topts{};
		topts.model = "whisper-tiny";
		topts.format = "verbose_json";
		const auto r = post_audio(port, "/v1/audio/transcriptions", topts, wav,
		                          "test-child-token", "timestamp_granularities[]", "word");
		CHECK(r.status == 400);
	}
	{
		/* Oversized file > max_audio_bytes (2 MiB) -> 413 */
		std::string big(2u * 1024u * 1024u + 128u, 'A');
		TranscribeCliOptions topts{};
		topts.model = "whisper-tiny";
		topts.format = "json";
		const auto r = post_audio(port, "/v1/audio/transcriptions", topts, big,
		                          "test-child-token");
		CHECK(r.status == 413);
	}
	{
		/* Cross-task rejections on STT server */
		for (const char *ep :
		     {"/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/rerank",
		      "/v1/messages", "/v1/responses", "/api/chat"}) {
			const auto r = http_request(port, "POST", ep, "application/json", "{}",
			                            "test-child-token");
			CHECK(r.status == 400);
		}
	}

	/* 6b. Stream=true + srt|vtt|verbose_json -> 400 Bad Request */
	for (const char *bad_fmt : {"srt", "vtt", "verbose_json"}) {
		TranscribeCliOptions topts{};
		topts.model = "whisper-tiny";
		topts.format = bad_fmt;
		topts.stream = true;
		const auto r = post_audio(port, "/v1/audio/transcriptions", topts, wav,
		                          "test-child-token");
		CHECK(r.status == 400);
	}

	/* 6c. Ollama /api/tags, /api/ps, /api/show on Ready Whisper server */
	{
		const auto tags =
			http_request(port, "GET", "/api/tags", "", "", "test-child-token");
		CHECK(tags.status == 200);
		JsonValue tj;
		CHECK(json_parse(tags.body, tj) == 0);
		REQUIRE(tj.find("models") && tj["models"].is_array() &&
		        !tj["models"].as_array().empty());
		const JsonValue &tm0 = tj["models"].as_array()[0];
		const JsonValue *td0 = tm0.find("details");
		CHECK(td0 && td0->find("family") && td0->find("family")->as_string() == "whisper");

		const auto ps = http_request(port, "GET", "/api/ps", "", "", "test-child-token");
		CHECK(ps.status == 200);
		JsonValue pj;
		CHECK(json_parse(ps.body, pj) == 0);
		REQUIRE(pj.find("models") && pj["models"].is_array() &&
		        !pj["models"].as_array().empty());
		const JsonValue &pm0 = pj["models"].as_array()[0];
		const JsonValue *pd0 = pm0.find("details");
		CHECK(pd0 && pd0->find("family") && pd0->find("family")->as_string() == "whisper");
		CHECK(pm0.find("context_length") && pm0.find("context_length")->as_int(0) == 32);

		const auto show = http_request(port, "POST", "/api/show", "application/json",
		                               R"({"model":"whisper-tiny"})", "test-child-token");
		CHECK(show.status == 200);
		JsonValue sj;
		CHECK(json_parse(show.body, sj) == 0);
		const JsonValue *sd0 = sj.find("details");
		CHECK(sd0 && sd0->find("family") && sd0->find("family")->as_string() == "whisper");
		REQUIRE(sj.find("model_info") && sj["model_info"].is_object());
		const JsonValue &mi = sj["model_info"];
		CHECK(mi.find("general.architecture") &&
		      mi.find("general.architecture")->as_string() == "whisper");
		CHECK(mi.find("whisper.context_length") &&
		      mi.find("whisper.context_length")->as_int(0) == 32);
		CHECK(mi.find("whisper.embedding_length") &&
		      mi.find("whisper.embedding_length")->as_int(0) == 32);
		CHECK(mi.find("whisper.block_count") &&
		      mi.find("whisper.block_count")->as_int(0) == 2);
	}

	/* 6d. cmd_transcribe against live Whisper server (JSON & SSE streaming + invalid URLs) */
	{
		TempDir cli_td("cli_live");
		const fs::path wav_path = cli_td.path / "clip.wav";
		write_text_file(wav_path, wav);

		const fs::path json_out = cli_td.path / "out.json";
		const std::string srv_url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", srv_url,
		                                      "--api-key", "test-child-token", "--format",
		                                      "json", "--output", json_out.string()}) == 0);
		{
			std::ifstream ifs(json_out, std::ios::binary);
			std::string content((std::istreambuf_iterator<char>(ifs)),
			                    std::istreambuf_iterator<char>());
			CHECK(content.find("hello world") != std::string::npos);
		}

		const fs::path sse_out = cli_td.path / "out_stream.txt";
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", srv_url,
		                                      "--api-key", "test-child-token", "--stream",
		                                      "--output", sse_out.string()}) == 0);
		{
			std::ifstream ifs(sse_out, std::ios::binary);
			std::string content((std::istreambuf_iterator<char>(ifs)),
			                    std::istreambuf_iterator<char>());
			CHECK(content.find("hello world") != std::string::npos);
		}

		/* CRLF / query / invalid URL rejection */
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server",
		                                      "http://127.0.0.1:18080\r\nX-Inject: 1"}) ==
		      2);
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server",
		                                      "http://127.0.0.1:18080?q=1"}) == 2);
	}

	/* 7. Router config (role="stt"|"audio", max_audio_bytes, body cap) + live multipart proxy */
	{
		TempDir rtd("router_toml");
		const std::string toml = "[router]\n"
		                         "discover_cache = false\n\n"
		                         "[[models]]\n"
		                         "id = \"whisper-tiny\"\n"
		                         "model = \"" +
		                         ckpt_dir.string() +
		                         "\"\n"
		                         "role = \"stt\"\n"
		                         "mode = \"single-cpu\"\n"
		                         "max_audio_bytes = 209715200\n"
		                         "max_audio_seconds = 3600\n";
		const fs::path toml_path = rtd.path / "router.toml";
		write_text_file(toml_path, toml);

		RouterConfig rcfg{};
		std::string rerr;
		REQUIRE(load_router_config(toml_path.string(), "", false, rcfg, &rerr) == 0);
		REQUIRE(rcfg.models.size() == 1u);
		CHECK(rcfg.models[0].role == RouterModelRole::Stt);
		CHECK(rcfg.models[0].max_audio_bytes.has_value() &&
		      *rcfg.models[0].max_audio_bytes == 209715200u);
		CHECK(rcfg.models[0].max_audio_seconds.has_value() &&
		      *rcfg.models[0].max_audio_seconds == 3600u);

		/* Verify child argv forwarding includes --max-audio-bytes & --max-audio-seconds */
		FitPlan fake_plan{};
		fake_plan.fits = true;
		fake_plan.chosen_mode = FitExecMode::SingleCpu;
		const auto argv = build_child_serve_args(rcfg.models[0], fake_plan, "/tmp/p.port");
		bool saw_bytes = false, saw_secs = false;
		for (size_t i = 0u; i + 1u < argv.size(); ++i) {
			if (argv[i] == "--max-audio-bytes" && argv[i + 1u] == "209715200")
				saw_bytes = true;
			if (argv[i] == "--max-audio-seconds" && argv[i + 1u] == "3600")
				saw_secs = true;
		}
		CHECK(saw_bytes);
		CHECK(saw_secs);

		/* Reserved extra_args guard */
		const std::string bad_toml =
			"[router]\ndiscover_cache = false\n\n[[models]]\nid = \"w\"\nmodel = \"" +
			ckpt_dir.string() +
			"\"\nextra_args = [\"--max-audio-bytes\", \"1048576\"]\n";
		const fs::path bad_path = rtd.path / "bad.toml";
		write_text_file(bad_path, bad_toml);
		RouterConfig bad_cfg{};
		CHECK(load_router_config(bad_path.string(), "", false, bad_cfg, &rerr) != 0);

		/* Live router forwarding to our real CinderServer Whisper child! */
		ChildProcessOps ops{};
		ops.probe_hardware = []() {
			HardwareProfile hw{};
			hw.host_ram_bytes = 64ull * kTestGiB;
			hw.metal_working_set_bytes = 32ull * kTestGiB;
			return hw;
		};
		ops.inspect_model = [](const std::string &path, KvCacheType k, KvCacheType v,
		                       ModelFootprint &out, std::string *e) {
			return inspect_model_footprint(path, k, v, out, e);
		};
		ops.spawn_and_wait_ready = [port](const RouterModelConfig &, const FitPlan &,
		                                  const std::string &, uint16_t &out_port,
		                                  pid_t &out_pid, std::string &) -> int {
			out_port = port;
			out_pid = 4242;
			return 0;
		};
		ops.stop_and_reap = [](pid_t) {};
		ops.is_alive = [](pid_t) { return true; };

		/* Note: CinderRouterServer generates a per-child bearer token; start a second
		 * no-auth CinderServer child so router's generated token is accepted transparently. */
		ServerOptions child_opts = sopts;
		child_opts.api_key.clear();
		CinderServer child_srv;
		REQUIRE(child_srv.start(child_opts, &err) == 0);
		REQUIRE(child_srv.wait_ready(15000u, &err) == 0);
		const uint16_t child_port = child_srv.bound_port();
		ops.spawn_and_wait_ready = [child_port](const RouterModelConfig &, const FitPlan &,
		                                        const std::string &, uint16_t &out_port,
		                                        pid_t &out_pid, std::string &) -> int {
			out_port = child_port;
			out_pid = 4242;
			return 0;
		};

		RouterServerOptions rsopts{};
		rsopts.config = rcfg;
		rsopts.config.port = 0u;
		CinderRouterServer router(InstallPaths{}, rsopts, ops);
		REQUIRE(router.start(&rerr) == 0);
		const uint16_t rport = router.bound_port();
		REQUIRE(rport > 0u);

		/* Forwarded JSON transcription */
		{
			TranscribeCliOptions topts{};
			topts.model = "whisper-tiny";
			topts.format = "json";
			const auto r =
				post_audio(rport, "/v1/audio/transcriptions", topts, wav, "");
			CHECK(r.status == 200);
			CHECK(r.body.find("hello world") != std::string::npos);
		}
		/* Forwarded SSE streaming transcription */
		{
			TranscribeCliOptions topts{};
			topts.model = "whisper-tiny";
			topts.format = "json";
			topts.stream = true;
			const auto r =
				post_audio(rport, "/v1/audio/transcriptions", topts, wav, "");
			CHECK(r.status == 200);
			CHECK(r.headers.find("text/event-stream") != std::string::npos);
			CHECK(r.body.find("transcript.text.done") != std::string::npos);
		}
		/* Missing model field rejected by router with 400 */
		{
			TranscribeCliOptions topts{};
			topts.format = "json";
			const auto r =
				post_audio(rport, "/v1/audio/transcriptions", topts, wav, "");
			CHECK(r.status == 400);
		}

		router.stop();
		child_srv.stop();
	}

	srv.stop();
}

void test_non_stt_server_guards_and_cap_isolation()
{
	EngineOptions eo{};
	eo.max_audio_bytes = 256u * 1024u * 1024u;
	CHECK(compute_max_http_body_bytes(eo, false, false) == 64u * 1024u * 1024u);
	CHECK(compute_max_http_body_bytes(eo, false, true) ==
	      eo.max_audio_bytes + 8u * 1024u * 1024u);

	TempDir td("non_stt");
	REQUIRE(scripted_synth::create_scripted_qwen3_dir(td.path, {"o", "k"}, {}));
	ServerOptions sopts{};
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "qwen3-tiny";
	sopts.engine.model_path = td.path.string();
	sopts.engine.mode = ExecMode::SingleCpu;
	sopts.engine.auto_mode = false;
	sopts.engine.context_len = 512u;
	sopts.engine.max_tokens = 16u;
	sopts.engine.max_batch_size = 1u;
	sopts.engine.max_audio_bytes = 256u * 1024u * 1024u;

	CinderServer srv;
	std::string err;
	REQUIRE(srv.start(sopts, &err) == 0);
	REQUIRE(srv.wait_ready(15000u, &err) == 0);
	const uint16_t port = srv.bound_port();
	REQUIRE(port > 0u);

	/* Non-STT server rejects /v1/audio/transcriptions with 400 */
	{
		const auto r = http_request(port, "POST", "/v1/audio/transcriptions",
		                            "application/json", "{}");
		CHECK(r.status == 400);
	}

	/* Non-STT server enforces 64 MiB HTTP body cap even when max_audio_bytes is 256 MiB */
	{
		const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
		REQUIRE(fd >= 0);
		sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_port = htons(port);
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		REQUIRE(::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
		std::ostringstream req;
		req << "POST /v1/chat/completions HTTP/1.1\r\n"
		    << "Host: 127.0.0.1:" << port << "\r\n"
		    << "Content-Type: application/json\r\n"
		    << "Content-Length: " << (64u * 1024u * 1024u + 1u) << "\r\n"
		    << "Connection: close\r\n\r\n";
		const std::string hdr = req.str();
		CHECK(send_all(fd, hdr.data(), hdr.size()));
		std::string raw;
		char buf[4096];
		for (;;) {
			const ssize_t r = ::recv(fd, buf, sizeof(buf), 0);
			if (r < 0 && errno == EINTR)
				continue;
			if (r <= 0)
				break;
			raw.append(buf, static_cast<size_t>(r));
		}
		::close(fd);
		CHECK(raw.find("413") != std::string::npos);
	}

	srv.stop();
}

/* Ephemeral TCP server helper for testing cmd_transcribe edge cases (IPv6, chunked, SSE errors). */
int start_oneshot_mock_server(bool ipv6, uint16_t &out_port,
                              std::function<void(int, const std::string &)> handler,
                              std::thread &out_thread)
{
	const int sfd = ::socket(ipv6 ? AF_INET6 : AF_INET, SOCK_STREAM, 0);
	if (sfd < 0)
		return -errno;
	int one = 1;
	(void)::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	if (ipv6) {
		sockaddr_in6 addr6{};
		addr6.sin6_family = AF_INET6;
		addr6.sin6_addr = in6addr_loopback;
		addr6.sin6_port = htons(0);
		if (::bind(sfd, reinterpret_cast<sockaddr *>(&addr6), sizeof(addr6)) != 0 ||
		    ::listen(sfd, 4) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		socklen_t len = sizeof(addr6);
		if (::getsockname(sfd, reinterpret_cast<sockaddr *>(&addr6), &len) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		out_port = ntohs(addr6.sin6_port);
	} else {
		sockaddr_in addr4{};
		addr4.sin_family = AF_INET;
		addr4.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr4.sin_port = htons(0);
		if (::bind(sfd, reinterpret_cast<sockaddr *>(&addr4), sizeof(addr4)) != 0 ||
		    ::listen(sfd, 4) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		socklen_t len = sizeof(addr4);
		if (::getsockname(sfd, reinterpret_cast<sockaddr *>(&addr4), &len) != 0) {
			const int e = -errno;
			::close(sfd);
			return e;
		}
		out_port = ntohs(addr4.sin_port);
	}

	out_thread = std::thread([sfd, handler = std::move(handler)]() {
		const int cfd = ::accept(sfd, nullptr, nullptr);
		::close(sfd);
		if (cfd < 0)
			return;
		struct timeval tv;
		std::memset(&tv, 0, sizeof(tv));
		tv.tv_sec = 5;
		(void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
		std::string req;
		char buf[4096];
		while (req.find("\r\n\r\n") == std::string::npos) {
			const ssize_t r = ::recv(cfd, buf, sizeof(buf), 0);
			if (r <= 0)
				break;
			req.append(buf, static_cast<size_t>(r));
		}
		handler(cfd, req);
		::close(cfd);
	});
	return 0;
}

void test_transcribe_remote_edge_cases()
{
	TempDir td("cli_edge");
	const std::string wav = make_wav_pcm16(16000u, 0.25f);
	const fs::path wav_path = td.path / "clip.wav";
	write_text_file(wav_path, wav);

	/* 1. IPv6 [::1] Host header formatting + valid chunked trailers */
	{
		uint16_t port = 0u;
		std::string seen_req;
		std::thread th;
		const int rc = start_oneshot_mock_server(
			true, port,
			[&](int cfd, const std::string &req_hdr) {
				seen_req = req_hdr;
				const std::string resp =
					"HTTP/1.1 200 OK\r\n"
					"Transfer-Encoding: chunked\r\n"
					"Connection: close\r\n\r\n"
					"5;ext=1\r\nhello\r\n0\r\nX-Trailer: 1\r\n\r\n";
				(void)send_all(cfd, resp.data(), resp.size());
			},
			th);
		if (rc == 0) {
			const fs::path out_p = td.path / "ipv6.txt";
			const std::string url = "http://[::1]:" + std::to_string(port);
			CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", url,
			                                      "--output", out_p.string()}) == 0);
			th.join();
			const std::string expected_host =
				"Host: [::1]:" + std::to_string(port) + "\r\n";
			CHECK(seen_req.find(expected_host) != std::string::npos);
			std::ifstream ifs(out_p, std::ios::binary);
			std::string out_s((std::istreambuf_iterator<char>(ifs)),
			                  std::istreambuf_iterator<char>());
			CHECK(out_s == "hello\n");
		}
	}

	/* 2. Chunked integer overflow / huge chunk size rejection */
	{
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string resp =
						"HTTP/1.1 200 OK\r\n"
						"Transfer-Encoding: chunked\r\n\r\n"
						"ffffffffffffffff\r\n";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "ovf.txt";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", url,
		                                      "--output", out_p.string()}) == 1);
		th.join();
	}

	/* 3. Truncated chunked response rejection */
	{
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string resp =
						"HTTP/1.1 200 OK\r\n"
						"Transfer-Encoding: chunked\r\n\r\n"
						"5\r\nhello\r\n";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "trunc_chunk.txt";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", url,
		                                      "--output", out_p.string()}) == 1);
		th.join();
	}

	/* 4. Truncated Content-Length response rejection */
	{
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string resp = "HTTP/1.1 200 OK\r\n"
								 "Content-Length: 100\r\n\r\nabc";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "trunc_cl.txt";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", url,
		                                      "--output", out_p.string()}) == 1);
		th.join();
	}

	/* 5. SSE error propagation returns exit code 1 */
	{
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string ev1 =
						"event: transcript.text.delta\n"
						"data: "
						"{\"type\":\"transcript.text.delta\",\"delta\":"
						"\"hi\"}\n\n";
					const std::string ev2 =
						"data: "
						"{\"error\":{\"message\":\"decoder failed\","
						"\"type\":\"server_error\"}}\n\n";
					auto mk_chunk = [](const std::string &s) {
						char hx[32];
						std::snprintf(hx, sizeof(hx), "%zx\r\n", s.size());
						return std::string(hx) + s + "\r\n";
					};
					const std::string resp =
						"HTTP/1.1 200 OK\r\n"
						"Content-Type: text/event-stream; charset=utf-8\r\n"
						"Transfer-Encoding: chunked\r\n\r\n" +
						mk_chunk(ev1) + mk_chunk(ev2) + "0\r\n\r\n";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "sse_err.txt";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", url,
		                                      "--stream", "--output", out_p.string()}) ==
		      1);
		th.join();
	}

	/* 6. Early 413 response while sending body (SO_NOSIGPIPE + read response on EPIPE) */
	{
		const std::string big_wav = make_wav_pcm16(16000u, 15.0f);
		const fs::path big_path = td.path / "big.wav";
		write_text_file(big_path, big_wav);
		uint16_t port = 0u;
		std::thread th;
		REQUIRE(start_oneshot_mock_server(
				false, port,
				[](int cfd, const std::string &) {
					const std::string resp =
						"HTTP/1.1 413 Payload Too Large\r\n"
						"Content-Length: 9\r\n"
						"Connection: close\r\n\r\ntoo large";
					(void)send_all(cfd, resp.data(), resp.size());
				},
				th) == 0);
		const fs::path out_p = td.path / "early_413.txt";
		const std::string url = "http://127.0.0.1:" + std::to_string(port);
		CHECK(cmd_transcribe(InstallPaths{}, {big_path.string(), "--server", url,
		                                      "--output", out_p.string()}) == 1);
		th.join();
	}
}

void test_transcribe_cli_and_multipart()
{
	TranscribeCliOptions opts{};
	std::string err;
	CHECK(parse_transcribe_cli_args({"sample.wav", "--server", "http://127.0.0.1:18080",
	                                 "--model", "whisper-tiny", "--language", "en", "--format",
	                                 "srt", "--temperature", "0.2", "--output", "out.srt"},
	                                opts, err) == 0);
	CHECK(opts.audio_path == "sample.wav");
	CHECK(opts.server_url == "http://127.0.0.1:18080");
	CHECK(opts.model == "whisper-tiny");
	CHECK(opts.language == "en");
	CHECK(opts.format == "srt");
	CHECK(!opts.stream);
	CHECK(opts.output_path == "out.srt");

	TranscribeCliOptions stream_opts{};
	CHECK(parse_transcribe_cli_args(
		      {"sample.wav", "--server", "http://127.0.0.1:18080", "--stream"}, stream_opts,
		      err) == 0);
	CHECK(stream_opts.stream);
	CHECK(stream_opts.format == "text");

	/* Reject missing target / bad format / bad temperature / --stream incompatibilities / CRLF */
	TranscribeCliOptions bad{};
	CHECK(parse_transcribe_cli_args({"sample.wav"}, bad, err) != 0);
	CHECK(parse_transcribe_cli_args({"sample.wav", "--model", "m", "--format", "xml"}, bad,
	                                err) != 0);
	CHECK(parse_transcribe_cli_args({"sample.wav", "--model", "m", "--temperature", "2.0"}, bad,
	                                err) != 0);
	CHECK(parse_transcribe_cli_args({"sample.wav", "--model", "m", "--stream"}, bad, err) != 0);
	for (const char *fmt : {"srt", "vtt", "verbose_json", "json"}) {
		CHECK(parse_transcribe_cli_args({"sample.wav", "--server", "http://127.0.0.1:18080",
		                                 "--format", fmt, "--stream"},
		                                bad, err) != 0);
	}
	CHECK(parse_transcribe_cli_args(
		      {"sample.wav", "--server", "http://127.0.0.1:18080\r\nX-Inject: 1"}, bad,
		      err) != 0);
	CHECK(parse_transcribe_cli_args(
		      {"sample.wav", "--server", "http://[::1]:18080", "--api-key", "bad\r\nkey"},
		      bad, err) != 0);
	CHECK(parse_transcribe_cli_args({"sample.wav", "--server", "http://::1:18080"}, bad, err) !=
	      0);

	/* Binary-safe multipart builder + collision avoidance across audio & string fields */
	TranscribeCliOptions col_opts = opts;
	col_opts.prompt = "----CinderTranscribeBoundary7e9a3c1f_0";
	std::string tricky_payload("RIFF\x00\x01----CinderTranscribeBoundary7e9a3c1f\r\nDATA\x00",
	                           50u);
	std::string ct, body;
	CHECK(build_multipart_audio_request(col_opts, "bad\"\r\nX-Inject: 1.wav", tricky_payload,
	                                    ct, body, &err) == 0);
	std::string boundary;
	CHECK(parse_multipart_content_type(ct, boundary, &err) == 0);
	CHECK(tricky_payload.find(boundary) == std::string::npos);
	CHECK(col_opts.prompt.find(boundary) == std::string::npos);

	std::vector<MultipartPart> parts;
	CHECK(parse_multipart_form_data(body, boundary, parts, &err) == 0);
	bool saw_file = false, saw_model = false;
	for (const auto &p : parts) {
		if (p.name == "file") {
			saw_file = true;
			CHECK(p.data == tricky_payload);
			CHECK(p.filename.find('\r') == std::string::npos);
			CHECK(p.filename.find('\n') == std::string::npos);
			CHECK(p.filename.find('"') == std::string::npos);
		} else if (p.name == "model") {
			saw_model = true;
			CHECK(p.data == "whisper-tiny");
		}
	}
	CHECK(saw_file && saw_model);
}

} /* namespace */

int main()
{
	TempDir td("whisper");
	write_tiny_whisper_checkpoint(td.path);

	test_whisper_model_fit(td.path);
	test_whisper_server_and_router(td.path);
	test_non_stt_server_guards_and_cap_isolation();
	test_transcribe_remote_edge_cases();
	test_transcribe_cli_and_multipart();

	if (g_fails == 0) {
		std::printf("PASS test_engine_audio_server (all checks passed)\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL test_engine_audio_server (%d failures)\n", g_fails);
	return 1;
}
