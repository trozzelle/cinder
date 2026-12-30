/*
 * Cinder: tests/test_engine_parakeet_server.mm
 *
 * Offline CPU + ASan/UBSan end-to-end integration tests for Parakeet FastConformer-TDT PR 3:
 *   - model_fit Parakeet FP16+FP32 footprint & single-device-only placement
 *   - CinderServer /v1/audio/transcriptions (json, text, srt, vtt, verbose_json,
 *     timestamp_granularities[]=segment, stream=true SSE)
 *   - /v1/audio/translations rejected with HTTP 400 for Parakeet TDT checkpoints
 *   - /v1/models ("architecture": "parakeet", "task": "audio_transcription", "audio": true),
 *     /v1/status, /api/tags, /api/ps, /api/show ("general.architecture": "parakeet",
 *     "capabilities": ["audio_transcription"]), /metrics cinder_serve_audio_requests_total,
 *     and dormancy/wake lifecycle
 *   - CinderRouterServer role="stt" forwarding & `cinder transcribe` CLI compatibility
 */
#include "modalities/audio/audio_decode.h"
#include "cli/cinder_device_pool.h"
#include "cli/cinder_router.h"
#include "cli/cinder_router_config.h"
#include "cli/cinder_transcribe.h"
#include "base/http_multipart.h"
#include "base/json.h"
#include "fit/model_fit.h"
#include "core/parakeet_config.h"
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
		std::string tmpl = std::string("/tmp/cinder_pk_srv_") + tag + "_XXXXXX";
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

SafetensorsEntry make_f32_tensor(const std::string &name, std::vector<uint64_t> shape,
                                 const std::vector<float> &vals)
{
	SafetensorsEntry e;
	e.name = name;
	e.dtype = "F32";
	e.shape = std::move(shape);
	e.bytes.resize(vals.size() * sizeof(float));
	if (!vals.empty())
		std::memcpy(e.bytes.data(), vals.data(), e.bytes.size());
	return e;
}

/*
 * Synthesize a tiny Parakeet FastConformer-TDT checkpoint whose prediction LSTM +
 * joint network deterministically emits "hello world" (tokens 1, 2) on frames 0, 1
 * and blank (4) with duration=1 thereafter.
 */
void write_tiny_parakeet_checkpoint(const fs::path &dir)
{
	constexpr uint32_t kFeatIn = 32u;
	constexpr uint32_t kC = 4u;
	constexpr uint32_t kD = 8u;
	constexpr uint32_t kHeads = 2u;
	constexpr uint32_t kLayers = 1u;
	constexpr uint32_t kConvK = 5u;
	constexpr uint32_t kVocab = 4u; /* 0:<unk>, 1:▁hello, 2:▁world, 3:. ; blank=4 */
	constexpr uint32_t kPh = 4u;
	constexpr uint32_t kPredLayers = 1u;
	constexpr uint32_t kJh = 4u;
	constexpr uint32_t kDff = kD * 4u;
	constexpr uint32_t kSubFreq = (((kFeatIn + 1u) / 2u + 1u) / 2u + 1u) / 2u;
	constexpr uint32_t kSubIn = kC * kSubFreq;
	constexpr uint32_t kJout = kVocab + 1u + 5u; /* vocab + blank + 5 durations */

	const std::string cfg_json = R"({
		"target": "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel",
		"sample_rate": 16000,
		"preprocessor": {
			"sample_rate": 16000,
			"normalize": "per_feature",
			"window_size": 0.025,
			"window_stride": 0.01,
			"window": "hann",
			"features": 32,
			"n_fft": 512,
			"log": true,
			"preemph": 0.97,
			"log_zero_guard_value": 5.9604645e-8
		},
		"encoder": {
			"feat_in": 32,
			"n_layers": 1,
			"d_model": 8,
			"n_heads": 2,
			"ff_expansion_factor": 4,
			"subsampling": "dw_striding",
			"subsampling_factor": 8,
			"subsampling_conv_channels": 4,
			"conv_kernel_size": 5,
			"conv_norm_type": "batch_norm",
			"self_attention_model": "rel_pos",
			"pos_emb_max_len": 128,
			"use_bias": false,
			"xscaling": false
		},
		"decoder": {
			"vocab_size": 4,
			"blank_as_pad": true,
			"prednet": {
				"pred_hidden": 4,
				"pred_rnn_layers": 1
			}
		},
		"joint": {
			"num_classes": 4,
			"num_extra_outputs": 5,
			"vocabulary": ["<unk>", "\u2581hello", "\u2581world", "."],
			"jointnet": {
				"joint_hidden": 4,
				"encoder_hidden": 8,
				"pred_hidden": 4,
				"activation": "relu"
			}
		},
		"decoding": {
			"durations": [0, 1, 2, 3, 4]
		}
	})";
	write_text_file(dir / "config.json", cfg_json);

	std::vector<SafetensorsEntry> entries;
	auto add_zero = [&](const std::string &name, std::vector<uint64_t> shape) {
		size_t n = 1u;
		for (uint64_t s : shape)
			n *= static_cast<size_t>(s);
		entries.push_back(
			make_f32_tensor(name, std::move(shape), std::vector<float>(n, 0.0f)));
	};
	auto add_ones = [&](const std::string &name, uint32_t n) {
		entries.push_back(make_f32_tensor(name, {n}, std::vector<float>(n, 1.0f)));
	};

	/* MLX channels-last subsampling convolutions */
	auto add_conv2d = [&](const std::string &name, uint32_t out_ch, uint32_t in_ch, uint32_t kh,
	                      uint32_t kw) {
		add_zero(name + ".weight", {out_ch, kh, kw, in_ch});
		add_zero(name + ".bias", {out_ch});
	};
	add_conv2d("encoder.pre_encode.conv.0", kC, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.2", kC, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.3", kC, kC, 1u, 1u);
	add_conv2d("encoder.pre_encode.conv.5", kC, 1u, 3u, 3u);
	add_conv2d("encoder.pre_encode.conv.6", kC, kC, 1u, 1u);
	add_zero("encoder.pre_encode.out.weight", {kD, kSubIn});
	add_zero("encoder.pre_encode.out.bias", {kD});

	for (uint32_t l = 0u; l < kLayers; ++l) {
		const std::string p = "encoder.layers." + std::to_string(l) + ".";
		auto add_ln = [&](const std::string &sub) {
			add_ones(p + sub + ".weight", kD);
			add_zero(p + sub + ".bias", {kD});
		};
		add_ln("norm_feed_forward1");
		add_zero(p + "feed_forward1.linear1.weight", {kDff, kD});
		add_zero(p + "feed_forward1.linear2.weight", {kD, kDff});
		add_ln("norm_self_att");
		add_zero(p + "self_attn.linear_q.weight", {kD, kD});
		add_zero(p + "self_attn.linear_k.weight", {kD, kD});
		add_zero(p + "self_attn.linear_v.weight", {kD, kD});
		add_zero(p + "self_attn.linear_pos.weight", {kD, kD});
		add_zero(p + "self_attn.linear_out.weight", {kD, kD});
		add_zero(p + "self_attn.pos_bias_u", {kHeads, kD / kHeads});
		add_zero(p + "self_attn.pos_bias_v", {kHeads, kD / kHeads});
		add_ln("norm_conv");
		add_zero(p + "conv.pointwise_conv1.weight", {2u * kD, 1u, kD});
		add_zero(p + "conv.depthwise_conv.weight", {kD, kConvK, 1u});
		add_zero(p + "conv.pointwise_conv2.weight", {kD, 1u, kD});
		add_ones(p + "conv.batch_norm.weight", kD);
		add_zero(p + "conv.batch_norm.bias", {kD});
		add_zero(p + "conv.batch_norm.running_mean", {kD});
		add_ones(p + "conv.batch_norm.running_var", kD);
		add_ln("norm_feed_forward2");
		add_zero(p + "feed_forward2.linear1.weight", {kDff, kD});
		add_zero(p + "feed_forward2.linear2.weight", {kD, kDff});
		add_ln("norm_out");
	}

	/*
	 * Deterministic prediction LSTM:
	 *   embed[tok 1] = [10, 0, 0, 0], embed[tok 2] = [0, 10, 0, 0], embed[blank=4] = 0
	 *   i/o gates biased to +10 (~1), f gate biased to -10 (~0), g = 2*x -> h ~ tanh(tanh(2*x)).
	 */
	std::vector<float> emb(static_cast<size_t>(kVocab + 1u) * kPh, 0.0f);
	emb[1u * kPh + 0u] = 10.0f;
	emb[2u * kPh + 1u] = 10.0f;
	emb[3u * kPh + 2u] = 10.0f;
	entries.push_back(
		make_f32_tensor("decoder.prediction.embed.weight", {kVocab + 1u, kPh}, emb));

	std::vector<float> wx(static_cast<size_t>(4u * kPh) * kPh, 0.0f);
	std::vector<float> lstm_b(4u * kPh, 0.0f);
	for (uint32_t j = 0u; j < kPh; ++j) {
		lstm_b[0u * kPh + j] = 10.0f;  /* i */
		lstm_b[1u * kPh + j] = -10.0f; /* f (reset cell each step) */
		lstm_b[3u * kPh + j] = 10.0f;  /* o */
		wx[static_cast<size_t>(2u * kPh + j) * kPh + j] = 2.0f; /* g = 2*x */
	}
	for (uint32_t l = 0u; l < kPredLayers; ++l) {
		const std::string p = "decoder.prediction.dec_rnn.lstm." + std::to_string(l) + ".";
		entries.push_back(make_f32_tensor(p + "Wx", {4u * kPh, kPh}, wx));
		add_zero(p + "Wh", {4u * kPh, kPh});
		entries.push_back(make_f32_tensor(p + "bias", {4u * kPh}, lstm_b));
	}

	/* Joint network */
	add_zero("joint.enc.weight", {kJh, kD});
	add_zero("joint.enc.bias", {kJh});
	std::vector<float> jpred_w(static_cast<size_t>(kJh) * kPh, 0.0f);
	for (uint32_t j = 0u; j < kJh; ++j)
		jpred_w[static_cast<size_t>(j) * kPh + j] = 1.0f;
	entries.push_back(make_f32_tensor("joint.pred.weight", {kJh, kPh}, jpred_w));
	entries.push_back(make_f32_tensor("joint.pred.bias", {kJh}, {0.0f, 0.0f, 0.0f, 1.0f}));

	/*
	 * After ReLU(joint_pred):
	 *   SOS (blank):     [0, 0, 0, 1]     -> tok 1 ("▁hello") wins (score 2 vs blank 1)
	 *   After tok 1:     [0.76, 0, 0, 1]  -> tok 2 ("▁world") wins (score +7.6 vs tok1 -5.6)
	 *   After tok 2:     [0, 0.76, 0, 1]  -> blank (4) wins (score 8.6 vs tok1 2.0)
	 *   Duration index 1 (dur=1) always wins via column 3.
	 */
	std::vector<float> jw(static_cast<size_t>(kJout) * kJh, 0.0f);
	jw[1u * kJh + 0u] = -10.0f;
	jw[2u * kJh + 0u] = 10.0f;
	jw[4u * kJh + 1u] = 10.0f;
	jw[1u * kJh + 3u] = 2.0f;
	jw[4u * kJh + 3u] = 1.0f;
	jw[(kVocab + 1u + 1u) * kJh + 3u] = 5.0f; /* dur = 1 */
	entries.push_back(make_f32_tensor("joint.joint_net.2.weight", {kJout, kJh}, jw));
	add_zero("joint.joint_net.2.bias", {kJout});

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

void test_parakeet_model_fit(const fs::path &ckpt_dir)
{
	ModelFootprint fp{};
	std::string err;
	REQUIRE(inspect_model_footprint(ckpt_dir.string(), KvCacheType::F16, KvCacheType::F16, fp,
	                                &err) == 0);
	CHECK(fp.arch == ArchKind::Parakeet);
	CHECK(fp.task == ModelTask::SpeechToText);
	CHECK(fp.total_weight_bytes > 0u);
	CHECK(fp.kv_bytes_per_token == 0u);
	CHECK(fp.recurrent_state_per_slot == 0u);
	CHECK(fp.runtime_overhead_bytes > 128ull * 1024ull * 1024ull);
	CHECK(fp.max_model_context == 128u);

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
	/* Dual-GPU / split / speculative / PD modes rejected cleanly */
	for (FitExecMode m :
	     {FitExecMode::LayerSplit, FitExecMode::ExpertSplit, FitExecMode::Speculative,
	      FitExecMode::PrefillDecode, FitExecMode::PrefillAccel}) {
		FitRequest req{};
		req.mode_explicit = true;
		req.explicit_mode = m;
		const FitPlan p = plan_model_fit(fp, hw, req);
		CHECK(!p.fits);
		CHECK(p.reason.find("Parakeet") != std::string::npos);
	}
	/* Auto never chooses a dual-GPU split even when model exceeds each GPU individually */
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

void test_parakeet_server_and_cli(const fs::path &ckpt_dir)
{
	/* Reject unsupported dual-GPU mode cleanly at CinderServer startup */
	{
		ServerOptions bad_opts{};
		bad_opts.host = "127.0.0.1";
		bad_opts.port = 0u;
		bad_opts.model_alias = "parakeet-tiny";
		bad_opts.engine.model_path = ckpt_dir.string();
		bad_opts.engine.mode = ExecMode::LayerSplit;
		bad_opts.engine.auto_mode = false;
		CinderServer bad_srv;
		std::string berr;
		if (bad_srv.start(bad_opts, &berr) == 0) {
			CHECK(bad_srv.wait_ready(15000u, &berr) != 0);
			CHECK(berr.find("Parakeet") != std::string::npos);
			bad_srv.stop();
		}
	}

	ServerOptions sopts{};
	sopts.host = "127.0.0.1";
	sopts.port = 0u;
	sopts.model_alias = "parakeet-tdt-tiny";
	sopts.api_key = "test-pk-token";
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

	/* 1. /v1/models, /v1/status, /api/tags, /api/ps, and /api/show metadata */
	{
		const auto r = http_request(port, "GET", "/v1/models", "", "", "test-pk-token");
		CHECK(r.status == 200);
		JsonValue j;
		CHECK(json_parse(r.body, j) == 0);
		REQUIRE(j.find("data") && j["data"].is_array() && !j["data"].as_array().empty());
		const JsonValue &m0 = j["data"].as_array()[0];
		CHECK(m0.find("architecture") &&
		      m0.find("architecture")->as_string() == "parakeet");
		CHECK(m0.find("task") && m0.find("task")->as_string() == "audio_transcription");
		CHECK(m0.find("audio") && m0.find("audio")->as_bool(false));
		CHECK(m0.find("context_length") && m0.find("context_length")->as_int() == 128);
	}
	{
		const auto r = http_request(port, "GET", "/v1/status", "", "", "test-pk-token");
		CHECK(r.status == 200);
		CHECK(r.body.find("\"audio\":true") != std::string::npos);
	}
	{
		const auto tags = http_request(port, "GET", "/api/tags", "", "", "test-pk-token");
		CHECK(tags.status == 200);
		JsonValue tj;
		CHECK(json_parse(tags.body, tj) == 0);
		REQUIRE(tj.find("models") && tj["models"].is_array() &&
		        !tj["models"].as_array().empty());
		const JsonValue *td0 = tj["models"].as_array()[0].find("details");
		CHECK(td0 && td0->find("family") && td0->find("family")->as_string() == "parakeet");

		const auto ps = http_request(port, "GET", "/api/ps", "", "", "test-pk-token");
		CHECK(ps.status == 200);
		JsonValue pj;
		CHECK(json_parse(ps.body, pj) == 0);
		REQUIRE(pj.find("models") && pj["models"].is_array() &&
		        !pj["models"].as_array().empty());
		CHECK(pj["models"].as_array()[0].find("context_length") &&
		      pj["models"].as_array()[0].find("context_length")->as_int() == 128);

		const auto show = http_request(port, "POST", "/api/show", "application/json",
		                               R"({"model":"parakeet-tdt-tiny"})", "test-pk-token");
		CHECK(show.status == 200);
		JsonValue sj;
		CHECK(json_parse(show.body, sj) == 0);
		const JsonValue *mi = sj.find("model_info");
		REQUIRE(mi && mi->is_object());
		CHECK(mi->find("general.architecture") &&
		      mi->find("general.architecture")->as_string() == "parakeet");
		CHECK(mi->find("parakeet.block_count") &&
		      mi->find("parakeet.block_count")->as_int() == 1);
		CHECK(mi->find("parakeet.embedding_length") &&
		      mi->find("parakeet.embedding_length")->as_int() == 8);
		CHECK(mi->find("parakeet.attention.head_count") &&
		      mi->find("parakeet.attention.head_count")->as_int() == 2);
		const JsonValue *caps = sj.find("capabilities");
		REQUIRE(caps && caps->is_array());
		bool has_audio_trans = false;
		for (const auto &c : caps->as_array()) {
			if (c.is_string() && c.as_string() == "audio_transcription")
				has_audio_trans = true;
		}
		CHECK(has_audio_trans);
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

	/* 2. All 5 response formats + segment granularity on /v1/audio/transcriptions */
	for (const char *fmt : {"json", "text", "srt", "vtt", "verbose_json"}) {
		TranscribeCliOptions topts{};
		topts.model = "parakeet-tdt-tiny";
		topts.format = fmt;
		const auto r = post_audio(port, "/v1/audio/transcriptions", topts, wav,
		                          "test-pk-token", "timestamp_granularities[]", "segment");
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

	/* 3. /v1/audio/translations rejected with HTTP 400 for Parakeet */
	{
		TranscribeCliOptions topts{};
		topts.model = "parakeet-tdt-tiny";
		topts.format = "json";
		topts.translate = true;
		const auto r =
			post_audio(port, "/v1/audio/translations", topts, wav, "test-pk-token");
		CHECK(r.status == 400);
		CHECK(r.body.find("Parakeet") != std::string::npos);
		CHECK(r.body.find("/v1/audio/transcriptions") != std::string::npos);
	}

	/* 4. SSE streaming */
	{
		TranscribeCliOptions topts{};
		topts.model = "parakeet-tdt-tiny";
		topts.format = "json";
		topts.stream = true;
		const auto r =
			post_audio(port, "/v1/audio/transcriptions", topts, wav, "test-pk-token");
		CHECK(r.status == 200);
		CHECK(r.headers.find("text/event-stream") != std::string::npos);
		CHECK(r.body.find("event: transcript.text.delta") != std::string::npos);
		CHECK(r.body.find("event: transcript.text.done") != std::string::npos);
		CHECK(r.body.find("hello world") != std::string::npos);
	}

	/* 5. Prometheus metrics counter (5 formats + 1 stream = 6 completed audio jobs) */
	{
		const auto r = http_request(port, "GET", "/metrics", "", "", "test-pk-token");
		CHECK(r.status == 200);
		CHECK(r.body.find("cinder_serve_audio_requests_total 6") != std::string::npos);
	}

	/* 6. Dormancy + automatic wake on next transcription, and translations still 400 after wake */
	{
		const auto rel = http_request(port, "POST", "/v1/memory/release",
		                              "application/json", "{}", "test-pk-token");
		CHECK(rel.status == 200);
		const auto h = http_request(port, "GET", "/health", "", "", "");
		CHECK(h.status == 200);
		CHECK(h.body.find("\"dormant\"") != std::string::npos);

		TranscribeCliOptions topts{};
		topts.model = "parakeet-tdt-tiny";
		topts.format = "json";
		const auto r =
			post_audio(port, "/v1/audio/transcriptions", topts, wav, "test-pk-token");
		CHECK(r.status == 200);
		CHECK(r.body.find("hello world") != std::string::npos);

		/* /api/show still returns parakeet metadata after wake */
		const auto show = http_request(port, "POST", "/api/show", "application/json",
		                               R"({"model":"parakeet-tdt-tiny"})", "test-pk-token");
		CHECK(show.status == 200);
		CHECK(show.body.find("\"parakeet\"") != std::string::npos);
	}

	/* 7. Cross-task rejections on Parakeet STT server */
	{
		for (const char *ep :
		     {"/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/rerank",
		      "/v1/messages", "/v1/responses", "/api/chat"}) {
			const auto r = http_request(port, "POST", ep, "application/json", "{}",
			                            "test-pk-token");
			CHECK(r.status == 400);
		}
	}

	/* 8. `cinder transcribe` CLI compatibility against live Parakeet server (JSON + SSE) */
	{
		TempDir ctd("cli_out");
		const fs::path wav_path = ctd.path / "clip.wav";
		write_text_file(wav_path, wav);
		const std::string base_url = "http://127.0.0.1:" + std::to_string(port);

		const fs::path out_json = ctd.path / "out.json";
		CHECK(cmd_transcribe(InstallPaths{},
		                     {wav_path.string(), "--server", base_url, "--api-key",
		                      "test-pk-token", "--model", "parakeet-tdt-tiny", "--format",
		                      "json", "--output", out_json.string()}) == 0);
		{
			std::ifstream ifs(out_json);
			std::string content((std::istreambuf_iterator<char>(ifs)),
			                    std::istreambuf_iterator<char>());
			JsonValue j;
			CHECK(json_parse(content, j) == 0);
			CHECK(j["text"].as_string() == "hello world");
		}

		const fs::path out_sse = ctd.path / "out_sse.txt";
		CHECK(cmd_transcribe(InstallPaths{},
		                     {wav_path.string(), "--server", base_url, "--api-key",
		                      "test-pk-token", "--model", "parakeet-tdt-tiny", "--stream",
		                      "--output", out_sse.string()}) == 0);
		{
			std::ifstream ifs(out_sse);
			std::string content((std::istreambuf_iterator<char>(ifs)),
			                    std::istreambuf_iterator<char>());
			CHECK(content.find("hello world") != std::string::npos);
		}

		/* `--translate` against Parakeet server returns non-zero cleanly */
		CHECK(cmd_transcribe(InstallPaths{}, {wav_path.string(), "--server", base_url,
		                                      "--api-key", "test-pk-token", "--model",
		                                      "parakeet-tdt-tiny", "--translate"}) == 1);
	}

	/* 9. Router forwarding (role = "stt") to a Parakeet child server */
	{
		TempDir rtd("router_toml");
		const std::string toml = "[router]\n"
		                         "discover_cache = false\n\n"
		                         "[[models]]\n"
		                         "id = \"parakeet-tdt-tiny\"\n"
		                         "model = \"" +
		                         ckpt_dir.string() +
		                         "\"\n"
		                         "role = \"stt\"\n"
		                         "mode = \"single-cpu\"\n";
		const fs::path toml_path = rtd.path / "router.toml";
		write_text_file(toml_path, toml);

		RouterConfig rcfg{};
		std::string rerr;
		REQUIRE(load_router_config(toml_path.string(), "", false, rcfg, &rerr) == 0);
		REQUIRE(rcfg.models.size() == 1u);
		CHECK(rcfg.models[0].role == RouterModelRole::Stt);

		ServerOptions child_opts = sopts;
		child_opts.api_key.clear();
		CinderServer child_srv;
		REQUIRE(child_srv.start(child_opts, &err) == 0);
		REQUIRE(child_srv.wait_ready(15000u, &err) == 0);
		const uint16_t child_port = child_srv.bound_port();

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
		ops.spawn_and_wait_ready = [child_port](const RouterModelConfig &, const FitPlan &,
		                                        const std::string &, uint16_t &out_port,
		                                        pid_t &out_pid, std::string &) -> int {
			out_port = child_port;
			out_pid = 4243;
			return 0;
		};
		ops.stop_and_reap = [](pid_t) {};
		ops.is_alive = [](pid_t) { return true; };

		RouterServerOptions rsopts{};
		rsopts.config = rcfg;
		rsopts.config.port = 0u;
		CinderRouterServer router(InstallPaths{}, rsopts, ops);
		REQUIRE(router.start(&rerr) == 0);
		const uint16_t rport = router.bound_port();
		REQUIRE(rport > 0u);

		{
			TranscribeCliOptions topts{};
			topts.model = "parakeet-tdt-tiny";
			topts.format = "json";
			const auto r =
				post_audio(rport, "/v1/audio/transcriptions", topts, wav, "");
			CHECK(r.status == 200);
			CHECK(r.body.find("hello world") != std::string::npos);
		}
		{
			TranscribeCliOptions topts{};
			topts.model = "parakeet-tdt-tiny";
			topts.format = "json";
			topts.translate = true;
			const auto r = post_audio(rport, "/v1/audio/translations", topts, wav, "");
			CHECK(r.status == 400);
		}

		router.stop();
		child_srv.stop();
	}

	srv.stop();
}

} /* namespace */

int main()
{
	TempDir td("parakeet");
	write_tiny_parakeet_checkpoint(td.path);

	test_parakeet_model_fit(td.path);
	test_parakeet_server_and_cli(td.path);

	if (g_fails == 0) {
		std::printf("PASS test_engine_parakeet_server (all checks passed)\n");
		return 0;
	}
	std::fprintf(stderr, "FAIL test_engine_parakeet_server (%d failures)\n", g_fails);
	return 1;
}
