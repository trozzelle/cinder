/*
 * Cinder: tests/server/test_engine_server_webui.cpp
 *
 * ASan/UBSan HTTP integration tests for embedded Web UI serving on CinderServer:
 *   - Unauthenticated static Web UI serving (GET /, hashed assets with gzip, SPA fallback)
 *     before --api-key verification while API endpoints remain strictly 401-gated.
 *   - Host UMA telemetry (`hardware.*`) and per-model placement (`cinder.placement`) in
 *     GET /v1/status.
 *   - `--no-ui` (`ServerOptions::no_ui = true`) disables static UI serving (returns 404).
 */

#include "base/json.h"
#include "harness/mini_gguf.h"
#include "server/server.h"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netinet/in.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
	do {                                                                                       \
		if (!(cond)) {                                                                     \
			std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
			g_failures++;                                                              \
		}                                                                                  \
	} while (0)

struct TempDir {
	std::string path;

	TempDir()
	{
		char tmpl[] = "/tmp/cinder_srv_webui_XXXXXX";
		char *made = ::mkdtemp(tmpl);
		CHECK(made != nullptr, "mkdtemp failed");
		if (made) {
			char *real = ::realpath(made, nullptr);
			path = real ? std::string(real) : std::string(made);
			std::free(real);
		}
	}

	~TempDir()
	{
		if (path.rfind("/tmp/cinder_srv_webui_", 0u) == 0u ||
		    path.rfind("/private/tmp/cinder_srv_webui_", 0u) == 0u) {
			const std::string cmd = "rm -rf '" + path + "'";
			const int rc = std::system(cmd.c_str());
			(void)rc;
		}
	}

	std::string at(const std::string &rel) const
	{
		return path + "/" + rel;
	}
};

void write_bytes(const std::string &path, const std::string &bytes)
{
	const size_t slash = path.find_last_of('/');
	if (slash != std::string::npos) {
		std::string cur;
		const std::string dir = path.substr(0u, slash);
		for (size_t i = 0u; i < dir.size(); ++i) {
			cur.push_back(dir[i]);
			if (dir[i] == '/' || i + 1u == dir.size()) {
				if (cur != "/")
					(void)::mkdir(cur.c_str(), 0755);
			}
		}
	}
	const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	CHECK(fd >= 0, "open write_bytes failed");
	if (fd < 0)
		return;
	size_t off = 0u;
	while (off < bytes.size()) {
		const ssize_t n = ::write(fd, bytes.data() + off, bytes.size() - off);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}
	::close(fd);
}

std::vector<float> rvec(std::mt19937 &rng, size_t n, float scale)
{
	std::uniform_real_distribution<float> dist(-scale, scale);
	std::vector<float> out(n);
	for (size_t i = 0u; i < n; ++i)
		out[i] = dist(rng);
	return out;
}

std::string write_test_gguf(const std::string &path)
{
	std::mt19937 rng(777u);
	constexpr uint32_t V = 64u, D = 32u, NH = 2u, NKV = 1u, HD = 16u, DFF = 64u, NL = 2u;
	cinder::test_synth::MiniGgufWriter w;
	w.add_str("general.architecture", "llama");
	w.add_str("tokenizer.ggml.model", "gpt2");
	w.add_u32("llama.vocab_size", V);
	w.add_u32("llama.context_length", 256u);
	w.add_u32("llama.embedding_length", D);
	w.add_u32("llama.block_count", NL);
	w.add_u32("llama.feed_forward_length", DFF);
	w.add_u32("llama.attention.head_count", NH);
	w.add_u32("llama.attention.head_count_kv", NKV);
	w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6f);
	w.add_f32("llama.rope.freq_base", 10000.0f);
	w.add_u32("llama.rope.dimension_count", HD);

	std::vector<std::string> vocab(V);
	vocab[0] = "<unk>";
	vocab[1] = "</s>";
	vocab[2] = "<s>";
	vocab[3] = " ";
	vocab[4] = "\n";
	for (uint32_t i = 5u; i < V; ++i)
		vocab[i] = std::string(1u, static_cast<char>('a' + (i - 5u) % 26u));
	w.add_str_arr("tokenizer.ggml.tokens", vocab);
	w.add_u32("tokenizer.ggml.bos_token_id", 2u);
	w.add_u32("tokenizer.ggml.eos_token_id", 1u);

	w.add_f32_tensor("token_embd.weight", {D, V}, rvec(rng, V * D, 0.05f));
	w.add_f32_tensor("output_norm.weight", {D}, std::vector<float>(D, 1.0f));
	w.add_f32_tensor("output.weight", {D, V}, rvec(rng, V * D, 0.05f));
	const float s = 0.02f;
	for (uint32_t l = 0u; l < NL; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		w.add_f32_tensor(p + "attn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "ffn_norm.weight", {D}, std::vector<float>(D, 1.0f));
		w.add_f32_tensor(p + "attn_q.weight", {D, NH * HD}, rvec(rng, D * NH * HD, s));
		w.add_f32_tensor(p + "attn_k.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_v.weight", {D, NKV * HD}, rvec(rng, D * NKV * HD, s));
		w.add_f32_tensor(p + "attn_output.weight", {NH * HD, D}, rvec(rng, NH * HD * D, s));
		w.add_f32_tensor(p + "ffn_gate.weight", {D, DFF}, rvec(rng, D * DFF, s));
		w.add_f32_tensor(p + "ffn_up.weight", {D, DFF}, rvec(rng, D * DFF, s));
		w.add_f32_tensor(p + "ffn_down.weight", {DFF, D}, rvec(rng, DFF * D, s));
	}
	CHECK(w.write(path), "MiniGgufWriter write failed");
	return path;
}

struct HttpRes {
	int status = 0;
	std::string headers;
	std::string body;
};

HttpRes http_call(uint16_t port, const std::string &method, const std::string &target,
                  const std::string &extra_headers = "")
{
	HttpRes res;
	const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0)
		return res;
	sockaddr_in sa{};
	sa.sin_family = AF_INET;
	sa.sin_port = htons(port);
	::inet_pton(AF_INET, "127.0.0.1", &sa.sin_addr);
	if (::connect(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
		::close(fd);
		return res;
	}
	std::ostringstream req;
	req << method << " " << target << " HTTP/1.1\r\n"
	    << "Host: 127.0.0.1:" << port << "\r\n"
	    << extra_headers << "Connection: close\r\n\r\n";
	const std::string wire = req.str();
	size_t off = 0u;
	while (off < wire.size()) {
		const ssize_t n = ::send(fd, wire.data() + off, wire.size() - off, 0);
		if (n <= 0)
			break;
		off += static_cast<size_t>(n);
	}
	std::string raw;
	char buf[4096];
	for (;;) {
		const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n <= 0)
			break;
		raw.append(buf, static_cast<size_t>(n));
	}
	::close(fd);

	const size_t hdr_end = raw.find("\r\n\r\n");
	if (hdr_end == std::string::npos)
		return res;
	res.headers = raw.substr(0u, hdr_end);
	const size_t sp1 = res.headers.find(' ');
	if (sp1 != std::string::npos)
		res.status = std::atoi(res.headers.c_str() + sp1 + 1u);
	res.body = raw.substr(hdr_end + 4u);
	return res;
}

void run_webui_and_status_tests(const std::string &gguf)
{
	TempDir tmp;
	const std::string ui_dir = tmp.at("ui");
	const std::string html = "<!doctype html><html><body>Cinder Server UI</body></html>";
	const std::string html_gz = "\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"
				    "gz-html";
	const std::string js_raw = "export const x = 1;";
	const std::string js_gz = "\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"
				  "gz-js";
	write_bytes(ui_dir + "/index.html", html);
	write_bytes(ui_dir + "/index.html.gz", html_gz);
	write_bytes(ui_dir + "/assets/app-123.js", js_raw);
	write_bytes(ui_dir + "/assets/app-123.js.gz", js_gz);

	/* 1. ui_dir + api_key: static UI unauthenticated, API strictly gated, telemetry enriched */
	{
		cinder::ServerOptions sopts;
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "webui-test-model";
		sopts.api_key = "secret-key";
		sopts.ui_dir = ui_dir;
		sopts.engine.model_path = gguf;
		sopts.engine.mode = cinder::ExecMode::SingleCpu;
		sopts.engine.context_len = 256u;
		sopts.engine.max_batch_size = 2u;

		cinder::CinderServer srv;
		std::string err;
		CHECK(srv.start(sopts, &err) == 0, ("srv.start failed: " + err).c_str());
		CHECK(srv.wait_ready(30000u, &err) == 0, ("srv.wait_ready failed: " + err).c_str());
		const uint16_t port = srv.bound_port();

		const HttpRes r_root = http_call(port, "GET", "/");
		CHECK(r_root.status == 200, "GET / without auth must return 200");
		CHECK(r_root.headers.find("Content-Type: text/html; charset=utf-8") !=
		              std::string::npos,
		      "GET / must return text/html");
		CHECK(r_root.headers.find("Content-Security-Policy:") != std::string::npos,
		      "GET / must include CSP");
		CHECK(r_root.body == html, "GET / body must match index.html");

		const HttpRes r_js =
			http_call(port, "GET", "/assets/app-123.js", "Accept-Encoding: gzip\r\n");
		CHECK(r_js.status == 200, "GET /assets/app-123.js without auth must return 200");
		CHECK(r_js.headers.find("Content-Encoding: gzip") != std::string::npos,
		      "GET /assets/app-123.js must serve gzip");
		CHECK(r_js.headers.find("Cache-Control: public, max-age=31536000, immutable") !=
		              std::string::npos,
		      "GET /assets/app-123.js must be immutable");
		CHECK(r_js.body == js_gz, "GET /assets/app-123.js body must match .gz");

		const HttpRes r_spa = http_call(port, "GET", "/monitor");
		CHECK(r_spa.status == 200 && r_spa.body == html,
		      "GET /monitor without auth must fall back to index.html");

		const HttpRes r_unauth_status = http_call(port, "GET", "/v1/status");
		CHECK(r_unauth_status.status == 401,
		      "GET /v1/status without Authorization must still return 401");

		const HttpRes r_status = http_call(port, "GET", "/v1/status",
		                                   "Authorization: Bearer secret-key\r\n");
		CHECK(r_status.status == 200, "GET /v1/status with Bearer must return 200");
		cinder::JsonValue sj;
		CHECK(cinder::json_parse(r_status.body, sj) == 0 && sj.is_object(),
		      "GET /v1/status must return valid JSON");
		CHECK(sj["hardware"].is_object() &&
		              sj["hardware"]["uma_total_bytes"].as_int() > 0 &&
		              sj["hardware"]["metal_wired_limit_bytes"].as_int() > 0,
		      "GET /v1/status must include hardware UMA telemetry");
		CHECK(sj["data"].is_array() && !sj["data"].as_array().empty(),
		      "GET /v1/status must include data[0]");
		cinder::JsonValue &pl = sj["data"].as_array()[0u]["cinder"]["placement"];
		CHECK(pl.is_object() && pl["n_layers"].as_int() == 2 &&
		              pl["split_layer"].is_int() && pl["first_gpu"].as_string() == "cpu" &&
		              pl["second_gpu"].as_string() == "cpu",
		      "GET /v1/status SingleCpu server must report cpu/cpu placement");

		srv.stop();
	}

	/* 2. no_ui = true disables static UI serving */
	{
		cinder::ServerOptions sopts;
		sopts.host = "127.0.0.1";
		sopts.port = 0u;
		sopts.model_alias = "webui-disabled";
		sopts.ui_dir = ui_dir;
		sopts.no_ui = true;
		sopts.engine.model_path = gguf;
		sopts.engine.mode = cinder::ExecMode::SingleCpu;
		sopts.engine.context_len = 256u;

		cinder::CinderServer srv;
		std::string err;
		CHECK(srv.start(sopts, &err) == 0, ("srv.start (no_ui) failed: " + err).c_str());
		CHECK(srv.wait_ready(30000u, &err) == 0,
		      ("srv.wait_ready (no_ui) failed: " + err).c_str());

		const HttpRes r_root = http_call(srv.bound_port(), "GET", "/");
		CHECK(r_root.status == 404, "GET / with no_ui=true must return 404");
		CHECK(r_root.body.find("<!doctype") == std::string::npos,
		      "GET / with no_ui=true must not serve HTML");

		srv.stop();
	}
}

} /* namespace */

int main()
{
	::unsetenv("CINDER_UI_DIR");
	::unsetenv("CINDER_NO_UI");

	{
		cinder::EngineOptions eo;
		eo.first_gpu = cinder::GpuChoice::Hip;
		eo.second_gpu = cinder::GpuChoice::Metal;
		eo.prefill_gpu = cinder::GpuChoice::Metal;
		eo.decode_gpu = cinder::GpuChoice::Cpu;
		eo.target_gpu = cinder::GpuChoice::Metal;
		eo.draft_gpu = cinder::GpuChoice::Hip;

		eo.mode = cinder::ExecMode::SingleCpu;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Cpu, cinder::GpuChoice::Cpu}),
		      "SingleCpu placement must be cpu/cpu");
		eo.mode = cinder::ExecMode::SingleMetal;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Metal, cinder::GpuChoice::Metal}),
		      "SingleMetal placement must be metal/metal");
		eo.mode = cinder::ExecMode::SingleHip;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Hip, cinder::GpuChoice::Hip}),
		      "SingleHip placement must be hip/hip");
		eo.mode = cinder::ExecMode::SingleCuda;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Cuda, cinder::GpuChoice::Cuda}),
		      "SingleCuda placement must be cuda/cuda");
		eo.mode = cinder::ExecMode::LayerSplit;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Hip, cinder::GpuChoice::Metal}),
		      "LayerSplit placement must use first_gpu/second_gpu");
		eo.mode = cinder::ExecMode::ExpertSplit;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Hip, cinder::GpuChoice::Metal}),
		      "ExpertSplit placement must use first_gpu/second_gpu");
		eo.mode = cinder::ExecMode::PrefillDecode;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Metal, cinder::GpuChoice::Cpu}),
		      "PrefillDecode placement must use prefill_gpu/decode_gpu");
		eo.mode = cinder::ExecMode::PrefillAccel;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Metal, cinder::GpuChoice::Cpu}),
		      "PrefillAccel placement must use prefill_gpu/decode_gpu");
		eo.mode = cinder::ExecMode::Speculative;
		CHECK((cinder::resolve_status_placement_gpus(eo) ==
		       std::pair{cinder::GpuChoice::Metal, cinder::GpuChoice::Hip}),
		      "Speculative placement must use target_gpu/draft_gpu");
	}

	TempDir gguf_dir;
	const std::string gguf = write_test_gguf(gguf_dir.at("mini.gguf"));
	run_webui_and_status_tests(gguf);

	if (g_failures > 0) {
		std::fprintf(stderr, "test_engine_server: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("[PASS] test_engine_server: unauthenticated Web UI serving, auth isolation, "
	            "--no-ui, UMA hardware & placement telemetry\n");
	return 0;
}
