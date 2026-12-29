/*
 * Cinder CLI unit tests: tests/test_cinder_scope_cli.cpp
 *
 * Offline, zero-GPU verification of `cinder scope` argument parsing,
 * loopback URL validation, status JSON assembly, and loopback HTTP GET
 * against an ephemeral TCP mock server.
 */

#include "cli/cinder_scope.h"
#include "scope/scope_router.h"
#include "scope/store/scope_store.h"
#include "base/json.h"
#include "scope/store/scope_lens.h"

#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <fcntl.h>
#include <iterator>
#include <netinet/in.h>
#include <filesystem>
#include <pthread.h>
#include <fstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;

namespace {

void test_parse_scope_cli_args()
{
	ScopeCliArgs out;
	std::string err;

	assert(parse_scope_cli_args({}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Help);

	assert(parse_scope_cli_args({"--help"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Help);

	assert(parse_scope_cli_args({"status", "--json", "--url", "http://127.0.0.1:19090"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Status);
	assert(out.status.json);
	assert(out.status.url == "http://127.0.0.1:19090");

	assert(parse_scope_cli_args({"switch", "Qwen/Qwen3-0.6B", "--mode=metal", "--ctx", "4096", "--timeout", "30"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Switch);
	assert(out.sw.model == "Qwen/Qwen3-0.6B");
	assert(out.sw.mode == "metal");
	assert(out.sw.ctx == 4096);
	assert(out.sw.timeout_secs == 30);

	assert(parse_scope_cli_args({"switch"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"unknown"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"status", "--bogus"}, out, err) == -EINVAL);
}

void test_parse_base_url()
{
	ParsedLoopbackUrl pu;
	std::string err;

	::unsetenv("CINDER_URL");
	assert(parse_base_url("", pu, err) == 0);
	assert(pu.host == "127.0.0.1");
	assert(pu.port == 18080u);
	assert(pu.base_url == "http://127.0.0.1:18080");

	::setenv("CINDER_URL", "http://localhost:19999/", 1);
	assert(parse_base_url("", pu, err) == 0);
	assert(pu.host == "localhost");
	assert(pu.port == 19999u);
	assert(pu.base_url == "http://localhost:19999");
	::unsetenv("CINDER_URL");

	assert(parse_base_url("http://[::1]:18081", pu, err) == 0);
	assert(pu.host == "::1");
	assert(pu.port == 18081u);
	assert(pu.base_url == "http://[::1]:18081");

	assert(parse_base_url("http://192.168.1.10:18080", pu, err) == -EINVAL);
	assert(parse_base_url("https://127.0.0.1:18080", pu, err) == -EINVAL);
	assert(parse_base_url("http://127.0.0.1:99999", pu, err) == -EINVAL);
}

void test_build_scope_status_json()
{
	CachedModel m1;
	m1.id = "mlx-community/Qwen3.5-0.8B-4bit";
	m1.entry_path = "/tmp/models/qwen";
	m1.weight_format = "MLX";

	CachedModel m2;
	m2.id = "owner/other:Q4_K_M";
	m2.entry_path = "/tmp/models/other.gguf";
	m2.weight_format = "GGUF";

	std::vector<CachedModel> cached = {m1, m2};

	/* Offline */
	std::string offline_s = build_scope_status_json(cached, "", "", "http://127.0.0.1:18080", false);
	cinder::JsonValue offline_j;
	assert(cinder::json_parse(offline_s, offline_j) == 0);
	assert(offline_j.find("engine")->as_string() == "cinder");
	assert(offline_j.find("running")->as_bool() == false);
	assert(offline_j.find("served_model")->is_null());
	assert(offline_j.find("models")->as_array().size() == 2u);
	assert(offline_j.find("models")->as_array()[0].find("loaded")->as_bool() == false);

	/* Online matching cached model */
	std::string live_status =
		"{\"engine\":\"cinder\",\"version\":\"0.1.0\",\"caps\":[],\"active\":0,"
		"\"models\":[{\"name\":\"mlx-community/Qwen3.5-0.8B-4bit\"}],"
		"\"chat\":{\"mlx-community/Qwen3.5-0.8B-4bit\":{\"reasoning\":true,\"thinking_format\":\"qwen\",\"tested\":true,\"edit\":false}}}";
	std::string online_s = build_scope_status_json(cached, live_status, "", "http://127.0.0.1:18080", true);
	cinder::JsonValue online_j;
	assert(cinder::json_parse(online_s, online_j) == 0);
	assert(online_j.find("running")->as_bool() == true);
	assert(online_j.find("served_model")->as_string() == "mlx-community/Qwen3.5-0.8B-4bit");
	const auto &arr1 = online_j.find("models")->as_array();
	assert(arr1.size() == 2u);
	assert(arr1[0].find("loaded")->as_bool() == true);
	assert(arr1[0].find("reasoning")->as_bool() == true);
	assert(arr1[0].find("thinking_format")->as_string() == "qwen");
	assert(arr1[1].find("loaded")->as_bool() == false);

	/* Online external model */
	std::string ext_models = "{\"data\":[{\"id\":\"/external/model.gguf\"}]}";
	std::string ext_s = build_scope_status_json(cached, "", ext_models, "http://127.0.0.1:18080", true);
	cinder::JsonValue ext_j;
	assert(cinder::json_parse(ext_s, ext_j) == 0);
	assert(ext_j.find("served_model")->as_string() == "/external/model.gguf");
	const auto &arr2 = ext_j.find("models")->as_array();
	assert(arr2.size() == 3u);
	assert(arr2[2].find("name")->as_string() == "/external/model.gguf");
	assert(arr2[2].find("loaded")->as_bool() == true);
}

void test_http_get_loopback()
{
	int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(lfd >= 0);
	int one = 1;
	::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	uint16_t port = ntohs(addr.sin_port);
	assert(::listen(lfd, 4) == 0);

	std::thread srv([&]() {
		int cfd = ::accept(lfd, nullptr, nullptr);
		if (cfd >= 0) {
			char buf[1024];
			ssize_t rn = ::recv(cfd, buf, sizeof(buf), 0);
			(void)rn;
			const char *resp = "HTTP/1.1 200 OK\r\n"
					   "Content-Type: application/json\r\n"
					   "Content-Length: 17\r\n"
					   "Connection: close\r\n\r\n"
					   "{\"ok\":true,\"n\":1}";
			ssize_t wn = ::send(cfd, resp, std::strlen(resp), 0);
			(void)wn;
			::close(cfd);
		}
	});

	int status = 0;
	std::string body;
	std::string err;
	int rc = http_get_loopback("127.0.0.1", port, "/health", 2000, status, body, &err);
	srv.join();
	::close(lfd);

	assert(rc == 0);
	assert(status == 200);
	assert(body == "{\"ok\":true,\"n\":1}");

	/* Connection refused on closed port */
	rc = http_get_loopback("127.0.0.1", port, "/health", 1000, status, body, &err);
	assert(rc < 0);
}

void test_malformed_models_fallback()
{
	std::vector<CachedModel> cached;
	const std::string out = build_scope_status_json(
		cached, "", R"({"data":[{"not_id":123}]})", "http://127.0.0.1:18080", true);
	cinder::JsonValue root;
	assert(cinder::json_parse(out, root) == 0);
	assert(root["running"].as_bool() == true);
	assert(root["served_model"].is_null());
}

void test_unix_base_url()
{
	ParsedLoopbackUrl pu;
	std::string err;

	/* unix:<path> and http+unix://<enc> both yield the AF_UNIX scope target. */
	assert(parse_base_url("unix:/tmp/cinder.sock", pu, err) == 0);
	assert(pu.host == "unix:/tmp/cinder.sock");
	assert(pu.port == 0u);
	assert(pu.base_url == "http+unix://%2Ftmp%2Fcinder.sock");

	assert(parse_base_url("http+unix://%2Ftmp%2Fcinder.sock/", pu, err) == 0);
	assert(pu.host == "unix:/tmp/cinder.sock");
	assert(pu.base_url == "http+unix://%2Ftmp%2Fcinder.sock");

	::setenv("CINDER_URL", "unix:/tmp/env.sock", 1);
	assert(parse_base_url("", pu, err) == 0);
	assert(pu.host == "unix:/tmp/env.sock");
	::unsetenv("CINDER_URL");

	assert(parse_base_url("unix:", pu, err) == -EINVAL);
	assert(parse_base_url("unix:/tmp/a b.sock", pu, err) == -EINVAL);
	assert(parse_base_url("http+unix://", pu, err) == -EINVAL);
	assert(parse_base_url("http+unix://%ZZ", pu, err) == -EINVAL);

	/* --url validation in the CLI parser accepts AF_UNIX targets too. */
	ScopeCliArgs out;
	assert(parse_scope_cli_args({"jobs", "--url", "unix:/tmp/cinder.sock"}, out, err) == 0);
	assert(out.jobs.url == "unix:/tmp/cinder.sock");
	assert(parse_scope_cli_args({"jobs", "--url", "unix:"}, out, err) == -EINVAL);

	/* AF_UNIX transport: GET and POST reach a unix-socket server, Host is "localhost". */
	char tmpl[] = "/tmp/cndr_scope_XXXXXX";
	const char *dir = ::mkdtemp(tmpl);
	assert(dir != nullptr);
	const std::string sock_dir = dir;
	const std::string sock_path = sock_dir + "/s.sock";

	const int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
	assert(lfd >= 0);
	struct sockaddr_un addr = {};
	addr.sun_family = AF_UNIX;
	assert(sock_path.size() < sizeof(addr.sun_path));
	std::strcpy(addr.sun_path, sock_path.c_str());
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	assert(::listen(lfd, 4) == 0);

	std::string captured[2];
	std::thread srv([&]() {
		for (int i = 0; i < 2; ++i) {
			const int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd < 0)
				return;
			std::string req;
			char buf[2048];
			size_t need = std::string::npos;
			while (need == std::string::npos || req.size() < need) {
				const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				req.append(buf, static_cast<size_t>(n));
				const size_t he = req.find("\r\n\r\n");
				if (he != std::string::npos && need == std::string::npos) {
					const size_t cl = req.find("Content-Length:");
					need = he + 4u +
					       ((cl != std::string::npos && cl < he)
					                ? static_cast<size_t>(std::strtoull(
								  req.c_str() + cl + 15u, nullptr,
								  10))
					                : 0u);
				}
			}
			captured[i] = req;
			const std::string body = R"({"status":"ok"})";
			const std::string resp = "HTTP/1.1 200 OK\r\nContent-Length: " +
			                         std::to_string(body.size()) +
			                         "\r\nConnection: close\r\n\r\n" + body;
			(void)::send(cfd, resp.data(), resp.size(), 0);
			::close(cfd);
		}
	});

	assert(parse_base_url("unix:" + sock_path, pu, err) == 0);
	int status = 0;
	std::string body;
	assert(http_get_loopback(pu.host, pu.port, "/scope/api/status", 2000, status, body, &err) ==
	       0);
	assert(status == 200);
	assert(body == R"({"status":"ok"})");
	assert(http_post_loopback(pu.host, pu.port, "/scope/api/lens/use", "{}", 2000, status, body,
	                          &err) == 0);
	assert(status == 200);

	srv.join();
	::close(lfd);
	(void)::unlink(sock_path.c_str());
	(void)::rmdir(sock_dir.c_str());

	assert(captured[0].rfind("GET /scope/api/status HTTP/1.1\r\n", 0u) == 0u);
	assert(captured[0].find("Host: localhost\r\n") != std::string::npos);
	assert(captured[1].rfind("POST /scope/api/lens/use HTTP/1.1\r\n", 0u) == 0u);

	/* Socket gone: connect failure is reported as an error, not a crash. */
	assert(http_get_loopback(pu.host, pu.port, "/health", 500, status, body, &err) != 0);
}

void test_ipv6_base_url()
{
	ParsedLoopbackUrl pu;
	std::string err;
	assert(parse_base_url("http://[::1]:18080", pu, err) == 0);
	assert(pu.host == "::1");
	assert(pu.port == 18080u);
	assert(pu.base_url == "http://[::1]:18080");
}

void test_chunked_http_get_loopback()
{
	auto run_chunked = [](const char *chunked_body, int &out_rc, std::string &out_body) {
		int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(lfd >= 0);
		int one = 1;
		::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr {};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port = 0;
		assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		socklen_t alen = sizeof(addr);
		assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
		uint16_t port = ntohs(addr.sin_port);
		assert(::listen(lfd, 4) == 0);

		std::thread srv([&]() {
			int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd >= 0) {
				char buf[1024];
				ssize_t rn = ::recv(cfd, buf, sizeof(buf), 0);
				(void)rn;
				std::string resp =
					"HTTP/1.1 200 OK\r\n"
					"Transfer-Encoding: chunked\r\n"
					"Connection: close\r\n\r\n";
				resp += chunked_body;
				ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
				(void)wn;
				::close(cfd);
			}
		});

		int status = 0;
		std::string err;
		out_rc = http_get_loopback("127.0.0.1", port, "/health", 2000, status, out_body, &err);
		srv.join();
		::close(lfd);
	};

	int rc = 0;
	std::string body;
	run_chunked("5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n", rc, body);
	assert(rc == 0);
	assert(body == "hello world");

	run_chunked("ffffffffffffffff\r\nabc\r\n0\r\n\r\n", rc, body);
	assert(rc == -EPROTO);

	/* Truncated chunked stream (missing terminating 0-length chunk) */
	run_chunked("5\r\nhello\r\n", rc, body);
	assert(rc == -EPROTO);

	/* Leading sign or whitespace in chunk-size hex must be rejected */
	run_chunked("+5\r\nhello\r\n0\r\n\r\n", rc, body);
	assert(rc == -EPROTO);
	run_chunked("-1\r\n\r\n0\r\n\r\n", rc, body);
	assert(rc == -EPROTO);
	run_chunked(" 5\r\nhello\r\n0\r\n\r\n", rc, body);
	assert(rc == -EPROTO);
}

void test_chat_map_entry_path_fallback()
{
	std::vector<CachedModel> cached(1);
	cached[0].id = "qwen-4b";
	cached[0].entry_path = "/models/qwen-4b.gguf";

	const std::string live_status = R"({
		"models": [{"name": "/models/qwen-4b.gguf"}],
		"chat": {
			"/models/qwen-4b.gguf": {
				"reasoning": true,
				"thinking_format": "qwen3",
				"tested": true,
				"edit": true
			}
		}
	})";
	const std::string out = build_scope_status_json(
		cached, live_status, "", "http://127.0.0.1:18080", true);
	cinder::JsonValue root;
	assert(cinder::json_parse(out, root) == 0);
	assert(root["models"].as_array().size() == 1u);
	const auto &m = root["models"].as_array()[0];
	assert(m.find("name") && m.find("name")->as_string() == "qwen-4b");
	assert(m.find("loaded") && m.find("loaded")->as_bool() == true);
	assert(m.find("reasoning") && m.find("reasoning")->as_bool() == true);
	assert(m.find("thinking_format") && m.find("thinking_format")->as_string() == "qwen3");
	assert(m.find("edit") && m.find("edit")->as_bool() == true);
}

class ScopedTempDir {
public:
	explicit ScopedTempDir(const std::string &prefix)
	{
		static uint64_t seq = 0u;
		path_ = std::filesystem::temp_directory_path() /
			(prefix + "_" + std::to_string(::getpid()) + "_" + std::to_string(++seq));
		std::error_code ec;
		std::filesystem::remove_all(path_, ec);
		std::filesystem::create_directories(path_, ec);
	}
	~ScopedTempDir()
	{
		std::error_code ec;
		std::filesystem::remove_all(path_, ec);
	}
	const std::filesystem::path &path() const { return path_; }

private:
	std::filesystem::path path_;
};

void write_minimal_safetensors(const std::filesystem::path &path,
			       const std::string &tensor_name,
			       const std::string &dtype,
			       const std::vector<size_t> &shape,
			       const std::vector<uint8_t> &data)
{
	cinder::JsonValue::Object hdr;
	cinder::JsonValue::Object t;
	t["dtype"] = cinder::JsonValue(dtype);
	cinder::JsonValue::Array sh;
	for (size_t d : shape)
		sh.push_back(cinder::JsonValue(static_cast<double>(d)));
	t["shape"] = cinder::JsonValue(std::move(sh));
	cinder::JsonValue::Array offs;
	offs.push_back(cinder::JsonValue(0.0));
	offs.push_back(cinder::JsonValue(static_cast<double>(data.size())));
	t["data_offsets"] = cinder::JsonValue(std::move(offs));
	hdr[tensor_name] = cinder::JsonValue(std::move(t));
	std::string hdr_str = cinder::json_stringify(cinder::JsonValue(std::move(hdr)));
	uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

	std::ofstream ofs(path, std::ios::binary);
	ofs.write(reinterpret_cast<const char *>(&hdr_len), 8);
	ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
	ofs.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
}

void test_parse_wave2_scope_cli_args()
{
	ScopeCliArgs out;
	std::string err;

	/* traces */
	assert(parse_scope_cli_args({"traces"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Traces);
	assert(out.traces.action == ScopeTracesAction::List);
	assert(out.traces.limit == 50u);

	assert(parse_scope_cli_args({"traces", "list", "--model", "qwen", "--limit=10", "--json"}, out, err) == 0);
	assert(out.traces.action == ScopeTracesAction::List);
	assert(out.traces.model == "qwen");
	assert(out.traces.limit == 10u);
	assert(out.traces.json);

	assert(parse_scope_cli_args({"traces", "show", "tr-1", "--json"}, out, err) == 0);
	assert(out.traces.action == ScopeTracesAction::Show);
	assert(out.traces.trace_id == "tr-1");
	assert(out.traces.json);

	assert(parse_scope_cli_args({"traces", "rm", "tr-1"}, out, err) == 0);
	assert(out.traces.action == ScopeTracesAction::Rm);
	assert(out.traces.trace_id == "tr-1");

	assert(parse_scope_cli_args({"traces", "show"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"traces", "rm"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"traces", "bogus"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"traces", "list", "--limit", "0"}, out, err) == -EINVAL);

	/* experts */
	assert(parse_scope_cli_args({"experts", "specialists", "--layer", "3", "--model", "m", "--client=c", "--json"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Experts);
	assert(out.experts.action == ScopeExpertsAction::Specialists);
	assert(out.experts.has_layer && out.experts.layer == 3u);
	assert(out.experts.model == "m" && out.experts.client == "c" && out.experts.json);

	assert(parse_scope_cli_args({"experts", "specialists", "5"}, out, err) == 0);
	assert(out.experts.has_layer && out.experts.layer == 5u);

	assert(parse_scope_cli_args({"experts", "expert", "2", "17", "--url", "http://127.0.0.1:18080"}, out, err) == 0);
	assert(out.experts.action == ScopeExpertsAction::Expert);
	assert(out.experts.has_layer && out.experts.layer == 2u);
	assert(out.experts.has_expert && out.experts.expert_id == 17u);

	assert(parse_scope_cli_args({"experts", "grid", "4", "--json"}, out, err) == 0);
	assert(out.experts.action == ScopeExpertsAction::Grid);
	assert(out.experts.has_layer && out.experts.layer == 4u);

	assert(parse_scope_cli_args({"experts", "specialists"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"experts", "expert", "2"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"experts", "grid"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"experts", "unknown"}, out, err) == -EINVAL);

	/* import */
	assert(parse_scope_cli_args({"import", "/tmp/ms", "--model", "qwen", "--layers", "24", "--d-model=2048", "--json"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Import);
	assert(out.import_args.metalscope_dir == "/tmp/ms");
	assert(out.import_args.model == "qwen");
	assert(out.import_args.n_layers == 24u);
	assert(out.import_args.d_model == 2048u);
	assert(out.import_args.json);

	assert(parse_scope_cli_args({"import", "/tmp/ms"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"import", "--model", "qwen"}, out, err) == -EINVAL);
}

void test_cmd_scope_traces_end_to_end()
{
	ScopedTempDir dir("cinder_cli_traces");
	::setenv("CINDER_SCOPE_DIR", dir.path().c_str(), 1);

	{
		cinder::scope::ScopeStore store;
		std::string err;
		assert(store.open(dir.path().string(), &err) == 0);

		cinder::scope::ScopeTraceWrite tw;
		tw.trace_id = "tr-cli-1";
		tw.rid = "rid-cli-1";
		tw.model_id = "test-model";
		tw.prompt_tokens = {1, 2};
		tw.reply_tokens = {3, 4, 5};
		tw.decode_tps = 25.0;
		assert(store.write_trace_sync(tw, &err) == 0);
	}

	ScopeTracesArgs list_args;
	list_args.action = ScopeTracesAction::List;
	list_args.json = true;
	assert(cmd_scope_traces(list_args) == 0);

	ScopeTracesArgs show_args;
	show_args.action = ScopeTracesAction::Show;
	show_args.trace_id = "tr-cli-1";
	assert(cmd_scope_traces(show_args) == 0);

	ScopeTracesArgs rm_args;
	rm_args.action = ScopeTracesAction::Rm;
	rm_args.trace_id = "tr-cli-1";
	assert(cmd_scope_traces(rm_args) == 0);

	/* Missing trace returns non-zero */
	assert(cmd_scope_traces(show_args) != 0);
	assert(cmd_scope_traces(rm_args) != 0);

	::unsetenv("CINDER_SCOPE_DIR");
}

void test_cmd_scope_experts_end_to_end()
{
	int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(lfd >= 0);
	int one = 1;
	::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	uint16_t port = ntohs(addr.sin_port);
	assert(::listen(lfd, 8) == 0);

	std::vector<std::string> seen_paths;
	std::thread srv([&]() {
		for (int req_idx = 0; req_idx < 4; ++req_idx) {
			int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd < 0)
				break;
			char buf[2048];
			ssize_t rn = ::recv(cfd, buf, sizeof(buf) - 1, 0);
			std::string req(buf, rn > 0 ? static_cast<size_t>(rn) : 0u);
			size_t sp1 = req.find(' ');
			size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1u) : std::string::npos;
			std::string path = (sp1 != std::string::npos && sp2 != std::string::npos)
				? req.substr(sp1 + 1u, sp2 - sp1 - 1u) : "";
			seen_paths.push_back(path);

			std::string body;
			std::string status_line = "HTTP/1.1 200 OK\r\n";
			if (req_idx == 0) {
				body = R"({"against":"tally","experts":[{"e":0,"top":["foo","bar"]}]})";
			} else if (req_idx == 1) {
				body = R"({"tokens":100,"against":"tally","ranked":4,"e":3,"n":42,"share":0.25,"rank":1,"top":[["foo",3.1,10]],"overlaps":[]})";
			} else if (req_idx == 2) {
				body = R"({"cols":4,"rows":4,"num_experts":16,"sample_tokens":100,"pos":[0,1]})";
			} else {
				status_line = "HTTP/1.1 404 Not Found\r\n";
				body = R"({"detail":"layer out of range"})";
			}
			std::string resp = status_line +
				"Content-Type: application/json\r\n"
				"Content-Length: " + std::to_string(body.size()) + "\r\n"
				"Connection: close\r\n\r\n" + body;
			ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
			(void)wn;
			::close(cfd);
		}
	});

	const std::string base_url = "http://127.0.0.1:" + std::to_string(port);

	ScopeExpertsArgs a0;
	a0.action = ScopeExpertsAction::Specialists;
	a0.layer = 1u;
	a0.model = "qwen/30b";
	a0.url = base_url;
	assert(cmd_scope_experts(a0) == 0);

	ScopeExpertsArgs a1;
	a1.action = ScopeExpertsAction::Expert;
	a1.layer = 1u;
	a1.expert_id = 3u;
	a1.url = base_url;
	a1.json = false;
	assert(cmd_scope_experts(a1) == 0);

	ScopeExpertsArgs a2;
	a2.action = ScopeExpertsAction::Grid;
	a2.layer = 2u;
	a2.url = base_url;
	assert(cmd_scope_experts(a2) == 0);

	ScopeExpertsArgs a3 = a2;
	assert(cmd_scope_experts(a3) != 0);

	srv.join();
	::close(lfd);

	assert(seen_paths.size() == 4u);
	assert(seen_paths[0] == "/scope/api/experts/specialists?layer=1&model=qwen%2F30b");
	assert(seen_paths[1] == "/scope/api/experts/expert?layer=1&e=3");
	assert(seen_paths[2] == "/scope/api/experts/grid?layer=2");
}

void test_cmd_scope_import_end_to_end()
{
	ScopedTempDir scope_dir("cinder_cli_import_store");
	ScopedTempDir ms_dir("cinder_cli_import_ms");
	::setenv("CINDER_SCOPE_DIR", scope_dir.path().c_str(), 1);

	const uint32_t L = 2u;
	const uint32_t D = 4u;
	const std::filesystem::path lens_dir = ms_dir.path() / "lenses" / "test_ckpt" / "jlens-v1";
	const std::filesystem::path concept_dir = ms_dir.path() / "concepts" / "test_ckpt" / "truth";
	std::filesystem::create_directories(lens_dir);
	std::filesystem::create_directories(concept_dir);

	std::vector<uint8_t> jlens_bytes(L * D * D * sizeof(float), 0u);
	write_minimal_safetensors(lens_dir / "jlens.safetensors", "weights", "F32", {L, D, D}, jlens_bytes);
	{
		std::ofstream mf(lens_dir / "meta.json");
		mf << R"({"hf_model":"test-model","n_prompts":10,"hit10":0.5,"fitted_layers":2})";
	}

	std::vector<uint8_t> vec_bytes(D * sizeof(float), 0u);
	write_minimal_safetensors(concept_dir / "vectors.safetensors", "layer_0", "F32", {D}, vec_bytes);
	{
		std::ofstream pf(concept_dir / "profile.json");
		pf << R"({"name":"truth","layers":[0,1]})";
	}

	/* Explicit --layers and --d-model */
	ScopeImportArgs imp_explicit;
	imp_explicit.metalscope_dir = ms_dir.path().string();
	imp_explicit.model = "test-model";
	imp_explicit.n_layers = L;
	imp_explicit.d_model = D;
	imp_explicit.json = true;
	assert(cmd_scope_import(imp_explicit) == 0);
	{
		cinder::scope::ScopeStore verify_store;
		std::string verr;
		assert(verify_store.open(scope_dir.path().string(), &verr) == 0);
		cinder::scope::ScopeModelRecord reg;
		assert(verify_store.get_model("test-model", reg) == 0);
		assert(reg.n_layers == L && reg.d_model == D);
		auto lenses = verify_store.list_lenses("test-model", L, D);
		assert(lenses.size() == 1u);
		assert(verify_store.count_concepts("test-model") == 1u);
	}

	/* Unregistered model without dims must fail */
	ScopeImportArgs imp_missing;
	imp_missing.metalscope_dir = ms_dir.path().string();
	imp_missing.model = "unregistered-model";
	assert(cmd_scope_import(imp_missing) != 0);

	/* Re-importing for test-model without --layers/--d-model now auto-resolves from registered model */
	ScopeImportArgs imp_auto;
	imp_auto.metalscope_dir = ms_dir.path().string();
	imp_auto.model = "test-model";
	assert(cmd_scope_import(imp_auto) == 0);
	::unsetenv("CINDER_SCOPE_DIR");
}

struct MockHttpRequest {
	std::string method;
	std::string path;
	std::string headers;
	std::string body;
};

bool recv_http_request(int cfd, MockHttpRequest &out)
{
	out = MockHttpRequest{};
	std::string raw;
	char buf[2048];
	size_t hdr_end = std::string::npos;
	size_t content_len = 0u;
	bool parsed_headers = false;

	for (;;) {
		ssize_t rn = ::recv(cfd, buf, sizeof(buf), 0);
		if (rn < 0) {
			if (errno == EINTR)
				continue;
			return false;
		}
		if (rn == 0)
			break;
		raw.append(buf, static_cast<size_t>(rn));
		if (!parsed_headers) {
			hdr_end = raw.find("\r\n\r\n");
			if (hdr_end != std::string::npos) {
				parsed_headers = true;
				out.headers = raw.substr(0, hdr_end);
				std::string low = out.headers;
				for (char &c : low)
					c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
				size_t cl_pos = low.find("content-length:");
				if (cl_pos != std::string::npos)
					content_len = static_cast<size_t>(std::strtoull(low.c_str() + cl_pos + 15, nullptr, 10));
			}
		}
		if (parsed_headers && raw.size() >= hdr_end + 4u + content_len)
			break;
	}
	if (hdr_end == std::string::npos)
		return false;

	size_t line_end = out.headers.find("\r\n");
	std::string req_line = (line_end == std::string::npos) ? out.headers : out.headers.substr(0, line_end);
	size_t sp1 = req_line.find(' ');
	size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1u) : std::string::npos;
	if (sp1 == std::string::npos || sp2 == std::string::npos)
		return false;
	out.method = req_line.substr(0, sp1);
	out.path = req_line.substr(sp1 + 1u, sp2 - sp1 - 1u);
	out.body = raw.substr(hdr_end + 4u, content_len);
	return true;
}

class ScopedStdoutCapture {
public:
	explicit ScopedStdoutCapture(const std::filesystem::path &file_path) : path_(file_path)
	{
		std::fflush(stdout);
		saved_fd_ = ::dup(STDOUT_FILENO);
		int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
		assert(fd >= 0);
		::dup2(fd, STDOUT_FILENO);
		::close(fd);
	}

	~ScopedStdoutCapture()
	{
		restore();
	}

	std::string finish()
	{
		restore();
		std::ifstream ifs(path_);
		return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
	}

private:
	void restore()
	{
		if (saved_fd_ >= 0) {
			std::fflush(stdout);
			::dup2(saved_fd_, STDOUT_FILENO);
			::close(saved_fd_);
			saved_fd_ = -1;
		}
	}

	std::filesystem::path path_;
	int saved_fd_ = -1;
};

void test_parse_wave4_scope_cli_args()
{
	ScopeCliArgs out;
	std::string err;

	/* concept help & actions */
	assert(parse_scope_cli_args({"concept"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Concept && out.concept_args.help);
	assert(parse_scope_cli_args({"concept", "--help"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Concept && out.concept_args.help);
	assert(parse_scope_cli_args({"concept", "learn", "--help"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Concept && out.concept_args.help);

	assert(parse_scope_cli_args({"concept", "list", "--model", "qwen", "--url=http://127.0.0.1:18088", "--json"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Concept);
	assert(out.concept_args.action == ScopeConceptAction::List);
	assert(out.concept_args.model == "qwen");
	assert(out.concept_args.url == "http://127.0.0.1:18088");
	assert(out.concept_args.json);

	assert(parse_scope_cli_args({"concept", "learn", "honesty", "telling the truth", "--corpus", "/tmp/c.json", "--model=qwen", "--wait", "--standalone", "--mode", "single-metal", "--ctx=4096", "--json"}, out, err) == 0);
	assert(out.concept_args.action == ScopeConceptAction::Learn);
	assert(out.concept_args.name == "honesty");
	assert(out.concept_args.description == "telling the truth");
	assert(out.concept_args.corpus_path == "/tmp/c.json");
	assert(out.concept_args.model == "qwen");
	assert(out.concept_args.wait);
	assert(out.concept_args.standalone);
	assert(out.concept_args.mode == "single-metal");
	assert(out.concept_args.ctx == 4096);
	assert(out.concept_args.json);

	assert(parse_scope_cli_args({"concept", "calibrate", "honesty", "--model", "qwen", "--wait"}, out, err) == 0);
	assert(out.concept_args.action == ScopeConceptAction::Calibrate);
	assert(out.concept_args.name == "honesty");
	assert(out.concept_args.wait);

	assert(parse_scope_cli_args({"concept", "delete", "honesty", "--model", "qwen", "--json"}, out, err) == 0);
	assert(out.concept_args.action == ScopeConceptAction::Delete);
	assert(out.concept_args.name == "honesty");

	/* concept rejections */
	assert(parse_scope_cli_args({"concept", "bogus"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "list", "extra"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "list", "--wait"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "list", "--url", "http://192.168.1.5:18080"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "desc", "extra"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--standalone"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--model", "qwen", "--standalone", "--url", "http://127.0.0.1:18080"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--model", "qwen", "--mode", "single-metal"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--model", "qwen", "--ctx", "4096"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--ctx", "0"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--ctx", "12abc"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--bogus"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "learn", "honesty", "--corpus"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "calibrate"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "calibrate", "honesty", "--standalone"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "calibrate", "honesty", "--model", "qwen", "--standalone", "--url", "http://127.0.0.1:18080"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "calibrate", "honesty", "--model", "qwen", "--mode", "single-metal"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "calibrate", "honesty", "--model", "qwen", "--ctx", "4096"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "calibrate", "honesty", "--corpus", "/tmp/c.json"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "delete"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"concept", "delete", "honesty", "--wait"}, out, err) == -EINVAL);

	/* jlens */
	assert(parse_scope_cli_args({"jlens"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Jlens && out.jlens.help);
	assert(parse_scope_cli_args({"jlens", "status", "--model", "qwen", "--json"}, out, err) == 0);
	assert(out.jlens.action == ScopeJlensAction::Status);
	assert(out.jlens.model == "qwen" && out.jlens.json);

	assert(parse_scope_cli_args({"jlens", "use", "logit", "--model", "qwen"}, out, err) == 0);
	assert(out.jlens.action == ScopeJlensAction::Use);
	assert(out.jlens.name == "logit");

	assert(parse_scope_cli_args({"jlens", "learn", "/tmp/corpus.txt", "--windows", "16", "--until=09:30", "--window-tokens", "1024", "--stride=2", "--fresh", "--model", "qwen", "--wait", "--standalone", "--mode=single-metal", "--ctx", "2048", "--json"}, out, err) == 0);
	assert(out.jlens.action == ScopeJlensAction::Learn);
	assert(out.jlens.source_path == "/tmp/corpus.txt");
	assert(out.jlens.windows == 16u);
	assert(out.jlens.until == "09:30");
	assert(out.jlens.window_tokens == 1024u);
	assert(out.jlens.stride == 2u);
	assert(out.jlens.fresh);
	assert(out.jlens.wait && out.jlens.standalone);
	assert(out.jlens.mode == "single-metal" && out.jlens.ctx == 2048);

	assert(parse_scope_cli_args({"jlens", "learn", "--windows", "4"}, out, err) == 0);
	assert(out.jlens.action == ScopeJlensAction::Learn && out.jlens.source_path.empty() && out.jlens.windows == 4u);
	assert(parse_scope_cli_args({"jlens", "learn", "--until", "09:30"}, out, err) == 0);
	assert(out.jlens.action == ScopeJlensAction::Learn && out.jlens.until == "09:30");

	/* jlens rejections */
	assert(parse_scope_cli_args({"jlens", "bogus"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "status", "extra"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "use"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "use", "logit", "--windows", "4"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--windows", "0"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--windows", "abc"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--window-tokens", "0"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--stride", "0"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--until", "25:00"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--until", "12:60"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--until", "12:3"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--until", "nope"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--standalone"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--url", "https://localhost:18080"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "/tmp/corpus.txt", "--model", "qwen"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--windows", "4", "--model", "qwen", "--standalone", "--url", "http://127.0.0.1:18080"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--windows", "4", "--mode", "single-metal"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jlens", "learn", "--windows", "4", "--ctx", "2048"}, out, err) == -EINVAL);

	/* jobs */
	assert(parse_scope_cli_args({"jobs"}, out, err) == 0);
	assert(out.subcommand == ScopeSubcommand::Jobs);
	assert(out.jobs.action == ScopeJobsAction::List);
	assert(parse_scope_cli_args({"jobs", "--json", "--url", "http://localhost:18081"}, out, err) == 0);
	assert(out.jobs.action == ScopeJobsAction::List && out.jobs.json);
	assert(out.jobs.url == "http://localhost:18081");
	assert(parse_scope_cli_args({"jobs", "list"}, out, err) == 0);
	assert(out.jobs.action == ScopeJobsAction::List);
	assert(parse_scope_cli_args({"jobs", "cancel"}, out, err) == 0);
	assert(out.jobs.action == ScopeJobsAction::Cancel && out.jobs.job_id.empty());
	assert(parse_scope_cli_args({"jobs", "cancel", "job-42", "--json"}, out, err) == 0);
	assert(out.jobs.action == ScopeJobsAction::Cancel && out.jobs.job_id == "job-42" && out.jobs.json);
	assert(parse_scope_cli_args({"jobs", "--help"}, out, err) == 0);
	assert(out.jobs.help);

	/* jobs rejections */
	assert(parse_scope_cli_args({"jobs", "bogus"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jobs", "list", "job-1"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jobs", "cancel", "job-1", "job-2"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jobs", "--url", "http://10.0.0.1:18080"}, out, err) == -EINVAL);
	assert(parse_scope_cli_args({"jobs", "--bogus"}, out, err) == -EINVAL);
}

void test_http_post_loopback()
{
	int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(lfd >= 0);
	int one = 1;
	::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	uint16_t port = ntohs(addr.sin_port);
	assert(::listen(lfd, 4) == 0);

	MockHttpRequest seen_req[2];
	std::thread srv([&]() {
		for (int i = 0; i < 2; ++i) {
			int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd < 0)
				break;
			assert(recv_http_request(cfd, seen_req[i]));
			std::string resp;
			if (i == 0) {
				resp = "HTTP/1.1 202 Accepted\r\n"
				       "Content-Type: application/json\r\n"
				       "Content-Length: 15\r\n"
				       "Connection: close\r\n\r\n"
				       "{\"job\":\"j-101\"}";
			} else {
				resp = "HTTP/1.1 200 OK\r\n"
				       "Transfer-Encoding: chunked\r\n"
				       "Connection: close\r\n\r\n"
				       "b\r\n{\"ok\":true}\r\n0\r\n\r\n";
			}
			ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
			(void)wn;
			::close(cfd);
		}
	});

	int status = 0;
	std::string body;
	std::string err;
	int rc = http_post_loopback("127.0.0.1", port, "/scope/api/concept/learn",
				    R"({"name":"truth"})", 2000, status, body, &err);
	assert(rc == 0);
	assert(status == 202);
	assert(body == "{\"job\":\"j-101\"}");

	rc = http_post_loopback("127.0.0.1", port, "/scope/api/jobs/j-101/cancel",
				"{}", 2000, status, body, &err);
	assert(rc == 0);
	assert(status == 200);
	assert(body == "{\"ok\":true}");

	srv.join();
	::close(lfd);

	assert(seen_req[0].method == "POST");
	assert(seen_req[0].path == "/scope/api/concept/learn");
	assert(seen_req[0].body == R"({"name":"truth"})");
	assert(seen_req[0].headers.find("Content-Type: application/json") != std::string::npos);
	assert(seen_req[1].method == "POST");
	assert(seen_req[1].path == "/scope/api/jobs/j-101/cancel");

	/* Non-loopback host rejected */
	assert(http_post_loopback("192.168.1.50", port, "/x", "{}", 1000, status, body, &err) == -EINVAL);
	/* Closed port returns negative errno */
	assert(http_post_loopback("127.0.0.1", port, "/x", "{}", 1000, status, body, &err) < 0);
	/* Invalid HTTP paths rejected before connecting */
	assert(http_get_loopback("127.0.0.1", port, "", 1000, status, body, &err) == -EINVAL);
	assert(http_get_loopback("127.0.0.1", port, "no-leading-slash", 1000, status, body, &err) == -EINVAL);
	assert(http_get_loopback("127.0.0.1", port, "/bad path", 1000, status, body, &err) == -EINVAL);
	assert(http_get_loopback("127.0.0.1", port, "/bad\tpath", 1000, status, body, &err) == -EINVAL);
	assert(http_get_loopback("127.0.0.1", port, "/bad\r\nInjected: 1", 1000, status, body, &err) == -EINVAL);
	assert(http_post_loopback("127.0.0.1", port, "/bad\npath", "{}", 1000, status, body, &err) == -EINVAL);
}

void test_cmd_scope_concept_end_to_end()
{
	ScopedTempDir tmp("cinder_cli_concept");
	InstallPaths paths;

	int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(lfd >= 0);
	int one = 1;
	::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	uint16_t port = ntohs(addr.sin_port);
	assert(::listen(lfd, 16) == 0);

	std::vector<MockHttpRequest> reqs;
	std::thread srv([&]() {
		for (int i = 0; i < 10; ++i) {
			int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd < 0)
				break;
			MockHttpRequest req;
			assert(recv_http_request(cfd, req));
			reqs.push_back(req);

			std::string status_line = "HTTP/1.1 200 OK\r\n";
			std::string body;
			if (i == 0 || i == 9) {
				body = R"({"model":"qwen","steer_enabled":true,"norms_note":null,"concepts":[{"name":"truth","description":"honesty","calibration":null,"steer":{"layer":12,"strength":1.0,"basis":"chat"}}],"library":[]})";
			} else if (i == 1) {
				status_line = "HTTP/1.1 202 Accepted\r\n";
				body = R"({"job":"job-learn-1","kind":"learn","name":"truth"})";
			} else if (i == 2) {
				body = R"({"latest":{"job":"job-learn-1","kind":"learn","name":"truth","phase":"probe","progress":0.5,"outcome":null,"error":null,"steps":[{"label":"probe","status":"running","n":4,"total":8,"detail":"layer 4"}]},"jobs":[]})";
			} else if (i == 3) {
				body = R"({"latest":{"job":"job-learn-1","kind":"learn","name":"truth","phase":"done","progress":1.0,"outcome":"done","error":null,"steps":[{"label":"probe","status":"done","n":8,"total":8}]},"jobs":[{"job":"job-learn-1","kind":"learn","name":"truth","outcome":"done"}]})";
			} else if (i == 4) {
				status_line = "HTTP/1.1 409 Conflict\r\n";
				body = R"({"detail":"another scope job is already running"})";
			} else if (i == 5) {
				status_line = "HTTP/1.1 202 Accepted\r\n";
				body = R"({"job":"job-cal-1","kind":"calibrate","name":"truth"})";
			} else if (i == 6) {
				body = R"({"latest":{"job":"job-cal-1","kind":"calibrate","name":"truth","phase":"sweep","progress":0.25,"outcome":null,"error":null,"steps":[]},"jobs":[]})";
			} else if (i == 7) {
				body = R"({"latest":{"job":"job-cal-1","kind":"calibrate","name":"truth","phase":"sweep","progress":0.25,"outcome":"failed","error":"insufficient contrast","steps":[]},"jobs":[{"job":"job-cal-1","kind":"calibrate","name":"truth","outcome":"failed"}]})";
			} else {
				body = R"({"definition":false,"checkpoint":"qwen"})";
			}
			std::string resp = status_line +
				"Content-Type: application/json\r\n"
				"Content-Length: " + std::to_string(body.size()) + "\r\n"
				"Connection: close\r\n\r\n" + body;
			ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
			(void)wn;
			::close(cfd);
		}
	});

	const std::string base_url = "http://127.0.0.1:" + std::to_string(port);

	/* 0: concept list --json */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::List;
		a.model = "qwen";
		a.url = base_url;
		a.json = true;
		ScopedStdoutCapture cap(tmp.path() / "out0.txt");
		assert(cmd_scope_concept(paths, a) == 0);
		std::string s = cap.finish();
		cinder::JsonValue j;
		assert(cinder::json_parse(s, j) == 0 && j["model"].as_string() == "qwen");
		assert(j["concepts"].as_array().size() == 1u);
	}

	/* 1..3: concept learn --wait --json across running -> done */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::Learn;
		a.name = "truth";
		a.description = "be truthful";
		a.model = "qwen";
		a.url = base_url;
		a.wait = true;
		a.json = true;
		ScopedStdoutCapture cap(tmp.path() / "out1.txt");
		assert(cmd_scope_concept(paths, a) == 0);
		std::string s = cap.finish();
		cinder::JsonValue j;
		assert(cinder::json_parse(s, j) == 0);
		assert(j["job"].as_string() == "job-learn-1");
		assert(j["outcome"].as_string() == "done");
	}

	/* 4: 409 conflict */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::Learn;
		a.name = "truth";
		a.url = base_url;
		assert(cmd_scope_concept(paths, a) != 0);
	}

	/* 5..7: concept calibrate --wait ending in failed -> non-zero exit */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::Calibrate;
		a.name = "truth";
		a.model = "qwen";
		a.url = base_url;
		a.wait = true;
		assert(cmd_scope_concept(paths, a) != 0);
	}

	/* 8: concept delete */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::Delete;
		a.name = "truth";
		a.model = "qwen";
		a.url = base_url;
		assert(cmd_scope_concept(paths, a) == 0);
	}

	/* 9: concept list non-JSON table rendering with real steer schema */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::List;
		a.model = "qwen";
		a.url = base_url;
		a.json = false;
		ScopedStdoutCapture cap(tmp.path() / "out_table.txt");
		assert(cmd_scope_concept(paths, a) == 0);
		std::string tbl = cap.finish();
		assert(tbl.find("STEER") != std::string::npos);
		assert(tbl.find("truth") != std::string::npos);
		assert(tbl.find("yes") != std::string::npos);
	}

	srv.join();
	::close(lfd);

	assert(reqs.size() == 10u);
	assert(reqs[0].path == "/scope/api/concepts?model=qwen");
	assert(reqs[1].path == "/scope/api/concept/learn");
	{
		cinder::JsonValue body_j;
		assert(cinder::json_parse(reqs[1].body, body_j) == 0);
		assert(body_j["name"].as_string() == "truth");
		assert(body_j["description"].as_string() == "be truthful");
		assert(body_j["origin"].as_string() == "cli");
	}
	assert(reqs[5].path == "/scope/api/concept/calibrate");
	assert(reqs[8].path == "/scope/api/concept/delete");

	/* Offline ScopeStore fallback when server unreachable and no explicit --url */
	::setenv("CINDER_SCOPE_DIR", tmp.path().c_str(), 1);
	::setenv("CINDER_URL", base_url.c_str(), 1); /* closed port now */
	std::string expected_local_json;
	{
		cinder::scope::ScopeStore st;
		std::string serr;
		assert(st.open(tmp.path().string(), &serr) == 0);
		cinder::scope::ScopeModelRecord rec;
		rec.model_id = "local-qwen";
		rec.checkpoint_id = "local-qwen";
		rec.n_layers = 2u;
		rec.d_model = 4u;
		rec.steer_enabled = true;
		assert(st.upsert_model(rec, &serr) == 0);
		std::map<std::string, cinder::scope::ScopeTensor> vecs;
		cinder::scope::ScopeTensor t;
		t.shape = {4u};
		t.data.assign(4u, 0.25f);
		vecs["layer_0"] = t;
		assert(st.save_concept_artifacts(
			       "local-qwen", "clarity", vecs,
			       R"({"title":"Clarity","description":"clear prose","reader":{"layer":1},"texts":"t1"})",
			       "", &serr) == 0);
		assert(st.save_concept_calibration(
			       "local-qwen", "clarity",
			       R"({"version":4,"layer":1,"turns":2,"default_dose":0.5})", "",
			       &serr) == 0);

		bool missing_norms = false;
		auto summaries = st.list_concepts("local-qwen", &missing_norms);
		expected_local_json = cinder::scope::format_scope_concepts_json(
			"local-qwen", true, missing_norms, summaries);
	}
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::List;
		a.model = "local-qwen";
		a.json = true;
		ScopedStdoutCapture cap(tmp.path() / "out_local.txt");
		assert(cmd_scope_concept(paths, a) == 0);
		std::string s = cap.finish();
		while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
			s.pop_back();
		assert(s == expected_local_json);
		cinder::JsonValue j;
		assert(cinder::json_parse(s, j) == 0);
		assert(j["concepts"].as_array().size() == 1u);
		assert(j["concepts"].as_array()[0]["name"].as_string() == "clarity");
	}
	/* Explicit --url unreachable must NOT fall back */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::List;
		a.model = "local-qwen";
		a.url = base_url;
		assert(cmd_scope_concept(paths, a) != 0);
	}
	/* Unknown offline model must fail with non-zero */
	{
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::List;
		a.model = "unknown-offline-model";
		assert(cmd_scope_concept(paths, a) != 0);
	}
	::unsetenv("CINDER_URL");
	::unsetenv("CINDER_SCOPE_DIR");
}

void test_cmd_scope_jlens_end_to_end()
{
	ScopedTempDir tmp("cinder_cli_jlens");
	InstallPaths paths;

	int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(lfd >= 0);
	int one = 1;
	::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	uint16_t port = ntohs(addr.sin_port);
	assert(::listen(lfd, 16) == 0);

	std::vector<MockHttpRequest> reqs;
	std::thread srv([&]() {
		for (int i = 0; i < 6; ++i) {
			int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd < 0)
				break;
			MockHttpRequest req;
			assert(recv_http_request(cfd, req));
			reqs.push_back(req);

			std::string status_line = "HTTP/1.1 200 OK\r\n";
			std::string body;
			if (i == 0) {
				body = R"({"model":"qwen","installed":true,"path":"/tmp/lens","candidates":[{"name":"jlens-v1","in_use":true,"why":"learned","hit10":0.82}]})";
			} else if (i == 1) {
				body = R"({"model":"qwen","lens":"logit","was":"jlens-v1","live":"logit"})";
			} else if (i == 2) {
				status_line = "HTTP/1.1 202 Accepted\r\n";
				body = R"({"job":"job-jl-1","kind":"lens-learn"})";
			} else if (i == 3) {
				body = R"({"latest":{"job":"job-jl-1","kind":"lens-learn","name":"","phase":"fit","progress":0.7,"outcome":null},"jobs":[]})";
			} else if (i == 4) {
				body = R"({"latest":{"job":"job-jl-1","kind":"lens-learn","name":"","phase":"fit","progress":0.7,"outcome":"interrupted","error":"cancelled"},"jobs":[]})";
			} else {
				status_line = "HTTP/1.1 202 Accepted\r\n";
				body = R"({"job":"job-jl-2","kind":"lens-learn"})";
			}
			std::string resp = status_line +
				"Content-Type: application/json\r\n"
				"Content-Length: " + std::to_string(body.size()) + "\r\n"
				"Connection: close\r\n\r\n" + body;
			ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
			(void)wn;
			::close(cfd);
		}
	});

	const std::string base_url = "http://127.0.0.1:" + std::to_string(port);

	/* 0: jlens status --json */
	{
		ScopeJlensArgs a;
		a.action = ScopeJlensAction::Status;
		a.model = "qwen";
		a.url = base_url;
		a.json = true;
		ScopedStdoutCapture cap(tmp.path() / "lens_status.txt");
		assert(cmd_scope_jlens(paths, a) == 0);
		std::string s = cap.finish();
		cinder::JsonValue j;
		assert(cinder::json_parse(s, j) == 0 && j["installed"].as_bool() == true);
	}

	/* 1: jlens use logit */
	{
		ScopeJlensArgs a;
		a.action = ScopeJlensAction::Use;
		a.name = "logit";
		a.model = "qwen";
		a.url = base_url;
		assert(cmd_scope_jlens(paths, a) == 0);
	}

	/* 2..4: jlens learn --wait ending in interrupted -> non-zero */
	{
		ScopeJlensArgs a;
		a.action = ScopeJlensAction::Learn;
		a.model = "qwen";
		a.source_path = "/tmp/train.txt";
		a.until = "23:59";
		a.windows = 12u;
		a.window_tokens = 1024u;
		a.stride = 2u;
		a.fresh = true;
		a.wait = true;
		a.url = base_url;
		assert(cmd_scope_jlens(paths, a) != 0);
	}

	/* 5: jlens learn async --json */
	{
		ScopeJlensArgs a;
		a.action = ScopeJlensAction::Learn;
		a.url = base_url;
		a.json = true;
		ScopedStdoutCapture cap(tmp.path() / "lens_async.txt");
		assert(cmd_scope_jlens(paths, a) == 0);
		std::string s = cap.finish();
		cinder::JsonValue j;
		assert(cinder::json_parse(s, j) == 0 && j["job"].as_string() == "job-jl-2");
	}

	srv.join();
	::close(lfd);

	assert(reqs.size() == 6u);
	assert(reqs[0].path == "/scope/api/lens?model=qwen");
	assert(reqs[1].path == "/scope/api/lens/use");
	assert(reqs[2].path == "/scope/api/lens/learn");
	{
		cinder::JsonValue lj;
		assert(cinder::json_parse(reqs[2].body, lj) == 0);
		assert(lj["source"].as_string() == "/tmp/train.txt");
		assert(lj["until"].as_string() == "23:59");
		assert(lj["windows"].as_int() == 12);
		assert(lj["window_tokens"].as_int() == 1024);
		assert(lj["stride"].as_int() == 2);
		assert(lj["fresh"].as_bool() == true);
		assert(lj["origin"].as_string() == "cli");
	}
}

void test_cmd_scope_jobs_end_to_end()
{
	ScopedTempDir tmp("cinder_cli_jobs");

	int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(lfd >= 0);
	int one = 1;
	::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	uint16_t port = ntohs(addr.sin_port);
	assert(::listen(lfd, 16) == 0);

	std::vector<MockHttpRequest> reqs;
	std::thread srv([&]() {
		for (int i = 0; i < 6; ++i) {
			int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd < 0)
				break;
			MockHttpRequest req;
			assert(recv_http_request(cfd, req));
			reqs.push_back(req);

			std::string status_line = "HTTP/1.1 200 OK\r\n";
			std::string body;
			if (i == 0 || i == 1 || i == 2) {
				body = R"({"latest":{"job":"job-active-1","kind":"learn","name":"truth","phase":"probe","progress":0.4,"outcome":null,"steps":[{"label":"probe","status":"running","n":2,"total":5}]},"jobs":[{"job":"job-active-1","kind":"learn","name":"truth","phase":"probe","outcome":null}]})";
			} else if (i == 3) {
				body = R"({"ok":true,"job":"job-active-1","cancelled":true})";
			} else if (i == 4) {
				body = R"({"ok":true,"job":"job-explicit-2","cancelled":false})";
			} else {
				body = R"({"latest":{"job":"job-active-1","kind":"learn","name":"truth","phase":"done","progress":1.0,"outcome":"done"},"jobs":[]})";
			}
			std::string resp = status_line +
				"Content-Type: application/json\r\n"
				"Content-Length: " + std::to_string(body.size()) + "\r\n"
				"Connection: close\r\n\r\n" + body;
			ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
			(void)wn;
			::close(cfd);
		}
	});

	const std::string base_url = "http://127.0.0.1:" + std::to_string(port);

	/* 0: jobs list (human) */
	{
		ScopeJobsArgs a;
		a.action = ScopeJobsAction::List;
		a.url = base_url;
		assert(cmd_scope_jobs(a) == 0);
	}
	/* 1: jobs list --json */
	{
		ScopeJobsArgs a;
		a.action = ScopeJobsAction::List;
		a.url = base_url;
		a.json = true;
		ScopedStdoutCapture cap(tmp.path() / "jobs.txt");
		assert(cmd_scope_jobs(a) == 0);
		std::string s = cap.finish();
		cinder::JsonValue j;
		assert(cinder::json_parse(s, j) == 0);
		assert(j["latest"]["job"].as_string() == "job-active-1");
	}
	/* 2..3: jobs cancel without JOB_ID auto-resolves active job */
	{
		ScopeJobsArgs a;
		a.action = ScopeJobsAction::Cancel;
		a.url = base_url;
		a.json = true;
		ScopedStdoutCapture cap(tmp.path() / "cancel1.txt");
		assert(cmd_scope_jobs(a) == 0);
		std::string s = cap.finish();
		cinder::JsonValue j;
		assert(cinder::json_parse(s, j) == 0 && j["cancelled"].as_bool() == true);
	}
	/* 4: jobs cancel with explicit JOB_ID */
	{
		ScopeJobsArgs a;
		a.action = ScopeJobsAction::Cancel;
		a.job_id = "job-explicit-2";
		a.url = base_url;
		assert(cmd_scope_jobs(a) == 0);
	}
	/* 5: jobs cancel without JOB_ID when latest.outcome != null -> error */
	{
		ScopeJobsArgs a;
		a.action = ScopeJobsAction::Cancel;
		a.url = base_url;
		assert(cmd_scope_jobs(a) != 0);
	}

	srv.join();
	::close(lfd);

	assert(reqs.size() == 6u);
	assert(reqs[2].method == "GET" && reqs[2].path == "/scope/api/jobs");
	assert(reqs[3].method == "POST" && reqs[3].path == "/scope/api/jobs/job-active-1/cancel");
	assert(reqs[4].method == "POST" && reqs[4].path == "/scope/api/jobs/job-explicit-2/cancel");
}

void test_cmd_scope_standalone_lifecycle()
{
	ScopedTempDir tmp("cinder_cli_standalone");
	ScopedTempDir scope_dir("cinder_cli_standalone_scope");
	::setenv("CINDER_SCOPE_DIR", scope_dir.path().c_str(), 1);

	/* Model not found must fail cleanly */
	{
		InstallPaths bad_paths;
		bad_paths.libexec_dir = tmp.path().string();
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::Learn;
		a.name = "truth";
		a.model = (tmp.path() / "nonexistent.gguf").string();
		a.standalone = true;
		assert(cmd_scope_concept(bad_paths, a) != 0);
	}

	/* Create a dummy model file and an executable mock cinder-serve */
	const std::filesystem::path model_file = tmp.path() / "tiny.gguf";
	{
		std::ofstream mf(model_file);
		mf << "GGUF";
	}
	const std::filesystem::path marker_args = tmp.path() / "serve_args.txt";
	const std::filesystem::path marker_sig = tmp.path() / "serve_sigterm.txt";
	const std::filesystem::path serve_bin = tmp.path() / "cinder-serve";
	{
		std::ofstream sf(serve_bin);
		sf << "#!/usr/bin/env python3\n"
		   << "import http.server, json, os, signal, sys\n"
		   << "args = sys.argv[1:]\n"
		   << "port = int(args[args.index('--port') + 1])\n"
		   << "with open(" << cinder::json_stringify(cinder::JsonValue(marker_args.string())) << ", 'w') as f:\n"
		   << "    f.write(json.dumps({'argv': args, 'scope_dir': os.environ.get('CINDER_SCOPE_DIR', ''), 'pid': os.getpid(), 'pgid': os.getpgrp()}))\n"
		   << "def on_term(signum, frame):\n"
		   << "    with open(" << cinder::json_stringify(cinder::JsonValue(marker_sig.string())) << ", 'w') as f:\n"
		   << "        f.write('sigterm')\n"
		   << "    sys.exit(0)\n"
		   << "signal.signal(signal.SIGTERM, on_term)\n"
		   << "class H(http.server.BaseHTTPRequestHandler):\n"
		   << "    def log_message(self, *a): pass\n"
		   << "    def do_GET(self):\n"
		   << "        if self.path == '/health':\n"
		   << "            b = b'{\"status\":\"ok\"}'\n"
		   << "            self.send_response(200)\n"
		   << "        elif self.path == '/scope/api/jobs':\n"
		   << "            b = b'{\"latest\":{\"job\":\"sa-1\",\"kind\":\"learn\",\"name\":\"truth\",\"phase\":\"done\",\"progress\":1.0,\"outcome\":\"done\"},\"jobs\":[]}'\n"
		   << "            self.send_response(200)\n"
		   << "        else:\n"
		   << "            b = b'{}'\n"
		   << "            self.send_response(404)\n"
		   << "        self.send_header('Content-Length', str(len(b)))\n"
		   << "        self.end_headers()\n"
		   << "        self.wfile.write(b)\n"
		   << "    def do_POST(self):\n"
		   << "        n = int(self.headers.get('Content-Length', '0'))\n"
		   << "        _ = self.rfile.read(n)\n"
		   << "        b = b'{\"job\":\"sa-1\",\"kind\":\"learn\",\"name\":\"truth\"}'\n"
		   << "        self.send_response(202)\n"
		   << "        self.send_header('Content-Length', str(len(b)))\n"
		   << "        self.end_headers()\n"
		   << "        self.wfile.write(b)\n"
		   << "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n";
	}
	assert(::chmod(serve_bin.c_str(), 0755) == 0);

	InstallPaths paths;
	paths.libexec_dir = tmp.path().string();

	ScopeConceptArgs a;
	a.action = ScopeConceptAction::Learn;
	a.name = "truth";
	a.model = model_file.string();
	a.mode = "single-cpu";
	a.ctx = 1024;
	a.standalone = true;
	a.json = true;

	ScopedStdoutCapture cap(tmp.path() / "standalone_out.txt");
	assert(cmd_scope_concept(paths, a) == 0);
	std::string out_s = cap.finish();
	cinder::JsonValue out_j;
	assert(cinder::json_parse(out_s, out_j) == 0);
	assert(out_j["job"].as_string() == "sa-1");
	assert(out_j["outcome"].as_string() == "done");

	std::ifstream af(marker_args);
	std::string args_raw((std::istreambuf_iterator<char>(af)), std::istreambuf_iterator<char>());
	cinder::JsonValue aj;
	assert(cinder::json_parse(args_raw, aj) == 0);
	assert(aj["scope_dir"].as_string() == scope_dir.path().string());
	assert(std::filesystem::exists(marker_sig));
	assert(aj["pgid"].as_int() == aj["pid"].as_int());
	assert(aj["pgid"].as_int() != static_cast<int64_t>(::getpgrp()));
	const std::filesystem::path standalone_log =
		scope_dir.path() / ("cinder-serve-standalone-" + std::to_string(static_cast<long>(::getpid())) + ".log");
	assert(!std::filesystem::exists(standalone_log));

	::unsetenv("CINDER_SCOPE_DIR");
}

void test_wait_missing_job_bounded_exit()
{
	InstallPaths paths;
	int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
	assert(lfd >= 0);
	int one = 1;
	::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
	socklen_t alen = sizeof(addr);
	assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
	uint16_t port = ntohs(addr.sin_port);
	assert(::listen(lfd, 8) == 0);

	std::vector<MockHttpRequest> reqs;
	std::thread srv([&]() {
		for (int i = 0; i < 4; ++i) {
			int cfd = ::accept(lfd, nullptr, nullptr);
			if (cfd < 0)
				break;
			MockHttpRequest req;
			assert(recv_http_request(cfd, req));
			reqs.push_back(req);
			std::string status_line = (i == 0) ? "HTTP/1.1 202 Accepted\r\n" : "HTTP/1.1 200 OK\r\n";
			std::string body = (i == 0)
				? R"({"job":"job-gone-1","kind":"learn","name":"truth"})"
				: R"({"latest":{"job":"other-job","outcome":"done"},"jobs":[]})";
			std::string resp = status_line +
				"Content-Type: application/json\r\n"
				"Content-Length: " + std::to_string(body.size()) + "\r\n"
				"Connection: close\r\n\r\n" + body;
			ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
			(void)wn;
			::close(cfd);
		}
	});

	ScopeConceptArgs a;
	a.action = ScopeConceptAction::Learn;
	a.name = "truth";
	a.model = "qwen";
	a.url = "http://127.0.0.1:" + std::to_string(port);
	a.wait = true;
	assert(cmd_scope_concept(paths, a) != 0);

	srv.join();
	::close(lfd);
	assert(reqs.size() == 4u);
	assert(reqs[0].method == "POST");
	assert(reqs[1].path == "/scope/api/jobs");
	assert(reqs[2].path == "/scope/api/jobs");
	assert(reqs[3].path == "/scope/api/jobs");
}

void test_standalone_crash_mid_wait_fast_and_log_cleanup()
{
	ScopedTempDir tmp("cinder_cli_sa_crash");
	ScopedTempDir scope_dir("cinder_cli_sa_crash_scope");
	::setenv("CINDER_SCOPE_DIR", scope_dir.path().c_str(), 1);

	const std::filesystem::path model_file = tmp.path() / "tiny.gguf";
	{
		std::ofstream mf(model_file);
		mf << "GGUF";
	}
	const std::filesystem::path marker_crash = tmp.path() / "crash_now.txt";
	const std::filesystem::path serve_bin = tmp.path() / "cinder-serve";
	{
		std::ofstream sf(serve_bin);
		sf << "#!/usr/bin/env python3\n"
		   << "import http.server, os, sys\n"
		   << "args = sys.argv[1:]\n"
		   << "port = int(args[args.index('--port') + 1])\n"
		   << "class H(http.server.BaseHTTPRequestHandler):\n"
		   << "    def log_message(self, *a): pass\n"
		   << "    def do_GET(self):\n"
		   << "        if self.path == '/health':\n"
		   << "            b = b'{\"status\":\"ok\"}'\n"
		   << "            self.send_response(200)\n"
		   << "            self.send_header('Content-Length', str(len(b)))\n"
		   << "            self.end_headers()\n"
		   << "            self.wfile.write(b)\n"
		   << "        elif self.path == '/scope/api/jobs':\n"
		   << "            with open(" << cinder::json_stringify(cinder::JsonValue(marker_crash.string())) << ", 'w') as f:\n"
		   << "                f.write('1')\n"
		   << "            os._exit(1)\n"
		   << "    def do_POST(self):\n"
		   << "        n = int(self.headers.get('Content-Length', '0'))\n"
		   << "        _ = self.rfile.read(n)\n"
		   << "        b = b'{\"job\":\"sa-crash-1\",\"kind\":\"learn\",\"name\":\"truth\"}'\n"
		   << "        self.send_response(202)\n"
		   << "        self.send_header('Content-Length', str(len(b)))\n"
		   << "        self.end_headers()\n"
		   << "        self.wfile.write(b)\n"
		   << "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n";
	}
	assert(::chmod(serve_bin.c_str(), 0755) == 0);

	std::atomic<bool> watch_done{false};
	std::atomic<bool> saw_crash{false};
	std::chrono::steady_clock::time_point t_crash;
	std::thread watcher([&]() {
		while (!watch_done.load()) {
			if (std::filesystem::exists(marker_crash)) {
				t_crash = std::chrono::steady_clock::now();
				saw_crash.store(true);
				return;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
	});

	InstallPaths paths;
	paths.libexec_dir = tmp.path().string();
	ScopeConceptArgs a;
	a.action = ScopeConceptAction::Learn;
	a.name = "truth";
	a.model = model_file.string();
	a.standalone = true;

	int rc = cmd_scope_concept(paths, a);
	const auto t_end = std::chrono::steady_clock::now();
	watch_done.store(true);
	watcher.join();

	assert(rc != 0);
	assert(saw_crash.load());
	const auto post_crash_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t_end - t_crash).count();
	assert(post_crash_ms < 1500);
	const std::filesystem::path standalone_log =
		scope_dir.path() / ("cinder-serve-standalone-" + std::to_string(static_cast<long>(::getpid())) + ".log");
	assert(!std::filesystem::exists(standalone_log));
	::unsetenv("CINDER_SCOPE_DIR");
}

void test_signal_interrupt_cancellation_forwarding()
{
	/* Non-standalone SIGINT sends best-effort cancel POST */
	{
		InstallPaths paths;
		int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(lfd >= 0);
		int one = 1;
		::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr {};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port = 0;
		assert(::bind(lfd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		socklen_t alen = sizeof(addr);
		assert(::getsockname(lfd, reinterpret_cast<struct sockaddr *>(&addr), &alen) == 0);
		uint16_t port = ntohs(addr.sin_port);
		assert(::listen(lfd, 8) == 0);

		pthread_t main_tid = ::pthread_self();
		std::vector<MockHttpRequest> reqs;
		std::thread srv([&]() {
			bool signaled = false;
			for (int i = 0; i < 16; ++i) {
				int cfd = ::accept(lfd, nullptr, nullptr);
				if (cfd < 0)
					break;
				MockHttpRequest req;
				assert(recv_http_request(cfd, req));
				reqs.push_back(req);

				std::string status_line = "HTTP/1.1 200 OK\r\n";
				std::string body;
				bool done = false;
				if (req.path == "/scope/api/concept/learn") {
					status_line = "HTTP/1.1 202 Accepted\r\n";
					body = R"({"job":"job-sig-1","kind":"learn","name":"truth"})";
				} else if (req.path == "/scope/api/jobs") {
					body = R"({"latest":{"job":"job-sig-1","kind":"learn","name":"truth","phase":"probe","progress":0.3,"outcome":null},"jobs":[]})";
				} else if (req.path == "/scope/api/jobs/job-sig-1/cancel") {
					body = R"({"ok":true,"job":"job-sig-1","cancelled":true})";
					done = true;
				} else {
					body = "{}";
				}
				std::string resp = status_line +
					"Content-Type: application/json\r\n"
					"Content-Length: " + std::to_string(body.size()) + "\r\n"
					"Connection: close\r\n\r\n" + body;
				ssize_t wn = ::send(cfd, resp.data(), resp.size(), 0);
				(void)wn;
				::close(cfd);
				if (!signaled && req.path == "/scope/api/jobs") {
					signaled = true;
					std::this_thread::sleep_for(std::chrono::milliseconds(15));
					::pthread_kill(main_tid, SIGINT);
				}
				if (done)
					break;
			}
		});

		ScopeConceptArgs a;
		a.action = ScopeConceptAction::Learn;
		a.name = "truth";
		a.model = "qwen";
		a.url = "http://127.0.0.1:" + std::to_string(port);
		a.wait = true;
		int rc = cmd_scope_concept(paths, a);
		assert(rc == 130);

		srv.join();
		::close(lfd);
		assert(!reqs.empty());
		assert(reqs.back().method == "POST");
		assert(reqs.back().path == "/scope/api/jobs/job-sig-1/cancel");
	}

	/* Standalone SIGTERM tears down standalone child and cleans up log */
	{
		ScopedTempDir tmp("cinder_cli_sa_sig");
		ScopedTempDir scope_dir("cinder_cli_sa_sig_scope");
		::setenv("CINDER_SCOPE_DIR", scope_dir.path().c_str(), 1);

		const std::filesystem::path model_file = tmp.path() / "tiny.gguf";
		{
			std::ofstream mf(model_file);
			mf << "GGUF";
		}
		const std::filesystem::path marker_poll = tmp.path() / "poll_started.txt";
		const std::filesystem::path marker_sig = tmp.path() / "serve_sigterm.txt";
		const std::filesystem::path serve_bin = tmp.path() / "cinder-serve";
		{
			std::ofstream sf(serve_bin);
			sf << "#!/usr/bin/env python3\n"
			   << "import http.server, signal, sys\n"
			   << "args = sys.argv[1:]\n"
			   << "port = int(args[args.index('--port') + 1])\n"
			   << "def on_term(signum, frame):\n"
			   << "    with open(" << cinder::json_stringify(cinder::JsonValue(marker_sig.string())) << ", 'w') as f:\n"
			   << "        f.write('sigterm')\n"
			   << "    sys.exit(0)\n"
			   << "signal.signal(signal.SIGTERM, on_term)\n"
			   << "class H(http.server.BaseHTTPRequestHandler):\n"
			   << "    def log_message(self, *a): pass\n"
			   << "    def do_GET(self):\n"
			   << "        if self.path == '/health':\n"
			   << "            b = b'{\"status\":\"ok\"}'\n"
			   << "            self.send_response(200)\n"
			   << "        elif self.path == '/scope/api/jobs':\n"
			   << "            with open(" << cinder::json_stringify(cinder::JsonValue(marker_poll.string())) << ", 'w') as f:\n"
			   << "                f.write('1')\n"
			   << "            b = b'{\"latest\":{\"job\":\"sa-sig-1\",\"kind\":\"learn\",\"name\":\"truth\",\"phase\":\"probe\",\"progress\":0.2,\"outcome\":null},\"jobs\":[]}'\n"
			   << "            self.send_response(200)\n"
			   << "        else:\n"
			   << "            b = b'{}'\n"
			   << "            self.send_response(404)\n"
			   << "        self.send_header('Content-Length', str(len(b)))\n"
			   << "        self.end_headers()\n"
			   << "        self.wfile.write(b)\n"
			   << "    def do_POST(self):\n"
			   << "        n = int(self.headers.get('Content-Length', '0'))\n"
			   << "        _ = self.rfile.read(n)\n"
			   << "        b = b'{\"job\":\"sa-sig-1\",\"kind\":\"learn\",\"name\":\"truth\"}'\n"
			   << "        self.send_response(202)\n"
			   << "        self.send_header('Content-Length', str(len(b)))\n"
			   << "        self.end_headers()\n"
			   << "        self.wfile.write(b)\n"
			   << "http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()\n";
		}
		assert(::chmod(serve_bin.c_str(), 0755) == 0);

		pthread_t main_tid = ::pthread_self();
		std::thread killer([&]() {
			for (int i = 0; i < 200; ++i) {
				if (std::filesystem::exists(marker_poll)) {
					std::this_thread::sleep_for(std::chrono::milliseconds(15));
					::pthread_kill(main_tid, SIGTERM);
					return;
				}
				std::this_thread::sleep_for(std::chrono::milliseconds(10));
			}
		});

		InstallPaths paths;
		paths.libexec_dir = tmp.path().string();
		ScopeConceptArgs a;
		a.action = ScopeConceptAction::Learn;
		a.name = "truth";
		a.model = model_file.string();
		a.standalone = true;
		int rc = cmd_scope_concept(paths, a);
		killer.join();

		assert(rc == 128 + SIGTERM);
		assert(std::filesystem::exists(marker_sig));
		const std::filesystem::path standalone_log =
			scope_dir.path() / ("cinder-serve-standalone-" + std::to_string(static_cast<long>(::getpid())) + ".log");
		assert(!std::filesystem::exists(standalone_log));
		::unsetenv("CINDER_SCOPE_DIR");
	}
}
} /* namespace */

int main()
{
	test_parse_scope_cli_args();
	test_parse_base_url();
	test_build_scope_status_json();
	test_http_get_loopback();
	test_malformed_models_fallback();
	test_ipv6_base_url();
	test_unix_base_url();
	test_chunked_http_get_loopback();
	test_chat_map_entry_path_fallback();
	test_parse_wave2_scope_cli_args();
	test_cmd_scope_traces_end_to_end();
	test_cmd_scope_experts_end_to_end();
	test_cmd_scope_import_end_to_end();
	test_parse_wave4_scope_cli_args();
	test_http_post_loopback();
	test_cmd_scope_concept_end_to_end();
	test_cmd_scope_jlens_end_to_end();
	test_cmd_scope_jobs_end_to_end();
	test_cmd_scope_standalone_lifecycle();
	test_wait_missing_job_bounded_exit();
	test_standalone_crash_mid_wait_fast_and_log_cleanup();
	test_signal_interrupt_cancellation_forwarding();
	std::printf("test_cinder_scope_cli: all tests passed\n");
	return 0;
}
