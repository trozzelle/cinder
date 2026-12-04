/*
 * Cinder CLI unit tests: tests/test_cinder_scope_cli.cpp
 *
 * Offline, zero-GPU verification of `cinder scope` argument parsing,
 * loopback URL validation, status JSON assembly, and loopback HTTP GET
 * against an ephemeral TCP mock server.
 */

#include "cli/cinder_scope.h"
#include "json.h"

#include <arpa/inet.h>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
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
			const char *resp =
				"HTTP/1.1 200 OK\r\n"
				"Content-Type: application/json\r\n"
				"Content-Length: 15\r\n"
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
} /* namespace */

int main()
{
	test_parse_scope_cli_args();
	test_parse_base_url();
	test_build_scope_status_json();
	test_http_get_loopback();
	test_malformed_models_fallback();
	test_ipv6_base_url();
	test_chunked_http_get_loopback();
	test_chat_map_entry_path_fallback();
	std::printf("test_cinder_scope_cli: all tests passed\n");
	return 0;
}
