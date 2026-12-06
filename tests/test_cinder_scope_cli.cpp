/*
 * Cinder CLI unit tests: tests/test_cinder_scope_cli.cpp
 *
 * Offline, zero-GPU verification of `cinder scope` argument parsing,
 * loopback URL validation, status JSON assembly, and loopback HTTP GET
 * against an ephemeral TCP mock server.
 */

#include "cli/cinder_scope.h"
#include "scope_store.h"
#include "json.h"

#include <arpa/inet.h>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <filesystem>
#include <fstream>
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
		auto lenses = verify_store.list_lenses("test-model", L, D);
		assert(lenses.size() == 1u);
		assert(verify_store.count_concepts("test-model") == 1u);
	}
	/* Unregistered model without dims must fail */
	ScopeImportArgs imp_missing;
	imp_missing.metalscope_dir = ms_dir.path().string();
	imp_missing.model = "unregistered-model";
	assert(cmd_scope_import(imp_missing) != 0);

	/* Auto-resolved dims from registered ScopeModelRecord */
	{
		cinder::scope::ScopeStore store;
		std::string err;
		assert(store.open(scope_dir.path().string(), &err) == 0);
		cinder::scope::ScopeModelRecord rec;
		rec.model_id = "test-model";
		rec.checkpoint_id = "ckpt-test";
		rec.n_layers = L;
		rec.d_model = D;
		assert(store.upsert_model(rec, &err) == 0);
	}
	ScopeImportArgs imp_auto;
	imp_auto.metalscope_dir = ms_dir.path().string();
	imp_auto.model = "test-model";
	assert(cmd_scope_import(imp_auto) == 0);

	::unsetenv("CINDER_SCOPE_DIR");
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
	test_parse_wave2_scope_cli_args();
	test_cmd_scope_traces_end_to_end();
	test_cmd_scope_experts_end_to_end();
	test_cmd_scope_import_end_to_end();
	std::printf("test_cinder_scope_cli: all tests passed\n");
	return 0;
}
