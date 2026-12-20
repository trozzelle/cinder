/*
 * Cinder tests: tests/test_cinder_mcp.cpp
 *
 * Offline tests for `cinder mcp`: CLI argument parsing, all 12 tools and 2
 * resources against a mocked McpBackendOps, --read-only enforcement, API-key
 * secrecy, and live loopback TCP + AF_UNIX end-to-end stdio sessions.
 */

#include "cli/cinder_mcp.h"
#include "cli/cinder_mcp_protocol.h"
#include "cli/cinder_speak.h"
#include "cli/cinder_transcribe.h"
#include "gguf.h"
#include "json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <set>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder;
using namespace cinder::cli;

namespace
{

constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

/* ---------------------------------------------------------------------------------------------
 * Generic helpers
 * ------------------------------------------------------------------------------------------- */

JsonValue must_parse(const std::string &s)
{
	JsonValue v;
	std::string err;
	if (json_parse(s, v, &err) != 0) {
		std::fprintf(stderr, "json_parse failed: %s\ninput: %.200s\n", err.c_str(),
		             s.c_str());
		std::abort();
	}
	return v;
}

const JsonValue &at(const JsonValue &v, const char *key)
{
	const JsonValue *c = v.find(key);
	if (!c) {
		std::fprintf(stderr, "missing JSON key '%s' in %.300s\n", key,
		             json_stringify(v).c_str());
		std::abort();
	}
	return *c;
}

bool has(const JsonValue &v, const char *key)
{
	return v.find(key) != nullptr;
}

struct EnvGuard {
	std::string name;
	std::string old;
	bool had = false;
	EnvGuard(const char *n, const char *value) : name(n)
	{
		if (const char *o = std::getenv(n)) {
			had = true;
			old = o;
		}
		if (value)
			::setenv(n, value, 1);
		else
			::unsetenv(n);
	}
	~EnvGuard()
	{
		if (had)
			::setenv(name.c_str(), old.c_str(), 1);
		else
			::unsetenv(name.c_str());
	}
};

struct TempDir {
	std::string path;
	TempDir()
	{
		char tmpl[] = "/tmp/cndr_mcp_XXXXXX";
		const char *d = ::mkdtemp(tmpl);
		assert(d != nullptr);
		path = d;
	}
	~TempDir()
	{
		std::error_code ec;
		std::filesystem::remove_all(path, ec);
	}
	TempDir(const TempDir &) = delete;
	TempDir &operator=(const TempDir &) = delete;
};

void write_file(const std::string &path, const std::string &data)
{
	std::ofstream f(path, std::ios::binary);
	f.write(data.data(), static_cast<std::streamsize>(data.size()));
	assert(f.good());
}

std::string read_file(const std::string &path)
{
	std::ifstream f(path, std::ios::binary);
	std::ostringstream ss;
	ss << f.rdbuf();
	return ss.str();
}

std::vector<std::string> list_dir(const std::string &path)
{
	std::vector<std::string> out;
	DIR *d = ::opendir(path.c_str());
	assert(d != nullptr);
	while (const dirent *e = ::readdir(d)) {
		const std::string n = e->d_name;
		if (n != "." && n != "..")
			out.push_back(n);
	}
	::closedir(d);
	std::sort(out.begin(), out.end());
	return out;
}

std::string base64_decode(const std::string &in)
{
	auto val = [](char c) -> int {
		if (c >= 'A' && c <= 'Z')
			return c - 'A';
		if (c >= 'a' && c <= 'z')
			return c - 'a' + 26;
		if (c >= '0' && c <= '9')
			return c - '0' + 52;
		if (c == '+')
			return 62;
		if (c == '/')
			return 63;
		return -1;
	};
	std::string out;
	uint32_t acc = 0u;
	int bits = 0;
	for (const char c : in) {
		if (c == '=')
			break;
		const int v = val(c);
		assert(v >= 0);
		acc = (acc << 6) | static_cast<uint32_t>(v);
		bits += 6;
		if (bits >= 8) {
			bits -= 8;
			out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
		}
	}
	return out;
}

/* Run fn with fd 2 redirected to a temp file; returns what was written to stderr. */
std::string capture_stderr(const std::function<void()> &fn)
{
	char tmpl[] = "/tmp/cndr_mcp_err_XXXXXX";
	const int fd = ::mkstemp(tmpl);
	assert(fd >= 0);
	std::fflush(stderr);
	const int saved = ::dup(STDERR_FILENO);
	assert(saved >= 0);
	assert(::dup2(fd, STDERR_FILENO) >= 0);
	fn();
	std::fflush(stderr);
	assert(::dup2(saved, STDERR_FILENO) >= 0);
	::close(saved);
	::close(fd);
	const std::string out = read_file(tmpl);
	(void)::unlink(tmpl);
	return out;
}

/* Minimal valid 2-layer F32 Qwen3 GGUF (d = 64) used as a synthetic checkpoint. */
void write_tiny_gguf(const std::string &path)
{
	std::vector<uint8_t> out;
	auto push_pod = [&](auto v) {
		uint8_t b[sizeof(v)];
		std::memcpy(b, &v, sizeof(v));
		out.insert(out.end(), b, b + sizeof(v));
	};
	auto push_str = [&](const std::string &s) {
		push_pod(static_cast<uint64_t>(s.size()));
		out.insert(out.end(), s.begin(), s.end());
	};
	auto add_kv_str = [&](const std::string &k, const std::string &v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::String));
		push_str(v);
	};
	auto add_kv_u32 = [&](const std::string &k, uint32_t v) {
		push_str(k);
		push_pod(static_cast<uint32_t>(GgufValType::Uint32));
		push_pod(v);
	};
	const uint64_t d = 64u, d_ff = 128u, hd = 32u, nh = 2u, nkv = 2u, vocab = 32u;
	std::vector<std::pair<std::string, std::vector<uint64_t>>> tensors = {
		{"token_embd.weight", {d, vocab}},
		{"output_norm.weight", {d}},
	};
	for (uint32_t l = 0u; l < 2u; ++l) {
		const std::string p = "blk." + std::to_string(l) + ".";
		tensors.push_back({p + "attn_norm.weight", {d}});
		tensors.push_back({p + "ffn_norm.weight", {d}});
		tensors.push_back({p + "attn_q.weight", {d, nh * hd}});
		tensors.push_back({p + "attn_k.weight", {d, nkv * hd}});
		tensors.push_back({p + "attn_v.weight", {d, nkv * hd}});
		tensors.push_back({p + "attn_output.weight", {nh * hd, d}});
		tensors.push_back({p + "ffn_gate.weight", {d, d_ff}});
		tensors.push_back({p + "ffn_up.weight", {d, d_ff}});
		tensors.push_back({p + "ffn_down.weight", {d_ff, d}});
	}
	push_pod(static_cast<uint32_t>(0x46554747u));
	push_pod(static_cast<uint32_t>(3u));
	push_pod(static_cast<uint64_t>(tensors.size()));
	push_pod(static_cast<uint64_t>(7u));
	add_kv_str("general.architecture", "qwen3");
	add_kv_u32("qwen3.block_count", 2u);
	add_kv_u32("qwen3.embedding_length", static_cast<uint32_t>(d));
	add_kv_u32("qwen3.feed_forward_length", static_cast<uint32_t>(d_ff));
	add_kv_u32("qwen3.attention.head_count", static_cast<uint32_t>(nh));
	add_kv_u32("qwen3.attention.head_count_kv", static_cast<uint32_t>(nkv));
	add_kv_u32("qwen3.attention.key_length", static_cast<uint32_t>(hd));
	size_t rel = 0u;
	for (const auto &t : tensors) {
		uint64_t n = 1u;
		for (uint64_t v : t.second)
			n *= v;
		push_str(t.first);
		push_pod(static_cast<uint32_t>(t.second.size()));
		for (uint64_t v : t.second)
			push_pod(v);
		push_pod(static_cast<uint32_t>(GgmlType::F32));
		push_pod(static_cast<uint64_t>(rel));
		rel = (rel + static_cast<size_t>(n) * sizeof(float) + 31u) & ~size_t{31u};
	}
	while ((out.size() % 32u) != 0u)
		out.push_back(0u);
	out.resize(out.size() + rel, 0u);
	std::ofstream f(path, std::ios::binary);
	f.write(reinterpret_cast<const char *>(out.data()),
	        static_cast<std::streamsize>(out.size()));
	assert(f.good());
}

/* ---------------------------------------------------------------------------------------------
 * Mocked-backend fixture
 * ------------------------------------------------------------------------------------------- */

struct Call {
	std::string method;
	std::string path;
	std::string content_type;
	std::string body;
	std::string bearer;
};

using Route = std::function<int(const Call &, HttpResponse &, std::string *err)>;

struct ToolOut {
	bool is_error = false;
	std::string text;
	bool has_structured = false;
	JsonValue structured;
};

struct Fixture {
	McpCliOptions opts;
	McpBackendOps ops;
	InstallPaths paths;
	std::vector<Call> calls;
	Route route; /* unset => connection refused */
	std::vector<CachedModel> cached;
	std::string model_path; /* returned by resolve_model("tiny") */
	HardwareProfile hw;
	bool last_skip_hip = false;
	int daemon_rc = -ENOENT;
	DaemonTelemetry daemon;
	DoctorProbes doctor_probes;
	McpServer server;

	static McpServerConfig make_cfg(bool read_only)
	{
		McpServerConfig c;
		c.read_only = read_only;
		return c;
	}

	explicit Fixture(bool read_only = false, const std::string &api_key = "")
	    : server(make_cfg(read_only))
	{
		opts.url = "http://127.0.0.1:18080";
		opts.api_key = api_key;
		opts.models_dir = "/tmp/cndr-mcp-test-models";
		opts.read_only = read_only;
		opts.timeout_ms = 30000;
		hw.host_ram_bytes = 64ull * kGiB;
		hw.metal_working_set_bytes = 48ull * kGiB;
		doctor_probes.is_arm64 = []() { return true; };
		doctor_probes.macrdna_prefix = []() { return std::string("/opt/macrdna"); };
		doctor_probes.file_exists = [](const std::string &) { return true; };
		doctor_probes.run_cmd = [](const std::vector<std::string> &, std::string &out) {
			out = "System Integrity Protection status: enabled.\n";
			return 0;
		};
		doctor_probes.query_daemon = [this](const std::string &, DaemonTelemetry *t) {
			if (t)
				*t = daemon;
			return daemon_rc;
		};

		ops.http_get = [this](const std::string &url, const HttpRequestOptions &o,
		                      HttpResponse &out, std::string *err) {
			return dispatch("GET", url, "", "", o, out, err);
		};
		ops.http_post_json = [this](const std::string &url, const std::string &body,
		                            const HttpRequestOptions &o, HttpResponse &out,
		                            std::string *err) {
			return dispatch("POST", url, "application/json", body, o, out, err);
		};
		ops.http_post_raw = [this](const std::string &url, const std::string &ct,
		                           const std::string &body, const HttpRequestOptions &o,
		                           HttpResponse &out, std::string *err) {
			return dispatch("POST", url, ct, body, o, out, err);
		};
		ops.probe_daemon = [this](const std::string &, DaemonTelemetry *t, int) {
			if (t)
				*t = daemon;
			return daemon_rc;
		};
		ops.make_doctor_probes = [this]() { return doctor_probes; };
		ops.list_models = [this](const std::string &) { return cached; };
		ops.resolve_model = [this](const std::string &arg, const std::string &) {
			return arg == "tiny" ? model_path : std::string();
		};
		ops.probe_hardware = [this](bool skip_hip) {
			last_skip_hip = skip_hip;
			return hw;
		};
		ops.pull_model = [](const PullModelOptions &, const PullProgressCallback &,
		                    CachedModel *, std::vector<std::string> *, std::string *err) {
			if (err)
				*err = "pull not mocked";
			return -EIO;
		};
		register_cinder_mcp_server(server, paths, opts, ops);
		rpc("initialize", R"({"protocolVersion":"2025-06-18"})");
	}

	/* Re-register after the test replaced an op (ops are captured at registration time). */
	void reregister()
	{
		server = McpServer(make_cfg(opts.read_only));
		register_cinder_mcp_server(server, paths, opts, ops);
		rpc("initialize", R"({"protocolVersion":"2025-06-18"})");
	}

	int dispatch(const char *method, const std::string &url, const std::string &ct,
	             const std::string &body, const HttpRequestOptions &o, HttpResponse &out,
	             std::string *err)
	{
		assert(url.compare(0u, opts.url.size(), opts.url) == 0);
		Call c;
		c.method = method;
		c.path = url.substr(opts.url.size());
		c.content_type = ct;
		c.body = body;
		c.bearer = o.bearer_token;
		calls.push_back(c);
		out = HttpResponse{};
		if (!route) {
			if (err)
				*err = "connect '127.0.0.1': Connection refused";
			return -ECONNREFUSED;
		}
		return route(c, out, err);
	}

	JsonValue rpc(const std::string &method, const std::string &params_json = "{}")
	{
		static int next_id = 100;
		const std::string req = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(next_id++) +
		                        ",\"method\":\"" + method + "\",\"params\":" + params_json +
		                        "}";
		auto reply = server.handle_message(must_parse(req));
		assert(reply.has_value());
		return *reply;
	}

	ToolOut call(const std::string &name, const std::string &args_json = "{}")
	{
		const std::string params =
			"{\"name\":\"" + name + "\",\"arguments\":" + args_json + "}";
		const JsonValue reply = rpc("tools/call", params);
		assert(!has(reply, "error"));
		const JsonValue &res = at(reply, "result");
		ToolOut o;
		o.is_error = at(res, "isError").as_bool();
		o.text = at(at(res, "content").as_array()[0], "text").as_string();
		if (const JsonValue *s = res.find("structuredContent")) {
			o.has_structured = true;
			o.structured = *s;
		}
		return o;
	}

	std::vector<Call> calls_to(const std::string &path) const
	{
		std::vector<Call> out;
		for (const Call &c : calls) {
			if (c.path == path)
				out.push_back(c);
		}
		return out;
	}
};

void reply(HttpResponse &out, int status, const std::string &body)
{
	out.status = status;
	out.body = body;
}

/* Route that serves a few standard JSON endpoints and delegates the rest. */
Route make_route(std::function<int(const Call &, HttpResponse &)> fn)
{
	return [fn](const Call &c, HttpResponse &out, std::string *) { return fn(c, out); };
}

/* ---------------------------------------------------------------------------------------------
 * Tests: CLI parsing
 * ------------------------------------------------------------------------------------------- */

void test_cli_arg_parsing()
{
	EnvGuard e1("CINDER_URL", nullptr);
	EnvGuard e2("CINDER_API_KEY", nullptr);
	EnvGuard e3("CINDER_MODELS_DIR", nullptr);

	McpCliOptions o;
	std::string err;

	/* Defaults. */
	assert(parse_mcp_cli_args({}, o, err) == 0);
	assert(o.url == "http://127.0.0.1:18080");
	assert(o.api_key.empty());
	assert(o.models_dir == default_models_dir());
	assert(!o.read_only && !o.show_help);
	assert(o.timeout_ms == 300000);

	/* URL forms. */
	assert(parse_mcp_cli_args({"--url", "http://10.1.2.3:9000/"}, o, err) == 0);
	assert(o.url == "http://10.1.2.3:9000");
	assert(parse_mcp_cli_args({"--url=http://localhost:7"}, o, err) == 0);
	assert(o.url == "http://localhost:7");
	assert(parse_mcp_cli_args({"--url", "unix:/tmp/x.sock"}, o, err) == 0);
	assert(o.url == "http+unix://%2Ftmp%2Fx.sock");
	assert(parse_mcp_cli_args({"--url", "http+unix://%2Ftmp%2Fy.sock"}, o, err) == 0);
	assert(o.url == "http+unix://%2Ftmp%2Fy.sock");

	/* Other flags. */
	assert(parse_mcp_cli_args({"--api-key", "k1", "--models-dir", "/m", "--read-only",
	                           "--timeout-ms", "1000"},
	                          o, err) == 0);
	assert(o.api_key == "k1" && o.models_dir == "/m" && o.read_only && o.timeout_ms == 1000);
	assert(parse_mcp_cli_args({"--timeout-ms=3600000", "--api-key=k2"}, o, err) == 0);
	assert(o.timeout_ms == 3600000 && o.api_key == "k2");

	/* Environment fallbacks, overridden by flags. */
	{
		EnvGuard u("CINDER_URL", "http://192.168.0.9:1234/");
		EnvGuard k("CINDER_API_KEY", "envkey");
		EnvGuard d("CINDER_MODELS_DIR", "/env/models");
		assert(parse_mcp_cli_args({}, o, err) == 0);
		assert(o.url == "http://192.168.0.9:1234" && o.api_key == "envkey" &&
		       o.models_dir == "/env/models");
		assert(parse_mcp_cli_args({"--url", "http://flag:1", "--api-key", "flagkey",
		                           "--models-dir", "/flag"},
		                          o, err) == 0);
		assert(o.url == "http://flag:1" && o.api_key == "flagkey" &&
		       o.models_dir == "/flag");
	}
	{
		EnvGuard u("CINDER_URL", "ftp://nope");
		assert(parse_mcp_cli_args({}, o, err) == -EINVAL);
		assert(err.find("CINDER_URL") != std::string::npos);
		/* An explicit --url wins over a bad environment value. */
		assert(parse_mcp_cli_args({"--url", "http://ok:1"}, o, err) == 0);
		/* --help never consults the environment. */
		assert(parse_mcp_cli_args({"--help"}, o, err) == 0 && o.show_help);
	}

	/* Rejections. */
	const std::vector<std::vector<std::string>> bad = {
		{"--url", "ftp://x"},
		{"--url", "http://h:99999"},
		{"--url", "http://h:1/?q=1"},
		{"--url", "http://h:1/#f"},
		{"--url", "unix:"},
		{"--url"},
		{"--url="},
		{"--api-key", "has space"},
		{"--api-key", "line\nbreak"},
		{"--timeout-ms", "999"},
		{"--timeout-ms", "3600001"},
		{"--timeout-ms", "abc"},
		{"--timeout-ms", "12x"},
		{"--timeout-ms"},
		{"--bogus"},
		{"positional"},
		{"--read-only=1"},
	};
	for (const auto &args : bad) {
		McpCliOptions bo;
		std::string berr;
		assert(parse_mcp_cli_args(args, bo, berr) == -EINVAL);
		assert(!berr.empty());
	}

	/* Help. */
	assert(parse_mcp_cli_args({"-h"}, o, err) == 0 && o.show_help);
	assert(parse_mcp_cli_args({"--read-only", "--help"}, o, err) == 0 && o.show_help);

	std::printf("[PASS] test_cli_arg_parsing\n");
}

/* ---------------------------------------------------------------------------------------------
 * Tests: catalog and diagnostics
 * ------------------------------------------------------------------------------------------- */

void test_registration_surface()
{
	Fixture f;
	const JsonValue tl = f.rpc("tools/list");
	std::set<std::string> names;
	for (const JsonValue &t : at(at(tl, "result"), "tools").as_array()) {
		names.insert(at(t, "name").as_string());
		assert(at(t, "inputSchema").is_object());
		assert(at(at(t, "inputSchema"), "type").as_string() == "object");
		assert(!at(t, "description").as_string().empty());
	}
	const std::set<std::string> expect = {
		"cinder_list_models", "cinder_model_info",   "cinder_status",
		"cinder_doctor",      "cinder_chat",         "cinder_embed",
		"cinder_rerank",      "cinder_transcribe",   "cinder_speak",
		"cinder_load_model",  "cinder_unload_model", "cinder_pull_model",
	};
	assert(names == expect);

	/* Verify cinder_model_info schema exposes all canonical mode/policy/kv_type enum values. */
	{
		bool checked_model_info_schema = false;
		auto enum_set = [](const JsonValue &prop) {
			std::set<std::string> out;
			for (const JsonValue &v : at(prop, "enum").as_array())
				out.insert(v.as_string());
			return out;
		};
		for (const JsonValue &t : at(at(tl, "result"), "tools").as_array()) {
			if (at(t, "name").as_string() != "cinder_model_info")
				continue;
			checked_model_info_schema = true;
			const JsonValue &props = at(at(t, "inputSchema"), "properties");
			const auto modes = enum_set(at(props, "mode"));
			const auto policies = enum_set(at(props, "auto_policy"));
			const auto kv_types = enum_set(at(props, "kv_type"));
			assert(modes.count("auto") == 1u);
			assert(modes.count("single-cuda") == 1u);
			assert(modes.count("speculative") == 1u);
			assert(policies.count("prefill-first") == 1u);
			assert(kv_types.count("tq4") == 1u);
			assert(kv_types.count("tq3") == 1u);
			assert(kv_types.count("f8_e4m3") == 1u);
		}
		assert(checked_model_info_schema);
	}

	/* Verify speak/unload/pull annotations reflect read-write vs --read-only accurately. */
	for (const JsonValue &t : at(at(tl, "result"), "tools").as_array()) {
		const std::string &n = at(t, "name").as_string();
		const JsonValue &a = at(t, "annotations");
		if (n == "cinder_speak") {
			assert(!at(a, "readOnlyHint").as_bool(true));
			assert(at(a, "destructiveHint").as_bool(false));
		} else if (n == "cinder_unload_model") {
			assert(!at(a, "readOnlyHint").as_bool(true));
			assert(at(a, "destructiveHint").as_bool(false));
		} else if (n == "cinder_pull_model") {
			assert(!at(a, "readOnlyHint").as_bool(true));
			assert(at(a, "openWorldHint").as_bool(false));
		}
	}
	{
		Fixture ro(/*read_only=*/true);
		const JsonValue rtl = ro.rpc("tools/list");
		bool saw_speak = false;
		for (const JsonValue &t : at(at(rtl, "result"), "tools").as_array()) {
			if (at(t, "name").as_string() == "cinder_speak") {
				saw_speak = true;
				const JsonValue &a = at(t, "annotations");
				assert(at(a, "readOnlyHint").as_bool(false));
				assert(!at(a, "destructiveHint").as_bool(true));
			}
		}
		assert(saw_speak);
	}

	const JsonValue rl = f.rpc("resources/list");
	std::set<std::string> uris;
	for (const JsonValue &r : at(at(rl, "result"), "resources").as_array())
		uris.insert(at(r, "uri").as_string());
	assert((uris == std::set<std::string>{"cinder://models", "cinder://status"}));

	std::printf("[PASS] test_registration_surface\n");
}

void test_list_models_tool()
{
	Fixture f;
	CachedModel m1;
	m1.id = "mlx-community/Tiny-4bit";
	m1.dir_name = "mlx-community--Tiny-4bit";
	m1.format = "mlx";
	m1.weight_format = "MLX";
	m1.entry_path = "/m/mlx-community--Tiny-4bit";
	m1.total_bytes = 1234u;
	CachedModel m2;
	m2.id = "owner/repo:Q4_K_M";
	m2.format = "gguf";
	m2.weight_format = "GGUF";
	f.cached = {m1, m2};
	f.route = make_route([](const Call &c, HttpResponse &out) {
		assert(c.method == "GET" && c.path == "/v1/models");
		reply(out, 200, R"({"object":"list","data":[{"id":"srv-a"},{"id":"srv-b"}]})");
		return 0;
	});

	ToolOut r = f.call("cinder_list_models");
	assert(!r.is_error && r.has_structured);
	assert(at(r.structured, "models_dir").as_string() == f.opts.models_dir);
	assert(at(r.structured, "cached").as_array().size() == 2u);
	assert(at(at(r.structured, "cached").as_array()[0], "id").as_string() == m1.id);
	assert(at(at(r.structured, "cached").as_array()[0], "total_bytes").as_int() == 1234);
	assert(at(r.structured, "server_url").as_string() == f.opts.url);
	assert(at(r.structured, "server_reachable").as_bool());
	assert(at(r.structured, "served").as_array().size() == 2u);
	assert(at(at(r.structured, "served").as_array()[1], "id").as_string() == "srv-b");
	assert(json_stringify(must_parse(r.text)) == json_stringify(r.structured));

	/* include_remote=false never touches the network. */
	f.calls.clear();
	r = f.call("cinder_list_models", R"({"include_remote":false})");
	assert(!r.is_error && f.calls.empty());
	assert(!has(r.structured, "server_reachable") && !has(r.structured, "served"));
	assert(at(r.structured, "cached").as_array().size() == 2u);

	/* Wrong type. */
	r = f.call("cinder_list_models", R"({"include_remote":"yes"})");
	assert(r.is_error && r.text.find("include_remote") != std::string::npos);

	/* Offline server: still ok, reports unreachable with a hint. */
	f.route = nullptr;
	r = f.call("cinder_list_models");
	assert(!r.is_error);
	assert(!at(r.structured, "server_reachable").as_bool());
	assert(at(r.structured, "served").as_array().empty());
	assert(at(r.structured, "cached").as_array().size() == 2u);
	assert(at(r.structured, "server_error").as_string().find("--url") != std::string::npos);

	/* Reachable but rejecting: reachable true, error surfaced. */
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 401, R"({"error":{"message":"invalid api key"}})");
		return 0;
	});
	r = f.call("cinder_list_models");
	assert(!r.is_error && at(r.structured, "server_reachable").as_bool());
	assert(at(r.structured, "server_error").as_string().find("401") != std::string::npos);

	std::printf("[PASS] test_list_models_tool\n");
}

void test_model_info_tool()
{
	TempDir td;
	const std::string gguf = td.path + "/tiny.gguf";
	write_tiny_gguf(gguf);
	write_file(td.path + "/garbage.gguf", "not a gguf file at all");

	Fixture f;
	f.model_path = gguf;

	ToolOut r = f.call("cinder_model_info", R"({"model":"tiny"})");
	assert(!r.is_error && r.has_structured);
	assert(at(r.structured, "fits").as_bool());
	assert(at(r.structured, "model_id").as_string() == "tiny");
	assert(at(r.structured, "resolved_path").as_string() == gguf);
	assert(at(at(r.structured, "model"), "n_layers").as_int() == 2);
	assert(at(at(r.structured, "model"), "arch").as_string() == "qwen3");
	assert(at(at(r.structured, "model"), "total_weight_bytes").as_int() > 0);
	assert(at(r.structured, "reason").is_string());
	const int64_t kv_f16 = at(at(r.structured, "model"), "kv_bytes_per_token").as_int();
	assert(kv_f16 > 0);
	assert(!f.last_skip_hip);

	r = f.call("cinder_model_info",
	           R"({"model":"tiny","mode":"single-metal","context_len":4096,"kv_type":"q8_0"})");
	assert(!r.is_error);
	assert(at(r.structured, "mode").as_string() == "single-metal");
	assert(at(r.structured, "resolved_context_len").as_int() == 4096);
	assert(at(at(r.structured, "model"), "kv_bytes_per_token").as_int() < kv_f16);

	r = f.call("cinder_model_info", R"({"model":"tiny","auto_policy":"metal-only"})");
	assert(!r.is_error && f.last_skip_hip);

	r = f.call("cinder_model_info", R"({"model":"tiny","auto_policy":"prefill-first"})");
	assert(!r.is_error);

	/* CUDA-capable hardware profile: single-cuda and cuda-first resolve cleanly. */
	{
		Fixture fc;
		fc.model_path = gguf;
		fc.hw.hip_available = false;
		ExternalGpuInfo cuda0;
		cuda0.id = "cuda:0";
		cuda0.kind = GpuChoice::Cuda;
		cuda0.device_index = 0u;
		cuda0.online = true;
		cuda0.vram_total_bytes = 24ull * kGiB;
		cuda0.vram_free_bytes = 23ull * kGiB;
		fc.hw.external_gpus = {cuda0};

		auto rc = fc.call("cinder_model_info", R"({"model":"tiny","mode":"single-cuda"})");
		assert(!rc.is_error && at(rc.structured, "fits").as_bool());
		assert(at(rc.structured, "mode").as_string() == "single-cuda");

		auto rp = fc.call("cinder_model_info",
		                  R"({"model":"tiny","auto_policy":"cuda-first"})");
		assert(!rp.is_error && at(rp.structured, "fits").as_bool());
		assert(at(rp.structured, "mode").as_string() == "single-cuda");

		/* Explicit single-hip with auto_policy=cuda-first on dual HIP+CUDA keeps HIP. */
		ExternalGpuInfo hip0;
		hip0.id = "hip:0";
		hip0.kind = GpuChoice::Hip;
		hip0.device_index = 0u;
		hip0.online = true;
		hip0.vram_total_bytes = 32ull * kGiB;
		hip0.vram_free_bytes = 31ull * kGiB;
		fc.hw.external_gpus = {hip0, cuda0};
		auto rh = fc.call(
			"cinder_model_info",
			R"({"model":"tiny","mode":"single-hip","auto_policy":"cuda-first"})");
		assert(!rh.is_error && at(rh.structured, "fits").as_bool());
		assert(at(rh.structured, "mode").as_string() == "single-hip");
	}

	for (const char *kv : {"f8_e4m3", "tq4", "tq3"}) {
		r = f.call("cinder_model_info",
		           std::string(R"({"model":"tiny","mode":"single-metal","kv_type":")") +
		                   kv + R"("})");
		assert(!r.is_error);
		assert(at(at(r.structured, "model"), "kv_bytes_per_token").as_int() < kv_f16);
	}

	r = f.call("cinder_model_info", R"({"model":"tiny","mode":"single-cuda"})");
	assert(!r.is_error && !at(r.structured, "fits").as_bool());
	assert(at(r.structured, "reason").as_string().find("single-cuda") != std::string::npos);

	/* Domain errors. */
	r = f.call("cinder_model_info", R"({"model":"nope"})");
	assert(r.is_error && r.text.find("not found") != std::string::npos);
	f.model_path = td.path + "/garbage.gguf";
	r = f.call("cinder_model_info", R"({"model":"tiny"})");
	assert(r.is_error && r.text.find("cannot inspect") != std::string::npos);
	f.model_path = gguf;

	/* Argument validation. */
	const char *bad_args[] = {
		R"({})",
		R"({"model":""})",
		R"({"model":5})",
		R"({"model":"tiny","mode":"bogus"})",
		R"({"model":"tiny","auto_policy":"fastest"})",
		R"({"model":"tiny","kv_type":"q2"})",
		R"({"model":"tiny","context_len":-1})",
		R"({"model":"tiny","context_len":"big"})",
		R"({"model":"tiny","context_len":1.5})",
	};
	for (const char *a : bad_args) {
		r = f.call("cinder_model_info", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}

	std::printf("[PASS] test_model_info_tool\n");
}

void test_status_tool()
{
	Fixture f;
	f.hw.hip_available = true;
	f.hw.hip_vram_total_bytes = 32ull * kGiB;
	f.hw.hip_vram_free_bytes = 30ull * kGiB;
	f.daemon_rc = 0;
	f.daemon.product_name = "Radeon AI PRO R9700";
	f.daemon.gfx_target = "gfx1201";
	f.daemon.has_temp = true;
	f.daemon.gpu_temp_c = 41.5;
	f.daemon.has_mem = true;
	f.daemon.vram_total_bytes = 32ull * kGiB;
	f.daemon.vram_used_bytes = 2ull * kGiB;
	f.daemon.active_clients = 3u;
	f.route = make_route([](const Call &c, HttpResponse &out) {
		if (c.path == "/health")
			reply(out, 200, R"({"status":"ok"})");
		else if (c.path == "/v1/status")
			reply(out, 200, R"({"phase":"ready","model":"srv-a"})");
		else
			reply(out, 404, "{}");
		return 0;
	});

	ToolOut r = f.call("cinder_status");
	assert(!r.is_error && r.has_structured);
	const JsonValue &hw = at(r.structured, "hardware");
	assert(at(hw, "host_ram_bytes").as_int() == static_cast<int64_t>(64ull * kGiB));
	assert(at(hw, "hip_available").as_bool());
	const JsonValue &d = at(r.structured, "macrdnad");
	assert(at(d, "daemon_online").as_bool());
	assert(at(d, "product_name").as_string() == "Radeon AI PRO R9700");
	assert(at(d, "gpu_temp_c").as_double() == 41.5);
	assert(at(d, "active_clients").as_int() == 3);
	const JsonValue &s = at(r.structured, "server");
	assert(at(s, "reachable").as_bool() && at(s, "url").as_string() == f.opts.url);
	assert(at(at(s, "health"), "status").as_string() == "ok");
	assert(at(at(s, "status"), "phase").as_string() == "ready");

	/* Single-model server without /v1/status: still reachable, status carries the HTTP code. */
	f.route = make_route([](const Call &c, HttpResponse &out) {
		if (c.path == "/health")
			reply(out, 200, "ok");
		else
			reply(out, 404, R"({"error":"not found"})");
		return 0;
	});
	r = f.call("cinder_status");
	assert(!r.is_error);
	assert(at(at(r.structured, "server"), "health").as_string() == "ok");
	assert(at(at(at(r.structured, "server"), "status"), "http_status").as_int() == 404);

	/* Everything offline: graceful degradation, not an error. */
	f.route = nullptr;
	f.daemon_rc = -ENOENT;
	f.hw.hip_available = false;
	f.calls.clear();
	r = f.call("cinder_status");
	assert(!r.is_error);
	assert(!at(at(r.structured, "macrdnad"), "daemon_online").as_bool());
	assert(at(at(r.structured, "macrdnad"), "error").is_string());
	assert(!at(at(r.structured, "server"), "reachable").as_bool());
	assert(at(at(r.structured, "server"), "error").as_string().find("--url") !=
	       std::string::npos);
	assert(at(at(r.structured, "server"), "health").is_null());
	assert(f.calls.size() == 1u); /* no /v1/status probe after /health failed */
	assert(!at(at(r.structured, "hardware"), "hip_available").as_bool());

	std::printf("[PASS] test_status_tool\n");
}

void test_doctor_tool()
{
	EnvGuard ch("CINDER_HIP_LIB", nullptr);
	EnvGuard mh("MACRDNA_HIP_LIB", nullptr);
	EnvGuard hs("CINDER_HSACO", nullptr);

	Fixture f;
	f.paths.mode = LayoutMode::Installed;
	f.paths.root = "/opt/cinder";
	f.paths.bin_dir = "/opt/cinder/bin";
	f.paths.libexec_dir = "/opt/cinder/libexec/cinder";
	f.paths.lib_dir = "/opt/cinder/lib";
	f.paths.share_dir = "/opt/cinder/share/cinder";
	f.reregister();
	f.daemon_rc = 0;
	ToolOut r = f.call("cinder_doctor");
	assert(!r.is_error && r.has_structured);
	assert(at(r.structured, "ok").as_bool());
	const auto &checks = at(r.structured, "checks").as_array();
	assert(checks.size() == 4u);
	assert(at(checks[0], "name").as_string() == "host");
	assert(at(checks[3], "name").as_string() == "macrdnad");
	assert(at(checks[3], "status").as_string() == "pass");

	/* A failing check is reported in the payload; the tool itself still succeeds. */
	f.doctor_probes.macrdna_prefix = []() { return std::string(); };
	f.doctor_probes.file_exists = [](const std::string &p) {
		return p.find("r9700_ops.hsaco") == std::string::npos;
	};
	f.daemon_rc = -ENOENT;
	r = f.call("cinder_doctor");
	assert(!r.is_error);
	assert(!at(r.structured, "ok").as_bool());
	bool saw_fail = false;
	bool saw_fix = false;
	for (const JsonValue &c : at(r.structured, "checks").as_array()) {
		saw_fail = saw_fail || at(c, "status").as_string() == "fail";
		saw_fix = saw_fix || has(c, "fix");
	}
	assert(saw_fail && saw_fix);

	std::printf("[PASS] test_doctor_tool\n");
}

/* ---------------------------------------------------------------------------------------------
 * Tests: inference tools
 * ------------------------------------------------------------------------------------------- */

void test_chat_tool()
{
	Fixture f;
	std::string chat_body;
	f.route = make_route([&](const Call &c, HttpResponse &out) {
		if (c.path == "/v1/models") {
			reply(out, 200, R"({"data":[{"id":"mock-model"},{"id":"other"}]})");
		} else if (c.path == "/v1/chat/completions") {
			chat_body = c.body;
			reply(out, 200,
			      R"({"model":"mock-model","choices":[{"message":{"role":"assistant","content":"Hello!","reasoning_content":"thinking"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}})");
		} else {
			reply(out, 404, "{}");
		}
		return 0;
	});

	ToolOut r = f.call(
		"cinder_chat",
		R"({"prompt":"Say hi","system":"Be terse","temperature":0.2,"top_p":0.9,"max_tokens":64,"reasoning_effort":"low","json_schema":{"type":"object","properties":{"a":{"type":"string"}}}})");
	assert(!r.is_error && r.has_structured);
	assert(at(r.structured, "model").as_string() == "mock-model");
	assert(at(r.structured, "content").as_string() == "Hello!");
	assert(at(r.structured, "reasoning_content").as_string() == "thinking");
	assert(at(r.structured, "finish_reason").as_string() == "stop");
	assert(at(at(r.structured, "usage"), "total_tokens").as_int() == 5);
	const JsonValue body = must_parse(chat_body);
	assert(at(body, "model").as_string() == "mock-model"); /* resolved from GET /v1/models */
	assert(!at(body, "stream").as_bool(true));
	assert(at(body, "temperature").as_double() == 0.2);
	assert(at(body, "top_p").as_double() == 0.9);
	assert(at(body, "max_tokens").as_int() == 64);
	assert(at(body, "reasoning_effort").as_string() == "low");
	const auto &msgs = at(body, "messages").as_array();
	assert(msgs.size() == 2u);
	assert(at(msgs[0], "role").as_string() == "system" &&
	       at(msgs[0], "content").as_string() == "Be terse");
	assert(at(msgs[1], "role").as_string() == "user" &&
	       at(msgs[1], "content").as_string() == "Say hi");
	const JsonValue &rf = at(body, "response_format");
	assert(at(rf, "type").as_string() == "json_schema");
	assert(at(at(rf, "json_schema"), "name").as_string() == "response");
	assert(at(at(rf, "json_schema"), "strict").as_bool());
	assert(at(at(at(rf, "json_schema"), "schema"), "type").as_string() == "object");

	/* messages array + explicit model: no model lookup, history preserved. */
	f.calls.clear();
	r = f.call(
		"cinder_chat",
		R"({"model":"given","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"},{"role":"user","content":"c"}]})");
	assert(!r.is_error);
	assert(f.calls.size() == 1u && f.calls[0].path == "/v1/chat/completions");
	const JsonValue body2 = must_parse(chat_body);
	assert(at(body2, "model").as_string() == "given");
	assert(at(body2, "messages").as_array().size() == 3u);
	assert(!has(body2, "temperature") && !has(body2, "response_format"));

	/* Null optional arguments count as absent. */
	r = f.call("cinder_chat", R"({"model":"given","prompt":"x","temperature":null})");
	assert(!r.is_error);

	/* Validation failures never reach the network. */
	f.calls.clear();
	const char *bad[] = {
		R"({})",
		R"({"prompt":"x","messages":[{"role":"user","content":"y"}]})",
		R"({"prompt":""})",
		R"({"messages":[]})",
		R"({"messages":[{"role":"wizard","content":"x"}]})",
		R"({"messages":[{"role":"user"}]})",
		R"({"messages":"hi"})",
		R"({"prompt":"x","max_tokens":0})",
		R"({"prompt":"x","temperature":-1})",
		R"({"prompt":"x","temperature":"hot"})",
		R"({"prompt":"x","reasoning_effort":"extreme"})",
		R"({"prompt":"x","json_schema":"{}"})",
		R"({"prompt":"x","model":3})",
	};
	for (const char *a : bad) {
		r = f.call("cinder_chat", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}
	assert(f.calls.empty());

	/* Server without models: empty model string (server default). */
	f.route = make_route([&](const Call &c, HttpResponse &out) {
		if (c.path == "/v1/models")
			reply(out, 404, "{}");
		else {
			chat_body = c.body;
			reply(out, 200,
			      R"({"choices":[{"message":{"content":"ok"},"finish_reason":"length"}]})");
		}
		return 0;
	});
	r = f.call("cinder_chat", R"({"prompt":"x"})");
	assert(!r.is_error && at(must_parse(chat_body), "model").as_string().empty());
	assert(at(r.structured, "content").as_string() == "ok");
	assert(at(r.structured, "finish_reason").as_string() == "length");
	assert(!has(r.structured, "reasoning_content"));

	/* Unreachable server: actionable message with the URL and a hint. */
	f.route = nullptr;
	r = f.call("cinder_chat", R"({"model":"m","prompt":"x"})");
	assert(r.is_error);
	assert(r.text.find(f.opts.url) != std::string::npos);
	assert(r.text.find("cinder serve") != std::string::npos);
	assert(r.text.find("--url") != std::string::npos);
	r = f.call("cinder_chat",
	           R"({"prompt":"x"})"); /* default-model lookup also fails cleanly */
	assert(r.is_error && r.text.find(f.opts.url) != std::string::npos);

	/* Non-2xx propagates the server's message. */
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 500, R"({"error":{"message":"engine exploded","type":"server_error"}})");
		return 0;
	});
	r = f.call("cinder_chat", R"({"model":"m","prompt":"x"})");
	assert(r.is_error && r.text.find("HTTP 500") != std::string::npos &&
	       r.text.find("engine exploded") != std::string::npos);
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 401, R"({"error":"unauthorized"})");
		return 0;
	});
	r = f.call("cinder_chat", R"({"model":"m","prompt":"x"})");
	assert(r.is_error && r.text.find("401") != std::string::npos &&
	       r.text.find("--api-key") != std::string::npos);

	/* Non-JSON 2xx body is an error, not a crash. */
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 200, "<html>proxy</html>");
		return 0;
	});
	r = f.call("cinder_chat", R"({"model":"m","prompt":"x"})");
	assert(r.is_error && r.text.find("non-JSON") != std::string::npos);

	std::printf("[PASS] test_chat_tool\n");
}

void test_embed_and_rerank_tools()
{
	Fixture f;
	std::string last_body;
	f.route = make_route([&](const Call &c, HttpResponse &out) {
		last_body = c.body;
		if (c.path == "/v1/embeddings") {
			reply(out, 200,
			      R"({"object":"list","model":"emb","data":[{"index":0,"embedding":[0.1,0.2]}],"usage":{"prompt_tokens":2,"total_tokens":2}})");
		} else if (c.path == "/v1/rerank") {
			reply(out, 200,
			      R"({"model":"rr","results":[{"index":0,"relevance_score":0.1},{"index":2,"relevance_score":0.9},{"index":1,"relevance_score":0.5}]})");
		} else {
			reply(out, 404, "{}");
		}
		return 0;
	});

	ToolOut r = f.call("cinder_embed", R"({"model":"emb","input":"hello","dimensions":2})");
	assert(!r.is_error && r.has_structured);
	assert(at(r.structured, "model").as_string() == "emb");
	assert(at(at(r.structured, "data").as_array()[0], "embedding").as_array().size() == 2u);
	assert(at(r.structured, "usage").is_object());
	JsonValue b = must_parse(last_body);
	assert(at(b, "input").as_string() == "hello" && at(b, "dimensions").as_int() == 2 &&
	       at(b, "model").as_string() == "emb");

	r = f.call("cinder_embed", R"({"input":["a","b"]})");
	assert(!r.is_error);
	b = must_parse(last_body);
	assert(at(b, "input").as_array().size() == 2u && !has(b, "model") && !has(b, "dimensions"));

	const char *bad_embed[] = {
		R"({})",
		R"({"input":[]})",
		R"({"input":["a",1]})",
		R"({"input":5})",
		R"({"input":"a","dimensions":0})",
		R"({"input":"a","model":false})",
	};
	f.calls.clear();
	for (const char *a : bad_embed) {
		r = f.call("cinder_embed", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}
	assert(f.calls.empty());

	/* Rerank: results are ordered by descending relevance regardless of server order. */
	r = f.call("cinder_rerank",
	           R"({"model":"rr","query":"q","documents":["a","b","c"],"top_n":2})");
	assert(!r.is_error && r.has_structured);
	b = must_parse(last_body);
	assert(at(b, "query").as_string() == "q" && at(b, "documents").as_array().size() == 3u &&
	       at(b, "top_n").as_int() == 2);
	const auto &results = at(r.structured, "results").as_array();
	assert(results.size() == 3u);
	assert(at(results[0], "index").as_int() == 2 && at(results[1], "index").as_int() == 1 &&
	       at(results[2], "index").as_int() == 0);

	const char *bad_rerank[] = {
		R"({"documents":["a"]})",
		R"({"query":"q"})",
		R"({"query":"q","documents":[]})",
		R"({"query":"q","documents":["a",2]})",
		R"({"query":"q","documents":"a"})",
		R"({"query":"q","documents":["a"],"top_n":0})",
		R"({"query":"","documents":["a"]})",
	};
	for (const char *a : bad_rerank) {
		r = f.call("cinder_rerank", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}

	f.route = nullptr;
	r = f.call("cinder_embed", R"({"input":"x"})");
	assert(r.is_error && r.text.find("cinder serve") != std::string::npos);
	r = f.call("cinder_rerank", R"({"query":"q","documents":["a"]})");
	assert(r.is_error && r.text.find(f.opts.url) != std::string::npos);

	std::printf("[PASS] test_embed_and_rerank_tools\n");
}

/* ---------------------------------------------------------------------------------------------
 * Tests: media tools
 * ------------------------------------------------------------------------------------------- */

std::string fake_wav(size_t payload)
{
	std::string w = "RIFF";
	w.append(4, '\x24');
	w += "WAVEfmt ";
	w.append(payload, '\x01');
	w.push_back('\0');
	return w;
}

void test_transcribe_tool()
{
	TempDir td;
	const std::string wav = td.path + "/clip.wav";
	const std::string audio = fake_wav(500);
	write_file(wav, audio);

	Fixture f;
	Call seen;
	std::string reply_body = R"({"text":"hello world"})";
	f.route = make_route([&](const Call &c, HttpResponse &out) {
		seen = c;
		reply(out, 200, reply_body);
		return 0;
	});

	ToolOut r = f.call("cinder_transcribe",
	                   "{\"audio_path\":\"" + wav +
	                           "\",\"model\":\"whisper-x\",\"language\":"
	                           "\"en\",\"prompt\":\"ctx\",\"temperature\":0.5}");
	assert(!r.is_error && r.has_structured);
	assert(at(r.structured, "text").as_string() == "hello world");
	assert(seen.method == "POST" && seen.path == "/v1/audio/transcriptions");
	assert(seen.content_type.rfind("multipart/form-data; boundary=", 0u) == 0u);
	const std::string boundary = seen.content_type.substr(30u);
	assert(!boundary.empty());
	assert(seen.body.find("--" + boundary + "\r\n") == 0u);
	assert(seen.body.find(audio) != std::string::npos); /* binary-exact payload */
	assert(seen.body.find("name=\"file\"; filename=\"clip.wav\"") != std::string::npos);
	assert(seen.body.find("name=\"model\"\r\n\r\nwhisper-x") != std::string::npos);
	assert(seen.body.find("name=\"language\"\r\n\r\nen") != std::string::npos);
	assert(seen.body.find("name=\"response_format\"\r\n\r\njson") != std::string::npos);
	assert(seen.body.find("name=\"temperature\"\r\n\r\n0.5") != std::string::npos);
	assert(seen.body.size() >= boundary.size() + 4u &&
	       seen.body.compare(seen.body.size() - boundary.size() - 6u, std::string::npos,
	                         "--" + boundary + "--\r\n") == 0);

	/* translate -> /v1/audio/translations; text formats come back as {"text": ...}. */
	reply_body = "1\n00:00:00,000 --> 00:00:01,000\nhi\n";
	r = f.call("cinder_transcribe",
	           "{\"audio_path\":\"" + wav + "\",\"translate\":true,\"format\":\"srt\"}");
	assert(!r.is_error && seen.path == "/v1/audio/translations");
	assert(at(r.structured, "text").as_string() == reply_body);
	assert(seen.body.find("name=\"response_format\"\r\n\r\nsrt") != std::string::npos);

	/* verbose_json is returned parsed. */
	reply_body =
		R"({"text":"x","segments":[{"start":0.0,"end":1.0,"text":"x"}],"language":"en"})";
	r = f.call("cinder_transcribe",
	           "{\"audio_path\":\"" + wav + "\",\"format\":\"verbose_json\"}");
	assert(!r.is_error && at(r.structured, "segments").as_array().size() == 1u);

	/* File problems: never reach the network. */
	f.calls.clear();
	r = f.call("cinder_transcribe", "{\"audio_path\":\"" + td.path + "/missing.wav\"}");
	assert(r.is_error && r.text.find("cannot open") != std::string::npos);
	r = f.call("cinder_transcribe", "{\"audio_path\":\"" + td.path + "\"}");
	assert(r.is_error && r.text.find("directory") != std::string::npos);
	write_file(td.path + "/empty.wav", "");
	r = f.call("cinder_transcribe", "{\"audio_path\":\"" + td.path + "/empty.wav\"}");
	assert(r.is_error && r.text.find("empty") != std::string::npos);
	{
		/* One byte over kDefaultMaxAudioBytes (sparse): rejected from fstat() alone. */
		const std::string big = td.path + "/big.wav";
		const int fd = ::open(big.c_str(), O_WRONLY | O_CREAT, 0600);
		assert(fd >= 0);
		assert(::ftruncate(fd, static_cast<off_t>(kDefaultMaxAudioBytes) + 1) == 0);
		::close(fd);
		r = f.call("cinder_transcribe", "{\"audio_path\":\"" + big + "\"}");
		assert(r.is_error && r.text.find("limit") != std::string::npos);
		/* Exactly at the limit is accepted. */
		assert(::truncate(big.c_str(), static_cast<off_t>(kDefaultMaxAudioBytes)) == 0);
		f.calls.clear();
		r = f.call("cinder_transcribe", "{\"audio_path\":\"" + big + "\"}");
		assert(!r.is_error && f.calls.size() == 1u);
		f.calls.clear();
	}
	{
		/* A FIFO must be refused promptly, not block in open() or read(). */
		const std::string fifo = td.path + "/pipe.wav";
		assert(::mkfifo(fifo.c_str(), 0600) == 0);
		r = f.call("cinder_transcribe", "{\"audio_path\":\"" + fifo + "\"}");
		assert(r.is_error && r.text.find("not a regular file") != std::string::npos);
	}
	assert(f.calls.empty());

	/* Argument validation. */
	const char *bad[] = {
		R"({})",
		R"({"audio_path":""})",
		R"({"audio_path":7})",
		R"({"audio_path":"x","format":"mp3"})",
		R"({"audio_path":"x","translate":"yes"})",
		R"({"audio_path":"x","temperature":2})",
	};
	for (const char *a : bad) {
		r = f.call("cinder_transcribe", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}

	/* Server failures. */
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 413, R"({"error":{"message":"audio too large"}})");
		return 0;
	});
	r = f.call("cinder_transcribe", "{\"audio_path\":\"" + wav + "\"}");
	assert(r.is_error && r.text.find("413") != std::string::npos &&
	       r.text.find("audio too large") != std::string::npos);
	f.route = nullptr;
	r = f.call("cinder_transcribe", "{\"audio_path\":\"" + wav + "\"}");
	assert(r.is_error && r.text.find("--url") != std::string::npos);

	std::printf("[PASS] test_transcribe_tool\n");
}

mode_t mode_of(const std::string &path)
{
	struct stat st = {};
	assert(::lstat(path.c_str(), &st) == 0);
	return st.st_mode;
}

void test_speak_tool()
{
	TempDir td;
	std::string audio;
	for (int i = 0; i < 700; ++i)
		audio.push_back(static_cast<char>(i & 0xFF));
	Call seen;
	int status = 200;
	std::string response = audio;

	Fixture f;
	f.route = make_route([&](const Call &c, HttpResponse &out) {
		seen = c;
		reply(out, status, response);
		return 0;
	});

	/* Inline base64, default wav/alloy. */
	ToolOut r = f.call("cinder_speak", R"({"text":"Hello there"})");
	assert(!r.is_error && r.has_structured);
	assert(seen.method == "POST" && seen.path == "/v1/audio/speech");
	JsonValue req = must_parse(seen.body);
	assert(at(req, "input").as_string() == "Hello there");
	assert(at(req, "voice").as_string() == "alloy");
	assert(at(req, "response_format").as_string() == "wav");
	assert(!has(req, "model") && !has(req, "language"));
	assert(at(r.structured, "bytes").as_int() == 700);
	assert(at(r.structured, "format").as_string() == "wav");
	assert(at(r.structured, "mime_type").as_string() == "audio/wav");
	assert(base64_decode(at(r.structured, "audio_base64").as_string()) == audio);
	assert(!has(r.structured, "output_path"));

	/* Options are forwarded; pcm has its own MIME type. */
	r = f.call(
		"cinder_speak",
		R"({"text":"x","model":"tts-1","voice":"nova","format":"pcm","speed":1.5,"language":"fr","instructions":"calm"})");
	assert(!r.is_error);
	req = must_parse(seen.body);
	assert(at(req, "model").as_string() == "tts-1" && at(req, "voice").as_string() == "nova" &&
	       at(req, "response_format").as_string() == "pcm" &&
	       at(req, "speed").as_double() == 1.5 && at(req, "language").as_string() == "fr" &&
	       at(req, "instructions").as_string() == "calm");
	assert(at(r.structured, "mime_type").as_string() == "audio/pcm");

	/* base64 padding for all remainders. */
	for (size_t n = 1u; n <= 4u; ++n) {
		response = audio.substr(0u, n);
		r = f.call("cinder_speak", R"({"text":"x"})");
		assert(!r.is_error);
		assert(base64_decode(at(r.structured, "audio_base64").as_string()) == response);
	}
	response = audio;

	/* Validation. */
	f.calls.clear();
	const std::string too_long = "{\"text\":\"" + std::string(4097u, 'a') + "\"}";
	const char *bad[] = {
		R"({})",
		R"({"text":""})",
		R"({"text":"x","format":"mp3"})",
		R"({"text":"x","speed":0.1})",
		R"({"text":"x","speed":5})",
		R"({"text":"x","voice":""})",
		R"({"text":"x","output_path":""})",
		R"({"text":3})",
	};
	for (const char *a : bad) {
		r = f.call("cinder_speak", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}
	r = f.call("cinder_speak", too_long);
	assert(r.is_error && r.text.find("exceeds") != std::string::npos);
	assert(f.calls.empty());

	/* Server problems. */
	status = 500;
	response = R"({"error":{"message":"tts crashed"}})";
	r = f.call("cinder_speak", R"({"text":"x"})");
	assert(r.is_error && r.text.find("tts crashed") != std::string::npos);
	status = 200;
	response.clear();
	r = f.call("cinder_speak", R"({"text":"x"})");
	assert(r.is_error && r.text.find("empty") != std::string::npos);

	/* Inline audio larger than 10 MiB is refused with guidance; output_path accepts it. */
	response.assign(kMcpMaxInlineAudioBytes + 1u, 'z');
	r = f.call("cinder_speak", R"({"text":"x"})");
	assert(r.is_error && r.text.find("output_path") != std::string::npos);
	const std::string big_out = td.path + "/big.wav";
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + big_out + "\"}");
	assert(!r.is_error && at(r.structured, "bytes").as_int() ==
	                              static_cast<int64_t>(kMcpMaxInlineAudioBytes + 1u));
	assert(read_file(big_out) == response);
	response.assign(kMcpMaxInlineAudioBytes, 'z'); /* exactly at the limit stays inline */
	r = f.call("cinder_speak", R"({"text":"x"})");
	assert(!r.is_error && has(r.structured, "audio_base64"));
	response = audio;

	/* output_path: atomic 0600 write, no temp leftovers, payload returned as metadata only. */
	const std::string out_dir = td.path + "/out";
	assert(::mkdir(out_dir.c_str(), 0755) == 0);
	const std::string out_file = out_dir + "/speech.wav";
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + out_file + "\"}");
	assert(!r.is_error);
	assert(at(r.structured, "output_path").as_string() == out_file);
	assert(at(r.structured, "bytes").as_int() == 700);
	assert(at(r.structured, "mime_type").as_string() == "audio/wav");
	assert(!has(r.structured, "audio_base64"));
	assert(read_file(out_file) == audio);
	assert((mode_of(out_file) & 07777) == 0600);
	assert(list_dir(out_dir) == std::vector<std::string>{"speech.wav"});

	/* Overwriting an existing regular file replaces it. */
	response = "NEWER";
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + out_file + "\"}");
	assert(!r.is_error && read_file(out_file) == "NEWER");
	assert(list_dir(out_dir) == std::vector<std::string>{"speech.wav"});
	response = audio;

	/* Refuses a directory. */
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + out_dir + "\"}");
	assert(r.is_error && r.text.find("directory") != std::string::npos);
	assert(list_dir(out_dir) == std::vector<std::string>{"speech.wav"});

	/* Refuses to write through a symlink to a file or a directory; targets stay intact. */
	const std::string victim = td.path + "/victim.txt";
	write_file(victim, "precious");
	const std::string link = out_dir + "/link.wav";
	assert(::symlink(victim.c_str(), link.c_str()) == 0);
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + link + "\"}");
	assert(r.is_error && r.text.find("symlink") != std::string::npos);
	assert(read_file(victim) == "precious" && S_ISLNK(mode_of(link)));
	const std::string dir_link = td.path + "/dirlink";
	assert(::symlink(out_dir.c_str(), dir_link.c_str()) == 0);
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + dir_link + "\"}");
	assert(r.is_error);
	const std::string dangling = out_dir + "/dangling.wav";
	assert(::symlink((td.path + "/does-not-exist").c_str(), dangling.c_str()) == 0);
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + dangling + "\"}");
	assert(r.is_error && !std::filesystem::exists(td.path + "/does-not-exist"));

	/* Missing parent directory and non-file paths fail cleanly without leaving temp files. */
	r = f.call("cinder_speak",
	           "{\"text\":\"x\",\"output_path\":\"" + td.path + "/nope/a.wav\"}");
	assert(r.is_error);
	r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + out_dir + "/\"}");
	assert(r.is_error);
	assert(list_dir(out_dir) ==
	       (std::vector<std::string>{"dangling.wav", "link.wav", "speech.wav"}));

	/* A relative output_path resolves against the working directory. */
	{
		char cwd[1024];
		assert(::getcwd(cwd, sizeof(cwd)) != nullptr);
		assert(::chdir(td.path.c_str()) == 0);
		r = f.call("cinder_speak", R"({"text":"x","output_path":"rel.wav"})");
		assert(::chdir(cwd) == 0);
		assert(!r.is_error && read_file(td.path + "/rel.wav") == audio);
	}

	std::printf("[PASS] test_speak_tool\n");
}

/* ---------------------------------------------------------------------------------------------
 * Tests: lifecycle tools and --read-only
 * ------------------------------------------------------------------------------------------- */

void test_load_and_unload_tools()
{
	Fixture f;
	f.route = make_route([](const Call &c, HttpResponse &out) {
		if (c.path == "/v1/models/load")
			reply(out, 200, R"({"status":"ready","model":"coder","cold_load":true})");
		else if (c.path == "/v1/models/unload")
			reply(out, 200, R"({"status":"unloaded","model":"coder"})");
		else
			reply(out, 404, "{}");
		return 0;
	});

	/* Router: load and unload go straight to the router endpoints. */
	ToolOut r = f.call("cinder_load_model", R"({"model":"coder"})");
	assert(!r.is_error && f.calls.size() == 1u && f.calls[0].path == "/v1/models/load");
	assert(at(must_parse(f.calls[0].body), "model").as_string() == "coder");
	assert(at(r.structured, "loaded").as_bool() &&
	       at(r.structured, "model").as_string() == "coder");
	assert(at(r.structured, "endpoint").as_string() == "/v1/models/load");
	assert(at(at(r.structured, "server_response"), "status").as_string() == "ready");

	f.calls.clear();
	r = f.call("cinder_unload_model", R"({"model":"coder","force":true})");
	assert(!r.is_error && f.calls.size() == 1u && f.calls[0].path == "/v1/models/unload");
	const JsonValue ub = must_parse(f.calls[0].body);
	assert(at(ub, "model").as_string() == "coder" && at(ub, "force").as_bool());
	assert(at(r.structured, "unloaded").as_bool());
	f.calls.clear();
	(void)f.call("cinder_unload_model", R"({"model":"coder"})");
	assert(!at(must_parse(f.calls[0].body), "force").as_bool(true));

	/* Single-model server: 404 on the router routes falls back. */
	f.route = make_route([](const Call &c, HttpResponse &out) {
		if (c.path == "/api/generate")
			reply(out, 200, R"({"model":"solo","done":true})");
		else if (c.path == "/v1/memory/release")
			reply(out, 200, R"({"status":"released"})");
		else
			reply(out, 404, R"({"error":"not found"})");
		return 0;
	});
	f.calls.clear();
	r = f.call("cinder_load_model", R"({"model":"solo"})");
	assert(!r.is_error && f.calls.size() == 2u);
	assert(f.calls[0].path == "/v1/models/load" && f.calls[1].path == "/api/generate");
	const JsonValue gb = must_parse(f.calls[1].body);
	assert(at(gb, "model").as_string() == "solo" && at(gb, "prompt").as_string().empty());
	assert(at(gb, "keep_alive").as_int() == -1);
	assert(at(r.structured, "endpoint").as_string() == "/api/generate");

	/* Single-model encoder-only server: /api/generate returns 400 -> fallback to /api/embed. */
	f.route = make_route([](const Call &c, HttpResponse &out) {
		if (c.path == "/api/generate")
			reply(out, 400, R"({"error":"model does not support text generation"})");
		else if (c.path == "/api/embed")
			reply(out, 200, R"({"model":"bge","embeddings":[]})");
		else
			reply(out, 404, R"({"error":"not found"})");
		return 0;
	});
	f.calls.clear();
	r = f.call("cinder_load_model", R"({"model":"bge"})");
	assert(!r.is_error && f.calls.size() == 3u);
	assert(f.calls[0].path == "/v1/models/load" && f.calls[1].path == "/api/generate" &&
	       f.calls[2].path == "/api/embed");
	const JsonValue eb = must_parse(f.calls[2].body);
	assert(at(eb, "model").as_string() == "bge" && at(eb, "input").is_array() &&
	       at(eb, "input").as_array().empty() && at(eb, "keep_alive").as_int() == -1);
	assert(at(r.structured, "endpoint").as_string() == "/api/embed");

	/* Restore single-model route for unload checks. */
	f.route = make_route([](const Call &c, HttpResponse &out) {
		if (c.path == "/v1/memory/release")
			reply(out, 200, R"({"status":"released"})");
		else
			reply(out, 404, R"({"error":"not found"})");
		return 0;
	});

	f.calls.clear();
	r = f.call("cinder_unload_model", R"({"model":"solo"})");
	assert(!r.is_error && f.calls.size() == 2u);
	assert(f.calls[0].path == "/v1/models/unload" && f.calls[1].path == "/v1/memory/release");
	assert(at(r.structured, "endpoint").as_string() == "/v1/memory/release");

	/* Omitted model: straight to memory release. */
	f.calls.clear();
	r = f.call("cinder_unload_model");
	assert(!r.is_error && f.calls.size() == 1u && f.calls[0].path == "/v1/memory/release");
	assert(!has(r.structured, "model"));

	/* A router's "unknown model" 404 is a real error, never a fallback (release would evict others). */
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 404,
		      R"({"error":{"message":"unknown model: ghost","code":"model_not_found"}})");
		return 0;
	});
	f.calls.clear();
	r = f.call("cinder_load_model", R"({"model":"ghost"})");
	assert(r.is_error && r.text.find("unknown model: ghost") != std::string::npos);
	assert(f.calls.size() == 1u);
	f.calls.clear();
	r = f.call("cinder_unload_model", R"({"model":"ghost"})");
	assert(r.is_error && f.calls.size() == 1u);

	/* Busy model, server failure, unreachable. */
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 409,
		      R"({"error":{"message":"cannot unload model while requests are active"}})");
		return 0;
	});
	r = f.call("cinder_unload_model", R"({"model":"coder"})");
	assert(r.is_error && r.text.find("409") != std::string::npos &&
	       r.text.find("requests are active") != std::string::npos);
	f.route = make_route([](const Call &c, HttpResponse &out) {
		reply(out, c.path == "/api/generate" ? 500 : 404, R"({"error":"boom"})");
		return 0;
	});
	r = f.call("cinder_load_model", R"({"model":"x"})");
	assert(r.is_error && r.text.find("/api/generate") != std::string::npos &&
	       r.text.find("500") != std::string::npos);
	f.route = nullptr;
	r = f.call("cinder_load_model", R"({"model":"x"})");
	assert(r.is_error && r.text.find("--url") != std::string::npos);
	r = f.call("cinder_unload_model", R"({})");
	assert(r.is_error && r.text.find("--url") != std::string::npos);

	/* Validation. */
	f.calls.clear();
	for (const char *a : {R"({})", R"({"model":""})", R"({"model":1})"}) {
		r = f.call("cinder_load_model", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}
	for (const char *a : {R"({"model":3})", R"({"force":"yes"})"}) {
		r = f.call("cinder_unload_model", a);
		assert(r.is_error && r.text.find("invalid arguments") != std::string::npos);
	}
	assert(f.calls.empty());

	std::printf("[PASS] test_load_and_unload_tools\n");
}

void test_pull_tool()
{
	TempDir td;
	Fixture f;
	f.opts.models_dir = td.path;
	PullModelOptions seen;
	int pull_calls = 0;
	f.ops.pull_model = [&](const PullModelOptions &o, const PullProgressCallback &cb,
	                       CachedModel *m, std::vector<std::string> *choices,
	                       std::string *err) {
		++pull_calls;
		seen = o;
		if (o.repo_spec == "owner/ambiguous") {
			if (choices)
				*choices = {"Q4_K_M", "Q8_0", "F16"};
			return -EAGAIN;
		}
		if (o.repo_spec == "owner/broken") {
			if (err)
				*err = "network unreachable";
			return -EIO;
		}
		PullProgressEvent ev;
		ev.status = "downloading model.safetensors";
		ev.total = 1000u;
		ev.completed = 0u;
		assert(cb(ev));
		ev.completed = 500u;
		assert(cb(ev));
		ev.completed = 1000u;
		assert(cb(ev));
		ev.status = "success";
		ev.total = 0u;
		assert(cb(ev));
		if (m) {
			m->id = o.repo_spec;
			m->format = "mlx";
			m->weight_format = "MLX";
			m->entry_path = td.path + "/dir";
			m->total_bytes = 1000u;
		}
		return 0;
	};
	f.reregister();

	ToolOut r;
	const std::string progress = capture_stderr([&]() {
		r = f.call("cinder_pull_model", R"({"repo":"mlx-community/Qwen3-8B-4bit@main"})");
	});
	assert(!r.is_error && r.has_structured);
	assert(seen.repo_spec == "mlx-community/Qwen3-8B-4bit@main");
	assert(seen.file_pattern.empty());
	assert(seen.models_dir == td.path);
	assert(!seen.install_signal_handlers);
	assert(at(r.structured, "repo").as_string() == "mlx-community/Qwen3-8B-4bit@main");
	assert(at(at(r.structured, "model"), "id").as_string() ==
	       "mlx-community/Qwen3-8B-4bit@main");
	assert(at(at(r.structured, "model"), "total_bytes").as_int() == 1000);
	/* Progress is logged to stderr only (never into the tool result / stdout wire). */
	assert(progress.find("downloading model.safetensors") != std::string::npos);
	assert(progress.find("success") != std::string::npos);
	assert(r.text.find("downloading") == std::string::npos);

	/* quant selectors: via the 'file' argument or an owner/repo:quant reference. */
	r = f.call("cinder_pull_model", R"({"repo":"owner/gguf-repo","file":"Q4_K_M"})");
	assert(!r.is_error && seen.repo_spec == "owner/gguf-repo" && seen.file_pattern == "Q4_K_M");
	r = f.call("cinder_pull_model", R"({"repo":"owner/gguf-repo:Q8_0"})");
	assert(!r.is_error && seen.repo_spec == "owner/gguf-repo" && seen.file_pattern == "Q8_0");
	r = f.call("cinder_pull_model", R"({"repo":"owner/gguf-repo:Q8_0","file":"F16"})");
	assert(!r.is_error && seen.file_pattern == "F16");

	/* Ambiguous quantizations are surfaced so the caller can retry with 'file'. */
	r = f.call("cinder_pull_model", R"({"repo":"owner/ambiguous"})");
	assert(r.is_error && !r.has_structured);
	assert(r.text.find("file") != std::string::npos);
	for (const char *q : {"Q4_K_M", "Q8_0", "F16"})
		assert(r.text.find(q) != std::string::npos);

	/* Download failure. */
	r = f.call("cinder_pull_model", R"({"repo":"owner/broken"})");
	assert(r.is_error && r.text.find("network unreachable") != std::string::npos);

	/* Validation: nothing is pulled for bad references. */
	const int before = pull_calls;
	for (const char *a :
	     {R"({})", R"({"repo":""})", R"({"repo":"../etc/passwd"})", R"({"repo":"/abs/path"})",
	      R"({"repo":"just-a-name"})", R"({"repo":"owner/repo","file":3})", R"({"repo":7})"}) {
		r = f.call("cinder_pull_model", a);
		assert(r.is_error);
	}
	assert(pull_calls == before);

	std::printf("[PASS] test_pull_tool\n");
}

void test_read_only_mode()
{
	Fixture f(/*read_only=*/true);
	int pull_calls = 0;
	f.ops.pull_model = [&](const PullModelOptions &, const PullProgressCallback &,
	                       CachedModel *, std::vector<std::string> *, std::string *) {
		++pull_calls;
		return 0;
	};
	f.reregister();
	f.route = make_route([](const Call &, HttpResponse &out) {
		reply(out, 200, "{}");
		return 0;
	});

	/* Mutating tools are hidden from tools/list. */
	std::set<std::string> names;
	const JsonValue tools_reply = f.rpc("tools/list");
	for (const JsonValue &t : at(at(tools_reply, "result"), "tools").as_array())
		names.insert(at(t, "name").as_string());
	assert(names.size() == 9u);
	for (const char *hidden : {"cinder_load_model", "cinder_unload_model", "cinder_pull_model"})
		assert(!names.count(hidden));
	for (const char *shown :
	     {"cinder_list_models", "cinder_model_info", "cinder_status", "cinder_doctor",
	      "cinder_chat", "cinder_embed", "cinder_rerank", "cinder_transcribe", "cinder_speak"})
		assert(names.count(shown));

	/* ... and rejected when called directly, without any side effect. */
	f.calls.clear();
	for (const auto &c : {std::make_pair("cinder_load_model", R"({"model":"m"})"),
	                      std::make_pair("cinder_unload_model", R"({"model":"m"})"),
	                      std::make_pair("cinder_pull_model", R"({"repo":"o/r"})")}) {
		const ToolOut r = f.call(c.first, c.second);
		assert(r.is_error && r.text.find("--read-only") != std::string::npos);
	}
	assert(f.calls.empty() && pull_calls == 0);

	/* cinder_speak: inline audio is fine, output_path is refused before any request or write. */
	TempDir td;
	const std::string out_file = td.path + "/o.wav";
	ToolOut r = f.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + out_file + "\"}");
	assert(r.is_error && r.text.find("--read-only") != std::string::npos);
	assert(f.calls.empty() && !std::filesystem::exists(out_file));
	r = f.call("cinder_speak", R"({"text":"x"})");
	assert(!r.is_error && has(r.structured, "audio_base64"));

	/* A read-only server alone (opts.read_only unset) also gates the file write. */
	Fixture g(/*read_only=*/true);
	g.opts.read_only = false;
	g.server = McpServer(Fixture::make_cfg(true));
	register_cinder_mcp_server(g.server, g.paths, g.opts, g.ops);
	g.rpc("initialize", R"({"protocolVersion":"2025-06-18"})");
	g.route = f.route;
	r = g.call("cinder_speak", "{\"text\":\"x\",\"output_path\":\"" + out_file + "\"}");
	assert(r.is_error && r.text.find("--read-only") != std::string::npos);
	assert(!std::filesystem::exists(out_file));

	std::printf("[PASS] test_read_only_mode\n");
}

/* ---------------------------------------------------------------------------------------------
 * Tests: resources and API-key secrecy
 * ------------------------------------------------------------------------------------------- */

void test_resources()
{
	Fixture f;
	CachedModel m;
	m.id = "owner/cached";
	f.cached = {m};
	f.route = make_route([](const Call &c, HttpResponse &out) {
		if (c.path == "/v1/models")
			reply(out, 200, R"({"data":[{"id":"srv"}]})");
		else if (c.path == "/health")
			reply(out, 200, R"({"status":"ok"})");
		else
			reply(out, 200, R"({"phase":"ready"})");
		return 0;
	});

	JsonValue rd = f.rpc("resources/read", R"({"uri":"cinder://models"})");
	const JsonValue &c0 = at(at(at(rd, "result"), "contents").as_array()[0], "uri");
	assert(c0.as_string() == "cinder://models");
	const JsonValue &entry = at(at(rd, "result"), "contents").as_array()[0];
	assert(at(entry, "mimeType").as_string() == "application/json");
	JsonValue payload = must_parse(at(entry, "text").as_string());
	assert(at(at(payload, "cached").as_array()[0], "id").as_string() == "owner/cached");
	assert(at(at(payload, "served").as_array()[0], "id").as_string() == "srv");
	assert(at(payload, "server_reachable").as_bool());

	rd = f.rpc("resources/read", R"({"uri":"cinder://status"})");
	const JsonValue &entry2 = at(at(rd, "result"), "contents").as_array()[0];
	assert(at(entry2, "uri").as_string() == "cinder://status");
	payload = must_parse(at(entry2, "text").as_string());
	assert(at(payload, "hardware").is_object() && at(payload, "macrdnad").is_object());
	assert(at(at(payload, "server"), "reachable").as_bool());
	assert(at(at(at(payload, "server"), "status"), "phase").as_string() == "ready");

	/* Offline server and daemon: the resources still render. */
	f.route = nullptr;
	rd = f.rpc("resources/read", R"({"uri":"cinder://status"})");
	payload =
		must_parse(at(at(at(rd, "result"), "contents").as_array()[0], "text").as_string());
	assert(!at(at(payload, "server"), "reachable").as_bool());
	rd = f.rpc("resources/read", R"({"uri":"cinder://models"})");
	payload =
		must_parse(at(at(at(rd, "result"), "contents").as_array()[0], "text").as_string());
	assert(!at(payload, "server_reachable").as_bool());

	rd = f.rpc("resources/read", R"({"uri":"cinder://nope"})");
	assert(at(at(rd, "error"), "code").as_int() == kMcpErrResourceNotFound);

	std::printf("[PASS] test_resources\n");
}

bool contains_anywhere(const JsonValue &v, const std::string &needle)
{
	return json_stringify(v).find(needle) != std::string::npos;
}

void test_api_key_never_echoed()
{
	const std::string key = "sk-very-secret-key-123";
	Fixture f(false, key);
	f.cached = {};
	f.route = make_route([&](const Call &c, HttpResponse &out) {
		assert(c.bearer == key); /* the key IS sent upstream ... */
		if (c.path == "/v1/models") {
			/* ... but servers that echo it back never get it through to the host. */
			reply(out, 200, "{\"data\":[{\"id\":\"model-" + key + "\"}]}");
		} else if (c.path == "/health") {
			reply(out, 401, "{\"error\":{\"message\":\"bad credential " + key + "\"}}");
		} else if (c.path == "/v1/chat/completions") {
			reply(out, 500,
			      "{\"error\":{\"message\":\"upstream rejected " + key + "\"}}");
		} else if (c.path == "/v1/embeddings") {
			reply(out, 200, "{\"data\":[],\"note\":\"" + key + "\"}");
		} else if (c.path == "/v1/audio/speech") {
			reply(out, 502, "gateway saw " + key);
		} else {
			reply(out, 404, "echo " + key);
		}
		return 0;
	});

	for (const auto &c :
	     {std::make_pair("cinder_list_models", "{}"), std::make_pair("cinder_status", "{}"),
	      std::make_pair("cinder_chat", R"({"model":"m","prompt":"x"})"),
	      std::make_pair("cinder_embed", R"({"input":"x"})"),
	      std::make_pair("cinder_speak", R"({"text":"x"})"),
	      std::make_pair("cinder_load_model", R"({"model":"m"})"),
	      std::make_pair("cinder_unload_model", R"({"model":"m"})")}) {
		const ToolOut r = f.call(c.first, c.second);
		assert(r.text.find(key) == std::string::npos);
		if (r.has_structured)
			assert(!contains_anywhere(r.structured, key));
		assert(r.text.find("[redacted]") != std::string::npos);
	}
	for (const char *uri : {"cinder://models", "cinder://status"}) {
		const JsonValue rd =
			f.rpc("resources/read", std::string("{\"uri\":\"") + uri + "\"}");
		assert(!contains_anywhere(rd, key));
	}

	/* Short base64-alphabet API keys must NOT corrupt locally base64-encoded audio_base64. */
	{
		const std::string short_key = "UklG"; /* base64 prefix of "RIFF" */
		Fixture sf(false, short_key);
		const std::string wav("RIFF\x24\x00\x00\x00WAVE", 12u);
		sf.route = make_route([&](const Call &c, HttpResponse &out) {
			assert(c.bearer == short_key);
			reply(out, 200, wav);
			return 0;
		});
		const ToolOut sr = sf.call("cinder_speak", R"({"text":"hello"})");
		assert(!sr.is_error);
		const std::string b64 = at(sr.structured, "audio_base64").as_string();
		assert(b64.rfind("UklG", 0u) == 0u);
		assert(b64.find("[redacted]") == std::string::npos);
	}

	/* Transport errors that mention the key are scrubbed too. */
	f.ops.http_post_json = [&](const std::string &, const std::string &,
	                           const HttpRequestOptions &, HttpResponse &, std::string *err) {
		if (err)
			*err = "bad header Authorization: Bearer " + key;
		return -EIO;
	};
	f.reregister();
	const ToolOut r = f.call("cinder_chat", R"({"model":"m","prompt":"x"})");
	assert(r.is_error && r.text.find(key) == std::string::npos);

	std::printf("[PASS] test_api_key_never_echoed\n");
}

/* ---------------------------------------------------------------------------------------------
 * Tests: live loopback TCP + AF_UNIX end-to-end stdio sessions
 * ------------------------------------------------------------------------------------------- */

struct SeenRequest {
	std::string method;
	std::string path;
	std::string authorization;
	std::string content_type;
	std::string body;
};

struct LiveServer {
	int listen_fd = -1;
	uint16_t port = 0u;
	std::string sock_dir;
	std::string sock_path;
	std::thread worker;
	std::atomic<bool> stop{false};
	std::mutex mu;
	std::vector<SeenRequest> seen;
	std::string required_auth;
	std::string audio;

	explicit LiveServer(bool unix_socket, std::string auth) : required_auth(std::move(auth))
	{
		for (int i = 0; i < 1500; ++i)
			audio.push_back(static_cast<char>((i * 7) & 0xFF));
		if (unix_socket) {
			char tmpl[] = "/tmp/cndr_e2e_XXXXXX";
			const char *dir = ::mkdtemp(tmpl);
			assert(dir != nullptr);
			sock_dir = dir;
			sock_path = sock_dir + "/mcp.sock";
			listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
			assert(listen_fd >= 0);
			struct sockaddr_un addr = {};
			addr.sun_family = AF_UNIX;
			assert(sock_path.size() < sizeof(addr.sun_path));
			std::strcpy(addr.sun_path, sock_path.c_str());
			assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
			              sizeof(addr)) == 0);
		} else {
			listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
			assert(listen_fd >= 0);
			int one = 1;
			(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
			struct sockaddr_in addr = {};
			addr.sin_family = AF_INET;
			addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
			addr.sin_port = htons(0);
			assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
			              sizeof(addr)) == 0);
			socklen_t len = sizeof(addr);
			assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr),
			                     &len) == 0);
			port = ntohs(addr.sin_port);
		}
		assert(::listen(listen_fd, 8) == 0);
		worker = std::thread([this]() { serve(); });
	}

	~LiveServer()
	{
		stop = true;
		if (worker.joinable())
			worker.join();
		::close(listen_fd);
		if (!sock_path.empty()) {
			(void)::unlink(sock_path.c_str());
			(void)::rmdir(sock_dir.c_str());
		}
	}

	std::string base_url() const
	{
		return sock_path.empty() ? "http://127.0.0.1:" + std::to_string(port)
		                         : "unix:" + sock_path;
	}

	std::vector<SeenRequest> snapshot()
	{
		std::lock_guard<std::mutex> lk(mu);
		return seen;
	}

	static std::string lower(std::string s)
	{
		for (char &c : s)
			c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
		return s;
	}

	void serve()
	{
		while (!stop) {
			struct pollfd p = {listen_fd, POLLIN, 0};
			if (::poll(&p, 1, 50) <= 0)
				continue;
			const int cfd = ::accept(listen_fd, nullptr, nullptr);
			if (cfd < 0)
				continue;
			handle(cfd);
			::close(cfd);
		}
	}

	void handle(int cfd)
	{
		std::string raw;
		char buf[8192];
		size_t hdr_end = std::string::npos;
		size_t content_len = 0u;
		while (true) {
			if (hdr_end != std::string::npos &&
			    raw.size() >= hdr_end + 4u + content_len)
				break;
			const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
			if (n <= 0)
				break;
			raw.append(buf, static_cast<size_t>(n));
			if (hdr_end == std::string::npos) {
				hdr_end = raw.find("\r\n\r\n");
				if (hdr_end != std::string::npos) {
					const std::string h = lower(raw.substr(0u, hdr_end));
					const size_t cl = h.find("content-length:");
					if (cl != std::string::npos)
						content_len = static_cast<size_t>(std::strtoull(
							h.c_str() + cl + 15u, nullptr, 10));
				}
			}
		}
		if (hdr_end == std::string::npos)
			return;

		SeenRequest rq;
		std::istringstream hs(raw.substr(0u, hdr_end));
		std::string line;
		std::getline(hs, line);
		{
			std::istringstream rl(line);
			rl >> rq.method >> rq.path;
		}
		while (std::getline(hs, line)) {
			if (!line.empty() && line.back() == '\r')
				line.pop_back();
			const size_t colon = line.find(':');
			if (colon == std::string::npos)
				continue;
			const std::string name = lower(line.substr(0u, colon));
			size_t vs = colon + 1u;
			while (vs < line.size() && line[vs] == ' ')
				++vs;
			if (name == "authorization")
				rq.authorization = line.substr(vs);
			else if (name == "content-type")
				rq.content_type = line.substr(vs);
		}
		rq.body = raw.substr(hdr_end + 4u, content_len);
		{
			std::lock_guard<std::mutex> lk(mu);
			seen.push_back(rq);
		}

		int status = 200;
		std::string ctype = "application/json";
		std::string body;
		if (!required_auth.empty() && rq.authorization != "Bearer " + required_auth) {
			status = 401;
			body = R"({"error":{"message":"unauthorized"}})";
		} else if (rq.method == "GET" && rq.path == "/v1/models") {
			body = R"({"object":"list","data":[{"id":"mock-model"}]})";
		} else if (rq.method == "GET" && rq.path == "/health") {
			body = R"({"status":"ok"})";
		} else if (rq.method == "GET" && rq.path == "/v1/status") {
			body = R"({"phase":"ready"})";
		} else if (rq.method == "POST" && rq.path == "/v1/chat/completions") {
			body = R"({"model":"mock-model","choices":[{"message":{"content":"pong"},"finish_reason":"stop"}],"usage":{"total_tokens":4}})";
		} else if (rq.method == "POST" && rq.path == "/v1/audio/transcriptions") {
			body = R"({"text":"transcribed over the wire"})";
		} else if (rq.method == "POST" && rq.path == "/v1/audio/speech") {
			ctype = "audio/wav";
			body = audio;
		} else {
			status = 404;
			body = "{}";
		}
		const std::string head = "HTTP/1.1 " + std::to_string(status) +
		                         " X\r\nContent-Type: " + ctype +
		                         "\r\nContent-Length: " + std::to_string(body.size()) +
		                         "\r\nConnection: close\r\n\r\n";
		const std::string out = head + body;
		size_t off = 0u;
		while (off < out.size()) {
			const ssize_t n = ::send(cfd, out.data() + off, out.size() - off, 0);
			if (n <= 0)
				break;
			off += static_cast<size_t>(n);
		}
	}
};

/* Feed `lines` to run_mcp_stdio_loop over pipes; returns everything written to the wire fd. */
std::string run_session(McpServer &server, const std::vector<std::string> &lines)
{
	int in_p[2];
	int out_p[2];
	assert(::pipe(in_p) == 0 && ::pipe(out_p) == 0);
	std::string input;
	for (const std::string &l : lines)
		input += l + "\n";
	assert(input.size() < 32768u);
	assert(::write(in_p[1], input.data(), input.size()) == static_cast<ssize_t>(input.size()));
	::close(in_p[1]);

	std::string wire;
	std::thread reader([&]() {
		char buf[4096];
		for (;;) {
			const ssize_t n = ::read(out_p[0], buf, sizeof(buf));
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				break;
			wire.append(buf, static_cast<size_t>(n));
		}
	});
	const int rc = run_mcp_stdio_loop(server, in_p[0], out_p[1]);
	assert(rc == 0);
	::close(out_p[1]);
	reader.join();
	::close(in_p[0]);
	::close(out_p[0]);
	return wire;
}

std::vector<JsonValue> parse_wire(const std::string &wire)
{
	std::vector<JsonValue> out;
	size_t pos = 0u;
	while (pos < wire.size()) {
		const size_t nl = wire.find('\n', pos);
		assert(nl != std::string::npos); /* every frame is newline terminated */
		const std::string line = wire.substr(pos, nl - pos);
		pos = nl + 1u;
		assert(!line.empty());
		JsonValue v = must_parse(line); /* zero non-JSON bytes on the wire */
		assert(v.is_object() && at(v, "jsonrpc").as_string() == "2.0");
		out.push_back(std::move(v));
	}
	return out;
}

const JsonValue &by_id(const std::vector<JsonValue> &msgs, int64_t id)
{
	for (const JsonValue &m : msgs) {
		if (m.find("id") && m.find("id")->is_int() && m.find("id")->as_int() == id)
			return m;
	}
	std::fprintf(stderr, "no response with id %lld\n", static_cast<long long>(id));
	std::abort();
}

std::string tool_text(const JsonValue &resp)
{
	return at(at(at(resp, "result"), "content").as_array()[0], "text").as_string();
}

std::string msg_line(int id, const std::string &method, const std::string &params_json)
{
	std::string s = "{\"jsonrpc\":\"2.0\",\"id\":" + std::to_string(id);
	s += ",\"method\":\"" + method + "\"";
	if (!params_json.empty())
		s += ",\"params\":" + params_json;
	return s + "}";
}

std::string init_line()
{
	return msg_line(1, "initialize", R"({"protocolVersion":"2025-06-18"})");
}

std::string call_line(int id, const std::string &tool, const std::string &args_json)
{
	std::string params = "{\"name\":\"" + tool + "\",\"arguments\":" + args_json + "}";
	return msg_line(id, "tools/call", params);
}

void run_e2e(bool unix_socket)
{
	const std::string key = "secret-key";
	TempDir td;
	LiveServer srv(unix_socket, key);

	const std::string wav = td.path + "/in.wav";
	const std::string audio_in = fake_wav(2000);
	write_file(wav, audio_in);
	const std::string out_wav = td.path + "/speech-out.wav";

	/* Real CLI parsing and real HTTP; only local inspection seams are stubbed. */
	McpCliOptions opts;
	std::string err;
	{
		EnvGuard e1("CINDER_URL", nullptr);
		EnvGuard e2("CINDER_API_KEY", nullptr);
		assert(parse_mcp_cli_args({"--url", srv.base_url(), "--api-key", key,
		                           "--models-dir", td.path, "--timeout-ms", "20000"},
		                          opts, err) == 0);
	}
	McpBackendOps ops = make_default_mcp_backend_ops();
	ops.probe_daemon = [](const std::string &, DaemonTelemetry *, int) { return -ENOENT; };
	ops.probe_hardware = [](bool) {
		HardwareProfile hw;
		hw.host_ram_bytes = 16ull * kGiB;
		return hw;
	};
	ops.list_models = [](const std::string &) { return std::vector<CachedModel>(); };

	McpServer server;
	register_cinder_mcp_server(server, InstallPaths{}, opts, ops);

	std::vector<std::string> lines;
	lines.push_back(init_line());
	lines.push_back(R"({"jsonrpc":"2.0","method":"notifications/initialized"})");
	lines.push_back(msg_line(2, "tools/list", ""));
	lines.push_back(call_line(3, "cinder_chat", R"({"prompt":"ping"})"));
	lines.push_back(call_line(4, "cinder_transcribe", "{\"audio_path\":\"" + wav + "\"}"));
	lines.push_back(call_line(5, "cinder_speak", R"({"text":"hello"})"));
	const std::string speak_file_args =
		"{\"text\":\"hello\",\"output_path\":\"" + out_wav + "\"}";
	lines.push_back(call_line(6, "cinder_speak", speak_file_args));
	lines.push_back(msg_line(7, "resources/read", R"({"uri":"cinder://models"})"));
	lines.push_back(msg_line(8, "resources/read", R"({"uri":"cinder://status"})"));
	const std::string wire = run_session(server, lines);

	/* No frame may leak the Bearer token; every frame is a clean JSON-RPC message. */
	assert(wire.find(key) == std::string::npos);
	const std::vector<JsonValue> msgs = parse_wire(wire);
	assert(msgs.size() == 8u); /* the notification gets no reply */

	assert(at(at(by_id(msgs, 1), "result"), "protocolVersion").as_string() == "2025-06-18");
	assert(at(at(by_id(msgs, 2), "result"), "tools").as_array().size() == 12u);

	const JsonValue &chat = by_id(msgs, 3);
	assert(!at(at(chat, "result"), "isError").as_bool());
	assert(at(at(at(chat, "result"), "structuredContent"), "content").as_string() == "pong");
	assert(at(at(at(chat, "result"), "structuredContent"), "model").as_string() ==
	       "mock-model");

	const JsonValue &tr = by_id(msgs, 4);
	assert(!at(at(tr, "result"), "isError").as_bool());
	assert(at(at(at(tr, "result"), "structuredContent"), "text").as_string() ==
	       "transcribed over the wire");

	const JsonValue &sp = by_id(msgs, 5);
	assert(!at(at(sp, "result"), "isError").as_bool());
	const JsonValue &spc = at(at(sp, "result"), "structuredContent");
	assert(at(spc, "bytes").as_int() == 1500 &&
	       at(spc, "mime_type").as_string() == "audio/wav");
	assert(base64_decode(at(spc, "audio_base64").as_string()) == srv.audio);

	const JsonValue &sf = by_id(msgs, 6);
	assert(!at(at(sf, "result"), "isError").as_bool());
	assert(read_file(out_wav) == srv.audio && (mode_of(out_wav) & 07777) == 0600);

	const std::string models_txt =
		at(at(at(by_id(msgs, 7), "result"), "contents").as_array()[0], "text").as_string();
	const JsonValue models = must_parse(models_txt);
	assert(at(models, "server_reachable").as_bool());
	assert(at(at(models, "served").as_array()[0], "id").as_string() == "mock-model");
	const JsonValue status = must_parse(
		at(at(at(by_id(msgs, 8), "result"), "contents").as_array()[0], "text").as_string());
	assert(at(at(status, "server"), "reachable").as_bool());
	assert(at(at(status, "server"), "health").is_object());
	assert(!at(at(status, "macrdnad"), "daemon_online").as_bool());

	/* What the server saw: Bearer auth on every request, correct routes and payloads. */
	bool saw_chat = false, saw_upload = false, saw_speech = false;
	const std::vector<SeenRequest> seen = srv.snapshot();
	assert(seen.size() >= 8u);
	for (const SeenRequest &rq : seen) {
		assert(rq.authorization == "Bearer " + key);
		if (rq.path == "/v1/chat/completions") {
			saw_chat = true;
			const JsonValue b = must_parse(rq.body);
			assert(at(b, "model").as_string() == "mock-model");
			assert(at(at(b, "messages").as_array()[0], "content").as_string() ==
			       "ping");
		} else if (rq.path == "/v1/audio/transcriptions") {
			saw_upload = true;
			assert(rq.content_type.rfind("multipart/form-data; boundary=", 0u) == 0u);
			assert(rq.body.find(audio_in) != std::string::npos);
		} else if (rq.path == "/v1/audio/speech") {
			saw_speech = true;
			assert(rq.content_type == "application/json");
			assert(at(must_parse(rq.body), "input").as_string() == "hello");
		}
	}
	assert(saw_chat && saw_upload && saw_speech);

	/* A wrong key is reported as an auth failure and is never echoed anywhere. */
	McpCliOptions bad = opts;
	bad.api_key = "wrong-key-value";
	McpServer server2;
	register_cinder_mcp_server(server2, InstallPaths{}, bad, ops);
	std::vector<std::string> l2;
	l2.push_back(init_line());
	l2.push_back(call_line(2, "cinder_chat", R"({"model":"m","prompt":"x"})"));
	const std::string wire2 = run_session(server2, l2);
	assert(wire2.find("wrong-key-value") == std::string::npos);
	assert(wire2.find(key) == std::string::npos);
	const std::vector<JsonValue> msgs2 = parse_wire(wire2);
	assert(msgs2.size() == 2u);
	assert(at(at(by_id(msgs2, 2), "result"), "isError").as_bool());
	assert(tool_text(by_id(msgs2, 2)).find("401") != std::string::npos);

	/* No key configured at all: also a clean 401. */
	McpCliOptions nokey = opts;
	nokey.api_key.clear();
	McpServer server3;
	register_cinder_mcp_server(server3, InstallPaths{}, nokey, ops);
	std::vector<std::string> l3;
	l3.push_back(init_line());
	l3.push_back(call_line(2, "cinder_list_models", "{}"));
	const std::string wire3 = run_session(server3, l3);
	const std::vector<JsonValue> msgs3 = parse_wire(wire3);
	assert(msgs3.size() == 2u);
	const JsonValue lm = must_parse(tool_text(by_id(msgs3, 2)));
	assert(at(lm, "server_reachable").as_bool() &&
	       at(lm, "server_error").as_string().find("401") != std::string::npos);
}

void test_e2e_tcp_and_unix()
{
	run_e2e(false);
	std::printf("[PASS] test_e2e_stdio_over_tcp\n");
	run_e2e(true);
	std::printf("[PASS] test_e2e_stdio_over_unix_socket\n");

	/* Nothing listening: tools report an actionable error, the session stays healthy. */
	{
		TempDir td;
		McpCliOptions opts;
		std::string err;
		assert(parse_mcp_cli_args({"--url", "unix:" + td.path + "/absent.sock",
		                           "--models-dir", td.path},
		                          opts, err) == 0);
		McpBackendOps ops = make_default_mcp_backend_ops();
		ops.list_models = [](const std::string &) { return std::vector<CachedModel>(); };
		McpServer server;
		register_cinder_mcp_server(server, InstallPaths{}, opts, ops);
		std::vector<std::string> l4;
		l4.push_back(init_line());
		l4.push_back(call_line(2, "cinder_chat", R"({"model":"m","prompt":"x"})"));
		l4.push_back(msg_line(3, "ping", ""));
		const auto msgs = parse_wire(run_session(server, l4));
		assert(msgs.size() == 3u);
		assert(at(at(by_id(msgs, 2), "result"), "isError").as_bool());
		assert(tool_text(by_id(msgs, 2)).find("--url") != std::string::npos);
		assert(at(by_id(msgs, 3), "result").is_object());
		std::printf("[PASS] test_e2e_unreachable_socket\n");
	}
}

/* ---------------------------------------------------------------------------------------------
 * Test: cmd_mcp in a child process (wire-clean stdout, --help, bad args)
 * ------------------------------------------------------------------------------------------- */

struct ChildResult {
	int exit_code = -1;
	std::string out;
	std::string err;
};

ChildResult run_cmd_mcp_child(const std::vector<std::string> &args, const std::string &input,
                              bool stray_print_after)
{
	int in_p[2], out_p[2], err_p[2];
	assert(::pipe(in_p) == 0 && ::pipe(out_p) == 0 && ::pipe(err_p) == 0);
	std::fflush(nullptr);
	const pid_t pid = ::fork();
	assert(pid >= 0);
	if (pid == 0) {
		::dup2(in_p[0], STDIN_FILENO);
		::dup2(out_p[1], STDOUT_FILENO);
		::dup2(err_p[1], STDERR_FILENO);
		for (int fd : {in_p[0], in_p[1], out_p[0], out_p[1], err_p[0], err_p[1]})
			::close(fd);
		const int rc = cmd_mcp(InstallPaths{}, args);
		if (stray_print_after) {
			/* After cmd_mcp redirected fd 1 to stderr, this must not reach the wire. */
			std::printf("STRAY-STDOUT-PRINT\n");
			std::fflush(stdout);
		}
		std::fflush(nullptr); /* _exit() skips stdio teardown */
		::_exit(rc);
	}
	::close(in_p[0]);
	::close(out_p[1]);
	::close(err_p[1]);
	if (!input.empty())
		assert(::write(in_p[1], input.data(), input.size()) ==
		       static_cast<ssize_t>(input.size()));
	::close(in_p[1]);

	ChildResult r;
	auto drain = [](int fd, std::string &dst) {
		char buf[4096];
		for (;;) {
			const ssize_t n = ::read(fd, buf, sizeof(buf));
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				break;
			dst.append(buf, static_cast<size_t>(n));
		}
	};
	std::thread t([&]() { drain(err_p[0], r.err); });
	drain(out_p[0], r.out);
	t.join();
	::close(out_p[0]);
	::close(err_p[0]);
	int status = 0;
	assert(::waitpid(pid, &status, 0) == pid);
	r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
	return r;
}

void test_cmd_mcp_process()
{
	TempDir td;
	EnvGuard e1("CINDER_URL", nullptr);
	EnvGuard e2("CINDER_API_KEY", nullptr);
	EnvGuard e3("CINDER_MODELS_DIR", nullptr);

	/* --help goes to stdout and exits 0 without starting a server. */
	ChildResult r = run_cmd_mcp_child({"--help"}, "", false);
	assert(r.exit_code == 0);
	assert(r.out.find("Usage: cinder mcp") != std::string::npos);
	assert(r.out.find("--read-only") != std::string::npos);
	assert(r.err.empty());

	/* Bad arguments: exit 2, usage on stderr only. */
	r = run_cmd_mcp_child({"--bogus"}, "", false);
	assert(r.exit_code == 2 && r.out.empty());
	assert(r.err.find("unknown option: --bogus") != std::string::npos);

	/* A full session: stdout carries JSON-RPC only; later stdout writes land on stderr. */
	std::string input = init_line() + "\n";
	input += R"({"jsonrpc":"2.0","method":"notifications/initialized"})";
	input += "\n";
	input += msg_line(2, "tools/list", "") + "\n";
	input += call_line(3, "cinder_load_model", R"({"model":"m"})") + "\n";
	input += call_line(4, "cinder_chat", R"({"model":"m","prompt":"x"})") + "\n";
	input += msg_line(5, "ping", "") + "\n";
	r = run_cmd_mcp_child({"--url", "http://127.0.0.1:1", "--models-dir", td.path, "--api-key",
	                       "child-secret", "--read-only", "--timeout-ms", "2000"},
	                      input, true);
	assert(r.exit_code == 0);
	assert(r.out.find("STRAY") == std::string::npos);
	assert(r.err.find("STRAY-STDOUT-PRINT") != std::string::npos);
	assert(r.out.find("child-secret") == std::string::npos &&
	       r.err.find("child-secret") == std::string::npos);
	const std::vector<JsonValue> msgs = parse_wire(r.out);
	assert(msgs.size() == 5u);
	/* Read-only was honoured by the real command wiring: 9 tools, load rejected. */
	assert(at(at(by_id(msgs, 2), "result"), "tools").as_array().size() == 9u);
	assert(at(at(by_id(msgs, 3), "result"), "isError").as_bool());
	assert(tool_text(by_id(msgs, 3)).find("--read-only") != std::string::npos);
	assert(at(at(by_id(msgs, 4), "result"), "isError").as_bool());
	assert(tool_text(by_id(msgs, 4)).find("http://127.0.0.1:1") != std::string::npos);

	/* EOF on stdin ends the process cleanly even with no traffic at all. */
	r = run_cmd_mcp_child({"--url", "http://127.0.0.1:1"}, "", false);
	assert(r.exit_code == 0 && r.out.empty());

	std::printf("[PASS] test_cmd_mcp_process\n");
}

void test_transcribe_and_speak_stream_framing()
{
	TempDir td;
	const std::string wav_path = td.path + "/clip.wav";
	std::string wav(44u + 320u, '\0');
	std::memcpy(wav.data(), "RIFF", 4u);
	std::memcpy(wav.data() + 8u, "WAVEfmt ", 8u);
	write_file(wav_path, wav);

	auto run_oneshot = [&](const std::string &raw_resp,
	                       const std::function<int(const std::string &url)> &fn) -> int {
		int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(sfd >= 0);
		int one = 1;
		(void)::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		sockaddr_in addr{};
		addr.sin_family = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		assert(::bind(sfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0);
		assert(::listen(sfd, 4) == 0);
		socklen_t alen = sizeof(addr);
		assert(::getsockname(sfd, reinterpret_cast<sockaddr *>(&addr), &alen) == 0);
		const uint16_t port = ntohs(addr.sin_port);
		std::thread th([sfd, raw_resp]() {
			const int cfd = ::accept(sfd, nullptr, nullptr);
			::close(sfd);
			if (cfd < 0)
				return;
			char buf[4096];
			std::string req;
			size_t hdr_end = std::string::npos;
			size_t cl = 0u;
			while (true) {
				const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
				if (n <= 0)
					break;
				req.append(buf, static_cast<size_t>(n));
				if (hdr_end == std::string::npos) {
					hdr_end = req.find("\r\n\r\n");
					if (hdr_end != std::string::npos) {
						const size_t pos = req.find("Content-Length:");
						if (pos != std::string::npos && pos < hdr_end) {
							cl = static_cast<size_t>(std::strtoull(
								req.c_str() + pos + 15u, nullptr,
								10));
						}
					}
				}
				if (hdr_end != std::string::npos && req.size() >= hdr_end + 4u + cl)
					break;
			}
			size_t off = 0u;
			while (off < raw_resp.size()) {
				const ssize_t w = ::send(cfd, raw_resp.data() + off,
				                         raw_resp.size() - off, 0);
				if (w <= 0)
					break;
				off += static_cast<size_t>(w);
			}
			::close(cfd);
		});
		const int rc = fn("http://127.0.0.1:" + std::to_string(port));
		th.join();
		return rc;
	};

	auto mk_chunk = [](const std::string &s) {
		char hx[32];
		std::snprintf(hx, sizeof(hx), "%zx\r\n", s.size());
		return std::string(hx) + s + "\r\n";
	};

	const std::string ev_delta =
		"event: transcript.text.delta\n"
		"data: {\"type\":\"transcript.text.delta\",\"delta\":\"hello\"}\n\n";
	const std::string ev_done =
		"event: transcript.text.done\n"
		"data: {\"type\":\"transcript.text.done\",\"text\":\"hello\"}\n\n";
	const std::string ev_extra =
		"event: transcript.text.delta\n"
		"data: {\"type\":\"transcript.text.delta\",\"delta\":\"EXTRA\"}\n\n";

	/* 1. transcript.text.done followed by truncated chunked (no 0\r\n\r\n) -> failure (1). */
	{
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
			"Transfer-Encoding: chunked\r\n\r\n" +
			mk_chunk(ev_delta + ev_done); /* missing 0\r\n\r\n */
		const std::string out_p = td.path + "/trunc_ck.txt";
		const int rc = run_oneshot(resp, [&](const std::string &url) {
			return cmd_transcribe(InstallPaths{}, {wav_path, "--server", url,
			                                       "--stream", "--output", out_p});
		});
		assert(rc == 1);
	}

	/* 2. transcript.text.done followed by truncated Content-Length -> failure (1). */
	{
		const std::string sse = ev_delta + ev_done;
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
			"Content-Length: " +
			std::to_string(sse.size() + 32u) + "\r\nConnection: close\r\n\r\n" + sse;
		const std::string out_p = td.path + "/trunc_cl.txt";
		const int rc = run_oneshot(resp, [&](const std::string &url) {
			return cmd_transcribe(InstallPaths{}, {wav_path, "--server", url,
			                                       "--stream", "--output", out_p});
		});
		assert(rc == 1);
	}

	/* 3. Unterminated transcript.text.done on truncated framing -> failure (1). */
	{
		const std::string sse_no_blank =
			ev_delta + "event: transcript.text.done\n"
				   "data: {\"type\":\"transcript.text.done\",\"text\":\"hello\"}";
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
			"Transfer-Encoding: chunked\r\n\r\n" +
			mk_chunk(sse_no_blank);
		const std::string out_p = td.path + "/unterm_trunc.txt";
		const int rc = run_oneshot(resp, [&](const std::string &url) {
			return cmd_transcribe(InstallPaths{}, {wav_path, "--server", url,
			                                       "--stream", "--output", out_p});
		});
		assert(rc == 1);
	}

	/* 4. Valid transcript.text.done + trailing event + 0\r\n\r\n -> success (0) and trailing event ignored. */
	{
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
			"Transfer-Encoding: chunked\r\n\r\n" +
			mk_chunk(ev_delta + ev_done + ev_extra) + "0\r\n\r\n";
		const std::string out_p = td.path + "/valid_done.txt";
		const int rc = run_oneshot(resp, [&](const std::string &url) {
			return cmd_transcribe(InstallPaths{}, {wav_path, "--server", url,
			                                       "--stream", "--output", out_p});
		});
		assert(rc == 0);
		std::ifstream ifs(out_p, std::ios::binary);
		std::string txt((std::istreambuf_iterator<char>(ifs)),
		                std::istreambuf_iterator<char>());
		assert(txt == "hello\n");
	}

	/* 5. cmd_speak rejects oversized declared Content-Length (> 256 MiB) before creating output file. */
	{
		const std::string out_wav = td.path + "/oversized_speak.wav";
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n"
			"Content-Length: 268435457\r\nConnection: close\r\n\r\nRIFF";
		const int rc = run_oneshot(resp, [&](const std::string &url) {
			return cmd_speak(InstallPaths{},
			                 {"hello", "--server", url, "--output", out_wav});
		});
		assert(rc == 1);
		assert(::access(out_wav.c_str(), F_OK) != 0);
	}

	/* 6. cmd_transcribe --stream still rejects > 64 MiB Content-Length non-SSE JSON upfront. */
	{
		const std::string out_txt = td.path + "/oversized_transcribe.txt";
		const std::string resp =
			"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
			"Content-Length: 67108865\r\nConnection: close\r\n\r\n{\"text\":";
		const int rc = run_oneshot(resp, [&](const std::string &url) {
			return cmd_transcribe(InstallPaths{}, {wav_path, "--server", url,
			                                       "--stream", "--output", out_txt});
		});
		assert(rc == 1);
		assert(::access(out_txt.c_str(), F_OK) != 0);
	}

	std::printf("[PASS] test_transcribe_and_speak_stream_framing\n");
}

volatile sig_atomic_t g_test_speak_eintr_cancel = 0;

void on_test_speak_sigusr1(int /*sig*/)
{
	g_test_speak_eintr_cancel = 1;
}

void on_test_speak_sigusr1_noop(int /*sig*/) {}

void test_speak_write_all_fd_eintr_cancel()
{
	struct SigGuard {
		struct sigaction prev{};
		explicit SigGuard(void (*handler)(int))
		{
			struct sigaction sa{};
			sa.sa_handler = handler;
			sigemptyset(&sa.sa_mask);
			sa.sa_flags = 0; /* no SA_RESTART so ::write returns EINTR */
			assert(::sigaction(SIGUSR1, &sa, &prev) == 0);
		}
		~SigGuard()
		{
			(void)::sigaction(SIGUSR1, &prev, nullptr);
		}
	};

	auto prefill_pipe = [](int write_fd) -> size_t {
		const int fl = ::fcntl(write_fd, F_GETFL, 0);
		assert(fl >= 0);
		assert(::fcntl(write_fd, F_SETFL, fl | O_NONBLOCK) == 0);
		char fill[4096];
		std::memset(fill, 'p', sizeof(fill));
		size_t filled = 0u;
		for (;;) {
			const ssize_t w = ::write(write_fd, fill, sizeof(fill));
			if (w > 0) {
				filled += static_cast<size_t>(w);
				continue;
			}
			assert(w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK));
			break;
		}
		assert(::fcntl(write_fd, F_SETFL, fl) == 0);
		return filled;
	};

	/* 1. EINTR on a full pipe with cancel_flag set returns -ECANCELED immediately. */
	{
		int fds[2]{-1, -1};
		assert(::pipe(fds) == 0);
		(void)prefill_pipe(fds[1]);
		g_test_speak_eintr_cancel = 0;
		SigGuard sg(on_test_speak_sigusr1);

		const std::string payload(64u, 'a');
		const pthread_t writer_tid = ::pthread_self();
		std::atomic<bool> writer_done{false};
		std::atomic<int> read_fd{fds[0]};
		std::thread killer([&]() {
			::usleep(30000);
			(void)::pthread_kill(writer_tid, SIGUSR1);
			/* Bounded escape: close read end if signal somehow raced before write(). */
			for (int i = 0; i < 100 && !writer_done.load(); ++i)
				::usleep(10000);
			if (!writer_done.load()) {
				const int fd = read_fd.exchange(-1);
				if (fd >= 0)
					::close(fd);
			}
		});
		const int rc = cinder::cli::write_all_fd(fds[1], payload.data(), payload.size(),
		                                         &g_test_speak_eintr_cancel);
		writer_done.store(true);
		killer.join();
		const int rem_rfd = read_fd.exchange(-1);
		if (rem_rfd >= 0)
			::close(rem_rfd);
		::close(fds[1]);
		assert(rc == -ECANCELED);
		assert(g_test_speak_eintr_cancel == 1);
	}

	/* 2. EINTR on a full pipe with cancel_flag == 0 retries and completes once reader drains. */
	{
		int fds[2]{-1, -1};
		assert(::pipe(fds) == 0);
		const size_t prefilled = prefill_pipe(fds[1]);
		volatile sig_atomic_t cancel_zero = 0;
		SigGuard sg(on_test_speak_sigusr1_noop);

		const std::string payload(64u * 1024u, 'b');
		const pthread_t writer_tid = ::pthread_self();
		std::string drained;
		std::thread drainer([&]() {
			::usleep(20000);
			(void)::pthread_kill(writer_tid, SIGUSR1);
			::usleep(10000);
			char buf[8192];
			for (;;) {
				const ssize_t r = ::read(fds[0], buf, sizeof(buf));
				if (r < 0 && errno == EINTR)
					continue;
				if (r <= 0)
					break;
				drained.append(buf, static_cast<size_t>(r));
			}
		});
		const int rc = cinder::cli::write_all_fd(fds[1], payload.data(), payload.size(),
		                                         &cancel_zero);
		::close(fds[1]);
		drainer.join();
		::close(fds[0]);
		assert(rc == 0);
		assert(drained.size() == prefilled + payload.size());
		assert(drained.substr(prefilled) == payload);
	}

	std::printf("[PASS] test_speak_write_all_fd_eintr_cancel\n");
}

} /* namespace */

int main()
{
	std::printf("=== test_cinder_mcp ===\n");
	test_cli_arg_parsing();
	test_registration_surface();
	test_list_models_tool();
	test_model_info_tool();
	test_status_tool();
	test_doctor_tool();
	test_chat_tool();
	test_embed_and_rerank_tools();
	test_transcribe_tool();
	test_speak_tool();
	test_load_and_unload_tools();
	test_pull_tool();
	test_read_only_mode();
	test_resources();
	test_api_key_never_echoed();
	test_e2e_tcp_and_unix();
	test_cmd_mcp_process();
	test_transcribe_and_speak_stream_framing();
	test_speak_write_all_fd_eintr_cancel();
	std::printf("All cinder mcp tests passed\n");
	return 0;
}
