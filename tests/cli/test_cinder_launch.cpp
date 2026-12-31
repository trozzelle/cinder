/*
 * Cinder CLI unit tests: tests/test_cinder_launch.cpp
 *
 * Offline tests for `cinder launch`: arg parsing & validation, URL normalization,
 * agent launch plans (claude, codex, opencode, pi, omp, env, exec), secret
 * redaction, smart attach-first endpoint discovery (exact + alias match, 401,
 * timeout, dead --url), PATH resolution, recursive no-follow temp-dir cleanup,
 * env override/unset, signal forwarding (128+sig), nohup (SIG_IGN), and exec
 * failure reporting.
 */

#include "cli/cinder_launch.h"
#include "base/json.h"

#include <arpa/inet.h>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace cinder::cli;
using cinder::JsonValue;
using cinder::json_parse;

namespace {

std::string find_env(const LaunchPlan &p, std::string_view key)
{
	for (const auto &[k, v] : p.env_vars) {
		if (k == key)
			return v;
	}
	return {};
}

bool has_env(const LaunchPlan &p, std::string_view key)
{
	for (const auto &[k, _] : p.env_vars) {
		if (k == key)
			return true;
	}
	return false;
}

bool has_unset(const LaunchPlan &p, std::string_view key)
{
	for (const auto &k : p.env_unsets) {
		if (k == key)
			return true;
	}
	return false;
}

struct MockModelsServer {
	int               listen_fd   = -1;
	uint16_t          port        = 0u;
	std::atomic<bool> stop{false};
	std::thread       worker;
	int               http_status = 200;
	int               delay_ms    = 0;
	std::string       models_body;
	std::string       expected_bearer;
	std::atomic<int>  auth_matches{0};

	MockModelsServer(std::string body, std::string bearer = {}, int status = 200, int delay = 0)
		: http_status(status), delay_ms(delay), models_body(std::move(body)), expected_bearer(std::move(bearer))
	{
		listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
		assert(listen_fd >= 0);
		int one = 1;
		(void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
		struct sockaddr_in addr{};
		addr.sin_family      = AF_INET;
		addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
		addr.sin_port        = htons(0);
		assert(::bind(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) == 0);
		socklen_t len = sizeof(addr);
		assert(::getsockname(listen_fd, reinterpret_cast<struct sockaddr *>(&addr), &len) == 0);
		port = ntohs(addr.sin_port);
		assert(::listen(listen_fd, 8) == 0);

		worker = std::thread([this]() {
			while (!stop.load()) {
				const int cfd = ::accept(listen_fd, nullptr, nullptr);
				if (cfd < 0)
					break;
				std::string req;
				char buf[2048];
				while (req.find("\r\n\r\n") == std::string::npos) {
					const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
					if (n <= 0)
						break;
					req.append(buf, static_cast<size_t>(n));
				}
				if (!expected_bearer.empty() &&
				    req.find("Authorization: Bearer " + expected_bearer + "\r\n") != std::string::npos) {
					auth_matches.fetch_add(1);
				}
				if (delay_ms > 0) {
					int remaining = delay_ms;
					while (remaining > 0 && !stop.load()) {
						const int sl = (remaining > 50) ? 50 : remaining;
						::usleep(static_cast<useconds_t>(sl * 1000));
						remaining -= sl;
					}
				}
				if (!stop.load()) {
					const char *reason = (http_status == 200) ? "OK" :
							     (http_status == 401) ? "Unauthorized" : "Error";
					const std::string resp =
						"HTTP/1.1 " + std::to_string(http_status) + " " + reason +
						"\r\nContent-Type: application/json\r\nContent-Length: " +
						std::to_string(models_body.size()) + "\r\nConnection: close\r\n\r\n" +
						models_body;
					size_t off = 0u;
					while (off < resp.size()) {
						const ssize_t n = ::send(cfd, resp.data() + off, resp.size() - off, 0);
						if (n <= 0)
							break;
						off += static_cast<size_t>(n);
					}
				}
				::close(cfd);
			}
		});
	}

	~MockModelsServer()
	{
		stop.store(true);
		if (listen_fd >= 0) {
			::shutdown(listen_fd, SHUT_RDWR);
			::close(listen_fd);
		}
		if (worker.joinable())
			worker.join();
	}

	std::string url() const
	{
		return "http://127.0.0.1:" + std::to_string(port);
	}
};

void test_parse_launch_args_and_url_validation()
{
	LaunchOptions opts;
	std::string err;

	assert(parse_launch_args({"claude", "coder:fast", "--url", "http://127.0.0.1:18080/v1/",
				  "--api-key", "k123", "--", "-p", "hello"},
				 opts, err) == 0);
	assert(opts.target == LaunchTarget::Claude);
	assert(opts.model == "coder:fast");
	assert(normalize_launch_base_url(opts.url) == "http://127.0.0.1:18080");
	assert(opts.api_key == "k123");
	assert(opts.extra_args == (std::vector<std::string>{"-p", "hello"}));

	/* URL normalization edge cases (authority must never be mangled). */
	assert(normalize_launch_base_url("http://v1") == "http://v1");
	assert(normalize_launch_base_url("http://v1/") == "http://v1");
	assert(normalize_launch_base_url("http://v1/v1/") == "http://v1");
	assert(normalize_launch_base_url("http://127.0.0.1:18080/prefix/v1/") == "http://127.0.0.1:18080/prefix");
	assert(normalize_launch_base_url("http://127.0.0.1:18080/myv1") == "http://127.0.0.1:18080/myv1");
	assert(normalize_launch_base_url("http://[::1]:18080/v1") == "http://[::1]:18080");

	/* AF_UNIX endpoints: supported for env, exec, and --print-env; rejected for third-party
	 * agent targets whose HTTP stacks require http:// TCP URLs. */
	assert(parse_launch_args({"env", "--url", "unix:/tmp/cinder.sock"}, opts, err) == 0);
	assert(normalize_launch_base_url(opts.url) == "http+unix://%2Ftmp%2Fcinder.sock");
	assert(parse_launch_args(
		       {"exec", "--url=http+unix://%2Ftmp%2Fcinder.sock/v1/", "--", "env"}, opts,
		       err) == 0);
	assert(normalize_launch_base_url(opts.url) == "http+unix://%2Ftmp%2Fcinder.sock");
	assert(parse_launch_args({"claude", "--print-env", "--url", "unix:/tmp/cinder.sock"}, opts,
	                         err) == 0);
	assert(parse_launch_args({"claude", "--url", "unix:/tmp/cinder.sock"}, opts, err) != 0);
	assert(err.find("requires an http:// TCP URL") != std::string::npos);
	assert(parse_launch_args({"codex", "--url", "http+unix://%2Ftmp%2Fcinder.sock"}, opts,
	                         err) != 0);
	assert(normalize_launch_base_url("unix:/tmp/cinder.sock/") ==
	       "http+unix://%2Ftmp%2Fcinder.sock");
	assert(normalize_launch_base_url("http+unix://%2Ftmp%2Fcinder.sock/v1") ==
	       "http+unix://%2Ftmp%2Fcinder.sock");
	assert(normalize_launch_base_url("unix:/tmp/cinder.sock") + "/v1/models" ==
	       "http+unix://%2Ftmp%2Fcinder.sock/v1/models");

	assert(parse_launch_args({"claude", "--url", "http://[::1]:18080/v1"}, opts, err) == 0);
	assert(parse_launch_args({"env", "--url=http://127.0.0.1:18080"}, opts, err) == 0);
	assert(opts.target == LaunchTarget::Env);
	assert(opts.print_env);

	assert(parse_launch_args({"exec", "--url", "http://127.0.0.1:18080", "--", "python3", "run.py"},
				 opts, err) == 0);
	assert(opts.target == LaunchTarget::Exec);
	assert(opts.extra_args == (std::vector<std::string>{"python3", "run.py"}));

	assert(parse_launch_args({"pi", "m.gguf", "--managed", "--mode", "single-metal",
				  "--kv-type", "q8_0", "--context-len", "8192",
				  "--serve-arg", "--fast-prefill", "--startup-timeout", "60"},
				 opts, err) == 0);
	assert(opts.target == LaunchTarget::Pi);
	assert(opts.managed);
	assert(opts.mode == "single-metal");
	assert(opts.kv_type == "q8_0");
	assert(opts.context_len == 8192u);
	assert(opts.serve_args == (std::vector<std::string>{"--fast-prefill"}));
	assert(opts.startup_timeout_sec == 60u);

	/* `--context-len auto` and managed server arg defaults. */
	assert(parse_launch_args({"claude", "m.gguf", "--managed", "--context-len", "auto"}, opts, err) == 0);
	assert(opts.context_len == 0u);
	assert(opts.context_len_explicit);
	assert(build_managed_serve_args(opts) == (std::vector<std::string>{"--context-len", "auto"}));

	assert(parse_launch_args({"claude", "m.gguf", "--managed", "--mode", "single-metal"}, opts, err) == 0);
	assert(build_managed_serve_args(opts) == (std::vector<std::string>{
		"--mode", "single-metal", "--context-len", "auto"}));

	assert(parse_launch_args({"claude", "m.gguf", "--managed", "--context-len", "16384"}, opts, err) == 0);
	assert(build_managed_serve_args(opts) == (std::vector<std::string>{"--context-len", "16384"}));

	assert(parse_launch_args({"claude", "m.gguf", "--managed", "--serve-arg", "--context=12288"}, opts, err) == 0);
	assert(build_managed_serve_args(opts) == (std::vector<std::string>{"--context=12288"}));

	for (const char *kv : {"f16", "bf16", "fp8", "f8_e4m3", "q8_0", "q4_0", "tq4", "tq3"}) {
		LaunchOptions kv_opts;
		std::string kv_err;
		assert(parse_launch_args({"claude", "m.gguf", "--managed", "--kv-type", kv},
		                         kv_opts, kv_err) == 0);
		assert(kv_opts.kv_type == kv);
	}

	auto expect_fail = [](const std::vector<std::string> &args) {
		LaunchOptions o;
		std::string e;
		assert(parse_launch_args(args, o, e) == -EINVAL);
		assert(!e.empty());
	};

	expect_fail({});
	expect_fail({"unknown-agent"});
	expect_fail({"claude", "--url", "https://example.com"});
	expect_fail({"claude", "--url", "http://"});
	expect_fail({"claude", "--url", "http:///v1"});
	expect_fail({"claude", "--url", "http://:18080"});
	expect_fail({"claude", "--url", "http://127.0.0.1:0"});
	expect_fail({"claude", "--url", "http://127.0.0.1:99999"});
	expect_fail({"claude", "--url", "http://127.0.0.1:18080?x=1"});
	expect_fail({"claude", "--url", "http://127.0.0.1:18080#frag"});
	expect_fail({"claude", "--url", "http://user@127.0.0.1:18080"});
	expect_fail({"claude", "--url", "http://[::1]:bad"});
	expect_fail({"claude", "--url", "unix:"});
	expect_fail({"claude", "--url", "unix:/"});
	expect_fail({"claude", "--url", "unix:/tmp/a b.sock"});
	expect_fail({"claude", "--url", "unix:/tmp/cinder.sock?x=1"});
	expect_fail({"claude", "--url", "http+unix://"});
	expect_fail({"claude", "--url", "http+unix://%ZZ"});
	expect_fail({"claude", "--url", "http+unix://%2Ftmp%2Fcinder.sock#frag"});
	expect_fail({"claude", "m.gguf", "--url", "unix:/tmp/cinder.sock", "--managed"});
	expect_fail({"claude", "m.gguf", "--url", "http://127.0.0.1:18080", "--managed"});
	expect_fail({"claude", "--managed"});
	expect_fail({"env", "m.gguf", "--managed"});
	expect_fail({"env", "--", "echo", "hi"});
	expect_fail({"pi", "--print-env"});
	expect_fail({"omp", "--print-env"});
	expect_fail({"exec", "--url", "http://127.0.0.1:18080"});
	expect_fail({"claude", "--mode", "invalid"});
	expect_fail({"claude", "--kv-type", "int4"});
	expect_fail({"claude", "--context-len", "0"});
	expect_fail({"claude", "--startup-timeout", "99999"});
	expect_fail({"claude", "m1", "m2"});
}

void test_build_launch_plans_all_targets()
{
	LaunchEndpoint ep;
	ep.base_url = "http://127.0.0.1:18080";
	ep.model_id = "qwen3-coder";
	ep.available_models = {
		{"qwen3-coder", 65536u},
		{"llama-fast", 16384u},
	};

	/* 1. Claude Code (including cloud-redirect env unsets + secret redaction in dry-run) */
	{
		LaunchOptions opts;
		opts.target     = LaunchTarget::Claude;
		opts.api_key    = "sk-local-secret";
		opts.extra_args = {"-p", "fix bug"};
		const LaunchPlan p = build_launch_plan(opts, ep);
		assert(p.binary == "claude");
		assert(!p.needs_temp_dir);
		assert(find_env(p, "ANTHROPIC_BASE_URL") == "http://127.0.0.1:18080");
		assert(find_env(p, "ANTHROPIC_AUTH_TOKEN") == "sk-local-secret");
		assert(has_env(p, "ANTHROPIC_API_KEY") && find_env(p, "ANTHROPIC_API_KEY").empty());
		assert(find_env(p, "ANTHROPIC_MODEL") == "qwen3-coder");
		assert(find_env(p, "ANTHROPIC_DEFAULT_SONNET_MODEL") == "qwen3-coder");
		assert(find_env(p, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC") == "1");
		assert(has_unset(p, "CLAUDE_CODE_USE_BEDROCK"));
		assert(has_unset(p, "CLAUDE_CODE_USE_VERTEX"));
		assert(has_unset(p, "CLAUDE_CODE_USE_FOUNDRY"));
		assert(has_unset(p, "ANTHROPIC_CUSTOM_HEADERS"));
		assert(p.argv == (std::vector<std::string>{"claude", "--model", "qwen3-coder", "-p", "fix bug"}));

		const std::string sh = format_launch_env_shell(p);
		assert(sh.find("unset CLAUDE_CODE_USE_BEDROCK\n") != std::string::npos);

		const std::string dr = format_launch_dry_run(p);
		assert(dr.find("sk-local-secret") == std::string::npos);
		assert(dr.find("ANTHROPIC_AUTH_TOKEN='<redacted>'") != std::string::npos);
	}

	/* 2. Codex CLI */
	{
		LaunchOptions opts;
		opts.target = LaunchTarget::Codex;
		const LaunchPlan p = build_launch_plan(opts, ep);
		assert(p.binary == "codex");
		assert(!p.needs_temp_dir);
		assert(find_env(p, "OPENAI_BASE_URL") == "http://127.0.0.1:18080/v1");
		assert(find_env(p, "OPENAI_API_KEY") == "cinder");
		assert(p.argv[0] == "codex");
		bool saw_wire_responses = false;
		for (const auto &a : p.argv) {
			if (a == "model_providers.cinder.wire_api=\"responses\"")
				saw_wire_responses = true;
		}
		assert(saw_wire_responses);
	}

	/* 3. OpenCode (including secret redaction in dry-run) */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::OpenCode;
		opts.api_key = "top-secret-key";
		const LaunchPlan p = build_launch_plan(opts, ep);
		assert(p.binary == "opencode");
		assert(!p.needs_temp_dir);
		assert(p.argv == (std::vector<std::string>{"opencode", "--model", "cinder/qwen3-coder"}));
		const std::string cfg_str = find_env(p, "OPENCODE_CONFIG_CONTENT");
		JsonValue cfg;
		assert(json_parse(cfg_str, cfg) == 0 && cfg.is_object());
		const JsonValue *prov = cfg.find("provider");
		assert(prov && prov->is_object());
		const JsonValue *cinder_p = prov->find("cinder");
		assert(cinder_p && cinder_p->is_object());
		const JsonValue *options = cinder_p->find("options");
		assert(options && options->find("baseURL")->as_string() == "http://127.0.0.1:18080/v1");
		assert(options && options->find("apiKey")->as_string() == "top-secret-key");
		const JsonValue *models = cinder_p->find("models");
		assert(models && models->find("qwen3-coder") != nullptr);
		assert(models && models->find("llama-fast") != nullptr);

		const std::string dr = format_launch_dry_run(p);
		assert(dr.find("top-secret-key") == std::string::npos);
		assert(dr.find("<redacted>") != std::string::npos);
	}

	/* 4. Pi & OMP (-e cinder-provider.js; no PI_CODING_AGENT_DIR swap; no secret on disk) */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::Pi;
		opts.api_key = "my-secret-token";
		const LaunchPlan pi_p = build_launch_plan(opts, ep, "/tmp/fake-dir");
		assert(pi_p.binary == "pi");
		assert(pi_p.needs_temp_dir);
		assert(!has_env(pi_p, "PI_CODING_AGENT_DIR"));
		assert(!has_env(pi_p, "PI_CODING_AGENT_SESSION_DIR"));
		assert(find_env(pi_p, "OPENAI_API_KEY") == "my-secret-token");
		assert(pi_p.argv == (std::vector<std::string>{
			"pi", "-e", "/tmp/fake-dir/cinder-provider.js", "--provider", "cinder", "--model", "qwen3-coder"}));
		assert(pi_p.temp_files.size() == 1u);
		assert(pi_p.temp_files.count("cinder-provider.js") == 1u);
		const std::string &pi_js = pi_p.temp_files.at("cinder-provider.js");
		assert(pi_js.find("pi.registerProvider(\"cinder\"") != std::string::npos);
		assert(pi_js.find("\"apiKey\":\"$OPENAI_API_KEY\"") != std::string::npos);
		assert(pi_js.find("my-secret-token") == std::string::npos);
		assert(pi_js.find("\"contextWindow\":65536") != std::string::npos);

		opts.target = LaunchTarget::Omp;
		const LaunchPlan omp_p = build_launch_plan(opts, ep, "/tmp/fake-dir");
		assert(omp_p.binary == "omp");
		assert(omp_p.needs_temp_dir);
		assert(!has_env(omp_p, "PI_CODING_AGENT_DIR"));
		assert(!has_env(omp_p, "PI_CODING_AGENT_SESSION_DIR"));
		assert(omp_p.argv == (std::vector<std::string>{
			"omp", "-e", "/tmp/fake-dir/cinder-provider.js", "--model", "cinder/qwen3-coder"}));
		const std::string &omp_js = omp_p.temp_files.at("cinder-provider.js");
		assert(omp_js.find("\"apiKey\":\"OPENAI_API_KEY\"") != std::string::npos);
		assert(omp_js.find("my-secret-token") == std::string::npos);
	}

	/* 5. Managed --context-len propagation & <base>:<profile> context window inheritance */
	{
		LaunchOptions opts;
		opts.target      = LaunchTarget::Pi;
		opts.context_len = 16384u;
		LaunchEndpoint managed_ep;
		managed_ep.base_url     = "http://127.0.0.1:19999";
		managed_ep.model_id     = "m.gguf";
		managed_ep.uses_managed = true;
		managed_ep.available_models = {{"m.gguf", 0u}};
		const LaunchPlan p = build_launch_plan(opts, managed_ep);
		assert(p.temp_files.at("cinder-provider.js").find("\"contextWindow\":16384") != std::string::npos);

		LaunchOptions prof_opts;
		prof_opts.target = LaunchTarget::Omp;
		LaunchEndpoint prof_ep;
		prof_ep.base_url = "http://127.0.0.1:18080";
		prof_ep.model_id = "qwen3-coder:fast";
		prof_ep.available_models = {{"qwen3-coder", 65536u}};
		const LaunchPlan pp = build_launch_plan(prof_opts, prof_ep);
		assert(pp.temp_files.at("cinder-provider.js").find("\"contextWindow\":65536") != std::string::npos);
	}

	/* 6. Env & shell quoting & dry-run */
	{
		assert(shell_quote_posix("a'b $c") == "'a'\\''b $c'");
		LaunchOptions opts;
		opts.target  = LaunchTarget::Env;
		opts.api_key = "k'with'quotes";
		const LaunchPlan ep_plan = build_launch_plan(opts, ep);
		const std::string sh = format_launch_env_shell(ep_plan);
		assert(sh.find("export OPENAI_BASE_URL='http://127.0.0.1:18080/v1'\n") != std::string::npos);
		assert(sh.find("export ANTHROPIC_BASE_URL='http://127.0.0.1:18080'\n") != std::string::npos);
		assert(sh.find("export OPENAI_API_KEY='k'\\''with'\\''quotes'\n") != std::string::npos);
		assert(sh.find("export ANTHROPIC_API_KEY='k'\\''with'\\''quotes'\n") != std::string::npos);
		assert(find_env(ep_plan, "ANTHROPIC_API_KEY") == "k'with'quotes");
		const std::string dr = format_launch_dry_run(ep_plan);
		assert(dr.find("Target:   env\n") != std::string::npos);
		assert(dr.find("Model:    qwen3-coder\n") != std::string::npos);
		assert(dr.find("k'with'quotes") == std::string::npos);
	}
}

void test_smart_attach_first_endpoint_resolution()
{
	/* Synthetic local cache dir for testing alias resolution without touching host cache. */
	char cache_tmpl[] = "/tmp/cinder_launch_cache_XXXXXX";
	char *cdir = ::mkdtemp(cache_tmpl);
	assert(cdir != nullptr);
	const std::string models_dir(cdir);
	const std::string cached_entry = models_dir + "/acme--demo-model";
	assert(::mkdir(cached_entry.c_str(), 0755) == 0);
	{
		std::ofstream mf(cached_entry + "/cinder-model.json");
		assert(mf.is_open());
		mf << R"({"id":"acme/demo-model","format":"mlx","entry":"."})";
	}
	const std::string local_gguf = models_dir + "/local-test.gguf";
	{
		std::ofstream gf(local_gguf);
		assert(gf.is_open());
		gf << "GGUF";
	}

	MockModelsServer srv(
		R"({"object":"list","data":[)"
		R"({"id":"coder","context_length":65536},)"
		R"({"id":"coder:thinking","context_length":65536},)"
		R"({"id":"acme--demo-model","max_model_len":32768},)"
		R"({"id":"local-test.gguf"})"
		R"(]})",
		"secret99");

	/* 1. No model, no --url -> attaches to default probe URL & picks first model. */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::Claude;
		opts.api_key = "secret99";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, srv.url(), ep, &err, models_dir) == 0);
		assert(!ep.uses_managed);
		assert(ep.base_url == srv.url());
		assert(ep.model_id == "coder");
		assert(ep.available_models.size() == 4u);
		assert(srv.auth_matches.load() >= 1);
	}

	/* 2. Exact router profile (`coder:thinking`) matches directly -> attaches. */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::Codex;
		opts.model   = "coder:thinking";
		opts.api_key = "secret99";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, srv.url(), ep, &err, models_dir) == 0);
		assert(!ep.uses_managed);
		assert(ep.model_id == "coder:thinking");
	}

	/* 3. Unlisted suffix (`coder:typo`) does NOT false-match `coder` -> falls back to managed with info. */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::Codex;
		opts.model   = "coder:typo";
		opts.api_key = "secret99";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, srv.url(), ep, &err, models_dir) == 0);
		assert(ep.uses_managed);
		assert(ep.model_id == "coder:typo");
		assert(!ep.info.empty());
	}

	/* 4. Cached HF ref (`acme/demo-model`) matches plain `cinder serve` alias (`acme--demo-model`). */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::Claude;
		opts.model   = "acme/demo-model";
		opts.api_key = "secret99";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, srv.url(), ep, &err, models_dir) == 0);
		assert(!ep.uses_managed);
		assert(ep.base_url == srv.url());
		assert(ep.model_id == "acme--demo-model");
	}

	/* 5. Local GGUF file path matches plain `cinder serve` leaf alias (`local-test.gguf`). */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::Claude;
		opts.model   = local_gguf;
		opts.api_key = "secret99";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, srv.url(), ep, &err, models_dir) == 0);
		assert(!ep.uses_managed);
		assert(ep.model_id == "local-test.gguf");
	}

	/* 6. Unlisted model with --print-env -> refuses managed fallback with -ENOTSUP (exit 2). */
	{
		LaunchOptions opts;
		opts.target    = LaunchTarget::Env;
		opts.model     = "other/unloaded-model";
		opts.print_env = true;
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, srv.url(), ep, &err, models_dir) == -ENOTSUP);
	}

	/* 7. Explicit --url with unlisted model -> attaches with non-fatal warning. */
	{
		LaunchOptions opts;
		opts.target  = LaunchTarget::Claude;
		opts.url     = srv.url() + "/v1/";
		opts.model   = "lazy-alias";
		opts.api_key = "secret99";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, "http://127.0.0.1:1", ep, &err, models_dir) == 0);
		assert(!ep.uses_managed);
		assert(ep.base_url == srv.url());
		assert(ep.model_id == "lazy-alias");
		assert(!ep.warning.empty());
	}

	/* 8. Explicit --url pointing to dead port: live launch fails; --dry-run warns. */
	{
		LaunchOptions opts;
		opts.target = LaunchTarget::Claude;
		opts.url    = "http://127.0.0.1:1";
		opts.model  = "some-model";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, "http://127.0.0.1:1", ep, &err, models_dir) == -ECONNREFUSED);

		opts.dry_run = true;
		assert(resolve_launch_endpoint(opts, "http://127.0.0.1:1", ep, &err, models_dir) == 0);
		assert(!ep.warning.empty());
	}

	/* 9. Offline default port with no model -> clear actionable error. */
	{
		LaunchOptions opts;
		opts.target = LaunchTarget::Claude;
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, "http://127.0.0.1:1", ep, &err, models_dir) == -ECONNREFUSED);
		assert(err.find("no running Cinder server") != std::string::npos);
	}

	/* 10. HTTP 401 on default probe -> fails with -EACCES, never falls back to managed. */
	{
		MockModelsServer auth_srv(R"({"error":"unauthorized"})", "", 401);
		LaunchOptions opts;
		opts.target = LaunchTarget::Claude;
		opts.model  = "coder";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, auth_srv.url(), ep, &err, models_dir) == -EACCES);
		assert(!ep.uses_managed);
		assert(err.find("authentication") != std::string::npos);

		/* Explicit --url against 401 also fails even on --dry-run. */
		opts.url     = auth_srv.url();
		opts.dry_run = true;
		assert(resolve_launch_endpoint(opts, "http://127.0.0.1:1", ep, &err, models_dir) == -EACCES);
	}

	/* 11. Timeout on default probe -> fails with -ETIMEDOUT, never falls back to managed. */
	{
		MockModelsServer slow_srv(R"({"object":"list","data":[]})", "", 200, 2000);
		LaunchOptions opts;
		opts.target = LaunchTarget::Claude;
		opts.model  = "coder";
		LaunchEndpoint ep;
		std::string err;
		assert(resolve_launch_endpoint(opts, slow_srv.url(), ep, &err, models_dir) == -ETIMEDOUT);
		assert(!ep.uses_managed);
		assert(err.find("timed out") != std::string::npos);
	}

	::unlink((cached_entry + "/cinder-model.json").c_str());
	::rmdir(cached_entry.c_str());
	::unlink(local_gguf.c_str());
	::rmdir(models_dir.c_str());
}

void test_path_lookup_and_supervised_execution_cleanup()
{
	char dir_tmpl[] = "/tmp/cinder_launch_test_XXXXXX";
	char *tdir = ::mkdtemp(dir_tmpl);
	assert(tdir != nullptr);
	const std::string bin_dir(tdir);
	const std::string sub_dir = bin_dir + "/fake-agent";
	assert(::mkdir(sub_dir.c_str(), 0755) == 0);
	/* Directory named 'fake-agent' must NOT match as an executable. */
	assert(find_executable_in_path("fake-agent", bin_dir.c_str()).empty());
	assert(::rmdir(sub_dir.c_str()) == 0);

	/* External sentinel file to verify recursive cleanup never follows symlinks. */
	const std::string ext_sentinel = bin_dir + "/outside-sentinel.txt";
	{
		std::ofstream sf(ext_sentinel);
		assert(sf.is_open());
		sf << "must-survive";
	}

	/* Pre-set inherited env vars to verify override + unset behavior. */
	::setenv("OPENAI_BASE_URL", "http://old.invalid/v1", 1);
	::setenv("CINDER_TEST_UNSET_ME", "should-be-gone", 1);

	const std::string out_file = bin_dir + "/captured.txt";
	const std::string script_path = bin_dir + "/fake-agent";
	{
		std::ofstream ofs(script_path);
		assert(ofs.is_open());
		ofs << "#!/bin/sh\n"
		    << "EXT_PATH=\"$2\"\n"
		    << "TDIR=\"$(dirname \"$EXT_PATH\")\"\n"
		    << "mkdir -p \"$TDIR/nested/deeper\"\n"
		    << "echo extra > \"$TDIR/nested/deeper/file.txt\"\n"
		    << "ln -s '" << ext_sentinel << "' \"$TDIR/escape-link\"\n"
		    << "echo \"EXT=$EXT_PATH\" > '" << out_file << "'\n"
		    << "echo \"TDIR=$TDIR\" >> '" << out_file << "'\n"
		    << "echo \"URL=$OPENAI_BASE_URL\" >> '" << out_file << "'\n"
		    << "echo \"UNSET_VAL=${CINDER_TEST_UNSET_ME:-<unset>}\" >> '" << out_file << "'\n"
		    << "echo \"AGENT_DIR=${PI_CODING_AGENT_DIR:-<untouched>}\" >> '" << out_file << "'\n"
		    << "echo \"ARGS=$*\" >> '" << out_file << "'\n"
		    << "test -f \"$EXT_PATH\" && echo \"HAS_EXT=1\" >> '" << out_file << "'\n"
		    << "exit 42\n";
	}
	assert(::chmod(script_path.c_str(), 0755) == 0);

	const std::string found = find_executable_in_path("fake-agent", bin_dir.c_str());
	assert(found == script_path);

	LaunchOptions opts;
	opts.target     = LaunchTarget::Pi;
	opts.extra_args = {"--no-session"};
	LaunchEndpoint ep;
	ep.base_url = "http://127.0.0.1:18080";
	ep.model_id = "test-model";
	LaunchPlan plan = build_launch_plan(opts, ep);
	plan.env_unsets.push_back("CINDER_TEST_UNSET_ME");

	std::string err;
	const int exit_code = execute_launch_plan_supervised(plan, found, &err);
	assert(exit_code == 42);

	::unsetenv("OPENAI_BASE_URL");
	::unsetenv("CINDER_TEST_UNSET_ME");

	std::ifstream ifs(out_file);
	assert(ifs.is_open());
	std::ostringstream oss;
	oss << ifs.rdbuf();
	const std::string captured = oss.str();
	assert(captured.find("URL=http://127.0.0.1:18080/v1\n") != std::string::npos);
	assert(captured.find("UNSET_VAL=<unset>\n") != std::string::npos);
	assert(captured.find("HAS_EXT=1\n") != std::string::npos);
	assert(captured.find("--provider cinder --model test-model --no-session\n") != std::string::npos);

	/* Confirm temp dir (including nested files written by child) was completely removed. */
	const size_t dpos = captured.find("TDIR=");
	assert(dpos != std::string::npos);
	const size_t dnl = captured.find('\n', dpos);
	const std::string temp_dir_used = captured.substr(dpos + 5u, dnl - (dpos + 5u));
	struct stat st{};
	assert(::stat(temp_dir_used.c_str(), &st) != 0);

	/* Confirm external symlink target was NOT deleted. */
	assert(::stat(ext_sentinel.c_str(), &st) == 0);

	/* Exec failure returns 127 with detailed errno message via CLOEXEC pipe. */
	{
		LaunchPlan bad;
		bad.argv = {bin_dir + "/nonexistent-bin"};
		std::string berr;
		assert(execute_launch_plan_supervised(bad, bin_dir + "/nonexistent-bin", &berr) == 127);
		assert(berr.find("failed to exec") != std::string::npos);
	}

	::unlink(ext_sentinel.c_str());
	::unlink(out_file.c_str());
	::unlink(script_path.c_str());
	::rmdir(bin_dir.c_str());
}

void test_signal_forwarding_and_nohup_preservation()
{
	/* 1. Forwarding SIGTERM to supervised child returns 128 + SIGTERM (143). */
	{
		const pid_t runner = ::fork();
		assert(runner >= 0);
		if (runner == 0) {
			LaunchPlan p;
			p.argv = {"sleep", "30"};
			const std::string sleep_bin = find_executable_in_path("sleep");
			std::string err;
			const int rc = execute_launch_plan_supervised(p, sleep_bin, &err);
			::_exit(rc);
		}
		::usleep(150000);
		assert(::kill(runner, SIGTERM) == 0);
		int st = 0;
		assert(::waitpid(runner, &st, 0) == runner);
		assert(WIFEXITED(st));
		assert(WEXITSTATUS(st) == 128 + SIGTERM);
	}

	/* 2. Inherited SIG_IGN for SIGHUP (nohup) is preserved in both parent and child. */
	{
		char dir_tmpl[] = "/tmp/cinder_launch_nohup_XXXXXX";
		char *tdir = ::mkdtemp(dir_tmpl);
		assert(tdir != nullptr);
		const std::string dir(tdir);
		const std::string script = dir + "/nohup-child.sh";
		{
			std::ofstream ofs(script);
			assert(ofs.is_open());
			ofs << "#!/bin/sh\n"
			    << "sleep 0.3\n"
			    << "exit 0\n";
		}
		assert(::chmod(script.c_str(), 0755) == 0);

		const pid_t runner = ::fork();
		assert(runner >= 0);
		if (runner == 0) {
			::signal(SIGHUP, SIG_IGN);
			LaunchPlan p;
			p.argv = {script};
			std::string err;
			const int rc = execute_launch_plan_supervised(p, script, &err);
			::_exit(rc);
		}
		::usleep(100000);
		assert(::kill(runner, SIGHUP) == 0);
		int st = 0;
		assert(::waitpid(runner, &st, 0) == runner);
		assert(WIFEXITED(st));
		assert(WEXITSTATUS(st) == 0);

		::unlink(script.c_str());
		::rmdir(dir.c_str());
	}
}

} /* namespace */

int main()
{
	test_parse_launch_args_and_url_validation();
	test_build_launch_plans_all_targets();
	test_smart_attach_first_endpoint_resolution();
	test_path_lookup_and_supervised_execution_cleanup();
	test_signal_forwarding_and_nohup_preservation();
	std::printf("test_cinder_launch: ALL PASSED\n");
	return 0;
}
