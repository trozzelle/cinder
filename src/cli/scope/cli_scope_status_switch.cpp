/*
 * Cinder CLI: cli/scope/cli_scope_status_switch.cpp
 *
 * Usage help printers, `cinder scope status`, `cinder scope switch`,
 * and top-level `cmd_scope` dispatcher.
 */
#include "cli/cinder_scope.h"
#include "cli/scope/internal/cli_scope_internal.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_service.h"
#include "base/json.h"

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <libproc.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

extern char **environ;

namespace cinder::cli
{

namespace scope_detail
{

namespace
{

bool pid_is_cinder_serve(pid_t pid)
{
	if (pid <= 1)
		return false;
	char pathbuf[PROC_PIDPATHINFO_MAXSIZE];
	std::memset(pathbuf, 0, sizeof(pathbuf));
	int len = ::proc_pidpath(pid, pathbuf, sizeof(pathbuf));
	if (len <= 0)
		return false;
	std::string p(pathbuf, static_cast<size_t>(len));
	size_t slash = p.rfind('/');
	std::string base = (slash == std::string::npos) ? p : p.substr(slash + 1u);
	return base == "cinder-serve";
}

bool stop_recorded_cinder_serve()
{
	std::string raw;
	if (!read_file_str(serving_json_path(), raw))
		return true;
	cinder::JsonValue root;
	if (cinder::json_parse(raw, root) != 0 || !root.is_object())
		return true;
	const cinder::JsonValue *pid_val = root.find("pid");
	if (!pid_val || !pid_val->is_number())
		return true;
	pid_t pid = static_cast<pid_t>(pid_val->as_int(0));
	if (!pid_is_cinder_serve(pid))
		return true;

	std::printf("Stopping previous cinder-serve (pid %ld)...\n", static_cast<long>(pid));
	std::fflush(stdout);
	::kill(pid, SIGTERM);
	bool exited = false;
	for (int i = 0; i < 50; ++i) {
		if (::kill(pid, 0) != 0 && errno == ESRCH) {
			exited = true;
			break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
	}
	if (!exited && pid_is_cinder_serve(pid)) {
		::kill(pid, SIGKILL);
		for (int i = 0; i < 20; ++i) {
			if (::kill(pid, 0) != 0 && errno == ESRCH) {
				exited = true;
				break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
		}
	}
	::unlink(serving_json_path().c_str());
	return exited;
}

} /* namespace */

void print_scope_usage()
{
	std::printf(
		"Usage: cinder scope <subcommand> [options]\n"
		"\n"
		"Subcommands:\n"
		"  status [--url URL] [--json]\n"
		"      Inspect local cached models and live Cinder server status\n"
		"  switch <MODEL> [--url URL] [--mode MODE] [--ctx N] [--timeout SECS]\n"
		"      Switch the served model and wait for /health 200 OK\n"
		"  traces [list [--model M] [--limit N] [--json] | show <id> [--json] | rm <id>]\n"
		"      List, inspect, or delete persisted Scope traces\n"
		"  experts <specialists --layer L [--model M] [--client C] [--url URL] [--json] |\n"
		"           expert <L> <E> [--model M] [--client C] [--url URL] [--json] |\n"
		"           grid <L> [--model M] [--url URL] [--json]>\n"
		"      Query live MoE expert specialists, detail, or 2D spectral grid\n"
		"  import <metalscope_dir> --model <MODEL> [--layers L] [--d-model D] [--json]\n"
		"      Import read-only ~/.metalscope/ J-lenses and concepts into ScopeStore\n"
		"  concept <list|learn|calibrate|delete> [options]\n"
		"      List, learn, calibrate, or delete Scope steering concepts\n"
		"  jlens <status | use <NAME|logit|jlens> | learn [PATH] <--windows N | --until "
		"HH:MM>> [options]\n"
		"      Inspect, switch, or train Scope J-lens projections\n"
		"  jobs [list | cancel [JOB_ID]] [--url URL] [--json]\n"
		"      Inspect or cancel active and recent Scope background jobs\n");
}

void print_concept_usage()
{
	std::printf("Usage: cinder scope concept <action> [options]\n"
	            "\n"
	            "Actions:\n"
	            "  list [--model M] [--url U] [--json]\n"
	            "  learn <NAME> [<DESC>] [--corpus PATH] [--model M] [--url U]\n"
	            "        [--wait] [--standalone] [--mode MODE] [--ctx N] [--json]\n"
	            "  calibrate <NAME> [--model M] [--url U]\n"
	            "            [--wait] [--standalone] [--mode MODE] [--ctx N] [--json]\n"
	            "  delete <NAME> [--model M] [--url U] [--json]\n");
}

void print_jlens_usage()
{
	std::printf(
		"Usage: cinder scope jlens <action> [options]\n"
		"\n"
		"Actions:\n"
		"  status [--model M] [--url U] [--json]\n"
		"  use <NAME|logit|jlens> [--model M] [--url U] [--json]\n"
		"  learn [PATH] <--windows N | --until HH:MM> [--window-tokens N] [--stride N]\n"
		"        [--fresh] [--model M] [--url U] [--wait] [--standalone]\n"
		"        [--mode MODE] [--ctx N] [--json]\n");
}

void print_jobs_usage()
{
	std::printf("Usage: cinder scope jobs [action] [options]\n"
	            "\n"
	            "Actions:\n"
	            "  list [--url U] [--json]            (default)\n"
	            "  cancel [JOB_ID] [--url U] [--json]\n");
}

} /* namespace scope_detail */

using namespace scope_detail;

std::string build_scope_status_json(const std::vector<CachedModel> &cached_models,
                                    const std::string &live_status_json,
                                    const std::string &live_models_json,
                                    const std::string &base_url, bool running)
{
	std::string served_model;
	cinder::JsonValue status_root;
	bool has_status = running && !live_status_json.empty() &&
	                  cinder::json_parse(live_status_json, status_root) == 0 &&
	                  status_root.is_object();
	if (has_status) {
		const cinder::JsonValue *m_arr = status_root.find("models");
		if (m_arr && m_arr->is_array() && !m_arr->as_array().empty()) {
			const cinder::JsonValue *name_v = m_arr->as_array()[0].find("name");
			if (name_v && name_v->is_string())
				served_model = name_v->as_string();
		}
	}

	if (served_model.empty() && running && !live_models_json.empty()) {
		cinder::JsonValue models_root;
		if (cinder::json_parse(live_models_json, models_root) == 0 &&
		    models_root.is_object()) {
			const cinder::JsonValue *d_arr = models_root.find("data");
			if (d_arr && d_arr->is_array() && !d_arr->as_array().empty()) {
				const cinder::JsonValue *id_v = d_arr->as_array()[0].find("id");
				if (id_v && id_v->is_string())
					served_model = id_v->as_string();
			}
		}
	}

	const cinder::JsonValue *chat_map = has_status ? status_root.find("chat") : nullptr;

	auto make_model_obj = [&](const std::string &name, bool loaded) -> cinder::JsonValue {
		bool reasoning = false;
		cinder::JsonValue thinking_format(nullptr);
		bool tested = true;
		bool edit = false;

		if (chat_map && chat_map->is_object()) {
			const cinder::JsonValue *entry = chat_map->find(name);
			if ((!entry || !entry->is_object()) && loaded && !served_model.empty())
				entry = chat_map->find(served_model);
			if (entry && entry->is_object()) {
				if (const cinder::JsonValue *r = entry->find("reasoning");
				    r && r->is_bool())
					reasoning = r->as_bool();
				if (const cinder::JsonValue *tf = entry->find("thinking_format");
				    tf && tf->is_string())
					thinking_format = cinder::JsonValue(tf->as_string());
				if (const cinder::JsonValue *t = entry->find("tested");
				    t && t->is_bool())
					tested = t->as_bool();
				if (const cinder::JsonValue *e = entry->find("edit");
				    e && e->is_bool())
					edit = e->as_bool();
			}
		}

		cinder::JsonValue obj = cinder::JsonValue::make_object();
		obj["name"] = name;
		obj["ctx"] = cinder::JsonValue(nullptr);
		obj["loaded"] = loaded;
		obj["reasoning"] = reasoning;
		obj["thinking_format"] = std::move(thinking_format);
		obj["tested"] = tested;
		obj["edit"] = edit;
		return obj;
	};

	cinder::JsonValue models_arr = cinder::JsonValue::make_array();
	bool served_found = false;
	for (const auto &cm : cached_models) {
		bool is_loaded = running && !served_model.empty() &&
		                 (cm.id == served_model || cm.entry_path == served_model);
		if (is_loaded)
			served_found = true;
		models_arr.push_back(make_model_obj(cm.id, is_loaded));
	}
	if (running && !served_model.empty() && !served_found)
		models_arr.push_back(make_model_obj(served_model, true));

	cinder::JsonValue out = cinder::JsonValue::make_object();
	out["engine"] = "cinder";
	out["url"] = base_url;
	out["running"] = running;
	out["served_model"] = (running && !served_model.empty()) ? cinder::JsonValue(served_model)
	                                                         : cinder::JsonValue(nullptr);
	out["models"] = std::move(models_arr);
	return cinder::json_stringify(out);
}

int cmd_scope_status(const InstallPaths &paths, const ScopeStatusArgs &args)
{
	(void)paths;
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope status: %s\n", err.c_str());
		return 1;
	}

	std::vector<CachedModel> cached = list_cached_models(default_models_dir());
	int http_status = 0;
	std::string live_status_json;
	std::string live_models_json;
	bool running = false;

	if (http_get_loopback(pu.host, pu.port, "/scope/api/status", 1500, http_status,
	                      live_status_json) == 0 &&
	    http_status == 200) {
		running = true;
	} else if (http_get_loopback(pu.host, pu.port, "/v1/models", 1500, http_status,
	                             live_models_json) == 0 &&
	           http_status == 200) {
		running = true;
	}

	std::string json_out = build_scope_status_json(cached, live_status_json, live_models_json,
	                                               pu.base_url, running);

	if (args.json) {
		std::printf("%s\n", json_out.c_str());
		return 0;
	}
	cinder::JsonValue parsed;
	cinder::json_parse(json_out, parsed);
	const cinder::JsonValue *sm = parsed.find("served_model");
	std::string served = (sm && sm->is_string()) ? sm->as_string() : "(none)";
	std::printf("Cinder Scope Status\n");
	std::printf("  URL:          %s\n", pu.base_url.c_str());
	std::printf("  Running:      %s\n", running ? "yes" : "no");
	std::printf("  Served model: %s\n", served.c_str());
	std::printf("  Cached models (%zu):\n", cached.size());
	for (const auto &cm : cached) {
		bool is_loaded = running && (cm.id == served || cm.entry_path == served);
		std::printf("    - %s [%s]%s\n", cm.id.c_str(), cm.weight_format.c_str(),
		            is_loaded ? " (loaded)" : "");
	}
	return 0;
}

int cmd_scope_switch(const InstallPaths &paths, const ScopeSwitchArgs &args)
{
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope switch: %s\n", err.c_str());
		return 1;
	}

	std::string model_path = resolve_model_arg(args.model, default_models_dir());
	if (model_path.empty()) {
		std::fprintf(stderr, "cinder scope switch: model not found: %s\n",
		             args.model.c_str());
		return 1;
	}

	std::string serve_bin = find_libexec_binary(paths, "cinder-serve");
	if (serve_bin.empty() || ::access(serve_bin.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "cinder scope switch: cinder-serve binary not found\n");
		return 1;
	}

	/* Stop any managed com.cinder.serve LaunchAgent holding the port / GPU being switched. */
	for (const std::string &label : list_running_managed_servers()) {
		std::printf("Stopping managed %s LaunchAgent...\n", label.c_str());
		std::fflush(stdout);
		stop_managed_service(label);
	}
	if (!stop_recorded_cinder_serve()) {
		std::fprintf(stderr, "cinder scope switch: failed to stop previous cinder-serve\n");
		return 1;
	}

	{
		int probe_status = 0;
		std::string probe_body;
		if (http_get_loopback(pu.host, pu.port, "/health", 300, probe_status, probe_body) ==
		    0) {
			if (is_unix_host(pu.host)) {
				std::fprintf(stderr,
				             "cinder scope switch: socket %s already in use by an "
				             "unmanaged server\n",
				             pu.host.c_str() + std::strlen(kUnixHostPrefix));
			} else {
				std::fprintf(stderr,
				             "cinder scope switch: port %u on %s already in use by "
				             "an unmanaged server\n",
				             static_cast<unsigned>(pu.port), pu.host.c_str());
			}
			return 1;
		}
	}

	std::vector<std::string> argv_str = {
		serve_bin, "--model", model_path, "--model-alias",         args.model,
		"--host",  pu.host,   "--port",   std::to_string(pu.port),
	};
	if (!args.mode.empty()) {
		argv_str.push_back("--mode");
		argv_str.push_back(args.mode);
	}
	if (args.ctx > 0) {
		argv_str.push_back("--context-len");
		argv_str.push_back(std::to_string(args.ctx));
	}

	if (engine_args_require_hip(argv_str)) {
		std::string sock = default_socket_path();
		int drc = probe_macrdnad(sock);
		if (drc != 0) {
			std::fprintf(stderr, "cinder scope switch: %s\n",
			             format_daemon_unavailable_error(sock, drc).c_str());
			return 1;
		}
	}

	std::string state_dir = scope_state_dir();
	(void)mkdir_p(state_dir);
	std::string log_path = state_dir + "/cinder-serve.log";

	std::printf("Starting cinder-serve for %s on %s...\n", args.model.c_str(),
	            pu.base_url.c_str());
	std::fflush(stdout);

	/* Build argv and envp in the parent so the child performs only async-signal-safe calls. */
	std::vector<char *> cargv;
	cargv.reserve(argv_str.size() + 1u);
	for (auto &s : argv_str)
		cargv.push_back(s.data());
	cargv.push_back(nullptr);

	std::vector<std::string> env_strs;
	bool has_hip_lib = false;
	bool has_hsaco = false;
	bool has_sock = false;
	if (environ != nullptr) {
		for (char **ep = environ; *ep != nullptr; ++ep) {
			const std::string_view kv(*ep);
			if (kv.rfind("CINDER_HIP_LIB=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_hip_lib = true;
			} else if (kv.rfind("CINDER_HSACO=", 0u) == 0u) {
				if (kv.size() == 13u)
					continue;
				has_hsaco = true;
			} else if (kv.rfind("MACRDNA_SOCKET=", 0u) == 0u) {
				if (kv.size() == 15u)
					continue;
				has_sock = true;
			}
			env_strs.emplace_back(kv);
		}
	}
	if (!has_hip_lib) {
		const std::string hip = find_hip_library(paths);
		if (!hip.empty())
			env_strs.push_back("CINDER_HIP_LIB=" + hip);
	}
	if (!has_hsaco) {
		const std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			env_strs.push_back("CINDER_HSACO=" + hsaco);
	}
	if (!has_sock) {
		const std::string sock = default_socket_path();
		if (!sock.empty())
			env_strs.push_back("MACRDNA_SOCKET=" + sock);
	}
	std::vector<char *> cenvp;
	cenvp.reserve(env_strs.size() + 1u);
	for (auto &s : env_strs)
		cenvp.push_back(s.data());
	cenvp.push_back(nullptr);

	const char *serve_bin_cstr = serve_bin.c_str();
	const char *log_path_cstr = log_path.c_str();
	char *const *argv_ptr = cargv.data();
	char *const *envp_ptr = cenvp.data();

	pid_t pid = ::fork();
	if (pid < 0) {
		std::fprintf(stderr, "cinder scope switch: fork failed: %s\n",
		             std::strerror(errno));
		return 1;
	}
	if (pid == 0) {
		::setsid();
		int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		int logfd = ::open(log_path_cstr, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
		if (logfd < 0)
			logfd = ::open("/dev/null", O_WRONLY);
		if (logfd >= 0) {
			::dup2(logfd, STDOUT_FILENO);
			::dup2(logfd, STDERR_FILENO);
			if (logfd > STDERR_FILENO)
				::close(logfd);
		}
		::execve(serve_bin_cstr, argv_ptr, envp_ptr);
		::_exit(127);
	}

	cinder::JsonValue rec = cinder::JsonValue::make_object();
	rec["pid"] = static_cast<int64_t>(pid);
	rec["model"] = args.model;
	rec["url"] = pu.base_url;
	if (int wrc = write_file_atomic(serving_json_path(), cinder::json_stringify(rec) + "\n");
	    wrc != 0) {
		std::fprintf(stderr, "cinder scope switch: warning: failed to write %s: %s\n",
		             serving_json_path().c_str(), std::strerror(-wrc));
	}

	std::printf("Waiting for %s/health (timeout %ds)...\n", pu.base_url.c_str(),
	            args.timeout_secs);
	std::fflush(stdout);

	auto terminate_child = [&]() {
		::kill(pid, SIGTERM);
		int ws = 0;
		bool reaped = false;
		for (int i = 0; i < 30; ++i) {
			if (::waitpid(pid, &ws, WNOHANG) == pid) {
				reaped = true;
				break;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
		}
		if (!reaped) {
			::kill(pid, SIGKILL);
			::waitpid(pid, &ws, 0);
		}
		::unlink(serving_json_path().c_str());
	};

	auto print_log_tail = [&]() {
		std::string log_data;
		if (read_file_str(log_path, log_data) && !log_data.empty()) {
			static constexpr size_t kTailBytes = 2048u;
			size_t start = (log_data.size() > kTailBytes)
			                       ? (log_data.size() - kTailBytes)
			                       : 0u;
			std::fprintf(stderr, "--- cinder-serve.log tail ---\n%s\n",
			             log_data.c_str() + start);
		}
	};

	auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(args.timeout_secs);
	while (std::chrono::steady_clock::now() < deadline) {
		int wstatus = 0;
		pid_t wp = ::waitpid(pid, &wstatus, WNOHANG);
		if (wp == pid) {
			std::fprintf(stderr,
			             "cinder scope switch: cinder-serve exited prematurely\n");
			print_log_tail();
			::unlink(serving_json_path().c_str());
			return 1;
		}

		int status = 0;
		std::string body;
		if (http_get_loopback(pu.host, pu.port, "/health", 1000, status, body) == 0) {
			if (status == 500) {
				std::string err_msg;
				cinder::JsonValue j;
				if (cinder::json_parse(body, j) == 0 && j.is_object()) {
					if (const cinder::JsonValue *ev = j.find("error");
					    ev && ev->is_string())
						err_msg = ev->as_string();
				}
				std::fprintf(stderr,
				             "cinder scope switch: cinder-serve /health returned "
				             "500%s%s\n",
				             err_msg.empty() ? "" : ": ", err_msg.c_str());
				print_log_tail();
				terminate_child();
				return 1;
			}
			if (status == 200) {
				if (::waitpid(pid, &wstatus, WNOHANG) == 0) {
					std::printf("Ready: %s serving %s (pid %ld)\n",
					            pu.base_url.c_str(), args.model.c_str(),
					            static_cast<long>(pid));
					return 0;
				}
				std::fprintf(
					stderr,
					"cinder scope switch: cinder-serve exited prematurely\n");
				print_log_tail();
				::unlink(serving_json_path().c_str());
				return 1;
			}
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(500));
	}

	std::fprintf(stderr, "cinder scope switch: timed out waiting for /health 200 OK\n");
	print_log_tail();
	terminate_child();
	return 1;
}

int cmd_scope(const InstallPaths &paths, const std::vector<std::string> &args)
{
	ScopeCliArgs parsed;
	std::string err;
	if (parse_scope_cli_args(args, parsed, err) != 0) {
		std::fprintf(stderr, "cinder scope: %s\n", err.c_str());
		return 1;
	}
	switch (parsed.subcommand) {
	case ScopeSubcommand::Help:
	case ScopeSubcommand::None:
		print_scope_usage();
		return 0;
	case ScopeSubcommand::Status:
		return cmd_scope_status(paths, parsed.status);
	case ScopeSubcommand::Switch:
		return cmd_scope_switch(paths, parsed.sw);
	case ScopeSubcommand::Traces:
		return cmd_scope_traces(parsed.traces);
	case ScopeSubcommand::Experts:
		return cmd_scope_experts(parsed.experts);
	case ScopeSubcommand::Import:
		return cmd_scope_import(parsed.import_args);
	case ScopeSubcommand::Concept:
		return cmd_scope_concept(paths, parsed.concept_args);
	case ScopeSubcommand::Jlens:
		return cmd_scope_jlens(paths, parsed.jlens);
	case ScopeSubcommand::Jobs:
		return cmd_scope_jobs(parsed.jobs);
	}
	return 1;
}

} /* namespace cinder::cli */
