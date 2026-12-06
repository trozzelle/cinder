/*
 * Cinder CLI: src/cli/cinder_scope.cpp
 *
 * `cinder scope` subcommands (`status`, `switch`) for inspecting and
 * managing the local Cinder server for omp-metalscope.
 */

#include "cli/cinder_scope.h"
#include "cli/cinder_service.h"
#include "cli/cinder_daemon_check.h"
#include "json.h"
#include "scope_store.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <libproc.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace cinder::cli {
namespace {

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_loopback_host(const std::string &host)
{
	return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

bool parse_port_str(const std::string &s, uint16_t &out_port)
{
	if (s.empty())
		return false;
	unsigned long v = 0;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
		v = v * 10u + static_cast<unsigned long>(c - '0');
		if (v > 65535u)
			return false;
	}
	if (v == 0u)
		return false;
	out_port = static_cast<uint16_t>(v);
	return true;
}

bool parse_u32(const std::string &s, uint32_t &out_val)
{
	if (s.empty())
		return false;
	uint64_t v = 0u;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
		v = v * 10u + static_cast<uint64_t>(c - '0');
		if (v > 0xffffffffu)
			return false;
	}
	out_val = static_cast<uint32_t>(v);
	return true;
}

std::string url_encode(const std::string &s)
{
	static const char hex[] = "0123456789ABCDEF";
	std::string out;
	out.reserve(s.size());
	for (unsigned char c : s) {
		if ((c >= 'A' && c <= 'Z') ||
		    (c >= 'a' && c <= 'z') ||
		    (c >= '0' && c <= '9') ||
		    c == '-' || c == '_' || c == '.' || c == '~') {
			out.push_back(static_cast<char>(c));
		} else {
			out.push_back('%');
			out.push_back(hex[(c >> 4u) & 0xfu]);
			out.push_back(hex[c & 0xfu]);
		}
	}
	return out;
}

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
		"      Import read-only ~/.metalscope/ J-lenses and concepts into ScopeStore\n");
}

std::string scope_state_dir()
{
	if (const char *env = std::getenv("CINDER_SCOPE_DIR"); env && env[0] != '\0')
		return std::string(env);
	const char *home = std::getenv("HOME");
	std::string base = (home && home[0] != '\0') ? std::string(home) : "/tmp";
	return base + "/.cache/cinder/scope";
}

std::string serving_json_path()
{
	return scope_state_dir() + "/serving.json";
}

int mkdir_p(const std::string &dir)
{
	if (dir.empty())
		return -EINVAL;
	std::string cur;
	if (dir[0] == '/')
		cur = "/";
	size_t i = (dir[0] == '/') ? 1u : 0u;
	while (i <= dir.size()) {
		size_t slash = dir.find('/', i);
		std::string part = (slash == std::string::npos)
					   ? dir.substr(i)
					   : dir.substr(i, slash - i);
		if (!part.empty()) {
			if (!cur.empty() && cur.back() != '/')
				cur.push_back('/');
			cur += part;
			if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST)
				return -errno;
		}
		if (slash == std::string::npos)
			break;
		i = slash + 1u;
	}
	return 0;
}

int write_file_atomic(const std::string &path, const std::string &content)
{
	size_t slash = path.rfind('/');
	if (slash != std::string::npos) {
		int rc = mkdir_p(path.substr(0, slash));
		if (rc != 0)
			return rc;
	}
	std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(::getpid()));
	int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd < 0)
		return -errno;
	size_t off = 0u;
	while (off < content.size()) {
		ssize_t n = ::write(fd, content.data() + off, content.size() - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			int e = errno;
			::close(fd);
			::unlink(tmp.c_str());
			return -e;
		}
		off += static_cast<size_t>(n);
	}
	if (::close(fd) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		return -e;
	}
	if (::rename(tmp.c_str(), path.c_str()) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		return -e;
	}
	return 0;
}

bool read_file_str(const std::string &path, std::string &out)
{
	int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	out.clear();
	char buf[4096];
	for (;;) {
		ssize_t n = ::read(fd, buf, sizeof(buf));
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			return false;
		}
		if (n == 0)
			break;
		out.append(buf, static_cast<size_t>(n));
	}
	::close(fd);
	return true;
}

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

int decode_chunked_body(const std::string &raw, std::string &out)
{
	out.clear();
	size_t pos = 0u;
	while (pos < raw.size()) {
		size_t crlf = raw.find("\r\n", pos);
		if (crlf == std::string::npos)
			return -EPROTO;
		std::string hex = raw.substr(pos, crlf - pos);
		size_t semi = hex.find(';');
		if (semi != std::string::npos)
			hex.resize(semi);
		if (hex.empty())
			return -EPROTO;
		for (char c : hex) {
			const bool is_hex = (c >= '0' && c <= '9') ||
					    (c >= 'a' && c <= 'f') ||
					    (c >= 'A' && c <= 'F');
			if (!is_hex)
				return -EPROTO;
		}
		errno = 0;
		char *endp = nullptr;
		unsigned long chunk_len = std::strtoul(hex.c_str(), &endp, 16);
		if (errno == ERANGE || endp == hex.c_str() || *endp != '\0')
			return -EPROTO;
		pos = crlf + 2u;
		if (chunk_len == 0u)
			return 0;
		if (chunk_len > raw.size() - pos ||
		    raw.size() - pos - chunk_len < 2u ||
		    raw[pos + chunk_len] != '\r' ||
		    raw[pos + chunk_len + 1u] != '\n')
			return -EPROTO;
		out.append(raw, pos, chunk_len);
		pos += chunk_len + 2u;
	}
	return -EPROTO;
}

} /* namespace */

int parse_scope_cli_args(const std::vector<std::string> &args,
			 ScopeCliArgs &out,
			 std::string &err)
{
	out = ScopeCliArgs{};
	err.clear();

	if (args.empty()) {
		out.subcommand = ScopeSubcommand::Help;
		return 0;
	}

	const std::string &sub = args[0];
	if (sub == "-h" || sub == "--help" || sub == "help") {
		out.subcommand = ScopeSubcommand::Help;
		return 0;
	}

	if (sub == "status") {
		out.subcommand = ScopeSubcommand::Status;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.status.help = true;
				return 0;
			}
			if (a == "--json") {
				out.status.json = true;
			} else if (a == "--url") {
				if (i + 1u >= args.size()) {
					err = "--url requires a value";
					return -EINVAL;
				}
				out.status.url = args[++i];
			} else if (a.rfind("--url=", 0u) == 0u) {
				out.status.url = a.substr(6u);
			} else {
				err = "unknown option for `cinder scope status`: " + a;
				return -EINVAL;
			}
		}
		return 0;
	}

	if (sub == "switch") {
		out.subcommand = ScopeSubcommand::Switch;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.sw.help = true;
				return 0;
			}
			if (a == "--url") {
				if (i + 1u >= args.size()) {
					err = "--url requires a value";
					return -EINVAL;
				}
				out.sw.url = args[++i];
			} else if (a.rfind("--url=", 0u) == 0u) {
				out.sw.url = a.substr(6u);
			} else if (a == "--mode") {
				if (i + 1u >= args.size()) {
					err = "--mode requires a value";
					return -EINVAL;
				}
				out.sw.mode = args[++i];
			} else if (a.rfind("--mode=", 0u) == 0u) {
				out.sw.mode = a.substr(7u);
			} else if (a == "--ctx") {
				if (i + 1u >= args.size()) {
					err = "--ctx requires a value";
					return -EINVAL;
				}
				out.sw.ctx = std::atoi(args[++i].c_str());
				if (out.sw.ctx <= 0) {
					err = "--ctx must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--ctx=", 0u) == 0u) {
				out.sw.ctx = std::atoi(a.substr(6u).c_str());
				if (out.sw.ctx <= 0) {
					err = "--ctx must be a positive integer";
					return -EINVAL;
				}
			} else if (a == "--timeout") {
				if (i + 1u >= args.size()) {
					err = "--timeout requires a value";
					return -EINVAL;
				}
				out.sw.timeout_secs = std::atoi(args[++i].c_str());
				if (out.sw.timeout_secs <= 0) {
					err = "--timeout must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--timeout=", 0u) == 0u) {
				out.sw.timeout_secs = std::atoi(a.substr(10u).c_str());
				if (out.sw.timeout_secs <= 0) {
					err = "--timeout must be a positive integer";
					return -EINVAL;
				}
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope switch`: " + a;
				return -EINVAL;
			} else if (out.sw.model.empty()) {
				out.sw.model = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.sw.help && out.sw.model.empty()) {
			err = "`cinder scope switch` requires <MODEL>";
			return -EINVAL;
		}
		return 0;
	}

	if (sub == "traces") {
		out.subcommand = ScopeSubcommand::Traces;
		out.traces.action = ScopeTracesAction::List;
		if (args.size() == 1u)
			return 0;
		size_t idx = 1u;
		if (args[1] == "-h" || args[1] == "--help") {
			out.traces.help = true;
			return 0;
		}
		if (args[1] == "list") {
			out.traces.action = ScopeTracesAction::List;
			idx = 2u;
		} else if (args[1] == "show") {
			out.traces.action = ScopeTracesAction::Show;
			idx = 2u;
		} else if (args[1] == "rm") {
			out.traces.action = ScopeTracesAction::Rm;
			idx = 2u;
		} else if (!args[1].empty() && args[1][0] != '-') {
			err = "unknown action for `cinder scope traces`: " + args[1];
			return -EINVAL;
		}
		for (size_t i = idx; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.traces.help = true;
				return 0;
			}
			if (a == "--json" && out.traces.action != ScopeTracesAction::Rm) {
				out.traces.json = true;
			} else if (a == "--model" && out.traces.action == ScopeTracesAction::List) {
				if (i + 1u >= args.size()) {
					err = "--model requires a value";
					return -EINVAL;
				}
				out.traces.model = args[++i];
			} else if (a.rfind("--model=", 0u) == 0u && out.traces.action == ScopeTracesAction::List) {
				out.traces.model = a.substr(8u);
			} else if (a == "--limit" && out.traces.action == ScopeTracesAction::List) {
				if (i + 1u >= args.size()) {
					err = "--limit requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.traces.limit) || out.traces.limit == 0u) {
					err = "--limit must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--limit=", 0u) == 0u && out.traces.action == ScopeTracesAction::List) {
				if (!parse_u32(a.substr(8u), out.traces.limit) || out.traces.limit == 0u) {
					err = "--limit must be a positive integer";
					return -EINVAL;
				}
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope traces`: " + a;
				return -EINVAL;
			} else if (out.traces.action != ScopeTracesAction::List && out.traces.trace_id.empty()) {
				out.traces.trace_id = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.traces.help &&
		    out.traces.action != ScopeTracesAction::List &&
		    out.traces.trace_id.empty()) {
			err = "`cinder scope traces` requires <id>";
			return -EINVAL;
		}
		return 0;
	}

	if (sub == "experts") {
		out.subcommand = ScopeSubcommand::Experts;
		if (args.size() == 1u || args[1] == "-h" || args[1] == "--help") {
			out.experts.help = true;
			return 0;
		}
		if (args[1] == "specialists") {
			out.experts.action = ScopeExpertsAction::Specialists;
		} else if (args[1] == "expert") {
			out.experts.action = ScopeExpertsAction::Expert;
		} else if (args[1] == "grid") {
			out.experts.action = ScopeExpertsAction::Grid;
		} else {
			err = "unknown action for `cinder scope experts`: " + args[1];
			return -EINVAL;
		}
		for (size_t i = 2u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.experts.help = true;
				return 0;
			}
			if (a == "--json") {
				out.experts.json = true;
			} else if (a == "--layer") {
				if (i + 1u >= args.size()) {
					err = "--layer requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.experts.layer)) {
					err = "--layer must be a non-negative integer";
					return -EINVAL;
				}
				out.experts.has_layer = true;
			} else if (a.rfind("--layer=", 0u) == 0u) {
				if (!parse_u32(a.substr(8u), out.experts.layer)) {
					err = "--layer must be a non-negative integer";
					return -EINVAL;
				}
				out.experts.has_layer = true;
			} else if (a == "--model") {
				if (i + 1u >= args.size()) {
					err = "--model requires a value";
					return -EINVAL;
				}
				out.experts.model = args[++i];
			} else if (a.rfind("--model=", 0u) == 0u) {
				out.experts.model = a.substr(8u);
			} else if (a == "--client" && out.experts.action != ScopeExpertsAction::Grid) {
				if (i + 1u >= args.size()) {
					err = "--client requires a value";
					return -EINVAL;
				}
				out.experts.client = args[++i];
			} else if (a.rfind("--client=", 0u) == 0u && out.experts.action != ScopeExpertsAction::Grid) {
				out.experts.client = a.substr(9u);
			} else if (a == "--url") {
				if (i + 1u >= args.size()) {
					err = "--url requires a value";
					return -EINVAL;
				}
				out.experts.url = args[++i];
			} else if (a.rfind("--url=", 0u) == 0u) {
				out.experts.url = a.substr(6u);
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope experts`: " + a;
				return -EINVAL;
			} else if (!out.experts.has_layer) {
				if (!parse_u32(a, out.experts.layer)) {
					err = "layer must be a non-negative integer: " + a;
					return -EINVAL;
				}
				out.experts.has_layer = true;
			} else if (out.experts.action == ScopeExpertsAction::Expert && !out.experts.has_expert) {
				if (!parse_u32(a, out.experts.expert_id)) {
					err = "expert id must be a non-negative integer: " + a;
					return -EINVAL;
				}
				out.experts.has_expert = true;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.experts.help) {
			if (!out.experts.has_layer) {
				err = "`cinder scope experts` requires a layer (--layer L or positional <L>)";
				return -EINVAL;
			}
			if (out.experts.action == ScopeExpertsAction::Expert && !out.experts.has_expert) {
				err = "`cinder scope experts expert` requires <L> <E>";
				return -EINVAL;
			}
		}
		return 0;
	}

	if (sub == "import") {
		out.subcommand = ScopeSubcommand::Import;
		if (args.size() == 1u) {
			out.import_args.help = true;
			return 0;
		}
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.import_args.help = true;
				return 0;
			}
			if (a == "--json") {
				out.import_args.json = true;
			} else if (a == "--model") {
				if (i + 1u >= args.size()) {
					err = "--model requires a value";
					return -EINVAL;
				}
				out.import_args.model = args[++i];
			} else if (a.rfind("--model=", 0u) == 0u) {
				out.import_args.model = a.substr(8u);
			} else if (a == "--layers") {
				if (i + 1u >= args.size()) {
					err = "--layers requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.import_args.n_layers) || out.import_args.n_layers == 0u) {
					err = "--layers must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--layers=", 0u) == 0u) {
				if (!parse_u32(a.substr(9u), out.import_args.n_layers) || out.import_args.n_layers == 0u) {
					err = "--layers must be a positive integer";
					return -EINVAL;
				}
			} else if (a == "--d-model") {
				if (i + 1u >= args.size()) {
					err = "--d-model requires a value";
					return -EINVAL;
				}
				if (!parse_u32(args[++i], out.import_args.d_model) || out.import_args.d_model == 0u) {
					err = "--d-model must be a positive integer";
					return -EINVAL;
				}
			} else if (a.rfind("--d-model=", 0u) == 0u) {
				if (!parse_u32(a.substr(10u), out.import_args.d_model) || out.import_args.d_model == 0u) {
					err = "--d-model must be a positive integer";
					return -EINVAL;
				}
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope import`: " + a;
				return -EINVAL;
			} else if (out.import_args.metalscope_dir.empty()) {
				out.import_args.metalscope_dir = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.import_args.help) {
			if (out.import_args.metalscope_dir.empty()) {
				err = "`cinder scope import` requires <metalscope_dir>";
				return -EINVAL;
			}
			if (out.import_args.model.empty()) {
				err = "`cinder scope import` requires --model <MODEL>";
				return -EINVAL;
			}
		}
		return 0;
	}

	err = "unknown `cinder scope` subcommand: " + sub;
	return -EINVAL;
}

int parse_base_url(const std::string &raw_url,
		   ParsedLoopbackUrl &out,
		   std::string &err)
{
	out = ParsedLoopbackUrl{};
	err.clear();

	std::string url = raw_url;
	if (url.empty()) {
		const char *env = std::getenv("CINDER_URL");
		if (env && env[0] != '\0')
			url = env;
		else
			url = "http://127.0.0.1:18080";
	}

	while (!url.empty() && url.back() == '/')
		url.pop_back();

	const std::string scheme = "http://";
	if (url.rfind(scheme, 0u) != 0u) {
		err = "only http:// loopback URLs are supported: " + url;
		return -EINVAL;
	}

	std::string rest = url.substr(scheme.size());
	size_t slash = rest.find('/');
	if (slash != std::string::npos)
		rest = rest.substr(0, slash);

	std::string host;
	uint16_t port = 18080u;
	if (!rest.empty() && rest[0] == '[') {
		size_t close = rest.find(']');
		if (close == std::string::npos) {
			err = "malformed IPv6 host in URL: " + url;
			return -EINVAL;
		}
		host = rest.substr(1u, close - 1u);
		if (close + 1u < rest.size()) {
			if (rest[close + 1u] != ':') {
				err = "malformed port in URL: " + url;
				return -EINVAL;
			}
			if (!parse_port_str(rest.substr(close + 2u), port)) {
				err = "invalid port in URL: " + url;
				return -EINVAL;
			}
		}
	} else {
		size_t colon = rest.rfind(':');
		if (colon != std::string::npos) {
			host = rest.substr(0, colon);
			if (!parse_port_str(rest.substr(colon + 1u), port)) {
				err = "invalid port in URL: " + url;
				return -EINVAL;
			}
		} else {
			host = rest;
		}
	}

	if (!is_loopback_host(host)) {
		err = "scope URL must be loopback (127.0.0.1, localhost, or ::1): " + host;
		return -EINVAL;
	}

	out.host = host;
	out.port = port;
	if (host == "::1")
		out.base_url = "http://[::1]:" + std::to_string(port);
	else
		out.base_url = "http://" + host + ":" + std::to_string(port);
	return 0;
}

int http_get_loopback(const std::string &host,
		      uint16_t port,
		      const std::string &path,
		      int timeout_ms,
		      int &out_status,
		      std::string &out_body,
		      std::string *err)
{
	out_status = 0;
	out_body.clear();

	if (!is_loopback_host(host)) {
		set_err(err, "refusing non-loopback host: " + host);
		return -EINVAL;
	}

	struct addrinfo hints {};
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	std::string port_str = std::to_string(port);
	struct addrinfo *res = nullptr;
	int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
	if (gai != 0 || !res) {
		set_err(err, std::string("getaddrinfo failed: ") + ::gai_strerror(gai));
		return -EHOSTUNREACH;
	}

	int fd = -1;
	int last_err = ECONNREFUSED;
	for (struct addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
		int s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
		if (s < 0) {
			last_err = errno;
			continue;
		}
#ifdef SO_NOSIGPIPE
		{
			int one = 1;
			::setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
		}
#endif
		int flags = ::fcntl(s, F_GETFL, 0);
		if (flags >= 0)
			::fcntl(s, F_SETFL, flags | O_NONBLOCK);

		int rc = ::connect(s, ai->ai_addr, ai->ai_addrlen);
		if (rc == 0) {
			fd = s;
			break;
		}
		if (errno == EINPROGRESS) {
			struct pollfd pfd {};
			pfd.fd = s;
			pfd.events = POLLOUT;
			int pr = ::poll(&pfd, 1, timeout_ms);
			if (pr > 0) {
				int so_err = 0;
				socklen_t slen = sizeof(so_err);
				if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
					fd = s;
					break;
				}
				last_err = (so_err != 0) ? so_err : ECONNREFUSED;
			} else if (pr == 0) {
				last_err = ETIMEDOUT;
			} else {
				last_err = errno;
			}
		} else {
			last_err = errno;
		}
		::close(s);
	}
	::freeaddrinfo(res);

	if (fd < 0) {
		set_err(err, std::string("connect failed: ") + std::strerror(last_err));
		return -last_err;
	}

	std::string host_hdr = (host.find(':') != std::string::npos) ? ("[" + host + "]") : host;
	std::string req = "GET " + path + " HTTP/1.1\r\nHost: " + host_hdr + ":" + port_str +
			  "\r\nConnection: close\r\n\r\n";
	size_t sent = 0u;
	while (sent < req.size()) {
		struct pollfd pfd {};
		pfd.fd = fd;
		pfd.events = POLLOUT;
		int pr = ::poll(&pfd, 1, timeout_ms);
		if (pr <= 0) {
			int e = (pr == 0) ? ETIMEDOUT : errno;
			::close(fd);
			set_err(err, "send timeout/error");
			return -e;
		}
		ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN)
				continue;
			int e = errno;
			::close(fd);
			set_err(err, std::string("send failed: ") + std::strerror(e));
			return -e;
		}
		sent += static_cast<size_t>(n);
	}

	std::string raw;
	char buf[4096];
	for (;;) {
		struct pollfd pfd {};
		pfd.fd = fd;
		pfd.events = POLLIN;
		int pr = ::poll(&pfd, 1, timeout_ms);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			int e = errno;
			::close(fd);
			set_err(err, std::string("poll failed: ") + std::strerror(e));
			return -e;
		}
		if (pr == 0) {
			::close(fd);
			set_err(err, "recv timeout");
			return -ETIMEDOUT;
		}
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR || errno == EAGAIN)
				continue;
			int e = errno;
			::close(fd);
			set_err(err, std::string("recv failed: ") + std::strerror(e));
			return -e;
		}
		if (n == 0)
			break;
		static constexpr size_t kMaxHttpResponseBytes = 16u * 1024u * 1024u;
		if (raw.size() + static_cast<size_t>(n) > kMaxHttpResponseBytes) {
			::close(fd);
			set_err(err, "HTTP response exceeded 16 MiB limit");
			return -EMSGSIZE;
		}
		raw.append(buf, static_cast<size_t>(n));
	}
	::close(fd);

	size_t hdr_end = raw.find("\r\n\r\n");
	if (hdr_end == std::string::npos) {
		set_err(err, "malformed HTTP response (missing header terminator)");
		return -EPROTO;
	}
	std::string hdrs = raw.substr(0, hdr_end);
	std::string body = raw.substr(hdr_end + 4u);

	size_t line_end = hdrs.find("\r\n");
	std::string status_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
	size_t sp1 = status_line.find(' ');
	if (sp1 == std::string::npos) {
		set_err(err, "malformed HTTP status line");
		return -EPROTO;
	}
	out_status = std::atoi(status_line.c_str() + sp1 + 1);

	std::string hdrs_lower = hdrs;
	for (char &c : hdrs_lower)
		c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	if (hdrs_lower.find("transfer-encoding: chunked") != std::string::npos) {
		if (decode_chunked_body(body, out_body) != 0) {
			set_err(err, "malformed chunked HTTP body");
			return -EPROTO;
		}
	} else {
		out_body = std::move(body);
	}
	return 0;
}

std::string build_scope_status_json(const std::vector<CachedModel> &cached_models,
				    const std::string &live_status_json,
				    const std::string &live_models_json,
				    const std::string &base_url,
				    bool running)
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
		if (cinder::json_parse(live_models_json, models_root) == 0 && models_root.is_object()) {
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
				if (const cinder::JsonValue *r = entry->find("reasoning"); r && r->is_bool())
					reasoning = r->as_bool();
				if (const cinder::JsonValue *tf = entry->find("thinking_format"); tf && tf->is_string())
					thinking_format = cinder::JsonValue(tf->as_string());
				if (const cinder::JsonValue *t = entry->find("tested"); t && t->is_bool())
					tested = t->as_bool();
				if (const cinder::JsonValue *e = entry->find("edit"); e && e->is_bool())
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
	out["served_model"] = (running && !served_model.empty())
				      ? cinder::JsonValue(served_model)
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

	if (http_get_loopback(pu.host, pu.port, "/scope/api/status", 1500, http_status, live_status_json) == 0 &&
	    http_status == 200) {
		running = true;
	} else if (http_get_loopback(pu.host, pu.port, "/v1/models", 1500, http_status, live_models_json) == 0 &&
		   http_status == 200) {
		running = true;
	}

	std::string json_out = build_scope_status_json(
		cached, live_status_json, live_models_json, pu.base_url, running);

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
		std::printf("    - %s [%s]%s\n",
			    cm.id.c_str(),
			    cm.weight_format.c_str(),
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
		std::fprintf(stderr, "cinder scope switch: model not found: %s\n", args.model.c_str());
		return 1;
	}

	std::string serve_bin = find_libexec_binary(paths, "cinder-serve");
	if (serve_bin.empty() || ::access(serve_bin.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "cinder scope switch: cinder-serve binary not found\n");
		return 1;
	}

	if (is_managed_service_loaded("com.cinder.serve")) {
		std::printf("Stopping managed com.cinder.serve LaunchAgent...\n");
		std::fflush(stdout);
		stop_managed_service("com.cinder.serve");
	}
	if (!stop_recorded_cinder_serve()) {
		std::fprintf(stderr, "cinder scope switch: failed to stop previous cinder-serve\n");
		return 1;
	}

	{
		int probe_status = 0;
		std::string probe_body;
		if (http_get_loopback(pu.host, pu.port, "/health", 300, probe_status, probe_body) == 0) {
			std::fprintf(stderr,
				     "cinder scope switch: port %u on %s already in use by an unmanaged server\n",
				     static_cast<unsigned>(pu.port), pu.host.c_str());
			return 1;
		}
	}

	std::vector<std::string> argv_str = {
		serve_bin,
		"--model", model_path,
		"--model-alias", args.model,
		"--host", pu.host,
		"--port", std::to_string(pu.port),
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
		int drc = probe_cinderd(sock);
		if (drc != 0) {
			std::fprintf(stderr, "cinder scope switch: %s\n",
				     format_daemon_unavailable_error(sock, drc).c_str());
			return 1;
		}
	}

	std::string state_dir = scope_state_dir();
	(void)mkdir_p(state_dir);
	std::string log_path = state_dir + "/cinder-serve.log";

	std::printf("Starting cinder-serve for %s on %s...\n",
		    args.model.c_str(), pu.base_url.c_str());
	std::fflush(stdout);

	pid_t pid = ::fork();
	if (pid < 0) {
		std::fprintf(stderr, "cinder scope switch: fork failed: %s\n", std::strerror(errno));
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
		int logfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
		if (logfd < 0)
			logfd = ::open("/dev/null", O_WRONLY);
		if (logfd >= 0) {
			::dup2(logfd, STDOUT_FILENO);
			::dup2(logfd, STDERR_FILENO);
			if (logfd > STDERR_FILENO)
				::close(logfd);
		}
		if (const char *e = std::getenv("CINDER_HIP_LIB"); !e || e[0] == '\0') {
			std::string hip = find_hip_library(paths);
			if (!hip.empty())
				::setenv("CINDER_HIP_LIB", hip.c_str(), 1);
		}
		if (const char *e = std::getenv("CINDER_HSACO"); !e || e[0] == '\0') {
			std::string hsaco = find_hsaco_file(paths);
			if (!hsaco.empty())
				::setenv("CINDER_HSACO", hsaco.c_str(), 1);
		}
		if (const char *e = std::getenv("CINDER_SOCKET"); !e || e[0] == '\0') {
			std::string sock = default_socket_path();
			if (!sock.empty())
				::setenv("CINDER_SOCKET", sock.c_str(), 1);
		}
		std::vector<char *> cargv;
		cargv.reserve(argv_str.size() + 1u);
		for (auto &s : argv_str)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execv(serve_bin.c_str(), cargv.data());
		::_exit(127);
	}

	cinder::JsonValue rec = cinder::JsonValue::make_object();
	rec["pid"] = static_cast<int64_t>(pid);
	rec["model"] = args.model;
	rec["url"] = pu.base_url;
	if (int wrc = write_file_atomic(serving_json_path(), cinder::json_stringify(rec) + "\n"); wrc != 0) {
		std::fprintf(stderr, "cinder scope switch: warning: failed to write %s: %s\n",
			     serving_json_path().c_str(), std::strerror(-wrc));
	}

	std::printf("Waiting for %s/health (timeout %ds)...\n",
		    pu.base_url.c_str(), args.timeout_secs);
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
			size_t start = (log_data.size() > kTailBytes) ? (log_data.size() - kTailBytes) : 0u;
			std::fprintf(stderr, "--- cinder-serve.log tail ---\n%s\n", log_data.c_str() + start);
		}
	};

	auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(args.timeout_secs);
	while (std::chrono::steady_clock::now() < deadline) {
		int wstatus = 0;
		pid_t wp = ::waitpid(pid, &wstatus, WNOHANG);
		if (wp == pid) {
			std::fprintf(stderr, "cinder scope switch: cinder-serve exited prematurely\n");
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
					if (const cinder::JsonValue *ev = j.find("error"); ev && ev->is_string())
						err_msg = ev->as_string();
				}
				std::fprintf(stderr, "cinder scope switch: cinder-serve /health returned 500%s%s\n",
					     err_msg.empty() ? "" : ": ", err_msg.c_str());
				print_log_tail();
				terminate_child();
				return 1;
			}
			if (status == 200) {
				if (::waitpid(pid, &wstatus, WNOHANG) == 0) {
					std::printf("Ready: %s serving %s (pid %ld)\n",
						    pu.base_url.c_str(), args.model.c_str(), static_cast<long>(pid));
					return 0;
				}
				std::fprintf(stderr, "cinder scope switch: cinder-serve exited prematurely\n");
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

int cmd_scope_traces(const ScopeTracesArgs &args)
{
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	cinder::scope::ScopeStore store;
	std::string err;
	if (store.open(cinder::scope::default_scope_dir(), &err) != 0) {
		std::fprintf(stderr, "cinder scope traces: failed to open scope store: %s\n", err.c_str());
		return 1;
	}

	if (args.action == ScopeTracesAction::List) {
		auto rows = store.list_traces(args.model, args.limit);
		if (args.json) {
			cinder::JsonValue::Array arr;
			for (const auto &r : rows) {
				cinder::JsonValue::Object o;
				o["trace_id"] = cinder::JsonValue(r.trace_id);
				o["rid"] = cinder::JsonValue(r.rid);
				o["client_id"] = cinder::JsonValue(r.client_id);
				o["model_id"] = cinder::JsonValue(r.model_id);
				o["checkpoint_id"] = cinder::JsonValue(r.checkpoint_id);
				o["created_at"] = cinder::JsonValue(static_cast<int64_t>(r.created_at));
				o["prompt_count"] = cinder::JsonValue(static_cast<int64_t>(r.prompt_count));
				o["reply_count"] = cinder::JsonValue(static_cast<int64_t>(r.reply_count));
				o["n_moe_layers"] = cinder::JsonValue(static_cast<int64_t>(r.n_moe_layers));
				o["expert_k"] = cinder::JsonValue(static_cast<int64_t>(r.expert_k));
				o["lens_step"] = cinder::JsonValue(static_cast<int64_t>(r.lens_step));
				o["decode_tps"] = cinder::JsonValue(r.decode_tps);
				arr.push_back(cinder::JsonValue(std::move(o)));
			}
			std::printf("%s\n", cinder::json_stringify(cinder::JsonValue(std::move(arr))).c_str());
			return 0;
		}
		if (rows.empty()) {
			std::printf("No traces found.\n");
			return 0;
		}
		std::printf("%-20s  %-28s  %6s  %6s  %9s  %8s\n",
			    "ID", "MODEL", "TOKENS", "MOE", "LENS_STEP", "TPS");
		for (const auto &r : rows) {
			std::string moe = (r.n_moe_layers > 0u)
				? (std::to_string(r.n_moe_layers) + "x" + std::to_string(r.expert_k))
				: "-";
			std::printf("%-20s  %-28s  %6u  %6s  %9d  %8.1f\n",
				    r.trace_id.c_str(),
				    r.model_id.c_str(),
				    r.reply_count,
				    moe.c_str(),
				    r.lens_step,
				    r.decode_tps);
		}
		return 0;
	}

	if (args.action == ScopeTracesAction::Show) {
		cinder::scope::ScopeTraceRecord r;
		int rc = store.get_trace(args.trace_id, r);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope traces show: trace '%s' not found\n",
				     args.trace_id.c_str());
			return 1;
		}
		if (args.json) {
			cinder::JsonValue::Object o;
			o["trace_id"] = cinder::JsonValue(r.trace_id);
			o["rid"] = cinder::JsonValue(r.rid);
			o["client_id"] = cinder::JsonValue(r.client_id);
			o["model_id"] = cinder::JsonValue(r.model_id);
			o["checkpoint_id"] = cinder::JsonValue(r.checkpoint_id);
			o["created_at"] = cinder::JsonValue(static_cast<int64_t>(r.created_at));
			o["prompt_count"] = cinder::JsonValue(static_cast<int64_t>(r.prompt_count));
			o["reply_count"] = cinder::JsonValue(static_cast<int64_t>(r.reply_count));
			o["capped_at"] = cinder::JsonValue(static_cast<int64_t>(r.capped_at));
			o["steer_label"] = cinder::JsonValue(r.steer_label);
			o["edit_of"] = cinder::JsonValue(r.edit_of);
			o["edit_at"] = cinder::JsonValue(static_cast<int64_t>(r.edit_at));
			o["routing_file"] = cinder::JsonValue(r.routing_file);
			o["n_moe_layers"] = cinder::JsonValue(static_cast<int64_t>(r.n_moe_layers));
			o["expert_k"] = cinder::JsonValue(static_cast<int64_t>(r.expert_k));
			o["lens_step"] = cinder::JsonValue(static_cast<int64_t>(r.lens_step));
			o["decode_tps"] = cinder::JsonValue(r.decode_tps);
			std::printf("%s\n", cinder::json_stringify(cinder::JsonValue(std::move(o))).c_str());
			return 0;
		}
		std::printf("trace_id:      %s\n", r.trace_id.c_str());
		if (!r.rid.empty())
			std::printf("rid:           %s\n", r.rid.c_str());
		std::printf("model_id:      %s\n", r.model_id.c_str());
		if (!r.checkpoint_id.empty())
			std::printf("checkpoint_id: %s\n", r.checkpoint_id.c_str());
		if (!r.client_id.empty())
			std::printf("client_id:     %s\n", r.client_id.c_str());
		std::printf("prompt_tokens: %zu\n", r.prompt_tokens.size());
		std::printf("reply_tokens:  %u\n", r.reply_count);
		std::printf("lens_step:     %d\n", r.lens_step);
		std::printf("decode_tps:    %.2f\n", r.decode_tps);
		std::printf("moe:           %u layers, top-%u\n", r.n_moe_layers, r.expert_k);
		if (!r.routing_file.empty())
			std::printf("routing_file:  %s\n", r.routing_file.c_str());
		return 0;
	}

	/* Rm */
	int rc = store.delete_trace(args.trace_id, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope traces rm: %s\n",
			     err.empty() ? std::strerror(-rc) : err.c_str());
		return 1;
	}
	std::printf("Deleted trace %s\n", args.trace_id.c_str());
	return 0;
}

int cmd_scope_experts(const ScopeExpertsArgs &args)
{
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope experts: %s\n", err.c_str());
		return 1;
	}

	std::string path;
	if (args.action == ScopeExpertsAction::Specialists) {
		path = "/scope/api/experts/specialists?layer=" + std::to_string(args.layer);
		if (!args.model.empty())
			path += "&model=" + url_encode(args.model);
		if (!args.client.empty())
			path += "&client=" + url_encode(args.client);
	} else if (args.action == ScopeExpertsAction::Expert) {
		path = "/scope/api/experts/expert?layer=" + std::to_string(args.layer) +
		       "&e=" + std::to_string(args.expert_id);
		if (!args.model.empty())
			path += "&model=" + url_encode(args.model);
		if (!args.client.empty())
			path += "&client=" + url_encode(args.client);
	} else {
		path = "/scope/api/experts/grid?layer=" + std::to_string(args.layer);
		if (!args.model.empty())
			path += "&model=" + url_encode(args.model);
	}

	int status = 0;
	std::string body;
	int rc = http_get_loopback(pu.host, pu.port, path, 5000, status, body, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope experts: request failed: %s\n", err.c_str());
		return 1;
	}

	if (status != 200) {
		std::string detail = body;
		cinder::JsonValue ej;
		if (cinder::json_parse(body, ej) == 0 && ej.is_object()) {
			if (const auto *d = ej.find("detail"); d && d->is_string())
				detail = d->as_string();
		}
		std::fprintf(stderr, "cinder scope experts: HTTP %d: %s\n", status, detail.c_str());
		return 1;
	}

	if (args.json) {
		std::printf("%s\n", body.c_str());
		return 0;
	}

	cinder::JsonValue root;
	if (cinder::json_parse(body, root) != 0 || !root.is_object()) {
		std::printf("%s\n", body.c_str());
		return 0;
	}

	if (args.action == ScopeExpertsAction::Specialists) {
		const char *against = "";
		if (const auto *a = root.find("against"); a && a->is_string())
			against = a->as_string().c_str();
		std::printf("Layer %u specialists (against=%s):\n", args.layer, against);
		if (const auto *exps = root.find("experts"); exps && exps->is_array()) {
			for (const auto &item : exps->as_array()) {
				if (!item.is_object())
					continue;
				int eid = item.find("e") ? item.find("e")->as_int(-1) : -1;
				std::printf("  E%-4d:", eid);
				if (const auto *top = item.find("top"); top && top->is_array()) {
					for (const auto &tok : top->as_array()) {
						if (tok.is_string())
							std::printf(" %s", tok.as_string().c_str());
					}
				}
				std::printf("\n");
			}
		}
	} else if (args.action == ScopeExpertsAction::Expert) {
		uint64_t n = root.find("n") ? static_cast<uint64_t>(root.find("n")->as_int(0)) : 0u;
		double share = root.find("share") ? root.find("share")->as_double(0.0) : 0.0;
		int rank = root.find("rank") ? root.find("rank")->as_int(-1) : -1;
		std::printf("Layer %u Expert %u: n=%llu share=%.4f rank=%d\n",
			    args.layer, args.expert_id,
			    static_cast<unsigned long long>(n), share, rank);
		if (const auto *top = root.find("top"); top && top->is_array() && !top->as_array().empty()) {
			std::printf("  Top tokens:\n");
			for (const auto &t : top->as_array()) {
				std::string txt;
				double lift = 0.0;
				int64_t cnt = 0;
				if (t.is_array() && t.as_array().size() >= 3u) {
					const auto &arr = t.as_array();
					if (arr[0].is_string())
						txt = arr[0].as_string();
					lift = arr[1].as_double(0.0);
					cnt  = arr[2].as_int(0);
				} else if (t.is_object()) {
					txt  = t.find("text") ? t.find("text")->as_string() : "";
					lift = t.find("lift") ? t.find("lift")->as_double(0.0) : 0.0;
					cnt  = t.find("count") ? t.find("count")->as_int(0) : 0;
				} else {
					continue;
				}
				std::printf("    %-16s lift=%.2f count=%lld\n",
					    txt.c_str(), lift, static_cast<long long>(cnt));
			}
		}
	} else {
		int cols = root.find("cols") ? root.find("cols")->as_int(0) : 0;
		int rows = root.find("rows") ? root.find("rows")->as_int(0) : 0;
		int num_e = root.find("num_experts") ? root.find("num_experts")->as_int(0) : 0;
		int toks = root.find("sample_tokens") ? root.find("sample_tokens")->as_int(0) : 0;
		std::printf("Layer %u expert grid: %dx%d (%d experts, %d sample tokens)\n",
			    args.layer, cols, rows, num_e, toks);
	}
	return 0;
}

int cmd_scope_import(const ScopeImportArgs &args)
{
	if (args.help) {
		print_scope_usage();
		return 0;
	}

	cinder::scope::ScopeStore store;
	std::string err;
	if (store.open(cinder::scope::default_scope_dir(), &err) != 0) {
		std::fprintf(stderr, "cinder scope import: failed to open scope store: %s\n", err.c_str());
		return 1;
	}

	uint32_t n_layers = args.n_layers;
	uint32_t d_model = args.d_model;
	if (n_layers == 0u || d_model == 0u) {
		cinder::scope::ScopeModelRecord rec;
		if (store.get_model(args.model, rec) != 0 || rec.n_layers == 0u || rec.d_model == 0u) {
			std::fprintf(stderr,
				     "cinder scope import: model '%s' not registered; pass --layers and --d-model\n",
				     args.model.c_str());
			return 1;
		}
		if (n_layers == 0u)
			n_layers = rec.n_layers;
		if (d_model == 0u)
			d_model = rec.d_model;
	}

	cinder::scope::MetalscopeImportReport report;
	int rc = store.import_from_metalscope(args.metalscope_dir, args.model,
					      n_layers, d_model, report, &err);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope import: %s\n",
			     err.empty() ? std::strerror(-rc) : err.c_str());
		return 1;
	}

	cinder::scope::ScopeModelRecord existing;
	if (store.get_model(args.model, existing) != 0) {
		cinder::scope::ScopeModelRecord reg;
		reg.model_id      = args.model;
		reg.checkpoint_id = args.model;
		reg.n_layers      = n_layers;
		reg.d_model       = d_model;
		std::string uerr;
		if (store.upsert_model(reg, &uerr) != 0)
			report.warnings.push_back("imported artifacts but failed to register model metadata: " + uerr);
	}

	if (args.json) {
		cinder::JsonValue::Object o;
		o["model"] = cinder::JsonValue(args.model);
		o["lenses_imported"] = cinder::JsonValue(static_cast<int64_t>(report.lenses_imported));
		o["concepts_imported"] = cinder::JsonValue(static_cast<int64_t>(report.concepts_imported));
		o["skipped"] = cinder::JsonValue(static_cast<int64_t>(report.skipped));
		cinder::JsonValue::Array warns;
		for (const auto &w : report.warnings)
			warns.push_back(cinder::JsonValue(w));
		o["warnings"] = cinder::JsonValue(std::move(warns));
		std::printf("%s\n", cinder::json_stringify(cinder::JsonValue(std::move(o))).c_str());
		return 0;
	}

	std::printf("Imported for %s: %u lenses, %u concepts (%u skipped)\n",
		    args.model.c_str(),
		    report.lenses_imported,
		    report.concepts_imported,
		    report.skipped);
	for (const auto &w : report.warnings)
		std::fprintf(stderr, "  warning: %s\n", w.c_str());
	return 0;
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
	}
	return 1;
}

} /* namespace cinder::cli */
