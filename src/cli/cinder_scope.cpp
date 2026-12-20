/*
 * Cinder CLI: src/cli/cinder_scope.cpp
 *
 * `cinder scope` subcommands (`status`, `switch`) for inspecting and
 * managing the local Cinder server for omp-metalscope.
 */

#include "cli/cinder_scope.h"
#include "cli/cinder_service.h"
#include "cli/cinder_daemon_check.h"
#include "http_transport.h"
#include "json.h"
#include "net_socket.h"
#include "scope_store.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <libproc.h>
#include <limits>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
extern char **environ;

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

/* AF_UNIX scope targets travel through ParsedLoopbackUrl::host (port 0) as
 * "unix:<path>"; AF_UNIX peers are local by construction. */
constexpr const char *kUnixHostPrefix = "unix:";

bool is_unix_host(const std::string &host)
{
	return host.rfind(kUnixHostPrefix, 0u) == 0u;
}

bool is_unix_base_url(const std::string &url)
{
	return url.rfind(kUnixHostPrefix, 0u) == 0u || url.rfind("http+unix://", 0u) == 0u;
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
		"      Import read-only ~/.metalscope/ J-lenses and concepts into ScopeStore\n"
		"  concept <list|learn|calibrate|delete> [options]\n"
		"      List, learn, calibrate, or delete Scope steering concepts\n"
		"  jlens <status | use <NAME|logit|jlens> | learn [PATH] <--windows N | --until HH:MM>> [options]\n"
		"      Inspect, switch, or train Scope J-lens projections\n"
		"  jobs [list | cancel [JOB_ID]] [--url URL] [--json]\n"
		"      Inspect or cancel active and recent Scope background jobs\n");
}

void print_concept_usage()
{
	std::printf(
		"Usage: cinder scope concept <action> [options]\n"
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
	std::printf(
		"Usage: cinder scope jobs [action] [options]\n"
		"\n"
		"Actions:\n"
		"  list [--url U] [--json]            (default)\n"
		"  cancel [JOB_ID] [--url U] [--json]\n");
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

int take_flag_value(const std::vector<std::string> &args,
		    size_t &i,
		    const std::string &flag,
		    std::string &val_out,
		    std::string &err)
{
	const std::string &a = args[i];
	if (a == flag) {
		if (i + 1u >= args.size()) {
			err = flag + " requires a value";
			return -EINVAL;
		}
		val_out = args[++i];
	} else if (a.rfind(flag + "=", 0u) == 0u) {
		val_out = a.substr(flag.size() + 1u);
	} else {
		return 0;
	}
	if (val_out.empty()) {
		err = flag + " requires a non-empty value";
		return -EINVAL;
	}
	return 1;
}

int parse_positive_u32(const std::string &s,
		       const std::string &flag,
		       uint32_t &out_val,
		       std::string &err)
{
	if (!parse_u32(s, out_val) || out_val == 0u) {
		err = flag + " must be a positive integer";
		return -EINVAL;
	}
	return 0;
}

int parse_positive_int(const std::string &s,
		       const std::string &flag,
		       int &out_val,
		       std::string &err)
{
	uint32_t v = 0u;
	if (!parse_u32(s, v) || v == 0u ||
	    v > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
		err = flag + " must be a positive integer";
		return -EINVAL;
	}
	out_val = static_cast<int>(v);
	return 0;
}

bool is_valid_hhmm(const std::string &hhmm)
{
	if (hhmm.size() < 4u || hhmm.size() > 5u)
		return false;
	const size_t colon = hhmm.find(':');
	if (colon == std::string::npos || colon == 0u || hhmm.size() - colon - 1u != 2u)
		return false;
	int h = 0;
	int m = 0;
	for (size_t i = 0u; i < colon; ++i) {
		if (hhmm[i] < '0' || hhmm[i] > '9')
			return false;
		h = h * 10 + (hhmm[i] - '0');
	}
	for (size_t i = colon + 1u; i < hhmm.size(); ++i) {
		if (hhmm[i] < '0' || hhmm[i] > '9')
			return false;
		m = m * 10 + (hhmm[i] - '0');
	}
	return h >= 0 && h <= 23 && m >= 0 && m <= 59;
}

int validate_url_flag(const std::string &url, std::string &err)
{
	if (url.empty())
		return 0;
	ParsedLoopbackUrl pu;
	return parse_base_url(url, pu, err);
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

	if (sub == "concept") {
		out.subcommand = ScopeSubcommand::Concept;
		if (args.size() == 1u || args[1] == "-h" || args[1] == "--help") {
			out.concept_args.help = true;
			return 0;
		}
		if (args[1] == "list") {
			out.concept_args.action = ScopeConceptAction::List;
		} else if (args[1] == "learn") {
			out.concept_args.action = ScopeConceptAction::Learn;
		} else if (args[1] == "calibrate") {
			out.concept_args.action = ScopeConceptAction::Calibrate;
		} else if (args[1] == "delete") {
			out.concept_args.action = ScopeConceptAction::Delete;
		} else {
			err = "unknown action for `cinder scope concept`: " + args[1];
			return -EINVAL;
		}
		const bool is_job_action =
			(out.concept_args.action == ScopeConceptAction::Learn ||
			 out.concept_args.action == ScopeConceptAction::Calibrate);
		for (size_t i = 2u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.concept_args.help = true;
				return 0;
			}
			std::string val;
			int fr = 0;
			if (a == "--json") {
				out.concept_args.json = true;
			} else if ((fr = take_flag_value(args, i, "--model", val, err)) != 0) {
				if (fr < 0)
					return fr;
				out.concept_args.model = val;
			} else if ((fr = take_flag_value(args, i, "--url", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (validate_url_flag(val, err) != 0)
					return -EINVAL;
				out.concept_args.url = val;
			} else if (out.concept_args.action == ScopeConceptAction::Learn &&
				   (fr = take_flag_value(args, i, "--corpus", val, err)) != 0) {
				if (fr < 0)
					return fr;
				out.concept_args.corpus_path = val;
			} else if (is_job_action && a == "--wait") {
				out.concept_args.wait = true;
			} else if (is_job_action && a == "--standalone") {
				out.concept_args.standalone = true;
			} else if (is_job_action &&
				   (fr = take_flag_value(args, i, "--mode", val, err)) != 0) {
				if (fr < 0)
					return fr;
				out.concept_args.mode = val;
			} else if (is_job_action &&
				   (fr = take_flag_value(args, i, "--ctx", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (parse_positive_int(val, "--ctx", out.concept_args.ctx, err) != 0)
					return -EINVAL;
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope concept`: " + a;
				return -EINVAL;
			} else if (out.concept_args.action != ScopeConceptAction::List &&
				   out.concept_args.name.empty()) {
				out.concept_args.name = a;
			} else if (out.concept_args.action == ScopeConceptAction::Learn &&
				   out.concept_args.description.empty()) {
				out.concept_args.description = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.concept_args.help) {
			if (out.concept_args.action != ScopeConceptAction::List &&
			    out.concept_args.name.empty()) {
				err = "`cinder scope concept " + args[1] + "` requires <NAME>";
				return -EINVAL;
			}
			if (out.concept_args.standalone && !out.concept_args.url.empty()) {
				err = "--standalone cannot be combined with --url";
				return -EINVAL;
			}
			if (!out.concept_args.standalone &&
			    (!out.concept_args.mode.empty() || out.concept_args.ctx > 0)) {
				err = "--mode and --ctx require --standalone";
				return -EINVAL;
			}
			if (out.concept_args.standalone && out.concept_args.model.empty()) {
				err = "--standalone requires --model <MODEL>";
				return -EINVAL;
			}
		}
		return 0;
	}

	if (sub == "jlens") {
		out.subcommand = ScopeSubcommand::Jlens;
		if (args.size() == 1u || args[1] == "-h" || args[1] == "--help") {
			out.jlens.help = true;
			return 0;
		}
		if (args[1] == "status") {
			out.jlens.action = ScopeJlensAction::Status;
		} else if (args[1] == "use") {
			out.jlens.action = ScopeJlensAction::Use;
		} else if (args[1] == "learn") {
			out.jlens.action = ScopeJlensAction::Learn;
		} else {
			err = "unknown action for `cinder scope jlens`: " + args[1];
			return -EINVAL;
		}
		const bool is_learn = (out.jlens.action == ScopeJlensAction::Learn);
		for (size_t i = 2u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.jlens.help = true;
				return 0;
			}
			std::string val;
			int fr = 0;
			if (a == "--json") {
				out.jlens.json = true;
			} else if ((fr = take_flag_value(args, i, "--model", val, err)) != 0) {
				if (fr < 0)
					return fr;
				out.jlens.model = val;
			} else if ((fr = take_flag_value(args, i, "--url", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (validate_url_flag(val, err) != 0)
					return -EINVAL;
				out.jlens.url = val;
			} else if (is_learn && (fr = take_flag_value(args, i, "--windows", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (parse_positive_u32(val, "--windows", out.jlens.windows, err) != 0)
					return -EINVAL;
			} else if (is_learn && (fr = take_flag_value(args, i, "--until", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (!is_valid_hhmm(val)) {
					err = "--until must be in HH:MM format: " + val;
					return -EINVAL;
				}
				out.jlens.until = val;
			} else if (is_learn && (fr = take_flag_value(args, i, "--window-tokens", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (parse_positive_u32(val, "--window-tokens", out.jlens.window_tokens, err) != 0)
					return -EINVAL;
			} else if (is_learn && (fr = take_flag_value(args, i, "--stride", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (parse_positive_u32(val, "--stride", out.jlens.stride, err) != 0)
					return -EINVAL;
			} else if (is_learn && a == "--fresh") {
				out.jlens.fresh = true;
			} else if (is_learn && a == "--wait") {
				out.jlens.wait = true;
			} else if (is_learn && a == "--standalone") {
				out.jlens.standalone = true;
			} else if (is_learn && (fr = take_flag_value(args, i, "--mode", val, err)) != 0) {
				if (fr < 0)
					return fr;
				out.jlens.mode = val;
			} else if (is_learn && (fr = take_flag_value(args, i, "--ctx", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (parse_positive_int(val, "--ctx", out.jlens.ctx, err) != 0)
					return -EINVAL;
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope jlens`: " + a;
				return -EINVAL;
			} else if (out.jlens.action == ScopeJlensAction::Use && out.jlens.name.empty()) {
				out.jlens.name = a;
			} else if (is_learn && out.jlens.source_path.empty()) {
				out.jlens.source_path = a;
			} else {
				err = "unexpected positional argument: " + a;
				return -EINVAL;
			}
		}
		if (!out.jlens.help) {
			if (out.jlens.action == ScopeJlensAction::Use && out.jlens.name.empty()) {
				err = "`cinder scope jlens use` requires <NAME|logit|jlens>";
				return -EINVAL;
			}
			if (out.jlens.action == ScopeJlensAction::Learn &&
			    out.jlens.windows == 0u && out.jlens.until.empty()) {
				err = "`cinder scope jlens learn` requires --windows <N> or --until <HH:MM>";
				return -EINVAL;
			}
			if (out.jlens.standalone && !out.jlens.url.empty()) {
				err = "--standalone cannot be combined with --url";
				return -EINVAL;
			}
			if (!out.jlens.standalone &&
			    (!out.jlens.mode.empty() || out.jlens.ctx > 0)) {
				err = "--mode and --ctx require --standalone";
				return -EINVAL;
			}
			if (out.jlens.standalone && out.jlens.model.empty()) {
				err = "--standalone requires --model <MODEL>";
				return -EINVAL;
			}
		}
		return 0;
	}

	if (sub == "jobs") {
		out.subcommand = ScopeSubcommand::Jobs;
		out.jobs.action = ScopeJobsAction::List;
		if (args.size() == 1u)
			return 0;
		size_t idx = 1u;
		if (args[1] == "-h" || args[1] == "--help") {
			out.jobs.help = true;
			return 0;
		}
		if (args[1] == "list") {
			out.jobs.action = ScopeJobsAction::List;
			idx = 2u;
		} else if (args[1] == "cancel") {
			out.jobs.action = ScopeJobsAction::Cancel;
			idx = 2u;
		} else if (!args[1].empty() && args[1][0] != '-') {
			err = "unknown action for `cinder scope jobs`: " + args[1];
			return -EINVAL;
		}
		for (size_t i = idx; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				out.jobs.help = true;
				return 0;
			}
			std::string val;
			int fr = 0;
			if (a == "--json") {
				out.jobs.json = true;
			} else if ((fr = take_flag_value(args, i, "--url", val, err)) != 0) {
				if (fr < 0)
					return fr;
				if (validate_url_flag(val, err) != 0)
					return -EINVAL;
				out.jobs.url = val;
			} else if (!a.empty() && a[0] == '-') {
				err = "unknown option for `cinder scope jobs`: " + a;
				return -EINVAL;
			} else if (out.jobs.action == ScopeJobsAction::Cancel && out.jobs.job_id.empty()) {
				out.jobs.job_id = a;
			} else {
				err = "unexpected positional argument: " + a;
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

	if (is_unix_base_url(url)) {
		/* Scope addresses absolute API paths, so any request path in the URL is dropped. */
		std::string normalized;
		std::string nerr;
		cinder::HttpEndpoint ep;
		if (cinder::normalize_http_base_url(url, normalized, &nerr) != 0 ||
		    cinder::parse_http_endpoint(normalized, ep, &nerr) != 0) {
			err = "invalid unix socket URL: " + url + " (" + nerr + ")";
			return -EINVAL;
		}
		if (cinder::normalize_http_base_url(std::string(kUnixHostPrefix) + ep.unix_path,
		                                    out.base_url, &nerr) != 0) {
			err = "invalid unix socket URL: " + url + " (" + nerr + ")";
			return -EINVAL;
		}
		out.host = std::string(kUnixHostPrefix) + ep.unix_path;
		out.port = 0u;
		return 0;
	}

	while (!url.empty() && url.back() == '/')
		url.pop_back();

	const std::string scheme = "http://";
	if (url.rfind(scheme, 0u) != 0u) {
		err = "only http:// loopback, http+unix:// or unix: URLs are supported: " + url;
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

namespace {
volatile sig_atomic_t g_scope_signal = 0;

void scope_signal_handler(int sig)
{
	g_scope_signal = sig;
}

class ScopeSignalGuard {
public:
	ScopeSignalGuard()
	{
		g_scope_signal = 0;
		struct sigaction sa {};
		sa.sa_handler = scope_signal_handler;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0;
		if (::sigaction(SIGINT, &sa, &old_int_) == 0)
			has_int_ = true;
		if (::sigaction(SIGTERM, &sa, &old_term_) == 0)
			has_term_ = true;
	}

	~ScopeSignalGuard()
	{
		if (has_int_)
			::sigaction(SIGINT, &old_int_, nullptr);
		if (has_term_)
			::sigaction(SIGTERM, &old_term_, nullptr);
		g_scope_signal = 0;
	}

	ScopeSignalGuard(const ScopeSignalGuard &) = delete;
	ScopeSignalGuard &operator=(const ScopeSignalGuard &) = delete;

private:
	struct sigaction old_int_ {};
	struct sigaction old_term_ {};
	bool has_int_ = false;
	bool has_term_ = false;
};

void interruptible_sleep_ms(int ms)
{
	if (ms <= 0)
		return;
	struct timespec ts {};
	ts.tv_sec = ms / 1000;
	ts.tv_nsec = static_cast<long>(ms % 1000) * 1000000L;
	::nanosleep(&ts, nullptr);
}

int http_request_loopback(const std::string &method, const std::string &host, uint16_t port,
                          const std::string &path, const std::string &content_type,
                          const std::string &req_body, int timeout_ms, int &out_status,
                          std::string &out_body, std::string *err, bool respect_signal = true)
{
	out_status = 0;
	out_body.clear();
	const volatile sig_atomic_t *cancel_flag = respect_signal ? &g_scope_signal : nullptr;

	const bool unix_target = is_unix_host(host);
	if (!unix_target && !is_loopback_host(host)) {
		set_err(err, "refusing non-loopback host: " + host);
		return -EINVAL;
	}
	if (path.empty() || path[0] != '/' || path.find_first_of(" \t\r\n") != std::string::npos) {
		set_err(err, "invalid HTTP request path");
		return -EINVAL;
	}

	cinder::HttpEndpoint ep;
	std::string host_hdr;
	if (unix_target) {
		ep.is_unix = true;
		ep.unix_path = host.substr(std::strlen(kUnixHostPrefix));
		ep.host_header = "localhost";
		host_hdr = ep.host_header;
	} else {
		const std::string port_str = std::to_string(port);
		ep.host = host;
		ep.port_str = port_str;
		host_hdr = ((host.find(':') != std::string::npos) ? ("[" + host + "]") : host) +
		           ":" + port_str;
		ep.host_header = host_hdr;
	}

	std::string connect_err;
	const int fd = cinder::connect_http_endpoint(ep, timeout_ms, nullptr, &connect_err);
	if (fd < 0) {
		set_err(err, "connect failed: " + connect_err);
		return fd;
	}
#ifdef SO_NOSIGPIPE
	{
		int one = 1;
		::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
	}
#endif
	{
		const int flags = ::fcntl(fd, F_GETFL, 0);
		if (flags >= 0)
			::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
	}

	std::string req = method + " " + path + " HTTP/1.1\r\nHost: " + host_hdr + "\r\n";
	if (!content_type.empty()) {
		req += "Content-Type: " + content_type + "\r\n";
		req += "Content-Length: " + std::to_string(req_body.size()) + "\r\n";
	}
	req += "Connection: close\r\n\r\n";
	req += req_body;

	const auto deadline =
		std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	auto remaining = [&]() -> int {
		if (timeout_ms < 0)
			return -1;
		return static_cast<int>(
			std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(
						     deadline - std::chrono::steady_clock::now())
		                                     .count()));
	};

	if (!http::send_all_fd(fd, req.data(), req.size(), remaining(), cancel_flag)) {
		::close(fd);
		if (cancel_flag && *cancel_flag != 0) {
			set_err(err, "interrupted");
			return -EINTR;
		}
		if (timeout_ms >= 0 && remaining() <= 0) {
			set_err(err, "send timeout/error");
			return -ETIMEDOUT;
		}
		set_err(err, "send failed");
		return -EIO;
	}

	std::string io_buf;
	http::HttpResponseHead hdrs;
	const int hrc =
		http::read_http_response_head(fd, io_buf, hdrs, remaining(), cancel_flag, err);
	if (hrc != 0) {
		::close(fd);
		return (hrc == -ECANCELED) ? -EINTR : hrc;
	}
	out_status = hdrs.status_code;

	static constexpr size_t kMaxHttpResponseBytes = 16u * 1024u * 1024u;
	http::IncrementalChunkDecoder dec;
	if (hdrs.chunked) {
		if (!io_buf.empty()) {
			const auto st = dec.feed(io_buf, out_body, kMaxHttpResponseBytes, err);
			io_buf.clear();
			if (st == http::IncrementalChunkDecoder::Status::Error) {
				::close(fd);
				return -EPROTO;
			}
			if (st == http::IncrementalChunkDecoder::Status::Done) {
				::close(fd);
				return 0;
			}
		}
	} else {
		if (hdrs.has_content_length && hdrs.content_length > kMaxHttpResponseBytes) {
			::close(fd);
			set_err(err, "HTTP response exceeded 16 MiB limit");
			return -EMSGSIZE;
		}
		if (io_buf.size() > kMaxHttpResponseBytes) {
			::close(fd);
			set_err(err, "HTTP response exceeded 16 MiB limit");
			return -EMSGSIZE;
		}
		if (hdrs.has_content_length && io_buf.size() >= hdrs.content_length) {
			out_body = io_buf.substr(0u, hdrs.content_length);
			::close(fd);
			return 0;
		}
		out_body = std::move(io_buf);
	}

	char buf[4096];
	for (;;) {
		if (hdrs.chunked && dec.finished())
			break;
		if (!hdrs.chunked && hdrs.has_content_length &&
		    out_body.size() >= hdrs.content_length)
			break;
		if (cancel_flag && *cancel_flag != 0) {
			::close(fd);
			set_err(err, "interrupted");
			return -EINTR;
		}
		const int rem = remaining();
		if (timeout_ms >= 0 && rem <= 0) {
			::close(fd);
			set_err(err, "recv timeout");
			return -ETIMEDOUT;
		}
		struct pollfd pfd{};
		pfd.fd = fd;
		pfd.events = POLLIN;
		const int wait_ms = (rem < 0) ? 50 : std::min(rem, 50);
		int pr = ::poll(&pfd, 1, wait_ms);
		if (pr < 0) {
			if (errno == EINTR) {
				if (cancel_flag && *cancel_flag != 0) {
					::close(fd);
					set_err(err, "interrupted");
					return -EINTR;
				}
				continue;
			}
			int e = errno;
			::close(fd);
			set_err(err, std::string("poll failed: ") + std::strerror(e));
			return -e;
		}
		if (pr == 0)
			continue;
		ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
		if (n < 0) {
			if (errno == EINTR) {
				if (cancel_flag && *cancel_flag != 0) {
					::close(fd);
					set_err(err, "interrupted");
					return -EINTR;
				}
				continue;
			}
			if (errno == EAGAIN)
				continue;
			int e = errno;
			::close(fd);
			set_err(err, std::string("recv failed: ") + std::strerror(e));
			return -e;
		}
		if (n == 0)
			break;
		if (hdrs.chunked) {
			const auto st = dec.feed(std::string_view(buf, static_cast<size_t>(n)),
			                         out_body, kMaxHttpResponseBytes, err);
			if (st == http::IncrementalChunkDecoder::Status::Error) {
				::close(fd);
				return -EPROTO;
			}
		} else {
			size_t take = static_cast<size_t>(n);
			if (hdrs.has_content_length)
				take = std::min(take, hdrs.content_length - out_body.size());
			if (out_body.size() + take > kMaxHttpResponseBytes) {
				::close(fd);
				set_err(err, "HTTP response exceeded 16 MiB limit");
				return -EMSGSIZE;
			}
			out_body.append(buf, take);
		}
	}
	::close(fd);
	if (hdrs.chunked && !dec.finished()) {
		set_err(err, "malformed chunked HTTP body");
		return -EPROTO;
	}
	return 0;
}

} /* namespace */

int http_get_loopback(const std::string &host,
		      uint16_t port,
		      const std::string &path,
		      int timeout_ms,
		      int &out_status,
		      std::string &out_body,
		      std::string *err)
{
	return http_request_loopback(
		"GET", host, port, path, "", "", timeout_ms, out_status, out_body, err);
}

int http_post_loopback(const std::string &host,
		       uint16_t port,
		       const std::string &path,
		       const std::string &json_body,
		       int timeout_ms,
		       int &status_out,
		       std::string &body_out,
		       std::string *err)
{
	return http_request_loopback(
		"POST", host, port, path, "application/json", json_body,
		timeout_ms, status_out, body_out, err);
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
		if (http_get_loopback(pu.host, pu.port, "/health", 300, probe_status, probe_body) == 0) {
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

	std::printf("Starting cinder-serve for %s on %s...\n",
		    args.model.c_str(), pu.base_url.c_str());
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

namespace {

std::string extract_error_detail(const std::string &body, int http_status)
{
	cinder::JsonValue j;
	if (!body.empty() && cinder::json_parse(body, j) == 0 && j.is_object()) {
		if (const cinder::JsonValue *d = j.find("detail"); d && d->is_string() && !d->as_string().empty())
			return d->as_string();
		if (const cinder::JsonValue *e = j.find("error"); e && e->is_string() && !e->as_string().empty())
			return e->as_string();
	}
	return "HTTP " + std::to_string(http_status);
}

int pick_free_loopback_port(uint16_t &port_out, std::string &err)
{
	port_out = 0u;
	int fd = ::socket(AF_INET, SOCK_STREAM, 0);
	if (fd < 0) {
		err = std::string("socket failed: ") + std::strerror(errno);
		return -errno;
	}
	int one = 1;
	::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	struct sockaddr_in addr {};
	addr.sin_family = AF_INET;
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	addr.sin_port = 0;
	if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) != 0) {
		int e = errno;
		::close(fd);
		err = std::string("bind(port 0) failed: ") + std::strerror(e);
		return -e;
	}
	socklen_t alen = sizeof(addr);
	if (::getsockname(fd, reinterpret_cast<struct sockaddr *>(&addr), &alen) != 0) {
		int e = errno;
		::close(fd);
		err = std::string("getsockname failed: ") + std::strerror(e);
		return -e;
	}
	port_out = ntohs(addr.sin_port);
	::close(fd);
	return 0;
}

class StandaloneServeGuard {
public:
	StandaloneServeGuard() = default;
	~StandaloneServeGuard() { stop(); }

	StandaloneServeGuard(const StandaloneServeGuard &) = delete;
	StandaloneServeGuard &operator=(const StandaloneServeGuard &) = delete;

	void reset(pid_t pid, std::string log_path = {})
	{
		stop();
		pid_ = pid;
		if (pid_ > 0)
			log_path_ = std::move(log_path);
		else
			log_path_.clear();
	}

	pid_t pid() const { return pid_; }

	void stop()
	{
		if (pid_ > 0) {
			int ws = 0;
			pid_t w0 = ::waitpid(pid_, &ws, WNOHANG);
			if (w0 == pid_ || (w0 < 0 && errno != EINTR)) {
				pid_ = -1;
			} else {
				if (::kill(-pid_, SIGTERM) != 0 && errno == ESRCH)
					::kill(pid_, SIGTERM);
				bool reaped = false;
				for (int i = 0; i < 30; ++i) {
					pid_t w = ::waitpid(pid_, &ws, WNOHANG);
					if (w == pid_ || (w < 0 && errno != EINTR)) {
						reaped = true;
						break;
					}
					if (w < 0 && errno == EINTR) {
						--i;
						continue;
					}
					std::this_thread::sleep_for(std::chrono::milliseconds(100));
				}
				if (!reaped) {
					if (::kill(-pid_, SIGKILL) != 0 && errno == ESRCH)
						::kill(pid_, SIGKILL);
					for (;;) {
						pid_t w = ::waitpid(pid_, &ws, 0);
						if (w == pid_ || (w < 0 && errno != EINTR))
							break;
					}
				}
				pid_ = -1;
			}
		}
		if (!log_path_.empty()) {
			::unlink(log_path_.c_str());
			log_path_.clear();
		}
	}

private:
	pid_t pid_ = -1;
	std::string log_path_;
};

int launch_standalone_serve(const InstallPaths &paths,
			    const std::string &model,
			    const std::string &mode,
			    int ctx,
			    ParsedLoopbackUrl &pu_out,
			    StandaloneServeGuard &guard_out,
			    const char *cmd_label)
{
	std::string model_path = resolve_model_arg(model, default_models_dir());
	if (model_path.empty()) {
		std::fprintf(stderr, "%s: model not found: %s\n", cmd_label, model.c_str());
		return 1;
	}

	std::string serve_bin = find_libexec_binary(paths, "cinder-serve");
	if (serve_bin.empty() || ::access(serve_bin.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "%s: cinder-serve binary not found\n", cmd_label);
		return 1;
	}

	uint16_t port = 0u;
	std::string perr;
	if (pick_free_loopback_port(port, perr) != 0) {
		std::fprintf(stderr, "%s: %s\n", cmd_label, perr.c_str());
		return 1;
	}

	pu_out.host = "127.0.0.1";
	pu_out.port = port;
	pu_out.base_url = "http://127.0.0.1:" + std::to_string(port);

	std::vector<std::string> argv_str = {
		serve_bin,
		"--model", model_path,
		"--model-alias", model,
		"--host", pu_out.host,
		"--port", std::to_string(port),
	};
	if (!mode.empty()) {
		argv_str.push_back("--mode");
		argv_str.push_back(mode);
	}
	if (ctx > 0) {
		argv_str.push_back("--context-len");
		argv_str.push_back(std::to_string(ctx));
	}

	if (engine_args_require_hip(argv_str)) {
		std::string sock = default_socket_path();
		int drc = probe_macrdnad(sock);
		if (drc != 0) {
			std::fprintf(stderr, "%s: %s\n",
				     cmd_label, format_daemon_unavailable_error(sock, drc).c_str());
			return 1;
		}
	}

	std::string state_dir = scope_state_dir();
	(void)mkdir_p(state_dir);
	std::string log_path = state_dir + "/cinder-serve-standalone-" +
			       std::to_string(static_cast<long>(::getpid())) + ".log";

	pid_t pid = ::fork();
	if (pid < 0) {
		std::fprintf(stderr, "%s: fork failed: %s\n", cmd_label, std::strerror(errno));
		return 1;
	}
	if (pid == 0) {
		::setpgid(0, 0);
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
		::setenv("CINDER_SCOPE_DIR", state_dir.c_str(), 1);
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
		if (const char *e = std::getenv("MACRDNA_SOCKET"); !e || e[0] == '\0') {
			std::string sock = default_socket_path();
			if (!sock.empty())
				::setenv("MACRDNA_SOCKET", sock.c_str(), 1);
		}
		std::vector<char *> cargv;
		cargv.reserve(argv_str.size() + 1u);
		for (auto &s : argv_str)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execv(serve_bin.c_str(), cargv.data());
		::_exit(127);
	}
	::setpgid(pid, pid);
	guard_out.reset(pid, log_path);
	auto print_log_tail = [&]() {
		std::string log_data;
		if (read_file_str(log_path, log_data) && !log_data.empty()) {
			static constexpr size_t kTailBytes = 2048u;
			size_t start = (log_data.size() > kTailBytes) ? (log_data.size() - kTailBytes) : 0u;
			std::fprintf(stderr, "--- cinder-serve.log tail ---\n%s\n", log_data.c_str() + start);
		}
	};

	auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
	while (std::chrono::steady_clock::now() < deadline) {
		if (g_scope_signal != 0) {
			int sig = static_cast<int>(g_scope_signal);
			std::fprintf(stderr, "%s: interrupted by signal %d\n", cmd_label, sig);
			return (sig > 0) ? (128 + sig) : 130;
		}
		int wstatus = 0;
		pid_t wp = ::waitpid(pid, &wstatus, WNOHANG);
		if (wp == pid || (wp < 0 && errno != EINTR)) {
			std::fprintf(stderr, "%s: standalone cinder-serve exited prematurely\n", cmd_label);
			print_log_tail();
			guard_out.reset(-1);
			return 1;
		}
		int status = 0;
		std::string body;
		if (http_get_loopback(pu_out.host, pu_out.port, "/health", 1000, status, body) == 0) {
			if (status == 500) {
				std::string err_msg = extract_error_detail(body, status);
				std::fprintf(stderr, "%s: standalone cinder-serve /health returned 500: %s\n",
					     cmd_label, err_msg.c_str());
				print_log_tail();
				return 1;
			}
			if (status == 200)
				return 0;
		}
		if (g_scope_signal != 0) {
			int sig = static_cast<int>(g_scope_signal);
			std::fprintf(stderr, "%s: interrupted by signal %d\n", cmd_label, sig);
			return (sig > 0) ? (128 + sig) : 130;
		}
		interruptible_sleep_ms(250);
	}
	std::fprintf(stderr, "%s: timed out waiting for standalone cinder-serve /health\n", cmd_label);
	print_log_tail();
	return 1;
}

std::string format_job_progress_line(const cinder::JsonValue &job_obj)
{
	std::string phase = "running";
	if (const cinder::JsonValue *pv = job_obj.find("phase"); pv && pv->is_string() && !pv->as_string().empty())
		phase = pv->as_string();
	double prog = 0.0;
	if (const cinder::JsonValue *pr = job_obj.find("progress"); pr && pr->is_number())
		prog = std::clamp(pr->as_double(0.0), 0.0, 1.0);
	const int pct = static_cast<int>(std::llround(prog * 100.0));

	std::string step_info;
	if (const cinder::JsonValue *sv = job_obj.find("steps"); sv && sv->is_array()) {
		const auto &steps = sv->as_array();
		for (const auto &st : steps) {
			if (!st.is_object())
				continue;
			const cinder::JsonValue *st_status = st.find("status");
			std::string sst = (st_status && st_status->is_string()) ? st_status->as_string() : "";
			if (sst == "running") {
				const cinder::JsonValue *lbl = st.find("label");
				const cinder::JsonValue *det = st.find("detail");
				const cinder::JsonValue *nv = st.find("n");
				const cinder::JsonValue *tv = st.find("total");
				step_info = (lbl && lbl->is_string()) ? lbl->as_string() : phase;
				if (nv && nv->is_number() && tv && tv->is_number() && tv->as_int() > 0) {
					step_info += " " + std::to_string(nv->as_int()) + "/" +
						     std::to_string(tv->as_int());
				}
				if (det && det->is_string() && !det->as_string().empty())
					step_info += " (" + det->as_string() + ")";
				break;
			}
		}
	}

	char buf[32];
	std::snprintf(buf, sizeof(buf), "[%3d%%] ", pct);
	if (step_info.empty())
		return std::string(buf) + phase;
	return std::string(buf) + phase + ": " + step_info;
}

int wait_for_scope_job(const ParsedLoopbackUrl &pu,
		       const std::string &job_id,
		       bool json_out,
		       StandaloneServeGuard &guard,
		       const char *cmd_label)
{
	static constexpr int kPollRampMs[] = {0, 50, 100, 250, 500};
	size_t iter = 0u;
	int consecutive_errors = 0;
	int consecutive_misses = 0;
	std::string last_line;

	auto handle_interrupt = [&]() -> int {
		const int sig = static_cast<int>(g_scope_signal);
		std::fprintf(stderr, "%s: interrupted by signal %d", cmd_label, sig);
		if (guard.pid() <= 0) {
			std::fprintf(stderr, "; cancelling job %s...\n", job_id.c_str());
			int cstatus = 0;
			std::string cbody;
			const std::string cancel_path = "/scope/api/jobs/" + url_encode(job_id) + "/cancel";
			(void)http_request_loopback("POST", pu.host, pu.port, cancel_path,
			                            "application/json", "{}", 2000, cstatus, cbody,
			                            nullptr, /*respect_signal=*/false);
		} else {
			std::fprintf(stderr, "; stopping standalone cinder-serve...\n");
		}
		return (sig > 0) ? (128 + sig) : 130;
	};

	for (;;) {
		if (g_scope_signal != 0)
			return handle_interrupt();

		const int delay_ms = kPollRampMs[std::min(iter, sizeof(kPollRampMs) / sizeof(kPollRampMs[0]) - 1u)];
		if (delay_ms > 0) {
			interruptible_sleep_ms(delay_ms);
			if (g_scope_signal != 0)
				return handle_interrupt();
		}
		++iter;

		if (guard.pid() > 0) {
			int ws = 0;
			pid_t wp = ::waitpid(guard.pid(), &ws, WNOHANG);
			if (wp == guard.pid() || (wp < 0 && errno != EINTR)) {
				guard.reset(-1);
				std::fprintf(stderr, "%s: standalone cinder-serve exited while waiting for job %s\n",
					     cmd_label, job_id.c_str());
				return 1;
			}
		}

		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, "/scope/api/jobs", 5000, status, body, &herr);
		if (g_scope_signal != 0)
			return handle_interrupt();
		if (rc != 0 || status != 200) {
			++consecutive_errors;
			if (consecutive_errors >= 10) {
				std::fprintf(stderr, "%s: failed polling /scope/api/jobs: %s\n",
					     cmd_label,
					     rc != 0 ? herr.c_str() : extract_error_detail(body, status).c_str());
				return 1;
			}
			continue;
		}

		cinder::JsonValue root;
		if (cinder::json_parse(body, root) != 0 || !root.is_object()) {
			++consecutive_errors;
			if (consecutive_errors >= 10) {
				std::fprintf(stderr, "%s: malformed /scope/api/jobs JSON response\n", cmd_label);
				return 1;
			}
			continue;
		}
		consecutive_errors = 0;

		bool found = false;
		if (const cinder::JsonValue *latest = root.find("latest");
		    latest && latest->is_object()) {
			const cinder::JsonValue *jv = latest->find("job");
			if (jv && jv->is_string() && jv->as_string() == job_id) {
				found = true;
				consecutive_misses = 0;
				const cinder::JsonValue *ov = latest->find("outcome");
				std::string outcome = (ov && ov->is_string()) ? ov->as_string() : "";
				if (!json_out) {
					std::string line = format_job_progress_line(*latest);
					if (line != last_line) {
						std::printf("%s\n", line.c_str());
						std::fflush(stdout);
						last_line = line;
					}
				}
				if (!outcome.empty()) {
					if (json_out) {
						std::printf("%s\n", cinder::json_stringify(*latest).c_str());
					} else if (outcome == "done") {
						std::printf("Job %s finished: done\n", job_id.c_str());
					} else {
						const cinder::JsonValue *ev = latest->find("error");
						std::string err_str = (ev && ev->is_string()) ? ev->as_string() : "";
						std::fprintf(stderr, "%s: job %s %s%s%s\n",
							     cmd_label, job_id.c_str(), outcome.c_str(),
							     err_str.empty() ? "" : ": ", err_str.c_str());
					}
					return (outcome == "done") ? 0 : 1;
				}
				continue;
			}
		}

		if (const cinder::JsonValue *jobs = root.find("jobs");
		    jobs && jobs->is_array()) {
			for (const auto &entry : jobs->as_array()) {
				if (!entry.is_object())
					continue;
				const cinder::JsonValue *jv = entry.find("job");
				if (!jv || !jv->is_string() || jv->as_string() != job_id)
					continue;
				found = true;
				consecutive_misses = 0;
				const cinder::JsonValue *ov = entry.find("outcome");
				std::string outcome = (ov && ov->is_string()) ? ov->as_string() : "";
				if (!outcome.empty()) {
					if (json_out) {
						std::printf("%s\n", cinder::json_stringify(entry).c_str());
					} else if (outcome == "done") {
						std::printf("Job %s finished: done\n", job_id.c_str());
					} else {
						std::fprintf(stderr, "%s: job %s %s\n",
							     cmd_label, job_id.c_str(), outcome.c_str());
					}
					return (outcome == "done") ? 0 : 1;
				}
				break;
			}
		}

		if (!found) {
			++consecutive_misses;
			if (consecutive_misses >= 3) {
				std::fprintf(stderr, "%s: job %s no longer present on server\n",
					     cmd_label, job_id.c_str());
				return 1;
			}
		}
	}
}

int submit_scope_job_and_wait(const InstallPaths &paths,
			      const std::string &url,
			      bool standalone,
			      bool wait,
			      bool json_out,
			      const std::string &model,
			      const std::string &mode,
			      int ctx,
			      const std::string &api_path,
			      const cinder::JsonValue &req_obj,
			      const char *cmd_label,
			      const std::string &start_label)
{
	ScopeSignalGuard sig_guard;
	ParsedLoopbackUrl pu;
	StandaloneServeGuard guard;
	if (standalone) {
		int lrc = launch_standalone_serve(paths, model, mode, ctx, pu, guard, cmd_label);
		if (lrc != 0)
			return lrc;
	} else {
		std::string err;
		if (parse_base_url(url, pu, err) != 0) {
			std::fprintf(stderr, "%s: %s\n", cmd_label, err.c_str());
			return 1;
		}
	}

	int status = 0;
	std::string body;
	std::string herr;
	int rc = http_post_loopback(pu.host, pu.port, api_path, cinder::json_stringify(req_obj),
				    10000, status, body, &herr);
	if (rc != 0) {
		if (g_scope_signal != 0) {
			int sig = static_cast<int>(g_scope_signal);
			std::fprintf(stderr, "%s: interrupted by signal %d\n", cmd_label, sig);
			return (sig > 0) ? (128 + sig) : 130;
		}
		std::fprintf(stderr, "%s: failed to reach %s: %s\n",
			     cmd_label, pu.base_url.c_str(), herr.c_str());
		return 1;
	}
	if (status == 202) {
		cinder::JsonValue resp;
		std::string job_id;
		if (cinder::json_parse(body, resp) == 0 && resp.is_object()) {
			if (const cinder::JsonValue *jv = resp.find("job"); jv && jv->is_string())
				job_id = jv->as_string();
		}
		if (job_id.empty()) {
			std::fprintf(stderr, "%s: server returned 202 without job id\n", cmd_label);
			return 1;
		}
		if (wait || standalone) {
			if (!json_out) {
				std::printf("Started %s (job %s)\n", start_label.c_str(), job_id.c_str());
				std::fflush(stdout);
			}
			return wait_for_scope_job(pu, job_id, json_out, guard, cmd_label);
		}
		if (json_out) {
			std::printf("%s\n", body.c_str());
		} else {
			std::printf("Started %s (job %s)\n", start_label.c_str(), job_id.c_str());
		}
		return 0;
	}

	std::string detail = extract_error_detail(body, status);
	if (status == 409) {
		std::fprintf(stderr, "%s: conflict: %s\n", cmd_label, detail.c_str());
		return 1;
	}
	std::fprintf(stderr, "%s: %s\n", cmd_label, detail.c_str());
	return 1;
}

int build_local_concepts_json(const std::string &model, std::string &json_out, std::string &err)
{
	cinder::scope::ScopeStore store;
	if (store.open(scope_state_dir(), &err) != 0)
		return -EIO;

	cinder::scope::ScopeModelRecord mrec;
	bool has_mrec = (store.get_model(model, mrec) == 0);
	std::string canon = store.resolve_canonical_checkpoint(model);
	std::string target_model = (has_mrec && !mrec.model_id.empty())
		? mrec.model_id
		: (canon.empty() ? model : canon);

	bool missing_norms = false;
	auto summaries = store.list_concepts(model, &missing_norms);
	if (!has_mrec && summaries.empty()) {
		err = "unknown model: " + model;
		return -ENOENT;
	}
	cinder::JsonValue arr = cinder::JsonValue::make_array();
	for (const auto &s : summaries) {
		cinder::JsonValue item = cinder::JsonValue::make_object();
		item["name"] = cinder::JsonValue(s.name);
		item["title"] = cinder::JsonValue(s.title);
		item["description"] = cinder::JsonValue(s.description);
		item["model"] = cinder::JsonValue(s.model);
		item["reader"] = cinder::JsonValue(nullptr);
		item["generation"] = cinder::JsonValue(nullptr);
		item["steer"] = cinder::JsonValue(nullptr);
		item["calibration"] = cinder::JsonValue(nullptr);
		item["texts"] = s.texts.empty() ? cinder::JsonValue(nullptr) : cinder::JsonValue(s.texts);
		if (!s.error.empty())
			item["error"] = cinder::JsonValue(s.error);
		if (!s.profile_json.empty()) {
			cinder::JsonValue pj;
			if (cinder::json_parse(s.profile_json, pj) == 0 && pj.is_object()) {
				for (const char *k : {"reader", "generation", "steer", "calibration"}) {
					if (const cinder::JsonValue *v = pj.find(k))
						item[k] = *v;
				}
			}
		}
		if (!s.calibration_json.empty()) {
			cinder::JsonValue cj;
			if (cinder::json_parse(s.calibration_json, cj) == 0 && cj.is_object())
				item["calibration"] = std::move(cj);
		}
		arr.push_back(std::move(item));
	}

	cinder::JsonValue root = cinder::JsonValue::make_object();
	root["model"] = cinder::JsonValue(target_model);
	root["steer_enabled"] = cinder::JsonValue(has_mrec ? mrec.steer_enabled : false);
	root["norms_note"] = missing_norms
		? cinder::JsonValue(std::string("some concepts lack layer_norms; doses use raw vector scale"))
		: cinder::JsonValue(nullptr);
	root["concepts"] = std::move(arr);
	root["library"] = cinder::JsonValue::make_array();
	json_out = cinder::json_stringify(root);
	return 0;
}

int render_concepts_output(const std::string &raw_json, bool json_out, const char *cmd_label)
{
	if (json_out) {
		std::printf("%s\n", raw_json.c_str());
		return 0;
	}
	cinder::JsonValue root;
	if (cinder::json_parse(raw_json, root) != 0 || !root.is_object()) {
		std::fprintf(stderr, "%s: invalid JSON response from server\n", cmd_label);
		return 1;
	}
	std::string model;
	if (const cinder::JsonValue *mv = root.find("model"); mv && mv->is_string())
		model = mv->as_string();
	const cinder::JsonValue *carr = root.find("concepts");
	if (!carr || !carr->is_array() || carr->as_array().empty()) {
		if (!model.empty())
			std::printf("No concepts found for %s.\n", model.c_str());
		else
			std::printf("No concepts found.\n");
		return 0;
	}
	std::printf("%-20s  %-10s  %-10s  %s\n", "NAME", "STEER", "CALIBRATED", "DESCRIPTION");
	for (const auto &c : carr->as_array()) {
		if (!c.is_object())
			continue;
		std::string name = (c.find("name") && c.find("name")->is_string()) ? c.find("name")->as_string() : "";
		std::string desc = (c.find("description") && c.find("description")->is_string())
			? c.find("description")->as_string() : "";
		bool calibrated = (c.find("calibration") && c.find("calibration")->is_object());
		std::string steer_s = "-";
		if (const cinder::JsonValue *sv = c.find("steer"); sv && sv->is_object()) {
			if (const cinder::JsonValue *ok = sv->find("steerable"); ok && ok->is_bool())
				steer_s = ok->as_bool() ? "yes" : "no";
			else if (const cinder::JsonValue *lv = sv->find("layer"); lv && lv->is_number())
				steer_s = "yes";
		}
		if (const cinder::JsonValue *ev = c.find("error"); ev && ev->is_string() && !ev->as_string().empty())
			steer_s = "error";
		std::printf("%-20s  %-10s  %-10s  %s\n",
			    name.c_str(), steer_s.c_str(), calibrated ? "yes" : "no", desc.c_str());
	}
	if (const cinder::JsonValue *nv = root.find("norms_note"); nv && nv->is_string() && !nv->as_string().empty())
		std::printf("Note: %s\n", nv->as_string().c_str());
	return 0;
}

int render_lens_status(const std::string &raw_json, bool json_out)
{
	if (json_out) {
		std::printf("%s\n", raw_json.c_str());
		return 0;
	}
	cinder::JsonValue root;
	if (cinder::json_parse(raw_json, root) != 0 || !root.is_object()) {
		std::fprintf(stderr, "cinder scope jlens status: invalid JSON response\n");
		return 1;
	}
	std::string model = (root.find("model") && root.find("model")->is_string())
		? root.find("model")->as_string() : "";
	std::string active = "logit";
	if (const cinder::JsonValue *av = root.find("active"); av && av->is_string() && !av->as_string().empty()) {
		active = av->as_string();
	} else if (const cinder::JsonValue *ca = root.find("candidates"); ca && ca->is_array()) {
		for (const auto &entry : ca->as_array()) {
			if (!entry.is_object())
				continue;
			if (entry.find("in_use") && entry.find("in_use")->as_bool(false) &&
			    entry.find("name") && entry.find("name")->is_string()) {
				active = entry.find("name")->as_string();
				break;
			}
		}
	}
	std::printf("J-Lens Status%s%s\n", model.empty() ? "" : " for ", model.c_str());
	std::printf("  Active lens: %s\n", active.c_str());
	if (const cinder::JsonValue *pv = root.find("path"); pv && pv->is_string() && !pv->as_string().empty())
		std::printf("  Path:        %s\n", pv->as_string().c_str());
	if (const cinder::JsonValue *ca = root.find("candidates"); ca && ca->is_array() && !ca->as_array().empty()) {
		std::printf("  Candidates:\n");
		for (const auto &entry : ca->as_array()) {
			if (!entry.is_object())
				continue;
			std::string cname = (entry.find("name") && entry.find("name")->is_string())
				? entry.find("name")->as_string() : "";
			bool in_use = entry.find("in_use") && entry.find("in_use")->as_bool(false);
			std::string why = (entry.find("why") && entry.find("why")->is_string())
				? entry.find("why")->as_string() : "";
			std::printf("    %s %-28s", in_use ? "*" : " ", cname.c_str());
			if (const cinder::JsonValue *hv = entry.find("hit10"); hv && hv->is_number())
				std::printf(" hit@10=%.3f", hv->as_double());
			if (!why.empty())
				std::printf(" (%s)", why.c_str());
			std::printf("\n");
		}
	}
	return 0;
}

int render_jobs_output(const std::string &raw_json, bool json_out)
{
	if (json_out) {
		std::printf("%s\n", raw_json.c_str());
		return 0;
	}
	cinder::JsonValue root;
	if (cinder::json_parse(raw_json, root) != 0 || !root.is_object()) {
		std::fprintf(stderr, "cinder scope jobs: invalid JSON response\n");
		return 1;
	}
	const cinder::JsonValue *latest = root.find("latest");
	const cinder::JsonValue *jobs = root.find("jobs");
	bool has_latest = (latest && latest->is_object());
	bool has_jobs = (jobs && jobs->is_array() && !jobs->as_array().empty());

	if (!has_latest && !has_jobs) {
		std::printf("No scope jobs.\n");
		return 0;
	}

	if (has_latest) {
		std::string jid = (latest->find("job") && latest->find("job")->is_string())
			? latest->find("job")->as_string() : "";
		std::string kind = (latest->find("kind") && latest->find("kind")->is_string())
			? latest->find("kind")->as_string() : "";
		std::string name = (latest->find("name") && latest->find("name")->is_string())
			? latest->find("name")->as_string() : "";
		std::string phase = (latest->find("phase") && latest->find("phase")->is_string())
			? latest->find("phase")->as_string() : "";
		std::string outcome = (latest->find("outcome") && latest->find("outcome")->is_string())
			? latest->find("outcome")->as_string() : "running";
		double prog = (latest->find("progress") && latest->find("progress")->is_number())
			? std::clamp(latest->find("progress")->as_double(0.0), 0.0, 1.0) : 0.0;
		std::printf("Latest: %s (%s%s%s)  phase=%s  progress=%d%%  outcome=%s\n",
			    jid.c_str(), kind.c_str(),
			    name.empty() ? "" : " ", name.c_str(),
			    phase.c_str(),
			    static_cast<int>(std::llround(prog * 100.0)),
			    outcome.c_str());
		if (const cinder::JsonValue *ev = latest->find("error"); ev && ev->is_string() && !ev->as_string().empty())
			std::printf("  Error: %s\n", ev->as_string().c_str());
		if (const cinder::JsonValue *sv = latest->find("steps"); sv && sv->is_array()) {
			for (const auto &st : sv->as_array()) {
				if (!st.is_object())
					continue;
				std::string lbl = (st.find("label") && st.find("label")->is_string())
					? st.find("label")->as_string() : "";
				std::string sst = (st.find("status") && st.find("status")->is_string())
					? st.find("status")->as_string() : "";
				std::string sum = (st.find("summary") && st.find("summary")->is_string())
					? st.find("summary")->as_string() : "";
				std::string det = (st.find("detail") && st.find("detail")->is_string())
					? st.find("detail")->as_string() : "";
				std::printf("  [%-7s] %-16s", sst.c_str(), lbl.c_str());
				if (st.find("n") && st.find("n")->is_number() &&
				    st.find("total") && st.find("total")->is_number() &&
				    st.find("total")->as_int() > 0) {
					std::printf(" (%lld/%lld)",
						    static_cast<long long>(st.find("n")->as_int()),
						    static_cast<long long>(st.find("total")->as_int()));
				}
				if (!sum.empty())
					std::printf(" %s", sum.c_str());
				else if (!det.empty())
					std::printf(" %s", det.c_str());
				std::printf("\n");
			}
		}
	}

	if (has_jobs) {
		std::printf("%-20s  %-10s  %-18s  %-12s  %s\n",
			    "JOB", "KIND", "NAME", "PHASE", "OUTCOME");
		for (const auto &entry : jobs->as_array()) {
			if (!entry.is_object())
				continue;
			std::string jid = (entry.find("job") && entry.find("job")->is_string())
				? entry.find("job")->as_string() : "";
			std::string kind = (entry.find("kind") && entry.find("kind")->is_string())
				? entry.find("kind")->as_string() : "";
			std::string name = (entry.find("name") && entry.find("name")->is_string())
				? entry.find("name")->as_string() : "";
			std::string phase = (entry.find("phase") && entry.find("phase")->is_string())
				? entry.find("phase")->as_string() : "";
			std::string outcome = (entry.find("outcome") && entry.find("outcome")->is_string())
				? entry.find("outcome")->as_string() : "running";
			std::printf("%-20s  %-10s  %-18s  %-12s  %s\n",
				    jid.c_str(), kind.c_str(),
				    name.empty() ? "-" : name.c_str(),
				    phase.empty() ? "-" : phase.c_str(),
				    outcome.c_str());
		}
	}
	return 0;
}

} /* namespace */

int cmd_scope_concept(const InstallPaths &paths, const ScopeConceptArgs &args)
{
	if (args.help) {
		print_concept_usage();
		return 0;
	}

	if (args.action == ScopeConceptAction::List) {
		ParsedLoopbackUrl pu;
		std::string err;
		if (parse_base_url(args.url, pu, err) != 0) {
			std::fprintf(stderr, "cinder scope concept list: %s\n", err.c_str());
			return 1;
		}
		std::string path = "/scope/api/concepts";
		if (!args.model.empty())
			path += "?model=" + url_encode(args.model);
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, path, 5000, status, body, &herr);
		if (rc == 0) {
			if (status != 200) {
				std::fprintf(stderr, "cinder scope concept list: %s\n",
					     extract_error_detail(body, status).c_str());
				return 1;
			}
			return render_concepts_output(body, args.json, "cinder scope concept list");
		}
		if (args.url.empty() && !args.model.empty()) {
			std::string local_json;
			std::string serr;
			int lrc = build_local_concepts_json(args.model, local_json, serr);
			if (lrc != 0) {
				if (lrc == -ENOENT) {
					std::fprintf(stderr, "cinder scope concept list: %s\n",
						     serr.c_str());
				} else {
					std::fprintf(stderr, "cinder scope concept list: failed to open local ScopeStore: %s\n",
						     serr.c_str());
				}
				return 1;
			}
			return render_concepts_output(local_json, args.json, "cinder scope concept list");
		}
		std::fprintf(stderr, "cinder scope concept list: failed to reach %s: %s\n",
			     pu.base_url.c_str(), herr.c_str());
		return 1;
	}

	if (args.action == ScopeConceptAction::Learn) {
		cinder::JsonValue req = cinder::JsonValue::make_object();
		req["name"] = cinder::JsonValue(args.name);
		req["origin"] = cinder::JsonValue(std::string("cli"));
		if (!args.description.empty())
			req["description"] = cinder::JsonValue(args.description);
		if (!args.corpus_path.empty())
			req["corpus"] = cinder::JsonValue(args.corpus_path);
		if (!args.model.empty())
			req["model"] = cinder::JsonValue(args.model);
		return submit_scope_job_and_wait(
			paths, args.url, args.standalone, args.wait, args.json,
			args.model, args.mode, args.ctx,
			"/scope/api/concept/learn", req,
			"cinder scope concept learn",
			"concept learn for '" + args.name + "'");
	}

	if (args.action == ScopeConceptAction::Calibrate) {
		cinder::JsonValue req = cinder::JsonValue::make_object();
		req["name"] = cinder::JsonValue(args.name);
		req["origin"] = cinder::JsonValue(std::string("cli"));
		if (!args.model.empty())
			req["model"] = cinder::JsonValue(args.model);
		return submit_scope_job_and_wait(
			paths, args.url, args.standalone, args.wait, args.json,
			args.model, args.mode, args.ctx,
			"/scope/api/concept/calibrate", req,
			"cinder scope concept calibrate",
			"concept calibrate for '" + args.name + "'");
	}

	/* ScopeConceptAction::Delete */
	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope concept delete: %s\n", err.c_str());
		return 1;
	}
	cinder::JsonValue req = cinder::JsonValue::make_object();
	req["name"] = cinder::JsonValue(args.name);
	if (!args.model.empty())
		req["model"] = cinder::JsonValue(args.model);
	int status = 0;
	std::string body;
	std::string herr;
	int rc = http_post_loopback(pu.host, pu.port, "/scope/api/concept/delete",
				    cinder::json_stringify(req), 5000, status, body, &herr);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope concept delete: failed to reach %s: %s\n",
			     pu.base_url.c_str(), herr.c_str());
		return 1;
	}
	if (status != 200) {
		std::fprintf(stderr, "cinder scope concept delete: %s\n",
			     extract_error_detail(body, status).c_str());
		return 1;
	}
	if (args.json)
		std::printf("%s\n", body.c_str());
	else
		std::printf("Deleted concept '%s'\n", args.name.c_str());
	return 0;
}

int cmd_scope_jlens(const InstallPaths &paths, const ScopeJlensArgs &args)
{
	if (args.help) {
		print_jlens_usage();
		return 0;
	}

	if (args.action == ScopeJlensAction::Status) {
		ParsedLoopbackUrl pu;
		std::string err;
		if (parse_base_url(args.url, pu, err) != 0) {
			std::fprintf(stderr, "cinder scope jlens status: %s\n", err.c_str());
			return 1;
		}
		std::string path = "/scope/api/lens";
		if (!args.model.empty())
			path += "?model=" + url_encode(args.model);
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, path, 5000, status, body, &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jlens status: failed to reach %s: %s\n",
				     pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jlens status: %s\n",
				     extract_error_detail(body, status).c_str());
			return 1;
		}
		return render_lens_status(body, args.json);
	}

	if (args.action == ScopeJlensAction::Use) {
		ParsedLoopbackUrl pu;
		std::string err;
		if (parse_base_url(args.url, pu, err) != 0) {
			std::fprintf(stderr, "cinder scope jlens use: %s\n", err.c_str());
			return 1;
		}
		cinder::JsonValue req = cinder::JsonValue::make_object();
		req["name"] = cinder::JsonValue(args.name);
		if (!args.model.empty())
			req["model"] = cinder::JsonValue(args.model);
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_post_loopback(pu.host, pu.port, "/scope/api/lens/use",
					    cinder::json_stringify(req), 5000, status, body, &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jlens use: failed to reach %s: %s\n",
				     pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jlens use: %s\n",
				     extract_error_detail(body, status).c_str());
			return 1;
		}
		if (args.json) {
			std::printf("%s\n", body.c_str());
			return 0;
		}
		cinder::JsonValue resp;
		std::string chosen = args.name;
		if (cinder::json_parse(body, resp) == 0 && resp.is_object()) {
			if (const cinder::JsonValue *lv = resp.find("lens"); lv && lv->is_string())
				chosen = lv->as_string();
		}
		std::printf("Active lens: %s\n", chosen.c_str());
		return 0;
	}

	/* ScopeJlensAction::Learn */
	cinder::JsonValue req = cinder::JsonValue::make_object();
	req["origin"] = cinder::JsonValue(std::string("cli"));
	if (!args.model.empty())
		req["model"] = cinder::JsonValue(args.model);
	if (!args.source_path.empty())
		req["source"] = cinder::JsonValue(args.source_path);
	if (!args.until.empty())
		req["until"] = cinder::JsonValue(args.until);
	if (args.windows > 0u)
		req["windows"] = cinder::JsonValue(static_cast<int64_t>(args.windows));
	if (args.window_tokens > 0u)
		req["window_tokens"] = cinder::JsonValue(static_cast<int64_t>(args.window_tokens));
	if (args.stride > 0u)
		req["stride"] = cinder::JsonValue(static_cast<int64_t>(args.stride));
	if (args.fresh)
		req["fresh"] = cinder::JsonValue(true);
	return submit_scope_job_and_wait(
		paths, args.url, args.standalone, args.wait, args.json,
		args.model, args.mode, args.ctx,
		"/scope/api/lens/learn", req,
		"cinder scope jlens learn",
		"J-lens learn");
}

int cmd_scope_jobs(const ScopeJobsArgs &args)
{
	if (args.help) {
		print_jobs_usage();
		return 0;
	}

	ParsedLoopbackUrl pu;
	std::string err;
	if (parse_base_url(args.url, pu, err) != 0) {
		std::fprintf(stderr, "cinder scope jobs: %s\n", err.c_str());
		return 1;
	}

	if (args.action == ScopeJobsAction::List) {
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, "/scope/api/jobs", 5000, status, body, &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jobs: failed to reach %s: %s\n",
				     pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jobs: %s\n",
				     extract_error_detail(body, status).c_str());
			return 1;
		}
		return render_jobs_output(body, args.json);
	}

	/* ScopeJobsAction::Cancel */
	std::string target_job_id = args.job_id;
	if (target_job_id.empty()) {
		int status = 0;
		std::string body;
		std::string herr;
		int rc = http_get_loopback(pu.host, pu.port, "/scope/api/jobs", 5000, status, body, &herr);
		if (rc != 0) {
			std::fprintf(stderr, "cinder scope jobs cancel: failed to reach %s: %s\n",
				     pu.base_url.c_str(), herr.c_str());
			return 1;
		}
		if (status != 200) {
			std::fprintf(stderr, "cinder scope jobs cancel: %s\n",
				     extract_error_detail(body, status).c_str());
			return 1;
		}
		cinder::JsonValue root;
		if (cinder::json_parse(body, root) == 0 && root.is_object()) {
			if (const cinder::JsonValue *latest = root.find("latest");
			    latest && latest->is_object()) {
				const cinder::JsonValue *jv = latest->find("job");
				const cinder::JsonValue *ov = latest->find("outcome");
				bool is_running = (!ov || ov->is_null() ||
						   (ov->is_string() && ov->as_string().empty()));
				if (is_running && jv && jv->is_string())
					target_job_id = jv->as_string();
			}
		}
		if (target_job_id.empty()) {
			std::fprintf(stderr, "cinder scope jobs cancel: no active job to cancel\n");
			return 1;
		}
	}

	int status = 0;
	std::string body;
	std::string herr;
	const std::string cancel_path = "/scope/api/jobs/" + url_encode(target_job_id) + "/cancel";
	int rc = http_post_loopback(pu.host, pu.port, cancel_path, "{}", 5000, status, body, &herr);
	if (rc != 0) {
		std::fprintf(stderr, "cinder scope jobs cancel: failed to reach %s: %s\n",
			     pu.base_url.c_str(), herr.c_str());
		return 1;
	}
	if (status != 200) {
		std::fprintf(stderr, "cinder scope jobs cancel: %s\n",
			     extract_error_detail(body, status).c_str());
		return 1;
	}
	if (args.json) {
		std::printf("%s\n", body.c_str());
		return 0;
	}
	bool cancelled = false;
	cinder::JsonValue resp;
	if (cinder::json_parse(body, resp) == 0 && resp.is_object()) {
		if (const cinder::JsonValue *cv = resp.find("cancelled"); cv && cv->is_bool())
			cancelled = cv->as_bool();
	}
	if (cancelled)
		std::printf("Cancelled job %s\n", target_job_id.c_str());
	else
		std::printf("Job %s already finished\n", target_job_id.c_str());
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
