/*
 * Cinder CLI: src/cli/cinder_service.cpp
 */

#include "cli/cinder_service.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_http_client.h"
#include "base/json.h"
#include "base/log.h"
#include "base/net_socket.h"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

constexpr const char *kLabelServe     = "com.cinder.serve";
constexpr const char *kLabelDockAgent = "com.cinder.dock-agent";

constexpr const char *kSystemLaunchPath =
	"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";

constexpr const char *kWaitAndExecScript =
	"stat_bin=\"$1\"; sock=\"$2\"; label=\"$3\"; shift 3; "
	"i=0; "
	"while [ \"$i\" -lt 120 ]; do "
	"\"$stat_bin\" --socket \"$sock\" --json >/dev/null 2>&1 && break; "
	"i=$((i + 1)); sleep 0.5; "
	"done; "
	"\"$stat_bin\" --socket \"$sock\" --json >/dev/null 2>&1 || "
	"{ echo \"$label: timed out waiting for macrdnad on $sock\" >&2; exit 1; }; "
	"exec \"$@\"";

struct PlistSpec {
	std::string                                     label;
	std::vector<std::string>                        program_args;
	std::vector<std::pair<std::string, std::string>> env_vars;
	std::string                                     working_dir;
	std::string                                     process_type = "Interactive";
	uint32_t                                        exit_timeout = 30u;
	std::string                                     log_path;
	std::string                                     launch_path;
};

/*
 * LaunchAgent PATH: custom Homebrew prefix, Cinder bin dir, and macrdna bin dir
 * come ahead of stock locations so agents resolve the same tools as the CLI.
 */
std::string launch_agent_path(const InstallPaths &paths)
{
	std::string out;
	auto add = [&out](const std::string &dir) {
		if (dir.empty())
			return;
		const std::string padded_out = ":" + out + ":";
		if (padded_out.find(":" + dir + ":") != std::string::npos)
			return;
		if (!out.empty())
			out += ':';
		out += dir;
	};
	if (const char *hb = std::getenv("HOMEBREW_PREFIX"); hb && hb[0] != '\0') {
		std::string prefix = hb;
		while (prefix.size() > 1u && prefix.back() == '/')
			prefix.pop_back();
		add(prefix + "/bin");
	}
	add("/opt/homebrew/bin");
	add("/usr/local/bin");
	add(paths.bin_dir);
	if (std::string mpfx = find_macrdna_prefix(); !mpfx.empty())
		add(mpfx + "/bin");
	add("/usr/bin");
	add("/bin");
	add("/usr/sbin");
	add("/sbin");
	return out;
}

std::string render_plist_xml(const PlistSpec &spec)
{
	std::ostringstream oss;
	oss << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
	    << "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
	       "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
	    << "<plist version=\"1.0\">\n"
	    << "<dict>\n"
	    << "\t<key>Label</key>\n"
	    << "\t<string>" << xml_escape(spec.label) << "</string>\n"
	    << "\t<key>ProgramArguments</key>\n"
	    << "\t<array>\n";
	for (const auto &arg : spec.program_args)
		oss << "\t\t<string>" << xml_escape(arg) << "</string>\n";
	oss << "\t</array>\n"
	    << "\t<key>EnvironmentVariables</key>\n"
	    << "\t<dict>\n"
	    << "\t\t<key>PATH</key>\n"
	    << "\t\t<string>" << xml_escape(spec.launch_path.empty() ? kSystemLaunchPath : spec.launch_path)
	    << "</string>\n";
	for (const auto &kv : spec.env_vars) {
		oss << "\t\t<key>" << xml_escape(kv.first) << "</key>\n"
		    << "\t\t<string>" << xml_escape(kv.second) << "</string>\n";
	}
	oss << "\t</dict>\n";
	if (!spec.working_dir.empty()) {
		oss << "\t<key>WorkingDirectory</key>\n"
		    << "\t<string>" << xml_escape(spec.working_dir) << "</string>\n";
	}
	oss << "\t<key>RunAtLoad</key>\n"
	    << "\t<true/>\n"
	    << "\t<key>KeepAlive</key>\n"
	    << "\t<true/>\n"
	    << "\t<key>ThrottleInterval</key>\n"
	    << "\t<integer>10</integer>\n"
	    << "\t<key>ExitTimeOut</key>\n"
	    << "\t<integer>" << spec.exit_timeout << "</integer>\n"
	    << "\t<key>ProcessType</key>\n"
	    << "\t<string>" << xml_escape(spec.process_type) << "</string>\n"
	    << "\t<key>StandardOutPath</key>\n"
	    << "\t<string>" << xml_escape(spec.log_path) << "</string>\n"
	    << "\t<key>StandardErrorPath</key>\n"
	    << "\t<string>" << xml_escape(spec.log_path) << "</string>\n"
	    << "</dict>\n"
	    << "</plist>\n";
	return oss.str();
}

/* True when `bin -c 'import sys'` exits 0 (rejects dangling shims and unlicensed stubs). */
bool python3_runs(const std::string &bin)
{
	const pid_t pid = ::fork();
	if (pid < 0)
		return false;
	if (pid == 0) {
		const int devnull = ::open("/dev/null", O_RDWR);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			::dup2(devnull, STDOUT_FILENO);
			::dup2(devnull, STDERR_FILENO);
			::close(devnull);
		}
		::execl(bin.c_str(), bin.c_str(), "-c", "import sys", static_cast<char *>(nullptr));
		_exit(127);
	}
	int status = 0;
	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return false;
	}
	return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

std::string find_python3_bin()
{
	std::vector<std::string> cands;
	if (const char *env = std::getenv("CINDER_PYTHON"); env && env[0] != '\0')
		cands.emplace_back(env);
	if (const char *hb = std::getenv("HOMEBREW_PREFIX"); hb && hb[0] != '\0') {
		std::string prefix = hb;
		while (prefix.size() > 1u && prefix.back() == '/')
			prefix.pop_back();
		cands.push_back(prefix + "/bin/python3");
	}
	cands.emplace_back("/opt/homebrew/bin/python3");
	cands.emplace_back("/usr/local/bin/python3");
	if (const char *path = std::getenv("PATH"); path && path[0] != '\0') {
		const std::string all = path;
		size_t pos = 0u;
		while (pos <= all.size()) {
			size_t end = all.find(':', pos);
			if (end == std::string::npos)
				end = all.size();
			if (end > pos && all[pos] == '/')
				cands.push_back(all.substr(pos, end - pos) + "/python3");
			pos = end + 1u;
		}
	}
	cands.emplace_back("/usr/bin/python3");

	std::string first_exec;
	for (const auto &cand : cands) {
		if (::access(cand.c_str(), X_OK) != 0)
			continue;
		if (first_exec.empty())
			first_exec = cand;
		if (python3_runs(cand))
			return cand;
	}
	return first_exec.empty() ? std::string("/usr/bin/python3") : first_exec;
}

std::string format_host_port(const std::string &host, uint16_t port)
{
	if (host.find(':') != std::string::npos && (host.empty() || host.front() != '['))
		return "[" + host + "]:" + std::to_string(port);
	return host + ":" + std::to_string(port);
}

std::string listen_to_client_url(const std::string &host, uint16_t port)
{
	std::string client_host = host;
	if (client_host.empty() || client_host == "0.0.0.0" || client_host == "::" || client_host == "[::]")
		client_host = "127.0.0.1";
	return "http://" + format_host_port(client_host, port);
}

bool parse_u32_range(const std::string &s, uint32_t lo, uint32_t hi, uint32_t &out)
{
	if (s.empty() || s[0] == '-' || s[0] == '+')
		return false;
	char *end = nullptr;
	errno = 0;
	unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || end == nullptr || *end != '\0')
		return false;
	if (v < lo || v > hi)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool file_exists(const std::string &path)
{
	struct stat st{};
	return !path.empty() && ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool path_exists(const std::string &path)
{
	struct stat st{};
	return !path.empty() && ::stat(path.c_str(), &st) == 0;
}

bool dir_exists(const std::string &path)
{
	struct stat st{};
	return !path.empty() && ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

int mkdir_p(const std::string &dir)
{
	if (dir.empty())
		return -EINVAL;
	if (dir_exists(dir))
		return 0;
	std::string cur;
	size_t pos = 0u;
	if (dir[0] == '/') {
		cur = "/";
		pos = 1u;
	}
	while (pos <= dir.size()) {
		size_t next = dir.find('/', pos);
		std::string part = (next == std::string::npos) ? dir.substr(pos) : dir.substr(pos, next - pos);
		if (!part.empty()) {
			if (!cur.empty() && cur.back() != '/')
				cur.push_back('/');
			cur += part;
			if (!dir_exists(cur)) {
				if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST)
					return -errno;
			}
		}
		if (next == std::string::npos)
			break;
		pos = next + 1u;
	}
	return 0;
}

std::string home_dir()
{
	if (const char *h = std::getenv("HOME"); h && h[0] != '\0')
		return std::string(h);
	return "/tmp";
}

std::string default_agents_dir()
{
	return home_dir() + "/Library/LaunchAgents";
}

std::string default_logs_dir()
{
	return home_dir() + "/Library/Logs/Cinder";
}

std::string plist_path_for(const std::string &agents_dir, const char *label)
{
	return agents_dir + "/" + label + ".plist";
}

int run_cmd_capture(const std::vector<std::string> &argv, std::string &out)
{
	out.clear();
	if (argv.empty())
		return -EINVAL;
	int pipefd[2] = {-1, -1};
	if (::pipe(pipefd) != 0)
		return -errno;

	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		::close(pipefd[0]);
		::close(pipefd[1]);
		return -e;
	}
	if (pid == 0) {
		::close(pipefd[0]);
		::dup2(pipefd[1], STDOUT_FILENO);
		::dup2(pipefd[1], STDERR_FILENO);
		::close(pipefd[1]);
		int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			::close(devnull);
		}
		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execvp(cargv[0], cargv.data());
		_exit(127);
	}

	::close(pipefd[1]);
	char buf[4096];
	while (true) {
		ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
		if (n > 0) {
			out.append(buf, static_cast<size_t>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}
	::close(pipefd[0]);

	int status = 0;
	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -errno;
	}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return 128;
}

std::string gui_domain()
{
	return "gui/" + std::to_string(static_cast<unsigned long>(::getuid()));
}

void bootout_label(const std::string &agents_dir, const char *label)
{
	const std::string dom = gui_domain();
	const std::string svc = dom + "/" + label;
	const std::string plist = plist_path_for(agents_dir, label);
	std::string ignored;
	run_cmd_capture({"/bin/launchctl", "bootout", svc}, ignored);
	if (file_exists(plist))
		run_cmd_capture({"/bin/launchctl", "bootout", dom, plist}, ignored);

	for (int i = 0; i < 60; ++i) {
		if (run_cmd_capture({"/bin/launchctl", "print", svc}, ignored) != 0)
			return;
		::usleep(500000);
	}
	std::fprintf(stderr, "cinder service: warning: %s still loaded after 30s\n", label);
}

void remove_label(const std::string &agents_dir, const char *label)
{
	bootout_label(agents_dir, label);
	const std::string plist = plist_path_for(agents_dir, label);
	if (file_exists(plist))
		::unlink(plist.c_str());
}

int bootstrap_label(const std::string &agents_dir, const char *label)
{
	const std::string plist = plist_path_for(agents_dir, label);
	if (!file_exists(plist))
		return 0;
	bootout_label(agents_dir, label);
	std::string out;
	int rc = run_cmd_capture({"/bin/launchctl", "bootstrap", gui_domain(), plist}, out);
	if (rc != 0) {
		std::fprintf(stderr, "cinder service: launchctl bootstrap %s failed (rc=%d): %s\n",
			     label, rc, out.c_str());
		return rc;
	}
	return 0;
}

int write_text_file(const std::string &path, const std::string &content)
{
	const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
	{
		std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
		if (!ofs.is_open())
			return -errno;
		ofs << content;
		ofs.flush();
		if (!ofs.good()) {
			::unlink(tmp.c_str());
			return -EIO;
		}
	}
	if (::rename(tmp.c_str(), path.c_str()) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		return -e;
	}
	return 0;
}

std::string extract_launchctl_field(const std::string &text, const std::string &key)
{
	const std::string needle = key + " = ";
	size_t pos = text.find(needle);
	if (pos == std::string::npos)
		return {};
	pos += needle.size();
	size_t end = text.find('\n', pos);
	std::string val = (end == std::string::npos) ? text.substr(pos) : text.substr(pos, end - pos);
	while (!val.empty() && (val.back() == ' ' || val.back() == '\t'))
		val.pop_back();
	return val;
}

void print_service_usage()
{
	std::printf(
		"Usage: cinder service <command> [options]\n"
		"\n"
		"Commands:\n"
		"  install    Write LaunchAgent plists and bootstrap Cinder server services\n"
		"  status     Show launchd service state and macrdnad GPU daemon status\n"
		"  logs       Show or tail LaunchAgent logs under ~/Library/Logs/Cinder\n"
		"  restart    Restart installed Cinder LaunchAgents\n"
		"  start      Start installed Cinder LaunchAgents\n"
		"  stop       Stop installed Cinder LaunchAgents\n"
		"  uninstall  Bootout and remove all Cinder LaunchAgent plists\n"
		"\n"
		"Install options:\n"
		"  --socket PATH              macrdnad Unix socket (default: $MACRDNA_SOCKET or /tmp/macrdnad.sock)\n"
		"  --server KIND              Model server: cinder-serve | none (default: cinder-serve)\n"
		"  --no-server                Do not install com.cinder.serve\n"
		"  --router                   Run multi-model router (`cinder serve --router`) instead of a single model\n"
		"  --router-config PATH       TOML config file for `cinder serve --router` (implies --router)\n"
		"  --model PATH               Model file/dir for cinder-serve\n"
		"  --mode MODE                Engine mode for cinder-serve (e.g. single-metal, layer-split)\n"
		"  --host ADDR                Listen host for cinder-serve (default: 127.0.0.1)\n"
		"  --port PORT                Listen port (default: 18080)\n"
		"  --dock-host URL            Enable com.cinder.dock-agent for Negent Dockr URL\n"
		"  --dock-fallback-host URL   Fallback Negent Dockr URL\n"
		"  --dock-volume PATH         Specific /Volumes/<name> mount to report\n"
		"  --dock-interval SEC        Dock telemetry interval in seconds (default: 2)\n"
		"  --no-dock                  Do not install com.cinder.dock-agent\n"
		"  -- [args...]               Extra flags forwarded to cinder-serve\n"
		"\n"
		"Note: the AMD GPU daemon LaunchAgent (com.macrdna.macrdnad) is managed by `macrdna service`.\n");
}

void print_logs_usage()
{
	std::printf("Usage:\n"
	            "  cinder logs [serve|dock-agent|all] [-n N] [-f|--follow]\n"
	            "  cinder logs --server <url> [--api-key <k>] [--model <id>] [--level <lvl>]\n"
	            "              [--component <c>] [--json] [-n N] [-f|--follow]\n\n"
	            "Live Server Options:\n"
	            "  --server <url>       Connect to a running cinder-serve or router "
	            "(http://... or unix:PATH)\n"
	            "  --api-key <key>      Bearer API key (defaults to $CINDER_API_KEY)\n"
	            "  --model <id>         Filter by model ID (router mode tails child logs "
	            "without waking)\n"
	            "  --level <lvl>        Minimum severity ceiling: error | warn | info | debug\n"
	            "  --component <name>   Filter by component (server, router, metal, hip, "
	            "scheduler, ...)\n"
	            "  --json               Emit raw JSONL log records\n"
	            "  -n, --lines <N>      Number of recent records to fetch (default: 80 local, "
	            "200 --server)\n"
	            "  -f, --follow         Stream live log events via SSE (/v1/logs/stream)\n");
}

volatile sig_atomic_t g_logs_sigint = 0;

void on_logs_sigint(int /*sig*/)
{
	g_logs_sigint = 1;
}

std::string url_encode_query(std::string_view s)
{
	static constexpr char kHex[] = "0123456789ABCDEF";
	std::string out;
	out.reserve(s.size());
	for (unsigned char c : s) {
		const bool unreserved = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
		                        (c >= '0' && c <= '9') || c == '-' || c == '_' ||
		                        c == '.' || c == '~';
		if (unreserved) {
			out.push_back(static_cast<char>(c));
		} else {
			out.push_back('%');
			out.push_back(kHex[(c >> 4) & 0xF]);
			out.push_back(kHex[c & 0xF]);
		}
	}
	return out;
}

std::string build_logs_query(uint32_t limit, const std::string &model, const std::string &level,
                             const std::string &component)
{
	std::string q = "?limit=" +
	                std::to_string(std::min<uint32_t>(std::max<uint32_t>(limit, 1u), 2000u));
	if (!level.empty())
		q += "&level=" + url_encode_query(level);
	if (!component.empty())
		q += "&component=" + url_encode_query(component);
	if (!model.empty())
		q += "&model=" + url_encode_query(model);
	return q;
}

} /* namespace */

std::string xml_escape(std::string_view s)
{
	std::string out;
	out.reserve(s.size());
	for (char c : s) {
		switch (c) {
		case '&':  out += "&amp;";  break;
		case '<':  out += "&lt;";   break;
		case '>':  out += "&gt;";   break;
		case '"':  out += "&quot;"; break;
		case '\'': out += "&apos;"; break;
		default:   out.push_back(c); break;
		}
	}
	return out;
}

bool path_is_external_volume(std::string_view path)
{
	return path == "/Volumes" || path.rfind("/Volumes/", 0u) == 0u;
}

int parse_service_install_args(const std::vector<std::string> &args,
			       ServiceInstallConfig &cfg,
			       std::string &err)
{
	err.clear();
	cfg.socket_path = default_socket_path();
	bool server_explicit = false;
	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		auto need_val = [&](const char *flag, std::string &dst) -> bool {
			if (i + 1u >= args.size()) {
				err = std::string(flag) + " requires a value";
				return false;
			}
			dst = args[++i];
			return true;
		};
		if (a == "--") {
			for (size_t j = i + 1u; j < args.size(); ++j)
				cfg.extra_server_args.push_back(args[j]);
			break;
		} else if (a == "--socket") {
			if (!need_val("--socket", cfg.socket_path)) return -EINVAL;
			if (cfg.socket_path.empty()) {
				err = "--socket requires a non-empty path";
				return -EINVAL;
			}
		} else if (a.rfind("--socket=", 0u) == 0u) {
			cfg.socket_path = a.substr(9u);
			if (cfg.socket_path.empty()) {
				err = "--socket requires a non-empty path";
				return -EINVAL;
			}
		} else if (a == "--server") {
			std::string v;
			if (!need_val("--server", v)) return -EINVAL;
			server_explicit = true;
			if (v == "cinder-serve" || v == "serve") {
				cfg.server_kind = ServiceServerKind::CinderServe;
			} else if (v == "none") {
				cfg.server_kind = ServiceServerKind::None;
			} else {
				err = "unknown --server value '" + v + "' (expected cinder-serve or none)";
				return -EINVAL;
			}
		} else if (a == "--no-server") {
			cfg.server_kind = ServiceServerKind::None;
			server_explicit = true;
		} else if (a == "--model") {
			if (!need_val("--model", cfg.model_path)) return -EINVAL;
			if (!server_explicit)
				cfg.server_kind = ServiceServerKind::CinderServe;
		} else if (a == "--router") {
			cfg.router_mode = true;
			if (!server_explicit)
				cfg.server_kind = ServiceServerKind::CinderServe;
		} else if (a == "--router-config") {
			if (!need_val("--router-config", cfg.router_config_path)) return -EINVAL;
			if (cfg.router_config_path.empty()) {
				err = "--router-config requires a non-empty path";
				return -EINVAL;
			}
			cfg.router_mode = true;
			if (!server_explicit)
				cfg.server_kind = ServiceServerKind::CinderServe;
		} else if (a.rfind("--router-config=", 0u) == 0u) {
			cfg.router_config_path = a.substr(16u);
			if (cfg.router_config_path.empty()) {
				err = "--router-config requires a non-empty path";
				return -EINVAL;
			}
			cfg.router_mode = true;
			if (!server_explicit)
				cfg.server_kind = ServiceServerKind::CinderServe;
		} else if (a == "--mode") {
			if (!need_val("--mode", cfg.serve_mode)) return -EINVAL;
		} else if (a == "--host") {
			if (!need_val("--host", cfg.listen_host)) return -EINVAL;
			cfg.host_explicit = true;
		} else if (a == "--port") {
			std::string v;
			if (!need_val("--port", v)) return -EINVAL;
			uint32_t port = 0u;
			if (!parse_u32_range(v, 1u, 65535u, port)) {
				err = "invalid --port value: " + v;
				return -EINVAL;
			}
			cfg.listen_port   = static_cast<uint16_t>(port);
			cfg.port_explicit = true;
		} else if (a == "--dock-host") {
			if (!need_val("--dock-host", cfg.dock_host)) return -EINVAL;
		} else if (a == "--dock-fallback-host") {
			if (!need_val("--dock-fallback-host", cfg.dock_fallback_host)) return -EINVAL;
		} else if (a == "--dock-volume") {
			if (!need_val("--dock-volume", cfg.dock_volume)) return -EINVAL;
		} else if (a == "--dock-interval") {
			std::string v;
			if (!need_val("--dock-interval", v)) return -EINVAL;
			if (!parse_u32_range(v, 1u, 3600u, cfg.dock_interval)) {
				err = "invalid --dock-interval value: " + v;
				return -EINVAL;
			}
		} else if (a == "--no-dock") {
			cfg.dock_host.clear();
		} else {
			err = "unknown option: " + a;
			return -EINVAL;
		}
	}

	if (cfg.router_mode && !cfg.model_path.empty()) {
		err = "--router and --model are mutually exclusive";
		return -EINVAL;
	}
	if (cfg.router_mode && !cfg.serve_mode.empty()) {
		err = "--mode cannot be combined with --router (configure per-model mode in router.toml or pass --auto-policy after --)";
		return -EINVAL;
	}
	if (cfg.router_mode && !cfg.dock_host.empty() && !cfg.port_explicit) {
		err = "--port is required when combining --router with --dock-host so dock-agent polls the router's listen port";
		return -EINVAL;
	}
	if (cfg.server_kind == ServiceServerKind::CinderServe && !cfg.router_mode && cfg.model_path.empty()) {
		err = "--model PATH or --router is required for --server cinder-serve (or pass --no-server with --dock-host)";
		return -EINVAL;
	}
	if (cfg.server_kind == ServiceServerKind::None && cfg.dock_host.empty()) {
		err = "nothing to install: specify --model PATH / --router for cinder-serve and/or --dock-host URL for dock-agent";
		return -EINVAL;
	}
	return 0;
}

std::string render_cinder_serve_plist(const InstallPaths &raw_paths,
				      const ServiceInstallConfig &cfg,
				      const std::string &logs_dir)
{
	const InstallPaths paths = resolve_stable_service_paths(raw_paths);
	PlistSpec spec;
	spec.label        = kLabelServe;
	spec.working_dir  = paths.root;
	spec.launch_path  = launch_agent_path(paths);
	spec.process_type = "Interactive";
	spec.exit_timeout = 30u;
	spec.log_path     = logs_dir + "/cinder-serve.log";
	spec.env_vars.emplace_back("MACRDNA_SOCKET", cfg.socket_path);
	if (const char *macrdna_home = std::getenv("MACRDNA_HOME"); macrdna_home && macrdna_home[0] != '\0')
		spec.env_vars.emplace_back("MACRDNA_HOME", macrdna_home);
	const std::string hip_lib = find_hip_library(paths);
	if (!hip_lib.empty())
		spec.env_vars.emplace_back("CINDER_HIP_LIB", hip_lib);
	const std::string hsaco = find_hsaco_file(paths);
	if (!hsaco.empty())
		spec.env_vars.emplace_back("CINDER_HSACO", hsaco);
	if (const char *scope_dir = std::getenv("CINDER_SCOPE_DIR"); scope_dir && scope_dir[0] != '\0')
		spec.env_vars.emplace_back("CINDER_SCOPE_DIR", scope_dir);

	if (cfg.router_mode) {
		std::string cinder_bin = paths.bin_dir.empty() ? paths.exe_path : (paths.bin_dir + "/cinder");
		spec.program_args = {cinder_bin, "serve", "--router"};
		if (!cfg.router_config_path.empty()) {
			spec.program_args.push_back("--router-config");
			spec.program_args.push_back(cfg.router_config_path);
		}
		if (cfg.host_explicit) {
			spec.program_args.push_back("--host");
			spec.program_args.push_back(cfg.listen_host);
		}
		if (cfg.port_explicit) {
			spec.program_args.push_back("--port");
			spec.program_args.push_back(std::to_string(cfg.listen_port));
		}
		for (const auto &extra : cfg.extra_server_args)
			spec.program_args.push_back(extra);
	} else {
		std::vector<std::string> serve_flags = {"--model", cfg.model_path};
		if (!cfg.serve_mode.empty()) {
			serve_flags.push_back("--mode");
			serve_flags.push_back(cfg.serve_mode);
		}
		serve_flags.push_back("--host");
		serve_flags.push_back(cfg.listen_host);
		serve_flags.push_back("--port");
		serve_flags.push_back(std::to_string(cfg.listen_port));
		for (const auto &extra : cfg.extra_server_args)
			serve_flags.push_back(extra);
		/* launchd (KeepAlive) restarts a server whose GPU watchdog tripped; the caller's own watchdog flags win. */
		bool watchdog_choice = false;
		for (size_t i = 0u; i < cfg.extra_server_args.size(); ++i) {
			const std::string &a = cfg.extra_server_args[i];
			if (a == "--gpu-watchdog-exit" || a == "--no-gpu-watchdog-exit" ||
			    (a == "--gpu-watchdog-sec" && i + 1u < cfg.extra_server_args.size() &&
			     cfg.extra_server_args[i + 1u] == "0"))
				watchdog_choice = true;
		}
		if (!watchdog_choice)
			serve_flags.push_back("--gpu-watchdog-exit");

		if (engine_args_require_hip(serve_flags)) {
			std::string stat_bin = find_macrdna_stat();
			if (stat_bin.empty())
				stat_bin = "macrdna-stat";
			spec.program_args = {
				"/bin/sh",
				"-c",
				kWaitAndExecScript,
				"cinder-serve-launch",
				stat_bin,
				cfg.socket_path,
				kLabelServe,
				find_libexec_binary(paths, "cinder-serve"),
			};
		} else {
			spec.program_args = {find_libexec_binary(paths, "cinder-serve")};
		}
		for (const auto &arg : serve_flags)
			spec.program_args.push_back(arg);
	}
	return render_plist_xml(spec);
}

std::string render_dock_agent_plist(const InstallPaths &raw_paths,
				    const ServiceInstallConfig &cfg,
				    const std::string &logs_dir)
{
	const InstallPaths paths = resolve_stable_service_paths(raw_paths);
	PlistSpec spec;
	spec.label        = kLabelDockAgent;
	spec.working_dir  = paths.root;
	spec.launch_path  = launch_agent_path(paths);
	spec.process_type = "Background";
	spec.exit_timeout = 10u;
	spec.log_path     = logs_dir + "/dock-agent.log";
	spec.env_vars.emplace_back("PYTHONUNBUFFERED", "1");
	spec.env_vars.emplace_back("MACRDNA_SOCKET", cfg.socket_path);
	if (const char *macrdna_home = std::getenv("MACRDNA_HOME"); macrdna_home && macrdna_home[0] != '\0')
		spec.env_vars.emplace_back("MACRDNA_HOME", macrdna_home);
	std::string server_url;
	if (cfg.server_kind != ServiceServerKind::None)
		server_url = listen_to_client_url(cfg.listen_host, cfg.listen_port);

	std::string stat_bin = find_macrdna_stat();
	if (stat_bin.empty())
		stat_bin = "macrdna-stat";

	spec.program_args = {
		find_python3_bin(),
		find_libexec_binary(paths, "cinder_dock_agent.py"),
		"--host", cfg.dock_host,
	};
	if (!cfg.dock_fallback_host.empty()) {
		spec.program_args.push_back("--fallback-host");
		spec.program_args.push_back(cfg.dock_fallback_host);
	}
	if (!cfg.dock_volume.empty()) {
		spec.program_args.push_back("--volume");
		spec.program_args.push_back(cfg.dock_volume);
	}
	spec.program_args.push_back("--socket");
	spec.program_args.push_back(cfg.socket_path);
	spec.program_args.push_back("--macrdna-stat");
	spec.program_args.push_back(stat_bin);
	spec.program_args.push_back("--loom-url");
	spec.program_args.push_back(server_url);
	spec.program_args.push_back("--interval");
	spec.program_args.push_back(std::to_string(cfg.dock_interval));

	return render_plist_xml(spec);
}

int run_logs_server(const std::string &server_url, const std::string &api_key,
                    const std::string &model, const std::string &level,
                    const std::string &component, bool json_output, uint32_t limit, bool follow,
                    FILE *out_stream, const volatile sig_atomic_t *cancel_flag)
{
	if (!out_stream)
		out_stream = stdout;

	std::string base;
	std::string err;
	if (cinder::normalize_http_base_url(server_url, base, &err) != 0) {
		std::fprintf(stderr, "cinder logs: invalid --server '%s': %s\n", server_url.c_str(),
		             err.c_str());
		return 2;
	}

	HttpRequestOptions opts;
	opts.bearer_token = api_key;
	if (opts.bearer_token.empty()) {
		if (const char *env_k = std::getenv("CINDER_API_KEY"); env_k && env_k[0] != '\0')
			opts.bearer_token = env_k;
	}
	opts.cancel_flag = cancel_flag;

	const std::string query = build_logs_query(limit, model, level, component);

	auto emit_line = [&](std::string_view json_line) {
		if (json_output) {
			std::fwrite(json_line.data(), 1u, json_line.size(), out_stream);
			std::fputc('\n', out_stream);
		} else {
			log::LogRecord rec;
			if (log::parse_record_json(json_line, rec)) {
				const std::string text = log::format_record_text(rec);
				std::fwrite(text.data(), 1u, text.size(), out_stream);
				std::fputc('\n', out_stream);
			} else {
				std::fwrite(json_line.data(), 1u, json_line.size(), out_stream);
				std::fputc('\n', out_stream);
			}
		}
	};

	if (!follow) {
		opts.timeout_ms = 15000;
		HttpResponse resp;
		const int rc = http_get(base + "/v1/logs" + query, opts, resp, &err);
		if (rc != 0) {
			std::fprintf(stderr, "cinder logs: request failed: %s\n", err.c_str());
			return 1;
		}
		if (resp.status < 200 || resp.status >= 300) {
			std::fprintf(stderr, "cinder logs: HTTP %d: %s\n", resp.status,
			             resp.body.c_str());
			return 1;
		}
		JsonValue root;
		if (json_parse(resp.body, root) != 0 || !root.is_object()) {
			std::fprintf(stderr, "cinder logs: invalid JSON response from server\n");
			return 1;
		}
		const JsonValue *recs = root.find("records");
		if (recs && recs->is_array()) {
			for (const JsonValue &item : recs->as_array())
				emit_line(json_stringify(item));
		}
		std::fflush(out_stream);
		return 0;
	}

	opts.inactivity_timeout = true;
	opts.timeout_ms = 30000;
	opts.max_sse_event_bytes = 8u * 1024u * 1024u;
	int status = 0;
	const int rc = http_get_sse(
		base + "/v1/logs/stream" + query, opts, status,
		[&](const http::SseEvent &ev) -> bool {
			if (!ev.data.empty()) {
				emit_line(ev.data);
				std::fflush(out_stream);
			}
			return true;
		},
		&err);
	if (rc == -ECANCELED)
		return 0;
	if (rc != 0) {
		std::fprintf(stderr, "cinder logs: stream failed: %s\n", err.c_str());
		return 1;
	}
	return 0;
}

int cmd_logs(const InstallPaths & /*paths*/, const std::vector<std::string> &args)
{
	std::string target = "all";
	uint32_t lines = 80u;
	bool lines_set = false;
	bool follow = false;
	std::string server_url;
	std::string api_key;
	std::string model;
	std::string level;
	std::string component;
	bool json_output = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		auto need_val = [&](const char *flag, std::string &dst) -> bool {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder logs: %s requires a value\n", flag);
				return false;
			}
			dst = args[++i];
			return true;
		};
		if (a == "-h" || a == "--help") {
			print_logs_usage();
			return 0;
		} else if (a == "-f" || a == "--follow") {
			follow = true;
		} else if (a == "--json") {
			json_output = true;
		} else if (a == "--server") {
			if (!need_val("--server", server_url))
				return 2;
		} else if (a.rfind("--server=", 0u) == 0u) {
			server_url = a.substr(9u);
		} else if (a == "--api-key") {
			if (!need_val("--api-key", api_key))
				return 2;
		} else if (a.rfind("--api-key=", 0u) == 0u) {
			api_key = a.substr(10u);
		} else if (a == "--model") {
			if (!need_val("--model", model))
				return 2;
		} else if (a.rfind("--model=", 0u) == 0u) {
			model = a.substr(8u);
		} else if (a == "--level") {
			if (!need_val("--level", level))
				return 2;
		} else if (a.rfind("--level=", 0u) == 0u) {
			level = a.substr(8u);
		} else if (a == "--component") {
			if (!need_val("--component", component))
				return 2;
		} else if (a.rfind("--component=", 0u) == 0u) {
			component = a.substr(12u);
		} else if (a == "-n" || a == "--lines") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder logs: %s requires a value\n", a.c_str());
				return 2;
			}
			if (!parse_u32_range(args[++i], 1u, 100000u, lines)) {
				std::fprintf(stderr, "cinder logs: invalid line count '%s'\n", args[i].c_str());
				return 2;
			}
			lines_set = true;
		} else if (!a.empty() && a[0] != '-') {
			target = a;
		} else {
			std::fprintf(stderr, "cinder logs: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}

	if (!level.empty()) {
		log::LogLevel parsed_lvl = log::LogLevel::Info;
		if (!log::parse_log_level(level, parsed_lvl)) {
			std::fprintf(stderr,
			             "cinder logs: invalid --level '%s' (expected "
			             "error|warn|info|debug)\n",
			             level.c_str());
			return 2;
		}
	}

	if (!server_url.empty()) {
		g_logs_sigint = 0;
		struct sigaction sa{};
		struct sigaction prev{};
		sa.sa_handler = on_logs_sigint;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0;
		(void)::sigaction(SIGINT, &sa, &prev);
		const int rc =
			run_logs_server(server_url, api_key, model, level, component, json_output,
		                        lines_set ? lines : 200u, follow, stdout, &g_logs_sigint);
		(void)::sigaction(SIGINT, &prev, nullptr);
		return rc;
	}

	if (!api_key.empty() || !model.empty() || !level.empty() || !component.empty() ||
	    json_output) {
		std::fprintf(stderr, "cinder logs: --api-key, --model, --level, --component, and "
		                     "--json require --server <url>\n");
		return 2;
	}

	const std::string logs_dir = default_logs_dir();
	std::vector<std::string> files;
	if (target == "all") {
		for (const char *name : {"cinder-serve.log", "dock-agent.log"}) {
			std::string p = logs_dir + "/" + name;
			if (file_exists(p))
				files.push_back(std::move(p));
		}
	} else if (target == "serve" || target == "cinder-serve") {
		files.push_back(logs_dir + "/cinder-serve.log");
	} else if (target == "dock" || target == "dock-agent") {
		files.push_back(logs_dir + "/dock-agent.log");
	} else {
		std::fprintf(stderr, "cinder logs: unknown service '%s' (expected serve|dock-agent|all)\n",
			     target.c_str());
		return 2;
	}

	std::vector<std::string> existing;
	for (const auto &f : files) {
		if (file_exists(f))
			existing.push_back(f);
	}
	if (existing.empty()) {
		std::fprintf(stderr, "cinder logs: no log files found in %s\n", logs_dir.c_str());
		return 1;
	}

	std::vector<std::string> tail_args;
	tail_args.push_back("/usr/bin/tail");
	tail_args.push_back("-n");
	tail_args.push_back(std::to_string(lines));
	if (follow)
		tail_args.push_back("-f");
	for (const auto &f : existing)
		tail_args.push_back(f);

	std::vector<char *> cargv;
	cargv.reserve(tail_args.size() + 1u);
	for (const auto &s : tail_args)
		cargv.push_back(const_cast<char *>(s.c_str()));
	cargv.push_back(nullptr);

	::execv("/usr/bin/tail", cargv.data());
	std::fprintf(stderr, "cinder logs: execv(/usr/bin/tail) failed: %s\n", std::strerror(errno));
	return 127;
}

int cmd_service(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty() || args[0] == "-h" || args[0] == "--help") {
		print_service_usage();
		return 0;
	}

	const std::string &sub = args[0];
	std::vector<std::string> rest(args.begin() + 1, args.end());

	if (sub == "logs")
		return cmd_logs(paths, rest);

	const std::string agents_dir = default_agents_dir();
	const std::string logs_dir   = default_logs_dir();
	const char *const kServicesUp[]   = {kLabelServe, kLabelDockAgent};
	const char *const kServicesDown[] = {kLabelDockAgent, kLabelServe};

	if (sub == "install") {
		for (const auto &a : rest) {
			if (a == "-h" || a == "--help") {
				print_service_usage();
				return 0;
			}
			if (a == "--")
				break;
		}
		ServiceInstallConfig cfg;
		std::string err;
		if (parse_service_install_args(rest, cfg, err) != 0) {
			std::fprintf(stderr, "cinder service install: %s\n", err.c_str());
			return 2;
		}
		if (cfg.server_kind == ServiceServerKind::CinderServe) {
			const std::string serve_bin = find_libexec_binary(paths, "cinder-serve");
			if (!file_exists(serve_bin)) {
				std::fprintf(stderr, "cinder service install: cinder-serve not found at %s\n",
					     serve_bin.c_str());
				return 1;
			}
			if (cfg.router_mode) {
				if (!cfg.router_config_path.empty()) {
					if (!path_exists(cfg.router_config_path)) {
						std::fprintf(stderr, "cinder service install: --router-config path not found: %s\n",
							     cfg.router_config_path.c_str());
						return 1;
					}
					if (path_is_external_volume(cfg.router_config_path)) {
						std::fprintf(stderr,
							     "cinder service install: warning: router config resides on external volume (%s); "
							     "macOS TCC may block LaunchAgent reads until Full Disk Access is granted.\n",
							     cfg.router_config_path.c_str());
					}
				}
			} else {
				if (!path_exists(cfg.model_path)) {
					std::fprintf(stderr, "cinder service install: --model path not found: %s\n",
						     cfg.model_path.c_str());
					return 1;
				}
				if (path_is_external_volume(cfg.model_path)) {
					std::fprintf(stderr,
						     "cinder service install: warning: model resides on external volume (%s); "
						     "macOS TCC may block LaunchAgent reads until Full Disk Access is granted.\n",
						     cfg.model_path.c_str());
				}
			}
		}
		if (!cfg.dock_host.empty()) {
			const std::string dock_py = find_libexec_binary(paths, "cinder_dock_agent.py");
			if (!file_exists(dock_py)) {
				std::fprintf(stderr, "cinder service install: cinder_dock_agent.py not found at %s\n",
					     dock_py.c_str());
				return 1;
			}
		}

		if (int rc = mkdir_p(agents_dir); rc != 0) {
			std::fprintf(stderr, "cinder service install: cannot create %s: %s\n",
				     agents_dir.c_str(), std::strerror(-rc));
			return 1;
		}
		if (int rc = mkdir_p(logs_dir); rc != 0) {
			std::fprintf(stderr, "cinder service install: cannot create %s: %s\n",
				     logs_dir.c_str(), std::strerror(-rc));
			return 1;
		}

		if (cfg.server_kind == ServiceServerKind::CinderServe) {
			const std::string p = plist_path_for(agents_dir, kLabelServe);
			if (int rc = write_text_file(p, render_cinder_serve_plist(paths, cfg, logs_dir)); rc != 0) {
				std::fprintf(stderr, "cinder service install: failed to write %s: %s\n",
					     p.c_str(), std::strerror(-rc));
				return 1;
			}
			std::printf("Wrote %s\n", p.c_str());
			if (bootstrap_label(agents_dir, kLabelServe) != 0)
				return 1;
		} else {
			remove_label(agents_dir, kLabelServe);
		}

		if (!cfg.dock_host.empty()) {
			const std::string p = plist_path_for(agents_dir, kLabelDockAgent);
			if (int rc = write_text_file(p, render_dock_agent_plist(paths, cfg, logs_dir)); rc != 0) {
				std::fprintf(stderr, "cinder service install: failed to write %s: %s\n",
					     p.c_str(), std::strerror(-rc));
				return 1;
			}
			std::printf("Wrote %s\n", p.c_str());
			if (bootstrap_label(agents_dir, kLabelDockAgent) != 0)
				return 1;
		} else {
			remove_label(agents_dir, kLabelDockAgent);
		}
		return 0;
	}

	if (sub == "uninstall") {
		for (const char *lbl : kServicesDown) {
			remove_label(agents_dir, lbl);
			std::printf("Removed %s\n", lbl);
		}
		return 0;
	}

	if (sub == "start") {
		for (const char *lbl : kServicesUp) {
			if (file_exists(plist_path_for(agents_dir, lbl))) {
				if (bootstrap_label(agents_dir, lbl) != 0)
					return 1;
				std::printf("Started %s\n", lbl);
			}
		}
		return 0;
	}

	if (sub == "stop") {
		for (const char *lbl : kServicesDown) {
			bootout_label(agents_dir, lbl);
			std::printf("Stopped %s\n", lbl);
		}
		return 0;
	}

	if (sub == "restart") {
		for (const char *lbl : kServicesDown)
			bootout_label(agents_dir, lbl);
		::sleep(1);
		for (const char *lbl : kServicesUp) {
			if (file_exists(plist_path_for(agents_dir, lbl))) {
				if (bootstrap_label(agents_dir, lbl) != 0)
					return 1;
				std::printf("Restarted %s\n", lbl);
			}
		}
		return 0;
	}

	if (sub == "status") {
		std::string sock = default_socket_path();
		for (size_t i = 0u; i < rest.size(); ++i) {
			const std::string &a = rest[i];
			if (a == "--socket") {
				if (i + 1u >= rest.size() || rest[i + 1u].empty()) {
					std::fprintf(stderr, "cinder service status: --socket requires a non-empty path\n");
					return 2;
				}
				sock = rest[++i];
			} else if (a.rfind("--socket=", 0u) == 0u) {
				sock = a.substr(9u);
				if (sock.empty()) {
					std::fprintf(stderr, "cinder service status: --socket requires a non-empty path\n");
					return 2;
				}
			} else if (a == "-h" || a == "--help") {
				std::printf("Usage: cinder service status [--socket PATH]\n");
				return 0;
			} else {
				std::fprintf(stderr, "cinder service status: unknown option '%s'\n", a.c_str());
				return 2;
			}
		}
		std::printf("=== launchd services ===\n");
		const std::string dom = gui_domain();
		for (const char *lbl : kServicesUp) {
			std::string out;
			if (run_cmd_capture({"/bin/launchctl", "print", dom + "/" + lbl}, out) == 0) {
				std::string state = extract_launchctl_field(out, "state");
				std::string pid   = extract_launchctl_field(out, "pid");
				std::printf("  %-24s state=%-10s pid=%s\n",
					    lbl,
					    state.empty() ? "unknown" : state.c_str(),
					    pid.empty() ? "-" : pid.c_str());
			} else if (file_exists(plist_path_for(agents_dir, lbl))) {
				std::printf("  %-24s installed (stopped)\n", lbl);
			} else {
				std::printf("  %-24s not installed\n", lbl);
			}
		}

		std::printf("=== macrdnad (%s) ===\n", sock.c_str());
		DaemonTelemetry resp{};
		int rc = probe_macrdnad(sock, &resp);
		if (rc == 0) {
			double vram_used_gib  = static_cast<double>(resp.vram_used_bytes) / (1024.0 * 1024.0 * 1024.0);
			double vram_total_gib = static_cast<double>(resp.vram_total_bytes) / (1024.0 * 1024.0 * 1024.0);
			std::printf("  online  VRAM=%.2f/%.2f GiB  clients=%u\n",
				    vram_used_gib, vram_total_gib, resp.active_clients);
		} else {
			std::printf("  offline (%s)\n", std::strerror(-rc));
		}
		return 0;
	}

	std::fprintf(stderr, "cinder service: unknown subcommand '%s'\nRun 'cinder service --help' for usage.\n",
		     sub.c_str());
	return 2;
}

bool is_managed_service_loaded(const std::string &label)
{
	if (label.empty())
		return false;
	std::string ignored;
	return run_cmd_capture({"/bin/launchctl", "print", gui_domain() + "/" + label}, ignored) == 0;
}

std::vector<std::string> list_running_managed_servers()
{
	std::vector<std::string> out;
	if (is_managed_service_loaded(kLabelServe))
		out.emplace_back(kLabelServe);
	return out;
}

int stop_managed_service(const std::string &label)
{
	if (label.empty())
		return -EINVAL;
	bootout_label(default_agents_dir(), label.c_str());
	return is_managed_service_loaded(label) ? -ETIMEDOUT : 0;
}

int start_managed_service(const std::string &label)
{
	if (label.empty())
		return -EINVAL;
	const std::string agents_dir = default_agents_dir();
	const std::string plist = plist_path_for(agents_dir, label.c_str());
	if (!file_exists(plist))
		return -ENOENT;
	return bootstrap_label(agents_dir, label.c_str());
}

} /* namespace cinder::cli */
