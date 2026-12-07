/*
 * Cinder CLI: src/cli/cinder_service.cpp
 */

#include "cli/cinder_service.h"
#include "cli/cinder_daemon_check.h"

#include <cerrno>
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

constexpr const char *kLabelCinderd   = "com.cinder.cinderd";
constexpr const char *kLabelServe     = "com.cinder.serve";
constexpr const char *kLabelLoomServe = "com.cinder.loom-serve";
constexpr const char *kLabelDockAgent = "com.cinder.dock-agent";

constexpr const char *kSystemLaunchPath =
	"/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin";

constexpr const char *kWaitAndExecScript =
	"cinder=\"$1\"; sock=\"$2\"; label=\"$3\"; shift 3; "
	"i=0; "
	"while [ \"$i\" -lt 120 ]; do "
	"\"$cinder\" status --socket \"$sock\" >/dev/null 2>&1 && break; "
	"i=$((i + 1)); sleep 0.5; "
	"done; "
	"\"$cinder\" status --socket \"$sock\" >/dev/null 2>&1 || "
	"{ echo \"$label: timed out waiting for cinderd on $sock\" >&2; exit 1; }; "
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
 * LaunchAgent PATH: a custom Homebrew prefix and the Cinder bin dir come
 * ahead of the stock locations so the agent resolves the same tools as the CLI.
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

std::string cinder_cli_binary_path(const InstallPaths &paths)
{
	if (!paths.bin_dir.empty())
		return paths.bin_dir + "/cinder";
	if (!paths.exe_path.empty())
		return paths.exe_path;
	return "cinder";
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

/*
 * python3 for the dock agent: $CINDER_PYTHON, then Homebrew, then PATH, then
 * /usr/bin. Returns the first candidate that executes, else the first
 * executable one, else /usr/bin/python3.
 */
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

bool parse_listen_addr(const std::string &addr, std::string &host_out, uint16_t &port_out)
{
	if (addr.empty())
		return false;
	std::string host;
	std::string port_str;
	if (addr.front() == '[') {
		size_t rb = addr.find(']');
		if (rb == std::string::npos || rb + 2u > addr.size() || addr[rb + 1u] != ':')
			return false;
		host = addr.substr(0u, rb + 1u);
		port_str = addr.substr(rb + 2u);
	} else {
		size_t colon = addr.rfind(':');
		if (colon == std::string::npos)
			return false;
		host = addr.substr(0u, colon);
		port_str = addr.substr(colon + 1u);
		if (host.empty())
			host = "0.0.0.0";
	}
	uint32_t p = 0u;
	if (!parse_u32_range(port_str, 1u, 65535u, p))
		return false;
	host_out = host;
	port_out = static_cast<uint16_t>(p);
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
	size_t end = text.find_first_of("\r\n", pos);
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
		"  install    Write LaunchAgent plists and bootstrap services\n"
		"  status     Show launchd service state and cinderd GPU status\n"
		"  logs       Show or tail LaunchAgent logs under ~/Library/Logs/Cinder\n"
		"  restart    Restart installed Cinder LaunchAgents\n"
		"  start      Start installed Cinder LaunchAgents\n"
		"  stop       Stop installed Cinder LaunchAgents\n"
		"  uninstall  Bootout and remove all Cinder LaunchAgent plists\n"
		"\n"
		"Install options:\n"
		"  --socket PATH              cinderd Unix socket (default: /tmp/cinderd.sock)\n"
		"  --slabs N                  Initial DART slabs (default: 8)\n"
		"  --max-slabs M              Max dynamic DART slabs (default: 16)\n"
		"  --slab-mib S               Slab size in MiB (default: 64)\n"
		"  --power-limit W            GPU power limit in watts for cinderd (1-2000)\n"
		"  --no-overdrive             Do not enable GPU overdrive in cinderd\n"
		"  --server KIND              Model server: cinder-serve | loom-serve | none\n"
		"  --no-server                Install cinderd without a model server\n"
		"  --model PATH               Model file/dir for cinder-serve or loom-serve\n"
		"  --mode MODE                Engine mode for cinder-serve (e.g. layer-split)\n"
		"  --host ADDR                Listen host for cinder-serve (default: 127.0.0.1)\n"
		"  --port PORT                Listen port (default: 18080)\n"
		"  --preset NAME              loom-serve preset (default: chat-r9700)\n"
		"  --listen HOST:PORT         Listen host:port for loom-serve\n"
		"  --dock-host URL            Enable com.cinder.dock-agent for Negent Dockr URL\n"
		"  --dock-fallback-host URL   Fallback Negent Dockr URL\n"
		"  --dock-volume PATH         Specific /Volumes/<name> mount to report\n"
		"  --dock-interval SEC        Dock telemetry interval in seconds (default: 2)\n"
		"  --no-dock                  Do not install com.cinder.dock-agent\n"
		"  -- [args...]               Extra flags forwarded to the model server\n");
}

void print_logs_usage()
{
	std::printf(
		"Usage: cinder logs [cinderd|serve|loom-serve|dock-agent|all] [-n N] [-f|--follow]\n");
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
		} else if (a == "--slabs") {
			std::string v;
			if (!need_val("--slabs", v)) return -EINVAL;
			if (!parse_u32_range(v, 1u, 64u, cfg.slabs)) {
				err = "invalid --slabs value: " + v;
				return -EINVAL;
			}
		} else if (a == "--max-slabs") {
			std::string v;
			if (!need_val("--max-slabs", v)) return -EINVAL;
			if (!parse_u32_range(v, 1u, 64u, cfg.max_slabs)) {
				err = "invalid --max-slabs value: " + v;
				return -EINVAL;
			}
		} else if (a == "--power-limit") {
			std::string v;
			if (!need_val("--power-limit", v)) return -EINVAL;
			if (!parse_u32_range(v, 1u, 2000u, cfg.power_limit_w)) {
				err = "invalid --power-limit value: " + v;
				return -EINVAL;
			}
		} else if (a == "--no-overdrive") {
			cfg.no_overdrive = true;
		} else if (a == "--slab-mib") {
			std::string v;
			if (!need_val("--slab-mib", v)) return -EINVAL;
			if (!parse_u32_range(v, 1u, 512u, cfg.slab_mib)) {
				err = "invalid --slab-mib value: " + v;
				return -EINVAL;
			}
		} else if (a == "--server") {
			std::string v;
			if (!need_val("--server", v)) return -EINVAL;
			server_explicit = true;
			if (v == "cinder-serve" || v == "serve") {
				cfg.server_kind = ServiceServerKind::CinderServe;
			} else if (v == "loom-serve" || v == "loom") {
				cfg.server_kind = ServiceServerKind::LoomServe;
			} else if (v == "none") {
				cfg.server_kind = ServiceServerKind::None;
			} else {
				err = "unknown --server value '" + v + "' (expected cinder-serve, loom-serve, or none)";
				return -EINVAL;
			}
		} else if (a == "--no-server") {
			server_explicit = true;
			cfg.server_kind = ServiceServerKind::None;
		} else if (a == "--model") {
			if (!need_val("--model", cfg.model_path)) return -EINVAL;
		} else if (a == "--mode") {
			if (!need_val("--mode", cfg.serve_mode)) return -EINVAL;
		} else if (a == "--host") {
			if (!need_val("--host", cfg.listen_host)) return -EINVAL;
		} else if (a == "--port") {
			std::string v;
			if (!need_val("--port", v)) return -EINVAL;
			uint32_t p = 0u;
			if (!parse_u32_range(v, 1u, 65535u, p)) {
				err = "invalid --port value: " + v;
				return -EINVAL;
			}
			cfg.listen_port = static_cast<uint16_t>(p);
		} else if (a == "--preset") {
			if (!need_val("--preset", cfg.loom_preset)) return -EINVAL;
		} else if (a == "--listen") {
			std::string v;
			if (!need_val("--listen", v)) return -EINVAL;
			if (!parse_listen_addr(v, cfg.listen_host, cfg.listen_port)) {
				err = "invalid --listen address '" + v + "' (expected HOST:PORT)";
				return -EINVAL;
			}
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

	if (!server_explicit && !cfg.model_path.empty())
		cfg.server_kind = ServiceServerKind::CinderServe;

	if (cfg.max_slabs < cfg.slabs) {
		err = "--max-slabs must be >= --slabs";
		return -EINVAL;
	}
	if (cfg.server_kind != ServiceServerKind::None && cfg.model_path.empty()) {
		err = "--model PATH is required when a model server is enabled (or pass --no-server)";
		return -EINVAL;
	}
	return 0;
}

std::string render_cinderd_plist(const InstallPaths &raw_paths,
				 const ServiceInstallConfig &cfg,
				 const std::string &logs_dir)
{
	const InstallPaths paths = resolve_stable_service_paths(raw_paths);
	PlistSpec spec;
	spec.label        = kLabelCinderd;
	spec.working_dir  = paths.root;
	spec.launch_path  = launch_agent_path(paths);
	spec.process_type = "Interactive";
	spec.exit_timeout = 30u;
	spec.log_path     = logs_dir + "/cinderd.log";
	spec.program_args = {
		find_libexec_binary(paths, "cinderd"),
		"--socket",    cfg.socket_path,
		"--slabs",     std::to_string(cfg.slabs),
		"--max-slabs", std::to_string(cfg.max_slabs),
		"--slab-mib",  std::to_string(cfg.slab_mib),
	};
	if (cfg.power_limit_w > 0u) {
		spec.program_args.push_back("--power-limit");
		spec.program_args.push_back(std::to_string(cfg.power_limit_w));
	}
	if (cfg.no_overdrive)
		spec.program_args.push_back("--no-overdrive");
	for (const char *name : {"CINDER_TINYGPU_APP", "CINDER_FIRMWARE_DIR", "CINDER_POWER_CONFIG", "XDG_CONFIG_HOME"}) {
		if (const char *val = std::getenv(name); val && val[0] != '\0')
			spec.env_vars.emplace_back(name, val);
	}
	return render_plist_xml(spec);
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
	spec.env_vars.emplace_back("CINDER_SOCKET", cfg.socket_path);
	const std::string hip_lib = find_hip_library(paths);
	if (!hip_lib.empty())
		spec.env_vars.emplace_back("CINDER_HIP_LIB", hip_lib);
	const std::string hsaco = find_hsaco_file(paths);
	if (!hsaco.empty())
		spec.env_vars.emplace_back("CINDER_HSACO", hsaco);
	if (const char *scope_dir = std::getenv("CINDER_SCOPE_DIR"); scope_dir && scope_dir[0] != '\0')
		spec.env_vars.emplace_back("CINDER_SCOPE_DIR", scope_dir);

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

	if (engine_args_require_hip(serve_flags)) {
		spec.program_args = {
			"/bin/sh",
			"-c",
			kWaitAndExecScript,
			"cinder-serve-launch",
			cinder_cli_binary_path(paths),
			cfg.socket_path,
			kLabelServe,
			find_libexec_binary(paths, "cinder-serve"),
		};
	} else {
		spec.program_args = {find_libexec_binary(paths, "cinder-serve")};
	}
	for (const auto &arg : serve_flags)
		spec.program_args.push_back(arg);

	return render_plist_xml(spec);
}

std::string render_loom_serve_plist(const InstallPaths &raw_paths,
				    const ServiceInstallConfig &cfg,
				    const std::string &logs_dir)
{
	const InstallPaths paths = resolve_stable_service_paths(raw_paths);
	PlistSpec spec;
	spec.label        = kLabelLoomServe;
	spec.working_dir  = paths.root;
	spec.launch_path  = launch_agent_path(paths);
	spec.process_type = "Interactive";
	spec.exit_timeout = 30u;
	spec.log_path     = logs_dir + "/loom-serve.log";
	spec.env_vars.emplace_back("CINDER_SOCKET", cfg.socket_path);

	spec.program_args = {
		"/bin/sh",
		"-c",
		kWaitAndExecScript,
		"loom-serve-launch",
		cinder_cli_binary_path(paths),
		cfg.socket_path,
		kLabelLoomServe,
		find_libexec_binary(paths, "loom-serve"),
		"--model=" + cfg.model_path,
		"--preset=" + cfg.loom_preset,
		"--device=amdgpu://?completion_spin_ns=4294967295",
		"--pool_backing=fixed",
		"--listen=" + format_host_port(cfg.listen_host, cfg.listen_port),
	};
	for (const auto &extra : cfg.extra_server_args)
		spec.program_args.push_back(extra);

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

	std::string server_url;
	if (cfg.server_kind != ServiceServerKind::None)
		server_url = listen_to_client_url(cfg.listen_host, cfg.listen_port);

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
	spec.program_args.push_back("--cinder-stat");
	spec.program_args.push_back(find_libexec_binary(paths, "cinder-stat"));
	spec.program_args.push_back("--loom-url");
	spec.program_args.push_back(server_url);
	spec.program_args.push_back("--interval");
	spec.program_args.push_back(std::to_string(cfg.dock_interval));

	return render_plist_xml(spec);
}

int cmd_logs(const InstallPaths & /*paths*/, const std::vector<std::string> &args)
{
	std::string target = "all";
	uint32_t lines = 80u;
	bool follow = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_logs_usage();
			return 0;
		} else if (a == "-f" || a == "--follow") {
			follow = true;
		} else if (a == "-n" || a == "--lines") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder logs: %s requires a value\n", a.c_str());
				return 2;
			}
			if (!parse_u32_range(args[++i], 1u, 100000u, lines)) {
				std::fprintf(stderr, "cinder logs: invalid line count '%s'\n", args[i].c_str());
				return 2;
			}
		} else if (!a.empty() && a[0] != '-') {
			target = a;
		} else {
			std::fprintf(stderr, "cinder logs: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}

	const std::string logs_dir = default_logs_dir();
	std::vector<std::string> files;
	if (target == "all") {
		for (const char *name : {"cinderd.log", "cinder-serve.log", "loom-serve.log", "dock-agent.log"}) {
			std::string p = logs_dir + "/" + name;
			if (file_exists(p))
				files.push_back(std::move(p));
		}
	} else if (target == "cinderd") {
		files.push_back(logs_dir + "/cinderd.log");
	} else if (target == "serve" || target == "cinder-serve") {
		files.push_back(logs_dir + "/cinder-serve.log");
	} else if (target == "loom" || target == "loom-serve") {
		files.push_back(logs_dir + "/loom-serve.log");
	} else if (target == "dock" || target == "dock-agent") {
		files.push_back(logs_dir + "/dock-agent.log");
	} else {
		std::fprintf(stderr, "cinder logs: unknown service '%s' (expected cinderd|serve|loom-serve|dock-agent|all)\n",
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
	const char *const kServicesUp[]   = {kLabelCinderd, kLabelServe, kLabelLoomServe, kLabelDockAgent};
	const char *const kServicesDown[] = {kLabelDockAgent, kLabelLoomServe, kLabelServe, kLabelCinderd};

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
		cfg.socket_path = default_socket_path();
		std::string err;
		if (parse_service_install_args(rest, cfg, err) != 0) {
			std::fprintf(stderr, "cinder service install: %s\n", err.c_str());
			return 2;
		}

		const std::string cinderd_bin = find_libexec_binary(paths, "cinderd");
		if (::access(cinderd_bin.c_str(), X_OK) != 0) {
			std::fprintf(stderr, "cinder service install: cinderd not found at %s\n", cinderd_bin.c_str());
			return 1;
		}
		if (cfg.server_kind == ServiceServerKind::CinderServe) {
			const std::string bin = find_libexec_binary(paths, "cinder-serve");
			if (::access(bin.c_str(), X_OK) != 0) {
				std::fprintf(stderr, "cinder service install: cinder-serve not found at %s\n", bin.c_str());
				return 1;
			}
			if (!path_exists(cfg.model_path)) {
				std::fprintf(stderr, "cinder service install: model path does not exist: %s\n",
					     cfg.model_path.c_str());
				return 1;
			}
		} else if (cfg.server_kind == ServiceServerKind::LoomServe) {
			const std::string bin = find_libexec_binary(paths, "loom-serve");
			if (::access(bin.c_str(), X_OK) != 0) {
				std::fprintf(stderr,
					     "cinder service install: loom-serve not found at %s "
					     "(install with: cinder runtime install loom-serve)\n",
					     bin.c_str());
				return 1;
			}
			if (!dir_exists(cfg.model_path)) {
				std::fprintf(stderr, "cinder service install: loom-serve model directory does not exist: %s\n",
					     cfg.model_path.c_str());
				return 1;
			}
		}
		if (!cfg.dock_host.empty()) {
			const std::string dock_script = find_libexec_binary(paths, "cinder_dock_agent.py");
			if (!file_exists(dock_script)) {
				std::fprintf(stderr,
					     "cinder service install: cinder_dock_agent.py not found at %s "
					     "(install with: cinder runtime install dock-agent)\n",
					     dock_script.c_str());
				return 1;
			}
			const std::string python_bin = find_python3_bin();
			if (!python3_runs(python_bin)) {
				std::fprintf(stderr,
					     "cinder service install: python3 at %s does not run "
					     "(install Python 3 or set CINDER_PYTHON)\n",
					     python_bin.c_str());
				return 1;
			}
		}

		if (cfg.server_kind != ServiceServerKind::None && path_is_external_volume(cfg.model_path)) {
			std::fprintf(stderr,
				     "cinder service install: warning: model path '%s' is under /Volumes/.\n"
				     "  External volumes may not be mounted immediately at login when launchd starts the agent.\n",
				     cfg.model_path.c_str());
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

		for (const char *lbl : kServicesDown)
			bootout_label(agents_dir, lbl);

		const std::string cinderd_plist = plist_path_for(agents_dir, kLabelCinderd);
		if (int rc = write_text_file(cinderd_plist, render_cinderd_plist(paths, cfg, logs_dir)); rc != 0) {
			std::fprintf(stderr, "cinder service install: failed to write %s: %s\n",
				     cinderd_plist.c_str(), std::strerror(-rc));
			return 1;
		}
		std::printf("Wrote %s\n", cinderd_plist.c_str());
		if (bootstrap_label(agents_dir, kLabelCinderd) != 0)
			return 1;

		if (cfg.server_kind == ServiceServerKind::CinderServe) {
			remove_label(agents_dir, kLabelLoomServe);
			const std::string p = plist_path_for(agents_dir, kLabelServe);
			if (int rc = write_text_file(p, render_cinder_serve_plist(paths, cfg, logs_dir)); rc != 0) {
				std::fprintf(stderr, "cinder service install: failed to write %s: %s\n",
					     p.c_str(), std::strerror(-rc));
				return 1;
			}
			std::printf("Wrote %s\n", p.c_str());
			if (bootstrap_label(agents_dir, kLabelServe) != 0)
				return 1;
		} else if (cfg.server_kind == ServiceServerKind::LoomServe) {
			remove_label(agents_dir, kLabelServe);
			const std::string p = plist_path_for(agents_dir, kLabelLoomServe);
			if (int rc = write_text_file(p, render_loom_serve_plist(paths, cfg, logs_dir)); rc != 0) {
				std::fprintf(stderr, "cinder service install: failed to write %s: %s\n",
					     p.c_str(), std::strerror(-rc));
				return 1;
			}
			std::printf("Wrote %s\n", p.c_str());
			if (bootstrap_label(agents_dir, kLabelLoomServe) != 0)
				return 1;
		} else {
			remove_label(agents_dir, kLabelServe);
			remove_label(agents_dir, kLabelLoomServe);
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
			if (rest[i] == "--socket" && i + 1u < rest.size())
				sock = rest[++i];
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

		std::printf("=== cinderd (%s) ===\n", sock.c_str());
		struct cinder_telemetry_resp resp{};
		int rc = probe_cinderd(sock, &resp);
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
	for (const char *lbl : {kLabelLoomServe, kLabelServe}) {
		if (is_managed_service_loaded(lbl))
			out.emplace_back(lbl);
	}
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
