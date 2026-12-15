/*
 * Cinder CLI: src/cli/cinder_paths.cpp
 */

#include "cli/cinder_paths.h"
#include "json.h"

#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace cinder::cli {
namespace {

std::string parent_dir(const std::string &path)
{
	if (path.empty())
		return {};
	size_t end = path.size();
	while (end > 1u && path[end - 1u] == '/')
		--end;
	size_t slash = path.rfind('/', end - 1u);
	if (slash == std::string::npos)
		return ".";
	if (slash == 0u)
		return "/";
	return path.substr(0u, slash);
}

std::string basename_of(const std::string &path)
{
	if (path.empty())
		return {};
	size_t end = path.size();
	while (end > 1u && path[end - 1u] == '/')
		--end;
	size_t slash = path.rfind('/', end - 1u);
	if (slash == std::string::npos)
		return path.substr(0u, end);
	return path.substr(slash + 1u, end - slash - 1u);
}

bool path_exists_file(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool path_exists_exec(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
}

bool path_exists_dir(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string trim_ws(const std::string &s)
{
	size_t lo = 0u;
	while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
		++lo;
	size_t hi = s.size();
	while (hi > lo && (s[hi - 1u] == ' ' || s[hi - 1u] == '\t' || s[hi - 1u] == '\r' || s[hi - 1u] == '\n'))
		--hi;
	return s.substr(lo, hi - lo);
}

int mkdir_p(const std::string &dir)
{
	if (dir.empty())
		return -EINVAL;
	if (path_exists_dir(dir))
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
			if (!path_exists_dir(cur)) {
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

} /* namespace */

InstallPaths resolve_install_paths_from_exe(const std::string &canonical_exe_path)
{
	InstallPaths p;
	p.exe_path = canonical_exe_path;
	const std::string exe_dir = parent_dir(canonical_exe_path);
	const std::string exe_dir_name = basename_of(exe_dir);
	const std::string grand_dir = parent_dir(exe_dir);

	const bool looks_installed =
		(exe_dir_name == "bin") &&
		(path_exists_dir(grand_dir + "/libexec/cinder") ||
		 path_exists_file(grand_dir + "/share/cinder/install.json") ||
		 path_exists_dir(grand_dir + "/share/cinder"));

	if (looks_installed) {
		p.mode          = LayoutMode::Installed;
		p.root          = grand_dir;
		p.bin_dir       = exe_dir;
		p.libexec_dir   = p.root + "/libexec/cinder";
		p.lib_dir       = p.root + "/lib";
		p.share_dir     = p.root + "/share/cinder";
		p.manifest_path = p.share_dir + "/install.json";
	} else {
		p.mode          = LayoutMode::InTree;
		p.bin_dir       = exe_dir;
		p.root          = (exe_dir_name == "build") ? grand_dir : exe_dir;
		p.libexec_dir   = exe_dir;
		p.lib_dir       = exe_dir;
		p.share_dir     = exe_dir;
		p.manifest_path = exe_dir + "/install.json";
	}
	return p;
}

InstallPaths resolve_stable_service_paths(const InstallPaths &paths)
{
	if (paths.mode != LayoutMode::Installed)
		return paths;

	std::string root = paths.root;
	while (root.size() > 1u && root.back() == '/')
		root.pop_back();

	static const std::string kCellar = "/Cellar/";
	const size_t cellar_pos = root.find(kCellar);
	if (cellar_pos == std::string::npos || cellar_pos == 0u)
		return paths;

	const std::string prefix = root.substr(0u, cellar_pos);
	const std::string rest   = root.substr(cellar_pos + kCellar.size());

	/* <formula>/<version>[/libexec] */
	std::vector<std::string> parts;
	size_t pos = 0u;
	while (pos <= rest.size()) {
		size_t next = rest.find('/', pos);
		std::string part = (next == std::string::npos) ? rest.substr(pos) : rest.substr(pos, next - pos);
		if (part.empty())
			return paths;
		parts.push_back(std::move(part));
		if (next == std::string::npos)
			break;
		pos = next + 1u;
	}
	if (parts.size() < 2u || parts.size() > 3u || (parts.size() == 3u && parts[2] != "libexec"))
		return paths;

	std::string stable = prefix + "/opt/" + parts[0];
	if (parts.size() == 3u)
		stable += "/libexec";

	char real_stable[PATH_MAX];
	char real_root[PATH_MAX];
	if (::realpath(stable.c_str(), real_stable) == nullptr || ::realpath(root.c_str(), real_root) == nullptr)
		return paths;
	if (std::strcmp(real_stable, real_root) != 0)
		return paths;

	auto rebase = [&](std::string &field) {
		if (field.size() >= root.size() && field.compare(0u, root.size(), root) == 0 &&
		    (field.size() == root.size() || field[root.size()] == '/'))
			field = stable + field.substr(root.size());
	};
	InstallPaths out = paths;
	rebase(out.exe_path);
	rebase(out.bin_dir);
	rebase(out.libexec_dir);
	rebase(out.lib_dir);
	rebase(out.share_dir);
	rebase(out.manifest_path);
	out.root = stable;
	return out;
}

InstallPaths resolve_current_install_paths()
{
	std::string exe_path;
#ifdef __APPLE__
	uint32_t sz = 0u;
	_NSGetExecutablePath(nullptr, &sz);
	if (sz > 0u) {
		std::string raw(sz, '\0');
		if (_NSGetExecutablePath(raw.data(), &sz) == 0) {
			raw.resize(std::strlen(raw.c_str()));
			char resolved[PATH_MAX];
			if (::realpath(raw.c_str(), resolved) != nullptr)
				exe_path = resolved;
			else
				exe_path = raw;
		}
	}
#endif
	if (exe_path.empty()) {
		char cwd[PATH_MAX];
		if (::getcwd(cwd, sizeof(cwd)) != nullptr)
			exe_path = std::string(cwd) + "/build/cinder";
		else
			exe_path = "./build/cinder";
	}
	return resolve_install_paths_from_exe(exe_path);
}

namespace {

std::string run_probe_first_line(const std::vector<std::string> &argv, int timeout_ms = 500)
{
	if (argv.empty())
		return {};
	int pipefd[2] = {-1, -1};
	if (::pipe(pipefd) != 0)
		return {};
	(void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(pipefd[0], F_SETFL, O_NONBLOCK);

	pid_t pid = ::fork();
	if (pid < 0) {
		::close(pipefd[0]);
		::close(pipefd[1]);
		return {};
	}
	if (pid == 0) {
		int devnull = ::open("/dev/null", O_RDWR);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			::dup2(devnull, STDERR_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		::dup2(pipefd[1], STDOUT_FILENO);
		::close(pipefd[0]);
		::close(pipefd[1]);
		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execvp(cargv[0], cargv.data());
		::_exit(127);
	}

	::close(pipefd[1]);
	const auto deadline = std::chrono::steady_clock::now() +
			      std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 500);
	std::string out;
	bool timed_out = false;
	bool eof = false;
	while (!eof) {
		const auto now = std::chrono::steady_clock::now();
		if (now >= deadline) {
			timed_out = true;
			break;
		}
		const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
		struct pollfd pfd{};
		pfd.fd     = pipefd[0];
		pfd.events = POLLIN;
		int prc = ::poll(&pfd, 1, static_cast<int>(rem_ms > 0 ? rem_ms : 1));
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (prc == 0) {
			timed_out = true;
			break;
		}
		if ((pfd.revents & (POLLERR | POLLNVAL)) && !(pfd.revents & POLLIN))
			break;
		char buf[512];
		for (;;) {
			ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
			if (n > 0) {
				if (out.size() < 4096u)
					out.append(buf, static_cast<size_t>(n));
				continue;
			}
			if (n == 0) {
				eof = true;
				break;
			}
			if (errno == EINTR)
				continue;
			if (errno == EAGAIN || errno == EWOULDBLOCK)
				break;
			eof = true;
			break;
		}
	}
	::close(pipefd[0]);

	int status = 0;
	if (timed_out) {
		(void)::kill(pid, SIGKILL);
		while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
		return {};
	}
	while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
	if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
		return {};

	size_t nl = out.find_first_of("\r\n");
	if (nl != std::string::npos)
		out.resize(nl);
	while (!out.empty() && (out.back() == ' ' || out.back() == '\t'))
		out.pop_back();
	return out;
}

} /* namespace */

std::string find_macrdna_prefix()
{
	auto strip_slashes = [](std::string s) {
		while (s.size() > 1u && s.back() == '/')
			s.pop_back();
		return s;
	};
	auto is_valid_prefix = [](const std::string &pfx) {
		return !pfx.empty() &&
		       (path_exists_file(pfx + "/lib/libmacrdna_metal.dylib") ||
			path_exists_exec(pfx + "/bin/macrdna-stat"));
	};

	if (const char *env = std::getenv("MACRDNA_HOME"); env && env[0] != '\0') {
		std::string pfx = strip_slashes(env);
		if (is_valid_prefix(pfx))
			return pfx;
	}
	if (std::string pfx = strip_slashes(run_probe_first_line({"pkg-config", "--variable=prefix", "macrdna-metal"}));
	    is_valid_prefix(pfx)) {
		return pfx;
	}
	if (std::string pfx = strip_slashes(run_probe_first_line({"macrdna", "sdk", "prefix"}));
	    is_valid_prefix(pfx)) {
		return pfx;
	}

	std::vector<std::string> candidates;
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		candidates.push_back(strip_slashes(home) + "/.local/macrdna");
	candidates.push_back("/opt/macrdna");
	candidates.push_back("/opt/homebrew/opt/macrdna/libexec");
	candidates.push_back("/usr/local/opt/macrdna/libexec");

	for (const auto &pfx : candidates) {
		if (is_valid_prefix(pfx))
			return pfx;
	}
	return {};
}

std::string find_macrdna_stat()
{
	if (const char *env = std::getenv("CINDER_MACRDNA_STAT_BIN"); env && env[0] != '\0')
		return std::string(env);
	if (std::string pfx = find_macrdna_prefix(); !pfx.empty()) {
		std::string cand = pfx + "/bin/macrdna-stat";
		if (path_exists_exec(cand))
			return cand;
	}
	if (const char *path_env = std::getenv("PATH"); path_env && path_env[0] != '\0') {
		std::string path_str(path_env);
		size_t pos = 0u;
		while (pos <= path_str.size()) {
			size_t colon = path_str.find(':', pos);
			std::string dir = (colon == std::string::npos)
						  ? path_str.substr(pos)
						  : path_str.substr(pos, colon - pos);
			if (!dir.empty()) {
				while (dir.size() > 1u && dir.back() == '/')
					dir.pop_back();
				std::string cand = dir + "/macrdna-stat";
				if (path_exists_exec(cand))
					return cand;
			}
			if (colon == std::string::npos)
				break;
			pos = colon + 1u;
		}
	}
	return {};
}

std::string find_libexec_binary(const InstallPaths &p, const std::string &name)
{
	std::vector<std::string> candidates;
	candidates.push_back(p.libexec_dir + "/" + name);
	if (p.mode == LayoutMode::InTree) {
		if (name == "cinder_dock_agent.py")
			candidates.push_back(p.root + "/tools/cinder_dock_agent.py");
	}
	for (const auto &c : candidates) {
		if (path_exists_exec(c) || path_exists_file(c))
			return c;
	}
	return candidates.front();
}

std::string find_hip_library(const InstallPaths &p)
{
	if (const char *env = std::getenv("CINDER_HIP_LIB"); env && env[0] != '\0')
		return std::string(env);
	if (const char *env = std::getenv("MACRDNA_HIP_LIB"); env && env[0] != '\0')
		return std::string(env);
	std::vector<std::string> candidates;
	if (p.mode == LayoutMode::Installed)
		candidates.push_back(p.lib_dir + "/libamdhip64.dylib");
	if (std::string pfx = find_macrdna_prefix(); !pfx.empty())
		candidates.push_back(pfx + "/lib/libamdhip64.dylib");
	for (const auto &c : candidates) {
		if (path_exists_file(c))
			return c;
	}
	return {};
}

std::string find_hsaco_file(const InstallPaths &p)
{
	if (const char *env = std::getenv("CINDER_HSACO"); env && env[0] != '\0')
		return std::string(env);
	std::vector<std::string> candidates;
	if (p.mode == LayoutMode::Installed) {
		candidates.push_back(p.share_dir + "/r9700_ops.hsaco");
	} else {
		candidates.push_back(p.bin_dir + "/engine/r9700_ops.hsaco");
	}
	for (const auto &c : candidates) {
		if (path_exists_file(c))
			return c;
	}
	return {};
}
std::string read_cinder_version(const InstallPaths &p)
{
	const std::string ver_file = p.share_dir + "/VERSION";
	std::ifstream ifs(ver_file);
	if (ifs.is_open()) {
		std::ostringstream oss;
		oss << ifs.rdbuf();
		std::string v = trim_ws(oss.str());
		if (!v.empty())
			return v;
	}
	InstallManifest m;
	if (load_install_manifest(p.manifest_path, m) == 0 && !m.version.empty())
		return m.version;
#ifdef CINDER_VERSION_STRING
	return std::string(CINDER_VERSION_STRING);
#else
	return "0.1.0-dev";
#endif
}

std::string cinder_build_id()
{
#ifdef CINDER_BUILD_ID
	return std::string(CINDER_BUILD_ID);
#else
	return "nogit";
#endif
}

std::string default_socket_path()
{
	if (const char *env = std::getenv("MACRDNA_SOCKET"); env && env[0] != '\0')
		return std::string(env);
	if (const char *env = std::getenv("CINDER_SOCKET"); env && env[0] != '\0')
		return std::string(env);
	return "/tmp/macrdnad.sock";
}

std::string default_models_dir()
{
	if (const char *env = std::getenv("CINDER_MODELS_DIR"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		return std::string(home) + "/.cache/cinder/models";
	return "/tmp/cinder-models";
}

std::string default_calibration_path()
{
	if (const char *env = std::getenv("CINDER_CALIBRATION_PATH"); env && env[0] != '\0')
		return std::string(env);
	if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		return std::string(home) + "/.config/cinder/calibration.json";
	return {};
}

bool is_safe_relative_path(const std::string &rel_path)
{
	if (rel_path.empty() || rel_path[0] == '/')
		return false;
	for (char c : rel_path) {
		if (c == '\0' || c == '\\')
			return false;
	}
	size_t pos = 0u;
	while (pos <= rel_path.size()) {
		size_t slash = rel_path.find('/', pos);
		std::string seg = (slash == std::string::npos)
					  ? rel_path.substr(pos)
					  : rel_path.substr(pos, slash - pos);
		if (seg == ".." || seg == ".")
			return false;
		if (slash == std::string::npos)
			break;
		pos = slash + 1u;
	}
	return true;
}

int load_install_manifest(const std::string &path, InstallManifest &out, std::string *err)
{
	out = InstallManifest{};
	std::ifstream ifs(path);
	if (!ifs.is_open()) {
		if (err)
			*err = "cannot open manifest: " + path;
		return -ENOENT;
	}
	std::ostringstream oss;
	oss << ifs.rdbuf();

	JsonValue root;
	std::string perr;
	if (json_parse(oss.str(), root, &perr) != 0 || !root.is_object()) {
		if (err)
			*err = "invalid manifest JSON: " + perr;
		return -EINVAL;
	}

	if (const JsonValue *v = root.find("version"); v && v->is_string())
		out.version = v->as_string();
	if (const JsonValue *v = root.find("installed_at"); v && v->is_string())
		out.installed_at = v->as_string();
	if (const JsonValue *v = root.find("source_root"); v && v->is_string())
		out.source_root = v->as_string();

	if (const JsonValue *rts = root.find("runtimes"); rts && rts->is_object()) {
		for (const auto &kv : rts->as_object()) {
			RuntimeRecord rec;
			rec.name = kv.first;
			if (kv.second.is_object()) {
				if (const JsonValue *rv = kv.second.find("version"); rv && rv->is_string())
					rec.version = rv->as_string();
				if (const JsonValue *rf = kv.second.find("files"); rf && rf->is_array()) {
					for (const auto &item : rf->as_array()) {
						if (item.is_string())
							rec.files.push_back(item.as_string());
					}
				}
			}
			out.runtimes.push_back(std::move(rec));
		}
	}
	return 0;
}

int save_install_manifest(const std::string &path, const InstallManifest &m, std::string *err)
{
	const std::string dir = parent_dir(path);
	int mkrc = mkdir_p(dir);
	if (mkrc != 0) {
		if (err)
			*err = "failed to create manifest directory: " + dir;
		return mkrc;
	}

	JsonValue root = JsonValue::make_object();
	root["version"]      = m.version;
	root["installed_at"] = m.installed_at;
	if (!m.source_root.empty())
		root["source_root"] = m.source_root;

	JsonValue rts = JsonValue::make_object();
	for (const auto &rec : m.runtimes) {
		JsonValue obj = JsonValue::make_object();
		obj["version"] = rec.version;
		JsonValue files = JsonValue::make_array();
		for (const auto &f : rec.files)
			files.push_back(f);
		obj["files"] = std::move(files);
		rts[rec.name] = std::move(obj);
	}
	root["runtimes"] = std::move(rts);

	const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
	{
		std::ofstream ofs(tmp, std::ios::out | std::ios::trunc);
		if (!ofs.is_open()) {
			if (err)
				*err = "cannot write manifest temp file: " + tmp;
			return -EIO;
		}
		ofs << json_stringify(root) << "\n";
		if (!ofs.good()) {
			if (err)
				*err = "failed writing manifest temp file: " + tmp;
			return -EIO;
		}
	}
	if (::rename(tmp.c_str(), path.c_str()) != 0) {
		int e = errno;
		::unlink(tmp.c_str());
		if (err)
			*err = "failed replacing manifest: " + path;
		return -e;
	}
	return 0;
}

} /* namespace cinder::cli */
