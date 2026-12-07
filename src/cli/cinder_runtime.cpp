/*
 * Cinder CLI: src/cli/cinder_runtime.cpp
 */

#include "cli/cinder_runtime.h"
#include "json.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <dirent.h>
#include <set>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

bool path_exists_file(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string strip_trailing_slashes(std::string s)
{
	while (s.size() > 1u && s.back() == '/')
		s.pop_back();
	return s;
}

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

/* Recursively remove a directory tree without following symlinks. */
int remove_dir_tree_nofollow(const std::string &dir_path, std::string *err)
{
	DIR *dp = ::opendir(dir_path.c_str());
	if (!dp) {
		if (errno == ENOENT)
			return 0;
		int e = errno;
		if (err)
			*err = "opendir failed for " + dir_path + ": " + std::strerror(e);
		return -e;
	}

	int rc = 0;
	while (struct dirent *ent = ::readdir(dp)) {
		const char *name = ent->d_name;
		if (std::strcmp(name, ".") == 0 || std::strcmp(name, "..") == 0)
			continue;
		const std::string child = dir_path + "/" + name;
		struct stat st{};
		if (::lstat(child.c_str(), &st) != 0) {
			if (errno == ENOENT)
				continue;
			rc = -errno;
			if (err)
				*err = "lstat failed for " + child + ": " + std::strerror(-rc);
			break;
		}
		if (S_ISDIR(st.st_mode)) {
			rc = remove_dir_tree_nofollow(child, err);
			if (rc != 0)
				break;
		} else {
			if (::unlink(child.c_str()) != 0 && errno != ENOENT) {
				rc = -errno;
				if (err)
					*err = "unlink failed for " + child + ": " + std::strerror(-rc);
				break;
			}
		}
	}
	::closedir(dp);
	if (rc != 0)
		return rc;

	if (::rmdir(dir_path.c_str()) != 0 && errno != ENOENT) {
		int e = errno;
		if (err)
			*err = "rmdir failed for " + dir_path + ": " + std::strerror(e);
		return -e;
	}
	return 0;
}

void prune_empty_parents(const std::string &prefix_norm, const std::string &removed_path)
{
	std::string cur = parent_dir(removed_path);
	while (!cur.empty() && cur.size() > prefix_norm.size() &&
	       cur.rfind(prefix_norm + "/", 0u) == 0u) {
		if (::rmdir(cur.c_str()) != 0)
			break;
		cur = parent_dir(cur);
	}
}

const RuntimeRecord *find_manifest_runtime(const InstallManifest *manifest, const std::string &name)
{
	if (!manifest)
		return nullptr;
	for (const auto &r : manifest->runtimes) {
		if (r.name == name)
			return &r;
	}
	return nullptr;
}

int run_subprocess_inherit(const std::vector<std::string> &argv)
{
	if (argv.empty())
		return -EINVAL;
	pid_t pid = ::fork();
	if (pid < 0)
		return -errno;
	if (pid == 0) {
		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execvp(cargv[0], cargv.data());
		std::fprintf(stderr, "cinder runtime: failed to exec %s: %s\n",
			     cargv[0], std::strerror(errno));
		_exit(127);
	}
	int status = 0;
	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -errno;
	}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return 128;
}

/* Runs argv (absolute path) with stdout+stderr merged into *out; returns exit status or -errno. */
int run_subprocess_capture(const std::vector<std::string> &argv, std::string *out)
{
	if (argv.empty())
		return -EINVAL;
	int fds[2];
	if (::pipe(fds) != 0)
		return -errno;
	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		::close(fds[0]);
		::close(fds[1]);
		return -e;
	}
	if (pid == 0) {
		::close(fds[0]);
		int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			if (devnull != STDIN_FILENO)
				::close(devnull);
		} else {
			::close(STDIN_FILENO);
		}
		::dup2(fds[1], STDOUT_FILENO);
		::dup2(fds[1], STDERR_FILENO);
		::close(fds[1]);
		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execv(cargv[0], cargv.data());
		_exit(127);
	}
	::close(fds[1]);
	char buf[4096];
	for (;;) {
		ssize_t n = ::read(fds[0], buf, sizeof(buf));
		if (n > 0) {
			if (out)
				out->append(buf, static_cast<size_t>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}
	::close(fds[0]);
	int status = 0;
	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -errno;
	}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return 128;
}

constexpr const char *kTinyGpuBinSuffix = "/Contents/MacOS/TinyGPU";
constexpr const char *kTinyGpuPinnedCommit = "c0d024f9ff0e1dc8fdf217f255da7101d91e8323";
constexpr const char *kTinyGpuZipSha256 = "0c47285e2232643210555cf30ce08289b9e55da261c300e0c82e8448a359a21f";
constexpr const char *kTinyGpuTeamId = "9YG3G8543N";

/*
 * TinyGPU.app bundle path: CINDER_TINYGPU_APP (bundle or its executable) or
 * /Applications/TinyGPU.app. Returns "" when CINDER_TINYGPU_APP cannot name a
 * bundle: not an absolute path (relative and dash-prefixed values would be
 * parsed as options by the system tools), "/" or the bare executable suffix.
 */
std::string tinygpu_app_path()
{
	const char *env = std::getenv("CINDER_TINYGPU_APP");
	if (!env || env[0] == '\0')
		return "/Applications/TinyGPU.app";
	std::string app = env;
	if (app[0] != '/')
		return {};
	while (app.size() > 1u && app.back() == '/')
		app.pop_back();
	const std::string suffix = kTinyGpuBinSuffix;
	if (app == "/" || app == suffix)
		return {};
	if (app.size() > suffix.size() && app.compare(app.size() - suffix.size(), suffix.size(), suffix) == 0)
		app.resize(app.size() - suffix.size());
	return app;
}

bool tinygpu_binary_present(const std::string &app)
{
	return !app.empty() && path_exists_file(app + kTinyGpuBinSuffix);
}

std::string tinygpu_zip_url()
{
	const char *env = std::getenv("CINDER_TINYGPU_ZIP_URL");
	if (env && env[0] != '\0')
		return env;
	return std::string("https://github.com/tinygrad/tinygpu_releases/raw/") + kTinyGpuPinnedCommit +
	       "/TinyGPU.zip";
}

/* Lowercase hex SHA-256 of a file; "" on read failure. */
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
std::string sha256_file_hex(const std::string &path)
{
	int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return {};
	CC_SHA256_CTX ctx;
	CC_SHA256_Init(&ctx);
	std::vector<unsigned char> buf(1u << 16);
	for (;;) {
		ssize_t n = ::read(fd, buf.data(), buf.size());
		if (n > 0) {
			CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else if (n < 0) {
			::close(fd);
			return {};
		} else {
			break;
		}
	}
	::close(fd);
	unsigned char digest[CC_SHA256_DIGEST_LENGTH];
	CC_SHA256_Final(digest, &ctx);
	static const char kHex[] = "0123456789abcdef";
	std::string hex;
	hex.reserve(sizeof(digest) * 2u);
	for (unsigned char b : digest) {
		hex.push_back(kHex[b >> 4]);
		hex.push_back(kHex[b & 0xfu]);
	}
	return hex;
}
#pragma clang diagnostic pop

/* Private temp directory removed (without following symlinks) on every exit path. */
class ScopedTempDir {
public:
	ScopedTempDir() = default;
	ScopedTempDir(const ScopedTempDir &) = delete;
	ScopedTempDir &operator=(const ScopedTempDir &) = delete;
	~ScopedTempDir()
	{
		if (!path_.empty()) {
			std::string ignored;
			(void)remove_dir_tree_nofollow(path_, &ignored);
		}
	}

	bool create(const char *prefix_name)
	{
		const char *tmp = std::getenv("TMPDIR");
		std::string base = (tmp && tmp[0] != '\0') ? strip_trailing_slashes(tmp) : std::string("/tmp");
		std::string tmpl = base + "/" + prefix_name + ".XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		if (!::mkdtemp(buf.data()))
			return false;
		path_ = buf.data();
		return true;
	}
	const std::string &path() const { return path_; }

private:
	std::string path_;
};

/* Nearest existing ancestor (or the path itself) is writable by this user. */
bool nearest_existing_dir_writable(std::string dir)
{
	for (;;) {
		struct stat st{};
		if (::stat(dir.c_str(), &st) == 0)
			return S_ISDIR(st.st_mode) && ::access(dir.c_str(), W_OK) == 0;
		std::string up = parent_dir(dir);
		if (up.empty() || up == dir)
			return false;
		dir = up;
	}
}

/*
 * Install the pinned, unmodified Apple-signed TinyGPU.app (same flow and
 * constants as install.sh). Idempotent when the app executable already exists.
 * The SHA-256 and Team ID are compiled in and never environment-overridable.
 */
int install_tinygpu_runtime(std::string *err)
{
	auto fail = [&](const std::string &msg) {
		if (err)
			*err = msg;
		return 1;
	};

	const std::string app = tinygpu_app_path();
	if (app.empty()) {
		const char *env = std::getenv("CINDER_TINYGPU_APP");
		return fail(std::string("CINDER_TINYGPU_APP=") + (env ? env : "") + " does not name a TinyGPU.app");
	}
	if (tinygpu_binary_present(app)) {
		std::printf("TinyGPU.app already present at %s\n", app.c_str());
		return 0;
	}
	struct stat app_st{};
	if (::lstat(app.c_str(), &app_st) == 0) {
		return fail(app + " exists but has no Contents/MacOS/TinyGPU; remove it and re-run "
				  "'cinder runtime install tinygpu'");
	}

	ScopedTempDir tmp;
	if (!tmp.create("cinder-tinygpu"))
		return fail(std::string("failed to create temporary directory: ") + std::strerror(errno));
	const std::string zip_path  = tmp.path() + "/TinyGPU.zip";
	const std::string stage_dir = tmp.path() + "/stage";
	if (::mkdir(stage_dir.c_str(), 0700) != 0)
		return fail(std::string("failed to create staging directory: ") + std::strerror(errno));

	const std::string url = tinygpu_zip_url();
	std::printf("Downloading pinned TinyGPU.zip (%s)...\n", kTinyGpuPinnedCommit);
	std::fflush(stdout);
	{
		std::string out;
		int rc = run_subprocess_capture({"/usr/bin/curl", "-fsSL", "-o", zip_path, "--", url}, &out);
		if (rc != 0)
			return fail("download of " + url + " failed (exit " + std::to_string(rc) + ")" +
				    (out.empty() ? std::string{} : ": " + out));
	}

	std::printf("Verifying TinyGPU.zip SHA-256...\n");
	const std::string actual = sha256_file_hex(zip_path);
	if (actual.empty())
		return fail("could not read downloaded TinyGPU.zip to verify its SHA-256");
	if (actual != kTinyGpuZipSha256) {
		return fail(std::string("TinyGPU.zip SHA-256 mismatch (expected ") + kTinyGpuZipSha256 + ", got " +
			    actual + "); refusing to extract");
	}

	{
		std::string out;
		int rc = run_subprocess_capture({"/usr/bin/ditto", "-xk", "--", zip_path, stage_dir}, &out);
		if (rc != 0)
			return fail("failed to extract TinyGPU.zip (ditto exit " + std::to_string(rc) + ")" +
				    (out.empty() ? std::string{} : ": " + out));
	}
	const std::string staged_app = stage_dir + "/TinyGPU.app";
	struct stat sst{};
	if (::lstat(staged_app.c_str(), &sst) != 0 || !S_ISDIR(sst.st_mode))
		return fail("TinyGPU.zip did not contain TinyGPU.app");
	if (!tinygpu_binary_present(staged_app))
		return fail("TinyGPU.zip's TinyGPU.app has no Contents/MacOS/TinyGPU");

	std::printf("Verifying Apple code signature and TeamIdentifier=%s...\n", kTinyGpuTeamId);
	{
		std::string out;
		int rc = run_subprocess_capture({"/usr/bin/codesign", "--verify", "--deep", "--strict", "--", staged_app},
						&out);
		if (rc != 0)
			return fail("TinyGPU.app failed codesign --verify --deep --strict" +
				    (out.empty() ? std::string{} : ": " + out));
	}
	{
		std::string out;
		int rc = run_subprocess_capture({"/usr/bin/codesign", "-dv", "--verbose=2", "--", staged_app}, &out);
		bool team_ok = false;
		if (rc == 0) {
			std::istringstream iss(out);
			std::string line;
			const std::string want = std::string("TeamIdentifier=") + kTinyGpuTeamId;
			while (std::getline(iss, line)) {
				if (!line.empty() && line.back() == '\r')
					line.pop_back();
				if (line == want) {
					team_ok = true;
					break;
				}
			}
		}
		if (!team_ok)
			return fail(std::string("TinyGPU.app TeamIdentifier mismatch (expected ") + kTinyGpuTeamId +
				    "); refusing to install");
	}

	const std::string app_parent = parent_dir(app);
	std::vector<std::string> copy_cmd;
	if (nearest_existing_dir_writable(app_parent)) {
		copy_cmd = {"/usr/bin/ditto", "--", staged_app, app};
	} else {
		std::printf("Copying TinyGPU.app into %s (sudo required)...\n", app_parent.c_str());
		std::fflush(stdout);
		copy_cmd = {"/usr/bin/sudo", "/usr/bin/ditto", "--", staged_app, app};
	}
	{
		/* sudo may prompt: inherit the terminal rather than capturing. */
		int rc = run_subprocess_inherit(copy_cmd);
		if (rc != 0)
			return fail("failed to copy TinyGPU.app to " + app + " (exit " + std::to_string(rc) + ")");
	}
	if (!tinygpu_binary_present(app))
		return fail("copy completed but " + app + kTinyGpuBinSuffix + " is missing");

	std::printf("Activating TinyGPU DriverKit extension...\n");
	std::fflush(stdout);
	const int rc = run_subprocess_inherit({app + kTinyGpuBinSuffix, "install"});
	if (rc == 0) {
		std::printf("TinyGPU DriverKit extension installed and activated\n");
	} else if (rc == 4) {
		std::printf("TinyGPU DriverKit extension requires user approval (exit code 4: needsApproval).\n"
			    "  Approve it in System Settings > General > Login Items & Extensions > Driver Extensions > TinyGPU,\n"
			    "  then re-run 'cinder doctor' to verify.\n");
	} else {
		std::fprintf(stderr,
			     "cinder runtime install: TinyGPU install returned exit code %d "
			     "(app installed; check with 'cinder doctor').\n",
			     rc);
	}
	std::printf("Installed TinyGPU.app at %s\n", app.c_str());
	return 0;
}

/* Display path for TinyGPU.app in messages (the default when the env override is invalid). */
std::string tinygpu_app_display_path()
{
	const std::string app = tinygpu_app_path();
	return app.empty() ? std::string("/Applications/TinyGPU.app") : app;
}

/*
 * Manifest-tracked runtimes are installed iff recorded; tinygpu has no manifest
 * record and is installed iff its app executable exists.
 */
bool runtime_installed(const char *name, const RuntimeRecord *rec)
{
	if (std::strcmp(name, "tinygpu") == 0)
		return tinygpu_binary_present(tinygpu_app_path());
	return rec != nullptr;
}

void print_runtime_usage()
{
	std::printf(
		"Usage: cinder runtime <command> [options]\n"
		"\n"
		"Commands:\n"
		"  list [--json]                             Show installed and available optional runtimes\n"
		"  install <name...> [--source PATH] [--no-deps]\n"
		"                                            Build and stage optional runtime(s) into prefix\n"
		"  remove <name...>                          Remove installed optional runtime(s) from prefix\n"
		"\n"
		"Optional runtimes:\n");
	for (const auto &entry : known_optional_runtimes()) {
		std::printf("  %-14s %s\n", entry.name, entry.description);
	}
}

/*
 * Prefix that `runtime list|install|remove` operate on. An installed layout
 * manages itself; an in-tree build has no manifest of its own, so it manages
 * the prefix `install.sh` targets ($CINDER_HOME, else ~/.local/cinder), which
 * is where `runtime install` stages files.
 */
InstallPaths runtime_target_paths(const InstallPaths &paths)
{
	if (paths.mode == LayoutMode::Installed)
		return paths;

	InstallPaths target = paths;
	if (const char *env = std::getenv("CINDER_HOME"); env && env[0] != '\0')
		target.root = strip_trailing_slashes(env);
	else if (const char *home = std::getenv("HOME"); home && home[0] != '\0')
		target.root = std::string(home) + "/.local/cinder";
	else
		target.root = "/tmp/cinder";
	target.mode          = LayoutMode::Installed;
	target.bin_dir       = target.root + "/bin";
	target.libexec_dir   = target.root + "/libexec/cinder";
	target.lib_dir       = target.root + "/lib";
	target.share_dir     = target.root + "/share/cinder";
	target.manifest_path = target.share_dir + "/install.json";
	return target;
}

} /* namespace */

const std::vector<RuntimeCatalogEntry> &known_optional_runtimes()
{
	static const std::vector<RuntimeCatalogEntry> kCatalog = {
		{"hip",          "ROCm HIP 7 runtime (libamdhip64.dylib, hrx-info, ROCm sysroot, r9700_ops.hsaco)", "cmake ninja llvm@22 lld@22"},
		{"hsa",          "HSA runtime (libhsa-runtime64.dylib over zero-SIP cinderd)",                      ""},
		{"radv",         "Mesa 26.2.4 RADV Vulkan ICD (libvulkan_radeon.dylib)",                            "meson ninja pkg-config glslang"},
		{"llama-vulkan", "llama.cpp Vulkan binaries (llama-bench, llama-completion) over RADV",             "cmake shaderc vulkan-headers vulkan-loader"},
		{"loom-serve",   "ROCm/hrx-system Loom JIT inference server (loom-serve, amdf-info)",               "cmake ninja node"},
		{"dock-agent",   "Negent Dockr ESP32 telemetry publisher (cinder_dock_agent.py)",                   ""},
		{"tinygpu",      "Stock Apple-signed TinyGPU.app DriverKit host (pinned download, SHA-256 + codesign verified)", ""},
	};
	return kCatalog;
}

bool is_known_runtime(const std::string &name)
{
	for (const auto &entry : known_optional_runtimes()) {
		if (name == entry.name)
			return true;
	}
	return false;
}

std::string format_runtime_list_json(const InstallPaths &paths, const InstallManifest *manifest)
{
	JsonValue root = JsonValue::make_object();
	root["prefix"] = paths.root;
	root["mode"]   = (paths.mode == LayoutMode::Installed) ? "installed" : "in-tree";
	root["manifest_present"] = (manifest != nullptr);
	if (manifest && !manifest->source_root.empty())
		root["source_root"] = manifest->source_root;

	JsonValue arr = JsonValue::make_array();
	if (const RuntimeRecord *core = find_manifest_runtime(manifest, "core")) {
		JsonValue obj = JsonValue::make_object();
		obj["name"]        = "core";
		obj["installed"]   = true;
		obj["optional"]    = false;
		obj["version"]     = core->version;
		obj["file_count"]  = static_cast<int64_t>(core->files.size());
		obj["description"] = "Core Cinder daemon, Metal 4 / dual-GPU inference engine, and CLI";
		obj["brew_deps"]   = "";
		arr.push_back(std::move(obj));
	}
	for (const auto &entry : known_optional_runtimes()) {
		const RuntimeRecord *rec = find_manifest_runtime(manifest, entry.name);
		JsonValue obj = JsonValue::make_object();
		obj["name"]        = entry.name;
		obj["installed"]   = runtime_installed(entry.name, rec);
		obj["optional"]    = true;
		obj["version"]     = rec ? rec->version : std::string{};
		obj["file_count"]  = static_cast<int64_t>(rec ? rec->files.size() : 0u);
		obj["description"] = entry.description;
		obj["brew_deps"]   = entry.brew_deps;
		arr.push_back(std::move(obj));
	}
	root["runtimes"] = std::move(arr);
	return json_stringify(root) + "\n";
}

std::string format_runtime_list_text(const InstallPaths &paths, const InstallManifest *manifest)
{
	std::ostringstream oss;
	oss << "Prefix: " << paths.root
	    << " (" << ((paths.mode == LayoutMode::Installed) ? "installed" : "in-tree") << ")\n";
	if (manifest && !manifest->source_root.empty())
		oss << "Source: " << manifest->source_root << "\n";
	oss << "\n";

	auto append_row = [&](const char *name, bool installed, const std::string &version, const char *desc) {
		oss << "  " << name;
		size_t name_len = std::strlen(name);
		if (name_len < 14u)
			oss << std::string(14u - name_len, ' ');
		else
			oss << ' ';
		if (installed) {
			std::string st = "installed";
			if (!version.empty())
				st += " (" + version + ")";
			oss << st;
			if (st.size() < 22u)
				oss << std::string(22u - st.size(), ' ');
			else
				oss << ' ';
		} else {
			oss << "not installed         ";
		}
		oss << desc << "\n";
	};

	if (const RuntimeRecord *core = find_manifest_runtime(manifest, "core"))
		append_row("core", true, core->version, "Core Cinder daemon, inference engine, and CLI");
	for (const auto &entry : known_optional_runtimes()) {
		const RuntimeRecord *rec = find_manifest_runtime(manifest, entry.name);
		append_row(entry.name, runtime_installed(entry.name, rec), rec ? rec->version : std::string{},
			   entry.description);
	}
	return oss.str();
}

namespace {

/* 0 when `name` may be removed from a prefix; otherwise -errno with a user-facing message in *err. */
int check_removable_runtime(const std::string &name, std::string *err)
{
	if (name == "core") {
		if (err)
			*err = "cannot remove core runtime; remove the installation prefix directory directly instead";
		return -EINVAL;
	}
	if (name == "tinygpu") {
		if (err)
			*err = "tinygpu is a system DriverKit extension and is not removed automatically.\n"
			       "To uninstall it manually:\n"
			       "  1. Open System Settings > General > Login Items & Extensions > Driver Extensions\n"
			       "     and turn off / remove the TinyGPU extension.\n"
			       "  2. Quit TinyGPU and move the app bundle (" + tinygpu_app_display_path() +
			       ") to the Trash (may require sudo).";
		return -EPERM;
	}
	if (!is_known_runtime(name)) {
		if (err)
			*err = "unknown optional runtime: " + name;
		return -EINVAL;
	}
	return 0;
}

} /* namespace */

int remove_runtime_from_prefix(const std::string &prefix,
			       const std::string &manifest_path,
			       const std::string &name,
			       std::string *err)
{
	if (err)
		err->clear();

	int vrc = check_removable_runtime(name, err);
	if (vrc != 0)
		return vrc;
	if (prefix.empty()) {
		if (err)
			*err = "install prefix path is empty";
		return -EINVAL;
	}

	InstallManifest manifest;
	std::string load_err;
	int rc = load_install_manifest(manifest_path, manifest, &load_err);
	if (rc != 0) {
		if (err)
			*err = load_err;
		return rc;
	}

	auto it = std::find_if(manifest.runtimes.begin(), manifest.runtimes.end(),
			       [&](const RuntimeRecord &r) { return r.name == name; });
	if (it == manifest.runtimes.end()) {
		if (err)
			*err = "runtime '" + name + "' is not installed in " + manifest_path;
		return -ENOENT;
	}

	/* Validate EVERY tracked file path before unlinking anything. */
	for (const auto &rel : it->files) {
		if (!is_safe_relative_path(rel)) {
			if (err)
				*err = "refusing unsafe manifest path for runtime '" + name + "': '" + rel + "'";
			return -EINVAL;
		}
	}

	char prefix_real_buf[PATH_MAX];
	std::string prefix_norm = strip_trailing_slashes(prefix);
	if (::realpath(prefix_norm.c_str(), prefix_real_buf) != nullptr)
		prefix_norm = strip_trailing_slashes(prefix_real_buf);

	/* Collect files still referenced by other installed runtimes so shared
	 * libraries (e.g., libmlg_drm.dylib shared by hip and radv) are preserved. */
	std::set<std::string> shared_files;
	for (auto other = manifest.runtimes.begin(); other != manifest.runtimes.end(); ++other) {
		if (other == it)
			continue;
		for (const auto &f : other->files)
			shared_files.insert(f);
	}

	/* Verify no intermediate symlink under prefix redirects a tracked entry outside prefix. */
	for (const auto &rel : it->files) {
		if (shared_files.count(rel) != 0u)
			continue;
		const std::string full = prefix_norm + "/" + rel;
		const std::string parent = parent_dir(full);
		char parent_real_buf[PATH_MAX];
		if (::realpath(parent.c_str(), parent_real_buf) != nullptr) {
			const std::string parent_real = strip_trailing_slashes(parent_real_buf);
			if (parent_real != prefix_norm &&
			    parent_real.rfind(prefix_norm + "/", 0u) != 0u) {
				if (err)
					*err = "refusing to remove path whose parent resolves outside prefix: " + rel;
				return -EPERM;
			}
		}
	}

	/* Remove tracked files/symlinks/directories strictly inside prefix. */
	for (const auto &rel : it->files) {
		if (shared_files.count(rel) != 0u)
			continue;
		const std::string full = prefix_norm + "/" + rel;
		struct stat st{};
		if (::lstat(full.c_str(), &st) != 0) {
			if (errno == ENOENT)
				continue;
			int e = errno;
			if (err)
				*err = "lstat failed for " + full + ": " + std::strerror(e);
			return -e;
		}
		if (S_ISDIR(st.st_mode)) {
			int rm_rc = remove_dir_tree_nofollow(full, err);
			if (rm_rc != 0)
				return rm_rc;
		} else {
			if (::unlink(full.c_str()) != 0 && errno != ENOENT) {
				int e = errno;
				if (err)
					*err = "failed to unlink " + full + ": " + std::strerror(e);
				return -e;
			}
		}
		prune_empty_parents(prefix_norm, full);
	}

	manifest.runtimes.erase(it);
	std::string save_err;
	rc = save_install_manifest(manifest_path, manifest, &save_err);
	if (rc != 0) {
		if (err)
			*err = save_err;
		return rc;
	}
	return 0;
}

int cmd_runtime(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty() || args[0] == "-h" || args[0] == "--help") {
		print_runtime_usage();
		return 0;
	}

	const std::string &sub = args[0];
	const InstallPaths target = runtime_target_paths(paths);

	if (sub == "list") {
		bool json_out = false;
		for (size_t i = 1u; i < args.size(); ++i) {
			if (args[i] == "--json") {
				json_out = true;
			} else if (args[i] == "-h" || args[i] == "--help") {
				std::printf("Usage: cinder runtime list [--json]\n");
				return 0;
			} else {
				std::fprintf(stderr, "cinder runtime list: unknown option '%s'\n", args[i].c_str());
				return 2;
			}
		}
		InstallManifest manifest;
		const bool has_manifest = (load_install_manifest(target.manifest_path, manifest) == 0);
		std::string out = json_out
					  ? format_runtime_list_json(target, has_manifest ? &manifest : nullptr)
					  : format_runtime_list_text(target, has_manifest ? &manifest : nullptr);
		std::fwrite(out.data(), 1u, out.size(), stdout);
		return 0;
	}

	if (sub == "install") {
		std::vector<std::string> names;
		std::string source_override;
		bool no_deps = false;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				std::printf("Usage: cinder runtime install <name...> [--source PATH] [--no-deps]\n");
				return 0;
			} else if (a == "--source") {
				if (i + 1u >= args.size()) {
					std::fprintf(stderr, "cinder runtime install: --source requires a path\n");
					return 2;
				}
				source_override = args[++i];
			} else if (a == "--no-deps") {
				no_deps = true;
			} else if (!a.empty() && a[0] == '-') {
				std::fprintf(stderr, "cinder runtime install: unknown option '%s'\n", a.c_str());
				return 2;
			} else {
				if (!is_known_runtime(a)) {
					std::fprintf(stderr,
						     "cinder runtime install: unknown runtime '%s'\n"
						     "Run 'cinder runtime list' to see available optional runtimes.\n",
						     a.c_str());
					return 2;
				}
				names.push_back(a);
			}
		}
		if (names.empty()) {
			std::fprintf(stderr, "cinder runtime install: specify at least one runtime name\n");
			return 2;
		}

		/*
		 * TinyGPU.app is a signed binary download, not built from source: handle it
		 * first so prebuilt/Homebrew installs work without a source tree.
		 */
		if (std::find(names.begin(), names.end(), "tinygpu") != names.end()) {
			std::string err;
			if (install_tinygpu_runtime(&err) != 0) {
				std::fprintf(stderr, "cinder runtime install: tinygpu: %s\n", err.c_str());
				return 1;
			}
			names.erase(std::remove(names.begin(), names.end(), std::string("tinygpu")), names.end());
			if (names.empty())
				return 0;
		}

		InstallManifest manifest;
		const bool has_manifest = (load_install_manifest(target.manifest_path, manifest) == 0);

		std::string source_root = source_override;
		if (source_root.empty() && has_manifest && !manifest.source_root.empty())
			source_root = manifest.source_root;
		if (source_root.empty() && paths.mode == LayoutMode::InTree)
			source_root = paths.root;

		const std::string script = source_root.empty() ? std::string{} : (source_root + "/scripts/install-prefix.sh");
		if (script.empty() || !path_exists_file(script)) {
			std::fprintf(stderr,
				     "cinder runtime install: Cinder source tree not found (checked '%s').\n",
				     script.empty() ? "<unset>" : script.c_str());
			if (paths.mode == LayoutMode::Installed) {
				std::fprintf(stderr,
					     "This packaged/Homebrew install does not ship the source tree used to build runtimes\n"
					     "and install.json records no usable source_root. Install a release that bundles the\n"
					     "runtime, or point at a checkout with:\n");
			} else {
				std::fprintf(stderr, "Re-run with:\n");
			}
			std::fprintf(stderr, "  cinder runtime install <name> --source /path/to/cinder\n");
			return 1;
		}

		const std::string &target_prefix = target.root;

		std::string csv;
		for (size_t i = 0u; i < names.size(); ++i) {
			if (i > 0u)
				csv.push_back(',');
			csv += names[i];
		}

		std::vector<std::string> cmd = {
			"/bin/bash", script,
			"--prefix", target_prefix,
			"--only-extra", csv,
			"--no-symlink",
		};
		if (no_deps)
			cmd.push_back("--no-deps");

		int rc = run_subprocess_inherit(cmd);
		return rc < 0 ? 1 : rc;
	}

	if (sub == "remove") {
		std::vector<std::string> names;
		for (size_t i = 1u; i < args.size(); ++i) {
			const std::string &a = args[i];
			if (a == "-h" || a == "--help") {
				std::printf("Usage: cinder runtime remove <name...>\n");
				return 0;
			} else if (!a.empty() && a[0] == '-') {
				std::fprintf(stderr, "cinder runtime remove: unknown option '%s'\n", a.c_str());
				return 2;
			} else {
				names.push_back(a);
			}
		}
		if (names.empty()) {
			std::fprintf(stderr, "cinder runtime remove: specify at least one runtime name\n");
			return 2;
		}

		/* Validate every name before removing anything so a mixed invocation is all-or-nothing. */
		for (const auto &name : names) {
			std::string err;
			int rc = check_removable_runtime(name, &err);
			if (rc != 0) {
				std::fprintf(stderr, "cinder runtime remove: %s\n", err.c_str());
				return 1;
			}
		}

		for (const auto &name : names) {
			std::string err;
			int rc = remove_runtime_from_prefix(target.root, target.manifest_path, name, &err);
			if (rc != 0) {
				std::fprintf(stderr, "cinder runtime remove: %s\n", err.c_str());
				return 1;
			}
			std::printf("Removed runtime '%s' from %s\n", name.c_str(), target.root.c_str());
		}
		return 0;
	}

	std::fprintf(stderr, "cinder runtime: unknown subcommand '%s'\nRun 'cinder runtime --help' for usage.\n",
		     sub.c_str());
	return 2;
}

} /* namespace cinder::cli */
