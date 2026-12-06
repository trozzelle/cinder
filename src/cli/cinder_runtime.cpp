/*
 * Cinder CLI: src/cli/cinder_runtime.cpp
 */

#include "cli/cinder_runtime.h"
#include "json.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
		obj["installed"]   = (rec != nullptr);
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

	auto append_row = [&](const char *name, const RuntimeRecord *rec, const char *desc) {
		oss << "  " << name;
		size_t name_len = std::strlen(name);
		if (name_len < 14u)
			oss << std::string(14u - name_len, ' ');
		else
			oss << ' ';
		if (rec) {
			std::string st = "installed";
			if (!rec->version.empty())
				st += " (" + rec->version + ")";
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
		append_row("core", core, "Core Cinder daemon, inference engine, and CLI");
	for (const auto &entry : known_optional_runtimes()) {
		append_row(entry.name, find_manifest_runtime(manifest, entry.name), entry.description);
	}
	return oss.str();
}

int remove_runtime_from_prefix(const std::string &prefix,
			       const std::string &manifest_path,
			       const std::string &name,
			       std::string *err)
{
	if (err)
		err->clear();

	if (name == "core") {
		if (err)
			*err = "cannot remove core runtime; remove the installation prefix directory directly instead";
		return -EINVAL;
	}
	if (!is_known_runtime(name)) {
		if (err)
			*err = "unknown optional runtime: " + name;
		return -EINVAL;
	}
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
