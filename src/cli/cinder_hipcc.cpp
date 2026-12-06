/*
 * Cinder CLI: src/cli/cinder_hipcc.cpp
 */

#include "cli/cinder_hipcc.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <utility>
#include <unistd.h>

namespace cinder::cli {
namespace {

bool default_is_exec(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
}

bool default_file_exists(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

std::string dirname_of(const std::string &p)
{
	size_t slash = p.rfind('/');
	if (slash == std::string::npos)
		return ".";
	if (slash == 0u)
		return "/";
	return p.substr(0u, slash);
}

bool is_opt_flag(const std::string &a)
{
	return a == "-O" || a == "-O0" || a == "-O1" || a == "-O2" || a == "-O3" ||
	       a == "-Os" || a == "-Oz" || a == "-Ofast" || a == "-Og";
}

/* Drop trailing slashes, keeping a lone "/". */
std::string strip_trailing_slashes(std::string p)
{
	while (p.size() > 1u && p.back() == '/')
		p.pop_back();
	return p;
}

/* Prefix used as `prefix + "/opt/..."`: trailing slashes dropped, a lone "/" becomes "". */
std::string normalize_prefix(const char *raw)
{
	std::string p = strip_trailing_slashes(raw);
	if (p == "/")
		p.clear();
	return p;
}

/* Join a directory and a leaf without doubling the separator ("/" + "x" -> "/x"). */
std::string join_dir(const std::string &dir, const char *leaf)
{
	return dir == "/" ? "/" + std::string(leaf) : dir + "/" + leaf;
}

/* Apple's Xcode/CLT clang++ lacks the AMDGPU backend and must never be selected from PATH. */
bool is_apple_toolchain_path(const std::string &p)
{
	return p == "/usr/bin/clang++" ||
	       p.find("/CommandLineTools/") != std::string::npos ||
	       p.find(".app/Contents/Developer/") != std::string::npos;
}

/* First PATH entry holding an executable `name`, as a directory ("" if none). */
std::string find_in_path_dir(const char *name,
			     const std::function<bool(const std::string &)> &check_exec,
			     bool skip_apple)
{
	const char *path_env = std::getenv("PATH");
	if (!path_env || path_env[0] == '\0')
		return {};
	const std::string path = path_env;
	size_t pos = 0u;
	while (pos <= path.size()) {
		size_t next = path.find(':', pos);
		std::string dir = (next == std::string::npos) ? path.substr(pos) : path.substr(pos, next - pos);
		if (!dir.empty() && dir[0] == '/') {
			dir = strip_trailing_slashes(std::move(dir));
			const std::string cand = join_dir(dir, name);
			if (!(skip_apple && is_apple_toolchain_path(cand)) && check_exec(cand))
				return dir;
		}
		if (next == std::string::npos)
			break;
		pos = next + 1u;
	}
	return {};
}

} /* namespace */

int build_hipcc_plan(const InstallPaths &paths,
		     const std::vector<std::string> &user_args,
		     HipccPlan &out,
		     std::string &err,
		     std::function<bool(const std::string &)> is_exec,
		     std::function<bool(const std::string &)> file_exists)
{
	out = HipccPlan{};
	err.clear();
	auto check_exec = is_exec ? is_exec : default_is_exec;
	auto check_file = file_exists ? file_exists : default_file_exists;

	if (const char *env = std::getenv("CINDER_CLANG"); env && env[0] != '\0') {
		out.clang_path = env;
	} else {
		std::vector<std::string> cands;
		if (const char *brew = std::getenv("HOMEBREW_PREFIX"); brew && brew[0] != '\0') {
			const std::string prefix = normalize_prefix(brew);
			cands.push_back(prefix + "/opt/llvm@22/bin/clang++");
			cands.push_back(prefix + "/opt/llvm/bin/clang++");
		}
		for (const char *cand : {
			     "/opt/homebrew/opt/llvm@22/bin/clang++",
			     "/opt/homebrew/opt/llvm/bin/clang++",
			     "/usr/local/opt/llvm@22/bin/clang++",
			     "/usr/local/opt/llvm/bin/clang++",
		     })
			cands.push_back(cand);
		for (const auto &cand : cands) {
			if (check_exec(cand)) {
				out.clang_path = cand;
				break;
			}
		}
		if (out.clang_path.empty()) {
			const std::string dir = find_in_path_dir("clang++", check_exec, true);
			if (!dir.empty())
				out.clang_path = join_dir(dir, "clang++");
		}
	}
	if (out.clang_path.empty() || !check_exec(out.clang_path)) {
		err = "AMDGPU-capable clang++ not found (run 'brew install llvm@22 lld@22', put an AMDGPU-capable clang++ on PATH, or set CINDER_CLANG)";
		return -ENOENT;
	}

	if (const char *env = std::getenv("CINDER_LLD_BIN"); env && env[0] != '\0') {
		out.lld_bin_dir = env;
	} else {
		std::vector<std::string> cands;
		/* An explicit CINDER_CLANG toolchain usually ships its own ld.lld next to clang++. */
		if (const char *clang_env = std::getenv("CINDER_CLANG"); clang_env && clang_env[0] != '\0')
			cands.push_back(dirname_of(out.clang_path));
		if (const char *brew = std::getenv("HOMEBREW_PREFIX"); brew && brew[0] != '\0') {
			const std::string prefix = normalize_prefix(brew);
			cands.push_back(prefix + "/opt/lld@22/bin");
			cands.push_back(prefix + "/opt/lld/bin");
		}
		for (const char *cand : {
			     "/opt/homebrew/opt/lld@22/bin",
			     "/opt/homebrew/opt/lld/bin",
			     "/usr/local/opt/lld@22/bin",
			     "/usr/local/opt/lld/bin",
		     })
			cands.push_back(cand);
		for (const auto &cand : cands) {
			if (check_exec(cand + "/ld.lld")) {
				out.lld_bin_dir = cand;
				break;
			}
		}
		if (out.lld_bin_dir.empty())
			out.lld_bin_dir = find_in_path_dir("ld.lld", check_exec, false);
	}

	if (const char *env = std::getenv("CINDER_ROCM_PATH"); env && env[0] != '\0')
		out.rocm_path = env;
	else
		out.rocm_path = paths.rocm_sysroot;

	if (const char *env = std::getenv("CINDER_DEVICE_LIB"); env && env[0] != '\0') {
		out.device_lib_path = env;
	} else if (check_file(out.rocm_path + "/amdgcn/bitcode/ocml.bc")) {
		out.device_lib_path = out.rocm_path + "/amdgcn/bitcode";
	} else if (check_file(out.rocm_path + "/lib/llvm/amdgcn/bitcode/ocml.bc")) {
		out.device_lib_path = out.rocm_path + "/lib/llvm/amdgcn/bitcode";
	} else {
		out.device_lib_path = out.rocm_path + "/amdgcn/bitcode";
	}

	out.clang_argv.push_back(out.clang_path);

	bool saw_rocm_path = false;
	bool saw_device_lib = false;
	bool saw_opt = false;

	for (size_t i = 0u; i < user_args.size(); ++i) {
		const std::string &arg = user_args[i];
		if (arg == "--genco") {
			out.clang_argv.push_back("-x");
			out.clang_argv.push_back("hip");
			out.clang_argv.push_back("--cuda-device-only");
			continue;
		}
		if (is_opt_flag(arg)) {
			saw_opt = true;
			out.clang_argv.push_back(arg);
			continue;
		}
		if (arg == "--rocm-path" && i + 1u < user_args.size()) {
			const std::string &v = user_args[++i];
			const std::string chosen = check_file(v + "/include/hip/hip_runtime.h") ? v : out.rocm_path;
			out.clang_argv.push_back("--rocm-path=" + chosen);
			saw_rocm_path = true;
			continue;
		}
		if (arg.rfind("--rocm-path=", 0u) == 0u) {
			const std::string v = arg.substr(12u);
			const std::string chosen = check_file(v + "/include/hip/hip_runtime.h") ? v : out.rocm_path;
			out.clang_argv.push_back("--rocm-path=" + chosen);
			saw_rocm_path = true;
			continue;
		}
		if (arg == "--rocm-device-lib-path" && i + 1u < user_args.size()) {
			const std::string &v = user_args[++i];
			const std::string chosen = check_file(v + "/ocml.bc") ? v : out.device_lib_path;
			out.clang_argv.push_back("--rocm-device-lib-path=" + chosen);
			saw_device_lib = true;
			continue;
		}
		if (arg.rfind("--rocm-device-lib-path=", 0u) == 0u) {
			const std::string v = arg.substr(23u);
			const std::string chosen = check_file(v + "/ocml.bc") ? v : out.device_lib_path;
			out.clang_argv.push_back("--rocm-device-lib-path=" + chosen);
			saw_device_lib = true;
			continue;
		}
		out.clang_argv.push_back(arg);
	}

	if (!saw_rocm_path)
		out.clang_argv.push_back("--rocm-path=" + out.rocm_path);
	if (!saw_device_lib)
		out.clang_argv.push_back("--rocm-device-lib-path=" + out.device_lib_path);
	if (!saw_opt)
		out.clang_argv.push_back("-O3");

	return 0;
}

int cmd_hipcc(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty() || args[0] == "-h" || args[0] == "--help") {
		std::printf("Usage: cinder hipcc --genco --offload-arch=gfx1201 [clang++ args...] -o out.hsaco in.hip\n");
		return 0;
	}

	HipccPlan plan;
	std::string err;
	if (build_hipcc_plan(paths, args, plan, err) != 0) {
		std::fprintf(stderr, "cinder hipcc: %s\n", err.c_str());
		return 1;
	}

	std::string new_path;
	if (!plan.lld_bin_dir.empty())
		new_path += plan.lld_bin_dir + ":";
	new_path += dirname_of(plan.clang_path);
	if (const char *cur = std::getenv("PATH"); cur && cur[0] != '\0')
		new_path += std::string(":") + cur;
	::setenv("PATH", new_path.c_str(), 1);

	std::vector<char *> cargv;
	cargv.reserve(plan.clang_argv.size() + 1u);
	for (const auto &s : plan.clang_argv)
		cargv.push_back(const_cast<char *>(s.c_str()));
	cargv.push_back(nullptr);

	::execv(plan.clang_path.c_str(), cargv.data());
	std::fprintf(stderr, "cinder hipcc: execv(%s) failed: %s\n",
		     plan.clang_path.c_str(), std::strerror(errno));
	return 127;
}

} /* namespace cinder::cli */
