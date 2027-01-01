/*
 * artifact_paths.h - locate runtime artifacts (HIP runtime library, GPU code objects, Metal
 * libraries) relative to the running executable.
 *
 * Every candidate is derived from the directory of the running executable and the layout that
 * directory belongs to. Nothing is derived from the current working directory, so launching an
 * installed binary from an untrusted directory can never pick up a planted library, and an
 * in-tree binary never probes a path that escapes its build directory.
 *
 * Layouts:
 *   Installed         <prefix>/libexec/cinder          (artifacts in <prefix>/lib, <prefix>/share/cinder)
 *   InTreeBuild       <repo>/build                     (artifacts in build/hip, build/engine)
 *   InTreeBuildSubdir <repo>/build/<subdir>            (e.g. build/asan)
 *   Other             anything else (relocated or ad-hoc layouts)
 */
#pragma once

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace cinder::engine {

enum class ExeLayout { Installed, InTreeBuild, InTreeBuildSubdir, Other };

/* Directory of the running executable with symlinks resolved; empty when it cannot be determined. */
inline std::string executable_dir()
{
#if defined(__APPLE__)
	uint32_t sz = 0u;
	(void)_NSGetExecutablePath(nullptr, &sz);
	if (sz == 0u)
		return {};
	std::string buf(sz, '\0');
	if (_NSGetExecutablePath(buf.data(), &sz) != 0)
		return {};
	buf.resize(std::strlen(buf.c_str()));
	char resolved[PATH_MAX];
	if (::realpath(buf.c_str(), resolved) != nullptr)
		buf = resolved;
	const size_t slash = buf.find_last_of('/');
	return (slash != std::string::npos) ? buf.substr(0, slash) : std::string{};
#else
	return {};
#endif
}

namespace artifact_paths_detail {

inline std::string strip_trailing_slashes(const std::string &p)
{
	size_t n = p.size();
	while (n > 1u && p[n - 1u] == '/')
		--n;
	return p.substr(0, n);
}

inline bool ends_with(const std::string &s, const char *suffix)
{
	const size_t n = std::strlen(suffix);
	return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

inline std::string join_rel(const std::string &base, const std::string &rel)
{
	return (base == "/") ? ("/" + rel) : (base + "/" + rel);
}
inline const char kHipLibName[] = "libamdhip64.dylib";
inline const char kHsacoName[]  = "r9700_ops.hsaco";
inline const char kCudaLibName[]  = "libcuda.dylib";
inline const char kDefaultCubin[] = "cuda_sm86_ops.cubin";
} // namespace artifact_paths_detail

inline ExeLayout classify_exe_dir(const std::string &raw_exe_dir)
{
	using artifact_paths_detail::ends_with;
	const std::string exe_dir = artifact_paths_detail::strip_trailing_slashes(raw_exe_dir);
	if (ends_with(exe_dir, "/libexec/cinder"))
		return ExeLayout::Installed;
	if (ends_with(exe_dir, "/build"))
		return ExeLayout::InTreeBuild;
	const size_t slash = exe_dir.find_last_of('/');
	if (slash != std::string::npos && slash > 0u && slash + 1u < exe_dir.size() &&
	    ends_with(exe_dir.substr(0, slash), "/build"))
		return ExeLayout::InTreeBuildSubdir;
	return ExeLayout::Other;
}

/* Canonical external macrdna SDK prefix candidates (never derived from cwd). */
inline std::vector<std::string> macrdna_prefix_candidates(const std::string &env_macrdna_home,
							  const std::string &env_home)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	auto push_unique = [&](const std::string &cand) {
		if (cand.empty())
			return;
		const std::string clean = strip_trailing_slashes(cand);
		for (const auto &cur : out) {
			if (cur == clean)
				return;
		}
		out.push_back(clean);
	};
	if (!env_macrdna_home.empty())
		push_unique(env_macrdna_home);
	if (!env_home.empty())
		push_unique(join_rel(strip_trailing_slashes(env_home), ".local/macrdna"));
	push_unique("/opt/macrdna");
	push_unique("/opt/homebrew/opt/macrdna/libexec");
	push_unique("/usr/local/opt/macrdna/libexec");
	return out;
}

/* Candidate libamdhip64.dylib paths under external macrdna SDK prefixes. */
inline std::vector<std::string> macrdna_hip_lib_candidates(const std::string &env_macrdna_home,
							   const std::string &env_home)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	for (const auto &pfx : macrdna_prefix_candidates(env_macrdna_home, env_home))
		out.push_back(join_rel(pfx, std::string("lib/") + kHipLibName));
	return out;
}

/* Environment override for libamdhip64.dylib: CINDER_HIP_LIB takes precedence over MACRDNA_HIP_LIB. */
inline std::string resolve_env_hip_lib()
{
	if (const char *env = std::getenv("CINDER_HIP_LIB"); env && env[0] != '\0')
		return std::string(env);
	if (const char *env = std::getenv("MACRDNA_HIP_LIB"); env && env[0] != '\0')
		return std::string(env);
	return {};
}

/* Executable-relative candidate libamdhip64.dylib paths in probe order; empty when exe_dir is empty. */
inline std::vector<std::string> hip_lib_candidates(const std::string &raw_exe_dir)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	if (raw_exe_dir.empty())
		return out;
	const std::string exe_dir = strip_trailing_slashes(raw_exe_dir);
	const std::string lib = kHipLibName;
	switch (classify_exe_dir(exe_dir)) {
	case ExeLayout::Installed:
		out.push_back(join_rel(exe_dir, "../../lib/" + lib));
		break;
	case ExeLayout::InTreeBuild:
		out.push_back(join_rel(exe_dir, lib));
		break;
	case ExeLayout::InTreeBuildSubdir:
		out.push_back(join_rel(exe_dir, "../" + lib));
		break;
	case ExeLayout::Other:
		out.push_back(join_rel(exe_dir, lib));
		out.push_back(join_rel(exe_dir, "../lib/" + lib));
		break;
	}
	return out;
}
/* Candidate Metal library paths for `filename` (e.g. "metal_ops.metallib") in probe order. */
inline std::vector<std::string> metallib_candidates(const std::string &raw_exe_dir, const char *filename)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	if (raw_exe_dir.empty() || filename == nullptr || filename[0] == '\0')
		return out;
	const std::string exe_dir = strip_trailing_slashes(raw_exe_dir);
	const std::string f = filename;
	switch (classify_exe_dir(exe_dir)) {
	case ExeLayout::Installed:
		out.push_back(join_rel(exe_dir, "../../share/cinder/" + f));
		break;
	case ExeLayout::InTreeBuild:
		out.push_back(join_rel(exe_dir, "engine/" + f));
		out.push_back(join_rel(exe_dir, f));
		break;
	case ExeLayout::InTreeBuildSubdir:
		out.push_back(join_rel(exe_dir, "../engine/" + f));
		break;
	case ExeLayout::Other:
		out.push_back(join_rel(exe_dir, f));
		out.push_back(join_rel(exe_dir, "../share/cinder/" + f));
		out.push_back(join_rel(exe_dir, "engine/" + f));
		break;
	}
	return out;
}

/* Candidate r9700_ops.hsaco paths in probe order. */
inline std::vector<std::string> hsaco_candidates(const std::string &exe_dir)
{
	return metallib_candidates(exe_dir, artifact_paths_detail::kHsacoName);
}

/* Candidate Web UI static root directories in probe order; never derived from cwd. */
inline std::vector<std::string> webui_dir_candidates(const std::string &raw_exe_dir)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	if (raw_exe_dir.empty())
		return out;
	const std::string exe_dir = strip_trailing_slashes(raw_exe_dir);
	switch (classify_exe_dir(exe_dir)) {
	case ExeLayout::Installed:
		/* <prefix>/libexec/cinder -> <prefix>/share/cinder/ui */
		out.push_back(join_rel(exe_dir, "../../share/cinder/ui"));
		break;
	case ExeLayout::InTreeBuild:
		/* <repo>/build -> <repo>/build/share/cinder/ui */
		out.push_back(join_rel(exe_dir, "share/cinder/ui"));
		break;
	case ExeLayout::InTreeBuildSubdir:
		/* <repo>/build/asan -> <repo>/build/share/cinder/ui */
		out.push_back(join_rel(exe_dir, "../share/cinder/ui"));
		break;
	case ExeLayout::Other:
		/* Handles <prefix>/bin/cinder -> <prefix>/share/cinder/ui and relocated builds */
		out.push_back(join_rel(exe_dir, "../share/cinder/ui"));
		out.push_back(join_rel(exe_dir, "share/cinder/ui"));
		break;
	}
	return out;
}

/* Canonical external macnv SDK prefix candidates (never derived from cwd). */
inline std::vector<std::string> macnv_prefix_candidates(const std::string &env_macnv_home,
							const std::string &env_home)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	auto push_unique = [&](const std::string &cand) {
		if (cand.empty())
			return;
		const std::string clean = strip_trailing_slashes(cand);
		for (const auto &cur : out) {
			if (cur == clean)
				return;
		}
		out.push_back(clean);
	};
	if (!env_macnv_home.empty())
		push_unique(env_macnv_home);
	if (!env_home.empty())
		push_unique(join_rel(strip_trailing_slashes(env_home), ".local/macnv"));
	push_unique("/opt/macnv");
	push_unique("/opt/homebrew/opt/macnv/libexec");
	push_unique("/usr/local/opt/macnv/libexec");
	return out;
}

/* Candidate libcuda.dylib paths under external macnv SDK prefixes. */
inline std::vector<std::string> macnv_cuda_lib_candidates(const std::string &env_macnv_home,
							  const std::string &env_home)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	for (const auto &pfx : macnv_prefix_candidates(env_macnv_home, env_home))
		out.push_back(join_rel(pfx, std::string("lib/") + kCudaLibName));
	return out;
}

/* Environment override for libcuda.dylib: CINDER_CUDA_LIB takes precedence over MACNV_CUDA_LIB. */
inline std::string resolve_env_cuda_lib()
{
	if (const char *env = std::getenv("CINDER_CUDA_LIB"); env && env[0] != '\0')
		return std::string(env);
	if (const char *env = std::getenv("MACNV_CUDA_LIB"); env && env[0] != '\0')
		return std::string(env);
	return {};
}

/* Executable-relative candidate libcuda.dylib paths in probe order; empty when exe_dir is empty. */
inline std::vector<std::string> cuda_lib_candidates(const std::string &raw_exe_dir)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	if (raw_exe_dir.empty())
		return out;
	const std::string exe_dir = strip_trailing_slashes(raw_exe_dir);
	const std::string lib = kCudaLibName;
	switch (classify_exe_dir(exe_dir)) {
	case ExeLayout::Installed:
		out.push_back(join_rel(exe_dir, "../../lib/" + lib));
		break;
	case ExeLayout::InTreeBuild:
		out.push_back(join_rel(exe_dir, "lib/" + lib));
		out.push_back(join_rel(exe_dir, lib));
		break;
	case ExeLayout::InTreeBuildSubdir:
		out.push_back(join_rel(exe_dir, "../lib/" + lib));
		out.push_back(join_rel(exe_dir, "../" + lib));
		break;
	case ExeLayout::Other:
		out.push_back(join_rel(exe_dir, lib));
		out.push_back(join_rel(exe_dir, "../lib/" + lib));
		out.push_back(join_rel(exe_dir, "lib/" + lib));
		break;
	}
	return out;
}

/* Candidate cuda_sm<XY>_ops.cubin paths in probe order, falling back to cuda_sm86_ops.cubin. */
inline std::vector<std::string> cubin_candidates(const std::string &exe_dir,
						 int cc_major = 8,
						 int cc_minor = 6)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	if (exe_dir.empty())
		return out;
	if (cc_major > 0 && cc_minor >= 0 && cc_major <= 99 && cc_minor <= 9 &&
	    !(cc_major == 8 && cc_minor == 6)) {
		char sm_name[64];
		std::snprintf(sm_name, sizeof(sm_name), "cuda_sm%d%d_ops.cubin", cc_major, cc_minor);
		std::vector<std::string> primary = metallib_candidates(exe_dir, sm_name);
		out.insert(out.end(), primary.begin(), primary.end());
	}
	std::vector<std::string> fallback = metallib_candidates(exe_dir, kDefaultCubin);
	out.insert(out.end(), fallback.begin(), fallback.end());
	return out;
}

/* First readable candidate, or empty when none exists. */
inline std::string first_readable(const std::vector<std::string> &candidates)
{
	for (const auto &p : candidates) {
		if (::access(p.c_str(), R_OK) == 0)
			return p;
	}
	return {};
}

} // namespace cinder::engine
