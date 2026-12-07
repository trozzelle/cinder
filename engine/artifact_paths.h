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
inline const char kHrxHipDir[]  = "third_party/hrx-system/build-cinder/libhrx/src/binding/hip";
inline const char kCudaLibName[]     = "libcinder_cuda.dylib";
inline const char kDefaultCubin[]    = "cuda_sm86_ops.cubin";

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

/* Candidate libamdhip64.dylib paths in probe order; empty when exe_dir is empty. */
inline std::vector<std::string> hip_lib_candidates(const std::string &raw_exe_dir)
{
	using namespace artifact_paths_detail;
	std::vector<std::string> out;
	if (raw_exe_dir.empty())
		return out;
	const std::string exe_dir = strip_trailing_slashes(raw_exe_dir);
	const std::string lib = kHipLibName;
	const std::string hrx = std::string(kHrxHipDir) + "/" + lib;
	switch (classify_exe_dir(exe_dir)) {
	case ExeLayout::Installed:
		out.push_back(join_rel(exe_dir, "../../lib/" + lib));
		break;
	case ExeLayout::InTreeBuild:
		out.push_back(join_rel(exe_dir, "hip/" + lib));
		out.push_back(join_rel(exe_dir, lib));
		out.push_back(join_rel(exe_dir, "../" + hrx));
		break;
	case ExeLayout::InTreeBuildSubdir:
		out.push_back(join_rel(exe_dir, "../hip/" + lib));
		out.push_back(join_rel(exe_dir, "../../" + hrx));
		break;
	case ExeLayout::Other:
		out.push_back(join_rel(exe_dir, lib));
		out.push_back(join_rel(exe_dir, "../lib/" + lib));
		out.push_back(join_rel(exe_dir, "hip/" + lib));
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

/* Candidate libcinder_cuda.dylib paths in probe order; empty when exe_dir is empty. */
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
