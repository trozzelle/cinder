/*
 * Cinder CLI: src/cli/cinder_hipcc.h
 *
 * Native macOS arm64 hipcc driver compiling AMDGPU HSACO objects via
 * Homebrew LLVM/LLD and Cinder's ROCm 7.0 sysroot.
 */
#ifndef CINDER_CLI_HIPCC_H
#define CINDER_CLI_HIPCC_H

#include "cli/cinder_paths.h"

#include <functional>
#include <string>
#include <vector>

namespace cinder::cli {

struct HipccPlan {
	std::string              clang_path;
	std::string              lld_bin_dir;
	std::string              rocm_path;
	std::string              device_lib_path;
	std::vector<std::string> clang_argv;
};

int build_hipcc_plan(const InstallPaths &paths,
		     const std::vector<std::string> &user_args,
		     HipccPlan &out,
		     std::string &err,
		     std::function<bool(const std::string &)> is_exec = nullptr,
		     std::function<bool(const std::string &)> file_exists = nullptr);

int cmd_hipcc(const InstallPaths &paths, const std::vector<std::string> &args);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_HIPCC_H */
