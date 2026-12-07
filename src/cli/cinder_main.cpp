/*
 * Cinder CLI: src/cli/cinder_main.cpp
 *
 * Unified native C++20 entrypoint (`cinder <command> [args...]`) resolving
 * runtime binaries, libraries, and shaders relative to its installation prefix.
 */

#include "cli/cinder_chat.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_doctor.h"
#include "cli/cinder_gpu.h"
#include "cli/cinder_hipcc.h"
#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_power.h"
#include "cli/cinder_runtime.h"
#include "cli/cinder_scope.h"
#include "cli/cinder_service.h"
#include "json.h"

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder::cli {
namespace {

void print_usage()
{
	std::printf(
		"Cinder — zero-SIP userspace AMD RDNA 4 runtime & dual-GPU LLM engine\n"
		"\n"
		"Usage: cinder <command> [args...]\n"
		"\n"
		"Inference & Chat:\n"
		"  serve   [MODEL] [flags...]    Start OpenAI-compatible HTTP/SSE server\n"
		"  chat    <MODEL|--url U> ...   Interactive streaming chat (managed server or --url)\n"
		"  infer   [MODEL] [flags...]    Run single-shot / parity CLI inference\n"
		"  scope   <subcmd> [...]        Cinder Scope: status, switch, traces, experts, import, concept, jlens, jobs\n"
		"\n"
		"Models:\n"
		"  pull    <repo[@rev]> [...]    Download GGUF/MLX/FP8/NVFP4/EXL3 model from Hugging Face into cache\n"
		"  models  [list|path|rm] [...]  Manage locally cached models\n"
		"  (serve/chat/infer auto-pull uncached owner/repo[@rev][:quant]; opt out with --no-pull or CINDER_NO_AUTO_PULL=1)\n"
		"\n"
		"Daemon, Services & Diagnostics:\n"
		"  daemon  [flags...]            Run cinderd userspace GPU daemon in foreground\n"
		"  gpu     <status|run|submit|...> Schedule Metal & R9700 GPU workloads (FIFO + auto-yield)\n"
		"  status  [flags...]            Show live GPU sensors, VRAM, DART & clients (alias: stat)\n"
		"  power   [show|set|reset] ...  View or set R9700 power cap and OverDrive fan/acoustic limits\n"
		"  doctor  [--json]              Verify SIP, TinyGPU.app, R9700, cinderd, and prefix\n"
		"  service <install|status|...>  Manage macOS launchd LaunchAgents\n"
		"  logs    [service] [-n N] [-f] View LaunchAgent logs under ~/Library/Logs/Cinder\n"
		"\n"
		"Compatibility Runtimes & Tooling:\n"
		"  runtime <list|install|remove> Manage optional GPU runtimes (hip, hsa, radv, ...)\n"
		"  exec    <vulkan|hip|hsa|loom> -- <cmd...>\n"
		"                                Run an external command with Cinder GPU runtime env\n"
		"  hipcc   [args...]             Compile gfx1201 HSACO kernels via LLVM + ROCm sysroot\n"
		"  version [--json]              Print version, install prefix, and installed runtimes\n"
		"\n"
		"Run `cinder <command> --help` for command-specific options.\n");
}

int exec_binary(const std::string &bin_path, const std::vector<std::string> &args)
{
	if (::access(bin_path.c_str(), X_OK) != 0) {
		std::fprintf(stderr, "cinder: executable not found or not executable: %s\n",
			     bin_path.c_str());
		return 127;
	}
	std::vector<char *> cargv;
	cargv.reserve(args.size() + 2u);
	cargv.push_back(const_cast<char *>(bin_path.c_str()));
	for (const auto &a : args)
		cargv.push_back(const_cast<char *>(a.c_str()));
	cargv.push_back(nullptr);
	::execv(bin_path.c_str(), cargv.data());
	std::fprintf(stderr, "cinder: failed to exec %s: %s\n",
		     bin_path.c_str(), std::strerror(errno));
	return 127;
}

bool args_request_help(const std::vector<std::string> &args)
{
	for (const auto &a : args) {
		if (a == "-h" || a == "--help")
			return true;
		if (a == "--")
			break;
	}
	return false;
}

std::string extract_socket_arg(const std::vector<std::string> &args)
{
	for (size_t i = 0u; i < args.size(); ++i) {
		if (args[i] == "--socket" && i + 1u < args.size())
			return args[i + 1u];
		if (args[i].rfind("--socket=", 0u) == 0u)
			return args[i].substr(9u);
	}
	return default_socket_path();
}

void export_engine_env(const InstallPaths &paths)
{
	if (const char *env = std::getenv("CINDER_HIP_LIB"); !env || env[0] == '\0') {
		std::string hip = find_hip_library(paths);
		if (!hip.empty())
			::setenv("CINDER_HIP_LIB", hip.c_str(), 1);
	}
	if (const char *env = std::getenv("CINDER_HSACO"); !env || env[0] == '\0') {
		std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			::setenv("CINDER_HSACO", hsaco.c_str(), 1);
	}
	if (const char *env = std::getenv("CINDER_SOCKET"); !env || env[0] == '\0') {
		std::string sock = default_socket_path();
		::setenv("CINDER_SOCKET", sock.c_str(), 1);
	}
}

/* Convert optional leading positional MODEL arg into `--model MODEL` and resolve cached model IDs
 * (e.g., owner/repo:Q4_K_M) into local paths. With allow_auto_pull, uncached Hugging Face
 * references (owner/repo[@rev][:quant]) are pulled first; *pull_failed is set when such a pull was
 * attempted and failed (the error is already printed). */
std::vector<std::string> normalize_and_resolve_model_args(const InstallPaths &paths,
							  const std::vector<std::string> &args,
							  bool allow_auto_pull,
							  bool *pull_failed)
{
	std::vector<std::string> out;
	out.reserve(args.size() + 1u);
	size_t start = 0u;
	if (!args.empty() && !args[0].empty() && args[0][0] != '-') {
		out.push_back("--model");
		out.push_back(args[0]);
		start = 1u;
	}
	for (size_t i = start; i < args.size(); ++i)
		out.push_back(args[i]);

	const std::string models_dir = default_models_dir();
	/* Returns false when an attempted pull failed. */
	auto resolve_in_place = [&](std::string &value) -> bool {
		bool attempted = false;
		std::string perr;
		const std::string resolved =
			resolve_or_pull_model_arg(paths, value, models_dir, allow_auto_pull, &attempted, &perr);
		if (!resolved.empty()) {
			value = resolved;
			return true;
		}
		if (attempted) {
			std::fprintf(stderr, "cinder: %s\n", perr.c_str());
			return false;
		}
		return true;
	};

	static const char *const kModelFlags[] = {"--model", "-m", "--draft-model", "--mtp-model"};
	for (size_t i = 0u; i < out.size(); ++i) {
		if (out[i] == "--")
			break;
		bool handled = false;
		for (const char *flag : kModelFlags) {
			const size_t flen = std::strlen(flag);
			if (out[i] == flag && i + 1u < out.size()) {
				if (!resolve_in_place(out[i + 1u])) {
					*pull_failed = true;
					return out;
				}
				++i;
				handled = true;
			} else if (out[i].size() > flen && out[i].compare(0u, flen, flag) == 0 && out[i][flen] == '=') {
				std::string val = out[i].substr(flen + 1u);
				if (!resolve_in_place(val)) {
					*pull_failed = true;
					return out;
				}
				out[i] = std::string(flag) + "=" + val;
				handled = true;
			}
			if (handled)
				break;
		}
	}
	return out;
}

int cmd_version(const InstallPaths &paths, const std::vector<std::string> &args)
{
	bool json_out = false;
	for (const auto &a : args) {
		if (a == "--json") {
			json_out = true;
		} else if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder version [--json]\n");
			return 0;
		} else {
			std::fprintf(stderr, "cinder version: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}

	const std::string ver = read_cinder_version(paths);
	InstallManifest manifest;
	const bool has_manifest = (load_install_manifest(paths.manifest_path, manifest) == 0);

	if (json_out) {
		JsonValue root = JsonValue::make_object();
		root["version"] = ver;
		root["layout"]  = (paths.mode == LayoutMode::Installed) ? "installed" : "in-tree";
		root["root"]    = paths.root;
		root["exe"]     = paths.exe_path;
		JsonValue rts = JsonValue::make_array();
		if (has_manifest) {
			for (const auto &r : manifest.runtimes)
				rts.push_back(r.name);
		}
		root["runtimes"] = std::move(rts);
		std::string s = json_stringify(root) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
		return 0;
	}

	std::printf("cinder %s (%s: %s)\n",
		    ver.c_str(),
		    paths.mode == LayoutMode::Installed ? "prefix" : "in-tree",
		    paths.root.c_str());
	if (has_manifest && !manifest.runtimes.empty()) {
		std::printf("runtimes:");
		for (const auto &r : manifest.runtimes)
			std::printf(" %s", r.name.c_str());
		std::printf("\n");
	}
	return 0;
}

int cmd_engine_passthrough(const InstallPaths &paths,
			   const char *bin_name,
			   const std::vector<std::string> &raw_args)
{
	/* --no-pull is consumed here (the engine binaries do not know it); stop at `--`. */
	bool no_pull = false;
	std::vector<std::string> stripped;
	stripped.reserve(raw_args.size());
	for (size_t i = 0u; i < raw_args.size(); ++i) {
		if (raw_args[i] == "--") {
			stripped.insert(stripped.end(), raw_args.begin() + static_cast<std::ptrdiff_t>(i), raw_args.end());
			break;
		}
		if (raw_args[i] == "--no-pull")
			no_pull = true;
		else
			stripped.push_back(raw_args[i]);
	}

	bool pull_failed = false;
	const bool allow_auto_pull = !no_pull && !args_request_help(stripped);
	const std::vector<std::string> args =
		normalize_and_resolve_model_args(paths, stripped, allow_auto_pull, &pull_failed);
	if (pull_failed)
		return 1;
	if (!args_request_help(args) && engine_args_require_hip(args)) {
		const std::string sock = default_socket_path();
		int rc = probe_cinderd(sock);
		if (rc != 0) {
			std::string msg = format_daemon_unavailable_error(sock, rc);
			std::fwrite(msg.data(), 1u, msg.size(), stderr);
			return 1;
		}
	}
	export_engine_env(paths);
	return exec_binary(find_libexec_binary(paths, bin_name), args);
}

/* Set `name` to `value` unless the caller already exported a non-empty value. */
void setenv_keep_caller(const char *name, const std::string &value)
{
	if (const char *cur = std::getenv(name); cur && cur[0] != '\0')
		return;
	::setenv(name, value.c_str(), 1);
}

/* Directories searched by name for `cinder exec` children, in lookup order. */
std::vector<std::string> exec_path_dirs(const InstallPaths &paths)
{
	std::vector<std::string> dirs;
	if (paths.mode == LayoutMode::InTree) {
		dirs.push_back(paths.bin_dir + "/hip");
		dirs.push_back(paths.bin_dir + "/llama-vulkan/bin");
		dirs.push_back(paths.root + "/third_party/hrx-system/build-cinder/loom/src/loom/tools/loom-serve");
		dirs.push_back(paths.root + "/third_party/hrx-system/build-cinder/libamdf/tool/amdf-info");
	}
	if (!paths.libexec_dir.empty())
		dirs.push_back(paths.libexec_dir);
	return dirs;
}

int cmd_exec(const InstallPaths &paths, const std::vector<std::string> &args)
{
	if (args.empty() || args[0] == "-h" || args[0] == "--help") {
		std::printf("Usage: cinder exec <vulkan|hip|hsa|loom> -- <command> [args...]\n");
		return 0;
	}
	const std::string runtime = args[0];
	size_t cmd_idx = 1u;
	if (cmd_idx < args.size() && args[cmd_idx] == "--")
		++cmd_idx;
	if (runtime != "vulkan" && runtime != "radv" &&
	    runtime != "hip" && runtime != "hsa" && runtime != "loom") {
		std::fprintf(stderr, "cinder exec: unknown runtime '%s' (expected vulkan|hip|hsa|loom)\n",
			     runtime.c_str());
		return 2;
	}
	if (cmd_idx >= args.size()) {
		std::fprintf(stderr, "cinder exec: missing command after '%s'\n", runtime.c_str());
		return 2;
	}

	const std::string sock = default_socket_path();
	int rc = probe_cinderd(sock);
	if (rc != 0) {
		std::string msg = format_daemon_unavailable_error(sock, rc);
		std::fwrite(msg.data(), 1u, msg.size(), stderr);
		return 1;
	}
	::setenv("CINDER_SOCKET", sock.c_str(), 1);

	if (runtime == "vulkan" || runtime == "radv") {
		const std::string icd = find_vulkan_icd(paths);
		if (icd.empty()) {
			std::fprintf(stderr, "cinder exec: Mesa RADV Vulkan ICD is not installed.\n"
					     "Install it with: cinder runtime install radv  (or 'make radv')\n");
			return 1;
		}
		::setenv("VK_DRIVER_FILES", icd.c_str(), 1);
		::setenv("VK_ICD_FILENAMES", icd.c_str(), 1);
	} else if (runtime == "hip") {
		const std::string hip = find_hip_library(paths);
		if (hip.empty()) {
			std::fprintf(stderr, "cinder exec: libamdhip64.dylib is not installed.\n"
					     "Install it with: cinder runtime install hip  (or 'make hip')\n");
			return 1;
		}
		setenv_keep_caller("CINDER_HIP_LIB", hip);
		setenv_keep_caller("CINDER_ROCM_PATH", paths.rocm_sysroot);
		const std::string hsaco = find_hsaco_file(paths);
		if (!hsaco.empty())
			setenv_keep_caller("CINDER_HSACO", hsaco);
	} else if (runtime == "hsa") {
		const std::string hsa = find_hsa_library(paths);
		if (hsa.empty()) {
			std::fprintf(stderr, "cinder exec: libhsa-runtime64 is not installed.\n"
					     "Install it with: cinder runtime install hsa  (or 'make hsa')\n");
			return 1;
		}
		setenv_keep_caller("CINDER_HSA_LIB", hsa);
		size_t slash = hsa.rfind('/');
		if (slash != std::string::npos) {
			std::string dir = hsa.substr(0u, slash);
			if (const char *cur = std::getenv("DYLD_LIBRARY_PATH"); cur && cur[0] != '\0')
				dir += std::string(":") + cur;
			::setenv("DYLD_LIBRARY_PATH", dir.c_str(), 1);
		}
	} else if (runtime == "loom") {
		/* CINDER_SOCKET and libexec_dir PATH exported below for loom-serve/amdf-info */
	} else {
		std::fprintf(stderr, "cinder exec: unknown runtime '%s' (expected vulkan|hip|hsa|loom)\n",
			     runtime.c_str());
		return 2;
	}

	/* Prepend bundled tool dirs (hrx-info, llama-bench, loom-serve, amdf-info) to PATH so they resolve by name. */
	{
		std::string new_path;
		for (const auto &dir : exec_path_dirs(paths)) {
			if (!new_path.empty())
				new_path += ':';
			new_path += dir;
		}
		if (const char *cur = std::getenv("PATH"); cur && cur[0] != '\0') {
			if (!new_path.empty())
				new_path += ':';
			new_path += cur;
		}
		if (!new_path.empty())
			::setenv("PATH", new_path.c_str(), 1);
	}

	std::vector<char *> cargv;
	cargv.reserve(args.size() - cmd_idx + 1u);
	for (size_t i = cmd_idx; i < args.size(); ++i)
		cargv.push_back(const_cast<char *>(args[i].c_str()));
	cargv.push_back(nullptr);

	::execvp(cargv[0], cargv.data());
	std::fprintf(stderr, "cinder exec: failed to exec '%s': %s\n",
		     cargv[0], std::strerror(errno));
	return 127;
}

} /* namespace */
} /* namespace cinder::cli */

int main(int argc, char **argv)
{
	using namespace cinder::cli;

	if (argc < 2) {
		print_usage();
		return 0;
	}

	const InstallPaths paths = resolve_current_install_paths();
	const std::string cmd(argv[1]);
	std::vector<std::string> sub_args;
	for (int i = 2; i < argc; ++i)
		sub_args.emplace_back(argv[i]);

	if (cmd == "-h" || cmd == "--help" || cmd == "help") {
		print_usage();
		return 0;
	}
	if (cmd == "--version" || cmd == "-V" || cmd == "version")
		return cmd_version(paths, sub_args);
	if (cmd == "daemon")
		return exec_binary(find_libexec_binary(paths, "cinderd"), sub_args);
	if (cmd == "gpu")
		return cmd_gpu(paths, sub_args);
	if (cmd == "status" || cmd == "stat") {
		if (!args_request_help(sub_args)) {
			const std::string sock = extract_socket_arg(sub_args);
			int rc = probe_cinderd(sock);
			if (rc != 0) {
				std::string msg = format_daemon_unavailable_error(sock, rc);
				std::fwrite(msg.data(), 1u, msg.size(), stderr);
				return 1;
			}
		}
		return exec_binary(find_libexec_binary(paths, "cinder-stat"), sub_args);
	}
	if (cmd == "power")
		return cmd_power(paths, sub_args);
	if (cmd == "serve")
		return cmd_engine_passthrough(paths, "cinder-serve", sub_args);
	if (cmd == "chat")
		return cmd_chat(paths, sub_args);
	if (cmd == "infer")
		return cmd_engine_passthrough(paths, "cinder-infer", sub_args);
	if (cmd == "scope")
		return cmd_scope(paths, sub_args);
	if (cmd == "pull")
		return cmd_pull(paths, sub_args);
	if (cmd == "models")
		return cmd_models(paths, sub_args);
	if (cmd == "doctor")
		return cmd_doctor(paths, sub_args);
	if (cmd == "service") {
		if (!sub_args.empty() && sub_args[0] == "install") {
			const std::string models_dir = default_models_dir();
			for (size_t i = 1u; i < sub_args.size(); ++i) {
				if (sub_args[i] == "--")
					break;
				if (sub_args[i] == "--model" && i + 1u < sub_args.size()) {
					const std::string resolved = resolve_model_arg(sub_args[i + 1u], models_dir);
					if (!resolved.empty())
						sub_args[i + 1u] = resolved;
					++i;
				} else if (sub_args[i].rfind("--model=", 0u) == 0u) {
					const std::string val = sub_args[i].substr(8u);
					const std::string resolved = resolve_model_arg(val, models_dir);
					if (!resolved.empty())
						sub_args[i] = "--model=" + resolved;
				}
			}
		}
		return cmd_service(paths, sub_args);
	}
	if (cmd == "logs")
		return cmd_logs(paths, sub_args);
	if (cmd == "runtime")
		return cmd_runtime(paths, sub_args);
	if (cmd == "exec")
		return cmd_exec(paths, sub_args);
	if (cmd == "hipcc")
		return cmd_hipcc(paths, sub_args);

	std::fprintf(stderr, "cinder: unknown command '%s'\nRun 'cinder --help' for usage.\n",
		     cmd.c_str());
	return 2;
}
