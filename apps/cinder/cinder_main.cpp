/*
 * Cinder CLI: src/cli/cinder_main.cpp
 *
 * Unified native C++20 entrypoint (`cinder <command> [args...]`) for Cinder's
 * dual-GPU Metal 4 + AMD RDNA LLM inference engine, model manager, and
 * mechanistic interpretability suite (powered by external macrdna).
 */

#include "cli/cinder_bench.h"
#include "cli/cinder_calibrate.h"
#include "cli/cinder_chat.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_doctor.h"
#include "cli/cinder_launch.h"
#include "cli/cinder_mcp.h"
#include "cli/cinder_merge.h"
#include "cli/cinder_models.h"
#include "cli/cinder_quantize.h"
#include "cli/cinder_paths.h"
#include "cli/cinder_router.h"
#include "cli/cinder_scope.h"
#include "cli/cinder_service.h"
#include "cli/cinder_speak.h"
#include "cli/cinder_transcribe.h"
#include "base/json.h"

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
	std::printf("Cinder — heterogeneous Apple Silicon Metal 4 + AMD RDNA LLM engine\n"
	            "\n"
	            "Usage: cinder <command> [args...]\n"
	            "\n"
	            "Inference & Chat:\n"
	            "  serve   [MODEL|--router] ...  Start OpenAI/Anthropic HTTP/SSE server "
	            "(single-model or --router)\n"
	            "  chat    <MODEL|--url U> ...   Interactive streaming chat (managed server or "
	            "--url)\n"
	            "  infer   [MODEL] [flags...]    Run single-shot / parity CLI inference\n"
	            "  transcribe <FILE> [flags...]  Transcribe or translate audio via Whisper or "
	            "Parakeet (local or --server)\n"
	            "  speak   [TEXT] [flags...]     Synthesize speech via Qwen3-TTS "
	            "(local or --server)\n"
	            "  bench   <MODEL|--url U> ...   Benchmark prefill/decode throughput across "
	            "modes & lengths\n"
	            "  launch  <agent> [MODEL] ...   Launch Claude Code, Codex, OpenCode, Pi, or "
	            "OMP against Cinder\n"
	            "  scope   <subcmd> [...]        Cinder Scope: status, switch, traces, "
	            "experts, import, concept, jlens, jobs\n"
	            "  mcp     [--url U] [--read-only] Run an MCP stdio server exposing Cinder "
	            "models, status & inference\n"
	            "\n"
	            "Models:\n"
	            "  pull    <repo[@rev]> [...]    Download GGUF/MLX/FP8/NVFP4/EXL3 model from "
	            "Hugging Face into cache\n"
	            "  models  [list|path|rm] [...]  Manage locally cached models\n"
	            "  info    <MODEL> [options]     Inspect checkpoint memory footprint & "
	            "auto-fit placement\n"
	            "  merge   <MODEL> --lora ...    Merge LoRA adapter(s) into a safetensors "
	            "checkpoint offline\n"
	            "  quantize <MODEL> -f <FMT> ... Quantize a safetensors or GGUF checkpoint "
	            "offline (no Python)\n"

	            "  (serve/chat/infer auto-pull uncached owner/repo[@rev][:quant]; opt out with "
	            "--no-pull or CINDER_NO_AUTO_PULL=1)\n"
	            "\n"
	            "Services & Diagnostics:\n"
	            "  top     [options...]          Live terminal monitor for Metal/R9700 "
	            "hardware, models, and slots\n"
	            "  calibrate [MODEL|show|reset]  Auto-tune Metal, R9700, TB5, and model "
	            "settings for this host\n"
	            "  doctor  [--json]              Verify host, Cinder prefix, macrdna SDK, and "
	            "macrdnad\n"
	            "  service <install|status|...>  Manage macOS launchd LaunchAgents "
	            "(cinder-serve, dock-agent)\n"
	            "  logs    [service] [-n N] [-f] View LaunchAgent logs under "
	            "~/Library/Logs/Cinder\n"
	            "  version [--json]              Print version, install prefix, and detected "
	            "macrdna SDK\n"
	            "\n"
	            "AMD eGPU driver commands (daemon, status, power, gpu, runtime, exec, hipcc) "
	            "live in `macrdna`.\n"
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
	if (const char *env = std::getenv("MACRDNA_SOCKET"); !env || env[0] == '\0') {
		std::string sock = default_socket_path();
		::setenv("MACRDNA_SOCKET", sock.c_str(), 1);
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

	static const char *const kModelFlags[] = {"--model",         "-m",
	                                          "--draft-model",   "--mtp-model",
	                                          "--dflash2-model", "--eagle3-model"};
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
	const std::string build_id = cinder_build_id();
	const std::string macrdna_pfx = find_macrdna_prefix();

	if (json_out) {
		JsonValue root = JsonValue::make_object();
		root["version"] = ver;
		root["build_id"] = build_id;
		root["layout"] = (paths.mode == LayoutMode::Installed) ? "installed" : "in-tree";
		root["root"] = paths.root;
		root["exe"] = paths.exe_path;
		JsonValue runtimes = JsonValue::make_array();
		InstallManifest manifest;
		if (!paths.manifest_path.empty() &&
		    load_install_manifest(paths.manifest_path, manifest) == 0 &&
		    !manifest.runtimes.empty()) {
			for (const auto &rt : manifest.runtimes)
				runtimes.push_back(rt.name);
		} else {
			runtimes.push_back("core");
		}
		root["runtimes"] = std::move(runtimes);
		if (!macrdna_pfx.empty())
			root["macrdna_prefix"] = macrdna_pfx;
		else
			root["macrdna_prefix"] = nullptr;
		std::string s = json_stringify(root) + "\n";
		std::fwrite(s.data(), 1u, s.size(), stdout);
		return 0;
	}

	std::printf("cinder %s (build %s, %s: %s)\n", ver.c_str(), build_id.c_str(),
	            paths.mode == LayoutMode::Installed ? "prefix" : "in-tree", paths.root.c_str());
	if (!macrdna_pfx.empty())
		std::printf("macrdna: %s\n", macrdna_pfx.c_str());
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
		int rc = probe_macrdnad(sock);
		if (rc != 0) {
			std::string msg = format_daemon_unavailable_error(sock, rc);
			std::fwrite(msg.data(), 1u, msg.size(), stderr);
			return 1;
		}
	}
	export_engine_env(paths);
	return exec_binary(find_libexec_binary(paths, bin_name), args);
}

int cmd_top(const InstallPaths &paths, const std::vector<std::string> &sub_args)
{
	const std::string bin = find_libexec_binary(paths, "cinder-tui");
	if (::access(bin.c_str(), X_OK) != 0) {
		std::fprintf(
			stderr,
			"cinder: 'cinder-tui' binary not found at %s; build it with 'make tui'\n",
			bin.c_str());
		return 1;
	}
	std::vector<std::string> args;
	args.reserve(sub_args.size() + 1u);
	args.push_back("top");
	args.insert(args.end(), sub_args.begin(), sub_args.end());
	return exec_binary(bin, args);
}

const char *moved_to_macrdna_subcmd(const std::string &cmd)
{
	if (cmd == "daemon")  return "daemon";
	if (cmd == "status" || cmd == "stat") return "status";
	if (cmd == "power")   return "power";
	if (cmd == "runtime") return "runtime";
	if (cmd == "exec")    return "exec";
	if (cmd == "hipcc")   return "hipcc";
	if (cmd == "gpu")     return "gpu";
	return nullptr;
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
	if (cmd == "serve") {
		for (const auto &a : sub_args) {
			if (a == "--")
				break;
			if (a == "--router" || a == "--router-config" || a.rfind("--router-config=", 0u) == 0u)
				return cmd_serve_router(paths, sub_args);
		}
		return cmd_engine_passthrough(paths, "cinder-serve", sub_args);
	}
	if (cmd == "chat")
		return cmd_chat(paths, sub_args);
	if (cmd == "infer")
		return cmd_engine_passthrough(paths, "cinder-infer", sub_args);
	if (cmd == "transcribe")
		return cmd_transcribe(paths, sub_args);
	if (cmd == "speak")
		return cmd_speak(paths, sub_args);
	if (cmd == "bench")
		return cmd_bench(paths, sub_args);
	if (cmd == "launch")
		return cmd_launch(paths, sub_args);
	if (cmd == "scope")
		return cmd_scope(paths, sub_args);
	if (cmd == "mcp")
		return cmd_mcp(paths, sub_args);
	if (cmd == "pull")
		return cmd_pull(paths, sub_args);
	if (cmd == "models")
		return cmd_models(paths, sub_args);
	if (cmd == "info")
		return cmd_info(paths, sub_args);
	if (cmd == "merge")
		return cmd_merge(paths, sub_args);
	if (cmd == "quantize")
		return cmd_quantize(paths, sub_args);
	if (cmd == "top")
		return cmd_top(paths, sub_args);
	if (cmd == "calibrate")
		return run_calibrate_command(paths, sub_args);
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

	if (const char *moved = moved_to_macrdna_subcmd(cmd)) {
		std::fprintf(stderr,
			     "cinder: '%s' moved to macrdna — run 'macrdna %s' instead.\n",
			     cmd.c_str(), moved);
		return 2;
	}

	std::fprintf(stderr, "cinder: unknown command '%s'\nRun 'cinder --help' for usage.\n",
		     cmd.c_str());
	return 2;
}
