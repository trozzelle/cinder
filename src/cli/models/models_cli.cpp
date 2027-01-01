/*
 * Cinder CLI: src/cli/models/models_cli.cpp
 *
 * CLI subcommand handlers for `cinder pull`, `cinder models`, and `cinder info`.
 */

#include "cli/cinder_models.h"
#include "cli/models/internal/models_internal.h"
#include "base/json.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_paths.h"
#include "core/engine_options.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "fit/quant_isq.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace cinder::cli
{
namespace
{

using models_detail::format_human_bytes;
using models_detail::pull_hf_model_impl;

void print_pull_usage()
{
	std::printf("Usage: cinder pull <owner/repo[@rev]> [options]\n"
	            "\n"
	            "Options:\n"
	            "  --file <pattern>   Select GGUF file/quant pattern (required when multiple "
	            "quants exist)\n"
	            "  --dir <path>       Override local model cache directory (default: "
	            "$CINDER_MODELS_DIR or ~/.cache/cinder/models)\n"
	            "  --token <token>    Hugging Face auth token (or set HF_TOKEN / "
	            "~/.cache/huggingface/token)\n"
	            "  -h, --help         Show this help\n");
}

void print_models_usage()
{
	const std::string policy_list = join_canonical_names(canonical_auto_policy_names(), " | ");
	std::printf("Usage: cinder models [list [--fit] [--auto-policy <p>] [--json] | path <id> | "
	            "rm <id>] [--dir <path>]\n"
	            "\n"
	            "Subcommands:\n"
	            "  list [--fit] [--json]  List cached models (default); --fit adds "
	            "auto-placement & memory fit\n"
	            "  path <id>              Print resolved local entry path for a cached model\n"
	            "  rm <id>                Remove a cached model from the local store\n"
	            "\n"
	            "Options:\n"
	            "  --fit                  Inspect each model and show hardware fit & "
	            "recommended mode\n"
	            "  --auto-policy <p>      %s\n"
	            "  --dir <path>           Override local model cache directory\n"
	            "  -h, --help             Show this help\n",
	            policy_list.c_str());
}

void print_info_usage()
{
	const std::string policy_list = join_canonical_names(canonical_auto_policy_names(), " | ");
	const std::string mode_list =
		join_canonical_names(canonical_exec_mode_names_with_auto(), "|");
	const std::string kv_list = join_canonical_names(canonical_kv_type_names());
	std::printf(
		"Usage: cinder info <MODEL> [options]\n"
		"\n"
		"Inspect a local or cached model checkpoint and compute its hardware fit plan.\n"
		"\n"
		"Options:\n"
		"  --auto-policy <p>      %s\n"
		"  --mode <mode>          Evaluate an explicit mode (%s)\n"
		"  --context-len <N|auto> Context length (default: auto)\n"
		"  --weights <mode>       Load-time ISQ: none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4 "
		"(default: none)\n"
		"  --kv-type <type>       KV cache format: %s (default: f16)\n"
		"  --max-batch-size <N>   Concurrent batch slots (default: 4)\n"
		"  --dir <path>           Override local model cache directory\n"
		"  --json                 Output machine-readable JSON\n"
		"  -h, --help             Show this help\n",
		policy_list.c_str(), mode_list.c_str(), kv_list.c_str());
}

cinder::HardwareProfile probe_cli_hardware(bool skip_hip)
{
	bool hip_avail = false;
	uint64_t hip_total = 0u;
	uint64_t hip_free = 0u;
	uint64_t hip_dart = 0u;
	if (!skip_hip) {
		DaemonTelemetry tel;
		if (probe_macrdnad(default_socket_path(), &tel, 1000) == 0) {
			hip_avail = true;
			if (tel.has_mem && tel.vram_total_bytes > 0u) {
				hip_total = tel.vram_total_bytes;
				hip_free = (tel.vram_total_bytes > tel.vram_used_bytes)
				                   ? (tel.vram_total_bytes - tel.vram_used_bytes)
				                   : 0u;
			} else {
				hip_total = 32ull * 1024ull * 1024ull * 1024ull;
				hip_free = hip_total;
			}
			hip_dart = tel.dart_pool_bytes;
		}
	}
	return cinder::detect_host_hardware_profile(hip_avail, hip_total, hip_free, hip_dart);
}

} /* namespace */

int cmd_pull(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	std::string repo_spec;
	std::string file_pattern;
	std::string models_dir = default_models_dir();
	std::string cli_token;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_pull_usage();
			return 0;
		} else if (a == "--file") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder pull: --file requires an argument\n");
				return 2;
			}
			file_pattern = args[++i];
		} else if (a.rfind("--file=", 0u) == 0u) {
			file_pattern = a.substr(7u);
		} else if (a == "--dir") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder pull: --dir requires an argument\n");
				return 2;
			}
			models_dir = args[++i];
		} else if (a.rfind("--dir=", 0u) == 0u) {
			models_dir = a.substr(6u);
		} else if (a == "--token") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder pull: --token requires an argument\n");
				return 2;
			}
			cli_token = args[++i];
		} else if (a.rfind("--token=", 0u) == 0u) {
			cli_token = a.substr(8u);
		} else if (!a.empty() && a[0] == '-') {
			std::fprintf(stderr, "cinder pull: unknown option '%s'\n", a.c_str());
			return 2;
		} else if (repo_spec.empty()) {
			repo_spec = a;
		} else {
			std::fprintf(stderr, "cinder pull: unexpected argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (repo_spec.empty()) {
		print_pull_usage();
		return 2;
	}

	PullModelOptions opts;
	opts.repo_spec = repo_spec;
	opts.file_pattern = file_pattern;
	opts.models_dir = models_dir;
	opts.token = cli_token;
	opts.install_signal_handlers = true;

	CachedModel meta;
	std::vector<std::string> choices;
	std::string err;
	const int rc = pull_hf_model_impl(opts, nullptr, &meta, &choices, &err, true);
	if (rc == -EINVAL) {
		std::fprintf(stderr, "cinder pull: %s\n", err.c_str());
		return 2;
	}
	if (rc == -EAGAIN) {
		std::fprintf(stderr, "cinder pull: %s\n\nAvailable GGUF files:\n", err.c_str());
		for (const auto &ch : choices)
			std::fprintf(stderr, "  %s\n", ch.c_str());
		std::fprintf(stderr, "\nRe-run with --file, for example:\n");
		const size_t n_ex = std::min<size_t>(choices.size(), 2u);
		for (size_t i = 0u; i < n_ex; ++i)
			std::fprintf(stderr, "  cinder pull %s --file '%s'\n", repo_spec.c_str(),
			             choices[i].c_str());
		return 1;
	}
	if (rc != 0) {
		std::fprintf(stderr, "cinder pull: %s\n", err.c_str());
		return 1;
	}

	std::printf("Pulled %s (%s, %s)\nPath: %s\n", meta.id.c_str(), meta.weight_format.c_str(),
	            format_human_bytes(meta.total_bytes).c_str(), meta.entry_path.c_str());
	return 0;
}

int cmd_models(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	std::string subcmd = "list";
	std::string target_id;
	std::string models_dir = default_models_dir();
	bool json_out = false;
	bool show_fit = false;
	bool saw_subcmd = false;
	cinder::AutoPolicy policy = cinder::AutoPolicy::HipFirst;
	if (const char *ep = std::getenv("CINDER_AUTO_POLICY"); ep && ep[0] != '\0')
		(void)cinder::parse_auto_policy(ep, policy);

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_models_usage();
			return 0;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--fit") {
			show_fit = true;
		} else if (a == "--auto-policy") {
			if (i + 1u >= args.size() ||
			    !cinder::parse_auto_policy(args[i + 1u], policy)) {
				const std::string policy_list =
					join_canonical_names(canonical_auto_policy_names());
				std::fprintf(stderr,
				             "cinder models: invalid --auto-policy (expected %s)\n",
				             policy_list.c_str());
				return 2;
			}
			++i;
		} else if (a.rfind("--auto-policy=", 0u) == 0u) {
			if (!cinder::parse_auto_policy(a.substr(14u), policy)) {
				std::fprintf(stderr, "cinder models: invalid --auto-policy\n");
				return 2;
			}
		} else if (a == "--dir") {
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder models: --dir requires an argument\n");
				return 2;
			}
			models_dir = args[++i];
		} else if (a.rfind("--dir=", 0u) == 0u) {
			models_dir = a.substr(6u);
		} else if (!a.empty() && a[0] == '-') {
			std::fprintf(stderr, "cinder models: unknown option '%s'\n", a.c_str());
			return 2;
		} else if (!saw_subcmd) {
			subcmd = a;
			saw_subcmd = true;
		} else if (target_id.empty()) {
			target_id = a;
		} else {
			std::fprintf(stderr, "cinder models: unexpected argument '%s'\n",
			             a.c_str());
			return 2;
		}
	}

	if (subcmd == "list") {
		if (!target_id.empty()) {
			std::fprintf(stderr, "cinder models list: unexpected argument '%s'\n",
			             target_id.c_str());
			return 2;
		}
		const auto models = list_cached_models(models_dir);
		cinder::HardwareProfile hw;
		if (show_fit)
			hw = probe_cli_hardware(policy == cinder::AutoPolicy::MetalOnly);
		if (json_out) {
			JsonValue root = JsonValue::make_object();
			root["models_dir"] = models_dir;
			if (show_fit)
				root["auto_policy"] = cinder::auto_policy_name(policy);
			JsonValue arr = JsonValue::make_array();
			for (const auto &m : models) {
				JsonValue o = JsonValue::make_object();
				o["id"] = m.id;
				o["dir_name"] = m.dir_name;
				o["format"] = m.format;
				o["weight_format"] = m.weight_format;
				o["entry_path"] = m.entry_path;
				o["revision"] = m.revision;
				o["total_bytes"] = static_cast<int64_t>(m.total_bytes);
				o["pulled_at"] = m.pulled_at;
				if (show_fit) {
					cinder::ModelFootprint fp;
					std::string ferr;
					if (cinder::inspect_model_footprint(
						    m.entry_path, cinder::KvCacheType::F16,
						    cinder::KvCacheType::F16, fp, &ferr) == 0) {
						cinder::FitRequest freq;
						freq.policy = policy;
						const cinder::FitPlan plan =
							cinder::plan_model_fit(fp, hw, freq);
						JsonValue fit_obj;
						if (json_parse(cinder::format_fit_plan_json(fp, hw,
						                                            plan),
						               fit_obj) == 0)
							o["fit"] = std::move(fit_obj);
					} else {
						o["fit_error"] = ferr;
					}
				}
				arr.push_back(std::move(o));
			}
			root["models"] = std::move(arr);
			std::string s = json_stringify(root) + "\n";
			std::fwrite(s.data(), 1u, s.size(), stdout);
			return 0;
		}

		if (models.empty()) {
			std::printf("No cached models in %s\n"
			            "Pull one with: cinder pull <owner/repo>\n",
			            models_dir.c_str());
			return 0;
		}

		size_t id_w = 2u;
		for (const auto &m : models)
			id_w = std::max(id_w, m.id.size());
		if (show_fit) {
			std::printf("%-*s  %-6s  %-10s  %-5s  %-12s  %-7s  %s\n",
			            static_cast<int>(id_w), "ID", "FORMAT", "SIZE", "FIT", "MODE",
			            "CTX", "REASON");
			for (const auto &m : models) {
				cinder::ModelFootprint fp;
				std::string ferr;
				if (cinder::inspect_model_footprint(
					    m.entry_path, cinder::KvCacheType::F16,
					    cinder::KvCacheType::F16, fp, &ferr) == 0) {
					cinder::FitRequest freq;
					freq.policy = policy;
					const cinder::FitPlan plan =
						cinder::plan_model_fit(fp, hw, freq);
					const std::string ctx_str =
						plan.fits
							? std::to_string(plan.resolved_context_len)
							: "-";
					std::printf("%-*s  %-6s  %-10s  %-5s  %-12s  %-7s  %s\n",
					            static_cast<int>(id_w), m.id.c_str(),
					            m.weight_format.c_str(),
					            format_human_bytes(m.total_bytes).c_str(),
					            plan.fits ? "yes" : "no",
					            plan.fits ? cinder::fit_exec_mode_name(
									plan.chosen_mode)
					                      : "-",
					            ctx_str.c_str(), plan.reason.c_str());
				} else {
					std::printf("%-*s  %-6s  %-10s  %-5s  %-12s  %-7s  %s\n",
					            static_cast<int>(id_w), m.id.c_str(),
					            m.weight_format.c_str(),
					            format_human_bytes(m.total_bytes).c_str(),
					            "err", "-", "-", ferr.c_str());
				}
			}
			return 0;
		}
		std::printf("%-*s  %-6s  %-10s  %s\n", static_cast<int>(id_w), "ID", "FORMAT",
		            "SIZE", "PATH");
		for (const auto &m : models) {
			std::printf("%-*s  %-6s  %-10s  %s\n", static_cast<int>(id_w), m.id.c_str(),
			            m.weight_format.c_str(),
			            format_human_bytes(m.total_bytes).c_str(),
			            m.entry_path.c_str());
		}
		return 0;
	}

	if (subcmd == "path") {
		if (target_id.empty()) {
			std::fprintf(stderr, "cinder models path: missing model <id>\n");
			return 2;
		}
		const std::string resolved = resolve_model_arg(target_id, models_dir);
		if (resolved.empty()) {
			std::fprintf(stderr, "cinder models path: model not found: %s\n",
			             target_id.c_str());
			return 1;
		}
		std::printf("%s\n", resolved.c_str());
		return 0;
	}

	if (subcmd == "rm" || subcmd == "remove") {
		if (target_id.empty()) {
			std::fprintf(stderr, "cinder models rm: missing model <id>\n");
			return 2;
		}
		std::string err;
		int rc = remove_cached_model(models_dir, target_id, &err);
		if (rc != 0) {
			std::fprintf(stderr, "cinder models rm: %s\n", err.c_str());
			return 1;
		}
		std::printf("Removed %s\n", target_id.c_str());
		return 0;
	}

	std::fprintf(stderr, "cinder models: unknown subcommand '%s'\n", subcmd.c_str());
	print_models_usage();
	return 2;
}

int cmd_info(const InstallPaths &paths, const std::vector<std::string> &args)
{
	(void)paths;
	std::string model_arg;
	std::string models_dir = default_models_dir();
	bool json_out = false;
	cinder::IsqOptions isq{};
	cinder::FitRequest freq;
	if (const char *ep = std::getenv("CINDER_AUTO_POLICY"); ep && ep[0] != '\0')
		(void)cinder::parse_auto_policy(ep, freq.policy);

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_info_usage();
			return 0;
		} else if (a == "--json") {
			json_out = true;
		} else if (a == "--dir" && i + 1u < args.size()) {
			models_dir = args[++i];
		} else if (a == "--auto-policy" && i + 1u < args.size()) {
			if (!cinder::parse_auto_policy(args[++i], freq.policy)) {
				std::fprintf(stderr, "cinder info: invalid --auto-policy\n");
				return 2;
			}
		} else if (a == "--mode" && i + 1u < args.size()) {
			const std::string &m = args[++i];
			if (m == "auto") {
				freq.mode_explicit = false;
			} else if (cinder::parse_exec_mode(m, freq.explicit_mode)) {
				freq.mode_explicit = true;
			} else {
				const std::string mode_list =
					join_canonical_names(canonical_exec_mode_names_with_auto());
				std::fprintf(stderr,
				             "cinder info: invalid --mode '%s' (expected %s)\n",
				             m.c_str(), mode_list.c_str());
				return 2;
			}
		} else if (a == "--context-len" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			if (v == "auto" || v == "0") {
				freq.requested_context_len = 0u;
			} else {
				char *end = nullptr;
				unsigned long n = std::strtoul(v.c_str(), &end, 10);
				if (!end || *end != '\0' || n == 0ul || n > 0xFFFFFFFFul) {
					std::fprintf(stderr,
					             "cinder info: invalid --context-len '%s'\n",
					             v.c_str());
					return 2;
				}
				freq.requested_context_len = static_cast<uint32_t>(n);
			}
		} else if (a == "--weights" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			if (!cinder::parse_isq_option(v, isq)) {
				std::fprintf(stderr,
				             "cinder info: invalid --weights '%s' (expected "
				             "none|auto|q8_0|fp8|q4_0|mlx8|mlx4|mxfp4)\n",
				             v.c_str());
				return 2;
			}
		} else if (a == "--kv-type" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			cinder::KvCacheType kv{};
			if (!cinder::parse_kv_cache_type(v, kv)) {
				const std::string kv_list =
					join_canonical_names(canonical_kv_type_names());
				std::fprintf(stderr,
				             "cinder info: invalid --kv-type '%s' (expected %s)\n",
				             v.c_str(), kv_list.c_str());
				return 2;
			}
			freq.kv_type_k = kv;
			freq.kv_type_v = kv;
		} else if (a == "--max-batch-size" && i + 1u < args.size()) {
			const std::string &v = args[++i];
			char *end = nullptr;
			unsigned long n = std::strtoul(v.c_str(), &end, 10);
			if (!end || *end != '\0' || n == 0ul || n > 16ul) {
				std::fprintf(stderr, "cinder info: invalid --max-batch-size '%s'\n",
				             v.c_str());
				return 2;
			}
			freq.max_batch_size = static_cast<uint32_t>(n);
		} else if (!a.empty() && a[0] == '-') {
			std::fprintf(stderr, "cinder info: unknown or incomplete option '%s'\n",
			             a.c_str());
			return 2;
		} else if (model_arg.empty()) {
			model_arg = a;
		} else {
			std::fprintf(stderr, "cinder info: unexpected argument '%s'\n", a.c_str());
			return 2;
		}
	}

	if (model_arg.empty()) {
		std::fprintf(stderr, "cinder info: missing <MODEL>\n");
		print_info_usage();
		return 2;
	}

	const std::string resolved = resolve_model_arg(model_arg, models_dir);
	if (resolved.empty()) {
		std::fprintf(stderr, "cinder info: model not found locally or in cache: %s\n",
		             model_arg.c_str());
		return 1;
	}

	const cinder::HardwareProfile hw = probe_cli_hardware(
		!freq.mode_explicit && freq.policy == cinder::AutoPolicy::MetalOnly);
	cinder::ModelFootprint fp;
	std::string ferr;
	if (isq.is_auto) {
		std::unique_ptr<cinder::ModelStore> store;
		int rc = cinder::open_model_store(resolved, store, &ferr,
		                                  cinder::ModelStoreOpenMode::Metadata);
		if (rc == 0 && !store)
			rc = -EIO;
		cinder::ModelConfig cfg;
		if (rc == 0)
			rc = store->parse_model_config(cfg, &ferr);
		cinder::IsqScheme resolved_scheme = cinder::IsqScheme::None;
		if (rc == 0)
			rc = cinder::resolve_auto_isq_scheme(*store, cfg, hw, freq, isq,
			                                     resolved_scheme);
		if (rc == 0) {
			isq.is_auto = false;
			isq.scheme = resolved_scheme;
			if (isq.scheme != cinder::IsqScheme::None)
				store = cinder::wrap_model_store_isq(std::move(store), isq);
			rc = cinder::inspect_model_footprint_store(*store, cfg, freq.kv_type_k,
			                                           freq.kv_type_v, fp);
		}
		if (rc != 0) {
			std::fprintf(stderr, "cinder info: %s\n",
			             ferr.empty() ? std::strerror(-rc) : ferr.c_str());
			return 1;
		}
	} else {
		if (cinder::inspect_model_footprint(resolved, freq.kv_type_k, freq.kv_type_v, fp,
		                                    &ferr, cinder::RecurrentStateFormat::Fp32,
		                                    isq) != 0) {
			std::fprintf(stderr, "cinder info: %s\n", ferr.c_str());
			return 1;
		}
	}
	const cinder::FitPlan plan = cinder::plan_model_fit(fp, hw, freq);
	const std::string out = json_out ? (cinder::format_fit_plan_json(fp, hw, plan) + "\n")
	                                 : cinder::format_fit_plan_text(model_arg, fp, hw, plan);
	std::fwrite(out.data(), 1u, out.size(), stdout);
	return plan.fits ? 0 : 3;
}

} /* namespace cinder::cli */
