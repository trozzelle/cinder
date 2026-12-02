/*
 * Cinder CLI: src/cli/cinder_daemon_check.cpp
 */

#include "cli/cinder_daemon_check.h"

#include <cstring>
#include <sstream>

namespace cinder::cli {
namespace {

enum class ParsedGpu : uint8_t { Cpu = 0, Metal = 1, Hip = 2 };

bool parse_gpu_val(const std::string &s, ParsedGpu &out)
{
	if (s == "cpu") {
		out = ParsedGpu::Cpu;
		return true;
	}
	if (s == "metal") {
		out = ParsedGpu::Metal;
		return true;
	}
	if (s == "hip" || s == "r9700") {
		out = ParsedGpu::Hip;
		return true;
	}
	return false;
}

bool match_flag_value(const std::vector<std::string> &args, size_t &i,
		      const char *flag, std::string &val)
{
	const std::string &a = args[i];
	const size_t flen = std::strlen(flag);
	if (a == flag) {
		if (i + 1u < args.size()) {
			val = args[++i];
			return true;
		}
		return false;
	}
	if (a.size() > flen + 1u && a.compare(0u, flen, flag) == 0 && a[flen] == '=') {
		val = a.substr(flen + 1u);
		return true;
	}
	return false;
}

} /* namespace */

bool engine_args_require_hip(const std::vector<std::string> &args)
{
	/* Match EngineOptions defaults in engine/scheduler.h & finalize_engine_options() */
	std::string mode = "single-metal";
	ParsedGpu first_gpu   = ParsedGpu::Hip;
	ParsedGpu second_gpu  = ParsedGpu::Metal;
	ParsedGpu prefill_gpu = ParsedGpu::Hip;
	ParsedGpu decode_gpu  = ParsedGpu::Metal;
	ParsedGpu draft_gpu   = ParsedGpu::Hip;
	ParsedGpu target_gpu  = ParsedGpu::Metal;
	bool first_set  = false;
	bool second_set = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		std::string val;
		if (match_flag_value(args, i, "--mode", val)) {
			mode = val;
			continue;
		}
		if (match_flag_value(args, i, "--first-gpu", val)) {
			if (parse_gpu_val(val, first_gpu))
				first_set = true;
			continue;
		}
		if (match_flag_value(args, i, "--second-gpu", val)) {
			if (parse_gpu_val(val, second_gpu))
				second_set = true;
			continue;
		}
		if (match_flag_value(args, i, "--prefill-gpu", val)) {
			(void)parse_gpu_val(val, prefill_gpu);
			continue;
		}
		if (match_flag_value(args, i, "--decode-gpu", val)) {
			(void)parse_gpu_val(val, decode_gpu);
			continue;
		}
		if (match_flag_value(args, i, "--draft-gpu", val)) {
			(void)parse_gpu_val(val, draft_gpu);
			continue;
		}
		if (match_flag_value(args, i, "--target-gpu", val)) {
			(void)parse_gpu_val(val, target_gpu);
			continue;
		}
	}

	if (mode == "single-cpu" || mode == "cpu" ||
	    mode == "single-metal" || mode == "metal") {
		return false;
	}
	if (mode == "single-hip" || mode == "hip") {
		return true;
	}
	if (mode == "expert-split") {
		if (!first_set)
			first_gpu = ParsedGpu::Metal;
		if (!second_set)
			second_gpu = ParsedGpu::Hip;
		return first_gpu == ParsedGpu::Hip || second_gpu == ParsedGpu::Hip;
	}
	if (mode == "layer-split") {
		return first_gpu == ParsedGpu::Hip || second_gpu == ParsedGpu::Hip;
	}
	if (mode == "prefill-decode") {
		return prefill_gpu == ParsedGpu::Hip || decode_gpu == ParsedGpu::Hip;
	}
	if (mode == "speculative") {
		return draft_gpu == ParsedGpu::Hip || target_gpu == ParsedGpu::Hip;
	}
	return false;
}

int probe_cinderd(const std::string &sock_path,
		  struct cinder_telemetry_resp *out_resp,
		  int timeout_ms)
{
	struct cinder_telemetry_resp resp{};
	int32_t rc = cinder_rpc_once(sock_path.c_str(), timeout_ms, CINDER_OP_TELEMETRY,
				     nullptr, 0u, &resp, sizeof(resp));
	if (rc == 0) {
		resp.product_name[sizeof(resp.product_name) - 1u] = '\0';
		resp.client_names[sizeof(resp.client_names) - 1u] = '\0';
		if (out_resp)
			*out_resp = resp;
	}
	return static_cast<int>(rc);
}

std::string format_daemon_unavailable_error(const std::string &sock_path, int rc)
{
	std::ostringstream oss;
	oss << "cinder: cinderd is not running or unreachable on " << sock_path;
	if (rc != 0)
		oss << " (" << std::strerror(rc < 0 ? -rc : rc) << ")";
	oss << ".\n"
	    << "Start it in the foreground with:\n"
	    << "  cinder daemon\n"
	    << "Or install it as a background service with:\n"
	    << "  cinder service install\n";
	return oss.str();
}

} /* namespace cinder::cli */
