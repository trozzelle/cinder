/*
 * Cinder CLI: src/cli/cinder_calibrate.cpp
 *
 * Zero-GPU `cinder calibrate` command implementation:
 *   - `cinder calibrate [MODEL] [options]`: run host/model probe via
 *     `cinder-infer --calibrate-probe`, derive optimal host/model settings,
 *     merge with existing profile, and save atomically.
 *   - `cinder calibrate show [--calibration PATH | --output PATH] [--json]`
 *   - `cinder calibrate reset [--model ID_OR_PATH] [--calibration PATH | --output PATH]`
 */

#include "cli/cinder_calibrate.h"
#include "cli/cinder_daemon_check.h"
#include "cli/cinder_models.h"
#include "cli/cinder_paths.h"
#include "calibration.h"
#include "json.h"
#include "quant_isq.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <poll.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

namespace cinder::cli {
namespace {

void print_usage()
{
	std::printf(
		"Usage:\n"
		"  cinder calibrate [MODEL] [options]\n"
		"  cinder calibrate show [--calibration <path> | --output <path>] [--json]\n"
		"  cinder calibrate reset [--model <id-or-path>] [--calibration <path> | --output <path>]\n"
		"\n"
		"Options:\n"
		"  --device <auto|metal|hip|both>  Target backend(s) to probe (default: auto)\n"
		"  --quick                         Run shorter sweeps for faster calibration\n"
		"  --dry-run                       Print derived calibration without saving to disk\n"
		"  --output <path>                 Write/read profile at <path> (alias: --calibration)\n"
		"  --calibration <path>            Override calibration file path\n"
		"  --json                          Emit machine-readable JSON output\n"
		"  --mode <mode>                   Engine mode for model probe\n"
		"  --kv-type <type>                KV cache type (f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3)\n"
		"  --weights <spec>                Load-time weight quantization spec\n"
		"  --context-len <N>               Target context length for model probe\n"
		"  --no-pull                       Do not auto-pull uncached Hugging Face models\n"
		"  -h, --help                      Show this help\n");
}

bool parse_u32_positive(const std::string &s, uint32_t &out)
{
	if (s.empty())
		return false;
	for (char c : s) {
		if (!std::isdigit(static_cast<unsigned char>(c)))
			return false;
	}
	errno = 0;
	char *end = nullptr;
	const unsigned long v = std::strtoul(s.c_str(), &end, 10);
	if (errno != 0 || !end || *end != '\0' || v == 0ul || v > 0xfffffffful)
		return false;
	out = static_cast<uint32_t>(v);
	return true;
}

bool normalize_device_target(const std::string &raw, std::string &out)
{
	if (raw == "auto" || raw == "metal") {
		out = raw;
		return true;
	}
	if (raw == "hip" || raw == "r9700") {
		out = "hip";
		return true;
	}
	if (raw == "both" || raw == "all") {
		out = "both";
		return true;
	}
	return false;
}

bool is_valid_mode(std::string_view m)
{
	return m == "auto" || m == "single-cpu" || m == "cpu" || m == "single-metal" ||
	       m == "metal" || m == "single-hip" || m == "hip" || m == "single-cuda" ||
	       m == "cuda" || m == "layer-split" || m == "expert-split" ||
	       m == "speculative" || m == "prefill-decode" || m == "prefill-accel";
}

bool is_valid_kv_type(std::string_view k)
{
	return k == "f16" || k == "bf16" || k == "f8_e4m3" || k == "fp8" ||
	       k == "q8_0" || k == "q4_0" || k == "tq4" || k == "tq3";
}

bool match_value_flag(const std::vector<std::string> &args,
                      size_t &i,
                      const char *flag,
                      std::string &val,
                      bool &bad_missing)
{
	bad_missing = false;
	const std::string &a = args[i];
	const size_t flen = std::strlen(flag);
	if (a == flag) {
		if (i + 1u >= args.size()) {
			bad_missing = true;
			std::fprintf(stderr, "cinder calibrate: %s requires a value\n", flag);
			return true;
		}
		val = args[++i];
		return true;
	}
	if (a.size() > flen && a.compare(0u, flen, flag) == 0 && a[flen] == '=') {
		val = a.substr(flen + 1u);
		return true;
	}
	return false;
}

std::string normalize_basename(const std::string &path)
{
	if (path.empty())
		return {};
	size_t end = path.size();
	while (end > 0u && path[end - 1u] == '/')
		--end;
	if (end == 0u)
		return {};
	const size_t slash = path.rfind('/', end - 1u);
	std::string base = (slash == std::string::npos) ? path.substr(0u, end)
	                                                : path.substr(slash + 1u, end - slash - 1u);
	for (char &c : base) {
		if (c == '|' || c == '\r' || c == '\n')
			c = '_';
	}
	return base;
}

std::string key_basename(const std::string &model_key)
{
	const size_t bar = model_key.rfind('|');
	if (bar == std::string::npos)
		return model_key;
	return model_key.substr(bar + 1u);
}

std::string canonicalize_existing_path(const std::string &path)
{
	if (path.empty())
		return {};
	char *rp = ::realpath(path.c_str(), nullptr);
	if (!rp)
		return path;
	std::string out(rp);
	std::free(rp);
	return out;
}

/* Convert an HF repo spec like "mlx-community/Qwen3-8B-4bit" into its cache slug "mlx-community--Qwen3-8B-4bit". */
std::string hf_repo_slug(const std::string &spec)
{
	if (spec.empty())
		return {};
	size_t end = spec.size();
	while (end > 0u && spec[end - 1u] == '/')
		--end;
	if (end == 0u)
		return {};
	std::string s = spec.substr(0u, end);
	const size_t slash = s.find('/');
	if (slash == std::string::npos || slash == 0u || slash + 1u >= s.size())
		return {};
	if (s.find('/', slash + 1u) != std::string::npos)
		return {};
	return s.substr(0u, slash) + "--" + s.substr(slash + 1u);
}

std::string repo_suffix_after_double_dash(const std::string &name)
{
	const size_t pos = name.find("--");
	if (pos == std::string::npos || pos + 2u >= name.size())
		return {};
	return name.substr(pos + 2u);
}

CalibrationHostFingerprint detect_live_host_fingerprint(const CalibrateHipStatusFn &hip_status_override)
{
	bool hip_present = false;
	std::string hip_device;
	uint64_t hip_vram_total = 0u;
	uint64_t hip_dart_pool  = 0u;

	if (hip_status_override) {
		hip_present = hip_status_override(hip_device, hip_vram_total);
	} else {
		DaemonTelemetry tele{};
		if (probe_macrdnad(default_socket_path(), &tele) == 0) {
			hip_present    = true;
			hip_device     = tele.product_name;
			hip_vram_total = tele.vram_total_bytes;
			hip_dart_pool  = tele.dart_pool_bytes;
		}
	}

	return detect_local_host_fingerprint(hip_present, hip_device, hip_vram_total, hip_dart_pool);
}

void set_env_if_unset(std::vector<std::string> &env_vars,
                      const std::string &key,
                      const std::string &val)
{
	if (val.empty())
		return;
	const std::string prefix = key + "=";
	for (auto &entry : env_vars) {
		if (entry.rfind(prefix, 0u) == 0u) {
			if (entry.size() > prefix.size())
				return; /* Already set and non-empty. */
			entry = prefix + val;
			return;
		}
	}
	env_vars.push_back(prefix + val);
}

int run_default_probe(const InstallPaths &paths,
                      const std::vector<std::string> &argv,
                      std::string &stdout_out,
                      std::string &stderr_out)
{
	stdout_out.clear();
	stderr_out.clear();
	if (argv.empty())
		return -EINVAL;

	if (::access(argv[0].c_str(), X_OK) != 0) {
		stderr_out = "cinder-infer executable not found or not executable: " + argv[0] + "\n";
		std::fwrite(stderr_out.data(), 1u, stderr_out.size(), stderr);
		return 127;
	}

	std::vector<std::string> env_storage;
	for (char **e = environ; e && *e != nullptr; ++e)
		env_storage.emplace_back(*e);
	set_env_if_unset(env_storage, "CINDER_HIP_LIB", find_hip_library(paths));
	set_env_if_unset(env_storage, "CINDER_HSACO", find_hsaco_file(paths));
	set_env_if_unset(env_storage, "MACRDNA_SOCKET", default_socket_path());

	std::vector<char *> cargv;
	cargv.reserve(argv.size() + 1u);
	for (const auto &s : argv)
		cargv.push_back(const_cast<char *>(s.c_str()));
	cargv.push_back(nullptr);

	std::vector<char *> envp;
	envp.reserve(env_storage.size() + 1u);
	for (auto &s : env_storage)
		envp.push_back(const_cast<char *>(s.c_str()));
	envp.push_back(nullptr);

	int out_pipe[2] = {-1, -1};
	int err_pipe[2] = {-1, -1};
	if (::pipe(out_pipe) != 0)
		return -errno;
	if (::pipe(err_pipe) != 0) {
		const int e = errno;
		::close(out_pipe[0]);
		::close(out_pipe[1]);
		return -e;
	}
	(void)::fcntl(out_pipe[0], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(out_pipe[1], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(err_pipe[0], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(err_pipe[1], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
	(void)::fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

	const pid_t pid = ::fork();
	if (pid < 0) {
		const int e = errno;
		::close(out_pipe[0]);
		::close(out_pipe[1]);
		::close(err_pipe[0]);
		::close(err_pipe[1]);
		return -e;
	}
	if (pid == 0) {
		const int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		::dup2(out_pipe[1], STDOUT_FILENO);
		::dup2(err_pipe[1], STDERR_FILENO);
		::close(out_pipe[0]);
		::close(out_pipe[1]);
		::close(err_pipe[0]);
		::close(err_pipe[1]);
		::execve(cargv[0], cargv.data(), envp.data());
		::_exit(127);
	}

	::close(out_pipe[1]);
	::close(err_pipe[1]);

	static constexpr size_t kMaxStdoutBytes = 4u * 1024u * 1024u;
	static constexpr size_t kMaxStderrBytes = 512u * 1024u;

	auto drain_fd = [](int &fd, std::string &dst, size_t max_bytes, bool forward_stderr) {
		char buf[4096];
		for (;;) {
			const ssize_t n = ::read(fd, buf, sizeof(buf));
			if (n > 0) {
				const size_t un = static_cast<size_t>(n);
				if (forward_stderr)
					(void)::write(STDERR_FILENO, buf, un);
				if (dst.size() < max_bytes) {
					const size_t avail = max_bytes - dst.size();
					dst.append(buf, std::min(un, avail));
				}
				continue;
			}
			if (n == 0) {
				::close(fd);
				fd = -1;
				return;
			}
			if (errno == EINTR)
				continue;
			if (errno == EAGAIN || errno == EWOULDBLOCK)
				return;
			::close(fd);
			fd = -1;
			return;
		}
	};

	while (out_pipe[0] >= 0 || err_pipe[0] >= 0) {
		struct pollfd pfds[2]{};
		nfds_t nfds = 0u;
		int idx_out = -1;
		int idx_err = -1;
		if (out_pipe[0] >= 0) {
			idx_out = static_cast<int>(nfds);
			pfds[nfds].fd     = out_pipe[0];
			pfds[nfds].events = POLLIN;
			++nfds;
		}
		if (err_pipe[0] >= 0) {
			idx_err = static_cast<int>(nfds);
			pfds[nfds].fd     = err_pipe[0];
			pfds[nfds].events = POLLIN;
			++nfds;
		}
		const int prc = ::poll(pfds, nfds, -1);
		if (prc < 0) {
			if (errno == EINTR)
				continue;
			break;
		}
		if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)))
			drain_fd(out_pipe[0], stdout_out, kMaxStdoutBytes, false);
		if (idx_err >= 0 && (pfds[idx_err].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)))
			drain_fd(err_pipe[0], stderr_out, kMaxStderrBytes, true);
	}
	if (out_pipe[0] >= 0)
		::close(out_pipe[0]);
	if (err_pipe[0] >= 0)
		::close(err_pipe[0]);

	int status = 0;
	while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	if (WIFSIGNALED(status))
		return 128 + WTERMSIG(status);
	return -EINTR;
}

uint64_t j_u64(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	if (!v || !v->is_number())
		return 0u;
	const int64_t i = v->as_int(-1);
	return i >= 0 ? static_cast<uint64_t>(i) : 0u;
}

double j_pos_f64(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	if (!v || !v->is_number())
		return 0.0;
	const double d = v->as_double(0.0);
	return (std::isfinite(d) && d >= 0.0) ? d : 0.0;
}

std::string j_str(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	return (v && v->is_string()) ? v->as_string() : std::string{};
}

bool j_bool(const JsonValue &obj, const std::string &k)
{
	const JsonValue *v = obj.find(k);
	return (v && v->is_bool()) ? v->as_bool(false) : false;
}

int parse_model_probe_json(const JsonValue &jm,
                           CalibrationModelProbeRaw &out,
                           std::string *err)
{
	if (!jm.is_object()) {
		if (err)
			*err = "probe output model field must be a JSON object";
		return -EINVAL;
	}
	out = CalibrationModelProbeRaw{};
	out.model_key          = j_str(jm, "model_key");
	out.display_name       = j_str(jm, "display_name");
	out.device             = j_str(jm, "device");
	out.kv_bytes_per_token = j_u64(jm, "kv_bytes_per_token");
	out.metal_wmma_tps     = j_pos_f64(jm, "metal_wmma_tps");
	out.metal_mpp_tps      = j_pos_f64(jm, "metal_mpp_tps");

	if (out.model_key.empty()) {
		if (err)
			*err = "probe output model object is missing model_key";
		return -EINVAL;
	}

	auto parse_chunks = [](const JsonValue *arr, std::vector<CalibrationChunkSample> &dst) {
		dst.clear();
		if (!arr || !arr->is_array())
			return;
		for (const auto &it : arr->as_array()) {
			if (!it.is_object())
				continue;
			const uint64_t cs  = j_u64(it, "chunk_size");
			const double   tps = j_pos_f64(it, "prefill_tps");
			if (cs > 0u && cs <= 65536u && tps > 0.0)
				dst.push_back({static_cast<uint32_t>(cs), tps});
		}
	};
	parse_chunks(jm.find("metal_chunk_samples"), out.metal_chunk_samples);
	parse_chunks(jm.find("hip_chunk_samples"), out.hip_chunk_samples);

	if (const JsonValue *jh = jm.find("hold_samples"); jh && jh->is_array()) {
		for (const auto &it : jh->as_array()) {
			if (!it.is_object())
				continue;
			const uint64_t m  = j_u64(it, "m_rows");
			const double   ms = j_pos_f64(it, "median_ms");
			if (m >= 1u && m <= kCalHoldCostsLen && ms > 0.0)
				out.hold_samples.push_back({static_cast<uint32_t>(m), ms});
		}
	}
	if (const JsonValue *jp = jm.find("pd_samples"); jp && jp->is_array()) {
		for (const auto &it : jp->as_array()) {
			if (!it.is_object())
				continue;
			const uint64_t pt = j_u64(it, "prompt_tokens");
			const double   ml = j_pos_f64(it, "metal_local_ms");
			const double   ho = j_pos_f64(it, "hip_offload_ms");
			if (pt > 0u && pt <= 1048576u && ml > 0.0 && ho > 0.0)
				out.pd_samples.push_back({static_cast<uint32_t>(pt), ml, ho});
		}
	}
	return 0;
}

std::string format_gib(uint64_t bytes)
{
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(1)
	    << (static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB";
	return oss.str();
}

std::string format_gemm_points(const std::vector<CalibrationGemmPoint> &pts)
{
	if (pts.empty())
		return "(none)";
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(0);
	for (size_t i = 0u; i < pts.size(); ++i) {
		if (i > 0u)
			oss << ", ";
		oss << "M=" << pts[i].m << " " << pts[i].gflops << " GFLOPS";
	}
	return oss.str();
}

void format_host_and_defaults(std::ostringstream &oss, const CalibrationProfile &prof)
{
	oss << "\nHost Hardware:\n";
	oss << "  Apple Silicon : "
	    << (prof.host.apple_chip.empty() ? "unknown" : prof.host.apple_chip);
	if (prof.host.host_ram_bytes > 0u)
		oss << " (" << format_gib(prof.host.host_ram_bytes) << " RAM";
	else
		oss << " (RAM unknown";
	if (!prof.host.macos_version.empty())
		oss << ", macOS " << prof.host.macos_version;
	oss << ")\n";

	oss << "  Metal Device  : "
	    << (prof.host.metal_device.empty() ? "not probed" : prof.host.metal_device);
	if (prof.host.metal_ws_bytes > 0u)
		oss << " (" << format_gib(prof.host.metal_ws_bytes) << " working set";
	else
		oss << " (working set unknown";
	oss << ", Metal 4: " << (prof.host.supports_metal4 ? "yes" : "no") << ")\n";

	if (prof.host.hip_present) {
		oss << "  AMD eGPU      : "
		    << (prof.host.hip_device_name.empty() ? "Radeon" : prof.host.hip_device_name);
		if (prof.host.hip_vram_total_bytes > 0u)
			oss << " (" << format_gib(prof.host.hip_vram_total_bytes) << " VRAM";
		else
			oss << " (VRAM unknown";
		if (prof.host.hip_dart_pool_bytes > 0u) {
			oss << ", " << (prof.host.hip_dart_pool_bytes / (1024ull * 1024ull))
			    << " MiB DART";
		}
		if (!prof.host.macrdna_version.empty())
			oss << ", macrdna " << prof.host.macrdna_version;
		oss << ")\n";
	} else {
		oss << "  AMD eGPU      : not attached\n";
	}

	oss << "\nMeasured Bandwidth & Compute:\n" << std::fixed << std::setprecision(1);
	if (prof.measurements.metal.mem_bw_gbps > 0.0)
		oss << "  Metal Memory  : " << prof.measurements.metal.mem_bw_gbps << " GB/s\n";
	else
		oss << "  Metal Memory  : unmeasured\n";
	if (!prof.measurements.metal.wmma_gflops.empty())
		oss << "  Metal WMMA    : " << format_gemm_points(prof.measurements.metal.wmma_gflops) << "\n";
	if (!prof.measurements.metal.mpp_gflops.empty())
		oss << "  Metal MPP     : " << format_gemm_points(prof.measurements.metal.mpp_gflops) << "\n";
	if (prof.measurements.has_hip) {
		oss << "  HIP VRAM      : " << prof.measurements.hip.vram_bw_gbps << " GB/s\n";
		if (!prof.measurements.hip.gemm_gflops.empty())
			oss << "  HIP GEMM      : " << format_gemm_points(prof.measurements.hip.gemm_gflops) << "\n";
	}
	if (prof.measurements.tb5.measured) {
		if (prof.measurements.tb5.zero_copy_supported) {
			oss << "  TB5 Zero-Copy : supported (H2D "
			    << prof.measurements.tb5.zero_copy_h2d_gbps << " GB/s, D2H "
			    << prof.measurements.tb5.zero_copy_d2h_gbps << " GB/s, RTT "
			    << prof.measurements.tb5.zero_copy_rtt_us << " us)\n";
		} else {
			oss << "  TB5 Zero-Copy : unsupported\n";
		}
		oss << "  TB5 Staged    : H2D " << prof.measurements.tb5.staged_h2d_gbps
		    << " GB/s, D2H " << prof.measurements.tb5.staged_d2h_gbps
		    << " GB/s, RTT " << prof.measurements.tb5.staged_rtt_us << " us\n";
	}

	oss << "\nDerived Host Defaults:\n";
	oss << "  Metal prefill chunk : ";
	if (prof.defaults.metal_prefill_chunk_dense > 0u) {
		oss << "dense=" << prof.defaults.metal_prefill_chunk_dense
		    << ", moe=" << prof.defaults.metal_prefill_chunk_moe << "\n";
	} else {
		oss << "uncalibrated\n";
	}
	oss << "  Metal matmul path   : "
	    << (prof.defaults.metal_matmul_path.empty() ? "auto" : prof.defaults.metal_matmul_path) << "\n";
	if (prof.defaults.hip_prefill_chunk_dense > 0u || prof.defaults.hip_split_ratio > 0.0f ||
	    prof.defaults.pd_min_prompt_tokens > 0u || prof.measurements.has_hip) {
		oss << "  HIP prefill chunk   : ";
		if (prof.defaults.hip_prefill_chunk_dense > 0u) {
			oss << "dense=" << prof.defaults.hip_prefill_chunk_dense
			    << ", moe=" << prof.defaults.hip_prefill_chunk_moe << "\n";
		} else {
			oss << "uncalibrated\n";
		}
		if (prof.defaults.hip_split_ratio > 0.0f) {
			oss << std::fixed << std::setprecision(2)
			    << "  HIP split ratio     : " << prof.defaults.hip_split_ratio << "\n";
		}
		if (prof.defaults.pd_min_prompt_tokens > 0u) {
			oss << "  PD min prompt       : " << prof.defaults.pd_min_prompt_tokens
			    << " tokens\n";
		}
		if (prof.measurements.tb5.measured) {
			oss << "  TB5 transport       : "
			    << (prof.defaults.prefer_staged_tb5 ? "staged" : "zero-copy") << "\n";
		}
	}
}

void format_model_entry(std::ostringstream &oss,
                        const std::string &key,
                        const CalibrationModelEntry &me)
{
	oss << "  " << (me.display_name.empty() ? key : me.display_name)
	    << " [" << key << "]\n";
	oss << "    device=" << (me.device.empty() ? "auto" : me.device);
	if (me.prefill_chunk_metal > 0u)
		oss << ", prefill_chunk_metal=" << me.prefill_chunk_metal;
	if (me.prefill_chunk_hip > 0u)
		oss << ", prefill_chunk_hip=" << me.prefill_chunk_hip;
	if (!me.matmul_path.empty())
		oss << ", matmul_path=" << me.matmul_path;
	if (me.pd_min_prompt_tokens > 0u)
		oss << ", pd_min_prompt=" << me.pd_min_prompt_tokens;
	if (me.max_spec_concurrency > 0u)
		oss << ", max_spec_conc=" << me.max_spec_concurrency;
	oss << "\n";
	if (me.hold_costs_ms[0] > 0.0f) {
		oss << std::fixed << std::setprecision(2)
		    << "    hold_costs_ms: M=1: " << me.hold_costs_ms[0]
		    << " ms, M=4: " << me.hold_costs_ms[3]
		    << " ms, M=8: " << me.hold_costs_ms[7]
		    << " ms, M=16: " << me.hold_costs_ms[15] << " ms\n";
	}
}

int cmd_calibrate_show(const std::vector<std::string> &args,
                       const CalibrateHipStatusFn &hip_status_override)
{
	std::string cal_path;
	bool json_out = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_usage();
			return 0;
		}
		if (a == "--json") {
			json_out = true;
			continue;
		}
		std::string val;
		bool bad_missing = false;
		if (match_value_flag(args, i, "--calibration", val, bad_missing) ||
		    match_value_flag(args, i, "--output", val, bad_missing)) {
			if (bad_missing)
				return 2;
			if (val.empty()) {
				std::fprintf(stderr, "cinder calibrate show: path must not be empty\n");
				return 2;
			}
			cal_path = val;
			continue;
		}
		std::fprintf(stderr, "cinder calibrate show: unknown option '%s'\n", a.c_str());
		return 2;
	}

	if (cal_path.empty())
		cal_path = default_calibration_path();
	if (cal_path.empty()) {
		std::fprintf(stderr,
		             "cinder calibrate show: cannot determine calibration path "
		             "(set CINDER_CALIBRATION_PATH or pass --calibration)\n");
		return 1;
	}

	CalibrationProfile prof;
	std::string lerr;
	const int lrc = load_calibration_profile(cal_path, prof, &lerr);
	if (lrc == -ENOENT) {
		std::fprintf(stderr,
		             "cinder calibrate show: no calibration profile found at '%s'\n"
		             "Run `cinder calibrate` to benchmark this host and create one.\n",
		             cal_path.c_str());
		return 1;
	}
	if (lrc != 0) {
		std::fprintf(stderr, "cinder calibrate show: %s\n", lerr.c_str());
		return 1;
	}

	const CalibrationHostFingerprint live_fp = detect_live_host_fingerprint(hip_status_override);
	const CalibrationMatchResult match     = match_calibration_hardware(prof.host, live_fp);

	const char *status_str = nullptr;
	if (!match.metal_matches)
		status_str = "STALE";
	else if (match.hip_matches || (!prof.host.hip_present && !live_fp.hip_present))
		status_str = "ACTIVE";
	else
		status_str = "PARTIAL";

	if (json_out) {
		JsonValue root = JsonValue::make_object();
		root["path"]         = cal_path;
		root["status"]       = status_str;
		root["match_reason"] = match.reason;
		root["profile"]      = calibration_profile_to_json(prof);
		JsonDumpsOptions jopts;
		jopts.indent = 2;
		const std::string out = json_dumps_python(root, jopts) + "\n";
		std::fwrite(out.data(), 1u, out.size(), stdout);
		return 0;
	}

	std::ostringstream oss;
	oss << "Calibration Profile : " << cal_path << "\n";
	oss << "Status              : " << status_str;
	if (!match.reason.empty())
		oss << " (" << match.reason << ")";
	oss << "\n";
	oss << "Calibrated          : "
	    << (prof.calibrated_at.empty() ? "unknown" : prof.calibrated_at);
	if (!prof.cinder_version.empty())
		oss << " (cinder " << prof.cinder_version << ")";
	oss << "\n";

	format_host_and_defaults(oss, prof);

	oss << "\nCalibrated Models (" << prof.models.size() << "):\n";
	if (prof.models.empty()) {
		oss << "  (none; run `cinder calibrate <MODEL>` to add per-model tuning)\n";
	} else {
		for (const auto &[key, me] : prof.models)
			format_model_entry(oss, key, me);
	}

	const std::string text = oss.str();
	std::fwrite(text.data(), 1u, text.size(), stdout);
	return 0;
}

int cmd_calibrate_reset(const std::vector<std::string> &args)
{
	std::string cal_path;
	std::string model_filter;
	bool has_model_filter = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "-h" || a == "--help") {
			print_usage();
			return 0;
		}
		std::string val;
		bool bad_missing = false;
		if (match_value_flag(args, i, "--calibration", val, bad_missing) ||
		    match_value_flag(args, i, "--output", val, bad_missing)) {
			if (bad_missing)
				return 2;
			if (val.empty()) {
				std::fprintf(stderr, "cinder calibrate reset: path must not be empty\n");
				return 2;
			}
			cal_path = val;
			continue;
		}
		if (match_value_flag(args, i, "--model", val, bad_missing)) {
			if (bad_missing)
				return 2;
			if (val.empty()) {
				std::fprintf(stderr, "cinder calibrate reset: --model must not be empty\n");
				return 2;
			}
			model_filter     = val;
			has_model_filter = true;
			continue;
		}
		std::fprintf(stderr, "cinder calibrate reset: unknown option '%s'\n", a.c_str());
		return 2;
	}

	if (cal_path.empty())
		cal_path = default_calibration_path();
	if (cal_path.empty()) {
		std::fprintf(stderr,
		             "cinder calibrate reset: cannot determine calibration path "
		             "(set CINDER_CALIBRATION_PATH or pass --calibration)\n");
		return 1;
	}

	if (!has_model_filter) {
		if (::unlink(cal_path.c_str()) != 0) {
			if (errno == ENOENT) {
				std::printf("No calibration profile at %s (already clean).\n",
				            cal_path.c_str());
				return 0;
			}
			std::fprintf(stderr, "cinder calibrate reset: failed to remove '%s': %s\n",
			             cal_path.c_str(), std::strerror(errno));
			return 1;
		}
		std::printf("Removed calibration profile: %s\n", cal_path.c_str());
		return 0;
	}

	CalibrationProfile prof;
	std::string lerr;
	const int lrc = load_calibration_profile(cal_path, prof, &lerr);
	if (lrc == -ENOENT) {
		std::printf("No calibration profile at %s; nothing to reset.\n", cal_path.c_str());
		return 0;
	}
	if (lrc != 0) {
		std::fprintf(stderr, "cinder calibrate reset: %s\n", lerr.c_str());
		return 1;
	}

	const std::string canon_filter  = canonicalize_existing_path(model_filter);
	const std::string norm_filter   = normalize_basename(canon_filter);
	const std::string filter_slug   = hf_repo_slug(model_filter);
	const bool bare_repo_filter     =
		model_filter.find('/') == std::string::npos &&
		model_filter.find("--") == std::string::npos;
	const std::string resolved_cached = resolve_model_arg(model_filter, default_models_dir());
	const std::string norm_resolved =
		resolved_cached.empty()
			? std::string{}
			: normalize_basename(canonicalize_existing_path(resolved_cached));

	size_t removed = 0u;
	for (auto it = prof.models.begin(); it != prof.models.end();) {
		const std::string &key   = it->first;
		const std::string &dn    = it->second.display_name;
		const std::string kbase  = key_basename(key);
		const std::string dbase  = normalize_basename(dn);
		const std::string krepo  = repo_suffix_after_double_dash(kbase);
		const std::string drepo  = repo_suffix_after_double_dash(dbase);
		const bool match =
			(key == model_filter) ||
			(!dn.empty() && dn == model_filter) ||
			(!norm_filter.empty() &&
			 (kbase == norm_filter || dbase == norm_filter || dn == norm_filter)) ||
			(!filter_slug.empty() &&
			 (kbase == filter_slug || dbase == filter_slug || dn == filter_slug)) ||
			(bare_repo_filter && !norm_filter.empty() &&
			 (krepo == norm_filter || drepo == norm_filter)) ||
			(!norm_resolved.empty() &&
			 (kbase == norm_resolved || dbase == norm_resolved || dn == norm_resolved));
		if (match) {
			it = prof.models.erase(it);
			++removed;
		} else {
			++it;
		}
	}

	if (removed == 0u) {
		std::printf("No calibrated model entries matched '%s' in %s.\n",
		            model_filter.c_str(), cal_path.c_str());
		return 0;
	}

	std::string serr;
	const int src = save_calibration_profile(cal_path, prof, &serr);
	if (src != 0) {
		std::fprintf(stderr, "cinder calibrate reset: %s\n", serr.c_str());
		return 1;
	}
	std::printf("Removed %zu calibrated model %s matching '%s' from %s.\n",
	            removed, (removed == 1u) ? "entry" : "entries",
	            model_filter.c_str(), cal_path.c_str());
	return 0;
}

int cmd_calibrate_run(const InstallPaths &paths,
                      const std::vector<std::string> &args,
                      const CalibrateProbeRunner &runner_override,
                      const CalibrateHipStatusFn &hip_status_override)
{
	std::string model_arg;
	bool        has_model_arg = false;
	std::string device        = "auto";
	bool        quick         = false;
	bool        dry_run       = false;
	std::string out_path;
	bool        json_out      = false;
	std::string mode;
	std::string kv_type;
	std::string weights;
	uint32_t    context_len   = 0u;
	bool        allow_pull    = true;
	bool        after_ddash   = false;

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (!after_ddash && a == "--") {
			after_ddash = true;
			continue;
		}
		if (!after_ddash && (a == "-h" || a == "--help")) {
			print_usage();
			return 0;
		}
		if (!after_ddash && a == "--quick") {
			quick = true;
			continue;
		}
		if (!after_ddash && a == "--dry-run") {
			dry_run = true;
			continue;
		}
		if (!after_ddash && a == "--json") {
			json_out = true;
			continue;
		}
		if (!after_ddash && a == "--no-pull") {
			allow_pull = false;
			continue;
		}

		if (!after_ddash) {
			std::string val;
			bool bad_missing = false;
			if (match_value_flag(args, i, "--device", val, bad_missing)) {
				if (bad_missing)
					return 2;
				if (!normalize_device_target(val, device)) {
					std::fprintf(stderr,
					             "cinder calibrate: invalid --device '%s' "
					             "(expected auto|metal|hip|both)\n",
					             val.c_str());
					return 2;
				}
				continue;
			}
			if (match_value_flag(args, i, "--output", val, bad_missing) ||
			    match_value_flag(args, i, "--calibration", val, bad_missing)) {
				if (bad_missing)
					return 2;
				if (val.empty()) {
					std::fprintf(stderr, "cinder calibrate: output path must not be empty\n");
					return 2;
				}
				out_path = val;
				continue;
			}
			if (match_value_flag(args, i, "--mode", val, bad_missing)) {
				if (bad_missing)
					return 2;
				if (!is_valid_mode(val)) {
					std::fprintf(stderr, "cinder calibrate: invalid --mode '%s'\n",
					             val.c_str());
					return 2;
				}
				mode = val;
				continue;
			}
			if (match_value_flag(args, i, "--kv-type", val, bad_missing)) {
				if (bad_missing)
					return 2;
				if (!is_valid_kv_type(val)) {
					std::fprintf(stderr,
					             "cinder calibrate: invalid --kv-type '%s' "
					             "(expected f16|bf16|f8_e4m3|fp8|q8_0|q4_0|tq4|tq3)\n",
					             val.c_str());
					return 2;
				}
				kv_type = val;
				continue;
			}
			if (match_value_flag(args, i, "--weights", val, bad_missing)) {
				if (bad_missing)
					return 2;
				IsqOptions isq_tmp{};
				if (!parse_isq_option(val, isq_tmp)) {
					std::fprintf(stderr, "cinder calibrate: invalid --weights '%s'\n",
					             val.c_str());
					return 2;
				}
				weights = val;
				continue;
			}
			if (match_value_flag(args, i, "--context-len", val, bad_missing)) {
				if (bad_missing)
					return 2;
				if (!parse_u32_positive(val, context_len)) {
					std::fprintf(stderr,
					             "cinder calibrate: invalid --context-len '%s' "
					             "(expected positive integer)\n",
					             val.c_str());
					return 2;
				}
				continue;
			}
			if (!a.empty() && a[0] == '-') {
				std::fprintf(stderr, "cinder calibrate: unknown option '%s'\n", a.c_str());
				return 2;
			}
		}

		if (has_model_arg) {
			std::fprintf(stderr, "cinder calibrate: unexpected positional argument '%s'\n",
			             a.c_str());
			return 2;
		}
		if (a.empty()) {
			std::fprintf(stderr, "cinder calibrate: MODEL must not be empty\n");
			return 2;
		}
		model_arg     = a;
		has_model_arg = true;
	}

	if (out_path.empty())
		out_path = default_calibration_path();
	if (out_path.empty() && !dry_run) {
		std::fprintf(stderr,
		             "cinder calibrate: cannot determine calibration path "
		             "(set CINDER_CALIBRATION_PATH or pass --output)\n");
		return 1;
	}

	std::string resolved_model;
	if (has_model_arg) {
		bool pull_attempted = false;
		std::string pull_err;
		resolved_model = resolve_or_pull_model_arg(paths, model_arg, default_models_dir(),
		                                           allow_pull, &pull_attempted, &pull_err);
		if (resolved_model.empty()) {
			if (pull_attempted) {
				std::fprintf(stderr, "cinder calibrate: %s\n", pull_err.c_str());
			} else {
				std::fprintf(stderr, "cinder calibrate: model not found: '%s'\n",
				             model_arg.c_str());
			}
			return 1;
		}
		resolved_model = canonicalize_existing_path(resolved_model);
	}

	CalibrationProfile existing_prof;
	bool has_existing = false;
	if (!out_path.empty()) {
		std::string lerr;
		const int lrc = load_calibration_profile(out_path, existing_prof, &lerr);
		if (lrc == 0) {
			has_existing = true;
		} else if (lrc != -ENOENT) {
			std::fprintf(stderr,
			             "cinder calibrate: warning: ignoring invalid existing calibration (%s)\n",
			             lerr.c_str());
		}
	}

	const CalibrationHostFingerprint live_fp = detect_live_host_fingerprint(hip_status_override);

	bool skip_host_probe = false;
	if (has_model_arg && has_existing) {
		const CalibrationMatchResult m =
			match_calibration_hardware(existing_prof.host, live_fp);
		const bool has_metal_data =
			existing_prof.host.metal_probed &&
			existing_prof.measurements.metal.mem_bw_gbps > 0.0;
		const bool has_hip_data =
			existing_prof.host.hip_present &&
			existing_prof.measurements.has_hip &&
			existing_prof.measurements.hip.vram_bw_gbps > 0.0;
		const bool has_tb5_data = existing_prof.measurements.tb5.measured;
		if (device == "metal") {
			skip_host_probe = m.metal_matches && has_metal_data;
		} else if (device == "hip") {
			skip_host_probe = m.metal_matches && m.hip_matches && has_hip_data;
		} else if (device == "both") {
			skip_host_probe = m.metal_matches && has_metal_data &&
			                  m.hip_matches && has_hip_data && has_tb5_data;
		} else {
			skip_host_probe = m.metal_matches && has_metal_data &&
			                  (!live_fp.hip_present ||
			                   (m.hip_matches && has_hip_data && has_tb5_data));
		}
	}

	std::vector<std::string> probe_argv;
	probe_argv.push_back(find_libexec_binary(paths, "cinder-infer"));
	probe_argv.push_back("--calibrate-probe");
	probe_argv.push_back("--calibrate-device");
	probe_argv.push_back(device);
	if (quick)
		probe_argv.push_back("--quick");
	if (skip_host_probe)
		probe_argv.push_back("--skip-host-probe");
	if (has_model_arg) {
		probe_argv.push_back("--model");
		probe_argv.push_back(resolved_model);
	}
	if (!mode.empty()) {
		probe_argv.push_back("--mode");
		probe_argv.push_back(mode);
	}
	if (!kv_type.empty()) {
		probe_argv.push_back("--kv-type");
		probe_argv.push_back(kv_type);
	}
	if (!weights.empty()) {
		probe_argv.push_back("--weights");
		probe_argv.push_back(weights);
	}
	if (context_len > 0u) {
		probe_argv.push_back("--context-len");
		probe_argv.push_back(std::to_string(context_len));
	}

	std::string probe_stdout;
	std::string probe_stderr;
	const int prc = runner_override
	                        ? runner_override(probe_argv, probe_stdout, probe_stderr)
	                        : run_default_probe(paths, probe_argv, probe_stdout, probe_stderr);
	if (prc != 0) {
		if (runner_override && !probe_stderr.empty())
			std::fwrite(probe_stderr.data(), 1u, probe_stderr.size(), stderr);
		std::fprintf(stderr, "cinder calibrate: calibration probe failed (exit %d)\n", prc);
		return 1;
	}

	JsonValue probe_json;
	std::string jerr;
	if (json_parse(probe_stdout, probe_json, &jerr) != 0 || !probe_json.is_object()) {
		std::fprintf(stderr, "cinder calibrate: invalid probe JSON output: %s\n",
		             jerr.empty() ? "expected JSON object" : jerr.c_str());
		return 1;
	}

	const bool has_host  = j_bool(probe_json, "has_host");
	const bool has_model = j_bool(probe_json, "has_model");
	const std::string hip_note = j_str(probe_json, "hip_note");

	if (!has_host && !has_model) {
		std::fprintf(stderr,
		             "cinder calibrate: probe output contained neither host nor model data\n");
		return 1;
	}

	CalibrationProfile profile;
	if (has_host) {
		JsonValue wrapper = JsonValue::make_object();
		wrapper["schema_version"] = kCalibrationSchemaVersion;
		if (const JsonValue *h = probe_json.find("host"))
			wrapper["host"] = *h;
		if (const JsonValue *m = probe_json.find("measurements"))
			wrapper["measurements"] = *m;
		CalibrationProfile probed_host;
		std::string herr;
		if (calibration_profile_from_json(wrapper, probed_host, &herr) != 0) {
			std::fprintf(stderr, "cinder calibrate: invalid host probe payload: %s\n",
			             herr.c_str());
			return 1;
		}
		if (has_existing) {
			const CalibrationMatchResult hm =
				match_calibration_hardware(existing_prof.host, probed_host.host);
			const bool single_metal_probe = (device == "metal");
			const bool single_hip_probe   = (device == "hip");
			const bool host_changed =
				!hm.metal_matches ||
				(!single_metal_probe && existing_prof.host.hip_present && !hm.hip_matches);

			/* Single-backend sweeps preserve the unprobed backend on the same Apple host. */
			if (hm.metal_matches && single_metal_probe && existing_prof.host.hip_present) {
				probed_host.host.hip_present          = existing_prof.host.hip_present;
				probed_host.host.hip_device_name      = existing_prof.host.hip_device_name;
				probed_host.host.hip_vram_total_bytes = existing_prof.host.hip_vram_total_bytes;
				probed_host.host.hip_dart_pool_bytes  = existing_prof.host.hip_dart_pool_bytes;
				probed_host.host.macrdna_version      = existing_prof.host.macrdna_version;
				probed_host.measurements.has_hip      = existing_prof.measurements.has_hip;
				probed_host.measurements.hip          = existing_prof.measurements.hip;
				probed_host.measurements.tb5          = existing_prof.measurements.tb5;
			} else if (hm.metal_matches && single_hip_probe) {
				if (existing_prof.host.metal_probed ||
				    existing_prof.measurements.metal.mem_bw_gbps > 0.0) {
					probed_host.host.metal_probed    = existing_prof.host.metal_probed;
					probed_host.host.metal_device    = existing_prof.host.metal_device;
					probed_host.host.metal_ws_bytes  = existing_prof.host.metal_ws_bytes;
					probed_host.host.supports_metal4 = existing_prof.host.supports_metal4;
					probed_host.measurements.metal   = existing_prof.measurements.metal;
				}
				if (hm.hip_matches && !probed_host.measurements.tb5.measured &&
				    existing_prof.measurements.tb5.measured) {
					probed_host.measurements.tb5 = existing_prof.measurements.tb5;
				}
			}

			if (host_changed) {
				if (!existing_prof.models.empty()) {
					std::fprintf(stderr,
					             "cinder calibrate: host hardware changed (%s); "
					             "dropped %zu stale model %s\n",
					             hm.reason.c_str(), existing_prof.models.size(),
					             existing_prof.models.size() == 1u ? "entry" : "entries");
				}
			} else {
				profile.models = existing_prof.models;
			}
		}

		probed_host.defaults = derive_host_calibration(probed_host.measurements, probed_host.host);
		profile.host         = std::move(probed_host.host);
		profile.measurements = std::move(probed_host.measurements);
		profile.defaults     = std::move(probed_host.defaults);
	} else if (has_existing) {
		profile = existing_prof;
	} else {
		profile.host = live_fp;
	}

	std::string calibrated_model_key;
	if (has_model) {
		const JsonValue *jm = probe_json.find("model");
		if (!jm) {
			std::fprintf(stderr, "cinder calibrate: probe output missing model object\n");
			return 1;
		}
		CalibrationModelProbeRaw raw;
		std::string merr;
		if (parse_model_probe_json(*jm, raw, &merr) != 0) {
			std::fprintf(stderr, "cinder calibrate: %s\n", merr.c_str());
			return 1;
		}
		calibrated_model_key = raw.model_key;
		CalibrationModelEntry derived =
			derive_model_calibration(raw, &profile.measurements);
		if (auto it = profile.models.find(calibrated_model_key); it != profile.models.end()) {
			const CalibrationModelEntry &prev = it->second;
			const bool swept_metal = derived.prefill_chunk_metal > 0u;
			if (!swept_metal && prev.prefill_chunk_metal > 0u)
				derived.prefill_chunk_metal = prev.prefill_chunk_metal;
			if (derived.prefill_chunk_hip == 0u && prev.prefill_chunk_hip > 0u)
				derived.prefill_chunk_hip = prev.prefill_chunk_hip;
			if (!swept_metal && derived.matmul_path.empty() && !prev.matmul_path.empty())
				derived.matmul_path = prev.matmul_path;
			if (derived.pd_min_prompt_tokens == 0u && prev.pd_min_prompt_tokens > 0u)
				derived.pd_min_prompt_tokens = prev.pd_min_prompt_tokens;
			if (derived.hold_costs_ms[0] <= 0.0f && prev.hold_costs_ms[0] > 0.0f) {
				derived.hold_costs_ms        = prev.hold_costs_ms;
				derived.max_spec_concurrency = prev.max_spec_concurrency;
			} else if (derived.max_spec_concurrency == 0u && prev.max_spec_concurrency > 0u) {
				derived.max_spec_concurrency = prev.max_spec_concurrency;
			}
			if (derived.prefill_chunk_metal > 0u && derived.prefill_chunk_hip > 0u)
				derived.device = "both";
			else if (derived.device.empty())
				derived.device = prev.device;
		}
		profile.models[calibrated_model_key] = std::move(derived);
	}

	profile.schema_version = kCalibrationSchemaVersion;
	profile.calibrated_at  = calibration_utc_timestamp();
	profile.cinder_version = read_cinder_version(paths);

	if (!dry_run) {
		std::string serr;
		const int src = save_calibration_profile(out_path, profile, &serr);
		if (src != 0) {
			std::fprintf(stderr, "cinder calibrate: %s\n", serr.c_str());
			return 1;
		}
	}

	if (json_out) {
		JsonDumpsOptions jopts;
		jopts.indent = 2;
		const std::string text =
			json_dumps_python(calibration_profile_to_json(profile), jopts) + "\n";
		std::fwrite(text.data(), 1u, text.size(), stdout);
		return 0;
	}

	std::ostringstream oss;
	oss << "Calibration Summary (" << (has_model ? "model + host" : "host") << "):\n";
	if (!hip_note.empty())
		oss << "  Note: " << hip_note << "\n";
	format_host_and_defaults(oss, profile);
	if (!calibrated_model_key.empty()) {
		auto it = profile.models.find(calibrated_model_key);
		if (it != profile.models.end()) {
			oss << "\nCalibrated Model:\n";
			format_model_entry(oss, it->first, it->second);
		}
	}
	oss << "\n";
	if (dry_run) {
		oss << "Dry run: calibration profile was not saved";
		if (!out_path.empty())
			oss << " (target: " << out_path << ")";
		oss << ".\n";
	} else {
		oss << "Saved calibration profile to " << out_path << "\n";
	}
	const std::string text = oss.str();
	std::fwrite(text.data(), 1u, text.size(), stdout);
	return 0;
}

} /* namespace */

int run_calibrate_command(const InstallPaths &paths,
                          const std::vector<std::string> &args,
                          const CalibrateProbeRunner &runner_override,
                          const CalibrateHipStatusFn &hip_status_override)
{
	if (!args.empty()) {
		const std::string &sub = args[0];
		if (sub == "-h" || sub == "--help") {
			print_usage();
			return 0;
		}
		std::vector<std::string> rest(args.begin() + 1, args.end());
		if (sub == "show")
			return cmd_calibrate_show(rest, hip_status_override);
		if (sub == "reset")
			return cmd_calibrate_reset(rest);
	}
	return cmd_calibrate_run(paths, args, runner_override, hip_status_override);
}

} /* namespace cinder::cli */
