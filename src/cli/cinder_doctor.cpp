/*
 * Cinder CLI: src/cli/cinder_doctor.cpp
 */

#include "cli/cinder_doctor.h"
#include "base/json.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

bool default_is_arm64()
{
#if defined(__APPLE__) && defined(__aarch64__)
	return true;
#else
	return false;
#endif
}

bool default_file_exists(const std::string &path)
{
	struct stat st{};
	return !path.empty() && ::stat(path.c_str(), &st) == 0;
}

int default_run_cmd(const std::vector<std::string> &argv, std::string &out)
{
	out.clear();
	if (argv.empty())
		return -EINVAL;

	int pipefd[2];
	if (::pipe(pipefd) != 0)
		return -errno;
	(void)::fcntl(pipefd[0], F_SETFD, FD_CLOEXEC);
	(void)::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		::close(pipefd[0]);
		::close(pipefd[1]);
		return -e;
	}
	if (pid == 0) {
		int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			if (devnull > STDERR_FILENO)
				::close(devnull);
		}
		::dup2(pipefd[1], STDOUT_FILENO);
		::dup2(pipefd[1], STDERR_FILENO);
		::close(pipefd[0]);
		::close(pipefd[1]);
		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execvp(cargv[0], cargv.data());
		::_exit(127);
	}

	::close(pipefd[1]);
	char buf[1024];
	for (;;) {
		ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
		if (n > 0) {
			if (out.size() < 256u * 1024u)
				out.append(buf, static_cast<size_t>(n));
			continue;
		}
		if (n < 0 && errno == EINTR)
			continue;
		break;
	}
	::close(pipefd[0]);
	int status = 0;
	while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return -EINTR;
}

std::string trim_single_line(const std::string &s)
{
	std::string out;
	for (char c : s) {
		if (c == '\r' || c == '\n') {
			if (!out.empty() && out.back() != ' ')
				out.push_back(' ');
		} else {
			out.push_back(c);
		}
	}
	while (!out.empty() && out.back() == ' ')
		out.pop_back();
	return out;
}

const char *status_tag(CheckStatus s)
{
	switch (s) {
	case CheckStatus::Pass: return "PASS";
	case CheckStatus::Warn: return "WARN";
	case CheckStatus::Fail: return "FAIL";
	}
	return "FAIL";
}

const char *status_json(CheckStatus s)
{
	switch (s) {
	case CheckStatus::Pass: return "pass";
	case CheckStatus::Warn: return "warn";
	case CheckStatus::Fail: return "fail";
	}
	return "fail";
}

} /* namespace */

DoctorProbes make_default_doctor_probes()
{
	DoctorProbes p;
	p.run_cmd        = default_run_cmd;
	p.query_daemon   = [](const std::string &sock, DaemonTelemetry *resp) {
		return probe_macrdnad(sock, resp, 1500);
	};
	p.file_exists    = default_file_exists;
	p.macrdna_prefix = find_macrdna_prefix;
	p.is_arm64       = default_is_arm64;
	return p;
}

std::vector<DoctorCheck> run_doctor_checks(const InstallPaths &paths,
					   const std::string &sock_path,
					   const DoctorProbes &probes)
{
	std::vector<DoctorCheck> checks;

	/* 1. Host platform & SIP */
	{
		DoctorCheck c;
		c.name = "host";
		const bool arm64 = probes.is_arm64 ? probes.is_arm64() : default_is_arm64();
		std::string sip_out;
		int rc = probes.run_cmd ? probes.run_cmd({"/usr/bin/csrutil", "status"}, sip_out) : -1;
		const bool sip_on = (rc == 0 && sip_out.find("enabled") != std::string::npos);
		if (!arm64) {
			c.status = CheckStatus::Fail;
			c.detail = "Unsupported host architecture (Apple Silicon arm64 required)";
		} else if (sip_on) {
			c.status = CheckStatus::Pass;
			c.detail = "Apple Silicon arm64, SIP enabled";
		} else {
			c.status = CheckStatus::Warn;
			c.detail = "Apple Silicon arm64 (" +
				   (sip_out.empty() ? std::string("SIP status unknown") : trim_single_line(sip_out)) + ")";
			c.fix = "Cinder runs with SIP enabled; no SIP changes are required.";
		}
		checks.push_back(std::move(c));
	}

	/* 2. Cinder prefix & engine binaries/kernels */
	{
		DoctorCheck c;
		c.name = "prefix";
		std::vector<std::string> missing;
		for (const char *bin : {"cinder-infer", "cinder-serve"}) {
			const std::string p = find_libexec_binary(paths, bin);
			if (!probes.file_exists || !probes.file_exists(p))
				missing.push_back(bin);
		}
		std::string hsaco = find_hsaco_file(paths);
		if (hsaco.empty())
			hsaco = (paths.mode == LayoutMode::Installed)
					? (paths.share_dir + "/r9700_ops.hsaco")
					: (paths.bin_dir + "/engine/r9700_ops.hsaco");
		const bool has_hsaco = probes.file_exists && probes.file_exists(hsaco);

		if (!missing.empty()) {
			c.status = CheckStatus::Fail;
			std::ostringstream oss;
			oss << "Missing Cinder engine binaries under " << paths.root << ": ";
			for (size_t i = 0u; i < missing.size(); ++i) {
				if (i > 0u) oss << ", ";
				oss << missing[i];
			}
			c.detail = oss.str();
			c.fix    = (paths.mode == LayoutMode::Installed)
					   ? "Reinstall Cinder (brew reinstall trozzelle/tap/cinder or re-run install.sh)"
					   : "Run 'make cli engine serve' in the Cinder source checkout";
		} else if (!has_hsaco) {
			c.status = CheckStatus::Warn;
			c.detail = "Core Metal/CPU engine ready under " + paths.root +
				   " (r9700_ops.hsaco not staged; AMD HIP modes unavailable)";
			c.fix    = (paths.mode == LayoutMode::Installed)
					   ? "Reinstall a HIP-enabled Cinder release or build with 'make engine-hsaco'"
					   : "Run 'make engine-hsaco' (requires macrdna with macrdna-hipcc)";
		} else {
			c.status = CheckStatus::Pass;
			c.detail = std::string(paths.mode == LayoutMode::Installed ? "Installed prefix " : "In-tree build ") +
				   paths.root + " complete (Metal 4 + gfx1201 HSACO)";
		}
		checks.push_back(std::move(c));
	}

	/* 3. External macrdna SDK (libmacrdna_metal, libamdhip64, macrdna-stat) */
	{
		DoctorCheck c;
		c.name = "macrdna_sdk";
		const std::string pfx = probes.macrdna_prefix ? probes.macrdna_prefix() : find_macrdna_prefix();
		if (pfx.empty()) {
			c.status = CheckStatus::Fail;
			c.detail = "macrdna SDK not found (checked MACRDNA_HOME, ~/.local/macrdna, /opt/macrdna, Homebrew)";
			c.fix    = "Install macrdna with 'brew install trozzelle/tap/macrdna' or set MACRDNA_HOME";
		} else {
			const bool has_metal = probes.file_exists && probes.file_exists(pfx + "/lib/libmacrdna_metal.dylib");
			std::string hip_lib = find_hip_library(paths);
			if (hip_lib.empty())
				hip_lib = pfx + "/lib/libamdhip64.dylib";
			const bool has_hip  = probes.file_exists && probes.file_exists(hip_lib);
			const bool has_stat = probes.file_exists && probes.file_exists(pfx + "/bin/macrdna-stat");

			if (!has_metal) {
				c.status = CheckStatus::Fail;
				c.detail = "macrdna prefix " + pfx + " is missing lib/libmacrdna_metal.dylib";
				c.fix    = "Reinstall macrdna ('brew reinstall trozzelle/tap/macrdna')";
			} else if (!has_hip || !has_stat) {
				c.status = CheckStatus::Warn;
				std::ostringstream oss;
				oss << "macrdna prefix " << pfx << " found (libmacrdna_metal ready";
				if (!has_hip) oss << ", missing libamdhip64.dylib";
				if (!has_stat) oss << ", missing macrdna-stat";
				oss << ")";
				c.detail = oss.str();
				c.fix    = "Install HIP support in macrdna ('macrdna runtime install hip') or reinstall macrdna";
			} else {
				c.status = CheckStatus::Pass;
				c.detail = "macrdna SDK ready at " + pfx + " (libmacrdna_metal + HIP 7 + macrdna-stat)";
			}
		}
		checks.push_back(std::move(c));
	}

	/* 4. macrdnad daemon reachability & live telemetry */
	{
		DoctorCheck c;
		c.name = "macrdnad";
		DaemonTelemetry resp{};
		int rc = probes.query_daemon ? probes.query_daemon(sock_path, &resp) : -ENOENT;
		if (rc == 0) {
			c.status = CheckStatus::Pass;
			std::ostringstream oss;
			oss << "Running on " << sock_path;
			if (!resp.product_name.empty())
				oss << " (" << resp.product_name << ")";
			if (resp.has_temp) {
				oss << ", " << std::fixed << std::setprecision(1)
				    << resp.gpu_temp_c << " C";
			}
			if (resp.has_mem) {
				oss << ", VRAM " << (resp.vram_used_bytes / (1024ull * 1024ull))
				    << "/" << (resp.vram_total_bytes / (1024ull * 1024ull)) << " MiB";
			}
			oss << ", DART " << (resp.dart_used_bytes / (1024ull * 1024ull))
			    << "/" << (resp.dart_pool_bytes / (1024ull * 1024ull)) << " MiB"
			    << ", clients=" << resp.active_clients;
			c.detail = oss.str();
		} else {
			c.status = CheckStatus::Warn;
			c.detail = "Not reachable on " + sock_path + " (Apple Silicon Metal/CPU-only modes remain available)";
			c.fix    = "For AMD eGPU modes, run 'macrdna doctor' and 'macrdna setup' (or 'macrdna daemon')";
		}
		checks.push_back(std::move(c));
	}

	return checks;
}

std::string format_doctor_human(const std::vector<DoctorCheck> &checks)
{
	std::ostringstream oss;
	for (const auto &c : checks) {
		oss << "[" << status_tag(c.status) << "] " << c.name << ": " << c.detail << "\n";
		if (!c.fix.empty())
			oss << "       -> " << c.fix << "\n";
	}
	return oss.str();
}

std::string format_doctor_json(const std::vector<DoctorCheck> &checks)
{
	bool ok = true;
	JsonValue arr = JsonValue::make_array();
	for (const auto &c : checks) {
		if (c.status == CheckStatus::Fail)
			ok = false;
		JsonValue obj = JsonValue::make_object();
		obj["name"]   = c.name;
		obj["status"] = status_json(c.status);
		obj["detail"] = c.detail;
		if (!c.fix.empty())
			obj["fix"] = c.fix;
		arr.push_back(std::move(obj));
	}
	JsonValue root = JsonValue::make_object();
	root["ok"]     = ok;
	root["checks"] = std::move(arr);
	return json_stringify(root) + "\n";
}

int cmd_doctor(const InstallPaths &paths, const std::vector<std::string> &args)
{
	bool json_out = false;
	std::string sock = default_socket_path();

	for (size_t i = 0u; i < args.size(); ++i) {
		const std::string &a = args[i];
		if (a == "--json") {
			json_out = true;
		} else if (a == "--socket") {
			if (i + 1u >= args.size() || args[i + 1u].empty()) {
				std::fprintf(stderr, "cinder doctor: --socket requires a non-empty path\n");
				return 2;
			}
			sock = args[++i];
		} else if (a.rfind("--socket=", 0u) == 0u) {
			sock = a.substr(9u);
			if (sock.empty()) {
				std::fprintf(stderr, "cinder doctor: --socket requires a non-empty path\n");
				return 2;
			}
		} else if (a == "-h" || a == "--help") {
			std::printf(
				"Usage: cinder doctor [--json] [--socket PATH]\n"
				"\n"
				"Verify host platform/SIP, Cinder engine prefix, external macrdna SDK, and macrdnad reachability.\n"
				"For AMD eGPU hardware / TinyGPU.app diagnostics, run `macrdna doctor`.\n");
			return 0;
		} else {
			std::fprintf(stderr, "cinder doctor: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}

	const DoctorProbes probes = make_default_doctor_probes();
	const auto checks = run_doctor_checks(paths, sock, probes);
	const std::string out = json_out ? format_doctor_json(checks) : format_doctor_human(checks);
	std::fwrite(out.data(), 1u, out.size(), stdout);

	for (const auto &c : checks) {
		if (c.status == CheckStatus::Fail)
			return 1;
	}
	return 0;
}

} /* namespace cinder::cli */
