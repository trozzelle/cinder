/*
 * Cinder CLI: src/cli/cinder_doctor.cpp
 */

#include "cli/cinder_doctor.h"
#include "cli/cinder_daemon_check.h"
#include "cinder_firmware.h"
#include "json.h"

#include <cerrno>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cinder::cli {
namespace {

const char *status_tag(CheckStatus st)
{
	switch (st) {
	case CheckStatus::Pass: return "PASS";
	case CheckStatus::Warn: return "WARN";
	case CheckStatus::Fail: return "FAIL";
	}
	return "FAIL";
}

const char *status_json(CheckStatus st)
{
	switch (st) {
	case CheckStatus::Pass: return "pass";
	case CheckStatus::Warn: return "warn";
	case CheckStatus::Fail: return "fail";
	}
	return "fail";
}

int default_run_cmd(const std::vector<std::string> &argv, std::string &out)
{
	out.clear();
	if (argv.empty())
		return -EINVAL;
	int pipefd[2] = {-1, -1};
	if (::pipe(pipefd) != 0)
		return -errno;

	pid_t pid = ::fork();
	if (pid < 0) {
		int e = errno;
		::close(pipefd[0]);
		::close(pipefd[1]);
		return -e;
	}
	if (pid == 0) {
		::close(pipefd[0]);
		::dup2(pipefd[1], STDOUT_FILENO);
		::dup2(pipefd[1], STDERR_FILENO);
		::close(pipefd[1]);
		int devnull = ::open("/dev/null", O_RDONLY);
		if (devnull >= 0) {
			::dup2(devnull, STDIN_FILENO);
			::close(devnull);
		}
		std::vector<char *> cargv;
		cargv.reserve(argv.size() + 1u);
		for (const auto &s : argv)
			cargv.push_back(const_cast<char *>(s.c_str()));
		cargv.push_back(nullptr);
		::execvp(cargv[0], cargv.data());
		_exit(127);
	}

	::close(pipefd[1]);
	char buf[4096];
	while (true) {
		ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
		if (n > 0) {
			out.append(buf, static_cast<size_t>(n));
		} else if (n < 0 && errno == EINTR) {
			continue;
		} else {
			break;
		}
	}
	::close(pipefd[0]);

	int status = 0;
	while (::waitpid(pid, &status, 0) < 0) {
		if (errno != EINTR)
			return -errno;
	}
	if (WIFEXITED(status))
		return WEXITSTATUS(status);
	return 128;
}

bool default_file_exists(const std::string &p)
{
	struct stat st{};
	return !p.empty() && ::stat(p.c_str(), &st) == 0;
}

bool default_is_arm64()
{
#if defined(__APPLE__) && defined(__aarch64__)
	return true;
#else
	return false;
#endif
}

std::string trim_single_line(const std::string &s)
{
	std::string out;
	for (char c : s) {
		if (c == '\r' || c == '\n') {
			if (!out.empty())
				break;
			continue;
		}
		out.push_back(c);
	}
	return out;
}

constexpr const char *kTinyGpuBinSuffix = "/Contents/MacOS/TinyGPU";
constexpr const char *kTinyGpuReleasesHint =
	"unmodified Apple-signed TinyGPU.app from https://github.com/tinygrad/tinygpu_releases";

/*
 * TinyGPU.app bundle path: CINDER_TINYGPU_APP (bundle or its executable) or
 * /Applications/TinyGPU.app. Returns "" when CINDER_TINYGPU_APP is set to
 * something that cannot name a bundle ("/" or the bare executable suffix),
 * matching the runtime bridge which refuses to start in that case.
 */
std::string tinygpu_app_path()
{
	const char *env = std::getenv("CINDER_TINYGPU_APP");
	if (!env || env[0] == '\0')
		return "/Applications/TinyGPU.app";
	std::string app = env;
	while (app.size() > 1u && app.back() == '/')
		app.pop_back();
	const std::string suffix = kTinyGpuBinSuffix;
	if (app == "/" || app == suffix)
		return {};
	if (app.size() > suffix.size() && app.compare(app.size() - suffix.size(), suffix.size(), suffix) == 0)
		app.resize(app.size() - suffix.size());
	return app;
}

/* Lowercase device id of the `<vendor_tok><1..4 hex>` token that is last on `line`, or "" if none. */
std::string last_pci_device_token(const std::string &line, const std::string &vendor_tok)
{
	std::string found;
	size_t pos = 0u;
	while ((pos = line.find(vendor_tok, pos)) != std::string::npos) {
		pos += vendor_tok.size();
		size_t n = 0u;
		while (pos + n < line.size() && std::isxdigit(static_cast<unsigned char>(line[pos + n])))
			++n;
		if (n >= 1u && n <= 4u) {
			found = std::string(4u - n, '0') + line.substr(pos, n);
			for (auto &ch : found)
				ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
		}
	}
	return found;
}

/* True unless the line carries a pciclass token that is not a display controller (class 03xxxx). */
bool compatible_is_display_class(const std::string &line)
{
	static const std::string kClass = "pciclass,";
	const size_t at = line.find(kClass);
	if (at == std::string::npos)
		return true;
	const size_t v = at + kClass.size();
	return v + 1u < line.size() && line[v] == '0' && line[v + 1u] == '3';
}

/*
 * Device id (4 lowercase hex digits) of a display-class PCI device for `vendor_tok`
 * (e.g. `"\"pci1002,"` or `"\"pci10de,"`) in `ioreg -r -c IOPCIDevice -l` output.
 */
bool find_vendor_pci_device(const std::string &ioreg_out,
			    const std::string &vendor_tok,
			    const char *const *preferred_ids,
			    size_t n_preferred,
			    std::string &dev_hex)
{
	std::string first;
	std::istringstream iss(ioreg_out);
	std::string line;
	while (std::getline(iss, line)) {
		if (line.find("\"compatible\"") == std::string::npos || !compatible_is_display_class(line))
			continue;
		const std::string id = last_pci_device_token(line, vendor_tok);
		if (id.empty())
			continue;
		for (size_t i = 0u; i < n_preferred; ++i) {
			if (id == preferred_ids[i]) {
				dev_hex = id;
				return true;
			}
		}
		if (first.empty())
			first = id;
	}
	if (first.empty())
		return false;
	dev_hex = first;
	return true;
}

bool find_amd_pci_device(const std::string &ioreg_out, std::string &dev_hex)
{
	static const char *const kAmdPref[] = {"7551", "7550"};
	return find_vendor_pci_device(ioreg_out, "\"pci1002,", kAmdPref, 2u, dev_hex);
}

bool find_nvidia_pci_device(const std::string &ioreg_out, std::string &dev_hex)
{
	static const char *const kNvPref[] = {"2204"};
	return find_vendor_pci_device(ioreg_out, "\"pci10de,", kNvPref, 1u, dev_hex);
}

bool dir_has_cubin(const std::string &dir, const DoctorProbes &probes)
{
	if (dir.empty())
		return false;
	for (const char *name : {"cuda_sm86_ops.cubin", "cuda_sm89_ops.cubin",
				 "cuda_sm90_ops.cubin", "cuda_sm120_ops.cubin"}) {
		if (probes.file_exists && probes.file_exists(dir + "/" + name))
			return true;
	}
	DIR *dp = ::opendir(dir.c_str());
	if (!dp)
		return false;
	bool found = false;
	while (struct dirent *de = ::readdir(dp)) {
		const std::string fn(de->d_name);
		if (fn.size() > 17u && fn.rfind("cuda_sm", 0u) == 0u &&
		    fn.compare(fn.size() - 10u, 10u, "_ops.cubin") == 0 &&
		    probes.file_exists && probes.file_exists(dir + "/" + fn)) {
			found = true;
			break;
		}
	}
	::closedir(dp);
	return found;
}

} /* namespace */

DoctorProbes make_default_doctor_probes()
{
	DoctorProbes p;
	p.run_cmd      = default_run_cmd;
	p.query_daemon = [](const std::string &sock, struct cinder_telemetry_resp *resp) {
		return probe_cinderd(sock, resp, 1500);
	};
	p.file_exists  = default_file_exists;
	p.is_arm64     = default_is_arm64;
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

	/* 2. Stock Apple-signed TinyGPU.app */
	{
		DoctorCheck c;
		c.name = "tinygpu_app";
		const std::string app_dir = tinygpu_app_path();
		const std::string app_bin = app_dir + kTinyGpuBinSuffix;
		const bool installed_layout = (paths.mode == LayoutMode::Installed);
		const bool valid  = !app_dir.empty();
		const bool exists = valid && probes.file_exists && probes.file_exists(app_bin);
		if (!valid) {
			c.status = CheckStatus::Fail;
			const char *env = std::getenv("CINDER_TINYGPU_APP");
			c.detail = std::string("CINDER_TINYGPU_APP=") + (env ? env : "") + " does not name a TinyGPU.app";
			c.fix    = "Set CINDER_TINYGPU_APP to the TinyGPU.app bundle (or its Contents/MacOS/TinyGPU), or unset it";
		} else if (!exists) {
			c.status = CheckStatus::Fail;
			c.detail = app_dir + " is not installed";
			c.fix    = installed_layout
					   ? std::string("Run 'cinder runtime install tinygpu' to install the ") + kTinyGpuReleasesHint +
						     " (or set CINDER_TINYGPU_APP to its location)"
					   : "Run ./install.sh to install stock Apple-signed TinyGPU.app";
		} else {
			std::string verify_out;
			int verify_rc = probes.run_cmd
						? probes.run_cmd({"/usr/bin/codesign", "--verify", "--deep", "--strict",
								  app_dir},
								 verify_out)
						: -1;
			std::string sig_out;
			int sig_rc = probes.run_cmd
					     ? probes.run_cmd({"/usr/bin/codesign", "-dv", "--verbose=2",
							       app_dir},
							      sig_out)
					     : -1;
			const bool team_ok =
				(verify_rc == 0 && sig_rc == 0 && sig_out.find("TeamIdentifier=9YG3G8543N") != std::string::npos);

			std::string ext_out;
			int ext_rc = probes.run_cmd
					     ? probes.run_cmd({"/usr/bin/systemextensionsctl", "list"}, ext_out)
					     : -1;
			bool dext_active = false;
			if (ext_rc == 0) {
				std::istringstream iss(ext_out);
				std::string line;
				while (std::getline(iss, line)) {
					if (line.find("org.tinygrad.tinygpu.driver2") != std::string::npos &&
					    line.find("activated enabled") != std::string::npos) {
						dext_active = true;
						break;
					}
				}
			}

			if (!team_ok) {
				c.status = CheckStatus::Warn;
				c.detail = "TinyGPU.app present, could not verify Apple TeamIdentifier=9YG3G8543N";
				c.fix    = installed_layout
						   ? "Remove " + app_dir + ", then run 'cinder runtime install tinygpu' to reinstall the " +
							     kTinyGpuReleasesHint
						   : "Reinstall unmodified stock TinyGPU.app via ./install.sh";
			} else if (!dext_active) {
				c.status = CheckStatus::Warn;
				c.detail = "TinyGPU.app signed (9YG3G8543N), DriverKit extension not activated";
				c.fix    = "Run '" + app_bin + " install' and enable it in System Settings > General > Login Items & Extensions > Driver Extensions";
			} else {
				c.status = CheckStatus::Pass;
				c.detail = "TinyGPU.app verified (9YG3G8543N), org.tinygrad.tinygpu.driver2 activated enabled";
			}
		}
		checks.push_back(std::move(c));
	}

	/* 3. Thunderbolt / R9700 PCIe visibility */
	bool has_amd = false;
	bool has_nvidia = false;
	{
		DoctorCheck c;
		c.name = "egpu_hardware";
		std::string pci_out;
		int pci_rc = probes.run_cmd
				     ? probes.run_cmd({"/usr/sbin/ioreg", "-r", "-c", "IOPCIDevice", "-l"}, pci_out)
				     : -1;
		std::string amd_dev;
		std::string nv_dev;
		has_amd = (pci_rc == 0 && find_amd_pci_device(pci_out, amd_dev));
		has_nvidia = (pci_rc == 0 && find_nvidia_pci_device(pci_out, nv_dev));
		if (has_amd) {
			c.status = CheckStatus::Pass;
			if (amd_dev == "7551")
				c.detail = "AMD Radeon AI PRO R9700 (1002:7551 / gfx1201) detected on PCIe/TB5";
			else if (amd_dev == "7550")
				c.detail = "AMD Radeon RX 9070 (1002:7550 / gfx1201) detected on PCIe/TB5";
			else
				c.detail = "AMD GPU (1002:" + amd_dev + ") detected on PCIe/TB5";
		} else if (has_nvidia) {
			c.status = CheckStatus::Pass;
			if (nv_dev == "2204")
				c.detail = "NVIDIA GeForce RTX 3090 (10de:2204) detected on PCIe/TB5";
			else
				c.detail = "NVIDIA GPU (10de:" + nv_dev + ") detected on PCIe/TB5";
		} else {
			std::string usb_out;
			int usb_rc = probes.run_cmd
					     ? probes.run_cmd({"/usr/sbin/ioreg", "-p", "IOUSB", "-l"}, usb_out)
					     : -1;
			const bool has_anx_latch = (usb_rc == 0 &&
						    usb_out.find("1f29") != std::string::npos &&
						    usb_out.find("7406") != std::string::npos);
			c.status = CheckStatus::Warn;
			if (has_anx_latch) {
				c.detail = "AMD GPU not visible on PCIe; ANX7415 USB Billboard (1f29:7406) detected";
				c.fix    = "Unplug and replug the dock end of the Thunderbolt 5 cable (or power cycle dock with TB5 cable unplugged)";
			} else {
				c.detail = "No AMD GPU (e.g. R9700 1002:7551, RX 9070 1002:7550) or NVIDIA GPU (e.g. RTX 3090 10de:2204) detected on PCIe (Metal/CPU-only modes remain available)";
				c.fix    = "Connect Thunderbolt 5 eGPU dock and confirm power";
			}
		}
		checks.push_back(std::move(c));
	}

	/* 4. cinderd daemon reachability & live telemetry */
	bool daemon_is_nvidia = false;
	bool daemon_is_amd = false;
	{
		DoctorCheck c;
		c.name = "cinderd";
		struct cinder_telemetry_resp resp{};
		int rc = probes.query_daemon ? probes.query_daemon(sock_path, &resp) : -ENOENT;
		if (rc == 0) {
			daemon_is_nvidia = (resp.vendor_id == 0x10deu);
			daemon_is_amd    = (resp.vendor_id == 0x1002u);
			c.status = CheckStatus::Pass;
			std::ostringstream oss;
			oss << "Running on " << sock_path;
			resp.product_name[sizeof(resp.product_name) - 1u] = '\0';
			if (resp.product_name[0] != '\0')
				oss << " (" << resp.product_name << ")";
			if (resp.sensor_valid_mask & CINDER_SENSOR_TEMP_VALID) {
				oss << ", " << std::fixed << std::setprecision(1)
				    << (static_cast<double>(resp.gpu_temp_mc) / 1000.0) << " C";
			}
			if (resp.sensor_valid_mask & CINDER_SENSOR_MEM_VALID) {
				oss << ", VRAM " << (resp.vram_used_bytes / (1024ull * 1024ull))
				    << "/" << (resp.vram_total_bytes / (1024ull * 1024ull)) << " MiB";
			}
			oss << ", DART " << (resp.dart_used_bytes / (1024ull * 1024ull))
			    << "/" << (resp.dart_pool_bytes / (1024ull * 1024ull)) << " MiB"
			    << ", clients=" << resp.active_clients;
			c.detail = oss.str();
		} else {
			c.status = CheckStatus::Warn;
			c.detail = "Not reachable on " + sock_path;
			c.fix    = "Start in foreground with 'cinder daemon' or install background service with 'cinder service install'";
		}
		checks.push_back(std::move(c));
	}

	/* 5. Prefix & core binary/asset integrity */
	{
		DoctorCheck c;
		c.name = "prefix";
		std::vector<std::string> missing;
		for (const char *bin : {"cinderd", "cinder-stat", "cinder-infer", "cinder-serve"}) {
			const std::string p = find_libexec_binary(paths, bin);
			if (!probes.file_exists || !probes.file_exists(p))
				missing.push_back(bin);
		}
		const std::string metal_lib = (paths.mode == LayoutMode::Installed)
						      ? (paths.lib_dir + "/libcinder_metal.dylib")
						      : (paths.bin_dir + "/metal/libcinder_metal.dylib");
		if (!probes.file_exists || !probes.file_exists(metal_lib))
			missing.push_back("libcinder_metal.dylib");

		const bool check_nvidia = daemon_is_nvidia || (!daemon_is_amd && !has_amd && has_nvidia);

		if (!missing.empty()) {
			c.status = CheckStatus::Fail;
			std::ostringstream oss;
			oss << "Missing core artifacts under " << paths.root << ": ";
			for (size_t i = 0u; i < missing.size(); ++i) {
				if (i > 0u) oss << ", ";
				oss << missing[i];
			}
			c.detail = oss.str();
			c.fix    = (paths.mode == LayoutMode::Installed)
					   ? "Reinstall Cinder (reinstall the package or re-extract the release archive)"
					   : "Run ./install.sh (or 'make all' in a source checkout)";
		} else if (check_nvidia) {
			const char *fw_env = std::getenv("CINDER_NVIDIA_FIRMWARE_DIR");
			if (!fw_env || fw_env[0] == '\0')
				fw_env = std::getenv("CINDER_FIRMWARE_DIR");
			const char *fw_exe_dir =
				(paths.mode == LayoutMode::Installed && !paths.libexec_dir.empty())
					? paths.libexec_dir.c_str()
					: paths.bin_dir.c_str();
			char nv_fw_dir[1024];
			bool has_nv_fw = false;
			if (cinder_nvidia_firmware_resolve_dir(nullptr, fw_env, fw_exe_dir, nv_fw_dir, sizeof(nv_fw_dir)) == 0) {
				has_nv_fw = probes.file_exists &&
					    probes.file_exists(nv_fw_dir) &&
					    probes.file_exists(std::string(nv_fw_dir) + "/nvidia");
			} else if (probes.file_exists) {
				if (fw_env && fw_env[0] != '\0') {
					has_nv_fw = probes.file_exists(fw_env) &&
						    probes.file_exists(std::string(fw_env) + "/nvidia");
				} else if (paths.mode == LayoutMode::Installed) {
					has_nv_fw = probes.file_exists(paths.share_dir + "/firmware/nvidia");
				} else {
					static constexpr const char kInTreeFwRel[] =
						"/third_party/macuda/cuda-shim/libtinynv/third_party/firmware/nvidia";
					has_nv_fw = (!paths.root.empty() && probes.file_exists(paths.root + kInTreeFwRel)) ||
						    probes.file_exists(paths.bin_dir + "/.." + kInTreeFwRel);
				}
			}
			std::string cuda_lib;
			if (const char *env = std::getenv("CINDER_CUDA_LIB"); env && env[0] != '\0') {
				cuda_lib = env;
			} else if (paths.mode == LayoutMode::Installed) {
				cuda_lib = paths.lib_dir + "/libcinder_cuda.dylib";
			} else {
				cuda_lib = paths.bin_dir + "/lib/libcinder_cuda.dylib";
			}
			const bool has_cuda_lib =
				probes.file_exists &&
				(probes.file_exists(cuda_lib) ||
				 (paths.mode == LayoutMode::InTree &&
				  probes.file_exists(paths.bin_dir + "/libcinder_cuda.dylib")));

			bool has_cubin = false;
			if (const char *env = std::getenv("CINDER_CUBIN"); env && env[0] != '\0') {
				has_cubin = probes.file_exists && probes.file_exists(env);
			} else if (paths.mode == LayoutMode::Installed) {
				has_cubin = dir_has_cubin(paths.share_dir, probes);
			} else {
				has_cubin = dir_has_cubin(paths.bin_dir + "/engine", probes) ||
					    dir_has_cubin(paths.bin_dir, probes);
			}

			if (!has_nv_fw || !has_cuda_lib || !has_cubin) {
				std::vector<std::string> nv_missing;
				if (!has_nv_fw)    nv_missing.push_back("NVIDIA GSP firmware");
				if (!has_cuda_lib) nv_missing.push_back("libcinder_cuda.dylib");
				if (!has_cubin)    nv_missing.push_back("cuda_sm*_ops.cubin");
				std::ostringstream miss_oss;
				for (size_t i = 0u; i < nv_missing.size(); ++i) {
					if (i > 0u) miss_oss << ", ";
					miss_oss << nv_missing[i];
				}
				c.status = CheckStatus::Warn;
				c.detail = "Core Metal/CPU binaries ready under " + paths.root +
					   " (missing CUDA assets: " + miss_oss.str() + ")";
				c.fix = (paths.mode == LayoutMode::Installed)
						? "Install NVIDIA GSP firmware and CUDA runtime/cubin under " + paths.root +
							  " (or set CINDER_NVIDIA_FIRMWARE_DIR / CINDER_CUDA_LIB / CINDER_CUBIN)"
						: "Run './scripts/fetch-macuda.sh', 'make cinderd-cuda cuda-client', and 'make engine-cubin' to enable NVIDIA CUDA acceleration";
			} else {
				c.status = CheckStatus::Pass;
				c.detail = std::string(paths.mode == LayoutMode::Installed ? "Installed prefix " : "In-tree build ") +
					   paths.root + " complete (Core + NVIDIA CUDA + GSP firmware + cubin)";
			}
		} else {
			/* CINDER_HIP_LIB / CINDER_HSACO overrides win; otherwise the layout default is probed. */
			std::string hip_lib = find_hip_library(paths);
			if (hip_lib.empty())
				hip_lib = (paths.mode == LayoutMode::Installed)
						  ? (paths.lib_dir + "/libamdhip64.dylib")
						  : (paths.bin_dir + "/hip/libamdhip64.dylib");
			std::string hsaco = find_hsaco_file(paths);
			if (hsaco.empty())
				hsaco = (paths.mode == LayoutMode::Installed)
						? (paths.share_dir + "/r9700_ops.hsaco")
						: (paths.bin_dir + "/engine/r9700_ops.hsaco");
			const bool has_hip   = probes.file_exists && probes.file_exists(hip_lib);
			const bool has_hsaco = probes.file_exists && probes.file_exists(hsaco);

			if (!has_hip || !has_hsaco) {
				c.status = CheckStatus::Warn;
				c.detail = "Core Metal/CPU binaries ready under " + paths.root +
					   " (R9700 HIP runtime/HSACO not installed)";
				if (paths.mode == LayoutMode::Installed) {
					InstallManifest manifest;
					const bool has_source = (load_install_manifest(paths.manifest_path, manifest) == 0 &&
								 !manifest.source_root.empty());
					c.fix = has_source
							? "Run 'cinder runtime install hip' to enable R9700 HIP acceleration"
							: "Install a HIP-enabled Cinder release, or run 'cinder runtime install hip "
							  "--source /path/to/cinder' from a Cinder source checkout";
				} else {
					c.fix = "Run 'cinder runtime install hip' (or 'make hip engine-hsaco') to enable R9700 HIP acceleration";
				}
			} else {
				c.status = CheckStatus::Pass;
				c.detail = std::string(paths.mode == LayoutMode::Installed ? "Installed prefix " : "In-tree build ") +
					   paths.root + " complete (Core + HIP 7 + gfx1201 HSACO)";
			}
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
			if (i + 1u >= args.size()) {
				std::fprintf(stderr, "cinder doctor: --socket requires a path\n");
				return 2;
			}
			sock = args[++i];
		} else if (a == "-h" || a == "--help") {
			std::printf("Usage: cinder doctor [--json] [--socket PATH]\n");
			return 0;
		} else {
			std::fprintf(stderr, "cinder doctor: unknown option '%s'\n", a.c_str());
			return 2;
		}
	}

	const auto checks = run_doctor_checks(paths, sock, make_default_doctor_probes());
	if (json_out) {
		std::string s = format_doctor_json(checks);
		std::fwrite(s.data(), 1u, s.size(), stdout);
	} else {
		std::string s = format_doctor_human(checks);
		std::fwrite(s.data(), 1u, s.size(), stdout);
	}

	for (const auto &c : checks) {
		if (c.status == CheckStatus::Fail)
			return 1;
	}
	return 0;
}

} /* namespace cinder::cli */
