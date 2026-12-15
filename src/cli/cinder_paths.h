/*
 * Cinder CLI: src/cli/cinder_paths.h
 *
 * Executable-relative prefix resolution, asset discovery, and install.json
 * manifest persistence shared across all `cinder` subcommands.
 */
#ifndef CINDER_CLI_PATHS_H
#define CINDER_CLI_PATHS_H

#include <cstdint>
#include <string>
#include <vector>

namespace cinder::cli {

enum class LayoutMode : uint8_t {
	Installed = 0, /* <prefix>/bin/cinder -> <prefix>/{libexec/cinder,lib,share/cinder} */
	InTree    = 1, /* <repo>/build/cinder -> <repo>/build/{metal,hip,engine,...} */
};

struct InstallPaths {
	LayoutMode  mode = LayoutMode::InTree;
	std::string exe_path;
	std::string root;        /* <prefix> in Installed mode; <repo> in InTree mode */
	std::string bin_dir;     /* <prefix>/bin or <repo>/build */
	std::string libexec_dir; /* <prefix>/libexec/cinder or <repo>/build */
	std::string lib_dir;     /* <prefix>/lib or <repo>/build */
	std::string share_dir;   /* <prefix>/share/cinder or <repo>/build */
	std::string manifest_path;
};
struct RuntimeRecord {
	std::string              name;
	std::string              version;
	std::vector<std::string> files; /* relative paths under prefix */
};

struct InstallManifest {
	std::string                version;
	std::string                installed_at;
	std::string                source_root;
	std::vector<RuntimeRecord> runtimes;
};

/* Pure prefix detector from a canonical executable path (for unit testing). */
InstallPaths resolve_install_paths_from_exe(const std::string &canonical_exe_path);

/* Resolve from the current process executable (_NSGetExecutablePath + realpath). */
InstallPaths resolve_current_install_paths();

/*
 * Rewrite a Homebrew Cellar-rooted Installed layout onto its version-stable
 * <prefix>/opt/<formula>[/libexec] symlink so LaunchAgents survive
 * `brew upgrade`. Returns `paths` unchanged unless mode is Installed, root is
 * <prefix>/Cellar/<formula>/<ver>[/libexec], and the opt/ path exists and
 * resolves (realpath) to the same directory as root.
 */
InstallPaths resolve_stable_service_paths(const InstallPaths &paths);

/* Resolve external macrdna SDK prefix and tools (canonical discovery order). */
std::string find_macrdna_prefix();
std::string find_macrdna_stat();

/* Resolve individual executables and runtime assets with environment overrides. */
std::string find_libexec_binary(const InstallPaths &p, const std::string &name);
std::string find_hip_library(const InstallPaths &p);
std::string find_hsaco_file(const InstallPaths &p);
std::string read_cinder_version(const InstallPaths &p);
std::string cinder_build_id();
std::string default_socket_path();
std::string default_models_dir();
std::string default_calibration_path();
/* Read/write install.json. Returns 0 on success or negated errno. */
int load_install_manifest(const std::string &path, InstallManifest &out, std::string *err = nullptr);
int save_install_manifest(const std::string &path, const InstallManifest &m, std::string *err = nullptr);

/* Returns true iff rel_path is non-empty, relative, and contains no '..' segments or NULs. */
bool is_safe_relative_path(const std::string &rel_path);

} /* namespace cinder::cli */

#endif /* CINDER_CLI_PATHS_H */
