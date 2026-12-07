/*
 * Cinder: cinder_firmware.h
 *
 * External AMD GPU firmware directory resolution and runtime loader.
 *
 * Keeps proprietary linux-firmware microcode blobs (LICENSE.amdgpu) out of the
 * statically linked cinderd executable (EMBED_FIRMWARE=0 in mk/cinder_lib.mk)
 * and loads amdgpu .bin images from disk into mac_linuxgpu's fw_table_adopt()
 * before amdgpu_pci_probe().
 */
#ifndef CINDER_FIRMWARE_H
#define CINDER_FIRMWARE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CINDER_FW_MIN_BYTES 16u
#define CINDER_FW_MAX_BYTES (32u * 1024u * 1024u)
#define CINDER_FW_MAX_DEPTH 4u

typedef int (*cinder_fw_adopt_fn)(const char *name, uint8_t *blob, size_t size);

struct cinder_firmware_load_stats {
	size_t loaded;
	size_t skipped;
	int    errs;
	char   resolved_dir[1024];
};

/*
 * Resolve the amdgpu firmware directory (a directory containing .bin files):
 *   1. override_dir (if non-empty) — accepts <dir> containing .bin files or <dir>/amdgpu.
 *      If explicitly set and invalid, fails fast without falling through.
 *   2. env_dir ($CINDER_FIRMWARE_DIR, if override_dir is NULL/empty) — same rule.
 *   3. exe_dir-relative candidates (never probes CWD):
 *        - <prefix>/libexec/cinder -> <prefix>/share/cinder/firmware/amdgpu
 *        - <prefix>/bin            -> <prefix>/share/cinder/firmware/amdgpu
 *        - <repo>/build            -> <repo>/third_party/mac_linuxgpu/build/firmware/amdgpu
 *        - <repo>/build/<subdir>   -> <repo>/third_party/mac_linuxgpu/build/firmware/amdgpu
 *
 * When exe_dir is NULL, resolves the current executable's directory via
 * _NSGetExecutablePath() + realpath().
 *
 * Returns 0 on success (writing the resolved path into out_dir), or negative
 * errno (-EINVAL, -ENOENT, -ENAMETOOLONG).
 */
int cinder_firmware_resolve_dir(const char *override_dir,
				const char *env_dir,
				const char *exe_dir,
				char *out_dir,
				size_t out_dir_sz);

/*
 * Load all regular .bin files under amdgpu_dir into adopt_fn under the
 * upstream request_firmware() name "amdgpu/<relpath>".
 *
 * Skips dotfiles, symlinks, non-regular entries, and non-.bin files
 * (e.g., LICENSE.amdgpu, WHENCE). Rejects .bin files outside
 * [CINDER_FW_MIN_BYTES, CINDER_FW_MAX_BYTES] (incrementing stats->errs).
 *
 * Ownership: transfers malloc()'d blob to adopt_fn; frees blob and increments
 * stats->errs if adopt_fn returns non-zero.
 *
 * Returns 0 when loaded > 0 and errs == 0, -ENOENT when amdgpu_dir cannot be
 * opened or yields 0 loadable .bin files, -EIO when one or more .bin files
 * failed to read/validate/adopt, or -EINVAL on invalid arguments.
 */
int cinder_firmware_load_dir(const char *amdgpu_dir,
			     cinder_fw_adopt_fn adopt_fn,
			     struct cinder_firmware_load_stats *stats_out);

/* Resolve directory (using override_dir, then getenv("CINDER_FIRMWARE_DIR"),
 * then exe-relative defaults) and load all .bin images into adopt_fn. */
int cinder_firmware_load_default(const char *override_dir,
				 cinder_fw_adopt_fn adopt_fn,
				 struct cinder_firmware_load_stats *stats_out);

/*
 * Resolve the external NVIDIA GSP firmware root directory (the parent
 * directory passed to libtinynv's TINYNV_FW_DIR, such that
 * <root>/nvidia/<chip>/gsp/<file>.bin exists):
 *   1. override_dir (if non-empty): accepts <root> containing nvidia/ with
 *      at least one regular .bin file, OR <root>/nvidia itself (normalizing
 *      back to <root>). Fails fast (-ENOENT) if explicitly set and invalid.
 *   2. env_dir ($CINDER_NVIDIA_FIRMWARE_DIR, if override_dir is NULL/empty):
 *      same rule; fails fast if explicitly set and invalid.
 *   3. exe_dir-relative defaults (never probes CWD):
 *        - <prefix>/libexec/cinder -> <prefix>/share/cinder/firmware
 *        - <prefix>/bin            -> <prefix>/share/cinder/firmware
 *        - <repo>/build            -> <repo>/third_party/macuda/cuda-shim/libtinynv/third_party/firmware
 *        - <repo>/build/<subdir>   -> <repo>/third_party/macuda/cuda-shim/libtinynv/third_party/firmware
 *
 * Returns 0 on success or negative errno (-EINVAL, -ENOENT, -ENAMETOOLONG).
 */
int cinder_nvidia_firmware_resolve_dir(const char *override_dir,
				       const char *env_dir,
				       const char *exe_dir,
				       char *out_dir,
				       size_t out_dir_sz);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_FIRMWARE_H */
