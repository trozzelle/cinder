/*
 * cinder_power_config.h
 *
 * Pure C11 persistence for the daemon's power & acoustic settings
 * (~/.config/cinder/power.json, JSON schema version 1).
 *
 * Every function returns 0 on success or a negative host errno
 * (-ENOENT, -EINVAL, -ELOOP, -EFBIG, -ENOSPC, ...).
 *
 * Saves are atomic (tmp file + fsync + rename), files are created 0600, and
 * symlinks at the target path are refused on both load and save.
 */
#ifndef CINDER_POWER_CONFIG_H
#define CINDER_POWER_CONFIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cinder_wire.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Upper bound on the size of a power.json that load will accept. */
#define CINDER_POWER_CONFIG_MAX_BYTES 16384u

struct cinder_power_config {
	uint32_t present_mask;          /* CINDER_POWER_FIELD_* bits that carry a value */
	bool     allow_over_default;
	uint32_t power_limit_w;
	uint32_t acoustic_limit_rpm;
	uint32_t acoustic_target_rpm;
	uint32_t fan_target_temp_c;
	uint32_t fan_min_pwm_pct;
	uint32_t zero_rpm_enable;
	uint32_t fan_curve_count;       /* 0..CINDER_POWER_MAX_FAN_CURVE_POINTS */
	struct cinder_power_fan_curve_point fan_curve[CINDER_POWER_MAX_FAN_CURVE_POINTS];
};

/* Zero all fields (nothing present). */
void cinder_power_config_init(struct cinder_power_config *cfg);

/*
 * Resolve the config path: $CINDER_POWER_CONFIG, else
 * $XDG_CONFIG_HOME/cinder/power.json, else $HOME/.config/cinder/power.json.
 * -ENOENT when no variable yields a base, -ENOSPC when the path does not fit.
 */
int cinder_power_config_default_path(char *out, size_t out_size);

/* Strictly parse json[0..len); *out is written only on success. */
int cinder_power_config_parse(const char *json, size_t len,
			      struct cinder_power_config *out);

/*
 * Render deterministic JSON (NUL-terminated) for the fields present in
 * cfg->present_mask. *written_out (optional) receives the length excluding
 * the NUL.
 */
int cinder_power_config_format(const struct cinder_power_config *cfg,
			       char *out, size_t out_size, size_t *written_out);

/* Read and parse a regular file at path; symlinks yield -ELOOP. */
int cinder_power_config_load(const char *path, struct cinder_power_config *out);

/*
 * Atomically persist cfg to path. An empty present_mask removes the file.
 * A symlink at path yields -ELOOP and is left untouched.
 */
int cinder_power_config_save(const char *path, const struct cinder_power_config *cfg);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_POWER_CONFIG_H */
