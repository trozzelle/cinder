/*
 * cinderd_power.h
 *
 * Daemon power & acoustic manager: owns the GPU power cap and the SMU
 * OverDrive fan/acoustic knobs behind an injectable hardware-ops table, so the
 * state machine, validation and persistence are testable offline. The live
 * amdgpu_dpm_* adapter lives in cinderd_power_hw.c and is linked into cinderd
 * only.
 *
 * Every operation returns 0 or a negated Linux wire errno (-CINDER_LX_*).
 */
#ifndef CINDERD_POWER_H
#define CINDERD_POWER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cinder_wire.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Matches upstream kgd_pp_interface.h enum pp_power_limit_level */
enum cinder_pwr_limit_level {
	CINDER_PWR_LIMIT_MIN     = -1,
	CINDER_PWR_LIMIT_CURRENT = 0,
	CINDER_PWR_LIMIT_DEFAULT = 1,
	CINDER_PWR_LIMIT_MAX     = 2,
};

/* Matches upstream kgd_pp_interface.h enum pp_clock_type OD fan entries */
enum cinder_od_clk_type {
	CINDER_OD_FAN_CURVE              = 19,
	CINDER_OD_ACOUSTIC_LIMIT         = 20,
	CINDER_OD_ACOUSTIC_TARGET        = 21,
	CINDER_OD_FAN_TARGET_TEMPERATURE = 22,
	CINDER_OD_FAN_MINIMUM_PWM        = 23,
	CINDER_OD_FAN_ZERO_RPM_ENABLE    = 24,
};

/* Matches upstream kgd_pp_interface.h enum PP_OD_DPM_TABLE_COMMAND */
enum cinder_od_cmd {
	CINDER_OD_CMD_RESTORE_DEFAULT     = 5,
	CINDER_OD_CMD_COMMIT              = 6,
	CINDER_OD_CMD_FAN_CURVE           = 8,
	CINDER_OD_CMD_ACOUSTIC_LIMIT      = 9,
	CINDER_OD_CMD_ACOUSTIC_TARGET     = 10,
	CINDER_OD_CMD_FAN_TARGET_TEMP     = 11,
	CINDER_OD_CMD_FAN_MINIMUM_PWM     = 12,
	CINDER_OD_CMD_FAN_ZERO_RPM_ENABLE = 13,
};

/*
 * Hardware backend. Every call returns 0 (or, for emit_od_text, the number of
 * bytes written) on success and a negated Linux errno on failure.
 * emit_od_text writes a NUL-terminated string; an empty string means the table
 * is unsupported.
 */
struct cinder_power_hw_ops {
	int  (*get_power_limit)(void *ctx, int level, uint32_t *watts_out);
	int  (*set_power_limit)(void *ctx, uint32_t watts);
	int  (*get_power_now)(void *ctx, uint32_t *watts_out);
	int  (*get_fan_rpm)(void *ctx, uint32_t *rpm_out);
	int  (*get_fan_pwm)(void *ctx, uint32_t *pwm_raw_out);
	bool (*is_overdrive_supported)(void *ctx);
	int  (*emit_od_text)(void *ctx, int od_clk_type, char *buf, size_t buf_size);
	int  (*od_edit)(void *ctx, uint32_t od_cmd, long *inputs, uint32_t count);
};

struct cinder_power_telemetry {
	bool     power_cap_valid;
	uint16_t power_cap_w;
	uint16_t power_cap_default_w;
	bool     fan_valid;
	uint16_t fan_rpm;
	uint8_t  fan_pwm_pct;
};

struct cinderd_power;

/*
 * Pure OD text parsers (exposed for unit tests).
 *
 * parse_od_scalar: val_header is the table header line (e.g.
 * "OD_ACOUSTIC_LIMIT:"), the following line carries the current value, and
 * range_key (e.g. "ACOUSTIC_LIMIT") names the "<key>: <min> <max>" range
 * line. Returns false (leaving *out untouched) for empty, malformed or
 * 0..0-range (unsupported) text.
 *
 * parse_od_fan_curve: reads the "OD_FAN_CURVE:" points ("i: <T>C <P>%", up to
 * CINDER_POWER_MAX_FAN_CURVE_POINTS) and the "FAN_CURVE(hotspot temp)" /
 * "FAN_CURVE(fan speed)" ranges. Outputs are written only on success.
 */
bool cinder_power_parse_od_scalar(const char *text, const char *val_header,
				  const char *range_key,
				  struct cinder_power_range_u32 *out);
bool cinder_power_parse_od_fan_curve(const char *text,
				     struct cinder_power_fan_curve_point *pts_out,
				     uint32_t *count_out,
				     uint32_t *temp_min_out, uint32_t *temp_max_out,
				     uint32_t *pwm_min_out, uint32_t *pwm_max_out);

/*
 * config_path NULL or "" disables persistence. When load_config is true and
 * persistence is enabled, an existing power.json is loaded as the saved
 * configuration (a missing file is normal; a corrupt one is ignored with a
 * warning). Returns NULL on allocation failure or when ops/ops members are
 * missing.
 */
struct cinderd_power *cinderd_power_create(const struct cinder_power_hw_ops *ops,
					   void *hw_ctx,
					   const char *config_path,
					   bool load_config);
void cinderd_power_destroy(struct cinderd_power *mgr);

/*
 * Startup replay: applies the loaded power.json resiliently (unsupported or
 * out-of-range fields are skipped with a stderr warning), then, if
 * cli_power_limit_w > 0, applies it as an override without touching power.json.
 */
void cinderd_power_apply_startup(struct cinderd_power *mgr, uint32_t cli_power_limit_w);

int32_t cinderd_power_get(struct cinderd_power *mgr, struct cinder_power_state_resp *out);

/*
 * Validates the whole request against live hardware limits before any write.
 * On success *out is a fresh snapshot; a persistence failure is reported in
 * out->persist_err while the call still returns 0.
 */
int32_t cinderd_power_apply(struct cinderd_power *mgr,
			    const struct cinder_power_set_req *req,
			    struct cinder_power_state_resp *out);

/* Lightweight locked read of the current/default cap and fan RPM/PWM. */
void cinderd_power_telemetry_snapshot(struct cinderd_power *mgr,
				      struct cinder_power_telemetry *out);

/* Implemented in src/cinderd_power_hw.c (linked into cinderd only). */
const struct cinder_power_hw_ops *cinderd_power_amdgpu_ops(void);

#ifdef __cplusplus
}
#endif

#endif /* CINDERD_POWER_H */
