/*
 * Cinder: cinderd_power_hw.c
 *
 * Live upstream amdgpu_dpm_* hardware ops adapter for cinderd_power,
 * linked exclusively into cinderd against libmacamgdu-cinder.a.
 * Keeps third_party/mac_linuxgpu unmodified.
 *
 * amdgpu_dpm_* returns Linux negative errnos, which match the wire errno
 * convention, so they are passed through unchanged.
 */

#include "cinderd_power.h"
#include "cinder_wire.h"

#include <stdlib.h>
#include <string.h>

struct amdgpu_device;

/* Matches kgd_pp_interface.h / amdgpu_smu.h ABI constants */
#define CINDER_PP_PWR_TYPE_SUSTAINED      0
#define CINDER_SMU_DEFAULT_PPT_LIMIT      0u
#define CINDER_PP_SENSOR_GPU_AVG_POWER    15 /* AMDGPU_PP_SENSOR_GPU_AVG_POWER */
#define CINDER_PP_SENSOR_GPU_INPUT_POWER  16 /* AMDGPU_PP_SENSOR_GPU_INPUT_POWER */
#define CINDER_OD_PAGE_SIZE               16384 /* Apple Silicon arm64 PAGE_SIZE (linuxu shims/sysfs.c) */
#define CINDER_DPM_ENOTSUPP_LINUXU        62    /* linuxu headers ENOTSUPP */
#define CINDER_DPM_ENOTSUPP_KERNEL        524   /* Linux kernel-internal ENOTSUPP */

extern int amdgpu_dpm_get_power_limit(struct amdgpu_device *adev,
				      uint32_t *limit,
				      int pp_limit_level,
				      int power_type);
extern int amdgpu_dpm_set_power_limit(struct amdgpu_device *adev,
				      uint32_t limit_type,
				      uint32_t limit);
extern int amdgpu_dpm_read_sensor(struct amdgpu_device *adev,
				  int sensor,
				  void *data,
				  uint32_t *size);
extern int amdgpu_dpm_get_fan_speed_rpm(struct amdgpu_device *adev,
					uint32_t *speed);
extern int amdgpu_dpm_get_fan_speed_pwm(struct amdgpu_device *adev,
					uint32_t *speed);
extern int amdgpu_dpm_is_overdrive_supported(struct amdgpu_device *adev);
extern int amdgpu_dpm_emit_clock_levels(struct amdgpu_device *adev,
					int type,
					char *buf,
					int *offset);
extern int amdgpu_dpm_odn_edit_dpm_table(struct amdgpu_device *adev,
					 uint32_t type,
					 long *input,
					 uint32_t size);

/* Map both ENOTSUPP values to EOPNOTSUPP; -62 would otherwise read as -ETIME. */
static int normalize_dpm_err(int ret)
{
	if (ret == -CINDER_DPM_ENOTSUPP_LINUXU || ret == -CINDER_DPM_ENOTSUPP_KERNEL)
		return -CINDER_LX_EOPNOTSUPP;
	return ret;
}

static int hw_get_power_limit(void *ctx, int level, uint32_t *watts_out)
{
	if (!ctx)
		return -CINDER_LX_ENODEV;
	return normalize_dpm_err(amdgpu_dpm_get_power_limit((struct amdgpu_device *)ctx,
							    watts_out, level,
							    CINDER_PP_PWR_TYPE_SUSTAINED));
}

static int hw_set_power_limit(void *ctx, uint32_t watts)
{
	if (!ctx)
		return -CINDER_LX_ENODEV;
	return normalize_dpm_err(amdgpu_dpm_set_power_limit((struct amdgpu_device *)ctx,
							    CINDER_SMU_DEFAULT_PPT_LIMIT, watts));
}

static int hw_get_power_now(void *ctx, uint32_t *watts_out)
{
	struct amdgpu_device *adev = ctx;
	uint32_t raw = 0;
	uint32_t sz = (uint32_t)sizeof(raw);
	int r;

	if (!adev)
		return -CINDER_LX_ENODEV;
	r = normalize_dpm_err(amdgpu_dpm_read_sensor(adev, CINDER_PP_SENSOR_GPU_AVG_POWER,
							&raw, &sz));
	if (r != 0) {
		raw = 0;
		sz = (uint32_t)sizeof(raw);
		r = normalize_dpm_err(amdgpu_dpm_read_sensor(adev, CINDER_PP_SENSOR_GPU_INPUT_POWER,
							     &raw, &sz));
	}
	if (r != 0)
		return r;
	*watts_out = raw >> 8;
	return 0;
}

static int hw_get_fan_rpm(void *ctx, uint32_t *rpm_out)
{
	if (!ctx)
		return -CINDER_LX_ENODEV;
	return normalize_dpm_err(amdgpu_dpm_get_fan_speed_rpm((struct amdgpu_device *)ctx, rpm_out));
}

static int hw_get_fan_pwm(void *ctx, uint32_t *pwm_raw_out)
{
	if (!ctx)
		return -CINDER_LX_ENODEV;
	return normalize_dpm_err(amdgpu_dpm_get_fan_speed_pwm((struct amdgpu_device *)ctx,
							      pwm_raw_out));
}

static bool hw_is_overdrive_supported(void *ctx)
{
	if (!ctx)
		return false;
	return normalize_dpm_err(amdgpu_dpm_is_overdrive_supported((struct amdgpu_device *)ctx)) > 0;
}

static int hw_emit_od_text(void *ctx, int od_clk_type, char *buf, size_t buf_size)
{
	void *page = NULL;
	int offset = 0;
	int r;
	size_t n;

	if (!ctx)
		return -CINDER_LX_ENODEV;
	if (!buf || buf_size == 0)
		return -CINDER_LX_EINVAL;
	/* sysfs_emit_at requires a page-aligned buffer */
	if (posix_memalign(&page, CINDER_OD_PAGE_SIZE, CINDER_OD_PAGE_SIZE) != 0)
		return -CINDER_LX_ENOMEM;
	memset(page, 0, CINDER_OD_PAGE_SIZE);
	r = normalize_dpm_err(amdgpu_dpm_emit_clock_levels((struct amdgpu_device *)ctx,
							   od_clk_type, (char *)page, &offset));
	if (r != 0) {
		free(page);
		return r;
	}
	if (offset < 0)
		offset = 0;
	if (offset > CINDER_OD_PAGE_SIZE - 1)
		offset = CINDER_OD_PAGE_SIZE - 1;
	n = (size_t)offset;
	if (n > buf_size - 1)
		n = buf_size - 1;
	memcpy(buf, page, n);
	buf[n] = '\0';
	free(page);
	return 0;
}

static int hw_od_edit(void *ctx, uint32_t od_cmd, long *inputs, uint32_t count)
{
	if (!ctx)
		return -CINDER_LX_ENODEV;
	return normalize_dpm_err(amdgpu_dpm_odn_edit_dpm_table((struct amdgpu_device *)ctx,
							       od_cmd, inputs, count));
}

static const struct cinder_power_hw_ops g_amdgpu_ops = {
	.get_power_limit        = hw_get_power_limit,
	.set_power_limit        = hw_set_power_limit,
	.get_power_now          = hw_get_power_now,
	.get_fan_rpm            = hw_get_fan_rpm,
	.get_fan_pwm            = hw_get_fan_pwm,
	.is_overdrive_supported = hw_is_overdrive_supported,
	.emit_od_text           = hw_emit_od_text,
	.od_edit                = hw_od_edit,
};

const struct cinder_power_hw_ops *cinderd_power_amdgpu_ops(void)
{
	return &g_amdgpu_ops;
}
