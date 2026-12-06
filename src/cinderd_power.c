/*
 * cinderd_power.c
 *
 * Daemon power & acoustic manager. Pure policy: all hardware access goes
 * through struct cinder_power_hw_ops, so this file carries no amdgpu symbols
 * and links into offline tests. The live adapter is cinderd_power_hw.c.
 *
 * Text formats parsed here come from the SMU v14.0.2 OverDrive emitters
 * (smu_v14_0_2_ppt.c, smu_v14_0_2_emit_clk_levels):
 *
 *   OD_ACOUSTIC_LIMIT:\n<cur>\nOD_RANGE:\nACOUSTIC_LIMIT: <min> <max>\n
 *   OD_FAN_CURVE:\n<i>: <T>C <P>%\n...OD_RANGE:\n
 *       FAN_CURVE(hotspot temp): <min>C <max>C\n
 *       FAN_CURVE(fan speed): <min>% <max>%\n
 */

#include "cinderd_power.h"
#include "cinder_power_config.h"

#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OD_TEXT_BUF_SIZE 4096u

static const uint32_t k_fan_group_curve  = CINDER_POWER_FIELD_FAN_CURVE;
static const uint32_t k_fan_group_legacy = CINDER_POWER_FIELD_FAN_MIN_PWM;
static const uint32_t k_fan_group_auto   = CINDER_POWER_FIELD_ACOUSTIC_LIMIT |
					   CINDER_POWER_FIELD_ACOUSTIC_TARGET |
					   CINDER_POWER_FIELD_FAN_TARGET_TEMP;

struct cinderd_power {
	pthread_mutex_t                    lock;
	const struct cinder_power_hw_ops  *ops;
	void                              *hw_ctx;
	char                              *config_path;
	bool                               config_enabled;
	bool                               od_dirty;   /* an OD commit has landed since boot */
	struct cinder_power_config         saved_cfg;  /* mirrors power.json on disk */
	uint32_t                           source_mask;
	uint32_t                           startup_saved_mask; /* fields replayed from power.json */
};

/* ------------------------------------------------------------------------- */
/* OD scalar knob descriptors                                                */
/* ------------------------------------------------------------------------- */

struct od_scalar_desc {
	uint32_t    field;      /* CINDER_POWER_FIELD_* */
	uint32_t    cap;        /* CINDER_POWER_CAP_* */
	int         clk;        /* enum cinder_od_clk_type */
	uint32_t    cmd;        /* enum cinder_od_cmd */
	const char *header;
	const char *range_key;
	size_t      resp_off;   /* offsetof(state_resp, <range>) */
	size_t      req_off;    /* offsetof(set_req, <value>) */
	size_t      cfg_off;    /* offsetof(config, <value>) */
	const char *name;
};

static const struct od_scalar_desc k_scalars[] = {
	{ CINDER_POWER_FIELD_ACOUSTIC_LIMIT, CINDER_POWER_CAP_ACOUSTIC_LIMIT,
	  CINDER_OD_ACOUSTIC_LIMIT, CINDER_OD_CMD_ACOUSTIC_LIMIT,
	  "OD_ACOUSTIC_LIMIT:", "ACOUSTIC_LIMIT",
	  offsetof(struct cinder_power_state_resp, acoustic_limit_rpm),
	  offsetof(struct cinder_power_set_req, acoustic_limit_rpm),
	  offsetof(struct cinder_power_config, acoustic_limit_rpm),
	  "acoustic_limit_rpm" },
	{ CINDER_POWER_FIELD_ACOUSTIC_TARGET, CINDER_POWER_CAP_ACOUSTIC_TARGET,
	  CINDER_OD_ACOUSTIC_TARGET, CINDER_OD_CMD_ACOUSTIC_TARGET,
	  "OD_ACOUSTIC_TARGET:", "ACOUSTIC_TARGET",
	  offsetof(struct cinder_power_state_resp, acoustic_target_rpm),
	  offsetof(struct cinder_power_set_req, acoustic_target_rpm),
	  offsetof(struct cinder_power_config, acoustic_target_rpm),
	  "acoustic_target_rpm" },
	{ CINDER_POWER_FIELD_FAN_TARGET_TEMP, CINDER_POWER_CAP_FAN_TARGET_TEMP,
	  CINDER_OD_FAN_TARGET_TEMPERATURE, CINDER_OD_CMD_FAN_TARGET_TEMP,
	  "FAN_TARGET_TEMPERATURE:", "TARGET_TEMPERATURE",
	  offsetof(struct cinder_power_state_resp, fan_target_temp_c),
	  offsetof(struct cinder_power_set_req, fan_target_temp_c),
	  offsetof(struct cinder_power_config, fan_target_temp_c),
	  "fan_target_temp_c" },
	{ CINDER_POWER_FIELD_FAN_MIN_PWM, CINDER_POWER_CAP_FAN_MIN_PWM,
	  CINDER_OD_FAN_MINIMUM_PWM, CINDER_OD_CMD_FAN_MINIMUM_PWM,
	  "FAN_MINIMUM_PWM:", "MINIMUM_PWM",
	  offsetof(struct cinder_power_state_resp, fan_min_pwm_pct),
	  offsetof(struct cinder_power_set_req, fan_min_pwm_pct),
	  offsetof(struct cinder_power_config, fan_min_pwm_pct),
	  "fan_min_pwm_pct" },
	{ CINDER_POWER_FIELD_ZERO_RPM, CINDER_POWER_CAP_ZERO_RPM,
	  CINDER_OD_FAN_ZERO_RPM_ENABLE, CINDER_OD_CMD_FAN_ZERO_RPM_ENABLE,
	  "FAN_ZERO_RPM_ENABLE:", "ZERO_RPM_ENABLE",
	  offsetof(struct cinder_power_state_resp, zero_rpm_enable),
	  offsetof(struct cinder_power_set_req, zero_rpm_enable),
	  offsetof(struct cinder_power_config, zero_rpm_enable),
	  "zero_rpm_enable" },
};
#define N_SCALARS (sizeof(k_scalars) / sizeof(k_scalars[0]))

static struct cinder_power_range_u32 *resp_range(struct cinder_power_state_resp *r,
						 const struct od_scalar_desc *d)
{
	return (struct cinder_power_range_u32 *)((char *)r + d->resp_off);
}

static uint32_t req_value(const struct cinder_power_set_req *r, const struct od_scalar_desc *d)
{
	return *(const uint32_t *)((const char *)r + d->req_off);
}

static uint32_t *cfg_value(struct cinder_power_config *c, const struct od_scalar_desc *d)
{
	return (uint32_t *)((char *)c + d->cfg_off);
}

static uint32_t field_cap(uint32_t field)
{
	if (field == CINDER_POWER_FIELD_POWER_LIMIT)
		return CINDER_POWER_CAP_POWER_LIMIT;
	if (field == CINDER_POWER_FIELD_FAN_CURVE)
		return CINDER_POWER_CAP_FAN_CURVE;
	for (size_t i = 0; i < N_SCALARS; i++)
		if (k_scalars[i].field == field)
			return k_scalars[i].cap;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* OD text parsers                                                           */
/* ------------------------------------------------------------------------- */

/* Copy the next line into buf (truncated), strip leading/trailing blanks. */
static bool next_line(const char **cursor, char *buf, size_t bufsz)
{
	const char *p = *cursor;
	size_t n = 0;

	if (*p == '\0')
		return false;
	while (*p != '\0' && *p != '\n') {
		if (n + 1 < bufsz)
			buf[n++] = *p;
		p++;
	}
	if (*p == '\n')
		p++;
	*cursor = p;
	while (n > 0 && (buf[n - 1] == '\r' || buf[n - 1] == ' ' || buf[n - 1] == '\t'))
		n--;
	buf[n] = '\0';
	return true;
}

static const char *skip_blanks(const char *p)
{
	while (*p == ' ' || *p == '\t')
		p++;
	return p;
}

/* Strict unsigned decimal; leading blanks allowed, no sign, no overflow. */
static bool scan_u32(const char **pp, uint32_t *out)
{
	const char *p = skip_blanks(*pp);
	uint64_t v = 0;

	if (*p < '0' || *p > '9')
		return false;
	while (*p >= '0' && *p <= '9') {
		v = v * 10u + (uint64_t)(*p - '0');
		if (v > UINT32_MAX)
			return false;
		p++;
	}
	*out = (uint32_t)v;
	*pp = p;
	return true;
}

static bool scan_char(const char **pp, char c)
{
	if (**pp != c)
		return false;
	(*pp)++;
	return true;
}

static bool at_end(const char *p)
{
	return *skip_blanks(p) == '\0';
}

/* "<min><unit> <max><unit>" where unit is 0 (none) or a single char. */
static bool scan_range(const char *p, char unit, uint32_t *min, uint32_t *max)
{
	if (!scan_u32(&p, min))
		return false;
	if (unit != '\0' && !scan_char(&p, unit))
		return false;
	if (!scan_u32(&p, max))
		return false;
	if (unit != '\0' && !scan_char(&p, unit))
		return false;
	if (!at_end(p) || *min > *max || (*min == 0 && *max == 0))
		return false;
	return true;
}

bool cinder_power_parse_od_scalar(const char *text, const char *val_header,
				  const char *range_key,
				  struct cinder_power_range_u32 *out)
{
	const char *cur = text;
	char line[256];
	size_t klen;
	bool have_hdr = false, have_val = false;
	uint32_t val = 0;

	if (!text || !val_header || !range_key || !out)
		return false;
	klen = strlen(range_key);

	while (next_line(&cur, line, sizeof(line))) {
		const char *p = skip_blanks(line);

		if (!have_hdr) {
			have_hdr = strcmp(p, val_header) == 0;
			continue;
		}
		if (!have_val) {
			if (!scan_u32(&p, &val) || !at_end(p))
				return false;
			have_val = true;
			continue;
		}
		if (strncmp(p, range_key, klen) == 0 && p[klen] == ':') {
			uint32_t mn, mx;

			if (!scan_range(p + klen + 1, '\0', &mn, &mx))
				return false;
			out->current = val;
			out->min = mn;
			out->max = mx;
			return true;
		}
	}
	return false;
}

bool cinder_power_parse_od_fan_curve(const char *text,
				     struct cinder_power_fan_curve_point *pts_out,
				     uint32_t *count_out,
				     uint32_t *temp_min_out, uint32_t *temp_max_out,
				     uint32_t *pwm_min_out, uint32_t *pwm_max_out)
{
	static const char k_temp_key[] = "FAN_CURVE(hotspot temp):";
	static const char k_pwm_key[] = "FAN_CURVE(fan speed):";
	const char *cur = text;
	char line[256];
	struct cinder_power_fan_curve_point pts[CINDER_POWER_MAX_FAN_CURVE_POINTS];
	uint32_t count = 0;
	uint32_t tmin = 0, tmax = 0, pmin = 0, pmax = 0;
	bool have_hdr = false, in_points = true, have_temp = false, have_pwm = false;

	if (!text || !pts_out || !count_out || !temp_min_out || !temp_max_out ||
	    !pwm_min_out || !pwm_max_out)
		return false;

	while (next_line(&cur, line, sizeof(line))) {
		const char *p = skip_blanks(line);

		if (!have_hdr) {
			have_hdr = strcmp(p, "OD_FAN_CURVE:") == 0;
			continue;
		}
		if (in_points && *p >= '0' && *p <= '9') {
			uint32_t idx, t, pw;

			if (count >= CINDER_POWER_MAX_FAN_CURVE_POINTS)
				return false;
			if (!scan_u32(&p, &idx) || idx != count || !scan_char(&p, ':') ||
			    !scan_u32(&p, &t) || !scan_char(&p, 'C') ||
			    !scan_u32(&p, &pw) || !scan_char(&p, '%') || !at_end(p) ||
			    t > UINT16_MAX || pw > UINT16_MAX)
				return false;
			pts[count].temp_c = (uint16_t)t;
			pts[count].pwm_pct = (uint16_t)pw;
			count++;
			continue;
		}
		in_points = false;
		if (strncmp(p, k_temp_key, sizeof(k_temp_key) - 1) == 0) {
			if (!scan_range(p + sizeof(k_temp_key) - 1, 'C', &tmin, &tmax))
				return false;
			have_temp = true;
		} else if (strncmp(p, k_pwm_key, sizeof(k_pwm_key) - 1) == 0) {
			if (!scan_range(p + sizeof(k_pwm_key) - 1, '%', &pmin, &pmax))
				return false;
			have_pwm = true;
		}
	}

	if (count == 0 || !have_temp || !have_pwm)
		return false;
	memcpy(pts_out, pts, count * sizeof(pts[0]));
	*count_out = count;
	*temp_min_out = tmin;
	*temp_max_out = tmax;
	*pwm_min_out = pmin;
	*pwm_max_out = pmax;
	return true;
}

/* ------------------------------------------------------------------------- */
/* Hardware snapshot                                                         */
/* ------------------------------------------------------------------------- */

static uint32_t pwm_raw_to_pct(uint32_t raw)
{
	uint64_t pct = ((uint64_t)raw * 100u + 127u) / 255u;

	return pct > 100u ? 100u : (uint32_t)pct;
}

static int32_t hw_err(int r)
{
	return (r < 0 && r > -4096) ? (int32_t)r : -CINDER_LX_EIO;
}

/* Fills hw (caps, limits, fan, OD tables); callers fill source/persist fields. */
static void read_hw_state_locked(struct cinderd_power *m, struct cinder_power_state_resp *hw)
{
	const struct cinder_power_hw_ops *ops = m->ops;
	void *ctx = m->hw_ctx;
	uint32_t cur, def, mn, mx, v;
	char buf[OD_TEXT_BUF_SIZE];

	memset(hw, 0, sizeof(*hw));

	if (ops->get_power_limit(ctx, CINDER_PWR_LIMIT_CURRENT, &cur) == 0 &&
	    ops->get_power_limit(ctx, CINDER_PWR_LIMIT_DEFAULT, &def) == 0 &&
	    ops->get_power_limit(ctx, CINDER_PWR_LIMIT_MIN, &mn) == 0 &&
	    ops->get_power_limit(ctx, CINDER_PWR_LIMIT_MAX, &mx) == 0) {
		hw->power_limit_current_w = cur;
		hw->power_limit_default_w = def;
		hw->power_limit_min_w = mn;
		hw->power_limit_max_w = mx;
		hw->caps_mask |= CINDER_POWER_CAP_POWER_LIMIT;
	}
	if (ops->get_power_now(ctx, &v) == 0) {
		hw->power_now_w = v;
		hw->caps_mask |= CINDER_POWER_CAP_POWER_NOW;
	}
	if (ops->get_fan_rpm(ctx, &v) == 0) {
		hw->fan_rpm = v;
		hw->caps_mask |= CINDER_POWER_CAP_FAN_RPM;
	}
	if (ops->get_fan_pwm(ctx, &v) == 0) {
		hw->fan_pwm_raw = v;
		hw->fan_pwm_pct = pwm_raw_to_pct(v);
		hw->caps_mask |= CINDER_POWER_CAP_FAN_PWM;
	}

	if (!ops->is_overdrive_supported(ctx))
		return;
	hw->caps_mask |= CINDER_POWER_CAP_OVERDRIVE;

	for (size_t i = 0; i < N_SCALARS; i++) {
		const struct od_scalar_desc *d = &k_scalars[i];
		struct cinder_power_range_u32 rng;

		memset(buf, 0, sizeof(buf));
		if (ops->emit_od_text(ctx, d->clk, buf, sizeof(buf)) < 0)
			continue;
		buf[sizeof(buf) - 1] = '\0';
		if (!cinder_power_parse_od_scalar(buf, d->header, d->range_key, &rng))
			continue;
		*resp_range(hw, d) = rng;
		hw->caps_mask |= d->cap;
	}

	memset(buf, 0, sizeof(buf));
	if (ops->emit_od_text(ctx, CINDER_OD_FAN_CURVE, buf, sizeof(buf)) >= 0) {
		buf[sizeof(buf) - 1] = '\0';
		if (cinder_power_parse_od_fan_curve(buf, hw->fan_curve, &hw->fan_curve_count,
						    &hw->fan_curve_temp_min, &hw->fan_curve_temp_max,
						    &hw->fan_curve_pwm_min, &hw->fan_curve_pwm_max))
			hw->caps_mask |= CINDER_POWER_CAP_FAN_CURVE;
	}
}

static void fill_state_locked(struct cinderd_power *m, struct cinder_power_state_resp *out,
			      int32_t persist_err)
{
	read_hw_state_locked(m, out);
	out->source_mask = m->source_mask;
	out->persisted_mask = m->saved_cfg.present_mask;
	out->persist_err = persist_err;
	if (m->config_enabled)
		snprintf(out->config_path, sizeof(out->config_path), "%s", m->config_path);
}

/* ------------------------------------------------------------------------- */
/* OD write helpers                                                          */
/* ------------------------------------------------------------------------- */

static int od_stage_scalar(struct cinderd_power *m, const struct od_scalar_desc *d, uint32_t value)
{
	long in = (long)value;

	return m->ops->od_edit(m->hw_ctx, d->cmd, &in, 1);
}

static int od_stage_curve(struct cinderd_power *m,
			  const struct cinder_power_fan_curve_point *pts, uint32_t count)
{
	for (uint32_t i = 0; i < count; i++) {
		long in[3] = { (long)i, (long)pts[i].temp_c, (long)pts[i].pwm_pct };
		int r = m->ops->od_edit(m->hw_ctx, CINDER_OD_CMD_FAN_CURVE, in, 3);

		if (r < 0)
			return r;
	}
	return 0;
}

static int od_commit(struct cinderd_power *m)
{
	int r = m->ops->od_edit(m->hw_ctx, CINDER_OD_CMD_COMMIT, NULL, 0);

	if (r >= 0)
		m->od_dirty = true;
	return r;
}

/* Single-knob restore; the SMU commits it itself. Whole-table restores
 * (size == 0) are never issued: smu_v14_0_2 clears FeatureCtrlMask after each
 * commit, so PMFW ignores the uploaded boot defaults, and the table upload
 * clobbers OverDriveTable.Ppt while an over-default power cap is active. */
static int od_restore_one(struct cinderd_power *m, uint32_t cmd)
{
	long in = (long)cmd;
	int r = m->ops->od_edit(m->hw_ctx, CINDER_OD_CMD_RESTORE_DEFAULT, &in, 1);

	if (r >= 0)
		m->od_dirty = true;
	return r;
}

/* Undo one uncommitted knob edit; the table is still pristine afterwards. */
static int od_unwind_one(struct cinderd_power *m, uint32_t cmd)
{
	bool was_dirty = m->od_dirty;
	int r = od_restore_one(m, cmd);

	if (r >= 0)
		m->od_dirty = was_dirty;
	return r;
}

/* A failed staging/commit leaves uncommitted edits behind in the SMU OD table;
 * undo the knobs that were staged unless a committed OD customization could be
 * lost. The power limit (PPT0) lives outside the OD table, so it never affects
 * this decision. */
static void od_rollback_staged_if_pristine(struct cinderd_power *m, uint32_t staged_mask)
{
	if (m->od_dirty || staged_mask == 0)
		return;
	for (size_t i = 0; i < N_SCALARS; i++)
		if (staged_mask & k_scalars[i].field)
			(void)od_unwind_one(m, k_scalars[i].cmd);
	if (staged_mask & CINDER_POWER_FIELD_FAN_CURVE)
		(void)od_unwind_one(m, CINDER_OD_CMD_FAN_CURVE);
}

/* ------------------------------------------------------------------------- */
/* Lifecycle                                                                 */
/* ------------------------------------------------------------------------- */

struct cinderd_power *cinderd_power_create(const struct cinder_power_hw_ops *ops,
					   void *hw_ctx,
					   const char *config_path,
					   bool load_config)
{
	struct cinderd_power *m;

	if (!ops || !ops->get_power_limit || !ops->set_power_limit || !ops->get_power_now ||
	    !ops->get_fan_rpm || !ops->get_fan_pwm || !ops->is_overdrive_supported ||
	    !ops->emit_od_text || !ops->od_edit)
		return NULL;

	m = calloc(1, sizeof(*m));
	if (!m)
		return NULL;
	if (pthread_mutex_init(&m->lock, NULL) != 0) {
		free(m);
		return NULL;
	}
	m->ops = ops;
	m->hw_ctx = hw_ctx;
	m->source_mask = CINDER_POWER_SRC_BOOT_DEFAULT;
	cinder_power_config_init(&m->saved_cfg);

	if (config_path && config_path[0] != '\0') {
		m->config_path = strdup(config_path);
		if (!m->config_path) {
			pthread_mutex_destroy(&m->lock);
			free(m);
			return NULL;
		}
		m->config_enabled = true;
		if (load_config) {
			struct cinder_power_config cfg;
			int r = cinder_power_config_load(m->config_path, &cfg);

			if (r == 0)
				m->saved_cfg = cfg;
			else if (r != -ENOENT)
				fprintf(stderr, "cinderd: power: ignoring unreadable %s (%s)\n",
					m->config_path, strerror(-r));
		}
	}
	return m;
}

void cinderd_power_destroy(struct cinderd_power *m)
{
	if (!m)
		return;
	pthread_mutex_destroy(&m->lock);
	free(m->config_path);
	free(m);
}

/* ------------------------------------------------------------------------- */
/* Validation shared by RPC apply and startup replay                          */
/* ------------------------------------------------------------------------- */

/* Bounds-check a fan curve against hw limits. */
static int32_t check_fan_curve(const struct cinder_power_state_resp *hw,
			       const struct cinder_power_fan_curve_point *pts, uint32_t count)
{
	if (count < 1 || count > CINDER_POWER_MAX_FAN_CURVE_POINTS)
		return -CINDER_LX_EINVAL;
	for (uint32_t i = 1; i < count; i++)
		if (pts[i].temp_c < pts[i - 1].temp_c)
			return -CINDER_LX_EINVAL;
	for (uint32_t i = 0; i < count; i++)
		if (pts[i].temp_c < hw->fan_curve_temp_min || pts[i].temp_c > hw->fan_curve_temp_max ||
		    pts[i].pwm_pct < hw->fan_curve_pwm_min || pts[i].pwm_pct > hw->fan_curve_pwm_max)
			return -CINDER_LX_ERANGE;
	return 0;
}

static int32_t validate_request(const struct cinder_power_set_req *req,
				const struct cinder_power_state_resp *hw,
				uint32_t *reset_eff_out)
{
	uint32_t set = req->set_mask, reset = req->reset_mask;
	uint32_t groups = 0, reset_eff = 0;
	bool lenient;

	if ((set == 0 && reset == 0) || (set & reset) != 0 ||
	    ((set | reset) & ~CINDER_POWER_FIELD_ALL) != 0 ||
	    (req->flags & ~(CINDER_POWER_SET_FLAG_PERSIST | CINDER_POWER_SET_FLAG_ALLOW_OVER_DEFAULT)) != 0)
		return -CINDER_LX_EINVAL;

	groups += (set & k_fan_group_curve) != 0;
	groups += (set & k_fan_group_legacy) != 0;
	groups += (set & k_fan_group_auto) != 0;
	if (groups > 1)
		return -CINDER_LX_EINVAL;

	if (set & CINDER_POWER_FIELD_POWER_LIMIT) {
		uint32_t w = req->power_limit_w;

		if (!(hw->caps_mask & CINDER_POWER_CAP_POWER_LIMIT))
			return -CINDER_LX_EOPNOTSUPP;
		if (w < hw->power_limit_min_w || w > hw->power_limit_max_w)
			return -CINDER_LX_ERANGE;
		if (w > hw->power_limit_default_w &&
		    !(req->flags & CINDER_POWER_SET_FLAG_ALLOW_OVER_DEFAULT))
			return -CINDER_LX_EPERM;
	}
	for (size_t i = 0; i < N_SCALARS; i++) {
		const struct od_scalar_desc *d = &k_scalars[i];
		const struct cinder_power_range_u32 *rng;
		uint32_t v;

		if (!(set & d->field))
			continue;
		if (!(hw->caps_mask & d->cap))
			return -CINDER_LX_EOPNOTSUPP;
		rng = (const struct cinder_power_range_u32 *)((const char *)hw + d->resp_off);
		v = req_value(req, d);
		if (v < rng->min || v > rng->max)
			return -CINDER_LX_ERANGE;
	}
	if (set & CINDER_POWER_FIELD_FAN_CURVE) {
		int32_t r;

		if (!(hw->caps_mask & CINDER_POWER_CAP_FAN_CURVE))
			return -CINDER_LX_EOPNOTSUPP;
		r = check_fan_curve(hw, req->fan_curve, req->fan_curve_count);
		if (r != 0)
			return r;
	}

	/* Bulk resets skip knobs this VBIOS does not expose; targeted ones must not. */
	lenient = reset == CINDER_POWER_FIELD_ALL || reset == CINDER_POWER_FIELD_ALL_FAN;
	for (uint32_t bit = 1; bit <= CINDER_POWER_FIELD_FAN_CURVE; bit <<= 1) {
		if (!(reset & bit))
			continue;
		if (hw->caps_mask & field_cap(bit))
			reset_eff |= bit;
		else if (!lenient)
			return -CINDER_LX_EOPNOTSUPP;
	}
	if (set == 0 && reset_eff == 0)
		return -CINDER_LX_EOPNOTSUPP;

	*reset_eff_out = reset_eff;
	return 0;
}

/* Update the on-disk mirror for a successfully applied request. */
static void cfg_apply_request(struct cinder_power_config *cfg,
			      const struct cinder_power_set_req *req, uint32_t default_w)
{
	uint32_t set = req->set_mask;

	cfg->present_mask &= ~req->reset_mask;
	if (req->reset_mask & CINDER_POWER_FIELD_POWER_LIMIT)
		cfg->allow_over_default = false;
	if (req->reset_mask & CINDER_POWER_FIELD_FAN_CURVE)
		cfg->fan_curve_count = 0;

	/* One fan mode at a time: writing a group evicts the other two. */
	if (set & k_fan_group_curve)
		cfg->present_mask &= ~(k_fan_group_legacy | k_fan_group_auto);
	else if (set & k_fan_group_legacy)
		cfg->present_mask &= ~(k_fan_group_curve | k_fan_group_auto);
	else if (set & k_fan_group_auto)
		cfg->present_mask &= ~(k_fan_group_curve | k_fan_group_legacy);
	if (set & (k_fan_group_legacy | k_fan_group_auto))
		cfg->fan_curve_count = 0;

	if (set & CINDER_POWER_FIELD_POWER_LIMIT) {
		cfg->power_limit_w = req->power_limit_w;
		cfg->allow_over_default = req->power_limit_w > default_w;
	}
	for (size_t i = 0; i < N_SCALARS; i++)
		if (set & k_scalars[i].field)
			*cfg_value(cfg, &k_scalars[i]) = req_value(req, &k_scalars[i]);
	if (set & CINDER_POWER_FIELD_FAN_CURVE) {
		cfg->fan_curve_count = req->fan_curve_count;
		memcpy(cfg->fan_curve, req->fan_curve, sizeof(cfg->fan_curve));
	}
	cfg->present_mask |= set;
}

/* ------------------------------------------------------------------------- */
/* Public operations                                                         */
/* ------------------------------------------------------------------------- */

int32_t cinderd_power_get(struct cinderd_power *m, struct cinder_power_state_resp *out)
{
	if (!m || !out)
		return -CINDER_LX_EINVAL;
	pthread_mutex_lock(&m->lock);
	fill_state_locked(m, out, 0);
	pthread_mutex_unlock(&m->lock);
	return 0;
}

static int32_t apply_locked(struct cinderd_power *m, const struct cinder_power_set_req *req,
			    struct cinder_power_state_resp *out)
{
	struct cinder_power_state_resp hw;
	uint32_t reset_eff = 0, set = req->set_mask;
	uint32_t od_set = set & CINDER_POWER_FIELD_ALL_FAN;
	int32_t persist_err = 0;
	int32_t r;

	read_hw_state_locked(m, &hw);
	r = validate_request(req, &hw, &reset_eff);
	if (r != 0)
		return r;

	/* --- power limit --- */
	if (set & CINDER_POWER_FIELD_POWER_LIMIT) {
		r = m->ops->set_power_limit(m->hw_ctx, req->power_limit_w);
		if (r < 0)
			return hw_err(r);
	} else if (reset_eff & CINDER_POWER_FIELD_POWER_LIMIT) {
		r = m->ops->set_power_limit(m->hw_ctx, hw.power_limit_default_w);
		if (r < 0)
			return hw_err(r);
	}

	/* --- OverDrive resets: per knob, so OverDriveTable.Ppt is never touched --- */
	for (size_t i = 0; i < N_SCALARS; i++) {
		if (!(reset_eff & k_scalars[i].field))
			continue;
		r = od_restore_one(m, k_scalars[i].cmd);
		if (r < 0)
			return hw_err(r);
	}
	if (reset_eff & CINDER_POWER_FIELD_FAN_CURVE) {
		r = od_restore_one(m, CINDER_OD_CMD_FAN_CURVE);
		if (r < 0)
			return hw_err(r);
	}
	if ((req->reset_mask & CINDER_POWER_FIELD_ALL_FAN) == CINDER_POWER_FIELD_ALL_FAN && od_set == 0)
		m->od_dirty = false; /* every supported fan knob is back at its boot default */

	/* --- OverDrive sets: stage everything, commit once --- */
	if (od_set != 0) {
		uint32_t staged_mask = 0;

		for (size_t i = 0; i < N_SCALARS && r >= 0; i++) {
			if (!(od_set & k_scalars[i].field))
				continue;
			r = od_stage_scalar(m, &k_scalars[i], req_value(req, &k_scalars[i]));
			if (r >= 0)
				staged_mask |= k_scalars[i].field;
		}
		if (r >= 0 && (od_set & CINDER_POWER_FIELD_FAN_CURVE)) {
			staged_mask |= CINDER_POWER_FIELD_FAN_CURVE; /* may stage a partial curve */
			r = od_stage_curve(m, req->fan_curve, req->fan_curve_count);
		}
		if (r >= 0)
			r = od_commit(m);
		if (r < 0) {
			od_rollback_staged_if_pristine(m, staged_mask);
			return hw_err(r);
		}
	}

	/* --- bookkeeping & persistence --- */
	m->source_mask |= CINDER_POWER_SRC_LIVE_RPC;
	m->source_mask &= ~CINDER_POWER_SRC_BOOT_DEFAULT;
	if ((set | req->reset_mask) & CINDER_POWER_FIELD_POWER_LIMIT)
		m->source_mask &= ~CINDER_POWER_SRC_CLI_OVERRIDE;
	m->startup_saved_mask &= ~(set | req->reset_mask);
	if (set & k_fan_group_curve)
		m->startup_saved_mask &= ~(k_fan_group_legacy | k_fan_group_auto);
	else if (set & k_fan_group_legacy)
		m->startup_saved_mask &= ~(k_fan_group_curve | k_fan_group_auto);
	else if (set & k_fan_group_auto)
		m->startup_saved_mask &= ~(k_fan_group_curve | k_fan_group_legacy);
	if (m->startup_saved_mask == 0)
		m->source_mask &= ~CINDER_POWER_SRC_SAVED_CONFIG;

	if ((req->flags & CINDER_POWER_SET_FLAG_PERSIST) && m->config_enabled) {
		struct cinder_power_config next = m->saved_cfg;
		int sr;

		cfg_apply_request(&next, req, hw.power_limit_default_w);
		sr = cinder_power_config_save(m->config_path, &next);
		if (sr == 0) {
			m->saved_cfg = next;
		} else {
			persist_err = cinder_wire_errno((int32_t)sr, CINDER_ERRNO_HOST_TO_WIRE);
			if (persist_err >= 0)
				persist_err = -CINDER_LX_EIO;
			fprintf(stderr, "cinderd: power: failed to persist %s (%s)\n",
				m->config_path, strerror(-sr));
		}
	}

	fill_state_locked(m, out, persist_err);
	return 0;
}

int32_t cinderd_power_apply(struct cinderd_power *m, const struct cinder_power_set_req *req,
			    struct cinder_power_state_resp *out)
{
	int32_t r;

	if (!m || !req || !out)
		return -CINDER_LX_EINVAL;
	memset(out, 0, sizeof(*out));
	pthread_mutex_lock(&m->lock);
	r = apply_locked(m, req, out);
	pthread_mutex_unlock(&m->lock);
	return r;
}

/* ------------------------------------------------------------------------- */
/* Startup replay                                                            */
/* ------------------------------------------------------------------------- */

static uint32_t replay_saved_od(struct cinderd_power *m, const struct cinder_power_state_resp *hw)
{
	struct cinder_power_config *cfg = &m->saved_cfg;
	uint32_t want = cfg->present_mask & CINDER_POWER_FIELD_ALL_FAN;
	uint32_t staged_mask = 0;

	/* One fan mode only; a hand-edited file with several keeps curve > legacy > auto. */
	if ((want & k_fan_group_curve) && (want & (k_fan_group_legacy | k_fan_group_auto))) {
		fprintf(stderr, "cinderd: power: saved config mixes fan modes; keeping fan_curve only\n");
		want &= ~(k_fan_group_legacy | k_fan_group_auto);
	} else if ((want & k_fan_group_legacy) && (want & k_fan_group_auto)) {
		fprintf(stderr, "cinderd: power: saved config mixes fan modes; keeping fan_min_pwm_pct only\n");
		want &= ~k_fan_group_auto;
	}

	/* The curve goes first: a rejected mid-curve point is unwound on its own,
	 * before any other knob is staged, so the commit below never carries it. */
	if (want & CINDER_POWER_FIELD_FAN_CURVE) {
		if (!(hw->caps_mask & CINDER_POWER_CAP_FAN_CURVE)) {
			fprintf(stderr, "cinderd: power: skipping saved fan_curve: not supported by this GPU\n");
		} else if (check_fan_curve(hw, cfg->fan_curve, cfg->fan_curve_count) != 0) {
			fprintf(stderr, "cinderd: power: skipping saved fan_curve: invalid for this GPU\n");
		} else if (od_stage_curve(m, cfg->fan_curve, cfg->fan_curve_count) < 0) {
			fprintf(stderr, "cinderd: power: skipping saved fan_curve: rejected\n");
			if (od_unwind_one(m, CINDER_OD_CMD_FAN_CURVE) < 0) {
				fprintf(stderr, "cinderd: power: failed to unwind partial saved fan_curve; "
					"skipping saved OverDrive settings\n");
				return 0;
			}
		} else {
			staged_mask |= CINDER_POWER_FIELD_FAN_CURVE;
		}
	}

	for (size_t i = 0; i < N_SCALARS; i++) {
		const struct od_scalar_desc *d = &k_scalars[i];
		const struct cinder_power_range_u32 *rng;
		uint32_t v;
		int r;

		if (!(want & d->field))
			continue;
		if (!(hw->caps_mask & d->cap)) {
			fprintf(stderr, "cinderd: power: skipping saved %s: not supported by this GPU\n",
				d->name);
			continue;
		}
		rng = (const struct cinder_power_range_u32 *)((const char *)hw + d->resp_off);
		v = *cfg_value(cfg, d);
		if (v < rng->min || v > rng->max) {
			fprintf(stderr, "cinderd: power: skipping saved %s=%u: outside [%u, %u]\n",
				d->name, v, rng->min, rng->max);
			continue;
		}
		r = od_stage_scalar(m, d, v);
		if (r < 0) {
			fprintf(stderr, "cinderd: power: skipping saved OverDrive settings: %s=%u rejected (%d)\n",
				d->name, v, r);
			od_rollback_staged_if_pristine(m, staged_mask);
			return 0;
		}
		staged_mask |= d->field;
	}
	if (staged_mask == 0)
		return 0;
	if (od_commit(m) < 0) {
		fprintf(stderr, "cinderd: power: failed to commit saved OverDrive settings\n");
		od_rollback_staged_if_pristine(m, staged_mask);
		return 0;
	}
	return staged_mask;
}

void cinderd_power_apply_startup(struct cinderd_power *m, uint32_t cli_power_limit_w)
{
	struct cinder_power_state_resp hw;
	uint32_t from_saved = 0;

	if (!m)
		return;
	pthread_mutex_lock(&m->lock);
	read_hw_state_locked(m, &hw);

	if (m->saved_cfg.present_mask & CINDER_POWER_FIELD_POWER_LIMIT) {
		uint32_t w = m->saved_cfg.power_limit_w;
		bool over = w > hw.power_limit_default_w;

		if (!(hw.caps_mask & CINDER_POWER_CAP_POWER_LIMIT)) {
			fprintf(stderr, "cinderd: power: skipping saved power_limit_w: not supported by this GPU\n");
		} else if (w < hw.power_limit_min_w || w > hw.power_limit_max_w) {
			fprintf(stderr, "cinderd: power: skipping saved power_limit_w=%u: outside [%u, %u]\n",
				w, hw.power_limit_min_w, hw.power_limit_max_w);
		} else if (over && !m->saved_cfg.allow_over_default) {
			fprintf(stderr, "cinderd: power: skipping saved power_limit_w=%u: above default %u "
				"without allow_over_default\n", w, hw.power_limit_default_w);
		} else {
			int r = m->ops->set_power_limit(m->hw_ctx, w);

			if (r < 0)
				fprintf(stderr, "cinderd: power: failed to apply saved power_limit_w=%u (%d)\n",
					w, r);
			else
				from_saved |= CINDER_POWER_FIELD_POWER_LIMIT;
		}
	}
	if ((m->saved_cfg.present_mask & CINDER_POWER_FIELD_ALL_FAN) != 0) {
		if (!(hw.caps_mask & CINDER_POWER_CAP_OVERDRIVE))
			fprintf(stderr, "cinderd: power: skipping saved fan settings: OverDrive unavailable\n");
		else
			from_saved |= replay_saved_od(m, &hw);
	}
	if (from_saved) {
		m->startup_saved_mask = from_saved;
		m->source_mask |= CINDER_POWER_SRC_SAVED_CONFIG;
		m->source_mask &= ~CINDER_POWER_SRC_BOOT_DEFAULT;
	}

	if (cli_power_limit_w > 0) {
		if (!(hw.caps_mask & CINDER_POWER_CAP_POWER_LIMIT)) {
			fprintf(stderr, "cinderd: power: ignoring --power-limit: not supported by this GPU\n");
		} else if (cli_power_limit_w < hw.power_limit_min_w ||
			   cli_power_limit_w > hw.power_limit_default_w) {
			fprintf(stderr, "cinderd: power: ignoring --power-limit %u: outside [%u, %u]\n",
				cli_power_limit_w, hw.power_limit_min_w, hw.power_limit_default_w);
		} else {
			int r = m->ops->set_power_limit(m->hw_ctx, cli_power_limit_w);

			if (r < 0) {
				fprintf(stderr, "cinderd: power: failed to apply --power-limit %u (%d)\n",
					cli_power_limit_w, r);
			} else {
				m->source_mask |= CINDER_POWER_SRC_CLI_OVERRIDE;
				m->source_mask &= ~CINDER_POWER_SRC_BOOT_DEFAULT;
			}
		}
	}
	pthread_mutex_unlock(&m->lock);
}

/* ------------------------------------------------------------------------- */
/* Telemetry                                                                 */
/* ------------------------------------------------------------------------- */

static uint16_t clamp_u16(uint32_t v)
{
	return v > UINT16_MAX ? UINT16_MAX : (uint16_t)v;
}

void cinderd_power_telemetry_snapshot(struct cinderd_power *m, struct cinder_power_telemetry *out)
{
	uint32_t cur, def, rpm, pwm;
	bool rpm_ok, pwm_ok;

	if (!out)
		return;
	memset(out, 0, sizeof(*out));
	if (!m)
		return;

	pthread_mutex_lock(&m->lock);
	if (m->ops->get_power_limit(m->hw_ctx, CINDER_PWR_LIMIT_CURRENT, &cur) == 0 &&
	    m->ops->get_power_limit(m->hw_ctx, CINDER_PWR_LIMIT_DEFAULT, &def) == 0) {
		out->power_cap_valid = true;
		out->power_cap_w = clamp_u16(cur);
		out->power_cap_default_w = clamp_u16(def);
	}
	rpm_ok = m->ops->get_fan_rpm(m->hw_ctx, &rpm) == 0;
	pwm_ok = m->ops->get_fan_pwm(m->hw_ctx, &pwm) == 0;
	pthread_mutex_unlock(&m->lock);

	if (rpm_ok)
		out->fan_rpm = clamp_u16(rpm);
	if (pwm_ok)
		out->fan_pwm_pct = (uint8_t)pwm_raw_to_pct(pwm);
	out->fan_valid = rpm_ok || pwm_ok;
}
