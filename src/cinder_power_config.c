/*
 * cinder_power_config.c - atomic JSON persistence for power.json (schema v1).
 *
 * The parser is a small strict recursive-descent reader over a bounded byte
 * range; it never allocates and never reads outside json[0..len).
 */
#include "cinder_power_config.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define CONFIG_VERSION     1u
#define CONFIG_SUBDIR_FILE "/cinder/power.json"
#define CONFIG_HOME_FILE   "/.config/cinder/power.json"
#define FORMAT_BUF_BYTES   4096u

void cinder_power_config_init(struct cinder_power_config *cfg)
{
	memset(cfg, 0, sizeof(*cfg));
}

/* ------------------------------------------------------------------------- */
/* Path resolution                                                           */
/* ------------------------------------------------------------------------- */

static const char *env_nonempty(const char *name)
{
	const char *v = getenv(name);

	return (v && v[0] != '\0') ? v : NULL;
}

int cinder_power_config_default_path(char *out, size_t out_size)
{
	const char *env;
	int n;

	if (!out || out_size == 0)
		return -EINVAL;

	if ((env = env_nonempty("CINDER_POWER_CONFIG")) != NULL)
		n = snprintf(out, out_size, "%s", env);
	else if ((env = env_nonempty("XDG_CONFIG_HOME")) != NULL)
		n = snprintf(out, out_size, "%s" CONFIG_SUBDIR_FILE, env);
	else if ((env = env_nonempty("HOME")) != NULL)
		n = snprintf(out, out_size, "%s" CONFIG_HOME_FILE, env);
	else
		return -ENOENT;

	if (n < 0)
		return -EINVAL;
	if ((size_t)n >= out_size) {
		out[0] = '\0';
		return -ENOSPC;
	}
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Formatter                                                                 */
/* ------------------------------------------------------------------------- */

struct sbuf {
	char  *buf;
	size_t cap;
	size_t len;
	int    err;
};

static void sb_printf(struct sbuf *sb, const char *fmt, ...)
	__attribute__((format(printf, 2, 3)));

static void sb_printf(struct sbuf *sb, const char *fmt, ...)
{
	va_list ap;
	int n;

	if (sb->err)
		return;
	va_start(ap, fmt);
	n = vsnprintf(sb->buf + sb->len, sb->cap - sb->len, fmt, ap);
	va_end(ap);
	if (n < 0) {
		sb->err = -EINVAL;
		return;
	}
	if ((size_t)n >= sb->cap - sb->len) {
		sb->err = -ENOSPC;
		return;
	}
	sb->len += (size_t)n;
}

int cinder_power_config_format(const struct cinder_power_config *cfg,
			       char *out, size_t out_size, size_t *written_out)
{
	struct sbuf sb;
	uint32_t mask;

	if (!cfg || !out || out_size == 0)
		return -EINVAL;
	mask = cfg->present_mask;
	if (mask & ~CINDER_POWER_FIELD_ALL)
		return -EINVAL;
	if ((mask & CINDER_POWER_FIELD_FAN_CURVE) &&
	    (cfg->fan_curve_count == 0 ||
	     cfg->fan_curve_count > CINDER_POWER_MAX_FAN_CURVE_POINTS))
		return -EINVAL;

	sb.buf = out;
	sb.cap = out_size;
	sb.len = 0;
	sb.err = 0;
	out[0] = '\0';

	sb_printf(&sb, "{\n  \"version\": %u", CONFIG_VERSION);
	if (mask & CINDER_POWER_FIELD_POWER_LIMIT)
		sb_printf(&sb, ",\n  \"power_limit_w\": %u", cfg->power_limit_w);
	if (cfg->allow_over_default)
		sb_printf(&sb, ",\n  \"allow_over_default\": true");
	if (mask & CINDER_POWER_FIELD_ACOUSTIC_LIMIT)
		sb_printf(&sb, ",\n  \"acoustic_limit_rpm\": %u", cfg->acoustic_limit_rpm);
	if (mask & CINDER_POWER_FIELD_ACOUSTIC_TARGET)
		sb_printf(&sb, ",\n  \"acoustic_target_rpm\": %u", cfg->acoustic_target_rpm);
	if (mask & CINDER_POWER_FIELD_FAN_TARGET_TEMP)
		sb_printf(&sb, ",\n  \"fan_target_temp_c\": %u", cfg->fan_target_temp_c);
	if (mask & CINDER_POWER_FIELD_FAN_MIN_PWM)
		sb_printf(&sb, ",\n  \"fan_min_pwm_pct\": %u", cfg->fan_min_pwm_pct);
	if (mask & CINDER_POWER_FIELD_ZERO_RPM)
		sb_printf(&sb, ",\n  \"zero_rpm_enable\": %u", cfg->zero_rpm_enable);
	if (mask & CINDER_POWER_FIELD_FAN_CURVE) {
		sb_printf(&sb, ",\n  \"fan_curve\": [");
		for (uint32_t i = 0; i < cfg->fan_curve_count; i++)
			sb_printf(&sb, "%s[%u, %u]", i ? ", " : "",
				  (unsigned)cfg->fan_curve[i].temp_c,
				  (unsigned)cfg->fan_curve[i].pwm_pct);
		sb_printf(&sb, "]");
	}
	sb_printf(&sb, "\n}\n");

	if (sb.err) {
		out[0] = '\0';
		return sb.err;
	}
	if (written_out)
		*written_out = sb.len;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Parser                                                                    */
/* ------------------------------------------------------------------------- */

#define SEEN_VERSION (1u << 16)
#define SEEN_ALLOW   (1u << 17)
#define KEY_MAX      32u

struct cursor {
	const char *p;
	size_t      len;
	size_t      pos;
};

enum key_kind { KEY_VERSION, KEY_BOOL, KEY_U32, KEY_CURVE };

struct key_def {
	const char   *name;
	enum key_kind kind;
	uint32_t      bit; /* CINDER_POWER_FIELD_* or SEEN_* */
};

static const struct key_def key_defs[] = {
	{ "version",             KEY_VERSION, SEEN_VERSION },
	{ "power_limit_w",       KEY_U32,     CINDER_POWER_FIELD_POWER_LIMIT },
	{ "allow_over_default",  KEY_BOOL,    SEEN_ALLOW },
	{ "acoustic_limit_rpm",  KEY_U32,     CINDER_POWER_FIELD_ACOUSTIC_LIMIT },
	{ "acoustic_target_rpm", KEY_U32,     CINDER_POWER_FIELD_ACOUSTIC_TARGET },
	{ "fan_target_temp_c",   KEY_U32,     CINDER_POWER_FIELD_FAN_TARGET_TEMP },
	{ "fan_min_pwm_pct",     KEY_U32,     CINDER_POWER_FIELD_FAN_MIN_PWM },
	{ "zero_rpm_enable",     KEY_U32,     CINDER_POWER_FIELD_ZERO_RPM },
	{ "fan_curve",           KEY_CURVE,   CINDER_POWER_FIELD_FAN_CURVE },
};

static bool cur_eof(const struct cursor *c)
{
	return c->pos >= c->len;
}

static void cur_skip_ws(struct cursor *c)
{
	while (c->pos < c->len) {
		char ch = c->p[c->pos];

		if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r')
			break;
		c->pos++;
	}
}

static bool cur_accept(struct cursor *c, char want)
{
	if (c->pos < c->len && c->p[c->pos] == want) {
		c->pos++;
		return true;
	}
	return false;
}

/* Quoted key without escapes; control characters and backslashes are errors. */
static int parse_key(struct cursor *c, char *key, size_t key_size)
{
	size_t n = 0;

	if (!cur_accept(c, '"'))
		return -EINVAL;
	for (;;) {
		unsigned char ch;

		if (cur_eof(c))
			return -EINVAL;
		ch = (unsigned char)c->p[c->pos++];
		if (ch == '"')
			break;
		if (ch < 0x20 || ch == '\\' || n + 1 >= key_size)
			return -EINVAL;
		key[n++] = (char)ch;
	}
	key[n] = '\0';
	return 0;
}

/* Unsigned decimal with no sign, no leading zeros, no fraction or exponent. */
static int parse_u32(struct cursor *c, uint32_t *out)
{
	uint64_t v = 0;
	size_t digits = 0;

	while (c->pos < c->len) {
		char ch = c->p[c->pos];

		if (ch < '0' || ch > '9')
			break;
		if (digits == 1 && v == 0)
			return -EINVAL;
		v = v * 10u + (uint64_t)(ch - '0');
		if (v > UINT32_MAX)
			return -EINVAL;
		digits++;
		c->pos++;
	}
	if (digits == 0)
		return -EINVAL;
	*out = (uint32_t)v;
	return 0;
}

static int parse_u16(struct cursor *c, uint16_t *out)
{
	uint32_t v;
	int rc = parse_u32(c, &v);

	if (rc)
		return rc;
	if (v > UINT16_MAX)
		return -EINVAL;
	*out = (uint16_t)v;
	return 0;
}

static int parse_literal(struct cursor *c, const char *lit)
{
	size_t n = strlen(lit);

	if (c->len - c->pos < n || memcmp(c->p + c->pos, lit, n) != 0)
		return -EINVAL;
	c->pos += n;
	return 0;
}

static int parse_bool(struct cursor *c, bool *out)
{
	if (parse_literal(c, "true") == 0) {
		*out = true;
		return 0;
	}
	if (parse_literal(c, "false") == 0) {
		*out = false;
		return 0;
	}
	return -EINVAL;
}

/* [t, p] */
static int parse_curve_point(struct cursor *c, struct cinder_power_fan_curve_point *pt)
{
	int rc;

	if (!cur_accept(c, '['))
		return -EINVAL;
	cur_skip_ws(c);
	if ((rc = parse_u16(c, &pt->temp_c)) != 0)
		return rc;
	cur_skip_ws(c);
	if (!cur_accept(c, ','))
		return -EINVAL;
	cur_skip_ws(c);
	if ((rc = parse_u16(c, &pt->pwm_pct)) != 0)
		return rc;
	cur_skip_ws(c);
	return cur_accept(c, ']') ? 0 : -EINVAL;
}

/* [[t, p], ...] with 1..CINDER_POWER_MAX_FAN_CURVE_POINTS points */
static int parse_curve(struct cursor *c, struct cinder_power_config *cfg)
{
	uint32_t count = 0;
	int rc;

	if (!cur_accept(c, '['))
		return -EINVAL;
	cur_skip_ws(c);
	for (;;) {
		if (count == CINDER_POWER_MAX_FAN_CURVE_POINTS)
			return -EINVAL;
		if ((rc = parse_curve_point(c, &cfg->fan_curve[count])) != 0)
			return rc;
		count++;
		cur_skip_ws(c);
		if (cur_accept(c, ',')) {
			cur_skip_ws(c);
			continue;
		}
		if (cur_accept(c, ']'))
			break;
		return -EINVAL;
	}
	cfg->fan_curve_count = count;
	return 0;
}

static uint32_t *u32_slot(struct cinder_power_config *cfg, uint32_t field)
{
	switch (field) {
	case CINDER_POWER_FIELD_POWER_LIMIT:     return &cfg->power_limit_w;
	case CINDER_POWER_FIELD_ACOUSTIC_LIMIT:  return &cfg->acoustic_limit_rpm;
	case CINDER_POWER_FIELD_ACOUSTIC_TARGET: return &cfg->acoustic_target_rpm;
	case CINDER_POWER_FIELD_FAN_TARGET_TEMP: return &cfg->fan_target_temp_c;
	case CINDER_POWER_FIELD_FAN_MIN_PWM:     return &cfg->fan_min_pwm_pct;
	case CINDER_POWER_FIELD_ZERO_RPM:        return &cfg->zero_rpm_enable;
	default:                                 return NULL;
	}
}

static int parse_value(struct cursor *c, const struct key_def *def,
		       struct cinder_power_config *cfg)
{
	switch (def->kind) {
	case KEY_VERSION: {
		uint32_t v;
		int rc = parse_u32(c, &v);

		if (rc)
			return rc;
		return v == CONFIG_VERSION ? 0 : -EINVAL;
	}
	case KEY_BOOL:
		return parse_bool(c, &cfg->allow_over_default);
	case KEY_U32:
		return parse_u32(c, u32_slot(cfg, def->bit));
	case KEY_CURVE:
		return parse_curve(c, cfg);
	}
	return -EINVAL;
}

int cinder_power_config_parse(const char *json, size_t len,
			      struct cinder_power_config *out)
{
	struct cinder_power_config cfg;
	struct cursor c = { json, len, 0 };
	uint32_t seen = 0;
	int rc;

	if (!json || !out)
		return -EINVAL;
	cinder_power_config_init(&cfg);

	cur_skip_ws(&c);
	if (!cur_accept(&c, '{'))
		return -EINVAL;
	cur_skip_ws(&c);
	if (!cur_accept(&c, '}')) {
		for (;;) {
			char key[KEY_MAX];
			const struct key_def *def = NULL;

			if ((rc = parse_key(&c, key, sizeof(key))) != 0)
				return rc;
			cur_skip_ws(&c);
			if (!cur_accept(&c, ':'))
				return -EINVAL;
			cur_skip_ws(&c);

			for (size_t i = 0; i < sizeof(key_defs) / sizeof(key_defs[0]); i++) {
				if (strcmp(key, key_defs[i].name) == 0) {
					def = &key_defs[i];
					break;
				}
			}
			if (!def || (seen & def->bit))
				return -EINVAL;
			seen |= def->bit;

			if ((rc = parse_value(&c, def, &cfg)) != 0)
				return rc;

			cur_skip_ws(&c);
			if (cur_accept(&c, ',')) {
				cur_skip_ws(&c);
				continue;
			}
			if (cur_accept(&c, '}'))
				break;
			return -EINVAL;
		}
	}
	cur_skip_ws(&c);
	if (!cur_eof(&c))
		return -EINVAL;
	if (!(seen & SEEN_VERSION))
		return -EINVAL;

	cfg.present_mask = seen & CINDER_POWER_FIELD_ALL;
	*out = cfg;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Load                                                                      */
/* ------------------------------------------------------------------------- */

int cinder_power_config_load(const char *path, struct cinder_power_config *out)
{
	char buf[CINDER_POWER_CONFIG_MAX_BYTES];
	struct stat st;
	size_t total = 0;
	int fd, rc;

	if (!path || !out)
		return -EINVAL;

	/* O_NONBLOCK keeps a FIFO at path from hanging the open. */
	fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
	if (fd < 0)
		return -errno;
	if (fstat(fd, &st) != 0) {
		rc = -errno;
		close(fd);
		return rc;
	}
	if (!S_ISREG(st.st_mode)) {
		close(fd);
		return -EINVAL;
	}
	if (st.st_size < 0 || (uintmax_t)st.st_size > sizeof(buf)) {
		close(fd);
		return -EFBIG;
	}

	for (;;) {
		ssize_t n;

		if (total == sizeof(buf)) {
			/* A full buffer is only valid if the file ends here. */
			char extra;

			do {
				n = read(fd, &extra, 1);
			} while (n < 0 && errno == EINTR);
			if (n < 0) {
				rc = -errno;
				close(fd);
				return rc;
			}
			if (n > 0) {
				close(fd);
				return -EFBIG;
			}
			break;
		}
		n = read(fd, buf + total, sizeof(buf) - total);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			rc = -errno;
			close(fd);
			return rc;
		}
		if (n == 0)
			break;
		total += (size_t)n;
	}
	close(fd);

	return cinder_power_config_parse(buf, total, out);
}

/* ------------------------------------------------------------------------- */
/* Save                                                                      */
/* ------------------------------------------------------------------------- */

/* Create every directory in dir; intermediates 0755, the leaf 0700. */
static int mkdir_p(const char *dir)
{
	char tmp[PATH_MAX];
	size_t len = strlen(dir);

	if (len == 0)
		return 0;
	if (len >= sizeof(tmp))
		return -ENAMETOOLONG;
	memcpy(tmp, dir, len + 1);

	for (size_t i = 1; i < len; i++) {
		if (tmp[i] != '/')
			continue;
		tmp[i] = '\0';
		if (mkdir(tmp, 0755) != 0 && errno != EEXIST)
			return -errno;
		tmp[i] = '/';
	}
	if (mkdir(tmp, 0700) != 0 && errno != EEXIST)
		return -errno;
	return 0;
}

static int make_parent_dirs(const char *path)
{
	char dir[PATH_MAX];
	const char *slash = strrchr(path, '/');
	size_t n;

	if (!slash)
		return 0;
	n = (size_t)(slash - path);
	if (n == 0)
		return 0; /* parent is "/" */
	if (n >= sizeof(dir))
		return -ENAMETOOLONG;
	memcpy(dir, path, n);
	dir[n] = '\0';
	return mkdir_p(dir);
}

static int write_all(int fd, const char *buf, size_t len)
{
	while (len > 0) {
		ssize_t n = write(fd, buf, len);

		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -errno;
		}
		buf += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static atomic_uint tmp_counter;

int cinder_power_config_save(const char *path, const struct cinder_power_config *cfg)
{
	char json[FORMAT_BUF_BYTES];
	char tmp[PATH_MAX + 48];
	struct stat st;
	size_t json_len;
	int fd = -1, rc, tries;

	if (!path || !cfg || path[0] == '\0')
		return -EINVAL;

	if (lstat(path, &st) == 0) {
		if (S_ISLNK(st.st_mode))
			return -ELOOP;
	} else if (errno != ENOENT) {
		return -errno;
	}

	if (cfg->present_mask == 0) {
		if (unlink(path) != 0 && errno != ENOENT)
			return -errno;
		return 0;
	}

	if ((rc = cinder_power_config_format(cfg, json, sizeof(json), &json_len)) != 0)
		return rc;
	if ((rc = make_parent_dirs(path)) != 0)
		return rc;

	for (tries = 0; tries < 16; tries++) {
		int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld.%u", path, (long)getpid(),
				 atomic_fetch_add(&tmp_counter, 1u));

		if (n < 0 || (size_t)n >= sizeof(tmp))
			return -ENAMETOOLONG;
		fd = open(tmp, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
		if (fd >= 0)
			break;
		if (errno != EEXIST)
			return -errno;
	}
	if (fd < 0)
		return -EEXIST;

	if ((rc = write_all(fd, json, json_len)) != 0)
		goto fail;
	if (fsync(fd) != 0) {
		rc = -errno;
		goto fail;
	}
	if (close(fd) != 0) {
		fd = -1;
		rc = -errno;
		goto fail;
	}
	fd = -1;
	if (rename(tmp, path) != 0) {
		rc = -errno;
		goto fail;
	}
	return 0;

fail:
	if (fd >= 0)
		close(fd);
	unlink(tmp);
	return rc;
}
