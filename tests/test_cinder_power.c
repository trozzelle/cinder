/*
 * test_cinder_power.c - offline tests for the power & acoustic management
 * modules: cinder_power_config (power.json persistence), the SMU v14.0.2 OD
 * text parsers, the cinderd_power state machine over mock hardware ops, and
 * the POWER_GET / POWER_SET / TELEMETRY wire contracts over a socketpair.
 */
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cinder_power_config.h"
#include "cinder_wire.h"
#include "cinderd_power.h"

static void make_tmpdir(char *out, size_t out_size)
{
	const char *base = getenv("TMPDIR");
	int n;

	if (!base || base[0] == '\0')
		base = "/tmp";
	n = snprintf(out, out_size, "%s/cinder_power_test.XXXXXX", base);
	assert(n > 0 && (size_t)n < out_size);
	assert(mkdtemp(out) != NULL);
}

static void rm_tree(const char *dir)
{
	DIR *d = opendir(dir);
	struct dirent *e;

	if (!d)
		return;
	while ((e = readdir(d)) != NULL) {
		char p[1024];
		struct stat st;

		if (strcmp(e->d_name, ".") == 0 || strcmp(e->d_name, "..") == 0)
			continue;
		snprintf(p, sizeof(p), "%s/%s", dir, e->d_name);
		if (lstat(p, &st) != 0)
			continue;
		if (S_ISDIR(st.st_mode))
			rm_tree(p);
		else
			unlink(p);
	}
	closedir(d);
	rmdir(dir);
}

static size_t count_entries(const char *dir)
{
	DIR *d = opendir(dir);
	struct dirent *e;
	size_t n = 0;

	assert(d != NULL);
	while ((e = readdir(d)) != NULL)
		if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0)
			n++;
	closedir(d);
	return n;
}

static int parse_str(const char *s, struct cinder_power_config *out)
{
	return cinder_power_config_parse(s, strlen(s), out);
}

static void fill_all(struct cinder_power_config *cfg)
{
	static const struct cinder_power_fan_curve_point curve[5] = {
		{ 40, 20 }, { 50, 30 }, { 60, 45 }, { 70, 65 }, { 80, 100 },
	};

	cinder_power_config_init(cfg);
	cfg->present_mask = CINDER_POWER_FIELD_ALL;
	cfg->allow_over_default = true;
	cfg->power_limit_w = 230;
	cfg->acoustic_limit_rpm = 1800;
	cfg->acoustic_target_rpm = 1500;
	cfg->fan_target_temp_c = 80;
	cfg->fan_min_pwm_pct = 25;
	cfg->zero_rpm_enable = 0;
	cfg->fan_curve_count = 5;
	memcpy(cfg->fan_curve, curve, sizeof(curve));
}

static void assert_cfg_equal(const struct cinder_power_config *a,
			     const struct cinder_power_config *b)
{
	assert(a->present_mask == b->present_mask);
	assert(a->allow_over_default == b->allow_over_default);
	assert(a->power_limit_w == b->power_limit_w);
	assert(a->acoustic_limit_rpm == b->acoustic_limit_rpm);
	assert(a->acoustic_target_rpm == b->acoustic_target_rpm);
	assert(a->fan_target_temp_c == b->fan_target_temp_c);
	assert(a->fan_min_pwm_pct == b->fan_min_pwm_pct);
	assert(a->zero_rpm_enable == b->zero_rpm_enable);
	assert(a->fan_curve_count == b->fan_curve_count);
	for (uint32_t i = 0; i < a->fan_curve_count; i++) {
		assert(a->fan_curve[i].temp_c == b->fan_curve[i].temp_c);
		assert(a->fan_curve[i].pwm_pct == b->fan_curve[i].pwm_pct);
	}
}

static void test_config_default_path(void)
{
	char path[256];
	char tiny[8];

	setenv("CINDER_POWER_CONFIG", "/explicit/power.json", 1);
	setenv("XDG_CONFIG_HOME", "/xdg", 1);
	setenv("HOME", "/home/u", 1);
	assert(cinder_power_config_default_path(path, sizeof(path)) == 0);
	assert(strcmp(path, "/explicit/power.json") == 0);

	unsetenv("CINDER_POWER_CONFIG");
	assert(cinder_power_config_default_path(path, sizeof(path)) == 0);
	assert(strcmp(path, "/xdg/cinder/power.json") == 0);

	/* An empty variable counts as unset. */
	setenv("XDG_CONFIG_HOME", "", 1);
	assert(cinder_power_config_default_path(path, sizeof(path)) == 0);
	assert(strcmp(path, "/home/u/.config/cinder/power.json") == 0);

	unsetenv("XDG_CONFIG_HOME");
	assert(cinder_power_config_default_path(path, sizeof(path)) == 0);
	assert(strcmp(path, "/home/u/.config/cinder/power.json") == 0);

	assert(cinder_power_config_default_path(tiny, sizeof(tiny)) == -ENOSPC);
	setenv("CINDER_POWER_CONFIG", "/a/very/long/explicit/path/power.json", 1);
	assert(cinder_power_config_default_path(tiny, sizeof(tiny)) == -ENOSPC);
	unsetenv("CINDER_POWER_CONFIG");

	unsetenv("HOME");
	assert(cinder_power_config_default_path(path, sizeof(path)) == -ENOENT);
}

static void test_config_roundtrip_all_fields(void)
{
	struct cinder_power_config in, out;
	char buf[1024];
	size_t n = 0;

	fill_all(&in);
	assert(cinder_power_config_format(&in, buf, sizeof(buf), &n) == 0);
	assert(n == strlen(buf));
	assert(strstr(buf, "\"version\": 1") != NULL);
	assert(strstr(buf, "\"allow_over_default\": true") != NULL);
	assert(strstr(buf, "\"fan_curve\": [[40, 20], [50, 30], [60, 45], [70, 65], [80, 100]]") != NULL);

	cinder_power_config_init(&out);
	assert(cinder_power_config_parse(buf, n, &out) == 0);
	assert_cfg_equal(&in, &out);
	assert(out.power_limit_w == 230 && out.zero_rpm_enable == 0);

	/* Deterministic output. */
	{
		char buf2[1024];

		assert(cinder_power_config_format(&out, buf2, sizeof(buf2), NULL) == 0);
		assert(strcmp(buf, buf2) == 0);
	}

	/* Output buffer too small. */
	assert(cinder_power_config_format(&in, buf, n, NULL) == -ENOSPC);
	assert(cinder_power_config_format(&in, buf, n + 1, NULL) == 0);
}

static void test_config_roundtrip_partial(void)
{
	struct cinder_power_config in, out;
	char buf[512];
	size_t n = 0;

	cinder_power_config_init(&in);
	in.present_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	in.power_limit_w = 225;
	/* Values of absent fields must not leak into the output. */
	in.acoustic_limit_rpm = 1234;
	assert(cinder_power_config_format(&in, buf, sizeof(buf), &n) == 0);
	assert(strstr(buf, "acoustic") == NULL);
	assert(strstr(buf, "allow_over_default") == NULL);
	assert(strstr(buf, "fan_curve") == NULL);

	memset(&out, 0xA5, sizeof(out));
	assert(cinder_power_config_parse(buf, n, &out) == 0);
	assert(out.present_mask == CINDER_POWER_FIELD_POWER_LIMIT);
	assert(out.power_limit_w == 225);
	assert(out.allow_over_default == false);
	assert(out.acoustic_limit_rpm == 0);
	assert(out.fan_curve_count == 0);

	/* Formatter rejects invalid configs. */
	cinder_power_config_init(&in);
	in.present_mask = CINDER_POWER_FIELD_FAN_CURVE;
	in.fan_curve_count = 0;
	assert(cinder_power_config_format(&in, buf, sizeof(buf), NULL) == -EINVAL);
	in.fan_curve_count = 6;
	assert(cinder_power_config_format(&in, buf, sizeof(buf), NULL) == -EINVAL);
	cinder_power_config_init(&in);
	in.present_mask = 1u << 20;
	assert(cinder_power_config_format(&in, buf, sizeof(buf), NULL) == -EINVAL);
}

static void test_config_parse_errors(void)
{
	struct cinder_power_config out;
	struct cinder_power_config ok;

	/* Valid baselines, including whitespace variety and zero values. */
	assert(parse_str("{\"version\":1}", &ok) == 0 && ok.present_mask == 0);
	assert(parse_str(" \n{ \"version\" : 1 , \"zero_rpm_enable\" : 0 }\r\n", &ok) == 0);
	assert(ok.present_mask == CINDER_POWER_FIELD_ZERO_RPM);
	assert(parse_str("{\"version\":1,\"allow_over_default\":false}", &ok) == 0);
	assert(ok.allow_over_default == false && ok.present_mask == 0);
	assert(parse_str("{\"version\":1,\"power_limit_w\":4294967295}", &ok) == 0);
	assert(ok.power_limit_w == UINT32_MAX);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[65535,65535]]}", &ok) == 0);
	assert(ok.fan_curve_count == 1 && ok.fan_curve[0].temp_c == 65535);

	/* On failure the output is left untouched. */
	memset(&out, 0x5A, sizeof(out));
	assert(parse_str("", &out) == -EINVAL);
	{
		struct cinder_power_config ref;

		memset(&ref, 0x5A, sizeof(ref));
		assert(memcmp(&ref, &out, sizeof(ref)) == 0);
	}

	assert(parse_str("   ", &out) == -EINVAL);
	assert(cinder_power_config_parse(NULL, 0, &out) == -EINVAL);
	assert(parse_str("{}", &out) == -EINVAL);                         /* no version */
	assert(parse_str("{\"version\":0}", &out) == -EINVAL);
	assert(parse_str("{\"version\":2}", &out) == -EINVAL);
	assert(parse_str("{\"version\":\"1\"}", &out) == -EINVAL);
	assert(parse_str("{\"power_limit_w\":230}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"version\":1}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit_w\":1,\"power_limit_w\":2}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"allow_over_default\":true,\"allow_over_default\":true}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"bogus\":1}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit\":1}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1}x", &out) == -EINVAL);
	assert(parse_str("{\"version\":1}{}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1 \"power_limit_w\":1}", &out) == -EINVAL);
	assert(parse_str("[1]", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit_w\":-5}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit_w\":4294967296}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit_w\":99999999999999999999}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit_w\":007}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit_w\":1.5}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"power_limit_w\":}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"allow_over_default\":1}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"allow_over_default\":tru}", &out) == -EINVAL);
	assert(parse_str("{\"vers\\u0069on\":1}", &out) == -EINVAL);

	/* fan_curve shapes */
	assert(parse_str("{\"version\":1,\"fan_curve\":[]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[1,2],[3,4],[5,6],[7,8],[9,10],[11,12]]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[1,2],[3,4],[5,6],[7,8],[9,10]]}", &out) == 0);
	assert(parse_str("{\"version\":1,\"fan_curve\":[1,2]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[1]]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[1,2,3]]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[1,2],]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[65536,1]]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[1,65536]]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":[[-1,5]]}", &out) == -EINVAL);
	assert(parse_str("{\"version\":1,\"fan_curve\":{}}", &out) == -EINVAL);

	/* The parser honours len rather than NUL termination. */
	{
		const char *s = "{\"version\":1}garbage";

		assert(cinder_power_config_parse(s, 13, &out) == 0);
		assert(cinder_power_config_parse(s, 12, &out) == -EINVAL);
	}
}

static void test_config_save_load_and_unlink(void)
{
	char dir[256], path[512];
	struct cinder_power_config in, out, empty;
	struct stat st;

	make_tmpdir(dir, sizeof(dir));
	snprintf(path, sizeof(path), "%s/nested/cinder/power.json", dir);

	assert(cinder_power_config_load(path, &out) == -ENOENT);

	fill_all(&in);
	assert(cinder_power_config_save(path, &in) == 0);
	assert(stat(path, &st) == 0);
	assert(S_ISREG(st.st_mode));
	assert((st.st_mode & 07777) == 0600);

	/* The leaf directory is private and no temp files are left behind. */
	{
		char leaf[512];

		snprintf(leaf, sizeof(leaf), "%s/nested/cinder", dir);
		assert(stat(leaf, &st) == 0);
		assert((st.st_mode & 07777) == 0700);
		assert(count_entries(leaf) == 1);
	}

	cinder_power_config_init(&out);
	assert(cinder_power_config_load(path, &out) == 0);
	assert_cfg_equal(&in, &out);

	/* Overwrite with a smaller config: replaced atomically in place. */
	cinder_power_config_init(&in);
	in.present_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	in.power_limit_w = 225;
	assert(cinder_power_config_save(path, &in) == 0);
	assert(cinder_power_config_load(path, &out) == 0);
	assert_cfg_equal(&in, &out);

	/* Invalid config is rejected and the existing file survives. */
	in.present_mask = CINDER_POWER_FIELD_FAN_CURVE;
	in.fan_curve_count = 0;
	assert(cinder_power_config_save(path, &in) == -EINVAL);
	assert(cinder_power_config_load(path, &out) == 0);
	assert(out.power_limit_w == 225);

	/* Corrupt file on disk reports -EINVAL. */
	{
		int fd = open(path, O_WRONLY | O_TRUNC);

		assert(fd >= 0);
		assert(write(fd, "{nope", 5) == 5);
		close(fd);
		assert(cinder_power_config_load(path, &out) == -EINVAL);
	}

	/* Oversized file is refused. */
	{
		int fd = open(path, O_WRONLY | O_TRUNC);
		static char big[CINDER_POWER_CONFIG_MAX_BYTES + 1];

		assert(fd >= 0);
		memset(big, ' ', sizeof(big));
		assert(write(fd, big, sizeof(big)) == (ssize_t)sizeof(big));
		close(fd);
		assert(cinder_power_config_load(path, &out) == -EFBIG);
	}

	/* A directory is not a config file. */
	{
		char sub[512];

		snprintf(sub, sizeof(sub), "%s/nested", dir);
		assert(cinder_power_config_load(sub, &out) == -EINVAL);
	}

	/* Empty save removes the file; repeating it is fine. */
	cinder_power_config_init(&empty);
	assert(cinder_power_config_save(path, &empty) == 0);
	assert(stat(path, &st) != 0 && errno == ENOENT);
	assert(cinder_power_config_load(path, &out) == -ENOENT);
	assert(cinder_power_config_save(path, &empty) == 0);

	rm_tree(dir);
}

static void test_config_symlink_refused(void)
{
	char dir[256], target[512], link[512], buf[64];
	struct cinder_power_config cfg, out;
	struct stat st;
	const char keep[] = "KEEP";
	int fd;
	ssize_t n;

	make_tmpdir(dir, sizeof(dir));
	snprintf(target, sizeof(target), "%s/target", dir);
	snprintf(link, sizeof(link), "%s/power.json", dir);

	fd = open(target, O_WRONLY | O_CREAT | O_TRUNC, 0600);
	assert(fd >= 0);
	assert(write(fd, keep, sizeof(keep) - 1) == (ssize_t)(sizeof(keep) - 1));
	close(fd);
	assert(symlink(target, link) == 0);

	assert(cinder_power_config_load(link, &out) == -ELOOP);

	fill_all(&cfg);
	assert(cinder_power_config_save(link, &cfg) == -ELOOP);
	/* Even an empty save must not follow or remove the symlink. */
	cinder_power_config_init(&cfg);
	assert(cinder_power_config_save(link, &cfg) == -ELOOP);

	assert(lstat(link, &st) == 0 && S_ISLNK(st.st_mode));
	fd = open(target, O_RDONLY);
	assert(fd >= 0);
	n = read(fd, buf, sizeof(buf));
	close(fd);
	assert(n == (ssize_t)(sizeof(keep) - 1) && memcmp(buf, keep, (size_t)n) == 0);
	assert(count_entries(dir) == 2); /* target + link, no temp files */

	rm_tree(dir);
}

/* ------------------------------------------------------------------------- */
/* OD text parsers                                                           */
/* ------------------------------------------------------------------------- */

static void test_parse_od_texts(void)
{
	struct cinder_power_range_u32 r;
	struct cinder_power_fan_curve_point pts[CINDER_POWER_MAX_FAN_CURVE_POINTS];
	uint32_t count, tmin, tmax, pmin, pmax;

	/* Verbatim smu_v14_0_2_emit_clk_levels output shapes. */
	memset(&r, 0xA5, sizeof(r));
	assert(cinder_power_parse_od_scalar("OD_ACOUSTIC_LIMIT:\n2100\nOD_RANGE:\nACOUSTIC_LIMIT: 500 3500\n",
					    "OD_ACOUSTIC_LIMIT:", "ACOUSTIC_LIMIT", &r));
	assert(r.current == 2100 && r.min == 500 && r.max == 3500);

	assert(cinder_power_parse_od_scalar("OD_ACOUSTIC_TARGET:\n1500\nOD_RANGE:\nACOUSTIC_TARGET: 500 3500\n",
					    "OD_ACOUSTIC_TARGET:", "ACOUSTIC_TARGET", &r));
	assert(r.current == 1500 && r.min == 500 && r.max == 3500);

	assert(cinder_power_parse_od_scalar("FAN_TARGET_TEMPERATURE:\n83\nOD_RANGE:\nTARGET_TEMPERATURE: 25 100\n",
					    "FAN_TARGET_TEMPERATURE:", "TARGET_TEMPERATURE", &r));
	assert(r.current == 83 && r.min == 25 && r.max == 100);

	assert(cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n20\nOD_RANGE:\nMINIMUM_PWM: 10 100\n",
					    "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(r.current == 20 && r.min == 10 && r.max == 100);

	/* 0..1 is a valid on/off range, not "unsupported". */
	assert(cinder_power_parse_od_scalar("FAN_ZERO_RPM_ENABLE:\n1\nOD_RANGE:\nZERO_RPM_ENABLE: 0 1\n",
					    "FAN_ZERO_RPM_ENABLE:", "ZERO_RPM_ENABLE", &r));
	assert(r.current == 1 && r.min == 0 && r.max == 1);

	/* CRLF and a missing trailing newline still parse. */
	assert(cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\r\n20\r\nOD_RANGE:\r\nMINIMUM_PWM: 10 100",
					    "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(r.current == 20 && r.max == 100);

	/* Unsupported / malformed: false and *out untouched. */
	memset(&r, 0x5A, sizeof(r));
	assert(!cinder_power_parse_od_scalar("", "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n0\nOD_RANGE:\nMINIMUM_PWM: 0 0\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n20\nOD_RANGE:\nMINIMUM_PWM: 100 10\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n20\n", "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\nabc\nOD_RANGE:\nMINIMUM_PWM: 10 100\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n-5\nOD_RANGE:\nMINIMUM_PWM: 10 100\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n20\nOD_RANGE:\nMINIMUM_PWM: 10\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n20\nOD_RANGE:\nMINIMUM_PWM: -1 100\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n20\nOD_RANGE:\nMINIMUM_PWM: 10 100x\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	assert(!cinder_power_parse_od_scalar("FAN_MINIMUM_PWM:\n20\nOD_RANGE:\nMINIMUM_PWM: 10 99999999999\n",
					     "FAN_MINIMUM_PWM:", "MINIMUM_PWM", &r));
	/* Header of a different table must not satisfy this one, nor may a
	 * "FAN_"-prefixed line satisfy the unprefixed range key. */
	assert(!cinder_power_parse_od_scalar("OD_ACOUSTIC_TARGET:\n1500\nOD_RANGE:\nACOUSTIC_TARGET: 500 3500\n",
					     "OD_ACOUSTIC_LIMIT:", "ACOUSTIC_LIMIT", &r));
	assert(!cinder_power_parse_od_scalar("FAN_TARGET_TEMPERATURE:\n83\nOD_RANGE:\nFAN_TARGET_TEMPERATURE: 25 100\n",
					     "FAN_TARGET_TEMPERATURE:", "TARGET_TEMPERATURE", &r));
	assert(!cinder_power_parse_od_scalar(NULL, "x:", "x", &r));
	assert(r.current == 0x5A5A5A5Au && r.min == 0x5A5A5A5Au && r.max == 0x5A5A5A5Au);

	/* Fan curve: five points plus both ranges. */
	{
		static const char curve_txt[] =
			"OD_FAN_CURVE:\n"
			"0: 25C 0%\n1: 40C 15%\n2: 55C 35%\n3: 70C 60%\n4: 85C 100%\n"
			"OD_RANGE:\n"
			"FAN_CURVE(hotspot temp): 25C 100C\n"
			"FAN_CURVE(fan speed): 0% 100%\n";

		assert(cinder_power_parse_od_fan_curve(curve_txt, pts, &count, &tmin, &tmax, &pmin, &pmax));
		assert(count == 5);
		assert(pts[0].temp_c == 25 && pts[0].pwm_pct == 0);
		assert(pts[3].temp_c == 70 && pts[3].pwm_pct == 60);
		assert(pts[4].temp_c == 85 && pts[4].pwm_pct == 100);
		assert(tmin == 25 && tmax == 100 && pmin == 0 && pmax == 100);
	}

	/* Fewer points are fine. */
	assert(cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\n0: 30C 10%\n1: 60C 50%\nOD_RANGE:\n"
		"FAN_CURVE(hotspot temp): 25C 100C\nFAN_CURVE(fan speed): 0% 100%\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(count == 2 && pts[1].temp_c == 60);

	/* Unsupported / malformed fan curve outputs leave outputs untouched. */
	count = 77;
	assert(!cinder_power_parse_od_fan_curve("", pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(!cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\nOD_RANGE:\nFAN_CURVE(hotspot temp): 25C 100C\nFAN_CURVE(fan speed): 0% 100%\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(!cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\n0: 30C 10%\nOD_RANGE:\nFAN_CURVE(hotspot temp): 0C 0C\nFAN_CURVE(fan speed): 0% 100%\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(!cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\n0: 30C 10%\nOD_RANGE:\nFAN_CURVE(hotspot temp): 25C 100C\nFAN_CURVE(fan speed): 0% 0%\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(!cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\n0: 30C 10%\nOD_RANGE:\nFAN_CURVE(hotspot temp): 25C 100C\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(!cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\n0: 30C ten%\nOD_RANGE:\nFAN_CURVE(hotspot temp): 25C 100C\nFAN_CURVE(fan speed): 0% 100%\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(!cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\n1: 30C 10%\nOD_RANGE:\nFAN_CURVE(hotspot temp): 25C 100C\nFAN_CURVE(fan speed): 0% 100%\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(!cinder_power_parse_od_fan_curve(
		"OD_FAN_CURVE:\n0: 1C 1%\n1: 2C 2%\n2: 3C 3%\n3: 4C 4%\n4: 5C 5%\n5: 6C 6%\nOD_RANGE:\n"
		"FAN_CURVE(hotspot temp): 0C 100C\nFAN_CURVE(fan speed): 0% 100%\n",
		pts, &count, &tmin, &tmax, &pmin, &pmax));
	assert(count == 77);
}

/* ------------------------------------------------------------------------- */
/* Mock hardware emulating a 300 W R9700 (SMU v14.0.2 OverDrive)             */
/* ------------------------------------------------------------------------- */

struct od_vals {
	uint32_t al, at, ftt, mpwm, zr;
	struct cinder_power_fan_curve_point curve[CINDER_POWER_MAX_FAN_CURVE_POINTS];
};

struct mock_hw {
	bool     od_on;
	uint32_t cur, def, min, max_od, max_plain;
	uint32_t fan_rpm, fan_pwm_raw, power_now;
	bool     sup_al, sup_at, sup_ftt, sup_mpwm, sup_zr, sup_curve;
	struct od_vals live, stage, boot;
	int      fail_stage;       /* negated errno to return from stage calls */
	uint32_t fail_after;       /* stage calls allowed to succeed before fail_stage */
	uint32_t commits, restore_all, restore_one, stage_calls;
	uint32_t set_power_calls, od_emit_calls;
	long     last_restore_one;
	uint32_t reject_curve_pt;  /* 1-based fan-curve point index to reject (0 = none) */
};

static const struct cinder_power_range_u32 k_rng_al   = { 0, 500, 3500 };
static const struct cinder_power_range_u32 k_rng_at   = { 0, 500, 3500 };
static const struct cinder_power_range_u32 k_rng_ftt  = { 0, 25, 100 };
static const struct cinder_power_range_u32 k_rng_mpwm = { 0, 10, 100 };
#define MOCK_CURVE_TMIN 25u
#define MOCK_CURVE_TMAX 100u
#define MOCK_CURVE_PMIN 0u
#define MOCK_CURVE_PMAX 100u

static void mock_init(struct mock_hw *h)
{
	static const struct cinder_power_fan_curve_point curve[5] = {
		{ 25, 0 }, { 40, 15 }, { 55, 35 }, { 70, 60 }, { 85, 100 },
	};

	memset(h, 0, sizeof(*h));
	h->od_on = true;
	h->cur = h->def = 300;
	h->min = 210;
	h->max_od = 330;
	h->max_plain = 300;
	h->fan_rpm = 1234;
	h->fan_pwm_raw = 128;
	h->power_now = 187;
	h->sup_al = h->sup_at = h->sup_ftt = h->sup_mpwm = h->sup_zr = h->sup_curve = true;
	h->boot.al = 2100;
	h->boot.at = 1500;
	h->boot.ftt = 83;
	h->boot.mpwm = 20;
	h->boot.zr = 1;
	memcpy(h->boot.curve, curve, sizeof(curve));
	h->live = h->stage = h->boot;
}

static int m_get_power_limit(void *ctx, int level, uint32_t *w)
{
	struct mock_hw *h = ctx;

	switch (level) {
	case CINDER_PWR_LIMIT_MIN: *w = h->min; return 0;
	case CINDER_PWR_LIMIT_CURRENT: *w = h->cur; return 0;
	case CINDER_PWR_LIMIT_DEFAULT: *w = h->def; return 0;
	case CINDER_PWR_LIMIT_MAX: *w = h->od_on ? h->max_od : h->max_plain; return 0;
	default: return -CINDER_LX_EINVAL;
	}
}

static int m_set_power_limit(void *ctx, uint32_t w)
{
	struct mock_hw *h = ctx;

	h->set_power_calls++;
	if (w < h->min || w > (h->od_on ? h->max_od : h->max_plain))
		return -CINDER_LX_EINVAL;
	h->cur = w;
	return 0;
}

static int m_get_power_now(void *ctx, uint32_t *w) { *w = ((struct mock_hw *)ctx)->power_now; return 0; }
static int m_get_fan_rpm(void *ctx, uint32_t *v) { *v = ((struct mock_hw *)ctx)->fan_rpm; return 0; }
static int m_get_fan_pwm(void *ctx, uint32_t *v) { *v = ((struct mock_hw *)ctx)->fan_pwm_raw; return 0; }
static bool m_is_od(void *ctx) { return ((struct mock_hw *)ctx)->od_on; }

static int m_emit_od_text(void *ctx, int clk, char *buf, size_t sz)
{
	struct mock_hw *h = ctx;
	const struct od_vals *v = &h->live;
	int n = 0;

	h->od_emit_calls++;
	buf[0] = '\0';
	if (!h->od_on)
		return 0;
	switch (clk) {
	case CINDER_OD_FAN_CURVE:
		if (!h->sup_curve)
			return 0;
		n = snprintf(buf, sz, "OD_FAN_CURVE:\n");
		for (int i = 0; i < 5; i++)
			n += snprintf(buf + n, sz - (size_t)n, "%d: %dC %d%%\n", i,
				      (int)v->curve[i].temp_c, (int)v->curve[i].pwm_pct);
		n += snprintf(buf + n, sz - (size_t)n, "OD_RANGE:\nFAN_CURVE(hotspot temp): %uC %uC\n"
			      "FAN_CURVE(fan speed): %u%% %u%%\n",
			      MOCK_CURVE_TMIN, MOCK_CURVE_TMAX, MOCK_CURVE_PMIN, MOCK_CURVE_PMAX);
		return n;
	case CINDER_OD_ACOUSTIC_LIMIT:
		if (!h->sup_al)
			return 0;
		return snprintf(buf, sz, "OD_ACOUSTIC_LIMIT:\n%d\nOD_RANGE:\nACOUSTIC_LIMIT: %u %u\n",
				(int)v->al, k_rng_al.min, k_rng_al.max);
	case CINDER_OD_ACOUSTIC_TARGET:
		if (!h->sup_at)
			return 0;
		return snprintf(buf, sz, "OD_ACOUSTIC_TARGET:\n%d\nOD_RANGE:\nACOUSTIC_TARGET: %u %u\n",
				(int)v->at, k_rng_at.min, k_rng_at.max);
	case CINDER_OD_FAN_TARGET_TEMPERATURE:
		if (!h->sup_ftt)
			return 0;
		return snprintf(buf, sz, "FAN_TARGET_TEMPERATURE:\n%d\nOD_RANGE:\nTARGET_TEMPERATURE: %u %u\n",
				(int)v->ftt, k_rng_ftt.min, k_rng_ftt.max);
	case CINDER_OD_FAN_MINIMUM_PWM:
		if (!h->sup_mpwm)
			return 0;
		return snprintf(buf, sz, "FAN_MINIMUM_PWM:\n%d\nOD_RANGE:\nMINIMUM_PWM: %u %u\n",
				(int)v->mpwm, k_rng_mpwm.min, k_rng_mpwm.max);
	case CINDER_OD_FAN_ZERO_RPM_ENABLE:
		if (!h->sup_zr)
			return 0;
		return snprintf(buf, sz, "FAN_ZERO_RPM_ENABLE:\n%d\nOD_RANGE:\nZERO_RPM_ENABLE: 0 1\n", (int)v->zr);
	default:
		return -CINDER_LX_EINVAL;
	}
}

static bool in_range(long v, uint32_t lo, uint32_t hi) { return v >= (long)lo && v <= (long)hi; }

static int m_od_edit(void *ctx, uint32_t cmd, long *in, uint32_t count)
{
	struct mock_hw *h = ctx;
	struct od_vals *s = &h->stage;

	if (!h->od_on)
		return -CINDER_LX_EOPNOTSUPP;

	switch (cmd) {
	case CINDER_OD_CMD_COMMIT:
		h->commits++;
		h->live = h->stage;
		return 0;
	case CINDER_OD_CMD_RESTORE_DEFAULT:
		if (count == 0) {
			/* Whole-table restore: the SMU clears FeatureCtrlMask after every commit,
			 * so the reset is ignored, and the upload clobbers OverDriveTable.Ppt. */
			h->restore_all++;
			h->stage = h->boot;
			if (h->cur > h->def)
				h->cur = h->def;
		} else {
			assert(count == 1 && in != NULL);
			h->restore_one++;
			h->last_restore_one = in[0];
			switch (in[0]) {
			case CINDER_OD_CMD_FAN_CURVE: memcpy(s->curve, h->boot.curve, sizeof(s->curve)); break;
			case CINDER_OD_CMD_ACOUSTIC_LIMIT: s->al = h->boot.al; break;
			case CINDER_OD_CMD_ACOUSTIC_TARGET: s->at = h->boot.at; break;
			case CINDER_OD_CMD_FAN_TARGET_TEMP: s->ftt = h->boot.ftt; break;
			case CINDER_OD_CMD_FAN_MINIMUM_PWM: s->mpwm = h->boot.mpwm; break;
			case CINDER_OD_CMD_FAN_ZERO_RPM_ENABLE: s->zr = h->boot.zr; break;
			default: return -CINDER_LX_EINVAL;
			}
		}
		h->live = h->stage; /* restore commits implicitly (smu_v14_0_2_ppt.c fallthrough) */
		return 0;
	default:
		break;
	}

	h->stage_calls++;
	if (h->fail_stage && h->stage_calls > h->fail_after)
		return h->fail_stage;
	switch (cmd) {
	case CINDER_OD_CMD_FAN_CURVE:
		if (!h->sup_curve)
			return -CINDER_LX_EOPNOTSUPP;
		if (count != 3 || in[0] < 0 || in[0] >= 5 ||
		    !in_range(in[1], MOCK_CURVE_TMIN, MOCK_CURVE_TMAX) ||
		    !in_range(in[2], MOCK_CURVE_PMIN, MOCK_CURVE_PMAX))
			return -CINDER_LX_EINVAL;
		if (h->reject_curve_pt && in[0] == (long)h->reject_curve_pt - 1)
			return -CINDER_LX_EINVAL;
		s->curve[in[0]].temp_c = (uint16_t)in[1];
		s->curve[in[0]].pwm_pct = (uint16_t)in[2];
		return 0;
	case CINDER_OD_CMD_ACOUSTIC_LIMIT:
		if (!h->sup_al) return -CINDER_LX_EOPNOTSUPP;
		if (count != 1 || !in_range(in[0], k_rng_al.min, k_rng_al.max)) return -CINDER_LX_EINVAL;
		s->al = (uint32_t)in[0];
		return 0;
	case CINDER_OD_CMD_ACOUSTIC_TARGET:
		if (!h->sup_at) return -CINDER_LX_EOPNOTSUPP;
		if (count != 1 || !in_range(in[0], k_rng_at.min, k_rng_at.max)) return -CINDER_LX_EINVAL;
		s->at = (uint32_t)in[0];
		return 0;
	case CINDER_OD_CMD_FAN_TARGET_TEMP:
		if (!h->sup_ftt) return -CINDER_LX_EOPNOTSUPP;
		if (count != 1 || !in_range(in[0], k_rng_ftt.min, k_rng_ftt.max)) return -CINDER_LX_EINVAL;
		s->ftt = (uint32_t)in[0];
		return 0;
	case CINDER_OD_CMD_FAN_MINIMUM_PWM:
		if (!h->sup_mpwm) return -CINDER_LX_EOPNOTSUPP;
		if (count != 1 || !in_range(in[0], k_rng_mpwm.min, k_rng_mpwm.max)) return -CINDER_LX_EINVAL;
		s->mpwm = (uint32_t)in[0];
		return 0;
	case CINDER_OD_CMD_FAN_ZERO_RPM_ENABLE:
		if (!h->sup_zr) return -CINDER_LX_EOPNOTSUPP;
		if (count != 1 || !in_range(in[0], 0, 1)) return -CINDER_LX_EINVAL;
		s->zr = (uint32_t)in[0];
		return 0;
	default:
		return -CINDER_LX_ENOSYS;
	}
}

static const struct cinder_power_hw_ops k_mock_ops = {
	.get_power_limit        = m_get_power_limit,
	.set_power_limit        = m_set_power_limit,
	.get_power_now          = m_get_power_now,
	.get_fan_rpm            = m_get_fan_rpm,
	.get_fan_pwm            = m_get_fan_pwm,
	.is_overdrive_supported = m_is_od,
	.emit_od_text           = m_emit_od_text,
	.od_edit                = m_od_edit,
};

static void req_init(struct cinder_power_set_req *r, uint32_t flags)
{
	memset(r, 0, sizeof(*r));
	r->flags = flags;
}

static bool file_contains(const char *path, const char *needle)
{
	char buf[4096];
	int fd = open(path, O_RDONLY);
	ssize_t n;

	if (fd < 0)
		return false;
	n = read(fd, buf, sizeof(buf) - 1);
	close(fd);
	if (n < 0)
		return false;
	buf[n] = '\0';
	return strstr(buf, needle) != NULL;
}

static bool file_exists(const char *path)
{
	struct stat st;

	return lstat(path, &st) == 0;
}

#define PERSIST CINDER_POWER_SET_FLAG_PERSIST
#define ALLOW_OD CINDER_POWER_SET_FLAG_ALLOW_OVER_DEFAULT

static void test_power_get_reports_hw(void)
{
	struct mock_hw hw;
	struct cinderd_power *m;
	struct cinder_power_state_resp st;
	const uint32_t all_caps = CINDER_POWER_CAP_POWER_LIMIT | CINDER_POWER_CAP_POWER_NOW |
		CINDER_POWER_CAP_FAN_RPM | CINDER_POWER_CAP_FAN_PWM | CINDER_POWER_CAP_OVERDRIVE |
		CINDER_POWER_CAP_ACOUSTIC_LIMIT | CINDER_POWER_CAP_ACOUSTIC_TARGET |
		CINDER_POWER_CAP_FAN_TARGET_TEMP | CINDER_POWER_CAP_FAN_MIN_PWM |
		CINDER_POWER_CAP_ZERO_RPM | CINDER_POWER_CAP_FAN_CURVE;

	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, "/nonexistent-dir/power.json", true);
	assert(m != NULL);
	assert(cinderd_power_get(m, &st) == 0);
	assert(st.caps_mask == all_caps);
	assert(st.source_mask == CINDER_POWER_SRC_BOOT_DEFAULT);
	assert(st.persisted_mask == 0 && st.persist_err == 0);
	assert(strcmp(st.config_path, "/nonexistent-dir/power.json") == 0);
	assert(st.power_now_w == 187);
	assert(st.power_limit_current_w == 300 && st.power_limit_default_w == 300);
	assert(st.power_limit_min_w == 210 && st.power_limit_max_w == 330);
	assert(st.fan_rpm == 1234 && st.fan_pwm_raw == 128 && st.fan_pwm_pct == 50);
	assert(st.acoustic_limit_rpm.current == 2100 && st.acoustic_limit_rpm.min == 500 &&
	       st.acoustic_limit_rpm.max == 3500);
	assert(st.acoustic_target_rpm.current == 1500);
	assert(st.fan_target_temp_c.current == 83 && st.fan_target_temp_c.max == 100);
	assert(st.fan_min_pwm_pct.current == 20 && st.fan_min_pwm_pct.min == 10);
	assert(st.zero_rpm_enable.current == 1 && st.zero_rpm_enable.min == 0 && st.zero_rpm_enable.max == 1);
	assert(st.fan_curve_count == 5 && st.fan_curve[4].temp_c == 85 && st.fan_curve[4].pwm_pct == 100);
	assert(st.fan_curve_temp_min == 25 && st.fan_curve_temp_max == 100);
	assert(st.fan_curve_pwm_min == 0 && st.fan_curve_pwm_max == 100);

	/* PWM percent rounds to nearest and clamps at 100. */
	hw.fan_pwm_raw = 255;
	assert(cinderd_power_get(m, &st) == 0 && st.fan_pwm_pct == 100);
	hw.fan_pwm_raw = 1;
	assert(cinderd_power_get(m, &st) == 0 && st.fan_pwm_pct == 0);
	hw.fan_pwm_raw = 3;
	assert(cinderd_power_get(m, &st) == 0 && st.fan_pwm_pct == 1);
	hw.fan_pwm_raw = 100000;
	assert(cinderd_power_get(m, &st) == 0 && st.fan_pwm_pct == 100);
	cinderd_power_destroy(m);

	/* Persistence disabled => empty config_path. */
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, true);
	assert(m != NULL);
	assert(cinderd_power_get(m, &st) == 0 && st.config_path[0] == '\0');
	cinderd_power_destroy(m);

	/* Missing ops members are refused. */
	{
		struct cinder_power_hw_ops bad = k_mock_ops;

		bad.od_edit = NULL;
		assert(cinderd_power_create(&bad, &hw, NULL, false) == NULL);
		assert(cinderd_power_create(NULL, &hw, NULL, false) == NULL);
	}
}

static void test_power_state_machine_mock(void)
{
	char dir[256], path[512], link[512];
	struct mock_hw hw;
	struct cinderd_power *m;
	struct cinder_power_state_resp st;
	struct cinder_power_set_req rq;
	struct cinder_power_config cfg;
	struct cinder_power_config empty;
	uint32_t base_calls, base_commits, base_stage;

	make_tmpdir(dir, sizeof(dir));
	snprintf(path, sizeof(path), "%s/power.json", dir);
	snprintf(link, sizeof(link), "%s/link.json", dir);

	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	assert(m != NULL);

	/* --- power limit set + persist --- */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 230;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 230 && st.power_limit_current_w == 230);
	assert(st.source_mask & CINDER_POWER_SRC_LIVE_RPC);
	assert(!(st.source_mask & CINDER_POWER_SRC_BOOT_DEFAULT));
	assert(st.persisted_mask == CINDER_POWER_FIELD_POWER_LIMIT && st.persist_err == 0);
	assert(strcmp(st.config_path, path) == 0);
	assert(cinder_power_config_load(path, &cfg) == 0);
	assert(cfg.present_mask == CINDER_POWER_FIELD_POWER_LIMIT && cfg.power_limit_w == 230);
	assert(!cfg.allow_over_default);

	/* --- range / over-default guard --- */
	base_calls = hw.set_power_calls;
	rq.power_limit_w = 200;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_ERANGE);
	rq.power_limit_w = 331;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_ERANGE);
	rq.power_limit_w = 315;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EPERM);
	assert(hw.cur == 230 && hw.set_power_calls == base_calls);
	rq.flags = PERSIST | ALLOW_OD;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 315 && st.power_limit_current_w == 315);
	assert(file_contains(path, "\"allow_over_default\": true"));
	assert(file_contains(path, "\"power_limit_w\": 315"));
	/* Dropping back to <= default clears the guard flag on disk. */
	req_init(&rq, PERSIST | ALLOW_OD);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 230;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(!file_contains(path, "allow_over_default"));

	/* --- malformed masks / flags: nothing touches hardware --- */
	base_calls = hw.set_power_calls;
	base_commits = hw.commits;
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.reset_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 240;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.reset_mask = 0;
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT | (1u << 20);
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.set_mask = 0;
	rq.reset_mask = 1u << 9;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.reset_mask = 0;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL); /* empty request */
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.flags = PERSIST | (1u << 9);
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	/* Mixed good + bad: the valid power-limit write must not happen either. */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_ACOUSTIC_LIMIT;
	rq.power_limit_w = 240;
	rq.acoustic_limit_rpm = 99999;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_ERANGE);
	assert(hw.cur == 230 && hw.set_power_calls == base_calls && hw.commits == base_commits);

	/* --- mutually exclusive fan modes --- */
	req_init(&rq, PERSIST);
	rq.acoustic_limit_rpm = 1800;
	rq.fan_min_pwm_pct = 30;
	rq.fan_target_temp_c = 80;
	rq.fan_curve_count = 1;
	rq.fan_curve[0].temp_c = 50;
	rq.fan_curve[0].pwm_pct = 40;
	rq.set_mask = CINDER_POWER_FIELD_FAN_CURVE | CINDER_POWER_FIELD_ACOUSTIC_LIMIT;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.set_mask = CINDER_POWER_FIELD_FAN_CURVE | CINDER_POWER_FIELD_FAN_MIN_PWM;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.set_mask = CINDER_POWER_FIELD_FAN_MIN_PWM | CINDER_POWER_FIELD_FAN_TARGET_TEMP;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	assert(hw.commits == base_commits && hw.stage_calls == 0);

	/* --- multi-field auto fan update: one commit --- */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_FAN_TARGET_TEMP |
		      CINDER_POWER_FIELD_ZERO_RPM;
	rq.acoustic_limit_rpm = 1800;
	rq.fan_target_temp_c = 75;
	rq.zero_rpm_enable = 0;
	base_commits = hw.commits;
	base_stage = hw.stage_calls;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.commits == base_commits + 1);
	assert(hw.stage_calls == base_stage + 3);
	assert(hw.live.al == 1800 && hw.live.ftt == 75 && hw.live.zr == 0);
	assert(st.acoustic_limit_rpm.current == 1800 && st.fan_target_temp_c.current == 75 &&
	       st.zero_rpm_enable.current == 0);
	assert(st.persisted_mask == (CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_ACOUSTIC_LIMIT |
				     CINDER_POWER_FIELD_FAN_TARGET_TEMP | CINDER_POWER_FIELD_ZERO_RPM));
	assert(file_contains(path, "\"zero_rpm_enable\": 0"));

	/* --- fan curve validation: nothing staged on rejection --- */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_FAN_CURVE;
	base_commits = hw.commits;
	base_stage = hw.stage_calls;
	rq.fan_curve_count = 0;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.fan_curve_count = 6;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.fan_curve_count = 3;
	rq.fan_curve[0] = (struct cinder_power_fan_curve_point){ 50, 30 };
	rq.fan_curve[1] = (struct cinder_power_fan_curve_point){ 40, 50 }; /* temp decreases */
	rq.fan_curve[2] = (struct cinder_power_fan_curve_point){ 80, 90 };
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	rq.fan_curve[1] = (struct cinder_power_fan_curve_point){ 50, 50 }; /* equal temp is allowed */
	rq.fan_curve[2].temp_c = 101;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_ERANGE);
	rq.fan_curve[2].temp_c = 80;
	rq.fan_curve[2].pwm_pct = 101;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_ERANGE);
	rq.fan_curve[0].temp_c = 10;
	rq.fan_curve[2].pwm_pct = 90;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_ERANGE);
	assert(hw.commits == base_commits && hw.stage_calls == base_stage);

	/* --- mode switch: auto -> curve evicts auto keys from power.json --- */
	rq.fan_curve[0].temp_c = 50;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.commits == base_commits + 1 && hw.stage_calls == base_stage + 3);
	assert(hw.live.curve[0].temp_c == 50 && hw.live.curve[1].pwm_pct == 50 &&
	       hw.live.curve[2].temp_c == 80 && hw.live.curve[3].temp_c == 70);
	assert(st.fan_curve_count == 5 && st.fan_curve[2].pwm_pct == 90);
	assert(st.persisted_mask == (CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_ZERO_RPM |
				     CINDER_POWER_FIELD_FAN_CURVE));
	assert(cinder_power_config_load(path, &cfg) == 0);
	assert(cfg.fan_curve_count == 3 && cfg.fan_curve[2].temp_c == 80 && cfg.power_limit_w == 230);
	assert(!file_contains(path, "acoustic_limit_rpm") && !file_contains(path, "fan_target_temp_c"));

	/* curve -> legacy min PWM evicts the curve */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_FAN_MIN_PWM;
	rq.fan_min_pwm_pct = 35;
	assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.live.mpwm == 35);
	assert(!file_contains(path, "fan_curve") && file_contains(path, "\"fan_min_pwm_pct\": 35"));

	/* legacy -> auto evicts min PWM */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_TARGET;
	rq.acoustic_target_rpm = 1400;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(!file_contains(path, "fan_min_pwm_pct") && file_contains(path, "\"acoustic_target_rpm\": 1400"));

	/* --- partial reset: one knob restored, power limit preserved --- */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT;
	rq.acoustic_limit_rpm = 1700;
	assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.live.al == 1700);
	req_init(&rq, PERSIST);
	rq.reset_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.restore_one == 1 && hw.restore_all == 0);
	assert(hw.last_restore_one == CINDER_OD_CMD_ACOUSTIC_LIMIT);
	assert(hw.live.al == 2100 && st.acoustic_limit_rpm.current == 2100);
	assert(hw.live.at == 1400); /* untouched knob keeps its value */
	assert(!(st.persisted_mask & CINDER_POWER_FIELD_ACOUSTIC_LIMIT));
	assert(st.persisted_mask & CINDER_POWER_FIELD_POWER_LIMIT);
	assert(cinder_power_config_load(path, &cfg) == 0 && cfg.power_limit_w == 230);
	assert(hw.cur == 230);

	/* --- a non-persisted change leaves power.json and its mirror alone --- */
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 250;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 250 && st.power_limit_current_w == 250);
	assert(cinder_power_config_load(path, &cfg) == 0 && cfg.power_limit_w == 230);
	assert(st.persisted_mask & CINDER_POWER_FIELD_POWER_LIMIT);

	/* --- full reset: defaults restored, power.json removed --- */
	req_init(&rq, PERSIST);
	rq.reset_mask = CINDER_POWER_FIELD_ALL;
	base_stage = hw.restore_one;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 300 && st.power_limit_current_w == 300);
	assert(hw.restore_all == 0 && hw.restore_one == base_stage + 6); /* 5 scalars + curve */
	assert(memcmp(&hw.live, &hw.boot, sizeof(hw.live)) == 0);
	assert(st.persisted_mask == 0 && st.persist_err == 0);
	assert(!file_exists(path));

	/* --- reset fan while setting the power limit in one request --- */
	req_init(&rq, PERSIST);
	rq.reset_mask = CINDER_POWER_FIELD_ALL_FAN;
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 270;
	base_stage = hw.restore_one;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 270 && hw.restore_all == 0 && hw.restore_one == base_stage + 6);
	assert(cinder_power_config_load(path, &cfg) == 0 && cfg.power_limit_w == 270);

	/* --- persist failure: hardware change stands, error reported --- */
	cinder_power_config_init(&empty);
	assert(cinder_power_config_save(path, &empty) == 0);
	cinderd_power_destroy(m);
	assert(symlink("target-does-not-matter", link) == 0);
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, link, false);
	assert(m != NULL);
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 240;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 240 && st.power_limit_current_w == 240);
	assert(st.persist_err < 0);
	assert(st.persist_err == cinder_wire_errno(-ELOOP, CINDER_ERRNO_HOST_TO_WIRE));
	assert(st.persisted_mask == 0);
	/* Without the PERSIST flag there is nothing to fail. */
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 250;
	assert(cinderd_power_apply(m, &rq, &st) == 0 && st.persist_err == 0 && hw.cur == 250);
	cinderd_power_destroy(m);

	/* --- persistence disabled: PERSIST applies live, reports nothing persisted --- */
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, true);
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 240;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 240 && st.persist_err == 0 && st.persisted_mask == 0 && st.config_path[0] == '\0');
	cinderd_power_destroy(m);

	rm_tree(dir);
}

static void test_power_unsupported_and_failures(void)
{
	struct mock_hw hw;
	struct cinderd_power *m;
	struct cinder_power_state_resp st;
	struct cinder_power_set_req rq;
	uint32_t base_all;

	/* VBIOS exposes everything except zero RPM. */
	mock_init(&hw);
	hw.sup_zr = false;
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, false);
	assert(cinderd_power_get(m, &st) == 0);
	assert(!(st.caps_mask & CINDER_POWER_CAP_ZERO_RPM) && (st.caps_mask & CINDER_POWER_CAP_ACOUSTIC_LIMIT));
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_ZERO_RPM;
	rq.zero_rpm_enable = 1;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EOPNOTSUPP);
	req_init(&rq, 0);
	rq.reset_mask = CINDER_POWER_FIELD_ZERO_RPM;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EOPNOTSUPP);
	rq.reset_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_ZERO_RPM;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EOPNOTSUPP);
	assert(hw.restore_one == 0 && hw.restore_all == 0);
	/* Bulk resets still work. */
	rq.reset_mask = CINDER_POWER_FIELD_ALL;
	assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.restore_all == 0 && hw.restore_one == 5);
	rq.reset_mask = CINDER_POWER_FIELD_ALL_FAN;
	assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.restore_all == 0 && hw.restore_one == 10);
	cinderd_power_destroy(m);

	/* OverDrive disabled entirely. */
	mock_init(&hw);
	hw.od_on = false;
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, false);
	assert(cinderd_power_get(m, &st) == 0);
	assert(st.caps_mask == (CINDER_POWER_CAP_POWER_LIMIT | CINDER_POWER_CAP_POWER_NOW |
				CINDER_POWER_CAP_FAN_RPM | CINDER_POWER_CAP_FAN_PWM));
	assert(st.power_limit_max_w == 300 && st.fan_curve_count == 0);
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT;
	rq.acoustic_limit_rpm = 1800;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EOPNOTSUPP);
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 315;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_ERANGE); /* max == default without OD */
	rq.power_limit_w = 220;
	assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.cur == 220);
	req_init(&rq, 0);
	rq.reset_mask = CINDER_POWER_FIELD_ALL_FAN;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EOPNOTSUPP); /* nothing to reset */
	rq.reset_mask = CINDER_POWER_FIELD_ALL;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.cur == 300 && hw.restore_all == 0 && hw.restore_one == 0);
	cinderd_power_destroy(m);

	/* A rejected stage reports the hardware errno and unwinds uncommitted edits. */
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, false);
	hw.fail_stage = -CINDER_LX_EIO;
	hw.fail_after = 1; /* first knob stages, second fails */
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_ZERO_RPM;
	rq.acoustic_limit_rpm = 1800;
	rq.zero_rpm_enable = 0;
	base_all = hw.restore_one;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EIO);
	assert(hw.commits == 0 && hw.restore_all == 0 && hw.restore_one == base_all + 1);
	assert(hw.last_restore_one == CINDER_OD_CMD_ACOUSTIC_LIMIT);
	assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0);
	assert(memcmp(&hw.live, &hw.boot, sizeof(hw.live)) == 0);
	hw.fail_stage = 0;
	/* After a successful customization the unwind must not wipe it. */
	assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.live.al == 1800);
	hw.fail_stage = -CINDER_LX_EIO;
	hw.fail_after = hw.stage_calls + 1;
	rq.acoustic_limit_rpm = 1900;
	base_all = hw.restore_one;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EIO);
	assert(hw.restore_one == base_all && hw.restore_all == 0 && hw.live.al == 1800);
	cinderd_power_destroy(m);

	/* A persisted power limit is not an OD customization: a mid-stage failure
	 * must still unwind the staged OD edits and leave the cap alone. */
	{
		char dir[256], path[512];
		struct cinder_power_config back;

		make_tmpdir(dir, sizeof(dir));
		snprintf(path, sizeof(path), "%s/power.json", dir);
		mock_init(&hw);
		m = cinderd_power_create(&k_mock_ops, &hw, path, false);
		req_init(&rq, PERSIST);
		rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
		rq.power_limit_w = 230;
		assert(cinderd_power_apply(m, &rq, &st) == 0 && st.persisted_mask == CINDER_POWER_FIELD_POWER_LIMIT);

		hw.fail_stage = -CINDER_LX_EIO;
		hw.fail_after = 1; /* first knob stages, second fails */
		req_init(&rq, PERSIST);
		rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_ZERO_RPM;
		rq.acoustic_limit_rpm = 1800;
		rq.zero_rpm_enable = 0;
		base_all = hw.restore_one;
		assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EIO);
		assert(hw.stage_calls == 2);
		assert(hw.restore_all == 0 && hw.restore_one == base_all + 1 && hw.commits == 0);
		assert(hw.last_restore_one == CINDER_OD_CMD_ACOUSTIC_LIMIT);
		assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0); /* staged 1800 did not leak */
		assert(hw.cur == 230);
		assert(cinder_power_config_load(path, &back) == 0 &&
		       back.present_mask == CINDER_POWER_FIELD_POWER_LIMIT);
		cinderd_power_destroy(m);
		rm_tree(dir);
	}
}

/* Per-knob OD restores: whole-table (size == 0) resets must never be issued. */
static void test_power_od_per_knob_restores(void)
{
	static const uint32_t caps_w[2] = { 230, 315 };
	char dir[256], path[512];
	struct mock_hw hw;
	struct cinderd_power *m;
	struct cinder_power_state_resp st;
	struct cinder_power_set_req rq;
	struct cinder_power_config cfg;
	uint32_t base;

	make_tmpdir(dir, sizeof(dir));
	snprintf(path, sizeof(path), "%s/power.json", dir);

	/* (a) Over-default cap + fan settings, then reset all fan knobs: the cap survives. */
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, false);
	req_init(&rq, PERSIST | ALLOW_OD);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	rq.power_limit_w = 315;
	assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.cur == 315);
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_FAN_TARGET_TEMP |
		      CINDER_POWER_FIELD_ZERO_RPM;
	rq.acoustic_limit_rpm = 1800;
	rq.fan_target_temp_c = 75;
	rq.zero_rpm_enable = 0;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.live.al == 1800 && hw.live.ftt == 75 && hw.live.zr == 0);

	req_init(&rq, PERSIST);
	rq.reset_mask = CINDER_POWER_FIELD_ALL_FAN;
	base = hw.restore_one;
	assert(cinderd_power_apply(m, &rq, &st) == 0);
	assert(hw.restore_all == 0 && hw.restore_one == base + 6);
	assert(memcmp(&hw.live, &hw.boot, sizeof(hw.live)) == 0);
	assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0);
	assert(hw.cur == 315 && st.power_limit_current_w == 315);
	assert(st.persisted_mask == CINDER_POWER_FIELD_POWER_LIMIT);
	assert(cinder_power_config_load(path, &cfg) == 0 && cfg.power_limit_w == 315 &&
	       cfg.allow_over_default);
	/* All fan knobs are back at defaults, so the OD table is pristine again:
	 * a failed 2-knob stage unwinds its staged knob per knob. */
	hw.fail_stage = -CINDER_LX_EIO;
	hw.fail_after = hw.stage_calls + 1;
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_ZERO_RPM;
	rq.acoustic_limit_rpm = 1700;
	rq.zero_rpm_enable = 0;
	base = hw.restore_one;
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EIO);
	assert(hw.restore_all == 0 && hw.restore_one == base + 1);
	assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0);
	assert(hw.cur == 315);
	cinderd_power_destroy(m);

	/* (b) Pristine rollback after a persisted cap, with and without over-default. */
	for (size_t c = 0; c < 2; c++) {
		mock_init(&hw);
		m = cinderd_power_create(&k_mock_ops, &hw, path, false);
		req_init(&rq, PERSIST | ALLOW_OD);
		rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
		rq.power_limit_w = caps_w[c];
		assert(cinderd_power_apply(m, &rq, &st) == 0 && hw.cur == caps_w[c]);

		hw.fail_stage = -CINDER_LX_EIO;
		hw.fail_after = 1;
		req_init(&rq, PERSIST);
		rq.set_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_ZERO_RPM;
		rq.acoustic_limit_rpm = 1800;
		rq.zero_rpm_enable = 0;
		assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EIO);
		assert(hw.restore_all == 0 && hw.restore_one == 1 && hw.commits == 0);
		assert(hw.last_restore_one == CINDER_OD_CMD_ACOUSTIC_LIMIT);
		assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0);
		assert(memcmp(&hw.live, &hw.boot, sizeof(hw.live)) == 0);
		assert(hw.cur == caps_w[c]);
		cinderd_power_destroy(m);
	}

	/* A fan curve rejected mid-way through a live request unwinds the partial points. */
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, false);
	hw.reject_curve_pt = 2;
	req_init(&rq, 0);
	rq.set_mask = CINDER_POWER_FIELD_FAN_CURVE;
	rq.fan_curve_count = 3;
	rq.fan_curve[0] = (struct cinder_power_fan_curve_point){ 40, 20 };
	rq.fan_curve[1] = (struct cinder_power_fan_curve_point){ 55, 40 };
	rq.fan_curve[2] = (struct cinder_power_fan_curve_point){ 70, 80 };
	assert(cinderd_power_apply(m, &rq, &st) == -CINDER_LX_EINVAL);
	assert(hw.restore_all == 0 && hw.restore_one == 1 && hw.commits == 0);
	assert(hw.last_restore_one == CINDER_OD_CMD_FAN_CURVE);
	assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0);
	cinderd_power_destroy(m);

	rm_tree(dir);
}

static void test_power_startup_replay(void)
{
	char dir[256], path[512];
	struct mock_hw hw;
	struct cinderd_power *m;
	struct cinder_power_state_resp st;
	struct cinder_power_config cfg, back;

	make_tmpdir(dir, sizeof(dir));
	snprintf(path, sizeof(path), "%s/power.json", dir);

	/* Saved: valid power limit, unsupported zero RPM, out-of-range acoustic limit. */
	cinder_power_config_init(&cfg);
	cfg.present_mask = CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_ZERO_RPM |
			   CINDER_POWER_FIELD_ACOUSTIC_LIMIT;
	cfg.power_limit_w = 230;
	cfg.zero_rpm_enable = 1;
	cfg.acoustic_limit_rpm = 99999;
	assert(cinder_power_config_save(path, &cfg) == 0);

	mock_init(&hw);
	hw.sup_zr = false;
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	assert(m != NULL);
	cinderd_power_apply_startup(m, 0);
	assert(hw.cur == 230);
	assert(hw.commits == 0 && hw.stage_calls == 0); /* nothing valid to stage => no commit */
	assert(cinderd_power_get(m, &st) == 0);
	assert(st.source_mask & CINDER_POWER_SRC_SAVED_CONFIG);
	assert(!(st.source_mask & CINDER_POWER_SRC_CLI_OVERRIDE));
	assert(st.persisted_mask == cfg.present_mask); /* file is untouched by replay */
	/* A live reset of everything supersedes the replayed saved config. */
	{
		struct cinder_power_set_req rq;

		req_init(&rq, 0);
		rq.reset_mask = CINDER_POWER_FIELD_ALL;
		assert(cinderd_power_apply(m, &rq, &st) == 0);
		assert(!(st.source_mask & CINDER_POWER_SRC_SAVED_CONFIG));
	}
	cinderd_power_destroy(m);

	/* CLI override wins over the saved cap without rewriting power.json. */
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 240);
	assert(hw.cur == 240);
	assert(cinderd_power_get(m, &st) == 0);
	assert(st.source_mask & CINDER_POWER_SRC_CLI_OVERRIDE);
	assert(st.source_mask & CINDER_POWER_SRC_SAVED_CONFIG);
	assert(cinder_power_config_load(path, &back) == 0);
	assert(back.power_limit_w == 230 && back.present_mask == cfg.present_mask);
	/* An explicit live power-limit change supersedes the CLI override marker. */
	{
		struct cinder_power_set_req rq;

		req_init(&rq, 0);
		rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT;
		rq.power_limit_w = 250;
		assert(cinderd_power_apply(m, &rq, &st) == 0);
		assert(!(st.source_mask & CINDER_POWER_SRC_CLI_OVERRIDE));
	}
	cinderd_power_destroy(m);

	/* Out-of-range / over-default CLI values are ignored. */
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, false);
	cinderd_power_apply_startup(m, 400);
	assert(hw.cur == 300 && hw.set_power_calls == 0);
	cinderd_power_apply_startup(m, 100);
	assert(hw.cur == 300 && hw.set_power_calls == 0);
	cinderd_power_destroy(m);

	/* Valid OD knobs replay with a single commit; stale ones are skipped. */
	cinder_power_config_init(&cfg);
	cfg.present_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_FAN_TARGET_TEMP |
			   CINDER_POWER_FIELD_ACOUSTIC_TARGET | CINDER_POWER_FIELD_ZERO_RPM;
	cfg.acoustic_limit_rpm = 1800;
	cfg.fan_target_temp_c = 70;
	cfg.acoustic_target_rpm = 100; /* below min 500 => skipped */
	cfg.zero_rpm_enable = 0;
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 0);
	assert(hw.commits == 1 && hw.stage_calls == 3);
	assert(hw.live.al == 1800 && hw.live.ftt == 70 && hw.live.zr == 0 && hw.live.at == 1500);
	assert(hw.cur == 300);
	cinderd_power_destroy(m);

	/* A saved fan curve replays; a stale curve (temp out of range) is skipped. */
	cinder_power_config_init(&cfg);
	cfg.present_mask = CINDER_POWER_FIELD_FAN_CURVE;
	cfg.fan_curve_count = 2;
	cfg.fan_curve[0] = (struct cinder_power_fan_curve_point){ 40, 20 };
	cfg.fan_curve[1] = (struct cinder_power_fan_curve_point){ 70, 80 };
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 0);
	assert(hw.commits == 1 && hw.live.curve[1].pwm_pct == 80 && hw.live.curve[2].temp_c == 55);
	cinderd_power_destroy(m);
	cfg.fan_curve[1].temp_c = 500;
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 0);
	assert(hw.commits == 0 && hw.stage_calls == 0);
	cinderd_power_destroy(m);

	/* Over-default saved cap needs allow_over_default. */
	cinder_power_config_init(&cfg);
	cfg.present_mask = CINDER_POWER_FIELD_POWER_LIMIT;
	cfg.power_limit_w = 315;
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 0);
	assert(hw.cur == 300);
	cinderd_power_destroy(m);
	cfg.allow_over_default = true;
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 0);
	assert(hw.cur == 315);
	cinderd_power_destroy(m);

	/* Corrupt power.json is ignored; the daemon boots with defaults. */
	{
		int fd = open(path, O_WRONLY | O_TRUNC);

		assert(fd >= 0 && write(fd, "{nope", 5) == 5);
		close(fd);
	}
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	assert(m != NULL);
	cinderd_power_apply_startup(m, 0);
	assert(hw.cur == 300 && hw.set_power_calls == 0);
	assert(cinderd_power_get(m, &st) == 0 && st.persisted_mask == 0);
	cinderd_power_destroy(m);

	rm_tree(dir);
}

static void test_power_telemetry_snapshot(void)
{
	struct mock_hw hw;
	struct cinderd_power *m;
	struct cinder_power_telemetry t;
	uint32_t emits;

	mock_init(&hw);
	hw.cur = 230;
	m = cinderd_power_create(&k_mock_ops, &hw, NULL, false);
	emits = hw.od_emit_calls;
	memset(&t, 0xFF, sizeof(t));
	cinderd_power_telemetry_snapshot(m, &t);
	assert(t.power_cap_valid && t.power_cap_w == 230 && t.power_cap_default_w == 300);
	assert(t.fan_valid && t.fan_rpm == 1234 && t.fan_pwm_pct == 50);
	assert(hw.od_emit_calls == emits); /* no OD text work on the telemetry path */
	hw.fan_rpm = 100000;
	cinderd_power_telemetry_snapshot(m, &t);
	assert(t.fan_rpm == 65535);
	cinderd_power_destroy(m);
}

/* ------------------------------------------------------------------------- */
/* POWER_GET / POWER_SET / TELEMETRY over a live Cinder Wire socketpair      */
/* ------------------------------------------------------------------------- */

static void power_srv_on_request(struct cinder_peer *peer, const struct cinder_msg_hdr *hdr,
				 const uint8_t *payload, void *user)
{
	struct cinderd_power *m = user;
	struct cinder_power_state_resp st;
	int32_t r;

	switch (hdr->op) {
	case CINDER_OP_POWER_GET:
		r = cinderd_power_get(m, &st);
		if (r != 0)
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		else
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &st, sizeof(st));
		return;
	case CINDER_OP_POWER_SET: {
		struct cinder_power_set_req rq;

		if (hdr->payload_len != sizeof(rq)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		memcpy(&rq, payload, sizeof(rq));
		r = cinderd_power_apply(m, &rq, &st);
		if (r != 0)
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		else
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &st, sizeof(st));
		return;
	}
	case CINDER_OP_TELEMETRY: {
		struct cinder_telemetry_resp t;
		struct cinder_power_telemetry pt;

		memset(&t, 0, sizeof(t));
		cinderd_power_telemetry_snapshot(m, &pt);
		if (pt.power_cap_valid) {
			t.power_cap_w = pt.power_cap_w;
			t.power_cap_default_w = pt.power_cap_default_w;
			t.sensor_valid_mask |= CINDER_SENSOR_POWER_CAP_VALID;
		}
		if (pt.fan_valid) {
			t.fan_rpm = pt.fan_rpm;
			t.fan_pwm_pct = pt.fan_pwm_pct;
			t.sensor_valid_mask |= CINDER_SENSOR_FAN_VALID;
		}
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &t, sizeof(t));
		return;
	}
	default:
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOTTY, NULL, 0);
		return;
	}
}

struct power_srv {
	int                   fd;
	struct cinderd_power *mgr;
};

static void *power_srv_thread(void *arg)
{
	struct power_srv *s = arg;
	static const struct cinder_peer_callbacks cb = { .on_request = power_srv_on_request };

	(void)cinder_peer_serve(s->fd, NULL, &cb, s->mgr);
	return NULL;
}

static void test_power_wire_rpc_socketpair(void)
{
	char dir[256], path[512];
	struct mock_hw hw;
	struct cinderd_power *m;
	struct power_srv srv;
	pthread_t th;
	int sv[2];
	struct cinder_client *cli = NULL;
	struct cinder_client_opts opts;
	struct cinder_power_state_resp st;
	struct cinder_power_set_req rq;
	struct cinder_telemetry_resp tel;

	make_tmpdir(dir, sizeof(dir));
	snprintf(path, sizeof(path), "%s/power.json", dir);
	mock_init(&hw);
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	assert(m != NULL);

	assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
	srv.fd = sv[0];
	srv.mgr = m;
	assert(pthread_create(&th, NULL, power_srv_thread, &srv) == 0);

	memset(&opts, 0, sizeof(opts));
	opts.adopted_fd = sv[1];
	opts.flags = CINDER_CLIENT_ADOPT_FD;
	assert(cinder_client_open(&opts, &cli) == 0 && cli != NULL);

	/* POWER_GET */
	memset(&st, 0, sizeof(st));
	assert(cinder_client_call(cli, CINDER_OP_POWER_GET, NULL, 0, &st, sizeof(st)) == 0);
	assert(st.power_limit_current_w == 300 && st.power_limit_min_w == 210 && st.power_limit_max_w == 330);
	assert(st.fan_rpm == 1234 && st.fan_pwm_pct == 50);
	assert(strcmp(st.config_path, path) == 0);

	/* POWER_SET (applied + persisted) */
	req_init(&rq, PERSIST);
	rq.set_mask = CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_FAN_TARGET_TEMP;
	rq.power_limit_w = 230;
	rq.fan_target_temp_c = 80;
	memset(&st, 0, sizeof(st));
	assert(cinder_client_call(cli, CINDER_OP_POWER_SET, &rq, sizeof(rq), &st, sizeof(st)) == 0);
	assert(st.power_limit_current_w == 230 && st.fan_target_temp_c.current == 80);
	assert(st.persisted_mask == (CINDER_POWER_FIELD_POWER_LIMIT | CINDER_POWER_FIELD_FAN_TARGET_TEMP));
	assert(st.source_mask & CINDER_POWER_SRC_LIVE_RPC);
	assert(hw.cur == 230 && hw.live.ftt == 80);

	/* Daemon-side rejections surface as negative wire errnos; the GPU is untouched. */
	rq.power_limit_w = 200;
	assert(cinder_client_call(cli, CINDER_OP_POWER_SET, &rq, sizeof(rq), &st, sizeof(st)) == -CINDER_LX_ERANGE);
	rq.power_limit_w = 315;
	assert(cinder_client_call(cli, CINDER_OP_POWER_SET, &rq, sizeof(rq), &st, sizeof(st)) == -CINDER_LX_EPERM);
	assert(cinder_client_call(cli, CINDER_OP_POWER_SET, &rq, sizeof(rq) - 4, &st, sizeof(st)) == -CINDER_LX_EINVAL);
	assert(hw.cur == 230);

	/* TELEMETRY: new power/fan fields ride in the repurposed reserved tail. */
	memset(&tel, 0xEE, sizeof(tel));
	assert(cinder_client_call(cli, CINDER_OP_TELEMETRY, NULL, 0, &tel, sizeof(tel)) == 0);
	assert(sizeof(tel) == 376);
	assert((tel.sensor_valid_mask & (CINDER_SENSOR_POWER_CAP_VALID | CINDER_SENSOR_FAN_VALID)) ==
	       (CINDER_SENSOR_POWER_CAP_VALID | CINDER_SENSOR_FAN_VALID));
	assert(tel.power_cap_w == 230 && tel.power_cap_default_w == 300);
	assert(tel.fan_rpm == 1234 && tel.fan_pwm_pct == 50);
	assert(tel.reserved_tail_pad == 0);
	for (int i = 0; i < 3; i++)
		assert(tel.reserved_tail[i] == 0);

	cinder_client_close(cli);
	assert(pthread_join(th, NULL) == 0);
	cinderd_power_destroy(m);
	rm_tree(dir);
}

/* Startup replay must never commit or leave staged a partially staged fan curve. */
static void test_power_startup_od_unwind(void)
{
	char dir[256], path[512];
	struct mock_hw hw;
	struct cinderd_power *m;
	struct cinder_power_state_resp st;
	struct cinder_power_config cfg;

	make_tmpdir(dir, sizeof(dir));
	snprintf(path, sizeof(path), "%s/power.json", dir);

	/* (c) fan_curve + zero_rpm_enable; point 2 of the curve is rejected. */
	cinder_power_config_init(&cfg);
	cfg.present_mask = CINDER_POWER_FIELD_FAN_CURVE | CINDER_POWER_FIELD_ZERO_RPM;
	cfg.fan_curve_count = 3;
	cfg.fan_curve[0] = (struct cinder_power_fan_curve_point){ 40, 20 };
	cfg.fan_curve[1] = (struct cinder_power_fan_curve_point){ 55, 40 };
	cfg.fan_curve[2] = (struct cinder_power_fan_curve_point){ 70, 80 };
	cfg.zero_rpm_enable = 0;
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	hw.reject_curve_pt = 3;
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	assert(m != NULL);
	cinderd_power_apply_startup(m, 0);
	assert(hw.restore_all == 0 && hw.restore_one == 1);
	assert(hw.last_restore_one == CINDER_OD_CMD_FAN_CURVE);
	assert(hw.commits == 1 && hw.live.zr == 0);
	assert(memcmp(hw.live.curve, hw.boot.curve, sizeof(hw.live.curve)) == 0);
	assert(memcmp(hw.stage.curve, hw.boot.curve, sizeof(hw.stage.curve)) == 0);
	assert(cinderd_power_get(m, &st) == 0);
	assert(st.source_mask & CINDER_POWER_SRC_SAVED_CONFIG);
	assert(st.persisted_mask == cfg.present_mask); /* file untouched */
	cinderd_power_destroy(m);

	/* (d) fan_curve is the only saved fan knob: nothing is committed or left staged. */
	cfg.present_mask = CINDER_POWER_FIELD_FAN_CURVE;
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	hw.reject_curve_pt = 2;
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 0);
	assert(hw.restore_all == 0 && hw.restore_one == 1 && hw.commits == 0);
	assert(hw.last_restore_one == CINDER_OD_CMD_FAN_CURVE);
	assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0);
	assert(memcmp(&hw.live, &hw.boot, sizeof(hw.live)) == 0);
	assert(cinderd_power_get(m, &st) == 0);
	assert(!(st.source_mask & CINDER_POWER_SRC_SAVED_CONFIG));
	cinderd_power_destroy(m);

	/* A scalar rejected mid-replay unwinds the knobs staged before it. */
	cinder_power_config_init(&cfg);
	cfg.present_mask = CINDER_POWER_FIELD_ACOUSTIC_LIMIT | CINDER_POWER_FIELD_FAN_TARGET_TEMP;
	cfg.acoustic_limit_rpm = 1800;
	cfg.fan_target_temp_c = 70;
	assert(cinder_power_config_save(path, &cfg) == 0);
	mock_init(&hw);
	hw.fail_stage = -CINDER_LX_EIO;
	hw.fail_after = 1;
	m = cinderd_power_create(&k_mock_ops, &hw, path, true);
	cinderd_power_apply_startup(m, 0);
	assert(hw.restore_all == 0 && hw.restore_one == 1 && hw.commits == 0);
	assert(hw.last_restore_one == CINDER_OD_CMD_ACOUSTIC_LIMIT);
	assert(memcmp(&hw.stage, &hw.boot, sizeof(hw.stage)) == 0);
	cinderd_power_destroy(m);

	rm_tree(dir);
}

int main(void)
{
	test_config_default_path();
	test_config_roundtrip_all_fields();
	test_config_roundtrip_partial();
	test_config_parse_errors();
	test_config_save_load_and_unlink();
	test_config_symlink_refused();
	test_parse_od_texts();
	test_power_get_reports_hw();
	test_power_state_machine_mock();
	test_power_unsupported_and_failures();
	test_power_od_per_knob_restores();
	test_power_startup_replay();
	test_power_startup_od_unwind();
	test_power_telemetry_snapshot();
	test_power_wire_rpc_socketpair();
	printf("test_cinder_power: all tests passed\n");
	return 0;
}
