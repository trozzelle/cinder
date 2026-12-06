/*
 * test_cinder_power.c - offline tests for the power & acoustic management
 * modules. Currently covers cinder_power_config (power.json persistence).
 */
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "cinder_power_config.h"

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

int main(void)
{
	test_config_default_path();
	test_config_roundtrip_all_fields();
	test_config_roundtrip_partial();
	test_config_parse_errors();
	test_config_save_load_and_unlink();
	test_config_symlink_refused();
	printf("test_cinder_power: all tests passed\n");
	return 0;
}
