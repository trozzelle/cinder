/*
 * Offline unit tests for external AMD firmware resolution and loading
 * (src/cinder_firmware.{h,c}).
 */
#include "cinder_firmware.h"

#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

struct adopted_item {
	char    name[256];
	uint8_t *blob;
	size_t  size;
};

static struct adopted_item g_items[64];
static size_t              g_item_count = 0;
static bool                g_fail_adopt = false;

static void reset_adopted(void)
{
	for (size_t i = 0; i < g_item_count; i++)
		free(g_items[i].blob);
	g_item_count = 0;
	g_fail_adopt = false;
}

static int mock_adopt(const char *name, uint8_t *blob, size_t size)
{
	if (g_fail_adopt || g_item_count >= 64u)
		return -1;
	snprintf(g_items[g_item_count].name, sizeof(g_items[g_item_count].name), "%s", name);
	g_items[g_item_count].blob = blob;
	g_items[g_item_count].size = size;
	g_item_count++;
	return 0;
}

static const struct adopted_item *find_adopted(const char *name)
{
	for (size_t i = 0; i < g_item_count; i++) {
		if (strcmp(g_items[i].name, name) == 0)
			return &g_items[i];
	}
	return NULL;
}

static void mkdir_p(const char *path)
{
	char tmp[PATH_MAX];
	snprintf(tmp, sizeof(tmp), "%s", path);
	for (char *p = tmp + 1; *p; p++) {
		if (*p == '/') {
			*p = '\0';
			(void)mkdir(tmp, 0700);
			*p = '/';
		}
	}
	(void)mkdir(tmp, 0700);
}

static void write_file_bytes(const char *path, const void *data, size_t len)
{
	int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
	assert(fd >= 0);
	if (len > 0) {
		ssize_t n = write(fd, data, len);
		assert(n == (ssize_t)len);
	}
	close(fd);
}

static void rm_rf(const char *path)
{
	struct stat st;
	if (lstat(path, &st) != 0)
		return;
	if (!S_ISDIR(st.st_mode)) {
		(void)unlink(path);
		return;
	}
	DIR *d = opendir(path);
	if (d) {
		struct dirent *de;
		while ((de = readdir(d)) != NULL) {
			if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0)
				continue;
			char child[PATH_MAX];
			snprintf(child, sizeof(child), "%s/%s", path, de->d_name);
			rm_rf(child);
		}
		closedir(d);
	}
	(void)rmdir(path);
}

static void test_resolve_layouts(const char *root)
{
	char installed_fw[PATH_MAX];
	char installed_libexec[PATH_MAX];
	char installed_bin[PATH_MAX];
	char intree_fw[PATH_MAX];
	char intree_build[PATH_MAX];
	char intree_asan[PATH_MAX];
	char sample_bin[PATH_MAX];
	uint8_t payload[32];
	memset(payload, 0x5A, sizeof(payload));

	snprintf(installed_fw, sizeof(installed_fw), "%s/prefix/share/cinder/firmware/amdgpu", root);
	snprintf(installed_libexec, sizeof(installed_libexec), "%s/prefix/libexec/cinder", root);
	snprintf(installed_bin, sizeof(installed_bin), "%s/prefix/bin", root);
	mkdir_p(installed_fw);
	mkdir_p(installed_libexec);
	mkdir_p(installed_bin);
	snprintf(sample_bin, sizeof(sample_bin), "%s/gc_12_0_1_pfp.bin", installed_fw);
	write_file_bytes(sample_bin, payload, sizeof(payload));

	snprintf(intree_fw, sizeof(intree_fw), "%s/repo/third_party/mac_linuxgpu/build/firmware/amdgpu", root);
	snprintf(intree_build, sizeof(intree_build), "%s/repo/build", root);
	snprintf(intree_asan, sizeof(intree_asan), "%s/repo/build/asan", root);
	mkdir_p(intree_fw);
	mkdir_p(intree_build);
	mkdir_p(intree_asan);
	snprintf(sample_bin, sizeof(sample_bin), "%s/gc_12_0_1_me.bin", intree_fw);
	write_file_bytes(sample_bin, payload, sizeof(payload));

	char out[1024];

	/* Installed libexec/cinder layout */
	assert(cinder_firmware_resolve_dir(NULL, NULL, installed_libexec, out, sizeof(out)) == 0);
	assert(strcmp(out, installed_fw) == 0);

	/* Installed bin/ layout */
	assert(cinder_firmware_resolve_dir(NULL, NULL, installed_bin, out, sizeof(out)) == 0);
	assert(strcmp(out, installed_fw) == 0);

	/* In-tree build/ layout */
	assert(cinder_firmware_resolve_dir(NULL, NULL, intree_build, out, sizeof(out)) == 0);
	assert(strcmp(out, intree_fw) == 0);

	/* In-tree build/asan layout */
	assert(cinder_firmware_resolve_dir(NULL, NULL, intree_asan, out, sizeof(out)) == 0);
	assert(strcmp(out, intree_fw) == 0);

	/* Explicit parent firmware dir normalizes to <dir>/amdgpu */
	char parent_fw[PATH_MAX];
	snprintf(parent_fw, sizeof(parent_fw), "%s/prefix/share/cinder/firmware", root);
	assert(cinder_firmware_resolve_dir(parent_fw, NULL, intree_build, out, sizeof(out)) == 0);
	assert(strcmp(out, installed_fw) == 0);

	/* Explicit env dir works, and explicit CLI override takes precedence */
	assert(cinder_firmware_resolve_dir(NULL, installed_fw, intree_build, out, sizeof(out)) == 0);
	assert(strcmp(out, installed_fw) == 0);
	assert(cinder_firmware_resolve_dir(intree_fw, installed_fw, installed_libexec, out, sizeof(out)) == 0);
	assert(strcmp(out, intree_fw) == 0);

	/* Explicit invalid override or env fails fast (must NOT fall back to exe_dir) */
	char missing[PATH_MAX];
	snprintf(missing, sizeof(missing), "%s/does-not-exist", root);
	assert(cinder_firmware_resolve_dir(missing, installed_fw, installed_libexec, out, sizeof(out)) == -ENOENT);
	assert(cinder_firmware_resolve_dir(NULL, missing, installed_libexec, out, sizeof(out)) == -ENOENT);

	/* Unrecognized exe_dir never falls back to CWD */
	char other[PATH_MAX];
	snprintf(other, sizeof(other), "%s/other/place", root);
	mkdir_p(other);
	assert(cinder_firmware_resolve_dir(NULL, NULL, other, out, sizeof(out)) == -ENOENT);

	/* Buffer too small */
	assert(cinder_firmware_resolve_dir(installed_fw, NULL, NULL, out, 4u) == -ENAMETOOLONG);
	assert(cinder_firmware_resolve_dir(installed_fw, NULL, NULL, NULL, 16u) == -EINVAL);

	printf("  [PASS] firmware directory resolution layouts & fail-fast overrides\n");
}

static void test_load_filtering_and_errors(const char *root)
{
	char fw_dir[PATH_MAX];
	char sub_dir[PATH_MAX];
	char path[PATH_MAX];
	snprintf(fw_dir, sizeof(fw_dir), "%s/load_ok", root);
	snprintf(sub_dir, sizeof(sub_dir), "%s/sub", fw_dir);
	mkdir_p(sub_dir);

	uint8_t blob1[64];
	uint8_t blob2[48];
	for (size_t i = 0; i < sizeof(blob1); i++)
		blob1[i] = (uint8_t)(i + 1u);
	for (size_t i = 0; i < sizeof(blob2); i++)
		blob2[i] = (uint8_t)(0xA0u + i);

	snprintf(path, sizeof(path), "%s/gc_12_0_1_pfp.bin", fw_dir);
	write_file_bytes(path, blob1, sizeof(blob1));
	snprintf(path, sizeof(path), "%s/nested_fw.bin", sub_dir);
	write_file_bytes(path, blob2, sizeof(blob2));

	/* Non-firmware metadata & dotfiles must be skipped cleanly */
	snprintf(path, sizeof(path), "%s/LICENSE.amdgpu", fw_dir);
	write_file_bytes(path, "license text here", 17u);
	snprintf(path, sizeof(path), "%s/WHENCE", fw_dir);
	write_file_bytes(path, "whence text here", 16u);
	snprintf(path, sizeof(path), "%s/.hidden.bin", fw_dir);
	write_file_bytes(path, blob1, sizeof(blob1));

	/* Symlinked .bin must be skipped (not followed) */
	char link_target[PATH_MAX];
	char link_path[PATH_MAX];
	snprintf(link_target, sizeof(link_target), "%s/gc_12_0_1_pfp.bin", fw_dir);
	snprintf(link_path, sizeof(link_path), "%s/symlinked.bin", fw_dir);
	assert(symlink(link_target, link_path) == 0);

	reset_adopted();
	struct cinder_firmware_load_stats st;
	int rc = cinder_firmware_load_dir(fw_dir, mock_adopt, &st);
	assert(rc == 0);
	assert(st.loaded == 2u);
	assert(st.errs == 0);
	assert(st.skipped >= 3u); /* LICENSE.amdgpu, WHENCE, symlinked.bin */
	assert(g_item_count == 2u);

	const struct adopted_item *a = find_adopted("amdgpu/gc_12_0_1_pfp.bin");
	assert(a != NULL && a->size == sizeof(blob1) && memcmp(a->blob, blob1, sizeof(blob1)) == 0);
	const struct adopted_item *b = find_adopted("amdgpu/sub/nested_fw.bin");
	assert(b != NULL && b->size == sizeof(blob2) && memcmp(b->blob, blob2, sizeof(blob2)) == 0);
	assert(find_adopted("amdgpu/symlinked.bin") == NULL);
	assert(find_adopted("amdgpu/.hidden.bin") == NULL);
	assert(find_adopted("amdgpu/LICENSE.amdgpu") == NULL);

	/* adopt_fn failure frees buffer (verified under ASan) and returns -EIO */
	reset_adopted();
	g_fail_adopt = true;
	rc = cinder_firmware_load_dir(fw_dir, mock_adopt, &st);
	assert(rc == -EIO);
	assert(st.loaded == 0u);
	assert(st.errs == 2);

	/* Truncated (< 16 bytes) .bin triggers -EIO */
	char bad_dir[PATH_MAX];
	snprintf(bad_dir, sizeof(bad_dir), "%s/load_bad", root);
	mkdir_p(bad_dir);
	snprintf(path, sizeof(path), "%s/tiny.bin", bad_dir);
	write_file_bytes(path, "short", 5u);
	reset_adopted();
	rc = cinder_firmware_load_dir(bad_dir, mock_adopt, &st);
	assert(rc == -EIO);
	assert(st.errs == 1);

	/* Empty dir returns -ENOENT */
	char empty_dir[PATH_MAX];
	snprintf(empty_dir, sizeof(empty_dir), "%s/load_empty", root);
	mkdir_p(empty_dir);
	reset_adopted();
	rc = cinder_firmware_load_dir(empty_dir, mock_adopt, &st);
	assert(rc == -ENOENT);
	assert(st.loaded == 0u);

	/* load_default honors CINDER_FIRMWARE_DIR */
	reset_adopted();
	assert(setenv("CINDER_FIRMWARE_DIR", fw_dir, 1) == 0);
	rc = cinder_firmware_load_default(NULL, mock_adopt, &st);
	assert(rc == 0 && st.loaded == 2u);
	unsetenv("CINDER_FIRMWARE_DIR");

	reset_adopted();
	printf("  [PASS] firmware loading, filtering, symlink rejection & error handling\n");
}

int main(void)
{
	const char *tmp = getenv("TMPDIR");
	if (!tmp || !tmp[0])
		tmp = "/tmp";
	char tmpl[PATH_MAX];
	size_t tlen = strlen(tmp);
	while (tlen > 1u && tmp[tlen - 1u] == '/')
		tlen--;
	int n = snprintf(tmpl, sizeof(tmpl), "%.*s/cinder_fw_test_XXXXXX", (int)tlen, tmp);
	assert(n > 0 && (size_t)n < sizeof(tmpl));
	char *root = mkdtemp(tmpl);
	assert(root != NULL);
	printf("=== test_cinder_firmware ===\n");
	test_resolve_layouts(root);
	test_load_filtering_and_errors(root);
	rm_rf(root);
	printf("=== ALL test_cinder_firmware PASSED ===\n");
	return 0;
}
