/*
 * Cinder: test_cinder_kfd_sysfs.c
 *
 * Offline test suite for cinder_kfd_sysfs (normalized device facts, TLV
 * encoder, strict path-traversal/framing validation, materialization, and
 * cleanup). Zero mac_linuxgpu dependencies; runs cleanly under ASan/UBSan.
 */

#include "cinder_kfd_sysfs.h"
#include "cinder_wire.h"

#include <dirent.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond)                                                              \
	do {                                                                     \
		if (!(cond)) {                                                   \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,  \
				#cond);                                          \
			return 1;                                                \
		}                                                                \
	} while (0)

static int read_file_str(const char *root, const char *rel, char *out, size_t cap)
{
	char full[512];
	snprintf(full, sizeof(full), "%s/%s", root, rel);
	FILE *f = fopen(full, "rb");
	if (!f)
		return -1;
	size_t n = fread(out, 1, cap - 1, f);
	fclose(f);
	out[n] = '\0';
	return (int)n;
}

/* Suite 1: Facts normalization + full 17-file encode -> materialize -> verify -> cleanup */
static int test_roundtrip_materialize(void)
{
	struct cinder_kfd_device_facts facts;
	memset(&facts, 0, sizeof(facts));
	facts.host_cpu_cores         = 24;
	facts.domain                 = 0;
	facts.bus                    = 0x05;
	facts.dev                    = 0x00;
	facts.func                   = 0x00;
	facts.vendor_id              = 0x1002;
	facts.device_id              = 0x7551;
	facts.revision_id            = 0xc0;
	facts.chip_revision          = 1;
	facts.gpu_id                 = 36736;
	facts.queue_slots            = 64;
	facts.cwsr_size              = 30703616;
	facts.ctl_stack_size         = 28672;
	facts.eop_buffer_size        = 4096;
	facts.debug_memory_size      = 65536;
	facts.gfx_target_version     = 120001;
	facts.compute_units          = 64;
	facts.shader_engines         = 4;
	facts.arrays_per_engine      = 2;
	facts.simd_per_cu            = 2;
	facts.wavefront_size         = 32;
	facts.max_waves_per_simd     = 16;
	facts.lds_bytes              = 65536;
	facts.scratch_slots_per_cu   = 32;
	facts.max_clock_mhz          = 3100;
	facts.xcc_count              = 1;
	facts.total_vram_bytes       = 32ULL << 30;
	facts.visible_vram_bytes     = 256ULL << 20;
	facts.gtt_total_bytes        = 128ULL << 30;
	facts.gc_ip_version          = (12u << 24) | (0u << 16) | (1u << 8);
	facts.sdma_ip_version        = (7u << 24) | (0u << 16) | (1u << 8);

	uint8_t *blob = NULL;
	size_t blen = 0;
	CHECK(cinder_kfd_sysfs_encode(&facts, &blob, &blen) == 0);
	CHECK(blob != NULL && blen > sizeof(struct cinder_lx_kfd_topology_resp));

	struct cinder_lx_kfd_topology_resp resp_hdr;
	memcpy(&resp_hdr, blob, sizeof(resp_hdr));
	CHECK(resp_hdr.nfiles == 17);
	CHECK(resp_hdr.gpu_id == 36736);

	char dir[256] = {0};
	uint32_t gpu_id = 0;
	CHECK(cinder_kfd_sysfs_materialize(blob, blen, dir, sizeof(dir), &gpu_id) == 0);
	CHECK(gpu_id == 36736);
	CHECK(strncmp(dir, "/tmp/cinder-sysfs-", 18) == 0);

	char buf[2048];
	/* 1. generation_id */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/generation_id", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "1\n") == 0);

	/* 2. nodes/0/gpu_id */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/0/gpu_id", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "0\n") == 0);

	/* 3. nodes/0/properties */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/0/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "cpu_cores_count 24\n") != NULL);
	CHECK(strstr(buf, "simd_count 0\n") != NULL);
	CHECK(strstr(buf, "io_links_count 1\n") != NULL);

	/* 4. nodes/0/io_links/0/properties */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/0/io_links/0/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "node_from 0\n") != NULL);
	CHECK(strstr(buf, "node_to 1\n") != NULL);
	CHECK(strstr(buf, "flags 6\n") != NULL);

	/* 5. nodes/1/gpu_id */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/1/gpu_id", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "36736\n") == 0);

	/* 6. nodes/1/properties */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/1/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "simd_count 128\n") != NULL);
	CHECK(strstr(buf, "array_count 8\n") != NULL);
	CHECK(strstr(buf, "cu_per_simd_array 8\n") != NULL);
	CHECK(strstr(buf, "gfx_target_version 120001\n") != NULL);
	CHECK(strstr(buf, "location_id 1280\n") != NULL);
	CHECK(strstr(buf, "cwsr_size 30703616\n") != NULL);
	CHECK(strstr(buf, "ctl_stack_size 28672\n") != NULL);
	CHECK(strstr(buf, "eop_buffer_size 4096\n") != NULL);
	CHECK(strstr(buf, "debug_memory_size 65536\n") != NULL);
	CHECK(strstr(buf, "local_mem_size 34359738368\n") != NULL);

	/* 7. nodes/1/io_links/0/properties */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/1/io_links/0/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "node_from 1\n") != NULL);
	CHECK(strstr(buf, "node_to 0\n") != NULL);
	CHECK(strstr(buf, "flags 6\n") != NULL);

	/* 8. nodes/1/mem_banks/0/properties */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/1/mem_banks/0/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "heap_type 1\n") != NULL);
	CHECK(strstr(buf, "size_in_bytes 34359738368\n") != NULL);
	CHECK(strstr(buf, "width 256\n") != NULL);

	/* 9-11. DRM memory totals */
	CHECK(read_file_str(dir, "dev/char/226:128/device/mem_info_vram_total", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "34359738368\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/mem_info_vis_vram_total", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "268435456\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/mem_info_gtt_total", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "137438953472\n") == 0);

	/* 12-17. GC (11) & SDMA (42) IP discovery major/minor/revision */
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/11/0/major", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "12\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/11/0/minor", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "0\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/11/0/revision", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "1\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/42/0/major", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "7\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/42/0/minor", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "0\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/42/0/revision", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "1\n") == 0);

	/* Cleanup removes temp directory completely */
	cinder_kfd_sysfs_cleanup(dir);
	struct stat st;
	CHECK(stat(dir, &st) != 0 && errno == ENOENT);

	free(blob);
	return 0;
}

/* Suite 2: Dynamic host CPU core detection & normalization defaults */
static int test_normalize_defaults(void)
{
	struct cinder_kfd_device_facts f;
	memset(&f, 0, sizeof(f));
	f.compute_units = 64;
	f.shader_engines = 4;
	f.vendor_id = 0x1002;
	f.device_id = 0x7551;
	cinder_kfd_facts_normalize(&f);

	CHECK(f.host_cpu_cores >= 1);
	CHECK(f.simd_per_cu == 2);
	CHECK(f.arrays_per_engine == 2);
	CHECK(f.array_count == 8);
	CHECK(f.cu_per_array == 8);
	CHECK(f.simd_count == 128);
	CHECK(f.wavefront_size == 32);
	CHECK(f.max_waves_per_simd == 16);
	CHECK(f.lds_bytes == 65536);
	CHECK(f.scratch_slots_per_cu == 32);
	CHECK(f.xcc_count == 1);
	CHECK(f.gtt_total_bytes == (512ULL << 20));
	CHECK(strcmp(f.product_name, "AMD Radeon AI PRO R9700") == 0);
	return 0;
}

/* Suite 2b: product-name derivation is device-ID aware, not R9700-only */
static int test_normalize_product_names(void)
{
	static const struct {
		uint16_t vendor, device;
		const char *preset;
		const char *expect;
	} cases[] = {
		{ 0x1002, 0x7551, "",           "AMD Radeon AI PRO R9700" },
		{ 0x1002, 0x7550, "",           "AMD Radeon RX 9070" },
		{ 0x1002, 0x744c, "",           "AMD GPU (1002:744c)" },
		{ 0x10de, 0x2204, "",           "AMD GPU (10de:2204)" },
		{ 0x0000, 0x0000, "",           "AMD GPU" },
		{ 0x1002, 0x7551, "Custom GPU", "Custom GPU" },
	};
	for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
		struct cinder_kfd_device_facts f;
		memset(&f, 0, sizeof(f));
		f.vendor_id = cases[i].vendor;
		f.device_id = cases[i].device;
		snprintf(f.product_name, sizeof(f.product_name), "%s", cases[i].preset);
		cinder_kfd_facts_normalize(&f);
		if (strcmp(f.product_name, cases[i].expect) != 0)
			fprintf(stderr, "case %zu: got '%s' want '%s'\n", i, f.product_name, cases[i].expect);
		CHECK(strcmp(f.product_name, cases[i].expect) == 0);
	}
	return 0;
}

static size_t build_single_entry_blob(uint8_t *buf, size_t cap,
				      const uint8_t *path, size_t plen,
				      const char *data)
{
	size_t dlen = strlen(data);
	size_t total = sizeof(struct cinder_lx_kfd_topology_resp) +
		       sizeof(struct cinder_sysfs_entry_hdr) + plen + dlen;
	if (total > cap)
		return 0;
	struct cinder_lx_kfd_topology_resp hdr = { .nfiles = 1, .gpu_id = 42 };
	struct cinder_sysfs_entry_hdr eh = {
		.path_len = (uint16_t)plen,
		.data_len = (uint16_t)dlen,
	};
	uint8_t *p = buf;
	memcpy(p, &hdr, sizeof(hdr)); p += sizeof(hdr);
	memcpy(p, &eh, sizeof(eh));   p += sizeof(eh);
	memcpy(p, path, plen);        p += plen;
	memcpy(p, data, dlen);        p += dlen;
	return total;
}

/* Suite 3: Strict rejection of path traversal, absolute paths, NUL bytes, and truncation */
static int test_malformed_and_traversal_rejected(void)
{
	char dir[256] = {0};
	uint8_t raw[512];

	const char *bad_paths[] = {
		"../escape",
		"a/../../escape",
		"a/..",
		"..",
		".",
		"a/./b",
		"/etc/passwd",
		"a//b",
		"trailing/",
		"",
	};
	for (size_t i = 0; i < sizeof(bad_paths) / sizeof(bad_paths[0]); i++) {
		size_t n = build_single_entry_blob(raw, sizeof(raw),
						   (const uint8_t *)bad_paths[i],
						   strlen(bad_paths[i]), "x\n");
		CHECK(n > 0);
		errno = 0;
		CHECK(cinder_kfd_sysfs_materialize(raw, n, dir, sizeof(dir), NULL) == -1);
		CHECK(errno == EPROTO);
	}

	/* Embedded NUL in path rejected */
	const uint8_t nul_path[] = { 'a', 'b', '\0', 'c' };
	size_t n = build_single_entry_blob(raw, sizeof(raw), nul_path, sizeof(nul_path), "x\n");
	CHECK(cinder_kfd_sysfs_materialize(raw, n, dir, sizeof(dir), NULL) == -1);
	CHECK(errno == EPROTO);

	/* Truncated payload and trailing garbage both rejected */
	const char *ok_path = "a/b";
	n = build_single_entry_blob(raw, sizeof(raw), (const uint8_t *)ok_path, strlen(ok_path), "ok\n");
	CHECK(cinder_kfd_sysfs_materialize(raw, n - 1, dir, sizeof(dir), NULL) == -1);
	CHECK(errno == EPROTO);

	raw[n] = 0xFF;
	CHECK(cinder_kfd_sysfs_materialize(raw, n + 1, dir, sizeof(dir), NULL) == -1);
	CHECK(errno == EPROTO);

	/* Too-small output dir buffer rejected cleanly without leaking temp dir */
	char tiny[16];
	CHECK(cinder_kfd_sysfs_materialize(raw, n, tiny, sizeof(tiny), NULL) == -1);
	CHECK(errno == EINVAL);

	/* Cleanup ignores non-cinder-sysfs paths */
	cinder_kfd_sysfs_cleanup("/tmp");
	cinder_kfd_sysfs_cleanup("/tmp/cinder-sysfs-");
	return 0;
}

/* Suite 4: Cleanup rejects path traversal, nested paths, and symlinks */
static int test_cleanup_traversal_and_symlink_rejected(void)
{
	char victim_tmpl[] = "/tmp/cinder-victim-XXXXXX";
	char *victim_dir = mkdtemp(victim_tmpl);
	CHECK(victim_dir != NULL);

	char victim_file[256];
	snprintf(victim_file, sizeof(victim_file), "%s/keep.txt", victim_dir);
	FILE *f = fopen(victim_file, "wb");
	CHECK(f != NULL);
	fputs("keep\n", f);
	fclose(f);

	char valid_tmpl[] = "/tmp/cinder-sysfs-XXXXXX";
	char *valid_dir = mkdtemp(valid_tmpl);
	CHECK(valid_dir != NULL);

	char child_dir[256];
	snprintf(child_dir, sizeof(child_dir), "%s/child", valid_dir);
	CHECK(mkdir(child_dir, 0700) == 0);

	/* Reject traversal and nested slash paths */
	cinder_kfd_sysfs_cleanup("/tmp/cinder-sysfs-x/..");
	cinder_kfd_sysfs_cleanup("/tmp/cinder-sysfs-a/b");
	cinder_kfd_sysfs_cleanup("/tmp/cinder-sysfs-.");
	cinder_kfd_sysfs_cleanup("/tmp/cinder-sysfs-..");
	cinder_kfd_sysfs_cleanup(child_dir);

	char escape_path[256];
	const char *victim_base = strrchr(victim_dir, '/');
	CHECK(victim_base != NULL);
	snprintf(escape_path, sizeof(escape_path), "%s/..%s", valid_dir, victim_base);
	cinder_kfd_sysfs_cleanup(escape_path);

	struct stat st;
	CHECK(stat(child_dir, &st) == 0 && S_ISDIR(st.st_mode));
	CHECK(stat(victim_file, &st) == 0 && S_ISREG(st.st_mode));

	/* Valid top-level /tmp/cinder-sysfs-* directory still cleans up properly */
	cinder_kfd_sysfs_cleanup(valid_dir);
	CHECK(lstat(valid_dir, &st) != 0 && errno == ENOENT);

	/* Symlink at /tmp/cinder-sysfs-symlink-<pid> must NOT delete target directory */
	char link_path[128];
	snprintf(link_path, sizeof(link_path), "/tmp/cinder-sysfs-symlink-%d", (int)getpid());
	(void)unlink(link_path);
	CHECK(symlink(victim_dir, link_path) == 0);

	cinder_kfd_sysfs_cleanup(link_path);
	CHECK(lstat(link_path, &st) == 0 && S_ISLNK(st.st_mode));
	CHECK(stat(victim_dir, &st) == 0 && S_ISDIR(st.st_mode));
	CHECK(stat(victim_file, &st) == 0 && S_ISREG(st.st_mode));

	/* Clean up test fixtures */
	CHECK(unlink(link_path) == 0);
	CHECK(unlink(victim_file) == 0);
	CHECK(rmdir(victim_dir) == 0);
	return 0;
}

static int count_cinder_sysfs_entries(void)
{
	DIR *d = opendir("/tmp");
	if (!d)
		return -1;
	int count = 0;
	struct dirent *de;
	while ((de = readdir(d)) != NULL) {
		if (strncmp(de->d_name, "cinder-sysfs-", 13) == 0)
			count++;
	}
	closedir(d);
	return count;
}

/* Suite 5: Mid-materialization failure rolls back with zero /tmp/cinder-sysfs-* residue */
static int test_mid_materialize_failure_rollback(void)
{
	const char *p0 = "a/b";
	const char *d0 = "regular-file\n";
	const char *p1 = "a/b/c";
	const char *d1 = "cannot-mkdir-under-file\n";

	size_t p0_len = strlen(p0), d0_len = strlen(d0);
	size_t p1_len = strlen(p1), d1_len = strlen(d1);

	uint8_t raw[512];
	struct cinder_lx_kfd_topology_resp hdr = { .nfiles = 2, .gpu_id = 99 };
	struct cinder_sysfs_entry_hdr e0 = {
		.path_len = (uint16_t)p0_len,
		.data_len = (uint16_t)d0_len,
	};
	struct cinder_sysfs_entry_hdr e1 = {
		.path_len = (uint16_t)p1_len,
		.data_len = (uint16_t)d1_len,
	};

	uint8_t *cur = raw;
	memcpy(cur, &hdr, sizeof(hdr)); cur += sizeof(hdr);
	memcpy(cur, &e0, sizeof(e0));   cur += sizeof(e0);
	memcpy(cur, p0, p0_len);        cur += p0_len;
	memcpy(cur, d0, d0_len);        cur += d0_len;
	memcpy(cur, &e1, sizeof(e1));   cur += sizeof(e1);
	memcpy(cur, p1, p1_len);        cur += p1_len;
	memcpy(cur, d1, d1_len);        cur += d1_len;
	size_t total = (size_t)(cur - raw);

	int before = count_cinder_sysfs_entries();
	CHECK(before >= 0);

	char dir[256] = {0};
	errno = 0;
	CHECK(cinder_kfd_sysfs_materialize(raw, total, dir, sizeof(dir), NULL) == -1);
	CHECK(errno == ENOTDIR);
	CHECK(dir[0] == '\0');

	int after = count_cinder_sysfs_entries();
	CHECK(after == before);
	return 0;
}

int main(void)
{
	struct {
		const char *name;
		int (*fn)(void);
	} suites[] = {
		{ "roundtrip_materialize",           test_roundtrip_materialize },
		{ "normalize_defaults",              test_normalize_defaults },
		{ "normalize_product_names",         test_normalize_product_names },
		{ "malformed_traversal_rejected",    test_malformed_and_traversal_rejected },
		{ "cleanup_traversal_and_symlink",   test_cleanup_traversal_and_symlink_rejected },
		{ "mid_materialize_rollback",        test_mid_materialize_failure_rollback },
	};

	for (size_t i = 0; i < sizeof(suites) / sizeof(suites[0]); i++) {
		if (suites[i].fn() != 0) {
			fprintf(stderr, "[FAIL] %s\n", suites[i].name);
			return 1;
		}
		fprintf(stderr, "[PASS] %s\n", suites[i].name);
	}
	fprintf(stderr, "ALL %zu CINDER KFD SYSFS SUITES PASSED\n",
		sizeof(suites) / sizeof(suites[0]));
	return 0;
}
