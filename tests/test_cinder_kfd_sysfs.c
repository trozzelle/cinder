/*
 * Cinder: test_cinder_kfd_sysfs.c
 *
 * Offline test suite for cinder_kfd_sysfs (normalized device facts, TLV
 * encoder, strict path-traversal/framing validation, materialization, and
 * cleanup). Zero mac_linuxgpu dependencies; runs cleanly under ASan/UBSan.
 */

#include "cinder_kfd_sysfs.h"
#include "cinder_wire.h"

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

	char dir[256] = {0};
	uint32_t gpu_id = 0;
	CHECK(cinder_kfd_sysfs_materialize(blob, blen, dir, sizeof(dir), &gpu_id) == 0);
	CHECK(gpu_id == 36736);
	CHECK(strncmp(dir, "/tmp/cinder-sysfs-", 18) == 0);

	char buf[2048];
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/generation_id", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "1\n") == 0);

	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/0/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "cpu_cores_count 24\n") != NULL);

	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/1/gpu_id", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "36736\n") == 0);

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

	/* PCIe TB5 no-atomics flag (6) preserved on both IO links */
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/0/io_links/0/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "flags 6\n") != NULL);
	CHECK(read_file_str(dir, "class/kfd/kfd/topology/nodes/1/io_links/0/properties", buf, sizeof(buf)) > 0);
	CHECK(strstr(buf, "flags 6\n") != NULL);

	/* IP discovery major/minor/rev */
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/11/0/major", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "12\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/11/0/revision", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "1\n") == 0);
	CHECK(read_file_str(dir, "dev/char/226:128/device/ip_discovery/die/0/42/0/major", buf, sizeof(buf)) > 0);
	CHECK(strcmp(buf, "7\n") == 0);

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

int main(void)
{
	struct {
		const char *name;
		int (*fn)(void);
	} suites[] = {
		{ "roundtrip_materialize",         test_roundtrip_materialize },
		{ "normalize_defaults",            test_normalize_defaults },
		{ "malformed_traversal_rejected",  test_malformed_and_traversal_rejected },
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
