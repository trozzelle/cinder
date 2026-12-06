/*
 * Cinder: cinder_kfd_sysfs.c
 *
 * Shared KFD Device Facts normalization, TLV sysfs encoder, and strictly
 * validated client-side sysfs materializer/cleaner.
 */

#include "cinder_kfd_sysfs.h"
#include "cinder_wire.h"

#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CINDER_SYSFS_PREFIX        "/tmp/cinder-sysfs-"
#define CINDER_SYSFS_MAX_REL_PATH  384u
#define CINDER_SYSFS_MAX_ENTRIES   256u

struct sysfs_file_rec {
	const char *path;
	const char *data;
};

static uint32_t detect_host_cpu_cores(void)
{
	long n = sysconf(_SC_NPROCESSORS_ONLN);
	if (n < 1)
		return 1u;
	if (n > 1024)
		return 1024u;
	return (uint32_t)n;
}

void cinder_kfd_facts_normalize(struct cinder_kfd_device_facts *f)
{
	if (!f)
		return;
	if (f->host_cpu_cores == 0u)
		f->host_cpu_cores = detect_host_cpu_cores();
	f->location_id = ((uint32_t)f->bus << 8) | ((uint32_t)f->dev << 3) | (uint32_t)f->func;
	if (f->simd_per_cu == 0u)
		f->simd_per_cu = 2u;
	if (f->arrays_per_engine == 0u)
		f->arrays_per_engine = 2u;
	f->array_count = f->shader_engines * f->arrays_per_engine;
	f->cu_per_array = f->array_count ? (f->compute_units / f->array_count) : 8u;
	f->simd_count = f->compute_units * f->simd_per_cu;
	if (f->xcc_count == 0u)
		f->xcc_count = 1u;
	if (f->lds_bytes == 0u)
		f->lds_bytes = 64u * 1024u;
	if (f->wavefront_size == 0u)
		f->wavefront_size = 32u;
	if (f->max_waves_per_simd == 0u)
		f->max_waves_per_simd = 16u;
	if (f->scratch_slots_per_cu == 0u)
		f->scratch_slots_per_cu = 32u;
	if (f->gtt_total_bytes == 0u)
		f->gtt_total_bytes = 512ULL << 20;
	if (!f->product_name[0]) {
		if (f->vendor_id == 0x1002u && f->device_id == 0x7551u)
			snprintf(f->product_name, sizeof(f->product_name), "AMD Radeon AI PRO R9700");
		else if (f->vendor_id == 0x1002u && f->device_id == 0x7550u)
			snprintf(f->product_name, sizeof(f->product_name), "AMD Radeon RX 9070");
		else if (f->vendor_id != 0u || f->device_id != 0u)
			snprintf(f->product_name, sizeof(f->product_name), "AMD GPU (%04x:%04x)",
				 (unsigned)f->vendor_id, (unsigned)f->device_id);
		else
			snprintf(f->product_name, sizeof(f->product_name), "AMD GPU");
	}
	f->product_name[sizeof(f->product_name) - 1] = '\0';
}

static int fmt_u64_line(char *buf, size_t cap, uint64_t v)
{
	int n = snprintf(buf, cap, "%llu\n", (unsigned long long)v);
	return (n > 0 && (size_t)n < cap) ? n : -1;
}

int cinder_kfd_sysfs_encode(const struct cinder_kfd_device_facts *facts_in,
			    uint8_t **out_buf, size_t *out_len)
{
	if (!facts_in || !out_buf || !out_len)
		return -CINDER_LX_EINVAL;
	*out_buf = NULL;
	*out_len = 0;

	struct cinder_kfd_device_facts f = *facts_in;
	cinder_kfd_facts_normalize(&f);

	/* HSA_CAP_DOORBELL_TYPE_2_0 (2 << 18) | chip revision in bits [7:4] */
	const uint32_t capability = (2u << 18) | (((uint32_t)f.chip_revision & 0xFu) << 4);
	const uint32_t lds_kb = f.lds_bytes / 1024u;

	char node0_props[1024];
	int n_node0 = snprintf(
		node0_props, sizeof(node0_props),
		"cpu_cores_count %u\n"
		"simd_count 0\n"
		"mem_banks_count 1\n"
		"caches_count 0\n"
		"io_links_count 1\n"
		"p2p_links_count 0\n"
		"cpu_core_id_base 0\n"
		"simd_id_base 0\n"
		"max_waves_per_simd 0\n"
		"lds_size_in_kb 0\n"
		"gds_size_in_kb 0\n"
		"num_gws 0\n"
		"wave_front_size 0\n"
		"array_count 0\n"
		"simd_arrays_per_engine 0\n"
		"cu_per_simd_array 0\n"
		"simd_per_cu 0\n"
		"max_slots_scratch_cu 0\n"
		"gfx_target_version 0\n"
		"vendor_id 0\n"
		"device_id 0\n"
		"location_id 0\n"
		"domain 0\n"
		"drm_render_minor 0\n"
		"capability 0\n",
		f.host_cpu_cores);
	if (n_node0 <= 0 || (size_t)n_node0 >= sizeof(node0_props))
		return -CINDER_LX_EOVERFLOW;

	static const char k_io_link_0_to_1[] =
		"type 2\n"
		"version_major 0\n"
		"version_minor 0\n"
		"node_from 0\n"
		"node_to 1\n"
		"weight 20\n"
		"min_latency 0\n"
		"max_latency 0\n"
		"min_bandwidth 0\n"
		"max_bandwidth 0\n"
		"recommended_transfer_size 0\n"
		"recommended_sdma_engine_id_mask 0\n"
		"flags 6\n";

	/* PCIe IO link (flags 6 = NO_ATOMICS_32_BIT | NO_ATOMICS_64_BIT over TB5) */
	static const char k_io_link_1_to_0[] =
		"type 2\n"
		"version_major 0\n"
		"version_minor 0\n"
		"node_from 1\n"
		"node_to 0\n"
		"weight 20\n"
		"min_latency 0\n"
		"max_latency 0\n"
		"min_bandwidth 0\n"
		"max_bandwidth 0\n"
		"recommended_transfer_size 0\n"
		"recommended_sdma_engine_id_mask 0\n"
		"flags 6\n";

	char node1_props[2048];
	int n_node1 = snprintf(
		node1_props, sizeof(node1_props),
		"cpu_cores_count 0\n"
		"simd_count %u\n"
		"mem_banks_count 1\n"
		"caches_count 0\n"
		"io_links_count 1\n"
		"p2p_links_count 0\n"
		"cpu_core_id_base 0\n"
		"simd_id_base 2147483648\n"
		"max_waves_per_simd %u\n"
		"lds_size_in_kb %u\n"
		"gds_size_in_kb 0\n"
		"num_gws 0\n"
		"wave_front_size %u\n"
		"array_count %u\n"
		"simd_arrays_per_engine %u\n"
		"cu_per_simd_array %u\n"
		"simd_per_cu %u\n"
		"max_slots_scratch_cu %u\n"
		"gfx_target_version %u\n"
		"vendor_id %u\n"
		"device_id %u\n"
		"location_id %u\n"
		"domain %u\n"
		"drm_render_minor 128\n"
		"hive_id 0\n"
		"num_sdma_engines 2\n"
		"num_sdma_xgmi_engines 0\n"
		"num_sdma_queues_per_engine 8\n"
		"num_cp_queues %u\n"
		"cwsr_size %u\n"
		"ctl_stack_size %u\n"
		"eop_buffer_size %u\n"
		"debug_memory_size %u\n"
		"max_engine_clk_fcompute %u\n"
		"local_mem_size %llu\n"
		"capability %u\n"
		"capability2 0\n"
		"debug_prop 0\n"
		"unique_id 1\n"
		"num_xcc %u\n",
		f.simd_count, f.max_waves_per_simd, lds_kb, f.wavefront_size,
		f.array_count, f.arrays_per_engine, f.cu_per_array, f.simd_per_cu,
		f.scratch_slots_per_cu, f.gfx_target_version,
		f.vendor_id, f.device_id, f.location_id, f.domain,
		f.queue_slots, f.cwsr_size, f.ctl_stack_size,
		f.eop_buffer_size, f.debug_memory_size,
		f.max_clock_mhz, (unsigned long long)f.total_vram_bytes,
		capability, f.xcc_count);
	if (n_node1 <= 0 || (size_t)n_node1 >= sizeof(node1_props))
		return -CINDER_LX_EOVERFLOW;

	char mem_buf[256];
	int n_mem = snprintf(
		mem_buf, sizeof(mem_buf),
		"heap_type 1\n"
		"size_in_bytes %llu\n"
		"flags 0\n"
		"width 256\n"
		"mem_clk_max 1250\n",
		(unsigned long long)f.total_vram_bytes);
	if (n_mem <= 0 || (size_t)n_mem >= sizeof(mem_buf))
		return -CINDER_LX_EOVERFLOW;

	char s_gpu_id[32], s_vram[32], s_vis_vram[32], s_gtt[32];
	char s_gc_maj[16], s_gc_min[16], s_gc_rev[16];
	char s_sdma_maj[16], s_sdma_min[16], s_sdma_rev[16];

	if (fmt_u64_line(s_gpu_id, sizeof(s_gpu_id), f.gpu_id) < 0 ||
	    fmt_u64_line(s_vram, sizeof(s_vram), f.total_vram_bytes) < 0 ||
	    fmt_u64_line(s_vis_vram, sizeof(s_vis_vram), f.visible_vram_bytes) < 0 ||
	    fmt_u64_line(s_gtt, sizeof(s_gtt), f.gtt_total_bytes) < 0 ||
	    fmt_u64_line(s_gc_maj, sizeof(s_gc_maj), (f.gc_ip_version >> 24) & 0xFFu) < 0 ||
	    fmt_u64_line(s_gc_min, sizeof(s_gc_min), (f.gc_ip_version >> 16) & 0xFFu) < 0 ||
	    fmt_u64_line(s_gc_rev, sizeof(s_gc_rev), (f.gc_ip_version >> 8) & 0xFFu) < 0 ||
	    fmt_u64_line(s_sdma_maj, sizeof(s_sdma_maj), (f.sdma_ip_version >> 24) & 0xFFu) < 0 ||
	    fmt_u64_line(s_sdma_min, sizeof(s_sdma_min), (f.sdma_ip_version >> 16) & 0xFFu) < 0 ||
	    fmt_u64_line(s_sdma_rev, sizeof(s_sdma_rev), (f.sdma_ip_version >> 8) & 0xFFu) < 0)
		return -CINDER_LX_EOVERFLOW;

	const struct sysfs_file_rec files[] = {
		{ "class/kfd/kfd/topology/generation_id", "1\n" },
		/* Node 0: host CPU node */
		{ "class/kfd/kfd/topology/nodes/0/gpu_id", "0\n" },
		{ "class/kfd/kfd/topology/nodes/0/properties", node0_props },
		{ "class/kfd/kfd/topology/nodes/0/io_links/0/properties", k_io_link_0_to_1 },
		/* Node 1: live GPU node */
		{ "class/kfd/kfd/topology/nodes/1/gpu_id", s_gpu_id },
		{ "class/kfd/kfd/topology/nodes/1/properties", node1_props },
		{ "class/kfd/kfd/topology/nodes/1/io_links/0/properties", k_io_link_1_to_0 },
		{ "class/kfd/kfd/topology/nodes/1/mem_banks/0/properties", mem_buf },
		/* DRM memory totals & IP discovery (HWID 11 = GC, HWID 42 = SDMA) */
		{ "dev/char/226:128/device/mem_info_vram_total", s_vram },
		{ "dev/char/226:128/device/mem_info_vis_vram_total", s_vis_vram },
		{ "dev/char/226:128/device/mem_info_gtt_total", s_gtt },
		{ "dev/char/226:128/device/ip_discovery/die/0/11/0/major", s_gc_maj },
		{ "dev/char/226:128/device/ip_discovery/die/0/11/0/minor", s_gc_min },
		{ "dev/char/226:128/device/ip_discovery/die/0/11/0/revision", s_gc_rev },
		{ "dev/char/226:128/device/ip_discovery/die/0/42/0/major", s_sdma_maj },
		{ "dev/char/226:128/device/ip_discovery/die/0/42/0/minor", s_sdma_min },
		{ "dev/char/226:128/device/ip_discovery/die/0/42/0/revision", s_sdma_rev },
	};
	const size_t nfiles = sizeof(files) / sizeof(files[0]);

	size_t total = sizeof(struct cinder_lx_kfd_topology_resp);
	for (size_t i = 0; i < nfiles; i++) {
		size_t plen = strlen(files[i].path);
		size_t dlen = strlen(files[i].data);
		if (plen == 0 || plen > UINT16_MAX || dlen > UINT16_MAX)
			return -CINDER_LX_EOVERFLOW;
		total += sizeof(struct cinder_sysfs_entry_hdr) + plen + dlen;
	}

	uint8_t *buf = (uint8_t *)malloc(total);
	if (!buf)
		return -CINDER_LX_ENOMEM;

	struct cinder_lx_kfd_topology_resp hdr = {
		.nfiles = (uint32_t)nfiles,
		.gpu_id = f.gpu_id,
	};
	uint8_t *p = buf;
	memcpy(p, &hdr, sizeof(hdr));
	p += sizeof(hdr);

	for (size_t i = 0; i < nfiles; i++) {
		size_t plen = strlen(files[i].path);
		size_t dlen = strlen(files[i].data);
		struct cinder_sysfs_entry_hdr eh = {
			.path_len = (uint16_t)plen,
			.data_len = (uint16_t)dlen,
		};
		memcpy(p, &eh, sizeof(eh));
		p += sizeof(eh);
		memcpy(p, files[i].path, plen);
		p += plen;
		memcpy(p, files[i].data, dlen);
		p += dlen;
	}

	*out_buf = buf;
	*out_len = total;
	return 0;
}

static bool is_safe_rel_path(const uint8_t *path, size_t len)
{
	if (len == 0 || len >= CINDER_SYSFS_MAX_REL_PATH)
		return false;
	if (path[0] == '/' || path[len - 1] == '/')
		return false;

	size_t seg_start = 0;
	for (size_t i = 0; i <= len; i++) {
		if (i < len && path[i] == '\0')
			return false;
		if (i == len || path[i] == '/') {
			size_t seg_len = i - seg_start;
			if (seg_len == 0)
				return false; /* "//" */
			if (seg_len == 1 && path[seg_start] == '.')
				return false;
			if (seg_len == 2 && path[seg_start] == '.' && path[seg_start + 1] == '.')
				return false;
			seg_start = i + 1;
		}
	}
	return true;
}

static int validate_sysfs_blob(const uint8_t *blob, size_t blob_len,
			       struct cinder_lx_kfd_topology_resp *hdr_out)
{
	if (!blob || blob_len < sizeof(struct cinder_lx_kfd_topology_resp))
		return -1;

	struct cinder_lx_kfd_topology_resp hdr;
	memcpy(&hdr, blob, sizeof(hdr));
	if (hdr.nfiles == 0 || hdr.nfiles > CINDER_SYSFS_MAX_ENTRIES)
		return -1;

	const uint8_t *p = blob + sizeof(hdr);
	const uint8_t *end = blob + blob_len;

	for (uint32_t i = 0; i < hdr.nfiles; i++) {
		if ((size_t)(end - p) < sizeof(struct cinder_sysfs_entry_hdr))
			return -1;
		struct cinder_sysfs_entry_hdr eh;
		memcpy(&eh, p, sizeof(eh));
		p += sizeof(eh);

		size_t need = (size_t)eh.path_len + (size_t)eh.data_len;
		if ((size_t)(end - p) < need)
			return -1;
		if (!is_safe_rel_path(p, eh.path_len))
			return -1;
		p += need;
	}

	if (p != end)
		return -1;

	*hdr_out = hdr;
	return 0;
}

static int open_leaf_under_root(int root_fd, const uint8_t *rel_path, size_t rel_len)
{
	if (rel_len == 0 || rel_len >= CINDER_SYSFS_MAX_REL_PATH) {
		errno = ENAMETOOLONG;
		return -1;
	}

	char rel[CINDER_SYSFS_MAX_REL_PATH];
	memcpy(rel, rel_path, rel_len);
	rel[rel_len] = '\0';

	int dir_fd = root_fd;
	char *comp = rel;
	for (;;) {
		char *slash = strchr(comp, '/');
		if (!slash)
			break;
		*slash = '\0';

		if (mkdirat(dir_fd, comp, 0700) != 0 && errno != EEXIST) {
			int saved = errno;
			if (dir_fd != root_fd)
				close(dir_fd);
			errno = saved;
			return -1;
		}

		int next_fd = openat(dir_fd, comp,
				     O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
		int saved = errno;
		if (dir_fd != root_fd)
			close(dir_fd);
		if (next_fd < 0) {
			errno = saved;
			return -1;
		}

		dir_fd = next_fd;
		comp = slash + 1;
	}

	int leaf_fd = openat(dir_fd, comp,
			     O_CREAT | O_WRONLY | O_TRUNC | O_NOFOLLOW | O_CLOEXEC,
			     0600);
	int saved = errno;
	if (dir_fd != root_fd)
		close(dir_fd);
	if (leaf_fd < 0) {
		errno = saved;
		return -1;
	}
	return leaf_fd;
}

static int write_all_fd(int fd, const uint8_t *buf, size_t len)
{
	size_t off = 0;
	while (off < len) {
		ssize_t w = write(fd, buf + off, len - off);
		if (w < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (w == 0) {
			errno = EIO;
			return -1;
		}
		off += (size_t)w;
	}
	return 0;
}

static int unlink_cb(const char *fpath, const struct stat *sb,
		     int typeflag, struct FTW *ftwbuf)
{
	(void)sb;
	(void)typeflag;
	(void)ftwbuf;
	return remove(fpath);
}

void cinder_kfd_sysfs_cleanup(const char *dir)
{
	const size_t plen = sizeof(CINDER_SYSFS_PREFIX) - 1u;
	if (!dir || strncmp(dir, CINDER_SYSFS_PREFIX, plen) != 0 || dir[plen] == '\0')
		return;

	const char *suffix = dir + plen;
	if (strchr(suffix, '/') != NULL ||
	    strcmp(suffix, ".") == 0 ||
	    strcmp(suffix, "..") == 0)
		return;

	struct stat st;
	if (lstat(dir, &st) != 0)
		return;
	if (!S_ISDIR(st.st_mode) || st.st_uid != getuid())
		return;

	(void)nftw(dir, unlink_cb, 16, FTW_DEPTH | FTW_PHYS);
}

int cinder_kfd_sysfs_materialize(const uint8_t *blob, size_t blob_len,
				 char *dir_out, size_t dir_cap,
				 uint32_t *gpu_id_out)
{
	if (!dir_out || dir_cap < 32) {
		errno = EINVAL;
		return -1;
	}

	struct cinder_lx_kfd_topology_resp hdr;
	if (validate_sysfs_blob(blob, blob_len, &hdr) != 0) {
		errno = EPROTO;
		return -1;
	}

	char tmpl[64];
	snprintf(tmpl, sizeof(tmpl), "%sXXXXXX", CINDER_SYSFS_PREFIX);
	char *root = mkdtemp(tmpl);
	if (!root)
		return -1;

	int root_fd = -1;
	int leaf_fd = -1;
	int saved_errno = 0;

	size_t root_len = strlen(root);
	if (root_len + 1 > dir_cap) {
		saved_errno = ENAMETOOLONG;
		goto err;
	}

	root_fd = open(root, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
	if (root_fd < 0) {
		saved_errno = errno;
		goto err;
	}

	const uint8_t *p = blob + sizeof(hdr);
	for (uint32_t i = 0; i < hdr.nfiles; i++) {
		struct cinder_sysfs_entry_hdr eh;
		memcpy(&eh, p, sizeof(eh));
		p += sizeof(eh);

		const uint8_t *path = p;
		p += eh.path_len;
		const uint8_t *data = p;
		p += eh.data_len;

		leaf_fd = open_leaf_under_root(root_fd, path, eh.path_len);
		if (leaf_fd < 0) {
			saved_errno = errno;
			goto err;
		}
		if (write_all_fd(leaf_fd, data, eh.data_len) != 0) {
			saved_errno = errno;
			goto err;
		}
		if (close(leaf_fd) != 0) {
			saved_errno = errno;
			leaf_fd = -1;
			goto err;
		}
		leaf_fd = -1;
	}

	if (close(root_fd) != 0) {
		saved_errno = errno;
		root_fd = -1;
		goto err;
	}

	memcpy(dir_out, root, root_len + 1);
	if (gpu_id_out)
		*gpu_id_out = hdr.gpu_id;
	return 0;

err:
	if (leaf_fd >= 0)
		close(leaf_fd);
	if (root_fd >= 0)
		close(root_fd);
	cinder_kfd_sysfs_cleanup(root);
	errno = saved_errno ? saved_errno : EIO;
	return -1;
}
