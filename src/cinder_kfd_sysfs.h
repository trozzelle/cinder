/*
 * Cinder: cinder_kfd_sysfs.h
 *
 * Shared KFD Device Facts + sysfs topology TLV codec module.
 * Owns both halves of CINDER_OP_LX_KFD_TOPOLOGY (daemon encode + client
 * validated materialization/cleanup) and the single normalized device-facts
 * model consumed by both Path 1 (KFD sysfs) and Path 2 (HSA_INFO).
 *
 * Zero mac_linuxgpu dependencies so both ends of the wire share one
 * offline-testable C11 implementation.
 */
#ifndef CINDER_KFD_SYSFS_H
#define CINDER_KFD_SYSFS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct cinder_kfd_device_facts {
	/* Host */
	uint32_t host_cpu_cores;       /* 0 => normalized from sysconf(_SC_NPROCESSORS_ONLN) */

	/* PCI identity */
	uint16_t domain;
	uint8_t  bus;
	uint8_t  dev;
	uint8_t  func;
	uint16_t vendor_id;
	uint16_t device_id;
	uint8_t  revision_id;
	uint8_t  chip_revision;        /* HSA capability bits [7:4] */
	uint32_t location_id;          /* normalized: (bus << 8) | (dev << 3) | func */

	/* KFD identity & queue limits */
	uint32_t gpu_id;
	uint32_t queue_slots;
	uint32_t cwsr_size;
	uint32_t ctl_stack_size;
	uint32_t eop_buffer_size;
	uint32_t debug_memory_size;

	/* Architecture & compute topology */
	uint32_t gfx_target_version;
	uint32_t compute_units;
	uint32_t shader_engines;
	uint32_t arrays_per_engine;
	uint32_t array_count;          /* normalized: shader_engines * arrays_per_engine */
	uint32_t cu_per_array;         /* normalized: compute_units / array_count */
	uint32_t simd_per_cu;
	uint32_t simd_count;           /* normalized: compute_units * simd_per_cu */
	uint32_t wavefront_size;
	uint32_t max_waves_per_simd;
	uint32_t lds_bytes;
	uint32_t scratch_slots_per_cu;
	uint32_t max_clock_mhz;
	uint32_t xcc_count;
	uint32_t xnack;
	uint32_t sramecc;
	uint64_t timestamp_frequency_hz;

	/* Caches & memory */
	uint32_t l1_bytes;
	uint32_t l2_bytes;
	uint32_t l3_bytes;
	uint64_t total_vram_bytes;
	uint64_t usable_vram_bytes;
	uint64_t visible_vram_bytes;
	uint64_t gtt_total_bytes;

	/* IP discovery versions: (major << 24) | (minor << 16) | (rev << 8) */
	uint32_t gc_ip_version;
	uint32_t sdma_ip_version;

	char     product_name[64];
};

/* Populate derived topology fields and canonical defaults in place. */
void cinder_kfd_facts_normalize(struct cinder_kfd_device_facts *facts);

/*
 * Encode normalized KFD + DRM ip_discovery sysfs files into a newly malloc()'d
 * CINDER_OP_LX_KFD_TOPOLOGY wire payload (cinder_lx_kfd_topology_resp +
 * cinder_sysfs_entry_hdr TLV stream). Caller frees *out_buf.
 * Returns 0 on success or negated CINDER_LX_* errno on failure.
 */
int  cinder_kfd_sysfs_encode(const struct cinder_kfd_device_facts *facts,
			     uint8_t **out_buf, size_t *out_len);

/*
 * Strictly validate a CINDER_OP_LX_KFD_TOPOLOGY wire payload (framing, exact
 * byte length, path traversal/NUL/absolute-path rejection) and materialize it
 * into a fresh /tmp/cinder-sysfs-XXXXXX directory written into dir_out.
 * Returns 0 on success, or -1 with host errno set (leaving no temp directory).
 */
int  cinder_kfd_sysfs_materialize(const uint8_t *blob, size_t blob_len,
				  char *dir_out, size_t dir_cap,
				  uint32_t *gpu_id_out);

/* Recursively remove a /tmp/cinder-sysfs-* tree created by materialize. */
void cinder_kfd_sysfs_cleanup(const char *dir);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_KFD_SYSFS_H */
