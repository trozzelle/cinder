/*
 * Cinder Stage 1b.3 (Phase 3a.1): test_cinder_kfd_lx.c
 *
 * Live R9700 verification of the Linux KFD + DRM ioctl/mmap/sysfs path
 * over zero-SIP libmlg_drm.dylib + cinderd:
 *   1. cinder_mlg_materialize_kfd_sysfs() -> verify live topology & ip_discovery
 *   2. /dev/dri/renderD128 + /dev/kfd open, GET_VERSION, ACQUIRE_VM,
 *      GET_PROCESS_APERTURES_NEW
 *   3. Aligned PROT_NONE reservation + AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (GTT) +
 *      MAP_MEMORY_TO_GPU + placed MAP_FIXED cinder_mlg_mmap() (CPU VA == GPU VA)
 *      + superset cinder_mlg_munmap() teardown
 *   4. KFD_MMAP_TYPE_MMIO 16 KiB BAR5 HDP flush mmap (MAP_FIXED) + ARM64 trap
 *      write + posting read
 *   5. AMDKFD_IOC_CREATE_QUEUE for BOTH KFD_IOC_QUEUE_TYPE_COMPUTE_AQL and
 *      KFD_IOC_QUEUE_TYPE_SDMA; map BAR2 doorbell, submit AQL BARRIER_AND
 *      packet, ring doorbell through pipelined ARM64 trap, verify GPU MEC
 *      decrements completion_signal 1 -> 0
 *   6. SYNC_IOC_FILE_INFO via cinder_mlg_ioctl() on an exported sync_file fd
 */

#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <mlg_drm.h>
#include <cinder_mlg_ext.h>

#include <hsa/hsa.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>

#include <drm/drm.h>
#include <drm/amdgpu_drm.h>
#include <linux/kfd_ioctl.h>
#include <linux/sync_file.h>

#define KFD_MMAP_TYPE_MMIO (0ULL << 62)
#define KFD_MMAP_GPU_ID(id) (((uint64_t)(id) & 0xFFFFULL) << 46)

struct placed_bo {
	void    *res_base;
	size_t   res_len;
	void    *va;
	size_t   size;
	uint64_t handle;
	uint32_t gpu_id;
	bool     mapped_gpu;
};

static int read_small_file(const char *path, char *buf, size_t cap)
{
	int fd = open(path, O_RDONLY);
	if (fd < 0)
		return -1;
	ssize_t n = read(fd, buf, cap - 1);
	close(fd);
	if (n < 0)
		return -1;
	buf[n] = '\0';
	return (int)n;
}

static int alloc_placed_gtt(int kfd_fd, int render_fd, uint32_t gpu_id,
			    size_t size, size_t align, uint32_t extra_flags,
			    struct placed_bo *out)
{
	memset(out, 0, sizeof(*out));
	const size_t page = (size_t)getpagesize();
	if (align < page)
		align = page;
	size = (size + page - 1) & ~(page - 1);
	size_t res_len = size + align - page;

	void *res = cinder_mlg_mmap(NULL, res_len, PROT_NONE,
				    MAP_PRIVATE | MAP_ANON, -1, 0);
	if (res == MAP_FAILED) {
		perror("PROT_NONE reservation");
		return -1;
	}
	uintptr_t aligned = ((uintptr_t)res + align - 1) & ~(align - 1);

	struct kfd_ioctl_alloc_memory_of_gpu_args al = {
		.va_addr = (uint64_t)aligned,
		.size    = (uint64_t)size,
		.gpu_id  = gpu_id,
		.flags   = KFD_IOC_ALLOC_MEM_FLAGS_GTT |
			   KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
			   KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
			   KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
			   KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
			   KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED |
			   extra_flags,
	};
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &al) != 0) {
		perror("AMDKFD_IOC_ALLOC_MEMORY_OF_GPU");
		(void)cinder_mlg_munmap(res, res_len);
		return -1;
	}

	void *m = cinder_mlg_mmap((void *)aligned, size, PROT_READ | PROT_WRITE,
				  MAP_SHARED | MAP_FIXED, render_fd,
				  (off_t)al.mmap_offset);
	if (m == MAP_FAILED || m != (void *)aligned) {
		perror("cinder_mlg_mmap(MAP_FIXED)");
		struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = al.handle };
		(void)cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
		(void)cinder_mlg_munmap(res, res_len);
		return -1;
	}

	struct kfd_ioctl_map_memory_to_gpu_args mp = {
		.handle = al.handle,
		.device_ids_array_ptr = (uintptr_t)&gpu_id,
		.n_devices = 1,
	};
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &mp) != 0 ||
	    mp.n_success != 1) {
		perror("AMDKFD_IOC_MAP_MEMORY_TO_GPU");
		(void)cinder_mlg_munmap(res, res_len);
		struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = al.handle };
		(void)cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
		return -1;
	}

	out->res_base   = res;
	out->res_len    = res_len;
	out->va         = (void *)aligned;
	out->size       = size;
	out->handle     = al.handle;
	out->gpu_id     = gpu_id;
	out->mapped_gpu = true;
	memset(out->va, 0, size);
	return 0;
}

static void free_placed_gtt(int kfd_fd, struct placed_bo *bo)
{
	if (!bo->handle)
		return;
	if (bo->mapped_gpu) {
		uint32_t gid = bo->gpu_id;
		struct kfd_ioctl_unmap_memory_from_gpu_args um = {
			.handle = bo->handle,
			.device_ids_array_ptr = (uintptr_t)&gid,
			.n_devices = 1,
		};
		(void)cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &um);
	}
	/* Intentionally unmap the full superset PROT_NONE reservation to verify
	 * cinder_mlg_munmap() detaches the contained MAP_FIXED handle cleanly. */
	if (bo->res_base)
		(void)cinder_mlg_munmap(bo->res_base, bo->res_len);
	struct kfd_ioctl_free_memory_of_gpu_args fr = { .handle = bo->handle };
	(void)cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
	memset(bo, 0, sizeof(*bo));
}

static uint64_t parse_prop_u64(const char *props, const char *key)
{
	char pat[64];
	snprintf(pat, sizeof(pat), "%s ", key);
	const char *p = strstr(props, pat);
	if (!p)
		return 0;
	return strtoull(p + strlen(pat), NULL, 10);
}

int main(void)
{
	printf("=== Cinder Phase 3a.1 KFD/LX Live Test ===\n");

	/* 1. Materialize & inspect live KFD sysfs tree */
	char sysfs_dir[256] = {0};
	uint32_t gpu_id = 0;
	if (cinder_mlg_materialize_kfd_sysfs(sysfs_dir, sizeof(sysfs_dir), &gpu_id) != 0) {
		perror("[FAIL] cinder_mlg_materialize_kfd_sysfs");
		return 1;
	}
	printf("[PASS] 1. KFD sysfs materialized at %s (gpu_id=%u)\n", sysfs_dir, gpu_id);

	char path[512], props_buf[4096], buf[256];
	snprintf(path, sizeof(path), "%s/class/kfd/kfd/topology/nodes/1/properties", sysfs_dir);
	if (read_small_file(path, props_buf, sizeof(props_buf)) <= 0 ||
	    !strstr(props_buf, "gfx_target_version 120001") ||
	    !strstr(props_buf, "drm_render_minor 128")) {
		fprintf(stderr, "[FAIL] unexpected nodes/1/properties:\n%s\n", props_buf);
		cinder_mlg_cleanup_kfd_sysfs(sysfs_dir);
		return 1;
	}
	uint32_t cwsr_size = (uint32_t)parse_prop_u64(props_buf, "cwsr_size");
	uint32_t ctl_stack_size = (uint32_t)parse_prop_u64(props_buf, "ctl_stack_size");
	uint32_t eop_size = (uint32_t)parse_prop_u64(props_buf, "eop_buffer_size");
	uint32_t debug_size = (uint32_t)parse_prop_u64(props_buf, "debug_memory_size");
	uint32_t num_xcc = (uint32_t)parse_prop_u64(props_buf, "num_xcc");
	if (num_xcc == 0) num_xcc = 1;
	snprintf(path, sizeof(path), "%s/dev/char/226:128/device/ip_discovery/die/0/11/0/major", sysfs_dir);
	if (read_small_file(path, buf, sizeof(buf)) <= 0 || atoi(buf) != 12) {
		fprintf(stderr, "[FAIL] unexpected GC ip_discovery major: '%s'\n", buf);
		cinder_mlg_cleanup_kfd_sysfs(sysfs_dir);
		return 1;
	}
	snprintf(path, sizeof(path), "%s/dev/char/226:128/device/ip_discovery/die/0/42/0/major", sysfs_dir);
	if (read_small_file(path, buf, sizeof(buf)) <= 0 || atoi(buf) < 7) {
		fprintf(stderr, "[FAIL] unexpected SDMA0 ip_discovery major: '%s'\n", buf);
		cinder_mlg_cleanup_kfd_sysfs(sysfs_dir);
		return 1;
	}
	cinder_mlg_cleanup_kfd_sysfs(sysfs_dir);
	printf("[PASS] 1b. Verified gfx_target_version=120001, GC/SDMA0 IP, cwsr=%u ctl=%u eop=%u dbg=%u\n",
	       cwsr_size, ctl_stack_size, eop_size, debug_size);

	/* 2. Open renderD128 + /dev/kfd, ACQUIRE_VM, GET_PROCESS_APERTURES_NEW */
	int render_fd = mlg_open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (render_fd < 0) {
		perror("[FAIL] mlg_open renderD128");
		return 1;
	}
	int kfd_fd = mlg_open("/dev/kfd", O_RDWR | O_CLOEXEC);
	if (kfd_fd < 0) {
		perror("[FAIL] mlg_open /dev/kfd");
		mlg_close(render_fd);
		return 1;
	}

	struct kfd_ioctl_get_version_args ver = {0};
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, &ver) != 0) {
		perror("[FAIL] AMDKFD_IOC_GET_VERSION");
		return 1;
	}
	struct kfd_ioctl_acquire_vm_args avm = {
		.drm_fd = (uint32_t)render_fd,
		.gpu_id = gpu_id,
	};
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, &avm) != 0) {
		perror("[FAIL] AMDKFD_IOC_ACQUIRE_VM");
		return 1;
	}
	struct kfd_process_device_apertures ap[4];
	memset(ap, 0, sizeof(ap));
	struct kfd_ioctl_get_process_apertures_new_args gap = {
		.kfd_process_device_apertures_ptr = 0,
		.num_of_nodes = 0,
	};
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &gap) != 0 ||
	    gap.num_of_nodes < 1 || gap.num_of_nodes > 4) {
		perror("[FAIL] AMDKFD_IOC_GET_PROCESS_APERTURES_NEW (count)");
		return 1;
	}
	gap.kfd_process_device_apertures_ptr = (uintptr_t)ap;
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &gap) != 0 ||
	    gap.num_of_nodes < 1) {
		perror("[FAIL] AMDKFD_IOC_GET_PROCESS_APERTURES_NEW");
		return 1;
	}
	printf("[PASS] 2. KFD v%u.%u, ACQUIRE_VM OK, gpuvm=[0x%llx..0x%llx] (nodes=%u)\n",
	       ver.major_version, ver.minor_version,
	       (unsigned long long)ap[0].gpuvm_base,
	       (unsigned long long)ap[0].gpuvm_limit,
	       gap.num_of_nodes);

	/* 3. Placed GTT BO via MAP_FIXED + superset reservation teardown */
	struct placed_bo test_bo;
	if (alloc_placed_gtt(kfd_fd, render_fd, gpu_id, 65536, 65536, 0, &test_bo) != 0) {
		fprintf(stderr, "[FAIL] 3. alloc_placed_gtt\n");
		return 1;
	}
	volatile uint64_t *p = (volatile uint64_t *)test_bo.va;
	p[0] = 0xC1D34CAFEBABE001ULL;
	p[8191] = 0xDEADBEEF12345678ULL;
	if (p[0] != 0xC1D34CAFEBABE001ULL || p[8191] != 0xDEADBEEF12345678ULL) {
		fprintf(stderr, "[FAIL] 3. placed GTT readback mismatch\n");
		return 1;
	}
	printf("[PASS] 3. Placed MAP_FIXED GTT BO @ %p (res_base=%p, len=%zu) R/W OK\n",
	       test_bo.va, test_bo.res_base, test_bo.res_len);
	free_placed_gtt(kfd_fd, &test_bo);

	/* 4. KFD_MMAP_TYPE_MMIO 16 KiB BAR5 HDP flush mmap (MAP_FIXED) */
	const size_t page = (size_t)getpagesize();
	void *hdp_res = cinder_mlg_mmap(NULL, page, PROT_NONE,
					MAP_PRIVATE | MAP_ANON, -1, 0);
	if (hdp_res == MAP_FAILED) {
		perror("[FAIL] 4. hdp PROT_NONE");
		return 1;
	}
	uint64_t hdp_off = KFD_MMAP_TYPE_MMIO | KFD_MMAP_GPU_ID(gpu_id);
	void *hdp_map = cinder_mlg_mmap(hdp_res, page, PROT_READ | PROT_WRITE,
					MAP_SHARED | MAP_FIXED, kfd_fd, (off_t)hdp_off);
	if (hdp_map == MAP_FAILED || hdp_map != hdp_res) {
		perror("[FAIL] 4. KFD_MMAP_TYPE_MMIO MAP_FIXED");
		return 1;
	}
	volatile uint32_t *hdp_reg = (volatile uint32_t *)hdp_map;
	__atomic_store_n(hdp_reg, 1u, __ATOMIC_RELAXED);
	uint32_t hdp_post = __atomic_load_n(hdp_reg, __ATOMIC_RELAXED);
	if (cinder_mlg_munmap(hdp_res, page) != 0) {
		perror("[FAIL] 4. hdp munmap");
		return 1;
	}
	printf("[PASS] 4. BAR5 HDP MMIO MAP_FIXED @ %p write(1)+read=0x%x OK\n",
	       hdp_map, hdp_post);

	/* 5. Create AQL compute queue + SDMA user queue, submit AQL BARRIER_AND */
	struct placed_bo ring_bo, ptrs_bo, sdma_ptrs_bo, eop_bo, cwsr_bo, sig_bo, sdma_ring_bo;
	const size_t ring_sz = 65536;
	const size_t eop_alloc_sz = eop_size > page ? eop_size : page;
	const size_t cwsr_alloc_sz = ((size_t)(cwsr_size + debug_size) * num_xcc + page - 1) & ~(page - 1);
	if (alloc_placed_gtt(kfd_fd, render_fd, gpu_id, ring_sz, 65536,
			     KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, &ring_bo) != 0 ||
	    alloc_placed_gtt(kfd_fd, render_fd, gpu_id, page, page, 0, &ptrs_bo) != 0 ||
	    alloc_placed_gtt(kfd_fd, render_fd, gpu_id, page, page, 0, &sdma_ptrs_bo) != 0 ||
	    alloc_placed_gtt(kfd_fd, render_fd, gpu_id, eop_alloc_sz, page, 0, &eop_bo) != 0 ||
	    alloc_placed_gtt(kfd_fd, render_fd, gpu_id, cwsr_alloc_sz ? cwsr_alloc_sz : page, page, 0, &cwsr_bo) != 0 ||
	    alloc_placed_gtt(kfd_fd, render_fd, gpu_id, page, page, 0, &sig_bo) != 0 ||
	    alloc_placed_gtt(kfd_fd, render_fd, gpu_id, page, page,
			     KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, &sdma_ring_bo) != 0) {
		fprintf(stderr, "[FAIL] 5. queue buffer allocation\n");
		return 1;
	}

	uint8_t *ptrs = (uint8_t *)ptrs_bo.va;
	const uint32_t ring_packets = (uint32_t)(ring_sz / 64u);
	amd_queue_t *qabi = (amd_queue_t *)ptrs;
	memset(qabi, 0, sizeof(*qabi));
	qabi->hsa_queue.type = HSA_QUEUE_TYPE_SINGLE;
	qabi->hsa_queue.features = HSA_QUEUE_FEATURE_KERNEL_DISPATCH;
	qabi->hsa_queue.base_address = ring_bo.va;
	qabi->hsa_queue.size = ring_packets;
	qabi->hsa_queue.id = 0;
	qabi->queue_properties = AMD_QUEUE_PROPERTIES_IS_PTR64;
	qabi->read_dispatch_id_field_base_byte_offset =
		(uint32_t)offsetof(amd_queue_t, read_dispatch_id);
	for (uint32_t i = 0; i < ring_packets; i++)
		*(uint16_t *)((uint8_t *)ring_bo.va + i * 64) = HSA_PACKET_TYPE_INVALID;

	volatile uint64_t *aql_rptr = &qabi->read_dispatch_id;
	volatile uint64_t *aql_wptr = &qabi->write_dispatch_id;
	volatile uint64_t *sdma_rptr = (volatile uint64_t *)((uint8_t *)sdma_ptrs_bo.va + 0);
	volatile uint64_t *sdma_wptr = (volatile uint64_t *)((uint8_t *)sdma_ptrs_bo.va + 64);

	struct kfd_ioctl_create_queue_args cq_aql = {
		.ring_base_address        = (uint64_t)(uintptr_t)ring_bo.va,
		.write_pointer_address    = (uint64_t)(uintptr_t)aql_wptr,
		.read_pointer_address     = (uint64_t)(uintptr_t)aql_rptr,
		.ring_size                = (uint32_t)ring_sz,
		.gpu_id                   = gpu_id,
		.queue_type               = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
		.queue_percentage         = KFD_MAX_QUEUE_PERCENTAGE,
		.queue_priority           = KFD_MAX_QUEUE_PRIORITY,
		.eop_buffer_address       = (uint64_t)(uintptr_t)eop_bo.va,
		.eop_buffer_size          = eop_size ? eop_size : (uint64_t)eop_bo.size,
		.ctx_save_restore_address = (uint64_t)(uintptr_t)cwsr_bo.va,
		.ctx_save_restore_size    = cwsr_size,
		.ctl_stack_size           = ctl_stack_size,
	};
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &cq_aql) != 0) {
		perror("[FAIL] 5a. AMDKFD_IOC_CREATE_QUEUE (COMPUTE_AQL)");
		return 1;
	}

	struct kfd_ioctl_create_queue_args cq_sdma = {
		.ring_base_address     = (uint64_t)(uintptr_t)sdma_ring_bo.va,
		.write_pointer_address = (uint64_t)(uintptr_t)sdma_wptr,
		.read_pointer_address  = (uint64_t)(uintptr_t)sdma_rptr,
		.ring_size             = (uint32_t)sdma_ring_bo.size,
		.gpu_id                = gpu_id,
		.queue_type            = KFD_IOC_QUEUE_TYPE_SDMA,
		.queue_percentage      = KFD_MAX_QUEUE_PERCENTAGE,
		.queue_priority        = KFD_MAX_QUEUE_PRIORITY,
	};
	if (cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_CREATE_QUEUE, &cq_sdma) != 0) {
		perror("[FAIL] 5b. AMDKFD_IOC_CREATE_QUEUE (SDMA)");
		return 1;
	}
	printf("[PASS] 5a. Created AQL queue id=%u (db=0x%llx) & SDMA queue id=%u (db=0x%llx)\n",
	       cq_aql.queue_id, (unsigned long long)cq_aql.doorbell_offset,
	       cq_sdma.queue_id, (unsigned long long)cq_sdma.doorbell_offset);

	/* Map BAR2 doorbell page and ring AQL queue with BARRIER_AND packet */
	const uint64_t page_mask = (uint64_t)page - 1;
	const uint64_t db_page_off = cq_aql.doorbell_offset & ~page_mask;
	const uint64_t db_in_page = cq_aql.doorbell_offset & page_mask;
	void *db_map = cinder_mlg_mmap(NULL, page, PROT_READ | PROT_WRITE,
				       MAP_SHARED, kfd_fd, (off_t)db_page_off);
	if (db_map == MAP_FAILED) {
		perror("[FAIL] 5c. doorbell mmap");
		return 1;
	}

	amd_signal_t *sig = (amd_signal_t *)sig_bo.va;
	memset(sig, 0, sizeof(*sig));
	sig->kind = AMD_SIGNAL_KIND_USER;
	__atomic_store_n(&sig->value, (int64_t)1, __ATOMIC_RELEASE);

	hsa_barrier_and_packet_t *pkt = (hsa_barrier_and_packet_t *)ring_bo.va;
	memset(pkt, 0, sizeof(*pkt));
	pkt->completion_signal.handle = (uint64_t)(uintptr_t)sig;
	__atomic_store_n(aql_wptr, (uint64_t)1, __ATOMIC_RELEASE);
	uint16_t hdr = (uint16_t)(HSA_PACKET_TYPE_BARRIER_AND |
		(1u << HSA_PACKET_HEADER_BARRIER) |
		(HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
		(HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
	__atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);

	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	volatile uint64_t *db_slot = (volatile uint64_t *)((uint8_t *)db_map + db_in_page);
	*db_slot = 0; /* Ring doorbell via pipelined ARM64 BAR2 trap (packet id 0) */

	int64_t val = 1;
	for (int iter = 0; iter < 500000; iter++) {
		val = __atomic_load_n(&sig->value, __ATOMIC_ACQUIRE);
		if (val == 0)
			break;
		if (iter > 1000)
			usleep(10);
	}
	clock_gettime(CLOCK_MONOTONIC, &t1);
	double us = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3;
	if (val != 0) {
		fprintf(stderr, "[FAIL] 5d. AQL BARRIER_AND timed out (sig=%lld, rptr=%llu)\n",
			(long long)val, (unsigned long long)*aql_rptr);
		return 1;
	}
	printf("[PASS] 5b. AQL BARRIER_AND completed via BAR2 doorbell trap in %.1f us (rptr=%llu)\n",
	       us, (unsigned long long)*aql_rptr);

	(void)cinder_mlg_munmap(db_map, page);
	struct kfd_ioctl_destroy_queue_args dq = { .queue_id = cq_sdma.queue_id };
	(void)cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &dq);
	dq.queue_id = cq_aql.queue_id;
	(void)cinder_mlg_ioctl(kfd_fd, AMDKFD_IOC_DESTROY_QUEUE, &dq);
	free_placed_gtt(kfd_fd, &sdma_ring_bo);
	free_placed_gtt(kfd_fd, &sdma_ptrs_bo);
	free_placed_gtt(kfd_fd, &sig_bo);
	free_placed_gtt(kfd_fd, &cwsr_bo);
	free_placed_gtt(kfd_fd, &eop_bo);
	free_placed_gtt(kfd_fd, &ptrs_bo);
	free_placed_gtt(kfd_fd, &ring_bo);

	/* 6. SYNC_IOC_FILE_INFO via cinder_mlg_ioctl on an exported sync_file fd */
	struct drm_syncobj_create sc = { .flags = DRM_SYNCOBJ_CREATE_SIGNALED };
	if (cinder_mlg_ioctl(render_fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) != 0) {
		perror("[FAIL] 6. DRM_IOCTL_SYNCOBJ_CREATE");
		return 1;
	}
	struct drm_syncobj_handle sh = {
		.handle = sc.handle,
		.flags  = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
		.fd     = -1,
	};
	if (cinder_mlg_ioctl(render_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &sh) != 0 || sh.fd < 0) {
		perror("[FAIL] 6. DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD");
		return 1;
	}
	struct sync_file_info sfi = {0};
	if (cinder_mlg_ioctl(sh.fd, SYNC_IOC_FILE_INFO, &sfi) != 0 || sfi.status != 1) {
		fprintf(stderr, "[FAIL] 6. SYNC_IOC_FILE_INFO (errno=%d, status=%d)\n",
			errno, sfi.status);
		return 1;
	}
	(void)mlg_close(sh.fd);
	struct drm_syncobj_destroy sd = { .handle = sc.handle };
	(void)cinder_mlg_ioctl(render_fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
	printf("[PASS] 6. SYNC_IOC_FILE_INFO signaled check OK (status=%d, fences=%u)\n",
	       sfi.status, sfi.num_fences);

	(void)mlg_close(kfd_fd);
	(void)mlg_close(render_fd);
	printf("=== ALL PHASE 3a.1 KFD/LX TESTS PASSED ===\n");
	return 0;
}
