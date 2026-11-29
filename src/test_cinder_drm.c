/*
 * Cinder Stage 1b.1: test_cinder_drm.c
 *
 * End-to-end live R9700 verification of cinderd + mlg_transport_cinder +
 * libmlg_drm.dylib + libdrm_mlg.dylib (with SIP enabled):
 *   1. PCI identity, drmGetDevices2, drmFileStat, drmGetVersion, DRM_CAP_*
 *   2. Syncobjs (create, wait, handle<->fd, export sync_file, sync_merge)
 *   3. amdgpu_device_initialize, marketing name, AMDGPU_INFO dev/memory info
 *   4. Zero-copy 8 MiB GTT BO mmap + verify + unmap
 *   5. Live GPU compute ring PM4 CS submission (PKT3_WRITE_DATA -> GTT BO)
 *      via DRM_IOCTL_AMDGPU_{CTX,GEM_VA,BO_LIST,CS} + syncobj wait + readback
 *   6. Concurrent multi-threaded ioctl + syncobj wait stress
 *   7. Multi-client crash isolation (SIGKILL a child holding 16 MiB GTT +
 *      16 MiB VRAM BOs, verify cinderd survives and parent still executes CS)
 *   8. /dev/kfd open/close via mlg_open (proves dual render+KFD Linux-file surface)
 */

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <amdgpu.h>
#include <amdgpu_drm.h>
#include <drm.h>
#include <libsync.h>
#include <mlg_drm.h>
#include <xf86drm.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s (errno=%d %s)\n", \
			__FILE__, __LINE__, #cond, errno, strerror(errno)); \
		exit(1); \
	} \
} while (0)

/* PM4 Type-3 packets for GFX12 compute ring */
#define PKT3(op, count) ((3u << 30) | (((op) & 0xffu) << 8) | (((count) & 0x3fffu) << 16))
#define PKT3_NOP        0x10u
#define PKT3_WRITE_DATA 0x37u

static int64_t deadline_ns(unsigned int ms)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec + (int64_t)ms * 1000000LL;
}

static void run_pm4_write_test(int fd, amdgpu_device_handle adev, uint32_t magic0, uint32_t magic1)
{
	int dfd = amdgpu_device_get_fd(adev);
	CHECK(dfd >= 0);

	union drm_amdgpu_ctx ctx_arg = { .in = { .op = AMDGPU_CTX_OP_ALLOC_CTX } };
	CHECK(drmCommandWriteRead(dfd, DRM_AMDGPU_CTX, &ctx_arg, sizeof(ctx_arg)) == 0);
	uint32_t ctx_id = ctx_arg.out.alloc.ctx_id;

	/* Allocate GTT IB + GTT output BO (zero-copy MAP_SHARED DART slab) */
	const uint64_t bo_sz = 64ULL << 10;
	struct amdgpu_bo_alloc_request req = {
		.alloc_size     = bo_sz,
		.phys_alignment = 16384,
		.preferred_heap = AMDGPU_GEM_DOMAIN_GTT,
		.flags          = AMDGPU_GEM_CREATE_CPU_GTT_USWC,
	};
	amdgpu_bo_handle ib_bo = NULL, out_bo = NULL;
	CHECK(amdgpu_bo_alloc(adev, &req, &ib_bo) == 0);
	CHECK(amdgpu_bo_alloc(adev, &req, &out_bo) == 0);

	uint64_t ib_va = 0, out_va = 0;
	amdgpu_va_handle ib_vah = NULL, out_vah = NULL;
	CHECK(amdgpu_va_range_alloc(adev, amdgpu_gpu_va_range_general, bo_sz, 65536, 0,
				    &ib_va, &ib_vah, 0) == 0);
	CHECK(amdgpu_va_range_alloc(adev, amdgpu_gpu_va_range_general, bo_sz, 65536, 0,
				    &out_va, &out_vah, 0) == 0);

	struct drm_amdgpu_gem_va va_op = {
		.handle     = amdgpu_bo_get_handle(ib_bo),
		.operation  = AMDGPU_VA_OP_MAP,
		.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE |
			      AMDGPU_VM_PAGE_EXECUTABLE,
		.va_address = ib_va,
		.map_size   = bo_sz,
	};
	CHECK(drmCommandWrite(dfd, DRM_AMDGPU_GEM_VA, &va_op, sizeof(va_op)) == 0);

	va_op.handle     = amdgpu_bo_get_handle(out_bo);
	va_op.flags      = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE;
	va_op.va_address = out_va;
	CHECK(drmCommandWrite(dfd, DRM_AMDGPU_GEM_VA, &va_op, sizeof(va_op)) == 0);

	void *ib_ptr = NULL, *out_ptr = NULL;
	CHECK(amdgpu_bo_cpu_map(ib_bo, &ib_ptr) == 0);
	CHECK(amdgpu_bo_cpu_map(out_bo, &out_ptr) == 0);

	volatile uint32_t *out_dw = (volatile uint32_t *)out_ptr;
	out_dw[0] = 0xDEADBEEFu;
	out_dw[1] = 0xCAFEBABEu;

	/* Emit PKT3_WRITE_DATA (dst_sel=5 memory, wr_confirm=1) to out_va */
	uint32_t *ib = (uint32_t *)ib_ptr;
	uint32_t ndw = 0;
	ib[ndw++] = PKT3(PKT3_WRITE_DATA, 4);
	ib[ndw++] = (5u << 8) | (1u << 20); /* dst_sel=5 (TC_L2), wr_confirm=1 */
	ib[ndw++] = (uint32_t)(out_va & 0xFFFFFFFFu);
	ib[ndw++] = (uint32_t)(out_va >> 32);
	ib[ndw++] = magic0;
	ib[ndw++] = magic1;
	while (ndw & 7u)
		ib[ndw++] = PKT3(PKT3_NOP, 0x3fffu);

	struct drm_amdgpu_bo_list_entry entries[2] = {
		{ .bo_handle = amdgpu_bo_get_handle(ib_bo),  .bo_priority = 0 },
		{ .bo_handle = amdgpu_bo_get_handle(out_bo), .bo_priority = 0 },
	};
	union drm_amdgpu_bo_list bl = {
		.in = {
			.operation       = AMDGPU_BO_LIST_OP_CREATE,
			.bo_number       = 2,
			.bo_info_size    = sizeof(entries[0]),
			.bo_info_ptr     = (uint64_t)(uintptr_t)entries,
		},
	};
	CHECK(drmCommandWriteRead(dfd, DRM_AMDGPU_BO_LIST, &bl, sizeof(bl)) == 0);
	uint32_t bl_handle = bl.out.list_handle;

	uint32_t syncobj = 0;
	CHECK(drmSyncobjCreate(fd, 0, &syncobj) == 0);

	struct drm_amdgpu_cs_chunk_ib ib_chunk = {
		.va_start    = ib_va,
		.ib_bytes    = ndw * 4u,
		.ip_type     = AMDGPU_HW_IP_COMPUTE,
		.ip_instance = 0,
		.ring        = 0,
	};
	struct drm_amdgpu_cs_chunk_sem out_sem = { .handle = syncobj };
	struct drm_amdgpu_cs_chunk chunks[2] = {
		{
			.chunk_id   = AMDGPU_CHUNK_ID_IB,
			.length_dw  = sizeof(ib_chunk) / 4u,
			.chunk_data = (uint64_t)(uintptr_t)&ib_chunk,
		},
		{
			.chunk_id   = AMDGPU_CHUNK_ID_SYNCOBJ_OUT,
			.length_dw  = sizeof(out_sem) / 4u,
			.chunk_data = (uint64_t)(uintptr_t)&out_sem,
		},
	};
	uint64_t chunk_ptrs[2] = {
		(uint64_t)(uintptr_t)&chunks[0],
		(uint64_t)(uintptr_t)&chunks[1],
	};

	union drm_amdgpu_cs cs = {
		.in = {
			.ctx_id      = ctx_id,
			.bo_list_handle = bl_handle,
			.num_chunks  = 2,
			.chunks      = (uint64_t)(uintptr_t)chunk_ptrs,
		},
	};

	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	CHECK(drmCommandWriteRead(dfd, DRM_AMDGPU_CS, &cs, sizeof(cs)) == 0);
	uint64_t seq_no = cs.out.handle;
	CHECK(drmSyncobjWait(fd, &syncobj, 1, deadline_ns(5000),
			     DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL) == 0);
	clock_gettime(CLOCK_MONOTONIC, &t1);

	double us = ((double)(t1.tv_sec - t0.tv_sec) * 1e6) +
		    ((double)(t1.tv_nsec - t0.tv_nsec) * 1e-3);

	CHECK(out_dw[0] == magic0);
	CHECK(out_dw[1] == magic1);
	fprintf(stderr,
		"  [PASS] Live R9700 compute PM4 WRITE_DATA -> zero-copy GTT BO: 0x%08x 0x%08x (seq=%llu, %.1f us)\n",
		out_dw[0], out_dw[1], (unsigned long long)seq_no, us);

	CHECK(drmSyncobjDestroy(fd, syncobj) == 0);
	memset(&bl, 0, sizeof(bl));
	bl.in.operation   = AMDGPU_BO_LIST_OP_DESTROY;
	bl.in.list_handle = bl_handle;
	CHECK(drmCommandWriteRead(dfd, DRM_AMDGPU_BO_LIST, &bl, sizeof(bl)) == 0);

	CHECK(amdgpu_bo_cpu_unmap(out_bo) == 0);
	CHECK(amdgpu_bo_cpu_unmap(ib_bo) == 0);

	va_op.operation  = AMDGPU_VA_OP_UNMAP;
	va_op.flags      = 0;
	va_op.handle     = amdgpu_bo_get_handle(out_bo);
	va_op.va_address = out_va;
	CHECK(drmCommandWrite(dfd, DRM_AMDGPU_GEM_VA, &va_op, sizeof(va_op)) == 0);
	va_op.handle     = amdgpu_bo_get_handle(ib_bo);
	va_op.va_address = ib_va;
	CHECK(drmCommandWrite(dfd, DRM_AMDGPU_GEM_VA, &va_op, sizeof(va_op)) == 0);

	CHECK(amdgpu_va_range_free(out_vah) == 0);
	CHECK(amdgpu_va_range_free(ib_vah) == 0);
	CHECK(amdgpu_bo_free(out_bo) == 0);
	CHECK(amdgpu_bo_free(ib_bo) == 0);

	memset(&ctx_arg, 0, sizeof(ctx_arg));
	ctx_arg.in.op     = AMDGPU_CTX_OP_FREE_CTX;
	ctx_arg.in.ctx_id = ctx_id;
	CHECK(drmCommandWriteRead(dfd, DRM_AMDGPU_CTX, &ctx_arg, sizeof(ctx_arg)) == 0);
}

struct mt_arg {
	int fd;
	int tid;
};

static void *mt_worker(void *v)
{
	struct mt_arg *a = (struct mt_arg *)v;
	for (int i = 0; i < 32; i++) {
		uint32_t s = 0;
		CHECK(drmSyncobjCreate(a->fd, DRM_SYNCOBJ_CREATE_SIGNALED, &s) == 0);
		CHECK(drmSyncobjWait(a->fd, &s, 1, deadline_ns(2000),
				     DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL) == 0);
		CHECK(drmSyncobjDestroy(a->fd, s) == 0);
	}
	return NULL;
}

static void run_crash_victim_child(void)
{
	int fd = drmFileOpen("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
	if (fd < 0)
		_exit(10);
	uint32_t maj = 0, min = 0;
	amdgpu_device_handle adev = NULL;
	if (amdgpu_device_initialize(fd, &maj, &min, &adev) != 0)
		_exit(11);

	struct amdgpu_bo_alloc_request gtt_req = {
		.alloc_size     = 16ULL << 20,
		.phys_alignment = 16384,
		.preferred_heap = AMDGPU_GEM_DOMAIN_GTT,
	};
	struct amdgpu_bo_alloc_request vram_req = {
		.alloc_size     = 16ULL << 20,
		.phys_alignment = 65536,
		.preferred_heap = AMDGPU_GEM_DOMAIN_VRAM,
		.flags          = AMDGPU_GEM_CREATE_NO_CPU_ACCESS,
	};
	amdgpu_bo_handle gtt_bo = NULL, vram_bo = NULL;
	if (amdgpu_bo_alloc(adev, &gtt_req, &gtt_bo) != 0)
		_exit(12);
	if (amdgpu_bo_alloc(adev, &vram_req, &vram_bo) != 0)
		_exit(13);
	void *p = NULL;
	if (amdgpu_bo_cpu_map(gtt_bo, &p) != 0)
		_exit(14);
	memset(p, 0xA5, 65536);

	/* Signal parent we're holding resources, then wait to be SIGKILLed */
	raise(SIGSTOP);
	for (;;)
		pause();
}

int main(int argc, char **argv)
{
	if (argc == 2 && strcmp(argv[1], "--crash-victim") == 0)
		run_crash_victim_child();

	fprintf(stderr, "=== Cinder Stage 1b.1 Live DRM/libdrm_mlg Suite ===\n");

	/* 1. Device discovery & PCI identity */
	drmDevicePtr devices[4] = {0};
	int ndev = drmGetDevices2(0, devices, 4);
	CHECK(ndev == 1);
	drmDevicePtr dev = devices[0];
	CHECK(dev->bustype == DRM_BUS_PCI);
	CHECK(dev->deviceinfo.pci->vendor_id == 0x1002);
	CHECK(dev->deviceinfo.pci->device_id == 0x7551);
	CHECK(dev->deviceinfo.pci->revision_id == 0xc0);
	CHECK(strcmp(dev->nodes[DRM_NODE_RENDER], "/dev/dri/renderD128") == 0);
	fprintf(stderr, "  [PASS] drmGetDevices2: PCI %04x:%04x rev 0x%02x (%s)\n",
		dev->deviceinfo.pci->vendor_id, dev->deviceinfo.pci->device_id,
		dev->deviceinfo.pci->revision_id, dev->nodes[DRM_NODE_RENDER]);

	struct stat st = {0};
	CHECK(drmFileStat(dev->nodes[DRM_NODE_RENDER], &st) == 0 && S_ISCHR(st.st_mode));

	int fd = drmFileOpen(dev->nodes[DRM_NODE_RENDER], O_RDWR | O_CLOEXEC);
	CHECK(fd >= 0);
	CHECK(drmGetNodeTypeFromFd(fd) == DRM_NODE_RENDER);

	drmVersionPtr ver = drmGetVersion(fd);
	CHECK(ver && strcmp(ver->name, "amdgpu") == 0 && ver->version_major == 3);
	fprintf(stderr, "  [PASS] drmGetVersion: %s %d.%d.%d\n",
		ver->name, ver->version_major, ver->version_minor, ver->version_patchlevel);
	drmFreeVersion(ver);

	uint64_t cap = 0;
	CHECK(drmGetCap(fd, DRM_CAP_SYNCOBJ_TIMELINE, &cap) == 0 && cap == 1);

	/* 2. Syncobjs & libsync */
	uint32_t sa = 0, sb = 0, sc = 0;
	CHECK(drmSyncobjCreate(fd, DRM_SYNCOBJ_CREATE_SIGNALED, &sa) == 0);
	CHECK(drmSyncobjCreate(fd, DRM_SYNCOBJ_CREATE_SIGNALED, &sb) == 0);
	CHECK(drmSyncobjWait(fd, &sa, 1, 0, DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL) == 0);
	int obj_fd = -1;
	CHECK(drmSyncobjHandleToFD(fd, sa, &obj_fd) == 0 && obj_fd >= 0);
	CHECK(drmSyncobjFDToHandle(fd, obj_fd, &sc) == 0 && sc != sa);
	close(obj_fd);
	int sf_a = -1, sf_b = -1;
	CHECK(drmSyncobjExportSyncFile(fd, sa, &sf_a) == 0 && sync_wait(sf_a, 1000) == 0);
	CHECK(drmSyncobjExportSyncFile(fd, sb, &sf_b) == 0);
	int merged = sync_merge("cinder-merge", sf_a, sf_b);
	CHECK(merged >= 0 && sync_wait(merged, 1000) == 0);
	close(merged);
	close(sf_a);
	close(sf_b);
	CHECK(drmSyncobjDestroy(fd, sa) == 0);
	CHECK(drmSyncobjDestroy(fd, sb) == 0);
	CHECK(drmSyncobjDestroy(fd, sc) == 0);
	fprintf(stderr, "  [PASS] Syncobj + sync_file export/merge/wait\n");

	/* 3. amdgpu_device_initialize & AMDGPU_INFO */
	uint32_t major = 0, minor = 0;
	amdgpu_device_handle adev = NULL;
	CHECK(amdgpu_device_initialize(fd, &major, &minor, &adev) == 0);
	const char *marketing = amdgpu_get_marketing_name(adev);
	CHECK(marketing && strlen(marketing) > 0);

	struct drm_amdgpu_info_device dev_info = {0};
	struct drm_amdgpu_info info_req = {
		.return_pointer = (uint64_t)(uintptr_t)&dev_info,
		.return_size    = sizeof(dev_info),
		.query          = AMDGPU_INFO_DEV_INFO,
	};
	CHECK(drmCommandWrite(amdgpu_device_get_fd(adev), DRM_AMDGPU_INFO,
			      &info_req, sizeof(info_req)) == 0);

	struct drm_amdgpu_memory_info mem_info = {0};
	info_req.return_pointer = (uint64_t)(uintptr_t)&mem_info;
	info_req.return_size    = sizeof(mem_info);
	info_req.query          = AMDGPU_INFO_MEMORY;
	CHECK(drmCommandWrite(amdgpu_device_get_fd(adev), DRM_AMDGPU_INFO,
			      &info_req, sizeof(info_req)) == 0);

	fprintf(stderr, "  [PASS] amdgpu_device_initialize: \"%s\" CU=%u VRAM=%llu MiB GTT=%llu MiB\n",
		marketing, dev_info.cu_active_number,
		(unsigned long long)(mem_info.vram.total_heap_size >> 20),
		(unsigned long long)(mem_info.gtt.total_heap_size >> 20));
	CHECK(dev_info.cu_active_number == 64);

	/* 4. Large (8 MiB) zero-copy GTT BO alloc + mmap + write/verify + unmap */
	{
		const uint64_t big_sz = 8ULL << 20;
		struct amdgpu_bo_alloc_request req = {
			.alloc_size     = big_sz,
			.phys_alignment = 16384,
			.preferred_heap = AMDGPU_GEM_DOMAIN_GTT,
		};
		amdgpu_bo_handle bo = NULL;
		void *ptr = NULL;
		CHECK(amdgpu_bo_alloc(adev, &req, &bo) == 0);
		CHECK(amdgpu_bo_cpu_map(bo, &ptr) == 0 && ptr != NULL);
		uint64_t *q = (uint64_t *)ptr;
		for (size_t i = 0; i < (big_sz / sizeof(uint64_t)); i += 2048)
			q[i] = 0x51D3000000000000ULL | i;
		for (size_t i = 0; i < (big_sz / sizeof(uint64_t)); i += 2048)
			CHECK(q[i] == (0x51D3000000000000ULL | i));
		CHECK(amdgpu_bo_cpu_unmap(bo) == 0);
		CHECK(amdgpu_bo_free(bo) == 0);
		fprintf(stderr, "  [PASS] 8 MiB zero-copy GTT BO mmap/verify/unmap\n");
	}

	/* 5. Live R9700 compute PM4 CS submission */
	run_pm4_write_test(fd, adev, 0xC1D30001u, 0xCAFEBABEu);

	/* 6. Multi-threaded multiplexed RPC stress */
	{
		pthread_t th[4];
		struct mt_arg args[4];
		for (int i = 0; i < 4; i++) {
			args[i].fd = fd;
			args[i].tid = i;
			CHECK(pthread_create(&th[i], NULL, mt_worker, &args[i]) == 0);
		}
		for (int i = 0; i < 4; i++)
			CHECK(pthread_join(th[i], NULL) == 0);
		fprintf(stderr, "  [PASS] 4-thread concurrent multiplexed RPC (128 syncobj cycles)\n");
	}

	/* 7. Multi-client crash isolation (exec fresh child -> SIGKILL -> parent continues) */
	{
		pid_t pid = fork();
		CHECK(pid >= 0);
		if (pid == 0) {
			execl(argv[0], argv[0], "--crash-victim", NULL);
			_exit(99);
		}
		int status = 0;
		CHECK(waitpid(pid, &status, WUNTRACED) == pid && WIFSTOPPED(status));
		CHECK(kill(pid, SIGKILL) == 0);
		CHECK(waitpid(pid, &status, 0) == pid && WIFSIGNALED(status));
		/* Give cinderd a moment to complete rt_lx_client_destroy, then submit CS */
		usleep(200000);
		run_pm4_write_test(fd, adev, 0xC1D30002u, 0x12345678u);
		fprintf(stderr, "  [PASS] Multi-client crash isolation (SIGKILL victim, parent CS unaffected)\n");
	}

	/* 8. /dev/kfd open via mlg_open (proves dual render+KFD Linux-file surface for libamdf) */
	{
		int kfd = mlg_open("/dev/kfd", O_RDWR | O_CLOEXEC);
		CHECK(kfd >= 0);
		CHECK(mlg_close(kfd) == 0);
		fprintf(stderr, "  [PASS] /dev/kfd open/close via mlg_open (ready for libamdf)\n");
	}

	CHECK(amdgpu_device_deinitialize(adev) == 0);
	close(fd);
	drmFreeDevices(devices, ndev);

	fprintf(stderr, "=== ALL STAGE 1b.1 TESTS PASSED ===\n");
	return 0;
}
