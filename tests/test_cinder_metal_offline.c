/*
 * Cinder Stage 2a: test_cinder_metal_offline.c
 *
 * Pure-C11 offline test suite for libcinder_metal.dylib exercising Apple
 * Silicon Metal zero-copy wrapping over shm_open + MAP_SHARED slabs,
 * argument validation, 2-VMA rejection (-EXDEV) + staged fallback, forced
 * staged baseline, ring attachment + -EBUSY guard, and strict reverse
 * teardown order.
 */

#include "cinder_metal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(cond)                                                             \
	do {                                                                    \
		if (!(cond)) {                                                  \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, \
				#cond);                                         \
			return 1;                                               \
		}                                                               \
	} while (0)

static const char *k_affine_msl =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"kernel void affine_u32(device uint *buf [[buffer(0)]],\n"
	"                       constant uint &bias [[buffer(1)]],\n"
	"                       uint id [[thread_position_in_grid]]) {\n"
	"    buf[id] = buf[id] * 3u + bias;\n"
	"}\n";

static unsigned g_shm_seq = 0;

/*
 * Allocate a single-VMA MAP_SHARED region backed by an immediately-unlinked
 * POSIX shm_open fd (mirrors cinderd's DART GTT slab mapping).
 */
static void *alloc_shm_slab(size_t size)
{
	char name[32];
	snprintf(name, sizeof(name), "/cm_t_%d_%u", (int)getpid(), ++g_shm_seq);

	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return MAP_FAILED;
	/* Unlink immediately so zero /dev/shm artifacts can ever linger. */
	(void)shm_unlink(name);

	if (ftruncate(fd, (off_t)size) != 0) {
		close(fd);
		return MAP_FAILED;
	}

	void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	return ptr;
}

/*
 * Create a 2-VMA contiguous mapping by reserving 2*half PROT_NONE and
 * stitching two distinct shm_open fds via MAP_SHARED | MAP_FIXED.
 */
static void *alloc_two_vma_slab(size_t half_size)
{
	size_t total = half_size * 2u;
	void *base = mmap(NULL, total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	if (base == MAP_FAILED)
		return MAP_FAILED;

	char name_a[32];
	char name_b[32];
	snprintf(name_a, sizeof(name_a), "/cm_a_%d_%u", (int)getpid(), ++g_shm_seq);
	snprintf(name_b, sizeof(name_b), "/cm_b_%d_%u", (int)getpid(), ++g_shm_seq);

	int fd_a = shm_open(name_a, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd_a >= 0)
		(void)shm_unlink(name_a);

	int fd_b = shm_open(name_b, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd_b >= 0)
		(void)shm_unlink(name_b);

	if (fd_a < 0 || fd_b < 0 ||
	    ftruncate(fd_a, (off_t)half_size) != 0 ||
	    ftruncate(fd_b, (off_t)half_size) != 0) {
		if (fd_a >= 0)
			close(fd_a);
		if (fd_b >= 0)
			close(fd_b);
		munmap(base, total);
		return MAP_FAILED;
	}

	void *p0 = mmap(base, half_size, PROT_READ | PROT_WRITE,
			MAP_SHARED | MAP_FIXED, fd_a, 0);
	void *p1 = mmap((uint8_t *)base + half_size, half_size,
			PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd_b, 0);
	close(fd_a);
	close(fd_b);

	if (p0 != base || p1 != (uint8_t *)base + half_size) {
		munmap(base, total);
		return MAP_FAILED;
	}
	return base;
}

struct free_tracker {
	int    calls;
	void  *last_ptr;
	size_t last_size;
	bool   do_munmap;
};

static void tracked_backing_free(void *backing_ctx, void *cpu_ptr, size_t size)
{
	struct free_tracker *tr = (struct free_tracker *)backing_ctx;
	if (tr) {
		tr->calls++;
		tr->last_ptr  = cpu_ptr;
		tr->last_size = size;
		if (tr->do_munmap && cpu_ptr && size > 0)
			munmap(cpu_ptr, size);
	}
}

/* Suite 1: Context creation, device info, and opaque Metal getters */
static int test_ctx_and_device_info(void)
{
	struct cinder_metal_device_info info;
	memset(&info, 0, sizeof(info));

	CHECK(cinder_metal_ctx_create(NULL) == -EINVAL);
	CHECK(cinder_metal_get_device_info(NULL, &info) == -EINVAL);
	CHECK(cinder_metal_ctx_mtl_device(NULL) == NULL);
	CHECK(cinder_metal_ctx_mtl_queue(NULL) == NULL);
	CHECK(cinder_metal_queue_wait_idle(NULL) == -EINVAL);

	cinder_metal_ctx_t *ctx = NULL;
	CHECK(cinder_metal_ctx_create(&ctx) == 0);
	CHECK(ctx != NULL);

	CHECK(cinder_metal_get_device_info(ctx, NULL) == -EINVAL);
	CHECK(cinder_metal_get_device_info(ctx, &info) == 0);
	CHECK(info.name[0] != '\0');
	CHECK(info.max_buffer_length > 0u);
#if defined(__aarch64__) && defined(__APPLE__)
	CHECK(info.has_unified_memory == 1u);
#endif
	CHECK(cinder_metal_ctx_mtl_device(ctx) != NULL);
	CHECK(cinder_metal_ctx_mtl_queue(ctx) != NULL);
	CHECK(cinder_metal_queue_wait_idle(ctx) == 0);

	printf("  [ctx_and_device_info] device='%s' unified=%u max_buf=%llu MiB metal4=%u\n",
	       info.name, info.has_unified_memory,
	       (unsigned long long)(info.max_buffer_length >> 20),
	       info.supports_metal4);

	cinder_metal_ctx_destroy(ctx);
	cinder_metal_ctx_destroy(NULL);
	return 0;
}

/* Suite 2: Wrap validation rejects invalid arguments without invoking backing_free */
static int test_wrap_validation_rejects_bad_args(void)
{
	cinder_metal_ctx_t *ctx = NULL;
	CHECK(cinder_metal_ctx_create(&ctx) == 0);

	struct cinder_metal_device_info info;
	CHECK(cinder_metal_get_device_info(ctx, &info) == 0);

	const size_t slab_size = 2u * CINDER_METAL_PAGE_SIZE;
	void *ptr = alloc_shm_slab(slab_size);
	CHECK(ptr != MAP_FAILED);

	struct free_tracker tr = {0, NULL, 0, false};
	cinder_metal_buf_t *buf = (cinder_metal_buf_t *)(uintptr_t)0xdeadbeefULL;

	CHECK(cinder_metal_buf_wrap(NULL, ptr, 0, slab_size, 0,
				    tracked_backing_free, &tr, &buf) == -EINVAL);
	CHECK(buf == NULL);

	CHECK(cinder_metal_buf_wrap(ctx, NULL, 0, slab_size, 0,
				    tracked_backing_free, &tr, &buf) == -EINVAL);
	CHECK(cinder_metal_buf_wrap(ctx, (uint8_t *)ptr + 4096u, 0, CINDER_METAL_PAGE_SIZE, 0,
				    tracked_backing_free, &tr, &buf) == -EINVAL);
	CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, 0, 0,
				    tracked_backing_free, &tr, &buf) == -EINVAL);
	CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, CINDER_METAL_PAGE_SIZE + 4096u, 0,
				    tracked_backing_free, &tr, &buf) == -EINVAL);
	CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, slab_size, (1u << 16),
				    tracked_backing_free, &tr, &buf) == -EINVAL);
	CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, slab_size, 0,
				    tracked_backing_free, &tr, NULL) == -EINVAL);

	if (info.max_buffer_length > 0u &&
	    info.max_buffer_length <= (uint64_t)(SIZE_MAX - CINDER_METAL_PAGE_SIZE)) {
		size_t too_big = ((size_t)info.max_buffer_length + CINDER_METAL_PAGE_SIZE) &
				 ~((size_t)CINDER_METAL_PAGE_SIZE - 1u);
		CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, too_big, 0,
					    tracked_backing_free, &tr, &buf) == -EINVAL);
	}

	CHECK(tr.calls == 0);
	CHECK(cinder_metal_buf_destroy(NULL) == -EINVAL);
	CHECK(cinder_metal_buf_retain_user(NULL) == -EINVAL);

	munmap(ptr, slab_size);
	cinder_metal_ctx_destroy(ctx);
	printf("  [wrap_validation_rejects_bad_args] PASS\n");
	return 0;
}

/* Suite 3: Zero-copy shm_fd wrap + Metal shader (full buffer + byte_offset=16384) */
static int test_zero_copy_shm_fd_and_metal_shader(void)
{
	cinder_metal_ctx_t *ctx = NULL;
	CHECK(cinder_metal_ctx_create(&ctx) == 0);

	const size_t size = 4u * CINDER_METAL_PAGE_SIZE; /* 64 KiB */
	const uint32_t total_elems = (uint32_t)(size / sizeof(uint32_t)); /* 16,384 */
	void *ptr = alloc_shm_slab(size);
	CHECK(ptr != MAP_FAILED);

	struct free_tracker tr = {0, NULL, 0, true};
	cinder_metal_buf_t *buf = NULL;
	const uint64_t mock_gpuva = 0x123456000ULL;

	CHECK(cinder_metal_buf_wrap(ctx, ptr, mock_gpuva, size,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY,
				    tracked_backing_free, &tr, &buf) == 0);
	CHECK(buf != NULL);

	struct cinder_metal_buf_info binfo;
	memset(&binfo, 0, sizeof(binfo));
	CHECK(cinder_metal_buf_get_info(buf, &binfo) == 0);
	CHECK(binfo.cpu_ptr == ptr);
	CHECK(binfo.r9700_gpuva == mock_gpuva);
	CHECK(binfo.size == size);
	CHECK(binfo.mtl_buffer != NULL);
	CHECK(binfo.is_zero_copy == true);

	char err_buf[256];
	cinder_metal_pipeline_t *pipe = NULL;
	CHECK(cinder_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32",
						&pipe, err_buf, sizeof(err_buf)) == 0);
	CHECK(pipe != NULL);

	/* Part A: Full 64 KiB transform at byte_offset = 0 */
	uint32_t *u32 = (uint32_t *)ptr;
	for (uint32_t i = 0; i < total_elems; i++)
		u32[i] = i;

	CHECK(cinder_metal_buf_sync_to_metal(buf, 0, size) == 0);
	uint32_t bias = 7u;
	CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, 0,
				       &bias, sizeof(bias),
				       total_elems, true) == 0);
	CHECK(cinder_metal_buf_sync_to_r9700(buf, 0, size) == 0);

	for (uint32_t i = 0; i < total_elems; i++)
		CHECK(u32[i] == i * 3u + 7u);

	/* Part B: Non-zero byte_offset = 16384 slicing (indices 4096..8191) */
	for (uint32_t i = 0; i < total_elems; i++)
		u32[i] = 1000u + i;

	const size_t slice_off = CINDER_METAL_PAGE_SIZE;
	const uint32_t slice_elems = CINDER_METAL_PAGE_SIZE / sizeof(uint32_t);
	uint32_t bias2 = 11u;
	CHECK(cinder_metal_buf_sync_to_metal(buf, slice_off, CINDER_METAL_PAGE_SIZE) == 0);
	CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, slice_off,
				       &bias2, sizeof(bias2),
				       slice_elems, true) == 0);
	CHECK(cinder_metal_buf_sync_to_r9700(buf, slice_off, CINDER_METAL_PAGE_SIZE) == 0);

	for (uint32_t i = 0; i < total_elems; i++) {
		uint32_t base_val = 1000u + i;
		uint32_t expected = (i >= slice_elems && i < 2u * slice_elems)
					    ? (base_val * 3u + 11u)
					    : base_val;
		CHECK(u32[i] == expected);
	}

	/* Sanity check dispatch/sync bounds checks */
	CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, 2u, &bias, sizeof(bias), 1u, true) == -EINVAL);
	CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, size, &bias, sizeof(bias), 1u, true) == -EINVAL);
	CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, 0u, &bias, sizeof(bias), 0u, true) == -EINVAL);
	CHECK(cinder_metal_buf_sync_to_r9700(buf, size, 1u) == -EINVAL);
	CHECK(cinder_metal_buf_sync_to_metal(buf, SIZE_MAX, 16u) == -EINVAL);

	cinder_metal_pipeline_destroy(pipe);
	CHECK(cinder_metal_buf_destroy(buf) == 0);
	CHECK(tr.calls == 1 && tr.last_ptr == ptr && tr.last_size == size);
	cinder_metal_ctx_destroy(ctx);
	printf("  [zero_copy_shm_fd_and_metal_shader] PASS\n");
	return 0;
}

/* Suite 4: Unmappable range rejected with -EXDEV (+ ALLOW_STAGED fallback),
 * plus 2-VMA stitched shm_fd verification (zero-copy on macOS 26+/Metal 4 or
 * staged fallback on older kernels). */
static int test_multi_vma_rejected_and_staged_fallback(void)
{
	cinder_metal_ctx_t *ctx = NULL;
	CHECK(cinder_metal_ctx_create(&ctx) == 0);

	const size_t half = 2u * CINDER_METAL_PAGE_SIZE; /* 32 KiB */
	const size_t total = half * 2u;                  /* 64 KiB */
	const uint32_t elems = (uint32_t)(total / sizeof(uint32_t));

	/* 4a: Unmappable PROT_NONE range must deterministically return -EXDEV
	 * without calling backing_free, and succeed under ALLOW_STAGED. */
	void *prot_none = mmap(NULL, total, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(prot_none != MAP_FAILED);

	struct free_tracker tr_fail = {0, NULL, 0, false};
	cinder_metal_buf_t *buf = NULL;
	CHECK(cinder_metal_buf_wrap(ctx, prot_none, 0, total,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY,
				    tracked_backing_free, &tr_fail, &buf) == -EXDEV);
	CHECK(buf == NULL);
	CHECK(tr_fail.calls == 0);

	struct free_tracker tr_staged = {0, NULL, 0, true};
	CHECK(cinder_metal_buf_wrap(ctx, prot_none, 0, total,
				    CINDER_METAL_FLAG_ALLOW_STAGED,
				    tracked_backing_free, &tr_staged, &buf) == 0);
	CHECK(buf != NULL);
	struct cinder_metal_buf_info binfo;
	CHECK(cinder_metal_buf_get_info(buf, &binfo) == 0);
	CHECK(binfo.is_zero_copy == false);
	CHECK(binfo.mtl_buffer != NULL);
	CHECK(cinder_metal_buf_destroy(buf) == 0);
	CHECK(tr_staged.calls == 1 && tr_staged.last_ptr == prot_none && tr_staged.last_size == total);
	buf = NULL;

	/* 4b: 2-VMA stitched MAP_FIXED shm_fd range: verify either true zero-copy
	 * across both VMAs or clean ALLOW_STAGED fallback. */
	void *base = alloc_two_vma_slab(half);
	CHECK(base != MAP_FAILED);

	struct free_tracker tr_ok = {0, NULL, 0, true};
	int rc = cinder_metal_buf_wrap(ctx, base, 0, total,
				       CINDER_METAL_FLAG_ZERO_COPY_ONLY,
				       tracked_backing_free, &tr_ok, &buf);
	if (rc == -EXDEV) {
		CHECK(buf == NULL && tr_ok.calls == 0);
		CHECK(cinder_metal_buf_wrap(ctx, base, 0, total,
					    CINDER_METAL_FLAG_ALLOW_STAGED,
					    tracked_backing_free, &tr_ok, &buf) == 0);
		CHECK(cinder_metal_buf_get_info(buf, &binfo) == 0);
		CHECK(binfo.is_zero_copy == false);
	} else {
		CHECK(rc == 0 && buf != NULL);
		CHECK(cinder_metal_buf_get_info(buf, &binfo) == 0);
		CHECK(binfo.is_zero_copy == true);
	}
	CHECK(binfo.mtl_buffer != NULL);

	cinder_metal_pipeline_t *pipe = NULL;
	CHECK(cinder_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32",
						&pipe, NULL, 0) == 0);

	uint32_t *u32 = (uint32_t *)base;
	for (uint32_t i = 0; i < elems; i++)
		u32[i] = i + 1u;

	CHECK(cinder_metal_buf_sync_to_metal(buf, 0, total) == 0);
	uint32_t bias = 13u;
	CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, 0,
				       &bias, sizeof(bias), elems, true) == 0);
	CHECK(cinder_metal_buf_sync_to_r9700(buf, 0, total) == 0);

	for (uint32_t i = 0; i < elems; i++)
		CHECK(u32[i] == (i + 1u) * 3u + 13u);

	cinder_metal_pipeline_destroy(pipe);
	CHECK(cinder_metal_buf_destroy(buf) == 0);
	CHECK(tr_ok.calls == 1 && tr_ok.last_ptr == base && tr_ok.last_size == total);
	cinder_metal_ctx_destroy(ctx);
	printf("  [multi_vma_rejected_and_staged_fallback] PASS (2-VMA zero_copy=%d)\n",
	       binfo.is_zero_copy ? 1 : 0);
	return 0;
}

/* Suite 5: Force staged baseline over single-VMA shm_fd */
static int test_force_staged_baseline(void)
{
	cinder_metal_ctx_t *ctx = NULL;
	CHECK(cinder_metal_ctx_create(&ctx) == 0);

	const size_t size = 2u * CINDER_METAL_PAGE_SIZE; /* 32 KiB */
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));
	void *ptr = alloc_shm_slab(size);
	CHECK(ptr != MAP_FAILED);

	struct free_tracker tr = {0, NULL, 0, true};
	cinder_metal_buf_t *buf = NULL;
	CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, size,
				    CINDER_METAL_FLAG_FORCE_STAGED,
				    tracked_backing_free, &tr, &buf) == 0);
	CHECK(buf != NULL);

	struct cinder_metal_buf_info binfo;
	CHECK(cinder_metal_buf_get_info(buf, &binfo) == 0);
	CHECK(binfo.is_zero_copy == false);
	CHECK(binfo.mtl_buffer != NULL);

	cinder_metal_pipeline_t *pipe = NULL;
	CHECK(cinder_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32",
						&pipe, NULL, 0) == 0);

	uint32_t *u32 = (uint32_t *)ptr;
	for (uint32_t i = 0; i < elems; i++)
		u32[i] = i ^ 0xA5A5u;

	CHECK(cinder_metal_buf_sync_to_metal(buf, 0, size) == 0);
	uint32_t bias = 5u;
	CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, 0,
				       &bias, sizeof(bias), elems, true) == 0);

	/* Before sync_to_r9700, cpu_ptr must still contain pre-shader host data. */
	CHECK(u32[0] == (0u ^ 0xA5A5u));
	CHECK(u32[elems - 1u] == ((elems - 1u) ^ 0xA5A5u));

	CHECK(cinder_metal_buf_sync_to_r9700(buf, 0, size) == 0);
	for (uint32_t i = 0; i < elems; i++)
		CHECK(u32[i] == ((i ^ 0xA5A5u) * 3u + 5u));

	cinder_metal_pipeline_destroy(pipe);
	CHECK(cinder_metal_buf_destroy(buf) == 0);
	CHECK(tr.calls == 1);
	cinder_metal_ctx_destroy(ctx);
	printf("  [force_staged_baseline] PASS\n");
	return 0;
}

/* Suite 6: Ring attach, -EBUSY guard while ring is alive, and full handoff cycle */
static int test_ring_attach_and_busy_guard(void)
{
	cinder_metal_ctx_t *ctx = NULL;
	CHECK(cinder_metal_ctx_create(&ctx) == 0);

	cinder_metal_pipeline_t *pipe = NULL;
	CHECK(cinder_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32",
						&pipe, NULL, 0) == 0);

	/* Test both zero-copy (mode=0) and force-staged (mode=1) ring attachments. */
	for (int mode = 0; mode < 2; mode++) {
		const uint32_t slots = 4u;
		const size_t stride = CINDER_METAL_PAGE_SIZE;
		const size_t arena = slots * stride;
		const uint32_t slot_elems = (uint32_t)(stride / sizeof(uint32_t));
		const uint32_t flags = (mode == 0) ? CINDER_METAL_FLAG_ZERO_COPY_ONLY
						   : CINDER_METAL_FLAG_FORCE_STAGED;

		void *ptr = alloc_shm_slab(arena);
		CHECK(ptr != MAP_FAILED);

		struct free_tracker tr = {0, NULL, 0, true};
		cinder_metal_buf_t *buf = NULL;
		CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, arena, flags,
					    tracked_backing_free, &tr, &buf) == 0);

		cinder_metal_ring_t *ring = NULL;
		CHECK(cinder_metal_ring_create_for_buf(buf, slots, stride, &ring) == 0);
		CHECK(ring != NULL);

		/* Active ring must block buffer teardown with -EBUSY. */
		CHECK(cinder_metal_buf_destroy(buf) == -EBUSY);
		CHECK(tr.calls == 0);

		for (uint32_t iter = 0; iter < slots; iter++) {
			struct cinder_metal_ring_slot wslot;
			CHECK(cinder_metal_ring_acquire_write(ring, 0, &wslot) == 0);
			CHECK(wslot.slot_index == iter);
			CHECK(wslot.byte_offset == (size_t)iter * stride);

			uint32_t *slot_u32 =
				(uint32_t *)((uint8_t *)ptr + wslot.byte_offset);
			for (uint32_t i = 0; i < slot_elems; i++)
				slot_u32[i] = (iter << 16) | i;

			CHECK(cinder_metal_buf_sync_to_metal(buf, wslot.byte_offset, stride) == 0);
			uint32_t bias = 19u + iter;
			CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, wslot.byte_offset,
						       &bias, sizeof(bias),
						       slot_elems, true) == 0);

			CHECK(cinder_metal_ring_publish(ring, wslot.slot_index, stride,
							CINDER_METAL_DIR_METAL_TO_R9700,
							0xCAFE0000ULL | iter) == 0);

			struct cinder_metal_ring_slot rslot;
			CHECK(cinder_metal_ring_acquire_read(ring, 0, &rslot) == 0);
			CHECK(rslot.slot_index == wslot.slot_index);
			CHECK(rslot.byte_offset == wslot.byte_offset);
			CHECK(rslot.payload_bytes == stride);
			CHECK(rslot.direction == CINDER_METAL_DIR_METAL_TO_R9700);
			CHECK(rslot.tag == (0xCAFE0000ULL | iter));
			CHECK(rslot.seq == (uint64_t)(iter + 1u));

			for (uint32_t i = 0; i < slot_elems; i++) {
				uint32_t expected = (((iter << 16) | i) * 3u) + bias;
				CHECK(slot_u32[i] == expected);
			}

			CHECK(cinder_metal_ring_release_read(ring, rslot.slot_index) == 0);
		}

		CHECK(cinder_metal_ring_destroy(ring) == 0);
		CHECK(cinder_metal_buf_destroy(buf) == 0);
		CHECK(tr.calls == 1);
	}

	cinder_metal_pipeline_destroy(pipe);
	cinder_metal_ctx_destroy(ctx);
	printf("  [ring_attach_and_busy_guard] PASS\n");
	return 0;
}

/* Suite 7: Strict reverse teardown order (MTLBuffer released before munmap) */
static int test_strict_teardown_order(void)
{
	cinder_metal_ctx_t *ctx = NULL;
	CHECK(cinder_metal_ctx_create(&ctx) == 0);

	cinder_metal_pipeline_t *pipe = NULL;
	CHECK(cinder_metal_pipeline_compile_msl(ctx, k_affine_msl, "affine_u32",
						&pipe, NULL, 0) == 0);

	const size_t size = 4u * CINDER_METAL_PAGE_SIZE;
	const uint32_t elems = (uint32_t)(size / sizeof(uint32_t));

	for (int iter = 0; iter < 32; iter++) {
		void *ptr = alloc_shm_slab(size);
		CHECK(ptr != MAP_FAILED);

		struct free_tracker tr = {0, NULL, 0, true};
		cinder_metal_buf_t *buf = NULL;
		CHECK(cinder_metal_buf_wrap(ctx, ptr, 0, size,
					    CINDER_METAL_FLAG_ZERO_COPY_ONLY,
					    tracked_backing_free, &tr, &buf) == 0);

		uint32_t *u32 = (uint32_t *)ptr;
		u32[0] = (uint32_t)iter;
		uint32_t bias = 1u;
		CHECK(cinder_metal_dispatch_1d(ctx, pipe, buf, 0,
					       &bias, sizeof(bias),
					       elems, true) == 0);
		CHECK(u32[0] == (uint32_t)iter * 3u + 1u);

		/*
		 * Immediately munmaps inside backing_free; must NOT crash or fault
		 * because MTLBuffer is released inside @autoreleasepool first.
		 */
		CHECK(cinder_metal_buf_destroy(buf) == 0);
		CHECK(tr.calls == 1 && tr.last_ptr == ptr && tr.last_size == size);
	}

	cinder_metal_pipeline_destroy(pipe);
	cinder_metal_ctx_destroy(ctx);
	printf("  [strict_teardown_order] PASS\n");
	return 0;
}

int main(void)
{
	printf("Running test_cinder_metal_offline...\n");
	if (test_ctx_and_device_info() != 0)
		return 1;
	if (test_wrap_validation_rejects_bad_args() != 0)
		return 1;
	if (test_zero_copy_shm_fd_and_metal_shader() != 0)
		return 1;
	if (test_multi_vma_rejected_and_staged_fallback() != 0)
		return 1;
	if (test_force_staged_baseline() != 0)
		return 1;
	if (test_ring_attach_and_busy_guard() != 0)
		return 1;
	if (test_strict_teardown_order() != 0)
		return 1;
	printf("ALL 7 test_cinder_metal_offline suites PASSED\n");
	return 0;
}
