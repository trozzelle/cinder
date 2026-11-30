/*
 * Cinder Stage 2a: test_cinder_metal_adapters.c
 *
 * Offline unit test suite exercising the header-only HIP 7 (cinder_metal_hip.h)
 * and HSA (cinder_metal_hsa.h) zero-copy Metal adapters against shm_open +
 * mmap(MAP_SHARED) mock allocators.
 */
#include "cinder_metal.h"
#include "cinder_metal_hip.h"
#include "cinder_metal_hsa.h"

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(cond)                                                              \
	do {                                                                     \
		if (!(cond)) {                                                   \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,  \
				#cond);                                          \
			return 1;                                                \
		}                                                                \
	} while (0)

/* ---- POSIX shm_open + MAP_SHARED helpers (mirroring cinderd DART slabs) ---- */

static unsigned g_shm_seq = 0u;

static void *alloc_shm_single_vma(size_t size)
{
	char name[32];
	int fd;
	void *p;

	snprintf(name, sizeof(name), "/cma_%d_%u", (int)getpid(), ++g_shm_seq);
	fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
	if (fd < 0)
		return NULL;
	(void)shm_unlink(name);

	if (ftruncate(fd, (off_t)size) != 0) {
		close(fd);
		return NULL;
	}

	p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (p == MAP_FAILED)
		return NULL;
	return p;
}

/* ---- Mock HIP runtime state & callbacks ---- */

struct mock_hip_state {
	int          alloc_count;
	int          get_dev_ptr_count;
	int          free_count;
	size_t       last_alloc_size;
	unsigned int last_alloc_flags;
	unsigned int last_get_dev_flags;
	void        *raw_base;
	size_t       raw_size;
	void        *last_alloc_ptr;
	void        *last_freed_ptr;
	uint64_t     synthetic_gpuva;
	bool         return_misaligned;
	bool         fail_malloc;
	bool         fail_get_dev_ptr;
};

static struct mock_hip_state g_hip;

static void mock_hip_reset(void)
{
	memset(&g_hip, 0, sizeof(g_hip));
	g_hip.synthetic_gpuva = 0x0000004000000000ULL;
}

static int mock_hip_host_malloc(void **ptr, size_t size, unsigned int flags)
{
	size_t map_size;
	void *base;

	if (!ptr)
		return -1;
	*ptr = NULL;
	g_hip.last_alloc_size = size;
	g_hip.last_alloc_flags = flags;

	if (g_hip.fail_malloc)
		return 2; /* hipErrorMemoryAllocation */

	map_size = g_hip.return_misaligned ? (size + CINDER_METAL_PAGE_SIZE) : size;
	base = alloc_shm_single_vma(map_size);
	if (!base)
		return 2;

	g_hip.raw_base = base;
	g_hip.raw_size = map_size;
	g_hip.last_alloc_ptr = g_hip.return_misaligned
				   ? (void *)((uint8_t *)base + 4096u)
				   : base;
	g_hip.alloc_count++;
	*ptr = g_hip.last_alloc_ptr;
	return 0;
}

static int mock_hip_host_get_device_pointer(void **dev_ptr,
					    void *host_ptr,
					    unsigned int flags)
{
	if (!dev_ptr)
		return -1;
	*dev_ptr = NULL;
	g_hip.get_dev_ptr_count++;
	g_hip.last_get_dev_flags = flags;

	if (g_hip.fail_get_dev_ptr || host_ptr != g_hip.last_alloc_ptr)
		return 1;

	*dev_ptr = (void *)(uintptr_t)g_hip.synthetic_gpuva;
	return 0;
}

static int mock_hip_host_free(void *ptr)
{
	g_hip.free_count++;
	g_hip.last_freed_ptr = ptr;
	if (ptr && ptr == g_hip.last_alloc_ptr && g_hip.raw_base) {
		munmap(g_hip.raw_base, g_hip.raw_size);
		g_hip.raw_base = NULL;
		g_hip.raw_size = 0;
	}
	return 0;
}

static const struct cinder_metal_hip_fns g_hip_fns = {
	.host_malloc = mock_hip_host_malloc,
	.host_get_device_pointer = mock_hip_host_get_device_pointer,
	.host_free = mock_hip_host_free,
};

/* ---- Mock HSA runtime state & callbacks ---- */

struct mock_hsa_state {
	int      alloc_count;
	int      free_count;
	uint64_t last_pool_handle;
	size_t   last_alloc_size;
	uint32_t last_alloc_flags;
	void    *last_alloc_ptr;
	void    *last_freed_ptr;
	size_t   raw_size;
	bool     return_two_vma;
	bool     fail_alloc;
};

static struct mock_hsa_state g_hsa;

static void mock_hsa_reset(void)
{
	memset(&g_hsa, 0, sizeof(g_hsa));
}

static int mock_hsa_pool_allocate(uint64_t pool_handle,
				  size_t size,
				  uint32_t flags,
				  void **ptr)
{
	void *base;

	if (!ptr)
		return -1;
	*ptr = NULL;
	g_hsa.last_pool_handle = pool_handle;
	g_hsa.last_alloc_size = size;
	g_hsa.last_alloc_flags = flags;

	if (g_hsa.fail_alloc)
		return 1;

	if (g_hsa.return_two_vma) {
		/* Unmappable PROT_NONE range guarantees Metal newBufferWithBytesNoCopy
		 * returns nil (-EXDEV) across all macOS versions. */
		base = mmap(NULL, size, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
		if (base == MAP_FAILED)
			base = NULL;
	} else {
		base = alloc_shm_single_vma(size);
	}
	if (!base)
		return 1;

	g_hsa.last_alloc_ptr = base;
	g_hsa.raw_size = size;
	g_hsa.alloc_count++;
	*ptr = base;
	return 0;
}

static int mock_hsa_pool_free(void *ptr)
{
	g_hsa.free_count++;
	g_hsa.last_freed_ptr = ptr;
	if (ptr && ptr == g_hsa.last_alloc_ptr && g_hsa.raw_size > 0u) {
		munmap(ptr, g_hsa.raw_size);
		g_hsa.raw_size = 0;
	}
	return 0;
}

static const struct cinder_metal_hsa_fns g_hsa_fns = {
	.pool_allocate = mock_hsa_pool_allocate,
	.pool_free = mock_hsa_pool_free,
};

/* ---- Suite 1: hip_adapter_rounds_up_wraps_and_frees ---- */

static int test_hip_adapter_rounds_up_wraps_and_frees(cinder_metal_ctx_t *ctx)
{
	cinder_metal_buf_t *buf = NULL;
	struct cinder_metal_buf_info info;
	int rc;

	mock_hip_reset();
	g_hip.synthetic_gpuva = 0x0000004812340000ULL;

	rc = cinder_metal_hip_alloc(ctx, &g_hip_fns, 20000u,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	CHECK(rc == 0);
	CHECK(buf != NULL);
	CHECK(g_hip.alloc_count == 1);
	CHECK(g_hip.get_dev_ptr_count == 1);
	CHECK(g_hip.free_count == 0);
	CHECK(g_hip.last_alloc_size == 32768u);
	CHECK(g_hip.last_alloc_flags == CINDER_METAL_HIP_HOST_MALLOC_MAPPED);
	CHECK(g_hip.last_get_dev_flags == 0u);

	memset(&info, 0, sizeof(info));
	CHECK(cinder_metal_buf_get_info(buf, &info) == 0);
	CHECK(info.is_zero_copy == true);
	CHECK(info.size == 32768u);
	CHECK(info.cpu_ptr == g_hip.last_alloc_ptr);
	CHECK(info.r9700_gpuva == g_hip.synthetic_gpuva);
	CHECK(info.mtl_buffer != NULL);

	/* Verify backing pages are live and writable before teardown. */
	memset(info.cpu_ptr, 0xA5, info.size);
	CHECK(((const uint8_t *)info.cpu_ptr)[info.size - 1u] == 0xA5u);

	CHECK(cinder_metal_buf_destroy(buf) == 0);
	CHECK(g_hip.free_count == 1);
	CHECK(g_hip.last_freed_ptr == g_hip.last_alloc_ptr);
	CHECK(g_hip.alloc_count == g_hip.free_count);

	printf("  [PASS] hip_adapter_rounds_up_wraps_and_frees\n");
	return 0;
}

/* ---- Suite 2: hip_adapter_zero_leak_on_wrap_failure ---- */

static int test_hip_adapter_zero_leak_on_wrap_failure(cinder_metal_ctx_t *ctx)
{
	cinder_metal_buf_t *buf = (cinder_metal_buf_t *)(uintptr_t)0x1;
	int rc;

	/* Misaligned pointer -> wrap returns -EINVAL and adapter immediately frees. */
	mock_hip_reset();
	g_hip.return_misaligned = true;

	rc = cinder_metal_hip_alloc(ctx, &g_hip_fns, 16384u,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	CHECK(rc == -EINVAL);
	CHECK(buf == NULL);
	CHECK(g_hip.alloc_count == 1);
	CHECK(g_hip.free_count == 1);
	CHECK(g_hip.alloc_count == g_hip.free_count);
	CHECK(g_hip.last_freed_ptr == g_hip.last_alloc_ptr);

	/* host_get_device_pointer failure -> returns -EIO and immediately frees. */
	mock_hip_reset();
	g_hip.fail_get_dev_ptr = true;

	rc = cinder_metal_hip_alloc(ctx, &g_hip_fns, 16384u,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	CHECK(rc == -EIO);
	CHECK(buf == NULL);
	CHECK(g_hip.alloc_count == 1);
	CHECK(g_hip.free_count == 1);
	CHECK(g_hip.alloc_count == g_hip.free_count);
	CHECK(g_hip.last_freed_ptr == g_hip.last_alloc_ptr);

	/* host_malloc failure -> returns -ENOMEM without calling host_free. */
	mock_hip_reset();
	g_hip.fail_malloc = true;

	rc = cinder_metal_hip_alloc(ctx, &g_hip_fns, 16384u,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	CHECK(rc == -ENOMEM);
	CHECK(buf == NULL);
	CHECK(g_hip.alloc_count == 0);
	CHECK(g_hip.free_count == 0);

	printf("  [PASS] hip_adapter_zero_leak_on_wrap_failure\n");
	return 0;
}

/* ---- Suite 3: hsa_adapter_rounds_up_wraps_and_frees ---- */

static int test_hsa_adapter_rounds_up_wraps_and_frees(cinder_metal_ctx_t *ctx)
{
	const uint64_t pool_handle = 0x0000CAFE00001234ULL;
	cinder_metal_buf_t *buf = NULL;
	struct cinder_metal_buf_info info;
	int rc;

	mock_hsa_reset();

	rc = cinder_metal_hsa_alloc(ctx, &g_hsa_fns, pool_handle, 17000u,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	CHECK(rc == 0);
	CHECK(buf != NULL);
	CHECK(g_hsa.alloc_count == 1);
	CHECK(g_hsa.free_count == 0);
	CHECK(g_hsa.last_pool_handle == pool_handle);
	CHECK(g_hsa.last_alloc_size == 32768u);
	CHECK(g_hsa.last_alloc_flags == 0u);

	memset(&info, 0, sizeof(info));
	CHECK(cinder_metal_buf_get_info(buf, &info) == 0);
	CHECK(info.is_zero_copy == true);
	CHECK(info.size == 32768u);
	CHECK(info.cpu_ptr == g_hsa.last_alloc_ptr);
	CHECK(info.r9700_gpuva == (uint64_t)(uintptr_t)info.cpu_ptr);
	CHECK(info.mtl_buffer != NULL);

	memset(info.cpu_ptr, 0x5A, info.size);
	CHECK(((const uint8_t *)info.cpu_ptr)[info.size - 1u] == 0x5Au);

	CHECK(cinder_metal_buf_destroy(buf) == 0);
	CHECK(g_hsa.free_count == 1);
	CHECK(g_hsa.last_freed_ptr == g_hsa.last_alloc_ptr);
	CHECK(g_hsa.alloc_count == g_hsa.free_count);

	printf("  [PASS] hsa_adapter_rounds_up_wraps_and_frees\n");
	return 0;
}

/* ---- Suite 4: hsa_adapter_zero_leak_on_wrap_failure ---- */

static int test_hsa_adapter_zero_leak_on_wrap_failure(cinder_metal_ctx_t *ctx)
{
	const uint64_t pool_handle = 0x0000BEEF00005678ULL;
	cinder_metal_buf_t *buf = (cinder_metal_buf_t *)(uintptr_t)0x1;
	int rc;

	/* 2-VMA stitched pointer -> Metal rejects with -EXDEV and adapter frees. */
	mock_hsa_reset();
	g_hsa.return_two_vma = true;

	rc = cinder_metal_hsa_alloc(ctx, &g_hsa_fns, pool_handle, 65536u,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	CHECK(rc == -EXDEV);
	CHECK(buf == NULL);
	CHECK(g_hsa.alloc_count == 1);
	CHECK(g_hsa.free_count == 1);
	CHECK(g_hsa.alloc_count == g_hsa.free_count);
	CHECK(g_hsa.last_freed_ptr == g_hsa.last_alloc_ptr);

	/* pool_allocate failure -> returns -ENOMEM without calling pool_free. */
	mock_hsa_reset();
	g_hsa.fail_alloc = true;

	rc = cinder_metal_hsa_alloc(ctx, &g_hsa_fns, pool_handle, 16384u,
				    CINDER_METAL_FLAG_ZERO_COPY_ONLY, &buf);
	CHECK(rc == -ENOMEM);
	CHECK(buf == NULL);
	CHECK(g_hsa.alloc_count == 0);
	CHECK(g_hsa.free_count == 0);

	printf("  [PASS] hsa_adapter_zero_leak_on_wrap_failure\n");
	return 0;
}

/* ---- Suite 5: adapter_argument_validation ---- */

static int test_adapter_argument_validation(cinder_metal_ctx_t *ctx)
{
	cinder_metal_buf_t *buf = NULL;
	struct cinder_metal_hip_fns bad_hip;
	struct cinder_metal_hsa_fns bad_hsa;

	mock_hip_reset();
	mock_hsa_reset();

	/* HIP validation: NULL ctx, NULL fns, missing callbacks, NULL out_buf, size 0, overflow */
	CHECK(cinder_metal_hip_alloc(NULL, &g_hip_fns, 16384u, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hip_alloc(ctx, NULL, 16384u, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hip_alloc(ctx, &g_hip_fns, 16384u, 0u, NULL) == -EINVAL);
	CHECK(cinder_metal_hip_alloc(ctx, &g_hip_fns, 0u, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hip_alloc(ctx, &g_hip_fns, SIZE_MAX, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hip_alloc(ctx, &g_hip_fns,
				     SIZE_MAX - (CINDER_METAL_PAGE_SIZE - 2u),
				     0u, &buf) == -EINVAL);

	bad_hip = g_hip_fns;
	bad_hip.host_malloc = NULL;
	CHECK(cinder_metal_hip_alloc(ctx, &bad_hip, 16384u, 0u, &buf) == -EINVAL);

	bad_hip = g_hip_fns;
	bad_hip.host_get_device_pointer = NULL;
	CHECK(cinder_metal_hip_alloc(ctx, &bad_hip, 16384u, 0u, &buf) == -EINVAL);

	bad_hip = g_hip_fns;
	bad_hip.host_free = NULL;
	CHECK(cinder_metal_hip_alloc(ctx, &bad_hip, 16384u, 0u, &buf) == -EINVAL);

	CHECK(g_hip.alloc_count == 0);
	CHECK(g_hip.free_count == 0);

	/* HSA validation: NULL ctx, NULL fns, missing callbacks, NULL out_buf, size 0, overflow */
	CHECK(cinder_metal_hsa_alloc(NULL, &g_hsa_fns, 1u, 16384u, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hsa_alloc(ctx, NULL, 1u, 16384u, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hsa_alloc(ctx, &g_hsa_fns, 1u, 16384u, 0u, NULL) == -EINVAL);
	CHECK(cinder_metal_hsa_alloc(ctx, &g_hsa_fns, 1u, 0u, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hsa_alloc(ctx, &g_hsa_fns, 1u, SIZE_MAX, 0u, &buf) == -EINVAL);
	CHECK(cinder_metal_hsa_alloc(ctx, &g_hsa_fns, 1u,
				     SIZE_MAX - (CINDER_METAL_PAGE_SIZE - 2u),
				     0u, &buf) == -EINVAL);

	bad_hsa = g_hsa_fns;
	bad_hsa.pool_allocate = NULL;
	CHECK(cinder_metal_hsa_alloc(ctx, &bad_hsa, 1u, 16384u, 0u, &buf) == -EINVAL);

	bad_hsa = g_hsa_fns;
	bad_hsa.pool_free = NULL;
	CHECK(cinder_metal_hsa_alloc(ctx, &bad_hsa, 1u, 16384u, 0u, &buf) == -EINVAL);

	CHECK(g_hsa.alloc_count == 0);
	CHECK(g_hsa.free_count == 0);

	printf("  [PASS] adapter_argument_validation\n");
	return 0;
}

int main(void)
{
	cinder_metal_ctx_t *ctx = NULL;
	int rc;

	printf("=== Cinder Stage 2a Metal HIP/HSA Adapters Offline Tests ===\n");

	rc = cinder_metal_ctx_create(&ctx);
	if (rc != 0 || !ctx) {
		fprintf(stderr, "FAIL: cinder_metal_ctx_create returned %d\n", rc);
		return 1;
	}

	if (test_hip_adapter_rounds_up_wraps_and_frees(ctx) != 0 ||
	    test_hip_adapter_zero_leak_on_wrap_failure(ctx) != 0 ||
	    test_hsa_adapter_rounds_up_wraps_and_frees(ctx) != 0 ||
	    test_hsa_adapter_zero_leak_on_wrap_failure(ctx) != 0 ||
	    test_adapter_argument_validation(ctx) != 0) {
		cinder_metal_ctx_destroy(ctx);
		return 1;
	}

	cinder_metal_ctx_destroy(ctx);
	printf("ALL 5 ADAPTER SUITES PASSED\n");
	return 0;
}
