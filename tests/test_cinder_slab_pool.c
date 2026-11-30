/*
 * Cinder: test_cinder_slab_pool.c
 *
 * Offline unit + concurrency test suite for the stateful DART Slab Pool
 * module (cinder_slab_pool.c) using a real POSIX shm_open + mmap adapter
 * (zero TinyGPU / mac_linuxgpu dependencies). Runs cleanly under ASan/UBSan.
 */

#include "cinder_slab_pool.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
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

struct fake_slab_adapter {
	atomic_uint      alloc_calls;
	atomic_uint      release_calls;
	uint64_t         next_iova;
	uint64_t         iova_gap;       /* gap between disjoint segments */
	size_t           split_segments; /* 1 = contiguous, >1 = disjoint IOVA segs */
	bool             return_zero_segments;
	int              fail_after;     /* <0 => never fail; >=0 => fail when alloc_calls >= fail_after */
	uint32_t         name_seq;
};

static int fake_alloc_slab(void *ctx, size_t requested_bytes,
			   struct cinder_slab_backing *out)
{
	struct fake_slab_adapter *a = (struct fake_slab_adapter *)ctx;
	unsigned call_no = atomic_fetch_add(&a->alloc_calls, 1);
	if (a->fail_after >= 0 && (int)call_no >= a->fail_after)
		return -1;

	char name[64];
	snprintf(name, sizeof(name), "/cinder_tsp_%d_%u", (int)getpid(), a->name_seq++);
	shm_unlink(name);
	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return -1;
	shm_unlink(name);
	if (ftruncate(fd, (off_t)requested_bytes) != 0) {
		close(fd);
		return -1;
	}
	void *ptr = mmap(NULL, requested_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (ptr == MAP_FAILED) {
		close(fd);
		return -1;
	}

	out->cpu_base = (uint8_t *)ptr;
	out->size     = requested_bytes;
	out->shm_fd   = fd;

	if (a->return_zero_segments) {
		out->nsegments = 0;
		return 0;
	}

	size_t nseg = a->split_segments ? a->split_segments : 1u;
	if (nseg > CINDER_SLAB_MAX_SEGMENTS)
		nseg = CINDER_SLAB_MAX_SEGMENTS;
	size_t seg_len = (requested_bytes / nseg) & ~(CINDER_SLAB_PAGE_SIZE - 1u);
	if (seg_len == 0) {
		nseg = 1;
		seg_len = requested_bytes;
	}

	out->nsegments = nseg;
	for (size_t i = 0; i < nseg; i++) {
		out->segments[i].iova = a->next_iova;
		out->segments[i].len  = seg_len;
		a->next_iova += seg_len + a->iova_gap;
	}
	return 0;
}

static void fake_release_slab(void *ctx, const struct cinder_slab_backing *slab)
{
	struct fake_slab_adapter *a = (struct fake_slab_adapter *)ctx;
	atomic_fetch_add(&a->release_calls, 1);
	if (slab->cpu_base && slab->size > 0)
		munmap(slab->cpu_base, slab->size);
	if (slab->shm_fd >= 0)
		close(slab->shm_fd);
}

/* Suite 1: Best-fit splitting, bidirectional coalescing, zeroing, double-free rejection */
static int test_best_fit_and_coalesce(void)
{
	struct fake_slab_adapter adapter = {
		.next_iova      = 0x10000000ULL,
		.iova_gap       = 0x100000ULL,
		.split_segments = 1,
		.fail_after     = -1,
	};
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &adapter,
		.alloc_slab   = fake_alloc_slab,
		.release_slab = fake_release_slab,
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 1,
		.max_slabs       = 1,
		.slab_size_bytes = 8u * CINDER_SLAB_PAGE_SIZE, /* 128 KiB */
		.page_size       = CINDER_SLAB_PAGE_SIZE,
	};

	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);
	CHECK(pool != NULL);

	/* Allocate 4 chunks: 1p, 2p, 1p, 4p = 8p total */
	void *p1 = NULL, *p2 = NULL, *p3 = NULL, *p4 = NULL;
	uint64_t i1 = 0, i2 = 0, i3 = 0, i4 = 0;
	CHECK(cinder_slab_pool_alloc(pool, 1, &p1, &i1) == 0); /* rounds up to 1 page */
	CHECK(cinder_slab_pool_alloc(pool, 2 * CINDER_SLAB_PAGE_SIZE, &p2, &i2) == 0);
	CHECK(cinder_slab_pool_alloc(pool, CINDER_SLAB_PAGE_SIZE, &p3, &i3) == 0);
	CHECK(cinder_slab_pool_alloc(pool, 4 * CINDER_SLAB_PAGE_SIZE, &p4, &i4) == 0);

	/* Pool is now completely full; next alloc must fail cleanly */
	void *oom = NULL;
	uint64_t i_oom = 0;
	CHECK(cinder_slab_pool_alloc(pool, CINDER_SLAB_PAGE_SIZE, &oom, &i_oom) == -1);

	/* Dirty memory before free, verify zeroing on reuse */
	memset(p1, 0xA5, CINDER_SLAB_PAGE_SIZE);
	memset(p2, 0x5A, 2 * CINDER_SLAB_PAGE_SIZE);

	/* Free p1 (1p) and p3 (1p) and p4 (4p) -> holes of size 1p and 5p (p3+p4 coalesced!) */
	CHECK(cinder_slab_pool_free(pool, p1) == 0);
	CHECK(cinder_slab_pool_free(pool, p1) == -1); /* double-free rejected */
	CHECK(cinder_slab_pool_free(pool, p3) == 0);
	CHECK(cinder_slab_pool_free(pool, p4) == 0);

	/* Best-fit: 1-page request must pick the 1-page hole (p1), not the 5-page hole */
	void *p1_re = NULL;
	uint64_t i1_re = 0;
	CHECK(cinder_slab_pool_alloc(pool, CINDER_SLAB_PAGE_SIZE, &p1_re, &i1_re) == 0);
	CHECK(p1_re == p1);
	CHECK(i1_re == i1);
	for (size_t k = 0; k < CINDER_SLAB_PAGE_SIZE; k++)
		CHECK(((const uint8_t *)p1_re)[k] == 0);

	/* Free p2 (2p) and p1_re (1p) -> all 8 pages coalesce back into one 8-page block */
	CHECK(cinder_slab_pool_free(pool, p2) == 0);
	CHECK(cinder_slab_pool_free(pool, p1_re) == 0);

	void *full = NULL;
	uint64_t i_full = 0;
	CHECK(cinder_slab_pool_alloc(pool, 8 * CINDER_SLAB_PAGE_SIZE, &full, &i_full) == 0);
	CHECK(full == p1);
	CHECK(i_full == i1);
	CHECK(cinder_slab_pool_free(pool, full) == 0);

	struct cinder_slab_pool_stats st;
	cinder_slab_pool_get_stats(pool, &st);
	CHECK(st.pool_bytes == 8 * CINDER_SLAB_PAGE_SIZE);
	CHECK(st.used_bytes == 0);
	CHECK(st.peak_bytes == 8 * CINDER_SLAB_PAGE_SIZE);
	CHECK(st.alloc_count == 6);
	CHECK(st.free_count == 6);
	CHECK(st.slab_count == 1);

	cinder_slab_pool_destroy(pool);
	CHECK(atomic_load(&adapter.release_calls) == 1);
	return 0;
}

/* Suite 2: Non-contiguous IOVA segments never coalesce; VA->slab, slab_fd, address bits */
static int test_disjoint_segments_and_lookup(void)
{
	struct fake_slab_adapter adapter = {
		.next_iova      = 0x0000000100000000ULL, /* > 32-bit, <= 33-bit */
		.iova_gap       = 0x00100000ULL,         /* 1 MiB IOVA gap between adjacent VA halves */
		.split_segments = 2,
		.fail_after     = -1,
	};
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &adapter,
		.alloc_slab   = fake_alloc_slab,
		.release_slab = fake_release_slab,
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 1,
		.max_slabs       = 1,
		.slab_size_bytes = 8u * CINDER_SLAB_PAGE_SIZE, /* two 4-page segments */
	};

	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);

	/* Even though the two 4-page segments are VA-adjacent, their IOVAs have a 1 MiB gap ->
	 * a 5-page contiguous DMA alloc MUST NOT coalesce them and must fail. */
	void *too_big = NULL;
	uint64_t i_big = 0;
	CHECK(cinder_slab_pool_alloc(pool, 5 * CINDER_SLAB_PAGE_SIZE, &too_big, &i_big) == -1);

	void *a = NULL, *b = NULL;
	uint64_t ia = 0, ib = 0;
	CHECK(cinder_slab_pool_alloc(pool, 4 * CINDER_SLAB_PAGE_SIZE, &a, &ia) == 0);
	CHECK(cinder_slab_pool_alloc(pool, 4 * CINDER_SLAB_PAGE_SIZE, &b, &ib) == 0);
	CHECK(cinder_slab_pool_free(pool, a) == 0);
	CHECK(cinder_slab_pool_free(pool, b) == 0);
	/* Still must not coalesce after freeing both */
	CHECK(cinder_slab_pool_alloc(pool, 5 * CINDER_SLAB_PAGE_SIZE, &too_big, &i_big) == -1);

	/* VA -> slab & slab_fd verification */
	uint32_t sid = 99;
	uint64_t off = 0, rem = 0;
	CHECK(cinder_slab_pool_va_to_slab(pool, (uint8_t *)a + 123, &sid, &off, &rem) == 0);
	CHECK(sid == 0);
	CHECK(rem + off == 8u * CINDER_SLAB_PAGE_SIZE);
	CHECK(cinder_slab_pool_va_to_slab(pool, &sid, &sid, &off, &rem) == -1);

	size_t ssz = 0;
	int fd = cinder_slab_pool_slab_fd(pool, 0, &ssz);
	CHECK(fd >= 0);
	CHECK(ssz == 8u * CINDER_SLAB_PAGE_SIZE);
	CHECK(cinder_slab_pool_slab_fd(pool, 1, &ssz) == -1);

	/* Address-bits checks (max_iova_end is ~0x1_0012_0000 -> > 2^32, <= 2^33) */
	CHECK(cinder_slab_pool_supports_bits(pool, 0) == 0);
	CHECK(cinder_slab_pool_supports_bits(pool, 32) == 0);
	CHECK(cinder_slab_pool_supports_bits(pool, 33) == 1);
	CHECK(cinder_slab_pool_supports_bits(pool, 44) == 1);
	CHECK(cinder_slab_pool_supports_bits(pool, 64) == 1);

	cinder_slab_pool_destroy(pool);
	CHECK(atomic_load(&adapter.release_calls) == 1);
	return 0;
}

/* Suite 3: Zero-segment rollback & adapter failure handling */
static int test_error_rollback(void)
{
	/* Case A: adapter returns 0 segments -> pool must release backing and fail create */
	struct fake_slab_adapter zero_seg = {
		.return_zero_segments = true,
		.fail_after           = -1,
	};
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &zero_seg,
		.alloc_slab   = fake_alloc_slab,
		.release_slab = fake_release_slab,
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 1,
		.max_slabs       = 2,
		.slab_size_bytes = 4u * CINDER_SLAB_PAGE_SIZE,
	};
	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == -1);
	CHECK(pool == NULL);
	CHECK(atomic_load(&zero_seg.alloc_calls) == 1);
	CHECK(atomic_load(&zero_seg.release_calls) == 1);

	/* Case B: initial_slabs = 3, adapter fails on slab #2 -> succeeds with 2 slabs */
	struct fake_slab_adapter partial = {
		.next_iova  = 0x20000000ULL,
		.fail_after = 2,
	};
	ops.ctx = &partial;
	cfg.initial_slabs = 3;
	cfg.max_slabs = 4;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);
	struct cinder_slab_pool_stats st;
	cinder_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 2);
	CHECK(st.pool_bytes == 8u * CINDER_SLAB_PAGE_SIZE);
	cinder_slab_pool_destroy(pool);
	CHECK(atomic_load(&partial.release_calls) == 2);

	/* Case C: invalid args rejected cleanly */
	CHECK(cinder_slab_pool_create(&cfg, NULL, &pool) == -1);
	cfg.page_size = 12345; /* non-power-of-two */
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == -1);
	return 0;
}

/* Suite 4: Concurrent dynamic growth (mixed small + oversized requests) */
struct worker_ctx {
	struct cinder_slab_pool *pool;
	size_t                   alloc_size;
	int                      iters;
	atomic_int              *failures;
};

static void *grow_worker(void *arg)
{
	struct worker_ctx *w = (struct worker_ctx *)arg;
	for (int i = 0; i < w->iters; i++) {
		void *ptr = NULL;
		uint64_t iova = 0;
		if (cinder_slab_pool_alloc(w->pool, w->alloc_size, &ptr, &iova) != 0) {
			atomic_fetch_add(w->failures, 1);
			return NULL;
		}
		memset(ptr, 0x3C, w->alloc_size);
		uint32_t sid = 0;
		uint64_t off = 0, rem = 0;
		if (cinder_slab_pool_va_to_slab(w->pool, ptr, &sid, &off, &rem) != 0 ||
		    rem < w->alloc_size) {
			atomic_fetch_add(w->failures, 1);
			(void)cinder_slab_pool_free(w->pool, ptr);
			return NULL;
		}
		if (cinder_slab_pool_free(w->pool, ptr) != 0) {
			atomic_fetch_add(w->failures, 1);
			return NULL;
		}
	}
	return NULL;
}

static int test_concurrent_dynamic_growth(void)
{
	struct fake_slab_adapter adapter = {
		.next_iova      = 0x40000000ULL,
		.iova_gap       = 0x00100000ULL,
		.split_segments = 1,
		.fail_after     = -1,
	};
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &adapter,
		.alloc_slab   = fake_alloc_slab,
		.release_slab = fake_release_slab,
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 1,
		.max_slabs       = 8,
		.slab_size_bytes = 4u * CINDER_SLAB_PAGE_SIZE, /* 64 KiB slabs */
	};

	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);

	/* 6 concurrent threads: 4 small (2p) + 2 oversized (6p > default 4p slab!) */
	atomic_int failures = 0;
	pthread_t tids[6];
	struct worker_ctx w[6];
	for (int i = 0; i < 6; i++) {
		w[i].pool       = pool;
		w[i].alloc_size = (i < 4) ? (2u * CINDER_SLAB_PAGE_SIZE)
					  : (6u * CINDER_SLAB_PAGE_SIZE);
		w[i].iters      = 25;
		w[i].failures   = &failures;
		CHECK(pthread_create(&tids[i], NULL, grow_worker, &w[i]) == 0);
	}
	for (int i = 0; i < 6; i++)
		pthread_join(tids[i], NULL);

	CHECK(atomic_load(&failures) == 0);

	struct cinder_slab_pool_stats st;
	cinder_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count >= 2 && st.slab_count <= 8);
	CHECK(st.used_bytes == 0);
	CHECK(st.alloc_count == 150);
	CHECK(st.free_count == 150);

	size_t expected_releases = st.slab_count;
	cinder_slab_pool_destroy(pool);
	CHECK(atomic_load(&adapter.release_calls) == expected_releases);
	return 0;
}

/* Suite 5: Fragmented dynamic-growth OOM stops after 1 growth attempt */
static int test_fragmented_growth_oom(void)
{
	struct fake_slab_adapter adapter = {
		.next_iova      = 0x60000000ULL,
		.iova_gap       = 0x00100000ULL,
		.split_segments = 2, /* each slab split into 2 disjoint halves */
		.fail_after     = -1,
	};
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &adapter,
		.alloc_slab   = fake_alloc_slab,
		.release_slab = fake_release_slab,
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 1,
		.max_slabs       = 8,
		.slab_size_bytes = 4u * CINDER_SLAB_PAGE_SIZE,
	};

	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);
	CHECK(atomic_load(&adapter.alloc_calls) == 1);

	/* Request 6 pages: growth asks adapter for 6 pages, which splits into two 3-page
	 * segments (max_seg_added = 3p < 6p). Pool must bail immediately after 1 growth
	 * attempt instead of burning through max_slabs = 8. */
	void *big = NULL;
	uint64_t ibig = 0;
	CHECK(cinder_slab_pool_alloc(pool, 6u * CINDER_SLAB_PAGE_SIZE, &big, &ibig) == -1);
	CHECK(atomic_load(&adapter.alloc_calls) == 2);

	struct cinder_slab_pool_stats st;
	cinder_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 2);

	/* Smaller 3-page allocation from the added slab still succeeds cleanly */
	void *p3 = NULL;
	uint64_t i3 = 0;
	CHECK(cinder_slab_pool_alloc(pool, 3u * CINDER_SLAB_PAGE_SIZE, &p3, &i3) == 0);
	CHECK(cinder_slab_pool_free(pool, p3) == 0);

	cinder_slab_pool_destroy(pool);
	CHECK(atomic_load(&adapter.release_calls) == 2);
	return 0;
}

/* Suite 6: iova + len overflow on segment i >= 1 rolls back cleanly with zero leaks */
struct overflow_slab_adapter {
	atomic_uint alloc_calls;
	atomic_uint release_calls;
	unsigned    overflow_on_call;
	uint32_t    name_seq;
};

static int overflow_alloc_slab(void *ctx, size_t requested_bytes,
			       struct cinder_slab_backing *out)
{
	struct overflow_slab_adapter *a = (struct overflow_slab_adapter *)ctx;
	unsigned call_no = atomic_fetch_add(&a->alloc_calls, 1);

	char name[64];
	snprintf(name, sizeof(name), "/cinder_ovf_%d_%u", (int)getpid(), a->name_seq++);
	shm_unlink(name);
	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return -1;
	shm_unlink(name);
	if (ftruncate(fd, (off_t)requested_bytes) != 0) {
		close(fd);
		return -1;
	}
	void *ptr = mmap(NULL, requested_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (ptr == MAP_FAILED) {
		close(fd);
		return -1;
	}

	out->cpu_base = (uint8_t *)ptr;
	out->size     = requested_bytes;
	out->shm_fd   = fd;

	if (call_no == a->overflow_on_call) {
		size_t half = requested_bytes / 2u;
		out->nsegments = 2;
		/* Segment 0 is valid (allocates new_nodes[0]) */
		out->segments[0].iova = 0x10000000ULL;
		out->segments[0].len  = half;
		/* Segment 1 overflows uint64_t iova + len */
		out->segments[1].iova = UINT64_MAX - CINDER_SLAB_PAGE_SIZE + 1ULL;
		out->segments[1].len  = half;
	} else {
		out->nsegments = 1;
		out->segments[0].iova = 0x20000000ULL + (uint64_t)call_no * 0x1000000ULL;
		out->segments[0].len  = requested_bytes;
	}
	return 0;
}

static void overflow_release_slab(void *ctx, const struct cinder_slab_backing *slab)
{
	struct overflow_slab_adapter *a = (struct overflow_slab_adapter *)ctx;
	atomic_fetch_add(&a->release_calls, 1);
	if (slab->cpu_base && slab->size > 0)
		munmap(slab->cpu_base, slab->size);
	if (slab->shm_fd >= 0)
		close(slab->shm_fd);
}

static int test_iova_overflow_rollback(void)
{
	/* Case A: overflow on initial slab creation */
	struct overflow_slab_adapter a0 = { .overflow_on_call = 0 };
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &a0,
		.alloc_slab   = overflow_alloc_slab,
		.release_slab = overflow_release_slab,
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 1,
		.max_slabs       = 2,
		.slab_size_bytes = 4u * CINDER_SLAB_PAGE_SIZE,
	};
	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == -1);
	CHECK(pool == NULL);
	CHECK(atomic_load(&a0.alloc_calls) == 1);
	CHECK(atomic_load(&a0.release_calls) == 1);

	/* Case B: overflow on dynamic growth slab (call #1) */
	struct overflow_slab_adapter a1 = { .overflow_on_call = 1 };
	ops.ctx = &a1;
	cfg.initial_slabs = 1;
	cfg.max_slabs = 3;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);
	CHECK(atomic_load(&a1.alloc_calls) == 1);
	CHECK(atomic_load(&a1.release_calls) == 0);

	void *big = NULL;
	uint64_t ibig = 0;
	CHECK(cinder_slab_pool_alloc(pool, 6u * CINDER_SLAB_PAGE_SIZE, &big, &ibig) == -1);
	CHECK(atomic_load(&a1.alloc_calls) == 2);
	CHECK(atomic_load(&a1.release_calls) == 1); /* rolled-back slab released */

	struct cinder_slab_pool_stats st;
	cinder_slab_pool_get_stats(pool, &st);
	CHECK(st.slab_count == 1);

	cinder_slab_pool_destroy(pool);
	CHECK(atomic_load(&a1.release_calls) == 2);
	return 0;
}

/* Suite 7: Two distinct slabs with contiguous VA+IOVA must NEVER coalesce */
struct adjacent_slab_adapter {
	uint8_t    *region;
	size_t      half_size;
	uint64_t    base_iova;
	atomic_uint alloc_calls;
	atomic_uint release_calls;
	uint32_t    name_seq;
};

static int adjacent_alloc_slab(void *ctx, size_t requested_bytes,
			       struct cinder_slab_backing *out)
{
	struct adjacent_slab_adapter *a = (struct adjacent_slab_adapter *)ctx;
	unsigned idx = atomic_fetch_add(&a->alloc_calls, 1);
	if (idx >= 2 || requested_bytes != a->half_size)
		return -1;

	char name[64];
	snprintf(name, sizeof(name), "/cinder_adj_%d_%u", (int)getpid(), a->name_seq++);
	shm_unlink(name);
	int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
	if (fd < 0)
		return -1;
	shm_unlink(name);

	/*
	 * Place slab 0 at the UPPER half and slab 1 at the LOWER half so that
	 * when slab 1 is prepended to pool->blocks, slab1->next == slab0 with
	 * slab1->cpu + slab1->size == slab0->cpu AND
	 * slab1->iova + slab1->size == slab0->iova.
	 */
	size_t off = (idx == 0) ? a->half_size : 0u;
	out->cpu_base         = a->region + off;
	out->size             = a->half_size;
	out->shm_fd           = fd;
	out->nsegments        = 1;
	out->segments[0].iova = a->base_iova + off;
	out->segments[0].len  = a->half_size;
	return 0;
}

static void adjacent_release_slab(void *ctx, const struct cinder_slab_backing *slab)
{
	struct adjacent_slab_adapter *a = (struct adjacent_slab_adapter *)ctx;
	atomic_fetch_add(&a->release_calls, 1);
	if (slab->shm_fd >= 0)
		close(slab->shm_fd);
}

static int test_cross_slab_never_coalesce(void)
{
	const size_t half = 4u * CINDER_SLAB_PAGE_SIZE;
	uint8_t *region = (uint8_t *)mmap(NULL, 2u * half, PROT_READ | PROT_WRITE,
					  MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(region != MAP_FAILED);

	struct adjacent_slab_adapter adapter = {
		.region    = region,
		.half_size = half,
		.base_iova = 0x50000000ULL,
	};
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &adapter,
		.alloc_slab   = adjacent_alloc_slab,
		.release_slab = adjacent_release_slab,
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 2,
		.max_slabs       = 2,
		.slab_size_bytes = half,
	};

	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);

	/* Allocate both 4-page slabs, verify distinct slab IDs, then free in both orders */
	void *a = NULL, *b = NULL;
	uint64_t ia = 0, ib = 0;
	CHECK(cinder_slab_pool_alloc(pool, half, &a, &ia) == 0);
	CHECK(cinder_slab_pool_alloc(pool, half, &b, &ib) == 0);

	uint32_t sid_a = 99, sid_b = 99;
	CHECK(cinder_slab_pool_va_to_slab(pool, a, &sid_a, NULL, NULL) == 0);
	CHECK(cinder_slab_pool_va_to_slab(pool, b, &sid_b, NULL, NULL) == 0);
	CHECK(sid_a != sid_b);

	/* Free lower then upper (exercises coalesce_with_next on slab1 -> slab0) */
	CHECK(cinder_slab_pool_free(pool, a) == 0);
	CHECK(cinder_slab_pool_free(pool, b) == 0);

	void *span = NULL;
	uint64_t ispan = 0;
	CHECK(cinder_slab_pool_alloc(pool, 5u * CINDER_SLAB_PAGE_SIZE, &span, &ispan) == -1);

	/* Re-alloc and free in reverse order (exercises coalesce_with_next on b->prev) */
	CHECK(cinder_slab_pool_alloc(pool, half, &a, &ia) == 0);
	CHECK(cinder_slab_pool_alloc(pool, half, &b, &ib) == 0);
	CHECK(cinder_slab_pool_free(pool, b) == 0);
	CHECK(cinder_slab_pool_free(pool, a) == 0);
	CHECK(cinder_slab_pool_alloc(pool, 5u * CINDER_SLAB_PAGE_SIZE, &span, &ispan) == -1);

	/* Split lower slab into two 2p blocks: tail block inherits slab_id and still must
	 * not coalesce into slab 0, while the two halves of slab 1 DO coalesce back to 4p. */
	void *s1a = NULL, *s1b = NULL;
	uint64_t is1a = 0, is1b = 0;
	CHECK(cinder_slab_pool_alloc(pool, 2u * CINDER_SLAB_PAGE_SIZE, &s1a, &is1a) == 0);
	CHECK(cinder_slab_pool_alloc(pool, 2u * CINDER_SLAB_PAGE_SIZE, &s1b, &is1b) == 0);
	CHECK(cinder_slab_pool_free(pool, s1b) == 0);
	CHECK(cinder_slab_pool_alloc(pool, 5u * CINDER_SLAB_PAGE_SIZE, &span, &ispan) == -1);
	CHECK(cinder_slab_pool_free(pool, s1a) == 0);
	CHECK(cinder_slab_pool_alloc(pool, 5u * CINDER_SLAB_PAGE_SIZE, &span, &ispan) == -1);
	CHECK(cinder_slab_pool_alloc(pool, half, &a, &ia) == 0);
	CHECK(cinder_slab_pool_free(pool, a) == 0);

	cinder_slab_pool_destroy(pool);
	CHECK(atomic_load(&adapter.release_calls) == 2);
	CHECK(munmap(region, 2u * half) == 0);
	return 0;
}

/* Suite 8: Edge cases (size == 0, SIZE_MAX, free(interior_ptr)) & default release_slab == NULL */
static int test_edge_cases_and_default_teardown(void)
{
	struct fake_slab_adapter adapter = {
		.next_iova      = 0x70000000ULL,
		.iova_gap       = 0x00100000ULL,
		.split_segments = 1,
		.fail_after     = -1,
	};
	struct cinder_slab_allocator_ops ops = {
		.ctx          = &adapter,
		.alloc_slab   = fake_alloc_slab,
		.release_slab = NULL, /* exercise default munmap + close teardown */
	};
	struct cinder_slab_pool_config cfg = {
		.initial_slabs   = 1,
		.max_slabs       = 1,
		.slab_size_bytes = 4u * CINDER_SLAB_PAGE_SIZE,
	};

	struct cinder_slab_pool *pool = NULL;
	CHECK(cinder_slab_pool_create(&cfg, &ops, &pool) == 0);

	int fd0 = cinder_slab_pool_slab_fd(pool, 0, NULL);
	CHECK(fd0 >= 0);

	void *p = NULL;
	uint64_t iova = 0;
	/* Zero and overflowing sizes rejected cleanly */
	CHECK(cinder_slab_pool_alloc(pool, 0, &p, &iova) == -1);
	CHECK(cinder_slab_pool_alloc(pool, SIZE_MAX, &p, &iova) == -1);
	CHECK(cinder_slab_pool_alloc(pool, SIZE_MAX - CINDER_SLAB_PAGE_SIZE + 2u, &p, &iova) == -1);

	/* Allocate 2 pages; freeing any interior pointer must be rejected */
	CHECK(cinder_slab_pool_alloc(pool, 2u * CINDER_SLAB_PAGE_SIZE, &p, &iova) == 0);
	CHECK(cinder_slab_pool_free(pool, (uint8_t *)p + 64) == -1);
	CHECK(cinder_slab_pool_free(pool, (uint8_t *)p + CINDER_SLAB_PAGE_SIZE) == -1);

	struct cinder_slab_pool_stats st;
	cinder_slab_pool_get_stats(pool, &st);
	CHECK(st.used_bytes == 2u * CINDER_SLAB_PAGE_SIZE);

	CHECK(cinder_slab_pool_free(pool, p) == 0);
	cinder_slab_pool_get_stats(pool, &st);
	CHECK(st.used_bytes == 0);

	/* Default teardown unmaps cpu_base and closes shm_fd */
	cinder_slab_pool_destroy(pool);
	errno = 0;
	CHECK(fcntl(fd0, F_GETFD) == -1 && errno == EBADF);
	return 0;
}

int main(void)
{
	struct {
		const char *name;
		int (*fn)(void);
	} suites[] = {
		{ "best_fit_and_coalesce",       test_best_fit_and_coalesce },
		{ "disjoint_segments_lookup",    test_disjoint_segments_and_lookup },
		{ "error_rollback",              test_error_rollback },
		{ "concurrent_growth",           test_concurrent_dynamic_growth },
		{ "fragmented_growth_oom",       test_fragmented_growth_oom },
		{ "iova_overflow_rollback",      test_iova_overflow_rollback },
		{ "cross_slab_never_coalesce",   test_cross_slab_never_coalesce },
		{ "edge_cases_default_teardown", test_edge_cases_and_default_teardown },
	};

	for (size_t i = 0; i < sizeof(suites) / sizeof(suites[0]); i++) {
		if (suites[i].fn() != 0) {
			fprintf(stderr, "[FAIL] %s\n", suites[i].name);
			return 1;
		}
		fprintf(stderr, "[PASS] %s\n", suites[i].name);
	}
	fprintf(stderr, "ALL %zu CINDER SLAB POOL SUITES PASSED\n",
		sizeof(suites) / sizeof(suites[0]));
	return 0;
}
