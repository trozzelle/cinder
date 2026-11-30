/*
 * Cinder: test_cinder_slab_pool.c
 *
 * Offline unit + concurrency test suite for the stateful DART Slab Pool
 * module (cinder_slab_pool.c) using a real POSIX shm_open + mmap adapter
 * (zero TinyGPU / mac_linuxgpu dependencies). Runs cleanly under ASan/UBSan.
 */

#include "cinder_slab_pool.h"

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

int main(void)
{
	struct {
		const char *name;
		int (*fn)(void);
	} suites[] = {
		{ "best_fit_and_coalesce",    test_best_fit_and_coalesce },
		{ "disjoint_segments_lookup", test_disjoint_segments_and_lookup },
		{ "error_rollback",           test_error_rollback },
		{ "concurrent_growth",        test_concurrent_dynamic_growth },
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
