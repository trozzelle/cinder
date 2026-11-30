/*
 * Cinder Stage 2a: test_cinder_metal_ring.c
 *
 * Offline unit + 2-thread 100k-handoff stress test suite for cinder_metal_ring.
 * Pure C11 with zero Metal/HIP/HSA/mac_linuxgpu dependencies; runs cleanly
 * under plain, ASan+UBSan, and TSan builds.
 */

#include "cinder_metal_ring.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHECK(cond)                                                             \
	do {                                                                    \
		if (!(cond)) {                                                  \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, \
				#cond);                                         \
			return 1;                                               \
		}                                                               \
	} while (0)

struct mock_ops_ctx {
	int      retain_rc;
	int      retain_calls;
	int      release_calls;
	int      sync_calls;
	int      sync_fail_once_rc;
	uint32_t last_sync_dir;
	size_t   last_sync_offset;
	size_t   last_sync_bytes;
};

static int mock_retain(void *ctx)
{
	struct mock_ops_ctx *m = (struct mock_ops_ctx *)ctx;
	m->retain_calls++;
	return m->retain_rc;
}

static void mock_release(void *ctx)
{
	struct mock_ops_ctx *m = (struct mock_ops_ctx *)ctx;
	m->release_calls++;
}

static int mock_sync(void *ctx, uint32_t direction, size_t offset, size_t bytes)
{
	struct mock_ops_ctx *m = (struct mock_ops_ctx *)ctx;
	m->sync_calls++;
	m->last_sync_dir    = direction;
	m->last_sync_offset = offset;
	m->last_sync_bytes  = bytes;
	if (m->sync_fail_once_rc != 0) {
		int rc = m->sync_fail_once_rc;
		m->sync_fail_once_rc = 0;
		return rc;
	}
	return 0;
}

static uint64_t monotonic_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Suite 1: validation_and_overflow */
static int test_validation_and_overflow(void)
{
	cinder_metal_ring_t *ring = NULL;
	struct cinder_metal_ring_slot slot;

	/* NULL out_ring */
	CHECK(cinder_metal_ring_create(1u, CINDER_METAL_PAGE_SIZE,
				       CINDER_METAL_PAGE_SIZE, NULL, NULL,
				       NULL) == -EINVAL);

	/* slot_count == 0 and slot_count > MAX */
	CHECK(cinder_metal_ring_create(0u, CINDER_METAL_PAGE_SIZE,
				       CINDER_METAL_PAGE_SIZE, NULL, NULL,
				       &ring) == -EINVAL);
	CHECK(ring == NULL);
	CHECK(cinder_metal_ring_create(CINDER_METAL_RING_MAX_SLOTS + 1u,
				       CINDER_METAL_PAGE_SIZE,
				       (size_t)(CINDER_METAL_RING_MAX_SLOTS + 1u) *
					       CINDER_METAL_PAGE_SIZE,
				       NULL, NULL, &ring) == -EINVAL);
	CHECK(ring == NULL);

	/* slot_stride == 0 and unaligned strides */
	CHECK(cinder_metal_ring_create(1u, 0u, CINDER_METAL_PAGE_SIZE, NULL,
				       NULL, &ring) == -EINVAL);
	CHECK(cinder_metal_ring_create(1u, 1u, CINDER_METAL_PAGE_SIZE, NULL,
				       NULL, &ring) == -EINVAL);
	CHECK(cinder_metal_ring_create(1u, 4096u, CINDER_METAL_PAGE_SIZE, NULL,
				       NULL, &ring) == -EINVAL);
	CHECK(cinder_metal_ring_create(1u, CINDER_METAL_PAGE_SIZE + 1u,
				       2u * CINDER_METAL_PAGE_SIZE, NULL, NULL,
				       &ring) == -EINVAL);
	CHECK(cinder_metal_ring_create(1u, CINDER_METAL_PAGE_SIZE + 4096u,
				       2u * CINDER_METAL_PAGE_SIZE, NULL, NULL,
				       &ring) == -EINVAL);

	/* slot_count * slot_stride > arena_size */
	CHECK(cinder_metal_ring_create(4u, CINDER_METAL_PAGE_SIZE, 0u, NULL,
				       NULL, &ring) == -EINVAL);
	CHECK(cinder_metal_ring_create(4u, CINDER_METAL_PAGE_SIZE,
				       3u * CINDER_METAL_PAGE_SIZE, NULL, NULL,
				       &ring) == -EINVAL);
	CHECK(cinder_metal_ring_create(4u, CINDER_METAL_PAGE_SIZE,
				       4u * CINDER_METAL_PAGE_SIZE - 1u, NULL,
				       NULL, &ring) == -EINVAL);

	/* SIZE_MAX multiplication overflow */
	size_t huge_stride_half = (SIZE_MAX / 2u) & ~(size_t)(CINDER_METAL_PAGE_SIZE - 1u);
	CHECK(cinder_metal_ring_create(4u, huge_stride_half, SIZE_MAX, NULL,
				       NULL, &ring) == -EINVAL);
	size_t huge_stride_16 = ((SIZE_MAX / 16u) + CINDER_METAL_PAGE_SIZE) &
				~(size_t)(CINDER_METAL_PAGE_SIZE - 1u);
	CHECK(cinder_metal_ring_create(16u, huge_stride_16, SIZE_MAX, NULL,
				       NULL, &ring) == -EINVAL);

	/* NULL ring / out_slot checks on API entrypoints */
	CHECK(cinder_metal_ring_destroy(NULL) == -EINVAL);
	CHECK(cinder_metal_ring_reset(NULL) == -EINVAL);
	CHECK(cinder_metal_ring_acquire_write(NULL, 0u, &slot) == -EINVAL);
	CHECK(cinder_metal_ring_acquire_read(NULL, 0u, &slot) == -EINVAL);
	CHECK(cinder_metal_ring_publish(NULL, 0u, 0u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					0u) == -EINVAL);
	CHECK(cinder_metal_ring_release_read(NULL, 0u) == -EINVAL);

	/* Max-slot boundary succeeds cleanly */
	CHECK(cinder_metal_ring_create(CINDER_METAL_RING_MAX_SLOTS,
				       CINDER_METAL_PAGE_SIZE,
				       (size_t)CINDER_METAL_RING_MAX_SLOTS *
					       CINDER_METAL_PAGE_SIZE,
				       NULL, NULL, &ring) == 0);
	CHECK(ring != NULL);
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, NULL) == -EINVAL);
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, NULL) == -EINVAL);
	CHECK(cinder_metal_ring_destroy(ring) == 0);

	return 0;
}

/* Suite 2: single_slot_ping_pong */
static int test_single_slot_ping_pong(void)
{
	struct mock_ops_ctx mctx;
	memset(&mctx, 0, sizeof(mctx));
	struct cinder_metal_ring_ops ops = {
		.retain  = mock_retain,
		.release = mock_release,
		.sync    = mock_sync,
	};

	cinder_metal_ring_t *ring = NULL;
	CHECK(cinder_metal_ring_create(1u, CINDER_METAL_PAGE_SIZE,
				       CINDER_METAL_PAGE_SIZE, &ops, &mctx,
				       &ring) == 0);
	CHECK(mctx.retain_calls == 1);
	CHECK(mctx.release_calls == 0);

	/* Round 1: Metal -> R9700 */
	struct cinder_metal_ring_slot wslot;
	memset(&wslot, 0xAA, sizeof(wslot));
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(wslot.slot_index == 0u);
	CHECK(wslot.byte_offset == 0u);
	CHECK(wslot.capacity == CINDER_METAL_PAGE_SIZE);
	CHECK(wslot.payload_bytes == 0u);
	CHECK(wslot.seq == 0u);
	CHECK(wslot.tag == 0u);
	CHECK(wslot.direction == 0u);

	/* Second acquire_write while slot is busy -> -EAGAIN */
	struct cinder_metal_ring_slot dummy;
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &dummy) == -EAGAIN);
	/* Not published yet -> acquire_read returns -EAGAIN */
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &dummy) == -EAGAIN);

	CHECK(cinder_metal_ring_publish(ring, wslot.slot_index, 4096u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					0x1122334455667788ULL) == 0);
	CHECK(mctx.sync_calls == 1);
	CHECK(mctx.last_sync_dir == CINDER_METAL_DIR_METAL_TO_R9700);
	CHECK(mctx.last_sync_offset == 0u);
	CHECK(mctx.last_sync_bytes == 4096u);

	struct cinder_metal_ring_slot rslot;
	memset(&rslot, 0, sizeof(rslot));
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &rslot) == 0);
	CHECK(rslot.slot_index == 0u);
	CHECK(rslot.byte_offset == 0u);
	CHECK(rslot.capacity == CINDER_METAL_PAGE_SIZE);
	CHECK(rslot.payload_bytes == 4096u);
	CHECK(rslot.seq == 1u);
	CHECK(rslot.tag == 0x1122334455667788ULL);
	CHECK(rslot.direction == CINDER_METAL_DIR_METAL_TO_R9700);

	/* Still held by consumer -> acquire_write returns -EAGAIN */
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &dummy) == -EAGAIN);

	CHECK(cinder_metal_ring_release_read(ring, rslot.slot_index) == 0);

	/* Round 2: R9700 -> Metal, full capacity payload, monotonic seq == 2 */
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(wslot.slot_index == 0u);
	CHECK(cinder_metal_ring_publish(ring, wslot.slot_index,
					CINDER_METAL_PAGE_SIZE,
					CINDER_METAL_DIR_R9700_TO_METAL,
					42ULL) == 0);
	CHECK(mctx.sync_calls == 2);
	CHECK(mctx.last_sync_dir == CINDER_METAL_DIR_R9700_TO_METAL);
	CHECK(mctx.last_sync_offset == 0u);
	CHECK(mctx.last_sync_bytes == CINDER_METAL_PAGE_SIZE);

	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &rslot) == 0);
	CHECK(rslot.slot_index == 0u);
	CHECK(rslot.byte_offset == 0u);
	CHECK(rslot.payload_bytes == CINDER_METAL_PAGE_SIZE);
	CHECK(rslot.seq == 2u);
	CHECK(rslot.tag == 42ULL);
	CHECK(rslot.direction == CINDER_METAL_DIR_R9700_TO_METAL);
	CHECK(cinder_metal_ring_release_read(ring, rslot.slot_index) == 0);

	CHECK(cinder_metal_ring_destroy(ring) == 0);
	CHECK(mctx.release_calls == 1);
	return 0;
}

/* Suite 3: multi_slot_fifo_and_bounds */
static int test_multi_slot_fifo_and_bounds(void)
{
	const uint32_t N      = 4u;
	const size_t   stride = 2u * CINDER_METAL_PAGE_SIZE;
	cinder_metal_ring_t *ring = NULL;

	CHECK(cinder_metal_ring_create(N, stride, (size_t)N * stride, NULL,
				       NULL, &ring) == 0);

	struct cinder_metal_ring_slot wslots[4];
	for (uint32_t i = 0u; i < N; i++) {
		CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslots[i]) == 0);
		CHECK(wslots[i].slot_index == i);
		CHECK(wslots[i].byte_offset == (size_t)i * stride);
		CHECK(wslots[i].capacity == stride);
	}

	/* 5th acquire_write on full ring -> -EAGAIN */
	struct cinder_metal_ring_slot extra;
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &extra) == -EAGAIN);

	/* Bounds & direction validation */
	CHECK(cinder_metal_ring_publish(ring, 0u, stride + 1u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					1u) == -EINVAL);
	CHECK(cinder_metal_ring_publish(ring, 0u, 1024u, 0u, 1u) == -EINVAL);
	CHECK(cinder_metal_ring_publish(ring, 0u, 1024u, 99u, 1u) == -EINVAL);
	CHECK(cinder_metal_ring_publish(ring, N, 1024u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					1u) == -EINVAL);
	CHECK(cinder_metal_ring_release_read(ring, N) == -EINVAL);

	/* Out-of-state release_read on PRODUCER_WRITING */
	CHECK(cinder_metal_ring_release_read(ring, 0u) == -EINVAL);

	/* Publish all 4 slots in order */
	for (uint32_t i = 0u; i < N; i++) {
		uint32_t dir = (i & 1u) ? CINDER_METAL_DIR_R9700_TO_METAL
					: CINDER_METAL_DIR_METAL_TO_R9700;
		CHECK(cinder_metal_ring_publish(ring, i, (size_t)(i + 1u) * 1024u,
						dir, 100ULL + i) == 0);
	}

	/* Out-of-state publish / release_read on READY */
	CHECK(cinder_metal_ring_publish(ring, 0u, 1024u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					0u) == -EINVAL);
	CHECK(cinder_metal_ring_release_read(ring, 0u) == -EINVAL);

	/* Drain all 4 in strict FIFO order */
	struct cinder_metal_ring_slot rslots[4];
	for (uint32_t i = 0u; i < N; i++) {
		uint32_t expected_dir = (i & 1u)
						? CINDER_METAL_DIR_R9700_TO_METAL
						: CINDER_METAL_DIR_METAL_TO_R9700;
		CHECK(cinder_metal_ring_acquire_read(ring, 0u, &rslots[i]) == 0);
		CHECK(rslots[i].slot_index == i);
		CHECK(rslots[i].byte_offset == (size_t)i * stride);
		CHECK(rslots[i].capacity == stride);
		CHECK(rslots[i].payload_bytes == (size_t)(i + 1u) * 1024u);
		CHECK(rslots[i].seq == (uint64_t)(i + 1u));
		CHECK(rslots[i].tag == 100ULL + i);
		CHECK(rslots[i].direction == expected_dir);
	}

	/* 5th acquire_read on empty ring -> -EAGAIN */
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &extra) == -EAGAIN);

	/* Out-of-state publish on CONSUMER_READING */
	CHECK(cinder_metal_ring_publish(ring, 0u, 1024u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					0u) == -EINVAL);

	/* Release all 4 slots */
	for (uint32_t i = 0u; i < N; i++)
		CHECK(cinder_metal_ring_release_read(ring, i) == 0);

	/* Out-of-state publish / release_read on FREE */
	CHECK(cinder_metal_ring_release_read(ring, 0u) == -EINVAL);
	CHECK(cinder_metal_ring_publish(ring, 0u, 1024u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					0u) == -EINVAL);

	/* Strict FIFO check with out-of-order publish (slot 1 published before slot 0) */
	struct cinder_metal_ring_slot a0, a1, r0, r1;
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &a0) == 0);
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &a1) == 0);
	CHECK(a0.slot_index == 0u && a1.slot_index == 1u);

	CHECK(cinder_metal_ring_publish(ring, a1.slot_index, 512u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					201ULL) == 0);
	/* read_head is 0, which is still PRODUCER_WRITING -> must NOT leapfrog to slot 1 */
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &r0) == -EAGAIN);

	CHECK(cinder_metal_ring_publish(ring, a0.slot_index, 256u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					200ULL) == 0);
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &r0) == 0);
	CHECK(r0.slot_index == 0u && r0.tag == 200ULL && r0.payload_bytes == 256u);
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &r1) == 0);
	CHECK(r1.slot_index == 1u && r1.tag == 201ULL && r1.payload_bytes == 512u);

	CHECK(cinder_metal_ring_release_read(ring, r0.slot_index) == 0);
	CHECK(cinder_metal_ring_release_read(ring, r1.slot_index) == 0);
	CHECK(cinder_metal_ring_destroy(ring) == 0);
	return 0;
}

/* Suite 4: timeout_behavior */
static int test_timeout_behavior(void)
{
	cinder_metal_ring_t *ring = NULL;
	struct cinder_metal_ring_slot slot;
	const uint64_t wait_ns = 5000000ULL; /* 5 ms */
	const uint64_t min_ns  = 4000000ULL; /* 4 ms */

	CHECK(cinder_metal_ring_create(2u, CINDER_METAL_PAGE_SIZE,
				       2u * CINDER_METAL_PAGE_SIZE, NULL, NULL,
				       &ring) == 0);

	/* Empty ring: acquire_read times out */
	uint64_t t0 = monotonic_ns();
	int rc = cinder_metal_ring_acquire_read(ring, wait_ns, &slot);
	uint64_t dt = monotonic_ns() - t0;
	CHECK(rc == -ETIMEDOUT);
	CHECK(dt >= min_ns);

	/* Fill both slots */
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &slot) == 0);
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &slot) == 0);

	/* Full ring: acquire_write times out */
	t0 = monotonic_ns();
	rc = cinder_metal_ring_acquire_write(ring, wait_ns, &slot);
	dt = monotonic_ns() - t0;
	CHECK(rc == -ETIMEDOUT);
	CHECK(dt >= min_ns);

	CHECK(cinder_metal_ring_reset(ring) == 0);
	CHECK(cinder_metal_ring_destroy(ring) == 0);
	return 0;
}

/* Suite 5: destroy_busy_and_reset */
static int test_destroy_busy_and_reset(void)
{
	struct mock_ops_ctx mctx;
	memset(&mctx, 0, sizeof(mctx));
	struct cinder_metal_ring_ops ops = {
		.retain  = mock_retain,
		.release = mock_release,
		.sync    = mock_sync,
	};

	/* ops->retain failure rolls back cleanly without calling release or leaking */
	mctx.retain_rc = -EIO;
	cinder_metal_ring_t *ring = NULL;
	CHECK(cinder_metal_ring_create(2u, CINDER_METAL_PAGE_SIZE,
				       2u * CINDER_METAL_PAGE_SIZE, &ops, &mctx,
				       &ring) == -EIO);
	CHECK(ring == NULL);
	CHECK(mctx.retain_calls == 1);
	CHECK(mctx.release_calls == 0);

	/* Normal create */
	memset(&mctx, 0, sizeof(mctx));
	CHECK(cinder_metal_ring_create(2u, CINDER_METAL_PAGE_SIZE,
				       2u * CINDER_METAL_PAGE_SIZE, &ops, &mctx,
				       &ring) == 0);
	CHECK(mctx.retain_calls == 1);

	struct cinder_metal_ring_slot wslot, rslot;

	/* PRODUCER_WRITING -> -EBUSY, no release */
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(cinder_metal_ring_destroy(ring) == -EBUSY);
	CHECK(mctx.release_calls == 0);

	/* READY -> -EBUSY, no release */
	CHECK(cinder_metal_ring_publish(ring, wslot.slot_index, 64u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					1u) == 0);
	CHECK(cinder_metal_ring_destroy(ring) == -EBUSY);
	CHECK(mctx.release_calls == 0);

	/* CONSUMER_READING -> -EBUSY, no release */
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &rslot) == 0);
	CHECK(cinder_metal_ring_destroy(ring) == -EBUSY);
	CHECK(mctx.release_calls == 0);

	/* Also claim second slot so both slots are non-FREE */
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(cinder_metal_ring_destroy(ring) == -EBUSY);
	CHECK(mctx.release_calls == 0);

	/* Reset clears all slots and heads */
	CHECK(cinder_metal_ring_reset(ring) == 0);

	/* Confirm write_head reset to 0, then reset again and destroy */
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(wslot.slot_index == 0u);
	CHECK(cinder_metal_ring_reset(ring) == 0);

	CHECK(cinder_metal_ring_destroy(ring) == 0);
	CHECK(mctx.release_calls == 1);
	return 0;
}

/* Suite 6: sync_failure_keeps_writer_ownership */
static int test_sync_failure_keeps_writer_ownership(void)
{
	struct mock_ops_ctx mctx;
	memset(&mctx, 0, sizeof(mctx));
	mctx.sync_fail_once_rc = -EIO;

	struct cinder_metal_ring_ops ops = {
		.retain  = mock_retain,
		.release = mock_release,
		.sync    = mock_sync,
	};

	cinder_metal_ring_t *ring = NULL;
	CHECK(cinder_metal_ring_create(2u, CINDER_METAL_PAGE_SIZE,
				       2u * CINDER_METAL_PAGE_SIZE, &ops, &mctx,
				       &ring) == 0);

	struct cinder_metal_ring_slot wslot, rslot;
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(wslot.slot_index == 0u);

	/* First publish fails in ops->sync with -EIO */
	CHECK(cinder_metal_ring_publish(ring, 0u, 2048u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					0xCAFEULL) == -EIO);
	CHECK(mctx.sync_calls == 1);

	/* Slot must remain PRODUCER_WRITING: not readable, not free */
	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &rslot) == -EAGAIN);
	CHECK(cinder_metal_ring_destroy(ring) == -EBUSY);
	CHECK(mctx.release_calls == 0);

	/* Retry publish succeeds */
	CHECK(cinder_metal_ring_publish(ring, 0u, 2048u,
					CINDER_METAL_DIR_METAL_TO_R9700,
					0xCAFEULL) == 0);
	CHECK(mctx.sync_calls == 2);

	CHECK(cinder_metal_ring_acquire_read(ring, 0u, &rslot) == 0);
	CHECK(rslot.slot_index == 0u);
	CHECK(rslot.seq == 1u);
	CHECK(rslot.tag == 0xCAFEULL);
	CHECK(rslot.payload_bytes == 2048u);
	CHECK(cinder_metal_ring_release_read(ring, rslot.slot_index) == 0);

	/* Also verify reset recovers cleanly from a sync failure without retry */
	mctx.sync_fail_once_rc = -EIO;
	CHECK(cinder_metal_ring_acquire_write(ring, 0u, &wslot) == 0);
	CHECK(cinder_metal_ring_publish(ring, wslot.slot_index, 128u,
					CINDER_METAL_DIR_R9700_TO_METAL,
					0xBEEFULL) == -EIO);
	CHECK(cinder_metal_ring_reset(ring) == 0);
	CHECK(cinder_metal_ring_destroy(ring) == 0);
	CHECK(mctx.release_calls == 1);
	return 0;
}

/* Suite 7: two_thread_stress_100k */
#define STRESS_HANDOFFS 100000u
#define STRESS_SLOTS    4u
#define STRESS_WORDS    8u

struct stress_ctx {
	cinder_metal_ring_t *ring;
	uint8_t             *arena;
	atomic_uint_fast64_t sync_count;
	int                  prod_err;
	int                  cons_err;
};

static int stress_sync(void *ctx, uint32_t direction, size_t offset, size_t bytes)
{
	struct stress_ctx *sc = (struct stress_ctx *)ctx;
	(void)direction;
	(void)offset;
	(void)bytes;
	atomic_fetch_add_explicit(&sc->sync_count, 1u, memory_order_relaxed);
	return 0;
}

static uint64_t stress_word_digest(uint64_t iter, uint32_t slot_idx, uint32_t w)
{
	uint64_t x = (iter + 1ULL) * 0x9E3779B97F4A7C15ULL;
	x ^= ((uint64_t)slot_idx << 48) | ((uint64_t)w << 32) | 0xA5A55A5AULL;
	x ^= x >> 30;
	x *= 0xBF58476D1CE4E5B9ULL;
	x ^= x >> 27;
	return x;
}

static void *stress_producer_thread(void *arg)
{
	struct stress_ctx *sc = (struct stress_ctx *)arg;
	const uint64_t timeout_ns = 5000000000ULL; /* 5 s */

	for (uint64_t iter = 0; iter < STRESS_HANDOFFS; iter++) {
		struct cinder_metal_ring_slot slot;
		int rc = cinder_metal_ring_acquire_write(sc->ring, timeout_ns, &slot);
		if (rc != 0) {
			fprintf(stderr, "producer acquire_write iter=%llu rc=%d\n",
				(unsigned long long)iter, rc);
			sc->prod_err = rc;
			return NULL;
		}

		uint64_t *words = (uint64_t *)(sc->arena + slot.byte_offset);
		for (uint32_t w = 0; w < STRESS_WORDS; w++)
			words[w] = stress_word_digest(iter, slot.slot_index, w);

		/* Also stamp the final uint64_t of the 16 KiB slot to verify stride bounds */
		uint64_t *tail_word = (uint64_t *)(sc->arena + slot.byte_offset +
						   CINDER_METAL_PAGE_SIZE -
						   sizeof(uint64_t));
		*tail_word = stress_word_digest(iter, slot.slot_index, 0xFFFFu);

		uint32_t dir = (iter & 1u) ? CINDER_METAL_DIR_R9700_TO_METAL
					   : CINDER_METAL_DIR_METAL_TO_R9700;
		uint64_t tag = (iter << 8) | (uint64_t)slot.slot_index;

		rc = cinder_metal_ring_publish(sc->ring, slot.slot_index,
					       CINDER_METAL_PAGE_SIZE, dir, tag);
		if (rc != 0) {
			fprintf(stderr, "producer publish iter=%llu rc=%d\n",
				(unsigned long long)iter, rc);
			sc->prod_err = rc;
			return NULL;
		}
	}
	return NULL;
}

static void *stress_consumer_thread(void *arg)
{
	struct stress_ctx *sc = (struct stress_ctx *)arg;
	const uint64_t timeout_ns = 5000000000ULL; /* 5 s */

	for (uint64_t iter = 0; iter < STRESS_HANDOFFS; iter++) {
		struct cinder_metal_ring_slot slot;
		int rc = cinder_metal_ring_acquire_read(sc->ring, timeout_ns, &slot);
		if (rc != 0) {
			fprintf(stderr, "consumer acquire_read iter=%llu rc=%d\n",
				(unsigned long long)iter, rc);
			sc->cons_err = rc;
			return NULL;
		}

		uint32_t expected_slot = (uint32_t)(iter % STRESS_SLOTS);
		uint32_t expected_dir  = (iter & 1u)
						 ? CINDER_METAL_DIR_R9700_TO_METAL
						 : CINDER_METAL_DIR_METAL_TO_R9700;
		uint64_t expected_tag  = (iter << 8) | (uint64_t)expected_slot;

		if (slot.slot_index != expected_slot ||
		    slot.byte_offset != (size_t)expected_slot * CINDER_METAL_PAGE_SIZE ||
		    slot.capacity != CINDER_METAL_PAGE_SIZE ||
		    slot.payload_bytes != CINDER_METAL_PAGE_SIZE ||
		    slot.seq != iter + 1ULL ||
		    slot.tag != expected_tag ||
		    slot.direction != expected_dir) {
			fprintf(stderr,
				"consumer metadata mismatch iter=%llu seq=%llu tag=%llu\n",
				(unsigned long long)iter,
				(unsigned long long)slot.seq,
				(unsigned long long)slot.tag);
			sc->cons_err = -EPROTO;
			return NULL;
		}

		const uint64_t *words = (const uint64_t *)(sc->arena + slot.byte_offset);
		for (uint32_t w = 0; w < STRESS_WORDS; w++) {
			uint64_t exp = stress_word_digest(iter, slot.slot_index, w);
			if (words[w] != exp) {
				fprintf(stderr,
					"consumer payload mismatch iter=%llu w=%u\n",
					(unsigned long long)iter, w);
				sc->cons_err = -EILSEQ;
				return NULL;
			}
		}

		const uint64_t *tail_word =
			(const uint64_t *)(sc->arena + slot.byte_offset +
					   CINDER_METAL_PAGE_SIZE -
					   sizeof(uint64_t));
		if (*tail_word != stress_word_digest(iter, slot.slot_index, 0xFFFFu)) {
			fprintf(stderr, "consumer tail mismatch iter=%llu\n",
				(unsigned long long)iter);
			sc->cons_err = -EILSEQ;
			return NULL;
		}

		rc = cinder_metal_ring_release_read(sc->ring, slot.slot_index);
		if (rc != 0) {
			fprintf(stderr, "consumer release_read iter=%llu rc=%d\n",
				(unsigned long long)iter, rc);
			sc->cons_err = rc;
			return NULL;
		}
	}
	return NULL;
}

static int test_two_thread_stress_100k(void)
{
	const size_t arena_size = (size_t)STRESS_SLOTS * CINDER_METAL_PAGE_SIZE;
	uint8_t *arena = calloc(1u, arena_size);
	CHECK(arena != NULL);

	struct stress_ctx sc;
	memset(&sc, 0, sizeof(sc));
	sc.arena = arena;
	atomic_init(&sc.sync_count, 0u);

	struct cinder_metal_ring_ops ops = {
		.retain  = NULL,
		.release = NULL,
		.sync    = stress_sync,
	};

	CHECK(cinder_metal_ring_create(STRESS_SLOTS, CINDER_METAL_PAGE_SIZE,
				       arena_size, &ops, &sc, &sc.ring) == 0);

	pthread_t prod, cons;
	CHECK(pthread_create(&prod, NULL, stress_producer_thread, &sc) == 0);
	CHECK(pthread_create(&cons, NULL, stress_consumer_thread, &sc) == 0);

	CHECK(pthread_join(prod, NULL) == 0);
	CHECK(pthread_join(cons, NULL) == 0);

	CHECK(sc.prod_err == 0);
	CHECK(sc.cons_err == 0);
	CHECK(atomic_load(&sc.sync_count) == STRESS_HANDOFFS);

	CHECK(cinder_metal_ring_destroy(sc.ring) == 0);
	free(arena);
	return 0;
}

int main(void)
{
	struct {
		const char *name;
		int (*fn)(void);
	} suites[] = {
		{ "validation_and_overflow",            test_validation_and_overflow },
		{ "single_slot_ping_pong",              test_single_slot_ping_pong },
		{ "multi_slot_fifo_and_bounds",         test_multi_slot_fifo_and_bounds },
		{ "timeout_behavior",                   test_timeout_behavior },
		{ "destroy_busy_and_reset",             test_destroy_busy_and_reset },
		{ "sync_failure_keeps_writer_ownership", test_sync_failure_keeps_writer_ownership },
		{ "two_thread_stress_100k",             test_two_thread_stress_100k },
	};

	int failed = 0;
	for (size_t i = 0; i < sizeof(suites) / sizeof(suites[0]); i++) {
		int rc = suites[i].fn();
		printf("[%s] %s\n", rc == 0 ? "PASS" : "FAIL", suites[i].name);
		if (rc != 0)
			failed++;
	}

	printf("cinder_metal_ring: %zu/%zu suites passed\n",
	       (sizeof(suites) / sizeof(suites[0])) - (size_t)failed,
	       sizeof(suites) / sizeof(suites[0]));
	return failed == 0 ? 0 : 1;
}
