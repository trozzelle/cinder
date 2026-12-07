/*
 * Offline interface tests for the deepened Cinder Wire v2 module.
 *
 * Exercises cinder_wire.c end-to-end with zero GPU hardware, zero TinyGPU.app,
 * and zero mac_linuxgpu headers using socketpair(AF_UNIX, SOCK_STREAM) and a
 * real shm_open() + mmap() fake DART Slab Pool adapter.
 */

#include "cinder_wire.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
		g_failures++; \
		return; \
	} \
} while (0)

/* ------------------------------------------------------------------------- */
/* Fake shm_open() DART Slab Pool adapter                                    */
/* ------------------------------------------------------------------------- */

#define FAKE_SLAB_COUNT 4u
#define FAKE_SLAB_BYTES (64u * 1024u) /* 4 x 16 KiB pages */

struct fake_slab_pool {
	int      fds[FAKE_SLAB_COUNT];
	uint8_t *vas[FAKE_SLAB_COUNT];
	size_t   sizes[FAKE_SLAB_COUNT];
	int      fail_slab_id; /* >= 0 to simulate slab_fd failure */
};

static int fake_pool_init(struct fake_slab_pool *pool)
{
	memset(pool, 0, sizeof(*pool));
	pool->fail_slab_id = -1;
	for (uint32_t i = 0; i < FAKE_SLAB_COUNT; i++) {
		pool->fds[i] = -1;
		char name[64];
		snprintf(name, sizeof(name), "/cinder_wire_t_%d_%u", (int)getpid(), i);
		(void)shm_unlink(name);
		int fd = shm_open(name, O_CREAT | O_RDWR | O_EXCL, 0600);
		if (fd < 0)
			return -1;
		(void)shm_unlink(name);
		if (ftruncate(fd, (off_t)FAKE_SLAB_BYTES) != 0) {
			close(fd);
			return -1;
		}
		void *va = mmap(NULL, FAKE_SLAB_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (va == MAP_FAILED) {
			close(fd);
			return -1;
		}
		memset(va, (int)(0xA0u + i), FAKE_SLAB_BYTES);
		pool->fds[i]   = fd;
		pool->vas[i]   = (uint8_t *)va;
		pool->sizes[i] = FAKE_SLAB_BYTES;
	}
	return 0;
}

static void fake_pool_destroy(struct fake_slab_pool *pool)
{
	for (uint32_t i = 0; i < FAKE_SLAB_COUNT; i++) {
		if (pool->vas[i])
			munmap(pool->vas[i], pool->sizes[i]);
		if (pool->fds[i] >= 0)
			close(pool->fds[i]);
	}
}

static int fake_va_to_slab(void *ctx, const void *va,
			   uint32_t *slab_id_out, uint64_t *slab_off_out,
			   uint64_t *slab_rem_out)
{
	struct fake_slab_pool *pool = (struct fake_slab_pool *)ctx;
	uintptr_t addr = (uintptr_t)va;
	for (uint32_t i = 0; i < FAKE_SLAB_COUNT; i++) {
		uintptr_t base = (uintptr_t)pool->vas[i];
		if (addr >= base && addr < base + pool->sizes[i]) {
			uint64_t off = (uint64_t)(addr - base);
			*slab_id_out  = i;
			*slab_off_out = off;
			*slab_rem_out = pool->sizes[i] - off;
			return 0;
		}
	}
	return -1;
}

static int fake_slab_fd(void *ctx, uint32_t slab_id, size_t *slab_size_out)
{
	struct fake_slab_pool *pool = (struct fake_slab_pool *)ctx;
	if ((int)slab_id == pool->fail_slab_id)
		return -1;
	if (slab_id >= FAKE_SLAB_COUNT || pool->fds[slab_id] < 0)
		return -1;
	if (slab_size_out)
		*slab_size_out = pool->sizes[slab_id];
	return pool->fds[slab_id];
}

/* ------------------------------------------------------------------------- */
/* Test 1: Darwin <-> Linux errno translation & INT32_MIN-safe strerror      */
/* ------------------------------------------------------------------------- */

static void test_errno_and_strerror(void)
{
	CHECK(cinder_wire_errno(0, CINDER_ERRNO_HOST_TO_WIRE) == 0, "0 -> 0");
	CHECK(cinder_wire_errno(0, CINDER_ERRNO_WIRE_TO_HOST) == 0, "0 -> 0");

	/* Diverging Darwin vs Linux values that previously collided */
	CHECK(cinder_wire_errno(-EAGAIN, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_EAGAIN,
	      "-EAGAIN -> -11");
	CHECK(cinder_wire_errno(-CINDER_LX_EAGAIN, CINDER_ERRNO_WIRE_TO_HOST) == -EAGAIN,
	      "-11 -> -EAGAIN");
	CHECK(cinder_wire_errno(-EDEADLK, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_EDEADLK,
	      "-EDEADLK -> -35");
	CHECK(cinder_wire_errno(-CINDER_LX_EDEADLK, CINDER_ERRNO_WIRE_TO_HOST) == -EDEADLK,
	      "-35 -> -EDEADLK");
	CHECK(cinder_wire_errno(-ESHUTDOWN, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_ESHUTDOWN,
	      "-ESHUTDOWN -> -108");
	CHECK(cinder_wire_errno(-CINDER_LX_ESHUTDOWN, CINDER_ERRNO_WIRE_TO_HOST) == -ESHUTDOWN,
	      "-108 -> -ESHUTDOWN");
	CHECK(cinder_wire_errno(-ETIMEDOUT, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_ETIMEDOUT,
	      "-ETIMEDOUT -> -110");
	CHECK(cinder_wire_errno(CINDER_LX_ECONNRESET, CINDER_ERRNO_WIRE_TO_HOST) == ECONNRESET,
	      "+104 -> +ECONNRESET");
	CHECK(cinder_wire_errno(-EPROTO, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_EPROTO,
	      "-EPROTO -> -71");
	CHECK(cinder_wire_errno(-ENOSYS, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_ENOSYS,
	      "-ENOSYS -> -38");
	CHECK(cinder_wire_errno(-ECANCELED, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_ECANCELED,
	      "-ECANCELED -> -125");

	/* INT32_MIN must not trigger UB */
	CHECK(cinder_wire_errno(INT32_MIN, CINDER_ERRNO_HOST_TO_WIRE) == -CINDER_LX_EIO,
	      "INT32_MIN host->wire");
	CHECK(cinder_wire_errno(INT32_MIN, CINDER_ERRNO_WIRE_TO_HOST) == -EIO,
	      "INT32_MIN wire->host");

	char buf[128];
	CHECK(strcmp(cinder_wire_strerror(0, buf, sizeof(buf)), "ok") == 0, "ok");
	CHECK(strstr(cinder_wire_strerror(-CINDER_LX_EAGAIN, buf, sizeof(buf)), "unavailable") != NULL,
	      "Linux EAGAIN string");
	CHECK(strstr(cinder_wire_strerror(-CINDER_LX_EDEADLK, buf, sizeof(buf)), "deadlock") != NULL,
	      "Linux EDEADLK string");
	CHECK(strstr(cinder_wire_strerror(7, buf, sizeof(buf)), "protocol error") != NULL,
	      "positive protocol error");
	CHECK(strstr(cinder_wire_strerror(INT32_MIN, buf, sizeof(buf)), "daemon error") != NULL,
	      "INT32_MIN strerror");
}

/* ------------------------------------------------------------------------- */
/* Test 2: Inline-16 auto-spilling extent coalescer                          */
/* ------------------------------------------------------------------------- */

static void test_extent_coalescer(void)
{
	struct fake_slab_pool pool;
	CHECK(fake_pool_init(&pool) == 0, "fake_pool_init");
	struct cinder_slab_ops ops = {
		.ctx = &pool, .va_to_slab = fake_va_to_slab, .slab_fd = fake_slab_fd,
	};

	struct cinder_extents ext;
	cinder_extents_init(&ext, &ops);
	CHECK(ext.items == ext.inline_buf_, "starts inline");

	/* Contiguous CPU ranges in slab 0 coalesce into 1 extent */
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_CPU, 0, (uintptr_t)pool.vas[0], 16384) == 0, "cpu 0");
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_CPU, 0, (uintptr_t)(pool.vas[0] + 16384), 16384) == 0, "cpu 1");
	CHECK(ext.count == 1 && ext.items[0].bytes == 32768 && ext.slab_mask == (1u << 0),
	      "coalesced cpu extent");

	/* Non-contiguous slab 1 creates 2nd extent */
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_CPU, 0, (uintptr_t)(pool.vas[1] + 16384), 16384) == 0, "cpu 2");
	CHECK(ext.count == 2 && ext.slab_mask == ((1u << 0) | (1u << 1)), "2 slabs masked");

	/* BAR coalescing */
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_BAR, 5, 0x1000, 0x1000) == 0, "bar 0");
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_BAR, 5, 0x2000, 0x1000) == 0, "bar 1");
	CHECK(ext.count == 3 && ext.items[2].backing == CINDER_RANGE_BAR &&
	      ext.items[2].slab_or_bar == 5 && ext.items[2].bytes == 0x2000,
	      "coalesced bar extent");
	cinder_extents_destroy(&ext);

	/* Spill past inline-16 onto heap + coalesce-before-cap at 4096 */
	cinder_extents_init(&ext, &ops);
	for (uint32_t i = 0; i < CINDER_MAX_MMAP_EXTENTS; i++) {
		/* Disjoint offsets (step by 4 KiB with 2 KiB length -> never coalesce) */
		CHECK(cinder_extents_add(&ext, CINDER_RANGE_BAR, 0, (uint64_t)i * 4096u, 2048u) == 0,
		      "fill slot %u", i);
	}
	CHECK(ext.items != ext.inline_buf_, "spilled to heap");
	CHECK(ext.count == CINDER_MAX_MMAP_EXTENTS, "reached max extents");

	/* Final contiguous range MUST coalesce into slot 4095 without false -E2BIG */
	uint64_t last_end = (uint64_t)(CINDER_MAX_MMAP_EXTENTS - 1u) * 4096u + 2048u;
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_BAR, 0, last_end, 1024u) == 0,
	      "coalesce at cap");
	CHECK(ext.items[CINDER_MAX_MMAP_EXTENTS - 1u].bytes == 3072u, "merged at cap");

	/* Non-contiguous 4097th must fail with sticky -E2BIG */
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_BAR, 0, last_end + 8192u, 1024u) == -CINDER_LX_E2BIG,
	      "overflow cap -> -E2BIG");
	CHECK(ext.err == -CINDER_LX_E2BIG, "sticky error");
	cinder_extents_destroy(&ext);

	/* Bad VA outside slab pool -> -EFAULT */
	cinder_extents_init(&ext, &ops);
	int stack_var = 0;
	CHECK(cinder_extents_add(&ext, CINDER_RANGE_CPU, 0, (uintptr_t)&stack_var, 4096) == -CINDER_LX_EFAULT,
	      "bad va -> -EFAULT");
	cinder_extents_destroy(&ext);

	/* Uninitialized zeroed struct -> -EINVAL without dereferencing NULL items */
	struct cinder_extents uninit;
	memset(&uninit, 0, sizeof(uninit));
	CHECK(cinder_extents_add(&uninit, CINDER_RANGE_BAR, 0, 0, 4096) == -CINDER_LX_EINVAL,
	      "uninitialized zeroed extents -> -EINVAL");

	fake_pool_destroy(&pool);
}

/* ------------------------------------------------------------------------- */
/* Mock daemon server for socketpair integration tests                       */
/* ------------------------------------------------------------------------- */

enum {
	TEST_OP_ECHO             = 0x301,
	TEST_OP_SLOW_ECHO        = 0x302,
	TEST_OP_NOREPLY_PING     = 0x303,
	TEST_OP_FAULT_REPLY      = 0x304,
	TEST_OP_SLAB_EXTENTS     = 0x305,
	TEST_OP_FAIL_SLAB        = 0x306,
	TEST_OP_STALL            = 0x307,
	TEST_OP_DELAYED_ECHO     = 0x308,
	TEST_OP_DEFENSIVE_CHECKS = 0x309,
	TEST_OP_DELAYED_SLAB     = 0x30A,
};

struct mock_server_ctx {
	int                    fd;
	struct fake_slab_pool *pool;
	struct cinder_slab_ops slab_ops;
	struct cinder_peer    *peer;
	atomic_uint            noreply_count;
	atomic_bool            disconnect_seen;
	atomic_int             late_reply_rc;
	atomic_int             serve_rc;
	pthread_mutex_t        async_lock;
	pthread_cond_t         state_cv;
	bool                   opened;
	unsigned int           stall_seen;
	uint64_t               bar_val;
	pthread_t              slow_thread;
	bool                   slow_started;
};

static void mock_server_init(struct mock_server_ctx *s, int fd, struct fake_slab_pool *pool)
{
	memset(s, 0, sizeof(*s));
	s->fd   = fd;
	s->pool = pool;
	if (pool) {
		s->slab_ops.ctx        = pool;
		s->slab_ops.va_to_slab = fake_va_to_slab;
		s->slab_ops.slab_fd    = fake_slab_fd;
	}
	pthread_mutex_init(&s->async_lock, NULL);
	pthread_cond_init(&s->state_cv, NULL);
}

static void mock_server_destroy(struct mock_server_ctx *s)
{
	pthread_cond_destroy(&s->state_cv);
	pthread_mutex_destroy(&s->async_lock);
}

static struct cinder_peer *mock_server_wait_peer(struct mock_server_ctx *s)
{
	pthread_mutex_lock(&s->async_lock);
	while (!s->opened)
		pthread_cond_wait(&s->state_cv, &s->async_lock);
	struct cinder_peer *p = s->peer;
	pthread_mutex_unlock(&s->async_lock);
	return p;
}

static void mock_server_wait_stalls(struct mock_server_ctx *s, unsigned int count)
{
	pthread_mutex_lock(&s->async_lock);
	while (s->stall_seen < count)
		pthread_cond_wait(&s->state_cv, &s->async_lock);
	pthread_mutex_unlock(&s->async_lock);
}

struct slow_reply_arg {
	struct cinder_peer *peer;
	uint16_t            op;
	uint32_t            req_id;
	uint32_t            val;
	uint32_t            slab_mask;
	useconds_t          delay_us;
};

static void *slow_reply_worker(void *varg)
{
	struct slow_reply_arg *a = (struct slow_reply_arg *)varg;
	usleep(a->delay_us);
	uint32_t out = a->val ^ 0x5A5A5A5Au;
	struct cinder_reply_spec rs = {
		.op        = a->op,
		.req_id    = a->req_id,
		.part0     = &out,
		.part0_len = sizeof(out),
		.slab_mask = a->slab_mask,
	};
	(void)cinder_peer_reply(a->peer, &rs);
	free(a);
	return NULL;
}

static void mock_on_open(struct cinder_peer *peer, void *vctx)
{
	struct mock_server_ctx *s = (struct mock_server_ctx *)vctx;
	pthread_mutex_lock(&s->async_lock);
	s->peer   = peer;
	s->opened = true;
	pthread_cond_broadcast(&s->state_cv);
	pthread_mutex_unlock(&s->async_lock);
}

static void mock_on_disconnect(struct cinder_peer *peer, int32_t reason, void *vctx)
{
	(void)reason;
	struct mock_server_ctx *s = (struct mock_server_ctx *)vctx;
	pthread_mutex_lock(&s->async_lock);
	bool join = s->slow_started;
	s->slow_started = false;
	pthread_mutex_unlock(&s->async_lock);
	if (join)
		pthread_join(s->slow_thread, NULL);

	/* Verify a late reply inside on_disconnect cleanly returns -ECONNRESET */
	int32_t late = cinder_peer_reply_simple(peer, CINDER_OP_PING, 999, 0, NULL, 0);
	atomic_store(&s->late_reply_rc, late);
	atomic_store(&s->disconnect_seen, true);
}

static void mock_on_request(struct cinder_peer *peer,
			    const struct cinder_msg_hdr *hdr,
			    const uint8_t *payload,
			    void *vctx)
{
	struct mock_server_ctx *s = (struct mock_server_ctx *)vctx;

	switch (hdr->op) {
	case CINDER_OP_PING:
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, NULL, 0);
		return;

	case TEST_OP_NOREPLY_PING:
		atomic_fetch_add(&s->noreply_count, 1u);
		return;

	case TEST_OP_ECHO:
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0,
					       payload, hdr->payload_len);
		return;

	case TEST_OP_SLOW_ECHO:
	case TEST_OP_DELAYED_ECHO:
	case TEST_OP_DELAYED_SLAB: {
		uint32_t val = 0;
		if (hdr->payload_len >= sizeof(val))
			memcpy(&val, payload, sizeof(val));
		struct slow_reply_arg *a = (struct slow_reply_arg *)calloc(1, sizeof(*a));
		a->peer      = peer;
		a->op        = hdr->op;
		a->req_id    = hdr->req_id;
		a->val       = val;
		a->slab_mask = (hdr->op == TEST_OP_DELAYED_SLAB && val < FAKE_SLAB_COUNT)
			       ? (1u << val) : 0u;
		a->delay_us  = (hdr->op == TEST_OP_SLOW_ECHO) ? 25000u : 120000u;
		pthread_mutex_lock(&s->async_lock);
		if (s->slow_started) {
			pthread_t prev = s->slow_thread;
			s->slow_started = false;
			pthread_mutex_unlock(&s->async_lock);
			pthread_join(prev, NULL);
			pthread_mutex_lock(&s->async_lock);
		}
		if (pthread_create(&s->slow_thread, NULL, slow_reply_worker, a) == 0)
			s->slow_started = true;
		else
			free(a);
		pthread_mutex_unlock(&s->async_lock);
		return;
	}

	case CINDER_OP_LX_BAR_RW: {
		if (hdr->payload_len < sizeof(struct cinder_lx_bar_rw_req)) {
			if (!(hdr->flags & CINDER_FLAG_NOREPLY))
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
							       -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_lx_bar_rw_req breq;
		memcpy(&breq, payload, sizeof(breq));
		if (breq.is_write) {
			s->bar_val = breq.value ^ ((uint64_t)breq.bar << 32) ^ breq.offset;
			return;
		}
		struct cinder_lx_bar_rw_resp bresp = { .value = s->bar_val };
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0,
					       &bresp, sizeof(bresp));
		return;
	}

	case TEST_OP_DEFENSIVE_CHECKS: {
		/* Verify cinder_peer_reply() rejects bad inputs without writing bytes */
		struct cinder_reply_spec bad_part0 = {
			.op = hdr->op, .req_id = hdr->req_id,
			.part0 = NULL, .part0_len = 8,
		};
		struct cinder_reply_spec bad_part1 = {
			.op = hdr->op, .req_id = hdr->req_id,
			.part1 = NULL, .part1_len = 8,
		};
		struct cinder_reply_spec bad_mask = {
			.op = hdr->op, .req_id = hdr->req_id,
			.slab_mask = (1u << CINDER_MAX_WIRE_SLABS),
		};
		int32_t r0 = cinder_peer_reply(peer, &bad_part0);
		int32_t r1 = cinder_peer_reply(peer, &bad_part1);
		int32_t r2 = cinder_peer_reply(peer, &bad_mask);
		int32_t ok = (r0 == -CINDER_LX_EINVAL &&
			      r1 == -CINDER_LX_EINVAL &&
			      r2 == -CINDER_LX_EINVAL) ? 0 : -CINDER_LX_EIO;
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, ok, NULL, 0);
		return;
	}

	case TEST_OP_FAULT_REPLY: {
		struct cinder_hsa_queue_service_resp fresp = {
			.inactive_value = 0xDEAD,
			.fault_flags    = 3u,
			.fault_va       = 0x12340000ULL,
		};
		struct cinder_reply_spec rs = {
			.op        = hdr->op,
			.req_id    = hdr->req_id,
			.status    = -CINDER_LX_EFAULT,
			.part0     = &fresp,
			.part0_len = sizeof(fresp),
		};
		(void)cinder_peer_reply(peer, &rs);
		return;
	}

	case TEST_OP_SLAB_EXTENTS:
	case CINDER_OP_IMPORT_IOSURF: {
		/* Request payload: uint32_t slab_a, uint32_t slab_b */
		uint32_t pair[2] = { 0, 1 };
		if (hdr->payload_len >= sizeof(pair))
			memcpy(pair, payload, sizeof(pair));

		struct cinder_extents ext;
		cinder_extents_init(&ext, &s->slab_ops);
		(void)cinder_extents_add(&ext, CINDER_RANGE_CPU, 0,
					 (uintptr_t)(s->pool->vas[pair[0]] + 16384u), 16384u);
		(void)cinder_extents_add(&ext, CINDER_RANGE_CPU, 0,
					 (uintptr_t)(s->pool->vas[pair[1]] + 32768u), 16384u);

		struct cinder_hsa_bo_alloc_resp resp = {
			.handle   = 42,
			.gpu_va   = 0,
			.size     = 32768u,
			.reserved = 0,
			.nextents = ext.count,
		};
		struct cinder_reply_spec rs = {
			.op        = hdr->op,
			.req_id    = hdr->req_id,
			.part0     = &resp,
			.part0_len = sizeof(resp),
			.part1     = ext.items,
			.part1_len = ext.count * (uint32_t)sizeof(*ext.items),
			.slab_mask = ext.slab_mask,
		};
		(void)cinder_peer_reply(peer, &rs);
		cinder_extents_destroy(&ext);
		return;
	}

	case TEST_OP_FAIL_SLAB: {
		/* Force slab_fd failure on slab 3; verify peer stays open for fallback error reply */
		s->pool->fail_slab_id = 3;
		struct cinder_reply_spec bad = {
			.op        = hdr->op,
			.req_id    = hdr->req_id,
			.status    = 0,
			.slab_mask = (1u << 3),
		};
		int32_t r = cinder_peer_reply(peer, &bad);
		s->pool->fail_slab_id = -1;
		struct cinder_reply_spec fallback = {
			.op     = hdr->op,
			.req_id = hdr->req_id,
			.status = (r == -CINDER_LX_EFAULT) ? -CINDER_LX_ENXIO : -CINDER_LX_EIO,
		};
		(void)cinder_peer_reply(peer, &fallback);
		return;
	}

	case TEST_OP_STALL:
		/* Intentionally hold without replying so sync timeout or shutdown fires */
		pthread_mutex_lock(&s->async_lock);
		s->stall_seen++;
		pthread_cond_broadcast(&s->state_cv);
		pthread_mutex_unlock(&s->async_lock);
		return;

	default:
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
					       -CINDER_LX_ENOTTY, NULL, 0);
		return;
	}
}

static void *mock_server_thread(void *arg)
{
	struct mock_server_ctx *s = (struct mock_server_ctx *)arg;
	static const struct cinder_peer_callbacks cb = {
		.on_open       = mock_on_open,
		.on_request    = mock_on_request,
		.on_disconnect = mock_on_disconnect,
	};
	int32_t rc = cinder_peer_serve(s->fd, s->pool ? &s->slab_ops : NULL, &cb, s);
	atomic_store(&s->serve_rc, rc);
	return NULL;
}

/* ------------------------------------------------------------------------- */
/* Test 3: Multiplex demux, out-of-order replies, 2-part ioctl, overflow     */
/* ------------------------------------------------------------------------- */

struct slow_caller_arg {
	struct cinder_client *cli;
	uint32_t              in_val;
	uint32_t              out_val;
	int32_t               rc;
};

static void *slow_caller_thread(void *varg)
{
	struct slow_caller_arg *a = (struct slow_caller_arg *)varg;
	a->rc = cinder_client_call(a->cli, TEST_OP_SLOW_ECHO,
				   &a->in_val, sizeof(a->in_val),
				   &a->out_val, sizeof(a->out_val));
	return NULL;
}

static void test_multiplex_and_framing(void)
{
	struct fake_slab_pool pool;
	CHECK(fake_pool_init(&pool) == 0, "fake_pool_init");

	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");

	struct mock_server_ctx srv;
	mock_server_init(&srv, sv[0], &pool);

	pthread_t st;
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server");

	struct cinder_client *cli = NULL;
	struct cinder_client_opts opts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
	};
	CHECK(cinder_client_open(&opts, &cli) == 0 && cli != NULL, "client open");

	/* Launch slow RPC on helper thread, overtake it with fast RPC + NOREPLY burst */
	struct slow_caller_arg sa = { .cli = cli, .in_val = 0x12345678u };
	pthread_t ct;
	CHECK(pthread_create(&ct, NULL, slow_caller_thread, &sa) == 0, "spawn slow caller");

	for (int i = 0; i < 8; i++) {
		struct cinder_rpc_req nr = {
			.op    = TEST_OP_NOREPLY_PING,
			.flags = CINDER_FLAG_NOREPLY,
		};
		CHECK(cinder_client_call_ex(cli, &nr, NULL) == 0, "noreply %d", i);
	}

	/* 2-part request + 2-part zero-alloc reply (models LX_IOCTL) */
	uint32_t head_in = 0xAABBCCDDu;
	uint8_t tail_in[32];
	for (size_t i = 0; i < sizeof(tail_in); i++)
		tail_in[i] = (uint8_t)(i * 3u + 1u);

	uint32_t head_out = 0;
	uint8_t tail_out[32] = {0};
	struct cinder_rpc_req ereq = {
		.op        = TEST_OP_ECHO,
		.part0     = &head_in,
		.part0_len = sizeof(head_in),
		.part1     = tail_in,
		.part1_len = sizeof(tail_in),
	};
	struct cinder_rpc_reply erep = {
		.part0     = (uint8_t *)&head_out,
		.part0_cap = sizeof(head_out),
		.part1     = tail_out,
		.part1_cap = sizeof(tail_out),
	};
	CHECK(cinder_client_call_ex(cli, &ereq, &erep) == 0, "2-part echo");
	CHECK(erep.status == 0 && erep.payload_len == sizeof(head_in) + sizeof(tail_in),
	      "2-part len");
	CHECK(head_out == head_in && memcmp(tail_out, tail_in, sizeof(tail_in)) == 0,
	      "2-part bytes match");

	/* Fixed buffer too small -> -ENOSPC AND stream stays aligned for next RPC */
	uint8_t small[8];
	struct cinder_rpc_reply srep = { .part0 = small, .part0_cap = sizeof(small) };
	CHECK(cinder_client_call_ex(cli, &ereq, &srep) == -CINDER_LX_ENOSPC, "overflow -> -ENOSPC");
	CHECK(srep.payload_len == sizeof(head_in) + sizeof(tail_in), "true wire len reported");
	CHECK(!cinder_client_is_gone(cli), "stream still alive after -ENOSPC");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == 0, "ping after overflow");

	/* Error reply carrying fault payload (models HSA_QUEUE_SERVICE) */
	struct cinder_hsa_queue_service_resp fresp = {0};
	struct cinder_rpc_req freq = { .op = TEST_OP_FAULT_REPLY };
	struct cinder_rpc_reply frep = { .part0 = (uint8_t *)&fresp, .part0_cap = sizeof(fresp) };
	CHECK(cinder_client_call_ex(cli, &freq, &frep) == 0, "fault reply transport ok");
	CHECK(frep.status == -CINDER_LX_EFAULT && fresp.fault_va == 0x12340000ULL &&
	      fresp.inactive_value == 0xDEAD,
	      "fault payload preserved with negative status");

	/* Daemon pre-send slab_fd error must leave peer open for clean fallback error reply */
	CHECK(cinder_client_call(cli, TEST_OP_FAIL_SLAB, NULL, 0, NULL, 0) == -CINDER_LX_ENXIO,
	      "pre-send slab error preserved peer");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == 0,
	      "ping after pre-send slab error");

	/* Wait for slow out-of-order reply */
	pthread_join(ct, NULL);
	CHECK(sa.rc == 0 && sa.out_val == (0x12345678u ^ 0x5A5A5A5Au), "slow reply demuxed");
	CHECK(atomic_load(&srv.noreply_count) == 8u, "all 8 noreply received");

	cinder_client_close(cli);
	pthread_join(st, NULL);
	CHECK(atomic_load(&srv.disconnect_seen), "on_disconnect invoked");
	CHECK(atomic_load(&srv.late_reply_rc) == -CINDER_LX_ECONNRESET,
	      "late reply inside on_disconnect -> -ECONNRESET");

	mock_server_destroy(&srv);
	fake_pool_destroy(&pool);
}

/* ------------------------------------------------------------------------- */
/* Test 4: Wire v2 Slab Bundle (any opcode) + MAP_FIXED stitch + rollback    */
/* ------------------------------------------------------------------------- */

static void test_slab_bundle_and_map(void)
{
	struct fake_slab_pool pool;
	CHECK(fake_pool_init(&pool) == 0, "fake_pool_init");

	/* Stamp distinct markers in slabs 0, 1, 2 at the offsets we will stitch */
	pool.vas[0][16384u] = 0x11;
	pool.vas[0][32767u] = 0x22;
	pool.vas[1][32768u] = 0x33;
	pool.vas[1][49151u] = 0x44;
	pool.vas[2][32768u] = 0x55;

	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");

	struct mock_server_ctx srv;
	mock_server_init(&srv, sv[0], &pool);

	pthread_t st;
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server");

	struct cinder_client *cli = NULL;
	struct cinder_client_opts opts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
	};
	CHECK(cinder_client_open(&opts, &cli) == 0, "client open");

	/* Call 1: slabs 0 & 1 delivered via Wire v2 Slab Bundle (HAS_SLAB_FDS set) */
	uint32_t p1[2] = { 0, 1 };
	struct cinder_rpc_req r1 = { .op = TEST_OP_SLAB_EXTENTS, .part0 = p1, .part0_len = sizeof(p1) };
	struct cinder_rpc_reply rep1 = {0};
	CHECK(cinder_client_call_ex(cli, &r1, &rep1) == 0 && rep1.status == 0, "slab rpc 1");
	CHECK((rep1.flags & CINDER_FLAG_HAS_SLAB_FDS) != 0, "first rpc carried slab fds");
	CHECK(rep1.payload_len == sizeof(struct cinder_hsa_bo_alloc_resp) + 2u * sizeof(struct cinder_mmap_extent),
	      "bundle stripped cleanly (len=%u)", rep1.payload_len);

	const struct cinder_mmap_extent *ext1 =
		(const struct cinder_mmap_extent *)(rep1.part0 + sizeof(struct cinder_hsa_bo_alloc_resp));

	/* Unplaced multi-extent stitch */
	void *va = NULL;
	struct cinder_map_req mreq = {
		.fixed_target = NULL,
		.length       = 32768u,
		.prot         = PROT_READ | PROT_WRITE,
		.flags        = CINDER_MAP_ROLLBACK_UNMAP,
		.extents      = ext1,
		.nextents     = 2,
	};
	CHECK(cinder_client_map(cli, &mreq, &va) == 0 && va != NULL, "unplaced stitch");
	uint8_t *bytes = (uint8_t *)va;
	CHECK(bytes[0] == 0x11 && bytes[16383] == 0x22 &&
	      bytes[16384] == 0x33 && bytes[32767] == 0x44,
	      "stitched bytes match across slab 0 + slab 1");
	/* Write through stitched VA and verify visibility in daemon's shm backing */
	bytes[100] = 0x7E;
	bytes[16384 + 200] = 0x8F;
	CHECK(pool.vas[0][16384u + 100u] == 0x7E && pool.vas[1][32768u + 200u] == 0x8F,
	      "zero-copy shared write visible to daemon");
	munmap(va, 32768u);

	/* Call 2 on SAME slabs 0 & 1 -> lazy mask sends 0 fds (HAS_SLAB_FDS clear!) */
	struct cinder_rpc_reply rep2 = {0};
	CHECK(cinder_client_call_ex(cli, &r1, &rep2) == 0 && rep2.status == 0, "slab rpc 2");
	CHECK((rep2.flags & CINDER_FLAG_HAS_SLAB_FDS) == 0, "second rpc reused cached slabs");
	free(rep2.part0);

	/* Call 3 on Stage 2 CINDER_OP_IMPORT_IOSURF referencing slab 0 (cached) + slab 2 (NEW!) */
	uint32_t p3[2] = { 0, 2 };
	struct cinder_rpc_req r3 = { .op = CINDER_OP_IMPORT_IOSURF, .part0 = p3, .part0_len = sizeof(p3) };
	struct cinder_rpc_reply rep3 = {0};
	CHECK(cinder_client_call_ex(cli, &r3, &rep3) == 0 && rep3.status == 0, "iosurf slab rpc");
	CHECK((rep3.flags & CINDER_FLAG_HAS_SLAB_FDS) != 0, "new slab 2 delivered on IMPORT_IOSURF");
	const struct cinder_mmap_extent *ext3 =
		(const struct cinder_mmap_extent *)(rep3.part0 + sizeof(struct cinder_hsa_bo_alloc_resp));

	/* Placed MAP_FIXED stitch into pre-reserved PROT_NONE window */
	void *win = mmap(NULL, 65536u, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
	CHECK(win != MAP_FAILED, "reserve window");
	void *placed = NULL;
	struct cinder_map_req mreq3 = {
		.fixed_target = win,
		.length       = 32768u,
		.prot         = PROT_READ | PROT_WRITE,
		.flags        = CINDER_MAP_ROLLBACK_RESTORE_NONE,
		.extents      = ext3,
		.nextents     = 2,
	};
	CHECK(cinder_client_map(cli, &mreq3, &placed) == 0 && placed == win, "MAP_FIXED stitch");
	CHECK(((uint8_t *)placed)[16384] == 0x55, "slab 2 visible via IMPORT_IOSURF");

	/* Test CINDER_MAP_ROLLBACK_RESTORE_NONE on forced mid-loop mmap failure:
	 * extent 0 is valid (page-aligned), extent 1 has unaligned offset=1 (fails mmap EINVAL). */
	struct cinder_mmap_extent bad_ext[2] = {
		ext3[0],
		{ .backing = CINDER_RANGE_CPU, .slab_or_bar = 2, .offset = 1, .bytes = 16384u },
	};
	void *fail_out = NULL;
	struct cinder_map_req mreq_fail = {
		.fixed_target = (uint8_t *)win + 32768u,
		.length       = 32768u,
		.prot         = PROT_READ | PROT_WRITE,
		.flags        = CINDER_MAP_ROLLBACK_RESTORE_NONE,
		.extents      = bad_ext,
		.nextents     = 2,
	};
	CHECK(cinder_client_map(cli, &mreq_fail, &fail_out) == -CINDER_LX_EINVAL,
	      "unaligned extent fails with -EINVAL");
	/* Verify the rolled-back range still holds a valid PROT_NONE VMA (mprotect succeeds!) */
	CHECK(mprotect((uint8_t *)win + 32768u, 16384u, PROT_READ) == 0,
	      "RESTORE_NONE preserved VMA reservation");

	/* Pre-validation failure: missing slab 3 -> -EBADF before any mmap */
	struct cinder_mmap_extent missing_ext = {
		.backing = CINDER_RANGE_CPU, .slab_or_bar = 3, .offset = 0, .bytes = 16384u,
	};
	struct cinder_map_req mreq_badf = {
		.fixed_target = NULL, .length = 16384u, .prot = PROT_READ,
		.extents = &missing_ext, .nextents = 1,
	};
	CHECK(cinder_client_map(cli, &mreq_badf, &fail_out) == -CINDER_LX_EBADF,
	      "missing slab fd -> -EBADF");

	munmap(win, 65536u);
	free(rep1.part0);
	free(rep3.part0);

	cinder_client_close(cli);
	pthread_join(st, NULL);
	mock_server_destroy(&srv);
	fake_pool_destroy(&pool);
}

/* ------------------------------------------------------------------------- */
/* Test 5: Sync timeout, disconnect wakeup, & cinder_rpc_once over AF_UNIX   */
/* ------------------------------------------------------------------------- */

struct stall_waiter_arg {
	struct cinder_client *cli;
	int32_t               rc;
};

static void *stall_waiter_thread(void *varg)
{
	struct stall_waiter_arg *a = (struct stall_waiter_arg *)varg;
	a->rc = cinder_client_call(a->cli, TEST_OP_STALL, NULL, 0, NULL, 0);
	return NULL;
}

static void *once_accept_thread(void *varg)
{
	int lfd = (int)(intptr_t)varg;
	int cfd = accept(lfd, NULL, NULL);
	if (cfd >= 0) {
		struct mock_server_ctx srv;
		mock_server_init(&srv, cfd, NULL);
		static const struct cinder_peer_callbacks cb = {
			.on_open       = mock_on_open,
			.on_request    = mock_on_request,
			.on_disconnect = mock_on_disconnect,
		};
		(void)cinder_peer_serve(cfd, NULL, &cb, &srv);
		mock_server_destroy(&srv);
	}
	return NULL;
}

static void test_sync_timeout_disconnect_and_once(void)
{
	/* 5a. Sync-only timeout -> -ETIMEDOUT + marks client gone */
	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
	struct mock_server_ctx srv;
	mock_server_init(&srv, sv[0], NULL);
	pthread_t st;
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server");

	struct cinder_client *cli = NULL;
	struct cinder_client_opts sopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_SYNC_ONLY | CINDER_CLIENT_ADOPT_FD,
		.timeout_ms = 100,
	};
	CHECK(cinder_client_open(&sopts, &cli) == 0, "sync open");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == 0, "sync ping");
	CHECK(cinder_client_call(cli, TEST_OP_STALL, NULL, 0, NULL, 0) == -CINDER_LX_ETIMEDOUT,
	      "sync stall -> -ETIMEDOUT");
	CHECK(cinder_client_is_gone(cli), "sync timeout marks client gone");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_ENODEV,
	      "subsequent sync call fails fast with -ENODEV");
	cinder_client_close(cli);
	pthread_join(st, NULL);
	mock_server_destroy(&srv);

	/* 5b. Abrupt daemon shutdown wakes blocked async client with -ENODEV */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 2");
	mock_server_init(&srv, sv[0], NULL);
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server 2");

	struct cinder_client_opts aopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
	};
	CHECK(cinder_client_open(&aopts, &cli) == 0, "async open");
	struct cinder_peer *peer = mock_server_wait_peer(&srv);
	struct stall_waiter_arg wa = { .cli = cli };
	pthread_t wt;
	CHECK(pthread_create(&wt, NULL, stall_waiter_thread, &wa) == 0, "spawn waiter");
	mock_server_wait_stalls(&srv, 1u);
	cinder_peer_shutdown(peer);
	pthread_join(wt, NULL);
	CHECK(wa.rc == -CINDER_LX_ENODEV, "disconnect wakes waiter with -ENODEV (got %d)", wa.rc);
	CHECK(cinder_client_is_gone(cli), "client marked gone");
	cinder_client_close(cli);
	pthread_join(st, NULL);
	mock_server_destroy(&srv);

	/* 5c. Bad wire version (v1) rejected with -EPROTO */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 3");
	struct cinder_client_opts v1opts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_SYNC_ONLY | CINDER_CLIENT_ADOPT_FD,
		.timeout_ms = 500,
	};
	CHECK(cinder_client_open(&v1opts, &cli) == 0, "v1 test open");
	struct cinder_msg_hdr bad_hdr = {
		.magic   = CINDER_WIRE_MAGIC,
		.version = 1u,
		.op      = CINDER_OP_PING,
		.req_id  = 1u,
	};
	ssize_t wr = send(sv[0], &bad_hdr, sizeof(bad_hdr), 0);
	CHECK(wr == (ssize_t)sizeof(bad_hdr), "inject v1 hdr");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "v1 header rejected with -EPROTO");
	cinder_client_close(cli);
	close(sv[0]);

	/* 5d. cinder_rpc_once over a real AF_UNIX listening socket */
	char sock_path[96];
	snprintf(sock_path, sizeof(sock_path), "/tmp/cinder_wire_once_%d.sock", (int)getpid());
	unlink(sock_path);
	int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
	CHECK(lfd >= 0, "listen socket");
	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
	CHECK(bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) == 0, "bind");
	CHECK(listen(lfd, 4) == 0, "listen");

	pthread_t at;
	CHECK(pthread_create(&at, NULL, once_accept_thread, (void *)(intptr_t)lfd) == 0, "accept thread");

	uint32_t in = 0xCAFEBABEu, out = 0;
	CHECK(cinder_rpc_once(sock_path, 1000, TEST_OP_ECHO, &in, sizeof(in), &out, sizeof(out)) == 0,
	      "cinder_rpc_once echo");
	CHECK(out == in, "cinder_rpc_once payload match");

	pthread_join(at, NULL);
	close(lfd);
	unlink(sock_path);
}

/* ------------------------------------------------------------------------- */
/* Test 6: Concurrent cinder_client_close() with blocked RPC callers         */
/* ------------------------------------------------------------------------- */

static void test_concurrent_close_under_active_calls(void)
{
	/* 6a. Multiplexed async client with 4 concurrent blocked callers */
	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
	struct mock_server_ctx srv;
	mock_server_init(&srv, sv[0], NULL);
	pthread_t st;
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server");

	struct cinder_client *cli = NULL;
	struct cinder_client_opts aopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
	};
	CHECK(cinder_client_open(&aopts, &cli) == 0, "async open");

	struct stall_waiter_arg args[4];
	pthread_t wt[4];
	for (int i = 0; i < 4; i++) {
		args[i].cli = cli;
		args[i].rc  = 0;
		CHECK(pthread_create(&wt[i], NULL, stall_waiter_thread, &args[i]) == 0,
		      "spawn waiter %d", i);
	}
	mock_server_wait_stalls(&srv, 4u);

	/* Must wait for all 4 active callers to wake & exit before freeing cli */
	cinder_client_close(cli);

	for (int i = 0; i < 4; i++) {
		pthread_join(wt[i], NULL);
		CHECK(args[i].rc == -CINDER_LX_ENODEV || args[i].rc == -CINDER_LX_ESHUTDOWN,
		      "caller %d woke cleanly (rc=%d)", i, args[i].rc);
	}
	pthread_join(st, NULL);
	mock_server_destroy(&srv);

	/* 6b. Sync-only client with blocked caller during concurrent close */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair sync");
	mock_server_init(&srv, sv[0], NULL);
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn sync server");

	struct cinder_client_opts sopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_SYNC_ONLY | CINDER_CLIENT_ADOPT_FD,
	};
	CHECK(cinder_client_open(&sopts, &cli) == 0, "sync open");

	struct stall_waiter_arg sw = { .cli = cli, .rc = 0 };
	pthread_t swt;
	CHECK(pthread_create(&swt, NULL, stall_waiter_thread, &sw) == 0, "spawn sync waiter");
	mock_server_wait_stalls(&srv, 1u);

	cinder_client_close(cli);

	pthread_join(swt, NULL);
	CHECK(sw.rc < 0, "sync caller woke with error (rc=%d)", sw.rc);
	pthread_join(st, NULL);
	mock_server_destroy(&srv);
}

static void snapshot_open_fds(uint8_t *open_map, int max_fd)
{
	for (int i = 0; i < max_fd; i++)
		open_map[i] = (fcntl(i, F_GETFD) != -1) ? 1u : 0u;
}

static int count_new_fds(const uint8_t *before, const uint8_t *after, int max_fd)
{
	int leaked = 0;
	for (int i = 0; i < max_fd; i++) {
		if (!before[i] && after[i])
			leaked++;
	}
	return leaked;
}

/* ------------------------------------------------------------------------- */
/* Test 7: Async client with timeout_ms > 0 survives idle & per-call timeout */
/* ------------------------------------------------------------------------- */

static void test_async_idle_and_per_call_timeout(void)
{
	/* 7a. Idle survival + per-call timeout returns unified -ETIMEDOUT */
	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
	struct mock_server_ctx srv;
	mock_server_init(&srv, sv[0], NULL);
	pthread_t st;
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server");

	struct cinder_client *cli = NULL;
	struct cinder_client_opts opts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
		.timeout_ms = 50,
	};
	CHECK(cinder_client_open(&opts, &cli) == 0, "async timed open");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == 0, "initial ping");

	/* Stay completely idle for 120 ms (> 2x timeout_ms): connection must stay alive! */
	usleep(120000);
	CHECK(!cinder_client_is_gone(cli), "async client still alive after idle > timeout_ms");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == 0,
	      "ping succeeds after 120ms idle");

	/* Server delays reply by 120 ms -> per-call timeout returns -ETIMEDOUT without teardown */
	uint32_t in = 0x11223344u, out = 0;
	int32_t rc = cinder_client_call(cli, TEST_OP_DELAYED_ECHO,
					&in, sizeof(in), &out, sizeof(out));
	CHECK(rc == -CINDER_LX_ETIMEDOUT, "delayed reply timed out with -ETIMEDOUT (got %d)", rc);
	CHECK(!cinder_client_is_gone(cli), "connection preserved after per-call timeout");

	/* Let the late delayed reply arrive and be drained by reader thread */
	usleep(150000);

	/* Subsequent RPC must succeed with intact framing */
	uint32_t echo_in = 0xDEADBEEFu, echo_out = 0;
	CHECK(cinder_client_call(cli, TEST_OP_ECHO,
				 &echo_in, sizeof(echo_in),
				 &echo_out, sizeof(echo_out)) == 0,
	      "echo succeeds after late timed-out reply drained");
	CHECK(echo_out == echo_in, "echo payload matches after drain");

	cinder_client_close(cli);
	pthread_join(st, NULL);
	mock_server_destroy(&srv);

	/* 7b. Timed-out async RPC whose late reply carries a NEW Wire v2 Slab Bundle */
	struct fake_slab_pool pool;
	CHECK(fake_pool_init(&pool) == 0, "fake_pool_init 7b");
	pool.vas[2][0] = 0x99;

	uint8_t fds_before[512];
	snapshot_open_fds(fds_before, 512);

	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 7b");
	mock_server_init(&srv, sv[0], &pool);
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server 7b");

	opts.adopted_fd = sv[1];
	opts.timeout_ms = 50;
	cli = NULL;
	CHECK(cinder_client_open(&opts, &cli) == 0, "async timed open 7b");

	uint32_t slab_id = 2u, late_out = 0;
	rc = cinder_client_call(cli, TEST_OP_DELAYED_SLAB,
				&slab_id, sizeof(slab_id), &late_out, sizeof(late_out));
	CHECK(rc == -CINDER_LX_ETIMEDOUT,
	      "delayed slab rpc timed out with -ETIMEDOUT (got %d)", rc);
	CHECK(!cinder_client_is_gone(cli), "client stays alive after delayed slab timeout");

	/* Wait for late reply carrying slab 2 bundle to arrive and be installed */
	usleep(160000);

	/* Subsequent RPC succeeds with intact framing */
	echo_in = 0x55AA1234u;
	echo_out = 0;
	CHECK(cinder_client_call(cli, TEST_OP_ECHO,
				 &echo_in, sizeof(echo_in),
				 &echo_out, sizeof(echo_out)) == 0,
	      "echo succeeds after late slab bundle installed");
	CHECK(echo_out == echo_in, "echo payload matches after late slab bundle");

	/* Verify slab 2 is already cached (daemon does NOT re-send HAS_SLAB_FDS) and mappable */
	uint32_t pair2[2] = { 2, 2 };
	struct cinder_rpc_req sreq = {
		.op = TEST_OP_SLAB_EXTENTS, .part0 = pair2, .part0_len = sizeof(pair2),
	};
	struct cinder_rpc_reply srep = {0};
	CHECK(cinder_client_call_ex(cli, &sreq, &srep) == 0 && srep.status == 0,
	      "slab extents rpc on slab 2 succeeds");
	CHECK((srep.flags & CINDER_FLAG_HAS_SLAB_FDS) == 0,
	      "slab 2 already cached from late timed-out reply");
	free(srep.part0);

	struct cinder_mmap_extent ext2 = {
		.backing = CINDER_RANGE_CPU, .slab_or_bar = 2, .offset = 0, .bytes = 16384u,
	};
	struct cinder_map_req mreq2 = {
		.fixed_target = NULL, .length = 16384u, .prot = PROT_READ,
		.extents = &ext2, .nextents = 1,
	};
	void *va2 = NULL;
	CHECK(cinder_client_map(cli, &mreq2, &va2) == 0 && va2 != NULL,
	      "slab 2 installed by late reply is mappable");
	CHECK(((const uint8_t *)va2)[0] == 0x99, "slab 2 bytes match");
	munmap(va2, 16384u);

	cinder_client_close(cli);
	pthread_join(st, NULL);
	mock_server_destroy(&srv);

	uint8_t fds_after[512];
	snapshot_open_fds(fds_after, 512);
	CHECK(count_new_fds(fds_before, fds_after, 512) == 0,
	      "late slab bundle leaked 0 fds after close");

	fake_pool_destroy(&pool);
}

/* ------------------------------------------------------------------------- */
/* Test 8: Adversarial SCM_RIGHTS, Slab Bundle validation, & FD_CLOEXEC      */
/* ------------------------------------------------------------------------- */

static int send_raw_hdr_with_fds(int fd, const struct cinder_msg_hdr *hdr,
				 const int *fds, unsigned int nfds)
{
	if (nfds > 80u)
		return -1;
	struct iovec iov = {
		.iov_base = (void *)hdr,
		.iov_len  = sizeof(*hdr),
	};
	union {
		struct cmsghdr align;
		uint8_t        buf[CMSG_SPACE(sizeof(int) * 80u)];
	} cbuf;
	memset(&cbuf, 0, sizeof(cbuf));

	struct msghdr msg;
	memset(&msg, 0, sizeof(msg));
	msg.msg_iov    = &iov;
	msg.msg_iovlen = 1;
	if (nfds > 0) {
		msg.msg_control    = cbuf.buf;
		msg.msg_controllen = (socklen_t)CMSG_SPACE(sizeof(int) * nfds);
		struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
		cm->cmsg_level = SOL_SOCKET;
		cm->cmsg_type  = SCM_RIGHTS;
		cm->cmsg_len   = (socklen_t)CMSG_LEN(sizeof(int) * nfds);
		memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);
	}
	return (sendmsg(fd, &msg, 0) == (ssize_t)sizeof(*hdr)) ? 0 : -1;
}

static void test_adversarial_scm_rights_and_cloexec(void)
{
	struct fake_slab_pool pool;
	CHECK(fake_pool_init(&pool) == 0, "fake_pool_init");
	pool.vas[0][0] = 0x77;

	/* 8a. Stray SCM_RIGHTS fd sent to cinder_peer_serve() -> -EPROTO */
	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8a");
	struct mock_server_ctx srv;
	mock_server_init(&srv, sv[0], &pool);
	pthread_t st;
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server 8a");
	struct cinder_msg_hdr req_hdr = {
		.magic   = CINDER_WIRE_MAGIC,
		.version = CINDER_WIRE_VERSION,
		.op      = CINDER_OP_PING,
		.req_id  = 1u,
	};
	CHECK(send_raw_hdr_with_fds(sv[1], &req_hdr, &pool.fds[0], 1u) == 0, "send stray fd to server");
	pthread_join(st, NULL);
	CHECK(atomic_load(&srv.serve_rc) == -CINDER_LX_EPROTO,
	      "server rejects stray SCM_RIGHTS with -EPROTO (got %d)", atomic_load(&srv.serve_rc));
	close(sv[1]);
	mock_server_destroy(&srv);

	/* 8b. Stray fd sent to client without CINDER_FLAG_HAS_SLAB_FDS -> -EPROTO */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8b");
	struct cinder_client *cli = NULL;
	struct cinder_client_opts sopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_SYNC_ONLY | CINDER_CLIENT_ADOPT_FD,
		.timeout_ms = 500,
	};
	CHECK(cinder_client_open(&sopts, &cli) == 0, "open 8b");
	struct cinder_msg_hdr rep_hdr = {
		.magic   = CINDER_WIRE_MAGIC,
		.version = CINDER_WIRE_VERSION,
		.op      = CINDER_OP_PING,
		.flags   = 0,
		.req_id  = 1u,
	};
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, &pool.fds[0], 1u) == 0, "inject stray reply fd");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "stray fd without HAS_SLAB_FDS -> -EPROTO");
	cinder_client_close(cli);
	close(sv[0]);

	/* 8c. Mismatched nslab_fds (2) vs attached fds (1) -> -EPROTO */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8c");
	sopts.adopted_fd = sv[1];
	CHECK(cinder_client_open(&sopts, &cli) == 0, "open 8c");
	struct cinder_slab_bundle_hdr bad_bh = { .nslab_fds = 2u, .reserved = 0 };
	struct cinder_slab_desc descs2[2] = {
		{ .slab_id = 0, .reserved = 0, .slab_size = FAKE_SLAB_BYTES },
		{ .slab_id = 1, .reserved = 0, .slab_size = FAKE_SLAB_BYTES },
	};
	rep_hdr.flags       = CINDER_FLAG_HAS_SLAB_FDS;
	rep_hdr.payload_len = (uint32_t)(sizeof(bad_bh) + sizeof(descs2));
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, &pool.fds[0], 1u) == 0, "inject mismatched hdr");
	CHECK(send(sv[0], &bad_bh, sizeof(bad_bh), 0) == (ssize_t)sizeof(bad_bh), "send bad_bh");
	CHECK(send(sv[0], descs2, sizeof(descs2), 0) == (ssize_t)sizeof(descs2), "send descs2");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "mismatched nslab_fds vs attached fds -> -EPROTO");
	cinder_client_close(cli);
	close(sv[0]);

	/* 8d. Duplicate slab_id in same bundle -> -EPROTO */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8d");
	sopts.adopted_fd = sv[1];
	CHECK(cinder_client_open(&sopts, &cli) == 0, "open 8d");
	struct cinder_slab_bundle_hdr dup_bh = { .nslab_fds = 2u, .reserved = 0 };
	struct cinder_slab_desc dup_descs[2] = {
		{ .slab_id = 0, .reserved = 0, .slab_size = FAKE_SLAB_BYTES },
		{ .slab_id = 0, .reserved = 0, .slab_size = FAKE_SLAB_BYTES },
	};
	int dup_fds[2] = { pool.fds[0], pool.fds[1] };
	rep_hdr.flags       = CINDER_FLAG_HAS_SLAB_FDS;
	rep_hdr.payload_len = (uint32_t)(sizeof(dup_bh) + sizeof(dup_descs));
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, dup_fds, 2u) == 0, "inject dup hdr");
	CHECK(send(sv[0], &dup_bh, sizeof(dup_bh), 0) == (ssize_t)sizeof(dup_bh), "send dup_bh");
	CHECK(send(sv[0], dup_descs, sizeof(dup_descs), 0) == (ssize_t)sizeof(dup_descs), "send dup_descs");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "duplicate slab_id in bundle -> -EPROTO");
	cinder_client_close(cli);
	close(sv[0]);

	/* 8e. descs[i].reserved != 0 -> -EPROTO */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8e");
	sopts.adopted_fd = sv[1];
	CHECK(cinder_client_open(&sopts, &cli) == 0, "open 8e");
	struct cinder_slab_bundle_hdr rsv_bh = { .nslab_fds = 1u, .reserved = 0 };
	struct cinder_slab_desc rsv_desc = {
		.slab_id = 0, .reserved = 1u, .slab_size = FAKE_SLAB_BYTES,
	};
	rep_hdr.flags       = CINDER_FLAG_HAS_SLAB_FDS;
	rep_hdr.payload_len = (uint32_t)(sizeof(rsv_bh) + sizeof(rsv_desc));
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, &pool.fds[0], 1u) == 0, "inject reserved hdr");
	CHECK(send(sv[0], &rsv_bh, sizeof(rsv_bh), 0) == (ssize_t)sizeof(rsv_bh), "send rsv_bh");
	CHECK(send(sv[0], &rsv_desc, sizeof(rsv_desc), 0) == (ssize_t)sizeof(rsv_desc), "send rsv_desc");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "descs[0].reserved != 0 -> -EPROTO");
	cinder_client_close(cli);
	close(sv[0]);

	/* 8f. Install slab 0, verify FD_CLOEXEC, then reject overwrite without closing slab 0 */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8f");
	sopts.adopted_fd = sv[1];
	CHECK(cinder_client_open(&sopts, &cli) == 0, "open 8f");

	uint8_t fds_before[512];
	uint8_t fds_after[512];
	snapshot_open_fds(fds_before, 512);

	struct cinder_slab_bundle_hdr ok_bh = { .nslab_fds = 1u, .reserved = 0 };
	struct cinder_slab_desc ok_desc = {
		.slab_id = 0, .reserved = 0, .slab_size = FAKE_SLAB_BYTES,
	};
	rep_hdr.req_id      = 1u;
	rep_hdr.flags       = CINDER_FLAG_HAS_SLAB_FDS;
	rep_hdr.payload_len = (uint32_t)(sizeof(ok_bh) + sizeof(ok_desc));
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, &pool.fds[0], 1u) == 0, "send valid slab 0");
	CHECK(send(sv[0], &ok_bh, sizeof(ok_bh), 0) == (ssize_t)sizeof(ok_bh), "send ok_bh");
	CHECK(send(sv[0], &ok_desc, sizeof(ok_desc), 0) == (ssize_t)sizeof(ok_desc), "send ok_desc");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == 0, "install slab 0");

	/* Drain client's request bytes from sv[0] */
	struct cinder_msg_hdr sink_req;
	CHECK(recv(sv[0], &sink_req, sizeof(sink_req), MSG_WAITALL) == (ssize_t)sizeof(sink_req),
	      "drain req 1");

	/* Verify newly installed slab fd has FD_CLOEXEC set */
	snapshot_open_fds(fds_after, 512);
	int new_fd_count = 0;
	for (int i = 0; i < 512; i++) {
		if (!fds_before[i] && fds_after[i]) {
			int flags = fcntl(i, F_GETFD);
			CHECK(flags != -1 && (flags & FD_CLOEXEC) != 0,
			      "installed slab fd %d has FD_CLOEXEC", i);
			new_fd_count++;
		}
	}
	CHECK(new_fd_count == 1, "exactly 1 new slab fd installed (got %d)", new_fd_count);

	/* Now inject reply attempting to overwrite already-installed slab 0 with slab 1's fd */
	rep_hdr.req_id = 2u;
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, &pool.fds[1], 1u) == 0, "send overwrite slab 0");
	CHECK(send(sv[0], &ok_bh, sizeof(ok_bh), 0) == (ssize_t)sizeof(ok_bh), "send ow_bh");
	CHECK(send(sv[0], &ok_desc, sizeof(ok_desc), 0) == (ssize_t)sizeof(ok_desc), "send ow_desc");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "overwrite of installed slab_id -> -EPROTO");

	/* Verify original slab 0 fd is STILL valid and readable via cinder_client_map() */
	struct cinder_mmap_extent ext0 = {
		.backing     = CINDER_RANGE_CPU,
		.slab_or_bar = 0,
		.offset      = 0,
		.bytes       = 16384u,
	};
	struct cinder_map_req mreq0 = {
		.fixed_target = NULL,
		.length       = 16384u,
		.prot         = PROT_READ,
		.extents      = &ext0,
		.nextents     = 1,
	};
	void *va0 = NULL;
	CHECK(cinder_client_map(cli, &mreq0, &va0) == 0 && va0 != NULL,
	      "original slab 0 still mappable after rejected overwrite");
	CHECK(((const uint8_t *)va0)[0] == 0x77, "original slab 0 bytes intact");
	munmap(va0, 16384u);

	/* Verify rejected overwrite leaked 0 fds */
	uint8_t fds_post_ow[512];
	snapshot_open_fds(fds_post_ow, 512);
	int leaked = count_new_fds(fds_after, fds_post_ow, 512);
	CHECK(leaked == 0, "rejected overwrite leaked 0 fds (got %d)", leaked);

	cinder_client_close(cli);
	close(sv[0]);

	/* 8g. MSG_CTRUNC: > CINDER_MAX_WIRE_SLABS (20) fds -> -EPROTO and 0 leaked fds */
	int many_fds[20];
	for (unsigned int i = 0; i < 20u; i++)
		many_fds[i] = pool.fds[i % FAKE_SLAB_COUNT];

	uint8_t fds_ctrunc_before[512];
	uint8_t fds_ctrunc_after[512];
	snapshot_open_fds(fds_ctrunc_before, 512);

	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8g");
	sopts.adopted_fd = sv[1];
	CHECK(cinder_client_open(&sopts, &cli) == 0, "open 8g");
	rep_hdr.req_id      = 1u;
	rep_hdr.op          = CINDER_OP_PING;
	rep_hdr.flags       = CINDER_FLAG_HAS_SLAB_FDS;
	rep_hdr.payload_len = 0;
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, many_fds, 20u) == 0,
	      "send 20 fds (> CINDER_MAX_WIRE_SLABS) to trigger MSG_CTRUNC");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "MSG_CTRUNC (20 fds) rejected with -EPROTO");
	CHECK(cinder_client_is_gone(cli), "MSG_CTRUNC marks client gone");
	cinder_client_close(cli);
	close(sv[0]);

	snapshot_open_fds(fds_ctrunc_after, 512);
	CHECK(count_new_fds(fds_ctrunc_before, fds_ctrunc_after, 512) == 0,
	      "excess fds (20) leaked 0 fds");

	/* 8h. Kernel MSG_CTRUNC (70 fds > 64-fd recv cmsg buffer): must reject with -EPROTO
	 *     and NOT stack-buffer-overflow under ASan when Darwin leaves cm->cmsg_len untruncated. */
	int huge_fds[70];
	for (unsigned int i = 0; i < 70u; i++)
		huge_fds[i] = pool.fds[i % FAKE_SLAB_COUNT];

	snapshot_open_fds(fds_ctrunc_before, 512);
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 8h");
	sopts.adopted_fd = sv[1];
	CHECK(cinder_client_open(&sopts, &cli) == 0, "open 8h");
	CHECK(send_raw_hdr_with_fds(sv[0], &rep_hdr, huge_fds, 70u) == 0,
	      "send 70 fds to trigger kernel MSG_CTRUNC");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "kernel MSG_CTRUNC (70 fds) rejected with -EPROTO without stack overflow");
	CHECK(cinder_client_is_gone(cli), "kernel MSG_CTRUNC marks client gone");
	cinder_client_close(cli);
	close(sv[0]);

	/* Close any fds XNU's unp_externalize() installed beyond truncated msg_controllen */
	snapshot_open_fds(fds_ctrunc_after, 512);
	for (int i = 0; i < 512; i++) {
		if (!fds_ctrunc_before[i] && fds_ctrunc_after[i])
			close(i);
	}

	fake_pool_destroy(&pool);
}

struct bad_reply_srv_arg {
	int      fd;
	uint16_t override_op;
	int     *fds;
	unsigned int nfds;
};

static void *bad_reply_server_thread(void *varg)
{
	struct bad_reply_srv_arg *a = (struct bad_reply_srv_arg *)varg;
	struct cinder_msg_hdr req;
	if (recv(a->fd, &req, sizeof(req), MSG_WAITALL) != (ssize_t)sizeof(req))
		return NULL;
	struct cinder_msg_hdr rep = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = a->override_op ? a->override_op : req.op,
		.flags       = (a->nfds > 0) ? CINDER_FLAG_HAS_SLAB_FDS : 0u,
		.req_id      = req.req_id,
		.payload_len = 0,
		.status      = 0,
	};
	(void)send_raw_hdr_with_fds(a->fd, &rep, a->fds, a->nfds);
	return NULL;
}

static void test_async_protocol_errors(void)
{
	struct fake_slab_pool pool;
	CHECK(fake_pool_init(&pool) == 0, "fake_pool_init async proto");

	/* Async MSG_CTRUNC (20 fds) -> -EPROTO and 0 leaked fds */
	int many_fds[20];
	for (unsigned int i = 0; i < 20u; i++)
		many_fds[i] = pool.fds[i % FAKE_SLAB_COUNT];

	uint8_t fds_before[512], fds_after[512];
	snapshot_open_fds(fds_before, 512);

	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair async ctrunc");
	struct bad_reply_srv_arg barg = {
		.fd = sv[0], .override_op = 0, .fds = many_fds, .nfds = 20u,
	};
	pthread_t st;
	CHECK(pthread_create(&st, NULL, bad_reply_server_thread, &barg) == 0, "spawn ctrunc srv");
	struct cinder_client *cli = NULL;
	struct cinder_client_opts aopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
		.timeout_ms = 2000,
	};
	CHECK(cinder_client_open(&aopts, &cli) == 0, "open async ctrunc");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "async MSG_CTRUNC rejected with -EPROTO");
	CHECK(cinder_client_is_gone(cli), "async MSG_CTRUNC marks client gone");
	cinder_client_close(cli);
	pthread_join(st, NULL);
	close(sv[0]);

	snapshot_open_fds(fds_after, 512);
	CHECK(count_new_fds(fds_before, fds_after, 512) == 0,
	      "async MSG_CTRUNC leaked 0 fds");

	/* Async mismatched reply opcode -> -EPROTO and terminates reader */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair bad op");
	struct bad_reply_srv_arg op_arg = {
		.fd = sv[0], .override_op = TEST_OP_ECHO, .fds = NULL, .nfds = 0,
	};
	CHECK(pthread_create(&st, NULL, bad_reply_server_thread, &op_arg) == 0, "spawn bad op srv");
	aopts.adopted_fd = sv[1];
	cli = NULL;
	CHECK(cinder_client_open(&aopts, &cli) == 0, "open async bad op");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == -CINDER_LX_EPROTO,
	      "async mismatched hdr.op rejected with -EPROTO");
	CHECK(cinder_client_is_gone(cli), "async mismatched hdr.op terminates reader");
	cinder_client_close(cli);
	pthread_join(st, NULL);
	close(sv[0]);

	fake_pool_destroy(&pool);
}

/* ------------------------------------------------------------------------- */
/* Test 9: Split 1-byte header recv, bar_rw helper, & defensive checks       */
/* ------------------------------------------------------------------------- */

static void *split_byte_server_thread(void *varg)
{
	int fd = (int)(intptr_t)varg;
	struct cinder_msg_hdr req;
	if (recv(fd, &req, sizeof(req), MSG_WAITALL) != (ssize_t)sizeof(req))
		return NULL;
	uint32_t val = 0;
	if (req.payload_len == sizeof(val)) {
		if (recv(fd, &val, sizeof(val), MSG_WAITALL) != (ssize_t)sizeof(val))
			return NULL;
	}
	struct cinder_msg_hdr rep = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = req.op,
		.flags       = 0,
		.req_id      = req.req_id,
		.payload_len = sizeof(val),
		.status      = 0,
	};
	/* Send reply header 1 byte at a time to exercise partial-header loop */
	const uint8_t *p = (const uint8_t *)&rep;
	for (size_t i = 0; i < sizeof(rep); i++) {
		if (send(fd, p + i, 1, 0) != 1)
			return NULL;
		usleep(500);
	}
	uint32_t out = val ^ 0x13579BDFu;
	(void)send(fd, &out, sizeof(out), 0);
	return NULL;
}

static void test_split_header_and_helpers(void)
{
	/* 9a. Split 1-byte header recv */
	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 9a");
	pthread_t st;
	CHECK(pthread_create(&st, NULL, split_byte_server_thread, (void *)(intptr_t)sv[0]) == 0,
	      "spawn split server");

	struct cinder_client *cli = NULL;
	struct cinder_client_opts aopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
		.timeout_ms = 2000,
	};
	CHECK(cinder_client_open(&aopts, &cli) == 0, "open 9a");
	uint32_t in = 0x2468ACE0u, out = 0;
	CHECK(cinder_client_call(cli, TEST_OP_ECHO, &in, sizeof(in), &out, sizeof(out)) == 0,
	      "1-byte split header rpc");
	CHECK(out == (in ^ 0x13579BDFu), "split header payload match");
	cinder_client_close(cli);
	pthread_join(st, NULL);
	close(sv[0]);

	/* 9b. cinder_client_bar_rw() + cinder_peer_reply() & call_ex() defensive checks */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 9b");
	struct mock_server_ctx srv;
	mock_server_init(&srv, sv[0], NULL);
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server 9b");

	struct cinder_client_opts opts9b = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
	};
	CHECK(cinder_client_open(&opts9b, &cli) == 0, "open 9b");

	/* Invalid bar_rw arguments */
	uint64_t bv = 0xCAFEu;
	CHECK(cinder_client_bar_rw(NULL, 0, 0, 4, false, &bv) == -1, "bar_rw NULL cli");
	CHECK(cinder_client_bar_rw(cli, 0, 0, 4, false, NULL) == -1, "bar_rw NULL val");
	CHECK(cinder_client_bar_rw(cli, 0, 0, 3, false, &bv) == -1, "bar_rw invalid width 3");

	/* Write (NOREPLY) followed by read (zero-malloc stack response) */
	uint64_t wval = 0x1122334455667788ULL;
	CHECK(cinder_client_bar_rw(cli, 5, 0x1040u, 8, true, &wval) == 0, "bar_rw write");
	uint64_t rval = 0;
	CHECK(cinder_client_bar_rw(cli, 5, 0x1040u, 8, false, &rval) == 0, "bar_rw read");
	CHECK(rval == (wval ^ (5ULL << 32) ^ 0x1040ULL), "bar_rw read matches written value");

	/* Server-side defensive checks (bad part0/part1 & upper slab_mask bits) */
	CHECK(cinder_client_call(cli, TEST_OP_DEFENSIVE_CHECKS, NULL, 0, NULL, 0) == 0,
	      "cinder_peer_reply defensive checks passed");

	/* Client-side pre-validation of rep->part0 / rep->part1 */
	struct cinder_rpc_req preq = { .op = CINDER_OP_PING };
	struct cinder_rpc_reply bad_rep = { .part0 = NULL, .part0_cap = 16 };
	CHECK(cinder_client_call_ex(cli, &preq, &bad_rep) == -CINDER_LX_EINVAL,
	      "call_ex rejects NULL rep->part0 with part0_cap > 0");

	/* Early validation failure with non-NULL stack resp and resp_len == 0 must NOT free(stack_buf) */
	uint8_t stack_buf[32] = {0};
	CHECK(cinder_client_call(NULL, CINDER_OP_PING, NULL, 0, stack_buf, 0) == -CINDER_LX_EINVAL,
	      "cinder_client_call(NULL, ..., stack_buf, 0) -> -EINVAL without freeing stack_buf");
	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 8, stack_buf, 0) == -CINDER_LX_EINVAL,
	      "cinder_client_call(cli, ..., NULL, 8, stack_buf, 0) -> -EINVAL without freeing stack_buf");

	CHECK(cinder_client_call(cli, CINDER_OP_PING, NULL, 0, NULL, 0) == 0,
	      "connection healthy after call_ex -EINVAL");

	cinder_client_close(cli);
	pthread_join(st, NULL);
	mock_server_destroy(&srv);
}

/* ------------------------------------------------------------------------- */
/* Test 10: Concurrent cinder_client_close() + cinder_client_map() stress    */
/* ------------------------------------------------------------------------- */

#define MAP_STRESS_WORKERS 4
#define MAP_STRESS_EXTENTS 1024u

struct map_stress_shared {
	struct cinder_client           *cli;
	const struct cinder_mmap_extent *extents;
	uint32_t                        nextents;
	uint64_t                        length;
	pthread_mutex_t                 gate_lock;
	pthread_cond_t                  gate_cv;
	int                             ready_count;
};

struct map_stress_worker_arg {
	struct map_stress_shared *sh;
	int32_t                   rc;
	bool                      bad_bytes;
};

static void *map_stress_worker(void *varg)
{
	struct map_stress_worker_arg *a = (struct map_stress_worker_arg *)varg;
	struct map_stress_shared *sh = a->sh;

	/* Warm up on CPU with a 1-extent map before racing against close */
	struct cinder_map_req warm = {
		.fixed_target = NULL,
		.length       = 16384u,
		.prot         = PROT_READ,
		.flags        = CINDER_MAP_ROLLBACK_UNMAP,
		.extents      = sh->extents,
		.nextents     = 1,
	};
	void *wva = NULL;
	if (cinder_client_map(sh->cli, &warm, &wva) == 0 && wva != NULL)
		munmap(wva, 16384u);

	struct cinder_map_req big = {
		.fixed_target = NULL,
		.length       = sh->length,
		.prot         = PROT_READ,
		.flags        = CINDER_MAP_ROLLBACK_UNMAP,
		.extents      = sh->extents,
		.nextents     = sh->nextents,
	};

	pthread_mutex_lock(&sh->gate_lock);
	sh->ready_count++;
	if (sh->ready_count == MAP_STRESS_WORKERS)
		pthread_cond_broadcast(&sh->gate_cv);
	pthread_mutex_unlock(&sh->gate_lock);

	void *va = NULL;
	int32_t rc = cinder_client_map(sh->cli, &big, &va);
	a->rc = rc;
	if (rc == 0 && va != NULL) {
		const uint8_t *p = (const uint8_t *)va;
		if (p[0] != 0xAB || p[16384u] != 0xCD)
			a->bad_bytes = true;
		munmap(va, (size_t)sh->length);
	}
	return NULL;
}

static void test_concurrent_close_and_map_stress(void)
{
	struct fake_slab_pool pool;
	CHECK(fake_pool_init(&pool) == 0, "fake_pool_init stress");
	pool.vas[0][0] = 0xAB;
	pool.vas[1][0] = 0xCD;

	struct cinder_mmap_extent *extents =
		(struct cinder_mmap_extent *)calloc(MAP_STRESS_EXTENTS, sizeof(*extents));
	CHECK(extents != NULL, "alloc stress extents");
	for (uint32_t i = 0; i < MAP_STRESS_EXTENTS; i++) {
		extents[i].backing     = CINDER_RANGE_CPU;
		extents[i].slab_or_bar = i & 1u;
		extents[i].offset      = 0;
		extents[i].bytes       = 16384u;
	}

	for (int round = 0; round < 6; round++) {
		int sv[2];
		CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair stress %d", round);
		struct mock_server_ctx srv;
		mock_server_init(&srv, sv[0], &pool);
		pthread_t st;
		CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0,
		      "spawn stress server %d", round);

		struct cinder_client *cli = NULL;
		struct cinder_client_opts aopts = {
			.adopted_fd = sv[1],
			.flags      = CINDER_CLIENT_ADOPT_FD,
		};
		CHECK(cinder_client_open(&aopts, &cli) == 0, "open stress %d", round);

		/* Install slabs 0 and 1 into client cache */
		uint32_t pair[2] = { 0, 1 };
		struct cinder_rpc_req r = {
			.op = TEST_OP_SLAB_EXTENTS, .part0 = pair, .part0_len = sizeof(pair),
		};
		struct cinder_rpc_reply rep = {0};
		CHECK(cinder_client_call_ex(cli, &r, &rep) == 0 && rep.status == 0,
		      "install slabs stress %d", round);
		free(rep.part0);

		struct map_stress_shared sh = {
			.cli         = cli,
			.extents     = extents,
			.nextents    = MAP_STRESS_EXTENTS,
			.length      = (uint64_t)MAP_STRESS_EXTENTS * 16384u,
			.ready_count = 0,
		};
		pthread_mutex_init(&sh.gate_lock, NULL);
		pthread_cond_init(&sh.gate_cv, NULL);

		struct map_stress_worker_arg wargs[MAP_STRESS_WORKERS];
		pthread_t wt[MAP_STRESS_WORKERS];
		for (int i = 0; i < MAP_STRESS_WORKERS; i++) {
			memset(&wargs[i], 0, sizeof(wargs[i]));
			wargs[i].sh = &sh;
			CHECK(pthread_create(&wt[i], NULL, map_stress_worker, &wargs[i]) == 0,
			      "spawn map worker %d.%d", round, i);
		}

		pthread_mutex_lock(&sh.gate_lock);
		while (sh.ready_count < MAP_STRESS_WORKERS)
			pthread_cond_wait(&sh.gate_cv, &sh.gate_lock);
		pthread_mutex_unlock(&sh.gate_lock);

		/* Let all 4 hot workers enter the 1024-extent mmap loop, then race close() */
		usleep(1000);
		cinder_client_close(cli);

		for (int i = 0; i < MAP_STRESS_WORKERS; i++) {
			pthread_join(wt[i], NULL);
			CHECK(wargs[i].rc == 0 || wargs[i].rc == -CINDER_LX_ESHUTDOWN,
			      "stress %d.%d rc=%d (expected 0 or -ESHUTDOWN, never -EBADF)",
			      round, i, wargs[i].rc);
			CHECK(!wargs[i].bad_bytes, "stress %d.%d mapped bytes intact", round, i);
		}

		pthread_cond_destroy(&sh.gate_cv);
		pthread_mutex_destroy(&sh.gate_lock);
		pthread_join(st, NULL);
		mock_server_destroy(&srv);
	}

	free(extents);
	fake_pool_destroy(&pool);
}

static void test_power_wire_contracts(void)
{
	CHECK(CINDER_OP_POWER_GET == 0x11 && CINDER_OP_POWER_SET == 0x12, "power opcodes");
	CHECK(sizeof(struct cinder_power_range_u32) == 12, "range size");
	CHECK(sizeof(struct cinder_power_fan_curve_point) == 4, "curve point size");
	CHECK(sizeof(struct cinder_power_state_resp) == 440, "state resp size");
	CHECK(sizeof(struct cinder_power_set_req) == 80, "set req size");
	CHECK(sizeof(struct cinder_telemetry_resp) == 376, "telemetry size");

	const uint32_t caps[] = {
		CINDER_POWER_CAP_POWER_LIMIT, CINDER_POWER_CAP_POWER_NOW, CINDER_POWER_CAP_FAN_RPM,
		CINDER_POWER_CAP_FAN_PWM, CINDER_POWER_CAP_OVERDRIVE, CINDER_POWER_CAP_ACOUSTIC_LIMIT,
		CINDER_POWER_CAP_ACOUSTIC_TARGET, CINDER_POWER_CAP_FAN_TARGET_TEMP,
		CINDER_POWER_CAP_FAN_MIN_PWM, CINDER_POWER_CAP_ZERO_RPM, CINDER_POWER_CAP_FAN_CURVE };
	uint32_t acc = 0;
	for (size_t i = 0; i < sizeof(caps) / sizeof(caps[0]); i++) {
		CHECK(caps[i] == (1u << i) && !(acc & caps[i]), "cap bit %zu", i);
		acc |= caps[i];
	}
	CHECK(acc == 0x7FFu, "caps complete");

	const uint32_t fields[] = {
		CINDER_POWER_FIELD_POWER_LIMIT, CINDER_POWER_FIELD_ACOUSTIC_LIMIT,
		CINDER_POWER_FIELD_ACOUSTIC_TARGET, CINDER_POWER_FIELD_FAN_TARGET_TEMP,
		CINDER_POWER_FIELD_FAN_MIN_PWM, CINDER_POWER_FIELD_ZERO_RPM, CINDER_POWER_FIELD_FAN_CURVE };
	acc = 0;
	for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); i++) {
		CHECK(fields[i] == (1u << i) && !(acc & fields[i]), "field bit %zu", i);
		acc |= fields[i];
	}
	CHECK(acc == CINDER_POWER_FIELD_ALL && acc == 0x7Fu, "fields complete");
	CHECK(CINDER_POWER_FIELD_ALL_FAN == (CINDER_POWER_FIELD_ALL & ~CINDER_POWER_FIELD_POWER_LIMIT),
	      "ALL_FAN excludes power limit");

	CHECK((CINDER_POWER_SRC_BOOT_DEFAULT | CINDER_POWER_SRC_SAVED_CONFIG |
	       CINDER_POWER_SRC_CLI_OVERRIDE | CINDER_POWER_SRC_LIVE_RPC) == 0xFu &&
	      CINDER_POWER_SRC_BOOT_DEFAULT == 1u && CINDER_POWER_SRC_LIVE_RPC == 8u, "src bits");
	CHECK((CINDER_POWER_SET_FLAG_PERSIST & CINDER_POWER_SET_FLAG_ALLOW_OVER_DEFAULT) == 0, "set flags");
	CHECK(CINDER_POWER_MAX_FAN_CURVE_POINTS == 5u, "max curve points");

	struct cinder_telemetry_resp t;
	memset(&t, 0, sizeof(t));
	t.sensor_valid_mask = CINDER_SENSOR_POWER_CAP_VALID | CINDER_SENSOR_FAN_VALID;
	t.power_cap_w = 230;
	t.power_cap_default_w = 300;
	t.fan_rpm = 1650;
	t.fan_pwm_pct = 42;
	CHECK(t.power_cap_w == 230 && t.power_cap_default_w == 300, "power cap fields");
	CHECK(t.fan_rpm == 1650 && t.fan_pwm_pct == 42, "fan fields");
	CHECK(t.sensor_valid_mask == ((1u << 7) | (1u << 8)), "sensor valid bits");
}

static void cuda_wire_mock_on_request(struct cinder_peer *peer,
				      const struct cinder_msg_hdr *hdr,
				      const uint8_t *payload,
				      void *user_ctx)
{
	(void)payload;
	(void)user_ctx;
	if (hdr->op == CINDER_OP_CUDA_INFO) {
		struct cinder_cuda_info_resp resp;
		memset(&resp, 0, sizeof(resp));
		resp.vendor_id             = 0x10deu;
		resp.device_id             = 0x2204u;
		resp.revision_id           = 0xa1u;
		resp.cc_major              = 8u;
		resp.cc_minor              = 6u;
		resp.sm_count              = 82u;
		resp.warp_size             = 32u;
		resp.max_threads_per_block = 1024u;
		resp.max_shared_per_block  = 49152u;
		resp.max_shared_per_sm     = 101376u;
		resp.total_mem             = 24ULL << 30;
		snprintf(resp.name, sizeof(resp.name), "NVIDIA GeForce RTX 3090");
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0,
					       &resp, (uint32_t)sizeof(resp));
		return;
	}
	(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOSYS, NULL, 0u);
}

struct cuda_peer_thr_arg { int fd; };

static void *cuda_peer_thread_fn(void *arg)
{
	struct cuda_peer_thr_arg *a = (struct cuda_peer_thr_arg *)arg;
	struct cinder_peer_callbacks cb = { .on_request = cuda_wire_mock_on_request };
	(void)cinder_peer_serve(a->fd, NULL, &cb, NULL);
	return NULL;
}

static void test_cuda_wire_contracts(void)
{
	CHECK(CINDER_OP_CUDA_INFO == 0x300u, "CUDA_INFO opcode mismatch");
	CHECK(CINDER_OP_CUDA_GRAPH_DESTROY == 0x315u, "CUDA_GRAPH_DESTROY opcode mismatch");
	CHECK(CINDER_OP_IMPORT_IOSURF == 0x200u, "IMPORT_IOSURF must stay at 0x200");
	CHECK(CINDER_CUDA_MAX_CHUNK_BYTES <= CINDER_MAX_PAYLOAD_BYTES,
	      "CUDA chunk size must fit inside CINDER_MAX_PAYLOAD_BYTES");

	int sv[2] = { -1, -1 };
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair failed");

	struct cuda_peer_thr_arg targ = { .fd = sv[1] };
	pthread_t thr;
	CHECK(pthread_create(&thr, NULL, cuda_peer_thread_fn, &targ) == 0, "pthread_create failed");

	struct cinder_client_opts opts = {
		.adopted_fd = sv[0],
		.flags      = CINDER_CLIENT_ADOPT_FD | CINDER_CLIENT_SYNC_ONLY,
		.timeout_ms = 2000u,
	};
	struct cinder_client *cli = NULL;
	CHECK(cinder_client_open(&opts, &cli) == 0 && cli != NULL, "cinder_client_open failed");

	struct cinder_cuda_info_resp got;
	memset(&got, 0, sizeof(got));
	CHECK(cinder_client_call(cli, CINDER_OP_CUDA_INFO, NULL, 0u,
				 &got, (uint32_t)sizeof(got)) == 0,
	      "CUDA_INFO call failed");
	CHECK(got.vendor_id == 0x10deu && got.device_id == 0x2204u &&
	      got.revision_id == 0xa1u && got.cc_major == 8u && got.cc_minor == 6u &&
	      got.sm_count == 82u && got.warp_size == 32u &&
	      got.total_mem == (24ULL << 30) &&
	      strcmp(got.name, "NVIDIA GeForce RTX 3090") == 0,
	      "CUDA_INFO payload round-trip mismatch");

	cinder_client_close(cli);
	pthread_join(thr, NULL);
}

static void test_listen_unix_hardening(void)
{
	char dir_tmpl[] = "/tmp/cinder_wire_sock_XXXXXX";
	char *dir = mkdtemp(dir_tmpl);
	CHECK(dir != NULL, "mkdtemp failed: %s", strerror(errno));

	char sock_path[104];
	char reg_path[104];
	char sym_path[104];
	snprintf(sock_path, sizeof(sock_path), "%s/c.sock", dir);
	snprintf(reg_path, sizeof(reg_path), "%s/regular", dir);
	snprintf(sym_path, sizeof(sym_path), "%s/link", dir);

	mode_t orig_umask = umask(0002);
	int lfd = cinder_wire_listen_unix(sock_path, 16);
	mode_t after_umask = umask(orig_umask);
	CHECK(lfd >= 0, "cinder_wire_listen_unix failed: %s", strerror(errno));
	CHECK(after_umask == 0002, "umask not restored on success (got %04o)", (unsigned)after_umask);
	CHECK((fcntl(lfd, F_GETFD) & FD_CLOEXEC) != 0, "listen fd must have FD_CLOEXEC");

	struct stat st;
	CHECK(lstat(sock_path, &st) == 0 && S_ISSOCK(st.st_mode), "bound path is not a socket");
	CHECK((st.st_mode & 0777) == 0600, "socket mode expected 0600, got %04o", (unsigned)(st.st_mode & 0777));

	/* Verify a client can connect and be accepted. */
	int cfd = socket(AF_UNIX, SOCK_STREAM, 0);
	CHECK(cfd >= 0, "client socket failed");
	struct sockaddr_un addr;
	memset(&addr, 0, sizeof(addr));
	addr.sun_family = AF_UNIX;
	strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
	CHECK(connect(cfd, (struct sockaddr *)&addr, sizeof(addr)) == 0, "connect failed: %s", strerror(errno));
	int afd = accept(lfd, NULL, NULL);
	CHECK(afd >= 0, "accept failed: %s", strerror(errno));
	close(afd);
	close(cfd);
	close(lfd);

	/* Re-binding over a stale Unix socket succeeds. */
	lfd = cinder_wire_listen_unix(sock_path, 16);
	CHECK(lfd >= 0, "stale socket rebind failed: %s", strerror(errno));
	close(lfd);
	unlink(sock_path);

	/* Existing regular file and symlink must NOT be unlinked. */
	int rfd = open(reg_path, O_CREAT | O_WRONLY | O_TRUNC, 0600);
	CHECK(rfd >= 0, "create regular file failed");
	close(rfd);
	CHECK(symlink(reg_path, sym_path) == 0, "create symlink failed");

	orig_umask = umask(0002);
	errno = 0;
	int bad1 = cinder_wire_listen_unix(reg_path, 16);
	int err1 = errno;
	after_umask = umask(orig_umask);
	CHECK(bad1 < 0 && err1 == EEXIST, "expected EEXIST on regular file (got rc=%d errno=%d)", bad1, err1);
	CHECK(after_umask == 0002, "umask not restored on regular-file failure");
	CHECK(lstat(reg_path, &st) == 0 && S_ISREG(st.st_mode), "regular file must remain intact");

	errno = 0;
	int bad2 = cinder_wire_listen_unix(sym_path, 16);
	int err2 = errno;
	CHECK(bad2 < 0 && err2 == EEXIST, "expected EEXIST on symlink (got rc=%d errno=%d)", bad2, err2);
	CHECK(lstat(sym_path, &st) == 0 && S_ISLNK(st.st_mode), "symlink must remain intact");

	/* Symlink pointing to an existing Unix socket must fail with EEXIST without unlinking either. */
	lfd = cinder_wire_listen_unix(sock_path, 16);
	CHECK(lfd >= 0, "create target socket failed: %s", strerror(errno));
	char sock_sym[104];
	snprintf(sock_sym, sizeof(sock_sym), "%s/sock_link", dir);
	CHECK(symlink(sock_path, sock_sym) == 0, "create symlink-to-socket failed");
	errno = 0;
	int bad_sym_sock = cinder_wire_listen_unix(sock_sym, 16);
	int err_sym_sock = errno;
	CHECK(bad_sym_sock < 0 && err_sym_sock == EEXIST,
	      "expected EEXIST on symlink-to-socket (got rc=%d errno=%d)", bad_sym_sock, err_sym_sock);
	CHECK(lstat(sock_sym, &st) == 0 && S_ISLNK(st.st_mode), "symlink-to-socket must remain intact");
	CHECK(lstat(sock_path, &st) == 0 && S_ISSOCK(st.st_mode), "target socket must remain intact");
	close(lfd);
	unlink(sock_sym);
	unlink(sock_path);

	/* bind() failure path (ENOENT) must restore caller umask and preserve errno. */
	char missing_path[104];
	snprintf(missing_path, sizeof(missing_path), "%s/no_such_dir/c.sock", dir);
	orig_umask = umask(0002);
	errno = 0;
	int bad_bind = cinder_wire_listen_unix(missing_path, 16);
	int err_bind = errno;
	after_umask = umask(orig_umask);
	CHECK(bad_bind < 0 && err_bind == ENOENT,
	      "expected ENOENT on missing parent dir (got rc=%d errno=%d)", bad_bind, err_bind);
	CHECK(after_umask == 0002, "umask not restored on bind() failure (got %04o)", (unsigned)after_umask);

	/* Invalid path inputs (NULL, empty, overlong) return -1 with EINVAL. */
	errno = 0;
	CHECK(cinder_wire_listen_unix(NULL, 16) < 0 && errno == EINVAL, "NULL path must return EINVAL");
	errno = 0;
	CHECK(cinder_wire_listen_unix("", 16) < 0 && errno == EINVAL, "empty path must return EINVAL");
	char overlong[256];
	memset(overlong, 'a', sizeof(overlong) - 1);
	overlong[sizeof(overlong) - 1] = '\0';
	errno = 0;
	CHECK(cinder_wire_listen_unix(overlong, 16) < 0 && errno == EINVAL, "overlong path must return EINVAL");

	unlink(sym_path);
	unlink(reg_path);
	rmdir(dir);
}

int main(void)
{
	test_errno_and_strerror();
	test_extent_coalescer();
	test_multiplex_and_framing();
	test_slab_bundle_and_map();
	test_sync_timeout_disconnect_and_once();
	test_concurrent_close_under_active_calls();
	test_async_idle_and_per_call_timeout();
	test_adversarial_scm_rights_and_cloexec();
	test_async_protocol_errors();
	test_split_header_and_helpers();
	test_concurrent_close_and_map_stress();
	test_power_wire_contracts();
	test_listen_unix_hardening();
	test_cuda_wire_contracts();

	if (g_failures == 0) {
		printf("ALL CINDER WIRE v2 OFFLINE TESTS PASSED (14/14 suites)\n");
		return 0;
	}
	fprintf(stderr, "CINDER WIRE v2 TESTS FAILED (%d failures)\n", g_failures);
	return 1;
}
