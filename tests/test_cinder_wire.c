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

	fake_pool_destroy(&pool);
}

/* ------------------------------------------------------------------------- */
/* Mock daemon server for socketpair integration tests                       */
/* ------------------------------------------------------------------------- */

enum {
	TEST_OP_ECHO         = 0x301,
	TEST_OP_SLOW_ECHO    = 0x302,
	TEST_OP_NOREPLY_PING = 0x303,
	TEST_OP_FAULT_REPLY  = 0x304,
	TEST_OP_SLAB_EXTENTS = 0x305,
	TEST_OP_FAIL_SLAB    = 0x306,
	TEST_OP_STALL        = 0x307,
};

struct mock_server_ctx {
	int                    fd;
	struct fake_slab_pool *pool;
	struct cinder_slab_ops slab_ops;
	struct cinder_peer    *peer;
	atomic_uint            noreply_count;
	atomic_bool            disconnect_seen;
	atomic_int             late_reply_rc;
	pthread_mutex_t        async_lock;
	pthread_t              slow_thread;
	bool                   slow_started;
};

struct slow_reply_arg {
	struct cinder_peer *peer;
	uint16_t            op;
	uint32_t            req_id;
	uint32_t            val;
};

static void *slow_reply_worker(void *varg)
{
	struct slow_reply_arg *a = (struct slow_reply_arg *)varg;
	usleep(25000); /* 25 ms so fast replies overtake us out of order */
	uint32_t out = a->val ^ 0x5A5A5A5Au;
	struct cinder_reply_spec rs = {
		.op        = a->op,
		.req_id    = a->req_id,
		.status    = 0,
		.part0     = &out,
		.part0_len = sizeof(out),
	};
	(void)cinder_peer_reply(a->peer, &rs);
	free(a);
	return NULL;
}

static void mock_on_open(struct cinder_peer *peer, void *vctx)
{
	struct mock_server_ctx *s = (struct mock_server_ctx *)vctx;
	s->peer = peer;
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
	struct cinder_reply_spec rs = { .op = CINDER_OP_PING, .req_id = 999, .status = 0 };
	int32_t late = cinder_peer_reply(peer, &rs);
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
	case CINDER_OP_PING: {
		struct cinder_reply_spec rs = { .op = hdr->op, .req_id = hdr->req_id };
		(void)cinder_peer_reply(peer, &rs);
		return;
	}
	case TEST_OP_NOREPLY_PING:
		atomic_fetch_add(&s->noreply_count, 1u);
		return;

	case TEST_OP_ECHO: {
		struct cinder_reply_spec rs = {
			.op        = hdr->op,
			.req_id    = hdr->req_id,
			.part0     = payload,
			.part0_len = hdr->payload_len,
		};
		(void)cinder_peer_reply(peer, &rs);
		return;
	}

	case TEST_OP_SLOW_ECHO: {
		uint32_t val = 0;
		if (hdr->payload_len >= sizeof(val))
			memcpy(&val, payload, sizeof(val));
		struct slow_reply_arg *a = (struct slow_reply_arg *)calloc(1, sizeof(*a));
		a->peer   = peer;
		a->op     = hdr->op;
		a->req_id = hdr->req_id;
		a->val    = val;
		pthread_mutex_lock(&s->async_lock);
		if (pthread_create(&s->slow_thread, NULL, slow_reply_worker, a) == 0)
			s->slow_started = true;
		else
			free(a);
		pthread_mutex_unlock(&s->async_lock);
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
		return;

	default: {
		struct cinder_reply_spec rs = {
			.op     = hdr->op,
			.req_id = hdr->req_id,
			.status = -CINDER_LX_ENOTTY,
		};
		(void)cinder_peer_reply(peer, &rs);
		return;
	}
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
	(void)cinder_peer_serve(s->fd, &s->slab_ops, &cb, s);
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
	memset(&srv, 0, sizeof(srv));
	srv.fd                  = sv[0];
	srv.pool                = &pool;
	srv.slab_ops.ctx        = &pool;
	srv.slab_ops.va_to_slab = fake_va_to_slab;
	srv.slab_ops.slab_fd    = fake_slab_fd;
	pthread_mutex_init(&srv.async_lock, NULL);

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

	pthread_mutex_destroy(&srv.async_lock);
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
	memset(&srv, 0, sizeof(srv));
	srv.fd                  = sv[0];
	srv.pool                = &pool;
	srv.slab_ops.ctx        = &pool;
	srv.slab_ops.va_to_slab = fake_va_to_slab;
	srv.slab_ops.slab_fd    = fake_slab_fd;
	pthread_mutex_init(&srv.async_lock, NULL);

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
	pthread_mutex_destroy(&srv.async_lock);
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
		memset(&srv, 0, sizeof(srv));
		srv.fd = cfd;
		pthread_mutex_init(&srv.async_lock, NULL);
		static const struct cinder_peer_callbacks cb = {
			.on_open       = mock_on_open,
			.on_request    = mock_on_request,
			.on_disconnect = mock_on_disconnect,
		};
		(void)cinder_peer_serve(cfd, NULL, &cb, &srv);
		pthread_mutex_destroy(&srv.async_lock);
	}
	return NULL;
}

static void test_sync_timeout_disconnect_and_once(void)
{
	/* 5a. Sync-only timeout -> -ETIMEDOUT + marks client gone */
	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
	struct mock_server_ctx srv;
	memset(&srv, 0, sizeof(srv));
	srv.fd = sv[0];
	pthread_mutex_init(&srv.async_lock, NULL);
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
	pthread_mutex_destroy(&srv.async_lock);

	/* 5b. Abrupt daemon shutdown wakes blocked async client with -ENODEV */
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair 2");
	memset(&srv, 0, sizeof(srv));
	srv.fd = sv[0];
	pthread_mutex_init(&srv.async_lock, NULL);
	CHECK(pthread_create(&st, NULL, mock_server_thread, &srv) == 0, "spawn server 2");

	struct cinder_client_opts aopts = {
		.adopted_fd = sv[1],
		.flags      = CINDER_CLIENT_ADOPT_FD,
	};
	CHECK(cinder_client_open(&aopts, &cli) == 0, "async open");
	struct stall_waiter_arg wa = { .cli = cli };
	pthread_t wt;
	CHECK(pthread_create(&wt, NULL, stall_waiter_thread, &wa) == 0, "spawn waiter");
	usleep(20000);
	cinder_peer_shutdown(srv.peer);
	pthread_join(wt, NULL);
	CHECK(wa.rc == -CINDER_LX_ENODEV, "disconnect wakes waiter with -ENODEV (got %d)", wa.rc);
	CHECK(cinder_client_is_gone(cli), "client marked gone");
	cinder_client_close(cli);
	pthread_join(st, NULL);
	pthread_mutex_destroy(&srv.async_lock);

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

int main(void)
{
	test_errno_and_strerror();
	test_extent_coalescer();
	test_multiplex_and_framing();
	test_slab_bundle_and_map();
	test_sync_timeout_disconnect_and_once();

	if (g_failures == 0) {
		printf("ALL CINDER WIRE v2 OFFLINE TESTS PASSED (5/5 suites)\n");
		return 0;
	}
	fprintf(stderr, "CINDER WIRE v2 TESTS FAILED (%d failures)\n", g_failures);
	return 1;
}
