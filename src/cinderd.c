/*
 * Cinder Stage 1b: cinderd.c
 *
 * Persistent zero-SIP userspace AMD RDNA 4 runtime daemon.
 * Owns stock Apple-signed TinyGPU.app (via tinygpu_bridge) and upstream
 * Linux amdgpu + amdkfd + DRM/TTM (via libmacamgdu-cinder.a), and serves
 * macOS client processes over a Unix domain socket with zero-copy DART
 * slab shared memory (SCM_RIGHTS).
 */

#include "cinder_wire.h"
#include "cinderd_hsa.h"
#include "tinygpu_bridge.h"

#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <libproc.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <rt/bootstrap.h>
#include <rt/drm_info.h>
#include <rt/klog.h>
#include <rt/lx_abi.h>
#include <rt/lx_files.h>

struct rt_device;
struct pci_dev;

extern struct rt_device *rt_device_alloc(void);
extern void              rt_device_free(struct rt_device *dev);
extern struct pci_dev   *rt_device_get_pdev(struct rt_device *dev);
extern int               rt_pci_probe_result(struct pci_dev *dev);
extern int               fw_table_register_embedded(void);
extern size_t            fw_table_count(void);
extern unsigned int      amdgpu_pp_feature_mask;

#define CINDER_PP_PCIE_DPM_MASK 0x4u
#define CINDER_SYNTH_HDP_HANDLE 0xC1D3484450000001ULL
#define CINDER_KFD_MMAP_TYPE_MASK (0x3ULL << 62)
#define CINDER_KFD_MMAP_TYPE_MMIO (0x0ULL << 62)

/* ------------------------------------------------------------------------- */
/* Global daemon state                                                       */
/* ------------------------------------------------------------------------- */

static struct pci_dev     *g_pdev = NULL;
static struct rt_drm_info *g_drm_info = NULL;
static pthread_mutex_t     g_drm_info_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t            g_start_ns = 0;
static int                 g_listen_fd = -1;
static int                 g_lock_fd = -1;
static int                 g_stop_pipe[2] = { -1, -1 };
static char                g_sock_path[256] = CINDER_DEFAULT_SOCK_PATH;
static atomic_bool         g_stopping = false;
static uint64_t            g_klog_cur = 0;

#define CINDER_TELEMETRY_CACHE_NS (250ULL * 1000000ULL)

struct cinder_sensor_cache {
	uint64_t                     timestamp_ns;
	bool                         valid;
	struct cinder_telemetry_resp snapshot;
};

static struct cinder_sensor_cache g_sensor_cache = {0};

static uint64_t monotonic_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Matches Linux UAPI drm/amdgpu_drm.h query IDs and memory_info layout */
#define CINDER_AMDGPU_INFO_MEMORY            0x19u
#define CINDER_AMDGPU_INFO_SENSOR            0x1Du
#define CINDER_AMDGPU_SENSOR_GFX_SCLK        0x1u
#define CINDER_AMDGPU_SENSOR_GFX_MCLK        0x2u
#define CINDER_AMDGPU_SENSOR_GPU_TEMP        0x3u
#define CINDER_AMDGPU_SENSOR_GPU_LOAD        0x4u
#define CINDER_AMDGPU_SENSOR_GPU_AVG_POWER   0x5u
#define CINDER_AMDGPU_SENSOR_VDDGFX          0x7u
#define CINDER_AMDGPU_SENSOR_GPU_INPUT_POWER 0xCu

struct cinder_amdgpu_heap_info {
	uint64_t total_heap_size;
	uint64_t usable_heap_size;
	uint64_t heap_usage;
	uint64_t max_allocation;
};

struct cinder_amdgpu_memory_info {
	struct cinder_amdgpu_heap_info vram;
	struct cinder_amdgpu_heap_info cpu_accessible_vram;
	struct cinder_amdgpu_heap_info gtt;
};

struct cinder_conn {
	struct cinder_conn       *next;
	int                       fd;
	pid_t                     peer_pid;
	char                      peer_comm[32];
	struct rt_lx_client      *lx;
	struct cinder_hsa_client *hsa;
	pthread_mutex_t           lx_lock;
	pthread_mutex_t           write_lock;
	uint32_t                  sent_slabs_mask;
	atomic_bool               closed;
	atomic_bool               has_gpu_session;
	pthread_t                 thread;
};

static pthread_mutex_t    g_conns_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t     g_conns_cv   = PTHREAD_COND_INITIALIZER;
static struct cinder_conn *g_conns     = NULL;
static unsigned int       g_conn_count = 0;

static void dump_klog(uint64_t *cursor)
{
	char buf[LINUXU_KLOG_CAPACITY + 1];
	uint64_t end = 0;
	for (;;) {
		size_t n = klog_read(cursor, buf, LINUXU_KLOG_CAPACITY, &end);
		if (n == 0)
			break;
		fwrite(buf, 1, n, stderr);
		if (*cursor >= end)
			break;
	}
	fflush(stderr);
}

static void event_sink(const char *text)
{
	if (text)
		fprintf(stderr, "[klog-event] %s\n", text);
}

static void crash_handler(int sig, siginfo_t *si, void *uap)
{
	if ((sig == SIGSEGV || sig == SIGBUS) && cinder_bridge_handle_bar0_fault(si, uap))
		return;
	fprintf(stderr, "\n=== cinderd CRASH: signal %d si_code=%d fault_addr=%p ===\n",
		sig, si ? si->si_code : 0, si ? si->si_addr : NULL);
	void *frames[32];
	int nf = backtrace(frames, 32);
	backtrace_symbols_fd(frames, nf, STDERR_FILENO);
	fprintf(stderr, "\n=== klog up to crash ===\n");
	dump_klog(&g_klog_cur);
	cinder_bridge_close();
	_exit(128 + sig);
}

static void stop_signal_handler(int sig)
{
	(void)sig;
	atomic_store(&g_stopping, true);
	if (g_stop_pipe[1] >= 0) {
		char b = 1;
		ssize_t r = write(g_stop_pipe[1], &b, 1);
		(void)r;
	}
}

/* ------------------------------------------------------------------------- */
/* Socket I/O helpers (strictly aligned SCM_RIGHTS on header sendmsg)        */
/* ------------------------------------------------------------------------- */

static int send_all(int fd, const void *buf, size_t len)
{
	const uint8_t *p = (const uint8_t *)buf;
	while (len > 0) {
		ssize_t n = send(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (n == 0)
			return -1;
		p += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static int recv_all(int fd, void *buf, size_t len)
{
	uint8_t *p = (uint8_t *)buf;
	while (len > 0) {
		ssize_t n = recv(fd, p, len, 0);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		if (n == 0)
			return -1;
		p += (size_t)n;
		len -= (size_t)n;
	}
	return 0;
}

static int send_reply_locked(struct cinder_conn *conn, uint16_t op, uint32_t flags,
			     uint32_t req_id, int32_t status,
			     const void *payload, uint32_t payload_len,
			     const int *fds, unsigned int nfds)
{
	if (atomic_load(&conn->closed))
		return -1;

	struct cinder_msg_hdr hdr = {
		.magic       = CINDER_WIRE_MAGIC,
		.version     = CINDER_WIRE_VERSION,
		.op          = op,
		.flags       = flags | (nfds > 0 ? CINDER_FLAG_HAS_SLAB_FDS : 0u),
		.req_id      = req_id,
		.payload_len = payload_len,
		.status      = status,
	};

	if (nfds > 0) {
		struct iovec iov = { .iov_base = &hdr, .iov_len = sizeof(hdr) };
		uint8_t cbuf[CMSG_SPACE(sizeof(int) * CINDER_MAX_WIRE_SLABS)];
		memset(cbuf, 0, sizeof(cbuf));
		struct msghdr msg = {0};
		msg.msg_iov = &iov;
		msg.msg_iovlen = 1;
		msg.msg_control = cbuf;
		msg.msg_controllen = (socklen_t)CMSG_SPACE(sizeof(int) * nfds);

		struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
		cm->cmsg_level = SOL_SOCKET;
		cm->cmsg_type  = SCM_RIGHTS;
		cm->cmsg_len   = (socklen_t)CMSG_LEN(sizeof(int) * nfds);
		memcpy(CMSG_DATA(cm), fds, sizeof(int) * nfds);

		size_t sent = 0;
		while (sent < sizeof(hdr)) {
			ssize_t n;
			if (sent == 0) {
				n = sendmsg(conn->fd, &msg, 0);
			} else {
				n = send(conn->fd, (const uint8_t *)&hdr + sent,
					 sizeof(hdr) - sent, 0);
			}
			if (n < 0) {
				if (errno == EINTR)
					continue;
				return -1;
			}
			if (n == 0)
				return -1;
			sent += (size_t)n;
		}
	} else {
		if (send_all(conn->fd, &hdr, sizeof(hdr)) != 0)
			return -1;
	}

	if (payload_len > 0 && payload) {
		if (send_all(conn->fd, payload, payload_len) != 0)
			return -1;
	}
	return 0;
}

static void send_reply(struct cinder_conn *conn, uint16_t op, uint32_t req_id,
		       int32_t status, const void *payload, uint32_t payload_len)
{
	pthread_mutex_lock(&conn->write_lock);
	(void)send_reply_locked(conn, op, 0, req_id, status, payload, payload_len, NULL, 0);
	pthread_mutex_unlock(&conn->write_lock);
}

void cinderd_conn_send_reply(struct cinder_conn *conn, uint16_t op,
			     uint32_t req_id, int32_t status,
			     const void *payload, uint32_t payload_len)
{
	send_reply(conn, op, req_id, status, payload, payload_len);
}

int cinderd_conn_send_bo_alloc_reply(struct cinder_conn *conn, uint16_t op,
				     uint32_t req_id,
				     const struct cinder_hsa_bo_alloc_resp *base_resp,
				     const struct cinder_mmap_extent *extents,
				     uint32_t nextents, uint32_t slab_mask)
{
	pthread_mutex_lock(&conn->write_lock);
	uint32_t new_mask = slab_mask & ~conn->sent_slabs_mask;
	struct cinder_slab_desc slab_descs[CINDER_MAX_WIRE_SLABS];
	int slab_fds[CINDER_MAX_WIRE_SLABS];
	unsigned int nslabs = 0;

	for (uint32_t s = 0; s < CINDER_MAX_WIRE_SLABS; s++) {
		if (!(new_mask & (1u << s)))
			continue;
		size_t ssz = 0;
		int sfd = cinder_bridge_slab_fd(s, &ssz);
		if (sfd < 0) {
			pthread_mutex_unlock(&conn->write_lock);
			send_reply(conn, op, req_id, -MLG_LX_EFAULT, NULL, 0);
			return -1;
		}
		slab_descs[nslabs].slab_id   = s;
		slab_descs[nslabs].reserved  = 0;
		slab_descs[nslabs].slab_size = (uint64_t)ssz;
		slab_fds[nslabs]             = sfd;
		nslabs++;
	}

	size_t payload_sz = sizeof(struct cinder_hsa_bo_alloc_resp) +
			    nslabs * sizeof(struct cinder_slab_desc) +
			    nextents * sizeof(struct cinder_mmap_extent);
	uint8_t *payload = (uint8_t *)malloc(payload_sz);
	if (!payload) {
		pthread_mutex_unlock(&conn->write_lock);
		send_reply(conn, op, req_id, -MLG_LX_ENOMEM, NULL, 0);
		return -1;
	}

	struct cinder_hsa_bo_alloc_resp resp = *base_resp;
	resp.nslab_fds = nslabs;
	resp.nextents  = nextents;

	uint8_t *p = payload;
	memcpy(p, &resp, sizeof(resp));
	p += sizeof(resp);
	if (nslabs > 0) {
		memcpy(p, slab_descs, nslabs * sizeof(struct cinder_slab_desc));
		p += nslabs * sizeof(struct cinder_slab_desc);
	}
	if (nextents > 0 && extents)
		memcpy(p, extents, nextents * sizeof(struct cinder_mmap_extent));

	int sret = send_reply_locked(conn, op, 0, req_id, 0,
				     payload, (uint32_t)payload_sz, slab_fds, nslabs);
	if (sret == 0)
		conn->sent_slabs_mask |= new_mask;
	pthread_mutex_unlock(&conn->write_lock);
	free(payload);
	return sret;
}

/* ------------------------------------------------------------------------- */
/* Lazy rt_lx_client creation per connection                                 */
/* ------------------------------------------------------------------------- */

static struct rt_lx_client *ensure_lx_client(struct cinder_conn *conn, int *err_out)
{
	pthread_mutex_lock(&conn->lx_lock);
	if (!conn->lx) {
		int r = rt_lx_client_create(g_pdev, (int)conn->peer_pid,
					    conn->peer_comm[0] ? conn->peer_comm : "cinder-client",
					    &conn->lx);
		if (r != 0) {
			if (err_out)
				*err_out = r;
			pthread_mutex_unlock(&conn->lx_lock);
			return NULL;
		}
		atomic_store_explicit(&conn->has_gpu_session, true, memory_order_release);
		fprintf(stderr, "[cinderd] client pid=%d (%s): created rt_lx_client\n",
			(int)conn->peer_pid, conn->peer_comm);
	}
	struct rt_lx_client *lx = conn->lx;
	pthread_mutex_unlock(&conn->lx_lock);
	if (err_out)
		*err_out = 0;
	return lx;
}

/* ------------------------------------------------------------------------- */
/* Async completion callbacks (run on rt_lx worker threads)                  */
/* ------------------------------------------------------------------------- */

struct async_op_ctx {
	struct cinder_conn  *conn;
	struct rt_lx_client *lx;
	uint16_t             op;
	uint32_t             req_id;
	uint64_t             mmap_offset;
	uint64_t             mmap_length;
};

static void on_lx_open_done(void *vctx, uint64_t token, int64_t result,
			    const void *rbuf, size_t reply_bytes)
{
	struct async_op_ctx *ctx = (struct async_op_ctx *)vctx;
	(void)token;
	(void)rbuf;
	(void)reply_bytes;

	if (result < 0) {
		send_reply(ctx->conn, ctx->op, ctx->req_id, (int32_t)result, NULL, 0);
	} else {
		struct cinder_lx_open_resp resp = { .fd = (int32_t)result, .reserved = 0 };
		send_reply(ctx->conn, ctx->op, ctx->req_id, 0, &resp, sizeof(resp));
	}
	free(ctx);
}

static void on_lx_simple_done(void *vctx, uint64_t token, int64_t result,
			      const void *rbuf, size_t reply_bytes)
{
	struct async_op_ctx *ctx = (struct async_op_ctx *)vctx;
	(void)token;
	(void)rbuf;
	(void)reply_bytes;

	send_reply(ctx->conn, ctx->op, ctx->req_id, (int32_t)result, NULL, 0);
	free(ctx);
}

static void on_lx_ioctl_done(void *vctx, uint64_t token, int64_t result,
			     const void *rbuf, size_t reply_bytes)
{
	struct async_op_ctx *ctx = (struct async_op_ctx *)vctx;
	uint8_t *kept_buf = NULL;
	const void *out_ptr = rbuf;
	size_t out_len = reply_bytes;

	if (!rbuf && reply_bytes > 0) {
		kept_buf = (uint8_t *)malloc(reply_bytes);
		if (!kept_buf) {
			send_reply(ctx->conn, ctx->op, ctx->req_id, -MLG_LX_ENOMEM, NULL, 0);
			free(ctx);
			return;
		}
		int r = rt_lx_result(ctx->lx, token, kept_buf, reply_bytes, &out_len, &result);
		if (r != 0) {
			free(kept_buf);
			send_reply(ctx->conn, ctx->op, ctx->req_id, r, NULL, 0);
			free(ctx);
			return;
		}
		out_ptr = kept_buf;
	}

	size_t total = sizeof(struct cinder_lx_ioctl_resp) + out_len;
	uint8_t *payload = (uint8_t *)malloc(total);
	if (!payload) {
		free(kept_buf);
		send_reply(ctx->conn, ctx->op, ctx->req_id, -MLG_LX_ENOMEM, NULL, 0);
		free(ctx);
		return;
	}
	struct cinder_lx_ioctl_resp resp = { .result = result };
	memcpy(payload, &resp, sizeof(resp));
	if (out_len > 0 && out_ptr)
		memcpy(payload + sizeof(resp), out_ptr, out_len);

	send_reply(ctx->conn, ctx->op, ctx->req_id, 0, payload, (uint32_t)total);
	free(payload);
	free(kept_buf);
	free(ctx);
}

struct mmap_collect_ctx {
	struct cinder_mmap_extent *extents;
	uint32_t                   count;
	uint32_t                   cap;
	uint32_t                   slab_mask;
	int                        err;
};

static int collect_mmap_range(void *arg, uint32_t backing, uint32_t bar,
			      uint64_t addr, uint64_t bytes)
{
	struct mmap_collect_ctx *mc = (struct mmap_collect_ctx *)arg;
	if (mc->count >= mc->cap) {
		mc->err = -MLG_LX_E2BIG;
		return mc->err;
	}

	struct cinder_mmap_extent ext = {0};
	ext.backing = backing;
	ext.bytes   = bytes;

	if (backing == RT_LX_RANGE_CPU) {
		uint32_t slab_id = 0;
		uint64_t slab_off = 0, slab_rem = 0;
		if (cinder_bridge_va_to_slab((const void *)(uintptr_t)addr,
					     &slab_id, &slab_off, &slab_rem) != 0 ||
		    bytes > slab_rem || slab_id >= CINDER_MAX_WIRE_SLABS) {
			fprintf(stderr,
				"[cinderd] mmap CPU range va=0x%llx bytes=%llu not inside DART slab\n",
				(unsigned long long)addr, (unsigned long long)bytes);
			mc->err = -MLG_LX_EFAULT;
			return mc->err;
		}
		ext.slab_or_bar = slab_id;
		ext.offset      = slab_off;
		mc->slab_mask  |= (1u << slab_id);
	} else if (backing == RT_LX_RANGE_BAR) {
		ext.slab_or_bar = bar;
		ext.offset      = addr;
	} else {
		mc->err = -MLG_LX_EINVAL;
		return mc->err;
	}

	/* Coalesce contiguous extents inside the same slab or BAR */
	if (mc->count > 0) {
		struct cinder_mmap_extent *prev = &mc->extents[mc->count - 1];
		if (prev->backing == ext.backing &&
		    prev->slab_or_bar == ext.slab_or_bar &&
		    prev->offset + prev->bytes == ext.offset) {
			prev->bytes += ext.bytes;
			return 0;
		}
	}

	mc->extents[mc->count++] = ext;
	return 0;
}

static void on_lx_mmap_done(void *vctx, uint64_t token, int64_t result,
			    const void *rbuf, size_t reply_bytes)
{
	struct async_op_ctx *ctx = (struct async_op_ctx *)vctx;
	(void)token;

	if (result < 0) {
		/*
		 * Upstream kfd_mmio_mmap() assumes 4 KiB pages and rejects 16 KiB
		 * Apple Silicon pages. Fall back to our verified BAR5 HDP remap
		 * extent when the caller requested KFD_MMAP_TYPE_MMIO | gpu_id.
		 */
		if ((ctx->mmap_offset & CINDER_KFD_MMAP_TYPE_MASK) == CINDER_KFD_MMAP_TYPE_MMIO &&
		    ((ctx->mmap_offset >> 46) & 0xFFFFu) != 0) {
			uint32_t hbar = 0;
			uint64_t hoff = 0, hbytes = 0;
			if (cinderd_hsa_get_hdp_flush(&hbar, &hoff, &hbytes) == 0 &&
			    ctx->mmap_length <= hbytes) {
				struct {
					struct cinder_lx_mmap_resp resp;
					struct cinder_mmap_extent  ext;
				} __attribute__((packed)) pkt;
				memset(&pkt, 0, sizeof(pkt));
				pkt.resp.handle   = CINDER_SYNTH_HDP_HANDLE;
				pkt.resp.length   = ctx->mmap_length;
				pkt.resp.backing  = RT_LX_RANGE_BAR;
				pkt.resp.cache    = RT_LX_CACHE_UNCACHED;
				pkt.resp.nslab_fds = 0;
				pkt.resp.nextents = 1;
				pkt.ext.backing   = RT_LX_RANGE_BAR;
				pkt.ext.slab_or_bar = hbar;
				pkt.ext.offset    = hoff;
				pkt.ext.bytes     = ctx->mmap_length;
				send_reply(ctx->conn, ctx->op, ctx->req_id, 0, &pkt, sizeof(pkt));
				free(ctx);
				return;
			}
		}
		send_reply(ctx->conn, ctx->op, ctx->req_id, (int32_t)result, NULL, 0);
		free(ctx);
		return;
	}
	if (!rbuf || reply_bytes < MLG_LX_OP_MMAP_WORDS * sizeof(uint64_t)) {
		send_reply(ctx->conn, ctx->op, ctx->req_id, -5 /* EIO */, NULL, 0);
		free(ctx);
		return;
	}

	const uint64_t *words = (const uint64_t *)rbuf;
	uint64_t handle = words[0];

	struct rt_lx_map_info info = {0};
	int r = rt_lx_map_info(ctx->lx, handle, &info);
	if (r != 0) {
		(void)rt_lx_munmap(ctx->lx, handle);
		send_reply(ctx->conn, ctx->op, ctx->req_id, r, NULL, 0);
		free(ctx);
		return;
	}

	uint32_t cap = info.ranges ? info.ranges : 1;
	if (cap > CINDER_MAX_MMAP_EXTENTS) {
		(void)rt_lx_munmap(ctx->lx, handle);
		send_reply(ctx->conn, ctx->op, ctx->req_id, -MLG_LX_E2BIG, NULL, 0);
		free(ctx);
		return;
	}

	struct cinder_mmap_extent *extents =
		(struct cinder_mmap_extent *)calloc(cap, sizeof(*extents));
	if (!extents) {
		(void)rt_lx_munmap(ctx->lx, handle);
		send_reply(ctx->conn, ctx->op, ctx->req_id, -MLG_LX_ENOMEM, NULL, 0);
		free(ctx);
		return;
	}

	struct mmap_collect_ctx mc = {
		.extents   = extents,
		.count     = 0,
		.cap       = cap,
		.slab_mask = 0,
		.err       = 0,
	};
	r = rt_lx_map_ranges(ctx->lx, handle, collect_mmap_range, &mc);
	if (r != 0 || mc.err != 0 || mc.count == 0) {
		int err = mc.err ? mc.err : (r ? r : -MLG_LX_EINVAL);
		free(extents);
		(void)rt_lx_munmap(ctx->lx, handle);
		send_reply(ctx->conn, ctx->op, ctx->req_id, err, NULL, 0);
		free(ctx);
		return;
	}

	/* Acquire write_lock before deciding which slab fds are new to this client */
	pthread_mutex_lock(&ctx->conn->write_lock);
	uint32_t new_mask = mc.slab_mask & ~ctx->conn->sent_slabs_mask;
	struct cinder_slab_desc slab_descs[CINDER_MAX_WIRE_SLABS];
	int slab_fds[CINDER_MAX_WIRE_SLABS];
	unsigned int nslabs = 0;

	for (uint32_t s = 0; s < CINDER_MAX_WIRE_SLABS; s++) {
		if (!(new_mask & (1u << s)))
			continue;
		size_t ssz = 0;
		int sfd = cinder_bridge_slab_fd(s, &ssz);
		if (sfd < 0) {
			pthread_mutex_unlock(&ctx->conn->write_lock);
			free(extents);
			(void)rt_lx_munmap(ctx->lx, handle);
			send_reply(ctx->conn, ctx->op, ctx->req_id, -MLG_LX_EFAULT, NULL, 0);
			free(ctx);
			return;
		}
		slab_descs[nslabs].slab_id   = s;
		slab_descs[nslabs].reserved  = 0;
		slab_descs[nslabs].slab_size = (uint64_t)ssz;
		slab_fds[nslabs]             = sfd;
		nslabs++;
	}

	size_t payload_sz = sizeof(struct cinder_lx_mmap_resp) +
			    nslabs * sizeof(struct cinder_slab_desc) +
			    mc.count * sizeof(struct cinder_mmap_extent);
	uint8_t *payload = (uint8_t *)malloc(payload_sz);
	if (!payload) {
		pthread_mutex_unlock(&ctx->conn->write_lock);
		free(extents);
		(void)rt_lx_munmap(ctx->lx, handle);
		send_reply(ctx->conn, ctx->op, ctx->req_id, -MLG_LX_ENOMEM, NULL, 0);
		free(ctx);
		return;
	}

	struct cinder_lx_mmap_resp resp = {
		.handle    = handle,
		.length    = info.length,
		.backing   = info.backing,
		.cache     = info.cache,
		.nslab_fds = nslabs,
		.nextents  = mc.count,
	};
	uint8_t *p = payload;
	memcpy(p, &resp, sizeof(resp));
	p += sizeof(resp);
	if (nslabs > 0) {
		memcpy(p, slab_descs, nslabs * sizeof(struct cinder_slab_desc));
		p += nslabs * sizeof(struct cinder_slab_desc);
	}
	memcpy(p, extents, mc.count * sizeof(struct cinder_mmap_extent));

	int sret = send_reply_locked(ctx->conn, ctx->op, 0, ctx->req_id, 0,
				     payload, (uint32_t)payload_sz, slab_fds, nslabs);
	if (sret == 0)
		ctx->conn->sent_slabs_mask |= new_mask;
	pthread_mutex_unlock(&ctx->conn->write_lock);

	free(payload);
	free(extents);
	free(ctx);
}

/* ------------------------------------------------------------------------- */
/* Telemetry helpers (250 ms cached AMDGPU_INFO under g_drm_info_lock)       */
/* ------------------------------------------------------------------------- */

static bool query_sensor_u32(uint32_t sensor_id, uint32_t *out)
{
	uint32_t val = 0;
	if (rt_drm_info_query(g_drm_info, CINDER_AMDGPU_INFO_SENSOR,
			      &sensor_id, sizeof(sensor_id), &val, sizeof(val)) == 0) {
		*out = val;
		return true;
	}
	return false;
}

static void sample_sensor_u32(uint32_t sensor_id, uint32_t bit,
			      uint32_t *dst, uint32_t *valid_mask)
{
	uint32_t val = 0;
	if (query_sensor_u32(sensor_id, &val)) {
		*dst = val;
		*valid_mask |= bit;
	}
}

static void close_drm_info(void)
{
	pthread_mutex_lock(&g_drm_info_lock);
	if (g_drm_info) {
		rt_drm_info_close(g_drm_info);
		g_drm_info = NULL;
	}
	pthread_mutex_unlock(&g_drm_info_lock);
}

static void handle_telemetry(struct cinder_conn *conn, const struct cinder_msg_hdr *hdr)
{
	struct cinder_telemetry_resp resp;
	memset(&resp, 0, sizeof(resp));

	pthread_mutex_lock(&g_drm_info_lock);
	if (g_drm_info) {
		uint64_t cache_now_ns = monotonic_ns();
		if (!g_sensor_cache.valid ||
		    cache_now_ns < g_sensor_cache.timestamp_ns ||
		    (cache_now_ns - g_sensor_cache.timestamp_ns) >= CINDER_TELEMETRY_CACHE_NS) {
			struct cinder_telemetry_resp snap;
			memset(&snap, 0, sizeof(snap));

			uint32_t uval = 0;
			if (query_sensor_u32(CINDER_AMDGPU_SENSOR_GPU_TEMP, &uval)) {
				memcpy(&snap.gpu_temp_mc, &uval, sizeof(snap.gpu_temp_mc));
				snap.sensor_valid_mask |= CINDER_SENSOR_TEMP_VALID;
			}
			sample_sensor_u32(CINDER_AMDGPU_SENSOR_GPU_LOAD, CINDER_SENSOR_LOAD_VALID,
					  &snap.gpu_load_pct, &snap.sensor_valid_mask);
			if (query_sensor_u32(CINDER_AMDGPU_SENSOR_GPU_AVG_POWER, &uval) ||
			    query_sensor_u32(CINDER_AMDGPU_SENSOR_GPU_INPUT_POWER, &uval)) {
				snap.gpu_power_w = uval;
				snap.sensor_valid_mask |= CINDER_SENSOR_POWER_VALID;
			}
			sample_sensor_u32(CINDER_AMDGPU_SENSOR_GFX_SCLK, CINDER_SENSOR_SCLK_VALID,
					  &snap.gfx_sclk_mhz, &snap.sensor_valid_mask);
			sample_sensor_u32(CINDER_AMDGPU_SENSOR_GFX_MCLK, CINDER_SENSOR_MCLK_VALID,
					  &snap.gfx_mclk_mhz, &snap.sensor_valid_mask);
			sample_sensor_u32(CINDER_AMDGPU_SENSOR_VDDGFX, CINDER_SENSOR_VDDGFX_VALID,
					  &snap.vddgfx_mv, &snap.sensor_valid_mask);

			struct cinder_amdgpu_memory_info mem;
			memset(&mem, 0, sizeof(mem));
			if (rt_drm_info_query(g_drm_info, CINDER_AMDGPU_INFO_MEMORY,
					      NULL, 0, &mem, sizeof(mem)) == 0) {
				snap.vram_total_bytes     = mem.vram.total_heap_size;
				snap.vram_usable_bytes    = mem.vram.usable_heap_size;
				snap.vram_used_bytes      = mem.vram.heap_usage;
				snap.vis_vram_total_bytes = mem.cpu_accessible_vram.total_heap_size;
				snap.vis_vram_used_bytes  = mem.cpu_accessible_vram.heap_usage;
				snap.gtt_total_bytes      = mem.gtt.total_heap_size;
				snap.gtt_used_bytes       = mem.gtt.heap_usage;
				snap.sensor_valid_mask |= CINDER_SENSOR_MEM_VALID;
			}

			g_sensor_cache.snapshot = snap;
			g_sensor_cache.timestamp_ns = monotonic_ns();
			g_sensor_cache.valid = true;
		}
		resp = g_sensor_cache.snapshot;
	}
	pthread_mutex_unlock(&g_drm_info_lock);

	struct cinder_bridge_stats st;
	cinder_bridge_get_stats(&st);
	resp.vendor_id         = st.vendor_id;
	resp.device_id         = st.device_id;
	resp.revision_id       = st.revision_id;
	resp.dart_pool_bytes   = st.dart_pool_bytes;
	resp.dart_used_bytes   = st.dart_used_bytes;
	resp.dart_peak_bytes   = st.dart_peak_bytes;
	resp.dart_alloc_count  = st.dart_alloc_count;
	resp.dart_free_count   = st.dart_free_count;
	resp.irq_handled_count = st.irq_handled_count;

	uint64_t now_ns = monotonic_ns();
	resp.uptime_ms = (now_ns >= g_start_ns) ? ((now_ns - g_start_ns) / 1000000ULL) : 0;

	if (st.vendor_id == 0x1002 && st.device_id == 0x7551) {
		snprintf(resp.product_name, sizeof(resp.product_name),
			 "AMD Radeon AI PRO R9700");
	} else {
		snprintf(resp.product_name, sizeof(resp.product_name),
			 "AMD GPU (%04x:%04x)", st.vendor_id, st.device_id);
	}

	/* Count and list active GPU clients (exclude telemetry-only connections) */
	size_t pos = 0;
	pthread_mutex_lock(&g_conns_lock);
	for (struct cinder_conn *c = g_conns; c; c = c->next) {
		if (c == conn || atomic_load(&c->closed))
			continue;
		if (!atomic_load_explicit(&c->has_gpu_session, memory_order_acquire))
			continue;
		resp.active_clients++;
		const char *name = c->peer_comm[0] ? c->peer_comm : "client";
		if (pos + 2 < sizeof(resp.client_names)) {
			int w = snprintf(resp.client_names + pos,
					 sizeof(resp.client_names) - pos,
					 "%s%s", pos ? "," : "", name);
			if (w > 0) {
				size_t adv = (size_t)w;
				if (pos + adv >= sizeof(resp.client_names))
					pos = sizeof(resp.client_names) - 1;
				else
					pos += adv;
			}
		}
	}
	pthread_mutex_unlock(&g_conns_lock);

	send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
}

/* ------------------------------------------------------------------------- */
/* Request dispatcher                                                        */
/* ------------------------------------------------------------------------- */

static void handle_request(struct cinder_conn *conn, const struct cinder_msg_hdr *hdr,
			   const uint8_t *payload)
{
	switch (hdr->op) {
	case CINDER_OP_PING:
		send_reply(conn, hdr->op, hdr->req_id, 0, NULL, 0);
		return;

	case CINDER_OP_LX_IDENTITY: {
		struct cinder_pci_identity id = {0};
		cinder_bridge_get_identity(&id);
		struct cinder_lx_identity_resp resp = {
			.domain       = id.domain,
			.bus          = id.bus,
			.dev          = id.dev,
			.func         = id.func,
			.revision_id  = id.revision_id,
			.vendor_id    = id.vendor_id,
			.device_id    = id.device_id,
			.subvendor_id = id.subvendor_id,
			.subdevice_id = id.subdevice_id,
			.reserved     = 0,
		};
		send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_LX_OPEN: {
		if (hdr->payload_len < sizeof(struct cinder_lx_open_req)) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			send_reply(conn, hdr->op, hdr->req_id, err ? err : -MLG_LX_ENOMEM, NULL, 0);
			return;
		}
		struct cinder_lx_open_req req;
		memcpy(&req, payload, sizeof(req));
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->conn = conn;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		uint64_t in[MLG_LX_OP_OPEN_ARGS] = { MLG_LX_OP_OPEN, req.dev, req.linux_flags };
		uint64_t token = 0;
		int r = rt_lx_op_async(lx, in, MLG_LX_OP_OPEN_ARGS, on_lx_open_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			send_reply(conn, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_CLOSE: {
		if (hdr->payload_len < sizeof(struct cinder_lx_close_req)) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_close_req req;
		memcpy(&req, payload, sizeof(req));
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->conn = conn;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		uint64_t in[MLG_LX_OP_CLOSE_ARGS] = {
			MLG_LX_OP_CLOSE, (uint64_t)(int64_t)req.fd
		};
		uint64_t token = 0;
		int r = rt_lx_op_async(lx, in, MLG_LX_OP_CLOSE_ARGS, on_lx_simple_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			send_reply(conn, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_IOCTL: {
		if (hdr->payload_len < sizeof(struct cinder_lx_ioctl_req)) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			send_reply(conn, hdr->op, hdr->req_id, err ? err : -MLG_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_ioctl_req req;
		memcpy(&req, payload, sizeof(req));
		const void *frame = payload + sizeof(req);
		size_t frame_bytes = hdr->payload_len - sizeof(req);

		bool want_async = (hdr->flags & CINDER_FLAG_ASYNC) != 0;
		if (!want_async) {
			uint64_t out_bytes = 0;
			int chk = mlg_lx_frame_check(frame, frame_bytes, req.cmd, &out_bytes);
			if (chk != 0) {
				send_reply(conn, hdr->op, hdr->req_id, chk, NULL, 0);
				return;
			}
			uint64_t rcap = mlg_lx_reply_bytes(out_bytes);
			size_t total = sizeof(struct cinder_lx_ioctl_resp) + (size_t)rcap;
			uint8_t *rpayload = (uint8_t *)malloc(total);
			if (!rpayload) {
				send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_ENOMEM, NULL, 0);
				return;
			}
			size_t reply_bytes = 0;
			int64_t result = 0;
			int r = rt_lx_ioctl_nosleep(lx, req.fd, req.cmd, frame, frame_bytes,
						    rpayload + sizeof(struct cinder_lx_ioctl_resp),
						    (size_t)rcap, &reply_bytes, &result);
			if (r == 0) {
				struct cinder_lx_ioctl_resp resp = { .result = result };
				memcpy(rpayload, &resp, sizeof(resp));
				send_reply(conn, hdr->op, hdr->req_id, 0, rpayload,
					   (uint32_t)(sizeof(resp) + reply_bytes));
				free(rpayload);
				return;
			}
			free(rpayload);
			if (r != -35 /* EDEADLK */) {
				send_reply(conn, hdr->op, hdr->req_id, r, NULL, 0);
				return;
			}
			/* Fall through to async worker if call may sleep */
		}

		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->conn = conn;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		uint64_t token = 0;
		int r = rt_lx_ioctl_async(lx, req.fd, req.cmd, frame, frame_bytes,
					  on_lx_ioctl_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			send_reply(conn, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_MMAP: {
		if (hdr->payload_len < sizeof(struct cinder_lx_mmap_req)) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			send_reply(conn, hdr->op, hdr->req_id, err ? err : -MLG_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_mmap_req req;
		memcpy(&req, payload, sizeof(req));
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->conn = conn;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		ctx->mmap_offset = req.offset;
		ctx->mmap_length = req.length;
		uint64_t in[MLG_LX_OP_MMAP_ARGS] = {
			MLG_LX_OP_MMAP, (uint64_t)(int64_t)req.fd,
			req.offset, req.length, req.prot, req.flags
		};
		uint64_t token = 0;
		int r = rt_lx_op_async(lx, in, MLG_LX_OP_MMAP_ARGS, on_lx_mmap_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			send_reply(conn, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_MMAP_COMMIT: {
		if (hdr->payload_len < sizeof(struct cinder_lx_mmap_commit_req)) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_mmap_commit_req req;
		memcpy(&req, payload, sizeof(req));
		if (req.handle == CINDER_SYNTH_HDP_HANDLE) {
			send_reply(conn, hdr->op, hdr->req_id, 0, NULL, 0);
			return;
		}
		int r = rt_lx_mmap_commit(lx, req.handle, req.client_va);
		send_reply(conn, hdr->op, hdr->req_id, r, NULL, 0);
		return;
	}

	case CINDER_OP_LX_MUNMAP: {
		if (hdr->payload_len < sizeof(struct cinder_lx_munmap_req)) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_munmap_req req;
		memcpy(&req, payload, sizeof(req));
		if (req.handle == CINDER_SYNTH_HDP_HANDLE) {
			send_reply(conn, hdr->op, hdr->req_id, 0, NULL, 0);
			return;
		}
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->conn = conn;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		uint64_t in[MLG_LX_OP_MUNMAP_ARGS] = { MLG_LX_OP_MUNMAP, req.handle };
		uint64_t token = 0;
		int r = rt_lx_op_async(lx, in, MLG_LX_OP_MUNMAP_ARGS, on_lx_simple_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			send_reply(conn, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_BAR_RW: {
		if (hdr->payload_len < sizeof(struct cinder_lx_bar_rw_req)) {
			send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_lx_bar_rw_req req;
		memcpy(&req, payload, sizeof(req));
		uint64_t val = req.value;
		int r = cinder_bridge_bar_rw(req.bar, req.offset, req.width,
					     req.is_write != 0, &val);
		if (r != 0) {
			send_reply(conn, hdr->op, hdr->req_id, -5 /* EIO */, NULL, 0);
			return;
		}
		if (!(hdr->flags & CINDER_FLAG_NOREPLY)) {
			struct cinder_lx_bar_rw_resp resp = { .value = val };
			send_reply(conn, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		}
		return;
	}

	case CINDER_OP_LX_KFD_TOPOLOGY: {
		uint8_t *blob = NULL;
		size_t blen = 0;
		int r = cinderd_build_kfd_sysfs_blob(&blob, &blen, NULL);
		if (r != 0 || !blob) {
			send_reply(conn, hdr->op, hdr->req_id, r ? r : -MLG_LX_ENODEV, NULL, 0);
			return;
		}
		send_reply(conn, hdr->op, hdr->req_id, 0, blob, (uint32_t)blen);
		free(blob);
		return;
	}

	case CINDER_OP_TELEMETRY:
		handle_telemetry(conn, hdr);
		return;

	default:
		if (hdr->op >= CINDER_OP_HSA_INFO && hdr->op < CINDER_OP_IMPORT_IOSURF) {
			cinderd_hsa_handle(conn, &conn->hsa, (int)conn->peer_pid,
					   conn->peer_comm, hdr, payload);
			if (conn->hsa != NULL)
				atomic_store_explicit(&conn->has_gpu_session, true,
						      memory_order_release);
			return;
		}
		send_reply(conn, hdr->op, hdr->req_id, -MLG_LX_ENOTTY, NULL, 0);
		return;
	}
}

/* ------------------------------------------------------------------------- */
/* Connection thread                                                         */
/* ------------------------------------------------------------------------- */

static void *conn_thread_main(void *arg)
{
	struct cinder_conn *conn = (struct cinder_conn *)arg;

	for (;;) {
		struct cinder_msg_hdr hdr;
		if (recv_all(conn->fd, &hdr, sizeof(hdr)) != 0)
			break;
		if (hdr.magic != CINDER_WIRE_MAGIC || hdr.version != CINDER_WIRE_VERSION ||
		    hdr.payload_len > CINDER_MAX_PAYLOAD_BYTES) {
			fprintf(stderr,
				"[cinderd] client pid=%d invalid header magic=0x%08x ver=%u len=%u\n",
				(int)conn->peer_pid, hdr.magic, hdr.version, hdr.payload_len);
			break;
		}

		uint8_t *payload = NULL;
		if (hdr.payload_len > 0) {
			payload = (uint8_t *)malloc(hdr.payload_len);
			if (!payload)
				break;
			if (recv_all(conn->fd, payload, hdr.payload_len) != 0) {
				free(payload);
				break;
			}
		}

		handle_request(conn, &hdr, payload);
		free(payload);
	}

	atomic_store(&conn->closed, true);
	atomic_store_explicit(&conn->has_gpu_session, false, memory_order_release);
	shutdown(conn->fd, SHUT_RDWR);

	/*
	 * Destroy rt_lx_client synchronously on this per-connection thread:
	 * kills the client's linuxu process (interrupting blocking waits),
	 * joins all of its async workers (so no callback touches conn after
	 * this returns), unmaps VMAs, and closes DRM/KFD files.
	 */
	pthread_mutex_lock(&conn->lx_lock);
	struct rt_lx_client *lx = conn->lx;
	conn->lx = NULL;
	pthread_mutex_unlock(&conn->lx_lock);

	if (lx) {
		fprintf(stderr, "[cinderd] client pid=%d (%s) disconnected; tearing down rt_lx_client\n",
			(int)conn->peer_pid, conn->peer_comm);
		rt_lx_client_destroy(lx);
	}
	if (conn->hsa) {
		fprintf(stderr, "[cinderd] client pid=%d (%s) disconnected; tearing down KFD session\n",
			(int)conn->peer_pid, conn->peer_comm);
		cinderd_hsa_destroy(conn->hsa);
		conn->hsa = NULL;
	}

	pthread_mutex_lock(&conn->write_lock);
	close(conn->fd);
	conn->fd = -1;
	pthread_mutex_unlock(&conn->write_lock);

	pthread_mutex_lock(&g_conns_lock);
	for (struct cinder_conn **link = &g_conns; *link; link = &(*link)->next) {
		if (*link == conn) {
			*link = conn->next;
			break;
		}
	}
	g_conn_count--;
	if (g_conn_count == 0)
		pthread_cond_broadcast(&g_conns_cv);
	pthread_mutex_unlock(&g_conns_lock);

	pthread_mutex_destroy(&conn->lx_lock);
	pthread_mutex_destroy(&conn->write_lock);
	free(conn);
	return NULL;
}

/* ------------------------------------------------------------------------- */
/* Socket setup & daemon main                                                */
/* ------------------------------------------------------------------------- */

static int open_stop_pipe(void)
{
	if (pipe(g_stop_pipe) != 0) {
		perror("[cinderd] pipe");
		return -1;
	}
	for (int i = 0; i < 2; i++) {
		(void)fcntl(g_stop_pipe[i], F_SETFD, FD_CLOEXEC);
		int fl = fcntl(g_stop_pipe[i], F_GETFL, 0);
		if (fl >= 0)
			(void)fcntl(g_stop_pipe[i], F_SETFL, fl | O_NONBLOCK);
	}
	return 0;
}

static void close_stop_pipe(void)
{
	for (int i = 0; i < 2; i++) {
		int fd = g_stop_pipe[i];
		g_stop_pipe[i] = -1;
		if (fd >= 0)
			close(fd);
	}
}

static int acquire_instance_lock(void)
{
	g_lock_fd = open(CINDER_DEFAULT_LOCK_PATH,
			 O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (g_lock_fd < 0) {
		perror("[cinderd] open lockfile");
		return -1;
	}
	struct stat st;
	if (fstat(g_lock_fd, &st) != 0) {
		perror("[cinderd] fstat lockfile");
		close(g_lock_fd);
		g_lock_fd = -1;
		return -1;
	}
	if (!S_ISREG(st.st_mode) || st.st_uid != getuid()) {
		fprintf(stderr, "[cinderd] Refusing unsafe lockfile %s (mode=0%o uid=%u)\n",
			CINDER_DEFAULT_LOCK_PATH, (unsigned)st.st_mode, (unsigned)st.st_uid);
		close(g_lock_fd);
		g_lock_fd = -1;
		return -1;
	}
	if (flock(g_lock_fd, LOCK_EX | LOCK_NB) != 0) {
		fprintf(stderr, "[cinderd] Another cinderd instance holds %s\n",
			CINDER_DEFAULT_LOCK_PATH);
		close(g_lock_fd);
		g_lock_fd = -1;
		return -1;
	}
	(void)fchmod(g_lock_fd, 0600);
	(void)ftruncate(g_lock_fd, 0);
	char pidbuf[32];
	int pn = snprintf(pidbuf, sizeof(pidbuf), "%d\n", (int)getpid());
	if (pn > 0) {
		ssize_t wr = write(g_lock_fd, pidbuf, (size_t)pn);
		(void)wr;
	}
	return 0;
}

static void release_instance_lock(void)
{
	if (g_lock_fd >= 0) {
		close(g_lock_fd);
		g_lock_fd = -1;
	}
}

static int open_listen_socket(void)
{
	struct sockaddr_un addr = {0};
	addr.sun_family = AF_UNIX;
	if (!g_sock_path[0] || strlen(g_sock_path) >= sizeof(addr.sun_path)) {
		fprintf(stderr, "[cinderd] invalid socket path: %s\n", g_sock_path);
		return -1;
	}
	unlink(g_sock_path);
	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) {
		perror("[cinderd] socket");
		return -1;
	}
	(void)fcntl(fd, F_SETFD, FD_CLOEXEC);
	strncpy(addr.sun_path, g_sock_path, sizeof(addr.sun_path) - 1);
	if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
		perror("[cinderd] bind");
		close(fd);
		return -1;
	}
	(void)chmod(g_sock_path, 0600);
	if (listen(fd, 32) != 0) {
		perror("[cinderd] listen");
		close(fd);
		unlink(g_sock_path);
		return -1;
	}
	g_listen_fd = fd;
	return 0;
}

static void usage(const char *argv0)
{
	fprintf(stderr,
		"Usage: %s [--socket PATH] [--reset] [--slabs N] [--max-slabs M] [--slab-mib S] [--irq-poll-us U]\n",
		argv0);
}

int main(int argc, char **argv)
{
	struct cinder_bridge_config cfg = {
		.slab_count      = 8,
		.max_slab_count  = 16,
		.slab_size_bytes = 64ULL << 20,
		.reset_on_open   = true,
		.irq_poll_us     = 50,
	};
	struct rt_device *rdev = NULL;

	const char *env_sock = getenv("CINDER_SOCKET");
	if (env_sock && env_sock[0])
		snprintf(g_sock_path, sizeof(g_sock_path), "%s", env_sock);

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) {
			snprintf(g_sock_path, sizeof(g_sock_path), "%s", argv[++i]);
		} else if (strcmp(argv[i], "--reset") == 0) {
			cfg.reset_on_open = true;
		} else if (strcmp(argv[i], "--no-reset") == 0) {
			cfg.reset_on_open = false;
		} else if (strcmp(argv[i], "--slabs") == 0 && i + 1 < argc) {
			cfg.slab_count = (size_t)strtoull(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--max-slabs") == 0 && i + 1 < argc) {
			cfg.max_slab_count = (size_t)strtoull(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--slab-mib") == 0 && i + 1 < argc) {
			cfg.slab_size_bytes = (size_t)strtoull(argv[++i], NULL, 0) << 20;
		} else if (strcmp(argv[i], "--irq-poll-us") == 0 && i + 1 < argc) {
			cfg.irq_poll_us = (unsigned int)strtoul(argv[++i], NULL, 0);
		} else {
			usage(argv[0]);
			return 2;
		}
	}

	if (!g_sock_path[0] ||
	    strlen(g_sock_path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
		fprintf(stderr, "[cinderd] invalid socket path: %s\n", g_sock_path);
		return 2;
	}

	if (open_stop_pipe() != 0)
		return 1;

	signal(SIGPIPE, SIG_IGN);

	struct sigaction sa_crash;
	memset(&sa_crash, 0, sizeof(sa_crash));
	sa_crash.sa_sigaction = crash_handler;
	sa_crash.sa_flags = SA_SIGINFO;
	sigaction(SIGSEGV, &sa_crash, NULL);
	sigaction(SIGBUS, &sa_crash, NULL);
	sigaction(SIGABRT, &sa_crash, NULL);

	struct sigaction sa_stop;
	memset(&sa_stop, 0, sizeof(sa_stop));
	sa_stop.sa_handler = stop_signal_handler;
	sigaction(SIGINT, &sa_stop, NULL);
	sigaction(SIGTERM, &sa_stop, NULL);

	fprintf(stderr, "=== cinderd (Zero-SIP AMD RDNA 4 Userspace Daemon) ===\n");

	if (acquire_instance_lock() != 0)
		goto err_stop_pipe;

	if (cinder_bridge_open(&cfg) != 0)
		goto err_lock;

	rdev = rt_device_alloc();
	if (!rdev) {
		fprintf(stderr, "[cinderd] rt_device_alloc() failed\n");
		goto err_bridge;
	}

	if (cinder_bridge_start_irq_poller() != 0) {
		fprintf(stderr, "[cinderd] Failed to start IH-ring poller\n");
		goto err_rdev;
	}

	(void)linuxu_driver_set_display(0);
	amdgpu_pp_feature_mask &= ~CINDER_PP_PCIE_DPM_MASK;
	klog_set_event_sink(event_sink);
	g_klog_cur = 0;

	int fw_errs = fw_table_register_embedded();
	fprintf(stderr, "[cinderd] Registered %zu embedded firmware images (errs=%d)\n",
		fw_table_count(), fw_errs);

	int boot_rc = linuxu_driver_bootstrap();
	g_pdev = rt_device_get_pdev(rdev);
	int probe_rc = (boot_rc == 0) ? rt_pci_probe_result(g_pdev) : boot_rc;
	dump_klog(&g_klog_cur);

	if (boot_rc != 0 || probe_rc != 0) {
		fprintf(stderr, "[cinderd] GPU probe failed: boot_rc=%d probe_rc=%d\n",
			boot_rc, probe_rc);
		if (boot_rc == 0)
			goto err_driver;
		goto err_irq_poller;
	}

	if (cinderd_hsa_global_init(g_pdev) != 0) {
		fprintf(stderr, "[cinderd] Warning: HSA/KFD compute subsystem unavailable (DRM-only mode)\n");
	}

	if (rt_drm_info_open(g_pdev, &g_drm_info) != 0) {
		fprintf(stderr, "[cinderd] Warning: rt_drm_info_open failed; sensor telemetry limited\n");
		g_drm_info = NULL;
	}
	g_start_ns = monotonic_ns();

	if (open_listen_socket() != 0)
		goto err_drm_info;

	struct cinder_bridge_stats st;
	cinder_bridge_get_stats(&st);
	fprintf(stderr,
		"[cinderd] READY on %s (PCI %04x:%04x rev 0x%02x, DART pool=%llu MiB, used=%llu KiB)\n",
		g_sock_path, st.vendor_id, st.device_id, st.revision_id,
		(unsigned long long)(st.dart_pool_bytes >> 20),
		(unsigned long long)(st.dart_used_bytes >> 10));
	fflush(stderr);

	while (!atomic_load(&g_stopping)) {
		struct pollfd pfds[2] = {
			{ .fd = g_listen_fd,    .events = POLLIN, .revents = 0 },
			{ .fd = g_stop_pipe[0], .events = POLLIN, .revents = 0 },
		};
		int pr = poll(pfds, 2, -1);
		if (pr < 0) {
			if (errno == EINTR)
				continue;
			perror("[cinderd] poll");
			break;
		}
		if (atomic_load(&g_stopping) || (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)))
			break;
		if (pfds[0].revents & (POLLERR | POLLNVAL)) {
			fprintf(stderr, "[cinderd] listen socket error (revents=0x%x)\n",
				(unsigned)pfds[0].revents);
			break;
		}
		if (!(pfds[0].revents & POLLIN))
			continue;

		int cfd = accept(g_listen_fd, NULL, NULL);
		if (cfd < 0) {
			if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK ||
			    errno == ECONNABORTED)
				continue;
			if (atomic_load(&g_stopping))
				break;
			perror("[cinderd] accept");
			break;
		}
		(void)fcntl(cfd, F_SETFD, FD_CLOEXEC);

		int one = 1;
		(void)setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
		int bufsize = 4 << 20;
		(void)setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &bufsize, sizeof(bufsize));
		(void)setsockopt(cfd, SOL_SOCKET, SO_RCVBUF, &bufsize, sizeof(bufsize));

		struct cinder_conn *conn = (struct cinder_conn *)calloc(1, sizeof(*conn));
		if (!conn) {
			close(cfd);
			continue;
		}
		conn->fd = cfd;
		socklen_t plen = sizeof(conn->peer_pid);
		if (getsockopt(cfd, SOL_LOCAL, LOCAL_PEERPID, &conn->peer_pid, &plen) != 0)
			conn->peer_pid = 0;
		if (conn->peer_pid > 0)
			(void)proc_name(conn->peer_pid, conn->peer_comm, sizeof(conn->peer_comm));
		if (!conn->peer_comm[0])
			snprintf(conn->peer_comm, sizeof(conn->peer_comm), "pid-%d", (int)conn->peer_pid);

		pthread_mutex_init(&conn->lx_lock, NULL);
		pthread_mutex_init(&conn->write_lock, NULL);
		atomic_store(&conn->closed, false);
		atomic_store(&conn->has_gpu_session, false);

		pthread_mutex_lock(&g_conns_lock);
		conn->next = g_conns;
		g_conns = conn;
		g_conn_count++;
		pthread_mutex_unlock(&g_conns_lock);

		pthread_attr_t attr;
		pthread_attr_init(&attr);
		pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
		if (pthread_create(&conn->thread, &attr, conn_thread_main, conn) != 0) {
			pthread_mutex_lock(&g_conns_lock);
			for (struct cinder_conn **link = &g_conns; *link; link = &(*link)->next) {
				if (*link == conn) {
					*link = conn->next;
					break;
				}
			}
			g_conn_count--;
			pthread_mutex_unlock(&g_conns_lock);
			pthread_mutex_destroy(&conn->lx_lock);
			pthread_mutex_destroy(&conn->write_lock);
			close(cfd);
			free(conn);
		}
		pthread_attr_destroy(&attr);
	}

	fprintf(stderr, "[cinderd] Shutting down...\n");
	if (g_listen_fd >= 0) {
		close(g_listen_fd);
		g_listen_fd = -1;
	}
	unlink(g_sock_path);

	/* Wake and drain all active client connections */
	pthread_mutex_lock(&g_conns_lock);
	for (struct cinder_conn *c = g_conns; c; c = c->next) {
		atomic_store(&c->closed, true);
		if (c->fd >= 0)
			shutdown(c->fd, SHUT_RDWR);
	}
	while (g_conn_count > 0)
		pthread_cond_wait(&g_conns_cv, &g_conns_lock);
	pthread_mutex_unlock(&g_conns_lock);

	rt_lx_retire_drain();
	close_drm_info();
	cinderd_hsa_global_shutdown();
	dump_klog(&g_klog_cur);

	cinder_bridge_get_stats(&st);
	fprintf(stderr,
		"[cinderd] Final stats: DART used=%llu KiB / peak=%llu KiB (allocs=%llu frees=%llu), IH=%llu\n",
		(unsigned long long)(st.dart_used_bytes >> 10),
		(unsigned long long)(st.dart_peak_bytes >> 10),
		(unsigned long long)st.dart_alloc_count,
		(unsigned long long)st.dart_free_count,
		(unsigned long long)st.irq_handled_count);

	linuxu_driver_shutdown();
	cinder_bridge_stop_irq_poller();
	rt_device_free(rdev);
	cinder_bridge_close();
	release_instance_lock();
	close_stop_pipe();
	fprintf(stderr, "[cinderd] Exited cleanly.\n");
	return 0;

err_drm_info:
	close_drm_info();
	cinderd_hsa_global_shutdown();
err_driver:
	linuxu_driver_shutdown();
err_irq_poller:
	cinder_bridge_stop_irq_poller();
err_rdev:
	rt_device_free(rdev);
err_bridge:
	cinder_bridge_close();
err_lock:
	release_instance_lock();
err_stop_pipe:
	close_stop_pipe();
	return 1;
}
