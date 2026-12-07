/*
 * Cinder Stage 1b: cinderd.c
 *
 * Persistent zero-SIP userspace AMD RDNA 4 runtime daemon.
 * Owns stock Apple-signed TinyGPU.app (via tinygpu_bridge) and upstream
 * Linux amdgpu + amdkfd + DRM/TTM (via libmacamgdu-cinder.a), and serves
 * macOS client processes over a Unix domain socket with zero-copy DART
 * slab shared memory (SCM_RIGHTS).
 */

#include "cinder_gpu_host.h"
#include "cinder_kfd_sysfs.h"
#include "cinder_power_config.h"
#include "cinder_slab_pool.h"
#include "cinder_wire.h"
#include "cinderd_device.h"
#include "cinderd_hsa.h"
#include "cinderd_power.h"
#include "tinygpu_bridge.h"

#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <limits.h>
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

#include <rt/drm_info.h>
#include <rt/lx_abi.h>
#include <rt/lx_files.h>

#define CINDER_SYNTH_HDP_HANDLE 0xC1D3484450000001ULL
#define CINDER_KFD_MMAP_TYPE_MASK (0x3ULL << 62)
#define CINDER_KFD_MMAP_TYPE_MMIO (0x0ULL << 62)

CINDER_STATIC_ASSERT(CINDER_SLAB_MAX_SLABS <= CINDER_MAX_WIRE_SLABS,
		     "CINDER_SLAB_MAX_SLABS must not exceed CINDER_MAX_WIRE_SLABS");

/* ------------------------------------------------------------------------- */
/* Global daemon state                                                       */
/* ------------------------------------------------------------------------- */

static struct pci_dev     *g_pdev = NULL;
static struct rt_drm_info *g_drm_info = NULL;
static pthread_mutex_t     g_drm_info_lock = PTHREAD_MUTEX_INITIALIZER;
static struct cinderd_power *g_power = NULL;
static uint64_t            g_start_ns = 0;
static int                 g_listen_fd = -1;
static int                 g_lock_fd = -1;
static char                g_lock_path[PATH_MAX];
static int                 g_stop_pipe[2] = { -1, -1 };
static char                g_sock_path[256] = CINDER_DEFAULT_SOCK_PATH;
static atomic_bool         g_stopping = false;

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
	int                       initial_fd;
	struct cinder_peer       *peer;
	pid_t                     peer_pid;
	char                      peer_comm[32];
	struct rt_lx_client      *lx;
	struct cinder_hsa_client *hsa;
	pthread_mutex_t           lx_lock;
	atomic_bool               closed;
	atomic_bool               has_gpu_session;
	pthread_t                 thread;
};

static pthread_mutex_t    g_conns_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t     g_conns_cv   = PTHREAD_COND_INITIALIZER;
static struct cinder_conn *g_conns     = NULL;
static unsigned int       g_conn_count = 0;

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
/* DART Slab Pool adapter & Cinder Wire reply helper                         */
/* ------------------------------------------------------------------------- */

static int dart_va_to_slab(void *ctx, const void *va,
			   uint32_t *slab_id, uint64_t *slab_off, uint64_t *slab_rem)
{
	(void)ctx;
	return cinder_bridge_va_to_slab(va, slab_id, slab_off, slab_rem);
}

static int dart_slab_fd(void *ctx, uint32_t slab_id, size_t *slab_size)
{
	(void)ctx;
	return cinder_bridge_slab_fd(slab_id, slab_size);
}

static const struct cinder_slab_ops g_dart_slabs = {
	.ctx        = NULL,
	.va_to_slab = dart_va_to_slab,
	.slab_fd    = dart_slab_fd,
};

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
	struct cinder_peer  *peer;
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
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, (int32_t)result, NULL, 0);
	} else {
		struct cinder_lx_open_resp resp = { .fd = (int32_t)result, .reserved = 0 };
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, 0, &resp, sizeof(resp));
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

	(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, (int32_t)result, NULL, 0);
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
			(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, -CINDER_LX_ENOMEM, NULL, 0);
			free(ctx);
			return;
		}
		int r = rt_lx_result(ctx->lx, token, kept_buf, reply_bytes, &out_len, &result);
		if (r != 0) {
			free(kept_buf);
			(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, r, NULL, 0);
			free(ctx);
			return;
		}
		out_ptr = kept_buf;
	}

	if (out_len > CINDER_MAX_PAYLOAD_BYTES - sizeof(struct cinder_lx_ioctl_resp)) {
		free(kept_buf);
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id,
					       -CINDER_LX_E2BIG, NULL, 0);
		free(ctx);
		return;
	}

	struct cinder_lx_ioctl_resp resp = { .result = result };
	struct cinder_reply_spec rs = {
		.op        = ctx->op,
		.req_id    = ctx->req_id,
		.status    = 0,
		.part0     = &resp,
		.part0_len = sizeof(resp),
		.part1     = out_len > 0 ? out_ptr : NULL,
		.part1_len = (uint32_t)out_len,
	};
	int32_t sr = cinder_peer_reply(ctx->peer, &rs);
	if (sr != 0)
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, sr, NULL, 0);
	free(kept_buf);
	free(ctx);
}

static int collect_mmap_range(void *arg, uint32_t backing, uint32_t bar,
			      uint64_t addr, uint64_t bytes)
{
	return cinder_extents_add((struct cinder_extents *)arg, backing, bar, addr, bytes);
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
			if (cinderd_device_get_hdp_flush(&hbar, &hoff, &hbytes) == 0 &&
			    ctx->mmap_length > 0 && ctx->mmap_length <= hbytes) {
				struct cinder_lx_mmap_resp resp = {
					.handle   = CINDER_SYNTH_HDP_HANDLE,
					.length   = ctx->mmap_length,
					.backing  = CINDER_RANGE_BAR,
					.cache    = RT_LX_CACHE_UNCACHED,
					.reserved = 0,
					.nextents = 1,
				};
				struct cinder_mmap_extent ext = {
					.backing     = CINDER_RANGE_BAR,
					.slab_or_bar = hbar,
					.offset      = hoff,
					.bytes       = ctx->mmap_length,
				};
				struct cinder_reply_spec rs = {
					.op        = ctx->op,
					.req_id    = ctx->req_id,
					.status    = 0,
					.part0     = &resp,
					.part0_len = sizeof(resp),
					.part1     = &ext,
					.part1_len = sizeof(ext),
				};
				(void)cinder_peer_reply(ctx->peer, &rs);
				free(ctx);
				return;
			}
		}
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, (int32_t)result, NULL, 0);
		free(ctx);
		return;
	}
	if (!rbuf || reply_bytes < MLG_LX_OP_MMAP_WORDS * sizeof(uint64_t)) {
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, -CINDER_LX_EIO, NULL, 0);
		free(ctx);
		return;
	}

	const uint64_t *words = (const uint64_t *)rbuf;
	uint64_t handle = words[0];

	struct rt_lx_map_info info = {0};
	int r = rt_lx_map_info(ctx->lx, handle, &info);
	if (r != 0) {
		(void)rt_lx_munmap(ctx->lx, handle);
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, r, NULL, 0);
		free(ctx);
		return;
	}

	struct cinder_extents ext;
	cinder_extents_init(&ext, &g_dart_slabs);
	r = rt_lx_map_ranges(ctx->lx, handle, collect_mmap_range, &ext);
	if (r != 0 || ext.err != 0 || ext.count == 0) {
		int32_t err = ext.err ? ext.err : (r ? r : -CINDER_LX_EINVAL);
		cinder_extents_destroy(&ext);
		(void)rt_lx_munmap(ctx->lx, handle);
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, err, NULL, 0);
		free(ctx);
		return;
	}

	struct cinder_lx_mmap_resp resp = {
		.handle   = handle,
		.length   = info.length,
		.backing  = info.backing,
		.cache    = info.cache,
		.reserved = 0,
		.nextents = ext.count,
	};
	struct cinder_reply_spec rs = {
		.op        = ctx->op,
		.req_id    = ctx->req_id,
		.status    = 0,
		.part0     = &resp,
		.part0_len = sizeof(resp),
		.part1     = ext.items,
		.part1_len = ext.count * (uint32_t)sizeof(*ext.items),
		.slab_mask = ext.slab_mask,
	};
	int32_t sr = cinder_peer_reply(ctx->peer, &rs);
	cinder_extents_destroy(&ext);
	if (sr != 0) {
		(void)rt_lx_munmap(ctx->lx, handle);
		/* Safe no-op if peer closed; emits clean error if pre-send slab lookup failed */
		(void)cinder_peer_reply_simple(ctx->peer, ctx->op, ctx->req_id, sr, NULL, 0);
	}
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

static void fill_power_telemetry(struct cinder_telemetry_resp *t)
{
	struct cinder_power_telemetry ptel;
	if (!g_power)
		return;
	memset(&ptel, 0, sizeof(ptel));
	cinderd_power_telemetry_snapshot(g_power, &ptel);
	if (ptel.power_cap_valid) {
		t->power_cap_w         = ptel.power_cap_w;
		t->power_cap_default_w = ptel.power_cap_default_w;
		t->sensor_valid_mask |= CINDER_SENSOR_POWER_CAP_VALID;
	}
	if (ptel.fan_valid) {
		t->fan_rpm     = ptel.fan_rpm;
		t->fan_pwm_pct = ptel.fan_pwm_pct;
		t->sensor_valid_mask |= CINDER_SENSOR_FAN_VALID;
	}
}

static void handle_telemetry(struct cinder_conn *conn, struct cinder_peer *peer,
			     const struct cinder_msg_hdr *hdr)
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

			fill_power_telemetry(&snap);

			g_sensor_cache.snapshot = snap;
			g_sensor_cache.timestamp_ns = monotonic_ns();
			g_sensor_cache.valid = true;
		}
		resp = g_sensor_cache.snapshot;
	} else {
		fill_power_telemetry(&resp);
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
	} else if (st.vendor_id == 0x1002 && st.device_id == 0x7550) {
		snprintf(resp.product_name, sizeof(resp.product_name),
			 "AMD Radeon RX 9070");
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

	(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
}

/* ------------------------------------------------------------------------- */
/* Request dispatcher                                                        */
/* ------------------------------------------------------------------------- */

static void handle_request(struct cinder_peer *peer, const struct cinder_msg_hdr *hdr,
			   const uint8_t *payload, void *user_ctx)
{
	struct cinder_conn *conn = (struct cinder_conn *)user_ctx;

	switch (hdr->op) {
	case CINDER_OP_PING:
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, NULL, 0);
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
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_LX_OPEN: {
		if (hdr->payload_len < sizeof(struct cinder_lx_open_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, err ? err : -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		struct cinder_lx_open_req req;
		memcpy(&req, payload, sizeof(req));
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->peer = peer;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		uint64_t in[MLG_LX_OP_OPEN_ARGS] = { MLG_LX_OP_OPEN, req.dev, req.linux_flags };
		uint64_t token = 0;
		int r = rt_lx_op_async(lx, in, MLG_LX_OP_OPEN_ARGS, on_lx_open_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_CLOSE: {
		if (hdr->payload_len < sizeof(struct cinder_lx_close_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_close_req req;
		memcpy(&req, payload, sizeof(req));
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->peer = peer;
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
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_IOCTL: {
		if (hdr->payload_len < sizeof(struct cinder_lx_ioctl_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, err ? err : -CINDER_LX_EBADF, NULL, 0);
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
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, chk, NULL, 0);
				return;
			}
			uint64_t rcap = mlg_lx_reply_bytes(out_bytes);
			uint8_t *rbuf = rcap ? (uint8_t *)malloc((size_t)rcap) : NULL;
			if (rcap && !rbuf) {
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOMEM, NULL, 0);
				return;
			}
			size_t reply_bytes = 0;
			int64_t result = 0;
			int r = rt_lx_ioctl_nosleep(lx, req.fd, req.cmd, frame, frame_bytes,
						    rbuf, (size_t)rcap, &reply_bytes, &result);
			if (r == 0) {
				if (reply_bytes > CINDER_MAX_PAYLOAD_BYTES - sizeof(struct cinder_lx_ioctl_resp)) {
					free(rbuf);
					(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
								       -CINDER_LX_E2BIG, NULL, 0);
					return;
				}
				struct cinder_lx_ioctl_resp resp = { .result = result };
				struct cinder_reply_spec rs = {
					.op        = hdr->op,
					.req_id    = hdr->req_id,
					.status    = 0,
					.part0     = &resp,
					.part0_len = sizeof(resp),
					.part1     = reply_bytes > 0 ? rbuf : NULL,
					.part1_len = (uint32_t)reply_bytes,
				};
				int32_t sr = cinder_peer_reply(peer, &rs);
				free(rbuf);
				if (sr != 0)
					(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, sr, NULL, 0);
				return;
			}
			free(rbuf);
			if (r != -CINDER_LX_EDEADLK) {
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
				return;
			}
			/* Fall through to async worker if call may sleep */
		}

		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->peer = peer;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		uint64_t token = 0;
		int r = rt_lx_ioctl_async(lx, req.fd, req.cmd, frame, frame_bytes,
					  on_lx_ioctl_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_MMAP: {
		if (hdr->payload_len < sizeof(struct cinder_lx_mmap_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, err ? err : -CINDER_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_mmap_req req;
		memcpy(&req, payload, sizeof(req));
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->peer = peer;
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
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_MMAP_COMMIT: {
		if (hdr->payload_len < sizeof(struct cinder_lx_mmap_commit_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_mmap_commit_req req;
		memcpy(&req, payload, sizeof(req));
		if (req.handle == CINDER_SYNTH_HDP_HANDLE) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, NULL, 0);
			return;
		}
		int r = rt_lx_mmap_commit(lx, req.handle, req.client_va);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		return;
	}

	case CINDER_OP_LX_MUNMAP: {
		if (hdr->payload_len < sizeof(struct cinder_lx_munmap_req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		int err = 0;
		struct rt_lx_client *lx = ensure_lx_client(conn, &err);
		if (!lx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EBADF, NULL, 0);
			return;
		}
		struct cinder_lx_munmap_req req;
		memcpy(&req, payload, sizeof(req));
		if (req.handle == CINDER_SYNTH_HDP_HANDLE) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, NULL, 0);
			return;
		}
		struct async_op_ctx *ctx = (struct async_op_ctx *)calloc(1, sizeof(*ctx));
		if (!ctx) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		ctx->peer = peer;
		ctx->lx = lx;
		ctx->op = hdr->op;
		ctx->req_id = hdr->req_id;
		uint64_t in[MLG_LX_OP_MUNMAP_ARGS] = { MLG_LX_OP_MUNMAP, req.handle };
		uint64_t token = 0;
		int r = rt_lx_op_async(lx, in, MLG_LX_OP_MUNMAP_ARGS, on_lx_simple_done, ctx, &token);
		if (r != 0) {
			free(ctx);
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r, NULL, 0);
		}
		return;
	}

	case CINDER_OP_LX_BAR_RW: {
		if (hdr->payload_len < sizeof(struct cinder_lx_bar_rw_req)) {
			if (!(hdr->flags & CINDER_FLAG_NOREPLY))
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_lx_bar_rw_req req;
		memcpy(&req, payload, sizeof(req));
		uint64_t val = req.value;
		int r = cinder_bridge_bar_rw(req.bar, req.offset, req.width,
					     req.is_write != 0, &val);
		if (r != 0) {
			if (!(hdr->flags & CINDER_FLAG_NOREPLY))
				(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_EIO, NULL, 0);
			return;
		}
		if (!(hdr->flags & CINDER_FLAG_NOREPLY)) {
			struct cinder_lx_bar_rw_resp resp = { .value = val };
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, &resp, sizeof(resp));
		}
		return;
	}

	case CINDER_OP_LX_KFD_TOPOLOGY: {
		struct cinder_kfd_device_facts facts;
		int r = cinderd_device_snapshot_facts(&facts);
		uint8_t *blob = NULL;
		size_t blen = 0;
		if (r == 0)
			r = cinder_kfd_sysfs_encode(&facts, &blob, &blen);
		if (r != 0 || !blob) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r ? r : -CINDER_LX_ENODEV, NULL, 0);
			return;
		}
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0, blob, (uint32_t)blen);
		free(blob);
		return;
	}

	case CINDER_OP_TELEMETRY:
		handle_telemetry(conn, peer, hdr);
		return;

	case CINDER_OP_POWER_GET: {
		struct cinder_power_state_resp resp;
		if (!g_power) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
						       -CINDER_LX_ENODEV, NULL, 0);
			return;
		}
		memset(&resp, 0, sizeof(resp));
		int32_t r = cinderd_power_get(g_power, &resp);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r,
					       r == 0 ? &resp : NULL, r == 0 ? (uint32_t)sizeof(resp) : 0);
		return;
	}

	case CINDER_OP_POWER_SET: {
		struct cinder_power_set_req req;
		struct cinder_power_state_resp resp;
		if (hdr->payload_len != sizeof(req)) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
						       -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		if (!g_power) {
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
						       -CINDER_LX_ENODEV, NULL, 0);
			return;
		}
		memcpy(&req, payload, sizeof(req));
		memset(&resp, 0, sizeof(resp));
		int32_t r = cinderd_power_apply(g_power, &req, &resp);
		if (r == 0) {
			pthread_mutex_lock(&g_drm_info_lock);
			g_sensor_cache.valid = false;
			pthread_mutex_unlock(&g_drm_info_lock);
		}
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, r,
					       r == 0 ? &resp : NULL, r == 0 ? (uint32_t)sizeof(resp) : 0);
		return;
	}

	default:
		if (hdr->op >= CINDER_OP_HSA_INFO && hdr->op < CINDER_OP_IMPORT_IOSURF) {
			cinderd_hsa_handle(peer, &g_dart_slabs, &conn->hsa, (int)conn->peer_pid,
					   conn->peer_comm, hdr, payload);
			if (conn->hsa != NULL)
				atomic_store_explicit(&conn->has_gpu_session, true,
						      memory_order_release);
			return;
		}
		if (!(hdr->flags & CINDER_FLAG_NOREPLY))
			(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, -CINDER_LX_ENOTTY, NULL, 0);
		return;
	}
}

/* ------------------------------------------------------------------------- */
/* Connection thread (scoped via cinder_peer_serve two-phase teardown)       */
/* ------------------------------------------------------------------------- */

static void on_peer_open(struct cinder_peer *peer, void *user_ctx)
{
	struct cinder_conn *conn = (struct cinder_conn *)user_ctx;
	pthread_mutex_lock(&g_conns_lock);
	conn->peer = peer;
	if (atomic_load(&g_stopping) || atomic_load(&conn->closed))
		cinder_peer_shutdown(peer);
	pthread_mutex_unlock(&g_conns_lock);
}

static void on_peer_disconnect(struct cinder_peer *peer, int32_t reason, void *user_ctx)
{
	(void)peer;
	struct cinder_conn *conn = (struct cinder_conn *)user_ctx;
	if (reason == -CINDER_LX_EPROTO) {
		fprintf(stderr, "[cinderd] client pid=%d (%s) wire protocol error\n",
			(int)conn->peer_pid, conn->peer_comm);
	}

	pthread_mutex_lock(&g_conns_lock);
	conn->peer = NULL;
	atomic_store(&conn->closed, true);
	atomic_store_explicit(&conn->has_gpu_session, false, memory_order_release);
	pthread_mutex_unlock(&g_conns_lock);

	/*
	 * Destroy rt_lx_client and cinderd_hsa synchronously while cinder_peer_serve
	 * holds the peer alive (marked closed + SHUT_RDWR): joins all async workers
	 * before cinder_peer_serve closes the fd and destroys write_lock.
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
}

static void *conn_thread_main(void *arg)
{
	struct cinder_conn *conn = (struct cinder_conn *)arg;
	static const struct cinder_peer_callbacks cb = {
		.on_open       = on_peer_open,
		.on_request    = handle_request,
		.on_disconnect = on_peer_disconnect,
	};

	(void)cinder_peer_serve(conn->initial_fd, &g_dart_slabs, &cb, conn);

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

/*
 * Make sure `path` is a directory this user owns that is not a symlink and not writable by anyone
 * else, creating it 0700 when missing.
 */
static int ensure_private_dir(const char *path)
{
	if (mkdir(path, 0700) != 0 && errno != EEXIST) {
		fprintf(stderr, "[cinderd] cannot create %s: %s\n", path, strerror(errno));
		return -1;
	}
	struct stat st;
	if (lstat(path, &st) != 0) {
		fprintf(stderr, "[cinderd] cannot stat %s: %s\n", path, strerror(errno));
		return -1;
	}
	if (!S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0022) != 0) {
		fprintf(stderr,
			"[cinderd] Refusing %s: it must be a real directory owned by uid %u and not "
			"writable by others (set %s to use a different lockfile)\n",
			path, (unsigned)geteuid(), CINDER_LOCK_PATH_ENV);
		return -1;
	}
	return 0;
}

/*
 * Resolve the single-GPU lockfile. It is independent of --socket: the lock guards the hardware
 * reset that happens before the listen socket exists. Order: $CINDER_LOCK_PATH, then
 * $HOME/.cache/cinder/cinderd.lock, then /tmp/cinderd-<uid>.lock.
 */
static int resolve_lock_path(char *out, size_t cap)
{
	const char *env = getenv(CINDER_LOCK_PATH_ENV);
	if (env && env[0] != '\0') {
		int n = snprintf(out, cap, "%s", env);
		return (n > 0 && (size_t)n < cap) ? 0 : -1;
	}

	const char *home = getenv("HOME");
	if (home && home[0] != '\0') {
		char dir[PATH_MAX];
		int n = snprintf(dir, sizeof(dir), "%s/.cache", home);
		if (n <= 0 || (size_t)n >= sizeof(dir) || ensure_private_dir(dir) != 0)
			return -1;
		n = snprintf(dir, sizeof(dir), "%s/.cache/cinder", home);
		if (n <= 0 || (size_t)n >= sizeof(dir) || ensure_private_dir(dir) != 0)
			return -1;
		n = snprintf(out, cap, "%s/cinderd.lock", dir);
		return (n > 0 && (size_t)n < cap) ? 0 : -1;
	}

	int n = snprintf(out, cap, CINDER_LOCK_FALLBACK_FMT, (unsigned)geteuid());
	return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

static int acquire_instance_lock(void)
{
	if (resolve_lock_path(g_lock_path, sizeof(g_lock_path)) != 0) {
		fprintf(stderr, "[cinderd] cannot resolve a lockfile path (set %s to a file you own)\n",
			CINDER_LOCK_PATH_ENV);
		return -1;
	}
	g_lock_fd = open(g_lock_path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
	if (g_lock_fd < 0) {
		fprintf(stderr, "[cinderd] cannot open lockfile %s: %s (set %s to a writable path)\n",
			g_lock_path, strerror(errno), CINDER_LOCK_PATH_ENV);
		return -1;
	}
	struct stat st;
	if (fstat(g_lock_fd, &st) != 0) {
		fprintf(stderr, "[cinderd] cannot stat lockfile %s: %s\n", g_lock_path, strerror(errno));
		close(g_lock_fd);
		g_lock_fd = -1;
		return -1;
	}
	if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1) {
		fprintf(stderr,
			"[cinderd] Refusing unsafe lockfile %s (mode=0%o uid=%u nlink=%u): it must be a "
			"regular file owned by uid %u with a single link. Remove it or set %s to a path "
			"you own.\n",
			g_lock_path, (unsigned)st.st_mode, (unsigned)st.st_uid, (unsigned)st.st_nlink,
			(unsigned)geteuid(), CINDER_LOCK_PATH_ENV);
		close(g_lock_fd);
		g_lock_fd = -1;
		return -1;
	}
	if (flock(g_lock_fd, LOCK_EX | LOCK_NB) != 0) {
		fprintf(stderr, "[cinderd] Another cinderd instance holds %s\n", g_lock_path);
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
		"Usage: %s [options]\n"
		"  --socket PATH        Unix socket path\n"
		"  --reset | --no-reset reset GPU on open (default: reset)\n"
		"  --slabs N            initial DART slabs\n"
		"  --max-slabs M        maximum DART slabs\n"
		"  --slab-mib S         slab size in MiB\n"
		"  --irq-poll-us U      IRQ poll interval in microseconds\n"
		"  --firmware-dir PATH  external amdgpu firmware directory (default: $CINDER_FIRMWARE_DIR or prefix)\n"
		"  --power-limit W      boot-time power cap override, 1..2000 W (not persisted)\n"
		"  --power-config PATH  power.json path (default: $CINDER_POWER_CONFIG, XDG/HOME config)\n"
		"  --no-power-config    do not load or save power.json\n"
		"  --no-overdrive       do not enable SMU OverDrive (disables fan/acoustic tuning)\n"
		"  -h, --help           show this help\n",
		argv0);
}

int main(int argc, char **argv)
{
	struct cinder_gpu_host_config hcfg;
	cinder_gpu_host_config_init(&hcfg);
	hcfg.tag                    = "cinderd";
	hcfg.bridge.slab_count      = 8;
	hcfg.bridge.max_slab_count  = 16;
	hcfg.bridge.slab_size_bytes = 64ULL << 20;
	hcfg.bridge.reset_on_open   = true;
	hcfg.bridge.irq_poll_us     = 50;
	hcfg.enable_overdrive       = true;

	uint32_t cli_power_limit_w = 0;
	bool     use_power_config  = true;
	const char *power_config_arg = NULL;

	struct cinder_gpu_host *host = NULL;

	const char *env_sock = getenv("CINDER_SOCKET");
	if (env_sock && env_sock[0])
		snprintf(g_sock_path, sizeof(g_sock_path), "%s", env_sock);

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) {
			snprintf(g_sock_path, sizeof(g_sock_path), "%s", argv[++i]);
		} else if (strcmp(argv[i], "--reset") == 0) {
			hcfg.bridge.reset_on_open = true;
		} else if (strcmp(argv[i], "--no-reset") == 0) {
			hcfg.bridge.reset_on_open = false;
		} else if (strcmp(argv[i], "--slabs") == 0 && i + 1 < argc) {
			hcfg.bridge.slab_count = (size_t)strtoull(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--max-slabs") == 0 && i + 1 < argc) {
			hcfg.bridge.max_slab_count = (size_t)strtoull(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--slab-mib") == 0 && i + 1 < argc) {
			hcfg.bridge.slab_size_bytes = (size_t)strtoull(argv[++i], NULL, 0) << 20;
		} else if (strcmp(argv[i], "--irq-poll-us") == 0 && i + 1 < argc) {
			hcfg.bridge.irq_poll_us = (unsigned int)strtoul(argv[++i], NULL, 0);
		} else if (strcmp(argv[i], "--firmware-dir") == 0 && i + 1 < argc) {
			hcfg.firmware_dir = argv[++i];
		} else if (strcmp(argv[i], "--power-limit") == 0 && i + 1 < argc) {
			const char *a = argv[++i];
			char *end = NULL;
			unsigned long long v = 0;
			errno = 0;
			if (a[0] >= '0' && a[0] <= '9')
				v = strtoull(a, &end, 10);
			if (!end || *end != '\0' || errno != 0 || v < 1 || v > 2000) {
				fprintf(stderr, "[cinderd] invalid --power-limit '%s' (expected 1..2000 W)\n", a);
				return 2;
			}
			cli_power_limit_w = (uint32_t)v;
		} else if (strcmp(argv[i], "--power-config") == 0 && i + 1 < argc) {
			power_config_arg = argv[++i];
		} else if (strcmp(argv[i], "--no-power-config") == 0) {
			use_power_config = false;
		} else if (strcmp(argv[i], "--no-overdrive") == 0) {
			hcfg.enable_overdrive = false;
		} else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
			usage(argv[0]);
			return 0;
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

	struct sigaction sa_stop;
	memset(&sa_stop, 0, sizeof(sa_stop));
	sa_stop.sa_handler = stop_signal_handler;
	sigaction(SIGINT, &sa_stop, NULL);
	sigaction(SIGTERM, &sa_stop, NULL);

	fprintf(stderr, "=== cinderd (Zero-SIP AMD RDNA 4 Userspace Daemon) ===\n");

	if (acquire_instance_lock() != 0)
		goto err_stop_pipe;

	if (cinder_gpu_host_open(&hcfg, &host, NULL) != 0)
		goto err_lock;
	g_pdev = cinder_gpu_host_pdev(host);

	if (cinderd_device_init(g_pdev) != 0) {
		fprintf(stderr, "[cinderd] Warning: KFD compute device unavailable (DRM-only mode)\n");
	} else if (cinderd_device_adev() != NULL) {
		char cfg_path[1024];
		const char *cfg = NULL;
		cfg_path[0] = '\0';
		if (use_power_config) {
			if (power_config_arg) {
				cfg = power_config_arg;
			} else if (cinder_power_config_default_path(cfg_path, sizeof(cfg_path)) == 0) {
				cfg = cfg_path;
			} else {
				fprintf(stderr, "[cinderd] Warning: no power config path; persistence disabled\n");
			}
		}
		g_power = cinderd_power_create(cinderd_power_amdgpu_ops(), cinderd_device_adev(),
					       cfg, cfg != NULL);
		if (!g_power) {
			fprintf(stderr, "[cinderd] Warning: power manager unavailable\n");
		} else {
			cinderd_power_apply_startup(g_power, cli_power_limit_w);
			struct cinder_power_state_resp ps;
			memset(&ps, 0, sizeof(ps));
			if (cinderd_power_get(g_power, &ps) == 0)
				fprintf(stderr, "[cinderd] Power cap %u W (default %u, range %u..%u W)\n",
					ps.power_limit_current_w, ps.power_limit_default_w,
					ps.power_limit_min_w, ps.power_limit_max_w);
		}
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
		/* Defense in depth next to the 0600 socket mode: only this user may talk to the daemon. */
		uid_t peer_euid = (uid_t)-1;
		gid_t peer_egid = (gid_t)-1;
		if (getpeereid(cfd, &peer_euid, &peer_egid) != 0) {
			perror("[cinderd] getpeereid");
			close(cfd);
			continue;
		}
		if (peer_euid != geteuid()) {
			fprintf(stderr, "[cinderd] Rejecting connection from uid %u\n",
				(unsigned)peer_euid);
			close(cfd);
			continue;
		}
		struct cinder_conn *conn = (struct cinder_conn *)calloc(1, sizeof(*conn));
		if (!conn) {
			close(cfd);
			continue;
		}
		conn->initial_fd = cfd;
		socklen_t plen = sizeof(conn->peer_pid);
		if (getsockopt(cfd, SOL_LOCAL, LOCAL_PEERPID, &conn->peer_pid, &plen) != 0)
			conn->peer_pid = 0;
		if (conn->peer_pid > 0)
			(void)proc_name(conn->peer_pid, conn->peer_comm, sizeof(conn->peer_comm));
		if (!conn->peer_comm[0])
			snprintf(conn->peer_comm, sizeof(conn->peer_comm), "pid-%d", (int)conn->peer_pid);

		pthread_mutex_init(&conn->lx_lock, NULL);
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
			close(cfd);
			free(conn);
		}
		pthread_attr_destroy(&attr);
	}

	atomic_store(&g_stopping, true);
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
		if (c->peer)
			cinder_peer_shutdown(c->peer);
	}
	while (g_conn_count > 0)
		pthread_cond_wait(&g_conns_cv, &g_conns_lock);
	pthread_mutex_unlock(&g_conns_lock);

	rt_lx_retire_drain();
	close_drm_info();
	cinderd_power_destroy(g_power);
	g_power = NULL;
	cinderd_device_shutdown();
	cinder_gpu_host_dump_klog(host);

	cinder_bridge_get_stats(&st);
	fprintf(stderr,
		"[cinderd] Final stats: DART used=%llu KiB / peak=%llu KiB (allocs=%llu frees=%llu), IH=%llu\n",
		(unsigned long long)(st.dart_used_bytes >> 10),
		(unsigned long long)(st.dart_peak_bytes >> 10),
		(unsigned long long)st.dart_alloc_count,
		(unsigned long long)st.dart_free_count,
		(unsigned long long)st.irq_handled_count);

	cinder_gpu_host_close(host);
	release_instance_lock();
	close_stop_pipe();
	fprintf(stderr, "[cinderd] Exited cleanly.\n");
	return 0;

err_drm_info:
	close_drm_info();
	cinderd_power_destroy(g_power);
	g_power = NULL;
	cinderd_device_shutdown();
	cinder_gpu_host_close(host);
err_lock:
	release_instance_lock();
err_stop_pipe:
	close_stop_pipe();
	return 1;
}
