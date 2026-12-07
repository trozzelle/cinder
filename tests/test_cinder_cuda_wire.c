/*
 * Offline ASan/UBSan wire & runtime tests for cinderd_cuda + cinder_cuda_client.
 *
 * Uses socketpair(AF_UNIX, SOCK_STREAM) and a fake in-memory cinderd_cuda_ops
 * driver with zero GPU hardware and zero TinyGPU.app dependencies.
 */

#include "cinder_wire.h"
#include "cinderd_cuda.h"

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

/* Locked C ABI Contract (cinder_cuda_client.c) */
int         cinder_cuda_init(unsigned int flags);
int         cinder_cuda_get_device_count(int *count);
int         cinder_cuda_set_device(int device);
int         cinder_cuda_device_get_name(char *name, int len, int device);
int         cinder_cuda_device_get_cc(int *major, int *minor, int device);
int         cinder_cuda_mem_get_info(size_t *free_bytes, size_t *total_bytes);
const char *cinder_cuda_get_error_name(int err);
int         cinder_cuda_malloc(void **ptr, size_t size);
int         cinder_cuda_free(void *ptr);
int         cinder_cuda_host_malloc(void **ptr, size_t size, unsigned int flags);
int         cinder_cuda_host_get_device_pointer(void **dev_ptr, void *host_ptr, unsigned int flags);
int         cinder_cuda_host_free(void *ptr);
int         cinder_cuda_memcpy_async(void *dst, const void *src, size_t size, int kind, void *stream);
int         cinder_cuda_memset_async(void *dst, int value, size_t size, void *stream);
int         cinder_cuda_module_load_data(void **module, const void *image);
int         cinder_cuda_module_load_data_ex(void **module, const void *image, size_t image_len);
int         cinder_cuda_module_unload(void *module);
int         cinder_cuda_module_get_function(void **fn, void *module, const char *name);
int         cinder_cuda_module_launch_kernel(void *fn, unsigned int gx, unsigned int gy, unsigned int gz,
					     unsigned int bx, unsigned int by, unsigned int bz,
					     unsigned int shared_bytes, void *stream,
					     void **kernel_params, void **extra);
int         cinder_cuda_stream_create_with_flags(void **stream, unsigned int flags);
int         cinder_cuda_stream_destroy(void *stream);
int         cinder_cuda_event_create_with_flags(void **event, unsigned int flags);
int         cinder_cuda_event_destroy(void *event);
int         cinder_cuda_event_record(void *event, void *stream);
int         cinder_cuda_event_synchronize(void *event);
int         cinder_cuda_stream_begin_capture(void *stream, int mode);
int         cinder_cuda_stream_end_capture(void *stream, void **graph);
int         cinder_cuda_graph_instantiate(void **exec, void *graph, void *err_node,
					  char *log, size_t log_size);
int         cinder_cuda_graph_launch(void *exec, void *stream);
int         cinder_cuda_graph_destroy(void *graph);
int         cinder_cuda_graph_exec_destroy(void *exec);

/* Test seams in cinder_cuda_client.c (-DCINDER_CUDA_CLIENT_TEST_SEAMS=1) */
int  cinder_cuda_client_adopt_fd(int fd);
void cinder_cuda_client_reset(void);
void cinder_cuda_client_set_chunk_bytes(size_t chunk_bytes);

static int g_failures = 0;

#define CHECK(cond, fmt, ...) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
		g_failures++; \
		return; \
	} \
} while (0)

/* ------------------------------------------------------------------------- */
/* Fake in-memory CUDA driver                                                */
/* ------------------------------------------------------------------------- */

#define MOCK_MAX_ALLOCS  64
#define MOCK_MAX_LAUNCHES 64

struct mock_alloc {
	bool     used;
	uint64_t devptr;
	size_t   size;
	uint8_t *host_buf;
};

struct mock_module {
	uint8_t *img;
	size_t   len;
};

struct mock_kernel {
	struct mock_module *mod;
	char                name[128];
};

struct mock_launch_rec {
	char     kernel_name[128];
	uint32_t gx, gy, gz, bx, by, bz, dyn_smem;
	uint32_t params_len;
	uint8_t  params[128];
};

struct mock_graph {
	size_t                 nlaunches;
	struct mock_launch_rec launches[16];
};

struct mock_driver {
	uint64_t               total_vram;
	uint64_t               used_vram;
	uint64_t               next_devptr;
	struct mock_alloc      allocs[MOCK_MAX_ALLOCS];

	int                    live_allocs;
	int                    live_modules;
	int                    live_kernels;
	int                    live_streams;
	int                    live_events;
	int                    live_graphs;

	int                    htod_calls;
	int                    dtoh_calls;
	int                    dtod_calls;
	int                    memset_calls;
	int                    stream_sync_calls;
	int                    graph_begin_calls;
	int                    graph_end_calls;
	int                    graph_launch_calls;

	bool                   graph_supported;
	bool                   capturing;
	struct mock_graph     *cur_graph;
	size_t                 nop_seq;
	int                    op_seq[MOCK_MAX_LAUNCHES];

	bool                   fail_next_launch;
	int                    fail_launch_err;
	bool                   bad_num_params;

	size_t                 nlaunches;
	struct mock_launch_rec launches[MOCK_MAX_LAUNCHES];

	struct cinder_cuda_driver_sensors sensors;
};

static struct mock_alloc *mock_find_span(struct mock_driver *m, uint64_t ptr, size_t nbytes,
					 size_t *off_out)
{
	for (int i = 0; i < MOCK_MAX_ALLOCS; i++) {
		if (!m->allocs[i].used)
			continue;
		if (ptr >= m->allocs[i].devptr) {
			uint64_t off = ptr - m->allocs[i].devptr;
			if (off <= m->allocs[i].size && nbytes <= m->allocs[i].size - off) {
				*off_out = (size_t)off;
				return &m->allocs[i];
			}
		}
	}
	return NULL;
}

static int mock_init(void *ctx)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	m->total_vram  = 24ULL * 1024ULL * 1024ULL * 1024ULL;
	m->next_devptr = 0x100000000ULL;
	return 0;
}

static void mock_shutdown(void *ctx)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	for (int i = 0; i < MOCK_MAX_ALLOCS; i++) {
		if (m->allocs[i].used) {
			free(m->allocs[i].host_buf);
			m->allocs[i].used     = false;
			m->allocs[i].host_buf = NULL;
		}
	}
	if (m->cur_graph) {
		free(m->cur_graph);
		m->cur_graph = NULL;
	}
}

static int mock_get_props(void *ctx, struct cinder_cuda_info_resp *out)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	memset(out, 0, sizeof(*out));
	out->vendor_id             = 0x10deu;
	out->device_id             = 0x2204u;
	out->revision_id           = 0xa1u;
	out->cc_major              = 8;
	out->cc_minor              = 6;
	out->sm_count              = 82;
	out->warp_size             = 32;
	out->max_threads_per_block = 1024;
	out->max_shared_per_block  = 49152;
	out->max_shared_per_sm     = 102400;
	out->total_mem             = m->total_vram;
	snprintf(out->name, sizeof(out->name), "NVIDIA GeForce RTX 3090 (mock)");
	return 0;
}

static int mock_mem_info(void *ctx, uint64_t *free_b, uint64_t *total_b)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	*total_b = m->total_vram;
	*free_b  = (m->used_vram <= m->total_vram) ? (m->total_vram - m->used_vram) : 0;
	return 0;
}

static int mock_malloc(void *ctx, size_t nbytes, uint64_t *devptr_out)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	for (int i = 0; i < MOCK_MAX_ALLOCS; i++) {
		if (!m->allocs[i].used) {
			uint8_t *buf = (uint8_t *)calloc(1, nbytes ? nbytes : 1u);
			if (!buf)
				return -CINDER_LX_ENOMEM;
			uint64_t dp = m->next_devptr;
			m->next_devptr += ((uint64_t)(nbytes ? nbytes : 1u) + 4095ULL) & ~4095ULL;
			m->allocs[i].used     = true;
			m->allocs[i].devptr   = dp;
			m->allocs[i].size     = nbytes ? nbytes : 1u;
			m->allocs[i].host_buf = buf;
			m->used_vram         += m->allocs[i].size;
			m->live_allocs++;
			*devptr_out = dp;
			return 0;
		}
	}
	return -CINDER_LX_ENOMEM;
}

static int mock_free(void *ctx, uint64_t devptr)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	for (int i = 0; i < MOCK_MAX_ALLOCS; i++) {
		if (m->allocs[i].used && m->allocs[i].devptr == devptr) {
			free(m->allocs[i].host_buf);
			m->used_vram -= m->allocs[i].size;
			m->allocs[i].used     = false;
			m->allocs[i].host_buf = NULL;
			m->live_allocs--;
			return 0;
		}
	}
	return -CINDER_LX_EINVAL;
}

static int mock_htod(void *ctx, void *stream, uint64_t dst, const void *src, size_t nbytes)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	m->htod_calls++;
	size_t off = 0;
	struct mock_alloc *a = mock_find_span(m, dst, nbytes, &off);
	if (!a)
		return -CINDER_LX_EFAULT;
	memcpy(a->host_buf + off, src, nbytes);
	return 0;
}

static int mock_dtoh(void *ctx, void *stream, void *dst, uint64_t src, size_t nbytes)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	m->dtoh_calls++;
	size_t off = 0;
	struct mock_alloc *a = mock_find_span(m, src, nbytes, &off);
	if (!a)
		return -CINDER_LX_EFAULT;
	memcpy(dst, a->host_buf + off, nbytes);
	return 0;
}

static int mock_dtod(void *ctx, void *stream, uint64_t dst, uint64_t src, size_t nbytes)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	m->dtod_calls++;
	if (m->nop_seq < MOCK_MAX_LAUNCHES)
		m->op_seq[m->nop_seq++] = 2;
	size_t doff = 0, soff = 0;
	struct mock_alloc *da = mock_find_span(m, dst, nbytes, &doff);
	struct mock_alloc *sa = mock_find_span(m, src, nbytes, &soff);
	if (!da || !sa)
		return -CINDER_LX_EFAULT;
	memmove(da->host_buf + doff, sa->host_buf + soff, nbytes);
	return 0;
}

static int mock_memset(void *ctx, void *stream, uint64_t dst, uint32_t val, size_t nbytes)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	m->memset_calls++;
	if (m->nop_seq < MOCK_MAX_LAUNCHES)
		m->op_seq[m->nop_seq++] = 3;
	size_t off = 0;
	struct mock_alloc *a = mock_find_span(m, dst, nbytes, &off);
	if (!a)
		return -CINDER_LX_EFAULT;
	memset(a->host_buf + off, (int)(val & 0xFFu), nbytes);
	return 0;
}

static int mock_module_load(void *ctx, const void *image, size_t len, void **mod_out)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	const uint8_t *b = (const uint8_t *)image;
	if (len < 64 || memcmp(b, "\x7f""ELF", 4) != 0)
		return -CINDER_LX_EINVAL;
	struct mock_module *mod = (struct mock_module *)calloc(1, sizeof(*mod));
	if (!mod)
		return -CINDER_LX_ENOMEM;
	mod->img = (uint8_t *)malloc(len);
	if (!mod->img) {
		free(mod);
		return -CINDER_LX_ENOMEM;
	}
	memcpy(mod->img, image, len);
	mod->len = len;
	m->live_modules++;
	*mod_out = mod;
	return 0;
}

static int mock_module_unload(void *ctx, void *mod_ptr)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	struct mock_module *mod = (struct mock_module *)mod_ptr;
	free(mod->img);
	free(mod);
	m->live_modules--;
	return 0;
}

static int mock_get_kernel(void *ctx, void *mod_ptr, const char *name,
			   void **kernel_out, struct cinder_cuda_get_kernel_resp *info_out)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	if (strcmp(name, "missing_kernel") == 0)
		return -CINDER_LX_ENOENT;
	struct mock_kernel *k = (struct mock_kernel *)calloc(1, sizeof(*k));
	if (!k)
		return -CINDER_LX_ENOMEM;
	k->mod = (struct mock_module *)mod_ptr;
	snprintf(k->name, sizeof(k->name), "%s", name);
	m->live_kernels++;

	memset(info_out, 0, sizeof(*info_out));
	info_out->param_base  = 0x160;
	info_out->regs        = 32;
	info_out->static_smem = 0;
	info_out->max_threads = 1024;
	if (m->bad_num_params) {
		info_out->num_params = CINDER_CUDA_MAX_KERNEL_PARAMS + 1u;
	} else {
		info_out->num_params       = 3;
		info_out->params[0].offset = 0;
		info_out->params[0].size   = 8; /* uint64_t ptr */
		info_out->params[1].offset = 8;
		info_out->params[1].size   = 4; /* uint32_t n */
		info_out->params[2].offset = 16; /* 4-byte alignment gap at 12..15 */
		info_out->params[2].size   = 4; /* float scale */
	}
	*kernel_out = k;
	return 0;
}

static void mock_kernel_release(void *ctx, void *kernel_ptr)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	free(kernel_ptr);
	m->live_kernels--;
}

static int mock_launch(void *ctx, void *stream, void *kernel_ptr,
		       uint32_t gx, uint32_t gy, uint32_t gz,
		       uint32_t bx, uint32_t by, uint32_t bz,
		       uint32_t dyn_smem, const void *params, size_t params_len)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	if (m->fail_next_launch) {
		m->fail_next_launch = false;
		return m->fail_launch_err ? m->fail_launch_err : -CINDER_LX_EIO;
	}
	struct mock_kernel *k = (struct mock_kernel *)kernel_ptr;
	struct mock_launch_rec rec;
	memset(&rec, 0, sizeof(rec));
	snprintf(rec.kernel_name, sizeof(rec.kernel_name), "%s", k->name);
	rec.gx = gx;
	rec.gy = gy;
	rec.gz = gz;
	rec.bx = bx;
	rec.by = by;
	rec.bz = bz;
	rec.dyn_smem = dyn_smem;
	rec.params_len = (uint32_t)(params_len <= sizeof(rec.params) ? params_len : sizeof(rec.params));
	if (params && rec.params_len > 0)
		memcpy(rec.params, params, rec.params_len);

	if (m->capturing && m->cur_graph) {
		if (m->cur_graph->nlaunches < 16)
			m->cur_graph->launches[m->cur_graph->nlaunches++] = rec;
		return 0;
	}
	if (m->nlaunches < MOCK_MAX_LAUNCHES)
		m->launches[m->nlaunches++] = rec;
	if (m->nop_seq < MOCK_MAX_LAUNCHES)
		m->op_seq[m->nop_seq++] = 1;
	return 0;
}

static int mock_stream_create(void *ctx, uint32_t flags, void **stream_out)
{
	(void)flags;
	struct mock_driver *m = (struct mock_driver *)ctx;
	int *s = (int *)calloc(1, sizeof(int));
	if (!s)
		return -CINDER_LX_ENOMEM;
	m->live_streams++;
	*stream_out = s;
	return 0;
}

static int mock_stream_destroy(void *ctx, void *stream)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	free(stream);
	m->live_streams--;
	return 0;
}

static int mock_stream_sync(void *ctx, void *stream)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	m->stream_sync_calls++;
	return 0;
}

static int mock_event_create(void *ctx, uint32_t flags, void **event_out)
{
	(void)flags;
	struct mock_driver *m = (struct mock_driver *)ctx;
	int *e = (int *)calloc(1, sizeof(int));
	if (!e)
		return -CINDER_LX_ENOMEM;
	m->live_events++;
	*event_out = e;
	return 0;
}

static int mock_event_destroy(void *ctx, void *event)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	free(event);
	m->live_events--;
	return 0;
}

static int mock_event_record(void *ctx, void *event, void *stream)
{
	(void)ctx;
	(void)event;
	(void)stream;
	return 0;
}

static int mock_event_sync(void *ctx, void *event)
{
	(void)ctx;
	(void)event;
	return 0;
}

static int mock_graph_begin(void *ctx, void *stream, uint32_t mode)
{
	(void)stream;
	(void)mode;
	struct mock_driver *m = (struct mock_driver *)ctx;
	m->graph_begin_calls++;
	if (!m->graph_supported)
		return -CINDER_LX_EOPNOTSUPP;
	if (m->capturing)
		return -CINDER_LX_EINVAL;
	m->cur_graph = (struct mock_graph *)calloc(1, sizeof(*m->cur_graph));
	if (!m->cur_graph)
		return -CINDER_LX_ENOMEM;
	m->capturing = true;
	return 0;
}

static int mock_graph_end(void *ctx, void *stream, void **graph_out)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	if (!m->capturing || !m->cur_graph)
		return -CINDER_LX_EINVAL;
	m->capturing = false;
	m->graph_end_calls++;
	/* Mirror libtinynv: tinynv_graph_end seals AND executes launch #1 once. */
	for (size_t i = 0; i < m->cur_graph->nlaunches; i++) {
		if (m->nlaunches < MOCK_MAX_LAUNCHES)
			m->launches[m->nlaunches++] = m->cur_graph->launches[i];
		if (m->nop_seq < MOCK_MAX_LAUNCHES)
			m->op_seq[m->nop_seq++] = 1;
	}
	*graph_out = m->cur_graph;
	m->cur_graph = NULL;
	m->live_graphs++;
	return 0;
}

static int mock_graph_launch(void *ctx, void *stream, void *graph_ptr)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	struct mock_graph *g = (struct mock_graph *)graph_ptr;
	m->graph_launch_calls++;
	for (size_t i = 0; i < g->nlaunches; i++) {
		if (m->nlaunches < MOCK_MAX_LAUNCHES)
			m->launches[m->nlaunches++] = g->launches[i];
		if (m->nop_seq < MOCK_MAX_LAUNCHES)
			m->op_seq[m->nop_seq++] = 1;
	}
	return 0;
}

static int mock_graph_destroy(void *ctx, void *stream, void *graph_ptr)
{
	(void)stream;
	struct mock_driver *m = (struct mock_driver *)ctx;
	free(graph_ptr);
	m->live_graphs--;
	return 0;
}

static int mock_sensors(void *ctx, struct cinder_cuda_driver_sensors *out)
{
	struct mock_driver *m = (struct mock_driver *)ctx;
	*out = m->sensors;
	return 0;
}

static void init_mock_ops(struct mock_driver *drv, struct cinderd_cuda_ops *ops)
{
	memset(drv, 0, sizeof(*drv));
	memset(ops, 0, sizeof(*ops));
	ops->ctx            = drv;
	ops->init           = mock_init;
	ops->shutdown       = mock_shutdown;
	ops->get_props      = mock_get_props;
	ops->mem_info       = mock_mem_info;
	ops->malloc_dev     = mock_malloc;
	ops->free_dev       = mock_free;
	ops->memcpy_htod    = mock_htod;
	ops->memcpy_dtoh    = mock_dtoh;
	ops->memcpy_dtod    = mock_dtod;
	ops->memset_dev     = mock_memset;
	ops->module_load    = mock_module_load;
	ops->module_unload  = mock_module_unload;
	ops->get_kernel     = mock_get_kernel;
	ops->kernel_release = mock_kernel_release;
	ops->launch         = mock_launch;
	ops->stream_create  = mock_stream_create;
	ops->stream_destroy = mock_stream_destroy;
	ops->stream_sync    = mock_stream_sync;
	ops->event_create   = mock_event_create;
	ops->event_destroy  = mock_event_destroy;
	ops->event_record   = mock_event_record;
	ops->event_sync     = mock_event_sync;
	ops->graph_begin    = mock_graph_begin;
	ops->graph_end      = mock_graph_end;
	ops->graph_launch   = mock_graph_launch;
	ops->graph_destroy  = mock_graph_destroy;
	ops->sensors        = mock_sensors;
}

/* ------------------------------------------------------------------------- */
/* Socketpair daemon harness                                                 */
/* ------------------------------------------------------------------------- */

struct srv_ctx {
	int                         fd;
	struct cinderd_cuda_device *dev;
	struct cinder_cuda_client  *client;
};

static void srv_on_request(struct cinder_peer *peer,
			   const struct cinder_msg_hdr *hdr,
			   const uint8_t *payload,
			   void *user_ctx)
{
	struct srv_ctx *sc = (struct srv_ctx *)user_ctx;
	if (hdr->op == CINDER_OP_TELEMETRY) {
		struct cinder_telemetry_resp resp;
		memset(&resp, 0, sizeof(resp));
		cinderd_cuda_fill_telemetry(sc->dev, &resp);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, 0,
					       &resp, sizeof(resp));
		return;
	}
	if (hdr->op == CINDER_OP_POWER_GET) {
		struct cinder_power_state_resp resp;
		int32_t rc = cinderd_cuda_power_get(sc->dev, &resp);
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, rc,
					       rc == 0 ? &resp : NULL,
					       rc == 0 ? (uint32_t)sizeof(resp) : 0);
		return;
	}
	if (hdr->op == CINDER_OP_POWER_SET) {
		(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id,
					       -CINDER_LX_EOPNOTSUPP, NULL, 0);
		return;
	}
	cinderd_cuda_handle(sc->dev, peer, &sc->client, hdr, payload);
}

static void srv_on_disconnect(struct cinder_peer *peer, int32_t reason, void *user_ctx)
{
	(void)peer;
	(void)reason;
	struct srv_ctx *sc = (struct srv_ctx *)user_ctx;
	if (sc->client) {
		cinderd_cuda_client_destroy(sc->client);
		sc->client = NULL;
	}
}

static void *srv_thread_main(void *arg)
{
	struct srv_ctx *sc = (struct srv_ctx *)arg;
	static const struct cinder_peer_callbacks cb = {
		.on_request    = srv_on_request,
		.on_disconnect = srv_on_disconnect,
	};
	(void)cinder_peer_serve(sc->fd, NULL, &cb, sc);
	return NULL;
}

static int start_harness(struct mock_driver *drv,
			 struct cinderd_cuda_ops *ops,
			 struct cinderd_cuda_device **dev_out,
			 struct srv_ctx *sc_out,
			 pthread_t *thr_out)
{
	struct cinderd_cuda_config cfg = {
		.vendor_id   = 0x10deu,
		.device_id   = 0x2204u,
		.revision_id = 0xa1u,
	};
	if (cinderd_cuda_create(ops, &cfg, dev_out) != 0)
		return -1;

	int sv[2];
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
		cinderd_cuda_destroy(*dev_out);
		return -1;
	}

	memset(sc_out, 0, sizeof(*sc_out));
	sc_out->fd  = sv[0];
	sc_out->dev = *dev_out;
	if (pthread_create(thr_out, NULL, srv_thread_main, sc_out) != 0) {
		close(sv[0]);
		close(sv[1]);
		cinderd_cuda_destroy(*dev_out);
		return -1;
	}
	if (cinder_cuda_client_adopt_fd(sv[1]) != 0) {
		close(sv[1]);
		pthread_join(*thr_out, NULL);
		cinderd_cuda_destroy(*dev_out);
		return -1;
	}
	(void)drv;
	return 0;
}

static void stop_harness(struct cinderd_cuda_device *dev, pthread_t thr)
{
	cinder_cuda_client_reset();
	pthread_join(thr, NULL);
	cinderd_cuda_destroy(dev);
}

/* Build a minimal valid ELF64 cubin buffer with 1 section header at offset 64 */
static void build_synthetic_elf64(uint8_t *buf, size_t *out_len)
{
	/* 64-byte ELF64 header + 1 x 64-byte SHT_NULL section + 32-byte trailing progbits */
	memset(buf, 0, 160);
	buf[0] = 0x7f; buf[1] = 'E'; buf[2] = 'L'; buf[3] = 'F';
	buf[4] = 2; /* ELFCLASS64 */
	buf[5] = 1; /* ELFDATA2LSB */
	buf[6] = 1;
	/* e_ehsize = 64 @ 0x34 */
	buf[0x34] = 64;
	/* e_shoff = 96 @ 0x28 */
	buf[0x28] = 96;
	/* e_shentsize = 64 @ 0x3a */
	buf[0x3a] = 64;
	/* e_shnum = 1 @ 0x3c */
	buf[0x3c] = 1;
	/* section[0] SHT_PROGBITS at offset 64, size 32 */
	uint8_t *sh = buf + 96;
	sh[0x04] = 1;  /* SHT_PROGBITS */
	sh[0x18] = 64; /* sh_offset */
	sh[0x20] = 32; /* sh_size */
	*out_len = 160;
}

/* ------------------------------------------------------------------------- */
/* Test cases                                                                */
/* ------------------------------------------------------------------------- */

static void test_info_mem_and_chunked_transfers(void)
{
	struct mock_driver drv;
	struct cinderd_cuda_ops ops;
	init_mock_ops(&drv, &ops);

	struct cinderd_cuda_device *dev = NULL;
	struct srv_ctx sc;
	pthread_t thr;
	CHECK(start_harness(&drv, &ops, &dev, &sc, &thr) == 0, "start_harness");

	CHECK(cinder_cuda_init(0) == 0, "init");
	int count = 0;
	CHECK(cinder_cuda_get_device_count(&count) == 0 && count == 1, "device_count");
	CHECK(cinder_cuda_set_device(0) == 0, "set_device(0)");
	CHECK(cinder_cuda_set_device(1) != 0, "set_device(1) must fail");

	char name[128] = {0};
	CHECK(cinder_cuda_device_get_name(name, sizeof(name), 0) == 0, "get_name");
	CHECK(strstr(name, "3090") != NULL, "unexpected name: %s", name);

	int maj = 0, min = 0;
	CHECK(cinder_cuda_device_get_cc(&maj, &min, 0) == 0 && maj == 8 && min == 6, "cc 8.6");
	CHECK(strcmp(cinder_cuda_get_error_name(0), "ok") == 0, "err 0");
	CHECK(strstr(cinder_cuda_get_error_name(-CINDER_LX_EOPNOTSUPP), "supported") != NULL,
	      "err EOPNOTSUPP");

	size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
	CHECK(cinder_cuda_mem_get_info(&free0, &tot0) == 0, "mem_info 0");
	CHECK(tot0 == 24ULL * 1024ULL * 1024ULL * 1024ULL && free0 == tot0, "initial vram");

	/* >16 MiB chunked H2D -> D2D -> D2H round-trip */
	const size_t big_sz = 18u * 1024u * 1024u + 123u;
	void *d_a = NULL, *d_b = NULL;
	CHECK(cinder_cuda_malloc(&d_a, big_sz) == 0 && d_a != NULL, "malloc d_a");
	CHECK(cinder_cuda_malloc(&d_b, big_sz) == 0 && d_b != NULL, "malloc d_b");
	CHECK(cinder_cuda_mem_get_info(&free1, &tot1) == 0 && free1 == tot0 - 2u * big_sz,
	      "vram free dropped by 2*big_sz");

	void *h_in_v = NULL, *h_out_v = NULL;
	CHECK(cinder_cuda_host_malloc(&h_in_v, big_sz, 0) == 0, "host_malloc in");
	CHECK(cinder_cuda_host_malloc(&h_out_v, big_sz, 0) == 0, "host_malloc out");
	void *dp_unused = NULL;
	CHECK(cinder_cuda_host_get_device_pointer(&dp_unused, h_in_v, 0) == -CINDER_LX_EOPNOTSUPP,
	      "host_get_device_pointer unsupported");

	uint8_t *h_in  = (uint8_t *)h_in_v;
	uint8_t *h_out = (uint8_t *)h_out_v;
	for (size_t i = 0; i < big_sz; i++)
		h_in[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);

	void *stream = NULL, *ev = NULL;
	CHECK(cinder_cuda_stream_create_with_flags(&stream, 0) == 0, "stream_create");
	CHECK(cinder_cuda_event_create_with_flags(&ev, 0) == 0, "event_create");

	CHECK(cinder_cuda_memcpy_async(d_a, h_in, big_sz, 1, stream) == 0, "chunked HTOD");
	CHECK(drv.htod_calls == 2, "expected 2 HTOD chunks for >16 MiB, got %d", drv.htod_calls);
	CHECK(cinder_cuda_memcpy_async(d_b, d_a, big_sz, 3, stream) == 0, "DTOD");
	CHECK(cinder_cuda_memcpy_async(h_out, d_b, big_sz, 2, stream) == 0, "chunked DTOH");
	CHECK(drv.dtoh_calls == 2, "expected 2 DTOH chunks for >16 MiB, got %d", drv.dtoh_calls);
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "event_record");
	CHECK(cinder_cuda_event_synchronize(ev) == 0, "event_sync");
	CHECK(memcmp(h_in, h_out, big_sz) == 0, "big H2D/D2D/D2H payload match");

	/* Sub-offset memset + readback */
	uint8_t sub_out[256] = {0};
	CHECK(cinder_cuda_memset_async((uint8_t *)d_a + 1024u, 0x5A, 256u, stream) == 0, "memset");
	CHECK(cinder_cuda_memcpy_async(sub_out, (uint8_t *)d_a + 1024u, 256u, 2, stream) == 0,
	      "sub-offset dtoh");
	for (size_t i = 0; i < 256; i++)
		CHECK(sub_out[i] == 0x5Au, "memset byte %zu", i);

	CHECK(cinder_cuda_event_destroy(ev) == 0, "event_destroy");
	CHECK(cinder_cuda_stream_destroy(stream) == 0, "stream_destroy");
	CHECK(cinder_cuda_free(d_a) == 0, "free d_a");
	CHECK(cinder_cuda_free(d_b) == 0, "free d_b");
	CHECK(cinder_cuda_host_free(h_in) == 0, "host_free in");
	CHECK(cinder_cuda_host_free(h_out) == 0, "host_free out");

	stop_harness(dev, thr);
	CHECK(drv.live_allocs == 0 && drv.live_streams == 0 && drv.live_events == 0,
	      "no driver leaks");
}

static void test_module_kernel_pack_and_latched_error(void)
{
	struct mock_driver drv;
	struct cinderd_cuda_ops ops;
	init_mock_ops(&drv, &ops);

	struct cinderd_cuda_device *dev = NULL;
	struct srv_ctx sc;
	pthread_t thr;
	CHECK(start_harness(&drv, &ops, &dev, &sc, &thr) == 0, "start_harness");

	uint8_t elf[160];
	size_t elf_len = 0;
	build_synthetic_elf64(elf, &elf_len);

	void *mod = NULL;
	CHECK(cinder_cuda_module_load_data(&mod, elf) == 0 && mod != NULL, "module_load_data");
	CHECK(drv.live_modules == 1, "live_modules == 1");

	void *fn = NULL;
	CHECK(cinder_cuda_module_get_function(&fn, mod, "missing_kernel") == -CINDER_LX_ENOENT,
	      "missing kernel");
	CHECK(cinder_cuda_module_get_function(&fn, mod, "test_gemm") == 0 && fn != NULL,
	      "get_function");

	uint64_t arg_ptr = 0x123456789ABCDEF0ULL;
	uint32_t arg_n   = 4096u;
	float    arg_s   = 2.5f;
	void *params[]   = { &arg_ptr, &arg_n, &arg_s };

	void *stream = NULL, *ev = NULL;
	CHECK(cinder_cuda_stream_create_with_flags(&stream, 0) == 0, "stream_create");
	CHECK(cinder_cuda_event_create_with_flags(&ev, 0) == 0, "event_create");

	CHECK(cinder_cuda_module_launch_kernel(fn, 8, 2, 1, 128, 1, 1, 1024,
					       stream, params, NULL) == 0,
	      "launch_kernel");
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "event_record");
	CHECK(cinder_cuda_event_synchronize(ev) == 0, "event_sync");

	CHECK(drv.nlaunches == 1, "1 launch recorded");
	CHECK(strcmp(drv.launches[0].kernel_name, "test_gemm") == 0, "kernel name");
	CHECK(drv.launches[0].gx == 8 && drv.launches[0].gy == 2 && drv.launches[0].bx == 128,
	      "grid/block");
	CHECK(drv.launches[0].dyn_smem == 1024, "dyn_smem");
	CHECK(drv.launches[0].params_len == 20, "packed params_len == 20");
	uint64_t got_ptr = 0;
	uint32_t got_n = 0, got_pad = 0xFFFFFFFFu;
	float got_s = 0.0f;
	memcpy(&got_ptr, drv.launches[0].params + 0, 8);
	memcpy(&got_n,   drv.launches[0].params + 8, 4);
	memcpy(&got_pad, drv.launches[0].params + 12, 4);
	memcpy(&got_s,   drv.launches[0].params + 16, 4);
	CHECK(got_ptr == arg_ptr && got_n == arg_n && got_pad == 0 && got_s == arg_s,
	      "packed parameter values & zero gap");

	/* NOREPLY failure latches and surfaces on next event_synchronize */
	drv.fail_next_launch = true;
	drv.fail_launch_err  = -CINDER_LX_EIO;
	CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0,
	      "noreply launch returns 0 immediately");
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "noreply event_record");
	CHECK(cinder_cuda_event_synchronize(ev) == -CINDER_LX_EIO,
	      "latched NOREPLY error surfaced on event_synchronize");
	CHECK(cinder_cuda_event_synchronize(ev) == 0,
	      "latched error cleared after being surfaced");

	CHECK(cinder_cuda_event_destroy(ev) == 0, "event_destroy");
	CHECK(cinder_cuda_stream_destroy(stream) == 0, "stream_destroy");
	CHECK(cinder_cuda_module_unload(mod) == 0, "module_unload");

	stop_harness(dev, thr);
	CHECK(drv.live_modules == 0 && drv.live_kernels == 0, "module/kernel cleanup");
}

static void run_graph_test(bool driver_supported)
{
	struct mock_driver drv;
	struct cinderd_cuda_ops ops;
	init_mock_ops(&drv, &ops);
	drv.graph_supported = driver_supported;

	struct cinderd_cuda_device *dev = NULL;
	struct srv_ctx sc;
	pthread_t thr;
	CHECK(start_harness(&drv, &ops, &dev, &sc, &thr) == 0, "start_harness");

	uint8_t elf[160];
	size_t elf_len = 0;
	build_synthetic_elf64(elf, &elf_len);
	void *d_src = NULL, *d_dst = NULL;
	void *mod = NULL, *fn = NULL, *stream = NULL, *ev = NULL;
	CHECK(cinder_cuda_malloc(&d_src, 256) == 0, "malloc d_src");
	CHECK(cinder_cuda_malloc(&d_dst, 256) == 0, "malloc d_dst");
	CHECK(cinder_cuda_module_load_data_ex(&mod, elf, elf_len) == 0, "module_load_data_ex");
	CHECK(cinder_cuda_module_get_function(&fn, mod, "decode_step") == 0, "get_function");
	CHECK(cinder_cuda_stream_create_with_flags(&stream, 0) == 0, "stream_create");
	CHECK(cinder_cuda_event_create_with_flags(&ev, 0) == 0, "event_create");

	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture");
	/* Leading MEMSET + DTOD before first LAUNCH */
	CHECK(cinder_cuda_memset_async(d_src, 0x2B, 64, stream) == 0, "captured leading memset");
	CHECK(cinder_cuda_memcpy_async(d_dst, d_src, 64, 3, stream) == 0, "captured leading dtod");
	for (uint32_t step = 0; step < 3; step++) {
		uint64_t p = 0xABC000ULL + step;
		uint32_t n = 100u + step;
		float    s = (float)step + 1.0f;
		void *params[] = { &p, &n, &s };
		CHECK(cinder_cuda_module_launch_kernel(fn, 1 + step, 1, 1, 64, 1, 1, 0,
						       stream, params, NULL) == 0,
		      "captured launch");
	}
	/* Capture must execute zero daemon RPCs before first graph_launch */
	CHECK(drv.nlaunches == 0 && drv.graph_begin_calls == 0 &&
	      drv.graph_end_calls == 0 && drv.dtod_calls == 0 && drv.memset_calls == 0,
	      "zero daemon RPCs during capture");

	void *graph = NULL, *exec = NULL;
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == 0 && graph != NULL, "end_capture");
	CHECK(drv.graph_begin_calls == 0 && drv.graph_end_calls == 0, "zero daemon RPCs at end_capture");
	CHECK(cinder_cuda_graph_instantiate(&exec, graph, NULL, NULL, 0) == 0 && exec != NULL,
	      "graph_instantiate");
	/* Destroy source graph right after instantiate (exact HipGraphDecodeCache pattern) */
	CHECK(cinder_cuda_graph_destroy(graph) == 0, "graph_destroy before launch");

	/* Launch #1: seals via GRAPH_END (executes launch #1 ONCE, zero GRAPH_LAUNCH RPCs) */
	CHECK(cinder_cuda_graph_launch(exec, stream) == 0, "graph_launch 1");
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "event_record after launch 1");
	CHECK(cinder_cuda_event_synchronize(ev) == 0, "event_sync after launch 1");
	CHECK(drv.nlaunches == 3, "launch 1 executed exactly once (got %zu)", drv.nlaunches);
	CHECK(drv.memset_calls == 1 && drv.dtod_calls == 1, "leading ops ran once on launch 1");
	if (driver_supported) {
		CHECK(drv.graph_begin_calls == 1 && drv.graph_end_calls == 1,
		      "driver graph begin/end once on launch 1");
		CHECK(drv.graph_launch_calls == 0, "no extra GRAPH_LAUNCH on launch 1");
		CHECK(drv.live_graphs == 1, "driver graph stays alive while exec holds ref");
	} else {
		CHECK(drv.graph_begin_calls == 1 && drv.graph_end_calls == 0,
		      "fallback probed GRAPH_BEGIN once");
		CHECK(drv.live_graphs == 0, "fallback has no live driver graph");
	}

	/* Launch #2: leading ops + GRAPH_LAUNCH (driver) or NOREPLY burst (fallback) */
	CHECK(cinder_cuda_graph_launch(exec, stream) == 0, "graph_launch 2");
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "event_record");
	CHECK(cinder_cuda_event_synchronize(ev) == 0, "event_sync");

	CHECK(drv.nlaunches == 6, "expected 6 total launches (got %zu)", drv.nlaunches);
	CHECK(drv.memset_calls == 2 && drv.dtod_calls == 2, "leading ops ran on launch 2");
	for (size_t i = 0; i < 6; i++)
		CHECK(drv.launches[i].gx == 1u + (uint32_t)(i % 3u), "replay %zu gx", i);
	if (driver_supported)
		CHECK(drv.graph_launch_calls == 1, "driver graph_launch_calls == 1 after 2 launches");

	uint8_t out[64] = {0};
	CHECK(cinder_cuda_memcpy_async(out, d_dst, 64, 2, stream) == 0, "dtoh verify");
	CHECK(out[0] == 0x2Bu && out[63] == 0x2Bu, "leading memset+dtod reached dst");

	CHECK(cinder_cuda_graph_exec_destroy(exec) == 0, "graph_exec_destroy");
	CHECK(cinder_cuda_event_destroy(ev) == 0, "event_destroy");
	CHECK(cinder_cuda_stream_destroy(stream) == 0, "stream_destroy");
	CHECK(cinder_cuda_module_unload(mod) == 0, "module_unload");
	CHECK(cinder_cuda_free(d_dst) == 0, "free d_dst");
	CHECK(cinder_cuda_free(d_src) == 0, "free d_src");

	stop_harness(dev, thr);
	CHECK(drv.live_graphs == 0 && drv.live_modules == 0, "graph/module cleanup");
}

static void test_graph_interleaved_and_invalid_capture(void)
{
	struct mock_driver drv;
	struct cinderd_cuda_ops ops;
	init_mock_ops(&drv, &ops);
	drv.graph_supported = true;

	struct cinderd_cuda_device *dev = NULL;
	struct srv_ctx sc;
	pthread_t thr;
	CHECK(start_harness(&drv, &ops, &dev, &sc, &thr) == 0, "start_harness");

	uint8_t elf[160];
	size_t elf_len = 0;
	build_synthetic_elf64(elf, &elf_len);
	void *d_a = NULL, *d_b = NULL, *mod = NULL, *fn = NULL, *stream = NULL, *ev = NULL;
	CHECK(cinder_cuda_malloc(&d_a, 256) == 0, "malloc d_a");
	CHECK(cinder_cuda_malloc(&d_b, 256) == 0, "malloc d_b");
	CHECK(cinder_cuda_module_load_data(&mod, elf) == 0, "module_load");
	CHECK(cinder_cuda_module_get_function(&fn, mod, "step") == 0, "get_function");
	CHECK(cinder_cuda_stream_create_with_flags(&stream, 0) == 0, "stream_create");
	CHECK(cinder_cuda_event_create_with_flags(&ev, 0) == 0, "event_create");

	/* (a) Interleaved LAUNCH + MEMSET + LAUNCH + DTOD + LAUNCH forces client replay */
	uint64_t p = 0x1000ULL;
	uint32_t n = 42u;
	float    s = 1.5f;
	void *params[] = { &p, &n, &s };
	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture interleaved");
	CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0, "launch 1");
	CHECK(cinder_cuda_memset_async(d_a, 0x7Cu, 64, stream) == 0, "interleaved memset");
	CHECK(cinder_cuda_module_launch_kernel(fn, 2, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0, "launch 2");
	CHECK(cinder_cuda_memcpy_async(d_b, d_a, 64, 3, stream) == 0, "interleaved dtod");
	CHECK(cinder_cuda_module_launch_kernel(fn, 3, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0, "launch 3");
	CHECK(drv.nop_seq == 0, "zero daemon ops during interleaved capture");

	void *graph = NULL, *exec = NULL;
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == 0 && graph != NULL, "end_capture interleaved");
	CHECK(cinder_cuda_graph_instantiate(&exec, graph, NULL, NULL, 0) == 0, "instantiate interleaved");
	CHECK(cinder_cuda_graph_destroy(graph) == 0, "destroy graph interleaved");

	CHECK(cinder_cuda_graph_launch(exec, stream) == 0, "interleaved launch 1");
	CHECK(cinder_cuda_graph_launch(exec, stream) == 0, "interleaved launch 2");
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "event_record");
	CHECK(cinder_cuda_event_synchronize(ev) == 0, "event_sync");

	CHECK(drv.graph_begin_calls == 0 && drv.live_graphs == 0,
	      "interleaved graph skipped driver capture");
	CHECK(drv.nlaunches == 6 && drv.memset_calls == 2 && drv.dtod_calls == 2,
	      "interleaved replay executed all ops twice");
	const int expected_seq[5] = { 1, 3, 1, 2, 1 };
	CHECK(drv.nop_seq == 10, "expected 10 ops (got %zu)", drv.nop_seq);
	for (size_t i = 0; i < 10; i++)
		CHECK(drv.op_seq[i] == expected_seq[i % 5u], "op_seq[%zu] mismatch", i);

	uint8_t out[64] = {0};
	CHECK(cinder_cuda_memcpy_async(out, d_b, 64, 2, stream) == 0, "dtoh interleaved");
	CHECK(out[0] == 0x7Cu && out[63] == 0x7Cu, "interleaved memset+dtod content");
	CHECK(cinder_cuda_graph_exec_destroy(exec) == 0, "destroy exec interleaved");

	/* (b) Unsupported H2D / D2H / event_synchronize mid-capture invalidates capture */
	uint8_t host_buf[32] = {1};
	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture h2d");
	CHECK(cinder_cuda_memcpy_async(d_a, host_buf, sizeof(host_buf), 1, stream) == -CINDER_LX_EOPNOTSUPP,
	      "h2d rejected during capture");
	graph = NULL;
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == -CINDER_LX_EOPNOTSUPP && graph == NULL,
	      "end_capture fails cleanly after h2d");

	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture dtoh");
	CHECK(cinder_cuda_memcpy_async(host_buf, d_a, sizeof(host_buf), 2, stream) == -CINDER_LX_EOPNOTSUPP,
	      "dtoh rejected during capture");
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == -CINDER_LX_EOPNOTSUPP && graph == NULL,
	      "end_capture fails cleanly after dtoh");

	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture evsync");
	CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0, "launch before evsync");
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "event_record during capture");
	CHECK(cinder_cuda_event_synchronize(ev) == -CINDER_LX_EOPNOTSUPP,
	      "event_synchronize rejected mid-capture");
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == -CINDER_LX_EOPNOTSUPP && graph == NULL,
	      "end_capture fails cleanly after event_synchronize");

	/* Stream must remain clean and reusable after invalidated capture */
	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture after invalid");
	CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0, "launch after invalid");
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == 0 && graph != NULL, "end_capture clean");
	CHECK(cinder_cuda_graph_destroy(graph) == 0, "destroy clean graph");

	CHECK(cinder_cuda_event_destroy(ev) == 0, "event_destroy");
	CHECK(cinder_cuda_stream_destroy(stream) == 0, "stream_destroy");
	CHECK(cinder_cuda_module_unload(mod) == 0, "module_unload");
	CHECK(cinder_cuda_free(d_b) == 0, "free d_b");
	CHECK(cinder_cuda_free(d_a) == 0, "free d_a");

	stop_harness(dev, thr);
	CHECK(drv.live_graphs == 0 && drv.live_modules == 0, "cleanup");
}

static void test_graph_end_latched_error_no_leak(void)
{
	struct mock_driver drv;
	struct cinderd_cuda_ops ops;
	init_mock_ops(&drv, &ops);
	drv.graph_supported = true;

	struct cinderd_cuda_device *dev = NULL;
	struct srv_ctx sc;
	pthread_t thr;
	CHECK(start_harness(&drv, &ops, &dev, &sc, &thr) == 0, "start_harness");

	uint8_t elf[160];
	size_t elf_len = 0;
	build_synthetic_elf64(elf, &elf_len);
	void *mod = NULL, *fn = NULL, *stream = NULL;
	CHECK(cinder_cuda_module_load_data(&mod, elf) == 0, "module_load");
	CHECK(cinder_cuda_module_get_function(&fn, mod, "k") == 0, "get_function");
	void *ev = NULL;
	CHECK(cinder_cuda_stream_create_with_flags(&stream, 0) == 0, "stream_create");
	CHECK(cinder_cuda_event_create_with_flags(&ev, 0) == 0, "event_create");

	uint64_t p = 0x1234ULL;
	uint32_t n = 8u;
	float    s = 1.0f;
	void *params[] = { &p, &n, &s };
	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture");
	CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0, "captured launch");
	void *graph = NULL, *exec = NULL;
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == 0, "end_capture");
	CHECK(cinder_cuda_graph_instantiate(&exec, graph, NULL, NULL, 0) == 0, "instantiate");
	CHECK(cinder_cuda_graph_destroy(graph) == 0, "destroy graph");

	/* Force NOREPLY launch failure inside first graph_launch capture */
	drv.fail_next_launch = true;
	drv.fail_launch_err  = -CINDER_LX_EIO;
	CHECK(cinder_cuda_graph_launch(exec, stream) == -CINDER_LX_EIO,
	      "GRAPH_END surfaces latched NOREPLY error");
	CHECK(drv.live_graphs == 0, "GRAPH_END did not leak driver graph on latched error");
	CHECK(cinder_cuda_event_record(ev, stream) == 0, "event_record");
	CHECK(cinder_cuda_event_synchronize(ev) == 0, "latched_err was drained by GRAPH_END");

	CHECK(cinder_cuda_graph_exec_destroy(exec) == 0, "exec_destroy");
	CHECK(cinder_cuda_event_destroy(ev) == 0, "event_destroy");
	CHECK(cinder_cuda_stream_destroy(stream) == 0, "stream_destroy");
	CHECK(cinder_cuda_module_unload(mod) == 0, "module_unload");

	stop_harness(dev, thr);
}

static void test_disconnect_leak_cleanup(void)
{
	struct mock_driver drv;
	struct cinderd_cuda_ops ops;
	init_mock_ops(&drv, &ops);
	drv.graph_supported = true;

	struct cinderd_cuda_device *dev = NULL;
	struct srv_ctx sc;
	pthread_t thr;
	CHECK(start_harness(&drv, &ops, &dev, &sc, &thr) == 0, "start_harness");

	void *d_a = NULL, *mod = NULL, *fn = NULL, *stream = NULL, *ev = NULL;
	void *graph = NULL, *exec = NULL;
	uint8_t elf[160];
	size_t elf_len = 0;
	build_synthetic_elf64(elf, &elf_len);

	CHECK(cinder_cuda_malloc(&d_a, 4096) == 0, "malloc");
	CHECK(cinder_cuda_module_load_data(&mod, elf) == 0, "module_load");
	CHECK(cinder_cuda_module_get_function(&fn, mod, "k") == 0, "get_function");
	CHECK(cinder_cuda_stream_create_with_flags(&stream, 0) == 0, "stream_create");
	CHECK(cinder_cuda_event_create_with_flags(&ev, 0) == 0, "event_create");
	uint64_t p = 0x1000ULL;
	uint32_t n = 4u;
	float    s = 1.0f;
	void *params[] = { &p, &n, &s };
	CHECK(cinder_cuda_stream_begin_capture(stream, 1) == 0, "begin_capture");
	CHECK(cinder_cuda_module_launch_kernel(fn, 1, 1, 1, 32, 1, 1, 0,
					       stream, params, NULL) == 0, "capture launch");
	CHECK(cinder_cuda_stream_end_capture(stream, &graph) == 0, "end_capture");
	CHECK(cinder_cuda_graph_instantiate(&exec, graph, NULL, NULL, 0) == 0, "instantiate");
	CHECK(cinder_cuda_graph_destroy(graph) == 0, "graph_destroy");
	CHECK(cinder_cuda_graph_launch(exec, stream) == 0, "graph_launch");

	CHECK(drv.live_allocs == 1 && drv.live_modules == 1 &&
	      drv.live_kernels == 1 && drv.live_events == 1 && drv.live_graphs == 1,
	      "all resources live before abrupt disconnect");

	/* Abruptly drop client socket without freeing any handle */
	stop_harness(dev, thr);
	cinder_cuda_graph_exec_destroy(exec);

	CHECK(drv.stream_sync_calls >= 2, "client_destroy synced default + client streams");
	CHECK(drv.live_allocs == 0 && drv.live_modules == 0 && drv.live_kernels == 0 &&
	      drv.live_streams == 0 && drv.live_events == 0 && drv.live_graphs == 0,
	      "disconnect freed all leaked client resources");
}

static void test_telemetry_power_and_bounds(void)
{
	struct mock_driver drv;
	struct cinderd_cuda_ops ops;
	init_mock_ops(&drv, &ops);
	drv.sensors.gpu_temp_ok    = true;
	drv.sensors.gpu_temp_c     = 61.5;
	drv.sensors.power_ok       = true;
	drv.sensors.gpu_power_mw   = 285400;
	drv.sensors.limit_ok       = true;
	drv.sensors.power_limit_mw = 350000;
	drv.sensors.clock_ok       = false; /* must leave SCLK/MCLK bits clear */
	drv.sensors.util_ok        = true;
	drv.sensors.gpu_busy_pct   = 77;

	struct cinderd_cuda_device *dev = NULL;
	struct srv_ctx sc;
	pthread_t thr;
	struct cinderd_cuda_config cfg = {
		.vendor_id   = 0x10deu,
		.device_id   = 0x2204u,
		.revision_id = 0xa1u,
	};
	CHECK(cinderd_cuda_create(&ops, &cfg, &dev) == 0, "cuda_create");

	int sv[2];
	CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair");
	memset(&sc, 0, sizeof(sc));
	sc.fd  = sv[0];
	sc.dev = dev;
	CHECK(pthread_create(&thr, NULL, srv_thread_main, &sc) == 0, "pthread_create");

	struct cinder_client *cli = NULL;
	struct cinder_client_opts copts = {
		.flags      = CINDER_CLIENT_ADOPT_FD,
		.adopted_fd = sv[1],
	};
	CHECK(cinder_client_open(&copts, &cli) == 0, "client_open");

	/* Allocate 1 MiB so telemetry reports vram_used_bytes > 0 */
	struct cinder_cuda_malloc_req mreq = { .nbytes = 1048576u };
	struct cinder_cuda_malloc_resp mresp = {0};
	CHECK(cinder_client_call(cli, CINDER_OP_CUDA_MALLOC, &mreq, sizeof(mreq),
				 &mresp, sizeof(mresp)) == 0, "malloc");

	struct cinder_telemetry_resp tel;
	memset(&tel, 0, sizeof(tel));
	CHECK(cinder_client_call(cli, CINDER_OP_TELEMETRY, NULL, 0, &tel, sizeof(tel)) == 0,
	      "telemetry");
	CHECK(tel.vendor_id == 0x10deu && tel.device_id == 0x2204u && tel.revision_id == 0xa1u,
	      "pci identity in telemetry");
	CHECK(tel.gpu_temp_mc == 61500, "temp_mc == 61500 (got %d)", tel.gpu_temp_mc);
	CHECK(tel.gpu_power_w == 285u && tel.power_cap_w == 350u, "power/cap");
	CHECK(tel.gpu_load_pct == 77u, "load_pct");
	CHECK(tel.vram_used_bytes == 1048576u, "vram_used_bytes");
	uint32_t expected_mask = CINDER_SENSOR_TEMP_VALID | CINDER_SENSOR_POWER_VALID |
				 CINDER_SENSOR_POWER_CAP_VALID | CINDER_SENSOR_LOAD_VALID |
				 CINDER_SENSOR_MEM_VALID;
	CHECK(tel.sensor_valid_mask == expected_mask,
	      "sensor_valid_mask 0x%x != 0x%x", tel.sensor_valid_mask, expected_mask);

	struct cinder_power_state_resp ps;
	CHECK(cinder_client_call(cli, CINDER_OP_POWER_GET, NULL, 0, &ps, sizeof(ps)) == 0,
	      "power_get");
	CHECK(ps.power_now_w == 285u && ps.power_limit_current_w == 350u, "power_get values");
	CHECK((ps.caps_mask & CINDER_POWER_CAP_POWER_NOW) != 0 &&
	      (ps.caps_mask & CINDER_POWER_CAP_POWER_LIMIT) == 0, "read-only power caps");

	struct cinder_power_set_req pset = {0};
	CHECK(cinder_client_call(cli, CINDER_OP_POWER_SET, &pset, sizeof(pset),
				 &ps, sizeof(ps)) == -CINDER_LX_EOPNOTSUPP,
	      "power_set returns EOPNOTSUPP");

	/* Bounds validation: num_params > CINDER_CUDA_MAX_KERNEL_PARAMS */
	uint8_t elf[160];
	size_t elf_len = 0;
	build_synthetic_elf64(elf, &elf_len);
	struct cinder_cuda_module_load_req mlreq = { .nbytes = elf_len };
	struct cinder_cuda_handle_resp mlresp = {0};
	struct cinder_rpc_req rpc = {
		.op        = CINDER_OP_CUDA_MODULE_LOAD,
		.part0     = &mlreq,
		.part0_len = sizeof(mlreq),
		.part1     = elf,
		.part1_len = (uint32_t)elf_len,
	};
	struct cinder_rpc_reply rep = {
		.part0     = (uint8_t *)&mlresp,
		.part0_cap = sizeof(mlresp),
	};
	CHECK(cinder_client_call_ex(cli, &rpc, &rep) == 0 && rep.status == 0, "mod load");

	drv.bad_num_params = true;
	struct cinder_cuda_get_kernel_req gkreq = {
		.module_id = mlresp.handle,
		.name_len  = 1,
	};
	struct cinder_cuda_get_kernel_resp gkresp;
	struct cinder_rpc_req gkrpc = {
		.op        = CINDER_OP_CUDA_GET_KERNEL,
		.part0     = &gkreq,
		.part0_len = sizeof(gkreq),
		.part1     = "k",
		.part1_len = 1,
	};
	struct cinder_rpc_reply gkrep = {
		.part0     = (uint8_t *)&gkresp,
		.part0_cap = sizeof(gkresp),
	};
	CHECK(cinder_client_call_ex(cli, &gkrpc, &gkrep) == 0 &&
	      gkrep.status == -CINDER_LX_EINVAL, "reject num_params > 64");

	/* Bounds validation: HTOD nbytes > CINDER_CUDA_MAX_CHUNK_BYTES */
	struct cinder_cuda_memcpy_htod_req bad_htod = {
		.stream_id  = 0,
		.dst_devptr = mresp.devptr,
		.nbytes     = (uint64_t)CINDER_CUDA_MAX_CHUNK_BYTES + 1ULL,
	};
	CHECK(cinder_client_call(cli, CINDER_OP_CUDA_MEMCPY_HTOD,
				 &bad_htod, sizeof(bad_htod), NULL, 0) == -CINDER_LX_EINVAL,
	      "reject oversized HTOD");

	cinder_client_close(cli);
	pthread_join(thr, NULL);
	cinderd_cuda_destroy(dev);
}

int main(void)
{
	test_info_mem_and_chunked_transfers();
	test_module_kernel_pack_and_latched_error();
	run_graph_test(false);
	run_graph_test(true);
	test_graph_interleaved_and_invalid_capture();
	test_graph_end_latched_error_no_leak();
	test_disconnect_leak_cleanup();
	test_telemetry_power_and_bounds();

	if (g_failures == 0) {
		printf("test_cinder_cuda_wire: ALL TESTS PASSED\n");
		return 0;
	}
	fprintf(stderr, "test_cinder_cuda_wire: %d FAILURES\n", g_failures);
	return 1;
}
