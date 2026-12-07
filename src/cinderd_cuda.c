/*
 * Cinder: cinderd_cuda.c
 *
 * NVIDIA / libtinynv daemon backend implementing Cinder Wire v2 CUDA opcodes
 * (0x300..0x315), isolated per-client resource tables, NOREPLY async error
 * latching, telemetry, and read-only power queries.
 */

#include "cinderd_cuda.h"

#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if CINDER_WITH_CUDA
#include "cinder_firmware.h"
#include "tinynv.h"
#endif

#define CINDER_CUDA_MAX_KERNEL_NAME_LEN 4096u
#define CINDER_CUDA_MAX_LAUNCH_PARAMS   (64u * 1024u)

struct cuda_alloc_rec {
	uint64_t devptr;
	uint64_t nbytes;
};

struct cuda_module_rec {
	uint64_t id;
	void    *drv_mod;
};

struct cuda_kernel_rec {
	uint64_t id;
	uint64_t module_id;
	void    *drv_kernel;
};

struct cuda_stream_rec {
	uint64_t id;
	void    *drv_stream;
};

struct cuda_event_rec {
	uint64_t id;
	void    *drv_event;
};

struct cuda_graph_rec {
	uint64_t id;
	uint64_t stream_id;
	void    *drv_graph;
};

struct cinder_cuda_client {
	struct cinderd_cuda_device *dev;
	void                       *default_stream;
	int32_t                     latched_err;
	uint64_t                    next_id;

	struct cuda_alloc_rec      *allocs;
	size_t                      nallocs;
	size_t                      cap_allocs;

	struct cuda_module_rec     *modules;
	size_t                      nmodules;
	size_t                      cap_modules;

	struct cuda_kernel_rec     *kernels;
	size_t                      nkernels;
	size_t                      cap_kernels;

	struct cuda_stream_rec     *streams;
	size_t                      nstreams;
	size_t                      cap_streams;

	struct cuda_event_rec      *events;
	size_t                      nevents;
	size_t                      cap_events;

	struct cuda_graph_rec      *graphs;
	size_t                      ngraphs;
	size_t                      cap_graphs;
};

struct cinderd_cuda_device {
	const struct cinderd_cuda_ops *ops;
	pthread_mutex_t                lock;
	struct cinder_cuda_info_resp   info;
	void                          *internal_stream;
	uint16_t                       pci_vendor_id;
	uint16_t                       pci_device_id;
	uint8_t                        pci_revision_id;
};

/* ------------------------------------------------------------------------- */
/* Generic array helpers                                                     */
/* ------------------------------------------------------------------------- */

static bool grow_array(void **arr, size_t *cap, size_t elem_sz)
{
	size_t new_cap = (*cap == 0) ? 8u : (*cap * 2u);
	if (new_cap > SIZE_MAX / elem_sz)
		return false;
	void *p = realloc(*arr, new_cap * elem_sz);
	if (!p)
		return false;
	*arr = p;
	*cap = new_cap;
	return true;
}

static bool range_contains(uint64_t base, uint64_t len, uint64_t addr, uint64_t span)
{
	if (addr < base)
		return false;
	uint64_t off = addr - base;
	if (off > len)
		return false;
	return span <= (len - off);
}

static struct cuda_alloc_rec *find_alloc_exact(struct cinder_cuda_client *c, uint64_t devptr)
{
	for (size_t i = 0; i < c->nallocs; i++) {
		if (c->allocs[i].devptr == devptr)
			return &c->allocs[i];
	}
	return NULL;
}

static bool client_owns_span(const struct cinder_cuda_client *c, uint64_t addr, uint64_t span)
{
	if (span == 0)
		return true;
	for (size_t i = 0; i < c->nallocs; i++) {
		if (range_contains(c->allocs[i].devptr, c->allocs[i].nbytes, addr, span))
			return true;
	}
	return false;
}

static struct cuda_module_rec *find_module(struct cinder_cuda_client *c, uint64_t id)
{
	for (size_t i = 0; i < c->nmodules; i++) {
		if (c->modules[i].id == id)
			return &c->modules[i];
	}
	return NULL;
}

static struct cuda_kernel_rec *find_kernel(struct cinder_cuda_client *c, uint64_t id)
{
	for (size_t i = 0; i < c->nkernels; i++) {
		if (c->kernels[i].id == id)
			return &c->kernels[i];
	}
	return NULL;
}

static struct cuda_stream_rec *find_stream(struct cinder_cuda_client *c, uint64_t id)
{
	for (size_t i = 0; i < c->nstreams; i++) {
		if (c->streams[i].id == id)
			return &c->streams[i];
	}
	return NULL;
}

static struct cuda_event_rec *find_event(struct cinder_cuda_client *c, uint64_t id)
{
	for (size_t i = 0; i < c->nevents; i++) {
		if (c->events[i].id == id)
			return &c->events[i];
	}
	return NULL;
}

static struct cuda_graph_rec *find_graph(struct cinder_cuda_client *c, uint64_t id)
{
	for (size_t i = 0; i < c->ngraphs; i++) {
		if (c->graphs[i].id == id)
			return &c->graphs[i];
	}
	return NULL;
}

static int resolve_stream(struct cinder_cuda_client *c, uint64_t stream_id, void **out)
{
	if (stream_id == 0) {
		*out = c->default_stream;
		return 0;
	}
	struct cuda_stream_rec *s = find_stream(c, stream_id);
	if (!s)
		return -CINDER_LX_EINVAL;
	*out = s->drv_stream;
	return 0;
}

static void purge_module_kernels(struct cinder_cuda_client *c, uint64_t module_id)
{
	const struct cinderd_cuda_ops *ops = c->dev->ops;
	size_t w = 0;
	for (size_t i = 0; i < c->nkernels; i++) {
		if (c->kernels[i].module_id == module_id) {
			if (ops->kernel_release && c->kernels[i].drv_kernel)
				ops->kernel_release(ops->ctx, c->kernels[i].drv_kernel);
		} else {
			c->kernels[w++] = c->kernels[i];
		}
	}
	c->nkernels = w;
}

/* ------------------------------------------------------------------------- */
/* libtinynv driver adapter (when CINDER_WITH_CUDA=1)                        */
/* ------------------------------------------------------------------------- */

#if CINDER_WITH_CUDA

static tinynv_device_t g_tnv_dev = NULL;

static int tinynv_status_to_lx(tinynv_status_t st)
{
	switch (st) {
	case TINYNV_OK:              return 0;
	case TINYNV_ERR_NODEV:       return -CINDER_LX_ENODEV;
	case TINYNV_ERR_OOM:         return -CINDER_LX_ENOMEM;
	case TINYNV_ERR_INVALID:     return -CINDER_LX_EINVAL;
	case TINYNV_ERR_UNSUPPORTED: return -CINDER_LX_EOPNOTSUPP;
	case TINYNV_ERR_LAUNCH:      return -CINDER_LX_EIO;
	case TINYNV_ERR_DRIVER:      return -CINDER_LX_EIO;
	}
	return -CINDER_LX_EIO;
}

static int setup_tinynv_env(const struct cinderd_cuda_config *cfg)
{
	const char *override_fw = (cfg && cfg->firmware_dir && cfg->firmware_dir[0])
					  ? cfg->firmware_dir
					  : NULL;
	const char *env_nv_fw = getenv("CINDER_NVIDIA_FIRMWARE_DIR");
	char fw_dir[1024];
	int frc = -ENOENT;
	if (override_fw) {
		frc = cinder_nvidia_firmware_resolve_dir(override_fw, NULL, NULL,
							 fw_dir, sizeof(fw_dir));
	} else if (env_nv_fw && env_nv_fw[0]) {
		frc = cinder_nvidia_firmware_resolve_dir(NULL, env_nv_fw, NULL,
							 fw_dir, sizeof(fw_dir));
	} else {
		const char *env_shared_fw = getenv("CINDER_FIRMWARE_DIR");
		if (env_shared_fw && env_shared_fw[0]) {
			frc = cinder_nvidia_firmware_resolve_dir(env_shared_fw, NULL, NULL,
								 fw_dir, sizeof(fw_dir));
		}
		if (frc != 0) {
			frc = cinder_nvidia_firmware_resolve_dir(NULL, NULL, NULL,
								 fw_dir, sizeof(fw_dir));
		}
	}
	if (frc != 0) {
		fprintf(stderr,
			"[cinderd-cuda] NVIDIA GSP firmware directory not found (%s); "
			"set CINDER_NVIDIA_FIRMWARE_DIR or pass --firmware-dir\n",
			strerror(-frc));
		return -CINDER_LX_ENOENT;
	}
	if (setenv("TINYNV_FW_DIR", fw_dir, 1) != 0)
		return -CINDER_LX_ENOMEM;
	fprintf(stderr, "[cinderd-cuda] NVIDIA firmware dir: %s\n", fw_dir);

	if (cfg && cfg->tinygpu_sock && cfg->tinygpu_sock[0]) {
		if (setenv("TINYNV_SOCKET", cfg->tinygpu_sock, 1) != 0)
			return -CINDER_LX_ENOMEM;
	}
	if (!getenv("TINYNV_GRAPH_RESIDENT")) {
		if (setenv("TINYNV_GRAPH_RESIDENT", "1", 0) != 0)
			return -CINDER_LX_ENOMEM;
	}
	return 0;
}

static int tnv_op_init(void *ctx)
{
	(void)ctx;
	tinynv_status_t st = tinynv_init();
	if (st != TINYNV_OK) {
		fprintf(stderr, "[cinderd-cuda] tinynv_init failed: %s\n", tinynv_last_error());
		return tinynv_status_to_lx(st);
	}
	if (tinynv_device_count() < 1) {
		fprintf(stderr, "[cinderd-cuda] tinynv_device_count() == 0\n");
		return -CINDER_LX_ENODEV;
	}
	st = tinynv_device_get(&g_tnv_dev, 0);
	if (st != TINYNV_OK) {
		fprintf(stderr, "[cinderd-cuda] tinynv_device_get(0) failed: %s\n",
			tinynv_last_error());
		return tinynv_status_to_lx(st);
	}
	return 0;
}

static void tnv_op_shutdown(void *ctx)
{
	(void)ctx;
	g_tnv_dev = NULL;
}

static int tnv_op_get_props(void *ctx, struct cinder_cuda_info_resp *out)
{
	(void)ctx;
	tinynv_device_props_t p;
	tinynv_status_t st = tinynv_device_props(g_tnv_dev, &p);
	if (st != TINYNV_OK) {
		fprintf(stderr, "[cinderd-cuda] tinynv_device_props failed: %s\n",
			tinynv_last_error());
		return tinynv_status_to_lx(st);
	}
	memset(out, 0, sizeof(*out));
	out->cc_major              = (uint32_t)(p.cc_major > 0 ? p.cc_major : 0);
	out->cc_minor              = (uint32_t)(p.cc_minor >= 0 ? p.cc_minor : 0);
	out->sm_count              = (uint32_t)(p.sm_count > 0 ? p.sm_count : 0);
	out->warp_size             = (uint32_t)(p.warp_size > 0 ? p.warp_size : 32);
	out->max_threads_per_block = (uint32_t)(p.max_threads_per_block > 0 ? p.max_threads_per_block : 1024);
	out->max_shared_per_block  = (uint32_t)(p.max_shared_per_block > 0 ? p.max_shared_per_block : 49152);
	out->max_shared_per_sm     = (uint32_t)(p.max_shared_per_sm > 0 ? p.max_shared_per_sm : 0);
	out->total_mem             = (uint64_t)p.total_mem;
	snprintf(out->name, sizeof(out->name), "%s", p.name);
	return 0;
}

static int tnv_op_mem_info(void *ctx, uint64_t *free_bytes, uint64_t *total_bytes)
{
	(void)ctx;
	return tinynv_status_to_lx(tinynv_mem_info(g_tnv_dev, free_bytes, total_bytes));
}

static int tnv_op_malloc_dev(void *ctx, size_t nbytes, uint64_t *devptr_out)
{
	(void)ctx;
	tinynv_devptr_t dp = 0;
	tinynv_status_t st = tinynv_malloc(g_tnv_dev, nbytes, &dp);
	if (st == TINYNV_OK)
		*devptr_out = (uint64_t)dp;
	return tinynv_status_to_lx(st);
}

static int tnv_op_free_dev(void *ctx, uint64_t devptr)
{
	(void)ctx;
	return tinynv_status_to_lx(tinynv_free(g_tnv_dev, (tinynv_devptr_t)devptr));
}

static int tnv_op_memcpy_htod(void *ctx, void *stream, uint64_t dst, const void *src, size_t nbytes)
{
	(void)ctx;
	return tinynv_status_to_lx(
		tinynv_memcpy_htod((tinynv_stream_t)stream, (tinynv_devptr_t)dst, src, nbytes));
}

static int tnv_op_memcpy_dtoh(void *ctx, void *stream, void *dst, uint64_t src, size_t nbytes)
{
	(void)ctx;
	return tinynv_status_to_lx(
		tinynv_memcpy_dtoh((tinynv_stream_t)stream, dst, (tinynv_devptr_t)src, nbytes));
}

static int tnv_op_memcpy_dtod(void *ctx, void *stream, uint64_t dst, uint64_t src, size_t nbytes)
{
	(void)ctx;
	return tinynv_status_to_lx(
		tinynv_memcpy_dtod((tinynv_stream_t)stream, (tinynv_devptr_t)dst,
				   (tinynv_devptr_t)src, nbytes));
}

static int tnv_op_memset_dev(void *ctx, void *stream, uint64_t dst, uint32_t value, size_t nbytes)
{
	(void)ctx;
	return tinynv_status_to_lx(
		tinynv_memset((tinynv_stream_t)stream, (tinynv_devptr_t)dst, (int)value, nbytes));
}

static int tnv_op_module_load(void *ctx, const void *image, size_t len, void **mod_out)
{
	(void)ctx;
	tinynv_module_t m = NULL;
	tinynv_status_t st = tinynv_module_load(g_tnv_dev, image, len, &m);
	if (st == TINYNV_OK)
		*mod_out = m;
	return tinynv_status_to_lx(st);
}

static int tnv_op_module_unload(void *ctx, void *mod)
{
	(void)ctx;
	return tinynv_status_to_lx(tinynv_module_unload((tinynv_module_t)mod));
}

static int tnv_op_get_kernel(void *ctx, void *mod, const char *name,
			     void **kernel_out, struct cinder_cuda_get_kernel_resp *info_out)
{
	(void)ctx;
	tinynv_kernel_t k = NULL;
	tinynv_status_t st = tinynv_get_kernel((tinynv_module_t)mod, name, &k);
	if (st != TINYNV_OK)
		return (st == TINYNV_ERR_INVALID) ? -CINDER_LX_ENOENT : tinynv_status_to_lx(st);
	tinynv_kernel_info_t ki;
	st = tinynv_kernel_info(k, &ki);
	if (st != TINYNV_OK)
		return tinynv_status_to_lx(st);
	if (ki.num_params < 0 || (uint32_t)ki.num_params > CINDER_CUDA_MAX_KERNEL_PARAMS)
		return -CINDER_LX_EINVAL;

	memset(info_out, 0, sizeof(*info_out));
	info_out->num_params  = (uint32_t)ki.num_params;
	info_out->param_base  = (uint32_t)(ki.param_base > 0 ? ki.param_base : 0);
	info_out->regs        = (uint32_t)(ki.regs > 0 ? ki.regs : 0);
	info_out->static_smem = (uint32_t)(ki.static_smem > 0 ? ki.static_smem : 0);
	info_out->max_threads = (uint32_t)(ki.max_threads > 0 ? ki.max_threads : 0);
	for (int i = 0; i < ki.num_params; i++) {
		if (ki.params[i].offset < 0 || ki.params[i].size < 0)
			return -CINDER_LX_EINVAL;
		info_out->params[i].offset = (uint32_t)ki.params[i].offset;
		info_out->params[i].size   = (uint32_t)ki.params[i].size;
	}
	*kernel_out = k;
	return 0;
}

static int tnv_op_launch(void *ctx, void *stream, void *kernel,
			 uint32_t gx, uint32_t gy, uint32_t gz,
			 uint32_t bx, uint32_t by, uint32_t bz,
			 uint32_t dyn_smem, const void *params, size_t params_len)
{
	(void)ctx;
	return tinynv_status_to_lx(
		tinynv_launch((tinynv_stream_t)stream, (tinynv_kernel_t)kernel,
			      gx, gy, gz, bx, by, bz, dyn_smem, params, params_len));
}

static int tnv_op_stream_create(void *ctx, uint32_t flags, void **stream_out)
{
	(void)ctx;
	(void)flags;
	tinynv_stream_t s = NULL;
	tinynv_status_t st = tinynv_stream_create(g_tnv_dev, &s);
	if (st == TINYNV_OK)
		*stream_out = s;
	return tinynv_status_to_lx(st);
}

static int tnv_op_stream_destroy(void *ctx, void *stream)
{
	(void)ctx;
	return tinynv_status_to_lx(tinynv_stream_destroy((tinynv_stream_t)stream));
}

static int tnv_op_stream_sync(void *ctx, void *stream)
{
	(void)ctx;
	return tinynv_status_to_lx(tinynv_stream_sync((tinynv_stream_t)stream));
}

static int tnv_op_event_create(void *ctx, uint32_t flags, void **event_out)
{
	(void)ctx;
	(void)flags;
	tinynv_event_t e = NULL;
	tinynv_status_t st = tinynv_event_create(g_tnv_dev, &e);
	if (st == TINYNV_OK)
		*event_out = e;
	return tinynv_status_to_lx(st);
}

static int tnv_op_event_destroy(void *ctx, void *event)
{
	(void)ctx;
	return tinynv_status_to_lx(tinynv_event_destroy((tinynv_event_t)event));
}

static int tnv_op_event_record(void *ctx, void *event, void *stream)
{
	(void)ctx;
	return tinynv_status_to_lx(
		tinynv_event_record((tinynv_event_t)event, (tinynv_stream_t)stream));
}

static int tnv_op_event_sync(void *ctx, void *event)
{
	(void)ctx;
	return tinynv_status_to_lx(tinynv_event_sync((tinynv_event_t)event));
}

static int tnv_op_graph_begin(void *ctx, void *stream, uint32_t mode)
{
	(void)ctx;
	(void)mode;
	return tinynv_status_to_lx(tinynv_graph_begin((tinynv_stream_t)stream));
}

static int tnv_op_graph_end(void *ctx, void *stream, void **graph_out)
{
	(void)ctx;
	tinynv_graph_t g = NULL;
	tinynv_status_t st = tinynv_graph_end((tinynv_stream_t)stream, &g);
	if (st == TINYNV_OK)
		*graph_out = g;
	return tinynv_status_to_lx(st);
}

static int tnv_op_graph_launch(void *ctx, void *stream, void *graph)
{
	(void)ctx;
	return tinynv_status_to_lx(
		tinynv_graph_launch((tinynv_stream_t)stream, (tinynv_graph_t)graph));
}

static int tnv_op_graph_destroy(void *ctx, void *stream, void *graph)
{
	(void)ctx;
	tinynv_graph_free((tinynv_stream_t)stream, (tinynv_graph_t)graph);
	return 0;
}

static int tnv_op_sensors(void *ctx, struct cinder_cuda_driver_sensors *out)
{
	(void)ctx;
	tinynv_sensors_t s;
	tinynv_status_t st = tinynv_sensors(g_tnv_dev, &s);
	if (st != TINYNV_OK)
		return tinynv_status_to_lx(st);
	memset(out, 0, sizeof(*out));
	out->gpu_temp_ok    = s.gpu_temp_ok != 0;
	out->gpu_temp_c     = s.gpu_temp_c;
	out->power_ok       = s.power_ok != 0;
	out->gpu_power_mw   = s.gpu_power_mw;
	out->limit_ok       = s.limit_ok != 0;
	out->power_limit_mw = s.power_limit_mw;
	out->clock_ok       = s.clock_ok != 0;
	out->graphics_mhz   = s.graphics_mhz;
	out->memory_mhz     = s.memory_mhz;
	out->util_ok        = s.util_ok != 0;
	out->gpu_busy_pct   = s.gpu_busy_pct;
	return 0;
}

static const struct cinderd_cuda_ops g_tinynv_ops = {
	.ctx            = NULL,
	.init           = tnv_op_init,
	.shutdown       = tnv_op_shutdown,
	.get_props      = tnv_op_get_props,
	.mem_info       = tnv_op_mem_info,
	.malloc_dev     = tnv_op_malloc_dev,
	.free_dev       = tnv_op_free_dev,
	.memcpy_htod    = tnv_op_memcpy_htod,
	.memcpy_dtoh    = tnv_op_memcpy_dtoh,
	.memcpy_dtod    = tnv_op_memcpy_dtod,
	.memset_dev     = tnv_op_memset_dev,
	.module_load    = tnv_op_module_load,
	.module_unload  = tnv_op_module_unload,
	.get_kernel     = tnv_op_get_kernel,
	.kernel_release = NULL,
	.launch         = tnv_op_launch,
	.stream_create  = tnv_op_stream_create,
	.stream_destroy = tnv_op_stream_destroy,
	.stream_sync    = tnv_op_stream_sync,
	.event_create   = tnv_op_event_create,
	.event_destroy  = tnv_op_event_destroy,
	.event_record   = tnv_op_event_record,
	.event_sync     = tnv_op_event_sync,
	.graph_begin    = tnv_op_graph_begin,
	.graph_end      = tnv_op_graph_end,
	.graph_launch   = tnv_op_graph_launch,
	.graph_destroy  = tnv_op_graph_destroy,
	.sensors        = tnv_op_sensors,
};

const struct cinderd_cuda_ops *cinderd_cuda_tinynv_ops(void)
{
	return &g_tinynv_ops;
}

#endif /* CINDER_WITH_CUDA */

/* ------------------------------------------------------------------------- */
/* Device lifecycle                                                          */
/* ------------------------------------------------------------------------- */

int cinderd_cuda_create(const struct cinderd_cuda_ops *ops,
			const struct cinderd_cuda_config *cfg,
			struct cinderd_cuda_device **out)
{
	if (!ops || !ops->init || !ops->get_props || !ops->mem_info ||
	    !ops->malloc_dev || !ops->free_dev ||
	    !ops->memcpy_htod || !ops->memcpy_dtoh || !ops->memcpy_dtod ||
	    !ops->memset_dev || !ops->module_load || !ops->module_unload ||
	    !ops->get_kernel || !ops->launch ||
	    !ops->stream_create || !ops->stream_destroy || !ops->stream_sync ||
	    !ops->event_create || !ops->event_destroy ||
	    !ops->event_record || !ops->event_sync || !out) {
		return -CINDER_LX_EINVAL;
	}
	*out = NULL;

#if CINDER_WITH_CUDA
	if (ops == &g_tinynv_ops) {
		int env_rc = setup_tinynv_env(cfg);
		if (env_rc != 0)
			return env_rc;
	}
#endif

	struct cinderd_cuda_device *dev =
		(struct cinderd_cuda_device *)calloc(1, sizeof(*dev));
	if (!dev)
		return -CINDER_LX_ENOMEM;
	dev->ops = ops;
	pthread_mutex_init(&dev->lock, NULL);

	if (cfg) {
		dev->pci_vendor_id   = cfg->vendor_id ? cfg->vendor_id : 0x10deu;
		dev->pci_device_id   = cfg->device_id;
		dev->pci_revision_id = cfg->revision_id;
	} else {
		dev->pci_vendor_id = 0x10deu;
	}

	int rc = ops->init(ops->ctx);
	if (rc != 0) {
		pthread_mutex_destroy(&dev->lock);
		free(dev);
		return rc;
	}

	rc = ops->get_props(ops->ctx, &dev->info);
	if (rc != 0) {
		if (ops->shutdown)
			ops->shutdown(ops->ctx);
		pthread_mutex_destroy(&dev->lock);
		free(dev);
		return rc;
	}
	if (dev->info.vendor_id == 0)
		dev->info.vendor_id = dev->pci_vendor_id;
	if (dev->info.device_id == 0)
		dev->info.device_id = dev->pci_device_id;
	if (dev->info.revision_id == 0)
		dev->info.revision_id = dev->pci_revision_id;
	dev->info.name[sizeof(dev->info.name) - 1] = '\0';

	rc = ops->stream_create(ops->ctx, 0, &dev->internal_stream);
	if (rc != 0) {
		if (ops->shutdown)
			ops->shutdown(ops->ctx);
		pthread_mutex_destroy(&dev->lock);
		free(dev);
		return rc;
	}

	*out = dev;
	return 0;
}

void cinderd_cuda_destroy(struct cinderd_cuda_device *dev)
{
	if (!dev)
		return;
	pthread_mutex_lock(&dev->lock);
	if (dev->internal_stream && dev->ops->stream_destroy) {
		(void)dev->ops->stream_destroy(dev->ops->ctx, dev->internal_stream);
		dev->internal_stream = NULL;
	}
	if (dev->ops->shutdown)
		dev->ops->shutdown(dev->ops->ctx);
	pthread_mutex_unlock(&dev->lock);
	pthread_mutex_destroy(&dev->lock);
	free(dev);
}

int cinderd_cuda_get_info(struct cinderd_cuda_device *dev,
			  struct cinder_cuda_info_resp *out)
{
	if (!dev || !out)
		return -CINDER_LX_EINVAL;
	pthread_mutex_lock(&dev->lock);
	*out = dev->info;
	pthread_mutex_unlock(&dev->lock);
	return 0;
}

/* ------------------------------------------------------------------------- */
/* Client lifecycle & teardown                                               */
/* ------------------------------------------------------------------------- */

static struct cinder_cuda_client *client_create_locked(struct cinderd_cuda_device *dev, int *err_out)
{
	struct cinder_cuda_client *c =
		(struct cinder_cuda_client *)calloc(1, sizeof(*c));
	if (!c) {
		*err_out = -CINDER_LX_ENOMEM;
		return NULL;
	}
	c->dev     = dev;
	c->next_id = 1;
	int rc = dev->ops->stream_create(dev->ops->ctx, 0, &c->default_stream);
	if (rc != 0) {
		free(c);
		*err_out = rc;
		return NULL;
	}
	*err_out = 0;
	return c;
}

void cinderd_cuda_client_destroy(struct cinder_cuda_client *c)
{
	if (!c)
		return;
	struct cinderd_cuda_device *dev = c->dev;
	const struct cinderd_cuda_ops *ops = dev->ops;

	pthread_mutex_lock(&dev->lock);

	/* 1. Sync all client streams before releasing resources */
	if (c->default_stream)
		(void)ops->stream_sync(ops->ctx, c->default_stream);
	for (size_t i = 0; i < c->nstreams; i++) {
		if (c->streams[i].drv_stream)
			(void)ops->stream_sync(ops->ctx, c->streams[i].drv_stream);
	}

	/* 2. Destroy captured graphs */
	for (size_t i = 0; i < c->ngraphs; i++) {
		if (ops->graph_destroy && c->graphs[i].drv_graph) {
			void *st = dev->internal_stream ? dev->internal_stream : c->default_stream;
			struct cuda_stream_rec *sr = c->graphs[i].stream_id
							     ? find_stream(c, c->graphs[i].stream_id)
							     : NULL;
			if (sr && sr->drv_stream)
				st = sr->drv_stream;
			(void)ops->graph_destroy(ops->ctx, st, c->graphs[i].drv_graph);
		}
	}

	/* 3. Destroy events */
	for (size_t i = 0; i < c->nevents; i++) {
		if (c->events[i].drv_event)
			(void)ops->event_destroy(ops->ctx, c->events[i].drv_event);
	}

	/* 4. Release kernels & unload modules */
	for (size_t i = 0; i < c->nkernels; i++) {
		if (ops->kernel_release && c->kernels[i].drv_kernel)
			ops->kernel_release(ops->ctx, c->kernels[i].drv_kernel);
	}
	for (size_t i = 0; i < c->nmodules; i++) {
		if (c->modules[i].drv_mod)
			(void)ops->module_unload(ops->ctx, c->modules[i].drv_mod);
	}

	/* 5. Free VRAM allocations */
	for (size_t i = 0; i < c->nallocs; i++)
		(void)ops->free_dev(ops->ctx, c->allocs[i].devptr);

	/* 6. Destroy streams */
	for (size_t i = 0; i < c->nstreams; i++) {
		if (c->streams[i].drv_stream)
			(void)ops->stream_destroy(ops->ctx, c->streams[i].drv_stream);
	}
	if (c->default_stream)
		(void)ops->stream_destroy(ops->ctx, c->default_stream);

	pthread_mutex_unlock(&dev->lock);

	free(c->allocs);
	free(c->modules);
	free(c->kernels);
	free(c->streams);
	free(c->events);
	free(c->graphs);
	free(c);
}

/* ------------------------------------------------------------------------- */
/* Request dispatch                                                          */
/* ------------------------------------------------------------------------- */

static void finish_op(struct cinder_peer *peer, struct cinder_cuda_client *c,
		      const struct cinder_msg_hdr *hdr, int32_t status,
		      const void *payload, uint32_t payload_len)
{
	if (hdr->flags & CINDER_FLAG_NOREPLY) {
		if (status != 0 && c && c->latched_err == 0)
			c->latched_err = status;
		return;
	}
	(void)cinder_peer_reply_simple(peer, hdr->op, hdr->req_id, status,
				       status == 0 ? payload : NULL,
				       status == 0 ? payload_len : 0);
}

void cinderd_cuda_handle(struct cinderd_cuda_device *dev,
			 struct cinder_peer *peer,
			 struct cinder_cuda_client **client_slot,
			 const struct cinder_msg_hdr *hdr,
			 const uint8_t *payload)
{
	if (!dev || !peer || !client_slot || !hdr)
		return;

	pthread_mutex_lock(&dev->lock);
	struct cinder_cuda_client *c = *client_slot;
	if (!c) {
		int err = 0;
		c = client_create_locked(dev, &err);
		if (!c) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, NULL, hdr, err ? err : -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		*client_slot = c;
	}
	const struct cinderd_cuda_ops *ops = dev->ops;

	switch (hdr->op) {
	case CINDER_OP_CUDA_INFO: {
		if (hdr->payload_len != 0) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_info_resp resp = dev->info;
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, 0, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_MEM_INFO: {
		if (hdr->payload_len != 0) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_mem_info_resp resp = {0};
		int rc = ops->mem_info(ops->ctx, &resp.free_bytes, &resp.total_bytes);
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_MALLOC: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_malloc_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_malloc_req req;
		memcpy(&req, payload, sizeof(req));
		size_t alloc_sz = req.nbytes ? (size_t)req.nbytes : 1u;
		if ((uint64_t)alloc_sz != req.nbytes && req.nbytes != 0) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		if (c->nallocs == c->cap_allocs &&
		    !grow_array((void **)&c->allocs, &c->cap_allocs, sizeof(*c->allocs))) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		uint64_t dp = 0;
		int rc = ops->malloc_dev(ops->ctx, alloc_sz, &dp);
		if (rc == 0) {
			c->allocs[c->nallocs].devptr = dp;
			c->allocs[c->nallocs].nbytes = alloc_sz;
			c->nallocs++;
		}
		pthread_mutex_unlock(&dev->lock);
		struct cinder_cuda_malloc_resp resp = { .devptr = dp };
		finish_op(peer, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_FREE: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_free_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_free_req req;
		memcpy(&req, payload, sizeof(req));
		int rc = 0;
		if (req.devptr != 0) {
			struct cuda_alloc_rec *a = find_alloc_exact(c, req.devptr);
			if (!a) {
				rc = -CINDER_LX_EINVAL;
			} else {
				rc = ops->free_dev(ops->ctx, req.devptr);
				if (rc == 0)
					*a = c->allocs[--c->nallocs];
			}
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_MEMCPY_HTOD: {
		if (hdr->payload_len < sizeof(struct cinder_cuda_memcpy_htod_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_memcpy_htod_req req;
		memcpy(&req, payload, sizeof(req));
		uint64_t tail = hdr->payload_len - sizeof(req);
		if (req.nbytes > CINDER_CUDA_MAX_CHUNK_BYTES || tail != req.nbytes) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		if (rc == 0 && !client_owns_span(c, req.dst_devptr, req.nbytes))
			rc = -CINDER_LX_EINVAL;
		if (rc == 0 && req.nbytes > 0)
			rc = ops->memcpy_htod(ops->ctx, stream, req.dst_devptr,
					      payload + sizeof(req), (size_t)req.nbytes);
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_MEMCPY_DTOH: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_memcpy_dtoh_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_memcpy_dtoh_req req;
		memcpy(&req, payload, sizeof(req));
		if (req.nbytes > CINDER_CUDA_MAX_CHUNK_BYTES) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		if (rc == 0 && !client_owns_span(c, req.src_devptr, req.nbytes))
			rc = -CINDER_LX_EINVAL;

		uint8_t *tmp = NULL;
		if (rc == 0 && req.nbytes > 0) {
			tmp = (uint8_t *)malloc((size_t)req.nbytes);
			if (!tmp)
				rc = -CINDER_LX_ENOMEM;
			else
				rc = ops->memcpy_dtoh(ops->ctx, stream, tmp,
						      req.src_devptr, (size_t)req.nbytes);
		}
		if (!(hdr->flags & CINDER_FLAG_NOREPLY)) {
			int32_t latched = c->latched_err;
			c->latched_err = 0;
			if (rc == 0 && latched != 0)
				rc = latched;
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, tmp, (uint32_t)req.nbytes);
		free(tmp);
		return;
	}

	case CINDER_OP_CUDA_MEMCPY_DTOD: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_memcpy_dtod_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_memcpy_dtod_req req;
		memcpy(&req, payload, sizeof(req));
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		if (rc == 0 && (!client_owns_span(c, req.dst_devptr, req.nbytes) ||
				!client_owns_span(c, req.src_devptr, req.nbytes)))
			rc = -CINDER_LX_EINVAL;
		if (rc == 0 && req.nbytes > 0)
			rc = ops->memcpy_dtod(ops->ctx, stream, req.dst_devptr,
					      req.src_devptr, (size_t)req.nbytes);
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_MEMSET: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_memset_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_memset_req req;
		memcpy(&req, payload, sizeof(req));
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		if (rc == 0 && !client_owns_span(c, req.dst_devptr, req.nbytes))
			rc = -CINDER_LX_EINVAL;
		if (rc == 0 && req.nbytes > 0)
			rc = ops->memset_dev(ops->ctx, stream, req.dst_devptr,
					     req.value, (size_t)req.nbytes);
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_MODULE_LOAD: {
		if (hdr->payload_len < sizeof(struct cinder_cuda_module_load_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_module_load_req req;
		memcpy(&req, payload, sizeof(req));
		uint64_t tail = hdr->payload_len - sizeof(req);
		if (req.nbytes == 0 || req.nbytes > CINDER_CUDA_MAX_CHUNK_BYTES ||
		    tail != req.nbytes) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		if (c->nmodules == c->cap_modules &&
		    !grow_array((void **)&c->modules, &c->cap_modules, sizeof(*c->modules))) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		void *drv_mod = NULL;
		int rc = ops->module_load(ops->ctx, payload + sizeof(req),
					  (size_t)req.nbytes, &drv_mod);
		uint64_t mod_id = 0;
		if (rc == 0) {
			mod_id = c->next_id++;
			c->modules[c->nmodules].id      = mod_id;
			c->modules[c->nmodules].drv_mod = drv_mod;
			c->nmodules++;
		}
		pthread_mutex_unlock(&dev->lock);
		struct cinder_cuda_handle_resp resp = { .handle = mod_id };
		finish_op(peer, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_MODULE_UNLOAD: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_handle_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_handle_req req;
		memcpy(&req, payload, sizeof(req));
		struct cuda_module_rec *m = find_module(c, req.handle);
		int rc = 0;
		if (!m) {
			rc = -CINDER_LX_EINVAL;
		} else {
			rc = ops->module_unload(ops->ctx, m->drv_mod);
			if (rc == 0) {
				purge_module_kernels(c, req.handle);
				*m = c->modules[--c->nmodules];
			}
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_GET_KERNEL: {
		if (hdr->payload_len < sizeof(struct cinder_cuda_get_kernel_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_get_kernel_req req;
		memcpy(&req, payload, sizeof(req));
		uint32_t tail = hdr->payload_len - (uint32_t)sizeof(req);
		if (req.name_len == 0 || req.name_len > CINDER_CUDA_MAX_KERNEL_NAME_LEN ||
		    tail != req.name_len) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		const uint8_t *name_bytes = payload + sizeof(req);
		if (memchr(name_bytes, '\0', req.name_len) != NULL) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cuda_module_rec *m = find_module(c, req.module_id);
		if (!m) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		if (c->nkernels == c->cap_kernels &&
		    !grow_array((void **)&c->kernels, &c->cap_kernels, sizeof(*c->kernels))) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		char *kname = (char *)malloc((size_t)req.name_len + 1u);
		if (!kname) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		memcpy(kname, name_bytes, req.name_len);
		kname[req.name_len] = '\0';

		void *drv_kernel = NULL;
		struct cinder_cuda_get_kernel_resp resp;
		memset(&resp, 0, sizeof(resp));
		int rc = ops->get_kernel(ops->ctx, m->drv_mod, kname, &drv_kernel, &resp);
		free(kname);

		if (rc == 0) {
			if (resp.num_params > CINDER_CUDA_MAX_KERNEL_PARAMS) {
				if (ops->kernel_release && drv_kernel)
					ops->kernel_release(ops->ctx, drv_kernel);
				rc = -CINDER_LX_EINVAL;
			} else {
				uint64_t kid = c->next_id++;
				c->kernels[c->nkernels].id         = kid;
				c->kernels[c->nkernels].module_id  = req.module_id;
				c->kernels[c->nkernels].drv_kernel = drv_kernel;
				c->nkernels++;
				resp.kernel_id = kid;
			}
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_LAUNCH: {
		if (hdr->payload_len < sizeof(struct cinder_cuda_launch_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_launch_req req;
		memcpy(&req, payload, sizeof(req));
		uint32_t tail = hdr->payload_len - (uint32_t)sizeof(req);
		if (req.params_len > CINDER_CUDA_MAX_LAUNCH_PARAMS || tail != req.params_len ||
		    req.gx == 0 || req.gy == 0 || req.gz == 0 ||
		    req.bx == 0 || req.by == 0 || req.bz == 0) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		struct cuda_kernel_rec *k = find_kernel(c, req.kernel_id);
		if (rc == 0 && !k)
			rc = -CINDER_LX_EINVAL;
		if (rc == 0) {
			const void *p = req.params_len ? (const void *)(payload + sizeof(req)) : NULL;
			rc = ops->launch(ops->ctx, stream, k->drv_kernel,
					 req.gx, req.gy, req.gz,
					 req.bx, req.by, req.bz,
					 req.dyn_smem, p, req.params_len);
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_STREAM_CREATE: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_create_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_create_req req;
		memcpy(&req, payload, sizeof(req));
		if (c->nstreams == c->cap_streams &&
		    !grow_array((void **)&c->streams, &c->cap_streams, sizeof(*c->streams))) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		void *drv_stream = NULL;
		int rc = ops->stream_create(ops->ctx, req.flags, &drv_stream);
		uint64_t sid = 0;
		if (rc == 0) {
			sid = c->next_id++;
			c->streams[c->nstreams].id         = sid;
			c->streams[c->nstreams].drv_stream = drv_stream;
			c->nstreams++;
		}
		pthread_mutex_unlock(&dev->lock);
		struct cinder_cuda_handle_resp resp = { .handle = sid };
		finish_op(peer, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_STREAM_DESTROY: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_handle_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_handle_req req;
		memcpy(&req, payload, sizeof(req));
		struct cuda_stream_rec *s = find_stream(c, req.handle);
		int rc = 0;
		if (!s) {
			rc = -CINDER_LX_EINVAL;
		} else {
			(void)ops->stream_sync(ops->ctx, s->drv_stream);
			rc = ops->stream_destroy(ops->ctx, s->drv_stream);
			if (rc == 0)
				*s = c->streams[--c->nstreams];
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_EVENT_CREATE: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_create_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_create_req req;
		memcpy(&req, payload, sizeof(req));
		if (c->nevents == c->cap_events &&
		    !grow_array((void **)&c->events, &c->cap_events, sizeof(*c->events))) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_ENOMEM, NULL, 0);
			return;
		}
		void *drv_event = NULL;
		int rc = ops->event_create(ops->ctx, req.flags, &drv_event);
		uint64_t eid = 0;
		if (rc == 0) {
			eid = c->next_id++;
			c->events[c->nevents].id        = eid;
			c->events[c->nevents].drv_event = drv_event;
			c->nevents++;
		}
		pthread_mutex_unlock(&dev->lock);
		struct cinder_cuda_handle_resp resp = { .handle = eid };
		finish_op(peer, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_EVENT_DESTROY: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_handle_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_handle_req req;
		memcpy(&req, payload, sizeof(req));
		struct cuda_event_rec *e = find_event(c, req.handle);
		int rc = 0;
		if (!e) {
			rc = -CINDER_LX_EINVAL;
		} else {
			rc = ops->event_destroy(ops->ctx, e->drv_event);
			if (rc == 0)
				*e = c->events[--c->nevents];
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_EVENT_RECORD: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_event_record_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_event_record_req req;
		memcpy(&req, payload, sizeof(req));
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		struct cuda_event_rec *e = find_event(c, req.event_id);
		if (rc == 0 && !e)
			rc = -CINDER_LX_EINVAL;
		if (rc == 0)
			rc = ops->event_record(ops->ctx, e->drv_event, stream);
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_EVENT_SYNC: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_handle_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_handle_req req;
		memcpy(&req, payload, sizeof(req));
		struct cuda_event_rec *e = find_event(c, req.handle);
		int rc = e ? ops->event_sync(ops->ctx, e->drv_event) : -CINDER_LX_EINVAL;
		if (!(hdr->flags & CINDER_FLAG_NOREPLY)) {
			int32_t latched = c->latched_err;
			c->latched_err = 0;
			if (latched != 0)
				rc = latched;
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_GRAPH_BEGIN: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_graph_begin_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_graph_begin_req req;
		memcpy(&req, payload, sizeof(req));
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		if (rc == 0) {
			if (!ops->graph_begin || !ops->graph_end ||
			    !ops->graph_launch || !ops->graph_destroy) {
				rc = -CINDER_LX_EOPNOTSUPP;
			} else {
				rc = ops->graph_begin(ops->ctx, stream, req.mode);
			}
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_GRAPH_END: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_handle_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_handle_req req;
		memcpy(&req, payload, sizeof(req));
		void *stream = NULL;
		int rc = resolve_stream(c, req.handle, &stream);
		if (rc == 0 && (!ops->graph_end || !ops->graph_destroy))
			rc = -CINDER_LX_EOPNOTSUPP;
		if (rc == 0 && c->ngraphs == c->cap_graphs &&
		    !grow_array((void **)&c->graphs, &c->cap_graphs, sizeof(*c->graphs)))
			rc = -CINDER_LX_ENOMEM;

		int32_t latched = 0;
		if (!(hdr->flags & CINDER_FLAG_NOREPLY)) {
			latched = c->latched_err;
			c->latched_err = 0;
		}

		void *drv_graph = NULL;
		if (rc == 0)
			rc = ops->graph_end(ops->ctx, stream, &drv_graph);

		if (latched != 0) {
			if (drv_graph)
				(void)ops->graph_destroy(ops->ctx, stream, drv_graph);
			if (rc == 0)
				rc = latched;
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, rc, NULL, 0);
			return;
		}

		uint64_t gid = 0;
		if (rc == 0) {
			gid = c->next_id++;
			c->graphs[c->ngraphs].id        = gid;
			c->graphs[c->ngraphs].stream_id = req.handle;
			c->graphs[c->ngraphs].drv_graph = drv_graph;
			c->ngraphs++;
		}
		pthread_mutex_unlock(&dev->lock);
		struct cinder_cuda_handle_resp resp = { .handle = gid };
		finish_op(peer, c, hdr, rc, &resp, sizeof(resp));
		return;
	}

	case CINDER_OP_CUDA_GRAPH_LAUNCH: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_graph_launch_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_graph_launch_req req;
		memcpy(&req, payload, sizeof(req));
		void *stream = NULL;
		int rc = resolve_stream(c, req.stream_id, &stream);
		struct cuda_graph_rec *g = find_graph(c, req.graph_id);
		if (rc == 0 && !g)
			rc = -CINDER_LX_EINVAL;
		if (rc == 0 && !ops->graph_launch)
			rc = -CINDER_LX_EOPNOTSUPP;
		if (rc == 0)
			rc = ops->graph_launch(ops->ctx, stream, g->drv_graph);
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	case CINDER_OP_CUDA_GRAPH_DESTROY: {
		if (hdr->payload_len != sizeof(struct cinder_cuda_handle_req)) {
			pthread_mutex_unlock(&dev->lock);
			finish_op(peer, c, hdr, -CINDER_LX_EINVAL, NULL, 0);
			return;
		}
		struct cinder_cuda_handle_req req;
		memcpy(&req, payload, sizeof(req));
		struct cuda_graph_rec *g = find_graph(c, req.handle);
		int rc = 0;
		if (!g) {
			rc = -CINDER_LX_EINVAL;
		} else if (!ops->graph_destroy) {
			rc = -CINDER_LX_EOPNOTSUPP;
		} else {
			void *st = dev->internal_stream ? dev->internal_stream : c->default_stream;
			struct cuda_stream_rec *sr = g->stream_id ? find_stream(c, g->stream_id) : NULL;
			if (sr && sr->drv_stream)
				st = sr->drv_stream;
			rc = ops->graph_destroy(ops->ctx, st, g->drv_graph);
			if (rc == 0)
				*g = c->graphs[--c->ngraphs];
		}
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, rc, NULL, 0);
		return;
	}

	default:
		pthread_mutex_unlock(&dev->lock);
		finish_op(peer, c, hdr, -CINDER_LX_ENOTTY, NULL, 0);
		return;
	}
}

/* ------------------------------------------------------------------------- */
/* Telemetry & read-only power                                               */
/* ------------------------------------------------------------------------- */

void cinderd_cuda_fill_telemetry(struct cinderd_cuda_device *dev,
				 struct cinder_telemetry_resp *resp)
{
	if (!dev || !resp)
		return;

	pthread_mutex_lock(&dev->lock);
	const struct cinderd_cuda_ops *ops = dev->ops;

	resp->vendor_id   = dev->info.vendor_id;
	resp->device_id   = dev->info.device_id;
	resp->revision_id = dev->info.revision_id;
	if (dev->info.name[0]) {
		snprintf(resp->product_name, sizeof(resp->product_name), "%s", dev->info.name);
	} else {
		snprintf(resp->product_name, sizeof(resp->product_name),
			 "NVIDIA GPU (%04x:%04x)", resp->vendor_id, resp->device_id);
	}

	if (ops->sensors) {
		struct cinder_cuda_driver_sensors s;
		memset(&s, 0, sizeof(s));
		if (ops->sensors(ops->ctx, &s) == 0) {
			if (s.gpu_temp_ok) {
				resp->gpu_temp_mc = (int32_t)(s.gpu_temp_c * 1000.0);
				resp->sensor_valid_mask |= CINDER_SENSOR_TEMP_VALID;
			}
			if (s.util_ok) {
				resp->gpu_load_pct = s.gpu_busy_pct;
				resp->sensor_valid_mask |= CINDER_SENSOR_LOAD_VALID;
			}
			if (s.power_ok) {
				resp->gpu_power_w = (s.gpu_power_mw + 500u) / 1000u;
				resp->sensor_valid_mask |= CINDER_SENSOR_POWER_VALID;
			}
			if (s.limit_ok) {
				uint32_t cap_w = (s.power_limit_mw + 500u) / 1000u;
				uint16_t cap16 = (uint16_t)(cap_w > UINT16_MAX ? UINT16_MAX : cap_w);
				resp->power_cap_w         = cap16;
				resp->power_cap_default_w = cap16;
				resp->sensor_valid_mask |= CINDER_SENSOR_POWER_CAP_VALID;
			}
			if (s.clock_ok) {
				resp->gfx_sclk_mhz = s.graphics_mhz;
				resp->gfx_mclk_mhz = s.memory_mhz;
				resp->sensor_valid_mask |= CINDER_SENSOR_SCLK_VALID |
							   CINDER_SENSOR_MCLK_VALID;
			}
		}
	}

	uint64_t free_b = 0, total_b = 0;
	if (ops->mem_info(ops->ctx, &free_b, &total_b) == 0 && total_b > 0) {
		resp->vram_total_bytes  = total_b;
		resp->vram_usable_bytes = total_b;
		resp->vram_used_bytes   = (free_b <= total_b) ? (total_b - free_b) : 0;
		resp->sensor_valid_mask |= CINDER_SENSOR_MEM_VALID;
	}

	pthread_mutex_unlock(&dev->lock);
}

int32_t cinderd_cuda_power_get(struct cinderd_cuda_device *dev,
			       struct cinder_power_state_resp *resp)
{
	if (!dev || !resp)
		return -CINDER_LX_EINVAL;
	memset(resp, 0, sizeof(*resp));

	pthread_mutex_lock(&dev->lock);
	const struct cinderd_cuda_ops *ops = dev->ops;
	if (ops->sensors) {
		struct cinder_cuda_driver_sensors s;
		memset(&s, 0, sizeof(s));
		if (ops->sensors(ops->ctx, &s) == 0) {
			if (s.power_ok) {
				resp->power_now_w = (s.gpu_power_mw + 500u) / 1000u;
				resp->caps_mask  |= CINDER_POWER_CAP_POWER_NOW;
			}
			if (s.limit_ok) {
				uint32_t cap_w = (s.power_limit_mw + 500u) / 1000u;
				resp->power_limit_current_w = cap_w;
				resp->power_limit_default_w = cap_w;
				resp->power_limit_min_w     = cap_w;
				resp->power_limit_max_w     = cap_w;
				resp->source_mask          |= CINDER_POWER_SRC_BOOT_DEFAULT;
			}
		}
	}
	pthread_mutex_unlock(&dev->lock);
	return 0;
}
