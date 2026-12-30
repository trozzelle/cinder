/*
 * Cinder Stage 2b.1: tests/mock_hip.c
 *
 * Minimal mock libamdhip64.dylib for offline unit & ASan/UBSan testing of
 * HipBackend (init/error rollback, HSACO validation, alloc_state OOM sync-before-free,
 * stream_dirty_ sync elision, and zero-leak VRAM teardown) and of the HIP Graph decode
 * cache (stream capture, instantiate, replay and handle-leak accounting).
 */
#include "harness/mock_hip.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef int   hipError_t;
typedef void *hipModule_t;
typedef void *hipFunction_t;
typedef void *hipStream_t;
typedef void *hipEvent_t;

static struct mock_hip_state g_st = {
	.fail_init = 0,
	.device_count = 1,
	.fail_set_device = 0,
	.fail_get_fn_index = -1,
	.fail_malloc_after = -1,
	.fail_memcpy_after = -1,
	.fail_launch_after = -1,
	.fail_event_sync_after = -1,
	.fail_memset_after = -1,
};

#define MOCK_MAX_FNS 4096
static char g_fn_names[MOCK_MAX_FNS][64];

#define MOCK_MAX_SIGS 128
static struct {
	char name[MOCK_HIP_LAUNCH_NAME_MAX];
	char sig[MOCK_HIP_MAX_ARGS + 1];
} g_sigs[MOCK_MAX_SIGS];
static int g_sig_count;

/*
 * HIP Graph handles. A hipGraph_t owns the kernel nodes of one capture; hipGraphInstantiate copies
 * them into an independent hipGraphExec_t (the source graph may be destroyed right after, like the
 * real runtime). Every live handle sits in a registry so a destroy of a stale or foreign handle is
 * reported (graph_bad_destroys) instead of corrupting the heap, and mock_hip_reset_state() frees
 * whatever a test left behind.
 */
#define MOCK_MAX_GRAPH_HANDLES 256

struct mock_graph {
	int                            n_kernels;
	int                            cap;
	struct mock_hip_launch_record *kernels;
};

static struct mock_graph *g_capture;                              /* the open capture, NULL when idle */
static struct mock_graph *g_graph_tab[MOCK_MAX_GRAPH_HANDLES];    /* live hipGraph_t handles */
static struct mock_graph *g_exec_tab[MOCK_MAX_GRAPH_HANDLES];     /* live hipGraphExec_t handles */

static void mock_graph_free(struct mock_graph *g)
{
	if (!g)
		return;
	free(g->kernels);
	free(g);
}

static int mock_handle_add(struct mock_graph **tab, struct mock_graph *g)
{
	for (int i = 0; i < MOCK_MAX_GRAPH_HANDLES; i++) {
		if (!tab[i]) {
			tab[i] = g;
			return 1;
		}
	}
	return 0;
}

static int mock_handle_take(struct mock_graph **tab, const void *g)
{
	for (int i = 0; i < MOCK_MAX_GRAPH_HANDLES; i++) {
		if (g && tab[i] == g) {
			tab[i] = NULL;
			return 1;
		}
	}
	return 0;
}

static int mock_handle_live(struct mock_graph **tab, const void *g)
{
	for (int i = 0; i < MOCK_MAX_GRAPH_HANDLES; i++) {
		if (g && tab[i] == g)
			return 1;
	}
	return 0;
}

static void mock_graph_reset(void)
{
	mock_graph_free(g_capture);
	g_capture = NULL;
	for (int i = 0; i < MOCK_MAX_GRAPH_HANDLES; i++) {
		mock_graph_free(g_graph_tab[i]);
		g_graph_tab[i] = NULL;
		mock_graph_free(g_exec_tab[i]);
		g_exec_tab[i] = NULL;
	}
}

int mock_hip_set_signature(const char *kernel, const char *sig)
{
	if (!kernel || !sig || strlen(kernel) >= MOCK_HIP_LAUNCH_NAME_MAX || strlen(sig) > MOCK_HIP_MAX_ARGS)
		return -1;
	for (int i = 0; i < g_sig_count; i++) {
		if (strcmp(g_sigs[i].name, kernel) == 0) {
			strcpy(g_sigs[i].sig, sig);
			return 0;
		}
	}
	if (g_sig_count >= MOCK_MAX_SIGS)
		return -1;
	strcpy(g_sigs[g_sig_count].name, kernel);
	strcpy(g_sigs[g_sig_count].sig, sig);
	g_sig_count++;
	return 0;
}

struct mock_hip_state *mock_hip_get_state(void)
{
	return &g_st;
}

void mock_hip_reset_state(void)
{
	mock_graph_reset();
	memset(&g_st, 0, sizeof(g_st));
	memset(g_fn_names, 0, sizeof(g_fn_names));
	g_st.device_count = 1;
	g_st.fail_get_fn_index = -1;
	g_st.fail_malloc_after = -1;
	g_st.fail_memcpy_after = -1;
	g_st.fail_launch_after = -1;
	g_st.fail_event_sync_after = -1;
	g_st.fail_memset_after = -1;
}

const char *mock_hip_function_name(int idx)
{
	if (idx < 0 || idx >= MOCK_MAX_FNS)
		return "";
	return g_fn_names[idx];
}

hipError_t hipInit(unsigned int flags)
{
	(void)flags;
	return g_st.fail_init ? 1 : 0;
}

hipError_t hipGetDeviceCount(int *count)
{
	if (!count)
		return 1;
	*count = g_st.device_count;
	return 0;
}

hipError_t hipSetDevice(int dev)
{
	(void)dev;
	return g_st.fail_set_device ? 1 : 0;
}

hipError_t hipDeviceGetName(char *name, int len, int dev)
{
	(void)dev;
	if (!name || len <= 0)
		return 1;
	const char *s = g_st.device_name_empty ? "" : "Mock R9700 (gfx1201)";
	size_t n = strlen(s);
	if (n >= (size_t)len)
		n = (size_t)len - 1u;
	memcpy(name, s, n);
	name[n] = '\0';
	return 0;
}

hipError_t hipMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
	if (!free_bytes || !total_bytes || g_st.total_vram_bytes == 0u)
		return 1;
	*free_bytes  = (size_t)g_st.total_vram_bytes;
	*total_bytes = (size_t)g_st.total_vram_bytes;
	return 0;
}

const char *hipGetErrorName(hipError_t err)
{
	return err == 0 ? "hipSuccess" : "hipErrorMock";
}

hipError_t hipMalloc(void **ptr, size_t size)
{
	if (!ptr)
		return 1;
	if (g_capture)
		g_st.illegal_capture_ops++;
	if (g_st.fail_malloc_after >= 0) {
		if (g_st.fail_malloc_after == 0) {
			*ptr = NULL;
			return 2; /* hipErrorOutOfMemory */
		}
		g_st.fail_malloc_after--;
	}
	void *p = calloc(1u, size > 0u ? size : 16u);
	if (!p)
		return 2;
	*ptr = p;
	if (g_st.alloc_log_count < MOCK_HIP_ALLOC_LOG_CAP) {
		g_st.alloc_log[g_st.alloc_log_count].ptr   = p;
		g_st.alloc_log[g_st.alloc_log_count].bytes = size;
		g_st.alloc_log_count++;
	}
	g_st.malloc_count++;
	g_st.active_allocs++;
	return 0;
}

hipError_t hipFree(void *ptr)
{
	if (!ptr)
		return 0;
	if (g_capture)
		g_st.illegal_capture_ops++;
	if (g_st.pending_async_ops > 0)
		g_st.free_while_async_pending++;
	free(ptr);
	g_st.free_count++;
	g_st.active_allocs--;
	return 0;
}

hipError_t hipHostMalloc(void **ptr, size_t size, unsigned int flags)
{
	(void)flags;
	if (!ptr)
		return 1;
	if (g_capture)
		g_st.illegal_capture_ops++;
	void *p = NULL;
	if (posix_memalign(&p, 16384u, size > 0u ? size : 16384u) != 0 || !p)
		return 2;
	memset(p, 0, size > 0u ? size : 16384u);
	*ptr = p;
	g_st.host_malloc_count++;
	return 0;
}

hipError_t hipHostGetDevicePointer(void **dev_ptr, void *host_ptr, unsigned int flags)
{
	(void)flags;
	if (!dev_ptr)
		return 1;
	*dev_ptr = host_ptr;
	return 0;
}

hipError_t hipHostFree(void *ptr)
{
	if (!ptr)
		return 0;
	if (g_capture)
		g_st.illegal_capture_ops++;
	free(ptr);
	g_st.host_free_count++;
	return 0;
}

hipError_t hipMemcpyAsync(void *dst, const void *src, size_t size, int kind, hipStream_t stream)
{
	(void)stream;
	if (g_st.fail_memcpy_after >= 0) {
		if (g_st.fail_memcpy_after == 0)
			return 1;
		g_st.fail_memcpy_after--;
	}
	if (g_capture) {
		/* A memcpy node: recorded, never performed. Crossing the host boundary is capture-unsafe. */
		if (kind == MOCK_HIP_COPY_H2D || kind == MOCK_HIP_COPY_D2H)
			g_st.illegal_capture_ops++;
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (g_st.copy_log_count < MOCK_HIP_COPY_LOG_CAP) {
		struct mock_hip_copy_record *rec = &g_st.copy_log[g_st.copy_log_count++];
		rec->dst   = dst;
		rec->src   = src;
		rec->bytes = size;
		rec->kind  = kind;
	}
	if (dst && src && size > 0u && !(kind == MOCK_HIP_COPY_H2D && g_st.copy_skip_h2d_data))
		memcpy(dst, src, size);
	g_st.memcpy_count++;
	if (kind == 1) {
		g_st.h2d_memcpy_count++;
		g_st.h2d_memcpy_bytes += size;
		g_st.last_h2d_bytes = size;
	}
	g_st.pending_async_ops++;
	return 0;
}

#ifndef MOCK_HIP_NO_MEMSET
hipError_t hipMemsetAsync(void *dst, int value, size_t size, hipStream_t stream)
{
	(void)stream;
	if (g_st.fail_memset_after >= 0) {
		if (g_st.fail_memset_after == 0)
			return 1;
		g_st.fail_memset_after--;
	}
	if (g_capture) {
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (dst && size > 0u)
		memset(dst, value, size);
	g_st.memset_count++;
	g_st.pending_async_ops++;
	return 0;
}
#endif

hipError_t hipModuleLoadData(hipModule_t *mod, const void *image)
{
	if (!mod || !image)
		return 1;
	*mod = (hipModule_t)(uintptr_t)0x1000u;
	g_st.module_load_count++;
	g_st.get_fn_calls = 0;
	return 0;
}

hipError_t hipModuleUnload(hipModule_t mod)
{
	(void)mod;
	g_st.module_unload_count++;
	return 0;
}

hipError_t hipModuleGetFunction(hipFunction_t *fn, hipModule_t mod, const char *name)
{
	(void)mod;
	if (!fn)
		return 1;
	int idx = g_st.get_fn_calls++;
	if (g_st.fail_get_fn_index >= 0 && idx == g_st.fail_get_fn_index) {
		*fn = NULL;
		return 500;
	}
	if (idx >= 0 && idx < MOCK_MAX_FNS && name) {
		size_t n = strlen(name);
		if (n >= sizeof(g_fn_names[idx]))
			n = sizeof(g_fn_names[idx]) - 1u;
		memcpy(g_fn_names[idx], name, n);
		g_fn_names[idx][n] = '\0';
	}
	*fn = (hipFunction_t)(uintptr_t)(0x2000u + (uintptr_t)idx);
	return 0;
}

/* Fills a launch record: name, geometry and, when the kernel has a registered signature, its decoded arguments. */
static void mock_fill_record(struct mock_hip_launch_record *rec, const char *nm,
			     unsigned int gx, unsigned int gy, unsigned int gz,
			     unsigned int bx, unsigned int by, unsigned int bz,
			     unsigned int shared, void **params)
{
	size_t n = strlen(nm);
	if (n >= sizeof(rec->name))
		n = sizeof(rec->name) - 1u;
	memcpy(rec->name, nm, n);
	rec->name[n] = '\0';
	rec->gx = gx; rec->gy = gy; rec->gz = gz;
	rec->bx = bx; rec->by = by; rec->bz = bz;
	rec->shared = shared;
	rec->n_args = 0;
	for (int i = 0; i < g_sig_count && params; i++) {
		if (strcmp(g_sigs[i].name, nm) != 0)
			continue;
		const char *sg = g_sigs[i].sig;
		rec->n_args = (int)strlen(sg);
		for (int a = 0; a < rec->n_args; a++) {
			switch (sg[a]) {
			case 'p': rec->args[a] = (unsigned long long)(uintptr_t)*(void **)params[a]; break;
			case 'u': rec->args[a] = *(const uint32_t *)params[a]; break;
			case 'i': rec->args[a] = (uint32_t)(*(const int32_t *)params[a]); break;
			case 'f': rec->args[a] = *(const uint32_t *)params[a]; break;
			default:  rec->args[a] = *(const uint64_t *)params[a]; break;
			}
		}
		break;
	}
}

hipError_t hipModuleLaunchKernel(hipFunction_t fn,
				 unsigned int gx, unsigned int gy, unsigned int gz,
				 unsigned int bx, unsigned int by, unsigned int bz,
				 unsigned int shared, hipStream_t stream,
				 void **params, void **extra)
{
	(void)stream; (void)extra;
	if (g_st.fail_launch_after >= 0) {
		if (g_st.fail_launch_after == 0)
			return 1;
		g_st.fail_launch_after--;
	}
	uintptr_t raw = (uintptr_t)fn;
	const char *nm = "";
	if (raw >= 0x2000u && raw < 0x2000u + MOCK_MAX_FNS)
		nm = g_fn_names[raw - 0x2000u];

	if (g_capture) {
		/* A kernel node: recorded into the open capture, executed only by a later hipGraphLaunch. */
		if (g_capture->n_kernels == g_capture->cap) {
			const int cap = g_capture->cap ? 2 * g_capture->cap : 64;
			struct mock_hip_launch_record *grown =
				realloc(g_capture->kernels, (size_t)cap * sizeof(*grown));
			if (!grown)
				return 2;
			g_capture->kernels = grown;
			g_capture->cap     = cap;
		}
		struct mock_hip_launch_record *node = &g_capture->kernels[g_capture->n_kernels++];
		mock_fill_record(node, nm, gx, gy, gz, bx, by, bz, shared, params);
		if (g_st.graph_node_log_count < MOCK_HIP_GRAPH_LOG_CAP)
			g_st.graph_node_log[g_st.graph_node_log_count++] = *node;
		g_st.captured_kernel_nodes++;
		return 0;
	}

	if (g_st.launch_log_count < MOCK_HIP_LAUNCH_LOG_CAP)
		mock_fill_record(&g_st.launch_log[g_st.launch_log_count++], nm, gx, gy, gz, bx, by, bz, shared,
				 params);
	if (raw >= 0x2000u && raw < 0x2000u + MOCK_MAX_FNS) {
		if (strcmp(nm, "kv_cache_write_paged") == 0)
			g_st.launch_kv_write_paged++;
		else if (strcmp(nm, "gqa_attention_paged") == 0)
			g_st.launch_gqa_paged++;
		else if (strcmp(nm, "gqa_attention_paged_splitk") == 0) {
			g_st.launch_gqa_paged_splitk++;
			g_st.last_splitk_gz = gz;
		} else if (strcmp(nm, "gqa_splitk_reduce") == 0)
			g_st.launch_gqa_splitk_reduce++;
		else if (strcmp(nm, "gqa_attention_sparse") == 0)
			g_st.launch_gqa_sparse++;
		else if (strcmp(nm, "kv_cache_write") == 0)
			g_st.launch_kv_write_legacy++;
		else if (strcmp(nm, "gqa_attention") == 0)
			g_st.launch_gqa_legacy++;
		else if (strcmp(nm, "vec_scale") == 0)
			g_st.launch_vec_scale++;
		else if (strcmp(nm, "geglu_mul") == 0)
			g_st.launch_geglu_mul++;
		else if (strcmp(nm, "logit_softcap") == 0)
			g_st.launch_logit_softcap++;
		else if (strcmp(nm, "split_qkv_rows") == 0)
			g_st.launch_split_qkv++;
		else if (strcmp(nm, "gpt_oss_swiglu") == 0)
			g_st.launch_gpt_oss_swiglu++;
		else if (strcmp(nm, "gpt_oss_swiglu_fused") == 0)
			g_st.launch_gpt_oss_swiglu_fused++;
		else if (strcmp(nm, "q_temp_scale") == 0)
			g_st.launch_q_temp_scale++;
		else if (strcmp(nm, "q_temp_scale_ind") == 0)
			g_st.launch_q_temp_scale_ind++;
		else if (strcmp(nm, "moe_scale_x_slots") == 0)
			g_st.launch_moe_scale_x_slots++;
		else if (strcmp(nm, "moe_sum_slots") == 0)
			g_st.launch_moe_sum_slots++;
		else if (strcmp(nm, "moe_scale_rows") == 0)
			g_st.launch_moe_scale_rows++;
		else if (strcmp(nm, "rmsnorm_unit_scale") == 0)
			g_st.launch_rmsnorm_unit_scale++;
		else if (strcmp(nm, "gelu_tanh_mul") == 0)
			g_st.launch_gelu_tanh_mul++;
		else if (strcmp(nm, "geglu_mul_rows_f32") == 0)
			g_st.launch_geglu_mul_rows_f32++;
		else if (strcmp(nm, "scope_steer_apply_row") == 0 && params != NULL) {
			float       *hidden       = *(float **)params[0];
			const float *remove_basis = *(const float **)params[1];
			const float *add_vec      = *(const float **)params[2];
			const uint32_t d_model    = *(const uint32_t *)params[3];
			const uint32_t hc_mult    = *(const uint32_t *)params[4];
			const uint32_t n_remove   = *(const uint32_t *)params[5];
			const uint32_t has_add    = *(const uint32_t *)params[6];
			const uint32_t row_offset = *(const uint32_t *)params[7];
			if (hidden && d_model > 0u && hc_mult > 0u) {
				const uint32_t n_streams = (gx < hc_mult) ? gx : hc_mult;
				for (uint32_t s = 0u; s < n_streams; s++) {
					float *row = hidden +
						     ((size_t)row_offset * (size_t)hc_mult + (size_t)s) *
							     (size_t)d_model;
					for (uint32_t k = 0u; k < n_remove && remove_basis != NULL; k++) {
						const float *u = remove_basis + (size_t)k * (size_t)d_model;
						double dot = 0.0;
						for (uint32_t i = 0u; i < d_model; i++)
							dot += (double)row[i] * (double)u[i];
						const float proj = (float)dot;
						for (uint32_t i = 0u; i < d_model; i++)
							row[i] -= proj * u[i];
					}
					if (has_add != 0u && add_vec != NULL) {
						for (uint32_t i = 0u; i < d_model; i++)
							row[i] += add_vec[i];
					}
				}
			}
		}
	}
	g_st.launch_count++;
	g_st.pending_async_ops++;
	return 0;
}

hipError_t hipStreamCreateWithFlags(hipStream_t *stream, unsigned int flags)
{
	g_st.last_stream_flags = flags;
	if (!stream)
		return 1;
	*stream = (hipStream_t)(uintptr_t)0x3000u;
	return 0;
}

hipError_t hipStreamDestroy(hipStream_t stream)
{
	(void)stream;
	return 0;
}

hipError_t hipEventCreateWithFlags(hipEvent_t *ev, unsigned int flags)
{
	g_st.last_event_flags = flags;
	if (!ev)
		return 1;
	*ev = (hipEvent_t)(uintptr_t)0x4000u;
	return 0;
}

hipError_t hipEventDestroy(hipEvent_t ev)
{
	(void)ev;
	return 0;
}

hipError_t hipEventRecord(hipEvent_t ev, hipStream_t stream)
{
	(void)ev; (void)stream;
	if (g_capture)
		g_st.illegal_capture_ops++;
	g_st.event_record_count++;
	return 0;
}

hipError_t hipEventSynchronize(hipEvent_t ev)
{
	(void)ev;
	if (g_capture)
		g_st.illegal_capture_ops++;
	g_st.event_sync_count++;
	if (g_st.fail_event_sync_after >= 0) {
		if (g_st.fail_event_sync_after == 0) {
			g_st.fail_event_sync_after = -1; /* one-shot: the failure is reported exactly once */
			return 1;                        /* the queued work stays pending */
		}
		g_st.fail_event_sync_after--;
	}
	g_st.pending_async_ops = 0;
	return 0;
}

/* -------------------------------------------------------------------------- */
/* HIP Graph stream capture                                                    */
/* -------------------------------------------------------------------------- */

hipError_t hipStreamBeginCapture(hipStream_t stream, int mode)
{
	(void)stream; (void)mode;
	g_st.capture_begin_calls++;
	if (g_st.fail_capture)
		return 801; /* hipErrorNotSupported */
	if (g_capture)
		return 401; /* hipErrorIllegalState: a capture is already open */
	g_capture = calloc(1u, sizeof(*g_capture));
	if (!g_capture)
		return 2;
	g_st.capture_active = 1;
	return 0;
}

hipError_t hipStreamEndCapture(hipStream_t stream, void **graph)
{
	(void)stream;
	if (!graph)
		return 1;
	*graph = NULL;
	if (!g_capture)
		return 401; /* hipErrorIllegalState: nothing is being captured */
	struct mock_graph *g = g_capture;
	g_capture = NULL;
	g_st.capture_active = 0;
	if (g_st.fail_end_capture) {
		mock_graph_free(g); /* an invalidated capture leaves no graph behind */
		return 901;         /* hipErrorStreamCaptureInvalidated */
	}
	if (!mock_handle_add(g_graph_tab, g)) {
		mock_graph_free(g);
		return 2;
	}
	g_st.live_graphs++;
	g_st.captures++;
	*graph = g;
	return 0;
}

hipError_t hipGraphInstantiate(void **exec, void *graph, void *err_node, char *log, size_t log_size)
{
	(void)err_node;
	if (log && log_size > 0u)
		log[0] = '\0';
	if (!exec)
		return 1;
	*exec = NULL;
	if (!mock_handle_live(g_graph_tab, graph))
		return 1;
	if (g_st.fail_instantiate)
		return 2;
	const struct mock_graph *src = (const struct mock_graph *)graph;
	struct mock_graph *e = calloc(1u, sizeof(*e));
	if (!e)
		return 2;
	if (src->n_kernels > 0) {
		e->kernels = malloc((size_t)src->n_kernels * sizeof(*e->kernels));
		if (!e->kernels) {
			free(e);
			return 2;
		}
		memcpy(e->kernels, src->kernels, (size_t)src->n_kernels * sizeof(*e->kernels));
	}
	e->n_kernels = src->n_kernels;
	e->cap       = src->n_kernels;
	if (!mock_handle_add(g_exec_tab, e)) {
		mock_graph_free(e);
		return 2;
	}
	g_st.live_graph_execs++;
	g_st.graph_instantiates++;
	*exec = e;
	return 0;
}

hipError_t hipGraphLaunch(void *exec, hipStream_t stream)
{
	(void)stream;
	if (!mock_handle_live(g_exec_tab, exec))
		return 1;
	if (g_capture) {
		g_st.illegal_capture_ops++; /* launching a graph into a capturing stream is never intended here */
		return 401;
	}
	if (g_st.fail_graph_launch)
		return 719; /* hipErrorLaunchFailure */
	const struct mock_graph *e = (const struct mock_graph *)exec;
	g_st.graph_launches++;
	g_st.graph_replayed_nodes += e->n_kernels;
	g_st.pending_async_ops++;
	return 0;
}

hipError_t hipGraphDestroy(void *graph)
{
	if (!mock_handle_take(g_graph_tab, graph)) {
		g_st.graph_bad_destroys++;
		return 1;
	}
	mock_graph_free((struct mock_graph *)graph);
	g_st.live_graphs--;
	return 0;
}

hipError_t hipGraphExecDestroy(void *exec)
{
	if (!mock_handle_take(g_exec_tab, exec)) {
		g_st.graph_bad_destroys++;
		return 1;
	}
	mock_graph_free((struct mock_graph *)exec);
	g_st.live_graph_execs--;
	return 0;
}
