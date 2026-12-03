/*
 * Cinder Stage 2b.1: tests/mock_hip.c
 *
 * Minimal mock libamdhip64.dylib for offline unit & ASan/UBSan testing of
 * HipBackend (init/error rollback, HSACO validation, alloc_state OOM sync-before-free,
 * stream_dirty_ sync elision, and zero-leak VRAM teardown).
 */
#include "mock_hip.h"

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
};

#define MOCK_MAX_FNS 512
static char g_fn_names[MOCK_MAX_FNS][64];

#define MOCK_MAX_SIGS 128
static struct {
	char name[MOCK_HIP_LAUNCH_NAME_MAX];
	char sig[MOCK_HIP_MAX_ARGS + 1];
} g_sigs[MOCK_MAX_SIGS];
static int g_sig_count;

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
	memset(&g_st, 0, sizeof(g_st));
	memset(g_fn_names, 0, sizeof(g_fn_names));
	g_st.device_count = 1;
	g_st.fail_get_fn_index = -1;
	g_st.fail_malloc_after = -1;
	g_st.fail_memcpy_after = -1;
	g_st.fail_launch_after = -1;
	g_st.fail_event_sync_after = -1;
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
	const char *s = "Mock R9700 (gfx1201)";
	size_t n = strlen(s);
	if (n >= (size_t)len)
		n = (size_t)len - 1u;
	memcpy(name, s, n);
	name[n] = '\0';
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
	g_st.malloc_count++;
	g_st.active_allocs++;
	return 0;
}

hipError_t hipFree(void *ptr)
{
	if (!ptr)
		return 0;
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

hipError_t hipMemsetAsync(void *dst, int value, size_t size, hipStream_t stream)
{
	(void)stream;
	if (dst && size > 0u)
		memset(dst, value, size);
	g_st.memset_count++;
	g_st.pending_async_ops++;
	return 0;
}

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

hipError_t hipModuleLaunchKernel(hipFunction_t fn,
				 unsigned int gx, unsigned int gy, unsigned int gz,
				 unsigned int bx, unsigned int by, unsigned int bz,
				 unsigned int shared, hipStream_t stream,
				 void **params, void **extra)
{
	(void)stream; (void)params; (void)extra;
	if (g_st.fail_launch_after >= 0) {
		if (g_st.fail_launch_after == 0)
			return 1;
		g_st.fail_launch_after--;
	}
	uintptr_t raw = (uintptr_t)fn;
	const char *nm = "";
	if (raw >= 0x2000u && raw < 0x2000u + MOCK_MAX_FNS)
		nm = g_fn_names[raw - 0x2000u];
	if (g_st.launch_log_count < MOCK_HIP_LAUNCH_LOG_CAP) {
		struct mock_hip_launch_record *rec = &g_st.launch_log[g_st.launch_log_count++];
		size_t n = strlen(nm);
		if (n >= sizeof(rec->name))
			n = sizeof(rec->name) - 1u;
		memcpy(rec->name, nm, n);
		rec->name[n] = '\0';
		rec->gx = gx; rec->gy = gy; rec->gz = gz;
		rec->bx = bx; rec->by = by; rec->bz = bz;
		rec->shared = shared;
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
	g_st.event_record_count++;
	return 0;
}

hipError_t hipEventSynchronize(hipEvent_t ev)
{
	(void)ev;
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
