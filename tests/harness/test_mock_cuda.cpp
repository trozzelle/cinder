/*
 * Cinder: tests/test_mock_cuda.cpp
 *
 * Mock macnv libcuda.dylib exporting the standard NVIDIA CUDA Driver API symbols
 * for offline ASan/UBSan testing of CudaBackend, Inkling2CudaBackend,
 * DualGpuEngine(SingleCuda), FP8 *_wmma_f16 fallback, and CUDA Graph capture.
 */
#include "harness/mock_cuda.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <vector>

#define MOCK_CUDA_EXPORT __attribute__((visibility("default")))

namespace {

constexpr int kMockMaxFns          = 512;
constexpr int kMockMaxGraphHandles = 256;
constexpr int kCuDevAttrCcMajor    = 75;
constexpr int kCuDevAttrCcMinor    = 76;
constexpr int kCuErrNotFound       = 500;

struct MockGraph {
	std::vector<mock_cuda_launch_record> kernels;
};

struct mock_cuda_state g_st = {};
char                   g_fn_names[kMockMaxFns][MOCK_CUDA_LAUNCH_NAME_MAX] = {};
int                    g_fn_count = 0;

MockGraph *g_capture = nullptr;
MockGraph *g_graph_tab[kMockMaxGraphHandles] = {};
MockGraph *g_exec_tab[kMockMaxGraphHandles]  = {};

bool handle_add(MockGraph **tab, MockGraph *g)
{
	for (int i = 0; i < kMockMaxGraphHandles; i++) {
		if (!tab[i]) {
			tab[i] = g;
			return true;
		}
	}
	return false;
}

bool handle_take(MockGraph **tab, const void *g)
{
	for (int i = 0; i < kMockMaxGraphHandles; i++) {
		if (g && tab[i] == g) {
			tab[i] = nullptr;
			return true;
		}
	}
	return false;
}

bool handle_live(MockGraph **tab, const void *g)
{
	for (int i = 0; i < kMockMaxGraphHandles; i++) {
		if (g && tab[i] == g)
			return true;
	}
	return false;
}

void graph_reset()
{
	delete g_capture;
	g_capture = nullptr;
	for (int i = 0; i < kMockMaxGraphHandles; i++) {
		delete g_graph_tab[i];
		g_graph_tab[i] = nullptr;
		delete g_exec_tab[i];
		g_exec_tab[i] = nullptr;
	}
}

void init_defaults()
{
	g_st.device_count = 1;
	g_st.cc_major     = 8;
	g_st.cc_minor     = 6;
}

struct DefaultsInit {
	DefaultsInit() { init_defaults(); }
} g_defaults_init;

bool should_omit_fp8_wmma_fp8(const char *name)
{
	bool omit = (g_st.omit_fp8_wmma_fp8 != 0);
	if (!omit) {
		const char *env = std::getenv("CINDER_MOCK_CUDA_OMIT_FP8_WMMA_FP8");
		omit = (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0);
	}
	if (!omit || !name)
		return false;
	return std::strcmp(name, "matmul_fp8_wmma_fp8") == 0 ||
	       std::strcmp(name, "moe_grouped_gate_up_swiglu_fp8_wmma_fp8") == 0 ||
	       std::strcmp(name, "moe_grouped_down_fp8_wmma_fp8") == 0;
}

bool is_rdna4_only_a8_symbol(const char *name)
{
	if (!name)
		return false;
	return std::strcmp(name, "matmul_exl3_wmma_a8") == 0 ||
	       std::strcmp(name, "moe_grouped_gate_up_swiglu_exl3_wmma_a8") == 0 ||
	       std::strcmp(name, "moe_grouped_down_exl3_wmma_a8") == 0 ||
	       std::strcmp(name, "matmul_fitq_wmma_a8") == 0 ||
	       std::strcmp(name, "moe_grouped_gate_up_fitq_wmma_a8") == 0 ||
	       std::strcmp(name, "moe_grouped_down_fitq_wmma_a8") == 0;
}

void record_launch(mock_cuda_launch_record *log,
		   int *count,
		   int cap,
		   const char *name,
		   unsigned int gx, unsigned int gy, unsigned int gz,
		   unsigned int bx, unsigned int by, unsigned int bz,
		   unsigned int shared)
{
	if (*count >= cap)
		return;
	mock_cuda_launch_record &rec = log[(*count)++];
	std::memset(&rec, 0, sizeof(rec));
	if (name) {
		std::strncpy(rec.name, name, MOCK_CUDA_LAUNCH_NAME_MAX - 1);
		rec.name[MOCK_CUDA_LAUNCH_NAME_MAX - 1] = '\0';
	}
	rec.gx     = gx;
	rec.gy     = gy;
	rec.gz     = gz;
	rec.bx     = bx;
	rec.by     = by;
	rec.bz     = bz;
	rec.shared = shared;
}

} /* namespace */

extern "C" {

MOCK_CUDA_EXPORT struct mock_cuda_state *mock_cuda_get_state(void)
{
	return &g_st;
}

MOCK_CUDA_EXPORT void mock_cuda_reset_state(void)
{
	graph_reset();
	std::memset(&g_st, 0, sizeof(g_st));
	std::memset(g_fn_names, 0, sizeof(g_fn_names));
	g_fn_count = 0;
	init_defaults();
}

MOCK_CUDA_EXPORT int cuInit(unsigned int flags)
{
	(void)flags;
	return g_st.fail_init ? 1 : 0;
}

MOCK_CUDA_EXPORT int cuDeviceGetCount(int *count)
{
	if (!count)
		return 1;
	*count = g_st.device_count;
	return 0;
}

MOCK_CUDA_EXPORT int cuDeviceGet(int *dev, int ordinal)
{
	if (!dev || ordinal < 0 || ordinal >= g_st.device_count)
		return 101;
	*dev = ordinal;
	return 0;
}

MOCK_CUDA_EXPORT int cuDevicePrimaryCtxRetain(void **pctx, int dev)
{
	(void)dev;
	if (!pctx || g_st.fail_set_device)
		return 1;
	*pctx = reinterpret_cast<void *>(static_cast<uintptr_t>(0x1001u));
	g_st.primary_ctx_retain_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cuDevicePrimaryCtxRelease_v2(int dev)
{
	(void)dev;
	g_st.primary_ctx_release_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cuCtxSetCurrent(void *ctx)
{
	(void)ctx;
	return (g_st.fail_set_device || g_st.fail_ctx_set_current) ? 1 : 0;
}

MOCK_CUDA_EXPORT int cuDeviceGetName(char *name, int len, int device)
{
	(void)device;
	if (!name || len <= 0)
		return 1;
	const char *s = g_st.device_name_empty ? "" : "Mock NVIDIA GeForce RTX 3090";
	size_t n = std::strlen(s);
	if (n >= static_cast<size_t>(len))
		n = static_cast<size_t>(len) - 1u;
	std::memcpy(name, s, n);
	name[n] = '\0';
	return 0;
}

MOCK_CUDA_EXPORT int cuDeviceGetAttribute(int *pi, int attrib, int device)
{
	(void)device;
	if (g_st.fail_get_cc || !pi)
		return 1;
	if (attrib == kCuDevAttrCcMajor) {
		*pi = g_st.cc_major;
		return 0;
	}
	if (attrib == kCuDevAttrCcMinor) {
		*pi = g_st.cc_minor;
		return 0;
	}
	return 1;
}

MOCK_CUDA_EXPORT int cuMemGetInfo_v2(size_t *free_bytes, size_t *total_bytes)
{
	if (!free_bytes || !total_bytes || g_st.total_vram_bytes == 0ull)
		return 1;
	*free_bytes  = static_cast<size_t>(g_st.total_vram_bytes);
	*total_bytes = static_cast<size_t>(g_st.total_vram_bytes);
	return 0;
}

MOCK_CUDA_EXPORT int cuGetErrorName(int err, const char **pstr)
{
	if (!pstr)
		return 1;
	if (err == 0)
		*pstr = "CUDA_SUCCESS";
	else if (err == kCuErrNotFound)
		*pstr = "CUDA_ERROR_NOT_FOUND";
	else if (err < 0)
		*pstr = std::strerror(-err);
	else
		*pstr = "CUDA_ERROR_MOCK";
	return 0;
}

MOCK_CUDA_EXPORT int cuMemAlloc_v2(uint64_t *dptr, size_t size)
{
	if (!dptr)
		return 1;
	if (g_capture)
		g_st.illegal_capture_ops++;
	void *p = std::calloc(1u, size > 0u ? size : 16u);
	if (!p)
		return 2;
	*dptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
	g_st.malloc_count++;
	g_st.active_allocs++;
	return 0;
}

MOCK_CUDA_EXPORT int cuMemFree_v2(uint64_t dptr)
{
	void *ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(dptr));
	if (!ptr)
		return 0;
	if (g_capture)
		g_st.illegal_capture_ops++;
	std::free(ptr);
	g_st.free_count++;
	g_st.active_allocs--;
	return 0;
}

MOCK_CUDA_EXPORT int cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t size, void *stream)
{
	(void)stream;
	void *dst_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(dst));
	if (!dst_ptr || !src)
		return 1;
	if (g_capture) {
		g_st.illegal_capture_ops++;
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (size > 0u)
		std::memcpy(dst_ptr, src, size);
	g_st.memcpy_count++;
	g_st.pending_async_ops++;
	return 0;
}

MOCK_CUDA_EXPORT int cuMemcpyDtoHAsync_v2(void *dst, uint64_t src, size_t size, void *stream)
{
	(void)stream;
	const void *src_ptr = reinterpret_cast<const void *>(static_cast<uintptr_t>(src));
	if (!dst || !src_ptr)
		return 1;
	if (g_capture) {
		g_st.illegal_capture_ops++;
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (size > 0u)
		std::memcpy(dst, src_ptr, size);
	g_st.memcpy_count++;
	g_st.pending_async_ops++;
	return 0;
}

MOCK_CUDA_EXPORT int cuMemcpyDtoDAsync_v2(uint64_t dst, uint64_t src, size_t size, void *stream)
{
	(void)stream;
	void       *dst_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(dst));
	const void *src_ptr = reinterpret_cast<const void *>(static_cast<uintptr_t>(src));
	if (!dst_ptr || !src_ptr)
		return 1;
	if (g_capture) {
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (size > 0u)
		std::memcpy(dst_ptr, src_ptr, size);
	g_st.memcpy_count++;
	g_st.pending_async_ops++;
	return 0;
}

MOCK_CUDA_EXPORT int cuMemsetD8Async(uint64_t dst, unsigned char value, size_t size, void *stream)
{
	(void)stream;
	void *dst_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(dst));
	if (!dst_ptr)
		return 1;
	if (g_capture) {
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (size > 0u)
		std::memset(dst_ptr, value, size);
	g_st.memset_count++;
	g_st.pending_async_ops++;
	return 0;
}

MOCK_CUDA_EXPORT int cuModuleLoad(void **module, const char *fname)
{
	if (!module || !fname || fname[0] == '\0' || g_st.fail_module_load)
		return 1;
	struct stat st{};
	if (::stat(fname, &st) != 0 || st.st_size <= 0)
		return 200;
	*module = reinterpret_cast<void *>(static_cast<uintptr_t>(0xCA02u));
	g_st.module_load_count++;
	g_st.last_module_image_len = static_cast<size_t>(st.st_size);
	return 0;
}

MOCK_CUDA_EXPORT int cuModuleLoadData(void **module, const void *image)
{
	if (!module || !image || g_st.fail_module_load)
		return 1;
	*module = reinterpret_cast<void *>(static_cast<uintptr_t>(0xCA01u));
	g_st.module_load_data_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cuModuleUnload(void *module)
{
	(void)module;
	g_st.module_unload_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cuModuleGetFunction(void **fn, void *module, const char *name)
{
	(void)module;
	if (!fn || !name)
		return 1;
	g_st.get_fn_calls++;
	if (g_st.fail_get_fn_name[0] != '\0' &&
	    std::strcmp(name, g_st.fail_get_fn_name) == 0) {
		*fn = nullptr;
		return g_st.fail_get_fn_err != 0 ? g_st.fail_get_fn_err : -EIO;
	}
	if (should_omit_fp8_wmma_fp8(name) || is_rdna4_only_a8_symbol(name)) {
		*fn = nullptr;
		return kCuErrNotFound;
	}
	int slot = -1;
	for (int i = 0; i < g_fn_count; i++) {
		if (std::strcmp(g_fn_names[i], name) == 0) {
			slot = i;
			break;
		}
	}
	if (slot < 0) {
		if (g_fn_count >= kMockMaxFns)
			return 1;
		slot = g_fn_count++;
		std::strncpy(g_fn_names[slot], name, MOCK_CUDA_LAUNCH_NAME_MAX - 1);
		g_fn_names[slot][MOCK_CUDA_LAUNCH_NAME_MAX - 1] = '\0';
	}
	*fn = reinterpret_cast<void *>(static_cast<uintptr_t>(slot + 1));
	return 0;
}

MOCK_CUDA_EXPORT int cuLaunchKernel(void *fn,
				    unsigned int gx, unsigned int gy, unsigned int gz,
				    unsigned int bx, unsigned int by, unsigned int bz,
				    unsigned int shared_bytes,
				    void *stream,
				    void **kernel_params,
				    void **extra)
{
	(void)stream;
	(void)kernel_params;
	(void)extra;
	if (!fn)
		return 1;
	const uintptr_t idx = reinterpret_cast<uintptr_t>(fn);
	const char *name = (idx >= 1u && idx <= static_cast<uintptr_t>(g_fn_count))
				   ? g_fn_names[idx - 1u]
				   : "";
	if (g_capture) {
		mock_cuda_launch_record rec{};
		std::strncpy(rec.name, name, MOCK_CUDA_LAUNCH_NAME_MAX - 1);
		rec.gx     = gx;
		rec.gy     = gy;
		rec.gz     = gz;
		rec.bx     = bx;
		rec.by     = by;
		rec.bz     = bz;
		rec.shared = shared_bytes;
		g_capture->kernels.push_back(rec);
		record_launch(g_st.graph_node_log, &g_st.graph_node_log_count, MOCK_CUDA_GRAPH_LOG_CAP,
			      name, gx, gy, gz, bx, by, bz, shared_bytes);
		return 0;
	}
	g_st.launch_count++;
	g_st.pending_async_ops++;
	record_launch(g_st.launch_log, &g_st.launch_log_count, MOCK_CUDA_LAUNCH_LOG_CAP,
		      name, gx, gy, gz, bx, by, bz, shared_bytes);
	return 0;
}

MOCK_CUDA_EXPORT int cuStreamCreate(void **stream, unsigned int flags)
{
	(void)flags;
	if (!stream)
		return 1;
	*stream = reinterpret_cast<void *>(static_cast<uintptr_t>(0x2001u));
	return 0;
}

MOCK_CUDA_EXPORT int cuStreamDestroy_v2(void *stream)
{
	(void)stream;
	return 0;
}

MOCK_CUDA_EXPORT int cuEventCreate(void **event, unsigned int flags)
{
	(void)flags;
	if (!event)
		return 1;
	*event = reinterpret_cast<void *>(static_cast<uintptr_t>(0x3001u));
	return 0;
}

MOCK_CUDA_EXPORT int cuEventDestroy_v2(void *event)
{
	(void)event;
	return 0;
}

MOCK_CUDA_EXPORT int cuEventRecord(void *event, void *stream)
{
	(void)event;
	(void)stream;
	if (g_capture)
		g_st.illegal_capture_ops++;
	g_st.event_record_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cuEventSynchronize(void *event)
{
	(void)event;
	if (g_capture)
		g_st.illegal_capture_ops++;
	g_st.event_sync_count++;
	g_st.pending_async_ops = 0;
	return 0;
}

MOCK_CUDA_EXPORT int cuStreamBeginCapture_v2(void *stream, int mode)
{
	(void)stream;
	(void)mode;
	g_st.capture_begin_calls++;
	if (g_st.fail_capture || g_capture)
		return 1;
	g_capture = new MockGraph();
	g_st.capture_active = 1;
	return 0;
}

MOCK_CUDA_EXPORT int cuStreamEndCapture(void *stream, void **graph)
{
	(void)stream;
	if (!g_capture)
		return 1;
	MockGraph *cap = g_capture;
	g_capture = nullptr;
	g_st.capture_active = 0;
	if (!graph || g_st.fail_end_capture) {
		delete cap;
		return 1;
	}
	if (!handle_add(g_graph_tab, cap)) {
		delete cap;
		return 1;
	}
	*graph = cap;
	g_st.captures++;
	g_st.live_graphs++;
	g_st.captured_kernel_nodes += static_cast<int>(cap->kernels.size());
	return 0;
}

MOCK_CUDA_EXPORT int cuGraphInstantiate(void **exec,
					void *graph,
					void *err_node,
					char *log,
					size_t log_size)
{
	(void)err_node;
	(void)log;
	(void)log_size;
	if (!exec || g_st.fail_instantiate || !handle_live(g_graph_tab, graph))
		return 1;
	const auto *src = static_cast<const MockGraph *>(graph);
	auto *copy = new MockGraph(*src);
	if (!handle_add(g_exec_tab, copy)) {
		delete copy;
		return 1;
	}
	*exec = copy;
	g_st.graph_instantiates++;
	g_st.live_graph_execs++;
	return 0;
}

MOCK_CUDA_EXPORT int cuGraphLaunch(void *exec, void *stream)
{
	(void)stream;
	if (g_st.fail_graph_launch || !handle_live(g_exec_tab, exec))
		return 1;
	const auto *ex = static_cast<const MockGraph *>(exec);
	g_st.graph_launches++;
	g_st.graph_replayed_nodes += static_cast<int>(ex->kernels.size());
	g_st.pending_async_ops++;
	return 0;
}

MOCK_CUDA_EXPORT int cuGraphDestroy(void *graph)
{
	if (!handle_take(g_graph_tab, graph)) {
		g_st.graph_bad_destroys++;
		return 1;
	}
	delete static_cast<MockGraph *>(graph);
	g_st.live_graphs--;
	return 0;
}

MOCK_CUDA_EXPORT int cuGraphExecDestroy(void *exec)
{
	if (!handle_take(g_exec_tab, exec)) {
		g_st.graph_bad_destroys++;
		return 1;
	}
	delete static_cast<MockGraph *>(exec);
	g_st.live_graph_execs--;
	return 0;
}

} /* extern "C" */
