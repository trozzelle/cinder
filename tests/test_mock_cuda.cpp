/*
 * Cinder: tests/test_mock_cuda.cpp
 *
 * Mock libcinder_cuda.dylib exporting every cinder_cuda_* symbol in the C ABI
 * contract for offline ASan/UBSan testing of CudaBackend, Inkling2CudaBackend,
 * DualGpuEngine(SingleCuda), FP8 *_wmma_f16 fallback, and CUDA Graph capture.
 */
#include "mock_cuda.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#define MOCK_CUDA_EXPORT __attribute__((visibility("default")))

namespace {

constexpr int kMockMaxFns          = 512;
constexpr int kMockMaxGraphHandles = 256;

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

MOCK_CUDA_EXPORT int cinder_cuda_init(unsigned int flags)
{
	(void)flags;
	return g_st.fail_init ? 1 : 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_get_device_count(int *count)
{
	if (!count)
		return 1;
	*count = g_st.device_count;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_set_device(int device)
{
	(void)device;
	return g_st.fail_set_device ? 1 : 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_device_get_name(char *name, int len, int device)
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

MOCK_CUDA_EXPORT int cinder_cuda_device_get_cc(int *major, int *minor, int device)
{
	(void)device;
	if (g_st.fail_get_cc || !major || !minor)
		return 1;
	*major = g_st.cc_major;
	*minor = g_st.cc_minor;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_mem_get_info(size_t *free_bytes, size_t *total_bytes)
{
	if (!free_bytes || !total_bytes || g_st.total_vram_bytes == 0ull)
		return 1;
	*free_bytes  = static_cast<size_t>(g_st.total_vram_bytes);
	*total_bytes = static_cast<size_t>(g_st.total_vram_bytes);
	return 0;
}

MOCK_CUDA_EXPORT const char *cinder_cuda_get_error_name(int err)
{
	if (err == 0)
		return "cudaSuccess";
	if (err < 0)
		return std::strerror(-err);
	return "cudaErrorMock";
}

MOCK_CUDA_EXPORT int cinder_cuda_malloc(void **ptr, size_t size)
{
	if (!ptr)
		return 1;
	if (g_capture)
		g_st.illegal_capture_ops++;
	void *p = std::calloc(1u, size > 0u ? size : 16u);
	if (!p)
		return 2;
	*ptr = p;
	g_st.malloc_count++;
	g_st.active_allocs++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_free(void *ptr)
{
	if (!ptr)
		return 0;
	if (g_capture)
		g_st.illegal_capture_ops++;
	std::free(ptr);
	g_st.free_count++;
	g_st.active_allocs--;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_host_malloc(void **ptr, size_t size, unsigned int flags)
{
	(void)flags;
	if (!ptr)
		return 1;
	if (g_capture)
		g_st.illegal_capture_ops++;
	void *p = nullptr;
	if (posix_memalign(&p, 16384u, size > 0u ? size : 16384u) != 0 || !p)
		return 2;
	std::memset(p, 0, size > 0u ? size : 16384u);
	*ptr = p;
	g_st.host_malloc_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_host_get_device_pointer(void **dev_ptr, void *host_ptr, unsigned int flags)
{
	(void)dev_ptr;
	(void)host_ptr;
	(void)flags;
	return -EOPNOTSUPP;
}

MOCK_CUDA_EXPORT int cinder_cuda_host_free(void *ptr)
{
	if (!ptr)
		return 0;
	if (g_capture)
		g_st.illegal_capture_ops++;
	std::free(ptr);
	g_st.host_free_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_memcpy_async(void *dst, const void *src, size_t size, int kind, void *stream)
{
	(void)stream;
	if (!dst || !src)
		return 1;
	if (g_capture) {
		if (kind != 3) /* only D2D is capture-safe */
			g_st.illegal_capture_ops++;
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (size > 0u)
		std::memcpy(dst, src, size);
	g_st.memcpy_count++;
	g_st.pending_async_ops++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_memset_async(void *dst, int value, size_t size, void *stream)
{
	(void)stream;
	if (!dst)
		return 1;
	if (g_capture) {
		g_st.captured_copy_nodes++;
		return 0;
	}
	if (size > 0u)
		std::memset(dst, value, size);
	g_st.memset_count++;
	g_st.pending_async_ops++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_module_load_data(void **module, const void *image)
{
	if (!module || !image || g_st.fail_module_load)
		return 1;
	*module = reinterpret_cast<void *>(static_cast<uintptr_t>(0xCA01u));
	g_st.module_load_data_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_module_load_data_ex(void **module, const void *image, size_t image_len)
{
	if (!module || !image || image_len == 0u || g_st.fail_module_load)
		return 1;
	*module = reinterpret_cast<void *>(static_cast<uintptr_t>(0xCA02u));
	g_st.module_load_data_ex_count++;
	g_st.last_module_image_len = image_len;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_module_unload(void *module)
{
	(void)module;
	g_st.module_unload_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_module_get_function(void **fn, void *module, const char *name)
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
	if (should_omit_fp8_wmma_fp8(name)) {
		*fn = nullptr;
		return 1;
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

MOCK_CUDA_EXPORT int cinder_cuda_module_launch_kernel(void *fn,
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

MOCK_CUDA_EXPORT int cinder_cuda_stream_create_with_flags(void **stream, unsigned int flags)
{
	(void)flags;
	if (!stream)
		return 1;
	*stream = reinterpret_cast<void *>(static_cast<uintptr_t>(0x2001u));
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_stream_destroy(void *stream)
{
	(void)stream;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_event_create_with_flags(void **event, unsigned int flags)
{
	(void)flags;
	if (!event)
		return 1;
	*event = reinterpret_cast<void *>(static_cast<uintptr_t>(0x3001u));
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_event_destroy(void *event)
{
	(void)event;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_event_record(void *event, void *stream)
{
	(void)event;
	(void)stream;
	if (g_capture)
		g_st.illegal_capture_ops++;
	g_st.event_record_count++;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_event_synchronize(void *event)
{
	(void)event;
	if (g_capture)
		g_st.illegal_capture_ops++;
	g_st.event_sync_count++;
	g_st.pending_async_ops = 0;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_stream_begin_capture(void *stream, int mode)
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

MOCK_CUDA_EXPORT int cinder_cuda_stream_end_capture(void *stream, void **graph)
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

MOCK_CUDA_EXPORT int cinder_cuda_graph_instantiate(void **exec,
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

MOCK_CUDA_EXPORT int cinder_cuda_graph_launch(void *exec, void *stream)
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

MOCK_CUDA_EXPORT int cinder_cuda_graph_destroy(void *graph)
{
	if (!handle_take(g_graph_tab, graph)) {
		g_st.graph_bad_destroys++;
		return 1;
	}
	delete static_cast<MockGraph *>(graph);
	g_st.live_graphs--;
	return 0;
}

MOCK_CUDA_EXPORT int cinder_cuda_graph_exec_destroy(void *exec)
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
