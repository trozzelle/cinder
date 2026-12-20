/*
 * Cinder: tests/mock_cuda.h
 *
 * Shared state ABI between tests/test_mock_cuda.cpp (test_mock_cuda.dylib)
 * and tests/test_engine_cuda_mock.cpp.
 */
#ifndef CINDER_TEST_MOCK_CUDA_H
#define CINDER_TEST_MOCK_CUDA_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOCK_CUDA_LAUNCH_LOG_CAP  4096
#define MOCK_CUDA_LAUNCH_NAME_MAX 64
#define MOCK_CUDA_GRAPH_LOG_CAP   4096

struct mock_cuda_launch_record {
	char         name[MOCK_CUDA_LAUNCH_NAME_MAX];
	unsigned int gx, gy, gz;
	unsigned int bx, by, bz;
	unsigned int shared;
};

struct mock_cuda_state {
	int                fail_init;
	int                device_count;
	int fail_set_device;
	int fail_ctx_set_current;
	int cc_major;
	int                cc_minor;
	int                fail_get_cc;
	unsigned long long total_vram_bytes;
	int                device_name_empty;
	int                omit_fp8_wmma_fp8;
	char               fail_get_fn_name[MOCK_CUDA_LAUNCH_NAME_MAX];
	int                fail_get_fn_err;
	int                fail_module_load;

	int fail_capture;
	int fail_end_capture;
	int fail_instantiate;
	int fail_graph_launch;

	int    malloc_count;
	int    free_count;
	int    active_allocs;
	int    host_malloc_count;
	int    host_free_count;
	int    memcpy_count;
	int    memset_count;
	int    module_load_count;
	int    module_load_data_count;
	int    module_unload_count;
	size_t last_module_image_len;
	int    get_fn_calls;
	int    launch_count;
	int    event_record_count;
	int    event_sync_count;
	int    pending_async_ops;
	int primary_ctx_retain_count;
	int primary_ctx_release_count;

	int capture_begin_calls;
	int capture_active;
	int captures;
	int graph_instantiates;
	int graph_launches;
	int live_graphs;
	int live_graph_execs;
	int graph_replayed_nodes;
	int captured_kernel_nodes;
	int captured_copy_nodes;
	int illegal_capture_ops;
	int graph_bad_destroys;

	int                            launch_log_count;
	struct mock_cuda_launch_record launch_log[MOCK_CUDA_LAUNCH_LOG_CAP];

	int                            graph_node_log_count;
	struct mock_cuda_launch_record graph_node_log[MOCK_CUDA_GRAPH_LOG_CAP];
};

struct mock_cuda_state *mock_cuda_get_state(void);
void mock_cuda_reset_state(void);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_TEST_MOCK_CUDA_H */
