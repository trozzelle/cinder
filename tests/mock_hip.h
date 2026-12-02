/*
 * Cinder Stage 2b.1: tests/mock_hip.h
 *
 * Shared state ABI between tests/mock_hip.c (build/test_mock_hip.dylib)
 * and tests/test_engine_hip_mock.cpp.
 */
#ifndef CINDER_TEST_MOCK_HIP_H
#define CINDER_TEST_MOCK_HIP_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bounded log of successful hipModuleLaunchKernel calls (kernel name + launch geometry). */
#define MOCK_HIP_LAUNCH_LOG_CAP  256
#define MOCK_HIP_LAUNCH_NAME_MAX 64

struct mock_hip_launch_record {
	char         name[MOCK_HIP_LAUNCH_NAME_MAX]; /* "" when the function handle is unknown */
	unsigned int gx, gy, gz;
	unsigned int bx, by, bz;
	unsigned int shared;
};

struct mock_hip_state {
	int          fail_init;
	int          device_count;
	int          fail_set_device;
	int          fail_get_fn_index; /* -1 = none */
	int          fail_malloc_after; /* -1 = never; 0 = fail next */
	int          fail_memcpy_after; /* -1 = never */
	int          fail_launch_after; /* -1 = never */
	int          malloc_count;
	int          free_count;
	int          active_allocs;
	int          host_malloc_count;
	int          host_free_count;
	int          memcpy_count;
	int          h2d_memcpy_count;
	size_t       h2d_memcpy_bytes;
	size_t       last_h2d_bytes;
	int          memset_count;
	int          launch_count;
	int          launch_kv_write_paged;
	int          launch_gqa_paged;
	int          launch_gqa_paged_splitk;
	int          launch_gqa_splitk_reduce;
	int          launch_gqa_sparse;
	int          launch_kv_write_legacy;
	int          launch_gqa_legacy;
	unsigned int last_splitk_gz;
	int          event_record_count;
	int          event_sync_count;
	int          module_load_count;
	int          module_unload_count;
	int          pending_async_ops;
	int          free_while_async_pending;
	int          get_fn_calls;
	unsigned int last_stream_flags;
	unsigned int last_event_flags;
	/*
	 * Appended after the original counters: successful launches in order since the last reset.
	 * launch_log_count saturates at MOCK_HIP_LAUNCH_LOG_CAP (launch_count keeps counting).
	 * Tests clear the log by zeroing launch_log_count.
	 */
	int                           launch_log_count;
	struct mock_hip_launch_record launch_log[MOCK_HIP_LAUNCH_LOG_CAP];
};

struct mock_hip_state *mock_hip_get_state(void);
void mock_hip_reset_state(void);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_TEST_MOCK_HIP_H */
