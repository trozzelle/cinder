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

/*
 * Bounded log of successful hipModuleLaunchKernel calls (kernel name + launch geometry). When a
 * kernel signature is registered (mock_hip_set_signature), the launch arguments are decoded into
 * args[] as well.
 */
#define MOCK_HIP_LAUNCH_LOG_CAP  4096
#define MOCK_HIP_LAUNCH_NAME_MAX 64
#define MOCK_HIP_MAX_ARGS        32

struct mock_hip_launch_record {
	char         name[MOCK_HIP_LAUNCH_NAME_MAX]; /* "" when the function handle is unknown */
	unsigned int gx, gy, gz;
	unsigned int bx, by, bz;
	unsigned int shared;
	int          n_args;                          /* 0 when no signature is registered */
	unsigned long long args[MOCK_HIP_MAX_ARGS];   /* pointers / u32 / u64 values; f32 as its bit pattern */
};

/*
 * Bounded log of successful hipMemcpyAsync calls (destination, source, byte count, direction): the
 * chunk structure of one large upload and the tensor layout of a shared-slab transfer are visible to
 * tests without decoding the copied bytes.
 */
#define MOCK_HIP_COPY_LOG_CAP 512

/*
 * Bounded log of kernel nodes recorded into HIP Graph captures (see the graph section of
 * mock_hip_state): the nodes of every capture in capture order, with the same decoded launch
 * geometry and arguments as launch_log records.
 */
#define MOCK_HIP_GRAPH_LOG_CAP 4096

#define MOCK_HIP_COPY_H2D 1
#define MOCK_HIP_COPY_D2H 2
#define MOCK_HIP_COPY_D2D 3

struct mock_hip_copy_record {
	const void *dst;
	const void *src;
	size_t      bytes;
	int         kind; /* MOCK_HIP_COPY_H2D / D2H / D2D (the HIP memcpy kind) */
};

/* Bounded log of successful hipMalloc calls (see alloc_log in mock_hip_state). */
#define MOCK_HIP_ALLOC_LOG_CAP 4096

struct mock_hip_alloc_record {
	const void *ptr;
	size_t      bytes; /* the requested size */
};

struct mock_hip_state {
	int          fail_init;
	int          device_count;
	int          fail_set_device;
	int          fail_get_fn_index; /* -1 = none */
	int          fail_malloc_after; /* -1 = never; 0 = fail next */
	int          fail_memcpy_after; /* -1 = never */
	int          fail_launch_after; /* -1 = never */
	int          fail_event_sync_after; /* -1 = never; n = the (n+1)-th hipEventSynchronize fails once, queued work stays pending */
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
	/*
	 * Appended after launch_log: successful copies in order since the last reset.
	 * copy_log_count saturates at MOCK_HIP_COPY_LOG_CAP (memcpy_count keeps counting); tests clear
	 * the log by zeroing copy_log_count. While copy_skip_h2d_data is nonzero a host-to-device copy
	 * is logged but moves no bytes, so a test can upload a multi-hundred-MiB plane without ever
	 * touching its pages.
	 */
	int                         copy_skip_h2d_data;
	int                         copy_log_count;
	struct mock_hip_copy_record copy_log[MOCK_HIP_COPY_LOG_CAP];
	/*
	 * Appended after copy_log: HIP Graph stream-capture emulation (hipStreamBeginCapture,
	 * hipStreamEndCapture, hipGraphInstantiate, hipGraphLaunch, hipGraphDestroy,
	 * hipGraphExecDestroy). While a capture is open, hipModuleLaunchKernel, hipMemcpyAsync and
	 * hipMemsetAsync record graph nodes instead of executing: kernel nodes land in graph_node_log
	 * and in neither launch_log nor launch_count, copy / memset nodes only bump
	 * captured_copy_nodes. hipGraphLaunch counts but never executes a kernel (the mock never does).
	 * Operations that are unsafe inside a capture (host <-> device copies, event record / sync,
	 * device and host allocation, free) still run but bump illegal_capture_ops, so a test can
	 * assert that a captured body stayed capture-safe.
	 */
	int fail_capture;           /* nonzero: hipStreamBeginCapture fails */
	int fail_end_capture;       /* nonzero: hipStreamEndCapture fails and drops the capture */
	int fail_instantiate;       /* nonzero: hipGraphInstantiate fails */
	int fail_graph_launch;      /* nonzero: hipGraphLaunch fails */
	int capture_begin_calls;    /* hipStreamBeginCapture calls, successful or not */
	int capture_active;         /* a capture is currently open */
	int captures;               /* completed captures (successful hipStreamEndCapture) */
	int graph_instantiates;     /* successful hipGraphInstantiate calls */
	int graph_launches;         /* successful hipGraphLaunch calls */
	int live_graphs;            /* hipGraph_t handles created and not yet destroyed */
	int live_graph_execs;       /* hipGraphExec_t handles created and not yet destroyed */
	int graph_replayed_nodes;   /* kernel nodes of the graphs launched (summed over graph_launches) */
	int captured_kernel_nodes;  /* kernel launches recorded into a capture (summed over captures) */
	int captured_copy_nodes;    /* memcpy / memset operations recorded into a capture */
	int illegal_capture_ops;    /* capture-unsafe operations issued while a capture was open */
	int graph_bad_destroys;     /* destroy calls on a handle that is not live */
	int graph_node_log_count;   /* saturates at MOCK_HIP_GRAPH_LOG_CAP; tests clear it by zeroing */
	struct mock_hip_launch_record graph_node_log[MOCK_HIP_GRAPH_LOG_CAP];

	/*
	 * Appended after graph_node_log: successful hipMalloc calls in order since the last reset (pointer and
	 * requested size), so a test can read the byte size of a device buffer from a pointer it saw in a launch
	 * argument. alloc_log_count saturates at MOCK_HIP_ALLOC_LOG_CAP (malloc_count keeps counting); tests clear
	 * the log by zeroing alloc_log_count. A pointer freed and allocated again appears twice: look it up from the
	 * newest entry down.
	 */
	int                          alloc_log_count;
	struct mock_hip_alloc_record alloc_log[MOCK_HIP_ALLOC_LOG_CAP];

	/*
	 * Appended after alloc_log: device memory reporting. hipMemGetInfo returns total_vram_bytes as the total
	 * (and free = total) when it is nonzero and otherwise fails, so an unconfigured mock models a runtime
	 * that cannot report VRAM. device_name_empty nonzero makes hipDeviceGetName succeed with an empty name.
	 */
	unsigned long long total_vram_bytes;
	int                device_name_empty;

	/*
	 * Appended after device_name_empty: hipEventElapsedTime emulation. A successful call writes
	 * mock_event_elapsed_ms (reset default 0.25) and bumps event_elapsed_calls; fail_event_elapsed nonzero
	 * makes it return an error. timed_event_create_count counts hipEventCreateWithFlags calls with
	 * flags == 0 (timing-enabled events); event_record_inside_capture_count counts hipEventRecord calls
	 * issued while a stream capture was open.
	 */
	float mock_event_elapsed_ms;
	int   fail_event_elapsed;
	int   event_elapsed_calls;
	int   timed_event_create_count;
	int   event_record_inside_capture_count;
};

struct mock_hip_state *mock_hip_get_state(void);
void mock_hip_reset_state(void);

/*
 * Name requested by the idx-th hipModuleGetFunction call since the last hipModuleLoadData
 * ("" when idx is out of range or the name was not recorded).
 */
const char *mock_hip_function_name(int idx);

/*
 * Register the parameter list of a kernel: one char per parameter, 'p' pointer, 'u' uint32_t,
 * 'i' int32_t, 'Q' uint64_t, 'f' float (stored as its IEEE bit pattern). Survives
 * mock_hip_reset_state. Returns 0, or -1 when the table is full or the signature is too long.
 */
int mock_hip_set_signature(const char *kernel, const char *sig);

#ifdef __cplusplus
}
#endif

#endif /* CINDER_TEST_MOCK_HIP_H */
