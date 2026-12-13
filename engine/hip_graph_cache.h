/*
 * Cinder: engine/hip_graph_cache.h
 *
 * HIP Graph decode capture for the R9700 backends (engine/backend_hip.cpp, engine/inkling2_hip.cpp).
 *
 * A single-token decode step enqueues hundreds of kernels, and every hipModuleLaunchKernel over
 * macrdnad serializes kernargs and queues an AQL packet. HipGraphDecodeCache records one step with
 * hipStreamBeginCapture / hipStreamEndCapture, instantiates it once and replays it with a single
 * hipGraphLaunch. Captured kernel arguments are frozen, so everything that changes between two
 * decode steps lives in a 64-byte device buffer (DecodeStepArgs) that the indirect decode kernels
 * (*_ind in engine/kernels/r9700_ops.hip and inkling2_ops.hip) read at replay time. The backend
 * uploads that buffer with an ordinary hipMemcpyAsync BEFORE the graph runs; nothing inside the
 * captured body may copy to or from the host, synchronize, or allocate.
 *
 * The cache never makes inference depend on graphs: when the HIP runtime does not export the graph
 * API, when graphs are disabled (EngineOptions::enable_hip_graph / --no-hip-graph, CINDER_NO_HIP_GRAPH=1), or
 * when a capture, instantiate or launch fails, the step runs through the ordinary eager launches instead.
 */
#ifndef CINDER_ENGINE_HIP_GRAPH_CACHE_H
#define CINDER_ENGINE_HIP_GRAPH_CACHE_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace cinder {

/* hipStreamCaptureModeThreadLocal: the capture only sees this thread's stream operations. */
inline constexpr int kHipStreamCaptureModeThreadLocal = 1;

/*
 * Process-wide environment guard: CINDER_NO_HIP_GRAPH=1 keeps every HIP backend created afterwards eager.
 * The per-engine switch is EngineOptions::enable_hip_graph (--no-hip-graph), applied to each backend with
 * ComputeBackend::set_hip_graph_enabled.
 */
inline constexpr const char *kHipGraphDisableEnv = "CINDER_NO_HIP_GRAPH";

/*
 * True when CINDER_NO_HIP_GRAPH is set to anything other than "" or "0". Backends read it once
 * when they are created.
 */
bool hip_graph_disabled_by_env();

/*
 * Process-wide environment guard for CUDA Graph decode capture.
 */
inline constexpr const char *kCudaGraphDisableEnv = "CINDER_NO_CUDA_GRAPH";

/*
 * True when CINDER_NO_CUDA_GRAPH is set to anything other than "" or "0".
 */
bool cuda_graph_disabled_by_env();

/*
 * Function pointers resolved from libamdhip64.dylib (hipStreamBeginCapture, hipStreamEndCapture,
 * hipGraphInstantiate, hipGraphLaunch, hipGraphDestroy, hipGraphExecDestroy). Handles are opaque
 * (hipStream_t / hipGraph_t / hipGraphExec_t); every function returns a hipError_t, 0 on success.
 * All nullptr, or any one missing, means graphs are unavailable.
 */
struct HipGraphApi {
	int (*stream_begin_capture)(void *stream, int mode) = nullptr;
	int (*stream_end_capture)(void *stream, void **graph) = nullptr;
	int (*graph_instantiate)(void **exec, void *graph, void *err_node, char *log, size_t log_size) = nullptr;
	int (*graph_launch)(void *exec, void *stream) = nullptr;
	int (*graph_destroy)(void *graph) = nullptr;
	int (*graph_exec_destroy)(void *exec) = nullptr;

	bool available() const
	{
		return stream_begin_capture && stream_end_capture && graph_instantiate && graph_launch &&
		       graph_destroy && graph_exec_destroy;
	}
};

/*
 * Resolves the graph API from a dlopen() handle. The runtime may predate graph support, so a
 * missing symbol is not an error: the result is simply unavailable (all pointers null).
 */
HipGraphApi load_hip_graph_api(void *dl);

/*
 * Resolves the 6 CUDA Driver API graph symbols from a dlopen() handle to macnv's libcuda.dylib.
 */
HipGraphApi load_cuda_graph_api(void *dl);

/*
 * Identity of one captured step. Everything the recorded kernel sequence bakes in must be part of
 * the key, because a replay reuses the recording verbatim:
 *   v_start, v_end  layer / visit range the step ran,
 *   slot_id         state arena (its buffers are frozen into the kernel arguments),
 *   matmul_path     kernel family selected for the matrix products,
 *   kv_gen          backend generation, bumped whenever a buffer or weight pointer the recording
 *                   froze could have changed (state, scratch, weights, block tables),
 *   shape           caller-defined static-shape discriminator: any host-side value that changes the
 *                   recorded launch grid or the kernel sequence (e.g. an attention split count).
 */
struct HipGraphKey {
	uint32_t v_start     = 0u;
	uint32_t v_end       = 0u;
	uint32_t slot_id     = 0u;
	uint32_t matmul_path = 0u;
	uint32_t kv_gen      = 0u;
	uint32_t shape       = 0u;

	bool operator==(const HipGraphKey &) const = default;
};

/*
 * Per-step values the indirect decode kernels read from device memory (d_step_args[0..4]), so the
 * recorded kernels stay valid at every position. 20 bytes at the start of a 64-byte buffer.
 */
struct DecodeStepArgs {
	uint32_t pos     = 0u; /* position of the decoded token */
	uint32_t n_kv    = 0u; /* KV rows visible to it, itself included (pos + 1) */
	uint32_t slot_id = 0u; /* KV state slot */
	uint32_t flags   = 0u; /* reserved, zero */
	/* RoPE position of the decoded token, max(0, pos + mrope_delta); equals pos for text-only slots. KV writes
	 * and attention read pos / n_kv, only the rotary kernels read this word. */
	uint32_t rope_pos = 0u;
};
static_assert(sizeof(DecodeStepArgs) == 20u, "DecodeStepArgs is read by device code as uint32_t[5]");

/* Size of the device buffer DecodeStepArgs is uploaded into (the unused tail is reserved). */
inline constexpr size_t kDecodeStepArgsBufferBytes = 64u;

class HipGraphDecodeCache {
public:
	static constexpr size_t kMaxEntries = 8u;

	HipGraphDecodeCache() = default;
	~HipGraphDecodeCache();

	HipGraphDecodeCache(const HipGraphDecodeCache &) = delete;
	HipGraphDecodeCache &operator=(const HipGraphDecodeCache &) = delete;

	/* Installs the API (all-null disables the cache). Drops any entry of a previous API first. */
	void init(const HipGraphApi &api);

	/* Destroys every cached hipGraphExec_t and forgets earlier capture failures. */
	void invalidate_all();

	/* Number of cached graph executables. */
	size_t size() const { return count_; }

	/* True when a replay for `key` is cached. */
	bool contains(const HipGraphKey &key) const;

	/*
	 * True when run_or_capture(key, ...) will record a new capture: the API is usable, graphs have
	 * not failed since the last invalidate_all(), and `key` is not cached. The recording needs an
	 * idle stream, so callers drain the stream first.
	 */
	bool needs_capture(const HipGraphKey &key) const;

	/*
	 * Runs one step. Cached: a single hipGraphLaunch. Not cached: `record_fn` enqueues the step's
	 * kernels while the stream is capturing, the capture is instantiated, cached (evicting the least
	 * recently used entry beyond kMaxEntries and destroying its executable) and launched; the
	 * recording itself executes nothing. If graphs are unavailable, if a capture, instantiate or
	 * launch fails, or if `record_fn` fails while capturing, the capture is torn down without
	 * leaking a handle, the cache stops capturing until invalidate_all(), and `record_fn` runs once
	 * more with the stream in its ordinary eager state; its result is returned.
	 *
	 * `record_fn` is therefore called with the stream capturing or eager, and may run twice for one
	 * step: it must only enqueue stream work and may not copy to or from the host, synchronize or
	 * allocate, and must leave host state unchanged when it fails (restart from a copy).
	 *
	 * `aux` is an optional caller-defined word remembered with each graph: `record_fn` stores it
	 * while it runs, a replay restores it into *aux (the host state a step leaves behind that the
	 * skipped `record_fn` would have produced).
	 *
	 * `*used_graph` is set to whether the work ran through hipGraphLaunch.
	 */
	int run_or_capture(const HipGraphKey &key,
			   void *stream,
			   const std::function<int()> &record_fn,
			   bool *used_graph = nullptr,
			   uint64_t *aux = nullptr);

private:
	struct Entry {
		HipGraphKey key{};
		void       *exec     = nullptr;
		uint64_t    last_use = 0u;
		uint64_t    aux      = 0u;
	};

	Entry *find(const HipGraphKey &key);
	const Entry *find(const HipGraphKey &key) const;
	void destroy_entry(Entry &e);
	Entry &acquire_entry();

	HipGraphApi                    api_{};
	std::array<Entry, kMaxEntries> entries_{};
	size_t                         count_  = 0u;
	uint64_t                       tick_   = 0u;
	bool                           broken_ = false; /* a capture failed: stay eager until invalidate_all() */
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_GRAPH_CACHE_H */
