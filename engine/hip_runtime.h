/*
 * Cinder: engine/hip_runtime.h
 *
 * Shared AMD HIP 7 / NVIDIA CUDA Driver runtime:
 *   - Process-shared dlopen (RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE) & symbol resolution
 *   - Explicit lib_path / module_path injection (no process-global setenv required)
 *   - Refcounted process-cached .hsaco / .cubin module loading with ELF / offload-bundle checks
 *   - Stream/event helpers and BAR0-safe chunked H2D staging (<= 128 MiB, 16 KiB aligned)
 */
#ifndef CINDER_ENGINE_HIP_RUNTIME_H
#define CINDER_ENGINE_HIP_RUNTIME_H

#include "hip_graph_cache.h"
#include "model_fit.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

namespace cinder
{

inline constexpr size_t kHipBar0H2dChunkBytes = 128u * 1024u * 1024u; /* 128 MiB (< 256 MiB BAR0) */
inline constexpr size_t kHipDartPageBytes = 16u * 1024u;              /* 16 KiB Apple DART page */

enum class GpuRuntimeFlavor : uint8_t { Hip = 0, Cuda = 1 };

struct HipRuntimeConfig {
	GpuRuntimeFlavor flavor = GpuRuntimeFlavor::Hip;
	std::string lib_path;    /* explicit injection; falls back to env/artifact_paths */
	std::string module_path; /* .hsaco or .cubin; falls back to env/artifact_paths */
	int device_id = 0;
	bool require_memset = true;
	bool require_host_alloc = false;
	bool load_module = true;
	size_t h2d_chunk_bytes = kHipBar0H2dChunkBytes;
};

struct HipRuntimeApi {
	void *dl = nullptr;
	GpuRuntimeFlavor flavor = GpuRuntimeFlavor::Hip;
	int cuda_dev = 0;
	void *cuda_ctx = nullptr;

	int (*hipInit)(unsigned int) = nullptr;
	int (*hipGetDeviceCount)(int *) = nullptr;
	int (*hipSetDevice)(int) = nullptr;
	int (*hipDeviceGetName)(char *, int, int) = nullptr;
	int (*hipMemGetInfo)(size_t *, size_t *) = nullptr;
	const char *(*hipGetErrorName)(int) = nullptr;

	int (*hipMalloc)(void **, size_t) = nullptr;
	int (*hipFree)(void *) = nullptr;
	int (*hipHostMalloc)(void **, size_t, unsigned int) = nullptr;
	int (*hipHostGetDevicePointer)(void **, void *, unsigned int) = nullptr;
	int (*hipHostFree)(void *) = nullptr;

	int (*hipMemcpyDtoDAsync)(void *, const void *, size_t, void *) = nullptr;
	int (*hipMemcpyHtoDAsync)(void *, const void *, size_t, void *) = nullptr;
	int (*hipMemcpyDtoHAsync)(void *, const void *, size_t, void *) = nullptr;
	int (*hipMemcpyAsync)(void *, const void *, size_t, int, void *) = nullptr;
	int (*hipMemsetAsync)(void *, int, size_t, void *) = nullptr;

	int (*hipModuleLoad)(void **, const char *) = nullptr;
	int (*hipModuleLoadData)(void **, const void *) = nullptr;
	int (*hipModuleUnload)(void *) = nullptr;
	int (*hipModuleGetFunction)(void **, void *, const char *) = nullptr;
	int (*hipModuleLaunchKernel)(void *, unsigned int, unsigned int, unsigned int, unsigned int,
	                             unsigned int, unsigned int, unsigned int, void *, void **,
	                             void **) = nullptr;

	int (*hipStreamCreate)(void **) = nullptr;
	int (*hipStreamCreateWithFlags)(void **, unsigned int) = nullptr;
	int (*hipStreamDestroy)(void *) = nullptr;
	int (*hipStreamSynchronize)(void *) = nullptr;

	int (*hipEventCreateWithFlags)(void **, unsigned int) = nullptr;
	int (*hipEventDestroy)(void *) = nullptr;
	int (*hipEventRecord)(void *, void *) = nullptr;
	int (*hipEventSynchronize)(void *) = nullptr;

	/* CUDA Driver API entry points (used when flavor == GpuRuntimeFlavor::Cuda) */
	int (*cuDeviceGet)(int *, int) = nullptr;
	int (*cuDevicePrimaryCtxRetain)(void **, int) = nullptr;
	int (*cuDevicePrimaryCtxRelease)(int) = nullptr;
	int (*cuCtxGetCurrent)(void **) = nullptr;
	int (*cuCtxSetCurrent)(void *) = nullptr;
	int (*cuDeviceTotalMem)(size_t *, int) = nullptr;
	int (*cuDeviceGetAttribute)(int *, int, int) = nullptr;
	int (*cuGetErrorName)(int, const char **) = nullptr;
	int (*cuMemAlloc)(uint64_t *, size_t) = nullptr;
	int (*cuMemFree)(uint64_t) = nullptr;
	int (*cuMemcpyHtoDAsync)(uint64_t, const void *, size_t, void *) = nullptr;
	int (*cuMemcpyDtoHAsync)(void *, uint64_t, size_t, void *) = nullptr;
	int (*cuMemcpyDtoDAsync)(uint64_t, uint64_t, size_t, void *) = nullptr;
	int (*cuMemsetD8Async)(uint64_t, unsigned char, size_t, void *) = nullptr;
	int (*cuModuleLoad)(void **, const char *) = nullptr;

	HipGraphApi graph{};
};

std::string format_hip_error(const HipRuntimeApi &api, int rc);

template <typename T>
inline constexpr bool is_hip_kernel_arg_v = std::is_trivially_copyable_v<std::remove_cv_t<T>> &&
                                            !std::is_null_pointer_v<std::remove_cv_t<T>>;

class HipRuntime
{
public:
	HipRuntime() = default;
	~HipRuntime();

	HipRuntime(const HipRuntime &) = delete;
	HipRuntime &operator=(const HipRuntime &) = delete;

	int init(const HipRuntimeConfig &cfg = {}, std::string *err = nullptr);
	void shutdown();

	static int probe_device_vram(const HipRuntimeConfig &cfg, uint64_t &free_bytes,
	                             uint64_t &total_bytes, std::string *err = nullptr,
	                             bool *out_vram_known = nullptr);

	/* Enumerate attached CUDA devices. Defaults to context-free metadata-only probing
	 * (cuDeviceTotalMem only, zero GPU context retention) for zero-GPU CLI/router callers;
	 * pass query_free_mem=true to retain primary contexts and query cuMemGetInfo. */
	static int probe_cuda_devices(std::vector<ExternalGpuInfo> &out,
	                              const std::string &cuda_lib_override = {},
	                              bool query_free_mem = false);

	bool ready() const
	{
		return ready_;
	}
	bool has_memset() const
	{
		return ready_ &&
		       ((api_.flavor == GpuRuntimeFlavor::Cuda) ? (api_.cuMemsetD8Async != nullptr)
		                                                : (api_.hipMemsetAsync != nullptr));
	}
	GpuRuntimeFlavor flavor() const

	{
		return api_.flavor;
	}
	const HipRuntimeApi &api() const
	{
		return api_;
	}
	void *module() const
	{
		return module_;
	}
	void *stream() const
	{
		return stream_;
	}
	const std::string &device_name() const
	{
		return device_name_;
	}
	uint64_t total_vram_bytes() const
	{
		return total_vram_bytes_;
	}
	size_t h2d_chunk_bytes() const
	{
		return h2d_chunk_bytes_;
	}

	int bind_current_thread(std::string *err = nullptr) const;
	int get_function(const char *name, void **out_fn, std::string *err = nullptr) const;
	int malloc_device(void **out_ptr, size_t nbytes, std::string *err = nullptr) const;
	void free_device(void *&ptr) const;

	/* BAR0-safe chunked H2D (<= 128 MiB per transfer, 16 KiB aligned, synced per chunk). */
	int copy_h2d_chunked(void *dst_dev, const void *src_host, size_t nbytes,
	                     void *stream_override = nullptr, std::string *err = nullptr) const;
	int copy_d2h(void *dst_host, const void *src_dev, size_t nbytes,
	             void *stream_override = nullptr, std::string *err = nullptr) const;
	int copy_d2d(void *dst_dev, const void *src_dev, size_t nbytes,
	             void *stream_override = nullptr, std::string *err = nullptr) const;
	int memset_async(void *dst_dev, int value, size_t nbytes, void *stream_override = nullptr,
	                 std::string *err = nullptr) const;
	int sync_stream(void *stream_override = nullptr, std::string *err = nullptr) const;
	std::string format_error(int rc) const;

	int launch_kernel(void *fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by,
	                  uint32_t bz, uint32_t shared_mem, void **params,
	                  void *stream_override = nullptr, std::string *err = nullptr) const;

	int launch3d(void *fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
	             uint32_t shared_mem) const
	{
		return launch_kernel(fn, gx, gy, gz, bx, 1u, 1u, shared_mem, nullptr);
	}

	template <typename... Args>
		requires(sizeof...(Args) > 0)
	int launch3d(void *fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
	             uint32_t shared_mem, Args... args) const
	{
		static_assert((is_hip_kernel_arg_v<Args> && ...),
		              "HIP kernel arguments must be trivially copyable");
		void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
		return launch_kernel(fn, gx, gy, gz, bx, 1u, 1u, shared_mem, params);
	}

	int launch(void *fn, uint32_t gx, uint32_t gy, uint32_t bx, uint32_t shared_mem) const
	{
		return launch3d(fn, gx, gy, 1u, bx, shared_mem);
	}

	template <typename... Args>
		requires(sizeof...(Args) > 0)
	int launch(void *fn, uint32_t gx, uint32_t gy, uint32_t bx, uint32_t shared_mem,
	           Args... args) const
	{
		return launch3d(fn, gx, gy, 1u, bx, shared_mem, args...);
	}

private:
	bool ready_ = false;
	bool cuda_ctx_retained_ = false;
	HipRuntimeApi api_{};
	int device_id_ = 0;
	void *module_ = nullptr;
	std::string module_cache_key_;
	void *stream_ = nullptr;
	void *sync_ev_ = nullptr;
	mutable std::mutex sync_mu_;
	std::string device_name_;
	uint64_t total_vram_bytes_ = 0u;
	size_t h2d_chunk_bytes_ = kHipBar0H2dChunkBytes;
};

/* Enumerate attached CUDA devices via HipRuntime's cached libcuda dlopen (ADR 0003). */
int probe_cuda_devices(std::vector<ExternalGpuInfo> &out, const std::string &cuda_lib_override = {},
                       bool query_free_mem = false);

} /* namespace cinder */

#endif /* CINDER_ENGINE_HIP_RUNTIME_H */
