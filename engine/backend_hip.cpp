/*
 * Cinder Stage 2b.1 / 2b.2: engine/backend_hip.cpp
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4) HIP 7 ComputeBackend implementation
 * via dlopen(libamdhip64.dylib) + precompiled r9700_ops.hsaco, matching the
 * exact numerical and binary layout contract of CpuRefBackend and MetalBackend:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 (hybrid Gated DeltaNet linear + gated full attention)
 *   - Qwen3.5/3.6 MoE (qwen35moe: routed top-K + sigmoid-gated shared expert + MTP)
 *   - Qwen3.8-Flash-Next (qwen4exp: mHC 4-stream + QSA sparse indexer + lazy host-mmap
 *     PLE IQ4_NL + Q5_1 MoE + standalone/embedded MTP)
 *   - DeepSeek-family MLA (deepseek2 / deepseek_v2 / deepseek_v3 / kimi_k2 / glm4_moe: compressed paged
 *     [c_kv | k_pe] latent KV, absorbed Split-K decode, decompressed matrix-core prefill, noaux_tc MoE
 *     routing, embedded MTP)
 *   - 11 GGML quant types: F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16
 *   - Heterogeneous MoE expert-split (both primary and experts-only worker)
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *   - Async-only libhrx execution (hipStreamNonBlocking + hipEventDisableTiming)
 *   - Zero-copy Stage 2a shared arena reads/writes directly against r9700_gpuva
 */

#include "artifact_paths.h"
#include "backend.h"
#include "backend_state_coordinator.h"
#include "dflash2_model.h"
#include "eagle3_model.h"
#include "encoder_model.h"
#include "ggml_dequant.h"
#include "glm5_model.h"
#include "head_screen.h"
#include "hip_graph_cache.h"
#include "hip_quant_ops.h"
#include "mla_model.h"
#include "model_weight_manifest.h"
#include "moe_cold_cpu.h"
#include "moe_expert_cache.h"
#include "moe_grouping.h"
#include "prefill_kernels.h"
#include "quant_format.h"
#include "rope_math.h"
#include "scope_types.h"
#include "vision_preprocess.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace cinder {
namespace {

/* -------------------------------------------------------------------------- */
/* Minimal dynamic HIP 7 ABI (zero compile-time ROCm header dependency)       */
/* -------------------------------------------------------------------------- */

constexpr hipError_t   kHipSuccess              = 0;
constexpr int          kHipMemcpyHostToDevice   = 1;
constexpr int          kHipMemcpyDeviceToHost   = 2;
constexpr int          kHipMemcpyDeviceToDevice = 3;
constexpr unsigned int kHipStreamNonBlocking    = 1u;
constexpr unsigned int kHipEventDisableTiming   = 2u;
constexpr int          kCuDevAttrCcMajor        = 75;
constexpr int          kCuDevAttrCcMinor        = 76;

struct HipApi {
	void *dl       = nullptr;
	bool  is_cuda  = false;
	int   cuda_dev = 0;
	void *cuda_ctx = nullptr;

	hipError_t (*hipInit)(unsigned int) = nullptr;
	hipError_t (*hipGetDeviceCount)(int *) = nullptr;
	hipError_t (*hipSetDevice)(int) = nullptr;
	hipError_t (*hipDeviceGetName)(char *, int, int) = nullptr;
	hipError_t (*hipMemGetInfo)(size_t *, size_t *) = nullptr; /* optional: minimal runtimes may lack it */
	const char *(*hipGetErrorName)(hipError_t) = nullptr;

	hipError_t (*hipMalloc)(void **, size_t) = nullptr;
	hipError_t (*hipFree)(void *) = nullptr;
	hipError_t (*hipHostMalloc)(void **, size_t, unsigned int) = nullptr;
	hipError_t (*hipHostGetDevicePointer)(void **, void *, unsigned int) = nullptr;
	hipError_t (*hipHostFree)(void *) = nullptr;

	hipError_t (*hipMemcpyAsync)(void *, const void *, size_t, int, hipStream_t) = nullptr;
	hipError_t (*hipMemsetAsync)(void *, int, size_t, hipStream_t) = nullptr;

	hipError_t (*hipModuleLoadData)(hipModule_t *, const void *) = nullptr;
	hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
	hipError_t (*hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *) = nullptr;
	hipError_t (*hipModuleLaunchKernel)(hipFunction_t,
					    unsigned int, unsigned int, unsigned int,
					    unsigned int, unsigned int, unsigned int,
					    unsigned int, hipStream_t,
					    void **, void **) = nullptr;

	hipError_t (*hipStreamCreateWithFlags)(hipStream_t *, unsigned int) = nullptr;
	hipError_t (*hipStreamDestroy)(hipStream_t) = nullptr;

	hipError_t (*hipEventCreateWithFlags)(hipEvent_t *, unsigned int) = nullptr;
	hipError_t (*hipEventDestroy)(hipEvent_t) = nullptr;
	hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t) = nullptr;
	hipError_t (*hipEventSynchronize)(hipEvent_t) = nullptr;

	/* Standard NVIDIA CUDA Driver API (macnv libcuda.dylib) typed entry points */
	hipError_t (*cuDeviceGet)(int *, int) = nullptr;
	hipError_t (*cuDevicePrimaryCtxRetain)(void **, int) = nullptr;
	hipError_t (*cuCtxSetCurrent)(void *) = nullptr;
	hipError_t (*cuDeviceGetAttribute)(int *, int, int) = nullptr;
	hipError_t (*cuGetErrorName)(hipError_t, const char **) = nullptr;
	hipError_t (*cuMemAlloc)(uint64_t *, size_t) = nullptr;
	hipError_t (*cuMemFree)(uint64_t) = nullptr;
	hipError_t (*cuMemcpyHtoDAsync)(uint64_t, const void *, size_t, hipStream_t) = nullptr;
	hipError_t (*cuMemcpyDtoHAsync)(void *, uint64_t, size_t, hipStream_t) = nullptr;
	hipError_t (*cuMemcpyDtoDAsync)(uint64_t, uint64_t, size_t, hipStream_t) = nullptr;
	hipError_t (*cuMemsetD8Async)(uint64_t, unsigned char, size_t, hipStream_t) = nullptr;
	hipError_t (*cuModuleLoad)(hipModule_t *, const char *) = nullptr;

	/* Optional (an older runtime may lack them): HIP/CUDA Graph capture and replay. */
	HipGraphApi graph;

	hipError_t activate_device_0()
	{
		if (!is_cuda)
			return hipSetDevice(0);
		if (!cuda_ctx) {
			hipError_t rc = cuDeviceGet(&cuda_dev, 0);
			if (rc != kHipSuccess)
				return rc;
			rc = cuDevicePrimaryCtxRetain(&cuda_ctx, cuda_dev);
			if (rc != kHipSuccess)
				return rc;
		}
		return cuCtxSetCurrent(cuda_ctx);
	}

	hipError_t bind_current_thread() const
	{
		if (!is_cuda)
			return hipSetDevice ? hipSetDevice(0) : -ENODEV;
		return (cuCtxSetCurrent && cuda_ctx) ? cuCtxSetCurrent(cuda_ctx) : -ENODEV;
	}

	bool query_cc(int &maj, int &min) const
	{
		if (!is_cuda || !cuDeviceGetAttribute)
			return false;
		int a = 0, b = 0;
		if (cuDeviceGetAttribute(&a, kCuDevAttrCcMajor, cuda_dev) != kHipSuccess ||
		    cuDeviceGetAttribute(&b, kCuDevAttrCcMinor, cuda_dev) != kHipSuccess ||
		    a <= 0 || b < 0)
			return false;
		maj = a;
		min = b;
		return true;
	}

	hipError_t malloc_dev(void **ptr, size_t bytes) const
	{
		if (!is_cuda)
			return hipMalloc(ptr, bytes);
		uint64_t dptr = 0u;
		const hipError_t rc = cuMemAlloc(&dptr, bytes);
		if (rc == kHipSuccess && ptr)
			*ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(dptr));
		return rc;
	}

	hipError_t free_dev(void *ptr) const
	{
		if (!is_cuda)
			return hipFree(ptr);
		return cuMemFree(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
	}

	hipError_t memcpy_async(void *dst, const void *src, size_t bytes, int kind, hipStream_t s) const
	{
		if (!is_cuda)
			return hipMemcpyAsync(dst, src, bytes, kind, s);
		switch (kind) {
		case kHipMemcpyHostToDevice:
			return cuMemcpyHtoDAsync(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), src, bytes, s);
		case kHipMemcpyDeviceToHost:
			return cuMemcpyDtoHAsync(dst, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), bytes, s);
		case kHipMemcpyDeviceToDevice:
			return cuMemcpyDtoDAsync(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)),
						 static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), bytes, s);
		default:
			return 1;
		}
	}

	hipError_t memset_async(void *dst, int value, size_t bytes, hipStream_t s) const
	{
		if (!is_cuda)
			return hipMemsetAsync(dst, value, bytes, s);
		return cuMemsetD8Async(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)),
				       static_cast<unsigned char>(value & 0xFF), bytes, s);
	}
};

struct GpuRuntimeSpec {
	BackendKind kind;
	uint32_t    snap_magic;
	const char *tag;
	const char *default_device_name;
	const char *lib_name;
	const char *lib_env;
	const char *lib_flag;
	const char *code_name;
	const char *code_env;
	const char *code_flag;
	const char *graph_label;
	bool        require_elf_only;
	bool (*graph_disabled_by_env)();
	HipGraphApi (*load_graph_api)(void *);
	std::vector<std::string> (*lib_candidates)(const std::string &);

	const char *sym_init;
	const char *sym_get_device_count;
	const char *sym_set_device;
	const char *sym_device_get_name;
	const char *sym_mem_get_info;
	const char *sym_module_unload;
	const char *sym_module_get_function;
	const char *sym_module_launch_kernel;
	const char *sym_stream_create_with_flags;
	const char *sym_stream_destroy;
	const char *sym_event_create_with_flags;
	const char *sym_event_destroy;
	const char *sym_event_record;
	const char *sym_event_synchronize;
};
const GpuRuntimeSpec &hip_runtime_spec()
{
	static const GpuRuntimeSpec kSpec{
		BackendKind::Hip,
		kSnapMagicHip,
		"HipBackend",
		"AMD GPU (HIP)",
		"libamdhip64.dylib",
		"CINDER_HIP_LIB",
		"--hip-lib",
		"r9700_ops.hsaco",
		"CINDER_HSACO",
		"--hsaco",
		"HIP Graph",
		false,
		&hip_graph_disabled_by_env,
		&load_hip_graph_api,
		&engine::hip_lib_candidates,
		"hipInit",
		"hipGetDeviceCount",
		"hipSetDevice",
		"hipDeviceGetName",
		"hipMemGetInfo",
		"hipModuleUnload",
		"hipModuleGetFunction",
		"hipModuleLaunchKernel",
		"hipStreamCreateWithFlags",
		"hipStreamDestroy",
		"hipEventCreateWithFlags",
		"hipEventDestroy",
		"hipEventRecord",
		"hipEventSynchronize",
	};
	return kSpec;
}

const GpuRuntimeSpec &cuda_runtime_spec()
{
	static const GpuRuntimeSpec kSpec{
		BackendKind::Cuda,
		kSnapMagicCuda,
		"CudaBackend",
		"NVIDIA GPU (CUDA)",
		"libcuda.dylib",
		"CINDER_CUDA_LIB",
		"--cuda-lib",
		"cuda_sm86_ops.cubin",
		"CINDER_CUBIN",
		"--cubin",
		"CUDA Graph",
		true,
		&cuda_graph_disabled_by_env,
		&load_cuda_graph_api,
		&engine::cuda_lib_candidates,
		"cuInit",
		"cuDeviceGetCount",
		"cuCtxSetCurrent",
		"cuDeviceGetName",
		"cuMemGetInfo_v2",
		"cuModuleUnload",
		"cuModuleGetFunction",
		"cuLaunchKernel",
		"cuStreamCreate",
		"cuStreamDestroy_v2",
		"cuEventCreate",
		"cuEventDestroy_v2",
		"cuEventRecord",
		"cuEventSynchronize",
	};
	return kSpec;
}

template <typename FnPtr>
bool load_sym(void *dl, const char *tag, const char *name, FnPtr &out, bool required = true)
{
	if (!name) {
		out = nullptr;
		return !required;
	}
	void *sym = dlsym(dl, name);
	if (!sym) {
		if (required)
			std::fprintf(stderr, "%s: missing symbol '%s'\n", tag, name);
		out = nullptr;
		return !required;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

const char *hip_err_str(const HipApi *api, hipError_t err)
{
	if (api) {
		if (api->is_cuda && api->cuGetErrorName) {
			const char *s = nullptr;
			if (api->cuGetErrorName(err, &s) == kHipSuccess && s)
				return s;
		} else if (api->hipGetErrorName) {
			const char *s = api->hipGetErrorName(err);
			if (s)
				return s;
		}
	}
	return "gpuError";
}

std::string resolve_runtime_lib_path(const GpuRuntimeSpec &spec, const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (spec.kind == BackendKind::Cuda) {
		if (std::string env = engine::resolve_env_cuda_lib(); !env.empty())
			return env;
		if (std::string rel = engine::first_readable(spec.lib_candidates(engine::executable_dir()));
		    !rel.empty())
			return rel;
		const char *macnv_home = std::getenv("MACNV_HOME");
		const char *home       = std::getenv("HOME");
		return engine::first_readable(engine::macnv_cuda_lib_candidates(
			macnv_home ? macnv_home : "", home ? home : ""));
	}
	if (std::string env = engine::resolve_env_hip_lib(); !env.empty())
		return env;
	if (std::string rel = engine::first_readable(spec.lib_candidates(engine::executable_dir()));
	    !rel.empty())
		return rel;
	const char *macrdna_home = std::getenv("MACRDNA_HOME");
	const char *home         = std::getenv("HOME");
	return engine::first_readable(engine::macrdna_hip_lib_candidates(
		macrdna_home ? macrdna_home : "", home ? home : ""));
}

std::string resolve_code_object_path(const GpuRuntimeSpec &spec,
				     const HipApi &api,
				     const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (const char *env = std::getenv(spec.code_env); env && env[0] != '\0')
		return std::string(env);

	if (spec.kind == BackendKind::Cuda) {
		int cc_major = 8;
		int cc_minor = 6;
		int maj = 0, min = 0;
		if (api.query_cc(maj, min)) {
			cc_major = maj;
			cc_minor = min;
		}
		return engine::first_readable(
			engine::cubin_candidates(engine::executable_dir(), cc_major, cc_minor));
	}
	return engine::first_readable(engine::hsaco_candidates(engine::executable_dir()));
}

bool read_binary_file(const std::string &path, std::vector<uint8_t> &out)
{
	constexpr std::streamoff kMaxCodeBytes = 64 * 1024 * 1024;
	std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
	if (!ifs.is_open())
		return false;
	const std::streamoff sz = ifs.tellg();
	if (sz <= 0 || sz > kMaxCodeBytes)
		return false;
	out.resize(static_cast<size_t>(sz));
	ifs.seekg(0, std::ios::beg);
	return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

const HipApi *acquire_gpu_api(const GpuRuntimeSpec &spec, const std::string &lib_path, bool quiet = false)
{
	const size_t slot = (spec.kind == BackendKind::Cuda) ? 1u : 0u;
	static std::mutex g_mu[2];
	static HipApi     g_api[2];
	static bool       g_ready[2] = {false, false};

	std::lock_guard<std::mutex> lk(g_mu[slot]);
	if (g_ready[slot])
		return &g_api[slot];

	std::string resolved = resolve_runtime_lib_path(spec, lib_path);
	if (resolved.empty()) {
		if (!quiet) {
			std::fprintf(stderr,
				     "%s: could not locate %s (install %s, pass %s, or set %s / %s / %s)\n",
				     spec.tag, spec.lib_name,
				     (spec.kind == BackendKind::Cuda) ? "macnv" : "macrdna",
				     spec.lib_flag, spec.lib_env,
				     (spec.kind == BackendKind::Cuda) ? "MACNV_CUDA_LIB" : "MACRDNA_HIP_LIB",
				     (spec.kind == BackendKind::Cuda) ? "MACNV_HOME" : "MACRDNA_HOME");
		}
		return nullptr;
	}

	void *dl = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!dl) {
		if (!quiet) {
			std::fprintf(stderr, "%s: dlopen(%s) failed: %s\n",
				     spec.tag, resolved.c_str(), dlerror());
		}
		return nullptr;
	}
	HipApi api{};
	api.dl      = dl;
	api.is_cuda = (spec.kind == BackendKind::Cuda);
	bool ok = true;
	ok &= load_sym(dl, spec.tag, spec.sym_init,                    api.hipInit);
	ok &= load_sym(dl, spec.tag, spec.sym_get_device_count,        api.hipGetDeviceCount);
	ok &= load_sym(dl, spec.tag, spec.sym_device_get_name,         api.hipDeviceGetName);
	(void)load_sym(dl, spec.tag, spec.sym_mem_get_info,            api.hipMemGetInfo, false);
	ok &= load_sym(dl, spec.tag, spec.sym_module_unload,           api.hipModuleUnload);
	ok &= load_sym(dl, spec.tag, spec.sym_module_get_function,     api.hipModuleGetFunction);
	ok &= load_sym(dl, spec.tag, spec.sym_module_launch_kernel,    api.hipModuleLaunchKernel);
	ok &= load_sym(dl, spec.tag, spec.sym_stream_create_with_flags, api.hipStreamCreateWithFlags);
	ok &= load_sym(dl, spec.tag, spec.sym_stream_destroy,          api.hipStreamDestroy);
	ok &= load_sym(dl, spec.tag, spec.sym_event_create_with_flags, api.hipEventCreateWithFlags);
	ok &= load_sym(dl, spec.tag, spec.sym_event_destroy,           api.hipEventDestroy);
	ok &= load_sym(dl, spec.tag, spec.sym_event_record,            api.hipEventRecord);
	ok &= load_sym(dl, spec.tag, spec.sym_event_synchronize,       api.hipEventSynchronize);
	if (api.is_cuda) {
		ok &= load_sym(dl, spec.tag, "cuDeviceGet",              api.cuDeviceGet);
		ok &= load_sym(dl, spec.tag, "cuDevicePrimaryCtxRetain", api.cuDevicePrimaryCtxRetain);
		ok &= load_sym(dl, spec.tag, "cuCtxSetCurrent",          api.cuCtxSetCurrent);
		(void)load_sym(dl, spec.tag, "cuDeviceGetAttribute",     api.cuDeviceGetAttribute, false);
		(void)load_sym(dl, spec.tag, "cuGetErrorName",           api.cuGetErrorName, false);
		ok &= load_sym(dl, spec.tag, "cuMemAlloc_v2",            api.cuMemAlloc);
		ok &= load_sym(dl, spec.tag, "cuMemFree_v2",             api.cuMemFree);
		ok &= load_sym(dl, spec.tag, "cuMemcpyHtoDAsync_v2",     api.cuMemcpyHtoDAsync);
		ok &= load_sym(dl, spec.tag, "cuMemcpyDtoHAsync_v2",     api.cuMemcpyDtoHAsync);
		ok &= load_sym(dl, spec.tag, "cuMemcpyDtoDAsync_v2",     api.cuMemcpyDtoDAsync);
		ok &= load_sym(dl, spec.tag, "cuMemsetD8Async",          api.cuMemsetD8Async);
		ok &= load_sym(dl, spec.tag, "cuModuleLoad",             api.cuModuleLoad);
		(void)load_sym(dl, spec.tag, "cuModuleLoadData",         api.hipModuleLoadData, false);
	} else {
		ok &= load_sym(dl, spec.tag, "hipSetDevice",             api.hipSetDevice);
		(void)load_sym(dl, spec.tag, "hipGetErrorName",          api.hipGetErrorName, false);
		ok &= load_sym(dl, spec.tag, "hipMalloc",                api.hipMalloc);
		ok &= load_sym(dl, spec.tag, "hipFree",                  api.hipFree);
		ok &= load_sym(dl, spec.tag, "hipHostMalloc",            api.hipHostMalloc);
		ok &= load_sym(dl, spec.tag, "hipHostGetDevicePointer",  api.hipHostGetDevicePointer);
		ok &= load_sym(dl, spec.tag, "hipHostFree",              api.hipHostFree);
		ok &= load_sym(dl, spec.tag, "hipMemcpyAsync",           api.hipMemcpyAsync);
		ok &= load_sym(dl, spec.tag, "hipMemsetAsync",           api.hipMemsetAsync);
		ok &= load_sym(dl, spec.tag, "hipModuleLoadData",        api.hipModuleLoadData);
	}

	if (!ok) {
		dlclose(dl);
		return nullptr;
	}

	hipError_t hrc = api.hipInit(0u);
	if (hrc != kHipSuccess) {
		if (!quiet) {
			std::fprintf(stderr, "%s: %s(0) failed: %d (%s)\n",
				     spec.tag, spec.sym_init, hrc, hip_err_str(&api, hrc));
		}
		dlclose(dl);
		return nullptr;
	}

	int count = 0;
	hrc = api.hipGetDeviceCount(&count);
	if (hrc != kHipSuccess || count < 1) {
		if (!quiet) {
			std::fprintf(stderr, "%s: %s failed: rc=%d count=%d\n",
				     spec.tag, spec.sym_get_device_count, hrc, count);
		}
		/* Avoid dlclose() after init succeeded to prevent runtime teardown races. */
		return nullptr;
	}

	hrc = api.activate_device_0();
	if (hrc != kHipSuccess) {
		if (!quiet) {
			std::fprintf(stderr, "%s: %s(0) failed: %d (%s)\n",
				     spec.tag, spec.sym_set_device, hrc, hip_err_str(&api, hrc));
		}
		return nullptr;
	}

	api.graph = spec.load_graph_api(dl);

	g_api[slot]   = api;
	g_ready[slot] = true;
	return &g_api[slot];
}

/* Device 0 marketing name, or a generic label when the runtime reports none. */
std::string query_hip_device_name(const GpuRuntimeSpec &spec, const HipApi &api)
{
	char name[128];
	std::memset(name, 0, sizeof(name));
	if (api.hipDeviceGetName(name, static_cast<int>(sizeof(name)), api.is_cuda ? api.cuda_dev : 0) == kHipSuccess &&
	    name[0] != '\0')
		return std::string(name);
	return spec.default_device_name;
}

/* Device 0 total memory in bytes via the optional mem_get_info; 0 when unavailable or failed. */
uint64_t query_hip_total_vram(const HipApi &api)
{
	if (!api.hipMemGetInfo)
		return 0u;
	size_t free_b = 0u, total_b = 0u;
	if (api.hipMemGetInfo(&free_b, &total_b) != kHipSuccess)
		return 0u;
	return static_cast<uint64_t>(total_b);
}

inline unsigned int align16_u32(size_t n)
{
	return static_cast<unsigned int>((n + 15u) & ~size_t{15u});
}

inline void *ptr_add_bytes(void *base, size_t offset)
{
	return static_cast<uint8_t *>(base) + offset;
}

inline void *slot_ptr(void *base, uint32_t slot_id, size_t stride)
{
	return base ? ptr_add_bytes(base, static_cast<size_t>(slot_id) * stride) : nullptr;
}

/* Mamba-2 SSM kernels: (head, row) waves per 256-thread block (kMamba2RowsPerBlock in mamba2_ops.hip) */
constexpr uint32_t kMamba2RowsPerBlock = 8u;

constexpr uint32_t kMaxSplitK         = 32u;
constexpr uint32_t kMaxGqaSplitK      = 64u;
constexpr uint32_t kSplitKMinSeq      = 512u;
constexpr uint32_t kHipSplitKTargetWg = 128u; /* 2x 64 R9700 CUs */
constexpr uint32_t kGqaSplitKTargetWg = 384u; /* ~4.7x 82 Ampere SMs / 6x 64 RDNA4 CUs */
constexpr uint32_t kHipFlashAttnTileQ = 64u; /* query rows per gqa_paged_flash_* workgroup */

/*
 * DFlash2 drafter limits (kDflash2MaxTopK matches r9700_ops.hip; kDflash2MaxKeys caps dynamic attention LDS).
 * load_dflash2_drafter() refuses a checkpoint beyond them before it touches device state.
 */
constexpr uint32_t kDflash2MaxKeys     = 8208u; /* sliding_window + block_size ceiling for dynamic attention LDS */
constexpr uint32_t kDflash2MaxBlock    = 16u;
constexpr uint32_t kDflash2MaxTopK     = 32u;
constexpr uint32_t kDflash2MaxHeadDim  = 256u;
constexpr uint32_t kDflash2IngestChunk = 128u;  /* context rows one ingest pass projects through the drafter */

constexpr uint32_t kEagle3MaxHeadDim        = 256u;
constexpr uint32_t kEagle3IngestChunk       = 128u;
constexpr uint32_t kEagle3DefaultDraftSteps = 16u;

/* Token-grouped MoE prefill: tile_m matches the 64x64 WMMA block, and moe_group_tokens (one 256-thread
 * workgroup, LDS counters) handles at most this many local experts. */
constexpr uint32_t kMoeGroupTileM           = 64u;
constexpr uint32_t kMoeGroupMaxLocalExperts = 512u;

/*
 * DeepSeek-family MLA (mla_ops.hip). The kernels stage one latent row, one head's no-RoPE query slice and the
 * router's per-expert scores in static LDS, so the geometry they serve is bounded; load_model() refuses a
 * wider model before it touches device state. kMlaFlashMaxDim only gates the matrix-core prefill: wider heads
 * prefill through the absorbed kernels instead.
 */
constexpr uint32_t kMlaMaxKvLora        = 1024u; /* MLA_MAX_KVL */
constexpr uint32_t kMlaMaxRope          = 128u;  /* MLA_MAX_ROPE */
constexpr uint32_t kMlaMaxNope          = 512u;  /* MLA_MAX_NOPE */
constexpr uint32_t kMlaFlashMaxDim      = 256u;  /* MLA_FA_MAX_DQ / MLA_FA_MAX_DV */
constexpr uint32_t kMlaRouterMaxExperts = 1024u; /* MLA_ROUTER_MAX_EXPERTS */
constexpr uint32_t kMlaRouterMaxGroups  = 128u;  /* MLA_ROUTER_MAX_GROUPS */
constexpr uint32_t kMlaRouterMaxTopK    = 64u;   /* MLA_ROUTER_MAX_TOPK */

/* Items one absorbed attention launch covers: a decode batch (kMaxBatchSlots) or a call below the prefill threshold. */
constexpr uint32_t kMlaAbsMaxItems = std::max(kMlaDecompressMinTokens - 1u, kMaxBatchSlots);

/*
 * GLM-5.3-Flash (glm5_ops.hip): the generalized mHC, KDA and DSA kernels stage their working sets in static LDS and registers,
 * so the geometry they serve is bounded; load_model() refuses a wider model before it touches device state.
 */
constexpr uint32_t kGlm5MaxHc       = 16u;    /* GLM5_MAX_HC: residual streams */
constexpr uint32_t kKdaMaxHeadDim   = 128u;   /* KDA_MAX_HD */
constexpr uint32_t kKdaMaxConvHist  = 7u;     /* KDA_MAX_CONV_HIST: conv_kernel - 1 */
constexpr uint32_t kDsaMaxHeadDim   = 256u;   /* DSA_MAX_HD */
constexpr uint32_t kDsaMaxHeads     = 64u;    /* DSA_MAX_HEADS */
constexpr uint32_t kDsaMaxQRow      = 8192u;  /* DSA_MAX_QROW: heads * head_dim staged in LDS */
constexpr uint32_t kDsaMaxKpool     = 16u;    /* DSA_MAX_KPOOL */
constexpr uint32_t kDsaMaxBlocks    = 65536u; /* DSA_MAX_BLOCKS: pooled blocks one sequence's top-k select holds */
constexpr uint32_t kDsaScoreBlocks  = 64u;    /* DSA_SCORE_BLOCKS: blocks one dsa_index_score workgroup scores */
constexpr uint32_t kGlm5SparseItems = 64u;    /* queries per sparse DSA launch group */
constexpr uint32_t kKdaSubBatch     = 512u;   /* tokens per KDA scratch pass (a multiple of the 32-token WY chunk) */

/* Decompressed prefill keeps at most this many bytes of per-head k_nope | v (and latent rows) resident per key chunk. */
constexpr size_t kMlaPrefillScratchBytes = size_t{192} << 20;

/*
 * 0, or -ENOTSUP when the Mamba-2 / ShortConv / non-gated FFN kernels cannot serve the model: Mamba-2 keeps one SSM
 * state row in kMamba2StateRegs registers per lane (d_state <= 256), and the decoder's non-gated FFN activation is ReLU^2.
 * Checked before any device state changes.
 */
int validate_hybrid_support(const char *tag, const ModelConfig &cfg,
                            const ModelWeightManifest &manifest)
{
	if (manifest.has_any_mamba2 && (cfg.ssm_key_dim > 256u || cfg.ssm_val_dim == 0u)) {
		std::fprintf(stderr,
		             "%s: Mamba-2 d_state=%u exceeds the supported 256 (head_dim=%u)\n",
		             tag, cfg.ssm_key_dim, cfg.ssm_val_dim);
		return -ENOTSUP;
	}
	if (!cfg.is_bidirectional()) {
		const bool dense_bad = ffn_activation_is_non_gated(cfg.ffn_act) &&
		                       cfg.ffn_act != FfnActivation::ReLU2;
		const bool moe_bad = cfg.is_moe() && ffn_activation_is_non_gated(cfg.moe_ffn_act) &&
		                     cfg.moe_ffn_act != FfnActivation::ReLU2;
		if (dense_bad || moe_bad) {
			std::fprintf(stderr,
			             "%s: decoder non-gated FFN activation other than ReLU^2 is "
			             "not supported\n",
			             tag);
			return -ENOTSUP;
		}
	}
	return 0;
}

/* 0, or -ENOTSUP when the MLA / GLM-5.3 kernels cannot serve the model; checked before any device state changes. */
int validate_mla_support(const ModelConfig &cfg, const ModelWeightManifest &manifest)
{
	const auto reject = [](const char *what, uint32_t value, uint32_t limit) {
		std::fprintf(stderr, "HipBackend: MLA/noaux_tc %s=%u exceeds the kernel limit %u\n",
		             what, value, limit);
		return -ENOTSUP;
	};
	if (!manifest.experts_only && manifest.has_any_moe && cfg.uses_noaux_tc_router()) {
		if (cfg.n_experts > kMlaRouterMaxExperts)
			return reject("n_experts", cfg.n_experts, kMlaRouterMaxExperts);
		if (cfg.n_experts_used > kMlaRouterMaxTopK)
			return reject("n_experts_used", cfg.n_experts_used, kMlaRouterMaxTopK);
		if (cfg.n_group > kMlaRouterMaxGroups)
			return reject("n_group", cfg.n_group, kMlaRouterMaxGroups);
	}
	if (!cfg.uses_mla())
		return 0;
	if (!manifest.experts_only) {
		const MlaParams &p = cfg.mla;
		if (p.kv_lora_rank > kMlaMaxKvLora)
			return reject("kv_lora_rank", p.kv_lora_rank, kMlaMaxKvLora);
		if (p.rope_dim() > kMlaMaxRope)
			return reject("qk_rope_head_dim", p.rope_dim(), kMlaMaxRope);
		if (p.qk_nope_head_dim > kMlaMaxNope)
			return reject("qk_nope_head_dim", p.qk_nope_head_dim, kMlaMaxNope);
		if (cfg.is_glm5()) {
			if (cfg.hc_mult == 0u || cfg.hc_mult > kGlm5MaxHc)
				return reject("hc_mult", cfg.hc_mult, kGlm5MaxHc);
			if (manifest.has_any_kda) {
				const KdaParams &kp = cfg.glm5.kda;
				if (kp.head_dim == 0u || kp.head_dim > kKdaMaxHeadDim)
					return reject("kda head_dim", kp.head_dim, kKdaMaxHeadDim);
				if (kp.conv_hist() > kKdaMaxConvHist)
					return reject("kda conv history", kp.conv_hist(), kKdaMaxConvHist);
			}
			if (manifest.has_any_dsa || (manifest.mtp.present && manifest.mtp.layer.dsa_indexer.present)) {
				const DsaIndexerParams &dp = cfg.glm5.dsa;
				if (dp.head_dim == 0u || dp.head_dim > kDsaMaxHeadDim)
					return reject("indexer head_dim", dp.head_dim, kDsaMaxHeadDim);
				if (dp.n_heads == 0u || dp.n_heads > kDsaMaxHeads)
					return reject("indexer heads", dp.n_heads, kDsaMaxHeads);
				if (static_cast<uint64_t>(dp.n_heads) * dp.head_dim > kDsaMaxQRow)
					return reject("indexer heads * head_dim", dp.n_heads * dp.head_dim, kDsaMaxQRow);
				if (dp.kpool == 0u || dp.kpool > kDsaMaxKpool)
					return reject("index_kpool", dp.kpool, kDsaMaxKpool);
				if (p.rope_dim() > dp.head_dim)
					return reject("qk_rope_head_dim", p.rope_dim(), dp.head_dim);
				if (dp.topk < dp.kpool || (dp.topk % dp.kpool) != 0u) {
					std::fprintf(stderr, "HipBackend: index_topk=%u must be a positive multiple of index_kpool=%u\n",
						     dp.topk, dp.kpool);
					return -ENOTSUP;
				}
			}
		}
	}
	return 0;
}

inline uint32_t choose_split_k(uint32_t max_seq,
			       uint32_t n_heads,
			       uint32_t n_items,
			       uint32_t target_wg,
			       uint32_t max_splits = kMaxSplitK,
			       uint32_t min_seq_per_split = 256u)
{
	if (max_seq < kSplitKMinSeq || n_heads == 0u || n_items == 0u)
		return 1u;
	const uint64_t active_wg = static_cast<uint64_t>(n_heads) * n_items;
	if (active_wg >= target_wg)
		return 1u;
	const uint32_t want   = static_cast<uint32_t>((target_wg + active_wg - 1u) / active_wg);
	const uint32_t by_seq = max_seq / min_seq_per_split;
	return std::clamp(std::min(want, by_seq), 2u, max_splits);
}

/*
 * Marks a decode step that is recorded for, or runs in place of, a HIP Graph: its position-dependent
 * kernels are the indirect variants that read DecodeStepArgs, and attention uses the split count the
 * graph was keyed with.
 */
struct GraphDecodeStep {
	uint32_t n_splits     = 1u;
	uint32_t qsa_n_splits = 1u;
};

/* -------------------------------------------------------------------------- */
/* HIP VRAM weight & state structs (HipWeight / HipExpertWeight in header)    */
/* -------------------------------------------------------------------------- */

struct HipMhcWeights {
	void     *norm_w   = nullptr;
	HipWeight down;
	HipWeight inject;
	HipWeight down_inject;
	HipWeight up;
	uint32_t  low_rank = 0u;
	bool      is_fused = false;
	bool      valid    = false;
};

/* GLM-5.3 generalized mHC site: fn [(2 + hc) * hc][hc * d_model], base [(2 + hc) * hc], scale [3] (all FP32). */
struct HipGlm5Hc {
	void *fn    = nullptr;
	void *base  = nullptr;
	void *scale = nullptr;
	bool  valid = false;
};

struct HipLayerWeights {
	LayerKind kind = LayerKind::FullAttention;
	uint32_t layer_index = 0u;

	void         *attn_norm_w = nullptr;
	void         *ffn_norm_w  = nullptr;

	/* Encoder (BERT / ModernBERT / EmbeddingGemma) LayerNorm biases and post-sublayer norms */
	void *attn_norm_b = nullptr;
	void *ffn_norm_b = nullptr;
	void *attn_post_norm_w = nullptr; /* Gemma 2/3 & encoders: post-attention norm weight */
	void *attn_post_norm_b = nullptr;
	void *ffn_post_norm_w = nullptr; /* Gemma 2/3 & encoders: post-FFN norm weight */
	void *ffn_post_norm_b = nullptr;
	HipMhcWeights hc_attn;
	HipMhcWeights hc_ffn;

	/* FullAttention */
	bool has_fused_qkv = false;
	HipWeight attn_q;
	HipWeight attn_k;
	HipWeight attn_v;
	HipWeight attn_qkv_full;
	HipWeight attn_output;
	void     *attn_q_bias      = nullptr;
	void     *attn_k_bias      = nullptr;
	void     *attn_v_bias      = nullptr;
	void *attn_qkv_bias = nullptr;
	void     *attn_output_bias = nullptr;
	void     *attn_q_norm_w    = nullptr;
	void     *attn_k_norm_w    = nullptr;
	void *attn_sinks = nullptr; /* per-head attention sink logits [n_heads] (gpt-oss) */
	bool      has_output_gate  = false;

	/* QSA Sparse Indexer (qwen4exp) */
	bool      has_qsa      = false;
	uint32_t  qsa_kpool    = 0u;
	HipWeight idx_q;
	HipWeight idx_k;
	void     *idx_q_norm_w = nullptr;
	void     *idx_k_norm_w = nullptr;

	/* LinearAttention (Gated DeltaNet) */
	HipWeight attn_qkv;
	HipWeight attn_gate;
	HipWeight ssm_alpha;
	HipWeight ssm_beta;
	HipWeight ssm_out;
	void     *ssm_dt_bias  = nullptr;
	void     *ssm_a        = nullptr;
	void     *ssm_conv1d_w = nullptr;
	void     *ssm_norm_w   = nullptr;

	/* Mamba-2 (Nemotron-H, Granite 4.0 Hybrid, Bamba): shares ssm_out / ssm_dt_bias / ssm_a / ssm_conv1d_w / ssm_norm_w above */
	HipWeight ssm_in; /* [d_model -> d_inner + conv_dim + n_heads]: [z | xBC | dt] */
	void *ssm_in_bias = nullptr;
	void *ssm_conv1d_bias = nullptr;
	void *ssm_d = nullptr; /* float [n_heads] */
	void *ssm_out_bias = nullptr;

	/* LFM2 ShortConv */
	HipWeight sc_in; /* [d_model -> 3 * d_model]: [B | C | x] */
	HipWeight sc_out;
	void *sc_in_bias = nullptr;
	void *sc_conv_w = nullptr; /* float [d_model][l_cache] */
	void *sc_conv_bias = nullptr;
	void *sc_out_bias = nullptr;

	/* DeepSeek-family MLA: replaces the GQA projections above (attn_output / attn_output_bias are shared) */
	bool      is_mla     = false;
	bool      mla_q_lora = false;
	HipWeight mla_q;    /* direct Q [d_model -> n_heads * qk_head_dim] */
	HipWeight mla_q_a;  /* [d_model -> q_lora_rank] */
	HipWeight mla_q_b;  /* [q_lora_rank -> n_heads * qk_head_dim] */
	HipWeight mla_kv_a; /* [d_model -> kv_lora_rank + rope] */
	HipWeight mla_kv_b; /* dense FP32 [n_heads * (nope + v)][kv_lora_rank]: W_UK then W_UV rows per head */
	void     *mla_q_a_norm_w  = nullptr;
	void     *mla_kv_a_norm_w = nullptr;
	void     *mla_q_bias      = nullptr;
	void     *mla_q_a_bias    = nullptr;
	void     *mla_kv_a_bias   = nullptr;

	/* PLE (qwen4exp) */
	bool      has_ple               = false;
	uint32_t  ple_layer_idx         = 0u;
	uint32_t  ple_key_streams       = 1u;
	uint32_t  ple_conv_streams      = 1u;
	bool      ple_k_norm_per_stream = false;
	bool      ple_h_norm_per_stream = false;
	bool      ple_c_norm_per_stream = false;
	HipWeight ple_key;
	HipWeight ple_value;
	void     *ple_key_norm_w        = nullptr;
	void     *ple_hidden_norm_w     = nullptr;
	void     *ple_conv_norm_w       = nullptr;
	void     *ple_conv1d_w          = nullptr;

	/* Dense SwiGLU FFN */
	HipWeight ffn_gate;
	HipWeight ffn_up;
	HipWeight ffn_down;
	HipWeight ffn_gate_up; /* encoder layers: fused [d_model -> 2 * d_ff], gate rows first */
	void *ffn_gate_up_bias = nullptr;
	void *ffn_gate_bias = nullptr;
	void *ffn_up_bias = nullptr;
	void *ffn_down_bias = nullptr;

	/* MoE FFN */
	bool            is_moe            = false;
	bool            moe_fused_gate_up = false;
	bool            has_shared_expert = false;
	uint32_t        exp_start         = 0u;
	uint32_t        exp_end           = 0u;
	uint32_t moe_d_ff_expert = 0u;
	HipWeight       ffn_gate_inp;
	HipExpertWeight ffn_gate_exps;
	HipExpertWeight ffn_up_exps;
	HipExpertWeight ffn_gate_up_exps;
	HipExpertWeight ffn_down_exps;
	HipWeight       ffn_gate_shexp;
	HipWeight       ffn_up_shexp;
	HipWeight       ffn_down_shexp;
	void *ffn_gate_inp_shexp = nullptr;
	void *moe_router_bias =
		nullptr; /* DeepSeek e_score_correction_bias or gpt-oss pre-gate bias [n_experts] */
	void *moe_gate_up_exps_bias = nullptr; /* [n_local * 2 * d_ff_expert] FP32 (optional) */
	void *moe_gate_exps_bias = nullptr;    /* [n_local * d_ff_expert] FP32 (optional) */
	void *moe_up_exps_bias = nullptr;      /* [n_local * d_ff_expert] FP32 (optional) */
	void *moe_down_exps_bias =
		nullptr; /* [n_local * d_in] FP32 (optional); d_in = moe_latent_dim or d_model */
	bool moe_non_gated = false; /* 2-matrix ReLU^2 experts: ffn_up_exps + ffn_down_exps only */
	bool shared_non_gated =
		false; /* 2-matrix ReLU^2 shared expert: ffn_up_shexp + ffn_down_shexp */
	uint32_t moe_latent_dim = 0u; /* Nemotron-H latent MoE width (0 = experts run at d_model) */
	HipWeight moe_latent_down;    /* [d_model -> moe_latent_dim] */
	HipWeight moe_latent_up;      /* [moe_latent_dim -> d_model] */
	void *moe_latent_down_bias = nullptr;
	void *moe_latent_up_bias =
		nullptr; /* primary only: an experts_only worker serves the bare projection */

	/*
	 * Slot-cached routed experts (ExpertSlice::cache_slots). The ffn_*_exps weights and the bias buffers above hold
	 * moe_cache_slots slots instead of every local expert, and [exp_start, exp_end) is rewritten to the slot window
	 * [0, moe_cache_slots) that the registry kernels index; the layer's real expert range lives in moe_cache_. The
	 * expert tensors stay in the model store and stream into slots on demand; tv_moe_* are the metadata copies the
	 * stream and the CPU-cold evaluator read.
	 */
	bool moe_cached = false;
	uint32_t moe_cache_slots = 0u;
	TensorView tv_moe_gate_up;
	TensorView tv_moe_gate;
	TensorView tv_moe_up;
	TensorView tv_moe_down;
	TensorView tv_moe_gate_up_bias;
	TensorView tv_moe_gate_bias;
	TensorView tv_moe_up_bias;
	TensorView tv_moe_down_bias;
	bool has_tv_moe_gate_up_bias = false;
	bool has_tv_moe_gate_bias = false;
	bool has_tv_moe_up_bias = false;
	bool has_tv_moe_down_bias = false;

	/* GLM-5.3 generalized mHC sites (attention / FFN); the layer norms above stay in use */
	HipGlm5Hc glm5_hc_attn;
	HipGlm5Hc glm5_hc_ffn;

	/* GLM-5.3 Kimi Delta Attention (q / k / v / output reuse attn_q / attn_k / attn_v / attn_output) */
	HipWeight kda_f_a; /* [d_model -> head_dim]: low-rank decay gate */
	HipWeight kda_f_b; /* [head_dim -> width] */
	HipWeight kda_g_a; /* [d_model -> head_dim]: low-rank output gate */
	HipWeight kda_g_b; /* [head_dim -> width] */
	HipWeight kda_b;   /* [d_model -> num_heads]: delta-rule step size */
	void     *kda_a_log   = nullptr; /* float [num_heads] */
	void     *kda_dt_bias = nullptr; /* float [width] */
	void     *kda_o_norm  = nullptr; /* float [head_dim] */
	void     *kda_conv    = nullptr; /* float [3 * width][conv_kernel]: q | k | v taps */

	/* GLM-5.3 DeepSeek Sparse Attention indexer (rides on the MLA projections above) */
	bool      has_dsa = false;
	HipWeight dsa_wq_b;   /* [q_lora_rank -> indexer heads * head_dim] */
	HipWeight dsa_wk;     /* [d_model -> head_dim] */
	HipWeight dsa_wproj;  /* [d_model -> indexer heads] */
	HipWeight dsa_gate;   /* [d_model -> head_dim]: key-pool gate (index_kpool > 1) */
	void     *dsa_k_norm_w = nullptr; /* float [head_dim]: indexer key LayerNorm weight */
	void     *dsa_k_norm_b = nullptr; /* float [head_dim]: its bias (absent: none) */
	void     *dsa_ape      = nullptr; /* float [kpool][head_dim]: key-pool position bias (index_kpool > 1) */

	/* Gemma 4 per-layer geometry, KV sharing, parallel dense+MoE, token PLE, and layer_scalar */
	uint32_t n_kv_heads = 0u;
	uint32_t head_dim = 0u;
	int32_t kv_source_layer = -1;
	bool k_eq_v = false;
	void *moe_router_scale = nullptr;     /* [d_model] */
	void *moe_per_expert_scale = nullptr; /* [n_experts] */
	void *ffn_pre_norm_2_w = nullptr;     /* [d_model] */
	void *ffn_post_norm_1_w = nullptr;    /* [d_model] */
	void *ffn_post_norm_2_w = nullptr;    /* [d_model] */
	bool has_gemma4_ple = false;
	HipWeight gemma4_ple_inp_gate;          /* [d_model -> gemma4_ple_dim] */
	HipWeight gemma4_ple_proj;              /* [gemma4_ple_dim -> d_model] */
	void *gemma4_ple_post_norm_w = nullptr; /* [d_model] */
	float layer_output_scale = 1.0f;

	/* Gemma 3n AltUp / Laurel / Gaussian Top-K sparsity. The tiny p x p coefficient tables stay FP32 device buffers. */
	bool has_altup = false;
	void *altup_correct_coef = nullptr;  /* float [p * p] */
	void *altup_predict_coef = nullptr;  /* float [p * p * p] */
	void *altup_correct_scale = nullptr; /* float [d_model] (absent: none) */
	void *altup_router_norm_w = nullptr; /* float [d_model] */
	HipWeight altup_router;              /* [d_model -> p] */
	bool has_laurel = false;
	HipWeight laurel_l;                 /* [d_model -> laurel_rank] */
	HipWeight laurel_r;                 /* [laurel_rank -> d_model] */
	void *laurel_post_norm_w = nullptr; /* float [d_model] */
	float ffn_sparsity_std_mul =
		-std::numeric_limits<float>::infinity(); /* finite: Gaussian Top-K gate cutoff */
};

struct HipMtpWeights {
	bool            loaded    = false;
	uint32_t        enorm_dim = 0u;
	uint32_t        hnorm_dim = 0u;
	void           *enorm_w      = nullptr;
	void           *hnorm_w      = nullptr;
	void           *head_norm_w  = nullptr;
	HipWeight       eh_proj;
	HipMhcWeights   hc_head;
	HipLayerWeights layer;
};

/*
 * One DFlash2 drafter layer on the target's GPU: F32 norms / biases, dense F16 matrices, and the F32 context KV
 * ring (absolute position p lives in slot p % kv_cap).
 */
struct HipDflash2Layer {
	void     *input_ln_w = nullptr;
	void     *post_ln_w  = nullptr;
	HipWeight q_proj;
	HipWeight k_proj;
	HipWeight v_proj;
	HipWeight o_proj;
	void     *q_bias     = nullptr;
	void     *k_bias     = nullptr;
	void     *v_bias     = nullptr;
	void     *o_bias     = nullptr;
	void     *q_norm_w   = nullptr; /* float [head_dim] (absent: no per-head Q norm) */
	void     *k_norm_w   = nullptr;
	/*
	 * DFlashGroupedConv around attention / the MLP (absent: no convolution): the F16 kernel projection
	 * [2 * taps * groups, H] and the F32 base kernel [2, taps, H].
	 */
	HipWeight attn_conv_proj;
	void     *attn_conv_base = nullptr;
	HipWeight mlp_conv_proj;
	void     *mlp_conv_base  = nullptr;
	HipWeight gate_proj;
	HipWeight up_proj;
	HipWeight down_proj;
	void     *ring_k     = nullptr; /* float [kv_cap, n_kv * head_dim] */
	void     *ring_v     = nullptr;
};

/*
 * A resident DFlash2 drafter: weights, KV rings and scratch. Every device allocation it owns is recorded in
 * allocs, so a failed load or a reload frees exactly what it made.
 */
struct HipDflash2 {
	bool                         loaded = false;
	DFlash2Config                cfg;
	uint32_t                     H = 0u, I = 0u, n_head = 0u, n_kv = 0u, head_dim = 0u, q_dim = 0u, kv_dim = 0u;
	uint32_t                     B = 0u, V = 0u, kv_cap = 0u, n_taps = 0u;
	uint32_t                     R = 0u;         /* selector rank */
	uint32_t                     topk = 1u;      /* candidates per draft position (1 = plain argmax, no selector) */
	uint32_t                     ks = 0u;        /* DFlashGroupedConv taps (0 = no conv) */
	uint32_t                     group_size = 0u;
	bool                         has_selector = false;
	bool                         own_embed    = false; /* the checkpoint ships embed_tokens; else the target's embedding */
	bool                         own_head     = false; /* the checkpoint ships lm_head; else the target's */
	bool                         head_2b      = false; /* own lm_head scored through the 2-bit draft plane */
	HipWeight                    fc;                   /* [H, n_taps * d_model] */
	void                        *fc_b          = nullptr;
	void                        *hidden_norm_w = nullptr;
	void                        *norm_w        = nullptr;
	std::vector<HipDflash2Layer> layers;
	HipWeight                    embed;                /* own embedding table [V rows, H] */
	HipWeight                    head;                 /* own dense lm_head [V rows, H] (own_head && !head_2b) */
	void                        *head_codes2   = nullptr; /* uint32 [H / 16, V] 2-bit draft plane */
	void                        *head_scales2  = nullptr; /* fp16 [H / 128, V] */
	HipWeight                    sel_proj;             /* [R, H] */
	void                        *pred_cb       = nullptr; /* fp16 [selector vocab, R] */
	void                        *succ_cb       = nullptr;
	/* scratch (one draft block / one ingest chunk) */
	void *x = nullptr, *xn = nullptr, *xc = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr;
	void *proj = nullptr, *conv = nullptr, *craw = nullptr, *gate = nullptr, *up = nullptr, *out_h = nullptr;
	void *logits = nullptr, *proj_h = nullptr, *topk_ids = nullptr, *topk_unary = nullptr;
	void *out_tok = nullptr, *tok_ids = nullptr;
	void *ctx_raw = nullptr, *ctx_proj = nullptr, *ctx_k = nullptr, *ctx_v = nullptr;
	std::vector<void *>          allocs;
	std::vector<int32_t>         host_tok_ids;
	std::vector<int32_t>         host_out_tok;
};

/*
 * One EAGLE-3 drafter layer on the target's GPU: F32 norms / biases, dense F16 projections, and linear F32
 * KV cache ([kv_cap, n_kv * head_dim]). Every device allocation belongs to HipEagle3::allocs.
 */
struct HipEagle3Layer {
	uint32_t  attn_in_dim   = 0u; /* 2 * hidden_size on layer 0 (standard EAGLE-3) or hidden_size */
	void     *input_ln_w    = nullptr;
	void     *hidden_norm_w = nullptr; /* optional */
	void     *post_ln_w     = nullptr;
	HipWeight q_proj;
	HipWeight k_proj;
	HipWeight v_proj;
	HipWeight o_proj;
	void     *q_bias        = nullptr;
	void     *k_bias        = nullptr;
	void     *v_bias        = nullptr;
	void     *o_bias        = nullptr;
	void     *q_norm_w      = nullptr;
	void     *k_norm_w      = nullptr;
	HipWeight gate_proj;
	HipWeight up_proj;
	HipWeight down_proj;
	void     *k_cache       = nullptr;
	void     *v_cache       = nullptr;
};

/*
 * Resident EAGLE-3 speculative drafter: weights, KV cache, and step scratch.
 */
struct HipEagle3 {
	bool                        loaded = false;
	Eagle3Config                cfg;
	uint32_t                    H = 0u, I = 0u, n_head = 0u, n_kv = 0u, head_dim = 0u, q_dim = 0u, kv_dim = 0u;
	uint32_t                    V = 0u, DV = 0u, n_taps = 0u;
	uint32_t                    kv_cap          = 0u;
	uint32_t                    kv_len          = 0u;
	uint64_t                    origin          = 0u;
	uint64_t                    next_pos        = 0u;
	uint32_t                    draft_cap       = 0u;
	bool                        has_seed_hidden = false;
	bool                        own_embed       = false;
	bool                        own_head        = false;
	bool                        head_2b         = false;
	HipWeight                   fc;
	void                       *fc_b            = nullptr;
	void                       *norm_w          = nullptr;
	void                       *d2t_dev         = nullptr;
	std::vector<int32_t>        host_d2t;
	std::vector<HipEagle3Layer> layers;
	HipWeight                   embed;
	HipWeight                   head;
	void                       *head_codes2     = nullptr;
	void                       *head_scales2    = nullptr;
	/* scratch */
	void *x = nullptr, *xn = nullptr, *cat_in = nullptr;
	void *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr, *proj = nullptr;
	void *gate = nullptr, *up = nullptr;
	void *ctx_fused = nullptr, *ctx_emb = nullptr, *ctx_hid = nullptr;
	void *seed_hidden = nullptr, *seed_bak = nullptr;
	void *cur_tok = nullptr, *tok_ids = nullptr, *out_tok = nullptr, *logits_steps = nullptr;
	std::vector<void *>  allocs;
	std::vector<int32_t> host_tok_ids;
	std::vector<int32_t> host_out_tok;
	std::vector<float>   host_logits_dv;
};

struct HipLayerState {
	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	void  *k_cache  = nullptr;
	void  *v_cache  = nullptr;
	size_t kv_bytes = 0u;

	/* Stage 2b.4 Head-major paged KV pools: [num_blocks, n_kv_heads, 16, row_bytes] */
	void *k_pool = nullptr;
	void *v_pool = nullptr;
	size_t k_pool_bytes = 0u;
	size_t v_pool_bytes = 0u;
	uint32_t kv_cap_blocks = 0u;

	/* Per-layer attention geometry: sliding_window > 0 attends only the last W keys; ring_blocks > 0 stores the
	 * layer's K/V in a bounded per-slot ring (slot s owns blocks [s * ring_blocks, (s + 1) * ring_blocks)). */
	uint32_t sliding_window = 0u;
	uint32_t ring_blocks = 0u;
	size_t ring_k_slot_bytes = 0u;
	size_t ring_v_slot_bytes = 0u;
	bool rope_local = false; /* layer uses the unscaled rope_theta_local table */

	/* QSA indexer caches */
	void  *idx_k_raw         = nullptr;
	void  *idx_k_pool        = nullptr;
	size_t idx_k_raw_bytes   = 0u;
	size_t idx_k_pool_bytes  = 0u;

	/* GLM-5.3 DSA indexer: per-token [key | pool gate] rows [slot][max_seq][2 * head_dim] and pooled keys [slot][blocks][head_dim] */
	void                 *dsa_idx        = nullptr;
	void                 *dsa_pool       = nullptr;
	size_t                dsa_idx_bytes  = 0u; /* per slot */
	size_t                dsa_pool_bytes = 0u; /* per slot */
	std::vector<uint32_t> dsa_pooled;          /* per slot: pooled blocks already built (host bookkeeping) */

	/* LinearAttention FP32 recurrent states + snapshots + history ring */
	void    *conv_state       = nullptr;
	void    *delta_s          = nullptr;
	void    *snap_conv_state  = nullptr;
	void    *snap_delta_s     = nullptr;
	void    *hist_conv        = nullptr;
	void    *hist_s           = nullptr;
	size_t   conv_bytes       = 0u;
	size_t   s_bytes          = 0u;
	uint32_t hist_ssm_cursor  = 0u;

	/* PLE conv1d state + snapshot + history ring */
	void    *ple_conv_state      = nullptr;
	void    *snap_ple_conv_state = nullptr;
	void    *hist_ple_conv       = nullptr;
	size_t   ple_conv_bytes      = 0u;
	uint32_t hist_ple_cursor     = 0u;
};

/* -------------------------------------------------------------------------- */
/* HipBackend implementation                                                  */
/* -------------------------------------------------------------------------- */

class HipBackend final : public ComputeBackend, private DeviceStateAdapter {
	struct HipScopeLayerCtx {
		bool                 want_reads   = false;
		bool                 want_routing = false;
		bool                 batched      = false;
		uint32_t             n_tokens     = 0u;
		std::vector<float>   reads;
		std::vector<int32_t> exp_ids;
		std::vector<float>   exp_weights;
	};

public:
	explicit HipBackend(const GpuRuntimeSpec &spec = hip_runtime_spec()) : spec_(spec) {}

	~HipBackend() override
	{
		if (hip_) {
			(void)bind_thread();
			if (stream_ && sync_ev_)
				(void)sync();

			clear_state();
			clear_scratch();
			clear_weights();
			free_dev(dummy_buf_);
			free_dev(batch_slots_buf_);
			free_dev(batch_positions_buf_);
			free_multimodal_buffers();
			free_dev(d_step_args_);
			quant_registry_.reset();

			if (sync_ev_) {
				(void)hip_->hipEventDestroy(sync_ev_);
				sync_ev_ = nullptr;
			}
			if (stream_) {
				(void)hip_->hipStreamDestroy(stream_);
				stream_ = nullptr;
			}
			if (module_) {
				(void)hip_->hipModuleUnload(module_);
				module_ = nullptr;
			}
		}
	}

	int init(const std::string &lib_path, const std::string &code_path, const HipQuantOps *extra_ops,
		 void *extra_state)
	{
		extra_ops_   = extra_ops;
		extra_state_ = extra_state;
		hip_ = acquire_gpu_api(spec_, lib_path);
		if (!hip_)
			return -ENODEV;

		hipError_t hrc = hip_->bind_current_thread();
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "%s: %s(0) failed: %d (%s)\n",
				     spec_.tag, spec_.sym_set_device, hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}
		device_name_      = query_hip_device_name(spec_, *hip_);
		total_vram_bytes_ = query_hip_total_vram(*hip_);

		if (spec_.kind == BackendKind::Hip) {
			hip_alloc_fns_.host_malloc             = hip_->hipHostMalloc;
			hip_alloc_fns_.host_get_device_pointer = hip_->hipHostGetDevicePointer;
			hip_alloc_fns_.host_free               = hip_->hipHostFree;
		}
		hrc = hip_->hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking);
		if (hrc != kHipSuccess || !stream_) {
			std::fprintf(stderr, "%s: %s failed: %d (%s)\n",
				     spec_.tag, spec_.sym_stream_create_with_flags, hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}

		hrc = hip_->hipEventCreateWithFlags(&sync_ev_, kHipEventDisableTiming);
		if (hrc != kHipSuccess || !sync_ev_) {
			std::fprintf(stderr, "%s: %s failed: %d (%s)\n",
				     spec_.tag, spec_.sym_event_create_with_flags, hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}

		std::string resolved_code = resolve_code_object_path(spec_, *hip_, code_path);
		if (resolved_code.empty()) {
			std::fprintf(stderr,
				     "%s: could not locate %s (pass %s or set %s)\n",
				     spec_.tag, spec_.code_name, spec_.code_flag, spec_.code_env);
			return -ENOENT;
		}

		std::vector<uint8_t> code_bytes;
		if (!read_binary_file(resolved_code, code_bytes)) {
			std::fprintf(stderr, "%s: failed reading code object '%s'\n",
				     spec_.tag, resolved_code.c_str());
			return -ENOENT;
		}
		const bool is_elf = (code_bytes.size() >= 64u &&
				     code_bytes[0] == 0x7Fu && code_bytes[1] == 'E' &&
				     code_bytes[2] == 'L'   && code_bytes[3] == 'F');
		const bool is_clang_bundle = !spec_.require_elf_only &&
					     (code_bytes.size() >= 64u &&
					      std::memcmp(code_bytes.data(),
							  "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0);
		const bool is_ccob = !spec_.require_elf_only &&
				     (code_bytes.size() >= 24u &&
				      std::memcmp(code_bytes.data(), "CCOB", 4u) == 0);
		if (!is_elf && !is_clang_bundle && !is_ccob) {
			std::fprintf(stderr,
				     "%s: invalid code-object header (%zu bytes) in '%s'\n",
				     spec_.tag, code_bytes.size(), resolved_code.c_str());
			return -EINVAL;
		}

		if (hip_->is_cuda && hip_->cuModuleLoad)
			hrc = hip_->cuModuleLoad(&module_, resolved_code.c_str());
		else
			hrc = hip_->hipModuleLoadData(&module_, code_bytes.data());
		if (hrc != kHipSuccess || !module_) {
			std::fprintf(stderr, "%s: module load(%s) failed: %d (%s)\n",
				     spec_.tag, resolved_code.c_str(), hrc, hip_err_str(hip_, hrc));
			return -EINVAL;
		}

		int rc = resolve_kernels();
		if (rc != 0)
			return rc;

		/* The DFlash2 drafter kernels are optional: an HSACO without them only loses the DFlash2 drafter. */
		resolve_dflash2_kernels();
		rc = resolve_encoder_kernels();
		if (rc != 0)
			return rc;
		rc = resolve_hybrid_kernels();
		if (rc != 0)
			return rc;

		dummy_buf_           = alloc_zero_dev(16u);
		batch_slots_buf_     = alloc_zero_dev(static_cast<size_t>(kMaxVerifyBatchItems) * sizeof(uint32_t));
		batch_positions_buf_ = alloc_zero_dev(static_cast<size_t>(kMaxVerifyBatchItems) * sizeof(uint32_t));
		if (!dummy_buf_ || !batch_slots_buf_ || !batch_positions_buf_)
			return -ENOMEM;

		/*
		 * Graph decode capture is optional: a runtime or code object without it, or a failed buffer,
		 * just leaves decode eager. The DecodeStepArgs buffer stays the last allocation of creation.
		 */
		if (!spec_.graph_disabled_by_env() && hip_->graph.available() && resolve_graph_kernels()) {
			d_step_args_ = alloc_zero_dev(kDecodeStepArgsBufferBytes);
			if (d_step_args_) {
				graph_cache_.init(hip_->graph);
				graph_ready_ = true;
			}
		}

		return 0;
	}

	BackendKind kind() const override { return spec_.kind; }
	std::string device_name() const override { return device_name_; }
	uint64_t total_vram_bytes() const override { return total_vram_bytes_; }

	/*
	 * Smallest per-layer bound of the quantized handlers' fixed grouped-MoE scratch, in tokens: above it a
	 * layer's grouped launch returns -ENOTSUP and that layer runs token by token (HipQuantOps::max_grouped_moe_rows).
	 */
	uint32_t max_grouped_moe_prefill_tokens() const override
	{
		if (!moe_group_scratch_wanted())
			return 0u;
		uint32_t rows = 0u;
		auto bound = [&](const HipLayerWeights &lw) {
			if (!moe_layer_supports_grouped(lw))
				return;
			const HipExpertWeight &gate_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
			const HipExpertWeight &up_w   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
			const uint32_t r = quant_registry_.max_grouped_moe_rows(
				gate_w, up_w, lw.moe_fused_gate_up, lw.ffn_down_exps, cfg_.d_model, cfg_.d_ff_expert);
			if (r != 0u)
				rows = (rows == 0u) ? r : std::min(rows, r);
		};
		for (const auto &layer : layers_)
			bound(layer);
		if (mtp_.loaded)
			bound(mtp_.layer);
		return (rows == 0u) ? 0u : std::max<uint32_t>(1u, rows / std::max<uint32_t>(1u, cfg_.n_experts_used));
	}

	/*
	 * HIP has no Metal 4 MPP path: Auto, Scalar and Wmma are accepted (Auto resolves to the RDNA 4
	 * matrix cores), Mpp fails fast.
	 */
	int set_matmul_path(MatmulPath path) override
	{
		if (path == MatmulPath::Mpp)
			return -ENOTSUP;
		invalidate_graphs(); /* captured launches froze the kernel family */
		matmul_path_ = path;
		return 0;
	}

	MatmulPath active_matmul_path() const override
	{
		return (matmul_path_ == MatmulPath::Auto) ? MatmulPath::Wmma : matmul_path_;
	}

	/*
	 * HIP Graph decode capture for this backend only (EngineOptions::enable_hip_graph); CINDER_NO_HIP_GRAPH=1 when
	 * the backend was created takes it away for good. Switching it off destroys every recorded graph and keeps
	 * decode on the eager launches.
	 */
	void set_hip_graph_enabled(bool enabled) override
	{
		if (enabled == graph_requested_)
			return;
		graph_requested_ = enabled;
		if (!enabled)
			invalidate_graphs();
	}

	void set_head_screen_mode(HeadScreenMode mode) override
	{
		head_screen_mode_ = mode;
	}

	void set_fast_prefill(uint32_t min_tokens) override
	{
		/* Handlers take the INT8 kernels only from `min_tokens` token rows up (above any verify or batched-decode
		 * width, chosen by the scheduler); 0 keeps FP16. */
		fast_prefill_min_tokens_ = min_tokens;
	}

	const struct macrdna_metal_hip_fns *hip_alloc_fns() const override
	{
		return (spec_.kind == BackendKind::Hip && hip_) ? &hip_alloc_fns_ : nullptr;
	}

	int bind_thread() override
	{
		if (!hip_)
			return -ENODEV;
		hipError_t hrc = hip_->bind_current_thread();
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "%s: bind_thread %s(0) failed: %d (%s)\n",
				     spec_.tag, spec_.sym_set_device, hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}
		return 0;
	}

	int load_model(const ModelStore &gguf,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice = {}) override
	{
		if (!slice.experts_only) {
			for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
				/* A KV-shared consumer must sit with its producer: the shared cache lives in one backend. */
				const int32_t kv_src = cfg.kv_source_layer(l);
				if (cfg.has_altup() && kv_src >= 0 &&
				    (static_cast<uint32_t>(kv_src) < layer_start ||
				     static_cast<uint32_t>(kv_src) >= layer_end))
					return -EINVAL;
				if (cfg.qsa_compress_ratio(l) > 0u &&
				    cfg.layer_sliding_window(l) > 0u) {
					std::fprintf(stderr,
					             "%s: combined QSA sparse attention and "
					             "sliding-window layer %u is not supported\n",
					             spec_.tag, l);
					return -ENOTSUP;
				}
			}
		}
		ModelWeightManifest manifest;
		WeightLoadPlan plan{layer_start, layer_end, load_embed, load_head, slice};
		int rc = resolve_model_weights(gguf, cfg, plan, manifest);
		if (rc != 0)
			return rc;
		rc = validate_mla_support(cfg, manifest);
		if (rc != 0)
			return rc;
		rc = validate_hybrid_support(spec_.tag, cfg, manifest);
		if (rc != 0)
			return rc;
		if (cfg.has_altup() && manifest.experts_only)
			return -ENOTSUP;

		rc = bind_thread();
		if (rc != 0)
			return rc;
		(void)sync();
		rc = resolve_gemma3n_kernels(cfg, layer_start, layer_end);
		if (rc != 0)
			return rc;

		clear_state();
		clear_scratch();
		clear_weights();

		active_store_ = &gguf;
		struct StoreGuard {
			const ModelStore *&s;
			std::vector<uint8_t> &sc;
			std::vector<std::vector<uint8_t>> &psc;
			~StoreGuard()
			{
				s = nullptr;
				sc.clear();
				sc.shrink_to_fit();
				psc.clear();
				psc.shrink_to_fit();
			}
		} store_guard{active_store_, upload_scratch_, plane_scratch_};

		cfg_                 = cfg;
		layer_start_         = layer_start;
		layer_end_           = layer_end;
		experts_only_        = manifest.experts_only;
		exp_start_           = manifest.exp_start;
		exp_end_             = manifest.exp_end;
		has_embed_           = manifest.has_embed;
		has_head_            = manifest.has_head;
		max_seq_len_         = 0u;
		has_any_full_        = manifest.has_any_full;
		has_any_linear_      = manifest.has_any_linear;
		has_any_mamba2_ = manifest.has_any_mamba2;
		has_any_shortconv_ = manifest.has_any_shortconv;
		has_any_gate_        = manifest.has_any_gate;
		has_any_moe_         = manifest.has_any_moe;
		has_any_shexp_       = manifest.has_any_shexp;
		has_any_qsa_         = manifest.has_any_qsa;
		has_any_mla_         = manifest.has_any_mla;
		has_any_kda_         = manifest.has_any_kda;
		has_any_dsa_         = manifest.has_any_dsa;
		has_any_ple_         = manifest.has_any_ple;
		max_hc_low_rank_     = manifest.max_hc_low_rank;
		min_qsa_kpool_       = manifest.min_qsa_kpool;
		max_d_ff_            = manifest.max_d_ff;
		max_d_ff_shared_     = manifest.max_d_ff_shared;
		ple_table_.clear();
		ple_table_shard_scratch_.clear();
		ple_table_scale_     = 1.0f;

		if (manifest.has_ple_table) {
			rc = load_ple_sharded_table_from_store(gguf, manifest, cfg_.ple_head_dim,
							       ple_table_, ple_table_shard_scratch_);
			if (rc != 0)
				goto fail;
			ple_table_scale_ = manifest.ple_table_scale;
		}

		if (manifest.gemma4_ple.present) {
			const TensorView *pt =
				materialize_view_host(gguf, manifest.gemma4_ple.token_embd);
			const TensorView *mp =
				materialize_view_host(gguf, manifest.gemma4_ple.model_proj);
			const TensorView *he =
				materialize_view_host(gguf, manifest.gemma4_ple.host_embed);
			if (!pt || !mp || !he) {
				rc = -EIO;
				goto fail;
			}
			rc = load_tensor_f32_from_store(&gguf, manifest.gemma4_ple.proj_norm,
			                                upload_scratch_, gemma4_ple_proj_norm_w_);
			if (rc != 0)
				goto fail;
			gemma4_ple_tok_embd_ = *pt;
			gemma4_ple_host_embed_ = *he;
			const uint32_t n_local = layer_end_ - layer_start_;
			gemma4_ple_model_proj_layers_.resize(n_local);
			for (uint32_t i = 0u; i < n_local; i++) {
				const uint32_t gl = layer_start_ + i;
				if (mp->ndims == 2u) {
					gemma4_ple_model_proj_layers_[i] = slice_matrix_rows(
						*mp,
						static_cast<uint64_t>(gl) * cfg_.gemma4_ple_dim,
						cfg_.gemma4_ple_dim);
				} else {
					TensorView sliced{};
					if (slice_weight_expert_2d(*mp, gl, 0u, mp->dims[1],
					                           sliced) == 0)
						gemma4_ple_model_proj_layers_[i] = sliced;
				}
				if (gemma4_ple_model_proj_layers_[i].ndims == 0u) {
					rc = -EINVAL;
					goto fail;
				}
			}
			has_gemma4_ple_ = true;
		}

		if (manifest.altup.present) {
			rc = upload_altup_projections(manifest.altup);
			if (rc != 0)
				goto fail;
		}

		if (cfg_.is_bidirectional() &&
		    (cfg_.head_dim == 0u || cfg_.head_dim > 256u || cfg_.n_kv_heads == 0u ||
		     (cfg_.n_heads % cfg_.n_kv_heads) != 0u)) {
			std::fprintf(stderr,
			             "HipBackend: unsupported bidirectional attention geometry "
			             "(heads=%u kv_heads=%u head_dim=%u)\n",
			             cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim);
			rc = -ENOTSUP;
			goto fail;
		}

		if (manifest.has_embed) {
			rc = upload_matrix_weight(*manifest.token_embd, token_embd_);
			if (rc != 0)
				goto fail;
		}

		enc_embed_extras_ = false;
		if (manifest.has_embed) {
			if (manifest.position_embd) {
				rc = upload_f32_tensor(manifest.position_embd, 0u, position_embd_);
				if (rc != 0)
					goto fail;
				position_rows_ = manifest.position_embd->dims[1];
			}
			if (manifest.token_type_embd) {
				rc = upload_f32_tensor(manifest.token_type_embd, 0u,
				                       token_type_embd_);
				if (rc != 0)
					goto fail;
				type_rows_ = manifest.token_type_embd->dims[1];
			}
			if (manifest.token_embd_norm) {
				rc = upload_f32_tensor(manifest.token_embd_norm, cfg_.d_model,
				                       token_embd_norm_w_);
				if (rc != 0)
					goto fail;
			}
			if (manifest.token_embd_norm_bias) {
				rc = upload_f32_tensor(manifest.token_embd_norm_bias, cfg_.d_model,
				                       token_embd_norm_b_);
				if (rc != 0)
					goto fail;
			}
			enc_embed_extras_ = position_embd_ || token_type_embd_ ||
			                    token_embd_norm_w_ || cfg_.encoder.embed_scale != 1.0f;
		}

		if (manifest.has_head) {
			if (manifest.hc_head.valid) {
				rc = upload_mhc_block(manifest.hc_head, hc_head_);
				if (rc != 0)
					goto fail;
			} else if (manifest.output_norm) {
				rc = upload_f32_tensor(manifest.output_norm, cfg_.d_model, output_norm_w_);
				if (rc != 0)
					goto fail;
				if (manifest.output_norm_bias) {
					rc = upload_f32_tensor(manifest.output_norm_bias,
					                       cfg_.d_model, output_norm_b_);
					if (rc != 0)
						goto fail;
				}
			}

			if (manifest.tied_lm_head && token_embd_.valid()) {
				lm_head_         = token_embd_;
				lm_head_aliased_ = true;
			} else if (manifest.has_lm_head && manifest.lm_head) {
				lm_head_aliased_ = false;
				rc = upload_matrix_weight(*manifest.lm_head, lm_head_);
				if (rc != 0)
					goto fail;
			} else {
				lm_head_ = {};
				lm_head_aliased_ = false;
			}
		}

		moe_slice_ = slice;
		if (slice.cache_slots > 0u)
			moe_cache_.init(cfg_.n_layers, slice.cold_tier, slice.promote_threshold);

		layers_.resize(manifest.layers.size());
		for (size_t i = 0u; i < manifest.layers.size(); i++) {
			rc = upload_layer(manifest.layers[i], layers_[i]);
			if (rc != 0)
				goto fail;
			layers_[i].ffn_sparsity_std_mul = cfg_.layer_activation_sparsity_mul(
				layer_start_ + static_cast<uint32_t>(i));
		}
		tag_model_lora_keys();

		if (manifest.mtp.present) {
			rc = upload_mtp_block(manifest.mtp);
			if (rc != 0)
				goto fail;
		}

		/* YaRN-aware RoPE pair frequencies of the MLA positional branch (absent for NoPE). */
		if (!experts_only_ && cfg_.uses_mla() && (manifest.has_any_mla || manifest.mtp.present)) {
			std::vector<float> inv_freq;
			mla_rope_inv_freq(cfg_.mla, cfg_.rope_theta, inv_freq);
			if (!inv_freq.empty()) {
				rc = upload_raw_dev_rc(inv_freq.data(), inv_freq.size() * sizeof(float), mla_inv_freq_buf_);
				if (rc != 0)
					goto fail;
			}
		}

		/* MRoPE axis LUT: also on shards without full-attention layers, so set_mrope_positions() accepts them. */
		if (!experts_only_ && !cfg_.uses_mla() && !cfg_.is_inkling2() && cfg_.has_mrope()) {
			const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			if (rdim >= 2u) {
				std::vector<uint8_t> lut;
				vision_build_mrope_axis_lut(cfg_.mrope, rdim, lut);
				rc = upload_raw_dev_rc(lut.data(), lut.size(), mrope_axis_lut_buf_);
				if (rc != 0)
					goto fail;
			}
		}

		/* Generalized RoPE (None / Linear / Llama 3 / YaRN / Proportional) inverse-frequency tables. */
		if (!experts_only_ && !cfg_.uses_mla() && !cfg_.is_inkling2() &&
		    (!cfg_.is_bidirectional() || cfg_.encoder.use_rope) &&
		    (has_any_full_ ||
		     (mtp_.loaded && mtp_.layer.kind == LayerKind::FullAttention))) {
			const uint32_t rdim =
				(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			if (rdim >= 2u) {
				std::vector<float> tbl;
				rc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling,
				                           tbl, rope_mscale_);
				if (rc != 0)
					goto fail;
				rc = upload_raw_dev_rc(tbl.data(), tbl.size() * sizeof(float),
				                       d_rope_inv_freq_);
				if (rc != 0)
					goto fail;
				uint32_t local_rdim = rdim;
				bool has_swa_layer = false;
				for (uint32_t l = 0u; l < cfg_.n_layers; l++) {
					if (cfg_.is_swa_layer(l)) {
						has_swa_layer = true;
						if (!cfg_.layer_head_dims.empty())
							local_rdim = cfg_.head_dim_for_layer(l);
						break;
					}
				}
				const bool need_local_tbl = (cfg_.rope_theta_local > 0.0f) ||
				                            (has_swa_layer && local_rdim != rdim);
				if (need_local_tbl && local_rdim >= 2u) {
					float local_ms = 1.0f;
					const float local_theta = (cfg_.rope_theta_local > 0.0f)
					                                  ? cfg_.rope_theta_local
					                                  : cfg_.rope_theta;
					rc = compute_rope_inv_freq(local_rdim, local_theta,
					                           RopeScalingParams{}, tbl,
					                           local_ms);
					if (rc != 0)
						goto fail;
					rc = upload_raw_dev_rc(tbl.data(),
					                       tbl.size() * sizeof(float),
					                       d_rope_inv_freq_local_);
					if (rc != 0)
						goto fail;
				}
			}
			if (has_any_qsa_ && cfg_.indexer_head_dim > 0u) {
				const uint32_t idx_hd = cfg_.indexer_head_dim;
				const uint32_t idx_rdim =
					(cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
						? cfg_.rotary_dim
						: idx_hd;
				if (idx_rdim >= 2u) {
					float unit_ms = 1.0f;
					std::vector<float> qtbl;
					rc = compute_rope_inv_freq(idx_rdim, cfg_.rope_theta,
					                           RopeScalingParams{}, qtbl,
					                           unit_ms);
					if (rc != 0)
						goto fail;
					rc = upload_raw_dev_rc(qtbl.data(),
					                       qtbl.size() * sizeof(float),
					                       d_qsa_rope_inv_freq_);
					if (rc != 0)
						goto fail;
				}
			}
		}

		/* Validate per-workgroup LDS footprint against RDNA 4 (gfx1201) 64 KiB LDS limit */
		if (!experts_only_) {
			constexpr size_t kMaxLdsBytes = 65536u;
			const bool need_full_lds = !cfg_.uses_mla() && (has_any_full_ ||
				(mtp_.loaded && mtp_.layer.kind == LayerKind::FullAttention));
			const bool need_linear_lds = has_any_linear_ ||
				(mtp_.loaded && mtp_.layer.kind == LayerKind::LinearAttention);
			const bool need_moe_router_lds =
				!cfg_.uses_noaux_tc_router() &&
				(has_any_moe_ || (mtp_.loaded && mtp_.layer.is_moe));
			const bool need_qsa_lds = has_any_qsa_ ||
				(mtp_.loaded && mtp_.layer.has_qsa);

			if (need_full_lds) {
				const uint32_t max_hd = cfg_.max_head_dim();
				const size_t attn_dyn =
					(4u * static_cast<size_t>(max_hd) * sizeof(float) + 15u) &
					~size_t{15u};
				const size_t attn_lds = attn_dyn + 16u * sizeof(float); /* sh_m[8] + sh_l[8] */
				if (attn_lds > kMaxLdsBytes) {
					std::fprintf(stderr,
					             "HipBackend: head_dim=%u requires %zu B LDS "
					             "(max %zu B)\n",
					             max_hd, attn_lds, kMaxLdsBytes);
					rc = -EINVAL;
					goto fail;
				}
				if (max_hd > 512u) {
					std::fprintf(stderr,
					             "HipBackend: head_dim=%u exceeds max "
					             "supported 512\n",
					             max_hd);
					rc = -ENOTSUP;
					goto fail;
				}
			}
			if (need_linear_lds) {
				const size_t dn_dyn =
					((2u * static_cast<size_t>(cfg_.ssm_key_dim) +
					  static_cast<size_t>(cfg_.ssm_val_dim)) * sizeof(float) + 15u) &
					~size_t{15u};
				const size_t dn_lds = dn_dyn + 64u * sizeof(float); /* sh_red0[32] + sh_red1[32] */
				if (dn_lds > kMaxLdsBytes) {
					std::fprintf(stderr,
						     "HipBackend: DeltaNet requires %zu B LDS (max %zu B)\n",
						     dn_lds, kMaxLdsBytes);
					rc = -EINVAL;
					goto fail;
				}
			}
			if (need_moe_router_lds) {
				const size_t router_dyn =
					(static_cast<size_t>(cfg_.n_experts) * sizeof(float) + 15u) & ~size_t{15u};
				const size_t router_lds = router_dyn + 64u * sizeof(float); /* sh_red[32] + sh_red2[32] */
				if (router_lds > kMaxLdsBytes) {
					std::fprintf(stderr,
						     "HipBackend: moe_router_topk n_experts=%u requires %zu B LDS (max %zu B)\n",
						     cfg_.n_experts, router_lds, kMaxLdsBytes);
					rc = -EINVAL;
					goto fail;
				}
			}
			if (need_qsa_lds) {
				const size_t qsa_dyn =
					(static_cast<size_t>(cfg_.indexer_head_dim) * sizeof(float) + 15u) & ~size_t{15u};
				const size_t qsa_lds = qsa_dyn + 32u * sizeof(float); /* sh_red[32] */
				if (qsa_lds > kMaxLdsBytes) {
					std::fprintf(stderr,
						     "HipBackend: qsa_pool_keys indexer_head_dim=%u requires %zu B LDS (max %zu B)\n",
						     cfg_.indexer_head_dim, qsa_lds, kMaxLdsBytes);
					rc = -EINVAL;
					goto fail;
				}
			}
		}

		{
			BackendStateGeometry geom{};
			geom.magic            = spec_.snap_magic;
			geom.layer_start      = layer_start_;
			geom.layer_end        = layer_end_;
			geom.n_kv_heads       = cfg_.n_kv_heads;
			/* An MLA cache row is the compressed [c_kv | k_pe] latent: one "KV head", no V. */
			geom.head_dim         = cfg_.uses_mla() ? cfg_.mla.kv_row_elems() : cfg_.head_dim;
			geom.latent_kv        = cfg_.uses_mla();
			geom.indexer_head_dim = cfg_.indexer_head_dim;
			geom.experts_only     = experts_only_;
			geom.has_mtp          = mtp_.loaded;
			geom.mtp_dsa_idx_dim  = (mtp_.loaded && cfg_.is_glm5() && mtp_.layer.has_dsa) ? cfg_.glm5.dsa.head_dim : 0u;
			geom.has_ple          = cfg_.has_ple() && has_any_ple_;
			geom.supports_swa_ring = true;
			geom.bidirectional = cfg_.is_bidirectional();
			if (!experts_only_) {
				const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
								 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
								 : 0u;
				const size_t conv_b = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist * sizeof(float);
				const size_t s_b    = static_cast<size_t>(cfg_.ssm_val_heads) *
						      cfg_.ssm_key_dim * cfg_.ssm_val_dim * sizeof(float);
				const size_t dil    = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
				const size_t ple_h  = (cfg_.ple_conv_kernel > 1u)
								      ? static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil
								      : 0u;
				const size_t ple_b  = static_cast<size_t>(cfg_.residual_dim()) * ple_h * sizeof(float);
				geom.layers.reserve(layers_.size());
				for (const auto &lw : layers_) {
					const uint32_t gl =
						layer_start_ +
						static_cast<uint32_t>(geom.layers.size());
					StateLayerDesc ld{};
					ld.kind      = lw.kind;
					ld.has_qsa   = (lw.has_qsa && lw.qsa_kpool > 0u);
					ld.qsa_kpool = lw.qsa_kpool;
					if (!cfg_.uses_mla() && layer_kind_has_kv(lw.kind))
						ld.sliding_window = cfg_.layer_sliding_window(gl);
					ld.n_kv_heads = cfg_.n_kv_heads_for_layer(gl);
					ld.head_dim = cfg_.uses_mla() ? cfg_.mla.kv_row_elems()
					                              : cfg_.head_dim_for_layer(gl);
					ld.kv_source_layer = cfg_.kv_source_layer(gl);
					if (lw.kind == LayerKind::LinearAttention ||
					    lw.kind == LayerKind::Mamba2) {
						ld.conv_bytes = conv_b;
						ld.s_elems    = s_b / sizeof(float);
					} else if (lw.kind == LayerKind::ShortConv) {
						ld.conv_bytes =
							static_cast<size_t>(cfg_.d_model) *
							(cfg_.shortconv_l_cache > 1u
						                 ? cfg_.shortconv_l_cache - 1u
						                 : 0u) *
							sizeof(float);
						ld.s_elems = 0u;
					} else if (lw.kind == LayerKind::KdaLinearAttention) {
						ld.conv_bytes = cfg_.glm5.kda.conv_state_elems() * sizeof(float);
						ld.s_elems    = cfg_.glm5.kda.delta_state_elems();
					} else if (lw.kind == LayerKind::DsaMla) {
						ld.dsa_idx_dim = cfg_.glm5.dsa.head_dim;
					}
					if (lw.has_ple)
						ld.ple_conv_bytes = ple_b;
					geom.layers.push_back(ld);
				}
			}
			state_coord_.configure(std::move(geom));
		}
		stage_head_screen(manifest, gguf);

		return 0;

	fail:
		clear_weights();
		return rc;
	}

	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		const int rc = state_coord_.alloc_state_paged(cfg, *this);
		if (rc == 0)
			slot_mrope_delta_.assign(max_slots(), 0);
		return rc;
	}

	int grow_kv_pool(uint32_t new_num_blocks) override
	{
		return state_coord_.grow_kv_pool(new_num_blocks, *this);
	}

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		return state_coord_.can_reserve_batch_kv_blocks(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		return state_coord_.reserve_batch_kv_blocks(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		return state_coord_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		return state_coord_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens,
								matched_tokens_out);
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		return state_coord_.commit_full_kv_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		state_coord_.truncate_slot_kv_blocks(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override
	{
		return state_coord_.kv_pool_stats();
	}

	MoeCacheStats moe_cache_stats() const override
	{
		return moe_cache_.stats();
	}

	bool is_portable_pure_kv() const override { return state_coord_.is_portable_pure_kv(); }

	uint32_t max_slots() const override { return state_coord_.max_slots(); }

	void reset_state() override
	{
		invalidate_graphs();
		clear_pending_multimodal();
		std::fill(slot_mrope_delta_.begin(), slot_mrope_delta_.end(), 0);
		state_coord_.reset_state(*this);
	}

	void reset_slot(uint32_t slot_id) override
	{
		invalidate_graphs();
		if (slot_id < slot_mrope_delta_.size())
			slot_mrope_delta_[slot_id] = 0;
		state_coord_.reset_slot(slot_id, *this);
	}

	int snapshot_recurrent_state() override
	{
		return copy_recurrent_states(true);
	}

	int rollback_recurrent_state() override
	{
		return copy_recurrent_states(false);
	}

	int set_recurrent_history_mode(bool enabled, uint32_t max_slots) override
	{
		if (enabled && max_slots == 0u)
			return -EINVAL;
		int rc = bind_thread();
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		free_history_buffers();
		rec_history_enabled_   = enabled;
		rec_history_max_slots_ = enabled ? max_slots : 0u;
		for (auto &st : states_) {
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}
		if (!enabled || experts_only_ || states_.empty())
			return 0;

		rc = alloc_history_buffers(max_slots);
		if (rc != 0) {
			rec_history_enabled_   = false;
			rec_history_max_slots_ = 0u;
		}
		return rc;
	}

	int commit_recurrent_slot(uint32_t slot_idx) override
	{
		if (!rec_history_enabled_ || slot_idx >= rec_history_max_slots_)
			return -EINVAL;
		if (experts_only_ || states_.size() != layers_.size())
			return 0;
		int brc = bind_thread();
		if (brc != 0)
			return brc;

		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = states_[idx];
			if (st.conv_bytes > 0u && st.conv_state && st.hist_conv &&
			    slot_idx < st.hist_ssm_cursor) {
				void *src = ptr_add_bytes(st.hist_conv,
							  static_cast<size_t>(slot_idx) * st.conv_bytes);
				int rc = memcpy_async(st.conv_state, src, st.conv_bytes,
						      kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
			}
			if (st.s_bytes > 0u && st.delta_s && st.hist_s &&
			    slot_idx < st.hist_ssm_cursor) {
				void *src = ptr_add_bytes(st.hist_s,
							  static_cast<size_t>(slot_idx) * st.s_bytes);
				int rc = memcpy_async(st.delta_s, src, st.s_bytes,
						      kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
			}
			if (st.ple_conv_bytes > 0u && st.ple_conv_state && st.hist_ple_conv &&
			    slot_idx < st.hist_ple_cursor) {
				void *src = ptr_add_bytes(st.hist_ple_conv,
							  static_cast<size_t>(slot_idx) * st.ple_conv_bytes);
				int rc = memcpy_async(st.ple_conv_state, src, st.ple_conv_bytes,
						      kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
			}
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}
		return 0;
	}

	int set_ple_tokens_slot(uint32_t slot_id,
				const int32_t *token_ids,
				uint32_t pos,
				uint32_t n_tokens) override
	{
		if (n_tokens == 0u)
			return 0;
		if (!token_ids)
			return -EINVAL;
		if (!cfg_.needs_ple_tokens() || experts_only_)
			return 0;
		if (cfg_.has_gemma4_ple()) {
			if (max_slots_ == 0u || slot_id >= max_slots() || pos > max_seq_len_ ||
			    n_tokens > max_seq_len_ - pos)
				return -EINVAL;
			if (scope_disable_lookup_slot()) {
				gemma4_ple_tokens_ = 0u;
				return 0;
			}
			return compute_and_upload_gemma4_ple(token_ids, n_tokens, false);
		}
		if (!has_any_ple_)
			return 0;
		if (max_slots_ == 0u || slot_id >= max_slots() ||
		    pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scope_disable_lookup_slot())
			return 0;
		if (n_tokens <= kMaxBatchSlots) {
			BatchItem items[kMaxBatchSlots];
			for (uint32_t t = 0u; t < n_tokens; t++)
				items[t] = BatchItem{slot_id, pos + t};
			return set_ple_tokens_batched(items, token_ids, n_tokens);
		}
		std::vector<BatchItem> items(n_tokens);
		for (uint32_t t = 0u; t < n_tokens; t++)
			items[t] = BatchItem{slot_id, pos + t};
		return set_ple_tokens_batched(items.data(), token_ids, n_tokens);
	}

	int set_ple_tokens_batched(const BatchItem *items,
				   const int32_t *token_ids,
				   uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (!items || !token_ids)
			return -EINVAL;
		if (!cfg_.needs_ple_tokens() || experts_only_)
			return 0;
		if (max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots_, max_seq_len_, false);
		if (vrc != 0)
			return vrc;
		if (cfg_.has_gemma4_ple()) {
			if (scope_gemma4_ple_all_disabled(n_items, true)) {
				gemma4_ple_tokens_ = 0u;
				return 0;
			}
			return compute_and_upload_gemma4_ple(token_ids, n_items, true);
		}
		if (!has_any_ple_)
			return 0;
		if (scope_disable_lookup_slot())
			return 0;
		bool any_lookup = false;
		for (uint32_t t = 0u; t < n_items; t++) {
			if (!scope_disable_lookup_item(t)) {
				any_lookup = true;
				break;
			}
		}
		if (!any_lookup)
			return 0;

		int rc = ensure_scratch(n_items);
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		const bool    has_eos = (cfg_.ple_eos_token_id >= 0);
		const int32_t eos     = has_eos ? cfg_.ple_eos_token_id : 0;
		if (ple_token_history_slots_.size() < max_slots_)
			ple_token_history_slots_.resize(max_slots_, std::vector<int32_t>(max_seq_len_, eos));

		for (uint32_t t = 0u; t < n_items; t++) {
			if (scope_disable_lookup_item(t))
				continue;
			const uint32_t sid = items[t].slot_id;
			const uint32_t p   = items[t].pos;
			if (ple_token_history_slots_[sid].size() <= p)
				ple_token_history_slots_[sid].resize(static_cast<size_t>(p) + 1u, eos);
			ple_token_history_slots_[sid][p] = token_ids[t];
		}

		const size_t   n_ple_layers = std::max<size_t>(1u, cfg_.ple_layers.size());
		const uint32_t n_heads      = cfg_.ple_n_heads;
		const uint32_t hdim         = cfg_.ple_head_dim;
		const uint32_t emb_dim      = n_heads * hdim;
		const uint32_t ngram        = cfg_.ple_ngram_size;
		if (!ple_emb_buf_ || emb_dim == 0u || ngram < 2u)
			return 0;

		const size_t total_floats = n_ple_layers * static_cast<size_t>(scratch_tokens_) * emb_dim;
		host_ple_emb_.assign(total_floats, 0.0f);

		if (ple_table_.valid()) {
			for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
				float *layer_dst = host_ple_emb_.data() +
						   pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
				for (uint32_t t = 0u; t < n_items; t++) {
					if (scope_disable_lookup_item(t))
						continue;
					rc = gather_ple_ngram_embeddings_table(
						cfg_, ple_token_history_slots_[items[t].slot_id],
						items[t].pos, 1u, pl_idx,
						ple_table_,
						ple_table_scale_,
						layer_dst + static_cast<size_t>(t) * emb_dim);
					if (rc != 0)
						return rc;
				}
			}
		}

		/* Upload only active rows per PLE layer (usually 1 layer * n_items * 10 KB) */
		for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
			const size_t off_floats = pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
			const size_t copy_bytes = static_cast<size_t>(n_items) * emb_dim * sizeof(float);
			rc = memcpy_async(ptr_add_bytes(ple_emb_buf_, off_floats * sizeof(float)),
					  host_ple_emb_.data() + off_floats,
					  copy_bytes,
					  kHipMemcpyHostToDevice);
			if (rc != 0) {
				if (pl_idx > 0u)
					(void)sync();
				return rc;
			}
		}
		return sync();
	}

	const TensorView *materialize_view_host(const ModelStore &store, const TensorView *tv) const
	{
		if (!tv)
			return nullptr;
		auto it = gemma4_ple_view_cache_.find(tv);
		if (it != gemma4_ple_view_cache_.end())
			return it->second;

		std::vector<std::vector<uint8_t>> plane_scratch;
		WeightBundle wb{};
		if (store.materialize_bundle(*tv, plane_scratch, wb, nullptr) != 0)
			return nullptr;

		TensorView mv = *tv;
		mv.bundle = wb;
		for (auto &buf : plane_scratch) {
			if (buf.empty())
				continue;
			const uint8_t *old_base = buf.data();
			const size_t old_size = buf.size();
			gemma4_ple_owned_blobs_.push_back(std::move(buf));
			const uint8_t *new_base = gemma4_ple_owned_blobs_.back().data();
			for (uint32_t p = 0u; p < mv.bundle.n_planes; p++) {
				const uint8_t *pd = mv.bundle.planes[p].data;
				if (pd >= old_base && pd <= old_base + old_size) {
					const size_t off = static_cast<size_t>(pd - old_base);
					mv.bundle.planes[p].data = new_base + off;
				}
			}
		}
		if (mv.bundle.n_planes > 0u)
			mv.data = mv.bundle.planes[0].data;
		gemma4_ple_owned_views_.push_back(std::move(mv));
		const TensorView *res = &gemma4_ple_owned_views_.back();
		gemma4_ple_view_cache_[tv] = res;
		return res;
	}

	int compute_and_upload_gemma4_ple(const int32_t *token_ids, uint32_t n_tokens, bool batched)
	{
		if (!has_gemma4_ple_ || experts_only_)
			return -EINVAL;
		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		if (!gemma4_ple_buf_)
			return -EINVAL;
		if (gemma4_ple_pending_) {
			rc = sync();
			if (rc != 0)
				return rc;
		}

		const uint32_t d = cfg_.d_model;
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const uint32_t n_local = static_cast<uint32_t>(layers_.size());
		const uint64_t ple_vocab = (cfg_.gemma4_ple_vocab_size > 0u)
		                                   ? cfg_.gemma4_ple_vocab_size
		                                   : cfg_.vocab_size;
		const uint64_t total_ple_cols = static_cast<uint64_t>(cfg_.n_layers) * ple_d;
		const float emb_scale = cfg_.embed_scale;
		const float tok_ple_scale = std::sqrt(static_cast<float>(ple_d));
		const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d));
		const float inv_sqrt_2 = 1.0f / std::sqrt(2.0f);

		const bool is_3d_tok = (gemma4_ple_tok_embd_.ndims == 3u);
		WeightBundle emb_b = weight_bundle_from_tensor_view(gemma4_ple_host_embed_);
		WeightBundle pt_b = is_3d_tok
		                            ? WeightBundle{}
		                            : weight_bundle_from_tensor_view(gemma4_ple_tok_embd_);

		std::vector<float> inp_emb(static_cast<size_t>(n_tokens) * d, 0.0f);
		std::vector<float> tok_row(is_3d_tok ? 0u : static_cast<size_t>(total_ple_cols),
		                           0.0f);
		host_gemma4_ple_.assign(static_cast<size_t>(n_tokens) * n_local * ple_d, 0.0f);

		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (batched ? scope_disable_lookup_item(t) : scope_disable_lookup_slot())
				continue;
			const int32_t tid = token_ids[t];
			if (tid < 0 || static_cast<uint64_t>(tid) >= cfg_.vocab_size)
				return -EINVAL;
			float *erow = inp_emb.data() + static_cast<size_t>(t) * d;
			dequant_weight_row(emb_b, static_cast<uint64_t>(tid), d, erow);
			for (uint32_t j = 0u; j < d; j++)
				erow[j] *= emb_scale;

			if (static_cast<uint64_t>(tid) < ple_vocab) {
				if (is_3d_tok) {
					TensorView tok_2d{};
					if (slice_weight_expert_2d(gemma4_ple_tok_embd_,
					                           static_cast<uint32_t>(tid), 0u,
					                           0u, tok_2d) != 0)
						return -EINVAL;
					const WeightBundle tok_b =
						weight_bundle_from_tensor_view(tok_2d);
					for (uint32_t i = 0u; i < n_local; i++) {
						const uint32_t gl = layer_start_ + i;
						float *dst = host_gemma4_ple_.data() +
						             (static_cast<size_t>(t) * n_local +
						              i) * ple_d;
						dequant_weight_row(tok_b, gl, ple_d, dst);
						for (uint32_t j = 0u; j < ple_d; j++)
							dst[j] *= tok_ple_scale;
					}
				} else {
					dequant_weight_row(pt_b, static_cast<uint64_t>(tid),
					                   total_ple_cols, tok_row.data());
					for (uint32_t i = 0u; i < n_local; i++) {
						const uint32_t gl = layer_start_ + i;
						const float *src = tok_row.data() +
						                   static_cast<size_t>(gl) * ple_d;
						float *dst = host_gemma4_ple_.data() +
						             (static_cast<size_t>(t) * n_local +
						              i) * ple_d;
						for (uint32_t j = 0u; j < ple_d; j++)
							dst[j] = src[j] * tok_ple_scale;
					}
				}
			}
		}

		const bool has_norm_w = (gemma4_ple_proj_norm_w_.size() == ple_d);
		std::vector<float> pr(ple_d);
		for (uint32_t i = 0u; i < n_local; i++) {
			const WeightBundle proj_b =
				weight_bundle_from_tensor_view(gemma4_ple_model_proj_layers_[i]);
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (batched ? scope_disable_lookup_item(t)
				            : scope_disable_lookup_slot())
					continue;
				const float *erow = inp_emb.data() + static_cast<size_t>(t) * d;
				float ss = 0.0f;
				for (uint32_t r = 0u; r < ple_d; r++) {
					const float v =
						dot_weight_row(proj_b, static_cast<uint64_t>(r),
					                       erow, d) *
						inv_sqrt_d;
					pr[r] = v;
					ss += v * v;
				}
				const float inv = 1.0f / std::sqrt(ss / static_cast<float>(ple_d) +
				                                   cfg_.rms_eps);
				float *dst = host_gemma4_ple_.data() +
				             (static_cast<size_t>(t) * n_local + i) * ple_d;
				for (uint32_t j = 0u; j < ple_d; j++) {
					const float w =
						has_norm_w ? gemma4_ple_proj_norm_w_[j] : 1.0f;
					dst[j] = (dst[j] + pr[j] * inv * w) * inv_sqrt_2;
				}
			}
		}

		const size_t copy_bytes = host_gemma4_ple_.size() * sizeof(float);
		if (copy_bytes > 0u) {
			rc = memcpy_async(gemma4_ple_buf_, host_gemma4_ple_.data(), copy_bytes,
			                  kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			gemma4_ple_pending_ = true;
		}
		gemma4_ple_tokens_ = n_tokens;
		return 0;
	}

	bool scope_gemma4_ple_all_disabled(uint32_t n_tokens, bool batched) const
	{
		if (!batched)
			return scope_disable_lookup_slot();
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (!scope_disable_lookup_item(t))
				return false;
		}
		return true;
	}

	int run_gemma4_ple_layer(uint32_t local_idx, const HipLayerWeights &lw, uint32_t n_tokens,
	                         bool batched) const
	{
		if (!lw.has_gemma4_ple || n_tokens == 0u ||
		    scope_gemma4_ple_all_disabled(n_tokens, batched))
			return 0;
		if (!gemma4_ple_buf_ || !gemma4_ple_gate_buf_ || gemma4_ple_tokens_ != n_tokens)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const uint32_t n_local = static_cast<uint32_t>(layers_.size());
		bool has_disabled_item = false;
		if (batched) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (scope_disable_lookup_item(t)) {
					has_disabled_item = true;
					break;
				}
			}
		}
		if (!has_disabled_item) {
			int rc = launch_matmul(hidden_buf_, n_tokens, lw.gemma4_ple_inp_gate,
			                       nullptr, gemma4_ple_gate_buf_);
			if (rc != 0)
				return rc;
			const uint64_t total = static_cast<uint64_t>(n_tokens) * ple_d;
			rc = launch(fn_gelu_tanh_mul_,
			            static_cast<uint32_t>((total + 255ull) / 256ull), 1u, 256u, 0u,
			            gemma4_ple_gate_buf_, gemma4_ple_buf_, n_tokens, ple_d, n_local,
			            local_idx);
			if (rc != 0)
				return rc;
			rc = launch_matmul(gemma4_ple_gate_buf_, n_tokens, lw.gemma4_ple_proj,
			                   nullptr, proj_buf_);
			if (rc != 0)
				return rc;
			rc = launch_rmsnorm(proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_,
			                    n_tokens, d, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			return launch_add_residual(hidden_buf_, proj_buf_, n_tokens * d);
		}
		for (uint32_t t = 0u; t < n_tokens; t++) {
			if (scope_disable_lookup_item(t))
				continue;
			void *h_row = ptr_add_bytes(hidden_buf_,
			                            static_cast<size_t>(t) * d * sizeof(float));
			void *ple_row =
				ptr_add_bytes(gemma4_ple_buf_, static_cast<size_t>(t) * n_local *
			                                               ple_d * sizeof(float));
			int rc = launch_matmul(h_row, 1u, lw.gemma4_ple_inp_gate, nullptr,
			                       gemma4_ple_gate_buf_);
			if (rc != 0)
				return rc;
			rc = launch(fn_gelu_tanh_mul_, static_cast<uint32_t>((ple_d + 255u) / 256u),
			            1u, 256u, 0u, gemma4_ple_gate_buf_, ple_row, 1u, ple_d, n_local,
			            local_idx);
			if (rc != 0)
				return rc;
			rc = launch_matmul(gemma4_ple_gate_buf_, 1u, lw.gemma4_ple_proj, nullptr,
			                   proj_buf_);
			if (rc != 0)
				return rc;
			rc = launch_rmsnorm(proj_buf_, 0u, lw.gemma4_ple_post_norm_w, proj_buf_, 1u,
			                    d, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			rc = launch_add_residual(h_row, proj_buf_, d);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Gemma 3n: AltUp residual streams, Laurel, Gaussian Top-K MLP        */
	/* ------------------------------------------------------------------ */

	/* dst[row(r)][dst_off + i] = src[r][src_off + i] (* col_scale[i]), see altup_extract_stream_f32. */
	int g3n_extract(const void *src, void *dst, const void *dst_rows, const void *col_scale,
	                uint32_t n, uint32_t src_stride, uint32_t src_off, uint32_t dst_stride,
	                uint32_t dst_off) const
	{
		if (n == 0u)
			return 0;
		return launch(fn_g3n_extract_, n, 1u, 256u, 0u, src, dst, dst_rows, col_scale, n,
		              cfg_.d_model, src_stride, src_off, dst_stride, dst_off);
	}

	/* modalities pre-activation: router(rmsnorm(x, router_norm) / d_model), x contiguous [n][d_model]. */
	int g3n_router_logits(void *x, const HipLayerWeights &lw, uint32_t n) const
	{
		const uint32_t d = cfg_.d_model;
		int rc = launch_rmsnorm(x, 0u, lw.altup_router_norm_w, g3n_tmp_buf_, n, d,
		                        cfg_.rms_eps);
		if (rc == 0)
			rc = launch_vec_scale(g3n_tmp_buf_, static_cast<uint64_t>(n) * d,
			                      1.0f / static_cast<float>(d));
		if (rc == 0)
			rc = launch_matmul(g3n_tmp_buf_, n, lw.altup_router, nullptr,
			                   g3n_logits_buf_);
		return rc;
	}

	/*
	 * AltUp input expansion: h0 (contiguous [n][d_model], the embedding) becomes stream 0 and streams 1 .. p - 1 are
	 * magnitude-matched projections of it. Rows land at rows[r] of hidden when rows is given, else at r.
	 */
	int g3n_expand_streams(void *h0, uint32_t n, void *hidden, const void *rows) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const uint32_t res_d = d * p;
		if (altup_proj_.size() + 1u != p || !fn_g3n_extract_ || !fn_g3n_mag_norm_)
			return -EINVAL;
		int rc = g3n_extract(h0, hidden, rows, nullptr, n, d, 0u, res_d, 0u);
		for (uint32_t s = 1u; rc == 0 && s < p; s++) {
			rc = launch_matmul(h0, n, altup_proj_[s - 1u], nullptr, proj_buf_);
			if (rc == 0)
				rc = launch(fn_g3n_mag_norm_, n, 1u, 256u, 0u, h0, proj_buf_,
				            hidden, rows, n, d, d, res_d, s * d, 0u, 1.0f);
		}
		return rc;
	}

	/*
	 * AltUp output unembed: out[r] = (h[0] + sum_s magnitude_matched(unembd_proj[s - 1](h[s]))) / p for n rows of the
	 * [n][p * d_model] residual state `hidden`; out is contiguous [n][d_model].
	 */
	int g3n_unembed(void *hidden, uint32_t n, void *out) const
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const uint32_t res_d = d * p;
		if (altup_unembd_proj_.size() + 1u != p || !g3n_tmp_buf_ || !fn_g3n_extract_ ||
		    !fn_g3n_mag_norm_)
			return -EINVAL;
		int rc = g3n_extract(hidden, out, nullptr, nullptr, n, res_d, 0u, d, 0u);
		for (uint32_t s = 1u; rc == 0 && s < p; s++) {
			rc = g3n_extract(hidden, g3n_tmp_buf_, nullptr, nullptr, n, res_d, s * d, d,
			                 0u);
			if (rc == 0)
				rc = launch_matmul(g3n_tmp_buf_, n, altup_unembd_proj_[s - 1u],
				                   nullptr, proj_buf_);
			if (rc == 0) {
				const float final_scale =
					(s + 1u == p) ? 1.0f / static_cast<float>(p) : 1.0f;
				rc = launch(fn_g3n_mag_norm_, n, 1u, 256u, 0u, hidden, proj_buf_,
				            out, static_cast<const void *>(nullptr), n, d, res_d, d,
				            0u, 1u, final_scale);
			}
		}
		return rc;
	}

	/* The Gemma 3n MLP of one layer: x_norm_buf_ -> proj_buf_, with Gaussian Top-K gating on sparse layers. */
	int g3n_ffn(const HipLayerWeights &lw, uint32_t n) const
	{
		const bool sparse = std::isfinite(lw.ffn_sparsity_std_mul) &&
		                    !lw.ffn_gate_up.valid() && lw.ffn_gate.valid();
		if (!sparse)
			return run_dense_swiglu_body(lw, n, proj_buf_);
		if (cfg_.ffn_act != FfnActivation::GeGluTanh)
			return -ENOTSUP;
		const uint32_t d_ff = lw.ffn_gate.R;
		int rc =
			launch_matmul(x_norm_buf_, n, lw.ffn_gate, lw.ffn_gate_bias, ffn_gate_buf_);
		if (rc == 0)
			rc = launch_matmul(x_norm_buf_, n, lw.ffn_up, lw.ffn_up_bias, ffn_up_buf_);
		if (rc == 0)
			rc = launch(fn_g3n_topk_geglu_, n, 1u, 256u, 0u, ffn_gate_buf_, ffn_up_buf_,
			            ffn_gate_buf_, n, d_ff, lw.ffn_sparsity_std_mul);
		if (rc == 0)
			rc = launch_matmul(ffn_gate_buf_, n, lw.ffn_down, lw.ffn_down_bias,
			                   proj_buf_);
		return rc;
	}

	/*
	 * Token PLE of a Gemma 3n layer: first = corrected[active] * correct_scale, delta = post_norm(proj(gelu(inp_gate(first))
	 * * ple)), added to the inactive streams 1 .. p - 1 of every enabled token (stream 0 is untouched).
	 */
	int g3n_ple(const HipLayerWeights &lw, uint32_t n, bool batched) const
	{
		if (!lw.has_gemma4_ple || n == 0u || scope_gemma4_ple_all_disabled(n, batched))
			return 0;
		if (!gemma4_ple_buf_ || !gemma4_ple_gate_buf_ || gemma4_ple_tokens_ != n)
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const uint32_t res_d = d * p;
		const uint32_t ple_d = cfg_.gemma4_ple_dim;
		const uint32_t n_local = static_cast<uint32_t>(layers_.size());
		const uint32_t local_idx = lw.layer_index - layer_start_;
		bool has_disabled_item = false;
		if (batched) {
			for (uint32_t t = 0u; t < n; t++) {
				if (scope_disable_lookup_item(t)) {
					has_disabled_item = true;
					break;
				}
			}
		}
		const uint32_t act_off = cfg_.altup_active_idx * d;
		/* Rows [t0, t0 + rows) of the layer state, one batched pass or one row at a time around disabled items. */
		auto run_rows = [&](uint32_t t0, uint32_t rows) -> int {
			void *h_rows = ptr_add_bytes(hidden_buf_, static_cast<size_t>(t0) * res_d *
			                                                  sizeof(float));
			void *ple_rows =
				ptr_add_bytes(gemma4_ple_buf_, static_cast<size_t>(t0) * n_local *
			                                               ple_d * sizeof(float));
			int rc = g3n_extract(h_rows, g3n_tmp_buf_, nullptr, lw.altup_correct_scale,
			                     rows, res_d, act_off, d, 0u);
			if (rc == 0)
				rc = launch_matmul(g3n_tmp_buf_, rows, lw.gemma4_ple_inp_gate,
				                   nullptr, gemma4_ple_gate_buf_);
			if (rc == 0) {
				const uint64_t total = static_cast<uint64_t>(rows) * ple_d;
				rc = launch(fn_gelu_tanh_mul_,
				            static_cast<uint32_t>((total + 255ull) / 256ull), 1u,
				            256u, 0u, gemma4_ple_gate_buf_, ple_rows, rows, ple_d,
				            n_local, local_idx);
			}
			if (rc == 0)
				rc = launch_matmul(gemma4_ple_gate_buf_, rows, lw.gemma4_ple_proj,
				                   nullptr, proj_buf_);
			if (rc == 0)
				rc = launch_rmsnorm(proj_buf_, 0u, lw.gemma4_ple_post_norm_w,
				                    proj_buf_, rows, d, cfg_.rms_eps);
			if (rc == 0)
				rc = launch(fn_g3n_ple_add_, rows, 1u, 256u, 0u, h_rows,
				            static_cast<const void *>(proj_buf_), rows, d, p);
			return rc;
		};
		if (!has_disabled_item)
			return run_rows(0u, n);
		for (uint32_t t = 0u; t < n; t++) {
			if (scope_disable_lookup_item(t))
				continue;
			const int rc = run_rows(t, 1u);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/*
	 * One Gemma 3n decoder layer over the [n][p * d_model] residual state in hidden_buf_: AltUp predict, input norm,
	 * Laurel branch, attention (own or shared KV), Laurel combine, MLP, AltUp correct and the token PLE.
	 */
	int run_gemma3n_layer_impl(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                           uint32_t n, uint32_t slot_id, const uint32_t *batch_slots,
	                           const uint32_t *batch_positions,
	                           const GraphDecodeStep *ind) const
	{
		if (!lw.has_altup || lw.kind != LayerKind::FullAttention || !g3n_pred_buf_ ||
		    !fn_g3n_predict_ || (lw.has_laurel && !lw.laurel_l.valid()))
			return -EINVAL;
		const uint32_t d = cfg_.d_model;
		const uint32_t p = cfg_.altup_num_inputs;
		const uint32_t act = cfg_.altup_active_idx;
		const uint32_t res_d = d * p;
		const uint64_t nd = static_cast<uint64_t>(n) * d;

		/* 1. AltUp predict over the streams; active_pred is the contiguous active stream of the prediction */
		int rc = g3n_extract(hidden_buf_, g3n_active_buf_, nullptr, nullptr, n, res_d,
		                     act * d, d, 0u);
		if (rc == 0)
			rc = g3n_router_logits(g3n_active_buf_, lw, n);
		if (rc == 0)
			rc = launch(fn_g3n_predict_, n, 1u, 256u, 0u, hidden_buf_, g3n_logits_buf_,
			            lw.altup_predict_coef, g3n_pred_buf_, n, d, p);
		if (rc == 0)
			rc = g3n_extract(g3n_pred_buf_, g3n_active_buf_, nullptr, nullptr, n, res_d,
			                 act * d, d, 0u);
		/* 2. input norm of the active prediction and the Laurel low-rank branch on it */
		if (rc == 0)
			rc = launch_rmsnorm(g3n_active_buf_, 0u, lw.attn_norm_w, x_norm_buf_, n, d,
			                    cfg_.rms_eps);
		if (rc == 0 && lw.has_laurel) {
			rc = launch_matmul(x_norm_buf_, n, lw.laurel_l, nullptr,
			                   g3n_laurel_mid_buf_);
			if (rc == 0)
				rc = launch_matmul(g3n_laurel_mid_buf_, n, lw.laurel_r, nullptr,
				                   g3n_laurel_buf_);
		}
		/* 3. attention on the normed active prediction (proj_buf_ = attention output) */
		if (rc == 0) {
			rc = batch_slots
			             ? run_full_attention_batched(lw, st, batch_slots,
			                                          batch_positions, n, x_norm_buf_)
			             : run_full_attention(lw, st, pos, n, slot_id, false, ind,
			                                  x_norm_buf_);
		}
		if (rc == 0 && lw.attn_post_norm_w)
			rc = launch_rmsnorm(proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_, n, d,
			                    cfg_.rms_eps);
		/* 4. attn_laurel = ((active_pred + attn_out) + laurel_out) / sqrt(2), or the plain sum without Laurel */
		if (rc == 0) {
			void *laurel_raw = lw.has_laurel ? g3n_laurel_buf_ : nullptr;
			rc = launch(fn_g3n_laurel_, n, 1u, 256u, 0u, g3n_active_buf_, proj_buf_,
			            x_norm_buf_, laurel_raw, lw.laurel_post_norm_w, g3n_attn_buf_,
			            n, d, cfg_.rms_eps);
		}
		/* 5. MLP on the normed attn_laurel; activated = attn_laurel + post-normed MLP output */
		if (rc == 0)
			rc = launch_rmsnorm(g3n_attn_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n, d,
			                    cfg_.rms_eps);
		if (rc == 0)
			rc = g3n_ffn(lw, n);
		if (rc == 0 && lw.ffn_post_norm_w)
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n, d,
			                    cfg_.rms_eps);
		if (rc == 0)
			rc = launch_add_residual(g3n_attn_buf_, proj_buf_,
			                         static_cast<uint32_t>(nd));
		/* 6. AltUp correct writes the new residual state back into hidden_buf_ */
		if (rc == 0)
			rc = g3n_router_logits(g3n_attn_buf_, lw, n);
		if (rc == 0)
			rc = launch(fn_g3n_correct_, n, 1u, 256u, 0u, g3n_pred_buf_, g3n_attn_buf_,
			            g3n_logits_buf_, lw.altup_correct_coef, hidden_buf_, n, d, p,
			            act);
		/* 7. token PLE into the inactive streams */
		if (rc == 0)
			rc = g3n_ple(lw, n, batch_slots != nullptr);
		return rc;
	}

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (enc_embed_extras_)
			return embed_tokens_with_types(token_ids, nullptr, n_tokens);
		return embed_tokens_base(token_ids, n_tokens);
	}

	int embed_tokens_base(const int32_t *token_ids, uint32_t n_tokens)
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u || !token_embd_.valid())
			return -EINVAL;

		for (uint32_t t = 0; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
		}

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		int32_t single_tok_id = -1;
		if (n_tokens == 1u) {
			single_tok_id = token_ids[0];
		} else {
			if (token_ids_pending_) {
				rc = sync();
				if (rc != 0)
					return rc;
			}
			host_token_ids_.assign(token_ids, token_ids + n_tokens);
			const size_t ids_bytes = static_cast<size_t>(n_tokens) * sizeof(int32_t);
			rc = memcpy_async(token_ids_buf_, host_token_ids_.data(), ids_bytes,
					  kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			token_ids_pending_ = true;
		}

		void *emb_dst = (cfg_.has_mhc() || cfg_.has_altup()) ? x_norm_buf_ : hidden_buf_;
		rc = launch_embed(emb_dst, n_tokens, single_tok_id);
		if (rc != 0)
			return rc;
		if (cfg_.embed_scale != 1.0f) {
			rc = launch_vec_scale(emb_dst,
			                      static_cast<uint64_t>(n_tokens) * cfg_.d_model,
			                      cfg_.embed_scale);
			if (rc != 0)
				return rc;
		}

		if (cfg_.has_mhc())
			rc = launch_mhc_broadcast(x_norm_buf_, hidden_buf_, n_tokens);
		else if (cfg_.has_altup())
			rc = g3n_expand_streams(x_norm_buf_, n_tokens, hidden_buf_, nullptr);
		if (rc == 0) {
			h_nextn_tokens_     = 0u;
			last_hidden_tokens_ = n_tokens;
		}
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Multimodal hooks: embedding injection, DeepStack residuals, 3D MRoPE  */
	/* ------------------------------------------------------------------ */

	int inject_token_embeddings(uint32_t n_tokens,
				    const uint32_t *row_indices,
				    const float *embeddings,
				    uint32_t n_rows) override
	{
		if (n_rows == 0u)
			return 0;
		if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u || !hidden_buf_ ||
		    scratch_tokens_ < n_tokens)
			return -EINVAL;
		int rc = validate_hidden_rows(n_tokens, row_indices, n_rows);
		if (rc != 0)
			return rc;
		rc = resolve_multimodal_kernels();
		if (rc != 0)
			return rc;
		const size_t rows_bytes = static_cast<size_t>(n_rows) * sizeof(uint32_t);
		const size_t emb_bytes  = static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float);
		rc = ensure_mm_buf(mm_rows_buf_, mm_rows_cap_, rows_bytes);
		if (rc == 0)
			rc = ensure_mm_buf(mm_emb_buf_, mm_emb_cap_, emb_bytes);
		if (rc != 0)
			return rc;
		rc = upload_mm_sync(mm_rows_buf_, row_indices, rows_bytes);
		if (rc == 0)
			rc = upload_mm_sync(mm_emb_buf_, embeddings, emb_bytes);
		if (rc != 0)
			return rc;
		if (cfg_.has_altup())
			return g3n_expand_streams(mm_emb_buf_, n_rows, hidden_buf_, mm_rows_buf_);
		return launch_hidden_rows(fn_inject_rows_, hidden_buf_, mm_rows_buf_, mm_emb_buf_, n_rows);
	}

	int set_deepstack_embeddings(uint32_t layer,
				     uint32_t n_tokens,
				     const uint32_t *row_indices,
				     const float *embeddings,
				     uint32_t n_rows) override
	{
		release_pending_deepstack(layer);
		if (n_rows == 0u)
			return 0;
		if (!has_embed_ || !row_indices || !embeddings || n_tokens == 0u)
			return -EINVAL;
		int rc = validate_hidden_rows(n_tokens, row_indices, n_rows);
		if (rc != 0)
			return rc;
		rc = resolve_multimodal_kernels();
		if (rc != 0)
			return rc;
		DeepStackDev e{};
		e.n_rows   = n_rows;
		e.n_tokens = n_tokens;
		const size_t rows_bytes = static_cast<size_t>(n_rows) * sizeof(uint32_t);
		const size_t emb_bytes  = static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float);
		e.rows = alloc_dev(rows_bytes);
		e.emb  = e.rows ? alloc_dev(emb_bytes) : nullptr;
		rc     = (e.rows && e.emb) ? 0 : -ENOMEM;
		if (rc == 0)
			rc = upload_mm_sync(e.rows, row_indices, rows_bytes);
		if (rc == 0)
			rc = upload_mm_sync(e.emb, embeddings, emb_bytes);
		if (rc != 0) {
			free_dev(e.rows);
			free_dev(e.emb);
			return rc;
		}
		pending_deepstack_[layer] = e;
		return 0;
	}

	int set_mrope_positions(const int32_t *pos_3d, uint32_t n_tokens) override
	{
		pending_mrope_tokens_ = 0u;
		if (n_tokens == 0u)
			return 0;
		if (!pos_3d || !cfg_.has_mrope() || !mrope_axis_lut_buf_)
			return -EINVAL;
		int rc = resolve_multimodal_kernels();
		if (rc != 0)
			return rc;
		const size_t bytes = static_cast<size_t>(n_tokens) * 3u * sizeof(int32_t);
		rc = ensure_mm_buf(mrope_pos_buf_, mrope_pos_cap_, bytes);
		if (rc == 0)
			rc = upload_mm_sync(mrope_pos_buf_, pos_3d, bytes);
		if (rc != 0)
			return rc;
		pending_mrope_tokens_ = n_tokens;
		return 0;
	}

	int set_bidir_attention_spans(const uint32_t *max_k_pos, uint32_t n_tokens) override
	{
		pending_bidir_tokens_ = 0u;
		if (!max_k_pos || n_tokens == 0u)
			return 0;
		if (!hip_)
			return -ENODEV;
		const size_t bytes = static_cast<size_t>(n_tokens) * sizeof(uint32_t);
		int rc = ensure_mm_buf(bidir_max_k_buf_, bidir_max_k_cap_, bytes);
		if (rc == 0)
			rc = upload_mm_sync(bidir_max_k_buf_, max_k_pos, bytes);
		if (rc != 0)
			return rc;
		pending_bidir_tokens_ = n_tokens;
		return 0;
	}

	void set_slot_mrope_delta(uint32_t slot_id, int32_t delta) override
	{
		if (slot_id < slot_mrope_delta_.size())
			slot_mrope_delta_[slot_id] = delta;
	}

	int32_t slot_mrope_delta(uint32_t slot_id) const override
	{
		return slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		/* Transient multimodal inputs apply to this chunk only, whatever the exit path. */
		struct MmPendingGuard {
			HipBackend *self;
			~MmPendingGuard() { self->clear_pending_multimodal(); }
		} mm_guard{this};
		if (pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens)
			return -EINVAL;
		if (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)
			return -EINVAL;
		for (const auto &ds : pending_deepstack_) {
			if (ds.second.n_tokens > n_tokens)
				return -EINVAL;
		}
		if (experts_only_ || layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u || slot_id >= max_slots_)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;
		const uint32_t max_hd = cfg_.uses_mla() ? cfg_.head_dim : cfg_.max_head_dim();
		const uint32_t max_dff = (max_d_ff_ > 0u) ? max_d_ff_ : cfg_.max_d_ff();
		if (static_cast<uint64_t>(n_tokens) * cfg_.d_model >
		            std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * max_dff >
		            std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * cfg_.n_heads * max_hd >
		            std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		if (has_gemma4_ple_ && !scope_disable_lookup_slot() &&
		    gemma4_ple_tokens_ != n_tokens)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;

		if (cfg_.is_bidirectional()) {
			if (pos != 0u)
				return -EINVAL;
			h_nextn_tokens_ = 0u;
			return run_bidir_layers_hip(layer_start, layer_end, n_tokens);
		}

		if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end, n_tokens);
		    swa_rc != 0)
			return swa_rc;

		if (state_coord_.has_paged_kv() && range_has_full_attn(layer_start, layer_end)) {
			int erc = state_coord_.ensure_writable_slot_blocks(slot_id, pos, n_tokens);
			if (erc != 0)
				return erc;
			erc = sync_block_tables();
			if (erc != 0)
				return erc;
		}

		const bool want_scope = scope_active_for_step(n_tokens, /*batched=*/false);
		if (want_scope)
			scope_prepare_step(n_tokens, /*batched=*/false);
		h_nextn_tokens_ = 0u;
		bool tap_capture = false;
		int  trc         = d2_tap_begin(layer_start, layer_end, slot_id, pos, n_tokens, tap_capture);
		if (trc != 0)
			return trc;
		if (!want_scope && !tap_capture && pending_mrope_tokens_ == 0u &&
		    pending_bidir_tokens_ == 0u && pending_deepstack_.empty() &&
		    graph_decode_eligible(layer_start, layer_end, n_tokens))
			return run_layers_graphed(layer_start, layer_end, slot_id, pos);
		trc = run_layer_loop(layer_start, layer_end, pos, n_tokens, slot_id, nullptr, want_scope, tap_capture);
		if (trc == 0 && tap_capture)
			d2_stage_rows_ = n_tokens;
		return trc;
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		return run_layer_range_batched_impl(layer_start, layer_end, items, n_items,
						    /*allow_verify_runs=*/false);
	}

	int run_layer_range_verify_batched(uint32_t layer_start,
					   uint32_t layer_end,
					   const BatchItem *items,
					   uint32_t n_items) override
	{
		return run_layer_range_batched_impl(layer_start, layer_end, items, n_items,
						    /*allow_verify_runs=*/true);
	}

	int run_layer_range_batched_impl(uint32_t layer_start,
					 uint32_t layer_end,
					 const BatchItem *items,
					 uint32_t n_items,
					 bool allow_verify_runs)
	{
		clear_pending_multimodal();
		if (n_items == 0u)
			return 0;
		if (experts_only_ || layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end)
			return -EINVAL;
		if (states_.size() != layers_.size() || max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		bool has_repeated = false;
		int vrc = allow_verify_runs
				  ? validate_verify_batch_items(items, n_items, max_slots_, max_seq_len_,
								&has_repeated)
				  : validate_batch_items(items, n_items, max_slots_, max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		if (has_repeated && !model_supports_verify_batched(cfg_))
			return -ENOTSUP;
		if (scratch_tokens_ < n_items || !hidden_buf_)
			return -EINVAL;
		if (has_gemma4_ple_ && !scope_gemma4_ple_all_disabled(n_items, true) &&
		    gemma4_ple_tokens_ != n_items)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;

		const uint32_t max_slot_run = verify_batch_max_slot_run(items, n_items);
		if (int swa_rc = validate_swa_ring_chunk(layer_start, layer_end, max_slot_run);
		    swa_rc != 0)
			return swa_rc;

		const bool need_paged = state_coord_.has_paged_kv() && range_has_full_attn(layer_start, layer_end);
		if (need_paged) {
			int erc = state_coord_.ensure_writable_batch_blocks(items, n_items);
			if (erc != 0)
				return erc;
		}

		const bool want_scope = scope_active_for_step(n_items, /*batched=*/true);
		if (want_scope)
			scope_prepare_step(n_items, /*batched=*/true);

		/* A single item is a single-token decode: it replays as a graph like run_layer_range_slot does. */
		if (!want_scope && n_items == 1u && graph_decode_eligible(layer_start, layer_end, 1u, /*batched=*/true)) {
			if (need_paged) {
				int src = sync_block_tables();
				if (src != 0)
					return src;
			}
			h_nextn_tokens_ = 0u;
			return run_layers_graphed(layer_start, layer_end, items[0].slot_id, items[0].pos);
		}

		std::vector<uint32_t> slot_ids(n_items);
		std::vector<uint32_t> positions(n_items);
		for (uint32_t i = 0u; i < n_items; i++) {
			slot_ids[i]  = items[i].slot_id;
			positions[i] = items[i].pos;
		}

		int rc = upload_batch_meta(slot_ids.data(), positions.data(), n_items);
		if (rc != 0)
			return rc;
		if (need_paged) {
			rc = sync_block_tables();
			if (rc != 0)
				return rc;
		}

		h_nextn_tokens_ = 0u;
		bool pre_attn_norm_done = false;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			const auto &lw   = layers_[idx];
			auto &st         = states_[idx];

			if (want_scope) {
				rc = run_instrumented_layer(l, lw, st, 0u, n_items, 0u, slot_ids.data(),
							    positions.data(), nullptr, true, /*batched=*/true);
			} else {
				void *next_norm_w = next_layer_fused_norm_w(l, layer_end, lw);
				rc = run_full_layer_impl(lw, st, 0u, n_items, 0u, slot_ids.data(), positions.data(),
							 false, nullptr, nullptr, pre_attn_norm_done, next_norm_w);
				pre_attn_norm_done = (next_norm_w != nullptr);
			}
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int prepare_lm_head_input(uint32_t n_tokens,
				  bool last_token_only,
				  uint32_t &out_tokens,
				  void *&out_lm_in)
	{
		if (!has_head_ || n_tokens == 0u || !lm_head_.valid())
			return -EINVAL;
		const bool glm5_head = cfg_.is_glm5();
		if ((!cfg_.has_mhc() || glm5_head) && !output_norm_w_)
			return -EINVAL;
		if (cfg_.has_mhc() && !glm5_head && !hc_head_.valid)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;

		const uint32_t first_t = last_token_only ? (n_tokens - 1u) : 0u;
		out_tokens             = last_token_only ? 1u : n_tokens;
		out_lm_in              = x_norm_buf_;
		int rc                 = 0;

		if (cfg_.has_altup()) {
			/* AltUp head: magnitude-matched mean of the streams, then the output RMSNorm. */
			void *rows = ptr_add_bytes(hidden_buf_, static_cast<size_t>(first_t) *
			                                                cfg_.residual_dim() *
			                                                sizeof(float));
			rc = g3n_unembed(rows, out_tokens, g3n_attn_buf_);
			if (rc == 0)
				rc = launch_output_norm(g3n_attn_buf_, 0u, x_norm_buf_, out_tokens);
			return rc;
		}
		if (glm5_head) {
			/*
			 * GLM-5.3 head: the mean of the hc streams, RMS-normalized. With an MTP block the normalized rows of every token
			 * stay in h_nextn_buf_ ([n_tokens][d_model]): the first draft's h is the trunk's head-normed hidden.
			 */
			const uint32_t rows = h_nextn_buf_ ? n_tokens : out_tokens;
			const uint32_t row0 = h_nextn_buf_ ? 0u : first_t;
			void *src = ptr_add_bytes(hidden_buf_, static_cast<size_t>(row0) * cfg_.residual_dim() * sizeof(float));
			rc = launch_mhc_mean_collapse(src, x_norm_buf_, rows);
			if (rc != 0)
				return rc;
			rc = launch_rmsnorm(x_norm_buf_, 0u, output_norm_w_, h_nextn_buf_ ? h_nextn_buf_ : x_norm_buf_,
					    rows, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			if (h_nextn_buf_) {
				h_nextn_tokens_ = n_tokens;
				out_lm_in = ptr_add_bytes(h_nextn_buf_, static_cast<size_t>(first_t) * cfg_.d_model * sizeof(float));
			}
		} else if (cfg_.has_mhc()) {
			/* Save pre-output_hc 4-stream residual for MTP */
			if (h_nextn_buf_) {
				const size_t h_bytes = static_cast<size_t>(n_tokens) *
						       cfg_.residual_dim() * sizeof(float);
				rc = memcpy_async(h_nextn_buf_, hidden_buf_, h_bytes,
						  kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
				h_nextn_tokens_ = n_tokens;
			}
			rc = run_mhc_pre_mix(hidden_buf_, first_t * cfg_.residual_dim(),
					     hc_head_, out_tokens, x_norm_buf_, nullptr);
			if (rc != 0)
				return rc;
		} else if (h_nextn_buf_) {
			rc = launch_output_norm(hidden_buf_, 0u, h_nextn_buf_, n_tokens);
			if (rc != 0)
				return rc;
			h_nextn_tokens_ = n_tokens;
			out_lm_in = ptr_add_bytes(h_nextn_buf_,
						  static_cast<size_t>(first_t) * cfg_.d_model * sizeof(float));
		} else {
			rc = launch_output_norm(hidden_buf_, first_t * cfg_.d_model, x_norm_buf_,
			                        out_tokens);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out)
			return -EINVAL;
		if (!lm_head_.valid())
			return -ENOTSUP;
		uint32_t out_tokens = 0u;
		void    *lm_in      = nullptr;
		int      rc         = prepare_lm_head_input(n_tokens, last_token_only, out_tokens, lm_in);
		if (rc != 0)
			return rc;

		const size_t logits_bytes = static_cast<size_t>(out_tokens) *
					    cfg_.vocab_size * sizeof(float);
		rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;

		rc = launch_matmul(lm_in, out_tokens, lm_head_, nullptr, logits_buf_);
		if (rc != 0)
			return rc;
		if (cfg_.has_logit_scale()) {
			rc = launch_vec_scale(logits_buf_,
			                      static_cast<uint64_t>(out_tokens) * cfg_.vocab_size,
			                      cfg_.logit_scale);
			if (rc != 0)
				return rc;
		}
		rc = launch_final_logit_softcap(logits_buf_, static_cast<uint64_t>(out_tokens) *
		                                                     cfg_.vocab_size);
		if (rc != 0)
			return rc;

		rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0)
			return rc;

		return sync();
	}

	/*
	 * Compact top-k through the HeadScreen. The screen is an optional accelerator: any failure other than an invalid
	 * request disables it for this backend (freeing its VRAM) and reports -ENOTSUP, so the caller re-runs the dense
	 * LM head from the same hidden rows (prepare_lm_head_input only reads hidden_buf_).
	 */
	int final_norm_and_lm_head_topk(uint32_t n_tokens,
					bool last_token_only,
					uint32_t top_k,
					CompactLogitRow *out_rows) override
	{
		const int rc = head_screen_topk(n_tokens, last_token_only, top_k, out_rows);
		if (rc == 0 || rc == -ENOTSUP || rc == -EINVAL)
			return rc;
		std::fprintf(stderr, "cinder: HeadScreen top-k failed (%d); using the dense LM head from now on\n", rc);
		(void)sync(); /* launches queued before the failure still read the index: drain before freeing it */
		clear_head_screen_weights();
		clear_head_screen_scratch();
		return -ENOTSUP;
	}

	int head_screen_topk(uint32_t n_tokens,
			     bool last_token_only,
			     uint32_t top_k,
			     CompactLogitRow *out_rows)
	{
		static_assert(sizeof(CompactLogitRow) == (1u + 256u + 256u) * sizeof(uint32_t));
		static_assert(offsetof(CompactLogitRow, count) == 0u);
		static_assert(offsetof(CompactLogitRow, ids) == sizeof(uint32_t));
		static_assert(offsetof(CompactLogitRow, logits) ==
			      sizeof(uint32_t) + 256u * sizeof(int32_t));

		if (head_screen_mode_ == HeadScreenMode::Off || !head_screen_ready_ ||
		    has_active_lora_for_key(LoraSlotKey{-1, LoraTarget::LmHead}) ||
		    !quant_registry_.supports_matmul_blocks(lm_head_.format) || top_k == 0u ||
		    top_k > kCompactLogitMaxK)
			return -ENOTSUP;
		if (!out_rows)
			return -EINVAL;

		uint32_t out_tokens = 0u;
		void    *lm_in      = nullptr;
		int      rc         = prepare_lm_head_input(n_tokens, last_token_only, out_tokens, lm_in);
		if (rc != 0)
			return rc;

		const uint32_t V = cfg_.vocab_size;
		const uint32_t K = cfg_.d_model;
		const uint32_t B = (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows;
		const uint32_t H = std::min<uint32_t>(kHeadScreenHotBlocks, B);

		const size_t logits_bytes = static_cast<size_t>(out_tokens) *
					    static_cast<size_t>(V) * sizeof(float);
		rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;
		rc = ensure_head_screen_scratch(out_tokens, B, H);
		if (rc != 0)
			return rc;

		rc = launch(fn_head_screen_4b_, B, out_tokens, 128u, 0u,
			    lm_in, hs_codes4_buf_, hs_scales4_buf_, hs_enorm4_buf_,
			    hs_bmax_buf_, hs_bub4_buf_, V, K);
		if (rc != 0)
			return rc;

		rc = launch(fn_head_screen_mark_topk_, out_tokens, 1u, 256u, 0u,
			    hs_bmax_buf_, hs_hot_flags_buf_, hs_hot_ids_buf_,
			    hs_hot_cnt_buf_, B, H);
		if (rc != 0)
			return rc;

		const HipQuantLaunchCtx lc = quant_launch_ctx();
		rc = quant_registry_.launch_matmul_blocks(
			lc, lm_in, out_tokens, lm_head_, hs_hot_logits_buf_, H * 128u, B,
			hs_hot_flags_buf_, hs_hot_ids_buf_, hs_hot_cnt_buf_, H, true);
		if (rc != 0)
			return rc;

		rc = launch(fn_head_screen_refine_2b_, B, out_tokens, 128u, 0u,
			    lm_in, hs_codes4_buf_, hs_scales4_buf_, hs_codes2_buf_, hs_scales2_buf_,
			    hs_enorm6_buf_, hs_bub4_buf_, hs_hot_flags_buf_, hs_hot_logits_buf_,
			    hs_hot_cnt_buf_, hs_surv_flags_buf_, V, K, B, H, top_k);
		if (rc != 0)
			return rc;

		rc = quant_registry_.launch_matmul_blocks(
			lc, lm_in, out_tokens, lm_head_, logits_buf_, V, B,
			hs_surv_flags_buf_, hs_hot_ids_buf_, hs_hot_cnt_buf_, H, false);
		if (rc != 0)
			return rc;

		rc = launch(fn_head_screen_gather_topk_, out_tokens, 1u, 256u, 0u,
			    logits_buf_, hs_hot_logits_buf_, hs_hot_ids_buf_, hs_hot_cnt_buf_,
			    hs_surv_flags_buf_, hs_compact_out_buf_, V, B, H, top_k);
		if (rc != 0)
			return rc;

		const size_t compact_bytes = static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow);
		rc = memcpy_async(out_rows, hs_compact_out_buf_, compact_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0)
			return rc;

		rc = sync();
		if (rc != 0)
			return rc;
		/* Positive logit_scale and tanh are monotonic, so the screen's top-k order is unchanged. */
		if (cfg_.has_logit_scale()) {
			const float sc = cfg_.logit_scale;
			for (uint32_t row = 0u; row < out_tokens; row++) {
				CompactLogitRow &r = out_rows[row];
				for (uint32_t i = 0u; i < r.count && i < kCompactLogitMaxK; i++)
					r.logits[i] *= sc;
			}
		}
		if (cfg_.final_logit_softcap > 0.0f) {
			const float cap = cfg_.final_logit_softcap;
			for (uint32_t row = 0u; row < out_tokens; row++) {
				CompactLogitRow &r = out_rows[row];
				for (uint32_t i = 0u; i < r.count && i < kCompactLogitMaxK; i++)
					r.logits[i] = cap * std::tanh(r.logits[i] / cap);
			}
		}
		return 0;
	}

	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override
	{
		if (!has_head_ || !out_hidden || n_tokens == 0u)
			return -EINVAL;
		const bool glm5_head = cfg_.is_glm5();
		if ((!cfg_.has_mhc() || glm5_head) && !output_norm_w_ && !cfg_.is_bidirectional())
			return -EINVAL;
		if (cfg_.has_mhc() && !glm5_head && !hc_head_.valid)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_ || !x_norm_buf_)
			return -EINVAL;

		int rc = 0;
		if (cfg_.has_altup()) {
			rc = g3n_unembed(hidden_buf_, n_tokens, g3n_attn_buf_);
			if (rc == 0)
				rc = launch_output_norm(g3n_attn_buf_, 0u, x_norm_buf_, n_tokens);
		} else if (glm5_head) {
			rc = launch_mhc_mean_collapse(hidden_buf_, x_norm_buf_, n_tokens);
			if (rc == 0)
				rc = launch_rmsnorm(x_norm_buf_, 0u, output_norm_w_, x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
		} else if (cfg_.has_mhc()) {
			rc = run_mhc_pre_mix(hidden_buf_, 0u, hc_head_, n_tokens, x_norm_buf_, nullptr);
		} else {
			rc = cfg_.is_bidirectional()
			             ? run_enc_final_norm(n_tokens)
			             : launch_output_norm(hidden_buf_, 0u, x_norm_buf_, n_tokens);
		}
		if (rc != 0)
			return rc;

		rc = memcpy_async(out_hidden, x_norm_buf_,
				  static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float),
				  kHipMemcpyDeviceToHost);
		if (rc != 0)
			return rc;
		return sync();
	}

	/* ------------------------------------------------------------------ */
	/* Encoder (bidirectional / embedding) execution                       */
	/* ------------------------------------------------------------------ */

	bool needs_fused_gate_up_buf() const
	{
		return !experts_only_ && any_fused_gate_up_ &&
		       ((max_d_ff_ > 0u) ? max_d_ff_ : cfg_.d_ff) > 0u;
	}
	bool needs_fused_qkv_buf() const
	{
		return !experts_only_ && any_fused_qkv_ && cfg_.n_heads > 0u &&
		       cfg_.n_kv_heads > 0u && cfg_.head_dim > 0u;
	}
	bool enc_type_ids_wanted() const
	{
		return !experts_only_ && token_type_embd_ != nullptr;
	}

	static uint32_t enc_act_mode(FfnActivation a)
	{
		switch (a) {
		case FfnActivation::GeluExact:
		case FfnActivation::GeGluExact:
			return 0u;
		case FfnActivation::GeluTanh:
		case FfnActivation::GeGluTanh:
			return 1u;
		case FfnActivation::SwiGlu:
		case FfnActivation::GptOssSwiGlu:
		case FfnActivation::ReLU2:
			break;
		}
		return 2u;
	}

	/* LayerNorm of n_rows rows of dim; out may alias x; w / bias may be null. */
	int launch_layernorm(void *x, void *w, void *bias, void *out, uint32_t n_rows,
	                     uint32_t dim) const
	{
		if (n_rows == 0u || dim == 0u)
			return 0;
		const float eps = cfg_.rms_eps;
		return launch(fn_enc_layernorm_, n_rows, 1u, 256u, 0u, x, w, bias, out, n_rows, dim,
		              eps);
	}

	/* In-place per-head no-bias LayerNorm with 2D [n_heads, head_dim] weight. */
	int launch_layernorm_heads_2d(void *x, void *w, uint32_t n_tokens, uint32_t n_heads,
	                              uint32_t head_dim) const
	{
		const uint64_t total_rows = static_cast<uint64_t>(n_tokens) * n_heads;
		if (total_rows == 0u || head_dim == 0u)
			return 0;
		if (total_rows > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		return launch(fn_enc_layernorm_heads_2d_, static_cast<unsigned int>(total_rows), 1u,
		              256u, 0u, x, w, n_tokens, n_heads, head_dim, cfg_.rms_eps);
	}

	/* Output norm: no-bias / optional-bias LayerNorm when use_layer_norm, else RMSNorm. */
	int launch_output_norm(void *x, uint32_t x_elem_offset, void *out, uint32_t n_rows) const
	{
		if (cfg_.use_layer_norm || cfg_.encoder.use_layer_norm) {
			return launch_layernorm(
				ptr_add_bytes(x,
			                      static_cast<size_t>(x_elem_offset) * sizeof(float)),
				output_norm_w_, output_norm_b_, out, n_rows, cfg_.d_model);
		}
		return launch_rmsnorm(x, x_elem_offset, output_norm_w_, out, n_rows, cfg_.d_model,
		                      cfg_.rms_eps);
	}

	/* Encoder pre-norm: LayerNorm (+ optional bias) or RMSNorm, per the model's norm family. */
	int launch_enc_norm(void *x, void *w, void *bias, void *out, uint32_t n_rows,
	                    uint32_t dim) const
	{
		if (cfg_.encoder.use_layer_norm)
			return launch_layernorm(x, w, bias, out, n_rows, dim);
		return launch_rmsnorm(x, 0u, w, out, n_rows, dim, cfg_.rms_eps);
	}

	/* Final output_norm of the encoder hidden rows into x_norm_buf_ (no norm: a plain copy). */
	int run_enc_final_norm(uint32_t n_tokens)
	{
		const uint32_t d = cfg_.d_model;
		if (!output_norm_w_)
			return memcpy_async(x_norm_buf_, hidden_buf_,
			                    static_cast<size_t>(n_tokens) * d * sizeof(float),
			                    kHipMemcpyDeviceToDevice);
		return launch_enc_norm(hidden_buf_, output_norm_w_, output_norm_b_, x_norm_buf_,
		                       n_tokens, d);
	}

	/*
	 * Token embedding lookup (through the quantization registry) followed by the encoder embedding stage on the
	 * device: h = h * embed_scale + position_embd[pos_offset + t] + token_type_embd[type_id], then the optional
	 * embedding LayerNorm (BERT / XLM-R / ModernBERT).
	 */
	int embed_tokens_with_types(const int32_t *token_ids, const int32_t *token_type_ids,
	                            uint32_t n_tokens) override
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u || !token_embd_.valid())
			return -EINVAL;
		if (!enc_embed_extras_)
			return embed_tokens_base(token_ids, n_tokens);
		const uint32_t d = cfg_.d_model;
		if (position_embd_ &&
		    static_cast<uint64_t>(cfg_.encoder.pos_embd_offset) + n_tokens > position_rows_)
			return -EINVAL;
		if (token_type_embd_ && token_type_ids) {
			for (uint32_t t = 0u; t < n_tokens; t++) {
				if (token_type_ids[t] < 0 ||
				    static_cast<uint64_t>(token_type_ids[t]) >= type_rows_)
					return -EINVAL;
			}
		}

		int rc = embed_tokens_base(token_ids, n_tokens);
		if (rc != 0)
			return rc;

		void *dev_types = nullptr;
		if (token_type_embd_ && token_type_ids) {
			if (type_ids_pending_) {
				rc = sync();
				if (rc != 0)
					return rc;
			}
			host_type_ids_.assign(token_type_ids, token_type_ids + n_tokens);
			rc = memcpy_async(enc_type_ids_buf_, host_type_ids_.data(),
			                  static_cast<size_t>(n_tokens) * sizeof(int32_t),
			                  kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			type_ids_pending_ = true;
			dev_types = enc_type_ids_buf_;
		}

		if (position_embd_ || token_type_embd_ || cfg_.encoder.embed_scale != 1.0f) {
			const uint64_t total = static_cast<uint64_t>(n_tokens) * d;
			const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
			const uint32_t pos_off = cfg_.encoder.pos_embd_offset;
			const float scale = cfg_.encoder.embed_scale;
			rc = launch(fn_enc_pos_type_, blocks, 1u, 256u, 0u, hidden_buf_,
			            position_embd_, token_type_embd_, dev_types, n_tokens, d,
			            pos_off, scale);
			if (rc != 0)
				return rc;
		}
		if (token_embd_norm_w_)
			rc = launch_layernorm(hidden_buf_, token_embd_norm_w_, token_embd_norm_b_,
			                      hidden_buf_, n_tokens, d);
		return rc;
	}

	/*
	 * Bidirectional encoder layers over the whole sequence (no KV cache): BERT / XLM-R (post-norm LayerNorm, biases),
	 * ModernBERT (pre-norm, fused Wqkv + Wi, dual-theta NeoX RoPE, global + local sliding window) and bidirectional
	 * EmbeddingGemma (four RMSNorms, QK-norm, dual-theta NeoX RoPE, global + local sliding window). Every projection
	 * goes through the quantization registry's FP32-activation matmul, so embeddings never stage through FP16 tiles.
	 */
	int run_bidir_layers_hip(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens)
	{
		const uint32_t d = cfg_.d_model;
		const uint32_t H = cfg_.n_heads;
		const uint32_t KV = cfg_.n_kv_heads;
		const uint32_t HD = cfg_.head_dim;
		if (KV == 0u || (H % KV) != 0u || HD == 0u || HD > 256u)
			return -EINVAL;
		if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_ || !x_norm_buf_ ||
		    !proj_buf_ || !hidden_buf_)
			return -EINVAL;

		const bool post_norm = cfg_.encoder.post_norm;
		const bool post_sub = cfg_.encoder.has_post_sublayer_norm;
		const uint32_t act_mode = enc_act_mode(cfg_.encoder.ffn_act);
		const float scale = (cfg_.encoder.attn_scale_override > 0.0f)
		                            ? cfg_.encoder.attn_scale_override
		                            : (1.0f / std::sqrt(static_cast<float>(HD)));
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : HD;
		const uint32_t neox = cfg_.rope_neox ? 1u : 0u;
		const uint32_t n_d = n_tokens * d;

		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			const HipLayerWeights &lw = layers_[idx];
			const HipLayerState &st = states_[idx];
			int rc = 0;

			/* Attention sublayer */
			void *attn_in = hidden_buf_;
			if (!post_norm && lw.attn_norm_w) {
				rc = launch_enc_norm(hidden_buf_, lw.attn_norm_w, lw.attn_norm_b,
				                     x_norm_buf_, n_tokens, d);
				if (rc != 0)
					return rc;
				attn_in = x_norm_buf_;
			}
			if ((rc = launch_matmul_fp32(attn_in, n_tokens, lw.attn_q, lw.attn_q_bias,
			                             q_raw_buf_)) != 0 ||
			    (rc = launch_matmul_fp32(attn_in, n_tokens, lw.attn_k, lw.attn_k_bias,
			                             k_buf_)) != 0 ||
			    (rc = launch_matmul_fp32(attn_in, n_tokens, lw.attn_v, lw.attn_v_bias,
			                             v_buf_)) != 0)
				return rc;
			if (lw.attn_q_norm_w &&
			    (rc = launch_rmsnorm(q_raw_buf_, 0u, lw.attn_q_norm_w, q_raw_buf_,
			                         n_tokens * H, HD, cfg_.rms_eps)) != 0)
				return rc;
			if (lw.attn_k_norm_w &&
			    (rc = launch_rmsnorm(k_buf_, 0u, lw.attn_k_norm_w, k_buf_,
			                         n_tokens * KV, HD, cfg_.rms_eps)) != 0)
				return rc;
			if (cfg_.encoder.use_rope) {
				const void *tbl = rope_table_for(st);
				const float ms = rope_mscale_for(st);
				if (!tbl)
					return -EINVAL;
				if ((rc = launch_rope(q_raw_buf_, n_tokens, H, HD, rdim, 0u, neox,
				                      false, tbl, ms)) != 0 ||
				    (rc = launch_rope(k_buf_, n_tokens, KV, HD, rdim, 0u, neox,
				                      false, tbl, ms)) != 0)
					return rc;
			}

			const uint32_t swa_r = encoder_swa_radius(cfg_, l);
			rc = launch(fn_enc_attn_, n_tokens, H, 128u, 0u, q_raw_buf_, k_buf_, v_buf_,
			            attn_out_buf_, n_tokens, H, KV, HD, scale, swa_r);
			if (rc != 0)
				return rc;
			rc = launch_matmul_fp32(attn_out_buf_, n_tokens, lw.attn_output,
			                        lw.attn_output_bias, proj_buf_);
			if (rc != 0)
				return rc;
			if (post_norm) {
				if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0 ||
				    (rc = launch_layernorm(hidden_buf_, lw.attn_post_norm_w,
				                           lw.attn_post_norm_b, hidden_buf_,
				                           n_tokens, d)) != 0)
					return rc;
			} else {
				if (post_sub && lw.attn_post_norm_w &&
				    (rc = launch_rmsnorm(proj_buf_, 0u, lw.attn_post_norm_w,
				                         proj_buf_, n_tokens, d, cfg_.rms_eps)) !=
				            0)
					return rc;
				if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0)
					return rc;
			}

			/* FFN sublayer */
			void *ffn_in = hidden_buf_;
			if (!post_norm && lw.ffn_norm_w) {
				rc = launch_enc_norm(hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b,
				                     x_norm_buf_, n_tokens, d);
				if (rc != 0)
					return rc;
				ffn_in = x_norm_buf_;
			}
			const uint32_t d_ff = lw.ffn_down.K;
			void *act = nullptr;
			if (lw.ffn_gate_up.valid()) {
				if (!enc_gu_buf_)
					return -EINVAL;
				if ((rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_gate_up,
				                             lw.ffn_gate_up_bias, enc_gu_buf_)) !=
				    0)
					return rc;
				const uint64_t total = static_cast<uint64_t>(n_tokens) * d_ff;
				const uint32_t fused = 1u;
				rc = launch(fn_enc_geglu_,
				            static_cast<uint32_t>((total + 255u) / 256u), 1u, 256u,
				            0u, enc_gu_buf_, enc_gu_buf_, ffn_gate_buf_, n_tokens,
				            d_ff, fused, act_mode);
				act = ffn_gate_buf_;
			} else if (!lw.ffn_gate.valid()) {
				if ((rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_up,
				                             lw.ffn_up_bias, ffn_up_buf_)) != 0)
					return rc;
				const uint32_t count = n_tokens * d_ff;
				rc = launch(fn_enc_gelu_, (count + 255u) / 256u, 1u, 256u, 0u,
				            ffn_up_buf_, count, act_mode);
				act = ffn_up_buf_;
			} else {
				if ((rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_gate,
				                             lw.ffn_gate_bias, ffn_gate_buf_)) !=
				            0 ||
				    (rc = launch_matmul_fp32(ffn_in, n_tokens, lw.ffn_up,
				                             lw.ffn_up_bias, ffn_up_buf_)) != 0)
					return rc;
				const uint64_t total = static_cast<uint64_t>(n_tokens) * d_ff;
				const uint32_t fused = 0u;
				rc = launch(fn_enc_geglu_,
				            static_cast<uint32_t>((total + 255u) / 256u), 1u, 256u,
				            0u, ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_, n_tokens,
				            d_ff, fused, act_mode);
				act = ffn_gate_buf_;
			}
			if (rc != 0)
				return rc;
			rc = launch_matmul_fp32(act, n_tokens, lw.ffn_down, lw.ffn_down_bias,
			                        proj_buf_);
			if (rc != 0)
				return rc;
			if (post_norm) {
				if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0 ||
				    (rc = launch_layernorm(hidden_buf_, lw.ffn_post_norm_w,
				                           lw.ffn_post_norm_b, hidden_buf_,
				                           n_tokens, d)) != 0)
					return rc;
			} else {
				if (post_sub && lw.ffn_post_norm_w &&
				    (rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w,
				                         proj_buf_, n_tokens, d, cfg_.rms_eps)) !=
				            0)
					return rc;
				if ((rc = launch_add_residual(hidden_buf_, proj_buf_, n_d)) != 0)
					return rc;
			}
		}
		return 0;
	}

	void set_scope_context(const scope::ScopePlan *plan,
			       scope::ScopeStepCapture *capture) override
	{
		scope_plan_    = plan;
		scope_capture_ = capture;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
	}

	void set_scope_context_batched(const scope::ScopePlan *const *plans,
				       scope::ScopeStepCapture *const *captures,
				       uint32_t n_items) override
	{
		scope_plan_    = nullptr;
		scope_capture_ = nullptr;
		scope_batch_plans_.clear();
		scope_batch_captures_.clear();
		if (plans && n_items > 0u) {
			scope_batch_plans_.assign(plans, plans + n_items);
			if (captures)
				scope_batch_captures_.assign(captures, captures + n_items);
			else
				scope_batch_captures_.assign(n_items, nullptr);
		}
	}

	int collapse_hc_hidden(const float *res_rows,
			       uint32_t n_rows,
			       float *d_model_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!res_rows || !d_model_out || n_rows == 0u)
			return -EINVAL;
		const uint32_t d       = cfg_.d_model;
		const uint32_t res_dim = cfg_.residual_dim();
		if (d == 0u || res_dim == 0u)
			return -EINVAL;
		if (!cfg_.has_mhc() && !cfg_.has_altup()) {
			std::memcpy(d_model_out, res_rows,
				    static_cast<size_t>(n_rows) * d * sizeof(float));
			return 0;
		}
		if (!cfg_.has_altup() && !cfg_.is_glm5() && !hc_head_.valid)
			return -EINVAL;
		if (scratch_tokens_ == 0u || !x_norm_buf_ || (cfg_.has_altup() && !g3n_pred_buf_)) {
			const int rc = ensure_scratch(1u);
			if (rc != 0)
				return rc;
		}
		const uint32_t max_chunk = std::max<uint32_t>(1u, scratch_tokens_);
		for (uint32_t row0 = 0u; row0 < n_rows; row0 += max_chunk) {
			const uint32_t chunk     = std::min(max_chunk, n_rows - row0);
			const size_t   in_bytes  = static_cast<size_t>(chunk) * res_dim * sizeof(float);
			const size_t   out_bytes = static_cast<size_t>(chunk) * d * sizeof(float);
			int rc = ensure_scope_res_buf(in_bytes);
			if (rc != 0)
				return rc;
			rc = memcpy_async(scope_res_buf_,
					  res_rows + static_cast<size_t>(row0) * res_dim,
					  in_bytes, kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			if (cfg_.has_altup())
				rc = g3n_unembed(scope_res_buf_, chunk, g3n_attn_buf_);
			else if (cfg_.is_glm5())
				rc = launch_mhc_mean_collapse(scope_res_buf_, x_norm_buf_, chunk);
			else
				rc = run_mhc_pre_mix(scope_res_buf_, 0u, hc_head_, chunk,
				                     x_norm_buf_, nullptr);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = memcpy_async(d_model_out + static_cast<size_t>(row0) * d,
			                  cfg_.has_altup() ? g3n_attn_buf_ : x_norm_buf_, out_bytes,
			                  kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!d_model_rows || !logits_out || n_rows == 0u || !lm_head_.valid())
			return -EINVAL;
		const uint32_t d         = cfg_.d_model;
		const uint32_t vocab     = cfg_.vocab_size;
		const bool     direct_hc = cfg_.has_mhc() && !cfg_.is_glm5();
		if (d == 0u || vocab == 0u)
			return -EINVAL;
		if (!direct_hc && !output_norm_w_)
			return -EINVAL;
		if (scratch_tokens_ == 0u || !x_norm_buf_ || !proj_buf_) {
			const int rc = ensure_scratch(1u);
			if (rc != 0)
				return rc;
		}
		const uint32_t max_chunk = std::max<uint32_t>(1u, scratch_tokens_);
		for (uint32_t row0 = 0u; row0 < n_rows; row0 += max_chunk) {
			const uint32_t chunk        = std::min(max_chunk, n_rows - row0);
			const size_t   in_bytes     = static_cast<size_t>(chunk) * d * sizeof(float);
			const size_t   logits_bytes = static_cast<size_t>(chunk) * vocab * sizeof(float);
			int rc = ensure_logits_buf(logits_bytes);
			if (rc != 0)
				return rc;
			rc = memcpy_async(proj_buf_,
					  d_model_rows + static_cast<size_t>(row0) * d,
					  in_bytes, kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			void *lm_in = proj_buf_;
			if (!direct_hc) {
				rc = launch_output_norm(proj_buf_, 0u, x_norm_buf_, chunk);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				lm_in = x_norm_buf_;
			}
			rc = launch_matmul(lm_in, chunk, lm_head_, nullptr, logits_buf_);
			if (rc == 0 && cfg_.has_logit_scale()) {
				rc = launch_vec_scale(logits_buf_,
				                      static_cast<uint64_t>(chunk) * vocab,
				                      cfg_.logit_scale);
			}
			if (rc == 0)
				rc = launch_final_logit_softcap(
					logits_buf_, static_cast<uint64_t>(chunk) * vocab);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = memcpy_async(logits_out + static_cast<size_t>(row0) * vocab,
					  logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int write_hidden_to_shared(macrdna_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || cfg_.d_model == 0u)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		return export_f32_buf_to_shared(hidden_buf_, n_elems, shared, byte_offset, wire_f32);
	}

	int read_hidden_from_shared(macrdna_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || cfg_.d_model == 0u)
			return -EINVAL;

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.residual_dim();
		rc = import_f32_buf_from_shared(shared, byte_offset, hidden_buf_, n_elems, wire_f32);
		if (rc == 0) {
			h_nextn_tokens_     = 0u;
			last_hidden_tokens_ = n_tokens;
		}
		return rc;
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		return state_coord_.layer_state_bytes(cfg_, layer, n_tokens);
	}

	int export_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens,
		                                         shared, byte_offset, true, *this);
	}

	int import_layer_state_slot(uint32_t slot_id, uint32_t layer, uint32_t pos_start,
	                            uint32_t n_tokens, macrdna_metal_buf_t *shared,
	                            size_t byte_offset) override
	{
		return state_coord_.transfer_layer_state(cfg_, slot_id, layer, pos_start, n_tokens,
		                                         shared, byte_offset, false, *this);
	}

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t mtp_seq_len,
					StateSnapshot &out) override
	{
		const int rc = state_coord_.capture_state_snapshot_slot(slot_id, seq_len, mtp_seq_len, out, *this);
		if (rc == 0)
			out.mrope_delta = slot_mrope_delta(slot_id);
		return rc;
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len = 0u,
					uint32_t skip_kv_blocks = 0u) override
	{
		const int rc = state_coord_.restore_state_snapshot_slot(
			slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
		if (rc == 0)
			set_slot_mrope_delta(slot_id, snap.mrope_delta);
		return rc;
	}

	int restore_state_snapshot_prefix_slot(uint32_t slot_id, const StateSnapshot &snap,
	                                       uint32_t restore_seq_len = 0u,
	                                       uint32_t skip_kv_blocks = 0u) override
	{
		const int rc = state_coord_.restore_state_snapshot_prefix_slot(
			slot_id, snap, restore_seq_len, skip_kv_blocks, *this);
		if (rc == 0)
			set_slot_mrope_delta(slot_id, snap.mrope_delta);
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Heterogeneous MoE expert-split primitives               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin_slot(uint32_t layer,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		/* Pending multimodal inputs must match this chunk; any error drops them. */
		int rc = 0;
		if (pending_mrope_tokens_ != 0u && pending_mrope_tokens_ != n_tokens)
			rc = -EINVAL;
		if (pending_bidir_tokens_ != 0u && pending_bidir_tokens_ != n_tokens)
			rc = -EINVAL;
		for (const auto &ds : pending_deepstack_) {
			if (ds.second.n_tokens > n_tokens)
				rc = -EINVAL;
		}
		if (rc == 0)
			rc = run_layer_split_moe_begin_impl(layer, slot_id, pos, n_tokens,
							    nullptr,
							    remote_exp_start, remote_exp_end,
							    shared, in_offset, route_offset,
							    wire_f32, out_remote_active);
		if (rc != 0)
			clear_pending_multimodal();
		return rc;
	}

	int run_layer_split_moe_begin_batched(uint32_t layer,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      macrdna_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
		/* Multimodal inputs are single-slot only; never leak them into a batched step. */
		clear_pending_multimodal();
		if (n_items == 0u)
			return 0;
		if (!items)
			return -EINVAL;
		return run_layer_split_moe_begin_impl(layer, 0u, 0u, n_items,
						      items,
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_impl(uint32_t layer,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   const BatchItem *items,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   macrdna_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active)
	{
		const bool batched = (items != nullptr);
		if (experts_only_ || !shared || !out_remote_active || n_tokens == 0u)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (states_.size() != layers_.size() || max_slots_ == 0u || max_seq_len_ == 0u ||
		    scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;
		if (has_gemma4_ple_ && !scope_gemma4_ple_all_disabled(n_tokens, batched) &&
		    gemma4_ple_tokens_ != n_tokens)
			return -EINVAL;

		uint32_t batch_slots[kMaxBatchSlots];
		uint32_t batch_positions[kMaxBatchSlots];
		if (batched) {
			int vrc = validate_batch_items(items, n_tokens, max_slots_, max_seq_len_, true);
			if (vrc != 0)
				return vrc;
			for (uint32_t i = 0u; i < n_tokens; i++) {
				batch_slots[i]     = items[i].slot_id;
				batch_positions[i] = items[i].pos;
			}
		} else {
			if (slot_id >= max_slots_)
				return -EINVAL;
			if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
				return -EINVAL;
		}

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t x_elems     = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t x_bytes     = x_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t top_k       = cfg_.n_experts_used;
		const size_t total_tk    = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   total_tk * (sizeof(int32_t) + sizeof(float));
		if (in_offset > info.size || x_bytes > info.size - in_offset)
			return -EINVAL;
		if (route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if (wire_f32 && (in_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (in_offset & 1u) != 0u)
			return -EINVAL;

		const size_t idx = layer - layer_start_;
		const auto &lw   = layers_[idx];
		auto &st         = states_[idx];
		*out_remote_active = 0u;

		if (int swa_rc = validate_swa_ring_chunk(layer, layer + 1u, n_tokens); swa_rc != 0)
			return swa_rc;

		if (state_coord_.has_paged_kv() && state_coord_.layer_swa_ring_blocks(idx) == 0u) {
			int erc = batched
					  ? state_coord_.ensure_writable_batch_blocks(items, n_tokens)
					  : state_coord_.ensure_writable_slot_blocks(slot_id, pos, n_tokens);
			if (erc != 0)
				return erc;
		}

		const uint32_t *bslots = nullptr;
		const uint32_t *bpos   = nullptr;
		if (batched) {
			rc = upload_batch_meta(batch_slots, batch_positions, n_tokens);
			if (rc != 0)
				return rc;
			bslots = batch_slots;
			bpos   = batch_positions;
		}
		if (layer_kind_has_kv(lw.kind) && cfg_.layer_owns_kv(layer) &&
		    state_coord_.has_paged_kv() && state_coord_.layer_swa_ring_blocks(idx) == 0u) {
			rc = sync_block_tables();
			if (rc != 0)
				return rc;
		}
		h_nextn_tokens_ = 0u;
		split_batched_  = batched;
		split_pos_      = pos;
		split_pre_hidden_.clear();
		split_batch_items_.clear();
		if (batched)
			split_batch_items_.assign(items, items + n_tokens);
		const bool want_scope = scope_active_for_step(n_tokens, batched);
		HipScopeLayerCtx scope_ctx{};
		if (want_scope) {
			scope_prepare_step(n_tokens, batched);
			if (scope_wants_writes(n_tokens, batched)) {
				rc = read_back_scope_hidden(n_tokens, batched, split_pre_hidden_);
				if (rc != 0)
					return rc;
				if (layer_uses_mhc(lw)) {
					scope_ctx.want_reads = true;
					scope_ctx.batched    = batched;
					scope_ctx.n_tokens   = n_tokens;
				}
			}
		}
		if (lw.has_ple) {
			rc = run_ple_block_impl(lw, st, n_tokens, slot_id, bslots);
			if (rc != 0)
				return rc;
		}
		rc = run_attention_sublayer_impl(lw, st, pos, n_tokens, slot_id, bslots, bpos, false, nullptr,
						 scope_ctx.want_reads ? &scope_ctx : nullptr);
		if (rc != 0)
			return rc;
		if (scope_ctx.want_reads && !scope_ctx.reads.empty())
			scope_record_reads(layer, scope_ctx.reads.data(), n_tokens, batched);
		if (cfg_.moe_parallel_dense && lw.is_moe) {
			/* Router runs on post-attention residual hidden_buf_; x_norm_buf_ then receives pre_ffw_norm_2. */
			rc = run_moe_router_logits_and_topk(lw, hidden_buf_, n_tokens, x_norm_buf_);
			if (rc != 0)
				return rc;
			rc = launch_rmsnorm(hidden_buf_, 0u, lw.ffn_pre_norm_2_w, x_norm_buf_,
			                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		} else if (cfg_.parallel_attn_ffn) {
			if (!lw.is_moe)
				return 0;
			if (!par_norm_buf_)
				return -EINVAL;
			rc = run_moe_router_logits_and_topk(lw, par_norm_buf_, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
			rc = memcpy_async(x_norm_buf_, par_norm_buf_,
			                  static_cast<size_t>(n_tokens) * cfg_.d_model *
			                          sizeof(float),
			                  kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		} else {
			/* A single-sublayer mixer block ended with its own residual; an FFN-only block reads the attn_norm output */
			if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
				return 0;
			if (!layer_kind_is_ffn_only(lw.kind)) {
				rc = run_pre_ffn_norm(lw, n_tokens);
				if (rc != 0)
					return rc;
			}
			if (!lw.is_moe)
				return 0;
			rc = run_moe_router_logits_and_topk(lw, x_norm_buf_, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
		}

		/* Export x_norm_buf_ to shared@in_offset and read back tiny routing table */
		rc = enqueue_export_f32_to_shared(x_norm_buf_, x_elems, info, in_offset, wire_f32);
		if (rc != 0)
			return rc;

		host_moe_ids_.resize(total_tk);
		host_moe_weights_.resize(total_tk);
		rc = memcpy_async(host_moe_ids_.data(), moe_exp_ids_buf_,
				  total_tk * sizeof(int32_t), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = memcpy_async(host_moe_weights_.data(), moe_exp_weights_buf_,
				  total_tk * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;
		if (want_scope && scope_wants_routing(n_tokens, batched)) {
			scope_record_routing(layer, host_moe_ids_.data(), host_moe_weights_.data(),
					     n_tokens, batched, /*has_all_rows=*/true);
		}

		uint32_t n_remote = 0u;
		for (size_t i = 0; i < total_tk; i++) {
			const int32_t eid = host_moe_ids_[i];
			if (eid >= 0 &&
			    static_cast<uint32_t>(eid) >= remote_exp_start &&
			    static_cast<uint32_t>(eid) < remote_exp_end) {
				n_remote++;
			}
		}

		*out_remote_active = n_remote;
		if (n_remote > 0u) {
			uint8_t *rp = static_cast<uint8_t *>(info.cpu_ptr) + route_offset;
			MoeRouteHeader hdr{};
			hdr.n_tokens        = n_tokens;
			hdr.top_k           = static_cast<uint32_t>(top_k);
			hdr.n_active_remote = n_remote;
			hdr.reserved        = 0u;
			std::memcpy(rp, &hdr, sizeof(hdr));
			rp += sizeof(hdr);
			std::memcpy(rp, host_moe_ids_.data(), total_tk * sizeof(int32_t));
			rp += total_tk * sizeof(int32_t);
			std::memcpy(rp, host_moe_weights_.data(), total_tk * sizeof(float));
		}

		return 0;
	}

	int run_layer_split_moe_local(uint32_t layer, uint32_t n_tokens) override
	{
		if (experts_only_ || n_tokens == 0u)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !x_norm_buf_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
			return 0; /* mixer-only block: nothing to add, finish applies no residual */
		if (lw.is_moe) {
			int rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
			if (lw.has_shared_expert)
				rc = run_shared_expert_add(lw, n_tokens, proj_buf_);
			return rc;
		}
		void *ffn_in = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;
		int rc = run_dense_swiglu_body(lw, n_tokens, proj_buf_, ffn_in);
		if (rc == 0 && lw.ffn_post_norm_w)
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
		return rc;
	}

	int run_layer_split_moe_finish(uint32_t layer,
				       uint32_t n_tokens,
				       macrdna_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
		/* Multimodal inputs end with the last layer of the range or with any error. */
		struct MmFinishGuard {
			HipBackend *self;
			uint32_t    layer;
			bool        ok = false;
			~MmFinishGuard()
			{
				if (!ok || layer + 1u >= self->layer_end_)
					self->clear_pending_multimodal();
			}
		} mm_guard{this, layer};
		if (experts_only_ || n_tokens == 0u)
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_ || !proj_buf_)
			return -EINVAL;

		const auto &lw = layers_[layer - layer_start_];
		const size_t out_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;

		if (has_remote) {
			if (!shared)
				return -EINVAL;
			struct macrdna_metal_buf_info info;
			int rc = macrdna_metal_buf_get_info(shared, &info);
			if (rc != 0)
				return rc;
			const size_t out_bytes = out_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (out_offset > info.size || out_bytes > info.size - out_offset)
				return -EINVAL;
			if (wire_f32 && (out_offset & 3u) != 0u)
				return -EINVAL;
			if (!wire_f32 && (out_offset & 1u) != 0u)
				return -EINVAL;

			if (info.r9700_gpuva != 0u) {
				if (wire_f32) {
					void *src_dev = reinterpret_cast<void *>(
						static_cast<uintptr_t>(info.r9700_gpuva + out_offset));
					rc = launch_add_residual(proj_buf_, src_dev,
								 static_cast<uint32_t>(out_elems));
				} else {
					void *src_base = reinterpret_cast<void *>(
						static_cast<uintptr_t>(info.r9700_gpuva));
					rc = launch_add_f16(src_base, proj_buf_,
							    static_cast<uint64_t>(out_offset >> 1),
							    static_cast<uint32_t>(out_elems));
				}
				if (rc != 0)
					return rc;
			} else {
				if (!info.cpu_ptr)
					return -EIO;
				rc = ensure_wire_f16_buf(out_bytes);
				if (rc != 0)
					return rc;
				rc = memcpy_async(wire_f16_buf_,
						  static_cast<const uint8_t *>(info.cpu_ptr) + out_offset,
						  out_bytes, kHipMemcpyHostToDevice);
				if (rc != 0)
					return rc;
				if (wire_f32) {
					rc = launch_add_residual(proj_buf_, wire_f16_buf_,
								 static_cast<uint32_t>(out_elems));
				} else {
					rc = launch_add_f16(wire_f16_buf_, proj_buf_, 0u,
							    static_cast<uint32_t>(out_elems));
				}
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				rc = sync();
				if (rc != 0)
					return rc;
			}
		}

		int rc = 0;
		if (cfg_.moe_parallel_dense && lw.is_moe) {
			if (!parallel_dense_buf_)
				return -EINVAL;
			if (lw.ffn_post_norm_2_w) {
				rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			rc = launch_rmsnorm(hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
			if (rc == 0)
				rc = run_dense_swiglu_body(lw, n_tokens, parallel_dense_buf_);
			if (rc == 0 && lw.ffn_post_norm_1_w)
				rc = launch_rmsnorm(parallel_dense_buf_, 0u, lw.ffn_post_norm_1_w,
				                    parallel_dense_buf_, n_tokens, cfg_.d_model,
				                    cfg_.rms_eps);
			if (rc == 0)
				rc = launch_add_residual(proj_buf_, parallel_dense_buf_,
				                         n_tokens * cfg_.d_model);
			if (rc == 0 && lw.ffn_post_norm_w)
				rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		} else if (lw.is_moe && lw.ffn_post_norm_w) {
			rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}

		/* A single-sublayer mixer block already added its residual in begin */
		rc = (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
		             ? 0
		             : run_post_ffn_residual(lw, n_tokens, proj_buf_);
		if (rc == 0 && lw.has_gemma4_ple)
			rc = run_gemma4_ple_layer(layer - layer_start_, lw, n_tokens,
			                          split_batched_);
		if (rc == 0 && lw.layer_output_scale != 1.0f) {
			const uint64_t total =
				static_cast<uint64_t>(n_tokens) * cfg_.residual_dim();
			rc = launch_vec_scale(hidden_buf_, total, lw.layer_output_scale);
		}
		if (rc == 0 && !pending_deepstack_.empty())
			rc = apply_deepstack(layer, n_tokens);
		if (rc == 0) {
			rc = scope_apply_steering(layer, split_pos_,
						  split_batched_ ? split_batch_items_.data() : nullptr,
						  n_tokens, split_batched_);
			if (rc != 0)
				return rc;
			if (scope_active_for_step(n_tokens, split_batched_) &&
			    (scope_wants_writes(n_tokens, split_batched_) ||
			     scope_wants_lens_for_layer(layer, n_tokens, split_batched_))) {
				std::vector<float> h_after;
				rc = read_back_scope_hidden(n_tokens, split_batched_, h_after);
				if (rc != 0)
					return rc;
				scope_record_writes_and_lens(layer, split_pre_hidden_, h_after,
							     n_tokens, split_batched_);
			}
			h_nextn_tokens_ = 0u;
			split_pre_hidden_.clear();
			split_batched_ = false;
			split_pos_ = 0u;
			split_batch_items_.clear();
			mm_guard.ok = true;
		}
		return rc;
	}

	int run_moe_experts_from_shared(uint32_t layer,
					uint32_t n_tokens,
					macrdna_metal_buf_t *shared,
					size_t in_offset,
					size_t route_offset,
					size_t out_offset,
					bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || !cfg_.is_moe())
			return -EINVAL;
		if (layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		const auto &lw = layers_[layer - layer_start_];
		if (!lw.is_moe)
			return -EINVAL;

		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const size_t top_k       = cfg_.n_experts_used;
		const size_t x_elems     = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t x_bytes     = x_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t total_tk    = static_cast<size_t>(n_tokens) * top_k;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   total_tk * (sizeof(int32_t) + sizeof(float));

		if (in_offset > info.size || x_bytes > info.size - in_offset)
			return -EINVAL;
		if (out_offset > info.size || x_bytes > info.size - out_offset)
			return -EINVAL;
		if (route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if (wire_f32 && ((in_offset & 3u) != 0u || (out_offset & 3u) != 0u))
			return -EINVAL;
		if (!wire_f32 && ((in_offset & 1u) != 0u || (out_offset & 1u) != 0u))
			return -EINVAL;

		const uint8_t *rp = static_cast<const uint8_t *>(info.cpu_ptr) + route_offset;
		MoeRouteHeader hdr{};
		std::memcpy(&hdr, rp, sizeof(hdr));
		if (hdr.n_tokens != n_tokens || hdr.top_k != top_k)
			return -EINVAL;

		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		/* Copy tiny routing IDs/weights into VRAM scratch */
		const size_t ids_off = route_offset + sizeof(MoeRouteHeader);
		const size_t wts_off = ids_off + total_tk * sizeof(int32_t);
		if (info.r9700_gpuva != 0u) {
			rc = memcpy_async(moe_exp_ids_buf_,
					  reinterpret_cast<const void *>(static_cast<uintptr_t>(info.r9700_gpuva + ids_off)),
					  total_tk * sizeof(int32_t), kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
			rc = memcpy_async(moe_exp_weights_buf_,
					  reinterpret_cast<const void *>(static_cast<uintptr_t>(info.r9700_gpuva + wts_off)),
					  total_tk * sizeof(float), kHipMemcpyDeviceToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		} else {
			rc = memcpy_async(moe_exp_ids_buf_, rp + sizeof(MoeRouteHeader),
					  total_tk * sizeof(int32_t), kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			rc = memcpy_async(moe_exp_weights_buf_,
					  rp + sizeof(MoeRouteHeader) + total_tk * sizeof(int32_t),
					  total_tk * sizeof(float), kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}

		/* Import x_in -> x_norm_buf_ */
		rc = enqueue_import_f32_from_shared(info, in_offset, x_norm_buf_, x_elems, wire_f32);
		if (rc != 0) {
			(void)sync();
			return rc;
		}

		/* Execute local expert slice -> proj_buf_ */
		rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
		if (rc != 0) {
			(void)sync();
			return rc;
		}

		/* Export partial sum -> shared@out_offset and sync */
		rc = enqueue_export_f32_to_shared(proj_buf_, x_elems, info, out_offset, wire_f32);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return sync();
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Native MTP (nextn) draft block primitives               */
	/* ------------------------------------------------------------------ */

	int export_mtp_hidden(macrdna_metal_buf_t *shared,
			      size_t byte_offset,
			      uint32_t n_tokens,
			      bool wire_f32) override
	{
		if (!shared || experts_only_ || n_tokens == 0u || !hidden_buf_)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens)
			return -EINVAL;

		const size_t h_dim   = cfg_.is_glm5() ? static_cast<size_t>(cfg_.d_model) : static_cast<size_t>(cfg_.residual_dim());
		const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;
		void  *src_buf = hidden_buf_;
		size_t src_elem_off = 0u;

		if (h_nextn_buf_ && h_nextn_tokens_ >= n_tokens) {
			src_buf      = h_nextn_buf_;
			src_elem_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
		} else {
			const uint32_t row_off = (last_hidden_tokens_ >= n_tokens)
						 ? (last_hidden_tokens_ - n_tokens) : 0u;
			if (cfg_.is_glm5()) {
				/* GLM-5.3 hands the MTP block the head-normed d_model hidden, not its hc streams */
				if (!output_norm_w_)
					return -EINVAL;
				void *rows = ptr_add_bytes(hidden_buf_, static_cast<size_t>(row_off) * cfg_.residual_dim() * sizeof(float));
				int rc = launch_mhc_mean_collapse(rows, x_norm_buf_, n_tokens);
				if (rc == 0)
					rc = launch_rmsnorm(x_norm_buf_, 0u, output_norm_w_, x_norm_buf_, n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
				src_buf      = x_norm_buf_;
				src_elem_off = 0u;
			} else if (!cfg_.has_mhc()) {
				if (!output_norm_w_)
					return -EINVAL;
				int rc = launch_output_norm(hidden_buf_, row_off * cfg_.d_model,
				                            x_norm_buf_, n_tokens);
				if (rc != 0)
					return rc;
				src_buf      = x_norm_buf_;
				src_elem_off = 0u;
			} else {
				src_buf      = hidden_buf_;
				src_elem_off = static_cast<size_t>(row_off) * h_dim;
			}
		}

		return export_f32_buf_to_shared(ptr_add_bytes(src_buf, src_elem_off * sizeof(float)),
						n_elems, shared, byte_offset, wire_f32);
	}

	int run_mtp_step(const int32_t *token_ids,
			 uint32_t pos,
			 uint32_t n_tokens,
			 macrdna_metal_buf_t *h_shared,
			 size_t h_offset,
			 bool wire_f32,
			 float *logits_out) override
	{
		if (!mtp_.loaded || !token_ids || n_tokens == 0u || !token_embd_.valid())
			return -EINVAL;
		if (logits_out != nullptr && !lm_head_.valid())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (cfg_.is_glm5())
			return run_mtp_step_glm5(token_ids, pos, n_tokens, h_shared, h_offset, wire_f32, logits_out);

		const bool mtp_uses_mhc = mtp_.layer.hc_attn.valid;
		void *fallback_hn_buf = nullptr;
		if (!mtp_.hc_head.valid && !(mtp_uses_mhc && hc_head_.valid)) {
			fallback_hn_buf = mtp_.head_norm_w ? mtp_.head_norm_w : output_norm_w_;
			if (!fallback_hn_buf)
				return -EINVAL;
		}

		for (uint32_t t = 0; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
		}

		const size_t res_d = cfg_.residual_dim();
		const size_t res_elems = static_cast<size_t>(n_tokens) * res_d;
		if (h_shared == nullptr) {
			if (mtp_h_tokens_ < n_tokens || !mtp_h_buf_)
				return -EINVAL;
		}

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		const size_t logits_bytes = static_cast<size_t>(n_tokens) *
					    cfg_.vocab_size * sizeof(float);
		if (logits_out != nullptr) {
			rc = ensure_logits_buf(logits_bytes);
			if (rc != 0)
				return rc;
		}

		size_t h_read_elem_off = 0u;
		if (h_shared != nullptr) {
			rc = ensure_mtp_h_buf(n_tokens, false);
			if (rc != 0)
				return rc;
			rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, res_elems, wire_f32);
			if (rc != 0)
				return rc;
			mtp_h_tokens_ = n_tokens;
			h_read_elem_off = 0u;
		} else {
			h_read_elem_off = static_cast<size_t>(mtp_h_tokens_ - n_tokens) * res_d;
		}
		void *mtp_h_read_ptr = ptr_add_bytes(mtp_h_buf_, h_read_elem_off * sizeof(float));

		int32_t single_tok_id = -1;
		if (n_tokens == 1u) {
			single_tok_id = token_ids[0];
		} else {
			if (token_ids_pending_) {
				rc = sync();
				if (rc != 0)
					return rc;
			}
			host_token_ids_.assign(token_ids, token_ids + n_tokens);
			rc = memcpy_async(token_ids_buf_, host_token_ids_.data(),
					  static_cast<size_t>(n_tokens) * sizeof(int32_t),
					  kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			token_ids_pending_ = true;
		}

		/* 1. Embed token_ids -> mtp_e_buf_ [n_tokens, d_model] */
		rc = launch_embed(mtp_e_buf_, n_tokens, single_tok_id);
		if (rc != 0)
			return rc;

		/* 2. enorm(e) and hnorm(h_prev) */
		const uint32_t e_dim     = mtp_.enorm_dim;
		const uint32_t h_dim     = mtp_.hnorm_dim;
		const uint32_t eh_in_dim = mtp_.eh_proj.K;
		void *e_src = mtp_e_buf_;
		if (mtp_.enorm_w) {
			if (e_dim == cfg_.residual_dim() && cfg_.has_mhc()) {
				rc = launch_mhc_broadcast(mtp_e_buf_, mtp_hidden_buf_, n_tokens);
				if (rc != 0)
					return rc;
				rc = launch_mhc_rmsnorm(mtp_hidden_buf_, 0u, mtp_.enorm_w, mtp_e_buf_, n_tokens);
				if (rc != 0)
					return rc;
			} else {
				rc = launch_rmsnorm(mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_,
						    n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		}

		uint32_t e_cat_dim = e_dim;
		const bool per_stream_eh = (cfg_.has_mhc() && mtp_uses_mhc &&
					    e_dim == cfg_.d_model &&
					    h_dim == cfg_.residual_dim() &&
					    eh_in_dim == 2u * cfg_.d_model &&
					    mtp_.eh_proj.R == cfg_.d_model);
		if (cfg_.has_mhc() && e_dim == cfg_.d_model && h_dim == cfg_.residual_dim() &&
		    (eh_in_dim == 2u * cfg_.residual_dim() || per_stream_eh)) {
			rc = launch_mhc_broadcast(mtp_e_buf_, mtp_hidden_buf_, n_tokens);
			if (rc != 0)
				return rc;
			e_src     = mtp_hidden_buf_;
			e_cat_dim = cfg_.residual_dim();
		}

		if (mtp_.hnorm_w) {
			if (cfg_.has_mhc() && h_dim == cfg_.residual_dim()) {
				rc = launch_mhc_rmsnorm(mtp_h_read_ptr, 0u, mtp_.hnorm_w, mtp_h_norm_buf_, n_tokens);
				if (rc != 0)
					return rc;
			} else if (cfg_.has_mhc() && h_dim == cfg_.d_model) {
				rc = launch_mhc_mean_collapse(mtp_h_read_ptr, x_norm_buf_, n_tokens);
				if (rc != 0)
					return rc;
				rc = launch_rmsnorm(x_norm_buf_, 0u, mtp_.hnorm_w, mtp_h_norm_buf_,
						    n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			} else {
				rc = launch_rmsnorm(mtp_h_read_ptr, 0u, mtp_.hnorm_w, mtp_h_norm_buf_,
						    n_tokens, h_dim, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		}

		/* 3. Concat [e_norm, h_norm] -> mtp_eh_buf_ and project via eh_proj */
		void *h_src = mtp_.hnorm_w ? mtp_h_norm_buf_ : mtp_h_read_ptr;
		if (per_stream_eh) {
			/* Real qwen4exp MTP: per hc stream concat [enorm(e), hnorm(h)_s] -> eh_proj */
			const uint32_t n_rows = n_tokens * cfg_.hc_mult;
			rc = launch_concat_2d(e_src, h_src, mtp_eh_buf_, n_rows, cfg_.d_model, cfg_.d_model);
			if (rc != 0)
				return rc;
			rc = launch_matmul(mtp_eh_buf_, n_rows, mtp_.eh_proj, nullptr, mtp_hidden_buf_);
			if (rc != 0)
				return rc;
		} else {
			rc = launch_concat_2d(e_src, h_src, mtp_eh_buf_, n_tokens, e_cat_dim, h_dim);
			if (rc != 0)
				return rc;
			void *proj_dst = (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model)
					 ? x_norm_buf_ : mtp_hidden_buf_;
			rc = launch_matmul(mtp_eh_buf_, n_tokens, mtp_.eh_proj, nullptr, proj_dst);
			if (rc != 0)
				return rc;
			if (mtp_uses_mhc && mtp_.eh_proj.R == cfg_.d_model) {
				rc = launch_mhc_broadcast(proj_dst, mtp_hidden_buf_, n_tokens);
				if (rc != 0)
					return rc;
			}
		}

		/* 4. Run 1-layer MTP decoder block using mtp_hidden_buf_ without touching trunk hidden_buf_ */
		void *saved_hidden = hidden_buf_;
		hidden_buf_ = mtp_hidden_buf_;
		rc = run_full_layer(mtp_.layer, mtp_state_, pos, n_tokens, 0u, /*is_mtp=*/true);
		hidden_buf_ = saved_hidden;
		if (rc != 0)
			return rc;

		/* 5. Norm + optional LM head -> logits_buf_ + save next MTP hidden state into mtp_h_buf_ */
		void *next_h_src = mtp_hidden_buf_;
		bool next_h_needs_broadcast = false;
		if (mtp_.hc_head.valid) {
			if (logits_out != nullptr) {
				rc = run_mhc_pre_mix(mtp_hidden_buf_, 0u, mtp_.hc_head, n_tokens, x_norm_buf_, nullptr);
				if (rc != 0)
					return rc;
			}
			next_h_src = mtp_hidden_buf_;
		} else if (mtp_uses_mhc && hc_head_.valid) {
			if (logits_out != nullptr) {
				rc = run_mhc_pre_mix(mtp_hidden_buf_, 0u, hc_head_, n_tokens, x_norm_buf_, nullptr);
				if (rc != 0)
					return rc;
			}
			next_h_src = mtp_hidden_buf_;
		} else {
			rc = launch_rmsnorm(mtp_hidden_buf_, 0u, fallback_hn_buf, x_norm_buf_,
					    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			next_h_src = x_norm_buf_;
			next_h_needs_broadcast = cfg_.has_mhc();
		}

		if (logits_out != nullptr) {
			rc = launch_matmul(x_norm_buf_, n_tokens, lm_head_, nullptr, logits_buf_);
			if (rc != 0)
				return rc;
		}

		if (next_h_needs_broadcast) {
			rc = launch_mhc_broadcast(next_h_src, mtp_h_buf_, n_tokens);
			if (rc != 0)
				return rc;
		} else {
			rc = memcpy_async(mtp_h_buf_, next_h_src, res_elems * sizeof(float),
					  kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}

		if (logits_out != nullptr) {
			rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
			if (rc != 0)
				return rc;
		}
		rc = sync();
		if (rc == 0) {
			h_nextn_tokens_ = 0u;
			mtp_h_tokens_   = n_tokens;
		}
		return rc;
	}

	int sync() override { return sync_impl(); }

	/* const so the clamped-SwiGLU expert path (run_moe_limited_experts) can drain the stream in the middle of a layer. */
	int sync_impl() const
	{
		if (!hip_ || !stream_ || !sync_ev_)
			return -ENODEV;
		if (!stream_dirty_)
			return 0;
		hipError_t hrc = hip_->hipEventRecord(sync_ev_, stream_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "HipBackend: hipEventRecord failed: %d (%s)\n",
				     hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}
		hrc = hip_->hipEventSynchronize(sync_ev_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "HipBackend: hipEventSynchronize failed: %d (%s)\n",
				     hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}
		stream_dirty_        = false;
		token_ids_pending_   = false;
		type_ids_pending_ = false;
		batch_meta_pending_  = false;
		block_table_pending_ = false;
		step_args_pending_   = false;
		steer_pending_       = false;
		gemma4_ple_pending_ = false;
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* DFlash2 block-diffusion drafter (slot 0): target taps, ring KV      */
	/* ------------------------------------------------------------------ */

	int load_dflash2_drafter(const std::string &dir, std::string *err) override
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!d2_kernels_ready_)
			return fail(-ENOTSUP, "the loaded HSACO has no DFlash2 kernels (rebuild r9700_ops.hsaco)");
		if (experts_only_ || layers_.empty())
			return fail(-EINVAL, "DFlash2 needs a backend that owns the target trunk layers");
		if (e3_.loaded)
			return fail(-EBUSY, "cannot load DFlash2 while an EAGLE-3 drafter is loaded");

		DFlash2ModelStore store;
		std::string       sub_err;
		int rc = store.open(dir, &sub_err);
		if (rc != 0)
			return fail(rc, "DFlash2 checkpoint '" + dir + "': " + sub_err);

		HipDflash2 fresh;
		rc = build_dflash2(store, fresh, &sub_err);
		if (rc != 0) {
			release_dflash2(fresh);
			return fail(rc, sub_err);
		}
		release_dflash2(d2_);
		d2_            = std::move(fresh);
		d2_tap_layers_ = d2_.cfg.target_layer_ids;
		d2_stage_rows_ = 0u;
		d2_restart(0u);
		return 0;
	}

	int set_hidden_tap_layers(const std::vector<uint32_t> &layer_ids) override
	{
		d2_stage_rows_ = 0u;
		if (d2_.loaded && e3_.loaded)
			return -EBUSY;
		if (layer_ids.empty()) {
			d2_tap_layers_.clear();
			return 0;
		}
		if (!fn_d2_capture_tap_ || experts_only_ || layers_.empty())
			return -ENOTSUP;
		for (size_t i = 0u; i < layer_ids.size(); i++) {
			if (layer_ids[i] < layer_start_ || layer_ids[i] >= layer_end_)
				return -EINVAL;
			for (size_t j = 0u; j < i; j++) {
				if (layer_ids[j] == layer_ids[i])
					return -EINVAL;
			}
		}
		if (int src = d2_tap_layers_supported(layer_ids); src != 0)
			return src;
		if (d2_.loaded && layer_ids != d2_.cfg.target_layer_ids)
			return -EINVAL;
		if (e3_.loaded && layer_ids != e3_.cfg.target_layer_ids)
			return -EINVAL;
		d2_tap_layers_ = layer_ids;
		return 0;
	}

	/*
	 * Promotes the first n staged tap rows to drafter context: fc + hidden_norm, then every layer's K / V
	 * projection, per-head K norm and RoPE, scattered into the ring. Only the newest kv_cap rows can ever be
	 * attended, so an older backlog (a long prefill chunk) is skipped.
	 */
	int commit_dflash2_taps(uint32_t n_accepted_tokens) override
	{
		if (n_accepted_tokens > d2_stage_rows_)
			return -EINVAL;
		const uint32_t n = n_accepted_tokens;
		if (n == 0u) {
			d2_stage_rows_ = 0u;
			return 0;
		}
		if (!d2_.loaded)
			return -ENOTSUP;

		const uint64_t first_pos = d2_stage_pos_;
		/* Rows that do not continue the committed context (first commit of a slot, restored prefix, gap) restart it. */
		if (first_pos != d2_next_pos_)
			d2_restart(first_pos);
		const uint32_t skip = (n > d2_.kv_cap) ? (n - d2_.kv_cap) : 0u;
		int rc = d2_ingest(skip, n - skip, first_pos + skip);
		if (rc != 0) {
			(void)sync();
			d2_restart(first_pos);
			return rc;
		}
		d2_next_pos_   = first_pos + n;
		d2_ring_lo_    = std::max<uint64_t>(d2_ring_lo_, (d2_next_pos_ > d2_.kv_cap) ? (d2_next_pos_ - d2_.kv_cap) : 0u);
		d2_stage_rows_ = 0u;
		return 0;
	}

	/*
	 * One block-diffusion pass over [anchor, MASK x (B - 1)]. Only the B - 1 drafted int32 token IDs (and, on
	 * request, the draft logits) come back to the host.
	 */
	int run_dflash2_draft_block(int32_t anchor_token,
				    uint32_t pos,
				    uint32_t max_drafts,
				    std::vector<int32_t> &out_tokens,
				    std::vector<float> *out_logits,
				    std::string *err) override
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		auto fail = [&](int rc, const char *msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!d2_.loaded)
			return fail(-ENOTSUP, "no DFlash2 drafter is loaded");
		if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= d2_.V)
			return fail(-EINVAL, "anchor_token out of range for DFlash2 vocab_size");
		if (static_cast<uint64_t>(pos) + d2_.B > std::numeric_limits<uint32_t>::max())
			return fail(-EINVAL, "DFlash2 draft position exceeds 32-bit range");
		if (max_drafts == 0u)
			return 0;
		/* A draft that does not follow the committed context (restored prefix, rewind) starts from an empty one. */
		if (pos != d2_next_pos_)
			d2_restart(pos);

		const uint32_t n_draft = d2_.B - 1u;
		const uint32_t n_out   = std::min(max_drafts, n_draft);
		int rc = d2_draft_pass(anchor_token, pos, out_logits);
		if (rc != 0)
			return fail(rc, "DFlash2 draft pass failed on the device");
		for (uint32_t i = 0u; i < n_out; i++) {
			if (d2_.host_out_tok[i] < 0 || static_cast<uint32_t>(d2_.host_out_tok[i]) >= d2_.V) {
				if (out_logits)
					out_logits->clear();
				return fail(-ERANGE, "DFlash2 drafter produced non-finite logits");
			}
		}
		out_tokens.assign(d2_.host_out_tok.begin(), d2_.host_out_tok.begin() + n_out);
		if (out_logits)
			out_logits->resize(static_cast<size_t>(n_out) * d2_.V);
		return 0;
	}

	int rollback_dflash2_kv(size_t new_kv_len, std::string *err) override
	{
		if (!d2_.loaded)
			return 0;
		if (new_kv_len > d2_next_pos_) {
			if (err)
				*err = "cannot roll the DFlash2 context forward past its committed end";
			return -ERANGE;
		}
		if (new_kv_len <= d2_ring_lo_)
			d2_restart(new_kv_len);
		else
			d2_next_pos_ = new_kv_len;
		d2_stage_rows_ = 0u;
		return 0;
	}

	int reset_dflash2_state() override
	{
		d2_restart(0u);
		d2_stage_rows_ = 0u;
		return 0;
	}

	uint32_t dflash2_block_size() const override { return d2_.loaded ? d2_.B : 0u; }

	/* ------------------------------------------------------------------ */
	/* EAGLE-3 multi-layer feature-fusion drafter (slot 0)                */
	/* ------------------------------------------------------------------ */

	int load_eagle3_drafter(const std::string &dir, std::string *err) override
	{
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!hip_ || !stream_ || !sync_ev_)
			return fail(-ENODEV, std::string(spec_.tag) + ": backend is not initialized");
		if (int brc = bind_thread(); brc != 0)
			return brc;
		if (experts_only_ || layers_.empty())
			return fail(-EINVAL, "EAGLE-3 needs a backend that owns the target trunk layers");
		if (d2_.loaded)
			return fail(-EBUSY, "cannot load EAGLE-3 while a DFlash2 drafter is loaded");

		int rc = resolve_eagle3_kernels(err);
		if (rc != 0)
			return rc;

		Eagle3ModelStore store;
		std::string      sub_err;
		rc = store.open(dir, cfg_.n_layers, &sub_err);
		if (rc != 0)
			return fail(rc, "EAGLE-3 checkpoint '" + dir + "': " + sub_err);

		HipEagle3 fresh;
		rc = build_eagle3(store, fresh, &sub_err);
		if (rc != 0) {
			release_eagle3(fresh);
			return fail(rc, sub_err);
		}
		release_eagle3(e3_);
		e3_            = std::move(fresh);
		d2_tap_layers_ = e3_.cfg.target_layer_ids;
		d2_stage_rows_ = 0u;
		return 0;
	}

	int commit_eagle3_taps(const int32_t *accepted_tokens, uint32_t n_accepted_tokens) override
	{
		if (n_accepted_tokens > d2_stage_rows_)
			return -EINVAL;
		if (n_accepted_tokens == 0u) {
			d2_stage_rows_ = 0u;
			return 0;
		}
		if (!e3_.loaded)
			return -ENOTSUP;
		if (!accepted_tokens)
			return -EINVAL;
		if (!hip_ || !stream_ || !sync_ev_)
			return -ENODEV;
		if (int brc = bind_thread(); brc != 0)
			return brc;

		for (uint32_t i = 0u; i < n_accepted_tokens; i++) {
			if (accepted_tokens[i] < 0 || static_cast<uint32_t>(accepted_tokens[i]) >= e3_.V)
				return -EINVAL;
		}

		const uint32_t pos_base = d2_stage_pos_;
		if (static_cast<uint64_t>(pos_base) + n_accepted_tokens > std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		const bool     restart     = (static_cast<uint64_t>(pos_base) != e3_.next_pos);
		const uint32_t base_kv     = restart ? 0u : e3_.kv_len;
		const bool     had_seed    = e3_.has_seed_hidden;
		const bool     use_prev    = !restart && had_seed && pos_base > 0u;
		const uint64_t next_origin = restart ? static_cast<uint64_t>(pos_base) : e3_.origin;
		const uint32_t n_adv       = (use_prev ? 1u : 0u) + (n_accepted_tokens - 1u);
		if (static_cast<uint64_t>(base_kv) + n_adv > e3_.cfg.max_position_embeddings)
			return -ERANGE;

		if (n_adv > 0u) {
			const int cap_rc = ensure_eagle3_kv_cap(base_kv + n_adv);
			if (cap_rc != 0)
				return cap_rc;
		}

		const uint32_t H              = e3_.H;
		const size_t   row_floats     = static_cast<size_t>(e3_.n_taps) * cfg_.d_model;
		bool           backed_up_seed = false;
		bool           kv_clobbered   = false;
		int            rc             = 0;
		if (had_seed) {
			rc = memcpy_async(e3_.seed_bak, e3_.seed_hidden, static_cast<size_t>(H) * sizeof(float),
					  kHipMemcpyDeviceToDevice);
			if (rc == 0)
				backed_up_seed = true;
		}

		uint32_t cur_kv = base_kv;
		for (uint32_t off = 0u; rc == 0 && off < n_accepted_tokens; off += kEagle3IngestChunk) {
			const uint32_t cnt            = std::min(kEagle3IngestChunk, n_accepted_tokens - off);
			const uint32_t chunk_pos      = pos_base + off;
			const bool     chunk_use_prev = (off == 0u) ? use_prev : true;
			const uint32_t chunk_adv      = (chunk_use_prev ? 1u : 0u) + (cnt - 1u);

			void *taps = ptr_add_bytes(d2_stage_buf_, static_cast<size_t>(off) * row_floats * sizeof(float));
			rc = launch_matmul_fp32(taps, cnt, e3_.fc, e3_.fc_b, e3_.ctx_fused);

			if (rc == 0 && chunk_adv > 0u) {
				e3_.host_tok_ids.clear();
				e3_.host_tok_ids.reserve(chunk_adv);
				if (chunk_use_prev)
					e3_.host_tok_ids.push_back(accepted_tokens[off]);
				for (uint32_t i = 0u; i + 1u < cnt; i++)
					e3_.host_tok_ids.push_back(accepted_tokens[off + i + 1u]);

				rc = memcpy_async(e3_.tok_ids, e3_.host_tok_ids.data(),
						  static_cast<size_t>(chunk_adv) * sizeof(int32_t),
						  kHipMemcpyHostToDevice);
				if (rc == 0) {
					rc = quant_registry_.launch_embed(quant_launch_ctx(),
									  e3_.own_embed ? e3_.embed : token_embd_,
									  e3_.tok_ids, e3_.ctx_emb, chunk_adv, H, -1);
				}
				if (rc == 0 && chunk_use_prev) {
					rc = memcpy_async(e3_.ctx_hid, e3_.seed_hidden,
							  static_cast<size_t>(H) * sizeof(float),
							  kHipMemcpyDeviceToDevice);
					if (rc == 0 && cnt > 1u) {
						rc = memcpy_async(ptr_add_bytes(e3_.ctx_hid,
										static_cast<size_t>(H) * sizeof(float)),
								  e3_.ctx_fused,
								  static_cast<size_t>(cnt - 1u) * H * sizeof(float),
								  kHipMemcpyDeviceToDevice);
					}
				}
				if (rc == 0) {
					void          *hid_src    = chunk_use_prev ? e3_.ctx_hid : e3_.ctx_fused;
					const uint32_t adv_pos    = chunk_use_prev ? (chunk_pos - 1u) : chunk_pos;
					bool           kv_written = false;
					rc = e3_forward_steps(e3_.ctx_emb, hid_src, chunk_adv, adv_pos, cur_kv, nullptr,
							      &kv_written);
					if (restart && e3_.kv_len > 0u && kv_written)
						kv_clobbered = true;
				}
				if (rc == 0)
					cur_kv += chunk_adv;
			}
			if (rc == 0) {
				void *last_fused = ptr_add_bytes(
					e3_.ctx_fused, static_cast<size_t>(cnt - 1u) * H * sizeof(float));
				rc = memcpy_async(e3_.seed_hidden, last_fused,
						  static_cast<size_t>(H) * sizeof(float), kHipMemcpyDeviceToDevice);
			}
		}

		const int src = sync();
		if (rc != 0 || src != 0) {
			if (kv_clobbered) {
				e3_.kv_len          = 0u;
				e3_.has_seed_hidden = false;
				e3_.origin          = 0u;
				e3_.next_pos        = 0u;
			} else if (backed_up_seed) {
				(void)memcpy_async(e3_.seed_hidden, e3_.seed_bak,
						   static_cast<size_t>(H) * sizeof(float),
						   kHipMemcpyDeviceToDevice);
				(void)sync();
			}
			return (rc != 0) ? rc : src;
		}
		e3_.kv_len          = cur_kv;
		e3_.has_seed_hidden = true;
		e3_.origin          = next_origin;
		e3_.next_pos        = static_cast<uint64_t>(pos_base) + n_accepted_tokens;
		d2_stage_rows_      = 0u;
		return 0;
	}

	int run_eagle3_draft_chain(int32_t anchor_token,
				   uint32_t pos,
				   uint32_t n_steps,
				   std::vector<int32_t> &out_tokens,
				   std::vector<float> *out_logits,
				   std::string *err) override
	{
		out_tokens.clear();
		if (out_logits)
			out_logits->clear();
		auto fail = [&](int rc, const char *msg) {
			if (err)
				*err = msg;
			return rc;
		};
		if (!e3_.loaded)
			return fail(-ENOTSUP, "no EAGLE-3 drafter is loaded");
		if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= e3_.V)
			return fail(-EINVAL, "anchor_token out of range for EAGLE-3 vocab_size");
		if (n_steps == 0u)
			return 0;
		if (pos == 0u)
			return fail(-EINVAL, "EAGLE-3 draft_chain requires pos >= 1");
		if (!e3_.has_seed_hidden)
			return fail(-EINVAL, "EAGLE-3 has no committed target hidden state to seed draft_chain");
		if (static_cast<uint64_t>(pos) != e3_.next_pos) {
			e3_.kv_len          = 0u;
			e3_.has_seed_hidden = false;
			e3_.origin          = pos;
			e3_.next_pos        = pos;
			return fail(-EINVAL, "EAGLE-3 draft position does not match committed tap context");
		}
		if (static_cast<uint64_t>(pos) + n_steps > std::numeric_limits<uint32_t>::max())
			return fail(-EINVAL, "EAGLE-3 draft position exceeds 32-bit range");
		if (static_cast<uint64_t>(e3_.kv_len) + n_steps > e3_.cfg.max_position_embeddings)
			return fail(-ERANGE, "EAGLE-3 draft chain exceeds max_position_embeddings");
		if (!hip_ || !stream_ || !sync_ev_)
			return fail(-ENODEV, "HIP backend is not initialized");
		if (int brc = bind_thread(); brc != 0)
			return brc;

		int rc = ensure_eagle3_kv_cap(e3_.kv_len + n_steps);
		if (rc != 0)
			return fail(rc, "EAGLE-3: failed to grow KV cache for draft chain");
		rc = ensure_eagle3_draft_cap(n_steps);
		if (rc != 0)
			return fail(rc, "EAGLE-3: failed to grow draft step scratch");

		rc = e3_enqueue_draft_chain(anchor_token, pos, n_steps, out_logits);
		const int src = sync(); /* single sync at the end of the chained draft steps */
		if (rc != 0 || src != 0)
			return fail((rc != 0) ? rc : src, "EAGLE-3 draft chain failed on the device");

		for (uint32_t i = 0u; i < n_steps; i++) {
			if (e3_.host_out_tok[i] < 0 || static_cast<uint32_t>(e3_.host_out_tok[i]) >= e3_.V) {
				if (out_logits)
					out_logits->clear();
				return fail(-ERANGE, "EAGLE-3 drafter produced non-finite or out-of-range logits");
			}
		}

		out_tokens = e3_.host_out_tok;
		if (out_logits) {
			if (e3_.host_d2t.empty()) {
				*out_logits = e3_.host_logits_dv;
			} else {
				const uint32_t DV = e3_.DV;
				const uint32_t V  = e3_.V;
				out_logits->assign(static_cast<size_t>(n_steps) * V,
						   -std::numeric_limits<float>::infinity());
				for (uint32_t s = 0u; s < n_steps; s++) {
					const float *src_row = e3_.host_logits_dv.data() + static_cast<size_t>(s) * DV;
					float       *dst_row = out_logits->data() + static_cast<size_t>(s) * V;
					for (uint32_t i = 0u; i < DV; i++)
						dst_row[e3_.host_d2t[i]] = src_row[i];
				}
			}
		}
		return 0;
	}

	int rollback_eagle3_kv(size_t new_kv_len, std::string *err) override
	{
		d2_stage_rows_ = 0u;
		if (!e3_.loaded)
			return 0;
		if (new_kv_len > e3_.kv_len) {
			if (err)
				*err = "cannot roll EAGLE-3 KV cache forward past kv_len";
			return -ERANGE;
		}
		if (new_kv_len == 0u) {
			e3_.kv_len          = 0u;
			e3_.has_seed_hidden = false;
			e3_.origin          = 0u;
			e3_.next_pos        = 0u;
		} else if (new_kv_len < e3_.kv_len) {
			e3_.kv_len          = static_cast<uint32_t>(new_kv_len);
			e3_.has_seed_hidden = false;
			e3_.next_pos        = e3_.origin + new_kv_len;
		}
		return 0;
	}

	int reset_eagle3_state() override
	{
		d2_stage_rows_ = 0u;
		if (e3_.loaded) {
			e3_.kv_len          = 0u;
			e3_.has_seed_hidden = false;
			e3_.origin          = 0u;
			e3_.next_pos        = 0u;
		}
		return 0;
	}

	bool has_eagle3_drafter() const override { return e3_.loaded; }

	/* ------------------------------------------------------------------ */
	/* Runtime LoRA adapter lifecycle                                     */
	/* ------------------------------------------------------------------ */

	int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                      std::string *err = nullptr) override
	{
		if (!hip_ || !stream_ || !sync_ev_) {
			if (err)
				*err = std::string(spec_.tag) + ": backend is not initialized";
			return -ENODEV;
		}
		int rc = bind_thread();
		if (rc != 0)
			return rc;
		rc = resolve_lora_kernels(err);
		if (rc != 0)
			return rc;
		if (layers_.empty() && !has_head_ && !has_embed_) {
			if (err)
				*err = std::string(spec_.tag) + ": no model loaded";
			return -EINVAL;
		}

		HipLoraAdapter loaded;
		loaded.targets.reserve(adapter.tensors.size());
		struct AdapterGuard {
			HipBackend *self;
			HipLoraAdapter &a;
			bool committed = false;
			~AdapterGuard()
			{
				if (!committed)
					self->release_lora_adapter(a);
			}
		} guard{this, loaded};

		auto upload_target = [&](LoraSlotKey base_key, uint32_t in_dim, uint32_t out_dim,
		                         uint32_t out_offset, uint32_t rank, float base_scale,
		                         const uint16_t *a_ptr, size_t a_count,
		                         const uint16_t *b_ptr, size_t b_count,
		                         const std::string &canon_name) -> int {
			HipLoraTarget ht{};
			ht.base_key = base_key;
			ht.in_dim = in_dim;
			ht.out_dim = out_dim;
			ht.out_offset = out_offset;
			ht.rank = rank;
			ht.base_scale = base_scale;
			int up_rc = upload_raw_dev_rc(a_ptr, a_count * sizeof(uint16_t), ht.a_dev);
			if (up_rc != 0) {
				if (err) {
					*err = "failed to upload LoRA A matrix for '" + canon_name +
					       "'";
				}
				return up_rc;
			}
			up_rc = upload_raw_dev_rc(b_ptr, b_count * sizeof(uint16_t), ht.b_dev);
			if (up_rc != 0) {
				free_dev(ht.a_dev);
				if (err) {
					*err = "failed to upload LoRA B matrix for '" + canon_name +
					       "'";
				}
				return up_rc;
			}
			loaded.targets.push_back(ht);
			return 0;
		};

		for (const LoraTensor &t : adapter.tensors) {
			if (t.key.target == LoraTarget::LmHead) {
				if (!has_head_ || !lm_head_.valid())
					continue;
			} else {
				if (experts_only_ || t.key.layer_idx < 0 ||
				    static_cast<uint32_t>(t.key.layer_idx) < layer_start_ ||
				    static_cast<uint32_t>(t.key.layer_idx) >= layer_end_) {
					continue;
				}
			}

			const HipLayerWeights *layer_w = nullptr;
			bool fused_qkv = false;
			bool fused_gu = false;
			if (t.key.layer_idx >= 0) {
				layer_w = &layers_[static_cast<size_t>(t.key.layer_idx) -
				                   layer_start_];
				fused_qkv = layer_w->attn_qkv_full.valid();
				fused_gu = layer_w->ffn_gate_up.valid();
			}
			ResolvedLoraTarget resolved{};
			if (!resolve_lora_target_for_model(t, cfg_, fused_qkv, fused_gu, resolved,
			                                   err))
				return -EINVAL;

			/* Bidirectional encoders (ModernBERT) split fused Wqkv at upload into attn_q/k/v. */
			if (t.key.target == LoraTarget::AttnQkv && layer_w &&
			    cfg_.layer_kind(static_cast<uint32_t>(t.key.layer_idx)) ==
			            LayerKind::FullAttention &&
			    !layer_w->attn_qkv_full.valid() && layer_w->attn_q.valid() &&
			    layer_w->attn_k.valid() && layer_w->attn_v.valid()) {
				if (t.rank == 0u || t.in_dim == 0u || t.out_dim == 0u ||
				    t.a_f16.size() != static_cast<size_t>(t.rank) * t.in_dim ||
				    t.b_f16.size() != static_cast<size_t>(t.out_dim) * t.rank) {
					if (err) {
						*err = "LoRA payload size mismatch for '" +
						       t.canonical_name + "'";
					}
					return -EINVAL;
				}
				const uint64_t split_out =
					static_cast<uint64_t>(layer_w->attn_q.R) +
					layer_w->attn_k.R + layer_w->attn_v.R;
				if (layer_w->attn_q.K != t.in_dim ||
				    layer_w->attn_k.K != t.in_dim ||
				    layer_w->attn_v.K != t.in_dim || t.out_dim != split_out) {
					if (err) {
						*err = "LoRA shape mismatch for split Wqkv '" +
						       t.canonical_name +
						       "' (adapter in=" + std::to_string(t.in_dim) +
						       " out=" + std::to_string(t.out_dim) +
						       ", base in=" +
						       std::to_string(layer_w->attn_q.K) +
						       " out=" + std::to_string(split_out) + ")";
					}
					return -EINVAL;
				}
				if (!std::isfinite(t.base_scale)) {
					if (err) {
						*err = "LoRA base_scale is not finite for '" +
						       t.canonical_name + "'";
					}
					return -EINVAL;
				}
				const LoraTarget split_targets[3] = {
					LoraTarget::AttnQ,
					LoraTarget::AttnK,
					LoraTarget::AttnV,
				};
				const HipWeight *const split_weights[3] = {
					&layer_w->attn_q,
					&layer_w->attn_k,
					&layer_w->attn_v,
				};
				size_t row_off = 0u;
				for (int si = 0; si < 3; si++) {
					const uint32_t out_d = split_weights[si]->R;
					const size_t b_elems = static_cast<size_t>(out_d) * t.rank;
					rc = upload_target(
						LoraSlotKey{t.key.layer_idx, split_targets[si]},
						t.in_dim, out_d, 0u, t.rank, t.base_scale,
						t.a_f16.data(), t.a_f16.size(),
						t.b_f16.data() + row_off * t.rank, b_elems,
						t.canonical_name);
					if (rc != 0)
						return rc;
					row_off += out_d;
				}
				continue;
			}

			const HipWeight *base = find_loaded_base_weight(resolved.base_key);
			if (!base || !base->valid()) {
				if (err) {
					*err = "LoRA target '" + t.canonical_name +
					       "' does not match a loaded projection on HIP "
					       "backend";
				}
				return -EINVAL;
			}
			if (t.rank == 0u || t.in_dim == 0u || resolved.out_dim == 0u ||
			    t.a_f16.size() != static_cast<size_t>(t.rank) * t.in_dim ||
			    t.b_f16.size() != static_cast<size_t>(resolved.out_dim) * t.rank) {
				if (err) {
					*err = "LoRA payload size mismatch for '" +
					       t.canonical_name + "'";
				}
				return -EINVAL;
			}
			if (base->K != t.in_dim ||
			    static_cast<uint64_t>(resolved.out_offset) + resolved.out_dim >
			            base->R) {
				if (err) {
					*err = "LoRA shape mismatch for '" + t.canonical_name +
					       "' (adapter in=" + std::to_string(t.in_dim) +
					       " out=" + std::to_string(t.out_dim) +
					       " off=" + std::to_string(resolved.out_offset) +
					       ", base in=" + std::to_string(base->K) +
					       " out=" + std::to_string(base->R) + ")";
				}
				return -EINVAL;
			}
			if (!std::isfinite(t.base_scale)) {
				if (err)
					*err = "LoRA base_scale is not finite for '" +
					       t.canonical_name + "'";
				return -EINVAL;
			}

			rc = upload_target(resolved.base_key, t.in_dim, resolved.out_dim,
			                   resolved.out_offset, t.rank, t.base_scale,
			                   t.a_f16.data(), t.a_f16.size(), t.b_f16.data(),
			                   t.b_f16.size(), t.canonical_name);
			if (rc != 0)
				return rc;
		}

		/* Pre-allocate scratch for the prospective active rank before mutating state. */
		uint32_t prospective_max_rank = 0u;
		for (const ActiveLoraBinding &b : active_lora_bindings_) {
			if (b.scale == 0.0f)
				continue;
			const std::vector<HipLoraTarget> *targets = nullptr;
			if (b.adapter_id == adapter_id) {
				targets = &loaded.targets;
			} else {
				auto ait = lora_adapters_.find(b.adapter_id);
				if (ait != lora_adapters_.end())
					targets = &ait->second.targets;
			}
			if (!targets)
				continue;
			for (const HipLoraTarget &lt : *targets) {
				if (lt.base_scale * b.scale != 0.0f &&
				    lt.rank > prospective_max_rank) {
					prospective_max_rank = lt.rank;
				}
			}
		}
		if (prospective_max_rank > 0u) {
			const size_t need_bytes =
				lora_tmp_bytes_for_rank(prospective_max_rank, scratch_tokens_);
			rc = ensure_lora_tmp_buf(need_bytes);
			if (rc != 0) {
				if (err)
					*err = "failed to allocate LoRA scratch buffer";
				return rc;
			}
		}

		invalidate_graphs();
		auto it = lora_adapters_.find(adapter_id);
		if (it != lora_adapters_.end()) {
			(void)sync();
			release_lora_adapter(it->second);
			it->second = std::move(loaded);
		} else {
			lora_adapters_[adapter_id] = std::move(loaded);
		}
		guard.committed = true;
		rebuild_active_lora_map();
		return 0;
	}

	void unload_lora_adapter(uint32_t adapter_id) override
	{
		auto it = lora_adapters_.find(adapter_id);
		const bool had_adapter = (it != lora_adapters_.end());
		const size_t prev_bindings = active_lora_bindings_.size();
		active_lora_bindings_.erase(
			std::remove_if(active_lora_bindings_.begin(), active_lora_bindings_.end(),
		                       [adapter_id](const ActiveLoraBinding &b) {
					       return b.adapter_id == adapter_id;
				       }),
			active_lora_bindings_.end());
		if (!had_adapter && active_lora_bindings_.size() == prev_bindings)
			return;
		if (hip_)
			(void)bind_thread();
		invalidate_graphs();
		if (hip_ && stream_ && sync_ev_)
			(void)sync();
		if (had_adapter) {
			release_lora_adapter(it->second);
			lora_adapters_.erase(it);
		}
		rebuild_active_lora_map();
	}

	int set_active_loras(const ActiveLoraBinding *bindings, size_t count) override
	{
		if (count > 0u && !bindings)
			return -EINVAL;
		std::vector<ActiveLoraBinding> next;
		next.reserve(count);
		for (size_t i = 0u; i < count; i++) {
			if (!std::isfinite(bindings[i].scale))
				return -EINVAL;
			if (lora_adapters_.find(bindings[i].adapter_id) == lora_adapters_.end())
				return -ENOENT;
			next.push_back(bindings[i]);
		}
		bool unchanged = (next.size() == active_lora_bindings_.size());
		for (size_t i = 0u; unchanged && i < next.size(); i++) {
			if (next[i].adapter_id != active_lora_bindings_[i].adapter_id ||
			    next[i].scale != active_lora_bindings_[i].scale) {
				unchanged = false;
			}
		}
		if (unchanged)
			return 0;

		const int bind_rc = bind_thread();
		if (bind_rc != 0)
			return bind_rc;
		std::vector<ActiveLoraBinding> prev = std::move(active_lora_bindings_);
		active_lora_bindings_ = std::move(next);
		rebuild_active_lora_map();
		if (max_active_lora_rank_ > 0u) {
			const int rc = ensure_lora_tmp_for_scratch();
			if (rc != 0) {
				active_lora_bindings_ = std::move(prev);
				rebuild_active_lora_map();
				return rc;
			}
		}
		invalidate_graphs();
		return 0;
	}

private:
	/* ------------------------------------------------------------------ */
	/* DFlash2 drafter internals                                          */
	/* ------------------------------------------------------------------ */

	/* The rings hold the absolute positions [d2_ring_lo_, d2_next_pos_); restarting empties them at `at`. */
	void d2_restart(uint64_t at)
	{
		d2_ring_lo_  = at;
		d2_next_pos_ = at;
	}

	void *drafter_alloc(std::vector<void *> &allocs, size_t bytes)
	{
		void *p = alloc_dev(bytes);
		if (p)
			allocs.push_back(p);
		return p;
	}

	/* Optional F32 tensor: an empty source leaves the pointer null. */
	int drafter_upload_f32(std::vector<void *> &allocs,
			       const std::vector<float> &v,
			       size_t expected,
			       void *&out)
	{
		out = nullptr;
		if (v.empty())
			return 0;
		if (v.size() != expected)
			return -EINVAL;
		void *p  = nullptr;
		int   rc = upload_raw_dev_rc(v.data(), v.size() * sizeof(float), p);
		if (rc != 0)
			return rc;
		allocs.push_back(p);
		out = p;
		return 0;
	}

	/* [rows, cols] row-major F32 host matrix -> F16 device buffer, converted and streamed in bounded chunks. */
	int drafter_upload_f16_buf(std::vector<void *> &allocs,
				   const float *src,
				   size_t rows,
				   size_t cols,
				   void *&out_buf)
	{
		out_buf = nullptr;
		if (!src || rows == 0u || cols == 0u)
			return -EINVAL;
		const size_t row_bytes = cols * sizeof(uint16_t);
		void        *buf       = drafter_alloc(allocs, row_bytes * rows);
		if (!buf)
			return -ENOMEM;
		constexpr size_t kChunkBytes   = 64u << 20;
		const size_t     rows_per_pass = std::max<size_t>(1u, kChunkBytes / row_bytes);
		std::vector<uint16_t> tmp(std::min(rows_per_pass, rows) * cols);
		for (size_t r0 = 0u; r0 < rows; r0 += rows_per_pass) {
			const size_t nr = std::min(rows_per_pass, rows - r0);
			const float *s  = src + r0 * cols;
			for (size_t i = 0u; i < nr * cols; i++)
				tmp[i] = f32_to_f16(s[i]);
			int rc = memcpy_async(ptr_add_bytes(buf, r0 * row_bytes), tmp.data(), nr * row_bytes,
					      kHipMemcpyHostToDevice);
			if (rc == 0)
				rc = sync();
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}
		out_buf = buf;
		return 0;
	}

	/* Dense F16 HipWeight of a [R, K] row-major host matrix (R output rows of K inputs). */
	int drafter_upload_f16_matrix(std::vector<void *> &allocs,
				      const std::vector<float> &w,
				      uint32_t K,
				      uint32_t R,
				      HipWeight &out)
	{
		if (K == 0u || R == 0u || w.size() != static_cast<size_t>(K) * R)
			return -EINVAL;
		void *buf = nullptr;
		int   rc  = drafter_upload_f16_buf(allocs, w.data(), R, K, buf);
		if (rc != 0)
			return rc;
		HipWeight hw{};
		hw.type             = GgmlType::F16;
		hw.n_planes         = 1u;
		hw.K                = K;
		hw.R                = R;
		hw.plane_dtypes[0]  = PlaneDtype::RawBlock;
		hw.plane_layouts[0] = PlaneLayout::RowMajor;
		hw.row_bytes[0]     = static_cast<uint32_t>(static_cast<size_t>(K) * sizeof(uint16_t));
		hw.plane_bytes[0]   = static_cast<size_t>(R) * hw.row_bytes[0];
		hw.bufs[0]          = buf;
		out                 = hw;
		return 0;
	}

	int drafter_build_head(std::vector<void *> &allocs,
			       const std::vector<float> &lm_head,
			       uint32_t V,
			       uint32_t H,
			       HipWeight &out_head,
			       void *&out_codes2,
			       void *&out_scales2,
			       bool &out_head_2b)
	{
		const bool want_2b = head_screen_mode_ != HeadScreenMode::Off && fn_head_screen_draft_2b_ &&
				     (H % kHeadScreenGroupSize) == 0u &&
				     (head_screen_mode_ == HeadScreenMode::On || V >= kHeadScreenMinVocab);
		if (want_2b) {
			HeadScreenData hs;
			if (build_head_screen_draft2b_f32(lm_head.data(), lm_head.size(), V, H, hs) == 0 &&
			    hs.valid_draft2b()) {
				int rc = upload_raw_dev_rc(hs.codes2.data(), hs.codes2.size() * sizeof(uint32_t),
							   out_codes2);
				if (rc != 0)
					return rc;
				allocs.push_back(out_codes2);
				rc = upload_raw_dev_rc(hs.scales2.data(), hs.scales2.size() * sizeof(uint16_t),
						       out_scales2);
				if (rc != 0)
					return rc;
				allocs.push_back(out_scales2);
				out_head_2b = true;
				return 0;
			}
		}
		return drafter_upload_f16_matrix(allocs, lm_head, H, V, out_head);
	}

	void *d2_alloc(HipDflash2 &m, size_t bytes) { return drafter_alloc(m.allocs, bytes); }
	int d2_upload_f32(HipDflash2 &m, const std::vector<float> &v, size_t expected, void *&out)
	{
		return drafter_upload_f32(m.allocs, v, expected, out);
	}
	int d2_upload_f16_buf(HipDflash2 &m, const float *src, size_t rows, size_t cols, void *&out_buf)
	{
		return drafter_upload_f16_buf(m.allocs, src, rows, cols, out_buf);
	}
	int d2_upload_f16_matrix(HipDflash2 &m, const std::vector<float> &w, uint32_t K, uint32_t R, HipWeight &out)
	{
		return drafter_upload_f16_matrix(m.allocs, w, K, R, out);
	}

	/* Frees everything one drafter owns and resets it to the empty state. */
	void release_dflash2(HipDflash2 &m)
	{
		if (!m.allocs.empty() && hip_)
			(void)sync(); /* queued kernels may still read what is about to go */
		for (void *&p : m.allocs)
			free_dev(p);
		m = HipDflash2{};
	}

	void clear_dflash2()
	{
		release_dflash2(d2_);
		free_dev(d2_stage_buf_);
		d2_stage_cap_bytes_ = 0u;
		d2_stage_rows_      = 0u;
		d2_stage_pos_       = 0u;
		d2_tap_layers_.clear();
		d2_restart(0u);
	}

	/*
	 * Validates the checkpoint against the loaded target and the kernel limits, then uploads it. Allocation is
	 * all-or-nothing from the caller's view: every buffer lands in m.allocs, so a failure anywhere is rolled
	 * back by release_dflash2(m).
	 */
	int build_dflash2(const DFlash2ModelStore &store, HipDflash2 &m, std::string *err)
	{
		const DFlash2Config  &c = store.config();
		const DFlash2Weights &w = store.weights();
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};

		const uint32_t V      = cfg_.vocab_size;
		const uint32_t H      = c.hidden_size;
		const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
		if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u || c.num_attn_heads == 0u ||
		    c.num_kv_heads == 0u || (c.num_attn_heads % c.num_kv_heads) != 0u || c.head_dim == 0u ||
		    (c.head_dim & 1u) != 0u || c.head_dim > kDflash2MaxHeadDim || c.sliding_window == 0u ||
		    c.block_size < 2u || c.block_size > kDflash2MaxBlock || n_taps == 0u || c.mask_token_id < 0 ||
		    static_cast<uint32_t>(c.mask_token_id) >= V || !std::isfinite(c.rms_eps) || c.rms_eps <= 0.0f ||
		    !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f)
			return fail(-EINVAL, "DFlash2 config is invalid or outside the HIP drafter limits");
		if (static_cast<uint64_t>(c.sliding_window) + c.block_size > kDflash2MaxKeys) {
			return fail(-ENOTSUP, "DFlash2 sliding_window + block_size exceeds the HIP attention limit (" +
						      std::to_string(kDflash2MaxKeys) + ")");
		}
		if (w.target_hidden_size != cfg_.d_model) {
			return fail(-EINVAL, "DFlash2 target_hidden_size " + std::to_string(w.target_hidden_size) +
						     " != target d_model " + std::to_string(cfg_.d_model));
		}
		for (uint32_t id : c.target_layer_ids) {
			if (id < layer_start_ || id >= layer_end_) {
				return fail(-EINVAL, "DFlash2 target layer " + std::to_string(id) +
							     " is not an owned trunk layer [" + std::to_string(layer_start_) + ", " +
							     std::to_string(layer_end_) + ")");
			}
		}
		if (std::string why; d2_tap_layers_supported(c.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "DFlash2 target_layer_ids: " + why);
		if (c.vocab_size != 0u && c.vocab_size != V) {
			return fail(-EINVAL, "DFlash2 vocab_size " + std::to_string(c.vocab_size) + " != target vocab_size " +
						     std::to_string(V));
		}
		const uint64_t q_dim64  = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
		const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
		const uint64_t fc_in64  = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
		const uint64_t lim      = std::numeric_limits<uint32_t>::max();
		if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim || static_cast<uint64_t>(V) * H > lim * 8ull)
			return fail(-EINVAL, "DFlash2 dimensions overflow 32-bit kernel indexing");
		if (w.layers.size() != c.num_hidden_layers)
			return fail(-EINVAL, "DFlash2 layer count does not match its weights");

		/* DFlashGroupedConv, present on a sublayer when it ships a base kernel + kernel projection pair. */
		bool any_conv = false;
		for (const DFlash2LayerWeights &lw : w.layers) {
			if (lw.attn_conv_kernel_proj_w.empty() != lw.attn_conv_base_kernel.empty() ||
			    lw.mlp_conv_kernel_proj_w.empty() != lw.mlp_conv_base_kernel.empty())
				return fail(-EINVAL, "DFlash2 conv base_kernel and kernel_projection must come as a pair");
			any_conv = any_conv || !lw.attn_conv_kernel_proj_w.empty() || !lw.mlp_conv_kernel_proj_w.empty();
		}
		uint32_t conv_rows = 0u;
		if (any_conv) {
			const uint64_t rows64 = 2ull * c.conv_kernel_size * c.conv_groups();
			if (c.conv_kernel_size == 0u || c.conv_kernel_size > c.block_size || c.conv_group_size == 0u ||
			    rows64 > lim) {
				return fail(-EINVAL, "DFlash2 conv_kernel_size / conv_group_size is invalid or outside the HIP "
						     "drafter limits");
			}
			conv_rows = static_cast<uint32_t>(rows64);
		}

		uint32_t sel_vocab = 0u;
		if (w.has_selector) {
			const size_t cb = w.selector.predecessor_codebook.size();
			if (c.selector_rank == 0u || c.selector_top_k == 0u || c.selector_top_k > kDflash2MaxTopK ||
			    cb == 0u || cb != w.selector.successor_codebook.size() || (cb % c.selector_rank) != 0u ||
			    w.selector.hidden_projection_w.size() != static_cast<size_t>(c.selector_rank) * H)
				return fail(-EINVAL, "DFlash2 selector is invalid or outside the HIP drafter limits");
			sel_vocab = static_cast<uint32_t>(cb / c.selector_rank);
			if (sel_vocab < V)
				return fail(-EINVAL, "DFlash2 selector codebook is smaller than the vocabulary");
		}

		/* A sidecar checkpoint without its own tables drafts through the target's embedding and lm_head. */
		const bool same_width = (H == cfg_.d_model);
		const bool own_embed  = !w.embed_tokens_w.empty();
		const bool own_head   = !w.lm_head_w.empty();
		if (!own_embed && !(has_embed_ && same_width && token_embd_.valid() && token_embd_.K == H))
			return fail(-EINVAL, "DFlash2 checkpoint has no embed_tokens and no target embedding of its width");
		if (!own_head && !(has_head_ && same_width && lm_head_.valid() && lm_head_.K == H && lm_head_.R == V))
			return fail(-EINVAL, "DFlash2 checkpoint has no lm_head and no target lm_head of its width");
		if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
		    (own_head && w.lm_head_w.size() != static_cast<size_t>(V) * H))
			return fail(-EINVAL, "DFlash2 embed_tokens / lm_head size does not match vocab_size * hidden_size");

		m.cfg                    = c;
		m.cfg.target_hidden_size = w.target_hidden_size;
		m.cfg.vocab_size         = V;
		m.H                      = H;
		m.I                      = c.intermediate_size;
		m.n_head                 = c.num_attn_heads;
		m.n_kv                   = c.num_kv_heads;
		m.head_dim               = c.head_dim;
		m.q_dim                  = static_cast<uint32_t>(q_dim64);
		m.kv_dim                 = static_cast<uint32_t>(kv_dim64);
		m.B                      = c.block_size;
		m.V                      = V;
		m.kv_cap                 = c.sliding_window + std::max<uint32_t>(c.block_size, 32u);
		m.n_taps                 = n_taps;
		m.ks                     = any_conv ? c.conv_kernel_size : 0u;
		m.group_size             = c.conv_group_size;
		m.has_selector           = w.has_selector;
		m.R                      = w.has_selector ? c.selector_rank : 0u;
		m.topk                   = w.has_selector ? std::min<uint32_t>(c.selector_top_k, V) : 1u;
		m.own_embed              = own_embed;
		m.own_head               = own_head;

		int rc = d2_upload_f16_matrix(m, w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
		if (rc == 0)
			rc = d2_upload_f32(m, w.fc_b, H, m.fc_b);
		if (rc == 0)
			rc = d2_upload_f32(m, w.hidden_norm_w, H, m.hidden_norm_w);
		if (rc == 0)
			rc = d2_upload_f32(m, w.norm_w, H, m.norm_w);
		if (rc != 0)
			return fail(rc, "DFlash2: uploading the fc / norm weights failed");

		const size_t ring_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
		m.layers.resize(c.num_hidden_layers);
		for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
			const DFlash2LayerWeights &lw = w.layers[l];
			HipDflash2Layer           &dl = m.layers[l];
			rc = d2_upload_f32(m, lw.input_layernorm_w, H, dl.input_ln_w);
			if (rc == 0)
				rc = d2_upload_f32(m, lw.post_attention_layernorm_w, H, dl.post_ln_w);
			if (rc == 0)
				rc = d2_upload_f16_matrix(m, lw.q_proj_w, H, m.q_dim, dl.q_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(m, lw.k_proj_w, H, m.kv_dim, dl.k_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(m, lw.v_proj_w, H, m.kv_dim, dl.v_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(m, lw.o_proj_w, m.q_dim, H, dl.o_proj);
			if (rc == 0)
				rc = d2_upload_f32(m, lw.q_bias, m.q_dim, dl.q_bias);
			if (rc == 0)
				rc = d2_upload_f32(m, lw.k_bias, m.kv_dim, dl.k_bias);
			if (rc == 0)
				rc = d2_upload_f32(m, lw.v_bias, m.kv_dim, dl.v_bias);
			if (rc == 0)
				rc = d2_upload_f32(m, lw.o_bias, H, dl.o_bias);
			if (rc == 0)
				rc = d2_upload_f32(m, lw.q_norm_w, m.head_dim, dl.q_norm_w);
			if (rc == 0)
				rc = d2_upload_f32(m, lw.k_norm_w, m.head_dim, dl.k_norm_w);
			if (rc == 0 && !lw.attn_conv_kernel_proj_w.empty()) {
				rc = d2_upload_f16_matrix(m, lw.attn_conv_kernel_proj_w, H, conv_rows, dl.attn_conv_proj);
				if (rc == 0)
					rc = d2_upload_f32(m, lw.attn_conv_base_kernel,
							   static_cast<size_t>(2u) * c.conv_kernel_size * H, dl.attn_conv_base);
			}
			if (rc == 0 && !lw.mlp_conv_kernel_proj_w.empty()) {
				rc = d2_upload_f16_matrix(m, lw.mlp_conv_kernel_proj_w, H, conv_rows, dl.mlp_conv_proj);
				if (rc == 0)
					rc = d2_upload_f32(m, lw.mlp_conv_base_kernel,
							   static_cast<size_t>(2u) * c.conv_kernel_size * H, dl.mlp_conv_base);
			}
			if (rc == 0)
				rc = d2_upload_f16_matrix(m, lw.gate_proj_w, H, m.I, dl.gate_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(m, lw.up_proj_w, H, m.I, dl.up_proj);
			if (rc == 0)
				rc = d2_upload_f16_matrix(m, lw.down_proj_w, m.I, H, dl.down_proj);
			if (rc == 0) {
				dl.ring_k = d2_alloc(m, ring_bytes);
				dl.ring_v = d2_alloc(m, ring_bytes);
				if (!dl.ring_k || !dl.ring_v)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "DFlash2: uploading the layer weights failed (device memory?)");

		if (w.has_selector) {
			rc = d2_upload_f16_matrix(m, w.selector.hidden_projection_w, H, m.R, m.sel_proj);
			if (rc == 0)
				rc = d2_upload_f16_buf(m, w.selector.predecessor_codebook.data(), sel_vocab, m.R, m.pred_cb);
			if (rc == 0)
				rc = d2_upload_f16_buf(m, w.selector.successor_codebook.data(), sel_vocab, m.R, m.succ_cb);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading the selector failed");
		}
		if (own_embed) {
			rc = d2_upload_f16_matrix(m, w.embed_tokens_w, H, V, m.embed);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading embed_tokens failed");
		}
		if (own_head) {
			rc = build_dflash2_head(w.lm_head_w, V, H, m);
			if (rc != 0)
				return fail(rc, "DFlash2: uploading lm_head failed");
		}

		const size_t B  = m.B;
		const size_t nd = static_cast<size_t>(m.B) - 1u;
		struct Scratch {
			void  **slot;
			size_t  bytes;
		};
		const size_t fsz = sizeof(float);
		const Scratch scratch[] = {
			{&m.x,          B * H * fsz},
			{&m.xn,         B * H * fsz},
			{&m.xc,         B * H * fsz},
			{&m.proj,       B * H * fsz},
			{&m.conv,       B * H * fsz},
			{&m.out_h,      B * H * fsz},
			{&m.q,          B * m.q_dim * fsz},
			{&m.attn,       B * m.q_dim * fsz},
			{&m.k,          B * m.kv_dim * fsz},
			{&m.v,          B * m.kv_dim * fsz},
			{&m.craw,       B * std::max<size_t>(conv_rows, 1u) * fsz},
			{&m.gate,       B * m.I * fsz},
			{&m.up,         B * m.I * fsz},
			{&m.logits,     nd * V * fsz},
			{&m.proj_h,     nd * std::max<size_t>(m.R, 1u) * fsz},
			{&m.topk_ids,   nd * m.topk * sizeof(int32_t)},
			{&m.topk_unary, nd * m.topk * fsz},
			{&m.out_tok,    B * sizeof(int32_t)},
			{&m.tok_ids,    B * sizeof(int32_t)},
			{&m.ctx_raw,    static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
			{&m.ctx_proj,   static_cast<size_t>(kDflash2IngestChunk) * H * fsz},
			{&m.ctx_k,      static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
			{&m.ctx_v,      static_cast<size_t>(kDflash2IngestChunk) * m.kv_dim * fsz},
		};
		for (const Scratch &s : scratch) {
			*s.slot = d2_alloc(m, s.bytes);
			if (!*s.slot)
				return fail(-ENOMEM, "DFlash2: out of device memory for the drafter scratch");
		}
		m.loaded = true;
		return 0;
	}

	/*
	 * The drafter's own lm_head: scored through the 2-bit draft plane (a quarter of the 8-bit lm_head's DRAM
	 * traffic) when head screening is allowed and the width fits, else a dense F16 matrix.
	 */
	int build_dflash2_head(const std::vector<float> &lm_head, uint32_t V, uint32_t H, HipDflash2 &m)
	{
		return drafter_build_head(m.allocs, lm_head, V, H, m.head, m.head_codes2, m.head_scales2, m.head_2b);
	}

	/* Tap staging holds the [n_tokens, n_taps * d_model] rows of the last captured call. */
	int ensure_dflash2_stage(uint32_t rows)
	{
		const size_t need = static_cast<size_t>(rows) * d2_tap_layers_.size() * cfg_.d_model * sizeof(float);
		if (d2_stage_buf_ && need <= d2_stage_cap_bytes_)
			return 0;
		int rc = sync(); /* queued ingest kernels may still read the old rows */
		if (rc != 0)
			return rc;
		free_dev(d2_stage_buf_);
		d2_stage_cap_bytes_ = 0u;
		d2_stage_buf_       = alloc_dev(need);
		if (!d2_stage_buf_)
			return -ENOMEM;
		d2_stage_cap_bytes_ = need;
		return 0;
	}

	/*
	 * Whether every layer of `ids` (all inside [layer_start_, layer_end_)) can be tapped on this target. A plain
	 * trunk taps the residual after layer L. An mHC Qwen4Exp trunk taps the hc_attn readout at the entry of layer
	 * L + 1, so that layer must be owned; other mHC variants (GLM-5) have no tap definition.
	 */
	int d2_tap_layers_supported(const std::vector<uint32_t> &ids, std::string *why = nullptr) const
	{
		if (cfg_.is_glm5() || cfg_.has_altup() ||
		    (cfg_.has_mhc() && cfg_.mhc_variant != MhcVariant::Qwen4Exp)) {
			if (why)
				*why = "DFlash2 taps are only defined for plain trunks and the "
				       "Qwen4Exp mHC variant, not AltUp";
			return -ENOTSUP;
		}
		if (!cfg_.has_mhc())
			return 0;
		for (uint32_t id : ids) {
			if (id + 1u >= layer_end_ || !layers_[id + 1u - layer_start_].hc_attn.valid) {
				if (why)
					*why = "an mHC DFlash2 tap L reads the hc_attn readout at the entry of layer L + 1, which this "
					       "backend does not own for L = " + std::to_string(id);
				return -ENOTSUP;
			}
		}
		return 0;
	}

	/*
	 * Decides whether this run_layer_range_slot() call is tapped: slot 0 only, and only when it spans every tap
	 * layer (otherwise a row could not be completed). An mHC tap is read at the entry of the next layer, which
	 * therefore has to run in this call too.
	 */
	int d2_tap_begin(uint32_t layer_start,
			 uint32_t layer_end,
			 uint32_t slot_id,
			 uint32_t pos,
			 uint32_t n_tokens,
			 bool &capture)
	{
		capture        = false;
		d2_stage_rows_ = 0u;
		if (d2_tap_layers_.empty() || slot_id != 0u)
			return 0;
		const uint32_t tap_reach = cfg_.has_mhc() ? 1u : 0u;
		for (uint32_t id : d2_tap_layers_) {
			if (id < layer_start || id + tap_reach >= layer_end)
				return 0;
		}
		int rc = ensure_dflash2_stage(n_tokens);
		if (rc != 0)
			return rc;
		d2_stage_pos_ = pos;
		capture       = true;
		return 0;
	}

	/* Copies the d_model-wide [n_tokens, d_model] rows of `src` into every tap column block of tap layer `tap_layer`. */
	int d2_capture_rows(const void *src, uint32_t n_tokens, uint32_t tap_layer) const
	{
		const uint32_t d      = cfg_.d_model;
		const uint32_t n_taps = static_cast<uint32_t>(d2_tap_layers_.size());
		for (uint32_t k = 0u; k < n_taps; k++) {
			if (d2_tap_layers_[k] != tap_layer)
				continue;
			const uint32_t row_stride = n_taps * d;
			const uint32_t col_offset = k * d;
			const uint32_t total      = n_tokens * d;
			int rc = launch(fn_d2_capture_tap_, (total + 255u) / 256u, 1u, 256u, 0u,
					src, d2_stage_buf_, n_tokens, d, row_stride, col_offset);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* Plain trunk: tap L is the residual stream after layer L. */
	int d2_capture_taps(uint32_t layer, uint32_t n_tokens) const
	{
		return d2_capture_rows(hidden_buf_, n_tokens, layer);
	}

	/*
	 * mHC trunk: tap L is the hc_attn readout (`mixed_out`, [n_tokens, d_model]) at the entry of layer L + 1, so the
	 * attention-stage pre-mix x_norm_buf_ of `layer` feeds the taps listening to layer - 1.
	 */
	int d2_capture_mixed_taps(uint32_t layer, uint32_t n_tokens) const
	{
		if (layer == 0u)
			return 0;
		return d2_capture_rows(x_norm_buf_, n_tokens, layer - 1u);
	}

	/* In-place per-head RMSNorm (when norm_w is set) + NeoX RoPE of n_rows rows at positions pos0 + row. */
	int drafter_head_norm_rope(void *x,
				   void *norm_w,
				   uint32_t n_rows,
				   uint32_t n_heads,
				   uint32_t head_dim,
				   float rms_eps,
				   uint32_t pos0,
				   float rope_theta) const
	{
		return launch(fn_d2_head_norm_rope_, n_heads, n_rows, 128u, 0u,
			      x, norm_w, n_heads, head_dim, rms_eps, pos0, rope_theta);
	}

	int d2_head_norm_rope(void *x, void *norm_w, uint32_t n_rows, uint32_t n_heads, uint32_t pos0) const
	{
		return drafter_head_norm_rope(x, norm_w, n_rows, n_heads, d2_.head_dim,
					      d2_.cfg.rms_eps, pos0, d2_.cfg.rope_theta);
	}

	/*
	 * Projects staged tap rows [row0, row0 + count) into the rings: the rows continue the committed context at
	 * absolute position abs_first. Everything is queued on the stream; nothing waits.
	 */
	int d2_ingest(uint32_t row0, uint32_t count, uint64_t abs_first)
	{
		const HipDflash2 &m          = d2_;
		const size_t      row_floats = static_cast<size_t>(m.n_taps) * cfg_.d_model;
		for (uint32_t off = 0u; off < count; off += kDflash2IngestChunk) {
			const uint32_t cnt   = std::min(kDflash2IngestChunk, count - off);
			const uint32_t first = static_cast<uint32_t>(abs_first + off);
			void *taps = ptr_add_bytes(d2_stage_buf_, (static_cast<size_t>(row0) + off) * row_floats * sizeof(float));
			/* Raw target residuals can exceed the FP16 range: fc takes them through the FP32 scalar kernels. */
			int rc = launch_matmul_fp32(taps, cnt, m.fc, m.fc_b, m.ctx_raw);
			if (rc == 0)
				rc = launch_rmsnorm(m.ctx_raw, 0u, m.hidden_norm_w, m.ctx_proj, cnt, m.H, m.cfg.rms_eps);
			for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
				const HipDflash2Layer &dl = m.layers[l];
				rc = launch_matmul(m.ctx_proj, cnt, dl.k_proj, dl.k_bias, m.ctx_k);
				if (rc == 0)
					rc = launch_matmul(m.ctx_proj, cnt, dl.v_proj, dl.v_bias, m.ctx_v);
				if (rc == 0)
					rc = d2_head_norm_rope(m.ctx_k, dl.k_norm_w, cnt, m.n_kv, first);
				if (rc == 0) {
					const uint32_t total = cnt * m.kv_dim;
					rc = launch(fn_d2_ring_store_, (total + 255u) / 256u, 1u, 256u, 0u,
						    m.ctx_k, m.ctx_v, dl.ring_k, dl.ring_v, cnt, m.kv_dim, first, m.kv_cap);
				}
			}
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/*
	 * One side of the draft block's DFlashGroupedConv: m.craw holds the kernel deltas of both sides (the kernel
	 * projection of the sublayer input); `rows` [B, H] is filtered with `side` of them and the base kernel into `out`.
	 */
	int d2_conv_side(void *rows, void *base, uint32_t side, void *out) const
	{
		const HipDflash2 &m = d2_;
		return launch(fn_d2_causal_conv_, (m.H + 255u) / 256u, m.B, 256u, 0u,
			      rows, m.craw, base, out, m.H, m.group_size, m.ks, side);
	}

	/* Enqueues the whole draft pass and the D2H copies of its results; the caller synchronizes. */
	int d2_enqueue_draft(int32_t anchor_token, uint32_t pos, std::vector<float> *logits_out)
	{
		HipDflash2    &m   = d2_;
		const uint32_t B   = m.B;
		const uint32_t H   = m.H;
		const uint32_t nd  = B - 1u;
		const uint32_t V   = m.V;
		const uint32_t sw  = m.cfg.sliding_window;
		const float    eps = m.cfg.rms_eps;
		/* Attended context: the newest sliding_window ring rows, never older than the committed context. */
		const uint64_t win_lo    = std::max<uint64_t>(d2_ring_lo_, (pos > sw) ? (pos - sw) : 0u);
		const uint32_t win_start = static_cast<uint32_t>(win_lo);
		const uint32_t win_len   = pos - win_start;

		m.host_tok_ids.assign(B, m.cfg.mask_token_id);
		m.host_tok_ids[0] = anchor_token;
		int rc = memcpy_async(m.tok_ids, m.host_tok_ids.data(), static_cast<size_t>(B) * sizeof(int32_t),
				      kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		rc = quant_registry_.launch_embed(quant_launch_ctx(), m.own_embed ? m.embed : token_embd_, m.tok_ids,
						  m.x, B, H, -1);
		const uint32_t is_causal = m.cfg.is_causal ? 1u : 0u;
		for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
			const HipDflash2Layer &dl = m.layers[l];
			/* Attention: the conv filters the normalized input (side 0) ahead of Q / K / V and the output (side 1). */
			rc = launch_rmsnorm(m.x, 0u, dl.input_ln_w, m.xn, B, H, eps);
			void *attn_in = m.xn;
			if (rc == 0 && dl.attn_conv_proj.valid()) {
				rc = launch_matmul(m.xn, B, dl.attn_conv_proj, nullptr, m.craw);
				if (rc == 0)
					rc = d2_conv_side(m.xn, dl.attn_conv_base, 0u, m.xc);
				attn_in = m.xc;
			}
			if (rc == 0)
				rc = launch_matmul(attn_in, B, dl.q_proj, dl.q_bias, m.q);
			if (rc == 0)
				rc = launch_matmul(attn_in, B, dl.k_proj, dl.k_bias, m.k);
			if (rc == 0)
				rc = launch_matmul(attn_in, B, dl.v_proj, dl.v_bias, m.v);
			if (rc == 0)
				rc = d2_head_norm_rope(m.q, dl.q_norm_w, B, m.n_head, pos);
			if (rc == 0)
				rc = d2_head_norm_rope(m.k, dl.k_norm_w, B, m.n_kv, pos);
			if (rc == 0) {
				const uint32_t attn_lds_bytes = (win_len + B) * static_cast<uint32_t>(sizeof(float));
				rc = launch(fn_d2_attn_, m.n_head, B, 256u, attn_lds_bytes, m.q, m.k, m.v, dl.ring_k, dl.ring_v,
					    m.attn, B, m.n_head, m.n_kv, m.head_dim, win_start, win_len, m.kv_cap, sw, is_causal);
			}
			if (rc == 0)
				rc = launch_matmul(m.attn, B, dl.o_proj, dl.o_bias, m.proj);
			void *delta = m.proj;
			if (rc == 0 && dl.attn_conv_proj.valid()) {
				rc = d2_conv_side(m.proj, dl.attn_conv_base, 1u, m.conv);
				delta = m.conv;
			}
			if (rc == 0)
				rc = launch_add_residual(m.x, delta, B * H);

			/* MLP between the two sides of its own conv. */
			if (rc == 0)
				rc = launch_rmsnorm(m.x, 0u, dl.post_ln_w, m.xn, B, H, eps);
			void *mlp_in = m.xn;
			if (rc == 0 && dl.mlp_conv_proj.valid()) {
				rc = launch_matmul(m.xn, B, dl.mlp_conv_proj, nullptr, m.craw);
				if (rc == 0)
					rc = d2_conv_side(m.xn, dl.mlp_conv_base, 0u, m.xc);
				mlp_in = m.xc;
			}
			if (rc == 0)
				rc = launch_matmul(mlp_in, B, dl.gate_proj, nullptr, m.gate);
			if (rc == 0)
				rc = launch_matmul(mlp_in, B, dl.up_proj, nullptr, m.up);
			if (rc == 0)
				rc = launch(fn_swiglu_, (B * m.I + 255u) / 256u, 1u, 256u, 0u, m.gate, m.up, m.gate, B * m.I);
			if (rc == 0)
				rc = launch_matmul(m.gate, B, dl.down_proj, nullptr, m.proj);
			delta = m.proj;
			if (rc == 0 && dl.mlp_conv_proj.valid()) {
				rc = d2_conv_side(m.proj, dl.mlp_conv_base, 1u, m.conv);
				delta = m.conv;
			}
			if (rc == 0)
				rc = launch_add_residual(m.x, delta, B * H);
		}
		if (rc == 0)
			rc = launch_rmsnorm(m.x, 0u, m.norm_w, m.out_h, B, H, eps);

		/* Logits of the B - 1 mask rows (row 0 is the anchor). */
		void *draft_rows = ptr_add_bytes(m.out_h, static_cast<size_t>(H) * sizeof(float));
		if (rc == 0 && m.head_2b) {
			rc = launch(fn_head_screen_draft_2b_, (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows, nd, 128u, 0u,
				    draft_rows, m.head_codes2, m.head_scales2, m.logits, V, H);
		} else if (rc == 0) {
			rc = launch_matmul(draft_rows, nd, m.own_head ? m.head : lm_head_, nullptr, m.logits);
		}
		if (rc == 0 && m.has_selector)
			rc = launch_matmul(draft_rows, nd, m.sel_proj, nullptr, m.proj_h);
		if (rc == 0)
			rc = launch(fn_d2_topk_, nd, 1u, 256u, 0u, m.logits, m.topk_ids, m.topk_unary, m.out_tok, V, m.topk);
		if (rc == 0 && m.has_selector)
			rc = launch(fn_d2_greedy_, 1u, 1u, 256u, 0u, m.topk_ids, m.topk_unary, m.proj_h, m.pred_cb,
				    m.succ_cb, m.out_tok, anchor_token, nd, m.topk, m.R);

		if (rc == 0) {
			m.host_out_tok.assign(nd, 0);
			rc = memcpy_async(m.host_out_tok.data(), m.out_tok, static_cast<size_t>(nd) * sizeof(int32_t),
					  kHipMemcpyDeviceToHost);
		}
		if (rc == 0 && logits_out) {
			logits_out->assign(static_cast<size_t>(nd) * V, 0.0f);
			rc = memcpy_async(logits_out->data(), m.logits, logits_out->size() * sizeof(float),
					  kHipMemcpyDeviceToHost);
		}
		return rc;
	}

	int d2_draft_pass(int32_t anchor_token, uint32_t pos, std::vector<float> *logits_out)
	{
		int rc = d2_enqueue_draft(anchor_token, pos, logits_out);
		const int src = sync(); /* an error mid-queue still leaves the stream drained */
		return (rc != 0) ? rc : src;
	}

	/* Bidirectional encoder / embedding-stage kernels (encoder_ops.hip), required like every other core kernel. */
	int resolve_encoder_kernels()
	{
		static const KernelSpec kEncSpecs[] = {
			{"layernorm_rows_f32", &HipBackend::fn_enc_layernorm_},
			{"layernorm_heads_2d_f32", &HipBackend::fn_enc_layernorm_heads_2d_},
			{"gelu_rows_f32", &HipBackend::fn_enc_gelu_},
			{"geglu_mul_rows_f32", &HipBackend::fn_enc_geglu_},
			{"add_pos_type_embed_f32", &HipBackend::fn_enc_pos_type_},
			{"bidir_gqa_attention_f32", &HipBackend::fn_enc_attn_},
		};
		for (const auto &spec : kEncSpecs) {
			const int rc = get_kernel(spec.name, this->*(spec.slot));
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* Mamba-2 / ShortConv hybrid kernels (mamba2_ops.hip), required like every other core kernel. */
	int resolve_hybrid_kernels()
	{
		static const KernelSpec kHybridSpecs[] = {
			{"mamba2_conv1d_silu_f32", &HipBackend::fn_m2_conv_},
			{"mamba2_decode_ssm_f32", &HipBackend::fn_m2_ssm_f32_},
			{"mamba2_decode_ssm_bf16", &HipBackend::fn_m2_ssm_bf16_},
			{"mamba2_prefill_ssd_chunk_f32", &HipBackend::fn_m2_ssd_f32_},
			{"mamba2_prefill_ssd_chunk_bf16", &HipBackend::fn_m2_ssd_bf16_},
			{"mamba2_gated_rmsnorm_f32", &HipBackend::fn_m2_gated_norm_},
			{"shortconv_fused_f32", &HipBackend::fn_sc_fused_},
			{"relu2_f32", &HipBackend::fn_relu2_},
			{"residual_add_scaled_f32", &HipBackend::fn_add_scaled_},
		};
		for (const auto &spec : kHybridSpecs) {
			const int rc = get_kernel(spec.name, this->*(spec.slot));
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* The DFlash2 drafter kernels are optional: an HSACO without them only loses the DFlash2 drafter. */
	void resolve_dflash2_kernels()
	{
		static const KernelSpec kD2Specs[] = {
			{"dflash2_capture_tap",      &HipBackend::fn_d2_capture_tap_},
			{"dflash2_head_norm_rope",   &HipBackend::fn_d2_head_norm_rope_},
			{"dflash2_ring_store",       &HipBackend::fn_d2_ring_store_},
			{"dflash2_causal_conv",      &HipBackend::fn_d2_causal_conv_},
			{"dflash2_sw_gqa_attn",      &HipBackend::fn_d2_attn_},
			{"dflash2_selector_topk",    &HipBackend::fn_d2_topk_},
			{"dflash2_selector_greedy",  &HipBackend::fn_d2_greedy_},
		};
		d2_kernels_ready_ = true;
		for (const auto &spec : kD2Specs) {
			hipFunction_t &fn = this->*(spec.slot);
			if (hip_->hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess || !fn) {
				for (const auto &cleared : kD2Specs)
					this->*(cleared.slot) = nullptr;
				d2_kernels_ready_ = false;
				return;
			}
		}
	}

	/* ------------------------------------------------------------------ */
	/* EAGLE-3 drafter internals                                          */
	/* ------------------------------------------------------------------ */

	int resolve_eagle3_kernels(std::string *err)
	{
		if (fn_e3_concat_norm_ && fn_e3_kv_append_ && fn_e3_causal_gqa_ && fn_e3_argmax_d2t_ &&
		    fn_d2_capture_tap_ && fn_d2_head_norm_rope_)
			return 0;
		if (!hip_ || !module_) {
			if (err)
				*err = std::string(spec_.tag) + ": HIP module is not loaded";
			return -ENOTSUP;
		}
		hipFunction_t tap_fn  = fn_d2_capture_tap_;
		hipFunction_t rope_fn = fn_d2_head_norm_rope_;
		if (!tap_fn &&
		    (hip_->hipModuleGetFunction(&tap_fn, module_, "dflash2_capture_tap") != kHipSuccess || !tap_fn)) {
			if (err) {
				*err = std::string(spec_.tag) +
				       ": code object lacks 'dflash2_capture_tap' (rebuild r9700_ops.hsaco)";
			}
			return -ENOTSUP;
		}
		if (!rope_fn &&
		    (hip_->hipModuleGetFunction(&rope_fn, module_, "dflash2_head_norm_rope") != kHipSuccess ||
		     !rope_fn)) {
			if (err) {
				*err = std::string(spec_.tag) +
				       ": code object lacks 'dflash2_head_norm_rope' (rebuild r9700_ops.hsaco)";
			}
			return -ENOTSUP;
		}
		hipFunction_t fn_cat = nullptr, fn_kv = nullptr, fn_gqa = nullptr, fn_arg = nullptr;
		const struct {
			const char    *name;
			hipFunction_t *out;
		} kE3Specs[] = {
			{"eagle3_concat_norm", &fn_cat},
			{"eagle3_kv_append",   &fn_kv},
			{"eagle3_causal_gqa",  &fn_gqa},
			{"eagle3_argmax_d2t",  &fn_arg},
		};
		for (const auto &s : kE3Specs) {
			if (hip_->hipModuleGetFunction(s.out, module_, s.name) != kHipSuccess || !*s.out) {
				if (err) {
					*err = std::string(spec_.tag) + ": code object lacks '" + s.name +
					       "' (rebuild r9700_ops.hsaco)";
				}
				return -ENOTSUP;
			}
		}
		fn_d2_capture_tap_    = tap_fn;
		fn_d2_head_norm_rope_ = rope_fn;
		fn_e3_concat_norm_    = fn_cat;
		fn_e3_kv_append_      = fn_kv;
		fn_e3_causal_gqa_     = fn_gqa;
		fn_e3_argmax_d2t_     = fn_arg;
		return 0;
	}

	void release_eagle3(HipEagle3 &m)
	{
		if (!m.allocs.empty() && hip_)
			(void)sync(); /* queued kernels may still read what is about to go */
		for (void *&p : m.allocs)
			free_dev(p);
		m = HipEagle3{};
	}

	void clear_eagle3()
	{
		release_eagle3(e3_);
		if (!d2_.loaded) {
			free_dev(d2_stage_buf_);
			d2_stage_cap_bytes_ = 0u;
			d2_stage_rows_      = 0u;
			d2_stage_pos_       = 0u;
			d2_tap_layers_.clear();
		}
	}

	void e3_replace_alloc(HipEagle3 &m, void *old_ptr, void *new_ptr)
	{
		for (void *&p : m.allocs) {
			if (p == old_ptr) {
				p = new_ptr;
				free_dev(old_ptr);
				return;
			}
		}
		m.allocs.push_back(new_ptr);
		free_dev(old_ptr);
	}

	int ensure_eagle3_kv_cap(uint32_t need_len)
	{
		if (need_len <= e3_.kv_cap)
			return 0;
		if (need_len > e3_.cfg.max_position_embeddings)
			return -ERANGE;
		uint32_t new_cap = std::max<uint32_t>(256u, e3_.kv_cap);
		while (new_cap < need_len) {
			if (new_cap > e3_.cfg.max_position_embeddings / 2u) {
				new_cap = e3_.cfg.max_position_embeddings;
				break;
			}
			new_cap *= 2u;
		}
		new_cap = std::min(new_cap, e3_.cfg.max_position_embeddings);
		if (new_cap < need_len)
			return -ERANGE;

		const size_t new_bytes = static_cast<size_t>(new_cap) * e3_.kv_dim * sizeof(float);
		const size_t L         = e3_.layers.size();
		std::vector<void *> new_k(L, nullptr);
		std::vector<void *> new_v(L, nullptr);
		auto free_tmp = [&]() {
			for (size_t l = 0u; l < L; l++) {
				free_dev(new_k[l]);
				free_dev(new_v[l]);
			}
		};
		for (size_t l = 0u; l < L; l++) {
			new_k[l] = alloc_dev(new_bytes);
			new_v[l] = alloc_dev(new_bytes);
			if (!new_k[l] || !new_v[l]) {
				free_tmp();
				return -ENOMEM;
			}
		}
		int rc = 0;
		if (e3_.kv_len > 0u) {
			const size_t copy_bytes = static_cast<size_t>(e3_.kv_len) * e3_.kv_dim * sizeof(float);
			for (size_t l = 0u; rc == 0 && l < L; l++) {
				rc = memcpy_async(new_k[l], e3_.layers[l].k_cache, copy_bytes,
						  kHipMemcpyDeviceToDevice);
				if (rc == 0) {
					rc = memcpy_async(new_v[l], e3_.layers[l].v_cache, copy_bytes,
							  kHipMemcpyDeviceToDevice);
				}
			}
		}
		if (rc == 0)
			rc = sync();
		if (rc != 0) {
			(void)sync();
			free_tmp();
			return rc;
		}
		for (size_t l = 0u; l < L; l++) {
			e3_replace_alloc(e3_, e3_.layers[l].k_cache, new_k[l]);
			e3_replace_alloc(e3_, e3_.layers[l].v_cache, new_v[l]);
			e3_.layers[l].k_cache = new_k[l];
			e3_.layers[l].v_cache = new_v[l];
		}
		e3_.kv_cap = new_cap;
		return 0;
	}

	int ensure_eagle3_draft_cap(uint32_t need_steps)
	{
		if (need_steps <= e3_.draft_cap)
			return 0;
		uint32_t new_cap = std::max<uint32_t>(kEagle3DefaultDraftSteps, e3_.draft_cap);
		while (new_cap < need_steps) {
			if (new_cap > std::numeric_limits<uint32_t>::max() / 2u) {
				new_cap = need_steps;
				break;
			}
			new_cap *= 2u;
		}
		void *new_out_tok = alloc_dev(static_cast<size_t>(new_cap) * sizeof(int32_t));
		void *new_logits  = alloc_dev(static_cast<size_t>(new_cap) * e3_.DV * sizeof(float));
		if (!new_out_tok || !new_logits) {
			free_dev(new_out_tok);
			free_dev(new_logits);
			return -ENOMEM;
		}
		int rc = sync();
		if (rc != 0) {
			free_dev(new_out_tok);
			free_dev(new_logits);
			return rc;
		}
		e3_replace_alloc(e3_, e3_.out_tok, new_out_tok);
		e3_replace_alloc(e3_, e3_.logits_steps, new_logits);
		e3_.out_tok      = new_out_tok;
		e3_.logits_steps = new_logits;
		e3_.draft_cap    = new_cap;
		return 0;
	}

	int build_eagle3(const Eagle3ModelStore &store, HipEagle3 &m, std::string *err)
	{
		const Eagle3Config  &c = store.config();
		const Eagle3Weights &w = store.weights();
		auto fail = [&](int rc, const std::string &msg) {
			if (err)
				*err = msg;
			return rc;
		};

		const uint32_t V      = cfg_.vocab_size;
		const uint32_t H      = c.hidden_size;
		const uint32_t DV     = (c.draft_vocab_size > 0u) ? c.draft_vocab_size : V;
		const uint32_t n_taps = static_cast<uint32_t>(c.target_layer_ids.size());
		if (V == 0u || H == 0u || c.intermediate_size == 0u || c.num_hidden_layers == 0u ||
		    c.num_attn_heads == 0u || c.num_kv_heads == 0u || (c.num_attn_heads % c.num_kv_heads) != 0u ||
		    c.head_dim == 0u || (c.head_dim & 1u) != 0u || c.head_dim > kEagle3MaxHeadDim ||
		    n_taps == 0u || c.max_position_embeddings == 0u || !std::isfinite(c.rms_eps) ||
		    c.rms_eps <= 0.0f || !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0f) {
			return fail(-EINVAL, "EAGLE-3 config is invalid or outside the HIP drafter limits");
		}
		if (!c.rope_neox)
			return fail(-ENOTSUP, "EAGLE-3 HIP drafter requires NeoX RoPE");
		if (c.vocab_size != 0u && c.vocab_size != V) {
			return fail(-EINVAL, "EAGLE-3 vocab_size " + std::to_string(c.vocab_size) +
						     " != target vocab_size " + std::to_string(V));
		}
		if (DV == 0u || DV > V)
			return fail(-EINVAL, "EAGLE-3 draft_vocab_size out of range");
		if (w.target_hidden_size != cfg_.d_model) {
			return fail(-EINVAL, "EAGLE-3 target_hidden_size " + std::to_string(w.target_hidden_size) +
						     " != target d_model " + std::to_string(cfg_.d_model));
		}
		if (c.target_layer_ids.size() != w.n_taps)
			return fail(-EINVAL, "EAGLE-3 target_layer_ids count does not match fc.weight tap count");
		for (uint32_t id : c.target_layer_ids) {
			if (id < layer_start_ || id >= layer_end_) {
				return fail(-EINVAL, "EAGLE-3 target layer " + std::to_string(id) +
							     " is not an owned trunk layer [" +
							     std::to_string(layer_start_) + ", " +
							     std::to_string(layer_end_) + ")");
			}
		}
		if (std::string why; d2_tap_layers_supported(c.target_layer_ids, &why) != 0)
			return fail(-ENOTSUP, "EAGLE-3 target_layer_ids: " + why);

		const uint64_t q_dim64  = static_cast<uint64_t>(c.num_attn_heads) * c.head_dim;
		const uint64_t kv_dim64 = static_cast<uint64_t>(c.num_kv_heads) * c.head_dim;
		const uint64_t fc_in64  = static_cast<uint64_t>(n_taps) * w.target_hidden_size;
		const uint64_t lim      = std::numeric_limits<uint32_t>::max();
		if (q_dim64 > lim || kv_dim64 > lim || fc_in64 > lim || static_cast<uint64_t>(V) * H > lim * 8ull ||
		    static_cast<uint64_t>(DV) * H > lim * 8ull) {
			return fail(-EINVAL, "EAGLE-3 dimensions overflow 32-bit kernel indexing");
		}
		if (w.layers.size() != c.num_hidden_layers || w.fc_w.empty() || w.norm_w.empty())
			return fail(-EINVAL, "incomplete EAGLE-3 weights");

		if (DV < V && w.d2t_target_ids.size() != DV)
			return fail(-EINVAL, "compressed EAGLE-3 draft_vocab_size requires d2t mapping table");
		if (!w.d2t_target_ids.empty()) {
			if (w.d2t_target_ids.size() != DV)
				return fail(-EINVAL, "EAGLE-3 d2t table length != draft_vocab_size");
			for (int32_t tid : w.d2t_target_ids) {
				if (tid < 0 || static_cast<uint32_t>(tid) >= V)
					return fail(-EINVAL, "EAGLE-3 d2t target token ID out of vocab bounds");
			}
		}

		const bool same_width = (H == cfg_.d_model);
		const bool own_embed  = !w.embed_tokens_w.empty();
		const bool own_head   = !w.lm_head_w.empty();
		if (!own_embed && !(has_embed_ && same_width && token_embd_.valid() && token_embd_.K == H))
			return fail(-EINVAL, "EAGLE-3 checkpoint has no embed_tokens and no target embedding of its width");
		if (!own_head) {
			if (DV != V)
				return fail(-EINVAL, "EAGLE-3 compressed draft_vocab_size requires its own lm_head.weight");
			if (!(has_head_ && same_width && lm_head_.valid() && lm_head_.K == H && lm_head_.R == V))
				return fail(-EINVAL, "EAGLE-3 checkpoint has no lm_head and no target lm_head of its width");
		}
		if ((own_embed && w.embed_tokens_w.size() != static_cast<size_t>(V) * H) ||
		    (own_head && w.lm_head_w.size() != static_cast<size_t>(DV) * H)) {
			return fail(-EINVAL, "EAGLE-3 embed_tokens / lm_head size mismatch");
		}

		for (uint32_t l = 0u; l < c.num_hidden_layers; l++) {
			const Eagle3LayerWeights &lw = w.layers[l];
			const bool valid_in =
				(l == 0u) ? (lw.attn_in_dim == 2u * H || lw.attn_in_dim == H) : (lw.attn_in_dim == H);
			if (!valid_in)
				return fail(-EINVAL, "EAGLE-3 invalid self_attn input width on layer " + std::to_string(l));
		}

		m.cfg                    = c;
		m.cfg.target_hidden_size = w.target_hidden_size;
		m.cfg.vocab_size         = V;
		m.cfg.draft_vocab_size   = DV;
		m.H                      = H;
		m.I                      = c.intermediate_size;
		m.n_head                 = c.num_attn_heads;
		m.n_kv                   = c.num_kv_heads;
		m.head_dim               = c.head_dim;
		m.q_dim                  = static_cast<uint32_t>(q_dim64);
		m.kv_dim                 = static_cast<uint32_t>(kv_dim64);
		m.V                      = V;
		m.DV                     = DV;
		m.n_taps                 = n_taps;
		m.kv_cap                 = std::min<uint32_t>(
			c.max_position_embeddings, std::max<uint32_t>(max_seq_len_, 256u));
		m.kv_len                 = 0u;
		m.draft_cap              = kEagle3DefaultDraftSteps;
		m.has_seed_hidden        = false;
		m.own_embed              = own_embed;
		m.own_head               = own_head;
		m.host_d2t               = w.d2t_target_ids;

		int rc = drafter_upload_f16_matrix(m.allocs, w.fc_w, static_cast<uint32_t>(fc_in64), H, m.fc);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, w.fc_b, H, m.fc_b);
		if (rc == 0)
			rc = drafter_upload_f32(m.allocs, w.norm_w, H, m.norm_w);
		if (rc == 0 && !w.d2t_target_ids.empty()) {
			rc = upload_raw_dev_rc(w.d2t_target_ids.data(),
					       w.d2t_target_ids.size() * sizeof(int32_t), m.d2t_dev);
			if (rc == 0)
				m.allocs.push_back(m.d2t_dev);
		}
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading fc / norm / d2t weights failed");

		const size_t kv_bytes = static_cast<size_t>(m.kv_cap) * m.kv_dim * sizeof(float);
		m.layers.resize(c.num_hidden_layers);
		for (uint32_t l = 0u; l < c.num_hidden_layers && rc == 0; l++) {
			const Eagle3LayerWeights &lw = w.layers[l];
			HipEagle3Layer           &el = m.layers[l];
			el.attn_in_dim = lw.attn_in_dim;
			rc = drafter_upload_f32(m.allocs, lw.input_layernorm_w, H, el.input_ln_w);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.hidden_norm_w, H, el.hidden_norm_w);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.post_attention_layernorm_w, H, el.post_ln_w);
			if (rc == 0)
				rc = drafter_upload_f16_matrix(m.allocs, lw.q_proj_w, lw.attn_in_dim, m.q_dim, el.q_proj);
			if (rc == 0)
				rc = drafter_upload_f16_matrix(m.allocs, lw.k_proj_w, lw.attn_in_dim, m.kv_dim, el.k_proj);
			if (rc == 0)
				rc = drafter_upload_f16_matrix(m.allocs, lw.v_proj_w, lw.attn_in_dim, m.kv_dim, el.v_proj);
			if (rc == 0)
				rc = drafter_upload_f16_matrix(m.allocs, lw.o_proj_w, m.q_dim, H, el.o_proj);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.q_bias, m.q_dim, el.q_bias);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.k_bias, m.kv_dim, el.k_bias);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.v_bias, m.kv_dim, el.v_bias);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.o_bias, H, el.o_bias);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.q_norm_w, m.head_dim, el.q_norm_w);
			if (rc == 0)
				rc = drafter_upload_f32(m.allocs, lw.k_norm_w, m.head_dim, el.k_norm_w);
			if (rc == 0)
				rc = drafter_upload_f16_matrix(m.allocs, lw.gate_proj_w, H, m.I, el.gate_proj);
			if (rc == 0)
				rc = drafter_upload_f16_matrix(m.allocs, lw.up_proj_w, H, m.I, el.up_proj);
			if (rc == 0)
				rc = drafter_upload_f16_matrix(m.allocs, lw.down_proj_w, m.I, H, el.down_proj);
			if (rc == 0) {
				el.k_cache = drafter_alloc(m.allocs, kv_bytes);
				el.v_cache = drafter_alloc(m.allocs, kv_bytes);
				if (!el.k_cache || !el.v_cache)
					rc = -ENOMEM;
			}
		}
		if (rc != 0)
			return fail(rc, "EAGLE-3: uploading layer weights failed (device memory?)");

		if (own_embed) {
			rc = drafter_upload_f16_matrix(m.allocs, w.embed_tokens_w, H, V, m.embed);
			if (rc != 0)
				return fail(rc, "EAGLE-3: uploading embed_tokens failed");
		}
		if (own_head) {
			rc = drafter_build_head(m.allocs, w.lm_head_w, DV, H, m.head, m.head_codes2, m.head_scales2,
						m.head_2b);
			if (rc != 0)
				return fail(rc, "EAGLE-3: uploading lm_head failed");
		}

		const size_t C   = kEagle3IngestChunk;
		const size_t fsz = sizeof(float);
		struct Scratch {
			void  **slot;
			size_t  bytes;
		};
		const Scratch scratch[] = {
			{&m.x,            C * H * fsz},
			{&m.xn,           C * H * fsz},
			{&m.cat_in,       C * 2u * H * fsz},
			{&m.q,            C * m.q_dim * fsz},
			{&m.k,            C * m.kv_dim * fsz},
			{&m.v,            C * m.kv_dim * fsz},
			{&m.attn,         C * m.q_dim * fsz},
			{&m.proj,         C * H * fsz},
			{&m.gate,         C * m.I * fsz},
			{&m.up,           C * m.I * fsz},
			{&m.ctx_fused,    C * H * fsz},
			{&m.ctx_emb,      C * H * fsz},
			{&m.ctx_hid,      C * H * fsz},
			{&m.seed_hidden,  H * fsz},
			{&m.seed_bak,     H * fsz},
			{&m.cur_tok,      sizeof(int32_t)},
			{&m.tok_ids,      C * sizeof(int32_t)},
			{&m.out_tok,      static_cast<size_t>(m.draft_cap) * sizeof(int32_t)},
			{&m.logits_steps, static_cast<size_t>(m.draft_cap) * DV * fsz},
		};
		for (const Scratch &s : scratch) {
			*s.slot = drafter_alloc(m.allocs, s.bytes);
			if (!*s.slot)
				return fail(-ENOMEM, "EAGLE-3: out of device memory for drafter scratch");
		}
		m.loaded = true;
		return 0;
	}

	int e3_forward_steps(void *emb_buf,
			     void *hid_buf,
			     uint32_t n_rows,
			     uint32_t pos_base,
			     uint32_t kv_start,
			     void *out_buf,
			     bool *kv_written = nullptr) const
	{
		if (kv_written)
			*kv_written = false;
		const HipEagle3 &m   = e3_;
		const uint32_t   H   = m.H;
		const uint32_t   I   = m.I;
		const float      eps = m.cfg.rms_eps;
		int              rc  = 0;
		if (hid_buf != m.x) {
			rc = memcpy_async(m.x, hid_buf, static_cast<size_t>(n_rows) * H * sizeof(float),
					  kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
		}
		for (size_t l = 0u; rc == 0 && l < m.layers.size(); l++) {
			const HipEagle3Layer &el      = m.layers[l];
			void                 *attn_in = nullptr;
			if (l == 0u && el.attn_in_dim == 2u * H) {
				rc = launch(fn_e3_concat_norm_, n_rows, 2u, 256u, 0u,
					    emb_buf, m.x, el.input_ln_w, el.hidden_norm_w, m.cat_in, n_rows, H, eps);
				attn_in = m.cat_in;
			} else {
				rc      = launch_rmsnorm(m.x, 0u, el.input_ln_w, m.xn, n_rows, H, eps);
				attn_in = m.xn;
			}
			if (rc == 0)
				rc = launch_matmul(attn_in, n_rows, el.q_proj, el.q_bias, m.q);
			if (rc == 0)
				rc = launch_matmul(attn_in, n_rows, el.k_proj, el.k_bias, m.k);
			if (rc == 0)
				rc = launch_matmul(attn_in, n_rows, el.v_proj, el.v_bias, m.v);
			if (rc == 0) {
				rc = drafter_head_norm_rope(m.q, el.q_norm_w, n_rows, m.n_head, m.head_dim,
							    eps, pos_base, m.cfg.rope_theta);
			}
			if (rc == 0) {
				rc = drafter_head_norm_rope(m.k, el.k_norm_w, n_rows, m.n_kv, m.head_dim,
							    eps, pos_base, m.cfg.rope_theta);
			}
			if (rc == 0) {
				const uint32_t kv_total = n_rows * m.kv_dim;
				rc = launch(fn_e3_kv_append_, (kv_total + 255u) / 256u, 1u, 256u, 0u,
					    m.k, m.v, el.k_cache, el.v_cache, n_rows, m.kv_dim, kv_start);
				if (rc == 0 && kv_written)
					*kv_written = true;
			}
			if (rc == 0) {
				rc = launch(fn_e3_causal_gqa_, m.n_head, n_rows, 256u, 0u,
					    m.q, el.k_cache, el.v_cache, m.attn,
					    n_rows, m.n_head, m.n_kv, m.head_dim, kv_start);
			}
			if (rc == 0)
				rc = launch_matmul(m.attn, n_rows, el.o_proj, el.o_bias, m.proj);
			if (rc == 0)
				rc = launch_add_residual(m.x, m.proj, n_rows * H);
			if (rc == 0)
				rc = launch_rmsnorm(m.x, 0u, el.post_ln_w, m.xn, n_rows, H, eps);
			if (rc == 0)
				rc = launch_matmul(m.xn, n_rows, el.gate_proj, nullptr, m.gate);
			if (rc == 0)
				rc = launch_matmul(m.xn, n_rows, el.up_proj, nullptr, m.up);
			if (rc == 0)
				rc = launch(fn_swiglu_, (n_rows * I + 255u) / 256u, 1u, 256u, 0u,
					    m.gate, m.up, m.gate, n_rows * I);
			if (rc == 0)
				rc = launch_matmul(m.gate, n_rows, el.down_proj, nullptr, m.proj);
			if (rc == 0)
				rc = launch_add_residual(m.x, m.proj, n_rows * H);
		}
		if (rc == 0 && out_buf != nullptr && out_buf != m.x) {
			rc = memcpy_async(out_buf, m.x, static_cast<size_t>(n_rows) * H * sizeof(float),
					  kHipMemcpyDeviceToDevice);
		}
		return rc;
	}

	int e3_enqueue_draft_chain(int32_t anchor_token,
				   uint32_t pos,
				   uint32_t n_steps,
				   std::vector<float> *logits_out)
	{
		HipEagle3     &m        = e3_;
		const uint32_t H        = m.H;
		const uint32_t DV       = m.DV;
		const float    eps      = m.cfg.rms_eps;
		const uint32_t saved_kv = m.kv_len;

		int rc = memcpy_async(m.cur_tok, &anchor_token, sizeof(int32_t), kHipMemcpyHostToDevice);
		if (rc == 0) {
			rc = memcpy_async(m.x, m.seed_hidden, static_cast<size_t>(H) * sizeof(float),
					  kHipMemcpyDeviceToDevice);
		}
		for (uint32_t s = 0u; rc == 0 && s < n_steps; s++) {
			rc = quant_registry_.launch_embed(quant_launch_ctx(), m.own_embed ? m.embed : token_embd_,
							  m.cur_tok, m.ctx_emb, 1u, H, -1);
			if (rc == 0)
				rc = e3_forward_steps(m.ctx_emb, m.x, 1u, (pos - 1u) + s, saved_kv + s, nullptr);
			if (rc == 0)
				rc = launch_rmsnorm(m.x, 0u, m.norm_w, m.xn, 1u, H, eps);

			void *step_logits = ptr_add_bytes(m.logits_steps, static_cast<size_t>(s) * DV * sizeof(float));
			if (rc == 0 && m.head_2b) {
				rc = launch(fn_head_screen_draft_2b_,
					    (DV + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows, 1u, 128u, 0u,
					    m.xn, m.head_codes2, m.head_scales2, step_logits, DV, H);
			} else if (rc == 0) {
				rc = launch_matmul(m.xn, 1u, m.own_head ? m.head : lm_head_, nullptr, step_logits);
			}
			if (rc == 0) {
				void *out_tok_s = ptr_add_bytes(m.out_tok, static_cast<size_t>(s) * sizeof(int32_t));
				rc = launch(fn_e3_argmax_d2t_, 1u, 1u, 256u, 0u,
					    step_logits, m.d2t_dev, out_tok_s, m.cur_tok, DV, m.V);
			}
		}
		if (rc == 0) {
			m.host_out_tok.assign(n_steps, 0);
			rc = memcpy_async(m.host_out_tok.data(), m.out_tok,
					  static_cast<size_t>(n_steps) * sizeof(int32_t), kHipMemcpyDeviceToHost);
		}
		if (rc == 0 && logits_out) {
			m.host_logits_dv.assign(static_cast<size_t>(n_steps) * DV, 0.0f);
			rc = memcpy_async(m.host_logits_dv.data(), m.logits_steps,
					  m.host_logits_dv.size() * sizeof(float), kHipMemcpyDeviceToHost);
		}
		return rc;
	}

	/*
	 * GLM-5.3 MTP block (embedded after the trunk or standalone on a [0, 0) slice): [RMSNorm(embed; enorm) | RMSNorm(h; hnorm)]
	 * -> eh_proj, then one plain-residual DSA + MoE block with its own latent and indexer caches (no hyper-connections) and
	 * shared_head.norm -> lm_head. The first draft's h is the trunk's head-normed [n_tokens][d_model] hidden (shared buffer);
	 * chained drafts feed the block output from before shared_head.norm.
	 */
	int run_mtp_step_glm5(const int32_t *token_ids,
			      uint32_t pos,
			      uint32_t n_tokens,
			      macrdna_metal_buf_t *h_shared,
			      size_t h_offset,
			      bool wire_f32,
			      float *logits_out)
	{
		const uint32_t d = cfg_.d_model;
		if (mtp_.layer.kind != LayerKind::DsaMla || !mtp_.enorm_w || !mtp_.hnorm_w || mtp_.enorm_dim != d ||
		    mtp_.hnorm_dim != d || mtp_.eh_proj.K != 2u * d || mtp_.eh_proj.R != d)
			return -EINVAL;
		void *head_norm = mtp_.head_norm_w ? mtp_.head_norm_w : output_norm_w_;
		if (logits_out != nullptr && !head_norm)
			return -EINVAL;
		for (uint32_t t = 0u; t < n_tokens; t++) {
			const int32_t id = token_ids[t];
			if (id < 0 || static_cast<uint32_t>(id) >= cfg_.vocab_size)
				return -EINVAL;
		}
		const size_t h_elems = static_cast<size_t>(n_tokens) * d;
		if (h_shared == nullptr && (mtp_h_tokens_ < n_tokens || !mtp_h_buf_))
			return -EINVAL;

		int rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		const size_t logits_bytes = static_cast<size_t>(n_tokens) * cfg_.vocab_size * sizeof(float);
		if (logits_out != nullptr) {
			rc = ensure_logits_buf(logits_bytes);
			if (rc != 0)
				return rc;
		}

		size_t h_read_off = 0u;
		if (h_shared != nullptr) {
			rc = ensure_mtp_h_buf(n_tokens, false);
			if (rc != 0)
				return rc;
			rc = import_f32_buf_from_shared(h_shared, h_offset, mtp_h_buf_, h_elems, wire_f32);
			if (rc != 0)
				return rc;
			mtp_h_tokens_ = n_tokens;
		} else {
			h_read_off = static_cast<size_t>(mtp_h_tokens_ - n_tokens) * d;
		}
		void *h_read = ptr_add_bytes(mtp_h_buf_, h_read_off * sizeof(float));

		int32_t single_tok_id = -1;
		if (n_tokens == 1u) {
			single_tok_id = token_ids[0];
		} else {
			if (token_ids_pending_) {
				rc = sync();
				if (rc != 0)
					return rc;
			}
			host_token_ids_.assign(token_ids, token_ids + n_tokens);
			rc = memcpy_async(token_ids_buf_, host_token_ids_.data(),
					  static_cast<size_t>(n_tokens) * sizeof(int32_t), kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			token_ids_pending_ = true;
		}

		rc = launch_embed(mtp_e_buf_, n_tokens, single_tok_id);
		if (rc == 0)
			rc = launch_rmsnorm(mtp_e_buf_, 0u, mtp_.enorm_w, mtp_e_buf_, n_tokens, d, cfg_.rms_eps);
		if (rc == 0)
			rc = launch_rmsnorm(h_read, 0u, mtp_.hnorm_w, mtp_h_norm_buf_, n_tokens, d, cfg_.rms_eps);
		if (rc == 0)
			rc = launch_concat_2d(mtp_e_buf_, mtp_h_norm_buf_, mtp_eh_buf_, n_tokens, d, d);
		if (rc == 0)
			rc = launch_matmul(mtp_eh_buf_, n_tokens, mtp_.eh_proj, nullptr, mtp_hidden_buf_);
		if (rc != 0)
			return rc;

		/* the block runs on mtp_hidden_buf_ without touching the trunk's hidden_buf_ */
		void *saved_hidden = hidden_buf_;
		hidden_buf_        = mtp_hidden_buf_;
		rc = run_full_layer(mtp_.layer, mtp_state_, pos, n_tokens, 0u, /*is_mtp=*/true);
		hidden_buf_ = saved_hidden;
		if (rc != 0)
			return rc;

		if (logits_out != nullptr) {
			rc = launch_rmsnorm(mtp_hidden_buf_, 0u, head_norm, x_norm_buf_, n_tokens, d, cfg_.rms_eps);
			if (rc == 0)
				rc = launch_matmul(x_norm_buf_, n_tokens, lm_head_, nullptr, logits_buf_);
			if (rc != 0)
				return rc;
		}
		rc = memcpy_async(mtp_h_buf_, mtp_hidden_buf_, h_elems * sizeof(float), kHipMemcpyDeviceToDevice);
		if (rc == 0 && logits_out != nullptr)
			rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc == 0) {
			h_nextn_tokens_ = 0u;
			mtp_h_tokens_   = n_tokens;
		}
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Kernel symbol lookup                                               */
	/* ------------------------------------------------------------------ */

	struct KernelSpec {
		const char *name;
		hipFunction_t HipBackend::*slot;
	};

	static bool is_cuda_symbol_missing(hipError_t hrc, hipFunction_t fn)
	{
		if (hrc == kHipSuccess && !fn)
			return true;
		return hrc == -ENOENT || hrc == -EINVAL || hrc == -ENOTSUP || hrc == -EOPNOTSUPP ||
		       hrc == 1 || hrc == 500;
	}

	int get_kernel(const char *name, hipFunction_t &out, bool optional = false)
	{
		hipError_t hrc = hip_->hipModuleGetFunction(&out, module_, name);
		if (hrc != kHipSuccess || !out) {
			out = nullptr;
			if (optional && spec_.kind == BackendKind::Cuda && is_cuda_symbol_missing(hrc, out))
				return -ENOTSUP;
			std::fprintf(stderr,
				     "%s: %s('%s') failed: %d (%s)\n",
				     spec_.tag, spec_.sym_module_get_function, name, hrc, hip_err_str(hip_, hrc));
			if (hrc < 0 && hrc != -ENOTSUP)
				return hrc;
			return -EINVAL;
		}
		return 0;
	}

	static int get_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		return static_cast<HipBackend *>(ctx)->get_kernel(name, out, false);
	}

	static int get_optional_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		return static_cast<HipBackend *>(ctx)->get_kernel(name, out, true);
	}

	static int launch_kernel_thunk(void *ctx,
				       hipFunction_t fn,
				       unsigned int gx, unsigned int gy, unsigned int gz,
				       unsigned int bx, unsigned int by, unsigned int bz,
				       unsigned int shared_bytes,
				       void **params)
	{
		return static_cast<const HipBackend *>(ctx)->launch_kernel(
			fn, gx, gy, gz, bx, by, bz, shared_bytes, params);
	}

	HipQuantLaunchCtx quant_launch_ctx() const
	{
		HipQuantLaunchCtx lc{};
		lc.ctx           = const_cast<HipBackend *>(this);
		lc.dummy_buf     = dummy_buf_;
		lc.matmul_path   = matmul_path_;
		lc.fast_prefill_min_tokens = fast_prefill_min_tokens_;
		lc.launch_kernel = &HipBackend::launch_kernel_thunk;
		return lc;
	}

	static int alloc_upload_thunk(void *ctx, const void *src, size_t nbytes, void *&out_dev)
	{
		return static_cast<HipBackend *>(ctx)->upload_raw_dev_rc(src, nbytes, out_dev);
	}

	static int alloc_dev_thunk(void *ctx, size_t nbytes, void *&out_dev)
	{
		out_dev = static_cast<HipBackend *>(ctx)->alloc_dev(nbytes);
		return out_dev ? 0 : -ENOMEM;
	}

	static void free_dev_thunk(void *ctx, void *dev_ptr)
	{
		static_cast<HipBackend *>(ctx)->free_dev(dev_ptr);
	}

	int resolve_kernels()
	{
		const int rms_rc = get_kernel("rmsnorm", fn_rmsnorm_);
		if (rms_rc != 0)
			return rms_rc;
		if (extra_ops_ && quant_registry_.register_ops(*extra_ops_, extra_state_) != 0)
			return -EINVAL;
		HipQuantDeviceOps dev_ops{};
		dev_ops.ctx             = this;
		dev_ops.alloc_upload    = &HipBackend::alloc_upload_thunk;
		dev_ops.free_dev        = &HipBackend::free_dev_thunk;
		dev_ops.alloc_dev       = &HipBackend::alloc_dev_thunk;
		dev_ops.get_optional_fn = &HipBackend::get_optional_kernel_thunk;
		const int qrc = quant_registry_.load_functions(this, &HipBackend::get_kernel_thunk, &dev_ops);
		if (qrc != 0)
			return qrc;
		static const KernelSpec kSpecs[] = {
			{"rmsnorm_unit_scale", &HipBackend::fn_rmsnorm_unit_scale_},
			{"gelu_tanh_mul", &HipBackend::fn_gelu_tanh_mul_},
			{"split_q_gate", &HipBackend::fn_split_q_},
			{"split_qkv_rows", &HipBackend::fn_split_qkv_},
			{"rope_apply", &HipBackend::fn_rope_},
			{"rope_apply_batched", &HipBackend::fn_rope_batched_},
			{"q_temp_scale", &HipBackend::fn_q_temp_scale_},
			{"kv_cache_write", &HipBackend::fn_kv_write_},
			{"kv_cache_write_paged", &HipBackend::fn_kv_write_paged_},
			{"gqa_attention", &HipBackend::fn_gqa_attn_},
			{"gqa_attention_paged", &HipBackend::fn_gqa_paged_},
			{"gqa_attention_paged_splitk", &HipBackend::fn_gqa_paged_splitk_},
			{"gqa_attention_paged_splitk_gqa", &HipBackend::fn_gqa_paged_splitk_gqa_},
			{"gqa_splitk_reduce", &HipBackend::fn_gqa_splitk_reduce_},
			{"swiglu_mul", &HipBackend::fn_swiglu_},
			{"gpt_oss_swiglu", &HipBackend::fn_gpt_oss_swiglu_},
			{"gpt_oss_swiglu_fused", &HipBackend::fn_gpt_oss_swiglu_fused_},
			{"geglu_mul", &HipBackend::fn_geglu_},
			{"vec_scale", &HipBackend::fn_vec_scale_},
			{"logit_softcap", &HipBackend::fn_logit_softcap_},
			{"add_residual", &HipBackend::fn_add_res_},
			{"zero_f32", &HipBackend::fn_zero_f32_},
			{"concat_2d", &HipBackend::fn_concat_2d_},
			{"deltanet_conv1d_silu", &HipBackend::fn_conv1d_},
			{"deltanet_conv1d_silu_batched", &HipBackend::fn_conv1d_batched_},
			{"deltanet_recurrence_norm", &HipBackend::fn_deltanet_},
			{"deltanet_recurrence_norm_batched", &HipBackend::fn_deltanet_batched_},
			{"pack_fp32_to_fp16", &HipBackend::fn_pack_f16_},
			{"unpack_fp16_to_fp32", &HipBackend::fn_unpack_f16_},
			{"add_fp16_to_fp32", &HipBackend::fn_add_f16_},
			{"moe_router_topk", &HipBackend::fn_moe_router_},
			{"shared_expert_gate_add", &HipBackend::fn_shexp_gate_add_},
			{"mhc_broadcast_embed", &HipBackend::fn_mhc_broadcast_},
			{"mhc_rmsnorm", &HipBackend::fn_mhc_rmsnorm_},
			{"mhc_split_scale_silu", &HipBackend::fn_mhc_scale_silu_},
			{"mhc_mix_gated", &HipBackend::fn_mhc_mix_gated_},
			{"mhc_post_combine", &HipBackend::fn_mhc_post_combine_},
			{"mhc_mean_collapse", &HipBackend::fn_mhc_mean_collapse_},
			{"qsa_write_raw_k", &HipBackend::fn_qsa_write_raw_},
			{"qsa_pool_keys", &HipBackend::fn_qsa_pool_},
			{"qsa_select_blocks", &HipBackend::fn_qsa_select_},
			{"gqa_attention_sparse", &HipBackend::fn_gqa_attn_sparse_},
			{"gqa_attention_sparse_splitk", &HipBackend::fn_gqa_attn_sparse_splitk_},
			{"ple_gate_value", &HipBackend::fn_ple_gate_value_},
			{"ple_dilated_conv1d_silu", &HipBackend::fn_ple_conv1d_},
			{"ple_add_residual", &HipBackend::fn_ple_add_res_},
			{"moe_group_tokens", &HipBackend::fn_moe_group_},
			{"moe_gather_sorted_x", &HipBackend::fn_moe_gather_},
			{"moe_ungroup_weighted_reduce", &HipBackend::fn_moe_ungroup_},
			{"moe_scatter_sorted_weights", &HipBackend::fn_moe_scatter_weights_},
			{"moe_scale_x_slots", &HipBackend::fn_moe_scale_x_slots_},
			{"moe_sum_slots", &HipBackend::fn_moe_sum_slots_},
			{"moe_scale_rows", &HipBackend::fn_moe_scale_rows_},
			{"moe_combine_i32_to_f32", &HipBackend::fn_moe_combine_i32_},
			{"moe_reset_ovf_count", &HipBackend::fn_moe_reset_ovf_},
			{"gqa_attention_paged_flash_d64", &HipBackend::fn_gqa_paged_flash_d64_},
			{"gqa_attention_paged_flash_d128", &HipBackend::fn_gqa_paged_flash_d128_},
			{"gqa_attention_paged_flash_d256", &HipBackend::fn_gqa_paged_flash_d256_},
			{"deltanet_chunk_wy_prep", &HipBackend::fn_deltanet_chunk_wy_prep_},
			{"deltanet_chunk_state_out_k64", &HipBackend::fn_deltanet_chunk_state_k64_},
			{"deltanet_chunk_state_out_k128",
		         &HipBackend::fn_deltanet_chunk_state_k128_},
			{"deltanet_rms_norm_gate", &HipBackend::fn_deltanet_rms_norm_gate_},
			{"mla_rope_interleaved", &HipBackend::fn_mla_rope_},
			{"mla_kv_commit", &HipBackend::fn_mla_kv_commit_},
			{"mla_gather_latent", &HipBackend::fn_mla_gather_},
			{"mla_absorb_q_proj", &HipBackend::fn_mla_absorb_q_},
			{"mla_absorb_o_proj", &HipBackend::fn_mla_absorb_o_},
			{"mla_decode_splitk_p1", &HipBackend::fn_mla_p1_},
			{"mla_decode_splitk_p2", &HipBackend::fn_mla_p2_},
			{"mla_prefill_flash", &HipBackend::fn_mla_flash_},
			{"moe_router_noaux_tc", &HipBackend::fn_moe_router_noaux_},
			{"mla_swiglu_limit", &HipBackend::fn_mla_swiglu_limit_},
			{"glm5_hc_mix_dot", &HipBackend::fn_glm5_hc_mix_dot_},
			{"glm5_hc_pre", &HipBackend::fn_glm5_hc_pre_},
			{"glm5_hc_post", &HipBackend::fn_glm5_hc_post_},
			{"kda_decay_gate", &HipBackend::fn_kda_decay_gate_},
			{"kda_conv_silu", &HipBackend::fn_kda_conv_silu_},
			{"kda_decode_step", &HipBackend::fn_kda_decode_step_},
			{"kda_chunk_wy_prep", &HipBackend::fn_kda_wy_prep_},
			{"kda_chunk_wy_state", &HipBackend::fn_kda_wy_state_},
			{"kda_o_norm_gate", &HipBackend::fn_kda_o_norm_gate_},
			{"dsa_k_norm_rope_commit", &HipBackend::fn_dsa_k_commit_},
			{"dsa_kpool_compress", &HipBackend::fn_dsa_kpool_},
			{"dsa_index_score", &HipBackend::fn_dsa_score_},
			{"dsa_topk_select", &HipBackend::fn_dsa_topk_},
			{"mla_decode_sparse_splitk_p1", &HipBackend::fn_mla_sparse_p1_},
			{"mla_decode_sparse_splitk_p2", &HipBackend::fn_mla_sparse_p2_},
			{"glm5_moe_gather_rows", &HipBackend::fn_glm5_moe_gather_},
			{"glm5_moe_scatter_add", &HipBackend::fn_glm5_moe_scatter_},
			{"glm5_swiglu_limit_fused", &HipBackend::fn_glm5_swiglu_fused_},
			{"scope_steer_apply_row", &HipBackend::fn_scope_steer_},
			{"add_residual_rmsnorm", &HipBackend::fn_add_res_rmsnorm_},
			{"shared_expert_gate_add_residual", &HipBackend::fn_shexp_gate_add_res_},
			{"shared_expert_gate_add_residual_rmsnorm",
		         &HipBackend::fn_shexp_gate_add_res_rmsnorm_},
			{"head_screen_4b", &HipBackend::fn_head_screen_4b_},
			{"head_screen_mark_topk", &HipBackend::fn_head_screen_mark_topk_},
			{"head_screen_refine_2b", &HipBackend::fn_head_screen_refine_2b_},
			{"head_screen_gather_topk", &HipBackend::fn_head_screen_gather_topk_},
			{"head_screen_draft_2b", &HipBackend::fn_head_screen_draft_2b_},
		};
		for (const auto &spec : kSpecs) {
			const int krc = get_kernel(spec.name, this->*(spec.slot));
			if (krc != 0)
				return krc;
		}
		return 0;
	}

	/*
	 * The indirect decode kernels HIP Graph capture needs. They are optional: an HSACO built without
	 * them runs decode eagerly, so a missing one is not an error.
	 */
	bool resolve_graph_kernels()
	{
		static const KernelSpec kGraphSpecs[] = {
			{"rope_apply_ind", &HipBackend::fn_rope_ind_},
			{"q_temp_scale_ind", &HipBackend::fn_q_temp_scale_ind_},
			{"kv_cache_write_paged_ind", &HipBackend::fn_kv_write_paged_ind_},
			{"gqa_attention_paged_ind", &HipBackend::fn_gqa_paged_ind_},
			{"gqa_attention_paged_splitk_ind", &HipBackend::fn_gqa_paged_splitk_ind_},
			{"gqa_attention_paged_splitk_gqa_ind",
		         &HipBackend::fn_gqa_paged_splitk_gqa_ind_},
		};
		for (const auto &spec : kGraphSpecs) {
			hipFunction_t &fn = this->*(spec.slot);
			if (hip_->hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess || !fn) {
				std::fprintf(stderr, "%s: code object has no '%s'; %s decode capture disabled\n",
					     spec_.tag, spec.name, spec_.graph_label);
				for (const auto &cleared : kGraphSpecs)
					this->*(cleared.slot) = nullptr;
				qsa_graph_ready_ = false;
				return false;
			}
		}
		static const KernelSpec kQsaGraphSpecs[] = {
			{"qsa_write_raw_k_ind",             &HipBackend::fn_qsa_write_raw_ind_},
			{"qsa_pool_keys_ind",               &HipBackend::fn_qsa_pool_ind_},
			{"qsa_select_blocks_ind",           &HipBackend::fn_qsa_select_ind_},
			{"gqa_attention_sparse_ind",        &HipBackend::fn_gqa_attn_sparse_ind_},
			{"gqa_attention_sparse_splitk_ind", &HipBackend::fn_gqa_attn_sparse_splitk_ind_},
		};
		qsa_graph_ready_ = true;
		for (const auto &spec : kQsaGraphSpecs) {
			hipFunction_t &fn = this->*(spec.slot);
			if (hip_->hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess || !fn) {
				std::fprintf(stderr,
					     "HipBackend: QSA graph kernel '%s' unavailable; disabling QSA HIP Graph decode\n",
					     spec.name);
				for (const auto &cleared : kQsaGraphSpecs)
					this->*(cleared.slot) = nullptr;
				qsa_graph_ready_ = false;
				break;
			}
		}
		return true;
	}

	/* ------------------------------------------------------------------ */
	/* Async HIP stream / memory helpers                                  */
	/* ------------------------------------------------------------------ */

	void *alloc_dev(size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		void *ptr = nullptr;
		hipError_t hrc = hip_->malloc_dev(&ptr, bytes);
		if (hrc != kHipSuccess || !ptr) {
			std::fprintf(stderr, "HipBackend: hipMalloc(%zu) failed: %d (%s)\n",
				     bytes, hrc, hip_err_str(hip_, hrc));
			return nullptr;
		}
		return ptr;
	}

	void free_dev(void *&ptr)
	{
		if (ptr && hip_) {
			(void)hip_->free_dev(ptr);
			ptr = nullptr;
		}
	}

	int memcpy_async(void *dst, const void *src, size_t bytes, int kind) const
	{
		if (bytes == 0u)
			return 0;
		hipError_t hrc = hip_->memcpy_async(dst, src, bytes, kind, stream_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr,
				     "HipBackend: hipMemcpyAsync(bytes=%zu, kind=%d) failed: %d (%s)\n",
				     bytes, kind, hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}
		stream_dirty_ = true;
		return 0;
	}

	int memset_async(void *dst, int value, size_t bytes) const
	{
		if (bytes == 0u)
			return 0;
		hipError_t hrc = hip_->memset_async(dst, value, bytes, stream_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr,
				     "HipBackend: hipMemsetAsync(bytes=%zu) failed: %d (%s)\n",
				     bytes, hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}
		stream_dirty_ = true;
		return 0;
	}

	void *alloc_zero_dev(size_t bytes)
	{
		void *ptr = alloc_dev(bytes);
		if (!ptr)
			return nullptr;
		if (bytes > 0u) {
			if (memset_async(ptr, 0, bytes) != 0 || sync() != 0) {
				free_dev(ptr);
				return nullptr;
			}
		}
		return ptr;
	}

	int upload_raw_dev_rc(const void *data, size_t bytes, void *&out_ptr)
	{
		out_ptr = nullptr;
		if (!data || bytes == 0u)
			return -EINVAL;
		void *ptr = alloc_dev(bytes);
		if (!ptr)
			return -ENOMEM;
		/* Stream in <= 128 MiB synchronized chunks so large weight planes stay within the host-to-device staging window. */
		constexpr size_t kHipH2DChunkBytes = 128u << 20;
		auto       *dst = static_cast<uint8_t *>(ptr);
		const auto *src = static_cast<const uint8_t *>(data);
		for (size_t off = 0u; off < bytes;) {
			const size_t chunk = std::min(bytes - off, kHipH2DChunkBytes);
			int rc = memcpy_async(dst + off, src + off, chunk, kHipMemcpyHostToDevice);
			if (rc == 0)
				rc = sync();
			if (rc != 0) {
				/* Drain the stream before the allocation an in-flight chunk may target is released. */
				(void)sync();
				free_dev(ptr);
				return rc;
			}
			off += chunk;
		}
		out_ptr = ptr;
		return 0;
	}

	int launch_kernel(hipFunction_t fn,
			  unsigned int gx, unsigned int gy, unsigned int gz,
			  unsigned int bx, unsigned int by, unsigned int bz,
			  unsigned int shared_bytes,
			  void **params) const
	{
		hipError_t hrc = hip_->hipModuleLaunchKernel(
			fn, gx, gy, gz, bx, by, bz, shared_bytes, stream_, params, nullptr);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr,
				     "HipBackend: hipModuleLaunchKernel failed: %d (%s)\n",
				     hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}
		stream_dirty_ = true;
		return 0;
	}

	template <typename... Args>
	int launch(hipFunction_t fn,
		   unsigned int gx, unsigned int gy, unsigned int bx,
		   unsigned int shared_bytes,
		   Args... args) const
	{
		void *params[] = { const_cast<void *>(static_cast<const void *>(&args))... };
		return launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, shared_bytes, params);
	}

	template <typename... Args>
	int launch3d(hipFunction_t fn,
		     unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx,
		     unsigned int shared_bytes,
		     Args... args) const
	{
		void *params[] = { const_cast<void *>(static_cast<const void *>(&args))... };
		return launch_kernel(fn, gx, gy, gz, bx, 1u, 1u, shared_bytes, params);
	}

	/* ------------------------------------------------------------------ */
	/* HIP Graph decode capture                                           */
	/* ------------------------------------------------------------------ */

	/* Decode steps may record and replay: the runtime can, and neither the engine option nor the environment says no. */
	bool graph_enabled() const
	{
		/* Cached-expert layers upload weights and read the router's picks on the host mid-layer, which no graph can record. */
		return graph_ready_ && graph_requested_ && !moe_cache_.enabled();
	}

	/*
	 * A single-token decode step through a layer range replays as one graph when every kernel in it is
	 * a static launch: graphs on, paged KV (the indirect attention kernels read block tables), no
	 * recurrent history ring (its cursor is a host-advanced kernel argument), and indirect QSA kernels
	 * present whenever the range contains QSA layers. PLE layers use pre-uploaded ple_emb_buf_ and
	 * slot-keyed conv state (static per slot when rec_history_enabled_ is false and lookup is enabled).
	 * MLA decode always runs eagerly: its kernels have no indirect variants.
	 */
	bool graph_decode_eligible(uint32_t layer_start, uint32_t layer_end, uint32_t n_tokens,
				   bool batched = false) const
	{
		const bool lookup_disabled = scope_disable_lookup_slot() ||
					     (batched && scope_disable_lookup_item(0u));
		if (!graph_enabled() || n_tokens != 1u ||
		    !(state_coord_.has_paged_kv() || state_coord_.has_swa_ring()) ||
		    rec_history_enabled_ || cfg_.uses_mla() || lookup_disabled)
			return false;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const HipLayerWeights &lw = layers_[l - layer_start_];
			if (lw.has_qsa && !qsa_graph_ready_)
				return false;
			if (moe_layer_uses_limited_path(lw))
				return false;
		}
		return true;
	}

	uint32_t gqa_splitk_group_size(uint32_t nkvh = 0u, uint32_t hd = 0u) const
	{
		const uint32_t eff_nkvh = (nkvh > 0u) ? nkvh : cfg_.n_kv_heads;
		const uint32_t eff_hd = (hd > 0u) ? hd : cfg_.head_dim;
		if (eff_nkvh == 0u || cfg_.n_heads == 0u || (cfg_.n_heads % eff_nkvh) != 0u)
			return 1u;
		if (eff_hd != 64u && eff_hd != 128u && eff_hd != 256u)
			return 1u;
		const uint32_t r = cfg_.n_heads / eff_nkvh;
		if (r <= 4u)
			return r;
		if ((r % 4u) == 0u)
			return 4u;
		if ((r % 3u) == 0u)
			return 3u;
		if ((r % 2u) == 0u)
			return 2u;
		return 1u;
	}

	/* Attention split count for n_items queries over max_seq cached rows (1 = one pass). */
	uint32_t attention_split_count(uint32_t n_items, uint32_t max_seq, uint32_t nkvh = 0u,
	                               uint32_t hd = 0u) const
	{
		if (n_items <= splitk_max_items_ && splitk_o_buf_ && splitk_ml_buf_) {
			const uint32_t grp_sz = gqa_splitk_group_size(nkvh, hd);
			if (grp_sz >= 2u && fn_gqa_paged_splitk_gqa_)
				return choose_split_k(max_seq, cfg_.n_heads / grp_sz, n_items,
						      kGqaSplitKTargetWg, kMaxGqaSplitK, 128u);
			return choose_split_k(max_seq, cfg_.n_heads, n_items, kHipSplitKTargetWg);
		}
		return 1u;
	}

	/* Uploads the step's DecodeStepArgs: an ordinary async copy, never part of a recording. */
	int upload_step_args(uint32_t pos, uint32_t slot_id)
	{
		if (step_args_pending_) {
			int rc = sync();
			if (rc != 0)
				return rc;
		}
		h_step_args_ = DecodeStepArgs{pos, pos + 1u, slot_id, 0u, rope_position(slot_id, pos)};
		int rc = memcpy_async(d_step_args_, &h_step_args_, sizeof(h_step_args_), kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		step_args_pending_ = true;
		return 0;
	}

	void *next_layer_fused_norm_w(uint32_t l, uint32_t layer_end, const HipLayerWeights &lw) const
	{
		if (cfg_.use_layer_norm || cfg_.parallel_attn_ffn || l + 1u >= layer_end ||
		    lw.has_altup || lw.glm5_hc_ffn.valid || lw.hc_ffn.valid || lw.has_gemma4_ple ||
		    lw.layer_output_scale != 1.0f || cfg_.has_residual_scale() ||
		    cfg_.single_sublayer_blocks)
			return nullptr;
		const HipLayerWeights &nlw = layers_[(l + 1u) - layer_start_];
		if (nlw.has_ple || nlw.glm5_hc_attn.valid || nlw.hc_attn.valid || !nlw.attn_norm_w)
			return nullptr;
		if (lw.is_moe && lw.has_shared_expert)
			return (!lw.ffn_post_norm_w && fn_shexp_gate_add_res_rmsnorm_)
			               ? nlw.attn_norm_w
			               : nullptr;
		return fn_add_res_rmsnorm_ ? nlw.attn_norm_w : nullptr;
	}

	int run_layer_loop(uint32_t layer_start,
			   uint32_t layer_end,
			   uint32_t pos,
			   uint32_t n_tokens,
			   uint32_t slot_id,
			   const GraphDecodeStep *ind,
			   bool capture_scope = false,
			   bool capture_taps = false)
	{
		int rc = 0;
		bool pre_attn_norm_done = false;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			d2_tap_mixed_live_ = capture_taps && cfg_.has_mhc();
			d2_tap_run_layer_  = l;
			if (capture_scope) {
				rc = run_instrumented_layer(l, layers_[idx], states_[idx], pos, n_tokens, slot_id,
							    nullptr, nullptr, ind, /*capture_scope=*/true,
							    /*batched=*/false);
				pre_attn_norm_done = false;
			} else {
				/* A DeepStack residual lands after the layer, so the next layer's fused norm cannot be reused. */
				void *next_norm_w = pending_deepstack_.count(l) != 0u
							    ? nullptr
							    : next_layer_fused_norm_w(l, layer_end, layers_[idx]);
				rc = run_full_layer_impl(layers_[idx], states_[idx], pos, n_tokens, slot_id,
							 nullptr, nullptr, false, ind, nullptr,
							 pre_attn_norm_done, next_norm_w);
				pre_attn_norm_done = (next_norm_w != nullptr);
			}
			if (rc != 0)
				break;
			if (!capture_scope && !pending_deepstack_.empty()) {
				rc = apply_deepstack(l, n_tokens);
				if (rc != 0)
					break;
			}
			if (capture_taps && !cfg_.has_mhc()) {
				rc = d2_capture_taps(l, n_tokens);
				if (rc != 0)
					break;
			}
		}
		d2_tap_mixed_live_ = false;
		return rc;
	}

	/*
	 * One single-token decode step of a layer range through the graph cache: DecodeStepArgs go to the
	 * device first, then the whole range replays as one graph, recorded by the first step with this
	 * key. Without a usable graph the cache runs the same indirect kernels eagerly.
	 */
	int run_layers_graphed(uint32_t layer_start, uint32_t layer_end, uint32_t slot_id, uint32_t pos)
	{
		int rc = upload_step_args(pos, slot_id);
		if (rc != 0)
			return rc;

		bool     has_dense_full_attn = false;
		bool     has_active_qsa      = false;
		uint32_t max_qsa_kpool       = 0u;
		uint32_t dense_eff_seq =
			0u; /* widest per-layer attended span: SWA layers see at most their window */
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const HipLayerWeights &lw = layers_[l - layer_start_];
			if (lw.kind != LayerKind::FullAttention)
				continue;
			if (lw.has_qsa && should_run_qsa_sparse(lw, pos + 1u)) {
				has_active_qsa = true;
				if (lw.qsa_kpool > max_qsa_kpool)
					max_qsa_kpool = lw.qsa_kpool;
			} else {
				has_dense_full_attn = true;
				const uint32_t w = states_[l - layer_start_].sliding_window;
				dense_eff_seq =
					std::max(dense_eff_seq,
				                 (w > 0u) ? std::min(pos + 1u, w) : (pos + 1u));
			}
		}
		const uint32_t dense_splits =
			has_dense_full_attn ? attention_split_count(1u, dense_eff_seq) : 1u;
		const uint32_t qsa_splits   = has_active_qsa
						      ? attention_split_count(1u, std::min<uint32_t>(pos + 1u, cfg_.indexer_top_k + max_qsa_kpool))
						      : 1u;
		const GraphDecodeStep mode{dense_splits, qsa_splits};
		static_assert(kMaxSplitK <= 0xFFu, "HipGraphKey::shape packs split counts in 8-bit lanes");
		HipGraphKey key{};
		key.v_start     = layer_start;
		key.v_end       = layer_end;
		key.slot_id     = slot_id;
		key.matmul_path = static_cast<uint32_t>(active_matmul_path());
		key.kv_gen      = graph_gen_;
		key.shape       = mode.n_splits | (mode.qsa_n_splits << 8) | (has_active_qsa ? (1u << 16) : 0u);
		/* A recording starts from an idle stream. */
		if (stream_dirty_ && graph_cache_.needs_capture(key)) {
			rc = sync();
			if (rc != 0)
				return rc;
		}

		struct Step {
			HipBackend            *self;
			uint32_t               layer_start;
			uint32_t               layer_end;
			uint32_t               pos;
			uint32_t               slot_id;
			const GraphDecodeStep *mode;
		} step{this, layer_start, layer_end, pos, slot_id, &mode};
		rc = graph_cache_.run_or_capture(key, stream_, [&step]() {
			return step.self->run_layer_loop(step.layer_start, step.layer_end, step.pos, 1u,
							 step.slot_id, step.mode);
		});
		stream_dirty_ = true; /* a replay leaves work on the stream */
		return rc;
	}

	/*
	 * Destroys every cached graph. A graph freezes buffer and weight pointers, kernel choices and the
	 * slot / layer range it ran, so it cannot outlive a change to any of them.
	 */
	void invalidate_graphs()
	{
		graph_gen_++;
		if (graph_cache_.size() != 0u)
			(void)sync(); /* a replay in flight may still read what is about to change */
		graph_cache_.invalidate_all();
	}

	/* ------------------------------------------------------------------ */
	/* Weight upload & cleanup helpers (zero-copy multi-plane aware)      */
	/* ------------------------------------------------------------------ */

	int materialize_weight_bundle(const TensorView &tv, WeightBundle &wb)
	{
		plane_scratch_.clear();
		if (active_store_) {
			int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
			if (rc != 0)
				return rc;
		} else {
			wb = weight_bundle_from_tensor_view(tv);
		}
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		return 0;
	}

	int upload_matrix_weight(const TensorView &tv, HipWeight &out)
	{
		if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;

		WeightBundle wb{};
		int rc = materialize_weight_bundle(tv, wb);
		if (rc != 0)
			return rc;
		rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						     static_cast<uint32_t>(tv.dims[1]), false);
		if (rc != 0)
			return rc;
		rc = quant_registry_.prepare_format(wb.format);
		if (rc != 0)
			return rc;

		size_t plane_bytes[kMaxWeightPlanes]{};
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t total = 0u;
			if (!pl.data ||
			    weight_plane_byte_span(pl, tv.dims[1], false, total) != 0 ||
			    total == 0u ||
			    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
				return -EINVAL;
			plane_bytes[p] = static_cast<size_t>(total);
		}

		HipWeight tmp{};
		tmp.format         = wb.format;
		tmp.type           = wb.ggml_type;
		tmp.n_planes       = wb.n_planes;
		tmp.bits           = wb.bits;
		tmp.group_size     = wb.group_size;
		tmp.format_flags   = wb.format_flags;
		tmp.format_meta[0] = wb.format_meta[0];
		tmp.format_meta[1] = wb.format_meta[1];
		tmp.K              = static_cast<uint32_t>(tv.dims[0]);
		tmp.R              = static_cast<uint32_t>(tv.dims[1]);

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			tmp.plane_dtypes[p]  = wb.planes[p].dtype;
			tmp.plane_layouts[p] = wb.planes[p].layout;
			tmp.row_bytes[p]     = wb.planes[p].row_bytes;
			tmp.plane_bytes[p]   = plane_bytes[p];
			tmp.tile_r[p]         = wb.planes[p].tile_r;
			tmp.tile_k[p]         = wb.planes[p].tile_k;
			tmp.tile_row_phase[p] = wb.planes[p].tile_row_phase;
			rc = upload_raw_dev_rc(wb.planes[p].data, plane_bytes[p], tmp.bufs[p]);
			if (rc != 0) {
				release_weight(tmp);
				return rc;
			}
		}

		release_weight(out);
		out = tmp;
		return 0;
	}

	/*
	 * Materializes a [K, R] matrix bundle once and slices contiguous row ranges of sizes
	 * rows[0..n_slices-1] into separate HipWeight outputs.
	 */
	int upload_matrix_row_ranges(const TensorView &tv, const uint32_t *rows, uint32_t n_slices,
	                             HipWeight *const *outs)
	{
		if (n_slices == 0u || !rows || !outs || tv.ndims < 2u || tv.dims[0] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		uint64_t total_rows = 0u;
		for (uint32_t s = 0u; s < n_slices; s++) {
			if (!outs[s] || rows[s] == 0u)
				return -EINVAL;
			total_rows += rows[s];
		}
		if (total_rows > tv.dims[1])
			return -EINVAL;

		WeightBundle wb{};
		int rc = materialize_weight_bundle(tv, wb);
		if (rc != 0)
			return rc;
		const uint32_t K = static_cast<uint32_t>(tv.dims[0]);
		rc = quant_registry_.validate_bundle(wb, K, static_cast<uint32_t>(tv.dims[1]),
		                                     false);
		if (rc != 0)
			return rc;

		struct SliceSpans {
			size_t offs[kMaxWeightPlanes]{};
			size_t bytes[kMaxWeightPlanes]{};
			uint16_t phase[kMaxWeightPlanes]{};
		};
		std::vector<SliceSpans> spans(n_slices);
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			if (!pl.data)
				return -EINVAL;
			uint64_t row_off = 0u;
			for (uint32_t s = 0u; s < n_slices; s++) {
				rc = weight_plane_row_slice_span(
					pl, tv.dims[1], row_off, rows[s], spans[s].offs[p],
					spans[s].bytes[p], &spans[s].phase[p]);
				if (rc != 0)
					return rc;
				row_off += rows[s];
			}
		}

		for (uint32_t s = 0u; s < n_slices; s++) {
			const WeightBundle wb_s = make_sliced_weight_bundle(
				wb, spans[s].offs, spans[s].bytes, spans[s].phase);
			rc = quant_registry_.validate_bundle(wb_s, K, rows[s], false);
			if (rc != 0)
				return rc;
		}
		rc = quant_registry_.prepare_format(wb.format);
		if (rc != 0)
			return rc;

		std::vector<HipWeight> tmps(n_slices);
		auto release_tmps = [&]() {
			for (HipWeight &w : tmps)
				release_weight(w);
		};
		for (uint32_t s = 0u; s < n_slices; s++) {
			HipWeight &w = tmps[s];
			w.format = wb.format;
			w.type = wb.ggml_type;
			w.n_planes = wb.n_planes;
			w.bits = wb.bits;
			w.group_size = wb.group_size;
			w.format_flags = wb.format_flags;
			w.format_meta[0] = wb.format_meta[0];
			w.format_meta[1] = wb.format_meta[1];
			w.K = K;
			w.R = rows[s];
			for (uint32_t p = 0u; p < wb.n_planes; p++) {
				w.plane_dtypes[p] = wb.planes[p].dtype;
				w.plane_layouts[p] = wb.planes[p].layout;
				w.row_bytes[p] = wb.planes[p].row_bytes;
				w.plane_bytes[p] = spans[s].bytes[p];
				w.tile_r[p] = wb.planes[p].tile_r;
				w.tile_k[p] = wb.planes[p].tile_k;
				w.tile_row_phase[p] = spans[s].phase[p];
				rc = upload_raw_dev_rc(wb.planes[p].data + spans[s].offs[p],
				                       spans[s].bytes[p], w.bufs[p]);
				if (rc != 0) {
					release_tmps();
					return rc;
				}
			}
		}

		for (uint32_t s = 0u; s < n_slices; s++) {
			release_weight(*outs[s]);
			*outs[s] = tmps[s];
		}
		return 0;
	}

	int upload_matrix_split_rows(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
	                             HipWeight &out_a, HipWeight &out_b)
	{
		const uint32_t rows[2] = {rows_a, rows_b};
		HipWeight *const outs[2] = {&out_a, &out_b};
		return upload_matrix_row_ranges(tv, rows, 2u, outs);
	}

	/* Decodes a fused 1D F32 vector once and uploads contiguous sub-ranges into separate device buffers. */
	int upload_f32_split_ranges(const TensorView *tv, const size_t *counts, uint32_t n_slices,
	                            void **const *outs)
	{
		std::vector<float> tmp;
		int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
		if (rc != 0)
			return rc;
		size_t total = 0u;
		for (uint32_t s = 0u; s < n_slices; s++)
			total += counts[s];
		if (total > tmp.size())
			return -EINVAL;
		size_t off = 0u;
		for (uint32_t s = 0u; s < n_slices; s++) {
			void *buf = nullptr;
			rc = upload_raw_dev_rc(tmp.data() + off, counts[s] * sizeof(float), buf);
			if (rc != 0)
				return rc;
			*outs[s] = buf;
			off += counts[s];
		}
		return 0;
	}

	int upload_expert_slice(const TensorView &tv,
				uint32_t exp_start,
				uint32_t exp_end,
				HipExpertWeight &out)
	{
		if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
		    exp_end > tv.dims[2])
			return -EINVAL;

		const uint32_t n_local = (exp_end > exp_start) ? (exp_end - exp_start) : 0u;
		if (n_local == 0u) {
			const WeightBundle meta = weight_bundle_from_tensor_view(tv);
			int rc = quant_registry_.validate_bundle(meta, static_cast<uint32_t>(tv.dims[0]),
								 static_cast<uint32_t>(tv.dims[1]), true);
			if (rc != 0)
				return rc;
			release_expert_weight(out);
			out.format         = meta.format;
			out.type           = meta.ggml_type;
			out.n_planes       = meta.n_planes;
			out.bits           = meta.bits;
			out.group_size     = meta.group_size;
			out.format_flags   = meta.format_flags;
			out.format_meta[0] = meta.format_meta[0];
			out.format_meta[1] = meta.format_meta[1];
			out.K              = static_cast<uint32_t>(tv.dims[0]);
			out.R              = static_cast<uint32_t>(tv.dims[1]);
			out.n_local        = 0u;
			for (uint32_t p = 0u; p < meta.n_planes && p < kMaxWeightPlanes; p++) {
				out.plane_dtypes[p]  = meta.planes[p].dtype;
				out.plane_layouts[p] = meta.planes[p].layout;
				out.row_bytes[p]     = meta.planes[p].row_bytes;
				out.tile_r[p]        = meta.planes[p].tile_r;
				out.tile_k[p]        = meta.planes[p].tile_k;
				out.expert_stride[p] = meta.planes[p].expert_stride;
			}
			return 0;
		}

		WeightBundle wb{};
		int rc = materialize_weight_bundle(tv, wb);
		if (rc != 0)
			return rc;
		rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
						     static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;
		rc = quant_registry_.prepare_format(wb.format);
		if (rc != 0)
			return rc;

		uint64_t exp_strides[kMaxWeightPlanes]{};
		size_t   slice_offs[kMaxWeightPlanes]{};
		size_t   slice_bytes[kMaxWeightPlanes]{};
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], exp_start, n_local,
							   exp_strides[p], slice_offs[p],
							   slice_bytes[p]) != 0 ||
			    slice_bytes[p] == 0u)
				return -EINVAL;
		}

		HipExpertWeight tmp{};
		tmp.format         = wb.format;
		tmp.type           = wb.ggml_type;
		tmp.n_planes       = wb.n_planes;
		tmp.bits           = wb.bits;
		tmp.group_size     = wb.group_size;
		tmp.format_flags   = wb.format_flags;
		tmp.format_meta[0] = wb.format_meta[0];
		tmp.format_meta[1] = wb.format_meta[1];
		tmp.K              = static_cast<uint32_t>(tv.dims[0]);
		tmp.R              = static_cast<uint32_t>(tv.dims[1]);
		tmp.n_local        = n_local;

		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			tmp.plane_dtypes[p]  = wb.planes[p].dtype;
			tmp.plane_layouts[p] = wb.planes[p].layout;
			tmp.row_bytes[p]     = wb.planes[p].row_bytes;
			tmp.plane_bytes[p]   = slice_bytes[p];
			tmp.tile_r[p]        = wb.planes[p].tile_r;
			tmp.tile_k[p]        = wb.planes[p].tile_k;
			tmp.expert_stride[p] = exp_strides[p];
			rc = upload_raw_dev_rc(wb.planes[p].data + slice_offs[p], slice_bytes[p], tmp.bufs[p]);
			if (rc != 0) {
				release_expert_weight(tmp);
				return rc;
			}
		}

		release_expert_weight(out);
		out = tmp;
		return 0;
	}

	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, void *&out_buf)
	{
		std::vector<float> tmp;
		int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
		if (rc != 0)
			return rc;
		if (expected_elems > 0u && tmp.size() != expected_elems)
			return -EINVAL;
		void *buf = nullptr;
		rc = upload_raw_dev_rc(tmp.data(), tmp.size() * sizeof(float), buf);
		if (rc != 0)
			return rc;
		out_buf = buf;
		return 0;
	}

	int upload_expert_bias_slice(const TensorView *tv, uint32_t d_out, uint32_t exp_start,
	                             uint32_t exp_end, void *&out_buf)
	{
		if (!tv || exp_end <= exp_start)
			return 0;
		std::vector<float> tmp;
		int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
		if (rc != 0)
			return rc;
		const size_t n_exp = static_cast<size_t>(cfg_.n_experts);
		if (d_out == 0u || n_exp == 0u || exp_end > cfg_.n_experts ||
		    tmp.size() != n_exp * static_cast<size_t>(d_out))
			return -EINVAL;
		const size_t n_local = exp_end - exp_start;
		const size_t off = static_cast<size_t>(exp_start) * static_cast<size_t>(d_out);
		const size_t nbytes = n_local * static_cast<size_t>(d_out) * sizeof(float);
		void *buf = nullptr;
		rc = upload_raw_dev_rc(tmp.data() + off, nbytes, buf);
		if (rc != 0)
			return rc;
		out_buf = buf;
		return 0;
	}

	/*
	 * Allocates the S-slot device window of one expert tensor for the slot cache without copying expert bytes: the
	 * per-expert planes get S * stride bytes of plain device memory (no pinned or imported host pages), and shared
	 * planes (expert_stride == 0) upload once. Layout, validation and the single-expert stride come from expert
	 * `exp_start` as the store materializes it, which is exactly what stream_moe_expert_to_slot copies later.
	 */
	int alloc_expert_cache_slots(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
	                             uint32_t slots, HipExpertWeight &out, uint64_t &vram_bytes)
	{
		if (!active_store_ || slots == 0u || tv.ndims < 3u || tv.dims[0] == 0u ||
		    tv.dims[1] == 0u || tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max() || exp_end <= exp_start ||
		    exp_end > tv.dims[2])
			return -EINVAL;

		WeightBundle wb{};
		std::string err;
		int rc = active_store_->materialize_expert_slice(tv, exp_start, plane_scratch_, wb,
		                                                 &err);
		if (rc != 0) {
			std::fprintf(stderr, "%s: expert slice layout for '%s' failed: %s\n",
			             spec_.tag, tv.name.c_str(), err.c_str());
			return rc;
		}
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
		                                     static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;
		rc = quant_registry_.prepare_format(wb.format);
		if (rc != 0)
			return rc;

		HipExpertWeight tmp{};
		tmp.format = wb.format;
		tmp.type = wb.ggml_type;
		tmp.n_planes = wb.n_planes;
		tmp.bits = wb.bits;
		tmp.group_size = wb.group_size;
		tmp.format_flags = wb.format_flags;
		tmp.format_meta[0] = wb.format_meta[0];
		tmp.format_meta[1] = wb.format_meta[1];
		tmp.K = static_cast<uint32_t>(tv.dims[0]);
		tmp.R = static_cast<uint32_t>(tv.dims[1]);
		tmp.n_local = slots;

		uint64_t added = 0u;
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			const WeightPlane &pl = wb.planes[p];
			uint64_t stride = 0u;
			size_t off = 0u;
			size_t len = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, stride, off,
			                                   len) != 0 ||
			    len == 0u) {
				release_expert_weight(tmp);
				return -EINVAL;
			}
			tmp.plane_dtypes[p] = pl.dtype;
			tmp.plane_layouts[p] = pl.layout;
			tmp.row_bytes[p] = pl.row_bytes;
			tmp.tile_r[p] = pl.tile_r;
			tmp.tile_k[p] = pl.tile_k;
			tmp.expert_stride[p] = stride;
			if (stride == 0u) {
				/* One plane shared by every expert (e.g. a per-tensor scale): resident once. */
				tmp.plane_bytes[p] = len;
				rc = upload_raw_dev_rc(pl.data + off, len, tmp.bufs[p]);
				if (rc != 0) {
					release_expert_weight(tmp);
					return rc;
				}
				added += len;
				continue;
			}
			const uint64_t bytes = static_cast<uint64_t>(slots) * stride;
			if (stride != len || bytes / slots != stride ||
			    bytes > std::numeric_limits<size_t>::max()) {
				release_expert_weight(tmp);
				return -EINVAL;
			}
			tmp.plane_bytes[p] = static_cast<size_t>(bytes);
			tmp.bufs[p] = alloc_dev(static_cast<size_t>(bytes));
			if (!tmp.bufs[p]) {
				release_expert_weight(tmp);
				return -ENOMEM;
			}
			added += bytes;
		}

		release_expert_weight(out);
		out = tmp;
		vram_bytes += added;
		return 0;
	}

	/* S-slot FP32 device window of one per-expert bias tensor [d_out, n_experts]. */
	int alloc_expert_bias_slots(const TensorView *tv, uint32_t d_out, uint32_t exp_end,
	                            uint32_t slots, void *&out_buf, uint64_t &vram_bytes)
	{
		if (!tv)
			return 0;
		if (d_out == 0u || slots == 0u || tv->ndims < 2u || tv->dims[0] != d_out ||
		    tv->dims[1] < exp_end ||
		    (tv->type != GgmlType::F32 && tv->type != GgmlType::F16 &&
		     tv->type != GgmlType::BF16))
			return -EINVAL;
		const size_t bytes = static_cast<size_t>(slots) * d_out * sizeof(float);
		void *buf = alloc_dev(bytes);
		if (!buf)
			return -ENOMEM;
		free_dev(out_buf);
		out_buf = buf;
		vram_bytes += bytes;
		return 0;
	}

	int upload_conv1d_transposed(const TensorView *conv,
				     uint32_t channels,
				     uint32_t conv_k,
				     void *&out_buf)
	{
		std::vector<float> conv_ordered;
		int rc = load_conv1d_f32_from_store(active_store_, conv, conv_k, channels,
						    upload_scratch_, conv_ordered);
		if (rc != 0)
			return rc;
		void *buf = nullptr;
		rc = upload_raw_dev_rc(conv_ordered.data(), conv_ordered.size() * sizeof(float), buf);
		if (rc != 0)
			return rc;
		out_buf = buf;
		return 0;
	}

	void release_weight(HipWeight &w)
	{
		for (uint32_t p = 0u; p < kMaxWeightPlanes; p++)
			free_dev(w.bufs[p]);
		w = HipWeight{};
	}

	void release_expert_weight(HipExpertWeight &w)
	{
		for (uint32_t p = 0u; p < kMaxWeightPlanes; p++)
			free_dev(w.bufs[p]);
		w = HipExpertWeight{};
	}

	void release_mhc(HipMhcWeights &hc)
	{
		free_dev(hc.norm_w);
		release_weight(hc.down);
		release_weight(hc.inject);
		release_weight(hc.down_inject);
		release_weight(hc.up);
		hc = HipMhcWeights{};
	}

	void release_glm5_hc(HipGlm5Hc &hc)
	{
		free_dev(hc.fn);
		free_dev(hc.base);
		free_dev(hc.scale);
		hc = HipGlm5Hc{};
	}

	void release_layer_weights(HipLayerWeights &lw)
	{
		free_dev(lw.attn_norm_w);
		free_dev(lw.ffn_norm_w);
		free_dev(lw.attn_norm_b);
		free_dev(lw.ffn_norm_b);
		free_dev(lw.attn_post_norm_w);
		free_dev(lw.attn_post_norm_b);
		free_dev(lw.ffn_post_norm_w);
		free_dev(lw.ffn_post_norm_b);
		release_mhc(lw.hc_attn);
		release_mhc(lw.hc_ffn);
		release_weight(lw.attn_q);
		release_weight(lw.attn_k);
		release_weight(lw.attn_v);
		release_weight(lw.attn_qkv_full);
		release_weight(lw.attn_output);
		free_dev(lw.attn_q_bias);
		free_dev(lw.attn_k_bias);
		free_dev(lw.attn_v_bias);
		free_dev(lw.attn_qkv_bias);
		free_dev(lw.attn_output_bias);
		free_dev(lw.attn_q_norm_w);
		free_dev(lw.attn_k_norm_w);
		free_dev(lw.attn_sinks);
		lw.has_fused_qkv = false;
		release_weight(lw.idx_q);
		release_weight(lw.idx_k);
		free_dev(lw.idx_q_norm_w);
		free_dev(lw.idx_k_norm_w);
		release_weight(lw.attn_qkv);
		release_weight(lw.attn_gate);
		release_weight(lw.ssm_alpha);
		release_weight(lw.ssm_beta);
		release_weight(lw.ssm_out);
		free_dev(lw.ssm_dt_bias);
		free_dev(lw.ssm_a);
		free_dev(lw.ssm_conv1d_w);
		free_dev(lw.ssm_norm_w);
		release_weight(lw.ssm_in);
		free_dev(lw.ssm_in_bias);
		free_dev(lw.ssm_conv1d_bias);
		free_dev(lw.ssm_d);
		free_dev(lw.ssm_out_bias);
		release_weight(lw.sc_in);
		release_weight(lw.sc_out);
		free_dev(lw.sc_in_bias);
		free_dev(lw.sc_conv_w);
		free_dev(lw.sc_conv_bias);
		free_dev(lw.sc_out_bias);
		release_weight(lw.moe_latent_down);
		release_weight(lw.moe_latent_up);
		free_dev(lw.moe_latent_down_bias);
		free_dev(lw.moe_latent_up_bias);
		release_weight(lw.ple_key);
		release_weight(lw.ple_value);
		free_dev(lw.ple_key_norm_w);
		free_dev(lw.ple_hidden_norm_w);
		free_dev(lw.ple_conv_norm_w);
		free_dev(lw.ple_conv1d_w);
		release_weight(lw.ffn_gate);
		release_weight(lw.ffn_up);
		release_weight(lw.ffn_down);
		release_weight(lw.ffn_gate_up);
		free_dev(lw.ffn_gate_up_bias);
		free_dev(lw.ffn_gate_bias);
		free_dev(lw.ffn_up_bias);
		free_dev(lw.ffn_down_bias);
		release_weight(lw.ffn_gate_inp);
		release_expert_weight(lw.ffn_gate_exps);
		release_expert_weight(lw.ffn_up_exps);
		release_expert_weight(lw.ffn_gate_up_exps);
		release_expert_weight(lw.ffn_down_exps);
		release_weight(lw.ffn_gate_shexp);
		release_weight(lw.ffn_up_shexp);
		release_weight(lw.ffn_down_shexp);
		free_dev(lw.ffn_gate_inp_shexp);
		release_weight(lw.mla_q);
		release_weight(lw.mla_q_a);
		release_weight(lw.mla_q_b);
		release_weight(lw.mla_kv_a);
		release_weight(lw.mla_kv_b);
		free_dev(lw.mla_q_a_norm_w);
		free_dev(lw.mla_kv_a_norm_w);
		free_dev(lw.mla_q_bias);
		free_dev(lw.mla_q_a_bias);
		free_dev(lw.mla_kv_a_bias);
		free_dev(lw.moe_router_bias);
		free_dev(lw.moe_gate_up_exps_bias);
		free_dev(lw.moe_gate_exps_bias);
		free_dev(lw.moe_up_exps_bias);
		free_dev(lw.moe_down_exps_bias);
		release_glm5_hc(lw.glm5_hc_attn);
		release_glm5_hc(lw.glm5_hc_ffn);
		release_weight(lw.kda_f_a);
		release_weight(lw.kda_f_b);
		release_weight(lw.kda_g_a);
		release_weight(lw.kda_g_b);
		release_weight(lw.kda_b);
		free_dev(lw.kda_a_log);
		free_dev(lw.kda_dt_bias);
		free_dev(lw.kda_o_norm);
		free_dev(lw.kda_conv);
		release_weight(lw.dsa_wq_b);
		release_weight(lw.dsa_wk);
		release_weight(lw.dsa_wproj);
		release_weight(lw.dsa_gate);
		free_dev(lw.dsa_k_norm_w);
		free_dev(lw.dsa_k_norm_b);
		free_dev(lw.dsa_ape);
		free_dev(lw.moe_router_scale);
		free_dev(lw.moe_per_expert_scale);
		free_dev(lw.ffn_pre_norm_2_w);
		free_dev(lw.ffn_post_norm_1_w);
		free_dev(lw.ffn_post_norm_2_w);
		release_weight(lw.gemma4_ple_inp_gate);
		release_weight(lw.gemma4_ple_proj);
		free_dev(lw.gemma4_ple_post_norm_w);
		lw.has_gemma4_ple = false;
		free_dev(lw.altup_correct_coef);
		free_dev(lw.altup_predict_coef);
		free_dev(lw.altup_correct_scale);
		free_dev(lw.altup_router_norm_w);
		release_weight(lw.altup_router);
		lw.has_altup = false;
		release_weight(lw.laurel_l);
		release_weight(lw.laurel_r);
		free_dev(lw.laurel_post_norm_w);
		lw.has_laurel = false;
		lw.ffn_sparsity_std_mul = -std::numeric_limits<float>::infinity();
		lw.layer_output_scale = 1.0f;
		lw.kv_source_layer = -1;
		lw.k_eq_v = false;
		lw.n_kv_heads = 0u;
		lw.head_dim = 0u;
	}

	void clear_weights()
	{
		invalidate_graphs();
		clear_lora_adapters();
		free_dev(lora_tmp_dev_);
		lora_tmp_bytes_ = 0u;
		weight_lora_keys_.clear();
		clear_dflash2();
		clear_eagle3();
		if (lm_head_aliased_) {
			lm_head_ = HipWeight{};
			lm_head_aliased_ = false;
		} else {
			release_weight(lm_head_);
		}
		clear_head_screen_weights();
		clear_head_screen_scratch();
		release_weight(token_embd_);
		for (HipWeight &w : altup_proj_)
			release_weight(w);
		altup_proj_.clear();
		for (HipWeight &w : altup_unembd_proj_)
			release_weight(w);
		altup_unembd_proj_.clear();
		free_dev(output_norm_w_);
		free_dev(output_norm_b_);
		free_dev(position_embd_);
		free_dev(token_type_embd_);
		free_dev(token_embd_norm_w_);
		free_dev(token_embd_norm_b_);
		position_rows_ = 0u;
		type_rows_ = 0u;
		enc_embed_extras_ = false;
		any_fused_gate_up_ = false;
		any_fused_qkv_ = false;
		release_mhc(hc_head_);
		free_dev(mla_inv_freq_buf_);
		free_dev(d_rope_inv_freq_);
		free_dev(mrope_axis_lut_buf_);
		free_dev(d_rope_inv_freq_local_);
		free_dev(d_qsa_rope_inv_freq_);
		rope_mscale_ = 1.0f;

		for (auto &lw : layers_)
			release_layer_weights(lw);
		layers_.clear();
		moe_cache_.reset();
		moe_wave_plan_.clear();
		moe_slice_ = ExpertSlice{};
		cached_store_ = nullptr;
		moe_cache_vram_bytes_ = 0u;
		moe_host_ids_.clear();
		moe_host_weights_.clear();
		moe_cpu_x_.clear();
		moe_cpu_out_.clear();
		moe_cpu_act_scratch_.clear();
		moe_bias_f32_.clear();
		moe_bias_scratch_.clear();
		moe_slice_scratch_.clear();
		moe_cold_plane_scratch_.clear();
		layer_start_         = 0u;
		layer_end_           = 0u;
		exp_start_           = 0u;
		exp_end_             = 0u;
		max_hc_low_rank_     = 0u;
		has_embed_           = false;
		has_head_            = false;
		has_any_full_        = false;
		has_any_linear_      = false;
		has_any_mamba2_ = false;
		has_any_shortconv_ = false;
		has_any_gate_        = false;
		has_any_moe_         = false;
		has_any_shexp_       = false;
		has_any_qsa_         = false;
		has_any_mla_         = false;
		has_any_ple_         = false;
		has_any_kda_         = false;
		has_any_dsa_         = false;
		experts_only_        = false;
		min_qsa_kpool_       = 0u;
		max_d_ff_            = 0u;
		max_d_ff_shared_     = 0u;
		state_coord_.reset_all_metadata();
		h_nextn_tokens_        = 0u;
		last_hidden_tokens_    = 0u;
		mtp_h_tokens_          = 0u;
		rec_history_enabled_   = false;
		rec_history_max_slots_ = 0u;
		free_dev(mtp_h_buf_);
		mtp_h_cap_           = 0u;

		ple_table_.clear();
		ple_table_shard_scratch_.clear();
		ple_table_scale_     = 1.0f;
		has_gemma4_ple_ = false;
		gemma4_ple_tok_embd_ = TensorView{};
		gemma4_ple_host_embed_ = TensorView{};
		gemma4_ple_model_proj_layers_.clear();
		gemma4_ple_proj_norm_w_.clear();
		gemma4_ple_view_cache_.clear();
		gemma4_ple_owned_blobs_.clear();
		gemma4_ple_owned_views_.clear();
		gemma4_ple_tokens_ = 0u;
		gemma4_ple_pending_ = false;

		free_dev(mtp_.enorm_w);
		free_dev(mtp_.hnorm_w);
		free_dev(mtp_.head_norm_w);
		release_weight(mtp_.eh_proj);
		release_mhc(mtp_.hc_head);
		release_layer_weights(mtp_.layer);
		mtp_ = HipMtpWeights{};
	}

	void release_layer_state(HipLayerState &st)
	{
		free_dev(st.k_cache);
		free_dev(st.v_cache);
		free_dev(st.k_pool);
		free_dev(st.v_pool);
		free_dev(st.idx_k_raw);
		free_dev(st.idx_k_pool);
		free_dev(st.dsa_idx);
		free_dev(st.dsa_pool);
		free_dev(st.conv_state);
		free_dev(st.delta_s);
		free_dev(st.snap_conv_state);
		free_dev(st.snap_delta_s);
		free_dev(st.hist_conv);
		free_dev(st.hist_s);
		free_dev(st.ple_conv_state);
		free_dev(st.snap_ple_conv_state);
		free_dev(st.hist_ple_conv);
		st = HipLayerState{};
	}

	bool range_has_full_attn(uint32_t layer_start, uint32_t layer_end) const
	{
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			if (layer_kind_has_kv(layers_[idx].kind) && cfg_.layer_owns_kv(l) &&
			    state_coord_.layer_swa_ring_blocks(idx) == 0u)
				return true;
		}
		return false;
	}

	/* A multi-token chunk must fit every owned SWA ring that is smaller than the full context. */
	int validate_swa_ring_chunk(uint32_t layer_start, uint32_t layer_end,
	                            uint32_t n_tokens) const
	{
		if (!state_coord_.has_swa_ring() || n_tokens == 0u || max_seq_len_ == 0u)
			return 0;
		const uint32_t max_blocks = KvBlockPool::blocks_for_tokens(max_seq_len_);
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			if (idx >= states_.size())
				continue;
			const HipLayerState &st = states_[idx];
			if (st.ring_blocks == 0u || st.sliding_window == 0u ||
			    st.ring_blocks >= max_blocks)
				continue;
			if (KvBlockPool::swa_ring_blocks_for(st.sliding_window, max_seq_len_,
			                                     n_tokens) > st.ring_blocks)
				return -EINVAL;
		}
		return 0;
	}

	int sync_block_tables()
	{
		auto &pool = state_coord_.kv_pool();
		if (!state_coord_.has_paged_kv() || !pool.any_dirty())
			return 0;
		if (!block_table_buf_)
			return -EINVAL;
		if (block_table_pending_) {
			int rc = sync();
			if (rc != 0)
				return rc;
		}
		const uint32_t *src = pool.block_table_data();
		const size_t total_entries = pool.block_table_count();
		if (host_block_table_.size() != total_entries)
			host_block_table_.resize(total_entries, kInvalidKvBlock);
		const uint32_t stride = pool.max_blocks_per_slot();
		for (uint32_t s = 0u; s < pool.max_slots(); s++) {
			uint32_t lo = 0u, hi = 0u;
			if (!pool.slot_dirty_range(s, lo, hi))
				continue;
			const size_t off   = static_cast<size_t>(s) * stride + lo;
			const size_t bytes = static_cast<size_t>(hi - lo) * sizeof(uint32_t);
			std::memcpy(host_block_table_.data() + off, src + off, bytes);
			int rc = memcpy_async(ptr_add_bytes(block_table_buf_, off * sizeof(uint32_t)),
					      host_block_table_.data() + off,
					      bytes, kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			block_table_pending_ = true;
		}
		pool.clear_dirty();
		return 0;
	}

	int upload_batch_meta(const uint32_t *slot_ids,
			      const uint32_t *positions,
			      uint32_t n_items)
	{
		if (n_items == 0u)
			return 0;
		if (!slot_ids || !positions || n_items > kMaxVerifyBatchItems)
			return -EINVAL;
		const size_t bytes = static_cast<size_t>(n_items) * sizeof(uint32_t);
		const bool   mrope = cfg_.has_mrope();
		uint32_t     rope_pos[kMaxVerifyBatchItems];
		if (mrope) {
			for (uint32_t i = 0u; i < n_items; i++)
				rope_pos[i] = rope_position(slot_ids[i], positions[i]);
		}
		if (batch_meta_cached_n_ == n_items &&
		    std::memcmp(host_batch_slots_, slot_ids, bytes) == 0 &&
		    std::memcmp(host_batch_positions_, positions, bytes) == 0 &&
		    (!mrope || std::memcmp(host_batch_rope_positions_, rope_pos, bytes) == 0)) {
			return 0;
		}
		if (batch_meta_pending_) {
			int rc = sync();
			if (rc != 0) {
				batch_meta_cached_n_ = 0u;
				return rc;
			}
		}
		batch_meta_cached_n_ = 0u;
		std::memcpy(host_batch_slots_, slot_ids, bytes);
		std::memcpy(host_batch_positions_, positions, bytes);
		int rc = memcpy_async(batch_slots_buf_, host_batch_slots_, bytes, kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		batch_meta_pending_ = true;
		rc = memcpy_async(batch_positions_buf_, host_batch_positions_, bytes, kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		if (mrope) {
			if (!batch_rope_positions_buf_) {
				batch_rope_positions_buf_ =
					alloc_zero_dev(static_cast<size_t>(kMaxVerifyBatchItems) * sizeof(uint32_t));
				if (!batch_rope_positions_buf_) {
					(void)sync();
					return -ENOMEM;
				}
			}
			std::memcpy(host_batch_rope_positions_, rope_pos, bytes);
			rc = memcpy_async(batch_rope_positions_buf_, host_batch_rope_positions_, bytes,
					  kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}
		batch_meta_cached_n_ = n_items;
		return 0;
	}

	void clear_state()
	{
		invalidate_graphs();
		for (auto &st : states_)
			release_layer_state(st);
		states_.clear();
		release_layer_state(mtp_state_);
		free_dev(block_table_buf_);
		free_dev(splitk_o_buf_);
		free_dev(splitk_ml_buf_);
		host_block_table_.clear();
		block_table_pending_ = false;
		splitk_max_items_    = 0u;
		mla_splitk_cap_      = 1u;
		ple_token_history_slots_.clear();
		max_seq_len_         = 0u;
		max_slots_           = 0u;
		h_nextn_tokens_      = 0u;
		last_hidden_tokens_  = 0u;
		mtp_h_tokens_        = 0u;
		batch_meta_cached_n_ = 0u;
		slot_mrope_delta_.clear();
		clear_pending_multimodal();
	}

	/* RoPE position of the token at KV row kv_pos of a slot; KV storage stays linear. */
	uint32_t rope_position(uint32_t slot_id, uint32_t kv_pos) const
	{
		const int64_t delta = slot_id < slot_mrope_delta_.size() ? slot_mrope_delta_[slot_id] : 0;
		return static_cast<uint32_t>(std::max<int64_t>(0, static_cast<int64_t>(kv_pos) + delta));
	}

	/* The multimodal kernels are resolved on first use, so text-only runs never touch them. */
	int resolve_multimodal_kernels()
	{
		static const KernelSpec kMmSpecs[] = {
			{"rope_apply_mrope",   &HipBackend::fn_rope_mrope_},
			{"inject_hidden_rows", &HipBackend::fn_inject_rows_},
			{"add_hidden_rows",    &HipBackend::fn_add_rows_},
		};
		for (const auto &spec : kMmSpecs) {
			hipFunction_t &fn = this->*(spec.slot);
			if (fn)
				continue;
			const int rc = get_kernel(spec.name, fn);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* Rows must be unique (the kernels write them concurrently) and inside the chunk. */
	static int validate_hidden_rows(uint32_t n_tokens, const uint32_t *rows, uint32_t n_rows)
	{
		if (n_rows > n_tokens)
			return -EINVAL;
		std::vector<uint8_t> seen(n_tokens, 0u);
		for (uint32_t i = 0u; i < n_rows; i++) {
			if (rows[i] >= n_tokens || seen[rows[i]] != 0u)
				return -EINVAL;
			seen[rows[i]] = 1u;
		}
		return 0;
	}

	/* Grows a persistent multimodal staging buffer; the old one is freed only once the stream is idle. */
	int ensure_mm_buf(void *&buf, size_t &cap, size_t bytes)
	{
		if (buf && cap >= bytes)
			return 0;
		if (buf) {
			int rc = sync();
			if (rc != 0)
				return rc;
			free_dev(buf);
			cap = 0u;
		}
		buf = alloc_dev(bytes);
		if (!buf)
			return -ENOMEM;
		cap = bytes;
		return 0;
	}

	/* Host-to-device copy that completes before returning, so the caller's memory may be released at once. */
	int upload_mm_sync(void *dst, const void *src, size_t bytes)
	{
		int rc = memcpy_async(dst, src, bytes, kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		return sync();
	}

	/* hidden[rows[r]] (all hc_mult streams) = / += emb[r] for r < n_rows, in stream order. */
	int launch_hidden_rows(hipFunction_t fn, void *hidden, const void *rows, const void *emb, uint32_t n_rows) const
	{
		const uint32_t d     = cfg_.d_model;
		const uint32_t hc    = std::max<uint32_t>(1u, cfg_.hc_mult);
		const uint64_t total = static_cast<uint64_t>(n_rows) * hc * d;
		if (total == 0u)
			return 0;
		return launch(fn, static_cast<unsigned int>((total + 255u) / 256u), 1u, 256u, 0u,
			      hidden, rows, emb, n_rows, d, hc);
	}

	int apply_deepstack(uint32_t layer, uint32_t n_tokens) const
	{
		const auto it = pending_deepstack_.find(layer);
		if (it == pending_deepstack_.end())
			return 0;
		if (it->second.n_tokens > n_tokens)
			return -EINVAL;
		return launch_hidden_rows(fn_add_rows_, hidden_buf_, it->second.rows, it->second.emb, it->second.n_rows);
	}

	/* 3D MRoPE rotation of n_tokens x n_heads vectors from the pending (t, h, w) coordinates. */
	int launch_rope_mrope(void *vec,
			      uint32_t n_tokens,
			      uint32_t n_heads,
			      uint32_t hd,
			      uint32_t rdim,
			      uint32_t neox,
			      const void *inv_freq,
			      float mscale) const
	{
		const uint32_t total = n_tokens * n_heads * (rdim >> 1);
		if (total == 0u)
			return 0;
		return launch(fn_rope_mrope_, (total + 255u) / 256u, 1u, 256u, 0u,
			      vec, mrope_pos_buf_, mrope_axis_lut_buf_, n_tokens, n_heads, hd, rdim,
			      inv_freq, mscale, neox);
	}

	void release_pending_deepstack(uint32_t layer)
	{
		auto it = pending_deepstack_.find(layer);
		if (it == pending_deepstack_.end())
			return;
		(void)sync(); /* a layer of the previous chunk may still read these buffers */
		free_dev(it->second.rows);
		free_dev(it->second.emb);
		pending_deepstack_.erase(it);
	}

	/* Drops the transient per-chunk multimodal inputs (3D MRoPE coordinates, SWA bidir spans, DeepStack residuals). */
	void clear_pending_multimodal()
	{
		pending_mrope_tokens_ = 0u;
		pending_bidir_tokens_ = 0u;
		if (pending_deepstack_.empty())
			return;
		(void)sync();
		for (auto &kv : pending_deepstack_) {
			free_dev(kv.second.rows);
			free_dev(kv.second.emb);
		}
		pending_deepstack_.clear();
	}

	void free_multimodal_buffers()
	{
		clear_pending_multimodal();
		free_dev(mrope_pos_buf_);
		free_dev(bidir_max_k_buf_);
		free_dev(mm_rows_buf_);
		free_dev(mm_emb_buf_);
		free_dev(batch_rope_positions_buf_);
		mrope_pos_cap_ = bidir_max_k_cap_ = mm_rows_cap_ = mm_emb_cap_ = 0u;
	}

	void free_history_buffers()
	{
		for (auto &st : states_) {
			free_dev(st.hist_conv);
			free_dev(st.hist_s);
			free_dev(st.hist_ple_conv);
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}
	}

	int alloc_history_buffers(uint32_t max_slots)
	{
		for (size_t idx = 0; idx < states_.size(); idx++) {
			auto &st = states_[idx];
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
			if (st.conv_bytes > 0u) {
				st.hist_conv = alloc_zero_dev(static_cast<size_t>(max_slots) * st.conv_bytes);
				if (!st.hist_conv) {
					free_history_buffers();
					return -ENOMEM;
				}
			}
			if (st.s_bytes > 0u) {
				st.hist_s = alloc_zero_dev(static_cast<size_t>(max_slots) * st.s_bytes);
				if (!st.hist_s) {
					free_history_buffers();
					return -ENOMEM;
				}
			}
			if (st.ple_conv_bytes > 0u) {
				st.hist_ple_conv = alloc_zero_dev(static_cast<size_t>(max_slots) * st.ple_conv_bytes);
				if (!st.hist_ple_conv) {
					free_history_buffers();
					return -ENOMEM;
				}
			}
		}
		return 0;
	}

	int alloc_layer_state(const HipLayerWeights &lw, HipLayerState &st,
			      uint32_t max_seq, uint32_t max_slots = 1u,
			      bool is_mtp = false,
			      size_t k_pool_bytes = 0u,
			      size_t v_pool_bytes = 0u,
			      RecurrentStateFormat live_state_fmt = RecurrentStateFormat::Fp32)
	{
		const size_t ns = static_cast<size_t>(max_slots);
		if (layer_kind_has_kv(lw.kind)) {
			if (is_mtp) {
				/* MLA keeps one compressed [c_kv | k_pe] row per token and no V cache. */
				const bool   latent    = cfg_.uses_mla();
				const size_t row_elems = latent ? static_cast<size_t>(cfg_.mla.kv_row_elems())
								: static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
				const size_t kv_bytes  = static_cast<size_t>(max_seq) * row_elems * sizeof(uint16_t);
				st.kv_bytes = kv_bytes;
				if (kv_bytes > 0u) {
					const size_t total_kv = ns * kv_bytes;
					st.k_cache = alloc_dev(total_kv);
					st.v_cache = latent ? nullptr : alloc_dev(total_kv);
					if (!st.k_cache || (!latent && !st.v_cache))
						return -ENOMEM;
					if (memset_async(st.k_cache, 0, total_kv) != 0 ||
					    (st.v_cache && memset_async(st.v_cache, 0, total_kv) != 0))
						return -EIO;
				}
			} else {
				st.k_pool_bytes = k_pool_bytes;
				st.v_pool_bytes = v_pool_bytes;
				if (k_pool_bytes > 0u) {
					st.k_pool = alloc_dev(k_pool_bytes);
					if (!st.k_pool)
						return -ENOMEM;
					if (memset_async(st.k_pool, 0, k_pool_bytes) != 0)
						return -EIO;
				}
				if (v_pool_bytes > 0u) {
					st.v_pool = alloc_dev(v_pool_bytes);
					if (!st.v_pool)
						return -ENOMEM;
					if (memset_async(st.v_pool, 0, v_pool_bytes) != 0)
						return -EIO;
				}
			}
			if (lw.has_qsa && lw.qsa_kpool > 0u && cfg_.indexer_head_dim > 0u) {
				st.idx_k_raw_bytes = static_cast<size_t>(max_seq) *
						     cfg_.indexer_head_dim * sizeof(float);
				const size_t max_blk = static_cast<size_t>(max_seq / lw.qsa_kpool) + 1u;
				st.idx_k_pool_bytes = max_blk * cfg_.indexer_head_dim * sizeof(float);
				const size_t total_raw  = ns * st.idx_k_raw_bytes;
				const size_t total_pool = ns * st.idx_k_pool_bytes;
				st.idx_k_raw  = alloc_dev(total_raw);
				st.idx_k_pool = alloc_dev(total_pool);
				if (!st.idx_k_raw || !st.idx_k_pool)
					return -ENOMEM;
				if (memset_async(st.idx_k_raw, 0, total_raw) != 0 ||
				    memset_async(st.idx_k_pool, 0, total_pool) != 0)
					return -EIO;
			}
			if (lw.has_dsa) {
				/* GLM-5.3 indexer: per-token [key | pool gate] rows (the state snapshot's wire format) and the pooled keys */
				const DsaIndexerParams &dp = cfg_.glm5.dsa;
				st.dsa_idx_bytes  = static_cast<size_t>(max_seq) * 2u * dp.head_dim * sizeof(float);
				st.dsa_pool_bytes = (static_cast<size_t>(max_seq / dp.kpool) + 2u) * dp.head_dim * sizeof(float);
				const size_t total_idx  = ns * st.dsa_idx_bytes;
				const size_t total_pool = ns * st.dsa_pool_bytes;
				st.dsa_idx  = alloc_dev(total_idx);
				st.dsa_pool = alloc_dev(total_pool);
				if (!st.dsa_idx || !st.dsa_pool)
					return -ENOMEM;
				if (memset_async(st.dsa_idx, 0, total_idx) != 0 || memset_async(st.dsa_pool, 0, total_pool) != 0)
					return -EIO;
				st.dsa_pooled.assign(ns, 0u);
			}
		} else if (layer_kind_is_ffn_only(lw.kind)) {
			/* MlpOnly / MoeOnly: stateless */
		} else {
			size_t s_elems = 0u;
			if (lw.kind == LayerKind::KdaLinearAttention) {
				st.conv_bytes = cfg_.glm5.kda.conv_state_elems() * sizeof(float);
				s_elems       = cfg_.glm5.kda.delta_state_elems();
			} else if (lw.kind == LayerKind::ShortConv) {
				const size_t sc_hist =
					(cfg_.shortconv_l_cache > 1u)
						? static_cast<size_t>(cfg_.shortconv_l_cache - 1u)
						: 0u;
				st.conv_bytes =
					static_cast<size_t>(cfg_.d_model) * sc_hist * sizeof(float);
			} else {
				const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
							 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
							 : 0u;
				st.conv_bytes = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist * sizeof(float);
				s_elems       = static_cast<size_t>(cfg_.ssm_val_heads) *
						cfg_.ssm_key_dim * cfg_.ssm_val_dim;
			}
			st.s_bytes = (s_elems > 0u) ? recurrent_state_bytes(live_state_fmt, s_elems) : 0u;
			if (st.conv_bytes > 0u) {
				const size_t total_conv = ns * st.conv_bytes;
				st.conv_state      = alloc_dev(total_conv);
				st.snap_conv_state = alloc_dev(st.conv_bytes);
				if (!st.conv_state || !st.snap_conv_state)
					return -ENOMEM;
				if (memset_async(st.conv_state, 0, total_conv) != 0 ||
				    memset_async(st.snap_conv_state, 0, st.conv_bytes) != 0)
					return -EIO;
			}
			if (st.s_bytes > 0u) {
				const size_t total_s = ns * st.s_bytes;
				st.delta_s      = alloc_dev(total_s);
				st.snap_delta_s = alloc_dev(st.s_bytes);
				if (!st.delta_s || !st.snap_delta_s)
					return -ENOMEM;
				if (memset_async(st.delta_s, 0, total_s) != 0 ||
				    memset_async(st.snap_delta_s, 0, st.s_bytes) != 0)
					return -EIO;
			}
		}

		if (lw.has_ple && lw.ple_conv1d_w && cfg_.ple_conv_kernel > 1u) {
			const size_t dil      = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
			const size_t hist_len = static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil;
			const size_t ch       = static_cast<size_t>(lw.ple_conv_streams) * cfg_.d_model;
			st.ple_conv_bytes     = ch * hist_len * sizeof(float);
			const size_t total_ple = ns * st.ple_conv_bytes;
			st.ple_conv_state      = alloc_dev(total_ple);
			st.snap_ple_conv_state = alloc_dev(st.ple_conv_bytes);
			if (!st.ple_conv_state || !st.snap_ple_conv_state)
				return -ENOMEM;
			if (memset_async(st.ple_conv_state, 0, total_ple) != 0 ||
			    memset_async(st.snap_ple_conv_state, 0, st.ple_conv_bytes) != 0)
				return -EIO;
		}
		return 0;
	}

	void reset_layer_state_range(HipLayerState &st, uint32_t slot_start, uint32_t slot_count)
	{
		const size_t ns = std::max<size_t>(1u, slot_count);
		auto zero_buf = [&](void *base, size_t per_slot_bytes) {
			if (base && per_slot_bytes > 0u)
				(void)memset_async(slot_ptr(base, slot_start, per_slot_bytes), 0, ns * per_slot_bytes);
		};
		zero_buf(st.k_cache, st.kv_bytes);
		zero_buf(st.v_cache, st.kv_bytes);
		if (st.ring_blocks > 0u) { /* a SWA ring is a per-slot slice of the layer's pool */
			zero_buf(st.k_pool, st.ring_k_slot_bytes);
			zero_buf(st.v_pool, st.ring_v_slot_bytes);
		}
		zero_buf(st.idx_k_raw, st.idx_k_raw_bytes);
		zero_buf(st.idx_k_pool, st.idx_k_pool_bytes);
		zero_buf(st.conv_state, st.conv_bytes);
		zero_buf(st.delta_s, st.s_bytes);
		zero_buf(st.ple_conv_state, st.ple_conv_bytes);
		for (size_t s = slot_start; s < static_cast<size_t>(slot_start) + ns && s < st.dsa_pooled.size(); s++)
			st.dsa_pooled[s] = 0u; /* the pooled keys are rebuilt from rows written after the reset */
		if (slot_start == 0u) {
			if (st.snap_conv_state && st.conv_bytes > 0u)
				(void)memset_async(st.snap_conv_state, 0, st.conv_bytes);
			if (st.snap_delta_s && st.s_bytes > 0u)
				(void)memset_async(st.snap_delta_s, 0, st.s_bytes);
			if (st.snap_ple_conv_state && st.ple_conv_bytes > 0u)
				(void)memset_async(st.snap_ple_conv_state, 0, st.ple_conv_bytes);
			st.hist_ssm_cursor = 0u;
			st.hist_ple_cursor = 0u;
		}
	}

	void reset_layer_state(HipLayerState &st, uint32_t n_slots = 1u)
	{
		reset_layer_state_range(st, 0u, n_slots);
	}

	void reset_layer_state_slot(HipLayerState &st, uint32_t slot_id)
	{
		reset_layer_state_range(st, slot_id, 1u);
	}

	void clear_token_scratch()
	{
		invalidate_graphs();
		free_dev(token_ids_buf_);
		free_dev(hidden_buf_);
		free_dev(x_norm_buf_);
		free_dev(proj_buf_);
		free_dev(h_nextn_buf_);
		free_dev(fused_qkv_buf_);
		free_dev(q_raw_buf_);
		free_dev(q_buf_);
		free_dev(gate_buf_);
		free_dev(k_buf_);
		free_dev(v_buf_);
		free_dev(attn_out_buf_);
		free_dev(enc_gu_buf_);
		free_dev(enc_type_ids_buf_);
		free_dev(hy_proj_buf_);
		free_dev(hy_conv_buf_);
		free_dev(hy_y_buf_);
		free_dev(moe_lat_in_buf_);
		free_dev(moe_lat_acc_buf_);
		free_dev(lin_qkv_buf_);
		free_dev(lin_qkv_conv_buf_);
		free_dev(lin_z_buf_);
		free_dev(lin_a_buf_);
		free_dev(lin_b_buf_);
		free_dev(lin_y_buf_);
		free_dev(dn_q_norm_buf_);
		free_dev(dn_k_norm_buf_);
		free_dev(dn_w_buf_);
		free_dev(dn_u_buf_);
		free_dev(dn_g_cum_buf_);
		free_dev(dn_y_raw_buf_);
		free_dev(ffn_gate_buf_);
		free_dev(ffn_up_buf_);
		free_dev(moe_logits_buf_);
		free_dev(moe_wave_tmp_buf_);
		free_dev(moe_exp_ids_buf_);
		free_dev(moe_exp_weights_buf_);
		free_dev(moe_ones_weights_buf_);
		free_dev(moe_scaled_x_buf_);
		free_dev(moe_slot_out_buf_);
		free_dev(moe_act_buf_);
		free_dev(moe_expert_offsets_buf_);
		free_dev(moe_sorted_tok_idx_buf_);
		free_dev(moe_tok_slot_map_buf_);
		free_dev(moe_tile_map_buf_);
		free_dev(moe_tile_count_buf_);
		free_dev(moe_sorted_x_buf_);
		free_dev(moe_sorted_weights_buf_);
		free_dev(moe_acc_i32_slab_.ptr);
		free_dev(moe_ovf_log_slab_.ptr);
		free_dev(moe_ovf_count_slab_.ptr);
		moe_acc_i32_slab_   = {};
		moe_ovf_log_slab_   = {};
		moe_ovf_count_slab_ = {};
		moe_l3_acc_dirty_   = false;
		moe_group_n_local_ = 0u;
		free_dev(shexp_gate_buf_);
		free_dev(shexp_up_buf_);
		free_dev(shexp_out_buf_);
		free_dev(mhc_xn_buf_);
		free_dev(mhc_lo_buf_);
		free_dev(mhc_fused_buf_);
		free_dev(mhc_inject_buf_);
		free_dev(mhc_gate_buf_);
		free_dev(qsa_q_buf_);
		free_dev(qsa_k_buf_);
		free_dev(qsa_scores_buf_);
		free_dev(qsa_sel_blocks_buf_);
		free_dev(qsa_sel_counts_buf_);
		free_dev(ple_emb_buf_);
		free_dev(ple_key_buf_);
		free_dev(ple_val_buf_);
		free_dev(ple_gated_buf_);
		free_dev(ple_conv_out_buf_);
		free_dev(gemma4_ple_buf_);
		free_dev(gemma4_ple_gate_buf_);
		free_dev(g3n_logits_buf_);
		free_dev(g3n_pred_buf_);
		free_dev(g3n_active_buf_);
		free_dev(g3n_attn_buf_);
		free_dev(g3n_tmp_buf_);
		free_dev(g3n_laurel_mid_buf_);
		free_dev(g3n_laurel_buf_);
		free_dev(parallel_dense_buf_);
		free_dev(par_norm_buf_);
		gemma4_ple_tokens_ = 0u;
		gemma4_ple_pending_ = false;
		free_dev(mtp_e_buf_);
		free_dev(mtp_h_norm_buf_);
		free_dev(mtp_eh_buf_);
		free_dev(mtp_hidden_buf_);
		free_dev(mla_q_buf_);
		free_dev(mla_qa_buf_);
		free_dev(mla_qan_buf_);
		free_dev(mla_kv_raw_buf_);
		free_dev(mla_attn_buf_);
		free_dev(mla_qabs_buf_);
		free_dev(mla_olat_buf_);
		free_dev(mla_ckv_buf_);
		free_dev(mla_kpe_buf_);
		free_dev(mla_kvb_buf_);
		free_dev(mla_ml_buf_);
		free_dev(glm5_hc_dots_buf_);
		free_dev(glm5_hc_sumsq_buf_);
		free_dev(kda_raw_buf_);
		free_dev(kda_conv_buf_);
		free_dev(kda_f_buf_);
		free_dev(kda_g_buf_);
		free_dev(kda_b_buf_);
		free_dev(kda_low_buf_);
		free_dev(kda_y_buf_);
		free_dev(kda_w_buf_);
		free_dev(kda_u_buf_);
		free_dev(kda_qd_buf_);
		free_dev(kda_kd_buf_);
		free_dev(kda_aq_buf_);
		free_dev(kda_gl_buf_);
		free_dev(dsa_ik_buf_);
		free_dev(dsa_ig_buf_);
		free_dev(dsa_iw_buf_);
		free_dev(dsa_iq_buf_);
		free_dev(dsa_scores_buf_);
		free_dev(dsa_sel_buf_);
		free_dev(dsa_cnt_buf_);
		free_dev(moe_lim_x_buf_);
		free_dev(moe_lim_g_buf_);
		free_dev(moe_lim_u_buf_);
		free_dev(moe_lim_rows_buf_);
		free_dev(moe_lim_w_buf_);
		scratch_tokens_ = 0u;
		scratch_d_ff_expert_ = 0u;
		h_nextn_tokens_ = 0u;
		last_hidden_tokens_ = 0u;
		qsa_scores_max_blk_ = 0u;
		qsa_sel_max_blk_    = 0u;
		mla_chunk_keys_     = 0u;
		kda_rows_           = 0u;
		dsa_scores_max_blk_ = 0u;
	}

	void clear_scratch()
	{
		clear_token_scratch();
		free_dev(mtp_h_buf_);
		mtp_h_cap_    = 0u;
		mtp_h_tokens_ = 0u;
		free_dev(logits_buf_);
		free_dev(wire_f16_buf_);
		clear_head_screen_scratch();
		free_dev(scope_res_buf_);
		free_dev(scope_steer_buf_);
		free_dev(lora_tmp_dev_);
		logits_cap_    = 0u;
		wire_f16_cap_  = 0u;
		scope_res_cap_ = 0u;
		scope_steer_cap_ = 0u;
		lora_tmp_bytes_ = 0u;
		host_token_ids_.clear();
		host_ple_emb_.clear();
		host_gemma4_ple_.clear();
		host_moe_ids_.clear();
		host_moe_weights_.clear();
		host_steer_buf_.clear();
		token_ids_pending_   = false;
		type_ids_pending_ = false;
		batch_meta_pending_  = false;
		batch_meta_cached_n_ = 0u;
		steer_pending_       = false;
		split_batched_ = false;
		split_pos_ = 0u;
		split_pre_hidden_.clear();
		split_batch_items_.clear();
	}

	int ensure_mtp_h_buf(uint32_t n_tokens, bool preserve)
	{
		const size_t need_bytes = static_cast<size_t>(n_tokens) * cfg_.residual_dim() * sizeof(float);
		if (need_bytes <= mtp_h_cap_ && mtp_h_buf_ != nullptr)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
		const size_t new_bytes = static_cast<size_t>(cap) * cfg_.residual_dim() * sizeof(float);
		void *new_buf = alloc_zero_dev(new_bytes);
		if (!new_buf)
			return -ENOMEM;

		if (preserve && mtp_h_buf_ && mtp_h_tokens_ > 0u) {
			const size_t copy_bytes = std::min(
				static_cast<size_t>(mtp_h_tokens_) * cfg_.residual_dim() * sizeof(float),
				std::min(mtp_h_cap_, new_bytes));
			if (copy_bytes > 0u) {
				rc = memcpy_async(new_buf, mtp_h_buf_, copy_bytes, kHipMemcpyDeviceToDevice);
				if (rc == 0)
					rc = sync();
				if (rc != 0) {
					free_dev(new_buf);
					return rc;
				}
			}
		}
		free_dev(mtp_h_buf_);
		mtp_h_buf_ = new_buf;
		mtp_h_cap_ = new_bytes;
		return 0;
	}

	int ensure_scratch(uint32_t n_tokens)
	{
		const size_t qsa_kpool = (min_qsa_kpool_ > 0u) ? min_qsa_kpool_ : cfg_.indexer_kpool;
		const size_t need_qsa_blk = (!experts_only_ && has_any_qsa_ && qsa_kpool > 0u)
					    ? (std::max<size_t>(max_seq_len_, cfg_.max_seq_len) / qsa_kpool + 2u)
					    : 0u;
		const size_t need_qsa_sel = (!experts_only_ && has_any_qsa_ && qsa_kpool > 0u)
					    ? std::max<size_t>(1u, static_cast<size_t>(cfg_.indexer_top_k) / qsa_kpool)
					    : 0u;
		const size_t need_dsa_blk = dsa_scratch_wanted()
					    ? (std::max<size_t>(max_seq_len_, cfg_.max_seq_len) / cfg_.glm5.dsa.kpool + 2u)
					    : 0u;
		const bool need_moe_scratch = has_any_moe_ || (mtp_.loaded && mtp_.layer.is_moe);
		uint32_t need_d_ff_exp = cfg_.d_ff_expert;
		if (need_moe_scratch) {
			for (const HipLayerWeights &lw : layers_)
				need_d_ff_exp = std::max(need_d_ff_exp, lw.moe_d_ff_expert);
			if (mtp_.loaded && mtp_.layer.is_moe)
				need_d_ff_exp = std::max(need_d_ff_exp, mtp_.layer.moe_d_ff_expert);
		}
		const size_t need_lora_bytes =
			lora_tmp_bytes_for_rank(max_active_lora_rank_, n_tokens);
		if (n_tokens <= scratch_tokens_ && x_norm_buf_ != nullptr &&
		    qsa_scores_max_blk_ >= need_qsa_blk && qsa_sel_max_blk_ >= need_qsa_sel &&
		    (!need_moe_scratch || scratch_d_ff_expert_ >= need_d_ff_exp) &&
		    (!need_moe_scratch || !cfg_.moe_scale_input ||
		     (moe_ones_weights_buf_ != nullptr && moe_scaled_x_buf_ != nullptr &&
		      (cfg_.n_experts_used <= 1u || moe_slot_out_buf_ != nullptr))) &&
		    (moe_tile_map_buf_ != nullptr || !moe_group_scratch_wanted()) &&
		    (!moe_group_scratch_wanted() || !cfg_.moe_scale_input ||
		     moe_sorted_weights_buf_ != nullptr) &&
		    (dn_q_norm_buf_ != nullptr || !dn_chunk_scratch_wanted()) &&
		    (mla_q_buf_ != nullptr || !mla_scratch_wanted()) &&
		    (mla_kvb_buf_ != nullptr || !mla_prefill_scratch_wanted()) &&
		    dsa_scores_max_blk_ >= need_dsa_blk &&
		    (kda_raw_buf_ != nullptr || !kda_scratch_wanted()) &&
		    (moe_lim_x_buf_ != nullptr || !moe_limit_scratch_wanted()) &&
		    (hy_proj_buf_ != nullptr || !hybrid_scratch_wanted()) &&
		    (moe_lat_in_buf_ != nullptr || moe_latent_max_dim() == 0u) &&
		    (enc_gu_buf_ != nullptr || !needs_fused_gate_up_buf()) &&
		    (fused_qkv_buf_ != nullptr || !needs_fused_qkv_buf()) &&
		    (enc_type_ids_buf_ != nullptr || !enc_type_ids_wanted()) &&
		    (gemma4_ple_buf_ != nullptr ||
		     !(!experts_only_ && has_gemma4_ple_ && !layers_.empty())) &&
		    (g3n_pred_buf_ != nullptr || !(!experts_only_ && cfg_.has_altup())) &&
		    (parallel_dense_buf_ != nullptr ||
		     !(!experts_only_ && cfg_.moe_parallel_dense && has_any_moe_)) &&
		    (par_norm_buf_ != nullptr || !(!experts_only_ && cfg_.parallel_attn_ffn &&
		                                   (!layers_.empty() || mtp_.loaded))))
			return ensure_lora_tmp_buf(need_lora_bytes);

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap = std::max<uint32_t>(128u, n_tokens);
		const size_t d = cfg_.d_model;
		const size_t res_d = cfg_.residual_dim();
		const size_t d_ff = (max_d_ff_ > 0u) ? max_d_ff_ : cfg_.max_d_ff();
		const uint32_t max_hd = cfg_.uses_mla() ? cfg_.head_dim : cfg_.max_head_dim();
		const uint32_t max_nkvh = cfg_.uses_mla() ? cfg_.n_kv_heads : cfg_.max_n_kv_heads();
		const size_t q_dim = static_cast<size_t>(cfg_.n_heads) * max_hd;
		const size_t kv_dim = static_cast<size_t>(max_nkvh) * max_hd;

		clear_token_scratch();

		x_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		proj_buf_   = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		if (!x_norm_buf_ || !proj_buf_)
			goto oom;

		if (!experts_only_) {
			token_ids_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(int32_t));
			hidden_buf_    = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!token_ids_buf_ || !hidden_buf_)
				goto oom;
			if (has_head_ && (cfg_.has_mtp() || cfg_.is_moe())) {
				h_nextn_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
				if (!h_nextn_buf_)
					goto oom;
			}
		}

		if (!experts_only_ && d_ff > 0u &&
		    (max_d_ff_ > 0u || cfg_.has_any_dense_ffn_layer()) &&
		    (!layers_.empty() || mtp_.loaded)) {
			ffn_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
			ffn_up_buf_   = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
			if (!ffn_gate_buf_ || !ffn_up_buf_)
				goto oom;
		}

		if (needs_fused_gate_up_buf()) {
			enc_gu_buf_ =
				alloc_dev(static_cast<size_t>(cap) * 2u * d_ff * sizeof(float));
			if (!enc_gu_buf_)
				goto oom;
		}
		if (needs_fused_qkv_buf()) {
			fused_qkv_buf_ = alloc_dev(static_cast<size_t>(cap) *
			                           (q_dim + 2u * kv_dim) * sizeof(float));
			if (!fused_qkv_buf_)
				goto oom;
		}
		if (enc_type_ids_wanted()) {
			enc_type_ids_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(int32_t));
			if (!enc_type_ids_buf_)
				goto oom;
		}

		if (need_moe_scratch) {
			const size_t top_k = std::max<uint32_t>(1u, cfg_.n_experts_used);
			const size_t d_ff_exp = need_d_ff_exp;
			moe_exp_ids_buf_     = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(int32_t));
			moe_exp_weights_buf_ = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(float));
			moe_act_buf_ = alloc_dev(static_cast<size_t>(cap) * top_k * d_ff_exp *
			                         sizeof(float));
			if (!moe_exp_ids_buf_ || !moe_exp_weights_buf_ || !moe_act_buf_)
				goto oom;
			if (moe_cache_.enabled()) {
				moe_wave_tmp_buf_ =
					alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
				if (!moe_wave_tmp_buf_)
					goto oom;
			}
			if (!experts_only_) {
				moe_logits_buf_ = alloc_dev(static_cast<size_t>(cap) * cfg_.n_experts * sizeof(float));
				if (!moe_logits_buf_)
					goto oom;
			}
			if (cfg_.moe_scale_input) {
				const size_t n_slots = static_cast<size_t>(cap) * top_k;
				moe_ones_weights_buf_ = alloc_dev(n_slots * sizeof(float));
				moe_scaled_x_buf_ = alloc_dev(n_slots * d * sizeof(float));
				if (top_k > 1u)
					moe_slot_out_buf_ = alloc_dev(n_slots * d * sizeof(float));
				if (!moe_ones_weights_buf_ || !moe_scaled_x_buf_ ||
				    (top_k > 1u && !moe_slot_out_buf_))
					goto oom;
				std::vector<float> ones(n_slots, 1.0f);
				rc = memcpy_async(moe_ones_weights_buf_, ones.data(),
				                  n_slots * sizeof(float), kHipMemcpyHostToDevice);
				if (rc == 0)
					rc = sync();
				if (rc != 0)
					goto oom;
			}
			if (moe_limit_scratch_wanted()) {
				/* clamped-SwiGLU experts run one at a time over the tokens routed to them (run_moe_limited_experts) */
				moe_lim_x_buf_ = alloc_dev(
					static_cast<size_t>(cap) *
					std::max<size_t>(d, moe_latent_max_dim()) * sizeof(float));
				moe_lim_g_buf_ = alloc_dev(static_cast<size_t>(cap) * 2u *
				                           d_ff_exp * sizeof(float));
				moe_lim_u_buf_ = alloc_dev(static_cast<size_t>(cap) * d_ff_exp *
				                           sizeof(float));
				moe_lim_rows_buf_ = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(uint32_t));
				moe_lim_w_buf_    = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(float));
				if (!moe_lim_x_buf_ || !moe_lim_g_buf_ || !moe_lim_u_buf_ || !moe_lim_rows_buf_ || !moe_lim_w_buf_)
					goto oom;
			}
		}

		/*
		 * Token-grouped MoE prefill scratch (see run_moe_grouped_experts). sorted_act reuses
		 * moe_act_buf_; sorted_out reuses moe_sorted_x_buf_ (the gate/up kernel has finished
		 * reading it by the time the down kernel writes, on the same stream).
		 */
		if (moe_group_scratch_wanted()) {
			const uint32_t top_k     = std::max<uint32_t>(1u, cfg_.n_experts_used);
			const uint32_t n_local   = exp_end_ - exp_start_;
			const size_t   n_slots   = static_cast<size_t>(cap) * top_k;
			const size_t   max_tiles = moe_max_group_tiles(cap, top_k, n_local, kMoeGroupTileM);
			moe_expert_offsets_buf_  = alloc_dev((static_cast<size_t>(n_local) + 1u) * sizeof(uint32_t));
			moe_sorted_tok_idx_buf_  = alloc_dev(n_slots * sizeof(uint32_t));
			moe_tok_slot_map_buf_    = alloc_dev(n_slots * sizeof(uint32_t));
			moe_tile_map_buf_        = alloc_dev(max_tiles * sizeof(MoeGroupTileDesc));
			moe_tile_count_buf_      = alloc_dev(sizeof(uint32_t));
			moe_sorted_x_buf_        = alloc_dev(n_slots * cfg_.d_model * sizeof(float));
			if (!moe_expert_offsets_buf_ || !moe_sorted_tok_idx_buf_ || !moe_tok_slot_map_buf_ ||
			    !moe_tile_map_buf_ || !moe_tile_count_buf_ || !moe_sorted_x_buf_)
				goto oom;
			moe_group_n_local_ = n_local;
			if (cfg_.moe_scale_input) {
				moe_sorted_weights_buf_ = alloc_dev(n_slots * sizeof(float));
				if (!moe_sorted_weights_buf_)
					goto oom;
			}
			if (cfg_.d_model >= 512u) {
				constexpr uint32_t kL3MaxTok = 32u;
				constexpr size_t   kOvfCap   = 262144u;
				constexpr size_t   kOvfBytes = kOvfCap * 16u; /* sizeof(HipMoeOvfEntry) */
				const size_t       acc_bytes = static_cast<size_t>(kL3MaxTok) * cfg_.d_model * sizeof(int32_t);
				/*
				 * Optional slabs: any failure rolls the whole set back and grouped MoE keeps the sorted_out +
				 * moe_ungroup_weighted_reduce path. alloc_zero_dev drains stream_ after each memset, so a
				 * rollback never frees a slab while a memset on it is still in flight.
				 */
				void *sw = moe_sorted_weights_buf_
				                   ? moe_sorted_weights_buf_
				                   : alloc_dev(n_slots * sizeof(float));
				void *acc = sw ? alloc_zero_dev(acc_bytes) : nullptr;
				void *ovf = acc ? alloc_dev(kOvfBytes) : nullptr;
				void *cnt = ovf ? alloc_zero_dev(sizeof(uint32_t)) : nullptr;
				if (cnt) {
					moe_sorted_weights_buf_ = sw;
					moe_acc_i32_slab_       = {acc, acc_bytes, true};
					moe_ovf_log_slab_       = {ovf, kOvfBytes, true};
					moe_ovf_count_slab_     = {cnt, sizeof(uint32_t), true};
				} else {
					if (sw != moe_sorted_weights_buf_)
						free_dev(sw);
					free_dev(acc);
					free_dev(ovf);
				}
			}
		}

		if (!experts_only_ && (has_any_shexp_ || (mtp_.loaded && mtp_.layer.has_shared_expert))) {
			const size_t d_sh = (max_d_ff_shared_ > 0u)
					    ? max_d_ff_shared_
					    : ((cfg_.d_ff_shared > 0u) ? cfg_.d_ff_shared : cfg_.d_ff_expert);
			shexp_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * d_sh * sizeof(float));
			shexp_up_buf_   = alloc_dev(static_cast<size_t>(cap) * d_sh * sizeof(float));
			shexp_out_buf_  = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			if (!shexp_gate_buf_ || !shexp_up_buf_ || !shexp_out_buf_)
				goto oom;
		}

		if (!experts_only_ && cfg_.is_glm5() && cfg_.has_mhc()) {
			const size_t rows = (2u + static_cast<size_t>(cfg_.hc_mult)) * cfg_.hc_mult;
			mhc_inject_buf_    = alloc_dev(static_cast<size_t>(cap) * glm5_mhc_inject_width(cfg_.hc_mult) * sizeof(float));
			glm5_hc_dots_buf_  = alloc_dev(static_cast<size_t>(cap) * rows * sizeof(float));
			glm5_hc_sumsq_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(float));
			if (!mhc_inject_buf_ || !glm5_hc_dots_buf_ || !glm5_hc_sumsq_buf_)
				goto oom;
		} else if (!experts_only_ && cfg_.has_mhc()) {
			const size_t lr = std::max<uint32_t>(1u, max_hc_low_rank_);
			mhc_xn_buf_     = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			mhc_lo_buf_     = alloc_dev(static_cast<size_t>(cap) * lr * sizeof(float));
			mhc_fused_buf_  = alloc_dev(static_cast<size_t>(cap) * (lr + cfg_.hc_mult) * sizeof(float));
			mhc_inject_buf_ = alloc_dev(static_cast<size_t>(cap) * cfg_.hc_mult * sizeof(float));
			mhc_gate_buf_   = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!mhc_xn_buf_ || !mhc_lo_buf_ || !mhc_fused_buf_ ||
			    !mhc_inject_buf_ || !mhc_gate_buf_)
				goto oom;
		}

		if (!experts_only_ && (has_any_full_ || mtp_.loaded) && !cfg_.uses_mla()) {
			const size_t q_raw_dim = has_any_gate_ ? (2u * q_dim) : q_dim;
			q_raw_buf_    = alloc_dev(static_cast<size_t>(cap) * q_raw_dim * sizeof(float));
			k_buf_        = alloc_dev(static_cast<size_t>(cap) * kv_dim * sizeof(float));
			v_buf_        = alloc_dev(static_cast<size_t>(cap) * kv_dim * sizeof(float));
			attn_out_buf_ = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
			if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_)
				goto oom;
			if (has_any_gate_) {
				q_buf_    = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
				gate_buf_ = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
				if (!q_buf_ || !gate_buf_)
					goto oom;
			}
		}

		if (mla_scratch_wanted()) {
			const MlaParams &mp  = cfg_.mla;
			const size_t     H   = cfg_.n_heads;
			const size_t     dq  = mp.qk_head_dim();
			const size_t     dv  = mp.v_head_dim;
			const size_t     kvl = mp.kv_lora_rank;
			mla_q_buf_      = alloc_dev(static_cast<size_t>(cap) * H * dq * sizeof(float));
			mla_kv_raw_buf_ = alloc_dev(static_cast<size_t>(cap) * mp.kv_row_elems() * sizeof(float));
			mla_attn_buf_   = alloc_dev(static_cast<size_t>(cap) * H * dv * sizeof(float));
			mla_qabs_buf_   = alloc_dev(static_cast<size_t>(mla_abs_items()) * H * kvl * sizeof(float));
			mla_olat_buf_   = alloc_dev(static_cast<size_t>(mla_abs_items()) * H * kvl * sizeof(float));
			if (!mla_q_buf_ || !mla_kv_raw_buf_ || !mla_attn_buf_ || !mla_qabs_buf_ || !mla_olat_buf_)
				goto oom;
			if (mp.q_lora_rank > 0u) {
				mla_qa_buf_  = alloc_dev(static_cast<size_t>(cap) * mp.q_lora_rank * sizeof(float));
				mla_qan_buf_ = alloc_dev(static_cast<size_t>(cap) * mp.q_lora_rank * sizeof(float));
				if (!mla_qa_buf_ || !mla_qan_buf_)
					goto oom;
			}
			if (mla_prefill_scratch_wanted()) {
				/* decompressed prefill: one bounded chunk of gathered latent rows and their per-head k_nope | v */
				const size_t keys = mla_prefill_chunk_keys();
				mla_ckv_buf_ = alloc_dev(keys * kvl * sizeof(float));
				mla_kpe_buf_ = alloc_dev(keys * std::max<size_t>(1u, mp.rope_dim()) * sizeof(float));
				mla_kvb_buf_ = alloc_dev(keys * H * (mp.qk_nope_head_dim + dv) * sizeof(float));
				mla_ml_buf_  = alloc_dev(static_cast<size_t>(cap) * H * 2u * sizeof(float));
				if (!mla_ckv_buf_ || !mla_kpe_buf_ || !mla_kvb_buf_ || !mla_ml_buf_)
					goto oom;
				mla_chunk_keys_ = static_cast<uint32_t>(keys);
			}
		}

		if (dsa_scratch_wanted()) {
			/* DSA indexer: per-token keys / gates / head weights of a call, plus one sparse group's queries, scores and selection */
			const DsaIndexerParams &dp = cfg_.glm5.dsa;
			const size_t id      = dp.head_dim;
			const size_t ih      = dp.n_heads;
			const size_t keep    = std::max<size_t>(1u, dp.topk / dp.kpool);
			const size_t max_blk = std::max<size_t>(16u, need_dsa_blk);
			dsa_ik_buf_     = alloc_dev(static_cast<size_t>(cap) * id * sizeof(float));
			dsa_ig_buf_     = alloc_dev(static_cast<size_t>(cap) * id * sizeof(float));
			dsa_iw_buf_     = alloc_dev(static_cast<size_t>(cap) * ih * sizeof(float));
			dsa_iq_buf_     = alloc_dev(static_cast<size_t>(kGlm5SparseItems) * ih * id * sizeof(float));
			dsa_scores_buf_ = alloc_dev(static_cast<size_t>(kGlm5SparseItems) * max_blk * sizeof(float));
			dsa_sel_buf_    = alloc_dev(static_cast<size_t>(kGlm5SparseItems) * keep * sizeof(uint32_t));
			dsa_cnt_buf_    = alloc_dev(static_cast<size_t>(kGlm5SparseItems) * sizeof(uint32_t));
			if (!dsa_ik_buf_ || !dsa_ig_buf_ || !dsa_iw_buf_ || !dsa_iq_buf_ || !dsa_scores_buf_ || !dsa_sel_buf_ ||
			    !dsa_cnt_buf_)
				goto oom;
			dsa_scores_max_blk_ = max_blk;
		}

		if (kda_scratch_wanted()) {
			/* KDA passes of kda_rows_ tokens: projections, convolved streams, gates, recurrence output, chunked WY scratch */
			const KdaParams &kp = cfg_.glm5.kda;
			const size_t W    = kp.width();
			const size_t H    = kp.num_heads;
			const size_t hd   = kp.head_dim;
			const size_t rows = (std::min<size_t>(cap, kKdaSubBatch) / kKdaChunkSize) * kKdaChunkSize;
			kda_raw_buf_  = alloc_dev(3u * rows * W * sizeof(float));
			kda_conv_buf_ = alloc_dev(3u * rows * W * sizeof(float));
			kda_f_buf_    = alloc_dev(rows * W * sizeof(float));
			kda_g_buf_    = alloc_dev(rows * W * sizeof(float));
			kda_b_buf_    = alloc_dev(rows * H * sizeof(float));
			kda_low_buf_  = alloc_dev(rows * hd * sizeof(float));
			kda_y_buf_    = alloc_dev(rows * W * sizeof(float));
			kda_w_buf_    = alloc_dev(H * rows * hd * sizeof(float));
			kda_u_buf_    = alloc_dev(H * rows * hd * sizeof(float));
			kda_qd_buf_   = alloc_dev(H * rows * hd * sizeof(float));
			kda_kd_buf_   = alloc_dev(H * rows * hd * sizeof(float));
			kda_aq_buf_   = alloc_dev(H * rows * kKdaChunkSize * sizeof(float));
			kda_gl_buf_   = alloc_dev(H * (rows / kKdaChunkSize) * hd * sizeof(float));
			if (!kda_raw_buf_ || !kda_conv_buf_ || !kda_f_buf_ || !kda_g_buf_ || !kda_b_buf_ || !kda_low_buf_ ||
			    !kda_y_buf_ || !kda_w_buf_ || !kda_u_buf_ || !kda_qd_buf_ || !kda_kd_buf_ || !kda_aq_buf_ ||
			    !kda_gl_buf_)
				goto oom;
			kda_rows_ = static_cast<uint32_t>(rows);
		}

		if (!experts_only_ && has_any_qsa_ && cfg_.indexer_n_heads > 0u && cfg_.indexer_head_dim > 0u) {
			const size_t max_blk = std::max<size_t>(256u, need_qsa_blk);
			const size_t max_sel = std::max<size_t>(1u, need_qsa_sel);
			qsa_q_buf_          = alloc_dev(static_cast<size_t>(cap) * cfg_.indexer_n_heads * cfg_.indexer_head_dim * sizeof(float));
			qsa_k_buf_          = alloc_dev(static_cast<size_t>(cap) * cfg_.indexer_head_dim * sizeof(float));
			qsa_scores_buf_     = alloc_dev(static_cast<size_t>(cap) * max_blk * sizeof(float));
			qsa_sel_blocks_buf_ = alloc_dev(static_cast<size_t>(cap) * max_sel * sizeof(uint32_t));
			qsa_sel_counts_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(uint32_t));
			if (!qsa_q_buf_ || !qsa_k_buf_ || !qsa_scores_buf_ ||
			    !qsa_sel_blocks_buf_ || !qsa_sel_counts_buf_)
				goto oom;
			qsa_scores_max_blk_ = max_blk;
			qsa_sel_max_blk_    = max_sel;
		}

		if (hybrid_scratch_wanted()) {
			/* Mamba-2 in_proj rows [z | xBC | dt] / ShortConv [B | C | x]; convolved xBC (reused for the gated norm); mixer y */
			const size_t in_w = std::max<size_t>(
				has_any_mamba2_ ? static_cast<size_t>(cfg_.ssm_inner_dim) +
							  cfg_.ssm_qkv_dim + cfg_.ssm_val_heads
						: 0u,
				has_any_shortconv_ ? 3u * d : 0u);
			const size_t conv_w =
				std::max<size_t>(has_any_mamba2_ ? cfg_.ssm_qkv_dim : 0u,
			                         has_any_shortconv_ ? d : 0u);
			const size_t y_w =
				std::max<size_t>(has_any_mamba2_ ? cfg_.ssm_inner_dim : 0u,
			                         has_any_shortconv_ ? d : 0u);
			hy_proj_buf_ = alloc_dev(static_cast<size_t>(cap) * in_w * sizeof(float));
			hy_conv_buf_ = alloc_dev(static_cast<size_t>(cap) * conv_w * sizeof(float));
			hy_y_buf_ = alloc_dev(static_cast<size_t>(cap) * y_w * sizeof(float));
			if (!hy_proj_buf_ || !hy_conv_buf_ || !hy_y_buf_)
				goto oom;
		}

		if (moe_latent_max_dim() > 0u) {
			const size_t lat = moe_latent_max_dim();
			moe_lat_in_buf_ = alloc_dev(static_cast<size_t>(cap) * lat * sizeof(float));
			moe_lat_acc_buf_ =
				alloc_dev(static_cast<size_t>(cap) * lat * sizeof(float));
			if (!moe_lat_in_buf_ || !moe_lat_acc_buf_)
				goto oom;
		}

		if (!experts_only_ && has_any_linear_) {
			const size_t qkv_d   = cfg_.ssm_qkv_dim;
			const size_t inner_d = cfg_.ssm_inner_dim;
			const size_t vh      = cfg_.ssm_val_heads;
			lin_qkv_buf_      = alloc_dev(static_cast<size_t>(cap) * qkv_d * sizeof(float));
			lin_qkv_conv_buf_ = alloc_dev(static_cast<size_t>(cap) * qkv_d * sizeof(float));
			lin_z_buf_        = alloc_dev(static_cast<size_t>(cap) * inner_d * sizeof(float));
			lin_a_buf_        = alloc_dev(static_cast<size_t>(cap) * vh * sizeof(float));
			lin_b_buf_        = alloc_dev(static_cast<size_t>(cap) * vh * sizeof(float));
			lin_y_buf_        = alloc_dev(static_cast<size_t>(cap) * inner_d * sizeof(float));
			if (!lin_qkv_buf_ || !lin_qkv_conv_buf_ || !lin_z_buf_ ||
			    !lin_a_buf_ || !lin_b_buf_ || !lin_y_buf_)
				goto oom;
		}

		if (dn_chunk_scratch_wanted()) {
			const size_t vh = cfg_.ssm_val_heads;
			const size_t kd = cfg_.ssm_key_dim;
			const size_t vd = cfg_.ssm_val_dim;
			dn_q_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * kd * sizeof(float));
			dn_k_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * vh * kd * sizeof(float));
			dn_w_buf_      = alloc_dev(static_cast<size_t>(cap) * vh * kd * sizeof(float));
			dn_u_buf_      = alloc_dev(static_cast<size_t>(cap) * vh * vd * sizeof(float));
			dn_g_cum_buf_  = alloc_dev(static_cast<size_t>(cap) * vh * sizeof(float));
			dn_y_raw_buf_  = alloc_dev(static_cast<size_t>(cap) * vh * vd * sizeof(float));
			if (!dn_q_norm_buf_ || !dn_k_norm_buf_ || !dn_w_buf_ ||
			    !dn_u_buf_ || !dn_g_cum_buf_ || !dn_y_raw_buf_)
				goto oom;
		}

		if (!experts_only_ && has_any_ple_) {
			const size_t n_pl = std::max<size_t>(1u, cfg_.ple_layers.size());
			const size_t edim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
			ple_emb_buf_      = alloc_dev(n_pl * static_cast<size_t>(cap) * edim * sizeof(float));
			ple_key_buf_      = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			ple_val_buf_      = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			ple_gated_buf_    = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			ple_conv_out_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!ple_emb_buf_ || !ple_key_buf_ || !ple_val_buf_ ||
			    !ple_gated_buf_ || !ple_conv_out_buf_)
				goto oom;
		}

		if (!experts_only_ && has_gemma4_ple_ && !layers_.empty()) {
			const size_t ple_d = cfg_.gemma4_ple_dim;
			gemma4_ple_buf_ = alloc_dev(static_cast<size_t>(cap) * layers_.size() *
			                            ple_d * sizeof(float));
			gemma4_ple_gate_buf_ =
				alloc_dev(static_cast<size_t>(cap) * ple_d * sizeof(float));
			if (!gemma4_ple_buf_ || !gemma4_ple_gate_buf_)
				goto oom;
		}

		if (!experts_only_ && cfg_.has_altup()) {
			const size_t p = cfg_.altup_num_inputs;
			g3n_logits_buf_ = alloc_dev(static_cast<size_t>(cap) * p * sizeof(float));
			g3n_pred_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			g3n_active_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			g3n_attn_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			g3n_tmp_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			g3n_laurel_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			g3n_laurel_mid_buf_ =
				alloc_dev(static_cast<size_t>(cap) *
			                  std::max<size_t>(1u, cfg_.laurel_rank) * sizeof(float));
			if (!g3n_logits_buf_ || !g3n_pred_buf_ || !g3n_active_buf_ ||
			    !g3n_attn_buf_ || !g3n_tmp_buf_ || !g3n_laurel_buf_ ||
			    !g3n_laurel_mid_buf_)
				goto oom;
		}

		if (!experts_only_ && cfg_.moe_parallel_dense && has_any_moe_) {
			parallel_dense_buf_ =
				alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			if (!parallel_dense_buf_)
				goto oom;
		}

		if (!experts_only_ && cfg_.parallel_attn_ffn && (!layers_.empty() || mtp_.loaded)) {
			par_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
			if (!par_norm_buf_)
				goto oom;
		}

		if (!experts_only_ && mtp_.loaded) {
			const size_t eh_in = std::max<size_t>({
				static_cast<size_t>(mtp_.eh_proj.K),
				static_cast<size_t>(cfg_.d_model) + mtp_.hnorm_dim,
				2u * res_d,
			});
			if (ensure_mtp_h_buf(cap, true) != 0)
				goto oom;
			mtp_e_buf_      = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			mtp_h_norm_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			mtp_eh_buf_     = alloc_dev(static_cast<size_t>(cap) * eh_in * sizeof(float));
			mtp_hidden_buf_ = alloc_dev(static_cast<size_t>(cap) * res_d * sizeof(float));
			if (!mtp_e_buf_ || !mtp_h_buf_ || !mtp_h_norm_buf_ ||
			    !mtp_eh_buf_ || !mtp_hidden_buf_)
				goto oom;
		}

		scratch_tokens_ = cap;
		scratch_d_ff_expert_ = need_moe_scratch ? need_d_ff_exp : 0u;
		if (max_active_lora_rank_ > 0u && ensure_lora_tmp_for_scratch() != 0)
			goto oom;
		return 0;

	oom:
		clear_token_scratch();
		return -ENOMEM;
	}

	int ensure_logits_buf(size_t needed_bytes)
	{
		if (needed_bytes <= logits_cap_ && logits_buf_ != nullptr)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		free_dev(logits_buf_);
		logits_cap_ = 0u;
		logits_buf_ = alloc_dev(needed_bytes);
		if (!logits_buf_)
			return -ENOMEM;
		logits_cap_ = needed_bytes;
		return 0;
	}

	int ensure_wire_f16_buf(size_t needed_bytes)
	{
		if (needed_bytes <= wire_f16_cap_ && wire_f16_buf_ != nullptr)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		free_dev(wire_f16_buf_);
		wire_f16_cap_ = 0u;
		wire_f16_buf_ = alloc_dev(needed_bytes);
		if (!wire_f16_buf_)
			return -ENOMEM;
		wire_f16_cap_ = needed_bytes;
		return 0;
	}

	int ensure_scope_res_buf(size_t needed_bytes)
	{
		if (needed_bytes <= scope_res_cap_ && scope_res_buf_ != nullptr)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		free_dev(scope_res_buf_);
		scope_res_cap_ = 0u;
		scope_res_buf_ = alloc_dev(needed_bytes);
		if (!scope_res_buf_)
			return -ENOMEM;
		scope_res_cap_ = needed_bytes;
		return 0;
	}

	int ensure_scope_steer_buf(size_t needed_bytes)
	{
		if (needed_bytes <= scope_steer_cap_ && scope_steer_buf_ != nullptr)
			return 0;

		int rc = sync_impl();
		if (rc != 0)
			return rc;

		free_dev(scope_steer_buf_);
		scope_steer_cap_ = 0u;
		scope_steer_buf_ = alloc_dev(needed_bytes);
		if (!scope_steer_buf_)
			return -ENOMEM;
		scope_steer_cap_ = needed_bytes;
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Per-layer, mHC, QSA, PLE, MoE & MTP weight loaders                 */
	/* ------------------------------------------------------------------ */

	int upload_mhc_block(const MhcWeightManifest &m, HipMhcWeights &out)
	{
		release_mhc(out);
		int rc = upload_f32_tensor(m.norm, cfg_.residual_dim(), out.norm_w);
		if (rc != 0)
			goto fail;
		if (m.is_fused) {
			if ((rc = upload_matrix_weight(*m.down_inject, out.down_inject)) != 0)
				goto fail;
			out.is_fused = true;
		} else {
			if ((rc = upload_matrix_weight(*m.down, out.down)) != 0)
				goto fail;
			if (m.has_inject && (rc = upload_matrix_weight(*m.inject, out.inject)) != 0)
				goto fail;
			out.is_fused = false;
		}
		if ((rc = upload_matrix_weight(*m.up, out.up)) != 0)
			goto fail;
		out.low_rank = m.low_rank;
		out.valid    = true;
		return 0;
	fail:
		release_mhc(out);
		return rc;
	}

	int upload_moe_weights(const MoeWeightManifest &m, HipLayerWeights &lw)
	{
		lw.is_moe = true;
		lw.exp_start = m.exp_start;
		lw.exp_end = m.exp_end;
		lw.moe_d_ff_expert = m.d_ff_expert;

		int rc = 0;
		if (m.router && (rc = upload_matrix_weight(*m.router, lw.ffn_gate_inp)) != 0)
			return rc;
		if (m.router_bias &&
		    (rc = upload_f32_tensor(m.router_bias, cfg_.n_experts, lw.moe_router_bias)) != 0)
			return rc;
		if (m.router_scale && (rc = upload_f32_tensor(m.router_scale, cfg_.d_model,
		                                              lw.moe_router_scale)) != 0)
			return rc;
		if (m.per_expert_scale &&
		    (rc = upload_f32_tensor(m.per_expert_scale, cfg_.n_experts,
		                            lw.moe_per_expert_scale)) != 0)
			return rc;
		if (m.ffn_pre_norm_2 && (rc = upload_f32_tensor(m.ffn_pre_norm_2, cfg_.d_model,
		                                                lw.ffn_pre_norm_2_w)) != 0)
			return rc;
		if (m.ffn_post_norm_1 && (rc = upload_f32_tensor(m.ffn_post_norm_1, cfg_.d_model,
		                                                 lw.ffn_post_norm_1_w)) != 0)
			return rc;
		if (m.ffn_post_norm_2 && (rc = upload_f32_tensor(m.ffn_post_norm_2, cfg_.d_model,
		                                                 lw.ffn_post_norm_2_w)) != 0)
			return rc;

		const uint32_t d_in = (m.latent_dim > 0u) ? m.latent_dim : cfg_.d_model;
		/* ExpertSlice::cache_slots: the MTP layer always stays fully resident (it is not part of the cached layer range). */
		const uint32_t n_local = (m.exp_end > m.exp_start) ? (m.exp_end - m.exp_start) : 0u;
		const uint32_t slots = moe_slice_.cache_slots;
		const bool cached = !uploading_mtp_layer_ && slots > 0u && slots < n_local;
		if (cached && (cfg_.is_inkling2() || m.non_gated || m.latent_dim > 0u))
			return -ENOTSUP; /* HIP slot cache does not support Inkling 2 SiTU or non-gated/latent MoE */
		if (m.latent_dim > 0u) {
			if (!m.latent_down || !m.latent_up)
				return -EINVAL;
			lw.moe_latent_dim = m.latent_dim;
			if ((rc = upload_matrix_weight(*m.latent_down, lw.moe_latent_down)) != 0 ||
			    (rc = upload_matrix_weight(*m.latent_up, lw.moe_latent_up)) != 0)
				return rc;
			if (m.latent_down_bias &&
			    (rc = upload_f32_tensor(m.latent_down_bias, m.latent_dim,
			                            lw.moe_latent_down_bias)) != 0)
				return rc;
			/* An experts_only worker serves the bare up projection; the primary adds the bias once. */
			if (!experts_only_ && m.latent_up_bias &&
			    (rc = upload_f32_tensor(m.latent_up_bias, cfg_.d_model,
			                            lw.moe_latent_up_bias)) != 0)
				return rc;
		}
		uint64_t cache_bytes = 0u;
		const auto place_experts = [&](const TensorView &tv, HipExpertWeight &out) {
			return cached ? alloc_expert_cache_slots(tv, m.exp_start, m.exp_end, slots,
			                                         out, cache_bytes)
			              : upload_expert_slice(tv, m.exp_start, m.exp_end, out);
		};
		const auto place_bias = [&](const TensorView *tv, uint32_t d_out, void *&out) {
			return cached ? alloc_expert_bias_slots(tv, d_out, m.exp_end, slots, out,
			                                        cache_bytes)
			              : upload_expert_bias_slice(tv, d_out, m.exp_start, m.exp_end,
			                                         out);
		};

		if (m.non_gated) {
			if ((rc = upload_expert_slice(*m.up_exps, m.exp_start, m.exp_end,
			                              lw.ffn_up_exps)) != 0)
				return rc;
			lw.moe_non_gated = true;
			lw.moe_fused_gate_up = false;
			if (m.up_exps_bias && (rc = upload_expert_bias_slice(
						       m.up_exps_bias, m.d_ff_expert, m.exp_start,
						       m.exp_end, lw.moe_up_exps_bias)) != 0)
				return rc;
		} else if (m.fused_gate_up) {
			if ((rc = place_experts(*m.gate_up_exps, lw.ffn_gate_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = true;
			if (m.gate_up_exps_bias &&
			    (rc = place_bias(m.gate_up_exps_bias, 2u * m.d_ff_expert,
			                     lw.moe_gate_up_exps_bias)) != 0)
				return rc;
		} else {
			if ((rc = place_experts(*m.gate_exps, lw.ffn_gate_exps)) != 0 ||
			    (rc = place_experts(*m.up_exps, lw.ffn_up_exps)) != 0)
				return rc;
			if (m.exp_end > m.exp_start && lw.ffn_gate_exps.format != lw.ffn_up_exps.format)
				return -ENOTSUP;
			lw.moe_fused_gate_up = false;
			if (m.gate_exps_bias && (rc = place_bias(m.gate_exps_bias, m.d_ff_expert,
			                                         lw.moe_gate_exps_bias)) != 0)
				return rc;
			if (m.up_exps_bias && (rc = place_bias(m.up_exps_bias, m.d_ff_expert,
			                                       lw.moe_up_exps_bias)) != 0)
				return rc;
		}
		if ((rc = place_experts(*m.down_exps, lw.ffn_down_exps)) != 0)
			return rc;
		if (m.down_exps_bias &&
		    (rc = place_bias(m.down_exps_bias, d_in, lw.moe_down_exps_bias)) != 0)
			return rc;

		if (cached) {
			rc = moe_cache_.configure_layer(lw.layer_index, m.exp_start, m.exp_end,
			                                slots);
			if (rc != 0)
				return rc;
			cached_store_ = active_store_;
			moe_cache_vram_bytes_ += cache_bytes;
			moe_cache_.set_vram_bytes(moe_cache_vram_bytes_);
			lw.moe_cached = true;
			lw.moe_cache_slots = slots;
			if (m.fused_gate_up) {
				lw.tv_moe_gate_up = *m.gate_up_exps;
			} else {
				lw.tv_moe_gate = *m.gate_exps;
				lw.tv_moe_up = *m.up_exps;
			}
			lw.tv_moe_down = *m.down_exps;
			if (m.gate_up_exps_bias) {
				lw.tv_moe_gate_up_bias = *m.gate_up_exps_bias;
				lw.has_tv_moe_gate_up_bias = true;
			}
			if (m.gate_exps_bias) {
				lw.tv_moe_gate_bias = *m.gate_exps_bias;
				lw.has_tv_moe_gate_bias = true;
			}
			if (m.up_exps_bias) {
				lw.tv_moe_up_bias = *m.up_exps_bias;
				lw.has_tv_moe_up_bias = true;
			}
			if (m.down_exps_bias) {
				lw.tv_moe_down_bias = *m.down_exps_bias;
				lw.has_tv_moe_down_bias = true;
			}
			/* The registry kernels index the slot window; the real expert range stays with moe_cache_. */
			lw.exp_start = 0u;
			lw.exp_end = slots;
		}

		if (m.has_shared_expert) {
			if (m.shared_non_gated) {
				if ((rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
					return rc;
				lw.shared_non_gated = true;
			} else if (m.shared_fused_gate_up) {
				if ((rc = upload_matrix_split_rows(*m.shared_gate_up, m.d_ff_shared, m.d_ff_shared,
								   lw.ffn_gate_shexp, lw.ffn_up_shexp)) != 0)
					return rc;
			} else {
				if ((rc = upload_matrix_weight(*m.shared_gate, lw.ffn_gate_shexp)) != 0 ||
				    (rc = upload_matrix_weight(*m.shared_up, lw.ffn_up_shexp)) != 0)
					return rc;
			}
			if ((rc = upload_matrix_weight(*m.shared_down, lw.ffn_down_shexp)) != 0)
				return rc;
			if (m.shared_gate_inp &&
			    (rc = upload_f32_tensor(m.shared_gate_inp, cfg_.d_model, lw.ffn_gate_inp_shexp)) != 0)
				return rc;
			lw.has_shared_expert = true;
		}
		return 0;
	}

	/*
	 * kv_b for the MLA kernels: one dense FP32 matrix [n_heads * (nope + v)][kv_lora_rank] whose rows are,
	 * per head, the W_UK rows followed by the W_UV rows. Whatever the checkpoint's quantization (or split
	 * k_b / v_b storage), it is dequantized once through the format-agnostic ModelStore loader; the same
	 * matrix drives the absorbed projections and the decompression matmul (an F32 HipWeight).
	 */
	int upload_mla_kv_b_dense(const MlaAttnWeightManifest &m, HipWeight &out)
	{
		const MlaParams &p     = cfg_.mla;
		const size_t     heads = cfg_.n_heads;
		const size_t     nope  = p.qk_nope_head_dim;
		const size_t     dv    = p.v_head_dim;
		const size_t     kvl   = p.kv_lora_rank;
		const size_t     rows  = heads * (nope + dv);
		if (rows == 0u || kvl == 0u || rows > std::numeric_limits<uint32_t>::max() ||
		    kvl > std::numeric_limits<uint32_t>::max() / sizeof(float))
			return -EINVAL;

		std::vector<float> dense;
		int rc = 0;
		if (!m.split_kv_b) {
			rc = load_tensor_f32_from_store(active_store_, m.kv_b, upload_scratch_, dense);
			if (rc != 0)
				return rc;
			if (dense.size() != rows * kvl)
				return -EINVAL;
		} else {
			/* k_b is [H][kv_lora][nope] (the transpose of W_UK); v_b is [H][v][kv_lora] (W_UV). */
			std::vector<float> raw;
			rc = load_tensor_f32_from_store(active_store_, m.k_b, upload_scratch_, raw);
			if (rc != 0)
				return rc;
			if (raw.size() != heads * kvl * nope)
				return -EINVAL;
			dense.assign(rows * kvl, 0.0f);
			for (size_t h = 0u; h < heads; h++)
				for (size_t j = 0u; j < kvl; j++)
					for (size_t i = 0u; i < nope; i++)
						dense[(h * (nope + dv) + i) * kvl + j] = raw[(h * kvl + j) * nope + i];
			rc = load_tensor_f32_from_store(active_store_, m.v_b, upload_scratch_, raw);
			if (rc != 0)
				return rc;
			if (raw.size() != heads * dv * kvl)
				return -EINVAL;
			for (size_t h = 0u; h < heads; h++)
				std::memcpy(dense.data() + (h * (nope + dv) + nope) * kvl, raw.data() + h * dv * kvl,
					    dv * kvl * sizeof(float));
		}

		HipWeight tmp{};
		tmp.type             = GgmlType::F32;
		tmp.n_planes         = 1u;
		tmp.K                = static_cast<uint32_t>(kvl);
		tmp.R                = static_cast<uint32_t>(rows);
		tmp.plane_dtypes[0]  = PlaneDtype::RawBlock;
		tmp.plane_layouts[0] = PlaneLayout::RowMajor;
		tmp.row_bytes[0]     = static_cast<uint32_t>(kvl * sizeof(float));
		tmp.plane_bytes[0]   = dense.size() * sizeof(float);
		rc = upload_raw_dev_rc(dense.data(), tmp.plane_bytes[0], tmp.bufs[0]);
		if (rc != 0)
			return rc;
		release_weight(out);
		out = tmp;
		return 0;
	}

	/* DeepSeek-family MLA projections: matrices through the quant registry, norms / biases as FP32, kv_b dense. */
	int upload_mla_attention(const MlaAttnWeightManifest &m, HipLayerWeights &lw)
	{
		const MlaParams &p     = cfg_.mla;
		const size_t     q_dim = static_cast<size_t>(cfg_.n_heads) * p.qk_head_dim();
		int rc = 0;

		lw.is_mla     = true;
		lw.mla_q_lora = m.has_q_lora;
		if (m.has_q_lora) {
			if ((rc = upload_matrix_weight(*m.q_a, lw.mla_q_a)) != 0 ||
			    (rc = upload_matrix_weight(*m.q_b, lw.mla_q_b)) != 0 ||
			    (rc = upload_f32_tensor(m.q_a_norm, p.q_lora_rank, lw.mla_q_a_norm_w)) != 0)
				return rc;
			if (m.q_a_bias && (rc = upload_f32_tensor(m.q_a_bias, p.q_lora_rank, lw.mla_q_a_bias)) != 0)
				return rc;
		} else {
			if ((rc = upload_matrix_weight(*m.q, lw.mla_q)) != 0)
				return rc;
			if (m.q_bias && (rc = upload_f32_tensor(m.q_bias, q_dim, lw.mla_q_bias)) != 0)
				return rc;
		}
		if ((rc = upload_matrix_weight(*m.kv_a, lw.mla_kv_a)) != 0 ||
		    (rc = upload_matrix_weight(*m.output, lw.attn_output)) != 0 ||
		    (rc = upload_f32_tensor(m.kv_a_norm, p.kv_lora_rank, lw.mla_kv_a_norm_w)) != 0)
			return rc;
		if (m.kv_a_bias && (rc = upload_f32_tensor(m.kv_a_bias, p.kv_row_elems(), lw.mla_kv_a_bias)) != 0)
			return rc;
		if (m.output_bias && (rc = upload_f32_tensor(m.output_bias, cfg_.d_model, lw.attn_output_bias)) != 0)
			return rc;
		return upload_mla_kv_b_dense(m, lw.mla_kv_b);
	}

	/* GLM-5.3 generalized mHC site: fn, base and scale as FP32 (read by glm5_hc_mix_dot / glm5_hc_pre). */
	int upload_glm5_hc(const Glm5HcWeightManifest &m, HipGlm5Hc &out)
	{
		const size_t hc = cfg_.hc_mult;
		release_glm5_hc(out);
		int rc = upload_f32_tensor(m.fn, (2u + hc) * hc * hc * cfg_.d_model, out.fn);
		if (rc == 0)
			rc = upload_f32_tensor(m.base, (2u + hc) * hc, out.base);
		if (rc == 0)
			rc = upload_f32_tensor(m.scale, 3u, out.scale);
		if (rc != 0) {
			release_glm5_hc(out);
			return rc;
		}
		out.valid = true;
		return 0;
	}

	/*
	 * GLM-5.3 Kimi Delta Attention projections: matrices through the quant registry (q / k / v / output reuse the attention
	 * slots), a_log / dt_bias / o_norm as FP32 and the q | k | v convolution taps as one [3 * width][kernel] FP32 matrix.
	 */
	int upload_kda_attention(const KdaAttnWeightManifest &a, HipLayerWeights &lw)
	{
		const KdaParams &kp = cfg_.glm5.kda;
		const uint32_t   W  = kp.width();
		const uint32_t   K  = kp.conv_kernel;
		if (!a.q || !a.k || !a.v || !a.f_a || !a.f_b || !a.g_a || !a.g_b || !a.b || !a.output)
			return -EINVAL;
		int rc = 0;
		if ((rc = upload_matrix_weight(*a.q, lw.attn_q)) != 0 || (rc = upload_matrix_weight(*a.k, lw.attn_k)) != 0 ||
		    (rc = upload_matrix_weight(*a.v, lw.attn_v)) != 0 || (rc = upload_matrix_weight(*a.f_a, lw.kda_f_a)) != 0 ||
		    (rc = upload_matrix_weight(*a.f_b, lw.kda_f_b)) != 0 ||
		    (rc = upload_matrix_weight(*a.g_a, lw.kda_g_a)) != 0 ||
		    (rc = upload_matrix_weight(*a.g_b, lw.kda_g_b)) != 0 || (rc = upload_matrix_weight(*a.b, lw.kda_b)) != 0 ||
		    (rc = upload_matrix_weight(*a.output, lw.attn_output)) != 0 ||
		    (rc = upload_f32_tensor(a.a_log, kp.num_heads, lw.kda_a_log)) != 0 ||
		    (rc = upload_f32_tensor(a.dt_bias, W, lw.kda_dt_bias)) != 0 ||
		    (rc = upload_f32_tensor(a.o_norm, kp.head_dim, lw.kda_o_norm)) != 0)
			return rc;

		std::vector<float> conv;
		if (a.fused_conv) {
			rc = load_conv1d_f32_from_store(active_store_, a.conv, K, 3u * W, upload_scratch_, conv);
			if (rc != 0)
				return rc;
		} else {
			const TensorView *parts[3] = {a.q_conv, a.k_conv, a.v_conv};
			for (const TensorView *cv : parts) {
				std::vector<float> part;
				rc = load_conv1d_f32_from_store(active_store_, cv, K, W, upload_scratch_, part);
				if (rc != 0)
					return rc;
				conv.insert(conv.end(), part.begin(), part.end());
			}
		}
		if (conv.size() != static_cast<size_t>(3u) * W * K)
			return -EINVAL;
		return upload_raw_dev_rc(conv.data(), conv.size() * sizeof(float), lw.kda_conv);
	}

	/*
	 * GLM-5.3 DSA indexer: wq_b / wk / weights_proj (and, for blocks of several keys, the key-pool gate) through the quant
	 * registry; k_norm, its bias and the key-pool position bias as FP32. An uncompressed indexer (kpool == 1) pools a one-key
	 * block as the key itself and ships neither pool tensor, so none is loaded.
	 */
	int upload_dsa_indexer(const DsaIndexerWeightManifest &d, HipLayerWeights &lw)
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		if (!lw.mla_q_lora || !d.wq_b || !d.wk || !d.weights_proj || !d.k_norm)
			return -EINVAL; /* the indexer reads the normalized q_a latent */
		if (dp.kpool > 1u && (!d.pool_gate || !d.pool_ape))
			return -EINVAL; /* blocks of several keys are pooled by the gate and the position bias */
		int rc = 0;
		if ((rc = upload_matrix_weight(*d.wq_b, lw.dsa_wq_b)) != 0 ||
		    (rc = upload_matrix_weight(*d.wk, lw.dsa_wk)) != 0 ||
		    (rc = upload_matrix_weight(*d.weights_proj, lw.dsa_wproj)) != 0 ||
		    (rc = upload_f32_tensor(d.k_norm, dp.head_dim, lw.dsa_k_norm_w)) != 0)
			return rc;
		if (d.k_norm_bias && (rc = upload_f32_tensor(d.k_norm_bias, dp.head_dim, lw.dsa_k_norm_b)) != 0)
			return rc;
		if (dp.kpool > 1u) {
			if ((rc = upload_matrix_weight(*d.pool_gate, lw.dsa_gate)) != 0 ||
			    (rc = upload_f32_tensor(d.pool_ape, static_cast<size_t>(dp.kpool) * dp.head_dim, lw.dsa_ape)) != 0)
				return rc;
		}
		lw.has_dsa = true;
		return 0;
	}

	/* Mamba-2 mixer weights: matrices through the quant registry, vectors FP32, conv taps [channel][tap] like the oracle. */
	int upload_mamba2(const Mamba2WeightManifest &a, HipLayerWeights &lw)
	{
		const size_t in_proj_dim = static_cast<size_t>(cfg_.ssm_inner_dim) +
		                           cfg_.ssm_qkv_dim + cfg_.ssm_val_heads;
		int rc = 0;
		if ((rc = upload_matrix_weight(*a.in_proj, lw.ssm_in)) != 0 ||
		    (rc = upload_matrix_weight(*a.out, lw.ssm_out)) != 0 ||
		    (rc = upload_f32_tensor(a.dt_bias, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
		    (rc = upload_f32_tensor(a.ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
		    (rc = upload_f32_tensor(a.ssm_d, cfg_.ssm_val_heads, lw.ssm_d)) != 0 ||
		    (rc = upload_f32_tensor(a.norm, cfg_.ssm_inner_dim, lw.ssm_norm_w)) != 0 ||
		    (rc = upload_conv1d_transposed(a.conv1d, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel,
		                                   lw.ssm_conv1d_w)) != 0)
			return rc;
		if (a.in_proj_bias &&
		    (rc = upload_f32_tensor(a.in_proj_bias, in_proj_dim, lw.ssm_in_bias)) != 0)
			return rc;
		if (a.conv1d_bias && (rc = upload_f32_tensor(a.conv1d_bias, cfg_.ssm_qkv_dim,
		                                             lw.ssm_conv1d_bias)) != 0)
			return rc;
		if (a.out_bias &&
		    (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.ssm_out_bias)) != 0)
			return rc;
		return 0;
	}

	/* LFM2 ShortConv weights. */
	int upload_shortconv(const ShortConvWeightManifest &a, HipLayerWeights &lw)
	{
		const size_t three_d = 3u * static_cast<size_t>(cfg_.d_model);
		int rc = 0;
		if ((rc = upload_matrix_weight(*a.in_proj, lw.sc_in)) != 0 ||
		    (rc = upload_matrix_weight(*a.out, lw.sc_out)) != 0 ||
		    (rc = upload_conv1d_transposed(a.conv, cfg_.d_model, cfg_.shortconv_l_cache,
		                                   lw.sc_conv_w)) != 0)
			return rc;
		if (a.in_proj_bias &&
		    (rc = upload_f32_tensor(a.in_proj_bias, three_d, lw.sc_in_bias)) != 0)
			return rc;
		if (a.conv_bias &&
		    (rc = upload_f32_tensor(a.conv_bias, cfg_.d_model, lw.sc_conv_bias)) != 0)
			return rc;
		if (a.out_bias &&
		    (rc = upload_f32_tensor(a.out_bias, cfg_.d_model, lw.sc_out_bias)) != 0)
			return rc;
		return 0;
	}

	int upload_layer(const LayerWeightManifest &m, HipLayerWeights &lw)
	{
		lw.kind = m.kind;
		lw.layer_index = m.layer_index;
		const uint32_t layer_hd = cfg_.head_dim_for_layer(m.layer_index);
		const uint32_t layer_nkvh = cfg_.n_kv_heads_for_layer(m.layer_index);
		lw.n_kv_heads = layer_nkvh;
		lw.head_dim = layer_hd;
		lw.kv_source_layer = cfg_.kv_source_layer(m.layer_index);
		lw.k_eq_v = cfg_.layer_k_eq_v(m.layer_index);
		if (m.experts_only) {
			/* Leading dense layers hold no experts for a worker to serve. */
			return m.moe.present ? upload_moe_weights(m.moe, lw) : 0;
		}

		int rc = 0;
		if (m.hc_attn.valid) {
			if ((rc = upload_mhc_block(m.hc_attn, lw.hc_attn)) != 0)
				return rc;
		} else {
			if (m.attn_norm && (rc = upload_f32_tensor(m.attn_norm, cfg_.d_model,
			                                           lw.attn_norm_w)) != 0)
				return rc;
			if (m.attn_norm_bias &&
			    (rc = upload_f32_tensor(m.attn_norm_bias, cfg_.d_model,
			                            lw.attn_norm_b)) != 0)
				return rc;
			if (m.attn_post_norm &&
			    (rc = upload_f32_tensor(m.attn_post_norm, cfg_.d_model,
			                            lw.attn_post_norm_w)) != 0)
				return rc;
			if (m.attn_post_norm_bias &&
			    (rc = upload_f32_tensor(m.attn_post_norm_bias, cfg_.d_model,
			                            lw.attn_post_norm_b)) != 0)
				return rc;
		}
		if (m.hc_ffn.valid) {
			if ((rc = upload_mhc_block(m.hc_ffn, lw.hc_ffn)) != 0)
				return rc;
		} else {
			if (m.ffn_norm &&
			    (rc = upload_f32_tensor(m.ffn_norm, cfg_.d_model, lw.ffn_norm_w)) != 0)
				return rc;
			if (m.ffn_norm_bias &&
			    (rc = upload_f32_tensor(m.ffn_norm_bias, cfg_.d_model,
			                            lw.ffn_norm_b)) != 0)
				return rc;
			if (m.ffn_post_norm &&
			    (rc = upload_f32_tensor(m.ffn_post_norm, cfg_.d_model,
			                            lw.ffn_post_norm_w)) != 0)
				return rc;
			if (m.ffn_post_norm_bias &&
			    (rc = upload_f32_tensor(m.ffn_post_norm_bias, cfg_.d_model,
			                            lw.ffn_post_norm_b)) != 0)
				return rc;
		}
		if (m.glm5_hc_attn.valid) {
			/* GLM-5.3: the generalized mHC mixes and collapses the streams, then the usual norms run on the collapsed row */
			if ((rc = upload_glm5_hc(m.glm5_hc_attn, lw.glm5_hc_attn)) != 0 ||
			    (rc = upload_glm5_hc(m.glm5_hc_ffn, lw.glm5_hc_ffn)) != 0)
				return rc;
		}

		if (m.ple.present) {
			if ((rc = upload_matrix_weight(*m.ple.key, lw.ple_key)) != 0 ||
			    (rc = upload_matrix_weight(*m.ple.value, lw.ple_value)) != 0)
				return rc;
			lw.ple_key_streams       = m.ple.key_streams;
			lw.ple_conv_streams      = m.ple.conv_streams;
			lw.ple_k_norm_per_stream = m.ple.key_norm_per_stream;
			lw.ple_h_norm_per_stream = m.ple.hidden_norm_per_stream;
			lw.ple_c_norm_per_stream = m.ple.conv_norm_per_stream;
			lw.ple_layer_idx         = m.ple.ple_layer_idx;
			if (m.ple.key_norm &&
			    (rc = upload_f32_tensor(m.ple.key_norm, static_cast<size_t>(m.ple.key_norm->nelements()),
						    lw.ple_key_norm_w)) != 0)
				return rc;
			if (m.ple.hidden_norm &&
			    (rc = upload_f32_tensor(m.ple.hidden_norm, static_cast<size_t>(m.ple.hidden_norm->nelements()),
						    lw.ple_hidden_norm_w)) != 0)
				return rc;
			if (m.ple.conv_norm &&
			    (rc = upload_f32_tensor(m.ple.conv_norm, static_cast<size_t>(m.ple.conv_norm->nelements()),
						    lw.ple_conv_norm_w)) != 0)
				return rc;
			if (m.ple.conv1d &&
			    (rc = upload_conv1d_transposed(m.ple.conv1d, m.ple.conv_streams * cfg_.d_model,
							   cfg_.ple_conv_kernel, lw.ple_conv1d_w)) != 0)
				return rc;
			lw.has_ple = true;
		}

		if (m.kda_attn.present) {
			if ((rc = upload_kda_attention(m.kda_attn, lw)) != 0)
				return rc;
		} else if (cfg_.uses_mla()) {
			if ((rc = upload_mla_attention(m.mla_attn, lw)) != 0)
				return rc;
			if (m.dsa_indexer.present && (rc = upload_dsa_indexer(m.dsa_indexer, lw)) != 0)
				return rc;
			if (m.kind == LayerKind::DsaMla && !lw.has_dsa)
				return -EINVAL; /* a DSA layer without its indexer cannot select keys */
		} else if (m.kind == LayerKind::FullAttention) {
			lw.has_output_gate = m.full_attn.has_output_gate;
			if (m.full_attn.qkv) {
				if (cfg_.is_bidirectional()) {
					/* Fused Wqkv / bias (ModernBERT): split into the Q, K and V projections. */
					const uint32_t qd = cfg_.n_heads * cfg_.head_dim;
					const uint32_t kvd = cfg_.n_kv_heads * cfg_.head_dim;
					const uint32_t rows[3] = {qd, kvd, kvd};
					HipWeight *const outs[3] = {&lw.attn_q, &lw.attn_k,
					                            &lw.attn_v};
					if ((rc = upload_matrix_row_ranges(*m.full_attn.qkv, rows,
					                                   3u, outs)) != 0 ||
					    (rc = upload_matrix_weight(*m.full_attn.output,
					                               lw.attn_output)) != 0)
						return rc;
					if (m.full_attn.qkv_bias) {
						const size_t counts[3] = {qd, kvd, kvd};
						void **const bias_outs[3] = {&lw.attn_q_bias,
						                             &lw.attn_k_bias,
						                             &lw.attn_v_bias};
						if ((rc = upload_f32_split_ranges(
							     m.full_attn.qkv_bias, counts, 3u,
							     bias_outs)) != 0)
							return rc;
					}
				} else {
					/* Causal decoder fused QKV (Phi-3 / Phi-4): keep fused weight & split activation rows. */
					if ((rc = upload_matrix_weight(*m.full_attn.qkv,
					                               lw.attn_qkv_full)) != 0 ||
					    (rc = upload_matrix_weight(*m.full_attn.output,
					                               lw.attn_output)) != 0)
						return rc;
					if (m.full_attn.qkv_bias &&
					    (rc = upload_f32_tensor(
						     m.full_attn.qkv_bias,
						     static_cast<size_t>(
							     m.full_attn.qkv_bias->nelements()),
						     lw.attn_qkv_bias)) != 0)
						return rc;
					lw.has_fused_qkv = true;
					any_fused_qkv_ = true;
				}
			} else {
				if ((rc = upload_matrix_weight(*m.full_attn.q, lw.attn_q)) != 0 ||
				    (rc = upload_matrix_weight(*m.full_attn.output,
				                               lw.attn_output)) != 0)
					return rc;
				if (m.full_attn.k &&
				    (rc = upload_matrix_weight(*m.full_attn.k, lw.attn_k)) != 0)
					return rc;
				if (m.full_attn.v &&
				    (rc = upload_matrix_weight(*m.full_attn.v, lw.attn_v)) != 0)
					return rc;
			}
			if (m.full_attn.q_bias &&
			    (rc = upload_f32_tensor(m.full_attn.q_bias, static_cast<size_t>(m.full_attn.q_bias->nelements()),
						    lw.attn_q_bias)) != 0)
				return rc;
			if (m.full_attn.k_bias &&
			    (rc = upload_f32_tensor(m.full_attn.k_bias, static_cast<size_t>(m.full_attn.k_bias->nelements()),
						    lw.attn_k_bias)) != 0)
				return rc;
			if (m.full_attn.v_bias &&
			    (rc = upload_f32_tensor(m.full_attn.v_bias, static_cast<size_t>(m.full_attn.v_bias->nelements()),
						    lw.attn_v_bias)) != 0)
				return rc;
			if (m.full_attn.output_bias &&
			    (rc = upload_f32_tensor(m.full_attn.output_bias, cfg_.d_model, lw.attn_output_bias)) != 0)
				return rc;
			const size_t q_norm_elems =
				(cfg_.qk_norm_full_dim || cfg_.qk_norm_per_head_layernorm)
					? (static_cast<size_t>(cfg_.n_heads) * layer_hd)
					: layer_hd;
			const size_t k_norm_elems =
				(cfg_.qk_norm_full_dim || cfg_.qk_norm_per_head_layernorm)
					? (static_cast<size_t>(layer_nkvh) * layer_hd)
					: layer_hd;
			if (m.full_attn.q_norm &&
			    (rc = upload_f32_tensor(m.full_attn.q_norm, q_norm_elems,
			                            lw.attn_q_norm_w)) != 0)
				return rc;
			if (m.full_attn.k_norm &&
			    (rc = upload_f32_tensor(m.full_attn.k_norm, k_norm_elems,
			                            lw.attn_k_norm_w)) != 0)
				return rc;
			if (m.full_attn.sinks &&
			    (rc = upload_f32_tensor(m.full_attn.sinks, cfg_.n_heads,
			                            lw.attn_sinks)) != 0)
				return rc;
			if (m.full_attn.qsa.present) {
				if (m.full_attn.qsa.fused_qk) {
					const uint64_t idx_q_out = static_cast<uint64_t>(cfg_.indexer_n_heads) *
								   cfg_.indexer_head_dim;
					if (idx_q_out > std::numeric_limits<uint32_t>::max())
						return -EINVAL;
					if ((rc = upload_matrix_split_rows(*m.full_attn.qsa.idx_qk,
									   static_cast<uint32_t>(idx_q_out),
									   cfg_.indexer_head_dim, lw.idx_q, lw.idx_k)) != 0)
						return rc;
				} else {
					if ((rc = upload_matrix_weight(*m.full_attn.qsa.idx_q, lw.idx_q)) != 0 ||
					    (rc = upload_matrix_weight(*m.full_attn.qsa.idx_k, lw.idx_k)) != 0)
						return rc;
				}
				if (m.full_attn.qsa.idx_q_norm &&
				    (rc = upload_f32_tensor(m.full_attn.qsa.idx_q_norm, cfg_.indexer_head_dim,
							    lw.idx_q_norm_w)) != 0)
					return rc;
				if (m.full_attn.qsa.idx_k_norm &&
				    (rc = upload_f32_tensor(m.full_attn.qsa.idx_k_norm, cfg_.indexer_head_dim,
							    lw.idx_k_norm_w)) != 0)
					return rc;
				lw.has_qsa   = true;
				lw.qsa_kpool = m.full_attn.qsa.kpool;
			}
		} else if (m.kind == LayerKind::Mamba2) {
			if (!m.mamba2.present || (rc = upload_mamba2(m.mamba2, lw)) != 0)
				return m.mamba2.present ? rc : -EINVAL;
		} else if (m.kind == LayerKind::ShortConv) {
			if (!m.shortconv.present || (rc = upload_shortconv(m.shortconv, lw)) != 0)
				return m.shortconv.present ? rc : -EINVAL;
		} else if (layer_kind_is_ffn_only(m.kind)) {
			/* Nemotron-H MlpOnly / MoeOnly: the norm above is the whole mixer stage */
		} else {
			if (m.linear_attn.fused_qkvz) {
				if ((rc = upload_matrix_split_rows(*m.linear_attn.qkvz, cfg_.ssm_qkv_dim,
								   cfg_.ssm_inner_dim, lw.attn_qkv, lw.attn_gate)) != 0)
					return rc;
			} else {
				if ((rc = upload_matrix_weight(*m.linear_attn.qkv, lw.attn_qkv)) != 0 ||
				    (rc = upload_matrix_weight(*m.linear_attn.gate, lw.attn_gate)) != 0)
					return rc;
			}
			if (m.linear_attn.fused_ba) {
				if ((rc = upload_matrix_split_rows(*m.linear_attn.ba, cfg_.ssm_val_heads,
								   cfg_.ssm_val_heads, lw.ssm_beta, lw.ssm_alpha)) != 0)
					return rc;
			} else {
				if ((rc = upload_matrix_weight(*m.linear_attn.alpha, lw.ssm_alpha)) != 0 ||
				    (rc = upload_matrix_weight(*m.linear_attn.beta, lw.ssm_beta)) != 0)
					return rc;
			}
			if ((rc = upload_matrix_weight(*m.linear_attn.out, lw.ssm_out)) != 0 ||
			    (rc = upload_f32_tensor(m.linear_attn.dt_bias, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
			    (rc = upload_f32_tensor(m.linear_attn.ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
			    (rc = upload_f32_tensor(m.linear_attn.norm, cfg_.ssm_val_dim, lw.ssm_norm_w)) != 0 ||
			    (rc = upload_conv1d_transposed(m.linear_attn.conv1d, cfg_.ssm_qkv_dim,
							   cfg_.ssm_conv_kernel, lw.ssm_conv1d_w)) != 0)
				return rc;
		}

		if (m.moe.present) {
			if ((rc = upload_moe_weights(m.moe, lw)) != 0)
				return rc;
		}

		/* A single-sublayer mixer block (Nemotron-H Mamba-2 / attention) has no FFN sublayer */
		const bool has_ffn_sublayer =
			!cfg_.single_sublayer_blocks || layer_kind_is_ffn_only(m.kind);
		if (has_ffn_sublayer && (!m.moe.present || cfg_.moe_parallel_dense)) {
			const DenseFfnWeightManifest &fm = m.dense_ffn;
			if (fm.gate_up) {
				if ((rc = upload_matrix_weight(*fm.gate_up, lw.ffn_gate_up)) != 0)
					return rc;
				if (fm.gate_up_bias &&
				    (rc = upload_f32_tensor(fm.gate_up_bias, 0u,
				                            lw.ffn_gate_up_bias)) != 0)
					return rc;
				any_fused_gate_up_ = true;
			} else {
				if (fm.gate &&
				    (rc = upload_matrix_weight(*fm.gate, lw.ffn_gate)) != 0)
					return rc;
				if (fm.gate_bias && (rc = upload_f32_tensor(fm.gate_bias, 0u,
				                                            lw.ffn_gate_bias)) != 0)
					return rc;
				if ((rc = upload_matrix_weight(*fm.up, lw.ffn_up)) != 0)
					return rc;
				if (fm.up_bias &&
				    (rc = upload_f32_tensor(fm.up_bias, 0u, lw.ffn_up_bias)) != 0)
					return rc;
			}
			if ((rc = upload_matrix_weight(*fm.down, lw.ffn_down)) != 0)
				return rc;
			if (fm.down_bias &&
			    (rc = upload_f32_tensor(fm.down_bias, 0u, lw.ffn_down_bias)) != 0)
				return rc;
		}

		if (m.gemma4_ple.present) {
			if ((rc = upload_matrix_weight(*m.gemma4_ple.inp_gate,
			                               lw.gemma4_ple_inp_gate)) != 0 ||
			    (rc = upload_matrix_weight(*m.gemma4_ple.proj, lw.gemma4_ple_proj)) !=
			            0 ||
			    (rc = upload_f32_tensor(m.gemma4_ple.post_norm, cfg_.d_model,
			                            lw.gemma4_ple_post_norm_w)) != 0)
				return rc;
			lw.has_gemma4_ple = true;
		}
		if (m.altup.present) {
			const size_t p = cfg_.altup_num_inputs;
			if ((rc = upload_f32_tensor(m.altup.correct_coef, p * p,
			                            lw.altup_correct_coef)) != 0 ||
			    (rc = upload_f32_tensor(m.altup.predict_coef, p * p * p,
			                            lw.altup_predict_coef)) != 0 ||
			    (rc = upload_f32_tensor(m.altup.router_norm, cfg_.d_model,
			                            lw.altup_router_norm_w)) != 0 ||
			    (rc = upload_matrix_weight(*m.altup.router, lw.altup_router)) != 0)
				return rc;
			if (m.altup.correct_scale &&
			    (rc = upload_f32_tensor(m.altup.correct_scale, cfg_.d_model,
			                            lw.altup_correct_scale)) != 0)
				return rc;
			lw.has_altup = true;
		}
		if (m.laurel.present) {
			if ((rc = upload_matrix_weight(*m.laurel.linear_left, lw.laurel_l)) != 0 ||
			    (rc = upload_matrix_weight(*m.laurel.linear_right, lw.laurel_r)) != 0 ||
			    (rc = upload_f32_tensor(m.laurel.post_norm, cfg_.d_model,
			                            lw.laurel_post_norm_w)) != 0)
				return rc;
			lw.has_laurel = true;
		}
		if (m.layer_output_scale) {
			std::vector<float> sc;
			if ((rc = load_tensor_f32_from_store(active_store_, m.layer_output_scale,
			                                     upload_scratch_, sc)) != 0 ||
			    sc.empty())
				return rc != 0 ? rc : -EINVAL;
			lw.layer_output_scale = sc[0];
		}
		return 0;
	}

	/* Gemma 3n kernels (gemma3n_ops.hip): required only by a model that runs AltUp, Laurel or Gaussian Top-K. */
	int resolve_gemma3n_kernels(const ModelConfig &cfg, uint32_t layer_start,
	                            uint32_t layer_end)
	{
		bool needed = cfg.has_altup() || cfg.has_laurel();
		for (uint32_t l = layer_start; !needed && l < layer_end && l < cfg.n_layers; l++)
			needed = cfg.layer_has_activation_sparsity(l);
		if (!needed)
			return 0;
		static const KernelSpec kGemma3nSpecs[] = {
			{"altup_extract_stream_f32", &HipBackend::fn_g3n_extract_},
			{"altup_mag_norm_store_f32", &HipBackend::fn_g3n_mag_norm_},
			{"altup_predict_mix_f32", &HipBackend::fn_g3n_predict_},
			{"altup_correct_mix_f32", &HipBackend::fn_g3n_correct_},
			{"altup_ple_add_inactive_f32", &HipBackend::fn_g3n_ple_add_},
			{"laurel_combine_f32", &HipBackend::fn_g3n_laurel_},
			{"gaussian_topk_geglu_tanh_f32", &HipBackend::fn_g3n_topk_geglu_},
		};
		for (const auto &spec : kGemma3nSpecs) {
			const int rc = get_kernel(spec.name, this->*(spec.slot));
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* altup_proj / altup_unembd_proj: p - 1 [d_model -> d_model] matrices, stacked 3D (GGUF) or listed 2D (HF). */
	int upload_altup_set(const TensorView *stacked, const std::vector<const TensorView *> &list,
	                     std::vector<HipWeight> &out)
	{
		if (!stacked && list.empty())
			return 0;
		const uint32_t n_extra = cfg_.altup_num_inputs - 1u;
		if (!stacked && list.size() != n_extra)
			return -EINVAL;
		out.resize(n_extra);
		for (uint32_t k = 0u; k < n_extra; k++) {
			TensorView sliced = {};
			const TensorView *src = nullptr;
			if (stacked) {
				if (slice_weight_expert_2d(*stacked, k, 0u, stacked->dims[1],
				                           sliced) != 0)
					return -EINVAL;
				src = &sliced;
			} else {
				src = list[k];
			}
			if (!src)
				return -EINVAL;
			const int rc = upload_matrix_weight(*src, out[k]);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int upload_altup_projections(const AltUpWeightManifest &m)
	{
		int rc = upload_altup_set(m.proj_3d, m.proj_list, altup_proj_);
		if (rc == 0)
			rc = upload_altup_set(m.unembd_proj_3d, m.unembd_proj_list,
			                      altup_unembd_proj_);
		return rc;
	}

	int upload_mtp_block(const MtpWeightManifest &m)
	{
		int rc = 0;
		if (m.enorm && (rc = upload_f32_tensor(m.enorm, m.enorm_dim, mtp_.enorm_w)) != 0)
			return rc;
		if (m.hnorm && (rc = upload_f32_tensor(m.hnorm, m.hnorm_dim, mtp_.hnorm_w)) != 0)
			return rc;
		if (m.shared_head_norm &&
		    (rc = upload_f32_tensor(m.shared_head_norm, cfg_.d_model, mtp_.head_norm_w)) != 0)
			return rc;
		if (m.hc_head.valid && (rc = upload_mhc_block(m.hc_head, mtp_.hc_head)) != 0)
			return rc;
		uploading_mtp_layer_ = true;
		rc = upload_layer(m.layer, mtp_.layer);
		uploading_mtp_layer_ = false;
		if (rc != 0)
			return rc;
		if ((rc = upload_matrix_weight(*m.eh_proj, mtp_.eh_proj)) != 0)
			return rc;
		mtp_.enorm_dim = m.enorm_dim;
		mtp_.hnorm_dim = m.hnorm_dim;
		mtp_.loaded    = true;
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Kernel dispatch primitives (all enqueue onto stream_)              */
	/* ------------------------------------------------------------------ */

	int launch_embed(void *out_ptr, uint32_t n_tokens, int32_t single_tok_id) const
	{
		return quant_registry_.launch_embed(
			quant_launch_ctx(), token_embd_, token_ids_buf_, out_ptr,
			n_tokens, cfg_.d_model, single_tok_id);
	}

	int launch_vec_scale(void *x, uint64_t count, float scale) const
	{
		if (count == 0u)
			return 0;
		return launch(fn_vec_scale_, static_cast<unsigned int>((count + 255u) / 256u), 1u,
		              256u, 0u, x, count, scale);
	}

	/* Gemma final-logit soft-cap, applied in place to a device logits buffer. */
	int launch_final_logit_softcap(void *logits, uint64_t count) const
	{
		if (cfg_.final_logit_softcap <= 0.0f || count == 0u)
			return 0;
		return launch(fn_logit_softcap_, static_cast<unsigned int>((count + 255u) / 256u),
		              1u, 256u, 0u, logits, count, cfg_.final_logit_softcap);
	}

	int launch_rmsnorm(void *x,
			   uint32_t x_elem_offset,
			   void *w,
			   void *out,
			   uint32_t n_rows,
			   uint32_t dim,
			   float eps) const
	{
		if (n_rows == 0u || dim == 0u)
			return 0;
		const unsigned int block = (dim <= 128u) ? 128u : 256u;
		return launch(fn_rmsnorm_, n_rows, 1u, block, 0u,
			      x, w, out, n_rows, dim, eps, x_elem_offset);
	}

	int launch_matmul(void *x,
			  uint32_t n_tokens,
			  const HipWeight &w,
			  void *bias,
			  void *y) const
	{
		int rc = quant_registry_.launch_matmul(quant_launch_ctx(), x, n_tokens, w, bias, y);
		if (rc == 0 && !active_lora_by_key_.empty())
			rc = apply_active_loras_for_weight(x, n_tokens, w, y);
		return rc;
	}

	/*
	 * FP32-activation matmul: the scalar kernel family whatever the backend's matmul path, so the inputs are never
	 * staged through the FP16 matrix-core tiles (raw target residuals can exceed the FP16 range).
	 */
	int launch_matmul_fp32(void *x,
			       uint32_t n_tokens,
			       const HipWeight &w,
			       void *bias,
			       void *y) const
	{
		HipQuantLaunchCtx lc = quant_launch_ctx();
		lc.matmul_path       = MatmulPath::Scalar;
		int rc = quant_registry_.launch_matmul(lc, x, n_tokens, w, bias, y);
		if (rc == 0 && !active_lora_by_key_.empty())
			rc = apply_active_loras_for_weight(x, n_tokens, w, y);
		return rc;
	}

	int launch_add_residual(void *h, void *delta, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		return launch(fn_add_res_, (count + 255u) / 256u, 1u, 256u, 0u, h, delta, count);
	}

	int launch_add_residual_rmsnorm(void *h, void *delta, void *w, void *out,
					uint32_t n_rows, uint32_t dim, float eps) const
	{
		if (n_rows == 0u)
			return 0;
		const unsigned int block = (dim <= 128u) ? 128u : 256u;
		return launch(fn_add_res_rmsnorm_, n_rows, 1u, block, 0u, h, delta, w, out, n_rows, dim, eps);
	}

	int launch_zero_f32(void *dst, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		const unsigned int blocks = (count + 255u) / 256u;
		void *params[] = { &dst, &count };
		return launch_kernel(fn_zero_f32_, blocks, 1u, 1u, 256u, 1u, 1u, 0u, params);
	}

	int launch_concat_2d(void *a, void *b, void *out,
			     uint32_t n_rows, uint32_t dim_a, uint32_t dim_b) const
	{
		const uint32_t total = n_rows * (dim_a + dim_b);
		if (total == 0u)
			return 0;
		void *params[] = { &a, &b, &out, &n_rows, &dim_a, &dim_b };
		return launch_kernel(fn_concat_2d_, (total + 255u) / 256u, 1u, 1u,
				     256u, 1u, 1u, 0u, params);
	}

	int launch_pack_f16(void *src_f32, void *dst_f16_base, uint64_t half_offset, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		return launch(fn_pack_f16_, (count + 255u) / 256u, 1u, 256u, 0u,
			      src_f32, dst_f16_base, half_offset, count);
	}

	int launch_unpack_f16(void *src_f16_base, void *dst_f32, uint64_t half_offset, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		return launch(fn_unpack_f16_, (count + 255u) / 256u, 1u, 256u, 0u,
			      src_f16_base, dst_f32, half_offset, count);
	}

	int launch_add_f16(void *src_f16_base, void *dst_f32, uint64_t half_offset, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		const unsigned int blocks = (count + 255u) / 256u;
		void *params[] = { &src_f16_base, &dst_f32, &half_offset, &count };
		return launch_kernel(fn_add_f16_, blocks, 1u, 1u, 256u, 1u, 1u, 0u, params);
	}

	/* ------------------------------------------------------------------ */
	/* mHC, PLE, QSA, Attention, DeltaNet, MoE sublayer helpers           */
	/* ------------------------------------------------------------------ */

	int launch_mhc_broadcast(void *emb, void *res_hc, uint32_t n_tokens) const
	{
		uint32_t hc = cfg_.hc_mult;
		uint32_t d  = cfg_.d_model;
		const uint32_t total = n_tokens * hc * d;
		if (total == 0u)
			return 0;
		void *params[] = { &emb, &res_hc, &n_tokens, &hc, &d };
		return launch_kernel(fn_mhc_broadcast_, (total + 255u) / 256u, 1u, 1u,
				     256u, 1u, 1u, 0u, params);
	}

	int launch_mhc_rmsnorm(void *res_hc, uint32_t x_elem_offset,
			       void *w_norm, void *xn, uint32_t n_tokens) const
	{
		uint32_t hc  = cfg_.hc_mult;
		uint32_t d   = cfg_.d_model;
		float    eps = cfg_.rms_eps;
		const unsigned int block = (d <= 128u) ? 128u : 256u;
		void *params[] = { &res_hc, &w_norm, &xn, &n_tokens, &hc, &d, &eps, &x_elem_offset };
		return launch_kernel(fn_mhc_rmsnorm_, n_tokens * hc, 1u, 1u,
				     block, 1u, 1u, 0u, params);
	}

	int launch_mhc_mean_collapse(void *res_hc, void *out, uint32_t n_tokens) const
	{
		uint32_t hc = cfg_.hc_mult;
		uint32_t d  = cfg_.d_model;
		const uint32_t total = n_tokens * d;
		if (total == 0u)
			return 0;
		void *params[] = { &res_hc, &out, &n_tokens, &hc, &d };
		return launch_kernel(fn_mhc_mean_collapse_, (total + 255u) / 256u, 1u, 1u,
				     256u, 1u, 1u, 0u, params);
	}

	int run_mhc_pre_mix(void *res_hc,
			    uint32_t x_elem_offset,
			    const HipMhcWeights &hc,
			    uint32_t n_tokens,
			    void *mixed_out,
			    void *inject_out) const
	{
		uint32_t lr       = hc.low_rank;
		uint32_t hc_mult  = cfg_.hc_mult;
		uint32_t is_fused = hc.is_fused ? 1u : 0u;
		uint32_t has_inj  = (inject_out != nullptr && (hc.is_fused || hc.inject.valid())) ? 1u : 0u;

		int rc = launch_mhc_rmsnorm(res_hc, x_elem_offset, hc.norm_w, mhc_xn_buf_, n_tokens);
		if (rc != 0)
			return rc;

		if (hc.is_fused) {
			rc = launch_matmul(mhc_xn_buf_, n_tokens, hc.down_inject, nullptr, mhc_fused_buf_);
			if (rc != 0)
				return rc;
			void *fused_p  = mhc_fused_buf_;
			void *lo_p     = mhc_lo_buf_;
			void *inj_p    = inject_out ? inject_out : dummy_buf_;
			const uint32_t total = n_tokens * (lr + hc_mult);
			void *params[] = { &fused_p, &lo_p, &inj_p, &n_tokens, &lr, &hc_mult, &is_fused, &has_inj };
			rc = launch_kernel(fn_mhc_scale_silu_, (total + 255u) / 256u, 1u, 1u,
					   256u, 1u, 1u, 0u, params);
			if (rc != 0)
				return rc;
		} else {
			rc = launch_matmul(mhc_xn_buf_, n_tokens, hc.down, nullptr, mhc_lo_buf_);
			if (rc != 0)
				return rc;
			if (has_inj != 0u) {
				rc = launch_matmul(mhc_xn_buf_, n_tokens, hc.inject, nullptr, inject_out);
				if (rc != 0)
					return rc;
			}
			void *fused_p = dummy_buf_;
			void *lo_p    = mhc_lo_buf_;
			void *inj_p   = (has_inj != 0u) ? inject_out : dummy_buf_;
			const uint32_t total = n_tokens * (lr + (has_inj != 0u ? hc_mult : 0u));
			void *params[] = { &fused_p, &lo_p, &inj_p, &n_tokens, &lr, &hc_mult, &is_fused, &has_inj };
			rc = launch_kernel(fn_mhc_scale_silu_, (total + 255u) / 256u, 1u, 1u,
					   256u, 1u, 1u, 0u, params);
			if (rc != 0)
				return rc;
		}

		rc = launch_matmul(mhc_lo_buf_, n_tokens, hc.up, nullptr, mhc_gate_buf_);
		if (rc != 0)
			return rc;

		void    *xn_p   = mhc_xn_buf_;
		void    *gate_p = mhc_gate_buf_;
		uint32_t d      = cfg_.d_model;
		const uint32_t total = n_tokens * d;
		void *params[] = { &xn_p, &gate_p, &mixed_out, &n_tokens, &hc_mult, &d };
		return launch_kernel(fn_mhc_mix_gated_, (total + 255u) / 256u, 1u, 1u,
				     256u, 1u, 1u, 0u, params);
	}

	int run_mhc_post_combine(void *res_hc, void *block_out, void *inject, uint32_t n_tokens) const
	{
		uint32_t hc = cfg_.hc_mult;
		uint32_t d  = cfg_.d_model;
		const uint32_t total = n_tokens * hc * d;
		if (total == 0u)
			return 0;
		void *params[] = { &res_hc, &block_out, &inject, &n_tokens, &hc, &d };
		return launch_kernel(fn_mhc_post_combine_, (total + 255u) / 256u, 1u, 1u,
				     256u, 1u, 1u, 0u, params);
	}

	int run_ple_block_range(const HipLayerWeights &lw, HipLayerState &st,
				void *ple_in, void *hidden_ptr,
				uint32_t n_tokens, uint32_t slot_id,
				const uint32_t *batch_slot_ids) const
	{
		int rc = launch_matmul(ple_in, n_tokens, lw.ple_key, nullptr, ple_key_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(ple_in, n_tokens, lw.ple_value, nullptr, ple_val_buf_);
		if (rc != 0)
			return rc;

		/* Grouped RMSNorm + signed-sqrt sigmoid gate */
		{
			const uint32_t ng   = 1u;
			const uint32_t gdim = cfg_.d_model / ng;
			const unsigned int block = (gdim <= 128u) ? 128u : 256u;
			rc = launch(fn_ple_gate_value_, cfg_.hc_mult * ng, n_tokens, block, 0u,
				    ple_key_buf_, ple_val_buf_, hidden_ptr,
				    lw.ple_key_norm_w ? lw.ple_key_norm_w : dummy_buf_,
				    lw.ple_hidden_norm_w ? lw.ple_hidden_norm_w : dummy_buf_,
				    ple_gated_buf_, n_tokens, cfg_.hc_mult, cfg_.d_model, ng,
				    lw.ple_key_streams,
				    lw.ple_key_norm_w ? 1u : 0u,
				    lw.ple_hidden_norm_w ? 1u : 0u,
				    lw.ple_k_norm_per_stream ? 1u : 0u,
				    lw.ple_h_norm_per_stream ? 1u : 0u,
				    cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}

		if (lw.ple_conv1d_w && cfg_.ple_conv_kernel > 0u) {
			void *conv_in = ple_gated_buf_;
			const uint32_t conv_ch = lw.ple_conv_streams * cfg_.d_model;
			if (lw.ple_conv_streams == 1u && cfg_.hc_mult > 1u) {
				rc = launch_mhc_mean_collapse(ple_gated_buf_, ple_val_buf_, n_tokens);
				if (rc != 0)
					return rc;
				conv_in = ple_val_buf_;
			}
			if (lw.ple_conv_norm_w) {
				if (lw.ple_c_norm_per_stream && lw.ple_conv_streams > 1u && cfg_.has_mhc()) {
					rc = launch_mhc_rmsnorm(conv_in, 0u,
								lw.ple_conv_norm_w, ple_key_buf_, n_tokens);
				} else {
					rc = launch_rmsnorm(conv_in, 0u, lw.ple_conv_norm_w, ple_key_buf_,
							    n_tokens * lw.ple_conv_streams, cfg_.d_model, cfg_.rms_eps);
				}
				if (rc != 0)
					return rc;
				conv_in = ple_key_buf_;
			}

			const uint32_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
			if (batch_slot_ids) {
				for (uint32_t i = 0u; i < n_tokens; i++) {
					const size_t tok_bytes = static_cast<size_t>(i) * conv_ch * sizeof(float);
					void *cs = slot_ptr(st.ple_conv_state, batch_slot_ids[i], st.ple_conv_bytes);
					rc = launch(fn_ple_conv1d_, (conv_ch + 255u) / 256u, 1u, 256u, 0u,
						    ptr_add_bytes(conv_in, tok_bytes), lw.ple_conv1d_w,
						    cs ? cs : dummy_buf_,
						    ptr_add_bytes(ple_conv_out_buf_, tok_bytes),
						    dummy_buf_, 1u, conv_ch, cfg_.ple_conv_kernel, dil,
						    0u, 0u, 0u);
					if (rc != 0)
						return rc;
				}
			} else {
				void *cs = slot_ptr(st.ple_conv_state, slot_id, st.ple_conv_bytes);
				const uint32_t rec_h = (slot_id == 0u && rec_history_enabled_ && st.hist_ple_conv) ? 1u : 0u;
				rc = launch(fn_ple_conv1d_, (conv_ch + 255u) / 256u, 1u, 256u, 0u,
					    conv_in, lw.ple_conv1d_w,
					    cs ? cs : dummy_buf_,
					    ple_conv_out_buf_,
					    st.hist_ple_conv ? st.hist_ple_conv : dummy_buf_,
					    n_tokens, conv_ch, cfg_.ple_conv_kernel, dil,
					    rec_h, rec_history_max_slots_, st.hist_ple_cursor);
				if (rc != 0)
					return rc;
				if (rec_h != 0u)
					st.hist_ple_cursor += n_tokens;
			}

			const uint32_t total = n_tokens * cfg_.hc_mult * cfg_.d_model;
			return launch(fn_ple_add_res_, (total + 255u) / 256u, 1u, 256u, 0u,
				      hidden_ptr, ple_gated_buf_, ple_conv_out_buf_,
				      n_tokens, cfg_.hc_mult, cfg_.d_model, lw.ple_conv_streams);
		}

		return launch_add_residual(hidden_ptr, ple_gated_buf_, n_tokens * cfg_.residual_dim());
	}

	int run_ple_block_impl(const HipLayerWeights &lw, HipLayerState &st,
			       uint32_t n_tokens, uint32_t slot_id,
			       const uint32_t *batch_slot_ids) const
	{
		if (!lw.has_ple || !ple_emb_buf_)
			return 0;
		if (scope_disable_lookup_slot())
			return 0;

		const size_t emb_dim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
		void *ple_in = ptr_add_bytes(ple_emb_buf_,
					     static_cast<size_t>(lw.ple_layer_idx) *
					     static_cast<size_t>(scratch_tokens_) * emb_dim * sizeof(float));

		if (batch_slot_ids) {
			uint32_t n_enabled = 0u;
			for (uint32_t i = 0u; i < n_tokens; i++) {
				if (!scope_disable_lookup_item(i))
					n_enabled++;
			}
			if (n_enabled == 0u)
				return 0;
			if (n_enabled < n_tokens) {
				const size_t res_dim = cfg_.residual_dim();
				for (uint32_t i = 0u; i < n_tokens; i++) {
					if (scope_disable_lookup_item(i))
						continue;
					void *ple_i = ptr_add_bytes(ple_in, static_cast<size_t>(i) * emb_dim * sizeof(float));
					void *hid_i = ptr_add_bytes(hidden_buf_, static_cast<size_t>(i) * res_dim * sizeof(float));
					int rc = run_ple_block_range(lw, st, ple_i, hid_i, 1u,
								     batch_slot_ids[i], &batch_slot_ids[i]);
					if (rc != 0)
						return rc;
				}
				return 0;
			}
		}

		return run_ple_block_range(lw, st, ple_in, hidden_buf_, n_tokens, slot_id, batch_slot_ids);
	}

	bool should_run_qsa_sparse(const HipLayerWeights &lw, uint32_t end_pos) const
	{
		return cfg_.indexer_top_k > 0u && lw.qsa_kpool > 0u &&
		       cfg_.indexer_top_k >= lw.qsa_kpool &&
		       end_pos > cfg_.indexer_top_k;
	}

	int run_qsa_pool_range(const HipLayerWeights &lw,
			       HipLayerState &st,
			       uint32_t b_start,
			       uint32_t b_end,
			       uint32_t slot_id = 0u) const
	{
		if (b_end <= b_start || !lw.has_qsa)
			return 0;
		const uint32_t idx_hd   = cfg_.indexer_head_dim;
		const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
					  ? cfg_.rotary_dim : idx_hd;
		const uint32_t n_blk    = b_end - b_start;
		const unsigned int block = (idx_hd <= 128u) ? 128u : 256u;
		const unsigned int sh    = align16_u32(static_cast<size_t>(idx_hd) * sizeof(float));
		return launch(fn_qsa_pool_, n_blk, 1u, block, sh,
			      slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes),
			      lw.idx_k_norm_w ? lw.idx_k_norm_w : dummy_buf_,
			      slot_ptr(st.idx_k_pool, slot_id, st.idx_k_pool_bytes),
			      b_start, n_blk, lw.qsa_kpool, idx_hd, idx_rdim,
			      lw.idx_k_norm_w ? 1u : 0u, cfg_.rms_eps, cfg_.rope_theta);
	}

	int run_full_attention_qkv_prep(const HipLayerWeights &lw, uint32_t n_tokens,
	                                void **out_q_active, void *norm_in = nullptr) const
	{
		void *attn_in = norm_in ? norm_in : x_norm_buf_;
		const uint32_t nh = cfg_.n_heads;
		const uint32_t nkvh = (lw.n_kv_heads > 0u) ? lw.n_kv_heads : cfg_.n_kv_heads;
		const uint32_t hd = (lw.head_dim > 0u) ? lw.head_dim : cfg_.head_dim;
		const bool owns_kv = (lw.kv_source_layer < 0);

		int rc = 0;
		if (lw.has_fused_qkv) {
			if (!fused_qkv_buf_)
				return -EINVAL;
			const uint32_t q_dim = nh * hd;
			const uint32_t kv_dim = nkvh * hd;
			rc = launch_matmul(attn_in, n_tokens, lw.attn_qkv_full, lw.attn_qkv_bias,
			                   fused_qkv_buf_);
			if (rc != 0)
				return rc;
			const uint64_t total = static_cast<uint64_t>(n_tokens) *
			                       (static_cast<uint64_t>(q_dim) +
			                        2ull * static_cast<uint64_t>(kv_dim));
			if (total > 0u) {
				const unsigned int grid_x =
					static_cast<unsigned int>((total + 255ull) / 256ull);
				rc = launch(fn_split_qkv_, grid_x, 1u, 256u, 0u, fused_qkv_buf_,
				            q_raw_buf_, k_buf_, v_buf_, n_tokens, q_dim, kv_dim);
				if (rc != 0)
					return rc;
			}
		} else {
			rc = launch_matmul(attn_in, n_tokens, lw.attn_q, lw.attn_q_bias,
			                   q_raw_buf_);
			if (rc != 0)
				return rc;
			if (owns_kv) {
				rc = launch_matmul(attn_in, n_tokens, lw.attn_k, lw.attn_k_bias,
				                   k_buf_);
				if (rc != 0)
					return rc;
				if (lw.k_eq_v) {
					const size_t kv_bytes = static_cast<size_t>(n_tokens) *
					                        nkvh * hd * sizeof(float);
					if (kv_bytes > 0u) {
						rc = memcpy_async(v_buf_, k_buf_, kv_bytes,
						                  kHipMemcpyDeviceToDevice);
						if (rc != 0)
							return rc;
					}
				} else {
					rc = launch_matmul(attn_in, n_tokens, lw.attn_v,
					                   lw.attn_v_bias, v_buf_);
					if (rc != 0)
						return rc;
				}
			}
		}

		void *q_active = q_raw_buf_;
		if (lw.has_output_gate) {
			const uint32_t total = n_tokens * nh * hd;
			if (total > 0u) {
				rc = launch(fn_split_q_, (total + 255u) / 256u, 1u, 256u, 0u,
					    q_raw_buf_, q_buf_, gate_buf_, n_tokens, nh, hd);
				if (rc != 0)
					return rc;
			}
			q_active = q_buf_;
		}

		if (cfg_.qk_norm_full_dim) {
			if (lw.attn_q_norm_w) {
				rc = launch_rmsnorm(q_active, 0u, lw.attn_q_norm_w, q_active,
				                    n_tokens, nh * hd, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			if (owns_kv && lw.attn_k_norm_w) {
				rc = launch_rmsnorm(k_buf_, 0u, lw.attn_k_norm_w, k_buf_, n_tokens,
				                    nkvh * hd, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		} else if (cfg_.qk_norm_per_head_layernorm) {
			if (lw.attn_q_norm_w) {
				rc = launch_layernorm_heads_2d(q_active, lw.attn_q_norm_w, n_tokens,
				                               nh, hd);
				if (rc != 0)
					return rc;
			}
			if (owns_kv && lw.attn_k_norm_w) {
				rc = launch_layernorm_heads_2d(k_buf_, lw.attn_k_norm_w, n_tokens,
				                               nkvh, hd);
				if (rc != 0)
					return rc;
			}
		} else {
			if (lw.attn_q_norm_w) {
				rc = launch_rmsnorm(q_active, 0u, lw.attn_q_norm_w, q_active,
				                    n_tokens * nh, hd, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			if (owns_kv && lw.attn_k_norm_w) {
				rc = launch_rmsnorm(k_buf_, 0u, lw.attn_k_norm_w, k_buf_,
				                    n_tokens * nkvh, hd, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		}
		*out_q_active = q_active;
		return 0;
	}

	/* Device RoPE inverse-frequency table / cos-sin scale for a layer: SWA-local layers use the unscaled local base. */
	const void *rope_table_for(const HipLayerState &st) const
	{
		return (st.rope_local && d_rope_inv_freq_local_) ? d_rope_inv_freq_local_
		                                                 : d_rope_inv_freq_;
	}
	float rope_mscale_for(const HipLayerState &st) const
	{
		return (st.rope_local && d_rope_inv_freq_local_) ? 1.0f : rope_mscale_;
	}

	/* Rotary embedding of n_tokens x n_heads vectors; a HIP Graph decode step reads pos from DecodeStepArgs. */
	int launch_rope(void *vec, uint32_t n_tokens, uint32_t n_heads, uint32_t hd, uint32_t rdim,
	                uint32_t pos, uint32_t neox, bool use_step_args, const void *inv_freq,
	                float mscale) const
	{
		const uint32_t total = n_tokens * n_heads * (rdim >> 1);
		if (total == 0u)
			return 0;
		const unsigned int grid_x = (total + 255u) / 256u;
		if (use_step_args)
			return launch(fn_rope_ind_, grid_x, 1u, 256u, 0u, vec, d_step_args_,
			              n_tokens, n_heads, hd, rdim, inv_freq, mscale, neox);
		return launch(fn_rope_, grid_x, 1u, 256u, 0u, vec, n_tokens, n_heads, hd, rdim, pos,
		              inv_freq, mscale, neox);
	}

	/* Position-dependent Q temperature scaling (Llama 4 NoPE layers & Mistral 3). */
	int launch_q_temp_scale(void *q, uint32_t n_tokens, uint32_t n_heads, uint32_t hd,
	                        uint32_t pos_base, bool is_batched, bool use_step_args) const
	{
		const uint64_t total = static_cast<uint64_t>(n_tokens) *
		                       static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(hd);
		if (total == 0u)
			return 0;
		const unsigned int grid_x = static_cast<unsigned int>((total + 255ull) / 256ull);
		if (use_step_args)
			return launch(fn_q_temp_scale_ind_, grid_x, 1u, 256u, 0u, q, d_step_args_,
			              n_tokens, n_heads, hd, cfg_.attn_temp_scale,
			              cfg_.attn_temp_floor_scale, cfg_.attn_temp_pos_offset);
		return launch(fn_q_temp_scale_, grid_x, 1u, 256u, 0u, q,
		              is_batched ? batch_positions_buf_ : dummy_buf_, n_tokens, n_heads, hd,
		              pos_base, is_batched ? 1u : 0u, cfg_.attn_temp_scale,
		              cfg_.attn_temp_floor_scale, cfg_.attn_temp_pos_offset);
	}

	int launch_kv_write_paged(void *k_in, void *v_in, void *k_pool, void *v_pool,
	                          uint32_t n_tokens, uint32_t slot_id, uint32_t pos_base,
	                          bool is_batched, uint32_t ring_blocks,
	                          const GraphDecodeStep *ind = nullptr, uint32_t nkvh_in = 0u,
	                          uint32_t hd_in = 0u) const
	{
		const uint32_t nkvh = (nkvh_in > 0u) ? nkvh_in : cfg_.n_kv_heads;
		const uint32_t hd = (hd_in > 0u) ? hd_in : cfg_.head_dim;
		const uint32_t k_rb =
			static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_k(), hd));
		const uint32_t v_rb =
			static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_v(), hd));
		const uint32_t use_group32 = (kv_type_uses_group32(state_coord_.kv_type_k()) ||
					      kv_type_uses_group32(state_coord_.kv_type_v()))
						     ? 1u
						     : 0u;
		const uint64_t total       = (use_group32 != 0u)
						     ? (static_cast<uint64_t>(n_tokens) * nkvh * (hd >> 5))
						     : (static_cast<uint64_t>(n_tokens) * nkvh * hd);
		if (total == 0u)
			return 0;
		const unsigned int grid_x = static_cast<unsigned int>((total + 255u) / 256u);
		if (ind)
			return launch(fn_kv_write_paged_ind_, grid_x, 1u, 256u, 0u, k_in, v_in,
			              k_pool, v_pool, block_table_buf_, d_step_args_, n_tokens,
			              nkvh, hd, state_coord_.kv_pool().max_blocks_per_slot(),
			              static_cast<uint32_t>(state_coord_.kv_type_k()),
			              static_cast<uint32_t>(state_coord_.kv_type_v()), k_rb, v_rb,
			              use_group32, ring_blocks);
		return launch(fn_kv_write_paged_, grid_x, 1u, 256u, 0u, k_in, v_in, k_pool, v_pool,
		              block_table_buf_, is_batched ? batch_slots_buf_ : dummy_buf_,
		              is_batched ? batch_positions_buf_ : dummy_buf_, n_tokens, nkvh, hd,
		              slot_id, pos_base, state_coord_.kv_pool().max_blocks_per_slot(),
		              static_cast<uint32_t>(state_coord_.kv_type_k()),
		              static_cast<uint32_t>(state_coord_.kv_type_v()), k_rb, v_rb,
		              is_batched ? 1u : 0u, use_group32, ring_blocks);
	}

	int launch_gqa_paged_or_splitk(void *q_in, void *k_pool, void *v_pool, void *gate_in,
	                               void *out_buf, uint32_t n_items, uint32_t slot_id,
	                               uint32_t pos_base, uint32_t max_seq, bool has_output_gate,
	                               bool is_batched, uint32_t sliding_window,
	                               uint32_t ring_blocks, void *sinks = nullptr,
	                               const GraphDecodeStep *ind = nullptr, uint32_t nkvh_in = 0u,
	                               uint32_t hd_in = 0u, void *bidir_max_k = nullptr) const
	{
		const uint32_t nh         = cfg_.n_heads;
		const uint32_t nkvh = (nkvh_in > 0u) ? nkvh_in : cfg_.n_kv_heads;
		const uint32_t hd = (hd_in > 0u) ? hd_in : cfg_.head_dim;
		const float attn_scale = cfg_.effective_attn_scale();
		const float softcap = cfg_.attn_logit_softcap;
		const unsigned int sh     = align16_u32(4u * static_cast<size_t>(hd) * sizeof(float));
		const uint32_t has_gate   = has_output_gate ? 1u : 0u;
		const uint32_t batched_u  = is_batched ? 1u : 0u;
		const uint32_t has_sinks = (sinks != nullptr) ? 1u : 0u;
		const uint32_t max_blks   = state_coord_.kv_pool().max_blocks_per_slot();
		const uint32_t kv_tk      = static_cast<uint32_t>(state_coord_.kv_type_k());
		const uint32_t kv_tv      = static_cast<uint32_t>(state_coord_.kv_type_v());
		const uint32_t k_rb =
			static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_k(), hd));
		const uint32_t v_rb =
			static_cast<uint32_t>(kv_row_bytes(state_coord_.kv_type_v(), hd));
		const uint32_t chunked_u = cfg_.swa_is_chunked ? 1u : 0u;
		void *slots_p             = is_batched ? batch_slots_buf_ : dummy_buf_;
		void *pos_p               = is_batched ? batch_positions_buf_ : dummy_buf_;
		void *gate_p              = has_output_gate ? gate_in : dummy_buf_;
		void *sinks_p = (has_sinks != 0u) ? sinks : dummy_buf_;
		void *bidir_p =
			(!is_batched && !ind && sliding_window > 0u) ? bidir_max_k : nullptr;

		/* Tiled paged FlashAttention: single-sequence prefill of >= 16 tokens on a non-scalar path. */
		if (active_matmul_path() != MatmulPath::Scalar && flash_attn_prefill_eligible(n_items, hd, is_batched)) {
			hipFunction_t fn_flash = nullptr;
			switch (hd) {
			case 64u:  fn_flash = fn_gqa_paged_flash_d64_;  break;
			case 128u: fn_flash = fn_gqa_paged_flash_d128_; break;
			case 256u: fn_flash = fn_gqa_paged_flash_d256_; break;
			default: break;
			}
			if (fn_flash) {
				const unsigned int flash_gy = (n_items + kHipFlashAttnTileQ - 1u) / kHipFlashAttnTileQ;
				return launch(fn_flash, nh, flash_gy, 128u, 0u, q_in, k_pool,
				              v_pool, block_table_buf_, gate_p, out_buf, n_items,
				              nh, nkvh, slot_id, pos_base, max_blks, kv_tk, kv_tv,
				              k_rb, v_rb, has_gate, attn_scale, softcap,
				              sliding_window, ring_blocks, sinks_p, has_sinks,
				              chunked_u, bidir_p);
			}
		}

		/* A graph step uses the split count it was keyed with; the indirect kernels read slot and KV rows from DecodeStepArgs. */
		const uint32_t eff_seq =
			(sliding_window > 0u) ? std::min(max_seq, sliding_window) : max_seq;
		const uint32_t n_splits =
			ind ? ind->n_splits
			    : (bidir_p ? 1u : attention_split_count(n_items, eff_seq, nkvh, hd));

		if (n_splits <= 1u) {
			if (ind)
				return launch(fn_gqa_paged_ind_, nh, n_items, 128u, sh, q_in,
				              k_pool, v_pool, block_table_buf_, gate_p, out_buf,
				              d_step_args_, n_items, nh, nkvh, hd, max_blks, kv_tk,
				              kv_tv, k_rb, v_rb, has_gate, attn_scale, softcap,
				              sliding_window, ring_blocks, sinks_p, has_sinks,
				              chunked_u);
			return launch(fn_gqa_paged_, nh, n_items, 128u, sh, q_in, k_pool, v_pool,
			              block_table_buf_, gate_p, out_buf, slots_p, pos_p, n_items,
			              nh, nkvh, hd, slot_id, pos_base, max_blks, kv_tk, kv_tv, k_rb,
			              v_rb, has_gate, batched_u, attn_scale, softcap,
			              sliding_window, ring_blocks, sinks_p, has_sinks, chunked_u,
			              bidir_p);
		}

		const uint32_t grp_sz = gqa_splitk_group_size(nkvh, hd);
		const bool     use_gqa_grouped = (grp_sz >= 2u) &&
						 (ind ? (fn_gqa_paged_splitk_gqa_ind_ != nullptr)
						      : (fn_gqa_paged_splitk_gqa_ != nullptr));
		int rc = 0;
		if (use_gqa_grouped) {
			const uint32_t n_groups = nh / grp_sz;
			rc = ind ? launch3d(fn_gqa_paged_splitk_gqa_ind_, n_groups, n_items,
			                    n_splits, 128u, sh, q_in, k_pool, v_pool,
			                    block_table_buf_, splitk_o_buf_, splitk_ml_buf_,
			                    d_step_args_, n_items, nh, nkvh, hd, max_blks, kv_tk,
			                    kv_tv, k_rb, v_rb, n_splits, attn_scale, softcap,
			                    sliding_window, ring_blocks, chunked_u)
			         : launch3d(fn_gqa_paged_splitk_gqa_, n_groups, n_items, n_splits,
			                    128u, sh, q_in, k_pool, v_pool, block_table_buf_,
			                    splitk_o_buf_, splitk_ml_buf_, slots_p, pos_p, n_items,
			                    nh, nkvh, hd, slot_id, pos_base, max_blks, kv_tk, kv_tv,
			                    k_rb, v_rb, batched_u, n_splits, attn_scale, softcap,
			                    sliding_window, ring_blocks, chunked_u);
		} else {
			rc = ind ? launch3d(fn_gqa_paged_splitk_ind_, nh, n_items, n_splits, 128u,
			                    sh, q_in, k_pool, v_pool, block_table_buf_,
			                    splitk_o_buf_, splitk_ml_buf_, d_step_args_, n_items,
			                    nh, nkvh, hd, max_blks, kv_tk, kv_tv, k_rb, v_rb,
			                    n_splits, attn_scale, softcap, sliding_window,
			                    ring_blocks, chunked_u)
			         : launch3d(fn_gqa_paged_splitk_, nh, n_items, n_splits, 128u, sh,
			                    q_in, k_pool, v_pool, block_table_buf_, splitk_o_buf_,
			                    splitk_ml_buf_, slots_p, pos_p, n_items, nh, nkvh, hd,
			                    slot_id, pos_base, max_blks, kv_tk, kv_tv, k_rb, v_rb,
			                    batched_u, n_splits, attn_scale, softcap,
			                    sliding_window, ring_blocks, chunked_u);
		}
		if (rc != 0)
			return rc;
		return launch(fn_gqa_splitk_reduce_, nh, n_items, 128u, 0u, splitk_o_buf_,
		              splitk_ml_buf_, gate_p, out_buf, n_items, nh, hd, n_splits, has_gate,
		              kv_tv, sinks_p, has_sinks);
	}

	int launch_qsa_sparse_attn(void *q_in,
				   void *k_pool,
				   void *v_pool,
				   void *gate_in,
				   void *out_buf,
				   uint32_t n_tokens,
				   uint32_t slot_id,
				   uint32_t pos,
				   uint32_t qsa_kpool,
				   uint32_t n_sel_blk,
				   bool has_output_gate,
				   const GraphDecodeStep *ind = nullptr) const
	{
		const uint32_t nh         = cfg_.n_heads;
		const uint32_t nkvh       = cfg_.n_kv_heads;
		const uint32_t hd         = cfg_.head_dim;
		const float    attn_scale = 1.0f / std::sqrtf(static_cast<float>(hd));
		const unsigned int sh     = align16_u32(4u * static_cast<size_t>(hd) * sizeof(float));
		const uint32_t has_gate   = has_output_gate ? 1u : 0u;
		const uint32_t max_blks   = state_coord_.kv_pool().max_blocks_per_slot();
		const uint32_t kv_tk      = static_cast<uint32_t>(state_coord_.kv_type_k());
		const uint32_t kv_tv      = static_cast<uint32_t>(state_coord_.kv_type_v());
		const uint32_t k_rb       = static_cast<uint32_t>(state_coord_.k_row_bytes());
		const uint32_t v_rb       = static_cast<uint32_t>(state_coord_.v_row_bytes());
		void *gate_p              = has_output_gate ? gate_in : dummy_buf_;

		const uint32_t eff_attend = std::min<uint32_t>(pos + n_tokens, cfg_.indexer_top_k + qsa_kpool);
		const uint32_t n_splits   = ind
					    ? ind->qsa_n_splits
					    : (fn_gqa_attn_sparse_splitk_
						       ? attention_split_count(n_tokens, eff_attend)
						       : 1u);

		if (n_splits <= 1u) {
			if (ind) {
				return launch(fn_gqa_attn_sparse_ind_, nh, n_tokens, 128u, sh,
					      q_in, k_pool, v_pool, block_table_buf_, gate_p,
					      qsa_sel_blocks_buf_, qsa_sel_counts_buf_, out_buf,
					      d_step_args_, n_tokens, nh, nkvh, hd,
					      max_blks, kv_tk, kv_tv, k_rb, v_rb,
					      has_gate, qsa_kpool, n_sel_blk, attn_scale);
			}
			return launch(fn_gqa_attn_sparse_, nh, n_tokens, 128u, sh,
				      q_in, k_pool, v_pool, block_table_buf_, gate_p,
				      qsa_sel_blocks_buf_, qsa_sel_counts_buf_, out_buf,
				      n_tokens, nh, nkvh, hd, slot_id, pos,
				      max_blks, kv_tk, kv_tv, k_rb, v_rb,
				      has_gate, qsa_kpool, n_sel_blk, attn_scale);
		}

		int rc = 0;
		if (ind) {
			rc = launch3d(fn_gqa_attn_sparse_splitk_ind_, nh, n_tokens, n_splits, 128u, sh,
				      q_in, k_pool, v_pool, block_table_buf_,
				      qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
				      splitk_o_buf_, splitk_ml_buf_,
				      d_step_args_, n_tokens, nh, nkvh, hd,
				      max_blks, kv_tk, kv_tv, k_rb, v_rb,
				      qsa_kpool, n_sel_blk, n_splits, attn_scale);
		} else {
			rc = launch3d(fn_gqa_attn_sparse_splitk_, nh, n_tokens, n_splits, 128u, sh,
				      q_in, k_pool, v_pool, block_table_buf_,
				      qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
				      splitk_o_buf_, splitk_ml_buf_,
				      n_tokens, nh, nkvh, hd, slot_id, pos,
				      max_blks, kv_tk, kv_tv, k_rb, v_rb,
				      qsa_kpool, n_sel_blk, n_splits, attn_scale);
		}
		if (rc != 0)
			return rc;
		void *sinks_p = dummy_buf_;
		uint32_t has_sinks = 0u;
		return launch(fn_gqa_splitk_reduce_, nh, n_tokens, 128u, 0u, splitk_o_buf_,
		              splitk_ml_buf_, gate_p, out_buf, n_tokens, nh, hd, n_splits, has_gate,
		              kv_tv, sinks_p, has_sinks);
	}

	int run_full_attention(const HipLayerWeights &lw, HipLayerState &st, uint32_t pos,
	                       uint32_t n_tokens, uint32_t slot_id = 0u, bool is_mtp = false,
	                       const GraphDecodeStep *ind = nullptr, void *norm_in = nullptr) const
	{
		void *attn_in = norm_in ? norm_in : x_norm_buf_;
		const uint32_t nh = cfg_.n_heads;
		const uint32_t nkvh = (lw.n_kv_heads > 0u) ? lw.n_kv_heads : cfg_.n_kv_heads;
		const uint32_t hd = (lw.head_dim > 0u) ? lw.head_dim : cfg_.head_dim;
		const uint32_t rdim = !cfg_.layer_head_dims.empty()
		                              ? hd
		                              : ((cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd);
		const bool owns_kv = is_mtp || (lw.kv_source_layer < 0);
		const HipLayerState *kv_st_ptr = &st;
		if (!owns_kv) {
			const uint32_t src_gl = static_cast<uint32_t>(lw.kv_source_layer);
			if (src_gl < layer_start_ || src_gl >= layer_end_)
				return -EINVAL;
			kv_st_ptr = &states_[src_gl - layer_start_];
		}
		const HipLayerState &kv_st = *kv_st_ptr;

		void *q_active = nullptr;
		int rc = run_full_attention_qkv_prep(lw, n_tokens, &q_active, attn_in);
		if (rc != 0)
			return rc;

		if (cfg_.layer_uses_rope(lw.layer_index) && rdim >= 2u) {
			const uint32_t neox = cfg_.rope_neox ? 1u : 0u;

			const void *inv_freq = rope_table_for(st);
			const float mscale = rope_mscale_for(st);
			if (pending_mrope_tokens_ == n_tokens && !ind) {
				rc = launch_rope_mrope(q_active, n_tokens, nh, hd, rdim, neox, inv_freq, mscale);
				if (rc != 0)
					return rc;
				if (owns_kv) {
					rc = launch_rope_mrope(k_buf_, n_tokens, nkvh, hd, rdim,
					                       neox, inv_freq, mscale);
					if (rc != 0)
						return rc;
				}
			} else {
				const uint32_t rope_pos = rope_position(slot_id, pos);
				rc = launch_rope(q_active, n_tokens, nh, hd, rdim, rope_pos, neox, ind != nullptr,
						 inv_freq, mscale);
				if (rc != 0)
					return rc;
				if (owns_kv) {
					rc = launch_rope(k_buf_, n_tokens, nkvh, hd, rdim, rope_pos,
					                 neox, ind != nullptr, inv_freq, mscale);
					if (rc != 0)
						return rc;
				}
			}
		}
		if (cfg_.layer_uses_weightless_qk_norm(lw.layer_index)) {
			rc = launch_rmsnorm(q_active, 0u, nullptr, q_active, n_tokens * nh, hd,
			                    cfg_.rms_eps);
			if (rc != 0)
				return rc;
			if (owns_kv) {
				rc = launch_rmsnorm(k_buf_, 0u, nullptr, k_buf_, n_tokens * nkvh,
				                    hd, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		}
		if (owns_kv && cfg_.has_v_norm_weightless) {
			rc = launch_rmsnorm(v_buf_, 0u, nullptr, v_buf_, n_tokens * nkvh, hd,
			                    cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		if (cfg_.layer_uses_attn_temp(lw.layer_index)) {
			rc = launch_q_temp_scale(q_active, n_tokens, nh, hd, pos,
			                         /*is_batched=*/false, ind != nullptr);
			if (rc != 0)
				return rc;
		}

		/* Slot-0-only MTP uses legacy contiguous FP16 KV cache */
		if (is_mtp) {
			const uint32_t kv_total = n_tokens * nkvh * hd;
			if (kv_total > 0u) {
				rc = launch(fn_kv_write_, (kv_total + 255u) / 256u, 1u, 256u, 0u,
					    k_buf_, v_buf_, st.k_cache, st.v_cache,
					    n_tokens, nkvh, hd, pos);
				if (rc != 0)
					return rc;
			}
			const unsigned int shared_bytes = align16_u32(
				4u * static_cast<size_t>(hd) * sizeof(float));
			rc = launch(fn_gqa_attn_, nh, n_tokens, 128u, shared_bytes,
				    q_active, st.k_cache, st.v_cache,
				    lw.has_output_gate ? gate_buf_ : dummy_buf_,
				    attn_out_buf_, n_tokens, nh, nkvh, hd, pos,
				    lw.has_output_gate ? 1u : 0u,
				    1.0f / std::sqrtf(static_cast<float>(hd)));
			if (rc != 0)
				return rc;
			return launch_matmul(attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
		}

		/* Write K, V into head-major paged KV pools when this layer owns its KV cache */
		if (owns_kv) {
			rc = launch_kv_write_paged(k_buf_, v_buf_, kv_st.k_pool, kv_st.v_pool,
			                           n_tokens, slot_id, pos, /*is_batched=*/false,
			                           kv_st.ring_blocks, ind, nkvh, hd);
			if (rc != 0)
				return rc;
		}

		/* QSA sparse indexer update & optional sparse attention */
		bool run_sparse = false;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			void *idx_raw_slot  = slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes);
			void *idx_pool_slot = slot_ptr(st.idx_k_pool, slot_id, st.idx_k_pool_bytes);

			rc = launch_matmul(attn_in, n_tokens, lw.idx_k, nullptr, qsa_k_buf_);
			if (rc != 0)
				return rc;
			{
				const uint32_t total = n_tokens * idx_hd;
				if (ind) {
					rc = launch(fn_qsa_write_raw_ind_, (total + 255u) / 256u, 1u, 256u, 0u,
						    qsa_k_buf_, idx_raw_slot, d_step_args_, n_tokens, idx_hd);
				} else {
					rc = launch(fn_qsa_write_raw_, (total + 255u) / 256u, 1u, 256u, 0u,
						    qsa_k_buf_, idx_raw_slot, n_tokens, idx_hd, pos);
				}
				if (rc != 0)
					return rc;
			}

			if (lw.qsa_kpool > 0u) {
				if (ind) {
					const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
								  ? cfg_.rotary_dim : idx_hd;
					const unsigned int block = (idx_hd <= 128u) ? 128u : 256u;
					const unsigned int sh    = align16_u32(static_cast<size_t>(idx_hd) * sizeof(float));
					rc = launch(fn_qsa_pool_ind_, 1u, 1u, block, sh,
						    idx_raw_slot,
						    lw.idx_k_norm_w ? lw.idx_k_norm_w : dummy_buf_,
						    idx_pool_slot, d_step_args_,
						    lw.qsa_kpool, idx_hd, idx_rdim,
						    lw.idx_k_norm_w ? 1u : 0u, cfg_.rms_eps, cfg_.rope_theta);
					if (rc != 0)
						return rc;
				} else {
					const uint32_t b_start = pos / lw.qsa_kpool;
					const uint32_t b_end   = (pos + n_tokens) / lw.qsa_kpool;
					if (b_end > b_start) {
						rc = run_qsa_pool_range(lw, st, b_start, b_end, slot_id);
						if (rc != 0)
							return rc;
					}
				}
			}

			if (should_run_qsa_sparse(lw, pos + n_tokens)) {
				run_sparse = true;
				rc = launch_matmul(attn_in, n_tokens, lw.idx_q, nullptr,
				                   qsa_q_buf_);
				if (rc != 0)
					return rc;
				if (lw.idx_q_norm_w) {
					rc = launch_rmsnorm(qsa_q_buf_, 0u, lw.idx_q_norm_w, qsa_q_buf_,
							    n_tokens * idx_nh, idx_hd, cfg_.rms_eps);
					if (rc != 0)
						return rc;
				}
				const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim : idx_hd;
				if (idx_rdim >= 2u) {
					rc = launch_rope(qsa_q_buf_, n_tokens, idx_nh, idx_hd,
					                 idx_rdim, pos, 1u, ind != nullptr,
					                 d_qsa_rope_inv_freq_, 1.0f);
					if (rc != 0)
						return rc;
				}

				const uint32_t n_sel_blk = std::max<uint32_t>(1u, cfg_.indexer_top_k / lw.qsa_kpool);
				const uint32_t max_blk   = static_cast<uint32_t>(
					std::max<size_t>(1u, qsa_scores_max_blk_));
				if (ind) {
					rc = launch(fn_qsa_select_ind_, n_tokens, 1u, 256u, 0u,
						    qsa_q_buf_, idx_pool_slot, qsa_scores_buf_,
						    qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
						    d_step_args_, n_tokens, idx_nh, idx_hd, lw.qsa_kpool,
						    cfg_.indexer_top_k, n_sel_blk, max_blk,
						    1.0f / std::sqrtf(static_cast<float>(idx_hd)));
				} else {
					rc = launch(fn_qsa_select_, n_tokens, 1u, 256u, 0u,
						    qsa_q_buf_, idx_pool_slot, qsa_scores_buf_,
						    qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
						    n_tokens, pos, idx_nh, idx_hd, lw.qsa_kpool,
						    cfg_.indexer_top_k, n_sel_blk, max_blk,
						    1.0f / std::sqrtf(static_cast<float>(idx_hd)));
				}
				if (rc != 0)
					return rc;

				rc = launch_qsa_sparse_attn(q_active, st.k_pool, st.v_pool,
							    gate_buf_, attn_out_buf_,
							    n_tokens, slot_id, pos,
							    lw.qsa_kpool, n_sel_blk,
							    lw.has_output_gate, ind);
				if (rc != 0)
					return rc;
			}
		}

		/* Paged causal / SWA-bidirectional GQA attention (single-pass or adaptive Split-K) */
		if (!run_sparse) {
			void *bidir_p = (!ind && kv_st.sliding_window > 0u &&
			                 pending_bidir_tokens_ == n_tokens)
			                        ? bidir_max_k_buf_
			                        : nullptr;
			rc = launch_gqa_paged_or_splitk(
				q_active, kv_st.k_pool, kv_st.v_pool, gate_buf_, attn_out_buf_,
				n_tokens, slot_id, pos, pos + n_tokens, lw.has_output_gate,
				/*is_batched=*/false, kv_st.sliding_window, kv_st.ring_blocks,
				lw.attn_sinks, ind, nkvh, hd, bidir_p);
			if (rc != 0)
				return rc;
		}

		return launch_matmul(attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	int run_full_attention_batched(const HipLayerWeights &lw, HipLayerState &st,
	                               const uint32_t *slot_ids, const uint32_t *positions,
	                               uint32_t n_items, void *norm_in = nullptr) const
	{
		void *attn_in = norm_in ? norm_in : x_norm_buf_;
		const uint32_t nh = cfg_.n_heads;
		const uint32_t nkvh = (lw.n_kv_heads > 0u) ? lw.n_kv_heads : cfg_.n_kv_heads;
		const uint32_t hd = (lw.head_dim > 0u) ? lw.head_dim : cfg_.head_dim;
		const uint32_t rdim = !cfg_.layer_head_dims.empty()
		                              ? hd
		                              : ((cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd);
		const bool owns_kv = (lw.kv_source_layer < 0);
		const HipLayerState *kv_st_ptr = &st;
		if (!owns_kv) {
			const uint32_t src_gl = static_cast<uint32_t>(lw.kv_source_layer);
			if (src_gl < layer_start_ || src_gl >= layer_end_)
				return -EINVAL;
			kv_st_ptr = &states_[src_gl - layer_start_];
		}
		const HipLayerState &kv_st = *kv_st_ptr;

		void *q_active = nullptr;
		int rc = run_full_attention_qkv_prep(lw, n_items, &q_active, attn_in);
		if (rc != 0)
			return rc;

		if (cfg_.layer_uses_rope(lw.layer_index) && rdim >= 2u) {
			const uint32_t half_r = rdim >> 1;
			const uint32_t neox   = cfg_.rope_neox ? 1u : 0u;
			/* KV rows keep the linear batch positions; only RoPE reads the MRoPE-shifted ones. */
			void *rope_pos_buf = (cfg_.has_mrope() && batch_rope_positions_buf_) ? batch_rope_positions_buf_
											     : batch_positions_buf_;

			const uint32_t q_total = n_items * nh * half_r;
			if (q_total > 0u) {
				rc = launch(fn_rope_batched_, (q_total + 255u) / 256u, 1u, 256u, 0u,
					    q_active, rope_pos_buf, n_items, nh, hd, rdim,
					    rope_table_for(st), rope_mscale_for(st), neox);
				if (rc != 0)
					return rc;
			}

			const uint32_t k_total = n_items * nkvh * half_r;
			if (owns_kv && k_total > 0u) {
				rc = launch(fn_rope_batched_, (k_total + 255u) / 256u, 1u, 256u, 0u,
					    k_buf_, rope_pos_buf, n_items, nkvh, hd, rdim,
					    rope_table_for(st), rope_mscale_for(st), neox);
				if (rc != 0)
					return rc;
			}
		}
		if (cfg_.layer_uses_weightless_qk_norm(lw.layer_index)) {
			rc = launch_rmsnorm(q_active, 0u, nullptr, q_active, n_items * nh, hd,
			                    cfg_.rms_eps);
			if (rc != 0)
				return rc;
			if (owns_kv) {
				rc = launch_rmsnorm(k_buf_, 0u, nullptr, k_buf_, n_items * nkvh, hd,
				                    cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		}
		if (owns_kv && cfg_.has_v_norm_weightless) {
			rc = launch_rmsnorm(v_buf_, 0u, nullptr, v_buf_, n_items * nkvh, hd,
			                    cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		if (cfg_.layer_uses_attn_temp(lw.layer_index)) {
			rc = launch_q_temp_scale(q_active, n_items, nh, hd, 0u,
			                         /*is_batched=*/true, /*use_step_args=*/false);
			if (rc != 0)
				return rc;
		}

		if (owns_kv) {
			rc = launch_kv_write_paged(k_buf_, v_buf_, kv_st.k_pool, kv_st.v_pool,
			                           n_items, 0u, 0u, /*is_batched=*/true,
			                           kv_st.ring_blocks, nullptr, nkvh, hd);
			if (rc != 0)
				return rc;
		}

		bool any_sparse = false;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;

			rc = launch_matmul(attn_in, n_items, lw.idx_k, nullptr, qsa_k_buf_);
			if (rc != 0)
				return rc;
			for (uint32_t i = 0u; i < n_items; i++) {
				const uint32_t sid   = slot_ids[i];
				const uint32_t pos_i = positions[i];
				rc = launch(fn_qsa_write_raw_, (idx_hd + 255u) / 256u, 1u, 256u, 0u,
					    ptr_add_bytes(qsa_k_buf_, static_cast<size_t>(i) * idx_hd * sizeof(float)),
					    slot_ptr(st.idx_k_raw, sid, st.idx_k_raw_bytes),
					    1u, idx_hd, pos_i);
				if (rc != 0)
					return rc;

				if (lw.qsa_kpool > 0u) {
					const uint32_t b_start = pos_i / lw.qsa_kpool;
					const uint32_t b_end   = (pos_i + 1u) / lw.qsa_kpool;
					if (b_end > b_start) {
						rc = run_qsa_pool_range(lw, st, b_start, b_end, sid);
						if (rc != 0)
							return rc;
					}
				}
				if (should_run_qsa_sparse(lw, pos_i + 1u))
					any_sparse = true;
			}

			if (any_sparse) {
				rc = launch_matmul(attn_in, n_items, lw.idx_q, nullptr, qsa_q_buf_);
				if (rc != 0)
					return rc;
				if (lw.idx_q_norm_w) {
					rc = launch_rmsnorm(qsa_q_buf_, 0u, lw.idx_q_norm_w, qsa_q_buf_,
							    n_items * idx_nh, idx_hd, cfg_.rms_eps);
					if (rc != 0)
						return rc;
				}
				const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
							  ? cfg_.rotary_dim : idx_hd;
				if (idx_rdim >= 2u) {
					const uint32_t tot = n_items * idx_nh * (idx_rdim >> 1);
					rc = launch(fn_rope_batched_, (tot + 255u) / 256u, 1u, 256u,
					            0u, qsa_q_buf_, batch_positions_buf_, n_items,
					            idx_nh, idx_hd, idx_rdim, d_qsa_rope_inv_freq_,
					            1.0f, 1u);
					if (rc != 0)
						return rc;
				}

				const uint32_t n_sel_blk = std::max<uint32_t>(1u, cfg_.indexer_top_k / lw.qsa_kpool);
				const uint32_t max_blk   = static_cast<uint32_t>(
					std::max<size_t>(1u, qsa_scores_max_blk_));
				const float idx_scale = 1.0f / std::sqrtf(static_cast<float>(idx_hd));

				for (uint32_t i = 0u; i < n_items; i++) {
					const uint32_t sid   = slot_ids[i];
					const uint32_t pos_i = positions[i];
					const size_t q_off   = static_cast<size_t>(i) * nh * hd * sizeof(float);
					void *qp_i = ptr_add_bytes(q_active, q_off);
					void *gp_i = lw.has_output_gate ? ptr_add_bytes(gate_buf_, q_off) : dummy_buf_;
					void *op_i = ptr_add_bytes(attn_out_buf_, q_off);

					if (should_run_qsa_sparse(lw, pos_i + 1u)) {
						void *q_idx_i = ptr_add_bytes(
							qsa_q_buf_, static_cast<size_t>(i) * idx_nh * idx_hd * sizeof(float));
						void *kp = slot_ptr(st.idx_k_pool, sid, st.idx_k_pool_bytes);
						rc = launch(fn_qsa_select_, 1u, 1u, 256u, 0u,
							    q_idx_i, kp, qsa_scores_buf_,
							    qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
							    1u, pos_i, idx_nh, idx_hd, lw.qsa_kpool,
							    cfg_.indexer_top_k, n_sel_blk, max_blk, idx_scale);
						if (rc != 0)
							return rc;

						rc = launch_qsa_sparse_attn(qp_i, st.k_pool, st.v_pool,
									    gp_i, op_i,
									    1u, sid, pos_i,
									    lw.qsa_kpool, n_sel_blk,
									    lw.has_output_gate);
						if (rc != 0)
							return rc;
					} else {
						rc = launch_gqa_paged_or_splitk(
							qp_i, st.k_pool, st.v_pool, gp_i, op_i, 1u,
							sid, pos_i, pos_i + 1u, lw.has_output_gate,
							/*is_batched=*/false, st.sliding_window,
							st.ring_blocks, lw.attn_sinks);
						if (rc != 0)
							return rc;
					}
				}
			}
		}

		if (!any_sparse) {
			uint32_t max_seq = 0u;
			for (uint32_t i = 0u; i < n_items; i++)
				max_seq = std::max(max_seq, positions[i] + 1u);
			rc = launch_gqa_paged_or_splitk(
				q_active, kv_st.k_pool, kv_st.v_pool, gate_buf_, attn_out_buf_,
				n_items, 0u, 0u, max_seq, lw.has_output_gate, /*is_batched=*/true,
				kv_st.sliding_window, kv_st.ring_blocks, lw.attn_sinks, nullptr,
				nkvh, hd);
			if (rc != 0)
				return rc;
		}

		return launch_matmul(attn_out_buf_, n_items, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	/* Chunked WY DeltaNet prefill applies to single-sequence prefill without per-token history on a
	 * non-scalar matmul path, once its 3 kernels and all 6 FP32 scratch buffers are resident. */
	bool deltanet_chunk_dispatch_ok(uint32_t n_tokens, bool record_history) const
	{
		if (active_matmul_path() == MatmulPath::Scalar ||
		    !deltanet_chunk_prefill_eligible(n_tokens, cfg_.ssm_key_dim, cfg_.ssm_val_dim,
						     /*is_batched=*/false, record_history))
			return false;
		if (n_tokens > scratch_tokens_)
			return false;
		const hipFunction_t fn_state = (cfg_.ssm_key_dim == 64u) ? fn_deltanet_chunk_state_k64_
									 : fn_deltanet_chunk_state_k128_;
		return fn_deltanet_chunk_wy_prep_ && fn_state && fn_deltanet_rms_norm_gate_ &&
		       dn_q_norm_buf_ && dn_k_norm_buf_ && dn_w_buf_ &&
		       dn_u_buf_ && dn_g_cum_buf_ && dn_y_raw_buf_;
	}

	int run_linear_attention(const HipLayerWeights &lw,
				 HipLayerState &st,
				 uint32_t n_tokens,
				 uint32_t slot_id = 0u) const
	{
		int rc = launch_matmul(x_norm_buf_, n_tokens, lw.attn_qkv,  nullptr, lin_qkv_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.attn_gate, nullptr, lin_z_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.ssm_alpha, nullptr, lin_a_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.ssm_beta,  nullptr, lin_b_buf_);
		if (rc != 0)
			return rc;

		const uint32_t rec_h  = (slot_id == 0u && rec_history_enabled_ && (st.hist_conv || st.hist_s)) ? 1u : 0u;
		const uint32_t max_sl = rec_history_max_slots_;
		const uint32_t sl_off = st.hist_ssm_cursor;

		/* Causal depthwise conv1d + rolling conv_state update + SiLU */
		if (cfg_.ssm_qkv_dim > 0u) {
			void *c_state = slot_ptr(st.conv_state, slot_id, st.conv_bytes);
			rc = launch(fn_conv1d_, (cfg_.ssm_qkv_dim + 255u) / 256u, 1u, 256u, 0u,
				    lin_qkv_buf_, lw.ssm_conv1d_w,
				    c_state ? c_state : dummy_buf_,
				    lin_qkv_conv_buf_,
				    st.hist_conv ? st.hist_conv : dummy_buf_,
				    n_tokens, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel,
				    rec_h, max_sl, sl_off);
			if (rc != 0)
				return rc;
		}

		/* Gated DeltaNet recurrence + per-head RMSNorm + SiLU(z) / Sigmoid(z) gate */
		{
			void *delta_s_slot = slot_ptr(st.delta_s, slot_id, st.s_bytes);
			const uint32_t g_sig         = cfg_.ssm_gate_sigmoid ? 1u : 0u;
			const uint32_t vh_int        = cfg_.ssm_v_head_interleaved ? 1u : 0u;
			const uint32_t state_is_bf16 = (state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
			if (deltanet_chunk_dispatch_ok(n_tokens, rec_h != 0u)) {
				/* 2-stage on-chip-state Chunked WY prefill (single sequence, no per-token history). */
				const uint32_t v_heads  = cfg_.ssm_val_heads;
				const uint32_t n_chunks = (n_tokens + kDeltaNetChunkSize - 1u) / kDeltaNetChunkSize;
				rc = launch(fn_deltanet_chunk_wy_prep_, v_heads, n_chunks, 128u, 0u,
					    lin_qkv_conv_buf_, lin_a_buf_, lin_b_buf_,
					    lw.ssm_dt_bias, lw.ssm_a,
					    dn_q_norm_buf_, dn_k_norm_buf_, dn_w_buf_, dn_u_buf_, dn_g_cum_buf_,
					    n_tokens, cfg_.ssm_qkv_dim,
					    cfg_.ssm_key_heads, v_heads,
					    cfg_.ssm_key_dim, cfg_.ssm_val_dim, n_chunks, vh_int);
				if (rc != 0)
					return rc;
				rc = launch((cfg_.ssm_key_dim == 64u) ? fn_deltanet_chunk_state_k64_
								      : fn_deltanet_chunk_state_k128_,
					    v_heads, cfg_.ssm_val_dim / kDeltaNetTileV, 128u, 0u,
					    dn_q_norm_buf_, dn_k_norm_buf_, dn_w_buf_, dn_u_buf_, dn_g_cum_buf_,
					    delta_s_slot, dn_y_raw_buf_,
					    n_tokens, v_heads, cfg_.ssm_val_dim, n_chunks, state_is_bf16);
				if (rc != 0)
					return rc;
				rc = launch(fn_deltanet_rms_norm_gate_, v_heads, n_tokens, 128u, 0u,
					    dn_y_raw_buf_, lin_z_buf_, lw.ssm_norm_w, lin_y_buf_,
					    n_tokens, cfg_.ssm_inner_dim, v_heads, cfg_.ssm_val_dim,
					    cfg_.rms_eps, g_sig);
				if (rc != 0)
					return rc;
			} else {
				const unsigned int shared_bytes = align16_u32(
					(2u * static_cast<size_t>(cfg_.ssm_key_dim) +
					 static_cast<size_t>(cfg_.ssm_val_dim)) * sizeof(float));
				rc = launch(fn_deltanet_, cfg_.ssm_val_heads, 1u, 128u, shared_bytes,
					    lin_qkv_conv_buf_, lin_z_buf_, lin_a_buf_, lin_b_buf_,
					    lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm_w, delta_s_slot, lin_y_buf_,
					    st.hist_s ? st.hist_s : dummy_buf_,
					    n_tokens, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim,
					    cfg_.ssm_key_heads, cfg_.ssm_val_heads,
					    cfg_.ssm_key_dim, cfg_.ssm_val_dim, cfg_.rms_eps,
					    g_sig, rec_h, max_sl, sl_off, vh_int, state_is_bf16);
				if (rc != 0)
					return rc;
			}
		}

		if (rec_h != 0u)
			st.hist_ssm_cursor += n_tokens;

		return launch_matmul(lin_y_buf_, n_tokens, lw.ssm_out, nullptr, proj_buf_);
	}

	int run_linear_attention_batched(const HipLayerWeights &lw,
					 HipLayerState &st,
					 uint32_t n_items) const
	{
		int rc = launch_matmul(x_norm_buf_, n_items, lw.attn_qkv,  nullptr, lin_qkv_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_items, lw.attn_gate, nullptr, lin_z_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_items, lw.ssm_alpha, nullptr, lin_a_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_items, lw.ssm_beta,  nullptr, lin_b_buf_);
		if (rc != 0)
			return rc;

		const uint32_t conv_total = n_items * cfg_.ssm_qkv_dim;
		if (conv_total > 0u) {
			rc = launch(fn_conv1d_batched_, (conv_total + 255u) / 256u, 1u, 256u, 0u,
				    lin_qkv_buf_, lw.ssm_conv1d_w,
				    st.conv_state ? st.conv_state : dummy_buf_,
				    lin_qkv_conv_buf_, batch_slots_buf_,
				    n_items, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel);
			if (rc != 0)
				return rc;
		}

		{
			const unsigned int shared_bytes = align16_u32(
				(2u * static_cast<size_t>(cfg_.ssm_key_dim) +
				 static_cast<size_t>(cfg_.ssm_val_dim)) * sizeof(float));
			const uint32_t g_sig         = cfg_.ssm_gate_sigmoid ? 1u : 0u;
			const uint32_t vh_int        = cfg_.ssm_v_head_interleaved ? 1u : 0u;
			const uint32_t state_is_bf16 = (state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
			rc = launch(fn_deltanet_batched_, cfg_.ssm_val_heads, n_items, 128u, shared_bytes,
				    lin_qkv_conv_buf_, lin_z_buf_, lin_a_buf_, lin_b_buf_,
				    lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm_w, st.delta_s, lin_y_buf_,
				    batch_slots_buf_, n_items, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim,
				    cfg_.ssm_key_heads, cfg_.ssm_val_heads,
				    cfg_.ssm_key_dim, cfg_.ssm_val_dim, cfg_.rms_eps, g_sig, vh_int, state_is_bf16);
			if (rc != 0)
				return rc;
		}

		return launch_matmul(lin_y_buf_, n_items, lw.ssm_out, nullptr, proj_buf_);
	}

	/* ------------------------------------------------------------------ */
	/* Mamba-2 / ShortConv hybrid mixers + non-gated ReLU^2 FFN helpers     */
	/* ------------------------------------------------------------------ */

	/* x = max(x, 0)^2 in place. */
	int launch_relu2(void *x, uint64_t count) const
	{
		if (count == 0u)
			return 0;
		if (count > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const uint32_t n = static_cast<uint32_t>(count);
		return launch(fn_relu2_, (n + 255u) / 256u, 1u, 256u, 0u, x, n);
	}

	/* Block residual h += scale * delta (cfg_.residual_scale), plain add when the scale is 1. */
	int launch_block_residual(void *h, void *delta, uint32_t count) const
	{
		if (!cfg_.has_residual_scale())
			return launch_add_residual(h, delta, count);
		if (count == 0u)
			return 0;
		const float scale = cfg_.residual_scale;
		return launch(fn_add_scaled_, (count + 255u) / 256u, 1u, 256u, 0u, h, delta, scale,
		              count);
	}

	/*
	 * Mamba-2 mixer (single slot, n_tokens rows) or multi-slot decode (batched: one token per slot of batch_slots_buf_):
	 * in_proj -> causal conv1d + SiLU -> SSM recurrence (sequential kernel, or exact chunked SSD for multi-token prefill without
	 * per-token history) -> post-gate grouped RMSNorm -> out_proj into proj_buf_.
	 */
	int run_mamba2_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                     uint32_t slot_id, bool batched) const
	{
		const uint32_t d_inner = cfg_.ssm_inner_dim;
		const uint32_t d_conv_in = cfg_.ssm_qkv_dim;
		const uint32_t n_heads = cfg_.ssm_val_heads;
		const uint32_t head_dim = cfg_.ssm_val_dim;
		const uint32_t n_groups = cfg_.ssm_key_heads;
		const uint32_t d_state = cfg_.ssm_key_dim;
		const uint32_t in_proj_dim = d_inner + d_conv_in + n_heads;
		const uint32_t row_groups =
			(head_dim + kMamba2RowsPerBlock - 1u) / kMamba2RowsPerBlock;
		const uint32_t is_bf16 =
			(state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
		if (!hy_proj_buf_ || !hy_conv_buf_ || !hy_y_buf_ || !st.delta_s ||
		    (st.conv_bytes > 0u && !st.conv_state))
			return -EINVAL;

		int rc = launch_matmul(x_norm_buf_, n_tokens, lw.ssm_in, lw.ssm_in_bias,
		                       hy_proj_buf_);
		if (rc != 0)
			return rc;

		const uint32_t rec_h = (!batched && slot_id == 0u && rec_history_enabled_ &&
		                        (st.hist_conv || st.hist_s))
		                               ? 1u
		                               : 0u;
		const uint32_t max_sl = rec_history_max_slots_;
		const uint32_t sl_off = st.hist_ssm_cursor;
		void *no_slots = nullptr;
		void *conv_state =
			batched ? st.conv_state : slot_ptr(st.conv_state, slot_id, st.conv_bytes);
		void *s_state = batched ? st.delta_s : slot_ptr(st.delta_s, slot_id, st.s_bytes);
		void *slot_ids = batched ? batch_slots_buf_ : no_slots;
		void *hist_c = st.hist_conv ? st.hist_conv : dummy_buf_;
		void *hist_s = st.hist_s ? st.hist_s : dummy_buf_;

		/* causal depthwise conv1d + rolling conv_state + SiLU over the xBC columns of the in_proj rows */
		rc = launch(fn_m2_conv_, (d_conv_in + 255u) / 256u, batched ? n_tokens : 1u, 256u,
		            0u, hy_proj_buf_, lw.ssm_conv1d_w, lw.ssm_conv1d_bias,
		            conv_state ? conv_state : dummy_buf_, hy_conv_buf_, hist_c, slot_ids,
		            n_tokens, d_conv_in, in_proj_dim, d_inner, cfg_.ssm_conv_kernel, rec_h,
		            max_sl, sl_off);
		if (rc != 0)
			return rc;

		if (!batched && n_tokens > 1u && rec_h == 0u) {
			rc = launch(is_bf16 ? fn_m2_ssd_bf16_ : fn_m2_ssd_f32_, n_heads, row_groups,
			            256u, 0u, hy_proj_buf_, hy_conv_buf_, lw.ssm_dt_bias, lw.ssm_a,
			            lw.ssm_d, s_state, hy_y_buf_, n_tokens, d_inner, d_conv_in,
			            in_proj_dim, n_heads, head_dim, n_groups, d_state,
			            cfg_.ssm_dt_min, cfg_.ssm_dt_max);
		} else {
			rc = launch3d(is_bf16 ? fn_m2_ssm_bf16_ : fn_m2_ssm_f32_, n_heads,
			              row_groups, batched ? n_tokens : 1u, 256u, 0u, hy_proj_buf_,
			              hy_conv_buf_, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_d, s_state,
			              hy_y_buf_, hist_s, slot_ids, n_tokens, d_inner, d_conv_in,
			              in_proj_dim, n_heads, head_dim, n_groups, d_state,
			              cfg_.ssm_dt_min, cfg_.ssm_dt_max, rec_h, max_sl, sl_off);
		}
		if (rc != 0)
			return rc;

		/* rmsnorm_grouped(y * silu(z)) * ssm_norm_w; the convolved rows are dead, so hy_conv_buf_ takes the result */
		rc = launch(fn_m2_gated_norm_, cfg_.effective_ssm_norm_groups(), n_tokens, 256u, 0u,
		            hy_y_buf_, hy_proj_buf_, lw.ssm_norm_w, hy_conv_buf_, n_tokens, d_inner,
		            in_proj_dim, cfg_.effective_ssm_norm_groups(),
		            cfg_.effective_ssm_norm_eps());
		if (rc != 0)
			return rc;
		if (rec_h != 0u)
			st.hist_ssm_cursor += n_tokens;
		return launch_matmul(hy_conv_buf_, n_tokens, lw.ssm_out, lw.ssm_out_bias,
		                     proj_buf_);
	}

	/* LFM2 ShortConv: in_proj -> [B | C | x]; C * causal_conv(B * x) -> out_proj into proj_buf_. */
	int run_shortconv_layer(const HipLayerWeights &lw, HipLayerState &st, uint32_t n_tokens,
	                        uint32_t slot_id, bool batched) const
	{
		const uint32_t d = cfg_.d_model;
		if (!hy_proj_buf_ || !hy_y_buf_ || (st.conv_bytes > 0u && !st.conv_state))
			return -EINVAL;
		int rc =
			launch_matmul(x_norm_buf_, n_tokens, lw.sc_in, lw.sc_in_bias, hy_proj_buf_);
		if (rc != 0)
			return rc;

		const uint32_t rec_h =
			(!batched && slot_id == 0u && rec_history_enabled_ && st.hist_conv) ? 1u
											    : 0u;
		const uint32_t max_sl = rec_history_max_slots_;
		const uint32_t sl_off = st.hist_ssm_cursor;
		void *no_slots = nullptr;
		void *conv_state =
			batched ? st.conv_state : slot_ptr(st.conv_state, slot_id, st.conv_bytes);
		rc = launch(fn_sc_fused_, (d + 255u) / 256u, batched ? n_tokens : 1u, 256u, 0u,
		            hy_proj_buf_, lw.sc_conv_w, lw.sc_conv_bias,
		            conv_state ? conv_state : dummy_buf_, hy_y_buf_,
		            st.hist_conv ? st.hist_conv : dummy_buf_,
		            batched ? batch_slots_buf_ : no_slots, n_tokens, d,
		            cfg_.shortconv_l_cache, rec_h, max_sl, sl_off);
		if (rc != 0)
			return rc;
		if (rec_h != 0u)
			st.hist_ssm_cursor += n_tokens;
		return launch_matmul(hy_y_buf_, n_tokens, lw.sc_out, lw.sc_out_bias, proj_buf_);
	}

	/* ------------------------------------------------------------------ */
	/* DeepSeek-family MLA: attention over the compressed [c_kv | k_pe] KV */
	/* ------------------------------------------------------------------ */

	/* The flash prefill pads q / k and v heads to whole 16-wide WMMA fragments, up to kMlaFlashMaxDim. */
	bool mla_flash_dims_ok() const
	{
		return cfg_.mla.qk_head_dim() <= kMlaFlashMaxDim && cfg_.mla.v_head_dim <= kMlaFlashMaxDim;
	}

	/* Prefill-sized calls attend over decompressed per-head K / V on the matrix cores once their scratch is resident. */
	bool mla_decompress_prefill_ok(uint32_t n_tokens) const
	{
		return n_tokens >= kMlaDecompressMinTokens && active_matmul_path() != MatmulPath::Scalar &&
		       mla_flash_dims_ok() && mla_kvb_buf_ != nullptr && mla_chunk_keys_ >= 16u;
	}

	/* True when this instance runs MLA attention (a worker that serves only experts keeps no attention scratch). */
	bool mla_scratch_wanted() const
	{
		return cfg_.uses_mla() && !experts_only_ && (has_any_mla_ || mtp_.loaded);
	}

	/* True when the decompressed-prefill chunk scratch is provisioned (the Scalar path never uses it). */
	bool mla_prefill_scratch_wanted() const
	{
		return mla_scratch_wanted() && active_matmul_path() != MatmulPath::Scalar && mla_flash_dims_ok();
	}

	/* Keys per decompressed prefill chunk: a bounded K / V working set whatever the context length. */
	uint32_t mla_prefill_chunk_keys() const
	{
		const MlaParams &p         = cfg_.mla;
		const size_t     row_floats = static_cast<size_t>(cfg_.n_heads) * (p.qk_nope_head_dim + p.v_head_dim) +
					      p.kv_lora_rank + std::max<size_t>(1u, p.rope_dim());
		size_t keys = kMlaPrefillScratchBytes / (row_floats * sizeof(float));
		keys        = std::clamp<size_t>(keys, 256u, 8192u);
		const size_t ctx = std::max<size_t>({static_cast<size_t>(max_seq_len_), static_cast<size_t>(cfg_.max_seq_len), 16u});
		keys = std::min(keys, (ctx + 15u) & ~size_t{15u});
		return static_cast<uint32_t>(keys & ~size_t{15u});
	}

	/* Largest Split-K count choose_split_k() can return for cfg_.n_heads (none once one item fills the grid). */
	uint32_t mla_split_capacity() const
	{
		if (cfg_.n_heads == 0u || cfg_.n_heads >= kHipSplitKTargetWg)
			return 1u;
		return std::clamp((kHipSplitKTargetWg + cfg_.n_heads - 1u) / cfg_.n_heads, 2u, kMaxSplitK);
	}

	/* Queries one absorbed attention launch group covers (GLM-5.3 prefill also runs its sparse DSA groups this wide). */
	uint32_t mla_abs_items() const
	{
		return cfg_.is_glm5() ? std::max(kMlaAbsMaxItems, kGlm5SparseItems) : kMlaAbsMaxItems;
	}

	/* True when this instance runs GLM-5.3 Kimi Delta Attention layers (a worker that serves only experts keeps no scratch). */
	bool kda_scratch_wanted() const
	{
		return cfg_.is_glm5() && has_any_kda_ && !experts_only_;
	}

	/* True when this instance runs DSA layers (trunk or MTP block). */
	bool dsa_scratch_wanted() const
	{
		return cfg_.is_glm5() && !experts_only_ && (has_any_dsa_ || (mtp_.loaded && mtp_.layer.has_dsa));
	}

	bool moe_layer_uses_limited_path(const HipLayerWeights &lw) const
	{
		if (!lw.is_moe || lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid())
			return false;
		return cfg_.swiglu_limit > 0.0f || cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
		       cfg_.moe_ffn_act == FfnActivation::GeGluTanh || lw.moe_non_gated ||
		       lw.moe_latent_dim > 0u ||
		       (lw.moe_fused_gate_up && cfg_.moe_gate_up_interleaved) ||
		       lw.moe_gate_up_exps_bias != nullptr || lw.moe_gate_exps_bias != nullptr ||
		       lw.moe_up_exps_bias != nullptr || lw.moe_down_exps_bias != nullptr;
	}

	/* True when routed experts run through the per-expert gather/matmul/scatter path instead of fused registry kernels. */
	bool moe_limit_scratch_wanted() const
	{
		if (!(has_any_moe_ || (mtp_.loaded && mtp_.layer.is_moe)))
			return false;
		if (cfg_.swiglu_limit > 0.0f || cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
		    cfg_.moe_ffn_act == FfnActivation::GeGluTanh || cfg_.moe_gate_up_interleaved)
			return true;
		for (const auto &lw : layers_) {
			if (moe_layer_uses_limited_path(lw))
				return true;
		}
		return mtp_.loaded && moe_layer_uses_limited_path(mtp_.layer);
	}

	uint32_t mla_split_count(uint32_t n_items, uint32_t max_seq) const
	{
		return std::clamp(choose_split_k(max_seq, cfg_.n_heads, n_items, kHipSplitKTargetWg), 1u, mla_splitk_cap_);
	}

	/* Latent cache geometry: the paged pool in the configured KV type, or the contiguous FP16 cache of the MTP block. */
	struct MlaCacheView {
		uint32_t kv_type;
		uint32_t row_bytes;
		uint32_t max_blocks;
	};

	MlaCacheView mla_cache_view(bool contiguous) const
	{
		MlaCacheView v{};
		v.kv_type    = contiguous ? static_cast<uint32_t>(KvCacheType::F16)
					  : static_cast<uint32_t>(state_coord_.kv_type_k());
		v.row_bytes  = contiguous ? static_cast<uint32_t>(cfg_.mla.kv_row_elems() * sizeof(uint16_t))
					  : static_cast<uint32_t>(state_coord_.k_row_bytes());
		v.max_blocks = state_coord_.has_paged_kv() ? state_coord_.kv_pool().max_blocks_per_slot() : 0u;
		return v;
	}

	/* RoPE of the positional slice of n_tokens x n_heads vectors (q heads, or the single shared k_pe row). */
	int launch_mla_rope(void *vec,
			    uint32_t n_tokens,
			    uint32_t n_heads,
			    uint32_t row_stride,
			    uint32_t head_stride,
			    uint32_t rope_offset,
			    uint32_t pos_base,
			    bool batched) const
	{
		const MlaParams &p     = cfg_.mla;
		const uint32_t   rope  = p.rope_dim();
		const uint64_t   total = static_cast<uint64_t>(n_tokens) * n_heads * (rope >> 1);
		if (total == 0u)
			return 0;
		return launch(fn_mla_rope_, static_cast<unsigned int>((total + 255u) / 256u), 1u, 256u, 0u,
			      vec, mla_inv_freq_buf_, batched ? batch_positions_buf_ : dummy_buf_,
			      n_tokens, n_heads, row_stride, head_stride, rope_offset, rope, pos_base,
			      batched ? 1u : 0u, p.rope_yarn_mscale, p.rope_interleave ? 0u : 1u);
	}

	/* kv_a RMSNorm of c_kv + the finished [c_kv | k_pe] row into the latent cache (paged pool or contiguous MTP cache). */
	int launch_mla_kv_commit(const HipLayerWeights &lw,
				 void *k_cache,
				 uint32_t n_tokens,
				 uint32_t slot_id,
				 uint32_t pos_base,
				 bool batched,
				 bool contiguous) const
	{
		const MlaParams    &p    = cfg_.mla;
		const MlaCacheView  view = mla_cache_view(contiguous);
		return launch(fn_mla_kv_commit_, n_tokens, 1u, 256u, 0u,
			      mla_kv_raw_buf_, lw.mla_kv_a_norm_w, k_cache, block_table_buf_ ? block_table_buf_ : dummy_buf_,
			      batched ? batch_slots_buf_ : dummy_buf_, batched ? batch_positions_buf_ : dummy_buf_,
			      n_tokens, p.kv_lora_rank, p.rope_dim(), p.kv_row_elems(), slot_id, pos_base,
			      view.max_blocks, view.kv_type, view.row_bytes, batched ? 1u : 0u, contiguous ? 1u : 0u,
			      cfg_.rms_eps);
	}

	/* q / kv_a projections, RoPE and the latent-row commit of n_tokens tokens; their attention follows. */
	int mla_project_and_commit(const HipLayerWeights &lw,
				   HipLayerState &st,
				   uint32_t n_tokens,
				   uint32_t slot_id,
				   uint32_t pos,
				   bool batched,
				   bool is_mtp) const
	{
		const MlaParams &p    = cfg_.mla;
		const uint32_t   H    = cfg_.n_heads;
		const uint32_t   dq   = p.qk_head_dim();
		const uint32_t   rope = p.rope_dim();
		const uint32_t   row  = p.kv_row_elems();

		int rc = 0;
		if (lw.mla_q_lora) {
			rc = launch_matmul(x_norm_buf_, n_tokens, lw.mla_q_a, lw.mla_q_a_bias, mla_qa_buf_);
			if (rc != 0)
				return rc;
			rc = launch_rmsnorm(mla_qa_buf_, 0u, lw.mla_q_a_norm_w, mla_qan_buf_,
					    n_tokens, p.q_lora_rank, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			rc = launch_matmul(mla_qan_buf_, n_tokens, lw.mla_q_b, nullptr, mla_q_buf_);
		} else {
			rc = launch_matmul(x_norm_buf_, n_tokens, lw.mla_q, lw.mla_q_bias, mla_q_buf_);
		}
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.mla_kv_a, lw.mla_kv_a_bias, mla_kv_raw_buf_);
		if (rc != 0)
			return rc;

		if (rope > 0u) {
			rc = launch_mla_rope(mla_q_buf_, n_tokens, H, H * dq, dq, p.qk_nope_head_dim, pos, batched);
			if (rc != 0)
				return rc;
			rc = launch_mla_rope(mla_kv_raw_buf_, n_tokens, 1u, row, 0u, p.kv_lora_rank, pos, batched);
			if (rc != 0)
				return rc;
		}
		return launch_mla_kv_commit(lw, is_mtp ? st.k_cache : st.k_pool, n_tokens, slot_id, pos, batched, is_mtp);
	}

	/*
	 * Absorbed attention (the decode formulation): the query moves into the latent space
	 * (q_abs = W_UK^T q_nope), Split-K FlashDecoding reads only the compressed rows, and W_UV maps the latent
	 * output back per head. Serves decode, small chunks, batched slots and prefill without matrix cores.
	 * Batched items sit at positions batch_positions_buf_[i] of slot batch_slots_buf_[i]; an unbatched call
	 * covers positions [pos_base, pos_base + n_items) of slot_id in sub-chunks of mla_abs_items() tokens.
	 */
	int mla_attend_absorbed(const HipLayerWeights &lw,
				void *k_cache,
				uint32_t n_items,
				uint32_t slot_id,
				uint32_t pos_base,
				bool batched,
				uint32_t batched_max_seq,
				bool contiguous) const
	{
		if (!splitk_o_buf_ || !splitk_ml_buf_ || !mla_qabs_buf_ || !mla_olat_buf_)
			return -EINVAL;
		const MlaParams    &p     = cfg_.mla;
		const MlaCacheView  view  = mla_cache_view(contiguous);
		const uint32_t      H     = cfg_.n_heads;
		const uint32_t      nope  = p.qk_nope_head_dim;
		const uint32_t      rope  = p.rope_dim();
		const uint32_t      dq    = p.qk_head_dim();
		const uint32_t      dv    = p.v_head_dim;
		const uint32_t      kvl   = p.kv_lora_rank;
		void               *bt    = block_table_buf_ ? block_table_buf_ : dummy_buf_;
		void               *w_kvb = lw.mla_kv_b.bufs[0];

		for (uint32_t off = 0u; off < n_items; off += mla_abs_items()) {
			const uint32_t n       = std::min(mla_abs_items(), n_items - off);
			void          *q_c     = ptr_add_bytes(mla_q_buf_, static_cast<size_t>(off) * H * dq * sizeof(float));
			void          *attn_c  = ptr_add_bytes(mla_attn_buf_, static_cast<size_t>(off) * H * dv * sizeof(float));
			void          *slots_c = batched
						     ? ptr_add_bytes(batch_slots_buf_, static_cast<size_t>(off) * sizeof(uint32_t))
						     : dummy_buf_;
			void          *poss_c  = batched
						     ? ptr_add_bytes(batch_positions_buf_, static_cast<size_t>(off) * sizeof(uint32_t))
						     : dummy_buf_;
			const uint32_t max_seq = batched ? batched_max_seq : (pos_base + off + n);
			const uint32_t ns      = mla_split_count(n, max_seq);

			int rc = launch3d(fn_mla_absorb_q_, H, n, (kvl + 127u) / 128u, 128u, 0u,
					  q_c, w_kvb, mla_qabs_buf_, n, H, nope, dv, kvl, dq);
			if (rc != 0)
				return rc;
			rc = launch3d(fn_mla_p1_, H, n, ns, 128u, 0u,
				      mla_qabs_buf_, q_c, k_cache, bt, splitk_o_buf_, splitk_ml_buf_,
				      slots_c, poss_c,
				      n, H, kvl, rope, dq, nope, slot_id, pos_base + off, view.max_blocks, view.kv_type,
				      view.row_bytes, batched ? 1u : 0u, contiguous ? 1u : 0u, ns, p.attn_scale);
			if (rc != 0)
				return rc;
			rc = launch(fn_mla_p2_, H, n, 128u, 0u, splitk_o_buf_, splitk_ml_buf_, mla_olat_buf_,
				    n, H, kvl, ns, view.kv_type);
			if (rc != 0)
				return rc;
			rc = launch3d(fn_mla_absorb_o_, H, n, (dv + 15u) / 16u, 128u, 0u,
				      mla_olat_buf_, w_kvb, attn_c, n, H, nope, dv, kvl);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/*
	 * Decompressed attention (the prefill formulation): the latent rows [0, pos + n_tokens) are dequantized chunk
	 * by chunk, expanded to per-head k_nope | v by the dense kv_b matmul, and attended by the matrix-core flash
	 * kernel, whose running softmax state carries across the chunks. Reads the same rows decode reads.
	 */
	int mla_attend_decompressed(const HipLayerWeights &lw,
				    void *k_cache,
				    uint32_t n_tokens,
				    uint32_t slot_id,
				    uint32_t pos,
				    bool contiguous) const
	{
		const MlaParams    &p    = cfg_.mla;
		const MlaCacheView  view = mla_cache_view(contiguous);
		const uint32_t      H    = cfg_.n_heads;
		const uint32_t      nope = p.qk_nope_head_dim;
		const uint32_t      rope = p.rope_dim();
		const uint32_t      dv   = p.v_head_dim;
		const uint32_t      kvl  = p.kv_lora_rank;
		void               *bt   = block_table_buf_ ? block_table_buf_ : dummy_buf_;
		const uint32_t      total = pos + n_tokens;

		for (uint32_t c0 = 0u; c0 < total; c0 += mla_chunk_keys_) {
			const uint32_t nk = std::min(mla_chunk_keys_, total - c0);
			int rc = launch(fn_mla_gather_, nk, 1u, 256u, 0u,
					k_cache, bt, mla_ckv_buf_, mla_kpe_buf_, nk, c0, kvl, rope, slot_id,
					view.max_blocks, view.kv_type, view.row_bytes, contiguous ? 1u : 0u);
			if (rc != 0)
				return rc;
			rc = launch_matmul(mla_ckv_buf_, nk, lw.mla_kv_b, nullptr, mla_kvb_buf_);
			if (rc != 0)
				return rc;
			rc = launch(fn_mla_flash_, H, (n_tokens + kHipFlashAttnTileQ - 1u) / kHipFlashAttnTileQ, 128u, 0u,
				    mla_q_buf_, mla_kvb_buf_, mla_kpe_buf_, mla_attn_buf_, mla_ml_buf_,
				    n_tokens, H, nope, rope, dv, pos, c0, nk,
				    (c0 == 0u) ? 1u : 0u, (c0 + nk >= total) ? 1u : 0u, p.attn_scale);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* One MLA attention sublayer for n_tokens consecutive tokens of one slot (or of the slot-0 MTP block). */
	int run_mla_attention(const HipLayerWeights &lw,
			      HipLayerState &st,
			      uint32_t pos,
			      uint32_t n_tokens,
			      uint32_t slot_id,
			      bool is_mtp) const
	{
		int rc = mla_project_and_commit(lw, st, n_tokens, slot_id, pos, /*batched=*/false, is_mtp);
		if (rc != 0)
			return rc;
		void *k_cache = is_mtp ? st.k_cache : st.k_pool;
		rc = mla_decompress_prefill_ok(n_tokens)
			     ? mla_attend_decompressed(lw, k_cache, n_tokens, slot_id, pos, is_mtp)
			     : mla_attend_absorbed(lw, k_cache, n_tokens, slot_id, pos, /*batched=*/false, 0u, is_mtp);
		if (rc != 0)
			return rc;
		return launch_matmul(mla_attn_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	/* One MLA attention sublayer for n_items single-token decode items of distinct slots (batched decode). */
	int run_mla_attention_batched(const HipLayerWeights &lw,
				      HipLayerState &st,
				      const uint32_t *positions,
				      uint32_t n_items) const
	{
		int rc = mla_project_and_commit(lw, st, n_items, 0u, 0u, /*batched=*/true, /*is_mtp=*/false);
		if (rc != 0)
			return rc;
		uint32_t max_seq = 0u;
		for (uint32_t i = 0u; i < n_items; i++)
			max_seq = std::max(max_seq, positions[i] + 1u);
		rc = mla_attend_absorbed(lw, st.k_pool, n_items, 0u, 0u, /*batched=*/true, max_seq, /*contiguous=*/false);
		if (rc != 0)
			return rc;
		return launch_matmul(mla_attn_buf_, n_items, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	/* ------------------------------------------------------------------ */
	/* GLM-5.3-Flash: generalized mHC, Kimi Delta Attention, DSA (glm5_ops.hip) */
	/* ------------------------------------------------------------------ */

	/*
	 * mHC pre-mix of one GLM-5.3 site: the mix is the flat stream state's projection by fn, RMS-normalized; its Sinkhorn
	 * gates collapse the streams, the layer's RMSNorm yields the branch input (x_norm_buf_) and the post | comb record the
	 * matching glm5_hc_post folds the branch output back with lands in mhc_inject_buf_.
	 */
	int run_glm5_hc_pre(const HipGlm5Hc &hc, void *norm_w, uint32_t n_tokens) const
	{
		const uint32_t hcm  = cfg_.hc_mult;
		const uint32_t rows = (2u + hcm) * hcm;
		const uint32_t flat = hcm * cfg_.d_model;
		int rc = launch(fn_glm5_hc_mix_dot_, rows, n_tokens, 256u, 0u,
				hidden_buf_, hc.fn, glm5_hc_dots_buf_, glm5_hc_sumsq_buf_, n_tokens, rows, flat);
		if (rc != 0)
			return rc;
		return launch(fn_glm5_hc_pre_, n_tokens, 1u, 256u, 0u,
			      hidden_buf_, glm5_hc_dots_buf_, glm5_hc_sumsq_buf_, hc.base, hc.scale, norm_w,
			      x_norm_buf_, mhc_inject_buf_, n_tokens, hcm, cfg_.d_model,
			      cfg_.glm5.sinkhorn_iters, cfg_.glm5.hc_eps, cfg_.rms_eps);
	}

	/* hidden[t][s] = post[s] * branch[t] + sum_j comb[j][s] * hidden[t][j], in place. */
	int run_glm5_hc_post(void *branch, uint32_t n_tokens) const
	{
		return launch(fn_glm5_hc_post_, (cfg_.d_model + 255u) / 256u, n_tokens, 256u, 0u,
			      hidden_buf_, branch, mhc_inject_buf_, n_tokens, cfg_.hc_mult, cfg_.d_model);
	}

	/*
	 * One KDA sublayer for n_tokens tokens of slot_id (decode-sized calls step token by token, prefill-sized calls run the
	 * chunked WY form) or, batched, for n_tokens single-token items of the slots in batch_slots_buf_. Unbatched calls
	 * longer than the scratch (kda_rows_ tokens) run in passes: the conv history and the delta-rule state carry across them
	 * exactly as across two calls.
	 */
	int run_kda_attention(const HipLayerWeights &lw,
			      HipLayerState &st,
			      uint32_t n_tokens,
			      uint32_t slot_id,
			      bool batched) const
	{
		const KdaParams &kp = cfg_.glm5.kda;
		const uint32_t   W  = kp.width();
		const uint32_t   H  = kp.num_heads;
		const uint32_t   hd = kp.head_dim;
		const uint32_t   K  = kp.conv_kernel;
		/* conv_kernel == 1 keeps no convolution history: such a layer holds no conv_state, only the delta-rule state */
		if (!kda_raw_buf_ || kda_rows_ == 0u || (st.conv_bytes > 0u && !st.conv_state) || !st.delta_s ||
		    (batched && n_tokens > kda_rows_))
			return -EINVAL;

		const uint32_t d      = cfg_.d_model;
		const uint32_t stride = kda_rows_ * W; /* elements between the q | k | v streams of the scratch */
		const uint32_t b_flag = batched ? 1u : 0u;
		const bool     rec    = !batched && slot_id == 0u && rec_history_enabled_ &&
					(st.conv_bytes == 0u || st.hist_conv) && st.hist_s;
		const uint32_t rec_h  = rec ? 1u : 0u;
		const uint32_t max_sl = rec_history_max_slots_;
		const uint32_t sl_off = st.hist_ssm_cursor;
		const float    q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
		const float    eps     = 1e-6f;
		void *slots  = batched ? batch_slots_buf_ : dummy_buf_;
		void *hist_c = st.hist_conv ? st.hist_conv : dummy_buf_;
		void *conv_st = st.conv_state ? st.conv_state : dummy_buf_; /* conv_kernel == 1: kept nowhere, never dereferenced */
		void *hist_s = st.hist_s ? st.hist_s : dummy_buf_;
		void *raw_k  = ptr_add_bytes(kda_raw_buf_, static_cast<size_t>(stride) * sizeof(float));
		void *raw_v  = ptr_add_bytes(kda_raw_buf_, static_cast<size_t>(2u) * stride * sizeof(float));
		void *conv_k = ptr_add_bytes(kda_conv_buf_, static_cast<size_t>(stride) * sizeof(float));
		void *conv_v = ptr_add_bytes(kda_conv_buf_, static_cast<size_t>(2u) * stride * sizeof(float));

		for (uint32_t t0 = 0u; t0 < n_tokens; t0 += kda_rows_) {
			const uint32_t m = std::min(kda_rows_, n_tokens - t0);
			void *x   = ptr_add_bytes(x_norm_buf_, static_cast<size_t>(t0) * d * sizeof(float));
			void *out = ptr_add_bytes(proj_buf_, static_cast<size_t>(t0) * d * sizeof(float));

			int rc = launch_matmul(x, m, lw.attn_q, nullptr, kda_raw_buf_);
			if (rc == 0)
				rc = launch_matmul(x, m, lw.attn_k, nullptr, raw_k);
			if (rc == 0)
				rc = launch_matmul(x, m, lw.attn_v, nullptr, raw_v);
			if (rc == 0)
				rc = launch_matmul(x, m, lw.kda_f_a, nullptr, kda_low_buf_);
			if (rc == 0)
				rc = launch_matmul(kda_low_buf_, m, lw.kda_f_b, nullptr, kda_f_buf_);
			if (rc == 0)
				rc = launch_matmul(x, m, lw.kda_g_a, nullptr, kda_low_buf_);
			if (rc == 0)
				rc = launch_matmul(kda_low_buf_, m, lw.kda_g_b, nullptr, kda_g_buf_);
			if (rc == 0)
				rc = launch_matmul(x, m, lw.kda_b, nullptr, kda_b_buf_);
			if (rc != 0)
				return rc;

			/* per-channel log-decay of the f projection and beta = sigmoid(b), both in place */
			rc = launch(fn_kda_decay_gate_, (m * W + 255u) / 256u, 1u, 256u, 0u,
				    kda_f_buf_, lw.kda_dt_bias, lw.kda_a_log, kda_b_buf_, m, H, hd, kp.gate_lower_bound);
			if (rc != 0)
				return rc;

			/* causal depthwise convolution + SiLU of q | k | v, carrying (and optionally recording) the history */
			rc = launch3d(fn_kda_conv_silu_, (W + 255u) / 256u, 3u, batched ? m : 1u, 256u, 0u,
				      kda_raw_buf_, lw.kda_conv, conv_st, kda_conv_buf_, hist_c, slots,
				      m, W, K, slot_id, stride, b_flag, rec_h, max_sl, sl_off + t0);
			if (rc != 0)
				return rc;

			const uint32_t state_is_bf16 = (state_coord_.live_state_format() == RecurrentStateFormat::Bf16) ? 1u : 0u;
			if (!batched && !rec && m >= kMlaDecompressMinTokens) {
				const uint32_t n_chunks = (m + kKdaChunkSize - 1u) / kKdaChunkSize;
				rc = launch(fn_kda_wy_prep_, n_chunks, H, 256u, 0u,
					    kda_conv_buf_, conv_k, conv_v, kda_f_buf_, kda_b_buf_,
					    kda_w_buf_, kda_u_buf_, kda_qd_buf_, kda_kd_buf_, kda_aq_buf_, kda_gl_buf_,
					    m, n_chunks, H, hd, q_scale, eps);
				if (rc == 0)
					rc = launch(fn_kda_wy_state_, H, (hd + 15u) / 16u, 128u, 0u,
						    kda_w_buf_, kda_u_buf_, kda_qd_buf_, kda_kd_buf_, kda_aq_buf_, kda_gl_buf_,
						    st.delta_s, kda_y_buf_, m, n_chunks, H, hd, slot_id, state_is_bf16);
			} else {
				rc = launch(fn_kda_decode_step_, H, batched ? m : 1u, 128u, 0u,
					    kda_conv_buf_, conv_k, conv_v, kda_f_buf_, kda_b_buf_, st.delta_s, kda_y_buf_,
					    hist_s, slots, m, H, hd, slot_id, b_flag, rec_h, max_sl, sl_off + t0,
					    q_scale, eps, state_is_bf16);
			}
			if (rc != 0)
				return rc;

			rc = launch(fn_kda_o_norm_gate_, H, m, 128u, 0u, kda_y_buf_, kda_g_buf_, lw.kda_o_norm, m, H, hd, cfg_.rms_eps);
			if (rc == 0)
				rc = launch_matmul(kda_y_buf_, m, lw.attn_output, nullptr, out);
			if (rc != 0)
				return rc;
		}
		if (rec)
			st.hist_ssm_cursor += n_tokens;
		return 0;
	}

	/*
	 * Leading items of positions [pos, pos + n) that attend every key: a query with seq = position + 1 pooled-block
	 * count seq / kpool <= topk / kpool selects all of them, so the dense latent attention serves it exactly.
	 */
	uint32_t dsa_dense_prefix(uint32_t pos, uint32_t n) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		const uint64_t limit = static_cast<uint64_t>(dp.topk / dp.kpool + 1u) * dp.kpool - 1u; /* largest such seq */
		return (limit <= pos) ? 0u : static_cast<uint32_t>(std::min<uint64_t>(n, limit - pos));
	}

	uint32_t dsa_idx_rows(const HipLayerState &st) const
	{
		return static_cast<uint32_t>(st.dsa_idx_bytes / (2u * static_cast<size_t>(cfg_.glm5.dsa.head_dim) * sizeof(float)));
	}

	/*
	 * The indexer's per-token rows of n_tokens tokens: key (LayerNorm + RoPE) and key-pool gate land as [key | gate]
	 * at the token's position of its slot; the head weights stay in dsa_iw_buf_ for the sparse groups. An uncompressed
	 * indexer (kpool == 1) has no key-pool gate: its rows carry a zero gate half and the block is its own pooled key.
	 */
	int dsa_index_commit(const HipLayerWeights &lw,
			     const HipLayerState &st,
			     uint32_t n_tokens,
			     uint32_t slot_id,
			     uint32_t pos,
			     bool batched) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		if (!dsa_ik_buf_ || !st.dsa_idx)
			return -EINVAL;
		int rc = launch_matmul(x_norm_buf_, n_tokens, lw.dsa_wk, nullptr, dsa_ik_buf_);
		if (rc == 0 && dp.kpool > 1u)
			rc = launch_matmul(x_norm_buf_, n_tokens, lw.dsa_gate, nullptr, dsa_ig_buf_);
		if (rc == 0)
			rc = launch_matmul(x_norm_buf_, n_tokens, lw.dsa_wproj, nullptr, dsa_iw_buf_);
		if (rc != 0)
			return rc;
		return launch(fn_dsa_k_commit_, n_tokens, 1u, 256u, 0u,
			      dsa_ik_buf_, dsa_ig_buf_, lw.dsa_k_norm_w, lw.dsa_k_norm_b ? lw.dsa_k_norm_b : dummy_buf_,
			      mla_inv_freq_buf_ ? mla_inv_freq_buf_ : dummy_buf_, st.dsa_idx,
			      batched ? batch_slots_buf_ : dummy_buf_, batched ? batch_positions_buf_ : dummy_buf_,
			      n_tokens, dp.head_dim, cfg_.mla.rope_dim(), slot_id, pos, dsa_idx_rows(st),
			      batched ? 1u : 0u, lw.dsa_k_norm_b ? 1u : 0u, dp.kpool > 1u ? 1u : 0u, dp.rope_interleave ? 0u : 1u, 1e-6f);
	}

	/*
	 * Pooled keys of the blocks that rows [pos, pos + n) of one slot complete. Blocks from the first one not pooled yet (or
	 * from the block of pos, which a rewind or restore may have left stale) up to the last complete one are rebuilt.
	 */
	int dsa_pool_range(const HipLayerWeights &lw, HipLayerState &st, uint32_t slot, uint32_t pos, uint32_t n) const
	{
		const DsaIndexerParams &dp = cfg_.glm5.dsa;
		if (slot >= st.dsa_pooled.size() || !st.dsa_pool)
			return -EINVAL;
		const uint32_t first = std::min(st.dsa_pooled[slot], pos / dp.kpool);
		const uint32_t end   = (pos + n) / dp.kpool;
		if (end > first) {
			int rc = launch(fn_dsa_kpool_, end - first, 1u, 256u, 0u,
					slot_ptr(st.dsa_idx, slot, st.dsa_idx_bytes), dp.kpool > 1u ? lw.dsa_ape : dummy_buf_,
					slot_ptr(st.dsa_pool, slot, st.dsa_pool_bytes), first, dp.kpool, dp.head_dim,
					dp.kpool > 1u ? 1u : 0u);
			if (rc != 0)
				return rc;
		}
		st.dsa_pooled[slot] = end;
		return 0;
	}

	/*
	 * Sparse absorbed attention of items [first, first + n_items) of the per-token buffers, in groups of kGlm5SparseItems:
	 * indexer queries, block scores over the pooled keys, exact top-(topk / kpool) block selection and Split-K attention over
	 * the selected blocks plus the tail tokens. Unbatched items sit at positions pos + row of slot_id; batched items (one per
	 * slot, n_items <= kGlm5SparseItems) at the positions / slots of the batch metadata. An item whose pooled block count fits
	 * the selection attends every key.
	 */
	int dsa_attend_sparse(const HipLayerWeights &lw,
			      const HipLayerState &st,
			      void *k_cache,
			      uint32_t first,
			      uint32_t n_items,
			      uint32_t slot_id,
			      uint32_t pos,
			      bool batched,
			      uint32_t batched_max_pos,
			      bool contiguous) const
	{
		if (!dsa_iq_buf_ || !dsa_scores_buf_ || !dsa_sel_buf_ || !dsa_cnt_buf_ || !splitk_o_buf_ || !splitk_ml_buf_ ||
		    !mla_qabs_buf_ || !mla_olat_buf_ || !st.dsa_pool || (batched && n_items > kGlm5SparseItems))
			return -EINVAL;
		const DsaIndexerParams &dp   = cfg_.glm5.dsa;
		const MlaParams        &p    = cfg_.mla;
		const MlaCacheView      view = mla_cache_view(contiguous);
		const uint32_t H     = cfg_.n_heads;
		const uint32_t nope  = p.qk_nope_head_dim;
		const uint32_t rope  = p.rope_dim();
		const uint32_t dq    = p.qk_head_dim();
		const uint32_t dv    = p.v_head_dim;
		const uint32_t kvl   = p.kv_lora_rank;
		const uint32_t ih    = dp.n_heads;
		const uint32_t id    = dp.head_dim;
		const uint32_t kpool = dp.kpool;
		const uint32_t keep  = dp.topk / dp.kpool;
		const uint32_t max_blk     = static_cast<uint32_t>(dsa_scores_max_blk_);
		const uint32_t pool_blocks = static_cast<uint32_t>(st.dsa_pool_bytes / (static_cast<size_t>(id) * sizeof(float)));
		const float    w_scale     = 1.0f / std::sqrt(static_cast<float>(ih) * static_cast<float>(id));
		const uint32_t b_flag      = batched ? 1u : 0u;
		const uint32_t c_flag      = contiguous ? 1u : 0u;
		void *bt    = block_table_buf_ ? block_table_buf_ : dummy_buf_;
		void *w_kvb = lw.mla_kv_b.bufs[0];
		void *slots = batched ? batch_slots_buf_ : dummy_buf_;
		void *poss  = batched ? batch_positions_buf_ : dummy_buf_;

		for (uint32_t off = 0u; off < n_items; off += kGlm5SparseItems) {
			const uint32_t m   = std::min(kGlm5SparseItems, n_items - off);
			const uint32_t row = first + off;
			const uint32_t gp  = pos + row; /* position of the group's first item (unbatched) */
			void *q_c    = ptr_add_bytes(mla_q_buf_, static_cast<size_t>(row) * H * dq * sizeof(float));
			void *qr_c   = ptr_add_bytes(mla_qan_buf_, static_cast<size_t>(row) * p.q_lora_rank * sizeof(float));
			void *iw_c   = ptr_add_bytes(dsa_iw_buf_, static_cast<size_t>(row) * ih * sizeof(float));
			void *attn_c = ptr_add_bytes(mla_attn_buf_, static_cast<size_t>(row) * H * dv * sizeof(float));
			const uint32_t max_pos = batched ? batched_max_pos : (gp + m - 1u);
			const uint32_t max_np  = (max_pos + 1u) / kpool;
			const uint32_t ns      = mla_split_count(m, std::min(max_pos + 1u, dp.topk + kpool));

			/* indexer queries: iq = qr . wq_b, RoPE on the positional head of each indexer head */
			int rc = launch_matmul(qr_c, m, lw.dsa_wq_b, nullptr, dsa_iq_buf_);
			if (rc == 0 && rope > 0u) {
				const uint64_t total = static_cast<uint64_t>(m) * ih * (rope >> 1);
				rc = launch(fn_mla_rope_, (total + 255u) / 256u, 1u, 256u, 0u,
					    dsa_iq_buf_, mla_inv_freq_buf_, poss, m, ih, ih * id, id, 0u, rope, gp,
					    b_flag, 1.0f, dp.rope_interleave ? 0u : 1u);
			}
			/* absorbed MLA queries: q_abs = W_UK^T q_nope */
			if (rc == 0)
				rc = launch3d(fn_mla_absorb_q_, H, m, (kvl + 127u) / 128u, 128u, 0u,
					      q_c, w_kvb, mla_qabs_buf_, m, H, nope, dv, kvl, dq);
			/* block scores, exact top-k block selection (ascending), absorbed Split-K attention over the selection */
			if (rc == 0)
				rc = launch(fn_dsa_score_, (max_np + kDsaScoreBlocks - 1u) / kDsaScoreBlocks, m, 256u, 0u,
					    dsa_iq_buf_, iw_c, st.dsa_pool, dsa_scores_buf_, slots, poss, m, ih, id, kpool, keep,
					    slot_id, gp, pool_blocks, max_blk, b_flag, w_scale);
			if (rc == 0)
				rc = launch(fn_dsa_topk_, m, 1u, 256u, 0u,
					    dsa_scores_buf_, poss, dsa_sel_buf_, dsa_cnt_buf_, m, kpool, keep, max_blk, gp, b_flag);
			if (rc == 0)
				rc = launch3d(fn_mla_sparse_p1_, H, m, ns, 128u, 0u,
					      mla_qabs_buf_, q_c, k_cache, bt, dsa_sel_buf_, dsa_cnt_buf_,
					      splitk_o_buf_, splitk_ml_buf_, slots, poss, m, H, kvl, rope, dq, nope,
					      slot_id, gp, view.max_blocks, view.kv_type, view.row_bytes, b_flag, c_flag, ns,
					      kpool, keep, p.attn_scale);
			if (rc == 0)
				rc = launch(fn_mla_sparse_p2_, H, m, 128u, 0u,
					    splitk_o_buf_, splitk_ml_buf_, mla_olat_buf_,
					    m, H, kvl, ns, view.kv_type);
			if (rc == 0)
				rc = launch3d(fn_mla_absorb_o_, H, m, (dv + 15u) / 16u, 128u, 0u,
					      mla_olat_buf_, w_kvb, attn_c, m, H, nope, dv, kvl);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	/* One DSA attention sublayer for n_tokens consecutive tokens of one slot (or of the slot-0 MTP block). */
	int run_dsa_attention(const HipLayerWeights &lw,
			      HipLayerState &st,
			      uint32_t pos,
			      uint32_t n_tokens,
			      uint32_t slot_id,
			      bool is_mtp) const
	{
		int rc = mla_project_and_commit(lw, st, n_tokens, slot_id, pos, /*batched=*/false, is_mtp);
		if (rc == 0)
			rc = dsa_index_commit(lw, st, n_tokens, slot_id, pos, /*batched=*/false);
		if (rc == 0)
			rc = dsa_pool_range(lw, st, slot_id, pos, n_tokens);
		if (rc != 0)
			return rc;

		void *k_cache = is_mtp ? st.k_cache : st.k_pool;
		const uint32_t nd = dsa_dense_prefix(pos, n_tokens);
		if (nd > 0u) {
			rc = mla_decompress_prefill_ok(nd)
				     ? mla_attend_decompressed(lw, k_cache, nd, slot_id, pos, is_mtp)
				     : mla_attend_absorbed(lw, k_cache, nd, slot_id, pos, /*batched=*/false, 0u, is_mtp);
			if (rc != 0)
				return rc;
		}
		if (nd < n_tokens) {
			rc = dsa_attend_sparse(lw, st, k_cache, nd, n_tokens - nd, slot_id, pos, /*batched=*/false, 0u, is_mtp);
			if (rc != 0)
				return rc;
		}
		return launch_matmul(mla_attn_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	/* One DSA attention sublayer for n_items single-token decode items of distinct slots (batched decode). */
	int run_dsa_attention_batched(const HipLayerWeights &lw,
				      HipLayerState &st,
				      const uint32_t *slots,
				      const uint32_t *positions,
				      uint32_t n_items) const
	{
		int rc = mla_project_and_commit(lw, st, n_items, 0u, 0u, /*batched=*/true, /*is_mtp=*/false);
		if (rc == 0)
			rc = dsa_index_commit(lw, st, n_items, 0u, 0u, /*batched=*/true);
		if (rc != 0)
			return rc;
		uint32_t max_pos   = 0u;
		bool     all_dense = true;
		for (uint32_t i = 0u; i < n_items; i++) {
			rc = dsa_pool_range(lw, st, slots[i], positions[i], 1u);
			if (rc != 0)
				return rc;
			max_pos   = std::max(max_pos, positions[i]);
			all_dense = all_dense && dsa_dense_prefix(positions[i], 1u) == 1u;
		}
		rc = all_dense ? mla_attend_absorbed(lw, st.k_pool, n_items, 0u, 0u, /*batched=*/true, max_pos + 1u, false)
			       : dsa_attend_sparse(lw, st, st.k_pool, 0u, n_items, 0u, 0u, /*batched=*/true, max_pos, false);
		if (rc != 0)
			return rc;
		return launch_matmul(mla_attn_buf_, n_items, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	int run_attention_sublayer_impl(const HipLayerWeights &lw,
					HipLayerState &st,
					uint32_t pos,
					uint32_t n_tokens,
					uint32_t slot_id,
					const uint32_t *batch_slots,
					const uint32_t *batch_positions,
					bool is_mtp = false,
					const GraphDecodeStep *ind = nullptr,
					HipScopeLayerCtx *scope_ctx = nullptr,
					bool pre_attn_norm_done = false,
					bool defer_post_residual = false) const
	{
		int rc = 0;
		if (cfg_.parallel_attn_ffn && !par_norm_buf_)
			return -EINVAL;
		void *attn_in = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;
		if (lw.glm5_hc_attn.valid) {
			rc = run_glm5_hc_pre(lw.glm5_hc_attn, lw.attn_norm_w, n_tokens);
		} else if (lw.hc_attn.valid) {
			rc = run_mhc_pre_mix(hidden_buf_, 0u, lw.hc_attn,
					     n_tokens, x_norm_buf_, mhc_inject_buf_);
			if (rc == 0 && d2_tap_mixed_live_)
				rc = d2_capture_mixed_taps(d2_tap_run_layer_, n_tokens);
		} else if (!pre_attn_norm_done) {
			if (cfg_.use_layer_norm) {
				rc = launch_layernorm(hidden_buf_, lw.attn_norm_w, lw.attn_norm_b,
				                      attn_in, n_tokens, cfg_.d_model);
			} else {
				rc = launch_rmsnorm(hidden_buf_, 0u, lw.attn_norm_w, attn_in,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			}
			if (rc == 0 && cfg_.parallel_attn_ffn &&
			    (lw.is_mla || lw.has_dsa || lw.kind != LayerKind::FullAttention)) {
				rc = memcpy_async(x_norm_buf_, par_norm_buf_,
				                  static_cast<size_t>(n_tokens) * cfg_.d_model *
				                          sizeof(float),
				                  kHipMemcpyDeviceToDevice);
			}
		}
		if (rc != 0)
			return rc;
		if (scope_ctx && scope_ctx->want_reads && cfg_.has_mhc()) {
			rc = read_back_mhc_reads(lw, n_tokens, scope_ctx->batched, scope_ctx->reads);
			if (rc != 0)
				return rc;
		}
		/* Nemotron-H MlpOnly / MoeOnly: the norm above is the whole mixer stage; there is no residual to add */
		if (layer_kind_is_ffn_only(lw.kind))
			return 0;

		if (batch_slots) {
			if (lw.kind == LayerKind::KdaLinearAttention)
				rc = run_kda_attention(lw, st, n_tokens, 0u, /*batched=*/true);
			else if (lw.has_dsa)
				rc = run_dsa_attention_batched(lw, st, batch_slots, batch_positions, n_tokens);
			else if (lw.is_mla)
				rc = run_mla_attention_batched(lw, st, batch_positions, n_tokens);
			else if (lw.kind == LayerKind::FullAttention)
				rc = run_full_attention_batched(lw, st, batch_slots,
				                                batch_positions, n_tokens, attn_in);
			else if (lw.kind == LayerKind::Mamba2)
				rc = run_mamba2_layer(lw, st, n_tokens, 0u, /*batched=*/true);
			else if (lw.kind == LayerKind::ShortConv)
				rc = run_shortconv_layer(lw, st, n_tokens, 0u, /*batched=*/true);
			else
				rc = run_linear_attention_batched(lw, st, n_tokens);
		} else {
			if (lw.kind == LayerKind::KdaLinearAttention)
				rc = run_kda_attention(lw, st, n_tokens, slot_id, /*batched=*/false);
			else if (lw.has_dsa)
				rc = run_dsa_attention(lw, st, pos, n_tokens, slot_id, is_mtp);
			else if (lw.is_mla)
				rc = run_mla_attention(lw, st, pos, n_tokens, slot_id, is_mtp);
			else if (lw.kind == LayerKind::FullAttention)
				rc = run_full_attention(lw, st, pos, n_tokens, slot_id, is_mtp, ind,
				                        attn_in);
			else if (lw.kind == LayerKind::Mamba2)
				rc = run_mamba2_layer(lw, st, n_tokens, slot_id, /*batched=*/false);
			else if (lw.kind == LayerKind::ShortConv)
				rc = run_shortconv_layer(lw, st, n_tokens, slot_id,
				                         /*batched=*/false);
			else
				rc = run_linear_attention(lw, st, n_tokens, slot_id);
		}
		if (rc != 0)
			return rc;

		if (lw.attn_post_norm_w) {
			rc = launch_rmsnorm(proj_buf_, 0u, lw.attn_post_norm_w, proj_buf_, n_tokens,
			                    cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}

		if (lw.glm5_hc_attn.valid)
			return run_glm5_hc_post(proj_buf_, n_tokens);
		if (lw.hc_attn.valid)
			return run_mhc_post_combine(hidden_buf_, proj_buf_, mhc_inject_buf_, n_tokens);
		if (defer_post_residual)
			return 0;
		return launch_block_residual(hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	int run_pre_ffn_norm(const HipLayerWeights &lw, uint32_t n_tokens) const
	{
		if (lw.glm5_hc_ffn.valid)
			return run_glm5_hc_pre(lw.glm5_hc_ffn, lw.ffn_norm_w, n_tokens);
		if (lw.hc_ffn.valid) {
			return run_mhc_pre_mix(hidden_buf_, 0u, lw.hc_ffn,
					       n_tokens, x_norm_buf_, mhc_inject_buf_);
		}
		if (cfg_.use_layer_norm) {
			return launch_layernorm(hidden_buf_, lw.ffn_norm_w, lw.ffn_norm_b,
			                        x_norm_buf_, n_tokens, cfg_.d_model);
		}
		return launch_rmsnorm(hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_,
				      n_tokens, cfg_.d_model, cfg_.rms_eps);
	}

	int run_post_ffn_residual(const HipLayerWeights &lw, uint32_t n_tokens, void *ffn_out) const
	{
		if (lw.glm5_hc_ffn.valid)
			return run_glm5_hc_post(ffn_out, n_tokens);
		if (lw.hc_ffn.valid)
			return run_mhc_post_combine(hidden_buf_, ffn_out, mhc_inject_buf_, n_tokens);
		return launch_block_residual(hidden_buf_, ffn_out, n_tokens * cfg_.d_model);
	}

	int run_dense_swiglu_body(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                          void *x_in = nullptr) const
	{
		void *ffn_in = x_in ? x_in : x_norm_buf_;
		if (!lw.ffn_gate_up.valid() && !lw.ffn_gate.valid()) {
			/* 2-matrix non-gated ReLU^2 FFN (Nemotron-H): down(relu2(up(x))) */
			int rc = launch_matmul(ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias,
			                       ffn_gate_buf_);
			if (rc == 0)
				rc = launch_relu2(ffn_gate_buf_,
				                  static_cast<uint64_t>(n_tokens) * lw.ffn_up.R);
			if (rc != 0)
				return rc;
			return launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias,
			                     out_buf);
		}
		const uint32_t d_ff =
			lw.ffn_gate_up.valid() ? (lw.ffn_gate_up.R / 2u) : lw.ffn_gate.R;
		const uint64_t n_ff64 = static_cast<uint64_t>(n_tokens) * d_ff;
		const uint32_t n_ff = static_cast<uint32_t>(n_ff64);
		if (lw.ffn_gate_up.valid()) {
			if (!enc_gu_buf_)
				return -EINVAL;
			int rc = launch_matmul(ffn_in, n_tokens, lw.ffn_gate_up,
			                       lw.ffn_gate_up_bias, enc_gu_buf_);
			if (rc != 0)
				return rc;
			if (n_ff64 > 0u) {
				if (cfg_.ffn_act == FfnActivation::GptOssSwiGlu) {
					for (uint32_t t0 = 0u; t0 < n_tokens; t0 += 65535u) {
						const uint32_t rows =
							std::min(65535u, n_tokens - t0);
						void *gu_chunk = ptr_add_bytes(
							enc_gu_buf_, static_cast<size_t>(t0) * 2u *
									     d_ff * sizeof(float));
						void *out_chunk =
							ptr_add_bytes(ffn_gate_buf_,
						                      static_cast<size_t>(t0) *
						                              d_ff * sizeof(float));
						rc = launch(fn_gpt_oss_swiglu_fused_,
						            (d_ff + 255u) / 256u, rows, 256u, 0u,
						            gu_chunk, out_chunk, rows, d_ff,
						            cfg_.swiglu_limit, cfg_.swiglu_alpha,
						            cfg_.swiglu_up_bias, 0u);
						if (rc != 0)
							return rc;
					}
				} else if (cfg_.ffn_act != FfnActivation::GeGluTanh &&
				           cfg_.ffn_act != FfnActivation::GeGluExact &&
				           cfg_.is_glm5() && cfg_.swiglu_limit > 0.0f) {
					for (uint32_t t0 = 0u; t0 < n_tokens; t0 += 65535u) {
						const uint32_t rows =
							std::min(65535u, n_tokens - t0);
						void *gu_chunk = ptr_add_bytes(
							enc_gu_buf_, static_cast<size_t>(t0) * 2u *
									     d_ff * sizeof(float));
						void *out_chunk =
							ptr_add_bytes(ffn_gate_buf_,
						                      static_cast<size_t>(t0) *
						                              d_ff * sizeof(float));
						rc = launch(fn_glm5_swiglu_fused_,
						            (d_ff + 255u) / 256u, rows, 256u, 0u,
						            gu_chunk, out_chunk, rows, d_ff,
						            cfg_.swiglu_limit);
						if (rc != 0)
							return rc;
					}
				} else {
					const uint32_t mode =
						(cfg_.ffn_act == FfnActivation::GeGluExact)
							? 0u
							: ((cfg_.ffn_act ==
					                    FfnActivation::GeGluTanh)
					                           ? 1u
					                           : 2u);
					rc = launch(fn_enc_geglu_,
					            static_cast<unsigned int>((n_ff64 + 255ull) /
					                                      256ull),
					            1u, 256u, 0u, enc_gu_buf_, enc_gu_buf_,
					            ffn_gate_buf_, n_tokens, d_ff, /*fused=*/1u,
					            mode);
					if (rc != 0)
						return rc;
				}
			}
			return launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias,
			                     out_buf);
		}

		int rc = -ENOTSUP;
		const bool geglu_tanh = (cfg_.ffn_act == FfnActivation::GeGluTanh);
		const bool geglu_exact = (cfg_.ffn_act == FfnActivation::GeGluExact);
		const bool gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu);
		const bool has_gate_or_up_lora = has_active_lora_for_weight(&lw.ffn_gate) ||
		                                 has_active_lora_for_weight(&lw.ffn_up);
		if (cfg_.swiglu_limit <= 0.0f && n_ff > 0u && !geglu_tanh && !geglu_exact &&
		    !gptoss_act && !lw.ffn_gate_bias && !lw.ffn_up_bias && !has_gate_or_up_lora) {
			rc = quant_registry_.launch_gate_up_swiglu(quant_launch_ctx(), ffn_in,
			                                           n_tokens, lw.ffn_gate, lw.ffn_up,
			                                           ffn_gate_buf_);
		}
		if (rc == -ENOTSUP) {
			rc = launch_matmul(ffn_in, n_tokens, lw.ffn_gate, lw.ffn_gate_bias,
			                   ffn_gate_buf_);
			if (rc != 0)
				return rc;
			rc = launch_matmul(ffn_in, n_tokens, lw.ffn_up, lw.ffn_up_bias,
			                   ffn_up_buf_);
			if (rc != 0)
				return rc;

			if (n_ff > 0u) {
				if (geglu_exact) {
					rc = launch(fn_enc_geglu_,
					            static_cast<unsigned int>((n_ff64 + 255ull) /
					                                      256ull),
					            1u, 256u, 0u, ffn_gate_buf_, ffn_up_buf_,
					            ffn_gate_buf_, n_tokens, d_ff, /*fused=*/0u,
					            /*mode=*/0u);
				} else if (gptoss_act) {
					rc = launch(fn_gpt_oss_swiglu_, (n_ff + 255u) / 256u, 1u,
					            256u, 0u, ffn_gate_buf_, ffn_up_buf_,
					            ffn_gate_buf_, n_ff, cfg_.swiglu_limit,
					            cfg_.swiglu_alpha, cfg_.swiglu_up_bias);
				} else if (!geglu_tanh && cfg_.is_glm5() &&
				           cfg_.swiglu_limit > 0.0f) {
					/* GLM-5.3 clamps its dense SwiGLU like the experts': silu(min(gate, L)) * clamp(up, -L, L) */
					rc = launch(fn_mla_swiglu_limit_, (n_ff + 255u) / 256u, 1u, 256u, 0u,
						    ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_, n_ff, cfg_.swiglu_limit);
				} else {
					rc = launch(geglu_tanh ? fn_geglu_ : fn_swiglu_,
					            (n_ff + 255u) / 256u, 1u, 256u, 0u,
					            ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_,
					            n_ff);
				}
				if (rc != 0)
					return rc;
			}
		} else if (rc != 0) {
			return rc;
		}

		return launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, lw.ffn_down_bias,
		                     out_buf);
	}

	int launch_moe_router_topk(const HipLayerWeights &lw, uint32_t n_tokens) const
	{
		if (cfg_.uses_noaux_tc_router()) {
			/* DeepSeek / MiniMax-M2 noaux_tc (sigmoid + score-correction bias + group limit) or V2 softmax group-limited greedy */
			return launch(fn_moe_router_noaux_, n_tokens, 1u, 128u, 0u,
				      moe_logits_buf_, lw.moe_router_bias ? lw.moe_router_bias : dummy_buf_,
				      moe_exp_ids_buf_, moe_exp_weights_buf_,
				      n_tokens, cfg_.n_experts, cfg_.n_experts_used, cfg_.n_group, cfg_.topk_group,
				      cfg_.norm_topk_prob ? 1u : 0u, cfg_.moe_router_sigmoid ? 1u : 0u,
				      lw.moe_router_bias ? 1u : 0u, cfg_.routed_scaling_factor);
		}

		void *logits = moe_logits_buf_;
		void *ids = moe_exp_ids_buf_;
		void *wts = moe_exp_weights_buf_;
		uint32_t n_exp = cfg_.n_experts;
		uint32_t top_k = cfg_.n_experts_used;
		uint32_t norm_w =
			(cfg_.moe_router_sigmoid ? cfg_.norm_topk_prob : cfg_.expert_weights_norm)
				? 1u
				: 0u;
		float wscale = cfg_.expert_weights_scale;
		uint32_t softmax_after_topk = cfg_.moe_softmax_after_topk ? 1u : 0u;
		uint32_t sigmoid = cfg_.moe_router_sigmoid ? 1u : 0u;

		void *per_exp_scale = lw.moe_per_expert_scale;
		void *params[] = {&logits,       &ids,    &wts,    &n_tokens,           &n_exp,
		                  &top_k,        &norm_w, &wscale, &softmax_after_topk, &sigmoid,
		                  &per_exp_scale};
		const unsigned int sh = align16_u32(static_cast<size_t>(n_exp) * sizeof(float));
		return launch_kernel(fn_moe_router_, n_tokens, 1u, 1u, 128u, 1u, 1u, sh, params);
	}

	int run_moe_router_logits_and_topk(const HipLayerWeights &lw, void *router_in,
	                                   uint32_t n_tokens, void *scaled_scratch) const
	{
		void *eff_in = router_in;
		int rc = 0;
		if (cfg_.moe_router_rms_scale) {
			if (!scaled_scratch || !lw.moe_router_scale)
				return -EINVAL;
			const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(cfg_.d_model));
			const unsigned int block = (cfg_.d_model <= 128u) ? 128u : 256u;
			rc = launch(fn_rmsnorm_unit_scale_, n_tokens, 1u, block, 0u, router_in,
			            lw.moe_router_scale, scaled_scratch, n_tokens, cfg_.d_model,
			            cfg_.rms_eps, inv_sqrt_d);
			if (rc != 0)
				return rc;
			eff_in = scaled_scratch;
		}
		void *router_bias = (cfg_.moe_router_bias_pre_gate && lw.moe_router_bias)
		                            ? lw.moe_router_bias
		                            : nullptr;
		rc = launch_matmul(eff_in, n_tokens, lw.ffn_gate_inp, router_bias, moe_logits_buf_);
		if (rc != 0)
			return rc;
		return launch_moe_router_topk(lw, n_tokens);
	}

	/* Copies one expert's tensor planes from the store into slot `slot` of its slot-cache window. */
	int stream_moe_expert_planes(const TensorView &tv, const HipExpertWeight &ew,
	                             uint32_t global_expert, uint32_t slot, uint64_t &copied) const
	{
		WeightBundle wb{};
		std::string err;
		int rc = cached_store_->materialize_expert_slice(tv, global_expert,
		                                                 moe_slice_scratch_, wb, &err);
		if (rc != 0) {
			std::fprintf(stderr, "%s: expert %u slice of '%s' failed: %s\n", spec_.tag,
			             global_expert, tv.name.c_str(), err.c_str());
			return rc;
		}
		if (!wb.materialized || wb.n_planes != ew.n_planes)
			return -EINVAL;
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			if (ew.expert_stride[p] == 0u)
				continue; /* shared plane: resident since load */
			const WeightPlane &pl = wb.planes[p];
			uint64_t stride = 0u;
			size_t off = 0u;
			size_t len = 0u;
			if (!pl.data ||
			    weight_plane_expert_slice_span(pl, tv.dims[1], 0u, 1u, stride, off,
			                                   len) != 0 ||
			    stride != ew.expert_stride[p] || len != stride)
				return -EINVAL;
			rc = memcpy_async(
				ptr_add_bytes(ew.bufs[p], static_cast<size_t>(slot) * stride),
				pl.data + off, len, kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			copied += len;
		}
		/* A transformed (non zero-copy) expert lives in moe_slice_scratch_, which the next slice overwrites. */
		for (const auto &plane : moe_slice_scratch_) {
			if (!plane.empty())
				return sync_impl();
		}
		return 0;
	}

	/* Copies one expert's bias row (FP32 / FP16 / BF16 in the store) as FP32 into slot `slot` of its bias window. */
	int stream_moe_expert_bias(const TensorView &tv, uint32_t d_out, void *dev_base,
	                           uint32_t global_expert, uint32_t slot, uint64_t &copied) const
	{
		if (!dev_base)
			return -EINVAL;
		const uint8_t *ptr = nullptr;
		size_t nbytes = 0u;
		int rc = cached_store_->materialize_tensor(tv, moe_bias_scratch_, &ptr, &nbytes,
		                                           nullptr);
		if (rc != 0 || !ptr)
			return (rc != 0) ? rc : -EINVAL;
		const size_t row_bytes = ggml_row_nbytes(tv.type, d_out);
		const size_t byte_off = static_cast<size_t>(global_expert) * row_bytes;
		if (row_bytes == 0u || byte_off > nbytes || row_bytes > nbytes - byte_off)
			return -EINVAL;
		const size_t dst_bytes = static_cast<size_t>(d_out) * sizeof(float);
		void *dst = ptr_add_bytes(dev_base, static_cast<size_t>(slot) * dst_bytes);
		if (tv.type == GgmlType::F32) {
			rc = memcpy_async(dst, ptr + byte_off, dst_bytes, kHipMemcpyHostToDevice);
			if (rc == 0 && !moe_bias_scratch_.empty())
				rc = sync_impl();
		} else if (tv.type == GgmlType::F16 || tv.type == GgmlType::BF16) {
			moe_bias_f32_.resize(d_out);
			dequantize_row(tv.type, ptr + byte_off, d_out, moe_bias_f32_.data());
			rc = memcpy_async(dst, moe_bias_f32_.data(), dst_bytes,
			                  kHipMemcpyHostToDevice);
			if (rc == 0)
				rc = sync_impl();
		} else {
			return -ENOTSUP;
		}
		if (rc == 0)
			copied += dst_bytes;
		return rc;
	}

	/* Streams every tensor of one routed expert (projections and optional biases) into its cache slot. */
	int stream_moe_expert_to_slot(const HipLayerWeights &lw, const MoeSlotUpload &up,
	                              uint64_t &copied) const
	{
		copied = 0u;
		const uint32_t d_ff =
			(lw.moe_d_ff_expert > 0u) ? lw.moe_d_ff_expert : cfg_.d_ff_expert;
		int rc = 0;
		if (lw.moe_fused_gate_up) {
			rc = stream_moe_expert_planes(lw.tv_moe_gate_up, lw.ffn_gate_up_exps,
			                              up.global_expert, up.slot_id, copied);
		} else {
			rc = stream_moe_expert_planes(lw.tv_moe_gate, lw.ffn_gate_exps,
			                              up.global_expert, up.slot_id, copied);
			if (rc == 0)
				rc = stream_moe_expert_planes(lw.tv_moe_up, lw.ffn_up_exps,
				                              up.global_expert, up.slot_id, copied);
		}
		if (rc == 0)
			rc = stream_moe_expert_planes(lw.tv_moe_down, lw.ffn_down_exps,
			                              up.global_expert, up.slot_id, copied);
		if (rc == 0 && lw.has_tv_moe_gate_up_bias)
			rc = stream_moe_expert_bias(lw.tv_moe_gate_up_bias, 2u * d_ff,
			                            lw.moe_gate_up_exps_bias, up.global_expert,
			                            up.slot_id, copied);
		if (rc == 0 && lw.has_tv_moe_gate_bias)
			rc = stream_moe_expert_bias(lw.tv_moe_gate_bias, d_ff,
			                            lw.moe_gate_exps_bias, up.global_expert,
			                            up.slot_id, copied);
		if (rc == 0 && lw.has_tv_moe_up_bias)
			rc = stream_moe_expert_bias(lw.tv_moe_up_bias, d_ff, lw.moe_up_exps_bias,
			                            up.global_expert, up.slot_id, copied);
		if (rc == 0 && lw.has_tv_moe_down_bias)
			rc = stream_moe_expert_bias(lw.tv_moe_down_bias, cfg_.d_model,
			                            lw.moe_down_exps_bias, up.global_expert,
			                            up.slot_id, copied);
		return rc;
	}

	/*
	 * Slot-cached routed experts. The router's picks come back to the host once, MoeExpertCache splits them into GPU
	 * waves of at most S distinct experts (resident hits first) plus CPU-cold picks, and each wave streams its missing
	 * experts into victim slots, remaps the picks to slot ids (-1 outside the wave) and runs the ordinary expert
	 * kernels over the slot window [0, S). Everything rides one in-order stream, so a slot upload and the id remap of
	 * the next wave never overtake the kernels of the wave before; only a CPU-cold result needs a host round trip.
	 */
	int run_moe_cached_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                           void *x_in) const
	{
		void *moe_in = x_in ? x_in : x_norm_buf_;
		const uint32_t top_k = cfg_.n_experts_used;
		const uint32_t d = cfg_.d_model;
		const uint32_t layer = lw.layer_index;
		const size_t total = static_cast<size_t>(n_tokens) * top_k;
		if (!cached_store_ || !moe_wave_tmp_buf_ || !moe_exp_ids_buf_ ||
		    !moe_exp_weights_buf_ || !moe_in || !lw.ffn_down_exps.valid())
			return -EINVAL;
		if (top_k == 0u || n_tokens == 0u)
			return launch_zero_f32(out_buf, n_tokens * d);

		moe_host_ids_.resize(total);
		moe_host_weights_.resize(total);
		int rc = memcpy_async(moe_host_ids_.data(), moe_exp_ids_buf_,
		                      total * sizeof(int32_t), kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = memcpy_async(moe_host_weights_.data(), moe_exp_weights_buf_,
			                  total * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = sync_impl();
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}

		MoeWavePlan &plan = moe_wave_plan_;
		rc = moe_cache_.plan_layer_waves(layer, moe_host_ids_.data(),
		                                 moe_host_weights_.data(), n_tokens, top_k,
		                                 /*is_discrete=*/true, plan);
		if (rc != 0)
			return rc;
		const bool has_cold = !plan.cpu_cold_entries.empty();
		if (plan.gpu_waves.empty() && !has_cold)
			return launch_zero_f32(out_buf, n_tokens * d);

		const size_t x_bytes = static_cast<size_t>(n_tokens) * d * sizeof(float);
		if (has_cold) {
			/* The hidden rows are final here; the host reads them while the GPU waves run. */
			moe_cpu_x_.resize(static_cast<size_t>(n_tokens) * d);
			rc = memcpy_async(moe_cpu_x_.data(), moe_in, x_bytes,
			                  kHipMemcpyDeviceToHost);
			if (rc == 0)
				rc = sync_impl();
			if (rc != 0) {
				(void)sync_impl();
				return rc;
			}
		}

		const size_t n_waves = plan.gpu_waves.size();
		for (size_t w = 0u; w < n_waves; w++) {
			const MoeGpuWave &wave = plan.gpu_waves[w];
			if (wave.remapped_ids.size() != total) {
				rc = -EINVAL;
				break;
			}
			if (w > 0u && wave.needs_pre_sync) {
				rc = sync_impl();
				if (rc != 0)
					break;
			}
			for (const MoeSlotUpload &up : wave.uploads) {
				uint64_t copied = 0u;
				rc = stream_moe_expert_to_slot(lw, up, copied);
				if (rc != 0) {
					/* The slot may hold a torn expert: drain the copies, then forget it. */
					(void)sync_impl();
					moe_cache_.invalidate_slot(layer, up.slot_id);
					break;
				}
				rc = moe_cache_.commit_slot(layer, up.slot_id, up.local_expert,
				                            copied);
				if (rc != 0)
					break;
			}
			if (rc != 0)
				break;

			/* Same stream as the previous wave's kernels: the ids buffer is not rewritten before they have read it. */
			rc = memcpy_async(moe_exp_ids_buf_, wave.remapped_ids.data(),
			                  total * sizeof(int32_t), kHipMemcpyHostToDevice);
			if (rc != 0)
				break;
			rc = run_moe_local_experts_core(
				lw, n_tokens, (w == 0u) ? out_buf : moe_wave_tmp_buf_, moe_in);
			if (rc == 0 && w > 0u)
				rc = launch_add_residual(out_buf, moe_wave_tmp_buf_, n_tokens * d);
			if (rc != 0)
				break;
		}
		if (rc != 0) {
			(void)sync_impl(); /* the plan and scratch vectors must outlive every queued copy */
			return rc;
		}

		if (has_cold) {
			MoeColdLayerViews views{};
			views.d_ff_expert = lw.moe_d_ff_expert;
			views.fused_gate_up = lw.moe_fused_gate_up;
			if (lw.moe_fused_gate_up) {
				views.gate_up = &lw.tv_moe_gate_up;
			} else {
				views.gate = &lw.tv_moe_gate;
				views.up = &lw.tv_moe_up;
			}
			views.down = &lw.tv_moe_down;
			if (lw.has_tv_moe_gate_up_bias)
				views.gate_up_bias = &lw.tv_moe_gate_up_bias;
			if (lw.has_tv_moe_gate_bias)
				views.gate_bias = &lw.tv_moe_gate_bias;
			if (lw.has_tv_moe_up_bias)
				views.up_bias = &lw.tv_moe_up_bias;
			if (lw.has_tv_moe_down_bias)
				views.down_bias = &lw.tv_moe_down_bias;

			moe_cpu_out_.assign(static_cast<size_t>(n_tokens) * d, 0.0f);
			rc = eval_moe_cold_cpu(*cached_store_, cfg_, views, moe_cpu_x_.data(),
			                       n_tokens, plan.cpu_cold_entries.data(),
			                       plan.cpu_cold_entries.size(), moe_cpu_out_.data(),
			                       moe_cold_plane_scratch_, moe_cpu_act_scratch_);
			if (rc == 0) {
				void *dst = (n_waves == 0u) ? out_buf : moe_wave_tmp_buf_;
				rc = memcpy_async(dst, moe_cpu_out_.data(), x_bytes,
				                  kHipMemcpyHostToDevice);
				if (rc == 0 && n_waves > 0u)
					rc = launch_add_residual(out_buf, moe_wave_tmp_buf_,
					                         n_tokens * d);
			}
			/* moe_cpu_out_ is a host vector: drain before it can be reused. */
			const int src = sync_impl();
			if (rc == 0)
				rc = src;
		}
		return rc;
	}

	/*
	 * Routed experts of the local partition into out_buf [n_tokens, d_model]. A Nemotron-H latent MoE projects the tokens down to
	 * moe_latent_dim, runs the experts there and projects the accumulated result back up (the up bias belongs to the primary only).
	 */
	int run_moe_local_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                          void *x_in = nullptr) const
	{
		if (lw.moe_cached)
			return run_moe_cached_experts(lw, n_tokens, out_buf, x_in);
		if (lw.moe_latent_dim == 0u)
			return run_moe_local_experts_core(lw, n_tokens, out_buf, x_in);
		if (!moe_lat_in_buf_ || !moe_lat_acc_buf_)
			return -EINVAL;
		void *moe_in = x_in ? x_in : x_norm_buf_;
		int rc = launch_matmul(moe_in, n_tokens, lw.moe_latent_down,
		                       lw.moe_latent_down_bias, moe_lat_in_buf_);
		if (rc == 0)
			rc = run_moe_local_experts_core(lw, n_tokens, moe_lat_acc_buf_,
			                                moe_lat_in_buf_);
		if (rc == 0)
			rc = launch_matmul(moe_lat_acc_buf_, n_tokens, lw.moe_latent_up,
			                   lw.moe_latent_up_bias, out_buf);
		return rc;
	}

	int run_moe_local_experts_core(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                               void *x_in = nullptr) const
	{
		void *moe_in = x_in ? x_in : x_norm_buf_;
		if (lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid()) {
			const uint32_t d_in =
				(lw.moe_latent_dim > 0u) ? lw.moe_latent_dim : cfg_.d_model;
			return launch_zero_f32(out_buf, n_tokens * d_in);
		}

		if (moe_layer_uses_limited_path(lw))
			return run_moe_limited_experts(lw, n_tokens, out_buf, moe_in);

		const HipQuantLaunchCtx lc = quant_launch_ctx();
		const HipExpertWeight &gate_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
		const HipExpertWeight &up_w   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;

		/* Token-grouped matrix-core path for prefill-sized batches; per-token kernels otherwise. The
		 * per-layer veto runs before any sort / gather launch, so a layer the grouped kernels cannot
		 * serve (e.g. mixed gate / up types) goes straight to the per-token kernels below. */
		if (use_grouped_moe(lw, n_tokens)) {
			const int grc = run_moe_grouped_experts(lw, n_tokens, out_buf, gate_w, up_w,
			                                        moe_in);
			if (grc != -ENOTSUP)
				return grc;
		}

		if (cfg_.moe_scale_input) {
			const uint32_t top_k = cfg_.n_experts_used;
			if (top_k == 0u)
				return launch_zero_f32(out_buf, n_tokens * cfg_.d_model);
			if (!moe_scaled_x_buf_ || !moe_ones_weights_buf_ ||
			    (top_k > 1u && !moe_slot_out_buf_))
				return -EINVAL;
			const uint32_t tok_chunk = std::max<uint32_t>(1u, 65535u / top_k);
			for (uint32_t t0 = 0u; t0 < n_tokens; t0 += tok_chunk) {
				const uint32_t tc = std::min(tok_chunk, n_tokens - t0);
				const uint32_t n_slots = tc * top_k;
				void *x_p =
					ptr_add_bytes(moe_in, static_cast<size_t>(t0) *
				                                      cfg_.d_model * sizeof(float));
				void *ids_p = ptr_add_bytes(moe_exp_ids_buf_,
				                            static_cast<size_t>(t0) * top_k *
				                                    sizeof(int32_t));
				void *wts_p = ptr_add_bytes(moe_exp_weights_buf_,
				                            static_cast<size_t>(t0) * top_k *
				                                    sizeof(float));
				void *out_p = ptr_add_bytes(out_buf, static_cast<size_t>(t0) *
				                                             cfg_.d_model *
				                                             sizeof(float));
				const uint64_t scale_total = static_cast<uint64_t>(n_slots) *
				                             static_cast<uint64_t>(cfg_.d_model);
				int rc = launch(
					fn_moe_scale_x_slots_,
					static_cast<unsigned int>((scale_total + 255ull) / 256ull),
					1u, 256u, 0u, x_p, wts_p, moe_scaled_x_buf_, tc,
					cfg_.d_model, top_k);
				if (rc != 0)
					return rc;
				rc = quant_registry_.launch_moe_gate_up(
					lc, moe_scaled_x_buf_, gate_w, up_w, lw.moe_fused_gate_up,
					ids_p, moe_act_buf_, n_slots, cfg_.d_model,
					cfg_.d_ff_expert, 1u, lw.exp_start, lw.exp_end);
				if (rc != 0)
					return rc;
				if (top_k == 1u) {
					rc = quant_registry_.launch_moe_down(
						lc, moe_act_buf_, lw.ffn_down_exps, ids_p,
						moe_ones_weights_buf_, out_p, tc, cfg_.d_model,
						cfg_.d_ff_expert, 1u, lw.exp_start, lw.exp_end);
				} else {
					rc = quant_registry_.launch_moe_down(
						lc, moe_act_buf_, lw.ffn_down_exps, ids_p,
						moe_ones_weights_buf_, moe_slot_out_buf_, n_slots,
						cfg_.d_model, cfg_.d_ff_expert, 1u, lw.exp_start,
						lw.exp_end);
					if (rc == 0) {
						const uint64_t sum_total =
							static_cast<uint64_t>(tc) *
							static_cast<uint64_t>(cfg_.d_model);
						rc = launch(fn_moe_sum_slots_,
						            static_cast<unsigned int>(
								    (sum_total + 255ull) / 256ull),
						            1u, 256u, 0u, moe_slot_out_buf_, out_p,
						            tc, cfg_.d_model, top_k);
					}
				}
				if (rc != 0)
					return rc;
			}
			return 0;
		}

		/* 1. Fused gate + up + SwiGLU for active local experts */
		int rc = quant_registry_.launch_moe_gate_up(
			lc, moe_in, gate_w, up_w, lw.moe_fused_gate_up, moe_exp_ids_buf_,
			moe_act_buf_, n_tokens, cfg_.d_model, cfg_.d_ff_expert, cfg_.n_experts_used,
			lw.exp_start, lw.exp_end);
		if (rc != 0)
			return rc;

		/* 2. Down projection + weighted reduction over active local experts */
		return quant_registry_.launch_moe_down(
			lc, moe_act_buf_, lw.ffn_down_exps, moe_exp_ids_buf_,
			moe_exp_weights_buf_, out_buf, n_tokens, cfg_.d_model,
			cfg_.d_ff_expert, cfg_.n_experts_used, lw.exp_start, lw.exp_end);
	}

	/*
	 * Device view of one local expert of an expert tensor as an ordinary matrix: every plane advances by its expert stride and
	 * nothing is copied, so the registry's matmul serves it whatever the quantization. (A fused gate_up tensor yields the
	 * [gate | up] matrix of 2 * d_ff_expert rows.)
	 */
	int expert_weight_view(const HipExpertWeight &ew, uint32_t local, HipWeight &out) const
	{
		out = HipWeight{};
		if (!ew.valid() || local >= ew.n_local)
			return -EINVAL;
		out.format         = ew.format;
		out.type           = ew.type;
		out.n_planes       = ew.n_planes;
		out.bits           = ew.bits;
		out.group_size     = ew.group_size;
		out.format_flags   = ew.format_flags;
		out.format_meta[0] = ew.format_meta[0];
		out.format_meta[1] = ew.format_meta[1];
		out.K              = ew.K;
		out.R              = ew.R;
		for (uint32_t p = 0u; p < ew.n_planes; p++) {
			out.plane_dtypes[p]   = ew.plane_dtypes[p];
			out.plane_layouts[p]  = ew.plane_layouts[p];
			out.row_bytes[p]      = ew.row_bytes[p];
			out.plane_bytes[p]    = static_cast<size_t>(ew.expert_stride[p] > 0u ? ew.expert_stride[p] : ew.plane_bytes[p]);
			out.tile_r[p]         = ew.tile_r[p];
			out.tile_k[p]         = ew.tile_k[p];
			out.tile_row_phase[p] = 0u;
			out.bufs[p]           = ptr_add_bytes(ew.bufs[p], static_cast<size_t>(ew.expert_stride[p]) * local);
		}
		return 0;
	}

	/*
	 * Routed experts with the clamped SwiGLU (silu(min(gate, L)) * clamp(up, -L, L); the fused registry kernels cannot clamp).
	 * The router's picks come back to the host once, the (token, slot) pairs of this partition group by local expert, and each
	 * active expert runs gather -> gate / up matmuls -> clamped activation -> down matmul -> weighted scatter-add through the
	 * registry's matmul on per-expert weight views: any weight format, no extra VRAM, one stream drain per MoE layer.
	 */
	int run_moe_limited_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                            void *x_in = nullptr) const
	{
		void *moe_in = x_in ? x_in : x_norm_buf_;
		const uint32_t top_k   = cfg_.n_experts_used;
		const uint32_t d = (lw.moe_latent_dim > 0u) ? lw.moe_latent_dim : cfg_.d_model;
		const uint32_t d_ff =
			(lw.moe_d_ff_expert > 0u) ? lw.moe_d_ff_expert : cfg_.d_ff_expert;
		const uint32_t n_local = lw.exp_end - lw.exp_start;
		const size_t   total   = static_cast<size_t>(n_tokens) * top_k;
		if (!moe_lim_x_buf_ || !moe_lim_g_buf_ || !moe_lim_u_buf_ || !moe_lim_rows_buf_ ||
		    !moe_lim_w_buf_ || top_k == 0u || d_ff == 0u || d_ff > scratch_d_ff_expert_)
			return -EINVAL;

		host_lim_ids_.resize(total);
		host_lim_wts_.resize(total);
		int rc = memcpy_async(host_lim_ids_.data(), moe_exp_ids_buf_, total * sizeof(int32_t), kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = memcpy_async(host_lim_wts_.data(), moe_exp_weights_buf_, total * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
		rc = sync_impl();
		if (rc != 0)
			return rc;

		/* CSR of the pairs routed to this partition: expert offsets, token rows and routing weights, expert after expert */
		const auto local_of = [&](int32_t e) -> int64_t {
			return (e >= 0 && static_cast<uint32_t>(e) >= lw.exp_start && static_cast<uint32_t>(e) < lw.exp_end)
				       ? static_cast<int64_t>(static_cast<uint32_t>(e) - lw.exp_start)
				       : -1;
		};
		host_lim_offsets_.assign(static_cast<size_t>(n_local) + 1u, 0u);
		for (size_t i = 0u; i < total; i++) {
			const int64_t le = local_of(host_lim_ids_[i]);
			if (le >= 0)
				host_lim_offsets_[static_cast<size_t>(le) + 1u]++;
		}
		for (uint32_t e = 0u; e < n_local; e++)
			host_lim_offsets_[e + 1u] += host_lim_offsets_[e];
		const uint32_t n_pairs = host_lim_offsets_[n_local];
		host_lim_rows_.assign(std::max<size_t>(1u, n_pairs), 0u);
		host_lim_row_wts_.assign(std::max<size_t>(1u, n_pairs), 0.0f);
		{
			std::vector<uint32_t> fill(host_lim_offsets_.begin(), host_lim_offsets_.end() - 1);
			for (size_t i = 0u; i < total; i++) {
				const int64_t le = local_of(host_lim_ids_[i]);
				if (le < 0)
					continue;
				const uint32_t o = fill[static_cast<size_t>(le)]++;
				host_lim_rows_[o]    = static_cast<uint32_t>(i / top_k);
				host_lim_row_wts_[o] = host_lim_wts_[i];
			}
		}

		rc = launch_zero_f32(out_buf, n_tokens * d);
		if (rc != 0 || n_pairs == 0u)
			return rc;
		rc = memcpy_async(moe_lim_rows_buf_, host_lim_rows_.data(), n_pairs * sizeof(uint32_t), kHipMemcpyHostToDevice);
		if (rc == 0)
			rc = memcpy_async(moe_lim_w_buf_, host_lim_row_wts_.data(), n_pairs * sizeof(float), kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}

		const bool fused = lw.moe_fused_gate_up;
		const bool non_gated = lw.moe_non_gated;
		const bool use_gptoss_act = (cfg_.ffn_act == FfnActivation::GptOssSwiGlu);
		const bool use_geglu_tanh = (cfg_.moe_ffn_act == FfnActivation::GeGluTanh);
		const float act_alpha = use_gptoss_act ? cfg_.swiglu_alpha : 1.0f;
		const float act_up_bias = use_gptoss_act ? cfg_.swiglu_up_bias : 0.0f;
		const uint32_t interleaved_u32 = cfg_.moe_gate_up_interleaved ? 1u : 0u;
		const HipExpertWeight &gate_w =
			non_gated ? lw.ffn_up_exps
				  : (fused ? lw.ffn_gate_up_exps : lw.ffn_gate_exps);
		for (uint32_t e = 0u; e < n_local; e++) {
			const uint32_t o = host_lim_offsets_[e];
			const uint32_t c = host_lim_offsets_[e + 1u] - o;
			if (c == 0u)
				continue;
			HipWeight wg, wu, wd;
			rc = expert_weight_view(gate_w, e, wg);
			if (rc == 0 && !fused && !non_gated)
				rc = expert_weight_view(lw.ffn_up_exps, e, wu);
			if (rc == 0)
				rc = expert_weight_view(lw.ffn_down_exps, e, wd);
			if (rc != 0) {
				(void)sync_impl();
				return rc;
			}
			void *bgu = (fused && lw.moe_gate_up_exps_bias)
			                    ? ptr_add_bytes(lw.moe_gate_up_exps_bias,
			                                    static_cast<size_t>(e) * 2u * d_ff *
			                                            sizeof(float))
			                    : nullptr;
			void *bg = (!fused && lw.moe_gate_exps_bias)
			                   ? ptr_add_bytes(lw.moe_gate_exps_bias,
			                                   static_cast<size_t>(e) * d_ff *
			                                           sizeof(float))
			                   : nullptr;
			void *bu = ((!fused || non_gated) && lw.moe_up_exps_bias)
			                   ? ptr_add_bytes(lw.moe_up_exps_bias,
			                                   static_cast<size_t>(e) * d_ff *
			                                           sizeof(float))
			                   : nullptr;
			void *bd =
				lw.moe_down_exps_bias
					? ptr_add_bytes(lw.moe_down_exps_bias,
			                                static_cast<size_t>(e) * d * sizeof(float))
					: nullptr;
			/* A real router picks an expert once per token, so c <= n_tokens; the chunks bound scratch and gridDim.y <= 65535. */
			const uint32_t chunk =
				std::min<uint32_t>(65535u, std::max<uint32_t>(1u, scratch_tokens_));
			for (uint32_t r0 = 0u; r0 < c; r0 += chunk) {
				const uint32_t cc    = std::min(chunk, c - r0);
				const uint32_t n_act = cc * d_ff;
				void *rows = ptr_add_bytes(moe_lim_rows_buf_, (static_cast<size_t>(o) + r0) * sizeof(uint32_t));
				void *wts  = ptr_add_bytes(moe_lim_w_buf_, (static_cast<size_t>(o) + r0) * sizeof(float));
				rc = launch(fn_glm5_moe_gather_, (d + 255u) / 256u, cc, 256u, 0u,
				            moe_in, rows, moe_lim_x_buf_, cc, d);
				if (rc == 0 && cfg_.moe_scale_input) {
					const uint64_t sc_tot = static_cast<uint64_t>(cc) *
					                        static_cast<uint64_t>(d);
					rc = launch(fn_moe_scale_rows_,
					            static_cast<unsigned int>((sc_tot + 255ull) /
					                                      256ull),
					            1u, 256u, 0u, moe_lim_x_buf_, wts, nullptr, 0u,
					            cc, d);
				}
				if (non_gated) {
					/* 2-matrix ReLU^2 expert: down(relu2(up(x) + bias)) */
					if (rc == 0)
						rc = launch_matmul(moe_lim_x_buf_, cc, wg, bu,
						                   moe_lim_g_buf_);
					if (rc == 0)
						rc = launch_relu2(moe_lim_g_buf_, n_act);
					if (rc == 0)
						rc = launch_matmul(moe_lim_g_buf_, cc, wd, bd,
						                   moe_lim_x_buf_);
				} else if (fused) {
					if (rc == 0)
						rc = launch_matmul(moe_lim_x_buf_, cc, wg, bgu,
						                   moe_lim_g_buf_);
					if (rc == 0) {
						if (use_geglu_tanh && !use_gptoss_act) {
							const uint64_t total_act =
								static_cast<uint64_t>(cc) * d_ff;
							rc = launch(fn_enc_geglu_,
							            static_cast<unsigned int>(
									    (total_act + 255ull) /
									    256ull),
							            1u, 256u, 0u, moe_lim_g_buf_,
							            moe_lim_g_buf_, moe_lim_u_buf_,
							            cc, d_ff, /*fused=*/1u,
							            /*mode=*/1u);
						} else if (!use_gptoss_act &&
						           interleaved_u32 == 0u &&
						           cfg_.swiglu_limit > 0.0f) {
							rc = launch(fn_glm5_swiglu_fused_,
							            (d_ff + 255u) / 256u, cc, 256u,
							            0u, moe_lim_g_buf_,
							            moe_lim_u_buf_, cc, d_ff,
							            cfg_.swiglu_limit);
						} else {
							rc = launch(fn_gpt_oss_swiglu_fused_,
							            (d_ff + 255u) / 256u, cc, 256u,
							            0u, moe_lim_g_buf_,
							            moe_lim_u_buf_, cc, d_ff,
							            cfg_.swiglu_limit, act_alpha,
							            act_up_bias, interleaved_u32);
						}
					}
					if (rc == 0)
						rc = launch_matmul(moe_lim_u_buf_, cc, wd, bd,
						                   moe_lim_x_buf_);
				} else {
					if (rc == 0)
						rc = launch_matmul(moe_lim_x_buf_, cc, wg, bg,
						                   moe_lim_g_buf_);
					if (rc == 0)
						rc = launch_matmul(moe_lim_x_buf_, cc, wu, bu,
						                   moe_lim_u_buf_);
					if (rc == 0) {
						if (use_gptoss_act) {
							rc = launch(fn_gpt_oss_swiglu_,
							            (n_act + 255u) / 256u, 1u, 256u,
							            0u, moe_lim_g_buf_,
							            moe_lim_u_buf_, moe_lim_g_buf_,
							            n_act, cfg_.swiglu_limit,
							            cfg_.swiglu_alpha,
							            cfg_.swiglu_up_bias);
						} else if (use_geglu_tanh) {
							rc = launch(fn_geglu_,
							            (n_act + 255u) / 256u, 1u, 256u,
							            0u, moe_lim_g_buf_,
							            moe_lim_u_buf_, moe_lim_g_buf_,
							            n_act);
						} else if (cfg_.swiglu_limit > 0.0f) {
							rc = launch(fn_mla_swiglu_limit_,
							            (n_act + 255u) / 256u, 1u, 256u,
							            0u, moe_lim_g_buf_,
							            moe_lim_u_buf_, moe_lim_g_buf_,
							            n_act, cfg_.swiglu_limit);
						} else {
							rc = launch(fn_swiglu_,
							            (n_act + 255u) / 256u, 1u, 256u,
							            0u, moe_lim_g_buf_,
							            moe_lim_u_buf_, moe_lim_g_buf_,
							            n_act);
						}
					}
					if (rc == 0)
						rc = launch_matmul(moe_lim_g_buf_, cc, wd, bd,
						                   moe_lim_x_buf_);
				}
				if (rc == 0) {
					void *scatter_wts =
						cfg_.moe_scale_input ? moe_ones_weights_buf_ : wts;
					rc = launch(fn_glm5_moe_scatter_, (d + 255u) / 256u, cc,
					            256u, 0u, moe_lim_x_buf_, rows, scatter_wts,
					            out_buf, cc, d);
				}
				if (rc != 0)
					return rc;
			}
		}
		return 0;
	}

	bool moe_layer_supports_grouped(const HipLayerWeights &lw, uint32_t max_sorted_rows = 0u) const
	{
		if (moe_layer_uses_limited_path(lw))
			return false;
		if (!lw.is_moe || lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.valid())
			return false;
		const HipExpertWeight &gate_w = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_gate_exps;
		const HipExpertWeight &up_w   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps : lw.ffn_up_exps;
		return quant_registry_.supports_grouped_moe_layer(gate_w, up_w, lw.moe_fused_gate_up,
								  lw.ffn_down_exps, max_sorted_rows);
	}

	/* True when prefill-sized MoE batches can use the token-grouped kernels (scratch is provisioned). */
	bool moe_group_scratch_wanted() const
	{
		if (active_matmul_path() == MatmulPath::Scalar)
			return false;
		if (cfg_.swiglu_limit > 0.0f || cfg_.ffn_act == FfnActivation::GptOssSwiGlu ||
		    cfg_.moe_ffn_act == FfnActivation::GeGluTanh || cfg_.moe_gate_up_interleaved)
			return false; /* per-expert path runs via run_moe_limited_experts */
		if (!has_any_moe_ && !(mtp_.loaded && mtp_.layer.is_moe))
			return false;
		const uint32_t n_local = (exp_end_ > exp_start_) ? (exp_end_ - exp_start_) : 0u;
		if (n_local == 0u || n_local > kMoeGroupMaxLocalExperts || cfg_.n_experts_used == 0u ||
		    cfg_.d_ff_expert == 0u || cfg_.d_model == 0u)
			return false;
		for (const auto &layer : layers_) {
			if (moe_layer_supports_grouped(layer))
				return true;
		}
		return mtp_.loaded && moe_layer_supports_grouped(mtp_.layer);
	}

	/* Mamba-2 / ShortConv layers need token scratch for their in_proj rows, convolved rows and mixer output. */
	bool hybrid_scratch_wanted() const
	{
		return !experts_only_ && (has_any_mamba2_ || has_any_shortconv_);
	}

	/* Widest Nemotron-H latent MoE bottleneck among the resident layers (0 when none is latent); an experts_only worker runs it too. */
	uint32_t moe_latent_max_dim() const
	{
		uint32_t m = 0u;
		for (const HipLayerWeights &lw : layers_)
			m = std::max(m, lw.moe_latent_dim);
		return m;
	}

	/* True when single-sequence prefill can use the Chunked WY DeltaNet kernels (6 FP32 dn_* scratch buffers are provisioned). */
	bool dn_chunk_scratch_wanted() const
	{
		return !experts_only_ && active_matmul_path() != MatmulPath::Scalar && has_any_linear_ &&
		       cfg_.ssm_val_heads > 0u &&
		       deltanet_chunk_dims_eligible(cfg_.ssm_key_dim, cfg_.ssm_val_dim);
	}

	bool use_grouped_moe(const HipLayerWeights &lw, uint32_t n_tokens) const
	{
		const uint32_t n_local = lw.exp_end - lw.exp_start;
		if (n_tokens < kMoeGroupMinTokens || n_local > kMoeGroupMaxLocalExperts ||
		    active_matmul_path() == MatmulPath::Scalar ||
		    moe_tile_map_buf_ == nullptr || n_local > moe_group_n_local_ ||
		    static_cast<uint64_t>(n_tokens) * cfg_.n_experts_used >
			    std::numeric_limits<uint32_t>::max())
			return false;
		return moe_layer_supports_grouped(lw, n_tokens * cfg_.n_experts_used);
	}

	/*
	 * Token-grouped MoE prefill, one stream, no host readback and no global atomics:
	 *   moe_group_tokens -> moe_gather_sorted_x -> grouped gate/up SwiGLU -> grouped down ->
	 *   moe_ungroup_weighted_reduce
	 * The grouped GEMM grids are bounded by moe_max_group_tiles(); kernels past the device-side
	 * tile_count exit immediately. Callers gate on use_grouped_moe(), which includes the per-layer
	 * veto, so no launch happens for a layer the grouped kernels cannot serve.
	 */
	int run_moe_grouped_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf,
	                            const HipExpertWeight &gate_w, const HipExpertWeight &up_w,
	                            void *x_in = nullptr) const
	{
		void *moe_in = x_in ? x_in : x_norm_buf_;
		HipQuantLaunchCtx lc = quant_launch_ctx();
		lc.forward_tokens    = n_tokens; /* the grouped launchers see routed rows; --fast-prefill gates on token rows */
		uint32_t top_k     = cfg_.n_experts_used;
		uint32_t d_model   = cfg_.d_model;
		uint32_t n_local   = lw.exp_end - lw.exp_start;
		uint32_t exp_start = lw.exp_start;
		uint32_t exp_end   = lw.exp_end;
		const uint32_t n_slots   = n_tokens * top_k;
		const uint32_t max_tiles = moe_max_group_tiles(n_tokens, top_k, n_local, kMoeGroupTileM);

		/* 1. Counting sort of (token, slot) pairs by local expert: one workgroup, LDS atomics only */
		{
			void *ids     = moe_exp_ids_buf_;
			void *offsets = moe_expert_offsets_buf_;
			void *sorted  = moe_sorted_tok_idx_buf_;
			void *slot    = moe_tok_slot_map_buf_;
			void *tiles   = moe_tile_map_buf_;
			void *count   = moe_tile_count_buf_;
			void *params[] = {
				&ids, &offsets, &sorted, &slot, &tiles, &count,
				&n_tokens, &top_k, &exp_start, &exp_end
			};
			int rc = launch_kernel(fn_moe_group_, 1u, 1u, 1u, 256u, 1u, 1u, 0u, params);
			if (rc != 0)
				return rc;
		}

		/* 2. Gather activations into expert order (row count read on device) */
		{
			void *x = moe_in;
			void *sorted  = moe_sorted_tok_idx_buf_;
			void *offsets = moe_expert_offsets_buf_;
			void *sorted_x = moe_sorted_x_buf_;
			void *params[] = { &x, &sorted, &offsets, &sorted_x, &n_local, &d_model };
			int rc = launch_kernel(fn_moe_gather_, n_slots, 1u, 1u, 256u, 1u, 1u, 0u, params);
			if (rc != 0)
				return rc;
		}

		if (cfg_.moe_scale_input) {
			if (!moe_sorted_weights_buf_ || !moe_ones_weights_buf_)
				return -EINVAL;
			void *slot_map = moe_tok_slot_map_buf_;
			void *weights = moe_exp_weights_buf_;
			void *sw = moe_sorted_weights_buf_;
			uint32_t ns = n_slots;
			void *sp[] = {&slot_map, &weights, &sw, &ns};
			int rc = launch_kernel(fn_moe_scatter_weights_, (n_slots + 255u) / 256u, 1u,
			                       1u, 256u, 1u, 1u, 0u, sp);
			if (rc != 0)
				return rc;
			const uint64_t sc_tot =
				static_cast<uint64_t>(n_slots) * static_cast<uint64_t>(d_model);
			rc = launch(fn_moe_scale_rows_,
			            static_cast<unsigned int>((sc_tot + 255ull) / 256ull), 1u, 256u,
			            0u, moe_sorted_x_buf_, moe_sorted_weights_buf_,
			            moe_expert_offsets_buf_, n_local, n_slots, d_model);
			if (rc != 0)
				return rc;
		}

		/* 3. Grouped gate + up + SwiGLU -> sorted_act (moe_act_buf_) */
		int rc = quant_registry_.launch_moe_grouped_gate_up(
			lc, moe_sorted_x_buf_, gate_w, up_w, lw.moe_fused_gate_up,
			moe_tile_map_buf_, moe_tile_count_buf_, moe_act_buf_, max_tiles, d_model,
			cfg_.d_ff_expert, n_slots);
		if (rc != 0)
			return rc;

		/*
		 * 4. Grouped down projection: for M <= 32 on device-local VRAM slabs (d_model >= 512),
		 *    offer the L3-pinned deterministic fixed-point int32/int64 atomic accumulator
		 *    (__HIP_MEMORY_SCOPE_AGENT, strictly device-local hipMalloc VRAM). Handlers that
		 *    consume it write directly into acc_vram and we finish with moe_combine_i32_to_f32
		 *    + moe_reset_ovf_count; otherwise fall back to sorted_out + moe_ungroup_weighted_reduce.
		 */
		constexpr uint32_t kL3MaxTok = 32u;
		const bool l3_ready = (n_tokens <= kL3MaxTok && cfg_.d_model >= 512u &&
				       moe_sorted_weights_buf_ != nullptr &&
				       moe_acc_i32_slab_.is_device_local_vram && moe_acc_i32_slab_.ptr != nullptr &&
				       moe_ovf_log_slab_.is_device_local_vram && moe_ovf_log_slab_.ptr != nullptr &&
				       moe_ovf_count_slab_.is_device_local_vram && moe_ovf_count_slab_.ptr != nullptr &&
				       fn_moe_scatter_weights_ != nullptr &&
				       fn_moe_combine_i32_ != nullptr &&
				       fn_moe_reset_ovf_ != nullptr);
		HipMoeL3AccCtx l3_ctx{};
		bool           l3_consumed = false;
		if (l3_ready) {
			if (moe_l3_acc_dirty_) {
				/* A previous combine / reset launch failed after the down kernel accumulated: drop its stale sums. */
				rc = memset_async(moe_acc_i32_slab_.ptr, 0, moe_acc_i32_slab_.bytes);
				if (rc == 0)
					rc = memset_async(moe_ovf_count_slab_.ptr, 0, moe_ovf_count_slab_.bytes);
				if (rc != 0)
					return rc;
				moe_l3_acc_dirty_ = false;
			}
			void    *slot_map = moe_tok_slot_map_buf_;
			void *weights =
				cfg_.moe_scale_input ? moe_ones_weights_buf_ : moe_exp_weights_buf_;
			void    *sw       = moe_sorted_weights_buf_;
			uint32_t ns       = n_slots;
			void    *sp[]     = { &slot_map, &weights, &sw, &ns };
			rc = launch_kernel(fn_moe_scatter_weights_, (n_slots + 255u) / 256u, 1u, 1u,
					   256u, 1u, 1u, 0u, sp);
			if (rc != 0)
				return rc;
			l3_ctx.acc_i32              = moe_acc_i32_slab_.ptr;
			l3_ctx.ovf_log              = moe_ovf_log_slab_.ptr;
			l3_ctx.ovf_count            = moe_ovf_count_slab_.ptr;
			l3_ctx.sorted_tok_idx       = moe_sorted_tok_idx_buf_;
			l3_ctx.sorted_weights       = moe_sorted_weights_buf_;
			l3_ctx.n_tokens             = n_tokens;
			l3_ctx.top_k                = top_k;
			l3_ctx.is_device_local_vram = true;
			lc.moe_l3_acc               = &l3_ctx;
			lc.moe_l3_acc_consumed      = &l3_consumed;
		}

		rc = quant_registry_.launch_moe_grouped_down(
			lc, moe_act_buf_, lw.ffn_down_exps, moe_tile_map_buf_, moe_tile_count_buf_,
			moe_sorted_x_buf_, max_tiles, cfg_.d_ff_expert, d_model, n_slots);
		/* A handler that consumed the accumulator has written into the slabs, whatever else it returned. */
		if (l3_consumed)
			moe_l3_acc_dirty_ = true;
		if (rc != 0)
			return rc;

		if (l3_consumed) {
			void *acc = moe_acc_i32_slab_.ptr;
			void *ovf = moe_ovf_log_slab_.ptr;
			void *cnt = moe_ovf_count_slab_.ptr;
			void *out = out_buf;
			void *cp[] = { &acc, &ovf, &cnt, &out, &n_tokens, &d_model };
			rc = launch_kernel(fn_moe_combine_i32_, (d_model + 255u) / 256u, n_tokens, 1u,
					   256u, 1u, 1u, 0u, cp);
			if (rc != 0)
				return rc;
			void *rp[] = { &cnt };
			rc = launch_kernel(fn_moe_reset_ovf_, 1u, 1u, 1u, 32u, 1u, 1u, 0u, rp);
			if (rc != 0)
				return rc;
			/* Clean again only now: combine zeroed acc_i32 and the reset zeroed ovf_count. */
			moe_l3_acc_dirty_ = false;
			return 0;
		}

		/* 5. Deterministic weighted un-group: out[t] = sum_k w[t, k] * sorted_out[row(t, k)] */
		void *sorted_out = moe_sorted_x_buf_;
		void *slot       = moe_tok_slot_map_buf_;
		void *weights = cfg_.moe_scale_input ? moe_ones_weights_buf_ : moe_exp_weights_buf_;
		void *out        = out_buf;
		void *params[]   = { &sorted_out, &slot, &weights, &out, &n_tokens, &d_model, &top_k };
		return launch_kernel(fn_moe_ungroup_, (d_model + 255u) / 256u, n_tokens, 1u,
				     256u, 1u, 1u, 0u, params);
	}

	int run_shared_expert_add(const HipLayerWeights &lw, uint32_t n_tokens, void *moe_out,
	                          bool fuse_hidden_residual = false, void *next_norm_w = nullptr,
	                          void *x_in = nullptr) const
	{
		void *shexp_in = x_in ? x_in : x_norm_buf_;
		const uint32_t d_sh = lw.shared_non_gated ? lw.ffn_up_shexp.R : lw.ffn_gate_shexp.R;
		const uint32_t n_sh = n_tokens * d_sh;

		int rc = -ENOTSUP;
		if (lw.shared_non_gated) {
			/* 2-matrix ReLU^2 shared expert: down(relu2(up(x))) */
			rc = launch_matmul(shexp_in, n_tokens, lw.ffn_up_shexp, nullptr,
			                   shexp_gate_buf_);
			if (rc == 0)
				rc = launch_relu2(shexp_gate_buf_, n_sh);
			if (rc != 0)
				return rc;
		} else if (cfg_.swiglu_limit <= 0.0f && n_sh > 0u) {
			rc = quant_registry_.launch_gate_up_swiglu(
				quant_launch_ctx(), shexp_in, n_tokens, lw.ffn_gate_shexp,
				lw.ffn_up_shexp, shexp_gate_buf_);
		}
		if (rc == -ENOTSUP && !lw.shared_non_gated) {
			rc = launch_matmul(shexp_in, n_tokens, lw.ffn_gate_shexp, nullptr,
			                   shexp_gate_buf_);
			if (rc != 0)
				return rc;
			rc = launch_matmul(shexp_in, n_tokens, lw.ffn_up_shexp, nullptr,
			                   shexp_up_buf_);
			if (rc != 0)
				return rc;
			if (n_sh > 0u) {
				void    *gp = shexp_gate_buf_;
				void    *up = shexp_up_buf_;
				void    *op = shexp_gate_buf_;
				uint32_t c  = n_sh;
				if (cfg_.swiglu_limit > 0.0f) {
					/* DeepSeek-family activation limit: silu(min(gate, L)) * clamp(up, -L, L) */
					float limit = cfg_.swiglu_limit;
					void *limit_params[] = { &gp, &up, &op, &c, &limit };
					rc = launch_kernel(fn_mla_swiglu_limit_, (c + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, limit_params);
				} else {
					void *params[] = { &gp, &up, &op, &c };
					rc = launch_kernel(fn_swiglu_, (c + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, params);
				}
				if (rc != 0)
					return rc;
			}
		} else if (rc != 0) {
			return rc;
		}
		rc = launch_matmul(shexp_gate_buf_, n_tokens, lw.ffn_down_shexp, nullptr, shexp_out_buf_);
		if (rc != 0)
			return rc;

		void *xn = shexp_in;
		void    *gw   = lw.ffn_gate_inp_shexp ? lw.ffn_gate_inp_shexp : dummy_buf_;
		void    *so   = shexp_out_buf_;
		uint32_t dm   = cfg_.d_model;
		uint32_t hgat = lw.ffn_gate_inp_shexp ? 1u : 0u;
		if (fuse_hidden_residual && next_norm_w && fn_shexp_gate_add_res_rmsnorm_) {
			void *hid = hidden_buf_;
			float eps = cfg_.rms_eps;
			void *params[] = { &xn, &gw, &so, &moe_out, &hid, &next_norm_w, &n_tokens, &dm, &hgat, &eps };
			return launch_kernel(fn_shexp_gate_add_res_rmsnorm_, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
		}
		if (fuse_hidden_residual && fn_shexp_gate_add_res_) {
			void *hid = hidden_buf_;
			void *params[] = { &xn, &gw, &so, &moe_out, &hid, &n_tokens, &dm, &hgat };
			return launch_kernel(fn_shexp_gate_add_res_, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
		}
		void *params[] = { &xn, &gw, &so, &moe_out, &n_tokens, &dm, &hgat };
		return launch_kernel(fn_shexp_gate_add_, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
	}

	int run_full_layer_impl(const HipLayerWeights &lw,
				HipLayerState &st,
				uint32_t pos,
				uint32_t n_tokens,
				uint32_t slot_id,
				const uint32_t *batch_slots,
				const uint32_t *batch_positions,
				bool is_mtp = false,
				const GraphDecodeStep *ind = nullptr,
				HipScopeLayerCtx *scope_ctx = nullptr,
				bool pre_attn_norm_done = false,
				void *next_norm_w = nullptr) const
	{
		if (lw.has_altup)
			return run_gemma3n_layer_impl(lw, st, pos, n_tokens, slot_id, batch_slots,
			                              batch_positions, ind);
		int rc = 0;
		if (lw.has_ple) {
			rc = run_ple_block_impl(lw, st, n_tokens, slot_id, batch_slots);
			if (rc != 0)
				return rc;
		}
		const bool fuse_pre_ffn =
			!cfg_.use_layer_norm && !cfg_.parallel_attn_ffn && !lw.glm5_hc_attn.valid &&
			!lw.hc_attn.valid && !lw.glm5_hc_ffn.valid && !lw.hc_ffn.valid &&
			lw.ffn_norm_w != nullptr && fn_add_res_rmsnorm_ != nullptr &&
			!cfg_.has_residual_scale() && !cfg_.single_sublayer_blocks;
		rc = run_attention_sublayer_impl(lw, st, pos, n_tokens, slot_id,
						 batch_slots, batch_positions, is_mtp, ind, scope_ctx,
						 pre_attn_norm_done, fuse_pre_ffn);
		if (rc != 0)
			return rc;
		/* A single-sublayer mixer block (Nemotron-H Mamba-2 / attention) ends with its own residual */
		if (cfg_.single_sublayer_blocks && !layer_kind_is_ffn_only(lw.kind))
			return run_layer_epilogue(lw, n_tokens, batch_slots != nullptr);
		if (fuse_pre_ffn) {
			rc = launch_add_residual_rmsnorm(hidden_buf_, proj_buf_, lw.ffn_norm_w, x_norm_buf_,
							 n_tokens, cfg_.d_model, cfg_.rms_eps);
		} else if (!cfg_.parallel_attn_ffn && !layer_kind_is_ffn_only(lw.kind)) {
			/* an FFN-only block reads the attn_norm output the mixer stage already left in x_norm_buf_ */
			rc = run_pre_ffn_norm(lw, n_tokens);
		}
		if (rc != 0)
			return rc;
		void *ffn_in = cfg_.parallel_attn_ffn ? par_norm_buf_ : x_norm_buf_;

		bool post_ffn_done = false;
		if (cfg_.moe_parallel_dense && lw.is_moe) {
			if (!parallel_dense_buf_)
				return -EINVAL;
			rc = run_dense_swiglu_body(lw, n_tokens, parallel_dense_buf_);
			if (rc != 0)
				return rc;
			if (lw.ffn_post_norm_1_w) {
				rc = launch_rmsnorm(parallel_dense_buf_, 0u, lw.ffn_post_norm_1_w,
				                    parallel_dense_buf_, n_tokens, cfg_.d_model,
				                    cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			rc = run_moe_router_logits_and_topk(lw, hidden_buf_, n_tokens, x_norm_buf_);
			if (rc != 0)
				return rc;
			if (scope_ctx && scope_ctx->want_routing && !is_mtp) {
				rc = read_back_moe_routing(n_tokens, scope_ctx->batched,
				                           scope_ctx->exp_ids,
				                           scope_ctx->exp_weights);
				if (rc != 0)
					return rc;
			}
			rc = launch_rmsnorm(hidden_buf_, 0u, lw.ffn_pre_norm_2_w, x_norm_buf_,
			                    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
			if (lw.ffn_post_norm_2_w) {
				rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_2_w, proj_buf_,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			rc = launch_add_residual(proj_buf_, parallel_dense_buf_,
			                         n_tokens * cfg_.d_model);
			if (rc != 0)
				return rc;
			if (lw.ffn_post_norm_w) {
				rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		} else if (lw.is_moe) {
			rc = run_moe_router_logits_and_topk(lw, ffn_in, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
			if (scope_ctx && scope_ctx->want_routing && !is_mtp) {
				rc = read_back_moe_routing(n_tokens, scope_ctx->batched,
							   scope_ctx->exp_ids, scope_ctx->exp_weights);
				if (rc != 0)
					return rc;
			}
			rc = run_moe_local_experts(lw, n_tokens, proj_buf_, ffn_in);
			if (rc != 0)
				return rc;
			if (lw.has_shared_expert) {
				const bool can_fuse_shexp =
					!cfg_.use_layer_norm && !cfg_.parallel_attn_ffn &&
					!lw.glm5_hc_ffn.valid && !lw.hc_ffn.valid &&
					!lw.ffn_post_norm_w && !cfg_.has_residual_scale() &&
					(fn_shexp_gate_add_res_ != nullptr ||
				         (next_norm_w &&
				          fn_shexp_gate_add_res_rmsnorm_ != nullptr));
				rc = run_shared_expert_add(lw, n_tokens, proj_buf_, can_fuse_shexp,
				                           can_fuse_shexp ? next_norm_w : nullptr,
				                           ffn_in);
				if (rc != 0)
					return rc;
				post_ffn_done = can_fuse_shexp;
			}
			if (!post_ffn_done && lw.ffn_post_norm_w) {
				rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		} else {
			rc = run_dense_swiglu_body(lw, n_tokens, proj_buf_, ffn_in);
			if (rc != 0)
				return rc;
			if (lw.ffn_post_norm_w) {
				rc = launch_rmsnorm(proj_buf_, 0u, lw.ffn_post_norm_w, proj_buf_,
				                    n_tokens, cfg_.d_model, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
		}

		if (!post_ffn_done) {
			if (next_norm_w && !cfg_.use_layer_norm && !cfg_.parallel_attn_ffn &&
			    !lw.glm5_hc_ffn.valid && !lw.hc_ffn.valid && fn_add_res_rmsnorm_) {
				rc = launch_add_residual_rmsnorm(hidden_buf_, proj_buf_,
				                                 next_norm_w, x_norm_buf_, n_tokens,
				                                 cfg_.d_model, cfg_.rms_eps);
			} else {
				rc = run_post_ffn_residual(lw, n_tokens, proj_buf_);
			}
			if (rc != 0)
				return rc;
		}
		return run_layer_epilogue(lw, n_tokens, batch_slots != nullptr);
	}

	/* Gemma 4 PLE and layer_scalar, the tail of every layer. */
	int run_layer_epilogue(const HipLayerWeights &lw, uint32_t n_tokens, bool batched) const
	{
		int rc = 0;
		if (lw.has_gemma4_ple) {
			rc = run_gemma4_ple_layer(lw.layer_index - layer_start_, lw, n_tokens,
			                          batched);
			if (rc != 0)
				return rc;
		}
		if (lw.layer_output_scale != 1.0f) {
			const uint64_t total =
				static_cast<uint64_t>(n_tokens) * cfg_.residual_dim();
			rc = launch_vec_scale(hidden_buf_, total, lw.layer_output_scale);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int run_full_layer(const HipLayerWeights &lw,
			   HipLayerState &st,
			   uint32_t pos,
			   uint32_t n_tokens,
			   uint32_t slot_id = 0u,
			   bool is_mtp = false,
			   const GraphDecodeStep *ind = nullptr) const
	{
		return run_full_layer_impl(lw, st, pos, n_tokens, slot_id, nullptr, nullptr, is_mtp, ind, nullptr);
	}

	int run_instrumented_layer(uint32_t layer,
				   const HipLayerWeights &lw,
				   HipLayerState &st,
				   uint32_t pos,
				   uint32_t n_tokens,
				   uint32_t slot_id,
				   const uint32_t *batch_slots,
				   const uint32_t *batch_positions,
				   const GraphDecodeStep *ind,
				   bool capture_scope,
				   bool batched)
	{
		if (!capture_scope) {
			return run_full_layer_impl(lw, st, pos, n_tokens, slot_id,
						   batch_slots, batch_positions, false, ind, nullptr);
		}

		const bool want_writes = scope_wants_writes(n_tokens, batched);
		const bool want_lens   = scope_wants_lens_for_layer(layer, n_tokens, batched);
		const bool want_route  = lw.is_moe && scope_wants_routing(n_tokens, batched);
		std::vector<float> h_before;
		int rc = 0;
		if (want_writes) {
			rc = read_back_scope_hidden(n_tokens, batched, h_before);
			if (rc != 0)
				return rc;
		}
		HipScopeLayerCtx scope_ctx{};
		scope_ctx.want_reads   = want_writes && layer_uses_mhc(lw);
		scope_ctx.want_routing = want_route;
		scope_ctx.batched      = batched;
		scope_ctx.n_tokens     = n_tokens;

		rc = run_full_layer_impl(lw, st, pos, n_tokens, slot_id,
					 batch_slots, batch_positions, false, ind, &scope_ctx);
		if (rc != 0)
			return rc;
		/* DeepStack lands before steering and capture, so they observe the post-DeepStack residual. */
		if (!pending_deepstack_.empty()) {
			rc = apply_deepstack(layer, n_tokens);
			if (rc != 0)
				return rc;
		}
		rc = scope_apply_steering_positions(layer, pos, batch_positions, n_tokens, batched);
		if (rc != 0)
			return rc;
		if (scope_ctx.want_reads && !scope_ctx.reads.empty())
			scope_record_reads(layer, scope_ctx.reads.data(), n_tokens, batched);
		if (want_route && !scope_ctx.exp_ids.empty()) {
			scope_record_routing(layer, scope_ctx.exp_ids.data(), scope_ctx.exp_weights.data(),
					     n_tokens, batched, /*has_all_rows=*/false);
		}
		if (want_writes || want_lens) {
			std::vector<float> h_after;
			rc = read_back_scope_hidden(n_tokens, batched, h_after);
			if (rc != 0)
				return rc;
			scope_record_writes_and_lens(layer, h_before, h_after, n_tokens, batched);
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Async copy & wire transfer helpers                                 */
	/* ------------------------------------------------------------------ */

	int enqueue_export_f32_to_shared(void *src_f32,
					 size_t n_elems,
					 const struct macrdna_metal_buf_info &info,
					 size_t byte_offset,
					 bool wire_f32)
	{
		if (n_elems > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (wire_f32 && (byte_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		if (info.r9700_gpuva != 0u) {
			if (wire_f32) {
				void *dst_dev = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
				return memcpy_async(dst_dev, src_f32, n_bytes, kHipMemcpyDeviceToDevice);
			}
			void *dst_base = reinterpret_cast<void *>(static_cast<uintptr_t>(info.r9700_gpuva));
			return launch_pack_f16(src_f32, dst_base,
					       static_cast<uint64_t>(byte_offset >> 1),
					       static_cast<uint32_t>(n_elems));
		}

		if (!info.cpu_ptr)
			return -EIO;
		void *dst_host = ptr_add_bytes(info.cpu_ptr, byte_offset);
		if (wire_f32)
			return memcpy_async(dst_host, src_f32, n_bytes, kHipMemcpyDeviceToHost);

		int rc = ensure_wire_f16_buf(n_bytes);
		if (rc != 0)
			return rc;
		rc = launch_pack_f16(src_f32, wire_f16_buf_, 0u, static_cast<uint32_t>(n_elems));
		if (rc != 0)
			return rc;
		rc = memcpy_async(dst_host, wire_f16_buf_, n_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return 0;
	}

	int enqueue_import_f32_from_shared(const struct macrdna_metal_buf_info &info,
					   size_t byte_offset,
					   void *dst_f32,
					   size_t n_elems,
					   bool wire_f32)
	{
		if (n_elems > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (wire_f32 && (byte_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		if (info.r9700_gpuva != 0u) {
			if (wire_f32) {
				void *src_dev = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
				return memcpy_async(dst_f32, src_dev, n_bytes, kHipMemcpyDeviceToDevice);
			}
			void *src_base = reinterpret_cast<void *>(static_cast<uintptr_t>(info.r9700_gpuva));
			return launch_unpack_f16(src_base, dst_f32,
						 static_cast<uint64_t>(byte_offset >> 1),
						 static_cast<uint32_t>(n_elems));
		}

		if (!info.cpu_ptr)
			return -EIO;
		const void *src_host = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
		if (wire_f32)
			return memcpy_async(dst_f32, src_host, n_bytes, kHipMemcpyHostToDevice);

		int rc = ensure_wire_f16_buf(n_bytes);
		if (rc != 0)
			return rc;
		rc = memcpy_async(wire_f16_buf_, src_host, n_bytes, kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		rc = launch_unpack_f16(wire_f16_buf_, dst_f32, 0u, static_cast<uint32_t>(n_elems));
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return 0;
	}

	int export_f32_buf_to_shared(void *src_f32,
				     size_t n_elems,
				     macrdna_metal_buf_t *shared,
				     size_t byte_offset,
				     bool wire_f32)
	{
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;
		rc = enqueue_export_f32_to_shared(src_f32, n_elems, info, byte_offset, wire_f32);
		if (rc != 0)
			return rc;
		return sync();
	}

	int import_f32_buf_from_shared(macrdna_metal_buf_t *shared,
				       size_t byte_offset,
				       void *dst_f32,
				       size_t n_elems,
				       bool wire_f32)
	{
		struct macrdna_metal_buf_info info;
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;
		rc = enqueue_import_f32_from_shared(info, byte_offset, dst_f32, n_elems, wire_f32);
		if (rc != 0)
			return rc;
		return sync();
	}

	int copy_recurrent_states(bool to_snapshot)
	{
		if (experts_only_)
			return 0;
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (!has_any_linear_ && !has_any_mamba2_ && !has_any_shortconv_ && !has_any_kda_ &&
		    !has_any_ple_)
			return 0;

		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = states_[idx];
			if (st.conv_bytes > 0u && st.conv_state && st.snap_conv_state) {
				void *src = to_snapshot ? st.conv_state : st.snap_conv_state;
				void *dst = to_snapshot ? st.snap_conv_state : st.conv_state;
				int rc = memcpy_async(dst, src, st.conv_bytes, kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
			}
			if (st.s_bytes > 0u && st.delta_s && st.snap_delta_s) {
				void *src = to_snapshot ? st.delta_s : st.snap_delta_s;
				void *dst = to_snapshot ? st.snap_delta_s : st.delta_s;
				int rc = memcpy_async(dst, src, st.s_bytes, kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
			}
			if (st.ple_conv_bytes > 0u && st.ple_conv_state && st.snap_ple_conv_state) {
				void *src = to_snapshot ? st.ple_conv_state : st.snap_ple_conv_state;
				void *dst = to_snapshot ? st.snap_ple_conv_state : st.ple_conv_state;
				int rc = memcpy_async(dst, src, st.ple_conv_bytes, kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
			}
			if (!to_snapshot) {
				st.hist_ssm_cursor = 0u;
				st.hist_ple_cursor = 0u;
			}
		}
		return 0;
	}

	int copy_vram_and_shared(void *vram_ptr,
				 const struct macrdna_metal_buf_info &info,
				 size_t shared_offset,
				 size_t bytes,
				 bool is_export)
	{
		if (bytes == 0u)
			return 0;
		if (info.r9700_gpuva != 0u) {
			void *shared_dev = reinterpret_cast<void *>(
				static_cast<uintptr_t>(info.r9700_gpuva + shared_offset));
			return is_export
				? memcpy_async(shared_dev, vram_ptr, bytes, kHipMemcpyDeviceToDevice)
				: memcpy_async(vram_ptr, shared_dev, bytes, kHipMemcpyDeviceToDevice);
		}
		if (!info.cpu_ptr)
			return -EIO;
		void *shared_host = ptr_add_bytes(info.cpu_ptr, shared_offset);
		return is_export
			? memcpy_async(shared_host, vram_ptr, bytes, kHipMemcpyDeviceToHost)
			: memcpy_async(vram_ptr, shared_host, bytes, kHipMemcpyHostToDevice);
	}

	/* ------------------------------------------------------------------ */
	/* DeviceStateAdapter overrides                                       */
	/* ------------------------------------------------------------------ */

	int alloc_device_state(const DeviceStateAllocPlan &plan,
			       const KvBlockPool &initial_pool) override
	{
		if (!kv_type_is_valid(plan.kv_type_k) || !kv_type_is_valid(plan.kv_type_v))
			return -EINVAL;
		if (cfg_.uses_mla() && !experts_only_ && kv_type_is_rotated(plan.kv_type_k) &&
		    ((cfg_.mla.kv_lora_rank % 32u) != 0u || (cfg_.mla.rope_dim() % 32u) != 0u))
			return -ENOTSUP;
		if (!recurrent_state_format_is_valid_live(plan.live_state_format))
			return -EINVAL;
		/* A standalone MLA MTP block has no trunk layers, hence no paged KV, yet still decodes through the Split-K scratch. */
		const bool want_splitk =
			plan.has_paged_kv || plan.has_swa_ring || (cfg_.uses_mla() && mtp_.loaded);
		size_t bt_bytes        = 0u;
		size_t splitk_o_bytes  = 0u;
		size_t splitk_ml_bytes = 0u;
		if (plan.has_paged_kv)
			bt_bytes = initial_pool.block_table_count() * sizeof(uint32_t);
		if (want_splitk) {
			/*
			 * Split-K decode scratch: one normalized partial per (item, head, split). GQA partials are
			 * head_dim wide for plan.max_slots items and kMaxGqaSplitK splits; MLA partials are kv_lora_rank
			 * wide (the latent output) for up to mla_abs_items() items and the largest split count
			 * choose_split_k() can pick for n_heads.
			 */
			const bool     mla      = cfg_.uses_mla();
			const uint64_t n_items  = mla ? mla_abs_items() : plan.max_slots;
			const uint64_t n_splits = mla ? mla_split_capacity() : kMaxGqaSplitK;
			const uint64_t o_dim = mla ? cfg_.mla.kv_lora_rank : cfg_.max_head_dim();
			uint64_t sh = 0u, shs = 0u, shsd = 0u, ob = 0u, mlb = 0u;
			if (__builtin_mul_overflow(n_items, static_cast<uint64_t>(cfg_.n_heads), &sh) ||
			    __builtin_mul_overflow(sh, n_splits, &shs) ||
			    __builtin_mul_overflow(shs, o_dim, &shsd) ||
			    __builtin_mul_overflow(shsd, static_cast<uint64_t>(sizeof(float)), &ob) ||
			    __builtin_mul_overflow(shs, static_cast<uint64_t>(2u * sizeof(float)), &mlb) ||
			    ob > std::numeric_limits<size_t>::max() ||
			    mlb > std::numeric_limits<size_t>::max())
				return -EINVAL;
			splitk_o_bytes  = static_cast<size_t>(ob);
			splitk_ml_bytes = static_cast<size_t>(mlb);
		}

		/* The DSA top-k select keeps one bit per pooled block of a sequence in LDS. */
		if ((has_any_dsa_ || (mtp_.loaded && mtp_.layer.has_dsa)) && cfg_.glm5.dsa.kpool > 0u &&
		    static_cast<uint64_t>(plan.max_seq_len / cfg_.glm5.dsa.kpool) + 2u > kDsaMaxBlocks) {
			std::fprintf(stderr, "HipBackend: DSA context %u tokens exceeds the %u pooled blocks the top-k select holds\n",
				     plan.max_seq_len, kDsaMaxBlocks);
			return -EINVAL;
		}

		int rc = bind_thread();
		if (rc != 0)
			return rc;
		(void)sync();

		clear_state();
		max_seq_len_ = plan.max_seq_len;
		max_slots_   = plan.max_slots;
		if (experts_only_)
			return 0;

		std::vector<float> longrope_inv_freq;
		float new_mscale = rope_mscale_;

		if (plan.has_paged_kv) {
			block_table_buf_ = alloc_dev(bt_bytes);
			if (!block_table_buf_) {
				rc = -ENOMEM;
				goto fail;
			}
			host_block_table_.assign(initial_pool.block_table_count(), kInvalidKvBlock);
			rc = memcpy_async(block_table_buf_, host_block_table_.data(),
					  bt_bytes, kHipMemcpyHostToDevice);
			if (rc != 0)
				goto fail;
			block_table_pending_ = true;
		}
		if (want_splitk) {
			splitk_o_buf_ = alloc_dev(splitk_o_bytes);
			if (!splitk_o_buf_) {
				rc = -ENOMEM;
				goto fail;
			}
			splitk_ml_buf_ = alloc_dev(splitk_ml_bytes);
			if (!splitk_ml_buf_) {
				rc = -ENOMEM;
				goto fail;
			}
			splitk_max_items_ = cfg_.uses_mla() ? mla_abs_items() : max_slots_;
			mla_splitk_cap_   = cfg_.uses_mla() ? mla_split_capacity() : 1u;
		}

		states_.resize(layers_.size());
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			const uint32_t gl = layer_start_ + static_cast<uint32_t>(idx);
			const bool is_kv = layer_kind_has_kv(layers_[idx].kind) && !cfg_.uses_mla();
			const bool owns_kv = !is_kv || cfg_.layer_owns_kv(gl);
			const uint32_t ring_blks = (idx < plan.layer_swa_ring_blocks.size())
			                                   ? plan.layer_swa_ring_blocks[idx]
			                                   : 0u;
			const size_t k_bytes =
				!owns_kv ? 0u
					 : ((ring_blks > 0u) ? plan.layer_swa_k_bytes[idx]
			                                     : plan.k_pool_bytes);
			const size_t v_bytes =
				!owns_kv ? 0u
					 : ((ring_blks > 0u) ? plan.layer_swa_v_bytes[idx]
			                                     : plan.v_pool_bytes);
			rc = alloc_layer_state(layers_[idx], states_[idx], max_seq_len_, max_slots_,
			                       /*is_mtp=*/false, k_bytes, v_bytes,
			                       plan.live_state_format);
			if (rc != 0)
				goto fail;
			states_[idx].kv_cap_blocks =
				(owns_kv && ring_blks == 0u && plan.has_paged_kv &&
			         states_[idx].k_pool != nullptr)
					? plan.num_blocks
					: 0u;
			if (is_kv) {
				const uint32_t global_rdim =
					(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
				states_[idx].sliding_window = cfg_.layer_sliding_window(gl);
				states_[idx].rope_local =
					(d_rope_inv_freq_local_ != nullptr) &&
					(rope_uses_local_table(cfg_, gl) ||
				         (cfg_.is_swa_layer(gl) &&
				          cfg_.head_dim_for_layer(gl) != global_rdim));
				if (owns_kv && ring_blks > 0u) {
					states_[idx].ring_blocks = ring_blks;
					states_[idx].ring_k_slot_bytes =
						k_bytes / std::max<size_t>(1u, plan.max_slots);
					states_[idx].ring_v_slot_bytes =
						v_bytes / std::max<size_t>(1u, plan.max_slots);
				}
			}
		}

		if (mtp_.loaded) {
			rc = alloc_layer_state(mtp_.layer, mtp_state_, max_seq_len_, 1u,
					       /*is_mtp=*/true, 0u, 0u, plan.live_state_format);
			if (rc != 0)
				goto fail;
		}

		if (cfg_.has_ple() && has_any_ple_) {
			const int32_t fill = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
			ple_token_history_slots_.assign(max_slots_, std::vector<int32_t>(max_seq_len_, fill));
		}

		if (rec_history_enabled_ && rec_history_max_slots_ > 0u) {
			rc = alloc_history_buffers(rec_history_max_slots_);
			if (rc != 0)
				goto fail;
		}

		if (cfg_.rope_scaling.type == RopeScalingType::LongRope && !cfg_.uses_mla() &&
		    !cfg_.is_inkling2() && (!cfg_.is_bidirectional() || cfg_.encoder.use_rope) &&
		    d_rope_inv_freq_ != nullptr && plan.max_seq_len > 0u) {
			const uint32_t rdim =
				(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			if (rdim >= 2u) {
				rc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling,
				                           longrope_inv_freq, new_mscale,
				                           plan.max_seq_len);
				if (rc != 0)
					goto fail;
				rc = memcpy_async(d_rope_inv_freq_, longrope_inv_freq.data(),
				                  longrope_inv_freq.size() * sizeof(float),
				                  kHipMemcpyHostToDevice);
				if (rc != 0)
					goto fail;
			}
		}

		rc = sync();
		if (rc != 0) {
			clear_state();
			return rc;
		}
		rope_mscale_ = new_mscale;
		return 0;

	fail:
		/* Drain any prior layers' hipMemsetAsync / hipMemcpyAsync before freeing VRAM buffers. */
		(void)sync();
		clear_state();
		return rc;
	}

	int grow_kv_pool(uint32_t new_num_blocks, size_t new_k_pool_bytes,
	                 size_t new_v_pool_bytes) override
	{
		if (experts_only_)
			return 0;
		int rc = bind_thread();
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		bool swapped_any = false;
		for (auto &st : states_) {
			if (st.ring_blocks > 0u || st.k_pool == nullptr ||
			    st.kv_cap_blocks >= new_num_blocks)
				continue;
			if (new_k_pool_bytes < st.k_pool_bytes ||
			    (new_v_pool_bytes == 0u && st.v_pool != nullptr) ||
			    (new_v_pool_bytes > 0u && new_v_pool_bytes < st.v_pool_bytes)) {
				if (swapped_any)
					invalidate_graphs();
				return -EINVAL;
			}

			void *new_k = alloc_dev(new_k_pool_bytes);
			void *new_v = (new_k && new_v_pool_bytes > 0u) ? alloc_dev(new_v_pool_bytes)
			                                               : nullptr;
			if (!new_k || (new_v_pool_bytes > 0u && !new_v)) {
				free_dev(new_k);
				free_dev(new_v);
				if (swapped_any)
					invalidate_graphs();
				return -ENOMEM;
			}

			rc = memcpy_async(new_k, st.k_pool, st.k_pool_bytes,
			                  kHipMemcpyDeviceToDevice);
			if (rc == 0 && new_k_pool_bytes > st.k_pool_bytes) {
				rc = memset_async(ptr_add_bytes(new_k, st.k_pool_bytes), 0,
				                  new_k_pool_bytes - st.k_pool_bytes);
			}
			if (rc == 0 && new_v_pool_bytes > 0u) {
				if (st.v_pool != nullptr && st.v_pool_bytes > 0u) {
					rc = memcpy_async(new_v, st.v_pool, st.v_pool_bytes,
					                  kHipMemcpyDeviceToDevice);
				}
				if (rc == 0 && new_v_pool_bytes > st.v_pool_bytes) {
					rc = memset_async(ptr_add_bytes(new_v, st.v_pool_bytes), 0,
					                  new_v_pool_bytes - st.v_pool_bytes);
				}
			}
			if (rc == 0)
				rc = sync();
			if (rc != 0) {
				(void)sync();
				free_dev(new_k);
				free_dev(new_v);
				if (swapped_any)
					invalidate_graphs();
				return rc;
			}

			free_dev(st.k_pool);
			free_dev(st.v_pool);
			st.k_pool = new_k;
			st.v_pool = new_v;
			st.k_pool_bytes = new_k_pool_bytes;
			st.v_pool_bytes = new_v_pool_bytes;
			st.kv_cap_blocks = new_num_blocks;
			swapped_any = true;
		}
		if (swapped_any)
			invalidate_graphs();
		return 0;
	}

	void reset_slot_non_kv(uint32_t slot_id, bool do_sync) override
	{
		(void)bind_thread();
		if (slot_id < slot_mrope_delta_.size())
			slot_mrope_delta_[slot_id] = 0;
		for (auto &st : states_)
			reset_layer_state_slot(st, slot_id);
		if (slot_id == 0u && mtp_.loaded)
			reset_layer_state(mtp_state_, 1u);
		if (slot_id < ple_token_history_slots_.size()) {
			const int32_t fill = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
			std::fill(ple_token_history_slots_[slot_id].begin(),
				  ple_token_history_slots_[slot_id].end(), fill);
		}
		if (slot_id == 0u) {
			h_nextn_tokens_ = 0u;
			mtp_h_tokens_   = 0u;
		}
		if (do_sync)
			(void)sync();
	}

	void reset_all_non_kv() override
	{
		(void)bind_thread();
		for (auto &st : states_)
			reset_layer_state(st, max_slots_);
		if (mtp_.loaded)
			reset_layer_state(mtp_state_, 1u);
		if (!ple_token_history_slots_.empty()) {
			const int32_t fill = (cfg_.ple_eos_token_id >= 0) ? cfg_.ple_eos_token_id : 0;
			for (auto &hist : ple_token_history_slots_)
				std::fill(hist.begin(), hist.end(), fill);
		}
		h_nextn_tokens_     = 0u;
		last_hidden_tokens_ = 0u;
		mtp_h_tokens_       = 0u;
		(void)sync();
	}

	int transfer_batch(const StateTransferBatch &batch) override
	{
		int rc = bind_thread();
		if (rc != 0)
			return rc;
		if (batch.is_read) {
			rc = sync();
			if (rc != 0)
				return rc;
		}
		if (batch.ops.empty())
			return sync();

		/* Outer-scoped staging buffers keep async DMA host pointers alive until final sync(). */
		struct ReadStage {
			size_t               op_idx = 0u;
			std::vector<uint8_t> k_stage;
			std::vector<uint8_t> v_stage;
		};
		std::vector<ReadStage>            read_stages;
		std::vector<std::vector<uint8_t>> write_stages;
		read_stages.reserve(batch.ops.size());
		write_stages.reserve(batch.ops.size() * 2u);

		auto fail_drain = [&](int err_rc) -> int {
			(void)sync();
			return err_rc;
		};

		/* Physical block of the op's b_rel-th block: a SWA ring layer addresses its per-slot ring directly. */
		auto phys_of = [&batch](const StateTransferOp &o, uint32_t b_rel) -> uint32_t {
			if (o.is_swa_ring)
				return o.slot_id * o.ring_blocks +
				       ((o.block_start + b_rel) % o.ring_blocks);
			return batch.phys_blocks[o.phys_offset + b_rel];
		};

		for (size_t oi = 0u; oi < batch.ops.size(); oi++) {
			const auto &op = batch.ops[oi];
			if (op.kind == StateTransferKind::KvRange) {
				if (op.n_tokens == 0u)
					continue;
				if (op.layer_idx >= states_.size())
					return fail_drain(-EINVAL);
				const uint32_t nkvh =
					(op.n_kv_heads > 0u) ? op.n_kv_heads : batch.n_kv_heads;
				const size_t k_rb =
					(op.k_row_bytes > 0u) ? op.k_row_bytes : batch.k_row_bytes;
				const size_t v_rb =
					(op.k_row_bytes > 0u) ? op.v_row_bytes : batch.v_row_bytes;
				const size_t k_blk_bytes =
					static_cast<size_t>(nkvh) * kKvBlockSize * k_rb;
				const size_t v_blk_bytes =
					static_cast<size_t>(nkvh) * kKvBlockSize * v_rb;
				auto &st = states_[op.layer_idx];
				/* A latent (MLA) cache has no V pool (v_rb == 0): only its K rows move. */
				if (!st.k_pool || (v_rb > 0u && !st.v_pool))
					return fail_drain(-EINVAL);
				if (op.is_swa_ring &&
				    (op.ring_blocks == 0u || op.ring_blocks != st.ring_blocks))
					return fail_drain(-EINVAL);

				if (batch.is_read) {
					read_stages.emplace_back();
					auto &rs = read_stages.back();
					rs.op_idx = oi;
					rs.k_stage.resize(static_cast<size_t>(op.block_count) * k_blk_bytes);
					rs.v_stage.resize(static_cast<size_t>(op.block_count) * v_blk_bytes);
					for (uint32_t b_rel = 0u; b_rel < op.block_count; b_rel++) {
						const uint32_t phys = phys_of(op, b_rel);
						rc = memcpy_async(rs.k_stage.data() + static_cast<size_t>(b_rel) * k_blk_bytes,
								  ptr_add_bytes(st.k_pool, static_cast<size_t>(phys) * k_blk_bytes),
								  k_blk_bytes, kHipMemcpyDeviceToHost);
						if (rc != 0)
							return fail_drain(rc);
						if (v_rb > 0u) {
							rc = memcpy_async(rs.v_stage.data() + static_cast<size_t>(b_rel) * v_blk_bytes,
									  ptr_add_bytes(st.v_pool, static_cast<size_t>(phys) * v_blk_bytes),
									  v_blk_bytes, kHipMemcpyDeviceToHost);
							if (rc != 0)
								return fail_drain(rc);
						}
					}
				} else {
					write_stages.emplace_back(static_cast<size_t>(op.block_count) * k_blk_bytes, 0u);
					auto &k_stage = write_stages.back();
					write_stages.emplace_back(static_cast<size_t>(op.block_count) * v_blk_bytes, 0u);
					auto &v_stage = write_stages.back();
					pack_kv_range_to_stage(batch, op, k_stage.data(), v_stage.data());

					for (uint32_t b_rel = 0u; b_rel < op.block_count; b_rel++) {
						const uint32_t b        = op.block_start + b_rel;
						const uint32_t phys = phys_of(op, b_rel);
						const uint32_t blk_tok0 = b << kKvBlockShift;
						const uint32_t lo       = (op.pos_start > blk_tok0) ? (op.pos_start - blk_tok0) : 0u;
						const uint32_t hi       = std::min<uint32_t>(kKvBlockSize, (op.pos_start + op.n_tokens) - blk_tok0);
						if (op.whole_blocks || (lo == 0u && hi == kKvBlockSize)) {
							rc = memcpy_async(ptr_add_bytes(st.k_pool, static_cast<size_t>(phys) * k_blk_bytes),
									  k_stage.data() + static_cast<size_t>(b_rel) * k_blk_bytes,
									  k_blk_bytes, kHipMemcpyHostToDevice);
							if (rc != 0)
								return fail_drain(rc);
							if (v_rb > 0u) {
								rc = memcpy_async(ptr_add_bytes(st.v_pool, static_cast<size_t>(phys) * v_blk_bytes),
										  v_stage.data() + static_cast<size_t>(b_rel) * v_blk_bytes,
										  v_blk_bytes, kHipMemcpyHostToDevice);
								if (rc != 0)
									return fail_drain(rc);
							}
						} else {
							const size_t span = static_cast<size_t>(hi - lo);
							for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
								const uint64_t k_dev = kv_pool_row_offset(phys, kvh, lo, nkvh, k_rb);
								const uint64_t k_src = kv_pool_row_offset(b_rel, kvh, lo, nkvh, k_rb);
								rc = memcpy_async(ptr_add_bytes(st.k_pool, static_cast<size_t>(k_dev)),
										  k_stage.data() + k_src,
										  span * k_rb, kHipMemcpyHostToDevice);
								if (rc != 0)
									return fail_drain(rc);
								if (v_rb > 0u) {
									const uint64_t v_dev = kv_pool_row_offset(phys, kvh, lo, nkvh, v_rb);
									const uint64_t v_src = kv_pool_row_offset(b_rel, kvh, lo, nkvh, v_rb);
									rc = memcpy_async(ptr_add_bytes(st.v_pool, static_cast<size_t>(v_dev)),
											  v_stage.data() + v_src,
											  span * v_rb, kHipMemcpyHostToDevice);
									if (rc != 0)
										return fail_drain(rc);
								}
							}
						}
					}
				}
			} else if (op.kind == StateTransferKind::AuxSlice) {
				if (op.bytes == 0u)
					continue;
				void *dev_ptr = nullptr;
				if (op.aux_kind == StateAuxKind::MtpK) {
					dev_ptr = mtp_state_.k_cache;
				} else if (op.aux_kind == StateAuxKind::MtpV) {
					dev_ptr = mtp_state_.v_cache;
				} else if (op.aux_kind == StateAuxKind::MtpDsaIdx) {
					dev_ptr = mtp_state_.dsa_idx;
					if (!batch.is_read && !mtp_state_.dsa_pooled.empty())
						mtp_state_.dsa_pooled[0] = 0u; /* rewritten rows: the pooled keys are rebuilt on demand */
				} else {
					if (op.layer_idx >= states_.size())
						return fail_drain(-EINVAL);
					auto &st = states_[op.layer_idx];
					switch (op.aux_kind) {
					case StateAuxKind::QsaIdxK:
						dev_ptr = slot_ptr(st.idx_k_raw, op.slot_id, st.idx_k_raw_bytes);
						break;
					case StateAuxKind::ConvState:
						dev_ptr = slot_ptr(st.conv_state, op.slot_id, st.conv_bytes);
						break;
					case StateAuxKind::DeltaS:
						dev_ptr = slot_ptr(st.delta_s, op.slot_id, st.s_bytes);
						break;
					case StateAuxKind::PleConv:
						dev_ptr = slot_ptr(st.ple_conv_state, op.slot_id, st.ple_conv_bytes);
						break;
					case StateAuxKind::DsaIdx:
						dev_ptr = slot_ptr(st.dsa_idx, op.slot_id, st.dsa_idx_bytes);
						if (!batch.is_read && op.slot_id < st.dsa_pooled.size())
							st.dsa_pooled[op.slot_id] = 0u; /* rewritten rows: the pooled keys are rebuilt on demand */
						break;
					default:
						return fail_drain(-EINVAL);
					}
				}
				if (!dev_ptr)
					return fail_drain(-EINVAL);
				void *vram_slice = ptr_add_bytes(dev_ptr, op.dev_byte_offset);
				if (op.shared_info) {
					rc = copy_vram_and_shared(vram_slice, *op.shared_info,
								  op.shared_byte_offset, op.bytes, batch.is_read);
				} else {
					if (!op.host_ptr)
						return fail_drain(-EIO);
					rc = batch.is_read
						     ? memcpy_async(op.host_ptr, vram_slice, op.bytes, kHipMemcpyDeviceToHost)
						     : memcpy_async(vram_slice, op.host_ptr, op.bytes, kHipMemcpyHostToDevice);
				}
				if (rc != 0)
					return fail_drain(rc);
			} else if (op.kind == StateTransferKind::QsaRepool) {
				if (op.layer_idx >= layers_.size() || op.layer_idx >= states_.size())
					return fail_drain(-EINVAL);
				if (op.pool_end > op.pool_start) {
					rc = run_qsa_pool_range(layers_[op.layer_idx], states_[op.layer_idx],
								op.pool_start, op.pool_end, op.slot_id);
					if (rc != 0)
						return fail_drain(rc);
				}
			}
		}

		rc = sync();
		if (rc != 0)
			return rc;

		for (const auto &rs : read_stages) {
			unpack_kv_stage_to_host(batch, batch.ops[rs.op_idx],
						rs.k_stage.data(), rs.v_stage.data());
		}
		return 0;
	}

	void capture_ple_history(uint32_t slot_id, uint32_t seq_len,
				 std::vector<int32_t> &out) const override
	{
		if (slot_id < ple_token_history_slots_.size() &&
		    seq_len <= ple_token_history_slots_[slot_id].size()) {
			const auto &hist = ple_token_history_slots_[slot_id];
			out.assign(hist.begin(), hist.begin() + seq_len);
		}
	}

	void restore_ple_history(uint32_t slot_id, uint32_t copy_seq,
				 const std::vector<int32_t> &tokens) override
	{
		if (slot_id >= ple_token_history_slots_.size())
			return;
		auto &hist = ple_token_history_slots_[slot_id];
		size_t n = std::min<size_t>(copy_seq, tokens.size());
		if (n <= hist.size())
			std::memcpy(hist.data(), tokens.data(), n * sizeof(int32_t));
	}

	/* ------------------------------------------------------------------ */
	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	GpuRuntimeSpec              spec_;
	const HipApi               *hip_ = nullptr;
	std::string                 device_name_;
	uint64_t                    total_vram_bytes_ = 0u;
	struct macrdna_metal_hip_fns hip_alloc_fns_{};

	hipModule_t  module_       = nullptr;
	hipStream_t  stream_       = nullptr;
	hipEvent_t   sync_ev_      = nullptr;
	void        *dummy_buf_    = nullptr;
	mutable bool stream_dirty_ = false;

	/* HIP Graph decode capture (hip_graph_cache.h) */
	HipGraphDecodeCache graph_cache_;
	bool                graph_ready_       = false;   /* runtime API, indirect kernels and step buffer present, no env veto */
	bool                qsa_graph_ready_   = false;   /* indirect QSA decode kernels present in HSACO */
	bool                graph_requested_   = true;    /* set_hip_graph_enabled (EngineOptions::enable_hip_graph) */
	HeadScreenMode      head_screen_mode_      = HeadScreenMode::Auto;
	uint32_t            fast_prefill_min_tokens_ = 0u;  /* EngineOptions::fast_prefill: INT8 WMMA prefill from this many rows; 0 = off */
	bool                head_screen_ready_     = false;
	const ModelStore   *hs_store_              = nullptr; /* staged by load_model, consumed by prepare_head_screen */
	TensorView          hs_head_tv_{};
	uint32_t            graph_gen_         = 0u;      /* bumped whenever a recorded graph's frozen pointers may change */
	void               *d_step_args_       = nullptr; /* kDecodeStepArgsBufferBytes of device memory for DecodeStepArgs */
	DecodeStepArgs      h_step_args_{};
	mutable bool        step_args_pending_ = false;   /* the async upload of h_step_args_ is still in flight */

	/* Resolved HSACO kernel functions (format-specific quant kernels live in quant_registry_) */
	HipQuantRegistry quant_registry_;
	const HipQuantOps *extra_ops_   = nullptr; /* optional additional handler, registered before the kernels load */
	void              *extra_state_ = nullptr;
	hipFunction_t fn_rmsnorm_           = nullptr;
	hipFunction_t fn_rmsnorm_unit_scale_ = nullptr;
	hipFunction_t fn_gelu_tanh_mul_ = nullptr;
	hipFunction_t fn_enc_layernorm_ = nullptr;
	hipFunction_t fn_enc_layernorm_heads_2d_ = nullptr;
	hipFunction_t fn_enc_gelu_ = nullptr;
	hipFunction_t fn_enc_geglu_ = nullptr;
	hipFunction_t fn_enc_pos_type_ = nullptr;
	hipFunction_t fn_enc_attn_ = nullptr;
	bool enc_embed_extras_ =
		false; /* position / token-type / embedding-norm / embed_scale stage present */
	bool any_fused_gate_up_ = false;
	bool any_fused_qkv_ = false;
	hipFunction_t fn_split_q_           = nullptr;
	hipFunction_t fn_split_qkv_ = nullptr;
	hipFunction_t fn_rope_              = nullptr;
	hipFunction_t fn_kv_write_          = nullptr;
	hipFunction_t fn_gqa_attn_          = nullptr;
	hipFunction_t fn_swiglu_            = nullptr;
	hipFunction_t fn_gpt_oss_swiglu_ = nullptr;
	hipFunction_t fn_gpt_oss_swiglu_fused_ = nullptr;
	hipFunction_t fn_geglu_ = nullptr;
	hipFunction_t fn_vec_scale_ = nullptr;
	hipFunction_t fn_logit_softcap_ = nullptr;
	hipFunction_t fn_add_res_           = nullptr;
	hipFunction_t fn_zero_f32_          = nullptr;
	hipFunction_t fn_concat_2d_         = nullptr;
	hipFunction_t fn_conv1d_            = nullptr;
	hipFunction_t fn_deltanet_          = nullptr;
	hipFunction_t fn_pack_f16_          = nullptr;
	hipFunction_t fn_unpack_f16_        = nullptr;
	hipFunction_t fn_add_f16_           = nullptr;
	hipFunction_t fn_moe_router_        = nullptr;
	hipFunction_t fn_shexp_gate_add_    = nullptr;
	hipFunction_t fn_mhc_broadcast_     = nullptr;
	hipFunction_t fn_mhc_rmsnorm_       = nullptr;
	hipFunction_t fn_mhc_scale_silu_    = nullptr;
	hipFunction_t fn_mhc_mix_gated_     = nullptr;
	hipFunction_t fn_mhc_post_combine_  = nullptr;
	hipFunction_t fn_mhc_mean_collapse_ = nullptr;
	hipFunction_t fn_qsa_write_raw_     = nullptr;
	hipFunction_t fn_qsa_pool_          = nullptr;
	hipFunction_t fn_qsa_select_        = nullptr;
	hipFunction_t fn_gqa_attn_sparse_        = nullptr;
	hipFunction_t fn_gqa_attn_sparse_splitk_ = nullptr;
	hipFunction_t fn_ple_gate_value_    = nullptr;
	hipFunction_t fn_ple_conv1d_        = nullptr;
	hipFunction_t fn_ple_add_res_       = nullptr;
	hipFunction_t fn_scope_steer_       = nullptr;
	hipFunction_t fn_head_screen_4b_          = nullptr;
	hipFunction_t fn_head_screen_mark_topk_   = nullptr;
	hipFunction_t fn_head_screen_refine_2b_   = nullptr;
	hipFunction_t fn_head_screen_gather_topk_ = nullptr;
	hipFunction_t fn_head_screen_draft_2b_    = nullptr;
	hipFunction_t fn_rope_batched_      = nullptr;
	hipFunction_t fn_q_temp_scale_ = nullptr;
	hipFunction_t fn_kv_write_paged_    = nullptr;
	hipFunction_t fn_gqa_paged_         = nullptr;
	hipFunction_t fn_gqa_paged_splitk_     = nullptr;
	hipFunction_t fn_gqa_paged_splitk_gqa_ = nullptr;
	hipFunction_t fn_gqa_splitk_reduce_    = nullptr;
	hipFunction_t fn_conv1d_batched_    = nullptr;
	/* Mamba-2 / ShortConv / ReLU^2 / scaled-residual kernels (mamba2_ops.hip) */
	hipFunction_t fn_m2_conv_ = nullptr;
	hipFunction_t fn_m2_ssm_f32_ = nullptr;
	hipFunction_t fn_m2_ssm_bf16_ = nullptr;
	hipFunction_t fn_m2_ssd_f32_ = nullptr;
	hipFunction_t fn_m2_ssd_bf16_ = nullptr;
	hipFunction_t fn_m2_gated_norm_ = nullptr;
	hipFunction_t fn_sc_fused_ = nullptr;
	hipFunction_t fn_relu2_ = nullptr;
	hipFunction_t fn_add_scaled_ = nullptr;
	/* Gemma 3n AltUp / Laurel / Gaussian Top-K kernels (gemma3n_ops.hip), resolved when a Gemma 3n model loads */
	hipFunction_t fn_g3n_extract_ = nullptr;
	hipFunction_t fn_g3n_mag_norm_ = nullptr;
	hipFunction_t fn_g3n_predict_ = nullptr;
	hipFunction_t fn_g3n_correct_ = nullptr;
	hipFunction_t fn_g3n_ple_add_ = nullptr;
	hipFunction_t fn_g3n_laurel_ = nullptr;
	hipFunction_t fn_g3n_topk_geglu_ = nullptr;
	hipFunction_t fn_deltanet_batched_  = nullptr;
	hipFunction_t fn_moe_group_         = nullptr;
	hipFunction_t fn_moe_gather_        = nullptr;
	hipFunction_t fn_moe_ungroup_       = nullptr;
	hipFunction_t fn_moe_scatter_weights_ = nullptr;
	hipFunction_t fn_moe_scale_x_slots_ = nullptr;
	hipFunction_t fn_moe_sum_slots_ = nullptr;
	hipFunction_t fn_moe_scale_rows_ = nullptr;
	hipFunction_t fn_moe_combine_i32_     = nullptr;
	hipFunction_t fn_moe_reset_ovf_       = nullptr;
	hipFunction_t fn_gqa_paged_flash_d64_      = nullptr;
	hipFunction_t fn_gqa_paged_flash_d128_     = nullptr;
	hipFunction_t fn_gqa_paged_flash_d256_     = nullptr;
	hipFunction_t fn_deltanet_chunk_wy_prep_   = nullptr;
	hipFunction_t fn_deltanet_chunk_state_k64_ = nullptr;
	hipFunction_t fn_deltanet_chunk_state_k128_ = nullptr;
	hipFunction_t fn_deltanet_rms_norm_gate_   = nullptr;
	hipFunction_t fn_rope_ind_                 = nullptr;
	hipFunction_t fn_q_temp_scale_ind_ = nullptr;
	hipFunction_t fn_rope_mrope_               = nullptr; /* multimodal kernels, resolved on first use */
	hipFunction_t fn_inject_rows_              = nullptr;
	hipFunction_t fn_add_rows_                 = nullptr;
	hipFunction_t fn_kv_write_paged_ind_       = nullptr;
	hipFunction_t fn_gqa_paged_ind_            = nullptr;
	hipFunction_t fn_gqa_paged_splitk_ind_        = nullptr;
	hipFunction_t fn_gqa_paged_splitk_gqa_ind_    = nullptr;
	hipFunction_t fn_add_res_rmsnorm_             = nullptr;
	hipFunction_t fn_shexp_gate_add_res_          = nullptr;
	hipFunction_t fn_shexp_gate_add_res_rmsnorm_  = nullptr;
	hipFunction_t fn_qsa_write_raw_ind_           = nullptr;
	hipFunction_t fn_qsa_pool_ind_                = nullptr;
	hipFunction_t fn_qsa_select_ind_              = nullptr;
	hipFunction_t fn_gqa_attn_sparse_ind_         = nullptr;
	hipFunction_t fn_gqa_attn_sparse_splitk_ind_  = nullptr;

	/* DFlash2 drafter kernels (optional, see resolve_dflash2_kernels) */
	bool          d2_kernels_ready_      = false;
	hipFunction_t fn_d2_capture_tap_     = nullptr;
	hipFunction_t fn_d2_head_norm_rope_  = nullptr;
	hipFunction_t fn_d2_ring_store_      = nullptr;
	hipFunction_t fn_d2_causal_conv_     = nullptr;
	hipFunction_t fn_d2_attn_            = nullptr;
	hipFunction_t fn_d2_topk_            = nullptr;
	hipFunction_t fn_d2_greedy_          = nullptr;
	hipFunction_t fn_e3_concat_norm_     = nullptr;
	hipFunction_t fn_e3_kv_append_       = nullptr;
	hipFunction_t fn_e3_causal_gqa_      = nullptr;
	hipFunction_t fn_e3_argmax_d2t_      = nullptr;
	hipFunction_t fn_lora_project_a_ = nullptr;
	hipFunction_t fn_lora_project_b_add_ = nullptr;

	/* Runtime LoRA adapters, active bindings, and reusable [n_tokens, rank] FP32 scratch */
	struct HipLoraTarget {
		LoraSlotKey base_key{};
		uint32_t in_dim = 0u;
		uint32_t out_dim = 0u;
		uint32_t out_offset = 0u;
		uint32_t rank = 0u;
		float base_scale = 1.0f;
		void *a_dev = nullptr;
		void *b_dev = nullptr;
	};
	struct HipLoraAdapter {
		std::vector<HipLoraTarget> targets;
	};
	struct ActiveHipLoraEntry {
		const HipLoraTarget *target = nullptr;
		float eff_scale = 1.0f;
	};
	std::unordered_map<const HipWeight *, LoraSlotKey> weight_lora_keys_;
	std::unordered_map<uint32_t, HipLoraAdapter> lora_adapters_;
	std::vector<ActiveLoraBinding> active_lora_bindings_;
	std::unordered_map<LoraSlotKey, std::vector<ActiveHipLoraEntry>, LoraSlotKeyHash>
		active_lora_by_key_;
	uint32_t max_active_lora_rank_ = 0u;
	mutable void *lora_tmp_dev_ = nullptr;
	mutable size_t lora_tmp_bytes_ = 0u;

	int resolve_lora_kernels(std::string *err)
	{
		if (fn_lora_project_a_ && fn_lora_project_b_add_)
			return 0;
		if (!hip_ || !module_) {
			if (err)
				*err = std::string(spec_.tag) + ": HIP module is not loaded";
			return -ENOTSUP;
		}
		hipFunction_t fn_a = nullptr;
		hipFunction_t fn_b = nullptr;
		if (hip_->hipModuleGetFunction(&fn_a, module_, "lora_project_a_f16") !=
		            kHipSuccess ||
		    !fn_a) {
			if (err) {
				*err = std::string(spec_.tag) +
				       ": code object lacks 'lora_project_a_f16' (rebuild "
				       "r9700_ops.hsaco)";
			}
			return -ENOTSUP;
		}
		if (hip_->hipModuleGetFunction(&fn_b, module_, "lora_project_b_add_f16") !=
		            kHipSuccess ||
		    !fn_b) {
			if (err) {
				*err = std::string(spec_.tag) +
				       ": code object lacks 'lora_project_b_add_f16' (rebuild "
				       "r9700_ops.hsaco)";
			}
			return -ENOTSUP;
		}
		fn_lora_project_a_ = fn_a;
		fn_lora_project_b_add_ = fn_b;
		return 0;
	}

	void release_lora_adapter(HipLoraAdapter &a)
	{
		for (HipLoraTarget &t : a.targets) {
			free_dev(t.a_dev);
			free_dev(t.b_dev);
		}
		a.targets.clear();
	}

	void clear_lora_adapters()
	{
		if (lora_adapters_.empty() && active_lora_bindings_.empty() &&
		    active_lora_by_key_.empty()) {
			max_active_lora_rank_ = 0u;
			return;
		}
		invalidate_graphs();
		if (hip_ && stream_ && sync_ev_)
			(void)sync();
		for (auto &kv : lora_adapters_)
			release_lora_adapter(kv.second);
		lora_adapters_.clear();
		active_lora_bindings_.clear();
		active_lora_by_key_.clear();
		max_active_lora_rank_ = 0u;
	}

	void tag_weight_lora_key(const HipWeight &w, LoraSlotKey key)
	{
		if (w.valid() && key.valid())
			weight_lora_keys_[&w] = key;
	}

	void tag_model_lora_keys()
	{
		weight_lora_keys_.clear();
		if (has_head_ && lm_head_.valid())
			tag_weight_lora_key(lm_head_, LoraSlotKey{-1, LoraTarget::LmHead});
		if (experts_only_)
			return;
		for (size_t i = 0u; i < layers_.size(); i++) {
			const int32_t l = static_cast<int32_t>(layer_start_ + i);
			const HipLayerWeights &lw = layers_[i];
			if (lw.attn_q.valid())
				tag_weight_lora_key(lw.attn_q, LoraSlotKey{l, LoraTarget::AttnQ});
			else
				tag_weight_lora_key(lw.mla_q, LoraSlotKey{l, LoraTarget::AttnQ});
			tag_weight_lora_key(lw.attn_k, LoraSlotKey{l, LoraTarget::AttnK});
			tag_weight_lora_key(lw.attn_v, LoraSlotKey{l, LoraTarget::AttnV});
			tag_weight_lora_key(lw.attn_output, LoraSlotKey{l, LoraTarget::AttnO});
			if (lw.attn_qkv_full.valid())
				tag_weight_lora_key(lw.attn_qkv_full,
				                    LoraSlotKey{l, LoraTarget::AttnQkv});
			else
				tag_weight_lora_key(lw.attn_qkv,
				                    LoraSlotKey{l, LoraTarget::AttnQkv});
			tag_weight_lora_key(lw.attn_gate, LoraSlotKey{l, LoraTarget::AttnGate});
			tag_weight_lora_key(lw.mla_q_a, LoraSlotKey{l, LoraTarget::AttnQA});
			tag_weight_lora_key(lw.mla_q_b, LoraSlotKey{l, LoraTarget::AttnQB});
			tag_weight_lora_key(lw.mla_kv_a, LoraSlotKey{l, LoraTarget::AttnKvAMqa});
			tag_weight_lora_key(lw.ffn_gate, LoraSlotKey{l, LoraTarget::FfnGate});
			tag_weight_lora_key(lw.ffn_up, LoraSlotKey{l, LoraTarget::FfnUp});
			tag_weight_lora_key(lw.ffn_down, LoraSlotKey{l, LoraTarget::FfnDown});
			tag_weight_lora_key(lw.ffn_gate_up, LoraSlotKey{l, LoraTarget::FfnGateUp});
			tag_weight_lora_key(lw.ssm_out, LoraSlotKey{l, LoraTarget::SsmOut});
		}
	}

	const HipWeight *find_loaded_base_weight(LoraSlotKey key) const
	{
		if (key.target == LoraTarget::LmHead)
			return (has_head_ && lm_head_.valid()) ? &lm_head_ : nullptr;
		if (experts_only_ || key.layer_idx < 0 ||
		    static_cast<uint32_t>(key.layer_idx) < layer_start_ ||
		    static_cast<uint32_t>(key.layer_idx) >= layer_end_) {
			return nullptr;
		}
		const HipLayerWeights &lw =
			layers_[static_cast<size_t>(key.layer_idx) - layer_start_];
		switch (key.target) {
		case LoraTarget::AttnQ:
			if (lw.attn_q.valid())
				return &lw.attn_q;
			return lw.mla_q.valid() ? &lw.mla_q : nullptr;
		case LoraTarget::AttnK:
			return lw.attn_k.valid() ? &lw.attn_k : nullptr;
		case LoraTarget::AttnV:
			return lw.attn_v.valid() ? &lw.attn_v : nullptr;
		case LoraTarget::AttnO:
			return lw.attn_output.valid() ? &lw.attn_output : nullptr;
		case LoraTarget::AttnQkv:
			if (lw.attn_qkv_full.valid())
				return &lw.attn_qkv_full;
			return lw.attn_qkv.valid() ? &lw.attn_qkv : nullptr;
		case LoraTarget::AttnGate:
			return lw.attn_gate.valid() ? &lw.attn_gate : nullptr;
		case LoraTarget::AttnQA:
			return lw.mla_q_a.valid() ? &lw.mla_q_a : nullptr;
		case LoraTarget::AttnQB:
			return lw.mla_q_b.valid() ? &lw.mla_q_b : nullptr;
		case LoraTarget::AttnKvAMqa:
			return lw.mla_kv_a.valid() ? &lw.mla_kv_a : nullptr;
		case LoraTarget::FfnGate:
			return lw.ffn_gate.valid() ? &lw.ffn_gate : nullptr;
		case LoraTarget::FfnUp:
			return lw.ffn_up.valid() ? &lw.ffn_up : nullptr;
		case LoraTarget::FfnDown:
			return lw.ffn_down.valid() ? &lw.ffn_down : nullptr;
		case LoraTarget::FfnGateUp:
			return lw.ffn_gate_up.valid() ? &lw.ffn_gate_up : nullptr;
		case LoraTarget::SsmOut:
			return lw.ssm_out.valid() ? &lw.ssm_out : nullptr;
		case LoraTarget::AttnKvB:
		case LoraTarget::LmHead:
		case LoraTarget::Unknown:
			break;
		}
		return nullptr;
	}

	void rebuild_active_lora_map()
	{
		active_lora_by_key_.clear();
		max_active_lora_rank_ = 0u;
		for (const ActiveLoraBinding &b : active_lora_bindings_) {
			if (b.scale == 0.0f)
				continue;
			auto it = lora_adapters_.find(b.adapter_id);
			if (it == lora_adapters_.end())
				continue;
			for (const HipLoraTarget &lt : it->second.targets) {
				const float eff = lt.base_scale * b.scale;
				if (eff == 0.0f)
					continue;
				active_lora_by_key_[lt.base_key].push_back(
					ActiveHipLoraEntry{&lt, eff});
				if (lt.rank > max_active_lora_rank_)
					max_active_lora_rank_ = lt.rank;
			}
		}
	}

	bool has_active_lora_for_key(LoraSlotKey key) const
	{
		return key.valid() && active_lora_by_key_.find(key) != active_lora_by_key_.end();
	}

	bool has_active_lora_for_weight(const HipWeight *w) const
	{
		if (!w || active_lora_by_key_.empty())
			return false;
		auto kit = weight_lora_keys_.find(w);
		if (kit == weight_lora_keys_.end())
			return false;
		return active_lora_by_key_.find(kit->second) != active_lora_by_key_.end();
	}

	static size_t lora_tmp_bytes_for_rank(uint32_t rank, uint32_t n_tokens)
	{
		if (rank == 0u)
			return 0u;
		const uint32_t cap = std::min<uint32_t>(std::max<uint32_t>(128u, n_tokens), 65535u);
		return static_cast<size_t>(cap) * static_cast<size_t>(rank) * sizeof(float);
	}

	int ensure_lora_tmp_buf(size_t need_bytes) const
	{
		if (need_bytes == 0u)
			return 0;
		if (lora_tmp_dev_ && lora_tmp_bytes_ >= need_bytes)
			return 0;
		auto *self = const_cast<HipBackend *>(this);
		void *new_buf = self->alloc_dev(need_bytes);
		if (!new_buf)
			return -ENOMEM;
		self->invalidate_graphs();
		const int rc = sync_impl();
		if (rc != 0) {
			self->free_dev(new_buf);
			return rc;
		}
		self->free_dev(self->lora_tmp_dev_);
		self->lora_tmp_dev_ = new_buf;
		self->lora_tmp_bytes_ = need_bytes;
		return 0;
	}

	int ensure_lora_tmp_for_scratch() const
	{
		return ensure_lora_tmp_buf(
			lora_tmp_bytes_for_rank(max_active_lora_rank_, scratch_tokens_));
	}

	int apply_active_loras_for_weight(const void *x, uint32_t n_tokens, const HipWeight &w,
	                                  void *y) const
	{
		if (n_tokens == 0u || active_lora_by_key_.empty())
			return 0;
		auto kit = weight_lora_keys_.find(&w);
		if (kit == weight_lora_keys_.end())
			return 0;
		auto ait = active_lora_by_key_.find(kit->second);
		if (ait == active_lora_by_key_.end())
			return 0;

		for (const ActiveHipLoraEntry &entry : ait->second) {
			const HipLoraTarget &lt = *entry.target;
			if (!lt.a_dev || !lt.b_dev || lt.rank == 0u || lt.in_dim == 0u ||
			    lt.out_dim == 0u || entry.eff_scale == 0.0f)
				continue;
			const uint32_t chunk_max = std::min<uint32_t>(n_tokens, 65535u);
			const size_t need_bytes = static_cast<size_t>(chunk_max) *
			                          static_cast<size_t>(lt.rank) * sizeof(float);
			int rc = ensure_lora_tmp_buf(need_bytes);
			if (rc != 0)
				return rc;

			const uint32_t out_stride = w.R;
			for (uint32_t t0 = 0u; t0 < n_tokens; t0 += 65535u) {
				const uint32_t rows = std::min<uint32_t>(65535u, n_tokens - t0);
				const void *x_ptr =
					static_cast<const uint8_t *>(x) +
					static_cast<size_t>(t0) * lt.in_dim * sizeof(float);
				void *y_ptr = ptr_add_bytes(y, static_cast<size_t>(t0) *
				                                       out_stride * sizeof(float));
				const unsigned int gx_a = (lt.rank + 7u) >> 3;
				rc = launch(fn_lora_project_a_, gx_a, rows, 256u, 0u, x_ptr,
				            static_cast<const void *>(lt.a_dev), lora_tmp_dev_,
				            lt.in_dim, lt.rank, rows);
				if (rc != 0)
					return rc;
				const unsigned int gx_b = (lt.out_dim + 255u) >> 8;
				rc = launch(fn_lora_project_b_add_, gx_b, rows, 256u, 0u,
				            static_cast<const void *>(lora_tmp_dev_),
				            static_cast<const void *>(lt.b_dev), y_ptr, lt.rank,
				            lt.out_dim, out_stride, lt.out_offset, rows,
				            entry.eff_scale);
				if (rc != 0)
					return rc;
			}
		}
		return 0;
	}
	/* DeepSeek-family MLA (mla_ops.hip): rope, compressed-KV commit / gather, absorbed Split-K decode, flash prefill, routing */
	hipFunction_t fn_mla_rope_                 = nullptr;
	hipFunction_t fn_mla_kv_commit_            = nullptr;
	hipFunction_t fn_mla_gather_               = nullptr;
	hipFunction_t fn_mla_absorb_q_             = nullptr;
	hipFunction_t fn_mla_absorb_o_             = nullptr;
	hipFunction_t fn_mla_p1_                   = nullptr;
	hipFunction_t fn_mla_p2_                   = nullptr;
	hipFunction_t fn_mla_flash_                = nullptr;
	hipFunction_t fn_moe_router_noaux_         = nullptr;
	hipFunction_t fn_mla_swiglu_limit_         = nullptr;

	/* Model metadata & layer / expert slice */
	const ModelStore                 *active_store_ = nullptr;
	std::vector<uint8_t>              upload_scratch_;
	std::vector<std::vector<uint8_t>> plane_scratch_;
	ModelConfig cfg_;
	uint32_t    layer_start_           = 0u;
	uint32_t    layer_end_             = 0u;
	uint32_t    exp_start_             = 0u;
	uint32_t    exp_end_               = 0u;
	uint32_t    max_seq_len_           = 0u;
	uint32_t    max_slots_             = 0u;
	uint32_t    max_hc_low_rank_       = 0u;
	uint32_t    min_qsa_kpool_         = 0u;
	uint32_t    max_d_ff_              = 0u;
	uint32_t    max_d_ff_shared_       = 0u;
	uint32_t    h_nextn_tokens_        = 0u;
	uint32_t    last_hidden_tokens_    = 0u;
	uint32_t    mtp_h_tokens_          = 0u;
	size_t      mtp_h_cap_             = 0u;
	size_t      qsa_scores_max_blk_    = 0u;
	size_t      qsa_sel_max_blk_       = 0u;
	bool        experts_only_          = false;
	bool        has_embed_             = false;
	bool        has_head_              = false;
	bool        has_any_full_          = false;
	bool        has_any_linear_        = false;
	bool has_any_mamba2_ = false;
	bool has_any_shortconv_ = false;
	bool        has_any_gate_          = false;
	bool        has_any_moe_           = false;
	bool        has_any_shexp_         = false;
	bool        has_any_qsa_           = false;
	bool        has_any_ple_           = false;
	bool        has_any_mla_           = false;
	bool        lm_head_aliased_       = false;
	bool        rec_history_enabled_   = false;
	uint32_t    rec_history_max_slots_ = 0u;

	/* Lazy host-mmap PLE table view (single or sharded, pre-validated, NEVER uploaded to VRAM) */
	PleShardedTable                                ple_table_;
	std::vector<std::vector<std::vector<uint8_t>>> ple_table_shard_scratch_;
	float                                          ple_table_scale_ = 1.0f;
	std::vector<std::vector<int32_t>> ple_token_history_slots_;

	/* Gemma 4 stateless host-mmap token PLE (zero per_layer_token_embd / secondary token_embd VRAM) */
	bool has_gemma4_ple_ = false;
	TensorView gemma4_ple_tok_embd_;
	TensorView gemma4_ple_host_embed_;
	std::vector<TensorView> gemma4_ple_model_proj_layers_;
	std::vector<float> gemma4_ple_proj_norm_w_;
	mutable std::unordered_map<const TensorView *, const TensorView *> gemma4_ple_view_cache_;
	mutable std::deque<std::vector<uint8_t>> gemma4_ple_owned_blobs_;
	mutable std::deque<TensorView> gemma4_ple_owned_views_;
	uint32_t gemma4_ple_tokens_ = 0u;
	mutable bool gemma4_ple_pending_ = false;

	/* VRAM weights & states */
	HipWeight                    token_embd_;
	HipWeight                    lm_head_;
	std::vector<HipWeight> altup_proj_; /* p - 1 projections [d_model -> d_model] */
	std::vector<HipWeight> altup_unembd_proj_;
	void                        *output_norm_w_ = nullptr;
	void *output_norm_b_ = nullptr;
	void *position_embd_ = nullptr;   /* F32 [position_rows_][d_model] */
	void *token_type_embd_ = nullptr; /* F32 [type_rows_][d_model] */
	void *token_embd_norm_w_ = nullptr;
	void *token_embd_norm_b_ = nullptr;
	uint64_t position_rows_ = 0u;
	uint64_t type_rows_ = 0u;
	void *enc_gu_buf_ = nullptr;       /* fused gate_up activations [cap][2 * d_ff] */
	void *enc_type_ids_buf_ = nullptr; /* int32 token types [cap] */
	std::vector<int32_t> host_type_ids_;
	HipMhcWeights                hc_head_;
	std::vector<HipLayerWeights> layers_;
	std::vector<HipLayerState>   states_;
	HipMtpWeights                mtp_;
	HipLayerState                mtp_state_;

	/* Stage 2b.4 Paged KV pool, block tables, & Split-K FlashDecoding scratch */
	BackendStateCoordinator state_coord_;
	void                 *block_table_buf_     = nullptr;
	std::vector<uint32_t> host_block_table_;
	mutable bool          block_table_pending_ = false;
	void                 *splitk_o_buf_        = nullptr;
	void                 *splitk_ml_buf_       = nullptr;
	uint32_t              splitk_max_items_    = 0u;
	uint32_t              mla_splitk_cap_      = 1u; /* largest Split-K count the MLA decode scratch holds */

	/* Dynamic VRAM scratch buffers */
	uint32_t scratch_tokens_ = 0u;
	uint32_t scratch_d_ff_expert_ = 0u;

	size_t               logits_cap_        = 0u;
	size_t               wire_f16_cap_      = 0u;
	size_t               scope_res_cap_     = 0u;
	mutable bool         token_ids_pending_   = false;
	mutable bool type_ids_pending_ = false;
	mutable bool         batch_meta_pending_  = false;
	uint32_t             batch_meta_cached_n_ = 0u;
	uint32_t             host_batch_slots_[kMaxVerifyBatchItems]{};
	uint32_t             host_batch_positions_[kMaxVerifyBatchItems]{};
	uint32_t             host_batch_rope_positions_[kMaxVerifyBatchItems]{};
	void                *batch_slots_buf_     = nullptr;
	void                *batch_positions_buf_ = nullptr;
	void                *batch_rope_positions_buf_ = nullptr; /* MRoPE models: max(0, pos + mrope_delta) per item */
	std::vector<int32_t> host_token_ids_;
	std::vector<float>   host_ple_emb_;
	std::vector<float> host_gemma4_ple_;
	std::vector<int32_t> host_moe_ids_;
	std::vector<float>   host_moe_weights_;

	void *token_ids_buf_       = nullptr;
	void *hidden_buf_          = nullptr;
	void *x_norm_buf_          = nullptr;
	void *proj_buf_            = nullptr;
	void *h_nextn_buf_         = nullptr;
	void *fused_qkv_buf_ = nullptr;
	void *q_raw_buf_           = nullptr;
	void *q_buf_               = nullptr;
	void *gate_buf_            = nullptr;
	void *k_buf_               = nullptr;
	void *v_buf_               = nullptr;
	void *attn_out_buf_        = nullptr;
	/* Mamba-2 / ShortConv token scratch: in_proj rows, convolved rows, mixer output rows */
	void *hy_proj_buf_ = nullptr;
	void *hy_conv_buf_ = nullptr;
	void *hy_y_buf_ = nullptr;
	/* Latent MoE: x_latent [cap, L] and the expert accumulation [cap, L] */
	void *moe_lat_in_buf_ = nullptr;
	void *moe_lat_acc_buf_ = nullptr;
	void *lin_qkv_buf_         = nullptr;
	void *lin_qkv_conv_buf_    = nullptr;
	void *lin_z_buf_           = nullptr;
	void *lin_a_buf_           = nullptr;
	void *lin_b_buf_           = nullptr;
	void *lin_y_buf_           = nullptr;
	/* Stage 1B Chunked WY DeltaNet FP32 scratch, head-major [v_heads, cap, ...] (see prefill_kernels.h). */
	void *dn_q_norm_buf_       = nullptr;
	void *dn_k_norm_buf_       = nullptr;
	void *dn_w_buf_            = nullptr;
	void *dn_u_buf_            = nullptr;
	void *dn_g_cum_buf_        = nullptr;
	void *dn_y_raw_buf_        = nullptr;
	void *ffn_gate_buf_        = nullptr;
	void *ffn_up_buf_          = nullptr;
	void *moe_logits_buf_      = nullptr;
	void *moe_exp_ids_buf_     = nullptr;
	void *moe_exp_weights_buf_ = nullptr;
	void *moe_ones_weights_buf_ = nullptr;
	void *moe_scaled_x_buf_ = nullptr;
	void *moe_slot_out_buf_ = nullptr;
	void *moe_act_buf_         = nullptr;
	void *moe_expert_offsets_buf_ = nullptr; /* uint32 [n_local + 1] */
	void *moe_sorted_tok_idx_buf_ = nullptr; /* uint32 [cap * top_k] */
	void *moe_tok_slot_map_buf_   = nullptr; /* uint32 [cap * top_k] */
	void *moe_tile_map_buf_       = nullptr; /* MoeGroupTileDesc [moe_max_group_tiles(cap, ...)] */
	void *moe_tile_count_buf_     = nullptr; /* uint32 [1] */
	void *moe_sorted_x_buf_       = nullptr; /* float [cap * top_k, d_model]; also sorted_out */
	struct HipDeviceOnlySlab {
		void  *ptr                  = nullptr;
		size_t bytes                = 0u;
		bool   is_device_local_vram = false;
	};
	void             *moe_sorted_weights_buf_ = nullptr; /* float [cap * top_k] */
	HipDeviceOnlySlab moe_acc_i32_slab_{};               /* int32 [32, d_model] in device-local VRAM */
	HipDeviceOnlySlab moe_ovf_log_slab_{};               /* HipMoeOvfEntry [262144] in device-local VRAM */
	HipDeviceOnlySlab moe_ovf_count_slab_{};             /* uint32 [1] in device-local VRAM */
	/* A down kernel accumulated into the slabs above and the combine + reset pair has not both launched since: the
	 * slabs may hold stale sums, so the next L3 use zeroes the accumulator and the count first. */
	mutable bool      moe_l3_acc_dirty_ = false;
	uint32_t moe_group_n_local_   = 0u;      /* n_local the grouped scratch was sized for */
	MatmulPath matmul_path_       = MatmulPath::Auto;
	void *shexp_gate_buf_      = nullptr;
	void *shexp_up_buf_        = nullptr;
	void *shexp_out_buf_       = nullptr;
	void *mhc_xn_buf_          = nullptr;
	void *mhc_lo_buf_          = nullptr;
	void *mhc_fused_buf_       = nullptr;
	void *mhc_inject_buf_      = nullptr;
	void *mhc_gate_buf_        = nullptr;
	void *qsa_q_buf_           = nullptr;
	void *qsa_k_buf_           = nullptr;
	void *qsa_scores_buf_      = nullptr;
	void *qsa_sel_blocks_buf_  = nullptr;
	void *qsa_sel_counts_buf_  = nullptr;
	void *ple_emb_buf_         = nullptr;
	void *ple_key_buf_         = nullptr;
	void *ple_val_buf_         = nullptr;
	void *ple_gated_buf_       = nullptr;
	void *ple_conv_out_buf_    = nullptr;
	void *gemma4_ple_buf_ = nullptr;
	void *gemma4_ple_gate_buf_ = nullptr;
	/* Gemma 3n token scratch: router logits [n][p], AltUp prediction [n][p * d], and four [n][d] rows */
	void *g3n_logits_buf_ = nullptr;
	void *g3n_pred_buf_ = nullptr;
	void *g3n_active_buf_ = nullptr;
	void *g3n_attn_buf_ = nullptr;
	void *g3n_tmp_buf_ = nullptr;
	void *g3n_laurel_mid_buf_ = nullptr; /* [n][laurel_rank] */
	void *g3n_laurel_buf_ = nullptr;
	void *parallel_dense_buf_ = nullptr;
	void *par_norm_buf_ = nullptr;
	void *mtp_e_buf_           = nullptr;
	void *mtp_h_buf_           = nullptr;
	void *mtp_h_norm_buf_      = nullptr;
	void *mtp_eh_buf_          = nullptr;
	void *mtp_hidden_buf_      = nullptr;
	void *logits_buf_          = nullptr;
	void *wire_f16_buf_        = nullptr;
	void *scope_res_buf_       = nullptr;
	static constexpr uint32_t kHeadScreenHotBlocks = 16u;
	static constexpr uint32_t kHeadScreenMinVocab  = 65536u;
	void *hs_codes4_buf_       = nullptr;
	void *hs_scales4_buf_      = nullptr;
	void *hs_enorm4_buf_       = nullptr;
	void *hs_codes2_buf_       = nullptr;
	void *hs_scales2_buf_      = nullptr;
	void *hs_enorm6_buf_       = nullptr;
	void *hs_bmax_buf_         = nullptr;
	void *hs_bub4_buf_         = nullptr;
	void *hs_hot_flags_buf_    = nullptr;
	void *hs_surv_flags_buf_   = nullptr;
	void *hs_hot_ids_buf_      = nullptr;
	void *hs_hot_cnt_buf_      = nullptr;
	void *hs_hot_logits_buf_   = nullptr;
	void *hs_compact_out_buf_  = nullptr;
	uint32_t hs_scratch_tokens_ = 0u;
	uint32_t hs_scratch_blocks_ = 0u;
	uint32_t hs_scratch_hot_    = 0u;

	/*
	 * DFlash2 drafter (slot 0, solo speculative decoding): the resident drafter, the active tap layers, the tap
	 * staging of the last captured slot-0 forward and the context the rings hold, in absolute positions.
	 */
	HipDflash2            d2_;
	HipEagle3             e3_;
	std::vector<uint32_t> d2_tap_layers_;           /* empty = capture off */
	bool                  d2_tap_mixed_live_  = false; /* run_layer_loop is executing a tapped mHC layer */
	uint32_t              d2_tap_run_layer_   = 0u;    /* the layer it is executing */
	void                 *d2_stage_buf_       = nullptr; /* float [rows, n_taps * d_model] */
	size_t                d2_stage_cap_bytes_ = 0u;
	uint32_t              d2_stage_rows_      = 0u;  /* rows of the last tapped call a commit may still promote */
	uint32_t              d2_stage_pos_       = 0u;  /* absolute position of staged row 0 */
	uint64_t              d2_ring_lo_         = 0u;  /* oldest position still valid in the rings */
	uint64_t              d2_next_pos_        = 0u;  /* the rings hold [d2_ring_lo_, d2_next_pos_) */

	void clear_head_screen_weights()
	{
		head_screen_ready_ = false;
		free_dev(hs_codes4_buf_);
		free_dev(hs_scales4_buf_);
		free_dev(hs_enorm4_buf_);
		free_dev(hs_codes2_buf_);
		free_dev(hs_scales2_buf_);
		free_dev(hs_enorm6_buf_);
	}

	void clear_head_screen_scratch()
	{
		free_dev(hs_bmax_buf_);
		free_dev(hs_bub4_buf_);
		free_dev(hs_hot_flags_buf_);
		free_dev(hs_surv_flags_buf_);
		free_dev(hs_hot_ids_buf_);
		free_dev(hs_hot_cnt_buf_);
		free_dev(hs_hot_logits_buf_);
		free_dev(hs_compact_out_buf_);
		hs_scratch_tokens_ = 0u;
		hs_scratch_blocks_ = 0u;
		hs_scratch_hot_    = 0u;
	}

	int ensure_head_screen_scratch(uint32_t out_tokens, uint32_t B, uint32_t H)
	{
		if (hs_bmax_buf_ != nullptr &&
		    out_tokens <= hs_scratch_tokens_ &&
		    B == hs_scratch_blocks_ &&
		    H == hs_scratch_hot_)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;
		clear_head_screen_scratch();

		const size_t mb   = static_cast<size_t>(out_tokens) * static_cast<size_t>(B);
		const size_t mh   = static_cast<size_t>(out_tokens) * static_cast<size_t>(H);
		hs_bmax_buf_       = alloc_dev(mb * sizeof(float));
		hs_bub4_buf_       = alloc_dev(mb * sizeof(float));
		hs_hot_flags_buf_  = alloc_dev(mb * sizeof(uint8_t));
		hs_surv_flags_buf_ = alloc_dev(mb * sizeof(uint8_t));
		hs_hot_ids_buf_    = alloc_dev(mh * sizeof(uint32_t));
		hs_hot_cnt_buf_    = alloc_dev(static_cast<size_t>(out_tokens) * sizeof(uint32_t));
		hs_hot_logits_buf_ = alloc_dev(mh * 128u * sizeof(float));
		hs_compact_out_buf_ = alloc_dev(static_cast<size_t>(out_tokens) * sizeof(CompactLogitRow));
		if (!hs_bmax_buf_ || !hs_bub4_buf_ || !hs_hot_flags_buf_ || !hs_surv_flags_buf_ ||
		    !hs_hot_ids_buf_ || !hs_hot_cnt_buf_ || !hs_hot_logits_buf_ || !hs_compact_out_buf_) {
			clear_head_screen_scratch();
			return -ENOMEM;
		}
		hs_scratch_tokens_ = out_tokens;
		hs_scratch_blocks_ = B;
		hs_scratch_hot_    = H;
		return 0;
	}

	/*
	 * load_model only records whether this backend should carry a HeadScreen index and where its LM head lives;
	 * prepare_head_screen() builds it after the engine has placed every required allocation, so the optional index
	 * only takes VRAM that is left over.
	 */
	void stage_head_screen(const ModelWeightManifest &manifest, const ModelStore &store)
	{
		clear_head_screen_weights();
		hs_store_ = nullptr;
		if (head_screen_mode_ == HeadScreenMode::Off || experts_only_ || !has_head_ || !lm_head_.valid())
			return;
		/* MTP-only drafter backend: it never runs the full-vocab final_norm_and_lm_head_topk. */
		if (layers_.empty() && mtp_.loaded)
			return;
		if (cfg_.vocab_size == 0u || (cfg_.d_model % kHeadScreenGroupSize) != 0u)
			return;
		if (head_screen_mode_ == HeadScreenMode::Auto && cfg_.vocab_size < kHeadScreenMinVocab)
			return;
		if (!quant_registry_.supports_matmul_blocks(lm_head_.format))
			return;

		const TensorView *head_tv = (manifest.tied_lm_head && manifest.token_embd)
					    ? manifest.token_embd
					    : manifest.lm_head;
		if (!head_tv)
			return;
		hs_head_tv_ = *head_tv;
		hs_store_   = &store;
	}

	void prepare_head_screen(uint64_t reserve_bytes) override
	{
		const ModelStore *store = hs_store_;
		hs_store_               = nullptr;
		if (!store || head_screen_ready_ || head_screen_mode_ == HeadScreenMode::Off)
			return;

		const size_t V = static_cast<size_t>(cfg_.vocab_size);
		const size_t K = static_cast<size_t>(cfg_.d_model);
		const size_t est_bytes =
			(K / 8u) * V * sizeof(uint32_t) +
			(K / 128u) * V * sizeof(uint16_t) +
			V * sizeof(float) +
			(K / 16u) * V * sizeof(uint32_t) +
			(K / 128u) * V * sizeof(uint16_t) +
			V * sizeof(float);

		/* Leave the engine's lazily allocated scratch (reserve_bytes) plus slack free; without a free-memory query
		 * only an explicit --head-screen on builds it. */
		size_t free_b = 0u, total_b = 0u;
		const bool have_info = hip_ && hip_->hipMemGetInfo &&
				       hip_->hipMemGetInfo(&free_b, &total_b) == kHipSuccess && total_b > 0u;
		if (!have_info && head_screen_mode_ != HeadScreenMode::On)
			return;
		if (have_info) {
			const size_t slack = std::min<size_t>(total_b / 4u, 2048ull << 20);
			if (free_b < est_bytes + reserve_bytes + slack) {
				std::fprintf(stderr,
					     "HipBackend: skipping HeadScreen index (%zu MiB) due to VRAM headroom (%zu MiB free)\n",
					     est_bytes >> 20, free_b >> 20);
				return;
			}
		}

		active_store_ = store;
		WeightBundle head_wb{};
		int rc = materialize_weight_bundle(hs_head_tv_, head_wb);
		active_store_ = nullptr;
		if (rc != 0) {
			plane_scratch_.clear();
			return;
		}

		HeadScreenData hs;
		rc = build_head_screen(head_wb, cfg_.vocab_size, cfg_.d_model, hs);
		plane_scratch_.clear();
		plane_scratch_.shrink_to_fit();
		if (rc != 0) {
			std::fprintf(stderr, "HipBackend: HeadScreen build failed (rc=%d); using dense lm_head\n", rc);
			return;
		}

		auto upload_hs = [&](const auto &vec, void *&dst) -> bool {
			const size_t nb = vec.size() * sizeof(vec[0]);
			return upload_raw_dev_rc(vec.data(), nb, dst) == 0;
		};
		if (!upload_hs(hs.codes4, hs_codes4_buf_) ||
		    !upload_hs(hs.scales4, hs_scales4_buf_) ||
		    !upload_hs(hs.enorm4, hs_enorm4_buf_) ||
		    !upload_hs(hs.codes2, hs_codes2_buf_) ||
		    !upload_hs(hs.scales2, hs_scales2_buf_) ||
		    !upload_hs(hs.enorm6, hs_enorm6_buf_)) {
			clear_head_screen_weights();
			std::fprintf(stderr, "HipBackend: HeadScreen VRAM upload failed; using dense lm_head\n");
			return;
		}
		head_screen_ready_ = true;
	}
	void *scope_steer_buf_     = nullptr;
	size_t scope_steer_cap_    = 0u;
	mutable std::vector<float> host_steer_buf_;
	mutable bool steer_pending_ = false;

	/* DeepSeek-family MLA scratch (see ensure_scratch): projections, absorbed decode, decompressed prefill chunk */
	/* Generalized RoPE inverse-frequency tables (float [rotary_dim / 2]); the local table serves SWA layers, the QSA
	 * table is the plain-theta table of the indexer rotary slice. */
	void    *d_rope_inv_freq_       = nullptr;
	void    *d_rope_inv_freq_local_ = nullptr;
	void    *d_qsa_rope_inv_freq_   = nullptr;

	/* Multimodal state: per-slot scalar decode RoPE offset, the 3D MRoPE axis table, and the transient per-chunk
	 * coordinates / DeepStack residuals (device-resident, cleared on every exit of run_layer_range_slot). */
	struct DeepStackDev {
		void    *rows     = nullptr; /* uint32 [n_rows] */
		void    *emb      = nullptr; /* float [n_rows, d_model] */
		uint32_t n_rows   = 0u;
		uint32_t n_tokens = 0u;
	};
	std::vector<int32_t>                         slot_mrope_delta_;
	void                                        *mrope_axis_lut_buf_  = nullptr; /* uint8 [rotary_dim / 2] */
	void                                        *mrope_pos_buf_       = nullptr; /* int32 [n_tokens, 3] */
	size_t                                       mrope_pos_cap_       = 0u;
	void *bidir_max_k_buf_ = nullptr; /* uint32 [n_tokens] */
	size_t bidir_max_k_cap_ = 0u;
	void                                        *mm_rows_buf_         = nullptr;
	size_t                                       mm_rows_cap_         = 0u;
	void                                        *mm_emb_buf_          = nullptr;
	size_t                                       mm_emb_cap_          = 0u;
	uint32_t                                     pending_mrope_tokens_ = 0u;
	uint32_t pending_bidir_tokens_ = 0u;
	std::unordered_map<uint32_t, DeepStackDev>   pending_deepstack_;
	float    rope_mscale_           = 1.0f;
	void    *mla_inv_freq_buf_ = nullptr; /* float [rope_dim / 2]: YaRN-aware RoPE pair frequencies (weights-level) */
	void    *mla_q_buf_        = nullptr; /* float [cap, n_heads * qk_head_dim] */
	void    *mla_qa_buf_       = nullptr; /* float [cap, q_lora_rank]: q_a output */
	void    *mla_qan_buf_      = nullptr; /* float [cap, q_lora_rank]: q_a_norm output */
	void    *mla_kv_raw_buf_   = nullptr; /* float [cap, kv_lora_rank + rope]: kv_a output */
	void    *mla_attn_buf_     = nullptr; /* float [cap, n_heads * v_head_dim]: attention output / flash O accumulator */
	void    *mla_qabs_buf_     = nullptr; /* float [mla_abs_items(), n_heads, kv_lora_rank]: absorbed queries */
	void    *mla_olat_buf_     = nullptr; /* float [mla_abs_items(), n_heads, kv_lora_rank]: latent attention outputs */
	void    *mla_ckv_buf_      = nullptr; /* float [mla_chunk_keys_, kv_lora_rank]: gathered c_kv of one key chunk */
	void    *mla_kpe_buf_      = nullptr; /* float [mla_chunk_keys_, max(rope, 1)]: gathered k_pe */
	void    *mla_kvb_buf_      = nullptr; /* float [mla_chunk_keys_, n_heads * (nope + v)]: decompressed k_nope | v */
	void    *mla_ml_buf_       = nullptr; /* float [cap, n_heads, 2]: flash running (m, l) */
	uint32_t mla_chunk_keys_   = 0u;      /* keys per decompressed prefill chunk the scratch holds */

	/* GLM-5.3-Flash (ArchKind::Glm5Next) scratch (see ensure_scratch): generalized mHC, KDA, DSA indexer, clamped-SwiGLU experts */
	void    *glm5_hc_dots_buf_   = nullptr; /* float [cap, (2 + hc) * hc]: fn . x of every mix projection row */
	void    *glm5_hc_sumsq_buf_  = nullptr; /* float [cap]: sum of squares of the flat stream state */
	void    *kda_raw_buf_        = nullptr; /* float [3, kda_rows_, width]: raw q | k | v projections */
	void    *kda_conv_buf_       = nullptr; /* float [3, kda_rows_, width]: convolved q | k | v */
	void    *kda_f_buf_          = nullptr; /* float [kda_rows_, width]: f projection, then the per-channel log-decay */
	void    *kda_g_buf_          = nullptr; /* float [kda_rows_, width]: output gate projection */
	void    *kda_b_buf_          = nullptr; /* float [kda_rows_, num_heads]: beta projection, then sigmoid */
	void    *kda_low_buf_        = nullptr; /* float [kda_rows_, head_dim]: rank of the f / g projections */
	void    *kda_y_buf_          = nullptr; /* float [kda_rows_, width]: recurrence output */
	void    *kda_w_buf_          = nullptr; /* float [num_heads, kda_rows_, head_dim]: chunked WY scratch */
	void    *kda_u_buf_          = nullptr;
	void    *kda_qd_buf_         = nullptr;
	void    *kda_kd_buf_         = nullptr;
	void    *kda_aq_buf_         = nullptr; /* float [num_heads, kda_rows_, 32] */
	void    *kda_gl_buf_         = nullptr; /* float [num_heads, ceil(kda_rows_ / 32), head_dim] */
	uint32_t kda_rows_           = 0u;      /* tokens one KDA scratch pass holds */
	void    *dsa_ik_buf_         = nullptr; /* float [cap, indexer head_dim]: raw indexer keys */
	void    *dsa_ig_buf_         = nullptr; /* float [cap, indexer head_dim]: key-pool gates */
	void    *dsa_iw_buf_         = nullptr; /* float [cap, indexer heads]: per-head score weights */
	void    *dsa_iq_buf_         = nullptr; /* float [kGlm5SparseItems, indexer heads * head_dim]: indexer queries */
	void    *dsa_scores_buf_     = nullptr; /* float [kGlm5SparseItems, dsa_scores_max_blk_]: block scores */
	void    *dsa_sel_buf_        = nullptr; /* uint32 [kGlm5SparseItems, topk / kpool]: selected blocks */
	void    *dsa_cnt_buf_        = nullptr; /* uint32 [kGlm5SparseItems]: selected block counts */
	size_t   dsa_scores_max_blk_ = 0u;
	void    *moe_lim_x_buf_      = nullptr; /* float [cap, d_model]: rows routed to one expert, then its down projection */
	void    *moe_lim_g_buf_      = nullptr; /* float [cap, d_ff_expert]: gate (then the clamped activation) */
	void    *moe_lim_u_buf_      = nullptr; /* float [cap, d_ff_expert]: up */
	void    *moe_lim_rows_buf_   = nullptr; /* uint32 [cap * top_k]: tokens of each active expert, expert after expert */
	void    *moe_lim_w_buf_      = nullptr; /* float [cap * top_k]: their routing weights */
	mutable std::vector<int32_t>  host_lim_ids_;
	mutable std::vector<float>    host_lim_wts_;
	mutable std::vector<uint32_t> host_lim_rows_;
	mutable std::vector<float>    host_lim_row_wts_;
	mutable std::vector<uint32_t> host_lim_offsets_;

	/* Slot-cached routed experts (ExpertSlice::cache_slots, see HipLayerWeights::moe_cached) */
	ExpertSlice moe_slice_{};
	bool uploading_mtp_layer_ = false; /* the MTP layer is never slot-cached */
	const ModelStore *cached_store_ =
		nullptr; /* streams experts and serves CPU-cold picks; outlives the backend's weights */
	mutable MoeExpertCache moe_cache_;
	mutable MoeWavePlan moe_wave_plan_;
	void *moe_wave_tmp_buf_ =
		nullptr; /* float [scratch cap, d_model]: later waves and the CPU-cold result */
	uint64_t moe_cache_vram_bytes_ = 0u;
	mutable std::vector<int32_t> moe_host_ids_;
	mutable std::vector<float> moe_host_weights_;
	mutable std::vector<float> moe_cpu_x_;
	mutable std::vector<float> moe_cpu_out_;
	mutable std::vector<float> moe_cpu_act_scratch_;
	mutable std::vector<float> moe_bias_f32_;
	mutable std::vector<uint8_t> moe_bias_scratch_;
	mutable std::vector<std::vector<uint8_t>>
		moe_slice_scratch_; /* source of in-flight slot uploads */
	mutable std::vector<std::vector<uint8_t>>
		moe_cold_plane_scratch_; /* host-only: CPU-cold evaluation */

	/* GLM-5.3-Flash kernels (glm5_ops.hip) */
	hipFunction_t fn_glm5_hc_mix_dot_  = nullptr;
	hipFunction_t fn_glm5_hc_pre_      = nullptr;
	hipFunction_t fn_glm5_hc_post_     = nullptr;
	hipFunction_t fn_kda_decay_gate_   = nullptr;
	hipFunction_t fn_kda_conv_silu_    = nullptr;
	hipFunction_t fn_kda_decode_step_  = nullptr;
	hipFunction_t fn_kda_wy_prep_      = nullptr;
	hipFunction_t fn_kda_wy_state_     = nullptr;
	hipFunction_t fn_kda_o_norm_gate_  = nullptr;
	hipFunction_t fn_dsa_k_commit_     = nullptr;
	hipFunction_t fn_dsa_kpool_        = nullptr;
	hipFunction_t fn_dsa_score_        = nullptr;
	hipFunction_t fn_dsa_topk_         = nullptr;
	hipFunction_t fn_mla_sparse_p1_    = nullptr;
	hipFunction_t fn_mla_sparse_p2_    = nullptr;
	hipFunction_t fn_glm5_moe_gather_  = nullptr;
	hipFunction_t fn_glm5_moe_scatter_ = nullptr;
	hipFunction_t fn_glm5_swiglu_fused_ = nullptr;
	bool          has_any_kda_         = false;
	bool          has_any_dsa_         = false;

	/* ------------------------------------------------------------------ */
	/* Cinder Scope capture helpers                                       */
	/* ------------------------------------------------------------------ */

	static constexpr uint32_t kHipScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	static bool layer_uses_mhc(const HipLayerWeights &lw)
	{
		return lw.hc_attn.valid || lw.glm5_hc_attn.valid;
	}

	static bool plan_wants_lens_for_layer(const scope::ScopePlan &plan, uint32_t layer)
	{
		if ((plan.flags & scope::kScopeCaptureLens) == 0u || plan.lens_layers.empty())
			return false;
		auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), layer);
		return it != plan.lens_layers.end() && *it == layer;
	}

	bool scope_capture_for_step(uint32_t n_tokens, bool batched) const
	{
		if (n_tokens == 0u)
			return false;
		if (!batched) {
			return scope_plan_ != nullptr && scope_capture_ != nullptr &&
			       (scope_plan_->flags & kHipScopeCaptureMask) != 0u;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & kHipScopeCaptureMask) != 0u)
				return true;
		}
		return false;
	}

	bool scope_has_intervention_for_step(uint32_t n_tokens, bool batched) const
	{
		if (n_tokens == 0u)
			return false;
		if (!batched)
			return scope_plan_ != nullptr && scope_plan_->has_intervention();
		const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_plans_[i]->has_intervention())
				return true;
		}
		return false;
	}

	bool scope_active_for_step(uint32_t n_tokens, bool batched) const
	{
		return scope_capture_for_step(n_tokens, batched) ||
		       scope_has_intervention_for_step(n_tokens, batched);
	}

	bool scope_disable_lookup_slot() const
	{
		return scope_plan_ != nullptr && scope_plan_->disable_lookup;
	}

	bool scope_disable_lookup_item(uint32_t item_idx) const
	{
		return item_idx < scope_batch_plans_.size() &&
		       scope_batch_plans_[item_idx] != nullptr &&
		       scope_batch_plans_[item_idx]->disable_lookup;
	}

	int scope_apply_steering_positions(uint32_t layer,
					   uint32_t pos_base,
					   const uint32_t *batch_positions,
					   uint32_t n_tokens,
					   bool batched)
	{
		if (n_tokens == 0u || layer >= cfg_.n_layers || !hidden_buf_)
			return 0;
		const uint32_t d    = cfg_.d_model;
		const uint32_t mult = std::max<uint32_t>(1u, cfg_.hc_mult);
		if (d == 0u)
			return 0;

		struct SteerLaunch {
			uint32_t token_row;
			size_t   remove_off_floats;
			size_t   add_off_floats;
			uint32_t n_remove;
			uint32_t has_add;
		};
		std::vector<SteerLaunch> launches;
		std::vector<float>       staged;

		auto pack_op = [&](const scope::SteerOp &op,
				   size_t &remove_off,
				   uint32_t &n_remove,
				   size_t &add_off,
				   uint32_t &has_add) {
			remove_off = staged.size();
			n_remove   = 0u;
			for (const auto &u : op.remove_basis) {
				if (u.size() != d)
					continue;
				staged.insert(staged.end(), u.begin(), u.end());
				n_remove++;
			}
			add_off = staged.size();
			has_add = (op.add_vec.size() == d) ? 1u : 0u;
			if (has_add != 0u)
				staged.insert(staged.end(), op.add_vec.begin(), op.add_vec.end());
			return n_remove > 0u || has_add != 0u;
		};

		if (!batched) {
			if (!scope_plan_ || scope_plan_->steer_ops.empty())
				return 0;
			for (const auto &op : scope_plan_->steer_ops) {
				if (op.layer != layer)
					continue;
				std::vector<uint32_t> matched_tokens;
				for (uint32_t t = 0u; t < n_tokens; t++) {
					const int64_t seq_pos = static_cast<int64_t>(pos_base) + static_cast<int64_t>(t);
					if (op.only_at_pos < 0 || op.only_at_pos == seq_pos)
						matched_tokens.push_back(t);
				}
				if (matched_tokens.empty())
					continue;
				size_t remove_off = 0u, add_off = 0u;
				uint32_t n_remove = 0u, has_add = 0u;
				if (!pack_op(op, remove_off, n_remove, add_off, has_add))
					continue;
				for (uint32_t t : matched_tokens)
					launches.push_back(SteerLaunch{t, remove_off, add_off, n_remove, has_add});
			}
		} else {
			if (!batch_positions)
				return 0;
			const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
			for (size_t i = 0u; i < n; i++) {
				const scope::ScopePlan *plan = scope_batch_plans_[i];
				if (!plan || plan->steer_ops.empty())
					continue;
				const int64_t seq_pos = static_cast<int64_t>(batch_positions[i]);
				for (const auto &op : plan->steer_ops) {
					if (op.layer != layer)
						continue;
					if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
						continue;
					size_t remove_off = 0u, add_off = 0u;
					uint32_t n_remove = 0u, has_add = 0u;
					if (!pack_op(op, remove_off, n_remove, add_off, has_add))
						continue;
					launches.push_back(SteerLaunch{
						static_cast<uint32_t>(i), remove_off, add_off, n_remove, has_add});
				}
			}
		}

		if (launches.empty())
			return 0;

		if (steer_pending_) {
			int rc = sync_impl();
			if (rc != 0)
				return rc;
		}
		host_steer_buf_ = std::move(staged);
		const size_t bytes = host_steer_buf_.size() * sizeof(float);
		int rc = ensure_scope_steer_buf(bytes);
		if (rc != 0)
			return rc;
		rc = memcpy_async(scope_steer_buf_, host_steer_buf_.data(), bytes, kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
		steer_pending_ = true;

		for (const auto &item : launches) {
			const uint32_t row_off =
				(cfg_.has_altup() && mult == 1u)
					? (item.token_row * cfg_.residual_streams())
					: item.token_row;
			const float *rb_ptr = (item.n_remove > 0u)
						      ? static_cast<const float *>(ptr_add_bytes(
							    scope_steer_buf_, item.remove_off_floats * sizeof(float)))
						      : static_cast<const float *>(dummy_buf_);
			const float *av_ptr = (item.has_add != 0u)
						      ? static_cast<const float *>(ptr_add_bytes(
							    scope_steer_buf_, item.add_off_floats * sizeof(float)))
						      : static_cast<const float *>(dummy_buf_);
			rc = launch(fn_scope_steer_, mult, 1u, 256u, 0u, hidden_buf_, rb_ptr,
			            av_ptr, d, mult, item.n_remove, item.has_add, row_off);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int scope_apply_steering(uint32_t layer,
				 uint32_t pos_base,
				 const BatchItem *items,
				 uint32_t n_tokens,
				 bool batched)
	{
		if (!batched)
			return scope_apply_steering_positions(layer, pos_base, nullptr, n_tokens, false);
		if (!items || n_tokens == 0u)
			return 0;
		uint32_t stack_pos[kMaxBatchSlots];
		if (n_tokens <= kMaxBatchSlots) {
			for (uint32_t i = 0u; i < n_tokens; i++)
				stack_pos[i] = items[i].pos;
			return scope_apply_steering_positions(layer, 0u, stack_pos, n_tokens, true);
		}
		std::vector<uint32_t> vec_pos(n_tokens);
		for (uint32_t i = 0u; i < n_tokens; i++)
			vec_pos[i] = items[i].pos;
		return scope_apply_steering_positions(layer, 0u, vec_pos.data(), n_tokens, true);
	}

	bool scope_wants_writes(uint32_t n_tokens, bool batched) const
	{
		if (!batched)
			return scope_plan_ && scope_capture_ && (scope_plan_->flags & scope::kScopeCaptureWrites) != 0u;
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & scope::kScopeCaptureWrites) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_routing(uint32_t n_tokens, bool batched) const
	{
		if (!cfg_.is_moe() || cfg_.n_experts_used == 0u)
			return false;
		if (!batched)
			return scope_plan_ && scope_capture_ && (scope_plan_->flags & scope::kScopeCaptureRouting) != 0u;
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    (scope_batch_plans_[i]->flags & scope::kScopeCaptureRouting) != 0u)
				return true;
		}
		return false;
	}

	bool scope_wants_lens_for_layer(uint32_t layer, uint32_t n_tokens, bool batched) const
	{
		if (!batched)
			return scope_plan_ && scope_capture_ && plan_wants_lens_for_layer(*scope_plan_, layer);
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i] &&
			    plan_wants_lens_for_layer(*scope_batch_plans_[i], layer))
				return true;
		}
		return false;
	}

	void scope_prepare_capture(const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const
	{
		const uint32_t L = cfg_.n_layers;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u) {
			const uint32_t wk = std::max<uint32_t>(1u, cfg_.hc_mult);
			cap.write_k = wk;
			if (cap.writes.size() != static_cast<size_t>(L) * wk)
				cap.writes.assign(static_cast<size_t>(L) * wk, 0.0f);
			if (cap.shares.size() != L)
				cap.shares.assign(L, 0.0f);
			if (cfg_.has_mhc()) {
				cap.read_k = cfg_.hc_mult;
				if (cap.reads.size() != static_cast<size_t>(L) * cfg_.hc_mult)
					cap.reads.assign(static_cast<size_t>(L) * cfg_.hc_mult, 0.0f);
			} else {
				cap.read_k = 0u;
				cap.reads.clear();
			}
		}
		if ((plan.flags & scope::kScopeCaptureRouting) != 0u && cfg_.is_moe() && cfg_.n_experts_used > 0u) {
			const uint32_t l_moe = cfg_.moe_layer_count(L);
			const uint32_t k     = cfg_.n_experts_used;
			cap.n_moe_layers     = l_moe;
			cap.expert_k         = k;
			const size_t tot     = static_cast<size_t>(l_moe) * k;
			if (cap.expert_ids.size() != tot)
				cap.expert_ids.assign(tot, 0u);
			if (cap.expert_shares.size() != tot)
				cap.expert_shares.assign(tot, 0u);
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			const size_t n_lens = plan.lens_layers.size();
			const size_t rdim   = cfg_.residual_dim();
			if (cap.lens_hidden.size() != n_lens * rdim)
				cap.lens_hidden.assign(n_lens * rdim, 0.0f);
			if (cap.lens_captured.size() != n_lens)
				cap.lens_captured.assign(n_lens, 0u);
		}
	}

	void scope_prepare_step(uint32_t n_tokens, bool batched) const
	{
		if (!batched) {
			if (scope_plan_ && scope_capture_)
				scope_prepare_capture(*scope_plan_, *scope_capture_);
			return;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i])
				scope_prepare_capture(*scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	int read_back_scope_hidden(uint32_t n_tokens, bool batched, std::vector<float> &out) const
	{
		const size_t res_dim = cfg_.residual_dim();
		const size_t row0    = batched ? 0u : static_cast<size_t>(n_tokens - 1u);
		const size_t n_rows  = batched ? static_cast<size_t>(n_tokens) : 1u;
		const size_t elems   = n_rows * res_dim;
		out.resize(elems);
		int rc = memcpy_async(out.data(),
				      ptr_add_bytes(hidden_buf_, row0 * res_dim * sizeof(float)),
				      elems * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
		return sync_impl();
	}

	int read_back_mhc_reads(const HipLayerWeights &lw,
				uint32_t n_tokens,
				bool batched,
				std::vector<float> &out_reads) const
	{
		const uint32_t mult   = cfg_.hc_mult;
		const uint32_t d      = cfg_.d_model;
		const size_t   row0   = batched ? 0u : static_cast<size_t>(n_tokens - 1u);
		const size_t   n_rows = batched ? static_cast<size_t>(n_tokens) : 1u;
		out_reads.assign(n_rows * mult, 0.0f);
		if (mult == 0u || d == 0u)
			return 0;

		if (lw.glm5_hc_attn.valid) {
			const size_t rows = (2u + static_cast<size_t>(mult)) * mult;
			const size_t flat = static_cast<size_t>(mult) * d;
			std::vector<float> dots(n_rows * rows);
			std::vector<float> sumsq(n_rows);
			std::vector<float> base(mult);
			float scale0 = 0.0f;
			int rc = memcpy_async(dots.data(),
					      ptr_add_bytes(glm5_hc_dots_buf_, row0 * rows * sizeof(float)),
					      dots.size() * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc == 0)
				rc = memcpy_async(sumsq.data(),
						  ptr_add_bytes(glm5_hc_sumsq_buf_, row0 * sizeof(float)),
						  sumsq.size() * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc == 0)
				rc = memcpy_async(base.data(), lw.glm5_hc_attn.base,
						  base.size() * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc == 0)
				rc = memcpy_async(&scale0, lw.glm5_hc_attn.scale,
						  sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync_impl();
				return rc;
			}
			rc = sync_impl();
			if (rc != 0)
				return rc;

			for (size_t t = 0u; t < n_rows; t++) {
				const float inv_rms = 1.0f / std::sqrt(sumsq[t] / static_cast<float>(flat) + cfg_.rms_eps);
				const float *drow = dots.data() + t * rows;
				float sum = 0.0f;
				float *rd = out_reads.data() + t * mult;
				for (uint32_t c = 0u; c < mult; c++) {
					const float z   = drow[c] * inv_rms * scale0 + base[c];
					const float pre = (1.0f / (1.0f + std::exp(-z))) + cfg_.glm5.hc_eps;
					const float pv  = std::max(0.0f, pre);
					rd[c] = pv;
					sum  += pv;
				}
				if (sum > 0.0f) {
					for (uint32_t c = 0u; c < mult; c++)
						rd[c] /= sum;
				} else {
					for (uint32_t c = 0u; c < mult; c++)
						rd[c] = 1.0f / static_cast<float>(mult);
				}
			}
			return 0;
		}

		if (lw.hc_attn.valid) {
			const size_t res_dim = cfg_.residual_dim();
			std::vector<float> gate(n_rows * res_dim);
			int rc = memcpy_async(gate.data(),
					      ptr_add_bytes(mhc_gate_buf_, row0 * res_dim * sizeof(float)),
					      gate.size() * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync_impl();
				return rc;
			}
			rc = sync_impl();
			if (rc != 0)
				return rc;

			const float inv_hc = 1.0f / static_cast<float>(mult);
			for (size_t t = 0u; t < n_rows; t++) {
				float *rd = out_reads.data() + t * mult;
				float read_sum = 0.0f;
				for (uint32_t c = 0u; c < mult; c++) {
					const float *gc = gate.data() + (t * mult + c) * d;
					float g_sum = 0.0f;
					for (uint32_t i = 0u; i < d; i++)
						g_sum += 1.0f / (1.0f + std::exp(-gc[i]));
					const float gm = g_sum / static_cast<float>(d);
					rd[c] = gm;
					read_sum += gm;
				}
				if (read_sum > 0.0f) {
					for (uint32_t c = 0u; c < mult; c++)
						rd[c] /= read_sum;
				} else {
					for (uint32_t c = 0u; c < mult; c++)
						rd[c] = inv_hc;
				}
			}
		}
		return 0;
	}

	int read_back_moe_routing(uint32_t n_tokens,
				  bool batched,
				  std::vector<int32_t> &ids_out,
				  std::vector<float> &wts_out) const
	{
		const size_t top_k  = cfg_.n_experts_used;
		const size_t row0   = batched ? 0u : static_cast<size_t>(n_tokens - 1u);
		const size_t n_rows = batched ? static_cast<size_t>(n_tokens) : 1u;
		const size_t total  = n_rows * top_k;
		ids_out.resize(total);
		wts_out.resize(total);
		int rc = memcpy_async(ids_out.data(),
				      ptr_add_bytes(moe_exp_ids_buf_, row0 * top_k * sizeof(int32_t)),
				      total * sizeof(int32_t), kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = memcpy_async(wts_out.data(),
					  ptr_add_bytes(moe_exp_weights_buf_, row0 * top_k * sizeof(float)),
					  total * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync_impl();
			return rc;
		}
		return sync_impl();
	}

	void scope_record_reads(uint32_t layer, const float *read_shares, uint32_t n_tokens, bool batched) const
	{
		if (!read_shares || !cfg_.has_mhc() || layer >= cfg_.n_layers || n_tokens == 0u)
			return;
		const uint32_t mult = cfg_.hc_mult;
		auto record_row = [&](const float *src, const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k != mult)
				return;
			const size_t dst_off = static_cast<size_t>(layer) * mult;
			if (dst_off + mult > cap.reads.size())
				return;
			std::memcpy(cap.reads.data() + dst_off, src, static_cast<size_t>(mult) * sizeof(float));
		};
		if (!batched) {
			if (scope_plan_ && scope_capture_)
				record_row(read_shares, *scope_plan_, *scope_capture_);
			return;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i])
				record_row(read_shares + i * mult, *scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	void scope_record_routing(uint32_t layer,
				  const int32_t *exp_ids,
				  const float *exp_weights,
				  uint32_t n_tokens,
				  bool batched,
				  bool has_all_rows) const
	{
		const uint32_t moe_idx = cfg_.moe_layer_index(layer);
		if (!exp_ids || !exp_weights || moe_idx == 0xFFFFFFFFu || n_tokens == 0u)
			return;
		const uint32_t top_k   = cfg_.n_experts_used;
		auto record_row = [&](const int32_t *ids, const float *wts,
				      const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) {
			if ((plan.flags & scope::kScopeCaptureRouting) == 0u ||
			    moe_idx >= cap.n_moe_layers || cap.expert_k != top_k)
				return;
			const size_t dst_off = static_cast<size_t>(moe_idx) * top_k;
			if (dst_off + top_k > cap.expert_ids.size() || dst_off + top_k > cap.expert_shares.size())
				return;
			double sum_w = 0.0;
			for (uint32_t k = 0u; k < top_k; k++) {
				const float w = wts[k];
				if (std::isfinite(w) && w > 0.0f)
					sum_w += static_cast<double>(w);
			}
			for (uint32_t k = 0u; k < top_k; k++) {
				const int32_t eid = ids[k];
				cap.expert_ids[dst_off + k] = (eid >= 0 && eid <= 0xFFFF) ? static_cast<uint16_t>(eid) : 0u;
				const float w = wts[k];
				if (sum_w > 0.0 && std::isfinite(w) && w > 0.0f) {
					const long q = std::lround((static_cast<double>(w) / sum_w) * 255.0);
					cap.expert_shares[dst_off + k] =
						static_cast<uint8_t>(std::clamp<long>(q, 0L, 255L));
				} else {
					cap.expert_shares[dst_off + k] = 0u;
				}
			}
		};
		if (!batched) {
			if (scope_plan_ && scope_capture_) {
				const size_t src_off = has_all_rows ? (static_cast<size_t>(n_tokens - 1u) * top_k) : 0u;
				record_row(exp_ids + src_off, exp_weights + src_off, *scope_plan_, *scope_capture_);
			}
			return;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (scope_batch_plans_[i] && scope_batch_captures_[i]) {
				const size_t src_off = i * top_k;
				record_row(exp_ids + src_off, exp_weights + src_off,
					   *scope_batch_plans_[i], *scope_batch_captures_[i]);
			}
		}
	}

	void scope_record_writes_and_lens_row(uint32_t layer,
					      const float *before,
					      const float *after,
					      const scope::ScopePlan &plan,
					      scope::ScopeStepCapture &cap) const
	{
		if (!after || layer >= cfg_.n_layers)
			return;
		const uint32_t d       = cfg_.d_model;
		const uint32_t mult    = std::max<uint32_t>(1u, cfg_.hc_mult);
		const uint32_t res_dim = cfg_.residual_dim();
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u && before &&
		    cap.write_k == mult &&
		    static_cast<size_t>(layer + 1u) * mult <= cap.writes.size() &&
		    layer < cap.shares.size()) {
			double total_delta_sq = 0.0;
			double total_base_sq  = 0.0;
			for (uint32_t s = 0u; s < mult; s++) {
				double s_delta_sq = 0.0;
				const size_t s_off = static_cast<size_t>(s) * d;
				for (uint32_t i = 0u; i < d; i++) {
					const double b    = static_cast<double>(before[s_off + i]);
					const double diff = static_cast<double>(after[s_off + i]) - b;
					s_delta_sq    += diff * diff;
					total_base_sq += b * b;
				}
				total_delta_sq += s_delta_sq;
				cap.writes[static_cast<size_t>(layer) * mult + s] =
					static_cast<float>(std::sqrt(s_delta_sq));
			}
			if (layer == 0u) {
				cap.shares[layer] = 0.0f;
			} else {
				const double denom = std::max(std::sqrt(total_base_sq), 1e-12);
				cap.shares[layer]  = static_cast<float>(std::sqrt(total_delta_sq) / denom);
			}
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), layer);
			if (it != plan.lens_layers.end() && *it == layer) {
				const size_t slot_idx = static_cast<size_t>(it - plan.lens_layers.begin());
				if (slot_idx < cap.lens_captured.size() &&
				    (slot_idx + 1u) * res_dim <= cap.lens_hidden.size()) {
					std::memcpy(cap.lens_hidden.data() + slot_idx * res_dim,
						    after, static_cast<size_t>(res_dim) * sizeof(float));
					cap.lens_captured[slot_idx] = 1u;
				}
			}
		}
	}

	void scope_record_writes_and_lens(uint32_t layer,
					  const std::vector<float> &h_before,
					  const std::vector<float> &h_after,
					  uint32_t n_tokens,
					  bool batched) const
	{
		if (n_tokens == 0u || layer >= cfg_.n_layers)
			return;
		const size_t res_dim = cfg_.residual_dim();
		if (!batched) {
			if (scope_plan_ && scope_capture_ && h_after.size() >= res_dim) {
				const float *before = (h_before.size() >= res_dim) ? h_before.data() : nullptr;
				scope_record_writes_and_lens_row(layer, before, h_after.data(),
								 *scope_plan_, *scope_capture_);
			}
			return;
		}
		const size_t n = std::min<size_t>(
			n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
		for (size_t i = 0u; i < n; i++) {
			if (!scope_batch_plans_[i] || !scope_batch_captures_[i])
				continue;
			const size_t off = i * res_dim;
			if (off + res_dim > h_after.size())
				continue;
			const float *before = (off + res_dim <= h_before.size()) ? (h_before.data() + off) : nullptr;
			scope_record_writes_and_lens_row(layer, before, h_after.data() + off,
							 *scope_batch_plans_[i], *scope_batch_captures_[i]);
		}
	}

	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan                *scope_plan_    = nullptr;
	scope::ScopeStepCapture               *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *>  scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
	bool                                   split_batched_ = false;
	uint32_t                               split_pos_     = 0u;
	std::vector<float>                     split_pre_hidden_;
	std::vector<BatchItem>                 split_batch_items_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_hip_backend(const std::string &hip_lib_path,
						   const std::string &hsaco_path,
						   const HipQuantOps *extra_ops,
						   void *extra_state)
{
	auto backend = std::make_unique<HipBackend>();
	if (backend->init(hip_lib_path, hsaco_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

std::unique_ptr<ComputeBackend> create_cuda_backend(const std::string &cuda_lib_path,
						    const std::string &cubin_path,
						    const HipQuantOps *extra_ops,
						    void *extra_state)
{
	auto backend = std::make_unique<HipBackend>(cuda_runtime_spec());
	if (backend->init(cuda_lib_path, cubin_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

bool probe_hip_device_vram(const std::string &hip_lib_path,
			   uint64_t &out_total_bytes,
			   uint64_t &out_free_bytes)
{
	out_total_bytes = 0u;
	out_free_bytes  = 0u;
	const HipApi *api = acquire_gpu_api(hip_runtime_spec(), hip_lib_path, /*quiet=*/true);
	if (!api)
		return false;
	if (api->hipMemGetInfo) {
		size_t free_b = 0u, total_b = 0u;
		if (api->hipMemGetInfo(&free_b, &total_b) == kHipSuccess) {
			out_total_bytes = static_cast<uint64_t>(total_b);
			out_free_bytes  = static_cast<uint64_t>(free_b);
		}
	}
	return true;
}

} /* namespace cinder */
