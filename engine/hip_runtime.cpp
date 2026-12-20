/*
 * Cinder: engine/hip_runtime.cpp
 *
 * Shared AMD HIP 7 / NVIDIA CUDA Driver runtime implementation.
 */
#include "hip_runtime.h"

#include "artifact_paths.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace cinder
{
namespace
{

constexpr int kHipSuccess = 0;
constexpr int kHipMemcpyHostToDevice = 1;
constexpr int kHipMemcpyDeviceToHost = 2;
constexpr int kHipMemcpyDeviceToDevice = 3;
constexpr unsigned int kHipStreamNonBlocking = 1u;
constexpr unsigned int kHipEventDisableTiming = 2u;
constexpr int kCuDevAttrCcMajor = 75;
constexpr int kCuDevAttrCcMinor = 76;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

template <typename FnPtr>
bool load_sym(void *dl, const char *name, FnPtr &out, bool required = true)
{
	if (!name) {
		out = nullptr;
		return !required;
	}
	void *sym = ::dlsym(dl, name);
	if (!sym) {
		out = nullptr;
		return !required;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

std::string canonical_path_or_raw(const std::string &p)
{
	if (p.empty())
		return {};
	char resolved[PATH_MAX];
	if (::realpath(p.c_str(), resolved) != nullptr)
		return std::string(resolved);
	return p;
}

size_t sanitize_h2d_chunk_bytes(size_t requested)
{
	if (requested == 0u || requested > kHipBar0H2dChunkBytes)
		return kHipBar0H2dChunkBytes;
	const size_t aligned = (requested / kHipDartPageBytes) * kHipDartPageBytes;
	return std::max(aligned, kHipDartPageBytes);
}

std::string resolve_lib_path(GpuRuntimeFlavor flavor, const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (flavor == GpuRuntimeFlavor::Cuda) {
		if (std::string env = engine::resolve_env_cuda_lib(); !env.empty())
			return env;
		if (std::string rel = engine::first_readable(
			    engine::cuda_lib_candidates(engine::executable_dir()));
		    !rel.empty()) {
			return rel;
		}
		const char *macnv_home = std::getenv("MACNV_HOME");
		const char *home = std::getenv("HOME");
		if (std::string sdk = engine::first_readable(engine::macnv_cuda_lib_candidates(
			    macnv_home ? macnv_home : "", home ? home : ""));
		    !sdk.empty()) {
			return sdk;
		}
		return {};
	}

	if (std::string env = engine::resolve_env_hip_lib(); !env.empty())
		return env;
	if (std::string rel =
	            engine::first_readable(engine::hip_lib_candidates(engine::executable_dir()));
	    !rel.empty()) {
		return rel;
	}
	const char *macrdna_home = std::getenv("MACRDNA_HOME");
	const char *home = std::getenv("HOME");
	if (std::string sdk = engine::first_readable(engine::macrdna_hip_lib_candidates(
		    macrdna_home ? macrdna_home : "", home ? home : ""));
	    !sdk.empty()) {
		return sdk;
	}
	return {};
}

bool query_cuda_cc(const HipRuntimeApi &api, int cuda_dev, int &maj, int &min)
{
	if (api.flavor != GpuRuntimeFlavor::Cuda || !api.cuDeviceGetAttribute)
		return false;
	int a = 0, b = 0;
	if (api.cuDeviceGetAttribute(&a, kCuDevAttrCcMajor, cuda_dev) != kHipSuccess ||
	    api.cuDeviceGetAttribute(&b, kCuDevAttrCcMinor, cuda_dev) != kHipSuccess || a <= 0 ||
	    b < 0) {
		return false;
	}
	maj = a;
	min = b;
	return true;
}

std::string resolve_code_object_path(const HipRuntimeApi &api, int cuda_dev,
                                     const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (api.flavor == GpuRuntimeFlavor::Cuda) {
		if (const char *env = std::getenv("CINDER_CUBIN"); env && env[0] != '\0')
			return std::string(env);
		int cc_major = 8;
		int cc_minor = 6;
		(void)query_cuda_cc(api, cuda_dev, cc_major, cc_minor);
		return engine::first_readable(
			engine::cubin_candidates(engine::executable_dir(), cc_major, cc_minor));
	}
	if (const char *env = std::getenv("CINDER_HSACO"); env && env[0] != '\0')
		return std::string(env);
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

bool validate_code_object_header(GpuRuntimeFlavor flavor, const std::vector<uint8_t> &bytes)
{
	const bool is_elf = (bytes.size() >= 64u && bytes[0] == 0x7Fu && bytes[1] == 'E' &&
	                     bytes[2] == 'L' && bytes[3] == 'F');
	if (is_elf)
		return true;
	if (flavor == GpuRuntimeFlavor::Cuda)
		return false;
	const bool is_clang_bundle =
		(bytes.size() >= 64u &&
	         std::memcmp(bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0);
	const bool is_ccob = (bytes.size() >= 24u && std::memcmp(bytes.data(), "CCOB", 4u) == 0);
	return is_clang_bundle || is_ccob;
}

struct ApiCache {
	std::mutex mu;
	std::unordered_map<std::string, HipRuntimeApi> entries;
};

ApiCache &api_cache()
{
	static ApiCache cache;
	return cache;
}

int load_or_get_runtime_api(GpuRuntimeFlavor flavor, const std::string &resolved_lib,
                            HipRuntimeApi &out_api, std::string *err)
{
	const std::string canon_lib = canonical_path_or_raw(resolved_lib);
	const std::string key = std::to_string(static_cast<int>(flavor)) + "|" + canon_lib;

	ApiCache &cache = api_cache();
	std::lock_guard<std::mutex> lk(cache.mu);
	if (auto it = cache.entries.find(key); it != cache.entries.end()) {
		out_api = it->second;
		return 0;
	}

	void *dl = ::dlopen(resolved_lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
	if (!dl) {
		const char *dlerr = ::dlerror();
		set_err(err, "HipRuntime: dlopen(" + resolved_lib + ") failed: " +
		                     (dlerr ? std::string(dlerr) : std::string("unknown error")));
		return -ENODEV;
	}

	HipRuntimeApi api{};
	api.dl = dl;
	api.flavor = flavor;
	bool ok = true;

	if (flavor == GpuRuntimeFlavor::Cuda) {
		ok &= load_sym(dl, "cuInit", api.hipInit);
		ok &= load_sym(dl, "cuDeviceGetCount", api.hipGetDeviceCount);
		ok &= load_sym(dl, "cuDeviceGetName", api.hipDeviceGetName);
		(void)load_sym(dl, "cuMemGetInfo_v2", api.hipMemGetInfo, false);
		if (!api.hipMemGetInfo)
			(void)load_sym(dl, "cuMemGetInfo", api.hipMemGetInfo, false);
		(void)load_sym(dl, "cuDeviceTotalMem_v2", api.cuDeviceTotalMem, false);
		if (!api.cuDeviceTotalMem)
			(void)load_sym(dl, "cuDeviceTotalMem", api.cuDeviceTotalMem, false);
		ok &= load_sym(dl, "cuDeviceGet", api.cuDeviceGet);
		ok &= load_sym(dl, "cuDevicePrimaryCtxRetain", api.cuDevicePrimaryCtxRetain);
		(void)load_sym(dl, "cuDevicePrimaryCtxRelease_v2", api.cuDevicePrimaryCtxRelease,
		               false);
		if (!api.cuDevicePrimaryCtxRelease) {
			(void)load_sym(dl, "cuDevicePrimaryCtxRelease",
			               api.cuDevicePrimaryCtxRelease, false);
		}
		(void)load_sym(dl, "cuCtxGetCurrent", api.cuCtxGetCurrent, false);
		ok &= load_sym(dl, "cuCtxSetCurrent", api.cuCtxSetCurrent);
		(void)load_sym(dl, "cuDeviceGetAttribute", api.cuDeviceGetAttribute, false);
		(void)load_sym(dl, "cuGetErrorName", api.cuGetErrorName, false);
		ok &= load_sym(dl, "cuMemAlloc_v2", api.cuMemAlloc);
		ok &= load_sym(dl, "cuMemFree_v2", api.cuMemFree);
		ok &= load_sym(dl, "cuMemcpyHtoDAsync_v2", api.cuMemcpyHtoDAsync);
		ok &= load_sym(dl, "cuMemcpyDtoHAsync_v2", api.cuMemcpyDtoHAsync);
		ok &= load_sym(dl, "cuMemcpyDtoDAsync_v2", api.cuMemcpyDtoDAsync);
		(void)load_sym(dl, "cuMemsetD8Async", api.cuMemsetD8Async, false);
		(void)load_sym(dl, "cuModuleLoad", api.cuModuleLoad, false);
		(void)load_sym(dl, "cuModuleLoadData", api.hipModuleLoadData, false);
		ok &= load_sym(dl, "cuModuleUnload", api.hipModuleUnload);
		ok &= load_sym(dl, "cuModuleGetFunction", api.hipModuleGetFunction);
		ok &= load_sym(dl, "cuLaunchKernel", api.hipModuleLaunchKernel);
		ok &= load_sym(dl, "cuStreamCreate", api.hipStreamCreateWithFlags);
		ok &= load_sym(dl, "cuStreamDestroy_v2", api.hipStreamDestroy);
		ok &= load_sym(dl, "cuEventCreate", api.hipEventCreateWithFlags);
		ok &= load_sym(dl, "cuEventDestroy_v2", api.hipEventDestroy);
		ok &= load_sym(dl, "cuEventRecord", api.hipEventRecord);
		ok &= load_sym(dl, "cuEventSynchronize", api.hipEventSynchronize);
		ok &= (api.cuModuleLoad != nullptr || api.hipModuleLoadData != nullptr);
		api.graph = load_cuda_graph_api(dl);
	} else {
		ok &= load_sym(dl, "hipInit", api.hipInit);
		ok &= load_sym(dl, "hipGetDeviceCount", api.hipGetDeviceCount);
		ok &= load_sym(dl, "hipSetDevice", api.hipSetDevice);
		(void)load_sym(dl, "hipDeviceGetName", api.hipDeviceGetName, false);
		(void)load_sym(dl, "hipMemGetInfo", api.hipMemGetInfo, false);
		(void)load_sym(dl, "hipGetErrorName", api.hipGetErrorName, false);
		ok &= load_sym(dl, "hipMalloc", api.hipMalloc);
		ok &= load_sym(dl, "hipFree", api.hipFree);
		(void)load_sym(dl, "hipHostMalloc", api.hipHostMalloc, false);
		(void)load_sym(dl, "hipHostGetDevicePointer", api.hipHostGetDevicePointer, false);
		(void)load_sym(dl, "hipHostFree", api.hipHostFree, false);
		(void)load_sym(dl, "hipMemcpyDtoDAsync", api.hipMemcpyDtoDAsync, false);
		(void)load_sym(dl, "hipMemcpyHtoDAsync", api.hipMemcpyHtoDAsync, false);
		(void)load_sym(dl, "hipMemcpyDtoHAsync", api.hipMemcpyDtoHAsync, false);
		(void)load_sym(dl, "hipMemcpyAsync", api.hipMemcpyAsync, false);
		(void)load_sym(dl, "hipMemsetAsync", api.hipMemsetAsync, false);
		(void)load_sym(dl, "hipModuleLoad", api.hipModuleLoad, false);
		(void)load_sym(dl, "hipModuleLoadData", api.hipModuleLoadData, false);
		ok &= load_sym(dl, "hipModuleUnload", api.hipModuleUnload);
		ok &= load_sym(dl, "hipModuleGetFunction", api.hipModuleGetFunction);
		ok &= load_sym(dl, "hipModuleLaunchKernel", api.hipModuleLaunchKernel);
		(void)load_sym(dl, "hipStreamCreateWithFlags", api.hipStreamCreateWithFlags, false);
		(void)load_sym(dl, "hipStreamCreate", api.hipStreamCreate, false);
		ok &= load_sym(dl, "hipStreamDestroy", api.hipStreamDestroy);
		(void)load_sym(dl, "hipStreamSynchronize", api.hipStreamSynchronize, false);
		(void)load_sym(dl, "hipEventCreateWithFlags", api.hipEventCreateWithFlags, false);
		(void)load_sym(dl, "hipEventDestroy", api.hipEventDestroy, false);
		(void)load_sym(dl, "hipEventRecord", api.hipEventRecord, false);
		(void)load_sym(dl, "hipEventSynchronize", api.hipEventSynchronize, false);

		const bool has_memcpy =
			api.hipMemcpyAsync != nullptr ||
			(api.hipMemcpyHtoDAsync != nullptr && api.hipMemcpyDtoHAsync != nullptr &&
		         api.hipMemcpyDtoDAsync != nullptr);
		const bool has_stream =
			api.hipStreamCreateWithFlags != nullptr || api.hipStreamCreate != nullptr;
		const bool has_sync =
			api.hipStreamSynchronize != nullptr ||
			(api.hipEventCreateWithFlags != nullptr && api.hipEventDestroy != nullptr &&
		         api.hipEventRecord != nullptr && api.hipEventSynchronize != nullptr);
		const bool has_mod =
			api.hipModuleLoadData != nullptr || api.hipModuleLoad != nullptr;
		ok &= has_memcpy && has_stream && has_sync && has_mod;
		api.graph = load_hip_graph_api(dl);
	}

	if (!ok) {
		set_err(err, "HipRuntime: runtime library '" + resolved_lib +
		                     "' missing required symbols");
		return -ENOSYS;
	}

	cache.entries.emplace(key, api);
	out_api = api;
	return 0;
}

struct CachedModuleEntry {
	void *module = nullptr;
	size_t refcount = 0u;
	int (*unload_fn)(void *) = nullptr;
};

struct ModuleCache {
	std::mutex mu;
	std::unordered_map<std::string, CachedModuleEntry> entries;
};

ModuleCache &module_cache()
{
	static ModuleCache cache;
	return cache;
}

std::string build_module_cache_key(GpuRuntimeFlavor flavor, const std::string &resolved_lib,
                                   int device_id, const std::string &resolved_mod)
{
	const std::string canon_lib = canonical_path_or_raw(resolved_lib);
	const std::string canon_mod = canonical_path_or_raw(resolved_mod);
	std::string stamp;
	struct stat st = {};
	if (::stat(canon_mod.c_str(), &st) == 0) {
		stamp = std::to_string(st.st_size) + ":" + std::to_string(st.st_mtimespec.tv_sec) +
		        "." + std::to_string(st.st_mtimespec.tv_nsec);
	}
	return std::to_string(static_cast<int>(flavor)) + "|" + canon_lib + "|" +
	       std::to_string(device_id) + "|" + canon_mod + "|" + stamp;
}

int acquire_cached_module(const HipRuntimeApi &api, const std::string &resolved_lib, int device_id,
                          const std::string &resolved_mod, void *&out_module, std::string &out_key,
                          std::string *err)
{
	out_module = nullptr;
	out_key.clear();

	const std::string key =
		build_module_cache_key(api.flavor, resolved_lib, device_id, resolved_mod);

	ModuleCache &cache = module_cache();
	std::lock_guard<std::mutex> lk(cache.mu);
	if (auto it = cache.entries.find(key);
	    it != cache.entries.end() && it->second.module != nullptr) {
		it->second.refcount++;
		out_module = it->second.module;
		out_key = key;
		return 0;
	}

	std::vector<uint8_t> code_bytes;
	if (!read_binary_file(resolved_mod, code_bytes)) {
		set_err(err, "HipRuntime: failed reading code object '" + resolved_mod + "'");
		return -ENOENT;
	}
	if (!validate_code_object_header(api.flavor, code_bytes)) {
		set_err(err, "HipRuntime: invalid code-object header (" +
		                     std::to_string(code_bytes.size()) + " bytes) in '" +
		                     resolved_mod + "'");
		return -EINVAL;
	}

	void *mod = nullptr;
	int hrc = kHipSuccess;
	if (api.flavor == GpuRuntimeFlavor::Cuda) {
		if (api.cuModuleLoad)
			hrc = api.cuModuleLoad(&mod, resolved_mod.c_str());
		else if (api.hipModuleLoadData)
			hrc = api.hipModuleLoadData(&mod, code_bytes.data());
		else
			hrc = -ENOSYS;
	} else {
		if (api.hipModuleLoadData)
			hrc = api.hipModuleLoadData(&mod, code_bytes.data());
		else if (api.hipModuleLoad)
			hrc = api.hipModuleLoad(&mod, resolved_mod.c_str());
		else
			hrc = -ENOSYS;
	}
	if (hrc != kHipSuccess || mod == nullptr) {
		set_err(err, "HipRuntime: module load('" + resolved_mod +
		                     "') failed: " + format_hip_error(api, hrc));
		return -EINVAL;
	}

	cache.entries.emplace(key, CachedModuleEntry{mod, 1u, api.hipModuleUnload});
	out_module = mod;
	out_key = key;
	return 0;
}

void release_cached_module(const std::string &key, void *&mod)
{
	if (mod == nullptr)
		return;
	ModuleCache &cache = module_cache();
	std::lock_guard<std::mutex> lk(cache.mu);
	auto it = cache.entries.find(key);
	if (it != cache.entries.end()) {
		if (it->second.refcount > 1u) {
			it->second.refcount--;
		} else {
			if (it->second.unload_fn != nullptr && it->second.module != nullptr)
				(void)it->second.unload_fn(it->second.module);
			cache.entries.erase(it);
		}
	}
	mod = nullptr;
}

int issue_memcpy_async(const HipRuntimeApi &api, void *dst, const void *src, size_t nbytes,
                       int kind, void *stream)
{
	if (api.flavor == GpuRuntimeFlavor::Cuda) {
		switch (kind) {
		case kHipMemcpyHostToDevice:
			return api.cuMemcpyHtoDAsync(
				static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)), src,
				nbytes, stream);
		case kHipMemcpyDeviceToHost:
			return api.cuMemcpyDtoHAsync(
				dst, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)),
				nbytes, stream);
		case kHipMemcpyDeviceToDevice:
			return api.cuMemcpyDtoDAsync(
				static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst)),
				static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src)), nbytes,
				stream);
		default:
			return -EINVAL;
		}
	}
	if (api.hipMemcpyAsync)
		return api.hipMemcpyAsync(dst, src, nbytes, kind, stream);
	switch (kind) {
	case kHipMemcpyHostToDevice:
		return api.hipMemcpyHtoDAsync(dst, src, nbytes, stream);
	case kHipMemcpyDeviceToHost:
		return api.hipMemcpyDtoHAsync(dst, src, nbytes, stream);
	case kHipMemcpyDeviceToDevice:
		return api.hipMemcpyDtoDAsync(dst, src, nbytes, stream);
	default:
		return -EINVAL;
	}
}

int record_and_sync_event(const HipRuntimeApi &api, void *ev, void *stream, std::string *err)
{
	int hrc = api.hipEventRecord(ev, stream);
	if (hrc != kHipSuccess) {
		set_err(err, "HipRuntime: event record failed: " + format_hip_error(api, hrc));
		return -EIO;
	}
	hrc = api.hipEventSynchronize(ev);
	if (hrc != kHipSuccess) {
		set_err(err, "HipRuntime: event synchronize failed: " + format_hip_error(api, hrc));
		return -EIO;
	}
	return 0;
}

int resolve_and_load_runtime_api(const HipRuntimeConfig &cfg, std::string &resolved_lib,
                                 HipRuntimeApi &api, std::string *err)
{
	if (cfg.device_id < 0) {
		set_err(err, "HipRuntime: invalid negative device_id");
		return -EINVAL;
	}

	resolved_lib = resolve_lib_path(cfg.flavor, cfg.lib_path);
	if (resolved_lib.empty()) {
		set_err(err,
		        std::string("HipRuntime: could not locate ") +
		                ((cfg.flavor == GpuRuntimeFlavor::Cuda) ? "libcuda.dylib"
		                                                        : "libamdhip64.dylib"));
		return -ENODEV;
	}

	return load_or_get_runtime_api(cfg.flavor, resolved_lib, api, err);
}

struct CachedCudaPrimaryCtx {
	int cuda_dev = 0;
	void *cuda_ctx = nullptr;
};

struct CudaPrimaryCtxCache {
	std::mutex mu;
	std::unordered_map<std::string, CachedCudaPrimaryCtx> entries;
};

CudaPrimaryCtxCache &cuda_primary_ctx_cache()
{
	static CudaPrimaryCtxCache cache;
	return cache;
}

int init_and_select_device(const HipRuntimeConfig &cfg, const std::string &resolved_lib,
                           HipRuntimeApi &api, std::string *err, bool *out_cuda_ctx_retained)
{
	if (out_cuda_ctx_retained)
		*out_cuda_ctx_retained = false;

	int hrc = api.hipInit(0u);
	if (hrc != kHipSuccess) {
		set_err(err, "HipRuntime: init(0) failed: " + format_hip_error(api, hrc));
		return -ENODEV;
	}

	int count = 0;
	hrc = api.hipGetDeviceCount(&count);
	if (hrc != kHipSuccess || count <= cfg.device_id) {
		set_err(err, "HipRuntime: no device available (rc=" + std::to_string(hrc) +
		                     ", count=" + std::to_string(count) + ")");
		return -ENODEV;
	}

	if (cfg.flavor == GpuRuntimeFlavor::Cuda) {
		hrc = api.cuDeviceGet(&api.cuda_dev, cfg.device_id);
		if (hrc != kHipSuccess) {
			set_err(err,
			        "HipRuntime: cuDeviceGet failed: " + format_hip_error(api, hrc));
			return -ENODEV;
		}
		if (api.cuDevicePrimaryCtxRelease != nullptr) {
			hrc = api.cuDevicePrimaryCtxRetain(&api.cuda_ctx, api.cuda_dev);
			if (hrc != kHipSuccess || api.cuda_ctx == nullptr) {
				set_err(err, "HipRuntime: cuDevicePrimaryCtxRetain failed: " +
				                     format_hip_error(api, hrc));
				return -ENODEV;
			}
			hrc = api.cuCtxSetCurrent(api.cuda_ctx);
			if (hrc != kHipSuccess) {
				(void)api.cuDevicePrimaryCtxRelease(api.cuda_dev);
				api.cuda_ctx = nullptr;
				set_err(err, "HipRuntime: cuCtxSetCurrent failed: " +
				                     format_hip_error(api, hrc));
				return -ENODEV;
			}
			if (out_cuda_ctx_retained)
				*out_cuda_ctx_retained = true;
		} else {
			const std::string key = canonical_path_or_raw(resolved_lib) + "#" +
			                        std::to_string(cfg.device_id);
			CudaPrimaryCtxCache &cache = cuda_primary_ctx_cache();
			std::lock_guard<std::mutex> lk(cache.mu);
			if (auto it = cache.entries.find(key); it != cache.entries.end()) {
				api.cuda_dev = it->second.cuda_dev;
				api.cuda_ctx = it->second.cuda_ctx;
			} else {
				hrc = api.cuDevicePrimaryCtxRetain(&api.cuda_ctx, api.cuda_dev);
				if (hrc != kHipSuccess || api.cuda_ctx == nullptr) {
					set_err(err,
					        "HipRuntime: cuDevicePrimaryCtxRetain failed: " +
					                format_hip_error(api, hrc));
					return -ENODEV;
				}
				cache.entries.emplace(
					key, CachedCudaPrimaryCtx{api.cuda_dev, api.cuda_ctx});
			}
			hrc = api.cuCtxSetCurrent(api.cuda_ctx);
			if (hrc != kHipSuccess) {
				set_err(err, "HipRuntime: cuCtxSetCurrent failed: " +
				                     format_hip_error(api, hrc));
				return -ENODEV;
			}
		}
	} else {
		hrc = api.hipSetDevice(cfg.device_id);
		if (hrc != kHipSuccess) {
			set_err(err,
			        "HipRuntime: hipSetDevice failed: " + format_hip_error(api, hrc));
			return -ENODEV;
		}
	}
	return 0;
}

} /* namespace */

std::string format_hip_error(const HipRuntimeApi &api, int rc)
{
	if (api.flavor == GpuRuntimeFlavor::Cuda) {
		if (api.cuGetErrorName) {
			const char *s = nullptr;
			if (api.cuGetErrorName(rc, &s) == kHipSuccess && s != nullptr)
				return std::string(s) + " (" + std::to_string(rc) + ")";
		}
		return "cudaError (" + std::to_string(rc) + ")";
	}
	if (api.hipGetErrorName) {
		const char *s = api.hipGetErrorName(rc);
		if (s != nullptr)
			return std::string(s) + " (" + std::to_string(rc) + ")";
	}
	return "hipError (" + std::to_string(rc) + ")";
}

HipRuntime::~HipRuntime()
{
	shutdown();
}

int HipRuntime::probe_device_vram(const HipRuntimeConfig &cfg, uint64_t &free_bytes,
                                  uint64_t &total_bytes, std::string *err, bool *out_vram_known)
{
	free_bytes = 0u;
	total_bytes = 0u;
	if (out_vram_known)
		*out_vram_known = false;

	std::string resolved_lib;
	HipRuntimeApi api{};
	int rc = resolve_and_load_runtime_api(cfg, resolved_lib, api, err);
	if (rc != 0)
		return rc;

	bool retained_cuda_ctx = false;
	rc = init_and_select_device(cfg, resolved_lib, api, err, &retained_cuda_ctx);
	if (rc != 0)
		return rc;

	if (api.hipMemGetInfo) {
		size_t free_b = 0u, total_b = 0u;
		if (api.hipMemGetInfo(&free_b, &total_b) == kHipSuccess) {
			free_bytes = static_cast<uint64_t>(free_b);
			total_bytes = static_cast<uint64_t>(total_b);
			if (out_vram_known)
				*out_vram_known = true;
		}
	}

	if (retained_cuda_ctx && api.cuDevicePrimaryCtxRelease)
		(void)api.cuDevicePrimaryCtxRelease(api.cuda_dev);
	return 0;
}

int HipRuntime::probe_cuda_devices(std::vector<ExternalGpuInfo> &out,
                                   const std::string &cuda_lib_override, bool query_free_mem)
{
	out.clear();
	static std::mutex probe_mu;
	std::lock_guard<std::mutex> lk(probe_mu);

	const std::string lib_path = resolve_lib_path(GpuRuntimeFlavor::Cuda, cuda_lib_override);
	if (lib_path.empty() || engine::first_readable({lib_path}).empty())
		return -ENOENT;

	HipRuntimeApi api{};
	if (load_or_get_runtime_api(GpuRuntimeFlavor::Cuda, lib_path, api, nullptr) != 0)
		return -ENODEV;
	if (!api.hipInit || !api.hipGetDeviceCount || !api.cuDeviceGet)
		return -ENOSYS;
	if (api.hipInit(0u) != kHipSuccess)
		return -ENODEV;

	int count = 0;
	if (api.hipGetDeviceCount(&count) != kHipSuccess || count <= 0)
		return -ENODEV;
	if (count > 16)
		count = 16;

	void *saved_ctx = nullptr;
	const bool have_saved_ctx = query_free_mem && api.cuCtxGetCurrent &&
	                            (api.cuCtxGetCurrent(&saved_ctx) == kHipSuccess);

	for (int i = 0; i < count; ++i) {
		int dev = 0;
		if (api.cuDeviceGet(&dev, i) != kHipSuccess)
			continue;
		ExternalGpuInfo info;
		info.id = "cuda:" + std::to_string(i);
		info.kind = GpuChoice::Cuda;
		info.device_index = static_cast<uint32_t>(i);
		info.online = true;

		char name_buf[128] = {};
		if (api.hipDeviceGetName &&
		    api.hipDeviceGetName(name_buf, static_cast<int>(sizeof(name_buf)), dev) ==
		            kHipSuccess &&
		    name_buf[0] != '\0') {
			info.name = name_buf;
		} else {
			info.name = "CUDA GPU";
		}

		size_t total_b = 0u;
		size_t free_b = 0u;
		bool got_mem_info = false;
		if (api.cuDeviceTotalMem)
			(void)api.cuDeviceTotalMem(&total_b, dev);

		if (query_free_mem && api.hipMemGetInfo && api.cuDevicePrimaryCtxRetain &&
		    api.cuCtxSetCurrent) {
			void *ctx = nullptr;
			if (api.cuDevicePrimaryCtxRetain(&ctx, dev) == kHipSuccess && ctx) {
				if (api.cuCtxSetCurrent(ctx) == kHipSuccess) {
					size_t mf = 0u, mt = 0u;
					if (api.hipMemGetInfo(&mf, &mt) == kHipSuccess) {
						got_mem_info = true;
						free_b = mf;
						if (mt > 0u)
							total_b = mt;
					}
				}
				if (have_saved_ctx)
					(void)api.cuCtxSetCurrent(saved_ctx);
				if (api.cuDevicePrimaryCtxRelease)
					(void)api.cuDevicePrimaryCtxRelease(dev);
			}
		}

		if (total_b == 0u)
			total_b = 24ull * 1024ull * 1024ull * 1024ull;
		if (!got_mem_info)
			free_b = total_b;
		info.vram_total_bytes = static_cast<uint64_t>(total_b);
		info.vram_free_bytes = static_cast<uint64_t>(free_b);
		out.push_back(std::move(info));
	}

	if (have_saved_ctx && api.cuCtxSetCurrent)
		(void)api.cuCtxSetCurrent(saved_ctx);

	return out.empty() ? -ENODEV : 0;
}

int probe_cuda_devices(std::vector<ExternalGpuInfo> &out, const std::string &cuda_lib_override,
                       bool query_free_mem)
{
	return HipRuntime::probe_cuda_devices(out, cuda_lib_override, query_free_mem);
}

int HipRuntime::init(const HipRuntimeConfig &cfg, std::string *err)
{
	shutdown();

	std::string resolved_lib;
	HipRuntimeApi api{};
	int rc = resolve_and_load_runtime_api(cfg, resolved_lib, api, err);
	if (rc != 0)
		return rc;

	if (cfg.require_memset) {
		const bool has_memset = (cfg.flavor == GpuRuntimeFlavor::Cuda)
		                                ? (api.cuMemsetD8Async != nullptr)
		                                : (api.hipMemsetAsync != nullptr);
		if (!has_memset) {
			set_err(err,
			        "HipRuntime: memset symbol unavailable in '" + resolved_lib + "'");
			return -ENOSYS;
		}
	}

	if (cfg.require_host_alloc) {
		if (!api.hipHostMalloc || !api.hipHostGetDevicePointer || !api.hipHostFree) {
			set_err(err, "HipRuntime: host-alloc symbols unavailable in '" +
			                     resolved_lib + "'");
			return -ENOSYS;
		}
	}

	bool retained_cuda_ctx = false;
	rc = init_and_select_device(cfg, resolved_lib, api, err, &retained_cuda_ctx);
	if (rc != 0)
		return rc;

	api_ = api;
	cuda_ctx_retained_ = retained_cuda_ctx;
	device_id_ = cfg.device_id;
	h2d_chunk_bytes_ = sanitize_h2d_chunk_bytes(cfg.h2d_chunk_bytes);

	char name_buf[128] = {};
	if (api_.hipDeviceGetName &&
	    api_.hipDeviceGetName(name_buf, static_cast<int>(sizeof(name_buf)),
	                          (cfg.flavor == GpuRuntimeFlavor::Cuda)
	                                  ? api_.cuda_dev
	                                  : cfg.device_id) == kHipSuccess &&
	    name_buf[0] != '\0') {
		device_name_ = name_buf;
	} else {
		device_name_ = (cfg.flavor == GpuRuntimeFlavor::Cuda) ? "NVIDIA GPU (CUDA)"
		                                                      : "AMD GPU (HIP)";
	}

	if (api_.hipMemGetInfo) {
		size_t free_b = 0u, total_b = 0u;
		if (api_.hipMemGetInfo(&free_b, &total_b) == kHipSuccess)
			total_vram_bytes_ = static_cast<uint64_t>(total_b);
	}

	int hrc = kHipSuccess;
	if (api_.hipStreamCreateWithFlags)
		hrc = api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking);
	else
		hrc = api_.hipStreamCreate(&stream_);
	if (hrc != kHipSuccess || stream_ == nullptr) {
		set_err(err, "HipRuntime: stream creation failed: " + format_hip_error(api_, hrc));
		shutdown();
		return -EIO;
	}

	if (api_.hipEventCreateWithFlags && api_.hipEventDestroy && api_.hipEventRecord &&
	    api_.hipEventSynchronize) {
		hrc = api_.hipEventCreateWithFlags(&sync_ev_, kHipEventDisableTiming);
		if (hrc != kHipSuccess || sync_ev_ == nullptr) {
			set_err(err, "HipRuntime: event creation failed: " +
			                     format_hip_error(api_, hrc));
			shutdown();
			return -EIO;
		}
	}

	if (cfg.load_module) {
		const std::string resolved_mod =
			resolve_code_object_path(api_, api_.cuda_dev, cfg.module_path);
		if (resolved_mod.empty()) {
			set_err(err, std::string("HipRuntime: could not locate ") +
			                     ((cfg.flavor == GpuRuntimeFlavor::Cuda)
			                              ? "CUDA .cubin"
			                              : "r9700_ops.hsaco"));
			shutdown();
			return -ENOENT;
		}
		rc = acquire_cached_module(api_, resolved_lib, device_id_, resolved_mod, module_,
		                           module_cache_key_, err);
		if (rc != 0) {
			shutdown();
			return rc;
		}
	}

	ready_ = true;
	return 0;
}

void HipRuntime::shutdown()
{
	if (module_ != nullptr) {
		release_cached_module(module_cache_key_, module_);
		module_cache_key_.clear();
	}
	if (sync_ev_ != nullptr && api_.hipEventDestroy != nullptr) {
		(void)api_.hipEventDestroy(sync_ev_);
		sync_ev_ = nullptr;
	}
	if (stream_ != nullptr && api_.hipStreamDestroy != nullptr) {
		(void)api_.hipStreamDestroy(stream_);
		stream_ = nullptr;
	}
	if (cuda_ctx_retained_ && api_.cuDevicePrimaryCtxRelease != nullptr) {
		(void)api_.cuDevicePrimaryCtxRelease(api_.cuda_dev);
	}
	cuda_ctx_retained_ = false;
	ready_ = false;
	api_ = HipRuntimeApi{};
	device_id_ = 0;
	device_name_.clear();
	total_vram_bytes_ = 0u;
	h2d_chunk_bytes_ = kHipBar0H2dChunkBytes;
}

int HipRuntime::bind_current_thread(std::string *err) const
{
	if (!ready_) {
		set_err(err, "HipRuntime: not initialized");
		return -ENODEV;
	}
	int hrc = kHipSuccess;
	if (api_.flavor == GpuRuntimeFlavor::Cuda) {
		hrc = (api_.cuCtxSetCurrent && api_.cuda_ctx) ? api_.cuCtxSetCurrent(api_.cuda_ctx)
		                                              : -ENODEV;
	} else {
		hrc = api_.hipSetDevice ? api_.hipSetDevice(device_id_) : -ENODEV;
	}
	if (hrc != kHipSuccess) {
		set_err(err,
		        "HipRuntime: bind_current_thread failed: " + format_hip_error(api_, hrc));
		return -ENODEV;
	}
	return 0;
}

int HipRuntime::get_function(const char *name, void **out_fn, std::string *err) const
{
	if (out_fn == nullptr) {
		set_err(err, "HipRuntime::get_function: out_fn is null");
		return -EINVAL;
	}
	*out_fn = nullptr;
	if (!ready_ || module_ == nullptr || !api_.hipModuleGetFunction || name == nullptr ||
	    name[0] == '\0') {
		set_err(err, "HipRuntime::get_function: runtime/module not ready or empty name");
		return -EINVAL;
	}
	const int hrc = api_.hipModuleGetFunction(out_fn, module_, name);
	if (hrc != kHipSuccess || *out_fn == nullptr) {
		set_err(err, std::string("HipRuntime: kernel '") + name +
		                     "' resolution failed: " + format_hip_error(api_, hrc));
		*out_fn = nullptr;
		return -EINVAL;
	}
	return 0;
}

int HipRuntime::malloc_device(void **out_ptr, size_t nbytes, std::string *err) const
{
	if (out_ptr == nullptr) {
		set_err(err, "HipRuntime::malloc_device: out_ptr is null");
		return -EINVAL;
	}
	*out_ptr = nullptr;
	if (!ready_) {
		set_err(err, "HipRuntime::malloc_device: runtime not ready");
		return -ENODEV;
	}
	if (nbytes == 0u)
		return 0;
	int hrc = kHipSuccess;
	if (api_.flavor == GpuRuntimeFlavor::Cuda) {
		uint64_t dptr = 0u;
		hrc = api_.cuMemAlloc(&dptr, nbytes);
		if (hrc == kHipSuccess)
			*out_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(dptr));
	} else {
		hrc = api_.hipMalloc(out_ptr, nbytes);
	}
	if (hrc != kHipSuccess || *out_ptr == nullptr) {
		set_err(err, "HipRuntime: device allocation (" + std::to_string(nbytes) +
		                     " bytes) failed: " + format_hip_error(api_, hrc));
		*out_ptr = nullptr;
		return -ENOMEM;
	}
	return 0;
}

void HipRuntime::free_device(void *&ptr) const
{
	if (ptr == nullptr)
		return;
	if (api_.dl != nullptr) {
		if (api_.flavor == GpuRuntimeFlavor::Cuda) {
			if (api_.cuMemFree) {
				(void)api_.cuMemFree(
					static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr)));
			}
		} else if (api_.hipFree) {
			(void)api_.hipFree(ptr);
		}
	}
	ptr = nullptr;
}

int HipRuntime::copy_h2d_chunked(void *dst_dev, const void *src_host, size_t nbytes,
                                 void *stream_override, std::string *err) const
{
	if (nbytes == 0u)
		return 0;
	if (!ready_ || dst_dev == nullptr || src_host == nullptr) {
		set_err(err, "HipRuntime::copy_h2d_chunked: invalid state or null pointer");
		return -EINVAL;
	}
	void *const s = stream_override ? stream_override : stream_;
	auto *dst_bytes = static_cast<uint8_t *>(dst_dev);
	const auto *src_bytes = static_cast<const uint8_t *>(src_host);
	size_t off = 0u;
	while (off < nbytes) {
		const size_t chunk = std::min(nbytes - off, h2d_chunk_bytes_);
		const int hrc = issue_memcpy_async(api_, dst_bytes + off, src_bytes + off, chunk,
		                                   kHipMemcpyHostToDevice, s);
		if (hrc != kHipSuccess) {
			(void)sync_stream(s, nullptr);
			set_err(err,
			        "HipRuntime: H2D transfer failed: " + format_hip_error(api_, hrc));
			return -EIO;
		}
		const int src_rc = sync_stream(s, err);
		if (src_rc != 0)
			return src_rc;
		off += chunk;
	}
	return 0;
}

int HipRuntime::copy_d2h(void *dst_host, const void *src_dev, size_t nbytes, void *stream_override,
                         std::string *err) const
{
	if (nbytes == 0u)
		return 0;
	if (!ready_ || dst_host == nullptr || src_dev == nullptr) {
		set_err(err, "HipRuntime::copy_d2h: invalid state or null pointer");
		return -EINVAL;
	}
	void *const s = stream_override ? stream_override : stream_;
	auto *dst_bytes = static_cast<uint8_t *>(dst_host);
	const auto *src_bytes = static_cast<const uint8_t *>(src_dev);
	size_t off = 0u;
	while (off < nbytes) {
		const size_t chunk = std::min(nbytes - off, h2d_chunk_bytes_);
		const int hrc = issue_memcpy_async(api_, dst_bytes + off, src_bytes + off, chunk,
		                                   kHipMemcpyDeviceToHost, s);
		if (hrc != kHipSuccess) {
			(void)sync_stream(s, nullptr);
			set_err(err,
			        "HipRuntime: D2H transfer failed: " + format_hip_error(api_, hrc));
			return -EIO;
		}
		const int src_rc = sync_stream(s, err);
		if (src_rc != 0)
			return src_rc;
		off += chunk;
	}
	return 0;
}

int HipRuntime::copy_d2d(void *dst_dev, const void *src_dev, size_t nbytes, void *stream_override,
                         std::string *err) const
{
	if (nbytes == 0u)
		return 0;
	if (!ready_ || dst_dev == nullptr || src_dev == nullptr) {
		set_err(err, "HipRuntime::copy_d2d: invalid state or null pointer");
		return -EINVAL;
	}
	void *const s = stream_override ? stream_override : stream_;
	const int hrc =
		issue_memcpy_async(api_, dst_dev, src_dev, nbytes, kHipMemcpyDeviceToDevice, s);
	if (hrc != kHipSuccess) {
		set_err(err, "HipRuntime: D2D transfer failed: " + format_hip_error(api_, hrc));
		return -EIO;
	}
	return 0;
}

int HipRuntime::memset_async(void *dst_dev, int value, size_t nbytes, void *stream_override,
                             std::string *err) const
{
	if (nbytes == 0u)
		return 0;
	if (!ready_ || dst_dev == nullptr) {
		set_err(err, "HipRuntime::memset_async: invalid state or null pointer");
		return -EINVAL;
	}
	void *const s = stream_override ? stream_override : stream_;
	int hrc = kHipSuccess;
	if (api_.flavor == GpuRuntimeFlavor::Cuda) {
		if (!api_.cuMemsetD8Async) {
			set_err(err, "HipRuntime: cuMemsetD8Async unavailable");
			return -ENOSYS;
		}
		hrc = api_.cuMemsetD8Async(
			static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dst_dev)),
			static_cast<unsigned char>(value & 0xFF), nbytes, s);
	} else {
		if (!api_.hipMemsetAsync) {
			set_err(err, "HipRuntime: hipMemsetAsync unavailable");
			return -ENOSYS;
		}
		hrc = api_.hipMemsetAsync(dst_dev, value, nbytes, s);
	}
	if (hrc != kHipSuccess) {
		set_err(err, "HipRuntime: memset failed: " + format_hip_error(api_, hrc));
		return -EIO;
	}
	return 0;
}

int HipRuntime::sync_stream(void *stream_override, std::string *err) const
{
	if (!ready_) {
		set_err(err, "HipRuntime::sync_stream: runtime not ready");
		return -ENODEV;
	}
	void *const s = stream_override ? stream_override : stream_;
	if (s == stream_ && api_.hipEventRecord && api_.hipEventSynchronize &&
	    sync_ev_ != nullptr) {
		std::lock_guard<std::mutex> lk(sync_mu_);
		return record_and_sync_event(api_, sync_ev_, s, err);
	}
	if (s != stream_ && api_.hipEventCreateWithFlags && api_.hipEventDestroy &&
	    api_.hipEventRecord && api_.hipEventSynchronize) {
		void *local_ev = nullptr;
		const int hrc = api_.hipEventCreateWithFlags(&local_ev, kHipEventDisableTiming);
		if (hrc != kHipSuccess || local_ev == nullptr) {
			set_err(err, "HipRuntime: event creation failed: " +
			                     format_hip_error(api_, hrc));
			return -EIO;
		}
		const int rc = record_and_sync_event(api_, local_ev, s, err);
		(void)api_.hipEventDestroy(local_ev);
		return rc;
	}
	if (api_.hipStreamSynchronize) {
		const int hrc = api_.hipStreamSynchronize(s);
		if (hrc != kHipSuccess) {
			set_err(err, "HipRuntime: stream synchronize failed: " +
			                     format_hip_error(api_, hrc));
			return -EIO;
		}
		return 0;
	}
	set_err(err, "HipRuntime: no stream synchronization primitive available");
	return -ENODEV;
}

std::string HipRuntime::format_error(int rc) const
{
	return format_hip_error(api_, rc);
}

int HipRuntime::launch_kernel(void *fn, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx,
                              uint32_t by, uint32_t bz, uint32_t shared_mem, void **params,
                              void *stream_override, std::string *err) const
{
	if (!ready_ || fn == nullptr || !api_.hipModuleLaunchKernel) {
		set_err(err, "HipRuntime::launch_kernel: runtime not ready or null kernel");
		return -EINVAL;
	}
	void *const s = stream_override ? stream_override : stream_;
	const int hrc = api_.hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, shared_mem, s,
	                                           params, nullptr);
	if (hrc != kHipSuccess) {
		set_err(err, "HipRuntime: kernel launch failed: " + format_hip_error(api_, hrc));
		return -EIO;
	}
	return 0;
}

} /* namespace cinder */
