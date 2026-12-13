/*
 * Cinder engine: engine/inkling2_hip.cpp
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4) HIP 7 ComputeBackend for Inkling 2
 * (inkling2_loop) over dlopen(libamdhip64.dylib) + the precompiled r9700_ops.hsaco. It
 * reproduces the FP32 CPU oracle (engine/inkling2_cpu.cpp) visit for visit:
 *   - 48-visit looped schedule (prelude, shared-weight core x passes, coda); every visit owns paged K / V
 *     (F16, Q8_0 or Q4_0 rows, K and V independent: sliding layers ring over private per-slot blocks, full
 *     layers share one copy-on-write block pool with prefix caching) and a causal short-convolution history,
 *   - depth attention residuals over normalized block states, cross-pass message controllers,
 *   - relative-bias + sink attention (no RoPE) with Q / K / relative-state clipping,
 *   - sigmoid-routed MoE with per-expert scales and the softcapped SiTU activation,
 *   - softcapped output logits.
 * Architecture kernels live in engine/kernels/inkling2_ops.hip; every matrix product, the token
 * embedding and the expert GEMMs run through the format-dispatched HipQuantRegistry, so any
 * weight format with a HIP handler works unchanged (this file never inspects block layouts).
 *
 * Topology: supports single-GPU forward, dual-GPU expert-split (4-stage split-MoE + experts_only),
 * and visit-aware layer-split (Inkling2BoundaryState over zero-copy or host-staged shared slabs).
 * Weight uploads stream in <= 128 MiB synchronized H2D chunks to stay within Apple's DART staging
 * window. One in-order stream carries the forward pass.
 */

#include "artifact_paths.h"
#include "backend.h"
#include "hip_graph_cache.h"
#include "hip_quant_ops.h"
#include "inkling2_model.h"
#include "moe_grouping.h"
#include "quant_format.h"
#include "scope_types.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <utility>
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
		"Inkling2HipBackend",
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
		"Inkling2CudaBackend",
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

/* An explicit path is used verbatim (never falls back to a different library). */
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
/* -------------------------------------------------------------------------- */
/* Kernel contract constants (engine/kernels/inkling2_ops.hip)                */
/* -------------------------------------------------------------------------- */

constexpr float    kMixNormEps  = 1e-6f; /* depth-mix and controller RMS norms */
constexpr uint32_t kMaxStates   = 64u;   /* INK2_MAX_STATES */
constexpr uint32_t kMaxHeadDim  = 256u;  /* INK2_MAX_HD */
constexpr uint32_t kMaxRelDim   = 64u;   /* INK2_MAX_REL */
constexpr uint32_t kMaxExperts  = 512u;  /* INK2_MAX_EXPERTS */
constexpr uint32_t kMaxTopK     = 32u;   /* INK2_MAX_TOPK */
constexpr uint32_t kNormBlock   = 256u;  /* ink2_rmsnorm / ink2_mix / ink2_ctrl_concat workgroup */
constexpr uint32_t kEltBlock    = 256u;  /* elementwise / conv / commit kernels */
constexpr uint32_t kAttnBlock   = 128u;  /* ink2_attention / ink2_qkrv_prep / ink2_router workgroup */
constexpr uint32_t kScratchAlign = 256u;
constexpr uint32_t kScratchGrain = 64u;  /* scratch token capacity granularity */
constexpr size_t   kInk2H2DChunkBytes = 128u * 1024u * 1024u; /* <= 256 MiB DART staging chunk */
constexpr uint32_t kMoeGroupTileM           = 64u;  /* matches WMMA_BM */
constexpr uint32_t kMoeGroupMaxLocalExperts = 512u; /* matches MOE_GROUP_MAX_LOCAL */

inline uint64_t align_up(uint64_t v, uint64_t a)
{
	return (v + a - 1u) / a * a;
}

inline unsigned int grid_for(uint64_t count, uint32_t block)
{
	return static_cast<unsigned int>((count + block - 1u) / block);
}

/* Device weights of one physical layer (shared by every visit of that layer). */
struct HipInkLayer {
	bool     swa         = false;
	bool     has_loop    = false;
	uint32_t rel_extent  = 0u;
	uint32_t attn_res_nq = 0u;

	HipWeight wq, wk, wv, wo, wgate, wrel, wsink, k_conv_proj, v_conv_proj, router;
	HipExpertWeight gate_up, down;
	HipWeight ctrl_down[kInkling2CtrlCount];
	HipWeight ctrl_gain[kInkling2CtrlCount];
	HipWeight ctrl_forget[kInkling2CtrlCount];

	float *in_norm_w      = nullptr; /* [3][d]: attn_norm x3 (SWA), or [q; k; v] input norms (full) */
	float *q_clip         = nullptr;
	float *rel_clip       = nullptr;
	float *rel_bias       = nullptr;
	float *k_conv         = nullptr;
	float *v_conv         = nullptr;
	float *attn_post_conv = nullptr;
	float *ffn_post_conv  = nullptr;
	float *attn_res_query = nullptr;
	float *ffn_res_query  = nullptr;
	float *ffn_norm       = nullptr;
	float *router_bias    = nullptr;
	float *gate_up_scale  = nullptr;
	float *down_scale     = nullptr;
	float *msg_query      = nullptr;

	std::vector<float> host_down_scale; /* [n_experts] for split-MoE wire weight scaling */
	bool               down_scale_is_ones = true;
};

/* Cross-visit depth-residual and loop-pass metadata mirroring Inkling2CpuBackend::DepthState. */
struct HipDepthCursor {
	uint32_t nb            = 0u;
	uint32_t n_bank        = 0u;
	bool     has_prelude_x = false;
	bool     has_bank      = false;
};

/* Byte layout of one slot's state arena: the short-convolution histories of the owned visits, back to back.
 * K / V are not per slot: every visit keeps one K and one V array (kv_k_ / kv_v_) of 16-token blocks, indexed
 * through the visit's ring or the pool's block table. */
struct HipVisitState {
	size_t conv_off = 0u;
};

/* Device scratch carved out of one allocation; widths are per token, `cap` tokens deep. */
struct HipScratch {
	uint32_t cap = 0u;
	void    *base = nullptr;

	float    *x = nullptr;           /* [cap][d]           residual stream */
	float    *prelude_x = nullptr;   /* [cap][d]           stream at the end of the prelude */
	float    *blocks = nullptr;      /* [max_blocks][cap][d] normalized block states */
	float    *bank = nullptr;        /* [max_bank][cap][d] previous-pass blocks (messages) */
	float    *bank_out = nullptr;    /* [cap][d]           previous-pass stream (messages) */
	float    *msgs = nullptr;        /* [4][cap][d]        cross-pass messages */
	float    *mix = nullptr;         /* [3][cap][d]        attention depth mixes */
	float    *in = nullptr;          /* [3][cap][d]        Q / K / V attention inputs */
	float    *ctrl_g = nullptr;      /* [cap][2d]          controller input */
	float    *ctrl_low = nullptr;    /* [cap][rank] */
	float    *ctrl_gain = nullptr;   /* [cap][d] */
	float    *ctrl_forget = nullptr; /* [cap][d] */
	float    *q = nullptr;           /* [cap][H hd] */
	float    *k = nullptr;           /* [cap][Hkv hd] */
	float    *v = nullptr;           /* [cap][Hkv hd] */
	float    *kc = nullptr;          /* [cap][Hkv hd]      convolved K */
	float    *vc = nullptr;          /* [cap][Hkv hd]      convolved V */
	float    *rel = nullptr;         /* [cap][H rel_dim] */
	float    *sink = nullptr;        /* [cap][H] */
	float    *gate = nullptr;        /* [cap][H hd] */
	float    *dyn_k = nullptr;       /* [cap][K Hkv]       dynamic conv taps */
	float    *dyn_v = nullptr;       /* [cap][K Hkv] */
	uint8_t  *kstage = nullptr;      /* [cap][Hkv][k_row_bytes] chunk K rows in the cache row format */
	uint8_t  *vstage = nullptr;      /* [cap][Hkv][v_row_bytes] chunk V rows in the cache row format */
	float    *att = nullptr;         /* [cap][H hd] */
	float    *o = nullptr;           /* [cap][d]           attention output projection */
	float    *o2 = nullptr;          /* [cap][d]           ... after the post-convolution */
	float    *f = nullptr;           /* [cap][d]           FFN input / final head input */
	float    *router_logits = nullptr; /* [cap][E] */
	int32_t  *ids = nullptr;         /* [cap][top_k] */
	float    *wts = nullptr;         /* [cap][top_k] */
	float    *moe_act = nullptr;     /* [cap][top_k][d_ff_expert] */
	float    *moe_out = nullptr;     /* [cap][d] */
	float    *moe_out2 = nullptr;    /* [cap][d] */
	float    *emb = nullptr;         /* [cap][d]           embedding rows before the norm */
	int32_t  *token_ids = nullptr;   /* [cap] */

	/* Token-grouped MoE prefill buffers (zero-sync counting sort + WMMA tiles) */
	uint32_t         *moe_expert_offsets = nullptr; /* [n_local + 1] */
	uint32_t         *moe_sorted_tok_idx = nullptr; /* [cap * top_k] */
	uint32_t         *moe_tok_slot_map   = nullptr; /* [cap * top_k] */
	MoeGroupTileDesc *moe_tile_map       = nullptr; /* [max_tiles] */
	uint32_t         *moe_tile_count     = nullptr; /* [1] */
	float            *moe_sorted_x       = nullptr; /* [cap * top_k * d] (aliases sorted_out) */
	uint32_t          moe_group_n_local  = 0u;
};

class Inkling2HipBackend final : public ComputeBackend {
public:
	explicit Inkling2HipBackend(const GpuRuntimeSpec &spec = hip_runtime_spec()) : spec_(spec) {}

	~Inkling2HipBackend() override
	{
		if (api_.dl) {
			(void)bind_thread();
			if (stream_ && sync_ev_)
				(void)sync();
			invalidate_graphs();
			/* Handlers release their device tables in reset(); those live in registry_pool_, which goes last. */
			quant_registry_.reset();
			free_pool(wire_pool_);
			free_pool(steer_pool_);
			free_pool(logits_pool_);
			free_pool(scratch_pool_);
			free_pool(state_pool_);
			free_pool(weight_pool_);
			free_pool(registry_pool_);
			free_pool(persist_pool_);
			if (sync_ev_) {
				(void)api_.hipEventDestroy(sync_ev_);
				sync_ev_ = nullptr;
			}
			if (stream_) {
				(void)api_.hipStreamDestroy(stream_);
				stream_ = nullptr;
			}
			if (module_) {
				(void)api_.hipModuleUnload(module_);
				module_ = nullptr;
			}
			/* The runtime library stays loaded: dlclose() after hipInit() races libhrx teardown. */
		}
	}

	int init(const std::string &lib_path, const std::string &code_path, const HipQuantOps *extra_ops,
		 void *extra_state)
	{
		extra_ops_   = extra_ops;
		extra_state_ = extra_state;
		std::string resolved = resolve_runtime_lib_path(spec_, lib_path);
		if (resolved.empty()) {
			std::fprintf(stderr,
				     "%s: could not locate %s (install %s, pass %s, or set %s / %s / %s)\n",
				     spec_.tag, spec_.lib_name,
				     (spec_.kind == BackendKind::Cuda) ? "macnv" : "macrdna",
				     spec_.lib_flag, spec_.lib_env,
				     (spec_.kind == BackendKind::Cuda) ? "MACNV_CUDA_LIB" : "MACRDNA_HIP_LIB",
				     (spec_.kind == BackendKind::Cuda) ? "MACNV_HOME" : "MACRDNA_HOME");
			return -ENODEV;
		}
		void *dl = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!dl) {
			std::fprintf(stderr, "%s: dlopen(%s) failed: %s\n",
				     spec_.tag, resolved.c_str(), dlerror());
			return -ENODEV;
		}

		HipApi api{};
		api.dl      = dl;
		api.is_cuda = (spec_.kind == BackendKind::Cuda);
		bool ok = true;
		ok &= load_sym(dl, spec_.tag, spec_.sym_init,                     api.hipInit);
		ok &= load_sym(dl, spec_.tag, spec_.sym_get_device_count,         api.hipGetDeviceCount);
		ok &= load_sym(dl, spec_.tag, spec_.sym_device_get_name,          api.hipDeviceGetName);
		(void)load_sym(dl, spec_.tag, spec_.sym_mem_get_info,             api.hipMemGetInfo, false);
		ok &= load_sym(dl, spec_.tag, spec_.sym_module_unload,            api.hipModuleUnload);
		ok &= load_sym(dl, spec_.tag, spec_.sym_module_get_function,      api.hipModuleGetFunction);
		ok &= load_sym(dl, spec_.tag, spec_.sym_module_launch_kernel,     api.hipModuleLaunchKernel);
		ok &= load_sym(dl, spec_.tag, spec_.sym_stream_create_with_flags, api.hipStreamCreateWithFlags);
		ok &= load_sym(dl, spec_.tag, spec_.sym_stream_destroy,           api.hipStreamDestroy);
		ok &= load_sym(dl, spec_.tag, spec_.sym_event_create_with_flags,  api.hipEventCreateWithFlags);
		ok &= load_sym(dl, spec_.tag, spec_.sym_event_destroy,            api.hipEventDestroy);
		ok &= load_sym(dl, spec_.tag, spec_.sym_event_record,             api.hipEventRecord);
		ok &= load_sym(dl, spec_.tag, spec_.sym_event_synchronize,        api.hipEventSynchronize);
		if (api.is_cuda) {
			ok &= load_sym(dl, spec_.tag, "cuDeviceGet",              api.cuDeviceGet);
			ok &= load_sym(dl, spec_.tag, "cuDevicePrimaryCtxRetain", api.cuDevicePrimaryCtxRetain);
			ok &= load_sym(dl, spec_.tag, "cuCtxSetCurrent",          api.cuCtxSetCurrent);
			(void)load_sym(dl, spec_.tag, "cuDeviceGetAttribute",     api.cuDeviceGetAttribute, false);
			(void)load_sym(dl, spec_.tag, "cuGetErrorName",           api.cuGetErrorName, false);
			ok &= load_sym(dl, spec_.tag, "cuMemAlloc_v2",            api.cuMemAlloc);
			ok &= load_sym(dl, spec_.tag, "cuMemFree_v2",             api.cuMemFree);
			ok &= load_sym(dl, spec_.tag, "cuMemcpyHtoDAsync_v2",     api.cuMemcpyHtoDAsync);
			ok &= load_sym(dl, spec_.tag, "cuMemcpyDtoHAsync_v2",     api.cuMemcpyDtoHAsync);
			ok &= load_sym(dl, spec_.tag, "cuMemcpyDtoDAsync_v2",     api.cuMemcpyDtoDAsync);
			ok &= load_sym(dl, spec_.tag, "cuMemsetD8Async",          api.cuMemsetD8Async);
			ok &= load_sym(dl, spec_.tag, "cuModuleLoad",             api.cuModuleLoad);
			(void)load_sym(dl, spec_.tag, "cuModuleLoadData",         api.hipModuleLoadData, false);
		} else {
			ok &= load_sym(dl, spec_.tag, "hipSetDevice",             api.hipSetDevice);
			(void)load_sym(dl, spec_.tag, "hipGetErrorName",          api.hipGetErrorName, false);
			ok &= load_sym(dl, spec_.tag, "hipMalloc",                api.hipMalloc);
			ok &= load_sym(dl, spec_.tag, "hipFree",                  api.hipFree);
			ok &= load_sym(dl, spec_.tag, "hipHostMalloc",            api.hipHostMalloc);
			ok &= load_sym(dl, spec_.tag, "hipHostGetDevicePointer",  api.hipHostGetDevicePointer);
			ok &= load_sym(dl, spec_.tag, "hipHostFree",              api.hipHostFree);
			ok &= load_sym(dl, spec_.tag, "hipMemcpyAsync",           api.hipMemcpyAsync);
			ok &= load_sym(dl, spec_.tag, "hipMemsetAsync",           api.hipMemsetAsync);
			ok &= load_sym(dl, spec_.tag, "hipModuleLoadData",        api.hipModuleLoadData);
		}
		if (!ok) {
			dlclose(dl);
			return -ENODEV;
		}

		/* From here on the library stays loaded (see the destructor). */
		hipError_t hrc = api.hipInit(0u);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "%s: %s(0) failed: %d (%s)\n",
				     spec_.tag, spec_.sym_init, hrc, err_name(api, hrc));
			return -ENODEV;
		}
		int count = 0;
		hrc = api.hipGetDeviceCount(&count);
		if (hrc != kHipSuccess || count < 1) {
			std::fprintf(stderr, "%s: %s failed: rc=%d count=%d\n",
				     spec_.tag, spec_.sym_get_device_count, hrc, count);
			return -ENODEV;
		}
		hrc = api.activate_device_0();
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "%s: %s(0) failed: %d (%s)\n",
				     spec_.tag, spec_.sym_set_device, hrc, err_name(api, hrc));
			return -EIO;
		}
		char name[128];
		std::memset(name, 0, sizeof(name));
		if (api.hipDeviceGetName(name, static_cast<int>(sizeof(name)), api.is_cuda ? api.cuda_dev : 0) == kHipSuccess &&
		    name[0] != '\0')
			device_name_ = name;
		else
			device_name_ = spec_.default_device_name;
		if (api.hipMemGetInfo) {
			size_t free_b = 0u, total_b = 0u;
			if (api.hipMemGetInfo(&free_b, &total_b) == kHipSuccess)
				total_vram_bytes_ = static_cast<uint64_t>(total_b);
		}
		api.graph = spec_.load_graph_api(dl);
		api_ = api;
		if (spec_.kind == BackendKind::Hip) {
			hip_alloc_fns_.host_malloc             = api_.hipHostMalloc;
			hip_alloc_fns_.host_get_device_pointer = api_.hipHostGetDevicePointer;
			hip_alloc_fns_.host_free               = api_.hipHostFree;
		}
		hrc = api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking);
		if (hrc != kHipSuccess || !stream_) {
			std::fprintf(stderr, "%s: %s failed: %d (%s)\n",
				     spec_.tag, spec_.sym_stream_create_with_flags, hrc, err_name(api_, hrc));
			stream_ = nullptr;
			return -EIO;
		}
		hrc = api_.hipEventCreateWithFlags(&sync_ev_, kHipEventDisableTiming);
		if (hrc != kHipSuccess || !sync_ev_) {
			std::fprintf(stderr, "%s: %s failed: %d (%s)\n",
				     spec_.tag, spec_.sym_event_create_with_flags, hrc, err_name(api_, hrc));
			sync_ev_ = nullptr;
			return -EIO;
		}

		const std::string resolved_code = resolve_code_object_path(spec_, api_, code_path);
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
		const bool is_elf = code_bytes.size() >= 64u && code_bytes[0] == 0x7Fu &&
				    code_bytes[1] == 'E' && code_bytes[2] == 'L' && code_bytes[3] == 'F';
		const bool is_clang_bundle =
			!spec_.require_elf_only &&
			code_bytes.size() >= 64u &&
			std::memcmp(code_bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		const bool is_ccob = !spec_.require_elf_only &&
				     code_bytes.size() >= 24u &&
				     std::memcmp(code_bytes.data(), "CCOB", 4u) == 0;
		if (!is_elf && !is_clang_bundle && !is_ccob) {
			std::fprintf(stderr,
				     "%s: invalid code-object header (%zu bytes) in '%s'\n",
				     spec_.tag, code_bytes.size(), resolved_code.c_str());
			return -EINVAL;
		}
		if (api_.is_cuda && api_.cuModuleLoad)
			hrc = api_.cuModuleLoad(&module_, resolved_code.c_str());
		else
			hrc = api_.hipModuleLoadData(&module_, code_bytes.data());
		if (hrc != kHipSuccess || !module_) {
			std::fprintf(stderr, "%s: module load(%s) failed: %d (%s)\n",
				     spec_.tag, resolved_code.c_str(), hrc, err_name(api_, hrc));
			module_ = nullptr;
			return -EINVAL;
		}

		int rc = resolve_kernels();
		if (rc != 0)
			return rc;

		dummy_buf_ = alloc_zero(persist_pool_, 16u);
		if (!dummy_buf_)
			return -ENOMEM;

		/*
		 * Graph decode capture is optional: a runtime or code object without it, or a failed buffer, just
		 * leaves decode eager. The DecodeStepArgs buffer stays the last allocation of creation.
		 */
		if (!spec_.graph_disabled_by_env() && api_.graph.available() && resolve_graph_kernels()) {
			d_step_args_ = alloc_zero(persist_pool_, kDecodeStepArgsBufferBytes);
			if (d_step_args_) {
				graph_cache_.init(api_.graph);
				graph_ready_ = true;
			}
		}
		return 0;
	}

	BackendKind kind() const override { return spec_.kind; }
	std::string device_name() const override { return device_name_ + " (Inkling 2)"; }
	uint64_t total_vram_bytes() const override { return total_vram_bytes_; }

	/* HIP has no Metal 4 MPP path: Auto, Scalar and Wmma are accepted, Mpp fails fast. */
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

	const struct macrdna_metal_hip_fns *hip_alloc_fns() const override
	{
		return (spec_.kind == BackendKind::Hip && api_.dl) ? &hip_alloc_fns_ : nullptr;
	}

	int bind_thread() override
	{
		if (!api_.dl)
			return -ENODEV;
		const hipError_t hrc = api_.bind_current_thread();
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "%s: bind_thread %s(0) failed: %d (%s)\n",
				     spec_.tag, spec_.sym_set_device, hrc, err_name(api_, hrc));
			return -EIO;
		}
		return 0;
	}

	int load_model(const ModelStore &store,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head,
		       const ExpertSlice &slice) override
	{
		if (!cfg.is_inkling2())
			return -EINVAL;
		if (slice.load_mtp)
			return -ENOTSUP;
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (slice.experts_only && (load_embed || load_head || !cfg.is_moe()))
			return -EINVAL;
		const uint32_t e0 = slice.exp_start;
		const uint32_t e1 = (slice.exp_end == 0xFFFFFFFFu) ? cfg.n_experts : slice.exp_end;
		if (e0 > e1 || e1 > cfg.n_experts)
			return -EINVAL;
		if (!api_.dl || !module_)
			return -ENODEV;

		uint32_t max_blocks = 0u;
		uint32_t n_bank     = 0u;
		int rc = validate_config(cfg, max_blocks, n_bank);
		if (rc != 0)
			return rc;
		rc = bind_thread();
		if (rc != 0)
			return rc;

		Inkling2LoadPlan plan{};
		plan.layer_start  = layer_start;
		plan.layer_end    = layer_end;
		plan.load_embed   = load_embed;
		plan.load_head    = load_head;
		plan.experts_only = slice.experts_only;

		Inkling2Weights w;
		std::string     err;
		rc = resolve_inkling2_weights_slice(store, cfg, plan, w, &err);
		if (rc != 0) {
			std::fprintf(stderr, "Inkling2HipBackend: %s\n", err.c_str());
			return rc;
		}

		clear_state();
		clear_scratch();
		clear_model();
		cfg_          = cfg;
		schedule_     = inkling2_visit_schedule(cfg_);
		max_blocks_   = max_blocks;
		n_bank_       = n_bank;
		layer_start_  = layer_start;
		layer_end_    = layer_end;
		has_embed_    = (!slice.experts_only && load_embed);
		has_head_     = (!slice.experts_only && load_head);
		experts_only_ = slice.experts_only;
		exp_start_    = e0;
		exp_end_      = e1;
		rc = upload_model(w);
		if (rc != 0) {
			clear_model();
			return rc;
		}
		model_loaded_ = true;
		return 0;
	}

	int alloc_state_paged(const KvPoolConfig &kv) override
	{
		if (!model_loaded_)
			return -EINVAL;
		if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots ||
		    !recurrent_state_format_is_valid_live(kv.live_state_format) ||
		    !recurrent_state_format_is_valid_cached(kv.cached_state_format))
			return -EINVAL;

		/* Configure aside: a rejected request (a KV type the head dimension cannot hold) keeps the current state and graphs. */
		Inkling2KvState fresh;
		if (!experts_only_) {
			const int crc = fresh.configure(cfg_, schedule_, layer_start_, layer_end_, kv);
			if (crc != 0)
				return crc;
			/* All 7 KvCacheType formats are validated above by Inkling2KvState::configure(). */
		}
		int rc = bind_thread();
		if (rc != 0)
			return rc;

		clear_state();
		if (experts_only_) {
			max_seq_len_ = kv.max_seq_len;
			return 0;
		}

		/* Every owned visit keeps its convolution history in the slot arena and one K / V array of 16-token blocks. */
		const uint32_t n_visits = static_cast<uint32_t>(schedule_.size());
		vstate_.assign(n_visits, {});
		uint64_t off = 0u;
		for (uint32_t v = 0u; v < n_visits; v++) {
			if (!fresh.visit(v).owned)
				continue;
			vstate_[v].conv_off = static_cast<size_t>(off);
			off += align_up(fresh.conv_bytes(), kScratchAlign);
		}
		conv_bytes_ = static_cast<size_t>(off);

		kv_k_.assign(n_visits, nullptr);
		kv_v_.assign(n_visits, nullptr);
		for (uint32_t v = 0u; v < n_visits; v++) {
			if (!fresh.visit(v).owned)
				continue;
			/* K / V rows are only read after they were written: only the convolution histories start zeroed. */
			kv_k_[v] = alloc_in(state_pool_, static_cast<size_t>(fresh.visit_k_bytes(v)));
			kv_v_[v] = alloc_in(state_pool_, static_cast<size_t>(fresh.visit_v_bytes(v)));
			if (!kv_k_[v] || !kv_v_[v]) {
				clear_state();
				return -ENOMEM;
			}
		}
		slots_.assign(kv.max_slots, nullptr);
		if (conv_bytes_ > 0u) {
			for (uint32_t s = 0u; s < kv.max_slots; s++) {
				slots_[s] = alloc_zero(state_pool_, conv_bytes_);
				if (!slots_[s]) {
					clear_state();
					return -ENOMEM;
				}
			}
		}
		if (fresh.has_pool()) {
			/* The device table starts unmapped, like the host table of a fresh pool (kInvalidKvBlock is all ones). */
			const size_t table_bytes = fresh.pool().block_table_count() * sizeof(uint32_t);
			block_table_buf_ = alloc_in(state_pool_, table_bytes);
			rc = block_table_buf_ ? memset_async(block_table_buf_, 0xFF, table_bytes) : -ENOMEM;
			if (rc != 0) {
				clear_state();
				return rc;
			}
		}
		kv_          = std::move(fresh);
		max_seq_len_ = kv.max_seq_len;
		return 0;
	}

	uint32_t max_slots() const override
	{
		return static_cast<uint32_t>(std::max<size_t>(1u, slots_.size()));
	}

	/* ---- paged KV pool surface (full-attention visits) ---- */

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		return kv_.can_reserve(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		return kv_.reserve(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		return kv_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		return kv_.match_and_pin_prefix_blocks(slot_id, token_ids, n_tokens, matched_tokens_out);
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		return kv_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		kv_.truncate_slot(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override { return kv_.stats(); }

	/* ---- prefix snapshots: per-visit K / V rows (the window tail on sliding visits) + short-convolution taps ---- */

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t /*mtp_seq_len*/,
					StateSnapshot &out) override
	{
		out = StateSnapshot{};
		if (!model_loaded_ || experts_only_ || slot_id >= slots_.size())
			return -EINVAL;
		Inkling2SnapshotPlan plan;
		int rc = kv_.plan_capture(slot_id, seq_len, spec_.snap_magic, plan);
		if (rc != 0)
			return rc;
		rc = bind_thread();
		if (rc != 0)
			return rc;

		/* The copies queue behind every forward already submitted, so they see the rows those wrote. */
		StateSnapshot snap;
		snap.seq_len = seq_len;
		snap.payload.resize(plan.layout.total_bytes);
		std::memcpy(snap.payload.data(), &plan.hdr, sizeof(plan.hdr));
		std::vector<uint8_t> stage_k, stage_v;
		for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
			rc = read_visit_snapshot(slot_id, sv, plan.layout.conv_bytes, snap.payload.data(), stage_k,
						 stage_v);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}
		rc = sync();
		if (rc != 0)
			return rc;
		out = std::move(snap);
		return 0;
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len,
					uint32_t skip_kv_blocks) override
	{
		if (!model_loaded_ || experts_only_ || slot_id >= slots_.size())
			return -EINVAL;
		/* The pool bookkeeping is host-side and the device copies queue behind the forwards already submitted. */
		Inkling2SnapshotPlan plan;
		int rc = kv_.begin_restore(slot_id, snap, spec_.snap_magic, restore_seq_len, skip_kv_blocks, plan);
		if (rc != 0)
			return rc;
		rc = bind_thread();
		if (rc != 0)
			return rc;

		std::vector<uint8_t> stage_k, stage_v;
		for (const Inkling2SnapshotVisit &sv : plan.layout.visits) {
			uint32_t pos0 = 0u, rows = 0u;
			inkling2_restore_span(sv, plan.skip_kv_blocks, pos0, rows);
			rc = write_visit_snapshot(slot_id, sv, pos0, rows, plan.layout.conv_bytes, snap.payload.data(),
						  stage_k, stage_v);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}
		return sync();
	}

	void reset_slot(uint32_t slot_id) override
	{
		invalidate_graphs();
		if (experts_only_ || slot_id >= slots_.size())
			return;
		kv_.release_slot(slot_id);
		zero_conv_history(slot_id);
	}

	void reset_state() override
	{
		invalidate_graphs();
		if (experts_only_)
			return;
		kv_.release_all();
		for (uint32_t s = 0u; s < slots_.size(); s++)
			zero_conv_history(s);
	}

	int snapshot_recurrent_state() override { return -ENOTSUP; }
	int rollback_recurrent_state() override { return -ENOTSUP; }

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (!model_loaded_ || !has_embed_ || experts_only_ || !token_ids || n_tokens == 0u)
			return -EINVAL;
		for (uint32_t t = 0u; t < n_tokens; t++) {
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
			rc = memcpy_async(s_.token_ids, host_token_ids_.data(),
					  static_cast<size_t>(n_tokens) * sizeof(int32_t),
					  kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			token_ids_pending_ = true;
		}

		rc = quant_registry_.launch_embed(quant_launch_ctx(), token_embd_,
						  n_tokens == 1u ? nullptr : s_.token_ids, s_.emb,
						  n_tokens, cfg_.d_model, single_tok_id);
		if (rc != 0)
			return rc;
		rc = k_rmsnorm(s_.emb, token_embd_norm_, s_.x, n_tokens, cfg_.d_model, cfg_.rms_eps);
		if (rc != 0)
			return rc;
		n_hidden_        = n_tokens;
		depth_visit_idx_ = 0u;
		depth_n_tokens_  = n_tokens;
		depth_cur_       = HipDepthCursor{};
		final_blocks_    = 0u;
		clear_split_state();
		return 0;
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		if (layer_start == layer_end)
			return 0;
		uint32_t v_start = 0u, v_end = 0u;
		int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
		if (rc != 0)
			return rc;
		if (slots_.empty() || slot_id >= slots_.size() || n_tokens == 0u || n_tokens > n_hidden_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (v_start > 0u && (depth_visit_idx_ != v_start || depth_n_tokens_ != n_tokens))
			return -EINVAL;

		rc = prepare_kv_blocks(v_start, v_end, slot_id, pos, n_tokens);
		if (rc != 0)
			return rc;

		/* The pass overwrites the scratch a pending expert-split visit still reads. */
		clear_split_state();
		HipDepthCursor cur = (v_start == 0u) ? HipDepthCursor{} : depth_cur_;
		const bool want_scope = scope_plan_active(scope_plan_, scope_capture_);
		if (scope_capture_active(scope_plan_, scope_capture_))
			scope_prepare_capture(*scope_plan_, *scope_capture_);
		rc = (!want_scope && graph_decode_eligible(n_tokens))
			     ? run_visit_range_graphed(slot_id, pos, v_start, v_end, cur)
			     : run_visit_range(slot_id, pos, n_tokens, 0u, v_start, v_end, cur, false,
					       want_scope ? scope_plan_ : nullptr,
					       scope_capture_);
		if (rc != 0)
			return rc;
		n_hidden_        = n_tokens;
		depth_visit_idx_ = v_end;
		depth_n_tokens_  = n_tokens;
		depth_cur_       = cur;
		final_blocks_    = (v_end == static_cast<uint32_t>(schedule_.size())) ? depth_cur_.nb : 0u;
		return 0;
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		if (n_items == 0u || layer_start == layer_end)
			return 0;
		uint32_t v_start = 0u, v_end = 0u;
		int rc = resolve_visit_range(layer_start, layer_end, v_start, v_end);
		if (rc != 0)
			return rc;
		rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (rc != 0)
			return rc;
		if (slots_.empty() || n_items > n_hidden_)
			return -EINVAL;
		if (v_start > 0u && (depth_visit_idx_ != v_start || depth_n_tokens_ != n_items))
			return -EINVAL;

		rc = prepare_kv_blocks_batched(v_start, v_end, items, n_items);
		if (rc != 0)
			return rc;

		/* The pass overwrites the scratch a pending expert-split visit still reads. */
		clear_split_state();
		bool any_scope = false;
		for (uint32_t i = 0u; i < n_items; i++) {
			const scope::ScopePlan *bplan =
				(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
			scope::ScopeStepCapture *bcap =
				(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
			if (scope_capture_active(bplan, bcap))
				scope_prepare_capture(*bplan, *bcap);
			if (scope_plan_active(bplan, bcap))
				any_scope = true;
		}
		HipDepthCursor end_cur{};
		/* One single-token pass per item over its own scratch row; a single item replays as a graph. */
		for (uint32_t i = 0u; i < n_items; i++) {
			const scope::ScopePlan *bplan =
				(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
			scope::ScopeStepCapture *bcap =
				(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
			const bool item_scope = scope_plan_active(bplan, bcap);
			HipDepthCursor row_cur = (v_start == 0u) ? HipDepthCursor{} : depth_cur_;
			rc = (!any_scope && n_items == 1u && graph_decode_eligible(1u))
				     ? run_visit_range_graphed(items[i].slot_id, items[i].pos, v_start, v_end, row_cur)
				     : run_visit_range(items[i].slot_id, items[i].pos, 1u, i, v_start, v_end, row_cur,
						       false,
						       item_scope ? bplan : nullptr,
						       item_scope ? bcap : nullptr);
			if (rc != 0)
				return rc;
			end_cur = row_cur;
		}
		n_hidden_        = n_items;
		depth_visit_idx_ = v_end;
		depth_n_tokens_  = n_items;
		depth_cur_       = end_cur;
		final_blocks_    = (v_end == static_cast<uint32_t>(schedule_.size())) ? depth_cur_.nb : 0u;
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only, float *logits_out) override
	{
		if (!model_loaded_)
			return -EINVAL;
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!logits_out || n_tokens == 0u || n_tokens > n_hidden_ || n_tokens > depth_n_tokens_ ||
		    final_blocks_ == 0u)
			return -EINVAL;
		const uint32_t first = last_token_only ? n_tokens - 1u : 0u;
		const uint32_t n_out = last_token_only ? 1u : n_tokens;
		const uint32_t vocab = cfg_.vocab_size; /* unpadded rows only */

		int rc = run_depth_head(first, n_out);
		if (rc != 0)
			return rc;

		const size_t logits_bytes = static_cast<size_t>(n_out) * vocab * sizeof(float);
		rc = ensure_logits(logits_bytes);
		if (rc != 0)
			return rc;
		rc = quant_registry_.launch_matmul(quant_launch_ctx(), s_.f, n_out, lm_head_, nullptr,
						   logits_buf_);
		if (rc != 0)
			return rc;
		const float cap = cfg_.inkling2.final_logit_softcap;
		if (cap > 0.0f) {
			rc = k_softcap(logits_buf_, static_cast<uint64_t>(n_out) * vocab, cap);
			if (rc != 0)
				return rc;
		}
		rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return sync();
	}

	/* Embedding rows: depth head and output norm of every token, before lm_head and the logit softcap. */
	int extract_last_hidden(uint32_t n_tokens, float *out_hidden) override
	{
		if (!model_loaded_)
			return -EINVAL;
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!out_hidden || n_tokens == 0u || n_tokens > n_hidden_ || n_tokens > depth_n_tokens_ ||
		    final_blocks_ == 0u)
			return -EINVAL;

		int rc = run_depth_head(0u, n_tokens);
		if (rc != 0)
			return rc;
		rc = memcpy_async(out_hidden, s_.f, static_cast<size_t>(n_tokens) * cfg_.d_model * sizeof(float),
				  kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return sync();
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
		if (!model_loaded_ || !res_rows || !d_model_out || n_rows == 0u)
			return -EINVAL;
		std::memcpy(d_model_out, res_rows,
			    static_cast<size_t>(n_rows) * cfg_.d_model * sizeof(float));
		return 0;
	}

	int project_hidden_to_logits(const float *d_model_rows,
				     uint32_t n_rows,
				     float *logits_out) override
	{
		if (!has_head_ || experts_only_)
			return -ENOTSUP;
		if (!model_loaded_ || !d_model_rows || !logits_out || n_rows == 0u ||
		    !output_norm_ || !lm_head_.valid())
			return -EINVAL;
		const uint32_t d     = cfg_.d_model;
		const uint32_t vocab = cfg_.vocab_size;
		if (d == 0u || vocab == 0u)
			return -EINVAL;
		if (s_.cap == 0u || !s_.o || !s_.f) {
			const int rc = ensure_scratch(1u);
			if (rc != 0)
				return rc;
		}
		const uint32_t max_chunk = std::max<uint32_t>(1u, s_.cap);
		const float    cap       = cfg_.inkling2.final_logit_softcap;
		for (uint32_t row0 = 0u; row0 < n_rows; row0 += max_chunk) {
			const uint32_t chunk        = std::min(max_chunk, n_rows - row0);
			const size_t   in_bytes     = static_cast<size_t>(chunk) * d * sizeof(float);
			const size_t   logits_bytes = static_cast<size_t>(chunk) * vocab * sizeof(float);
			int rc = ensure_logits(logits_bytes);
			if (rc != 0)
				return rc;
			rc = memcpy_async(s_.o, d_model_rows + static_cast<size_t>(row0) * d,
					  in_bytes, kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = k_rmsnorm(s_.o, output_norm_, s_.f, chunk, d, cfg_.rms_eps);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = quant_registry_.launch_matmul(quant_launch_ctx(), s_.f, chunk, lm_head_,
							   nullptr, logits_buf_);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			if (cap > 0.0f) {
				rc = k_softcap(logits_buf_, static_cast<uint64_t>(chunk) * vocab, cap);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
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

	/* Depth mix of the final residual stream with every block state, with fused output RMSNorm, into s_.f. */
	int run_depth_head(uint32_t first, uint32_t n_out)
	{
		const uint32_t d = cfg_.d_model;
		return k_mix(s_.blocks + static_cast<size_t>(first) * d, blk_stride(), final_blocks_,
			     s_.x + static_cast<size_t>(first) * d, output_res_query_, output_norm_,
			     s_.f, 0u, n_out, 1u, d, kMixNormEps, cfg_.rms_eps);
	}

	/*
	 * Zero-copy / host-staged Inkling2BoundaryState transport for visit-aware layer-split:
	 * serializes Inkling2BoundaryHeader + x + blk[0..nb) + optional prelude_x
	 * + optional (bank[0..n_bank) + bank_out), matching Inkling2CpuBackend byte-for-byte.
	 */
	int write_hidden_to_shared(macrdna_metal_buf_t *shared,
				   size_t byte_offset,
				   uint32_t n_tokens,
				   bool wire_f32) override
	{
		if (!model_loaded_ || !shared || n_tokens == 0u || experts_only_ || schedule_.empty())
			return -EINVAL;
		if (n_tokens > n_hidden_ || depth_n_tokens_ != n_tokens || !s_.base)
			return -EINVAL;
		/* An open expert-split visit has run the attention half of a visit the cursor does not yet include. */
		if (split_visit_ != 0xFFFFFFFFu)
			return -EINVAL;
		if ((byte_offset & 3u) != 0u)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		Inkling2BoundaryHeader hdr{};
		hdr.magic         = kInkling2BoundaryMagic;
		hdr.version       = kInkling2BoundaryVersion;
		hdr.n_tokens      = n_tokens;
		hdr.d_model       = cfg_.d_model;
		hdr.nb            = depth_cur_.nb;
		hdr.n_bank        = depth_cur_.has_bank ? depth_cur_.n_bank : 0u;
		hdr.has_prelude_x = depth_cur_.has_prelude_x ? 1u : 0u;
		hdr.has_bank      = depth_cur_.has_bank ? 1u : 0u;
		hdr.wire_f32      = wire_f32 ? 1u : 0u;
		hdr.visit_idx     = depth_visit_idx_;

		const size_t total_bytes = inkling2_boundary_state_bytes(
			hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank,
			depth_cur_.has_prelude_x, depth_cur_.has_bank, wire_f32);
		if (total_bytes == 0u || byte_offset > info.size || total_bytes > info.size - byte_offset)
			return -EINVAL;

		const size_t nd           = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t tensor_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		size_t       cur_off      = byte_offset + sizeof(hdr);

		std::memcpy(static_cast<uint8_t *>(info.cpu_ptr) + byte_offset, &hdr, sizeof(hdr));

		auto emit = [&](const float *dev_ptr) -> int {
			int erc = enqueue_export_f32_to_shared(const_cast<float *>(dev_ptr), nd, info, cur_off, wire_f32);
			cur_off += tensor_bytes;
			return erc;
		};

		rc = emit(s_.x);
		for (uint32_t b = 0u; rc == 0 && b < hdr.nb; b++)
			rc = emit(s_.blocks + static_cast<size_t>(b) * blk_stride());
		if (rc == 0 && depth_cur_.has_prelude_x)
			rc = emit(s_.prelude_x);
		if (rc == 0 && depth_cur_.has_bank) {
			for (uint32_t b = 0u; rc == 0 && b < hdr.n_bank; b++)
				rc = emit(s_.bank + static_cast<size_t>(b) * blk_stride());
			if (rc == 0)
				rc = emit(s_.bank_out);
		}
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return sync();
	}

	int read_hidden_from_shared(macrdna_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!model_loaded_ || !shared || n_tokens == 0u || experts_only_ || schedule_.empty())
			return -EINVAL;
		if ((byte_offset & 3u) != 0u)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;
		if (byte_offset > info.size || sizeof(Inkling2BoundaryHeader) > info.size - byte_offset)
			return -EINVAL;

		Inkling2BoundaryHeader hdr{};
		std::memcpy(&hdr, static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset, sizeof(hdr));
		if (hdr.magic != kInkling2BoundaryMagic ||
		    hdr.version != kInkling2BoundaryVersion ||
		    hdr.n_tokens != n_tokens ||
		    hdr.d_model != cfg_.d_model ||
		    hdr.wire_f32 != (wire_f32 ? 1u : 0u) ||
		    hdr.has_prelude_x > 1u ||
		    hdr.has_bank > 1u ||
		    hdr.visit_idx > static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;

		const bool has_prelude_x = (hdr.has_prelude_x != 0u);
		const bool has_bank      = (hdr.has_bank != 0u);

		/* The packet carries exactly the state a backend holds before the visit it names. */
		uint32_t exp_nb = 0u, exp_n_bank = 0u;
		bool     exp_has_prelude_x = false, exp_has_bank = false;
		if (inkling2_expected_boundary_shape(cfg_, hdr.visit_idx, exp_nb, exp_n_bank,
						     exp_has_prelude_x, exp_has_bank) != 0)
			return -EINVAL;
		if (hdr.nb != exp_nb || hdr.n_bank != exp_n_bank ||
		    has_prelude_x != exp_has_prelude_x || has_bank != exp_has_bank)
			return -EINVAL;
		const size_t total_bytes   = inkling2_boundary_state_bytes(
			hdr.n_tokens, hdr.d_model, hdr.nb, hdr.n_bank,
			has_prelude_x, has_bank, wire_f32);
		if (total_bytes == 0u || total_bytes > info.size - byte_offset)
			return -EINVAL;

		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		const size_t nd           = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t tensor_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		size_t       cur_off      = byte_offset + sizeof(hdr);

		auto recv = [&](float *dev_ptr) -> int {
			int irc = enqueue_import_f32_from_shared(info, cur_off, dev_ptr, nd, wire_f32);
			cur_off += tensor_bytes;
			return irc;
		};

		rc = recv(s_.x);
		for (uint32_t b = 0u; rc == 0 && b < hdr.nb; b++)
			rc = recv(s_.blocks + static_cast<size_t>(b) * blk_stride());
		if (rc == 0 && has_prelude_x)
			rc = recv(s_.prelude_x);
		if (rc == 0 && has_bank) {
			for (uint32_t b = 0u; rc == 0 && b < hdr.n_bank; b++)
				rc = recv(s_.bank + static_cast<size_t>(b) * blk_stride());
			if (rc == 0)
				rc = recv(s_.bank_out);
		}
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;

		n_hidden_                = n_tokens;
		depth_visit_idx_         = hdr.visit_idx;
		depth_n_tokens_          = n_tokens;
		depth_cur_.nb            = hdr.nb;
		depth_cur_.n_bank        = hdr.n_bank;
		depth_cur_.has_prelude_x = has_prelude_x;
		depth_cur_.has_bank      = has_bank;
		final_blocks_            = (hdr.visit_idx == static_cast<uint32_t>(schedule_.size())) ? hdr.nb : 0u;
		clear_split_state();
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Dual-GPU MoE expert-split primitives (visit-indexed)               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin_slot(uint32_t visit,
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
		if (out_remote_active)
			*out_remote_active = 0u;
		clear_split_state();
		if (!model_loaded_ || experts_only_ || schedule_.empty() || !shared || !out_remote_active ||
		    n_tokens == 0u || n_tokens > n_hidden_ || slot_id >= slots_.size())
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (depth_visit_idx_ != visit || depth_n_tokens_ != n_tokens)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = validate_split_moe_shared(shared, n_tokens, in_offset, route_offset, wire_f32, info);
		if (rc != 0)
			return rc;
		rc = prepare_kv_blocks(visit, visit + 1u, slot_id, pos, n_tokens);
		if (rc != 0)
			return rc;

		HipDepthCursor cur = (visit == 0u) ? HipDepthCursor{} : depth_cur_;
		bool has_msgs = false;
		rc = prepare_visit_boundary(cur, visit, n_tokens, 0u, has_msgs);
		if (rc != 0)
			return rc;
		const bool want_scope = scope_plan_active(scope_plan_, scope_capture_);
		if (scope_capture_active(scope_plan_, scope_capture_)) {
			scope_prepare_capture(*scope_plan_, *scope_capture_);
			if ((scope_plan_->flags & scope::kScopeCaptureWrites) != 0u) {
				const uint32_t d = cfg_.d_model;
				split_pre_hidden_.resize(d);
				rc = memcpy_async(split_pre_hidden_.data(),
						  s_.x + static_cast<size_t>(n_tokens - 1u) * d,
						  static_cast<size_t>(d) * sizeof(float),
						  kHipMemcpyDeviceToHost);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				rc = sync();
				if (rc != 0)
					return rc;
			}
		}
		rc = run_visit_pre_moe(slot_id, pos, n_tokens, 0u, visit, cur.nb, has_msgs, false,
				       want_scope ? scope_plan_ : nullptr,
				       scope_capture_,
				       split_pre_hidden_.empty() ? nullptr : split_pre_hidden_.data());
		if (rc != 0)
			return rc;
		n_hidden_ = n_tokens;

		split_depth_cur_ = cur;
		split_batched_   = false;
		split_slot_id_ = slot_id;
		split_pos_     = pos;
		split_batch_items_.clear();
		return finish_split_moe_route(visit, phys, n_tokens, remote_exp_start, remote_exp_end,
					      info, in_offset, route_offset, wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_batched(uint32_t visit,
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
		if (n_items == 0u)
			return 0;
		clear_split_state();
		if (!model_loaded_ || experts_only_ || schedule_.empty() || !shared || !out_remote_active ||
		    slots_.empty())
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;
		int rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (rc != 0)
			return rc;
		if (n_items > n_hidden_ || depth_visit_idx_ != visit || depth_n_tokens_ != n_items)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		rc = validate_split_moe_shared(shared, n_items, in_offset, route_offset, wire_f32, info);
		if (rc != 0)
			return rc;
		rc = prepare_kv_blocks_batched(visit, visit + 1u, items, n_items);
		if (rc != 0)
			return rc;

		bool any_writes = false;
		for (uint32_t i = 0u; i < n_items; i++) {
			const scope::ScopePlan *bplan =
				(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
			scope::ScopeStepCapture *bcap =
				(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
			if (scope_capture_active(bplan, bcap)) {
				scope_prepare_capture(*bplan, *bcap);
				if ((bplan->flags & scope::kScopeCaptureWrites) != 0u)
					any_writes = true;
			}
		}
		if (any_writes) {
			const size_t elems = static_cast<size_t>(n_items) * cfg_.d_model;
			split_pre_hidden_.assign(elems, 0.0f);
		}

		HipDepthCursor end_cur{};
		for (uint32_t i = 0u; i < n_items; i++) {
			const scope::ScopePlan *bplan =
				(i < scope_batch_plans_.size()) ? scope_batch_plans_[i] : nullptr;
			scope::ScopeStepCapture *bcap =
				(i < scope_batch_captures_.size()) ? scope_batch_captures_[i] : nullptr;
			const bool item_scope = scope_plan_active(bplan, bcap);
			HipDepthCursor row_cur = (visit == 0u) ? HipDepthCursor{} : depth_cur_;
			bool has_msgs = false;
			rc = prepare_visit_boundary(row_cur, visit, 1u, i, has_msgs);
			if (rc != 0)
				return rc;
			const float *h_before_row = nullptr;
			if (scope_capture_active(bplan, bcap) && (bplan->flags & scope::kScopeCaptureWrites) != 0u) {
				const uint32_t d    = cfg_.d_model;
				const size_t   off  = static_cast<size_t>(i) * d;
				float         *dst  = split_pre_hidden_.data() + off;
				rc = memcpy_async(dst, s_.x + off, static_cast<size_t>(d) * sizeof(float),
						  kHipMemcpyDeviceToHost);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				rc = sync();
				if (rc != 0)
					return rc;
				h_before_row = dst;
			}
			rc = run_visit_pre_moe(items[i].slot_id, items[i].pos, 1u, i, visit, row_cur.nb, has_msgs,
					       false, item_scope ? bplan : nullptr, item_scope ? bcap : nullptr,
					       h_before_row);
			if (rc != 0)
				return rc;
			end_cur = row_cur;
		}
		n_hidden_ = n_items;

		split_depth_cur_ = end_cur;
		split_batched_   = true;
		split_slot_id_ = 0u;
		split_batch_items_.assign(items, items + n_items);
		return finish_split_moe_route(visit, phys, n_items, remote_exp_start, remote_exp_end,
					      info, in_offset, route_offset, wire_f32, out_remote_active);
	}

	int run_layer_split_moe_local(uint32_t visit, uint32_t n_tokens) override
	{
		if (!model_loaded_ || experts_only_ || visit != split_visit_ || n_tokens != split_n_tokens_)
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;
		const int rc = run_moe_local_experts(layers_[phys], n_tokens, s_.f, s_.ids, s_.wts, s_.moe_act,
						     s_.moe_out);
		if (rc != 0)
			return rc;
		split_local_ready_ = true;
		return 0;
	}

	int run_layer_split_moe_finish(uint32_t visit,
				       uint32_t n_tokens,
				       macrdna_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
		if (!model_loaded_ || experts_only_ || visit != split_visit_ || n_tokens != split_n_tokens_ ||
		    !split_local_ready_)
			return -EINVAL;
		if (visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		const uint32_t d  = cfg_.d_model;
		const size_t   nd = static_cast<size_t>(n_tokens) * d;
		if (has_remote) {
			if (!shared || nd > std::numeric_limits<uint32_t>::max())
				return -EINVAL;
			struct macrdna_metal_buf_info info{};
			int rc = macrdna_metal_buf_get_info(shared, &info);
			if (rc != 0)
				return rc;
			const size_t out_bytes = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
			if (out_offset > info.size || out_bytes > info.size - out_offset)
				return -EINVAL;
			if (wire_f32 && (out_offset & 3u) != 0u)
				return -EINVAL;
			if (!wire_f32 && (out_offset & 1u) != 0u)
				return -EINVAL;

			if (info.r9700_gpuva != 0u) {
				if (wire_f32) {
					const auto *src_dev = reinterpret_cast<const float *>(
						static_cast<uintptr_t>(info.r9700_gpuva + out_offset));
					rc = launch(fn_add_residual_, grid_for(nd, kEltBlock), 1u, kEltBlock,
						    s_.moe_out, src_dev, static_cast<uint32_t>(nd));
				} else {
					const auto *src_base = reinterpret_cast<const uint16_t *>(
						static_cast<uintptr_t>(info.r9700_gpuva));
					rc = launch(fn_add_f16_, grid_for(nd, kEltBlock), 1u, kEltBlock,
						    src_base, s_.moe_out, static_cast<uint64_t>(out_offset >> 1),
						    static_cast<uint32_t>(nd));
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
					rc = launch(fn_add_residual_, grid_for(nd, kEltBlock), 1u, kEltBlock,
						    s_.moe_out, static_cast<const float *>(wire_f16_buf_),
						    static_cast<uint32_t>(nd));
				} else {
					rc = launch(fn_add_f16_, grid_for(nd, kEltBlock), 1u, kEltBlock,
						    static_cast<const uint16_t *>(wire_f16_buf_), s_.moe_out,
						    static_cast<uint64_t>(0u), static_cast<uint32_t>(nd));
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

		const HipInkLayer   &lw  = layers_[phys];
		const HipVisitState &vs  = vstate_[visit];
		const uint32_t       kvd = cfg_.n_kv_heads * cfg_.head_dim;
		const uint32_t       K   = cfg_.inkling2.shortconv_kernel;
		const uint32_t       P   = K - 1u;
		const size_t ffn_hist_off = (2u * static_cast<size_t>(kvd) + d) * P;
		int rc = 0;
		if (!split_batched_) {
			auto  *arena = static_cast<uint8_t *>(slots_[split_slot_id_]);
			float *hist  = reinterpret_cast<float *>(arena + vs.conv_off) + ffn_hist_off;
			rc = k_conv(s_.moe_out, lw.ffn_post_conv, nullptr, hist, s_.moe_out2, n_tokens, d, K, 0u);
		} else {
			for (uint32_t i = 0u; i < n_tokens && rc == 0; i++) {
				auto  *arena = static_cast<uint8_t *>(slots_[split_batch_items_[i].slot_id]);
				float *hist  = reinterpret_cast<float *>(arena + vs.conv_off) + ffn_hist_off;
				rc = k_conv(s_.moe_out + static_cast<size_t>(i) * d, lw.ffn_post_conv, nullptr,
					    hist, s_.moe_out2 + static_cast<size_t>(i) * d, 1u, d, K, 0u);
			}
		}
		if (rc == 0)
			rc = k_residual_merge(s_.x, s_.moe_out2, static_cast<uint32_t>(nd), 0u);
		if (rc != 0)
			return rc;
		if (!split_batched_) {
			if (scope_plan_ && !scope_plan_->steer_ops.empty()) {
				rc = scope_apply_steering_slot(visit, split_pos_, 0u, n_tokens, *scope_plan_);
				if (rc != 0)
					return rc;
			}
			if (scope_capture_active(scope_plan_, scope_capture_) && n_tokens > 0u &&
			    ((scope_plan_->flags & scope::kScopeCaptureWrites) != 0u ||
			     scope_wants_lens_for_visit(visit, *scope_plan_))) {
				std::vector<float> h_after(d);
				rc = memcpy_async(h_after.data(),
						  s_.x + static_cast<size_t>(n_tokens - 1u) * d,
						  static_cast<size_t>(d) * sizeof(float),
						  kHipMemcpyDeviceToHost);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				rc = sync();
				if (rc != 0)
					return rc;
				scope_record_writes_and_lens(
					visit, split_pre_hidden_.empty() ? nullptr : split_pre_hidden_.data(),
					h_after.data(), *scope_plan_, *scope_capture_);
			}
		} else {
			rc = scope_apply_steering_batched(visit, split_batch_items_.data(), n_tokens);
			if (rc != 0)
				return rc;
			const size_t lim = std::min<size_t>(
				n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
			bool need_after = false;
			for (size_t i = 0u; i < lim; i++) {
				if (scope_capture_active(scope_batch_plans_[i], scope_batch_captures_[i]) &&
				    ((scope_batch_plans_[i]->flags & scope::kScopeCaptureWrites) != 0u ||
				     scope_wants_lens_for_visit(visit, *scope_batch_plans_[i]))) {
					need_after = true;
					break;
				}
			}
			if (need_after) {
				std::vector<float> h_after(nd);
				rc = memcpy_async(h_after.data(), s_.x,
						  nd * sizeof(float), kHipMemcpyDeviceToHost);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				rc = sync();
				if (rc != 0)
					return rc;
				for (size_t i = 0u; i < lim; i++) {
					if (!scope_capture_active(scope_batch_plans_[i], scope_batch_captures_[i]))
						continue;
					const size_t t_off = i * d;
					const float *h_before =
						(split_pre_hidden_.size() >= t_off + d)
							? (split_pre_hidden_.data() + t_off)
							: nullptr;
					scope_record_writes_and_lens(visit, h_before, h_after.data() + t_off,
								     *scope_batch_plans_[i],
								     *scope_batch_captures_[i]);
				}
			}
		}
		const uint32_t next_v = visit + 1u;
		depth_visit_idx_      = next_v;
		depth_cur_            = split_depth_cur_;
		prune_dead_loop_state(depth_cur_, next_v);
		if (next_v == static_cast<uint32_t>(schedule_.size()))
			final_blocks_ = depth_cur_.nb;
		clear_split_state();
		return 0;
	}

	int run_moe_experts_from_shared(uint32_t visit,
					uint32_t n_tokens,
					macrdna_metal_buf_t *shared,
					size_t in_offset,
					size_t route_offset,
					size_t out_offset,
					bool wire_f32) override
	{
		if (!model_loaded_ || !shared || n_tokens == 0u || schedule_.empty() ||
		    visit >= static_cast<uint32_t>(schedule_.size()))
			return -EINVAL;
		const uint32_t phys = schedule_[visit].layer;
		if (phys < layer_start_ || phys >= layer_end_)
			return -EINVAL;

		struct macrdna_metal_buf_info info{};
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;

		const uint32_t d           = cfg_.d_model;
		const uint32_t top_k       = cfg_.n_experts_used;
		const size_t   nd          = static_cast<size_t>(n_tokens) * d;
		const size_t   io_bytes    = nd * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t   total_tk    = static_cast<size_t>(n_tokens) * top_k;
		const size_t   route_bytes = sizeof(MoeRouteHeader) +
					     total_tk * (sizeof(int32_t) + sizeof(float));

		if (in_offset > info.size || io_bytes > info.size - in_offset ||
		    out_offset > info.size || io_bytes > info.size - out_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if ((route_offset & 3u) != 0u)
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

		/* The experts overwrite the scratch a pending expert-split visit of this backend still reads. */
		clear_split_state();
		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;
		if (moe_wts_pending_) {
			rc = sync();
			if (rc != 0)
				return rc;
		}

		const HipInkLayer &lw = layers_[phys];
		host_moe_ids_.resize(total_tk);
		host_moe_weights_.resize(total_tk);
		std::memcpy(host_moe_ids_.data(), rp + sizeof(hdr), total_tk * sizeof(int32_t));
		std::memcpy(host_moe_weights_.data(), rp + sizeof(hdr) + total_tk * sizeof(int32_t),
			    total_tk * sizeof(float));
		if (!lw.down_scale_is_ones) {
			for (size_t i = 0u; i < total_tk; i++) {
				const int32_t eid = host_moe_ids_[i];
				if (eid >= 0 && static_cast<uint32_t>(eid) < lw.host_down_scale.size())
					host_moe_weights_[i] *= lw.host_down_scale[static_cast<uint32_t>(eid)];
			}
		}

		rc = memcpy_async(s_.ids, host_moe_ids_.data(), total_tk * sizeof(int32_t),
				  kHipMemcpyHostToDevice);
		if (rc == 0)
			rc = memcpy_async(s_.wts, host_moe_weights_.data(), total_tk * sizeof(float),
					  kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		moe_wts_pending_ = true;

		rc = enqueue_import_f32_from_shared(info, in_offset, s_.f, nd, wire_f32);
		if (rc == 0)
			rc = run_moe_local_experts(lw, n_tokens, s_.f, s_.ids, s_.wts, s_.moe_act, s_.moe_out);
		if (rc == 0)
			rc = enqueue_export_f32_to_shared(s_.moe_out, nd, info, out_offset, wire_f32);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		return sync();
	}

	size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
	int export_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override
	{
		return -ENOTSUP;
	}
	int import_layer_state_slot(uint32_t, uint32_t, uint32_t, uint32_t, macrdna_metal_buf_t *,
	                            size_t) override
	{
		return -ENOTSUP;
	}

	int sync() override
	{
		if (!api_.dl || !stream_ || !sync_ev_)
			return -ENODEV;
		if (!stream_dirty_)
			return 0;
		hipError_t hrc = api_.hipEventRecord(sync_ev_, stream_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipEventRecord failed: %d (%s)\n",
				     hrc, err_name(api_, hrc));
			return -EIO;
		}
		hrc = api_.hipEventSynchronize(sync_ev_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipEventSynchronize failed: %d (%s)\n",
				     hrc, err_name(api_, hrc));
			return -EIO;
		}
		stream_dirty_        = false;
		token_ids_pending_   = false;
		moe_wts_pending_     = false;
		step_args_pending_   = false;
		block_table_pending_ = false;
		steer_pending_       = false;
		return 0;
	}

private:
	/* ------------------------------------------------------------------ */
	/* HIP runtime helpers                                                */
	/* ------------------------------------------------------------------ */

	struct DevPool {
		std::vector<void *> ptrs;
	};

	static const char *err_name(const HipApi &api, hipError_t err)
	{
		if (api.is_cuda && api.cuGetErrorName) {
			const char *s = nullptr;
			if (api.cuGetErrorName(err, &s) == kHipSuccess && s)
				return s;
		} else if (api.hipGetErrorName) {
			const char *s = api.hipGetErrorName(err);
			if (s)
				return s;
		}
		return "gpuError";
	}

	/* Every device allocation belongs to exactly one pool so a failed phase frees all of it. */
	void *alloc_in(DevPool &pool, size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		void *ptr = nullptr;
		const hipError_t hrc = api_.malloc_dev(&ptr, bytes);
		if (hrc != kHipSuccess || !ptr) {
			std::fprintf(stderr, "Inkling2HipBackend: hipMalloc(%zu) failed: %d (%s)\n",
				     bytes, hrc, err_name(api_, hrc));
			return nullptr;
		}
		pool.ptrs.push_back(ptr);
		return ptr;
	}

	void *alloc_zero(DevPool &pool, size_t bytes)
	{
		void *ptr = alloc_in(pool, bytes);
		if (!ptr)
			return nullptr;
		if (memset_async(ptr, 0, bytes) != 0)
			return nullptr; /* stays in the pool; freed with it */
		return ptr;
	}

	/*
	 * Drains in-flight work first: nothing may still read a buffer that is about to be freed. A failed
	 * drain is dropped here (destructor, load and state teardown); the growth paths that run while a
	 * forward may be in flight call sync() themselves and propagate its result before freeing.
	 */
	void free_pool(DevPool &pool)
	{
		if (pool.ptrs.empty())
			return;
		(void)sync();
		for (void *p : pool.ptrs)
			(void)api_.free_dev(p);
		pool.ptrs.clear();
	}

	/* Releases one allocation of `pool`; a pointer the pool does not own is never handed to hipFree. */
	void free_one(DevPool &pool, void *ptr)
	{
		if (!ptr)
			return;
		const auto it = std::find(pool.ptrs.begin(), pool.ptrs.end(), ptr);
		if (it == pool.ptrs.end())
			return;
		(void)sync(); /* teardown-only drain: a failed one is dropped like in free_pool() */
		pool.ptrs.erase(it);
		(void)api_.free_dev(ptr);
	}

	int memcpy_async(void *dst, const void *src, size_t bytes, int kind) const
	{
		if (bytes == 0u)
			return 0;
		const hipError_t hrc = api_.memcpy_async(dst, src, bytes, kind, stream_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipMemcpyAsync(bytes=%zu, kind=%d) failed: %d (%s)\n",
				     bytes, kind, hrc, err_name(api_, hrc));
			return -EIO;
		}
		stream_dirty_ = true;
		return 0;
	}

	int memset_async(void *dst, int value, size_t bytes) const
	{
		if (bytes == 0u)
			return 0;
		const hipError_t hrc = api_.memset_async(dst, value, bytes, stream_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipMemsetAsync(bytes=%zu) failed: %d (%s)\n",
				     bytes, hrc, err_name(api_, hrc));
			return -EIO;
		}
		stream_dirty_ = true;
		return 0;
	}

	/*
	 * Single device allocation in R9700 GDDR6, streamed H2D in <= 128 MiB synchronized chunks so
	 * large expert weight planes stay within Apple's DART staging window. The host source can be
	 * released as soon as this returns.
	 */
	int upload_raw(DevPool &pool, const void *data, size_t bytes, void *&out_ptr)
	{
		out_ptr = nullptr;
		if (!data || bytes == 0u)
			return -EINVAL;
		void *ptr = alloc_in(pool, bytes);
		if (!ptr)
			return -ENOMEM;
		auto       *dst = static_cast<uint8_t *>(ptr);
		const auto *src = static_cast<const uint8_t *>(data);
		size_t      off = 0u;
		while (off < bytes) {
			const size_t chunk = std::min(bytes - off, kInk2H2DChunkBytes);
			int rc = memcpy_async(dst + off, src + off, chunk, kHipMemcpyHostToDevice);
			if (rc == 0)
				rc = sync();
			else
				(void)sync();
			if (rc != 0) {
				free_one(pool, ptr);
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
		const hipError_t hrc = api_.hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz,
								  shared_bytes, stream_, params, nullptr);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipModuleLaunchKernel failed: %d (%s)\n",
				     hrc, err_name(api_, hrc));
			return -EIO;
		}
		stream_dirty_ = true;
		return 0;
	}

	/* Every argument must have exactly the kernel parameter's type (u32 / u64 / f32 / pointer). */
	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx, Args... args) const
	{
		void *params[] = { static_cast<void *>(&args)... };
		return launch_kernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, params);
	}

	/* ------------------------------------------------------------------ */
	/* HIP Graph decode capture                                           */
	/* ------------------------------------------------------------------ */

	/*
	 * A single-token decode step replays as one graph: every kernel in it is a static launch, and the
	 * two position-dependent ones (fused Q / K / R / V commit, attention) read DecodeStepArgs.
	 */
	bool graph_decode_eligible(uint32_t n_tokens) const { return graph_ready_ && graph_requested_ && n_tokens == 1u; }

	/*
	 * A depth cursor as one word (block counts stay far below 256): the start shape of a graph key and
	 * the end state a replay restores.
	 */
	static uint32_t pack_depth_cursor(const HipDepthCursor &c)
	{
		return (c.nb & 0xFFu) | ((c.n_bank & 0xFFu) << 8) | (c.has_prelude_x ? (1u << 16) : 0u) |
		       (c.has_bank ? (1u << 17) : 0u);
	}

	static HipDepthCursor unpack_depth_cursor(uint64_t word)
	{
		HipDepthCursor c{};
		c.nb            = static_cast<uint32_t>(word & 0xFFu);
		c.n_bank        = static_cast<uint32_t>((word >> 8) & 0xFFu);
		c.has_prelude_x = ((word >> 16) & 1u) != 0u;
		c.has_bank      = ((word >> 17) & 1u) != 0u;
		return c;
	}

	/* Uploads the step's DecodeStepArgs: an ordinary async copy, never part of a recording. */
	int upload_step_args(uint32_t pos, uint32_t slot_id)
	{
		if (step_args_pending_) {
			int rc = sync();
			if (rc != 0)
				return rc;
		}
		h_step_args_ = DecodeStepArgs{pos, pos + 1u, slot_id, 0u, pos};
		int rc = memcpy_async(d_step_args_, &h_step_args_, sizeof(h_step_args_), kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		step_args_pending_ = true;
		return 0;
	}

	/*
	 * One single-token decode step of a visit range through the graph cache: DecodeStepArgs go to the
	 * device first, then the whole forward replays as one graph, recorded by the first step with this
	 * key. Without a usable graph the cache runs the same indirect kernels eagerly. `cur` is the depth
	 * cursor before the range on entry and after it on return; a replay restores the end state the
	 * recording left.
	 */
	int run_visit_range_graphed(uint32_t slot, uint32_t pos, uint32_t v_start, uint32_t v_end,
				    HipDepthCursor &cur)
	{
		int rc = upload_step_args(pos, slot);
		if (rc != 0)
			return rc;

		HipGraphKey key{};
		key.v_start     = v_start;
		key.v_end       = v_end;
		key.slot_id     = slot;
		key.matmul_path = static_cast<uint32_t>(active_matmul_path());
		key.kv_gen      = graph_gen_;
		key.shape       = pack_depth_cursor(cur);

		/* A recording starts from an idle stream. */
		if (stream_dirty_ && graph_cache_.needs_capture(key)) {
			rc = sync();
			if (rc != 0)
				return rc;
		}

		uint64_t end_state = 0u;
		struct Step {
			Inkling2HipBackend   *self;
			uint32_t              slot;
			uint32_t              pos;
			uint32_t              v_start;
			uint32_t              v_end;
			const HipDepthCursor *start;
			uint64_t             *end_state;
		} step{this, slot, pos, v_start, v_end, &cur, &end_state};
		rc = graph_cache_.run_or_capture(key, stream_, [&step]() {
			HipDepthCursor c = *step.start; /* a retry restarts from the same cursor */
			const int      r = step.self->run_visit_range(step.slot, step.pos, 1u, 0u, step.v_start,
								      step.v_end, c, true);
			if (r == 0)
				*step.end_state = pack_depth_cursor(c);
			return r;
		}, nullptr, &end_state);
		stream_dirty_ = true; /* a replay leaves work on the stream */
		if (rc != 0)
			return rc;
		cur = unpack_depth_cursor(end_state);
		return 0;
	}

	/*
	 * Destroys every cached graph. A graph freezes buffer and weight pointers, kernel choices and the
	 * slot / visit range it ran, so it cannot outlive a change to any of them.
	 */
	void invalidate_graphs()
	{
		graph_gen_++;
		if (graph_cache_.size() != 0u)
			(void)sync(); /* a replay in flight may still read what is about to change */
		graph_cache_.invalidate_all();
	}

	static bool is_cuda_symbol_missing(hipError_t hrc, hipFunction_t fn)
	{
		if (hrc == kHipSuccess && !fn)
			return true;
		return hrc == -ENOENT || hrc == -EINVAL || hrc == -ENOTSUP || hrc == -EOPNOTSUPP ||
		       hrc == 1 || hrc == 500;
	}

	int get_kernel(const char *name, hipFunction_t &out, bool optional = false)
	{
		const hipError_t hrc = api_.hipModuleGetFunction(&out, module_, name);
		if (hrc != kHipSuccess || !out) {
			out = nullptr;
			if (optional && spec_.kind == BackendKind::Cuda && is_cuda_symbol_missing(hrc, out))
				return -ENOTSUP;
			std::fprintf(stderr, "%s: %s('%s') failed: %d (%s)\n",
				     spec_.tag, spec_.sym_module_get_function, name, hrc, err_name(api_, hrc));
			if (hrc < 0 && hrc != -ENOTSUP)
				return hrc;
			return -EINVAL;
		}
		return 0;
	}

	static int get_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		return static_cast<Inkling2HipBackend *>(ctx)->get_kernel(name, out, false);
	}

	static int get_optional_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		return static_cast<Inkling2HipBackend *>(ctx)->get_kernel(name, out, true);
	}

	static int launch_kernel_thunk(void *ctx,
				       hipFunction_t fn,
				       unsigned int gx, unsigned int gy, unsigned int gz,
				       unsigned int bx, unsigned int by, unsigned int bz,
				       unsigned int shared_bytes,
				       void **params)
	{
		return static_cast<const Inkling2HipBackend *>(ctx)->launch_kernel(
			fn, gx, gy, gz, bx, by, bz, shared_bytes, params);
	}

	/*
	 * Handler-owned device tables (ADR 0002 section 7: allocated in load_functions, freed by the handler's
	 * reset()) live in registry_pool_, which load_model() / clear_model() never release.
	 */
	static int alloc_upload_thunk(void *ctx, const void *src, size_t nbytes, void *&out_dev)
	{
		auto *self = static_cast<Inkling2HipBackend *>(ctx);
		return self->upload_raw(self->registry_pool_, src, nbytes, out_dev);
	}

	static int alloc_dev_thunk(void *ctx, size_t nbytes, void *&out_dev)
	{
		auto *self = static_cast<Inkling2HipBackend *>(ctx);
		out_dev    = self->alloc_in(self->registry_pool_, nbytes);
		return out_dev ? 0 : -ENOMEM;
	}

	static void free_dev_thunk(void *ctx, void *dev_ptr)
	{
		auto *self = static_cast<Inkling2HipBackend *>(ctx);
		self->free_one(self->registry_pool_, dev_ptr);
	}

	HipQuantLaunchCtx quant_launch_ctx() const
	{
		HipQuantLaunchCtx lc{};
		lc.ctx           = const_cast<Inkling2HipBackend *>(this);
		lc.dummy_buf     = dummy_buf_;
		lc.matmul_path   = matmul_path_;
		lc.launch_kernel = &Inkling2HipBackend::launch_kernel_thunk;
		return lc;
	}

	int resolve_kernels()
	{
		if (extra_ops_ && quant_registry_.register_ops(*extra_ops_, extra_state_) != 0)
			return -EINVAL;
		HipQuantDeviceOps dev_ops{};
		dev_ops.ctx             = this;
		dev_ops.alloc_upload    = &Inkling2HipBackend::alloc_upload_thunk;
		dev_ops.free_dev        = &Inkling2HipBackend::free_dev_thunk;
		dev_ops.alloc_dev       = &Inkling2HipBackend::alloc_dev_thunk;
		dev_ops.get_optional_fn = &Inkling2HipBackend::get_optional_kernel_thunk;
		const int qrc = quant_registry_.load_functions(this, &Inkling2HipBackend::get_kernel_thunk, &dev_ops);
		if (qrc != 0)
			return qrc;

		struct KernelSpec {
			const char *name;
			hipFunction_t Inkling2HipBackend::*slot;
		};
		static const KernelSpec kSpecs[] = {
			{"ink2_rmsnorm",                &Inkling2HipBackend::fn_rmsnorm_},
			{"ink2_mix",                    &Inkling2HipBackend::fn_mix_},
			{"ink2_copy_bank",              &Inkling2HipBackend::fn_copy_bank_},
			{"ink2_ctrl_concat",            &Inkling2HipBackend::fn_ctrl_concat_},
			{"ink2_ctrl_apply",             &Inkling2HipBackend::fn_ctrl_apply_},
			{"ink2_conv",                   &Inkling2HipBackend::fn_conv_},
			{"ink2_qkrv_prep",              &Inkling2HipBackend::fn_qkrv_prep_},
			{"ink2_qkrv_kv_commit",         &Inkling2HipBackend::fn_qkrv_kv_commit_},
			{"ink2_attention",              &Inkling2HipBackend::fn_attention_},
			{"ink2_kv_commit",              &Inkling2HipBackend::fn_kv_commit_},
			{"ink2_residual_merge",         &Inkling2HipBackend::fn_residual_merge_},
			{"ink2_router",                 &Inkling2HipBackend::fn_router_},
			{"ink2_softcap",                &Inkling2HipBackend::fn_softcap_},
			{"moe_group_tokens",            &Inkling2HipBackend::fn_moe_group_},
			{"moe_gather_sorted_x",         &Inkling2HipBackend::fn_moe_gather_},
			{"moe_ungroup_weighted_reduce", &Inkling2HipBackend::fn_moe_ungroup_},
			{"pack_fp32_to_fp16",           &Inkling2HipBackend::fn_pack_f16_},
			{"unpack_fp16_to_fp32",         &Inkling2HipBackend::fn_unpack_f16_},
			{"add_fp16_to_fp32",            &Inkling2HipBackend::fn_add_f16_},
			{"add_residual",                &Inkling2HipBackend::fn_add_residual_},
			{"scope_steer_apply_row",        &Inkling2HipBackend::fn_scope_steer_},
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
		struct KernelSpec {
			const char *name;
			hipFunction_t Inkling2HipBackend::*slot;
		};
		static const KernelSpec kGraphSpecs[] = {
			{"ink2_qkrv_kv_commit_ind", &Inkling2HipBackend::fn_qkrv_kv_commit_ind_},
			{"ink2_attention_ind",      &Inkling2HipBackend::fn_attention_ind_},
		};
		for (const auto &spec : kGraphSpecs) {
			hipFunction_t &fn = this->*(spec.slot);
			if (api_.hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess || !fn) {
				std::fprintf(stderr,
					     "%s: code object has no '%s'; %s decode capture disabled\n",
					     spec_.tag, spec.name, spec_.graph_label);
				for (const auto &cleared : kGraphSpecs)
					this->*(cleared.slot) = nullptr;
				return false;
			}
		}
		return true;
	}

	/* ------------------------------------------------------------------ */
	/* Kernel wrappers (argument order and types mirror inkling2_ops.hip) */
	/* ------------------------------------------------------------------ */

	uint64_t blk_stride() const { return static_cast<uint64_t>(s_.cap) * cfg_.d_model; }

	int k_rmsnorm(const float *x, const float *w, float *out, uint32_t rows, uint32_t dim,
		      float eps) const
	{
		if (rows == 0u)
			return 0;
		return launch(fn_rmsnorm_, rows, 1u, kNormBlock, x, w, out, rows, dim, eps);
	}

	/* out[qi * out_qstride + t * d + i] = depth mix of block slots 0..nb-1 and rms(cur[t]), with optional fused RMSNorm. */
	int k_mix(const float *blocks, uint64_t stride, uint32_t nb, const float *cur,
		  const float *queries, const float *norm_w, float *out, uint64_t out_qstride,
		  uint32_t n, uint32_t nq, uint32_t d, float eps, float norm_eps) const
	{
		if (n == 0u || nq == 0u)
			return 0;
		return launch(fn_mix_, n, nq, kNormBlock, blocks, stride, nb, cur, queries, norm_w, out,
			      out_qstride, n, nq, d, eps, norm_eps);
	}

	int k_copy_bank(const float *src, float *dst, uint64_t stride, uint32_t span_elems,
			uint32_t n_bank) const
	{
		if (n_bank == 0u || span_elems == 0u)
			return 0;
		return launch(fn_copy_bank_, grid_for(span_elems, kEltBlock), n_bank, kEltBlock,
			      src, dst, stride, span_elems, n_bank);
	}

	int k_ctrl_concat(const float *cur, const float *msg, float *g, uint32_t n, uint32_t d) const
	{
		return launch(fn_ctrl_concat_, n, 1u, kNormBlock, cur, msg, g, n, d, kMixNormEps);
	}

	int k_ctrl_apply(const float *cur, const float *msg, const float *gain, const float *forget,
			 float *out, uint32_t count) const
	{
		return launch(fn_ctrl_apply_, grid_for(count, kEltBlock), 1u, kEltBlock, cur, msg, gain,
			      forget, out, count);
	}

	int k_conv(const float *in, const float *w, const float *dyn, float *hist, float *out,
		   uint32_t n, uint32_t channels, uint32_t kernel, uint32_t dyn_heads) const
	{
		return launch(fn_conv_, grid_for(channels, kEltBlock), 1u, kEltBlock, in, w, dyn, hist,
			      out, n, channels, kernel, dyn_heads);
	}

	int k_residual_merge(float *x, const float *o, uint32_t count, uint32_t replace) const
	{
		return launch(fn_residual_merge_, grid_for(count, kEltBlock), 1u, kEltBlock, x, o, count,
			      replace);
	}

	int k_softcap(float *z, uint64_t count, float cap) const
	{
		return launch(fn_softcap_, grid_for(count, kEltBlock), 1u, kEltBlock, z, count, cap);
	}

	/* Y[t][r] = W[r] . X[t] through the format-dispatched matmul. */
	int mm(const float *x, uint32_t n, const HipWeight &w, float *y) const
	{
		return quant_registry_.launch_matmul(quant_launch_ctx(), const_cast<float *>(x), n, w,
						     nullptr, y);
	}

	/* ------------------------------------------------------------------ */
	/* Model validation and upload                                        */
	/* ------------------------------------------------------------------ */

	/* Kernel bounds and the attention-residual block bookkeeping of the visit schedule. */
	int validate_config(const ModelConfig &cfg, uint32_t &max_blocks, uint32_t &n_bank) const
	{
		const Inkling2Params &ik = cfg.inkling2;
		if (cfg.n_layers == 0u || cfg.d_model == 0u || cfg.n_heads == 0u || cfg.n_kv_heads == 0u ||
		    cfg.n_heads % cfg.n_kv_heads != 0u || cfg.head_dim == 0u ||
		    cfg.head_dim > kMaxHeadDim || ik.rel_dim == 0u || ik.rel_dim > kMaxRelDim ||
		    ik.attn_res_block == 0u || ik.shortconv_kernel < 2u || ik.loop_gate_rank == 0u ||
		    ik.log_scale_floor == 0u || cfg.n_experts == 0u || cfg.n_experts > kMaxExperts ||
		    cfg.n_experts_used == 0u || cfg.n_experts_used > kMaxTopK ||
		    cfg.n_experts_used > cfg.n_experts || cfg.d_ff_expert == 0u ||
		    cfg.vocab_size == 0u || cfg.vocab_size > ik.vocab_padded) {
			std::fprintf(stderr, "Inkling2HipBackend: model dimensions are outside the kernel bounds\n");
			return -ENOTSUP;
		}
		uint32_t pre = 0u, core = 0u, coda = 0u;
		for (uint32_t l = 0u; l < cfg.n_layers; l += ik.attn_res_block) {
			if (l < ik.loop_start)
				pre++;
			else if (l < ik.loop_end)
				core++;
			else
				coda++;
		}
		max_blocks = pre + core + coda;
		n_bank     = core > 0u ? core - 1u : 0u;
		if (core == 0u || max_blocks + 1u > kMaxStates) {
			std::fprintf(stderr, "Inkling2HipBackend: %u attention-residual blocks exceed the kernel bound\n",
				     max_blocks);
			return -ENOTSUP;
		}
		return 0;
	}

	int upload_matrix(const TensorView &tv, HipWeight &out)
	{
		if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		int rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
							 static_cast<uint32_t>(tv.dims[1]), false);
		if (rc != 0)
			return rc;
		rc = quant_registry_.prepare_format(wb.format);
		if (rc != 0)
			return rc;

		size_t plane_bytes[kMaxWeightPlanes]{};
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			uint64_t total = 0u;
			if (!wb.planes[p].data ||
			    weight_plane_byte_span(wb.planes[p], tv.dims[1], false, total) != 0 ||
			    total == 0u || total > std::numeric_limits<size_t>::max())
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
			tmp.plane_dtypes[p]   = wb.planes[p].dtype;
			tmp.plane_layouts[p]  = wb.planes[p].layout;
			tmp.row_bytes[p]      = wb.planes[p].row_bytes;
			tmp.plane_bytes[p]    = plane_bytes[p];
			tmp.tile_r[p]         = wb.planes[p].tile_r;
			tmp.tile_k[p]         = wb.planes[p].tile_k;
			tmp.tile_row_phase[p] = wb.planes[p].tile_row_phase;
			rc = upload_raw(weight_pool_, wb.planes[p].data, plane_bytes[p], tmp.bufs[p]);
			if (rc != 0)
				return rc;
		}
		out = tmp;
		return 0;
	}

	/* Expert slice [exp_start, exp_end) of a [K, R, E] stack. */
	int upload_experts(const TensorView &tv, uint32_t exp_start, uint32_t exp_end, HipExpertWeight &out)
	{
		out = HipExpertWeight{};
		if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u || tv.dims[2] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[2] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const uint32_t n_exp = static_cast<uint32_t>(tv.dims[2]);
		if (exp_start > exp_end || exp_end > n_exp)
			return -EINVAL;
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		int rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
							 static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;
		if (exp_start == exp_end)
			return 0;
		rc = quant_registry_.prepare_format(wb.format);
		if (rc != 0)
			return rc;

		const uint32_t n_local = exp_end - exp_start;
		uint64_t exp_strides[kMaxWeightPlanes]{};
		size_t   slice_offs[kMaxWeightPlanes]{};
		size_t   slice_bytes[kMaxWeightPlanes]{};
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			if (!wb.planes[p].data ||
			    weight_plane_expert_slice_span(wb.planes[p], tv.dims[1], exp_start, n_local,
							   exp_strides[p], slice_offs[p], slice_bytes[p]) != 0 ||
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
			rc = upload_raw(weight_pool_, wb.planes[p].data + slice_offs[p], slice_bytes[p],
					tmp.bufs[p]);
			if (rc != 0)
				return rc;
		}
		out = tmp;
		return 0;
	}

	/* Empty vectors (absent optional tensors) stay null. */
	int upload_vec(const std::vector<float> &v, float *&dst)
	{
		dst = nullptr;
		if (v.empty())
			return 0;
		void *p = nullptr;
		const int rc = upload_raw(weight_pool_, v.data(), v.size() * sizeof(float), p);
		if (rc == 0)
			dst = static_cast<float *>(p);
		return rc;
	}

	int upload_layer(const Inkling2LayerWeights &src, HipInkLayer &dst)
	{
		dst.swa         = src.swa;
		dst.has_loop    = src.has_loop;
		dst.rel_extent  = src.rel_extent;
		dst.attn_res_nq = src.attn_res_nq;

		int rc = 0;
		auto mat = [&](const TensorView &tv, HipWeight &w) {
			if (rc == 0)
				rc = upload_matrix(tv, w);
		};
		auto vec = [&](const std::vector<float> &v, float *&p) {
			if (rc == 0)
				rc = upload_vec(v, p);
		};

		if (!experts_only_) {
			mat(src.wq, dst.wq);
			mat(src.wk, dst.wk);
			mat(src.wv, dst.wv);
			mat(src.wo, dst.wo);
			mat(src.wgate, dst.wgate);
			mat(src.wrel, dst.wrel);
			mat(src.wsink, dst.wsink);
			if (!src.swa) {
				mat(src.k_conv_proj, dst.k_conv_proj);
				mat(src.v_conv_proj, dst.v_conv_proj);
			}
			mat(src.router, dst.router);
			if (src.has_loop) {
				for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
					mat(src.ctrl_down[c], dst.ctrl_down[c]);
					mat(src.ctrl_gain[c], dst.ctrl_gain[c]);
					mat(src.ctrl_forget[c], dst.ctrl_forget[c]);
				}
				vec(src.msg_query, dst.msg_query);
			}

			/* Pack [3][d] attention input norms contiguously for fused ink2_mix RMSNorm. */
			std::vector<float> packed_in_norm;
			packed_in_norm.reserve(3u * static_cast<size_t>(cfg_.d_model));
			if (src.swa) {
				for (uint32_t j = 0u; j < 3u; j++)
					packed_in_norm.insert(packed_in_norm.end(),
							      src.attn_norm.begin(), src.attn_norm.end());
			} else {
				packed_in_norm.insert(packed_in_norm.end(),
						      src.q_inp_norm.begin(), src.q_inp_norm.end());
				packed_in_norm.insert(packed_in_norm.end(),
						      src.k_inp_norm.begin(), src.k_inp_norm.end());
				packed_in_norm.insert(packed_in_norm.end(),
						      src.v_inp_norm.begin(), src.v_inp_norm.end());
			}
			vec(packed_in_norm, dst.in_norm_w);
			vec(src.q_clip, dst.q_clip);
			vec(src.rel_clip, dst.rel_clip);
			vec(src.rel_bias, dst.rel_bias);
			vec(src.k_conv, dst.k_conv);
			vec(src.v_conv, dst.v_conv);
			vec(src.attn_post_conv, dst.attn_post_conv);
			vec(src.ffn_post_conv, dst.ffn_post_conv);
			vec(src.attn_res_query, dst.attn_res_query);
			vec(src.ffn_res_query, dst.ffn_res_query);
			vec(src.ffn_norm, dst.ffn_norm);
			vec(src.router_bias, dst.router_bias);
		}

		if (rc == 0)
			rc = upload_experts(src.gate_up_exps, exp_start_, exp_end_, dst.gate_up);
		if (rc == 0)
			rc = upload_experts(src.down_exps, exp_start_, exp_end_, dst.down);
		vec(src.gate_up_scale, dst.gate_up_scale);
		vec(src.down_scale, dst.down_scale);
		if (rc == 0) {
			dst.host_down_scale    = src.down_scale;
			dst.down_scale_is_ones = true;
			for (float s : dst.host_down_scale) {
				if (s != 1.0f) {
					dst.down_scale_is_ones = false;
					break;
				}
			}
		}
		return rc;
	}

	int upload_model(const Inkling2Weights &w)
	{
		int rc = 0;
		if (has_embed_) {
			rc = upload_matrix(w.token_embd, token_embd_);
			if (rc == 0)
				rc = upload_vec(w.token_embd_norm, token_embd_norm_);
		}
		if (rc == 0 && has_head_) {
			rc = upload_matrix(w.lm_head, lm_head_);
			if (rc == 0)
				rc = upload_vec(w.output_norm, output_norm_);
			if (rc == 0)
				rc = upload_vec(w.output_res_query, output_res_query_);
			if (rc == 0)
				lm_head_.R = cfg_.vocab_size; /* the padded vocabulary rows never produce logits */
		}
		if (rc != 0)
			return rc;

		layers_.assign(w.layers.size(), HipInkLayer{});
		for (uint32_t l = layer_start_; l < layer_end_; l++) {
			rc = upload_layer(w.layers[l], layers_[l]);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	void clear_model()
	{
		invalidate_graphs();
		model_loaded_ = false;
		free_pool(weight_pool_);
		token_embd_ = HipWeight{};
		lm_head_    = HipWeight{};
		token_embd_norm_  = nullptr;
		output_norm_      = nullptr;
		output_res_query_ = nullptr;
		layers_.clear();
		schedule_.clear();
		max_blocks_   = 0u;
		n_bank_       = 0u;
		layer_start_  = 0u;
		layer_end_    = 0u;
		has_embed_    = false;
		has_head_     = false;
		experts_only_ = false;
		exp_start_    = 0u;
		exp_end_      = 0u;
	}

	/* ------------------------------------------------------------------ */
	/* Per-slot state and scratch                                         */
	/* ------------------------------------------------------------------ */

	void clear_state()
	{
		invalidate_graphs();
		clear_split_state(); /* a pending expert-split visit reads the arenas about to be freed */
		free_pool(state_pool_);
		slots_.clear();
		vstate_.clear();
		kv_k_.clear();
		kv_v_.clear();
		block_table_buf_ = nullptr;
		host_block_table_.clear();
		block_table_pending_ = false;
		kv_.clear();
		conv_bytes_  = 0u;
		max_seq_len_ = 0u;
	}

	/* Zeroes the short-convolution history of one slot; K / V rows need no reset: they are written before they are read. */
	void zero_conv_history(uint32_t slot_id)
	{
		if (slot_id >= slots_.size() || !slots_[slot_id] || conv_bytes_ == 0u)
			return;
		(void)bind_thread();
		(void)memset_async(slots_[slot_id], 0, conv_bytes_);
	}

	/*
	 * Mirrors the host block table of the full-attention visits into block_table_buf_: one async copy per dirty
	 * slot range, never part of a graph recording. The graphs read the table when they replay, so a table that
	 * grows needs no new recording. The host staging copy is only rewritten once the previous upload has landed.
	 */
	int sync_block_tables()
	{
		if (!kv_.has_pool())
			return 0;
		KvBlockPool &pool = kv_.pool();
		if (!pool.any_dirty())
			return 0;
		if (!block_table_buf_)
			return -EINVAL;
		if (block_table_pending_) {
			const int rc = sync();
			if (rc != 0)
				return rc;
		}
		const uint32_t *src           = pool.block_table_data();
		const size_t    total_entries = pool.block_table_count();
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
			const int rc = memcpy_async(static_cast<uint8_t *>(block_table_buf_) + off * sizeof(uint32_t),
						    host_block_table_.data() + off, bytes, kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			block_table_pending_ = true;
		}
		pool.clear_dirty();
		return 0;
	}

	/*
	 * Before a pass over the visits [v_start, v_end): their full-attention visits write positions
	 * [pos, pos + n_tokens) of `slot`, so the slot's table must cover them through blocks only it owns (-EINVAL for a
	 * sealed or shared block, -ENOSPC when the pool is exhausted; nothing changes on failure) and the device table
	 * must hold them. Both happen here, outside any graph recording.
	 */
	int prepare_kv_blocks(uint32_t v_start, uint32_t v_end, uint32_t slot, uint32_t pos, uint32_t n_tokens)
	{
		if (!kv_.range_has_pool_visit(v_start, v_end))
			return 0;
		const int rc = kv_.ensure_writable(slot, pos, n_tokens);
		return rc != 0 ? rc : sync_block_tables();
	}

	int prepare_kv_blocks_batched(uint32_t v_start, uint32_t v_end, const BatchItem *items, uint32_t n_items)
	{
		if (!kv_.range_has_pool_visit(v_start, v_end))
			return 0;
		const int rc = kv_.ensure_writable_batch(items, n_items);
		return rc != 0 ? rc : sync_block_tables();
	}

	/* Blocks of K / V a snapshot copy stages on the host per round trip. */
	static constexpr uint32_t kSnapStageBlocks = 128u;

	/*
	 * One visit of a capture: rows [pos_start, pos_start + n_rows) of the slot gathered token-major into the payload
	 * (K at sv.k_offset, V at sv.v_offset) and the slot's convolution history copied behind them. The device arrays
	 * are paged, so whole blocks are staged on the host first and the rows picked out of those images; the history
	 * copy is only queued, the caller drains the stream.
	 */
	int read_visit_snapshot(uint32_t slot_id,
				const Inkling2SnapshotVisit &sv,
				size_t conv_bytes,
				uint8_t *payload,
				std::vector<uint8_t> &stage_k,
				std::vector<uint8_t> &stage_v)
	{
		const uint32_t nkvh  = kv_.n_kv_heads();
		const size_t   k_rb  = kv_.k_row_bytes();
		const size_t   v_rb  = kv_.v_row_bytes();
		const size_t   k_blk = static_cast<size_t>(nkvh) * kKvBlockSize * k_rb; /* bytes of one block image */
		const size_t   v_blk = static_cast<size_t>(nkvh) * kKvBlockSize * v_rb;
		const auto    *k_dev = static_cast<const uint8_t *>(kv_k_[sv.visit]);
		const auto    *v_dev = static_cast<const uint8_t *>(kv_v_[sv.visit]);
		const uint32_t end   = sv.pos_start + sv.n_rows;

		for (uint32_t pos = sv.pos_start; pos < end;) {
			const uint32_t lb0 = pos >> kKvBlockShift;
			const uint32_t lb1 =
				std::min<uint32_t>(lb0 + kSnapStageBlocks, ((end - 1u) >> kKvBlockShift) + 1u);
			stage_k.resize(static_cast<size_t>(lb1 - lb0) * k_blk);
			stage_v.resize(static_cast<size_t>(lb1 - lb0) * v_blk);
			for (uint32_t lb = lb0; lb < lb1; lb++) {
				const uint32_t phys = kv_.phys_block(sv.visit, slot_id, lb << kKvBlockShift);
				if (phys == kInvalidKvBlock)
					return -EINVAL;
				int rc = memcpy_async(stage_k.data() + static_cast<size_t>(lb - lb0) * k_blk,
						      k_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, k_rb), k_blk,
						      kHipMemcpyDeviceToHost);
				if (rc == 0)
					rc = memcpy_async(stage_v.data() + static_cast<size_t>(lb - lb0) * v_blk,
							  v_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, v_rb), v_blk,
							  kHipMemcpyDeviceToHost);
				if (rc != 0)
					return rc;
			}
			const int rc = sync();
			if (rc != 0)
				return rc;
			const uint32_t chunk_end = std::min(end, lb1 << kKvBlockShift);
			for (; pos < chunk_end; pos++) {
				const uint32_t bi  = (pos >> kKvBlockShift) - lb0;
				const uint32_t off = pos & (kKvBlockSize - 1u);
				for (uint32_t g = 0u; g < nkvh; g++) {
					const size_t row = static_cast<size_t>(pos - sv.pos_start) * nkvh + g;
					std::memcpy(payload + sv.k_offset + row * k_rb,
						    stage_k.data() + kv_pool_row_offset(bi, g, off, nkvh, k_rb), k_rb);
					std::memcpy(payload + sv.v_offset + row * v_rb,
						    stage_v.data() + kv_pool_row_offset(bi, g, off, nkvh, v_rb), v_rb);
				}
			}
		}
		return memcpy_async(payload + sv.conv_offset,
				    static_cast<const uint8_t *>(slots_[slot_id]) + vstate_[sv.visit].conv_off,
				    conv_bytes, kHipMemcpyDeviceToHost);
	}

	/*
	 * One visit of a restore: rows [pos0, pos0 + rows) of the payload scattered into the slot's blocks and its
	 * convolution history uploaded. Whole block images are built on the host (rows the snapshot does not carry stay
	 * zero: a later token writes them before it reads them) and uploaded block by block; blocks below pos0, shared
	 * copy-on-write with other slots, are never touched. The stream is drained after every staged round trip, so
	 * the staging buffers can be rewritten, and by the caller at the end.
	 */
	int write_visit_snapshot(uint32_t slot_id,
				 const Inkling2SnapshotVisit &sv,
				 uint32_t pos0,
				 uint32_t rows,
				 size_t conv_bytes,
				 const uint8_t *payload,
				 std::vector<uint8_t> &stage_k,
				 std::vector<uint8_t> &stage_v)
	{
		const uint32_t nkvh  = kv_.n_kv_heads();
		const size_t   k_rb  = kv_.k_row_bytes();
		const size_t   v_rb  = kv_.v_row_bytes();
		const size_t   k_blk = static_cast<size_t>(nkvh) * kKvBlockSize * k_rb;
		const size_t   v_blk = static_cast<size_t>(nkvh) * kKvBlockSize * v_rb;
		auto          *k_dev = static_cast<uint8_t *>(kv_k_[sv.visit]);
		auto          *v_dev = static_cast<uint8_t *>(kv_v_[sv.visit]);
		const uint32_t end   = pos0 + rows;

		for (uint32_t pos = pos0; pos < end;) {
			const uint32_t lb0 = pos >> kKvBlockShift;
			const uint32_t lb1 =
				std::min<uint32_t>(lb0 + kSnapStageBlocks, ((end - 1u) >> kKvBlockShift) + 1u);
			stage_k.assign(static_cast<size_t>(lb1 - lb0) * k_blk, 0u);
			stage_v.assign(static_cast<size_t>(lb1 - lb0) * v_blk, 0u);
			const uint32_t chunk_end = std::min(end, lb1 << kKvBlockShift);
			for (; pos < chunk_end; pos++) {
				const uint32_t bi  = (pos >> kKvBlockShift) - lb0;
				const uint32_t off = pos & (kKvBlockSize - 1u);
				for (uint32_t g = 0u; g < nkvh; g++) {
					const size_t row = static_cast<size_t>(pos - sv.pos_start) * nkvh + g;
					std::memcpy(stage_k.data() + kv_pool_row_offset(bi, g, off, nkvh, k_rb),
						    payload + sv.k_offset + row * k_rb, k_rb);
					std::memcpy(stage_v.data() + kv_pool_row_offset(bi, g, off, nkvh, v_rb),
						    payload + sv.v_offset + row * v_rb, v_rb);
				}
			}
			for (uint32_t lb = lb0; lb < lb1; lb++) {
				const uint32_t phys = kv_.phys_block(sv.visit, slot_id, lb << kKvBlockShift);
				if (phys == kInvalidKvBlock)
					return -EINVAL;
				int rc = memcpy_async(k_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, k_rb),
						      stage_k.data() + static_cast<size_t>(lb - lb0) * k_blk, k_blk,
						      kHipMemcpyHostToDevice);
				if (rc == 0)
					rc = memcpy_async(v_dev + kv_pool_row_offset(phys, 0u, 0u, nkvh, v_rb),
							  stage_v.data() + static_cast<size_t>(lb - lb0) * v_blk, v_blk,
							  kHipMemcpyHostToDevice);
				if (rc != 0)
					return rc;
			}
			const int rc = sync();
			if (rc != 0)
				return rc;
		}
		return memcpy_async(static_cast<uint8_t *>(slots_[slot_id]) + vstate_[sv.visit].conv_off,
				    payload + sv.conv_offset, conv_bytes, kHipMemcpyHostToDevice);
	}

	void clear_scratch()
	{
		invalidate_graphs();
		free_pool(scratch_pool_);
		free_pool(wire_pool_);
		free_pool(steer_pool_);
		s_ = HipScratch{};
		wire_f16_buf_    = nullptr;
		wire_f16_bytes_  = 0u;
		steer_buf_       = nullptr;
		steer_bytes_     = 0u;
		host_steer_buf_.clear();
		steer_pending_   = false;
		n_hidden_        = 0u;
		final_blocks_    = 0u;
		depth_visit_idx_ = 0u;
		depth_n_tokens_  = 0u;
		depth_cur_       = HipDepthCursor{};
		clear_split_state();
	}

	int ensure_wire_f16_buf(size_t bytes)
	{
		if (wire_f16_buf_ && bytes <= wire_f16_bytes_)
			return 0;
		int rc = sync();
		if (rc != 0)
			return rc;
		free_pool(wire_pool_);
		wire_f16_buf_   = nullptr;
		wire_f16_bytes_ = 0u;
		void *p = alloc_in(wire_pool_, bytes);
		if (!p)
			return -ENOMEM;
		wire_f16_buf_   = p;
		wire_f16_bytes_ = bytes;
		return 0;
	}

	int ensure_steer_buf(size_t bytes)
	{
		if (steer_buf_ && bytes <= steer_bytes_)
			return 0;
		int rc = sync();
		if (rc != 0)
			return rc;
		free_pool(steer_pool_);
		steer_buf_   = nullptr;
		steer_bytes_ = 0u;
		void *p = alloc_in(steer_pool_, bytes);
		if (!p)
			return -ENOMEM;
		steer_buf_   = p;
		steer_bytes_ = bytes;
		return 0;
	}

	int ensure_scratch(uint32_t n_tokens)
	{
		if (n_tokens <= s_.cap && s_.base)
			return 0;
		/* The old block is freed below: drain the queue first and surface a failed operation. */
		int rc = sync();
		if (rc != 0)
			return rc;
		const uint32_t want = static_cast<uint32_t>(
			align_up(std::max<uint64_t>(n_tokens, max_slots()), kScratchGrain));
		clear_scratch();

		const uint64_t cap     = want;
		const uint64_t d       = cfg_.d_model;
		const uint64_t H       = cfg_.n_heads;
		const uint64_t Hkv     = cfg_.n_kv_heads;
		const uint64_t qd      = H * cfg_.head_dim;
		const uint64_t kvd     = Hkv * cfg_.head_dim;
		const uint64_t K       = cfg_.inkling2.shortconv_kernel;
		const uint64_t topk    = cfg_.n_experts_used;
		const uint64_t bank    = std::max<uint32_t>(1u, n_bank_);
		const uint32_t n_local = std::max<uint32_t>(1u, exp_end_ - exp_start_);
		const uint32_t max_tiles = std::max<uint32_t>(
			1u, moe_max_group_tiles(want, cfg_.n_experts_used, n_local, kMoeGroupTileM));

		uint64_t total = 0u;
		auto place = [&](uint64_t bytes) {
			const uint64_t off = total;
			total += align_up(bytes, kScratchAlign);
			return off;
		};

		uint64_t o_x = 0u, o_prelude = 0u, o_blocks = 0u, o_bank = 0u, o_bank_out = 0u;
		uint64_t o_msgs = 0u, o_mix = 0u, o_in = 0u, o_ctrl_g = 0u, o_ctrl_low = 0u;
		uint64_t o_cgain = 0u, o_cforget = 0u, o_q = 0u, o_k = 0u, o_v = 0u;
		uint64_t o_kc = 0u, o_vc = 0u, o_rel = 0u, o_sink = 0u, o_gate = 0u;
		uint64_t o_dyn_k = 0u, o_dyn_v = 0u, o_kstage = 0u, o_vstage = 0u, o_att = 0u;
		uint64_t o_o = 0u, o_o2 = 0u, o_logits = 0u, o_moe_out2 = 0u, o_emb = 0u, o_tok = 0u;

		if (!experts_only_) {
			o_x        = place(cap * d * 4u);
			o_prelude  = place(cap * d * 4u);
			o_blocks   = place(static_cast<uint64_t>(max_blocks_) * cap * d * 4u);
			o_bank     = place(bank * cap * d * 4u);
			o_bank_out = place(cap * d * 4u);
			o_msgs     = place(4u * cap * d * 4u);
			o_mix      = place(3u * cap * d * 4u);
			o_in       = place(3u * cap * d * 4u);
			o_ctrl_g   = place(cap * 2u * d * 4u);
			o_ctrl_low = place(cap * cfg_.inkling2.loop_gate_rank * 4u);
			o_cgain    = place(cap * d * 4u);
			o_cforget  = place(cap * d * 4u);
			o_q        = place(cap * qd * 4u);
			o_k        = place(cap * kvd * 4u);
			o_v        = place(cap * kvd * 4u);
			o_kc       = place(cap * kvd * 4u);
			o_vc       = place(cap * kvd * 4u);
			o_rel      = place(cap * H * cfg_.inkling2.rel_dim * 4u);
			o_sink     = place(cap * H * 4u);
			o_gate     = place(cap * qd * 4u);
			o_dyn_k    = place(cap * K * Hkv * 4u);
			o_dyn_v    = place(cap * K * Hkv * 4u);
			/* Staged chunk rows in the cache row format: an F16 row is the widest, so every K / V type fits. */
			o_kstage   = place(cap * kvd * 2u);
			o_vstage   = place(cap * kvd * 2u);
			o_att      = place(cap * qd * 4u);
			o_o        = place(cap * d * 4u);
			o_o2       = place(cap * d * 4u);
			o_logits   = place(cap * cfg_.n_experts * 4u);
			o_moe_out2 = place(cap * d * 4u);
			o_emb      = place(cap * d * 4u);
			o_tok      = place(cap * 4u);
		}
		const uint64_t o_f         = place(cap * d * 4u);
		const uint64_t o_ids       = place(cap * topk * 4u);
		const uint64_t o_wts       = place(cap * topk * 4u);
		const uint64_t o_act       = place(cap * topk * cfg_.d_ff_expert * 4u);
		const uint64_t o_moe_out   = place(cap * d * 4u);
		const uint64_t o_grp_off   = place((static_cast<uint64_t>(n_local) + 1u) * sizeof(uint32_t));
		const uint64_t o_grp_tok   = place(cap * topk * sizeof(uint32_t));
		const uint64_t o_grp_slot  = place(cap * topk * sizeof(uint32_t));
		const uint64_t o_grp_tiles = place(static_cast<uint64_t>(max_tiles) * sizeof(MoeGroupTileDesc));
		const uint64_t o_grp_cnt   = place(sizeof(uint32_t));
		const uint64_t o_grp_x     = place(cap * topk * d * sizeof(float));

		if (total > std::numeric_limits<size_t>::max())
			return -ENOMEM;
		void *base = alloc_zero(scratch_pool_, static_cast<size_t>(total));
		if (!base) {
			clear_scratch();
			return -ENOMEM;
		}
		auto at = [&](uint64_t off) { return static_cast<uint8_t *>(base) + off; };
		HipScratch s;
		s.cap  = want;
		s.base = base;
		if (!experts_only_) {
			s.x             = reinterpret_cast<float *>(at(o_x));
			s.prelude_x     = reinterpret_cast<float *>(at(o_prelude));
			s.blocks        = reinterpret_cast<float *>(at(o_blocks));
			s.bank          = reinterpret_cast<float *>(at(o_bank));
			s.bank_out      = reinterpret_cast<float *>(at(o_bank_out));
			s.msgs          = reinterpret_cast<float *>(at(o_msgs));
			s.mix           = reinterpret_cast<float *>(at(o_mix));
			s.in            = reinterpret_cast<float *>(at(o_in));
			s.ctrl_g        = reinterpret_cast<float *>(at(o_ctrl_g));
			s.ctrl_low      = reinterpret_cast<float *>(at(o_ctrl_low));
			s.ctrl_gain     = reinterpret_cast<float *>(at(o_cgain));
			s.ctrl_forget   = reinterpret_cast<float *>(at(o_cforget));
			s.q             = reinterpret_cast<float *>(at(o_q));
			s.k             = reinterpret_cast<float *>(at(o_k));
			s.v             = reinterpret_cast<float *>(at(o_v));
			s.kc            = reinterpret_cast<float *>(at(o_kc));
			s.vc            = reinterpret_cast<float *>(at(o_vc));
			s.rel           = reinterpret_cast<float *>(at(o_rel));
			s.sink          = reinterpret_cast<float *>(at(o_sink));
			s.gate          = reinterpret_cast<float *>(at(o_gate));
			s.dyn_k         = reinterpret_cast<float *>(at(o_dyn_k));
			s.dyn_v         = reinterpret_cast<float *>(at(o_dyn_v));
			s.kstage        = at(o_kstage);
			s.vstage        = at(o_vstage);
			s.att           = reinterpret_cast<float *>(at(o_att));
			s.o             = reinterpret_cast<float *>(at(o_o));
			s.o2            = reinterpret_cast<float *>(at(o_o2));
			s.router_logits = reinterpret_cast<float *>(at(o_logits));
			s.moe_out2      = reinterpret_cast<float *>(at(o_moe_out2));
			s.emb           = reinterpret_cast<float *>(at(o_emb));
			s.token_ids     = reinterpret_cast<int32_t *>(at(o_tok));
		}
		s.f                  = reinterpret_cast<float *>(at(o_f));
		s.ids                = reinterpret_cast<int32_t *>(at(o_ids));
		s.wts                = reinterpret_cast<float *>(at(o_wts));
		s.moe_act            = reinterpret_cast<float *>(at(o_act));
		s.moe_out            = reinterpret_cast<float *>(at(o_moe_out));
		s.moe_expert_offsets = reinterpret_cast<uint32_t *>(at(o_grp_off));
		s.moe_sorted_tok_idx = reinterpret_cast<uint32_t *>(at(o_grp_tok));
		s.moe_tok_slot_map   = reinterpret_cast<uint32_t *>(at(o_grp_slot));
		s.moe_tile_map       = reinterpret_cast<MoeGroupTileDesc *>(at(o_grp_tiles));
		s.moe_tile_count     = reinterpret_cast<uint32_t *>(at(o_grp_cnt));
		s.moe_sorted_x       = reinterpret_cast<float *>(at(o_grp_x));
		s.moe_group_n_local  = n_local;
		s_ = s;
		return 0;
	}

	int ensure_logits(size_t bytes)
	{
		if (logits_buf_ && bytes <= logits_bytes_)
			return 0;
		int rc = sync();
		if (rc != 0)
			return rc;
		free_pool(logits_pool_);
		logits_buf_   = nullptr;
		logits_bytes_ = 0u;
		void *p = alloc_in(logits_pool_, bytes);
		if (!p)
			return -ENOMEM;
		logits_buf_   = static_cast<float *>(p);
		logits_bytes_ = bytes;
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Shared-slab wire conversion helpers                                */
	/* ------------------------------------------------------------------ */

	int enqueue_export_f32_to_shared(float *src_f32,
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
			auto *dst_base = reinterpret_cast<uint16_t *>(static_cast<uintptr_t>(info.r9700_gpuva));
			return launch(fn_pack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock,
				      static_cast<const float *>(src_f32), dst_base,
				      static_cast<uint64_t>(byte_offset >> 1), static_cast<uint32_t>(n_elems));
		}

		if (!info.cpu_ptr)
			return -EIO;
		uint8_t *dst_host = static_cast<uint8_t *>(info.cpu_ptr) + byte_offset;
		if (wire_f32)
			return memcpy_async(dst_host, src_f32, n_bytes, kHipMemcpyDeviceToHost);

		int rc = ensure_wire_f16_buf(n_bytes);
		if (rc != 0)
			return rc;
		rc = launch(fn_pack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock,
			    static_cast<const float *>(src_f32), static_cast<uint16_t *>(wire_f16_buf_),
			    static_cast<uint64_t>(0u), static_cast<uint32_t>(n_elems));
		if (rc != 0)
			return rc;
		return memcpy_async(dst_host, wire_f16_buf_, n_bytes, kHipMemcpyDeviceToHost);
	}

	int enqueue_import_f32_from_shared(const struct macrdna_metal_buf_info &info,
					   size_t byte_offset,
					   float *dst_f32,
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
				const void *src_dev = reinterpret_cast<const void *>(
					static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
				return memcpy_async(dst_f32, src_dev, n_bytes, kHipMemcpyDeviceToDevice);
			}
			const auto *src_base = reinterpret_cast<const uint16_t *>(
				static_cast<uintptr_t>(info.r9700_gpuva));
			return launch(fn_unpack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock,
				      src_base, dst_f32, static_cast<uint64_t>(byte_offset >> 1),
				      static_cast<uint32_t>(n_elems));
		}

		if (!info.cpu_ptr)
			return -EIO;
		const uint8_t *src_host = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
		if (wire_f32)
			return memcpy_async(dst_f32, src_host, n_bytes, kHipMemcpyHostToDevice);

		int rc = ensure_wire_f16_buf(n_bytes);
		if (rc != 0)
			return rc;
		rc = memcpy_async(wire_f16_buf_, src_host, n_bytes, kHipMemcpyHostToDevice);
		if (rc != 0)
			return rc;
		return launch(fn_unpack_f16_, grid_for(n_elems, kEltBlock), 1u, kEltBlock,
			      static_cast<const uint16_t *>(wire_f16_buf_), dst_f32,
			      static_cast<uint64_t>(0u), static_cast<uint32_t>(n_elems));
	}

	/* ------------------------------------------------------------------ */
	/* Visit-range, depth-state, and split-MoE helpers                    */
	/* ------------------------------------------------------------------ */

	bool owns_full_stack() const
	{
		return !experts_only_ && layer_start_ == 0u && layer_end_ == cfg_.n_layers;
	}

	void clear_split_state()
	{
		split_visit_       = 0xFFFFFFFFu;
		split_n_tokens_    = 0u;
		split_batched_     = false;
		split_local_ready_ = false;
		split_slot_id_     = 0u;
		split_pos_         = 0u;
		split_depth_cur_   = HipDepthCursor{};
		split_batch_items_.clear();
		split_pre_hidden_.clear();
	}

	/*
	 * Resolve [arg_start, arg_end) to visit indices [v_start, v_end).
	 *
	 * Compatibility sentinel: when this backend owns the full physical stack
	 * (`owns_full_stack() == true`), callers using the single-GPU convention
	 * `(0, cfg_.n_layers)` map to the full visit schedule `[0, n_visits)`.
	 * Partial-stack backends (`!owns_full_stack()`) always interpret
	 * `[arg_start, arg_end)` strictly as visit indices and reject any visit
	 * whose physical layer falls outside `[layer_start_, layer_end_)`.
	 */
	int resolve_visit_range(uint32_t arg_start, uint32_t arg_end,
				uint32_t &v_start, uint32_t &v_end) const
	{
		if (!model_loaded_ || experts_only_ || schedule_.empty())
			return -EINVAL;
		if (arg_start == arg_end) {
			v_start = arg_start;
			v_end   = arg_end;
			return 0;
		}
		const uint32_t n_visits = static_cast<uint32_t>(schedule_.size());
		if (owns_full_stack() && arg_start == 0u && arg_end == cfg_.n_layers) {
			v_start = 0u;
			v_end   = n_visits;
			return 0;
		}
		if (arg_start > arg_end || arg_end > n_visits)
			return -EINVAL;
		for (uint32_t v = arg_start; v < arg_end; v++) {
			const uint32_t l = schedule_[v].layer;
			if (l < layer_start_ || l >= layer_end_)
				return -EINVAL;
		}
		v_start = arg_start;
		v_end   = arg_end;
		return 0;
	}

	void prune_dead_loop_state(HipDepthCursor &cur, uint32_t next_v) const
	{
		const Inkling2Params &ik  = cfg_.inkling2;
		const uint32_t n_prelude  = ik.loop_start;
		const uint32_t core_len   = ik.loop_end - ik.loop_start;
		const uint32_t core_end_v = n_prelude + ik.loop_passes * core_len;
		if (next_v >= core_end_v) {
			cur.has_prelude_x = false;
			cur.n_bank        = 0u;
			cur.has_bank      = false;
		} else if (next_v > n_prelude && core_len > 0u &&
			   schedule_[next_v].core && schedule_[next_v].layer == ik.loop_start) {
			cur.n_bank   = 0u;
			cur.has_bank = false;
		}
	}

	int prepare_visit_boundary(HipDepthCursor &cur, uint32_t v, uint32_t n, uint32_t t0,
				   bool &has_msgs)
	{
		has_msgs = false;
		const Inkling2Params &ik     = cfg_.inkling2;
		const uint32_t n_prelude     = ik.loop_start;
		const uint32_t core_len      = ik.loop_end - ik.loop_start;
		const uint32_t core_end_v    = n_prelude + ik.loop_passes * core_len;
		const uint32_t n_prelude_blks = inkling2_prelude_blocks(cfg_);
		const size_t   row           = static_cast<size_t>(t0) * cfg_.d_model;
		const size_t   span          = static_cast<size_t>(n) * cfg_.d_model * sizeof(float);

		if (v == n_prelude && core_len > 0u) {
			if (ik.loop_passes > 1u) {
				int rc = memcpy_async(s_.prelude_x + row, s_.x + row, span, kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
				cur.has_prelude_x = true;
			} else {
				cur.has_prelude_x = false;
			}
			cur.n_bank   = 0u;
			cur.has_bank = false;
		} else if (schedule_[v].core && schedule_[v].pass > 0u &&
			   schedule_[v].layer == ik.loop_start) {
			if (!cur.has_prelude_x || cur.nb < n_prelude_blks)
				return -EINVAL;
			const uint32_t nbank = (cur.nb > n_prelude_blks + 1u)
						       ? (cur.nb - n_prelude_blks - 1u)
						       : 0u;
			if (nbank > n_bank_)
				return -EINVAL;
			int rc = 0;
			if (nbank > 0u) {
				const float *src_blocks =
					s_.blocks + static_cast<size_t>(n_prelude_blks + 1u) * blk_stride() + row;
				rc = k_copy_bank(src_blocks, s_.bank + row, blk_stride(), n * cfg_.d_model, nbank);
			}
			if (rc == 0)
				rc = memcpy_async(s_.bank_out + row, s_.x + row, span, kHipMemcpyDeviceToDevice);
			if (rc == 0)
				rc = memcpy_async(s_.x + row, s_.prelude_x + row, span, kHipMemcpyDeviceToDevice);
			if (rc != 0)
				return rc;
			cur.n_bank   = nbank;
			cur.has_bank = true;
			cur.nb       = n_prelude_blks;
			if (schedule_[v].pass + 1u >= ik.loop_passes)
				cur.has_prelude_x = false;
		} else if (v == core_end_v) {
			cur.has_prelude_x = false;
			cur.n_bank        = 0u;
			cur.has_bank      = false;
		}

		if (schedule_[v].core && schedule_[v].pass > 0u) {
			if (!cur.has_bank)
				return -EINVAL;
			const uint32_t l = schedule_[v].layer;
			int rc = k_mix(s_.bank + row, blk_stride(), cur.n_bank, s_.bank_out + row,
				       layers_[l].msg_query, nullptr, s_.msgs + row, blk_stride(), n,
				       kInkling2CtrlCount, cfg_.d_model, kMixNormEps, 0.0f);
			if (rc != 0)
				return rc;
			has_msgs = true;
		}
		return 0;
	}

	int validate_split_moe_shared(macrdna_metal_buf_t *shared,
				      uint32_t n_tokens,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      struct macrdna_metal_buf_info &info) const
	{
		int rc = macrdna_metal_buf_get_info(shared, &info);
		if (rc != 0 || !info.cpu_ptr)
			return rc != 0 ? rc : -EIO;
		const size_t in_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t in_bytes = in_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		const size_t route_entries = static_cast<size_t>(n_tokens) * cfg_.n_experts_used;
		const size_t route_bytes = sizeof(MoeRouteHeader) +
					   route_entries * (sizeof(int32_t) + sizeof(float));
		if (in_offset > info.size || in_bytes > info.size - in_offset ||
		    route_offset > info.size || route_bytes > info.size - route_offset)
			return -EINVAL;
		if ((route_offset & 3u) != 0u)
			return -EINVAL;
		if (wire_f32 && (in_offset & 3u) != 0u)
			return -EINVAL;
		if (!wire_f32 && (in_offset & 1u) != 0u)
			return -EINVAL;
		return 0;
	}

	int finish_split_moe_route(uint32_t visit,
				   uint32_t phys_layer,
				   uint32_t n_tokens,
				   uint32_t remote_exp_start,
				   uint32_t remote_exp_end,
				   const struct macrdna_metal_buf_info &info,
				   size_t in_offset,
				   size_t route_offset,
				   bool wire_f32,
				   uint32_t *out_remote_active)
	{
		const HipInkLayer &lw = layers_[phys_layer];
		const uint32_t E      = cfg_.n_experts;
		const uint32_t top_k  = cfg_.n_experts_used;
		const size_t   nd     = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t   total_tk = static_cast<size_t>(n_tokens) * top_k;

		if (moe_wts_pending_) {
			int rc = sync();
			if (rc != 0)
				return rc;
		}

		/* Route without down_scale so the shared route table matches Inkling2CpuBackend's wire contract. */
		int rc = mm(s_.f, n_tokens, lw.router, s_.router_logits);
		if (rc == 0)
			rc = launch(fn_router_, n_tokens, 1u, kAttnBlock,
				    static_cast<const float *>(s_.router_logits),
				    static_cast<const float *>(lw.router_bias),
				    static_cast<const float *>(nullptr), s_.ids, s_.wts, E, top_k,
				    static_cast<uint32_t>(cfg_.expert_weights_norm ? 1u : 0u),
				    cfg_.expert_weights_scale);
		if (rc == 0)
			rc = enqueue_export_f32_to_shared(s_.f, nd, info, in_offset, wire_f32);
		if (rc != 0) {
			(void)sync();
			return rc;
		}

		host_moe_ids_.resize(total_tk);
		host_moe_weights_.resize(total_tk);
		rc = memcpy_async(host_moe_ids_.data(), s_.ids, total_tk * sizeof(int32_t),
				  kHipMemcpyDeviceToHost);
		if (rc == 0)
			rc = memcpy_async(host_moe_weights_.data(), s_.wts, total_tk * sizeof(float),
					  kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;
		if (!split_batched_) {
			if (scope_capture_active(scope_plan_, scope_capture_) && n_tokens > 0u) {
				scope_record_routing(visit, host_moe_ids_, host_moe_weights_,
						     n_tokens - 1u, *scope_plan_, *scope_capture_);
			}
		} else {
			const size_t lim = std::min<size_t>(
				n_tokens, std::min(scope_batch_plans_.size(), scope_batch_captures_.size()));
			for (size_t i = 0u; i < lim; i++) {
				if (scope_capture_active(scope_batch_plans_[i], scope_batch_captures_[i])) {
					scope_record_routing(visit, host_moe_ids_, host_moe_weights_,
							     static_cast<uint32_t>(i),
							     *scope_batch_plans_[i],
							     *scope_batch_captures_[i]);
				}
			}
		}

		uint32_t remote_active = 0u;
		for (int32_t eid : host_moe_ids_) {
			if (eid >= 0 &&
			    static_cast<uint32_t>(eid) >= remote_exp_start &&
			    static_cast<uint32_t>(eid) < remote_exp_end)
				remote_active++;
		}

		if (remote_active > 0u) {
			MoeRouteHeader hdr{};
			hdr.n_tokens        = n_tokens;
			hdr.top_k           = top_k;
			hdr.n_active_remote = remote_active;
			hdr.reserved        = 0u;

			uint8_t *rp = static_cast<uint8_t *>(info.cpu_ptr) + route_offset;
			std::memcpy(rp, &hdr, sizeof(hdr));
			rp += sizeof(hdr);
			std::memcpy(rp, host_moe_ids_.data(), total_tk * sizeof(int32_t));
			rp += total_tk * sizeof(int32_t);
			std::memcpy(rp, host_moe_weights_.data(), total_tk * sizeof(float));
		}

		/* Fold per-expert down_scale into device s_.wts for local expert execution when non-unit. */
		if (exp_end_ > exp_start_ && !lw.down_scale_is_ones) {
			for (size_t i = 0u; i < total_tk; i++) {
				const int32_t eid = host_moe_ids_[i];
				if (eid >= 0 && static_cast<uint32_t>(eid) < lw.host_down_scale.size())
					host_moe_weights_[i] *= lw.host_down_scale[static_cast<uint32_t>(eid)];
			}
			rc = memcpy_async(s_.wts, host_moe_weights_.data(), total_tk * sizeof(float),
					  kHipMemcpyHostToDevice);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			moe_wts_pending_ = true;
		}

		*out_remote_active = remote_active;
		split_visit_       = visit;
		split_n_tokens_    = n_tokens;
		return 0;
	}

	bool use_grouped_moe(const HipInkLayer &lw, uint32_t n_tokens) const
	{
		const uint32_t n_local = exp_end_ - exp_start_;
		return n_tokens >= kMoeGroupMinTokens &&
		       n_local > 0u && n_local <= kMoeGroupMaxLocalExperts &&
		       active_matmul_path() != MatmulPath::Scalar &&
		       s_.moe_tile_map != nullptr && n_local <= s_.moe_group_n_local &&
		       static_cast<uint64_t>(n_tokens) * cfg_.n_experts_used <=
			       std::numeric_limits<uint32_t>::max() &&
		       quant_registry_.supports_grouped_moe_situ_layer(lw.gate_up, lw.down);
	}

	int run_moe_local_experts(const HipInkLayer &lw,
				  uint32_t n_tokens,
				  float *f_in,
				  int32_t *ids,
				  float *wts,
				  float *act,
				  float *moe_out) const
	{
		const uint32_t d    = cfg_.d_model;
		const uint32_t topk = cfg_.n_experts_used;
		const uint32_t ff   = cfg_.d_ff_expert;
		const uint32_t e0   = exp_start_;
		const uint32_t e1   = exp_end_;
		if (e0 >= e1)
			return memset_async(moe_out, 0, static_cast<size_t>(n_tokens) * d * sizeof(float));

		const Inkling2Params &ik = cfg_.inkling2;
		if (use_grouped_moe(lw, n_tokens)) {
			const uint32_t n_local   = e1 - e0;
			const uint32_t n_slots   = n_tokens * topk;
			const uint32_t max_tiles = moe_max_group_tiles(n_tokens, topk, n_local, kMoeGroupTileM);
			const HipQuantLaunchCtx lc = quant_launch_ctx();

			/* 1. Counting sort of (token, slot) pairs by local expert */
			int rc = launch(fn_moe_group_, 1u, 1u, kEltBlock,
					static_cast<const int32_t *>(ids),
					s_.moe_expert_offsets, s_.moe_sorted_tok_idx, s_.moe_tok_slot_map,
					s_.moe_tile_map, s_.moe_tile_count,
					n_tokens, topk, e0, e1);
			if (rc != 0)
				return rc;

			/* 2. Gather activations into expert order */
			rc = launch(fn_moe_gather_, n_slots, 1u, kEltBlock,
				    static_cast<const float *>(f_in),
				    static_cast<const uint32_t *>(s_.moe_sorted_tok_idx),
				    static_cast<const uint32_t *>(s_.moe_expert_offsets),
				    s_.moe_sorted_x, n_local, d);
			if (rc != 0)
				return rc;

			/* 3. Grouped SiTU WMMA gate + up -> act (sorted_act) */
			rc = quant_registry_.launch_moe_grouped_gate_up_situ(
				lc, s_.moe_sorted_x, lw.gate_up, lw.gate_up_scale,
				s_.moe_tile_map, s_.moe_tile_count, act, max_tiles,
				d, ff, e0, ik.situ_beta, ik.situ_linear_beta);
			if (rc != 0)
				return rc;

			/* 4. Grouped down WMMA -> sorted_out (aliases s_.moe_sorted_x) */
			rc = quant_registry_.launch_moe_grouped_down(
				lc, act, lw.down, s_.moe_tile_map, s_.moe_tile_count,
				s_.moe_sorted_x, max_tiles, ff, d, n_slots);
			if (rc != 0)
				return rc;

			/* 5. Deterministic weighted un-group (down_scale already folded into wts) */
			return launch(fn_moe_ungroup_, grid_for(d, kEltBlock), n_tokens, kEltBlock,
				      static_cast<const float *>(s_.moe_sorted_x),
				      static_cast<const uint32_t *>(s_.moe_tok_slot_map),
				      static_cast<const float *>(wts),
				      moe_out, n_tokens, d, topk);
		}

		/* Scalar path (decode n_tokens < 8 or explicit MatmulPath::Scalar) */
		int rc = quant_registry_.launch_moe_gate_up_situ(
			quant_launch_ctx(), f_in, lw.gate_up, ids, lw.gate_up_scale, act,
			n_tokens, d, ff, topk, e0, e1, ik.situ_beta, ik.situ_linear_beta);
		if (rc == 0)
			rc = quant_registry_.launch_moe_down(
				quant_launch_ctx(), act, lw.down, ids, wts, moe_out,
				n_tokens, d, ff, topk, e0, e1);
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* Forward                                                            */
	/* ------------------------------------------------------------------ */

	int run_visit_range(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0,
			    uint32_t v_start, uint32_t v_end, HipDepthCursor &cur,
			    bool use_step_args = false,
			    const scope::ScopePlan *plan = nullptr,
			    scope::ScopeStepCapture *cap = nullptr)
	{
		for (uint32_t v = v_start; v < v_end; v++) {
			bool has_msgs = false;
			int rc = prepare_visit_boundary(cur, v, n, t0, has_msgs);
			if (rc != 0)
				return rc;
			rc = run_visit(slot, pos, n, t0, v, cur.nb, has_msgs, use_step_args, plan, cap);
			if (rc != 0)
				return rc;
		}
		prune_dead_loop_state(cur, v_end);
		return 0;
	}

	/*
	 * Cross-pass controller: dst = cur - tanh(forget) * cur + tanh(gain) * msg with the gates read
	 * from [rms(cur); rms(msg)]. `dst` may alias `cur`.
	 */
	int control(const float *cur, const float *msg, const HipInkLayer &lw, uint32_t ctrl, uint32_t n,
		    float *dst)
	{
		const uint32_t d    = cfg_.d_model;
		int            rc   = k_ctrl_concat(cur, msg, s_.ctrl_g, n, d);
		if (rc == 0)
			rc = mm(s_.ctrl_g, n, lw.ctrl_down[ctrl], s_.ctrl_low);
		if (rc == 0)
			rc = mm(s_.ctrl_low, n, lw.ctrl_gain[ctrl], s_.ctrl_gain);
		if (rc == 0)
			rc = mm(s_.ctrl_low, n, lw.ctrl_forget[ctrl], s_.ctrl_forget);
		if (rc == 0)
			rc = k_ctrl_apply(cur, msg, s_.ctrl_gain, s_.ctrl_forget, dst, n * d);
		return rc;
	}

	/* Executes attention, residual update, and pre-MoE depth-mix/norm; leaves FFN input in row t0 of s_.f. */
	int run_visit_pre_moe(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0, size_t visit,
			      uint32_t &nb, bool msgs, bool use_step_args = false,
			      const scope::ScopePlan *plan = nullptr,
			      scope::ScopeStepCapture *scope_cap = nullptr,
			      const float *h_before_opt = nullptr)
	{
		const Inkling2Params &ik    = cfg_.inkling2;
		const uint32_t        layer = schedule_[visit].layer;
		const HipInkLayer    &lw    = layers_[layer];
		const HipVisitState  &vs    = vstate_[visit];
		uint8_t *arena = static_cast<uint8_t *>(slots_[slot]);

		const uint32_t d   = cfg_.d_model;
		const uint32_t H   = cfg_.n_heads;
		const uint32_t Hkv = cfg_.n_kv_heads;
		const uint32_t hd  = cfg_.head_dim;
		const uint32_t qd  = H * hd;
		const uint32_t kvd = Hkv * hd;
		const uint32_t R   = ik.rel_dim;
		const uint32_t K   = ik.shortconv_kernel;
		const uint32_t P   = K - 1u;
		const size_t   cap = s_.cap;
		const size_t   dsz = d;

		/* Row t0 of a [comp][cap][width] scratch buffer. */
		auto rowp = [&](float *base, size_t comp, size_t width) {
			return base + (comp * cap + t0) * width;
		};
		float    *x      = rowp(s_.x, 0u, dsz);
		float    *hist   = reinterpret_cast<float *>(arena + vs.conv_off);
		uint8_t  *kcache = static_cast<uint8_t *>(kv_k_[visit]);
		uint8_t  *vcache = static_cast<uint8_t *>(kv_v_[visit]);
		int       rc     = 0;

		/*
		 * Paged K / V addressing of this visit (engine/kernels/inkling2_ops.hip): a sliding visit rings over its
		 * slot's private blocks (ring / ring_base arguments, no table read), every other visit reads the slot's
		 * row of the device block table. Row sizes follow the configured K / V cache types.
		 */
		const uint32_t  ring      = kv_.visit(static_cast<uint32_t>(visit)).ring_blocks;
		const uint32_t  ring_base = ring * slot;
		const uint32_t *table     = (ring != 0u)
						    ? static_cast<const uint32_t *>(dummy_buf_)
						    : static_cast<const uint32_t *>(block_table_buf_) +
							      static_cast<size_t>(slot) * kv_.pool().max_blocks_per_slot();
		const uint32_t  kt  = static_cast<uint32_t>(kv_.type_k());
		const uint32_t  vt  = static_cast<uint32_t>(kv_.type_v());
		const uint32_t  krb = static_cast<uint32_t>(kv_.k_row_bytes());
		const uint32_t  vrb = static_cast<uint32_t>(kv_.v_row_bytes());


		const bool want_reads = (plan != nullptr && scope_cap != nullptr &&
					 (plan->flags & scope::kScopeCaptureWrites) != 0u && n > 0u);
		if (want_reads && lw.attn_res_nq > 0u) {
			std::vector<float> read_w;
			rc = scope_compute_attn_res_reads(nb, t0 + n - 1u, lw.attn_res_query,
							  lw.attn_res_nq, h_before_opt, read_w);
			if (rc != 0)
				return rc;
			scope_record_reads(static_cast<uint32_t>(visit), read_w, *plan, *scope_cap);
		}
		/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
		const uint32_t nq = lw.attn_res_nq;
		float *in[3] = {rowp(s_.in, 0u, dsz), rowp(s_.in, 1u, dsz), rowp(s_.in, 2u, dsz)};
		const float *qin = in[0];
		const float *kin = in[0];
		const float *vin = in[0];
		if (!msgs && nq > 0u) {
			/* Fused depth-mix + input RMSNorm directly into in[0..nq). */
			rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.attn_res_query,
				   lw.in_norm_w, in[0], blk_stride(), n, nq, d, kMixNormEps, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			if (!lw.swa) {
				kin = in[1];
				vin = in[2];
			}
		} else {
			const float *src[3] = {x, x, x};
			if (nq > 0u) {
				float *mixed = rowp(s_.mix, 0u, dsz);
				rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.attn_res_query,
					   nullptr, mixed, blk_stride(), n, nq, d, kMixNormEps, 0.0f);
				if (rc != 0)
					return rc;
				for (uint32_t j = 0u; j < 3u; j++)
					src[j] = mixed + (lw.swa ? 0u : j) * cap * dsz;
			}
			if (msgs) {
				for (uint32_t j = 0u; j < 3u; j++) {
					rc = control(src[j], rowp(s_.msgs, j, dsz), lw, j, n, in[j]);
					if (rc == 0)
						rc = k_rmsnorm(in[j], lw.in_norm_w + static_cast<size_t>(j) * dsz,
							       in[j], n, d, cfg_.rms_eps);
					if (rc != 0)
						return rc;
				}
				kin = in[1];
				vin = in[2];
			} else if (lw.swa) {
				rc = k_rmsnorm(src[0], lw.in_norm_w, in[0], n, d, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			} else {
				for (uint32_t j = 0u; j < 3u; j++) {
					rc = k_rmsnorm(src[j], lw.in_norm_w + static_cast<size_t>(j) * dsz,
						       in[j], n, d, cfg_.rms_eps);
					if (rc != 0)
						return rc;
				}
				kin = in[1];
				vin = in[2];
			}
		}

		float *q     = rowp(s_.q, 0u, qd);
		float *k     = rowp(s_.k, 0u, kvd);
		float *val   = rowp(s_.v, 0u, kvd);
		float *rel   = rowp(s_.rel, 0u, static_cast<size_t>(H) * R);
		float *sink  = rowp(s_.sink, 0u, H);
		float *gate  = rowp(s_.gate, 0u, qd);
		float *dyn_k = rowp(s_.dyn_k, 0u, static_cast<size_t>(K) * Hkv);
		float *dyn_v = rowp(s_.dyn_v, 0u, static_cast<size_t>(K) * Hkv);
		rc = mm(qin, n, lw.wq, q);
		if (rc == 0)
			rc = mm(kin, n, lw.wk, k);
		if (rc == 0)
			rc = mm(vin, n, lw.wv, val);
		if (rc == 0)
			rc = mm(qin, n, lw.wrel, rel);
		if (rc == 0)
			rc = mm(qin, n, lw.wsink, sink);
		if (rc == 0)
			rc = mm(qin, n, lw.wgate, gate);
		if (rc == 0 && !lw.swa) {
			rc = mm(kin, n, lw.k_conv_proj, dyn_k);
			if (rc == 0)
				rc = mm(vin, n, lw.v_conv_proj, dyn_v);
		}
		if (rc != 0)
			return rc;

		/* Short convolutions of K and V (dynamic taps on full-attention layers). */
		float *kc = rowp(s_.kc, 0u, kvd);
		float *vc = rowp(s_.vc, 0u, kvd);
		rc = k_conv(k, lw.k_conv, lw.swa ? nullptr : dyn_k, hist, kc, n, kvd, K, lw.swa ? 0u : Hkv);
		if (rc == 0)
			rc = k_conv(val, lw.v_conv, lw.swa ? nullptr : dyn_v,
				    hist + static_cast<size_t>(kvd) * P, vc, n, kvd, K, lw.swa ? 0u : Hkv);
		if (rc != 0)
			return rc;

		/* Q / K / R / V preparation and attention over the paged cache; single-token decode fuses the KV commit. */
		float         *att    = rowp(s_.att, 0u, qd);
		const uint32_t tau    = lw.swa ? 0u : 1u;
		const uint32_t window = lw.swa ? ik.sliding_window : 0u;
		if (n == 1u && use_step_args) {
			/*
			 * HIP Graph step: the position comes from DecodeStepArgs and the block table is read when the graph
			 * replays, so one recording holds at every position, across block boundaries included.
			 */
			rc = launch(fn_qkrv_kv_commit_ind_, grid_for(2u * H + 2u * Hkv, 4u), 1u, kAttnBlock,
				    q, rel, static_cast<const float *>(kc), static_cast<const float *>(vc),
				    static_cast<const float *>(lw.q_clip), static_cast<const float *>(lw.rel_clip),
				    kcache, vcache, table, static_cast<const uint32_t *>(d_step_args_), H, Hkv, hd, R,
				    tau, ik.log_scale_floor, kt, vt, krb, vrb, ring, ring_base,
				    ik.log_scale_alpha, ik.qk_clip, ik.rel_clip, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			rc = launch(fn_attention_ind_, 1u, H, kAttnBlock,
				    static_cast<const float *>(q), static_cast<const float *>(rel),
				    static_cast<const float *>(sink), static_cast<const float *>(gate),
				    static_cast<const uint8_t *>(kcache), static_cast<const uint8_t *>(vcache),
				    static_cast<const float *>(lw.rel_bias), att, table,
				    static_cast<const uint32_t *>(d_step_args_), H, Hkv, hd, R, window, kt, vt, krb, vrb,
				    ring, ring_base, lw.rel_extent);
			if (rc != 0)
				return rc;
		} else if (n == 1u) {
			rc = launch(fn_qkrv_kv_commit_, grid_for(2u * H + 2u * Hkv, 4u), 1u, kAttnBlock,
				    q, rel, static_cast<const float *>(kc), static_cast<const float *>(vc),
				    static_cast<const float *>(lw.q_clip), static_cast<const float *>(lw.rel_clip),
				    kcache, vcache, table, H, Hkv, hd, R, pos, tau, ik.log_scale_floor, kt, vt, krb, vrb,
				    ring, ring_base, ik.log_scale_alpha, ik.qk_clip, ik.rel_clip, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			/* The commit has stored the token's own K / V: the cache holds every key (cache_end = pos + 1). */
			rc = launch(fn_attention_, 1u, H, kAttnBlock,
				    static_cast<const float *>(q), static_cast<const float *>(rel),
				    static_cast<const float *>(sink), static_cast<const float *>(gate),
				    static_cast<const uint8_t *>(kcache), static_cast<const uint8_t *>(vcache),
				    static_cast<const uint8_t *>(kcache), static_cast<const uint8_t *>(vcache),
				    static_cast<const float *>(lw.rel_bias), att, table, H, Hkv, hd, R, pos, window,
				    pos + 1u, kt, vt, krb, vrb, ring, ring_base, lw.rel_extent);
			if (rc != 0)
				return rc;
		} else {
			uint8_t *kstage = s_.kstage + static_cast<size_t>(t0) * Hkv * krb;
			uint8_t *vstage = s_.vstage + static_cast<size_t>(t0) * Hkv * vrb;
			rc = launch(fn_qkrv_prep_, grid_for(2u * H + 2u * Hkv, 4u), n, kAttnBlock,
				    q, rel, static_cast<const float *>(kc), static_cast<const float *>(vc),
				    static_cast<const float *>(lw.q_clip), static_cast<const float *>(lw.rel_clip),
				    kstage, vstage, H, Hkv, hd, R, pos, tau, ik.log_scale_floor, kt, vt, krb, vrb,
				    ik.log_scale_alpha, ik.qk_clip, ik.rel_clip, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			/* The chunk's own keys (j >= pos) are still staged; everything before it is in the cache. */
			rc = launch(fn_attention_, n, H, kAttnBlock,
				    static_cast<const float *>(q), static_cast<const float *>(rel),
				    static_cast<const float *>(sink), static_cast<const float *>(gate),
				    static_cast<const uint8_t *>(kstage), static_cast<const uint8_t *>(vstage),
				    static_cast<const uint8_t *>(kcache), static_cast<const uint8_t *>(vcache),
				    static_cast<const float *>(lw.rel_bias), att, table, H, Hkv, hd, R, pos, window, pos,
				    kt, vt, krb, vrb, ring, ring_base, lw.rel_extent);
			if (rc != 0)
				return rc;
			/* A ring keeps the newest 16 * ring tokens: the older ones of a long chunk would be overwritten. */
			const uint32_t keep    = (ring != 0u) ? ring * kKvBlockSize : n;
			const uint32_t first   = (n > keep) ? (n - keep) : 0u;
			const uint32_t n_write = n - first;
			const uint32_t units   = ((krb | vrb) & 1u) ? std::max(krb, vrb) : (std::max(krb, vrb) / 2u);
			rc = launch(fn_kv_commit_, grid_for(static_cast<uint64_t>(n_write) * Hkv * units, kEltBlock), 1u,
				    kEltBlock, static_cast<const uint8_t *>(kstage), static_cast<const uint8_t *>(vstage),
				    kcache, vcache, table, Hkv, krb, vrb, ring, ring_base, pos, first, n_write);
			if (rc != 0)
				return rc;
		}

		/* Output projection + post-convolution. */
		float *o  = rowp(s_.o, 0u, dsz);
		float *o2 = rowp(s_.o2, 0u, dsz);
		rc = mm(att, n, lw.wo, o);
		if (rc == 0)
			rc = k_conv(o, lw.attn_post_conv, nullptr, hist + 2u * static_cast<size_t>(kvd) * P, o2,
				    n, d, K, 0u);
		if (rc != 0)
			return rc;

		/* The first layer of each block opens a new residual stream. */
		const bool opens = (layer % ik.attn_res_block) == 0u;
		if (opens) {
			if (nb >= max_blocks_)
				return -EINVAL;
			float *slot_row = s_.blocks + (static_cast<size_t>(nb) * cap + t0) * dsz;
			rc = k_rmsnorm(x, nullptr, slot_row, n, d, kMixNormEps);
			if (rc != 0)
				return rc;
			nb++;
		}
		rc = k_residual_merge(x, o2, n * d, opens ? 1u : 0u);
		if (rc != 0)
			return rc;

		if (want_reads && lw.attn_res_nq == 0u) {
			std::vector<float> read_w;
			rc = scope_compute_attn_res_reads(nb, t0 + n - 1u, lw.ffn_res_query,
							  1u, nullptr, read_w);
			if (rc != 0)
				return rc;
			scope_record_reads(static_cast<uint32_t>(visit), read_w, *plan, *scope_cap);
		}

		/* Pre-MoE depth mix, optional cross-pass controller, and RMSNorm (fused when !msgs). */
		float *f = rowp(s_.f, 0u, dsz);
		if (!msgs) {
			rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.ffn_res_query,
				   lw.ffn_norm, f, 0u, n, 1u, d, kMixNormEps, cfg_.rms_eps);
		} else {
			rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.ffn_res_query,
				   nullptr, f, 0u, n, 1u, d, kMixNormEps, 0.0f);
			if (rc == 0)
				rc = control(f, rowp(s_.msgs, kInkling2CtrlFfn, dsz), lw, kInkling2CtrlFfn, n, f);
			if (rc == 0)
				rc = k_rmsnorm(f, lw.ffn_norm, f, n, d, cfg_.rms_eps);
		}
		return rc;
	}

	int run_visit(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0, size_t visit, uint32_t &nb,
		      bool msgs, bool use_step_args = false,
		      const scope::ScopePlan *plan = nullptr,
		      scope::ScopeStepCapture *cap = nullptr)
	{
		const Inkling2Params &ik    = cfg_.inkling2;
		const uint32_t        layer = schedule_[visit].layer;
		const HipInkLayer    &lw    = layers_[layer];
		const HipVisitState  &vs    = vstate_[visit];
		uint8_t *arena = static_cast<uint8_t *>(slots_[slot]);

		const uint32_t d    = cfg_.d_model;
		const uint32_t kvd  = cfg_.n_kv_heads * cfg_.head_dim;
		const uint32_t K    = ik.shortconv_kernel;
		const uint32_t P    = K - 1u;
		const uint32_t E    = cfg_.n_experts;
		const uint32_t topk = cfg_.n_experts_used;
		const uint32_t ff   = cfg_.d_ff_expert;
		const size_t   cap_s = s_.cap;
		const size_t   dsz   = d;

		auto rowp = [&](float *base, size_t comp, size_t width) {
			return base + (comp * cap_s + t0) * width;
		};
		float   *x       = rowp(s_.x, 0u, dsz);
		float   *hist    = reinterpret_cast<float *>(arena + vs.conv_off);
		float   *f       = rowp(s_.f, 0u, dsz);
		float   *logits  = rowp(s_.router_logits, 0u, E);
		int32_t *ids     = s_.ids + static_cast<size_t>(t0) * topk;
		float   *wts     = s_.wts + static_cast<size_t>(t0) * topk;
		float   *act     = s_.moe_act + static_cast<size_t>(t0) * topk * ff;
		float   *moe_out = rowp(s_.moe_out, 0u, dsz);

		const bool want_writes  = (plan != nullptr && cap != nullptr &&
					   (plan->flags & scope::kScopeCaptureWrites) != 0u && n > 0u);
		const bool want_lens    = (plan != nullptr && cap != nullptr && n > 0u &&
					   scope_wants_lens_for_visit(static_cast<uint32_t>(visit), *plan));
		const bool want_routing = (plan != nullptr && cap != nullptr &&
					   (plan->flags & scope::kScopeCaptureRouting) != 0u &&
					   n > 0u && cfg_.is_moe() && topk > 0u);

		std::vector<float> h_before;
		int rc = 0;
		if (want_writes) {
			h_before.resize(d);
			rc = memcpy_async(h_before.data(), x + static_cast<size_t>(n - 1u) * d,
					  static_cast<size_t>(d) * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
		}

		rc = run_visit_pre_moe(slot, pos, n, t0, visit, nb, msgs, use_step_args, plan, cap,
				       h_before.empty() ? nullptr : h_before.data());
		if (rc != 0)
			return rc;

		if (moe_wts_pending_) {
			rc = sync();
			if (rc != 0)
				return rc;
		}
		const bool unscaled_router = (want_routing && !lw.down_scale_is_ones);
		rc = mm(f, n, lw.router, logits);
		if (rc == 0)
			rc = launch(fn_router_, n, 1u, kAttnBlock, static_cast<const float *>(logits),
				    static_cast<const float *>(lw.router_bias),
				    unscaled_router ? static_cast<const float *>(nullptr)
						    : static_cast<const float *>(lw.down_scale),
				    ids, wts, E, topk,
				    static_cast<uint32_t>(cfg_.expert_weights_norm ? 1u : 0u),
				    cfg_.expert_weights_scale);
		if (rc == 0 && want_routing) {
			if (unscaled_router) {
				const size_t total_tk = static_cast<size_t>(n) * topk;
				host_moe_ids_.resize(total_tk);
				host_moe_weights_.resize(total_tk);
				rc = memcpy_async(host_moe_ids_.data(), ids,
						  total_tk * sizeof(int32_t), kHipMemcpyDeviceToHost);
				if (rc == 0)
					rc = memcpy_async(host_moe_weights_.data(), wts,
							  total_tk * sizeof(float), kHipMemcpyDeviceToHost);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				rc = sync();
				if (rc != 0)
					return rc;
				scope_record_routing(static_cast<uint32_t>(visit), host_moe_ids_,
						     host_moe_weights_, n - 1u, *plan, *cap);
				for (size_t i = 0u; i < total_tk; i++) {
					const int32_t eid = host_moe_ids_[i];
					if (eid >= 0 && static_cast<size_t>(eid) < lw.host_down_scale.size())
						host_moe_weights_[i] *= lw.host_down_scale[static_cast<size_t>(eid)];
				}
				rc = memcpy_async(wts, host_moe_weights_.data(),
						  total_tk * sizeof(float), kHipMemcpyHostToDevice);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				moe_wts_pending_ = true;
			} else {
				std::vector<int32_t> tok_ids(topk);
				std::vector<float>   tok_wts(topk);
				const size_t last_off = static_cast<size_t>(n - 1u) * topk;
				rc = memcpy_async(tok_ids.data(), ids + last_off,
						  static_cast<size_t>(topk) * sizeof(int32_t),
						  kHipMemcpyDeviceToHost);
				if (rc == 0)
					rc = memcpy_async(tok_wts.data(), wts + last_off,
							  static_cast<size_t>(topk) * sizeof(float),
							  kHipMemcpyDeviceToHost);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				rc = sync();
				if (rc != 0)
					return rc;
				scope_record_routing(static_cast<uint32_t>(visit), tok_ids, tok_wts,
						     0u, *plan, *cap);
			}
		}
		if (rc == 0)
			rc = run_moe_local_experts(lw, n, f, ids, wts, act, moe_out);
		float *moe_out2 = rowp(s_.moe_out2, 0u, dsz);
		if (rc == 0)
			rc = k_conv(moe_out, lw.ffn_post_conv, nullptr,
				    hist + (2u * static_cast<size_t>(kvd) + d) * P, moe_out2, n, d, K, 0u);
		if (rc == 0)
			rc = k_residual_merge(x, moe_out2, n * d, 0u);
		if (rc != 0)
			return rc;
		if (plan && !plan->steer_ops.empty()) {
			rc = scope_apply_steering_slot(static_cast<uint32_t>(visit), pos, t0, n, *plan);
			if (rc != 0)
				return rc;
		}

		if (want_writes || want_lens) {
			std::vector<float> h_after(d);
			rc = memcpy_async(h_after.data(), x + static_cast<size_t>(n - 1u) * d,
					  static_cast<size_t>(d) * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			rc = sync();
			if (rc != 0)
				return rc;
			scope_record_writes_and_lens(static_cast<uint32_t>(visit),
						     h_before.empty() ? nullptr : h_before.data(),
						     h_after.data(), *plan, *cap);
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* State                                                              */
	/* ------------------------------------------------------------------ */

	GpuRuntimeSpec spec_;
	HipApi        api_{};
	struct macrdna_metal_hip_fns hip_alloc_fns_{};
	std::string   device_name_;
	uint64_t      total_vram_bytes_ = 0u;
	hipModule_t   module_   = nullptr;
	hipStream_t   stream_   = nullptr;
	hipEvent_t    sync_ev_  = nullptr;
	mutable bool  stream_dirty_      = false;
	bool          token_ids_pending_ = false;
	bool          moe_wts_pending_   = false;

	/* HIP Graph decode capture (hip_graph_cache.h) */
	HipGraphDecodeCache graph_cache_;
	bool                graph_ready_       = false;   /* runtime API, indirect kernels and step buffer present, no env veto */
	bool                graph_requested_   = true;    /* set_hip_graph_enabled (EngineOptions::enable_hip_graph) */
	uint32_t            graph_gen_         = 0u;      /* bumped whenever a recorded graph's frozen pointers may change */
	void               *d_step_args_       = nullptr; /* kDecodeStepArgsBufferBytes of device memory for DecodeStepArgs */
	DecodeStepArgs      h_step_args_{};
	bool                step_args_pending_ = false;   /* the async upload of h_step_args_ is still in flight */

	HipQuantRegistry quant_registry_;
	const HipQuantOps *extra_ops_   = nullptr; /* optional additional handler, registered before the kernels load */
	void              *extra_state_ = nullptr;
	MatmulPath       matmul_path_ = MatmulPath::Auto;

	hipFunction_t fn_rmsnorm_        = nullptr;
	hipFunction_t fn_mix_            = nullptr;
	hipFunction_t fn_copy_bank_      = nullptr;
	hipFunction_t fn_ctrl_concat_    = nullptr;
	hipFunction_t fn_ctrl_apply_     = nullptr;
	hipFunction_t fn_conv_           = nullptr;
	hipFunction_t fn_qkrv_prep_      = nullptr;
	hipFunction_t fn_qkrv_kv_commit_ = nullptr;
	hipFunction_t fn_attention_      = nullptr;
	hipFunction_t fn_kv_commit_      = nullptr;
	hipFunction_t fn_residual_merge_ = nullptr;
	hipFunction_t fn_router_         = nullptr;
	hipFunction_t fn_softcap_        = nullptr;
	hipFunction_t fn_moe_group_      = nullptr;
	hipFunction_t fn_moe_gather_     = nullptr;
	hipFunction_t fn_moe_ungroup_    = nullptr;
	hipFunction_t fn_pack_f16_       = nullptr;
	hipFunction_t fn_unpack_f16_     = nullptr;
	hipFunction_t fn_add_f16_        = nullptr;
	hipFunction_t fn_add_residual_   = nullptr;
	hipFunction_t fn_scope_steer_    = nullptr;
	hipFunction_t fn_qkrv_kv_commit_ind_ = nullptr;
	hipFunction_t fn_attention_ind_      = nullptr;

	DevPool persist_pool_;
	DevPool weight_pool_;
	DevPool state_pool_;
	DevPool scratch_pool_;
	DevPool wire_pool_;
	DevPool steer_pool_;
	DevPool logits_pool_;
	DevPool registry_pool_; /* handler-owned device tables (ADR 0002 section 7), outside the weight teardown */
	void   *dummy_buf_ = nullptr;

	bool                       model_loaded_ = false;
	ModelConfig                cfg_;
	std::vector<Inkling2Visit> schedule_;
	uint32_t                   max_blocks_   = 0u; /* block-state slots per token */
	uint32_t                   n_bank_       = 0u; /* previous-pass blocks read by the controllers */
	uint32_t                   layer_start_  = 0u;
	uint32_t                   layer_end_    = 0u;
	bool                       has_embed_    = false;
	bool                       has_head_     = false;
	bool                       experts_only_ = false;
	uint32_t                   exp_start_    = 0u;
	uint32_t                   exp_end_      = 0u;

	HipWeight               token_embd_;
	HipWeight               lm_head_;
	float                  *token_embd_norm_  = nullptr;
	float                  *output_norm_      = nullptr;
	float                  *output_res_query_ = nullptr;
	std::vector<HipInkLayer> layers_;

	std::vector<void *>        slots_;      /* one state arena per slot: the convolution histories of the owned visits */
	std::vector<HipVisitState> vstate_;
	size_t                     conv_bytes_  = 0u; /* one slot's arena */
	uint32_t                   max_seq_len_ = 0u;

	/* Paged K / V (Inkling2KvState owns the geometry, the block pool and the snapshot framing). */
	Inkling2KvState        kv_;
	std::vector<void *>    kv_k_;                       /* per visit: K array of 16-token blocks (null when not owned) */
	std::vector<void *>    kv_v_;                       /* per visit: V array */
	void                  *block_table_buf_     = nullptr; /* device mirror of the pool's block table (full visits) */
	std::vector<uint32_t>  host_block_table_;           /* staging for its uploads */
	bool                   block_table_pending_ = false; /* an async copy out of host_block_table_ is in flight */

	HipScratch     s_;
	void          *wire_f16_buf_   = nullptr;
	size_t         wire_f16_bytes_ = 0u;
	void          *steer_buf_      = nullptr;
	size_t         steer_bytes_    = 0u;
	std::vector<float> host_steer_buf_;
	bool           steer_pending_  = false;
	uint32_t       n_hidden_        = 0u;
	uint32_t       final_blocks_    = 0u;
	uint32_t       depth_visit_idx_ = 0u;
	uint32_t       depth_n_tokens_  = 0u;
	HipDepthCursor depth_cur_{};
	float         *logits_buf_   = nullptr;
	size_t         logits_bytes_ = 0u;
	std::vector<int32_t> host_token_ids_;

	/* Transient state across run_layer_split_moe_{begin,local,finish}. */
	uint32_t               split_visit_       = 0xFFFFFFFFu;
	uint32_t               split_n_tokens_    = 0u;
	bool                   split_batched_     = false;
	bool                   split_local_ready_ = false; /* the experts of split_visit_ have run on this backend */
	uint32_t               split_slot_id_     = 0u;
	uint32_t               split_pos_         = 0u;
	HipDepthCursor         split_depth_cur_{}; /* cursor after the pending visit's attention half; committed by finish */
	std::vector<BatchItem> split_batch_items_;
	std::vector<int32_t>   host_moe_ids_;
	std::vector<float>     host_moe_weights_;

	/* Cinder Scope capture helpers */
	static constexpr uint32_t kInk2ScopeCaptureMask =
		scope::kScopeCaptureWrites | scope::kScopeCaptureRouting | scope::kScopeCaptureLens;

	static bool scope_capture_active(const scope::ScopePlan *plan, const scope::ScopeStepCapture *cap)
	{
		return plan != nullptr && cap != nullptr && (plan->flags & kInk2ScopeCaptureMask) != 0u;
	}

	static bool scope_plan_active(const scope::ScopePlan *plan, const scope::ScopeStepCapture *cap)
	{
		return scope_capture_active(plan, cap) || (plan != nullptr && plan->has_intervention());
	}

	int scope_apply_steering_launches(const std::vector<std::pair<uint32_t, const scope::SteerOp *>> &items,
					  uint32_t visit)
	{
		const uint32_t d = cfg_.d_model;
		if (d == 0u || items.empty() || !s_.x)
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
		launches.reserve(items.size());

		for (const auto &entry : items) {
			const uint32_t        token_row = entry.first;
			const scope::SteerOp *op        = entry.second;
			if (!op || op->layer != visit)
				continue;
			const size_t   remove_off = staged.size();
			uint32_t       n_remove   = 0u;
			for (const auto &u : op->remove_basis) {
				if (u.size() != d)
					continue;
				staged.insert(staged.end(), u.begin(), u.end());
				n_remove++;
			}
			const size_t   add_off = staged.size();
			const uint32_t has_add = (op->add_vec.size() == d) ? 1u : 0u;
			if (has_add != 0u)
				staged.insert(staged.end(), op->add_vec.begin(), op->add_vec.end());
			if (n_remove == 0u && has_add == 0u)
				continue;
			launches.push_back(SteerLaunch{token_row, remove_off, add_off, n_remove, has_add});
		}
		if (launches.empty())
			return 0;

		if (steer_pending_) {
			int rc = sync();
			if (rc != 0)
				return rc;
		}
		host_steer_buf_ = std::move(staged);
		const size_t bytes = host_steer_buf_.size() * sizeof(float);
		int rc = ensure_steer_buf(bytes);
		if (rc != 0)
			return rc;
		rc = memcpy_async(steer_buf_, host_steer_buf_.data(), bytes, kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		steer_pending_ = true;

		for (const auto &item : launches) {
			const float *rb_ptr = (item.n_remove > 0u)
						      ? (static_cast<const float *>(steer_buf_) +
							 item.remove_off_floats)
						      : static_cast<const float *>(dummy_buf_);
			const float *av_ptr = (item.has_add != 0u)
						      ? (static_cast<const float *>(steer_buf_) +
							 item.add_off_floats)
						      : static_cast<const float *>(dummy_buf_);
			rc = launch(fn_scope_steer_, 1u, 1u, 256u,
				    s_.x, rb_ptr, av_ptr,
				    d, 1u, item.n_remove, item.has_add, item.token_row);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int scope_apply_steering_slot(uint32_t visit,
				      uint32_t pos_base,
				      uint32_t row_base,
				      uint32_t n_tokens,
				      const scope::ScopePlan &plan)
	{
		if (n_tokens == 0u || plan.steer_ops.empty())
			return 0;
		std::vector<std::pair<uint32_t, const scope::SteerOp *>> items;
		for (const auto &op : plan.steer_ops) {
			if (op.layer != visit)
				continue;
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const int64_t seq_pos = static_cast<int64_t>(pos_base) + static_cast<int64_t>(t);
				if (op.only_at_pos < 0 || op.only_at_pos == seq_pos)
					items.emplace_back(row_base + t, &op);
			}
		}
		return scope_apply_steering_launches(items, visit);
	}

	int scope_apply_steering_batched(uint32_t visit,
					 const BatchItem *batch_items,
					 uint32_t n_tokens)
	{
		if (!batch_items || n_tokens == 0u)
			return 0;
		const size_t n = std::min<size_t>(n_tokens, scope_batch_plans_.size());
		std::vector<std::pair<uint32_t, const scope::SteerOp *>> items;
		for (size_t i = 0u; i < n; i++) {
			const scope::ScopePlan *plan = scope_batch_plans_[i];
			if (!plan || plan->steer_ops.empty())
				continue;
			const int64_t seq_pos = static_cast<int64_t>(batch_items[i].pos);
			for (const auto &op : plan->steer_ops) {
				if (op.layer != visit)
					continue;
				if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
					continue;
				items.emplace_back(static_cast<uint32_t>(i), &op);
			}
		}
		return scope_apply_steering_launches(items, visit);
	}

	static bool scope_wants_lens_for_visit(uint32_t visit, const scope::ScopePlan &plan)
	{
		if ((plan.flags & scope::kScopeCaptureLens) == 0u || plan.lens_layers.empty())
			return false;
		auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), visit);
		return it != plan.lens_layers.end() && *it == visit;
	}

	uint32_t scope_read_k() const
	{
		const uint32_t blk = std::max<uint32_t>(1u, cfg_.inkling2.attn_res_block);
		return 1u + (cfg_.n_layers + blk - 1u) / blk;
	}

	void scope_prepare_capture(const scope::ScopePlan &plan, scope::ScopeStepCapture &cap) const
	{
		const uint32_t V = static_cast<uint32_t>(schedule_.size());
		if (V == 0u)
			return;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u) {
			cap.write_k = 1u;
			if (cap.writes.size() != V)
				cap.writes.assign(V, 0.0f);
			if (cap.shares.size() != V)
				cap.shares.assign(V, 0.0f);
			const uint32_t rk = scope_read_k();
			cap.read_k = rk;
			if (cap.reads.size() != static_cast<size_t>(V) * rk)
				cap.reads.assign(static_cast<size_t>(V) * rk, 0.0f);
		}
		if ((plan.flags & scope::kScopeCaptureRouting) != 0u && cfg_.is_moe() && cfg_.n_experts_used > 0u) {
			const uint32_t k = cfg_.n_experts_used;
			cap.n_moe_layers = V;
			cap.expert_k     = k;
			const size_t tot = static_cast<size_t>(V) * k;
			if (cap.expert_ids.size() != tot)
				cap.expert_ids.assign(tot, 0u);
			if (cap.expert_shares.size() != tot)
				cap.expert_shares.assign(tot, 0u);
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			const size_t n_lens = plan.lens_layers.size();
			const size_t d      = cfg_.d_model;
			if (cap.lens_hidden.size() != n_lens * d)
				cap.lens_hidden.assign(n_lens * d, 0.0f);
			if (cap.lens_captured.size() != n_lens)
				cap.lens_captured.assign(n_lens, 0u);
		}
	}

	int scope_compute_attn_res_reads(uint32_t nb,
					 uint32_t t_last,
					 const float *queries_dev,
					 uint32_t nq,
					 const float *cur_host_opt,
					 std::vector<float> &weights_out)
	{
		const uint32_t d = cfg_.d_model;
		weights_out.assign(static_cast<size_t>(nb) + 1u, 0.0f);
		if (nq == 0u || !queries_dev || d == 0u)
			return 0;
		if (nb == 0u) {
			weights_out[0] = 1.0f;
			return 0;
		}
		std::vector<float> cur_buf;
		const float *cur = cur_host_opt;
		if (!cur) {
			cur_buf.resize(d);
			int rc = memcpy_async(cur_buf.data(), s_.x + static_cast<size_t>(t_last) * d,
					      static_cast<size_t>(d) * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
			cur = cur_buf.data();
		}
		std::vector<float> blk_buf(static_cast<size_t>(nb) * d);
		for (uint32_t b = 0u; b < nb; b++) {
			const float *src = s_.blocks + static_cast<size_t>(b) * blk_stride() +
					   static_cast<size_t>(t_last) * d;
			int rc = memcpy_async(blk_buf.data() + static_cast<size_t>(b) * d, src,
					      static_cast<size_t>(d) * sizeof(float), kHipMemcpyDeviceToHost);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}
		std::vector<float> q_buf(static_cast<size_t>(nq) * d);
		int rc = memcpy_async(q_buf.data(), queries_dev,
				      static_cast<size_t>(nq) * d * sizeof(float), kHipMemcpyDeviceToHost);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
		rc = sync();
		if (rc != 0)
			return rc;

		double ss = 0.0;
		for (uint32_t i = 0u; i < d; i++) {
			const double v = static_cast<double>(cur[i]);
			ss += v * v;
		}
		const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + kMixNormEps);
		std::vector<float> norm_cur(d);
		for (uint32_t i = 0u; i < d; i++)
			norm_cur[i] = cur[i] * inv;

		const float    scale = 1.0f / std::sqrt(static_cast<float>(d));
		const uint32_t ns    = nb + 1u;
		std::vector<float> sc(ns);
		for (uint32_t qi = 0u; qi < nq; qi++) {
			const float *q = q_buf.data() + static_cast<size_t>(qi) * d;
			float m = -std::numeric_limits<float>::infinity();
			for (uint32_t j = 0u; j < ns; j++) {
				const float *sj = (j < nb) ? (blk_buf.data() + static_cast<size_t>(j) * d) : norm_cur.data();
				float dot = 0.0f;
				for (uint32_t i = 0u; i < d; i++)
					dot += q[i] * sj[i];
				sc[j] = dot * scale;
				m = std::max(m, sc[j]);
			}
			float den = 0.0f;
			for (uint32_t j = 0u; j < ns; j++) {
				sc[j] = std::exp(sc[j] - m);
				den += sc[j];
			}
			for (uint32_t j = 0u; j < ns; j++)
				weights_out[j] += (sc[j] / den) / static_cast<float>(nq);
		}
		return 0;
	}

	void scope_record_reads(uint32_t visit,
				const std::vector<float> &weights,
				const scope::ScopePlan &plan,
				scope::ScopeStepCapture &cap) const
	{
		if ((plan.flags & scope::kScopeCaptureWrites) == 0u || cap.read_k == 0u ||
		    visit >= schedule_.size())
			return;
		const size_t dst_off = static_cast<size_t>(visit) * cap.read_k;
		if (dst_off + cap.read_k > cap.reads.size())
			return;
		std::fill_n(cap.reads.data() + dst_off, cap.read_k, 0.0f);
		const size_t n_copy = std::min<size_t>(weights.size(), cap.read_k);
		for (size_t j = 0u; j < n_copy; j++)
			cap.reads[dst_off + j] = weights[j];
	}

	void scope_record_routing(uint32_t visit,
				  const std::vector<int32_t> &exp_ids,
				  const std::vector<float> &exp_weights,
				  uint32_t tok_idx,
				  const scope::ScopePlan &plan,
				  scope::ScopeStepCapture &cap) const
	{
		if ((plan.flags & scope::kScopeCaptureRouting) == 0u || !cfg_.is_moe() ||
		    cfg_.n_experts_used == 0u || visit >= cap.n_moe_layers)
			return;
		const uint32_t top_k = cfg_.n_experts_used;
		const size_t src_off = static_cast<size_t>(tok_idx) * top_k;
		const size_t dst_off = static_cast<size_t>(visit) * top_k;
		if (src_off + top_k > exp_ids.size() || src_off + top_k > exp_weights.size() ||
		    dst_off + top_k > cap.expert_ids.size() || dst_off + top_k > cap.expert_shares.size())
			return;
		double sum_w = 0.0;
		for (uint32_t k = 0u; k < top_k; k++) {
			const float w = exp_weights[src_off + k];
			if (std::isfinite(w) && w > 0.0f)
				sum_w += static_cast<double>(w);
		}
		for (uint32_t k = 0u; k < top_k; k++) {
			const int32_t eid = exp_ids[src_off + k];
			cap.expert_ids[dst_off + k] = (eid >= 0 && eid <= 0xFFFF) ? static_cast<uint16_t>(eid) : 0u;
			const float w = exp_weights[src_off + k];
			if (sum_w > 0.0 && std::isfinite(w) && w > 0.0f) {
				const long q = std::lround((static_cast<double>(w) / sum_w) * 255.0);
				cap.expert_shares[dst_off + k] = static_cast<uint8_t>(std::clamp<long>(q, 0L, 255L));
			} else {
				cap.expert_shares[dst_off + k] = 0u;
			}
		}
	}

	void scope_record_writes_and_lens(uint32_t visit,
					  const float *h_before,
					  const float *h_after,
					  const scope::ScopePlan &plan,
					  scope::ScopeStepCapture &cap) const
	{
		if (!h_after || visit >= schedule_.size())
			return;
		const uint32_t d = cfg_.d_model;
		if ((plan.flags & scope::kScopeCaptureWrites) != 0u && h_before &&
		    visit < cap.writes.size() && visit < cap.shares.size()) {
			const uint32_t phys = schedule_[visit].layer;
			const bool new_block = (phys % cfg_.inkling2.attn_res_block == 0u);
			double delta_sq = 0.0;
			double base_sq  = 0.0;
			for (uint32_t i = 0u; i < d; i++) {
				const double b    = static_cast<double>(h_before[i]);
				const double a    = static_cast<double>(h_after[i]);
				const double diff = new_block ? a : (a - b);
				delta_sq += diff * diff;
				base_sq  += b * b;
			}
			cap.writes[visit] = static_cast<float>(std::sqrt(delta_sq));
			if (visit == 0u) {
				cap.shares[visit] = 0.0f;
			} else {
				const double denom = std::max(std::sqrt(base_sq), 1e-12);
				cap.shares[visit]  = static_cast<float>(std::sqrt(delta_sq) / denom);
			}
		}
		if ((plan.flags & scope::kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
			auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(), visit);
			if (it != plan.lens_layers.end() && *it == visit) {
				const size_t slot_idx = static_cast<size_t>(it - plan.lens_layers.begin());
				if (slot_idx < cap.lens_captured.size() &&
				    (slot_idx + 1u) * d <= cap.lens_hidden.size()) {
					std::memcpy(cap.lens_hidden.data() + slot_idx * d,
						    h_after, static_cast<size_t>(d) * sizeof(float));
					cap.lens_captured[slot_idx] = 1u;
				}
			}
		}
	}

	/* Cinder Scope capture context (non-owning; cleared by RAII guard after each step) */
	const scope::ScopePlan                *scope_plan_    = nullptr;
	scope::ScopeStepCapture               *scope_capture_ = nullptr;
	std::vector<const scope::ScopePlan *>  scope_batch_plans_;
	std::vector<scope::ScopeStepCapture *> scope_batch_captures_;
	std::vector<float>                     split_pre_hidden_;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_inkling2_hip_backend(const std::string &hip_lib_path,
							    const std::string &hsaco_path,
							    const HipQuantOps *extra_ops,
							    void *extra_state)
{
	auto backend = std::make_unique<Inkling2HipBackend>();
	if (backend->init(hip_lib_path, hsaco_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

std::unique_ptr<ComputeBackend> create_inkling2_cuda_backend(const std::string &cuda_lib_path,
							     const std::string &cubin_path,
							     const HipQuantOps *extra_ops,
							     void *extra_state)
{
	auto backend = std::make_unique<Inkling2HipBackend>(cuda_runtime_spec());
	if (backend->init(cuda_lib_path, cubin_path, extra_ops, extra_state) != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
