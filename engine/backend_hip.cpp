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
 *   - 11 GGML quant types: F32, F16, Q4_0, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16
 *   - Heterogeneous MoE expert-split (both primary and experts-only worker)
 *   - Zero-replay per-token recurrent state ring (DeltaNet + PLE)
 *   - Async-only libhrx execution (hipStreamNonBlocking + hipEventDisableTiming)
 *   - Zero-copy Stage 2a shared arena reads/writes directly against r9700_gpuva
 */

#include "backend.h"
#include "ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <mach-o/dyld.h>
#include <memory>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder {
namespace {

/* -------------------------------------------------------------------------- */
/* Minimal dynamic HIP 7 ABI (zero compile-time ROCm header dependency)       */
/* -------------------------------------------------------------------------- */

using hipError_t    = int;
using hipModule_t   = void *;
using hipFunction_t = void *;
using hipStream_t   = void *;
using hipEvent_t    = void *;

constexpr hipError_t   kHipSuccess              = 0;
constexpr int          kHipMemcpyHostToDevice   = 1;
constexpr int          kHipMemcpyDeviceToHost   = 2;
constexpr int          kHipMemcpyDeviceToDevice = 3;
constexpr unsigned int kHipStreamNonBlocking    = 1u;
constexpr unsigned int kHipEventDisableTiming   = 2u;

struct HipApi {
	void *dl = nullptr;

	hipError_t (*hipInit)(unsigned int) = nullptr;
	hipError_t (*hipGetDeviceCount)(int *) = nullptr;
	hipError_t (*hipSetDevice)(int) = nullptr;
	hipError_t (*hipDeviceGetName)(char *, int, int) = nullptr;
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
};

template <typename FnPtr>
bool load_sym(void *dl, const char *name, FnPtr &out, bool required = true)
{
	void *sym = dlsym(dl, name);
	if (!sym) {
		if (required)
			std::fprintf(stderr, "HipBackend: missing HIP symbol '%s'\n", name);
		out = nullptr;
		return !required;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

const char *hip_err_str(const HipApi *api, hipError_t err)
{
	if (api && api->hipGetErrorName) {
		const char *s = api->hipGetErrorName(err);
		if (s)
			return s;
	}
	return "hipError";
}

std::string executable_dir()
{
	uint32_t sz = 0u;
	(void)_NSGetExecutablePath(nullptr, &sz);
	if (sz == 0u)
		return {};
	std::string buf(sz, '\0');
	if (_NSGetExecutablePath(buf.data(), &sz) != 0)
		return {};
	buf.resize(std::strlen(buf.c_str()));
	char resolved[PATH_MAX];
	if (::realpath(buf.c_str(), resolved) != nullptr)
		buf = resolved;
	const size_t slash = buf.find_last_of('/');
	return (slash != std::string::npos) ? buf.substr(0, slash) : std::string{};
}

std::string resolve_hip_lib_path(const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (const char *env = std::getenv("CINDER_HIP_LIB"); env && env[0] != '\0')
		return std::string(env);

	std::vector<std::string> candidates;
	const std::string exe_dir = executable_dir();
	if (!exe_dir.empty()) {
		candidates.emplace_back(exe_dir + "/hip/libamdhip64.dylib");
		candidates.emplace_back(exe_dir + "/libamdhip64.dylib");
		candidates.emplace_back(exe_dir + "/../build/hip/libamdhip64.dylib");
		candidates.emplace_back(exe_dir + "/../third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib");
	}

	candidates.emplace_back("./build/hip/libamdhip64.dylib");
	candidates.emplace_back("../build/hip/libamdhip64.dylib");
	candidates.emplace_back("third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib");
	candidates.emplace_back("../third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib");

	for (const auto &p : candidates) {
		if (access(p.c_str(), R_OK) == 0)
			return p;
	}
	return {};
}

std::string resolve_hsaco_path(const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (const char *env = std::getenv("CINDER_HSACO"); env && env[0] != '\0')
		return std::string(env);

	std::vector<std::string> candidates;
	const std::string exe_dir = executable_dir();
	if (!exe_dir.empty()) {
		candidates.emplace_back(exe_dir + "/engine/r9700_ops.hsaco");
		candidates.emplace_back(exe_dir + "/r9700_ops.hsaco");
		candidates.emplace_back(exe_dir + "/../build/engine/r9700_ops.hsaco");
	}

	candidates.emplace_back("./build/engine/r9700_ops.hsaco");
	candidates.emplace_back("../build/engine/r9700_ops.hsaco");
	candidates.emplace_back("../../build/engine/r9700_ops.hsaco");

	for (const auto &p : candidates) {
		if (access(p.c_str(), R_OK) == 0)
			return p;
	}
	return {};
}

bool read_binary_file(const std::string &path, std::vector<uint8_t> &out)
{
	constexpr std::streamoff kMaxHsacoBytes = 64 * 1024 * 1024;
	std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
	if (!ifs.is_open())
		return false;
	const std::streamoff sz = ifs.tellg();
	if (sz <= 0 || sz > kMaxHsacoBytes)
		return false;
	out.resize(static_cast<size_t>(sz));
	ifs.seekg(0, std::ios::beg);
	return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

const HipApi *acquire_hip_api(const std::string &hip_lib_path, std::string &device_name_out)
{
	static std::mutex g_mu;
	static HipApi     g_api;
	static bool       g_ready = false;
	static std::string g_dev_name;

	std::lock_guard<std::mutex> lk(g_mu);
	if (g_ready) {
		device_name_out = g_dev_name;
		return &g_api;
	}

	std::string resolved = resolve_hip_lib_path(hip_lib_path);
	if (resolved.empty()) {
		std::fprintf(stderr,
			     "HipBackend: could not locate libamdhip64.dylib "
			     "(pass --hip-lib or set CINDER_HIP_LIB)\n");
		return nullptr;
	}

	void *dl = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
	if (!dl) {
		std::fprintf(stderr, "HipBackend: dlopen(%s) failed: %s\n",
			     resolved.c_str(), dlerror());
		return nullptr;
	}

	HipApi api{};
	api.dl = dl;
	bool ok = true;
	ok &= load_sym(dl, "hipInit",                  api.hipInit);
	ok &= load_sym(dl, "hipGetDeviceCount",        api.hipGetDeviceCount);
	ok &= load_sym(dl, "hipSetDevice",             api.hipSetDevice);
	ok &= load_sym(dl, "hipDeviceGetName",         api.hipDeviceGetName);
	(void)load_sym(dl, "hipGetErrorName",          api.hipGetErrorName, false);
	ok &= load_sym(dl, "hipMalloc",                api.hipMalloc);
	ok &= load_sym(dl, "hipFree",                  api.hipFree);
	ok &= load_sym(dl, "hipHostMalloc",            api.hipHostMalloc);
	ok &= load_sym(dl, "hipHostGetDevicePointer",  api.hipHostGetDevicePointer);
	ok &= load_sym(dl, "hipHostFree",              api.hipHostFree);
	ok &= load_sym(dl, "hipMemcpyAsync",           api.hipMemcpyAsync);
	ok &= load_sym(dl, "hipMemsetAsync",           api.hipMemsetAsync);
	ok &= load_sym(dl, "hipModuleLoadData",        api.hipModuleLoadData);
	ok &= load_sym(dl, "hipModuleUnload",          api.hipModuleUnload);
	ok &= load_sym(dl, "hipModuleGetFunction",     api.hipModuleGetFunction);
	ok &= load_sym(dl, "hipModuleLaunchKernel",    api.hipModuleLaunchKernel);
	ok &= load_sym(dl, "hipStreamCreateWithFlags", api.hipStreamCreateWithFlags);
	ok &= load_sym(dl, "hipStreamDestroy",         api.hipStreamDestroy);
	ok &= load_sym(dl, "hipEventCreateWithFlags",  api.hipEventCreateWithFlags);
	ok &= load_sym(dl, "hipEventDestroy",          api.hipEventDestroy);
	ok &= load_sym(dl, "hipEventRecord",           api.hipEventRecord);
	ok &= load_sym(dl, "hipEventSynchronize",      api.hipEventSynchronize);

	if (!ok) {
		dlclose(dl);
		return nullptr;
	}

	hipError_t hrc = api.hipInit(0u);
	if (hrc != kHipSuccess) {
		std::fprintf(stderr, "HipBackend: hipInit(0) failed: %d (%s)\n",
			     hrc, hip_err_str(&api, hrc));
		dlclose(dl);
		return nullptr;
	}

	int count = 0;
	hrc = api.hipGetDeviceCount(&count);
	if (hrc != kHipSuccess || count < 1) {
		std::fprintf(stderr, "HipBackend: hipGetDeviceCount failed: rc=%d count=%d\n",
			     hrc, count);
		/* Avoid dlclose() after hipInit(0) succeeded to prevent libhrx teardown races. */
		return nullptr;
	}

	hrc = api.hipSetDevice(0);
	if (hrc != kHipSuccess) {
		std::fprintf(stderr, "HipBackend: hipSetDevice(0) failed: %d (%s)\n",
			     hrc, hip_err_str(&api, hrc));
		return nullptr;
	}

	char name[128];
	std::memset(name, 0, sizeof(name));
	if (api.hipDeviceGetName(name, static_cast<int>(sizeof(name)), 0) == kHipSuccess &&
	    name[0] != '\0') {
		g_dev_name = name;
	} else {
		g_dev_name = "AMD Radeon AI PRO R9700 (gfx1201)";
	}

	g_api   = api;
	g_ready = true;
	device_name_out = g_dev_name;
	return &g_api;
}

const TensorView *find_tensor_any(const ModelStore &gguf,
				  const std::string &pfx,
				  std::initializer_list<const char *> suffixes)
{
	for (const char *suf : suffixes) {
		if (const TensorView *tv = gguf.find_tensor(pfx + suf))
			return tv;
	}
	return nullptr;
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

constexpr uint32_t kMaxSplitK         = 32u;
constexpr uint32_t kSplitKMinSeq      = 512u;
constexpr uint32_t kHipSplitKTargetWg = 128u; /* 2x 64 R9700 CUs */

inline uint32_t choose_split_k(uint32_t max_seq,
			       uint32_t n_heads,
			       uint32_t n_items,
			       uint32_t target_wg)
{
	if (max_seq < kSplitKMinSeq || n_heads == 0u || n_items == 0u)
		return 1u;
	const uint64_t active_wg = static_cast<uint64_t>(n_heads) * n_items;
	if (active_wg >= target_wg)
		return 1u;
	const uint32_t want   = static_cast<uint32_t>((target_wg + active_wg - 1u) / active_wg);
	const uint32_t by_seq = max_seq / 256u;
	return std::clamp(std::min(want, by_seq), 2u, kMaxSplitK);
}

inline uint64_t kv_pool_row_offset(uint32_t phys_blk,
				   uint32_t kvh,
				   uint32_t off_in_blk,
				   uint32_t n_kv_heads,
				   size_t row_bytes)
{
	return (static_cast<uint64_t>(phys_blk) * n_kv_heads + kvh) *
		       (static_cast<uint64_t>(kKvBlockSize) * row_bytes) +
	       static_cast<uint64_t>(off_in_blk) * row_bytes;
}

/* -------------------------------------------------------------------------- */
/* HIP VRAM weight & state structs                                            */
/* -------------------------------------------------------------------------- */

struct HipWeight {
	void     *buf       = nullptr;
	GgmlType  type      = GgmlType::Unknown;
	uint32_t  K         = 0u;
	uint32_t  R         = 0u;
	uint32_t  row_bytes = 0u;
};

struct HipExpertWeight {
	void     *buf           = nullptr;
	GgmlType  type          = GgmlType::Unknown;
	uint32_t  K             = 0u;
	uint32_t  R             = 0u;
	uint32_t  n_local       = 0u;
	uint32_t  row_bytes     = 0u;
	uint64_t  expert_stride = 0u;
};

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

struct HipLayerWeights {
	LayerKind kind = LayerKind::FullAttention;

	void         *attn_norm_w = nullptr;
	void         *ffn_norm_w  = nullptr;
	HipMhcWeights hc_attn;
	HipMhcWeights hc_ffn;

	/* FullAttention */
	HipWeight attn_q;
	HipWeight attn_k;
	HipWeight attn_v;
	HipWeight attn_output;
	void     *attn_q_bias      = nullptr;
	void     *attn_k_bias      = nullptr;
	void     *attn_v_bias      = nullptr;
	void     *attn_output_bias = nullptr;
	void     *attn_q_norm_w    = nullptr;
	void     *attn_k_norm_w    = nullptr;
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

	/* MoE FFN */
	bool            is_moe            = false;
	bool            moe_fused_gate_up = false;
	bool            has_shared_expert = false;
	uint32_t        exp_start         = 0u;
	uint32_t        exp_end           = 0u;
	HipWeight       ffn_gate_inp;
	HipExpertWeight ffn_gate_exps;
	HipExpertWeight ffn_up_exps;
	HipExpertWeight ffn_gate_up_exps;
	HipExpertWeight ffn_down_exps;
	HipWeight       ffn_gate_shexp;
	HipWeight       ffn_up_shexp;
	HipWeight       ffn_down_shexp;
	void           *ffn_gate_inp_shexp = nullptr;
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

struct HipLayerState {
	/* Contiguous FP16 KV cache (used ONLY by slot-0-only mtp_state_) */
	void  *k_cache  = nullptr;
	void  *v_cache  = nullptr;
	size_t kv_bytes = 0u;

	/* Stage 2b.4 Head-major paged KV pools: [num_blocks, n_kv_heads, 16, row_bytes] */
	void  *k_pool       = nullptr;
	void  *v_pool       = nullptr;
	size_t k_pool_bytes = 0u;
	size_t v_pool_bytes = 0u;

	/* QSA indexer caches */
	void  *idx_k_raw         = nullptr;
	void  *idx_k_pool        = nullptr;
	size_t idx_k_raw_bytes   = 0u;
	size_t idx_k_pool_bytes  = 0u;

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

class HipBackend final : public ComputeBackend {
public:
	HipBackend() = default;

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

	int init(const std::string &hip_lib_path, const std::string &hsaco_path)
	{
		hip_ = acquire_hip_api(hip_lib_path, device_name_);
		if (!hip_)
			return -ENODEV;

		hipError_t hrc = hip_->hipSetDevice(0);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "HipBackend: hipSetDevice(0) failed: %d (%s)\n",
				     hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}

		hip_alloc_fns_.host_malloc             = hip_->hipHostMalloc;
		hip_alloc_fns_.host_get_device_pointer = hip_->hipHostGetDevicePointer;
		hip_alloc_fns_.host_free               = hip_->hipHostFree;

		hrc = hip_->hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking);
		if (hrc != kHipSuccess || !stream_) {
			std::fprintf(stderr, "HipBackend: hipStreamCreateWithFlags failed: %d (%s)\n",
				     hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}

		hrc = hip_->hipEventCreateWithFlags(&sync_ev_, kHipEventDisableTiming);
		if (hrc != kHipSuccess || !sync_ev_) {
			std::fprintf(stderr, "HipBackend: hipEventCreateWithFlags failed: %d (%s)\n",
				     hrc, hip_err_str(hip_, hrc));
			return -EIO;
		}

		std::string resolved_hsaco = resolve_hsaco_path(hsaco_path);
		if (resolved_hsaco.empty()) {
			std::fprintf(stderr,
				     "HipBackend: could not locate r9700_ops.hsaco "
				     "(pass --hsaco or set CINDER_HSACO)\n");
			return -ENOENT;
		}

		std::vector<uint8_t> hsaco_bytes;
		if (!read_binary_file(resolved_hsaco, hsaco_bytes)) {
			std::fprintf(stderr, "HipBackend: failed reading HSACO '%s'\n",
				     resolved_hsaco.c_str());
			return -ENOENT;
		}
		const bool is_elf = (hsaco_bytes.size() >= 64u &&
				     hsaco_bytes[0] == 0x7Fu && hsaco_bytes[1] == 'E' &&
				     hsaco_bytes[2] == 'L'   && hsaco_bytes[3] == 'F');
		const bool is_clang_bundle = (hsaco_bytes.size() >= 64u &&
					      std::memcmp(hsaco_bytes.data(),
							  "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0);
		const bool is_ccob = (hsaco_bytes.size() >= 24u &&
				      std::memcmp(hsaco_bytes.data(), "CCOB", 4u) == 0);
		if (!is_elf && !is_clang_bundle && !is_ccob) {
			std::fprintf(stderr,
				     "HipBackend: invalid HSACO/offload-bundle header (%zu bytes) in '%s'\n",
				     hsaco_bytes.size(), resolved_hsaco.c_str());
			return -EINVAL;
		}

		hrc = hip_->hipModuleLoadData(&module_, hsaco_bytes.data());
		if (hrc != kHipSuccess || !module_) {
			std::fprintf(stderr, "HipBackend: hipModuleLoadData(%s) failed: %d (%s)\n",
				     resolved_hsaco.c_str(), hrc, hip_err_str(hip_, hrc));
			return -EINVAL;
		}

		int rc = resolve_kernels();
		if (rc != 0)
			return rc;

		dummy_buf_           = alloc_zero_dev(16u);
		batch_slots_buf_     = alloc_zero_dev(static_cast<size_t>(kMaxBatchSlots) * sizeof(uint32_t));
		batch_positions_buf_ = alloc_zero_dev(static_cast<size_t>(kMaxBatchSlots) * sizeof(uint32_t));
		if (!dummy_buf_ || !batch_slots_buf_ || !batch_positions_buf_)
			return -ENOMEM;

		return 0;
	}

	BackendKind kind() const override { return BackendKind::Hip; }
	std::string device_name() const override { return device_name_; }

	const struct cinder_metal_hip_fns *hip_alloc_fns() const override
	{
		return hip_ ? &hip_alloc_fns_ : nullptr;
	}

	int bind_thread() override
	{
		if (!hip_ || !hip_->hipSetDevice)
			return -ENODEV;
		hipError_t hrc = hip_->hipSetDevice(0);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "HipBackend: bind_thread hipSetDevice(0) failed: %d (%s)\n",
				     hrc, hip_err_str(hip_, hrc));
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
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (cfg.d_model == 0u || cfg.vocab_size == 0u)
			return -EINVAL;
		if (slice.experts_only && !cfg.is_moe())
			return -EINVAL;

		int rc = bind_thread();
		if (rc != 0)
			return rc;
		(void)sync();

		clear_state();
		clear_scratch();
		clear_weights();

		active_store_ = &gguf;
		struct StoreGuard {
			const ModelStore *&s;
			std::vector<uint8_t> &sc;
			~StoreGuard() { s = nullptr; sc.clear(); sc.shrink_to_fit(); }
		} store_guard{active_store_, upload_scratch_};

		cfg_             = cfg;
		layer_start_     = layer_start;
		layer_end_       = layer_end;
		experts_only_    = slice.experts_only;
		exp_start_       = cfg.is_moe() ? std::min(slice.exp_start, cfg.n_experts) : 0u;
		exp_end_         = cfg.is_moe() ? std::min(slice.exp_end, cfg.n_experts) : 0u;
		if (exp_start_ > exp_end_) {
			clear_weights();
			return -EINVAL;
		}

		has_embed_       = (!experts_only_ && (load_embed || slice.load_mtp));
		has_head_        = (!experts_only_ && (load_head || slice.load_mtp));
		max_seq_len_     = 0u;
		has_any_full_    = false;
		has_any_linear_  = false;
		has_any_gate_    = false;
		has_any_moe_     = false;
		has_any_shexp_   = false;
		has_any_qsa_     = false;
		has_any_ple_     = false;
		max_hc_low_rank_ = cfg_.hc_low_rank;
		min_qsa_kpool_   = 0u;
		max_d_ff_        = 0u;
		max_d_ff_shared_ = 0u;
		ple_table_data_      = nullptr;
		ple_table_type_      = GgmlType::Unknown;
		ple_table_rows_      = 0u;
		ple_table_row_bytes_ = 0u;
		ple_table_scale_     = 1.0f;

		if (!experts_only_ && cfg_.has_ple()) {
			bool owns_ple = false;
			for (uint32_t l = layer_start_; l < layer_end_; l++) {
				if (cfg_.is_ple_layer(l)) {
					owns_ple = true;
					break;
				}
			}
			if (owns_ple) {
				const TensorView *pt = gguf.find_tensor("per_layer_token_embd.weight");
				if (!pt)
					pt = gguf.find_tensor("per_layer_tok_embd.weight");
				if (!pt || !pt->data || pt->ndims < 2u || !ggml_type_supported(pt->type) ||
				    pt->dims[0] != cfg_.ple_head_dim) {
					rc = pt ? -EINVAL : -ENOENT;
					goto fail;
				}
				const size_t rb = ggml_row_nbytes(pt->type, pt->dims[0]);
				uint64_t total_b = 0u;
				if (rb == 0u ||
				    __builtin_mul_overflow(pt->dims[1], static_cast<uint64_t>(rb), &total_b) ||
				    total_b > pt->nbytes) {
					rc = -EINVAL;
					goto fail;
				}
				ple_table_data_      = pt->data;
				ple_table_type_      = pt->type;
				ple_table_rows_      = pt->dims[1];
				ple_table_row_bytes_ = rb;

				const TensorView *ps = gguf.find_tensor("per_layer_token_embd.scale");
				if (!ps)
					ps = gguf.find_tensor("per_layer_tok_embd.scale");
				if (ps) {
					std::vector<float> sv;
					if (load_tensor_f32_store(ps, sv) != 0 || sv.empty()) {
						rc = -EINVAL;
						goto fail;
					}
					ple_table_scale_ = sv[0];
				}
			}
		}

		if (has_embed_) {
			const TensorView *emb = gguf.find_tensor("token_embd.weight");
			rc = validate_matrix_tensor(emb, cfg_.d_model, cfg_.vocab_size);
			if (rc != 0) {
				rc = emb ? rc : -ENOENT;
				goto fail;
			}
			rc = upload_matrix_weight(*emb, token_embd_);
			if (rc != 0)
				goto fail;
		}

		if (has_head_) {
			bool loaded_head_norm = false;
			if (cfg_.has_mhc()) {
				rc = load_mhc_block(gguf, "", "output_hc_", false, hc_head_);
				if (rc == -ENOENT)
					rc = load_mhc_block(gguf, "", "hc_head_", false, hc_head_);
				if (rc == 0 && hc_head_.valid) {
					loaded_head_norm = true;
					if (hc_head_.low_rank > max_hc_low_rank_)
						max_hc_low_rank_ = hc_head_.low_rank;
				} else if (rc != -ENOENT) {
					goto fail;
				}
			}
			if (!loaded_head_norm) {
				const TensorView *onorm = gguf.find_tensor("output_norm.weight");
				if (!onorm && !slice.load_mtp) {
					rc = -ENOENT;
					goto fail;
				}
				if (onorm) {
					rc = upload_f32_tensor(onorm, cfg_.d_model, output_norm_w_);
					if (rc != 0)
						goto fail;
				}
			}

			const TensorView *head = gguf.find_tensor("output.weight");
			bool tied_to_embed = false;
			if (!head && cfg_.tied_embeddings) {
				head = gguf.find_tensor("token_embd.weight");
				tied_to_embed = (head != nullptr && has_embed_ &&
						 token_embd_.buf != nullptr);
			}
			if (!head) {
				rc = -ENOENT;
				goto fail;
			}
			rc = validate_matrix_tensor(head, cfg_.d_model, cfg_.vocab_size);
			if (rc != 0)
				goto fail;

			if (tied_to_embed) {
				lm_head_         = token_embd_;
				lm_head_aliased_ = true;
			} else {
				lm_head_aliased_ = false;
				rc = upload_matrix_weight(*head, lm_head_);
				if (rc != 0)
					goto fail;
			}
		}

		layers_.resize(layer_end_ - layer_start_);
		for (uint32_t l = layer_start_; l < layer_end_; l++) {
			rc = load_layer(gguf, l, "blk." + std::to_string(l) + ".",
					experts_only_, exp_start_, exp_end_,
					layers_[l - layer_start_]);
			if (rc != 0)
				goto fail;
		}

		if (slice.load_mtp && !experts_only_) {
			rc = load_mtp_block(gguf);
			if (rc != 0)
				goto fail;
		}

		/* Validate per-workgroup LDS footprint against RDNA 4 (gfx1201) 64 KiB LDS limit */
		if (!experts_only_) {
			constexpr size_t kMaxLdsBytes = 65536u;
			const bool need_full_lds = has_any_full_ ||
				(mtp_.loaded && mtp_.layer.kind == LayerKind::FullAttention);
			const bool need_linear_lds = has_any_linear_ ||
				(mtp_.loaded && mtp_.layer.kind == LayerKind::LinearAttention);
			const bool need_moe_router_lds = has_any_moe_ ||
				(mtp_.loaded && mtp_.layer.is_moe);
			const bool need_qsa_lds = has_any_qsa_ ||
				(mtp_.loaded && mtp_.layer.has_qsa);

			if (need_full_lds) {
				const size_t attn_dyn =
					(4u * static_cast<size_t>(cfg_.head_dim) * sizeof(float) + 15u) & ~size_t{15u};
				const size_t attn_lds = attn_dyn + 16u * sizeof(float); /* sh_m[8] + sh_l[8] */
				if (attn_lds > kMaxLdsBytes) {
					std::fprintf(stderr,
						     "HipBackend: head_dim=%u requires %zu B LDS (max %zu B)\n",
						     cfg_.head_dim, attn_lds, kMaxLdsBytes);
					rc = -EINVAL;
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

		return 0;

	fail:
		clear_weights();
		return rc;
	}

	int alloc_state(uint32_t max_seq_len) override
	{
		return alloc_state_slots(max_seq_len, 1u);
	}

	int alloc_state_slots(uint32_t max_seq_len, uint32_t max_slots) override
	{
		KvPoolConfig cfg{};
		cfg.max_seq_len    = max_seq_len;
		cfg.max_slots      = max_slots;
		cfg.kv_pool_tokens = 0u;
		cfg.kv_type_k      = KvCacheType::F16;
		cfg.kv_type_v      = KvCacheType::F16;
		return alloc_state_paged(cfg);
	}

	int alloc_state_paged(const KvPoolConfig &cfg) override
	{
		if (cfg.max_seq_len == 0u || cfg.max_slots == 0u || cfg.max_slots > kMaxBatchSlots)
			return -EINVAL;
		if (!kv_type_is_valid(cfg.kv_type_k) || !kv_type_is_valid(cfg.kv_type_v))
			return -EINVAL;

		bool owns_full_attn = false;
		if (!experts_only_) {
			for (const auto &lw : layers_) {
				if (lw.kind == LayerKind::FullAttention) {
					owns_full_attn = true;
					break;
				}
			}
		}

		if (!experts_only_ && (owns_full_attn || cfg_.head_dim > 0u)) {
			if (!kv_type_valid_for_head_dim(cfg.kv_type_k, cfg_.head_dim) ||
			    !kv_type_valid_for_head_dim(cfg.kv_type_v, cfg_.head_dim))
				return -EINVAL;
		}

		const size_t k_rb = (cfg_.head_dim > 0u) ? kv_row_bytes(cfg.kv_type_k, cfg_.head_dim) : 0u;
		const size_t v_rb = (cfg_.head_dim > 0u) ? kv_row_bytes(cfg.kv_type_v, cfg_.head_dim) : 0u;

		KvBlockPool new_pool;
		size_t k_pool_bytes    = 0u;
		size_t v_pool_bytes    = 0u;
		size_t bt_bytes        = 0u;
		size_t splitk_o_bytes  = 0u;
		size_t splitk_ml_bytes = 0u;

		if (owns_full_attn) {
			const uint32_t num_blocks = KvBlockPool::default_pool_blocks(
				cfg.max_slots, cfg.max_seq_len, cfg.kv_pool_tokens);
			if (num_blocks == 0u)
				return -EINVAL;

			uint64_t bh = 0u, bht = 0u, kb = 0u, vb = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(num_blocks),
						   static_cast<uint64_t>(cfg_.n_kv_heads), &bh) ||
			    __builtin_mul_overflow(bh, static_cast<uint64_t>(kKvBlockSize), &bht) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(k_rb), &kb) ||
			    __builtin_mul_overflow(bht, static_cast<uint64_t>(v_rb), &vb) ||
			    kb > std::numeric_limits<size_t>::max() ||
			    vb > std::numeric_limits<size_t>::max())
				return -EINVAL;
			k_pool_bytes = static_cast<size_t>(kb);
			v_pool_bytes = static_cast<size_t>(vb);

			int prc = new_pool.init(cfg.max_slots, cfg.max_seq_len, num_blocks,
						cfg.kv_type_k, cfg.kv_type_v);
			if (prc != 0)
				return prc;

			bt_bytes = new_pool.block_table_count() * sizeof(uint32_t);
			uint64_t sh = 0u, shs = 0u, shsd = 0u, ob = 0u, mlb = 0u;
			if (__builtin_mul_overflow(static_cast<uint64_t>(cfg.max_slots),
						   static_cast<uint64_t>(cfg_.n_heads), &sh) ||
			    __builtin_mul_overflow(sh, static_cast<uint64_t>(kMaxSplitK), &shs) ||
			    __builtin_mul_overflow(shs, static_cast<uint64_t>(cfg_.head_dim), &shsd) ||
			    __builtin_mul_overflow(shsd, static_cast<uint64_t>(sizeof(float)), &ob) ||
			    __builtin_mul_overflow(shs, static_cast<uint64_t>(2u * sizeof(float)), &mlb) ||
			    ob > std::numeric_limits<size_t>::max() ||
			    mlb > std::numeric_limits<size_t>::max())
				return -EINVAL;
			splitk_o_bytes  = static_cast<size_t>(ob);
			splitk_ml_bytes = static_cast<size_t>(mlb);
		}

		int rc = bind_thread();
		if (rc != 0)
			return rc;
		(void)sync();

		clear_state();
		max_seq_len_ = cfg.max_seq_len;
		max_slots_   = cfg.max_slots;
		kv_type_k_   = cfg.kv_type_k;
		kv_type_v_   = cfg.kv_type_v;
		k_row_bytes_ = k_rb;
		v_row_bytes_ = v_rb;
		if (experts_only_)
			return 0;

		if (owns_full_attn) {
			kv_pool_      = std::move(new_pool);
			has_paged_kv_ = true;

			block_table_buf_ = alloc_dev(bt_bytes);
			if (!block_table_buf_) {
				rc = -ENOMEM;
				goto fail;
			}
			host_block_table_.assign(kv_pool_.block_table_count(), kInvalidKvBlock);
			rc = memcpy_async(block_table_buf_, host_block_table_.data(),
					  bt_bytes, kHipMemcpyHostToDevice);
			if (rc != 0)
				goto fail;
			block_table_pending_ = true;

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
			splitk_max_items_ = max_slots_;
		}

		states_.resize(layers_.size());
		for (size_t idx = 0; idx < layers_.size(); idx++) {
			rc = alloc_layer_state(layers_[idx], states_[idx], max_seq_len_, max_slots_,
					       /*is_mtp=*/false, k_pool_bytes, v_pool_bytes);
			if (rc != 0)
				goto fail;
		}

		if (mtp_.loaded) {
			rc = alloc_layer_state(mtp_.layer, mtp_state_, max_seq_len_, 1u,
					       /*is_mtp=*/true, 0u, 0u);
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

		rc = sync();
		if (rc != 0) {
			clear_state();
			return rc;
		}
		return 0;

	fail:
		/* Drain any prior layers' hipMemsetAsync / hipMemcpyAsync before freeing VRAM buffers. */
		(void)sync();
		clear_state();
		return rc;
	}

	bool can_reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) const override
	{
		if (n_items == 0u || experts_only_ || !has_paged_kv_)
			return true;
		return kv_pool_.can_ensure_batch_blocks(items, n_items);
	}

	int reserve_batch_kv_blocks(const BatchItem *items, uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (experts_only_ || !has_paged_kv_)
			return 0;
		return kv_pool_.ensure_batch_blocks(items, n_items);
	}

	uint32_t count_matching_prefix_blocks(const int32_t *token_ids, uint32_t n_tokens) const override
	{
		if (experts_only_ || !has_paged_kv_ || !token_ids || n_tokens == 0u)
			return 0u;
		return kv_pool_.count_matching_prefix_blocks(token_ids, n_tokens);
	}

	int match_and_pin_prefix_blocks(uint32_t slot_id,
					const int32_t *token_ids,
					uint32_t n_tokens,
					uint32_t &matched_tokens_out) override
	{
		matched_tokens_out = 0u;
		if (max_slots_ == 0u || slot_id >= max_slots_)
			return -EINVAL;
		if (n_tokens > 0u && !token_ids)
			return -EINVAL;
		if (experts_only_ || !has_paged_kv_)
			return 0;
		matched_tokens_out = kv_pool_.match_and_pin_prefix(slot_id, token_ids, n_tokens);
		return 0;
	}

	int commit_full_kv_blocks(uint32_t slot_id,
				  const int32_t *all_token_ids,
				  uint32_t pos_start,
				  uint32_t n_tokens) override
	{
		if (max_slots_ == 0u || slot_id >= max_slots_)
			return -EINVAL;
		if (n_tokens == 0u || experts_only_ || !has_paged_kv_)
			return 0;
		if (!all_token_ids || pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
			return -EINVAL;
		kv_pool_.commit_full_blocks(slot_id, all_token_ids, pos_start, n_tokens);
		return 0;
	}

	void truncate_slot_kv_blocks(uint32_t slot_id, uint32_t keep_blocks) override
	{
		if (experts_only_ || !has_paged_kv_ || slot_id >= max_slots_)
			return;
		kv_pool_.truncate_slot(slot_id, keep_blocks);
	}

	KvPoolStats kv_pool_stats() const override
	{
		if (experts_only_ || !has_paged_kv_)
			return KvPoolStats{};
		return kv_pool_.stats();
	}

	uint32_t max_slots() const override { return max_slots_ > 0u ? max_slots_ : 1u; }

	void reset_state() override
	{
		(void)bind_thread();
		if (has_paged_kv_)
			kv_pool_.reset_all();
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

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= max_slots_)
			return;
		(void)bind_thread();
		if (has_paged_kv_)
			kv_pool_.free_slot(slot_id);
		reset_slot_non_kv(slot_id);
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

	int set_ple_tokens(const int32_t *token_ids, uint32_t pos, uint32_t n_tokens) override
	{
		return set_ple_tokens_slot(0u, token_ids, pos, n_tokens);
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
		if (!cfg_.has_ple() || experts_only_ || !has_any_ple_)
			return 0;
		if (max_slots_ == 0u || slot_id >= max_slots() ||
		    pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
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
		if (!cfg_.has_ple() || experts_only_ || !has_any_ple_)
			return 0;
		if (max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots_, max_seq_len_, false);
		if (vrc != 0)
			return vrc;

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

		if (ple_table_data_ && ple_table_rows_ > 0u) {
			for (size_t pl_idx = 0; pl_idx < n_ple_layers; pl_idx++) {
				float *layer_dst = host_ple_emb_.data() +
						   pl_idx * static_cast<size_t>(scratch_tokens_) * emb_dim;
				for (uint32_t t = 0u; t < n_items; t++) {
					rc = gather_ple_ngram_embeddings(
						cfg_, ple_token_history_slots_[items[t].slot_id],
						items[t].pos, 1u, pl_idx, ple_table_type_, ple_table_data_,
						ple_table_rows_, ple_table_row_bytes_, ple_table_scale_,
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

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (!has_embed_ || !token_ids || n_tokens == 0u || !token_embd_.buf)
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

		void *emb_dst = cfg_.has_mhc() ? x_norm_buf_ : hidden_buf_;
		rc = launch_embed(emb_dst, n_tokens, single_tok_id);
		if (rc != 0)
			return rc;

		if (cfg_.has_mhc())
			rc = launch_mhc_broadcast(x_norm_buf_, hidden_buf_, n_tokens);
		if (rc == 0) {
			h_nextn_tokens_     = 0u;
			last_hidden_tokens_ = n_tokens;
		}
		return rc;
	}

	int run_layer_range(uint32_t layer_start,
			    uint32_t layer_end,
			    uint32_t pos,
			    uint32_t n_tokens) override
	{
		return run_layer_range_slot(layer_start, layer_end, 0u, pos, n_tokens);
	}

	int run_layer_range_slot(uint32_t layer_start,
				 uint32_t layer_end,
				 uint32_t slot_id,
				 uint32_t pos,
				 uint32_t n_tokens) override
	{
		if (experts_only_ || layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u || slot_id >= max_slots_)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;
		if (static_cast<uint64_t>(n_tokens) * cfg_.d_model > std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * cfg_.d_ff > std::numeric_limits<uint32_t>::max() ||
		    static_cast<uint64_t>(n_tokens) * cfg_.n_heads * cfg_.head_dim >
			    std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;

		if (has_paged_kv_ && range_has_full_attn(layer_start, layer_end)) {
			if (!kv_range_writable(slot_id, pos, n_tokens))
				return -EINVAL;
			int erc = kv_pool_.ensure_slot_blocks(slot_id, pos + n_tokens);
			if (erc != 0)
				return erc;
			erc = sync_block_tables();
			if (erc != 0)
				return erc;
		}

		h_nextn_tokens_ = 0u;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			const auto &lw   = layers_[idx];
			auto &st         = states_[idx];

			int rc = run_full_layer(lw, st, pos, n_tokens, slot_id);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		if (n_items == 0u)
			return 0;
		if (experts_only_ || layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end)
			return -EINVAL;
		if (states_.size() != layers_.size() || max_slots_ == 0u || max_seq_len_ == 0u)
			return -EINVAL;
		int vrc = validate_batch_items(items, n_items, max_slots_, max_seq_len_, true);
		if (vrc != 0)
			return vrc;
		if (scratch_tokens_ < n_items || !hidden_buf_)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;

		const bool need_paged = has_paged_kv_ && range_has_full_attn(layer_start, layer_end);
		if (need_paged) {
			for (uint32_t i = 0u; i < n_items; i++) {
				if (!kv_range_writable(items[i].slot_id, items[i].pos, 1u))
					return -EINVAL;
			}
			int erc = kv_pool_.ensure_batch_blocks(items, n_items);
			if (erc != 0)
				return erc;
		}

		uint32_t slot_ids[kMaxBatchSlots];
		uint32_t positions[kMaxBatchSlots];
		for (uint32_t i = 0u; i < n_items; i++) {
			slot_ids[i]  = items[i].slot_id;
			positions[i] = items[i].pos;
		}

		int rc = upload_batch_meta(slot_ids, positions, n_items);
		if (rc != 0)
			return rc;
		if (need_paged) {
			rc = sync_block_tables();
			if (rc != 0)
				return rc;
		}

		h_nextn_tokens_ = 0u;
		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			const auto &lw   = layers_[idx];
			auto &st         = states_[idx];

			rc = run_full_layer_batched(lw, st, slot_ids, positions, n_items);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out || n_tokens == 0u || !lm_head_.buf)
			return -EINVAL;
		if (!cfg_.has_mhc() && !output_norm_w_)
			return -EINVAL;
		if (cfg_.has_mhc() && !hc_head_.valid)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;

		const uint32_t first_t    = last_token_only ? (n_tokens - 1u) : 0u;
		const uint32_t out_tokens = last_token_only ? 1u : n_tokens;
		const size_t logits_bytes = static_cast<size_t>(out_tokens) *
					    cfg_.vocab_size * sizeof(float);

		int rc = ensure_logits_buf(logits_bytes);
		if (rc != 0)
			return rc;

		void *lm_in = x_norm_buf_;
		if (cfg_.has_mhc()) {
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
			rc = launch_rmsnorm(hidden_buf_, 0u, output_norm_w_, h_nextn_buf_,
					    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
			h_nextn_tokens_ = n_tokens;
			lm_in = ptr_add_bytes(h_nextn_buf_,
					      static_cast<size_t>(first_t) * cfg_.d_model * sizeof(float));
		} else {
			rc = launch_rmsnorm(hidden_buf_, first_t * cfg_.d_model,
					    output_norm_w_, x_norm_buf_,
					    out_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}

		rc = launch_matmul(lm_in, out_tokens, lm_head_, nullptr, logits_buf_);
		if (rc != 0)
			return rc;

		rc = memcpy_async(logits_out, logits_buf_, logits_bytes, kHipMemcpyDeviceToHost);
		if (rc != 0)
			return rc;

		return sync();
	}

	int write_hidden_to_shared(cinder_metal_buf_t *shared,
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

	int read_hidden_from_shared(cinder_metal_buf_t *shared,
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
		if (layer >= cfg_.n_layers)
			return 0u;
		size_t bytes = 0u;
		if (cfg_.layer_kind(layer) == LayerKind::FullAttention) {
			const size_t k_rb = (k_row_bytes_ > 0u) ? k_row_bytes_
								: kv_row_bytes(kv_type_k_, cfg_.head_dim);
			const size_t v_rb = (v_row_bytes_ > 0u) ? v_row_bytes_
								: kv_row_bytes(kv_type_v_, cfg_.head_dim);
			bytes += static_cast<size_t>(n_tokens) * cfg_.n_kv_heads * (k_rb + v_rb);
			if (cfg_.qsa_compress_ratio(layer) > 0u && cfg_.indexer_head_dim > 0u) {
				bytes += static_cast<size_t>(n_tokens) *
					 cfg_.indexer_head_dim * sizeof(float);
			}
		} else {
			const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
						 : 0u;
			const size_t conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
			const size_t s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
					       cfg_.ssm_key_dim * cfg_.ssm_val_dim;
			bytes += (conv_elems + s_elems) * sizeof(float);
		}
		if (cfg_.is_ple_layer(layer) && cfg_.ple_conv_kernel > 1u) {
			const size_t idx = (layer >= layer_start_ && layer < layer_end_)
					   ? (layer - layer_start_) : SIZE_MAX;
			if (idx < states_.size() && states_[idx].ple_conv_bytes > 0u) {
				bytes += states_[idx].ple_conv_bytes;
			} else {
				const size_t dil = std::max<uint32_t>(1u, cfg_.ple_ngram_size);
				const size_t hist_len = static_cast<size_t>(cfg_.ple_conv_kernel - 1u) * dil;
				bytes += static_cast<size_t>(cfg_.residual_dim()) * hist_len * sizeof(float);
			}
		}
		return bytes;
	}

	int export_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		return transfer_layer_state(layer, pos_start, n_tokens, shared, byte_offset, true);
	}

	int import_layer_state(uint32_t layer,
			       uint32_t pos_start,
			       uint32_t n_tokens,
			       cinder_metal_buf_t *shared,
			       size_t byte_offset) override
	{
		return transfer_layer_state(layer, pos_start, n_tokens, shared, byte_offset, false);
	}

	int capture_state_snapshot(uint32_t seq_len,
				   uint32_t mtp_seq_len,
				   StateSnapshot &out) override
	{
		return capture_state_snapshot_slot(0u, seq_len, mtp_seq_len, out);
	}

	int capture_state_snapshot_slot(uint32_t slot_id,
					uint32_t seq_len,
					uint32_t mtp_seq_len,
					StateSnapshot &out) override
	{
		if (slot_id >= max_slots_ || seq_len > max_seq_len_ ||
		    (slot_id == 0u && mtp_seq_len > max_seq_len_))
			return -EINVAL;
		if (!experts_only_ && states_.size() != layers_.size())
			return -EINVAL;
		if (!experts_only_ && has_paged_kv_ && seq_len > 0u) {
			const uint32_t need_blks = KvBlockPool::blocks_for_tokens(seq_len);
			if (kv_pool_.slot_num_blocks(slot_id) < need_blks)
				return -EINVAL;
			for (uint32_t b = 0u; b < need_blks; b++) {
				if (kv_pool_.lookup_block(slot_id, b) == kInvalidKvBlock)
					return -EINVAL;
			}
		}
		int rc = bind_thread();
		if (rc != 0)
			return rc;
		rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t eff_mtp_seq = (slot_id == 0u && mtp_.loaded) ? mtp_seq_len : 0u;
		out = StateSnapshot{};
		out.seq_len     = seq_len;
		out.mtp_seq_len = eff_mtp_seq;

		StateSnapshotHeader hdr{kSnapMagicHip, 2u, layer_start_, layer_end_,
					seq_len, out.mtp_seq_len, mtp_.loaded ? 1u : 0u,
					experts_only_ ? 1u : 0u,
					static_cast<uint32_t>(kv_type_k_),
					static_cast<uint32_t>(kv_type_v_)};

		const uint32_t nkvh       = cfg_.n_kv_heads;
		const size_t kv_stride_16 = static_cast<size_t>(nkvh) * cfg_.head_dim;
		const size_t k_seq_bytes  = static_cast<size_t>(seq_len) * nkvh * k_row_bytes_;
		const size_t v_seq_bytes  = static_cast<size_t>(seq_len) * nkvh * v_row_bytes_;
		const size_t k_blk_bytes  = static_cast<size_t>(nkvh) * kKvBlockSize * k_row_bytes_;
		const size_t v_blk_bytes  = static_cast<size_t>(nkvh) * kKvBlockSize * v_row_bytes_;

		size_t total_bytes = sizeof(hdr);
		if (!experts_only_) {
			for (size_t i = 0; i < layers_.size(); i++) {
				const auto &lw = layers_[i];
				const auto &st = states_[i];
				if (lw.kind == LayerKind::FullAttention) {
					total_bytes += k_seq_bytes + v_seq_bytes;
					if (lw.has_qsa && st.idx_k_raw && seq_len > 0u)
						total_bytes += static_cast<size_t>(seq_len) * cfg_.indexer_head_dim * sizeof(float);
				} else {
					total_bytes += st.conv_bytes + st.s_bytes;
				}
				total_bytes += st.ple_conv_bytes;
			}
			if (mtp_.loaded && eff_mtp_seq > 0u)
				total_bytes += 2u * static_cast<size_t>(eff_mtp_seq) * kv_stride_16 * sizeof(uint16_t);
		}

		out.payload.resize(total_bytes);
		std::memcpy(out.payload.data(), &hdr, sizeof(hdr));
		size_t off = sizeof(hdr);

		struct PagedCaptureStage {
			size_t payload_k_off = 0u;
			size_t payload_v_off = 0u;
			std::vector<uint8_t> k_stage;
			std::vector<uint8_t> v_stage;
		};
		std::vector<PagedCaptureStage> paged_stages;
		paged_stages.reserve(layers_.size());

		auto copy_d2h = [&](void *dev_ptr, size_t n) -> int {
			if (n == 0u)
				return 0;
			if (!dev_ptr)
				return -EINVAL;
			int c_rc = memcpy_async(out.payload.data() + off, dev_ptr, n, kHipMemcpyDeviceToHost);
			if (c_rc != 0)
				return c_rc;
			off += n;
			return 0;
		};

		auto fail_capture = [&](int err_rc) -> int {
			(void)sync();
			out = StateSnapshot{};
			return err_rc;
		};

		if (!experts_only_) {
			const uint32_t n_blks = KvBlockPool::blocks_for_tokens(seq_len);
			for (size_t i = 0; i < layers_.size(); i++) {
				const auto &lw = layers_[i];
				const auto &st = states_[i];
				if (lw.kind == LayerKind::FullAttention) {
					if (seq_len > 0u) {
						if (!st.k_pool || !st.v_pool)
							return fail_capture(-EINVAL);
						paged_stages.emplace_back();
						auto &ps = paged_stages.back();
						ps.payload_k_off = off;
						ps.payload_v_off = off + k_seq_bytes;
						ps.k_stage.resize(static_cast<size_t>(n_blks) * k_blk_bytes);
						ps.v_stage.resize(static_cast<size_t>(n_blks) * v_blk_bytes);
						for (uint32_t b = 0u; b < n_blks; b++) {
							const uint32_t phys = kv_pool_.lookup_block(slot_id, b);
							if (phys == kInvalidKvBlock)
								return fail_capture(-EINVAL);
							rc = memcpy_async(ps.k_stage.data() + static_cast<size_t>(b) * k_blk_bytes,
									  ptr_add_bytes(st.k_pool, static_cast<size_t>(phys) * k_blk_bytes),
									  k_blk_bytes, kHipMemcpyDeviceToHost);
							if (rc != 0)
								return fail_capture(rc);
							rc = memcpy_async(ps.v_stage.data() + static_cast<size_t>(b) * v_blk_bytes,
									  ptr_add_bytes(st.v_pool, static_cast<size_t>(phys) * v_blk_bytes),
									  v_blk_bytes, kHipMemcpyDeviceToHost);
							if (rc != 0)
								return fail_capture(rc);
						}
						off += k_seq_bytes + v_seq_bytes;
					}
					if (lw.has_qsa && st.idx_k_raw && seq_len > 0u) {
						const size_t idx_bytes = static_cast<size_t>(seq_len) *
									 cfg_.indexer_head_dim * sizeof(float);
						if ((rc = copy_d2h(slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes), idx_bytes)) != 0)
							return fail_capture(rc);
					}
				} else {
					if ((rc = copy_d2h(slot_ptr(st.conv_state, slot_id, st.conv_bytes), st.conv_bytes)) != 0 ||
					    (rc = copy_d2h(slot_ptr(st.delta_s, slot_id, st.s_bytes), st.s_bytes)) != 0)
						return fail_capture(rc);
				}
				if (st.ple_conv_bytes > 0u) {
					if ((rc = copy_d2h(slot_ptr(st.ple_conv_state, slot_id, st.ple_conv_bytes), st.ple_conv_bytes)) != 0)
						return fail_capture(rc);
				}
			}

			if (mtp_.loaded && eff_mtp_seq > 0u) {
				const size_t mtp_kv_bytes = static_cast<size_t>(eff_mtp_seq) * kv_stride_16 * sizeof(uint16_t);
				if ((rc = copy_d2h(mtp_state_.k_cache, mtp_kv_bytes)) != 0 ||
				    (rc = copy_d2h(mtp_state_.v_cache, mtp_kv_bytes)) != 0)
					return fail_capture(rc);
			}

			if (cfg_.has_ple() && seq_len > 0u &&
			    slot_id < ple_token_history_slots_.size() &&
			    seq_len <= ple_token_history_slots_[slot_id].size()) {
				out.ple_tail_tokens.assign(ple_token_history_slots_[slot_id].begin(),
							   ple_token_history_slots_[slot_id].begin() + seq_len);
			}
		}

		rc = sync();
		if (rc != 0) {
			out = StateSnapshot{};
			return rc;
		}

		/* Unpack head-major block stages into token-major snapshot K/V payload */
		for (const auto &ps : paged_stages) {
			uint8_t *dst_k = out.payload.data() + ps.payload_k_off;
			uint8_t *dst_v = out.payload.data() + ps.payload_v_off;
			for (uint32_t t = 0u; t < seq_len; t++) {
				const uint32_t b          = t >> kKvBlockShift;
				const uint32_t off_in_blk = t & (kKvBlockSize - 1u);
				for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
					const uint64_t k_src = kv_pool_row_offset(b, kvh, off_in_blk, nkvh, k_row_bytes_);
					const uint64_t v_src = kv_pool_row_offset(b, kvh, off_in_blk, nkvh, v_row_bytes_);
					std::memcpy(dst_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
						    ps.k_stage.data() + k_src, k_row_bytes_);
					std::memcpy(dst_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
						    ps.v_stage.data() + v_src, v_row_bytes_);
				}
			}
		}
		return 0;
	}

	int restore_state_snapshot(const StateSnapshot &snap,
				   uint32_t restore_seq_len = 0u) override
	{
		return restore_state_snapshot_slot(0u, snap, restore_seq_len, 0u);
	}

	int restore_state_snapshot_slot(uint32_t slot_id,
					const StateSnapshot &snap,
					uint32_t restore_seq_len = 0u,
					uint32_t skip_kv_blocks = 0u) override
	{
		if (slot_id >= max_slots_)
			return -EINVAL;
		if (!experts_only_ && states_.size() != layers_.size())
			return -EINVAL;

		bool has_owned_recurrent = false;
		if (!experts_only_) {
			for (size_t i = 0; i < layers_.size(); i++) {
				if (layers_[i].kind == LayerKind::LinearAttention ||
				    states_[i].ple_conv_bytes > 0u) {
					has_owned_recurrent = true;
					break;
				}
			}
		}

		StateSnapshotHeader hdr{};
		uint32_t copy_seq = 0u;
		uint32_t mtp_copy = 0u;
		int vrc = validate_state_snapshot_header(
			snap, kSnapMagicHip, layer_start_, layer_end_, mtp_.loaded, experts_only_,
			has_owned_recurrent, max_seq_len_, restore_seq_len, hdr, copy_seq, mtp_copy,
			slot_id == 0u, kv_type_k_, kv_type_v_);
		if (vrc != 0)
			return vrc;
		if (experts_only_) {
			if (skip_kv_blocks > 0u)
				return -EINVAL;
			int rc = bind_thread();
			if (rc != 0)
				return rc;
			reset_slot(slot_id);
			return 0;
		}

		if (skip_kv_blocks > 0u) {
			if (!has_paged_kv_ || skip_kv_blocks > kv_pool_.slot_num_blocks(slot_id))
				return -EINVAL;
			if (static_cast<uint64_t>(skip_kv_blocks) * kKvBlockSize > copy_seq)
				return -EINVAL;
		}

		const uint32_t nkvh       = cfg_.n_kv_heads;
		const size_t kv_stride_16 = static_cast<size_t>(nkvh) * cfg_.head_dim;
		const size_t k_blk_bytes  = static_cast<size_t>(nkvh) * kKvBlockSize * k_row_bytes_;
		const size_t v_blk_bytes  = static_cast<size_t>(nkvh) * kKvBlockSize * v_row_bytes_;
		const uint32_t start_tok  = skip_kv_blocks * kKvBlockSize;

		/* Pre-reserve staging buffers in outer scope so async H2D pointers remain valid until sync(). */
		std::vector<std::vector<uint8_t>> host_stages;
		host_stages.reserve(layers_.size() * 2u);

		auto walk_restore = [&](bool dry_run) -> int {
			size_t off = sizeof(hdr);
			auto transfer = [&](void *dev_ptr, size_t copy_n, size_t stored_n) -> int {
				if (stored_n > snap.payload.size() - off)
					return -EINVAL;
				if (copy_n > 0u) {
					if (!dev_ptr)
						return -EINVAL;
					if (!dry_run) {
						int c_rc = memcpy_async(dev_ptr, snap.payload.data() + off,
									copy_n, kHipMemcpyHostToDevice);
						if (c_rc != 0)
							return c_rc;
					}
				}
				off += stored_n;
				return 0;
			};

			int wrc = 0;
			for (size_t i = 0; i < layers_.size(); i++) {
				const auto &lw = layers_[i];
				auto &st       = states_[i];
				if (lw.kind == LayerKind::FullAttention) {
					const size_t stored_k = static_cast<size_t>(hdr.seq_len) * nkvh * k_row_bytes_;
					const size_t stored_v = static_cast<size_t>(hdr.seq_len) * nkvh * v_row_bytes_;
					if (stored_k > snap.payload.size() - off)
						return -EINVAL;
					const uint8_t *src_k = snap.payload.data() + off;
					off += stored_k;
					if (stored_v > snap.payload.size() - off)
						return -EINVAL;
					const uint8_t *src_v = snap.payload.data() + off;
					off += stored_v;

					if (!dry_run && copy_seq > start_tok) {
						if (!st.k_pool || !st.v_pool)
							return -EINVAL;
						const uint32_t b_end      = KvBlockPool::blocks_for_tokens(copy_seq);
						const uint32_t n_copy_blk = b_end - skip_kv_blocks;
						host_stages.emplace_back(static_cast<size_t>(n_copy_blk) * k_blk_bytes, 0u);
						auto &k_stage = host_stages.back();
						host_stages.emplace_back(static_cast<size_t>(n_copy_blk) * v_blk_bytes, 0u);
						auto &v_stage = host_stages.back();

						for (uint32_t t = start_tok; t < copy_seq; t++) {
							const uint32_t b_rel      = (t >> kKvBlockShift) - skip_kv_blocks;
							const uint32_t off_in_blk = t & (kKvBlockSize - 1u);
							for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
								const uint64_t k_dst = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, k_row_bytes_);
								const uint64_t v_dst = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, v_row_bytes_);
								std::memcpy(k_stage.data() + k_dst,
									    src_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
									    k_row_bytes_);
								std::memcpy(v_stage.data() + v_dst,
									    src_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
									    v_row_bytes_);
							}
						}

						for (uint32_t b = skip_kv_blocks; b < b_end; b++) {
							if (!kv_pool_.is_block_writable(slot_id, b))
								return -EINVAL;
							const uint32_t phys  = kv_pool_.lookup_block(slot_id, b);
							if (phys == kInvalidKvBlock)
								return -EINVAL;
							const size_t b_rel = static_cast<size_t>(b - skip_kv_blocks);
							wrc = memcpy_async(ptr_add_bytes(st.k_pool, static_cast<size_t>(phys) * k_blk_bytes),
									   k_stage.data() + b_rel * k_blk_bytes,
									   k_blk_bytes, kHipMemcpyHostToDevice);
							if (wrc != 0)
								return wrc;
							wrc = memcpy_async(ptr_add_bytes(st.v_pool, static_cast<size_t>(phys) * v_blk_bytes),
									   v_stage.data() + b_rel * v_blk_bytes,
									   v_blk_bytes, kHipMemcpyHostToDevice);
							if (wrc != 0)
								return wrc;
						}
					}
					if (lw.has_qsa && st.idx_k_raw && hdr.seq_len > 0u) {
						const size_t stored_idx = static_cast<size_t>(hdr.seq_len) *
									  cfg_.indexer_head_dim * sizeof(float);
						const size_t copy_idx   = static_cast<size_t>(copy_seq) *
									  cfg_.indexer_head_dim * sizeof(float);
						if ((wrc = transfer(slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes), copy_idx, stored_idx)) != 0)
							return wrc;
						if (!dry_run && lw.qsa_kpool > 0u && copy_seq >= lw.qsa_kpool) {
							wrc = run_qsa_pool_range(lw, st, 0u, copy_seq / lw.qsa_kpool, slot_id);
							if (wrc != 0)
								return wrc;
						}
					}
				} else {
					if ((wrc = transfer(slot_ptr(st.conv_state, slot_id, st.conv_bytes), st.conv_bytes, st.conv_bytes)) != 0 ||
					    (wrc = transfer(slot_ptr(st.delta_s, slot_id, st.s_bytes), st.s_bytes, st.s_bytes)) != 0)
						return wrc;
				}
				if (st.ple_conv_bytes > 0u) {
					if ((wrc = transfer(slot_ptr(st.ple_conv_state, slot_id, st.ple_conv_bytes), st.ple_conv_bytes, st.ple_conv_bytes)) != 0)
						return wrc;
				}
			}

			if (mtp_.loaded && hdr.mtp_seq_len > 0u) {
				const uint32_t slot_mtp_copy = (slot_id == 0u) ? mtp_copy : 0u;
				const size_t stored_kv = static_cast<size_t>(hdr.mtp_seq_len) * kv_stride_16 * sizeof(uint16_t);
				const size_t copy_kv   = static_cast<size_t>(slot_mtp_copy) * kv_stride_16 * sizeof(uint16_t);
				if ((wrc = transfer(mtp_state_.k_cache, copy_kv, stored_kv)) != 0 ||
				    (wrc = transfer(mtp_state_.v_cache, copy_kv, stored_kv)) != 0)
					return wrc;
			}
			return 0;
		};

		/* Pre-validate exact required payload byte length before mutating slot state */
		int rc = walk_restore(true);
		if (rc != 0)
			return rc;

		rc = bind_thread();
		if (rc != 0)
			return rc;

		if (has_paged_kv_) {
			/*
			 * Atomically validate capacity & prepare [skip_kv_blocks .. need_blks) as
			 * fresh private unhashed refcount==1 blocks BEFORE mutating any non-KV
			 * state. Preserves pinned CoW blocks [0 .. skip_kv_blocks) and guarantees
			 * zero mutation on -ENOSPC or -EINVAL.
			 */
			int erc = kv_pool_.prepare_restore_blocks(slot_id, skip_kv_blocks, copy_seq);
			if (erc != 0)
				return erc;
		}
		reset_slot_non_kv(slot_id);

		rc = walk_restore(false);
		if (rc != 0) {
			(void)sync();
			return rc;
		}

		if (cfg_.has_ple() && !snap.ple_tail_tokens.empty() &&
		    slot_id < ple_token_history_slots_.size()) {
			size_t n = std::min<size_t>(copy_seq, snap.ple_tail_tokens.size());
			if (n <= ple_token_history_slots_[slot_id].size())
				std::memcpy(ple_token_history_slots_[slot_id].data(), snap.ple_tail_tokens.data(),
					    n * sizeof(int32_t));
		}

		return sync();
	}

	/* ------------------------------------------------------------------ */
	/* Stage 2b.2 Heterogeneous MoE expert-split primitives               */
	/* ------------------------------------------------------------------ */

	int run_layer_split_moe_begin(uint32_t layer,
				      uint32_t pos,
				      uint32_t n_tokens,
				      uint32_t remote_exp_start,
				      uint32_t remote_exp_end,
				      cinder_metal_buf_t *shared,
				      size_t in_offset,
				      size_t route_offset,
				      bool wire_f32,
				      uint32_t *out_remote_active) override
	{
		return run_layer_split_moe_begin_slot(layer, 0u, pos, n_tokens,
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_slot(uint32_t layer,
					   uint32_t slot_id,
					   uint32_t pos,
					   uint32_t n_tokens,
					   uint32_t remote_exp_start,
					   uint32_t remote_exp_end,
					   cinder_metal_buf_t *shared,
					   size_t in_offset,
					   size_t route_offset,
					   bool wire_f32,
					   uint32_t *out_remote_active) override
	{
		return run_layer_split_moe_begin_impl(layer, slot_id, pos, n_tokens,
						      nullptr,
						      remote_exp_start, remote_exp_end,
						      shared, in_offset, route_offset,
						      wire_f32, out_remote_active);
	}

	int run_layer_split_moe_begin_batched(uint32_t layer,
					      const BatchItem *items,
					      uint32_t n_items,
					      uint32_t remote_exp_start,
					      uint32_t remote_exp_end,
					      cinder_metal_buf_t *shared,
					      size_t in_offset,
					      size_t route_offset,
					      bool wire_f32,
					      uint32_t *out_remote_active) override
	{
		if (out_remote_active)
			*out_remote_active = 0u;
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
					   cinder_metal_buf_t *shared,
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

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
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

		if (has_paged_kv_) {
			if (batched) {
				for (uint32_t i = 0u; i < n_tokens; i++) {
					if (!kv_range_writable(items[i].slot_id, items[i].pos, 1u))
						return -EINVAL;
				}
			} else {
				if (!kv_range_writable(slot_id, pos, n_tokens))
					return -EINVAL;
			}
			int erc = batched
					  ? kv_pool_.ensure_batch_blocks(items, n_tokens)
					  : kv_pool_.ensure_slot_blocks(slot_id, pos + n_tokens);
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
		if (lw.kind == LayerKind::FullAttention && has_paged_kv_) {
			rc = sync_block_tables();
			if (rc != 0)
				return rc;
		}
		h_nextn_tokens_ = 0u;
		if (lw.has_ple) {
			rc = run_ple_block_impl(lw, st, n_tokens, slot_id, bslots);
			if (rc != 0)
				return rc;
		}
		rc = run_attention_sublayer_impl(lw, st, pos, n_tokens, slot_id, bslots, bpos);
		if (rc != 0)
			return rc;
		rc = run_pre_ffn_norm(lw, n_tokens);
		if (rc != 0)
			return rc;

		if (!lw.is_moe)
			return 0;

		rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_gate_inp, nullptr, moe_logits_buf_);
		if (rc != 0)
			return rc;
		rc = launch_moe_router_topk(n_tokens);
		if (rc != 0)
			return rc;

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
		if (lw.is_moe) {
			int rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
			if (lw.has_shared_expert)
				rc = run_shared_expert_add(lw, n_tokens, proj_buf_);
			return rc;
		}
		return run_dense_swiglu_body(lw, n_tokens, proj_buf_);
	}

	int run_layer_split_moe_finish(uint32_t layer,
				       uint32_t n_tokens,
				       cinder_metal_buf_t *shared,
				       size_t out_offset,
				       bool has_remote,
				       bool wire_f32) override
	{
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
			struct cinder_metal_buf_info info;
			int rc = cinder_metal_buf_get_info(shared, &info);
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

		int rc = run_post_ffn_residual(lw, n_tokens, proj_buf_);
		if (rc == 0)
			h_nextn_tokens_ = 0u;
		return rc;
	}

	int run_moe_experts_from_shared(uint32_t layer,
					uint32_t n_tokens,
					cinder_metal_buf_t *shared,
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

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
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

	int export_mtp_hidden(cinder_metal_buf_t *shared,
			      size_t byte_offset,
			      uint32_t n_tokens,
			      bool wire_f32) override
	{
		if (!shared || experts_only_ || n_tokens == 0u || !hidden_buf_)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens)
			return -EINVAL;

		const size_t h_dim   = cfg_.residual_dim();
		const size_t n_elems = static_cast<size_t>(n_tokens) * h_dim;
		void  *src_buf = hidden_buf_;
		size_t src_elem_off = 0u;

		if (h_nextn_buf_ && h_nextn_tokens_ >= n_tokens) {
			src_buf      = h_nextn_buf_;
			src_elem_off = static_cast<size_t>(h_nextn_tokens_ - n_tokens) * h_dim;
		} else {
			const uint32_t row_off = (last_hidden_tokens_ >= n_tokens)
						 ? (last_hidden_tokens_ - n_tokens) : 0u;
			if (!cfg_.has_mhc()) {
				if (!output_norm_w_)
					return -EINVAL;
				int rc = launch_rmsnorm(hidden_buf_, row_off * cfg_.d_model,
							output_norm_w_, x_norm_buf_,
							n_tokens, cfg_.d_model, cfg_.rms_eps);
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
			 cinder_metal_buf_t *h_shared,
			 size_t h_offset,
			 bool wire_f32,
			 float *logits_out) override
	{
		if (!mtp_.loaded || !token_ids || n_tokens == 0u || !token_embd_.buf)
			return -EINVAL;
		if (logits_out != nullptr && !lm_head_.buf)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;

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

	int sync() override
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
		batch_meta_pending_  = false;
		block_table_pending_ = false;
		return 0;
	}

private:
	/* ------------------------------------------------------------------ */
	/* Kernel symbol lookup                                               */
	/* ------------------------------------------------------------------ */

	struct KernelSpec {
		const char *name;
		hipFunction_t HipBackend::*slot;
	};

	int get_kernel(const char *name, hipFunction_t &out)
	{
		hipError_t hrc = hip_->hipModuleGetFunction(&out, module_, name);
		if (hrc != kHipSuccess || !out) {
			std::fprintf(stderr,
				     "HipBackend: hipModuleGetFunction('%s') failed: %d (%s)\n",
				     name, hrc, hip_err_str(hip_, hrc));
			out = nullptr;
			return -EINVAL;
		}
		return 0;
	}

	int resolve_kernels()
	{
		static const KernelSpec kSpecs[] = {
			{"embed_lookup",                      &HipBackend::fn_embed_},
			{"rmsnorm",                           &HipBackend::fn_rmsnorm_},
			{"matmul_f32",                        &HipBackend::fn_matmul_f32_},
			{"matmul_f16",                        &HipBackend::fn_matmul_f16_},
			{"matmul_bf16",                       &HipBackend::fn_matmul_bf16_},
			{"matmul_q4_0",                       &HipBackend::fn_matmul_q4_0_},
			{"matmul_q5_0",                       &HipBackend::fn_matmul_q5_0_},
			{"matmul_q5_1",                       &HipBackend::fn_matmul_q5_1_},
			{"matmul_q8_0",                       &HipBackend::fn_matmul_q8_0_},
			{"matmul_q4_k",                       &HipBackend::fn_matmul_q4_k_},
			{"matmul_q5_k",                       &HipBackend::fn_matmul_q5_k_},
			{"matmul_q6_k",                       &HipBackend::fn_matmul_q6_k_},
			{"matmul_iq4_nl",                     &HipBackend::fn_matmul_iq4_nl_},
			{"matmul_mlx_q4_g32",                 &HipBackend::fn_matmul_mlx_q4_g32_},
			{"matmul_mlx_q4_g64",                 &HipBackend::fn_matmul_mlx_q4_g64_},
			{"matmul_mlx_q4_g128",                &HipBackend::fn_matmul_mlx_q4_g128_},
			{"matmul_mlx_q8_g32",                 &HipBackend::fn_matmul_mlx_q8_g32_},
			{"matmul_mlx_q8_g64",                 &HipBackend::fn_matmul_mlx_q8_g64_},
			{"matmul_mlx_q8_g128",                &HipBackend::fn_matmul_mlx_q8_g128_},
			{"split_q_gate",                      &HipBackend::fn_split_q_},
			{"rope_apply",                        &HipBackend::fn_rope_},
			{"rope_apply_batched",                &HipBackend::fn_rope_batched_},
			{"kv_cache_write",                    &HipBackend::fn_kv_write_},
			{"kv_cache_write_paged",              &HipBackend::fn_kv_write_paged_},
			{"gqa_attention",                     &HipBackend::fn_gqa_attn_},
			{"gqa_attention_paged",               &HipBackend::fn_gqa_paged_},
			{"gqa_attention_paged_splitk",        &HipBackend::fn_gqa_paged_splitk_},
			{"gqa_splitk_reduce",                 &HipBackend::fn_gqa_splitk_reduce_},
			{"swiglu_mul",                        &HipBackend::fn_swiglu_},
			{"add_residual",                      &HipBackend::fn_add_res_},
			{"zero_f32",                          &HipBackend::fn_zero_f32_},
			{"concat_2d",                         &HipBackend::fn_concat_2d_},
			{"deltanet_conv1d_silu",              &HipBackend::fn_conv1d_},
			{"deltanet_conv1d_silu_batched",      &HipBackend::fn_conv1d_batched_},
			{"deltanet_recurrence_norm",          &HipBackend::fn_deltanet_},
			{"deltanet_recurrence_norm_batched",  &HipBackend::fn_deltanet_batched_},
			{"pack_fp32_to_fp16",                 &HipBackend::fn_pack_f16_},
			{"unpack_fp16_to_fp32",               &HipBackend::fn_unpack_f16_},
			{"add_fp16_to_fp32",                  &HipBackend::fn_add_f16_},
			{"moe_router_topk",                   &HipBackend::fn_moe_router_},
			{"moe_gate_up_swiglu_f32",            &HipBackend::fn_moe_gu_f32_},
			{"moe_gate_up_swiglu_f16",            &HipBackend::fn_moe_gu_f16_},
			{"moe_gate_up_swiglu_bf16",           &HipBackend::fn_moe_gu_bf16_},
			{"moe_gate_up_swiglu_q4_0",           &HipBackend::fn_moe_gu_q4_0_},
			{"moe_gate_up_swiglu_q5_0",           &HipBackend::fn_moe_gu_q5_0_},
			{"moe_gate_up_swiglu_q5_1",           &HipBackend::fn_moe_gu_q5_1_},
			{"moe_gate_up_swiglu_q8_0",           &HipBackend::fn_moe_gu_q8_0_},
			{"moe_gate_up_swiglu_q4_k",           &HipBackend::fn_moe_gu_q4_k_},
			{"moe_gate_up_swiglu_q5_k",           &HipBackend::fn_moe_gu_q5_k_},
			{"moe_gate_up_swiglu_q6_k",           &HipBackend::fn_moe_gu_q6_k_},
			{"moe_gate_up_swiglu_iq4_nl",         &HipBackend::fn_moe_gu_iq4_nl_},
			{"moe_gate_up_swiglu_mlx_q4_g32",     &HipBackend::fn_moe_gu_mlx_q4_g32_},
			{"moe_gate_up_swiglu_mlx_q4_g64",     &HipBackend::fn_moe_gu_mlx_q4_g64_},
			{"moe_gate_up_swiglu_mlx_q4_g128",    &HipBackend::fn_moe_gu_mlx_q4_g128_},
			{"moe_gate_up_swiglu_mlx_q8_g32",     &HipBackend::fn_moe_gu_mlx_q8_g32_},
			{"moe_gate_up_swiglu_mlx_q8_g64",     &HipBackend::fn_moe_gu_mlx_q8_g64_},
			{"moe_gate_up_swiglu_mlx_q8_g128",    &HipBackend::fn_moe_gu_mlx_q8_g128_},
			{"moe_gate_up_swiglu_generic",        &HipBackend::fn_moe_gu_generic_},
			{"moe_down_weighted_reduce_f32",      &HipBackend::fn_moe_dn_f32_},
			{"moe_down_weighted_reduce_f16",      &HipBackend::fn_moe_dn_f16_},
			{"moe_down_weighted_reduce_bf16",     &HipBackend::fn_moe_dn_bf16_},
			{"moe_down_weighted_reduce_q4_0",     &HipBackend::fn_moe_dn_q4_0_},
			{"moe_down_weighted_reduce_q5_0",     &HipBackend::fn_moe_dn_q5_0_},
			{"moe_down_weighted_reduce_q5_1",     &HipBackend::fn_moe_dn_q5_1_},
			{"moe_down_weighted_reduce_q8_0",     &HipBackend::fn_moe_dn_q8_0_},
			{"moe_down_weighted_reduce_q4_k",     &HipBackend::fn_moe_dn_q4_k_},
			{"moe_down_weighted_reduce_q5_k",     &HipBackend::fn_moe_dn_q5_k_},
			{"moe_down_weighted_reduce_q6_k",     &HipBackend::fn_moe_dn_q6_k_},
			{"moe_down_weighted_reduce_iq4_nl",   &HipBackend::fn_moe_dn_iq4_nl_},
			{"moe_down_weighted_reduce_mlx_q4_g32",  &HipBackend::fn_moe_dn_mlx_q4_g32_},
			{"moe_down_weighted_reduce_mlx_q4_g64",  &HipBackend::fn_moe_dn_mlx_q4_g64_},
			{"moe_down_weighted_reduce_mlx_q4_g128", &HipBackend::fn_moe_dn_mlx_q4_g128_},
			{"moe_down_weighted_reduce_mlx_q8_g32",  &HipBackend::fn_moe_dn_mlx_q8_g32_},
			{"moe_down_weighted_reduce_mlx_q8_g64",  &HipBackend::fn_moe_dn_mlx_q8_g64_},
			{"moe_down_weighted_reduce_mlx_q8_g128", &HipBackend::fn_moe_dn_mlx_q8_g128_},
			{"shared_expert_gate_add",            &HipBackend::fn_shexp_gate_add_},
			{"mhc_broadcast_embed",               &HipBackend::fn_mhc_broadcast_},
			{"mhc_rmsnorm",                       &HipBackend::fn_mhc_rmsnorm_},
			{"mhc_split_scale_silu",              &HipBackend::fn_mhc_scale_silu_},
			{"mhc_mix_gated",                     &HipBackend::fn_mhc_mix_gated_},
			{"mhc_post_combine",                  &HipBackend::fn_mhc_post_combine_},
			{"mhc_mean_collapse",                 &HipBackend::fn_mhc_mean_collapse_},
			{"qsa_write_raw_k",                   &HipBackend::fn_qsa_write_raw_},
			{"qsa_pool_keys",                     &HipBackend::fn_qsa_pool_},
			{"qsa_select_blocks",                 &HipBackend::fn_qsa_select_},
			{"gqa_attention_sparse",              &HipBackend::fn_gqa_attn_sparse_},
			{"ple_gate_value",                    &HipBackend::fn_ple_gate_value_},
			{"ple_dilated_conv1d_silu",           &HipBackend::fn_ple_conv1d_},
			{"ple_add_residual",                  &HipBackend::fn_ple_add_res_},
		};
		for (const auto &spec : kSpecs) {
			if (get_kernel(spec.name, this->*(spec.slot)) != 0)
				return -EINVAL;
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Async HIP stream / memory helpers                                  */
	/* ------------------------------------------------------------------ */

	void *alloc_dev(size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		void *ptr = nullptr;
		hipError_t hrc = hip_->hipMalloc(&ptr, bytes);
		if (hrc != kHipSuccess || !ptr) {
			std::fprintf(stderr, "HipBackend: hipMalloc(%zu) failed: %d (%s)\n",
				     bytes, hrc, hip_err_str(hip_, hrc));
			return nullptr;
		}
		return ptr;
	}

	void free_dev(void *&ptr)
	{
		if (ptr && hip_ && hip_->hipFree) {
			(void)hip_->hipFree(ptr);
			ptr = nullptr;
		}
	}

	int memcpy_async(void *dst, const void *src, size_t bytes, int kind) const
	{
		if (bytes == 0u)
			return 0;
		hipError_t hrc = hip_->hipMemcpyAsync(dst, src, bytes, kind, stream_);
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
		hipError_t hrc = hip_->hipMemsetAsync(dst, value, bytes, stream_);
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

	void *upload_raw_dev(const void *data, size_t bytes)
	{
		if (!data || bytes == 0u)
			return nullptr;
		void *ptr = alloc_dev(bytes);
		if (!ptr)
			return nullptr;
		if (memcpy_async(ptr, data, bytes, kHipMemcpyHostToDevice) != 0 || sync() != 0) {
			free_dev(ptr);
			return nullptr;
		}
		return ptr;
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
	/* Weight upload & cleanup helpers                                    */
	/* ------------------------------------------------------------------ */

	int upload_matrix_weight(const TensorView &tv, HipWeight &out)
	{
		const size_t row_bytes   = ggml_row_nbytes(tv.type, tv.dims[0]);
		const size_t total_bytes = static_cast<size_t>(tv.dims[1]) * row_bytes;
		if (row_bytes == 0u || total_bytes == 0u)
			return -EINVAL;
		const uint8_t *src_ptr = nullptr;
		size_t src_bytes = 0u;
		int rc = materialize_tensor_view(active_store_, tv, upload_scratch_, &src_ptr, &src_bytes);
		if (rc != 0)
			return rc;
		if (!src_ptr || total_bytes > src_bytes)
			return -EINVAL;
		void *buf = upload_raw_dev(src_ptr, total_bytes);
		if (!buf)
			return -ENOMEM;
		out.buf       = buf;
		out.type      = tv.type;
		out.K         = static_cast<uint32_t>(tv.dims[0]);
		out.R         = static_cast<uint32_t>(tv.dims[1]);
		out.row_bytes = static_cast<uint32_t>(row_bytes);
		return 0;
	}

	int upload_matrix_split_rows(const TensorView &tv,
				     uint32_t rows_a,
				     uint32_t rows_b,
				     HipWeight &out_a,
				     HipWeight &out_b)
	{
		const size_t row_bytes = ggml_row_nbytes(tv.type, tv.dims[0]);
		const size_t bytes_a = static_cast<size_t>(rows_a) * row_bytes;
		const size_t bytes_b = static_cast<size_t>(rows_b) * row_bytes;
		if (row_bytes == 0u || bytes_a == 0u || bytes_b == 0u)
			return -EINVAL;
		const uint8_t *src_ptr = nullptr;
		size_t src_bytes = 0u;
		int rc = materialize_tensor_view(active_store_, tv, upload_scratch_, &src_ptr, &src_bytes);
		if (rc != 0)
			return rc;
		if (!src_ptr || bytes_a + bytes_b > src_bytes)
			return -EINVAL;
		void *buf_a = upload_raw_dev(src_ptr, bytes_a);
		if (!buf_a)
			return -ENOMEM;
		void *buf_b = upload_raw_dev(src_ptr + bytes_a, bytes_b);
		if (!buf_b) {
			free_dev(buf_a);
			return -ENOMEM;
		}
		out_a.buf       = buf_a;
		out_a.type      = tv.type;
		out_a.K         = static_cast<uint32_t>(tv.dims[0]);
		out_a.R         = rows_a;
		out_a.row_bytes = static_cast<uint32_t>(row_bytes);

		out_b.buf       = buf_b;
		out_b.type      = tv.type;
		out_b.K         = static_cast<uint32_t>(tv.dims[0]);
		out_b.R         = rows_b;
		out_b.row_bytes = static_cast<uint32_t>(row_bytes);
		return 0;
	}

	int upload_expert_slice(const TensorView &tv,
				uint32_t exp_start,
				uint32_t exp_end,
				HipExpertWeight &out)
	{
		const size_t   row_bytes  = ggml_row_nbytes(tv.type, tv.dims[0]);
		const uint64_t exp_stride = tv.dims[1] * static_cast<uint64_t>(row_bytes);
		if (row_bytes == 0u || exp_stride == 0u || exp_end > tv.dims[2])
			return -EINVAL;

		out.type          = tv.type;
		out.K             = static_cast<uint32_t>(tv.dims[0]);
		out.R             = static_cast<uint32_t>(tv.dims[1]);
		out.n_local       = (exp_end > exp_start) ? (exp_end - exp_start) : 0u;
		out.row_bytes     = static_cast<uint32_t>(row_bytes);
		out.expert_stride = exp_stride;
		out.buf           = nullptr;

		if (out.n_local == 0u)
			return 0;

		const uint8_t *src_ptr = nullptr;
		size_t src_bytes = 0u;
		int rc = materialize_tensor_view(active_store_, tv, upload_scratch_, &src_ptr, &src_bytes);
		if (rc != 0)
			return rc;
		const size_t slice_off   = static_cast<size_t>(exp_start) * static_cast<size_t>(exp_stride);
		const size_t slice_bytes = static_cast<size_t>(out.n_local) * static_cast<size_t>(exp_stride);
		if (!src_ptr || slice_off > src_bytes || slice_bytes > src_bytes - slice_off)
			return -EINVAL;
		out.buf = upload_raw_dev(src_ptr + slice_off, slice_bytes);
		return out.buf ? 0 : -ENOMEM;
	}

	int load_tensor_f32_store(const TensorView *tv, std::vector<float> &out)
	{
		if (!tv)
			return -EINVAL;
		TensorView mv = *tv;
		int rc = materialize_tensor_view(active_store_, *tv, upload_scratch_, &mv.data, &mv.nbytes);
		if (rc != 0)
			return rc;
		return load_tensor_f32(&mv, out);
	}

	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, void *&out_buf)
	{
		std::vector<float> tmp;
		int rc = load_tensor_f32_store(tv, tmp);
		if (rc != 0)
			return rc;
		if (expected_elems > 0u && tmp.size() != expected_elems)
			return -EINVAL;
		void *buf = upload_raw_dev(tmp.data(), tmp.size() * sizeof(float));
		if (!buf)
			return -ENOMEM;
		out_buf = buf;
		return 0;
	}

	int load_conv1d_transposed(const TensorView *conv,
				   uint32_t channels,
				   uint32_t conv_k,
				   void *&out_buf)
	{
		if (!conv)
			return -EINVAL;
		TensorView mv = *conv;
		int rc = materialize_tensor_view(active_store_, *conv, upload_scratch_, &mv.data, &mv.nbytes);
		if (rc != 0)
			return rc;
		std::vector<float> conv_ordered;
		rc = load_conv1d_weight_f32(&mv, conv_k, channels, conv_ordered);
		if (rc != 0)
			return rc;

		out_buf = upload_raw_dev(conv_ordered.data(), conv_ordered.size() * sizeof(float));
		return out_buf ? 0 : -ENOMEM;
	}

	void release_weight(HipWeight &w)
	{
		free_dev(w.buf);
		w = HipWeight{};
	}

	void release_expert_weight(HipExpertWeight &w)
	{
		free_dev(w.buf);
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

	void release_layer_weights(HipLayerWeights &lw)
	{
		free_dev(lw.attn_norm_w);
		free_dev(lw.ffn_norm_w);
		release_mhc(lw.hc_attn);
		release_mhc(lw.hc_ffn);
		release_weight(lw.attn_q);
		release_weight(lw.attn_k);
		release_weight(lw.attn_v);
		release_weight(lw.attn_output);
		free_dev(lw.attn_q_bias);
		free_dev(lw.attn_k_bias);
		free_dev(lw.attn_v_bias);
		free_dev(lw.attn_output_bias);
		free_dev(lw.attn_q_norm_w);
		free_dev(lw.attn_k_norm_w);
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
		release_weight(lw.ple_key);
		release_weight(lw.ple_value);
		free_dev(lw.ple_key_norm_w);
		free_dev(lw.ple_hidden_norm_w);
		free_dev(lw.ple_conv_norm_w);
		free_dev(lw.ple_conv1d_w);
		release_weight(lw.ffn_gate);
		release_weight(lw.ffn_up);
		release_weight(lw.ffn_down);
		release_weight(lw.ffn_gate_inp);
		release_expert_weight(lw.ffn_gate_exps);
		release_expert_weight(lw.ffn_up_exps);
		release_expert_weight(lw.ffn_gate_up_exps);
		release_expert_weight(lw.ffn_down_exps);
		release_weight(lw.ffn_gate_shexp);
		release_weight(lw.ffn_up_shexp);
		release_weight(lw.ffn_down_shexp);
		free_dev(lw.ffn_gate_inp_shexp);
	}

	void clear_weights()
	{
		if (lm_head_aliased_) {
			lm_head_ = HipWeight{};
			lm_head_aliased_ = false;
		} else {
			release_weight(lm_head_);
		}
		release_weight(token_embd_);
		free_dev(output_norm_w_);
		release_mhc(hc_head_);

		for (auto &lw : layers_)
			release_layer_weights(lw);
		layers_.clear();
		layer_start_         = 0u;
		layer_end_           = 0u;
		exp_start_           = 0u;
		exp_end_             = 0u;
		max_hc_low_rank_     = 0u;
		has_embed_           = false;
		has_head_            = false;
		has_any_full_        = false;
		has_any_linear_      = false;
		has_any_gate_        = false;
		has_any_moe_         = false;
		has_any_shexp_       = false;
		has_any_qsa_         = false;
		has_any_ple_         = false;
		experts_only_        = false;
		min_qsa_kpool_       = 0u;
		max_d_ff_            = 0u;
		max_d_ff_shared_     = 0u;
		h_nextn_tokens_        = 0u;
		last_hidden_tokens_    = 0u;
		mtp_h_tokens_          = 0u;
		rec_history_enabled_   = false;
		rec_history_max_slots_ = 0u;
		free_dev(mtp_h_buf_);
		mtp_h_cap_           = 0u;

		ple_table_data_      = nullptr;
		ple_table_type_      = GgmlType::Unknown;
		ple_table_rows_      = 0u;
		ple_table_row_bytes_ = 0u;
		ple_table_scale_     = 1.0f;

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
			if (layers_[l - layer_start_].kind == LayerKind::FullAttention)
				return true;
		}
		return false;
	}

	bool kv_range_writable(uint32_t slot_id, uint32_t pos, uint32_t n_tokens) const
	{
		if (n_tokens == 0u)
			return true;
		const uint32_t cur_blks = kv_pool_.slot_num_blocks(slot_id);
		const uint32_t b_first  = pos >> kKvBlockShift;
		const uint32_t b_last   = (pos + n_tokens - 1u) >> kKvBlockShift;
		for (uint32_t b = b_first; b <= b_last && b < cur_blks; b++) {
			if (!kv_pool_.is_block_writable(slot_id, b))
				return false;
		}
		return true;
	}

	int sync_block_tables()
	{
		if (!has_paged_kv_ || !kv_pool_.any_dirty())
			return 0;
		if (!block_table_buf_)
			return -EINVAL;
		if (block_table_pending_) {
			int rc = sync();
			if (rc != 0)
				return rc;
		}
		const uint32_t *src = kv_pool_.block_table_data();
		const size_t total_entries = kv_pool_.block_table_count();
		if (host_block_table_.size() != total_entries)
			host_block_table_.resize(total_entries, kInvalidKvBlock);
		const uint32_t stride = kv_pool_.max_blocks_per_slot();
		for (uint32_t s = 0u; s < kv_pool_.max_slots(); s++) {
			uint32_t lo = 0u, hi = 0u;
			if (!kv_pool_.slot_dirty_range(s, lo, hi))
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
		kv_pool_.clear_dirty();
		return 0;
	}

	void reset_slot_non_kv(uint32_t slot_id)
	{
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
		(void)sync();
	}

	int upload_batch_meta(const uint32_t *slot_ids,
			      const uint32_t *positions,
			      uint32_t n_items)
	{
		if (n_items == 0u)
			return 0;
		if (!slot_ids || !positions || n_items > kMaxBatchSlots)
			return -EINVAL;
		const size_t bytes = static_cast<size_t>(n_items) * sizeof(uint32_t);
		if (batch_meta_cached_n_ == n_items &&
		    std::memcmp(host_batch_slots_, slot_ids, bytes) == 0 &&
		    std::memcmp(host_batch_positions_, positions, bytes) == 0) {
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
		batch_meta_cached_n_ = n_items;
		return 0;
	}

	void clear_state()
	{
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
		kv_pool_             = KvBlockPool{};
		has_paged_kv_        = false;
		kv_type_k_           = KvCacheType::F16;
		kv_type_v_           = KvCacheType::F16;
		k_row_bytes_         = 0u;
		v_row_bytes_         = 0u;
		ple_token_history_slots_.clear();
		max_seq_len_         = 0u;
		max_slots_           = 0u;
		h_nextn_tokens_      = 0u;
		last_hidden_tokens_  = 0u;
		mtp_h_tokens_        = 0u;
		batch_meta_cached_n_ = 0u;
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
			      size_t v_pool_bytes = 0u)
	{
		const size_t ns = static_cast<size_t>(max_slots);
		if (lw.kind == LayerKind::FullAttention) {
			if (is_mtp) {
				const size_t kv_bytes = static_cast<size_t>(max_seq) *
							cfg_.n_kv_heads * cfg_.head_dim * sizeof(uint16_t);
				st.kv_bytes = kv_bytes;
				if (kv_bytes > 0u) {
					const size_t total_kv = ns * kv_bytes;
					st.k_cache = alloc_dev(total_kv);
					st.v_cache = alloc_dev(total_kv);
					if (!st.k_cache || !st.v_cache)
						return -ENOMEM;
					if (memset_async(st.k_cache, 0, total_kv) != 0 ||
					    memset_async(st.v_cache, 0, total_kv) != 0)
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
		} else {
			const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
						 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
						 : 0u;
			st.conv_bytes = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist * sizeof(float);
			st.s_bytes    = static_cast<size_t>(cfg_.ssm_val_heads) *
					cfg_.ssm_key_dim * cfg_.ssm_val_dim * sizeof(float);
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
		zero_buf(st.idx_k_raw, st.idx_k_raw_bytes);
		zero_buf(st.idx_k_pool, st.idx_k_pool_bytes);
		zero_buf(st.conv_state, st.conv_bytes);
		zero_buf(st.delta_s, st.s_bytes);
		zero_buf(st.ple_conv_state, st.ple_conv_bytes);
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
		free_dev(token_ids_buf_);
		free_dev(hidden_buf_);
		free_dev(x_norm_buf_);
		free_dev(proj_buf_);
		free_dev(h_nextn_buf_);
		free_dev(q_raw_buf_);
		free_dev(q_buf_);
		free_dev(gate_buf_);
		free_dev(k_buf_);
		free_dev(v_buf_);
		free_dev(attn_out_buf_);
		free_dev(lin_qkv_buf_);
		free_dev(lin_qkv_conv_buf_);
		free_dev(lin_z_buf_);
		free_dev(lin_a_buf_);
		free_dev(lin_b_buf_);
		free_dev(lin_y_buf_);
		free_dev(ffn_gate_buf_);
		free_dev(ffn_up_buf_);
		free_dev(moe_logits_buf_);
		free_dev(moe_exp_ids_buf_);
		free_dev(moe_exp_weights_buf_);
		free_dev(moe_act_buf_);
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
		free_dev(mtp_e_buf_);
		free_dev(mtp_h_norm_buf_);
		free_dev(mtp_eh_buf_);
		free_dev(mtp_hidden_buf_);
		scratch_tokens_     = 0u;
		h_nextn_tokens_     = 0u;
		last_hidden_tokens_ = 0u;
		qsa_scores_max_blk_ = 0u;
		qsa_sel_max_blk_    = 0u;
	}

	void clear_scratch()
	{
		clear_token_scratch();
		free_dev(mtp_h_buf_);
		mtp_h_cap_    = 0u;
		mtp_h_tokens_ = 0u;
		free_dev(logits_buf_);
		free_dev(wire_f16_buf_);
		logits_cap_   = 0u;
		wire_f16_cap_ = 0u;
		host_token_ids_.clear();
		host_ple_emb_.clear();
		host_moe_ids_.clear();
		host_moe_weights_.clear();
		token_ids_pending_   = false;
		batch_meta_pending_  = false;
		batch_meta_cached_n_ = 0u;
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
		if (n_tokens <= scratch_tokens_ && x_norm_buf_ != nullptr &&
		    qsa_scores_max_blk_ >= need_qsa_blk &&
		    qsa_sel_max_blk_ >= need_qsa_sel)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap     = std::max<uint32_t>(128u, n_tokens);
		const size_t   d       = cfg_.d_model;
		const size_t   res_d   = cfg_.residual_dim();
		const size_t   d_ff    = (max_d_ff_ > 0u) ? max_d_ff_ : cfg_.d_ff;
		const size_t   q_dim   = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
		const size_t   kv_dim  = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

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

		if (!experts_only_ && d_ff > 0u && (!layers_.empty() || mtp_.loaded)) {
			ffn_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
			ffn_up_buf_   = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
			if (!ffn_gate_buf_ || !ffn_up_buf_)
				goto oom;
		}

		if (has_any_moe_ || (mtp_.loaded && mtp_.layer.is_moe)) {
			const size_t top_k = std::max<uint32_t>(1u, cfg_.n_experts_used);
			moe_exp_ids_buf_     = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(int32_t));
			moe_exp_weights_buf_ = alloc_dev(static_cast<size_t>(cap) * top_k * sizeof(float));
			moe_act_buf_         = alloc_dev(static_cast<size_t>(cap) * top_k * cfg_.d_ff_expert * sizeof(float));
			if (!moe_exp_ids_buf_ || !moe_exp_weights_buf_ || !moe_act_buf_)
				goto oom;
			if (!experts_only_) {
				moe_logits_buf_ = alloc_dev(static_cast<size_t>(cap) * cfg_.n_experts * sizeof(float));
				if (!moe_logits_buf_)
					goto oom;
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

		if (!experts_only_ && cfg_.has_mhc()) {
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

		if (!experts_only_ && (has_any_full_ || mtp_.loaded)) {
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

	/* ------------------------------------------------------------------ */
	/* Per-layer, mHC, QSA, PLE, MoE & MTP weight loaders                 */
	/* ------------------------------------------------------------------ */

	int load_mhc_block(const ModelStore &gguf,
			   const std::string &blk_pfx,
			   const std::string &hc_pfx,
			   bool require_inject,
			   HipMhcWeights &out)
	{
		const std::string p = blk_pfx + hc_pfx;
		const TensorView *norm_tv = gguf.find_tensor(p + "norm.weight");
		const TensorView *di_tv   = gguf.find_tensor(p + "down_inject.weight");
		const TensorView *dn_tv   = gguf.find_tensor(p + "down.weight");
		const TensorView *up_tv   = gguf.find_tensor(p + "up.weight");
		const TensorView *in_tv   = gguf.find_tensor(p + "inject.weight");

		if (!norm_tv || !up_tv || (!di_tv && !dn_tv))
			return -ENOENT;
		if (!di_tv && !in_tv && require_inject)
			return -ENOENT;

		const size_t res_d = cfg_.residual_dim();
		uint32_t lr = cfg_.hc_low_rank;
		if (di_tv) {
			if (di_tv->ndims < 2u || di_tv->dims[0] != res_d || di_tv->dims[1] <= cfg_.hc_mult)
				return -EINVAL;
			if (lr == 0u)
				lr = static_cast<uint32_t>(di_tv->dims[1] - cfg_.hc_mult);
			if (validate_matrix_tensor(di_tv, res_d, static_cast<uint64_t>(lr) + cfg_.hc_mult) != 0)
				return -EINVAL;
		} else {
			if (dn_tv->ndims < 2u || dn_tv->dims[0] != res_d)
				return -EINVAL;
			if (lr == 0u)
				lr = static_cast<uint32_t>(dn_tv->dims[1]);
			if (validate_matrix_tensor(dn_tv, res_d, lr) != 0)
				return -EINVAL;
			if (in_tv && validate_matrix_tensor(in_tv, res_d, cfg_.hc_mult) != 0)
				return -EINVAL;
		}
		if (validate_matrix_tensor(up_tv, lr, res_d) != 0)
			return -EINVAL;

		release_mhc(out);

		int rc = upload_f32_tensor(norm_tv, res_d, out.norm_w);
		if (rc != 0)
			goto fail;

		if (di_tv) {
			if ((rc = upload_matrix_weight(*di_tv, out.down_inject)) != 0)
				goto fail;
			out.is_fused = true;
		} else {
			if ((rc = upload_matrix_weight(*dn_tv, out.down)) != 0)
				goto fail;
			if (in_tv) {
				if ((rc = upload_matrix_weight(*in_tv, out.inject)) != 0)
					goto fail;
			}
			out.is_fused = false;
		}

		if ((rc = upload_matrix_weight(*up_tv, out.up)) != 0)
			goto fail;

		out.low_rank = lr;
		out.valid    = true;
		return 0;

	fail:
		release_mhc(out);
		return rc;
	}

	int load_moe_weights(const ModelStore &gguf,
			     const std::string &pfx,
			     bool experts_only,
			     uint32_t exp_start,
			     uint32_t exp_end,
			     HipLayerWeights &lw)
	{
		lw.is_moe    = true;
		lw.exp_start = exp_start;
		lw.exp_end   = exp_end;
		has_any_moe_ = true;

		int rc = 0;
		if (!experts_only) {
			const TensorView *router = gguf.find_tensor(pfx + "ffn_gate_inp.weight");
			if (!router)
				return -ENOENT;
			if (validate_matrix_tensor(router, cfg_.d_model, cfg_.n_experts) != 0)
				return -EINVAL;
			if ((rc = upload_matrix_weight(*router, lw.ffn_gate_inp)) != 0)
				return rc;
		}

		const TensorView *gu_exps = gguf.find_tensor(pfx + "ffn_gate_up_exps.weight");
		const TensorView *g_exps  = gguf.find_tensor(pfx + "ffn_gate_exps.weight");
		const TensorView *u_exps  = gguf.find_tensor(pfx + "ffn_up_exps.weight");
		const TensorView *d_exps  = gguf.find_tensor(pfx + "ffn_down_exps.weight");
		if (!d_exps || (!gu_exps && (!g_exps || !u_exps)))
			return -ENOENT;

		if (gu_exps) {
			if (validate_expert_tensor(gu_exps, cfg_.d_model, 2u * cfg_.d_ff_expert, cfg_.n_experts) != 0)
				return -EINVAL;
			if ((rc = upload_expert_slice(*gu_exps, exp_start, exp_end, lw.ffn_gate_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = true;
		} else {
			if (validate_expert_tensor(g_exps, cfg_.d_model, cfg_.d_ff_expert, cfg_.n_experts) != 0 ||
			    validate_expert_tensor(u_exps, cfg_.d_model, cfg_.d_ff_expert, cfg_.n_experts) != 0)
				return -EINVAL;
			if ((rc = upload_expert_slice(*g_exps, exp_start, exp_end, lw.ffn_gate_exps)) != 0 ||
			    (rc = upload_expert_slice(*u_exps, exp_start, exp_end, lw.ffn_up_exps)) != 0)
				return rc;
			lw.moe_fused_gate_up = false;
		}

		if (validate_expert_tensor(d_exps, cfg_.d_ff_expert, cfg_.d_model, cfg_.n_experts) != 0)
			return -EINVAL;
		if ((rc = upload_expert_slice(*d_exps, exp_start, exp_end, lw.ffn_down_exps)) != 0)
			return rc;

		if (!experts_only) {
			const TensorView *sg  = gguf.find_tensor(pfx + "ffn_gate_shexp.weight");
			const TensorView *su  = gguf.find_tensor(pfx + "ffn_up_shexp.weight");
			const TensorView *sgu = gguf.find_tensor(pfx + "ffn_gate_up_shexp.weight");
			const TensorView *sd  = gguf.find_tensor(pfx + "ffn_down_shexp.weight");
			if (sd && ((sg && su) || sgu)) {
				const uint32_t d_sh = (cfg_.d_ff_shared > 0u)
						      ? cfg_.d_ff_shared
						      : static_cast<uint32_t>(sd->dims[0]);
				if (sgu && (!sg || !su)) {
					if (validate_matrix_tensor(sgu, cfg_.d_model, 2u * d_sh) != 0)
						return -EINVAL;
					if ((rc = upload_matrix_split_rows(*sgu, d_sh, d_sh,
									   lw.ffn_gate_shexp,
									   lw.ffn_up_shexp)) != 0)
						return rc;
				} else {
					if (validate_matrix_tensor(sg, cfg_.d_model, d_sh) != 0 ||
					    validate_matrix_tensor(su, cfg_.d_model, d_sh) != 0)
						return -EINVAL;
					if ((rc = upload_matrix_weight(*sg, lw.ffn_gate_shexp)) != 0 ||
					    (rc = upload_matrix_weight(*su, lw.ffn_up_shexp)) != 0)
						return rc;
				}
				if (validate_matrix_tensor(sd, d_sh, cfg_.d_model) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*sd, lw.ffn_down_shexp)) != 0)
					return rc;
				if (const TensorView *sginp = gguf.find_tensor(pfx + "ffn_gate_inp_shexp.weight")) {
					if ((rc = upload_f32_tensor(sginp, cfg_.d_model, lw.ffn_gate_inp_shexp)) != 0)
						return rc;
				}
				lw.has_shared_expert = true;
				has_any_shexp_ = true;
				if (d_sh > max_d_ff_shared_)
					max_d_ff_shared_ = d_sh;
			}
		}

		return 0;
	}

	int load_layer(const ModelStore &gguf,
		       uint32_t l,
		       const std::string &pfx,
		       bool experts_only,
		       uint32_t exp_start,
		       uint32_t exp_end,
		       HipLayerWeights &lw)
	{
		const bool is_mtp_layer = (l >= cfg_.n_layers);
		lw.kind = is_mtp_layer ? LayerKind::FullAttention : cfg_.layer_kind(l);

		if (experts_only) {
			if (!cfg_.is_moe())
				return -EINVAL;
			return load_moe_weights(gguf, pfx, true, exp_start, exp_end, lw);
		}

		int rc = 0;

		if (cfg_.has_mhc()) {
			rc = load_mhc_block(gguf, pfx, "hc_attn_", true, lw.hc_attn);
			if (rc == 0 && lw.hc_attn.valid) {
				if (lw.hc_attn.low_rank > max_hc_low_rank_)
					max_hc_low_rank_ = lw.hc_attn.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
			rc = load_mhc_block(gguf, pfx, "hc_ffn_", true, lw.hc_ffn);
			if (rc == 0 && lw.hc_ffn.valid) {
				if (lw.hc_ffn.low_rank > max_hc_low_rank_)
					max_hc_low_rank_ = lw.hc_ffn.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
		}

		if (!lw.hc_attn.valid) {
			const TensorView *anorm = gguf.find_tensor(pfx + "attn_norm.weight");
			if (!anorm)
				return -ENOENT;
			if ((rc = upload_f32_tensor(anorm, cfg_.d_model, lw.attn_norm_w)) != 0)
				return rc;
		}
		if (!lw.hc_ffn.valid) {
			const TensorView *fnorm = gguf.find_tensor(pfx + "ffn_norm.weight");
			if (!fnorm)
				fnorm = gguf.find_tensor(pfx + "post_attention_norm.weight");
			if (!fnorm)
				return -ENOENT;
			if ((rc = upload_f32_tensor(fnorm, cfg_.d_model, lw.ffn_norm_w)) != 0)
				return rc;
		}

		/* Optional PLE per-layer weights */
		if (!is_mtp_layer && cfg_.is_ple_layer(l)) {
			const TensorView *pk = find_tensor_any(gguf, pfx, {
				"ple_key.weight", "ple_k.weight", "ple_key_proj.weight",
			});
			const TensorView *pv = find_tensor_any(gguf, pfx, {
				"ple_value.weight", "ple_v.weight", "ple_value_proj.weight",
			});
			const TensorView *pc = find_tensor_any(gguf, pfx, {
				"ple_conv1d.weight", "ple_conv.weight",
			});
			if (pk && pv) {
				const uint64_t emb_dim   = static_cast<uint64_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
				const uint32_t k_streams = (pk->dims[1] == cfg_.residual_dim()) ? cfg_.hc_mult : 1u;
				if (validate_matrix_tensor(pk, emb_dim, static_cast<uint64_t>(k_streams) * cfg_.d_model) != 0 ||
				    validate_matrix_tensor(pv, emb_dim, cfg_.d_model) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*pk, lw.ple_key)) != 0 ||
				    (rc = upload_matrix_weight(*pv, lw.ple_value)) != 0)
					return rc;
				lw.ple_key_streams = k_streams;

				if (const TensorView *pkn = find_tensor_any(gguf, pfx, {
					"ple_norm_key.weight", "ple_key_norm.weight", "ple_k_norm.weight",
				})) {
					const uint64_t ne = pkn->nelements();
					if (ne != cfg_.d_model && ne != cfg_.residual_dim())
						return -EINVAL;
					if ((rc = upload_f32_tensor(pkn, static_cast<size_t>(ne), lw.ple_key_norm_w)) != 0)
						return rc;
					lw.ple_k_norm_per_stream = (ne == cfg_.residual_dim() && cfg_.hc_mult > 1u);
				}
				if (const TensorView *phn = find_tensor_any(gguf, pfx, {
					"ple_norm_query.weight", "ple_hidden_norm.weight",
					"ple_q_norm.weight", "ple_query_norm.weight", "ple_norm.weight",
				})) {
					const uint64_t ne = phn->nelements();
					if (ne != cfg_.d_model && ne != cfg_.residual_dim())
						return -EINVAL;
					if ((rc = upload_f32_tensor(phn, static_cast<size_t>(ne), lw.ple_hidden_norm_w)) != 0)
						return rc;
					lw.ple_h_norm_per_stream = (ne == cfg_.residual_dim() && cfg_.hc_mult > 1u);
				}
				if (const TensorView *pcn = find_tensor_any(gguf, pfx, {
					"ple_norm_conv.weight", "ple_conv_norm.weight",
				})) {
					const uint64_t ne = pcn->nelements();
					if (ne != cfg_.d_model && ne != cfg_.residual_dim())
						return -EINVAL;
					if ((rc = upload_f32_tensor(pcn, static_cast<size_t>(ne), lw.ple_conv_norm_w)) != 0)
						return rc;
					lw.ple_c_norm_per_stream = (ne == cfg_.residual_dim() && cfg_.hc_mult > 1u);
				}
				if (pc && cfg_.ple_conv_kernel > 0u) {
					const uint64_t ne = pc->nelements();
					const uint32_t ch = static_cast<uint32_t>(ne / cfg_.ple_conv_kernel);
					lw.ple_conv_streams = (ch == cfg_.residual_dim()) ? cfg_.hc_mult : 1u;
					if ((rc = load_conv1d_transposed(pc,
									 lw.ple_conv_streams * cfg_.d_model,
									 cfg_.ple_conv_kernel,
									 lw.ple_conv1d_w)) != 0)
						return rc;
				}
				for (size_t pi = 0; pi < cfg_.ple_layers.size(); pi++) {
					if (cfg_.ple_layers[pi] == l) {
						lw.ple_layer_idx = static_cast<uint32_t>(pi);
						break;
					}
				}
				lw.has_ple = true;
				has_any_ple_ = true;
			}
		}

		if (lw.kind == LayerKind::FullAttention) {
			has_any_full_ = true;
			if (cfg_.n_heads == 0u || cfg_.n_kv_heads == 0u || cfg_.head_dim == 0u)
				return -EINVAL;
			const uint64_t q_dim  = static_cast<uint64_t>(cfg_.n_heads) * cfg_.head_dim;
			const uint64_t kv_dim = static_cast<uint64_t>(cfg_.n_kv_heads) * cfg_.head_dim;

			const TensorView *wq = gguf.find_tensor(pfx + "attn_q.weight");
			const TensorView *wk = gguf.find_tensor(pfx + "attn_k.weight");
			const TensorView *wv = gguf.find_tensor(pfx + "attn_v.weight");
			const TensorView *wo = gguf.find_tensor(pfx + "attn_output.weight");
			if (!wq || !wk || !wv || !wo)
				return -ENOENT;

			lw.has_output_gate = (wq->dims[1] == 2u * q_dim);
			if (lw.has_output_gate)
				has_any_gate_ = true;
			const uint64_t expected_q_out = lw.has_output_gate ? (2u * q_dim) : q_dim;
			if (validate_matrix_tensor(wq, cfg_.d_model, expected_q_out) != 0 ||
			    validate_matrix_tensor(wk, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wv, cfg_.d_model, kv_dim) != 0 ||
			    validate_matrix_tensor(wo, q_dim, cfg_.d_model) != 0)
				return -EINVAL;

			if ((rc = upload_matrix_weight(*wq, lw.attn_q)) != 0 ||
			    (rc = upload_matrix_weight(*wk, lw.attn_k)) != 0 ||
			    (rc = upload_matrix_weight(*wv, lw.attn_v)) != 0 ||
			    (rc = upload_matrix_weight(*wo, lw.attn_output)) != 0)
				return rc;

			if (const TensorView *bq = gguf.find_tensor(pfx + "attn_q.bias")) {
				if ((rc = upload_f32_tensor(bq, static_cast<size_t>(expected_q_out), lw.attn_q_bias)) != 0)
					return rc;
			}
			if (const TensorView *bk = gguf.find_tensor(pfx + "attn_k.bias")) {
				if ((rc = upload_f32_tensor(bk, static_cast<size_t>(kv_dim), lw.attn_k_bias)) != 0)
					return rc;
			}
			if (const TensorView *bv = gguf.find_tensor(pfx + "attn_v.bias")) {
				if ((rc = upload_f32_tensor(bv, static_cast<size_t>(kv_dim), lw.attn_v_bias)) != 0)
					return rc;
			}
			if (const TensorView *bo = gguf.find_tensor(pfx + "attn_output.bias")) {
				if ((rc = upload_f32_tensor(bo, cfg_.d_model, lw.attn_output_bias)) != 0)
					return rc;
			}
			if (const TensorView *qn = gguf.find_tensor(pfx + "attn_q_norm.weight")) {
				if ((rc = upload_f32_tensor(qn, cfg_.head_dim, lw.attn_q_norm_w)) != 0)
					return rc;
			}
			if (const TensorView *kn = gguf.find_tensor(pfx + "attn_k_norm.weight")) {
				if ((rc = upload_f32_tensor(kn, cfg_.head_dim, lw.attn_k_norm_w)) != 0)
					return rc;
			}

			/* Optional QSA Sparse Indexer weights */
			const uint32_t kpool = is_mtp_layer ? 0u : cfg_.qsa_compress_ratio(l);
			if (kpool > 0u && cfg_.indexer_n_heads > 0u && cfg_.indexer_head_dim > 0u) {
				const TensorView *iq = find_tensor_any(gguf, pfx, {
					"indexer.q_proj.weight", "index_q.weight", "indexer_q.weight",
					"attn_index_q.weight", "attn_indexer_q.weight", "qsa_index_q.weight",
				});
				const TensorView *ik = find_tensor_any(gguf, pfx, {
					"indexer.k_proj.weight", "index_k.weight", "indexer_k.weight",
					"attn_index_k.weight", "attn_indexer_k.weight", "qsa_index_k.weight",
				});
				if (iq || ik) {
					if (!iq || !ik)
						return -ENOENT;
					const uint64_t idx_q_out = static_cast<uint64_t>(cfg_.indexer_n_heads) *
								   cfg_.indexer_head_dim;
					if (validate_matrix_tensor(iq, cfg_.d_model, idx_q_out) != 0 ||
					    validate_matrix_tensor(ik, cfg_.d_model, cfg_.indexer_head_dim) != 0)
						return -EINVAL;
					if ((rc = upload_matrix_weight(*iq, lw.idx_q)) != 0 ||
					    (rc = upload_matrix_weight(*ik, lw.idx_k)) != 0)
						return rc;
					if (const TensorView *iqn = find_tensor_any(gguf, pfx, {
						"indexer.q_norm.weight", "index_q_norm.weight", "indexer_q_norm.weight",
						"attn_index_q_norm.weight", "attn_indexer_q_norm.weight", "qsa_index_q_norm.weight",
					})) {
						if ((rc = upload_f32_tensor(iqn, cfg_.indexer_head_dim, lw.idx_q_norm_w)) != 0)
							return rc;
					}
					if (const TensorView *ikn = find_tensor_any(gguf, pfx, {
						"indexer.k_norm.weight", "index_k_norm.weight", "indexer_k_norm.weight",
						"attn_index_k_norm.weight", "attn_indexer_k_norm.weight", "qsa_index_k_norm.weight",
					})) {
						if ((rc = upload_f32_tensor(ikn, cfg_.indexer_head_dim, lw.idx_k_norm_w)) != 0)
							return rc;
					}
					lw.has_qsa   = true;
					lw.qsa_kpool = kpool;
					has_any_qsa_ = true;
					if (min_qsa_kpool_ == 0u || kpool < min_qsa_kpool_)
						min_qsa_kpool_ = kpool;
				}
			}
		} else {
			has_any_linear_ = true;
			if (cfg_.ssm_key_heads == 0u || cfg_.ssm_val_heads == 0u ||
			    cfg_.ssm_key_dim == 0u || cfg_.ssm_val_dim == 0u ||
			    cfg_.ssm_conv_kernel == 0u)
				return -EINVAL;
			const uint64_t expect_qkv =
				2u * static_cast<uint64_t>(cfg_.ssm_key_heads) * cfg_.ssm_key_dim +
				static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			const uint64_t expect_inner =
				static_cast<uint64_t>(cfg_.ssm_val_heads) * cfg_.ssm_val_dim;
			if (cfg_.ssm_qkv_dim != expect_qkv || cfg_.ssm_inner_dim != expect_inner)
				return -EINVAL;

			const TensorView *qkvz  = gguf.find_tensor(pfx + "attn_qkvz.weight");
			const TensorView *qkv   = gguf.find_tensor(pfx + "attn_qkv.weight");
			const TensorView *gate  = gguf.find_tensor(pfx + "attn_gate.weight");
			const TensorView *ba    = gguf.find_tensor(pfx + "ssm_ba.weight");
			const TensorView *alpha = gguf.find_tensor(pfx + "ssm_alpha.weight");
			const TensorView *beta  = gguf.find_tensor(pfx + "ssm_beta.weight");
			const TensorView *dt_b  = gguf.find_tensor(pfx + "ssm_dt.bias");
			const TensorView *ssm_a = gguf.find_tensor(pfx + "ssm_a");
			const TensorView *conv  = gguf.find_tensor(pfx + "ssm_conv1d.weight");
			const TensorView *snorm = gguf.find_tensor(pfx + "ssm_norm.weight");
			const TensorView *sout  = gguf.find_tensor(pfx + "ssm_out.weight");

			if ((!qkvz && (!qkv || !gate)) || (!ba && (!alpha || !beta)) ||
			    !dt_b || !ssm_a || !conv || !snorm || !sout)
				return -ENOENT;

			if (qkvz) {
				if (validate_matrix_tensor(qkvz, cfg_.d_model,
							   static_cast<uint64_t>(cfg_.ssm_qkv_dim) + cfg_.ssm_inner_dim) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_split_rows(*qkvz, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim,
								   lw.attn_qkv, lw.attn_gate)) != 0)
					return rc;
			} else {
				if (validate_matrix_tensor(qkv, cfg_.d_model, cfg_.ssm_qkv_dim) != 0 ||
				    validate_matrix_tensor(gate, cfg_.d_model, cfg_.ssm_inner_dim) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*qkv, lw.attn_qkv)) != 0 ||
				    (rc = upload_matrix_weight(*gate, lw.attn_gate)) != 0)
					return rc;
			}

			if (ba) {
				if (validate_matrix_tensor(ba, cfg_.d_model, 2u * cfg_.ssm_val_heads) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_split_rows(*ba, cfg_.ssm_val_heads, cfg_.ssm_val_heads,
								   lw.ssm_beta, lw.ssm_alpha)) != 0)
					return rc;
			} else {
				if (validate_matrix_tensor(alpha, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
				    validate_matrix_tensor(beta, cfg_.d_model, cfg_.ssm_val_heads) != 0)
					return -EINVAL;
				if ((rc = upload_matrix_weight(*alpha, lw.ssm_alpha)) != 0 ||
				    (rc = upload_matrix_weight(*beta, lw.ssm_beta)) != 0)
					return rc;
			}

			if (validate_matrix_tensor(sout, cfg_.ssm_inner_dim, cfg_.d_model) != 0)
				return -EINVAL;
			if ((rc = upload_matrix_weight(*sout, lw.ssm_out)) != 0)
				return rc;

			if ((rc = upload_f32_tensor(dt_b, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
			    (rc = upload_f32_tensor(ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
			    (rc = upload_f32_tensor(snorm, cfg_.ssm_val_dim, lw.ssm_norm_w)) != 0)
				return rc;

			if ((rc = load_conv1d_transposed(conv, cfg_.ssm_qkv_dim, cfg_.ssm_conv_kernel,
							 lw.ssm_conv1d_w)) != 0)
				return rc;
		}

		/* FFN: MoE vs Dense SwiGLU */
		const bool layer_has_moe = cfg_.is_moe() &&
					   (gguf.find_tensor(pfx + "ffn_gate_inp.weight") != nullptr);
		if (layer_has_moe)
			return load_moe_weights(gguf, pfx, false, exp_start, exp_end, lw);

		const TensorView *fg = gguf.find_tensor(pfx + "ffn_gate.weight");
		const TensorView *fu = gguf.find_tensor(pfx + "ffn_up.weight");
		const TensorView *fd = gguf.find_tensor(pfx + "ffn_down.weight");
		if (!fg || !fu || !fd)
			return -ENOENT;
		const uint32_t d_ff = (cfg_.d_ff > 0u) ? cfg_.d_ff : static_cast<uint32_t>(fg->dims[1]);
		if (validate_matrix_tensor(fg, cfg_.d_model, d_ff) != 0 ||
		    validate_matrix_tensor(fu, cfg_.d_model, d_ff) != 0 ||
		    validate_matrix_tensor(fd, d_ff, cfg_.d_model) != 0)
			return -EINVAL;

		if ((rc = upload_matrix_weight(*fg, lw.ffn_gate)) != 0 ||
		    (rc = upload_matrix_weight(*fu, lw.ffn_up)) != 0 ||
		    (rc = upload_matrix_weight(*fd, lw.ffn_down)) != 0)
			return rc;
		if (d_ff > max_d_ff_)
			max_d_ff_ = d_ff;

		return 0;
	}

	int load_mtp_block(const ModelStore &gguf)
	{
		uint32_t mtp_l = cfg_.mtp_layer_idx();
		if (!gguf.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
		    gguf.find_tensor("blk.0.nextn.eh_proj.weight")) {
			mtp_l = 0u;
		}
		const std::string blk_pfx = "blk." + std::to_string(mtp_l) + ".";

		const TensorView *eh = gguf.find_tensor(blk_pfx + "nextn.eh_proj.weight");
		if (!eh) eh = gguf.find_tensor("nextn.eh_proj.weight");
		if (!eh) eh = gguf.find_tensor("mtp.eh_proj.weight");
		if (!eh || eh->ndims < 2u)
			return -ENOENT;

		const TensorView *en = gguf.find_tensor(blk_pfx + "nextn.enorm.weight");
		if (!en) en = gguf.find_tensor("nextn.enorm.weight");
		if (!en) en = gguf.find_tensor("mtp.enorm.weight");

		const TensorView *hn = gguf.find_tensor(blk_pfx + "nextn.hnorm.weight");
		if (!hn) hn = gguf.find_tensor("nextn.hnorm.weight");
		if (!hn) hn = gguf.find_tensor("mtp.hnorm.weight");

		int rc = 0;
		uint32_t e_dim = cfg_.d_model;
		if (en) {
			const uint64_t ne = en->nelements();
			if (ne != cfg_.d_model && ne != cfg_.residual_dim())
				return -EINVAL;
			e_dim = static_cast<uint32_t>(ne);
			if ((rc = upload_f32_tensor(en, e_dim, mtp_.enorm_w)) != 0)
				return rc;
		}

		uint32_t h_dim = (eh->dims[0] > e_dim) ? static_cast<uint32_t>(eh->dims[0] - e_dim) : cfg_.d_model;
		if (hn) {
			const uint64_t ne = hn->nelements();
			if (ne != cfg_.d_model && ne != cfg_.residual_dim())
				return -EINVAL;
			h_dim = static_cast<uint32_t>(ne);
			if ((rc = upload_f32_tensor(hn, h_dim, mtp_.hnorm_w)) != 0)
				return rc;
		}

		const TensorView *shn = gguf.find_tensor(blk_pfx + "nextn.shared_head_norm.weight");
		if (!shn) shn = gguf.find_tensor("nextn.shared_head_norm.weight");
		if (!shn) shn = gguf.find_tensor("mtp.shared_head_norm.weight");
		if (shn) {
			if ((rc = upload_f32_tensor(shn, cfg_.d_model, mtp_.head_norm_w)) != 0)
				return rc;
		}

		if (cfg_.has_mhc()) {
			rc = load_mhc_block(gguf, blk_pfx, "nextn.hc_head_", false, mtp_.hc_head);
			if (rc == -ENOENT)
				rc = load_mhc_block(gguf, "nextn.", "hc_head_", false, mtp_.hc_head);
			if (rc == 0 && mtp_.hc_head.valid) {
				if (mtp_.hc_head.low_rank > max_hc_low_rank_)
					max_hc_low_rank_ = mtp_.hc_head.low_rank;
			} else if (rc != -ENOENT) {
				return rc;
			}
		}

		const std::string layer_pfx = (gguf.find_tensor(blk_pfx + "attn_q.weight") != nullptr)
					      ? blk_pfx : std::string("nextn.");
		rc = load_layer(gguf, cfg_.mtp_layer_idx(), layer_pfx, false,
				0u, cfg_.n_experts, mtp_.layer);
		if (rc != 0)
			return rc;

		const bool mtp_uses_mhc = cfg_.has_mhc() && mtp_.layer.hc_attn.valid;
		const bool per_stream_eh = (mtp_uses_mhc &&
					    e_dim == cfg_.d_model &&
					    h_dim == cfg_.residual_dim() &&
					    eh->dims[0] == 2u * static_cast<uint64_t>(cfg_.d_model) &&
					    eh->dims[1] == cfg_.d_model);
		if ((!per_stream_eh &&
		     eh->dims[0] != static_cast<uint64_t>(e_dim) + h_dim &&
		     eh->dims[0] != 2u * static_cast<uint64_t>(cfg_.residual_dim())) ||
		    (eh->dims[1] != cfg_.d_model && eh->dims[1] != cfg_.residual_dim()))
			return -EINVAL;
		if ((rc = upload_matrix_weight(*eh, mtp_.eh_proj)) != 0)
			return rc;
		mtp_.enorm_dim = e_dim;
		mtp_.hnorm_dim = h_dim;

		mtp_.loaded = true;
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Kernel dispatch primitives (all enqueue onto stream_)              */
	/* ------------------------------------------------------------------ */

	hipFunction_t matmul_fn_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:    return fn_matmul_f32_;
		case GgmlType::F16:    return fn_matmul_f16_;
		case GgmlType::BF16:   return fn_matmul_bf16_;
		case GgmlType::Q4_0:   return fn_matmul_q4_0_;
		case GgmlType::Q5_0:   return fn_matmul_q5_0_;
		case GgmlType::Q5_1:   return fn_matmul_q5_1_;
		case GgmlType::Q8_0:   return fn_matmul_q8_0_;
		case GgmlType::Q4_K:   return fn_matmul_q4_k_;
		case GgmlType::Q5_K:   return fn_matmul_q5_k_;
		case GgmlType::Q6_K:   return fn_matmul_q6_k_;
		case GgmlType::IQ4_NL:      return fn_matmul_iq4_nl_;
		case GgmlType::MLX_Q4_G32:  return fn_matmul_mlx_q4_g32_;
		case GgmlType::MLX_Q4_G64:  return fn_matmul_mlx_q4_g64_;
		case GgmlType::MLX_Q4_G128: return fn_matmul_mlx_q4_g128_;
		case GgmlType::MLX_Q8_G32:  return fn_matmul_mlx_q8_g32_;
		case GgmlType::MLX_Q8_G64:  return fn_matmul_mlx_q8_g64_;
		case GgmlType::MLX_Q8_G128: return fn_matmul_mlx_q8_g128_;
		default:                    return nullptr;
		}
	}

	hipFunction_t moe_gu_fn_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:         return fn_moe_gu_f32_;
		case GgmlType::F16:         return fn_moe_gu_f16_;
		case GgmlType::BF16:        return fn_moe_gu_bf16_;
		case GgmlType::Q4_0:        return fn_moe_gu_q4_0_;
		case GgmlType::Q5_0:        return fn_moe_gu_q5_0_;
		case GgmlType::Q5_1:        return fn_moe_gu_q5_1_;
		case GgmlType::Q8_0:        return fn_moe_gu_q8_0_;
		case GgmlType::Q4_K:        return fn_moe_gu_q4_k_;
		case GgmlType::Q5_K:        return fn_moe_gu_q5_k_;
		case GgmlType::Q6_K:        return fn_moe_gu_q6_k_;
		case GgmlType::IQ4_NL:      return fn_moe_gu_iq4_nl_;
		case GgmlType::MLX_Q4_G32:  return fn_moe_gu_mlx_q4_g32_;
		case GgmlType::MLX_Q4_G64:  return fn_moe_gu_mlx_q4_g64_;
		case GgmlType::MLX_Q4_G128: return fn_moe_gu_mlx_q4_g128_;
		case GgmlType::MLX_Q8_G32:  return fn_moe_gu_mlx_q8_g32_;
		case GgmlType::MLX_Q8_G64:  return fn_moe_gu_mlx_q8_g64_;
		case GgmlType::MLX_Q8_G128: return fn_moe_gu_mlx_q8_g128_;
		default:                    return nullptr;
		}
	}

	hipFunction_t moe_dn_fn_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:         return fn_moe_dn_f32_;
		case GgmlType::F16:         return fn_moe_dn_f16_;
		case GgmlType::BF16:        return fn_moe_dn_bf16_;
		case GgmlType::Q4_0:        return fn_moe_dn_q4_0_;
		case GgmlType::Q5_0:        return fn_moe_dn_q5_0_;
		case GgmlType::Q5_1:        return fn_moe_dn_q5_1_;
		case GgmlType::Q8_0:        return fn_moe_dn_q8_0_;
		case GgmlType::Q4_K:        return fn_moe_dn_q4_k_;
		case GgmlType::Q5_K:        return fn_moe_dn_q5_k_;
		case GgmlType::Q6_K:        return fn_moe_dn_q6_k_;
		case GgmlType::IQ4_NL:      return fn_moe_dn_iq4_nl_;
		case GgmlType::MLX_Q4_G32:  return fn_moe_dn_mlx_q4_g32_;
		case GgmlType::MLX_Q4_G64:  return fn_moe_dn_mlx_q4_g64_;
		case GgmlType::MLX_Q4_G128: return fn_moe_dn_mlx_q4_g128_;
		case GgmlType::MLX_Q8_G32:  return fn_moe_dn_mlx_q8_g32_;
		case GgmlType::MLX_Q8_G64:  return fn_moe_dn_mlx_q8_g64_;
		case GgmlType::MLX_Q8_G128: return fn_moe_dn_mlx_q8_g128_;
		default:                    return nullptr;
		}
	}

	int launch_embed(void *out_ptr, uint32_t n_tokens, int32_t single_tok_id) const
	{
		void    *emb_w     = token_embd_.buf;
		void    *tok_ptr   = token_ids_buf_;
		uint32_t d_model   = cfg_.d_model;
		uint32_t row_bytes = token_embd_.row_bytes;
		uint32_t gtype     = static_cast<uint32_t>(token_embd_.type);
		void *params[] = {
			&emb_w, &tok_ptr, &out_ptr,
			&n_tokens, &d_model, &row_bytes, &gtype, &single_tok_id
		};
		return launch_kernel(fn_embed_, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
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
		if (n_tokens == 0u || w.R == 0u || w.K == 0u)
			return 0;
		hipFunction_t fn = matmul_fn_for(w.type);
		if (!fn)
			return -EINVAL;

		/* 4 wave32 warps (128 threads) per block -> 4 rows x up to 8 tokens per block */
		const unsigned int row_blocks = (w.R + 3u) / 4u;
		const unsigned int tok_blocks = (n_tokens + 7u) / 8u;
		return launch(fn, row_blocks, tok_blocks, 128u, 0u,
			      x, w.buf, bias ? bias : dummy_buf_, y,
			      n_tokens, w.K, w.R, w.row_bytes, bias ? 1u : 0u);
	}

	int launch_add_residual(void *h, void *delta, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		return launch(fn_add_res_, (count + 255u) / 256u, 1u, 256u, 0u, h, delta, count);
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
		int rc = launch_mhc_rmsnorm(res_hc, x_elem_offset, hc.norm_w, mhc_xn_buf_, n_tokens);
		if (rc != 0)
			return rc;

		uint32_t lr       = hc.low_rank;
		uint32_t hc_mult  = cfg_.hc_mult;
		uint32_t is_fused = hc.is_fused ? 1u : 0u;
		uint32_t has_inj  = (inject_out != nullptr && (hc.is_fused || hc.inject.buf != nullptr)) ? 1u : 0u;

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

	int run_ple_block_impl(const HipLayerWeights &lw, HipLayerState &st,
			       uint32_t n_tokens, uint32_t slot_id,
			       const uint32_t *batch_slot_ids) const
	{
		if (!lw.has_ple || !ple_emb_buf_)
			return 0;

		const size_t emb_dim = static_cast<size_t>(cfg_.ple_n_heads) * cfg_.ple_head_dim;
		void *ple_in = ptr_add_bytes(ple_emb_buf_,
					     static_cast<size_t>(lw.ple_layer_idx) *
					     static_cast<size_t>(scratch_tokens_) * emb_dim * sizeof(float));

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
				    ple_key_buf_, ple_val_buf_, hidden_buf_,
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
				      hidden_buf_, ple_gated_buf_, ple_conv_out_buf_,
				      n_tokens, cfg_.hc_mult, cfg_.d_model, lw.ple_conv_streams);
		}

		return launch_add_residual(hidden_buf_, ple_gated_buf_, n_tokens * cfg_.residual_dim());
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

	int run_full_attention_qkv_prep(const HipLayerWeights &lw,
					uint32_t n_tokens,
					void **out_q_active) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;

		int rc = launch_matmul(x_norm_buf_, n_tokens, lw.attn_q, lw.attn_q_bias, q_raw_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.attn_k, lw.attn_k_bias, k_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.attn_v, lw.attn_v_bias, v_buf_);
		if (rc != 0)
			return rc;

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

		if (lw.attn_q_norm_w) {
			rc = launch_rmsnorm(q_active, 0u, lw.attn_q_norm_w, q_active,
					    n_tokens * nh, hd, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		if (lw.attn_k_norm_w) {
			rc = launch_rmsnorm(k_buf_, 0u, lw.attn_k_norm_w, k_buf_,
					    n_tokens * nkvh, hd, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		}
		*out_q_active = q_active;
		return 0;
	}

	int launch_kv_write_paged(void *k_in,
				  void *v_in,
				  void *k_pool,
				  void *v_pool,
				  uint32_t n_tokens,
				  uint32_t slot_id,
				  uint32_t pos_base,
				  bool is_batched) const
	{
		const uint32_t nkvh        = cfg_.n_kv_heads;
		const uint32_t hd          = cfg_.head_dim;
		const uint32_t use_group32 = ((hd % 32u) == 0u) ? 1u : 0u;
		const uint64_t total       = (use_group32 != 0u)
						     ? (static_cast<uint64_t>(n_tokens) * nkvh * (hd >> 5))
						     : (static_cast<uint64_t>(n_tokens) * nkvh * hd);
		if (total == 0u)
			return 0;
		const unsigned int grid_x = static_cast<unsigned int>((total + 255u) / 256u);
		return launch(fn_kv_write_paged_, grid_x, 1u, 256u, 0u,
			      k_in, v_in, k_pool, v_pool, block_table_buf_,
			      is_batched ? batch_slots_buf_ : dummy_buf_,
			      is_batched ? batch_positions_buf_ : dummy_buf_,
			      n_tokens, nkvh, hd, slot_id, pos_base,
			      kv_pool_.max_blocks_per_slot(),
			      static_cast<uint32_t>(kv_type_k_),
			      static_cast<uint32_t>(kv_type_v_),
			      static_cast<uint32_t>(k_row_bytes_),
			      static_cast<uint32_t>(v_row_bytes_),
			      is_batched ? 1u : 0u,
			      use_group32);
	}

	int launch_gqa_paged_or_splitk(void *q_in,
				       void *k_pool,
				       void *v_pool,
				       void *gate_in,
				       void *out_buf,
				       uint32_t n_items,
				       uint32_t slot_id,
				       uint32_t pos_base,
				       uint32_t max_seq,
				       bool has_output_gate,
				       bool is_batched) const
	{
		const uint32_t nh         = cfg_.n_heads;
		const uint32_t nkvh       = cfg_.n_kv_heads;
		const uint32_t hd         = cfg_.head_dim;
		const float    attn_scale = 1.0f / std::sqrtf(static_cast<float>(hd));
		const unsigned int sh     = align16_u32(4u * static_cast<size_t>(hd) * sizeof(float));
		const uint32_t has_gate   = has_output_gate ? 1u : 0u;
		const uint32_t batched_u  = is_batched ? 1u : 0u;
		const uint32_t max_blks   = kv_pool_.max_blocks_per_slot();
		const uint32_t kv_tk      = static_cast<uint32_t>(kv_type_k_);
		const uint32_t kv_tv      = static_cast<uint32_t>(kv_type_v_);
		const uint32_t k_rb       = static_cast<uint32_t>(k_row_bytes_);
		const uint32_t v_rb       = static_cast<uint32_t>(v_row_bytes_);
		void *slots_p             = is_batched ? batch_slots_buf_ : dummy_buf_;
		void *pos_p               = is_batched ? batch_positions_buf_ : dummy_buf_;
		void *gate_p              = has_output_gate ? gate_in : dummy_buf_;

		uint32_t n_splits = 1u;
		if (n_items <= splitk_max_items_ && splitk_o_buf_ && splitk_ml_buf_)
			n_splits = choose_split_k(max_seq, nh, n_items, kHipSplitKTargetWg);

		if (n_splits <= 1u) {
			return launch(fn_gqa_paged_, nh, n_items, 128u, sh,
				      q_in, k_pool, v_pool, block_table_buf_,
				      gate_p, out_buf, slots_p, pos_p,
				      n_items, nh, nkvh, hd, slot_id, pos_base,
				      max_blks, kv_tk, kv_tv, k_rb, v_rb,
				      has_gate, batched_u, attn_scale);
		}

		int rc = launch3d(fn_gqa_paged_splitk_, nh, n_items, n_splits, 128u, sh,
				  q_in, k_pool, v_pool, block_table_buf_,
				  splitk_o_buf_, splitk_ml_buf_, slots_p, pos_p,
				  n_items, nh, nkvh, hd, slot_id, pos_base,
				  max_blks, kv_tk, kv_tv, k_rb, v_rb,
				  batched_u, n_splits, attn_scale);
		if (rc != 0)
			return rc;
		return launch(fn_gqa_splitk_reduce_, nh, n_items, 128u, 0u,
			      splitk_o_buf_, splitk_ml_buf_, gate_p, out_buf,
			      n_items, nh, hd, n_splits, has_gate);
	}

	int run_full_attention(const HipLayerWeights &lw,
			       HipLayerState &st,
			       uint32_t pos,
			       uint32_t n_tokens,
			       uint32_t slot_id = 0u,
			       bool is_mtp = false) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd;

		void *q_active = nullptr;
		int rc = run_full_attention_qkv_prep(lw, n_tokens, &q_active);
		if (rc != 0)
			return rc;

		if (rdim >= 2u) {
			const uint32_t half_r = rdim >> 1;
			const uint32_t neox   = cfg_.rope_neox ? 1u : 0u;

			const uint32_t q_total = n_tokens * nh * half_r;
			if (q_total > 0u) {
				rc = launch(fn_rope_, (q_total + 255u) / 256u, 1u, 256u, 0u,
					    q_active, n_tokens, nh, hd, rdim, pos,
					    cfg_.rope_theta, neox);
				if (rc != 0)
					return rc;
			}

			const uint32_t k_total = n_tokens * nkvh * half_r;
			if (k_total > 0u) {
				rc = launch(fn_rope_, (k_total + 255u) / 256u, 1u, 256u, 0u,
					    k_buf_, n_tokens, nkvh, hd, rdim, pos,
					    cfg_.rope_theta, neox);
				if (rc != 0)
					return rc;
			}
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

		/* Write K, V into head-major paged KV pools */
		rc = launch_kv_write_paged(k_buf_, v_buf_, st.k_pool, st.v_pool,
					   n_tokens, slot_id, pos, /*is_batched=*/false);
		if (rc != 0)
			return rc;

		/* QSA sparse indexer update & optional sparse attention */
		bool run_sparse = false;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			void *idx_raw_slot  = slot_ptr(st.idx_k_raw, slot_id, st.idx_k_raw_bytes);
			void *idx_pool_slot = slot_ptr(st.idx_k_pool, slot_id, st.idx_k_pool_bytes);

			rc = launch_matmul(x_norm_buf_, n_tokens, lw.idx_k, nullptr, qsa_k_buf_);
			if (rc != 0)
				return rc;
			{
				const uint32_t total = n_tokens * idx_hd;
				rc = launch(fn_qsa_write_raw_, (total + 255u) / 256u, 1u, 256u, 0u,
					    qsa_k_buf_, idx_raw_slot, n_tokens, idx_hd, pos);
				if (rc != 0)
					return rc;
			}

			if (lw.qsa_kpool > 0u) {
				const uint32_t b_start = pos / lw.qsa_kpool;
				const uint32_t b_end   = (pos + n_tokens) / lw.qsa_kpool;
				if (b_end > b_start) {
					rc = run_qsa_pool_range(lw, st, b_start, b_end, slot_id);
					if (rc != 0)
						return rc;
				}
			}

			if (should_run_qsa_sparse(lw, pos + n_tokens)) {
				run_sparse = true;
				rc = launch_matmul(x_norm_buf_, n_tokens, lw.idx_q, nullptr, qsa_q_buf_);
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
					const uint32_t tot = n_tokens * idx_nh * (idx_rdim >> 1);
					rc = launch(fn_rope_, (tot + 255u) / 256u, 1u, 256u, 0u,
						    qsa_q_buf_, n_tokens, idx_nh, idx_hd, idx_rdim, pos,
						    cfg_.rope_theta, 1u);
					if (rc != 0)
						return rc;
				}

				const uint32_t n_sel_blk = std::max<uint32_t>(1u, cfg_.indexer_top_k / lw.qsa_kpool);
				const uint32_t max_blk   = static_cast<uint32_t>(
					std::max<size_t>(1u, qsa_scores_max_blk_));
				rc = launch(fn_qsa_select_, n_tokens, 1u, 256u, 0u,
					    qsa_q_buf_, idx_pool_slot, qsa_scores_buf_,
					    qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
					    n_tokens, pos, idx_nh, idx_hd, lw.qsa_kpool,
					    cfg_.indexer_top_k, n_sel_blk, max_blk,
					    1.0f / std::sqrtf(static_cast<float>(idx_hd)));
				if (rc != 0)
					return rc;

				const unsigned int shared_bytes = align16_u32(
					4u * static_cast<size_t>(hd) * sizeof(float));
				rc = launch(fn_gqa_attn_sparse_, nh, n_tokens, 128u, shared_bytes,
					    q_active, st.k_pool, st.v_pool, block_table_buf_,
					    lw.has_output_gate ? gate_buf_ : dummy_buf_,
					    qsa_sel_blocks_buf_, qsa_sel_counts_buf_,
					    attn_out_buf_, n_tokens, nh, nkvh, hd, slot_id, pos,
					    kv_pool_.max_blocks_per_slot(),
					    static_cast<uint32_t>(kv_type_k_),
					    static_cast<uint32_t>(kv_type_v_),
					    static_cast<uint32_t>(k_row_bytes_),
					    static_cast<uint32_t>(v_row_bytes_),
					    lw.has_output_gate ? 1u : 0u, lw.qsa_kpool, n_sel_blk,
					    1.0f / std::sqrtf(static_cast<float>(hd)));
				if (rc != 0)
					return rc;
			}
		}

		/* Paged causal GQA attention (single-pass or adaptive Split-K) */
		if (!run_sparse) {
			rc = launch_gqa_paged_or_splitk(q_active, st.k_pool, st.v_pool,
							gate_buf_, attn_out_buf_,
							n_tokens, slot_id, pos, pos + n_tokens,
							lw.has_output_gate, /*is_batched=*/false);
			if (rc != 0)
				return rc;
		}

		return launch_matmul(attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
	}

	int run_full_attention_batched(const HipLayerWeights &lw,
				       HipLayerState &st,
				       const uint32_t *slot_ids,
				       const uint32_t *positions,
				       uint32_t n_items) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd;

		void *q_active = nullptr;
		int rc = run_full_attention_qkv_prep(lw, n_items, &q_active);
		if (rc != 0)
			return rc;

		if (rdim >= 2u) {
			const uint32_t half_r = rdim >> 1;
			const uint32_t neox   = cfg_.rope_neox ? 1u : 0u;

			const uint32_t q_total = n_items * nh * half_r;
			if (q_total > 0u) {
				rc = launch(fn_rope_batched_, (q_total + 255u) / 256u, 1u, 256u, 0u,
					    q_active, batch_positions_buf_, n_items, nh, hd, rdim,
					    cfg_.rope_theta, neox);
				if (rc != 0)
					return rc;
			}

			const uint32_t k_total = n_items * nkvh * half_r;
			if (k_total > 0u) {
				rc = launch(fn_rope_batched_, (k_total + 255u) / 256u, 1u, 256u, 0u,
					    k_buf_, batch_positions_buf_, n_items, nkvh, hd, rdim,
					    cfg_.rope_theta, neox);
				if (rc != 0)
					return rc;
			}
		}

		rc = launch_kv_write_paged(k_buf_, v_buf_, st.k_pool, st.v_pool,
					   n_items, 0u, 0u, /*is_batched=*/true);
		if (rc != 0)
			return rc;

		const float attn_scale = 1.0f / std::sqrtf(static_cast<float>(hd));
		const unsigned int shared_bytes = align16_u32(4u * static_cast<size_t>(hd) * sizeof(float));
		const uint32_t has_gate = lw.has_output_gate ? 1u : 0u;

		bool any_sparse = false;
		if (lw.has_qsa) {
			const uint32_t idx_nh = cfg_.indexer_n_heads;
			const uint32_t idx_hd = cfg_.indexer_head_dim;

			rc = launch_matmul(x_norm_buf_, n_items, lw.idx_k, nullptr, qsa_k_buf_);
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
				rc = launch_matmul(x_norm_buf_, n_items, lw.idx_q, nullptr, qsa_q_buf_);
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
					rc = launch(fn_rope_batched_, (tot + 255u) / 256u, 1u, 256u, 0u,
						    qsa_q_buf_, batch_positions_buf_, n_items,
						    idx_nh, idx_hd, idx_rdim, cfg_.rope_theta, 1u);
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

						rc = launch(fn_gqa_attn_sparse_, nh, 1u, 128u, shared_bytes,
							    qp_i, st.k_pool, st.v_pool, block_table_buf_, gp_i,
							    qsa_sel_blocks_buf_, qsa_sel_counts_buf_, op_i,
							    1u, nh, nkvh, hd, sid, pos_i,
							    kv_pool_.max_blocks_per_slot(),
							    static_cast<uint32_t>(kv_type_k_),
							    static_cast<uint32_t>(kv_type_v_),
							    static_cast<uint32_t>(k_row_bytes_),
							    static_cast<uint32_t>(v_row_bytes_),
							    has_gate, lw.qsa_kpool, n_sel_blk, attn_scale);
						if (rc != 0)
							return rc;
					} else {
						rc = launch_gqa_paged_or_splitk(
							qp_i, st.k_pool, st.v_pool, gp_i, op_i,
							1u, sid, pos_i, pos_i + 1u,
							lw.has_output_gate, /*is_batched=*/false);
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
			rc = launch_gqa_paged_or_splitk(q_active, st.k_pool, st.v_pool,
							gate_buf_, attn_out_buf_,
							n_items, 0u, 0u, max_seq,
							lw.has_output_gate, /*is_batched=*/true);
			if (rc != 0)
				return rc;
		}

		return launch_matmul(attn_out_buf_, n_items, lw.attn_output, lw.attn_output_bias, proj_buf_);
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
			const unsigned int shared_bytes = align16_u32(
				(2u * static_cast<size_t>(cfg_.ssm_key_dim) +
				 static_cast<size_t>(cfg_.ssm_val_dim)) * sizeof(float));
			const uint32_t g_sig = cfg_.ssm_gate_sigmoid ? 1u : 0u;
			rc = launch(fn_deltanet_, cfg_.ssm_val_heads, 1u, 128u, shared_bytes,
				    lin_qkv_conv_buf_, lin_z_buf_, lin_a_buf_, lin_b_buf_,
				    lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm_w, delta_s_slot, lin_y_buf_,
				    st.hist_s ? st.hist_s : dummy_buf_,
				    n_tokens, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim,
				    cfg_.ssm_key_heads, cfg_.ssm_val_heads,
				    cfg_.ssm_key_dim, cfg_.ssm_val_dim, cfg_.rms_eps,
				    g_sig, rec_h, max_sl, sl_off);
			if (rc != 0)
				return rc;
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
			const uint32_t g_sig = cfg_.ssm_gate_sigmoid ? 1u : 0u;
			rc = launch(fn_deltanet_batched_, cfg_.ssm_val_heads, n_items, 128u, shared_bytes,
				    lin_qkv_conv_buf_, lin_z_buf_, lin_a_buf_, lin_b_buf_,
				    lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm_w, st.delta_s, lin_y_buf_,
				    batch_slots_buf_, n_items, cfg_.ssm_qkv_dim, cfg_.ssm_inner_dim,
				    cfg_.ssm_key_heads, cfg_.ssm_val_heads,
				    cfg_.ssm_key_dim, cfg_.ssm_val_dim, cfg_.rms_eps, g_sig);
			if (rc != 0)
				return rc;
		}

		return launch_matmul(lin_y_buf_, n_items, lw.ssm_out, nullptr, proj_buf_);
	}

	int run_attention_sublayer_impl(const HipLayerWeights &lw,
					HipLayerState &st,
					uint32_t pos,
					uint32_t n_tokens,
					uint32_t slot_id,
					const uint32_t *batch_slots,
					const uint32_t *batch_positions,
					bool is_mtp = false) const
	{
		int rc = 0;
		if (lw.hc_attn.valid) {
			rc = run_mhc_pre_mix(hidden_buf_, 0u, lw.hc_attn,
					     n_tokens, x_norm_buf_, mhc_inject_buf_);
		} else {
			rc = launch_rmsnorm(hidden_buf_, 0u, lw.attn_norm_w, x_norm_buf_,
					    n_tokens, cfg_.d_model, cfg_.rms_eps);
		}
		if (rc != 0)
			return rc;

		if (batch_slots) {
			if (lw.kind == LayerKind::FullAttention)
				rc = run_full_attention_batched(lw, st, batch_slots, batch_positions, n_tokens);
			else
				rc = run_linear_attention_batched(lw, st, n_tokens);
		} else {
			if (lw.kind == LayerKind::FullAttention)
				rc = run_full_attention(lw, st, pos, n_tokens, slot_id, is_mtp);
			else
				rc = run_linear_attention(lw, st, n_tokens, slot_id);
		}
		if (rc != 0)
			return rc;

		if (lw.hc_attn.valid)
			return run_mhc_post_combine(hidden_buf_, proj_buf_, mhc_inject_buf_, n_tokens);
		return launch_add_residual(hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	int run_pre_ffn_norm(const HipLayerWeights &lw, uint32_t n_tokens) const
	{
		if (lw.hc_ffn.valid) {
			return run_mhc_pre_mix(hidden_buf_, 0u, lw.hc_ffn,
					       n_tokens, x_norm_buf_, mhc_inject_buf_);
		}
		return launch_rmsnorm(hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_,
				      n_tokens, cfg_.d_model, cfg_.rms_eps);
	}

	int run_post_ffn_residual(const HipLayerWeights &lw, uint32_t n_tokens, void *ffn_out) const
	{
		if (lw.hc_ffn.valid)
			return run_mhc_post_combine(hidden_buf_, ffn_out, mhc_inject_buf_, n_tokens);
		return launch_add_residual(hidden_buf_, ffn_out, n_tokens * cfg_.d_model);
	}

	int run_dense_swiglu_body(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf) const
	{
		const uint32_t d_ff = lw.ffn_gate.R;
		const uint32_t n_ff = n_tokens * d_ff;

		int rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_gate, nullptr, ffn_gate_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_up, nullptr, ffn_up_buf_);
		if (rc != 0)
			return rc;

		if (n_ff > 0u) {
			rc = launch(fn_swiglu_, (n_ff + 255u) / 256u, 1u, 256u, 0u,
				    ffn_gate_buf_, ffn_up_buf_, ffn_gate_buf_, n_ff);
			if (rc != 0)
				return rc;
		}

		return launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, nullptr, out_buf);
	}

	int launch_moe_router_topk(uint32_t n_tokens) const
	{
		void    *logits = moe_logits_buf_;
		void    *ids    = moe_exp_ids_buf_;
		void    *wts    = moe_exp_weights_buf_;
		uint32_t n_exp  = cfg_.n_experts;
		uint32_t top_k  = cfg_.n_experts_used;
		uint32_t norm_w = cfg_.expert_weights_norm ? 1u : 0u;
		float    wscale = cfg_.expert_weights_scale;

		void *params[] = { &logits, &ids, &wts, &n_tokens, &n_exp, &top_k, &norm_w, &wscale };
		const unsigned int sh = align16_u32(static_cast<size_t>(n_exp) * sizeof(float));
		return launch_kernel(fn_moe_router_, n_tokens, 1u, 1u, 128u, 1u, 1u, sh, params);
	}

	int run_moe_local_experts(const HipLayerWeights &lw, uint32_t n_tokens, void *out_buf) const
	{
		if (lw.exp_end <= lw.exp_start || !lw.ffn_down_exps.buf)
			return launch_zero_f32(out_buf, n_tokens * cfg_.d_model);

		const uint32_t top_k    = cfg_.n_experts_used;
		const uint32_t d_ff_exp = cfg_.d_ff_expert;

		/* 1. Fused gate + up + SwiGLU for active local experts */
		{
			void *x_p   = x_norm_buf_;
			void *g_buf = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.buf : lw.ffn_gate_exps.buf;
			void *u_buf = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.buf : lw.ffn_up_exps.buf;
			void *ids   = moe_exp_ids_buf_;
			void *act   = moe_act_buf_;

			const GgmlType g_type = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
			const GgmlType u_type = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;

			uint32_t nt     = n_tokens;
			uint32_t dm     = cfg_.d_model;
			uint32_t dfe    = d_ff_exp;
			uint32_t tk     = top_k;
			uint32_t es     = lw.exp_start;
			uint32_t ee     = lw.exp_end;
			uint32_t grb    = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.row_bytes : lw.ffn_gate_exps.row_bytes;
			uint32_t urb    = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.row_bytes : lw.ffn_up_exps.row_bytes;
			uint64_t gstr   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.expert_stride : lw.ffn_gate_exps.expert_stride;
			uint64_t ustr   = lw.moe_fused_gate_up ? lw.ffn_gate_up_exps.expert_stride : lw.ffn_up_exps.expert_stride;
			uint64_t uoff   = lw.moe_fused_gate_up ? (static_cast<uint64_t>(d_ff_exp) * lw.ffn_gate_up_exps.row_bytes) : 0ull;
			const unsigned int row_blocks = (d_ff_exp + 3u) / 4u;

			int rc = 0;
			if (g_type == u_type) {
				hipFunction_t fn = moe_gu_fn_for(g_type);
				if (!fn)
					return -ENOTSUP;
				void *params[] = {
					&x_p, &g_buf, &u_buf, &ids, &act,
					&nt, &dm, &dfe, &tk, &es, &ee, &grb, &urb, &gstr, &ustr, &uoff
				};
				rc = launch_kernel(fn, row_blocks, n_tokens * top_k, 1u,
						   128u, 1u, 1u, 0u, params);
			} else {
				uint32_t gt = static_cast<uint32_t>(g_type);
				uint32_t ut = static_cast<uint32_t>(u_type);
				void *params[] = {
					&x_p, &g_buf, &u_buf, &ids, &act,
					&nt, &dm, &dfe, &tk, &es, &ee, &gt, &ut, &grb, &urb, &gstr, &ustr, &uoff
				};
				rc = launch_kernel(fn_moe_gu_generic_, row_blocks, n_tokens * top_k, 1u,
						   128u, 1u, 1u, 0u, params);
			}
			if (rc != 0)
				return rc;
		}

		/* 2. Down projection + weighted reduction over active local experts */
		{
			hipFunction_t fn = moe_dn_fn_for(lw.ffn_down_exps.type);
			if (!fn)
				return -EINVAL;
			void    *act  = moe_act_buf_;
			void    *dw   = lw.ffn_down_exps.buf;
			void    *ids  = moe_exp_ids_buf_;
			void    *wts  = moe_exp_weights_buf_;
			uint32_t nt   = n_tokens;
			uint32_t dm   = cfg_.d_model;
			uint32_t dfe  = d_ff_exp;
			uint32_t tk   = top_k;
			uint32_t es   = lw.exp_start;
			uint32_t ee   = lw.exp_end;
			uint32_t drb  = lw.ffn_down_exps.row_bytes;
			uint64_t dstr = lw.ffn_down_exps.expert_stride;
			const unsigned int row_blocks = (cfg_.d_model + 3u) / 4u;

			void *params[] = {
				&act, &dw, &ids, &wts, &out_buf,
				&nt, &dm, &dfe, &tk, &es, &ee, &drb, &dstr
			};
			return launch_kernel(fn, row_blocks, n_tokens, 1u, 128u, 1u, 1u, 0u, params);
		}
	}

	int run_shared_expert_add(const HipLayerWeights &lw, uint32_t n_tokens, void *moe_out) const
	{
		const uint32_t d_sh = lw.ffn_gate_shexp.R;
		const uint32_t n_sh = n_tokens * d_sh;

		int rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_gate_shexp, nullptr, shexp_gate_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_up_shexp, nullptr, shexp_up_buf_);
		if (rc != 0)
			return rc;
		if (n_sh > 0u) {
			void    *gp = shexp_gate_buf_;
			void    *up = shexp_up_buf_;
			void    *op = shexp_gate_buf_;
			uint32_t c  = n_sh;
			void *params[] = { &gp, &up, &op, &c };
			rc = launch_kernel(fn_swiglu_, (c + 255u) / 256u, 1u, 1u, 256u, 1u, 1u, 0u, params);
			if (rc != 0)
				return rc;
		}
		rc = launch_matmul(shexp_gate_buf_, n_tokens, lw.ffn_down_shexp, nullptr, shexp_out_buf_);
		if (rc != 0)
			return rc;

		void    *xn   = x_norm_buf_;
		void    *gw   = lw.ffn_gate_inp_shexp ? lw.ffn_gate_inp_shexp : dummy_buf_;
		void    *so   = shexp_out_buf_;
		uint32_t dm   = cfg_.d_model;
		uint32_t hgat = lw.ffn_gate_inp_shexp ? 1u : 0u;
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
				bool is_mtp = false) const
	{
		int rc = 0;
		if (lw.has_ple) {
			rc = run_ple_block_impl(lw, st, n_tokens, slot_id, batch_slots);
			if (rc != 0)
				return rc;
		}
		rc = run_attention_sublayer_impl(lw, st, pos, n_tokens, slot_id,
						 batch_slots, batch_positions, is_mtp);
		if (rc != 0)
			return rc;
		rc = run_pre_ffn_norm(lw, n_tokens);
		if (rc != 0)
			return rc;

		if (lw.is_moe) {
			rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_gate_inp, nullptr, moe_logits_buf_);
			if (rc != 0)
				return rc;
			rc = launch_moe_router_topk(n_tokens);
			if (rc != 0)
				return rc;
			rc = run_moe_local_experts(lw, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
			if (lw.has_shared_expert) {
				rc = run_shared_expert_add(lw, n_tokens, proj_buf_);
				if (rc != 0)
					return rc;
			}
		} else {
			rc = run_dense_swiglu_body(lw, n_tokens, proj_buf_);
			if (rc != 0)
				return rc;
		}

		return run_post_ffn_residual(lw, n_tokens, proj_buf_);
	}

	int run_full_layer(const HipLayerWeights &lw,
			   HipLayerState &st,
			   uint32_t pos,
			   uint32_t n_tokens,
			   uint32_t slot_id = 0u,
			   bool is_mtp = false) const
	{
		return run_full_layer_impl(lw, st, pos, n_tokens, slot_id, nullptr, nullptr, is_mtp);
	}

	int run_full_layer_batched(const HipLayerWeights &lw,
				   HipLayerState &st,
				   const uint32_t *slot_ids,
				   const uint32_t *positions,
				   uint32_t n_items) const
	{
		return run_full_layer_impl(lw, st, 0u, n_items, 0u, slot_ids, positions);
	}

	/* ------------------------------------------------------------------ */
	/* Async copy & wire transfer helpers                                 */
	/* ------------------------------------------------------------------ */

	int enqueue_export_f32_to_shared(void *src_f32,
					 size_t n_elems,
					 const struct cinder_metal_buf_info &info,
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

	int enqueue_import_f32_from_shared(const struct cinder_metal_buf_info &info,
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
				     cinder_metal_buf_t *shared,
				     size_t byte_offset,
				     bool wire_f32)
	{
		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;
		rc = enqueue_export_f32_to_shared(src_f32, n_elems, info, byte_offset, wire_f32);
		if (rc != 0)
			return rc;
		return sync();
	}

	int import_f32_buf_from_shared(cinder_metal_buf_t *shared,
				       size_t byte_offset,
				       void *dst_f32,
				       size_t n_elems,
				       bool wire_f32)
	{
		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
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
		if (!has_any_linear_ && !has_any_ple_)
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
				 const struct cinder_metal_buf_info &info,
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

	int transfer_layer_state(uint32_t layer,
				 uint32_t pos_start,
				 uint32_t n_tokens,
				 cinder_metal_buf_t *shared,
				 size_t byte_offset,
				 bool is_export)
	{
		if (experts_only_ || !shared || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;

		const size_t idx  = layer - layer_start_;
		const auto &lw    = layers_[idx];
		auto &st          = states_[idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;

		/* Staging vectors live in outer scope so async DMA pointers stay valid until sync(). */
		std::vector<uint8_t> k_stage;
		std::vector<uint8_t> v_stage;
		uint32_t exp_b_start = 0u;
		size_t   exp_k_off   = 0u;
		size_t   exp_v_off   = 0u;
		bool     need_unpack = false;

		size_t cur_off = byte_offset;
		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
				return -EINVAL;
			if (n_tokens == 0u && st.ple_conv_bytes == 0u)
				return sync();

			if (n_tokens > 0u) {
				if (!has_paged_kv_ || !st.k_pool || !st.v_pool)
					return -EINVAL;
				if (!info.cpu_ptr)
					return -EIO;

				const uint32_t nkvh       = cfg_.n_kv_heads;
				const size_t k_bytes      = static_cast<size_t>(n_tokens) * nkvh * k_row_bytes_;
				const size_t v_bytes      = static_cast<size_t>(n_tokens) * nkvh * v_row_bytes_;
				const size_t k_blk_bytes  = static_cast<size_t>(nkvh) * kKvBlockSize * k_row_bytes_;
				const size_t v_blk_bytes  = static_cast<size_t>(nkvh) * kKvBlockSize * v_row_bytes_;
				const uint32_t b_start    = pos_start >> kKvBlockShift;
				const uint32_t b_end      = KvBlockPool::blocks_for_tokens(pos_start + n_tokens);
				const uint32_t n_blks     = b_end - b_start;

				if (is_export) {
					if (kv_pool_.slot_num_blocks(0u) < b_end)
						return -EINVAL;
					for (uint32_t b = b_start; b < b_end; b++) {
						if (kv_pool_.lookup_block(0u, b) == kInvalidKvBlock)
							return -EINVAL;
					}
					k_stage.resize(static_cast<size_t>(n_blks) * k_blk_bytes);
					v_stage.resize(static_cast<size_t>(n_blks) * v_blk_bytes);
					for (uint32_t b = b_start; b < b_end; b++) {
						const uint32_t phys = kv_pool_.lookup_block(0u, b);
						const size_t b_rel  = static_cast<size_t>(b - b_start);
						rc = memcpy_async(k_stage.data() + b_rel * k_blk_bytes,
								  ptr_add_bytes(st.k_pool, static_cast<size_t>(phys) * k_blk_bytes),
								  k_blk_bytes, kHipMemcpyDeviceToHost);
						if (rc != 0) {
							(void)sync();
							return rc;
						}
						rc = memcpy_async(v_stage.data() + b_rel * v_blk_bytes,
								  ptr_add_bytes(st.v_pool, static_cast<size_t>(phys) * v_blk_bytes),
								  v_blk_bytes, kHipMemcpyDeviceToHost);
						if (rc != 0) {
							(void)sync();
							return rc;
						}
					}
					exp_b_start = b_start;
					exp_k_off   = cur_off;
					exp_v_off   = cur_off + k_bytes;
					need_unpack = true;
				} else {
					if (!kv_range_writable(0u, pos_start, n_tokens))
						return -EINVAL;
					rc = kv_pool_.ensure_slot_blocks(0u, pos_start + n_tokens);
					if (rc != 0)
						return rc;

					k_stage.assign(static_cast<size_t>(n_blks) * k_blk_bytes, 0u);
					v_stage.assign(static_cast<size_t>(n_blks) * v_blk_bytes, 0u);
					const uint8_t *src_k = static_cast<const uint8_t *>(info.cpu_ptr) + cur_off;
					const uint8_t *src_v = src_k + k_bytes;
					for (uint32_t t = 0u; t < n_tokens; t++) {
						const uint32_t p          = pos_start + t;
						const uint32_t b_rel      = (p >> kKvBlockShift) - b_start;
						const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
						for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
							const uint64_t k_dst = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, k_row_bytes_);
							const uint64_t v_dst = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, v_row_bytes_);
							std::memcpy(k_stage.data() + k_dst,
								    src_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
								    k_row_bytes_);
							std::memcpy(v_stage.data() + v_dst,
								    src_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
								    v_row_bytes_);
						}
					}

					for (uint32_t b = b_start; b < b_end; b++) {
						if (!kv_pool_.is_block_writable(0u, b)) {
							(void)sync();
							return -EINVAL;
						}
						const uint32_t phys = kv_pool_.lookup_block(0u, b);
						if (phys == kInvalidKvBlock) {
							(void)sync();
							return -EINVAL;
						}
						const uint32_t b_rel    = b - b_start;
						const uint32_t blk_tok0 = b << kKvBlockShift;
						const uint32_t lo       = (pos_start > blk_tok0) ? (pos_start - blk_tok0) : 0u;
						const uint32_t hi       = std::min<uint32_t>(kKvBlockSize, (pos_start + n_tokens) - blk_tok0);
						if (lo == 0u && hi == kKvBlockSize) {
							rc = memcpy_async(ptr_add_bytes(st.k_pool, static_cast<size_t>(phys) * k_blk_bytes),
									  k_stage.data() + static_cast<size_t>(b_rel) * k_blk_bytes,
									  k_blk_bytes, kHipMemcpyHostToDevice);
							if (rc != 0) {
								(void)sync();
								return rc;
							}
							rc = memcpy_async(ptr_add_bytes(st.v_pool, static_cast<size_t>(phys) * v_blk_bytes),
									  v_stage.data() + static_cast<size_t>(b_rel) * v_blk_bytes,
									  v_blk_bytes, kHipMemcpyHostToDevice);
							if (rc != 0) {
								(void)sync();
								return rc;
							}
						} else {
							const size_t span = static_cast<size_t>(hi - lo);
							for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
								const uint64_t k_dev = kv_pool_row_offset(phys, kvh, lo, nkvh, k_row_bytes_);
								const uint64_t k_src = kv_pool_row_offset(b_rel, kvh, lo, nkvh, k_row_bytes_);
								rc = memcpy_async(ptr_add_bytes(st.k_pool, static_cast<size_t>(k_dev)),
										  k_stage.data() + k_src,
										  span * k_row_bytes_, kHipMemcpyHostToDevice);
								if (rc != 0) {
									(void)sync();
									return rc;
								}
								const uint64_t v_dev = kv_pool_row_offset(phys, kvh, lo, nkvh, v_row_bytes_);
								const uint64_t v_src = kv_pool_row_offset(b_rel, kvh, lo, nkvh, v_row_bytes_);
								rc = memcpy_async(ptr_add_bytes(st.v_pool, static_cast<size_t>(v_dev)),
										  v_stage.data() + v_src,
										  span * v_row_bytes_, kHipMemcpyHostToDevice);
								if (rc != 0) {
									(void)sync();
									return rc;
								}
							}
						}
					}
				}
				cur_off += k_bytes + v_bytes;
			}
			if (lw.has_qsa && st.idx_k_raw && n_tokens > 0u) {
				const size_t qsa_off   = static_cast<size_t>(pos_start) * cfg_.indexer_head_dim * sizeof(float);
				const size_t qsa_bytes = static_cast<size_t>(n_tokens) * cfg_.indexer_head_dim * sizeof(float);
				rc = copy_vram_and_shared(ptr_add_bytes(st.idx_k_raw, qsa_off),
							  info, cur_off, qsa_bytes, is_export);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				cur_off += qsa_bytes;
			}
		} else {
			if (st.conv_bytes > 0u && st.conv_state) {
				rc = copy_vram_and_shared(st.conv_state, info, cur_off, st.conv_bytes, is_export);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				cur_off += st.conv_bytes;
			}
			if (st.s_bytes > 0u && st.delta_s) {
				rc = copy_vram_and_shared(st.delta_s, info, cur_off, st.s_bytes, is_export);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
				cur_off += st.s_bytes;
			}
		}

		if (st.ple_conv_bytes > 0u && st.ple_conv_state) {
			rc = copy_vram_and_shared(st.ple_conv_state, info, cur_off, st.ple_conv_bytes, is_export);
			if (rc != 0) {
				(void)sync();
				return rc;
			}
		}

		if (!is_export && lw.kind == LayerKind::FullAttention && lw.has_qsa && n_tokens > 0u) {
			const uint32_t b_start = pos_start / lw.qsa_kpool;
			const uint32_t b_end   = (pos_start + n_tokens) / lw.qsa_kpool;
			if (b_end > b_start) {
				rc = run_qsa_pool_range(lw, st, b_start, b_end);
				if (rc != 0) {
					(void)sync();
					return rc;
				}
			}
		}

		rc = sync();
		if (rc != 0)
			return rc;

		if (need_unpack) {
			const uint32_t nkvh = cfg_.n_kv_heads;
			uint8_t *dst_k = static_cast<uint8_t *>(info.cpu_ptr) + exp_k_off;
			uint8_t *dst_v = static_cast<uint8_t *>(info.cpu_ptr) + exp_v_off;
			for (uint32_t t = 0u; t < n_tokens; t++) {
				const uint32_t p          = pos_start + t;
				const uint32_t b_rel      = (p >> kKvBlockShift) - exp_b_start;
				const uint32_t off_in_blk = p & (kKvBlockSize - 1u);
				for (uint32_t kvh = 0u; kvh < nkvh; kvh++) {
					const uint64_t k_src = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, k_row_bytes_);
					const uint64_t v_src = kv_pool_row_offset(b_rel, kvh, off_in_blk, nkvh, v_row_bytes_);
					std::memcpy(dst_k + (static_cast<size_t>(t) * nkvh + kvh) * k_row_bytes_,
						    k_stage.data() + k_src, k_row_bytes_);
					std::memcpy(dst_v + (static_cast<size_t>(t) * nkvh + kvh) * v_row_bytes_,
						    v_stage.data() + v_src, v_row_bytes_);
				}
			}
		}
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	const HipApi               *hip_ = nullptr;
	std::string                 device_name_;
	struct cinder_metal_hip_fns hip_alloc_fns_{};

	hipModule_t  module_       = nullptr;
	hipStream_t  stream_       = nullptr;
	hipEvent_t   sync_ev_      = nullptr;
	void        *dummy_buf_    = nullptr;
	mutable bool stream_dirty_ = false;

	/* Resolved HSACO kernel functions */
	hipFunction_t fn_embed_             = nullptr;
	hipFunction_t fn_rmsnorm_           = nullptr;
	hipFunction_t fn_matmul_f32_        = nullptr;
	hipFunction_t fn_matmul_f16_        = nullptr;
	hipFunction_t fn_matmul_bf16_       = nullptr;
	hipFunction_t fn_matmul_q4_0_       = nullptr;
	hipFunction_t fn_matmul_q5_0_       = nullptr;
	hipFunction_t fn_matmul_q5_1_       = nullptr;
	hipFunction_t fn_matmul_q8_0_       = nullptr;
	hipFunction_t fn_matmul_q4_k_       = nullptr;
	hipFunction_t fn_matmul_q5_k_       = nullptr;
	hipFunction_t fn_matmul_q6_k_       = nullptr;
	hipFunction_t fn_matmul_iq4_nl_      = nullptr;
	hipFunction_t fn_matmul_mlx_q4_g32_  = nullptr;
	hipFunction_t fn_matmul_mlx_q4_g64_  = nullptr;
	hipFunction_t fn_matmul_mlx_q4_g128_ = nullptr;
	hipFunction_t fn_matmul_mlx_q8_g32_  = nullptr;
	hipFunction_t fn_matmul_mlx_q8_g64_  = nullptr;
	hipFunction_t fn_matmul_mlx_q8_g128_ = nullptr;
	hipFunction_t fn_split_q_           = nullptr;
	hipFunction_t fn_rope_              = nullptr;
	hipFunction_t fn_kv_write_          = nullptr;
	hipFunction_t fn_gqa_attn_          = nullptr;
	hipFunction_t fn_swiglu_            = nullptr;
	hipFunction_t fn_add_res_           = nullptr;
	hipFunction_t fn_zero_f32_          = nullptr;
	hipFunction_t fn_concat_2d_         = nullptr;
	hipFunction_t fn_conv1d_            = nullptr;
	hipFunction_t fn_deltanet_          = nullptr;
	hipFunction_t fn_pack_f16_          = nullptr;
	hipFunction_t fn_unpack_f16_        = nullptr;
	hipFunction_t fn_add_f16_           = nullptr;
	hipFunction_t fn_moe_router_        = nullptr;
	hipFunction_t fn_moe_gu_f32_        = nullptr;
	hipFunction_t fn_moe_gu_f16_        = nullptr;
	hipFunction_t fn_moe_gu_bf16_       = nullptr;
	hipFunction_t fn_moe_gu_q4_0_       = nullptr;
	hipFunction_t fn_moe_gu_q5_0_       = nullptr;
	hipFunction_t fn_moe_gu_q5_1_       = nullptr;
	hipFunction_t fn_moe_gu_q8_0_       = nullptr;
	hipFunction_t fn_moe_gu_q4_k_       = nullptr;
	hipFunction_t fn_moe_gu_q5_k_       = nullptr;
	hipFunction_t fn_moe_gu_q6_k_       = nullptr;
	hipFunction_t fn_moe_gu_iq4_nl_      = nullptr;
	hipFunction_t fn_moe_gu_mlx_q4_g32_  = nullptr;
	hipFunction_t fn_moe_gu_mlx_q4_g64_  = nullptr;
	hipFunction_t fn_moe_gu_mlx_q4_g128_ = nullptr;
	hipFunction_t fn_moe_gu_mlx_q8_g32_  = nullptr;
	hipFunction_t fn_moe_gu_mlx_q8_g64_  = nullptr;
	hipFunction_t fn_moe_gu_mlx_q8_g128_ = nullptr;
	hipFunction_t fn_moe_gu_generic_     = nullptr;
	hipFunction_t fn_moe_dn_f32_        = nullptr;
	hipFunction_t fn_moe_dn_f16_        = nullptr;
	hipFunction_t fn_moe_dn_bf16_       = nullptr;
	hipFunction_t fn_moe_dn_q4_0_       = nullptr;
	hipFunction_t fn_moe_dn_q5_0_       = nullptr;
	hipFunction_t fn_moe_dn_q5_1_       = nullptr;
	hipFunction_t fn_moe_dn_q8_0_       = nullptr;
	hipFunction_t fn_moe_dn_q4_k_       = nullptr;
	hipFunction_t fn_moe_dn_q5_k_       = nullptr;
	hipFunction_t fn_moe_dn_q6_k_       = nullptr;
	hipFunction_t fn_moe_dn_iq4_nl_      = nullptr;
	hipFunction_t fn_moe_dn_mlx_q4_g32_  = nullptr;
	hipFunction_t fn_moe_dn_mlx_q4_g64_  = nullptr;
	hipFunction_t fn_moe_dn_mlx_q4_g128_ = nullptr;
	hipFunction_t fn_moe_dn_mlx_q8_g32_  = nullptr;
	hipFunction_t fn_moe_dn_mlx_q8_g64_  = nullptr;
	hipFunction_t fn_moe_dn_mlx_q8_g128_ = nullptr;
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
	hipFunction_t fn_gqa_attn_sparse_   = nullptr;
	hipFunction_t fn_ple_gate_value_    = nullptr;
	hipFunction_t fn_ple_conv1d_        = nullptr;
	hipFunction_t fn_ple_add_res_       = nullptr;
	hipFunction_t fn_rope_batched_      = nullptr;
	hipFunction_t fn_kv_write_paged_    = nullptr;
	hipFunction_t fn_gqa_paged_         = nullptr;
	hipFunction_t fn_gqa_paged_splitk_  = nullptr;
	hipFunction_t fn_gqa_splitk_reduce_ = nullptr;
	hipFunction_t fn_conv1d_batched_    = nullptr;
	hipFunction_t fn_deltanet_batched_  = nullptr;

	/* Model metadata & layer / expert slice */
	const ModelStore    *active_store_ = nullptr;
	std::vector<uint8_t> upload_scratch_;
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
	bool        has_any_gate_          = false;
	bool        has_any_moe_           = false;
	bool        has_any_shexp_         = false;
	bool        has_any_qsa_           = false;
	bool        has_any_ple_           = false;
	bool        lm_head_aliased_       = false;
	bool        rec_history_enabled_   = false;
	uint32_t    rec_history_max_slots_ = 0u;

	/* Lazy host-mmap PLE table view */
	const uint8_t                    *ple_table_data_      = nullptr;
	GgmlType                          ple_table_type_      = GgmlType::Unknown;
	uint64_t                          ple_table_rows_      = 0u;
	size_t                            ple_table_row_bytes_ = 0u;
	float                             ple_table_scale_     = 1.0f;
	std::vector<std::vector<int32_t>> ple_token_history_slots_;

	/* VRAM weights & states */
	HipWeight                    token_embd_;
	HipWeight                    lm_head_;
	void                        *output_norm_w_ = nullptr;
	HipMhcWeights                hc_head_;
	std::vector<HipLayerWeights> layers_;
	std::vector<HipLayerState>   states_;
	HipMtpWeights                mtp_;
	HipLayerState                mtp_state_;

	/* Stage 2b.4 Paged KV pool, block tables, & Split-K FlashDecoding scratch */
	KvBlockPool           kv_pool_;
	bool                  has_paged_kv_        = false;
	KvCacheType           kv_type_k_           = KvCacheType::F16;
	KvCacheType           kv_type_v_           = KvCacheType::F16;
	size_t                k_row_bytes_         = 0u;
	size_t                v_row_bytes_         = 0u;
	void                 *block_table_buf_     = nullptr;
	std::vector<uint32_t> host_block_table_;
	bool                  block_table_pending_ = false;
	void                 *splitk_o_buf_        = nullptr;
	void                 *splitk_ml_buf_       = nullptr;
	uint32_t              splitk_max_items_    = 0u;

	/* Dynamic VRAM scratch buffers */
	uint32_t             scratch_tokens_    = 0u;
	size_t               logits_cap_        = 0u;
	size_t               wire_f16_cap_      = 0u;
	bool                 token_ids_pending_   = false;
	bool                 batch_meta_pending_  = false;
	uint32_t             batch_meta_cached_n_ = 0u;
	uint32_t             host_batch_slots_[kMaxBatchSlots]{};
	uint32_t             host_batch_positions_[kMaxBatchSlots]{};
	void                *batch_slots_buf_     = nullptr;
	void                *batch_positions_buf_ = nullptr;
	std::vector<int32_t> host_token_ids_;
	std::vector<float>   host_ple_emb_;
	std::vector<int32_t> host_moe_ids_;
	std::vector<float>   host_moe_weights_;

	void *token_ids_buf_       = nullptr;
	void *hidden_buf_          = nullptr;
	void *x_norm_buf_          = nullptr;
	void *proj_buf_            = nullptr;
	void *h_nextn_buf_         = nullptr;
	void *q_raw_buf_           = nullptr;
	void *q_buf_               = nullptr;
	void *gate_buf_            = nullptr;
	void *k_buf_               = nullptr;
	void *v_buf_               = nullptr;
	void *attn_out_buf_        = nullptr;
	void *lin_qkv_buf_         = nullptr;
	void *lin_qkv_conv_buf_    = nullptr;
	void *lin_z_buf_           = nullptr;
	void *lin_a_buf_           = nullptr;
	void *lin_b_buf_           = nullptr;
	void *lin_y_buf_           = nullptr;
	void *ffn_gate_buf_        = nullptr;
	void *ffn_up_buf_          = nullptr;
	void *moe_logits_buf_      = nullptr;
	void *moe_exp_ids_buf_     = nullptr;
	void *moe_exp_weights_buf_ = nullptr;
	void *moe_act_buf_         = nullptr;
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
	void *mtp_e_buf_           = nullptr;
	void *mtp_h_buf_           = nullptr;
	void *mtp_h_norm_buf_      = nullptr;
	void *mtp_eh_buf_          = nullptr;
	void *mtp_hidden_buf_      = nullptr;
	void *logits_buf_          = nullptr;
	void *wire_f16_buf_        = nullptr;
};

} /* anonymous namespace */

std::unique_ptr<ComputeBackend> create_hip_backend(const std::string &hip_lib_path,
						   const std::string &hsaco_path)
{
	auto backend = std::make_unique<HipBackend>();
	if (backend->init(hip_lib_path, hsaco_path) != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
