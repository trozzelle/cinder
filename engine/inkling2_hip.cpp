/*
 * Cinder engine: engine/inkling2_hip.cpp
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4) HIP 7 ComputeBackend for Inkling 2
 * (inkling2_loop) over dlopen(libamdhip64.dylib) + the precompiled r9700_ops.hsaco. It
 * reproduces the FP32 CPU oracle (engine/inkling2_cpu.cpp) visit for visit:
 *   - 48-visit looped schedule (prelude, shared-weight core x passes, coda); every visit owns an
 *     F16 KV cache (ring buffer on sliding layers) and a causal short-convolution history,
 *   - depth attention residuals over normalized block states, cross-pass message controllers,
 *   - relative-bias + sink attention (no RoPE) with Q / K / relative-state clipping,
 *   - sigmoid-routed MoE with per-expert scales and the softcapped SiTU activation,
 *   - softcapped output logits.
 * Architecture kernels live in engine/kernels/inkling2_ops.hip; every matrix product, the token
 * embedding and the expert GEMMs run through the format-dispatched HipQuantRegistry, so any
 * weight format with a HIP handler works unchanged (this file never inspects block layouts).
 *
 * Topology: the looped core and the depth residuals need the whole stack on one device, so only
 * single-GPU forward is offered; hidden / state transport and snapshots return -ENOTSUP like the
 * CPU reference. One in-order stream carries the whole forward: run_layer_range_* only queue work
 * and final_norm_and_lm_head synchronizes after copying the logits out.
 */

#include "backend.h"
#include "hip_quant_ops.h"
#include "inkling2_model.h"
#include "quant_format.h"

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
#include <mach-o/dyld.h>
#include <memory>
#include <string>
#include <unistd.h>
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

struct HipApi {
	void *dl = nullptr;

	hipError_t (*hipInit)(unsigned int) = nullptr;
	hipError_t (*hipGetDeviceCount)(int *) = nullptr;
	hipError_t (*hipSetDevice)(int) = nullptr;
	hipError_t (*hipDeviceGetName)(char *, int, int) = nullptr;
	const char *(*hipGetErrorName)(hipError_t) = nullptr;

	hipError_t (*hipMalloc)(void **, size_t) = nullptr;
	hipError_t (*hipFree)(void *) = nullptr;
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
			std::fprintf(stderr, "Inkling2HipBackend: missing HIP symbol '%s'\n", name);
		out = nullptr;
		return !required;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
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

/* An explicit path is used verbatim (never falls back to a different library). */
std::string resolve_hip_lib_path(const std::string &explicit_path)
{
	if (!explicit_path.empty())
		return explicit_path;
	if (const char *env = std::getenv("CINDER_HIP_LIB"); env && env[0] != '\0')
		return std::string(env);

	std::vector<std::string> candidates;
	const std::string exe_dir = executable_dir();
	if (!exe_dir.empty()) {
		candidates.emplace_back(exe_dir + "/../../lib/libamdhip64.dylib");
		candidates.emplace_back(exe_dir + "/../lib/libamdhip64.dylib");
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
		candidates.emplace_back(exe_dir + "/../../share/cinder/r9700_ops.hsaco");
		candidates.emplace_back(exe_dir + "/../share/cinder/r9700_ops.hsaco");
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

	float *attn_norm      = nullptr;
	float *q_inp_norm     = nullptr;
	float *k_inp_norm     = nullptr;
	float *v_inp_norm     = nullptr;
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
};

/* Byte layout of one slot's state arena: [conv histories of every visit][K | V of every visit]. */
struct HipVisitState {
	size_t   conv_off = 0u;
	size_t   k_off    = 0u;
	size_t   v_off    = 0u;
	uint32_t kv_rows  = 0u;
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
	uint16_t *k16 = nullptr;         /* [cap][Hkv hd]      chunk K (F16) */
	uint16_t *v16 = nullptr;         /* [cap][Hkv hd]      chunk V (F16) */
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
};

class Inkling2HipBackend final : public ComputeBackend {
public:
	Inkling2HipBackend() = default;

	~Inkling2HipBackend() override
	{
		if (api_.dl) {
			(void)bind_thread();
			if (stream_ && sync_ev_)
				(void)sync();
			/* Handlers release their device tables in reset(); those live in registry_pool_, which goes last. */
			quant_registry_.reset();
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

	int init(const std::string &hip_lib_path, const std::string &hsaco_path, const HipQuantOps *extra_ops,
		 void *extra_state)
	{
		extra_ops_   = extra_ops;
		extra_state_ = extra_state;
		std::string resolved = resolve_hip_lib_path(hip_lib_path);
		if (resolved.empty()) {
			std::fprintf(stderr,
				     "Inkling2HipBackend: could not locate libamdhip64.dylib "
				     "(pass --hip-lib or set CINDER_HIP_LIB)\n");
			return -ENODEV;
		}
		void *dl = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
		if (!dl) {
			std::fprintf(stderr, "Inkling2HipBackend: dlopen(%s) failed: %s\n",
				     resolved.c_str(), dlerror());
			return -ENODEV;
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
			return -ENODEV;
		}

		/* From here on the library stays loaded (see the destructor). */
		hipError_t hrc = api.hipInit(0u);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipInit(0) failed: %d (%s)\n",
				     hrc, err_name(api, hrc));
			return -ENODEV;
		}
		int count = 0;
		hrc = api.hipGetDeviceCount(&count);
		if (hrc != kHipSuccess || count < 1) {
			std::fprintf(stderr, "Inkling2HipBackend: hipGetDeviceCount failed: rc=%d count=%d\n",
				     hrc, count);
			return -ENODEV;
		}
		hrc = api.hipSetDevice(0);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipSetDevice(0) failed: %d (%s)\n",
				     hrc, err_name(api, hrc));
			return -EIO;
		}
		char name[128];
		std::memset(name, 0, sizeof(name));
		if (api.hipDeviceGetName(name, static_cast<int>(sizeof(name)), 0) == kHipSuccess &&
		    name[0] != '\0')
			device_name_ = name;
		else
			device_name_ = "AMD Radeon AI PRO R9700 (gfx1201)";
		api_ = api;

		hrc = api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking);
		if (hrc != kHipSuccess || !stream_) {
			std::fprintf(stderr, "Inkling2HipBackend: hipStreamCreateWithFlags failed: %d (%s)\n",
				     hrc, err_name(api_, hrc));
			stream_ = nullptr;
			return -EIO;
		}
		hrc = api_.hipEventCreateWithFlags(&sync_ev_, kHipEventDisableTiming);
		if (hrc != kHipSuccess || !sync_ev_) {
			std::fprintf(stderr, "Inkling2HipBackend: hipEventCreateWithFlags failed: %d (%s)\n",
				     hrc, err_name(api_, hrc));
			sync_ev_ = nullptr;
			return -EIO;
		}

		const std::string resolved_hsaco = resolve_hsaco_path(hsaco_path);
		if (resolved_hsaco.empty()) {
			std::fprintf(stderr,
				     "Inkling2HipBackend: could not locate r9700_ops.hsaco "
				     "(pass --hsaco or set CINDER_HSACO)\n");
			return -ENOENT;
		}
		std::vector<uint8_t> hsaco_bytes;
		if (!read_binary_file(resolved_hsaco, hsaco_bytes)) {
			std::fprintf(stderr, "Inkling2HipBackend: failed reading HSACO '%s'\n",
				     resolved_hsaco.c_str());
			return -ENOENT;
		}
		const bool is_elf = hsaco_bytes.size() >= 64u && hsaco_bytes[0] == 0x7Fu &&
				    hsaco_bytes[1] == 'E' && hsaco_bytes[2] == 'L' && hsaco_bytes[3] == 'F';
		const bool is_clang_bundle =
			hsaco_bytes.size() >= 64u &&
			std::memcmp(hsaco_bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		const bool is_ccob = hsaco_bytes.size() >= 24u && std::memcmp(hsaco_bytes.data(), "CCOB", 4u) == 0;
		if (!is_elf && !is_clang_bundle && !is_ccob) {
			std::fprintf(stderr,
				     "Inkling2HipBackend: invalid HSACO/offload-bundle header (%zu bytes) in '%s'\n",
				     hsaco_bytes.size(), resolved_hsaco.c_str());
			return -EINVAL;
		}
		hrc = api_.hipModuleLoadData(&module_, hsaco_bytes.data());
		if (hrc != kHipSuccess || !module_) {
			std::fprintf(stderr, "Inkling2HipBackend: hipModuleLoadData(%s) failed: %d (%s)\n",
				     resolved_hsaco.c_str(), hrc, err_name(api_, hrc));
			module_ = nullptr;
			return -EINVAL;
		}

		int rc = resolve_kernels();
		if (rc != 0)
			return rc;

		dummy_buf_ = alloc_zero(persist_pool_, 16u);
		if (!dummy_buf_)
			return -ENOMEM;
		return 0;
	}

	BackendKind kind() const override { return BackendKind::Hip; }
	std::string device_name() const override { return device_name_ + " (Inkling 2)"; }

	/* HIP has no Metal 4 MPP path: Auto, Scalar and Wmma are accepted, Mpp fails fast. */
	int set_matmul_path(MatmulPath path) override
	{
		if (path == MatmulPath::Mpp)
			return -ENOTSUP;
		matmul_path_ = path;
		return 0;
	}
	MatmulPath active_matmul_path() const override
	{
		return (matmul_path_ == MatmulPath::Auto) ? MatmulPath::Wmma : matmul_path_;
	}

	int bind_thread() override
	{
		if (!api_.dl || !api_.hipSetDevice)
			return -ENODEV;
		const hipError_t hrc = api_.hipSetDevice(0);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: bind_thread hipSetDevice(0) failed: %d (%s)\n",
				     hrc, err_name(api_, hrc));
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
		/* The looped core and depth residuals need the whole stack on one backend. */
		if (layer_start != 0u || layer_end != cfg.n_layers || !load_embed || !load_head ||
		    slice.experts_only || slice.load_mtp || slice.exp_start != 0u ||
		    (slice.exp_end != 0xFFFFFFFFu && slice.exp_end != cfg.n_experts))
			return -ENOTSUP;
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

		Inkling2Weights w;
		std::string     err;
		rc = resolve_inkling2_weights(store, cfg, w, &err);
		if (rc != 0) {
			std::fprintf(stderr, "Inkling2HipBackend: %s\n", err.c_str());
			return rc;
		}

		clear_state();
		clear_scratch();
		clear_model();
		cfg_        = cfg;
		schedule_   = inkling2_visit_schedule(cfg_);
		max_blocks_ = max_blocks;
		n_bank_     = n_bank;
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
		if (kv.max_seq_len == 0u || kv.max_slots == 0u || kv.max_slots > kMaxBatchSlots)
			return -EINVAL;
		if (kv.kv_type_k != KvCacheType::F16 || kv.kv_type_v != KvCacheType::F16)
			return -ENOTSUP;
		int rc = bind_thread();
		if (rc != 0)
			return rc;

		clear_state();
		const uint32_t kvd  = cfg_.n_kv_heads * cfg_.head_dim;
		const uint64_t hist = static_cast<uint64_t>(inkling2_conv_channels(cfg_)) *
				      (cfg_.inkling2.shortconv_kernel - 1u) * sizeof(float);
		uint64_t off = 0u;
		vstate_.assign(schedule_.size(), {});
		for (size_t v = 0u; v < schedule_.size(); v++) {
			vstate_[v].conv_off = static_cast<size_t>(off);
			off += align_up(hist, kScratchAlign);
		}
		conv_bytes_ = static_cast<size_t>(off);
		for (size_t v = 0u; v < schedule_.size(); v++) {
			HipVisitState &st = vstate_[v];
			st.kv_rows = cfg_.inkling2.is_swa(schedule_[v].layer)
					     ? std::min(cfg_.inkling2.sliding_window, kv.max_seq_len)
					     : kv.max_seq_len;
			const uint64_t kv_bytes = static_cast<uint64_t>(st.kv_rows) * kvd * sizeof(uint16_t);
			st.k_off = static_cast<size_t>(off);
			off += align_up(kv_bytes, kScratchAlign);
			st.v_off = static_cast<size_t>(off);
			off += align_up(kv_bytes, kScratchAlign);
			if (off > std::numeric_limits<size_t>::max() / 2u) {
				clear_state();
				return -EINVAL;
			}
		}
		slot_bytes_ = static_cast<size_t>(off);

		slots_.assign(kv.max_slots, nullptr);
		for (uint32_t s = 0u; s < kv.max_slots; s++) {
			slots_[s] = alloc_zero(state_pool_, slot_bytes_);
			if (!slots_[s]) {
				clear_state();
				return -ENOMEM;
			}
		}
		max_seq_len_ = kv.max_seq_len;
		return 0;
	}

	uint32_t max_slots() const override
	{
		return static_cast<uint32_t>(std::max<size_t>(1u, slots_.size()));
	}

	void reset_slot(uint32_t slot_id) override
	{
		if (slot_id >= slots_.size() || !slots_[slot_id] || conv_bytes_ == 0u)
			return;
		(void)bind_thread();
		(void)memset_async(slots_[slot_id], 0, conv_bytes_);
	}

	void reset_state() override
	{
		for (uint32_t s = 0u; s < slots_.size(); s++)
			reset_slot(s);
	}

	int snapshot_recurrent_state() override { return -ENOTSUP; }
	int rollback_recurrent_state() override { return -ENOTSUP; }

	int embed_tokens(const int32_t *token_ids, uint32_t n_tokens) override
	{
		if (!model_loaded_ || !token_ids || n_tokens == 0u)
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
		n_hidden_      = n_tokens;
		final_blocks_  = 0u;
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
		if (layer_start != 0u || layer_end != cfg_.n_layers)
			return -ENOTSUP;
		if (!model_loaded_ || slots_.empty() || slot_id >= slots_.size() || n_tokens == 0u ||
		    n_tokens > n_hidden_)
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		final_blocks_ = 0u;
		return run_stack(slot_id, pos, n_tokens, 0u);
	}

	int run_layer_range_batched(uint32_t layer_start,
				    uint32_t layer_end,
				    const BatchItem *items,
				    uint32_t n_items) override
	{
		if (n_items == 0u || layer_start == layer_end)
			return 0;
		if (layer_start != 0u || layer_end != cfg_.n_layers)
			return -ENOTSUP;
		int rc = validate_batch_items(items, n_items, max_slots(), max_seq_len_, true);
		if (rc != 0)
			return rc;
		if (!model_loaded_ || slots_.empty() || n_items > n_hidden_)
			return -EINVAL;
		final_blocks_ = 0u;
		/* One single-token pass per item over its own scratch row. */
		for (uint32_t i = 0u; i < n_items; i++) {
			rc = run_stack(items[i].slot_id, items[i].pos, 1u, i);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens, bool last_token_only, float *logits_out) override
	{
		if (!model_loaded_ || !logits_out || n_tokens == 0u || n_tokens > n_hidden_ ||
		    final_blocks_ == 0u)
			return -EINVAL;
		const uint32_t d     = cfg_.d_model;
		const uint32_t first = last_token_only ? n_tokens - 1u : 0u;
		const uint32_t n_out = last_token_only ? 1u : n_tokens;
		const uint32_t vocab = cfg_.vocab_size; /* unpadded rows only */

		/* Depth mix of the final residual stream with every block state, then the output norm. */
		int rc = k_mix(s_.blocks + static_cast<size_t>(first) * d, blk_stride(), final_blocks_,
			       s_.x + static_cast<size_t>(first) * d, output_res_query_, s_.f, 0u,
			       n_out, 1u, d, kMixNormEps);
		if (rc != 0)
			return rc;
		rc = k_rmsnorm(s_.f, output_norm_, s_.f, n_out, d, cfg_.rms_eps);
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

	/* Single-backend topology only: hidden / state transport is not offered. */
	int write_hidden_to_shared(cinder_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return -ENOTSUP;
	}
	int read_hidden_from_shared(cinder_metal_buf_t *, size_t, uint32_t, bool) override
	{
		return -ENOTSUP;
	}
	size_t layer_state_bytes(uint32_t, uint32_t) const override { return 0u; }
	int export_layer_state(uint32_t, uint32_t, uint32_t, cinder_metal_buf_t *, size_t) override
	{
		return -ENOTSUP;
	}
	int import_layer_state(uint32_t, uint32_t, uint32_t, cinder_metal_buf_t *, size_t) override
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
		stream_dirty_      = false;
		token_ids_pending_ = false;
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
		if (api.hipGetErrorName) {
			const char *s = api.hipGetErrorName(err);
			if (s)
				return s;
		}
		return "hipError";
	}

	/* Every device allocation belongs to exactly one pool so a failed phase frees all of it. */
	void *alloc_in(DevPool &pool, size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		void *ptr = nullptr;
		const hipError_t hrc = api_.hipMalloc(&ptr, bytes);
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
			(void)api_.hipFree(p);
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
		(void)api_.hipFree(ptr);
	}

	int memcpy_async(void *dst, const void *src, size_t bytes, int kind) const
	{
		if (bytes == 0u)
			return 0;
		const hipError_t hrc = api_.hipMemcpyAsync(dst, src, bytes, kind, stream_);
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
		const hipError_t hrc = api_.hipMemsetAsync(dst, value, bytes, stream_);
		if (hrc != kHipSuccess) {
			std::fprintf(stderr, "Inkling2HipBackend: hipMemsetAsync(bytes=%zu) failed: %d (%s)\n",
				     bytes, hrc, err_name(api_, hrc));
			return -EIO;
		}
		stream_dirty_ = true;
		return 0;
	}

	/* Allocate + copy + wait, so the host source can be released as soon as this returns. */
	int upload_raw(DevPool &pool, const void *data, size_t bytes, void *&out_ptr)
	{
		out_ptr = nullptr;
		if (!data || bytes == 0u)
			return -EINVAL;
		void *ptr = alloc_in(pool, bytes);
		if (!ptr)
			return -ENOMEM;
		int rc = memcpy_async(ptr, data, bytes, kHipMemcpyHostToDevice);
		if (rc == 0)
			rc = sync();
		else
			(void)sync();
		if (rc != 0)
			return rc;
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

	int get_kernel(const char *name, hipFunction_t &out)
	{
		const hipError_t hrc = api_.hipModuleGetFunction(&out, module_, name);
		if (hrc != kHipSuccess || !out) {
			std::fprintf(stderr, "Inkling2HipBackend: hipModuleGetFunction('%s') failed: %d (%s)\n",
				     name, hrc, err_name(api_, hrc));
			out = nullptr;
			return -EINVAL;
		}
		return 0;
	}

	static int get_kernel_thunk(void *ctx, const char *name, hipFunction_t &out)
	{
		return static_cast<Inkling2HipBackend *>(ctx)->get_kernel(name, out);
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
		dev_ops.ctx          = this;
		dev_ops.alloc_upload = &Inkling2HipBackend::alloc_upload_thunk;
		dev_ops.free_dev     = &Inkling2HipBackend::free_dev_thunk;
		if (quant_registry_.load_functions(this, &Inkling2HipBackend::get_kernel_thunk, &dev_ops) != 0)
			return -EINVAL;

		struct KernelSpec {
			const char *name;
			hipFunction_t Inkling2HipBackend::*slot;
		};
		static const KernelSpec kSpecs[] = {
			{"ink2_rmsnorm",        &Inkling2HipBackend::fn_rmsnorm_},
			{"ink2_mix",            &Inkling2HipBackend::fn_mix_},
			{"ink2_ctrl_concat",    &Inkling2HipBackend::fn_ctrl_concat_},
			{"ink2_ctrl_apply",     &Inkling2HipBackend::fn_ctrl_apply_},
			{"ink2_conv",           &Inkling2HipBackend::fn_conv_},
			{"ink2_qkrv_prep",      &Inkling2HipBackend::fn_qkrv_prep_},
			{"ink2_attention",      &Inkling2HipBackend::fn_attention_},
			{"ink2_kv_commit",      &Inkling2HipBackend::fn_kv_commit_},
			{"ink2_residual_merge", &Inkling2HipBackend::fn_residual_merge_},
			{"ink2_router",         &Inkling2HipBackend::fn_router_},
			{"ink2_softcap",        &Inkling2HipBackend::fn_softcap_},
		};
		for (const auto &spec : kSpecs) {
			if (get_kernel(spec.name, this->*(spec.slot)) != 0)
				return -EINVAL;
		}
		return 0;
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

	/* out[qi * out_qstride + t * d + i] = depth mix of block slots 0..nb-1 and rms(cur[t]). */
	int k_mix(const float *blocks, uint64_t stride, uint32_t nb, const float *cur,
		  const float *queries, float *out, uint64_t out_qstride, uint32_t n, uint32_t nq,
		  uint32_t d, float eps) const
	{
		if (n == 0u || nq == 0u)
			return 0;
		return launch(fn_mix_, n, nq, kNormBlock, blocks, stride, nb, cur, queries, out,
			      out_qstride, n, nq, d, eps);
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

	/* All experts of a [K, R, E] stack (a single local slice [0, E)). */
	int upload_experts(const TensorView &tv, HipExpertWeight &out)
	{
		if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u || tv.dims[2] == 0u ||
		    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
		    tv.dims[2] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		const WeightBundle wb = weight_bundle_from_tensor_view(tv);
		if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
			return -EINVAL;
		int rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
							 static_cast<uint32_t>(tv.dims[1]), true);
		if (rc != 0)
			return rc;

		const uint32_t n_exp = static_cast<uint32_t>(tv.dims[2]);
		uint64_t exp_strides[kMaxWeightPlanes]{};
		size_t   slice_offs[kMaxWeightPlanes]{};
		size_t   slice_bytes[kMaxWeightPlanes]{};
		for (uint32_t p = 0u; p < wb.n_planes; p++) {
			if (!wb.planes[p].data ||
			    weight_plane_expert_slice_span(wb.planes[p], tv.dims[1], 0u, n_exp, exp_strides[p],
							   slice_offs[p], slice_bytes[p]) != 0 ||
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
		tmp.n_local        = n_exp;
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
		if (rc == 0)
			rc = upload_experts(src.gate_up_exps, dst.gate_up);
		if (rc == 0)
			rc = upload_experts(src.down_exps, dst.down);
		if (src.has_loop) {
			for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
				mat(src.ctrl_down[c], dst.ctrl_down[c]);
				mat(src.ctrl_gain[c], dst.ctrl_gain[c]);
				mat(src.ctrl_forget[c], dst.ctrl_forget[c]);
			}
			vec(src.msg_query, dst.msg_query);
		}
		vec(src.attn_norm, dst.attn_norm);
		vec(src.q_inp_norm, dst.q_inp_norm);
		vec(src.k_inp_norm, dst.k_inp_norm);
		vec(src.v_inp_norm, dst.v_inp_norm);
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
		vec(src.gate_up_scale, dst.gate_up_scale);
		vec(src.down_scale, dst.down_scale);
		return rc;
	}

	int upload_model(const Inkling2Weights &w)
	{
		int rc = upload_matrix(w.token_embd, token_embd_);
		if (rc == 0)
			rc = upload_matrix(w.lm_head, lm_head_);
		if (rc == 0)
			rc = upload_vec(w.token_embd_norm, token_embd_norm_);
		if (rc == 0)
			rc = upload_vec(w.output_norm, output_norm_);
		if (rc == 0)
			rc = upload_vec(w.output_res_query, output_res_query_);
		if (rc != 0)
			return rc;
		lm_head_.R = cfg_.vocab_size; /* the padded vocabulary rows never produce logits */

		layers_.assign(w.layers.size(), HipInkLayer{});
		for (size_t l = 0u; l < w.layers.size(); l++) {
			rc = upload_layer(w.layers[l], layers_[l]);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	void clear_model()
	{
		model_loaded_ = false;
		free_pool(weight_pool_);
		token_embd_ = HipWeight{};
		lm_head_    = HipWeight{};
		token_embd_norm_  = nullptr;
		output_norm_      = nullptr;
		output_res_query_ = nullptr;
		layers_.clear();
		schedule_.clear();
		max_blocks_ = 0u;
		n_bank_     = 0u;
	}

	/* ------------------------------------------------------------------ */
	/* Per-slot state and scratch                                         */
	/* ------------------------------------------------------------------ */

	void clear_state()
	{
		free_pool(state_pool_);
		slots_.clear();
		vstate_.clear();
		slot_bytes_  = 0u;
		conv_bytes_  = 0u;
		max_seq_len_ = 0u;
	}

	void clear_scratch()
	{
		free_pool(scratch_pool_);
		s_ = HipScratch{};
		n_hidden_     = 0u;
		final_blocks_ = 0u;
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

		const uint64_t cap  = want;
		const uint64_t d    = cfg_.d_model;
		const uint64_t H    = cfg_.n_heads;
		const uint64_t Hkv  = cfg_.n_kv_heads;
		const uint64_t qd   = H * cfg_.head_dim;
		const uint64_t kvd  = Hkv * cfg_.head_dim;
		const uint64_t K    = cfg_.inkling2.shortconv_kernel;
		const uint64_t topk = cfg_.n_experts_used;
		const uint64_t bank = std::max<uint32_t>(1u, n_bank_);

		uint64_t total = 0u;
		auto place = [&](uint64_t bytes) {
			const uint64_t off = total;
			total += align_up(bytes, kScratchAlign);
			return off;
		};
		const uint64_t o_x        = place(cap * d * 4u);
		const uint64_t o_prelude  = place(cap * d * 4u);
		const uint64_t o_blocks   = place(static_cast<uint64_t>(max_blocks_) * cap * d * 4u);
		const uint64_t o_bank     = place(bank * cap * d * 4u);
		const uint64_t o_bank_out = place(cap * d * 4u);
		const uint64_t o_msgs     = place(4u * cap * d * 4u);
		const uint64_t o_mix      = place(3u * cap * d * 4u);
		const uint64_t o_in       = place(3u * cap * d * 4u);
		const uint64_t o_ctrl_g   = place(cap * 2u * d * 4u);
		const uint64_t o_ctrl_low = place(cap * cfg_.inkling2.loop_gate_rank * 4u);
		const uint64_t o_cgain    = place(cap * d * 4u);
		const uint64_t o_cforget  = place(cap * d * 4u);
		const uint64_t o_q        = place(cap * qd * 4u);
		const uint64_t o_k        = place(cap * kvd * 4u);
		const uint64_t o_v        = place(cap * kvd * 4u);
		const uint64_t o_kc       = place(cap * kvd * 4u);
		const uint64_t o_vc       = place(cap * kvd * 4u);
		const uint64_t o_rel      = place(cap * H * cfg_.inkling2.rel_dim * 4u);
		const uint64_t o_sink     = place(cap * H * 4u);
		const uint64_t o_gate     = place(cap * qd * 4u);
		const uint64_t o_dyn_k    = place(cap * K * Hkv * 4u);
		const uint64_t o_dyn_v    = place(cap * K * Hkv * 4u);
		const uint64_t o_k16      = place(cap * kvd * 2u);
		const uint64_t o_v16      = place(cap * kvd * 2u);
		const uint64_t o_att      = place(cap * qd * 4u);
		const uint64_t o_o        = place(cap * d * 4u);
		const uint64_t o_o2       = place(cap * d * 4u);
		const uint64_t o_f        = place(cap * d * 4u);
		const uint64_t o_logits   = place(cap * cfg_.n_experts * 4u);
		const uint64_t o_ids      = place(cap * topk * 4u);
		const uint64_t o_wts      = place(cap * topk * 4u);
		const uint64_t o_act      = place(cap * topk * cfg_.d_ff_expert * 4u);
		const uint64_t o_moe_out  = place(cap * d * 4u);
		const uint64_t o_moe_out2 = place(cap * d * 4u);
		const uint64_t o_emb      = place(cap * d * 4u);
		const uint64_t o_tok      = place(cap * 4u);

		if (total > std::numeric_limits<size_t>::max())
			return -ENOMEM;
		void *base = alloc_zero(scratch_pool_, static_cast<size_t>(total));
		if (!base) {
			clear_scratch();
			return -ENOMEM;
		}
		auto at = [&](uint64_t off) { return static_cast<uint8_t *>(base) + off; };
		HipScratch s;
		s.cap = want;
		s.base = base;
		s.x           = reinterpret_cast<float *>(at(o_x));
		s.prelude_x   = reinterpret_cast<float *>(at(o_prelude));
		s.blocks      = reinterpret_cast<float *>(at(o_blocks));
		s.bank        = reinterpret_cast<float *>(at(o_bank));
		s.bank_out    = reinterpret_cast<float *>(at(o_bank_out));
		s.msgs        = reinterpret_cast<float *>(at(o_msgs));
		s.mix         = reinterpret_cast<float *>(at(o_mix));
		s.in          = reinterpret_cast<float *>(at(o_in));
		s.ctrl_g      = reinterpret_cast<float *>(at(o_ctrl_g));
		s.ctrl_low    = reinterpret_cast<float *>(at(o_ctrl_low));
		s.ctrl_gain   = reinterpret_cast<float *>(at(o_cgain));
		s.ctrl_forget = reinterpret_cast<float *>(at(o_cforget));
		s.q           = reinterpret_cast<float *>(at(o_q));
		s.k           = reinterpret_cast<float *>(at(o_k));
		s.v           = reinterpret_cast<float *>(at(o_v));
		s.kc          = reinterpret_cast<float *>(at(o_kc));
		s.vc          = reinterpret_cast<float *>(at(o_vc));
		s.rel         = reinterpret_cast<float *>(at(o_rel));
		s.sink        = reinterpret_cast<float *>(at(o_sink));
		s.gate        = reinterpret_cast<float *>(at(o_gate));
		s.dyn_k       = reinterpret_cast<float *>(at(o_dyn_k));
		s.dyn_v       = reinterpret_cast<float *>(at(o_dyn_v));
		s.k16         = reinterpret_cast<uint16_t *>(at(o_k16));
		s.v16         = reinterpret_cast<uint16_t *>(at(o_v16));
		s.att         = reinterpret_cast<float *>(at(o_att));
		s.o           = reinterpret_cast<float *>(at(o_o));
		s.o2          = reinterpret_cast<float *>(at(o_o2));
		s.f           = reinterpret_cast<float *>(at(o_f));
		s.router_logits = reinterpret_cast<float *>(at(o_logits));
		s.ids         = reinterpret_cast<int32_t *>(at(o_ids));
		s.wts         = reinterpret_cast<float *>(at(o_wts));
		s.moe_act     = reinterpret_cast<float *>(at(o_act));
		s.moe_out     = reinterpret_cast<float *>(at(o_moe_out));
		s.moe_out2    = reinterpret_cast<float *>(at(o_moe_out2));
		s.emb         = reinterpret_cast<float *>(at(o_emb));
		s.token_ids   = reinterpret_cast<int32_t *>(at(o_tok));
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
	/* Forward                                                            */
	/* ------------------------------------------------------------------ */

	/*
	 * One token chunk of one slot flowing through the visit schedule, addressing scratch rows
	 * [t0, t0 + n). Mirrors Inkling2CpuBackend::run_stack: the prelude, then loop_passes x core
	 * (every pass after the first restarts from the prelude stream and reads the previous pass
	 * through message controllers), then the coda.
	 */
	int run_stack(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0)
	{
		const Inkling2Params &ik = cfg_.inkling2;
		const size_t row  = static_cast<size_t>(t0) * cfg_.d_model;
		const size_t span = static_cast<size_t>(n) * cfg_.d_model * sizeof(float);
		uint32_t nb = 0u; /* block states in use */
		size_t   v  = 0u;
		int      rc = 0;

		for (; v < schedule_.size() && !schedule_[v].core; v++) {
			rc = run_visit(slot, pos, n, t0, v, nb, false);
			if (rc != 0)
				return rc;
		}

		const uint32_t nb_prelude = nb;
		rc = memcpy_async(s_.prelude_x + row, s_.x + row, span, kHipMemcpyDeviceToDevice);
		if (rc != 0)
			return rc;
		for (uint32_t pass = 0u; pass < ik.loop_passes; pass++) {
			if (pass > 0u) {
				/* bank = blocks pushed by the previous pass after its first one; bank_out = stream. */
				const uint32_t nbank = nb - nb_prelude - 1u;
				for (uint32_t b = 0u; b < nbank; b++) {
					rc = memcpy_async(s_.bank + (static_cast<size_t>(b) * s_.cap) * cfg_.d_model + row,
							  s_.blocks + (static_cast<size_t>(nb_prelude + 1u + b) * s_.cap) *
									      cfg_.d_model + row,
							  span, kHipMemcpyDeviceToDevice);
					if (rc != 0)
						return rc;
				}
				rc = memcpy_async(s_.bank_out + row, s_.x + row, span, kHipMemcpyDeviceToDevice);
				if (rc == 0)
					rc = memcpy_async(s_.x + row, s_.prelude_x + row, span, kHipMemcpyDeviceToDevice);
				if (rc != 0)
					return rc;
				nb = nb_prelude;
			}
			for (uint32_t l = ik.loop_start; l < ik.loop_end; l++, v++) {
				if (pass > 0u) {
					rc = k_mix(s_.bank + row, blk_stride(), n_bank_, s_.bank_out + row,
						   layers_[l].msg_query, s_.msgs + row, blk_stride(), n,
						   kInkling2CtrlCount, cfg_.d_model, kMixNormEps);
					if (rc != 0)
						return rc;
				}
				rc = run_visit(slot, pos, n, t0, v, nb, pass > 0u);
				if (rc != 0)
					return rc;
			}
		}
		for (; v < schedule_.size(); v++) {
			rc = run_visit(slot, pos, n, t0, v, nb, false);
			if (rc != 0)
				return rc;
		}
		final_blocks_ = nb;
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

	int run_visit(uint32_t slot, uint32_t pos, uint32_t n, uint32_t t0, size_t visit, uint32_t &nb,
		      bool msgs)
	{
		const Inkling2Params &ik   = cfg_.inkling2;
		const uint32_t        layer = schedule_[visit].layer;
		const HipInkLayer    &lw    = layers_[layer];
		const HipVisitState  &vs    = vstate_[visit];
		uint8_t *arena = static_cast<uint8_t *>(slots_[slot]);

		const uint32_t d    = cfg_.d_model;
		const uint32_t H    = cfg_.n_heads;
		const uint32_t Hkv  = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t qd   = H * hd;
		const uint32_t kvd  = Hkv * hd;
		const uint32_t R    = ik.rel_dim;
		const uint32_t K    = ik.shortconv_kernel;
		const uint32_t P    = K - 1u;
		const uint32_t E    = cfg_.n_experts;
		const uint32_t topk = cfg_.n_experts_used;
		const uint32_t ff   = cfg_.d_ff_expert;
		const size_t   cap  = s_.cap;
		const size_t   dsz  = d;

		/* Row t0 of a [comp][cap][width] scratch buffer. */
		auto rowp = [&](float *base, size_t comp, size_t width) {
			return base + (comp * cap + t0) * width;
		};
		float *x     = rowp(s_.x, 0u, dsz);
		float *hist  = reinterpret_cast<float *>(arena + vs.conv_off);
		uint16_t *kcache = reinterpret_cast<uint16_t *>(arena + vs.k_off);
		uint16_t *vcache = reinterpret_cast<uint16_t *>(arena + vs.v_off);
		int rc = 0;

		/* Attention inputs: one depth mix (sliding) or one each for Q, K, V (full). */
		const uint32_t nq = lw.attn_res_nq;
		const float *src[3] = {x, x, x};
		if (nq > 0u) {
			float *mixed = rowp(s_.mix, 0u, dsz);
			rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.attn_res_query, mixed,
				   blk_stride(), n, nq, d, kMixNormEps);
			if (rc != 0)
				return rc;
			for (uint32_t j = 0u; j < 3u; j++)
				src[j] = mixed + (lw.swa ? 0u : j) * cap * dsz;
		}
		const float *norm_w[3] = {lw.swa ? lw.attn_norm : lw.q_inp_norm,
					  lw.swa ? lw.attn_norm : lw.k_inp_norm,
					  lw.swa ? lw.attn_norm : lw.v_inp_norm};
		float *in[3] = {rowp(s_.in, 0u, dsz), rowp(s_.in, 1u, dsz), rowp(s_.in, 2u, dsz)};
		const float *qin = in[0];
		const float *kin = in[0];
		const float *vin = in[0];
		if (msgs) {
			for (uint32_t j = 0u; j < 3u; j++) {
				rc = control(src[j], rowp(s_.msgs, j, dsz), lw, j, n, in[j]);
				if (rc == 0)
					rc = k_rmsnorm(in[j], norm_w[j], in[j], n, d, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			kin = in[1];
			vin = in[2];
		} else if (lw.swa) {
			rc = k_rmsnorm(src[0], norm_w[0], in[0], n, d, cfg_.rms_eps);
			if (rc != 0)
				return rc;
		} else {
			for (uint32_t j = 0u; j < 3u; j++) {
				rc = k_rmsnorm(src[j], norm_w[j], in[j], n, d, cfg_.rms_eps);
				if (rc != 0)
					return rc;
			}
			kin = in[1];
			vin = in[2];
		}

		float *q    = rowp(s_.q, 0u, qd);
		float *k    = rowp(s_.k, 0u, kvd);
		float *val  = rowp(s_.v, 0u, kvd);
		float *rel  = rowp(s_.rel, 0u, static_cast<size_t>(H) * R);
		float *sink = rowp(s_.sink, 0u, H);
		float *gate = rowp(s_.gate, 0u, qd);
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

		/* Q / relative-state clip + log-length scale, K clip, V RMSNorm -> F16 chunk K / V. */
		uint16_t *k16 = s_.k16 + static_cast<size_t>(t0) * kvd;
		uint16_t *v16 = s_.v16 + static_cast<size_t>(t0) * kvd;
		rc = launch(fn_qkrv_prep_, grid_for(2u * H + 2u * Hkv, 4u), n, kAttnBlock,
			    q, rel, static_cast<const float *>(kc), static_cast<const float *>(vc),
			    static_cast<const float *>(lw.q_clip), static_cast<const float *>(lw.rel_clip),
			    k16, v16, H, Hkv, hd, R, pos, static_cast<uint32_t>(lw.swa ? 0u : 1u),
			    ik.log_scale_floor, ik.log_scale_alpha, ik.qk_clip, ik.rel_clip, cfg_.rms_eps);
		if (rc != 0)
			return rc;

		/* Attention over the visit cache (earlier chunks) and this chunk, then commit the chunk. */
		float *att = rowp(s_.att, 0u, qd);
		rc = launch(fn_attention_, n, H, kAttnBlock,
			    static_cast<const float *>(q), static_cast<const float *>(rel),
			    static_cast<const float *>(sink), static_cast<const float *>(gate),
			    static_cast<const uint16_t *>(k16), static_cast<const uint16_t *>(v16),
			    static_cast<const uint16_t *>(kcache), static_cast<const uint16_t *>(vcache),
			    static_cast<const float *>(lw.rel_bias), att, H, Hkv, hd, R, pos,
			    lw.swa ? ik.sliding_window : 0u, vs.kv_rows, lw.rel_extent);
		if (rc != 0)
			return rc;
		const uint32_t commit_first = (n > vs.kv_rows) ? (n - vs.kv_rows) : 0u;
		rc = launch(fn_kv_commit_,
			    grid_for(static_cast<uint64_t>(n - commit_first) * kvd, kEltBlock), 1u, kEltBlock,
			    static_cast<const uint16_t *>(k16), static_cast<const uint16_t *>(v16), kcache,
			    vcache, n, kvd, pos, vs.kv_rows);
		if (rc != 0)
			return rc;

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
			float *slot_row = s_.blocks + (static_cast<size_t>(nb) * cap + t0) * dsz;
			rc = k_rmsnorm(x, nullptr, slot_row, n, d, kMixNormEps);
			if (rc != 0)
				return rc;
			nb++;
		}
		rc = k_residual_merge(x, o2, n * d, opens ? 1u : 0u);
		if (rc != 0)
			return rc;

		/* MoE branch. */
		float *f = rowp(s_.f, 0u, dsz);
		rc = k_mix(rowp(s_.blocks, 0u, dsz), blk_stride(), nb, x, lw.ffn_res_query, f, 0u, n, 1u, d,
			   kMixNormEps);
		if (rc == 0 && msgs)
			rc = control(f, rowp(s_.msgs, kInkling2CtrlFfn, dsz), lw, kInkling2CtrlFfn, n, f);
		if (rc == 0)
			rc = k_rmsnorm(f, lw.ffn_norm, f, n, d, cfg_.rms_eps);
		if (rc != 0)
			return rc;

		float   *logits  = rowp(s_.router_logits, 0u, E);
		int32_t *ids     = s_.ids + static_cast<size_t>(t0) * topk;
		float   *wts     = s_.wts + static_cast<size_t>(t0) * topk;
		float   *act     = s_.moe_act + static_cast<size_t>(t0) * topk * ff;
		float   *moe_out = rowp(s_.moe_out, 0u, dsz);
		rc = mm(f, n, lw.router, logits);
		if (rc == 0)
			rc = launch(fn_router_, n, 1u, kAttnBlock, static_cast<const float *>(logits),
				    static_cast<const float *>(lw.router_bias),
				    static_cast<const float *>(lw.down_scale), ids, wts, E, topk,
				    static_cast<uint32_t>(cfg_.expert_weights_norm ? 1u : 0u),
				    cfg_.expert_weights_scale);
		if (rc == 0)
			rc = quant_registry_.launch_moe_gate_up_situ(quant_launch_ctx(), f, lw.gate_up, ids,
								     lw.gate_up_scale, act, n, d, ff, topk, 0u,
								     E, ik.situ_beta, ik.situ_linear_beta);
		if (rc == 0)
			rc = quant_registry_.launch_moe_down(quant_launch_ctx(), act, lw.down, ids, wts,
							     moe_out, n, d, ff, topk, 0u, E);
		float *moe_out2 = rowp(s_.moe_out2, 0u, dsz);
		if (rc == 0)
			rc = k_conv(moe_out, lw.ffn_post_conv, nullptr,
				    hist + (2u * static_cast<size_t>(kvd) + d) * P, moe_out2, n, d, K, 0u);
		if (rc == 0)
			rc = k_residual_merge(x, moe_out2, n * d, 0u);
		return rc;
	}

	/* ------------------------------------------------------------------ */
	/* State                                                              */
	/* ------------------------------------------------------------------ */

	HipApi        api_{};
	std::string   device_name_;
	hipModule_t   module_   = nullptr;
	hipStream_t   stream_   = nullptr;
	hipEvent_t    sync_ev_  = nullptr;
	mutable bool  stream_dirty_ = false;
	bool          token_ids_pending_ = false;

	HipQuantRegistry quant_registry_;
	const HipQuantOps *extra_ops_   = nullptr; /* optional additional handler, registered before the kernels load */
	void              *extra_state_ = nullptr;
	MatmulPath       matmul_path_ = MatmulPath::Auto;

	hipFunction_t fn_rmsnorm_        = nullptr;
	hipFunction_t fn_mix_            = nullptr;
	hipFunction_t fn_ctrl_concat_    = nullptr;
	hipFunction_t fn_ctrl_apply_     = nullptr;
	hipFunction_t fn_conv_           = nullptr;
	hipFunction_t fn_qkrv_prep_      = nullptr;
	hipFunction_t fn_attention_      = nullptr;
	hipFunction_t fn_kv_commit_      = nullptr;
	hipFunction_t fn_residual_merge_ = nullptr;
	hipFunction_t fn_router_         = nullptr;
	hipFunction_t fn_softcap_        = nullptr;

	DevPool persist_pool_;
	DevPool weight_pool_;
	DevPool state_pool_;
	DevPool scratch_pool_;
	DevPool logits_pool_;
	DevPool registry_pool_; /* handler-owned device tables (ADR 0002 section 7), outside the weight teardown */
	void   *dummy_buf_ = nullptr;

	bool                       model_loaded_ = false;
	ModelConfig                cfg_;
	std::vector<Inkling2Visit> schedule_;
	uint32_t                   max_blocks_ = 0u; /* block-state slots per token */
	uint32_t                   n_bank_     = 0u; /* previous-pass blocks read by the controllers */

	HipWeight               token_embd_;
	HipWeight               lm_head_;
	float                  *token_embd_norm_  = nullptr;
	float                  *output_norm_      = nullptr;
	float                  *output_res_query_ = nullptr;
	std::vector<HipInkLayer> layers_;

	std::vector<void *>        slots_;      /* one state arena per slot */
	std::vector<HipVisitState> vstate_;
	size_t                     slot_bytes_  = 0u;
	size_t                     conv_bytes_  = 0u;
	uint32_t                   max_seq_len_ = 0u;

	HipScratch s_;
	uint32_t   n_hidden_     = 0u;
	uint32_t   final_blocks_ = 0u;
	float     *logits_buf_   = nullptr;
	size_t     logits_bytes_ = 0u;
	std::vector<int32_t> host_token_ids_;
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

} /* namespace cinder */
