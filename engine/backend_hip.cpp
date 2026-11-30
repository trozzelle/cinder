/*
 * Cinder Stage 2b.1: engine/backend_hip.cpp
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4) HIP 7 ComputeBackend implementation
 * via dlopen(libamdhip64.dylib) + precompiled r9700_ops.hsaco, matching the
 * exact numerical and binary layout contract of CpuRefBackend and MetalBackend:
 *   - Llama, Qwen2, Qwen3 (full GQA attention)
 *   - Qwen3.5 / Qwen3.6 (hybrid Gated DeltaNet linear + gated full attention)
 *   - GGML types: F32, F16, BF16, Q8_0, Q4_K, Q6_K
 *   - Async-only libhrx execution (hipStreamNonBlocking + hipEventDisableTiming)
 *   - Zero-copy Stage 2a shared arena reads/writes directly against r9700_gpuva
 */

#include "backend.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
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

std::string resolve_hip_lib_path(const std::string &explicit_path)
{
	std::vector<std::string> candidates;
	if (!explicit_path.empty())
		candidates.push_back(explicit_path);
	if (const char *env = std::getenv("CINDER_HIP_LIB"); env && env[0] != '\0')
		candidates.emplace_back(env);

	candidates.emplace_back("./build/hip/libamdhip64.dylib");
	candidates.emplace_back("../build/hip/libamdhip64.dylib");
	candidates.emplace_back("third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib");
	candidates.emplace_back("../third_party/hrx-system/build-cinder/libhrx/src/binding/hip/libamdhip64.dylib");

	for (const auto &p : candidates) {
		if (access(p.c_str(), R_OK) == 0)
			return p;
	}
	if (!explicit_path.empty())
		return explicit_path;
	if (const char *env = std::getenv("CINDER_HIP_LIB"); env && env[0] != '\0')
		return std::string(env);
	return {};
}

std::string resolve_hsaco_path(const std::string &explicit_path)
{
	std::vector<std::string> candidates;
	if (!explicit_path.empty())
		candidates.push_back(explicit_path);
	if (const char *env = std::getenv("CINDER_HSACO"); env && env[0] != '\0')
		candidates.emplace_back(env);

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
	std::ifstream ifs(path, std::ios::in | std::ios::binary | std::ios::ate);
	if (!ifs.is_open())
		return false;
	const std::streamoff sz = ifs.tellg();
	if (sz <= 0)
		return false;
	out.resize(static_cast<size_t>(sz));
	ifs.seekg(0, std::ios::beg);
	return static_cast<bool>(ifs.read(reinterpret_cast<char *>(out.data()), sz));
}

/*
 * Process-wide HIP library cache. Keeps libamdhip64.dylib loaded once
 * initialized so multiple HipBackend instances or repeated test runs in a
 * single process never race dlclose() against libhrx/libmlg_drm teardown.
 * Per-backend VRAM buffers, HSACO module, stream, and event are all explicitly
 * released in ~HipBackend() for 0.0 MiB DART leak.
 */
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
		dlclose(dl);
		return nullptr;
	}

	hrc = api.hipSetDevice(0);
	if (hrc != kHipSuccess) {
		std::fprintf(stderr, "HipBackend: hipSetDevice(0) failed: %d (%s)\n",
			     hrc, hip_err_str(&api, hrc));
		dlclose(dl);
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

/* -------------------------------------------------------------------------- */
/* CPU dequant helpers for 1D norm / bias / conv1d weight upload              */
/* -------------------------------------------------------------------------- */

inline uint16_t read_u16_le(const uint8_t *p)
{
	return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
				     (static_cast<uint16_t>(p[1]) << 8));
}

inline float f16_to_f32(uint16_t h)
{
	uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
	uint32_t exp  = (h >> 10) & 0x1Fu;
	uint32_t mant = h & 0x3FFu;
	uint32_t bits = 0u;

	if (exp == 0u) {
		if (mant == 0u) {
			bits = sign;
		} else {
			int32_t e = 1;
			while ((mant & 0x400u) == 0u) {
				mant <<= 1;
				e--;
			}
			mant &= 0x3FFu;
			bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
		}
	} else if (exp == 31u) {
		bits = sign | 0x7F800000u | (mant << 13);
	} else {
		bits = sign | ((exp + 112u) << 23) | (mant << 13);
	}

	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline float bf16_to_f32(uint16_t b)
{
	uint32_t bits = static_cast<uint32_t>(b) << 16;
	float out = 0.0f;
	std::memcpy(&out, &bits, sizeof(out));
	return out;
}

inline void get_scale_min_k4_cpu(int j, const uint8_t *q, uint8_t &d, uint8_t &m)
{
	if (j < 4) {
		d = static_cast<uint8_t>(q[j] & 63u);
		m = static_cast<uint8_t>(q[j + 4] & 63u);
	} else {
		d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
		m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
	}
}

void dequantize_row_cpu(GgmlType type, const uint8_t *row_ptr, uint64_t ne0, float *out)
{
	switch (type) {
	case GgmlType::F32:
		std::memcpy(out, row_ptr, static_cast<size_t>(ne0) * sizeof(float));
		return;
	case GgmlType::F16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = f16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;
	case GgmlType::BF16:
		for (uint64_t i = 0; i < ne0; i++)
			out[i] = bf16_to_f32(read_u16_le(row_ptr + i * 2u));
		return;
	case GgmlType::Q8_0: {
		const uint64_t nb = ne0 / 32u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 34u;
			const float d = f16_to_f32(read_u16_le(blk));
			const auto *qs = reinterpret_cast<const int8_t *>(blk + 2u);
			float *dst = out + b * 32u;
			for (int i = 0; i < 32; i++)
				dst[i] = d * static_cast<float>(qs[i]);
		}
		return;
	}
	case GgmlType::Q4_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 144u;
			const float d    = f16_to_f32(read_u16_le(blk));
			const float dmin = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qs     = blk + 16u;
			float *dst = out + b * 256u;
			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4_cpu(2 * j,     scales, sc0, m0);
				get_scale_min_k4_cpu(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++)
					y[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - min1;
				for (int l = 0; l < 32; l++)
					y[32 + l] = d2 * static_cast<float>(q[l] >> 4) - min2;
			}
		}
		return;
	}
	case GgmlType::Q5_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk    = row_ptr + b * 176u;
			const float d         = f16_to_f32(read_u16_le(blk));
			const float dmin      = f16_to_f32(read_u16_le(blk + 2u));
			const uint8_t *scales = blk + 4u;
			const uint8_t *qh     = blk + 16u;
			const uint8_t *qs     = blk + 48u;
			float *dst = out + b * 256u;
			uint8_t u1 = 1u, u2 = 2u;
			for (int j = 0; j < 4; j++) {
				uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
				get_scale_min_k4_cpu(2 * j,     scales, sc0, m0);
				get_scale_min_k4_cpu(2 * j + 1, scales, sc1, m1);
				const float d1   = d * static_cast<float>(sc0);
				const float min1 = dmin * static_cast<float>(m0);
				const float d2   = d * static_cast<float>(sc1);
				const float min2 = dmin * static_cast<float>(m1);
				const uint8_t *q = qs + j * 32;
				float *y = dst + j * 64;
				for (int l = 0; l < 32; l++)
					y[l] = d1 * static_cast<float>((q[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u)) - min1;
				for (int l = 0; l < 32; l++)
					y[32 + l] = d2 * static_cast<float>((q[l] >> 4) + ((qh[l] & u2) ? 16u : 0u)) - min2;
				u1 <<= 2;
				u2 <<= 2;
			}
		}
		return;
	}
	case GgmlType::Q6_K: {
		const uint64_t nb = ne0 / 256u;
		for (uint64_t b = 0; b < nb; b++) {
			const uint8_t *blk = row_ptr + b * 210u;
			const uint8_t *ql = blk;
			const uint8_t *qh = blk + 128u;
			const auto *sc = reinterpret_cast<const int8_t *>(blk + 192u);
			const float d = f16_to_f32(read_u16_le(blk + 208u));
			float *dst = out + b * 256u;
			for (int n = 0; n < 2; n++) {
				const uint8_t *qlp = ql + n * 64;
				const uint8_t *qhp = qh + n * 32;
				const int8_t  *scp = sc + n * 8;
				float *y = dst + n * 128;
				for (int l = 0; l < 32; l++) {
					const int is = l / 16;
					const int q1 = static_cast<int>((qlp[l + 0] & 0x0Fu) |
									(((qhp[l] >> 0) & 3u) << 4)) - 32;
					const int q2 = static_cast<int>((qlp[l + 32] & 0x0Fu) |
									(((qhp[l] >> 2) & 3u) << 4)) - 32;
					const int q3 = static_cast<int>((qlp[l + 0] >> 4) |
									(((qhp[l] >> 4) & 3u) << 4)) - 32;
					const int q4 = static_cast<int>((qlp[l + 32] >> 4) |
									(((qhp[l] >> 6) & 3u) << 4)) - 32;
					y[l + 0]  = d * static_cast<float>(scp[is + 0]) * static_cast<float>(q1);
					y[l + 32] = d * static_cast<float>(scp[is + 2]) * static_cast<float>(q2);
					y[l + 64] = d * static_cast<float>(scp[is + 4]) * static_cast<float>(q3);
					y[l + 96] = d * static_cast<float>(scp[is + 6]) * static_cast<float>(q4);
				}
			}
		}
		return;
	}
	default:
		std::memset(out, 0, static_cast<size_t>(ne0) * sizeof(float));
		return;
	}
}

int load_tensor_f32_cpu(const TensorView *tv, std::vector<float> &out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	const uint64_t ne0 = tv->dims[0];
	const uint64_t nelements = tv->nelements();
	if (ne0 == 0u || (nelements % ne0) != 0u)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, ne0);
	const uint64_t nrows = nelements / ne0;
	if (row_bytes == 0u || nrows * row_bytes > tv->nbytes)
		return -EINVAL;

	out.resize(static_cast<size_t>(nelements));
	for (uint64_t r = 0; r < nrows; r++)
		dequantize_row_cpu(tv->type, tv->data + r * row_bytes, ne0, out.data() + r * ne0);
	return 0;
}

int validate_matrix_tensor(const TensorView *tv, uint64_t expected_in, uint64_t expected_out)
{
	if (!tv || !tv->data || !ggml_type_supported(tv->type))
		return -EINVAL;
	if (tv->ndims < 2u || tv->dims[0] != expected_in || tv->dims[1] != expected_out)
		return -EINVAL;
	const size_t row_bytes = ggml_row_nbytes(tv->type, tv->dims[0]);
	if (row_bytes == 0u || tv->dims[1] * row_bytes > tv->nbytes)
		return -EINVAL;
	return 0;
}

inline unsigned int align16_u32(size_t n)
{
	return static_cast<unsigned int>((n + 15u) & ~size_t{15u});
}

inline void *ptr_add_bytes(void *base, size_t offset)
{
	return static_cast<uint8_t *>(base) + offset;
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

struct HipLayerWeights {
	LayerKind kind = LayerKind::FullAttention;

	void *attn_norm_w = nullptr;
	void *ffn_norm_w  = nullptr;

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

	/* LinearAttention (Qwen3.5 / Qwen3.6 Gated DeltaNet) */
	HipWeight attn_qkv;
	HipWeight attn_gate;
	HipWeight ssm_alpha;
	HipWeight ssm_beta;
	HipWeight ssm_out;
	void     *ssm_dt_bias  = nullptr;
	void     *ssm_a        = nullptr;
	void     *ssm_conv1d_w = nullptr;
	void     *ssm_norm_w   = nullptr;

	/* SwiGLU FFN */
	HipWeight ffn_gate;
	HipWeight ffn_up;
	HipWeight ffn_down;
};

struct HipLayerState {
	/* FullAttention FP16 KV cache */
	void  *k_cache  = nullptr;
	void  *v_cache  = nullptr;
	size_t kv_bytes = 0u;

	/* LinearAttention FP32 recurrent states + speculative snapshots */
	void  *conv_state      = nullptr;
	void  *delta_s         = nullptr;
	void  *snap_conv_state = nullptr;
	void  *snap_delta_s    = nullptr;
	size_t conv_bytes      = 0u;
	size_t s_bytes         = 0u;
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

		hrc = hip_->hipModuleLoadData(&module_, hsaco_bytes.data());
		if (hrc != kHipSuccess || !module_) {
			std::fprintf(stderr, "HipBackend: hipModuleLoadData(%s) failed: %d (%s)\n",
				     resolved_hsaco.c_str(), hrc, hip_err_str(hip_, hrc));
			return -EINVAL;
		}

		int rc = resolve_kernels();
		if (rc != 0)
			return rc;

		dummy_buf_ = alloc_zero_dev(16u);
		if (!dummy_buf_)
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

	int load_model(const GgufFile &gguf,
		       const ModelConfig &cfg,
		       uint32_t layer_start,
		       uint32_t layer_end,
		       bool load_embed,
		       bool load_head) override
	{
		if (layer_start > layer_end || layer_end > cfg.n_layers)
			return -EINVAL;
		if (cfg.d_model == 0u || cfg.vocab_size == 0u)
			return -EINVAL;

		int rc = bind_thread();
		if (rc != 0)
			return rc;
		(void)sync();

		clear_state();
		clear_scratch();
		clear_weights();

		cfg_            = cfg;
		layer_start_    = layer_start;
		layer_end_      = layer_end;
		has_embed_      = load_embed;
		has_head_       = load_head;
		max_seq_len_    = 0u;
		has_any_full_   = false;
		has_any_linear_ = false;
		has_any_gate_   = false;

		if (load_embed) {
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

		if (load_head) {
			const TensorView *onorm = gguf.find_tensor("output_norm.weight");
			if (!onorm) {
				rc = -ENOENT;
				goto fail;
			}
			rc = upload_f32_tensor(onorm, cfg_.d_model, output_norm_w_);
			if (rc != 0)
				goto fail;

			const TensorView *head = gguf.find_tensor("output.weight");
			bool tied_to_embed = false;
			if (!head && cfg_.tied_embeddings) {
				head = gguf.find_tensor("token_embd.weight");
				tied_to_embed = (head != nullptr && load_embed &&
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
			rc = load_layer(gguf, l, layers_[l - layer_start_]);
			if (rc != 0)
				goto fail;
		}

		return 0;

	fail:
		clear_weights();
		return rc;
	}

	int alloc_state(uint32_t max_seq_len) override
	{
		if (max_seq_len == 0u)
			return -EINVAL;

		int rc = bind_thread();
		if (rc != 0)
			return rc;
		(void)sync();

		clear_state();
		max_seq_len_ = max_seq_len;
		states_.resize(layers_.size());

		const size_t kv_bytes = static_cast<size_t>(max_seq_len) *
					cfg_.n_kv_heads * cfg_.head_dim * sizeof(uint16_t);
		const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
					 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
					 : 0u;
		const size_t conv_bytes = static_cast<size_t>(cfg_.ssm_qkv_dim) *
					  conv_hist * sizeof(float);
		const size_t s_bytes = static_cast<size_t>(cfg_.ssm_val_heads) *
				       cfg_.ssm_key_dim * cfg_.ssm_val_dim * sizeof(float);

		for (size_t idx = 0; idx < layers_.size(); idx++) {
			auto &st = states_[idx];
			if (layers_[idx].kind == LayerKind::FullAttention) {
				st.kv_bytes = kv_bytes;
				if (kv_bytes > 0u) {
					st.k_cache = alloc_dev(kv_bytes);
					st.v_cache = alloc_dev(kv_bytes);
					if (!st.k_cache || !st.v_cache) {
						clear_state();
						return -ENOMEM;
					}
					if (memset_async(st.k_cache, 0, kv_bytes) != 0 ||
					    memset_async(st.v_cache, 0, kv_bytes) != 0) {
						clear_state();
						return -EIO;
					}
				}
			} else {
				st.conv_bytes = conv_bytes;
				st.s_bytes    = s_bytes;
				if (conv_bytes > 0u) {
					st.conv_state      = alloc_dev(conv_bytes);
					st.snap_conv_state = alloc_dev(conv_bytes);
					if (!st.conv_state || !st.snap_conv_state) {
						clear_state();
						return -ENOMEM;
					}
					if (memset_async(st.conv_state, 0, conv_bytes) != 0 ||
					    memset_async(st.snap_conv_state, 0, conv_bytes) != 0) {
						clear_state();
						return -EIO;
					}
				}
				if (s_bytes > 0u) {
					st.delta_s      = alloc_dev(s_bytes);
					st.snap_delta_s = alloc_dev(s_bytes);
					if (!st.delta_s || !st.snap_delta_s) {
						clear_state();
						return -ENOMEM;
					}
					if (memset_async(st.delta_s, 0, s_bytes) != 0 ||
					    memset_async(st.snap_delta_s, 0, s_bytes) != 0) {
						clear_state();
						return -EIO;
					}
				}
			}
		}

		rc = sync();
		if (rc != 0) {
			clear_state();
			return rc;
		}
		return 0;
	}

	void reset_state() override
	{
		(void)bind_thread();
		for (auto &st : states_) {
			if (st.k_cache && st.kv_bytes > 0u)
				(void)memset_async(st.k_cache, 0, st.kv_bytes);
			if (st.v_cache && st.kv_bytes > 0u)
				(void)memset_async(st.v_cache, 0, st.kv_bytes);
			if (st.conv_state && st.conv_bytes > 0u)
				(void)memset_async(st.conv_state, 0, st.conv_bytes);
			if (st.snap_conv_state && st.conv_bytes > 0u)
				(void)memset_async(st.snap_conv_state, 0, st.conv_bytes);
			if (st.delta_s && st.s_bytes > 0u)
				(void)memset_async(st.delta_s, 0, st.s_bytes);
			if (st.snap_delta_s && st.s_bytes > 0u)
				(void)memset_async(st.snap_delta_s, 0, st.s_bytes);
		}
		(void)sync();
	}

	int snapshot_recurrent_state() override
	{
		return copy_recurrent_states(true);
	}

	int rollback_recurrent_state() override
	{
		return copy_recurrent_states(false);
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
			/* Ensure prior multi-token upload has completed before reusing host_token_ids_ */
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

		void    *emb_w     = token_embd_.buf;
		void    *tok_ptr   = token_ids_buf_;
		void    *out_ptr   = hidden_buf_;
		uint32_t n_tok     = n_tokens;
		uint32_t d_model   = cfg_.d_model;
		uint32_t row_bytes = token_embd_.row_bytes;
		uint32_t gtype     = static_cast<uint32_t>(token_embd_.type);

		void *params[] = {
			&emb_w, &tok_ptr, &out_ptr,
			&n_tok, &d_model, &row_bytes, &gtype, &single_tok_id
		};
		return launch_kernel(fn_embed_, n_tokens, 1u, 1u, 256u, 1u, 1u, 0u, params);
	}

	int run_layer_range(uint32_t layer_start,
			    uint32_t layer_end,
			    uint32_t pos,
			    uint32_t n_tokens) override
	{
		if (layer_start < layer_start_ || layer_end > layer_end_ ||
		    layer_start > layer_end || n_tokens == 0u)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (pos > max_seq_len_ || n_tokens > max_seq_len_ - pos)
			return -EINVAL;
		if (scratch_tokens_ < n_tokens || !hidden_buf_)
			return -EINVAL;
		if (layer_start == layer_end)
			return 0;

		for (uint32_t l = layer_start; l < layer_end; l++) {
			const size_t idx = l - layer_start_;
			const auto &lw   = layers_[idx];
			auto &st         = states_[idx];

			int rc = launch_rmsnorm(hidden_buf_, 0u, lw.attn_norm_w, x_norm_buf_,
						n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;

			if (lw.kind == LayerKind::FullAttention) {
				rc = run_full_attention(lw, st, pos, n_tokens);
			} else {
				rc = run_linear_attention(lw, st, n_tokens);
			}
			if (rc != 0)
				return rc;

			rc = launch_rmsnorm(hidden_buf_, 0u, lw.ffn_norm_w, x_norm_buf_,
					    n_tokens, cfg_.d_model, cfg_.rms_eps);
			if (rc != 0)
				return rc;

			rc = run_swiglu_ffn(lw, n_tokens);
			if (rc != 0)
				return rc;
		}

		return 0;
	}

	int final_norm_and_lm_head(uint32_t n_tokens,
				   bool last_token_only,
				   float *logits_out) override
	{
		if (!has_head_ || !logits_out || n_tokens == 0u ||
		    !output_norm_w_ || !lm_head_.buf)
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

		rc = launch_rmsnorm(hidden_buf_,
				    first_t * cfg_.d_model,
				    output_norm_w_,
				    x_norm_buf_,
				    out_tokens,
				    cfg_.d_model,
				    cfg_.rms_eps);
		if (rc != 0)
			return rc;

		rc = launch_matmul(x_norm_buf_, out_tokens, lm_head_, nullptr, logits_buf_);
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

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		if (info.r9700_gpuva != 0u) {
			if (wire_f32) {
				void *dst_dev = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
				rc = memcpy_async(dst_dev, hidden_buf_, n_bytes,
						  kHipMemcpyDeviceToDevice);
			} else {
				void *dst_base = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva));
				rc = launch_pack_f16(hidden_buf_, dst_base,
						     static_cast<uint64_t>(byte_offset >> 1),
						     static_cast<uint32_t>(n_elems));
			}
			if (rc != 0)
				return rc;
			return sync();
		}

		/* Fallback for host-only shared buffers (r9700_gpuva == 0) */
		if (!info.cpu_ptr)
			return -EIO;
		void *dst_host = ptr_add_bytes(info.cpu_ptr, byte_offset);
		if (wire_f32) {
			rc = memcpy_async(dst_host, hidden_buf_, n_bytes, kHipMemcpyDeviceToHost);
		} else {
			rc = ensure_wire_f16_buf(n_bytes);
			if (rc != 0)
				return rc;
			rc = launch_pack_f16(hidden_buf_, wire_f16_buf_, 0u,
					     static_cast<uint32_t>(n_elems));
			if (rc != 0)
				return rc;
			rc = memcpy_async(dst_host, wire_f16_buf_, n_bytes,
					  kHipMemcpyDeviceToHost);
		}
		if (rc != 0)
			return rc;
		return sync();
	}

	int read_hidden_from_shared(cinder_metal_buf_t *shared,
				    size_t byte_offset,
				    uint32_t n_tokens,
				    bool wire_f32) override
	{
		if (!shared || n_tokens == 0u || cfg_.d_model == 0u)
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;

		const size_t n_elems = static_cast<size_t>(n_tokens) * cfg_.d_model;
		const size_t n_bytes = n_elems * (wire_f32 ? sizeof(float) : sizeof(uint16_t));
		if (byte_offset > info.size || n_bytes > info.size - byte_offset)
			return -EINVAL;
		if (!wire_f32 && (byte_offset & 1u) != 0u)
			return -EINVAL;

		rc = ensure_scratch(n_tokens);
		if (rc != 0)
			return rc;

		if (info.r9700_gpuva != 0u) {
			if (wire_f32) {
				void *src_dev = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva + byte_offset));
				rc = memcpy_async(hidden_buf_, src_dev, n_bytes,
						  kHipMemcpyDeviceToDevice);
			} else {
				void *src_base = reinterpret_cast<void *>(
					static_cast<uintptr_t>(info.r9700_gpuva));
				rc = launch_unpack_f16(src_base, hidden_buf_,
						       static_cast<uint64_t>(byte_offset >> 1),
						       static_cast<uint32_t>(n_elems));
			}
			if (rc != 0)
				return rc;
			return sync();
		}

		/* Fallback for host-only shared buffers (r9700_gpuva == 0) */
		if (!info.cpu_ptr)
			return -EIO;
		const void *src_host = static_cast<const uint8_t *>(info.cpu_ptr) + byte_offset;
		if (wire_f32) {
			rc = memcpy_async(hidden_buf_, src_host, n_bytes, kHipMemcpyHostToDevice);
		} else {
			rc = ensure_wire_f16_buf(n_bytes);
			if (rc != 0)
				return rc;
			rc = memcpy_async(wire_f16_buf_, src_host, n_bytes,
					  kHipMemcpyHostToDevice);
			if (rc != 0)
				return rc;
			rc = launch_unpack_f16(wire_f16_buf_, hidden_buf_, 0u,
					       static_cast<uint32_t>(n_elems));
		}
		if (rc != 0)
			return rc;
		return sync();
	}

	size_t layer_state_bytes(uint32_t layer, uint32_t n_tokens) const override
	{
		if (layer >= cfg_.n_layers)
			return 0u;
		if (cfg_.layer_kind(layer) == LayerKind::FullAttention) {
			return 2u * static_cast<size_t>(n_tokens) *
			       cfg_.n_kv_heads * cfg_.head_dim * sizeof(uint16_t);
		}
		const size_t conv_hist = (cfg_.ssm_conv_kernel > 1u)
					 ? static_cast<size_t>(cfg_.ssm_conv_kernel - 1u)
					 : 0u;
		const size_t conv_elems = static_cast<size_t>(cfg_.ssm_qkv_dim) * conv_hist;
		const size_t s_elems = static_cast<size_t>(cfg_.ssm_val_heads) *
				       cfg_.ssm_key_dim * cfg_.ssm_val_dim;
		return (conv_elems + s_elems) * sizeof(float);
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

	int sync() override
	{
		if (!hip_ || !stream_ || !sync_ev_)
			return -ENODEV;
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
		token_ids_pending_ = false;
		return 0;
	}

private:
	/* ------------------------------------------------------------------ */
	/* Kernel symbol lookup                                               */
	/* ------------------------------------------------------------------ */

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
		if (get_kernel("embed_lookup",             fn_embed_)       != 0 ||
		    get_kernel("rmsnorm",                  fn_rmsnorm_)     != 0 ||
		    get_kernel("matmul_f32",               fn_matmul_f32_)  != 0 ||
		    get_kernel("matmul_f16",               fn_matmul_f16_)  != 0 ||
		    get_kernel("matmul_bf16",              fn_matmul_bf16_) != 0 ||
		    get_kernel("matmul_q8_0",              fn_matmul_q8_0_) != 0 ||
		    get_kernel("matmul_q4_k",              fn_matmul_q4_k_) != 0 ||
		    get_kernel("matmul_q5_k",              fn_matmul_q5_k_) != 0 ||
		    get_kernel("matmul_q6_k",              fn_matmul_q6_k_) != 0 ||
		    get_kernel("split_q_gate",             fn_split_q_)     != 0 ||
		    get_kernel("rope_apply",               fn_rope_)        != 0 ||
		    get_kernel("kv_cache_write",           fn_kv_write_)    != 0 ||
		    get_kernel("gqa_attention",            fn_gqa_attn_)    != 0 ||
		    get_kernel("swiglu_mul",               fn_swiglu_)      != 0 ||
		    get_kernel("add_residual",             fn_add_res_)     != 0 ||
		    get_kernel("deltanet_conv1d_silu",     fn_conv1d_)      != 0 ||
		    get_kernel("deltanet_recurrence_norm", fn_deltanet_)    != 0 ||
		    get_kernel("pack_fp32_to_fp16",        fn_pack_f16_)    != 0 ||
		    get_kernel("unpack_fp16_to_fp32",      fn_unpack_f16_)  != 0) {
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

	int memcpy_async(void *dst, const void *src, size_t bytes, int kind)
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
		return 0;
	}

	int memset_async(void *dst, int value, size_t bytes)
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
		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Weight upload & cleanup helpers                                    */
	/* ------------------------------------------------------------------ */

	int upload_matrix_weight(const TensorView &tv, HipWeight &out)
	{
		const size_t row_bytes   = ggml_row_nbytes(tv.type, tv.dims[0]);
		const size_t total_bytes = static_cast<size_t>(tv.dims[1]) * row_bytes;
		if (row_bytes == 0u || total_bytes == 0u || total_bytes > tv.nbytes)
			return -EINVAL;
		void *buf = upload_raw_dev(tv.data, total_bytes);
		if (!buf)
			return -ENOMEM;
		out.buf       = buf;
		out.type      = tv.type;
		out.K         = static_cast<uint32_t>(tv.dims[0]);
		out.R         = static_cast<uint32_t>(tv.dims[1]);
		out.row_bytes = static_cast<uint32_t>(row_bytes);
		return 0;
	}

	int upload_f32_tensor(const TensorView *tv, size_t expected_elems, void *&out_buf)
	{
		std::vector<float> tmp;
		int rc = load_tensor_f32_cpu(tv, tmp);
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

	void release_weight(HipWeight &w)
	{
		free_dev(w.buf);
		w.type      = GgmlType::Unknown;
		w.K         = 0u;
		w.R         = 0u;
		w.row_bytes = 0u;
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

		for (auto &lw : layers_) {
			free_dev(lw.attn_norm_w);
			free_dev(lw.ffn_norm_w);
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
			release_weight(lw.attn_qkv);
			release_weight(lw.attn_gate);
			release_weight(lw.ssm_alpha);
			release_weight(lw.ssm_beta);
			release_weight(lw.ssm_out);
			free_dev(lw.ssm_dt_bias);
			free_dev(lw.ssm_a);
			free_dev(lw.ssm_conv1d_w);
			free_dev(lw.ssm_norm_w);
			release_weight(lw.ffn_gate);
			release_weight(lw.ffn_up);
			release_weight(lw.ffn_down);
		}
		layers_.clear();
	}

	void clear_state()
	{
		for (auto &st : states_) {
			free_dev(st.k_cache);
			free_dev(st.v_cache);
			free_dev(st.conv_state);
			free_dev(st.delta_s);
			free_dev(st.snap_conv_state);
			free_dev(st.snap_delta_s);
		}
		states_.clear();
		max_seq_len_ = 0u;
	}

	void clear_scratch()
	{
		free_dev(token_ids_buf_);
		free_dev(hidden_buf_);
		free_dev(x_norm_buf_);
		free_dev(proj_buf_);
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
		free_dev(logits_buf_);
		free_dev(wire_f16_buf_);
		scratch_tokens_ = 0u;
		logits_cap_     = 0u;
		wire_f16_cap_   = 0u;
		host_token_ids_.clear();
		token_ids_pending_ = false;
	}

	int ensure_scratch(uint32_t n_tokens)
	{
		if (n_tokens <= scratch_tokens_ && hidden_buf_ != nullptr)
			return 0;

		int rc = sync();
		if (rc != 0)
			return rc;

		const uint32_t cap    = std::max<uint32_t>(128u, n_tokens);
		const size_t   d      = cfg_.d_model;
		const size_t   d_ff   = cfg_.d_ff;
		const size_t   q_dim  = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
		const size_t   kv_dim = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

		free_dev(token_ids_buf_);
		free_dev(hidden_buf_);
		free_dev(x_norm_buf_);
		free_dev(proj_buf_);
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
		scratch_tokens_ = 0u;

		token_ids_buf_ = alloc_dev(static_cast<size_t>(cap) * sizeof(int32_t));
		hidden_buf_    = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		x_norm_buf_    = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		proj_buf_      = alloc_dev(static_cast<size_t>(cap) * d * sizeof(float));
		if (!token_ids_buf_ || !hidden_buf_ || !x_norm_buf_ || !proj_buf_)
			return -ENOMEM;

		if (d_ff > 0u && !layers_.empty()) {
			ffn_gate_buf_ = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
			ffn_up_buf_   = alloc_dev(static_cast<size_t>(cap) * d_ff * sizeof(float));
			if (!ffn_gate_buf_ || !ffn_up_buf_)
				return -ENOMEM;
		}

		if (has_any_full_) {
			const size_t q_raw_dim = has_any_gate_ ? (2u * q_dim) : q_dim;
			q_raw_buf_    = alloc_dev(static_cast<size_t>(cap) * q_raw_dim * sizeof(float));
			k_buf_        = alloc_dev(static_cast<size_t>(cap) * kv_dim * sizeof(float));
			v_buf_        = alloc_dev(static_cast<size_t>(cap) * kv_dim * sizeof(float));
			attn_out_buf_ = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
			if (!q_raw_buf_ || !k_buf_ || !v_buf_ || !attn_out_buf_)
				return -ENOMEM;
			if (has_any_gate_) {
				q_buf_    = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
				gate_buf_ = alloc_dev(static_cast<size_t>(cap) * q_dim * sizeof(float));
				if (!q_buf_ || !gate_buf_)
					return -ENOMEM;
			}
		}

		if (has_any_linear_) {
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
				return -ENOMEM;
		}

		scratch_tokens_ = cap;
		return 0;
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
	/* Per-layer weight loader                                            */
	/* ------------------------------------------------------------------ */

	int load_layer(const GgufFile &gguf, uint32_t l, HipLayerWeights &lw)
	{
		const std::string pfx = "blk." + std::to_string(l) + ".";
		lw.kind = cfg_.layer_kind(l);

		const TensorView *anorm = gguf.find_tensor(pfx + "attn_norm.weight");
		if (!anorm)
			return -ENOENT;
		int rc = upload_f32_tensor(anorm, cfg_.d_model, lw.attn_norm_w);
		if (rc != 0)
			return rc;

		const TensorView *fnorm = gguf.find_tensor(pfx + "ffn_norm.weight");
		if (!fnorm)
			fnorm = gguf.find_tensor(pfx + "post_attention_norm.weight");
		if (!fnorm)
			return -ENOENT;
		rc = upload_f32_tensor(fnorm, cfg_.d_model, lw.ffn_norm_w);
		if (rc != 0)
			return rc;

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
				if ((rc = upload_f32_tensor(bq, static_cast<size_t>(expected_q_out),
							    lw.attn_q_bias)) != 0)
					return rc;
			}
			if (const TensorView *bk = gguf.find_tensor(pfx + "attn_k.bias")) {
				if ((rc = upload_f32_tensor(bk, static_cast<size_t>(kv_dim),
							    lw.attn_k_bias)) != 0)
					return rc;
			}
			if (const TensorView *bv = gguf.find_tensor(pfx + "attn_v.bias")) {
				if ((rc = upload_f32_tensor(bv, static_cast<size_t>(kv_dim),
							    lw.attn_v_bias)) != 0)
					return rc;
			}
			if (const TensorView *bo = gguf.find_tensor(pfx + "attn_output.bias")) {
				if ((rc = upload_f32_tensor(bo, cfg_.d_model,
							    lw.attn_output_bias)) != 0)
					return rc;
			}
			if (const TensorView *qn = gguf.find_tensor(pfx + "attn_q_norm.weight")) {
				if ((rc = upload_f32_tensor(qn, cfg_.head_dim,
							    lw.attn_q_norm_w)) != 0)
					return rc;
			}
			if (const TensorView *kn = gguf.find_tensor(pfx + "attn_k_norm.weight")) {
				if ((rc = upload_f32_tensor(kn, cfg_.head_dim,
							    lw.attn_k_norm_w)) != 0)
					return rc;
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

			const TensorView *qkv   = gguf.find_tensor(pfx + "attn_qkv.weight");
			const TensorView *gate  = gguf.find_tensor(pfx + "attn_gate.weight");
			const TensorView *alpha = gguf.find_tensor(pfx + "ssm_alpha.weight");
			const TensorView *beta  = gguf.find_tensor(pfx + "ssm_beta.weight");
			const TensorView *dt_b  = gguf.find_tensor(pfx + "ssm_dt.bias");
			const TensorView *ssm_a = gguf.find_tensor(pfx + "ssm_a");
			const TensorView *conv  = gguf.find_tensor(pfx + "ssm_conv1d.weight");
			const TensorView *snorm = gguf.find_tensor(pfx + "ssm_norm.weight");
			const TensorView *sout  = gguf.find_tensor(pfx + "ssm_out.weight");
			if (!qkv || !gate || !alpha || !beta || !dt_b || !ssm_a ||
			    !conv || !snorm || !sout)
				return -ENOENT;

			if (validate_matrix_tensor(qkv, cfg_.d_model, cfg_.ssm_qkv_dim) != 0 ||
			    validate_matrix_tensor(gate, cfg_.d_model, cfg_.ssm_inner_dim) != 0 ||
			    validate_matrix_tensor(alpha, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
			    validate_matrix_tensor(beta, cfg_.d_model, cfg_.ssm_val_heads) != 0 ||
			    validate_matrix_tensor(sout, cfg_.ssm_inner_dim, cfg_.d_model) != 0)
				return -EINVAL;

			if ((rc = upload_matrix_weight(*qkv, lw.attn_qkv)) != 0 ||
			    (rc = upload_matrix_weight(*gate, lw.attn_gate)) != 0 ||
			    (rc = upload_matrix_weight(*alpha, lw.ssm_alpha)) != 0 ||
			    (rc = upload_matrix_weight(*beta, lw.ssm_beta)) != 0 ||
			    (rc = upload_matrix_weight(*sout, lw.ssm_out)) != 0)
				return rc;

			if ((rc = upload_f32_tensor(dt_b, cfg_.ssm_val_heads, lw.ssm_dt_bias)) != 0 ||
			    (rc = upload_f32_tensor(ssm_a, cfg_.ssm_val_heads, lw.ssm_a)) != 0 ||
			    (rc = upload_f32_tensor(snorm, cfg_.ssm_val_dim, lw.ssm_norm_w)) != 0)
				return rc;

			std::vector<float> conv_raw;
			if (load_tensor_f32_cpu(conv, conv_raw) != 0 ||
			    conv_raw.size() != static_cast<size_t>(cfg_.ssm_conv_kernel) * cfg_.ssm_qkv_dim)
				return -EINVAL;

			std::vector<float> conv_ordered;
			if (conv->dims[0] == cfg_.ssm_conv_kernel) {
				conv_ordered = std::move(conv_raw);
			} else if (conv->dims[0] == cfg_.ssm_qkv_dim &&
				   conv->dims[1] == cfg_.ssm_conv_kernel) {
				conv_ordered.resize(conv_raw.size());
				for (uint32_t c = 0; c < cfg_.ssm_qkv_dim; c++) {
					for (uint32_t m = 0; m < cfg_.ssm_conv_kernel; m++) {
						conv_ordered[static_cast<size_t>(c) * cfg_.ssm_conv_kernel + m] =
							conv_raw[static_cast<size_t>(m) * cfg_.ssm_qkv_dim + c];
					}
				}
			} else {
				return -EINVAL;
			}

			lw.ssm_conv1d_w = upload_raw_dev(conv_ordered.data(),
							 conv_ordered.size() * sizeof(float));
			if (!lw.ssm_conv1d_w)
				return -ENOMEM;
		}

		const TensorView *fg = gguf.find_tensor(pfx + "ffn_gate.weight");
		const TensorView *fu = gguf.find_tensor(pfx + "ffn_up.weight");
		const TensorView *fd = gguf.find_tensor(pfx + "ffn_down.weight");
		if (!fg || !fu || !fd)
			return -ENOENT;
		if (validate_matrix_tensor(fg, cfg_.d_model, cfg_.d_ff) != 0 ||
		    validate_matrix_tensor(fu, cfg_.d_model, cfg_.d_ff) != 0 ||
		    validate_matrix_tensor(fd, cfg_.d_ff, cfg_.d_model) != 0)
			return -EINVAL;

		if ((rc = upload_matrix_weight(*fg, lw.ffn_gate)) != 0 ||
		    (rc = upload_matrix_weight(*fu, lw.ffn_up)) != 0 ||
		    (rc = upload_matrix_weight(*fd, lw.ffn_down)) != 0)
			return rc;

		return 0;
	}

	/* ------------------------------------------------------------------ */
	/* Kernel dispatch primitives (all enqueue onto stream_)              */
	/* ------------------------------------------------------------------ */

	hipFunction_t matmul_fn_for(GgmlType type) const
	{
		switch (type) {
		case GgmlType::F32:  return fn_matmul_f32_;
		case GgmlType::F16:  return fn_matmul_f16_;
		case GgmlType::BF16: return fn_matmul_bf16_;
		case GgmlType::Q8_0: return fn_matmul_q8_0_;
		case GgmlType::Q4_K: return fn_matmul_q4_k_;
		case GgmlType::Q5_K: return fn_matmul_q5_k_;
		case GgmlType::Q6_K: return fn_matmul_q6_k_;
		default:             return nullptr;
		}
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
		void *params[] = {
			&x, &w, &out, &n_rows, &dim, &eps, &x_elem_offset
		};
		return launch_kernel(fn_rmsnorm_, n_rows, 1u, 1u, block, 1u, 1u, 0u, params);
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

		void    *w_ptr     = w.buf;
		void    *b_ptr     = bias ? bias : dummy_buf_;
		uint32_t K         = w.K;
		uint32_t R         = w.R;
		uint32_t row_bytes = w.row_bytes;
		uint32_t has_bias  = bias ? 1u : 0u;

		void *params[] = {
			&x, &w_ptr, &b_ptr, &y,
			&n_tokens, &K, &R, &row_bytes, &has_bias
		};
		/* 4 wave32 warps (128 threads) per block -> 4 rows x up to 8 tokens per block */
		const unsigned int row_blocks = (w.R + 3u) / 4u;
		const unsigned int tok_blocks = (n_tokens + 7u) / 8u;
		return launch_kernel(fn, row_blocks, tok_blocks, 1u, 128u, 1u, 1u, 0u, params);
	}

	int launch_add_residual(void *h, void *delta, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		const unsigned int blocks = (count + 255u) / 256u;
		void *params[] = { &h, &delta, &count };
		return launch_kernel(fn_add_res_, blocks, 1u, 1u, 256u, 1u, 1u, 0u, params);
	}

	int launch_pack_f16(void *src_f32, void *dst_f16_base, uint64_t half_offset, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		const unsigned int blocks = (count + 255u) / 256u;
		void *params[] = { &src_f32, &dst_f16_base, &half_offset, &count };
		return launch_kernel(fn_pack_f16_, blocks, 1u, 1u, 256u, 1u, 1u, 0u, params);
	}

	int launch_unpack_f16(void *src_f16_base, void *dst_f32, uint64_t half_offset, uint32_t count) const
	{
		if (count == 0u)
			return 0;
		const unsigned int blocks = (count + 255u) / 256u;
		void *params[] = { &src_f16_base, &dst_f32, &half_offset, &count };
		return launch_kernel(fn_unpack_f16_, blocks, 1u, 1u, 256u, 1u, 1u, 0u, params);
	}

	int run_full_attention(const HipLayerWeights &lw,
			       HipLayerState &st,
			       uint32_t pos,
			       uint32_t n_tokens) const
	{
		const uint32_t nh   = cfg_.n_heads;
		const uint32_t nkvh = cfg_.n_kv_heads;
		const uint32_t hd   = cfg_.head_dim;
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : hd;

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
			void    *q_raw    = q_raw_buf_;
			void    *q_out    = q_buf_;
			void    *gate_out = gate_buf_;
			uint32_t nt       = n_tokens;
			uint32_t n_h      = nh;
			uint32_t h_d      = hd;
			const uint32_t total = nt * n_h * h_d;
			if (total > 0u) {
				void *params[] = { &q_raw, &q_out, &gate_out, &nt, &n_h, &h_d };
				rc = launch_kernel(fn_split_q_, (total + 255u) / 256u, 1u, 1u,
						   256u, 1u, 1u, 0u, params);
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

		if (rdim >= 2u) {
			const uint32_t half_r = rdim >> 1;
			uint32_t nt     = n_tokens;
			uint32_t n_h    = nh;
			uint32_t h_d    = hd;
			uint32_t r_d    = rdim;
			uint32_t p_pos  = pos;
			float    theta  = cfg_.rope_theta;
			uint32_t neox   = cfg_.rope_neox ? 1u : 0u;

			const uint32_t q_total = nt * n_h * half_r;
			if (q_total > 0u) {
				void *vec = q_active;
				void *params[] = { &vec, &nt, &n_h, &h_d, &r_d, &p_pos, &theta, &neox };
				rc = launch_kernel(fn_rope_, (q_total + 255u) / 256u, 1u, 1u,
						   256u, 1u, 1u, 0u, params);
				if (rc != 0)
					return rc;
			}

			uint32_t n_kvh = nkvh;
			const uint32_t k_total = nt * n_kvh * half_r;
			if (k_total > 0u) {
				void *vec = k_buf_;
				void *params[] = { &vec, &nt, &n_kvh, &h_d, &r_d, &p_pos, &theta, &neox };
				rc = launch_kernel(fn_rope_, (k_total + 255u) / 256u, 1u, 1u,
						   256u, 1u, 1u, 0u, params);
				if (rc != 0)
					return rc;
			}
		}

		/* Write K, V as FP16 into KV cache at pos..pos+n_tokens-1 */
		{
			void    *k_in   = k_buf_;
			void    *v_in   = v_buf_;
			void    *kc     = st.k_cache;
			void    *vc     = st.v_cache;
			uint32_t nt     = n_tokens;
			uint32_t n_kvh  = nkvh;
			uint32_t h_d    = hd;
			uint32_t p_pos  = pos;
			const uint32_t total = nt * n_kvh * h_d;
			if (total > 0u) {
				void *params[] = { &k_in, &v_in, &kc, &vc, &nt, &n_kvh, &h_d, &p_pos };
				rc = launch_kernel(fn_kv_write_, (total + 255u) / 256u, 1u, 1u,
						   256u, 1u, 1u, 0u, params);
				if (rc != 0)
					return rc;
			}
		}

		/* Causal GQA attention + optional output gate */
		{
			void    *q_ptr    = q_active;
			void    *kc       = st.k_cache;
			void    *vc       = st.v_cache;
			void    *g_ptr    = lw.has_output_gate ? gate_buf_ : dummy_buf_;
			void    *out_ptr  = attn_out_buf_;
			uint32_t nt       = n_tokens;
			uint32_t n_h      = nh;
			uint32_t n_kvh    = nkvh;
			uint32_t h_d      = hd;
			uint32_t p_pos    = pos;
			uint32_t has_gate = lw.has_output_gate ? 1u : 0u;
			float    scale    = 1.0f / std::sqrtf(static_cast<float>(hd));

			void *params[] = {
				&q_ptr, &kc, &vc, &g_ptr, &out_ptr,
				&nt, &n_h, &n_kvh, &h_d, &p_pos, &has_gate, &scale
			};
			const unsigned int shared_bytes = align16_u32(
				4u * static_cast<size_t>(hd) * sizeof(float));
			rc = launch_kernel(fn_gqa_attn_, nh, n_tokens, 1u,
					   128u, 1u, 1u, shared_bytes, params);
			if (rc != 0)
				return rc;
		}

		/* Output projection + residual add */
		rc = launch_matmul(attn_out_buf_, n_tokens, lw.attn_output, lw.attn_output_bias, proj_buf_);
		if (rc != 0)
			return rc;
		return launch_add_residual(hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	int run_linear_attention(const HipLayerWeights &lw,
				 HipLayerState &st,
				 uint32_t n_tokens) const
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

		/* Causal depthwise conv1d + rolling conv_state update + SiLU */
		{
			void    *qkv_in   = lin_qkv_buf_;
			void    *conv_w   = lw.ssm_conv1d_w;
			void    *c_state  = st.conv_state ? st.conv_state : dummy_buf_;
			void    *qkv_out  = lin_qkv_conv_buf_;
			uint32_t nt       = n_tokens;
			uint32_t qkv_dim  = cfg_.ssm_qkv_dim;
			uint32_t conv_k   = cfg_.ssm_conv_kernel;
			if (qkv_dim > 0u) {
				void *params[] = { &qkv_in, &conv_w, &c_state, &qkv_out,
						   &nt, &qkv_dim, &conv_k };
				rc = launch_kernel(fn_conv1d_, (qkv_dim + 255u) / 256u, 1u, 1u,
						   256u, 1u, 1u, 0u, params);
				if (rc != 0)
					return rc;
			}
		}

		/* Gated DeltaNet recurrence + per-head RMSNorm + SiLU(z) gate */
		{
			void    *qkv_conv  = lin_qkv_conv_buf_;
			void    *z_all     = lin_z_buf_;
			void    *a_all     = lin_a_buf_;
			void    *b_all     = lin_b_buf_;
			void    *dt_bias   = lw.ssm_dt_bias;
			void    *ssm_a     = lw.ssm_a;
			void    *norm_w    = lw.ssm_norm_w;
			void    *delta_s   = st.delta_s;
			void    *y_out     = lin_y_buf_;
			uint32_t nt        = n_tokens;
			uint32_t qkv_dim   = cfg_.ssm_qkv_dim;
			uint32_t inner_dim = cfg_.ssm_inner_dim;
			uint32_t k_heads   = cfg_.ssm_key_heads;
			uint32_t v_heads   = cfg_.ssm_val_heads;
			uint32_t k_dim     = cfg_.ssm_key_dim;
			uint32_t v_dim     = cfg_.ssm_val_dim;
			float    rms_eps   = cfg_.rms_eps;

			void *params[] = {
				&qkv_conv, &z_all, &a_all, &b_all,
				&dt_bias, &ssm_a, &norm_w, &delta_s, &y_out,
				&nt, &qkv_dim, &inner_dim, &k_heads, &v_heads, &k_dim, &v_dim, &rms_eps
			};
			const unsigned int shared_bytes = align16_u32(
				(2u * static_cast<size_t>(k_dim) + static_cast<size_t>(v_dim)) *
				sizeof(float));
			rc = launch_kernel(fn_deltanet_, v_heads, 1u, 1u,
					   128u, 1u, 1u, shared_bytes, params);
			if (rc != 0)
				return rc;
		}

		/* Output projection + residual add */
		rc = launch_matmul(lin_y_buf_, n_tokens, lw.ssm_out, nullptr, proj_buf_);
		if (rc != 0)
			return rc;
		return launch_add_residual(hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	int run_swiglu_ffn(const HipLayerWeights &lw, uint32_t n_tokens) const
	{
		const uint32_t n_ff = n_tokens * cfg_.d_ff;

		int rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_gate, nullptr, ffn_gate_buf_);
		if (rc != 0)
			return rc;
		rc = launch_matmul(x_norm_buf_, n_tokens, lw.ffn_up, nullptr, ffn_up_buf_);
		if (rc != 0)
			return rc;

		if (n_ff > 0u) {
			void    *gate_ptr = ffn_gate_buf_;
			void    *up_ptr   = ffn_up_buf_;
			void    *out_ptr  = ffn_gate_buf_;
			uint32_t count    = n_ff;
			void *params[] = { &gate_ptr, &up_ptr, &out_ptr, &count };
			rc = launch_kernel(fn_swiglu_, (count + 255u) / 256u, 1u, 1u,
					   256u, 1u, 1u, 0u, params);
			if (rc != 0)
				return rc;
		}

		rc = launch_matmul(ffn_gate_buf_, n_tokens, lw.ffn_down, nullptr, proj_buf_);
		if (rc != 0)
			return rc;
		return launch_add_residual(hidden_buf_, proj_buf_, n_tokens * cfg_.d_model);
	}

	/* ------------------------------------------------------------------ */
	/* Async copy helpers for snapshots & per-layer state transfer        */
	/* ------------------------------------------------------------------ */

	int copy_recurrent_states(bool to_snapshot)
	{
		if (states_.size() != layers_.size())
			return -EINVAL;
		if (!has_any_linear_)
			return 0;

		for (size_t idx = 0; idx < layers_.size(); idx++) {
			if (layers_[idx].kind != LayerKind::LinearAttention)
				continue;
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
		if (!shared || layer < layer_start_ || layer >= layer_end_)
			return -EINVAL;
		if (states_.size() != layers_.size())
			return -EINVAL;

		struct cinder_metal_buf_info info;
		int rc = cinder_metal_buf_get_info(shared, &info);
		if (rc != 0)
			return rc;

		const size_t idx  = layer - layer_start_;
		const auto &lw    = layers_[idx];
		const auto &st    = states_[idx];
		const size_t need = layer_state_bytes(layer, n_tokens);
		if (byte_offset > info.size || need > info.size - byte_offset)
			return -EINVAL;

		if (lw.kind == LayerKind::FullAttention) {
			if (pos_start > max_seq_len_ || n_tokens > max_seq_len_ - pos_start)
				return -EINVAL;
			if (n_tokens == 0u)
				return sync();

			const size_t stride     = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
			const size_t half_bytes = static_cast<size_t>(n_tokens) * stride * sizeof(uint16_t);
			const size_t kv_off     = static_cast<size_t>(pos_start) * stride * sizeof(uint16_t);
			if (half_bytes > 0u) {
				rc = copy_vram_and_shared(ptr_add_bytes(st.k_cache, kv_off),
							  info, byte_offset, half_bytes, is_export);
				if (rc != 0)
					return rc;
				rc = copy_vram_and_shared(ptr_add_bytes(st.v_cache, kv_off),
							  info, byte_offset + half_bytes, half_bytes,
							  is_export);
				if (rc != 0)
					return rc;
			}
		} else {
			if (st.conv_bytes > 0u && st.conv_state) {
				rc = copy_vram_and_shared(st.conv_state, info,
							  byte_offset, st.conv_bytes, is_export);
				if (rc != 0)
					return rc;
			}
			if (st.s_bytes > 0u && st.delta_s) {
				rc = copy_vram_and_shared(st.delta_s, info,
							  byte_offset + st.conv_bytes, st.s_bytes,
							  is_export);
				if (rc != 0)
					return rc;
			}
		}

		return sync();
	}

	/* ------------------------------------------------------------------ */
	/* Member fields                                                      */
	/* ------------------------------------------------------------------ */

	const HipApi               *hip_ = nullptr;
	std::string                 device_name_;
	struct cinder_metal_hip_fns hip_alloc_fns_{};

	hipModule_t module_    = nullptr;
	hipStream_t stream_    = nullptr;
	hipEvent_t  sync_ev_   = nullptr;
	void       *dummy_buf_ = nullptr;

	/* Resolved HSACO kernel functions */
	hipFunction_t fn_embed_       = nullptr;
	hipFunction_t fn_rmsnorm_     = nullptr;
	hipFunction_t fn_matmul_f32_  = nullptr;
	hipFunction_t fn_matmul_f16_  = nullptr;
	hipFunction_t fn_matmul_bf16_ = nullptr;
	hipFunction_t fn_matmul_q8_0_ = nullptr;
	hipFunction_t fn_matmul_q4_k_ = nullptr;
	hipFunction_t fn_matmul_q5_k_ = nullptr;
	hipFunction_t fn_matmul_q6_k_ = nullptr;
	hipFunction_t fn_split_q_     = nullptr;
	hipFunction_t fn_rope_        = nullptr;
	hipFunction_t fn_kv_write_    = nullptr;
	hipFunction_t fn_gqa_attn_    = nullptr;
	hipFunction_t fn_swiglu_      = nullptr;
	hipFunction_t fn_add_res_     = nullptr;
	hipFunction_t fn_conv1d_      = nullptr;
	hipFunction_t fn_deltanet_    = nullptr;
	hipFunction_t fn_pack_f16_    = nullptr;
	hipFunction_t fn_unpack_f16_  = nullptr;

	/* Model metadata & layer range */
	ModelConfig cfg_;
	uint32_t    layer_start_     = 0u;
	uint32_t    layer_end_       = 0u;
	uint32_t    max_seq_len_     = 0u;
	bool        has_embed_       = false;
	bool        has_head_        = false;
	bool        has_any_full_    = false;
	bool        has_any_linear_  = false;
	bool        has_any_gate_    = false;
	bool        lm_head_aliased_ = false;

	/* VRAM weights & states */
	HipWeight                    token_embd_;
	HipWeight                    lm_head_;
	void                        *output_norm_w_ = nullptr;
	std::vector<HipLayerWeights> layers_;
	std::vector<HipLayerState>   states_;

	/* Dynamic VRAM scratch buffers */
	uint32_t             scratch_tokens_    = 0u;
	size_t               logits_cap_        = 0u;
	size_t               wire_f16_cap_      = 0u;
	bool                 token_ids_pending_ = false;
	std::vector<int32_t> host_token_ids_;
	void                *token_ids_buf_     = nullptr;
	void                *hidden_buf_        = nullptr;
	void                *x_norm_buf_        = nullptr;
	void                *proj_buf_          = nullptr;
	void                *q_raw_buf_         = nullptr;
	void                *q_buf_             = nullptr;
	void                *gate_buf_          = nullptr;
	void                *k_buf_             = nullptr;
	void                *v_buf_             = nullptr;
	void                *attn_out_buf_      = nullptr;
	void                *lin_qkv_buf_       = nullptr;
	void                *lin_qkv_conv_buf_  = nullptr;
	void                *lin_z_buf_         = nullptr;
	void                *lin_a_buf_         = nullptr;
	void                *lin_b_buf_         = nullptr;
	void                *lin_y_buf_         = nullptr;
	void                *ffn_gate_buf_      = nullptr;
	void                *ffn_up_buf_        = nullptr;
	void                *logits_buf_        = nullptr;
	void                *wire_f16_buf_      = nullptr;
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
