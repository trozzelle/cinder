/*
 * Cinder: engine/audio_vlm_hip.cpp
 *
 * HipAudioVlmBackend: AMD Radeon AI PRO R9700 (gfx1201, Wave32) HIP 7 backend
 * for Audio-in-VLM encoders (Gemma 4 USM AudioConformer & Qwen2.5-Omni Audio
 * Tower). Dynamically resolves libamdhip64.dylib and r9700_ops.hsaco (honoring
 * CINDER_HIP_LIB / CINDER_HSACO), loads canonical audio_vlm.* weights via
 * audio_vlm_load_host_weights() (ADR 0002 compliant, zero WeightFormat::*
 * references), converts linear and Omni Conv1d weights to FP16 while keeping
 * norms, biases, Conv2d stem, causal depthwise Conv1d weights, positional
 * tables, and activations in FP32, and executes on an owned HIP stream via
 * engine/kernels/audio_vlm_ops.hip.
 */
#include "audio_vlm_backend.h"

#include "artifact_paths.h"
#include "audio_mel.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace cinder
{
namespace
{

using hipError_t = int;
using hipModule_t = void *;
using hipFunction_t = void *;
using hipStream_t = void *;
using hipEvent_t = void *;

constexpr hipError_t kHipSuccess = 0;
constexpr int kHipMemcpyHostToDevice = 1;
constexpr int kHipMemcpyDeviceToHost = 2;
constexpr unsigned int kHipStreamNonBlocking = 1u;
constexpr unsigned int kHipEventDisableTiming = 2u;
constexpr uint32_t kMaxAudioVlmHeadDim = 256u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint16_t f32_to_f16_bits(float v)
{
	return std::bit_cast<uint16_t>(static_cast<_Float16>(std::clamp(v, -65504.0f, 65504.0f)));
}

inline float softplus_f32(float x)
{
	return x > 20.0f ? x : std::log1pf(std::expf(x));
}

void build_sinusoidal_pos(int32_t min_rel, int32_t max_rel, uint32_t d_model,
                          std::vector<float> &out)
{
	const uint32_t n_pos = static_cast<uint32_t>(max_rel - min_rel + 1);
	out.assign(static_cast<size_t>(n_pos) * d_model, 0.0f);
	const uint32_t half = d_model / 2u;
	const double log_timescale =
		std::log(10000.0) / static_cast<double>(std::max(half, 1u) - 1u);
	for (uint32_t idx = 0u; idx < n_pos; ++idx) {
		const double pos = static_cast<double>(min_rel + static_cast<int32_t>(idx));
		float *row = out.data() + static_cast<size_t>(idx) * d_model;
		for (uint32_t i = 0u; i < half; ++i) {
			const double inv_t =
				(half > 1u) ? std::exp(-static_cast<double>(i) * log_timescale)
					    : 1.0;
			const double ang = pos * inv_t;
			row[i] = static_cast<float>(std::sin(ang));
			row[half + i] = static_cast<float>(std::cos(ang));
		}
	}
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

template <typename FnPtr> bool load_sym(void *dl, const char *name, FnPtr &out)
{
	void *sym = dlsym(dl, name);
	if (!sym) {
		std::fprintf(stderr, "HipAudioVlmBackend: missing symbol '%s'\n", name);
		out = nullptr;
		return false;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

struct DevLinear {
	void *w = nullptr; /* FP16 [out_dim, in_dim] */
	void *b = nullptr; /* optional FP32 [out_dim] */
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	bool has_clip = false;
	float imin = -std::numeric_limits<float>::infinity();
	float imax = std::numeric_limits<float>::infinity();
	float omin = -std::numeric_limits<float>::infinity();
	float omax = std::numeric_limits<float>::infinity();
};

struct DevConv2d {
	void *w = nullptr; /* FP32 [out_ch, in_ch, kh, kw] */
	void *b = nullptr; /* optional FP32 [out_ch] */
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t kh = 3u;
	uint32_t kw = 3u;
	uint32_t stride = 2u;
	uint32_t pad = 1u;
};

struct DevGemma4Layer {
	void *ff1_pre_ln = nullptr;
	DevLinear ff1_l1;
	DevLinear ff1_l2;
	void *ff1_post_ln = nullptr;

	void *norm_pre_attn = nullptr;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear post_proj;
	DevLinear rel_k_proj;
	void *q_scale = nullptr;
	void *norm_post_attn = nullptr;

	void *lconv_pre_ln = nullptr;
	DevLinear lconv_start;
	void *lconv_dw_w = nullptr;
	void *lconv_norm = nullptr;
	DevLinear lconv_end;

	void *ff2_pre_ln = nullptr;
	DevLinear ff2_l1;
	DevLinear ff2_l2;
	void *ff2_post_ln = nullptr;

	void *norm_out = nullptr;
};

struct DevOmniLayer {
	void *ln1_w = nullptr;
	void *ln1_b = nullptr;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear o_proj;
	void *ln2_w = nullptr;
	void *ln2_b = nullptr;
	DevLinear fc1;
	DevLinear fc2;
};

struct ScratchSlot {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipAudioVlmBackend final : public AudioVlmBackend
{
public:
	~HipAudioVlmBackend() override
	{
		unload();
	}

	const char *device_name() const override
	{
		return "hip";
	}

	size_t memory_bytes() const override
	{
		return weight_bytes_ + scratch_bytes_;
	}

	int init(const ModelStore &store, const AudioVlmConfig &cfg,
	         std::string *err = nullptr) override
	{
		unload();
		if (!cfg.enabled() || !cfg.valid()) {
			set_err(err, "HipAudioVlmBackend: invalid AudioVlmConfig");
			return -EINVAL;
		}
		if (cfg.head_dim == 0u || cfg.head_dim > kMaxAudioVlmHeadDim) {
			set_err(err, "HipAudioVlmBackend: head_dim exceeds HIP kernel bound (256)");
			return -EINVAL;
		}

		AudioVlmHostWeights w;
		int rc = audio_vlm_load_host_weights(store, cfg, w, err);
		if (rc != 0)
			return rc;

		rc = init_runtime(err);
		if (rc == 0) {
			cfg_ = cfg;
			rc = upload_weights(w, err);
		}
		if (rc != 0) {
			unload();
			return rc;
		}
		ready_ = true;
		return 0;
	}

	void unload() override
	{
		if (api_.dl && api_.hipFree) {
			if (stream_ && event_)
				(void)sync();
			for (void *p : weight_allocs_)
				(void)api_.hipFree(p);
			free_scratch();
			if (dummy_) {
				(void)api_.hipFree(dummy_);
				dummy_ = nullptr;
			}
		}
		weight_allocs_.clear();
		if (api_.dl) {
			if (module_)
				(void)api_.hipModuleUnload(module_);
			if (event_)
				(void)api_.hipEventDestroy(event_);
			if (stream_)
				(void)api_.hipStreamDestroy(stream_);
			dlclose(api_.dl);
		}
		api_ = Api{};
		module_ = nullptr;
		stream_ = nullptr;
		event_ = nullptr;
		fn_ = Fns{};
		cfg_ = AudioVlmConfig{};
		ready_ = false;
		weight_bytes_ = 0u;
		scratch_bytes_ = 0u;
		sub_conv0_ = DevConv2d{};
		sub_norm0_ = nullptr;
		sub_conv1_ = DevConv2d{};
		sub_norm1_ = nullptr;
		sub_in_proj_ = DevLinear{};
		gemma4_layers_.clear();
		gemma4_out_proj_ = DevLinear{};
		gemma4_embed_proj_ = DevLinear{};
		rel_sin_ = nullptr;
		omni_conv1_w_ = nullptr;
		omni_conv1_b_ = nullptr;
		omni_conv2_w_ = nullptr;
		omni_conv2_b_ = nullptr;
		omni_layers_.clear();
		omni_ln_post_w_ = nullptr;
		omni_ln_post_b_ = nullptr;
		omni_proj1_ = DevLinear{};
		omni_proj2_ = DevLinear{};
	}

	int encode(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	           std::string *err = nullptr) override
	{
		out = AudioVlmOutput();
		if (!ready_) {
			set_err(err, "HipAudioVlmBackend: not initialized");
			return -EINVAL;
		}
		if (!pcm_16k || n_samples == 0u) {
			set_err(err, "HipAudioVlmBackend: empty PCM buffer");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n_samples; ++i) {
			if (!std::isfinite(pcm_16k[i])) {
				set_err(err, "HipAudioVlmBackend: non-finite PCM sample");
				return -EINVAL;
			}
		}
		if (cfg_.arch == AudioVlmArch::Gemma4Conformer)
			return encode_gemma4(pcm_16k, n_samples, out, err);
		if (cfg_.arch == AudioVlmArch::Qwen25Omni)
			return encode_qwen25_omni(pcm_16k, n_samples, out, err);
		set_err(err, "HipAudioVlmBackend: unsupported AudioVlmArch");
		return -ENOTSUP;
	}

private:
	struct Api {
		void *dl = nullptr;
		hipError_t (*hipInit)(unsigned int) = nullptr;
		hipError_t (*hipGetDeviceCount)(int *) = nullptr;
		hipError_t (*hipSetDevice)(int) = nullptr;
		hipError_t (*hipDeviceGetName)(char *, int, int) = nullptr;
		hipError_t (*hipMalloc)(void **, size_t) = nullptr;
		hipError_t (*hipFree)(void *) = nullptr;
		hipError_t (*hipMemcpyAsync)(void *, const void *, size_t, int,
		                             hipStream_t) = nullptr;
		hipError_t (*hipMemsetAsync)(void *, int, size_t, hipStream_t) = nullptr;
		hipError_t (*hipModuleLoadData)(hipModule_t *, const void *) = nullptr;
		hipError_t (*hipModuleUnload)(hipModule_t) = nullptr;
		hipError_t (*hipModuleGetFunction)(hipFunction_t *, hipModule_t,
		                                   const char *) = nullptr;
		hipError_t (*hipModuleLaunchKernel)(hipFunction_t, unsigned int, unsigned int,
		                                    unsigned int, unsigned int, unsigned int,
		                                    unsigned int, unsigned int, hipStream_t,
		                                    void **, void **) = nullptr;
		hipError_t (*hipStreamCreateWithFlags)(hipStream_t *, unsigned int) = nullptr;
		hipError_t (*hipStreamDestroy)(hipStream_t) = nullptr;
		hipError_t (*hipEventCreateWithFlags)(hipEvent_t *, unsigned int) = nullptr;
		hipError_t (*hipEventDestroy)(hipEvent_t) = nullptr;
		hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t) = nullptr;
		hipError_t (*hipEventSynchronize)(hipEvent_t) = nullptr;
	};

	struct Fns {
		hipFunction_t conv2d = nullptr;
		hipFunction_t flatten = nullptr;
		hipFunction_t rmsnorm = nullptr;
		hipFunction_t layernorm = nullptr;
		hipFunction_t gemm = nullptr;
		hipFunction_t rel_attn = nullptr;
		hipFunction_t glu = nullptr;
		hipFunction_t dw_conv = nullptr;
		hipFunction_t omni_conv = nullptr;
		hipFunction_t full_mha = nullptr;
		hipFunction_t avgpool = nullptr;
	};

	std::string resolve_lib_path() const
	{
		if (std::string env = engine::resolve_env_hip_lib(); !env.empty())
			return env;
		if (std::string rel = engine::first_readable(
			    engine::hip_lib_candidates(engine::executable_dir()));
		    !rel.empty()) {
			return rel;
		}
		const char *macrdna_home = std::getenv("MACRDNA_HOME");
		const char *home = std::getenv("HOME");
		return engine::first_readable(engine::macrdna_hip_lib_candidates(
			macrdna_home ? macrdna_home : "", home ? home : ""));
	}

	std::string resolve_code_path() const
	{
		if (const char *env = std::getenv("CINDER_HSACO"); env && env[0] != '\0')
			return std::string(env);
		return engine::first_readable(engine::hsaco_candidates(engine::executable_dir()));
	}

	int init_runtime(std::string *err)
	{
		const std::string lib = resolve_lib_path();
		if (lib.empty()) {
			set_err(err, "HipAudioVlmBackend: could not locate libamdhip64.dylib (set "
			             "CINDER_HIP_LIB)");
			return -ENODEV;
		}
		void *dl = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		if (!dl) {
			set_err(err,
			        std::string("HipAudioVlmBackend: dlopen failed: ") + dlerror());
			return -ENODEV;
		}
		Api a{};
		a.dl = dl;
		bool ok = true;
		ok &= load_sym(dl, "hipInit", a.hipInit);
		ok &= load_sym(dl, "hipGetDeviceCount", a.hipGetDeviceCount);
		ok &= load_sym(dl, "hipSetDevice", a.hipSetDevice);
		ok &= load_sym(dl, "hipDeviceGetName", a.hipDeviceGetName);
		ok &= load_sym(dl, "hipMalloc", a.hipMalloc);
		ok &= load_sym(dl, "hipFree", a.hipFree);
		ok &= load_sym(dl, "hipMemcpyAsync", a.hipMemcpyAsync);
		ok &= load_sym(dl, "hipMemsetAsync", a.hipMemsetAsync);
		ok &= load_sym(dl, "hipModuleLoadData", a.hipModuleLoadData);
		ok &= load_sym(dl, "hipModuleUnload", a.hipModuleUnload);
		ok &= load_sym(dl, "hipModuleGetFunction", a.hipModuleGetFunction);
		ok &= load_sym(dl, "hipModuleLaunchKernel", a.hipModuleLaunchKernel);
		ok &= load_sym(dl, "hipStreamCreateWithFlags", a.hipStreamCreateWithFlags);
		ok &= load_sym(dl, "hipStreamDestroy", a.hipStreamDestroy);
		ok &= load_sym(dl, "hipEventCreateWithFlags", a.hipEventCreateWithFlags);
		ok &= load_sym(dl, "hipEventDestroy", a.hipEventDestroy);
		ok &= load_sym(dl, "hipEventRecord", a.hipEventRecord);
		ok &= load_sym(dl, "hipEventSynchronize", a.hipEventSynchronize);
		if (!ok) {
			dlclose(dl);
			set_err(err, "HipAudioVlmBackend: HIP runtime missing required symbols");
			return -ENOSYS;
		}
		api_ = a;

		int count = 0;
		if (api_.hipInit(0u) != kHipSuccess ||
		    api_.hipGetDeviceCount(&count) != kHipSuccess || count < 1) {
			set_err(err, "HipAudioVlmBackend: no HIP device available");
			return -ENODEV;
		}
		if (api_.hipSetDevice(0) != kHipSuccess) {
			set_err(err, "HipAudioVlmBackend: hipSetDevice(0) failed");
			return -EIO;
		}
		char name[128] = {};
		(void)api_.hipDeviceGetName(name, static_cast<int>(sizeof(name)), 0);
		if (api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking) != kHipSuccess ||
		    !stream_ ||
		    api_.hipEventCreateWithFlags(&event_, kHipEventDisableTiming) != kHipSuccess ||
		    !event_) {
			set_err(err, "HipAudioVlmBackend: stream / event creation failed");
			return -EIO;
		}

		const std::string code = resolve_code_path();
		if (code.empty()) {
			set_err(err, "HipAudioVlmBackend: could not locate r9700_ops.hsaco (set "
			             "CINDER_HSACO)");
			return -ENOENT;
		}
		std::vector<uint8_t> bytes;
		if (!read_binary_file(code, bytes)) {
			set_err(err,
			        "HipAudioVlmBackend: failed reading code object '" + code + "'");
			return -ENOENT;
		}
		const bool is_elf = bytes.size() >= 64u && bytes[0] == 0x7Fu && bytes[1] == 'E' &&
		                    bytes[2] == 'L' && bytes[3] == 'F';
		const bool is_bundle =
			bytes.size() >= 64u &&
			std::memcmp(bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		if (!is_elf && !is_bundle) {
			set_err(err,
			        "HipAudioVlmBackend: invalid code-object header in '" + code + "'");
			return -EINVAL;
		}
		if (api_.hipModuleLoadData(&module_, bytes.data()) != kHipSuccess || !module_) {
			set_err(err, "HipAudioVlmBackend: module load failed for '" + code + "'");
			return -EINVAL;
		}

		struct Spec {
			const char *name;
			hipFunction_t Fns::*slot;
		};
		static const Spec kSpecs[] = {
			{"audio_vlm_conv2d_rmsnorm_relu_f32", &Fns::conv2d},
			{"audio_vlm_flatten_chw_to_tfc_f32", &Fns::flatten},
			{"audio_vlm_rmsnorm_f32", &Fns::rmsnorm},
			{"audio_vlm_layernorm_f32", &Fns::layernorm},
			{"audio_vlm_clipped_gemm_f16", &Fns::gemm},
			{"audio_vlm_gemma4_rel_attn_f32", &Fns::rel_attn},
			{"audio_vlm_glu_f32", &Fns::glu},
			{"audio_vlm_causal_dw_conv1d_f32", &Fns::dw_conv},
			{"audio_vlm_omni_conv1d_gelu_f16", &Fns::omni_conv},
			{"audio_vlm_full_mha_f32", &Fns::full_mha},
			{"audio_vlm_avgpool1d_k2_f32", &Fns::avgpool},
		};
		for (const auto &spec : kSpecs) {
			hipFunction_t &fn = fn_.*(spec.slot);
			if (api_.hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess ||
			    !fn) {
				set_err(err, std::string("HipAudioVlmBackend: code object missing "
				                         "kernel '") +
				                     spec.name + "'");
				return -EINVAL;
			}
		}

		if (api_.hipMalloc(&dummy_, 64u) != kHipSuccess || !dummy_) {
			set_err(err, "HipAudioVlmBackend: dummy buffer allocation failed");
			return -ENOMEM;
		}
		if (api_.hipMemsetAsync(dummy_, 0, 64u, stream_) != kHipSuccess || sync() != 0) {
			set_err(err, "HipAudioVlmBackend: dummy buffer zero failed");
			return -EIO;
		}
		return 0;
	}

	int sync() const
	{
		if (api_.hipEventRecord(event_, stream_) != kHipSuccess)
			return -EIO;
		if (api_.hipEventSynchronize(event_) != kHipSuccess)
			return -EIO;
		return 0;
	}

	void *alloc_weight(size_t bytes)
	{
		void *p = nullptr;
		const size_t sz = std::max<size_t>(bytes, 16u);
		if (api_.hipMalloc(&p, sz) != kHipSuccess || !p)
			return nullptr;
		weight_allocs_.push_back(p);
		weight_bytes_ += sz;
		return p;
	}

	int upload_bytes(void *dst, const void *src, size_t bytes)
	{
		if (bytes == 0u)
			return 0;
		if (api_.hipMemcpyAsync(dst, src, bytes, kHipMemcpyHostToDevice, stream_) !=
		    kHipSuccess) {
			return -EIO;
		}
		return sync();
	}

	int upload_f32(const std::vector<float> &v, void *&out, std::string *err, const char *what)
	{
		out = nullptr;
		if (v.empty())
			return 0;
		const size_t bytes = v.size() * sizeof(float);
		out = alloc_weight(bytes);
		if (!out) {
			set_err(err,
			        std::string("HipAudioVlmBackend: hipMalloc failed for ") + what);
			return -ENOMEM;
		}
		const int rc = upload_bytes(out, v.data(), bytes);
		if (rc != 0)
			set_err(err, std::string("HipAudioVlmBackend: upload failed for ") + what);
		return rc;
	}

	int upload_f16(const std::vector<float> &v, void *&out, std::string *err, const char *what)
	{
		out = nullptr;
		if (v.empty())
			return 0;
		std::vector<uint16_t> h(v.size());
		for (size_t i = 0u; i < v.size(); ++i)
			h[i] = f32_to_f16_bits(v[i]);
		const size_t bytes = h.size() * sizeof(uint16_t);
		out = alloc_weight(bytes);
		if (!out) {
			set_err(err,
			        std::string("HipAudioVlmBackend: hipMalloc failed for ") + what);
			return -ENOMEM;
		}
		const int rc = upload_bytes(out, h.data(), bytes);
		if (rc != 0)
			set_err(err, std::string("HipAudioVlmBackend: upload failed for ") + what);
		return rc;
	}

	int upload_linear(const AudioVlmClippedLinear &src, DevLinear &dst, std::string *err,
	                  const char *what)
	{
		dst = DevLinear{};
		dst.out_dim = src.out_dim;
		dst.in_dim = src.in_dim;
		dst.has_clip = src.has_clip;
		dst.imin = src.input_min;
		dst.imax = src.input_max;
		dst.omin = src.output_min;
		dst.omax = src.output_max;
		int rc = upload_f16(src.weight, dst.w, err, what);
		if (rc == 0 && !src.bias.empty())
			rc = upload_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_conv2d(const AudioVlmConv2dF32 &src, DevConv2d &dst, std::string *err,
	                  const char *what)
	{
		dst = DevConv2d{};
		dst.out_ch = src.out_ch;
		dst.in_ch = src.in_ch;
		dst.kh = src.kh;
		dst.kw = src.kw;
		dst.stride = src.stride;
		dst.pad = src.pad;
		int rc = upload_f32(src.weight, dst.w, err, what);
		if (rc == 0 && !src.bias.empty())
			rc = upload_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_weights(const AudioVlmHostWeights &w, std::string *err)
	{
		int rc = 0;
		if (cfg_.arch == AudioVlmArch::Gemma4Conformer) {
			if ((rc = upload_conv2d(w.sub_conv0, sub_conv0_, err, "sub_conv0")) != 0 ||
			    (rc = upload_f32(w.sub_norm0, sub_norm0_, err, "sub_norm0")) != 0 ||
			    (rc = upload_conv2d(w.sub_conv1, sub_conv1_, err, "sub_conv1")) != 0 ||
			    (rc = upload_f32(w.sub_norm1, sub_norm1_, err, "sub_norm1")) != 0 ||
			    (rc = upload_linear(w.sub_in_proj, sub_in_proj_, err, "sub_in_proj")) !=
			            0) {
				return rc;
			}
			const float inv_ln2_sqrt_d =
				1.0f /
				(std::sqrt(static_cast<float>(cfg_.head_dim)) * std::log(2.0f));
			gemma4_layers_.resize(cfg_.num_hidden_layers);
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				const auto &sl = w.gemma4_layers[l];
				auto &dl = gemma4_layers_[l];
				std::vector<float> qs(cfg_.head_dim);
				for (uint32_t d = 0u; d < cfg_.head_dim; ++d)
					qs[d] = softplus_f32(sl.per_dim_scale[d]) * inv_ln2_sqrt_d;
				if ((rc = upload_f32(sl.ff1_pre_ln, dl.ff1_pre_ln, err,
				                     "ff1_pre_ln")) != 0 ||
				    (rc = upload_linear(sl.ff1_l1, dl.ff1_l1, err, "ff1_l1")) !=
				            0 ||
				    (rc = upload_linear(sl.ff1_l2, dl.ff1_l2, err, "ff1_l2")) !=
				            0 ||
				    (rc = upload_f32(sl.ff1_post_ln, dl.ff1_post_ln, err,
				                     "ff1_post_ln")) != 0 ||
				    (rc = upload_f32(sl.norm_pre_attn, dl.norm_pre_attn, err,
				                     "norm_pre_attn")) != 0 ||
				    (rc = upload_linear(sl.q_proj, dl.q_proj, err, "q_proj")) !=
				            0 ||
				    (rc = upload_linear(sl.k_proj, dl.k_proj, err, "k_proj")) !=
				            0 ||
				    (rc = upload_linear(sl.v_proj, dl.v_proj, err, "v_proj")) !=
				            0 ||
				    (rc = upload_linear(sl.post_proj, dl.post_proj, err,
				                        "post_proj")) != 0 ||
				    (rc = upload_linear(sl.rel_k_proj, dl.rel_k_proj, err,
				                        "rel_k_proj")) != 0 ||
				    (rc = upload_f32(qs, dl.q_scale, err, "q_scale")) != 0 ||
				    (rc = upload_f32(sl.norm_post_attn, dl.norm_post_attn, err,
				                     "norm_post_attn")) != 0 ||
				    (rc = upload_f32(sl.lconv_pre_ln, dl.lconv_pre_ln, err,
				                     "lconv_pre_ln")) != 0 ||
				    (rc = upload_linear(sl.lconv_start, dl.lconv_start, err,
				                        "lconv_start")) != 0 ||
				    (rc = upload_f32(sl.lconv_dw_w, dl.lconv_dw_w, err,
				                     "lconv_dw_w")) != 0 ||
				    (rc = upload_f32(sl.lconv_norm, dl.lconv_norm, err,
				                     "lconv_norm")) != 0 ||
				    (rc = upload_linear(sl.lconv_end, dl.lconv_end, err,
				                        "lconv_end")) != 0 ||
				    (rc = upload_f32(sl.ff2_pre_ln, dl.ff2_pre_ln, err,
				                     "ff2_pre_ln")) != 0 ||
				    (rc = upload_linear(sl.ff2_l1, dl.ff2_l1, err, "ff2_l1")) !=
				            0 ||
				    (rc = upload_linear(sl.ff2_l2, dl.ff2_l2, err, "ff2_l2")) !=
				            0 ||
				    (rc = upload_f32(sl.ff2_post_ln, dl.ff2_post_ln, err,
				                     "ff2_post_ln")) != 0 ||
				    (rc = upload_f32(sl.norm_out, dl.norm_out, err, "norm_out")) !=
				            0) {
					return rc;
				}
			}
			if ((rc = upload_linear(w.gemma4_out_proj, gemma4_out_proj_, err,
			                        "output_proj")) != 0 ||
			    (rc = upload_linear(w.gemma4_embed_proj, gemma4_embed_proj_, err,
			                        "embed_projection")) != 0) {
				return rc;
			}
			max_left_ = static_cast<int32_t>(cfg_.attention_context_left +
			                                 cfg_.attention_chunk_size);
			max_right_ = static_cast<int32_t>(cfg_.attention_context_right +
			                                  cfg_.attention_chunk_size);
			n_rel_ = static_cast<uint32_t>(max_left_ + max_right_ + 1);
			std::vector<float> rel_sin;
			build_sinusoidal_pos(-max_right_, max_left_, cfg_.hidden_size, rel_sin);
			return upload_f32(rel_sin, rel_sin_, err, "rel_sin");
		}

		if (cfg_.arch == AudioVlmArch::Qwen25Omni) {
			if ((rc = upload_f16(w.omni_conv1_w, omni_conv1_w_, err, "conv1.w")) != 0 ||
			    (rc = upload_f32(w.omni_conv1_b, omni_conv1_b_, err, "conv1.b")) != 0 ||
			    (rc = upload_f16(w.omni_conv2_w, omni_conv2_w_, err, "conv2.w")) != 0 ||
			    (rc = upload_f32(w.omni_conv2_b, omni_conv2_b_, err, "conv2.b")) != 0) {
				return rc;
			}
			omni_layers_.resize(cfg_.num_hidden_layers);
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				const auto &sl = w.omni_layers[l];
				auto &dl = omni_layers_[l];
				if ((rc = upload_f32(sl.ln1_w, dl.ln1_w, err, "ln1.w")) != 0 ||
				    (rc = upload_f32(sl.ln1_b, dl.ln1_b, err, "ln1.b")) != 0 ||
				    (rc = upload_linear(sl.q_proj, dl.q_proj, err, "q_proj")) !=
				            0 ||
				    (rc = upload_linear(sl.k_proj, dl.k_proj, err, "k_proj")) !=
				            0 ||
				    (rc = upload_linear(sl.v_proj, dl.v_proj, err, "v_proj")) !=
				            0 ||
				    (rc = upload_linear(sl.o_proj, dl.o_proj, err, "o_proj")) !=
				            0 ||
				    (rc = upload_f32(sl.ln2_w, dl.ln2_w, err, "ln2.w")) != 0 ||
				    (rc = upload_f32(sl.ln2_b, dl.ln2_b, err, "ln2.b")) != 0 ||
				    (rc = upload_linear(sl.fc1, dl.fc1, err, "fc1")) != 0 ||
				    (rc = upload_linear(sl.fc2, dl.fc2, err, "fc2")) != 0) {
					return rc;
				}
			}
			if ((rc = upload_f32(w.omni_ln_post_w, omni_ln_post_w_, err,
			                     "ln_post.w")) != 0 ||
			    (rc = upload_f32(w.omni_ln_post_b, omni_ln_post_b_, err,
			                     "ln_post.b")) != 0 ||
			    (rc = upload_linear(w.omni_proj1, omni_proj1_, err, "proj1")) != 0 ||
			    (rc = upload_linear(w.omni_proj2, omni_proj2_, err, "proj2")) != 0) {
				return rc;
			}
			return 0;
		}
		return -ENOTSUP;
	}

	void *ensure_slot(ScratchSlot &s, size_t bytes)
	{
		if (s.p != nullptr && s.cap >= bytes)
			return s.p;
		if (s.p != nullptr) {
			(void)api_.hipFree(s.p);
			scratch_bytes_ -= s.cap;
			s.p = nullptr;
			s.cap = 0u;
		}
		const size_t sz = std::max<size_t>(bytes, 16u);
		void *p = nullptr;
		if (api_.hipMalloc(&p, sz) != kHipSuccess || !p)
			return nullptr;
		s.p = p;
		s.cap = sz;
		scratch_bytes_ += sz;
		return s.p;
	}

	void free_slot(ScratchSlot &s)
	{
		if (s.p != nullptr) {
			(void)api_.hipFree(s.p);
			s.p = nullptr;
			s.cap = 0u;
		}
	}

	void free_scratch()
	{
		free_slot(s_mel_);
		free_slot(s_c0_);
		free_slot(s_c1_);
		free_slot(s_flat_);
		free_slot(s_x_);
		free_slot(s_norm_);
		free_slot(s_ff_mid_);
		free_slot(s_ff_out_);
		free_slot(s_q_);
		free_slot(s_k_);
		free_slot(s_v_);
		free_slot(s_rel_k_);
		free_slot(s_attn_);
		free_slot(s_lc_start_);
		free_slot(s_lc_glu_);
		free_slot(s_lc_dw_);
		free_slot(s_mid_proj_);
		free_slot(s_out_);
		free_slot(s_pos_);
		scratch_bytes_ = 0u;
	}

	int launch(hipFunction_t fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
	           unsigned by, unsigned bz, void **params)
	{
		if (api_.hipModuleLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0u, stream_, params,
		                               nullptr) != kHipSuccess) {
			return -EIO;
		}
		return 0;
	}

	int run_gemm(void *X, uint32_t M, const DevLinear &lin, void *res, void *Y, uint32_t act,
	             bool add_res)
	{
		void *b_ptr = lin.b ? lin.b : dummy_;
		void *r_ptr = res ? res : dummy_;
		uint32_t N = lin.out_dim;
		uint32_t K = lin.in_dim;
		uint32_t flags = (lin.b ? 1u : 0u) | (lin.has_clip ? 2u : 0u) |
		                 (add_res ? 4u : 0u) | ((act & 3u) << 3);
		float imin = lin.imin, imax = lin.imax, omin = lin.omin, omax = lin.omax;
		void *w_ptr = lin.w;
		void *args[] = {&X, &w_ptr, &b_ptr, &r_ptr, &Y,    &M,   &N,
		                &K, &flags, &imin,  &imax,  &omin, &omax};
		return launch(fn_.gemm, (N + 31u) / 32u, (M + 31u) / 32u, 1u, 16u, 16u, 1u, args);
	}

	int run_rmsnorm(void *X, uint32_t rows, uint32_t dim, void *W, void *res_in, void *Y,
	                float res_scale, uint32_t flags)
	{
		void *r_ptr = res_in ? res_in : dummy_;
		float eps = cfg_.rms_norm_eps;
		void *args[] = {&X, &W, &r_ptr, &Y, &rows, &dim, &eps, &res_scale, &flags};
		return launch(fn_.rmsnorm, rows, 1u, 1u, 256u, 1u, 1u, args);
	}

	int run_layernorm(void *X, uint32_t rows, uint32_t dim, void *W, void *B, void *Y,
	                  float eps)
	{
		void *b_ptr = B ? B : dummy_;
		uint32_t has_bias = B ? 1u : 0u;
		void *args[] = {&X, &W, &b_ptr, &Y, &rows, &dim, &eps, &has_bias};
		return launch(fn_.layernorm, rows, 1u, 1u, 256u, 1u, 1u, args);
	}

	int run_conv2d(void *in_chw, uint32_t in_h, uint32_t in_w, const DevConv2d &c, void *norm_w,
	               void *out_chw, uint32_t out_h, uint32_t out_w)
	{
		void *w_ptr = c.w;
		void *b_ptr = c.b ? c.b : dummy_;
		uint32_t in_ch = c.in_ch, out_ch = c.out_ch, kh = c.kh, kw = c.kw;
		uint32_t stride = c.stride, pad = c.pad;
		uint32_t has_bias = c.b ? 1u : 0u;
		float eps = cfg_.rms_norm_eps;
		void *args[] = {&in_chw, &w_ptr,  &b_ptr,  &norm_w,   &out_chw, &in_ch,
		                &in_h,   &in_w,   &out_ch, &out_h,    &out_w,   &kh,
		                &kw,     &stride, &pad,    &has_bias, &eps};
		return launch(fn_.conv2d, out_h * out_w, 1u, 1u, 128u, 1u, 1u, args);
	}

	int encode_gemma4(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	                  std::string *err)
	{
		std::vector<float> mel_tf;
		uint32_t n_frames = 0u;
		int rc = audio_compute_gemma4_mel(pcm_16k, n_samples, cfg_.sample_rate, cfg_.n_mels,
		                                  cfg_.n_fft, cfg_.win_length, cfg_.hop_length,
		                                  cfg_.f_min_hz, cfg_.f_max_hz, mel_tf, n_frames,
		                                  err);
		if (rc != 0)
			return rc;

		const uint32_t t1 =
			(n_frames + 2u * sub_conv0_.pad - sub_conv0_.kh) / sub_conv0_.stride + 1u;
		const uint32_t f1 =
			(cfg_.n_mels + 2u * sub_conv0_.pad - sub_conv0_.kw) / sub_conv0_.stride +
			1u;
		const uint32_t t2_raw =
			(t1 + 2u * sub_conv1_.pad - sub_conv1_.kh) / sub_conv1_.stride + 1u;
		const uint32_t f2 =
			(f1 + 2u * sub_conv1_.pad - sub_conv1_.kw) / sub_conv1_.stride + 1u;
		const uint32_t t2 = (cfg_.max_soft_tokens > 0u && t2_raw > cfg_.max_soft_tokens)
		                            ? cfg_.max_soft_tokens
		                            : t2_raw;

		const uint32_t H = cfg_.hidden_size;
		const uint32_t inter = cfg_.intermediate_size;
		const uint32_t C1 = sub_conv1_.out_ch;
		const uint32_t flat_dim = f2 * C1;
		const size_t x_bytes = static_cast<size_t>(t2) * H * sizeof(float);
		const size_t out_bytes =
			static_cast<size_t>(t2) * cfg_.out_hidden_size * sizeof(float);

		void *d_mel = ensure_slot(s_mel_, mel_tf.size() * sizeof(float));
		void *d_c0 = ensure_slot(s_c0_, static_cast<size_t>(sub_conv0_.out_ch) * t1 * f1 *
		                                        sizeof(float));
		void *d_c1 =
			ensure_slot(s_c1_, static_cast<size_t>(C1) * t2_raw * f2 * sizeof(float));
		void *d_flat =
			ensure_slot(s_flat_, static_cast<size_t>(t2) * flat_dim * sizeof(float));
		void *d_x = ensure_slot(s_x_, x_bytes);
		void *d_norm = ensure_slot(s_norm_, x_bytes);
		void *d_ff_mid =
			ensure_slot(s_ff_mid_, static_cast<size_t>(t2) * inter * sizeof(float));
		void *d_ff_out = ensure_slot(s_ff_out_, x_bytes);
		void *d_q = ensure_slot(s_q_, x_bytes);
		void *d_k = ensure_slot(s_k_, x_bytes);
		void *d_v = ensure_slot(s_v_, x_bytes);
		void *d_rel_k =
			ensure_slot(s_rel_k_, static_cast<size_t>(n_rel_) * H * sizeof(float));
		void *d_attn = ensure_slot(s_attn_, x_bytes);
		void *d_lc_start = ensure_slot(s_lc_start_, x_bytes * 2u);
		void *d_lc_glu = ensure_slot(s_lc_glu_, x_bytes);
		void *d_lc_dw = ensure_slot(s_lc_dw_, x_bytes);
		void *d_mid_proj =
			ensure_slot(s_mid_proj_, static_cast<size_t>(t2) * cfg_.output_proj_dims *
		                                         sizeof(float));
		void *d_out = ensure_slot(s_out_, out_bytes);

		if (!d_mel || !d_c0 || !d_c1 || !d_flat || !d_x || !d_norm || !d_ff_mid ||
		    !d_ff_out || !d_q || !d_k || !d_v || !d_rel_k || !d_attn || !d_lc_start ||
		    !d_lc_glu || !d_lc_dw || !d_mid_proj || !d_out) {
			set_err(err, "HipAudioVlmBackend: scratch allocation failed");
			return -ENOMEM;
		}

		if (api_.hipMemcpyAsync(d_mel, mel_tf.data(), mel_tf.size() * sizeof(float),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess) {
			set_err(err, "HipAudioVlmBackend: mel H2D failed");
			return -EIO;
		}

		/* 1. Subsampling Conv2d stem */
		rc = run_conv2d(d_mel, n_frames, cfg_.n_mels, sub_conv0_, sub_norm0_, d_c0, t1, f1);
		if (rc == 0)
			rc = run_conv2d(d_c0, t1, f1, sub_conv1_, sub_norm1_, d_c1, t2_raw, f2);
		if (rc == 0) {
			uint32_t c1_v = C1, t2r_v = t2_raw, t2_v = t2, f2_v = f2;
			void *args[] = {&d_c1, &d_flat, &c1_v, &t2r_v, &t2_v, &f2_v};
			rc = launch(fn_.flatten, (t2 * flat_dim + 255u) / 256u, 1u, 1u, 256u, 1u,
			            1u, args);
		}
		if (rc == 0)
			rc = run_gemm(d_flat, t2, sub_in_proj_, nullptr, d_x, 0u, false);

		/* 2. Conformer layers */
		for (uint32_t l = 0u; rc == 0 && l < cfg_.num_hidden_layers; ++l) {
			const auto &lw = gemma4_layers_[l];

			/* 2a. FFN1 */
			rc = run_rmsnorm(d_x, t2, H, lw.ff1_pre_ln, nullptr, d_norm, 0.0f, 0u);
			if (rc == 0)
				rc = run_gemm(d_norm, t2, lw.ff1_l1, nullptr, d_ff_mid, 1u, false);
			if (rc == 0)
				rc = run_gemm(d_ff_mid, t2, lw.ff1_l2, nullptr, d_ff_out, 0u,
				              false);
			if (rc == 0)
				rc = run_rmsnorm(d_ff_out, t2, H, lw.ff1_post_ln, d_x, d_x,
				                 cfg_.residual_weight, 2u);

			/* 2b. Chunked local relative attention */
			if (rc == 0)
				rc = run_rmsnorm(d_x, t2, H, lw.norm_pre_attn, nullptr, d_norm,
				                 0.0f, 0u);
			if (rc == 0)
				rc = run_gemm(d_norm, t2, lw.q_proj, nullptr, d_q, 0u, false);
			if (rc == 0)
				rc = run_gemm(d_norm, t2, lw.k_proj, nullptr, d_k, 0u, false);
			if (rc == 0)
				rc = run_gemm(d_norm, t2, lw.v_proj, nullptr, d_v, 0u, false);
			if (rc == 0)
				rc = run_gemm(rel_sin_, n_rel_, lw.rel_k_proj, nullptr, d_rel_k, 0u,
				              false);
			if (rc == 0) {
				void *qs = lw.q_scale;
				uint32_t t_v = t2, nh = cfg_.num_attention_heads,
					 hd = cfg_.head_dim, nr = n_rel_;
				uint32_t ch = cfg_.attention_chunk_size,
					 cl = cfg_.attention_context_left,
					 cr = cfg_.attention_context_right;
				int32_t mr = max_right_;
				float cap = cfg_.attention_logit_cap;
				void *args[] = {&d_q, &d_k, &d_v, &d_rel_k, &qs, &d_attn, &t_v, &nh,
				                &hd,  &nr,  &ch,  &cl,      &cr, &mr,     &cap};
				rc = launch(fn_.rel_attn, t2, nh, 1u, 128u, 1u, 1u, args);
			}
			if (rc == 0)
				rc = run_gemm(d_attn, t2, lw.post_proj, nullptr, d_ff_out, 0u,
				              false);
			if (rc == 0)
				rc = run_rmsnorm(d_ff_out, t2, H, lw.norm_post_attn, d_x, d_x, 1.0f,
				                 2u);

			/* 2c. Causal depthwise conv */
			if (rc == 0)
				rc = run_rmsnorm(d_x, t2, H, lw.lconv_pre_ln, nullptr, d_norm, 0.0f,
				                 0u);
			if (rc == 0)
				rc = run_gemm(d_norm, t2, lw.lconv_start, nullptr, d_lc_start, 0u,
				              false);
			if (rc == 0) {
				uint32_t t_v = t2, h_v = H;
				void *args[] = {&d_lc_start, &d_lc_glu, &t_v, &h_v};
				rc = launch(fn_.glu, (t2 * H + 255u) / 256u, 1u, 1u, 256u, 1u, 1u,
				            args);
			}
			if (rc == 0) {
				void *dw = lw.lconv_dw_w;
				uint32_t t_v = t2, h_v = H, k_v = cfg_.conv_kernel_size;
				void *args[] = {&d_lc_glu, &dw, &d_lc_dw, &t_v, &h_v, &k_v};
				rc = launch(fn_.dw_conv, (t2 * H + 255u) / 256u, 1u, 1u, 256u, 1u,
				            1u, args);
			}
			if (rc == 0)
				rc = run_rmsnorm(d_lc_dw, t2, H, lw.lconv_norm, nullptr, d_norm,
				                 0.0f, 1u);
			if (rc == 0)
				rc = run_gemm(d_norm, t2, lw.lconv_end, d_x, d_x, 0u, true);

			/* 2d. FFN2 + norm_out */
			if (rc == 0)
				rc = run_rmsnorm(d_x, t2, H, lw.ff2_pre_ln, nullptr, d_norm, 0.0f,
				                 0u);
			if (rc == 0)
				rc = run_gemm(d_norm, t2, lw.ff2_l1, nullptr, d_ff_mid, 1u, false);
			if (rc == 0)
				rc = run_gemm(d_ff_mid, t2, lw.ff2_l2, nullptr, d_ff_out, 0u,
				              false);
			if (rc == 0)
				rc = run_rmsnorm(d_ff_out, t2, H, lw.ff2_post_ln, d_x, d_x,
				                 cfg_.residual_weight, 2u);
			if (rc == 0)
				rc = run_rmsnorm(d_x, t2, H, lw.norm_out, nullptr, d_norm, 0.0f,
				                 0u);
			std::swap(d_x, d_norm);
		}

		/* 3. output_proj -> embed_projection */
		if (rc == 0)
			rc = run_gemm(d_x, t2, gemma4_out_proj_, nullptr, d_mid_proj, 0u, false);
		if (rc == 0)
			rc = run_gemm(d_mid_proj, t2, gemma4_embed_proj_, nullptr, d_out, 0u,
			              false);
		if (rc != 0) {
			(void)sync();
			set_err(err, "HipAudioVlmBackend: Gemma 4 kernel launch failed");
			return rc;
		}

		out.n_tokens = t2;
		out.d_model = cfg_.out_hidden_size;
		out.embeddings.resize(static_cast<size_t>(t2) * cfg_.out_hidden_size);
		const hipError_t d2h_rc = api_.hipMemcpyAsync(
			out.embeddings.data(), d_out, out_bytes, kHipMemcpyDeviceToHost, stream_);
		const int sync_rc = sync();
		if (d2h_rc != kHipSuccess || sync_rc != 0) {
			out = AudioVlmOutput();
			set_err(err, "HipAudioVlmBackend: Gemma 4 D2H / sync failed");
			return -EIO;
		}
		return 0;
	}

	int encode_qwen25_omni(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	                       std::string *err)
	{
		const uint32_t target_frames = std::max<uint32_t>(
			4u, static_cast<uint32_t>((n_samples + cfg_.hop_length - 1u) /
		                                  cfg_.hop_length));
		std::vector<float> mel_ct;
		int rc = audio_compute_log_mel(pcm_16k, n_samples, cfg_.sample_rate, cfg_.n_mels,
		                               cfg_.n_fft, cfg_.hop_length, target_frames, mel_ct,
		                               err);
		if (rc != 0)
			return rc;

		const uint32_t H = cfg_.hidden_size;
		const uint32_t T2 = (target_frames + 1u) / 2u;
		uint32_t T3 = std::max(1u, T2 / 2u);
		if (cfg_.max_soft_tokens > 0u && T3 > cfg_.max_soft_tokens)
			T3 = cfg_.max_soft_tokens;

		std::vector<float> pos_emb;
		build_sinusoidal_pos(0, static_cast<int32_t>(T2) - 1, H, pos_emb);

		const size_t x_bytes = static_cast<size_t>(T2) * H * sizeof(float);
		const size_t out_bytes =
			static_cast<size_t>(T3) * cfg_.out_hidden_size * sizeof(float);

		void *d_mel = ensure_slot(s_mel_, mel_ct.size() * sizeof(float));
		void *d_c1 =
			ensure_slot(s_c0_, static_cast<size_t>(H) * target_frames * sizeof(float));
		void *d_pos = ensure_slot(s_pos_, pos_emb.size() * sizeof(float));
		void *d_x = ensure_slot(s_x_, x_bytes);
		void *d_norm = ensure_slot(s_norm_, x_bytes);
		void *d_q = ensure_slot(s_q_, x_bytes);
		void *d_k = ensure_slot(s_k_, x_bytes);
		void *d_v = ensure_slot(s_v_, x_bytes);
		void *d_attn = ensure_slot(s_attn_, x_bytes);
		void *d_ff_mid =
			ensure_slot(s_ff_mid_, static_cast<size_t>(T2) * cfg_.intermediate_size *
		                                       sizeof(float));
		void *d_pooled = ensure_slot(s_c1_, static_cast<size_t>(T3) * H * sizeof(float));
		void *d_pm = ensure_slot(s_mid_proj_, static_cast<size_t>(T3) *
		                                              omni_proj1_.out_dim * sizeof(float));
		void *d_out = ensure_slot(s_out_, out_bytes);

		if (!d_mel || !d_c1 || !d_pos || !d_x || !d_norm || !d_q || !d_k || !d_v ||
		    !d_attn || !d_ff_mid || !d_pooled || !d_pm || !d_out) {
			set_err(err, "HipAudioVlmBackend: Omni scratch allocation failed");
			return -ENOMEM;
		}

		if (api_.hipMemcpyAsync(d_mel, mel_ct.data(), mel_ct.size() * sizeof(float),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess ||
		    api_.hipMemcpyAsync(d_pos, pos_emb.data(), pos_emb.size() * sizeof(float),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess) {
			(void)sync();
			set_err(err, "HipAudioVlmBackend: Omni H2D failed");
			return -EIO;
		}

		/* conv1 -> conv2 (+ transpose + pos) */
		{
			void *w1 = omni_conv1_w_;
			void *b1 = omni_conv1_b_ ? omni_conv1_b_ : dummy_;
			void *pos_dummy = dummy_;
			uint32_t ic1 = cfg_.n_mels, il1 = target_frames, oc1 = H,
				 ol1 = target_frames, st1 = 1u;
			uint32_t fl1 = omni_conv1_b_ ? 1u : 0u;
			void *a1[] = {&d_mel, &w1,  &b1,  &pos_dummy, &d_c1, &ic1,
			              &il1,   &oc1, &ol1, &st1,       &fl1};
			rc = launch(fn_.omni_conv, (target_frames + 15u) / 16u, (H + 15u) / 16u, 1u,
			            16u, 16u, 1u, a1);

			if (rc == 0) {
				void *w2 = omni_conv2_w_;
				void *b2 = omni_conv2_b_ ? omni_conv2_b_ : dummy_;
				uint32_t ic2 = H, il2 = target_frames, oc2 = H, ol2 = T2, st2 = 2u;
				uint32_t fl2 = (omni_conv2_b_ ? 1u : 0u) | 2u | 4u;
				void *a2[] = {&d_c1, &w2,  &b2,  &d_pos, &d_x, &ic2,
				              &il2,  &oc2, &ol2, &st2,   &fl2};
				rc = launch(fn_.omni_conv, (T2 + 15u) / 16u, (H + 15u) / 16u, 1u,
				            16u, 16u, 1u, a2);
			}
		}

		const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
		for (uint32_t l = 0u; rc == 0 && l < cfg_.num_hidden_layers; ++l) {
			const auto &lw = omni_layers_[l];
			rc = run_layernorm(d_x, T2, H, lw.ln1_w, lw.ln1_b, d_norm, 1e-5f);
			if (rc == 0)
				rc = run_gemm(d_norm, T2, lw.q_proj, nullptr, d_q, 0u, false);
			if (rc == 0)
				rc = run_gemm(d_norm, T2, lw.k_proj, nullptr, d_k, 0u, false);
			if (rc == 0)
				rc = run_gemm(d_norm, T2, lw.v_proj, nullptr, d_v, 0u, false);
			if (rc == 0) {
				uint32_t t_v = T2, nh = cfg_.num_attention_heads,
					 hd = cfg_.head_dim;
				float sc = attn_scale;
				void *args[] = {&d_q, &d_k, &d_v, &d_attn, &t_v, &nh, &hd, &sc};
				rc = launch(fn_.full_mha, T2, nh, 1u, 128u, 1u, 1u, args);
			}
			if (rc == 0)
				rc = run_gemm(d_attn, T2, lw.o_proj, d_x, d_x, 0u, true);
			if (rc == 0)
				rc = run_layernorm(d_x, T2, H, lw.ln2_w, lw.ln2_b, d_norm, 1e-5f);
			if (rc == 0)
				rc = run_gemm(d_norm, T2, lw.fc1, nullptr, d_ff_mid, 2u, false);
			if (rc == 0)
				rc = run_gemm(d_ff_mid, T2, lw.fc2, d_x, d_x, 0u, true);
		}

		if (rc == 0)
			rc = run_layernorm(d_x, T2, H, omni_ln_post_w_, omni_ln_post_b_, d_norm,
			                   1e-5f);
		if (rc == 0) {
			uint32_t t2_v = T2, t3_v = T3, h_v = H;
			void *args[] = {&d_norm, &d_pooled, &t2_v, &t3_v, &h_v};
			rc = launch(fn_.avgpool, (T3 * H + 255u) / 256u, 1u, 1u, 256u, 1u, 1u,
			            args);
		}
		if (rc == 0)
			rc = run_gemm(d_pooled, T3, omni_proj1_, nullptr, d_pm, 2u, false);
		if (rc == 0)
			rc = run_gemm(d_pm, T3, omni_proj2_, nullptr, d_out, 0u, false);
		if (rc != 0) {
			(void)sync();
			set_err(err, "HipAudioVlmBackend: Omni kernel launch failed");
			return rc;
		}

		out.n_tokens = T3;
		out.d_model = cfg_.out_hidden_size;
		out.embeddings.resize(static_cast<size_t>(T3) * cfg_.out_hidden_size);
		const hipError_t d2h_rc = api_.hipMemcpyAsync(
			out.embeddings.data(), d_out, out_bytes, kHipMemcpyDeviceToHost, stream_);
		const int sync_rc = sync();
		if (d2h_rc != kHipSuccess || sync_rc != 0) {
			out = AudioVlmOutput();
			set_err(err, "HipAudioVlmBackend: Omni D2H / sync failed");
			return -EIO;
		}
		return 0;
	}

	Api api_{};
	hipModule_t module_ = nullptr;
	hipStream_t stream_ = nullptr;
	hipEvent_t event_ = nullptr;
	Fns fn_{};
	void *dummy_ = nullptr;

	bool ready_ = false;
	AudioVlmConfig cfg_{};
	size_t weight_bytes_ = 0u;
	size_t scratch_bytes_ = 0u;
	std::vector<void *> weight_allocs_;

	/* Gemma 4 weights */
	DevConv2d sub_conv0_{};
	void *sub_norm0_ = nullptr;
	DevConv2d sub_conv1_{};
	void *sub_norm1_ = nullptr;
	DevLinear sub_in_proj_{};
	std::vector<DevGemma4Layer> gemma4_layers_;
	DevLinear gemma4_out_proj_{};
	DevLinear gemma4_embed_proj_{};
	void *rel_sin_ = nullptr;
	int32_t max_left_ = 0;
	int32_t max_right_ = 0;
	uint32_t n_rel_ = 0u;

	/* Qwen2.5-Omni weights */
	void *omni_conv1_w_ = nullptr;
	void *omni_conv1_b_ = nullptr;
	void *omni_conv2_w_ = nullptr;
	void *omni_conv2_b_ = nullptr;
	std::vector<DevOmniLayer> omni_layers_;
	void *omni_ln_post_w_ = nullptr;
	void *omni_ln_post_b_ = nullptr;
	DevLinear omni_proj1_{};
	DevLinear omni_proj2_{};

	/* Reusable grow-only scratch slots */
	ScratchSlot s_mel_, s_c0_, s_c1_, s_flat_, s_x_, s_norm_, s_ff_mid_, s_ff_out_;
	ScratchSlot s_q_, s_k_, s_v_, s_rel_k_, s_attn_, s_lc_start_, s_lc_glu_, s_lc_dw_;
	ScratchSlot s_mid_proj_, s_out_, s_pos_;
};

} /* namespace */

std::unique_ptr<AudioVlmBackend> create_hip_audio_vlm_backend()
{
	return std::make_unique<HipAudioVlmBackend>();
}

} /* namespace cinder */
