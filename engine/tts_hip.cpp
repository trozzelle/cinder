/*
 * Cinder: engine/tts_hip.cpp
 *
 * HipTtsBackend: Qwen3-TTS 12 Hz speech synthesis (Talker, CodePredictor, and
 * 12 Hz Speech Tokenizer Decoder) on an AMD Radeon AI PRO R9700 (gfx1201).
 * Discovers libamdhip64.dylib and r9700_ops.hsaco dynamically (honoring
 * CINDER_HIP_LIB / CINDER_HSACO), loads canonical weights strictly via
 * tts_load_host_weights() (ADR 0002 compliant, zero WeightFormat::* / GgmlType
 * references), uploads Talker & CodePredictor linear weights as FP16 and
 * norms, biases, and 12 Hz Decoder weights as FP32, and executes all stages on
 * an owned HIP stream via engine/kernels/tts_ops.hip.
 */

#include "tts_backend.h"

#include "artifact_paths.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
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
constexpr int kHipMemcpyDeviceToDevice = 3;
constexpr unsigned int kHipStreamNonBlocking = 1u;
constexpr unsigned int kHipEventDisableTiming = 2u;
constexpr uint32_t kTtsMaxHeadDim = 256u; /* TTS_ATTN_MAX_HEAD_DIM of tts_ops.hip */
constexpr uint32_t kCodePredictorMaxTokens = 64u;
constexpr uint32_t kInitialTalkerKvCap = 1024u;
constexpr uint32_t kMaxKernelElems = std::numeric_limits<uint32_t>::max() - 255u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool checked_mul_u32_bound(uint32_t a, uint32_t b, uint32_t max_val, uint32_t &out)
{
	uint32_t prod = 0u;
	if (__builtin_mul_overflow(a, b, &prod) || prod > max_val)
		return false;
	out = prod;
	return true;
}

bool checked_bytes(size_t elems, size_t elem_size, size_t &out)
{
	return !__builtin_mul_overflow(elems, elem_size, &out);
}

bool checked_elem_bytes(uint32_t a, uint32_t b, size_t elem_size, size_t &out_bytes,
                        uint32_t max_elems = kMaxKernelElems)
{
	uint32_t elems = 0u;
	return checked_mul_u32_bound(a, b, max_elems, elems) &&
	       checked_bytes(static_cast<size_t>(elems), elem_size, out_bytes);
}

uint16_t f32_to_f16_bits(float v)
{
	return std::bit_cast<uint16_t>(static_cast<_Float16>(v));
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
		std::fprintf(stderr, "HipTtsBackend: missing symbol '%s'\n", name);
		out = nullptr;
		return false;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

struct DevVec {
	void *p = nullptr; /* FP32 [n] */
	uint32_t n = 0u;
};

struct DevMatF16 {
	void *w = nullptr; /* FP16 bits [rows, cols] */
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevMatF32 {
	void *w = nullptr; /* FP32 [rows, cols] */
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevLinearF16 {
	DevMatF16 w;
	DevVec b;
};

struct DevLinearF32 {
	DevMatF32 w;
	DevVec b;
};

struct DevConv1dF32 {
	DevVec w; /* [out_ch, in_ch, ksize] */
	DevVec b; /* [out_ch] */
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvTranspose1dF32 {
	DevVec w; /* [in_ch, out_ch, ksize] */
	DevVec b; /* [out_ch] */
	uint32_t in_ch = 0u;
	uint32_t out_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
};

struct DevSnakeBetaF32 {
	DevVec alpha;
	DevVec beta;
};

struct DevQwen3LayerF16 {
	DevVec input_ln;
	DevVec post_attn_ln;
	DevVec q_norm;
	DevVec k_norm;
	DevLinearF16 q_proj;
	DevLinearF16 k_proj;
	DevLinearF16 v_proj;
	DevLinearF16 o_proj;
	DevLinearF16 gate_proj;
	DevLinearF16 up_proj;
	DevLinearF16 down_proj;
};

struct DevQwen3LayerF32 {
	DevVec input_ln;
	DevVec post_attn_ln;
	DevVec q_norm;
	DevVec k_norm;
	DevVec attn_scale;
	DevVec mlp_scale;
	DevLinearF32 q_proj;
	DevLinearF32 k_proj;
	DevLinearF32 v_proj;
	DevLinearF32 o_proj;
	DevLinearF32 gate_proj;
	DevLinearF32 up_proj;
	DevLinearF32 down_proj;
};

struct DevConvNeXtF32 {
	DevConv1dF32 dwconv;
	DevVec norm_w;
	DevVec norm_b;
	DevLinearF32 pwconv1;
	DevLinearF32 pwconv2;
	DevVec gamma;
};

struct DevUpsampleStageF32 {
	DevConvTranspose1dF32 conv_t;
	DevConvNeXtF32 convnext;
};

struct DevDecoderResUnitF32 {
	DevSnakeBetaF32 act1;
	DevConv1dF32 conv1;
	DevSnakeBetaF32 act2;
	DevConv1dF32 conv2;
};

struct DevDecoderBlockF32 {
	DevSnakeBetaF32 snake;
	DevConvTranspose1dF32 conv_t;
	DevDecoderResUnitF32 res_units[3];
};

struct DevSpeechDecoderF32 {
	uint32_t vq_dim = 256u;
	DevVec rvq_first_cb;
	DevLinearF32 rvq_first_out_proj;
	DevVec rvq_rest_cbs; /* [num_code_groups - 1, codebook_size, vq_dim] */
	DevLinearF32 rvq_rest_out_proj;
	DevConv1dF32 pre_conv;
	DevLinearF32 pre_tf_in_proj;
	std::vector<DevQwen3LayerF32> pre_tf_layers;
	DevVec pre_tf_norm;
	DevLinearF32 pre_tf_out_proj;
	std::vector<DevUpsampleStageF32> upsample;
	DevConv1dF32 dec_in_conv;
	std::vector<DevDecoderBlockF32> dec_blocks;
	DevSnakeBetaF32 dec_out_snake;
	DevConv1dF32 dec_out_conv;
};

struct ScratchBuf {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipTtsBackend final : public TtsBackend
{
public:
	HipTtsBackend()
	{
		std::memset(&api_, 0, sizeof(api_));
		std::memset(&fn_, 0, sizeof(fn_));
	}

	~HipTtsBackend() override
	{
		cleanup();
	}

	const char *name() const override
	{
		return "hip";
	}

	int init(const ModelStore &store, const Qwen3TtsConfig &cfg, std::string *err) override
	{
		cleanup();
		if (!cfg.valid()) {
			set_err(err, "HipTtsBackend: invalid Qwen3TtsConfig");
			return -EINVAL;
		}
		if (cfg.head_dim > kTtsMaxHeadDim || cfg.cp_head_dim > kTtsMaxHeadDim ||
		    cfg.dec_head_dim > kTtsMaxHeadDim) {
			set_err(err, "HipTtsBackend: head_dim exceeds HIP attention kernel "
			             "bound (256)");
			return -EINVAL;
		}

		TtsHostWeights w;
		int rc = tts_load_host_weights(store, cfg, w, err, /*load_clone_encoders=*/false);
		if (rc != 0)
			return rc;

		rc = init_runtime(err);
		if (rc == 0)
			rc = upload_weights(w, cfg, err);
		if (rc == 0)
			rc = allocate_persistent_buffers(cfg, err);
		if (rc != 0) {
			cleanup();
			return rc;
		}

		cfg_ = cfg;
		initialized_ = true;
		return 0;
	}

	void reset_talker_kv() override
	{
		if (!initialized_)
			return;
		(void)reset_talker_kv_locked();
		(void)sync();
		talker_kv_len_ = 0u;
	}

	void reset_code_predictor_kv() override
	{
		if (!initialized_)
			return;
		(void)reset_code_predictor_kv_locked();
		(void)sync();
	}

	int talker_forward(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                   std::vector<float> &out_last_hidden, std::vector<float> &out_logits,
	                   std::string *err) override
	{
		out_last_hidden.clear();
		out_logits.clear();
		if (!initialized_) {
			set_err(err, "HipTtsBackend: not initialized");
			return -EINVAL;
		}
		if (!inputs_embeds || n_tokens == 0u) {
			set_err(err, "HipTtsBackend::talker_forward invalid input");
			return -EINVAL;
		}
		if (static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_position_embeddings) {
			set_err(err, "HipTtsBackend::talker_forward exceeds "
			             "max_position_embeddings");
			return -EINVAL;
		}

		const int rc = talker_forward_impl(inputs_embeds, n_tokens, start_pos,
		                                   out_last_hidden, out_logits, err);
		const int src = sync();
		if (rc != 0) {
			out_last_hidden.clear();
			out_logits.clear();
			return rc;
		}
		if (src != 0) {
			out_last_hidden.clear();
			out_logits.clear();
			set_err(err, "HipTtsBackend: HIP stream synchronize failed");
			return src;
		}
		talker_kv_len_ = std::max<uint32_t>(talker_kv_len_, start_pos + n_tokens);
		return 0;
	}

	int code_predictor_step(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                        uint32_t group_idx, std::vector<float> &out_logits,
	                        std::string *err) override
	{
		out_logits.clear();
		if (!initialized_) {
			set_err(err, "HipTtsBackend: not initialized");
			return -EINVAL;
		}
		if (!inputs_embeds || n_tokens == 0u) {
			set_err(err, "HipTtsBackend::code_predictor_step invalid input");
			return -EINVAL;
		}
		if (static_cast<uint64_t>(start_pos) + n_tokens > kCodePredictorMaxTokens) {
			set_err(err, "HipTtsBackend::code_predictor_step exceeds 64-token limit");
			return -EINVAL;
		}
		if (group_idx >= cfg_.num_code_groups - 1u) {
			set_err(err, "HipTtsBackend::code_predictor_step group_idx out of range");
			return -EINVAL;
		}

		const int rc = code_predictor_step_impl(inputs_embeds, n_tokens, start_pos,
		                                        group_idx, out_logits, err);
		const int src = sync();
		if (rc != 0) {
			out_logits.clear();
			return rc;
		}
		if (src != 0) {
			out_logits.clear();
			set_err(err, "HipTtsBackend: HIP stream synchronize failed");
			return src;
		}
		return 0;
	}

	int decode_audio_codes(const int32_t *codes, uint32_t n_frames,
	                       std::vector<float> &out_pcm_24k, std::string *err) override
	{
		out_pcm_24k.clear();
		if (!initialized_) {
			set_err(err, "HipTtsBackend: not initialized");
			return -EINVAL;
		}
		if (!codes || n_frames == 0u) {
			set_err(err, "HipTtsBackend::decode_audio_codes invalid input");
			return -EINVAL;
		}

		const uint32_t G = cfg_.num_code_groups;
		uint64_t total_codes = 0u;
		uint64_t total_pcm = 0u;
		if (n_frames > kMaxKernelElems ||
		    __builtin_mul_overflow(static_cast<uint64_t>(n_frames),
		                           static_cast<uint64_t>(G), &total_codes) ||
		    total_codes > std::numeric_limits<size_t>::max() / sizeof(int32_t) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(n_frames),
		                           static_cast<uint64_t>(cfg_.decode_upsample_rate),
		                           &total_pcm) ||
		    total_pcm > kMaxKernelElems) {
			set_err(err, "HipTtsBackend::decode_audio_codes length overflow");
			return -EINVAL;
		}

		for (uint64_t i = 0u; i < total_codes; ++i) {
			const int32_t c = codes[i];
			if (c < 0 || static_cast<uint32_t>(c) >= cfg_.dec_codebook_size) {
				set_err(err, "HipTtsBackend::decode_audio_codes codec ID out of "
				             "range");
				return -EINVAL;
			}
		}

		const int rc = decode_audio_codes_impl(
			codes, n_frames, static_cast<uint32_t>(total_pcm), out_pcm_24k, err);
		const int src = sync();
		if (rc != 0) {
			out_pcm_24k.clear();
			return rc;
		}
		if (src != 0) {
			out_pcm_24k.clear();
			set_err(err, "HipTtsBackend: HIP stream synchronize failed");
			return src;
		}
		return 0;
	}

private:
	struct Api {
		void *dl;
		hipError_t (*hipInit)(unsigned int);
		hipError_t (*hipGetDeviceCount)(int *);
		hipError_t (*hipSetDevice)(int);
		hipError_t (*hipDeviceGetName)(char *, int, int);
		hipError_t (*hipMalloc)(void **, size_t);
		hipError_t (*hipFree)(void *);
		hipError_t (*hipMemcpyAsync)(void *, const void *, size_t, int, hipStream_t);
		hipError_t (*hipMemsetAsync)(void *, int, size_t, hipStream_t);
		hipError_t (*hipModuleLoadData)(hipModule_t *, const void *);
		hipError_t (*hipModuleUnload)(hipModule_t);
		hipError_t (*hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *);
		hipError_t (*hipModuleLaunchKernel)(hipFunction_t, unsigned int, unsigned int,
		                                    unsigned int, unsigned int, unsigned int,
		                                    unsigned int, unsigned int, hipStream_t,
		                                    void **, void **);
		hipError_t (*hipStreamCreateWithFlags)(hipStream_t *, unsigned int);
		hipError_t (*hipStreamDestroy)(hipStream_t);
		hipError_t (*hipEventCreateWithFlags)(hipEvent_t *, unsigned int);
		hipError_t (*hipEventDestroy)(hipEvent_t);
		hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t);
		hipError_t (*hipEventSynchronize)(hipEvent_t);
	};

	struct Fns {
		hipFunction_t rmsnorm;
		hipFunction_t qk_norm_rope;
		hipFunction_t gemm_f16;
		hipFunction_t gemv_f16;
		hipFunction_t gemm_f32;
		hipFunction_t swiglu;
		hipFunction_t gqa_attn;
		hipFunction_t layer_scale_add;
		hipFunction_t rvq_lookup;
		hipFunction_t transpose;
		hipFunction_t causal_conv1d;
		hipFunction_t causal_conv_transpose1d;
		hipFunction_t snake_beta;
		hipFunction_t layernorm;
		hipFunction_t gelu_exact;
		hipFunction_t gamma_res_add;
		hipFunction_t clamp;
	};

	struct Alloc {
		void *p = nullptr;
		size_t bytes = 0u;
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
			set_err(err, "HipTtsBackend: could not locate libamdhip64.dylib (set "
			             "CINDER_HIP_LIB)");
			return -ENODEV;
		}
		void *dl = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		if (!dl) {
			set_err(err, std::string("HipTtsBackend: dlopen failed: ") + dlerror());
			return -ENODEV;
		}
		Api a;
		std::memset(&a, 0, sizeof(a));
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
			set_err(err, "HipTtsBackend: HIP runtime is missing required symbols");
			return -ENOSYS;
		}
		api_ = a;

		int count = 0;
		if (api_.hipInit(0u) != kHipSuccess ||
		    api_.hipGetDeviceCount(&count) != kHipSuccess || count < 1) {
			set_err(err, "HipTtsBackend: no HIP device available");
			return -ENODEV;
		}
		if (api_.hipSetDevice(0) != kHipSuccess) {
			set_err(err, "HipTtsBackend: hipSetDevice(0) failed");
			return -EIO;
		}
		char name[128];
		std::memset(name, 0, sizeof(name));
		(void)api_.hipDeviceGetName(name, static_cast<int>(sizeof(name)), 0);
		if (api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking) != kHipSuccess ||
		    !stream_ ||
		    api_.hipEventCreateWithFlags(&event_, kHipEventDisableTiming) != kHipSuccess ||
		    !event_) {
			set_err(err, "HipTtsBackend: stream / event creation failed");
			return -EIO;
		}

		const std::string code = resolve_code_path();
		if (code.empty()) {
			set_err(err, "HipTtsBackend: could not locate r9700_ops.hsaco (set "
			             "CINDER_HSACO)");
			return -ENOENT;
		}
		std::vector<uint8_t> bytes;
		if (!read_binary_file(code, bytes)) {
			set_err(err, "HipTtsBackend: failed reading code object '" + code + "'");
			return -ENOENT;
		}
		const bool is_elf = bytes.size() >= 64u && bytes[0] == 0x7Fu && bytes[1] == 'E' &&
		                    bytes[2] == 'L' && bytes[3] == 'F';
		const bool is_bundle =
			bytes.size() >= 64u &&
			std::memcmp(bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		if (!is_elf && !is_bundle) {
			set_err(err, "HipTtsBackend: invalid code-object header in '" + code + "'");
			return -EINVAL;
		}
		if (api_.hipModuleLoadData(&module_, bytes.data()) != kHipSuccess || !module_) {
			set_err(err, "HipTtsBackend: module load failed for '" + code + "'");
			return -EINVAL;
		}

		struct Spec {
			const char *name;
			hipFunction_t Fns::*slot;
		};
		static const Spec kSpecs[] = {
			{"tts_rmsnorm_f32", &Fns::rmsnorm},
			{"tts_qk_norm_rope_f32", &Fns::qk_norm_rope},
			{"tts_gemm_f16", &Fns::gemm_f16},
			{"tts_gemv_f16", &Fns::gemv_f16},
			{"tts_gemm_f32", &Fns::gemm_f32},
			{"tts_swiglu_f32", &Fns::swiglu},
			{"tts_gqa_attn_f32", &Fns::gqa_attn},
			{"tts_layer_scale_add_f32", &Fns::layer_scale_add},
			{"tts_rvq_lookup_f32", &Fns::rvq_lookup},
			{"tts_transpose_f32", &Fns::transpose},
			{"tts_causal_conv1d_f32", &Fns::causal_conv1d},
			{"tts_causal_conv_transpose1d_f32", &Fns::causal_conv_transpose1d},
			{"tts_snake_beta_f32", &Fns::snake_beta},
			{"tts_layernorm_f32", &Fns::layernorm},
			{"tts_gelu_exact_f32", &Fns::gelu_exact},
			{"tts_gamma_res_add_f32", &Fns::gamma_res_add},
			{"tts_clamp_f32", &Fns::clamp},
		};
		for (const auto &spec : kSpecs) {
			hipFunction_t &fn = fn_.*(spec.slot);
			if (api_.hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess ||
			    !fn) {
				set_err(err,
				        std::string("HipTtsBackend: code object missing kernel '") +
				                spec.name + "'");
				return -EINVAL;
			}
		}
		return 0;
	}

	int sync() const
	{
		if (!stream_ || !event_)
			return -ENODEV;
		if (api_.hipEventRecord(event_, stream_) != kHipSuccess ||
		    api_.hipEventSynchronize(event_) != kHipSuccess) {
			return -EIO;
		}
		return 0;
	}

	void *alloc_dev(size_t bytes)
	{
		if (bytes == 0u)
			return nullptr;
		void *p = nullptr;
		if (api_.hipMalloc(&p, bytes) != kHipSuccess || !p)
			return nullptr;
		allocs_.push_back({p, bytes});
		return p;
	}

	void free_dev(void *&p)
	{
		if (!p)
			return;
		for (size_t i = 0u; i < allocs_.size(); ++i) {
			if (allocs_[i].p == p) {
				allocs_.erase(allocs_.begin() + static_cast<ptrdiff_t>(i));
				break;
			}
		}
		(void)api_.hipFree(p);
		p = nullptr;
	}

	void free_all_device()
	{
		for (const auto &a : allocs_)
			(void)api_.hipFree(a.p);
		allocs_.clear();
	}

	void reset_scratch_buf(ScratchBuf &b)
	{
		b.p = nullptr;
		b.cap = 0u;
	}

	void cleanup()
	{
		if (api_.dl) {
			if (stream_ && event_)
				(void)sync();
			free_all_device();
			if (module_)
				(void)api_.hipModuleUnload(module_);
			if (event_)
				(void)api_.hipEventDestroy(event_);
			if (stream_)
				(void)api_.hipStreamDestroy(stream_);
			dlclose(api_.dl);
		}
		std::memset(&api_, 0, sizeof(api_));
		std::memset(&fn_, 0, sizeof(fn_));
		module_ = nullptr;
		event_ = nullptr;
		stream_ = nullptr;
		cfg_ = Qwen3TtsConfig();
		initialized_ = false;
		has_small_to_mtp_ = false;
		talker_kv_cap_ = 0u;
		talker_kv_len_ = 0u;

		talker_inv_freq_ = DevVec();
		cp_inv_freq_ = DevVec();
		dec_inv_freq_ = DevVec();
		talker_layers_.clear();
		talker_norm_ = DevVec();
		talker_codec_head_ = DevLinearF16();
		small_to_mtp_proj_ = DevLinearF16();
		cp_layers_.clear();
		cp_norm_ = DevVec();
		cp_lm_heads_.clear();
		dec_ = DevSpeechDecoderF32();

		talker_k_.clear();
		talker_v_.clear();
		cp_k_.clear();
		cp_v_.clear();

		reset_scratch_buf(tk_h_);
		reset_scratch_buf(tk_norm_);
		reset_scratch_buf(tk_q_);
		reset_scratch_buf(tk_k_);
		reset_scratch_buf(tk_attn_);
		reset_scratch_buf(tk_gate_);
		reset_scratch_buf(tk_up_);
		reset_scratch_buf(tk_last_norm_);
		reset_scratch_buf(tk_logits_);

		reset_scratch_buf(cp_in_);
		reset_scratch_buf(cp_h_);
		reset_scratch_buf(cp_norm_buf_);
		reset_scratch_buf(cp_q_);
		reset_scratch_buf(cp_k_buf_);
		reset_scratch_buf(cp_attn_);
		reset_scratch_buf(cp_gate_);
		reset_scratch_buf(cp_up_);
		reset_scratch_buf(cp_last_norm_);
		reset_scratch_buf(cp_logits_);

		reset_scratch_buf(dec_codes_);
		reset_scratch_buf(dec_vq_a_);
		reset_scratch_buf(dec_vq_b_);
		reset_scratch_buf(dec_cb_tc_);
		reset_scratch_buf(dec_cb_ct_);
		reset_scratch_buf(dec_pt_a_);
		reset_scratch_buf(dec_pt_b_);
		reset_scratch_buf(dec_pt_norm_);
		reset_scratch_buf(dec_pt_q_);
		reset_scratch_buf(dec_pt_k_tmp_);
		reset_scratch_buf(dec_pt_k_cache_);
		reset_scratch_buf(dec_pt_v_cache_);
		reset_scratch_buf(dec_pt_attn_);
		reset_scratch_buf(dec_pt_proj_);
		reset_scratch_buf(dec_pt_gate_);
		reset_scratch_buf(dec_pt_up_);
		reset_scratch_buf(dec_feat_a_);
		reset_scratch_buf(dec_feat_b_);
		reset_scratch_buf(dec_feat_c_);
		reset_scratch_buf(dec_pcm_);
	}

	int upload(void *dst, const void *src, size_t bytes)
	{
		if (bytes == 0u)
			return 0;
		if (api_.hipMemcpyAsync(dst, src, bytes, kHipMemcpyHostToDevice, stream_) !=
		    kHipSuccess) {
			return -EIO;
		}
		return sync();
	}

	int upload_vec_f32(const std::vector<float> &v, DevVec &out, std::string *err,
	                   const char *what)
	{
		out = DevVec();
		if (v.empty())
			return 0;
		if (v.size() > std::numeric_limits<uint32_t>::max()) {
			set_err(err, std::string("HipTtsBackend: vector too large: ") + what);
			return -EINVAL;
		}
		out.p = alloc_dev(v.size() * sizeof(float));
		if (!out.p) {
			set_err(err, "HipTtsBackend: device allocation failed");
			return -ENOMEM;
		}
		out.n = static_cast<uint32_t>(v.size());
		const int rc = upload(out.p, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err, std::string("HipTtsBackend: upload failed for ") + what);
		return rc;
	}

	int upload_mat_f16(const std::vector<float> &v, uint64_t rows, uint64_t cols,
	                   DevMatF16 &out, std::string *err, const char *what)
	{
		out = DevMatF16();
		if (rows == 0u || cols == 0u || v.size() != rows * cols ||
		    rows > std::numeric_limits<uint32_t>::max() ||
		    cols > std::numeric_limits<uint32_t>::max()) {
			set_err(err,
			        std::string("HipTtsBackend: unexpected matrix shape: ") + what);
			return -EINVAL;
		}
		std::vector<uint16_t> h(v.size());
		for (size_t i = 0u; i < v.size(); ++i)
			h[i] = f32_to_f16_bits(v[i]);
		out.w = alloc_dev(h.size() * sizeof(uint16_t));
		if (!out.w) {
			set_err(err, "HipTtsBackend: device allocation failed");
			return -ENOMEM;
		}
		out.rows = static_cast<uint32_t>(rows);
		out.cols = static_cast<uint32_t>(cols);
		const int rc = upload(out.w, h.data(), h.size() * sizeof(uint16_t));
		if (rc != 0)
			set_err(err, std::string("HipTtsBackend: upload failed for ") + what);
		return rc;
	}

	int upload_mat_f32(const std::vector<float> &v, uint64_t rows, uint64_t cols,
	                   DevMatF32 &out, std::string *err, const char *what)
	{
		out = DevMatF32();
		if (rows == 0u || cols == 0u || v.size() != rows * cols ||
		    rows > std::numeric_limits<uint32_t>::max() ||
		    cols > std::numeric_limits<uint32_t>::max()) {
			set_err(err,
			        std::string("HipTtsBackend: unexpected matrix shape: ") + what);
			return -EINVAL;
		}
		out.w = alloc_dev(v.size() * sizeof(float));
		if (!out.w) {
			set_err(err, "HipTtsBackend: device allocation failed");
			return -ENOMEM;
		}
		out.rows = static_cast<uint32_t>(rows);
		out.cols = static_cast<uint32_t>(cols);
		const int rc = upload(out.w, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err, std::string("HipTtsBackend: upload failed for ") + what);
		return rc;
	}

	int upload_linear_f16(const TtsLinearF32 &src, DevLinearF16 &dst, std::string *err,
	                      const char *what)
	{
		int rc = upload_mat_f16(src.weight, src.out_dim, src.in_dim, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_linear_f32(const TtsLinearF32 &src, DevLinearF32 &dst, std::string *err,
	                      const char *what)
	{
		int rc = upload_mat_f32(src.weight, src.out_dim, src.in_dim, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_conv1d_f32(const TtsConv1dF32 &src, DevConv1dF32 &dst, std::string *err,
	                      const char *what)
	{
		dst.out_ch = src.out_channels;
		dst.in_ch = src.in_channels;
		dst.ksize = src.kernel_size;
		dst.stride = src.stride;
		dst.dilation = src.dilation;
		dst.groups = src.groups;
		int rc = upload_vec_f32(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_conv_t_f32(const TtsConvTranspose1dF32 &src, DevConvTranspose1dF32 &dst,
	                      std::string *err, const char *what)
	{
		dst.in_ch = src.in_channels;
		dst.out_ch = src.out_channels;
		dst.ksize = src.kernel_size;
		dst.stride = src.stride;
		int rc = upload_vec_f32(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_snake_f32(const TtsSnakeBetaF32 &src, DevSnakeBetaF32 &dst, std::string *err,
	                     const char *what)
	{
		int rc = upload_vec_f32(src.alpha, dst.alpha, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.beta, dst.beta, err, what);
		return rc;
	}

	int upload_inv_freq(uint32_t head_dim, float theta, DevVec &dst, std::string *err,
	                    const char *what)
	{
		const uint32_t half = head_dim / 2u;
		std::vector<float> inv_freq(half);
		const double dtheta = static_cast<double>(theta);
		const double ddim = static_cast<double>(head_dim);
		for (uint32_t i = 0u; i < half; ++i) {
			inv_freq[i] = static_cast<float>(
				1.0 / std::pow(dtheta, static_cast<double>(2u * i) / ddim));
		}
		return upload_vec_f32(inv_freq, dst, err, what);
	}

	int upload_qwen3_layers_f16(const std::vector<TtsQwen3LayerWeights> &src,
	                            std::vector<DevQwen3LayerF16> &dst, std::string *err,
	                            const char *prefix)
	{
		dst.resize(src.size());
		for (size_t l = 0u; l < src.size(); ++l) {
			const auto &sw = src[l];
			auto &dw = dst[l];
			int rc = upload_vec_f32(sw.input_ln, dw.input_ln, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.post_attn_ln, dw.post_attn_ln, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.q_norm, dw.q_norm, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.k_norm, dw.k_norm, err, prefix);
			if (rc == 0)
				rc = upload_linear_f16(sw.q_proj, dw.q_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f16(sw.k_proj, dw.k_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f16(sw.v_proj, dw.v_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f16(sw.o_proj, dw.o_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f16(sw.gate_proj, dw.gate_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f16(sw.up_proj, dw.up_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f16(sw.down_proj, dw.down_proj, err, prefix);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int upload_qwen3_layers_f32(const std::vector<TtsQwen3LayerWeights> &src,
	                            std::vector<DevQwen3LayerF32> &dst, std::string *err,
	                            const char *prefix)
	{
		dst.resize(src.size());
		for (size_t l = 0u; l < src.size(); ++l) {
			const auto &sw = src[l];
			auto &dw = dst[l];
			int rc = upload_vec_f32(sw.input_ln, dw.input_ln, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.post_attn_ln, dw.post_attn_ln, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.q_norm, dw.q_norm, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.k_norm, dw.k_norm, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.attn_scale, dw.attn_scale, err, prefix);
			if (rc == 0)
				rc = upload_vec_f32(sw.mlp_scale, dw.mlp_scale, err, prefix);
			if (rc == 0)
				rc = upload_linear_f32(sw.q_proj, dw.q_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f32(sw.k_proj, dw.k_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f32(sw.v_proj, dw.v_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f32(sw.o_proj, dw.o_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f32(sw.gate_proj, dw.gate_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f32(sw.up_proj, dw.up_proj, err, prefix);
			if (rc == 0)
				rc = upload_linear_f32(sw.down_proj, dw.down_proj, err, prefix);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int upload_weights(const TtsHostWeights &w, const Qwen3TtsConfig &cfg, std::string *err)
	{
		int rc = upload_inv_freq(cfg.head_dim, cfg.rope_theta, talker_inv_freq_, err,
		                         "talker.inv_freq");
		if (rc == 0)
			rc = upload_inv_freq(cfg.cp_head_dim, cfg.cp_rope_theta, cp_inv_freq_, err,
			                     "cp.inv_freq");
		if (rc == 0)
			rc = upload_inv_freq(cfg.dec_head_dim, cfg.dec_rope_theta, dec_inv_freq_,
			                     err, "dec.inv_freq");
		if (rc == 0)
			rc = upload_qwen3_layers_f16(w.talker_layers, talker_layers_, err,
			                             "talker.layer");
		if (rc == 0)
			rc = upload_vec_f32(w.talker_norm, talker_norm_, err, "talker.norm");
		if (rc == 0)
			rc = upload_linear_f16(w.talker_codec_head, talker_codec_head_, err,
			                       "talker.codec_head");

		has_small_to_mtp_ = w.has_small_to_mtp;
		if (rc == 0 && has_small_to_mtp_) {
			rc = upload_linear_f16(w.small_to_mtp_proj, small_to_mtp_proj_, err,
			                       "cp.small_to_mtp");
		}
		if (rc == 0)
			rc = upload_qwen3_layers_f16(w.cp_layers, cp_layers_, err, "cp.layer");
		if (rc == 0)
			rc = upload_vec_f32(w.cp_norm, cp_norm_, err, "cp.norm");
		if (rc == 0) {
			cp_lm_heads_.resize(w.cp_lm_heads.size());
			for (size_t g = 0u; rc == 0 && g < w.cp_lm_heads.size(); ++g) {
				rc = upload_linear_f16(w.cp_lm_heads[g], cp_lm_heads_[g], err,
				                       "cp.lm_head");
			}
		}

		/* 12 Hz Speech Tokenizer Decoder (FP32) */
		const auto &sdec = w.decoder;
		dec_.vq_dim = sdec.vq_dim;
		if (rc == 0)
			rc = upload_vec_f32(sdec.rvq_first_codebook, dec_.rvq_first_cb, err,
			                    "dec.rvq_first_cb");
		if (rc == 0)
			rc = upload_linear_f32(sdec.rvq_first_out_proj, dec_.rvq_first_out_proj,
			                       err, "dec.rvq_first_out_proj");
		if (rc == 0) {
			std::vector<float> flat_rest;
			size_t total_rest = 0u;
			for (const auto &cb : sdec.rvq_rest_codebooks)
				total_rest += cb.size();
			flat_rest.reserve(total_rest);
			for (const auto &cb : sdec.rvq_rest_codebooks)
				flat_rest.insert(flat_rest.end(), cb.begin(), cb.end());
			rc = upload_vec_f32(flat_rest, dec_.rvq_rest_cbs, err, "dec.rvq_rest_cbs");
		}
		if (rc == 0)
			rc = upload_linear_f32(sdec.rvq_rest_out_proj, dec_.rvq_rest_out_proj, err,
			                       "dec.rvq_rest_out_proj");
		if (rc == 0)
			rc = upload_conv1d_f32(sdec.pre_conv, dec_.pre_conv, err, "dec.pre_conv");
		if (rc == 0)
			rc = upload_linear_f32(sdec.pre_tf_in_proj, dec_.pre_tf_in_proj, err,
			                       "dec.pre_tf_in_proj");
		if (rc == 0)
			rc = upload_qwen3_layers_f32(sdec.pre_tf_layers, dec_.pre_tf_layers, err,
			                             "dec.pre_tf_layer");
		if (rc == 0)
			rc = upload_vec_f32(sdec.pre_tf_norm, dec_.pre_tf_norm, err,
			                    "dec.pre_tf_norm");
		if (rc == 0)
			rc = upload_linear_f32(sdec.pre_tf_out_proj, dec_.pre_tf_out_proj, err,
			                       "dec.pre_tf_out_proj");

		dec_.upsample.resize(sdec.upsample.size());
		for (size_t i = 0u; rc == 0 && i < sdec.upsample.size(); ++i) {
			const auto &su = sdec.upsample[i];
			auto &du = dec_.upsample[i];
			rc = upload_conv_t_f32(su.conv_t, du.conv_t, err, "dec.up.conv_t");
			if (rc == 0)
				rc = upload_conv1d_f32(su.convnext.dwconv, du.convnext.dwconv, err,
				                       "dec.up.dwconv");
			if (rc == 0)
				rc = upload_vec_f32(su.convnext.norm_w, du.convnext.norm_w, err,
				                    "dec.up.norm_w");
			if (rc == 0)
				rc = upload_vec_f32(su.convnext.norm_b, du.convnext.norm_b, err,
				                    "dec.up.norm_b");
			if (rc == 0)
				rc = upload_linear_f32(su.convnext.pwconv1, du.convnext.pwconv1,
				                       err, "dec.up.pwconv1");
			if (rc == 0)
				rc = upload_linear_f32(su.convnext.pwconv2, du.convnext.pwconv2,
				                       err, "dec.up.pwconv2");
			if (rc == 0)
				rc = upload_vec_f32(su.convnext.gamma, du.convnext.gamma, err,
				                    "dec.up.gamma");
		}
		if (rc == 0)
			rc = upload_conv1d_f32(sdec.dec_in_conv, dec_.dec_in_conv, err,
			                       "dec.in_conv");

		dec_.dec_blocks.resize(sdec.dec_blocks.size());
		for (size_t b = 0u; rc == 0 && b < sdec.dec_blocks.size(); ++b) {
			const auto &sb = sdec.dec_blocks[b];
			auto &db = dec_.dec_blocks[b];
			rc = upload_snake_f32(sb.snake, db.snake, err, "dec.block.snake");
			if (rc == 0)
				rc = upload_conv_t_f32(sb.conv_t, db.conv_t, err,
				                       "dec.block.conv_t");
			for (size_t u = 0u; rc == 0 && u < 3u; ++u) {
				rc = upload_snake_f32(sb.res_units[u].act1, db.res_units[u].act1,
				                      err, "dec.ru.act1");
				if (rc == 0)
					rc = upload_conv1d_f32(sb.res_units[u].conv1,
					                       db.res_units[u].conv1, err,
					                       "dec.ru.conv1");
				if (rc == 0)
					rc = upload_snake_f32(sb.res_units[u].act2,
					                      db.res_units[u].act2, err,
					                      "dec.ru.act2");
				if (rc == 0)
					rc = upload_conv1d_f32(sb.res_units[u].conv2,
					                       db.res_units[u].conv2, err,
					                       "dec.ru.conv2");
			}
		}
		if (rc == 0)
			rc = upload_snake_f32(sdec.dec_out_snake, dec_.dec_out_snake, err,
			                      "dec.out_snake");
		if (rc == 0)
			rc = upload_conv1d_f32(sdec.dec_out_conv, dec_.dec_out_conv, err,
			                       "dec.out_conv");

		return rc;
	}

	int reserve(ScratchBuf &b, size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		if (b.p && b.cap >= bytes)
			return 0;
		if (b.p) {
			const int rc = sync();
			if (rc != 0)
				return rc;
			free_dev(b.p);
			b.cap = 0u;
		}
		b.p = alloc_dev(bytes);
		if (!b.p)
			return -ENOMEM;
		b.cap = bytes;
		return 0;
	}

	int allocate_persistent_buffers(const Qwen3TtsConfig &cfg, std::string *err)
	{
		const uint32_t tk_kv_dim = cfg.num_key_value_heads * cfg.head_dim;
		const uint32_t init_tk_cap =
			std::min<uint32_t>(cfg.max_position_embeddings, kInitialTalkerKvCap);
		const size_t tk_kv_bytes =
			static_cast<size_t>(init_tk_cap) * tk_kv_dim * sizeof(float);

		talker_k_.resize(cfg.num_hidden_layers);
		talker_v_.resize(cfg.num_hidden_layers);
		int rc = 0;
		for (uint32_t l = 0u; rc == 0 && l < cfg.num_hidden_layers; ++l) {
			rc = reserve(talker_k_[l], tk_kv_bytes);
			if (rc == 0)
				rc = reserve(talker_v_[l], tk_kv_bytes);
		}
		if (rc == 0) {
			talker_kv_cap_ = init_tk_cap;
			talker_kv_len_ = 0u;
			rc = reset_talker_kv_locked();
			if (rc == 0)
				rc = sync();
		}

		const uint32_t cp_kv_dim = cfg.cp_num_key_value_heads * cfg.cp_head_dim;
		const size_t cp_kv_bytes =
			static_cast<size_t>(kCodePredictorMaxTokens) * cp_kv_dim * sizeof(float);
		cp_k_.resize(cfg.cp_num_hidden_layers);
		cp_v_.resize(cfg.cp_num_hidden_layers);
		for (uint32_t l = 0u; rc == 0 && l < cfg.cp_num_hidden_layers; ++l) {
			rc = reserve(cp_k_[l], cp_kv_bytes);
			if (rc == 0)
				rc = reserve(cp_v_[l], cp_kv_bytes);
		}
		if (rc == 0) {
			rc = reset_code_predictor_kv_locked();
			if (rc == 0)
				rc = sync();
		}

		if (rc == 0)
			rc = reserve(tk_last_norm_,
			             static_cast<size_t>(cfg.hidden_size) * sizeof(float));
		if (rc == 0)
			rc = reserve(tk_logits_,
			             static_cast<size_t>(cfg.vocab_size) * sizeof(float));
		if (rc == 0)
			rc = reserve(cp_last_norm_,
			             static_cast<size_t>(cfg.cp_hidden_size) * sizeof(float));
		if (rc == 0)
			rc = reserve(cp_logits_,
			             static_cast<size_t>(cfg.cp_vocab_size) * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipTtsBackend: KV/output buffer allocation failed");
			return rc;
		}
		return 0;
	}

	int reset_talker_kv_locked()
	{
		for (uint32_t l = 0u; l < talker_k_.size(); ++l) {
			if (!talker_k_[l].p || !talker_v_[l].p)
				continue;
			if (api_.hipMemsetAsync(talker_k_[l].p, 0, talker_k_[l].cap, stream_) !=
			            kHipSuccess ||
			    api_.hipMemsetAsync(talker_v_[l].p, 0, talker_v_[l].cap, stream_) !=
			            kHipSuccess) {
				return -EIO;
			}
		}
		return 0;
	}

	int reset_code_predictor_kv_locked()
	{
		for (uint32_t l = 0u; l < cp_k_.size(); ++l) {
			if (!cp_k_[l].p || !cp_v_[l].p)
				continue;
			if (api_.hipMemsetAsync(cp_k_[l].p, 0, cp_k_[l].cap, stream_) !=
			            kHipSuccess ||
			    api_.hipMemsetAsync(cp_v_[l].p, 0, cp_v_[l].cap, stream_) !=
			            kHipSuccess) {
				return -EIO;
			}
		}
		return 0;
	}

	int ensure_talker_kv(uint32_t needed_len, std::string *err)
	{
		uint32_t kv_dim = 0u;
		if (__builtin_mul_overflow(cfg_.num_key_value_heads, cfg_.head_dim, &kv_dim)) {
			set_err(err, "HipTtsBackend: Talker KV cache size overflow");
			return -EINVAL;
		}
		if (needed_len > talker_kv_cap_) {
			uint32_t new_cap = std::max<uint32_t>(needed_len, 64u);
			if (talker_kv_cap_ > 0u &&
			    talker_kv_cap_ <= cfg_.max_position_embeddings / 2u) {
				new_cap = std::max<uint32_t>(new_cap, talker_kv_cap_ * 2u);
			}
			new_cap = std::min<uint32_t>(new_cap, cfg_.max_position_embeddings);
			size_t new_elems = 0u;
			size_t new_bytes = 0u;
			size_t copy_elems = 0u;
			size_t copy_bytes = 0u;
			if (__builtin_mul_overflow(static_cast<size_t>(new_cap),
			                           static_cast<size_t>(kv_dim), &new_elems) ||
			    __builtin_mul_overflow(new_elems, sizeof(float), &new_bytes) ||
			    __builtin_mul_overflow(static_cast<size_t>(talker_kv_len_),
			                           static_cast<size_t>(kv_dim), &copy_elems) ||
			    __builtin_mul_overflow(copy_elems, sizeof(float), &copy_bytes)) {
				set_err(err, "HipTtsBackend: Talker KV cache size overflow");
				return -EINVAL;
			}
			if (copy_bytes > 0u) {
				const int src = sync();
				if (src != 0) {
					set_err(err, "HipTtsBackend: Talker KV cache pre-grow "
					             "sync failed");
					return src;
				}
			}
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				void *nk = alloc_dev(new_bytes);
				void *nv = alloc_dev(new_bytes);
				if (!nk || !nv) {
					free_dev(nk);
					free_dev(nv);
					set_err(err, "HipTtsBackend: Talker KV cache grow failed");
					return -ENOMEM;
				}
				if (api_.hipMemsetAsync(nk, 0, new_bytes, stream_) != kHipSuccess ||
				    api_.hipMemsetAsync(nv, 0, new_bytes, stream_) != kHipSuccess) {
					(void)sync();
					free_dev(nk);
					free_dev(nv);
					set_err(err,
					        "HipTtsBackend: Talker KV cache zeroing failed");
					return -EIO;
				}
				if (copy_bytes > 0u) {
					if (api_.hipMemcpyAsync(nk, talker_k_[l].p, copy_bytes,
					                        kHipMemcpyDeviceToDevice,
					                        stream_) != kHipSuccess ||
					    api_.hipMemcpyAsync(nv, talker_v_[l].p, copy_bytes,
					                        kHipMemcpyDeviceToDevice,
					                        stream_) != kHipSuccess) {
						(void)sync();
						free_dev(nk);
						free_dev(nv);
						set_err(err, "HipTtsBackend: Talker KV cache D2D "
						             "copy failed");
						return -EIO;
					}
				}
				const int src = sync();
				if (src != 0) {
					(void)sync();
					free_dev(nk);
					free_dev(nv);
					set_err(err, "HipTtsBackend: Talker KV cache post-copy "
					             "sync failed");
					return src;
				}
				free_dev(talker_k_[l].p);
				free_dev(talker_v_[l].p);
				talker_k_[l].p = nk;
				talker_k_[l].cap = new_bytes;
				talker_v_[l].p = nv;
				talker_v_[l].cap = new_bytes;
			}
			talker_kv_cap_ = new_cap;
		}
		return 0;
	}

	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx,
	           Args... args)
	{
		void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
		if (api_.hipModuleLaunchKernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, stream_, params,
		                               nullptr) != kHipSuccess) {
			return -EIO;
		}
		return 0;
	}

	static unsigned int blocks_for(uint64_t n)
	{
		return static_cast<unsigned int>((n + 255u) / 256u);
	}

	int rmsnorm(const void *x, const DevVec &w, void *out, uint32_t rows, uint32_t dim,
	            float eps)
	{
		if (rows == 0u)
			return 0;
		return launch(fn_.rmsnorm, rows, 1u, 256u, x, static_cast<const void *>(w.p), out,
		              rows, dim, eps);
	}

	int linear_f16(const void *x, uint32_t rows, const DevLinearF16 &lin, void *y,
	               bool add_residual = false)
	{
		if (rows == 0u)
			return 0;
		const uint32_t has_bias = lin.b.p != nullptr ? 1u : 0u;
		const uint32_t res_u32 = add_residual ? 1u : 0u;
		if (rows == 1u) {
			return launch(fn_.gemv_f16, (lin.w.rows + 7u) / 8u, 1u, 256u, x,
			              static_cast<const void *>(lin.w.w),
			              static_cast<const void *>(lin.b.p), y, lin.w.rows, lin.w.cols,
			              has_bias, res_u32);
		}
		return launch(fn_.gemm_f16, (lin.w.rows + 63u) / 64u, (rows + 63u) / 64u, 128u, x,
		              static_cast<const void *>(lin.w.w),
		              static_cast<const void *>(lin.b.p), y, rows, lin.w.rows, lin.w.cols,
		              has_bias, res_u32);
	}

	int linear_f32(const void *x, uint32_t rows, const DevLinearF32 &lin, void *y,
	               bool add_residual = false)
	{
		if (rows == 0u)
			return 0;
		const uint32_t has_bias = lin.b.p != nullptr ? 1u : 0u;
		const uint32_t res_u32 = add_residual ? 1u : 0u;
		return launch(fn_.gemm_f32, (lin.w.rows + 31u) / 32u, (rows + 31u) / 32u, 256u, x,
		              static_cast<const void *>(lin.w.w),
		              static_cast<const void *>(lin.b.p), y, rows, lin.w.rows, lin.w.cols,
		              has_bias, res_u32);
	}

	int run_qwen3_layer_f16(const DevQwen3LayerF16 &lw, uint32_t n_tokens, uint32_t start_pos,
	                        uint32_t hidden, uint32_t n_heads, uint32_t n_kv_heads,
	                        uint32_t head_dim, uint32_t inter, float rms_eps,
	                        const DevVec &inv_freq, void *h, void *k_cache, void *v_cache,
	                        void *norm_buf, void *q_buf, void *k_buf, void *attn_buf,
	                        void *gate_buf, void *up_buf)
	{
		const uint32_t kv_dim = n_kv_heads * head_dim;
		const uint32_t kv_len = start_pos + n_tokens;
		void *v_dst = static_cast<uint8_t *>(v_cache) +
		              static_cast<size_t>(start_pos) * kv_dim * sizeof(float);

		int rc = rmsnorm(h, lw.input_ln, norm_buf, n_tokens, hidden, rms_eps);
		if (rc == 0)
			rc = linear_f16(norm_buf, n_tokens, lw.q_proj, q_buf);
		if (rc == 0)
			rc = linear_f16(norm_buf, n_tokens, lw.k_proj, k_buf);
		if (rc == 0)
			rc = linear_f16(norm_buf, n_tokens, lw.v_proj, v_dst);
		if (rc == 0) {
			/* Talker & CodePredictor 1D RoPE both use NeoX half-split rotate_half. */
			rc = launch(fn_.qk_norm_rope, n_tokens, n_heads + n_kv_heads, 256u, q_buf,
			            static_cast<const void *>(k_buf), k_cache,
			            static_cast<const void *>(lw.q_norm.p),
			            static_cast<const void *>(lw.k_norm.p),
			            static_cast<const void *>(inv_freq.p), n_tokens, start_pos,
			            n_heads, n_kv_heads, head_dim, rms_eps, 0u);
		}
		if (rc == 0) {
			rc = launch(fn_.gqa_attn, n_tokens, n_heads, 256u,
			            static_cast<const void *>(q_buf),
			            static_cast<const void *>(k_cache),
			            static_cast<const void *>(v_cache), attn_buf, n_tokens,
			            start_pos, kv_len, n_heads, n_kv_heads, head_dim, 0u);
		}
		if (rc == 0)
			rc = linear_f16(attn_buf, n_tokens, lw.o_proj, h, true);
		if (rc == 0)
			rc = rmsnorm(h, lw.post_attn_ln, norm_buf, n_tokens, hidden, rms_eps);
		if (rc == 0)
			rc = linear_f16(norm_buf, n_tokens, lw.gate_proj, gate_buf);
		if (rc == 0)
			rc = linear_f16(norm_buf, n_tokens, lw.up_proj, up_buf);
		if (rc == 0) {
			const uint64_t mid_elems = static_cast<uint64_t>(n_tokens) * inter;
			rc = launch(fn_.swiglu, blocks_for(mid_elems), 1u, 256u,
			            static_cast<const void *>(gate_buf),
			            static_cast<const void *>(up_buf), gate_buf, mid_elems);
		}
		if (rc == 0)
			rc = linear_f16(gate_buf, n_tokens, lw.down_proj, h, true);
		return rc;
	}

	int run_qwen3_layer_f32(const DevQwen3LayerF32 &lw, uint32_t n_tokens, uint32_t hidden,
	                        uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
	                        uint32_t inter, float rms_eps, const DevVec &inv_freq,
	                        uint32_t sliding_window, void *h, void *k_cache, void *v_cache,
	                        void *norm_buf, void *q_buf, void *k_buf, void *attn_buf,
	                        void *proj_buf, void *gate_buf, void *up_buf)
	{
		int rc = rmsnorm(h, lw.input_ln, norm_buf, n_tokens, hidden, rms_eps);
		if (rc == 0)
			rc = linear_f32(norm_buf, n_tokens, lw.q_proj, q_buf);
		if (rc == 0)
			rc = linear_f32(norm_buf, n_tokens, lw.k_proj, k_buf);
		if (rc == 0)
			rc = linear_f32(norm_buf, n_tokens, lw.v_proj, v_cache);
		if (rc == 0) {
			rc = launch(fn_.qk_norm_rope, n_tokens, n_heads + n_kv_heads, 256u, q_buf,
			            static_cast<const void *>(k_buf), k_cache,
			            static_cast<const void *>(lw.q_norm.p),
			            static_cast<const void *>(lw.k_norm.p),
			            static_cast<const void *>(inv_freq.p), n_tokens, 0u, n_heads,
			            n_kv_heads, head_dim, rms_eps, 0u);
		}
		if (rc == 0) {
			rc = launch(fn_.gqa_attn, n_tokens, n_heads, 256u,
			            static_cast<const void *>(q_buf),
			            static_cast<const void *>(k_cache),
			            static_cast<const void *>(v_cache), attn_buf, n_tokens, 0u,
			            n_tokens, n_heads, n_kv_heads, head_dim, sliding_window);
		}
		if (rc == 0) {
			if (lw.attn_scale.p != nullptr) {
				rc = linear_f32(attn_buf, n_tokens, lw.o_proj, proj_buf, false);
				if (rc == 0) {
					const uint64_t elems =
						static_cast<uint64_t>(n_tokens) * hidden;
					rc = launch(fn_.layer_scale_add, blocks_for(elems), 1u,
					            256u, h, static_cast<const void *>(proj_buf),
					            static_cast<const void *>(lw.attn_scale.p),
					            n_tokens, hidden);
				}
			} else {
				rc = linear_f32(attn_buf, n_tokens, lw.o_proj, h, true);
			}
		}
		if (rc == 0)
			rc = rmsnorm(h, lw.post_attn_ln, norm_buf, n_tokens, hidden, rms_eps);
		if (rc == 0)
			rc = linear_f32(norm_buf, n_tokens, lw.gate_proj, gate_buf);
		if (rc == 0)
			rc = linear_f32(norm_buf, n_tokens, lw.up_proj, up_buf);
		if (rc == 0) {
			const uint64_t mid_elems = static_cast<uint64_t>(n_tokens) * inter;
			rc = launch(fn_.swiglu, blocks_for(mid_elems), 1u, 256u,
			            static_cast<const void *>(gate_buf),
			            static_cast<const void *>(up_buf), gate_buf, mid_elems);
		}
		if (rc == 0) {
			if (lw.mlp_scale.p != nullptr) {
				rc = linear_f32(gate_buf, n_tokens, lw.down_proj, proj_buf, false);
				if (rc == 0) {
					const uint64_t elems =
						static_cast<uint64_t>(n_tokens) * hidden;
					rc = launch(fn_.layer_scale_add, blocks_for(elems), 1u,
					            256u, h, static_cast<const void *>(proj_buf),
					            static_cast<const void *>(lw.mlp_scale.p),
					            n_tokens, hidden);
				}
			} else {
				rc = linear_f32(gate_buf, n_tokens, lw.down_proj, h, true);
			}
		}
		return rc;
	}

	int reserve_talker(uint32_t n_tokens, std::string *err)
	{
		uint32_t q_dim = 0u;
		uint32_t kv_dim = 0u;
		size_t h_bytes = 0u;
		size_t q_bytes = 0u;
		size_t kv_bytes = 0u;
		size_t inter_bytes = 0u;
		if (!checked_mul_u32_bound(cfg_.num_attention_heads, cfg_.head_dim, kMaxKernelElems,
		                           q_dim) ||
		    !checked_mul_u32_bound(cfg_.num_key_value_heads, cfg_.head_dim, kMaxKernelElems,
		                           kv_dim) ||
		    !checked_elem_bytes(n_tokens, cfg_.hidden_size, sizeof(float), h_bytes) ||
		    !checked_elem_bytes(n_tokens, q_dim, sizeof(float), q_bytes) ||
		    !checked_elem_bytes(n_tokens, kv_dim, sizeof(float), kv_bytes) ||
		    !checked_elem_bytes(n_tokens, cfg_.intermediate_size, sizeof(float),
		                        inter_bytes)) {
			set_err(err, "HipTtsBackend: Talker scratch size overflow");
			return -EINVAL;
		}

		int rc = reserve(tk_h_, h_bytes);
		if (rc == 0)
			rc = reserve(tk_norm_, h_bytes);
		if (rc == 0)
			rc = reserve(tk_q_, q_bytes);
		if (rc == 0)
			rc = reserve(tk_k_, kv_bytes);
		if (rc == 0)
			rc = reserve(tk_attn_, q_bytes);
		if (rc == 0)
			rc = reserve(tk_gate_, inter_bytes);
		if (rc == 0)
			rc = reserve(tk_up_, inter_bytes);
		if (rc != 0)
			set_err(err, "HipTtsBackend: Talker scratch allocation failed");
		return rc;
	}

	int talker_forward_impl(const float *inputs_embeds, uint32_t n_tokens, uint32_t start_pos,
	                        std::vector<float> &out_last_hidden, std::vector<float> &out_logits,
	                        std::string *err)
	{
		int rc = ensure_talker_kv(start_pos + n_tokens, err);
		if (rc == 0 && start_pos > talker_kv_len_) {
			const uint32_t kv_dim = cfg_.num_key_value_heads * cfg_.head_dim;
			const size_t gap_off =
				static_cast<size_t>(talker_kv_len_) * kv_dim * sizeof(float);
			const size_t gap_bytes = static_cast<size_t>(start_pos - talker_kv_len_) *
			                         kv_dim * sizeof(float);
			for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
				if (api_.hipMemsetAsync(static_cast<uint8_t *>(talker_k_[l].p) +
				                                gap_off,
				                        0, gap_bytes, stream_) != kHipSuccess ||
				    api_.hipMemsetAsync(static_cast<uint8_t *>(talker_v_[l].p) +
				                                gap_off,
				                        0, gap_bytes, stream_) != kHipSuccess) {
					set_err(err, "HipTtsBackend: Talker KV gap zeroing failed");
					return -EIO;
				}
			}
		}
		if (rc == 0)
			rc = reserve_talker(n_tokens, err);
		if (rc != 0)
			return rc;

		const size_t in_bytes =
			static_cast<size_t>(n_tokens) * cfg_.hidden_size * sizeof(float);
		rc = upload(tk_h_.p, inputs_embeds, in_bytes);
		if (rc != 0) {
			set_err(err, "HipTtsBackend: Talker embedding upload failed");
			return rc;
		}

		for (uint32_t l = 0u; rc == 0 && l < cfg_.num_hidden_layers; ++l) {
			rc = run_qwen3_layer_f16(
				talker_layers_[l], n_tokens, start_pos, cfg_.hidden_size,
				cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
				cfg_.intermediate_size, cfg_.rms_norm_eps, talker_inv_freq_,
				tk_h_.p, talker_k_[l].p, talker_v_[l].p, tk_norm_.p, tk_q_.p,
				tk_k_.p, tk_attn_.p, tk_gate_.p, tk_up_.p);
		}
		if (rc == 0) {
			const void *last_h = static_cast<const uint8_t *>(tk_h_.p) +
			                     static_cast<size_t>(n_tokens - 1u) * cfg_.hidden_size *
			                             sizeof(float);
			rc = rmsnorm(last_h, talker_norm_, tk_last_norm_.p, 1u, cfg_.hidden_size,
			             cfg_.rms_norm_eps);
		}
		if (rc == 0)
			rc = linear_f16(tk_last_norm_.p, 1u, talker_codec_head_, tk_logits_.p);
		if (rc != 0) {
			set_err(err, "HipTtsBackend: Talker kernel launch failed");
			return rc;
		}

		out_last_hidden.resize(cfg_.hidden_size);
		out_logits.resize(cfg_.vocab_size);
		if (api_.hipMemcpyAsync(out_last_hidden.data(), tk_last_norm_.p,
		                        static_cast<size_t>(cfg_.hidden_size) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess ||
		    api_.hipMemcpyAsync(out_logits.data(), tk_logits_.p,
		                        static_cast<size_t>(cfg_.vocab_size) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipTtsBackend: Talker D2H copy failed");
			return -EIO;
		}
		return 0;
	}

	int reserve_cp(uint32_t n_tokens, std::string *err)
	{
		const size_t h_bytes =
			static_cast<size_t>(n_tokens) * cfg_.cp_hidden_size * sizeof(float);
		const size_t q_bytes = static_cast<size_t>(n_tokens) * cfg_.cp_num_attention_heads *
		                       cfg_.cp_head_dim * sizeof(float);
		const size_t kv_bytes = static_cast<size_t>(n_tokens) *
		                        cfg_.cp_num_key_value_heads * cfg_.cp_head_dim *
		                        sizeof(float);
		const size_t inter_bytes =
			static_cast<size_t>(n_tokens) * cfg_.cp_intermediate_size * sizeof(float);

		int rc = 0;
		if (has_small_to_mtp_) {
			rc = reserve(cp_in_, static_cast<size_t>(n_tokens) * cfg_.hidden_size *
			                             sizeof(float));
		}
		if (rc == 0)
			rc = reserve(cp_h_, h_bytes);
		if (rc == 0)
			rc = reserve(cp_norm_buf_, h_bytes);
		if (rc == 0)
			rc = reserve(cp_q_, q_bytes);
		if (rc == 0)
			rc = reserve(cp_k_buf_, kv_bytes);
		if (rc == 0)
			rc = reserve(cp_attn_, q_bytes);
		if (rc == 0)
			rc = reserve(cp_gate_, inter_bytes);
		if (rc == 0)
			rc = reserve(cp_up_, inter_bytes);
		if (rc != 0)
			set_err(err, "HipTtsBackend: CodePredictor scratch allocation failed");
		return rc;
	}

	int code_predictor_step_impl(const float *inputs_embeds, uint32_t n_tokens,
	                             uint32_t start_pos, uint32_t group_idx,
	                             std::vector<float> &out_logits, std::string *err)
	{
		if (!has_small_to_mtp_ && cfg_.hidden_size != cfg_.cp_hidden_size) {
			set_err(err, "HipTtsBackend: hidden_size != cp_hidden_size without "
			             "small_to_mtp_projection");
			return -EINVAL;
		}
		int rc = reserve_cp(n_tokens, err);
		if (rc != 0)
			return rc;

		const size_t in_bytes =
			static_cast<size_t>(n_tokens) * cfg_.hidden_size * sizeof(float);
		if (has_small_to_mtp_) {
			rc = upload(cp_in_.p, inputs_embeds, in_bytes);
			if (rc == 0)
				rc = linear_f16(cp_in_.p, n_tokens, small_to_mtp_proj_, cp_h_.p);
		} else {
			rc = upload(cp_h_.p, inputs_embeds, in_bytes);
		}
		if (rc != 0) {
			set_err(err, "HipTtsBackend: CodePredictor input setup failed");
			return rc;
		}

		for (uint32_t l = 0u; rc == 0 && l < cfg_.cp_num_hidden_layers; ++l) {
			rc = run_qwen3_layer_f16(
				cp_layers_[l], n_tokens, start_pos, cfg_.cp_hidden_size,
				cfg_.cp_num_attention_heads, cfg_.cp_num_key_value_heads,
				cfg_.cp_head_dim, cfg_.cp_intermediate_size, cfg_.cp_rms_norm_eps,
				cp_inv_freq_, cp_h_.p, cp_k_[l].p, cp_v_[l].p, cp_norm_buf_.p,
				cp_q_.p, cp_k_buf_.p, cp_attn_.p, cp_gate_.p, cp_up_.p);
		}
		if (rc == 0) {
			const void *last_h = static_cast<const uint8_t *>(cp_h_.p) +
			                     static_cast<size_t>(n_tokens - 1u) *
			                             cfg_.cp_hidden_size * sizeof(float);
			rc = rmsnorm(last_h, cp_norm_, cp_last_norm_.p, 1u, cfg_.cp_hidden_size,
			             cfg_.cp_rms_norm_eps);
		}
		if (rc == 0)
			rc = linear_f16(cp_last_norm_.p, 1u, cp_lm_heads_[group_idx], cp_logits_.p);
		if (rc != 0) {
			set_err(err, "HipTtsBackend: CodePredictor kernel launch failed");
			return rc;
		}

		out_logits.resize(cfg_.cp_vocab_size);
		if (api_.hipMemcpyAsync(out_logits.data(), cp_logits_.p,
		                        static_cast<size_t>(cfg_.cp_vocab_size) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipTtsBackend: CodePredictor logits D2H copy failed");
			return -EIO;
		}
		return 0;
	}

	int reserve_decoder(uint32_t T, uint32_t total_pcm, std::string *err)
	{
		const uint32_t G = cfg_.num_code_groups;
		const uint32_t vq_dim = dec_.vq_dim;
		const uint32_t cb_dim = cfg_.dec_codebook_dim;
		const uint32_t lat = cfg_.dec_latent_dim;
		const uint32_t pt_h = cfg_.dec_hidden_size;
		const uint32_t pt_inter = cfg_.dec_intermediate_size;

		uint32_t pt_q = 0u;
		uint32_t pt_kv = 0u;
		uint32_t max_feat_elems = 0u;
		if (T > kMaxKernelElems || total_pcm > kMaxKernelElems ||
		    !checked_mul_u32_bound(cfg_.dec_num_attention_heads, cfg_.dec_head_dim,
		                           kMaxKernelElems, pt_q) ||
		    !checked_mul_u32_bound(cfg_.dec_num_key_value_heads, cfg_.dec_head_dim,
		                           kMaxKernelElems, pt_kv) ||
		    !checked_mul_u32_bound(lat, T, kMaxKernelElems, max_feat_elems)) {
			set_err(err, "HipTtsBackend: 12 Hz Decoder buffer size overflow");
			return -EINVAL;
		}

		uint32_t cur_T = T;
		for (size_t i = 0u; i < dec_.upsample.size(); ++i) {
			uint32_t four_lat = 0u;
			uint32_t stage_elems = 0u;
			if (!checked_mul_u32_bound(cur_T, dec_.upsample[i].conv_t.stride,
			                           kMaxKernelElems, cur_T) ||
			    !checked_mul_u32_bound(4u, lat, kMaxKernelElems, four_lat) ||
			    !checked_mul_u32_bound(four_lat, cur_T, kMaxKernelElems, stage_elems)) {
				set_err(err, "HipTtsBackend: 12 Hz Decoder upsample size overflow");
				return -EINVAL;
			}
			max_feat_elems = std::max(max_feat_elems, stage_elems);
		}

		uint32_t cur_C = cfg_.dec_decoder_dim;
		uint32_t feat_elems = 0u;
		if (!checked_mul_u32_bound(cur_C, cur_T, kMaxKernelElems, feat_elems)) {
			set_err(err, "HipTtsBackend: 12 Hz Decoder feature size overflow");
			return -EINVAL;
		}
		max_feat_elems = std::max(max_feat_elems, feat_elems);

		for (size_t b = 0u; b < dec_.dec_blocks.size(); ++b) {
			const auto &blk = dec_.dec_blocks[b];
			if (!checked_mul_u32_bound(cur_T, blk.conv_t.stride, kMaxKernelElems,
			                           cur_T)) {
				set_err(err, "HipTtsBackend: 12 Hz Decoder upsample size overflow");
				return -EINVAL;
			}
			cur_C = blk.conv_t.out_ch;
			if (!checked_mul_u32_bound(cur_C, cur_T, kMaxKernelElems, feat_elems)) {
				set_err(err, "HipTtsBackend: 12 Hz Decoder feature size overflow");
				return -EINVAL;
			}
			max_feat_elems = std::max(max_feat_elems, feat_elems);
		}

		size_t codes_bytes = 0u;
		size_t vq_bytes = 0u;
		size_t cb_bytes = 0u;
		size_t pt_ab_bytes = 0u;
		size_t pt_h_bytes = 0u;
		size_t pt_q_bytes = 0u;
		size_t pt_kv_bytes = 0u;
		size_t pt_inter_bytes = 0u;
		size_t feat_bytes = 0u;
		size_t pcm_bytes = 0u;
		if (!checked_elem_bytes(T, G, sizeof(int32_t), codes_bytes) ||
		    !checked_elem_bytes(T, vq_dim, sizeof(float), vq_bytes) ||
		    !checked_elem_bytes(T, cb_dim, sizeof(float), cb_bytes) ||
		    !checked_elem_bytes(T, std::max(lat, pt_h), sizeof(float), pt_ab_bytes) ||
		    !checked_elem_bytes(T, pt_h, sizeof(float), pt_h_bytes) ||
		    !checked_elem_bytes(T, pt_q, sizeof(float), pt_q_bytes) ||
		    !checked_elem_bytes(T, pt_kv, sizeof(float), pt_kv_bytes) ||
		    !checked_elem_bytes(T, pt_inter, sizeof(float), pt_inter_bytes) ||
		    !checked_bytes(static_cast<size_t>(max_feat_elems), sizeof(float),
		                   feat_bytes) ||
		    !checked_bytes(static_cast<size_t>(total_pcm), sizeof(float), pcm_bytes)) {
			set_err(err, "HipTtsBackend: 12 Hz Decoder buffer size overflow");
			return -EINVAL;
		}

		int rc = reserve(dec_codes_, codes_bytes);
		if (rc == 0)
			rc = reserve(dec_vq_a_, vq_bytes);
		if (rc == 0)
			rc = reserve(dec_vq_b_, vq_bytes);
		if (rc == 0)
			rc = reserve(dec_cb_tc_, cb_bytes);
		if (rc == 0)
			rc = reserve(dec_cb_ct_, cb_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_a_, pt_ab_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_b_, pt_ab_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_norm_, pt_h_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_q_, pt_q_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_k_tmp_, pt_kv_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_k_cache_, pt_kv_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_v_cache_, pt_kv_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_attn_, pt_q_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_proj_, pt_h_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_gate_, pt_inter_bytes);
		if (rc == 0)
			rc = reserve(dec_pt_up_, pt_inter_bytes);
		if (rc == 0)
			rc = reserve(dec_feat_a_, feat_bytes);
		if (rc == 0)
			rc = reserve(dec_feat_b_, feat_bytes);
		if (rc == 0)
			rc = reserve(dec_feat_c_, feat_bytes);
		if (rc == 0)
			rc = reserve(dec_pcm_, pcm_bytes);
		if (rc != 0)
			set_err(err, "HipTtsBackend: 12 Hz Decoder scratch allocation failed");
		return rc;
	}

	int conv1d(const void *in, const DevConv1dF32 &c, void *out, uint32_t T,
	           bool add_residual = false)
	{
		const uint32_t res_u32 = add_residual ? 1u : 0u;
		return launch(fn_.causal_conv1d, blocks_for(T), c.out_ch, 256u, in,
		              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p),
		              out, c.in_ch, c.out_ch, T, c.ksize, c.dilation, c.groups, res_u32);
	}

	int conv_transpose1d(const void *in, const DevConvTranspose1dF32 &ct, void *out,
	                     uint32_t T_in, uint32_t T_out)
	{
		return launch(fn_.causal_conv_transpose1d, blocks_for(T_out), ct.out_ch, 256u, in,
		              static_cast<const void *>(ct.w.p), static_cast<const void *>(ct.b.p),
		              out, ct.in_ch, ct.out_ch, T_in, T_out, ct.ksize, ct.stride);
	}

	int snake_beta(const void *in, const DevSnakeBetaF32 &sb, void *out, uint32_t C, uint32_t T)
	{
		return launch(fn_.snake_beta, blocks_for(T), C, 256u, in,
		              static_cast<const void *>(sb.alpha.p),
		              static_cast<const void *>(sb.beta.p), out, C, T);
	}

	int transpose_f32(const void *in, void *out, uint32_t rows, uint32_t cols)
	{
		const unsigned int gx = (cols + 15u) / 16u;
		const unsigned int gy = (rows + 15u) / 16u;
		return launch(fn_.transpose, gx, gy, 256u, in, out, rows, cols);
	}

	int decode_audio_codes_impl(const int32_t *codes, uint32_t T, uint32_t total_pcm,
	                            std::vector<float> &out_pcm_24k, std::string *err)
	{
		int rc = reserve_decoder(T, total_pcm, err);
		if (rc != 0)
			return rc;

		const uint32_t G = cfg_.num_code_groups;
		rc = upload(dec_codes_.p, codes, static_cast<size_t>(T) * G * sizeof(int32_t));
		if (rc != 0) {
			set_err(err, "HipTtsBackend: codec upload failed");
			return rc;
		}

		const uint32_t vq_dim = dec_.vq_dim;
		const uint32_t cb_dim = cfg_.dec_codebook_dim;
		const uint32_t lat = cfg_.dec_latent_dim;
		const uint32_t pt_h = cfg_.dec_hidden_size;

		/* 1. RVQ lookup + projections -> z_ct [cb_dim, T] */
		rc = launch(fn_.rvq_lookup, blocks_for(static_cast<uint64_t>(T) * vq_dim), 1u, 256u,
		            static_cast<const void *>(dec_codes_.p),
		            static_cast<const void *>(dec_.rvq_first_cb.p),
		            static_cast<const void *>(dec_.rvq_rest_cbs.p), dec_vq_a_.p,
		            dec_vq_b_.p, T, G, cfg_.dec_codebook_size, vq_dim);
		if (rc == 0)
			rc = linear_f32(dec_vq_a_.p, T, dec_.rvq_first_out_proj, dec_cb_tc_.p);
		if (rc == 0)
			rc = linear_f32(dec_vq_b_.p, T, dec_.rvq_rest_out_proj, dec_cb_tc_.p, true);
		if (rc == 0)
			rc = transpose_f32(dec_cb_tc_.p, dec_cb_ct_.p, T, cb_dim);

		/* 2. Pre-conv -> [lat, T] */
		if (rc == 0)
			rc = conv1d(dec_cb_ct_.p, dec_.pre_conv, dec_pt_a_.p, T);

		/* 3. Pre-transformer */
		if (rc == 0)
			rc = transpose_f32(dec_pt_a_.p, dec_pt_b_.p, lat, T);
		if (rc == 0)
			rc = linear_f32(dec_pt_b_.p, T, dec_.pre_tf_in_proj, dec_pt_a_.p);

		for (uint32_t l = 0u; rc == 0 && l < cfg_.dec_num_hidden_layers; ++l) {
			rc = run_qwen3_layer_f32(
				dec_.pre_tf_layers[l], T, pt_h, cfg_.dec_num_attention_heads,
				cfg_.dec_num_key_value_heads, cfg_.dec_head_dim,
				cfg_.dec_intermediate_size, cfg_.dec_rms_norm_eps, dec_inv_freq_,
				cfg_.dec_sliding_window, dec_pt_a_.p, dec_pt_k_cache_.p,
				dec_pt_v_cache_.p, dec_pt_norm_.p, dec_pt_q_.p, dec_pt_k_tmp_.p,
				dec_pt_attn_.p, dec_pt_proj_.p, dec_pt_gate_.p, dec_pt_up_.p);
		}
		if (rc == 0)
			rc = rmsnorm(dec_pt_a_.p, dec_.pre_tf_norm, dec_pt_norm_.p, T, pt_h,
			             cfg_.dec_rms_norm_eps);
		if (rc == 0)
			rc = linear_f32(dec_pt_norm_.p, T, dec_.pre_tf_out_proj, dec_pt_b_.p);
		if (rc == 0)
			rc = transpose_f32(dec_pt_b_.p, dec_feat_a_.p, T, lat);

		/* 4. Upsample stages: CausalConvTranspose1d + ConvNeXtBlock */
		ScratchBuf *cur_buf = &dec_feat_a_;
		ScratchBuf *tmp1 = &dec_feat_b_;
		ScratchBuf *tmp2 = &dec_feat_c_;
		uint32_t cur_T = T;
		for (size_t i = 0u; rc == 0 && i < dec_.upsample.size(); ++i) {
			const auto &st = dec_.upsample[i];
			const uint32_t next_T = cur_T * st.conv_t.stride;
			rc = conv_transpose1d(cur_buf->p, st.conv_t, tmp2->p, cur_T, next_T);
			std::swap(cur_buf, tmp2);
			if (rc == 0)
				rc = conv1d(cur_buf->p, st.convnext.dwconv, tmp1->p, next_T);
			if (rc == 0) {
				rc = launch(fn_.layernorm, next_T, 1u, 256u,
				            static_cast<const void *>(tmp1->p),
				            static_cast<const void *>(st.convnext.norm_w.p),
				            static_cast<const void *>(st.convnext.norm_b.p),
				            tmp2->p, lat, next_T, 1e-6f);
			}
			if (rc == 0)
				rc = linear_f32(tmp2->p, next_T, st.convnext.pwconv1, tmp1->p);
			if (rc == 0) {
				const uint64_t pw_elems = static_cast<uint64_t>(next_T) * 4u * lat;
				rc = launch(fn_.gelu_exact, blocks_for(pw_elems), 1u, 256u,
				            static_cast<const void *>(tmp1->p), tmp1->p, pw_elems);
			}
			if (rc == 0)
				rc = linear_f32(tmp1->p, next_T, st.convnext.pwconv2, tmp2->p);
			if (rc == 0) {
				rc = launch(fn_.gamma_res_add, blocks_for(next_T), lat, 256u,
				            cur_buf->p, static_cast<const void *>(tmp2->p),
				            static_cast<const void *>(st.convnext.gamma.p), lat,
				            next_T);
			}
			cur_T = next_T;
		}

		/* 5. BigVGAN Decoder */
		uint32_t cur_C = cfg_.dec_decoder_dim;
		if (rc == 0) {
			rc = conv1d(cur_buf->p, dec_.dec_in_conv, tmp1->p, cur_T);
			std::swap(cur_buf, tmp1);
		}
		for (size_t b = 0u; rc == 0 && b < dec_.dec_blocks.size(); ++b) {
			const auto &blk = dec_.dec_blocks[b];
			const uint32_t r = blk.conv_t.stride;
			const uint32_t c_out = blk.conv_t.out_ch;
			const uint32_t next_T = cur_T * r;
			rc = snake_beta(cur_buf->p, blk.snake, tmp1->p, cur_C, cur_T);
			if (rc == 0) {
				rc = conv_transpose1d(tmp1->p, blk.conv_t, tmp2->p, cur_T, next_T);
				std::swap(cur_buf, tmp2);
			}
			cur_C = c_out;
			cur_T = next_T;
			for (size_t u = 0u; rc == 0 && u < 3u; ++u) {
				const auto &ru = blk.res_units[u];
				rc = snake_beta(cur_buf->p, ru.act1, tmp1->p, cur_C, cur_T);
				if (rc == 0)
					rc = conv1d(tmp1->p, ru.conv1, tmp2->p, cur_T);
				if (rc == 0)
					rc = snake_beta(tmp2->p, ru.act2, tmp1->p, cur_C, cur_T);
				if (rc == 0)
					rc = conv1d(tmp1->p, ru.conv2, cur_buf->p, cur_T, true);
			}
		}

		if (rc == 0)
			rc = snake_beta(cur_buf->p, dec_.dec_out_snake, tmp1->p, cur_C, cur_T);
		if (rc == 0)
			rc = conv1d(tmp1->p, dec_.dec_out_conv, dec_pcm_.p, cur_T);
		if (rc == 0) {
			rc = launch(fn_.clamp, blocks_for(cur_T), 1u, 256u,
			            static_cast<const void *>(dec_pcm_.p), dec_pcm_.p,
			            static_cast<uint64_t>(cur_T), -1.0f, 1.0f);
		}
		if (rc != 0) {
			set_err(err, "HipTtsBackend: 12 Hz Decoder kernel launch failed");
			return rc;
		}

		out_pcm_24k.resize(cur_T);
		if (api_.hipMemcpyAsync(out_pcm_24k.data(), dec_pcm_.p,
		                        static_cast<size_t>(cur_T) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipTtsBackend: PCM D2H copy failed");
			return -EIO;
		}
		return 0;
	}

	Api api_;
	hipModule_t module_ = nullptr;
	hipStream_t stream_ = nullptr;
	hipEvent_t event_ = nullptr;
	Fns fn_;

	Qwen3TtsConfig cfg_;
	bool initialized_ = false;
	bool has_small_to_mtp_ = false;
	uint32_t talker_kv_cap_ = 0u;
	uint32_t talker_kv_len_ = 0u;
	std::vector<Alloc> allocs_;

	DevVec talker_inv_freq_;
	DevVec cp_inv_freq_;
	DevVec dec_inv_freq_;
	std::vector<DevQwen3LayerF16> talker_layers_;
	DevVec talker_norm_;
	DevLinearF16 talker_codec_head_;
	DevLinearF16 small_to_mtp_proj_;
	std::vector<DevQwen3LayerF16> cp_layers_;
	DevVec cp_norm_;
	std::vector<DevLinearF16> cp_lm_heads_;
	DevSpeechDecoderF32 dec_;

	std::vector<ScratchBuf> talker_k_;
	std::vector<ScratchBuf> talker_v_;
	std::vector<ScratchBuf> cp_k_;
	std::vector<ScratchBuf> cp_v_;

	ScratchBuf tk_h_;
	ScratchBuf tk_norm_;
	ScratchBuf tk_q_;
	ScratchBuf tk_k_;
	ScratchBuf tk_attn_;
	ScratchBuf tk_gate_;
	ScratchBuf tk_up_;
	ScratchBuf tk_last_norm_;
	ScratchBuf tk_logits_;

	ScratchBuf cp_in_;
	ScratchBuf cp_h_;
	ScratchBuf cp_norm_buf_;
	ScratchBuf cp_q_;
	ScratchBuf cp_k_buf_;
	ScratchBuf cp_attn_;
	ScratchBuf cp_gate_;
	ScratchBuf cp_up_;
	ScratchBuf cp_last_norm_;
	ScratchBuf cp_logits_;

	ScratchBuf dec_codes_;
	ScratchBuf dec_vq_a_;
	ScratchBuf dec_vq_b_;
	ScratchBuf dec_cb_tc_;
	ScratchBuf dec_cb_ct_;
	ScratchBuf dec_pt_a_;
	ScratchBuf dec_pt_b_;
	ScratchBuf dec_pt_norm_;
	ScratchBuf dec_pt_q_;
	ScratchBuf dec_pt_k_tmp_;
	ScratchBuf dec_pt_k_cache_;
	ScratchBuf dec_pt_v_cache_;
	ScratchBuf dec_pt_attn_;
	ScratchBuf dec_pt_proj_;
	ScratchBuf dec_pt_gate_;
	ScratchBuf dec_pt_up_;
	ScratchBuf dec_feat_a_;
	ScratchBuf dec_feat_b_;
	ScratchBuf dec_feat_c_;
	ScratchBuf dec_pcm_;
};

} /* namespace */

std::unique_ptr<TtsBackend> create_hip_tts_backend()
{
	return std::make_unique<HipTtsBackend>();
}

} /* namespace cinder */
