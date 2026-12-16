/*
 * Cinder: engine/parakeet_hip.cpp
 *
 * HipParakeetBackend: NVIDIA Parakeet FastConformer-TDT speech-to-text backend
 * on an AMD Radeon AI PRO R9700 (gfx1201). Discovers libamdhip64.dylib and
 * r9700_ops.hsaco dynamically (honoring CINDER_HIP_LIB / CINDER_HSACO), loads
 * canonical encoder/decoder/joint weights once via parakeet_load_host_weights()
 * (ADR 0002 compliant, zero WeightFormat::* references), converts linear
 * projection matrices to FP16 while keeping convs, norms, biases, LSTM
 * weights/states, and activations in FP32, and executes all encoder/decoder/joint
 * steps on an owned HIP stream via engine/kernels/parakeet_ops.hip.
 */

#include "parakeet_backend.h"

#include "artifact_paths.h"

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
constexpr unsigned int kHipStreamNonBlocking = 1u;
constexpr unsigned int kHipEventDisableTiming = 2u;
constexpr uint32_t kParakeetMaxHeadDim = 256u; /* PK_ATTN_MAX_HEAD_DIM of parakeet_ops.hip */

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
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
		std::fprintf(stderr, "HipParakeetBackend: missing symbol '%s'\n", name);
		out = nullptr;
		return false;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

uint32_t conv2d_out_dim(uint32_t in_d, uint32_t k, uint32_t s, uint32_t p)
{
	return (in_d + 2u * p - k) / s + 1u;
}

void build_rel_pos_table(uint32_t max_len, uint32_t d_model, std::vector<float> &out)
{
	const uint32_t rows = 2u * max_len - 1u;
	out.assign(static_cast<size_t>(rows) * d_model, 0.0f);
	const uint32_t half = d_model / 2u;
	const double log_scale = -std::log(10000.0) / static_cast<double>(d_model);
	for (uint32_t idx = 0u; idx < rows; ++idx) {
		const double pos = static_cast<double>(max_len - 1u) - static_cast<double>(idx);
		float *row = out.data() + static_cast<size_t>(idx) * d_model;
		for (uint32_t i = 0u; i < half; ++i) {
			const double div_term = std::exp(static_cast<double>(2u * i) * log_scale);
			const double ang = pos * div_term;
			row[2u * i] = static_cast<float>(std::sin(ang));
			row[2u * i + 1u] = static_cast<float>(std::cos(ang));
		}
	}
}

struct DevMat {
	void *w = nullptr; /* FP16 bits [rows, cols] */
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevVec {
	void *p = nullptr; /* FP32 [n] */
	uint32_t n = 0u;
};

struct DevLayerNorm {
	DevVec w;
	DevVec b;
};

struct DevLinear {
	DevMat w;
	DevVec b;
};

struct DevConv2d {
	DevVec w;
	DevVec b;
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t kh = 0u;
	uint32_t kw = 0u;
	uint32_t groups = 1u;
	uint32_t stride = 1u;
	uint32_t pad = 0u;
};

struct DevDepthwiseConv1d {
	DevVec w;
	DevVec b;
	uint32_t channels = 0u;
	uint32_t kernel_size = 0u;
};

struct DevEncLayer {
	DevLayerNorm norm_ff1;
	DevLinear ff1_l1;
	DevLinear ff1_l2;

	DevLayerNorm norm_self_att;
	DevLinear q_proj;
	DevLinear k_proj;
	DevLinear v_proj;
	DevLinear pos_proj;
	DevLinear out_proj;
	DevVec pos_bias_u;
	DevVec pos_bias_v;

	DevLayerNorm norm_conv;
	DevLinear conv_pw1;
	DevDepthwiseConv1d conv_dw;
	DevLinear conv_pw2;

	DevLayerNorm norm_ff2;
	DevLinear ff2_l1;
	DevLinear ff2_l2;

	DevLayerNorm norm_out;
};

struct DevLstmLayer {
	uint32_t hidden_size = 0u;
	DevVec wx;
	DevVec wh;
	DevVec bias;
};

struct ScratchBuf {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipParakeetBackend final : public ParakeetBackend
{
public:
	~HipParakeetBackend() override
	{
		cleanup();
	}

	const char *name() const override
	{
		return "hip";
	}

	int init(const ModelStore &store, const ParakeetConfig &cfg, std::string *err) override
	{
		cleanup();
		if (!cfg.valid()) {
			set_err(err, "HipParakeetBackend: invalid ParakeetConfig");
			return -EINVAL;
		}
		if (cfg.head_dim() == 0u || cfg.head_dim() > kParakeetMaxHeadDim) {
			set_err(err, "HipParakeetBackend: head_dim exceeds HIP attention kernel "
			             "bound (256)");
			return -EINVAL;
		}

		ParakeetHostWeights w{};
		int rc = parakeet_load_host_weights(store, cfg, w, err);
		if (rc != 0)
			return rc;

		rc = init_runtime(err);
		if (rc == 0)
			rc = upload_weights(w, cfg, err);
		if (rc == 0)
			rc = allocate_persistent_buffers(cfg, err);
		if (rc == 0) {
			cfg_ = cfg;
			rc = reset_decoder_state_locked(err);
			const int src = sync();
			if (rc == 0 && src != 0) {
				set_err(err, "HipParakeetBackend: HIP stream synchronize failed");
				rc = src;
			}
		}
		if (rc != 0) {
			cleanup();
			return rc;
		}

		enc_frames_ = 0u;
		initialized_ = true;
		return 0;
	}

	int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	               uint32_t &out_enc_frames, std::string *err) override
	{
		out_enc_frames = 0u;
		if (!initialized_) {
			set_err(err, "HipParakeetBackend: not initialized");
			return -EINVAL;
		}
		if (!mel || n_mels != cfg_.feat_in || n_frames == 0u) {
			set_err(err, "HipParakeetBackend: invalid mel input dimensions");
			return -EINVAL;
		}
		const uint32_t T_enc = cfg_.subsampled_frames(n_frames);
		if (T_enc == 0u || T_enc > cfg_.pos_emb_max_len) {
			set_err(err, "HipParakeetBackend: subsampled encoder length exceeds "
			             "pos_emb_max_len");
			return -EINVAL;
		}

		enc_frames_ = 0u;
		const int rc = encode_mel_impl(mel, n_mels, n_frames, T_enc, err);
		const int src = sync();
		if (rc != 0)
			return rc;
		if (src != 0) {
			set_err(err, "HipParakeetBackend: HIP stream synchronize failed");
			return src;
		}
		enc_frames_ = T_enc;
		out_enc_frames = T_enc;
		return 0;
	}

	void reset_decoder_state() override
	{
		if (!initialized_)
			return;
		(void)reset_decoder_state_locked(nullptr);
		(void)sync();
	}

	int predict_step(int32_t token_id, std::vector<float> &out_pred, std::string *err) override
	{
		out_pred.clear();
		if (!initialized_) {
			set_err(err, "HipParakeetBackend: not initialized");
			return -EINVAL;
		}
		if (token_id > static_cast<int32_t>(cfg_.vocab_size)) {
			set_err(err, "HipParakeetBackend: token_id out of range in predict_step");
			return -EINVAL;
		}

		const int rc = predict_step_impl(token_id, out_pred, err);
		const int src = sync();
		if (rc != 0) {
			out_pred.clear();
			return rc;
		}
		if (src != 0) {
			out_pred.clear();
			set_err(err, "HipParakeetBackend: HIP stream synchronize failed");
			return src;
		}
		std::swap(lstm_h_, lstm_h_next_);
		return 0;
	}

	int joint_step(uint32_t frame_idx, const float *pred, uint32_t pred_dim,
	               std::vector<float> &out_logits, std::string *err) override
	{
		out_logits.clear();
		if (!initialized_ || enc_frames_ == 0u) {
			set_err(err, "HipParakeetBackend: encode_mel must run before joint_step");
			return -EINVAL;
		}
		if (frame_idx >= enc_frames_ || !pred || pred_dim != cfg_.pred_hidden) {
			set_err(err, "HipParakeetBackend: invalid frame_idx or pred vector in "
			             "joint_step");
			return -EINVAL;
		}

		const int rc = joint_step_impl(frame_idx, pred, pred_dim, out_logits, err);
		const int src = sync();
		if (rc != 0) {
			out_logits.clear();
			return rc;
		}
		if (src != 0) {
			out_logits.clear();
			set_err(err, "HipParakeetBackend: HIP stream synchronize failed");
			return src;
		}
		return 0;
	}

	int debug_copy_encoder_hidden(std::vector<float> &out, std::string *err) const override
	{
		if (!initialized_ || enc_frames_ == 0u || !enc_x_.p) {
			set_err(err, "HipParakeetBackend: no encoded hidden state available");
			return -EINVAL;
		}
		const size_t total = static_cast<size_t>(enc_frames_) * cfg_.d_model;
		out.resize(total);
		const hipError_t mrc =
			api_.hipMemcpyAsync(out.data(), enc_x_.p, total * sizeof(float),
		                            kHipMemcpyDeviceToHost, stream_);
		const int src = sync();
		if (mrc != kHipSuccess || src != 0) {
			out.clear();
			set_err(err, "HipParakeetBackend: failed copying encoder hidden states");
			return -EIO;
		}
		return 0;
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
		hipFunction_t transpose_ctw = nullptr;
		hipFunction_t conv2d = nullptr;
		hipFunction_t layernorm = nullptr;
		hipFunction_t gemm_f16 = nullptr;
		hipFunction_t rel_pos_attn = nullptr;
		hipFunction_t glu = nullptr;
		hipFunction_t dw_conv1d_silu = nullptr;
		hipFunction_t scaled_res_add = nullptr;
		hipFunction_t lstm_step = nullptr;
		hipFunction_t joint_relu = nullptr;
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
			set_err(err, "HipParakeetBackend: could not locate libamdhip64.dylib (set "
			             "CINDER_HIP_LIB)");
			return -ENODEV;
		}
		void *dl = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		if (!dl) {
			set_err(err,
			        std::string("HipParakeetBackend: dlopen failed: ") + dlerror());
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
			set_err(err, "HipParakeetBackend: HIP runtime is missing required symbols");
			return -ENOSYS;
		}
		api_ = a;

		int count = 0;
		if (api_.hipInit(0u) != kHipSuccess ||
		    api_.hipGetDeviceCount(&count) != kHipSuccess || count < 1) {
			set_err(err, "HipParakeetBackend: no HIP device available");
			return -ENODEV;
		}
		if (api_.hipSetDevice(0) != kHipSuccess) {
			set_err(err, "HipParakeetBackend: hipSetDevice(0) failed");
			return -EIO;
		}
		char name[128] = {};
		(void)api_.hipDeviceGetName(name, static_cast<int>(sizeof(name)), 0);
		if (api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking) != kHipSuccess ||
		    !stream_ ||
		    api_.hipEventCreateWithFlags(&event_, kHipEventDisableTiming) != kHipSuccess ||
		    !event_) {
			set_err(err, "HipParakeetBackend: stream / event creation failed");
			return -EIO;
		}

		const std::string code = resolve_code_path();
		if (code.empty()) {
			set_err(err, "HipParakeetBackend: could not locate r9700_ops.hsaco (set "
			             "CINDER_HSACO)");
			return -ENOENT;
		}
		std::vector<uint8_t> bytes;
		if (!read_binary_file(code, bytes)) {
			set_err(err,
			        "HipParakeetBackend: failed reading code object '" + code + "'");
			return -ENOENT;
		}
		const bool is_elf = bytes.size() >= 64u && bytes[0] == 0x7Fu && bytes[1] == 'E' &&
		                    bytes[2] == 'L' && bytes[3] == 'F';
		const bool is_bundle =
			bytes.size() >= 64u &&
			std::memcmp(bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		if (!is_elf && !is_bundle) {
			set_err(err,
			        "HipParakeetBackend: invalid code-object header in '" + code + "'");
			return -EINVAL;
		}
		if (api_.hipModuleLoadData(&module_, bytes.data()) != kHipSuccess || !module_) {
			set_err(err, "HipParakeetBackend: module load failed for '" + code + "'");
			return -EINVAL;
		}

		struct Spec {
			const char *name;
			hipFunction_t Fns::*slot;
		};
		static const Spec kSpecs[] = {
			{"parakeet_transpose_ctw_f32", &Fns::transpose_ctw},
			{"parakeet_conv2d_f32", &Fns::conv2d},
			{"parakeet_layernorm_f32", &Fns::layernorm},
			{"parakeet_gemm_f16_f32", &Fns::gemm_f16},
			{"parakeet_rel_pos_attn_f32", &Fns::rel_pos_attn},
			{"parakeet_glu_f32", &Fns::glu},
			{"parakeet_dw_conv1d_silu_f32", &Fns::dw_conv1d_silu},
			{"parakeet_scaled_res_add_f32", &Fns::scaled_res_add},
			{"parakeet_lstm_step_f32", &Fns::lstm_step},
			{"parakeet_joint_relu_f32", &Fns::joint_relu},
		};
		for (const auto &spec : kSpecs) {
			hipFunction_t &fn = fn_.*(spec.slot);
			if (api_.hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess ||
			    !fn) {
				set_err(err, std::string("HipParakeetBackend: code object missing "
				                         "kernel '") +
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
		api_ = Api{};
		module_ = nullptr;
		event_ = nullptr;
		stream_ = nullptr;
		fn_ = Fns{};
		cfg_ = ParakeetConfig{};
		initialized_ = false;
		enc_frames_ = 0u;

		pre_conv0_ = DevConv2d{};
		pre_conv2_ = DevConv2d{};
		pre_conv3_ = DevConv2d{};
		pre_conv5_ = DevConv2d{};
		pre_conv6_ = DevConv2d{};
		pre_out_ = DevLinear{};
		enc_layers_.clear();
		pos_table_ = DevVec{};
		pred_embed_ = DevVec{};
		pred_lstm_.clear();
		joint_enc_ = DevLinear{};
		joint_pred_ = DevLinear{};
		joint_out_ = DevLinear{};

		lstm_h_ = ScratchBuf{};
		lstm_h_next_ = ScratchBuf{};
		lstm_c_ = ScratchBuf{};
		joint_pred_in_ = ScratchBuf{};
		joint_pred_proj_ = ScratchBuf{};
		joint_relu_ = ScratchBuf{};
		joint_logits_ = ScratchBuf{};

		enc_mel_ = ScratchBuf{};
		enc_img_ = ScratchBuf{};
		enc_c0_ = ScratchBuf{};
		enc_c2_ = ScratchBuf{};
		enc_c3_ = ScratchBuf{};
		enc_c5_ = ScratchBuf{};
		enc_c6_ = ScratchBuf{};
		enc_flat_ = ScratchBuf{};
		enc_x_ = ScratchBuf{};
		enc_out_ = ScratchBuf{};
		enc_norm_ = ScratchBuf{};
		enc_ff_mid_ = ScratchBuf{};
		enc_q_ = ScratchBuf{};
		enc_k_ = ScratchBuf{};
		enc_v_ = ScratchBuf{};
		enc_p_ = ScratchBuf{};
		enc_attn_ = ScratchBuf{};
		enc_tmp_ = ScratchBuf{};
		enc_pw1_ = ScratchBuf{};
		enc_glu_ = ScratchBuf{};
		enc_dw_ = ScratchBuf{};
		enc_joint_proj_ = ScratchBuf{};
	}

	int upload(void *dst, const void *src, size_t bytes)
	{
		if (bytes == 0u)
			return 0;
		if (api_.hipMemcpyAsync(dst, src, bytes, kHipMemcpyHostToDevice, stream_) !=
		    kHipSuccess) {
			(void)sync();
			return -EIO;
		}
		return sync();
	}

	int upload_vec(const std::vector<float> &v, DevVec &out, std::string *err, const char *what)
	{
		out = DevVec{};
		if (v.empty())
			return 0;
		if (v.size() > std::numeric_limits<uint32_t>::max()) {
			set_err(err, std::string("HipParakeetBackend: vector too large: ") + what);
			return -EINVAL;
		}
		out.p = alloc_dev(v.size() * sizeof(float));
		if (!out.p) {
			set_err(err, "HipParakeetBackend: device allocation failed");
			return -ENOMEM;
		}
		out.n = static_cast<uint32_t>(v.size());
		const int rc = upload(out.p, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err, std::string("HipParakeetBackend: upload failed for ") + what);
		return rc;
	}

	int upload_mat(const std::vector<float> &v, uint64_t rows, uint64_t cols, DevMat &out,
	               std::string *err, const char *what)
	{
		out = DevMat{};
		if (rows == 0u || cols == 0u || v.size() != rows * cols ||
		    rows > std::numeric_limits<uint32_t>::max() ||
		    cols > std::numeric_limits<uint32_t>::max()) {
			set_err(err, std::string("HipParakeetBackend: unexpected matrix shape: ") +
			                     what);
			return -EINVAL;
		}
		std::vector<uint16_t> h(v.size());
		for (size_t i = 0u; i < v.size(); ++i)
			h[i] = f32_to_f16_bits(v[i]);
		out.w = alloc_dev(h.size() * sizeof(uint16_t));
		if (!out.w) {
			set_err(err, "HipParakeetBackend: device allocation failed");
			return -ENOMEM;
		}
		out.rows = static_cast<uint32_t>(rows);
		out.cols = static_cast<uint32_t>(cols);
		const int rc = upload(out.w, h.data(), h.size() * sizeof(uint16_t));
		if (rc != 0)
			set_err(err, std::string("HipParakeetBackend: upload failed for ") + what);
		return rc;
	}

	int upload_ln(const ParakeetLayerNormF32 &src, DevLayerNorm &dst, std::string *err,
	              const char *what)
	{
		int rc = upload_vec(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_linear(const ParakeetLinearF32 &src, DevLinear &dst, std::string *err,
	                  const char *what)
	{
		int rc = upload_mat(src.weight, src.out_dim, src.in_dim, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_conv2d(const ParakeetConv2dF32 &src, DevConv2d &dst, std::string *err,
	                  const char *what)
	{
		dst.out_ch = src.out_ch;
		dst.in_ch = src.in_ch;
		dst.kh = src.kh;
		dst.kw = src.kw;
		dst.groups = src.groups;
		dst.stride = src.stride;
		dst.pad = src.pad;
		int rc = upload_vec(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_dw_conv1d(const ParakeetDepthwiseConv1dF32 &src, DevDepthwiseConv1d &dst,
	                     std::string *err, const char *what)
	{
		dst.channels = src.channels;
		dst.kernel_size = src.kernel_size;
		int rc = upload_vec(src.weight, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec(src.bias, dst.b, err, what);
		return rc;
	}

	int upload_weights(const ParakeetHostWeights &w, const ParakeetConfig &cfg,
	                   std::string *err)
	{
		int rc = upload_conv2d(w.pre_conv0, pre_conv0_, err, "pre_encode.conv.0");
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv2, pre_conv2_, err, "pre_encode.conv.2");
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv3, pre_conv3_, err, "pre_encode.conv.3");
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv5, pre_conv5_, err, "pre_encode.conv.5");
		if (rc == 0)
			rc = upload_conv2d(w.pre_conv6, pre_conv6_, err, "pre_encode.conv.6");
		if (rc == 0)
			rc = upload_linear(w.pre_out, pre_out_, err, "pre_encode.out");

		if (rc == 0) {
			std::vector<float> pos_host;
			build_rel_pos_table(cfg.pos_emb_max_len, cfg.d_model, pos_host);
			rc = upload_vec(pos_host, pos_table_, err, "rel_pos_table");
		}

		enc_layers_.resize(cfg.n_layers);
		for (uint32_t l = 0u; rc == 0 && l < cfg.n_layers; ++l) {
			const auto &sw = w.enc_layers[l];
			auto &dw = enc_layers_[l];
			rc = upload_ln(sw.norm_ff1, dw.norm_ff1, err, "enc.norm_ff1");
			if (rc == 0)
				rc = upload_linear(sw.ff1_l1, dw.ff1_l1, err, "enc.ff1_l1");
			if (rc == 0)
				rc = upload_linear(sw.ff1_l2, dw.ff1_l2, err, "enc.ff1_l2");
			if (rc == 0)
				rc = upload_ln(sw.norm_self_att, dw.norm_self_att, err,
				               "enc.norm_self_att");
			if (rc == 0)
				rc = upload_linear(sw.q_proj, dw.q_proj, err, "enc.q_proj");
			if (rc == 0)
				rc = upload_linear(sw.k_proj, dw.k_proj, err, "enc.k_proj");
			if (rc == 0)
				rc = upload_linear(sw.v_proj, dw.v_proj, err, "enc.v_proj");
			if (rc == 0)
				rc = upload_linear(sw.pos_proj, dw.pos_proj, err, "enc.pos_proj");
			if (rc == 0)
				rc = upload_linear(sw.out_proj, dw.out_proj, err, "enc.out_proj");
			if (rc == 0)
				rc = upload_vec(sw.pos_bias_u, dw.pos_bias_u, err,
				                "enc.pos_bias_u");
			if (rc == 0)
				rc = upload_vec(sw.pos_bias_v, dw.pos_bias_v, err,
				                "enc.pos_bias_v");
			if (rc == 0)
				rc = upload_ln(sw.norm_conv, dw.norm_conv, err, "enc.norm_conv");
			if (rc == 0)
				rc = upload_linear(sw.conv_pw1, dw.conv_pw1, err, "enc.conv_pw1");
			if (rc == 0)
				rc = upload_dw_conv1d(sw.conv_dw, dw.conv_dw, err, "enc.conv_dw");
			if (rc == 0)
				rc = upload_linear(sw.conv_pw2, dw.conv_pw2, err, "enc.conv_pw2");
			if (rc == 0)
				rc = upload_ln(sw.norm_ff2, dw.norm_ff2, err, "enc.norm_ff2");
			if (rc == 0)
				rc = upload_linear(sw.ff2_l1, dw.ff2_l1, err, "enc.ff2_l1");
			if (rc == 0)
				rc = upload_linear(sw.ff2_l2, dw.ff2_l2, err, "enc.ff2_l2");
			if (rc == 0)
				rc = upload_ln(sw.norm_out, dw.norm_out, err, "enc.norm_out");
		}

		if (rc == 0)
			rc = upload_vec(w.pred_embed, pred_embed_, err, "decoder.embed");

		pred_lstm_.resize(cfg.pred_rnn_layers);
		for (uint32_t l = 0u; rc == 0 && l < cfg.pred_rnn_layers; ++l) {
			const auto &sw = w.pred_lstm[l];
			auto &dw = pred_lstm_[l];
			dw.hidden_size = sw.hidden_size;
			rc = upload_vec(sw.wx, dw.wx, err, "decoder.lstm.wx");
			if (rc == 0)
				rc = upload_vec(sw.wh, dw.wh, err, "decoder.lstm.wh");
			if (rc == 0)
				rc = upload_vec(sw.bias, dw.bias, err, "decoder.lstm.bias");
		}

		if (rc == 0)
			rc = upload_linear(w.joint_enc, joint_enc_, err, "joint.enc");
		if (rc == 0)
			rc = upload_linear(w.joint_pred, joint_pred_, err, "joint.pred");
		if (rc == 0)
			rc = upload_linear(w.joint_out, joint_out_, err, "joint.out");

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

	int allocate_persistent_buffers(const ParakeetConfig &cfg, std::string *err)
	{
		const size_t lstm_bytes =
			static_cast<size_t>(cfg.pred_rnn_layers) * cfg.pred_hidden * sizeof(float);
		const size_t jh = cfg.joint_hidden;
		const size_t out_d = cfg.joint_out_dim();

		int rc = reserve(lstm_h_, lstm_bytes);
		if (rc == 0)
			rc = reserve(lstm_h_next_, lstm_bytes);
		if (rc == 0)
			rc = reserve(lstm_c_, lstm_bytes);
		if (rc == 0)
			rc = reserve(joint_pred_in_,
			             static_cast<size_t>(cfg.pred_hidden) * sizeof(float));
		if (rc == 0)
			rc = reserve(joint_pred_proj_, jh * sizeof(float));
		if (rc == 0)
			rc = reserve(joint_relu_, jh * sizeof(float));
		if (rc == 0)
			rc = reserve(joint_logits_, out_d * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipParakeetBackend: persistent buffer allocation failed");
			return rc;
		}
		return 0;
	}

	int reset_decoder_state_locked(std::string *err)
	{
		const size_t bytes = static_cast<size_t>(cfg_.pred_rnn_layers) * cfg_.pred_hidden *
		                     sizeof(float);
		if (api_.hipMemsetAsync(lstm_h_.p, 0, bytes, stream_) != kHipSuccess ||
		    api_.hipMemsetAsync(lstm_h_next_.p, 0, bytes, stream_) != kHipSuccess ||
		    api_.hipMemsetAsync(lstm_c_.p, 0, bytes, stream_) != kHipSuccess) {
			set_err(err, "HipParakeetBackend: failed zeroing LSTM decoder state");
			return -EIO;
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

	int conv2d(const void *in, uint32_t in_h, uint32_t in_w, const DevConv2d &c, void *out,
	           uint32_t out_h, uint32_t out_w, bool apply_relu)
	{
		const uint64_t total_hw = static_cast<uint64_t>(out_h) * out_w;
		const uint32_t relu_u32 = apply_relu ? 1u : 0u;
		return launch(fn_.conv2d, blocks_for(total_hw), c.out_ch, 256u, in,
		              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p),
		              out, in_h, in_w, c.out_ch, c.in_ch, c.kh, c.kw, c.groups, c.stride,
		              c.pad, out_h, out_w, relu_u32);
	}

	int layernorm(const void *x, const DevLayerNorm &ln, void *out, uint32_t rows, uint32_t dim)
	{
		if (rows == 0u)
			return 0;
		return launch(fn_.layernorm, rows, 1u, 256u, x, static_cast<const void *>(ln.w.p),
		              static_cast<const void *>(ln.b.p), out, rows, dim,
		              cfg_.layer_norm_eps);
	}

	int linear(const void *x, uint32_t rows, const DevLinear &lin, void *y,
	           bool apply_silu = false)
	{
		if (rows == 0u)
			return 0;
		const uint32_t has_bias = lin.b.p != nullptr ? 1u : 0u;
		const uint32_t silu_u32 = apply_silu ? 1u : 0u;
		return launch(fn_.gemm_f16, (lin.w.rows + 63u) / 64u, (rows + 63u) / 64u, 128u, x,
		              static_cast<const void *>(lin.w.w),
		              static_cast<const void *>(lin.b.p), y, rows, lin.w.rows, lin.w.cols,
		              has_bias, silu_u32);
	}

	int scaled_res_add(const void *src, const void *res, void *out, float scale, uint32_t n)
	{
		if (n == 0u)
			return 0;
		return launch(fn_.scaled_res_add, blocks_for(n), 1u, 256u, src, res, out, scale, n);
	}

	int encode_mel_impl(const float *mel, uint32_t n_mels, uint32_t n_frames, uint32_t T_enc,
	                    std::string *err)
	{
		const uint32_t C = cfg_.subsampling_conv_channels;
		const uint32_t h1 =
			conv2d_out_dim(n_frames, pre_conv0_.kh, pre_conv0_.stride, pre_conv0_.pad);
		const uint32_t w1 =
			conv2d_out_dim(n_mels, pre_conv0_.kw, pre_conv0_.stride, pre_conv0_.pad);
		const uint32_t h2 =
			conv2d_out_dim(h1, pre_conv2_.kh, pre_conv2_.stride, pre_conv2_.pad);
		const uint32_t w2 =
			conv2d_out_dim(w1, pre_conv2_.kw, pre_conv2_.stride, pre_conv2_.pad);
		const uint32_t h3 =
			conv2d_out_dim(h2, pre_conv5_.kh, pre_conv5_.stride, pre_conv5_.pad);
		const uint32_t w3 =
			conv2d_out_dim(w2, pre_conv5_.kw, pre_conv5_.stride, pre_conv5_.pad);

		const uint64_t sub_in_dim = static_cast<uint64_t>(C) * w3;
		if (h3 != T_enc || sub_in_dim != pre_out_.w.cols) {
			set_err(err, "HipParakeetBackend: subsampling geometry mismatch");
			return -EINVAL;
		}

		const size_t d = cfg_.d_model;
		const size_t d_ff = cfg_.d_ff();
		const uint32_t pos_len = 2u * T_enc - 1u;

		int rc = 0;
		auto need = [&](ScratchBuf &b, size_t elems) {
			if (rc == 0)
				rc = reserve(b, elems * sizeof(float));
		};
		need(enc_mel_, static_cast<size_t>(n_mels) * n_frames);
		need(enc_img_, static_cast<size_t>(n_frames) * n_mels);
		need(enc_c0_, static_cast<size_t>(C) * h1 * w1);
		need(enc_c2_, static_cast<size_t>(C) * h2 * w2);
		need(enc_c3_, static_cast<size_t>(C) * h2 * w2);
		need(enc_c5_, static_cast<size_t>(C) * h3 * w3);
		need(enc_c6_, static_cast<size_t>(C) * h3 * w3);
		need(enc_flat_, static_cast<size_t>(T_enc) * sub_in_dim);
		need(enc_x_, static_cast<size_t>(T_enc) * d);
		need(enc_out_, static_cast<size_t>(T_enc) * d);
		need(enc_norm_, static_cast<size_t>(T_enc) * d);
		need(enc_ff_mid_, static_cast<size_t>(T_enc) * d_ff);
		need(enc_q_, static_cast<size_t>(T_enc) * d);
		need(enc_k_, static_cast<size_t>(T_enc) * d);
		need(enc_v_, static_cast<size_t>(T_enc) * d);
		need(enc_p_, static_cast<size_t>(pos_len) * d);
		need(enc_attn_, static_cast<size_t>(T_enc) * d);
		need(enc_tmp_, static_cast<size_t>(T_enc) * d);
		need(enc_pw1_, static_cast<size_t>(T_enc) * 2u * d);
		need(enc_glu_, static_cast<size_t>(T_enc) * d);
		need(enc_dw_, static_cast<size_t>(T_enc) * d);
		need(enc_joint_proj_, static_cast<size_t>(T_enc) * cfg_.joint_hidden);
		if (rc != 0) {
			set_err(err, "HipParakeetBackend: encoder scratch allocation failed");
			return rc;
		}

		const size_t mel_bytes = static_cast<size_t>(n_mels) * n_frames * sizeof(float);
		if (api_.hipMemcpyAsync(enc_mel_.p, mel, mel_bytes, kHipMemcpyHostToDevice,
		                        stream_) != kHipSuccess) {
			set_err(err, "HipParakeetBackend: mel upload failed");
			return -EIO;
		}

		/* Transpose [n_mels, n_frames] -> [n_frames, n_mels] */
		rc = launch(fn_.transpose_ctw, blocks_for(static_cast<uint64_t>(n_mels) * n_frames),
		            1u, 256u, static_cast<const void *>(enc_mel_.p), enc_img_.p, n_mels,
		            n_frames, 1u);
		/* 8x dw_striding Conv2d subsampling stem */
		if (rc == 0)
			rc = conv2d(enc_img_.p, n_frames, n_mels, pre_conv0_, enc_c0_.p, h1, w1,
			            true);
		if (rc == 0)
			rc = conv2d(enc_c0_.p, h1, w1, pre_conv2_, enc_c2_.p, h2, w2, false);
		if (rc == 0)
			rc = conv2d(enc_c2_.p, h2, w2, pre_conv3_, enc_c3_.p, h2, w2, true);
		if (rc == 0)
			rc = conv2d(enc_c3_.p, h2, w2, pre_conv5_, enc_c5_.p, h3, w3, false);
		if (rc == 0)
			rc = conv2d(enc_c5_.p, h3, w3, pre_conv6_, enc_c6_.p, h3, w3, true);
		/* Transpose [C, T_enc, w3] -> [T_enc, C * w3] */
		if (rc == 0) {
			rc = launch(fn_.transpose_ctw,
			            blocks_for(static_cast<uint64_t>(C) * T_enc * w3), 1u, 256u,
			            static_cast<const void *>(enc_c6_.p), enc_flat_.p, C, T_enc,
			            w3);
		}
		if (rc == 0)
			rc = linear(enc_flat_.p, T_enc, pre_out_, enc_x_.p);

		const uint32_t du = cfg_.d_model;
		const uint32_t enc_elems = T_enc * du;
		if (rc == 0 && cfg_.xscaling) {
			const float xs = std::sqrt(static_cast<float>(du));
			rc = scaled_res_add(enc_x_.p, nullptr, enc_x_.p, xs, enc_elems);
		}

		const uint32_t H = cfg_.n_heads;
		const uint32_t D = cfg_.head_dim();
		const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));
		const size_t pos_start_row = static_cast<size_t>(cfg_.pos_emb_max_len - T_enc);
		const void *pos_slice = static_cast<const uint8_t *>(pos_table_.p) +
		                        pos_start_row * d * sizeof(float);

		for (uint32_t l = 0u; rc == 0 && l < cfg_.n_layers; ++l) {
			const auto &lw = enc_layers_[l];

			/* 1. FFN1 (Macaron half-step) */
			rc = layernorm(enc_x_.p, lw.norm_ff1, enc_norm_.p, T_enc, du);
			if (rc == 0) {
				rc = linear(enc_norm_.p, T_enc, lw.ff1_l1, enc_ff_mid_.p,
				            /*apply_silu=*/true);
			}
			if (rc == 0)
				rc = linear(enc_ff_mid_.p, T_enc, lw.ff1_l2, enc_tmp_.p);
			if (rc == 0)
				rc = scaled_res_add(enc_tmp_.p, enc_x_.p, enc_x_.p, 0.5f,
				                    enc_elems);

			/* 2. RelPos Multi-Head Self-Attention */
			if (rc == 0)
				rc = layernorm(enc_x_.p, lw.norm_self_att, enc_norm_.p, T_enc, du);
			if (rc == 0)
				rc = linear(enc_norm_.p, T_enc, lw.q_proj, enc_q_.p);
			if (rc == 0)
				rc = linear(enc_norm_.p, T_enc, lw.k_proj, enc_k_.p);
			if (rc == 0)
				rc = linear(enc_norm_.p, T_enc, lw.v_proj, enc_v_.p);
			if (rc == 0)
				rc = linear(pos_slice, pos_len, lw.pos_proj, enc_p_.p);
			if (rc == 0) {
				rc = launch(fn_.rel_pos_attn, T_enc, H, 128u,
				            static_cast<const void *>(enc_q_.p),
				            static_cast<const void *>(enc_k_.p),
				            static_cast<const void *>(enc_v_.p),
				            static_cast<const void *>(enc_p_.p),
				            static_cast<const void *>(lw.pos_bias_u.p),
				            static_cast<const void *>(lw.pos_bias_v.p), enc_attn_.p,
				            T_enc, H, D, attn_scale);
			}
			if (rc == 0)
				rc = linear(enc_attn_.p, T_enc, lw.out_proj, enc_tmp_.p);
			if (rc == 0)
				rc = scaled_res_add(enc_tmp_.p, enc_x_.p, enc_x_.p, 1.0f,
				                    enc_elems);

			/* 3. Convolution Module (LayerNorm -> PW1 -> GLU -> DW+BN -> SiLU -> PW2) */
			if (rc == 0)
				rc = layernorm(enc_x_.p, lw.norm_conv, enc_norm_.p, T_enc, du);
			if (rc == 0)
				rc = linear(enc_norm_.p, T_enc, lw.conv_pw1, enc_pw1_.p);
			if (rc == 0) {
				rc = launch(fn_.glu, blocks_for(enc_elems), 1u, 256u,
				            static_cast<const void *>(enc_pw1_.p), enc_glu_.p,
				            T_enc, du);
			}
			if (rc == 0) {
				rc = launch(fn_.dw_conv1d_silu, blocks_for(enc_elems), 1u, 256u,
				            static_cast<const void *>(enc_glu_.p),
				            static_cast<const void *>(lw.conv_dw.w.p),
				            static_cast<const void *>(lw.conv_dw.b.p), enc_dw_.p,
				            T_enc, lw.conv_dw.channels, lw.conv_dw.kernel_size);
			}
			if (rc == 0)
				rc = linear(enc_dw_.p, T_enc, lw.conv_pw2, enc_tmp_.p);
			if (rc == 0)
				rc = scaled_res_add(enc_tmp_.p, enc_x_.p, enc_x_.p, 1.0f,
				                    enc_elems);

			/* 4. FFN2 (Macaron half-step) */
			if (rc == 0)
				rc = layernorm(enc_x_.p, lw.norm_ff2, enc_norm_.p, T_enc, du);
			if (rc == 0) {
				rc = linear(enc_norm_.p, T_enc, lw.ff2_l1, enc_ff_mid_.p,
				            /*apply_silu=*/true);
			}
			if (rc == 0)
				rc = linear(enc_ff_mid_.p, T_enc, lw.ff2_l2, enc_tmp_.p);
			if (rc == 0)
				rc = scaled_res_add(enc_tmp_.p, enc_x_.p, enc_x_.p, 0.5f,
				                    enc_elems);

			/* 5. Layer norm_out */
			if (rc == 0)
				rc = layernorm(enc_x_.p, lw.norm_out, enc_out_.p, T_enc, du);
			if (rc == 0)
				std::swap(enc_x_, enc_out_);
		}

		if (rc == 0)
			rc = linear(enc_x_.p, T_enc, joint_enc_, enc_joint_proj_.p);

		if (rc != 0)
			set_err(err, "HipParakeetBackend: encoder kernel launch failed");
		return rc;
	}

	int predict_step_impl(int32_t token_id, std::vector<float> &out_pred, std::string *err)
	{
		const uint32_t H = cfg_.pred_hidden;
		const uint32_t L = cfg_.pred_rnn_layers;
		const void *cur_in = nullptr;
		if (token_id >= 0 && !(token_id == cfg_.blank_id && cfg_.blank_as_pad)) {
			cur_in = static_cast<const uint8_t *>(pred_embed_.p) +
			         static_cast<size_t>(token_id) * H * sizeof(float);
		}

		int rc = 0;
		for (uint32_t l = 0u; rc == 0 && l < L; ++l) {
			const auto &lw = pred_lstm_[l];
			const size_t off = static_cast<size_t>(l) * H * sizeof(float);
			const void *h_prev = static_cast<const uint8_t *>(lstm_h_.p) + off;
			void *h_next = static_cast<uint8_t *>(lstm_h_next_.p) + off;
			void *c_state = static_cast<uint8_t *>(lstm_c_.p) + off;

			rc = launch(fn_.lstm_step, H, 1u, 128u, cur_in, h_prev,
			            static_cast<const void *>(c_state),
			            static_cast<const void *>(lw.wx.p),
			            static_cast<const void *>(lw.wh.p),
			            static_cast<const void *>(lw.bias.p), h_next, c_state, H);
			cur_in = h_next;
		}
		if (rc != 0) {
			set_err(err, "HipParakeetBackend: LSTM step kernel launch failed");
			return rc;
		}

		out_pred.resize(H);
		if (api_.hipMemcpyAsync(out_pred.data(), cur_in,
		                        static_cast<size_t>(H) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipParakeetBackend: failed reading LSTM output");
			return -EIO;
		}
		return 0;
	}

	int joint_step_impl(uint32_t frame_idx, const float *pred, uint32_t pred_dim,
	                    std::vector<float> &out_logits, std::string *err)
	{
		const uint32_t jh = cfg_.joint_hidden;
		const uint32_t out_d = cfg_.joint_out_dim();

		if (api_.hipMemcpyAsync(joint_pred_in_.p, pred,
		                        static_cast<size_t>(pred_dim) * sizeof(float),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess) {
			set_err(err, "HipParakeetBackend: failed uploading pred vector");
			return -EIO;
		}

		int rc = linear(joint_pred_in_.p, 1u, joint_pred_, joint_pred_proj_.p);
		if (rc == 0) {
			const void *enc_j = static_cast<const uint8_t *>(enc_joint_proj_.p) +
			                    static_cast<size_t>(frame_idx) * jh * sizeof(float);
			rc = launch(fn_.joint_relu, blocks_for(jh), 1u, 256u, enc_j,
			            static_cast<const void *>(joint_pred_proj_.p), joint_relu_.p,
			            jh);
		}
		if (rc == 0)
			rc = linear(joint_relu_.p, 1u, joint_out_, joint_logits_.p);
		if (rc != 0) {
			set_err(err, "HipParakeetBackend: joint kernel launch failed");
			return rc;
		}

		out_logits.resize(out_d);
		if (api_.hipMemcpyAsync(out_logits.data(), joint_logits_.p,
		                        static_cast<size_t>(out_d) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipParakeetBackend: failed reading joint logits");
			return -EIO;
		}
		return 0;
	}

	Api api_{};
	hipStream_t stream_ = nullptr;
	hipEvent_t event_ = nullptr;
	hipModule_t module_ = nullptr;
	Fns fn_{};
	std::vector<Alloc> allocs_;

	ParakeetConfig cfg_{};
	bool initialized_ = false;
	uint32_t enc_frames_ = 0u;

	DevConv2d pre_conv0_;
	DevConv2d pre_conv2_;
	DevConv2d pre_conv3_;
	DevConv2d pre_conv5_;
	DevConv2d pre_conv6_;
	DevLinear pre_out_;
	std::vector<DevEncLayer> enc_layers_;
	DevVec pos_table_;
	DevVec pred_embed_;
	std::vector<DevLstmLayer> pred_lstm_;
	DevLinear joint_enc_;
	DevLinear joint_pred_;
	DevLinear joint_out_;

	ScratchBuf lstm_h_;
	ScratchBuf lstm_h_next_;
	ScratchBuf lstm_c_;
	ScratchBuf joint_pred_in_;
	ScratchBuf joint_pred_proj_;
	ScratchBuf joint_relu_;
	ScratchBuf joint_logits_;

	ScratchBuf enc_mel_;
	ScratchBuf enc_img_;
	ScratchBuf enc_c0_;
	ScratchBuf enc_c2_;
	ScratchBuf enc_c3_;
	ScratchBuf enc_c5_;
	ScratchBuf enc_c6_;
	ScratchBuf enc_flat_;
	ScratchBuf enc_x_;
	ScratchBuf enc_out_;
	ScratchBuf enc_norm_;
	ScratchBuf enc_ff_mid_;
	ScratchBuf enc_q_;
	ScratchBuf enc_k_;
	ScratchBuf enc_v_;
	ScratchBuf enc_p_;
	ScratchBuf enc_attn_;
	ScratchBuf enc_tmp_;
	ScratchBuf enc_pw1_;
	ScratchBuf enc_glu_;
	ScratchBuf enc_dw_;
	ScratchBuf enc_joint_proj_;
};

} /* namespace */

std::unique_ptr<ParakeetBackend> create_hip_parakeet_backend()
{
	return std::make_unique<HipParakeetBackend>();
}

} /* namespace cinder */
