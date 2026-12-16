/*
 * Cinder: engine/vision_hip.cpp
 *
 * HipVisionBackend: the Qwen3-VL / Pixtral / SigLIP ViT encoder on an AMD Radeon AI PRO R9700 (gfx1201).
 * It loads libamdhip64.dylib and r9700_ops.hsaco on its own (same discovery as HipBackend:
 * CINDER_HIP_LIB / CINDER_HSACO first, then the executable-relative and macrdna locations), uploads the
 * canonical vision.* weights once (linear matrices as FP16, biases / norms / tables as FP32), and runs the
 * forward pass on an owned stream with the vision_* kernels of engine/kernels/vision_ops.hip. The math
 * follows CpuVisionBackend (engine/vision_cpu.cpp) op for op; only the matrix products differ: the WMMA
 * GEMM stages both the FP16 weights and the FP32 activations (converted to FP16 in LDS) and accumulates in FP32.
 *
 * Scratch activations are sized to the patch count of each image and kept for reuse; load() / unload() and
 * the destructor release every device allocation, the module, the event and the stream.
 */

#include "vision_backend.h"

#include "artifact_paths.h"
#include "hip_quant_ops.h"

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
#include <string>
#include <vector>

namespace cinder {
namespace {

constexpr hipError_t   kHipSuccess            = 0;
constexpr int          kHipMemcpyHostToDevice = 1;
constexpr int          kHipMemcpyDeviceToHost = 2;
constexpr unsigned int kHipStreamNonBlocking  = 1u;
constexpr unsigned int kHipEventDisableTiming = 2u;
constexpr uint32_t     kVisionMaxHeadDim      = 128u; /* VIS_MAX_HD of vision_ops.hip */

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint32_t isqrt_u32(uint32_t v)
{
	uint32_t s = static_cast<uint32_t>(std::sqrt(static_cast<double>(v)));
	while (static_cast<uint64_t>(s) * s > v)
		s--;
	while (static_cast<uint64_t>(s + 1u) * (s + 1u) <= v)
		s++;
	return s;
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

template <typename FnPtr>
bool load_sym(void *dl, const char *name, FnPtr &out)
{
	void *sym = dlsym(dl, name);
	if (!sym) {
		std::fprintf(stderr, "HipVisionBackend: missing symbol '%s'\n", name);
		out = nullptr;
		return false;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

/* Frequencies of the 2D vision RoPE pairs, identical to CpuVisionBackend::build_rope_tables. */
std::vector<float> build_rope_inv_freq(const VisionConfig &cfg)
{
	const size_t hd   = cfg.head_dim();
	const size_t half = hd / 2u;
	const size_t q    = half / 2u;
	std::vector<float> inv(half);
	if (cfg.arch == VisionArch::Pixtral) {
		/* freqs[j] = theta^(-2j/hd); h uses even j, w uses odd j (concatenated halves). */
		for (size_t i = 0u; i < q; i++) {
			inv[i]     = static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
								 -static_cast<double>(2u * (2u * i)) / static_cast<double>(hd)));
			inv[q + i] = static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
								 -static_cast<double>(2u * (2u * i + 1u)) / static_cast<double>(hd)));
		}
	} else {
		/* Qwen3-VL: dim = hd/2, inv[j] = theta^(-2j/dim) for each of the h / w halves. */
		for (size_t i = 0u; i < q; i++) {
			const float f = static_cast<float>(std::pow(static_cast<double>(cfg.rope_theta),
								    -static_cast<double>(2u * i) / static_cast<double>(half)));
			inv[i]     = f;
			inv[q + i] = f;
		}
	}
	return inv;
}

/* ------------------------------------------------------------------ */
/* Device-resident weights                                             */
/* ------------------------------------------------------------------ */

struct DevMat {
	void    *w    = nullptr; /* FP16 bits [rows, cols] */
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevVec {
	void    *p = nullptr; /* FP32 [n]; null when the host vector was empty */
	uint32_t n = 0u;
};

struct DevBlock {
	DevVec ln1_w, ln1_b, post_attn_ln_w, q_norm_w, k_norm_w, ln2_w, ln2_b, post_ffn_ln_w;
	DevMat qkv, attn_out, fc1, gate, up, fc2;
	DevVec qkv_b, attn_out_b, fc1_b, gate_b, up_b, fc2_b;
	VisionClipBounds clip_q, clip_k, clip_v, clip_o, clip_gate, clip_up, clip_down;
};

struct DevMerger {
	bool     postshuffle_norm = false;
	uint32_t in_dim = 0u, mid_dim = 0u, out_dim = 0u;
	DevVec   norm_w, norm_b;
	DevMat   fc1, fc2;
	DevVec   fc1_b, fc2_b;
};

struct ScratchBuf {
	void  *p   = nullptr;
	size_t cap = 0u;
};

class HipVisionBackend final : public VisionBackend {
public:
	~HipVisionBackend() override { unload(); }

	BackendKind kind() const override { return BackendKind::Hip; }
	std::string device_name() const override { return device_name_.empty() ? "AMD GPU (HIP)" : device_name_; }
	size_t      memory_bytes() const override { return dev_bytes_; }

	int load(const ModelStore &store, const VisionConfig &cfg, std::string *err) override
	{
		unload();
		VisionMaterializedWeights w;
		int rc = vision_load_materialized_weights(store, cfg, w, err);
		if (rc != 0)
			return rc;
		if (cfg.head_dim() > kVisionMaxHeadDim) {
			set_err(err, "vision head_dim exceeds the HIP attention kernel bound (128)");
			return -EINVAL;
		}
		rc = init_runtime(err);
		if (rc == 0)
			rc = upload_weights(w, err);
		if (rc != 0) {
			unload();
			return rc;
		}
		cfg_    = cfg;
		loaded_ = true;
		return 0;
	}

	void unload() override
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
			/* The runtime image stays pinned (RTLD_NODELETE): tearing down an initialized HIP runtime races. */
			dlclose(api_.dl);
		}
		api_       = Api{};
		module_    = nullptr;
		event_     = nullptr;
		stream_    = nullptr;
		fn_        = Fns{};
		blocks_.clear();
		deepstack_.clear();
		merger_             = DevMerger{};
		pixtral_patch_merger_ = DevMat{};
		input_proj_         = DevMat{};
		llama4_proj_ = DevMat{};
		patch_              = DevMat{};
		patch_b_            = DevVec{};
		class_embed_w_ = DevVec{};
		pre_ln_w_ = pre_ln_b_ = post_ln_w_ = post_ln_b_ = soft_emb_norm_w_ = DevVec{};
		std_bias_w_ = std_scale_w_ = DevVec{};
		inv_freq_           = DevVec{};
		pos_embed_w_.clear();
		pos_embed_w_.shrink_to_fit();
		device_name_.clear();
		cfg_    = VisionConfig{};
		loaded_ = false;
		dev_bytes_ = 0u;
	}

	int encode(const PreprocessedImage &img, VisionOutput &out, std::string *err) override
	{
		out = VisionOutput{};
		if (!loaded_) {
			set_err(err, "vision backend not loaded");
			return -EINVAL;
		}
		const int rc = encode_impl(img, out, err);
		const int src = sync(); /* nothing of this call may stay in flight, successful or not */
		if (rc == 0 && src != 0) {
			set_err(err, "HIP stream synchronize failed");
			out = VisionOutput{};
			return src;
		}
		if (rc != 0)
			out = VisionOutput{};
		return rc;
	}

private:
	/* ---------------------------------------------------------------- */
	/* Runtime                                                           */
	/* ---------------------------------------------------------------- */

	struct Api {
		void *dl = nullptr;
		hipError_t (*hipInit)(unsigned int)                                     = nullptr;
		hipError_t (*hipGetDeviceCount)(int *)                                  = nullptr;
		hipError_t (*hipSetDevice)(int)                                         = nullptr;
		hipError_t (*hipDeviceGetName)(char *, int, int)                        = nullptr;
		hipError_t (*hipMalloc)(void **, size_t)                                = nullptr;
		hipError_t (*hipFree)(void *)                                           = nullptr;
		hipError_t (*hipMemcpyAsync)(void *, const void *, size_t, int, hipStream_t) = nullptr;
		hipError_t (*hipModuleLoadData)(hipModule_t *, const void *)            = nullptr;
		hipError_t (*hipModuleUnload)(hipModule_t)                              = nullptr;
		hipError_t (*hipModuleGetFunction)(hipFunction_t *, hipModule_t, const char *) = nullptr;
		hipError_t (*hipModuleLaunchKernel)(hipFunction_t, unsigned int, unsigned int, unsigned int,
						    unsigned int, unsigned int, unsigned int, unsigned int,
						    hipStream_t, void **, void **)          = nullptr;
		hipError_t (*hipStreamCreateWithFlags)(hipStream_t *, unsigned int)     = nullptr;
		hipError_t (*hipStreamDestroy)(hipStream_t)                             = nullptr;
		hipError_t (*hipEventCreateWithFlags)(hipEvent_t *, unsigned int)       = nullptr;
		hipError_t (*hipEventDestroy)(hipEvent_t)                               = nullptr;
		hipError_t (*hipEventRecord)(hipEvent_t, hipStream_t)                   = nullptr;
		hipError_t (*hipEventSynchronize)(hipEvent_t)                           = nullptr;
	};

	struct Fns {
		hipFunction_t gemm = nullptr, layernorm = nullptr, rmsnorm = nullptr,
			      rope2d = nullptr, attn = nullptr, gelu_tanh = nullptr,
			      gelu_exact = nullptr, swiglu = nullptr, add_residual = nullptr,
			      avg_pool = nullptr, unfold = nullptr, clamp = nullptr,
			      scatter_qkv_part = nullptr, qkv_rmsnorm = nullptr,
			      geglu_tanh = nullptr, standardize = nullptr, cls_append = nullptr,
			      cls_drop = nullptr, pixel_shuffle = nullptr;
	};

	std::string resolve_lib_path() const
	{
		if (std::string env = engine::resolve_env_hip_lib(); !env.empty())
			return env;
		if (std::string rel = engine::first_readable(engine::hip_lib_candidates(engine::executable_dir()));
		    !rel.empty())
			return rel;
		const char *macrdna_home = std::getenv("MACRDNA_HOME");
		const char *home         = std::getenv("HOME");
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
			set_err(err, "HipVisionBackend: could not locate libamdhip64.dylib (set CINDER_HIP_LIB)");
			return -ENODEV;
		}
		void *dl = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		if (!dl) {
			set_err(err, std::string("HipVisionBackend: dlopen failed: ") + dlerror());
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
			set_err(err, "HipVisionBackend: HIP runtime is missing required symbols");
			return -ENOSYS;
		}
		api_ = a;

		int count = 0;
		if (api_.hipInit(0u) != kHipSuccess || api_.hipGetDeviceCount(&count) != kHipSuccess || count < 1) {
			set_err(err, "HipVisionBackend: no HIP device available");
			return -ENODEV;
		}
		if (api_.hipSetDevice(0) != kHipSuccess) {
			set_err(err, "HipVisionBackend: hipSetDevice(0) failed");
			return -EIO;
		}
		char name[128] = {};
		if (api_.hipDeviceGetName(name, static_cast<int>(sizeof(name)), 0) == kHipSuccess && name[0] != '\0')
			device_name_ = name;
		if (api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking) != kHipSuccess || !stream_ ||
		    api_.hipEventCreateWithFlags(&event_, kHipEventDisableTiming) != kHipSuccess || !event_) {
			set_err(err, "HipVisionBackend: stream / event creation failed");
			return -EIO;
		}

		const std::string code = resolve_code_path();
		if (code.empty()) {
			set_err(err, "HipVisionBackend: could not locate r9700_ops.hsaco (set CINDER_HSACO)");
			return -ENOENT;
		}
		std::vector<uint8_t> bytes;
		if (!read_binary_file(code, bytes)) {
			set_err(err, "HipVisionBackend: failed reading code object '" + code + "'");
			return -ENOENT;
		}
		const bool is_elf = bytes.size() >= 64u && bytes[0] == 0x7Fu && bytes[1] == 'E' && bytes[2] == 'L' &&
				    bytes[3] == 'F';
		const bool is_bundle = bytes.size() >= 64u &&
				       std::memcmp(bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		if (!is_elf && !is_bundle) {
			set_err(err, "HipVisionBackend: invalid code-object header in '" + code + "'");
			return -EINVAL;
		}
		if (api_.hipModuleLoadData(&module_, bytes.data()) != kHipSuccess || !module_) {
			set_err(err, "HipVisionBackend: module load failed for '" + code + "'");
			return -EINVAL;
		}

		struct Spec {
			const char    *name;
			hipFunction_t Fns::*slot;
		};
		static const Spec kSpecs[] = {
			{"vision_gemm_f16", &Fns::gemm},
			{"vision_layernorm", &Fns::layernorm},
			{"vision_rmsnorm", &Fns::rmsnorm},
			{"vision_rope_2d", &Fns::rope2d},
			{"vision_flash_attn_bidir", &Fns::attn},
			{"vision_gelu_tanh", &Fns::gelu_tanh},
			{"vision_gelu_exact", &Fns::gelu_exact},
			{"vision_swiglu", &Fns::swiglu},
			{"vision_add_residual", &Fns::add_residual},
			{"vision_avg_pool_2d", &Fns::avg_pool},
			{"vision_unfold_merge", &Fns::unfold},
			{"vision_clamp_f32", &Fns::clamp},
			{"vision_scatter_qkv_part", &Fns::scatter_qkv_part},
			{"vision_qkv_rmsnorm_f32", &Fns::qkv_rmsnorm},
			{"vision_geglu_tanh", &Fns::geglu_tanh},
			{"vision_standardize_f32", &Fns::standardize},
			{"vision_cls_append", &Fns::cls_append},
			{"vision_cls_drop", &Fns::cls_drop},
			{"vision_pixel_shuffle_2d", &Fns::pixel_shuffle},
		};
		for (const auto &spec : kSpecs) {
			hipFunction_t &fn = fn_.*(spec.slot);
			if (api_.hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess || !fn) {
				set_err(err, std::string("HipVisionBackend: code object has no kernel '") + spec.name + "'");
				return -EINVAL;
			}
		}
		return 0;
	}

	int sync()
	{
		if (!stream_ || !event_)
			return -ENODEV;
		if (api_.hipEventRecord(event_, stream_) != kHipSuccess ||
		    api_.hipEventSynchronize(event_) != kHipSuccess)
			return -EIO;
		return 0;
	}

	/* ---------------------------------------------------------------- */
	/* Device memory                                                     */
	/* ---------------------------------------------------------------- */

	struct Alloc {
		void  *p;
		size_t bytes;
	};

	void *alloc_dev(size_t bytes)
	{
		if (bytes == 0u)
			return nullptr;
		void *p = nullptr;
		if (api_.hipMalloc(&p, bytes) != kHipSuccess || !p)
			return nullptr;
		allocs_.push_back({p, bytes});
		dev_bytes_ += bytes;
		return p;
	}

	void free_dev(void *&p)
	{
		if (!p)
			return;
		for (size_t i = 0u; i < allocs_.size(); i++) {
			if (allocs_[i].p == p) {
				dev_bytes_ -= allocs_[i].bytes;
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
		scratch_ = Scratch{};
	}

	int upload(void *dst, const void *src, size_t bytes)
	{
		if (api_.hipMemcpyAsync(dst, src, bytes, kHipMemcpyHostToDevice, stream_) != kHipSuccess)
			return -EIO;
		return sync(); /* the host staging memory may be released as soon as this returns */
	}

	int upload_vec(const std::vector<float> &v, DevVec &out, std::string *err, const char *what)
	{
		out = DevVec{};
		if (v.empty())
			return 0;
		if (v.size() > std::numeric_limits<uint32_t>::max()) {
			set_err(err, std::string("vision tensor too large: ") + what);
			return -EINVAL;
		}
		out.p = alloc_dev(v.size() * sizeof(float));
		if (!out.p) {
			set_err(err, "HipVisionBackend: device allocation failed");
			return -ENOMEM;
		}
		out.n = static_cast<uint32_t>(v.size());
		return upload(out.p, v.data(), v.size() * sizeof(float));
	}

	/* Row-major [rows, cols] FP32 host matrix -> FP16 device matrix. */
	int upload_mat(const std::vector<float> &v, uint64_t rows, uint64_t cols, DevMat &out, std::string *err,
		       const char *what)
	{
		out = DevMat{};
		if (rows == 0u || cols == 0u || v.size() != rows * cols || rows > std::numeric_limits<uint32_t>::max() ||
		    cols > std::numeric_limits<uint32_t>::max()) {
			set_err(err, std::string("vision weight has unexpected shape: ") + what);
			return -EINVAL;
		}
		std::vector<uint16_t> h(v.size());
		for (size_t i = 0u; i < v.size(); i++)
			h[i] = f32_to_f16_bits(v[i]);
		out.w = alloc_dev(h.size() * sizeof(uint16_t));
		if (!out.w) {
			set_err(err, "HipVisionBackend: device allocation failed");
			return -ENOMEM;
		}
		out.rows = static_cast<uint32_t>(rows);
		out.cols = static_cast<uint32_t>(cols);
		return upload(out.w, h.data(), h.size() * sizeof(uint16_t));
	}

	int upload_merger(const VisionMergerWeights &m, DevMerger &out, std::string *err)
	{
		out = DevMerger{};
		out.postshuffle_norm = m.postshuffle_norm;
		out.in_dim           = m.in_dim;
		out.mid_dim          = m.mid_dim;
		if (m.mid_dim == 0u || m.fc2_w.size() % m.mid_dim != 0u) {
			set_err(err, "vision merger fc2 shape mismatch");
			return -EINVAL;
		}
		out.out_dim = static_cast<uint32_t>(m.fc2_w.size() / m.mid_dim);
		int rc = upload_vec(m.norm_w, out.norm_w, err, "merger.norm.weight");
		if (rc == 0)
			rc = upload_vec(m.norm_b, out.norm_b, err, "merger.norm.bias");
		if (rc == 0 && !m.fc1_w.empty())
			rc = upload_mat(m.fc1_w, m.mid_dim, m.in_dim, out.fc1, err, "merger.fc1.weight");
		if (rc == 0)
			rc = upload_vec(m.fc1_b, out.fc1_b, err, "merger.fc1.bias");
		if (rc == 0 && !m.fc2_w.empty())
			rc = upload_mat(m.fc2_w, out.out_dim, m.mid_dim, out.fc2, err, "merger.fc2.weight");
		if (rc == 0)
			rc = upload_vec(m.fc2_b, out.fc2_b, err, "merger.fc2.bias");
		return rc;
	}

	int upload_weights(VisionMaterializedWeights &w, std::string *err)
	{
		const VisionConfig &c = w.cfg;
		const uint64_t D = c.hidden_size, I = c.intermediate_size, K = c.patch_input_dim();
		const bool gated = (c.act_kind == VisionActKind::SiluGated ||
		                    c.act_kind == VisionActKind::GeluTanhGated);
		int rc = upload_mat(w.patch_w, D, K, patch_, err, "patch_embed.weight");
		if (rc == 0)
			rc = upload_vec(w.patch_b, patch_b_, err, "patch_embed.bias");
		if (rc == 0 && c.has_cls_token_end)
			rc = upload_vec(w.class_embed_w, class_embed_w_, err, "class_embed.weight");
		if (rc == 0)
			rc = upload_vec(w.pre_ln_w, pre_ln_w_, err, "pre_ln.weight");
		if (rc == 0)
			rc = upload_vec(w.pre_ln_b, pre_ln_b_, err, "pre_ln.bias");
		blocks_.resize(w.blocks.size());
		for (size_t L = 0u; rc == 0 && L < w.blocks.size(); L++) {
			const VisionBlockWeights &b = w.blocks[L];
			DevBlock                 &d = blocks_[L];
			rc = upload_vec(b.ln1_w, d.ln1_w, err, "ln1.weight");
			if (rc == 0) rc = upload_vec(b.ln1_b, d.ln1_b, err, "ln1.bias");
			if (rc == 0)
				rc = upload_vec(b.post_attn_ln_w, d.post_attn_ln_w, err,
				                "post_attn_ln.weight");
			if (rc == 0) rc = upload_mat(b.qkv_w, 3u * D, D, d.qkv, err, "qkv.weight");
			if (rc == 0) rc = upload_vec(b.qkv_b, d.qkv_b, err, "qkv.bias");
			if (rc == 0)
				rc = upload_vec(b.q_norm_w, d.q_norm_w, err, "attn_q_norm.weight");
			if (rc == 0)
				rc = upload_vec(b.k_norm_w, d.k_norm_w, err, "attn_k_norm.weight");
			if (rc == 0) rc = upload_mat(b.attn_out_w, D, D, d.attn_out, err, "attn_out.weight");
			if (rc == 0) rc = upload_vec(b.attn_out_b, d.attn_out_b, err, "attn_out.bias");
			if (rc == 0) rc = upload_vec(b.ln2_w, d.ln2_w, err, "ln2.weight");
			if (rc == 0) rc = upload_vec(b.ln2_b, d.ln2_b, err, "ln2.bias");
			if (rc == 0)
				rc = upload_vec(b.post_ffn_ln_w, d.post_ffn_ln_w, err,
				                "post_ffn_ln.weight");
			if (rc == 0) {
				if (gated) {
					rc = upload_mat(b.mlp_gate_w, I, D, d.gate, err, "mlp_gate.weight");
					if (rc == 0) rc = upload_vec(b.mlp_gate_b, d.gate_b, err, "mlp_gate.bias");
					if (rc == 0) rc = upload_mat(b.mlp_up_w, I, D, d.up, err, "mlp_up.weight");
					if (rc == 0) rc = upload_vec(b.mlp_up_b, d.up_b, err, "mlp_up.bias");
				} else {
					rc = upload_mat(b.mlp_fc1_w, I, D, d.fc1, err, "mlp_fc1.weight");
					if (rc == 0) rc = upload_vec(b.mlp_fc1_b, d.fc1_b, err, "mlp_fc1.bias");
				}
			}
			if (rc == 0) rc = upload_mat(b.mlp_fc2_w, D, I, d.fc2, err, "mlp_fc2.weight");
			if (rc == 0) rc = upload_vec(b.mlp_fc2_b, d.fc2_b, err, "mlp_fc2.bias");
			d.clip_q = b.clip_q;
			d.clip_k = b.clip_k;
			d.clip_v = b.clip_v;
			d.clip_o = b.clip_o;
			d.clip_gate = b.clip_gate;
			d.clip_up = b.clip_up;
			d.clip_down = b.clip_down;
		}
		if (rc == 0)
			rc = upload_vec(w.post_ln_w, post_ln_w_, err, "post_ln.weight");
		if (rc == 0)
			rc = upload_vec(w.post_ln_b, post_ln_b_, err, "post_ln.bias");
		if (rc == 0) {
			switch (c.projector_kind) {
			case VisionProjectorKind::QwenSpatialMerger:
				rc = upload_merger(w.merger, merger_, err);
				deepstack_.resize(w.deepstack_mergers.size());
				for (size_t i = 0u; rc == 0 && i < w.deepstack_mergers.size(); i++)
					rc = upload_merger(w.deepstack_mergers[i], deepstack_[i], err);
				break;
			case VisionProjectorKind::PixtralMergerMlp:
				if (c.has_spatial_patch_merger) {
					const uint64_t mm = static_cast<uint64_t>(c.spatial_merge_size) * c.spatial_merge_size;
					rc = upload_mat(w.pixtral_patch_merger_w, D, mm * D, pixtral_patch_merger_, err,
							"merger.patch_merger.weight");
				}
				if (rc == 0)
					rc = upload_merger(w.merger, merger_, err); /* includes the optional pre-projector norm */
				break;
			case VisionProjectorKind::SigLipAvgPoolRms:
				rc = upload_vec(w.soft_emb_norm_w, soft_emb_norm_w_, err, "merger.soft_emb_norm.weight");
				if (rc == 0)
					rc = upload_mat(w.input_proj_w, c.out_hidden_size, D, input_proj_, err,
							"merger.input_proj.weight");
				break;
			case VisionProjectorKind::Mlp2LayerGelu:
				rc = upload_merger(w.merger, merger_, err);
				break;
			case VisionProjectorKind::Gemma4PoolRmsProj:
				if (c.standardize) {
					rc = upload_vec(w.std_bias_w, std_bias_w_, err, "std_bias");
					if (rc == 0)
						rc = upload_vec(w.std_scale_w, std_scale_w_, err,
						                "std_scale");
				}
				if (rc == 0)
					rc = upload_mat(w.input_proj_w, c.out_hidden_size, D,
					                input_proj_, err,
					                "merger.input_proj.weight");
				break;
			case VisionProjectorKind::Llama4PixelShuffleProj:
				rc = upload_merger(w.merger, merger_, err);
				if (rc == 0)
					rc = upload_mat(w.llama4_proj_w, c.out_hidden_size,
					                merger_.out_dim, llama4_proj_, err,
					                "merger.fc1.weight");
				break;
			}
		}
		if (rc == 0 && c.arch != VisionArch::SigLip) {
			if (c.head_dim() % 4u != 0u) {
				set_err(err, "unsupported head_dim for 2D vision RoPE");
				return -EINVAL;
			}
			rc = upload_vec(build_rope_inv_freq(c), inv_freq_, err, "rope inv_freq");
		}
		if (rc == 0)
			pos_embed_w_ = std::move(w.pos_embed_w);
		return rc;
	}

	/* ---------------------------------------------------------------- */
	/* Kernel launches                                                   */
	/* ---------------------------------------------------------------- */

	template <typename... Args>
	int launch(hipFunction_t fn, unsigned int gx, unsigned int gy, unsigned int bx, Args... args)
	{
		void *params[] = {const_cast<void *>(static_cast<const void *>(&args))...};
		if (api_.hipModuleLaunchKernel(fn, gx, gy, 1u, bx, 1u, 1u, 0u, stream_, params, nullptr) != kHipSuccess)
			return -EIO;
		return 0;
	}

	static unsigned int blocks_for(uint64_t n) { return static_cast<unsigned int>((n + 255u) / 256u); }

	/* C[M, W.rows] = A[M, W.cols] @ W^T (+ bias) */
	int gemm(const void *A, const DevMat &W, const DevVec &bias, void *C, uint32_t M)
	{
		if (M == 0u)
			return 0;
		return launch(fn_.gemm, (W.rows + 63u) / 64u, (M + 63u) / 64u, 128u,
			      A, static_cast<const void *>(W.w), static_cast<const void *>(bias.p), C,
			      M, W.rows, W.cols, static_cast<uint32_t>(bias.p != nullptr ? 1u : 0u));
	}

	int gemm_clipped(const void *A, uint32_t M, const DevMat &W, const DevVec &bias, void *C,
	                 const VisionClipBounds &clip, bool use_clip, void *clamp_tmp)
	{
		const void *A_in = A;
		if (use_clip && clip.has_in() && M > 0u) {
			const uint64_t in_n = static_cast<uint64_t>(M) * W.cols;
			const int rc = launch(fn_.clamp, blocks_for(in_n), 1u, 256u, A, clamp_tmp,
			                      in_n, clip.in_min, clip.in_max);
			if (rc != 0)
				return rc;
			A_in = clamp_tmp;
		}
		int rc = gemm(A_in, W, bias, C, M);
		if (rc == 0 && use_clip && clip.has_out() && M > 0u) {
			const uint64_t out_n = static_cast<uint64_t>(M) * W.rows;
			rc = launch(fn_.clamp, blocks_for(out_n), 1u, 256u, C, C, out_n,
			            clip.out_min, clip.out_max);
		}
		return rc;
	}

	int add_residual(void *x, const void *y, uint64_t n)
	{
		return launch(fn_.add_residual, blocks_for(n), 1u, 256u, x, y, n);
	}

	/* In place when out == x. LayerNorm or RMSNorm per the config. */
	int norm(const void *x, const DevVec &w, const DevVec &b, void *out, uint32_t rows, uint32_t dim)
	{
		if (rows == 0u)
			return 0;
		if (cfg_.norm_kind == VisionNormKind::RmsNorm)
			return launch(fn_.rmsnorm, rows, 1u, 256u, x, static_cast<const void *>(w.p), out, rows, dim,
				      cfg_.norm_eps, 0u);
		return launch(fn_.layernorm, rows, 1u, 256u, x, static_cast<const void *>(w.p),
			      static_cast<const void *>(b.p), out, rows, dim, cfg_.norm_eps);
	}

	int layernorm(const void *x, const DevVec &w, const DevVec &b, void *out, uint32_t rows, uint32_t dim)
	{
		return launch(fn_.layernorm, rows, 1u, 256u, x, static_cast<const void *>(w.p),
			      static_cast<const void *>(b.p), out, rows, dim, cfg_.norm_eps);
	}

	int gelu_exact(void *x, uint64_t n)
	{
		return launch(fn_.gelu_exact, blocks_for(n), 1u, 256u, x, n);
	}

	/* fc1 -> exact GELU -> fc2 on [rows, in_dim] rows. */
	int run_mlp_gelu(const DevMerger &m, const void *in, uint32_t rows, void *mid, void *out)
	{
		int rc = gemm(in, m.fc1, m.fc1_b, mid, rows);
		if (rc == 0)
			rc = gelu_exact(mid, static_cast<uint64_t>(rows) * m.mid_dim);
		if (rc == 0)
			rc = gemm(mid, m.fc2, m.fc2_b, out, rows);
		return rc;
	}

	/* x [N, D] in spatial-merge block order -> [N / m^2, out_dim]. normed is an [N, D] scratch. */
	int run_qwen_merger(const DevMerger &m, const void *x, uint32_t N, void *normed, void *mid, void *out)
	{
		const uint32_t D  = cfg_.hidden_size;
		const uint32_t mm = cfg_.spatial_merge_size * cfg_.spatial_merge_size;
		int rc = m.postshuffle_norm ? layernorm(x, m.norm_w, m.norm_b, normed, N / mm, mm * D)
					    : layernorm(x, m.norm_w, m.norm_b, normed, N, D);
		if (rc == 0)
			rc = run_mlp_gelu(m, normed, N / mm, mid, out);
		return rc;
	}

	/* ---------------------------------------------------------------- */
	/* Scratch                                                           */
	/* ---------------------------------------------------------------- */

	struct Scratch {
		ScratchBuf patches, x, tmp, qkv, ctx, proj, h1, h2, pos, hidx, widx, mid, out,
			ds_out, clamp_tmp, part_out;
	};

	int reserve(ScratchBuf &b, size_t bytes)
	{
		if (bytes == 0u)
			bytes = 16u;
		if (b.p && b.cap >= bytes)
			return 0;
		if (b.p) {
			int rc = sync(); /* a previous encode's kernels are complete, but never free under a live stream */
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

	/* ---------------------------------------------------------------- */
	/* Forward pass                                                      */
	/* ---------------------------------------------------------------- */

	int encode_impl(const PreprocessedImage &img, VisionOutput &out, std::string *err)
	{
		const VisionConfig &cfg = cfg_;
		const VisionGridGeometry &g = img.geom;
		const size_t D = cfg.hidden_size;
		const size_t gt = std::max<uint32_t>(g.grid_t, 1u);
		const size_t N_patch = gt * g.grid_h * g.grid_w;
		const size_t patch_seg = static_cast<size_t>(g.grid_h) * g.grid_w;
		const size_t seg_len = patch_seg + (cfg.has_cls_token_end ? 1u : 0u);
		const size_t N_enc = gt * seg_len;
		if (N_patch == 0u || img.patch_dim != cfg.patch_input_dim() ||
		    img.patches.size() != N_patch * img.patch_dim) {
			set_err(err, "preprocessed image does not match vision config");
			return -EINVAL;
		}
		if (N_enc > std::numeric_limits<uint32_t>::max() / 4u) {
			set_err(err, "image has too many patches");
			return -EINVAL;
		}
		const uint32_t m =
			(cfg.projector_kind == VisionProjectorKind::QwenSpatialMerger ||
		         cfg.projector_kind == VisionProjectorKind::Llama4PixelShuffleProj ||
		         (cfg.projector_kind == VisionProjectorKind::PixtralMergerMlp &&
		          cfg.has_spatial_patch_merger))
				? std::max<uint32_t>(cfg.spatial_merge_size, 1u)
				: 1u;
		if (g.grid_h % m != 0u || g.grid_w % m != 0u) {
			set_err(err, "patch grid is not divisible by spatial_merge_size");
			return -EINVAL;
		}
		const uint32_t mm = m * m;
		const size_t I = cfg.intermediate_size;
		const size_t hd = cfg.head_dim();
		const size_t O = cfg.out_hidden_size;
		const bool gated = (cfg.act_kind == VisionActKind::SiluGated ||
		                    cfg.act_kind == VisionActKind::GeluTanhGated);
		const bool use_clip = cfg.use_clipped_linears;
		const bool     use_rope = (cfg.arch != VisionArch::SigLip);

		/* Output geometry (rows emitted by the projector) and projector validation, before any device work. */
		uint32_t pool_k = 1u;
		size_t   out_rows = 0u, out_cols = O;
		switch (cfg.projector_kind) {
		case VisionProjectorKind::QwenSpatialMerger:
			if (merger_.in_dim != static_cast<size_t>(mm) * D) {
				set_err(err, "merger fc1 input width mismatch");
				return -EINVAL;
			}
			out_rows = N_patch / mm;
			out_cols = merger_.out_dim;
			break;
		case VisionProjectorKind::PixtralMergerMlp:
			if (merger_.in_dim != D) {
				set_err(err, "projector fc1 input width mismatch");
				return -EINVAL;
			}
			out_rows = N_patch / mm;
			out_cols = merger_.out_dim;
			break;
		case VisionProjectorKind::SigLipAvgPoolRms:
			if (cfg.mm_tokens_per_image != 0u) {
				const uint32_t side_out = isqrt_u32(cfg.mm_tokens_per_image);
				if (side_out == 0u || g.grid_h % side_out != 0u || g.grid_w % side_out != 0u ||
				    g.grid_h / side_out != g.grid_w / side_out) {
					set_err(err, "patch grid incompatible with mm_tokens_per_image avg-pool");
					return -EINVAL;
				}
				pool_k = g.grid_h / side_out;
			}
			out_rows = gt * (g.grid_h / pool_k) * (g.grid_w / pool_k);
			break;
		case VisionProjectorKind::Mlp2LayerGelu:
			if (merger_.in_dim != D) {
				set_err(err, "projector fc1 input width mismatch");
				return -EINVAL;
			}
			out_rows = N_patch;
			out_cols = merger_.out_dim;
			break;
		case VisionProjectorKind::Gemma4PoolRmsProj:
			pool_k =
				std::max<uint32_t>(cfg.pooling_kernel_size ? cfg.pooling_kernel_size
			                                                   : cfg.spatial_merge_size,
			                           1u);
			if (g.grid_h % pool_k != 0u || g.grid_w % pool_k != 0u) {
				set_err(err,
				        "Gemma 4 patch grid not divisible by pooling_kernel_size");
				return -EINVAL;
			}
			out_rows = gt * (g.grid_h / pool_k) * (g.grid_w / pool_k);
			break;
		case VisionProjectorKind::Llama4PixelShuffleProj:
			if (merger_.in_dim != static_cast<size_t>(mm) * D ||
			    llama4_proj_.cols != merger_.out_dim) {
				set_err(err, "Llama 4 adapter input/output width mismatch");
				return -EINVAL;
			}
			out_rows = N_patch / mm;
			out_cols = llama4_proj_.rows;
			break;
		}

		std::vector<float> pos_host;
		if (cfg.pos_embed_kind != VisionPosEmbedKind::None) {
			const int rc = vision_compute_pos_embed_for_grid(cfg, pos_embed_w_, g, pos_host);
			if (rc != 0 || pos_host.size() != N_enc * D) {
				set_err(err, "failed to compute position embeddings for grid");
				return rc != 0 ? rc : -EINVAL;
			}
		}
		std::vector<uint32_t> hi, wi;
		if (use_rope) {
			vision_compute_2d_rope_coords(cfg, g, hi, wi);
			if (hi.size() != N_enc || wi.size() != N_enc) {
				set_err(err, "unsupported head_dim for 2D vision RoPE");
				return -EINVAL;
			}
		}

		/* Scratch sized for this image. */
		size_t mid_cols = merger_.mid_dim;
		for (const auto &d : deepstack_)
			mid_cols = std::max<size_t>(mid_cols, d.mid_dim);
		const size_t n_ds = (cfg.projector_kind == VisionProjectorKind::QwenSpatialMerger)
					    ? cfg.deepstack_visual_indexes.size() : 0u;
		int rc = 0;
		auto need = [&](ScratchBuf &b, size_t elems, size_t elem_bytes = sizeof(float)) {
			if (rc == 0)
				rc = reserve(b, elems * elem_bytes);
		};
		need(scratch_.patches, N_patch * img.patch_dim);
		need(scratch_.x, N_enc * D);
		need(scratch_.tmp, N_enc * D);
		need(scratch_.qkv, N_enc * 3u * D);
		need(scratch_.ctx, N_enc * D);
		need(scratch_.proj,
		     std::max(N_enc * D, out_rows * static_cast<size_t>(merger_.out_dim)));
		need(scratch_.h1, N_enc * I);
		if (gated)
			need(scratch_.h2, N_enc * I);
		if (use_clip) {
			need(scratch_.clamp_tmp, N_enc * std::max(D, I));
			need(scratch_.part_out, N_enc * D);
		}
		if (!pos_host.empty())
			need(scratch_.pos, N_enc * D);
		if (use_rope) {
			need(scratch_.hidx, N_enc, sizeof(uint32_t));
			need(scratch_.widx, N_enc, sizeof(uint32_t));
		}
		need(scratch_.mid, out_rows * mid_cols);
		need(scratch_.out, out_rows * out_cols);
		if (n_ds != 0u)
			need(scratch_.ds_out,
			     n_ds * (N_patch / mm) *
			             (deepstack_.empty() ? 0u : deepstack_[0].out_dim));
		if (rc != 0) {
			set_err(err, "HipVisionBackend: device scratch allocation failed");
			return rc;
		}

		auto h = [](const ScratchBuf &b) { return b.p; };
		const uint32_t N_patch_u = static_cast<uint32_t>(N_patch);
		const uint32_t Nu = static_cast<uint32_t>(N_enc);
		const uint32_t Du = static_cast<uint32_t>(D);

		/* Patch embedding (+ optional per-tile trailing CLS token) + positions */
		rc = upload(scratch_.patches.p, img.patches.data(), img.patches.size() * sizeof(float));
		if (rc == 0 && !pos_host.empty())
			rc = upload(scratch_.pos.p, pos_host.data(), pos_host.size() * sizeof(float));
		if (rc == 0 && use_rope) {
			rc = upload(scratch_.hidx.p, hi.data(), N_enc * sizeof(uint32_t));
			if (rc == 0)
				rc = upload(scratch_.widx.p, wi.data(), N_enc * sizeof(uint32_t));
		}
		if (rc != 0)
			return fail(err, rc, "host to device copy failed");
		void *x = h(scratch_.x), *tmp = h(scratch_.tmp);
		if (cfg.has_cls_token_end) {
			rc = gemm(h(scratch_.patches), patch_, patch_b_, tmp, N_patch_u);
			if (rc == 0)
				rc = launch(fn_.cls_append,
				            blocks_for(static_cast<uint64_t>(N_enc) * D), 1u, 256u,
				            static_cast<const void *>(tmp),
				            static_cast<const void *>(class_embed_w_.p), x,
				            static_cast<uint32_t>(gt),
				            static_cast<uint32_t>(patch_seg), Du);
		} else {
			rc = gemm(h(scratch_.patches), patch_, patch_b_, x, N_patch_u);
		}
		if (rc == 0 && !pos_host.empty())
			rc = add_residual(x, h(scratch_.pos), static_cast<uint64_t>(N_enc) * D);
		if (rc == 0 && cfg.has_pre_norm)
			rc = norm(x, pre_ln_w_, pre_ln_b_, x, Nu, Du);
		if (rc != 0)
			return fail(err, rc, "kernel launch failed");

		const float attn_scale = (cfg.attn_scale_override > 0.0f)
		                                 ? cfg.attn_scale_override
		                                 : (1.0f / std::sqrt(static_cast<float>(hd)));
		uint32_t rope_mode = 0u;
		if (cfg.arch == VisionArch::Gemma4)
			rope_mode = 1u;
		else if (cfg.arch == VisionArch::Llama4)
			rope_mode = 2u;

		/* HF hidden_states[vision_feature_layer]: index 0 is the embeddings, depth the last block (same as CPU). */
		uint32_t effective_depth = cfg.depth;
		if (cfg.vision_feature_layer < -1) {
			const int64_t e = static_cast<int64_t>(cfg.depth) + 1 + cfg.vision_feature_layer;
			effective_depth = static_cast<uint32_t>(std::clamp<int64_t>(e, 1, cfg.depth));
		} else if (cfg.vision_feature_layer >= 1) {
			effective_depth = std::min<uint32_t>(cfg.depth, static_cast<uint32_t>(cfg.vision_feature_layer));
		}
		for (uint32_t L = 0u; rc == 0 && L < effective_depth; L++) {
			const DevBlock &b = blocks_[L];
			rc = norm(x, b.ln1_w, b.ln1_b, tmp, Nu, Du);
			if (rc == 0) {
				const bool split_qkv_clip =
					use_clip && (b.clip_q.has_in() || b.clip_q.has_out() ||
				                     b.clip_k.has_in() || b.clip_k.has_out() ||
				                     b.clip_v.has_in() || b.clip_v.has_out());
				if (split_qkv_clip) {
					const VisionClipBounds *clips[3] = {&b.clip_q, &b.clip_k,
					                                    &b.clip_v};
					for (uint32_t p = 0u; rc == 0 && p < 3u; p++) {
						DevMat w_part;
						w_part.w = static_cast<uint8_t *>(b.qkv.w) +
						           static_cast<size_t>(p) * D * D *
						                   sizeof(uint16_t);
						w_part.rows = Du;
						w_part.cols = Du;
						DevVec b_part;
						if (b.qkv_b.p != nullptr) {
							b_part.p =
								static_cast<uint8_t *>(b.qkv_b.p) +
								static_cast<size_t>(p) * D *
									sizeof(float);
							b_part.n = Du;
						}
						rc = gemm_clipped(tmp, Nu, w_part, b_part,
						                  h(scratch_.part_out), *clips[p],
						                  true, h(scratch_.clamp_tmp));
						if (rc == 0)
							rc = launch(
								fn_.scatter_qkv_part,
								blocks_for(static_cast<uint64_t>(
										   N_enc) *
							                   D),
								1u, 256u,
								static_cast<const void *>(
									h(scratch_.part_out)),
								h(scratch_.qkv), Nu, Du, p);
					}
				} else {
					rc = gemm(tmp, b.qkv, b.qkv_b, h(scratch_.qkv), Nu);
				}
			}
			if (rc == 0 && (cfg.has_qk_norm || cfg.has_v_norm_weightless))
				rc = launch(fn_.qkv_rmsnorm, Nu, 3u * cfg.num_heads, 32u,
				            h(scratch_.qkv),
				            static_cast<const void *>(b.q_norm_w.p),
				            static_cast<const void *>(b.k_norm_w.p), Nu, Du,
				            cfg.num_heads, static_cast<uint32_t>(hd),
				            cfg.has_v_norm_weightless ? 1u : 0u, cfg.norm_eps);
			if (rc == 0 && use_rope)
				rc = launch(fn_.rope2d,
				            blocks_for(static_cast<uint64_t>(N_enc) * 2u *
				                       cfg.num_heads * (hd / 2u)),
				            1u, 256u, h(scratch_.qkv),
				            static_cast<const void *>(h(scratch_.hidx)),
				            static_cast<const void *>(h(scratch_.widx)),
				            static_cast<const void *>(inv_freq_.p), Nu, Du,
				            cfg.num_heads, static_cast<uint32_t>(hd), rope_mode);
			if (rc == 0)
				rc = launch(fn_.attn, (Nu + 15u) / 16u, cfg.num_heads, 256u,
				            static_cast<const void *>(h(scratch_.qkv)),
				            h(scratch_.ctx), Nu, static_cast<uint32_t>(seg_len),
				            cfg.num_heads, static_cast<uint32_t>(hd), attn_scale);
			if (rc == 0)
				rc = gemm_clipped(h(scratch_.ctx), Nu, b.attn_out, b.attn_out_b,
				                  h(scratch_.proj), b.clip_o, use_clip,
				                  h(scratch_.clamp_tmp));
			if (rc == 0 && cfg.has_4_norms) {
				rc = norm(h(scratch_.proj), b.post_attn_ln_w, DevVec{}, tmp, Nu,
				          Du);
				if (rc == 0)
					rc = add_residual(x, tmp, static_cast<uint64_t>(N_enc) * D);
			} else if (rc == 0) {
				rc = add_residual(x, h(scratch_.proj),
				                  static_cast<uint64_t>(N_enc) * D);
			}

			if (rc == 0)
				rc = norm(x, b.ln2_w, b.ln2_b, tmp, Nu, Du);
			if (rc == 0 && gated) {
				rc = gemm_clipped(tmp, Nu, b.gate, b.gate_b, h(scratch_.h1),
				                  b.clip_gate, use_clip, h(scratch_.clamp_tmp));
				if (rc == 0)
					rc = gemm_clipped(tmp, Nu, b.up, b.up_b, h(scratch_.h2),
					                  b.clip_up, use_clip,
					                  h(scratch_.clamp_tmp));
				if (rc == 0) {
					const hipFunction_t act_fn =
						(cfg.act_kind == VisionActKind::GeluTanhGated)
							? fn_.geglu_tanh
							: fn_.swiglu;
					rc = launch(
						act_fn,
						blocks_for(static_cast<uint64_t>(N_enc) * I), 1u,
						256u, static_cast<const void *>(h(scratch_.h1)),
						static_cast<const void *>(h(scratch_.h2)),
						h(scratch_.h1), static_cast<uint64_t>(N_enc) * I);
				}
			} else if (rc == 0) {
				rc = gemm(tmp, b.fc1, b.fc1_b, h(scratch_.h1), Nu);
				if (rc == 0)
					rc = launch(cfg.act_kind == VisionActKind::GeluTanh
					                    ? fn_.gelu_tanh
					                    : fn_.gelu_exact,
					            blocks_for(static_cast<uint64_t>(N_enc) * I),
					            1u, 256u, h(scratch_.h1),
					            static_cast<uint64_t>(N_enc) * I);
			}
			if (rc == 0)
				rc = gemm_clipped(h(scratch_.h1), Nu, b.fc2, b.fc2_b,
				                  h(scratch_.proj), b.clip_down, use_clip,
				                  h(scratch_.clamp_tmp));
			if (rc == 0 && cfg.has_4_norms) {
				rc = norm(h(scratch_.proj), b.post_ffn_ln_w, DevVec{}, tmp, Nu, Du);
				if (rc == 0)
					rc = add_residual(x, tmp, static_cast<uint64_t>(N_enc) * D);
			} else if (rc == 0) {
				rc = add_residual(x, h(scratch_.proj),
				                  static_cast<uint64_t>(N_enc) * D);
			}

			for (size_t di = 0u; rc == 0 && di < n_ds; di++) {
				if (cfg.deepstack_visual_indexes[di] != L)
					continue;
				const size_t rows = N_patch / mm;
				const size_t odim = deepstack_[di].out_dim;
				void *dst = static_cast<uint8_t *>(scratch_.ds_out.p) + di * rows * odim * sizeof(float);
				rc = run_qwen_merger(deepstack_[di], x, Nu, tmp, h(scratch_.mid), dst);
				ds_done_.push_back(di);
			}
		}
		if (rc == 0 && cfg.has_post_norm)
			rc = norm(x, post_ln_w_, post_ln_b_, x, Nu, Du);
		if (rc == 0 && cfg.has_cls_token_end) {
			rc = launch(fn_.cls_drop, blocks_for(static_cast<uint64_t>(N_patch) * D),
			            1u, 256u, static_cast<const void *>(x), tmp,
			            static_cast<uint32_t>(gt), static_cast<uint32_t>(patch_seg),
			            Du);
			x = tmp;
		}
		if (rc != 0)
			return fail(err, rc, "kernel launch failed");

		/* Projector */
		void *out_dev = h(scratch_.out);
		out.grid_t    = static_cast<uint32_t>(gt);
		switch (cfg.projector_kind) {
		case VisionProjectorKind::QwenSpatialMerger:
			rc = run_qwen_merger(merger_, x, N_patch_u, tmp, h(scratch_.mid), out_dev);
			out.grid_h = g.grid_h / m;
			out.grid_w = g.grid_w / m;
			break;
		case VisionProjectorKind::PixtralMergerMlp: {
			if (merger_.norm_w.p != nullptr)
				rc = launch(fn_.rmsnorm, N_patch_u, 1u, 256u,
				            static_cast<const void *>(x),
				            static_cast<const void *>(merger_.norm_w.p), x,
				            N_patch_u, Du, cfg.norm_eps, 0u);
			const void *cur = x;
			if (rc == 0 && cfg.has_spatial_patch_merger) {
				/* torch.unfold channel order: d * m^2 + (kh * m + kw). */
				rc = launch(fn_.unfold,
				            blocks_for(static_cast<uint64_t>(N_patch) * D), 1u,
				            256u, static_cast<const void *>(x), tmp,
				            static_cast<uint32_t>(gt), g.grid_h, g.grid_w, m, Du);
				if (rc == 0)
					rc = gemm(tmp, pixtral_patch_merger_, DevVec{}, h(scratch_.proj),
						  static_cast<uint32_t>(out_rows));
				cur = h(scratch_.proj);
			}
			if (rc == 0)
				rc = run_mlp_gelu(merger_, cur, static_cast<uint32_t>(out_rows), h(scratch_.mid), out_dev);
			out.grid_h = g.grid_h / m;
			out.grid_w = g.grid_w / m;
			break;
		}
		case VisionProjectorKind::SigLipAvgPoolRms: {
			rc = launch(fn_.avg_pool, blocks_for(static_cast<uint64_t>(out_rows) * D),
			            1u, 256u, static_cast<const void *>(x), tmp,
			            static_cast<uint32_t>(gt), g.grid_h, g.grid_w, pool_k, Du,
			            1.0f);
			if (rc == 0)
				rc = launch(fn_.rmsnorm, static_cast<uint32_t>(out_rows), 1u, 256u,
					    static_cast<const void *>(tmp), static_cast<const void *>(soft_emb_norm_w_.p),
					    h(scratch_.proj), static_cast<uint32_t>(out_rows), Du, cfg.norm_eps,
					    cfg.soft_emb_norm_offset_applied ? 0u : 1u);
			if (rc == 0)
				rc = gemm(h(scratch_.proj), input_proj_, DevVec{}, out_dev, static_cast<uint32_t>(out_rows));
			out.grid_h = g.grid_h / pool_k;
			out.grid_w = g.grid_w / pool_k;
			break;
		}
		case VisionProjectorKind::Mlp2LayerGelu:
			rc = run_mlp_gelu(merger_, x, N_patch_u, h(scratch_.mid), out_dev);
			out.grid_h = g.grid_h;
			out.grid_w = g.grid_w;
			break;
		case VisionProjectorKind::Gemma4PoolRmsProj: {
			const float pool_scale = std::sqrt(static_cast<float>(D));
			rc = launch(fn_.avg_pool, blocks_for(static_cast<uint64_t>(out_rows) * D),
			            1u, 256u, static_cast<const void *>(x), tmp,
			            static_cast<uint32_t>(gt), g.grid_h, g.grid_w, pool_k, Du,
			            pool_scale);
			if (rc == 0 && cfg.standardize && std_bias_w_.p != nullptr &&
			    std_scale_w_.p != nullptr)
				rc = launch(fn_.standardize,
				            blocks_for(static_cast<uint64_t>(out_rows) * D), 1u,
				            256u, static_cast<const void *>(tmp),
				            static_cast<const void *>(std_bias_w_.p),
				            static_cast<const void *>(std_scale_w_.p), tmp,
				            static_cast<uint32_t>(out_rows), Du);
			if (rc == 0)
				rc = launch(fn_.rmsnorm, static_cast<uint32_t>(out_rows), 1u, 256u,
				            static_cast<const void *>(tmp),
				            static_cast<const void *>(nullptr), h(scratch_.proj),
				            static_cast<uint32_t>(out_rows), Du, cfg.norm_eps, 0u);
			if (rc == 0)
				rc = gemm(h(scratch_.proj), input_proj_, DevVec{}, out_dev,
				          static_cast<uint32_t>(out_rows));
			out.grid_h = g.grid_h / pool_k;
			out.grid_w = g.grid_w / pool_k;
			break;
		}
		case VisionProjectorKind::Llama4PixelShuffleProj: {
			/* x may alias tmp after cls_drop; write shuffled patches into scratch_.ctx (unused now). */
			void *shuf = h(scratch_.ctx);
			rc = launch(fn_.pixel_shuffle,
			            blocks_for(static_cast<uint64_t>(N_patch) * D), 1u, 256u,
			            static_cast<const void *>(x), shuf, static_cast<uint32_t>(gt),
			            g.grid_h, g.grid_w, m, Du);
			if (rc == 0)
				rc = run_mlp_gelu(merger_, shuf, static_cast<uint32_t>(out_rows),
				                  h(scratch_.mid), h(scratch_.proj));
			if (rc == 0)
				rc = gelu_exact(h(scratch_.proj), out_rows * merger_.out_dim);
			if (rc == 0)
				rc = gemm(h(scratch_.proj), llama4_proj_, DevVec{}, out_dev,
				          static_cast<uint32_t>(out_rows));
			out.grid_h = g.grid_h / m;
			out.grid_w = g.grid_w / m;
			break;
		}
		}
		if (rc != 0)
			return fail(err, rc, "kernel launch failed");

		/* Read back */
		out.embeddings.resize(out_rows * out_cols);
		if (api_.hipMemcpyAsync(out.embeddings.data(), out_dev, out.embeddings.size() * sizeof(float),
					kHipMemcpyDeviceToHost, stream_) != kHipSuccess)
			return fail(err, -EIO, "device to host copy failed");
		for (size_t di : ds_done_) {
			const size_t rows = N_patch / mm;
			const size_t odim = deepstack_[di].out_dim;
			std::vector<float> ds(rows * odim);
			const void *src = static_cast<const uint8_t *>(scratch_.ds_out.p) + di * rows * odim * sizeof(float);
			out.deepstack.emplace_back(static_cast<uint32_t>(di), std::move(ds));
			if (api_.hipMemcpyAsync(out.deepstack.back().second.data(), src,
						rows * odim * sizeof(float), kHipMemcpyDeviceToHost, stream_) != kHipSuccess)
				return fail(err, -EIO, "device to host copy failed");
		}
		ds_done_.clear();
		rc = sync();
		if (rc != 0)
			return fail(err, rc, "stream synchronize failed");
		out.d_model  = static_cast<uint32_t>(out_cols);
		out.n_tokens = static_cast<uint32_t>(out_rows);
		return 0;
	}

	int fail(std::string *err, int rc, const char *what)
	{
		ds_done_.clear();
		set_err(err, std::string("HipVisionBackend: ") + what);
		return rc;
	}

	Api         api_{};
	hipModule_t module_ = nullptr;
	hipStream_t stream_ = nullptr;
	hipEvent_t  event_  = nullptr;
	Fns         fn_{};
	std::string device_name_;

	VisionConfig cfg_{};
	bool         loaded_ = false;
	size_t       dev_bytes_ = 0u;
	std::vector<Alloc> allocs_;

	DevMat patch_;
	DevVec patch_b_, class_embed_w_, pre_ln_w_, pre_ln_b_, post_ln_w_, post_ln_b_,
		soft_emb_norm_w_, std_bias_w_, std_scale_w_, inv_freq_;
	std::vector<DevBlock> blocks_;
	DevMerger             merger_;
	std::vector<DevMerger> deepstack_;
	DevMat pixtral_patch_merger_, input_proj_, llama4_proj_;
	std::vector<float>    pos_embed_w_; /* host FP32 [num_pos, D]: interpolated per grid at encode time */

	Scratch             scratch_;
	std::vector<size_t> ds_done_;
};

} /* namespace */

std::unique_ptr<VisionBackend> create_hip_vision_backend()
{
	return std::make_unique<HipVisionBackend>();
}

} /* namespace cinder */
