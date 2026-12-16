/*
 * Cinder: engine/snac_decoder_hip.cpp
 *
 * HipSnacDecoderBackend: SNAC 24 kHz neural audio codec decoder on an AMD
 * Radeon AI PRO R9700 (gfx1201). Discovers libamdhip64.dylib and
 * r9700_ops.hsaco dynamically (honoring CINDER_HIP_LIB / CINDER_HSACO),
 * normalizes weight_norm / MLX-vs-PT conv layouts at init, uploads FP32
 * weights, and executes all stages on an owned HIP stream via
 * engine/kernels/tts_extra_ops.hip.
 */
#include "snac_decoder_backend.h"

#include "artifact_paths.h"
#include "ggml_dequant.h"
#include "hf_config.h"
#include "json.h"
#include "safetensors_hf.h"
#include "tts_backend.h"

#include <algorithm>
#include <array>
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
#include <random>
#include <string>
#include <sys/stat.h>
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
constexpr uint32_t kMaxKernelElems = std::numeric_limits<uint32_t>::max() - 255u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

bool is_dir_path(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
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
		std::fprintf(stderr, "HipSnacDecoderBackend: missing symbol '%s'\n", name);
		out = nullptr;
		return false;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

int decode_raw_to_f32(const SafetensorsRawTensor &rt, std::vector<float> &out, std::string *err)
{
	uint64_t ne = 1u;
	for (uint64_t d : rt.shape) {
		if (__builtin_mul_overflow(ne, d, &ne)) {
			set_err(err, "SNAC tensor element count overflow on " + rt.raw_name);
			return -EINVAL;
		}
	}
	if (ne > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		set_err(err, "SNAC tensor too large on " + rt.raw_name);
		return -EINVAL;
	}
	const size_t n = static_cast<size_t>(ne);
	out.resize(n);
	if (rt.dtype == PlaneDtype::F32) {
		if (rt.nbytes < n * sizeof(float)) {
			set_err(err, "SNAC F32 byte size mismatch on " + rt.raw_name);
			return -EINVAL;
		}
		std::memcpy(out.data(), rt.data, n * sizeof(float));
	} else if (rt.dtype == PlaneDtype::F16) {
		if (rt.nbytes < n * sizeof(uint16_t)) {
			set_err(err, "SNAC F16 byte size mismatch on " + rt.raw_name);
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; ++i) {
			uint16_t bits = 0u;
			std::memcpy(&bits, rt.data + i * 2u, 2u);
			out[i] = f16_to_f32(bits);
		}
	} else if (rt.dtype == PlaneDtype::BF16) {
		if (rt.nbytes < n * sizeof(uint16_t)) {
			set_err(err, "SNAC BF16 byte size mismatch on " + rt.raw_name);
			return -EINVAL;
		}
		for (size_t i = 0u; i < n; ++i) {
			uint16_t bits = 0u;
			std::memcpy(&bits, rt.data + i * 2u, 2u);
			out[i] = bf16_to_f32(bits);
		}
	} else {
		set_err(err, "unsupported SNAC tensor dtype on " + rt.raw_name);
		return -ENOTSUP;
	}
	for (float v : out) {
		if (!std::isfinite(v)) {
			set_err(err, "non-finite value in SNAC tensor " + rt.raw_name);
			return -EINVAL;
		}
	}
	return 0;
}

const SafetensorsRawTensor *
find_tensor_any(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                std::initializer_list<std::string> names)
{
	for (const std::string &n : names) {
		auto it = raw.find(n);
		if (it != raw.end())
			return &it->second;
	}
	return nullptr;
}

int load_vec_any(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                 std::initializer_list<std::string> names, size_t expected_len,
                 std::vector<float> &out, std::string *err, const char *label)
{
	const SafetensorsRawTensor *rt = find_tensor_any(raw, names);
	if (!rt) {
		set_err(err, std::string("missing SNAC tensor: ") + label);
		return -ENOENT;
	}
	int rc = decode_raw_to_f32(*rt, out, err);
	if (rc != 0)
		return rc;
	if (out.size() != expected_len) {
		set_err(err, std::string("SNAC tensor ") + label + " length mismatch (got " +
		                     std::to_string(out.size()) + ", expected " +
		                     std::to_string(expected_len) + ")");
		return -EINVAL;
	}
	return 0;
}

int load_wn_conv_3d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                    const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t d0,
                    uint32_t d_chan, uint32_t d_k, bool archive_is_mlx,
                    std::vector<float> &out_canon, std::string *err)
{
	const SafetensorsRawTensor *rt_g =
		find_tensor_any(raw, {pfx_mlx + ".weight_g", pfx_pt + ".weight_g",
	                              pfx_mlx + ".parametrizations.weight.original0",
	                              pfx_pt + ".parametrizations.weight.original0"});
	const SafetensorsRawTensor *rt_v =
		find_tensor_any(raw, {pfx_mlx + ".weight_v", pfx_pt + ".weight_v",
	                              pfx_mlx + ".parametrizations.weight.original1",
	                              pfx_pt + ".parametrizations.weight.original1"});
	const SafetensorsRawTensor *rt_w = nullptr;
	if (!rt_g || !rt_v) {
		rt_w = find_tensor_any(raw, {pfx_mlx + ".weight", pfx_pt + ".weight"});
		if (!rt_w) {
			set_err(err, "missing SNAC conv weights for " + pfx_mlx + " / " + pfx_pt);
			return -ENOENT;
		}
	}

	const SafetensorsRawTensor *shape_ref = rt_v ? rt_v : rt_w;
	if (shape_ref->shape.size() != 3u || shape_ref->shape[0] != d0) {
		set_err(err, "unexpected SNAC conv rank/d0 on " + shape_ref->raw_name);
		return -EINVAL;
	}

	bool is_mlx = false;
	if (shape_ref->shape[1] == d_k && shape_ref->shape[2] == d_chan) {
		is_mlx = (d_k == d_chan) ? archive_is_mlx : true;
	} else if (shape_ref->shape[1] == d_chan && shape_ref->shape[2] == d_k) {
		is_mlx = false;
	} else {
		set_err(err, "unexpected SNAC conv shape on " + shape_ref->raw_name);
		return -EINVAL;
	}

	std::vector<float> raw_w;
	if (rt_w) {
		int rc = decode_raw_to_f32(*rt_w, raw_w, err);
		if (rc != 0)
			return rc;
	} else {
		std::vector<float> g;
		std::vector<float> v;
		int rc = decode_raw_to_f32(*rt_g, g, err);
		if (rc != 0)
			return rc;
		rc = decode_raw_to_f32(*rt_v, v, err);
		if (rc != 0)
			return rc;
		if (g.size() != d0) {
			set_err(err, "SNAC weight_g size mismatch on " + rt_g->raw_name);
			return -EINVAL;
		}
		const size_t slice = static_cast<size_t>(d_chan) * d_k;
		if (v.size() != static_cast<size_t>(d0) * slice) {
			set_err(err, "SNAC weight_v size mismatch on " + rt_v->raw_name);
			return -EINVAL;
		}
		raw_w.resize(v.size());
		for (uint32_t o = 0u; o < d0; ++o) {
			const float *vp = v.data() + static_cast<size_t>(o) * slice;
			float *wp = raw_w.data() + static_cast<size_t>(o) * slice;
			double sq = 0.0;
			for (size_t i = 0u; i < slice; ++i)
				sq += static_cast<double>(vp[i]) * static_cast<double>(vp[i]);
			const double norm = std::sqrt(sq);
			const double scale =
				(norm > 1e-12) ? (static_cast<double>(g[o]) / norm) : 0.0;
			for (size_t i = 0u; i < slice; ++i)
				wp[i] = static_cast<float>(static_cast<double>(vp[i]) * scale);
		}
	}

	const size_t slice = static_cast<size_t>(d_chan) * d_k;
	out_canon.resize(static_cast<size_t>(d0) * slice);
	if (!is_mlx) {
		out_canon = std::move(raw_w);
	} else {
		for (uint32_t o = 0u; o < d0; ++o) {
			const float *src = raw_w.data() + static_cast<size_t>(o) * slice;
			float *dst = out_canon.data() + static_cast<size_t>(o) * slice;
			for (uint32_t k = 0u; k < d_k; ++k) {
				for (uint32_t c = 0u; c < d_chan; ++c) {
					dst[static_cast<size_t>(c) * d_k + k] =
						src[static_cast<size_t>(k) * d_chan + c];
				}
			}
		}
	}
	return 0;
}

int load_snac_conv1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                     const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t out_c,
                     uint32_t in_c, uint32_t k, uint32_t stride, uint32_t dilation, uint32_t groups,
                     bool has_bias, bool archive_is_mlx, TtsConv1dF32 &dst, std::string *err)
{
	dst = TtsConv1dF32{};
	dst.out_channels = out_c;
	dst.in_channels = in_c / groups;
	dst.kernel_size = k;
	dst.stride = stride;
	dst.dilation = dilation;
	dst.groups = groups;
	int rc = load_wn_conv_3d(raw, pfx_mlx, pfx_pt, out_c, dst.in_channels, k, archive_is_mlx,
	                         dst.weight, err);
	if (rc != 0)
		return rc;
	if (has_bias) {
		rc = load_vec_any(raw, {pfx_mlx + ".bias", pfx_pt + ".bias"}, out_c, dst.bias, err,
		                  pfx_mlx.c_str());
		if (rc != 0)
			return rc;
	}
	return 0;
}

int load_snac_conv_t1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                       const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t in_c,
                       uint32_t out_c, uint32_t k, uint32_t stride, bool archive_is_mlx,
                       TtsConvTranspose1dF32 &dst, std::string *err)
{
	dst = TtsConvTranspose1dF32{};
	dst.in_channels = in_c;
	dst.out_channels = out_c;
	dst.kernel_size = k;
	dst.stride = stride;
	int rc = load_wn_conv_3d(raw, pfx_mlx, pfx_pt, in_c, out_c, k, archive_is_mlx, dst.weight,
	                         err);
	if (rc != 0)
		return rc;
	return load_vec_any(raw, {pfx_mlx + ".bias", pfx_pt + ".bias"}, out_c, dst.bias, err,
	                    pfx_mlx.c_str());
}

struct SnacResUnitHost {
	std::vector<float> act1_alpha;
	TtsConv1dF32 conv1;
	std::vector<float> act2_alpha;
	TtsConv1dF32 conv2;
	uint32_t dilation = 1u;
};

struct SnacBlockHost {
	std::vector<float> snake_alpha;
	TtsConvTranspose1dF32 conv_t;
	TtsConv1dF32 noise_linear;
	SnacResUnitHost res[3];
	uint32_t stride = 1u;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
};

struct SnacHostWeights {
	std::array<std::vector<float>, 3> codebooks;
	std::array<TtsConv1dF32, 3> out_proj;
	TtsConv1dF32 stem_conv0;
	TtsConv1dF32 stem_conv1;
	std::array<SnacBlockHost, 4> blocks;
	std::vector<float> head_alpha;
	TtsConv1dF32 head_conv;
};

struct DevVec {
	void *p = nullptr;
	uint32_t n = 0u;
};

struct DevConv1dF32 {
	DevVec w;
	DevVec b;
	uint32_t out_ch = 0u;
	uint32_t in_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvTranspose1dF32 {
	DevVec w;
	DevVec b;
	uint32_t in_ch = 0u;
	uint32_t out_ch = 0u;
	uint32_t ksize = 0u;
	uint32_t stride = 1u;
};

struct DevSnacResUnit {
	DevVec act1_alpha;
	DevConv1dF32 conv1;
	DevVec act2_alpha;
	DevConv1dF32 conv2;
	uint32_t dilation = 1u;
};

struct DevSnacBlock {
	DevVec snake_alpha;
	DevConvTranspose1dF32 conv_t;
	DevConv1dF32 noise_linear;
	DevSnacResUnit res[3];
	uint32_t stride = 1u;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
};

struct ScratchBuf {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipSnacDecoderBackend final : public SnacDecoderBackend
{
public:
	HipSnacDecoderBackend()
	{
		std::memset(&api_, 0, sizeof(api_));
		std::memset(&fn_, 0, sizeof(fn_));
	}

	~HipSnacDecoderBackend() override
	{
		cleanup();
	}

	const char *name() const override
	{
		return "hip";
	}
	bool is_ready() const override
	{
		return ready_;
	}
	const SnacConfig &config() const override
	{
		return cfg_;
	}
	uint32_t output_sample_rate() const override
	{
		return cfg_.sampling_rate;
	}
	uint32_t samples_per_frame() const override
	{
		return cfg_.samples_per_frame();
	}

	int init(const std::string &model_path, std::string *err) override
	{
		cleanup();
		SnacConfig cfg;
		SnacHostWeights hw;
		int rc = load_host_weights(model_path, cfg, hw, err);
		if (rc != 0)
			return rc;

		rc = init_runtime(err);
		if (rc == 0)
			rc = upload_weights(hw, err);
		if (rc != 0) {
			cleanup();
			return rc;
		}

		cfg_ = cfg;
		ready_ = true;
		return 0;
	}

	int decode_frames(const int32_t *frames_7, uint32_t n_frames,
	                  std::vector<float> &out_pcm_24k, bool zero_noise, uint64_t noise_seed,
	                  std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "HipSnacDecoderBackend is not initialized");
			return -EINVAL;
		}
		if (!frames_7 || n_frames == 0u) {
			set_err(err, "SNAC decode requires non-null frames and n_frames > 0");
			return -EINVAL;
		}
		uint64_t total_codes = 0u;
		uint64_t total_pcm = 0u;
		if (n_frames > kMaxKernelElems ||
		    __builtin_mul_overflow(static_cast<uint64_t>(n_frames), 7ull, &total_codes) ||
		    __builtin_mul_overflow(static_cast<uint64_t>(n_frames),
		                           static_cast<uint64_t>(cfg_.samples_per_frame()),
		                           &total_pcm) ||
		    total_pcm > kMaxKernelElems) {
			set_err(err, "HipSnacDecoderBackend: n_frames overflow");
			return -EINVAL;
		}
		const uint32_t cb_size = cfg_.codebook_size;
		for (uint64_t i = 0u; i < total_codes; ++i) {
			if (frames_7[i] < 0 || static_cast<uint32_t>(frames_7[i]) >= cb_size) {
				set_err(err, "SNAC code index out of range: " +
				                     std::to_string(frames_7[i]));
				return -EINVAL;
			}
		}

		const int rc =
			decode_frames_impl(frames_7, n_frames, static_cast<uint32_t>(total_pcm),
		                           zero_noise, noise_seed, out_pcm_24k, err);
		const int src = sync();
		if (rc != 0) {
			out_pcm_24k.clear();
			return rc;
		}
		if (src != 0) {
			out_pcm_24k.clear();
			set_err(err, "HipSnacDecoderBackend: HIP stream synchronize failed");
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
		hipFunction_t vq_embed;
		hipFunction_t conv1d;
		hipFunction_t conv_t1d;
		hipFunction_t repeat_add;
		hipFunction_t snake1d;
		hipFunction_t noise_add;
		hipFunction_t tanh;
	};

	struct Alloc {
		void *p = nullptr;
		size_t bytes = 0u;
	};

	int load_host_weights(const std::string &model_path, SnacConfig &cfg, SnacHostWeights &hw,
	                      std::string *err)
	{
		cfg = SnacConfig{};
		std::string dir_for_cfg =
			is_dir_path(model_path) ? model_path : hf_parent_dir(model_path);

		std::string cfg_raw;
		if (!dir_for_cfg.empty() &&
		    hf_read_file_string(hf_join_path(dir_for_cfg, "config.json"), cfg_raw)) {
			JsonValue cj;
			if (json_parse(cfg_raw, cj, err) != 0 || !cj.is_object()) {
				if (err && err->empty())
					set_err(err, "invalid SNAC config.json");
				return -EINVAL;
			}
			auto u32 = [&](const char *k, uint32_t &dst) {
				if (const JsonValue *v = cj.find(k);
				    v && v->is_number() && v->as_int(0) > 0)
					dst = static_cast<uint32_t>(v->as_int(0));
			};
			u32("sampling_rate", cfg.sampling_rate);
			u32("encoder_dim", cfg.encoder_dim);
			u32("decoder_dim", cfg.decoder_dim);
			u32("codebook_size", cfg.codebook_size);
			u32("codebook_dim", cfg.codebook_dim);
			u32("latent_dim", cfg.latent_dim_override);
			if (const JsonValue *nv = cj.find("noise"); nv && nv->is_bool())
				cfg.noise = nv->as_bool();
			if (const JsonValue *dv = cj.find("depthwise"); dv && dv->is_bool())
				cfg.depthwise = dv->as_bool();
			if (const JsonValue *dr = cj.find("decoder_rates");
			    dr && dr->is_array() && dr->as_array().size() == 4u) {
				for (size_t i = 0u; i < 4u; ++i) {
					if (dr->as_array()[i].is_number() &&
					    dr->as_array()[i].as_int(0) > 0) {
						cfg.decoder_rates[i] = static_cast<uint32_t>(
							dr->as_array()[i].as_int(0));
					}
				}
			}
			if (const JsonValue *vq = cj.find("vq_strides");
			    vq && vq->is_array() && vq->as_array().size() == 3u) {
				for (size_t i = 0u; i < 3u; ++i) {
					if (vq->as_array()[i].is_number() &&
					    vq->as_array()[i].as_int(0) > 0) {
						cfg.vq_strides[i] = static_cast<uint32_t>(
							vq->as_array()[i].as_int(0));
					}
				}
			}
		}

		if (!cfg.valid()) {
			set_err(err, "invalid SNAC 24 kHz configuration");
			return -EINVAL;
		}

		SafetensorsHfArchive archive;
		int rc = archive.open_weights_only(model_path, err);
		if (rc != 0)
			return rc;
		const auto &raw = archive.raw_tensors();

		const uint32_t L = cfg.latent_dim();
		const uint32_t D = cfg.decoder_dim;
		const uint32_t cb_size = cfg.codebook_size;
		const uint32_t cb_dim = cfg.codebook_dim;

		bool archive_is_mlx = (raw.find("decoder.model.layers.0.weight_v") != raw.end() ||
		                       raw.find("decoder.model.layers.0.weight") != raw.end());
		if (const SafetensorsRawTensor *stem_v = find_tensor_any(
			    raw, {"decoder.model.layers.0.weight_v", "decoder.model.0.weight_v",
		                  "decoder.model.layers.0.parametrizations.weight.original1",
		                  "decoder.model.0.parametrizations.weight.original1",
		                  "decoder.model.layers.0.weight", "decoder.model.0.weight"});
		    stem_v && stem_v->shape.size() == 3u) {
			const uint32_t expect_c = cfg.depthwise ? 1u : L;
			if (expect_c != 7u) {
				if (stem_v->shape[1] == 7u && stem_v->shape[2] == expect_c)
					archive_is_mlx = true;
				else if (stem_v->shape[1] == expect_c && stem_v->shape[2] == 7u)
					archive_is_mlx = false;
			}
		}

		for (uint32_t q = 0u; q < 3u; ++q) {
			const std::string qp = "quantizer.quantizers." + std::to_string(q);
			rc = load_vec_any(raw, {qp + ".codebook.weight"},
			                  static_cast<size_t>(cb_size) * cb_dim, hw.codebooks[q],
			                  err, (qp + ".codebook.weight").c_str());
			if (rc != 0)
				return rc;
			rc = load_snac_conv1d(raw, qp + ".out_proj", qp + ".out_proj", L, cb_dim,
			                      1u, 1u, 1u, 1u, true, archive_is_mlx, hw.out_proj[q],
			                      err);
			if (rc != 0)
				return rc;
		}

		const uint32_t stem_groups = cfg.depthwise ? L : 1u;
		rc = load_snac_conv1d(raw, "decoder.model.layers.0", "decoder.model.0", L, L, 7u,
		                      1u, 1u, stem_groups, true, archive_is_mlx, hw.stem_conv0,
		                      err);
		if (rc != 0)
			return rc;
		rc = load_snac_conv1d(raw, "decoder.model.layers.1", "decoder.model.1", D, L, 1u,
		                      1u, 1u, 1u, true, archive_is_mlx, hw.stem_conv1, err);
		if (rc != 0)
			return rc;

		constexpr uint32_t kDilations[3] = {1u, 3u, 9u};
		for (uint32_t b = 0u; b < 4u; ++b) {
			SnacBlockHost &blk = hw.blocks[b];
			const uint32_t idx = 2u + b;
			const uint32_t c_in = D >> b;
			const uint32_t c_out = c_in >> 1u;
			const uint32_t stride = cfg.decoder_rates[b];
			blk.stride = stride;
			blk.in_channels = c_in;
			blk.out_channels = c_out;

			const std::string bm =
				"decoder.model.layers." + std::to_string(idx) + ".block.layers.";
			const std::string bp = "decoder.model." + std::to_string(idx) + ".block.";

			rc = load_vec_any(raw, {bm + "0.alpha", bp + "0.alpha"}, c_in,
			                  blk.snake_alpha, err, (bm + "0.alpha").c_str());
			if (rc != 0)
				return rc;
			rc = load_snac_conv_t1d(raw, bm + "1", bp + "1", c_in, c_out, 2u * stride,
			                        stride, archive_is_mlx, blk.conv_t, err);
			if (rc != 0)
				return rc;
			if (cfg.noise) {
				rc = load_snac_conv1d(raw, bm + "2.linear", bp + "2.linear", c_out,
				                      c_out, 1u, 1u, 1u, 1u, false, archive_is_mlx,
				                      blk.noise_linear, err);
				if (rc != 0)
					return rc;
			}
			const uint32_t res_base = cfg.noise ? 3u : 2u;
			for (uint32_t r = 0u; r < 3u; ++r) {
				const uint32_t r_idx = res_base + r;
				const std::string rm =
					bm + std::to_string(r_idx) + ".block.layers.";
				const std::string rp = bp + std::to_string(r_idx) + ".block.";
				SnacResUnitHost &ru = blk.res[r];
				ru.dilation = kDilations[r];
				rc = load_vec_any(raw, {rm + "0.alpha", rp + "0.alpha"}, c_out,
				                  ru.act1_alpha, err, (rm + "0.alpha").c_str());
				if (rc != 0)
					return rc;
				rc = load_snac_conv1d(raw, rm + "1", rp + "1", c_out, c_out, 7u, 1u,
				                      ru.dilation, cfg.depthwise ? c_out : 1u, true,
				                      archive_is_mlx, ru.conv1, err);
				if (rc != 0)
					return rc;
				rc = load_vec_any(raw, {rm + "2.alpha", rp + "2.alpha"}, c_out,
				                  ru.act2_alpha, err, (rm + "2.alpha").c_str());
				if (rc != 0)
					return rc;
				rc = load_snac_conv1d(raw, rm + "3", rp + "3", c_out, c_out, 1u, 1u,
				                      1u, 1u, true, archive_is_mlx, ru.conv2, err);
				if (rc != 0)
					return rc;
			}
		}

		const uint32_t c_final = D >> 4u;
		rc = load_vec_any(raw, {"decoder.model.layers.6.alpha", "decoder.model.6.alpha"},
		                  c_final, hw.head_alpha, err, "decoder.model.layers.6.alpha");
		if (rc != 0)
			return rc;
		return load_snac_conv1d(raw, "decoder.model.layers.7", "decoder.model.7", 1u,
		                        c_final, 7u, 1u, 1u, 1u, true, archive_is_mlx, hw.head_conv,
		                        err);
	}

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
			set_err(err, "HipSnacDecoderBackend: could not locate libamdhip64.dylib "
			             "(set CINDER_HIP_LIB)");
			return -ENODEV;
		}
		void *dl = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		if (!dl) {
			set_err(err,
			        std::string("HipSnacDecoderBackend: dlopen failed: ") + dlerror());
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
			set_err(err, "HipSnacDecoderBackend: HIP runtime missing required symbols");
			return -ENOSYS;
		}
		api_ = a;

		int count = 0;
		if (api_.hipInit(0u) != kHipSuccess ||
		    api_.hipGetDeviceCount(&count) != kHipSuccess || count < 1) {
			set_err(err, "HipSnacDecoderBackend: no HIP device available");
			return -ENODEV;
		}
		if (api_.hipSetDevice(0) != kHipSuccess) {
			set_err(err, "HipSnacDecoderBackend: hipSetDevice(0) failed");
			return -EIO;
		}
		char dev_name[128];
		std::memset(dev_name, 0, sizeof(dev_name));
		(void)api_.hipDeviceGetName(dev_name, static_cast<int>(sizeof(dev_name)), 0);
		if (api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking) != kHipSuccess ||
		    !stream_ ||
		    api_.hipEventCreateWithFlags(&event_, kHipEventDisableTiming) != kHipSuccess ||
		    !event_) {
			set_err(err, "HipSnacDecoderBackend: stream / event creation failed");
			return -EIO;
		}

		const std::string code = resolve_code_path();
		if (code.empty()) {
			set_err(err, "HipSnacDecoderBackend: could not locate r9700_ops.hsaco (set "
			             "CINDER_HSACO)");
			return -ENOENT;
		}
		std::vector<uint8_t> bytes;
		if (!read_binary_file(code, bytes)) {
			set_err(err,
			        "HipSnacDecoderBackend: failed reading code object '" + code + "'");
			return -ENOENT;
		}
		const bool is_elf = bytes.size() >= 64u && bytes[0] == 0x7Fu && bytes[1] == 'E' &&
		                    bytes[2] == 'L' && bytes[3] == 'F';
		const bool is_bundle =
			bytes.size() >= 64u &&
			std::memcmp(bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		if (!is_elf && !is_bundle) {
			set_err(err, "HipSnacDecoderBackend: invalid code-object header in '" +
			                     code + "'");
			return -EINVAL;
		}
		if (api_.hipModuleLoadData(&module_, bytes.data()) != kHipSuccess || !module_) {
			set_err(err,
			        "HipSnacDecoderBackend: module load failed for '" + code + "'");
			return -EINVAL;
		}

		struct Spec {
			const char *name;
			hipFunction_t Fns::*slot;
		};
		static const Spec kSpecs[] = {
			{"tts_extra_snac_vq_embed_f32", &Fns::vq_embed},
			{"tts_extra_conv1d_f32", &Fns::conv1d},
			{"tts_extra_conv_transpose1d_f32", &Fns::conv_t1d},
			{"tts_extra_repeat_add_f32", &Fns::repeat_add},
			{"tts_extra_snake1d_f32", &Fns::snake1d},
			{"tts_extra_snac_noise_add_f32", &Fns::noise_add},
			{"tts_extra_tanh_f32", &Fns::tanh},
		};
		for (const auto &spec : kSpecs) {
			hipFunction_t &fn = fn_.*(spec.slot);
			if (api_.hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess ||
			    !fn) {
				set_err(err, std::string("HipSnacDecoderBackend: code object "
				                         "missing kernel '") +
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

	void reset_scratch(ScratchBuf &b)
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
		cfg_ = SnacConfig{};
		ready_ = false;

		codebooks_.fill(DevVec{});
		out_proj_.fill(DevConv1dF32{});
		stem_conv0_ = DevConv1dF32{};
		stem_conv1_ = DevConv1dF32{};
		blocks_.fill(DevSnacBlock{});
		head_alpha_ = DevVec{};
		head_conv_ = DevConv1dF32{};

		reset_scratch(d_frames_);
		for (auto &e : d_emb_)
			reset_scratch(e);
		reset_scratch(d_proj_);
		reset_scratch(d_feat_a_);
		reset_scratch(d_feat_b_);
		reset_scratch(d_feat_c_);
		reset_scratch(d_noise_);
		reset_scratch(d_pcm_);
		host_noise_scratch_.clear();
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
		out = DevVec{};
		if (v.empty())
			return 0;
		if (v.size() > std::numeric_limits<uint32_t>::max()) {
			set_err(err,
			        std::string("HipSnacDecoderBackend: vector too large: ") + what);
			return -EINVAL;
		}
		out.p = alloc_dev(v.size() * sizeof(float));
		if (!out.p) {
			set_err(err, "HipSnacDecoderBackend: device allocation failed");
			return -ENOMEM;
		}
		out.n = static_cast<uint32_t>(v.size());
		const int rc = upload(out.p, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err,
			        std::string("HipSnacDecoderBackend: upload failed for ") + what);
		return rc;
	}

	int upload_conv1d(const TtsConv1dF32 &src, DevConv1dF32 &dst, std::string *err,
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

	int upload_conv_t1d(const TtsConvTranspose1dF32 &src, DevConvTranspose1dF32 &dst,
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

	int upload_weights(const SnacHostWeights &hw, std::string *err)
	{
		int rc = 0;
		for (uint32_t q = 0u; rc == 0 && q < 3u; ++q) {
			rc = upload_vec_f32(hw.codebooks[q], codebooks_[q], err, "snac.cb");
			if (rc == 0)
				rc = upload_conv1d(hw.out_proj[q], out_proj_[q], err,
				                   "snac.out_proj");
		}
		if (rc == 0)
			rc = upload_conv1d(hw.stem_conv0, stem_conv0_, err, "snac.stem0");
		if (rc == 0)
			rc = upload_conv1d(hw.stem_conv1, stem_conv1_, err, "snac.stem1");

		for (uint32_t b = 0u; rc == 0 && b < 4u; ++b) {
			const SnacBlockHost &sb = hw.blocks[b];
			DevSnacBlock &db = blocks_[b];
			db.stride = sb.stride;
			db.in_channels = sb.in_channels;
			db.out_channels = sb.out_channels;
			rc = upload_vec_f32(sb.snake_alpha, db.snake_alpha, err, "snac.blk.snake");
			if (rc == 0)
				rc = upload_conv_t1d(sb.conv_t, db.conv_t, err, "snac.blk.conv_t");
			if (rc == 0 && !sb.noise_linear.weight.empty())
				rc = upload_conv1d(sb.noise_linear, db.noise_linear, err,
				                   "snac.blk.noise");
			for (uint32_t r = 0u; rc == 0 && r < 3u; ++r) {
				const SnacResUnitHost &sr = sb.res[r];
				DevSnacResUnit &dr = db.res[r];
				dr.dilation = sr.dilation;
				rc = upload_vec_f32(sr.act1_alpha, dr.act1_alpha, err,
				                    "snac.ru.act1");
				if (rc == 0)
					rc = upload_conv1d(sr.conv1, dr.conv1, err,
					                   "snac.ru.conv1");
				if (rc == 0)
					rc = upload_vec_f32(sr.act2_alpha, dr.act2_alpha, err,
					                    "snac.ru.act2");
				if (rc == 0)
					rc = upload_conv1d(sr.conv2, dr.conv2, err,
					                   "snac.ru.conv2");
			}
		}
		if (rc == 0)
			rc = upload_vec_f32(hw.head_alpha, head_alpha_, err, "snac.head_alpha");
		if (rc == 0)
			rc = upload_conv1d(hw.head_conv, head_conv_, err, "snac.head_conv");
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

	int conv1d(const void *in, const DevConv1dF32 &c, void *out, uint32_t t_in, uint32_t pad,
	           uint32_t &t_out, bool add_residual = false)
	{
		const uint32_t k_eff = (c.ksize - 1u) * c.dilation + 1u;
		t_out = (t_in + 2u * pad - k_eff) / c.stride + 1u;
		const uint32_t res_u32 = add_residual ? 1u : 0u;
		return launch(fn_.conv1d, blocks_for(t_out), c.out_ch, 256u, in,
		              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p),
		              out, c.in_ch, c.out_ch, t_in, t_out, c.ksize, c.stride, pad,
		              c.dilation, c.groups, res_u32);
	}

	int conv_t1d(const void *in, const DevConvTranspose1dF32 &c, void *out, uint32_t t_in,
	             uint32_t pad, uint32_t &t_out)
	{
		t_out = (t_in - 1u) * c.stride - 2u * pad + c.ksize;
		return launch(fn_.conv_t1d, blocks_for(t_out), c.out_ch, 256u, in,
		              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p),
		              out, c.in_ch, c.out_ch, t_in, t_out, c.ksize, c.stride, pad, 1u);
	}

	int snake1d(const void *in, const DevVec &alpha, void *out, uint32_t C, uint32_t T)
	{
		return launch(fn_.snake1d, blocks_for(T), C, 256u, in,
		              static_cast<const void *>(alpha.p), out, C, T, 0u);
	}

	int decode_frames_impl(const int32_t *frames_7, uint32_t n_frames, uint32_t total_pcm,
	                       bool zero_noise, uint64_t noise_seed,
	                       std::vector<float> &out_pcm_24k, std::string *err)
	{
		const uint32_t L = cfg_.latent_dim();
		const uint32_t D = cfg_.decoder_dim;
		const uint32_t cb_dim = cfg_.codebook_dim;
		const uint32_t t_vq = n_frames * cfg_.vq_strides[0];

		size_t max_feat_elems = static_cast<size_t>(std::max(L, D)) * t_vq;
		size_t total_noise_elems = 0u;
		uint32_t noise_off[4] = {};
		uint32_t noise_len[4] = {};
		uint32_t t_sim = t_vq;
		for (uint32_t b = 0u; b < 4u; ++b) {
			t_sim *= cfg_.decoder_rates[b];
			const uint32_t c_out = blocks_[b].out_channels;
			max_feat_elems =
				std::max(max_feat_elems, static_cast<size_t>(c_out) * t_sim);
			noise_off[b] = static_cast<uint32_t>(total_noise_elems);
			noise_len[b] = t_sim;
			total_noise_elems += t_sim;
		}
		if (max_feat_elems > kMaxKernelElems) {
			set_err(err, "HipSnacDecoderBackend: feature buffer overflow");
			return -EINVAL;
		}

		int rc = reserve(d_frames_, static_cast<size_t>(n_frames) * 7u * sizeof(int32_t));
		if (rc == 0)
			rc = reserve(d_emb_[0],
			             static_cast<size_t>(cb_dim) * n_frames * sizeof(float));
		if (rc == 0)
			rc = reserve(d_emb_[1],
			             static_cast<size_t>(cb_dim) * n_frames * 2u * sizeof(float));
		if (rc == 0)
			rc = reserve(d_emb_[2],
			             static_cast<size_t>(cb_dim) * n_frames * 4u * sizeof(float));
		if (rc == 0)
			rc = reserve(d_proj_, static_cast<size_t>(L) * t_vq * sizeof(float));
		if (rc == 0)
			rc = reserve(d_feat_a_, max_feat_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_feat_b_, max_feat_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_feat_c_, max_feat_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_pcm_, static_cast<size_t>(total_pcm) * sizeof(float));
		if (rc == 0 && cfg_.noise && !zero_noise)
			rc = reserve(d_noise_, total_noise_elems * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipSnacDecoderBackend: scratch allocation failed");
			return rc;
		}

		if (api_.hipMemcpyAsync(d_frames_.p, frames_7,
		                        static_cast<size_t>(n_frames) * 7u * sizeof(int32_t),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess) {
			set_err(err, "HipSnacDecoderBackend: frame upload failed");
			return -EIO;
		}

		if (cfg_.noise && !zero_noise) {
			host_noise_scratch_.resize(total_noise_elems);
			std::seed_seq seq{0x534e4143u, static_cast<uint32_t>(noise_seed),
			                  static_cast<uint32_t>(noise_seed >> 32u)};
			std::mt19937 rng(seq);
			std::normal_distribution<float> norm_dist(0.0f, 1.0f);
			for (size_t i = 0u; i < total_noise_elems; ++i)
				host_noise_scratch_[i] = norm_dist(rng);
			if (api_.hipMemcpyAsync(d_noise_.p, host_noise_scratch_.data(),
			                        total_noise_elems * sizeof(float),
			                        kHipMemcpyHostToDevice, stream_) != kHipSuccess) {
				set_err(err, "HipSnacDecoderBackend: noise upload failed");
				return -EIO;
			}
		}

		rc = launch(fn_.vq_embed, blocks_for(static_cast<uint64_t>(n_frames) * 4u * cb_dim),
		            1u, 256u, static_cast<const void *>(d_frames_.p),
		            static_cast<const void *>(codebooks_[0].p),
		            static_cast<const void *>(codebooks_[1].p),
		            static_cast<const void *>(codebooks_[2].p), d_emb_[0].p, d_emb_[1].p,
		            d_emb_[2].p, n_frames, cb_dim);

		ScratchBuf *cur = &d_feat_a_;
		ScratchBuf *tmp1 = &d_feat_b_;
		ScratchBuf *tmp2 = &d_feat_c_;

		for (uint32_t q = 0u; rc == 0 && q < 3u; ++q) {
			const uint32_t t_q = n_frames << q;
			uint32_t t_proj = 0u;
			rc = conv1d(d_emb_[q].p, out_proj_[q], d_proj_.p, t_q, 0u, t_proj);
			if (rc == 0) {
				rc = launch(fn_.repeat_add, blocks_for(t_vq), L, 256u, cur->p,
				            static_cast<const void *>(d_proj_.p), L, t_proj,
				            cfg_.vq_strides[q], (q == 0u) ? 1u : 0u);
			}
		}

		uint32_t t_cur = t_vq;
		uint32_t t_next = 0u;
		if (rc == 0) {
			rc = conv1d(cur->p, stem_conv0_, tmp1->p, t_cur, 3u, t_next);
			std::swap(cur, tmp1);
			t_cur = t_next;
		}
		if (rc == 0) {
			rc = conv1d(cur->p, stem_conv1_, tmp1->p, t_cur, 0u, t_next);
			std::swap(cur, tmp1);
			t_cur = t_next;
		}

		for (uint32_t b = 0u; rc == 0 && b < 4u; ++b) {
			const DevSnacBlock &blk = blocks_[b];
			rc = snake1d(cur->p, blk.snake_alpha, tmp1->p, blk.in_channels, t_cur);
			if (rc == 0) {
				rc = conv_t1d(tmp1->p, blk.conv_t, tmp2->p, t_cur, blk.stride / 2u,
				              t_next);
				std::swap(cur, tmp2);
				t_cur = t_next;
			}
			if (rc == 0 && cfg_.noise && !zero_noise) {
				uint32_t t_ns = 0u;
				rc = conv1d(cur->p, blk.noise_linear, tmp1->p, t_cur, 0u, t_ns);
				if (rc == 0) {
					const void *eps_ptr =
						static_cast<const uint8_t *>(d_noise_.p) +
						static_cast<size_t>(noise_off[b]) * sizeof(float);
					rc = launch(fn_.noise_add, blocks_for(noise_len[b]),
					            blk.out_channels, 256u, cur->p,
					            static_cast<const void *>(tmp1->p), eps_ptr,
					            blk.out_channels, t_cur);
				}
			}
			for (uint32_t r = 0u; rc == 0 && r < 3u; ++r) {
				const DevSnacResUnit &ru = blk.res[r];
				rc = snake1d(cur->p, ru.act1_alpha, tmp1->p, blk.out_channels,
				             t_cur);
				if (rc == 0)
					rc = conv1d(tmp1->p, ru.conv1, tmp2->p, t_cur,
					            3u * ru.dilation, t_next);
				if (rc == 0)
					rc = snake1d(tmp2->p, ru.act2_alpha, tmp1->p,
					             blk.out_channels, t_next);
				if (rc == 0)
					rc = conv1d(tmp1->p, ru.conv2, cur->p, t_next, 0u, t_next,
					            true);
			}
		}

		if (rc == 0)
			rc = snake1d(cur->p, head_alpha_, tmp1->p, cfg_.decoder_dim >> 4u, t_cur);
		if (rc == 0)
			rc = conv1d(tmp1->p, head_conv_, d_pcm_.p, t_cur, 3u, t_next);
		if (rc == 0) {
			rc = launch(fn_.tanh, blocks_for(t_next), 1u, 256u,
			            static_cast<const void *>(d_pcm_.p), d_pcm_.p,
			            static_cast<uint64_t>(t_next));
		}
		if (rc != 0) {
			set_err(err, "HipSnacDecoderBackend: kernel launch failed");
			return rc;
		}

		out_pcm_24k.resize(t_next);
		if (api_.hipMemcpyAsync(out_pcm_24k.data(), d_pcm_.p,
		                        static_cast<size_t>(t_next) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipSnacDecoderBackend: PCM D2H copy failed");
			return -EIO;
		}
		return 0;
	}

	Api api_;
	hipModule_t module_ = nullptr;
	hipStream_t stream_ = nullptr;
	hipEvent_t event_ = nullptr;
	Fns fn_;

	SnacConfig cfg_;
	bool ready_ = false;
	std::vector<Alloc> allocs_;

	std::array<DevVec, 3> codebooks_;
	std::array<DevConv1dF32, 3> out_proj_;
	DevConv1dF32 stem_conv0_;
	DevConv1dF32 stem_conv1_;
	std::array<DevSnacBlock, 4> blocks_;
	DevVec head_alpha_;
	DevConv1dF32 head_conv_;

	ScratchBuf d_frames_;
	std::array<ScratchBuf, 3> d_emb_;
	ScratchBuf d_proj_;
	ScratchBuf d_feat_a_;
	ScratchBuf d_feat_b_;
	ScratchBuf d_feat_c_;
	ScratchBuf d_noise_;
	ScratchBuf d_pcm_;
	std::vector<float> host_noise_scratch_;
};

} /* namespace */

std::unique_ptr<SnacDecoderBackend> create_hip_snac_decoder_backend()
{
	return std::make_unique<HipSnacDecoderBackend>();
}

} /* namespace cinder */
