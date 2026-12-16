/*
 * Cinder: engine/snac_decoder_metal.mm
 *
 * MetalSnacDecoderBackend: Apple Silicon Metal 4 / MSL SNAC 24 kHz neural
 * audio codec decoder (RVQ 3-level [4, 2, 1] -> WNConv1d stem -> 4x [Snake1d +
 * WNConvTranspose1d + NoiseBlock + 3x dilated depthwise ResidualUnit] -> Snake1d
 * + WNConv1d + Tanh). Supports MLX and PyTorch safetensors layouts in FP32.
 *
 * Compiled with -ObjC++ -fno-objc-arc: every alloc / new* / retain has a
 * matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <macrdna/metal.h>

#include "artifact_paths.h"
#include "ggml_dequant.h"
#include "hf_config.h"
#include "json.h"
#include "metal_ops_embedded.inc"
#include "safetensors_hf.h"
#include "snac_decoder_backend.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace cinder
{
namespace
{

struct SnacRvqLookupParams {
	uint32_t n_codes;
	uint32_t cb_dim;
	uint32_t cb_size;
	uint32_t pad0;
};

struct SnacRepeatAddParams {
	uint32_t channels;
	uint32_t src_len;
	uint32_t dst_len;
	uint32_t repeat;
	uint32_t zero_dst;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct SnacConv1dParams {
	uint32_t in_len;
	uint32_t out_len;
	uint32_t out_channels;
	uint32_t in_per_group;
	uint32_t kernel_size;
	uint32_t stride;
	uint32_t dilation;
	uint32_t groups;
	uint32_t pad;
	uint32_t has_bias;
	uint32_t pad0;
	uint32_t pad1;
};

struct SnacConvTranspose1dParams {
	uint32_t in_len;
	uint32_t out_len;
	uint32_t in_channels;
	uint32_t out_channels_pg;
	uint32_t kernel_size;
	uint32_t stride;
	uint32_t pad;
	uint32_t groups;
	uint32_t has_bias;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct SnacSnake1dParams {
	uint32_t channels;
	uint32_t len;
	float eps;
	uint32_t pad0;
};

struct SnacNoiseParams {
	uint32_t channels;
	uint32_t len;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsElemParams {
	uint32_t count;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

static_assert(sizeof(SnacRvqLookupParams) % 16u == 0u);
static_assert(sizeof(SnacRepeatAddParams) % 16u == 0u);
static_assert(sizeof(SnacConv1dParams) % 16u == 0u);
static_assert(sizeof(SnacConvTranspose1dParams) % 16u == 0u);
static_assert(sizeof(SnacSnake1dParams) % 16u == 0u);
static_assert(sizeof(SnacNoiseParams) % 16u == 0u);
static_assert(sizeof(TtsElemParams) % 16u == 0u);

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline void release_buf(id<MTLBuffer> &b)
{
	if (b != nil) {
		[b release];
		b = nil;
	}
}

inline void release_pso(id<MTLComputePipelineState> &p)
{
	if (p != nil) {
		[p release];
		p = nil;
	}
}

bool is_dir_path(const std::string &p)
{
	struct stat st = {};
	return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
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

struct HostConv1d {
	uint32_t out_channels = 0u;
	uint32_t in_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
	std::vector<float> weight;
	std::vector<float> bias;
};

struct HostConvT1d {
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	std::vector<float> weight;
	std::vector<float> bias;
};

int load_snac_conv1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                     const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t out_c,
                     uint32_t in_c, uint32_t k, uint32_t stride, uint32_t dilation, uint32_t groups,
                     bool has_bias, bool archive_is_mlx, HostConv1d &dst, std::string *err)
{
	dst = HostConv1d{};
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
	if (has_bias)
		return load_vec_any(raw, {pfx_mlx + ".bias", pfx_pt + ".bias"}, out_c, dst.bias,
		                    err, pfx_mlx.c_str());
	return 0;
}

int load_snac_conv_t1d(const std::unordered_map<std::string, SafetensorsRawTensor> &raw,
                       const std::string &pfx_mlx, const std::string &pfx_pt, uint32_t in_c,
                       uint32_t out_c, uint32_t k, uint32_t stride, bool archive_is_mlx,
                       HostConvT1d &dst, std::string *err)
{
	dst = HostConvT1d{};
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

struct DevConv1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t out_channels = 0u;
	uint32_t in_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
	uint32_t dilation = 1u;
	uint32_t groups = 1u;
};

struct DevConvT1d {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
	uint32_t kernel_size = 0u;
	uint32_t stride = 1u;
};

struct DevResUnit {
	id<MTLBuffer> act1_alpha = nil;
	DevConv1d conv1;
	id<MTLBuffer> act2_alpha = nil;
	DevConv1d conv2;
	uint32_t dilation = 1u;
};

struct DevBlock {
	id<MTLBuffer> snake_alpha = nil;
	DevConvT1d conv_t;
	DevConv1d noise_linear;
	DevResUnit res[3];
	uint32_t stride = 1u;
	uint32_t in_channels = 0u;
	uint32_t out_channels = 0u;
};

struct SnacPsos {
	id<MTLComputePipelineState> rvq_lookup = nil;
	id<MTLComputePipelineState> repeat_add = nil;
	id<MTLComputePipelineState> conv1d = nil;
	id<MTLComputePipelineState> conv_t1d = nil;
	id<MTLComputePipelineState> snake1d = nil;
	id<MTLComputePipelineState> noise_block = nil;
	id<MTLComputePipelineState> res_add = nil;
	id<MTLComputePipelineState> tanh_act = nil;
};

class Cmd
{
public:
	explicit Cmd(id<MTLCommandQueue> q) : queue_(q) {}
	~Cmd()
	{
		if (enc_ != nil)
			[enc_ endEncoding];
		enc_ = nil;
		if (!cbs_.empty())
			[cbs_.back() waitUntilCompleted];
	}

	id<MTLComputeCommandEncoder> begin()
	{
		if (enc_ != nil)
			return enc_;
		id<MTLCommandBuffer> cb = [queue_ commandBuffer];
		if (cb == nil)
			return nil;
		enc_ = [cb computeCommandEncoder];
		if (enc_ == nil)
			return nil;
		cur_ = cb;
		return enc_;
	}

	void flush()
	{
		if (enc_ == nil)
			return;
		[enc_ endEncoding];
		enc_ = nil;
		[cur_ commit];
		cbs_.push_back(cur_);
		cur_ = nil;
	}

	int finish()
	{
		flush();
		int rc = 0;
		for (id<MTLCommandBuffer> cb : cbs_) {
			[cb waitUntilCompleted];
			if ([cb status] != MTLCommandBufferStatusCompleted) {
				NSError *e = [cb error];
				std::fprintf(stderr,
				             "MetalSnacDecoderBackend: command buffer failed "
				             "(status=%lu): %s\n",
				             static_cast<unsigned long>([cb status]),
				             e != nil ? [[e localizedDescription] UTF8String]
				                      : "unknown error");
				rc = -EIO;
			}
		}
		cbs_.clear();
		return rc;
	}

private:
	id<MTLCommandQueue> queue_ = nil;
	id<MTLCommandBuffer> cur_ = nil;
	id<MTLComputeCommandEncoder> enc_ = nil;
	std::vector<id<MTLCommandBuffer>> cbs_;
};

bool checked_buf_bytes(uint64_t elems, size_t elem_sz, NSUInteger max_buf_len, size_t &out_bytes)
{
	if (elems > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max() - 255u))
		return false;
	uint64_t bytes = 0u;
	if (__builtin_mul_overflow(elems, static_cast<uint64_t>(elem_sz), &bytes))
		return false;
	if (bytes > static_cast<uint64_t>(max_buf_len) ||
	    bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		return false;
	}
	out_bytes = static_cast<size_t>(bytes);
	return true;
}

void release_conv1d(DevConv1d &c)
{
	release_buf(c.w);
	release_buf(c.b);
}

void release_conv_t1d(DevConvT1d &c)
{
	release_buf(c.w);
	release_buf(c.b);
}

class MetalSnacDecoderBackend final : public SnacDecoderBackend
{
public:
	MetalSnacDecoderBackend() = default;

	~MetalSnacDecoderBackend() override
	{
		unload();
		shutdown();
	}

	MetalSnacDecoderBackend(const MetalSnacDecoderBackend &) = delete;
	MetalSnacDecoderBackend &operator=(const MetalSnacDecoderBackend &) = delete;

	int init_device()
	{
		if (mctx_ != nullptr)
			return 0;
		int rc = macrdna_metal_ctx_create(&mctx_);
		if (rc != 0 || mctx_ == nullptr)
			return rc != 0 ? rc : -ENODEV;
		void *raw_dev = macrdna_metal_ctx_mtl_device(mctx_);
		void *raw_queue = macrdna_metal_ctx_mtl_queue(mctx_);
		if (raw_dev == nullptr || raw_queue == nullptr) {
			shutdown();
			return -ENODEV;
		}

		@autoreleasepool {
			device_ = [static_cast<id<MTLDevice>>(raw_dev) retain];
			queue_ = [static_cast<id<MTLCommandQueue>>(raw_queue) retain];
			dummy_ = [device_ newBufferWithLength:64u
						      options:MTLResourceStorageModeShared];
			if (dummy_ == nil) {
				rc = -ENOMEM;
			} else {
				std::memset([dummy_ contents], 0, 64u);
				rc = load_library();
				if (rc == 0)
					rc = build_pipelines();
			}
		}
		if (rc != 0)
			shutdown();
		return rc;
	}

	const char *name() const override
	{
		return "metal";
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
		unload();
		cfg_ = SnacConfig{};

		const int drc = init_device();
		if (drc != 0) {
			set_err(err, "failed to initialize Metal device for SNAC 24 kHz");
			return drc;
		}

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
			u32("sampling_rate", cfg_.sampling_rate);
			u32("encoder_dim", cfg_.encoder_dim);
			u32("decoder_dim", cfg_.decoder_dim);
			u32("codebook_size", cfg_.codebook_size);
			u32("codebook_dim", cfg_.codebook_dim);
			u32("latent_dim", cfg_.latent_dim_override);
			if (const JsonValue *nv = cj.find("noise"); nv && nv->is_bool())
				cfg_.noise = nv->as_bool();
			if (const JsonValue *dv = cj.find("depthwise"); dv && dv->is_bool())
				cfg_.depthwise = dv->as_bool();
			if (const JsonValue *dr = cj.find("decoder_rates");
			    dr && dr->is_array() && dr->as_array().size() == 4u) {
				for (size_t i = 0u; i < 4u; ++i) {
					if (dr->as_array()[i].is_number() &&
					    dr->as_array()[i].as_int(0) > 0) {
						cfg_.decoder_rates[i] = static_cast<uint32_t>(
							dr->as_array()[i].as_int(0));
					}
				}
			}
			if (const JsonValue *vq = cj.find("vq_strides");
			    vq && vq->is_array() && vq->as_array().size() == 3u) {
				for (size_t i = 0u; i < 3u; ++i) {
					if (vq->as_array()[i].is_number() &&
					    vq->as_array()[i].as_int(0) > 0) {
						cfg_.vq_strides[i] = static_cast<uint32_t>(
							vq->as_array()[i].as_int(0));
					}
				}
			}
		}

		if (!cfg_.valid()) {
			set_err(err, "invalid SNAC 24 kHz configuration");
			return -EINVAL;
		}

		SafetensorsHfArchive archive;
		int rc = archive.open_weights_only(model_path, err);
		if (rc != 0)
			return rc;
		const auto &raw = archive.raw_tensors();

		const uint32_t L = cfg_.latent_dim();
		const uint32_t D = cfg_.decoder_dim;
		const uint32_t cb_size = cfg_.codebook_size;
		const uint32_t cb_dim = cfg_.codebook_dim;

		bool archive_is_mlx = (raw.find("decoder.model.layers.0.weight_v") != raw.end() ||
		                       raw.find("decoder.model.layers.0.weight") != raw.end());
		if (const SafetensorsRawTensor *stem0 = find_tensor_any(
			    raw, {"decoder.model.layers.0.weight_v", "decoder.model.0.weight_v",
		                  "decoder.model.layers.0.parametrizations.weight.original1",
		                  "decoder.model.0.parametrizations.weight.original1",
		                  "decoder.model.layers.0.weight", "decoder.model.0.weight"});
		    stem0 && stem0->shape.size() == 3u) {
			if (stem0->shape[1] == 7u && stem0->shape[2] == 1u)
				archive_is_mlx = true;
			else if (stem0->shape[1] == 1u && stem0->shape[2] == 7u)
				archive_is_mlx = false;
		}

		std::array<std::vector<float>, 3> host_cb;
		std::array<HostConv1d, 3> host_proj;
		for (uint32_t q = 0u; q < 3u; ++q) {
			const std::string qp = "quantizer.quantizers." + std::to_string(q);
			rc = load_vec_any(raw, {qp + ".codebook.weight"},
			                  static_cast<size_t>(cb_size) * cb_dim, host_cb[q], err,
			                  (qp + ".codebook.weight").c_str());
			if (rc != 0)
				return rc;
			rc = load_snac_conv1d(raw, qp + ".out_proj", qp + ".out_proj", L, cb_dim,
			                      1u, 1u, 1u, 1u, true, archive_is_mlx, host_proj[q],
			                      err);
			if (rc != 0)
				return rc;
		}

		HostConv1d host_stem0;
		HostConv1d host_stem1;
		const uint32_t stem_groups = cfg_.depthwise ? L : 1u;
		rc = load_snac_conv1d(raw, "decoder.model.layers.0", "decoder.model.0", L, L, 7u,
		                      1u, 1u, stem_groups, true, archive_is_mlx, host_stem0, err);
		if (rc != 0)
			return rc;
		rc = load_snac_conv1d(raw, "decoder.model.layers.1", "decoder.model.1", D, L, 1u,
		                      1u, 1u, 1u, true, archive_is_mlx, host_stem1, err);
		if (rc != 0)
			return rc;

		struct HostResUnit {
			std::vector<float> act1_alpha;
			HostConv1d conv1;
			std::vector<float> act2_alpha;
			HostConv1d conv2;
			uint32_t dilation = 1u;
		};
		struct HostBlock {
			std::vector<float> snake_alpha;
			HostConvT1d conv_t;
			HostConv1d noise_linear;
			HostResUnit res[3];
			uint32_t stride = 1u;
			uint32_t in_channels = 0u;
			uint32_t out_channels = 0u;
		};

		std::array<HostBlock, 4> host_blocks;
		constexpr uint32_t kDilations[3] = {1u, 3u, 9u};
		for (uint32_t b = 0u; b < 4u; ++b) {
			HostBlock &blk = host_blocks[b];
			const uint32_t idx = 2u + b;
			const uint32_t c_in = D >> b;
			const uint32_t c_out = c_in >> 1u;
			const uint32_t stride = cfg_.decoder_rates[b];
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
			if (cfg_.noise) {
				rc = load_snac_conv1d(raw, bm + "2.linear", bp + "2.linear", c_out,
				                      c_out, 1u, 1u, 1u, 1u, false, archive_is_mlx,
				                      blk.noise_linear, err);
				if (rc != 0)
					return rc;
			}
			const uint32_t res_base = cfg_.noise ? 3u : 2u;
			for (uint32_t r = 0u; r < 3u; ++r) {
				const uint32_t r_idx = res_base + r;
				const std::string rm =
					bm + std::to_string(r_idx) + ".block.layers.";
				const std::string rp = bp + std::to_string(r_idx) + ".block.";
				HostResUnit &ru = blk.res[r];
				ru.dilation = kDilations[r];
				rc = load_vec_any(raw, {rm + "0.alpha", rp + "0.alpha"}, c_out,
				                  ru.act1_alpha, err, (rm + "0.alpha").c_str());
				if (rc != 0)
					return rc;
				rc = load_snac_conv1d(raw, rm + "1", rp + "1", c_out, c_out, 7u, 1u,
				                      ru.dilation, cfg_.depthwise ? c_out : 1u,
				                      true, archive_is_mlx, ru.conv1, err);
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
		std::vector<float> host_head_alpha;
		HostConv1d host_head_conv;
		rc = load_vec_any(raw, {"decoder.model.layers.6.alpha", "decoder.model.6.alpha"},
		                  c_final, host_head_alpha, err, "decoder.model.layers.6.alpha");
		if (rc != 0)
			return rc;
		rc = load_snac_conv1d(raw, "decoder.model.layers.7", "decoder.model.7", 1u, c_final,
		                      7u, 1u, 1u, 1u, true, archive_is_mlx, host_head_conv, err);
		if (rc != 0)
			return rc;

		@autoreleasepool {
			for (uint32_t q = 0u; q < 3u; ++q) {
				if (rc == 0)
					rc = upload_f32(host_cb[q], codebooks_[q]);
				if (rc == 0)
					rc = upload_conv1d(host_proj[q], out_proj_[q]);
			}
			if (rc == 0)
				rc = upload_conv1d(host_stem0, stem_conv0_);
			if (rc == 0)
				rc = upload_conv1d(host_stem1, stem_conv1_);
			for (uint32_t b = 0u; rc == 0 && b < 4u; ++b) {
				const HostBlock &hb = host_blocks[b];
				DevBlock &db = blocks_[b];
				db.stride = hb.stride;
				db.in_channels = hb.in_channels;
				db.out_channels = hb.out_channels;
				rc = upload_f32(hb.snake_alpha, db.snake_alpha);
				if (rc == 0)
					rc = upload_conv_t1d(hb.conv_t, db.conv_t);
				if (rc == 0 && cfg_.noise)
					rc = upload_conv1d(hb.noise_linear, db.noise_linear);
				for (uint32_t r = 0u; rc == 0 && r < 3u; ++r) {
					db.res[r].dilation = hb.res[r].dilation;
					rc = upload_f32(hb.res[r].act1_alpha, db.res[r].act1_alpha);
					if (rc == 0)
						rc = upload_conv1d(hb.res[r].conv1,
						                   db.res[r].conv1);
					if (rc == 0)
						rc = upload_f32(hb.res[r].act2_alpha,
						                db.res[r].act2_alpha);
					if (rc == 0)
						rc = upload_conv1d(hb.res[r].conv2,
						                   db.res[r].conv2);
				}
			}
			if (rc == 0)
				rc = upload_f32(host_head_alpha, head_alpha_);
			if (rc == 0)
				rc = upload_conv1d(host_head_conv, head_conv_);
		}
		if (rc != 0) {
			unload();
			set_err(err, "failed to upload SNAC 24 kHz weights to Metal");
			return rc;
		}
		ready_ = true;
		return 0;
	}

	int decode_frames(const int32_t *frames_7, uint32_t n_frames,
	                  std::vector<float> &out_pcm_24k, bool zero_noise, uint64_t noise_seed,
	                  std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "MetalSnacDecoderBackend is not initialized");
			return -EINVAL;
		}
		if (!frames_7 || n_frames == 0u) {
			set_err(err, "SNAC decode requires non-null frames and n_frames > 0");
			return -EINVAL;
		}
		const uint32_t cb_size = cfg_.codebook_size;
		for (uint32_t i = 0u; i < n_frames * 7u; ++i) {
			if (frames_7[i] < 0 || static_cast<uint32_t>(frames_7[i]) >= cb_size) {
				set_err(err, "SNAC code index out of range: " +
				                     std::to_string(frames_7[i]));
				return -EINVAL;
			}
		}

		@autoreleasepool {
			int rc = ensure_scratch(n_frames);
			if (rc != 0) {
				set_err(err, "failed to allocate Metal SNAC scratch buffers");
				return rc;
			}

			/* Unpack 7-token Orpheus slot order -> SNAC 3 levels [1, 2, 4]. */
			int32_t *c0 = static_cast<int32_t *>([buf_codes_ contents]);
			int32_t *c1 = c0 + n_frames;
			int32_t *c2 = c1 + n_frames * 2u;
			for (uint32_t f = 0u; f < n_frames; ++f) {
				const int32_t *fr = frames_7 + static_cast<size_t>(f) * 7u;
				c0[f] = fr[0];
				c1[f * 2u + 0u] = fr[1];
				c1[f * 2u + 1u] = fr[4];
				c2[f * 4u + 0u] = fr[2];
				c2[f * 4u + 1u] = fr[3];
				c2[f * 4u + 2u] = fr[5];
				c2[f * 4u + 3u] = fr[6];
			}

			const uint32_t t_vq = n_frames * cfg_.vq_strides[0];
			const uint32_t L = cfg_.latent_dim();
			const uint32_t cb_dim = cfg_.codebook_dim;

			/* Pre-generate noise vectors for all 4 blocks if non-deterministic. */
			std::array<size_t, 4> eps_byte_offs{};
			if (cfg_.noise && !zero_noise) {
				std::seed_seq seq{0x534e4143u, static_cast<uint32_t>(noise_seed),
				                  static_cast<uint32_t>(noise_seed >> 32u)};
				std::mt19937 rng(seq);
				std::normal_distribution<float> norm_dist(0.0f, 1.0f);
				float *eps_ptr = static_cast<float *>([buf_eps_ contents]);
				size_t elem_off = 0u;
				uint32_t t_sim = t_vq;
				for (uint32_t b = 0u; b < 4u; ++b) {
					t_sim *= blocks_[b].stride;
					eps_byte_offs[b] = elem_off * sizeof(float);
					for (uint32_t t = 0u; t < t_sim; ++t)
						eps_ptr[elem_off + t] = norm_dist(rng);
					elem_off += t_sim;
				}
			}

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil) {
				set_err(err, "failed to create Metal command encoder for SNAC");
				return -EIO;
			}

			const size_t code_byte_offs[3] = {
				0u,
				static_cast<size_t>(n_frames) * sizeof(int32_t),
				static_cast<size_t>(n_frames) * 3u * sizeof(int32_t),
			};
			const uint32_t level_len[3] = {
				n_frames,
				n_frames * 2u,
				n_frames * 4u,
			};

			for (uint32_t q = 0u; q < 3u; ++q) {
				dispatch_rvq_lookup(enc, buf_codes_, code_byte_offs[q],
				                    codebooks_[q], buf_a_, level_len[q], cb_dim,
				                    cb_size);
				dispatch_conv1d(enc, buf_a_, out_proj_[q], buf_b_, level_len[q],
				                level_len[q], 0u);
				dispatch_repeat_add(enc, buf_b_, buf_x_, L, level_len[q], t_vq,
				                    cfg_.vq_strides[q], q == 0u);
			}

			uint32_t t_cur = t_vq;
			dispatch_conv1d(enc, buf_x_, stem_conv0_, buf_a_, t_cur, t_cur, 3u);
			dispatch_conv1d(enc, buf_a_, stem_conv1_, buf_x_, t_cur, t_cur, 0u);

			for (uint32_t b = 0u; b < 4u; ++b) {
				if (b > 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil) {
						set_err(err, "failed to create Metal command "
						             "encoder for SNAC block");
						return -EIO;
					}
				}
				const DevBlock &blk = blocks_[b];
				const uint32_t t_next = t_cur * blk.stride;

				dispatch_snake1d(enc, buf_x_, blk.snake_alpha, buf_a_,
				                 blk.in_channels, t_cur);
				dispatch_conv_t1d(enc, buf_a_, blk.conv_t, buf_x_, t_cur, t_next,
				                  blk.stride / 2u);
				t_cur = t_next;

				if (cfg_.noise && !zero_noise) {
					dispatch_conv1d(enc, buf_x_, blk.noise_linear, buf_a_,
					                t_cur, t_cur, 0u);
					dispatch_noise_block(enc, buf_a_, buf_eps_,
					                     eps_byte_offs[b], buf_x_,
					                     blk.out_channels, t_cur);
				}

				for (uint32_t r = 0u; r < 3u; ++r) {
					const DevResUnit &ru = blk.res[r];
					dispatch_snake1d(enc, buf_x_, ru.act1_alpha, buf_a_,
					                 blk.out_channels, t_cur);
					dispatch_conv1d(enc, buf_a_, ru.conv1, buf_b_, t_cur, t_cur,
					                3u * ru.dilation);
					dispatch_snake1d(enc, buf_b_, ru.act2_alpha, buf_a_,
					                 blk.out_channels, t_cur);
					dispatch_conv1d(enc, buf_a_, ru.conv2, buf_b_, t_cur, t_cur,
					                0u);
					dispatch_res_add(enc, buf_b_, buf_x_,
					                 blk.out_channels * t_cur);
				}
			}

			const uint32_t c_final = cfg_.decoder_dim >> 4u;
			dispatch_snake1d(enc, buf_x_, head_alpha_, buf_a_, c_final, t_cur);
			dispatch_conv1d(enc, buf_a_, head_conv_, buf_b_, t_cur, t_cur, 3u);
			dispatch_tanh(enc, buf_b_, buf_pcm_, t_cur);

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal SNAC 24 kHz decoder command buffer failed");
				return rc;
			}

			out_pcm_24k.resize(t_cur);
			std::memcpy(out_pcm_24k.data(), [buf_pcm_ contents],
			            static_cast<size_t>(t_cur) * sizeof(float));
			return 0;
		}
	}

private:
	int load_metallib_file(const std::string &path)
	{
		NSString *ns_path = [NSString stringWithUTF8String:path.c_str()];
		if (ns_path == nil)
			return -EINVAL;
		NSURL *url = [NSURL fileURLWithPath:ns_path];
		if (url == nil)
			return -EINVAL;
		NSError *nserr = nil;
		library_ = [device_ newLibraryWithURL:url error:&nserr];
		return library_ == nil ? -EINVAL : 0;
	}

	int load_library()
	{
		for (const auto &p :
		     engine::metallib_candidates(engine::executable_dir(), "metal_ops.metallib")) {
			if (::access(p.c_str(), R_OK) == 0 && load_metallib_file(p) == 0)
				return 0;
		}
		NSString *src = [NSString stringWithUTF8String:reinterpret_cast<const char *>(
								       kEmbeddedMetalOpsSource)];
		if (src == nil)
			return -EINVAL;
		NSError *nserr = nil;
		MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
		opts.languageVersion = MTLLanguageVersion3_1;
		library_ = [device_ newLibraryWithSource:src options:opts error:&nserr];
		[opts release];
		if (library_ == nil) {
			std::fprintf(stderr,
			             "MetalSnacDecoderBackend: compiling embedded kernels failed: "
			             "%s\n",
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
			return -EINVAL;
		}
		return 0;
	}

	id<MTLComputePipelineState> make_pso(const char *name)
	{
		NSString *ns_name = [NSString stringWithUTF8String:name];
		id<MTLFunction> fn = [library_ newFunctionWithName:ns_name];
		if (fn == nil) {
			std::fprintf(stderr, "MetalSnacDecoderBackend: kernel '%s' not found\n",
			             name);
			return nil;
		}
		NSError *nserr = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&nserr];
		[fn release];
		if (pso == nil) {
			std::fprintf(stderr, "MetalSnacDecoderBackend: PSO '%s' failed: %s\n", name,
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
		}
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char *name;
			id<MTLComputePipelineState> SnacPsos::*slot;
		};
		const Spec specs[] = {
			{"snac_rvq_lookup_f32", &SnacPsos::rvq_lookup},
			{"snac_repeat_add_f32", &SnacPsos::repeat_add},
			{"snac_conv1d_f32", &SnacPsos::conv1d},
			{"snac_conv_transpose1d_f32", &SnacPsos::conv_t1d},
			{"snac_snake1d_f32", &SnacPsos::snake1d},
			{"snac_noise_block_f32", &SnacPsos::noise_block},
			{"tts_res_add_f32", &SnacPsos::res_add},
			{"snac_tanh_f32", &SnacPsos::tanh_act},
		};
		for (const Spec &s : specs) {
			psos_.*(s.slot) = make_pso(s.name);
			if (psos_.*(s.slot) == nil)
				return -EINVAL;
		}
		return 0;
	}

	id<MTLBuffer> new_shared(size_t bytes)
	{
		return [device_
			newBufferWithLength:static_cast<NSUInteger>(std::max<size_t>(bytes, 16u))
				    options:MTLResourceStorageModeShared];
	}

	int upload_f32(const std::vector<float> &v, id<MTLBuffer> &out)
	{
		if (v.empty())
			return 0;
		out = [device_ newBufferWithBytes:v.data()
					   length:static_cast<NSUInteger>(v.size() * sizeof(float))
					  options:MTLResourceStorageModeShared];
		return out == nil ? -ENOMEM : 0;
	}

	int upload_conv1d(const HostConv1d &src, DevConv1d &dst)
	{
		dst.out_channels = src.out_channels;
		dst.in_channels = src.in_channels;
		dst.kernel_size = src.kernel_size;
		dst.stride = src.stride;
		dst.dilation = src.dilation;
		dst.groups = src.groups;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int upload_conv_t1d(const HostConvT1d &src, DevConvT1d &dst)
	{
		dst.in_channels = src.in_channels;
		dst.out_channels = src.out_channels;
		dst.kernel_size = src.kernel_size;
		dst.stride = src.stride;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
	}

	int ensure_scratch(uint32_t n_frames)
	{
		if (n_frames <= cap_frames_)
			return 0;

		const uint32_t alloc_f = std::max<uint32_t>(n_frames, 4u);
		const uint64_t t_vq = static_cast<uint64_t>(alloc_f) * cfg_.vq_strides[0];
		const uint64_t L = cfg_.latent_dim();
		const uint64_t D = cfg_.decoder_dim;

		uint64_t max_elems = 0u;
		uint64_t stem_elems = 0u;
		uint64_t lat_elems = 0u;
		if (__builtin_mul_overflow(L, t_vq, &lat_elems) ||
		    __builtin_mul_overflow(D, t_vq, &stem_elems)) {
			return -EINVAL;
		}
		max_elems = std::max(lat_elems, stem_elems);

		uint64_t t_sim = t_vq;
		uint64_t eps_elems = 0u;
		for (uint32_t b = 0u; b < 4u; ++b) {
			if (__builtin_mul_overflow(t_sim, static_cast<uint64_t>(blocks_[b].stride),
			                           &t_sim)) {
				return -EINVAL;
			}
			const uint64_t c_out = blocks_[b].out_channels;
			uint64_t stage_elems = 0u;
			if (__builtin_mul_overflow(c_out, t_sim, &stage_elems) ||
			    __builtin_add_overflow(eps_elems, t_sim, &eps_elems)) {
				return -EINVAL;
			}
			max_elems = std::max(max_elems, stage_elems);
		}

		const uint64_t total_codes = static_cast<uint64_t>(alloc_f) * 7u;
		const NSUInteger max_buf_len = [device_ maxBufferLength];
		size_t codes_bytes = 0u;
		size_t stage_bytes = 0u;
		size_t eps_bytes = 0u;
		size_t pcm_bytes = 0u;
		if (!checked_buf_bytes(total_codes, sizeof(int32_t), max_buf_len, codes_bytes) ||
		    !checked_buf_bytes(max_elems, sizeof(float), max_buf_len, stage_bytes) ||
		    !checked_buf_bytes(eps_elems, sizeof(float), max_buf_len, eps_bytes) ||
		    !checked_buf_bytes(t_sim, sizeof(float), max_buf_len, pcm_bytes)) {
			return -EINVAL;
		}

		release_scratch();
		buf_codes_ = new_shared(codes_bytes);
		buf_x_ = new_shared(stage_bytes);
		buf_a_ = new_shared(stage_bytes);
		buf_b_ = new_shared(stage_bytes);
		buf_eps_ = new_shared(eps_bytes);
		buf_pcm_ = new_shared(pcm_bytes);
		if (buf_codes_ == nil || buf_x_ == nil || buf_a_ == nil || buf_b_ == nil ||
		    buf_eps_ == nil || buf_pcm_ == nil) {
			release_scratch();
			return -ENOMEM;
		}
		cap_frames_ = alloc_f;
		return 0;
	}

	void release_scratch()
	{
		release_buf(buf_codes_);
		release_buf(buf_x_);
		release_buf(buf_a_);
		release_buf(buf_b_);
		release_buf(buf_eps_);
		release_buf(buf_pcm_);
		cap_frames_ = 0u;
	}

	void unload()
	{
		@autoreleasepool {
			release_scratch();
			for (auto &b : codebooks_)
				release_buf(b);
			for (auto &c : out_proj_)
				release_conv1d(c);
			release_conv1d(stem_conv0_);
			release_conv1d(stem_conv1_);
			for (auto &blk : blocks_) {
				release_buf(blk.snake_alpha);
				release_conv_t1d(blk.conv_t);
				release_conv1d(blk.noise_linear);
				for (auto &ru : blk.res) {
					release_buf(ru.act1_alpha);
					release_conv1d(ru.conv1);
					release_buf(ru.act2_alpha);
					release_conv1d(ru.conv2);
				}
			}
			release_buf(head_alpha_);
			release_conv1d(head_conv_);
		}
		ready_ = false;
	}

	void shutdown()
	{
		@autoreleasepool {
			id<MTLComputePipelineState> *all[] = {
				&psos_.rvq_lookup, &psos_.repeat_add, &psos_.conv1d,
				&psos_.conv_t1d,   &psos_.snake1d,    &psos_.noise_block,
				&psos_.res_add,    &psos_.tanh_act,
			};
			for (auto *p : all)
				release_pso(*p);
			release_buf(dummy_);
			if (library_ != nil) {
				[library_ release];
				library_ = nil;
			}
			if (queue_ != nil) {
				[queue_ release];
				queue_ = nil;
			}
			if (device_ != nil) {
				[device_ release];
				device_ = nil;
			}
		}
		if (mctx_ != nullptr) {
			macrdna_metal_ctx_destroy(mctx_);
			mctx_ = nullptr;
		}
	}

	/* ---- Dispatch helpers ---- */

	void dispatch_rvq_lookup(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> codes,
	                         size_t codes_byte_off, id<MTLBuffer> codebook,
	                         id<MTLBuffer> out_ct, uint32_t n_codes, uint32_t cb_dim,
	                         uint32_t cb_size) const
	{
		SnacRvqLookupParams p{n_codes, cb_dim, cb_size, 0u};
		const uint32_t total = n_codes * cb_dim;
		[enc setComputePipelineState:psos_.rvq_lookup];
		[enc setBuffer:codes offset:codes_byte_off atIndex:0];
		[enc setBuffer:codebook offset:0 atIndex:1];
		[enc setBuffer:out_ct offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_repeat_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                         id<MTLBuffer> dst, uint32_t channels, uint32_t src_len,
	                         uint32_t dst_len, uint32_t repeat, bool zero_dst) const
	{
		SnacRepeatAddParams p{
			channels, src_len, dst_len, repeat, zero_dst ? 1u : 0u, 0u, 0u, 0u,
		};
		[enc setComputePipelineState:psos_.repeat_add];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((dst_len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_conv1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, const DevConv1d &c,
	                     id<MTLBuffer> out, uint32_t in_len, uint32_t out_len,
	                     uint32_t pad) const
	{
		SnacConv1dParams p{
			in_len,   out_len,    c.out_channels, c.in_channels, c.kernel_size,
			c.stride, c.dilation, c.groups,       pad,           c.b != nil ? 1u : 0u,
			0u,       0u,
		};
		[enc setComputePipelineState:psos_.conv1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_conv_t1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                       const DevConvT1d &c, id<MTLBuffer> out, uint32_t in_len,
	                       uint32_t out_len, uint32_t pad) const
	{
		SnacConvTranspose1dParams p{
			in_len,
			out_len,
			c.in_channels,
			c.out_channels,
			c.kernel_size,
			c.stride,
			pad,
			1u,
			c.b != nil ? 1u : 0u,
			0u,
			0u,
			0u,
		};
		[enc setComputePipelineState:psos_.conv_t1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, c.out_channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_snake1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                      id<MTLBuffer> alpha, id<MTLBuffer> out, uint32_t channels,
	                      uint32_t len) const
	{
		SnacSnake1dParams p{channels, len, 1.0e-9f, 0u};
		[enc setComputePipelineState:psos_.snake1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:alpha offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_noise_block(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> n_scale,
	                          id<MTLBuffer> eps, size_t eps_byte_off, id<MTLBuffer> x,
	                          uint32_t channels, uint32_t len) const
	{
		SnacNoiseParams p{channels, len, 0u, 0u};
		[enc setComputePipelineState:psos_.noise_block];
		[enc setBuffer:n_scale offset:0 atIndex:0];
		[enc setBuffer:eps offset:eps_byte_off atIndex:1];
		[enc setBuffer:x offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_res_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                      id<MTLBuffer> dst, uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.res_add];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_tanh(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in, id<MTLBuffer> out,
	                   uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.tanh_act];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	macrdna_metal_ctx_t *mctx_ = nullptr;
	id<MTLDevice> device_ = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary> library_ = nil;
	id<MTLBuffer> dummy_ = nil;
	SnacPsos psos_;

	bool ready_ = false;
	SnacConfig cfg_;

	std::array<id<MTLBuffer>, 3> codebooks_{};
	std::array<DevConv1d, 3> out_proj_{};
	DevConv1d stem_conv0_;
	DevConv1d stem_conv1_;
	std::array<DevBlock, 4> blocks_{};
	id<MTLBuffer> head_alpha_ = nil;
	DevConv1d head_conv_;

	uint32_t cap_frames_ = 0u;
	id<MTLBuffer> buf_codes_ = nil;
	id<MTLBuffer> buf_x_ = nil;
	id<MTLBuffer> buf_a_ = nil;
	id<MTLBuffer> buf_b_ = nil;
	id<MTLBuffer> buf_eps_ = nil;
	id<MTLBuffer> buf_pcm_ = nil;
};

} /* namespace */

std::unique_ptr<SnacDecoderBackend> create_metal_snac_decoder_backend()
{
	auto backend = std::make_unique<MetalSnacDecoderBackend>();
	if (backend->init_device() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
