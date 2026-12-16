/*
 * Cinder: engine/kokoro_metal.mm
 *
 * MetalKokoroBackend: Apple Silicon Metal 4 / MSL Kokoro-82M backend
 * (CustomAlbert + TextEncoder + ProsodyPredictor + StyleTTS2 Decoder +
 * iSTFTNet Generator). Runs all compute in FP32 and loads all checkpoint
 * weights exclusively via ModelStore::materialize_bundle() +
 * dequant_weight_row() (ADR 0002 compliant).
 *
 * Compiled with -ObjC++ -fno-objc-arc: every alloc / new* / retain has a
 * matching release.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <macrdna/metal.h>

#include "artifact_paths.h"
#include "ggml_dequant.h"
#include "kokoro_backend.h"
#include "metal_ops_embedded.inc"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace cinder
{
namespace
{

constexpr uint32_t kMaxBertHeadDim = 512u;
constexpr uint32_t kMaxLstmHidden = 1024u;
constexpr uint32_t kGemmMinM = 8u;
constexpr uint32_t kHarmonics = 9u;
constexpr float kInvSqrt2 = 0.70710678118654752440f;

/* Parameter structs matching tts_ops.metal & tts_extra_ops.metal (16-byte aligned). */
struct TtsGemmParams {
	uint32_t M;
	uint32_t N;
	uint32_t K;
	uint32_t has_bias;
	uint32_t add_residual;
	uint32_t a_elem_offset;
	uint32_t pad0;
	uint32_t pad1;
};

struct TtsElemParams {
	uint32_t count;
	uint32_t pad0;
	uint32_t pad1;
	uint32_t pad2;
};

struct TtsTransposeParams {
	uint32_t rows;
	uint32_t cols;
	uint32_t pad0;
	uint32_t pad1;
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

struct KokoroEmbedParams {
	uint32_t n_tokens;
	uint32_t dim;
	uint32_t pad0;
	uint32_t pad1;
};

struct KokoroLayerNormParams {
	uint32_t len;
	uint32_t channels;
	float eps;
	uint32_t pad0;
};

struct KokoroMhaParams {
	uint32_t n_tokens;
	uint32_t n_heads;
	uint32_t head_dim;
	float scale;
};

struct KokoroLeakyReluParams {
	uint32_t count;
	float neg_slope;
	uint32_t pad0;
	uint32_t pad1;
};

struct KokoroConcatStyleParams {
	uint32_t channels;
	uint32_t style_dim;
	uint32_t len;
	uint32_t pad0;
};

struct KokoroBiLstmParams {
	uint32_t len;
	uint32_t hidden_dim;
	uint32_t pad0;
	uint32_t pad1;
};

struct KokoroAdaParams {
	uint32_t channels;
	uint32_t len;
	float eps;
	uint32_t pad0;
};

struct KokoroAlignParams {
	uint32_t channels;
	uint32_t src_len;
	uint32_t dst_len;
	uint32_t pad0;
};

struct KokoroUpsampleParams {
	uint32_t channels;
	uint32_t in_len;
	uint32_t out_len;
	uint32_t pad0;
};

struct KokoroScaleAddParams {
	uint32_t count;
	float scale_src;
	float scale_dst;
	uint32_t pad0;
};

struct KokoroCopyOffsetParams {
	uint32_t count;
	uint32_t dst_offset;
	uint32_t pad0;
	uint32_t pad1;
};

struct KokoroSineGenParams {
	uint32_t t_f0;
	uint32_t upp;
	uint32_t sample_rate;
	uint32_t has_noise;
};

struct KokoroStftParams {
	uint32_t n_samples;
	uint32_t n_fft;
	uint32_t hop;
	uint32_t out_frames;
};

struct KokoroReflectPadParams {
	uint32_t channels;
	uint32_t in_len;
	uint32_t out_len;
	uint32_t pad0;
};

struct KokoroAddPrefixParams {
	uint32_t channels;
	uint32_t dst_len;
	uint32_t src_len;
	uint32_t t_add;
};

struct KokoroIstftParams {
	uint32_t n_frames;
	uint32_t n_fft;
	uint32_t hop;
	uint32_t out_len;
};

static_assert(sizeof(TtsGemmParams) % 16u == 0u);
static_assert(sizeof(TtsElemParams) % 16u == 0u);
static_assert(sizeof(TtsTransposeParams) % 16u == 0u);
static_assert(sizeof(SnacConv1dParams) % 16u == 0u);
static_assert(sizeof(SnacConvTranspose1dParams) % 16u == 0u);
static_assert(sizeof(SnacSnake1dParams) % 16u == 0u);
static_assert(sizeof(KokoroEmbedParams) % 16u == 0u);
static_assert(sizeof(KokoroLayerNormParams) % 16u == 0u);
static_assert(sizeof(KokoroMhaParams) % 16u == 0u);
static_assert(sizeof(KokoroLeakyReluParams) % 16u == 0u);
static_assert(sizeof(KokoroConcatStyleParams) % 16u == 0u);
static_assert(sizeof(KokoroBiLstmParams) % 16u == 0u);
static_assert(sizeof(KokoroAdaParams) % 16u == 0u);
static_assert(sizeof(KokoroAlignParams) % 16u == 0u);
static_assert(sizeof(KokoroUpsampleParams) % 16u == 0u);
static_assert(sizeof(KokoroScaleAddParams) % 16u == 0u);
static_assert(sizeof(KokoroCopyOffsetParams) % 16u == 0u);
static_assert(sizeof(KokoroSineGenParams) % 16u == 0u);
static_assert(sizeof(KokoroStftParams) % 16u == 0u);
static_assert(sizeof(KokoroReflectPadParams) % 16u == 0u);
static_assert(sizeof(KokoroAddPrefixParams) % 16u == 0u);
static_assert(sizeof(KokoroIstftParams) % 16u == 0u);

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

/* ---- Host Weight Structs & ModelStore Loader (ADR 0002 compliant) ---- */

struct HostLinear {
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
	std::vector<float> weight;
	std::vector<float> bias;
};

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

struct HostBiLstmDir {
	uint32_t input_dim = 0u;
	uint32_t hidden_dim = 0u;
	std::vector<float> w_ih;
	std::vector<float> w_hh;
	std::vector<float> bias;
};

struct HostBiLstm {
	HostBiLstmDir fwd;
	HostBiLstmDir bwd;
};

struct HostAdaNorm {
	HostLinear fc;
	uint32_t dim = 0u;
};

struct HostAdainResBlk {
	HostAdaNorm norm1;
	HostAdaNorm norm2;
	HostConv1d conv1;
	HostConv1d conv2;
	HostConv1d conv1x1;
	bool has_conv1x1 = false;
	bool upsample = false;
	HostConvT1d pool;
	uint32_t dim_in = 0u;
	uint32_t dim_out = 0u;
};

struct HostAdaINResBlock1 {
	uint32_t channels = 0u;
	HostConv1d convs1[3];
	HostConv1d convs2[3];
	HostAdaNorm adain1[3];
	HostAdaNorm adain2[3];
	std::vector<float> alpha1[3];
	std::vector<float> alpha2[3];
};

int materialize_rows(const ModelStore &store, const TensorView &tv, uint64_t rows, uint64_t cols,
                     std::vector<float> &dst, std::string *err)
{
	uint64_t total = 0u;
	if (rows == 0u || cols == 0u || __builtin_mul_overflow(rows, cols, &total) ||
	    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		set_err(err, "Kokoro tensor element count overflow: " + tv.name);
		return -EINVAL;
	}
	std::vector<std::vector<uint8_t>> scratch;
	WeightBundle bundle;
	std::string lerr;
	const int rc = store.materialize_bundle(tv, scratch, bundle, &lerr);
	if (rc != 0) {
		set_err(err, "materialize " + tv.name + " failed: " + lerr);
		return rc < 0 ? rc : -EIO;
	}
	const int vrc = validate_materialized_weight_bundle(bundle, cols, rows);
	if (vrc != 0) {
		set_err(err, "invalid weight bundle on " + tv.name);
		return vrc;
	}
	dst.resize(static_cast<size_t>(total));
	for (uint64_t r = 0u; r < rows; ++r)
		dequant_weight_row(bundle, r, cols, dst.data() + static_cast<size_t>(r * cols));
	for (float v : dst) {
		if (!std::isfinite(v)) {
			set_err(err, "non-finite weight in " + tv.name);
			return -EINVAL;
		}
	}
	return 0;
}

int load_1d(const ModelStore &store, const std::string &name, uint64_t expected_len, bool optional,
            std::vector<float> &dst, std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing Kokoro tensor: " + name);
		return -ENOENT;
	}
	if (tv->nelements() != expected_len) {
		set_err(err, "Kokoro tensor " + name + " length mismatch");
		return -EINVAL;
	}
	if (tv->ndims == 1u)
		return materialize_rows(store, *tv, 1u, expected_len, dst, err);
	if (tv->ndims == 3u && tv->dims[0] == 1u && tv->dims[2] == 1u &&
	    tv->dims[1] == expected_len)
		return materialize_rows(store, *tv, expected_len, 1u, dst, err);
	if (tv->ndims == 2u && tv->dims[0] == expected_len && tv->dims[1] == 1u)
		return materialize_rows(store, *tv, 1u, expected_len, dst, err);
	return materialize_rows(store, *tv, tv->nelements() / tv->dims[0], tv->dims[0], dst, err);
}

int load_2d(const ModelStore &store, const std::string &name, uint64_t rows, uint64_t cols,
            bool optional, std::vector<float> &dst, std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing Kokoro tensor: " + name);
		return -ENOENT;
	}
	if (tv->ndims != 2u || tv->dims[1] != rows || tv->dims[0] != cols) {
		set_err(err, "Kokoro 2D tensor " + name + " shape mismatch");
		return -EINVAL;
	}
	return materialize_rows(store, *tv, rows, cols, dst, err);
}

int load_linear(const ModelStore &store, const std::string &prefix, uint32_t out_dim,
                uint32_t in_dim, bool bias_required, HostLinear &dst, std::string *err)
{
	dst = HostLinear{};
	dst.out_dim = out_dim;
	dst.in_dim = in_dim;
	int rc = load_2d(store, prefix + ".weight", out_dim, in_dim, false, dst.weight, err);
	if (rc != 0)
		return rc;
	return load_1d(store, prefix + ".bias", out_dim, !bias_required, dst.bias, err);
}

int load_layernorm(const ModelStore &store, const std::string &prefix, uint32_t dim,
                   std::vector<float> &w, std::vector<float> &b, std::string *err)
{
	const std::string wk =
		store.find_tensor(prefix + ".weight") ? (prefix + ".weight") : (prefix + ".gamma");
	const std::string bk =
		store.find_tensor(prefix + ".bias") ? (prefix + ".bias") : (prefix + ".beta");
	int rc = load_1d(store, wk, dim, false, w, err);
	if (rc != 0)
		return rc;
	return load_1d(store, bk, dim, false, b, err);
}

int load_conv_3d(const ModelStore &store, const std::string &prefix, uint32_t d0, uint32_t d_chan,
                 uint32_t d_k, bool archive_is_mlx, std::vector<float> &out_canon, std::string *err)
{
	const TensorView *tv_g = store.find_tensor(prefix + ".weight_g");
	const TensorView *tv_v = store.find_tensor(prefix + ".weight_v");
	const TensorView *tv_w = (!tv_g || !tv_v) ? store.find_tensor(prefix + ".weight") : nullptr;
	const TensorView *shape_tv = tv_v ? tv_v : tv_w;
	if (!shape_tv) {
		set_err(err, "missing Kokoro conv weights for " + prefix);
		return -ENOENT;
	}
	if (shape_tv->ndims != 3u || shape_tv->dims[2] != d0) {
		set_err(err, "unexpected Kokoro conv rank/d0 on " + shape_tv->name);
		return -EINVAL;
	}
	bool is_mlx = false;
	if (shape_tv->dims[1] == d_k && shape_tv->dims[0] == d_chan) {
		is_mlx = (d_k == d_chan) ? archive_is_mlx : true;
	} else if (shape_tv->dims[1] == d_chan && shape_tv->dims[0] == d_k) {
		is_mlx = false;
	} else {
		set_err(err, "unexpected Kokoro conv shape on " + shape_tv->name);
		return -EINVAL;
	}

	const uint32_t s1 = static_cast<uint32_t>(shape_tv->dims[1]);
	const uint32_t s2 = static_cast<uint32_t>(shape_tv->dims[0]);
	std::vector<float> raw_w;
	if (tv_w) {
		int rc = materialize_rows(store, *tv_w, static_cast<uint64_t>(d0) * s1, s2, raw_w,
		                          err);
		if (rc != 0)
			return rc;
	} else {
		std::vector<float> g;
		std::vector<float> v;
		int rc = load_1d(store, tv_g->name, d0, false, g, err);
		if (rc != 0)
			return rc;
		rc = materialize_rows(store, *tv_v, static_cast<uint64_t>(d0) * s1, s2, v, err);
		if (rc != 0)
			return rc;
		const size_t slice = static_cast<size_t>(s1) * s2;
		raw_w.resize(v.size());
		for (uint32_t o = 0u; o < d0; ++o) {
			const float *vp = v.data() + static_cast<size_t>(o) * slice;
			float *wp = raw_w.data() + static_cast<size_t>(o) * slice;
			double sq = 0.0;
			for (size_t i = 0u; i < slice; ++i)
				sq += static_cast<double>(vp[i]) * static_cast<double>(vp[i]);
			const double norm = std::sqrt(sq);
			const double sc = (norm > 1e-12) ? (static_cast<double>(g[o]) / norm) : 0.0;
			for (size_t i = 0u; i < slice; ++i)
				wp[i] = static_cast<float>(static_cast<double>(vp[i]) * sc);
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

int load_conv1d(const ModelStore &store, const std::string &prefix, uint32_t out_c, uint32_t in_c,
                uint32_t k, uint32_t stride, uint32_t dilation, uint32_t groups, bool has_bias,
                bool archive_is_mlx, HostConv1d &dst, std::string *err)
{
	dst = HostConv1d{};
	dst.out_channels = out_c;
	dst.in_channels = in_c / groups;
	dst.kernel_size = k;
	dst.stride = stride;
	dst.dilation = dilation;
	dst.groups = groups;
	int rc = load_conv_3d(store, prefix, out_c, dst.in_channels, k, archive_is_mlx, dst.weight,
	                      err);
	if (rc != 0)
		return rc;
	if (has_bias)
		return load_1d(store, prefix + ".bias", out_c, false, dst.bias, err);
	return 0;
}

int load_conv_t1d(const ModelStore &store, const std::string &prefix, uint32_t in_c, uint32_t out_c,
                  uint32_t k, uint32_t stride, uint32_t groups, bool has_bias, bool archive_is_mlx,
                  HostConvT1d &dst, std::string *err)
{
	dst = HostConvT1d{};
	dst.in_channels = in_c;
	dst.out_channels = out_c / groups;
	dst.kernel_size = k;
	dst.stride = stride;
	int rc = load_conv_3d(store, prefix, in_c, dst.out_channels, k, archive_is_mlx, dst.weight,
	                      err);
	if (rc != 0)
		return rc;
	if (has_bias)
		return load_1d(store, prefix + ".bias", out_c, false, dst.bias, err);
	return 0;
}

int load_bilstm(const ModelStore &store, const std::string &prefix, uint32_t input_dim,
                uint32_t hidden_dim, bool is_mlx, HostBiLstm &dst, std::string *err)
{
	auto load_dir = [&](bool reverse, HostBiLstmDir &dw) -> int {
		dw.input_dim = input_dim;
		dw.hidden_dim = hidden_dim;
		const uint32_t g4 = 4u * hidden_dim;
		if (!is_mlx) {
			const char *suf = reverse ? "_l0_reverse" : "_l0";
			int rc = load_2d(store, prefix + ".weight_ih" + suf, g4, input_dim, false,
			                 dw.w_ih, err);
			if (rc != 0)
				return rc;
			rc = load_2d(store, prefix + ".weight_hh" + suf, g4, hidden_dim, false,
			             dw.w_hh, err);
			if (rc != 0)
				return rc;
			std::vector<float> bih;
			std::vector<float> bhh;
			rc = load_1d(store, prefix + ".bias_ih" + suf, g4, false, bih, err);
			if (rc != 0)
				return rc;
			rc = load_1d(store, prefix + ".bias_hh" + suf, g4, false, bhh, err);
			if (rc != 0)
				return rc;
			dw.bias.resize(g4);
			for (uint32_t i = 0u; i < g4; ++i)
				dw.bias[i] = bih[i] + bhh[i];
			return 0;
		}
		const char *suf = reverse ? "_backward" : "_forward";
		int rc = load_2d(store, prefix + ".Wx" + suf, g4, input_dim, false, dw.w_ih, err);
		if (rc != 0)
			return rc;
		rc = load_2d(store, prefix + ".Wh" + suf, g4, hidden_dim, false, dw.w_hh, err);
		if (rc != 0)
			return rc;
		if (store.find_tensor(prefix + ".bias" + suf))
			return load_1d(store, prefix + ".bias" + suf, g4, false, dw.bias, err);
		std::vector<float> bih;
		std::vector<float> bhh;
		if (store.find_tensor(prefix + ".bias_ih" + suf)) {
			rc = load_1d(store, prefix + ".bias_ih" + suf, g4, false, bih, err);
			if (rc != 0)
				return rc;
			rc = load_1d(store, prefix + ".bias_hh" + suf, g4, true, bhh, err);
			if (rc != 0)
				return rc;
			dw.bias.resize(g4);
			for (uint32_t i = 0u; i < g4; ++i)
				dw.bias[i] = bih[i] + (bhh.empty() ? 0.0f : bhh[i]);
			return 0;
		}
		dw.bias.assign(g4, 0.0f);
		return 0;
	};
	int rc = load_dir(false, dst.fwd);
	if (rc != 0)
		return rc;
	return load_dir(true, dst.bwd);
}

int load_adain_res_blk(const ModelStore &store, const std::string &prefix, uint32_t dim_in,
                       uint32_t dim_out, uint32_t style_dim, bool upsample, bool archive_is_mlx,
                       HostAdainResBlk &dst, std::string *err)
{
	dst = HostAdainResBlk{};
	dst.dim_in = dim_in;
	dst.dim_out = dim_out;
	dst.upsample = upsample;
	dst.has_conv1x1 = (dim_in != dim_out);
	dst.norm1.dim = dim_in;
	dst.norm2.dim = dim_out;

	int rc = load_linear(store, prefix + ".norm1.fc", 2u * dim_in, style_dim, true,
	                     dst.norm1.fc, err);
	if (rc != 0)
		return rc;
	rc = load_linear(store, prefix + ".norm2.fc", 2u * dim_out, style_dim, true, dst.norm2.fc,
	                 err);
	if (rc != 0)
		return rc;
	rc = load_conv1d(store, prefix + ".conv1", dim_out, dim_in, 3u, 1u, 1u, 1u, true,
	                 archive_is_mlx, dst.conv1, err);
	if (rc != 0)
		return rc;
	rc = load_conv1d(store, prefix + ".conv2", dim_out, dim_out, 3u, 1u, 1u, 1u, true,
	                 archive_is_mlx, dst.conv2, err);
	if (rc != 0)
		return rc;
	if (dst.has_conv1x1) {
		rc = load_conv1d(store, prefix + ".conv1x1", dim_out, dim_in, 1u, 1u, 1u, 1u, false,
		                 archive_is_mlx, dst.conv1x1, err);
		if (rc != 0)
			return rc;
	}
	if (upsample) {
		rc = load_conv_t1d(store, prefix + ".pool", dim_in, dim_in, 3u, 2u, dim_in, true,
		                   archive_is_mlx, dst.pool, err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

uint32_t infer_conv1d_kernel_from_store(const ModelStore &store, const std::string &prefix,
                                        uint32_t channels, uint32_t fallback_k)
{
	const TensorView *tv = store.find_tensor(prefix + ".weight_v");
	if (!tv)
		tv = store.find_tensor(prefix + ".weight");
	if (!tv || tv->ndims != 3u)
		return fallback_k;
	if (tv->dims[0] != channels)
		return static_cast<uint32_t>(tv->dims[0]);
	if (tv->dims[1] != channels)
		return static_cast<uint32_t>(tv->dims[1]);
	return fallback_k;
}

int load_adain_resblock1(const ModelStore &store, const std::string &prefix, uint32_t channels,
                         uint32_t k, const std::vector<uint32_t> &dilations, uint32_t style_dim,
                         bool archive_is_mlx, HostAdaINResBlock1 &dst, std::string *err)
{
	if (dilations.size() != 3u) {
		set_err(err, "AdaINResBlock1 requires 3 dilations");
		return -EINVAL;
	}
	dst = HostAdaINResBlock1{};
	dst.channels = channels;
	for (uint32_t m = 0u; m < 3u; ++m) {
		const std::string ms = std::to_string(m);
		int rc = load_conv1d(store, prefix + ".convs1." + ms, channels, channels, k, 1u,
		                     dilations[m], 1u, true, archive_is_mlx, dst.convs1[m], err);
		if (rc != 0)
			return rc;
		rc = load_conv1d(store, prefix + ".convs2." + ms, channels, channels, k, 1u, 1u, 1u,
		                 true, archive_is_mlx, dst.convs2[m], err);
		if (rc != 0)
			return rc;
		dst.adain1[m].dim = channels;
		dst.adain2[m].dim = channels;
		rc = load_linear(store, prefix + ".adain1." + ms + ".fc", 2u * channels, style_dim,
		                 true, dst.adain1[m].fc, err);
		if (rc != 0)
			return rc;
		rc = load_linear(store, prefix + ".adain2." + ms + ".fc", 2u * channels, style_dim,
		                 true, dst.adain2[m].fc, err);
		if (rc != 0)
			return rc;
		rc = load_1d(store, prefix + ".alpha1." + ms, channels, false, dst.alpha1[m], err);
		if (rc != 0)
			return rc;
		rc = load_1d(store, prefix + ".alpha2." + ms, channels, false, dst.alpha2[m], err);
		if (rc != 0)
			return rc;
	}
	return 0;
}

/* ---- Device Weight Structs ---- */

struct DevLinear {
	id<MTLBuffer> w = nil;
	id<MTLBuffer> b = nil;
	uint32_t out_dim = 0u;
	uint32_t in_dim = 0u;
};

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

struct DevBiLstmDir {
	uint32_t input_dim = 0u;
	uint32_t hidden_dim = 0u;
	DevLinear ih; /* [4*H, D] + bias */
	id<MTLBuffer> w_hh = nil;
};

struct DevBiLstm {
	DevBiLstmDir fwd;
	DevBiLstmDir bwd;
};

struct DevAdaNorm {
	DevLinear fc;
	uint32_t dim = 0u;
};

struct DevAdainResBlk {
	DevAdaNorm norm1;
	DevAdaNorm norm2;
	DevConv1d conv1;
	DevConv1d conv2;
	DevConv1d conv1x1;
	bool has_conv1x1 = false;
	bool upsample = false;
	DevConvT1d pool;
	uint32_t dim_in = 0u;
	uint32_t dim_out = 0u;
};

struct DevAdaINResBlock1 {
	uint32_t channels = 0u;
	DevConv1d convs1[3];
	DevConv1d convs2[3];
	DevAdaNorm adain1[3];
	DevAdaNorm adain2[3];
	id<MTLBuffer> alpha1[3] = {nil, nil, nil};
	id<MTLBuffer> alpha2[3] = {nil, nil, nil};
};

void release_linear(DevLinear &l)
{
	release_buf(l.w);
	release_buf(l.b);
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

void release_bilstm(DevBiLstm &b)
{
	release_linear(b.fwd.ih);
	release_buf(b.fwd.w_hh);
	release_linear(b.bwd.ih);
	release_buf(b.bwd.w_hh);
}

void release_adain_res_blk(DevAdainResBlk &b)
{
	release_linear(b.norm1.fc);
	release_linear(b.norm2.fc);
	release_conv1d(b.conv1);
	release_conv1d(b.conv2);
	release_conv1d(b.conv1x1);
	release_conv_t1d(b.pool);
}

void release_adain_resblock1(DevAdaINResBlock1 &rb)
{
	for (uint32_t m = 0u; m < 3u; ++m) {
		release_conv1d(rb.convs1[m]);
		release_conv1d(rb.convs2[m]);
		release_linear(rb.adain1[m].fc);
		release_linear(rb.adain2[m].fc);
		release_buf(rb.alpha1[m]);
		release_buf(rb.alpha2[m]);
	}
}

struct KokoroPsos {
	id<MTLComputePipelineState> gemm_f32 = nil;
	id<MTLComputePipelineState> gemv_f32 = nil;
	id<MTLComputePipelineState> transpose = nil;
	id<MTLComputePipelineState> gelu_new = nil;
	id<MTLComputePipelineState> res_add = nil;
	id<MTLComputePipelineState> conv1d = nil;
	id<MTLComputePipelineState> conv_t1d = nil;
	id<MTLComputePipelineState> snake1d = nil;
	id<MTLComputePipelineState> bert_embed = nil;
	id<MTLComputePipelineState> ln_tc = nil;
	id<MTLComputePipelineState> ln_ct = nil;
	id<MTLComputePipelineState> bert_mha = nil;
	id<MTLComputePipelineState> tok_embed_ct = nil;
	id<MTLComputePipelineState> leaky_relu = nil;
	id<MTLComputePipelineState> concat_style = nil;
	id<MTLComputePipelineState> bilstm = nil;
	id<MTLComputePipelineState> adaln_ct = nil;
	id<MTLComputePipelineState> adain1d = nil;
	id<MTLComputePipelineState> align_gather = nil;
	id<MTLComputePipelineState> upsample_n2 = nil;
	id<MTLComputePipelineState> scale_add = nil;
	id<MTLComputePipelineState> copy_offset = nil;
	id<MTLComputePipelineState> sinegen_phase = nil;
	id<MTLComputePipelineState> sinegen = nil;
	id<MTLComputePipelineState> stft_reflect = nil;
	id<MTLComputePipelineState> reflect_pad1 = nil;
	id<MTLComputePipelineState> add_prefix = nil;
	id<MTLComputePipelineState> istft_ola = nil;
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
				             "MetalKokoroBackend: command buffer failed "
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

class MetalKokoroBackend final : public KokoroBackend
{
public:
	MetalKokoroBackend() = default;

	~MetalKokoroBackend() override
	{
		unload();
		shutdown();
	}

	MetalKokoroBackend(const MetalKokoroBackend &) = delete;
	MetalKokoroBackend &operator=(const MetalKokoroBackend &) = delete;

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

	int init(const ModelStore &store, const KokoroConfig &cfg, std::string *err) override
	{
		unload();
		if (!store.is_open()) {
			set_err(err, "Kokoro ModelStore is not open");
			return -EINVAL;
		}
		if (!cfg.valid()) {
			set_err(err, "invalid KokoroConfig");
			return -EINVAL;
		}
		const uint32_t hd = cfg.plbert.hidden_size / cfg.plbert.num_attention_heads;
		const uint32_t H_half = cfg.hidden_dim / 2u;
		if (hd == 0u || hd > kMaxBertHeadDim || H_half == 0u || H_half > kMaxLstmHidden) {
			set_err(err, "unsupported Kokoro dimensions for Metal backend");
			return -EINVAL;
		}

		const int drc = init_device();
		if (drc != 0) {
			set_err(err, "failed to initialize Metal device for Kokoro");
			return drc;
		}

		cfg_ = cfg;

		const bool is_mlx_norm =
			(store.find_tensor("text_encoder.cnn.0.1.weight") != nullptr);
		const bool is_mlx_lstm =
			(store.find_tensor("text_encoder.lstm.Wx_forward") != nullptr);
		bool is_mlx_conv = is_mlx_norm || is_mlx_lstm;
		if (const TensorView *c0 = store.find_tensor("text_encoder.cnn.0.0.weight_v");
		    c0 && c0->ndims == 3u) {
			if (c0->dims[1] == cfg_.text_encoder_kernel_size &&
			    c0->dims[0] == cfg_.hidden_dim)
				is_mlx_conv = true;
			else if (c0->dims[1] == cfg_.hidden_dim &&
			         c0->dims[0] == cfg_.text_encoder_kernel_size)
				is_mlx_conv = false;
		}

		const uint32_t E_b = cfg_.plbert.embedding_size;
		const uint32_t H_b = cfg_.plbert.hidden_size;
		const uint32_t I_b = cfg_.plbert.intermediate_size;
		const uint32_t H = cfg_.hidden_dim;
		const uint32_t S = cfg_.style_dim;
		const uint32_t D_enc = H + S;

		/* Load host weights cleanly via ModelStore, then upload to Metal. */
		struct HostAll {
			std::vector<float> bert_word_emb;
			std::vector<float> bert_pos_emb;
			std::vector<float> bert_toktype_emb;
			std::vector<float> bert_emb_ln_w;
			std::vector<float> bert_emb_ln_b;
			HostLinear bert_map_in;
			HostLinear bert_q;
			HostLinear bert_k;
			HostLinear bert_v;
			HostLinear bert_dense;
			std::vector<float> bert_attn_ln_w;
			std::vector<float> bert_attn_ln_b;
			HostLinear bert_ffn;
			HostLinear bert_ffn_out;
			std::vector<float> bert_full_ln_w;
			std::vector<float> bert_full_ln_b;
			HostLinear bert_encoder;

			std::vector<float> te_emb;
			std::vector<HostConv1d> te_cnn;
			std::vector<std::vector<float>> te_ln_w;
			std::vector<std::vector<float>> te_ln_b;
			HostBiLstm te_lstm;

			HostBiLstm dur_lstms[3];
			HostAdaNorm dur_adaln[3];
			HostBiLstm pred_lstm;
			HostLinear dur_proj;
			HostBiLstm pred_shared;
			HostAdainResBlk f0_blks[3];
			HostConv1d f0_proj;
			HostAdainResBlk n_blks[3];
			HostConv1d n_proj;

			HostConv1d dec_f0_conv;
			HostConv1d dec_n_conv;
			HostConv1d dec_asr_res;
			HostAdainResBlk dec_encode;
			HostAdainResBlk dec_decode[4];

			HostLinear gen_source_linear;
			std::vector<HostConvT1d> gen_ups;
			std::vector<HostConv1d> gen_noise_convs;
			std::vector<HostAdaINResBlock1> gen_noise_res;
			std::vector<HostAdaINResBlock1> gen_resblocks;
			HostConv1d gen_conv_post;
		} hw;

		int rc = 0;
		if ((rc = load_2d(store, "bert.embeddings.word_embeddings.weight", cfg_.n_token,
		                  E_b, false, hw.bert_word_emb, err)) != 0 ||
		    (rc = load_2d(store, "bert.embeddings.position_embeddings.weight",
		                  cfg_.plbert.max_position_embeddings, E_b, false, hw.bert_pos_emb,
		                  err)) != 0 ||
		    (rc = load_2d(store, "bert.embeddings.token_type_embeddings.weight",
		                  cfg_.plbert.type_vocab_size, E_b, false, hw.bert_toktype_emb,
		                  err)) != 0 ||
		    (rc = load_layernorm(store, "bert.embeddings.LayerNorm", E_b, hw.bert_emb_ln_w,
		                         hw.bert_emb_ln_b, err)) != 0 ||
		    (rc = load_linear(store, "bert.encoder.embedding_hidden_mapping_in", H_b, E_b,
		                      true, hw.bert_map_in, err)) != 0) {
			return rc;
		}
		const std::string ap = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
		if ((rc = load_linear(store, ap + "attention.query", H_b, H_b, true, hw.bert_q,
		                      err)) != 0 ||
		    (rc = load_linear(store, ap + "attention.key", H_b, H_b, true, hw.bert_k,
		                      err)) != 0 ||
		    (rc = load_linear(store, ap + "attention.value", H_b, H_b, true, hw.bert_v,
		                      err)) != 0 ||
		    (rc = load_linear(store, ap + "attention.dense", H_b, H_b, true, hw.bert_dense,
		                      err)) != 0 ||
		    (rc = load_layernorm(store, ap + "attention.LayerNorm", H_b, hw.bert_attn_ln_w,
		                         hw.bert_attn_ln_b, err)) != 0 ||
		    (rc = load_linear(store, ap + "ffn", I_b, H_b, true, hw.bert_ffn, err)) != 0 ||
		    (rc = load_linear(store, ap + "ffn_output", H_b, I_b, true, hw.bert_ffn_out,
		                      err)) != 0 ||
		    (rc = load_layernorm(store, ap + "full_layer_layer_norm", H_b,
		                         hw.bert_full_ln_w, hw.bert_full_ln_b, err)) != 0 ||
		    (rc = load_linear(store, "bert_encoder", H, H_b, true, hw.bert_encoder, err)) !=
		            0) {
			return rc;
		}

		if ((rc = load_2d(store, "text_encoder.embedding.weight", cfg_.n_token, H, false,
		                  hw.te_emb, err)) != 0)
			return rc;
		hw.te_cnn.resize(cfg_.n_layer);
		hw.te_ln_w.resize(cfg_.n_layer);
		hw.te_ln_b.resize(cfg_.n_layer);
		const uint32_t te_k = cfg_.text_encoder_kernel_size;
		for (uint32_t i = 0u; i < cfg_.n_layer; ++i) {
			const std::string cp = "text_encoder.cnn." + std::to_string(i) + ".";
			if ((rc = load_conv1d(store, cp + "0", H, H, te_k, 1u, 1u, 1u, true,
			                      is_mlx_conv, hw.te_cnn[i], err)) != 0 ||
			    (rc = load_layernorm(store, cp + "1", H, hw.te_ln_w[i], hw.te_ln_b[i],
			                         err)) != 0) {
				return rc;
			}
		}
		if ((rc = load_bilstm(store, "text_encoder.lstm", H, H_half, is_mlx_lstm,
		                      hw.te_lstm, err)) != 0)
			return rc;

		for (uint32_t i = 0u; i < 3u; ++i) {
			const std::string lp =
				"predictor.text_encoder.lstms." + std::to_string(i * 2u);
			const std::string np =
				"predictor.text_encoder.lstms." + std::to_string(i * 2u + 1u);
			if ((rc = load_bilstm(store, lp, D_enc, H_half, is_mlx_lstm,
			                      hw.dur_lstms[i], err)) != 0)
				return rc;
			hw.dur_adaln[i].dim = H;
			if ((rc = load_linear(store, np + ".fc", 2u * H, S, true,
			                      hw.dur_adaln[i].fc, err)) != 0)
				return rc;
		}
		if ((rc = load_bilstm(store, "predictor.lstm", D_enc, H_half, is_mlx_lstm,
		                      hw.pred_lstm, err)) != 0 ||
		    (rc = load_linear(store, "predictor.duration_proj.linear_layer", cfg_.max_dur,
		                      H, true, hw.dur_proj, err)) != 0 ||
		    (rc = load_bilstm(store, "predictor.shared", D_enc, H_half, is_mlx_lstm,
		                      hw.pred_shared, err)) != 0) {
			return rc;
		}
		if ((rc = load_adain_res_blk(store, "predictor.F0.0", H, H, S, false, is_mlx_conv,
		                             hw.f0_blks[0], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.F0.1", H, H_half, S, true,
		                             is_mlx_conv, hw.f0_blks[1], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.F0.2", H_half, H_half, S, false,
		                             is_mlx_conv, hw.f0_blks[2], err)) != 0 ||
		    (rc = load_conv1d(store, "predictor.F0_proj", 1u, H_half, 1u, 1u, 1u, 1u, true,
		                      is_mlx_conv, hw.f0_proj, err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.N.0", H, H, S, false, is_mlx_conv,
		                             hw.n_blks[0], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.N.1", H, H_half, S, true,
		                             is_mlx_conv, hw.n_blks[1], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.N.2", H_half, H_half, S, false,
		                             is_mlx_conv, hw.n_blks[2], err)) != 0 ||
		    (rc = load_conv1d(store, "predictor.N_proj", 1u, H_half, 1u, 1u, 1u, 1u, true,
		                      is_mlx_conv, hw.n_proj, err)) != 0) {
			return rc;
		}

		const uint32_t M = cfg_.decoder_mid_dim();
		const uint32_t dim_in = cfg_.dim_in;
		const uint32_t dec_ch_in = cfg_.decoder_block_in_dim();
		const uint32_t up_init = cfg_.decoder_final_dim();
		if ((rc = load_conv1d(store, "decoder.F0_conv", 1u, 1u, 3u, 2u, 1u, 1u, true,
		                      is_mlx_conv, hw.dec_f0_conv, err)) != 0 ||
		    (rc = load_conv1d(store, "decoder.N_conv", 1u, 1u, 3u, 2u, 1u, 1u, true,
		                      is_mlx_conv, hw.dec_n_conv, err)) != 0 ||
		    (rc = load_conv1d(store, "decoder.asr_res.0", dim_in, H, 1u, 1u, 1u, 1u, true,
		                      is_mlx_conv, hw.dec_asr_res, err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.encode", cfg_.decoder_encode_in_dim(),
		                             M, S, false, is_mlx_conv, hw.dec_encode, err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.0", dec_ch_in, M, S, false,
		                             is_mlx_conv, hw.dec_decode[0], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.1", dec_ch_in, M, S, false,
		                             is_mlx_conv, hw.dec_decode[1], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.2", dec_ch_in, M, S, false,
		                             is_mlx_conv, hw.dec_decode[2], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.3", dec_ch_in, up_init, S, true,
		                             is_mlx_conv, hw.dec_decode[3], err)) != 0) {
			return rc;
		}

		const uint32_t n_fft = cfg_.istftnet.gen_istft_n_fft;
		const uint32_t har_ch = n_fft + 2u;
		if ((rc = load_linear(store, "decoder.generator.m_source.l_linear", 1u, 9u, true,
		                      hw.gen_source_linear, err)) != 0)
			return rc;

		const size_t n_ups = cfg_.istftnet.upsample_rates.size();
		const size_t n_res_k = cfg_.istftnet.resblock_kernel_sizes.size();
		hw.gen_ups.resize(n_ups);
		hw.gen_noise_convs.resize(n_ups);
		hw.gen_noise_res.resize(n_ups);
		hw.gen_resblocks.resize(n_ups * n_res_k);

		for (size_t i = 0u; i < n_ups; ++i) {
			const uint32_t ch_in = up_init >> i;
			const uint32_t ch_out = ch_in >> 1u;
			const uint32_t u_rate = cfg_.istftnet.upsample_rates[i];
			const uint32_t u_kern = cfg_.istftnet.upsample_kernel_sizes[i];
			if ((rc = load_conv_t1d(store, "decoder.generator.ups." + std::to_string(i),
			                        ch_in, ch_out, u_kern, u_rate, 1u, true,
			                        is_mlx_conv, hw.gen_ups[i], err)) != 0)
				return rc;

			uint32_t nc_k = 1u;
			uint32_t nc_s = 1u;
			if (i + 1u < n_ups) {
				uint32_t prod = 1u;
				for (size_t j = i + 1u; j < n_ups; ++j)
					prod *= cfg_.istftnet.upsample_rates[j];
				nc_k = 2u * prod;
				nc_s = prod;
			}
			if ((rc = load_conv1d(store,
			                      "decoder.generator.noise_convs." + std::to_string(i),
			                      ch_out, har_ch, nc_k, nc_s, 1u, 1u, true, is_mlx_conv,
			                      hw.gen_noise_convs[i], err)) != 0)
				return rc;

			const std::string nr_pfx =
				"decoder.generator.noise_res." + std::to_string(i);
			const uint32_t nr_k = infer_conv1d_kernel_from_store(
				store, nr_pfx + ".convs1.0", ch_out, (ch_out == 128u) ? 11u : 7u);
			if ((rc = load_adain_resblock1(store, nr_pfx, ch_out, nr_k, {1u, 3u, 5u}, S,
			                               is_mlx_conv, hw.gen_noise_res[i], err)) != 0)
				return rc;

			for (size_t j = 0u; j < n_res_k; ++j) {
				const size_t rb_idx = i * n_res_k + j;
				const std::string rb_pfx =
					"decoder.generator.resblocks." + std::to_string(rb_idx);
				if ((rc = load_adain_resblock1(
					     store, rb_pfx, ch_out,
					     cfg_.istftnet.resblock_kernel_sizes[j],
					     cfg_.istftnet.resblock_dilation_sizes[j], S,
					     is_mlx_conv, hw.gen_resblocks[rb_idx], err)) != 0)
					return rc;
			}
		}
		const uint32_t ch_last = up_init >> n_ups;
		if ((rc = load_conv1d(store, "decoder.generator.conv_post", har_ch, ch_last, 7u, 1u,
		                      1u, 1u, true, is_mlx_conv, hw.gen_conv_post, err)) != 0)
			return rc;

		@autoreleasepool {
			if (rc == 0)
				rc = upload_f32(hw.bert_word_emb, bert_word_emb_);
			if (rc == 0)
				rc = upload_f32(hw.bert_pos_emb, bert_pos_emb_);
			if (rc == 0)
				rc = upload_f32(hw.bert_toktype_emb, bert_toktype_emb_);
			if (rc == 0)
				rc = upload_f32(hw.bert_emb_ln_w, bert_emb_ln_w_);
			if (rc == 0)
				rc = upload_f32(hw.bert_emb_ln_b, bert_emb_ln_b_);
			if (rc == 0)
				rc = upload_linear(hw.bert_map_in, bert_map_in_);
			if (rc == 0)
				rc = upload_linear(hw.bert_q, bert_q_);
			if (rc == 0)
				rc = upload_linear(hw.bert_k, bert_k_);
			if (rc == 0)
				rc = upload_linear(hw.bert_v, bert_v_);
			if (rc == 0)
				rc = upload_linear(hw.bert_dense, bert_dense_);
			if (rc == 0)
				rc = upload_f32(hw.bert_attn_ln_w, bert_attn_ln_w_);
			if (rc == 0)
				rc = upload_f32(hw.bert_attn_ln_b, bert_attn_ln_b_);
			if (rc == 0)
				rc = upload_linear(hw.bert_ffn, bert_ffn_);
			if (rc == 0)
				rc = upload_linear(hw.bert_ffn_out, bert_ffn_out_);
			if (rc == 0)
				rc = upload_f32(hw.bert_full_ln_w, bert_full_ln_w_);
			if (rc == 0)
				rc = upload_f32(hw.bert_full_ln_b, bert_full_ln_b_);
			if (rc == 0)
				rc = upload_linear(hw.bert_encoder, bert_encoder_);

			if (rc == 0)
				rc = upload_f32(hw.te_emb, te_emb_);
			te_cnn_.resize(hw.te_cnn.size());
			te_ln_w_.resize(hw.te_ln_w.size(), nil);
			te_ln_b_.resize(hw.te_ln_b.size(), nil);
			for (size_t i = 0u; rc == 0 && i < hw.te_cnn.size(); ++i) {
				rc = upload_conv1d(hw.te_cnn[i], te_cnn_[i]);
				if (rc == 0)
					rc = upload_f32(hw.te_ln_w[i], te_ln_w_[i]);
				if (rc == 0)
					rc = upload_f32(hw.te_ln_b[i], te_ln_b_[i]);
			}
			if (rc == 0)
				rc = upload_bilstm(hw.te_lstm, te_lstm_);

			for (uint32_t i = 0u; rc == 0 && i < 3u; ++i) {
				rc = upload_bilstm(hw.dur_lstms[i], dur_lstms_[i]);
				dur_adaln_[i].dim = hw.dur_adaln[i].dim;
				if (rc == 0)
					rc = upload_linear(hw.dur_adaln[i].fc, dur_adaln_[i].fc);
			}
			if (rc == 0)
				rc = upload_bilstm(hw.pred_lstm, pred_lstm_);
			if (rc == 0)
				rc = upload_linear(hw.dur_proj, dur_proj_);
			if (rc == 0)
				rc = upload_bilstm(hw.pred_shared, pred_shared_);
			for (uint32_t i = 0u; rc == 0 && i < 3u; ++i) {
				rc = upload_adain_res_blk(hw.f0_blks[i], f0_blks_[i]);
				if (rc == 0)
					rc = upload_adain_res_blk(hw.n_blks[i], n_blks_[i]);
			}
			if (rc == 0)
				rc = upload_conv1d(hw.f0_proj, f0_proj_);
			if (rc == 0)
				rc = upload_conv1d(hw.n_proj, n_proj_);

			if (rc == 0)
				rc = upload_conv1d(hw.dec_f0_conv, dec_f0_conv_);
			if (rc == 0)
				rc = upload_conv1d(hw.dec_n_conv, dec_n_conv_);
			if (rc == 0)
				rc = upload_conv1d(hw.dec_asr_res, dec_asr_res_);
			if (rc == 0)
				rc = upload_adain_res_blk(hw.dec_encode, dec_encode_);
			for (uint32_t i = 0u; rc == 0 && i < 4u; ++i)
				rc = upload_adain_res_blk(hw.dec_decode[i], dec_decode_[i]);

			if (rc == 0)
				rc = upload_linear(hw.gen_source_linear, gen_source_linear_);
			gen_ups_.resize(hw.gen_ups.size());
			gen_noise_convs_.resize(hw.gen_noise_convs.size());
			gen_noise_res_.resize(hw.gen_noise_res.size());
			gen_resblocks_.resize(hw.gen_resblocks.size());
			for (size_t i = 0u; rc == 0 && i < hw.gen_ups.size(); ++i) {
				rc = upload_conv_t1d(hw.gen_ups[i], gen_ups_[i]);
				if (rc == 0)
					rc = upload_conv1d(hw.gen_noise_convs[i],
					                   gen_noise_convs_[i]);
				if (rc == 0)
					rc = upload_adain_resblock1(hw.gen_noise_res[i],
					                            gen_noise_res_[i]);
			}
			for (size_t i = 0u; rc == 0 && i < hw.gen_resblocks.size(); ++i)
				rc = upload_adain_resblock1(hw.gen_resblocks[i], gen_resblocks_[i]);
			if (rc == 0)
				rc = upload_conv1d(hw.gen_conv_post, gen_conv_post_);
			if (rc == 0) {
				constexpr float kPi = 3.14159265358979323846f;
				const uint32_t n_freqs = n_fft / 2u + 1u;
				std::vector<float> win(n_fft, 0.0f);
				for (uint32_t n = 0u; n < n_fft; ++n) {
					win[n] =
						0.5f * (1.0f - std::cos(2.0f * kPi *
					                                static_cast<float>(n) /
					                                static_cast<float>(n_fft)));
				}
				rc = upload_f32(win, stft_win_);
				if (rc == 0) {
					std::vector<int32_t> tw(
						static_cast<size_t>(n_freqs) * n_fft * 4u, 0);
					for (uint32_t k = 0u; k < n_freqs; ++k) {
						const double w0 = 2.0 * static_cast<double>(kPi) *
						                  static_cast<double>(k) /
						                  static_cast<double>(n_fft);
						for (uint32_t n = 0u; n < n_fft; ++n) {
							const double ang =
								w0 * static_cast<double>(n);
							const double cv = std::cos(ang);
							const double sv = -std::sin(ang);
							const int32_t c_hi =
								static_cast<int32_t>(std::llround(
									cv * static_cast<double>(
										     1LL << 27)));
							const int32_t c_lo = static_cast<
								int32_t>(std::llround(
								(cv -
							         std::ldexp(
									 static_cast<double>(c_hi),
									 -27)) *
								static_cast<double>(1LL << 54)));
							const int32_t s_hi =
								static_cast<int32_t>(std::llround(
									sv * static_cast<double>(
										     1LL << 27)));
							const int32_t s_lo = static_cast<
								int32_t>(std::llround(
								(sv -
							         std::ldexp(
									 static_cast<double>(s_hi),
									 -27)) *
								static_cast<double>(1LL << 54)));
							const size_t base =
								(static_cast<size_t>(k) * n_fft +
							         n) *
								4u;
							tw[base + 0u] = c_hi;
							tw[base + 1u] = c_lo;
							tw[base + 2u] = s_hi;
							tw[base + 3u] = s_lo;
						}
					}
					stft_tw_ = [device_
						newBufferWithBytes:tw.data()
							    length:static_cast<NSUInteger>(
									   tw.size() *
									   sizeof(int32_t))
							   options:MTLResourceStorageModeShared];
					rc = (stft_tw_ == nil) ? -ENOMEM : 0;
				}
			}
		}
		if (rc != 0) {
			unload();
			set_err(err, "failed to upload Kokoro weights to Metal");
			return rc;
		}
		ready_ = true;
		return 0;
	}

	int synthesize_chunk(const int32_t *input_ids, uint32_t n_tokens, const float *ref_style,
	                     float speed, bool zero_noise, uint64_t noise_seed,
	                     std::vector<float> &out_pcm_24k, std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "MetalKokoroBackend is not initialized");
			return -EINVAL;
		}
		if (!input_ids || n_tokens == 0u ||
		    n_tokens > cfg_.plbert.max_position_embeddings) {
			set_err(err, "Kokoro chunk token count out of range");
			return -EINVAL;
		}
		if (!ref_style || !std::isfinite(speed) || speed < kMinTtsSpeed ||
		    speed > kMaxTtsSpeed) {
			set_err(err, "invalid Kokoro style vector or speed");
			return -EINVAL;
		}
		for (uint32_t t = 0u; t < n_tokens; ++t) {
			if (input_ids[t] < 0 ||
			    static_cast<uint32_t>(input_ids[t]) >= cfg_.n_token) {
				set_err(err, "Kokoro input token ID out of range");
				return -EINVAL;
			}
		}

		@autoreleasepool {
			const uint32_t T = n_tokens;
			const uint32_t S = cfg_.style_dim;
			const uint32_t E_b = cfg_.plbert.embedding_size;
			const uint32_t H_b = cfg_.plbert.hidden_size;
			const uint32_t n_heads = cfg_.plbert.num_attention_heads;
			const uint32_t hd = H_b / n_heads;
			const uint32_t H = cfg_.hidden_dim;
			const uint32_t M = cfg_.decoder_mid_dim();
			const uint32_t dim_in = cfg_.dim_in;
			const uint32_t up_init = cfg_.decoder_final_dim();

			int rc = ensure_phase1_scratch(T);
			if (rc != 0) {
				set_err(err, "failed to allocate Metal Kokoro phase 1 scratch");
				return rc;
			}

			std::memcpy([p1_ids_ contents], input_ids,
			            static_cast<size_t>(T) * sizeof(int32_t));
			std::memcpy([p1_s_dec_ contents], ref_style,
			            static_cast<size_t>(S) * sizeof(float));
			std::memcpy([p1_s_pred_ contents], ref_style + S,
			            static_cast<size_t>(S) * sizeof(float));

			Cmd cmd(queue_);
			id<MTLComputeCommandEncoder> enc = cmd.begin();
			if (enc == nil) {
				set_err(err, "failed to create Metal command encoder");
				return -EIO;
			}

			/* ---- 1. CustomAlbert ---- */
			dispatch_bert_embed(enc, p1_ids_, bert_word_emb_, bert_pos_emb_,
			                    bert_toktype_emb_, p1_bert_h_, T, E_b);
			dispatch_ln_tc(enc, p1_bert_h_, bert_emb_ln_w_, bert_emb_ln_b_, p1_bert_h_,
			               T, E_b, 1e-12f);
			dispatch_linear(enc, p1_bert_h_, bert_map_in_, p1_h_b_, T, false);

			const float bert_scale = 1.0f / std::sqrt(static_cast<float>(hd));
			for (uint32_t l = 0u; l < cfg_.plbert.num_hidden_layers; ++l) {
				if (l > 0u && (l % 4u) == 0u) {
					cmd.flush();
					enc = cmd.begin();
					if (enc == nil) {
						set_err(err,
						        "failed to create Metal command encoder "
						        "for Kokoro PLBERT layers");
						return -EIO;
					}
				}
				dispatch_linear(enc, p1_h_b_, bert_q_, p1_q_, T, false);
				dispatch_linear(enc, p1_h_b_, bert_k_, p1_k_, T, false);
				dispatch_linear(enc, p1_h_b_, bert_v_, p1_v_, T, false);
				dispatch_bert_mha(enc, p1_q_, p1_k_, p1_v_, p1_attn_, T, n_heads,
				                  hd, bert_scale);
				dispatch_linear(enc, p1_attn_, bert_dense_, p1_h_b_, T, true);
				dispatch_ln_tc(enc, p1_h_b_, bert_attn_ln_w_, bert_attn_ln_b_,
				               p1_h_b_, T, H_b, 1e-12f);

				dispatch_linear(enc, p1_h_b_, bert_ffn_, p1_ffn_, T, false);
				dispatch_gelu_new(enc, p1_ffn_, T * cfg_.plbert.intermediate_size);
				dispatch_linear(enc, p1_ffn_, bert_ffn_out_, p1_h_b_, T, true);
				dispatch_ln_tc(enc, p1_h_b_, bert_full_ln_w_, bert_full_ln_b_,
				               p1_h_b_, T, H_b, 1e-12f);
			}

			dispatch_linear(enc, p1_h_b_, bert_encoder_, p1_tmp_, T, false);
			dispatch_transpose(enc, p1_tmp_, p1_d_en_, T, H);

			/* ---- 2. TextEncoder ---- */
			dispatch_tok_embed_ct(enc, p1_ids_, te_emb_, p1_t_cur_, T, H);
			const uint32_t te_pad = cfg_.text_encoder_kernel_size / 2u;
			for (uint32_t i = 0u; i < cfg_.n_layer; ++i) {
				dispatch_conv1d(enc, p1_t_cur_, te_cnn_[i], p1_tmp_, T, T, te_pad);
				dispatch_ln_ct(enc, p1_tmp_, te_ln_w_[i], te_ln_b_[i], p1_t_cur_, T,
				               H, 1e-5f);
				dispatch_leaky_relu(enc, p1_t_cur_, H * T, 0.2f);
			}
			dispatch_bilstm(enc, te_lstm_, p1_t_cur_, p1_t_en_, T, p1_tmp_, p1_xg_fwd_,
			                p1_xg_bwd_);

			/* ---- 3. ProsodyPredictor (duration branch) ---- */
			id<MTLBuffer> cur_d = p1_d_en_;
			id<MTLBuffer> alt_d = p1_d_enc_;
			for (uint32_t i = 0u; i < 3u; ++i) {
				dispatch_concat_style(enc, cur_d, p1_s_pred_, p1_xs_, H, S, T);
				dispatch_bilstm(enc, dur_lstms_[i], p1_xs_, alt_d, T, p1_tmp_,
				                p1_xg_fwd_, p1_xg_bwd_);
				dispatch_linear(enc, p1_s_pred_, dur_adaln_[i].fc, p1_gb_, 1u,
				                false);
				dispatch_adaln_ct(enc, alt_d, p1_gb_, alt_d, H, T, 1e-5f);
				std::swap(cur_d, alt_d);
			}
			/* Copy final d_enc to p1_d_enc_ if cur_d is p1_d_en_. */
			if (cur_d != p1_d_enc_) {
				dispatch_copy_offset(enc, cur_d, p1_d_enc_, H * T, 0u);
			}

			dispatch_concat_style(enc, p1_d_enc_, p1_s_pred_, p1_xs_, H, S, T);
			dispatch_bilstm(enc, pred_lstm_, p1_xs_, p1_tmp_, T, p1_t_cur_, p1_xg_fwd_,
			                p1_xg_bwd_);
			dispatch_transpose(enc, p1_tmp_, p1_t_cur_, H, T);
			dispatch_linear(enc, p1_t_cur_, dur_proj_, p1_dur_logits_, T, false);

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Kokoro phase 1 command buffer failed");
				return rc;
			}

			/* Compute pred_dur and hard alignment map on host. */
			const float *logits_ptr =
				static_cast<const float *>([p1_dur_logits_ contents]);
			std::vector<uint32_t> pred_dur(T, 1u);
			uint32_t t_aln = 0u;
			for (uint32_t t = 0u; t < T; ++t) {
				const float *row =
					logits_ptr + static_cast<size_t>(t) * cfg_.max_dur;
				double sum_sig = 0.0;
				for (uint32_t m = 0u; m < cfg_.max_dur; ++m) {
					const double z = static_cast<double>(row[m]);
					sum_sig += (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z)))
					                      : (std::exp(z) / (1.0 + std::exp(z)));
				}
				const long d = std::lround(sum_sig / static_cast<double>(speed));
				const uint32_t dc =
					static_cast<uint32_t>(std::clamp<long>(d, 1L, 100L));
				pred_dur[t] = dc;
				t_aln += dc;
			}
			rc = ensure_phase2_scratch(t_aln);
			if (rc != 0) {
				set_err(err, "failed to allocate Metal Kokoro phase 2 scratch");
				return rc;
			}

			uint32_t *aln_ptr = static_cast<uint32_t *>([p2_align_map_ contents]);
			uint32_t u_pos = 0u;
			for (uint32_t t = 0u; t < T; ++t) {
				for (uint32_t r = 0u; r < pred_dur[t]; ++r)
					aln_ptr[u_pos++] = t;
			}

			/* Pre-generate source noise if non-deterministic. */
			uint32_t prod_ups = 1u;
			for (uint32_t r : cfg_.istftnet.upsample_rates)
				prod_ups *= r;
			const uint32_t upp = prod_ups * cfg_.istftnet.gen_istft_hop_size;
			const uint32_t t_f0_curve = t_aln * 2u;
			const uint32_t l_audio = t_f0_curve * upp;
			if (!zero_noise) {
				std::seed_seq seq{0x4b4f4b4fu, static_cast<uint32_t>(noise_seed),
				                  static_cast<uint32_t>(noise_seed >> 32u)};
				std::mt19937 rng(seq);
				std::normal_distribution<float> norm_dist(0.0f, 1.0f);
				float *np = static_cast<float *>([p2_noise_ contents]);
				const size_t n_tot = static_cast<size_t>(l_audio) * kHarmonics;
				for (size_t i = 0u; i < n_tot; ++i)
					np[i] = norm_dist(rng);
			}

			/* ---- Phase 2: Alignment -> Curves -> Decoder -> Generator -> iSTFT ---- */
			enc = cmd.begin();
			if (enc == nil) {
				set_err(err, "failed to create Metal command encoder for Kokoro "
				             "phase 2");
				return -EIO;
			}

			dispatch_align_gather(enc, p1_d_enc_, p1_t_en_, p2_align_map_, p2_en_aln_,
			                      p2_asr_aln_, H, T, t_aln);
			dispatch_concat_style(enc, p2_en_aln_, p1_s_pred_, p2_shared_in_, H, S,
			                      t_aln);
			dispatch_bilstm(enc, pred_shared_, p2_shared_in_, p2_shared_out_, t_aln,
			                p2_a_, p2_xg_fwd_, p2_xg_bwd_);

			auto run_curve_branch = [&](const DevAdainResBlk blks[3],
			                            const DevConv1d &proj,
			                            id<MTLBuffer> out_curve) {
				uint32_t t_c = t_aln;
				dispatch_adain_res_blk(enc, blks[0], p1_s_pred_, p2_shared_out_,
				                       p2_cur_, t_c);
				dispatch_adain_res_blk(enc, blks[1], p1_s_pred_, p2_cur_, p2_alt_,
				                       t_c);
				t_c *= 2u;
				dispatch_adain_res_blk(enc, blks[2], p1_s_pred_, p2_alt_, p2_cur_,
				                       t_c);
				dispatch_conv1d(enc, p2_cur_, proj, out_curve, t_c, t_c, 0u);
			};

			run_curve_branch(f0_blks_, f0_proj_, p2_f0_curve_);
			run_curve_branch(n_blks_, n_proj_, p2_n_curve_);

			/* Decoder */
			dispatch_conv1d(enc, p2_f0_curve_, dec_f0_conv_, p2_f0_dec_, t_f0_curve,
			                t_aln, 1u);
			dispatch_conv1d(enc, p2_n_curve_, dec_n_conv_, p2_n_dec_, t_f0_curve, t_aln,
			                1u);
			dispatch_conv1d(enc, p2_asr_aln_, dec_asr_res_, p2_asr_res_, t_aln, t_aln,
			                0u);

			dispatch_copy_offset(enc, p2_asr_aln_, p2_cur_, H * t_aln, 0u);
			dispatch_copy_offset(enc, p2_f0_dec_, p2_cur_, t_aln, H * t_aln);
			dispatch_copy_offset(enc, p2_n_dec_, p2_cur_, t_aln, (H + 1u) * t_aln);
			dispatch_adain_res_blk(enc, dec_encode_, p1_s_dec_, p2_cur_, p2_dec_x_,
			                       t_aln);

			uint32_t t_dec = t_aln;
			for (uint32_t b = 0u; b < 4u; ++b) {
				dispatch_copy_offset(enc, p2_dec_x_, p2_cur_, M * t_dec, 0u);
				dispatch_copy_offset(enc, p2_asr_res_, p2_cur_, dim_in * t_dec,
				                     M * t_dec);
				dispatch_copy_offset(enc, p2_f0_dec_, p2_cur_, t_dec,
				                     (M + dim_in) * t_dec);
				dispatch_copy_offset(enc, p2_n_dec_, p2_cur_, t_dec,
				                     (M + dim_in + 1u) * t_dec);
				dispatch_adain_res_blk(enc, dec_decode_[b], p1_s_dec_, p2_cur_,
				                       p2_dec_x_, t_dec);
				if (dec_decode_[b].upsample)
					t_dec *= 2u;
			}

			/* Generator source module + STFT */
			const uint32_t n_fft = cfg_.istftnet.gen_istft_n_fft;
			const uint32_t hop = cfg_.istftnet.gen_istft_hop_size;
			const uint32_t t_har = (l_audio + 2u * (n_fft / 2u) - n_fft) / hop + 1u;

			dispatch_sinegen_phase(enc, p2_f0_curve_, p2_phase_start_, t_f0_curve, upp,
			                       cfg_.output_sample_rate);
			dispatch_sinegen(enc, p2_f0_curve_, p2_phase_start_, p2_noise_,
			                 gen_source_linear_, p2_sine_merged_, t_f0_curve, upp,
			                 cfg_.output_sample_rate, !zero_noise);
			dispatch_stft_reflect(enc, p2_sine_merged_, p2_har_source_, l_audio, n_fft,
			                      hop, t_har);

			/* Generator upsample + AdaINResBlock1 stages */
			uint32_t t_gx = t_dec;
			uint32_t ch_cur = up_init;
			const size_t n_ups = cfg_.istftnet.upsample_rates.size();
			const size_t n_res_k = cfg_.istftnet.resblock_kernel_sizes.size();

			for (size_t i = 0u; i < n_ups; ++i) {
				cmd.flush();
				enc = cmd.begin();
				if (enc == nil) {
					set_err(err, "failed to create Metal command encoder for "
					             "Kokoro generator stage");
					return -EIO;
				}

				dispatch_leaky_relu(enc, p2_dec_x_, ch_cur * t_gx, 0.1f);
				const uint32_t u_rate = cfg_.istftnet.upsample_rates[i];
				const uint32_t u_kern = cfg_.istftnet.upsample_kernel_sizes[i];
				const uint32_t u_pad = (u_kern - u_rate) / 2u;
				const uint32_t t_up = t_gx * u_rate;
				dispatch_conv_t1d(enc, p2_dec_x_, gen_ups_[i], p2_cur_, t_gx, t_up,
				                  u_pad, 1u);
				ch_cur >>= 1u;
				t_gx = t_up;

				if (i + 1u == n_ups) {
					dispatch_reflect_pad1_left(enc, p2_cur_, p2_dec_x_, ch_cur,
					                           t_gx, t_gx + 1u);
					t_gx += 1u;
				} else {
					dispatch_copy_offset(enc, p2_cur_, p2_dec_x_, ch_cur * t_gx,
					                     0u);
				}

				const DevConv1d &nc = gen_noise_convs_[i];
				const uint32_t nc_pad =
					(nc.kernel_size > 1u)
						? (nc.kernel_size / 2u - nc.stride / 2u)
						: 0u;
				const uint32_t k_eff = (nc.kernel_size - 1u) * nc.dilation + 1u;
				const uint32_t t_src =
					(t_har + 2u * nc_pad - k_eff) / nc.stride + 1u;
				dispatch_conv1d(enc, p2_har_source_, nc, p2_cur_, t_har, t_src,
				                nc_pad);
				dispatch_adain_resblock1(enc, gen_noise_res_[i], p1_s_dec_, p2_cur_,
				                         t_src);

				const uint32_t t_add = std::min(t_gx, t_src);
				dispatch_add_prefix(enc, p2_cur_, p2_dec_x_, ch_cur, t_gx, t_src,
				                    t_add);

				const float inv_r = 1.0f / static_cast<float>(n_res_k);
				const uint32_t rb_elems = ch_cur * t_gx;
				for (size_t j = 0u; j < n_res_k; ++j) {
					dispatch_copy_offset(enc, p2_dec_x_, p2_cur_, rb_elems, 0u);
					dispatch_adain_resblock1(enc,
					                         gen_resblocks_[i * n_res_k + j],
					                         p1_s_dec_, p2_cur_, t_gx);
					dispatch_scale_add(enc, p2_cur_, p2_xs_sum_, rb_elems,
					                   inv_r, (j == 0u) ? 0.0f : 1.0f);
				}
				dispatch_copy_offset(enc, p2_xs_sum_, p2_dec_x_, rb_elems, 0u);
			}

			dispatch_leaky_relu(enc, p2_dec_x_, ch_cur * t_gx, 0.01f);
			const uint32_t t_post = t_gx;
			dispatch_conv1d(enc, p2_dec_x_, gen_conv_post_, p2_cur_, t_gx, t_post, 3u);

			const uint32_t pad = n_fft / 2u;
			const uint32_t l_pad = (t_post > 0u) ? ((t_post - 1u) * hop + n_fft) : 0u;
			if (t_post == 0u || l_pad <= 2u * pad) {
				rc = cmd.finish();
				out_pcm_24k.clear();
				return rc;
			}
			const uint32_t out_len = l_pad - 2u * pad;
			if ([p2_pcm_ length] < static_cast<uint64_t>(out_len) * sizeof(float)) {
				set_err(err, "Kokoro iSTFT output exceeds PCM scratch buffer");
				cmd.finish();
				return -EINVAL;
			}
			dispatch_istft_ola(enc, p2_cur_, p2_pcm_, t_post, n_fft, hop, out_len);

			rc = cmd.finish();
			if (rc != 0) {
				set_err(err, "Metal Kokoro phase 2 command buffer failed");
				return rc;
			}

			out_pcm_24k.resize(out_len);
			std::memcpy(out_pcm_24k.data(), [p2_pcm_ contents],
			            static_cast<size_t>(out_len) * sizeof(float));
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
			             "MetalKokoroBackend: compiling embedded kernels failed: %s\n",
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
			std::fprintf(stderr, "MetalKokoroBackend: kernel '%s' not found\n", name);
			return nil;
		}
		NSError *nserr = nil;
		id<MTLComputePipelineState> pso =
			[device_ newComputePipelineStateWithFunction:fn error:&nserr];
		[fn release];
		if (pso == nil) {
			std::fprintf(stderr, "MetalKokoroBackend: PSO '%s' failed: %s\n", name,
			             nserr != nil ? [[nserr localizedDescription] UTF8String]
			                          : "unknown error");
		}
		return pso;
	}

	int build_pipelines()
	{
		struct Spec {
			const char *name;
			id<MTLComputePipelineState> KokoroPsos::*slot;
		};
		const Spec specs[] = {
			{"tts_gemm_f32", &KokoroPsos::gemm_f32},
			{"tts_gemv_f32", &KokoroPsos::gemv_f32},
			{"tts_transpose_f32", &KokoroPsos::transpose},
			{"kokoro_gelu_new_f32", &KokoroPsos::gelu_new},
			{"tts_res_add_f32", &KokoroPsos::res_add},
			{"snac_conv1d_f32", &KokoroPsos::conv1d},
			{"snac_conv_transpose1d_f32", &KokoroPsos::conv_t1d},
			{"snac_snake1d_f32", &KokoroPsos::snake1d},
			{"kokoro_bert_embed_f32", &KokoroPsos::bert_embed},
			{"kokoro_layernorm_tc_f32", &KokoroPsos::ln_tc},
			{"kokoro_layernorm_ct_f32", &KokoroPsos::ln_ct},
			{"kokoro_bert_mha_f32", &KokoroPsos::bert_mha},
			{"kokoro_token_embed_ct_f32", &KokoroPsos::tok_embed_ct},
			{"kokoro_leaky_relu_f32", &KokoroPsos::leaky_relu},
			{"kokoro_concat_style_f32", &KokoroPsos::concat_style},
			{"kokoro_bilstm_step_f32", &KokoroPsos::bilstm},
			{"kokoro_adaln_ct_f32", &KokoroPsos::adaln_ct},
			{"kokoro_adain1d_f32", &KokoroPsos::adain1d},
			{"kokoro_align_gather_f32", &KokoroPsos::align_gather},
			{"kokoro_upsample_nearest2_f32", &KokoroPsos::upsample_n2},
			{"kokoro_scale_add_f32", &KokoroPsos::scale_add},
			{"kokoro_copy_offset_f32", &KokoroPsos::copy_offset},
			{"kokoro_sinegen_phase_f32", &KokoroPsos::sinegen_phase},
			{"kokoro_sinegen_f32", &KokoroPsos::sinegen},
			{"kokoro_stft_reflect_f32", &KokoroPsos::stft_reflect},
			{"kokoro_reflect_pad1_left_f32", &KokoroPsos::reflect_pad1},
			{"kokoro_add_prefix_f32", &KokoroPsos::add_prefix},
			{"kokoro_istft_overlap_add_f32", &KokoroPsos::istft_ola},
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

	int upload_linear(const HostLinear &src, DevLinear &dst)
	{
		dst.out_dim = src.out_dim;
		dst.in_dim = src.in_dim;
		int rc = upload_f32(src.weight, dst.w);
		if (rc == 0)
			rc = upload_f32(src.bias, dst.b);
		return rc;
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

	int upload_bilstm(const HostBiLstm &src, DevBiLstm &dst)
	{
		auto up_dir = [&](const HostBiLstmDir &hd, DevBiLstmDir &dd) -> int {
			dd.input_dim = hd.input_dim;
			dd.hidden_dim = hd.hidden_dim;
			HostLinear ih;
			ih.out_dim = 4u * hd.hidden_dim;
			ih.in_dim = hd.input_dim;
			ih.weight = hd.w_ih;
			ih.bias = hd.bias;
			int rc = upload_linear(ih, dd.ih);
			if (rc == 0)
				rc = upload_f32(hd.w_hh, dd.w_hh);
			return rc;
		};
		int rc = up_dir(src.fwd, dst.fwd);
		if (rc == 0)
			rc = up_dir(src.bwd, dst.bwd);
		return rc;
	}

	int upload_adain_res_blk(const HostAdainResBlk &src, DevAdainResBlk &dst)
	{
		dst.has_conv1x1 = src.has_conv1x1;
		dst.upsample = src.upsample;
		dst.dim_in = src.dim_in;
		dst.dim_out = src.dim_out;
		dst.norm1.dim = src.norm1.dim;
		dst.norm2.dim = src.norm2.dim;
		int rc = upload_linear(src.norm1.fc, dst.norm1.fc);
		if (rc == 0)
			rc = upload_linear(src.norm2.fc, dst.norm2.fc);
		if (rc == 0)
			rc = upload_conv1d(src.conv1, dst.conv1);
		if (rc == 0)
			rc = upload_conv1d(src.conv2, dst.conv2);
		if (rc == 0 && src.has_conv1x1)
			rc = upload_conv1d(src.conv1x1, dst.conv1x1);
		if (rc == 0 && src.upsample)
			rc = upload_conv_t1d(src.pool, dst.pool);
		return rc;
	}

	int upload_adain_resblock1(const HostAdaINResBlock1 &src, DevAdaINResBlock1 &dst)
	{
		dst.channels = src.channels;
		for (uint32_t m = 0u; m < 3u; ++m) {
			dst.adain1[m].dim = src.adain1[m].dim;
			dst.adain2[m].dim = src.adain2[m].dim;
			int rc = upload_conv1d(src.convs1[m], dst.convs1[m]);
			if (rc == 0)
				rc = upload_conv1d(src.convs2[m], dst.convs2[m]);
			if (rc == 0)
				rc = upload_linear(src.adain1[m].fc, dst.adain1[m].fc);
			if (rc == 0)
				rc = upload_linear(src.adain2[m].fc, dst.adain2[m].fc);
			if (rc == 0)
				rc = upload_f32(src.alpha1[m], dst.alpha1[m]);
			if (rc == 0)
				rc = upload_f32(src.alpha2[m], dst.alpha2[m]);
			if (rc != 0)
				return rc;
		}
		return 0;
	}

	int ensure_phase1_scratch(uint32_t n_tokens)
	{
		if (n_tokens <= cap_p1_tokens_)
			return 0;

		const uint32_t alloc_t = std::max<uint32_t>(n_tokens, 16u);
		const uint64_t t = alloc_t;
		const uint64_t E_b = cfg_.plbert.embedding_size;
		const uint64_t H_b = cfg_.plbert.hidden_size;
		const uint64_t I_b = cfg_.plbert.intermediate_size;
		const uint64_t H = cfg_.hidden_dim;
		const uint64_t S = cfg_.style_dim;
		const uint64_t g4 = 2u * H; /* 4 * (H / 2) */

		const NSUInteger max_buf_len = [device_ maxBufferLength];
		size_t ids_b = 0u, s_b = 0u, bh_b = 0u, hb_b = 0u, ffn_b = 0u;
		size_t ht_b = 0u, xs_b = 0u, xg_b = 0u, gb_b = 0u, dur_b = 0u;
		const uint64_t tmp_elems = std::max(t * H, t * (H + S));
		if (!checked_buf_bytes(t, sizeof(int32_t), max_buf_len, ids_b) ||
		    !checked_buf_bytes(S, sizeof(float), max_buf_len, s_b) ||
		    !checked_buf_bytes(t * E_b, sizeof(float), max_buf_len, bh_b) ||
		    !checked_buf_bytes(t * H_b, sizeof(float), max_buf_len, hb_b) ||
		    !checked_buf_bytes(t * I_b, sizeof(float), max_buf_len, ffn_b) ||
		    !checked_buf_bytes(tmp_elems, sizeof(float), max_buf_len, ht_b) ||
		    !checked_buf_bytes(t * (H + S), sizeof(float), max_buf_len, xs_b) ||
		    !checked_buf_bytes(t * g4, sizeof(float), max_buf_len, xg_b) ||
		    !checked_buf_bytes(2u * H, sizeof(float), max_buf_len, gb_b) ||
		    !checked_buf_bytes(t * cfg_.max_dur, sizeof(float), max_buf_len, dur_b)) {
			return -EINVAL;
		}

		release_phase1_scratch();
		p1_ids_ = new_shared(ids_b);
		p1_s_dec_ = new_shared(s_b);
		p1_s_pred_ = new_shared(s_b);
		p1_bert_h_ = new_shared(bh_b);
		p1_h_b_ = new_shared(hb_b);
		p1_q_ = new_shared(hb_b);
		p1_k_ = new_shared(hb_b);
		p1_v_ = new_shared(hb_b);
		p1_attn_ = new_shared(hb_b);
		p1_ffn_ = new_shared(ffn_b);
		p1_d_en_ = new_shared(ht_b);
		p1_t_cur_ = new_shared(ht_b);
		p1_t_en_ = new_shared(ht_b);
		p1_d_enc_ = new_shared(ht_b);
		p1_tmp_ = new_shared(ht_b);
		p1_xs_ = new_shared(xs_b);
		p1_xg_fwd_ = new_shared(xg_b);
		p1_xg_bwd_ = new_shared(xg_b);
		p1_gb_ = new_shared(gb_b);
		p1_dur_logits_ = new_shared(dur_b);

		id<MTLBuffer> bufs[] = {
			p1_ids_,  p1_s_dec_,  p1_s_pred_, p1_bert_h_, p1_h_b_,
			p1_q_,    p1_k_,      p1_v_,      p1_attn_,   p1_ffn_,
			p1_d_en_, p1_t_cur_,  p1_t_en_,   p1_d_enc_,  p1_tmp_,
			p1_xs_,   p1_xg_fwd_, p1_xg_bwd_, p1_gb_,     p1_dur_logits_,
		};
		for (id<MTLBuffer> b : bufs) {
			if (b == nil) {
				release_phase1_scratch();
				return -ENOMEM;
			}
		}
		cap_p1_tokens_ = alloc_t;
		return 0;
	}

	int ensure_phase2_scratch(uint32_t t_aln)
	{
		if (t_aln <= cap_p2_aln_)
			return 0;

		const uint32_t alloc_a = std::max<uint32_t>(t_aln, 16u);
		const uint64_t A = alloc_a;
		const uint64_t H = cfg_.hidden_dim;
		const uint64_t S = cfg_.style_dim;
		const uint64_t M = cfg_.decoder_mid_dim();
		const uint64_t dim_in = cfg_.dim_in;
		const uint64_t up_init = cfg_.decoder_final_dim();
		const uint64_t n_fft = cfg_.istftnet.gen_istft_n_fft;
		const uint64_t hop = cfg_.istftnet.gen_istft_hop_size;

		uint64_t prod_ups = 1u;
		for (uint32_t r : cfg_.istftnet.upsample_rates) {
			if (__builtin_mul_overflow(prod_ups, static_cast<uint64_t>(r), &prod_ups))
				return -EINVAL;
		}
		uint64_t upp = 0u;
		uint64_t t_f0 = 0u;
		uint64_t l_audio = 0u;
		if (__builtin_mul_overflow(prod_ups, hop, &upp) ||
		    __builtin_mul_overflow(A, uint64_t{2u}, &t_f0) ||
		    __builtin_mul_overflow(t_f0, upp, &l_audio)) {
			return -EINVAL;
		}
		const uint64_t t_har = (l_audio + 2u * (n_fft / 2u) - n_fft) / hop + 1u;
		const uint64_t har_ch = n_fft + 2u;

		uint64_t max_stage = std::max<uint64_t>(cfg_.decoder_block_in_dim() * t_f0,
		                                        std::max(up_init * t_f0, har_ch * t_har));
		uint64_t max_dec_x = std::max<uint64_t>(M * t_f0, up_init * t_f0);
		uint64_t max_ch =
			std::max<uint64_t>({H, uint64_t{cfg_.decoder_block_in_dim()}, up_init});
		uint64_t t_gx = t_f0;
		uint64_t ch_cur = up_init;
		for (size_t i = 0u; i < cfg_.istftnet.upsample_rates.size(); ++i) {
			if (__builtin_mul_overflow(
				    t_gx, static_cast<uint64_t>(cfg_.istftnet.upsample_rates[i]),
				    &t_gx)) {
				return -EINVAL;
			}
			ch_cur >>= 1u;
			const uint64_t t_pad = t_gx + 1u;
			uint64_t stage_e = 0u;
			if (__builtin_mul_overflow(ch_cur, t_pad, &stage_e))
				return -EINVAL;
			max_stage = std::max(max_stage, stage_e);
			max_dec_x = std::max(max_dec_x, stage_e);
			max_ch = std::max(max_ch, ch_cur);
		}
		max_stage = std::max(max_stage, har_ch * (t_gx + 1u));

		const NSUInteger max_buf_len = [device_ maxBufferLength];
		size_t map_b = 0u, h_aln_b = 0u, sin_b = 0u, xg_b = 0u, f0_b = 0u;
		size_t f0_d_b = 0u, asr_r_b = 0u, dec_x_b = 0u, stg_b = 0u, gb_b = 0u;
		size_t noise_b = 0u, ph_b = 0u, sm_b = 0u, har_b = 0u, pcm_b = 0u;
		if (!checked_buf_bytes(A, sizeof(uint32_t), max_buf_len, map_b) ||
		    !checked_buf_bytes(H * A, sizeof(float), max_buf_len, h_aln_b) ||
		    !checked_buf_bytes((H + S) * A, sizeof(float), max_buf_len, sin_b) ||
		    !checked_buf_bytes(2u * H * A, sizeof(float), max_buf_len, xg_b) ||
		    !checked_buf_bytes(t_f0, sizeof(float), max_buf_len, f0_b) ||
		    !checked_buf_bytes(A, sizeof(float), max_buf_len, f0_d_b) ||
		    !checked_buf_bytes(dim_in * A, sizeof(float), max_buf_len, asr_r_b) ||
		    !checked_buf_bytes(max_dec_x, sizeof(float), max_buf_len, dec_x_b) ||
		    !checked_buf_bytes(max_stage, sizeof(float), max_buf_len, stg_b) ||
		    !checked_buf_bytes(2u * max_ch, sizeof(float), max_buf_len, gb_b) ||
		    !checked_buf_bytes(l_audio * kHarmonics, sizeof(float), max_buf_len, noise_b) ||
		    !checked_buf_bytes(t_f0 * kHarmonics * 2u, sizeof(float), max_buf_len, ph_b) ||
		    !checked_buf_bytes(l_audio, sizeof(float), max_buf_len, sm_b) ||
		    !checked_buf_bytes(har_ch * t_har, sizeof(float), max_buf_len, har_b) ||
		    !checked_buf_bytes(l_audio, sizeof(float), max_buf_len, pcm_b)) {
			return -EINVAL;
		}

		release_phase2_scratch();
		p2_align_map_ = new_shared(map_b);
		p2_en_aln_ = new_shared(h_aln_b);
		p2_asr_aln_ = new_shared(h_aln_b);
		p2_shared_in_ = new_shared(sin_b);
		p2_shared_out_ = new_shared(h_aln_b);
		p2_xg_fwd_ = new_shared(xg_b);
		p2_xg_bwd_ = new_shared(xg_b);
		p2_f0_curve_ = new_shared(f0_b);
		p2_n_curve_ = new_shared(f0_b);
		p2_f0_dec_ = new_shared(f0_d_b);
		p2_n_dec_ = new_shared(f0_d_b);
		p2_asr_res_ = new_shared(asr_r_b);
		p2_dec_x_ = new_shared(dec_x_b);
		p2_xs_sum_ = new_shared(dec_x_b);
		p2_cur_ = new_shared(stg_b);
		p2_alt_ = new_shared(stg_b);
		p2_a_ = new_shared(stg_b);
		p2_b_ = new_shared(stg_b);
		p2_c_ = new_shared(stg_b);
		p2_gb_ = new_shared(gb_b);
		p2_noise_ = new_shared(noise_b);
		p2_phase_start_ = new_shared(ph_b);
		p2_sine_merged_ = new_shared(sm_b);
		p2_har_source_ = new_shared(har_b);
		p2_pcm_ = new_shared(pcm_b);

		id<MTLBuffer> bufs[] = {
			p2_align_map_,  p2_en_aln_,      p2_asr_aln_,     p2_shared_in_,
			p2_shared_out_, p2_xg_fwd_,      p2_xg_bwd_,      p2_f0_curve_,
			p2_n_curve_,    p2_f0_dec_,      p2_n_dec_,       p2_asr_res_,
			p2_dec_x_,      p2_xs_sum_,      p2_cur_,         p2_alt_,
			p2_a_,          p2_b_,           p2_c_,           p2_gb_,
			p2_noise_,      p2_phase_start_, p2_sine_merged_, p2_har_source_,
			p2_pcm_,
		};
		for (id<MTLBuffer> b : bufs) {
			if (b == nil) {
				release_phase2_scratch();
				return -ENOMEM;
			}
		}
		cap_p2_aln_ = alloc_a;
		return 0;
	}

	void release_phase1_scratch()
	{
		id<MTLBuffer> *bufs[] = {
			&p1_ids_,  &p1_s_dec_,  &p1_s_pred_, &p1_bert_h_, &p1_h_b_,
			&p1_q_,    &p1_k_,      &p1_v_,      &p1_attn_,   &p1_ffn_,
			&p1_d_en_, &p1_t_cur_,  &p1_t_en_,   &p1_d_enc_,  &p1_tmp_,
			&p1_xs_,   &p1_xg_fwd_, &p1_xg_bwd_, &p1_gb_,     &p1_dur_logits_,
		};
		for (auto *b : bufs)
			release_buf(*b);
		cap_p1_tokens_ = 0u;
	}

	void release_phase2_scratch()
	{
		id<MTLBuffer> *bufs[] = {
			&p2_align_map_,  &p2_en_aln_,      &p2_asr_aln_,     &p2_shared_in_,
			&p2_shared_out_, &p2_xg_fwd_,      &p2_xg_bwd_,      &p2_f0_curve_,
			&p2_n_curve_,    &p2_f0_dec_,      &p2_n_dec_,       &p2_asr_res_,
			&p2_dec_x_,      &p2_xs_sum_,      &p2_cur_,         &p2_alt_,
			&p2_a_,          &p2_b_,           &p2_c_,           &p2_gb_,
			&p2_noise_,      &p2_phase_start_, &p2_sine_merged_, &p2_har_source_,
			&p2_pcm_,
		};
		for (auto *b : bufs)
			release_buf(*b);
		cap_p2_aln_ = 0u;
	}

	void unload()
	{
		@autoreleasepool {
			release_phase1_scratch();
			release_phase2_scratch();

			release_buf(bert_word_emb_);
			release_buf(bert_pos_emb_);
			release_buf(bert_toktype_emb_);
			release_buf(bert_emb_ln_w_);
			release_buf(bert_emb_ln_b_);
			release_linear(bert_map_in_);
			release_linear(bert_q_);
			release_linear(bert_k_);
			release_linear(bert_v_);
			release_linear(bert_dense_);
			release_buf(bert_attn_ln_w_);
			release_buf(bert_attn_ln_b_);
			release_linear(bert_ffn_);
			release_linear(bert_ffn_out_);
			release_buf(bert_full_ln_w_);
			release_buf(bert_full_ln_b_);
			release_linear(bert_encoder_);

			release_buf(te_emb_);
			for (auto &c : te_cnn_)
				release_conv1d(c);
			te_cnn_.clear();
			for (auto &w : te_ln_w_)
				release_buf(w);
			te_ln_w_.clear();
			for (auto &b : te_ln_b_)
				release_buf(b);
			te_ln_b_.clear();
			release_bilstm(te_lstm_);

			for (uint32_t i = 0u; i < 3u; ++i) {
				release_bilstm(dur_lstms_[i]);
				release_linear(dur_adaln_[i].fc);
			}
			release_bilstm(pred_lstm_);
			release_linear(dur_proj_);
			release_bilstm(pred_shared_);
			for (uint32_t i = 0u; i < 3u; ++i) {
				release_adain_res_blk(f0_blks_[i]);
				release_adain_res_blk(n_blks_[i]);
			}
			release_conv1d(f0_proj_);
			release_conv1d(n_proj_);

			release_conv1d(dec_f0_conv_);
			release_conv1d(dec_n_conv_);
			release_conv1d(dec_asr_res_);
			release_adain_res_blk(dec_encode_);
			for (uint32_t i = 0u; i < 4u; ++i)
				release_adain_res_blk(dec_decode_[i]);

			release_linear(gen_source_linear_);
			for (auto &u : gen_ups_)
				release_conv_t1d(u);
			gen_ups_.clear();
			for (auto &c : gen_noise_convs_)
				release_conv1d(c);
			gen_noise_convs_.clear();
			for (auto &rb : gen_noise_res_)
				release_adain_resblock1(rb);
			gen_noise_res_.clear();
			for (auto &rb : gen_resblocks_)
				release_adain_resblock1(rb);
			gen_resblocks_.clear();
			release_conv1d(gen_conv_post_);
			release_buf(stft_win_);
			release_buf(stft_tw_);
		}
		ready_ = false;
	}

	void shutdown()
	{
		@autoreleasepool {
			id<MTLComputePipelineState> *all[] = {
				&psos_.gemm_f32,     &psos_.gemv_f32,      &psos_.transpose,
				&psos_.gelu_new,     &psos_.res_add,       &psos_.conv1d,
				&psos_.conv_t1d,     &psos_.snake1d,       &psos_.bert_embed,
				&psos_.ln_tc,        &psos_.ln_ct,         &psos_.bert_mha,
				&psos_.tok_embed_ct, &psos_.leaky_relu,    &psos_.concat_style,
				&psos_.bilstm,       &psos_.adaln_ct,      &psos_.adain1d,
				&psos_.align_gather, &psos_.upsample_n2,   &psos_.scale_add,
				&psos_.copy_offset,  &psos_.sinegen_phase, &psos_.sinegen,
				&psos_.stft_reflect, &psos_.reflect_pad1,  &psos_.add_prefix,
				&psos_.istft_ola,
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

	void dispatch_linear(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> A, const DevLinear &W,
	                     id<MTLBuffer> C, uint32_t M, bool add_res) const
	{
		TtsGemmParams p{M,  W.out_dim, W.in_dim, W.b != nil ? 1u : 0u, add_res ? 1u : 0u,
		                0u, 0u,        0u};
		const bool use_gemm = (M >= kGemmMinM);
		[enc setComputePipelineState:(use_gemm ? psos_.gemm_f32 : psos_.gemv_f32)];
		[enc setBuffer:A offset:0 atIndex:0];
		[enc setBuffer:W.w offset:0 atIndex:1];
		[enc setBuffer:(W.b != nil ? W.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:C offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		if (use_gemm) {
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 31u) / 32u,
			                                      (M + 31u) / 32u, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		} else {
			[enc dispatchThreadgroups:MTLSizeMake((W.out_dim + 3u) / 4u, M, 1u)
				threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
		}
	}

	void dispatch_transpose(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                        id<MTLBuffer> out, uint32_t rows, uint32_t cols) const
	{
		TtsTransposeParams p{rows, cols, 0u, 0u};
		[enc setComputePipelineState:psos_.transpose];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:out offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((cols + 15u) / 16u, (rows + 15u) / 16u, 1u)
			threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
	}

	void dispatch_gelu_new(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
	                       uint32_t count) const
	{
		TtsElemParams p{count, 0u, 0u, 0u};
		[enc setComputePipelineState:psos_.gelu_new];
		[enc setBuffer:data offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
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
	                       uint32_t out_len, uint32_t pad, uint32_t groups) const
	{
		const uint32_t total_outc = c.out_channels * groups;
		SnacConvTranspose1dParams p{
			in_len,   out_len, c.in_channels, c.out_channels,       c.kernel_size,
			c.stride, pad,     groups,        c.b != nil ? 1u : 0u, 0u,
			0u,       0u,
		};
		[enc setComputePipelineState:psos_.conv_t1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:c.w offset:0 atIndex:1];
		[enc setBuffer:(c.b != nil ? c.b : dummy_) offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, total_outc, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_snake1d(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in,
	                      id<MTLBuffer> alpha, id<MTLBuffer> out, uint32_t channels,
	                      uint32_t len) const
	{
		SnacSnake1dParams p{channels, len, 0.0f, 0u};
		[enc setComputePipelineState:psos_.snake1d];
		[enc setBuffer:in offset:0 atIndex:0];
		[enc setBuffer:alpha offset:0 atIndex:1];
		[enc setBuffer:out offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_bert_embed(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> ids,
	                         id<MTLBuffer> word_emb, id<MTLBuffer> pos_emb,
	                         id<MTLBuffer> toktype_emb, id<MTLBuffer> out_tc, uint32_t n_tok,
	                         uint32_t dim) const
	{
		KokoroEmbedParams p{n_tok, dim, 0u, 0u};
		const uint32_t total = n_tok * dim;
		[enc setComputePipelineState:psos_.bert_embed];
		[enc setBuffer:ids offset:0 atIndex:0];
		[enc setBuffer:word_emb offset:0 atIndex:1];
		[enc setBuffer:pos_emb offset:0 atIndex:2];
		[enc setBuffer:toktype_emb offset:0 atIndex:3];
		[enc setBuffer:out_tc offset:0 atIndex:4];
		[enc setBytes:&p length:sizeof(p) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_ln_tc(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in_tc, id<MTLBuffer> w,
	                    id<MTLBuffer> b, id<MTLBuffer> out_tc, uint32_t len, uint32_t channels,
	                    float eps) const
	{
		KokoroLayerNormParams p{len, channels, eps, 0u};
		[enc setComputePipelineState:psos_.ln_tc];
		[enc setBuffer:in_tc offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:b offset:0 atIndex:2];
		[enc setBuffer:out_tc offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(len, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_ln_ct(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in_ct, id<MTLBuffer> w,
	                    id<MTLBuffer> b, id<MTLBuffer> out_ct, uint32_t len, uint32_t channels,
	                    float eps) const
	{
		KokoroLayerNormParams p{len, channels, eps, 0u};
		[enc setComputePipelineState:psos_.ln_ct];
		[enc setBuffer:in_ct offset:0 atIndex:0];
		[enc setBuffer:w offset:0 atIndex:1];
		[enc setBuffer:b offset:0 atIndex:2];
		[enc setBuffer:out_ct offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(len, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_bert_mha(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> q, id<MTLBuffer> k,
	                       id<MTLBuffer> v, id<MTLBuffer> out, uint32_t n_tokens,
	                       uint32_t n_heads, uint32_t head_dim, float scale) const
	{
		KokoroMhaParams p{n_tokens, n_heads, head_dim, scale};
		[enc setComputePipelineState:psos_.bert_mha];
		[enc setBuffer:q offset:0 atIndex:0];
		[enc setBuffer:k offset:0 atIndex:1];
		[enc setBuffer:v offset:0 atIndex:2];
		[enc setBuffer:out offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake(n_heads, n_tokens, 1u)
			threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
	}

	void dispatch_tok_embed_ct(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> ids,
	                           id<MTLBuffer> emb, id<MTLBuffer> out_ct, uint32_t n_tok,
	                           uint32_t dim) const
	{
		KokoroEmbedParams p{n_tok, dim, 0u, 0u};
		[enc setComputePipelineState:psos_.tok_embed_ct];
		[enc setBuffer:ids offset:0 atIndex:0];
		[enc setBuffer:emb offset:0 atIndex:1];
		[enc setBuffer:out_ct offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((n_tok + 255u) / 256u, dim, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_leaky_relu(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> data,
	                         uint32_t count, float neg_slope) const
	{
		KokoroLeakyReluParams p{count, neg_slope, 0u, 0u};
		[enc setComputePipelineState:psos_.leaky_relu];
		[enc setBuffer:data offset:0 atIndex:0];
		[enc setBytes:&p length:sizeof(p) atIndex:1];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_concat_style(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in_ct,
	                           id<MTLBuffer> style, id<MTLBuffer> out_ct, uint32_t channels,
	                           uint32_t style_dim, uint32_t len) const
	{
		KokoroConcatStyleParams p{channels, style_dim, len, 0u};
		[enc setComputePipelineState:psos_.concat_style];
		[enc setBuffer:in_ct offset:0 atIndex:0];
		[enc setBuffer:style offset:0 atIndex:1];
		[enc setBuffer:out_ct offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake((len + 255u) / 256u, channels + style_dim, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_bilstm(id<MTLComputeCommandEncoder> enc, const DevBiLstm &bw,
	                     id<MTLBuffer> in_ct, id<MTLBuffer> out_ct, uint32_t len,
	                     id<MTLBuffer> in_tc_tmp, id<MTLBuffer> xg_fwd,
	                     id<MTLBuffer> xg_bwd) const
	{
		const uint32_t D = bw.fwd.input_dim;
		const uint32_t H = bw.fwd.hidden_dim;
		dispatch_transpose(enc, in_ct, in_tc_tmp, D, len);
		dispatch_linear(enc, in_tc_tmp, bw.fwd.ih, xg_fwd, len, false);
		dispatch_linear(enc, in_tc_tmp, bw.bwd.ih, xg_bwd, len, false);

		KokoroBiLstmParams p{len, H, 0u, 0u};
		[enc setComputePipelineState:psos_.bilstm];
		[enc setBuffer:xg_fwd offset:0 atIndex:0];
		[enc setBuffer:bw.fwd.w_hh offset:0 atIndex:1];
		[enc setBuffer:xg_bwd offset:0 atIndex:2];
		[enc setBuffer:bw.bwd.w_hh offset:0 atIndex:3];
		[enc setBuffer:out_ct offset:0 atIndex:4];
		[enc setBytes:&p length:sizeof(p) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake(2u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_adaln_ct(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in_ct,
	                       id<MTLBuffer> gb, id<MTLBuffer> out_ct, uint32_t channels,
	                       uint32_t len, float eps) const
	{
		KokoroAdaParams p{channels, len, eps, 0u};
		[enc setComputePipelineState:psos_.adaln_ct];
		[enc setBuffer:in_ct offset:0 atIndex:0];
		[enc setBuffer:gb offset:0 atIndex:1];
		[enc setBuffer:out_ct offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(len, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_adain1d(id<MTLComputeCommandEncoder> enc, const DevAdaNorm &adain,
	                      id<MTLBuffer> style, id<MTLBuffer> in_ct, id<MTLBuffer> out_ct,
	                      id<MTLBuffer> gb_buf, uint32_t len) const
	{
		dispatch_linear(enc, style, adain.fc, gb_buf, 1u, false);
		KokoroAdaParams p{adain.dim, len, 1e-5f, 0u};
		[enc setComputePipelineState:psos_.adain1d];
		[enc setBuffer:in_ct offset:0 atIndex:0];
		[enc setBuffer:gb_buf offset:0 atIndex:1];
		[enc setBuffer:out_ct offset:0 atIndex:2];
		[enc setBytes:&p length:sizeof(p) atIndex:3];
		[enc dispatchThreadgroups:MTLSizeMake(adain.dim, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_align_gather(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> d_enc,
	                           id<MTLBuffer> t_en, id<MTLBuffer> align_map,
	                           id<MTLBuffer> en_aln, id<MTLBuffer> asr_aln, uint32_t channels,
	                           uint32_t src_len, uint32_t dst_len) const
	{
		KokoroAlignParams p{channels, src_len, dst_len, 0u};
		[enc setComputePipelineState:psos_.align_gather];
		[enc setBuffer:d_enc offset:0 atIndex:0];
		[enc setBuffer:t_en offset:0 atIndex:1];
		[enc setBuffer:align_map offset:0 atIndex:2];
		[enc setBuffer:en_aln offset:0 atIndex:3];
		[enc setBuffer:asr_aln offset:0 atIndex:4];
		[enc setBytes:&p length:sizeof(p) atIndex:5];
		[enc dispatchThreadgroups:MTLSizeMake((dst_len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_upsample_n2(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in_ct,
	                          id<MTLBuffer> out_ct, uint32_t channels, uint32_t in_len,
	                          uint32_t out_len) const
	{
		KokoroUpsampleParams p{channels, in_len, out_len, 0u};
		[enc setComputePipelineState:psos_.upsample_n2];
		[enc setBuffer:in_ct offset:0 atIndex:0];
		[enc setBuffer:out_ct offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_scale_add(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                        id<MTLBuffer> dst, uint32_t count, float scale_src,
	                        float scale_dst) const
	{
		KokoroScaleAddParams p{count, scale_src, scale_dst, 0u};
		[enc setComputePipelineState:psos_.scale_add];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_copy_offset(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                          id<MTLBuffer> dst, uint32_t count, uint32_t dst_offset) const
	{
		KokoroCopyOffsetParams p{count, dst_offset, 0u, 0u};
		[enc setComputePipelineState:psos_.copy_offset];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((count + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_adain_res_blk(id<MTLComputeCommandEncoder> enc, const DevAdainResBlk &blk,
	                            id<MTLBuffer> style, id<MTLBuffer> in_ct, id<MTLBuffer> out_ct,
	                            uint32_t t_in) const
	{
		dispatch_adain1d(enc, blk.norm1, style, in_ct, p2_a_, p2_gb_, t_in);
		dispatch_leaky_relu(enc, p2_a_, blk.dim_in * t_in, 0.2f);
		uint32_t t_h = t_in;
		id<MTLBuffer> h_buf = p2_a_;
		if (blk.upsample) {
			t_h = t_in * 2u;
			dispatch_conv_t1d(enc, p2_a_, blk.pool, p2_b_, t_in, t_h, 1u, blk.dim_in);
			h_buf = p2_b_;
		}
		dispatch_conv1d(enc, h_buf, blk.conv1, p2_c_, t_h, t_h, 1u);
		dispatch_adain1d(enc, blk.norm2, style, p2_c_, p2_a_, p2_gb_, t_h);
		dispatch_leaky_relu(enc, p2_a_, blk.dim_out * t_h, 0.2f);
		dispatch_conv1d(enc, p2_a_, blk.conv2, out_ct, t_h, t_h, 1u);

		id<MTLBuffer> sc_buf = in_ct;
		if (blk.upsample) {
			dispatch_upsample_n2(enc, in_ct, p2_a_, blk.dim_in, t_in, t_h);
			sc_buf = p2_a_;
		}
		if (blk.has_conv1x1) {
			dispatch_conv1d(enc, sc_buf, blk.conv1x1, p2_b_, t_h, t_h, 0u);
			sc_buf = p2_b_;
		}
		dispatch_scale_add(enc, sc_buf, out_ct, blk.dim_out * t_h, kInvSqrt2, kInvSqrt2);
	}

	void dispatch_adain_resblock1(id<MTLComputeCommandEncoder> enc, const DevAdaINResBlock1 &rb,
	                              id<MTLBuffer> style, id<MTLBuffer> x_ct, uint32_t t_len) const
	{
		const uint32_t C = rb.channels;
		for (uint32_t m = 0u; m < 3u; ++m) {
			dispatch_adain1d(enc, rb.adain1[m], style, x_ct, p2_a_, p2_gb_, t_len);
			dispatch_snake1d(enc, p2_a_, rb.alpha1[m], p2_a_, C, t_len);
			const uint32_t pad1 =
				(rb.convs1[m].kernel_size - 1u) * rb.convs1[m].dilation / 2u;
			dispatch_conv1d(enc, p2_a_, rb.convs1[m], p2_b_, t_len, t_len, pad1);

			dispatch_adain1d(enc, rb.adain2[m], style, p2_b_, p2_a_, p2_gb_, t_len);
			dispatch_snake1d(enc, p2_a_, rb.alpha2[m], p2_a_, C, t_len);
			const uint32_t pad2 = (rb.convs2[m].kernel_size - 1u) / 2u;
			dispatch_conv1d(enc, p2_a_, rb.convs2[m], p2_b_, t_len, t_len, pad2);
			dispatch_res_add(enc, p2_b_, x_ct, C * t_len);
		}
	}

	void dispatch_sinegen_phase(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> f0_curve,
	                            id<MTLBuffer> phase_start, uint32_t t_f0, uint32_t upp,
	                            uint32_t sr) const
	{
		KokoroSineGenParams p{t_f0, upp, sr, 0u};
		[enc setComputePipelineState:psos_.sinegen_phase];
		[enc setBuffer:f0_curve offset:0 atIndex:0];
		[enc setBuffer:phase_start offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
	}

	void dispatch_sinegen(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> f0_curve,
	                      id<MTLBuffer> phase_start, id<MTLBuffer> noise_raw,
	                      const DevLinear &src_lin, id<MTLBuffer> sine_merged, uint32_t t_f0,
	                      uint32_t upp, uint32_t sr, bool has_noise) const
	{
		KokoroSineGenParams p{t_f0, upp, sr, has_noise ? 1u : 0u};
		const uint32_t l_audio = t_f0 * upp;
		[enc setComputePipelineState:psos_.sinegen];
		[enc setBuffer:f0_curve offset:0 atIndex:0];
		[enc setBuffer:phase_start offset:0 atIndex:1];
		[enc setBuffer:(has_noise ? noise_raw : dummy_) offset:0 atIndex:2];
		[enc setBuffer:src_lin.w offset:0 atIndex:3];
		[enc setBuffer:(src_lin.b != nil ? src_lin.b : dummy_) offset:0 atIndex:4];
		[enc setBuffer:sine_merged offset:0 atIndex:5];
		[enc setBytes:&p length:sizeof(p) atIndex:6];
		[enc dispatchThreadgroups:MTLSizeMake((l_audio + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_stft_reflect(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> y,
	                           id<MTLBuffer> out_har, uint32_t n_samples, uint32_t n_fft,
	                           uint32_t hop, uint32_t out_frames) const
	{
		KokoroStftParams p{n_samples, n_fft, hop, out_frames};
		const uint32_t n_freqs = n_fft / 2u + 1u;
		[enc setComputePipelineState:psos_.stft_reflect];
		[enc setBuffer:y offset:0 atIndex:0];
		[enc setBuffer:stft_win_ offset:0 atIndex:1];
		[enc setBuffer:stft_tw_ offset:0 atIndex:2];
		[enc setBuffer:out_har offset:0 atIndex:3];
		[enc setBytes:&p length:sizeof(p) atIndex:4];
		[enc dispatchThreadgroups:MTLSizeMake((out_frames + 255u) / 256u, n_freqs, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_reflect_pad1_left(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> in_ct,
	                                id<MTLBuffer> out_ct, uint32_t channels, uint32_t in_len,
	                                uint32_t out_len) const
	{
		KokoroReflectPadParams p{channels, in_len, out_len, 0u};
		[enc setComputePipelineState:psos_.reflect_pad1];
		[enc setBuffer:in_ct offset:0 atIndex:0];
		[enc setBuffer:out_ct offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_add_prefix(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> src,
	                         id<MTLBuffer> dst, uint32_t channels, uint32_t dst_len,
	                         uint32_t src_len, uint32_t t_add) const
	{
		KokoroAddPrefixParams p{channels, dst_len, src_len, t_add};
		[enc setComputePipelineState:psos_.add_prefix];
		[enc setBuffer:src offset:0 atIndex:0];
		[enc setBuffer:dst offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((t_add + 255u) / 256u, channels, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	void dispatch_istft_ola(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> post_ct,
	                        id<MTLBuffer> out_pcm, uint32_t n_frames, uint32_t n_fft,
	                        uint32_t hop, uint32_t out_len) const
	{
		KokoroIstftParams p{n_frames, n_fft, hop, out_len};
		[enc setComputePipelineState:psos_.istft_ola];
		[enc setBuffer:post_ct offset:0 atIndex:0];
		[enc setBuffer:out_pcm offset:0 atIndex:1];
		[enc setBytes:&p length:sizeof(p) atIndex:2];
		[enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, 1u, 1u)
			threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
	}

	macrdna_metal_ctx_t *mctx_ = nullptr;
	id<MTLDevice> device_ = nil;
	id<MTLCommandQueue> queue_ = nil;
	id<MTLLibrary> library_ = nil;
	id<MTLBuffer> dummy_ = nil;
	KokoroPsos psos_;

	bool ready_ = false;
	KokoroConfig cfg_;

	/* ALBERT */
	id<MTLBuffer> bert_word_emb_ = nil;
	id<MTLBuffer> bert_pos_emb_ = nil;
	id<MTLBuffer> bert_toktype_emb_ = nil;
	id<MTLBuffer> bert_emb_ln_w_ = nil;
	id<MTLBuffer> bert_emb_ln_b_ = nil;
	DevLinear bert_map_in_;
	DevLinear bert_q_;
	DevLinear bert_k_;
	DevLinear bert_v_;
	DevLinear bert_dense_;
	id<MTLBuffer> bert_attn_ln_w_ = nil;
	id<MTLBuffer> bert_attn_ln_b_ = nil;
	DevLinear bert_ffn_;
	DevLinear bert_ffn_out_;
	id<MTLBuffer> bert_full_ln_w_ = nil;
	id<MTLBuffer> bert_full_ln_b_ = nil;
	DevLinear bert_encoder_;

	/* TextEncoder */
	id<MTLBuffer> te_emb_ = nil;
	std::vector<DevConv1d> te_cnn_;
	std::vector<id<MTLBuffer>> te_ln_w_;
	std::vector<id<MTLBuffer>> te_ln_b_;
	DevBiLstm te_lstm_;

	/* ProsodyPredictor */
	DevBiLstm dur_lstms_[3];
	DevAdaNorm dur_adaln_[3];
	DevBiLstm pred_lstm_;
	DevLinear dur_proj_;
	DevBiLstm pred_shared_;
	DevAdainResBlk f0_blks_[3];
	DevConv1d f0_proj_;
	DevAdainResBlk n_blks_[3];
	DevConv1d n_proj_;

	/* Decoder & Generator */
	DevConv1d dec_f0_conv_;
	DevConv1d dec_n_conv_;
	DevConv1d dec_asr_res_;
	DevAdainResBlk dec_encode_;
	DevAdainResBlk dec_decode_[4];

	DevLinear gen_source_linear_;
	std::vector<DevConvT1d> gen_ups_;
	std::vector<DevConv1d> gen_noise_convs_;
	std::vector<DevAdaINResBlock1> gen_noise_res_;
	std::vector<DevAdaINResBlock1> gen_resblocks_;
	DevConv1d gen_conv_post_;
	id<MTLBuffer> stft_win_ = nil;
	id<MTLBuffer> stft_tw_ = nil;

	/* Phase 1 scratch */
	uint32_t cap_p1_tokens_ = 0u;
	id<MTLBuffer> p1_ids_ = nil;
	id<MTLBuffer> p1_s_dec_ = nil;
	id<MTLBuffer> p1_s_pred_ = nil;
	id<MTLBuffer> p1_bert_h_ = nil;
	id<MTLBuffer> p1_h_b_ = nil;
	id<MTLBuffer> p1_q_ = nil;
	id<MTLBuffer> p1_k_ = nil;
	id<MTLBuffer> p1_v_ = nil;
	id<MTLBuffer> p1_attn_ = nil;
	id<MTLBuffer> p1_ffn_ = nil;
	id<MTLBuffer> p1_d_en_ = nil;
	id<MTLBuffer> p1_t_cur_ = nil;
	id<MTLBuffer> p1_t_en_ = nil;
	id<MTLBuffer> p1_d_enc_ = nil;
	id<MTLBuffer> p1_tmp_ = nil;
	id<MTLBuffer> p1_xs_ = nil;
	id<MTLBuffer> p1_xg_fwd_ = nil;
	id<MTLBuffer> p1_xg_bwd_ = nil;
	id<MTLBuffer> p1_gb_ = nil;
	id<MTLBuffer> p1_dur_logits_ = nil;

	/* Phase 2 scratch */
	uint32_t cap_p2_aln_ = 0u;
	id<MTLBuffer> p2_align_map_ = nil;
	id<MTLBuffer> p2_en_aln_ = nil;
	id<MTLBuffer> p2_asr_aln_ = nil;
	id<MTLBuffer> p2_shared_in_ = nil;
	id<MTLBuffer> p2_shared_out_ = nil;
	id<MTLBuffer> p2_xg_fwd_ = nil;
	id<MTLBuffer> p2_xg_bwd_ = nil;
	id<MTLBuffer> p2_f0_curve_ = nil;
	id<MTLBuffer> p2_n_curve_ = nil;
	id<MTLBuffer> p2_f0_dec_ = nil;
	id<MTLBuffer> p2_n_dec_ = nil;
	id<MTLBuffer> p2_asr_res_ = nil;
	id<MTLBuffer> p2_dec_x_ = nil;
	id<MTLBuffer> p2_xs_sum_ = nil;
	id<MTLBuffer> p2_cur_ = nil;
	id<MTLBuffer> p2_alt_ = nil;
	id<MTLBuffer> p2_a_ = nil;
	id<MTLBuffer> p2_b_ = nil;
	id<MTLBuffer> p2_c_ = nil;
	id<MTLBuffer> p2_gb_ = nil;
	id<MTLBuffer> p2_noise_ = nil;
	id<MTLBuffer> p2_phase_start_ = nil;
	id<MTLBuffer> p2_sine_merged_ = nil;
	id<MTLBuffer> p2_har_source_ = nil;
	id<MTLBuffer> p2_pcm_ = nil;
};

} /* namespace */

std::unique_ptr<KokoroBackend> create_metal_kokoro_backend()
{
	auto backend = std::make_unique<MetalKokoroBackend>();
	if (backend->init_device() != 0)
		return nullptr;
	return backend;
}

} /* namespace cinder */
