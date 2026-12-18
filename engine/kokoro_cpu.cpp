/*
 * Cinder: engine/kokoro_cpu.cpp
 *
 * Pure FP32 CPU reference backend for Kokoro-82M (PLBERT + TextEncoder +
 * ProsodyPredictor + StyleTTS2 Decoder + iSTFTNet Generator) and voicepack
 * loader (`voices/<name>.safetensors` with `.pt` ZIP fallback).
 *
 * ADR 0002 compliant: loads all checkpoint weights exclusively via
 * ModelStore::materialize_bundle() + dequant_weight_row() with zero
 * WeightFormat::* or non-GGUF GgmlType references.
 */
#include "kokoro_backend.h"

#include "ggml_dequant.h"
#include "hf_config.h"
#include "quant_format.h"
#include "safetensors_hf.h"
#include "tts_backend.h"
#include "weight_materializer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <random>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace cinder
{
namespace
{

constexpr float kPi = 3.14159265358979323846f;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

inline uint16_t read_u16_le(const uint8_t *p)
{
	return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_u32_le(const uint8_t *p)
{
	return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
	       (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out)
{
	out.clear();
	int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		return false;
	struct stat st = {};
	if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
	    static_cast<uint64_t>(st.st_size) > 256ull * 1024ull * 1024ull) {
		::close(fd);
		return false;
	}
	out.resize(static_cast<size_t>(st.st_size));
	size_t off = 0u;
	while (off < out.size()) {
		const ssize_t n = ::read(fd, out.data() + off, out.size() - off);
		if (n < 0) {
			if (errno == EINTR)
				continue;
			::close(fd);
			out.clear();
			return false;
		}
		if (n == 0)
			break;
		off += static_cast<size_t>(n);
	}
	::close(fd);
	out.resize(off);
	return true;
}

int load_single_voicepack_safetensors(const std::string &path, uint32_t expected_cols,
                                      KokoroVoicePack &out, std::string *err)
{
	SafetensorsHfArchive arch;
	int rc = arch.open_weights_only(path, err);
	if (rc != 0)
		return rc;
	const auto &raw = arch.raw_tensors();
	const SafetensorsRawTensor *rt = nullptr;
	if (auto it = raw.find("voice"); it != raw.end())
		rt = &it->second;
	else if (raw.size() == 1u)
		rt = &raw.begin()->second;
	if (!rt) {
		set_err(err, "voicepack safetensors missing 'voice' tensor: " + path);
		return -EINVAL;
	}
	uint64_t rows = 0u;
	uint64_t cols = 0u;
	if (rt->shape.size() == 3u && rt->shape[1] == 1u) {
		rows = rt->shape[0];
		cols = rt->shape[2];
	} else if (rt->shape.size() == 2u) {
		rows = rt->shape[0];
		cols = rt->shape[1];
	} else {
		set_err(err, "unexpected voicepack tensor rank in " + path);
		return -EINVAL;
	}
	if (rows == 0u || cols != expected_cols || rows > 4096u) {
		set_err(err, "unexpected voicepack dimensions in " + path);
		return -EINVAL;
	}
	const size_t n = static_cast<size_t>(rows) * expected_cols;
	out.rows = static_cast<uint32_t>(rows);
	out.cols = expected_cols;
	out.data.resize(n);
	if (rt->dtype == PlaneDtype::F32 && rt->nbytes >= n * sizeof(float)) {
		std::memcpy(out.data.data(), rt->data, n * sizeof(float));
	} else if (rt->dtype == PlaneDtype::F16 && rt->nbytes >= n * sizeof(uint16_t)) {
		for (size_t i = 0u; i < n; ++i)
			out.data[i] = f16_to_f32(read_u16_le(rt->data + i * 2u));
	} else if (rt->dtype == PlaneDtype::BF16 && rt->nbytes >= n * sizeof(uint16_t)) {
		for (size_t i = 0u; i < n; ++i)
			out.data[i] = bf16_to_f32(read_u16_le(rt->data + i * 2u));
	} else {
		set_err(err, "unsupported voicepack tensor dtype in " + path);
		return -ENOTSUP;
	}
	for (float v : out.data) {
		if (!std::isfinite(v)) {
			set_err(err, "non-finite value in voicepack " + path);
			return -EINVAL;
		}
	}
	return 0;
}

int load_single_voicepack_pt(const std::string &path, uint32_t expected_cols, KokoroVoicePack &out,
                             std::string *err)
{
	std::vector<uint8_t> bytes;
	if (!read_file_bytes(path, bytes)) {
		set_err(err, "cannot read .pt voicepack: " + path);
		return -ENOENT;
	}
	size_t off = 0u;
	while (off + 30u <= bytes.size()) {
		if (bytes[off] != 0x50u || bytes[off + 1u] != 0x4bu || bytes[off + 2u] != 0x03u ||
		    bytes[off + 3u] != 0x04u) {
			break;
		}
		const uint16_t flags = read_u16_le(bytes.data() + off + 6u);
		const uint16_t method = read_u16_le(bytes.data() + off + 8u);
		const uint32_t comp_sz = read_u32_le(bytes.data() + off + 18u);
		const uint16_t name_len = read_u16_le(bytes.data() + off + 26u);
		const uint16_t extra_len = read_u16_le(bytes.data() + off + 28u);
		const size_t data_off = off + 30u + name_len + extra_len;
		if (data_off > bytes.size() || comp_sz > bytes.size() - data_off)
			break;
		const std::string name(reinterpret_cast<const char *>(bytes.data() + off + 30u),
		                       name_len);
		const bool is_data0 =
			(name.size() >= 6u && name.compare(name.size() - 6u, 6u, "data/0") == 0);
		if (is_data0 && method == 0u && (flags & 0x0008u) == 0u) {
			const size_t row_bytes = static_cast<size_t>(expected_cols) * sizeof(float);
			if (comp_sz == 0u || (comp_sz % row_bytes) != 0u) {
				set_err(err, "unexpected .pt voicepack data/0 size in " + path);
				return -EINVAL;
			}
			const size_t rows = comp_sz / row_bytes;
			out.rows = static_cast<uint32_t>(rows);
			out.cols = expected_cols;
			out.data.resize(rows * expected_cols);
			std::memcpy(out.data.data(), bytes.data() + data_off, comp_sz);
			for (float v : out.data) {
				if (!std::isfinite(v)) {
					set_err(err, "non-finite value in .pt voicepack " + path);
					return -EINVAL;
				}
			}
			return 0;
		}
		off = data_off + comp_sz;
	}
	set_err(err, "unsupported or missing uncompressed data/0 in .pt voicepack: " + path);
	return -EINVAL;
}

/* ---- ModelStore Weight Loading Helpers (ADR 0002 compliant) ---- */

int materialize_rows(const ModelStore &store, const TensorView &tv, uint64_t rows, uint64_t cols,
                     std::vector<float> &dst, std::string *err)
{
	return materialize_f32_rows(store, tv, static_cast<size_t>(rows), static_cast<size_t>(cols),
	                            dst, err);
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
	/* Handle [1, C, 1] or [C] uniformly */
	if (tv->ndims == 1u)
		return materialize_f32_rows(store, *tv, 1u, static_cast<size_t>(expected_len), dst,
		                            err);
	if (tv->ndims == 3u && tv->dims[0] == 1u && tv->dims[2] == 1u &&
	    tv->dims[1] == expected_len)
		return materialize_f32_rows(store, *tv, static_cast<size_t>(expected_len), 1u, dst,
		                            err);
	if (tv->ndims == 2u && tv->dims[0] == expected_len && tv->dims[1] == 1u)
		return materialize_f32_rows(store, *tv, 1u, static_cast<size_t>(expected_len), dst,
		                            err);
	return materialize_f32_rows(store, *tv, static_cast<size_t>(tv->nelements() / tv->dims[0]),
	                            static_cast<size_t>(tv->dims[0]), dst, err);
}

int load_2d(const ModelStore &store, const std::string &name, uint64_t rows, uint64_t cols,
            bool optional, std::vector<float> &dst, std::string *err)
{
	if (optional && !store.find_tensor(name)) {
		dst.clear();
		return 0;
	}
	return load_f32_2d(store, name, static_cast<size_t>(rows), static_cast<size_t>(cols), dst,
	                   err);
}

int load_linear(const ModelStore &store, const std::string &prefix, uint32_t out_dim,
                uint32_t in_dim, bool bias_required, TtsLinearF32 &dst, std::string *err)
{
	dst = TtsLinearF32{};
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

/* Load 3D Conv weights (WN or plain), normalizing to canonical [d0, chan, k]. */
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
	/* TensorView dims are reversed: dims[2]=shape[0], dims[1]=shape[1], dims[0]=shape[2]. */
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
                bool archive_is_mlx, TtsConv1dF32 &dst, std::string *err)
{
	dst = TtsConv1dF32{};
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
                  TtsConvTranspose1dF32 &dst, std::string *err)
{
	dst = TtsConvTranspose1dF32{};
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

struct BiLstmDirWeights {
	uint32_t input_dim = 0u;
	uint32_t hidden_dim = 0u;
	std::vector<float> w_ih; /* [4*H, D] */
	std::vector<float> w_hh; /* [4*H, H] */
	std::vector<float> bias; /* [4*H] */
};

struct BiLstmWeights {
	BiLstmDirWeights fwd;
	BiLstmDirWeights bwd;
};

int load_bilstm(const ModelStore &store, const std::string &prefix, uint32_t input_dim,
                uint32_t hidden_dim, bool is_mlx, BiLstmWeights &dst, std::string *err)
{
	auto load_dir = [&](bool reverse, BiLstmDirWeights &dw) -> int {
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

struct AdaLayerNormWeights {
	TtsLinearF32 fc; /* [2*C, style_dim] + bias */
	uint32_t dim = 0u;
};

struct AdainResBlkWeights {
	AdaLayerNormWeights norm1; /* AdaIN1d */
	AdaLayerNormWeights norm2; /* AdaIN1d */
	TtsConv1dF32 conv1;
	TtsConv1dF32 conv2;
	TtsConv1dF32 conv1x1;
	bool has_conv1x1 = false;
	bool upsample = false;
	TtsConvTranspose1dF32 pool; /* depthwise k=3, s=2, p=1, op=1 */
	uint32_t dim_in = 0u;
	uint32_t dim_out = 0u;
};

struct AdaINResBlock1Weights {
	uint32_t channels = 0u;
	TtsConv1dF32 convs1[3];
	TtsConv1dF32 convs2[3];
	AdaLayerNormWeights adain1[3];
	AdaLayerNormWeights adain2[3];
	std::vector<float> alpha1[3];
	std::vector<float> alpha2[3];
};

int load_adain_res_blk(const ModelStore &store, const std::string &prefix, uint32_t dim_in,
                       uint32_t dim_out, uint32_t style_dim, bool upsample, bool archive_is_mlx,
                       AdainResBlkWeights &dst, std::string *err)
{
	dst = AdainResBlkWeights{};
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
                         bool archive_is_mlx, AdaINResBlock1Weights &dst, std::string *err)
{
	if (dilations.size() != 3u) {
		set_err(err, "AdaINResBlock1 requires 3 dilations");
		return -EINVAL;
	}
	dst = AdaINResBlock1Weights{};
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

/* ---- Math Primitives ---- */

void linear_vec(const TtsLinearF32 &lin, const float *in, float *out)
{
	const bool has_bias = (lin.bias.size() == lin.out_dim);
	for (uint32_t o = 0u; o < lin.out_dim; ++o) {
		double acc = has_bias ? static_cast<double>(lin.bias[o]) : 0.0;
		const float *row = lin.weight.data() + static_cast<size_t>(o) * lin.in_dim;
		for (uint32_t i = 0u; i < lin.in_dim; ++i)
			acc += static_cast<double>(row[i]) * static_cast<double>(in[i]);
		out[o] = static_cast<float>(acc);
	}
}

void linear_seq(const TtsLinearF32 &lin, const float *in, uint32_t t_len, std::vector<float> &out)
{
	out.resize(static_cast<size_t>(t_len) * lin.out_dim);
	for (uint32_t t = 0u; t < t_len; ++t) {
		linear_vec(lin, in + static_cast<size_t>(t) * lin.in_dim,
		           out.data() + static_cast<size_t>(t) * lin.out_dim);
	}
}

void layernorm_seq(const float *w, const float *b, uint32_t dim, uint32_t t_len, float eps,
                   std::vector<float> &x)
{
	for (uint32_t t = 0u; t < t_len; ++t) {
		float *row = x.data() + static_cast<size_t>(t) * dim;
		double mean = 0.0;
		for (uint32_t c = 0u; c < dim; ++c)
			mean += static_cast<double>(row[c]);
		mean /= static_cast<double>(dim);
		double var = 0.0;
		for (uint32_t c = 0u; c < dim; ++c) {
			const double d = static_cast<double>(row[c]) - mean;
			var += d * d;
		}
		var /= static_cast<double>(dim);
		const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
		for (uint32_t c = 0u; c < dim; ++c) {
			const double n = (static_cast<double>(row[c]) - mean) * inv;
			row[c] = static_cast<float>(n * w[c] + b[c]);
		}
	}
}

/* AdaLayerNorm on [C, T] channel-first tensor */
void adaln_ct(const AdaLayerNormWeights &aln, const float *s, uint32_t t_len, std::vector<float> &x)
{
	const uint32_t C = aln.dim;
	std::vector<float> gb(2u * C);
	linear_vec(aln.fc, s, gb.data());
	const float *gamma = gb.data();
	const float *beta = gb.data() + C;

	for (uint32_t t = 0u; t < t_len; ++t) {
		double mean = 0.0;
		for (uint32_t c = 0u; c < C; ++c)
			mean += static_cast<double>(x[static_cast<size_t>(c) * t_len + t]);
		mean /= static_cast<double>(C);
		double var = 0.0;
		for (uint32_t c = 0u; c < C; ++c) {
			const double d =
				static_cast<double>(x[static_cast<size_t>(c) * t_len + t]) - mean;
			var += d * d;
		}
		var /= static_cast<double>(C);
		const double inv = 1.0 / std::sqrt(var + 1e-5);
		for (uint32_t c = 0u; c < C; ++c) {
			const size_t idx = static_cast<size_t>(c) * t_len + t;
			const double n = (static_cast<double>(x[idx]) - mean) * inv;
			x[idx] = static_cast<float>((1.0 + gamma[c]) * n + beta[c]);
		}
	}
}

/* AdaIN1d (InstanceNorm1d across T per channel + style affine) on [C, T] */
void adain1d_ct(const AdaLayerNormWeights &adain, const float *s, uint32_t t_len,
                const std::vector<float> &in, std::vector<float> &out)
{
	const uint32_t C = adain.dim;
	out.resize(static_cast<size_t>(C) * t_len);
	std::vector<float> gb(2u * C);
	linear_vec(adain.fc, s, gb.data());
	const float *gamma = gb.data();
	const float *beta = gb.data() + C;

	for (uint32_t c = 0u; c < C; ++c) {
		const float *xr = in.data() + static_cast<size_t>(c) * t_len;
		float *yr = out.data() + static_cast<size_t>(c) * t_len;
		double mean = 0.0;
		for (uint32_t t = 0u; t < t_len; ++t)
			mean += static_cast<double>(xr[t]);
		mean /= static_cast<double>(t_len);
		double var = 0.0;
		for (uint32_t t = 0u; t < t_len; ++t) {
			const double d = static_cast<double>(xr[t]) - mean;
			var += d * d;
		}
		var /= static_cast<double>(t_len);
		const double inv = 1.0 / std::sqrt(var + 1e-5);
		const double g = 1.0 + static_cast<double>(gamma[c]);
		const double b = static_cast<double>(beta[c]);
		for (uint32_t t = 0u; t < t_len; ++t) {
			const double n = (static_cast<double>(xr[t]) - mean) * inv;
			yr[t] = static_cast<float>(g * n + b);
		}
	}
}

void conv1d_ct(const TtsConv1dF32 &c, const float *in, uint32_t t_in, uint32_t pad,
               std::vector<float> &out, uint32_t &t_out)
{
	const uint32_t k_eff = (c.kernel_size - 1u) * c.dilation + 1u;
	t_out = (t_in + 2u * pad - k_eff) / c.stride + 1u;
	out.assign(static_cast<size_t>(c.out_channels) * t_out, 0.0f);
	const uint32_t out_per_group = c.out_channels / c.groups;
	const bool has_bias = (c.bias.size() == c.out_channels);

	for (uint32_t oc = 0u; oc < c.out_channels; ++oc) {
		const uint32_t g = oc / out_per_group;
		const uint32_t ic_base = g * c.in_channels;
		const float bias = has_bias ? c.bias[oc] : 0.0f;
		const float *w_oc =
			c.weight.data() + static_cast<size_t>(oc) * c.in_channels * c.kernel_size;
		float *y = out.data() + static_cast<size_t>(oc) * t_out;
		for (uint32_t to = 0u; to < t_out; ++to) {
			double acc = static_cast<double>(bias);
			const int64_t t_start =
				static_cast<int64_t>(to * c.stride) - static_cast<int64_t>(pad);
			for (uint32_t ic = 0u; ic < c.in_channels; ++ic) {
				const float *x = in + static_cast<size_t>(ic_base + ic) * t_in;
				const float *wk = w_oc + static_cast<size_t>(ic) * c.kernel_size;
				for (uint32_t k = 0u; k < c.kernel_size; ++k) {
					const int64_t ti =
						t_start + static_cast<int64_t>(k * c.dilation);
					if (ti >= 0 && ti < static_cast<int64_t>(t_in))
						acc += static_cast<double>(x[ti]) *
						       static_cast<double>(wk[k]);
				}
			}
			y[to] = static_cast<float>(acc);
		}
	}
}

void conv_t1d_ct(const TtsConvTranspose1dF32 &c, const float *in, uint32_t t_in, uint32_t pad,
                 uint32_t output_padding, uint32_t groups, std::vector<float> &out, uint32_t &t_out)
{
	const uint32_t total_out_c = c.out_channels * groups;
	t_out = (t_in - 1u) * c.stride - 2u * pad + c.kernel_size + output_padding;
	out.assign(static_cast<size_t>(total_out_c) * t_out, 0.0f);
	const bool has_bias = (c.bias.size() == total_out_c);
	if (has_bias) {
		for (uint32_t oc = 0u; oc < total_out_c; ++oc) {
			float *y = out.data() + static_cast<size_t>(oc) * t_out;
			std::fill(y, y + t_out, c.bias[oc]);
		}
	}
	const uint32_t in_per_group = c.in_channels / groups;
	for (uint32_t ic = 0u; ic < c.in_channels; ++ic) {
		const uint32_t g = ic / in_per_group;
		const uint32_t oc_base = g * c.out_channels;
		const float *x = in + static_cast<size_t>(ic) * t_in;
		const float *w_ic =
			c.weight.data() + static_cast<size_t>(ic) * c.out_channels * c.kernel_size;
		for (uint32_t ti = 0u; ti < t_in; ++ti) {
			const float xv = x[ti];
			if (xv == 0.0f)
				continue;
			const int64_t base_to =
				static_cast<int64_t>(ti * c.stride) - static_cast<int64_t>(pad);
			for (uint32_t oc = 0u; oc < c.out_channels; ++oc) {
				const float *wk = w_ic + static_cast<size_t>(oc) * c.kernel_size;
				float *y = out.data() + static_cast<size_t>(oc_base + oc) * t_out;
				for (uint32_t k = 0u; k < c.kernel_size; ++k) {
					const int64_t to = base_to + static_cast<int64_t>(k);
					if (to >= 0 && to < static_cast<int64_t>(t_out))
						y[to] += xv * wk[k];
				}
			}
		}
	}
}

void leaky_relu_inplace(std::vector<float> &x, float neg_slope)
{
	for (float &v : x) {
		if (v < 0.0f)
			v *= neg_slope;
	}
}

void snake1d_ct(const std::vector<float> &alpha, uint32_t C, uint32_t t_len, std::vector<float> &x)
{
	for (uint32_t c = 0u; c < C; ++c) {
		const double a = static_cast<double>(alpha[c]);
		const double inv_a = (std::fabs(a) > 1e-9) ? (1.0 / a) : 0.0;
		float *row = x.data() + static_cast<size_t>(c) * t_len;
		for (uint32_t t = 0u; t < t_len; ++t) {
			const double xv = static_cast<double>(row[t]);
			const double s = std::sin(a * xv);
			row[t] = static_cast<float>(xv + s * s * inv_a);
		}
	}
}

void run_lstm_dir(const BiLstmDirWeights &dw, const float *in_ct, uint32_t t_len, bool reverse,
                  float *out_ct, uint32_t out_stride_t)
{
	const uint32_t D = dw.input_dim;
	const uint32_t H = dw.hidden_dim;
	const uint32_t g4 = 4u * H;
	std::vector<float> h(H, 0.0f);
	std::vector<float> c(H, 0.0f);
	std::vector<double> gates(g4, 0.0);

	auto sigmoid = [](double z) -> double {
		if (z >= 0.0)
			return 1.0 / (1.0 + std::exp(-z));
		const double e = std::exp(z);
		return e / (1.0 + e);
	};

	for (uint32_t step = 0u; step < t_len; ++step) {
		const uint32_t t = reverse ? (t_len - 1u - step) : step;
		for (uint32_t g = 0u; g < g4; ++g) {
			double acc = static_cast<double>(dw.bias[g]);
			const float *wi = dw.w_ih.data() + static_cast<size_t>(g) * D;
			for (uint32_t d = 0u; d < D; ++d)
				acc += static_cast<double>(wi[d]) *
				       static_cast<double>(
					       in_ct[static_cast<size_t>(d) * t_len + t]);
			const float *wh = dw.w_hh.data() + static_cast<size_t>(g) * H;
			for (uint32_t j = 0u; j < H; ++j)
				acc += static_cast<double>(wh[j]) * static_cast<double>(h[j]);
			gates[g] = acc;
		}
		for (uint32_t j = 0u; j < H; ++j) {
			const double ig = sigmoid(gates[j]);
			const double fg = sigmoid(gates[H + j]);
			const double gg = std::tanh(gates[2u * H + j]);
			const double og = sigmoid(gates[3u * H + j]);
			const double ct = fg * static_cast<double>(c[j]) + ig * gg;
			c[j] = static_cast<float>(ct);
			const float ht = static_cast<float>(og * std::tanh(ct));
			h[j] = ht;
			out_ct[static_cast<size_t>(j) * out_stride_t + t] = ht;
		}
	}
}

/* Input [D, T], Output [2*H, T] */
void run_bilstm_ct(const BiLstmWeights &bw, const float *in_ct, uint32_t t_len,
                   std::vector<float> &out_ct)
{
	const uint32_t H = bw.fwd.hidden_dim;
	out_ct.resize(static_cast<size_t>(2u * H) * t_len);
	run_lstm_dir(bw.fwd, in_ct, t_len, false, out_ct.data(), t_len);
	run_lstm_dir(bw.bwd, in_ct, t_len, true, out_ct.data() + static_cast<size_t>(H) * t_len,
	             t_len);
}

void run_adain_res_blk(const AdainResBlkWeights &blk, const float *s, const std::vector<float> &in,
                       uint32_t t_in, std::vector<float> &out, uint32_t &t_out)
{
	/* Main branch */
	std::vector<float> h;
	adain1d_ct(blk.norm1, s, t_in, in, h);
	leaky_relu_inplace(h, 0.2f);
	uint32_t t_h = t_in;
	if (blk.upsample) {
		std::vector<float> up;
		conv_t1d_ct(blk.pool, h.data(), t_h, 1u, 1u, blk.dim_in, up, t_h);
		h = std::move(up);
	}
	std::vector<float> c1;
	uint32_t t_c1 = 0u;
	conv1d_ct(blk.conv1, h.data(), t_h, 1u, c1, t_c1);

	std::vector<float> h2;
	adain1d_ct(blk.norm2, s, t_c1, c1, h2);
	leaky_relu_inplace(h2, 0.2f);
	conv1d_ct(blk.conv2, h2.data(), t_c1, 1u, out, t_out);

	/* Shortcut branch */
	std::vector<float> sc;
	uint32_t t_sc = t_in;
	if (blk.upsample) {
		t_sc = t_in * 2u;
		sc.resize(static_cast<size_t>(blk.dim_in) * t_sc);
		for (uint32_t c = 0u; c < blk.dim_in; ++c) {
			const float *xr = in.data() + static_cast<size_t>(c) * t_in;
			float *yr = sc.data() + static_cast<size_t>(c) * t_sc;
			for (uint32_t t = 0u; t < t_in; ++t) {
				yr[2u * t + 0u] = xr[t];
				yr[2u * t + 1u] = xr[t];
			}
		}
	} else {
		sc = in;
	}
	if (blk.has_conv1x1) {
		std::vector<float> sc_proj;
		uint32_t t_p = 0u;
		conv1d_ct(blk.conv1x1, sc.data(), t_sc, 0u, sc_proj, t_p);
		sc = std::move(sc_proj);
	}

	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	for (size_t i = 0u; i < out.size(); ++i)
		out[i] = (out[i] + sc[i]) * kInvSqrt2;
}

void run_adain_resblock1(const AdaINResBlock1Weights &rb, const float *s, uint32_t t_len,
                         std::vector<float> &x)
{
	const uint32_t C = rb.channels;
	for (uint32_t m = 0u; m < 3u; ++m) {
		std::vector<float> xt;
		adain1d_ct(rb.adain1[m], s, t_len, x, xt);
		snake1d_ct(rb.alpha1[m], C, t_len, xt);
		const uint32_t pad1 = (rb.convs1[m].kernel_size - 1u) * rb.convs1[m].dilation / 2u;
		std::vector<float> c1;
		uint32_t t1 = 0u;
		conv1d_ct(rb.convs1[m], xt.data(), t_len, pad1, c1, t1);

		std::vector<float> xt2;
		adain1d_ct(rb.adain2[m], s, t1, c1, xt2);
		snake1d_ct(rb.alpha2[m], C, t1, xt2);
		const uint32_t pad2 = (rb.convs2[m].kernel_size - 1u) / 2u;
		std::vector<float> c2;
		uint32_t t2 = 0u;
		conv1d_ct(rb.convs2[m], xt2.data(), t1, pad2, c2, t2);
		for (size_t i = 0u; i < x.size(); ++i)
			x[i] += c2[i];
	}
}

/* STFT with center=True reflect padding & periodic Hann window -> [spec(n_freqs), phase(n_freqs)] */
void stft_center_reflect(const float *y, uint32_t n_samples, uint32_t n_fft, uint32_t hop,
                         std::vector<float> &out_har, uint32_t &out_frames)
{
	const uint32_t pad = n_fft / 2u;
	const uint32_t n_pad = n_samples + 2u * pad;
	std::vector<float> ypad(n_pad, 0.0f);
	for (uint32_t i = 0u; i < pad; ++i) {
		const uint32_t idx = (n_samples > 1u) ? std::min(pad - i, n_samples - 1u) : 0u;
		ypad[i] = y[idx];
	}
	std::memcpy(ypad.data() + pad, y, n_samples * sizeof(float));
	for (uint32_t i = 0u; i < pad; ++i) {
		const uint32_t idx =
			(n_samples > 1u) ? (n_samples - 1u - std::min(i + 1u, n_samples - 1u)) : 0u;
		ypad[pad + n_samples + i] = y[idx];
	}

	std::vector<float> win(n_fft);
	for (uint32_t n = 0u; n < n_fft; ++n)
		win[n] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(n) /
		                                 static_cast<float>(n_fft)));

	out_frames = (n_pad - n_fft) / hop + 1u;
	const uint32_t n_freqs = n_fft / 2u + 1u;
	out_har.assign(static_cast<size_t>(2u * n_freqs) * out_frames, 0.0f);

	for (uint32_t f = 0u; f < out_frames; ++f) {
		const float *seg = ypad.data() + static_cast<size_t>(f) * hop;
		for (uint32_t k = 0u; k < n_freqs; ++k) {
			double re = 0.0;
			double im = 0.0;
			const double w0 = 2.0 * static_cast<double>(kPi) * static_cast<double>(k) /
			                  static_cast<double>(n_fft);
			for (uint32_t n = 0u; n < n_fft; ++n) {
				const double xw = static_cast<double>(seg[n] * win[n]);
				const double ang = w0 * static_cast<double>(n);
				re += xw * std::cos(ang);
				im -= xw * std::sin(ang);
			}
			const double mag = std::sqrt(re * re + im * im + 1e-9);
			const double ph = std::atan2(im, re);
			out_har[static_cast<size_t>(k) * out_frames + f] = static_cast<float>(mag);
			out_har[static_cast<size_t>(n_freqs + k) * out_frames + f] =
				static_cast<float>(ph);
		}
	}
}

void istft_center_ola(const float *spec_ct, const float *phase_ct, uint32_t n_frames,
                      uint32_t n_fft, uint32_t hop, std::vector<float> &out_pcm)
{
	const uint32_t n_freqs = n_fft / 2u + 1u;
	const uint32_t pad = n_fft / 2u;
	const uint32_t l_pad = (n_frames - 1u) * hop + n_fft;

	std::vector<float> win(n_fft);
	for (uint32_t n = 0u; n < n_fft; ++n)
		win[n] = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(n) /
		                                 static_cast<float>(n_fft)));

	std::vector<double> ola(l_pad, 0.0);
	std::vector<double> win_sq(l_pad, 0.0);
	std::vector<double> re(n_freqs);
	std::vector<double> im(n_freqs);

	for (uint32_t f = 0u; f < n_frames; ++f) {
		for (uint32_t k = 0u; k < n_freqs; ++k) {
			const double mag =
				static_cast<double>(spec_ct[static_cast<size_t>(k) * n_frames + f]);
			const double ph = static_cast<double>(
				phase_ct[static_cast<size_t>(k) * n_frames + f]);
			re[k] = mag * std::cos(ph);
			im[k] = mag * std::sin(ph);
		}
		const size_t base = static_cast<size_t>(f) * hop;
		for (uint32_t n = 0u; n < n_fft; ++n) {
			double sum = re[0];
			for (uint32_t k = 1u; k + 1u < n_freqs; ++k) {
				const double ang = 2.0 * static_cast<double>(kPi) *
				                   static_cast<double>(k * n) /
				                   static_cast<double>(n_fft);
				sum += 2.0 * (re[k] * std::cos(ang) - im[k] * std::sin(ang));
			}
			const double nyq_sign = ((n & 1u) != 0u) ? -1.0 : 1.0;
			sum += re[n_freqs - 1u] * nyq_sign;
			const double sample = sum / static_cast<double>(n_fft);
			const double w = static_cast<double>(win[n]);
			ola[base + n] += sample * w;
			win_sq[base + n] += w * w;
		}
	}

	if (l_pad <= 2u * pad) {
		out_pcm.clear();
		return;
	}
	const uint32_t out_len = l_pad - 2u * pad;
	out_pcm.resize(out_len);
	for (uint32_t i = 0u; i < out_len; ++i) {
		const size_t idx = static_cast<size_t>(i + pad);
		const double w2 = win_sq[idx];
		const float v = (w2 > 1e-11) ? static_cast<float>(ola[idx] / w2) : 0.0f;
		out_pcm[i] = std::clamp(v, -1.0f, 1.0f);
	}
}

class CpuKokoroBackend final : public KokoroBackend
{
public:
	const char *name() const override
	{
		return "cpu";
	}
	bool is_ready() const override
	{
		return ready_;
	}

	size_t memory_bytes() const override
	{
		if (!ready_)
			return 0u;
		size_t n = bert_word_emb_.size() + bert_pos_emb_.size() + bert_toktype_emb_.size() +
		           bert_emb_ln_w_.size() + bert_emb_ln_b_.size() + bert_attn_ln_w_.size() +
		           bert_attn_ln_b_.size() + bert_full_ln_w_.size() +
		           bert_full_ln_b_.size() + te_emb_.size() + gen_conv_post_.weight.size() +
		           gen_conv_post_.bias.size();
		auto add_lin = [&n](const TtsLinearF32 &l) {
			n += l.weight.size() + l.bias.size();
		};
		auto add_c1d = [&n](const TtsConv1dF32 &c) {
			n += c.weight.size() + c.bias.size();
		};
		auto add_ct1d = [&n](const TtsConvTranspose1dF32 &c) {
			n += c.weight.size() + c.bias.size();
		};
		auto add_lstm = [&n](const BiLstmWeights &l) {
			n += l.fwd.w_ih.size() + l.fwd.w_hh.size() + l.fwd.bias.size() +
			     l.bwd.w_ih.size() + l.bwd.w_hh.size() + l.bwd.bias.size();
		};
		auto add_adain = [&](const AdaLayerNormWeights &a) { add_lin(a.fc); };
		auto add_res = [&](const AdainResBlkWeights &r) {
			add_c1d(r.conv1);
			add_c1d(r.conv2);
			add_c1d(r.conv1x1);
			add_adain(r.norm1);
			add_adain(r.norm2);
			n += r.pool.weight.size() + r.pool.bias.size();
		};
		auto add_res1 = [&](const AdaINResBlock1Weights &r) {
			for (int i = 0; i < 3; ++i) {
				add_c1d(r.convs1[i]);
				add_c1d(r.convs2[i]);
				add_adain(r.adain1[i]);
				add_adain(r.adain2[i]);
				n += r.alpha1[i].size() + r.alpha2[i].size();
			}
		};
		add_lin(bert_map_in_);
		add_lin(bert_q_);
		add_lin(bert_k_);
		add_lin(bert_v_);
		add_lin(bert_dense_);
		add_lin(bert_ffn_);
		add_lin(bert_ffn_out_);
		add_lin(bert_encoder_);
		for (const auto &c : te_cnn_)
			add_c1d(c);
		for (const auto &v : te_ln_w_)
			n += v.size();
		for (const auto &v : te_ln_b_)
			n += v.size();
		add_lstm(te_lstm_);
		for (int i = 0; i < 3; ++i) {
			add_lstm(dur_lstms_[i]);
			add_adain(dur_adaln_[i]);
		}
		add_lstm(pred_lstm_);
		add_lin(dur_proj_);
		add_lstm(pred_shared_);
		for (int i = 0; i < 3; ++i) {
			add_res(f0_blks_[i]);
			add_res(n_blks_[i]);
		}
		add_c1d(f0_proj_);
		add_c1d(n_proj_);
		add_c1d(dec_f0_conv_);
		add_c1d(dec_n_conv_);
		add_c1d(dec_asr_res_);
		add_res(dec_encode_);
		for (int i = 0; i < 4; ++i)
			add_res(dec_decode_[i]);
		add_lin(gen_source_linear_);
		for (const auto &u : gen_ups_)
			add_ct1d(u);
		for (const auto &c : gen_noise_convs_)
			add_c1d(c);
		for (const auto &r : gen_noise_res_)
			add_res1(r);
		for (const auto &r : gen_resblocks_)
			add_res1(r);
		return n * sizeof(float);
	}

	void unload() override
	{
		ready_ = false;
		cfg_ = KokoroConfig{};
		bert_word_emb_.clear();
		bert_pos_emb_.clear();
		bert_toktype_emb_.clear();
		bert_emb_ln_w_.clear();
		bert_emb_ln_b_.clear();
		bert_map_in_ = TtsLinearF32{};
		bert_q_ = TtsLinearF32{};
		bert_k_ = TtsLinearF32{};
		bert_v_ = TtsLinearF32{};
		bert_dense_ = TtsLinearF32{};
		bert_attn_ln_w_.clear();
		bert_attn_ln_b_.clear();
		bert_ffn_ = TtsLinearF32{};
		bert_ffn_out_ = TtsLinearF32{};
		bert_full_ln_w_.clear();
		bert_full_ln_b_.clear();
		bert_encoder_ = TtsLinearF32{};
		te_emb_.clear();
		te_cnn_.clear();
		te_ln_w_.clear();
		te_ln_b_.clear();
		te_lstm_ = BiLstmWeights{};
		for (int i = 0; i < 3; ++i) {
			dur_lstms_[i] = BiLstmWeights{};
			dur_adaln_[i] = AdaLayerNormWeights{};
			f0_blks_[i] = AdainResBlkWeights{};
			n_blks_[i] = AdainResBlkWeights{};
		}
		pred_lstm_ = BiLstmWeights{};
		dur_proj_ = TtsLinearF32{};
		pred_shared_ = BiLstmWeights{};
		f0_proj_ = TtsConv1dF32{};
		n_proj_ = TtsConv1dF32{};
		dec_f0_conv_ = TtsConv1dF32{};
		dec_n_conv_ = TtsConv1dF32{};
		dec_asr_res_ = TtsConv1dF32{};
		dec_encode_ = AdainResBlkWeights{};
		for (int i = 0; i < 4; ++i)
			dec_decode_[i] = AdainResBlkWeights{};
		gen_source_linear_ = TtsLinearF32{};
		gen_ups_.clear();
		gen_noise_convs_.clear();
		gen_noise_res_.clear();
		gen_resblocks_.clear();
		gen_conv_post_ = TtsConv1dF32{};
	}

	int init(const ModelStore &store, const KokoroConfig &cfg, std::string *err) override
	{
		ready_ = false;
		if (!store.is_open()) {
			set_err(err, "Kokoro ModelStore is not open");
			return -EINVAL;
		}
		if (!cfg.valid()) {
			set_err(err, "invalid KokoroConfig");
			return -EINVAL;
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
		const uint32_t H_half = H / 2u;
		const uint32_t S = cfg_.style_dim;
		const uint32_t D_enc = H + S;

		/* 1. ALBERT */
		int rc = 0;
		if ((rc = load_2d(store, "bert.embeddings.word_embeddings.weight", cfg_.n_token,
		                  E_b, false, bert_word_emb_, err)) != 0 ||
		    (rc = load_2d(store, "bert.embeddings.position_embeddings.weight",
		                  cfg_.plbert.max_position_embeddings, E_b, false, bert_pos_emb_,
		                  err)) != 0 ||
		    (rc = load_2d(store, "bert.embeddings.token_type_embeddings.weight",
		                  cfg_.plbert.type_vocab_size, E_b, false, bert_toktype_emb_,
		                  err)) != 0 ||
		    (rc = load_layernorm(store, "bert.embeddings.LayerNorm", E_b, bert_emb_ln_w_,
		                         bert_emb_ln_b_, err)) != 0 ||
		    (rc = load_linear(store, "bert.encoder.embedding_hidden_mapping_in", H_b, E_b,
		                      true, bert_map_in_, err)) != 0) {
			return rc;
		}
		const std::string ap = "bert.encoder.albert_layer_groups.0.albert_layers.0.";
		if ((rc = load_linear(store, ap + "attention.query", H_b, H_b, true, bert_q_,
		                      err)) != 0 ||
		    (rc = load_linear(store, ap + "attention.key", H_b, H_b, true, bert_k_, err)) !=
		            0 ||
		    (rc = load_linear(store, ap + "attention.value", H_b, H_b, true, bert_v_,
		                      err)) != 0 ||
		    (rc = load_linear(store, ap + "attention.dense", H_b, H_b, true, bert_dense_,
		                      err)) != 0 ||
		    (rc = load_layernorm(store, ap + "attention.LayerNorm", H_b, bert_attn_ln_w_,
		                         bert_attn_ln_b_, err)) != 0 ||
		    (rc = load_linear(store, ap + "ffn", I_b, H_b, true, bert_ffn_, err)) != 0 ||
		    (rc = load_linear(store, ap + "ffn_output", H_b, I_b, true, bert_ffn_out_,
		                      err)) != 0 ||
		    (rc = load_layernorm(store, ap + "full_layer_layer_norm", H_b, bert_full_ln_w_,
		                         bert_full_ln_b_, err)) != 0 ||
		    (rc = load_linear(store, "bert_encoder", H, H_b, true, bert_encoder_, err)) !=
		            0) {
			return rc;
		}

		/* 2. TextEncoder */
		if ((rc = load_2d(store, "text_encoder.embedding.weight", cfg_.n_token, H, false,
		                  te_emb_, err)) != 0)
			return rc;
		te_cnn_.resize(cfg_.n_layer);
		te_ln_w_.resize(cfg_.n_layer);
		te_ln_b_.resize(cfg_.n_layer);
		const uint32_t te_k = cfg_.text_encoder_kernel_size;
		for (uint32_t i = 0u; i < cfg_.n_layer; ++i) {
			const std::string cp = "text_encoder.cnn." + std::to_string(i) + ".";
			if ((rc = load_conv1d(store, cp + "0", H, H, te_k, 1u, 1u, 1u, true,
			                      is_mlx_conv, te_cnn_[i], err)) != 0 ||
			    (rc = load_layernorm(store, cp + "1", H, te_ln_w_[i], te_ln_b_[i],
			                         err)) != 0) {
				return rc;
			}
		}
		if ((rc = load_bilstm(store, "text_encoder.lstm", H, H_half, is_mlx_lstm, te_lstm_,
		                      err)) != 0)
			return rc;

		/* 3. ProsodyPredictor */
		for (uint32_t i = 0u; i < 3u; ++i) {
			const std::string lp =
				"predictor.text_encoder.lstms." + std::to_string(i * 2u);
			const std::string np =
				"predictor.text_encoder.lstms." + std::to_string(i * 2u + 1u);
			if ((rc = load_bilstm(store, lp, D_enc, H_half, is_mlx_lstm, dur_lstms_[i],
			                      err)) != 0)
				return rc;
			dur_adaln_[i].dim = H;
			if ((rc = load_linear(store, np + ".fc", 2u * H, S, true, dur_adaln_[i].fc,
			                      err)) != 0)
				return rc;
		}
		if ((rc = load_bilstm(store, "predictor.lstm", D_enc, H_half, is_mlx_lstm,
		                      pred_lstm_, err)) != 0 ||
		    (rc = load_linear(store, "predictor.duration_proj.linear_layer", cfg_.max_dur,
		                      H, true, dur_proj_, err)) != 0 ||
		    (rc = load_bilstm(store, "predictor.shared", D_enc, H_half, is_mlx_lstm,
		                      pred_shared_, err)) != 0) {
			return rc;
		}
		if ((rc = load_adain_res_blk(store, "predictor.F0.0", H, H, S, false, is_mlx_conv,
		                             f0_blks_[0], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.F0.1", H, H_half, S, true,
		                             is_mlx_conv, f0_blks_[1], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.F0.2", H_half, H_half, S, false,
		                             is_mlx_conv, f0_blks_[2], err)) != 0 ||
		    (rc = load_conv1d(store, "predictor.F0_proj", 1u, H_half, 1u, 1u, 1u, 1u, true,
		                      is_mlx_conv, f0_proj_, err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.N.0", H, H, S, false, is_mlx_conv,
		                             n_blks_[0], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.N.1", H, H_half, S, true,
		                             is_mlx_conv, n_blks_[1], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "predictor.N.2", H_half, H_half, S, false,
		                             is_mlx_conv, n_blks_[2], err)) != 0 ||
		    (rc = load_conv1d(store, "predictor.N_proj", 1u, H_half, 1u, 1u, 1u, 1u, true,
		                      is_mlx_conv, n_proj_, err)) != 0) {
			return rc;
		}

		/* 4. Decoder & iSTFTNet Generator */
		const uint32_t M = cfg_.decoder_mid_dim();
		const uint32_t dim_in = cfg_.dim_in;
		const uint32_t dec_ch_in = cfg_.decoder_block_in_dim();
		const uint32_t up_init = cfg_.decoder_final_dim();
		if ((rc = load_conv1d(store, "decoder.F0_conv", 1u, 1u, 3u, 2u, 1u, 1u, true,
		                      is_mlx_conv, dec_f0_conv_, err)) != 0 ||
		    (rc = load_conv1d(store, "decoder.N_conv", 1u, 1u, 3u, 2u, 1u, 1u, true,
		                      is_mlx_conv, dec_n_conv_, err)) != 0 ||
		    (rc = load_conv1d(store, "decoder.asr_res.0", dim_in, H, 1u, 1u, 1u, 1u, true,
		                      is_mlx_conv, dec_asr_res_, err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.encode", cfg_.decoder_encode_in_dim(),
		                             M, S, false, is_mlx_conv, dec_encode_, err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.0", dec_ch_in, M, S, false,
		                             is_mlx_conv, dec_decode_[0], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.1", dec_ch_in, M, S, false,
		                             is_mlx_conv, dec_decode_[1], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.2", dec_ch_in, M, S, false,
		                             is_mlx_conv, dec_decode_[2], err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.decode.3", dec_ch_in, up_init, S, true,
		                             is_mlx_conv, dec_decode_[3], err)) != 0) {
			return rc;
		}

		const uint32_t n_fft = cfg_.istftnet.gen_istft_n_fft;
		const uint32_t har_ch = n_fft + 2u;
		if ((rc = load_linear(store, "decoder.generator.m_source.l_linear", 1u, 9u, true,
		                      gen_source_linear_, err)) != 0)
			return rc;

		const size_t n_ups = cfg_.istftnet.upsample_rates.size();
		const size_t n_res_k = cfg_.istftnet.resblock_kernel_sizes.size();
		gen_ups_.resize(n_ups);
		gen_noise_convs_.resize(n_ups);
		gen_noise_res_.resize(n_ups);
		gen_resblocks_.resize(n_ups * n_res_k);

		for (size_t i = 0u; i < n_ups; ++i) {
			const uint32_t ch_in = up_init >> i;
			const uint32_t ch_out = ch_in >> 1u;
			const uint32_t u_rate = cfg_.istftnet.upsample_rates[i];
			const uint32_t u_kern = cfg_.istftnet.upsample_kernel_sizes[i];
			if ((rc = load_conv_t1d(store, "decoder.generator.ups." + std::to_string(i),
			                        ch_in, ch_out, u_kern, u_rate, 1u, true,
			                        is_mlx_conv, gen_ups_[i], err)) != 0)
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
			                      gen_noise_convs_[i], err)) != 0)
				return rc;

			const std::string nr_pfx =
				"decoder.generator.noise_res." + std::to_string(i);
			const uint32_t nr_k = infer_conv1d_kernel_from_store(
				store, nr_pfx + ".convs1.0", ch_out, (ch_out == 128u) ? 11u : 7u);
			if ((rc = load_adain_resblock1(store, nr_pfx, ch_out, nr_k, {1u, 3u, 5u}, S,
			                               is_mlx_conv, gen_noise_res_[i], err)) != 0)
				return rc;

			for (size_t j = 0u; j < n_res_k; ++j) {
				const size_t rb_idx = i * n_res_k + j;
				const std::string rb_pfx =
					"decoder.generator.resblocks." + std::to_string(rb_idx);
				if ((rc = load_adain_resblock1(
					     store, rb_pfx, ch_out,
					     cfg_.istftnet.resblock_kernel_sizes[j],
					     cfg_.istftnet.resblock_dilation_sizes[j], S,
					     is_mlx_conv, gen_resblocks_[rb_idx], err)) != 0)
					return rc;
			}
		}

		const uint32_t ch_last = up_init >> n_ups;
		if ((rc = load_conv1d(store, "decoder.generator.conv_post", har_ch, ch_last, 7u, 1u,
		                      1u, 1u, true, is_mlx_conv, gen_conv_post_, err)) != 0)
			return rc;

		ready_ = true;
		return 0;
	}

	int synthesize_chunk(const int32_t *input_ids, uint32_t n_tokens, const float *ref_style,
	                     float speed, bool zero_noise, uint64_t noise_seed,
	                     std::vector<float> &out_pcm_24k, std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "CpuKokoroBackend is not initialized");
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

		const uint32_t T = n_tokens;
		const uint32_t S = cfg_.style_dim;
		const float *s_dec = ref_style;
		const float *s_pred = ref_style + S;

		/* ---- 1. CustomAlbert ---- */
		const uint32_t E_b = cfg_.plbert.embedding_size;
		const uint32_t H_b = cfg_.plbert.hidden_size;
		const uint32_t n_heads = cfg_.plbert.num_attention_heads;
		const uint32_t hd = H_b / n_heads;

		std::vector<float> bert_h(static_cast<size_t>(T) * E_b);
		for (uint32_t t = 0u; t < T; ++t) {
			const float *we =
				bert_word_emb_.data() + static_cast<size_t>(input_ids[t]) * E_b;
			const float *pe = bert_pos_emb_.data() + static_cast<size_t>(t) * E_b;
			const float *te = bert_toktype_emb_.data();
			float *dst = bert_h.data() + static_cast<size_t>(t) * E_b;
			for (uint32_t d = 0u; d < E_b; ++d)
				dst[d] = we[d] + pe[d] + te[d];
		}
		layernorm_seq(bert_emb_ln_w_.data(), bert_emb_ln_b_.data(), E_b, T, 1e-12f, bert_h);

		std::vector<float> h_b;
		linear_seq(bert_map_in_, bert_h.data(), T, h_b);

		std::vector<float> q_buf, k_buf, v_buf, attn_cat, attn_proj, ffn_mid, ffn_out;
		const double inv_sqrt_hd = 1.0 / std::sqrt(static_cast<double>(hd));

		for (uint32_t l = 0u; l < cfg_.plbert.num_hidden_layers; ++l) {
			linear_seq(bert_q_, h_b.data(), T, q_buf);
			linear_seq(bert_k_, h_b.data(), T, k_buf);
			linear_seq(bert_v_, h_b.data(), T, v_buf);
			attn_cat.assign(static_cast<size_t>(T) * H_b, 0.0f);

			std::vector<double> scores(T);
			for (uint32_t h = 0u; h < n_heads; ++h) {
				const uint32_t off = h * hd;
				for (uint32_t tq = 0u; tq < T; ++tq) {
					const float *qp =
						q_buf.data() + static_cast<size_t>(tq) * H_b + off;
					double mx = -std::numeric_limits<double>::infinity();
					for (uint32_t tk = 0u; tk < T; ++tk) {
						const float *kp = k_buf.data() +
						                  static_cast<size_t>(tk) * H_b +
						                  off;
						double dot = 0.0;
						for (uint32_t d = 0u; d < hd; ++d)
							dot += static_cast<double>(qp[d]) *
							       static_cast<double>(kp[d]);
						scores[tk] = dot * inv_sqrt_hd;
						mx = std::max(mx, scores[tk]);
					}
					double sum = 0.0;
					for (uint32_t tk = 0u; tk < T; ++tk) {
						scores[tk] = std::exp(scores[tk] - mx);
						sum += scores[tk];
					}
					float *ao = attn_cat.data() +
					            static_cast<size_t>(tq) * H_b + off;
					for (uint32_t tk = 0u; tk < T; ++tk) {
						const double p = scores[tk] / sum;
						const float *vp = v_buf.data() +
						                  static_cast<size_t>(tk) * H_b +
						                  off;
						for (uint32_t d = 0u; d < hd; ++d)
							ao[d] += static_cast<float>(
								p * static_cast<double>(vp[d]));
					}
				}
			}
			linear_seq(bert_dense_, attn_cat.data(), T, attn_proj);
			for (size_t i = 0u; i < h_b.size(); ++i)
				h_b[i] += attn_proj[i];
			layernorm_seq(bert_attn_ln_w_.data(), bert_attn_ln_b_.data(), H_b, T,
			              1e-12f, h_b);

			linear_seq(bert_ffn_, h_b.data(), T, ffn_mid);
			/* ALBERT hidden_act defaults to gelu_new (tanh approximation). */
			constexpr float kGeluC = 0.7978845608028654f; /* sqrt(2/pi) */
			for (float &v : ffn_mid)
				v = 0.5f * v *
				    (1.0f + std::tanh(kGeluC * (v + 0.044715f * v * v * v)));
			linear_seq(bert_ffn_out_, ffn_mid.data(), T, ffn_out);
			for (size_t i = 0u; i < h_b.size(); ++i)
				h_b[i] += ffn_out[i];
			layernorm_seq(bert_full_ln_w_.data(), bert_full_ln_b_.data(), H_b, T,
			              1e-12f, h_b);
		}

		std::vector<float> d_en_tc;
		linear_seq(bert_encoder_, h_b.data(), T, d_en_tc);
		const uint32_t H = cfg_.hidden_dim;
		std::vector<float> d_en(static_cast<size_t>(H) * T);
		for (uint32_t t = 0u; t < T; ++t) {
			for (uint32_t c = 0u; c < H; ++c)
				d_en[static_cast<size_t>(c) * T + t] =
					d_en_tc[static_cast<size_t>(t) * H + c];
		}

		/* ---- 2. TextEncoder ---- */
		std::vector<float> t_cur(static_cast<size_t>(H) * T);
		for (uint32_t t = 0u; t < T; ++t) {
			const float *row = te_emb_.data() + static_cast<size_t>(input_ids[t]) * H;
			for (uint32_t c = 0u; c < H; ++c)
				t_cur[static_cast<size_t>(c) * T + t] = row[c];
		}
		const uint32_t te_pad = cfg_.text_encoder_kernel_size / 2u;
		for (uint32_t i = 0u; i < cfg_.n_layer; ++i) {
			std::vector<float> c_out;
			uint32_t t_out = 0u;
			conv1d_ct(te_cnn_[i], t_cur.data(), T, te_pad, c_out, t_out);
			/* Transpose [H, T] -> [T, H] for LayerNorm -> back to [H, T] */
			std::vector<float> tc(static_cast<size_t>(T) * H);
			for (uint32_t t = 0u; t < T; ++t)
				for (uint32_t c = 0u; c < H; ++c)
					tc[static_cast<size_t>(t) * H + c] =
						c_out[static_cast<size_t>(c) * T + t];
			layernorm_seq(te_ln_w_[i].data(), te_ln_b_[i].data(), H, T, 1e-5f, tc);
			for (uint32_t t = 0u; t < T; ++t)
				for (uint32_t c = 0u; c < H; ++c)
					t_cur[static_cast<size_t>(c) * T + t] =
						tc[static_cast<size_t>(t) * H + c];
			leaky_relu_inplace(t_cur, 0.2f);
		}
		std::vector<float> t_en;
		run_bilstm_ct(te_lstm_, t_cur.data(), T, t_en);

		/* ---- 3. ProsodyPredictor ---- */
		auto concat_style = [&](const std::vector<float> &x_ct, uint32_t t_len,
		                        const float *style) -> std::vector<float> {
			std::vector<float> xs(static_cast<size_t>(H + S) * t_len);
			std::memcpy(xs.data(), x_ct.data(),
			            static_cast<size_t>(H) * t_len * sizeof(float));
			for (uint32_t s = 0u; s < S; ++s) {
				float *row = xs.data() + static_cast<size_t>(H + s) * t_len;
				std::fill(row, row + t_len, style[s]);
			}
			return xs;
		};

		std::vector<float> d_enc = d_en;
		for (uint32_t i = 0u; i < 3u; ++i) {
			std::vector<float> xs = concat_style(d_enc, T, s_pred);
			std::vector<float> lstm_out;
			run_bilstm_ct(dur_lstms_[i], xs.data(), T, lstm_out);
			d_enc = std::move(lstm_out);
			adaln_ct(dur_adaln_[i], s_pred, T, d_enc);
		}

		std::vector<float> dur_in = concat_style(d_enc, T, s_pred);
		std::vector<float> dur_h;
		run_bilstm_ct(pred_lstm_, dur_in.data(), T, dur_h);

		std::vector<uint32_t> pred_dur(T, 1u);
		uint32_t t_aln = 0u;
		std::vector<float> dur_logits(cfg_.max_dur);
		std::vector<float> dur_vec(H);
		for (uint32_t t = 0u; t < T; ++t) {
			for (uint32_t c = 0u; c < H; ++c)
				dur_vec[c] = dur_h[static_cast<size_t>(c) * T + t];
			linear_vec(dur_proj_, dur_vec.data(), dur_logits.data());
			double sum_sig = 0.0;
			for (uint32_t m = 0u; m < cfg_.max_dur; ++m) {
				const double z = static_cast<double>(dur_logits[m]);
				sum_sig += (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z)))
				                      : (std::exp(z) / (1.0 + std::exp(z)));
			}
			const long d = std::lround(sum_sig / static_cast<double>(speed));
			const uint32_t dc = static_cast<uint32_t>(std::clamp<long>(d, 1L, 100L));
			pred_dur[t] = dc;
			t_aln += dc;
		}
		/* Hard monotonic alignment: en [H, T_aln], asr [H, T_aln] */
		std::vector<float> en_aln(static_cast<size_t>(H) * t_aln);
		std::vector<float> asr_aln(static_cast<size_t>(H) * t_aln);
		uint32_t u = 0u;
		for (uint32_t t = 0u; t < T; ++t) {
			for (uint32_t r = 0u; r < pred_dur[t]; ++r) {
				for (uint32_t c = 0u; c < H; ++c) {
					en_aln[static_cast<size_t>(c) * t_aln + u] =
						d_enc[static_cast<size_t>(c) * T + t];
					asr_aln[static_cast<size_t>(c) * t_aln + u] =
						t_en[static_cast<size_t>(c) * T + t];
				}
				++u;
			}
		}

		std::vector<float> shared_in = concat_style(en_aln, t_aln, s_pred);
		std::vector<float> shared_out;
		run_bilstm_ct(pred_shared_, shared_in.data(), t_aln, shared_out);

		auto run_curve_branch = [&](const AdainResBlkWeights blks[3],
		                            const TtsConv1dF32 &proj, std::vector<float> &out_curve,
		                            uint32_t &t_curve) {
			std::vector<float> cur = shared_out;
			uint32_t t_c = t_aln;
			std::vector<float> nxt;
			for (uint32_t b = 0u; b < 3u; ++b) {
				run_adain_res_blk(blks[b], s_pred, cur, t_c, nxt, t_c);
				cur = std::move(nxt);
			}
			conv1d_ct(proj, cur.data(), t_c, 0u, out_curve, t_curve);
		};

		std::vector<float> f0_curve, n_curve;
		uint32_t t_f0_curve = 0u, t_n_curve = 0u;
		run_curve_branch(f0_blks_, f0_proj_, f0_curve, t_f0_curve);
		run_curve_branch(n_blks_, n_proj_, n_curve, t_n_curve);

		/* ---- 4. Decoder & iSTFTNet Generator ---- */
		std::vector<float> f0_dec, n_dec, asr_res;
		uint32_t t_f0_d = 0u, t_n_d = 0u, t_asr_r = 0u;
		conv1d_ct(dec_f0_conv_, f0_curve.data(), t_f0_curve, 1u, f0_dec, t_f0_d);
		conv1d_ct(dec_n_conv_, n_curve.data(), t_n_curve, 1u, n_dec, t_n_d);
		conv1d_ct(dec_asr_res_, asr_aln.data(), t_aln, 0u, asr_res, t_asr_r);

		auto cat_3 = [](const std::vector<float> &a, uint32_t ca,
		                const std::vector<float> &b, uint32_t cb,
		                const std::vector<float> &c, uint32_t cc,
		                uint32_t t_len) -> std::vector<float> {
			std::vector<float> out(static_cast<size_t>(ca + cb + cc) * t_len);
			std::memcpy(out.data(), a.data(),
			            static_cast<size_t>(ca) * t_len * sizeof(float));
			std::memcpy(out.data() + static_cast<size_t>(ca) * t_len, b.data(),
			            static_cast<size_t>(cb) * t_len * sizeof(float));
			std::memcpy(out.data() + static_cast<size_t>(ca + cb) * t_len, c.data(),
			            static_cast<size_t>(cc) * t_len * sizeof(float));
			return out;
		};

		std::vector<float> dec_x = cat_3(asr_aln, H, f0_dec, 1u, n_dec, 1u, t_aln);
		std::vector<float> dec_tmp;
		uint32_t t_dec = t_aln;
		run_adain_res_blk(dec_encode_, s_dec, dec_x, t_dec, dec_tmp, t_dec);
		dec_x = std::move(dec_tmp);

		const uint32_t M = cfg_.decoder_mid_dim();
		const uint32_t dim_in = cfg_.dim_in;
		for (uint32_t b = 0u; b < 4u; ++b) {
			/* Note: decode[0..3] concatenate [dec_x, asr_res, f0_dec, n_dec] before upsampling at b=3 */
			std::vector<float> cat_in(static_cast<size_t>(M + dim_in + 2u) * t_dec);
			std::memcpy(cat_in.data(), dec_x.data(),
			            static_cast<size_t>(M) * t_dec * sizeof(float));
			std::memcpy(cat_in.data() + static_cast<size_t>(M) * t_dec, asr_res.data(),
			            static_cast<size_t>(dim_in) * t_dec * sizeof(float));
			std::memcpy(cat_in.data() + static_cast<size_t>(M + dim_in) * t_dec,
			            f0_dec.data(), t_dec * sizeof(float));
			std::memcpy(cat_in.data() + static_cast<size_t>(M + dim_in + 1u) * t_dec,
			            n_dec.data(), t_dec * sizeof(float));
			run_adain_res_blk(dec_decode_[b], s_dec, cat_in, t_dec, dec_tmp, t_dec);
			dec_x = std::move(dec_tmp);
		}

		/* Generator source module */
		uint32_t prod_ups = 1u;
		for (uint32_t r : cfg_.istftnet.upsample_rates)
			prod_ups *= r;
		const uint32_t upp = prod_ups * cfg_.istftnet.gen_istft_hop_size;
		const uint32_t l_audio = t_f0_curve * upp;

		std::seed_seq seq{0x4b4f4b4fu, static_cast<uint32_t>(noise_seed),
		                  static_cast<uint32_t>(noise_seed >> 32u)};
		std::mt19937 rng(seq);
		std::normal_distribution<float> norm_dist(0.0f, 1.0f);

		constexpr uint32_t kHarmonics = 9u; /* 1 + harmonic_num(8) */
		std::vector<float> f0_up(l_audio);
		for (uint32_t t = 0u; t < t_f0_curve; ++t)
			std::fill(f0_up.data() + static_cast<size_t>(t) * upp,
			          f0_up.data() + static_cast<size_t>(t + 1u) * upp, f0_curve[t]);

		std::vector<float> sine_merged(l_audio, 0.0f);
		std::vector<double> rad_acc(kHarmonics, 0.0);
		float h_vec[kHarmonics]{};
		for (uint32_t t = 0u; t < l_audio; ++t) {
			const double f0v = static_cast<double>(f0_up[t]);
			const bool voiced = (f0v > 10.0);
			for (uint32_t h = 0u; h < kHarmonics; ++h) {
				const double inc = f0v * static_cast<double>(h + 1u) /
				                   static_cast<double>(cfg_.output_sample_rate);
				rad_acc[h] += inc - std::floor(inc);
				const float noise = zero_noise ? 0.0f
				                               : ((voiced ? 0.003f : 0.1f / 3.0f) *
				                                  norm_dist(rng));
				const float sv = voiced ? (0.1f * static_cast<float>(std::sin(
									  2.0 * kPi * rad_acc[h])))
				                        : 0.0f;
				h_vec[h] = sv + noise;
			}
			float merged = 0.0f;
			linear_vec(gen_source_linear_, h_vec, &merged);
			sine_merged[t] = std::tanh(merged);
		}

		std::vector<float> har_source;
		uint32_t t_har = 0u;
		stft_center_reflect(sine_merged.data(), l_audio, cfg_.istftnet.gen_istft_n_fft,
		                    cfg_.istftnet.gen_istft_hop_size, har_source, t_har);

		/* Generator upsample + AdaINResBlock1 stages */
		std::vector<float> gx = std::move(dec_x);
		uint32_t t_gx = t_dec;
		const size_t n_ups = cfg_.istftnet.upsample_rates.size();
		const size_t n_res_k = cfg_.istftnet.resblock_kernel_sizes.size();
		uint32_t ch_cur = cfg_.istftnet.upsample_initial_channel;

		for (size_t i = 0u; i < n_ups; ++i) {
			leaky_relu_inplace(gx, 0.1f);
			const uint32_t u_rate = cfg_.istftnet.upsample_rates[i];
			const uint32_t u_kern = cfg_.istftnet.upsample_kernel_sizes[i];
			const uint32_t u_pad = (u_kern - u_rate) / 2u;
			std::vector<float> up_out;
			conv_t1d_ct(gen_ups_[i], gx.data(), t_gx, u_pad, 0u, 1u, up_out, t_gx);
			gx = std::move(up_out);
			ch_cur >>= 1u;

			/* ReflectionPad1d((1, 0)) on the final upsample stage */
			if (i + 1u == n_ups) {
				std::vector<float> rpad(static_cast<size_t>(ch_cur) * (t_gx + 1u));
				for (uint32_t c = 0u; c < ch_cur; ++c) {
					const float *sr = gx.data() + static_cast<size_t>(c) * t_gx;
					float *dr =
						rpad.data() + static_cast<size_t>(c) * (t_gx + 1u);
					dr[0] = (t_gx > 1u) ? sr[1] : sr[0];
					std::memcpy(dr + 1u, sr, t_gx * sizeof(float));
				}
				gx = std::move(rpad);
				t_gx += 1u;
			}

			const uint32_t nc_pad = (gen_noise_convs_[i].kernel_size > 1u)
			                                ? (gen_noise_convs_[i].kernel_size / 2u -
			                                   gen_noise_convs_[i].stride / 2u)
			                                : 0u;
			std::vector<float> x_src;
			uint32_t t_src = 0u;
			conv1d_ct(gen_noise_convs_[i], har_source.data(), t_har, nc_pad, x_src,
			          t_src);
			run_adain_resblock1(gen_noise_res_[i], s_dec, t_src, x_src);

			const uint32_t t_add = std::min(t_gx, t_src);
			for (uint32_t c = 0u; c < ch_cur; ++c) {
				float *gr = gx.data() + static_cast<size_t>(c) * t_gx;
				const float *sr = x_src.data() + static_cast<size_t>(c) * t_src;
				for (uint32_t t = 0u; t < t_add; ++t)
					gr[t] += sr[t];
			}

			std::vector<float> xs_sum(gx.size(), 0.0f);
			for (size_t j = 0u; j < n_res_k; ++j) {
				std::vector<float> rb_x = gx;
				run_adain_resblock1(gen_resblocks_[i * n_res_k + j], s_dec, t_gx,
				                    rb_x);
				for (size_t k = 0u; k < xs_sum.size(); ++k)
					xs_sum[k] += rb_x[k];
			}
			const float inv_r = 1.0f / static_cast<float>(n_res_k);
			for (size_t k = 0u; k < gx.size(); ++k)
				gx[k] = xs_sum[k] * inv_r;
		}

		leaky_relu_inplace(gx, 0.01f);
		std::vector<float> post;
		uint32_t t_post = 0u;
		conv1d_ct(gen_conv_post_, gx.data(), t_gx, 3u, post, t_post);

		const uint32_t n_fft = cfg_.istftnet.gen_istft_n_fft;
		const uint32_t n_freqs = n_fft / 2u + 1u;
		std::vector<float> spec(static_cast<size_t>(n_freqs) * t_post);
		std::vector<float> phase(static_cast<size_t>(n_freqs) * t_post);
		for (uint32_t k = 0u; k < n_freqs; ++k) {
			for (uint32_t f = 0u; f < t_post; ++f) {
				const size_t idx = static_cast<size_t>(k) * t_post + f;
				const float log_mag = std::clamp(post[idx], -20.0f, 10.0f);
				spec[idx] = std::exp(log_mag);
				phase[idx] = std::sin(
					post[static_cast<size_t>(n_freqs + k) * t_post + f]);
			}
		}

		istft_center_ola(spec.data(), phase.data(), t_post, n_fft,
		                 cfg_.istftnet.gen_istft_hop_size, out_pcm_24k);
		return 0;
	}

private:
	bool ready_ = false;
	KokoroConfig cfg_;

	/* ALBERT */
	std::vector<float> bert_word_emb_;
	std::vector<float> bert_pos_emb_;
	std::vector<float> bert_toktype_emb_;
	std::vector<float> bert_emb_ln_w_;
	std::vector<float> bert_emb_ln_b_;
	TtsLinearF32 bert_map_in_;
	TtsLinearF32 bert_q_;
	TtsLinearF32 bert_k_;
	TtsLinearF32 bert_v_;
	TtsLinearF32 bert_dense_;
	std::vector<float> bert_attn_ln_w_;
	std::vector<float> bert_attn_ln_b_;
	TtsLinearF32 bert_ffn_;
	TtsLinearF32 bert_ffn_out_;
	std::vector<float> bert_full_ln_w_;
	std::vector<float> bert_full_ln_b_;
	TtsLinearF32 bert_encoder_;

	/* TextEncoder */
	std::vector<float> te_emb_;
	std::vector<TtsConv1dF32> te_cnn_;
	std::vector<std::vector<float>> te_ln_w_;
	std::vector<std::vector<float>> te_ln_b_;
	BiLstmWeights te_lstm_;

	/* ProsodyPredictor */
	BiLstmWeights dur_lstms_[3];
	AdaLayerNormWeights dur_adaln_[3];
	BiLstmWeights pred_lstm_;
	TtsLinearF32 dur_proj_;
	BiLstmWeights pred_shared_;
	AdainResBlkWeights f0_blks_[3];
	TtsConv1dF32 f0_proj_;
	AdainResBlkWeights n_blks_[3];
	TtsConv1dF32 n_proj_;

	/* Decoder & Generator */
	TtsConv1dF32 dec_f0_conv_;
	TtsConv1dF32 dec_n_conv_;
	TtsConv1dF32 dec_asr_res_;
	AdainResBlkWeights dec_encode_;
	AdainResBlkWeights dec_decode_[4];

	TtsLinearF32 gen_source_linear_;
	std::vector<TtsConvTranspose1dF32> gen_ups_;
	std::vector<TtsConv1dF32> gen_noise_convs_;
	std::vector<AdaINResBlock1Weights> gen_noise_res_;
	std::vector<AdaINResBlock1Weights> gen_resblocks_;
	TtsConv1dF32 gen_conv_post_;
};

} /* namespace */

int kokoro_load_voicepack(const std::string &model_dir, std::string_view voice_spec,
                          KokoroVoicePack &out, std::string &resolved_voice, std::string *err,
                          uint32_t expected_cols)
{
	out = KokoroVoicePack{};
	resolved_voice.clear();
	if (model_dir.empty()) {
		set_err(err, "Kokoro model_dir is empty");
		return -EINVAL;
	}
	std::vector<KokoroVoiceBlendTerm> terms;
	if (!KokoroConfig::parse_voice_blend(voice_spec, terms)) {
		set_err(err, "invalid Kokoro voice specification: " + std::string(voice_spec));
		return -EINVAL;
	}

	uint32_t min_rows = UINT32_MAX;
	std::vector<KokoroVoicePack> packs(terms.size());
	for (size_t i = 0u; i < terms.size(); ++i) {
		const std::string &vname = terms[i].name;
		if (!resolved_voice.empty())
			resolved_voice.push_back(',');
		resolved_voice += vname;

		const std::string st_path =
			hf_join_path(hf_join_path(model_dir, "voices"), vname + ".safetensors");
		const std::string pt_path =
			hf_join_path(hf_join_path(model_dir, "voices"), vname + ".pt");

		int rc = load_single_voicepack_safetensors(st_path, expected_cols, packs[i], err);
		if (rc != 0) {
			std::string pt_err;
			rc = load_single_voicepack_pt(pt_path, expected_cols, packs[i], &pt_err);
			if (rc != 0) {
				set_err(err, "unknown or missing Kokoro voice '" + vname + "'");
				return rc;
			}
			if (err)
				err->clear();
		}
		min_rows = std::min(min_rows, packs[i].rows);
	}

	out.rows = min_rows;
	out.cols = expected_cols;
	out.data.assign(static_cast<size_t>(min_rows) * expected_cols, 0.0f);
	for (size_t i = 0u; i < terms.size(); ++i) {
		const float w = terms[i].weight;
		const size_t n = out.data.size();
		for (size_t k = 0u; k < n; ++k)
			out.data[k] += w * packs[i].data[k];
	}
	return 0;
}

std::unique_ptr<KokoroBackend> create_cpu_kokoro_backend()
{
	return std::make_unique<CpuKokoroBackend>();
}

} /* namespace cinder */
