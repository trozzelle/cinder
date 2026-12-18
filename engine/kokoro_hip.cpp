/*
 * Cinder: engine/kokoro_hip.cpp
 *
 * HipKokoroBackend: Kokoro-82M (PLBERT + TextEncoder + ProsodyPredictor +
 * StyleTTS2 Decoder + iSTFTNet Generator) on an AMD Radeon AI PRO R9700
 * (gfx1201).
 *
 * ADR 0002 compliant: loads all checkpoint weights exclusively via
 * ModelStore::materialize_bundle() + dequant_weight_row() with zero
 * WeightFormat::* or non-GGUF GgmlType references, handles both PyTorch and
 * MLX tensor layouts, uploads FP32 weights, and executes all stages on an
 * owned HIP stream via engine/kernels/{tts_extra_ops,tts_ops,encoder_ops}.hip.
 */
#include "kokoro_backend.h"

#include "artifact_paths.h"
#include "ggml_dequant.h"
#include "hf_config.h"
#include "quant_format.h"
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
constexpr uint32_t kKokoroMaxLstmHidden = 1024u;
constexpr uint32_t kKokoroMaxBertHeadDim = 256u;
constexpr uint32_t kMaxKernelElems = std::numeric_limits<uint32_t>::max() - 255u;

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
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
		std::fprintf(stderr, "HipKokoroBackend: missing symbol '%s'\n", name);
		out = nullptr;
		return false;
	}
	std::memcpy(&out, &sym, sizeof(out));
	return true;
}

/* ---- Host weight materialization (ADR 0002 compliant) ---- */

int materialize_rows(const ModelStore &store, const TensorView &tv, uint64_t rows, uint64_t cols,
                     std::vector<float> &dst, std::string *err)
{
	uint64_t total = 0u;
	if (rows == 0u || cols == 0u || __builtin_mul_overflow(rows, cols, &total) ||
	    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
	    tv.nelements() != total) {
		set_err(err, "Kokoro tensor shape mismatch on " + tv.name);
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

struct BiLstmDirHost {
	uint32_t input_dim = 0u;
	uint32_t hidden_dim = 0u;
	std::vector<float> w_ih;
	std::vector<float> w_hh;
	std::vector<float> bias;
};

struct BiLstmHost {
	BiLstmDirHost fwd;
	BiLstmDirHost bwd;
};

int load_bilstm(const ModelStore &store, const std::string &prefix, uint32_t input_dim,
                uint32_t hidden_dim, bool is_mlx, BiLstmHost &dst, std::string *err)
{
	auto load_dir = [&](bool reverse, BiLstmDirHost &dw) -> int {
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

struct AdaLayerNormHost {
	TtsLinearF32 fc;
	uint32_t dim = 0u;
};

struct AdainResBlkHost {
	AdaLayerNormHost norm1;
	AdaLayerNormHost norm2;
	TtsConv1dF32 conv1;
	TtsConv1dF32 conv2;
	TtsConv1dF32 conv1x1;
	bool has_conv1x1 = false;
	bool upsample = false;
	TtsConvTranspose1dF32 pool;
	uint32_t dim_in = 0u;
	uint32_t dim_out = 0u;
};

struct AdaINResBlock1Host {
	uint32_t channels = 0u;
	TtsConv1dF32 convs1[3];
	TtsConv1dF32 convs2[3];
	AdaLayerNormHost adain1[3];
	AdaLayerNormHost adain2[3];
	std::vector<float> alpha1[3];
	std::vector<float> alpha2[3];
};

int load_adain_res_blk(const ModelStore &store, const std::string &prefix, uint32_t dim_in,
                       uint32_t dim_out, uint32_t style_dim, bool upsample, bool archive_is_mlx,
                       AdainResBlkHost &dst, std::string *err)
{
	dst = AdainResBlkHost{};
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
                         bool archive_is_mlx, AdaINResBlock1Host &dst, std::string *err)
{
	if (dilations.size() != 3u) {
		set_err(err, "AdaINResBlock1 requires 3 dilations");
		return -EINVAL;
	}
	dst = AdaINResBlock1Host{};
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

struct KokoroHostWeights {
	std::vector<float> bert_word_emb;
	std::vector<float> bert_pos_emb;
	std::vector<float> bert_toktype_emb;
	std::vector<float> bert_emb_ln_w;
	std::vector<float> bert_emb_ln_b;
	TtsLinearF32 bert_map_in;
	TtsLinearF32 bert_q;
	TtsLinearF32 bert_k;
	TtsLinearF32 bert_v;
	TtsLinearF32 bert_dense;
	std::vector<float> bert_attn_ln_w;
	std::vector<float> bert_attn_ln_b;
	TtsLinearF32 bert_ffn;
	TtsLinearF32 bert_ffn_out;
	std::vector<float> bert_full_ln_w;
	std::vector<float> bert_full_ln_b;
	TtsLinearF32 bert_encoder;

	std::vector<float> te_emb;
	std::vector<TtsConv1dF32> te_cnn;
	std::vector<std::vector<float>> te_ln_w;
	std::vector<std::vector<float>> te_ln_b;
	BiLstmHost te_lstm;

	BiLstmHost dur_lstms[3];
	AdaLayerNormHost dur_adaln[3];
	BiLstmHost pred_lstm;
	TtsLinearF32 dur_proj;
	BiLstmHost pred_shared;
	AdainResBlkHost f0_blks[3];
	TtsConv1dF32 f0_proj;
	AdainResBlkHost n_blks[3];
	TtsConv1dF32 n_proj;

	TtsConv1dF32 dec_f0_conv;
	TtsConv1dF32 dec_n_conv;
	TtsConv1dF32 dec_asr_res;
	AdainResBlkHost dec_encode;
	AdainResBlkHost dec_decode[4];

	TtsLinearF32 gen_source_linear;
	std::vector<TtsConvTranspose1dF32> gen_ups;
	std::vector<TtsConv1dF32> gen_noise_convs;
	std::vector<AdaINResBlock1Host> gen_noise_res;
	std::vector<AdaINResBlock1Host> gen_resblocks;
	TtsConv1dF32 gen_conv_post;
};

/* ---- Device structures ---- */

struct DevVec {
	void *p = nullptr;
	uint32_t n = 0u;
};

struct DevMatF32 {
	void *w = nullptr;
	uint32_t rows = 0u;
	uint32_t cols = 0u;
};

struct DevLinearF32 {
	DevMatF32 w;
	DevVec b;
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

struct DevBiLstmDirF32 {
	uint32_t input_dim = 0u;
	uint32_t hidden_dim = 0u;
	DevMatF32 w_ih;
	DevMatF32 w_hh;
	DevVec bias;
};

struct DevBiLstmF32 {
	DevBiLstmDirF32 fwd;
	DevBiLstmDirF32 bwd;
};

struct DevAdaNormF32 {
	DevLinearF32 fc;
	uint32_t dim = 0u;
};

struct DevAdainResBlkF32 {
	DevAdaNormF32 norm1;
	DevAdaNormF32 norm2;
	DevConv1dF32 conv1;
	DevConv1dF32 conv2;
	DevConv1dF32 conv1x1;
	bool has_conv1x1 = false;
	bool upsample = false;
	DevConvTranspose1dF32 pool;
	uint32_t dim_in = 0u;
	uint32_t dim_out = 0u;
};

struct DevAdaINResBlock1F32 {
	uint32_t channels = 0u;
	DevConv1dF32 convs1[3];
	DevConv1dF32 convs2[3];
	DevAdaNormF32 adain1[3];
	DevAdaNormF32 adain2[3];
	DevVec alpha1[3];
	DevVec alpha2[3];
};

struct ScratchBuf {
	void *p = nullptr;
	size_t cap = 0u;
};

class HipKokoroBackend final : public KokoroBackend
{
public:
	HipKokoroBackend()
	{
		std::memset(&api_, 0, sizeof(api_));
		std::memset(&fn_, 0, sizeof(fn_));
	}

	~HipKokoroBackend() override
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

	int init(const ModelStore &store, const KokoroConfig &cfg, std::string *err) override
	{
		cleanup();
		if (!store.is_open()) {
			set_err(err, "Kokoro ModelStore is not open");
			return -EINVAL;
		}
		if (!cfg.valid()) {
			set_err(err, "invalid KokoroConfig");
			return -EINVAL;
		}
		if (cfg.hidden_dim / 2u > kKokoroMaxLstmHidden) {
			set_err(err, "HipKokoroBackend: hidden_dim/2 exceeds LSTM kernel bound");
			return -EINVAL;
		}
		if (cfg.plbert.hidden_size / cfg.plbert.num_attention_heads >
		    kKokoroMaxBertHeadDim) {
			set_err(err, "HipKokoroBackend: ALBERT head_dim exceeds attention bound");
			return -EINVAL;
		}
		if (cfg.istftnet.gen_istft_n_fft < 2u ||
		    (cfg.istftnet.gen_istft_n_fft % 2u) != 0u ||
		    cfg.istftnet.gen_istft_hop_size == 0u) {
			set_err(err, "HipKokoroBackend: invalid iSTFT configuration");
			return -EINVAL;
		}

		KokoroHostWeights hw;
		int rc = load_host_weights(store, cfg, hw, err);
		if (rc != 0)
			return rc;

		rc = init_runtime(err);
		if (rc == 0)
			rc = upload_weights(hw, cfg, err);
		if (rc != 0) {
			cleanup();
			return rc;
		}

		cfg_ = cfg;
		ready_ = true;
		return 0;
	}

	int synthesize_chunk(const int32_t *input_ids, uint32_t n_tokens, const float *ref_style,
	                     float speed, bool zero_noise, uint64_t noise_seed,
	                     std::vector<float> &out_pcm_24k, std::string *err) override
	{
		out_pcm_24k.clear();
		if (!ready_) {
			set_err(err, "HipKokoroBackend is not initialized");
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

		const int rc = synthesize_chunk_impl(input_ids, n_tokens, ref_style, speed,
		                                     zero_noise, noise_seed, out_pcm_24k, err);
		const int src = sync();
		if (rc != 0) {
			out_pcm_24k.clear();
			return rc;
		}
		if (src != 0) {
			out_pcm_24k.clear();
			set_err(err, "HipKokoroBackend: HIP stream synchronize failed");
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
		hipFunction_t layernorm_rows;
		hipFunction_t bidir_attn;
		hipFunction_t gemm_f32;
		hipFunction_t transpose;
		hipFunction_t gelu_new;
		hipFunction_t layernorm_ct;
		hipFunction_t conv1d;
		hipFunction_t conv_t1d;
		hipFunction_t snake1d;
		hipFunction_t leaky_relu;
		hipFunction_t bert_embed;
		hipFunction_t embed_ct;
		hipFunction_t bilstm;
		hipFunction_t adaln_ct;
		hipFunction_t adain1d_ct;
		hipFunction_t concat_style;
		hipFunction_t align_gather;
		hipFunction_t upsample_2x;
		hipFunction_t add_scale;
		hipFunction_t reflect_pad_left1;
		hipFunction_t add_ct_prefix;
		hipFunction_t accum_scale;
		hipFunction_t sine_phase;
		hipFunction_t sinegen;
		hipFunction_t stft;
		hipFunction_t istft_ola;
	};

	struct Alloc {
		void *p = nullptr;
		size_t bytes = 0u;
	};

	int load_host_weights(const ModelStore &store, const KokoroConfig &cfg,
	                      KokoroHostWeights &hw, std::string *err)
	{
		const bool is_mlx_norm =
			(store.find_tensor("text_encoder.cnn.0.1.weight") != nullptr);
		const bool is_mlx_lstm =
			(store.find_tensor("text_encoder.lstm.Wx_forward") != nullptr);
		bool is_mlx_conv = is_mlx_norm || is_mlx_lstm;
		if (const TensorView *c0 = store.find_tensor("text_encoder.cnn.0.0.weight_v");
		    c0 && c0->ndims == 3u) {
			if (c0->dims[1] == cfg.text_encoder_kernel_size &&
			    c0->dims[0] == cfg.hidden_dim)
				is_mlx_conv = true;
			else if (c0->dims[1] == cfg.hidden_dim &&
			         c0->dims[0] == cfg.text_encoder_kernel_size)
				is_mlx_conv = false;
		}

		const uint32_t E_b = cfg.plbert.embedding_size;
		const uint32_t H_b = cfg.plbert.hidden_size;
		const uint32_t I_b = cfg.plbert.intermediate_size;
		const uint32_t H = cfg.hidden_dim;
		const uint32_t H_half = H / 2u;
		const uint32_t S = cfg.style_dim;
		const uint32_t D_enc = H + S;

		int rc = 0;
		if ((rc = load_2d(store, "bert.embeddings.word_embeddings.weight", cfg.n_token, E_b,
		                  false, hw.bert_word_emb, err)) != 0 ||
		    (rc = load_2d(store, "bert.embeddings.position_embeddings.weight",
		                  cfg.plbert.max_position_embeddings, E_b, false, hw.bert_pos_emb,
		                  err)) != 0 ||
		    (rc = load_2d(store, "bert.embeddings.token_type_embeddings.weight",
		                  cfg.plbert.type_vocab_size, E_b, false, hw.bert_toktype_emb,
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

		if ((rc = load_2d(store, "text_encoder.embedding.weight", cfg.n_token, H, false,
		                  hw.te_emb, err)) != 0)
			return rc;
		hw.te_cnn.resize(cfg.n_layer);
		hw.te_ln_w.resize(cfg.n_layer);
		hw.te_ln_b.resize(cfg.n_layer);
		const uint32_t te_k = cfg.text_encoder_kernel_size;
		for (uint32_t i = 0u; i < cfg.n_layer; ++i) {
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
		    (rc = load_linear(store, "predictor.duration_proj.linear_layer", cfg.max_dur, H,
		                      true, hw.dur_proj, err)) != 0 ||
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

		const uint32_t M = cfg.decoder_mid_dim();
		const uint32_t dim_in = cfg.dim_in;
		const uint32_t dec_ch_in = cfg.decoder_block_in_dim();
		const uint32_t up_init = cfg.decoder_final_dim();
		if ((rc = load_conv1d(store, "decoder.F0_conv", 1u, 1u, 3u, 2u, 1u, 1u, true,
		                      is_mlx_conv, hw.dec_f0_conv, err)) != 0 ||
		    (rc = load_conv1d(store, "decoder.N_conv", 1u, 1u, 3u, 2u, 1u, 1u, true,
		                      is_mlx_conv, hw.dec_n_conv, err)) != 0 ||
		    (rc = load_conv1d(store, "decoder.asr_res.0", dim_in, H, 1u, 1u, 1u, 1u, true,
		                      is_mlx_conv, hw.dec_asr_res, err)) != 0 ||
		    (rc = load_adain_res_blk(store, "decoder.encode", cfg.decoder_encode_in_dim(),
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

		const uint32_t n_fft = cfg.istftnet.gen_istft_n_fft;
		const uint32_t har_ch = n_fft + 2u;
		if ((rc = load_linear(store, "decoder.generator.m_source.l_linear", 1u, 9u, true,
		                      hw.gen_source_linear, err)) != 0)
			return rc;

		const size_t n_ups = cfg.istftnet.upsample_rates.size();
		const size_t n_res_k = cfg.istftnet.resblock_kernel_sizes.size();
		hw.gen_ups.resize(n_ups);
		hw.gen_noise_convs.resize(n_ups);
		hw.gen_noise_res.resize(n_ups);
		hw.gen_resblocks.resize(n_ups * n_res_k);

		for (size_t i = 0u; i < n_ups; ++i) {
			const uint32_t ch_in = up_init >> i;
			const uint32_t ch_out = ch_in >> 1u;
			const uint32_t u_rate = cfg.istftnet.upsample_rates[i];
			const uint32_t u_kern = cfg.istftnet.upsample_kernel_sizes[i];
			if ((rc = load_conv_t1d(store, "decoder.generator.ups." + std::to_string(i),
			                        ch_in, ch_out, u_kern, u_rate, 1u, true,
			                        is_mlx_conv, hw.gen_ups[i], err)) != 0)
				return rc;

			uint32_t nc_k = 1u;
			uint32_t nc_s = 1u;
			if (i + 1u < n_ups) {
				uint32_t prod = 1u;
				for (size_t j = i + 1u; j < n_ups; ++j)
					prod *= cfg.istftnet.upsample_rates[j];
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
					     cfg.istftnet.resblock_kernel_sizes[j],
					     cfg.istftnet.resblock_dilation_sizes[j], S,
					     is_mlx_conv, hw.gen_resblocks[rb_idx], err)) != 0)
					return rc;
			}
		}

		const uint32_t ch_last = up_init >> n_ups;
		return load_conv1d(store, "decoder.generator.conv_post", har_ch, ch_last, 7u, 1u,
		                   1u, 1u, true, is_mlx_conv, hw.gen_conv_post, err);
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
			set_err(err, "HipKokoroBackend: could not locate libamdhip64.dylib (set "
			             "CINDER_HIP_LIB)");
			return -ENODEV;
		}
		void *dl = dlopen(lib.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
		if (!dl) {
			set_err(err, std::string("HipKokoroBackend: dlopen failed: ") + dlerror());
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
			set_err(err, "HipKokoroBackend: HIP runtime missing required symbols");
			return -ENOSYS;
		}
		api_ = a;

		int count = 0;
		if (api_.hipInit(0u) != kHipSuccess ||
		    api_.hipGetDeviceCount(&count) != kHipSuccess || count < 1) {
			set_err(err, "HipKokoroBackend: no HIP device available");
			return -ENODEV;
		}
		if (api_.hipSetDevice(0) != kHipSuccess) {
			set_err(err, "HipKokoroBackend: hipSetDevice(0) failed");
			return -EIO;
		}
		char dev_name[128];
		std::memset(dev_name, 0, sizeof(dev_name));
		(void)api_.hipDeviceGetName(dev_name, static_cast<int>(sizeof(dev_name)), 0);
		if (api_.hipStreamCreateWithFlags(&stream_, kHipStreamNonBlocking) != kHipSuccess ||
		    !stream_ ||
		    api_.hipEventCreateWithFlags(&event_, kHipEventDisableTiming) != kHipSuccess ||
		    !event_) {
			set_err(err, "HipKokoroBackend: stream / event creation failed");
			return -EIO;
		}

		const std::string code = resolve_code_path();
		if (code.empty()) {
			set_err(err, "HipKokoroBackend: could not locate r9700_ops.hsaco (set "
			             "CINDER_HSACO)");
			return -ENOENT;
		}
		std::vector<uint8_t> bytes;
		if (!read_binary_file(code, bytes)) {
			set_err(err, "HipKokoroBackend: failed reading code object '" + code + "'");
			return -ENOENT;
		}
		const bool is_elf = bytes.size() >= 64u && bytes[0] == 0x7Fu && bytes[1] == 'E' &&
		                    bytes[2] == 'L' && bytes[3] == 'F';
		const bool is_bundle =
			bytes.size() >= 64u &&
			std::memcmp(bytes.data(), "__CLANG_OFFLOAD_BUNDLE__", 24u) == 0;
		if (!is_elf && !is_bundle) {
			set_err(err,
			        "HipKokoroBackend: invalid code-object header in '" + code + "'");
			return -EINVAL;
		}
		if (api_.hipModuleLoadData(&module_, bytes.data()) != kHipSuccess || !module_) {
			set_err(err, "HipKokoroBackend: module load failed for '" + code + "'");
			return -EINVAL;
		}

		struct Spec {
			const char *name;
			hipFunction_t Fns::*slot;
		};
		static const Spec kSpecs[] = {
			{"layernorm_rows_f32", &Fns::layernorm_rows},
			{"bidir_gqa_attention_f32", &Fns::bidir_attn},
			{"tts_gemm_f32", &Fns::gemm_f32},
			{"tts_transpose_f32", &Fns::transpose},
			{"tts_extra_gelu_new_f32", &Fns::gelu_new},
			{"tts_layernorm_f32", &Fns::layernorm_ct},
			{"tts_extra_conv1d_f32", &Fns::conv1d},
			{"tts_extra_conv_transpose1d_f32", &Fns::conv_t1d},
			{"tts_extra_snake1d_f32", &Fns::snake1d},
			{"tts_extra_leaky_relu_f32", &Fns::leaky_relu},
			{"tts_extra_kokoro_bert_embed_f32", &Fns::bert_embed},
			{"tts_extra_embed_ct_f32", &Fns::embed_ct},
			{"tts_extra_kokoro_bilstm_f32", &Fns::bilstm},
			{"tts_extra_adaln_ct_f32", &Fns::adaln_ct},
			{"tts_extra_adain1d_ct_f32", &Fns::adain1d_ct},
			{"tts_extra_concat_style_f32", &Fns::concat_style},
			{"tts_extra_kokoro_align_gather_f32", &Fns::align_gather},
			{"tts_extra_upsample_2x_f32", &Fns::upsample_2x},
			{"tts_extra_add_scale_f32", &Fns::add_scale},
			{"tts_extra_reflect_pad_left1_f32", &Fns::reflect_pad_left1},
			{"tts_extra_add_ct_prefix_f32", &Fns::add_ct_prefix},
			{"tts_extra_accum_scale_f32", &Fns::accum_scale},
			{"tts_extra_kokoro_sine_phase_f32", &Fns::sine_phase},
			{"tts_extra_kokoro_sinegen_f32", &Fns::sinegen},
			{"tts_extra_kokoro_stft_f32", &Fns::stft},
			{"tts_extra_kokoro_istft_ola_f32", &Fns::istft_ola},
		};
		for (const auto &spec : kSpecs) {
			hipFunction_t &fn = fn_.*(spec.slot);
			if (api_.hipModuleGetFunction(&fn, module_, spec.name) != kHipSuccess ||
			    !fn) {
				set_err(err,
				        std::string(
						"HipKokoroBackend: code object missing kernel '") +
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
		cfg_ = KokoroConfig{};
		ready_ = false;

		bert_word_emb_ = DevVec{};
		bert_pos_emb_ = DevVec{};
		bert_toktype_emb_ = DevVec{};
		bert_emb_ln_w_ = DevVec{};
		bert_emb_ln_b_ = DevVec{};
		bert_map_in_ = DevLinearF32{};
		bert_q_ = DevLinearF32{};
		bert_k_ = DevLinearF32{};
		bert_v_ = DevLinearF32{};
		bert_dense_ = DevLinearF32{};
		bert_attn_ln_w_ = DevVec{};
		bert_attn_ln_b_ = DevVec{};
		bert_ffn_ = DevLinearF32{};
		bert_ffn_out_ = DevLinearF32{};
		bert_full_ln_w_ = DevVec{};
		bert_full_ln_b_ = DevVec{};
		bert_encoder_ = DevLinearF32{};

		te_emb_ = DevVec{};
		te_cnn_.clear();
		te_ln_w_.clear();
		te_ln_b_.clear();
		te_lstm_ = DevBiLstmF32{};

		for (int i = 0; i < 3; ++i) {
			dur_lstms_[i] = DevBiLstmF32{};
			dur_adaln_[i] = DevAdaNormF32{};
			f0_blks_[i] = DevAdainResBlkF32{};
			n_blks_[i] = DevAdainResBlkF32{};
		}
		pred_lstm_ = DevBiLstmF32{};
		dur_proj_ = DevLinearF32{};
		pred_shared_ = DevBiLstmF32{};
		f0_proj_ = DevConv1dF32{};
		n_proj_ = DevConv1dF32{};

		dec_f0_conv_ = DevConv1dF32{};
		dec_n_conv_ = DevConv1dF32{};
		dec_asr_res_ = DevConv1dF32{};
		dec_encode_ = DevAdainResBlkF32{};
		for (int i = 0; i < 4; ++i)
			dec_decode_[i] = DevAdainResBlkF32{};

		gen_source_linear_ = DevLinearF32{};
		gen_ups_.clear();
		gen_noise_convs_.clear();
		gen_noise_res_.clear();
		gen_resblocks_.clear();
		gen_conv_post_ = DevConv1dF32{};
		stft_win_ = DevVec{};
		stft_tw_ = nullptr;

		reset_scratch(d_ids_);
		reset_scratch(d_style_);
		reset_scratch(d_align_src_);
		reset_scratch(d_bert_e_);
		reset_scratch(d_bert_h_);
		reset_scratch(d_bert_q_);
		reset_scratch(d_bert_k_);
		reset_scratch(d_bert_v_);
		reset_scratch(d_bert_attn_);
		reset_scratch(d_bert_ffn_);
		reset_scratch(d_en_tc_);
		reset_scratch(d_d_en_);
		reset_scratch(d_t_cur_);
		reset_scratch(d_t_en_);
		reset_scratch(d_d_enc_);
		reset_scratch(d_dur_h_);
		reset_scratch(d_dur_logits_);
		reset_scratch(d_ct_tmp_a_);
		reset_scratch(d_lstm_in_tc_);
		reset_scratch(d_lstm_ih_fwd_);
		reset_scratch(d_lstm_ih_bwd_);
		reset_scratch(d_style_gb_);
		reset_scratch(d_en_aln_);
		reset_scratch(d_asr_aln_);
		reset_scratch(d_shared_in_);
		reset_scratch(d_shared_out_);
		reset_scratch(d_f0_curve_);
		reset_scratch(d_n_curve_);
		reset_scratch(d_f0_dec_);
		reset_scratch(d_n_dec_);
		reset_scratch(d_asr_res_);
		reset_scratch(d_curve_a_);
		reset_scratch(d_curve_b_);
		reset_scratch(d_blk_h1_);
		reset_scratch(d_blk_h2_);
		reset_scratch(d_blk_c1_);
		reset_scratch(d_blk_sc_);
		reset_scratch(d_dec_x_);
		reset_scratch(d_dec_tmp_);
		reset_scratch(d_dec_cat_);
		reset_scratch(d_gen_a_);
		reset_scratch(d_gen_b_);
		reset_scratch(d_gen_xs_sum_);
		reset_scratch(d_gen_rb_x_);
		reset_scratch(d_gen_x_src_);
		reset_scratch(d_rb_xt_);
		reset_scratch(d_rb_c1_);
		reset_scratch(d_rad_base_);
		reset_scratch(d_sine_);
		reset_scratch(d_noise_9_);
		reset_scratch(d_har_);
		reset_scratch(d_post_);
		reset_scratch(d_pcm_);
		host_align_scratch_.clear();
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
			set_err(err, std::string("HipKokoroBackend: vector too large: ") + what);
			return -EINVAL;
		}
		out.p = alloc_dev(v.size() * sizeof(float));
		if (!out.p) {
			set_err(err, "HipKokoroBackend: device allocation failed");
			return -ENOMEM;
		}
		out.n = static_cast<uint32_t>(v.size());
		const int rc = upload(out.p, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err, std::string("HipKokoroBackend: upload failed for ") + what);
		return rc;
	}

	int upload_mat_f32(const std::vector<float> &v, uint64_t rows, uint64_t cols,
	                   DevMatF32 &out, std::string *err, const char *what)
	{
		out = DevMatF32{};
		if (rows == 0u || cols == 0u || v.size() != rows * cols ||
		    rows > std::numeric_limits<uint32_t>::max() ||
		    cols > std::numeric_limits<uint32_t>::max()) {
			set_err(err, std::string("HipKokoroBackend: matrix shape error: ") + what);
			return -EINVAL;
		}
		out.w = alloc_dev(v.size() * sizeof(float));
		if (!out.w) {
			set_err(err, "HipKokoroBackend: device allocation failed");
			return -ENOMEM;
		}
		out.rows = static_cast<uint32_t>(rows);
		out.cols = static_cast<uint32_t>(cols);
		const int rc = upload(out.w, v.data(), v.size() * sizeof(float));
		if (rc != 0)
			set_err(err, std::string("HipKokoroBackend: upload failed for ") + what);
		return rc;
	}

	int upload_linear(const TtsLinearF32 &src, DevLinearF32 &dst, std::string *err,
	                  const char *what)
	{
		int rc = upload_mat_f32(src.weight, src.out_dim, src.in_dim, dst.w, err, what);
		if (rc == 0)
			rc = upload_vec_f32(src.bias, dst.b, err, what);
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

	int upload_bilstm(const BiLstmHost &src, DevBiLstmF32 &dst, std::string *err,
	                  const char *what)
	{
		auto up_dir = [&](const BiLstmDirHost &sd, DevBiLstmDirF32 &dd) -> int {
			dd.input_dim = sd.input_dim;
			dd.hidden_dim = sd.hidden_dim;
			const uint32_t g4 = 4u * sd.hidden_dim;
			int rc = upload_mat_f32(sd.w_ih, g4, sd.input_dim, dd.w_ih, err, what);
			if (rc == 0)
				rc = upload_mat_f32(sd.w_hh, g4, sd.hidden_dim, dd.w_hh, err, what);
			if (rc == 0)
				rc = upload_vec_f32(sd.bias, dd.bias, err, what);
			return rc;
		};
		int rc = up_dir(src.fwd, dst.fwd);
		if (rc == 0)
			rc = up_dir(src.bwd, dst.bwd);
		return rc;
	}

	int upload_adain_res_blk(const AdainResBlkHost &src, DevAdainResBlkF32 &dst,
	                         std::string *err, const char *what)
	{
		dst.dim_in = src.dim_in;
		dst.dim_out = src.dim_out;
		dst.has_conv1x1 = src.has_conv1x1;
		dst.upsample = src.upsample;
		dst.norm1.dim = src.norm1.dim;
		dst.norm2.dim = src.norm2.dim;
		int rc = upload_linear(src.norm1.fc, dst.norm1.fc, err, what);
		if (rc == 0)
			rc = upload_linear(src.norm2.fc, dst.norm2.fc, err, what);
		if (rc == 0)
			rc = upload_conv1d(src.conv1, dst.conv1, err, what);
		if (rc == 0)
			rc = upload_conv1d(src.conv2, dst.conv2, err, what);
		if (rc == 0 && src.has_conv1x1)
			rc = upload_conv1d(src.conv1x1, dst.conv1x1, err, what);
		if (rc == 0 && src.upsample)
			rc = upload_conv_t1d(src.pool, dst.pool, err, what);
		return rc;
	}

	int upload_adain_resblock1(const AdaINResBlock1Host &src, DevAdaINResBlock1F32 &dst,
	                           std::string *err, const char *what)
	{
		dst.channels = src.channels;
		int rc = 0;
		for (uint32_t m = 0u; rc == 0 && m < 3u; ++m) {
			dst.adain1[m].dim = src.adain1[m].dim;
			dst.adain2[m].dim = src.adain2[m].dim;
			rc = upload_conv1d(src.convs1[m], dst.convs1[m], err, what);
			if (rc == 0)
				rc = upload_conv1d(src.convs2[m], dst.convs2[m], err, what);
			if (rc == 0)
				rc = upload_linear(src.adain1[m].fc, dst.adain1[m].fc, err, what);
			if (rc == 0)
				rc = upload_linear(src.adain2[m].fc, dst.adain2[m].fc, err, what);
			if (rc == 0)
				rc = upload_vec_f32(src.alpha1[m], dst.alpha1[m], err, what);
			if (rc == 0)
				rc = upload_vec_f32(src.alpha2[m], dst.alpha2[m], err, what);
		}
		return rc;
	}

	int upload_weights(const KokoroHostWeights &hw, const KokoroConfig &cfg, std::string *err)
	{
		int rc = 0;
		if ((rc = upload_vec_f32(hw.bert_word_emb, bert_word_emb_, err, "bert.word")) !=
		            0 ||
		    (rc = upload_vec_f32(hw.bert_pos_emb, bert_pos_emb_, err, "bert.pos")) != 0 ||
		    (rc = upload_vec_f32(hw.bert_toktype_emb, bert_toktype_emb_, err,
		                         "bert.toktype")) != 0 ||
		    (rc = upload_vec_f32(hw.bert_emb_ln_w, bert_emb_ln_w_, err, "bert.emb_ln_w")) !=
		            0 ||
		    (rc = upload_vec_f32(hw.bert_emb_ln_b, bert_emb_ln_b_, err, "bert.emb_ln_b")) !=
		            0 ||
		    (rc = upload_linear(hw.bert_map_in, bert_map_in_, err, "bert.map_in")) != 0 ||
		    (rc = upload_linear(hw.bert_q, bert_q_, err, "bert.q")) != 0 ||
		    (rc = upload_linear(hw.bert_k, bert_k_, err, "bert.k")) != 0 ||
		    (rc = upload_linear(hw.bert_v, bert_v_, err, "bert.v")) != 0 ||
		    (rc = upload_linear(hw.bert_dense, bert_dense_, err, "bert.dense")) != 0 ||
		    (rc = upload_vec_f32(hw.bert_attn_ln_w, bert_attn_ln_w_, err,
		                         "bert.attn_ln_w")) != 0 ||
		    (rc = upload_vec_f32(hw.bert_attn_ln_b, bert_attn_ln_b_, err,
		                         "bert.attn_ln_b")) != 0 ||
		    (rc = upload_linear(hw.bert_ffn, bert_ffn_, err, "bert.ffn")) != 0 ||
		    (rc = upload_linear(hw.bert_ffn_out, bert_ffn_out_, err, "bert.ffn_out")) !=
		            0 ||
		    (rc = upload_vec_f32(hw.bert_full_ln_w, bert_full_ln_w_, err,
		                         "bert.full_ln_w")) != 0 ||
		    (rc = upload_vec_f32(hw.bert_full_ln_b, bert_full_ln_b_, err,
		                         "bert.full_ln_b")) != 0 ||
		    (rc = upload_linear(hw.bert_encoder, bert_encoder_, err, "bert_encoder")) !=
		            0) {
			return rc;
		}

		if ((rc = upload_vec_f32(hw.te_emb, te_emb_, err, "te.emb")) != 0)
			return rc;
		te_cnn_.resize(cfg.n_layer);
		te_ln_w_.resize(cfg.n_layer);
		te_ln_b_.resize(cfg.n_layer);
		for (uint32_t i = 0u; rc == 0 && i < cfg.n_layer; ++i) {
			rc = upload_conv1d(hw.te_cnn[i], te_cnn_[i], err, "te.cnn");
			if (rc == 0)
				rc = upload_vec_f32(hw.te_ln_w[i], te_ln_w_[i], err, "te.ln_w");
			if (rc == 0)
				rc = upload_vec_f32(hw.te_ln_b[i], te_ln_b_[i], err, "te.ln_b");
		}
		if (rc == 0)
			rc = upload_bilstm(hw.te_lstm, te_lstm_, err, "te.lstm");
		if (rc != 0)
			return rc;

		for (uint32_t i = 0u; rc == 0 && i < 3u; ++i) {
			dur_adaln_[i].dim = hw.dur_adaln[i].dim;
			rc = upload_bilstm(hw.dur_lstms[i], dur_lstms_[i], err, "pred.dur_lstm");
			if (rc == 0)
				rc = upload_linear(hw.dur_adaln[i].fc, dur_adaln_[i].fc, err,
				                   "pred.dur_adaln");
		}
		if (rc == 0)
			rc = upload_bilstm(hw.pred_lstm, pred_lstm_, err, "pred.lstm");
		if (rc == 0)
			rc = upload_linear(hw.dur_proj, dur_proj_, err, "pred.dur_proj");
		if (rc == 0)
			rc = upload_bilstm(hw.pred_shared, pred_shared_, err, "pred.shared");
		for (uint32_t i = 0u; rc == 0 && i < 3u; ++i)
			rc = upload_adain_res_blk(hw.f0_blks[i], f0_blks_[i], err, "pred.f0");
		if (rc == 0)
			rc = upload_conv1d(hw.f0_proj, f0_proj_, err, "pred.f0_proj");
		for (uint32_t i = 0u; rc == 0 && i < 3u; ++i)
			rc = upload_adain_res_blk(hw.n_blks[i], n_blks_[i], err, "pred.n");
		if (rc == 0)
			rc = upload_conv1d(hw.n_proj, n_proj_, err, "pred.n_proj");
		if (rc != 0)
			return rc;

		if ((rc = upload_conv1d(hw.dec_f0_conv, dec_f0_conv_, err, "dec.f0")) != 0 ||
		    (rc = upload_conv1d(hw.dec_n_conv, dec_n_conv_, err, "dec.n")) != 0 ||
		    (rc = upload_conv1d(hw.dec_asr_res, dec_asr_res_, err, "dec.asr_res")) != 0 ||
		    (rc = upload_adain_res_blk(hw.dec_encode, dec_encode_, err, "dec.encode")) !=
		            0) {
			return rc;
		}
		for (uint32_t b = 0u; rc == 0 && b < 4u; ++b)
			rc = upload_adain_res_blk(hw.dec_decode[b], dec_decode_[b], err,
			                          "dec.decode");
		if (rc == 0)
			rc = upload_linear(hw.gen_source_linear, gen_source_linear_, err,
			                   "gen.source");
		if (rc != 0)
			return rc;

		gen_ups_.resize(hw.gen_ups.size());
		gen_noise_convs_.resize(hw.gen_noise_convs.size());
		gen_noise_res_.resize(hw.gen_noise_res.size());
		gen_resblocks_.resize(hw.gen_resblocks.size());
		for (size_t i = 0u; rc == 0 && i < hw.gen_ups.size(); ++i) {
			rc = upload_conv_t1d(hw.gen_ups[i], gen_ups_[i], err, "gen.ups");
			if (rc == 0)
				rc = upload_conv1d(hw.gen_noise_convs[i], gen_noise_convs_[i], err,
				                   "gen.noise_conv");
			if (rc == 0)
				rc = upload_adain_resblock1(hw.gen_noise_res[i], gen_noise_res_[i],
				                            err, "gen.noise_res");
		}
		for (size_t j = 0u; rc == 0 && j < hw.gen_resblocks.size(); ++j)
			rc = upload_adain_resblock1(hw.gen_resblocks[j], gen_resblocks_[j], err,
			                            "gen.resblock");
		if (rc == 0)
			rc = upload_conv1d(hw.gen_conv_post, gen_conv_post_, err, "gen.conv_post");
		if (rc == 0) {
			constexpr float kPi = 3.14159265358979323846f;
			const uint32_t n_fft = cfg.istftnet.gen_istft_n_fft;
			const uint32_t n_freqs = n_fft / 2u + 1u;
			std::vector<float> win(n_fft, 0.0f);
			for (uint32_t n = 0u; n < n_fft; ++n) {
				win[n] =
					0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(n) /
				                                static_cast<float>(n_fft)));
			}
			rc = upload_vec_f32(win, stft_win_, err, "gen.stft_win");
			if (rc == 0) {
				std::vector<double> tw(static_cast<size_t>(n_freqs) * n_fft * 2u,
				                       0.0);
				for (uint32_t k = 0u; k < n_freqs; ++k) {
					const double w0 = 2.0 * static_cast<double>(kPi) *
					                  static_cast<double>(k) /
					                  static_cast<double>(n_fft);
					for (uint32_t n = 0u; n < n_fft; ++n) {
						const double ang = w0 * static_cast<double>(n);
						const size_t base =
							(static_cast<size_t>(k) * n_fft + n) * 2u;
						tw[base + 0u] = std::cos(ang);
						tw[base + 1u] = -std::sin(ang);
					}
				}
				const size_t tw_bytes = tw.size() * sizeof(double);
				stft_tw_ = alloc_dev(tw_bytes);
				if (!stft_tw_) {
					set_err(err,
					        "HipKokoroBackend: STFT twiddle allocation failed");
					return -ENOMEM;
				}
				rc = upload(stft_tw_, tw.data(), tw_bytes);
				if (rc != 0)
					set_err(err,
					        "HipKokoroBackend: STFT twiddle upload failed");
			}
		}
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

	int linear_f32(const void *x, uint32_t rows, const DevLinearF32 &lin, void *y,
	               bool add_residual = false)
	{
		if (rows == 0u)
			return 0;
		const uint32_t has_bias = (lin.b.p != nullptr) ? 1u : 0u;
		const uint32_t res_u32 = add_residual ? 1u : 0u;
		return launch(fn_.gemm_f32, (lin.w.rows + 31u) / 32u, (rows + 31u) / 32u, 256u, x,
		              static_cast<const void *>(lin.w.w),
		              static_cast<const void *>(lin.b.p), y, rows, lin.w.rows, lin.w.cols,
		              has_bias, res_u32);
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
	             uint32_t pad, uint32_t output_padding, uint32_t groups, uint32_t &t_out)
	{
		t_out = (t_in - 1u) * c.stride - 2u * pad + c.ksize + output_padding;
		const uint32_t total_out = groups * c.out_ch;
		return launch(fn_.conv_t1d, blocks_for(t_out), total_out, 256u, in,
		              static_cast<const void *>(c.w.p), static_cast<const void *>(c.b.p),
		              out, c.in_ch, c.out_ch, t_in, t_out, c.ksize, c.stride, pad, groups);
	}

	int snake1d(const void *in, const DevVec &alpha, void *out, uint32_t C, uint32_t T)
	{
		return launch(fn_.snake1d, blocks_for(T), C, 256u, in,
		              static_cast<const void *>(alpha.p), out, C, T, 1u);
	}

	int leaky_relu(void *x, uint64_t total_elems, float neg_slope)
	{
		return launch(fn_.leaky_relu, blocks_for(total_elems), 1u, 256u,
		              static_cast<const void *>(x), x, total_elems, neg_slope);
	}

	int concat_style(const void *x_ct, const void *style, void *out_ct, uint32_t H, uint32_t S,
	                 uint32_t T)
	{
		return launch(fn_.concat_style, blocks_for(T), H + S, 256u, x_ct, style, out_ct, H,
		              S, T);
	}

	int run_bilstm(const DevBiLstmF32 &bw, const void *in_ct, uint32_t T, void *out_ct)
	{
		const uint32_t D = bw.fwd.input_dim;
		const uint32_t H = bw.fwd.hidden_dim;
		const uint32_t g4 = 4u * H;

		int rc = launch(fn_.transpose, (T + 15u) / 16u, (D + 15u) / 16u, 256u, in_ct,
		                d_lstm_in_tc_.p, D, T);
		if (rc == 0) {
			rc = launch(fn_.gemm_f32, (g4 + 31u) / 32u, (T + 31u) / 32u, 256u,
			            static_cast<const void *>(d_lstm_in_tc_.p),
			            static_cast<const void *>(bw.fwd.w_ih.w),
			            static_cast<const void *>(bw.fwd.bias.p), d_lstm_ih_fwd_.p, T,
			            g4, D, 1u, 0u);
		}
		if (rc == 0) {
			rc = launch(fn_.gemm_f32, (g4 + 31u) / 32u, (T + 31u) / 32u, 256u,
			            static_cast<const void *>(d_lstm_in_tc_.p),
			            static_cast<const void *>(bw.bwd.w_ih.w),
			            static_cast<const void *>(bw.bwd.bias.p), d_lstm_ih_bwd_.p, T,
			            g4, D, 1u, 0u);
		}
		if (rc == 0) {
			rc = launch(fn_.bilstm, 2u, 1u, 256u,
			            static_cast<const void *>(d_lstm_ih_fwd_.p),
			            static_cast<const void *>(d_lstm_ih_bwd_.p),
			            static_cast<const void *>(bw.fwd.w_hh.w),
			            static_cast<const void *>(bw.bwd.w_hh.w), out_ct, T, H);
		}
		return rc;
	}

	int run_adaln(const DevAdaNormF32 &aln, const void *d_style, uint32_t T, void *x_ct)
	{
		if (static_cast<size_t>(aln.dim) * 2u * sizeof(float) > d_style_gb_.cap)
			return -EOVERFLOW;
		int rc = linear_f32(d_style, 1u, aln.fc, d_style_gb_.p);
		if (rc == 0) {
			rc = launch(fn_.adaln_ct, T, 1u, 256u, x_ct,
			            static_cast<const void *>(d_style_gb_.p), aln.dim, T, 1e-5f);
		}
		return rc;
	}

	int run_adain1d(const DevAdaNormF32 &adain, const void *d_style, uint32_t T,
	                const void *in_ct, void *out_ct)
	{
		if (static_cast<size_t>(adain.dim) * 2u * sizeof(float) > d_style_gb_.cap)
			return -EOVERFLOW;
		int rc = linear_f32(d_style, 1u, adain.fc, d_style_gb_.p);
		if (rc == 0) {
			rc = launch(fn_.adain1d_ct, adain.dim, 1u, 256u, in_ct,
			            static_cast<const void *>(d_style_gb_.p), out_ct, adain.dim, T,
			            1e-5f);
		}
		return rc;
	}

	int run_adain_res_blk(const DevAdainResBlkF32 &blk, const void *d_style, const void *in_ct,
	                      uint32_t t_in, void *out_ct, uint32_t &t_out)
	{
		int rc = run_adain1d(blk.norm1, d_style, t_in, in_ct, d_blk_h1_.p);
		if (rc == 0)
			rc = leaky_relu(d_blk_h1_.p, static_cast<uint64_t>(blk.dim_in) * t_in,
			                0.2f);
		void *conv1_in = d_blk_h1_.p;
		uint32_t t_h = t_in;
		if (rc == 0 && blk.upsample) {
			rc = conv_t1d(d_blk_h1_.p, blk.pool, d_blk_h2_.p, t_in, 1u, 1u, blk.dim_in,
			              t_h);
			conv1_in = d_blk_h2_.p;
		}
		uint32_t t_c1 = 0u;
		if (rc == 0)
			rc = conv1d(conv1_in, blk.conv1, d_blk_c1_.p, t_h, 1u, t_c1);
		if (rc == 0)
			rc = run_adain1d(blk.norm2, d_style, t_c1, d_blk_c1_.p, d_blk_h1_.p);
		if (rc == 0)
			rc = leaky_relu(d_blk_h1_.p, static_cast<uint64_t>(blk.dim_out) * t_c1,
			                0.2f);
		if (rc == 0)
			rc = conv1d(d_blk_h1_.p, blk.conv2, out_ct, t_c1, 1u, t_out);

		const void *sc_ptr = in_ct;
		uint32_t t_sc = t_in;
		if (rc == 0 && blk.upsample) {
			rc = launch(fn_.upsample_2x, blocks_for(t_in * 2u), blk.dim_in, 256u, in_ct,
			            d_blk_sc_.p, blk.dim_in, t_in);
			sc_ptr = d_blk_sc_.p;
			t_sc = t_in * 2u;
		}
		if (rc == 0 && blk.has_conv1x1) {
			uint32_t t_p = 0u;
			rc = conv1d(sc_ptr, blk.conv1x1, d_blk_c1_.p, t_sc, 0u, t_p);
			sc_ptr = d_blk_c1_.p;
		}
		if (rc == 0) {
			constexpr float kInvSqrt2 = 0.70710678118654752440f;
			const uint64_t elems = static_cast<uint64_t>(blk.dim_out) * t_out;
			rc = launch(fn_.add_scale, blocks_for(elems), 1u, 256u,
			            static_cast<const void *>(out_ct), sc_ptr, out_ct, elems,
			            kInvSqrt2);
		}
		return rc;
	}

	int run_adain_resblock1(const DevAdaINResBlock1F32 &rb, const void *d_style, uint32_t t_len,
	                        void *x_ct)
	{
		const uint32_t C = rb.channels;
		int rc = 0;
		for (uint32_t m = 0u; rc == 0 && m < 3u; ++m) {
			rc = run_adain1d(rb.adain1[m], d_style, t_len, x_ct, d_rb_xt_.p);
			if (rc == 0)
				rc = snake1d(d_rb_xt_.p, rb.alpha1[m], d_rb_xt_.p, C, t_len);
			const uint32_t pad1 =
				(rb.convs1[m].ksize - 1u) * rb.convs1[m].dilation / 2u;
			uint32_t t1 = 0u;
			if (rc == 0)
				rc = conv1d(d_rb_xt_.p, rb.convs1[m], d_rb_c1_.p, t_len, pad1, t1);
			if (rc == 0)
				rc = run_adain1d(rb.adain2[m], d_style, t1, d_rb_c1_.p, d_rb_xt_.p);
			if (rc == 0)
				rc = snake1d(d_rb_xt_.p, rb.alpha2[m], d_rb_xt_.p, C, t1);
			const uint32_t pad2 = (rb.convs2[m].ksize - 1u) / 2u;
			uint32_t t2 = 0u;
			if (rc == 0)
				rc = conv1d(d_rb_xt_.p, rb.convs2[m], x_ct, t1, pad2, t2, true);
		}
		return rc;
	}

	int synthesize_chunk_impl(const int32_t *input_ids, uint32_t T, const float *ref_style,
	                          float speed, bool zero_noise, uint64_t noise_seed,
	                          std::vector<float> &out_pcm_24k, std::string *err)
	{
		const uint32_t E_b = cfg_.plbert.embedding_size;
		const uint32_t H_b = cfg_.plbert.hidden_size;
		const uint32_t I_b = cfg_.plbert.intermediate_size;
		const uint32_t n_heads = cfg_.plbert.num_attention_heads;
		const uint32_t hd = H_b / n_heads;
		const uint32_t H = cfg_.hidden_dim;
		const uint32_t H_half = H / 2u;
		const uint32_t S = cfg_.style_dim;
		const uint32_t M = cfg_.decoder_mid_dim();
		const uint32_t dim_in = cfg_.dim_in;
		const uint32_t up_init = cfg_.decoder_final_dim();
		const uint32_t dec_ch_in = cfg_.decoder_block_in_dim();

		const size_t max_ct_pre = static_cast<size_t>(std::max(H + S, dec_ch_in)) * T;
		const size_t max_lstm_in_pre = static_cast<size_t>(H + S) * T;
		const size_t max_lstm_ih_pre = static_cast<size_t>(4u * H_half) * T;
		/* Widest AdaIN/AdaLN projection (each writes 2 * dim floats into d_style_gb_). */
		const uint32_t max_norm_dim = std::max(
			{H, H + 2u, H_half, M, dec_ch_in, up_init, cfg_.decoder_encode_in_dim()});

		int rc = reserve(d_ids_, static_cast<size_t>(T) * sizeof(int32_t));
		if (rc == 0)
			rc = reserve(d_style_, static_cast<size_t>(2u * S) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_bert_e_, static_cast<size_t>(T) * E_b * sizeof(float));
		if (rc == 0)
			rc = reserve(d_bert_h_, static_cast<size_t>(T) * H_b * sizeof(float));
		if (rc == 0)
			rc = reserve(d_bert_q_, static_cast<size_t>(T) * H_b * sizeof(float));
		if (rc == 0)
			rc = reserve(d_bert_k_, static_cast<size_t>(T) * H_b * sizeof(float));
		if (rc == 0)
			rc = reserve(d_bert_v_, static_cast<size_t>(T) * H_b * sizeof(float));
		if (rc == 0)
			rc = reserve(d_bert_attn_, static_cast<size_t>(T) * H_b * sizeof(float));
		if (rc == 0)
			rc = reserve(d_bert_ffn_, static_cast<size_t>(T) * I_b * sizeof(float));
		if (rc == 0)
			rc = reserve(d_en_tc_, static_cast<size_t>(T) * H * sizeof(float));
		if (rc == 0)
			rc = reserve(d_d_en_, static_cast<size_t>(H) * T * sizeof(float));
		if (rc == 0)
			rc = reserve(d_t_cur_, static_cast<size_t>(H) * T * sizeof(float));
		if (rc == 0)
			rc = reserve(d_t_en_, static_cast<size_t>(H) * T * sizeof(float));
		if (rc == 0)
			rc = reserve(d_d_enc_, static_cast<size_t>(H) * T * sizeof(float));
		if (rc == 0)
			rc = reserve(d_dur_h_, static_cast<size_t>(H) * T * sizeof(float));
		if (rc == 0)
			rc = reserve(d_dur_logits_,
			             static_cast<size_t>(T) * cfg_.max_dur * sizeof(float));
		if (rc == 0)
			rc = reserve(d_ct_tmp_a_, max_ct_pre * sizeof(float));
		if (rc == 0)
			rc = reserve(d_lstm_in_tc_, max_lstm_in_pre * sizeof(float));
		if (rc == 0)
			rc = reserve(d_lstm_ih_fwd_, max_lstm_ih_pre * sizeof(float));
		if (rc == 0)
			rc = reserve(d_lstm_ih_bwd_, max_lstm_ih_pre * sizeof(float));
		if (rc == 0)
			rc = reserve(d_style_gb_,
			             static_cast<size_t>(2u * max_norm_dim) * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipKokoroBackend: pre-align scratch allocation failed");
			return rc;
		}

		if (api_.hipMemcpyAsync(d_ids_.p, input_ids,
		                        static_cast<size_t>(T) * sizeof(int32_t),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess ||
		    api_.hipMemcpyAsync(d_style_.p, ref_style,
		                        static_cast<size_t>(2u * S) * sizeof(float),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess) {
			set_err(err, "HipKokoroBackend: input/style upload failed");
			return -EIO;
		}

		const void *d_s_dec = d_style_.p;
		const void *d_s_pred = static_cast<const uint8_t *>(d_style_.p) +
		                       static_cast<size_t>(S) * sizeof(float);

		/* ---- 1. CustomAlbert ---- */
		rc = launch(fn_.bert_embed, blocks_for(static_cast<uint64_t>(T) * E_b), 1u, 256u,
		            static_cast<const void *>(d_ids_.p),
		            static_cast<const void *>(bert_word_emb_.p),
		            static_cast<const void *>(bert_pos_emb_.p),
		            static_cast<const void *>(bert_toktype_emb_.p), d_bert_e_.p, T, E_b);
		if (rc == 0) {
			rc = launch(fn_.layernorm_rows, T, 1u, 256u,
			            static_cast<const void *>(d_bert_e_.p),
			            static_cast<const void *>(bert_emb_ln_w_.p),
			            static_cast<const void *>(bert_emb_ln_b_.p), d_bert_e_.p, T,
			            E_b, 1e-12f);
		}
		if (rc == 0)
			rc = linear_f32(d_bert_e_.p, T, bert_map_in_, d_bert_h_.p);

		const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
		for (uint32_t l = 0u; rc == 0 && l < cfg_.plbert.num_hidden_layers; ++l) {
			rc = linear_f32(d_bert_h_.p, T, bert_q_, d_bert_q_.p);
			if (rc == 0)
				rc = linear_f32(d_bert_h_.p, T, bert_k_, d_bert_k_.p);
			if (rc == 0)
				rc = linear_f32(d_bert_h_.p, T, bert_v_, d_bert_v_.p);
			if (rc == 0) {
				rc = launch(fn_.bidir_attn, T, n_heads, 128u,
				            static_cast<const void *>(d_bert_q_.p),
				            static_cast<const void *>(d_bert_k_.p),
				            static_cast<const void *>(d_bert_v_.p), d_bert_attn_.p,
				            T, n_heads, n_heads, hd, attn_scale, 0u);
			}
			if (rc == 0)
				rc = linear_f32(d_bert_attn_.p, T, bert_dense_, d_bert_h_.p, true);
			if (rc == 0) {
				rc = launch(fn_.layernorm_rows, T, 1u, 256u,
				            static_cast<const void *>(d_bert_h_.p),
				            static_cast<const void *>(bert_attn_ln_w_.p),
				            static_cast<const void *>(bert_attn_ln_b_.p),
				            d_bert_h_.p, T, H_b, 1e-12f);
			}
			if (rc == 0)
				rc = linear_f32(d_bert_h_.p, T, bert_ffn_, d_bert_ffn_.p);
			if (rc == 0) {
				const uint64_t ffn_elems = static_cast<uint64_t>(T) * I_b;
				rc = launch(fn_.gelu_new, blocks_for(ffn_elems), 1u, 256u,
				            static_cast<const void *>(d_bert_ffn_.p), d_bert_ffn_.p,
				            ffn_elems);
			}
			if (rc == 0)
				rc = linear_f32(d_bert_ffn_.p, T, bert_ffn_out_, d_bert_h_.p, true);
			if (rc == 0) {
				rc = launch(fn_.layernorm_rows, T, 1u, 256u,
				            static_cast<const void *>(d_bert_h_.p),
				            static_cast<const void *>(bert_full_ln_w_.p),
				            static_cast<const void *>(bert_full_ln_b_.p),
				            d_bert_h_.p, T, H_b, 1e-12f);
			}
		}
		if (rc == 0)
			rc = linear_f32(d_bert_h_.p, T, bert_encoder_, d_en_tc_.p);
		if (rc == 0) {
			rc = launch(fn_.transpose, (H + 15u) / 16u, (T + 15u) / 16u, 256u,
			            static_cast<const void *>(d_en_tc_.p), d_d_en_.p, T, H);
		}

		/* ---- 2. TextEncoder ---- */
		if (rc == 0) {
			rc = launch(fn_.embed_ct, blocks_for(T), H, 256u,
			            static_cast<const void *>(d_ids_.p),
			            static_cast<const void *>(te_emb_.p), d_t_cur_.p, T, H);
		}
		const uint32_t te_pad = cfg_.text_encoder_kernel_size / 2u;
		for (uint32_t i = 0u; rc == 0 && i < cfg_.n_layer; ++i) {
			uint32_t t_out = 0u;
			rc = conv1d(d_t_cur_.p, te_cnn_[i], d_ct_tmp_a_.p, T, te_pad, t_out);
			if (rc == 0) {
				rc = launch(fn_.layernorm_ct, T, 1u, 256u,
				            static_cast<const void *>(d_ct_tmp_a_.p),
				            static_cast<const void *>(te_ln_w_[i].p),
				            static_cast<const void *>(te_ln_b_[i].p), d_en_tc_.p, H,
				            T, 1e-5f);
			}
			if (rc == 0) {
				rc = launch(fn_.transpose, (H + 15u) / 16u, (T + 15u) / 16u, 256u,
				            static_cast<const void *>(d_en_tc_.p), d_t_cur_.p, T,
				            H);
			}
			if (rc == 0)
				rc = leaky_relu(d_t_cur_.p, static_cast<uint64_t>(H) * T, 0.2f);
		}
		if (rc == 0)
			rc = run_bilstm(te_lstm_, d_t_cur_.p, T, d_t_en_.p);

		/* ---- 3. ProsodyPredictor (Duration) ---- */
		if (rc == 0 &&
		    api_.hipMemcpyAsync(d_d_enc_.p, d_d_en_.p,
		                        static_cast<size_t>(H) * T * sizeof(float),
		                        kHipMemcpyDeviceToDevice, stream_) != kHipSuccess) {
			rc = -EIO;
		}
		for (uint32_t i = 0u; rc == 0 && i < 3u; ++i) {
			rc = concat_style(d_d_enc_.p, d_s_pred, d_ct_tmp_a_.p, H, S, T);
			if (rc == 0)
				rc = run_bilstm(dur_lstms_[i], d_ct_tmp_a_.p, T, d_d_enc_.p);
			if (rc == 0)
				rc = run_adaln(dur_adaln_[i], d_s_pred, T, d_d_enc_.p);
		}
		if (rc == 0)
			rc = concat_style(d_d_enc_.p, d_s_pred, d_ct_tmp_a_.p, H, S, T);
		if (rc == 0)
			rc = run_bilstm(pred_lstm_, d_ct_tmp_a_.p, T, d_dur_h_.p);
		if (rc == 0) {
			rc = launch(fn_.transpose, (T + 15u) / 16u, (H + 15u) / 16u, 256u,
			            static_cast<const void *>(d_dur_h_.p), d_en_tc_.p, H, T);
		}
		if (rc == 0)
			rc = linear_f32(d_en_tc_.p, T, dur_proj_, d_dur_logits_.p);
		if (rc != 0) {
			set_err(err, "HipKokoroBackend: duration prediction launch failed");
			return rc;
		}

		std::vector<float> host_dur_logits(static_cast<size_t>(T) * cfg_.max_dur);
		if (api_.hipMemcpyAsync(host_dur_logits.data(), d_dur_logits_.p,
		                        host_dur_logits.size() * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipKokoroBackend: duration logits D2H failed");
			return -EIO;
		}
		rc = sync();
		if (rc != 0) {
			set_err(err, "HipKokoroBackend: duration sync failed");
			return rc;
		}

		std::vector<uint32_t> pred_dur(T, 1u);
		uint32_t t_aln = 0u;
		for (uint32_t t = 0u; t < T; ++t) {
			const float *row =
				host_dur_logits.data() + static_cast<size_t>(t) * cfg_.max_dur;
			double sum_sig = 0.0;
			for (uint32_t m = 0u; m < cfg_.max_dur; ++m) {
				const double z = static_cast<double>(row[m]);
				sum_sig += (z >= 0.0) ? (1.0 / (1.0 + std::exp(-z)))
				                      : (std::exp(z) / (1.0 + std::exp(z)));
			}
			const long d = std::lround(sum_sig / static_cast<double>(speed));
			const uint32_t dc = static_cast<uint32_t>(std::clamp<long>(d, 1L, 100L));
			pred_dur[t] = dc;
			t_aln += dc;
		}

		host_align_scratch_.resize(t_aln);
		uint32_t u = 0u;
		for (uint32_t t = 0u; t < T; ++t) {
			for (uint32_t r = 0u; r < pred_dur[t]; ++r)
				host_align_scratch_[u++] = t;
		}

		/* ---- Post-align scratch sizing ---- */
		const uint32_t t_f0_est = t_aln * 2u;
		uint32_t prod_ups = 1u;
		for (uint32_t r : cfg_.istftnet.upsample_rates)
			prod_ups *= r;
		const uint32_t n_fft = cfg_.istftnet.gen_istft_n_fft;
		const uint32_t hop = cfg_.istftnet.gen_istft_hop_size;
		const uint32_t upp = prod_ups * hop;
		const uint64_t l_audio_u64 = static_cast<uint64_t>(t_f0_est) * upp;
		if (l_audio_u64 > kMaxKernelElems / 9u) {
			set_err(err, "HipKokoroBackend: audio length overflow");
			return -EINVAL;
		}
		const uint32_t l_audio = static_cast<uint32_t>(l_audio_u64);
		const uint32_t pad_stft = n_fft / 2u;
		const uint32_t t_har_est = (l_audio + 2u * pad_stft - n_fft) / hop + 1u;

		size_t max_blk_elems =
			static_cast<size_t>(std::max({H, dec_ch_in, M, up_init})) * t_f0_est;
		size_t max_gen_elems = static_cast<size_t>(up_init) * t_f0_est;
		uint32_t ch_sim = up_init;
		uint32_t t_sim = t_f0_est;
		for (size_t i = 0u; i < cfg_.istftnet.upsample_rates.size(); ++i) {
			const uint32_t u_r = cfg_.istftnet.upsample_rates[i];
			const uint32_t u_k = cfg_.istftnet.upsample_kernel_sizes[i];
			const uint32_t u_p = (u_k - u_r) / 2u;
			t_sim = (t_sim - 1u) * u_r - 2u * u_p + u_k;
			ch_sim >>= 1u;
			if (i + 1u == cfg_.istftnet.upsample_rates.size())
				t_sim += 1u;
			const uint32_t nc_s = gen_noise_convs_[i].stride;
			const uint32_t nc_k = gen_noise_convs_[i].ksize;
			const uint32_t nc_p = (nc_k > 1u) ? (nc_k / 2u - nc_s / 2u) : 0u;
			const uint32_t t_src_est = (t_har_est + 2u * nc_p - nc_k) / nc_s + 1u;
			max_gen_elems = std::max(max_gen_elems, static_cast<size_t>(ch_sim) *
			                                                std::max(t_sim, t_src_est));
		}
		const uint32_t har_ch = n_fft + 2u;
		const uint32_t t_post_est = t_sim;
		const uint32_t out_len_est = (t_post_est - 1u) * hop + n_fft - 2u * pad_stft;

		rc = reserve(d_align_src_, static_cast<size_t>(t_aln) * sizeof(uint32_t));
		if (rc == 0)
			rc = reserve(d_en_aln_, static_cast<size_t>(H) * t_aln * sizeof(float));
		if (rc == 0)
			rc = reserve(d_asr_aln_, static_cast<size_t>(H) * t_aln * sizeof(float));
		if (rc == 0)
			rc = reserve(d_shared_in_,
			             static_cast<size_t>(H + S) * t_aln * sizeof(float));
		if (rc == 0)
			rc = reserve(d_shared_out_, static_cast<size_t>(H) * t_aln * sizeof(float));
		if (rc == 0)
			rc = reserve(d_lstm_in_tc_, static_cast<size_t>(H + S) *
			                                    std::max(T, t_aln) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_lstm_ih_fwd_, static_cast<size_t>(4u * H_half) *
			                                     std::max(T, t_aln) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_lstm_ih_bwd_, static_cast<size_t>(4u * H_half) *
			                                     std::max(T, t_aln) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_f0_curve_, static_cast<size_t>(t_f0_est) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_n_curve_, static_cast<size_t>(t_f0_est) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_f0_dec_, static_cast<size_t>(t_aln) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_n_dec_, static_cast<size_t>(t_aln) * sizeof(float));
		if (rc == 0)
			rc = reserve(d_asr_res_,
			             static_cast<size_t>(dim_in) * t_aln * sizeof(float));
		if (rc == 0)
			rc = reserve(d_curve_a_, static_cast<size_t>(H) * t_f0_est * sizeof(float));
		if (rc == 0)
			rc = reserve(d_curve_b_, static_cast<size_t>(H) * t_f0_est * sizeof(float));
		if (rc == 0)
			rc = reserve(d_blk_h1_, max_blk_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_blk_h2_, max_blk_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_blk_c1_, max_blk_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_blk_sc_, max_blk_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_dec_x_, static_cast<size_t>(M + dim_in + 2u) * t_f0_est *
			                               sizeof(float));
		if (rc == 0)
			rc = reserve(d_dec_tmp_, static_cast<size_t>(M + dim_in + 2u) * t_f0_est *
			                                 sizeof(float));
		if (rc == 0)
			rc = reserve(d_dec_cat_, static_cast<size_t>(M + dim_in + 2u) * t_f0_est *
			                                 sizeof(float));
		if (rc == 0)
			rc = reserve(d_gen_a_, max_gen_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_gen_b_, max_gen_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_gen_xs_sum_, max_gen_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_gen_rb_x_, max_gen_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_gen_x_src_, max_gen_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_rb_xt_, max_gen_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_rb_c1_, max_gen_elems * sizeof(float));
		if (rc == 0)
			rc = reserve(d_rad_base_,
			             static_cast<size_t>(9u) * t_f0_est * sizeof(float));
		if (rc == 0)
			rc = reserve(d_sine_, static_cast<size_t>(l_audio) * sizeof(float));
		if (rc == 0 && !zero_noise)
			rc = reserve(d_noise_9_, static_cast<size_t>(l_audio) * 9u * sizeof(float));
		if (rc == 0)
			rc = reserve(d_har_,
			             static_cast<size_t>(har_ch) * t_har_est * sizeof(float));
		if (rc == 0)
			rc = reserve(d_post_,
			             static_cast<size_t>(har_ch) * t_post_est * sizeof(float));
		if (rc == 0)
			rc = reserve(d_pcm_, static_cast<size_t>(out_len_est) * sizeof(float));
		if (rc != 0) {
			set_err(err, "HipKokoroBackend: post-align scratch allocation failed");
			return rc;
		}

		if (api_.hipMemcpyAsync(d_align_src_.p, host_align_scratch_.data(),
		                        static_cast<size_t>(t_aln) * sizeof(uint32_t),
		                        kHipMemcpyHostToDevice, stream_) != kHipSuccess) {
			set_err(err, "HipKokoroBackend: align map upload failed");
			return -EIO;
		}

		rc = launch(fn_.align_gather, blocks_for(t_aln), H, 256u,
		            static_cast<const void *>(d_d_enc_.p),
		            static_cast<const void *>(d_t_en_.p),
		            static_cast<const void *>(d_align_src_.p), d_en_aln_.p, d_asr_aln_.p, H,
		            T, t_aln);
		if (rc == 0)
			rc = concat_style(d_en_aln_.p, d_s_pred, d_shared_in_.p, H, S, t_aln);
		if (rc == 0)
			rc = run_bilstm(pred_shared_, d_shared_in_.p, t_aln, d_shared_out_.p);

		auto run_curve_branch = [&](const DevAdainResBlkF32 blks[3],
		                            const DevConv1dF32 &proj, void *out_curve,
		                            uint32_t &t_curve) -> int {
			ScratchBuf *cur = &d_curve_a_;
			ScratchBuf *nxt = &d_curve_b_;
			if (api_.hipMemcpyAsync(cur->p, d_shared_out_.p,
			                        static_cast<size_t>(H) * t_aln * sizeof(float),
			                        kHipMemcpyDeviceToDevice, stream_) != kHipSuccess) {
				return -EIO;
			}
			uint32_t t_c = t_aln;
			for (uint32_t b = 0u; b < 3u; ++b) {
				uint32_t t_next = 0u;
				int brc = run_adain_res_blk(blks[b], d_s_pred, cur->p, t_c, nxt->p,
				                            t_next);
				if (brc != 0)
					return brc;
				std::swap(cur, nxt);
				t_c = t_next;
			}
			return conv1d(cur->p, proj, out_curve, t_c, 0u, t_curve);
		};

		uint32_t t_f0_curve = 0u;
		uint32_t t_n_curve = 0u;
		if (rc == 0)
			rc = run_curve_branch(f0_blks_, f0_proj_, d_f0_curve_.p, t_f0_curve);
		if (rc == 0)
			rc = run_curve_branch(n_blks_, n_proj_, d_n_curve_.p, t_n_curve);

		/* ---- 4. Decoder & iSTFTNet Generator ---- */
		uint32_t t_f0_d = 0u;
		uint32_t t_n_d = 0u;
		uint32_t t_asr_r = 0u;
		if (rc == 0)
			rc = conv1d(d_f0_curve_.p, dec_f0_conv_, d_f0_dec_.p, t_f0_curve, 1u,
			            t_f0_d);
		if (rc == 0)
			rc = conv1d(d_n_curve_.p, dec_n_conv_, d_n_dec_.p, t_n_curve, 1u, t_n_d);
		if (rc == 0)
			rc = conv1d(d_asr_aln_.p, dec_asr_res_, d_asr_res_.p, t_aln, 0u, t_asr_r);

		auto d2d_cat3 = [&](const void *a, uint32_t ca, const void *b, uint32_t cb,
		                    const void *c, uint32_t cc, uint32_t t_len, void *dst) -> int {
			uint8_t *p = static_cast<uint8_t *>(dst);
			const size_t ba = static_cast<size_t>(ca) * t_len * sizeof(float);
			const size_t bb = static_cast<size_t>(cb) * t_len * sizeof(float);
			const size_t bc = static_cast<size_t>(cc) * t_len * sizeof(float);
			if (api_.hipMemcpyAsync(p, a, ba, kHipMemcpyDeviceToDevice, stream_) !=
			            kHipSuccess ||
			    api_.hipMemcpyAsync(p + ba, b, bb, kHipMemcpyDeviceToDevice, stream_) !=
			            kHipSuccess ||
			    api_.hipMemcpyAsync(p + ba + bb, c, bc, kHipMemcpyDeviceToDevice,
			                        stream_) != kHipSuccess) {
				return -EIO;
			}
			return 0;
		};

		auto d2d_cat4 = [&](const void *a, uint32_t ca, const void *b, uint32_t cb,
		                    const void *c, uint32_t cc, const void *d, uint32_t cd,
		                    uint32_t t_len, void *dst) -> int {
			uint8_t *p = static_cast<uint8_t *>(dst);
			const size_t ba = static_cast<size_t>(ca) * t_len * sizeof(float);
			const size_t bb = static_cast<size_t>(cb) * t_len * sizeof(float);
			const size_t bc = static_cast<size_t>(cc) * t_len * sizeof(float);
			const size_t bd = static_cast<size_t>(cd) * t_len * sizeof(float);
			if (api_.hipMemcpyAsync(p, a, ba, kHipMemcpyDeviceToDevice, stream_) !=
			            kHipSuccess ||
			    api_.hipMemcpyAsync(p + ba, b, bb, kHipMemcpyDeviceToDevice, stream_) !=
			            kHipSuccess ||
			    api_.hipMemcpyAsync(p + ba + bb, c, bc, kHipMemcpyDeviceToDevice,
			                        stream_) != kHipSuccess ||
			    api_.hipMemcpyAsync(p + ba + bb + bc, d, bd, kHipMemcpyDeviceToDevice,
			                        stream_) != kHipSuccess) {
				return -EIO;
			}
			return 0;
		};

		if (rc == 0)
			rc = d2d_cat3(d_asr_aln_.p, H, d_f0_dec_.p, 1u, d_n_dec_.p, 1u, t_aln,
			              d_dec_cat_.p);

		ScratchBuf *cur_dec = &d_dec_x_;
		ScratchBuf *nxt_dec = &d_dec_tmp_;
		uint32_t t_dec = t_aln;
		if (rc == 0)
			rc = run_adain_res_blk(dec_encode_, d_s_dec, d_dec_cat_.p, t_dec,
			                       cur_dec->p, t_dec);

		for (uint32_t b = 0u; rc == 0 && b < 4u; ++b) {
			rc = d2d_cat4(cur_dec->p, M, d_asr_res_.p, dim_in, d_f0_dec_.p, 1u,
			              d_n_dec_.p, 1u, t_dec, d_dec_cat_.p);
			if (rc == 0) {
				rc = run_adain_res_blk(dec_decode_[b], d_s_dec, d_dec_cat_.p, t_dec,
				                       nxt_dec->p, t_dec);
			}
			std::swap(cur_dec, nxt_dec);
		}

		/* SourceModule + STFT */
		const void *noise_ptr = nullptr;
		if (rc == 0 && !zero_noise) {
			const size_t n_noise = static_cast<size_t>(l_audio) * 9u;
			host_noise_scratch_.resize(n_noise);
			std::seed_seq seq{0x4b4f4b4fu, static_cast<uint32_t>(noise_seed),
			                  static_cast<uint32_t>(noise_seed >> 32u)};
			std::mt19937 rng(seq);
			std::normal_distribution<float> norm_dist(0.0f, 1.0f);
			for (size_t i = 0u; i < n_noise; ++i)
				host_noise_scratch_[i] = norm_dist(rng);
			if (api_.hipMemcpyAsync(d_noise_9_.p, host_noise_scratch_.data(),
			                        n_noise * sizeof(float), kHipMemcpyHostToDevice,
			                        stream_) != kHipSuccess) {
				rc = -EIO;
			}
			noise_ptr = d_noise_9_.p;
		}
		if (rc == 0) {
			rc = launch(fn_.sine_phase, 1u, 1u, 32u,
			            static_cast<const void *>(d_f0_curve_.p), d_rad_base_.p,
			            t_f0_curve, upp, cfg_.output_sample_rate);
		}
		if (rc == 0) {
			rc = launch(fn_.sinegen, blocks_for(l_audio), 1u, 256u,
			            static_cast<const void *>(d_f0_curve_.p),
			            static_cast<const void *>(d_rad_base_.p),
			            static_cast<const void *>(gen_source_linear_.w.w),
			            static_cast<const void *>(gen_source_linear_.b.p), noise_ptr,
			            d_sine_.p, t_f0_curve, upp, cfg_.output_sample_rate, l_audio);
		}
		const uint32_t n_freqs = n_fft / 2u + 1u;
		if (rc == 0) {
			rc = launch(fn_.stft, blocks_for(t_har_est), n_freqs, 256u,
			            static_cast<const void *>(d_sine_.p),
			            static_cast<const void *>(stft_win_.p),
			            static_cast<const void *>(stft_tw_), d_har_.p, l_audio,
			            t_har_est, n_fft, hop);
		}

		/* Generator upsample + AdaINResBlock1 stages */
		ScratchBuf *cur_gx = &d_gen_a_;
		ScratchBuf *nxt_gx = &d_gen_b_;
		ScratchBuf *gx_sum = &d_gen_xs_sum_;
		if (rc == 0 &&
		    api_.hipMemcpyAsync(cur_gx->p, cur_dec->p,
		                        static_cast<size_t>(up_init) * t_dec * sizeof(float),
		                        kHipMemcpyDeviceToDevice, stream_) != kHipSuccess) {
			rc = -EIO;
		}

		uint32_t t_gx = t_dec;
		uint32_t ch_cur = up_init;
		const size_t n_ups = cfg_.istftnet.upsample_rates.size();
		const size_t n_res_k = cfg_.istftnet.resblock_kernel_sizes.size();

		for (size_t i = 0u; rc == 0 && i < n_ups; ++i) {
			rc = leaky_relu(cur_gx->p, static_cast<uint64_t>(ch_cur) * t_gx, 0.1f);
			const uint32_t u_rate = cfg_.istftnet.upsample_rates[i];
			const uint32_t u_kern = cfg_.istftnet.upsample_kernel_sizes[i];
			const uint32_t u_pad = (u_kern - u_rate) / 2u;
			if (rc == 0)
				rc = conv_t1d(cur_gx->p, gen_ups_[i], nxt_gx->p, t_gx, u_pad, 0u,
				              1u, t_gx);
			std::swap(cur_gx, nxt_gx);
			ch_cur >>= 1u;

			if (rc == 0 && i + 1u == n_ups) {
				rc = launch(fn_.reflect_pad_left1, blocks_for(t_gx + 1u), ch_cur,
				            256u, static_cast<const void *>(cur_gx->p), nxt_gx->p,
				            ch_cur, t_gx);
				std::swap(cur_gx, nxt_gx);
				t_gx += 1u;
			}

			const uint32_t nc_pad = (gen_noise_convs_[i].ksize > 1u)
			                                ? (gen_noise_convs_[i].ksize / 2u -
			                                   gen_noise_convs_[i].stride / 2u)
			                                : 0u;
			uint32_t t_src = 0u;
			if (rc == 0)
				rc = conv1d(d_har_.p, gen_noise_convs_[i], d_gen_x_src_.p,
				            t_har_est, nc_pad, t_src);
			if (rc == 0)
				rc = run_adain_resblock1(gen_noise_res_[i], d_s_dec, t_src,
				                         d_gen_x_src_.p);
			const uint32_t t_add = std::min(t_gx, t_src);
			if (rc == 0 && t_add > 0u) {
				rc = launch(fn_.add_ct_prefix, blocks_for(t_add), ch_cur, 256u,
				            cur_gx->p, static_cast<const void *>(d_gen_x_src_.p),
				            ch_cur, t_gx, t_src, t_add);
			}

			const float inv_r = 1.0f / static_cast<float>(n_res_k);
			const uint64_t rb_elems = static_cast<uint64_t>(ch_cur) * t_gx;
			for (size_t j = 0u; rc == 0 && j < n_res_k; ++j) {
				if (api_.hipMemcpyAsync(
					    d_gen_rb_x_.p, cur_gx->p, rb_elems * sizeof(float),
					    kHipMemcpyDeviceToDevice, stream_) != kHipSuccess) {
					rc = -EIO;
					break;
				}
				rc = run_adain_resblock1(gen_resblocks_[i * n_res_k + j], d_s_dec,
				                         t_gx, d_gen_rb_x_.p);
				if (rc == 0) {
					rc = launch(fn_.accum_scale, blocks_for(rb_elems), 1u, 256u,
					            gx_sum->p,
					            static_cast<const void *>(d_gen_rb_x_.p),
					            rb_elems, inv_r, (j == 0u) ? 1u : 0u);
				}
			}
			std::swap(cur_gx, gx_sum);
		}

		if (rc == 0)
			rc = leaky_relu(cur_gx->p, static_cast<uint64_t>(ch_cur) * t_gx, 0.01f);
		uint32_t t_post = 0u;
		if (rc == 0)
			rc = conv1d(cur_gx->p, gen_conv_post_, d_post_.p, t_gx, 3u, t_post);

		const uint32_t l_pad = (t_post - 1u) * hop + n_fft;
		if (l_pad <= 2u * pad_stft) {
			out_pcm_24k.clear();
			return rc;
		}
		const uint32_t out_len = l_pad - 2u * pad_stft;
		if (static_cast<size_t>(out_len) * sizeof(float) > d_pcm_.cap) {
			set_err(err, "HipKokoroBackend: PCM scratch too small");
			return -EOVERFLOW;
		}
		if (rc == 0) {
			rc = launch(fn_.istft_ola, blocks_for(out_len), 1u, 256u,
			            static_cast<const void *>(d_post_.p), d_pcm_.p, t_post, n_fft,
			            hop, out_len);
		}
		if (rc != 0) {
			set_err(err, "HipKokoroBackend: synthesis kernel launch failed");
			return rc;
		}

		out_pcm_24k.resize(out_len);
		if (api_.hipMemcpyAsync(out_pcm_24k.data(), d_pcm_.p,
		                        static_cast<size_t>(out_len) * sizeof(float),
		                        kHipMemcpyDeviceToHost, stream_) != kHipSuccess) {
			set_err(err, "HipKokoroBackend: PCM D2H copy failed");
			return -EIO;
		}
		return 0;
	}

	Api api_;
	hipModule_t module_ = nullptr;
	hipStream_t stream_ = nullptr;
	hipEvent_t event_ = nullptr;
	Fns fn_;

	KokoroConfig cfg_;
	bool ready_ = false;
	std::vector<Alloc> allocs_;

	DevVec bert_word_emb_;
	DevVec bert_pos_emb_;
	DevVec bert_toktype_emb_;
	DevVec bert_emb_ln_w_;
	DevVec bert_emb_ln_b_;
	DevLinearF32 bert_map_in_;
	DevLinearF32 bert_q_;
	DevLinearF32 bert_k_;
	DevLinearF32 bert_v_;
	DevLinearF32 bert_dense_;
	DevVec bert_attn_ln_w_;
	DevVec bert_attn_ln_b_;
	DevLinearF32 bert_ffn_;
	DevLinearF32 bert_ffn_out_;
	DevVec bert_full_ln_w_;
	DevVec bert_full_ln_b_;
	DevLinearF32 bert_encoder_;

	DevVec te_emb_;
	std::vector<DevConv1dF32> te_cnn_;
	std::vector<DevVec> te_ln_w_;
	std::vector<DevVec> te_ln_b_;
	DevBiLstmF32 te_lstm_;

	DevBiLstmF32 dur_lstms_[3];
	DevAdaNormF32 dur_adaln_[3];
	DevBiLstmF32 pred_lstm_;
	DevLinearF32 dur_proj_;
	DevBiLstmF32 pred_shared_;
	DevAdainResBlkF32 f0_blks_[3];
	DevConv1dF32 f0_proj_;
	DevAdainResBlkF32 n_blks_[3];
	DevConv1dF32 n_proj_;

	DevConv1dF32 dec_f0_conv_;
	DevConv1dF32 dec_n_conv_;
	DevConv1dF32 dec_asr_res_;
	DevAdainResBlkF32 dec_encode_;
	DevAdainResBlkF32 dec_decode_[4];

	DevLinearF32 gen_source_linear_;
	std::vector<DevConvTranspose1dF32> gen_ups_;
	std::vector<DevConv1dF32> gen_noise_convs_;
	std::vector<DevAdaINResBlock1F32> gen_noise_res_;
	std::vector<DevAdaINResBlock1F32> gen_resblocks_;
	DevConv1dF32 gen_conv_post_;
	DevVec stft_win_;
	void *stft_tw_ = nullptr;

	ScratchBuf d_ids_;
	ScratchBuf d_style_;
	ScratchBuf d_align_src_;
	ScratchBuf d_bert_e_;
	ScratchBuf d_bert_h_;
	ScratchBuf d_bert_q_;
	ScratchBuf d_bert_k_;
	ScratchBuf d_bert_v_;
	ScratchBuf d_bert_attn_;
	ScratchBuf d_bert_ffn_;
	ScratchBuf d_en_tc_;
	ScratchBuf d_d_en_;
	ScratchBuf d_t_cur_;
	ScratchBuf d_t_en_;
	ScratchBuf d_d_enc_;
	ScratchBuf d_dur_h_;
	ScratchBuf d_dur_logits_;
	ScratchBuf d_ct_tmp_a_;
	ScratchBuf d_lstm_in_tc_;
	ScratchBuf d_lstm_ih_fwd_;
	ScratchBuf d_lstm_ih_bwd_;
	ScratchBuf d_style_gb_;
	ScratchBuf d_en_aln_;
	ScratchBuf d_asr_aln_;
	ScratchBuf d_shared_in_;
	ScratchBuf d_shared_out_;
	ScratchBuf d_f0_curve_;
	ScratchBuf d_n_curve_;
	ScratchBuf d_f0_dec_;
	ScratchBuf d_n_dec_;
	ScratchBuf d_asr_res_;
	ScratchBuf d_curve_a_;
	ScratchBuf d_curve_b_;
	ScratchBuf d_blk_h1_;
	ScratchBuf d_blk_h2_;
	ScratchBuf d_blk_c1_;
	ScratchBuf d_blk_sc_;
	ScratchBuf d_dec_x_;
	ScratchBuf d_dec_tmp_;
	ScratchBuf d_dec_cat_;
	ScratchBuf d_gen_a_;
	ScratchBuf d_gen_b_;
	ScratchBuf d_gen_xs_sum_;
	ScratchBuf d_gen_rb_x_;
	ScratchBuf d_gen_x_src_;
	ScratchBuf d_rb_xt_;
	ScratchBuf d_rb_c1_;
	ScratchBuf d_rad_base_;
	ScratchBuf d_sine_;
	ScratchBuf d_noise_9_;
	ScratchBuf d_har_;
	ScratchBuf d_post_;
	ScratchBuf d_pcm_;
	std::vector<uint32_t> host_align_scratch_;
	std::vector<float> host_noise_scratch_;
};

} /* namespace */

std::unique_ptr<KokoroBackend> create_hip_kokoro_backend()
{
	return std::make_unique<HipKokoroBackend>();
}

} /* namespace cinder */
