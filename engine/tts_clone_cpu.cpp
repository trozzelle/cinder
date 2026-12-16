/*
 * Cinder: engine/tts_clone_cpu.cpp
 *
 * ADR 0002 Qwen3-TTS Base voice-cloning host weight loaders
 * (`speaker_encoder.*` via ModelStore::materialize_bundle() + dequant_weight_row(),
 * `speech_tokenizer/model.safetensors` `encoder.*` via SafetensorsHfArchive) and
 * exact FP32 CPU reference oracle for ECAPA-TDNN speaker embedding extraction and
 * Mimi 12 Hz neural codec encoding.
 */
#include "tts_backend.h"

#include "audio_mel.h"
#include "ggml_dequant.h"
#include "hf_config.h"
#include "quant_format.h"
#include "safetensors_hf.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cinder
{
namespace
{

void set_err(std::string *err, const std::string &msg)
{
	if (err)
		*err = msg;
}

uint32_t clone_cpu_threads()
{
	static const uint32_t n = []() {
		const unsigned hc = std::thread::hardware_concurrency();
		return static_cast<uint32_t>(std::clamp<unsigned>(hc == 0u ? 1u : hc, 1u, 16u));
	}();
	return n;
}

template <class F> void par_for(size_t n, size_t min_per_thread, F &&fn)
{
	if (n == 0u)
		return;
	const size_t nt =
		std::min<size_t>(clone_cpu_threads(), n / std::max<size_t>(min_per_thread, 1u));
	if (nt <= 1u) {
		fn(static_cast<size_t>(0u), n);
		return;
	}
	std::vector<std::thread> th;
	th.reserve(nt - 1u);
	for (size_t t = 1u; t < nt; ++t) {
		const size_t b = n * t / nt;
		const size_t e = n * (t + 1u) / nt;
		th.emplace_back([&fn, b, e]() { fn(b, e); });
	}
	fn(static_cast<size_t>(0u), n / nt);
	for (auto &t : th)
		t.join();
}

inline float gelu_exact(float x)
{
	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

inline float elu_f32(float x)
{
	return x >= 0.0f ? x : std::expm1f(x);
}

/* ---- ModelStore (speaker_encoder.*) dequantization helpers ---- */

int materialize_and_dequant_rows(const ModelStore &store, const TensorView &tv, uint64_t rows,
                                 uint64_t cols, std::vector<float> &dst, std::string *err)
{
	uint64_t total = 0u;
	if (rows == 0u || cols == 0u || __builtin_mul_overflow(rows, cols, &total) ||
	    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		set_err(err, "speaker_encoder tensor " + tv.name + " element count overflow");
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
		set_err(err, "invalid weight bundle layout on " + tv.name);
		return vrc;
	}
	dst.resize(static_cast<size_t>(total));
	for (uint64_t r = 0u; r < rows; ++r)
		dequant_weight_row(bundle, r, cols, dst.data() + static_cast<size_t>(r * cols));
	for (float v : dst) {
		if (!std::isfinite(v)) {
			set_err(err, "speaker_encoder tensor " + tv.name +
			                     " contains non-finite values");
			dst.clear();
			return -EINVAL;
		}
	}
	return 0;
}

int load_store_1d(const ModelStore &store, const std::string &name, uint64_t expected_len,
                  bool optional, std::vector<float> &dst, std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing speaker_encoder tensor: " + name);
		return -ENOENT;
	}
	if (tv->ndims != 1u || tv->dims[0] != expected_len) {
		set_err(err, "speaker_encoder 1D tensor " + name + " has unexpected shape");
		return -EINVAL;
	}
	return materialize_and_dequant_rows(store, *tv, 1u, expected_len, dst, err);
}

/*
 * Load a 1D Conv weight from ModelStore in canonical [out_c, in_c, k] layout.
 * Accepts both PyTorch [out_c, in_c, k] (GGML dims [k, in_c, out_c]) and
 * MLX [out_c, k, in_c] (GGML dims [in_c, k, out_c]), transposing MLX weights
 * cleanly when k > 1. Also accepts 2D [out_c, in_c] when k == 1.
 */
int load_store_conv1d(const ModelStore &store, const std::string &prefix, uint32_t out_c,
                      uint32_t in_c, uint32_t k, uint32_t stride, uint32_t dilation,
                      bool bias_required, TtsConv1dF32 &dst, std::string *err)
{
	dst = TtsConv1dF32();
	dst.out_channels = out_c;
	dst.in_channels = in_c;
	dst.kernel_size = k;
	dst.stride = stride;
	dst.dilation = dilation;
	dst.groups = 1u;

	const std::string wname = prefix + ".weight";
	const TensorView *tv = store.find_tensor(wname);
	if (!tv) {
		set_err(err, "missing speaker_encoder tensor: " + wname);
		return -ENOENT;
	}

	if (tv->ndims == 2u && k == 1u && tv->dims[1] == out_c && tv->dims[0] == in_c) {
		int rc = materialize_and_dequant_rows(store, *tv, out_c, in_c, dst.weight, err);
		if (rc != 0)
			return rc;
	} else if (tv->ndims == 3u && tv->dims[2] == out_c) {
		const bool is_oik = (tv->dims[1] == in_c && tv->dims[0] == k);
		const bool is_oki = (tv->dims[1] == k && tv->dims[0] == in_c);
		if (!is_oik && !is_oki) {
			set_err(err,
			        "speaker_encoder conv tensor " + wname + " has unexpected shape");
			return -EINVAL;
		}
		if (is_oik) {
			const uint64_t rows = static_cast<uint64_t>(out_c) * in_c;
			int rc = materialize_and_dequant_rows(store, *tv, rows, k, dst.weight, err);
			if (rc != 0)
				return rc;
		} else {
			/* MLX layout: [out_c, k, in_c] -> transpose to canonical [out_c, in_c, k] */
			std::vector<float> tmp;
			const uint64_t rows = static_cast<uint64_t>(out_c) * k;
			int rc = materialize_and_dequant_rows(store, *tv, rows, in_c, tmp, err);
			if (rc != 0)
				return rc;
			dst.weight.resize(static_cast<size_t>(out_c) * in_c * k);
			for (uint32_t o = 0u; o < out_c; ++o) {
				for (uint32_t i = 0u; i < in_c; ++i) {
					for (uint32_t j = 0u; j < k; ++j) {
						dst.weight[(static_cast<size_t>(o) * in_c + i) * k +
						           j] = tmp[(static_cast<size_t>(o) * k +
						                     j) * in_c +
						                    i];
					}
				}
			}
		}
	} else {
		set_err(err, "speaker_encoder conv tensor " + wname + " has unexpected rank/shape");
		return -EINVAL;
	}

	return load_store_1d(store, prefix + ".bias", out_c, !bias_required, dst.bias, err);
}

/* ---- SafetensorsHfArchive (speech_tokenizer encoder.*) helpers ---- */

int decode_st_f32(const SafetensorsRawTensor &rt, std::vector<float> &out, std::string *err)
{
	uint64_t nelem64 = 1u;
	for (uint64_t d : rt.shape) {
		if (__builtin_mul_overflow(nelem64, d, &nelem64)) {
			set_err(err, "tensor element count overflow on '" + rt.raw_name + "'");
			return -EINVAL;
		}
	}
	if (nelem64 > std::numeric_limits<size_t>::max() / sizeof(float)) {
		set_err(err, "tensor byte count overflow on '" + rt.raw_name + "'");
		return -EINVAL;
	}
	const size_t nelem = static_cast<size_t>(nelem64);
	out.resize(nelem);
	if (rt.dtype == PlaneDtype::F32) {
		if (rt.nbytes != nelem * 4u) {
			set_err(err, "truncated F32 tensor '" + rt.raw_name + "'");
			return -EINVAL;
		}
		if (nelem > 0u)
			std::memcpy(out.data(), rt.data, nelem * 4u);
	} else if (rt.dtype == PlaneDtype::BF16) {
		if (rt.nbytes != nelem * 2u) {
			set_err(err, "truncated BF16 tensor '" + rt.raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0u; i < nelem; ++i)
			out[i] = bf16_to_f32(read_u16_le(rt.data + i * 2u));
	} else if (rt.dtype == PlaneDtype::F16) {
		if (rt.nbytes != nelem * 2u) {
			set_err(err, "truncated F16 tensor '" + rt.raw_name + "'");
			return -EINVAL;
		}
		for (size_t i = 0u; i < nelem; ++i)
			out[i] = f16_to_f32(read_u16_le(rt.data + i * 2u));
	} else {
		set_err(err, "unsupported speech_tokenizer encoder dtype on '" + rt.raw_name +
		                     "' (expected F32/F16/BF16)");
		return -ENOTSUP;
	}
	for (float v : out) {
		if (!std::isfinite(v)) {
			set_err(err, "non-finite value in speech_tokenizer tensor '" + rt.raw_name +
			                     "'");
			out.clear();
			return -EINVAL;
		}
	}
	return 0;
}

const SafetensorsRawTensor *find_st(const std::unordered_map<std::string, SafetensorsRawTensor> &m,
                                    const std::string &name)
{
	auto it = m.find(name);
	return it == m.end() ? nullptr : &it->second;
}

int load_st_tensor(const std::unordered_map<std::string, SafetensorsRawTensor> &m,
                   const std::string &name, const std::vector<uint64_t> &expected,
                   std::vector<float> &out, std::string *err)
{
	const SafetensorsRawTensor *rt = find_st(m, name);
	if (!rt) {
		set_err(err, "missing speech_tokenizer encoder tensor: " + name);
		return -ENOENT;
	}
	if (rt->shape != expected) {
		set_err(err, "unexpected shape on speech_tokenizer encoder tensor: " + name);
		return -EINVAL;
	}
	return decode_st_f32(*rt, out, err);
}

int load_st_linear(const std::unordered_map<std::string, SafetensorsRawTensor> &m,
                   const std::string &prefix, uint32_t out_d, uint32_t in_d, bool has_bias,
                   TtsLinearF32 &dst, std::string *err)
{
	dst = TtsLinearF32();
	dst.out_dim = out_d;
	dst.in_dim = in_d;
	int rc = load_st_tensor(m, prefix + ".weight", {out_d, in_d}, dst.weight, err);
	if (rc != 0)
		return rc;
	if (has_bias)
		return load_st_tensor(m, prefix + ".bias", {out_d}, dst.bias, err);
	return 0;
}

int load_st_proj_1x1(const std::unordered_map<std::string, SafetensorsRawTensor> &m,
                     const std::string &prefix, uint32_t out_d, uint32_t in_d, TtsLinearF32 &dst,
                     std::string *err)
{
	dst = TtsLinearF32();
	dst.out_dim = out_d;
	dst.in_dim = in_d;
	const SafetensorsRawTensor *rt = find_st(m, prefix + ".weight");
	if (!rt) {
		set_err(err, "missing speech_tokenizer encoder tensor: " + prefix + ".weight");
		return -ENOENT;
	}
	if (rt->shape == std::vector<uint64_t>{out_d, in_d, 1u} ||
	    rt->shape == std::vector<uint64_t>{out_d, 1u, in_d} ||
	    rt->shape == std::vector<uint64_t>{out_d, in_d}) {
		return decode_st_f32(*rt, dst.weight, err);
	}
	set_err(err, "unexpected shape on speech_tokenizer projection: " + prefix + ".weight");
	return -EINVAL;
}

int load_st_conv1d(const std::unordered_map<std::string, SafetensorsRawTensor> &m,
                   const std::string &prefix, uint32_t out_c, uint32_t in_c, uint32_t k,
                   uint32_t stride, bool bias_optional, TtsConv1dF32 &dst, std::string *err)
{
	dst = TtsConv1dF32();
	dst.out_channels = out_c;
	dst.in_channels = in_c;
	dst.kernel_size = k;
	dst.stride = stride;
	dst.dilation = 1u;
	dst.groups = 1u;

	const std::string wname = prefix + ".weight";
	const SafetensorsRawTensor *rt = find_st(m, wname);
	if (!rt) {
		set_err(err, "missing speech_tokenizer encoder tensor: " + wname);
		return -ENOENT;
	}
	if (rt->shape == std::vector<uint64_t>{out_c, in_c, k}) {
		int rc = decode_st_f32(*rt, dst.weight, err);
		if (rc != 0)
			return rc;
	} else if (rt->shape == std::vector<uint64_t>{out_c, k, in_c}) {
		std::vector<float> tmp;
		int rc = decode_st_f32(*rt, tmp, err);
		if (rc != 0)
			return rc;
		dst.weight.resize(static_cast<size_t>(out_c) * in_c * k);
		for (uint32_t o = 0u; o < out_c; ++o) {
			for (uint32_t i = 0u; i < in_c; ++i) {
				for (uint32_t j = 0u; j < k; ++j) {
					dst.weight[(static_cast<size_t>(o) * in_c + i) * k + j] =
						tmp[(static_cast<size_t>(o) * k + j) * in_c + i];
				}
			}
		}
	} else {
		set_err(err, "unexpected shape on speech_tokenizer encoder conv: " + wname);
		return -EINVAL;
	}

	const SafetensorsRawTensor *bt = find_st(m, prefix + ".bias");
	if (bt) {
		if (bt->shape != std::vector<uint64_t>{out_c}) {
			set_err(err, "unexpected bias shape on: " + prefix + ".bias");
			return -EINVAL;
		}
		return decode_st_f32(*bt, dst.bias, err);
	}
	if (!bias_optional) {
		set_err(err, "missing speech_tokenizer encoder bias: " + prefix + ".bias");
		return -ENOENT;
	}
	return 0;
}

int load_st_mimi_codebook(const std::unordered_map<std::string, SafetensorsRawTensor> &m,
                          const std::string &prefix, uint32_t cb_size, uint32_t cb_dim,
                          std::vector<float> &out_cb, std::string *err)
{
	std::vector<float> embed_sum;
	std::vector<float> usage;
	int rc = load_st_tensor(m, prefix + ".codebook.embed_sum", {cb_size, cb_dim}, embed_sum,
	                        err);
	if (rc != 0)
		return rc;
	rc = load_st_tensor(m, prefix + ".codebook.cluster_usage", {cb_size}, usage, err);
	if (rc != 0)
		return rc;
	out_cb.resize(static_cast<size_t>(cb_size) * cb_dim);
	for (uint32_t i = 0u; i < cb_size; ++i) {
		const float denom = std::max(usage[i], 1e-5f);
		const float inv = 1.0f / denom;
		const float *src = embed_sum.data() + static_cast<size_t>(i) * cb_dim;
		float *dst = out_cb.data() + static_cast<size_t>(i) * cb_dim;
		for (uint32_t d = 0u; d < cb_dim; ++d)
			dst[d] = src[d] * inv;
	}
	return 0;
}

/* ---- Pure FP32 CPU Math Primitives ---- */

/* Reflect-padded 1D convolution with odd kernel (ECAPA-TDNN): [C_in, T] -> [C_out, T]. */
void reflect_conv1d_f32(const float *in_ct, uint32_t T, const TtsConv1dF32 &c, float *out_ct,
                        bool apply_relu = false)
{
	const uint32_t C_out = c.out_channels;
	const uint32_t C_in = c.in_channels;
	const uint32_t K = c.kernel_size;
	const uint32_t D = c.dilation;
	const int64_t pad = static_cast<int64_t>((K - 1u) * D) / 2;
	const float *W = c.weight.data();
	const float *B = c.bias.empty() ? nullptr : c.bias.data();

	auto reflect_pos = [T](int64_t idx) -> uint32_t {
		if (T <= 1u)
			return 0u;
		const int64_t period = 2 * static_cast<int64_t>(T - 1u);
		int64_t m = idx % period;
		if (m < 0)
			m += period;
		if (m >= static_cast<int64_t>(T))
			m = period - m;
		return static_cast<uint32_t>(m);
	};

	/* Reflect indices depend only on (t, k); resolve them once for all channels. */
	std::vector<uint32_t> tap_idx;
	if (K > 1u) {
		tap_idx.resize(static_cast<size_t>(T) * K);
		for (uint32_t t = 0u; t < T; ++t) {
			for (uint32_t k = 0u; k < K; ++k) {
				tap_idx[static_cast<size_t>(t) * K + k] =
					reflect_pos(static_cast<int64_t>(t) - pad +
				                    static_cast<int64_t>(k * D));
			}
		}
	}

	par_for(C_out, 8u, [&](size_t ob, size_t oe) {
		for (size_t o = ob; o < oe; ++o) {
			float *y = out_ct + o * T;
			const float bias = B ? B[o] : 0.0f;
			const float *wo = W + o * C_in * K;
			for (uint32_t t = 0u; t < T; ++t) {
				float acc = bias;
				if (K == 1u) {
					for (uint32_t i = 0u; i < C_in; ++i)
						acc += in_ct[static_cast<size_t>(i) * T + t] *
						       wo[i];
				} else {
					const uint32_t *idx =
						tap_idx.data() + static_cast<size_t>(t) * K;
					for (uint32_t i = 0u; i < C_in; ++i) {
						const float *xi =
							in_ct + static_cast<size_t>(i) * T;
						const float *wi = wo + static_cast<size_t>(i) * K;
						for (uint32_t k = 0u; k < K; ++k)
							acc += xi[idx[k]] * wi[k];
					}
				}
				if (apply_relu && acc < 0.0f)
					acc = 0.0f;
				y[t] = acc;
			}
		}
	});
}

/*
 * Mimi causal 1D convolution with optional stride `s`:
 *   left_pad = k - s
 *   out_T = (T + s - 1) / s   (matching Mimi's extra right zero-pad)
 *   input index for output t and tap k_idx: t * s + k_idx - left_pad.
 * Out-of-range taps read zero, or the nearest edge frame when `replicate` is set
 * (Mimi's pad_mode="replicate", used by the 25 Hz -> 12.5 Hz downsample).
 */
uint32_t mimi_causal_conv1d_f32(const float *in_ct, uint32_t T, const TtsConv1dF32 &c,
                                std::vector<float> &out_ct, bool replicate = false)
{
	const uint32_t C_out = c.out_channels;
	const uint32_t C_in = c.in_channels;
	const uint32_t K = c.kernel_size;
	const uint32_t S = c.stride;
	const int64_t left_pad = static_cast<int64_t>(K) - static_cast<int64_t>(S);
	const uint32_t out_T = (T + S - 1u) / S;
	out_ct.resize(static_cast<size_t>(C_out) * out_T);
	const float *W = c.weight.data();
	const float *B = c.bias.empty() ? nullptr : c.bias.data();

	par_for(C_out, 8u, [&](size_t ob, size_t oe) {
		for (size_t o = ob; o < oe; ++o) {
			float *y = out_ct.data() + o * out_T;
			const float bias = B ? B[o] : 0.0f;
			const float *wo = W + o * C_in * K;
			for (uint32_t t = 0u; t < out_T; ++t) {
				float acc = bias;
				const int64_t base = static_cast<int64_t>(t) * S - left_pad;
				for (uint32_t i = 0u; i < C_in; ++i) {
					const float *xi = in_ct + static_cast<size_t>(i) * T;
					const float *wi = wo + static_cast<size_t>(i) * K;
					for (uint32_t k = 0u; k < K; ++k) {
						int64_t pos = base + static_cast<int64_t>(k);
						if (replicate)
							pos = std::clamp<int64_t>(
								pos, 0,
								static_cast<int64_t>(T) - 1);
						if (pos >= 0 && pos < static_cast<int64_t>(T))
							acc += xi[static_cast<size_t>(pos)] * wi[k];
					}
				}
				y[t] = acc;
			}
		}
	});
	return out_T;
}

void transpose_ct_to_tc(const float *in_ct, uint32_t C, uint32_t T, float *out_tc)
{
	for (uint32_t t = 0u; t < T; ++t) {
		float *row = out_tc + static_cast<size_t>(t) * C;
		for (uint32_t c = 0u; c < C; ++c)
			row[c] = in_ct[static_cast<size_t>(c) * T + t];
	}
}

void layernorm_rows(const float *x, uint32_t n_rows, uint32_t d, const std::vector<float> &w,
                    const std::vector<float> &b, float eps, float *y)
{
	const float *wp = w.data();
	const float *bp = b.data();
	par_for(n_rows, 16u, [&](size_t rb, size_t re) {
		for (size_t r = rb; r < re; ++r) {
			const float *xr = x + r * d;
			float *yr = y + r * d;
			double mean = 0.0;
			for (uint32_t i = 0u; i < d; ++i)
				mean += static_cast<double>(xr[i]);
			mean /= static_cast<double>(d);
			double var = 0.0;
			for (uint32_t i = 0u; i < d; ++i) {
				const double diff = static_cast<double>(xr[i]) - mean;
				var += diff * diff;
			}
			var /= static_cast<double>(d);
			const double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
			for (uint32_t i = 0u; i < d; ++i) {
				const double n = (static_cast<double>(xr[i]) - mean) * inv;
				yr[i] = static_cast<float>(n * static_cast<double>(wp[i]) +
				                           static_cast<double>(bp[i]));
			}
		}
	});
}

void linear_rows(const float *x, uint32_t n_rows, const TtsLinearF32 &lin, float *y,
                 bool add_residual = false, const float *scale = nullptr)
{
	const uint32_t out_d = lin.out_dim;
	const uint32_t in_d = lin.in_dim;
	const float *W = lin.weight.data();
	const float *B = lin.bias.empty() ? nullptr : lin.bias.data();
	par_for(n_rows, 4u, [&](size_t rb, size_t re) {
		for (size_t r = rb; r < re; ++r) {
			const float *xr = x + r * in_d;
			float *yr = y + r * out_d;
			for (uint32_t o = 0u; o < out_d; ++o) {
				const float *wo = W + static_cast<size_t>(o) * in_d;
				float acc = B ? B[o] : 0.0f;
				for (uint32_t i = 0u; i < in_d; ++i)
					acc += xr[i] * wo[i];
				if (scale)
					acc *= scale[o];
				yr[o] = add_residual ? (yr[o] + acc) : acc;
			}
		}
	});
}

void apply_rope_neox(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta)
{
	const uint32_t half = head_dim / 2u;
	for (uint32_t h = 0u; h < n_heads; ++h) {
		float *vh = vec + static_cast<size_t>(h) * head_dim;
		for (uint32_t i = 0u; i < half; ++i) {
			const double freq = std::pow(static_cast<double>(theta),
			                             -2.0 * static_cast<double>(i) /
			                                     static_cast<double>(head_dim));
			const double ang = static_cast<double>(pos) * freq;
			const float c = static_cast<float>(std::cos(ang));
			const float s = static_cast<float>(std::sin(ang));
			const float x0 = vh[i];
			const float x1 = vh[i + half];
			vh[i] = x0 * c - x1 * s;
			vh[i + half] = x1 * c + x0 * s;
		}
	}
}

void run_mimi_tf_layer(const TtsMimiTransformerLayerWeights &lw, uint32_t T, uint32_t H,
                       uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim, uint32_t inter,
                       float eps, float rope_theta, uint32_t swa, float *state)
{
	const uint32_t q_dim = n_heads * head_dim;
	const uint32_t kv_dim = n_kv_heads * head_dim;
	const uint32_t kv_group = n_heads / n_kv_heads;
	const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

	std::vector<float> norm(static_cast<size_t>(T) * H);
	std::vector<float> q(static_cast<size_t>(T) * q_dim);
	std::vector<float> k(static_cast<size_t>(T) * kv_dim);
	std::vector<float> v(static_cast<size_t>(T) * kv_dim);
	std::vector<float> attn_out(static_cast<size_t>(T) * q_dim, 0.0f);

	layernorm_rows(state, T, H, lw.input_ln_w, lw.input_ln_b, eps, norm.data());
	linear_rows(norm.data(), T, lw.q_proj, q.data());
	linear_rows(norm.data(), T, lw.k_proj, k.data());
	linear_rows(norm.data(), T, lw.v_proj, v.data());

	for (uint32_t t = 0u; t < T; ++t) {
		apply_rope_neox(q.data() + static_cast<size_t>(t) * q_dim, n_heads, head_dim, t,
		                rope_theta);
		apply_rope_neox(k.data() + static_cast<size_t>(t) * kv_dim, n_kv_heads, head_dim, t,
		                rope_theta);
	}

	par_for(T, 4u, [&](size_t tb, size_t te) {
		std::vector<float> scores;
		for (size_t t = tb; t < te; ++t) {
			const size_t k_start = (swa > 0u && t + 1u > swa) ? (t + 1u - swa) : 0u;
			const size_t k_len = t + 1u - k_start;
			scores.resize(k_len);
			for (uint32_t h = 0u; h < n_heads; ++h) {
				const uint32_t kvh = h / kv_group;
				const float *qh =
					q.data() + t * q_dim + static_cast<size_t>(h) * head_dim;
				float max_s = -std::numeric_limits<float>::infinity();
				for (size_t j = 0u; j < k_len; ++j) {
					const float *kj = k.data() + (k_start + j) * kv_dim +
					                  static_cast<size_t>(kvh) * head_dim;
					float dot = 0.0f;
					for (uint32_t d = 0u; d < head_dim; ++d)
						dot += qh[d] * kj[d];
					const float s = dot * attn_scale;
					scores[j] = s;
					if (s > max_s)
						max_s = s;
				}
				float sum = 0.0f;
				for (size_t j = 0u; j < k_len; ++j) {
					scores[j] = std::expf(scores[j] - max_s);
					sum += scores[j];
				}
				const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
				float *oh = attn_out.data() + t * q_dim +
				            static_cast<size_t>(h) * head_dim;
				std::fill_n(oh, head_dim, 0.0f);
				for (size_t j = 0u; j < k_len; ++j) {
					const float wj = scores[j] * inv;
					const float *vj = v.data() + (k_start + j) * kv_dim +
					                  static_cast<size_t>(kvh) * head_dim;
					for (uint32_t d = 0u; d < head_dim; ++d)
						oh[d] += wj * vj[d];
				}
			}
		}
	});

	linear_rows(attn_out.data(), T, lw.o_proj, state, /*add_residual=*/true,
	            lw.attn_scale.data());

	layernorm_rows(state, T, H, lw.post_attn_ln_w, lw.post_attn_ln_b, eps, norm.data());
	std::vector<float> mid(static_cast<size_t>(T) * inter);
	linear_rows(norm.data(), T, lw.fc1, mid.data());
	par_for(mid.size(), 2048u, [&](size_t b, size_t e) {
		for (size_t i = b; i < e; ++i)
			mid[i] = gelu_exact(mid[i]);
	});
	linear_rows(mid.data(), T, lw.fc2, state, /*add_residual=*/true, lw.mlp_scale.data());
}

int32_t nearest_codebook_l2(const float *vec, const float *cb, uint32_t cb_size, uint32_t dim)
{
	int32_t best = 0;
	float best_dist = std::numeric_limits<float>::infinity();
	for (uint32_t c = 0u; c < cb_size; ++c) {
		const float *row = cb + static_cast<size_t>(c) * dim;
		float dist = 0.0f;
		for (uint32_t d = 0u; d < dim; ++d) {
			const float diff = vec[d] - row[d];
			dist += diff * diff;
		}
		if (dist < best_dist) {
			best_dist = dist;
			best = static_cast<int32_t>(c);
		}
	}
	return best;
}

} /* namespace */

int tts_load_speaker_encoder_weights(const ModelStore &store, const Qwen3TtsConfig &cfg,
                                     TtsSpeakerEncoderWeights &out, std::string *err)
{
	out = TtsSpeakerEncoderWeights();
	if (!store.is_open()) {
		set_err(err, "ModelStore is not open");
		return -EINVAL;
	}
	if (!cfg.valid()) {
		set_err(err, "invalid Qwen3TtsConfig");
		return -EINVAL;
	}

	const uint32_t c0 = cfg.spk_channels[0];
	const uint32_t c4 = cfg.spk_channels[4];
	const uint32_t edim = cfg.resolved_spk_enc_dim();

	int rc = load_store_conv1d(store, "speaker_encoder.blocks.0.conv", c0, cfg.spk_mel_dim,
	                           cfg.spk_kernel_sizes[0], 1u, cfg.spk_dilations[0], true,
	                           out.block0, err);
	if (rc != 0)
		return rc;

	uint32_t prev_c = c0;
	for (size_t b = 0u; b < 3u; ++b) {
		const uint32_t c = cfg.spk_channels[b + 1u];
		const uint32_t k = cfg.spk_kernel_sizes[b + 1u];
		const uint32_t dil = cfg.spk_dilations[b + 1u];
		const uint32_t chunk_c = c / cfg.spk_res2net_scale;
		const std::string p = "speaker_encoder.blocks." + std::to_string(b + 1u) + ".";
		TtsSeRes2NetBlockWeights &blk = out.blocks[b];

		if ((rc = load_store_conv1d(store, p + "tdnn1.conv", c, prev_c, 1u, 1u, 1u, true,
		                            blk.tdnn1, err)) != 0)
			return rc;
		blk.res2.resize(cfg.spk_res2net_scale - 1u);
		for (uint32_t s = 0u; s < cfg.spk_res2net_scale - 1u; ++s) {
			const std::string rp =
				p + "res2net_block.blocks." + std::to_string(s) + ".conv";
			if ((rc = load_store_conv1d(store, rp, chunk_c, chunk_c, k, 1u, dil, true,
			                            blk.res2[s], err)) != 0)
				return rc;
		}
		if ((rc = load_store_conv1d(store, p + "tdnn2.conv", c, c, 1u, 1u, 1u, true,
		                            blk.tdnn2, err)) != 0 ||
		    (rc = load_store_conv1d(store, p + "se_block.conv1", cfg.spk_se_channels, c, 1u,
		                            1u, 1u, true, blk.se_conv1, err)) != 0 ||
		    (rc = load_store_conv1d(store, p + "se_block.conv2", c, cfg.spk_se_channels, 1u,
		                            1u, 1u, true, blk.se_conv2, err)) != 0) {
			return rc;
		}
		prev_c = c;
	}

	const uint32_t mfa_in = cfg.spk_channels[1] + cfg.spk_channels[2] + cfg.spk_channels[3];
	if ((rc = load_store_conv1d(store, "speaker_encoder.mfa.conv", c4, mfa_in,
	                            cfg.spk_kernel_sizes[4], 1u, cfg.spk_dilations[4], true,
	                            out.mfa, err)) != 0 ||
	    (rc = load_store_conv1d(store, "speaker_encoder.asp.tdnn.conv",
	                            cfg.spk_attention_channels, 3u * c4, 1u, 1u, 1u, true,
	                            out.asp_tdnn, err)) != 0 ||
	    (rc = load_store_conv1d(store, "speaker_encoder.asp.conv", c4,
	                            cfg.spk_attention_channels, 1u, 1u, 1u, true, out.asp_conv,
	                            err)) != 0 ||
	    (rc = load_store_conv1d(store, "speaker_encoder.fc", edim, 2u * c4, 1u, 1u, 1u, true,
	                            out.fc, err)) != 0) {
		return rc;
	}
	return 0;
}

int tts_load_speech_encoder_weights(const Qwen3TtsConfig &cfg, TtsSpeechEncoderWeights &out,
                                    std::string *err)
{
	out = TtsSpeechEncoderWeights();
	if (cfg.speech_tokenizer_dir.empty()) {
		set_err(err, "Qwen3TtsConfig.speech_tokenizer_dir is empty");
		return -EINVAL;
	}
	const std::string st_path = hf_join_path(cfg.speech_tokenizer_dir, "model.safetensors");
	SafetensorsHfArchive archive;
	int rc = archive.open_weights_only(st_path, err);
	if (rc != 0)
		return rc;

	const auto &raw = archive.raw_tensors();

	/* 1. SEANet causal encoder */
	if ((rc = load_st_conv1d(raw, "encoder.encoder.layers.0.conv", cfg.enc_num_filters, 1u,
	                         cfg.enc_kernel_size, 1u, false, out.in_conv, err)) != 0) {
		return rc;
	}

	const size_t n_stages = cfg.enc_upsampling_ratios.size();
	out.res_units.resize(n_stages);
	out.down_convs.resize(n_stages);
	uint32_t cur_c = cfg.enc_num_filters;
	for (size_t s = 0u; s < n_stages; ++s) {
		const uint32_t r = cfg.enc_upsampling_ratios[n_stages - 1u - s];
		const uint32_t mid_c = cur_c / cfg.enc_compress;
		const uint32_t next_c = cur_c * 2u;
		const size_t res_idx = 1u + 3u * s;
		const size_t down_idx = 3u + 3u * s;
		const std::string rp = "encoder.encoder.layers." + std::to_string(res_idx) + ".";
		const std::string dp =
			"encoder.encoder.layers." + std::to_string(down_idx) + ".conv";
		if ((rc = load_st_conv1d(raw, rp + "block.1.conv", mid_c, cur_c,
		                         cfg.enc_residual_kernel_size, 1u, false,
		                         out.res_units[s].conv1, err)) != 0 ||
		    (rc = load_st_conv1d(raw, rp + "block.3.conv", cur_c, mid_c, 1u, 1u, false,
		                         out.res_units[s].conv2, err)) != 0 ||
		    (rc = load_st_conv1d(raw, dp, next_c, cur_c, 2u * r, r, false,
		                         out.down_convs[s], err)) != 0) {
			return rc;
		}
		cur_c = next_c;
	}

	const size_t out_idx = 2u + 3u * n_stages;
	if ((rc = load_st_conv1d(raw, "encoder.encoder.layers." + std::to_string(out_idx) + ".conv",
	                         cfg.enc_hidden_size, cur_c, cfg.enc_last_kernel_size, 1u, false,
	                         out.out_conv, err)) != 0) {
		return rc;
	}

	/* 2. Causal encoder transformer (LayerNorm + RoPE + SWA + 2-matrix GELU MLP) */
	const uint32_t q_dim = cfg.enc_num_attention_heads * cfg.enc_head_dim;
	const uint32_t kv_dim = cfg.enc_num_key_value_heads * cfg.enc_head_dim;
	out.tf_layers.resize(cfg.enc_num_hidden_layers);
	for (uint32_t l = 0u; l < cfg.enc_num_hidden_layers; ++l) {
		const std::string p =
			"encoder.encoder_transformer.layers." + std::to_string(l) + ".";
		TtsMimiTransformerLayerWeights &lw = out.tf_layers[l];
		if ((rc = load_st_tensor(raw, p + "input_layernorm.weight", {cfg.enc_hidden_size},
		                         lw.input_ln_w, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "input_layernorm.bias", {cfg.enc_hidden_size},
		                         lw.input_ln_b, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "post_attention_layernorm.weight",
		                         {cfg.enc_hidden_size}, lw.post_attn_ln_w, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "post_attention_layernorm.bias",
		                         {cfg.enc_hidden_size}, lw.post_attn_ln_b, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "self_attn_layer_scale.scale",
		                         {cfg.enc_hidden_size}, lw.attn_scale, err)) != 0 ||
		    (rc = load_st_tensor(raw, p + "mlp_layer_scale.scale", {cfg.enc_hidden_size},
		                         lw.mlp_scale, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.q_proj", q_dim, cfg.enc_hidden_size,
		                         false, lw.q_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.k_proj", kv_dim, cfg.enc_hidden_size,
		                         false, lw.k_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.v_proj", kv_dim, cfg.enc_hidden_size,
		                         false, lw.v_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "self_attn.o_proj", cfg.enc_hidden_size, q_dim,
		                         false, lw.o_proj, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "mlp.fc1", cfg.enc_intermediate_size,
		                         cfg.enc_hidden_size, false, lw.fc1, err)) != 0 ||
		    (rc = load_st_linear(raw, p + "mlp.fc2", cfg.enc_hidden_size,
		                         cfg.enc_intermediate_size, false, lw.fc2, err)) != 0) {
			return rc;
		}
	}

	/* 3. Optional 25 Hz -> 12.5 Hz downsample conv */
	const uint32_t ds_stride = cfg.resolved_enc_downsample_stride();
	if (ds_stride > 1u) {
		out.has_downsample = true;
		if ((rc = load_st_conv1d(raw, "encoder.downsample.conv", cfg.enc_hidden_size,
		                         cfg.enc_hidden_size, 2u * ds_stride, ds_stride, true,
		                         out.downsample, err)) != 0) {
			return rc;
		}
	}

	/* 4. Split semantic + acoustic RVQ quantizers */
	if ((rc = load_st_proj_1x1(raw,
	                           "encoder.quantizer.semantic_residual_vector_quantizer."
	                           "input_proj",
	                           cfg.enc_codebook_dim, cfg.enc_hidden_size, out.sem_in_proj,
	                           err)) != 0 ||
	    (rc = load_st_mimi_codebook(raw,
	                                "encoder.quantizer.semantic_residual_vector_quantizer."
	                                "layers.0",
	                                cfg.enc_codebook_size, cfg.enc_codebook_dim,
	                                out.sem_codebook, err)) != 0 ||
	    (rc = load_st_proj_1x1(raw,
	                           "encoder.quantizer.acoustic_residual_vector_quantizer."
	                           "input_proj",
	                           cfg.enc_codebook_dim, cfg.enc_hidden_size, out.ac_in_proj,
	                           err)) != 0) {
		return rc;
	}

	const uint32_t n_ac = cfg.num_code_groups - 1u;
	out.ac_codebooks.resize(n_ac);
	for (uint32_t g = 0u; g < n_ac; ++g) {
		const std::string p =
			"encoder.quantizer.acoustic_residual_vector_quantizer.layers." +
			std::to_string(g);
		if ((rc = load_st_mimi_codebook(raw, p, cfg.enc_codebook_size, cfg.enc_codebook_dim,
		                                out.ac_codebooks[g], err)) != 0) {
			return rc;
		}
	}
	return 0;
}

int tts_cpu_extract_speaker_embedding(const Qwen3TtsConfig &cfg, const TtsSpeakerEncoderWeights &w,
                                      const float *pcm_24k, size_t n_samples,
                                      std::vector<float> &out_embedding, std::string *err)
{
	out_embedding.clear();
	if (!pcm_24k || n_samples == 0u) {
		set_err(err, "empty reference PCM for speaker_encoder");
		return -EINVAL;
	}
	for (size_t i = 0u; i < n_samples; ++i) {
		if (!std::isfinite(pcm_24k[i])) {
			set_err(err, "reference PCM contains non-finite samples");
			return -EINVAL;
		}
	}

	std::vector<float> mel;
	uint32_t T = 0u;
	int rc = audio_compute_qwen3_spk_mel(
		pcm_24k, n_samples, cfg.spk_sample_rate, cfg.spk_mel_dim, cfg.spk_n_fft,
		cfg.spk_hop_length, cfg.spk_win_length, cfg.spk_fmin, cfg.spk_fmax, mel, T, err);
	if (rc != 0)
		return rc;

	/* Block 0: TDNN (reflect-pad k=5 + ReLU) */
	const uint32_t c0 = cfg.spk_channels[0];
	std::vector<float> x(static_cast<size_t>(c0) * T);
	reflect_conv1d_f32(mel.data(), T, w.block0, x.data(), /*apply_relu=*/true);

	/* Blocks 1..3: SE-Res2Net blocks */
	std::array<std::vector<float>, 3> block_outs;
	for (size_t b = 0u; b < 3u; ++b) {
		const TtsSeRes2NetBlockWeights &blk = w.blocks[b];
		const uint32_t C = cfg.spk_channels[b + 1u];
		const uint32_t S = cfg.spk_res2net_scale;
		const uint32_t chunk_c = C / S;

		std::vector<float> y(static_cast<size_t>(C) * T);
		reflect_conv1d_f32(x.data(), T, blk.tdnn1, y.data(), /*apply_relu=*/true);

		/* Res2Net multi-scale split */
		std::vector<float> r2(static_cast<size_t>(C) * T);
		std::memcpy(r2.data(), y.data(), static_cast<size_t>(chunk_c) * T * sizeof(float));
		std::vector<float> slice_in(static_cast<size_t>(chunk_c) * T);
		for (uint32_t s = 1u; s < S; ++s) {
			const float *ys = y.data() + static_cast<size_t>(s) * chunk_c * T;
			float *dst = r2.data() + static_cast<size_t>(s) * chunk_c * T;
			if (s == 1u) {
				reflect_conv1d_f32(ys, T, blk.res2[0], dst, /*apply_relu=*/true);
			} else {
				const float *prev =
					r2.data() + static_cast<size_t>(s - 1u) * chunk_c * T;
				const size_t n_el = static_cast<size_t>(chunk_c) * T;
				for (size_t i = 0u; i < n_el; ++i)
					slice_in[i] = ys[i] + prev[i];
				reflect_conv1d_f32(slice_in.data(), T, blk.res2[s - 1u], dst,
				                   /*apply_relu=*/true);
			}
		}

		reflect_conv1d_f32(r2.data(), T, blk.tdnn2, y.data(), /*apply_relu=*/true);

		/* Squeeze-and-Excitation (global average pool -> conv1+ReLU -> conv2+sigmoid) */
		std::vector<float> se_mean(C, 0.0f);
		const float inv_t = 1.0f / static_cast<float>(T);
		for (uint32_t c = 0u; c < C; ++c) {
			double sum = 0.0;
			const float *yc = y.data() + static_cast<size_t>(c) * T;
			for (uint32_t t = 0u; t < T; ++t)
				sum += static_cast<double>(yc[t]);
			se_mean[c] = static_cast<float>(sum) * inv_t;
		}
		std::vector<float> se_mid(cfg.spk_se_channels, 0.0f);
		reflect_conv1d_f32(se_mean.data(), 1u, blk.se_conv1, se_mid.data(),
		                   /*apply_relu=*/true);
		std::vector<float> se_gate(C, 0.0f);
		reflect_conv1d_f32(se_mid.data(), 1u, blk.se_conv2, se_gate.data(),
		                   /*apply_relu=*/false);
		for (uint32_t c = 0u; c < C; ++c) {
			const float g = 1.0f / (1.0f + std::expf(-se_gate[c]));
			float *yc = y.data() + static_cast<size_t>(c) * T;
			const float *xc = x.data() + static_cast<size_t>(c) * T;
			const bool has_res = (x.size() == y.size());
			for (uint32_t t = 0u; t < T; ++t)
				yc[t] = yc[t] * g + (has_res ? xc[t] : 0.0f);
		}
		block_outs[b] = std::move(y);
		x = block_outs[b];
	}

	/* Multi-layer Feature Aggregation (concat [h1, h2, h3] -> mfa k=1 + ReLU) */
	const uint32_t c4 = cfg.spk_channels[4];
	std::vector<float> mfa_in(static_cast<size_t>(c4) * T);
	size_t c_off = 0u;
	for (size_t b = 0u; b < 3u; ++b) {
		const size_t n_el = block_outs[b].size();
		std::memcpy(mfa_in.data() + c_off, block_outs[b].data(), n_el * sizeof(float));
		c_off += n_el;
	}
	std::vector<float> m(static_cast<size_t>(c4) * T);
	reflect_conv1d_f32(mfa_in.data(), T, w.mfa, m.data(), /*apply_relu=*/true);

	/* Attentive Statistics Pooling (ASP) */
	std::vector<float> g_mean(c4, 0.0f);
	std::vector<float> g_std(c4, 0.0f);
	for (uint32_t c = 0u; c < c4; ++c) {
		const float *mc = m.data() + static_cast<size_t>(c) * T;
		double mean = 0.0;
		for (uint32_t t = 0u; t < T; ++t)
			mean += static_cast<double>(mc[t]);
		mean /= static_cast<double>(T);
		double var = 0.0;
		for (uint32_t t = 0u; t < T; ++t) {
			const double diff = static_cast<double>(mc[t]) - mean;
			var += diff * diff;
		}
		var /= static_cast<double>(T);
		g_mean[c] = static_cast<float>(mean);
		g_std[c] = static_cast<float>(std::sqrt(std::max(var, 1e-12)));
	}

	std::vector<float> asp_cat(static_cast<size_t>(3u * c4) * T);
	std::memcpy(asp_cat.data(), m.data(), m.size() * sizeof(float));
	for (uint32_t c = 0u; c < c4; ++c) {
		float *dst_m = asp_cat.data() + static_cast<size_t>(c4 + c) * T;
		float *dst_s = asp_cat.data() + static_cast<size_t>(2u * c4 + c) * T;
		std::fill_n(dst_m, T, g_mean[c]);
		std::fill_n(dst_s, T, g_std[c]);
	}

	std::vector<float> asp_h(static_cast<size_t>(cfg.spk_attention_channels) * T);
	/* Upstream AttentiveStatisticsPooling: tanh(relu(tdnn(x))). */
	reflect_conv1d_f32(asp_cat.data(), T, w.asp_tdnn, asp_h.data(), /*apply_relu=*/true);
	for (float &v : asp_h)
		v = std::tanhf(v);

	std::vector<float> asp_logits(static_cast<size_t>(c4) * T);
	reflect_conv1d_f32(asp_h.data(), T, w.asp_conv, asp_logits.data(), /*apply_relu=*/false);

	std::vector<float> pooled(static_cast<size_t>(2u * c4), 0.0f);
	par_for(c4, 16u, [&](size_t cb, size_t ce) {
		std::vector<float> alpha(T);
		for (size_t c = cb; c < ce; ++c) {
			const float *lc = asp_logits.data() + c * T;
			const float *mc = m.data() + c * T;
			float max_l = -std::numeric_limits<float>::infinity();
			for (uint32_t t = 0u; t < T; ++t) {
				if (lc[t] > max_l)
					max_l = lc[t];
			}
			double sum = 0.0;
			for (uint32_t t = 0u; t < T; ++t) {
				const float e = std::expf(lc[t] - max_l);
				alpha[t] = e;
				sum += static_cast<double>(e);
			}
			const double inv = sum > 0.0 ? (1.0 / sum) : 0.0;
			double wmean = 0.0;
			for (uint32_t t = 0u; t < T; ++t) {
				alpha[t] = static_cast<float>(static_cast<double>(alpha[t]) * inv);
				wmean += static_cast<double>(alpha[t]) * static_cast<double>(mc[t]);
			}
			double wvar = 0.0;
			for (uint32_t t = 0u; t < T; ++t) {
				const double diff = static_cast<double>(mc[t]) - wmean;
				wvar += static_cast<double>(alpha[t]) * diff * diff;
			}
			pooled[c] = static_cast<float>(wmean);
			pooled[c4 + c] = static_cast<float>(std::sqrt(std::max(wvar, 1e-12)));
		}
	});

	/* Final FC projection [2*c4] -> [enc_dim] */
	const uint32_t edim = cfg.resolved_spk_enc_dim();
	out_embedding.resize(edim, 0.0f);
	reflect_conv1d_f32(pooled.data(), 1u, w.fc, out_embedding.data(), /*apply_relu=*/false);
	return 0;
}

int tts_cpu_encode_audio_codes(const Qwen3TtsConfig &cfg, const TtsSpeechEncoderWeights &w,
                               const float *pcm_24k, size_t n_samples,
                               std::vector<int32_t> &out_codes, uint32_t &out_n_frames,
                               std::string *err)
{
	out_codes.clear();
	out_n_frames = 0u;
	if (!pcm_24k || n_samples == 0u) {
		set_err(err, "empty reference PCM for speech_tokenizer encoder");
		return -EINVAL;
	}
	if (n_samples > static_cast<size_t>(kMaxMaxRefAudioSec) * cfg.enc_input_sample_rate) {
		set_err(err, "reference audio exceeds maximum sample count");
		return -EINVAL;
	}
	for (size_t i = 0u; i < n_samples; ++i) {
		if (!std::isfinite(pcm_24k[i])) {
			set_err(err, "reference PCM contains non-finite samples");
			return -EINVAL;
		}
	}

	/* 1. SEANet causal encoder */
	std::vector<float> cur;
	uint32_t cur_T =
		mimi_causal_conv1d_f32(pcm_24k, static_cast<uint32_t>(n_samples), w.in_conv, cur);

	std::vector<float> act, mid, res_out, next_buf;
	for (size_t s = 0u; s < w.res_units.size(); ++s) {
		act.resize(cur.size());
		par_for(cur.size(), 2048u, [&](size_t b, size_t e) {
			for (size_t i = b; i < e; ++i)
				act[i] = elu_f32(cur[i]);
		});
		mimi_causal_conv1d_f32(act.data(), cur_T, w.res_units[s].conv1, mid);
		par_for(mid.size(), 2048u, [&](size_t b, size_t e) {
			for (size_t i = b; i < e; ++i)
				mid[i] = elu_f32(mid[i]);
		});
		mimi_causal_conv1d_f32(mid.data(), cur_T, w.res_units[s].conv2, res_out);
		for (size_t i = 0u; i < cur.size(); ++i)
			cur[i] += res_out[i];

		par_for(cur.size(), 2048u, [&](size_t b, size_t e) {
			for (size_t i = b; i < e; ++i)
				cur[i] = elu_f32(cur[i]);
		});
		cur_T = mimi_causal_conv1d_f32(cur.data(), cur_T, w.down_convs[s], next_buf);
		cur.swap(next_buf);
	}

	par_for(cur.size(), 2048u, [&](size_t b, size_t e) {
		for (size_t i = b; i < e; ++i)
			cur[i] = elu_f32(cur[i]);
	});
	cur_T = mimi_causal_conv1d_f32(cur.data(), cur_T, w.out_conv, next_buf);
	cur.swap(next_buf);

	/* 2. Causal encoder transformer ([T, enc_hidden_size]) */
	const uint32_t H = cfg.enc_hidden_size;
	std::vector<float> tf_state(static_cast<size_t>(cur_T) * H);
	transpose_ct_to_tc(cur.data(), H, cur_T, tf_state.data());
	for (uint32_t l = 0u; l < cfg.enc_num_hidden_layers; ++l) {
		run_mimi_tf_layer(w.tf_layers[l], cur_T, H, cfg.enc_num_attention_heads,
		                  cfg.enc_num_key_value_heads, cfg.enc_head_dim,
		                  cfg.enc_intermediate_size, cfg.enc_norm_eps, cfg.enc_rope_theta,
		                  cfg.enc_sliding_window, tf_state.data());
	}

	/* 3. Optional 25 Hz -> 12.5 Hz causal downsample */
	std::vector<float> latent_tc;
	uint32_t T_out = cur_T;
	if (w.has_downsample) {
		std::vector<float> tf_ct(static_cast<size_t>(H) * cur_T);
		for (uint32_t c = 0u; c < H; ++c) {
			for (uint32_t t = 0u; t < cur_T; ++t)
				tf_ct[static_cast<size_t>(c) * cur_T + t] =
					tf_state[static_cast<size_t>(t) * H + c];
		}
		std::vector<float> ds_ct;
		T_out = mimi_causal_conv1d_f32(tf_ct.data(), cur_T, w.downsample, ds_ct,
		                               /*replicate=*/true);
		latent_tc.resize(static_cast<size_t>(T_out) * H);
		transpose_ct_to_tc(ds_ct.data(), H, T_out, latent_tc.data());
	} else {
		latent_tc = std::move(tf_state);
	}

	/* 4. Split semantic (code_0) + acoustic (code_1..code_{G-1}) RVQ quantization */
	const uint32_t G = cfg.num_code_groups;
	const uint32_t cb_dim = cfg.enc_codebook_dim;
	const uint32_t cb_size = cfg.enc_codebook_size;
	std::vector<float> sem_z(static_cast<size_t>(T_out) * cb_dim);
	std::vector<float> ac_z(static_cast<size_t>(T_out) * cb_dim);
	linear_rows(latent_tc.data(), T_out, w.sem_in_proj, sem_z.data());
	linear_rows(latent_tc.data(), T_out, w.ac_in_proj, ac_z.data());

	out_codes.assign(static_cast<size_t>(T_out) * G, 0);
	out_n_frames = T_out;

	par_for(T_out, 4u, [&](size_t tb, size_t te) {
		std::vector<float> residual(cb_dim);
		for (size_t t = tb; t < te; ++t) {
			int32_t *frame = out_codes.data() + t * G;
			frame[0] = nearest_codebook_l2(sem_z.data() + t * cb_dim,
			                               w.sem_codebook.data(), cb_size, cb_dim);

			const float *ac_t = ac_z.data() + t * cb_dim;
			std::memcpy(residual.data(), ac_t, cb_dim * sizeof(float));
			for (uint32_t g = 0u; g < G - 1u; ++g) {
				const float *cb = w.ac_codebooks[g].data();
				const int32_t best =
					nearest_codebook_l2(residual.data(), cb, cb_size, cb_dim);
				frame[g + 1u] = best;
				const float *row = cb + static_cast<size_t>(best) * cb_dim;
				for (uint32_t d = 0u; d < cb_dim; ++d)
					residual[d] -= row[d];
			}
		}
	});
	return 0;
}

} /* namespace cinder */
