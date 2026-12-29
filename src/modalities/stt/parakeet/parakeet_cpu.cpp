/*
 * Cinder: engine/parakeet_cpu.cpp
 *
 * Shared ADR 0002 Parakeet weight loader and exact FP32 CPU reference oracle
 * (`CpuParakeetBackend`) for FastConformer-TDT inference.
 */
#include "modalities/stt/parakeet/parakeet_backend.h"

#include "quant/quant_format.h"
#include "formats/weight_materializer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <thread>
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

uint32_t parakeet_cpu_threads()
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
		std::min<size_t>(parakeet_cpu_threads(), n / std::max<size_t>(min_per_thread, 1u));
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

inline float sigmoid_f32(float x)
{
	if (x >= 0.0f) {
		const float z = std::exp(-x);
		return 1.0f / (1.0f + z);
	}
	const float z = std::exp(x);
	return z / (1.0f + z);
}

inline float silu_f32(float x)
{
	return x * sigmoid_f32(x);
}

int materialize_to_f32(const ModelStore &store, const TensorView &tv, std::vector<float> &dst,
                       std::string *err)
{
	const uint64_t total = tv.nelements();
	if (total == 0u || tv.dims[0] == 0u || (total % tv.dims[0]) != 0u) {
		set_err(err, "parakeet tensor " + tv.name + " has zero or invalid dims");
		return -EINVAL;
	}
	const uint64_t cols = tv.dims[0];
	const uint64_t rows = total / cols;
	return materialize_f32_rows(store, tv, static_cast<size_t>(rows), static_cast<size_t>(cols),
	                            dst, err);
}

int load_tensor_f32(const ModelStore &store, const std::string &name, uint64_t expected_rows,
                    uint64_t expected_cols, std::vector<float> &dst, bool optional,
                    std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing parakeet tensor: " + name);
		return -ENOENT;
	}
	const uint64_t total = tv->nelements();
	uint64_t rows = 0u, cols = 0u;
	if (expected_rows == 1u) {
		rows = 1u;
		cols = total;
	} else {
		cols = tv->dims[0];
		rows = (cols > 0u) ? (total / cols) : 0u;
	}
	if (rows == 0u || cols == 0u || rows * cols != total ||
	    (expected_rows != 0u && rows != expected_rows) ||
	    (expected_cols != 0u && cols != expected_cols)) {
		set_err(err, "parakeet tensor " + name + " has unexpected shape (rows=" +
		                     std::to_string(rows) + ", cols=" + std::to_string(cols) + ")");
		return -EINVAL;
	}
	return materialize_to_f32(store, *tv, dst, err);
}

int load_linear_f32(const ModelStore &store, const std::string &prefix, uint32_t out_dim,
                    uint32_t in_dim, bool bias_optional, ParakeetLinearF32 &dst, std::string *err)
{
	dst = ParakeetLinearF32{};
	dst.out_dim = out_dim;
	dst.in_dim = in_dim;
	int rc =
		load_tensor_f32(store, prefix + ".weight", out_dim, in_dim, dst.weight, false, err);
	if (rc != 0)
		return rc;
	rc = load_tensor_f32(store, prefix + ".bias", 1u, out_dim, dst.bias, bias_optional, err);
	if (rc != 0)
		return rc;
	if (dst.bias.empty())
		dst.bias.assign(out_dim, 0.0f);
	return 0;
}

/* Load Conv1d with k=1 as a [out_dim, in_dim] linear (supports 2D [out, in], MLX 3D [out, 1, in], PyTorch 3D [out, in, 1]). */
int load_pointwise_conv1d_f32(const ModelStore &store, const std::string &prefix, uint32_t out_dim,
                              uint32_t in_dim, bool bias_optional, ParakeetLinearF32 &dst,
                              std::string *err)
{
	dst = ParakeetLinearF32{};
	dst.out_dim = out_dim;
	dst.in_dim = in_dim;
	const std::string wname = prefix + ".weight";
	const TensorView *tv = store.find_tensor(wname);
	if (!tv) {
		set_err(err, "missing parakeet pointwise conv1d tensor: " + wname);
		return -ENOENT;
	}
	const uint64_t expected_total =
		static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(in_dim);
	bool shape_ok = false;
	if (tv->ndims == 2u) {
		shape_ok = (tv->dims[1] == out_dim && tv->dims[0] == in_dim);
	} else if (tv->ndims == 3u && tv->dims[2] == out_dim) {
		shape_ok = (tv->dims[0] == in_dim && tv->dims[1] == 1u) ||
		           (tv->dims[0] == 1u && tv->dims[1] == in_dim);
	}
	if (!shape_ok || tv->nelements() != expected_total) {
		set_err(err, "parakeet pointwise conv1d tensor " + wname +
		                     " does not match [out,1,in] or [out,in,1]");
		return -EINVAL;
	}
	int rc = materialize_to_f32(store, *tv, dst.weight, err);
	if (rc != 0)
		return rc;
	rc = load_tensor_f32(store, prefix + ".bias", 1u, out_dim, dst.bias, bias_optional, err);
	if (rc != 0)
		return rc;
	if (dst.bias.empty())
		dst.bias.assign(out_dim, 0.0f);
	return 0;
}

int load_ln_f32(const ModelStore &store, const std::string &prefix, uint32_t d_model,
                ParakeetLayerNormF32 &dst, std::string *err)
{
	int rc = load_tensor_f32(store, prefix + ".weight", 1u, d_model, dst.weight, false, err);
	if (rc != 0)
		return rc;
	return load_tensor_f32(store, prefix + ".bias", 1u, d_model, dst.bias, false, err);
}

int load_conv2d_f32(const ModelStore &store, const std::string &prefix, uint32_t out_ch,
                    uint32_t in_ch, uint32_t kh, uint32_t kw, uint32_t groups, uint32_t stride,
                    uint32_t pad, ParakeetConv2dF32 &dst, std::string *err)
{
	dst = ParakeetConv2dF32{};
	dst.out_ch = out_ch;
	dst.in_ch = in_ch;
	dst.kh = kh;
	dst.kw = kw;
	dst.groups = groups;
	dst.stride = stride;
	dst.pad = pad;

	const std::string wname = prefix + ".weight";
	const TensorView *tv = store.find_tensor(wname);
	if (!tv) {
		set_err(err, "missing parakeet conv2d tensor: " + wname);
		return -ENOENT;
	}
	const uint64_t expected = static_cast<uint64_t>(out_ch) * in_ch * kh * kw;
	if (tv->ndims != 4u || tv->nelements() != expected || tv->dims[3] != out_ch) {
		set_err(err, "parakeet conv2d tensor " + wname + " has unexpected shape");
		return -EINVAL;
	}

	/* PyTorch [out, in, kh, kw] -> dims={kw, kh, in, out}.
	 * MLX     [out, kh, kw, in] -> dims={in, kw, kh, out}. */
	bool channels_last = false;
	if (tv->dims[0] == kw && tv->dims[1] == kh && tv->dims[2] == in_ch) {
		channels_last = false;
	} else if (tv->dims[0] == in_ch && tv->dims[1] == kw && tv->dims[2] == kh) {
		channels_last = true;
	} else {
		set_err(err, "parakeet conv2d tensor " + wname +
		                     " dims do not match [out,in,kh,kw] or [out,kh,kw,in]");
		return -EINVAL;
	}

	std::vector<float> raw;
	int rc = materialize_to_f32(store, *tv, raw, err);
	if (rc != 0)
		return rc;

	if (!channels_last) {
		dst.weight = std::move(raw);
	} else {
		dst.weight.resize(static_cast<size_t>(expected));
		for (uint32_t o = 0u; o < out_ch; ++o) {
			for (uint32_t h = 0u; h < kh; ++h) {
				for (uint32_t w = 0u; w < kw; ++w) {
					for (uint32_t ic = 0u; ic < in_ch; ++ic) {
						const size_t src_i =
							((static_cast<size_t>(o) * kh + h) * kw +
						         w) * in_ch +
							ic;
						const size_t dst_i =
							((static_cast<size_t>(o) * in_ch + ic) *
						                 kh +
						         h) * kw +
							w;
						dst.weight[dst_i] = raw[src_i];
					}
				}
			}
		}
	}

	rc = load_tensor_f32(store, prefix + ".bias", 1u, out_ch, dst.bias, true, err);
	if (rc != 0)
		return rc;
	if (dst.bias.empty())
		dst.bias.assign(out_ch, 0.0f);
	return 0;
}

int load_depthwise_conv_bn_f32(const ModelStore &store, const std::string &conv_prefix,
                               const std::string &bn_prefix, uint32_t channels,
                               uint32_t kernel_size, float bn_eps, ParakeetDepthwiseConv1dF32 &dst,
                               std::string *err)
{
	dst = ParakeetDepthwiseConv1dF32{};
	dst.channels = channels;
	dst.kernel_size = kernel_size;

	const std::string wname = conv_prefix + ".weight";
	const TensorView *tv = store.find_tensor(wname);
	if (!tv) {
		set_err(err, "missing parakeet depthwise conv tensor: " + wname);
		return -ENOENT;
	}
	const uint64_t expected = static_cast<uint64_t>(channels) * kernel_size;
	bool shape_ok = false;
	if (tv->ndims == 2u) {
		shape_ok = (tv->dims[1] == channels && tv->dims[0] == kernel_size);
	} else if (tv->ndims == 3u && tv->dims[2] == channels) {
		shape_ok = (tv->dims[0] == 1u && tv->dims[1] == kernel_size) ||
		           (tv->dims[0] == kernel_size && tv->dims[1] == 1u);
	}
	if (!shape_ok || tv->nelements() != expected) {
		set_err(err, "parakeet depthwise conv tensor " + wname +
		                     " dims do not match [C,K,1] or [C,1,K]");
		return -EINVAL;
	}
	int rc = materialize_to_f32(store, *tv, dst.weight, err);
	if (rc != 0)
		return rc;

	rc = load_tensor_f32(store, conv_prefix + ".bias", 1u, channels, dst.bias, true, err);
	if (rc != 0)
		return rc;
	if (dst.bias.empty())
		dst.bias.assign(channels, 0.0f);

	std::vector<float> bn_w, bn_b, bn_mean, bn_var;
	rc = load_tensor_f32(store, bn_prefix + ".weight", 1u, channels, bn_w, false, err);
	if (rc != 0)
		return rc;
	rc = load_tensor_f32(store, bn_prefix + ".bias", 1u, channels, bn_b, false, err);
	if (rc != 0)
		return rc;
	rc = load_tensor_f32(store, bn_prefix + ".running_mean", 1u, channels, bn_mean, false, err);
	if (rc != 0)
		return rc;
	rc = load_tensor_f32(store, bn_prefix + ".running_var", 1u, channels, bn_var, false, err);
	if (rc != 0)
		return rc;

	/* Fold BatchNorm1d inference parameters into depthwise Conv1d weights & bias. */
	for (uint32_t c = 0u; c < channels; ++c) {
		const double denom_sq =
			static_cast<double>(bn_var[c]) + static_cast<double>(bn_eps);
		if (!(denom_sq > 0.0)) {
			set_err(err, "invalid batch_norm running_var in " + bn_prefix);
			return -EINVAL;
		}
		const double scale = static_cast<double>(bn_w[c]) / std::sqrt(denom_sq);
		for (uint32_t k = 0u; k < kernel_size; ++k) {
			const size_t idx = static_cast<size_t>(c) * kernel_size + k;
			dst.weight[idx] =
				static_cast<float>(static_cast<double>(dst.weight[idx]) * scale);
		}
		dst.bias[c] = static_cast<float>(
			(static_cast<double>(dst.bias[c]) - static_cast<double>(bn_mean[c])) *
				scale +
			static_cast<double>(bn_b[c]));
	}
	return 0;
}

/* ---- Exact FP32 CPU ops ---- */

void layernorm_rows(const float *x, uint32_t n_rows, uint32_t d, const ParakeetLayerNormF32 &ln,
                    float eps, float *y)
{
	par_for(n_rows, 16u, [&](size_t b, size_t e) {
		for (size_t r = b; r < e; ++r) {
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
			const double inv_std = 1.0 / std::sqrt(var + static_cast<double>(eps));
			for (uint32_t i = 0u; i < d; ++i) {
				const double norm = (static_cast<double>(xr[i]) - mean) * inv_std;
				yr[i] = static_cast<float>(
					norm * static_cast<double>(ln.weight[i]) +
					static_cast<double>(ln.bias[i]));
			}
		}
	});
}

void linear_rows(const float *x, uint32_t n_rows, const ParakeetLinearF32 &lin, float *y,
                 float residual_scale = 0.0f, const float *residual = nullptr,
                 bool apply_silu = false)
{
	const uint32_t out_d = lin.out_dim;
	const uint32_t in_d = lin.in_dim;
	const float *W = lin.weight.data();
	const float *B = lin.bias.data();
	if (n_rows >= 4u) {
		par_for(n_rows, 4u, [&](size_t b, size_t e) {
			for (size_t r = b; r < e; ++r) {
				const float *xr = x + r * in_d;
				const float *resr = residual ? (residual + r * out_d) : nullptr;
				float *yr = y + r * out_d;
				for (uint32_t o = 0u; o < out_d; ++o) {
					const float *wo = W + static_cast<size_t>(o) * in_d;
					float acc = B[o];
					for (uint32_t i = 0u; i < in_d; ++i)
						acc += xr[i] * wo[i];
					if (apply_silu)
						acc = silu_f32(acc);
					yr[o] = resr ? (resr[o] + residual_scale * acc) : acc;
				}
			}
		});
	} else {
		par_for(out_d, 64u, [&](size_t ob, size_t oe) {
			for (uint32_t r = 0u; r < n_rows; ++r) {
				const float *xr = x + static_cast<size_t>(r) * in_d;
				const float *resr =
					residual ? (residual + static_cast<size_t>(r) * out_d)
						 : nullptr;
				float *yr = y + static_cast<size_t>(r) * out_d;
				for (size_t o = ob; o < oe; ++o) {
					const float *wo = W + o * in_d;
					float acc = B[o];
					for (uint32_t i = 0u; i < in_d; ++i)
						acc += xr[i] * wo[i];
					if (apply_silu)
						acc = silu_f32(acc);
					yr[o] = resr ? (resr[o] + residual_scale * acc) : acc;
				}
			}
		});
	}
}

void conv2d_f32(const float *in, uint32_t in_h, uint32_t in_w, const ParakeetConv2dF32 &c,
                bool apply_relu, std::vector<float> &out, uint32_t &out_h, uint32_t &out_w)
{
	out_h = (in_h + 2u * c.pad - c.kh) / c.stride + 1u;
	out_w = (in_w + 2u * c.pad - c.kw) / c.stride + 1u;
	out.assign(static_cast<size_t>(c.out_ch) * out_h * out_w, 0.0f);

	const uint32_t out_per_group = c.out_ch / c.groups;
	par_for(c.out_ch, 16u, [&](size_t ob, size_t oe) {
		for (size_t o = ob; o < oe; ++o) {
			const uint32_t g = static_cast<uint32_t>(o) / out_per_group;
			const uint32_t ic_base = g * c.in_ch;
			const float bias = c.bias[o];
			const float *wo =
				c.weight.data() + o * static_cast<size_t>(c.in_ch) * c.kh * c.kw;
			float *yo = out.data() + o * static_cast<size_t>(out_h) * out_w;

			for (uint32_t oh = 0u; oh < out_h; ++oh) {
				const int64_t h0 = static_cast<int64_t>(oh * c.stride) - c.pad;
				for (uint32_t ow = 0u; ow < out_w; ++ow) {
					const int64_t w0 =
						static_cast<int64_t>(ow * c.stride) - c.pad;
					float acc = bias;
					for (uint32_t ic = 0u; ic < c.in_ch; ++ic) {
						const float *xin =
							in + static_cast<size_t>(ic_base + ic) *
								     in_h * in_w;
						const float *wic =
							wo + static_cast<size_t>(ic) * c.kh * c.kw;
						for (uint32_t kh_i = 0u; kh_i < c.kh; ++kh_i) {
							const int64_t ih = h0 + kh_i;
							if (ih < 0 ||
							    ih >= static_cast<int64_t>(in_h))
								continue;
							const float *xrow =
								xin +
								static_cast<size_t>(ih) * in_w;
							const float *wrow = wic + kh_i * c.kw;
							for (uint32_t kw_i = 0u; kw_i < c.kw;
							     ++kw_i) {
								const int64_t iw = w0 + kw_i;
								if (iw < 0 ||
								    iw >= static_cast<int64_t>(
										  in_w))
									continue;
								acc += xrow[iw] * wrow[kw_i];
							}
						}
					}
					if (apply_relu && acc < 0.0f)
						acc = 0.0f;
					yo[static_cast<size_t>(oh) * out_w + ow] = acc;
				}
			}
		}
	});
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

void rel_pos_mha_f32(const float *Q, const float *K, const float *V, const float *P,
                     const float *pos_bias_u, const float *pos_bias_v, uint32_t T, uint32_t n_heads,
                     uint32_t head_dim, float *O)
{
	const uint32_t d = n_heads * head_dim;
	const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
	const size_t total_tasks = static_cast<size_t>(T) * n_heads;

	par_for(total_tasks, 8u, [&](size_t tb, size_t te) {
		std::vector<float> q_u(head_dim, 0.0f);
		std::vector<float> q_v(head_dim, 0.0f);
		std::vector<float> scores(T, 0.0f);
		for (size_t task = tb; task < te; ++task) {
			const uint32_t qi = static_cast<uint32_t>(task / n_heads);
			const uint32_t h = static_cast<uint32_t>(task % n_heads);
			const float *qh =
				Q + static_cast<size_t>(qi) * d + static_cast<size_t>(h) * head_dim;
			const float *bu = pos_bias_u + static_cast<size_t>(h) * head_dim;
			const float *bv = pos_bias_v + static_cast<size_t>(h) * head_dim;
			for (uint32_t j = 0u; j < head_dim; ++j) {
				q_u[j] = qh[j] + bu[j];
				q_v[j] = qh[j] + bv[j];
			}

			float max_s = -std::numeric_limits<float>::infinity();
			for (uint32_t ki = 0u; ki < T; ++ki) {
				const float *kh = K + static_cast<size_t>(ki) * d +
				                  static_cast<size_t>(h) * head_dim;
				const uint32_t p_idx = (T - 1u) + ki - qi;
				const float *ph = P + static_cast<size_t>(p_idx) * d +
				                  static_cast<size_t>(h) * head_dim;
				float ac = 0.0f;
				float bd = 0.0f;
				for (uint32_t j = 0u; j < head_dim; ++j) {
					ac += q_u[j] * kh[j];
					bd += q_v[j] * ph[j];
				}
				const float s = (ac + bd) * scale;
				scores[ki] = s;
				if (s > max_s)
					max_s = s;
			}

			double sum = 0.0;
			for (uint32_t ki = 0u; ki < T; ++ki) {
				const float e = std::exp(scores[ki] - max_s);
				scores[ki] = e;
				sum += static_cast<double>(e);
			}
			const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
			float *oh =
				O + static_cast<size_t>(qi) * d + static_cast<size_t>(h) * head_dim;
			std::fill(oh, oh + head_dim, 0.0f);
			for (uint32_t ki = 0u; ki < T; ++ki) {
				const float p = scores[ki] * inv_sum;
				const float *vh = V + static_cast<size_t>(ki) * d +
				                  static_cast<size_t>(h) * head_dim;
				for (uint32_t j = 0u; j < head_dim; ++j)
					oh[j] += p * vh[j];
			}
		}
	});
}

void depthwise_conv1d_bn_silu(const float *glu, uint32_t T, const ParakeetDepthwiseConv1dF32 &dw,
                              float *out)
{
	const uint32_t d = dw.channels;
	const uint32_t K = dw.kernel_size;
	const uint32_t pad = (K - 1u) / 2u;
	par_for(T, 16u, [&](size_t tb, size_t te) {
		for (size_t t = tb; t < te; ++t) {
			float *yo = out + t * d;
			for (uint32_t c = 0u; c < d; ++c) {
				const float *wc = dw.weight.data() + static_cast<size_t>(c) * K;
				float acc = dw.bias[c];
				for (uint32_t k = 0u; k < K; ++k) {
					const int64_t src_t = static_cast<int64_t>(t) + k - pad;
					if (src_t >= 0 && src_t < static_cast<int64_t>(T))
						acc += glu[static_cast<size_t>(src_t) * d + c] *
						       wc[k];
				}
				yo[c] = silu_f32(acc);
			}
		}
	});
}

class CpuParakeetBackend final : public ParakeetBackend
{
public:
	const char *name() const override
	{
		return "cpu";
	}

	size_t memory_bytes() const override
	{
		if (!ready_)
			return 0u;
		size_t n = pos_table_.size() + enc_hidden_.size() + joint_enc_proj_.size() +
		           lstm_h_.size() + lstm_c_.size() + w_.pred_embed.size();
		auto add_lin = [&n](const ParakeetLinearF32 &l) {
			n += l.weight.size() + l.bias.size();
		};
		auto add_c2d = [&n](const ParakeetConv2dF32 &c) {
			n += c.weight.size() + c.bias.size();
		};
		add_c2d(w_.pre_conv0);
		add_c2d(w_.pre_conv2);
		add_c2d(w_.pre_conv3);
		add_c2d(w_.pre_conv5);
		add_c2d(w_.pre_conv6);
		add_lin(w_.pre_out);
		for (const auto &l : w_.enc_layers) {
			n += l.norm_ff1.weight.size() + l.norm_ff1.bias.size() +
			     l.norm_self_att.weight.size() + l.norm_self_att.bias.size() +
			     l.pos_bias_u.size() + l.pos_bias_v.size() + l.norm_conv.weight.size() +
			     l.norm_conv.bias.size() + l.conv_dw.weight.size() +
			     l.conv_dw.bias.size() + l.norm_ff2.weight.size() +
			     l.norm_ff2.bias.size() + l.norm_out.weight.size() +
			     l.norm_out.bias.size();
			add_lin(l.ff1_l1);
			add_lin(l.ff1_l2);
			add_lin(l.q_proj);
			add_lin(l.k_proj);
			add_lin(l.v_proj);
			add_lin(l.pos_proj);
			add_lin(l.out_proj);
			add_lin(l.conv_pw1);
			add_lin(l.conv_pw2);
			add_lin(l.ff2_l1);
			add_lin(l.ff2_l2);
		}
		for (const auto &l : w_.pred_lstm)
			n += l.wx.size() + l.wh.size() + l.bias.size();
		add_lin(w_.joint_enc);
		add_lin(w_.joint_pred);
		add_lin(w_.joint_out);
		return n * sizeof(float);
	}

	void unload() override
	{
		ready_ = false;
		cfg_ = ParakeetConfig{};
		w_ = ParakeetHostWeights{};
		pos_table_.clear();
		enc_frames_ = 0u;
		enc_hidden_.clear();
		joint_enc_proj_.clear();
		lstm_h_.clear();
		lstm_c_.clear();
	}

	int init(const ModelStore &store, const ParakeetConfig &cfg, std::string *err) override
	{
		unload();
		if (!cfg.valid()) {
			set_err(err, "invalid ParakeetConfig");
			return -EINVAL;
		}
		const int rc = parakeet_load_host_weights(store, cfg, w_, err);
		if (rc != 0)
			return rc;
		cfg_ = cfg;
		build_rel_pos_table(cfg_.pos_emb_max_len, cfg_.d_model, pos_table_);
		ready_ = true;
		reset_decoder_state();
		return 0;
	}

	int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	               uint32_t &out_enc_frames, std::string *err) override
	{
		out_enc_frames = 0u;
		if (!ready_) {
			set_err(err, "ParakeetBackend is not initialized");
			return -EINVAL;
		}
		if (!mel || n_mels != cfg_.feat_in || n_frames == 0u) {
			set_err(err, "invalid mel input dimensions for Parakeet encode_mel");
			return -EINVAL;
		}
		const uint32_t T_enc = cfg_.subsampled_frames(n_frames);
		if (T_enc == 0u || T_enc > cfg_.pos_emb_max_len) {
			set_err(err, "subsampled encoder length exceeds pos_emb_max_len");
			return -EINVAL;
		}

		/* Input mel [feat_in, n_frames] -> Conv2d [1, H=n_frames, W=feat_in] (transpose [F, T] -> [T, F]). */
		std::vector<float> img(static_cast<size_t>(n_frames) * n_mels, 0.0f);
		for (uint32_t t = 0u; t < n_frames; ++t) {
			for (uint32_t f = 0u; f < n_mels; ++f) {
				img[static_cast<size_t>(t) * n_mels + f] =
					mel[static_cast<size_t>(f) * n_frames + t];
			}
		}

		std::vector<float> c0, c2, c3, c5, c6;
		uint32_t h1 = 0u, w1 = 0u, h2 = 0u, w2 = 0u, h3 = 0u, w3 = 0u;
		conv2d_f32(img.data(), n_frames, n_mels, w_.pre_conv0, true, c0, h1, w1);
		conv2d_f32(c0.data(), h1, w1, w_.pre_conv2, false, c2, h2, w2);
		conv2d_f32(c2.data(), h2, w2, w_.pre_conv3, true, c3, h2, w2);
		conv2d_f32(c3.data(), h2, w2, w_.pre_conv5, false, c5, h3, w3);
		conv2d_f32(c5.data(), h3, w3, w_.pre_conv6, true, c6, h3, w3);

		const uint32_t C = cfg_.subsampling_conv_channels;
		const uint32_t sub_in_dim = C * w3;
		if (h3 != T_enc || sub_in_dim != w_.pre_out.in_dim) {
			set_err(err, "subsampling geometry mismatch");
			return -EINVAL;
		}

		/* Transpose [C, T_enc, w3] -> [T_enc, C * w3] and project to d_model. */
		std::vector<float> flat(static_cast<size_t>(T_enc) * sub_in_dim, 0.0f);
		for (uint32_t t = 0u; t < T_enc; ++t) {
			float *dst_row = flat.data() + static_cast<size_t>(t) * sub_in_dim;
			for (uint32_t c = 0u; c < C; ++c) {
				const float *src =
					c6.data() + (static_cast<size_t>(c) * T_enc + t) * w3;
				std::copy(src, src + w3, dst_row + static_cast<size_t>(c) * w3);
			}
		}

		const uint32_t d = cfg_.d_model;
		const uint32_t d_ff = cfg_.d_ff();
		const uint32_t H = cfg_.n_heads;
		const uint32_t D = cfg_.head_dim();
		std::vector<float> x(static_cast<size_t>(T_enc) * d, 0.0f);
		linear_rows(flat.data(), T_enc, w_.pre_out, x.data());
		if (cfg_.xscaling) {
			const float xs = std::sqrt(static_cast<float>(d));
			for (float &v : x)
				v *= xs;
		}

		const uint32_t pos_len = 2u * T_enc - 1u;
		const size_t pos_start_row = static_cast<size_t>(cfg_.pos_emb_max_len - T_enc);
		const float *pos_slice = pos_table_.data() + pos_start_row * d;

		std::vector<float> norm_buf(static_cast<size_t>(T_enc) * d, 0.0f);
		std::vector<float> ff_mid(static_cast<size_t>(T_enc) * d_ff, 0.0f);
		std::vector<float> q_buf(static_cast<size_t>(T_enc) * d, 0.0f);
		std::vector<float> k_buf(static_cast<size_t>(T_enc) * d, 0.0f);
		std::vector<float> v_buf(static_cast<size_t>(T_enc) * d, 0.0f);
		std::vector<float> p_buf(static_cast<size_t>(pos_len) * d, 0.0f);
		std::vector<float> attn_buf(static_cast<size_t>(T_enc) * d, 0.0f);
		std::vector<float> pw1_buf(static_cast<size_t>(T_enc) * (2u * d), 0.0f);
		std::vector<float> glu_buf(static_cast<size_t>(T_enc) * d, 0.0f);
		std::vector<float> dw_buf(static_cast<size_t>(T_enc) * d, 0.0f);
		std::vector<float> out_buf(static_cast<size_t>(T_enc) * d, 0.0f);

		for (uint32_t l = 0u; l < cfg_.n_layers; ++l) {
			const auto &lw = w_.enc_layers[l];

			/* 1. FFN1 (Macaron half-step) */
			layernorm_rows(x.data(), T_enc, d, lw.norm_ff1, cfg_.layer_norm_eps,
			               norm_buf.data());
			linear_rows(norm_buf.data(), T_enc, lw.ff1_l1, ff_mid.data(), 0.0f, nullptr,
			            /*apply_silu=*/true);
			linear_rows(ff_mid.data(), T_enc, lw.ff1_l2, x.data(), 0.5f, x.data(),
			            false);

			/* 2. RelPos Multi-Head Self-Attention */
			layernorm_rows(x.data(), T_enc, d, lw.norm_self_att, cfg_.layer_norm_eps,
			               norm_buf.data());
			linear_rows(norm_buf.data(), T_enc, lw.q_proj, q_buf.data());
			linear_rows(norm_buf.data(), T_enc, lw.k_proj, k_buf.data());
			linear_rows(norm_buf.data(), T_enc, lw.v_proj, v_buf.data());
			linear_rows(pos_slice, pos_len, lw.pos_proj, p_buf.data());
			rel_pos_mha_f32(q_buf.data(), k_buf.data(), v_buf.data(), p_buf.data(),
			                lw.pos_bias_u.data(), lw.pos_bias_v.data(), T_enc, H, D,
			                attn_buf.data());
			linear_rows(attn_buf.data(), T_enc, lw.out_proj, x.data(), 1.0f, x.data(),
			            false);

			/* 3. Convolution Module (LayerNorm -> PW1 -> GLU -> DW+BN -> SiLU -> PW2) */
			layernorm_rows(x.data(), T_enc, d, lw.norm_conv, cfg_.layer_norm_eps,
			               norm_buf.data());
			linear_rows(norm_buf.data(), T_enc, lw.conv_pw1, pw1_buf.data());
			par_for(T_enc, 16u, [&](size_t tb, size_t te) {
				for (size_t t = tb; t < te; ++t) {
					const float *a = pw1_buf.data() + t * (2u * d);
					const float *b = a + d;
					float *g = glu_buf.data() + t * d;
					for (uint32_t c = 0u; c < d; ++c)
						g[c] = a[c] * sigmoid_f32(b[c]);
				}
			});
			depthwise_conv1d_bn_silu(glu_buf.data(), T_enc, lw.conv_dw, dw_buf.data());
			linear_rows(dw_buf.data(), T_enc, lw.conv_pw2, x.data(), 1.0f, x.data(),
			            false);

			/* 4. FFN2 (Macaron half-step) */
			layernorm_rows(x.data(), T_enc, d, lw.norm_ff2, cfg_.layer_norm_eps,
			               norm_buf.data());
			linear_rows(norm_buf.data(), T_enc, lw.ff2_l1, ff_mid.data(), 0.0f, nullptr,
			            /*apply_silu=*/true);
			linear_rows(ff_mid.data(), T_enc, lw.ff2_l2, x.data(), 0.5f, x.data(),
			            false);

			/* 5. Layer norm_out */
			layernorm_rows(x.data(), T_enc, d, lw.norm_out, cfg_.layer_norm_eps,
			               out_buf.data());
			x.swap(out_buf);
		}

		enc_frames_ = T_enc;
		enc_hidden_ = std::move(x);
		joint_enc_proj_.assign(static_cast<size_t>(T_enc) * cfg_.joint_hidden, 0.0f);
		linear_rows(enc_hidden_.data(), T_enc, w_.joint_enc, joint_enc_proj_.data());
		out_enc_frames = T_enc;
		return 0;
	}

	void reset_decoder_state() override
	{
		if (!ready_)
			return;
		const uint32_t L = cfg_.pred_rnn_layers;
		const uint32_t H = cfg_.pred_hidden;
		lstm_h_.assign(static_cast<size_t>(L) * H, 0.0f);
		lstm_c_.assign(static_cast<size_t>(L) * H, 0.0f);
	}

	int predict_step(int32_t token_id, std::vector<float> &out_pred, std::string *err) override
	{
		out_pred.clear();
		if (!ready_) {
			set_err(err, "ParakeetBackend is not initialized");
			return -EINVAL;
		}
		const uint32_t H = cfg_.pred_hidden;
		const uint32_t L = cfg_.pred_rnn_layers;
		if (L == 0u || H == 0u || w_.pred_lstm.size() != L) {
			set_err(err, "ParakeetBackend is not initialized");
			return -EINVAL;
		}
		if (token_id > static_cast<int32_t>(cfg_.vocab_size)) {
			set_err(err, "token_id out of range in predict_step");
			return -EINVAL;
		}
		if (lstm_h_.size() != static_cast<size_t>(L) * H)
			reset_decoder_state();

		std::vector<float> cur_in(H, 0.0f);
		if (token_id >= 0 && !(token_id == cfg_.blank_id && cfg_.blank_as_pad)) {
			const float *emb = w_.pred_embed.data() + static_cast<size_t>(token_id) * H;
			std::copy(emb, emb + H, cur_in.begin());
		}

		std::vector<float> gates(4u * H, 0.0f);
		for (uint32_t l = 0u; l < L; ++l) {
			const auto &lw = w_.pred_lstm[l];
			float *h_ptr = lstm_h_.data() + static_cast<size_t>(l) * H;
			float *c_ptr = lstm_c_.data() + static_cast<size_t>(l) * H;
			const float *wx = lw.wx.data();
			const float *wh = lw.wh.data();
			const float *b = lw.bias.data();

			for (uint32_t g = 0u; g < 4u * H; ++g) {
				const float *wxr = wx + static_cast<size_t>(g) * H;
				const float *whr = wh + static_cast<size_t>(g) * H;
				float acc = b[g];
				for (uint32_t i = 0u; i < H; ++i)
					acc += cur_in[i] * wxr[i] + h_ptr[i] * whr[i];
				gates[g] = acc;
			}

			for (uint32_t j = 0u; j < H; ++j) {
				const float ig = sigmoid_f32(gates[j]);
				const float fg = sigmoid_f32(gates[H + j]);
				const float gg = std::tanh(gates[2u * H + j]);
				const float og = sigmoid_f32(gates[3u * H + j]);
				const float c_new = fg * c_ptr[j] + ig * gg;
				const float h_new = og * std::tanh(c_new);
				c_ptr[j] = c_new;
				h_ptr[j] = h_new;
				cur_in[j] = h_new;
			}
		}

		out_pred = std::move(cur_in);
		return 0;
	}

	int joint_step(uint32_t frame_idx, const float *pred, uint32_t pred_dim,
	               std::vector<float> &out_logits, std::string *err) override
	{
		out_logits.clear();
		if (!ready_) {
			set_err(err, "ParakeetBackend is not initialized");
			return -EINVAL;
		}
		if (frame_idx >= enc_frames_ || !pred || pred_dim != cfg_.pred_hidden) {
			set_err(err, "invalid frame_idx or pred vector in joint_step");
			return -EINVAL;
		}
		const uint32_t jh = cfg_.joint_hidden;
		const float *enc_j = joint_enc_proj_.data() + static_cast<size_t>(frame_idx) * jh;

		std::vector<float> h(jh, 0.0f);
		for (uint32_t o = 0u; o < jh; ++o) {
			const float *wp =
				w_.joint_pred.weight.data() + static_cast<size_t>(o) * pred_dim;
			float acc = w_.joint_pred.bias[o];
			for (uint32_t i = 0u; i < pred_dim; ++i)
				acc += pred[i] * wp[i];
			const float sum = enc_j[o] + acc;
			h[o] = (sum > 0.0f) ? sum : 0.0f; /* ReLU */
		}

		const uint32_t out_d = w_.joint_out.out_dim;
		out_logits.resize(out_d);
		linear_rows(h.data(), 1u, w_.joint_out, out_logits.data());
		return 0;
	}

	int debug_copy_encoder_hidden(std::vector<float> &out, std::string *err) const override
	{
		if (enc_hidden_.empty()) {
			set_err(err, "no encoded hidden state available");
			return -EINVAL;
		}
		out = enc_hidden_;
		return 0;
	}

private:
	bool ready_ = false;
	ParakeetConfig cfg_{};
	ParakeetHostWeights w_;
	std::vector<float> pos_table_;
	uint32_t enc_frames_ = 0u;
	std::vector<float> enc_hidden_;
	std::vector<float> joint_enc_proj_;
	std::vector<float> lstm_h_;
	std::vector<float> lstm_c_;
};

} /* namespace */

int parakeet_load_host_weights(const ModelStore &store, const ParakeetConfig &cfg,
                               ParakeetHostWeights &out, std::string *err)
{
	if (!cfg.valid()) {
		set_err(err, "invalid ParakeetConfig");
		return -EINVAL;
	}
	out = ParakeetHostWeights{};

	const uint32_t C = cfg.subsampling_conv_channels;
	int rc = load_conv2d_f32(store, "encoder.pre_encode.conv.0", C, 1u, 3u, 3u, 1u, 2u, 1u,
	                         out.pre_conv0, err);
	if (rc != 0)
		return rc;
	rc = load_conv2d_f32(store, "encoder.pre_encode.conv.2", C, 1u, 3u, 3u, C, 2u, 1u,
	                     out.pre_conv2, err);
	if (rc != 0)
		return rc;
	rc = load_conv2d_f32(store, "encoder.pre_encode.conv.3", C, C, 1u, 1u, 1u, 1u, 0u,
	                     out.pre_conv3, err);
	if (rc != 0)
		return rc;
	rc = load_conv2d_f32(store, "encoder.pre_encode.conv.5", C, 1u, 3u, 3u, C, 2u, 1u,
	                     out.pre_conv5, err);
	if (rc != 0)
		return rc;
	rc = load_conv2d_f32(store, "encoder.pre_encode.conv.6", C, C, 1u, 1u, 1u, 1u, 0u,
	                     out.pre_conv6, err);
	if (rc != 0)
		return rc;
	rc = load_linear_f32(store, "encoder.pre_encode.out", cfg.d_model,
	                     cfg.pre_encode_out_in_dim(), false, out.pre_out, err);
	if (rc != 0)
		return rc;

	const uint32_t d = cfg.d_model;
	const uint32_t d_ff = cfg.d_ff();
	const bool bias_opt = !cfg.use_bias;
	out.enc_layers.resize(cfg.n_layers);
	for (uint32_t l = 0u; l < cfg.n_layers; ++l) {
		const std::string p = "encoder.layers." + std::to_string(l) + ".";
		auto &lw = out.enc_layers[l];

		rc = load_ln_f32(store, p + "norm_feed_forward1", d, lw.norm_ff1, err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "feed_forward1.linear1", d_ff, d, bias_opt,
		                     lw.ff1_l1, err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "feed_forward1.linear2", d, d_ff, bias_opt,
		                     lw.ff1_l2, err);
		if (rc != 0)
			return rc;

		rc = load_ln_f32(store, p + "norm_self_att", d, lw.norm_self_att, err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "self_attn.linear_q", d, d, bias_opt, lw.q_proj,
		                     err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "self_attn.linear_k", d, d, bias_opt, lw.k_proj,
		                     err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "self_attn.linear_v", d, d, bias_opt, lw.v_proj,
		                     err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "self_attn.linear_pos", d, d,
		                     /*bias_optional=*/true, lw.pos_proj, err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "self_attn.linear_out", d, d, bias_opt, lw.out_proj,
		                     err);
		if (rc != 0)
			return rc;
		rc = load_tensor_f32(store, p + "self_attn.pos_bias_u", cfg.n_heads, cfg.head_dim(),
		                     lw.pos_bias_u, false, err);
		if (rc != 0)
			return rc;
		rc = load_tensor_f32(store, p + "self_attn.pos_bias_v", cfg.n_heads, cfg.head_dim(),
		                     lw.pos_bias_v, false, err);
		if (rc != 0)
			return rc;

		rc = load_ln_f32(store, p + "norm_conv", d, lw.norm_conv, err);
		if (rc != 0)
			return rc;
		rc = load_pointwise_conv1d_f32(store, p + "conv.pointwise_conv1", 2u * d, d,
		                               bias_opt, lw.conv_pw1, err);
		if (rc != 0)
			return rc;
		rc = load_depthwise_conv_bn_f32(store, p + "conv.depthwise_conv",
		                                p + "conv.batch_norm", d, cfg.conv_kernel_size,
		                                cfg.batch_norm_eps, lw.conv_dw, err);
		if (rc != 0)
			return rc;
		rc = load_pointwise_conv1d_f32(store, p + "conv.pointwise_conv2", d, d, bias_opt,
		                               lw.conv_pw2, err);
		if (rc != 0)
			return rc;

		rc = load_ln_f32(store, p + "norm_feed_forward2", d, lw.norm_ff2, err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "feed_forward2.linear1", d_ff, d, bias_opt,
		                     lw.ff2_l1, err);
		if (rc != 0)
			return rc;
		rc = load_linear_f32(store, p + "feed_forward2.linear2", d, d_ff, bias_opt,
		                     lw.ff2_l2, err);
		if (rc != 0)
			return rc;

		rc = load_ln_f32(store, p + "norm_out", d, lw.norm_out, err);
		if (rc != 0)
			return rc;
	}

	/* Prediction network embedding & 2-layer LSTM */
	const TensorView *emb_tv = store.find_tensor("decoder.prediction.embed.weight");
	if (!emb_tv) {
		set_err(err, "missing parakeet tensor: decoder.prediction.embed.weight");
		return -ENOENT;
	}
	if (emb_tv->dims[0] != cfg.pred_hidden ||
	    (emb_tv->dims[1] != cfg.vocab_size + 1u &&
	     !(cfg.blank_as_pad && emb_tv->dims[1] == cfg.vocab_size))) {
		set_err(err, "decoder.prediction.embed.weight has unexpected shape");
		return -EINVAL;
	}
	rc = materialize_to_f32(store, *emb_tv, out.pred_embed, err);
	if (rc != 0)
		return rc;
	if (emb_tv->dims[1] == cfg.vocab_size)
		out.pred_embed.resize(static_cast<size_t>(cfg.vocab_size + 1u) * cfg.pred_hidden,
		                      0.0f);

	const uint32_t ph = cfg.pred_hidden;
	out.pred_lstm.resize(cfg.pred_rnn_layers);
	for (uint32_t l = 0u; l < cfg.pred_rnn_layers; ++l) {
		auto &lw = out.pred_lstm[l];
		lw.hidden_size = ph;
		const std::string mlx_pfx =
			"decoder.prediction.dec_rnn.lstm." + std::to_string(l) + ".";
		if (store.find_tensor(mlx_pfx + "Wx") != nullptr) {
			rc = load_tensor_f32(store, mlx_pfx + "Wx", 4u * ph, ph, lw.wx, false, err);
			if (rc != 0)
				return rc;
			rc = load_tensor_f32(store, mlx_pfx + "Wh", 4u * ph, ph, lw.wh, false, err);
			if (rc != 0)
				return rc;
			rc = load_tensor_f32(store, mlx_pfx + "bias", 1u, 4u * ph, lw.bias, true,
			                     err);
			if (rc != 0)
				return rc;
			if (lw.bias.empty())
				lw.bias.assign(4u * ph, 0.0f);
		} else {
			const std::string pt_pfx = "decoder.prediction.dec_rnn.lstm.";
			const std::string ls = std::to_string(l);
			rc = load_tensor_f32(store, pt_pfx + "weight_ih_l" + ls, 4u * ph, ph, lw.wx,
			                     false, err);
			if (rc != 0)
				return rc;
			rc = load_tensor_f32(store, pt_pfx + "weight_hh_l" + ls, 4u * ph, ph, lw.wh,
			                     false, err);
			if (rc != 0)
				return rc;
			std::vector<float> bih, bhh;
			rc = load_tensor_f32(store, pt_pfx + "bias_ih_l" + ls, 1u, 4u * ph, bih,
			                     true, err);
			if (rc != 0)
				return rc;
			rc = load_tensor_f32(store, pt_pfx + "bias_hh_l" + ls, 1u, 4u * ph, bhh,
			                     true, err);
			if (rc != 0)
				return rc;
			lw.bias.assign(4u * ph, 0.0f);
			for (size_t i = 0u; i < bih.size(); ++i)
				lw.bias[i] += bih[i];
			for (size_t i = 0u; i < bhh.size(); ++i)
				lw.bias[i] += bhh[i];
		}
	}

	/* Joint network */
	rc = load_linear_f32(store, "joint.enc", cfg.joint_hidden, cfg.d_model, true, out.joint_enc,
	                     err);
	if (rc != 0)
		return rc;
	rc = load_linear_f32(store, "joint.pred", cfg.joint_hidden, cfg.pred_hidden, true,
	                     out.joint_pred, err);
	if (rc != 0)
		return rc;
	rc = load_linear_f32(store, "joint.joint_net.2", cfg.joint_out_dim(), cfg.joint_hidden,
	                     true, out.joint_out, err);
	if (rc != 0)
		return rc;

	return 0;
}

std::unique_ptr<ParakeetBackend> create_cpu_parakeet_backend()
{
	return std::make_unique<CpuParakeetBackend>();
}

} /* namespace cinder */
