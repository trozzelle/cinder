/*
 * Cinder: engine/audio_vlm_cpu.cpp
 *
 * Shared ADR 0002 Audio-in-VLM host weight loader (`audio_vlm.*` via
 * ModelStore::materialize_bundle() + dequant_weight_row()) and exact FP32 CPU
 * reference oracle (`CpuAudioVlmBackend`) for:
 *   - Google Gemma 4 USM AudioConformer (E2B / E4B)
 *   - Qwen2.5-Omni Audio Tower
 */
#include "audio_vlm_backend.h"

#include "audio_mel.h"
#include "quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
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

uint32_t avlm_cpu_threads()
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
		std::min<size_t>(avlm_cpu_threads(), n / std::max<size_t>(min_per_thread, 1u));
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

inline float silu_f32(float x)
{
	return x / (1.0f + std::expf(-x));
}

inline float sigmoid_f32(float x)
{
	return 1.0f / (1.0f + std::expf(-x));
}

inline float softplus_f32(float x)
{
	return x > 20.0f ? x : std::log1pf(std::expf(x));
}

inline float gelu_exact_f32(float x)
{
	constexpr float kInvSqrt2 = 0.70710678118654752440f;
	return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

/* ---- ADR 0002 ModelStore materialization helpers ---- */

int materialize_rows(const ModelStore &store, const TensorView &tv, uint64_t rows, uint64_t cols,
                     std::vector<float> &dst, std::string *err)
{
	uint64_t total = 0u;
	if (rows == 0u || cols == 0u || __builtin_mul_overflow(rows, cols, &total) ||
	    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
		set_err(err, "audio_vlm tensor " + tv.name + " element count overflow");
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
			set_err(err, "audio_vlm tensor " + tv.name + " contains non-finite values");
			dst.clear();
			return -EINVAL;
		}
	}
	return 0;
}

int load_scalar_opt(const ModelStore &store, const std::string &name, bool &present, float &val,
                    std::string *err)
{
	present = false;
	const TensorView *tv = store.find_tensor(name);
	if (!tv)
		return 0;
	if (tv->ndims > 1u || (tv->ndims == 1u && tv->dims[0] != 1u)) {
		set_err(err, "audio_vlm scalar tensor " + name + " has unexpected shape");
		return -EINVAL;
	}
	std::vector<float> tmp;
	int rc = materialize_rows(store, *tv, 1u, 1u, tmp, err);
	if (rc != 0)
		return rc;
	val = tmp[0];
	present = true;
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
		set_err(err, "missing audio_vlm tensor: " + name);
		return -ENOENT;
	}
	if (tv->ndims != 1u || tv->dims[0] != expected_len) {
		set_err(err, "audio_vlm 1D tensor " + name + " has unexpected shape");
		return -EINVAL;
	}
	return materialize_rows(store, *tv, 1u, expected_len, dst, err);
}

int load_clipped_linear(const ModelStore &store, const std::string &prefix, uint32_t out_dim,
                        uint32_t in_dim, bool allow_clipped_sub, bool bias_optional,
                        AudioVlmClippedLinear &dst, std::string *err)
{
	dst = AudioVlmClippedLinear();
	dst.out_dim = out_dim;
	dst.in_dim = in_dim;

	std::string wname = prefix + ".weight";
	const TensorView *tv = store.find_tensor(wname);
	if (!tv && allow_clipped_sub) {
		wname = prefix + ".linear.weight";
		tv = store.find_tensor(wname);
	}
	if (!tv) {
		set_err(err, "missing audio_vlm linear tensor: " + prefix + ".weight");
		return -ENOENT;
	}
	if (tv->ndims != 2u || tv->dims[1] != out_dim || tv->dims[0] != in_dim) {
		set_err(err, "audio_vlm linear tensor " + wname + " has unexpected shape");
		return -EINVAL;
	}
	int rc = materialize_rows(store, *tv, out_dim, in_dim, dst.weight, err);
	if (rc != 0)
		return rc;

	std::string bname = prefix + ".bias";
	if (!store.find_tensor(bname) && allow_clipped_sub)
		bname = prefix + ".linear.bias";
	rc = load_1d(store, bname, out_dim, bias_optional, dst.bias, err);
	if (rc != 0)
		return rc;

	if (allow_clipped_sub) {
		bool p_imin = false, p_imax = false, p_omin = false, p_omax = false;
		if ((rc = load_scalar_opt(store, prefix + ".input_min", p_imin, dst.input_min,
		                          err)) != 0 ||
		    (rc = load_scalar_opt(store, prefix + ".input_max", p_imax, dst.input_max,
		                          err)) != 0 ||
		    (rc = load_scalar_opt(store, prefix + ".output_min", p_omin, dst.output_min,
		                          err)) != 0 ||
		    (rc = load_scalar_opt(store, prefix + ".output_max", p_omax, dst.output_max,
		                          err)) != 0) {
			return rc;
		}
		dst.has_clip = p_imin || p_imax || p_omin || p_omax;
	}
	return 0;
}

int load_conv2d(const ModelStore &store, const std::string &prefix, uint32_t out_ch, uint32_t in_ch,
                uint32_t kh, uint32_t kw, uint32_t stride, uint32_t pad, AudioVlmConv2dF32 &dst,
                std::string *err)
{
	dst = AudioVlmConv2dF32();
	dst.out_ch = out_ch;
	dst.in_ch = in_ch;
	dst.kh = kh;
	dst.kw = kw;
	dst.stride = stride;
	dst.pad = pad;

	const std::string wname = prefix + ".weight";
	const TensorView *tv = store.find_tensor(wname);
	if (!tv) {
		set_err(err, "missing audio_vlm conv2d tensor: " + wname);
		return -ENOENT;
	}
	if (tv->ndims != 4u || tv->dims[3] != out_ch) {
		set_err(err, "audio_vlm conv2d tensor " + wname + " has unexpected rank/out_ch");
		return -EINVAL;
	}
	/* GGML dims reverse HF shape:
	 *   HF [O, I, KH, KW] -> dims = [KW, KH, I, O]
	 *   MLX [O, KH, KW, I] -> dims = [I, KW, KH, O]
	 */
	const bool is_oihw = (tv->dims[2] == in_ch && tv->dims[1] == kh && tv->dims[0] == kw);
	const bool is_ohwi = (tv->dims[2] == kh && tv->dims[1] == kw && tv->dims[0] == in_ch);
	if (!is_oihw && !is_ohwi) {
		set_err(err, "audio_vlm conv2d tensor " + wname + " has unexpected shape");
		return -EINVAL;
	}
	if (is_oihw) {
		const uint64_t rows = static_cast<uint64_t>(out_ch) * in_ch * kh;
		int rc = materialize_rows(store, *tv, rows, kw, dst.weight, err);
		if (rc != 0)
			return rc;
	} else {
		std::vector<float> tmp;
		const uint64_t rows = static_cast<uint64_t>(out_ch) * kh * kw;
		int rc = materialize_rows(store, *tv, rows, in_ch, tmp, err);
		if (rc != 0)
			return rc;
		dst.weight.resize(static_cast<size_t>(out_ch) * in_ch * kh * kw);
		for (uint32_t o = 0u; o < out_ch; ++o) {
			for (uint32_t i = 0u; i < in_ch; ++i) {
				for (uint32_t h = 0u; h < kh; ++h) {
					for (uint32_t w = 0u; w < kw; ++w) {
						dst.weight[((static_cast<size_t>(o) * in_ch + i) *
						                    kh +
						            h) * kw +
						           w] = tmp[((static_cast<size_t>(o) * kh +
						                      h) * kw +
						                     w) * in_ch +
						                    i];
					}
				}
			}
		}
	}
	return load_1d(store, prefix + ".bias", out_ch, true, dst.bias, err);
}

int load_dw_conv1d(const ModelStore &store, const std::string &name, uint32_t channels, uint32_t k,
                   std::vector<float> &dst, std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		set_err(err, "missing audio_vlm depthwise conv1d tensor: " + name);
		return -ENOENT;
	}
	if (tv->ndims == 3u && tv->dims[2] == channels) {
		/* Both [C, 1, K] (dims [K,1,C]) and [C, K, 1] (dims [1,K,C]) have identical
		 * contiguous [C, K] memory layout! */
		if ((tv->dims[1] == 1u && tv->dims[0] == k) ||
		    (tv->dims[1] == k && tv->dims[0] == 1u)) {
			const uint64_t rows = tv->dims[2] * tv->dims[1];
			return materialize_rows(store, *tv, rows, tv->dims[0], dst, err);
		}
	} else if (tv->ndims == 4u && tv->dims[3] == channels) {
		/* Also accept 4D depthwise exports [C, 1, K, 1] or [C, K, 1, 1] */
		if ((tv->dims[2] == 1u && tv->dims[1] == k && tv->dims[0] == 1u) ||
		    (tv->dims[2] == k && tv->dims[1] == 1u && tv->dims[0] == 1u) ||
		    (tv->dims[2] == 1u && tv->dims[1] == 1u && tv->dims[0] == k)) {
			const uint64_t rows = static_cast<uint64_t>(channels);
			return materialize_rows(store, *tv, rows, k, dst, err);
		}
	}
	set_err(err, "audio_vlm depthwise conv1d tensor " + name + " has unexpected shape");
	return -EINVAL;
}

int load_conv1d_oik(const ModelStore &store, const std::string &prefix, uint32_t out_c,
                    uint32_t in_c, uint32_t k, std::vector<float> &w_dst, std::vector<float> &b_dst,
                    std::string *err)
{
	w_dst.clear();
	b_dst.clear();
	const std::string wname = prefix + ".weight";
	const TensorView *tv = store.find_tensor(wname);
	if (!tv || tv->ndims != 3u || tv->dims[2] != out_c) {
		set_err(err, "missing or invalid audio_vlm conv1d tensor: " + wname);
		return tv ? -EINVAL : -ENOENT;
	}
	const bool is_oik = (tv->dims[1] == in_c && tv->dims[0] == k);
	const bool is_oki = (tv->dims[1] == k && tv->dims[0] == in_c);
	if (!is_oik && !is_oki) {
		set_err(err, "audio_vlm conv1d tensor " + wname + " has unexpected shape");
		return -EINVAL;
	}
	if (is_oik) {
		int rc = materialize_rows(store, *tv, static_cast<uint64_t>(out_c) * in_c, k, w_dst,
		                          err);
		if (rc != 0)
			return rc;
	} else {
		std::vector<float> tmp;
		int rc = materialize_rows(store, *tv, static_cast<uint64_t>(out_c) * k, in_c, tmp,
		                          err);
		if (rc != 0)
			return rc;
		w_dst.resize(static_cast<size_t>(out_c) * in_c * k);
		for (uint32_t o = 0u; o < out_c; ++o) {
			for (uint32_t i = 0u; i < in_c; ++i) {
				for (uint32_t j = 0u; j < k; ++j) {
					w_dst[(static_cast<size_t>(o) * in_c + i) * k + j] =
						tmp[(static_cast<size_t>(o) * k + j) * in_c + i];
				}
			}
		}
	}
	return load_1d(store, prefix + ".bias", out_c, true, b_dst, err);
}

/* ---- Pure FP32 Math Primitives ---- */

void rmsnorm_rows(const float *x, uint32_t n_rows, uint32_t d, const std::vector<float> &w,
                  float eps, float *y)
{
	const float *wp = w.data();
	par_for(n_rows, 16u, [&](size_t rb, size_t re) {
		for (size_t r = rb; r < re; ++r) {
			const float *xr = x + r * d;
			float *yr = y + r * d;
			double ss = 0.0;
			for (uint32_t i = 0u; i < d; ++i) {
				const double v = static_cast<double>(xr[i]);
				ss += v * v;
			}
			const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) +
			                                   static_cast<double>(eps));
			for (uint32_t i = 0u; i < d; ++i)
				yr[i] = static_cast<float>(static_cast<double>(xr[i]) * inv *
				                           static_cast<double>(wp[i]));
		}
	});
}

void layernorm_rows(const float *x, uint32_t n_rows, uint32_t d, const std::vector<float> &w,
                    const std::vector<float> &b, float eps, float *y)
{
	const float *wp = w.data();
	const float *bp = b.empty() ? nullptr : b.data();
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
				const double norm = (static_cast<double>(xr[i]) - mean) * inv;
				yr[i] = static_cast<float>(norm * static_cast<double>(wp[i]) +
				                           (bp ? static_cast<double>(bp[i]) : 0.0));
			}
		}
	});
}

void clipped_linear_rows(const float *x, uint32_t n_rows, const AudioVlmClippedLinear &lin,
                         float *y)
{
	const uint32_t out_d = lin.out_dim;
	const uint32_t in_d = lin.in_dim;
	const float *W = lin.weight.data();
	const float *B = lin.bias.empty() ? nullptr : lin.bias.data();
	const bool clip = lin.has_clip;
	const float imin = lin.input_min;
	const float imax = lin.input_max;
	const float omin = lin.output_min;
	const float omax = lin.output_max;

	par_for(n_rows, 4u, [&](size_t rb, size_t re) {
		std::vector<float> x_buf;
		if (clip)
			x_buf.resize(in_d);
		for (size_t r = rb; r < re; ++r) {
			const float *xr = x + r * in_d;
			if (clip) {
				for (uint32_t i = 0u; i < in_d; ++i)
					x_buf[i] = std::clamp(xr[i], imin, imax);
				xr = x_buf.data();
			}
			float *yr = y + r * out_d;
			for (uint32_t o = 0u; o < out_d; ++o) {
				const float *wo = W + static_cast<size_t>(o) * in_d;
				float acc = B ? B[o] : 0.0f;
				for (uint32_t i = 0u; i < in_d; ++i)
					acc += xr[i] * wo[i];
				if (clip)
					acc = std::clamp(acc, omin, omax);
				yr[o] = acc;
			}
		}
	});
}

/* Conv2d on [C_in, H_in, W_in] -> [C_out, H_out, W_out] with per-channel RMSNorm + ReLU. */
void conv2d_rmsnorm_relu(const float *in_chw, uint32_t H_in, uint32_t W_in,
                         const AudioVlmConv2dF32 &c, const std::vector<float> &norm_w, float eps,
                         std::vector<float> &out_chw, uint32_t &H_out, uint32_t &W_out)
{
	H_out = (H_in + 2u * c.pad - c.kh) / c.stride + 1u;
	W_out = (W_in + 2u * c.pad - c.kw) / c.stride + 1u;
	out_chw.assign(static_cast<size_t>(c.out_ch) * H_out * W_out, 0.0f);
	const float *W = c.weight.data();
	const float *B = c.bias.empty() ? nullptr : c.bias.data();

	par_for(H_out, 4u, [&](size_t hb, size_t he) {
		for (size_t oh = hb; oh < he; ++oh) {
			for (uint32_t ow = 0u; ow < W_out; ++ow) {
				for (uint32_t o = 0u; o < c.out_ch; ++o) {
					float acc = B ? B[o] : 0.0f;
					for (uint32_t ic = 0u; ic < c.in_ch; ++ic) {
						const float *xin =
							in_chw +
							static_cast<size_t>(ic) * H_in * W_in;
						const float *wk =
							W +
							(static_cast<size_t>(o) * c.in_ch + ic) *
								c.kh * c.kw;
						for (uint32_t kh = 0u; kh < c.kh; ++kh) {
							const int64_t ih =
								static_cast<int64_t>(oh) *
									c.stride +
								static_cast<int64_t>(kh) -
								static_cast<int64_t>(c.pad);
							if (ih < 0 ||
							    ih >= static_cast<int64_t>(H_in))
								continue;
							for (uint32_t kw = 0u; kw < c.kw; ++kw) {
								const int64_t iw =
									static_cast<int64_t>(ow) *
										c.stride +
									static_cast<int64_t>(kw) -
									static_cast<int64_t>(c.pad);
								if (iw < 0 ||
								    iw >= static_cast<int64_t>(
										  W_in))
									continue;
								acc += xin[static_cast<size_t>(ih) *
								                   W_in +
								           static_cast<size_t>(
										   iw)] *
								       wk[static_cast<size_t>(kh) *
								                  c.kw +
								          kw];
							}
						}
					}
					out_chw[(static_cast<size_t>(o) * H_out + oh) * W_out +
					        ow] = acc;
				}
				/* Per-(t, f) RMSNorm over channels + ReLU */
				double ss = 0.0;
				for (uint32_t o = 0u; o < c.out_ch; ++o) {
					const double v = static_cast<double>(
						out_chw[(static_cast<size_t>(o) * H_out + oh) *
					                        W_out +
					                ow]);
					ss += v * v;
				}
				const double inv =
					1.0 / std::sqrt(ss / static_cast<double>(c.out_ch) +
				                        static_cast<double>(eps));
				for (uint32_t o = 0u; o < c.out_ch; ++o) {
					float &dst = out_chw[(static_cast<size_t>(o) * H_out + oh) *
					                             W_out +
					                     ow];
					float nv =
						static_cast<float>(static_cast<double>(dst) * inv *
					                           static_cast<double>(norm_w[o]));
					dst = nv > 0.0f ? nv : 0.0f;
				}
			}
		}
	});
}

void build_sinusoidal_pos(int32_t min_rel, int32_t max_rel, uint32_t d_model,
                          std::vector<float> &out)
{
	const uint32_t n_pos = static_cast<uint32_t>(max_rel - min_rel + 1);
	out.assign(static_cast<size_t>(n_pos) * d_model, 0.0f);
	const uint32_t half = d_model / 2u;
	const double log_timescale =
		std::log(10000.0) / static_cast<double>(std::max(half, 1u) - 1u);
	for (uint32_t idx = 0u; idx < n_pos; ++idx) {
		const double pos = static_cast<double>(min_rel + static_cast<int32_t>(idx));
		float *row = out.data() + static_cast<size_t>(idx) * d_model;
		for (uint32_t i = 0u; i < half; ++i) {
			const double inv_t =
				(half > 1u) ? std::exp(-static_cast<double>(i) * log_timescale)
					    : 1.0;
			const double ang = pos * inv_t;
			row[i] = static_cast<float>(std::sin(ang));
			row[half + i] = static_cast<float>(std::cos(ang));
		}
	}
}

class CpuAudioVlmBackend final : public AudioVlmBackend
{
public:
	const char *device_name() const override
	{
		return "cpu";
	}

	size_t memory_bytes() const override
	{
		return mem_bytes_;
	}

	int init(const ModelStore &store, const AudioVlmConfig &cfg,
	         std::string *err = nullptr) override
	{
		unload();
		int rc = audio_vlm_load_host_weights(store, cfg, w_, err);
		if (rc != 0)
			return rc;
		cfg_ = cfg;
		mem_bytes_ = estimate_bytes();
		ready_ = true;
		return 0;
	}

	void unload() override
	{
		w_ = AudioVlmHostWeights();
		ready_ = false;
		mem_bytes_ = 0u;
	}

	int encode(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	           std::string *err = nullptr) override
	{
		out = AudioVlmOutput();
		if (!ready_) {
			set_err(err, "CpuAudioVlmBackend is not initialized");
			return -EINVAL;
		}
		if (!pcm_16k || n_samples == 0u) {
			set_err(err, "empty PCM buffer for AudioVlmBackend::encode");
			return -EINVAL;
		}
		for (size_t i = 0u; i < n_samples; ++i) {
			if (!std::isfinite(pcm_16k[i])) {
				set_err(err, "non-finite PCM sample in AudioVlmBackend::encode");
				return -EINVAL;
			}
		}
		if (cfg_.arch == AudioVlmArch::Gemma4Conformer)
			return encode_gemma4(pcm_16k, n_samples, out, err);
		if (cfg_.arch == AudioVlmArch::Qwen25Omni)
			return encode_qwen25_omni(pcm_16k, n_samples, out, err);
		set_err(err, "unsupported AudioVlmArch");
		return -ENOTSUP;
	}

private:
	size_t estimate_bytes() const
	{
		size_t n = w_.sub_conv0.weight.size() + w_.sub_conv1.weight.size() +
		           w_.sub_in_proj.weight.size() + w_.gemma4_out_proj.weight.size() +
		           w_.gemma4_embed_proj.weight.size() + w_.omni_conv1_w.size() +
		           w_.omni_conv2_w.size() + w_.omni_proj1.weight.size() +
		           w_.omni_proj2.weight.size();
		for (const auto &l : w_.gemma4_layers) {
			n += l.ff1_l1.weight.size() + l.ff1_l2.weight.size() +
			     l.q_proj.weight.size() + l.k_proj.weight.size() +
			     l.v_proj.weight.size() + l.post_proj.weight.size() +
			     l.rel_k_proj.weight.size() + l.lconv_start.weight.size() +
			     l.lconv_dw_w.size() + l.lconv_end.weight.size() +
			     l.ff2_l1.weight.size() + l.ff2_l2.weight.size();
		}
		for (const auto &l : w_.omni_layers) {
			n += l.q_proj.weight.size() + l.k_proj.weight.size() +
			     l.v_proj.weight.size() + l.o_proj.weight.size() + l.fc1.weight.size() +
			     l.fc2.weight.size();
		}
		return n * sizeof(float);
	}

	int encode_gemma4(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	                  std::string *err)
	{
		std::vector<float> mel_tf;
		uint32_t n_frames = 0u;
		int rc = audio_compute_gemma4_mel(pcm_16k, n_samples, cfg_.sample_rate, cfg_.n_mels,
		                                  cfg_.n_fft, cfg_.win_length, cfg_.hop_length,
		                                  cfg_.f_min_hz, cfg_.f_max_hz, mel_tf, n_frames,
		                                  err);
		if (rc != 0)
			return rc;

		/* 1. Subsampling Conv2d stem: [1, T, n_mels] -> [C1, T2_raw, F2] -> [T2, H] */
		std::vector<float> c0_out, c1_out;
		uint32_t t1 = 0u, f1 = 0u, t2_raw = 0u, f2 = 0u;
		conv2d_rmsnorm_relu(mel_tf.data(), n_frames, cfg_.n_mels, w_.sub_conv0,
		                    w_.sub_norm0, cfg_.rms_norm_eps, c0_out, t1, f1);
		conv2d_rmsnorm_relu(c0_out.data(), t1, f1, w_.sub_conv1, w_.sub_norm1,
		                    cfg_.rms_norm_eps, c1_out, t2_raw, f2);

		uint32_t t2 = t2_raw;
		if (cfg_.max_soft_tokens > 0u && t2 > cfg_.max_soft_tokens)
			t2 = cfg_.max_soft_tokens;
		const uint32_t C1 = w_.sub_conv1.out_ch;
		const uint32_t flat_dim = f2 * C1;
		std::vector<float> flat(static_cast<size_t>(t2) * flat_dim);
		for (uint32_t t = 0u; t < t2; ++t) {
			float *dst = flat.data() + static_cast<size_t>(t) * flat_dim;
			for (uint32_t f = 0u; f < f2; ++f) {
				for (uint32_t c = 0u; c < C1; ++c) {
					dst[static_cast<size_t>(f) * C1 + c] =
						c1_out[(static_cast<size_t>(c) * t2_raw + t) * f2 +
					               f];
				}
			}
		}

		const uint32_t H = cfg_.hidden_size;
		const uint32_t inter = cfg_.intermediate_size;
		const uint32_t nh = cfg_.num_attention_heads;
		const uint32_t hd = cfg_.head_dim;
		std::vector<float> x(static_cast<size_t>(t2) * H);
		clipped_linear_rows(flat.data(), t2, w_.sub_in_proj, x.data());

		/* Precompute sinusoidal relative positions for chunked local attention */
		const int32_t max_left = static_cast<int32_t>(cfg_.attention_context_left +
		                                              cfg_.attention_chunk_size);
		const int32_t max_right = static_cast<int32_t>(cfg_.attention_context_right +
		                                               cfg_.attention_chunk_size);
		std::vector<float> rel_sin;
		build_sinusoidal_pos(-max_right, max_left, H, rel_sin);
		const uint32_t n_rel = static_cast<uint32_t>(max_left + max_right + 1);

		std::vector<float> norm_buf(static_cast<size_t>(t2) * H);
		std::vector<float> ff_mid(static_cast<size_t>(t2) * inter);
		std::vector<float> ff_out(static_cast<size_t>(t2) * H);
		std::vector<float> q_buf(static_cast<size_t>(t2) * H);
		std::vector<float> k_buf(static_cast<size_t>(t2) * H);
		std::vector<float> v_buf(static_cast<size_t>(t2) * H);
		std::vector<float> rel_k(static_cast<size_t>(n_rel) * H);
		std::vector<float> attn_out(static_cast<size_t>(t2) * H);
		std::vector<float> lc_start(static_cast<size_t>(t2) * (2u * H));
		std::vector<float> lc_glu(static_cast<size_t>(t2) * H);
		std::vector<float> lc_dw(static_cast<size_t>(t2) * H);

		const float inv_ln2_sqrt_d =
			1.0f / (std::sqrt(static_cast<float>(hd)) * std::log(2.0f));

		for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
			const auto &lw = w_.gemma4_layers[l];

			/* 2a. FFN1 (Macaron half-step) */
			rmsnorm_rows(x.data(), t2, H, lw.ff1_pre_ln, cfg_.rms_norm_eps,
			             norm_buf.data());
			clipped_linear_rows(norm_buf.data(), t2, lw.ff1_l1, ff_mid.data());
			for (float &v : ff_mid)
				v = silu_f32(v);
			clipped_linear_rows(ff_mid.data(), t2, lw.ff1_l2, ff_out.data());
			rmsnorm_rows(ff_out.data(), t2, H, lw.ff1_post_ln, cfg_.rms_norm_eps,
			             norm_buf.data());
			for (size_t i = 0u; i < x.size(); ++i)
				x[i] += cfg_.residual_weight * norm_buf[i];

			/* 2b. Chunked Local Relative Self-Attention */
			rmsnorm_rows(x.data(), t2, H, lw.norm_pre_attn, cfg_.rms_norm_eps,
			             norm_buf.data());
			clipped_linear_rows(norm_buf.data(), t2, lw.q_proj, q_buf.data());
			clipped_linear_rows(norm_buf.data(), t2, lw.k_proj, k_buf.data());
			clipped_linear_rows(norm_buf.data(), t2, lw.v_proj, v_buf.data());
			clipped_linear_rows(rel_sin.data(), n_rel, lw.rel_k_proj, rel_k.data());

			std::vector<float> q_scale(hd);
			for (uint32_t d = 0u; d < hd; ++d)
				q_scale[d] = softplus_f32(lw.per_dim_scale[d]) * inv_ln2_sqrt_d;

			const uint32_t chunk = cfg_.attention_chunk_size;
			const uint32_t c_left = cfg_.attention_context_left;
			const uint32_t c_right = cfg_.attention_context_right;
			const float cap = cfg_.attention_logit_cap;

			par_for(t2, 4u, [&](size_t tb, size_t te) {
				std::vector<float> scores;
				for (size_t t = tb; t < te; ++t) {
					const uint32_t cid = static_cast<uint32_t>(t) / chunk;
					const uint32_t c_start = cid * chunk;
					const uint32_t c_end = std::min(t2, c_start + chunk);
					const uint32_t k_lo =
						(c_start > c_left) ? (c_start - c_left) : 0u;
					const uint32_t k_hi = std::min(t2, c_end + c_right);
					const uint32_t k_len = k_hi - k_lo;
					scores.resize(k_len);

					for (uint32_t h = 0u; h < nh; ++h) {
						const float *qt = q_buf.data() + t * H +
						                  static_cast<size_t>(h) * hd;
						float max_s =
							-std::numeric_limits<float>::infinity();
						for (uint32_t j = 0u; j < k_len; ++j) {
							const uint32_t kp = k_lo + j;
							const float *kt =
								k_buf.data() +
								static_cast<size_t>(kp) * H +
								static_cast<size_t>(h) * hd;
							const int32_t rel =
								static_cast<int32_t>(t) -
								static_cast<int32_t>(kp);
							const int32_t ridx = std::clamp<int32_t>(
								rel + max_right, 0,
								static_cast<int32_t>(n_rel) - 1);
							const float *rk =
								rel_k.data() +
								static_cast<size_t>(ridx) * H +
								static_cast<size_t>(h) * hd;
							float dot = 0.0f;
							for (uint32_t d = 0u; d < hd; ++d)
								dot += (qt[d] * q_scale[d]) *
								       (kt[d] + rk[d]);
							if (cap > 0.0f)
								dot = cap * std::tanhf(dot / cap);
							scores[j] = dot;
							if (dot > max_s)
								max_s = dot;
						}
						float sum = 0.0f;
						for (uint32_t j = 0u; j < k_len; ++j) {
							scores[j] = std::expf(scores[j] - max_s);
							sum += scores[j];
						}
						const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
						float *ot = attn_out.data() + t * H +
						            static_cast<size_t>(h) * hd;
						std::fill_n(ot, hd, 0.0f);
						for (uint32_t j = 0u; j < k_len; ++j) {
							const float wj = scores[j] * inv;
							const float *vt =
								v_buf.data() +
								static_cast<size_t>(k_lo + j) * H +
								static_cast<size_t>(h) * hd;
							for (uint32_t d = 0u; d < hd; ++d)
								ot[d] += wj * vt[d];
						}
					}
				}
			});

			clipped_linear_rows(attn_out.data(), t2, lw.post_proj, ff_out.data());
			rmsnorm_rows(ff_out.data(), t2, H, lw.norm_post_attn, cfg_.rms_norm_eps,
			             norm_buf.data());
			for (size_t i = 0u; i < x.size(); ++i)
				x[i] += norm_buf[i];

			/* 2c. Lightweight Conformer Conv1d (causal depthwise k=5) */
			rmsnorm_rows(x.data(), t2, H, lw.lconv_pre_ln, cfg_.rms_norm_eps,
			             norm_buf.data());
			clipped_linear_rows(norm_buf.data(), t2, lw.lconv_start, lc_start.data());
			for (uint32_t t = 0u; t < t2; ++t) {
				const float *sr = lc_start.data() + static_cast<size_t>(t) * 2u * H;
				float *gr = lc_glu.data() + static_cast<size_t>(t) * H;
				for (uint32_t c = 0u; c < H; ++c)
					gr[c] = sr[c] * sigmoid_f32(sr[H + c]);
			}
			const uint32_t K = cfg_.conv_kernel_size;
			const int64_t lpad = static_cast<int64_t>(K) - 1;
			for (uint32_t t = 0u; t < t2; ++t) {
				float *dr = lc_dw.data() + static_cast<size_t>(t) * H;
				for (uint32_t c = 0u; c < H; ++c) {
					const float *wc =
						lw.lconv_dw_w.data() + static_cast<size_t>(c) * K;
					float acc = 0.0f;
					for (uint32_t k = 0u; k < K; ++k) {
						const int64_t pos = static_cast<int64_t>(t) - lpad +
						                    static_cast<int64_t>(k);
						if (pos >= 0 && pos < static_cast<int64_t>(t2))
							acc += lc_glu[static_cast<size_t>(pos) * H +
							              c] *
							       wc[k];
					}
					dr[c] = acc;
				}
			}
			rmsnorm_rows(lc_dw.data(), t2, H, lw.lconv_norm, cfg_.rms_norm_eps,
			             norm_buf.data());
			for (float &v : norm_buf)
				v = silu_f32(v);
			clipped_linear_rows(norm_buf.data(), t2, lw.lconv_end, ff_out.data());
			for (size_t i = 0u; i < x.size(); ++i)
				x[i] += ff_out[i];

			/* 2d. FFN2 (Macaron half-step) + norm_out */
			rmsnorm_rows(x.data(), t2, H, lw.ff2_pre_ln, cfg_.rms_norm_eps,
			             norm_buf.data());
			clipped_linear_rows(norm_buf.data(), t2, lw.ff2_l1, ff_mid.data());
			for (float &v : ff_mid)
				v = silu_f32(v);
			clipped_linear_rows(ff_mid.data(), t2, lw.ff2_l2, ff_out.data());
			rmsnorm_rows(ff_out.data(), t2, H, lw.ff2_post_ln, cfg_.rms_norm_eps,
			             norm_buf.data());
			for (size_t i = 0u; i < x.size(); ++i)
				x[i] += cfg_.residual_weight * norm_buf[i];
			rmsnorm_rows(x.data(), t2, H, lw.norm_out, cfg_.rms_norm_eps,
			             norm_buf.data());
			x.swap(norm_buf);
		}

		/* 3. output_proj [output_proj_dims] -> embed_audio.embedding_projection [out_hidden] */
		std::vector<float> mid_proj(static_cast<size_t>(t2) * cfg_.output_proj_dims);
		clipped_linear_rows(x.data(), t2, w_.gemma4_out_proj, mid_proj.data());

		out.n_tokens = t2;
		out.d_model = cfg_.out_hidden_size;
		out.embeddings.resize(static_cast<size_t>(t2) * cfg_.out_hidden_size);
		clipped_linear_rows(mid_proj.data(), t2, w_.gemma4_embed_proj,
		                    out.embeddings.data());
		return 0;
	}

	int encode_qwen25_omni(const float *pcm_16k, size_t n_samples, AudioVlmOutput &out,
	                       std::string *err)
	{
		const uint32_t target_frames = std::max<uint32_t>(
			4u, static_cast<uint32_t>((n_samples + cfg_.hop_length - 1u) /
		                                  cfg_.hop_length));
		std::vector<float> mel_ct;
		int rc = audio_compute_log_mel(pcm_16k, n_samples, cfg_.sample_rate, cfg_.n_mels,
		                               cfg_.n_fft, cfg_.hop_length, target_frames, mel_ct,
		                               err);
		if (rc != 0)
			return rc;

		const uint32_t H = cfg_.hidden_size;
		/* conv1 (k=3, s=1, pad=1, GELU) -> conv2 (k=3, s=2, pad=1, GELU) */
		std::vector<float> c1(static_cast<size_t>(H) * target_frames, 0.0f);
		for (uint32_t o = 0u; o < H; ++o) {
			const float b = w_.omni_conv1_b.empty() ? 0.0f : w_.omni_conv1_b[o];
			for (uint32_t t = 0u; t < target_frames; ++t) {
				float acc = b;
				for (uint32_t ic = 0u; ic < cfg_.n_mels; ++ic) {
					const float *wk =
						w_.omni_conv1_w.data() +
						(static_cast<size_t>(o) * cfg_.n_mels + ic) * 3u;
					for (int k = 0; k < 3; ++k) {
						const int64_t pos = static_cast<int64_t>(t) + k - 1;
						if (pos >= 0 &&
						    pos < static_cast<int64_t>(target_frames))
							acc += mel_ct[static_cast<size_t>(ic) *
							                      target_frames +
							              static_cast<size_t>(pos)] *
							       wk[k];
					}
				}
				c1[static_cast<size_t>(o) * target_frames + t] =
					gelu_exact_f32(acc);
			}
		}

		const uint32_t T2 = (target_frames + 1u) / 2u;
		std::vector<float> x(static_cast<size_t>(T2) * H, 0.0f);
		for (uint32_t t = 0u; t < T2; ++t) {
			for (uint32_t o = 0u; o < H; ++o) {
				float acc = w_.omni_conv2_b.empty() ? 0.0f : w_.omni_conv2_b[o];
				for (uint32_t ic = 0u; ic < H; ++ic) {
					const float *wk = w_.omni_conv2_w.data() +
					                  (static_cast<size_t>(o) * H + ic) * 3u;
					for (int k = 0; k < 3; ++k) {
						const int64_t pos =
							static_cast<int64_t>(t) * 2 + k - 1;
						if (pos >= 0 &&
						    pos < static_cast<int64_t>(target_frames))
							acc += c1[static_cast<size_t>(ic) *
							                  target_frames +
							          static_cast<size_t>(pos)] *
							       wk[k];
					}
				}
				x[static_cast<size_t>(t) * H + o] = gelu_exact_f32(acc);
			}
		}

		/* Add sinusoidal positional embeddings */
		std::vector<float> pos_emb;
		build_sinusoidal_pos(0, static_cast<int32_t>(T2) - 1, H, pos_emb);
		for (size_t i = 0u; i < x.size(); ++i)
			x[i] += pos_emb[i];

		const uint32_t nh = cfg_.num_attention_heads;
		const uint32_t hd = cfg_.head_dim;
		const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
		std::vector<float> norm(x.size()), q(x.size()), k(x.size()), v(x.size()),
			aout(x.size()), proj(x.size()),
			mid(static_cast<size_t>(T2) * cfg_.intermediate_size);

		for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
			const auto &lw = w_.omni_layers[l];
			layernorm_rows(x.data(), T2, H, lw.ln1_w, lw.ln1_b, 1e-5f, norm.data());
			clipped_linear_rows(norm.data(), T2, lw.q_proj, q.data());
			clipped_linear_rows(norm.data(), T2, lw.k_proj, k.data());
			clipped_linear_rows(norm.data(), T2, lw.v_proj, v.data());

			par_for(T2, 4u, [&](size_t tb, size_t te) {
				std::vector<float> sc(T2);
				for (size_t t = tb; t < te; ++t) {
					for (uint32_t h = 0u; h < nh; ++h) {
						const float *qt = q.data() + t * H +
						                  static_cast<size_t>(h) * hd;
						float mx = -std::numeric_limits<float>::infinity();
						for (uint32_t j = 0u; j < T2; ++j) {
							const float *kt =
								k.data() +
								static_cast<size_t>(j) * H +
								static_cast<size_t>(h) * hd;
							float dot = 0.0f;
							for (uint32_t d = 0u; d < hd; ++d)
								dot += qt[d] * kt[d];
							sc[j] = dot * scale;
							if (sc[j] > mx)
								mx = sc[j];
						}
						float sm = 0.0f;
						for (uint32_t j = 0u; j < T2; ++j) {
							sc[j] = std::expf(sc[j] - mx);
							sm += sc[j];
						}
						const float inv = sm > 0.0f ? 1.0f / sm : 0.0f;
						float *ot = aout.data() + t * H +
						            static_cast<size_t>(h) * hd;
						std::fill_n(ot, hd, 0.0f);
						for (uint32_t j = 0u; j < T2; ++j) {
							const float wj = sc[j] * inv;
							const float *vt =
								v.data() +
								static_cast<size_t>(j) * H +
								static_cast<size_t>(h) * hd;
							for (uint32_t d = 0u; d < hd; ++d)
								ot[d] += wj * vt[d];
						}
					}
				}
			});
			clipped_linear_rows(aout.data(), T2, lw.o_proj, proj.data());
			for (size_t i = 0u; i < x.size(); ++i)
				x[i] += proj[i];

			layernorm_rows(x.data(), T2, H, lw.ln2_w, lw.ln2_b, 1e-5f, norm.data());
			clipped_linear_rows(norm.data(), T2, lw.fc1, mid.data());
			for (float &mv : mid)
				mv = gelu_exact_f32(mv);
			clipped_linear_rows(mid.data(), T2, lw.fc2, proj.data());
			for (size_t i = 0u; i < x.size(); ++i)
				x[i] += proj[i];
		}

		layernorm_rows(x.data(), T2, H, w_.omni_ln_post_w, w_.omni_ln_post_b, 1e-5f,
		               norm.data());

		/* AvgPool1d(k=2, s=2) -> 2-layer GELU projector */
		uint32_t T3 = std::max(1u, T2 / 2u);
		if (cfg_.max_soft_tokens > 0u && T3 > cfg_.max_soft_tokens)
			T3 = cfg_.max_soft_tokens;
		std::vector<float> pooled(static_cast<size_t>(T3) * H, 0.0f);
		for (uint32_t t = 0u; t < T3; ++t) {
			const uint32_t s0 = t * 2u;
			const uint32_t s1 = std::min(T2 - 1u, s0 + 1u);
			const float *p0 = norm.data() + static_cast<size_t>(s0) * H;
			const float *p1 = norm.data() + static_cast<size_t>(s1) * H;
			float *dst = pooled.data() + static_cast<size_t>(t) * H;
			for (uint32_t d = 0u; d < H; ++d)
				dst[d] = 0.5f * (p0[d] + p1[d]);
		}

		std::vector<float> pm(static_cast<size_t>(T3) * w_.omni_proj1.out_dim);
		clipped_linear_rows(pooled.data(), T3, w_.omni_proj1, pm.data());
		for (float &v : pm)
			v = gelu_exact_f32(v);

		out.n_tokens = T3;
		out.d_model = cfg_.out_hidden_size;
		out.embeddings.resize(static_cast<size_t>(T3) * cfg_.out_hidden_size);
		clipped_linear_rows(pm.data(), T3, w_.omni_proj2, out.embeddings.data());
		return 0;
	}

	bool ready_ = false;
	AudioVlmConfig cfg_;
	AudioVlmHostWeights w_;
	size_t mem_bytes_ = 0u;
};

} /* namespace */

int audio_vlm_load_host_weights(const ModelStore &store, const AudioVlmConfig &cfg,
                                AudioVlmHostWeights &out, std::string *err)
{
	out = AudioVlmHostWeights();
	if (!store.is_open()) {
		set_err(err, "ModelStore is not open");
		return -EINVAL;
	}
	if (!cfg.enabled() || !cfg.valid()) {
		set_err(err, "invalid AudioVlmConfig");
		return -EINVAL;
	}
	out.cfg = cfg;
	int rc = 0;

	if (cfg.arch == AudioVlmArch::Gemma4Conformer) {
		const uint32_t C0 = cfg.subsampling_conv_channels[0];
		const uint32_t C1 = cfg.subsampling_conv_channels[1];
		const uint32_t f2 = ((cfg.n_mels + 1u) / 2u + 1u) / 2u;
		const uint32_t flat_dim = f2 * C1;
		const uint32_t H = cfg.hidden_size;
		const uint32_t inter = cfg.intermediate_size;

		if ((rc = load_conv2d(store, "audio_vlm.subsample_conv_projection.layer0.conv", C0,
		                      1u, 3u, 3u, 2u, 1u, out.sub_conv0, err)) != 0 ||
		    (rc = load_1d(store, "audio_vlm.subsample_conv_projection.layer0.norm.weight",
		                  C0, false, out.sub_norm0, err)) != 0 ||
		    (rc = load_conv2d(store, "audio_vlm.subsample_conv_projection.layer1.conv", C1,
		                      C0, 3u, 3u, 2u, 1u, out.sub_conv1, err)) != 0 ||
		    (rc = load_1d(store, "audio_vlm.subsample_conv_projection.layer1.norm.weight",
		                  C1, false, out.sub_norm1, err)) != 0 ||
		    (rc = load_clipped_linear(
			     store, "audio_vlm.subsample_conv_projection.input_proj_linear", H,
			     flat_dim, false, true, out.sub_in_proj, err)) != 0) {
			return rc;
		}

		out.gemma4_layers.resize(cfg.num_hidden_layers);
		for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
			const std::string p = "audio_vlm.layers." + std::to_string(l) + ".";
			auto &lw = out.gemma4_layers[l];
			if ((rc = load_1d(store, p + "feed_forward1.pre_layer_norm.weight", H,
			                  false, lw.ff1_pre_ln, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "feed_forward1.ffw_layer_1", inter,
			                              H, true, true, lw.ff1_l1, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "feed_forward1.ffw_layer_2", H,
			                              inter, true, true, lw.ff1_l2, err)) != 0 ||
			    (rc = load_1d(store, p + "feed_forward1.post_layer_norm.weight", H,
			                  false, lw.ff1_post_ln, err)) != 0 ||
			    (rc = load_1d(store, p + "norm_pre_attn.weight", H, false,
			                  lw.norm_pre_attn, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.q_proj", H, H, true,
			                              true, lw.q_proj, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.k_proj", H, H, true,
			                              true, lw.k_proj, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.v_proj", H, H, true,
			                              true, lw.v_proj, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.post", H, H, true, true,
			                              lw.post_proj, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.relative_k_proj", H, H,
			                              false, true, lw.rel_k_proj, err)) != 0 ||
			    (rc = load_1d(store, p + "self_attn.per_dim_scale", cfg.head_dim, false,
			                  lw.per_dim_scale, err)) != 0 ||
			    (rc = load_1d(store, p + "norm_post_attn.weight", H, false,
			                  lw.norm_post_attn, err)) != 0 ||
			    (rc = load_1d(store, p + "lconv1d.pre_layer_norm.weight", H, false,
			                  lw.lconv_pre_ln, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "lconv1d.linear_start", 2u * H, H,
			                              true, true, lw.lconv_start, err)) != 0 ||
			    (rc = load_dw_conv1d(store, p + "lconv1d.depthwise_conv1d.weight", H,
			                         cfg.conv_kernel_size, lw.lconv_dw_w, err)) != 0 ||
			    (rc = load_1d(store, p + "lconv1d.conv_norm.weight", H, false,
			                  lw.lconv_norm, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "lconv1d.linear_end", H, H, true,
			                              true, lw.lconv_end, err)) != 0 ||
			    (rc = load_1d(store, p + "feed_forward2.pre_layer_norm.weight", H,
			                  false, lw.ff2_pre_ln, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "feed_forward2.ffw_layer_1", inter,
			                              H, true, true, lw.ff2_l1, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "feed_forward2.ffw_layer_2", H,
			                              inter, true, true, lw.ff2_l2, err)) != 0 ||
			    (rc = load_1d(store, p + "feed_forward2.post_layer_norm.weight", H,
			                  false, lw.ff2_post_ln, err)) != 0 ||
			    (rc = load_1d(store, p + "norm_out.weight", H, false, lw.norm_out,
			                  err)) != 0) {
				return rc;
			}
		}

		if ((rc = load_clipped_linear(store, "audio_vlm.output_proj", cfg.output_proj_dims,
		                              H, false, true, out.gemma4_out_proj, err)) != 0 ||
		    (rc = load_clipped_linear(store, "audio_vlm.embed_projection",
		                              cfg.out_hidden_size, cfg.output_proj_dims, false,
		                              true, out.gemma4_embed_proj, err)) != 0) {
			return rc;
		}
		return 0;
	}

	if (cfg.arch == AudioVlmArch::Qwen25Omni) {
		const uint32_t H = cfg.hidden_size;
		const uint32_t inter = cfg.intermediate_size;
		if ((rc = load_conv1d_oik(store, "audio_vlm.conv1", H, cfg.n_mels, 3u,
		                          out.omni_conv1_w, out.omni_conv1_b, err)) != 0 ||
		    (rc = load_conv1d_oik(store, "audio_vlm.conv2", H, H, 3u, out.omni_conv2_w,
		                          out.omni_conv2_b, err)) != 0) {
			return rc;
		}
		out.omni_layers.resize(cfg.num_hidden_layers);
		for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
			const std::string p = "audio_vlm.layers." + std::to_string(l) + ".";
			auto &lw = out.omni_layers[l];
			if ((rc = load_1d(store, p + "self_attn_layer_norm.weight", H, false,
			                  lw.ln1_w, err)) != 0 ||
			    (rc = load_1d(store, p + "self_attn_layer_norm.bias", H, true, lw.ln1_b,
			                  err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.q_proj", H, H, false,
			                              true, lw.q_proj, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.k_proj", H, H, false,
			                              true, lw.k_proj, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.v_proj", H, H, false,
			                              true, lw.v_proj, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "self_attn.out_proj", H, H, false,
			                              true, lw.o_proj, err)) != 0 ||
			    (rc = load_1d(store, p + "final_layer_norm.weight", H, false, lw.ln2_w,
			                  err)) != 0 ||
			    (rc = load_1d(store, p + "final_layer_norm.bias", H, true, lw.ln2_b,
			                  err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "fc1", inter, H, false, true,
			                              lw.fc1, err)) != 0 ||
			    (rc = load_clipped_linear(store, p + "fc2", H, inter, false, true,
			                              lw.fc2, err)) != 0) {
				return rc;
			}
		}
		if ((rc = load_1d(store, "audio_vlm.ln_post.weight", H, false, out.omni_ln_post_w,
		                  err)) != 0 ||
		    (rc = load_1d(store, "audio_vlm.ln_post.bias", H, true, out.omni_ln_post_b,
		                  err)) != 0 ||
		    (rc = load_clipped_linear(store, "audio_vlm.proj1", H, H, false, true,
		                              out.omni_proj1, err)) != 0 ||
		    (rc = load_clipped_linear(store, "audio_vlm.proj2", cfg.out_hidden_size, H,
		                              false, true, out.omni_proj2, err)) != 0) {
			return rc;
		}
		return 0;
	}

	set_err(err, "unsupported AudioVlmArch");
	return -ENOTSUP;
}

std::unique_ptr<AudioVlmBackend> create_cpu_audio_vlm_backend()
{
	return std::make_unique<CpuAudioVlmBackend>();
}

} /* namespace cinder */
