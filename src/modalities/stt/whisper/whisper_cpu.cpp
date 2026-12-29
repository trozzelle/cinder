/*
 * Cinder: engine/whisper_cpu.cpp
 *
 * Shared ADR 0002 whisper.* host weight loader and exact FP32 CPU reference
 * oracle (`CpuWhisperBackend`) for Whisper encoder-decoder inference.
 */
#include "modalities/stt/whisper/whisper_backend.h"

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

uint32_t whisper_cpu_threads()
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
		std::min<size_t>(whisper_cpu_threads(), n / std::max<size_t>(min_per_thread, 1u));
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

int load_tensor_f32(const ModelStore &store, const std::string &name, uint64_t expected_rows,
                    uint64_t expected_cols, std::vector<float> &dst, bool optional,
                    std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		if (optional)
			return 0;
		set_err(err, "missing whisper tensor: " + name);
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
		set_err(err, "whisper tensor " + name + " has unexpected shape (rows=" +
		                     std::to_string(rows) + ", cols=" + std::to_string(cols) + ")");
		return -EINVAL;
	}
	return materialize_f32_rows(store, *tv, static_cast<size_t>(rows),
	                            static_cast<size_t>(cols), dst, err);
}

int load_conv1d_f32(const ModelStore &store, const std::string &name, uint32_t out_ch,
                    uint32_t in_ch, uint32_t ksize, std::vector<float> &dst, std::string *err)
{
	dst.clear();
	const TensorView *tv = store.find_tensor(name);
	if (!tv) {
		set_err(err, "missing whisper conv1d tensor: " + name);
		return -ENOENT;
	}
	const uint64_t expected_total = static_cast<uint64_t>(out_ch) *
	                                static_cast<uint64_t>(in_ch) * static_cast<uint64_t>(ksize);
	if (tv->ndims != 3u || tv->nelements() != expected_total || tv->dims[2] != out_ch) {
		set_err(err, "whisper conv1d tensor " + name + " has unexpected shape");
		return -EINVAL;
	}
	/* Standard HF PyTorch layout: [out, in, k] -> dims = {k, in, out}.
	 * MLX channels-last layout:   [out, k, in] -> dims = {in, k, out}. */
	bool channels_last = false;
	if (tv->dims[0] == ksize && tv->dims[1] == in_ch) {
		channels_last = false;
	} else if (tv->dims[0] == in_ch && tv->dims[1] == ksize) {
		channels_last = true;
	} else {
		set_err(err, "whisper conv1d tensor " + name +
		                     " dims do not match [out,in,k] or [out,k,in]");
		return -EINVAL;
	}

	const uint64_t row_cols = tv->dims[0];
	const uint64_t n_rows = expected_total / row_cols;
	std::vector<float> raw;
	const int rc = materialize_f32_rows(store, *tv, static_cast<size_t>(n_rows),
	                                    static_cast<size_t>(row_cols), raw, err);
	if (rc != 0)
		return rc;
	if (!channels_last) {
		dst = std::move(raw);
		return 0;
	}
	/* Transpose [out, k, in] -> [out, in, k]. */
	dst.resize(static_cast<size_t>(expected_total));
	for (uint32_t o = 0u; o < out_ch; ++o) {
		for (uint32_t k = 0u; k < ksize; ++k) {
			for (uint32_t ic = 0u; ic < in_ch; ++ic) {
				const size_t src_i =
					(static_cast<size_t>(o) * ksize + k) * in_ch + ic;
				const size_t dst_i =
					(static_cast<size_t>(o) * in_ch + ic) * ksize + k;
				dst[dst_i] = raw[src_i];
			}
		}
	}
	return 0;
}

int load_linear_f32(const ModelStore &store, const std::string &prefix, uint32_t out_dim,
                    uint32_t in_dim, bool bias_optional, WhisperLinearF32 &dst, std::string *err)
{
	dst = WhisperLinearF32{};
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

int load_ln_f32(const ModelStore &store, const std::string &prefix, uint32_t d_model,
                WhisperLayerNormF32 &dst, std::string *err)
{
	int rc = load_tensor_f32(store, prefix + ".weight", 1u, d_model, dst.weight, false, err);
	if (rc != 0)
		return rc;
	return load_tensor_f32(store, prefix + ".bias", 1u, d_model, dst.bias, false, err);
}

void build_sinusoidal_positions(uint32_t length, uint32_t channels, std::vector<float> &out)
{
	out.assign(static_cast<size_t>(length) * channels, 0.0f);
	const uint32_t half = channels / 2u;
	if (half == 0u)
		return;
	const double log_inc =
		(half > 1u) ? (std::log(10000.0) / static_cast<double>(half - 1u)) : 0.0;
	for (uint32_t pos = 0u; pos < length; ++pos) {
		float *row = &out[static_cast<size_t>(pos) * channels];
		for (uint32_t i = 0u; i < half; ++i) {
			const double inv_ts = std::exp(-log_inc * static_cast<double>(i));
			const double ang = static_cast<double>(pos) * inv_ts;
			row[i] = static_cast<float>(std::sin(ang));
			row[half + i] = static_cast<float>(std::cos(ang));
		}
	}
}

/* ---- Exact FP32 CPU ops ---- */

void layernorm_rows(const float *x, uint32_t n_rows, uint32_t d, const WhisperLayerNormF32 &ln,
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

void linear_rows(const float *x, uint32_t n_rows, const WhisperLinearF32 &lin, float *y,
                 bool add_residual = false, bool apply_gelu = false)
{
	const uint32_t out_d = lin.out_dim;
	const uint32_t in_d = lin.in_dim;
	const float *W = lin.weight.data();
	const float *B = lin.bias.data();
	if (n_rows >= 4u) {
		par_for(n_rows, 4u, [&](size_t b, size_t e) {
			for (size_t r = b; r < e; ++r) {
				const float *xr = x + r * in_d;
				float *yr = y + r * out_d;
				for (uint32_t o = 0u; o < out_d; ++o) {
					const float *wo = W + static_cast<size_t>(o) * in_d;
					float acc = B[o];
					for (uint32_t i = 0u; i < in_d; ++i)
						acc += xr[i] * wo[i];
					if (apply_gelu)
						acc = gelu_exact(acc);
					yr[o] = add_residual ? (yr[o] + acc) : acc;
				}
			}
		});
	} else {
		par_for(out_d, 64u, [&](size_t ob, size_t oe) {
			for (uint32_t r = 0u; r < n_rows; ++r) {
				const float *xr = x + static_cast<size_t>(r) * in_d;
				float *yr = y + static_cast<size_t>(r) * out_d;
				for (size_t o = ob; o < oe; ++o) {
					const float *wo = W + o * in_d;
					float acc = B[o];
					for (uint32_t i = 0u; i < in_d; ++i)
						acc += xr[i] * wo[i];
					if (apply_gelu)
						acc = gelu_exact(acc);
					yr[o] = add_residual ? (yr[o] + acc) : acc;
				}
			}
		});
	}
}

/* Conv1d with k=3, pad=1, stride=1 or 2; input [in_ch, in_len], output [out_ch, out_len]. */
void conv1d_k3_gelu(const float *in, uint32_t in_ch, uint32_t in_len, const float *w,
                    const float *b, uint32_t out_ch, uint32_t stride, float *out)
{
	const uint32_t out_len = (in_len + 2u - 3u) / stride + 1u;
	par_for(out_ch, 16u, [&](size_t ob, size_t oe) {
		for (size_t o = ob; o < oe; ++o) {
			const float bias = b[o];
			const float *wo = w + o * static_cast<size_t>(in_ch) * 3u;
			float *yo = out + o * out_len;
			for (uint32_t t = 0u; t < out_len; ++t) {
				const int64_t base_t = static_cast<int64_t>(t) * stride - 1;
				float acc = bias;
				for (uint32_t ic = 0u; ic < in_ch; ++ic) {
					const float *xin = in + static_cast<size_t>(ic) * in_len;
					const float *wic = wo + static_cast<size_t>(ic) * 3u;
					if (base_t >= 0 && base_t < static_cast<int64_t>(in_len))
						acc += xin[base_t] * wic[0];
					const int64_t t1 = base_t + 1;
					if (t1 >= 0 && t1 < static_cast<int64_t>(in_len))
						acc += xin[t1] * wic[1];
					const int64_t t2 = base_t + 2;
					if (t2 >= 0 && t2 < static_cast<int64_t>(in_len))
						acc += xin[t2] * wic[2];
				}
				yo[t] = gelu_exact(acc);
			}
		}
	});
}

void mha_f32(const float *Q, const float *K, const float *V, uint32_t q_len, uint32_t kv_len,
             uint32_t n_heads, uint32_t head_dim, bool causal, uint32_t causal_q_offset, float *O)
{
	const uint32_t d = n_heads * head_dim;
	const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
	const size_t total_tasks = static_cast<size_t>(q_len) * n_heads;
	par_for(total_tasks, 8u, [&](size_t tb, size_t te) {
		std::vector<float> scores(kv_len, 0.0f);
		for (size_t task = tb; task < te; ++task) {
			const uint32_t qi = static_cast<uint32_t>(task / n_heads);
			const uint32_t h = static_cast<uint32_t>(task % n_heads);
			const uint32_t limit =
				causal ? std::min<uint32_t>(kv_len, causal_q_offset + qi + 1u)
				       : kv_len;
			const float *qh =
				Q + static_cast<size_t>(qi) * d + static_cast<size_t>(h) * head_dim;
			float max_s = -std::numeric_limits<float>::infinity();
			for (uint32_t ki = 0u; ki < limit; ++ki) {
				const float *kh = K + static_cast<size_t>(ki) * d +
				                  static_cast<size_t>(h) * head_dim;
				float dot = 0.0f;
				for (uint32_t j = 0u; j < head_dim; ++j)
					dot += qh[j] * kh[j];
				const float s = dot * scale;
				scores[ki] = s;
				if (s > max_s)
					max_s = s;
			}
			double sum = 0.0;
			for (uint32_t ki = 0u; ki < limit; ++ki) {
				const float e = std::exp(scores[ki] - max_s);
				scores[ki] = e;
				sum += static_cast<double>(e);
			}
			const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
			float *oh =
				O + static_cast<size_t>(qi) * d + static_cast<size_t>(h) * head_dim;
			std::fill(oh, oh + head_dim, 0.0f);
			for (uint32_t ki = 0u; ki < limit; ++ki) {
				const float p = scores[ki] * inv_sum;
				const float *vh = V + static_cast<size_t>(ki) * d +
				                  static_cast<size_t>(h) * head_dim;
				for (uint32_t j = 0u; j < head_dim; ++j)
					oh[j] += p * vh[j];
			}
		}
	});
}

class CpuWhisperBackend final : public WhisperBackend
{
public:
	const char *name() const override
	{
		return "cpu";
	}

	size_t memory_bytes() const override
	{
		if (!initialized_)
			return 0u;
		size_t n = w_.conv1_w.size() + w_.conv1_b.size() + w_.conv2_w.size() +
		           w_.conv2_b.size() + w_.enc_pos_emb.size() + w_.enc_ln.weight.size() +
		           w_.enc_ln.bias.size() + w_.dec_tok_emb.size() + w_.dec_pos_emb.size() +
		           w_.dec_ln.weight.size() + w_.dec_ln.bias.size() + w_.proj_out.size() +
		           enc_hidden_.size();
		auto add_lin = [&n](const WhisperLinearF32 &l) {
			n += l.weight.size() + l.bias.size();
		};
		for (const auto &l : w_.enc_layers) {
			n += l.self_attn_ln.weight.size() + l.self_attn_ln.bias.size() +
			     l.final_ln.weight.size() + l.final_ln.bias.size();
			add_lin(l.q_proj);
			add_lin(l.k_proj);
			add_lin(l.v_proj);
			add_lin(l.out_proj);
			add_lin(l.fc1);
			add_lin(l.fc2);
		}
		for (const auto &l : w_.dec_layers) {
			n += l.self_attn_ln.weight.size() + l.self_attn_ln.bias.size() +
			     l.cross_attn_ln.weight.size() + l.cross_attn_ln.bias.size() +
			     l.final_ln.weight.size() + l.final_ln.bias.size();
			add_lin(l.self_q);
			add_lin(l.self_k);
			add_lin(l.self_v);
			add_lin(l.self_out);
			add_lin(l.cross_q);
			add_lin(l.cross_k);
			add_lin(l.cross_v);
			add_lin(l.cross_out);
			add_lin(l.fc1);
			add_lin(l.fc2);
		}
		for (const auto &v : self_k_)
			n += v.size();
		for (const auto &v : self_v_)
			n += v.size();
		for (const auto &v : cross_k_)
			n += v.size();
		for (const auto &v : cross_v_)
			n += v.size();
		return n * sizeof(float);
	}

	void unload() override
	{
		cfg_ = WhisperConfig{};
		w_ = WhisperHostWeights{};
		enc_hidden_.clear();
		self_k_.clear();
		self_v_.clear();
		cross_k_.clear();
		cross_v_.clear();
		enc_frames_ = 0u;
		initialized_ = false;
	}

	int init(const ModelStore &store, const WhisperConfig &cfg, std::string *err) override
	{
		if (!cfg.valid()) {
			set_err(err, "invalid WhisperConfig");
			return -EINVAL;
		}
		cfg_ = cfg;
		const int rc = whisper_load_host_weights(store, cfg_, w_, err);
		if (rc != 0)
			return rc;

		const uint32_t d = cfg_.d_model;
		self_k_.assign(cfg_.decoder_layers,
		               std::vector<float>(
				       static_cast<size_t>(cfg_.max_target_positions) * d, 0.0f));
		self_v_.assign(cfg_.decoder_layers,
		               std::vector<float>(
				       static_cast<size_t>(cfg_.max_target_positions) * d, 0.0f));
		cross_k_.assign(cfg_.decoder_layers, {});
		cross_v_.assign(cfg_.decoder_layers, {});
		enc_hidden_.clear();
		enc_frames_ = 0u;
		initialized_ = true;
		return 0;
	}

	int encode_mel(const float *mel, uint32_t n_mels, uint32_t n_frames,
	               std::string *err) override
	{
		if (!initialized_) {
			set_err(err, "CpuWhisperBackend not initialized");
			return -EINVAL;
		}
		if (!mel || n_mels != cfg_.num_mel_bins || n_frames == 0u) {
			set_err(err, "invalid mel tensor dimensions");
			return -EINVAL;
		}
		const uint32_t d = cfg_.d_model;
		const uint32_t c1_len = n_frames;
		const uint32_t c2_len = (c1_len + 2u - 3u) / 2u + 1u;
		if (c2_len == 0u || c2_len > cfg_.max_source_positions) {
			set_err(err, "encoded mel length exceeds max_source_positions");
			return -EINVAL;
		}

		/* Conv1 (stride 1) -> GELU -> Conv2 (stride 2) -> GELU -> transpose [d, T] -> [T, d] + pos */
		std::vector<float> c1(static_cast<size_t>(d) * c1_len, 0.0f);
		conv1d_k3_gelu(mel, n_mels, n_frames, w_.conv1_w.data(), w_.conv1_b.data(), d, 1u,
		               c1.data());

		std::vector<float> c2(static_cast<size_t>(d) * c2_len, 0.0f);
		conv1d_k3_gelu(c1.data(), d, c1_len, w_.conv2_w.data(), w_.conv2_b.data(), d, 2u,
		               c2.data());

		std::vector<float> h(static_cast<size_t>(c2_len) * d, 0.0f);
		for (uint32_t t = 0u; t < c2_len; ++t) {
			for (uint32_t c = 0u; c < d; ++c) {
				h[static_cast<size_t>(t) * d + c] =
					c2[static_cast<size_t>(c) * c2_len + t] +
					w_.enc_pos_emb[static_cast<size_t>(t) * d + c];
			}
		}

		std::vector<float> norm(static_cast<size_t>(c2_len) * d);
		std::vector<float> q(static_cast<size_t>(c2_len) * d);
		std::vector<float> k(static_cast<size_t>(c2_len) * d);
		std::vector<float> v(static_cast<size_t>(c2_len) * d);
		std::vector<float> attn_out(static_cast<size_t>(c2_len) * d);
		std::vector<float> ffn_mid(static_cast<size_t>(c2_len) * cfg_.encoder_ffn_dim);

		const uint32_t n_heads = cfg_.encoder_attention_heads;
		const uint32_t hdim = cfg_.encoder_head_dim();

		for (uint32_t l = 0u; l < cfg_.encoder_layers; ++l) {
			const auto &lw = w_.enc_layers[l];
			layernorm_rows(h.data(), c2_len, d, lw.self_attn_ln, cfg_.layer_norm_eps,
			               norm.data());
			linear_rows(norm.data(), c2_len, lw.q_proj, q.data());
			linear_rows(norm.data(), c2_len, lw.k_proj, k.data());
			linear_rows(norm.data(), c2_len, lw.v_proj, v.data());
			mha_f32(q.data(), k.data(), v.data(), c2_len, c2_len, n_heads, hdim, false,
			        0u, attn_out.data());
			linear_rows(attn_out.data(), c2_len, lw.out_proj, h.data(),
			            /*add_residual=*/true);

			layernorm_rows(h.data(), c2_len, d, lw.final_ln, cfg_.layer_norm_eps,
			               norm.data());
			linear_rows(norm.data(), c2_len, lw.fc1, ffn_mid.data(), false,
			            /*apply_gelu=*/true);
			linear_rows(ffn_mid.data(), c2_len, lw.fc2, h.data(),
			            /*add_residual=*/true);
		}

		enc_hidden_.resize(static_cast<size_t>(c2_len) * d);
		layernorm_rows(h.data(), c2_len, d, w_.enc_ln, cfg_.layer_norm_eps,
		               enc_hidden_.data());
		enc_frames_ = c2_len;

		/* Precompute cross-attention K/V for all decoder layers once per 30 s window. */
		for (uint32_t l = 0u; l < cfg_.decoder_layers; ++l) {
			cross_k_[l].resize(static_cast<size_t>(c2_len) * d);
			cross_v_[l].resize(static_cast<size_t>(c2_len) * d);
			linear_rows(enc_hidden_.data(), c2_len, w_.dec_layers[l].cross_k,
			            cross_k_[l].data());
			linear_rows(enc_hidden_.data(), c2_len, w_.dec_layers[l].cross_v,
			            cross_v_[l].data());
		}

		reset_decoder_kv();
		return 0;
	}

	void reset_decoder_kv() override
	{
		for (auto &buf : self_k_)
			std::fill(buf.begin(), buf.end(), 0.0f);
		for (auto &buf : self_v_)
			std::fill(buf.begin(), buf.end(), 0.0f);
	}

	int decode_tokens(const int32_t *token_ids, uint32_t n_tokens, uint32_t start_pos,
	                  std::vector<float> &out_logits, std::string *err) override
	{
		if (!initialized_ || enc_frames_ == 0u) {
			set_err(err, "CpuWhisperBackend: encode_mel must run before decode_tokens");
			return -EINVAL;
		}
		if (!token_ids || n_tokens == 0u ||
		    static_cast<uint64_t>(start_pos) + n_tokens > cfg_.max_target_positions) {
			set_err(err, "CpuWhisperBackend: decoder token range exceeds "
			             "max_target_positions");
			return -EINVAL;
		}
		const uint32_t d = cfg_.d_model;
		std::vector<float> h(static_cast<size_t>(n_tokens) * d, 0.0f);
		for (uint32_t i = 0u; i < n_tokens; ++i) {
			const int32_t tid = token_ids[i];
			if (tid < 0 || static_cast<uint32_t>(tid) >= cfg_.vocab_size) {
				set_err(err, "decoder token id out of range");
				return -EINVAL;
			}
			const float *te = w_.dec_tok_emb.data() + static_cast<size_t>(tid) * d;
			const float *pe =
				w_.dec_pos_emb.data() + static_cast<size_t>(start_pos + i) * d;
			float *hr = h.data() + static_cast<size_t>(i) * d;
			for (uint32_t j = 0u; j < d; ++j)
				hr[j] = te[j] + pe[j];
		}

		std::vector<float> norm(static_cast<size_t>(n_tokens) * d);
		std::vector<float> q(static_cast<size_t>(n_tokens) * d);
		std::vector<float> attn_out(static_cast<size_t>(n_tokens) * d);
		std::vector<float> ffn_mid(static_cast<size_t>(n_tokens) * cfg_.decoder_ffn_dim);

		const uint32_t n_heads = cfg_.decoder_attention_heads;
		const uint32_t hdim = cfg_.decoder_head_dim();
		const uint32_t kv_len = start_pos + n_tokens;

		for (uint32_t l = 0u; l < cfg_.decoder_layers; ++l) {
			const auto &lw = w_.dec_layers[l];
			/* 1. Causal self-attention */
			layernorm_rows(h.data(), n_tokens, d, lw.self_attn_ln, cfg_.layer_norm_eps,
			               norm.data());
			linear_rows(norm.data(), n_tokens, lw.self_q, q.data());
			linear_rows(norm.data(), n_tokens, lw.self_k,
			            self_k_[l].data() + static_cast<size_t>(start_pos) * d);
			linear_rows(norm.data(), n_tokens, lw.self_v,
			            self_v_[l].data() + static_cast<size_t>(start_pos) * d);
			mha_f32(q.data(), self_k_[l].data(), self_v_[l].data(), n_tokens, kv_len,
			        n_heads, hdim,
			        /*causal=*/true, start_pos, attn_out.data());
			linear_rows(attn_out.data(), n_tokens, lw.self_out, h.data(),
			            /*add_residual=*/true);

			/* 2. Cross-attention over cached encoder K/V */
			layernorm_rows(h.data(), n_tokens, d, lw.cross_attn_ln, cfg_.layer_norm_eps,
			               norm.data());
			linear_rows(norm.data(), n_tokens, lw.cross_q, q.data());
			mha_f32(q.data(), cross_k_[l].data(), cross_v_[l].data(), n_tokens,
			        enc_frames_, n_heads, hdim, /*causal=*/false, 0u, attn_out.data());
			linear_rows(attn_out.data(), n_tokens, lw.cross_out, h.data(),
			            /*add_residual=*/true);

			/* 3. FFN (GELU) */
			layernorm_rows(h.data(), n_tokens, d, lw.final_ln, cfg_.layer_norm_eps,
			               norm.data());
			linear_rows(norm.data(), n_tokens, lw.fc1, ffn_mid.data(), false,
			            /*apply_gelu=*/true);
			linear_rows(ffn_mid.data(), n_tokens, lw.fc2, h.data(),
			            /*add_residual=*/true);
		}

		/* Final LayerNorm + LM head on the last token only. */
		std::vector<float> last_norm(d, 0.0f);
		layernorm_rows(h.data() + static_cast<size_t>(n_tokens - 1u) * d, 1u, d, w_.dec_ln,
		               cfg_.layer_norm_eps, last_norm.data());

		const std::vector<float> &lm_w = w_.lm_head_weight();
		out_logits.assign(cfg_.vocab_size, 0.0f);
		par_for(cfg_.vocab_size, 256u, [&](size_t vb, size_t ve) {
			for (size_t v = vb; v < ve; ++v) {
				const float *wv = lm_w.data() + v * d;
				float dot = 0.0f;
				for (uint32_t j = 0u; j < d; ++j)
					dot += last_norm[j] * wv[j];
				out_logits[v] = dot;
			}
		});
		return 0;
	}

	int debug_copy_encoder_hidden(std::vector<float> &out, std::string *err) const override
	{
		if (enc_frames_ == 0u) {
			set_err(err, "no encoded mel window");
			return -EINVAL;
		}
		out = enc_hidden_;
		return 0;
	}

private:
	WhisperConfig cfg_{};
	WhisperHostWeights w_{};
	bool initialized_ = false;
	uint32_t enc_frames_ = 0u;
	std::vector<float> enc_hidden_;
	std::vector<std::vector<float>> self_k_;
	std::vector<std::vector<float>> self_v_;
	std::vector<std::vector<float>> cross_k_;
	std::vector<std::vector<float>> cross_v_;
};

} /* namespace */

int whisper_load_host_weights(const ModelStore &store, const WhisperConfig &cfg,
                              WhisperHostWeights &out, std::string *err)
{
	out = WhisperHostWeights{};
	if (!cfg.valid()) {
		set_err(err, "invalid WhisperConfig");
		return -EINVAL;
	}
	const uint32_t d = cfg.d_model;

	int rc = load_conv1d_f32(store, "whisper.encoder.conv1.weight", d, cfg.num_mel_bins, 3u,
	                         out.conv1_w, err);
	if (rc != 0)
		return rc;
	rc = load_tensor_f32(store, "whisper.encoder.conv1.bias", 1u, d, out.conv1_b, false, err);
	if (rc != 0)
		return rc;
	rc = load_conv1d_f32(store, "whisper.encoder.conv2.weight", d, d, 3u, out.conv2_w, err);
	if (rc != 0)
		return rc;
	rc = load_tensor_f32(store, "whisper.encoder.conv2.bias", 1u, d, out.conv2_b, false, err);
	if (rc != 0)
		return rc;

	rc = load_tensor_f32(store, "whisper.encoder.embed_positions.weight",
	                     cfg.max_source_positions, d, out.enc_pos_emb, /*optional=*/true, err);
	if (rc != 0)
		return rc;
	if (out.enc_pos_emb.empty())
		build_sinusoidal_positions(cfg.max_source_positions, d, out.enc_pos_emb);

	out.enc_layers.resize(cfg.encoder_layers);
	for (uint32_t l = 0u; l < cfg.encoder_layers; ++l) {
		const std::string p = "whisper.encoder.layers." + std::to_string(l) + ".";
		auto &lw = out.enc_layers[l];
		if ((rc = load_ln_f32(store, p + "self_attn_layer_norm", d, lw.self_attn_ln,
		                      err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.q_proj", d, d, false, lw.q_proj,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.k_proj", d, d, true, lw.k_proj,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.v_proj", d, d, false, lw.v_proj,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.out_proj", d, d, false, lw.out_proj,
		                          err)) != 0 ||
		    (rc = load_ln_f32(store, p + "final_layer_norm", d, lw.final_ln, err)) != 0 ||
		    (rc = load_linear_f32(store, p + "fc1", cfg.encoder_ffn_dim, d, false, lw.fc1,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "fc2", d, cfg.encoder_ffn_dim, false, lw.fc2,
		                          err)) != 0) {
			return rc;
		}
	}
	if ((rc = load_ln_f32(store, "whisper.encoder.layer_norm", d, out.enc_ln, err)) != 0)
		return rc;

	if ((rc = load_tensor_f32(store, "whisper.decoder.embed_tokens.weight", cfg.vocab_size, d,
	                          out.dec_tok_emb, false, err)) != 0 ||
	    (rc = load_tensor_f32(store, "whisper.decoder.embed_positions.weight",
	                          cfg.max_target_positions, d, out.dec_pos_emb, false, err)) != 0) {
		return rc;
	}

	out.dec_layers.resize(cfg.decoder_layers);
	for (uint32_t l = 0u; l < cfg.decoder_layers; ++l) {
		const std::string p = "whisper.decoder.layers." + std::to_string(l) + ".";
		auto &lw = out.dec_layers[l];
		if ((rc = load_ln_f32(store, p + "self_attn_layer_norm", d, lw.self_attn_ln,
		                      err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.q_proj", d, d, false, lw.self_q,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.k_proj", d, d, true, lw.self_k,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.v_proj", d, d, false, lw.self_v,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "self_attn.out_proj", d, d, false, lw.self_out,
		                          err)) != 0 ||
		    (rc = load_ln_f32(store, p + "encoder_attn_layer_norm", d, lw.cross_attn_ln,
		                      err)) != 0 ||
		    (rc = load_linear_f32(store, p + "encoder_attn.q_proj", d, d, false, lw.cross_q,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "encoder_attn.k_proj", d, d, true, lw.cross_k,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "encoder_attn.v_proj", d, d, false, lw.cross_v,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "encoder_attn.out_proj", d, d, false,
		                          lw.cross_out, err)) != 0 ||
		    (rc = load_ln_f32(store, p + "final_layer_norm", d, lw.final_ln, err)) != 0 ||
		    (rc = load_linear_f32(store, p + "fc1", cfg.decoder_ffn_dim, d, false, lw.fc1,
		                          err)) != 0 ||
		    (rc = load_linear_f32(store, p + "fc2", d, cfg.decoder_ffn_dim, false, lw.fc2,
		                          err)) != 0) {
			return rc;
		}
	}
	if ((rc = load_ln_f32(store, "whisper.decoder.layer_norm", d, out.dec_ln, err)) != 0)
		return rc;
	if ((rc = load_tensor_f32(store, "whisper.proj_out.weight", cfg.vocab_size, d, out.proj_out,
	                          /*optional=*/true, err)) != 0) {
		return rc;
	}
	return 0;
}

std::unique_ptr<WhisperBackend> create_cpu_whisper_backend()
{
	return std::make_unique<CpuWhisperBackend>();
}

} /* namespace cinder */
