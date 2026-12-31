/*
 * Cinder: backend/cpu/ssm_linear.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/glm5_model.h"
#include "core/kv_types.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::load_kda_from_manifest(const ModelStore &store, const KdaAttnWeightManifest &a,
                                          CpuLayerWeights &lw) const
{
	const KdaParams &kp = cfg_.glm5.kda;
	const uint32_t W = kp.width(), K = kp.conv_kernel;
	struct Slot {
		const TensorView *src;
		TensorView *dst;
	};
	const Slot views[] = {
		{a.q, &lw.attn_q},    {a.k, &lw.attn_k},    {a.v, &lw.attn_v},
		{a.f_a, &lw.kda_f_a}, {a.f_b, &lw.kda_f_b}, {a.g_a, &lw.kda_g_a},
		{a.g_b, &lw.kda_g_b}, {a.b, &lw.kda_b},     {a.output, &lw.attn_output},
	};
	for (const Slot &s : views) {
		const TensorView *mv = materialize_view(store, s.src);
		if (!mv)
			return -EIO;
		*s.dst = *mv;
	}
	int rc = 0;
	if ((rc = load_f32_vec(store, a.a_log, lw.kda_a_log)) != 0 ||
	    (rc = load_f32_vec(store, a.dt_bias, lw.kda_dt_bias)) != 0 ||
	    (rc = load_f32_vec(store, a.o_norm, lw.kda_o_norm)) != 0)
		return rc;
	if (lw.kda_a_log.size() != kp.num_heads || lw.kda_dt_bias.size() != W ||
	    lw.kda_o_norm.size() != kp.head_dim)
		return -EINVAL;

	std::vector<uint8_t> scratch;
	lw.kda_conv.clear();
	if (a.fused_conv) {
		if ((rc = load_conv1d_f32_from_store(&store, a.conv, K, 3u * W, scratch,
		                                     lw.kda_conv)) != 0)
			return rc;
	} else {
		const TensorView *convs[3] = {a.q_conv, a.k_conv, a.v_conv};
		for (const TensorView *cv : convs) {
			std::vector<float> part;
			if ((rc = load_conv1d_f32_from_store(&store, cv, K, W, scratch, part)) != 0)
				return rc;
			lw.kda_conv.insert(lw.kda_conv.end(), part.begin(), part.end());
		}
	}
	return lw.kda_conv.size() == static_cast<size_t>(3u) * W * K ? 0 : -EINVAL;
}

int CpuRefBackend::run_kda_attention(const CpuLayerWeights &lw, CpuLayerState &st,
                                     const float *x_norm, uint32_t n_tokens, float *out_proj,
                                     bool record_history) const
{
	const KdaParams &kp = cfg_.glm5.kda;
	const uint32_t W = kp.width(), H = kp.num_heads, hd = kp.head_dim, K = kp.conv_kernel;
	const size_t hist = kp.conv_hist();
	const RecurrentStateFormat s_fmt = state_coord_.live_state_format();
	const size_t s_elems = kp.delta_state_elems();
	if (st.conv_state.size() != kp.conv_state_elems() ||
	    st.delta_s.size() != recurrent_state_bytes(s_fmt, s_elems))
		return -EINVAL;

	std::vector<float> raw[3];
	const TensorView *proj[3] = {&lw.attn_q, &lw.attn_k, &lw.attn_v};
	for (int s = 0; s < 3; s++) {
		raw[s].resize(static_cast<size_t>(n_tokens) * W);
		matmul(x_norm, n_tokens, *proj[s], nullptr, raw[s].data());
	}
	std::vector<float> f_low(static_cast<size_t>(n_tokens) * hd),
		g_low(static_cast<size_t>(n_tokens) * hd);
	std::vector<float> f_raw(static_cast<size_t>(n_tokens) * W),
		g_raw(static_cast<size_t>(n_tokens) * W);
	std::vector<float> b_raw(static_cast<size_t>(n_tokens) * H);
	matmul(x_norm, n_tokens, lw.kda_f_a, nullptr, f_low.data());
	matmul(f_low.data(), n_tokens, lw.kda_f_b, nullptr, f_raw.data());
	matmul(x_norm, n_tokens, lw.kda_g_a, nullptr, g_low.data());
	matmul(g_low.data(), n_tokens, lw.kda_g_b, nullptr, g_raw.data());
	matmul(x_norm, n_tokens, lw.kda_b, nullptr, b_raw.data());

	std::vector<float> g_log(static_cast<size_t>(n_tokens) * W),
		beta(static_cast<size_t>(n_tokens) * H);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		for (uint32_t h = 0u; h < H; h++) {
			for (uint32_t d = 0u; d < hd; d++) {
				const size_t i = static_cast<size_t>(t) * W +
				                 static_cast<size_t>(h) * hd + d;
				g_log[i] = kda_log_decay(
					f_raw[i], lw.kda_dt_bias[static_cast<size_t>(h) * hd + d],
					lw.kda_a_log[h], kp.gate_lower_bound);
			}
			beta[static_cast<size_t>(t) * H + h] =
				sigmoid_f32(b_raw[static_cast<size_t>(t) * H + h]);
		}
	}

	auto conv_stream = [&](uint32_t s, uint32_t n, const float *x, float *out) {
		kda_conv_silu_cpu(lw.kda_conv.data() + static_cast<size_t>(s) * W * K, K, W, n, x,
		                  st.conv_state.data() + static_cast<size_t>(s) * W * hist, out);
	};
	const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
	std::vector<float> y(static_cast<size_t>(n_tokens) * W);

	const bool s_is_bf16 = (s_fmt == RecurrentStateFormat::Bf16);
	std::vector<float> s_f32_buf;
	float *s_ptr = nullptr;
	if (s_is_bf16) {
		s_f32_buf.resize(s_elems);
		convert_recurrent_state(RecurrentStateFormat::Bf16, st.delta_s.data(),
		                        RecurrentStateFormat::Fp32,
		                        reinterpret_cast<uint8_t *>(s_f32_buf.data()), s_elems);
		s_ptr = s_f32_buf.data();
	} else {
		s_ptr = reinterpret_cast<float *>(st.delta_s.data());
	}

	if (n_tokens >= kMlaDecompressMinTokens && !record_history) {
		std::vector<float> q(static_cast<size_t>(n_tokens) * W), k(q.size()), v(q.size());
		conv_stream(0u, n_tokens, raw[0].data(), q.data());
		conv_stream(1u, n_tokens, raw[1].data(), k.data());
		conv_stream(2u, n_tokens, raw[2].data(), v.data());
		for (uint32_t t = 0u; t < n_tokens; t++) {
			kda_l2norm_heads_cpu(q.data() + static_cast<size_t>(t) * W, H, hd, 1e-6f,
			                     q_scale);
			kda_l2norm_heads_cpu(k.data() + static_cast<size_t>(t) * W, H, hd, 1e-6f,
			                     1.0f);
		}
		kda_chunk_wy_ref_cpu(kKdaChunkSize, q.data(), k.data(), v.data(), g_log.data(),
		                     beta.data(), s_ptr, y.data(), n_tokens, H, hd);
		if (s_is_bf16) {
			convert_recurrent_state(RecurrentStateFormat::Fp32,
			                        reinterpret_cast<const uint8_t *>(s_f32_buf.data()),
			                        RecurrentStateFormat::Bf16, st.delta_s.data(),
			                        s_elems);
		}
	} else {
		std::vector<float> q(W), k(W), v(W);
		for (uint32_t t = 0u; t < n_tokens; t++) {
			conv_stream(0u, 1u, raw[0].data() + static_cast<size_t>(t) * W, q.data());
			conv_stream(1u, 1u, raw[1].data() + static_cast<size_t>(t) * W, k.data());
			conv_stream(2u, 1u, raw[2].data() + static_cast<size_t>(t) * W, v.data());
			kda_l2norm_heads_cpu(q.data(), H, hd, 1e-6f, q_scale);
			kda_l2norm_heads_cpu(k.data(), H, hd, 1e-6f, 1.0f);
			kda_step_ref_cpu(q.data(), k.data(), v.data(),
			                 g_log.data() + static_cast<size_t>(t) * W,
			                 beta.data() + static_cast<size_t>(t) * H, s_ptr,
			                 y.data() + static_cast<size_t>(t) * W, H, hd);
			if (s_is_bf16) {
				convert_recurrent_state(
					RecurrentStateFormat::Fp32,
					reinterpret_cast<const uint8_t *>(s_f32_buf.data()),
					RecurrentStateFormat::Bf16, st.delta_s.data(), s_elems);
				if (t + 1u < n_tokens) {
					convert_recurrent_state(
						RecurrentStateFormat::Bf16, st.delta_s.data(),
						RecurrentStateFormat::Fp32,
						reinterpret_cast<uint8_t *>(s_f32_buf.data()),
						s_elems);
				}
			}
			if (record_history) {
				const uint32_t slot = st.hist_ssm_cursor;
				if (slot < st.hist_conv_state.size()) {
					st.hist_conv_state[slot] = st.conv_state;
					st.hist_delta_s[slot] = st.delta_s;
				}
				st.hist_ssm_cursor = slot + 1u;
			}
		}
	}
	std::vector<float> gated(static_cast<size_t>(n_tokens) * W);
	for (uint32_t t = 0u; t < n_tokens; t++)
		kda_output_gate_cpu(y.data() + static_cast<size_t>(t) * W,
		                    g_raw.data() + static_cast<size_t>(t) * W, lw.kda_o_norm.data(),
		                    cfg_.rms_eps, H, hd, gated.data() + static_cast<size_t>(t) * W);
	matmul(gated.data(), n_tokens, lw.attn_output, nullptr, out_proj);
	return 0;
}

int CpuRefBackend::run_linear_attention(const CpuLayerWeights &lw, CpuLayerState &st,
                                        const float *x_norm, uint32_t n_tokens, float *out_proj,
                                        bool record_history) const
{
	const uint32_t qkv_dim = cfg_.ssm_qkv_dim;
	const uint32_t inner_dim = cfg_.ssm_inner_dim;
	const uint32_t k_heads = cfg_.ssm_key_heads;
	const uint32_t v_heads = cfg_.ssm_val_heads;
	const uint32_t k_dim = cfg_.ssm_key_dim;
	const uint32_t v_dim = cfg_.ssm_val_dim;
	const uint32_t conv_k = cfg_.ssm_conv_kernel;
	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint32_t qk_total = k_heads * k_dim;
	const float q_scale = 1.0f / std::sqrtf(static_cast<float>(k_dim));

	std::vector<float> qkv_all(static_cast<size_t>(n_tokens) * qkv_dim);
	std::vector<float> z_all(static_cast<size_t>(n_tokens) * inner_dim);
	std::vector<float> a_all(static_cast<size_t>(n_tokens) * v_heads);
	std::vector<float> b_all(static_cast<size_t>(n_tokens) * v_heads);

	if (lw.has_fused_qkvz) {
		matmul_split_pair(x_norm, n_tokens, lw.attn_qkvz, qkv_dim, inner_dim,
		                  qkv_all.data(), z_all.data());
	} else {
		matmul(x_norm, n_tokens, lw.attn_qkv, nullptr, qkv_all.data());
		matmul(x_norm, n_tokens, lw.attn_gate, nullptr, z_all.data());
	}
	if (lw.has_fused_ba) {
		matmul_split_pair(x_norm, n_tokens, lw.ssm_ba, v_heads, v_heads, b_all.data(),
		                  a_all.data());
	} else {
		matmul(x_norm, n_tokens, lw.ssm_alpha, nullptr, a_all.data());
		matmul(x_norm, n_tokens, lw.ssm_beta, nullptr, b_all.data());
	}

	std::vector<float> qkv_conv(qkv_dim);
	std::vector<float> delta(v_dim);
	std::vector<float> y_head(v_dim);
	std::vector<float> y_out(static_cast<size_t>(n_tokens) * inner_dim);

	for (uint32_t t = 0; t < n_tokens; t++) {
		const float *qkv_t = qkv_all.data() + static_cast<size_t>(t) * qkv_dim;
		const float *z_t = z_all.data() + static_cast<size_t>(t) * inner_dim;
		const float *a_t = a_all.data() + static_cast<size_t>(t) * v_heads;
		const float *b_t = b_all.data() + static_cast<size_t>(t) * v_heads;

		/* 1. Depthwise causal conv1d + rolling state update + SiLU */
		for (uint32_t c = 0; c < qkv_dim; c++) {
			const float *wc = lw.ssm_conv1d_w.data() + static_cast<size_t>(c) * conv_k;
			float acc = 0.0f;
			if (conv_hist > 0u) {
				float *cs =
					st.conv_state.data() + static_cast<size_t>(c) * conv_hist;
				for (uint32_t m = 0; m < conv_hist; m++)
					acc += cs[m] * wc[m];
				acc += qkv_t[c] * wc[conv_hist];
				for (uint32_t m = 0; m + 1u < conv_hist; m++)
					cs[m] = cs[m + 1u];
				cs[conv_hist - 1u] = qkv_t[c];
			} else {
				acc = qkv_t[c] * wc[0];
			}
			qkv_conv[c] = silu_f32(acc);
		}

		/* 2 & 3. Split Q, K, V and L2-normalize Q, K (scale Q by 1/sqrt(k_dim)) */
		float *q_ptr = qkv_conv.data();
		float *k_ptr = qkv_conv.data() + qk_total;
		const float *v_ptr = qkv_conv.data() + 2u * qk_total;

		for (uint32_t kh = 0; kh < k_heads; kh++) {
			float *qh = q_ptr + static_cast<size_t>(kh) * k_dim;
			float *kh_p = k_ptr + static_cast<size_t>(kh) * k_dim;

			float q_ss = 0.0f;
			float k_ss = 0.0f;
			for (uint32_t i = 0; i < k_dim; i++) {
				q_ss += qh[i] * qh[i];
				k_ss += kh_p[i] * kh_p[i];
			}
			const float q_inv = q_scale / std::sqrtf(q_ss + 1e-6f);
			const float k_inv = 1.0f / std::sqrtf(k_ss + 1e-6f);
			for (uint32_t i = 0; i < k_dim; i++) {
				qh[i] *= q_inv;
				kh_p[i] *= k_inv;
			}
		}

		/* 4. Per-head Gated DeltaNet recurrent update + gated RMSNorm */
		const RecurrentStateFormat s_fmt = state_coord_.live_state_format();
		const bool s_is_bf16 = (s_fmt == RecurrentStateFormat::Bf16);
		const size_t s_head_elems = static_cast<size_t>(k_dim) * v_dim;
		std::vector<float> s_head_f32;
		if (s_is_bf16)
			s_head_f32.resize(s_head_elems);

		for (uint32_t vh = 0; vh < v_heads; vh++) {
			const uint32_t kh_rep =
				(k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
			const uint32_t kh = (k_heads > 0u) ? (cfg_.ssm_v_head_interleaved
			                                              ? ((vh / kh_rep) % k_heads)
			                                              : (vh % k_heads))
			                                   : 0u;
			const float *qh = q_ptr + static_cast<size_t>(kh) * k_dim;
			const float *kh_p = k_ptr + static_cast<size_t>(kh) * k_dim;
			const float *vh_p = v_ptr + static_cast<size_t>(vh) * v_dim;

			const float a_in = a_t[vh] + lw.ssm_dt_bias[vh];
			const float sp = (a_in > 20.0f) ? a_in : std::log1pf(std::expf(a_in));
			const float decay = std::expf(lw.ssm_a[vh] * sp);
			const float beta = sigmoid_f32(b_t[vh]);

			float *S = nullptr;
			uint8_t *s_raw_head = st.delta_s.data() +
			                      recurrent_state_bytes(s_fmt, static_cast<size_t>(vh) *
			                                                           s_head_elems);
			if (s_is_bf16) {
				convert_recurrent_state(
					RecurrentStateFormat::Bf16, s_raw_head,
					RecurrentStateFormat::Fp32,
					reinterpret_cast<uint8_t *>(s_head_f32.data()),
					s_head_elems);
				S = s_head_f32.data();
			} else {
				S = reinterpret_cast<float *>(s_raw_head);
			}

			for (size_t idx = 0; idx < s_head_elems; idx++)
				S[idx] *= decay;

			for (uint32_t j = 0; j < v_dim; j++) {
				float s = 0.0f;
				for (uint32_t i = 0; i < k_dim; i++)
					s += S[static_cast<size_t>(i) * v_dim + j] * kh_p[i];
				delta[j] = beta * (vh_p[j] - s);
			}

			for (uint32_t i = 0; i < k_dim; i++) {
				const float ki = kh_p[i];
				float *Si = S + static_cast<size_t>(i) * v_dim;
				for (uint32_t j = 0; j < v_dim; j++)
					Si[j] += ki * delta[j];
			}

			for (uint32_t j = 0; j < v_dim; j++) {
				float s = 0.0f;
				for (uint32_t i = 0; i < k_dim; i++)
					s += S[static_cast<size_t>(i) * v_dim + j] * qh[i];
				y_head[j] = s;
			}

			if (s_is_bf16) {
				convert_recurrent_state(
					RecurrentStateFormat::Fp32,
					reinterpret_cast<const uint8_t *>(s_head_f32.data()),
					RecurrentStateFormat::Bf16, s_raw_head, s_head_elems);
			}

			float *yo = y_out.data() + static_cast<size_t>(t) * inner_dim +
			            static_cast<size_t>(vh) * v_dim;
			rmsnorm_vec(y_head.data(), lw.ssm_norm_w.data(), yo, v_dim, cfg_.rms_eps);
			const float *zh = z_t + static_cast<size_t>(vh) * v_dim;
			if (cfg_.ssm_gate_sigmoid) {
				for (uint32_t j = 0; j < v_dim; j++)
					yo[j] *= sigmoid_f32(zh[j]);
			} else {
				for (uint32_t j = 0; j < v_dim; j++)
					yo[j] *= silu_f32(zh[j]);
			}
		}

		/* Save post-token recurrent snapshot into history ring */
		if (record_history) {
			const uint32_t slot = st.hist_ssm_cursor;
			if (slot < st.hist_conv_state.size()) {
				st.hist_conv_state[slot] = st.conv_state;
				st.hist_delta_s[slot] = st.delta_s;
			}
			st.hist_ssm_cursor = slot + 1u;
		}
	}
	matmul(y_out.data(), n_tokens, lw.ssm_out, nullptr, out_proj);
	return 0;
}

int CpuRefBackend::run_mamba2_layer(const CpuLayerWeights &lw, CpuLayerState &st,
                                    const float *x_norm, uint32_t n_tokens, float *out_proj,
                                    bool record_history) const
{
	const uint32_t d_inner = cfg_.ssm_inner_dim;
	const uint32_t n_heads = cfg_.ssm_val_heads;
	const uint32_t head_dim = cfg_.ssm_val_dim;
	const uint32_t n_groups = cfg_.ssm_key_heads;
	const uint32_t d_state = cfg_.ssm_key_dim;
	const uint32_t d_conv_in = cfg_.ssm_qkv_dim;
	const uint32_t conv_k = cfg_.ssm_conv_kernel;
	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint32_t in_proj_dim = d_inner + d_conv_in + n_heads;
	const uint32_t h_per_g = (n_groups > 0u) ? (n_heads / n_groups) : 1u;
	const uint32_t norm_groups = cfg_.effective_ssm_norm_groups();
	const uint32_t group_size = (norm_groups > 0u) ? (d_inner / norm_groups) : d_inner;
	const float norm_eps = cfg_.effective_ssm_norm_eps();
	const float dt_min = cfg_.ssm_dt_min;
	const float dt_max = cfg_.ssm_dt_max;
	const bool has_cbias = (lw.ssm_conv1d_bias.size() == d_conv_in);

	std::vector<float> proj(static_cast<size_t>(n_tokens) * in_proj_dim);
	matmul(x_norm, n_tokens, lw.ssm_in, lw.ssm_in_bias.empty() ? nullptr : &lw.ssm_in_bias,
	       proj.data());

	std::vector<float> xbc_conv(d_conv_in);
	std::vector<float> y_step(d_inner);
	std::vector<float> y_out(static_cast<size_t>(n_tokens) * d_inner);

	const RecurrentStateFormat s_fmt = state_coord_.live_state_format();
	const bool s_is_bf16 = (s_fmt == RecurrentStateFormat::Bf16);
	const size_t s_h_elems = static_cast<size_t>(head_dim) * d_state;
	std::vector<float> s_head_f32;
	if (s_is_bf16)
		s_head_f32.resize(s_h_elems);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *pt = proj.data() + static_cast<size_t>(t) * in_proj_dim;
		const float *z_t = pt;
		const float *xbc_t = pt + d_inner;
		const float *dt_raw = xbc_t + d_conv_in;

		/* 1. Depthwise causal conv1d + rolling state update + SiLU */
		for (uint32_t c = 0u; c < d_conv_in; c++) {
			const float *wc = lw.ssm_conv1d_w.data() + static_cast<size_t>(c) * conv_k;
			float acc = has_cbias ? lw.ssm_conv1d_bias[c] : 0.0f;
			if (conv_hist > 0u) {
				float *cs =
					st.conv_state.data() + static_cast<size_t>(c) * conv_hist;
				for (uint32_t m = 0u; m < conv_hist; m++)
					acc += cs[m] * wc[m];
				acc += xbc_t[c] * wc[conv_hist];
				for (uint32_t m = 0u; m + 1u < conv_hist; m++)
					cs[m] = cs[m + 1u];
				cs[conv_hist - 1u] = xbc_t[c];
			} else {
				acc += xbc_t[c] * wc[0];
			}
			xbc_conv[c] = silu_f32(acc);
		}

		const float *x_all = xbc_conv.data();
		const float *B_all = xbc_conv.data() + d_inner;
		const float *C_all = B_all + static_cast<size_t>(n_groups) * d_state;

		/* 2. Per-head scalar-decay state-space recurrence */
		for (uint32_t h = 0u; h < n_heads; h++) {
			const uint32_t g = (h_per_g > 0u) ? (h / h_per_g) : 0u;
			const float *x_h = x_all + static_cast<size_t>(h) * head_dim;
			const float *B_g = B_all + static_cast<size_t>(g) * d_state;
			const float *C_g = C_all + static_cast<size_t>(g) * d_state;
			float *y_h = y_step.data() + static_cast<size_t>(h) * head_dim;

			const float dt_in = dt_raw[h] + lw.ssm_dt_bias[h];
			float dt = (dt_in > 20.0f) ? dt_in : std::log1pf(std::expf(dt_in));
			if (dt < dt_min)
				dt = dt_min;
			if (dt_max > 0.0f && dt > dt_max)
				dt = dt_max;
			const float dA = std::expf(dt * lw.ssm_a[h]);
			const float D_h = lw.ssm_d[h];

			float *S = nullptr;
			uint8_t *s_raw_head =
				st.delta_s.data() +
				recurrent_state_bytes(s_fmt, static_cast<size_t>(h) * s_h_elems);
			if (s_is_bf16) {
				convert_recurrent_state(
					RecurrentStateFormat::Bf16, s_raw_head,
					RecurrentStateFormat::Fp32,
					reinterpret_cast<uint8_t *>(s_head_f32.data()), s_h_elems);
				S = s_head_f32.data();
			} else {
				S = reinterpret_cast<float *>(s_raw_head);
			}

			for (uint32_t di = 0u; di < head_dim; di++) {
				const float x_d = x_h[di];
				const float dt_x = dt * x_d;
				float *Srow = S + static_cast<size_t>(di) * d_state;
				float acc = 0.0f;
				for (uint32_t n = 0u; n < d_state; n++) {
					const float sn = dA * Srow[n] + dt_x * B_g[n];
					Srow[n] = sn;
					acc += sn * C_g[n];
				}
				y_h[di] = acc + D_h * x_d;
			}

			if (s_is_bf16) {
				convert_recurrent_state(
					RecurrentStateFormat::Fp32,
					reinterpret_cast<const uint8_t *>(s_head_f32.data()),
					RecurrentStateFormat::Bf16, s_raw_head, s_h_elems);
			}
		}

		/* 3. Post-gate grouped RMSNorm: rmsnorm_grouped(y * silu(z)) * ssm_norm_w */
		float *yo_t = y_out.data() + static_cast<size_t>(t) * d_inner;
		for (uint32_t i = 0u; i < d_inner; i++)
			yo_t[i] = y_step[i] * silu_f32(z_t[i]);
		for (uint32_t grp = 0u; grp < norm_groups; grp++) {
			const size_t base = static_cast<size_t>(grp) * group_size;
			float ss = 0.0f;
			for (uint32_t j = 0u; j < group_size; j++)
				ss += yo_t[base + j] * yo_t[base + j];
			const float inv =
				1.0f / std::sqrtf(ss / static_cast<float>(group_size) + norm_eps);
			for (uint32_t j = 0u; j < group_size; j++)
				yo_t[base + j] = yo_t[base + j] * inv * lw.ssm_norm_w[base + j];
		}

		/* Save post-token recurrent snapshot into history ring */
		if (record_history) {
			const uint32_t slot = st.hist_ssm_cursor;
			if (slot < st.hist_conv_state.size()) {
				st.hist_conv_state[slot] = st.conv_state;
				st.hist_delta_s[slot] = st.delta_s;
			}
			st.hist_ssm_cursor = slot + 1u;
		}
	}

	matmul(y_out.data(), n_tokens, lw.ssm_out,
	       lw.ssm_out_bias.empty() ? nullptr : &lw.ssm_out_bias, out_proj);
	return 0;
}

int CpuRefBackend::run_shortconv_layer(const CpuLayerWeights &lw, CpuLayerState &st,
                                       const float *x_norm, uint32_t n_tokens, float *out_proj,
                                       bool record_history) const
{
	const uint32_t d = cfg_.d_model;
	const uint32_t conv_k = cfg_.shortconv_l_cache;
	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const bool has_cbias = (lw.shortconv_conv_bias.size() == d);

	std::vector<float> bcx(static_cast<size_t>(n_tokens) * 3u * d);
	matmul(x_norm, n_tokens, lw.shortconv_in,
	       lw.shortconv_in_bias.empty() ? nullptr : &lw.shortconv_in_bias, bcx.data());

	std::vector<float> y_out(static_cast<size_t>(n_tokens) * d);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const float *row = bcx.data() + static_cast<size_t>(t) * 3u * d;
		const float *B_t = row;
		const float *C_t = row + d;
		const float *x_t = row + 2u * d;
		float *yo_t = y_out.data() + static_cast<size_t>(t) * d;

		for (uint32_t c = 0u; c < d; c++) {
			const float bx = B_t[c] * x_t[c];
			const float *wc =
				lw.shortconv_conv_w.data() + static_cast<size_t>(c) * conv_k;
			float acc = has_cbias ? lw.shortconv_conv_bias[c] : 0.0f;
			if (conv_hist > 0u) {
				float *cs =
					st.conv_state.data() + static_cast<size_t>(c) * conv_hist;
				for (uint32_t m = 0u; m < conv_hist; m++)
					acc += cs[m] * wc[m];
				acc += bx * wc[conv_hist];
				for (uint32_t m = 0u; m + 1u < conv_hist; m++)
					cs[m] = cs[m + 1u];
				cs[conv_hist - 1u] = bx;
			} else {
				acc += bx * wc[0];
			}
			yo_t[c] = C_t[c] * acc;
		}

		if (record_history) {
			const uint32_t slot = st.hist_ssm_cursor;
			if (slot < st.hist_conv_state.size()) {
				st.hist_conv_state[slot] = st.conv_state;
				st.hist_delta_s[slot] = st.delta_s;
			}
			st.hist_ssm_cursor = slot + 1u;
		}
	}

	matmul(y_out.data(), n_tokens, lw.shortconv_out,
	       lw.shortconv_out_bias.empty() ? nullptr : &lw.shortconv_out_bias, out_proj);
	return 0;
}

} /* namespace cinder::cpu_internal */
