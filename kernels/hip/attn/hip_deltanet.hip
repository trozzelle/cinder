/*
 * Cinder: kernels/hip/attn/hip_deltanet.hip
 *
 * Gated DeltaNet Conv1d + SiLU and token-by-token recurrence kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_DELTANET_HIP
#define CINDER_HIP_DELTANET_HIP

#include "hip/core/hip_common.hip"

/* 8. Gated DeltaNet: Conv1d + Recurrence + History                           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void deltanet_conv1d_silu(const float *qkv_in,
						const float *conv_w,
						float       *conv_state,
						float       *qkv_out,
						float       *hist_conv,
						uint32_t     n_tokens,
						uint32_t     qkv_dim,
						uint32_t     conv_k,
						uint32_t     record_history,
						uint32_t     max_hist_slots,
						uint32_t     hist_slot_offset)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= qkv_dim)
		return;

	const uint32_t conv_hist   = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_stride = static_cast<uint64_t>(qkv_dim) * static_cast<uint64_t>(conv_hist);
	const float   *wc          = conv_w + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_k);

	if (conv_k == 4u) {
		float *cs = conv_state + static_cast<uint64_t>(c) * 3ull;
		float s0 = cs[0];
		float s1 = cs[1];
		float s2 = cs[2];
		const float w0 = wc[0];
		const float w1 = wc[1];
		const float w2 = wc[2];
		const float w3 = wc[3];

		for (uint32_t t = 0u; t < n_tokens; t++) {
			const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
					     static_cast<uint64_t>(c);
			const float x_cur = qkv_in[idx];
			const float acc = fmaf(x_cur, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
			s0 = s1;
			s1 = s2;
			s2 = x_cur;
			qkv_out[idx] = silu_f32(acc);
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(c) * 3ull;
				hs[0] = s0;
				hs[1] = s1;
				hs[2] = s2;
			}
		}
		cs[0] = s0;
		cs[1] = s1;
		cs[2] = s2;
		return;
	}

	float *cs = conv_state + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint64_t idx = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim) +
				     static_cast<uint64_t>(c);
		const float x_cur = qkv_in[idx];
		float acc = 0.0f;
		if (conv_hist > 0u) {
			for (uint32_t m = 0u; m < conv_hist; m++)
				acc = fmaf(cs[m], wc[m], acc);
			acc = fmaf(x_cur, wc[conv_hist], acc);
			for (uint32_t m = 0u; m + 1u < conv_hist; m++)
				cs[m] = cs[m + 1u];
			cs[conv_hist - 1u] = x_cur;
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
				for (uint32_t m = 0u; m < conv_hist; m++)
					hs[m] = cs[m];
			}
		} else {
			acc = x_cur * wc[0];
		}
		qkv_out[idx] = silu_f32(acc);
	}
}

extern "C" __global__ __launch_bounds__(256) void deltanet_conv1d_silu_batched(const float    *qkv_in,
							const float    *conv_w,
							float          *conv_state,
							float          *qkv_out,
							const uint32_t *slot_ids,
							uint32_t        n_items,
							uint32_t        qkv_dim,
							uint32_t        conv_k)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_items * qkv_dim;
	if (gid >= total)
		return;

	const uint32_t t         = gid / qkv_dim;
	const uint32_t c         = gid % qkv_dim;
	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_off  = static_cast<uint64_t>(slot_ids[t]) *
				   static_cast<uint64_t>(qkv_dim) * static_cast<uint64_t>(conv_hist);
	const float   *wc        = conv_w + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_k);
	const float    x_cur     = qkv_in[gid];

	if (conv_k == 4u) {
		float *cs = conv_state + slot_off + static_cast<uint64_t>(c) * 3ull;
		const float s0 = cs[0];
		const float s1 = cs[1];
		const float s2 = cs[2];
		const float acc = fmaf(x_cur, wc[3], fmaf(s2, wc[2], fmaf(s1, wc[1], s0 * wc[0])));
		cs[0] = s1;
		cs[1] = s2;
		cs[2] = x_cur;
		qkv_out[gid] = silu_f32(acc);
		return;
	}

	float acc = 0.0f;
	if (conv_hist > 0u) {
		float *cs = conv_state + slot_off + static_cast<uint64_t>(c) * static_cast<uint64_t>(conv_hist);
		for (uint32_t m = 0u; m < conv_hist; m++)
			acc = fmaf(cs[m], wc[m], acc);
		acc = fmaf(x_cur, wc[conv_hist], acc);
		for (uint32_t m = 0u; m + 1u < conv_hist; m++)
			cs[m] = cs[m + 1u];
		cs[conv_hist - 1u] = x_cur;
	} else {
		acc = x_cur * wc[0];
	}
	qkv_out[gid] = silu_f32(acc);
}

template <bool kSupportHistory>
__device__ __forceinline__ void deltanet_recurrence_norm_step(const float *qkv_conv,
							      const float *z_all,
							      const float *a_all,
							      const float *b_all,
							      const float *ssm_dt_bias,
							      const float *ssm_a,
							      const float *ssm_norm_w,
							      uint8_t     *delta_s_head,
							      float       *y_out,
							      uint8_t     *hist_s_head,
							      float       *q_sh,
							      float       *k_sh,
							      float       *y_sh,
							      float       *sh_red0,
							      float       *sh_red1,
							      uint32_t     t,
							      uint32_t     vh,
							      uint32_t     kh,
							      uint32_t     qkv_dim,
							      uint32_t     inner_dim,
							      uint32_t     qk_total,
							      uint32_t     v_heads,
							      uint32_t     k_dim,
							      uint32_t     v_dim,
							      float        q_scale,
							      float        rms_eps,
							      uint32_t     gate_sigmoid,
							      bool         rec,
							      uint32_t     state_is_bf16)
{
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;
	const uint32_t k_dim4  = k_dim & ~3u;

	const float *qkv_t = qkv_conv + static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_dim);
	const float *qh_in = qkv_t + static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
	const float *kh_in = qkv_t + static_cast<uint64_t>(qk_total) +
			     static_cast<uint64_t>(kh) * static_cast<uint64_t>(k_dim);
	const float *vh_in = qkv_t + static_cast<uint64_t>(2u * qk_total) +
			     static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);

	/* 1. Cooperatively load and L2-normalize Q[kh] and K[kh] */
	float q_ss = 0.0f;
	float k_ss = 0.0f;
	for (uint32_t i = tid; i < k_dim; i += tg_size) {
		const float qv = qh_in[i];
		const float kv = kh_in[i];
		q_sh[i] = qv;
		k_sh[i] = kv;
		q_ss = fmaf(qv, qv, q_ss);
		k_ss = fmaf(kv, kv, k_ss);
	}
	q_ss = wave32_sum(q_ss);
	k_ss = wave32_sum(k_ss);
	if (lane == 0u) {
		sh_red0[warp] = q_ss;
		sh_red1[warp] = k_ss;
	}
	__syncthreads();

	if (warp == 0u) {
		float vq = (lane < n_warps) ? sh_red0[lane] : 0.0f;
		float vk = (lane < n_warps) ? sh_red1[lane] : 0.0f;
		vq = wave32_sum(vq);
		vk = wave32_sum(vk);
		if (lane == 0u) {
			sh_red0[0] = q_scale * rsqrtf(vq + 1e-6f);
			sh_red1[0] = rsqrtf(vk + 1e-6f);
		}
	}
	__syncthreads();

	const float q_inv = sh_red0[0];
	const float k_inv = sh_red1[0];
	for (uint32_t i = tid; i < k_dim; i += tg_size) {
		q_sh[i] *= q_inv;
		k_sh[i] *= k_inv;
	}
	__syncthreads();

	/* 2. Per-head decay and beta scalars */
	const float a_in  = a_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
				  static_cast<uint64_t>(vh)] + ssm_dt_bias[vh];
	const float sp    = softplus_f32(a_in);
	const float decay = expf(ssm_a[vh] * sp);
	const float beta  = sigmoid_f32(b_all[static_cast<uint64_t>(t) * static_cast<uint64_t>(v_heads) +
					      static_cast<uint64_t>(vh)]);

	/* 3. State decay, prediction, rank-1 delta update, Q readout, optional history ring */
	float y_ss = 0.0f;
	const uint64_t vd = static_cast<uint64_t>(v_dim);
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		const uint64_t j_off    = static_cast<uint64_t>(j);
		float          pred_raw = 0.0f;
		uint32_t       i        = 0u;
		for (; i < k_dim4; i += 4u) {
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 0u) * vd + j_off, state_is_bf16),
					k_sh[i + 0u], pred_raw);
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 1u) * vd + j_off, state_is_bf16),
					k_sh[i + 1u], pred_raw);
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 2u) * vd + j_off, state_is_bf16),
					k_sh[i + 2u], pred_raw);
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i + 3u) * vd + j_off, state_is_bf16),
					k_sh[i + 3u], pred_raw);
		}
		for (; i < k_dim; i++)
			pred_raw = fmaf(state_load_f32(delta_s_head, static_cast<uint64_t>(i) * vd + j_off, state_is_bf16),
					k_sh[i], pred_raw);

		const float pred  = pred_raw * decay;
		const float delta = beta * (vh_in[j] - pred);
		float       y_val = 0.0f;

		i = 0u;
		for (; i < k_dim4; i += 4u) {
			const uint64_t o0  = static_cast<uint64_t>(i + 0u) * vd + j_off;
			const uint64_t o1  = static_cast<uint64_t>(i + 1u) * vd + j_off;
			const uint64_t o2  = static_cast<uint64_t>(i + 2u) * vd + j_off;
			const uint64_t o3  = static_cast<uint64_t>(i + 3u) * vd + j_off;
			const float    sn0 = fmaf(state_load_f32(delta_s_head, o0, state_is_bf16), decay, k_sh[i + 0u] * delta);
			const float    sn1 = fmaf(state_load_f32(delta_s_head, o1, state_is_bf16), decay, k_sh[i + 1u] * delta);
			const float    sn2 = fmaf(state_load_f32(delta_s_head, o2, state_is_bf16), decay, k_sh[i + 2u] * delta);
			const float    sn3 = fmaf(state_load_f32(delta_s_head, o3, state_is_bf16), decay, k_sh[i + 3u] * delta);
			state_store_f32(delta_s_head, o0, sn0, state_is_bf16);
			state_store_f32(delta_s_head, o1, sn1, state_is_bf16);
			state_store_f32(delta_s_head, o2, sn2, state_is_bf16);
			state_store_f32(delta_s_head, o3, sn3, state_is_bf16);
			if (kSupportHistory && rec) {
				state_store_f32(hist_s_head, o0, sn0, state_is_bf16);
				state_store_f32(hist_s_head, o1, sn1, state_is_bf16);
				state_store_f32(hist_s_head, o2, sn2, state_is_bf16);
				state_store_f32(hist_s_head, o3, sn3, state_is_bf16);
			}
			y_val = fmaf(sn0, q_sh[i + 0u], y_val);
			y_val = fmaf(sn1, q_sh[i + 1u], y_val);
			y_val = fmaf(sn2, q_sh[i + 2u], y_val);
			y_val = fmaf(sn3, q_sh[i + 3u], y_val);
		}
		for (; i < k_dim; i++) {
			const uint64_t oi = static_cast<uint64_t>(i) * vd + j_off;
			const float    sn = fmaf(state_load_f32(delta_s_head, oi, state_is_bf16), decay, k_sh[i] * delta);
			state_store_f32(delta_s_head, oi, sn, state_is_bf16);
			if (kSupportHistory && rec)
				state_store_f32(hist_s_head, oi, sn, state_is_bf16);
			y_val = fmaf(sn, q_sh[i], y_val);
		}
		y_sh[j] = y_val;
		y_ss = fmaf(y_val, y_val, y_ss);
	}
	/* 4. Per-head RMSNorm with ssm_norm_w and SiLU(z) or Sigmoid(z) gating */
	y_ss = wave32_sum(y_ss);
	if (lane == 0u)
		sh_red0[warp] = y_ss;
	__syncthreads();

	if (warp == 0u) {
		float vy = (lane < n_warps) ? sh_red0[lane] : 0.0f;
		vy = wave32_sum(vy);
		if (lane == 0u)
			sh_red0[0] = rsqrtf(vy / static_cast<float>(v_dim) + rms_eps);
	}
	__syncthreads();

	const float y_inv = sh_red0[0];
	const uint64_t out_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(inner_dim) +
				  static_cast<uint64_t>(vh) * static_cast<uint64_t>(v_dim);
	for (uint32_t j = tid; j < v_dim; j += tg_size) {
		const float z_val = z_all[out_base + j];
		const float g_val = (gate_sigmoid != 0u) ? sigmoid_f32(z_val) : silu_f32(z_val);
		y_out[out_base + j] = y_sh[j] * y_inv * ssm_norm_w[j] * g_val;
	}
}

extern "C" __global__ __launch_bounds__(128) void deltanet_recurrence_norm(const float *qkv_conv,
						    const float *z_all,
						    const float *a_all,
						    const float *b_all,
						    const float *ssm_dt_bias,
						    const float *ssm_a,
						    const float *ssm_norm_w,
						    uint8_t     *delta_s,
						    float       *y_out,
						    uint8_t     *hist_s,
						    uint32_t     n_tokens,
						    uint32_t     qkv_dim,
						    uint32_t     inner_dim,
						    uint32_t     k_heads,
						    uint32_t     v_heads,
						    uint32_t     k_dim,
						    uint32_t     v_dim,
						    float        rms_eps,
						    uint32_t     gate_sigmoid,
						    uint32_t     record_history,
						    uint32_t     max_hist_slots,
						    uint32_t     hist_slot_offset,
						    uint32_t     v_head_interleaved,
						    uint32_t     state_is_bf16)
{
	const uint32_t vh = blockIdx.x;
	if (vh >= v_heads)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh = sh_mem + 2u * k_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];

	const uint32_t qk_total     = k_heads * k_dim;
	const uint32_t kh_rep       = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
	const uint32_t kh           = (k_heads > 0u)
		? ((v_head_interleaved != 0u) ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
		: 0u;
	const float    q_scale      = rsqrtf(static_cast<float>(k_dim));
	const uint64_t elem_bytes   = (state_is_bf16 != 0u) ? 2ull : 4ull;
	const uint64_t head_s_bytes = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim) * elem_bytes;
	const uint64_t slot_s_bytes = static_cast<uint64_t>(v_heads) * head_s_bytes;

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint32_t slot = hist_slot_offset + t;
		const bool rec = (record_history != 0u && slot < max_hist_slots);
		uint8_t *hist_s_head = rec ? (hist_s + static_cast<uint64_t>(slot) * slot_s_bytes +
					      static_cast<uint64_t>(vh) * head_s_bytes)
					   : nullptr;

		deltanet_recurrence_norm_step<true>(
			qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
			delta_s + static_cast<uint64_t>(vh) * head_s_bytes, y_out, hist_s_head,
			q_sh, k_sh, y_sh, sh_red0, sh_red1,
			t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
			q_scale, rms_eps, gate_sigmoid, rec, state_is_bf16);
		__syncthreads();
	}
}

extern "C" __global__ __launch_bounds__(128) void deltanet_recurrence_norm_batched(const float    *qkv_conv,
							    const float    *z_all,
							    const float    *a_all,
							    const float    *b_all,
							    const float    *ssm_dt_bias,
							    const float    *ssm_a,
							    const float    *ssm_norm_w,
							    uint8_t        *delta_s,
							    float          *y_out,
							    const uint32_t *slot_ids,
							    uint32_t        n_items,
							    uint32_t        qkv_dim,
							    uint32_t        inner_dim,
							    uint32_t        k_heads,
							    uint32_t        v_heads,
							    uint32_t        k_dim,
							    uint32_t        v_dim,
							    float           rms_eps,
							    uint32_t        gate_sigmoid,
							    uint32_t        v_head_interleaved,
							    uint32_t        state_is_bf16)
{
	const uint32_t vh = blockIdx.x;
	const uint32_t t  = blockIdx.y;
	if (vh >= v_heads || t >= n_items)
		return;

	extern __shared__ float sh_mem[];
	float *q_sh = sh_mem;
	float *k_sh = sh_mem + k_dim;
	float *y_sh = sh_mem + 2u * k_dim;

	__shared__ float sh_red0[32];
	__shared__ float sh_red1[32];

	const uint32_t qk_total     = k_heads * k_dim;
	const uint32_t kh_rep       = (k_heads > 0u && v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
	const uint32_t kh           = (k_heads > 0u)
		? ((v_head_interleaved != 0u) ? ((vh / kh_rep) % k_heads) : (vh % k_heads))
		: 0u;
	const float    q_scale      = rsqrtf(static_cast<float>(k_dim));
	const uint64_t elem_bytes   = (state_is_bf16 != 0u) ? 2ull : 4ull;
	const uint64_t head_s_bytes = static_cast<uint64_t>(k_dim) * static_cast<uint64_t>(v_dim) * elem_bytes;
	const uint64_t slot_s_bytes = static_cast<uint64_t>(v_heads) * head_s_bytes;
	const uint64_t s_base_bytes = static_cast<uint64_t>(slot_ids[t]) * slot_s_bytes +
				      static_cast<uint64_t>(vh) * head_s_bytes;

	deltanet_recurrence_norm_step<false>(
		qkv_conv, z_all, a_all, b_all, ssm_dt_bias, ssm_a, ssm_norm_w,
		delta_s + s_base_bytes, y_out, nullptr, q_sh, k_sh, y_sh, sh_red0, sh_red1,
		t, vh, kh, qkv_dim, inner_dim, qk_total, v_heads, k_dim, v_dim,
		q_scale, rms_eps, gate_sigmoid, false, state_is_bf16);
}

#endif /* CINDER_HIP_DELTANET_HIP */
