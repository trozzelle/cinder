/*
 * Cinder: kernels/hip/models/qwen4_ple_ops.hip
 *
 * Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) kernels for HIP/CUDA.
 */
#ifndef CINDER_HIP_QWEN4_PLE_OPS_HIP
#define CINDER_HIP_QWEN4_PLE_OPS_HIP

#include "hip/core/hip_common.hip"

/* -------------------------------------------------------------------------- */
/* 13. Qwen4Exp PLE (Per-Layer N-Gram Hash Embeddings) Kernels                */
/* -------------------------------------------------------------------------- */

/*
 * ple_gate_value:
 *   Grid: (hc_mult * n_groups, n_tokens, 1), Block: (<= 256, 1, 1)
 */
extern "C" __global__ __launch_bounds__(256) void ple_gate_value(const float *ple_key,
					  const float *ple_val,
					  const float *hidden,
					  const float *k_norm_w,
					  const float *h_norm_w,
					  float       *gated_out,
					  uint32_t     n_tokens,
					  uint32_t     hc_mult,
					  uint32_t     d_model,
					  uint32_t     n_groups,
					  uint32_t     key_streams,
					  uint32_t     has_k_norm,
					  uint32_t     has_h_norm,
					  uint32_t     k_norm_per_stream,
					  uint32_t     h_norm_per_stream,
					  float        eps)
{
	const uint32_t cg      = blockIdx.x;
	const uint32_t t       = blockIdx.y;
	const uint32_t tid     = threadIdx.x;
	const uint32_t tg_size = blockDim.x;
	const uint32_t warp    = tid >> 5;
	const uint32_t lane    = tid & 31u;
	const uint32_t n_warps = tg_size >> 5;

	if (cg >= hc_mult * n_groups || t >= n_tokens)
		return;

	const uint32_t c         = cg / n_groups;
	const uint32_t g         = cg % n_groups;
	const uint32_t group_dim = d_model / n_groups;
	const uint32_t key_c     = (key_streams > 1u) ? c : 0u;

	const uint64_t g_off = static_cast<uint64_t>(g) * static_cast<uint64_t>(group_dim);
	const float *kv = ple_key + (static_cast<uint64_t>(t) * key_streams + key_c) * d_model + g_off;
	const float *hv = hidden  + (static_cast<uint64_t>(t) * hc_mult     + c)     * d_model + g_off;
	const float *vv = ple_val +  static_cast<uint64_t>(t) * d_model + g_off;
	float       *dv = gated_out + (static_cast<uint64_t>(t) * hc_mult   + c)     * d_model + g_off;

	__shared__ float sh_k[32];
	__shared__ float sh_h[32];
	__shared__ float sh_dot[32];

	float k_ss = 0.0f;
	float h_ss = 0.0f;
	for (uint32_t i = tid; i < group_dim; i += tg_size) {
		const float kf = kv[i];
		const float hf = hv[i];
		k_ss = fmaf(kf, kf, k_ss);
		h_ss = fmaf(hf, hf, h_ss);
	}
	k_ss = wave32_sum(k_ss);
	h_ss = wave32_sum(h_ss);
	if (lane == 0u) {
		sh_k[warp] = k_ss;
		sh_h[warp] = h_ss;
	}
	__syncthreads();

	if (warp == 0u) {
		float vk = (lane < n_warps) ? sh_k[lane] : 0.0f;
		float vh = (lane < n_warps) ? sh_h[lane] : 0.0f;
		vk = wave32_sum(vk);
		vh = wave32_sum(vh);
		if (lane == 0u) {
			sh_k[0] = rsqrtf(vk / static_cast<float>(group_dim) + eps);
			sh_h[0] = rsqrtf(vh / static_cast<float>(group_dim) + eps);
		}
	}
	__syncthreads();

	const float k_inv = sh_k[0];
	const float h_inv = sh_h[0];
	const uint64_t kn_base = (k_norm_per_stream != 0u ? static_cast<uint64_t>(c) * d_model : 0ull) + g_off;
	const uint64_t hn_base = (h_norm_per_stream != 0u ? static_cast<uint64_t>(c) * d_model : 0ull) + g_off;

	float dot_kh = 0.0f;
	for (uint32_t i = tid; i < group_dim; i += tg_size) {
		float kn = kv[i] * k_inv;
		float hn = hv[i] * h_inv;
		if (has_k_norm != 0u)
			kn *= k_norm_w[kn_base + i];
		if (has_h_norm != 0u)
			hn *= h_norm_w[hn_base + i];
		dot_kh = fmaf(kn, hn, dot_kh);
	}
	dot_kh = wave32_sum(dot_kh);
	if (lane == 0u)
		sh_dot[warp] = dot_kh;
	__syncthreads();

	if (warp == 0u) {
		float vd = (lane < n_warps) ? sh_dot[lane] : 0.0f;
		vd = wave32_sum(vd);
		if (lane == 0u) {
			const float z = vd * rsqrtf(static_cast<float>(group_dim));
			const float sgn = (z > 0.0f) ? 1.0f : ((z < 0.0f) ? -1.0f : 0.0f);
			sh_dot[0] = sigmoid_f32(sgn * sqrtf(fmaxf(fabsf(z), 1e-6f)));
		}
	}
	__syncthreads();

	const float gate = sh_dot[0];
	for (uint32_t i = tid; i < group_dim; i += tg_size)
		dv[i] = vv[i] * gate;
}

extern "C" __global__ __launch_bounds__(256) void ple_dilated_conv1d_silu(const float *x_in,
						   const float *conv_w,
						   float       *conv_state,
						   float       *x_out,
						   float       *hist_ple_conv,
						   uint32_t     n_tokens,
						   uint32_t     channels,
						   uint32_t     conv_k,
						   uint32_t     dilation,
						   uint32_t     record_history,
						   uint32_t     max_hist_slots,
						   uint32_t     hist_slot_offset)
{
	const uint32_t ch = blockIdx.x * blockDim.x + threadIdx.x;
	if (ch >= channels)
		return;

	const uint32_t dil         = (dilation > 0u) ? dilation : 1u;
	const uint32_t hist_len    = (conv_k > 1u) ? ((conv_k - 1u) * dil) : 0u;
	const uint64_t slot_stride = static_cast<uint64_t>(channels) * static_cast<uint64_t>(hist_len);
	const float   *wc          = conv_w + static_cast<uint64_t>(ch) * static_cast<uint64_t>(conv_k);
	float         *cs          = conv_state + static_cast<uint64_t>(ch) * static_cast<uint64_t>(hist_len);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		const uint64_t idx   = static_cast<uint64_t>(t) * static_cast<uint64_t>(channels) + ch;
		const float    x_cur = x_in[idx];
		float acc = 0.0f;
		if (hist_len > 0u) {
			for (uint32_t m = 0u; m + 1u < conv_k; m++)
				acc = fmaf(cs[m * dil], wc[m], acc);
			acc = fmaf(x_cur, wc[conv_k - 1u], acc);
			for (uint32_t i = 0u; i + 1u < hist_len; i++)
				cs[i] = cs[i + 1u];
			cs[hist_len - 1u] = x_cur;
			const uint32_t slot = hist_slot_offset + t;
			if (record_history != 0u && slot < max_hist_slots) {
				float *hs = hist_ple_conv + static_cast<uint64_t>(slot) * slot_stride +
					    static_cast<uint64_t>(ch) * static_cast<uint64_t>(hist_len);
				for (uint32_t i = 0u; i < hist_len; i++)
					hs[i] = cs[i];
			}
		} else {
			acc = x_cur * wc[0];
		}
		x_out[idx] = silu_f32(acc);
	}
}

extern "C" __global__ __launch_bounds__(256) void ple_add_residual(float       *hidden,
					    const float *gated,
					    const float *conv_out,
					    uint32_t     n_tokens,
					    uint32_t     hc_mult,
					    uint32_t     d_model,
					    uint32_t     conv_streams)
{
	const uint32_t gid   = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t total = n_tokens * hc_mult * d_model;
	if (gid >= total)
		return;

	const uint32_t d  = gid % d_model;
	const uint32_t tc = gid / d_model;
	const uint32_t t  = tc / hc_mult;
	const uint64_t c_idx = (conv_streams > 1u)
			       ? static_cast<uint64_t>(gid)
			       : (static_cast<uint64_t>(t) * static_cast<uint64_t>(d_model) + d);
	hidden[gid] += gated[gid] + conv_out[c_idx];
}

#endif /* CINDER_HIP_QWEN4_PLE_OPS_HIP */
