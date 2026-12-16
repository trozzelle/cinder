/*
 * Cinder: engine/kernels/tts_extra_ops.hip
 *
 * AMD Radeon AI PRO R9700 (gfx1201, RDNA 4, Wave32) HIP 7 kernels for
 * SNAC 24 kHz neural audio codec decoding (engine/snac_decoder_hip.cpp) and
 * Kokoro-82M TTS synthesis (engine/kokoro_hip.cpp), included by r9700_ops.hip.
 *
 * Hardware invariants:
 *   - Zero PCIe/system atomics
 *   - Wave32 reductions exclusively via hip_common.hip helpers (wave32_sum);
 *     zero raw __shfl_down / __shfl_xor calls
 *   - No duplicated helpers from hip_common.hip or hip_wmma.hip
 *   - Trailing __syncthreads() in shared-memory reductions to prevent WAR races
 *   - Lean register/LDS footprint for 0 scratch across all gfx1201 kernels
 */
#ifndef CINDER_TTS_EXTRA_OPS_HIP
#define CINDER_TTS_EXTRA_OPS_HIP

#include "hip_common.hip"

static constexpr uint32_t KOKORO_MAX_LSTM_HIDDEN = 1024u;
static constexpr float TTS_EXTRA_PI = 3.14159265358979323846f;

/* Sum across 256 threads (8 wave32 warps); every thread receives the total. */
__device__ __forceinline__ float tts_extra_block_sum256(float v, float *sh)
{
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t warp = threadIdx.x >> 5;
	v = wave32_sum(v);
	if (lane == 0u)
		sh[warp] = v;
	__syncthreads();
	if (warp == 0u) {
		float s = (lane < 8u) ? sh[lane] : 0.0f;
		s = wave32_sum(s);
		if (lane == 0u)
			sh[0] = s;
	}
	__syncthreads();
	const float total = sh[0];
	__syncthreads();
	return total;
}

__device__ __forceinline__ float tts_extra_sigmoid_f32(float z)
{
	if (z >= 0.0f)
		return 1.0f / (1.0f + expf(-z));
	const float e = expf(z);
	return e / (1.0f + e);
}

/* -------------------------------------------------------------------------- */
/* gelu_new (tanh approximation, ALBERT hidden_act default); in-place safe    */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_gelu_new_f32(const float *in,
                                                                         float *out,
                                                                         uint64_t total_elems)
{
	constexpr float kGeluC = 0.7978845608028654f; /* sqrt(2/pi) */
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	const float x = in[gid];
	out[gid] = 0.5f * x * (1.0f + tanhf(kGeluC * (x + 0.044715f * x * x * x)));
}

/* -------------------------------------------------------------------------- */
/* General symmetric/padded Conv1d: in [groups * in_ch_per_grp, T_in] ->      */
/* out [out_ch, T_out], optional residual add                                 */
/*   Grid: (ceil(T_out / 256), out_ch, 1), Block: (256, 1, 1)                 */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_conv1d_f32(
	const float *in, const float *w, const float *b, float *out, uint32_t in_ch_per_grp,
	uint32_t out_ch, uint32_t T_in, uint32_t T_out, uint32_t ksize, uint32_t stride,
	uint32_t pad, uint32_t dilation, uint32_t groups, uint32_t add_residual)
{
	const uint32_t to = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t o = blockIdx.y;
	if (to >= T_out || o >= out_ch || groups == 0u || ksize == 0u || stride == 0u)
		return;

	const uint32_t out_per_grp = out_ch / groups;
	const uint32_t g = o / out_per_grp;
	const uint32_t ic_base = g * in_ch_per_grp;
	const float *wo = w + static_cast<uint64_t>(o) * in_ch_per_grp * ksize;

	float acc = (b != nullptr) ? b[o] : 0.0f;
	const int64_t t_start =
		static_cast<int64_t>(to) * static_cast<int64_t>(stride) - static_cast<int64_t>(pad);
	for (uint32_t ic = 0u; ic < in_ch_per_grp; ic++) {
		const float *xin = in + static_cast<uint64_t>(ic_base + ic) * T_in;
		const float *wic = wo + static_cast<uint64_t>(ic) * ksize;
		for (uint32_t k = 0u; k < ksize; k++) {
			const int64_t ti =
				t_start + static_cast<int64_t>(k) * static_cast<int64_t>(dilation);
			if (ti >= 0 && ti < static_cast<int64_t>(T_in))
				acc = fmaf(xin[ti], wic[k], acc);
		}
	}

	float *dst = out + static_cast<uint64_t>(o) * T_out + to;
	*dst = (add_residual != 0u) ? (*dst + acc) : acc;
}

/* -------------------------------------------------------------------------- */
/* General padded ConvTranspose1d (supports groups >= 1):                     */
/*   in [in_ch, T_in], w [in_ch, out_ch_per_grp, ksize] -> out [out_ch, T_out]*/
/*   Grid: (ceil(T_out / 256), groups * out_ch_per_grp, 1), Block: (256, 1, 1)*/
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_conv_transpose1d_f32(
	const float *in, const float *w, const float *b, float *out, uint32_t in_ch,
	uint32_t out_ch_per_grp, uint32_t T_in, uint32_t T_out, uint32_t ksize, uint32_t stride,
	uint32_t pad, uint32_t groups)
{
	const uint32_t t_out = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t o = blockIdx.y;
	if (groups == 0u || stride == 0u || ksize == 0u)
		return;
	const uint32_t total_out = groups * out_ch_per_grp;
	if (t_out >= T_out || o >= total_out)
		return;

	const uint32_t g = o / out_ch_per_grp;
	const uint32_t oc = o % out_ch_per_grp;
	const uint32_t in_per_grp = in_ch / groups;
	const uint32_t ic_base = g * in_per_grp;

	float acc = (b != nullptr) ? b[o] : 0.0f;
	const uint32_t u = t_out + pad;
	const uint32_t k0 = u % stride;
	for (uint32_t k = k0; k < ksize; k += stride) {
		if (k > u)
			break;
		const uint32_t t_in = (u - k) / stride;
		if (t_in >= T_in)
			continue;
		for (uint32_t ic = 0u; ic < in_per_grp; ic++) {
			const uint32_t g_ic = ic_base + ic;
			const float xv = in[static_cast<uint64_t>(g_ic) * T_in + t_in];
			const float wv =
				w[(static_cast<uint64_t>(g_ic) * out_ch_per_grp + oc) * ksize + k];
			acc = fmaf(xv, wv, acc);
		}
	}
	out[static_cast<uint64_t>(o) * T_out + t_out] = acc;
}

/* -------------------------------------------------------------------------- */
/* Snake1d (in-place safe): y = x + sin^2(alpha * x) * inv_alpha              */
/*   mode == 0 (SNAC):   inv_alpha = 1.0f / (alpha + 1e-9f)                   */
/*   mode != 0 (Kokoro): inv_alpha = (|alpha| > 1e-9f) ? 1.0f / alpha : 0.0f  */
/*   Grid: (ceil(T / 256), C, 1), Block: (256, 1, 1)                          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_snake1d_f32(const float *in,
                                                                        const float *alpha,
                                                                        float *out, uint32_t C,
                                                                        uint32_t T, uint32_t mode)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (t >= T || c >= C)
		return;

	const float a = alpha[c];
	const float inv_a =
		(mode == 0u) ? (1.0f / (a + 1e-9f)) : ((fabsf(a) > 1e-9f) ? (1.0f / a) : 0.0f);
	const uint64_t idx = static_cast<uint64_t>(c) * T + t;
	const float x = in[idx];
	const float s = sinf(a * x);
	out[idx] = x + (s * s) * inv_a;
}

/* -------------------------------------------------------------------------- */
/* LeakyReLU (in-place safe): out[i] = (in[i] < 0) ? in[i] * slope : in[i]    */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_leaky_relu_f32(const float *in,
                                                                           float *out,
                                                                           uint64_t total_elems,
                                                                           float neg_slope)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	const float v = in[gid];
	out[gid] = (v < 0.0f) ? (v * neg_slope) : v;
}

/* -------------------------------------------------------------------------- */
/* Tanh (in-place safe): out[i] = tanhf(in[i])                                */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_tanh_f32(const float *in, float *out,
                                                                     uint64_t total_elems)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	out[gid] = tanhf(in[gid]);
}

/* -------------------------------------------------------------------------- */
/* SNAC 24 kHz RVQ 7-slot unpack + 3-level codebook lookup [cb_dim, T_q]      */
/*   Grid: (ceil(4 * n_frames * cb_dim / 256), 1, 1), Block: (256, 1, 1)      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_snac_vq_embed_f32(
	const int32_t *frames_7, const float *cb0, const float *cb1, const float *cb2, float *emb0,
	float *emb1, float *emb2, uint32_t n_frames, uint32_t cb_dim)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint32_t t2_len = n_frames * 4u;
	const uint64_t total = static_cast<uint64_t>(t2_len) * cb_dim;
	if (gid >= total || cb_dim == 0u)
		return;

	const uint32_t t2 = static_cast<uint32_t>(gid / cb_dim);
	const uint32_t c = static_cast<uint32_t>(gid % cb_dim);
	const uint32_t f = t2 >> 2;
	const uint32_t sub = t2 & 3u;
	const int32_t *fr = frames_7 + static_cast<uint64_t>(f) * 7u;

	const uint32_t slot2 = (sub == 0u) ? 2u : (sub == 1u) ? 3u : (sub == 2u) ? 5u : 6u;
	const uint32_t c2 = static_cast<uint32_t>(fr[slot2]);
	emb2[static_cast<uint64_t>(c) * t2_len + t2] = cb2[static_cast<uint64_t>(c2) * cb_dim + c];

	if ((sub & 1u) == 0u) {
		const uint32_t t1 = t2 >> 1;
		const uint32_t t1_len = n_frames * 2u;
		const uint32_t slot1 = (sub == 0u) ? 1u : 4u;
		const uint32_t c1 = static_cast<uint32_t>(fr[slot1]);
		emb1[static_cast<uint64_t>(c) * t1_len + t1] =
			cb1[static_cast<uint64_t>(c1) * cb_dim + c];
	}

	if (sub == 0u) {
		const uint32_t c0 = static_cast<uint32_t>(fr[0]);
		emb0[static_cast<uint64_t>(c) * n_frames + f] =
			cb0[static_cast<uint64_t>(c0) * cb_dim + c];
	}
}

/* -------------------------------------------------------------------------- */
/* Broadcast-repeat & accumulate proj[C, T_q] -> x[C, T_q * repeat]           */
/*   Grid: (ceil(T_q * repeat / 256), C, 1), Block: (256, 1, 1)               */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_repeat_add_f32(
	float *x, const float *proj, uint32_t C, uint32_t T_q, uint32_t repeat, uint32_t clear_dst)
{
	const uint32_t t_out = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (repeat == 0u || c >= C)
		return;
	const uint32_t T_out = T_q * repeat;
	if (t_out >= T_out)
		return;

	const uint32_t t_in = t_out / repeat;
	const float v = proj[static_cast<uint64_t>(c) * T_q + t_in];
	float *dst = x + static_cast<uint64_t>(c) * T_out + t_out;
	*dst = (clear_dst != 0u) ? v : (*dst + v);
}

/* -------------------------------------------------------------------------- */
/* SNAC NoiseBlock: x[c, t] += eps[t] * n_scale[c, t]                         */
/*   Grid: (ceil(T / 256), C, 1), Block: (256, 1, 1)                          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_snac_noise_add_f32(
	float *x, const float *n_scale, const float *eps, uint32_t C, uint32_t T)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (t >= T || c >= C)
		return;
	const uint64_t idx = static_cast<uint64_t>(c) * T + t;
	x[idx] += eps[t] * n_scale[idx];
}

/* -------------------------------------------------------------------------- */
/* Kokoro CustomAlbert input embedding:                                       */
/*   out[t, d] = word[ids[t], d] + pos[t, d] + toktype[d]                     */
/*   Grid: (ceil(T * E_b / 256), 1, 1), Block: (256, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_kokoro_bert_embed_f32(
	const int32_t *input_ids, const float *word_emb, const float *pos_emb,
	const float *toktype_emb, float *out, uint32_t T, uint32_t E_b)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	const uint64_t total = static_cast<uint64_t>(T) * E_b;
	if (gid >= total || E_b == 0u)
		return;
	const uint32_t t = static_cast<uint32_t>(gid / E_b);
	const uint32_t d = static_cast<uint32_t>(gid % E_b);
	const uint32_t tok = static_cast<uint32_t>(input_ids[t]);
	out[gid] = word_emb[static_cast<uint64_t>(tok) * E_b + d] +
	           pos_emb[static_cast<uint64_t>(t) * E_b + d] + toktype_emb[d];
}

/* -------------------------------------------------------------------------- */
/* Channel-first embedding lookup: out_ct[c, t] = emb[ids[t], c]              */
/*   Grid: (ceil(T / 256), C, 1), Block: (256, 1, 1)                          */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_embed_ct_f32(const int32_t *input_ids,
                                                                         const float *emb,
                                                                         float *out_ct, uint32_t T,
                                                                         uint32_t C)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (t >= T || c >= C)
		return;
	const uint32_t tok = static_cast<uint32_t>(input_ids[t]);
	out_ct[static_cast<uint64_t>(c) * T + t] = emb[static_cast<uint64_t>(tok) * C + c];
}

/* -------------------------------------------------------------------------- */
/* Kokoro BiLSTM recurrence (precomputed input projections ih_fwd / ih_bwd):  */
/*   ih_fwd, ih_bwd: [T, 4 * H] (includes bias)                               */
/*   wh_fwd, wh_bwd: [4 * H, H]                                               */
/*   out_ct: [2 * H, T]                                                       */
/*   Grid: (2, 1, 1), Block: (256, 1, 1)                                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_kokoro_bilstm_f32(
	const float *ih_fwd, const float *ih_bwd, const float *wh_fwd, const float *wh_bwd,
	float *out_ct, uint32_t T, uint32_t H)
{
	__shared__ float sh_h[KOKORO_MAX_LSTM_HIDDEN];
	__shared__ float sh_c[KOKORO_MAX_LSTM_HIDDEN];
	__shared__ float sh_gates[4u * KOKORO_MAX_LSTM_HIDDEN];

	if (T == 0u || H == 0u || H > KOKORO_MAX_LSTM_HIDDEN)
		return;

	const uint32_t tid = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	const bool reverse = (blockIdx.x != 0u);
	const float *ih = reverse ? ih_bwd : ih_fwd;
	const float *wh = reverse ? wh_bwd : wh_fwd;
	float *dst_ct = reverse ? (out_ct + static_cast<uint64_t>(H) * T) : out_ct;

	for (uint32_t j = tid; j < H; j += 256u) {
		sh_h[j] = 0.0f;
		sh_c[j] = 0.0f;
	}
	__syncthreads();

	for (uint32_t step = 0u; step < T; step++) {
		const uint32_t t = reverse ? (T - 1u - step) : step;
		const float *ih_t = ih + static_cast<uint64_t>(t) * (4u * H);

		for (uint32_t g = warp; g < 4u * H; g += 8u) {
			const float *wg = wh + static_cast<uint64_t>(g) * H;
			float acc = 0.0f;
			for (uint32_t j = lane; j < H; j += 32u)
				acc = fmaf(wg[j], sh_h[j], acc);
			acc = wave32_sum(acc);
			if (lane == 0u)
				sh_gates[g] = ih_t[g] + acc;
		}
		__syncthreads();

		for (uint32_t j = tid; j < H; j += 256u) {
			const float ig = tts_extra_sigmoid_f32(sh_gates[j]);
			const float fg = tts_extra_sigmoid_f32(sh_gates[H + j]);
			const float gg = tanhf(sh_gates[2u * H + j]);
			const float og = tts_extra_sigmoid_f32(sh_gates[3u * H + j]);
			const float c_new = fg * sh_c[j] + ig * gg;
			const float h_new = og * tanhf(c_new);
			sh_c[j] = c_new;
			sh_h[j] = h_new;
			dst_ct[static_cast<uint64_t>(j) * T + t] = h_new;
		}
		__syncthreads();
	}
}

/* -------------------------------------------------------------------------- */
/* AdaLayerNorm across C per time step t on [C, T] (in-place):                */
/*   gb[2 * C] = [gamma(C), beta(C)], scale = 1.0 + gamma[c]                  */
/*   Grid: (T, 1, 1), Block: (256, 1, 1)                                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_adaln_ct_f32(float *x_ct,
                                                                         const float *gb,
                                                                         uint32_t C, uint32_t T,
                                                                         float eps)
{
	__shared__ float sh[8];
	const uint32_t t = blockIdx.x;
	if (t >= T || C == 0u)
		return;

	float s = 0.0f;
	for (uint32_t c = threadIdx.x; c < C; c += 256u)
		s += x_ct[static_cast<uint64_t>(c) * T + t];
	const float mean = tts_extra_block_sum256(s, sh) / static_cast<float>(C);

	float ss = 0.0f;
	for (uint32_t c = threadIdx.x; c < C; c += 256u) {
		const float d = x_ct[static_cast<uint64_t>(c) * T + t] - mean;
		ss = fmaf(d, d, ss);
	}
	const float inv = rsqrtf(tts_extra_block_sum256(ss, sh) / static_cast<float>(C) + eps);

	for (uint32_t c = threadIdx.x; c < C; c += 256u) {
		const uint64_t idx = static_cast<uint64_t>(c) * T + t;
		const float n = (x_ct[idx] - mean) * inv;
		x_ct[idx] = (1.0f + gb[c]) * n + gb[C + c];
	}
}

/* -------------------------------------------------------------------------- */
/* AdaIN1d (InstanceNorm1d across T per channel c) on [C, T] (in-place safe): */
/*   gb[2 * C] = [gamma(C), beta(C)], scale = 1.0 + gamma[c]                  */
/*   Grid: (C, 1, 1), Block: (256, 1, 1)                                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_adain1d_ct_f32(
	const float *in_ct, const float *gb, float *out_ct, uint32_t C, uint32_t T, float eps)
{
	__shared__ float sh[8];
	const uint32_t c = blockIdx.x;
	if (c >= C || T == 0u)
		return;

	const float *xr = in_ct + static_cast<uint64_t>(c) * T;
	float *yr = out_ct + static_cast<uint64_t>(c) * T;

	float s = 0.0f;
	for (uint32_t t = threadIdx.x; t < T; t += 256u)
		s += xr[t];
	const float mean = tts_extra_block_sum256(s, sh) / static_cast<float>(T);

	float ss = 0.0f;
	for (uint32_t t = threadIdx.x; t < T; t += 256u) {
		const float d = xr[t] - mean;
		ss = fmaf(d, d, ss);
	}
	const float inv = rsqrtf(tts_extra_block_sum256(ss, sh) / static_cast<float>(T) + eps);
	const float g = 1.0f + gb[c];
	const float b = gb[C + c];

	for (uint32_t t = threadIdx.x; t < T; t += 256u) {
		const float n = (xr[t] - mean) * inv;
		yr[t] = g * n + b;
	}
}

/* -------------------------------------------------------------------------- */
/* Concatenate x_ct[H, T] with broadcast style[S] -> out_ct[H + S, T]         */
/*   Grid: (ceil(T / 256), H + S, 1), Block: (256, 1, 1)                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_concat_style_f32(
	const float *x_ct, const float *style, float *out_ct, uint32_t H, uint32_t S, uint32_t T)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (t >= T || c >= H + S)
		return;

	out_ct[static_cast<uint64_t>(c) * T + t] =
		(c < H) ? x_ct[static_cast<uint64_t>(c) * T + t] : style[c - H];
}

/* -------------------------------------------------------------------------- */
/* Hard monotonic alignment gather for Kokoro ProsodyPredictor:               */
/*   en_aln[c, u] = d_enc[c, align_src[u]], asr_aln[c, u] = t_en[c, ...]      */
/*   Grid: (ceil(t_aln / 256), H, 1), Block: (256, 1, 1)                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_kokoro_align_gather_f32(
	const float *d_enc, const float *t_en, const uint32_t *align_src, float *en_aln,
	float *asr_aln, uint32_t H, uint32_t T, uint32_t t_aln)
{
	const uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (u >= t_aln || c >= H)
		return;

	const uint32_t src_t = align_src[u];
	if (src_t >= T)
		return;
	const uint64_t src_idx = static_cast<uint64_t>(c) * T + src_t;
	const uint64_t dst_idx = static_cast<uint64_t>(c) * t_aln + u;
	en_aln[dst_idx] = d_enc[src_idx];
	asr_aln[dst_idx] = t_en[src_idx];
}

/* -------------------------------------------------------------------------- */
/* Nearest-neighbor 2x upsample: out_ct[c, t] = in_ct[c, t >> 1]              */
/*   Grid: (ceil(2 * T_in / 256), C, 1), Block: (256, 1, 1)                   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_upsample_2x_f32(const float *in_ct,
                                                                            float *out_ct,
                                                                            uint32_t C,
                                                                            uint32_t T_in)
{
	const uint32_t t_out = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	const uint32_t T_out = T_in * 2u;
	if (t_out >= T_out || c >= C)
		return;
	out_ct[static_cast<uint64_t>(c) * T_out + t_out] =
		in_ct[static_cast<uint64_t>(c) * T_in + (t_out >> 1)];
}

/* -------------------------------------------------------------------------- */
/* Scaled sum (in-place safe): out[i] = (a[i] + b[i]) * scale                 */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_add_scale_f32(
	const float *a, const float *b, float *out, uint64_t total_elems, float scale)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	out[gid] = (a[gid] + b[gid]) * scale;
}

/* -------------------------------------------------------------------------- */
/* ReflectionPad1d((1, 0)): out_ct[c, 0] = in_ct[c, T > 1 ? 1 : 0],           */
/*   out_ct[c, t + 1] = in_ct[c, t]                                           */
/*   Grid: (ceil((T + 1) / 256), C, 1), Block: (256, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_reflect_pad_left1_f32(
	const float *in_ct, float *out_ct, uint32_t C, uint32_t T)
{
	const uint32_t t_out = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	const uint32_t T_out = T + 1u;
	if (t_out >= T_out || c >= C || T == 0u)
		return;
	const uint32_t t_in = (t_out == 0u) ? ((T > 1u) ? 1u : 0u) : (t_out - 1u);
	out_ct[static_cast<uint64_t>(c) * T_out + t_out] =
		in_ct[static_cast<uint64_t>(c) * T + t_in];
}

/* -------------------------------------------------------------------------- */
/* Add prefix along T for [C, T] buffers: dst[c, t] += src[c, t] (t < t_add)  */
/*   Grid: (ceil(t_add / 256), C, 1), Block: (256, 1, 1)                      */
/* -------------------------------------------------------------------------- */

extern "C" __global__
	__launch_bounds__(256) void tts_extra_add_ct_prefix_f32(float *dst_ct, const float *src_ct,
	                                                        uint32_t C, uint32_t t_dst,
	                                                        uint32_t t_src, uint32_t t_add)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t c = blockIdx.y;
	if (t >= t_add || c >= C)
		return;
	dst_ct[static_cast<uint64_t>(c) * t_dst + t] +=
		src_ct[static_cast<uint64_t>(c) * t_src + t];
}

/* -------------------------------------------------------------------------- */
/* Scaled accumulate: dst[i] = (zero_dst ? 0 : dst[i]) + src[i] * scale       */
/*   Grid: (ceil(total_elems / 256), 1, 1), Block: (256, 1, 1)                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_accum_scale_f32(
	float *dst, const float *src, uint64_t total_elems, float scale, uint32_t zero_dst)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total_elems)
		return;
	const float v = src[gid] * scale;
	dst[gid] = (zero_dst != 0u) ? v : (dst[gid] + v);
}

/* -------------------------------------------------------------------------- */
/* Kokoro SourceModule cumulative phase base per upsampled F0 frame [9, t_f0]  */
/*   Grid: (1, 1, 1), Block: (32, 1, 1)                                       */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(32) void tts_extra_kokoro_sine_phase_f32(
	const float *f0_curve, float *rad_base, uint32_t t_f0, uint32_t upp, uint32_t sample_rate)
{
	const uint32_t h = threadIdx.x;
	if (h >= 9u || sample_rate == 0u)
		return;
	double acc = 0.0;
	const double d_sr = static_cast<double>(sample_rate);
	const double d_h = static_cast<double>(h + 1u);
	const double d_upp = static_cast<double>(upp);
	for (uint32_t b = 0u; b < t_f0; b++) {
		rad_base[static_cast<uint64_t>(h) * t_f0 + b] = static_cast<float>(acc);
		const double inc = static_cast<double>(f0_curve[b]) * d_h / d_sr;
		const double step = inc - floor(inc);
		acc += d_upp * step;
		acc -= floor(acc);
	}
}

/* -------------------------------------------------------------------------- */
/* Kokoro SourceModule harmonic sine + l_linear + tanh -> sine_merged[l_audio]*/
/*   Grid: (ceil(l_audio / 256), 1, 1), Block: (256, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_kokoro_sinegen_f32(
	const float *f0_curve, const float *rad_base, const float *l_w, const float *l_b,
	const float *noise_9, float *sine_merged, uint32_t t_f0, uint32_t upp, uint32_t sample_rate,
	uint32_t l_audio)
{
	const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= l_audio || upp == 0u || sample_rate == 0u)
		return;

	const uint32_t b = t / upp;
	const uint32_t r = t - b * upp;
	if (b >= t_f0)
		return;

	const double f0v = static_cast<double>(f0_curve[b]);
	const bool voiced = (f0v > 10.0);
	const double d_sr = static_cast<double>(sample_rate);
	const double d_r1 = static_cast<double>(r + 1u);
	const float n_scale = voiced ? 0.003f : (0.1f / 3.0f);

	float acc = (l_b != nullptr) ? l_b[0] : 0.0f;
#pragma unroll
	for (uint32_t h = 0u; h < 9u; h++) {
		float sv = 0.0f;
		if (voiced) {
			const double inc = f0v * static_cast<double>(h + 1u) / d_sr;
			const double step = inc - floor(inc);
			double ph =
				static_cast<double>(rad_base[static_cast<uint64_t>(h) * t_f0 + b]) +
				d_r1 * step;
			ph -= floor(ph);
			sv = 0.1f * sinf(2.0f * TTS_EXTRA_PI * static_cast<float>(ph));
		}
		const float nv = (noise_9 != nullptr)
		                         ? (n_scale * noise_9[static_cast<uint64_t>(t) * 9u + h])
		                         : 0.0f;
		acc = fmaf(l_w[h], sv + nv, acc);
	}
	sine_merged[t] = tanhf(acc);
}

/* -------------------------------------------------------------------------- */
/* Kokoro center-reflect STFT with periodic Hann window:                      */
/*   in_y [n_samples] -> har_out [2 * n_freqs, out_frames]                    */
/*   Grid: (ceil(out_frames / 256), n_freqs, 1), Block: (256, 1, 1)           */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_kokoro_stft_f32(
	const float *in_y, float *har_out, uint32_t n_samples, uint32_t out_frames, uint32_t n_fft,
	uint32_t hop)
{
	const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
	const uint32_t k = blockIdx.y;
	const uint32_t n_freqs = (n_fft >> 1) + 1u;
	if (f >= out_frames || k >= n_freqs || n_fft == 0u || n_samples == 0u)
		return;

	const uint32_t pad = n_fft >> 1;
	const float w0 = 2.0f * TTS_EXTRA_PI * static_cast<float>(k) / static_cast<float>(n_fft);
	const float w_win = 2.0f * TTS_EXTRA_PI / static_cast<float>(n_fft);

	float re = 0.0f;
	float im = 0.0f;
	for (uint32_t n = 0u; n < n_fft; n++) {
		const uint32_t idx = f * hop + n;
		uint32_t src_idx = 0u;
		if (idx < pad) {
			const uint32_t d = pad - idx;
			src_idx = (n_samples > 1u) ? ((d < n_samples - 1u) ? d : (n_samples - 1u))
			                           : 0u;
		} else if (idx < pad + n_samples) {
			src_idx = idx - pad;
		} else {
			const uint32_t i = idx - (pad + n_samples);
			const uint32_t d = i + 1u;
			const uint32_t clamp_d =
				(n_samples > 1u) ? ((d < n_samples - 1u) ? d : (n_samples - 1u))
				                 : 0u;
			src_idx = (n_samples > 1u) ? (n_samples - 1u - clamp_d) : 0u;
		}
		const float win = 0.5f * (1.0f - cosf(w_win * static_cast<float>(n)));
		const float xw = in_y[src_idx] * win;
		const float ang = w0 * static_cast<float>(n);
		re = fmaf(xw, cosf(ang), re);
		im = fmaf(-xw, sinf(ang), im);
	}

	const float mag = sqrtf(re * re + im * im + 1e-9f);
	const float ph = atan2f(im, re);
	har_out[static_cast<uint64_t>(k) * out_frames + f] = mag;
	har_out[static_cast<uint64_t>(n_freqs + k) * out_frames + f] = ph;
}

/* -------------------------------------------------------------------------- */
/* Kokoro fused log-mag/phase decode + center OLA iSTFT (zero atomics):       */
/*   post_ct [2 * n_freqs, n_frames] -> out_pcm [out_len]                     */
/*   Grid: (ceil(out_len / 256), 1, 1), Block: (256, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void tts_extra_kokoro_istft_ola_f32(
	const float *post_ct, float *out_pcm, uint32_t n_frames, uint32_t n_fft, uint32_t hop,
	uint32_t out_len)
{
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= out_len || n_frames == 0u || n_fft == 0u || hop == 0u)
		return;

	const uint32_t pad = n_fft >> 1;
	const uint32_t n_freqs = (n_fft >> 1) + 1u;
	const uint32_t idx = i + pad;
	const uint32_t f_min = (idx >= n_fft) ? ((idx - n_fft) / hop + 1u) : 0u;
	const uint32_t f_raw_max = idx / hop;
	const uint32_t f_max = (f_raw_max < n_frames - 1u) ? f_raw_max : (n_frames - 1u);
	const float inv_n_fft = 1.0f / static_cast<float>(n_fft);
	const float w_win = 2.0f * TTS_EXTRA_PI * inv_n_fft;

	float ola = 0.0f;
	float win_sq = 0.0f;

	for (uint32_t f = f_min; f <= f_max; f++) {
		const uint32_t n = idx - f * hop;
		if (n >= n_fft)
			continue;

		float log_mag = post_ct[f];
		if (log_mag < -20.0f)
			log_mag = -20.0f;
		else if (log_mag > 10.0f)
			log_mag = 10.0f;
		float sum = expf(log_mag) *
		            cosf(sinf(post_ct[static_cast<uint64_t>(n_freqs) * n_frames + f]));

		const float ang_step = w_win * static_cast<float>(n);
		for (uint32_t k = 1u; k + 1u < n_freqs; k++) {
			float lm = post_ct[static_cast<uint64_t>(k) * n_frames + f];
			if (lm < -20.0f)
				lm = -20.0f;
			else if (lm > 10.0f)
				lm = 10.0f;
			const float mag = expf(lm);
			const float ph =
				sinf(post_ct[static_cast<uint64_t>(n_freqs + k) * n_frames + f]);
			sum += 2.0f * mag * cosf(ph + ang_step * static_cast<float>(k));
		}

		if (n_freqs > 1u) {
			const uint32_t kl = n_freqs - 1u;
			float lm = post_ct[static_cast<uint64_t>(kl) * n_frames + f];
			if (lm < -20.0f)
				lm = -20.0f;
			else if (lm > 10.0f)
				lm = 10.0f;
			const float mag = expf(lm);
			const float ph =
				sinf(post_ct[static_cast<uint64_t>(n_freqs + kl) * n_frames + f]);
			const float nyq_sign = ((n & 1u) != 0u) ? -1.0f : 1.0f;
			sum += mag * cosf(ph) * nyq_sign;
		}

		const float sample = sum * inv_n_fft;
		const float w = 0.5f * (1.0f - cosf(w_win * static_cast<float>(n)));
		ola = fmaf(sample, w, ola);
		win_sq = fmaf(w, w, win_sq);
	}

	float v = (win_sq > 1e-11f) ? (ola / win_sq) : 0.0f;
	if (v < -1.0f)
		v = -1.0f;
	else if (v > 1.0f)
		v = 1.0f;
	out_pcm[i] = v;
}

#endif /* CINDER_TTS_EXTRA_OPS_HIP */
