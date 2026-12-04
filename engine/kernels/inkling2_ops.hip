/*
 * Cinder: engine/kernels/inkling2_ops.hip
 *
 * Inkling 2 (inkling2_loop) architecture kernels for AMD R9700 (gfx1201, Wave32). FP32 math that
 * reproduces the CPU oracle (engine/inkling2_cpu.cpp) kernel for kernel:
 *   - ink2_rmsnorm        row RMSNorm with optional weight (in place or out of place)
 *   - ink2_mix            depth attention residual: softmax mix over normalized block states
 *                         with optional fused per-query RMSNorm
 *   - ink2_copy_bank      coalesced copy of n_bank depth-residual blocks in one launch
 *   - ink2_ctrl_concat    [rms(cur); rms(msg)] controller input
 *   - ink2_ctrl_apply     cur - tanh(forget) * cur + tanh(gain) * msg
 *   - ink2_conv           causal depthwise short convolution with optional dynamic taps
 *   - ink2_qkrv_prep      Q / relative-state L2 clip + log-length scale, K clip, V RMSNorm (F16 K / V out)
 *   - ink2_qkrv_kv_commit single-token decode fused Q / K / R / V prep + direct KV ring commit
 *   - ink2_attention      relative-bias + per-token sink attention, sigmoid output gate
 *   - ink2_qkrv_kv_commit_ind, ink2_attention_ind
 *                         the same two decode kernels reading the token position from the
 *                         device-resident DecodeStepArgs (HIP Graph replay, hip_graph_cache.h)
 *   - ink2_kv_commit      chunk K / V -> per-visit F16 cache (ring safe)
 *   - ink2_residual_merge x = replace ? o : x + o
 *   - ink2_router         sigmoid router, biased top-k, normalized weights, optional down-scale folded in
 *   - ink2_softcap        tanh(z / cap) * cap
 * No quantized weight is decoded here: matmuls, embeddings and expert GEMMs go through the
 * format-dispatched quant kernels (quant_<fmt>.hip). All kernels take plain scalar / pointer
 * arguments (hipModuleLaunchKernel ABI) and keep every reduction inside one workgroup.
 */
#ifndef CINDER_INKLING2_OPS_HIP
#define CINDER_INKLING2_OPS_HIP

#include "hip_common.hip"

/* Compile-time bounds, validated by the host before any kernel is launched. */
static constexpr uint32_t INK2_MAX_STATES  = 64u;  /* depth-mix states: block slots + current stream */
static constexpr uint32_t INK2_MAX_HD      = 256u; /* head_dim */
static constexpr uint32_t INK2_MAX_REL     = 64u;  /* relative-state channels per head */
static constexpr uint32_t INK2_MAX_EXPERTS = 512u;
static constexpr uint32_t INK2_MAX_TOPK    = 32u;

/* DecodeStepArgs (engine/hip_graph_cache.h): four uint32 words the host uploads to a device buffer before every
 * graph-replayed decode step. The *_ind kernels read them instead of taking the values as launch arguments, so a
 * launch sequence captured once stays valid at every position. */
static constexpr uint32_t DECODE_STEP_ARG_POS   = 0u; /* position of the decoded token (KV rows already committed) */
static constexpr uint32_t DECODE_STEP_ARG_N_KV  = 1u; /* KV rows visible to the token, itself included (pos + 1) */
static constexpr uint32_t DECODE_STEP_ARG_SLOT  = 2u; /* KV state slot */
static constexpr uint32_t DECODE_STEP_ARG_FLAGS = 3u; /* reserved */

/* -------------------------------------------------------------------------- */
/* ink2_rmsnorm: out[r] = x[r] / rms(x[r]) * (w ? w : 1)                       */
/*   Grid: (n_rows, 1, 1), Block: (256, 1, 1). In place (out == x) is safe.    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_rmsnorm(const float *x,
							       const float *w,
							       float       *out,
							       uint32_t     n_rows,
							       uint32_t     dim,
							       float        eps)
{
	const uint32_t row  = blockIdx.x;
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	if (row >= n_rows)
		return;

	const float *xr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);
	float       *yr = out + static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);

	float ss = 0.0f;
	for (uint32_t i = tid; i < dim; i += blockDim.x) {
		const float v = xr[i];
		ss = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);
	__shared__ float sh_red[32];
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();
	if (warp == 0u) {
		float v = (lane < (blockDim.x >> 5)) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = 1.0f / sqrtf(v / static_cast<float>(dim) + eps);
	}
	__syncthreads();

	const float inv = sh_red[0];
	for (uint32_t i = tid; i < dim; i += blockDim.x) {
		const float wv = (w != nullptr) ? w[i] : 1.0f;
		yr[i] = xr[i] * inv * wv;
	}
}

/* -------------------------------------------------------------------------- */
/* ink2_mix: depth attention residual. For every (token, query):               */
/*   states = block slots 0..nb-1 (already normalized) + rms(cur[t])           */
/*   out[qi][t] = sum_j softmax_j(q . s_j / sqrt(d)) s_j                       */
/*   When norm_w != nullptr, applies a fused RMSNorm(out[qi][t], norm_eps) *   */
/*   norm_w[qi] in place inside the same workgroup.                            */
/*   Block slot b, token t lives at blocks + b * blk_stride + t * d; cur and   */
/*   out rows are t * d (out also qi * out_qstride). Callers shift the base    */
/*   pointers to address a token sub-range.                                    */
/*   Grid: (n_tokens, nq, 1), Block: (256, 1, 1)                               */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_mix(const float *blocks,
							   uint64_t     blk_stride,
							   uint32_t     nb,
							   const float *cur,
							   const float *queries,
							   const float *norm_w,
							   float       *out,
							   uint64_t     out_qstride,
							   uint32_t     n_tokens,
							   uint32_t     nq,
							   uint32_t     d,
							   float        eps,
							   float        norm_eps)
{
	const uint32_t t    = blockIdx.x;
	const uint32_t qi   = blockIdx.y;
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t n_warps = blockDim.x >> 5;
	if (t >= n_tokens || qi >= nq || nb + 1u > INK2_MAX_STATES)
		return;

	const float *cr = cur + static_cast<uint64_t>(t) * static_cast<uint64_t>(d);
	const float *q  = queries + static_cast<uint64_t>(qi) * static_cast<uint64_t>(d);

	__shared__ float sh_red[32];
	__shared__ float sh_sc[INK2_MAX_STATES];

	float ss = 0.0f;
	for (uint32_t i = tid; i < d; i += blockDim.x) {
		const float v = cr[i];
		ss = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);
	if (lane == 0u)
		sh_red[warp] = ss;
	__syncthreads();
	if (warp == 0u) {
		float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
		v = wave32_sum(v);
		if (lane == 0u)
			sh_red[0] = 1.0f / sqrtf(v / static_cast<float>(d) + eps);
	}
	__syncthreads();
	const float inv = sh_red[0];

	const uint32_t ns    = nb + 1u;
	const float    scale = 1.0f / sqrtf(static_cast<float>(d));
	for (uint32_t j = warp; j < ns; j += n_warps) {
		float acc = 0.0f;
		if (j < nb) {
			const float *sr = blocks + static_cast<uint64_t>(j) * blk_stride +
					  static_cast<uint64_t>(t) * static_cast<uint64_t>(d);
			for (uint32_t i = lane; i < d; i += 32u)
				acc = fmaf(q[i], sr[i], acc);
		} else {
			for (uint32_t i = lane; i < d; i += 32u)
				acc = fmaf(q[i], cr[i] * inv, acc);
		}
		acc = wave32_sum(acc);
		if (lane == 0u)
			sh_sc[j] = acc * scale;
	}
	__syncthreads();

	if (tid == 0u) {
		float m = sh_sc[0];
		for (uint32_t j = 1u; j < ns; j++)
			m = fmaxf(m, sh_sc[j]);
		float den = 0.0f;
		for (uint32_t j = 0u; j < ns; j++) {
			const float e = expf(sh_sc[j] - m);
			sh_sc[j] = e;
			den += e;
		}
		for (uint32_t j = 0u; j < ns; j++)
			sh_sc[j] = sh_sc[j] / den;
	}
	__syncthreads();

	float *orow = out + static_cast<uint64_t>(qi) * out_qstride +
		      static_cast<uint64_t>(t) * static_cast<uint64_t>(d);
	float ss2 = 0.0f;
	for (uint32_t i = tid; i < d; i += blockDim.x) {
		float acc = 0.0f;
		for (uint32_t j = 0u; j < nb; j++) {
			const float sv = blocks[static_cast<uint64_t>(j) * blk_stride +
						static_cast<uint64_t>(t) * static_cast<uint64_t>(d) + i];
			acc = fmaf(sh_sc[j], sv, acc);
		}
		acc = fmaf(sh_sc[nb], cr[i] * inv, acc);
		orow[i] = acc;
		ss2 = fmaf(acc, acc, ss2);
	}
	if (norm_w != nullptr) {
		ss2 = wave32_sum(ss2);
		if (lane == 0u)
			sh_red[warp] = ss2;
		__syncthreads();
		if (warp == 0u) {
			float v = (lane < n_warps) ? sh_red[lane] : 0.0f;
			v = wave32_sum(v);
			if (lane == 0u)
				sh_red[0] = 1.0f / sqrtf(v / static_cast<float>(d) + norm_eps);
		}
		__syncthreads();
		const float  inv2 = sh_red[0];
		const float *w    = norm_w + static_cast<uint64_t>(qi) * static_cast<uint64_t>(d);
		for (uint32_t i = tid; i < d; i += blockDim.x)
			orow[i] = orow[i] * inv2 * w[i];
	}
}

/* -------------------------------------------------------------------------- */
/* ink2_copy_bank: coalesced copy of n_bank depth-residual block slots in one */
/*   dispatch: dst[b * stride + i] = src[b * stride + i], b in [0, n_bank),   */
/*   i in [0, span_elems).                                                    */
/*   Grid: (ceil(span_elems / 256), n_bank, 1), Block: (256, 1, 1)            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_copy_bank(const float *src,
								 float       *dst,
								 uint64_t     stride,
								 uint32_t     span_elems,
								 uint32_t     n_bank)
{
	const uint32_t b = blockIdx.y;
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (b >= n_bank || i >= span_elems)
		return;
	const uint64_t off = static_cast<uint64_t>(b) * stride + static_cast<uint64_t>(i);
	dst[off] = src[off];
}

/* -------------------------------------------------------------------------- */
/* Cross-pass message controllers                                              */
/*   ink2_ctrl_concat: g[t] = [rms(cur[t]); rms(msg[t])]  (2 * d floats)       */
/*     Grid: (n_tokens, 1, 1), Block: (256, 1, 1)                              */
/*   ink2_ctrl_apply: out = cur - tanh(forget) * cur + tanh(gain) * msg        */
/*     Grid: (ceil(count / 256), 1, 1), Block: (256, 1, 1); out may alias cur  */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_ctrl_concat(const float *cur,
								   const float *msg,
								   float       *g,
								   uint32_t     n_tokens,
								   uint32_t     d,
								   float        eps)
{
	const uint32_t t    = blockIdx.x;
	const uint32_t tid  = threadIdx.x;
	const uint32_t warp = tid >> 5;
	const uint32_t lane = tid & 31u;
	if (t >= n_tokens)
		return;

	const float *cr = cur + static_cast<uint64_t>(t) * static_cast<uint64_t>(d);
	const float *mr = msg + static_cast<uint64_t>(t) * static_cast<uint64_t>(d);
	float       *gr = g + static_cast<uint64_t>(t) * 2ull * static_cast<uint64_t>(d);

	float ss_c = 0.0f;
	float ss_m = 0.0f;
	for (uint32_t i = tid; i < d; i += blockDim.x) {
		const float c = cr[i];
		const float m = mr[i];
		ss_c = fmaf(c, c, ss_c);
		ss_m = fmaf(m, m, ss_m);
	}
	ss_c = wave32_sum(ss_c);
	ss_m = wave32_sum(ss_m);
	__shared__ float sh_c[32];
	__shared__ float sh_m[32];
	if (lane == 0u) {
		sh_c[warp] = ss_c;
		sh_m[warp] = ss_m;
	}
	__syncthreads();
	if (warp == 0u) {
		const uint32_t n_warps = blockDim.x >> 5;
		float vc = (lane < n_warps) ? sh_c[lane] : 0.0f;
		float vm = (lane < n_warps) ? sh_m[lane] : 0.0f;
		vc = wave32_sum(vc);
		vm = wave32_sum(vm);
		if (lane == 0u) {
			sh_c[0] = 1.0f / sqrtf(vc / static_cast<float>(d) + eps);
			sh_m[0] = 1.0f / sqrtf(vm / static_cast<float>(d) + eps);
		}
	}
	__syncthreads();

	const float inv_c = sh_c[0];
	const float inv_m = sh_m[0];
	for (uint32_t i = tid; i < d; i += blockDim.x) {
		gr[i]     = cr[i] * inv_c;
		gr[d + i] = mr[i] * inv_m;
	}
}

extern "C" __global__ __launch_bounds__(256) void ink2_ctrl_apply(const float *cur,
								  const float *msg,
								  const float *gain,
								  const float *forget,
								  float       *out,
								  uint32_t     count)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	const float f = tanhf(forget[gid]);
	const float a = tanhf(gain[gid]);
	const float c = cur[gid];
	out[gid] = c - f * c + a * msg[gid];
}

/* -------------------------------------------------------------------------- */
/* ink2_conv: causal depthwise short convolution with residual.                */
/*   in / out: [n_tokens][channels] (distinct buffers), w: [channels][K] with  */
/*   tap K - 1 = current token, hist: [channels][K - 1] (oldest first), updated */
/*   to the last K - 1 inputs. dyn (nullable): per-token per-head dynamic taps  */
/*   [n_tokens][dyn_heads][K] applied to window[P + t - lag] (lag 0 = current). */
/*     window = [hist (P = K - 1 entries); in[0 .. n_tokens)]                  */
/*     out[t] = (in[t] + sum_k w[k] window[t + k] + dyn) / sqrt((dyn ? 2 : 1) K + 1) */
/*   One thread per channel, sequential over tokens.                           */
/*   Grid: (ceil(channels / 256), 1, 1), Block: (256, 1, 1)                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_conv(const float *in,
							    const float *w,
							    const float *dyn,
							    float       *hist,
							    float       *out,
							    uint32_t     n_tokens,
							    uint32_t     channels,
							    uint32_t     K,
							    uint32_t     dyn_heads)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= channels)
		return;

	const uint32_t P     = K - 1u;
	const bool     has_d = (dyn != nullptr);
	const uint32_t group = has_d ? (channels / dyn_heads) : 1u;
	const uint32_t head  = has_d ? (c / group) : 0u;
	const float    norm  = 1.0f / sqrtf(static_cast<float>((has_d ? 2u : 1u) * K + 1u));
	const float   *wc    = w + static_cast<uint64_t>(c) * static_cast<uint64_t>(K);
	float         *hc    = hist + static_cast<uint64_t>(c) * static_cast<uint64_t>(P);
	const uint64_t chs   = static_cast<uint64_t>(channels);

	for (uint32_t t = 0u; t < n_tokens; t++) {
		float acc = 0.0f;
		for (uint32_t k = 0u; k < K; k++) {
			const uint32_t j  = t + k;
			const float    wv = (j < P) ? hc[j] : in[static_cast<uint64_t>(j - P) * chs + c];
			acc += wc[k] * wv;
		}
		if (has_d) {
			const float *taps = dyn + (static_cast<uint64_t>(t) * dyn_heads + head) * K;
			for (uint32_t lag = 0u; lag < K; lag++) {
				const uint32_t j  = P + t - lag;
				const float    wv = (j < P) ? hc[j] : in[static_cast<uint64_t>(j - P) * chs + c];
				acc += taps[lag] * wv;
			}
		}
		out[static_cast<uint64_t>(t) * chs + c] = (in[static_cast<uint64_t>(t) * chs + c] + acc) * norm;
	}

	/* New history = window[n_tokens .. n_tokens + P); ascending in-place reads stay ahead of writes. */
	for (uint32_t i = 0u; i < P; i++) {
		const uint32_t j = n_tokens + i;
		hc[i] = (j < P) ? hc[j] : in[static_cast<uint64_t>(j - P) * chs + c];
	}
}

/* -------------------------------------------------------------------------- */
/* ink2_qkrv_prep: per-head vector preparation, one wave32 per head row.       */
/*   Q   (row kind 0): x *= q_clip[h]; x *= qk_clip / max(|x|, qk_clip); x *= tau   (tau on full layers) */
/*   R   (row kind 1): x *= rel_clip[h]; x *= rel_clip / max(|x|, rel_clip); x *= tau */
/*   K   (row kind 2): x *= qk_clip / max(|x|, qk_clip)            -> F16 k_out */
/*   V   (row kind 3): x / rms(x) (eps)                            -> F16 v_out */
/*   tau = 1 + alpha * ln(max(1, (pos + t + 1) / floor)).                      */
/*   Q and R are updated in place; K / V are read from F32 and written as F16.  */
/*   Grid: (ceil((2 H + 2 Hkv) / 4), n_tokens, 1), Block: (128, 1, 1)          */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void ink2_qkrv_prep_impl(float       *q,
						    float       *rel,
						    const float *k,
						    const float *v,
						    const float *q_clip_scale,
						    const float *rel_clip_scale,
						    uint16_t    *k_out,
						    uint16_t    *v_out,
						    uint64_t     kv_dst_base,
						    uint32_t     t,
						    uint32_t     n_heads,
						    uint32_t     n_kv_heads,
						    uint32_t     head_dim,
						    uint32_t     rel_dim,
						    uint32_t     pos,
						    uint32_t     apply_tau,
						    uint32_t     log_floor,
						    float        log_alpha,
						    float        qk_clip,
						    float        rel_clip,
						    float        rms_eps)
{
	const uint32_t wave = threadIdx.x >> 5;
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t row  = blockIdx.x * 4u + wave;
	const uint32_t rows = 2u * n_heads + 2u * n_kv_heads;
	if (row >= rows)
		return;

	float tau = 1.0f;
	if (apply_tau != 0u)
		tau = 1.0f + log_alpha * logf(fmaxf(1.0f, static_cast<float>(pos + t + 1u) /
							  static_cast<float>(log_floor)));

	const bool is_q = row < n_heads;
	const bool is_r = !is_q && row < 2u * n_heads;
	const bool is_k = !is_q && !is_r && row < 2u * n_heads + n_kv_heads;
	uint32_t   h    = row;
	if (is_r)
		h = row - n_heads;
	else if (is_k)
		h = row - 2u * n_heads;
	else if (!is_q)
		h = row - 2u * n_heads - n_kv_heads;

	const uint32_t len = is_r ? rel_dim : head_dim;
	const uint64_t off = is_r ? (static_cast<uint64_t>(t) * n_heads + h) * rel_dim
				  : (is_q ? (static_cast<uint64_t>(t) * n_heads + h) * head_dim
					  : (static_cast<uint64_t>(t) * n_kv_heads + h) * head_dim);
	const uint64_t kv_dst = kv_dst_base + off;
	const float   *src    = is_q ? q : (is_r ? rel : (is_k ? k : v));
	const float   *scale  = is_q ? (q_clip_scale + static_cast<uint64_t>(h) * head_dim)
				     : (is_r ? (rel_clip_scale + static_cast<uint64_t>(h) * rel_dim) : nullptr);

	float x[INK2_MAX_HD / 32u];
	float ss = 0.0f;
#pragma unroll
	for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
		const uint32_t i = lane + 32u * e;
		float          a = 0.0f;
		if (i < len) {
			a = src[off + i];
			if (scale != nullptr)
				a *= scale[i];
		}
		x[e] = a;
		ss   = fmaf(a, a, ss);
	}
	ss = warp_sum_32(ss);

	if (!is_q && !is_r && !is_k) {
		/* V: unweighted RMSNorm */
		const float s = 1.0f / sqrtf(ss / static_cast<float>(len) + rms_eps);
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			const uint32_t i = lane + 32u * e;
			if (i < len)
				v_out[kv_dst + i] = f32_to_f16_bits(x[e] * s);
		}
		return;
	}

	const float thr = is_r ? rel_clip : qk_clip;
	const float f   = thr / fmaxf(sqrtf(ss), thr);
#pragma unroll
	for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
		const uint32_t i = lane + 32u * e;
		if (i >= len)
			continue;
		float a = x[e] * f;
		if (is_k) {
			k_out[kv_dst + i] = f32_to_f16_bits(a);
		} else {
			if (apply_tau != 0u)
				a *= tau;
			(is_q ? q : rel)[off + i] = a;
		}
	}
}

extern "C" __global__ __launch_bounds__(128) void ink2_qkrv_prep(float          *q,
								 float          *rel,
								 const float    *k,
								 const float    *v,
								 const float    *q_clip_scale,
								 const float    *rel_clip_scale,
								 uint16_t       *k_out,
								 uint16_t       *v_out,
								 uint32_t        n_heads,
								 uint32_t        n_kv_heads,
								 uint32_t        head_dim,
								 uint32_t        rel_dim,
								 uint32_t        pos,
								 uint32_t        apply_tau,
								 uint32_t        log_floor,
								 float           log_alpha,
								 float           qk_clip,
								 float           rel_clip,
								 float           rms_eps)
{
	ink2_qkrv_prep_impl(q, rel, k, v, q_clip_scale, rel_clip_scale, k_out, v_out, 0ull,
			    blockIdx.y, n_heads, n_kv_heads, head_dim, rel_dim, pos, apply_tau,
			    log_floor, log_alpha, qk_clip, rel_clip, rms_eps);
}

/* -------------------------------------------------------------------------- */
/* ink2_qkrv_kv_commit: single-token decode (n_tokens == 1) fused Q/K/R/V     */
/*   preparation writing F16 K / V directly into ring slot (pos % kv_rows).   */
/*   Safe before ink2_attention because every history key j in [j0, pos - 1]  */
/*   maps to a distinct slot j % kv_rows != pos % kv_rows.                    */
/*   Grid: (ceil((2 H + 2 Hkv) / 4), 1, 1), Block: (128, 1, 1)                */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void ink2_qkrv_kv_commit_impl(float       *q,
							 float       *rel,
							 const float *k,
							 const float *v,
							 const float *q_clip_scale,
							 const float *rel_clip_scale,
							 uint16_t    *k_cache,
							 uint16_t    *v_cache,
							 uint32_t     n_heads,
							 uint32_t     n_kv_heads,
							 uint32_t     head_dim,
							 uint32_t     rel_dim,
							 uint32_t     pos,
							 uint32_t     kv_rows,
							 uint32_t     apply_tau,
							 uint32_t     log_floor,
							 float        log_alpha,
							 float        qk_clip,
							 float        rel_clip,
							 float        rms_eps)
{
	if (kv_rows == 0u)
		return;
	const uint64_t slot_off = static_cast<uint64_t>(pos % kv_rows) *
				  static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(head_dim);
	ink2_qkrv_prep_impl(q, rel, k, v, q_clip_scale, rel_clip_scale, k_cache, v_cache, slot_off,
			    0u, n_heads, n_kv_heads, head_dim, rel_dim, pos, apply_tau,
			    log_floor, log_alpha, qk_clip, rel_clip, rms_eps);
}

extern "C" __global__ __launch_bounds__(128) void ink2_qkrv_kv_commit(float       *q,
								      float       *rel,
								      const float *k,
								      const float *v,
								      const float *q_clip_scale,
								      const float *rel_clip_scale,
								      uint16_t    *k_cache,
								      uint16_t    *v_cache,
								      uint32_t     n_heads,
								      uint32_t     n_kv_heads,
								      uint32_t     head_dim,
								      uint32_t     rel_dim,
								      uint32_t     pos,
								      uint32_t     kv_rows,
								      uint32_t     apply_tau,
								      uint32_t     log_floor,
								      float        log_alpha,
								      float        qk_clip,
								      float        rel_clip,
								      float        rms_eps)
{
	ink2_qkrv_kv_commit_impl(q, rel, k, v, q_clip_scale, rel_clip_scale, k_cache, v_cache, n_heads,
				 n_kv_heads, head_dim, rel_dim, pos, kv_rows, apply_tau, log_floor,
				 log_alpha, qk_clip, rel_clip, rms_eps);
}

/* -------------------------------------------------------------------------- */
/* ink2_qkrv_kv_commit_ind: ink2_qkrv_kv_commit with the token position read   */
/*   from d_step_args[DECODE_STEP_ARG_POS] (device-resident DecodeStepArgs)   */
/*   instead of a launch argument, so a recorded HIP Graph replays at every    */
/*   position. Same grid and block.                                            */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void ink2_qkrv_kv_commit_ind(float          *q,
									  float          *rel,
									  const float    *k,
									  const float    *v,
									  const float    *q_clip_scale,
									  const float    *rel_clip_scale,
									  uint16_t       *k_cache,
									  uint16_t       *v_cache,
									  const uint32_t *d_step_args,
									  uint32_t        n_heads,
									  uint32_t        n_kv_heads,
									  uint32_t        head_dim,
									  uint32_t        rel_dim,
									  uint32_t        kv_rows,
									  uint32_t        apply_tau,
									  uint32_t        log_floor,
									  float           log_alpha,
									  float           qk_clip,
									  float           rel_clip,
									  float           rms_eps)
{
	ink2_qkrv_kv_commit_impl(q, rel, k, v, q_clip_scale, rel_clip_scale, k_cache, v_cache, n_heads,
				 n_kv_heads, head_dim, rel_dim, d_step_args[DECODE_STEP_ARG_POS], kv_rows,
				 apply_tau, log_floor, log_alpha, qk_clip, rel_clip, rms_eps);
}

/* -------------------------------------------------------------------------- */
/* ink2_attention: relative-bias + sink attention for one (token, head).       */
/*   p = pos + t; keys j in [max(0, p - window + 1), p] (window == 0: [0, p]);  */
/*   keys j >= pos come from the chunk F16 buffer, j < pos from the visit       */
/*   cache slot j % kv_rows. logit = q . k / sqrt(hd) + (p - j < rel_extent ?   */
/*   rel_bias[p - j] . rel : 0); the sink logit joins the softmax without a     */
/*   value; the result is scaled by sigmoid(gate). Online softmax: each of the  */
/*   four waves owns keys j = j0 + wave (mod 4) and the partials merge in LDS.  */
/*   Grid: (n_tokens, n_heads, 1), Block: (128, 1, 1)                          */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void ink2_attention_impl(const float    *q,
						    const float    *rel,
						    const float    *sink,
						    const float    *gate,
						    const uint16_t *k_chunk,
						    const uint16_t *v_chunk,
						    const uint16_t *k_cache,
						    const uint16_t *v_cache,
						    const float    *rel_bias,
						    float          *out,
						    uint32_t        n_heads,
						    uint32_t        n_kv_heads,
						    uint32_t        head_dim,
						    uint32_t        rel_dim,
						    uint32_t        pos,
						    uint32_t        window,
						    uint32_t        kv_rows,
						    uint32_t        rel_extent)
{
	const uint32_t t    = blockIdx.x;
	const uint32_t h    = blockIdx.y;
	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
	const uint32_t kvd  = n_kv_heads * head_dim;
	const uint32_t qd   = n_heads * head_dim;
	const uint32_t g    = h / (n_heads / n_kv_heads);
	const uint32_t p    = pos + t;
	const uint32_t j0   = (window > 0u && p + 1u > window) ? (p + 1u - window) : 0u;
	const float    scale = 1.0f / sqrtf(static_cast<float>(head_dim));

	__shared__ float sh_rel[INK2_MAX_REL];
	__shared__ float sh_m[4];
	__shared__ float sh_l[4];
	__shared__ float sh_acc[4][INK2_MAX_HD];

	const float *qh = q + static_cast<uint64_t>(t) * qd + static_cast<uint64_t>(h) * head_dim;
	const float *rh = rel + (static_cast<uint64_t>(t) * n_heads + h) * rel_dim;
	for (uint32_t r = tid; r < rel_dim; r += blockDim.x)
		sh_rel[r] = rh[r];
	__syncthreads();

	float qreg[INK2_MAX_HD / 32u];
	float acc[INK2_MAX_HD / 32u];
#pragma unroll
	for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
		const uint32_t i = lane + 32u * e;
		qreg[e] = (i < head_dim) ? qh[i] : 0.0f;
		acc[e]  = 0.0f;
	}

	/* Wave 0 seeds the softmax with the sink logit (a key without a value). */
	float m = -INFINITY;
	float l = 0.0f;
	if (wave == 0u) {
		m = sink[static_cast<uint64_t>(t) * n_heads + h];
		l = 1.0f;
	}

	for (uint32_t j = j0 + wave; j <= p; j += 4u) {
		const uint64_t row = (j >= pos) ? (static_cast<uint64_t>(j - pos) * kvd)
						: (static_cast<uint64_t>(j % kv_rows) * kvd);
		const uint16_t *krow = ((j >= pos) ? k_chunk : k_cache) + row + static_cast<uint64_t>(g) * head_dim;
		const uint16_t *vrow = ((j >= pos) ? v_chunk : v_cache) + row + static_cast<uint64_t>(g) * head_dim;

		float s = 0.0f;
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			const uint32_t i = lane + 32u * e;
			if (i < head_dim)
				s = fmaf(qreg[e], f16_bits_to_f32(krow[i]), s);
		}
		s = warp_sum_32(s) * scale;

		const uint32_t dist = p - j;
		if (dist < rel_extent) {
			const float *br = rel_bias + static_cast<uint64_t>(dist) * rel_dim;
			float        bd = 0.0f;
			for (uint32_t r = 0u; r < rel_dim; r++)
				bd = fmaf(br[r], sh_rel[r], bd);
			s += bd;
		}

		const float m_new = fmaxf(m, s);
		const float corr  = expf(m - m_new);
		const float pj    = expf(s - m_new);
		l = l * corr + pj;
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			const uint32_t i = lane + 32u * e;
			if (i < head_dim)
				acc[e] = fmaf(pj, f16_bits_to_f32(vrow[i]), acc[e] * corr);
		}
		m = m_new;
	}

	if (lane == 0u) {
		sh_m[wave] = m;
		sh_l[wave] = l;
	}
#pragma unroll
	for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
		const uint32_t i = lane + 32u * e;
		if (i < head_dim)
			sh_acc[wave][i] = acc[e];
	}
	__syncthreads();

	const float M  = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));
	const float f0 = expf(sh_m[0] - M);
	const float f1 = expf(sh_m[1] - M);
	const float f2 = expf(sh_m[2] - M);
	const float f3 = expf(sh_m[3] - M);
	const float L  = sh_l[0] * f0 + sh_l[1] * f1 + sh_l[2] * f2 + sh_l[3] * f3;
	float *orow = out + static_cast<uint64_t>(t) * qd + static_cast<uint64_t>(h) * head_dim;
	const float *grow = gate + static_cast<uint64_t>(t) * qd + static_cast<uint64_t>(h) * head_dim;
	for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
		const float o = sh_acc[0][i] * f0 + sh_acc[1][i] * f1 + sh_acc[2][i] * f2 + sh_acc[3][i] * f3;
		orow[i] = (o / L) * sigmoid_f32(grow[i]);
	}
}

extern "C" __global__ __launch_bounds__(128) void ink2_attention(const float    *q,
								 const float    *rel,
								 const float    *sink,
								 const float    *gate,
								 const uint16_t *k_chunk,
								 const uint16_t *v_chunk,
								 const uint16_t *k_cache,
								 const uint16_t *v_cache,
								 const float    *rel_bias,
								 float          *out,
								 uint32_t        n_heads,
								 uint32_t        n_kv_heads,
								 uint32_t        head_dim,
								 uint32_t        rel_dim,
								 uint32_t        pos,
								 uint32_t        window,
								 uint32_t        kv_rows,
								 uint32_t        rel_extent)
{
	ink2_attention_impl(q, rel, sink, gate, k_chunk, v_chunk, k_cache, v_cache, rel_bias, out, n_heads,
			    n_kv_heads, head_dim, rel_dim, pos, window, kv_rows, rel_extent);
}

/* -------------------------------------------------------------------------- */
/* ink2_attention_ind: single-token (n_tokens == 1) ink2_attention for a HIP   */
/*   Graph replay. The position comes from d_step_args[DECODE_STEP_ARG_POS];   */
/*   the chunk K / V is the ring slot (pos % kv_rows) that                     */
/*   ink2_qkrv_kv_commit_ind just wrote, so k_cache / v_cache are the only     */
/*   K / V inputs. Grid: (1, n_heads, 1), Block: (128, 1, 1)                   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void ink2_attention_ind(const float    *q,
								     const float    *rel,
								     const float    *sink,
								     const float    *gate,
								     const uint16_t *k_cache,
								     const uint16_t *v_cache,
								     const float    *rel_bias,
								     float          *out,
								     const uint32_t *d_step_args,
								     uint32_t        n_heads,
								     uint32_t        n_kv_heads,
								     uint32_t        head_dim,
								     uint32_t        rel_dim,
								     uint32_t        window,
								     uint32_t        kv_rows,
								     uint32_t        rel_extent)
{
	const uint32_t pos      = d_step_args[DECODE_STEP_ARG_POS];
	const uint64_t slot_off = static_cast<uint64_t>(pos % kv_rows) *
				  static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(head_dim);
	ink2_attention_impl(q, rel, sink, gate, k_cache + slot_off, v_cache + slot_off, k_cache, v_cache,
			    rel_bias, out, n_heads, n_kv_heads, head_dim, rel_dim, pos, window, kv_rows,
			    rel_extent);
}

/* -------------------------------------------------------------------------- */
/* ink2_kv_commit: chunk K / V (F16) -> per-visit cache. Token t lands in ring  */
/*   slot (pos + t) % kv_rows; only the last kv_rows tokens of a chunk are      */
/*   written so every slot has exactly one (latest) writer.                     */
/*   Grid: (ceil((n_tokens - first) * kvd / 256), 1, 1), Block: (256, 1, 1)     */
/*   with first = max(0, n_tokens - kv_rows).                                   */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_kv_commit(const uint16_t *k_chunk,
								 const uint16_t *v_chunk,
								 uint16_t       *k_cache,
								 uint16_t       *v_cache,
								 uint32_t        n_tokens,
								 uint32_t        kvd,
								 uint32_t        pos,
								 uint32_t        kv_rows)
{
	const uint32_t first = (n_tokens > kv_rows) ? (n_tokens - kv_rows) : 0u;
	const uint64_t total = static_cast<uint64_t>(n_tokens - first) * kvd;
	const uint64_t gid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= total)
		return;
	const uint32_t t   = first + static_cast<uint32_t>(gid / kvd);
	const uint32_t i   = static_cast<uint32_t>(gid % kvd);
	const uint64_t dst = static_cast<uint64_t>((pos + t) % kv_rows) * kvd + i;
	const uint64_t src = static_cast<uint64_t>(t) * kvd + i;
	k_cache[dst] = k_chunk[src];
	v_cache[dst] = v_chunk[src];
}

/* -------------------------------------------------------------------------- */
/* ink2_residual_merge: x[i] = replace ? o[i] : x[i] + o[i]                    */
/*   Grid: (ceil(count / 256), 1, 1), Block: (256, 1, 1)                       */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_residual_merge(float       *x,
								      const float *o,
								      uint32_t     count,
								      uint32_t     replace)
{
	const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	x[gid] = (replace != 0u) ? o[gid] : (x[gid] + o[gid]);
}

/* -------------------------------------------------------------------------- */
/* ink2_router: p = sigmoid(logit); top-k by p + selection bias (ties -> lower  */
/*   expert index); weight = p / (sum_topk p + 1e-20) * weights_scale, then the */
/*   per-expert down scale is folded in so the expert down kernel applies it.   */
/*   Grid: (n_tokens, 1, 1), Block: (128, 1, 1); wave 0 selects.                */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void ink2_router(const float *logits,
							      const float *sel_bias,
							      const float *down_scale,
							      int32_t     *expert_ids,
							      float       *expert_weights,
							      uint32_t     n_experts,
							      uint32_t     top_k,
							      uint32_t     norm_weights,
							      float        weights_scale)
{
	const uint32_t t    = blockIdx.x;
	const uint32_t tid  = threadIdx.x;
	const uint32_t lane = tid & 31u;
	if (n_experts > INK2_MAX_EXPERTS || top_k > INK2_MAX_TOPK || top_k > n_experts)
		return;

	__shared__ float sh_prob[INK2_MAX_EXPERTS];
	__shared__ float sh_key[INK2_MAX_EXPERTS];

	const float *row = logits + static_cast<uint64_t>(t) * n_experts;
	for (uint32_t e = tid; e < n_experts; e += blockDim.x) {
		const float pr = sigmoid_f32(row[e]);
		sh_prob[e]     = pr;
		sh_key[e]      = pr + sel_bias[e];
	}
	__syncthreads();
	if ((tid >> 5) != 0u)
		return;

	/* Bit i of `taken` marks expert lane + 32 * i as already selected. */
	uint32_t taken = 0u;
	float    sum   = 0.0f;
	uint32_t my_e  = 0u;
	float    my_p  = 0.0f;
	for (uint32_t k = 0u; k < top_k; k++) {
		float    best_v = -INFINITY;
		uint32_t best_e = 0xFFFFFFFFu;
#pragma unroll
		for (uint32_t i = 0u; i < INK2_MAX_EXPERTS / 32u; i++) {
			const uint32_t e = lane + 32u * i;
			if (e < n_experts && ((taken >> i) & 1u) == 0u) {
				const float kv = sh_key[e];
				if (kv > best_v || (kv == best_v && e < best_e)) {
					best_v = kv;
					best_e = e;
				}
			}
		}
		wave32_argmax_lowidx(best_v, best_e);
		const float pk = sh_prob[best_e];
		if ((best_e & 31u) == lane)
			taken |= 1u << (best_e >> 5);
		if (lane == k) {
			my_e = best_e;
			my_p = pk;
		}
		sum += pk;
	}

	if (lane < top_k) {
		const float    denom = (norm_weights != 0u) ? (sum + 1e-20f) : 1.0f;
		const float    wt    = my_p / denom * weights_scale;
		const float    ds    = (down_scale != nullptr) ? down_scale[my_e] : 1.0f;
		const uint64_t o     = static_cast<uint64_t>(t) * top_k + lane;
		expert_ids[o]        = static_cast<int32_t>(my_e);
		expert_weights[o]    = wt * ds;
	}
}

/* -------------------------------------------------------------------------- */
/* ink2_softcap: z = tanh(z / cap) * cap                                       */
/*   Grid: (ceil(count / 256), 1, 1), Block: (256, 1, 1)                       */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_softcap(float   *z,
							       uint64_t count,
							       float    cap)
{
	const uint64_t gid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= count)
		return;
	z[gid] = tanhf(z[gid] / cap) * cap;
}

#endif /* CINDER_INKLING2_OPS_HIP */
