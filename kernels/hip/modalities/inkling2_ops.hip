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
 *   - ink2_qkrv_prep      Q / relative-state L2 clip + log-length scale, K clip, V RMSNorm; K / V leave as staged
 *                         rows of the cache row format (F16, Q8_0 or Q4_0, K and V independent)
 *   - ink2_qkrv_kv_commit single-token decode fused Q / K / R / V prep + commit into the paged KV cache
 *   - ink2_attention      relative-bias + per-token sink attention over staged chunk rows and the paged
 *                         cache (block table or per-slot ring), sigmoid output gate
 *   - ink2_qkrv_kv_commit_ind, ink2_attention_ind
 *                         the same two decode kernels reading the token position from the
 *                         device-resident DecodeStepArgs (HIP Graph replay, hip_graph_cache.h)
 *   - ink2_kv_commit      staged chunk K / V rows -> paged per-visit cache (ring safe)
 *   - ink2_residual_merge x = replace ? o : x + o
 *   - ink2_router         sigmoid router, biased top-k, normalized weights, optional down-scale folded in
 *   - ink2_softcap        tanh(z / cap) * cap
 * No quantized weight is decoded here: matmuls, embeddings and expert GEMMs go through the
 * format-dispatched quant kernels (quant_<fmt>.hip). All kernels take plain scalar / pointer
 * arguments (hipModuleLaunchKernel ABI) and keep every reduction inside one workgroup.
 */
#ifndef CINDER_INKLING2_OPS_HIP
#define CINDER_INKLING2_OPS_HIP

#include "hip/core/hip_common.hip"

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
/* Paged KV addressing and row stores                                          */
/*   Position p of a slot lives in physical block                              */
/*     ring_blocks != 0 ? ring_base + (p >> 4) % ring_blocks : table[p >> 4]   */
/*   of the visit's [block][Hkv][16 rows][row_bytes] K / V array               */
/*   (kv_pool_row_offset, hip_common.hip). `table` is the slot's row of the    */
/*   block table and is only read by table-addressed (full-attention) visits.  */
/*   A sliding visit keeps a private ring of ring_blocks blocks per slot, so   */
/*   the row of position p is overwritten by position p + 16 * ring_blocks,    */
/*   which its window never reaches. K and V rows are F16, Q8_0 or Q4_0        */
/*   (kv_type_k / kv_type_v, independent of each other); k_row_bytes /         */
/*   v_row_bytes are the bytes of one head's row in that format.               */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ uint32_t ink2_phys_block(const uint32_t *table,
						    uint32_t        ring_blocks,
						    uint32_t        ring_base,
						    uint32_t        pos)
{
	const uint32_t lb = pos >> KV_BLOCK_SHIFT;
	return (ring_blocks != 0u) ? ring_base + (lb % ring_blocks) : table[lb];
}

/* Element d of one cache row; F16 rows are read as halves directly (they are 2-byte aligned). */
__device__ __forceinline__ float ink2_kv_elem(uint32_t kv_type, const uint8_t *row, uint32_t d)
{
	return kv_load_elem(kv_type, row, d);
}

/*
 * Stores one head's prepared row (x[e] is element lane + 32 e, already scaled) into a cache row of `kv_type`.
 * A 32-element Q8_0 / Q4_0 group is exactly register slot e across the wave, so its scale comes from wave
 * reductions and every lane quantizes its own element with the arithmetic of kv_pack_group32 (hence of the CPU
 * reference); Q4_0 pairs element j with j + 16 through one xor exchange. Quantized rows are whole groups (the host
 * rejects other head dimensions). All 32 lanes of the wave must call it together.
 */
__device__ __forceinline__ void ink2_store_kv_row(uint32_t kv_type,
						  const float (&x)[INK2_MAX_HD / 32u],
						  uint32_t len,
						  uint8_t *dst,
						  uint32_t lane)
{
	if (kv_type == KV_TYPE_F16) {
		uint16_t *h = reinterpret_cast<uint16_t *>(dst);
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			const uint32_t i = lane + 32u * e;
			if (i < len)
				h[i] = f32_to_f16_bits(x[e]);
		}
		return;
	}
	if (kv_type == KV_TYPE_BF16) {
		uint16_t *h = reinterpret_cast<uint16_t *>(dst);
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			const uint32_t i = lane + 32u * e;
			if (i < len)
				h[i] = f32_to_bf16_bits(x[e]);
		}
		return;
	}
	if (kv_type == KV_TYPE_F8_E4M3) {
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			const uint32_t i = lane + 32u * e;
			if (i < len)
				dst[i] = kv_f32_to_fp8_e4m3fn(x[e]);
		}
		return;
	}

	const uint32_t n_groups = len >> 5;
	const uint64_t grp_bytes = static_cast<uint64_t>(kv_group_bytes(kv_type));
#pragma unroll
	for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
		if (e >= n_groups)
			continue;
		uint8_t    *blk = dst + static_cast<uint64_t>(e) * grp_bytes;
		const float v   = x[e];
		if (kv_type == KV_TYPE_Q8_0) {
			const float amax = wave32_shfl(wave32_max(fabsf(v)), 0);
			const float d    = amax / 127.0f;
			const float id   = (fabsf(d) >= 1e-30f) ? (1.0f / d) : 0.0f;
			float       scaled = v * id;
			if (!isfinite(scaled))
				scaled = 0.0f;
			else
				scaled = fminf(fmaxf(scaled, -127.0f), 127.0f);
			int32_t qv = static_cast<int32_t>(rintf(scaled));
			if (qv < -127)
				qv = -127;
			else if (qv > 127)
				qv = 127;
			reinterpret_cast<int8_t *>(blk + 2u)[lane] = static_cast<int8_t>(qv);
			if (lane == 0u)
				write_u16_le(blk, f32_to_f16_bits(d));
		} else if (kv_type == KV_TYPE_Q4_0) {
			/* The scale follows the signed element of largest magnitude (the lowest lane on a tie). */
			float    key = fabsf(v);
			uint32_t at  = lane;
			wave32_argmax_lowidx(key, at);
			const float amax_signed = (key > 0.0f) ? wave32_shfl(v, static_cast<int>(at)) : 0.0f;
			const float d           = amax_signed / -8.0f;
			const float id          = (fabsf(d) >= 1e-30f) ? (1.0f / d) : 0.0f;
			const float hi_v        = wave32_shfl_xor(v, 16); /* lane j < 16 receives element j + 16 */
			if (lane < 16u) {
				const float   f0 = v * id + 8.5f;
				const float   f1 = hi_v * id + 8.5f;
				const int32_t lo = !(f0 > 0.0f) ? 0 : ((f0 >= 15.0f) ? 15 : static_cast<int32_t>(f0));
				const int32_t hi = !(f1 > 0.0f) ? 0 : ((f1 >= 15.0f) ? 15 : static_cast<int32_t>(f1));
				blk[2u + lane]   = static_cast<uint8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
			}
			if (lane == 0u)
				write_u16_le(blk, f32_to_f16_bits(d));
		} else {
			/* TQ4 / TQ3: wave32 RHT32 + block RMS scale + Lloyd-Max codebook. */
			float y = kv_rht32_forward_wave(isfinite(v) ? v : 0.0f, lane);
			if (!isfinite(y))
				y = 0.0f;
			const float    sum_sq = wave32_sum_all(y * y);
			const float    sigma  = sqrtf(sum_sq * (1.0f / 32.0f));
			const uint16_t d_bits = isnan(sigma) ? 0u
						: (!(sigma < 65504.0f) ? 0x7BFFu : f32_to_f16_bits(sigma));
			const float    d      = f16_bits_to_f32(d_bits);
			const float    id     = (d >= 1e-30f) ? (1.0f / d) : 0.0f;
			const float    z      = y * id;
			if (kv_type == KV_TYPE_TQ4) {
				const uint32_t idx_lo = kv_tq4_quant_idx(z);
				const uint32_t idx_hi = gpu_shfl_xor(idx_lo, 16);
				if (lane < 16u)
					blk[2u + lane] = static_cast<uint8_t>((idx_lo & 0x0Fu) | ((idx_hi & 0x0Fu) << 4));
				if (lane == 0u)
					write_u16_le(blk, d_bits);
			} else {
				const uint32_t idx         = kv_tq3_quant_idx(z);
				const uint32_t bit         = lane * 3u;
				const uint32_t word_idx    = bit >> 5;
				const uint32_t bit_in_word = bit & 31u;
				uint32_t c0 = (word_idx == 0u) ? (idx << bit_in_word) : 0u;
				uint32_t c1 = (word_idx == 1u)
						      ? (idx << bit_in_word)
						      : ((word_idx == 0u && bit_in_word > 29u) ? (idx >> (32u - bit_in_word)) : 0u);
				uint32_t c2 = (word_idx == 2u)
						      ? (idx << bit_in_word)
						      : ((word_idx == 1u && bit_in_word > 29u) ? (idx >> (32u - bit_in_word)) : 0u);
#pragma unroll
				for (int mask = 16; mask > 0; mask >>= 1) {
					c0 |= gpu_shfl_xor(c0, mask);
					c1 |= gpu_shfl_xor(c1, mask);
					c2 |= gpu_shfl_xor(c2, mask);
				}
				if (lane == 0u) {
					write_u16_le(blk, d_bits);
					write_u16_le(blk + 2u, static_cast<uint16_t>(c0 & 0xFFFFu));
					write_u16_le(blk + 4u, static_cast<uint16_t>(c0 >> 16));
					write_u16_le(blk + 6u, static_cast<uint16_t>(c1 & 0xFFFFu));
					write_u16_le(blk + 8u, static_cast<uint16_t>(c1 >> 16));
					write_u16_le(blk + 10u, static_cast<uint16_t>(c2 & 0xFFFFu));
					write_u16_le(blk + 12u, static_cast<uint16_t>(c2 >> 16));
				}
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* ink2_qkrv_prep: per-head vector preparation, one wave32 per head row.       */
/*   Q   (row kind 0): x *= q_clip[h]; x *= qk_clip / max(|x|, qk_clip); x *= tau   (tau on full layers) */
/*   R   (row kind 1): x *= rel_clip[h]; x *= rel_clip / max(|x|, rel_clip); x *= tau */
/*   K   (row kind 2): x *= qk_clip / max(|x|, qk_clip)            -> K cache row  */
/*   V   (row kind 3): x / rms(x) (eps)                            -> V cache row  */
/*   tau = 1 + alpha * ln(max(1, (pos + t + 1) / floor)).                      */
/*   Q and R are updated in place; K / V are read from F32 and stored as cache */
/*   rows (F16 / Q8_0 / Q4_0): head h of the token's row is h * (k|v)_head_stride */
/*   bytes after k_dst / v_dst. The chunk kernel stages the rows of token t at */
/*   (t * Hkv + h) * row_bytes; the decode kernel writes the cache row of its  */
/*   position directly.                                                        */
/*   Grid: (ceil((2 H + 2 Hkv) / 4), n_tokens, 1), Block: (128, 1, 1)          */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void ink2_qkrv_prep_impl(float       *q,
						    float       *rel,
						    const float *k,
						    const float *v,
						    const float *q_clip_scale,
						    const float *rel_clip_scale,
						    uint8_t     *k_dst,
						    uint32_t     k_head_stride,
						    uint32_t     kv_type_k,
						    uint8_t     *v_dst,
						    uint32_t     v_head_stride,
						    uint32_t     kv_type_v,
						    uint32_t     t,
						    uint32_t     n_heads,
						    uint32_t     n_kv_heads,
						    uint32_t     head_dim,
						    uint32_t     rel_dim,
						    uint32_t     abs_pos,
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
		tau = 1.0f + log_alpha * logf(fmaxf(1.0f, static_cast<float>(abs_pos + 1u) /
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
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++)
			x[e] *= s;
		ink2_store_kv_row(kv_type_v, x, len, v_dst + static_cast<uint64_t>(h) * v_head_stride, lane);
		return;
	}

	const float thr = is_r ? rel_clip : qk_clip;
	const float f   = thr / fmaxf(sqrtf(ss), thr);
	if (is_k) {
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++)
			x[e] *= f;
		ink2_store_kv_row(kv_type_k, x, len, k_dst + static_cast<uint64_t>(h) * k_head_stride, lane);
		return;
	}
#pragma unroll
	for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
		const uint32_t i = lane + 32u * e;
		if (i >= len)
			continue;
		float a = x[e] * f;
		if (apply_tau != 0u)
			a *= tau;
		(is_q ? q : rel)[off + i] = a;
	}
}

extern "C" __global__ __launch_bounds__(128) void ink2_qkrv_prep(float          *q,
								 float          *rel,
								 const float    *k,
								 const float    *v,
								 const float    *q_clip_scale,
								 const float    *rel_clip_scale,
								 uint8_t        *k_out,
								 uint8_t        *v_out,
								 uint32_t        n_heads,
								 uint32_t        n_kv_heads,
								 uint32_t        head_dim,
								 uint32_t        rel_dim,
								 uint32_t        pos,
								 uint32_t        apply_tau,
								 uint32_t        log_floor,
								 uint32_t        kv_type_k,
								 uint32_t        kv_type_v,
								 uint32_t        k_row_bytes,
								 uint32_t        v_row_bytes,
								 float           log_alpha,
								 float           qk_clip,
								 float           rel_clip,
								 float           rms_eps)
{
	const uint32_t t = blockIdx.y;
	ink2_qkrv_prep_impl(q, rel, k, v, q_clip_scale, rel_clip_scale,
			    k_out + static_cast<uint64_t>(t) * n_kv_heads * k_row_bytes, k_row_bytes, kv_type_k,
			    v_out + static_cast<uint64_t>(t) * n_kv_heads * v_row_bytes, v_row_bytes, kv_type_v,
			    t, n_heads, n_kv_heads, head_dim, rel_dim, pos + t, apply_tau, log_floor, log_alpha,
			    qk_clip, rel_clip, rms_eps);
}

/* -------------------------------------------------------------------------- */
/* ink2_qkrv_kv_commit: single-token decode (n_tokens == 1) fused Q/K/R/V     */
/*   preparation writing the token's K / V rows straight into the visit's      */
/*   paged cache at position `pos`. ink2_attention then reads the token's own  */
/*   key back from the cache (cache_end = pos + 1). Safe before the attention  */
/*   because the row of `pos` overwrites a position (pos - 16 * ring_blocks on  */
/*   a ring) that no window reaches.                                           */
/*   Grid: (ceil((2 H + 2 Hkv) / 4), 1, 1), Block: (128, 1, 1)                 */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ void ink2_qkrv_kv_commit_impl(float          *q,
							 float          *rel,
							 const float    *k,
							 const float    *v,
							 const float    *q_clip_scale,
							 const float    *rel_clip_scale,
							 uint8_t        *k_cache,
							 uint8_t        *v_cache,
							 const uint32_t *table,
							 uint32_t        n_heads,
							 uint32_t        n_kv_heads,
							 uint32_t        head_dim,
							 uint32_t        rel_dim,
							 uint32_t        pos,
							 uint32_t        apply_tau,
							 uint32_t        log_floor,
							 uint32_t        kv_type_k,
							 uint32_t        kv_type_v,
							 uint32_t        k_row_bytes,
							 uint32_t        v_row_bytes,
							 uint32_t        ring_blocks,
							 uint32_t        ring_base,
							 float           log_alpha,
							 float           qk_clip,
							 float           rel_clip,
							 float           rms_eps)
{
	const uint32_t phys = ink2_phys_block(table, ring_blocks, ring_base, pos);
	const uint32_t off  = pos & (KV_BLOCK_SIZE - 1u);
	ink2_qkrv_prep_impl(q, rel, k, v, q_clip_scale, rel_clip_scale,
			    k_cache + kv_pool_row_offset(phys, 0u, off, n_kv_heads, k_row_bytes),
			    KV_BLOCK_SIZE * k_row_bytes, kv_type_k,
			    v_cache + kv_pool_row_offset(phys, 0u, off, n_kv_heads, v_row_bytes),
			    KV_BLOCK_SIZE * v_row_bytes, kv_type_v,
			    0u, n_heads, n_kv_heads, head_dim, rel_dim, pos, apply_tau, log_floor, log_alpha,
			    qk_clip, rel_clip, rms_eps);
}

extern "C" __global__ __launch_bounds__(128) void ink2_qkrv_kv_commit(float          *q,
								      float          *rel,
								      const float    *k,
								      const float    *v,
								      const float    *q_clip_scale,
								      const float    *rel_clip_scale,
								      uint8_t        *k_cache,
								      uint8_t        *v_cache,
								      const uint32_t *table,
								      uint32_t        n_heads,
								      uint32_t        n_kv_heads,
								      uint32_t        head_dim,
								      uint32_t        rel_dim,
								      uint32_t        pos,
								      uint32_t        apply_tau,
								      uint32_t        log_floor,
								      uint32_t        kv_type_k,
								      uint32_t        kv_type_v,
								      uint32_t        k_row_bytes,
								      uint32_t        v_row_bytes,
								      uint32_t        ring_blocks,
								      uint32_t        ring_base,
								      float           log_alpha,
								      float           qk_clip,
								      float           rel_clip,
								      float           rms_eps)
{
	ink2_qkrv_kv_commit_impl(q, rel, k, v, q_clip_scale, rel_clip_scale, k_cache, v_cache, table, n_heads,
				 n_kv_heads, head_dim, rel_dim, pos, apply_tau, log_floor, kv_type_k, kv_type_v,
				 k_row_bytes, v_row_bytes, ring_blocks, ring_base, log_alpha, qk_clip, rel_clip,
				 rms_eps);
}

/* -------------------------------------------------------------------------- */
/* ink2_qkrv_kv_commit_ind: ink2_qkrv_kv_commit with the token position read   */
/*   from d_step_args[DECODE_STEP_ARG_POS] (device-resident DecodeStepArgs)   */
/*   instead of a launch argument, so a recorded HIP Graph replays at every    */
/*   position. The block table is read at replay time too: the host uploads    */
/*   its new entries ahead of the graph launch, so a table that grows needs    */
/*   no new recording. Same grid and block.                                    */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void ink2_qkrv_kv_commit_ind(float          *q,
									  float          *rel,
									  const float    *k,
									  const float    *v,
									  const float    *q_clip_scale,
									  const float    *rel_clip_scale,
									  uint8_t        *k_cache,
									  uint8_t        *v_cache,
									  const uint32_t *table,
									  const uint32_t *d_step_args,
									  uint32_t        n_heads,
									  uint32_t        n_kv_heads,
									  uint32_t        head_dim,
									  uint32_t        rel_dim,
									  uint32_t        apply_tau,
									  uint32_t        log_floor,
									  uint32_t        kv_type_k,
									  uint32_t        kv_type_v,
									  uint32_t        k_row_bytes,
									  uint32_t        v_row_bytes,
									  uint32_t        ring_blocks,
									  uint32_t        ring_base,
									  float           log_alpha,
									  float           qk_clip,
									  float           rel_clip,
									  float           rms_eps)
{
	ink2_qkrv_kv_commit_impl(q, rel, k, v, q_clip_scale, rel_clip_scale, k_cache, v_cache, table, n_heads,
				 n_kv_heads, head_dim, rel_dim, d_step_args[DECODE_STEP_ARG_POS], apply_tau,
				 log_floor, kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, ring_blocks, ring_base,
				 log_alpha, qk_clip, rel_clip, rms_eps);
}

/* -------------------------------------------------------------------------- */
/* ink2_attention: relative-bias + sink attention for one (token, head).       */
/*   p = pos + t; keys j in [max(0, p - window + 1), p] (window == 0: [0, p]);  */
/*   keys j >= cache_end come from the chunk's staged rows (row j - pos of     */
/*   k_staged / v_staged), the others from the paged visit cache (k_cache /    */
/*   v_cache through ink2_phys_block); both hold F16 / Q8_0 / Q4_0 rows that    */
/*   are dequantized on read. A chunk passes cache_end = pos (its own keys are */
/*   still staged); the fused decode commit has already written the token, so  */
/*   decode passes pos + 1. logit = q . k / sqrt(hd) + (p - j < rel_extent ?    */
/*   rel_bias[p - j] . rel : 0); the sink logit joins the softmax without a     */
/*   value; the result is scaled by sigmoid(gate). Online softmax: each of the  */
/*   four waves owns keys j = j0 + wave (mod 4) and the partials merge in LDS.  */
/*   Grid: (n_tokens, n_heads, 1), Block: (128, 1, 1)                          */
/* -------------------------------------------------------------------------- */

__device__ __forceinline__ const uint8_t *ink2_kv_row(const uint8_t  *staged,
						      const uint8_t  *cache,
						      const uint32_t *table,
						      uint32_t        j,
						      uint32_t        pos,
						      uint32_t        cache_end,
						      uint32_t        g,
						      uint32_t        n_kv_heads,
						      uint32_t        row_bytes,
						      uint32_t        ring_blocks,
						      uint32_t        ring_base)
{
	if (j >= cache_end)
		return staged + (static_cast<uint64_t>(j - pos) * n_kv_heads + g) * row_bytes;
	const uint32_t phys = ink2_phys_block(table, ring_blocks, ring_base, j);
	return cache + kv_pool_row_offset(phys, g, j & (KV_BLOCK_SIZE - 1u), n_kv_heads, row_bytes);
}

__device__ __forceinline__ void ink2_attention_impl(const float    *q,
						    const float    *rel,
						    const float    *sink,
						    const float    *gate,
						    const uint8_t  *k_staged,
						    const uint8_t  *v_staged,
						    const uint8_t  *k_cache,
						    const uint8_t  *v_cache,
						    const uint32_t *table,
						    const float    *rel_bias,
						    float          *out,
						    uint32_t        n_heads,
						    uint32_t        n_kv_heads,
						    uint32_t        head_dim,
						    uint32_t        rel_dim,
						    uint32_t        pos,
						    uint32_t        window,
						    uint32_t        cache_end,
						    uint32_t        kv_type_k,
						    uint32_t        kv_type_v,
						    uint32_t        k_row_bytes,
						    uint32_t        v_row_bytes,
						    uint32_t        ring_blocks,
						    uint32_t        ring_base,
						    uint32_t        rel_extent)
{
	const uint32_t t    = blockIdx.x;
	const uint32_t h    = blockIdx.y;
	const uint32_t tid  = threadIdx.x;
	const uint32_t wave = tid >> 5;
	const uint32_t lane = tid & 31u;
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
	if (kv_type_is_rotated(kv_type_k) && ((head_dim & 31u) == 0u)) {
		const uint32_t n_groups = head_dim >> 5;
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			if (e < n_groups)
				qreg[e] = kv_rht32_forward_wave(qreg[e], lane);
		}
	}

	/* Wave 0 seeds the softmax with the sink logit (a key without a value). */
	float m = -INFINITY;
	float l = 0.0f;
	if (wave == 0u) {
		m = sink[static_cast<uint64_t>(t) * n_heads + h];
		l = 1.0f;
	}

	for (uint32_t j = j0 + wave; j <= p; j += 4u) {
		const uint8_t *krow = ink2_kv_row(k_staged, k_cache, table, j, pos, cache_end, g, n_kv_heads,
						  k_row_bytes, ring_blocks, ring_base);
		const uint8_t *vrow = ink2_kv_row(v_staged, v_cache, table, j, pos, cache_end, g, n_kv_heads,
						  v_row_bytes, ring_blocks, ring_base);

		float s = 0.0f;
#pragma unroll
		for (uint32_t e = 0u; e < INK2_MAX_HD / 32u; e++) {
			const uint32_t i = lane + 32u * e;
			if (i < head_dim)
				s = fmaf(qreg[e], ink2_kv_elem(kv_type_k, krow, i), s);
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
				acc[e] = fmaf(pj, ink2_kv_elem(kv_type_v, vrow, i), acc[e] * corr);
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
	const bool rot_v = kv_type_is_rotated(kv_type_v) && ((head_dim & 31u) == 0u);
	for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
		const float o = sh_acc[0][i] * f0 + sh_acc[1][i] * f1 + sh_acc[2][i] * f2 + sh_acc[3][i] * f3;
		float val = o / L;
		if (rot_v)
			val = kv_rht32_inverse_wave(val, lane);
		orow[i] = val * sigmoid_f32(grow[i]);
	}
}

extern "C" __global__ __launch_bounds__(128) void ink2_attention(const float    *q,
								 const float    *rel,
								 const float    *sink,
								 const float    *gate,
								 const uint8_t  *k_staged,
								 const uint8_t  *v_staged,
								 const uint8_t  *k_cache,
								 const uint8_t  *v_cache,
								 const float    *rel_bias,
								 float          *out,
								 const uint32_t *table,
								 uint32_t        n_heads,
								 uint32_t        n_kv_heads,
								 uint32_t        head_dim,
								 uint32_t        rel_dim,
								 uint32_t        pos,
								 uint32_t        window,
								 uint32_t        cache_end,
								 uint32_t        kv_type_k,
								 uint32_t        kv_type_v,
								 uint32_t        k_row_bytes,
								 uint32_t        v_row_bytes,
								 uint32_t        ring_blocks,
								 uint32_t        ring_base,
								 uint32_t        rel_extent)
{
	ink2_attention_impl(q, rel, sink, gate, k_staged, v_staged, k_cache, v_cache, table, rel_bias, out,
			    n_heads, n_kv_heads, head_dim, rel_dim, pos, window, cache_end, kv_type_k, kv_type_v,
			    k_row_bytes, v_row_bytes, ring_blocks, ring_base, rel_extent);
}

/* -------------------------------------------------------------------------- */
/* ink2_attention_ind: single-token (n_tokens == 1) ink2_attention for a HIP   */
/*   Graph replay. The position comes from d_step_args[DECODE_STEP_ARG_POS]    */
/*   and every key, the token's own included, from the paged cache that        */
/*   ink2_qkrv_kv_commit_ind just wrote (cache_end = pos + 1, so no staged     */
/*   rows are read). Grid: (1, n_heads, 1), Block: (128, 1, 1)                 */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(128) void ink2_attention_ind(const float    *q,
								     const float    *rel,
								     const float    *sink,
								     const float    *gate,
								     const uint8_t  *k_cache,
								     const uint8_t  *v_cache,
								     const float    *rel_bias,
								     float          *out,
								     const uint32_t *table,
								     const uint32_t *d_step_args,
								     uint32_t        n_heads,
								     uint32_t        n_kv_heads,
								     uint32_t        head_dim,
								     uint32_t        rel_dim,
								     uint32_t        window,
								     uint32_t        kv_type_k,
								     uint32_t        kv_type_v,
								     uint32_t        k_row_bytes,
								     uint32_t        v_row_bytes,
								     uint32_t        ring_blocks,
								     uint32_t        ring_base,
								     uint32_t        rel_extent)
{
	const uint32_t pos = d_step_args[DECODE_STEP_ARG_POS];
	ink2_attention_impl(q, rel, sink, gate, k_cache, v_cache, k_cache, v_cache, table, rel_bias, out, n_heads,
			    n_kv_heads, head_dim, rel_dim, pos, window, d_step_args[DECODE_STEP_ARG_N_KV],
			    kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, ring_blocks, ring_base, rel_extent);
}

/* -------------------------------------------------------------------------- */
/* ink2_kv_commit: copies the staged K / V rows of chunk tokens [first, first + */
/*   n_write) into the visit's paged cache (position pos + t). A sliding visit  */
/*   commits only the last 16 * ring_blocks tokens of a chunk, so the newest    */
/*   writer wins a wrapping ring and every row has exactly one writer. One      */
/*   thread moves one 16-bit word of one (token, head) row (rows are 2-byte     */
/*   multiples in every format).                                                */
/*   Grid: (ceil(n_write * Hkv * max(k, v words) / 256), 1, 1), Block: (256, 1, 1) */
/* -------------------------------------------------------------------------- */

extern "C" __global__ __launch_bounds__(256) void ink2_kv_commit(const uint8_t  *k_staged,
								 const uint8_t  *v_staged,
								 uint8_t        *k_cache,
								 uint8_t        *v_cache,
								 const uint32_t *table,
								 uint32_t        n_kv_heads,
								 uint32_t        k_row_bytes,
								 uint32_t        v_row_bytes,
								 uint32_t        ring_blocks,
								 uint32_t        ring_base,
								 uint32_t        pos,
								 uint32_t        first,
								 uint32_t        n_write)
{
	if (((k_row_bytes | v_row_bytes) & 1u) != 0u) {
		const uint32_t bytes   = (k_row_bytes > v_row_bytes) ? k_row_bytes : v_row_bytes;
		const uint64_t per_tok = static_cast<uint64_t>(n_kv_heads) * bytes;
		const uint64_t gid     = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
		if (gid >= static_cast<uint64_t>(n_write) * per_tok)
			return;
		const uint32_t tt   = first + static_cast<uint32_t>(gid / per_tok);
		const uint32_t rem  = static_cast<uint32_t>(gid % per_tok);
		const uint32_t g    = rem / bytes;
		const uint32_t b    = rem % bytes;
		const uint32_t p    = pos + tt;
		const uint32_t phys = ink2_phys_block(table, ring_blocks, ring_base, p);
		const uint32_t off  = p & (KV_BLOCK_SIZE - 1u);
		const uint64_t src  = static_cast<uint64_t>(tt) * n_kv_heads + g;
		if (b < k_row_bytes) {
			const uint8_t *s = k_staged + src * k_row_bytes;
			uint8_t       *d = k_cache + kv_pool_row_offset(phys, g, off, n_kv_heads, k_row_bytes);
			d[b] = s[b];
		}
		if (b < v_row_bytes) {
			const uint8_t *s = v_staged + src * v_row_bytes;
			uint8_t       *d = v_cache + kv_pool_row_offset(phys, g, off, n_kv_heads, v_row_bytes);
			d[b] = s[b];
		}
		return;
	}
	const uint32_t k_words = k_row_bytes >> 1;
	const uint32_t v_words = v_row_bytes >> 1;
	const uint32_t words   = (k_words > v_words) ? k_words : v_words;
	const uint64_t per_tok = static_cast<uint64_t>(n_kv_heads) * words;
	const uint64_t gid     = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (gid >= static_cast<uint64_t>(n_write) * per_tok)
		return;
	const uint32_t tt   = first + static_cast<uint32_t>(gid / per_tok);
	const uint32_t rem  = static_cast<uint32_t>(gid % per_tok);
	const uint32_t g    = rem / words;
	const uint32_t w    = rem % words;
	const uint32_t p    = pos + tt;
	const uint32_t phys = ink2_phys_block(table, ring_blocks, ring_base, p);
	const uint32_t off  = p & (KV_BLOCK_SIZE - 1u);
	const uint64_t src  = static_cast<uint64_t>(tt) * n_kv_heads + g;
	if (w < k_words) {
		const uint16_t *s = reinterpret_cast<const uint16_t *>(k_staged + src * k_row_bytes);
		uint16_t       *d = reinterpret_cast<uint16_t *>(k_cache +
								 kv_pool_row_offset(phys, g, off, n_kv_heads, k_row_bytes));
		d[w] = s[w];
	}
	if (w < v_words) {
		const uint16_t *s = reinterpret_cast<const uint16_t *>(v_staged + src * v_row_bytes);
		uint16_t       *d = reinterpret_cast<uint16_t *>(v_cache +
								 kv_pool_row_offset(phys, g, off, n_kv_heads, v_row_bytes));
		d[w] = s[w];
	}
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
