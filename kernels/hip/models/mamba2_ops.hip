/*
 * Cinder: engine/kernels/mamba2_ops.hip
 *
 * Mamba-2 / ShortConv hybrid kernels for the R9700 (gfx1201, Wave32) and CUDA backends:
 *   - Nemotron-H / Nemotron-3, Granite 4.0 Hybrid and Bamba Mamba-2 mixers
 *     (causal conv1d + SiLU, scalar-decay SSM decode, exact chunked SSD prefill, gated grouped RMSNorm)
 *   - LFM2 / LFM2.5 / LFM2-MoE gated short convolution
 *   - Non-gated ReLU^2 activation and the scaled residual add (Granite residual multiplier)
 *
 * Numerics follow engine/backend_cpu.cpp run_mamba2_layer / run_shortconv_layer. All kernels are
 * scratch-free on gfx1201: the SSM state of one (head, row) lives in a fixed set of per-lane registers
 * reached only through unrolled constant indices (lane l owns n = l, l + 32, ...), and every shared
 * array is static and far below 48 KiB.
 *
 * Included by r9700_ops.hip; depends only on hip_common.hip.
 */
#ifndef CINDER_MAMBA2_OPS_HIP
#define CINDER_MAMBA2_OPS_HIP

#include "hip/core/hip_common.hip"

/* d_state values per lane: lane l owns state columns l, l + 32, ..., so d_state <= 32 * kMamba2StateRegs. */
#define kMamba2StateRegs 8u
/* Tokens per SSD chunk: one lane per token of the chunk. */
#define kMamba2ChunkTokens 32u
/* (head, row) pairs per block: one wave each. */
#define kMamba2RowsPerBlock 8u

/* -------------------------------------------------------------------------- */
/* Shared depthwise causal conv step                                          */
/* -------------------------------------------------------------------------- */

/*
 * One token of a depthwise causal conv1d of kernel length conv_k = conv_hist + 1 over a rolling history cs[0..conv_hist):
 * acc = bias + sum_m cs[m] * w[m] + x_cur * w[conv_hist]; the history then shifts and x_cur enters it.
 */
__device__ __forceinline__ float mamba2_conv_step(float *cs, const float *wc, float bias, float x_cur, uint32_t conv_hist)
{
	float acc = bias;
	if (conv_hist == 0u)
		return fmaf(x_cur, wc[0], acc);
	for (uint32_t m = 0u; m < conv_hist; m++)
		acc = fmaf(cs[m], wc[m], acc);
	acc = fmaf(x_cur, wc[conv_hist], acc);
	for (uint32_t m = 0u; m + 1u < conv_hist; m++)
		cs[m] = cs[m + 1u];
	cs[conv_hist - 1u] = x_cur;
	return acc;
}

__device__ __forceinline__ void mamba2_conv_record(float *hist, const float *cs, uint32_t conv_hist)
{
	for (uint32_t m = 0u; m < conv_hist; m++)
		hist[m] = cs[m];
}

/* -------------------------------------------------------------------------- */
/* 1. Mamba-2 causal depthwise conv1d + rolling state + SiLU                  */
/* -------------------------------------------------------------------------- */

/*
 * xBC channels of the in_proj output rows (proj + row * in_stride + in_offset) through the depthwise conv.
 * slot_ids == nullptr: one slot (conv_state is that slot's [channels][conv_hist] history), rows are consecutive tokens
 *   run in order by the channel's thread; optionally each post-token history lands in hist_conv slot hist_slot_offset + t.
 * slot_ids != nullptr: multi-slot decode, row blockIdx.y is one token of slot slot_ids[row]; conv_state spans all slots.
 */
extern "C" __global__ __launch_bounds__(256) void mamba2_conv1d_silu_f32(const float    *proj,
									  const float    *conv_w,
									  const float    *conv_bias,
									  float          *conv_state,
									  float          *out,
									  float          *hist_conv,
									  const uint32_t *slot_ids,
									  uint32_t        n_rows,
									  uint32_t        channels,
									  uint32_t        in_stride,
									  uint32_t        in_offset,
									  uint32_t        conv_k,
									  uint32_t        record_history,
									  uint32_t        max_hist_slots,
									  uint32_t        hist_slot_offset)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= channels)
		return;
	const uint32_t conv_hist = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_elems = static_cast<uint64_t>(channels) * conv_hist;
	const float   *wc         = conv_w + static_cast<uint64_t>(c) * conv_k;
	const float    bias       = (conv_bias != nullptr) ? conv_bias[c] : 0.0f;

	if (slot_ids != nullptr) {
		const uint32_t row = blockIdx.y;
		if (row >= n_rows)
			return;
		float      *cs    = conv_state + static_cast<uint64_t>(slot_ids[row]) * slot_elems + static_cast<uint64_t>(c) * conv_hist;
		const float x_cur = proj[static_cast<uint64_t>(row) * in_stride + in_offset + c];
		out[static_cast<uint64_t>(row) * channels + c] = silu_f32(mamba2_conv_step(cs, wc, bias, x_cur, conv_hist));
		return;
	}

	float *cs = conv_state + static_cast<uint64_t>(c) * conv_hist;
	for (uint32_t t = 0u; t < n_rows; t++) {
		const float x_cur = proj[static_cast<uint64_t>(t) * in_stride + in_offset + c];
		out[static_cast<uint64_t>(t) * channels + c] = silu_f32(mamba2_conv_step(cs, wc, bias, x_cur, conv_hist));
		const uint32_t slot = hist_slot_offset + t;
		if (record_history != 0u && slot < max_hist_slots)
			mamba2_conv_record(hist_conv + static_cast<uint64_t>(slot) * slot_elems + static_cast<uint64_t>(c) * conv_hist, cs,
					   conv_hist);
	}
}

/* -------------------------------------------------------------------------- */
/* 2. Mamba-2 scalar-decay SSM: single-slot token loop and multi-slot decode  */
/* -------------------------------------------------------------------------- */

/* dt = softplus(dt_raw + dt_bias) with the oracle's clamps; dt_max == 0 (or negative) means unbounded. */
__device__ __forceinline__ float mamba2_dt(float dt_raw, float dt_bias, float dt_min, float dt_max)
{
	const float dt_in = dt_raw + dt_bias;
	float       dt    = (dt_in > 20.0f) ? dt_in : log1pf(expf(dt_in));
	if (dt < dt_min)
		dt = dt_min;
	if (dt_max > 0.0f && dt > dt_max)
		dt = dt_max;
	return dt;
}

__device__ __forceinline__ float mamba2_state_round(float v, uint32_t is_bf16)
{
	return (is_bf16 != 0u) ? bf16_bits_to_f32(f32_to_bf16_bits(v)) : v;
}

/*
 * One wave per (head, row of head_dim): lane l keeps the state columns n = l + 32 * j in registers, so a token is
 * S = dA * S + (dt * x) * B and y = wave_sum(S . C) + D * x with no local array.
 * Single slot (slot_ids == nullptr): state is the slot's [heads][head_dim][d_state] block and the wave runs n_rows tokens in order.
 * Multi slot: row blockIdx.z is one token of slot slot_ids[row] inside the slot-strided state array.
 * is_bf16 selects the live BF16 state (the oracle rounds the carried state to BF16 after every token).
 */
template <uint32_t kIsBf16>
__device__ __forceinline__ void mamba2_ssm_body(const float    *proj,
						const float    *xbc,
						const float    *dt_bias,
						const float    *ssm_a,
						const float    *ssm_d,
						uint8_t        *state,
						float          *y,
						uint8_t        *hist_s,
						const uint32_t *slot_ids,
						uint32_t        n_rows,
						uint32_t        d_inner,
						uint32_t        d_conv_in,
						uint32_t        in_proj_dim,
						uint32_t        n_heads,
						uint32_t        head_dim,
						uint32_t        n_groups,
						uint32_t        d_state,
						float           dt_min,
						float           dt_max,
						uint32_t        record_history,
						uint32_t        max_hist_slots,
						uint32_t        hist_slot_offset)
{
	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t di   = blockIdx.y * kMamba2RowsPerBlock + (threadIdx.x >> 5);
	const uint32_t h    = blockIdx.x;
	if (di >= head_dim)
		return;

	const uint32_t h_per_g    = (n_groups > 0u) ? (n_heads / n_groups) : 1u;
	const uint32_t g          = (h_per_g > 0u) ? (h / h_per_g) : 0u;
	const uint64_t slot_elems = static_cast<uint64_t>(n_heads) * head_dim * d_state;
	const bool     batched    = (slot_ids != nullptr);
	uint64_t       row_base   = (static_cast<uint64_t>(h) * head_dim + di) * d_state;
	if (batched)
		row_base += static_cast<uint64_t>(slot_ids[blockIdx.z]) * slot_elems;

	float S[kMamba2StateRegs];
#pragma unroll
	for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
		const uint32_t n = lane + 32u * j;
		S[j]             = (n < d_state) ? state_load_f32(state, row_base + n, kIsBf16) : 0.0f;
	}

	const float A_h = ssm_a[h];
	const float D_h = ssm_d[h];
	const float bias_h = dt_bias[h];
	const uint32_t t_count = batched ? 1u : n_rows;
	for (uint32_t t = 0u; t < t_count; t++) {
		const uint32_t row = batched ? blockIdx.z : t;
		const float   *pt  = proj + static_cast<uint64_t>(row) * in_proj_dim;
		const float   *xr  = xbc + static_cast<uint64_t>(row) * d_conv_in;
		const float   *B_g = xr + d_inner + static_cast<uint64_t>(g) * d_state;
		const float   *C_g = xr + d_inner + static_cast<uint64_t>(n_groups) * d_state + static_cast<uint64_t>(g) * d_state;

		const float dt   = mamba2_dt(pt[d_inner + d_conv_in + h], bias_h, dt_min, dt_max);
		const float dA   = expf(dt * A_h);
		const float x_d  = xr[static_cast<uint64_t>(h) * head_dim + di];
		const float dt_x = dt * x_d;

		float acc = 0.0f;
#pragma unroll
		for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
			const uint32_t n = lane + 32u * j;
			if (n < d_state) {
				const float sn = dA * S[j] + dt_x * B_g[n];
				acc            = fmaf(sn, C_g[n], acc);
				S[j]           = mamba2_state_round(sn, kIsBf16);
			}
		}
		const float tot = wave32_sum_all(acc);
		if (lane == 0u)
			y[static_cast<uint64_t>(row) * d_inner + static_cast<uint64_t>(h) * head_dim + di] = tot + D_h * x_d;

		const uint32_t slot = hist_slot_offset + t;
		if (!batched && record_history != 0u && slot < max_hist_slots) {
#pragma unroll
			for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
				const uint32_t n = lane + 32u * j;
				if (n < d_state)
					state_store_f32(hist_s, static_cast<uint64_t>(slot) * slot_elems + row_base + n, S[j], kIsBf16);
			}
		}
	}

#pragma unroll
	for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
		const uint32_t n = lane + 32u * j;
		if (n < d_state)
			state_store_f32(state, row_base + n, S[j], kIsBf16);
	}
}

extern "C" __global__ __launch_bounds__(256) void mamba2_decode_ssm_f32(const float    *proj,
									 const float    *xbc,
									 const float    *dt_bias,
									 const float    *ssm_a,
									 const float    *ssm_d,
									 uint8_t        *state,
									 float          *y,
									 uint8_t        *hist_s,
									 const uint32_t *slot_ids,
									 uint32_t        n_rows,
									 uint32_t        d_inner,
									 uint32_t        d_conv_in,
									 uint32_t        in_proj_dim,
									 uint32_t        n_heads,
									 uint32_t        head_dim,
									 uint32_t        n_groups,
									 uint32_t        d_state,
									 float           dt_min,
									 float           dt_max,
									 uint32_t        record_history,
									 uint32_t        max_hist_slots,
									 uint32_t        hist_slot_offset)
{
	mamba2_ssm_body<0u>(proj, xbc, dt_bias, ssm_a, ssm_d, state, y, hist_s, slot_ids, n_rows, d_inner, d_conv_in, in_proj_dim,
			    n_heads, head_dim, n_groups, d_state, dt_min, dt_max, record_history, max_hist_slots, hist_slot_offset);
}

extern "C" __global__ __launch_bounds__(256) void mamba2_decode_ssm_bf16(const float    *proj,
									  const float    *xbc,
									  const float    *dt_bias,
									  const float    *ssm_a,
									  const float    *ssm_d,
									  uint8_t        *state,
									  float          *y,
									  uint8_t        *hist_s,
									  const uint32_t *slot_ids,
									  uint32_t        n_rows,
									  uint32_t        d_inner,
									  uint32_t        d_conv_in,
									  uint32_t        in_proj_dim,
									  uint32_t        n_heads,
									  uint32_t        head_dim,
									  uint32_t        n_groups,
									  uint32_t        d_state,
									  float           dt_min,
									  float           dt_max,
									  uint32_t        record_history,
									  uint32_t        max_hist_slots,
									  uint32_t        hist_slot_offset)
{
	mamba2_ssm_body<1u>(proj, xbc, dt_bias, ssm_a, ssm_d, state, y, hist_s, slot_ids, n_rows, d_inner, d_conv_in, in_proj_dim,
			    n_heads, head_dim, n_groups, d_state, dt_min, dt_max, record_history, max_hist_slots, hist_slot_offset);
}

/* -------------------------------------------------------------------------- */
/* 3. Mamba-2 chunked SSD prefill                                             */
/* -------------------------------------------------------------------------- */

/*
 * Exact chunked state-space duality over 32-token chunks of one slot. With la_t the inclusive prefix of dt * A inside the chunk,
 *   y_t   = exp(la_t) * (S0 . C_t) + sum_{s <= t} exp(la_t - la_s) * dt_s * (C_t . B_s) * x_s + D * x_t
 *   S_end = exp(la_T) * S0 + sum_s exp(la_T - la_s) * dt_s * x_s * B_s
 * which is the oracle's per-token recurrence unrolled over the chunk. A block owns one head and 8 rows of head_dim; the 32 x 32
 * score matrix M[t][s] = exp(la_t - la_s) * dt_s * (C_t . B_s) is shared by its waves through LDS (4.2 KiB). Each wave keeps its
 * row's state in registers (lane l: columns l + 32 * j), carries it across chunks, and with a BF16 live state rounds it to BF16
 * at every chunk boundary (the oracle rounds per token, so BF16 chunked output differs from it at BF16 resolution).
 */
template <uint32_t kIsBf16>
__device__ __forceinline__ void mamba2_ssd_body(const float *proj,
						const float *xbc,
						const float *dt_bias,
						const float *ssm_a,
						const float *ssm_d,
						uint8_t     *state,
						float       *y,
						uint32_t     n_tokens,
						uint32_t     d_inner,
						uint32_t     d_conv_in,
						uint32_t     in_proj_dim,
						uint32_t     n_heads,
						uint32_t     head_dim,
						uint32_t     n_groups,
						uint32_t     d_state,
						float        dt_min,
						float        dt_max)
{
	__shared__ float sh_M[kMamba2ChunkTokens * (kMamba2ChunkTokens + 1u)];
	__shared__ float sh_dt[kMamba2ChunkTokens];
	__shared__ float sh_la[kMamba2ChunkTokens];

	const uint32_t lane = threadIdx.x & 31u;
	const uint32_t wave = threadIdx.x >> 5;
	const uint32_t di   = blockIdx.y * kMamba2RowsPerBlock + wave;
	const uint32_t h    = blockIdx.x;
	const bool     active = (di < head_dim);

	const uint32_t h_per_g = (n_groups > 0u) ? (n_heads / n_groups) : 1u;
	const uint32_t g       = (h_per_g > 0u) ? (h / h_per_g) : 0u;
	const uint64_t row_base = (static_cast<uint64_t>(h) * head_dim + di) * d_state;
	const float    A_h      = ssm_a[h];
	const float    D_h      = ssm_d[h];
	const float    bias_h   = dt_bias[h];
	const uint64_t b_off    = static_cast<uint64_t>(d_inner) + static_cast<uint64_t>(g) * d_state;
	const uint64_t c_off    = static_cast<uint64_t>(d_inner) + static_cast<uint64_t>(n_groups) * d_state + static_cast<uint64_t>(g) * d_state;

	float S[kMamba2StateRegs];
#pragma unroll
	for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
		const uint32_t n = lane + 32u * j;
		S[j]             = (active && n < d_state) ? state_load_f32(state, row_base + n, kIsBf16) : 0.0f;
	}

	for (uint32_t t0 = 0u; t0 < n_tokens; t0 += kMamba2ChunkTokens) {
		const uint32_t clen = min(kMamba2ChunkTokens, n_tokens - t0);

		/* dt and the inclusive prefix of dt * A for the chunk (wave 0, lane = token) */
		if (wave == 0u) {
			const bool  valid = (lane < clen);
			const float dt    = valid ? mamba2_dt(proj[static_cast<uint64_t>(t0 + lane) * in_proj_dim + d_inner + d_conv_in + h], bias_h,
							      dt_min, dt_max)
						  : 0.0f;
			float la = dt * A_h;
#pragma unroll
			for (uint32_t off = 1u; off < 32u; off <<= 1) {
				const float o = gpu_shfl(la, (lane >= off) ? static_cast<int>(lane - off) : static_cast<int>(lane));
				if (lane >= off)
					la += o;
			}
			sh_dt[lane] = dt;
			sh_la[lane] = la;
		}
		__syncthreads();

		/* score matrix: M[t][s] = exp(la_t - la_s) * dt_s * (C_t . B_s) for s <= t < clen */
		for (uint32_t p = threadIdx.x; p < kMamba2ChunkTokens * kMamba2ChunkTokens; p += blockDim.x) {
			const uint32_t t = p / kMamba2ChunkTokens;
			const uint32_t s = p % kMamba2ChunkTokens;
			float          m = 0.0f;
			if (s <= t && t < clen) {
				const float *Ct  = xbc + static_cast<uint64_t>(t0 + t) * d_conv_in + c_off;
				const float *Bs  = xbc + static_cast<uint64_t>(t0 + s) * d_conv_in + b_off;
				float        dot = 0.0f;
				for (uint32_t n = 0u; n < d_state; n++)
					dot = fmaf(Ct[n], Bs[n], dot);
				m = expf(sh_la[t] - sh_la[s]) * sh_dt[s] * dot;
			}
			sh_M[t * (kMamba2ChunkTokens + 1u) + s] = m;
		}
		__syncthreads();

		if (active) {
			const float x_lane =
				(lane < clen) ? xbc[static_cast<uint64_t>(t0 + lane) * d_conv_in + static_cast<uint64_t>(h) * head_dim + di] : 0.0f;

			/* intra-chunk term: lane t sums M[t][s] * x_s over s */
			float intra = 0.0f;
#pragma unroll
			for (uint32_t s = 0u; s < kMamba2ChunkTokens; s++) {
				const float xs = gpu_shfl(x_lane, static_cast<int>(s));
				intra          = fmaf(sh_M[lane * (kMamba2ChunkTokens + 1u) + s], xs, intra);
			}

			/* inter-chunk term: lane t takes the reduction of S0 . C_t */
			float inter_lane = 0.0f;
			for (uint32_t t = 0u; t < clen; t++) {
				const float *Ct      = xbc + static_cast<uint64_t>(t0 + t) * d_conv_in + c_off;
				float        partial = 0.0f;
#pragma unroll
				for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
					const uint32_t n = lane + 32u * j;
					if (n < d_state)
						partial = fmaf(S[j], Ct[n], partial);
				}
				const float r = wave32_sum_all(partial);
				if (lane == t)
					inter_lane = r;
			}

			if (lane < clen)
				y[static_cast<uint64_t>(t0 + lane) * d_inner + static_cast<uint64_t>(h) * head_dim + di] =
					intra + expf(sh_la[lane]) * inter_lane + D_h * x_lane;

			/* state update: S = exp(la_T) * S + sum_s exp(la_T - la_s) * dt_s * x_s * B_s */
			const float la_T = sh_la[clen - 1u];
			const float w_lane = (lane < clen) ? expf(la_T - sh_la[lane]) * sh_dt[lane] * x_lane : 0.0f;
			float       acc[kMamba2StateRegs];
#pragma unroll
			for (uint32_t j = 0u; j < kMamba2StateRegs; j++)
				acc[j] = 0.0f;
			for (uint32_t s = 0u; s < clen; s++) {
				const float  w  = gpu_shfl(w_lane, static_cast<int>(s));
				const float *Bs = xbc + static_cast<uint64_t>(t0 + s) * d_conv_in + b_off;
#pragma unroll
				for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
					const uint32_t n = lane + 32u * j;
					if (n < d_state)
						acc[j] = fmaf(w, Bs[n], acc[j]);
				}
			}
			const float decay = expf(la_T);
#pragma unroll
			for (uint32_t j = 0u; j < kMamba2StateRegs; j++)
				S[j] = mamba2_state_round(fmaf(decay, S[j], acc[j]), kIsBf16);
		}
		__syncthreads(); /* sh_* are rewritten by the next chunk */
	}

	if (active) {
#pragma unroll
		for (uint32_t j = 0u; j < kMamba2StateRegs; j++) {
			const uint32_t n = lane + 32u * j;
			if (n < d_state)
				state_store_f32(state, row_base + n, S[j], kIsBf16);
		}
	}
}

extern "C" __global__ __launch_bounds__(256) void mamba2_prefill_ssd_chunk_f32(const float *proj,
									       const float *xbc,
									       const float *dt_bias,
									       const float *ssm_a,
									       const float *ssm_d,
									       uint8_t     *state,
									       float       *y,
									       uint32_t     n_tokens,
									       uint32_t     d_inner,
									       uint32_t     d_conv_in,
									       uint32_t     in_proj_dim,
									       uint32_t     n_heads,
									       uint32_t     head_dim,
									       uint32_t     n_groups,
									       uint32_t     d_state,
									       float        dt_min,
									       float        dt_max)
{
	mamba2_ssd_body<0u>(proj, xbc, dt_bias, ssm_a, ssm_d, state, y, n_tokens, d_inner, d_conv_in, in_proj_dim, n_heads, head_dim,
			    n_groups, d_state, dt_min, dt_max);
}

extern "C" __global__ __launch_bounds__(256) void mamba2_prefill_ssd_chunk_bf16(const float *proj,
										const float *xbc,
										const float *dt_bias,
										const float *ssm_a,
										const float *ssm_d,
										uint8_t     *state,
										float       *y,
										uint32_t     n_tokens,
										uint32_t     d_inner,
										uint32_t     d_conv_in,
										uint32_t     in_proj_dim,
										uint32_t     n_heads,
										uint32_t     head_dim,
										uint32_t     n_groups,
										uint32_t     d_state,
										float        dt_min,
										float        dt_max)
{
	mamba2_ssd_body<1u>(proj, xbc, dt_bias, ssm_a, ssm_d, state, y, n_tokens, d_inner, d_conv_in, in_proj_dim, n_heads, head_dim,
			    n_groups, d_state, dt_min, dt_max);
}

/* -------------------------------------------------------------------------- */
/* 4. Mamba-2 post-gate grouped RMSNorm                                       */
/* -------------------------------------------------------------------------- */

/*
 * out = rmsnorm_grouped(y * silu(z), norm_groups, eps) * norm_w with z read from the in_proj rows (proj + row * in_proj_dim).
 * One block per (group, row); the group sum of squares reduces through Wave32 sums and an 8-float LDS exchange.
 */
extern "C" __global__ __launch_bounds__(256) void mamba2_gated_rmsnorm_f32(const float *y,
									    const float *proj,
									    const float *norm_w,
									    float       *out,
									    uint32_t     n_rows,
									    uint32_t     d_inner,
									    uint32_t     in_proj_dim,
									    uint32_t     norm_groups,
									    float        eps)
{
	__shared__ float sh_red[8];
	__shared__ float sh_inv;

	const uint32_t grp = blockIdx.x;
	const uint32_t row = blockIdx.y;
	if (row >= n_rows || grp >= norm_groups)
		return;
	const uint32_t group_size = d_inner / norm_groups;
	const uint64_t base       = static_cast<uint64_t>(grp) * group_size;
	const float   *yr         = y + static_cast<uint64_t>(row) * d_inner + base;
	const float   *zr         = proj + static_cast<uint64_t>(row) * in_proj_dim + base;
	float         *outr       = out + static_cast<uint64_t>(row) * d_inner + base;

	float ss = 0.0f;
	for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
		const float v = yr[i] * silu_f32(zr[i]);
		ss            = fmaf(v, v, ss);
	}
	ss = wave32_sum(ss);
	if ((threadIdx.x & 31u) == 0u)
		sh_red[threadIdx.x >> 5] = ss;
	__syncthreads();
	if (threadIdx.x == 0u) {
		float tot = 0.0f;
		for (uint32_t w = 0u; w < (blockDim.x >> 5); w++)
			tot += sh_red[w];
		sh_inv = 1.0f / sqrtf(tot / static_cast<float>(group_size) + eps);
	}
	__syncthreads();
	const float inv = sh_inv;
	for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
		const float v = yr[i] * silu_f32(zr[i]);
		outr[i]       = v * inv * norm_w[base + i];
	}
}

/* -------------------------------------------------------------------------- */
/* 5. LFM2 gated short convolution                                            */
/* -------------------------------------------------------------------------- */

/*
 * bcx rows are [B | C | x] (3 * d). bx = B * x runs through the depthwise causal conv (history holds bx, optional bias, no SiLU)
 * and the output is C * conv. slot_ids / history semantics match mamba2_conv1d_silu_f32.
 */
extern "C" __global__ __launch_bounds__(256) void shortconv_fused_f32(const float    *bcx,
								       const float    *conv_w,
								       const float    *conv_bias,
								       float          *conv_state,
								       float          *out,
								       float          *hist_conv,
								       const uint32_t *slot_ids,
								       uint32_t        n_rows,
								       uint32_t        d,
								       uint32_t        conv_k,
								       uint32_t        record_history,
								       uint32_t        max_hist_slots,
								       uint32_t        hist_slot_offset)
{
	const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= d)
		return;
	const uint32_t conv_hist  = (conv_k > 1u) ? (conv_k - 1u) : 0u;
	const uint64_t slot_elems = static_cast<uint64_t>(d) * conv_hist;
	const float   *wc         = conv_w + static_cast<uint64_t>(c) * conv_k;
	const float    bias       = (conv_bias != nullptr) ? conv_bias[c] : 0.0f;

	if (slot_ids != nullptr) {
		const uint32_t row = blockIdx.y;
		if (row >= n_rows)
			return;
		const float *r  = bcx + static_cast<uint64_t>(row) * 3u * d;
		float       *cs = conv_state + static_cast<uint64_t>(slot_ids[row]) * slot_elems + static_cast<uint64_t>(c) * conv_hist;
		out[static_cast<uint64_t>(row) * d + c] = r[d + c] * mamba2_conv_step(cs, wc, bias, r[c] * r[2u * d + c], conv_hist);
		return;
	}

	float *cs = conv_state + static_cast<uint64_t>(c) * conv_hist;
	for (uint32_t t = 0u; t < n_rows; t++) {
		const float *r = bcx + static_cast<uint64_t>(t) * 3u * d;
		out[static_cast<uint64_t>(t) * d + c] = r[d + c] * mamba2_conv_step(cs, wc, bias, r[c] * r[2u * d + c], conv_hist);
		const uint32_t slot = hist_slot_offset + t;
		if (record_history != 0u && slot < max_hist_slots)
			mamba2_conv_record(hist_conv + static_cast<uint64_t>(slot) * slot_elems + static_cast<uint64_t>(c) * conv_hist, cs,
					   conv_hist);
	}
}

/* -------------------------------------------------------------------------- */
/* 6. ReLU^2 and scaled residual                                              */
/* -------------------------------------------------------------------------- */

/* x = max(x, 0)^2 in place (non-gated ReLU^2 dense, routed-expert and shared-expert FFN). */
extern "C" __global__ __launch_bounds__(256) void relu2_f32(float *x, uint32_t n)
{
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	const float v = fmaxf(0.0f, x[i]);
	x[i]          = v * v;
}

/* x += scale * delta (Granite residual multiplier). */
extern "C" __global__ __launch_bounds__(256) void residual_add_scaled_f32(float *x, const float *delta, float scale, uint32_t n)
{
	const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n)
		return;
	x[i] = fmaf(scale, delta[i], x[i]);
}

#endif /* CINDER_MAMBA2_OPS_HIP */
