/*
 * Cinder: engine/kernels/mamba2_ops.metal
 *
 * Apple Silicon Metal 3.1 MSL kernels for the Mamba-2 and ShortConv hybrid families
 * (Nemotron-H / Nemotron-3, Granite 4.0 Hybrid, Bamba, LFM2 / LFM2.5 / LFM2-MoE).
 * CPU reference: engine/backend_cpu.cpp (run_mamba2_layer, run_shortconv_layer, relu2_f32).
 *
 *   - mamba2_conv1d_silu_f32       : causal depthwise conv1d + rolling conv_state + optional bias + SiLU
 *                                    (prefill, single-token decode, multi-slot batched decode)
 *   - mamba2_decode_ssm_{f32,bf16} : scalar-decay recurrence, single token per item (single or multi-slot)
 *   - mamba2_prefill_ssd_chunk_*   : same recurrence over n tokens in chunks of 32 (per-chunk dt / dA staged in
 *                                    threadgroup memory, per-(h, di) state row held in registers across the chunk)
 *   - mamba2_gated_rmsnorm_f32     : rmsnorm_grouped(y * silu(z)) * ssm_norm_w
 *   - shortconv_fused_f32          : LFM2 (B * x) -> causal conv1d (+ bias, no SiLU) -> C * conv
 *   - relu2_f32 / moe_expert_bias_relu2_f32 : max(x, 0)^2, optionally after a per-expert bias
 *   - residual_add_scaled_f32      : h += scale * delta
 *
 * The state matrix S is stored [n_heads][head_dim][d_state] (the CpuRefBackend layout), FP32 or BF16
 * (rounded after every token exactly like the CPU oracle). Static threadgroup memory only; no atomics;
 * state_load_f32 / state_store_f32 / softplus_f32 / silu_f32 come from metal_common.metal.
 */
#ifndef CINDER_ENGINE_MAMBA2_OPS_METAL
#define CINDER_ENGINE_MAMBA2_OPS_METAL

constant uint kMamba2Chunk        = 32u;
constant uint kMamba2MaxConvHist  = 15u;
constant uint kMamba2MaxStatePerLane = 8u; /* d_state <= 32 * 8 = 256 */

/* ------------------------------------------------------------------------- */
/* Causal depthwise conv1d (+ SiLU)                                          */
/* ------------------------------------------------------------------------- */

kernel void mamba2_conv1d_silu_f32(device const float        *x_in       [[buffer(0)]],
				   device const float        *conv_w     [[buffer(1)]],
				   device const float        *conv_bias  [[buffer(2)]],
				   device float              *conv_state [[buffer(3)]],
				   device float              *out        [[buffer(4)]],
				   constant Mamba2ConvParams &p          [[buffer(5)]],
				   constant uint             *slot_ids   [[buffer(6)]],
				   device float              *hist_conv  [[buffer(7)]],
				   uint2 gid                             [[thread_position_in_grid]])
{
	const uint c = gid.x;
	const uint z = gid.y;
	if (c >= p.conv_dim || z >= p.n_items)
		return;

	const uint  hist  = (p.conv_k > 1u) ? (p.conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.conv_dim) * ulong(hist);
	device float *cs = conv_state + (p.batched != 0u ? ulong(slot_ids[z]) * slot_stride : 0ul) +
			   ulong(c) * ulong(hist);
	device const float *wc = conv_w + ulong(c) * ulong(p.conv_k);
	const uint row0 = (p.batched != 0u) ? z : 0u;
	const float bias = (p.has_bias != 0u) ? conv_bias[c] : 0.0f;

	float s[kMamba2MaxConvHist];
	for (uint m = 0u; m < hist; m++)
		s[m] = cs[m];

	for (uint t = 0u; t < p.n_tokens; t++) {
		const uint  row = row0 + t;
		const float x   = x_in[ulong(row) * ulong(p.in_stride) + ulong(c)];
		float acc = bias;
		for (uint m = 0u; m < hist; m++)
			acc = fma(s[m], wc[m], acc);
		acc = fma(x, wc[hist], acc);
		if (hist > 0u) {
			for (uint m = 0u; m + 1u < hist; m++)
				s[m] = s[m + 1u];
			s[hist - 1u] = x;
		}
		out[ulong(row) * ulong(p.out_stride) + ulong(c)] = silu_f32(acc);

		const uint slot = p.hist_slot_offset + t;
		if (p.record_history != 0u && slot < p.max_hist_slots) {
			device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * ulong(hist);
			for (uint m = 0u; m < hist; m++)
				hs[m] = s[m];
		}
	}
	for (uint m = 0u; m < hist; m++)
		cs[m] = s[m];
}

/* ------------------------------------------------------------------------- */
/* Mamba-2 scalar-decay state-space recurrence                               */
/* ------------------------------------------------------------------------- */

inline float mamba2_round_state(float v, uint is_bf16)
{
	return (is_bf16 != 0u) ? bf16_bits_to_f32(f32_to_bf16_bits(v)) : v;
}

/*
 * One threadgroup = (head, 8 consecutive value rows, item). Each simdgroup owns one (h, di) state row of
 * d_state elements (lane l holds columns l, l + 32, ...), so the row never leaves registers across a chunk.
 * dt == 0 / dt_max == 0 are "unbounded" exactly as in the CPU oracle.
 */
template <uint BF16>
inline void mamba2_ssm_impl(device const float     *xbc,
			    device const float     *dt_raw,
			    device const float     *dt_bias,
			    device const float     *ssm_a,
			    device const float     *ssm_d,
			    device uchar           *state,
			    device float           *y,
			    constant uint          *slot_ids,
			    device uchar           *hist_s,
			    constant Mamba2SsmParams &p,
			    uint3                   tg,
			    uint                    tid,
			    uint                    sg,
			    uint                    lane,
			    threadgroup float      *tg_dt,
			    threadgroup float      *tg_dA)
{
	const uint h  = tg.x;
	const uint di = tg.y * 8u + sg;
	const uint z  = tg.z;
	const bool active = (di < p.head_dim);
	const uint h_per_g = p.n_heads / max(p.n_groups, 1u);
	const uint g       = (h_per_g > 0u) ? (h / h_per_g) : 0u;
	const ulong s_elems = ulong(p.n_heads) * ulong(p.head_dim) * ulong(p.d_state);
	const ulong row_off = (ulong(h) * ulong(p.head_dim) + ulong(di)) * ulong(p.d_state);
	const ulong s_base  = (p.batched != 0u ? ulong(slot_ids[z]) * s_elems : 0ul) + row_off;
	const uint  row0    = (p.batched != 0u) ? z : 0u;
	const float a_h     = ssm_a[h];
	const float d_h     = ssm_d[h];
	const float bias_h  = dt_bias[h];

	float sreg[kMamba2MaxStatePerLane];
	for (uint i = 0u; i < kMamba2MaxStatePerLane; i++) {
		const uint n = lane + 32u * i;
		sreg[i] = (active && n < p.d_state) ? state_load_f32(state, s_base + ulong(n), BF16) : 0.0f;
	}

	for (uint t0 = 0u; t0 < p.n_tokens; t0 += kMamba2Chunk) {
		const uint ct = min(kMamba2Chunk, p.n_tokens - t0);
		if (tid < ct) {
			const uint row = row0 + t0 + tid;
			const float dt_in = dt_raw[ulong(row) * ulong(p.dt_stride) + ulong(h)] + bias_h;
			float dt = (dt_in > 20.0f) ? dt_in : softplus_f32(dt_in);
			if (dt < p.dt_min)
				dt = p.dt_min;
			if (p.dt_max > 0.0f && dt > p.dt_max)
				dt = p.dt_max;
			tg_dt[tid] = dt;
			tg_dA[tid] = precise::exp(dt * a_h);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (active) {
			for (uint j = 0u; j < ct; j++) {
				const uint  row = row0 + t0 + j;
				const float dt  = tg_dt[j];
				const float dA  = tg_dA[j];
				device const float *xrow = xbc + ulong(row) * ulong(p.conv_dim);
				device const float *B_g  = xrow + ulong(p.d_inner) + ulong(g) * ulong(p.d_state);
				device const float *C_g  = B_g + ulong(p.n_groups) * ulong(p.d_state);
				const float x_d  = xrow[ulong(h) * ulong(p.head_dim) + ulong(di)];
				const float dt_x = dt * x_d;
				float acc = 0.0f;
				for (uint i = 0u; i < kMamba2MaxStatePerLane; i++) {
					const uint n = lane + 32u * i;
					if (n < p.d_state) {
						const float sn = fma(dA, sreg[i], dt_x * B_g[n]);
						acc = fma(sn, C_g[n], acc);
						sreg[i] = mamba2_round_state(sn, BF16);
					}
				}
				acc = simd_sum(acc);
				if (lane == 0u)
					y[ulong(row) * ulong(p.d_inner) + ulong(h) * ulong(p.head_dim) + ulong(di)] =
						acc + d_h * x_d;

				const uint slot = p.hist_slot_offset + t0 + j;
				if (p.record_history != 0u && slot < p.max_hist_slots) {
					for (uint i = 0u; i < kMamba2MaxStatePerLane; i++) {
						const uint n = lane + 32u * i;
						if (n < p.d_state)
							state_store_f32(hist_s, ulong(slot) * s_elems + row_off + ulong(n),
									sreg[i], BF16);
					}
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (active) {
		for (uint i = 0u; i < kMamba2MaxStatePerLane; i++) {
			const uint n = lane + 32u * i;
			if (n < p.d_state)
				state_store_f32(state, s_base + ulong(n), sreg[i], BF16);
		}
	}
}

#define MAMBA2_SSM_KERNEL(NAME, BF16)                                                                 \
kernel void NAME(device const float      *xbc      [[buffer(0)]],                                     \
		 device const float      *dt_raw   [[buffer(1)]],                                     \
		 device const float      *dt_bias  [[buffer(2)]],                                     \
		 device const float      *ssm_a    [[buffer(3)]],                                     \
		 device const float      *ssm_d    [[buffer(4)]],                                     \
		 device uchar            *state    [[buffer(5)]],                                     \
		 device float            *y        [[buffer(6)]],                                     \
		 constant Mamba2SsmParams &p       [[buffer(7)]],                                     \
		 constant uint           *slot_ids [[buffer(8)]],                                     \
		 device uchar            *hist_s   [[buffer(9)]],                                     \
		 uint3 tg                          [[threadgroup_position_in_grid]],                  \
		 uint  tid                         [[thread_index_in_threadgroup]],                   \
		 uint  sg                          [[simdgroup_index_in_threadgroup]],                \
		 uint  lane                        [[thread_index_in_simdgroup]])                     \
{                                                                                                     \
	threadgroup float tg_dt[kMamba2Chunk];                                                        \
	threadgroup float tg_dA[kMamba2Chunk];                                                        \
	mamba2_ssm_impl<BF16>(xbc, dt_raw, dt_bias, ssm_a, ssm_d, state, y, slot_ids, hist_s, p, tg, \
			      tid, sg, lane, tg_dt, tg_dA);                                           \
}

MAMBA2_SSM_KERNEL(mamba2_decode_ssm_f32, 0u)
MAMBA2_SSM_KERNEL(mamba2_decode_ssm_bf16, 1u)
MAMBA2_SSM_KERNEL(mamba2_prefill_ssd_chunk_f32, 0u)
MAMBA2_SSM_KERNEL(mamba2_prefill_ssd_chunk_bf16, 1u)

/* ------------------------------------------------------------------------- */
/* Post-gate grouped RMSNorm                                                 */
/* ------------------------------------------------------------------------- */

/* out = (y * silu(z)) * rsqrt(mean_group((y * silu(z))^2) + eps) * w ; in-place on y is safe. */
kernel void mamba2_gated_rmsnorm_f32(device const float        *y      [[buffer(0)]],
				     device const float        *z      [[buffer(1)]],
				     device const float        *w      [[buffer(2)]],
				     device float              *out    [[buffer(3)]],
				     constant Mamba2NormParams &p      [[buffer(4)]],
				     uint2 tg                          [[threadgroup_position_in_grid]],
				     uint  tid                         [[thread_index_in_threadgroup]],
				     uint  sg                          [[simdgroup_index_in_threadgroup]],
				     uint  lane                        [[thread_index_in_simdgroup]])
{
	threadgroup float red[8];
	const uint grp = tg.x;
	const uint row = tg.y;
	const uint gs  = p.d_inner / p.norm_groups;
	const ulong base = ulong(grp) * ulong(gs);
	device const float *yr = y + ulong(row) * ulong(p.d_inner) + base;
	device const float *zr = z + ulong(row) * ulong(p.z_stride) + base;
	device float       *orow = out + ulong(row) * ulong(p.d_inner) + base;

	float ss = 0.0f;
	for (uint j = tid; j < gs; j += 256u) {
		const float v = yr[j] * silu_f32(zr[j]);
		ss = fma(v, v, ss);
	}
	ss = simd_sum(ss);
	if (lane == 0u)
		red[sg] = ss;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	float tot = 0.0f;
	for (uint i = 0u; i < 8u; i++)
		tot += red[i];
	const float inv = 1.0f / sqrt(tot / float(gs) + p.eps);
	for (uint j = tid; j < gs; j += 256u) {
		const float v = yr[j] * silu_f32(zr[j]);
		orow[j] = v * inv * w[base + j];
	}
}

/* ------------------------------------------------------------------------- */
/* LFM2 ShortConv: gated causal depthwise conv1d                             */
/* ------------------------------------------------------------------------- */

/* bcx rows are [B | C | x] (3 * d_model); out = C * (conv1d(B * x) + bias); conv-only state (no SSM matrix). */
kernel void shortconv_fused_f32(device const float        *bcx        [[buffer(0)]],
				device const float        *conv_w     [[buffer(1)]],
				device const float        *conv_bias  [[buffer(2)]],
				device float              *conv_state [[buffer(3)]],
				device float              *out        [[buffer(4)]],
				constant ShortConvParams  &p          [[buffer(5)]],
				constant uint             *slot_ids   [[buffer(6)]],
				device float              *hist_conv  [[buffer(7)]],
				uint2 gid                             [[thread_position_in_grid]])
{
	const uint c = gid.x;
	const uint z = gid.y;
	if (c >= p.d_model || z >= p.n_items)
		return;

	const uint  hist  = (p.conv_k > 1u) ? (p.conv_k - 1u) : 0u;
	const ulong slot_stride = ulong(p.d_model) * ulong(hist);
	device float *cs = conv_state + (p.batched != 0u ? ulong(slot_ids[z]) * slot_stride : 0ul) +
			   ulong(c) * ulong(hist);
	device const float *wc = conv_w + ulong(c) * ulong(p.conv_k);
	const uint row0 = (p.batched != 0u) ? z : 0u;
	const float bias = (p.has_bias != 0u) ? conv_bias[c] : 0.0f;

	float s[kMamba2MaxConvHist];
	for (uint m = 0u; m < hist; m++)
		s[m] = cs[m];

	for (uint t = 0u; t < p.n_tokens; t++) {
		const uint row = row0 + t;
		device const float *r = bcx + ulong(row) * 3ul * ulong(p.d_model);
		const float bx = r[c] * r[2ul * ulong(p.d_model) + ulong(c)];
		float acc = bias;
		for (uint m = 0u; m < hist; m++)
			acc = fma(s[m], wc[m], acc);
		acc = fma(bx, wc[hist], acc);
		if (hist > 0u) {
			for (uint m = 0u; m + 1u < hist; m++)
				s[m] = s[m + 1u];
			s[hist - 1u] = bx;
		}
		out[ulong(row) * ulong(p.d_model) + ulong(c)] = r[ulong(p.d_model) + ulong(c)] * acc;

		const uint slot = p.hist_slot_offset + t;
		if (p.record_history != 0u && slot < p.max_hist_slots) {
			device float *hs = hist_conv + ulong(slot) * slot_stride + ulong(c) * ulong(hist);
			for (uint m = 0u; m < hist; m++)
				hs[m] = s[m];
		}
	}
	for (uint m = 0u; m < hist; m++)
		cs[m] = s[m];
}

/* ------------------------------------------------------------------------- */
/* ReLU^2 and scaled residual                                                */
/* ------------------------------------------------------------------------- */

kernel void relu2_f32(device float       *x [[buffer(0)]],
		      constant ElemParams &p [[buffer(1)]],
		      uint gid               [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	const float v = x[gid];
	x[gid] = (v > 0.0f) ? (v * v) : 0.0f;
}

/*
 * Non-gated MoE expert activation on the up-projection of each routed (token, k-slot) row:
 * x = relu2(x + up_bias[expert]) ; rows whose expert is not local are zeroed (their down-projection is skipped).
 */
kernel void moe_expert_bias_relu2_f32(device float                   *x        [[buffer(0)]],
				      device const float             *up_bias  [[buffer(1)]],
				      device const int               *exp_ids  [[buffer(2)]],
				      constant MoeExpertRelu2Params  &p        [[buffer(3)]],
				      uint2 gid                                [[thread_position_in_grid]])
{
	const uint col = gid.x;
	const uint row = gid.y;
	if (col >= p.d_ff || row >= p.n_rows)
		return;
	const int eid = exp_ids[row];
	const ulong idx = ulong(row) * ulong(p.d_ff) + ulong(col);
	if (eid < int(p.exp_start) || eid >= int(p.exp_end)) {
		x[idx] = 0.0f;
		return;
	}
	float v = x[idx];
	if (p.has_bias != 0u)
		v += up_bias[ulong(uint(eid) - p.exp_start) * ulong(p.d_ff) + ulong(col)];
	x[idx] = (v > 0.0f) ? (v * v) : 0.0f;
}

kernel void residual_add_scaled_f32(device float            *h [[buffer(0)]],
				    device const float      *x [[buffer(1)]],
				    constant ScaleAddParams &p [[buffer(2)]],
				    uint gid                   [[thread_position_in_grid]])
{
	if (gid >= p.count)
		return;
	h[gid] += p.scale * x[gid];
}

#endif /* CINDER_ENGINE_MAMBA2_OPS_METAL */
