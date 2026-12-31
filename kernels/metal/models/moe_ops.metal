/*
 * Cinder: kernels/metal/models/moe_ops.metal
 *
 * MoE top-K router, token-grouped MoE prefill prep, GPT-OSS SwiGLU, and shared expert gate.
 */
#ifndef CINDER_ENGINE_METAL_MOE_OPS_METAL
#define CINDER_ENGINE_METAL_MOE_OPS_METAL

/* -------------------------------------------------------------------------- */
/* 10. MoE Kernels (qwen35moe & qwen4exp + heterogeneous expert-split)        */
/* -------------------------------------------------------------------------- */

/*
 * moe_router_topk:
 *   Grid: (n_tokens, 1, 1) TGs, 128 threads (4 simdgroups)
 *   Dynamic threadgroup(0): n_experts * sizeof(float)
 */
kernel void moe_router_topk(device const float       *logits           [[buffer(0)]],
			    device int               *expert_ids       [[buffer(1)]],
			    device float             *expert_weights   [[buffer(2)]],
			    constant MoeRouterParams &p                [[buffer(3)]],
			    device const float       *per_expert_scale [[buffer(4)]],
			    threadgroup float        *tg_probs         [[threadgroup(0)]],
			    uint t                                    [[threadgroup_position_in_grid]],
			    uint tid                                  [[thread_index_in_threadgroup]],
			    uint tg_size                              [[threads_per_threadgroup]],
			    uint sg                                   [[simdgroup_index_in_threadgroup]],
			    uint lane                                 [[thread_index_in_simdgroup]],
			    uint n_sg                                 [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	device const float *row = logits + ulong(t) * ulong(p.n_experts);
	threadgroup uchar  *tg_picked = (threadgroup uchar *)(tg_probs + p.n_experts);
	threadgroup float tg_red[32];
	threadgroup float tg_red2[32];

	for (uint e = tid; e < p.n_experts; e += tg_size)
		tg_picked[e] = 0u;

	const bool raw_topk = (p.softmax_after_topk != 0u) || (p.sigmoid != 0u);
	if (raw_topk) {
		for (uint e = tid; e < p.n_experts; e += tg_size)
			tg_probs[e] = row[e];
		threadgroup_barrier(mem_flags::mem_threadgroup);
	} else {
		/* 1. Parallel max */
		float lmax = -INFINITY;
		for (uint e = tid; e < p.n_experts; e += tg_size) {
			const float rv = row[e];
			if (!isnan(rv))
				lmax = max(lmax, rv);
		}
		lmax = simd_max(lmax);
		if (lane == 0u)
			tg_red[sg] = lmax;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			float v = (lane < n_sg) ? tg_red[lane] : -INFINITY;
			v = simd_max(v);
			if (lane == 0u)
				tg_red[0] = v;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const float max_v = tg_red[0];

		/* 2. Parallel exp + sum */
		float lsum = 0.0f;
		for (uint e = tid; e < p.n_experts; e += tg_size) {
			const float ev = exp(row[e] - max_v);
			tg_probs[e] = ev;
			lsum += ev;
		}
		lsum = simd_sum(lsum);
		if (lane == 0u)
			tg_red2[sg] = lsum;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			float v = (lane < n_sg) ? tg_red2[lane] : 0.0f;
			v = simd_sum(v);
			if (lane == 0u)
				tg_red2[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const float inv_sum = tg_red2[0];

		for (uint e = tid; e < p.n_experts; e += tg_size)
			tg_probs[e] *= inv_sum;
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	/* 3. Deterministic top-K selection (tie-break: smaller expert index, -INFINITY/NAN safe) */
	if (sg == 0u) {
		const ulong out_base = ulong(t) * ulong(p.top_k);
		float w_sum = 0.0f;

		for (uint k = 0u; k < p.top_k; k++) {
			float best_v = -INFINITY;
			uint  best_e = 0xFFFFFFFFu;
			for (uint e = lane; e < p.n_experts; e += 32u) {
				if (tg_picked[e] != 0u)
					continue;
				const float pv = tg_probs[e];
				const bool better =
					(best_e == 0xFFFFFFFFu) ||
					(!isnan(pv) && (isnan(best_v) || pv > best_v ||
							(pv == best_v && e < best_e))) ||
					(isnan(pv) && isnan(best_v) && e < best_e);
				if (better) {
					best_v = pv;
					best_e = e;
				}
			}
			/* Simdgroup reduction preserving deterministic smaller-index tie-break */
			for (ushort delta = 16u; delta > 0u; delta >>= 1) {
				const float ov = simd_shuffle_down(best_v, delta);
				const uint  oe = simd_shuffle_down(best_e, delta);
				const bool better =
					(oe != 0xFFFFFFFFu) &&
					((best_e == 0xFFFFFFFFu) ||
					 (!isnan(ov) && (isnan(best_v) || ov > best_v ||
							 (ov == best_v && oe < best_e))) ||
					 (isnan(ov) && isnan(best_v) && oe < best_e));
				if (better) {
					best_v = ov;
					best_e = oe;
				}
			}
			if (lane == 0u) {
				if (best_e < p.n_experts) {
					tg_picked[best_e] = 1u;
					expert_ids[out_base + k] = int(best_e);
					expert_weights[out_base + k] = best_v;
					w_sum += best_v;
				} else {
					expert_ids[out_base + k] = 0;
					expert_weights[out_base + k] = 0.0f;
				}
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}

		if (lane == 0u) {
			if (p.sigmoid != 0u) {
				const uint n_valid = min(p.top_k, p.n_experts);
				float top_sum = 0.0f;
				for (uint k = 0u; k < n_valid; k++) {
					const float ew = sigmoid_f32(expert_weights[out_base + k]);
					expert_weights[out_base + k] = ew;
					top_sum += ew;
				}
				const float scale = (p.norm_weights != 0u && top_sum > 0.0f)
						    ? (p.weights_scale / top_sum)
						    : p.weights_scale;
				for (uint k = 0u; k < n_valid; k++)
					expert_weights[out_base + k] *= scale;
			} else if (p.softmax_after_topk != 0u) {
				float max_k = -INFINITY;
				for (uint k = 0u; k < p.top_k; k++)
					max_k = max(max_k, expert_weights[out_base + k]);
				float sum_k = 0.0f;
				for (uint k = 0u; k < p.top_k; k++) {
					const float ew = exp(expert_weights[out_base + k] - max_k);
					expert_weights[out_base + k] = ew;
					sum_k += ew;
				}
				const float inv_k =
					(sum_k > 0.0f) ? (p.weights_scale / sum_k) : 0.0f;
				for (uint k = 0u; k < p.top_k; k++)
					expert_weights[out_base + k] *= inv_k;
			} else {
				const float scale = (p.norm_weights != 0u && w_sum > 0.0f)
						    ? (p.weights_scale / w_sum)
						    : p.weights_scale;
				for (uint k = 0u; k < p.top_k; k++)
					expert_weights[out_base + k] *= scale;
			}
			if (p.has_per_expert_scale != 0u) {
				const uint n_valid =
					(p.sigmoid != 0u) ? min(p.top_k, p.n_experts) : p.top_k;
				for (uint k = 0u; k < n_valid; k++) {
					const int eid = expert_ids[out_base + k];
					if (eid >= 0 && uint(eid) < p.n_experts)
						expert_weights[out_base + k] *=
							per_expert_scale[uint(eid)];
				}
			}
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 10b. Token-grouped MoE prefill (format-agnostic; zero device atomics)       */
/*                                                                            */
/*   moe_group_tokens          (1 TG, 256 threads, n_local <= 512)             */
/*     counting-sorts every (token, k-slot) routed to a local expert in        */
/*     [exp_start, exp_end) with threadgroup-memory atomics only:              */
/*       expert_offsets[0 .. n_local]   exclusive prefix sum of per-expert rows */
/*       tile_offsets[0 .. n_local]     exclusive prefix sum of ceil(rows / tile_m) */
/*       sorted_tok_idx[s]              source token of sorted row s           */
/*       tok_slot_to_sorted[t * top_k + k]  sorted row, or 0xFFFFFFFF if the   */
/*                                      slot is routed outside the local range */
/*       tile_map[0 .. tile_count)      MetalMoeTileDesc per grouped GEMM tile */
/*       indirect_args                  {ceil(d_ff_exp / BN), tile_count, 1} for */
/*                                      gate_up and {ceil(d_model / BN), tile_count, 1} */
/*                                      for down (MTLDispatchThreadgroupsIndirectArguments) */
/*     The order of rows inside one expert is the threadgroup-atomic arrival   */
/*     order; every consumer is row-independent and moe_ungroup_weighted_reduce */
/*     sums k = 0 .. top_k - 1 in fixed order, so results are deterministic.   */
/* -------------------------------------------------------------------------- */

constant uint MOE_GROUP_THREADS     = 256u;
constant uint MOE_GROUP_MAX_EXPERTS = METAL_MOE_GROUP_MAX_LOCAL_EXPERTS;
constant uint MOE_INVALID_SORTED    = 0xFFFFFFFFu;

kernel void moe_group_tokens(device const int         *expert_ids         [[buffer(0)]],
			     device uint              *expert_offsets     [[buffer(1)]],
			     device uint              *tile_offsets       [[buffer(2)]],
			     device uint              *sorted_tok_idx     [[buffer(3)]],
			     device uint              *tok_slot_to_sorted [[buffer(4)]],
			     device MetalMoeTileDesc  *tile_map           [[buffer(5)]],
			     device uint              *indirect_args      [[buffer(6)]],
			     constant MetalMoeGroupParams &p              [[buffer(7)]],
			     uint tid                                     [[thread_index_in_threadgroup]],
			     uint sg                                      [[simdgroup_index_in_threadgroup]],
			     uint lane                                    [[thread_index_in_simdgroup]])
{
	threadgroup atomic_uint cursor[MOE_GROUP_MAX_EXPERTS];
	threadgroup uint        eoff[MOE_GROUP_MAX_EXPERTS + 1u];
	threadgroup uint        toff[MOE_GROUP_MAX_EXPERTS + 1u];
	threadgroup uint        sg_cnt[MOE_GROUP_THREADS / 32u];
	threadgroup uint        sg_tile[MOE_GROUP_THREADS / 32u];

	const uint n_local = p.exp_end - p.exp_start;
	const uint n_slots = p.n_tokens * p.top_k;
	const uint tile_m  = p.tile_m;

	/* 1. per-expert histogram (threadgroup atomics) */
	for (uint e = tid; e < n_local; e += MOE_GROUP_THREADS)
		atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int eid = expert_ids[s];
		if (eid >= 0 && uint(eid) >= p.exp_start && uint(eid) < p.exp_end)
			atomic_fetch_add_explicit(&cursor[uint(eid) - p.exp_start], 1u,
						  memory_order_relaxed);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 2. exclusive prefix sums of rows and tiles (2 experts per thread) */
	const uint e0 = 2u * tid;
	const uint e1 = e0 + 1u;
	const uint c0 = (e0 < n_local) ? atomic_load_explicit(&cursor[e0], memory_order_relaxed) : 0u;
	const uint c1 = (e1 < n_local) ? atomic_load_explicit(&cursor[e1], memory_order_relaxed) : 0u;
	const uint t0 = (c0 + tile_m - 1u) / tile_m;
	const uint t1 = (c1 + tile_m - 1u) / tile_m;
	const uint pair_c = c0 + c1;
	const uint pair_t = t0 + t1;
	const uint inc_c  = simd_prefix_inclusive_sum(pair_c);
	const uint inc_t  = simd_prefix_inclusive_sum(pair_t);
	if (lane == 31u) {
		sg_cnt[sg]  = inc_c;
		sg_tile[sg] = inc_t;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	uint base_c = 0u, base_t = 0u, total_c = 0u, total_t = 0u;
	#pragma unroll
	for (uint s = 0u; s < MOE_GROUP_THREADS / 32u; s++) {
		if (s < sg) {
			base_c += sg_cnt[s];
			base_t += sg_tile[s];
		}
		total_c += sg_cnt[s];
		total_t += sg_tile[s];
	}
	const uint ex_c = base_c + inc_c - pair_c;
	const uint ex_t = base_t + inc_t - pair_t;
	if (e0 < n_local) {
		eoff[e0] = ex_c;
		toff[e0] = ex_t;
	}
	if (e1 < n_local) {
		eoff[e1] = ex_c + c0;
		toff[e1] = ex_t + t0;
	}
	if (tid == 0u) {
		eoff[n_local] = total_c;
		toff[n_local] = total_t;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint tile_count = toff[n_local];
	for (uint e = tid; e <= n_local; e += MOE_GROUP_THREADS) {
		expert_offsets[e] = eoff[e];
		tile_offsets[e]   = toff[e];
	}
	if (tid == 0u) {
		indirect_args[0] = (p.gate_up_cols + p.col_tile - 1u) / p.col_tile;
		indirect_args[1] = tile_count;
		indirect_args[2] = 1u;
		indirect_args[3] = 0u;
		indirect_args[4] = (p.down_cols + p.col_tile - 1u) / p.col_tile;
		indirect_args[5] = tile_count;
		indirect_args[6] = 1u;
		indirect_args[7] = 0u;
	}

	/* 3. tile map: tile g belongs to the last expert whose first tile is <= g */
	for (uint g = tid; g < tile_count; g += MOE_GROUP_THREADS) {
		uint lo = 0u, hi = n_local;
		while (hi - lo > 1u) {
			const uint mid = (lo + hi) >> 1;
			if (toff[mid] <= g)
				lo = mid;
			else
				hi = mid;
		}
		const uint rows_before = (g - toff[lo]) * tile_m;
		MetalMoeTileDesc td;
		td.local_exp = lo;
		td.m_start   = eoff[lo] + rows_before;
		td.m_len     = min(tile_m, eoff[lo + 1u] - eoff[lo] - rows_before);
		td.pad       = 0u;
		tile_map[g]  = td;
	}

	/* 4. scatter: cursors restart at each expert's first sorted row */
	for (uint e = tid; e < n_local; e += MOE_GROUP_THREADS)
		atomic_store_explicit(&cursor[e], eoff[e], memory_order_relaxed);
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint s = tid; s < n_slots; s += MOE_GROUP_THREADS) {
		const int eid = expert_ids[s];
		if (eid >= 0 && uint(eid) >= p.exp_start && uint(eid) < p.exp_end) {
			const uint pos = atomic_fetch_add_explicit(&cursor[uint(eid) - p.exp_start], 1u,
								   memory_order_relaxed);
			sorted_tok_idx[pos]    = s / p.top_k;
			tok_slot_to_sorted[s]  = pos;
		} else {
			tok_slot_to_sorted[s]  = MOE_INVALID_SORTED;
		}
	}
}

/*
 * moe_gather_sorted_x:
 *   Grid: (ceil(d_model / 256), n_tokens * top_k, 1) TGs, 256 threads
 *   sorted_x[s, c] = x[sorted_tok_idx[s], c] for s < total_routed (read from the
 *   device-side expert_offsets[n_local], so no CPU readback is needed).
 */
kernel void moe_gather_sorted_x(device const float          *x               [[buffer(0)]],
				device const uint           *sorted_tok_idx  [[buffer(1)]],
				device const uint           *expert_offsets  [[buffer(2)]],
				device float                *sorted_x        [[buffer(3)]],
				constant MetalMoeGatherParams &p             [[buffer(4)]],
				uint2 tgid                                   [[threadgroup_position_in_grid]],
				uint  tid                                    [[thread_index_in_threadgroup]])
{
	const uint s   = tgid.y;
	const uint col = tgid.x * 256u + tid;
	if (s >= p.max_rows || col >= p.d_model || s >= expert_offsets[p.n_local])
		return;
	const uint tok = sorted_tok_idx[s];
	sorted_x[ulong(s) * ulong(p.d_model) + ulong(col)] =
		x[ulong(tok) * ulong(p.d_model) + ulong(col)];
}

/*
 * moe_ungroup_weighted_reduce:
 *   Grid: (ceil(d_model / 256), n_tokens, 1) TGs, 256 threads
 *   out[t, c] = sum_{k = 0 .. top_k - 1} expert_weights[t * top_k + k] *
 *               sorted_out[tok_slot_to_sorted[t * top_k + k], c]
 *   Fixed ascending-k order, slots routed outside the local range skipped; a
 *   token with no local expert writes 0. No atomics.
 */
kernel void moe_ungroup_weighted_reduce(device const float            *sorted_out         [[buffer(0)]],
					device const uint             *tok_slot_to_sorted [[buffer(1)]],
					device const float            *expert_weights     [[buffer(2)]],
					device float                  *out                [[buffer(3)]],
					constant MetalMoeUngroupParams &p                 [[buffer(4)]],
					uint2 tgid                                        [[threadgroup_position_in_grid]],
					uint  tid                                         [[thread_index_in_threadgroup]])
{
	const uint t   = tgid.y;
	const uint col = tgid.x * 256u + tid;
	if (t >= p.n_tokens || col >= p.d_model)
		return;
	float acc = 0.0f;
	for (uint k = 0u; k < p.top_k; k++) {
		const uint slot = t * p.top_k + k;
		const uint s    = tok_slot_to_sorted[slot];
		if (s == MOE_INVALID_SORTED)
			continue;
		acc = fma(sorted_out[ulong(s) * ulong(p.d_model) + ulong(col)], expert_weights[slot], acc);
	}
	out[ulong(t) * ulong(p.d_model) + ulong(col)] = acc;
}

/*
 * moe_ungroup_weighted_reduce_bias:
 *   Same as moe_ungroup_weighted_reduce, adding down_bias[le, col] BEFORE weighting by w_k.
 */
kernel void moe_ungroup_weighted_reduce_bias(device const float         *sorted_out         [[buffer(0)]],
					     device const uint          *tok_slot_to_sorted [[buffer(1)]],
					     device const float         *expert_weights     [[buffer(2)]],
					     device const int           *expert_ids         [[buffer(3)]],
					     device const float         *down_bias          [[buffer(4)]],
					     device float               *out                [[buffer(5)]],
					     constant MoeDownBiasParams &p                  [[buffer(6)]],
					     uint2 tgid                                     [[threadgroup_position_in_grid]],
					     uint  tid                                      [[thread_index_in_threadgroup]])
{
	const uint t   = tgid.y;
	const uint col = tgid.x * 256u + tid;
	if (t >= p.n_tokens || col >= p.d_model)
		return;
	float acc = 0.0f;
	for (uint k = 0u; k < p.top_k; k++) {
		const uint slot = t * p.top_k + k;
		const uint s    = tok_slot_to_sorted[slot];
		if (s == MOE_INVALID_SORTED)
			continue;
		const int eid = expert_ids[slot];
		float val = sorted_out[ulong(s) * ulong(p.d_model) + ulong(col)];
		if (eid >= 0 && uint(eid) >= p.exp_start && uint(eid) < p.exp_end) {
			const uint le = uint(eid) - p.exp_start;
			val += down_bias[ulong(le) * ulong(p.d_model) + ulong(col)];
		}
		acc = fma(val, expert_weights[slot], acc);
	}
	out[ulong(t) * ulong(p.d_model) + ulong(col)] = acc;
}

kernel void moe_repeat_x_topk(device const float        *x     [[buffer(0)]],
			      device float              *x_rep [[buffer(1)]],
			      constant MoeRepeatXParams &p     [[buffer(2)]],
			      uint2 tgid                       [[threadgroup_position_in_grid]],
			      uint  tid                        [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 256u + tid;
	const uint tk  = tgid.y;
	if (col >= p.d_model || tk >= p.n_tokens * p.top_k)
		return;
	const uint t = tk / p.top_k;
	x_rep[ulong(tk) * ulong(p.d_model) + ulong(col)] =
		x[ulong(t) * ulong(p.d_model) + ulong(col)];
}

kernel void moe_scatter_sorted_weights(device const uint  *tok_slot_to_sorted [[buffer(0)]],
				       device const float *expert_weights     [[buffer(1)]],
				       device float       *sorted_weights     [[buffer(2)]],
				       constant uint      &n_slots            [[buffer(3)]],
				       uint gid                               [[thread_position_in_grid]])
{
	if (gid >= n_slots)
		return;
	const uint s = tok_slot_to_sorted[gid];
	if (s != MOE_INVALID_SORTED)
		sorted_weights[s] = expert_weights[gid];
}

kernel void moe_set_indirect_gu_args(device const uint *src_indirect [[buffer(0)]],
				     device uint       *dst_indirect [[buffer(1)]],
				     constant uint     &cols         [[buffer(2)]],
				     uint tid                        [[thread_position_in_grid]])
{
	if (tid == 0u) {
		dst_indirect[4] = (cols + 63u) / 64u;
		dst_indirect[5] = src_indirect[1];
		dst_indirect[6] = 1u;
		dst_indirect[7] = 0u;
	}
}

inline float gpt_oss_swiglu_metal(float g, float u, float limit, float alpha, float up_bias)
{
	const float g_c = (limit > 0.0f) ? min(g, limit) : g;
	const float u_c = (limit > 0.0f) ? clamp(u, -limit, limit) : u;
	const float sig = 1.0f / (1.0f + exp(-alpha * g_c));
	return (g_c * sig) * (u_c + up_bias);
}

inline void moe_apply_bias_and_act_row(device const float             *raw_gu,
				       device const float             *gu_bias,
				       device const float             *g_bias,
				       device const float             *u_bias,
				       device float                   *out_act,
				       device const float             *row_weights,
				       constant MoeGptOssSwiGluParams &p,
				       ulong                           row,
				       uint                            le,
				       uint                            col)
{
	const ulong act_idx = row * ulong(p.d_ff_exp) + ulong(col);
	const float in_scale = (p.scale_input != 0u) ? row_weights[row] : 1.0f;
	float g, u;
	if (p.is_fused != 0u) {
		const ulong row_off = row * ulong(2u * p.d_ff_exp);
		if (p.is_interleaved != 0u) {
			const ulong gi = 2ul * ulong(col);
			g = raw_gu[row_off + gi] * in_scale;
			u = raw_gu[row_off + gi + 1ul] * in_scale;
			if (p.has_gu_bias != 0u) {
				const ulong b_off = ulong(le) * ulong(2u * p.d_ff_exp);
				g += gu_bias[b_off + gi];
				u += gu_bias[b_off + gi + 1ul];
			}
		} else {
			g = raw_gu[row_off + ulong(col)] * in_scale;
			u = raw_gu[row_off + ulong(p.d_ff_exp) + ulong(col)] * in_scale;
			if (p.has_gu_bias != 0u) {
				const ulong b_off = ulong(le) * ulong(2u * p.d_ff_exp);
				g += gu_bias[b_off + ulong(col)];
				u += gu_bias[b_off + ulong(p.d_ff_exp) + ulong(col)];
			}
		}
	} else {
		g = out_act[act_idx] * in_scale;
		u = raw_gu[act_idx] * in_scale;
		if (p.has_g_bias != 0u)
			g += g_bias[ulong(le) * ulong(p.d_ff_exp) + ulong(col)];
		if (p.has_u_bias != 0u)
			u += u_bias[ulong(le) * ulong(p.d_ff_exp) + ulong(col)];
	}

	if (p.use_gptoss_act != 0u) {
		out_act[act_idx] = gpt_oss_swiglu_metal(g, u, p.limit, p.alpha, p.up_bias);
	} else {
		if (p.limit > 0.0f) {
			g = min(g, p.limit);
			u = clamp(u, -p.limit, p.limit);
		}
		out_act[act_idx] =
			(p.use_geglu_tanh != 0u) ? (gelu_tanh_f32(g) * u) : (silu_f32(g) * u);
	}
}

kernel void moe_gptoss_swiglu_decode(device const float             *raw_gu      [[buffer(0)]],
				     device const float             *gu_bias     [[buffer(1)]],
				     device const float             *g_bias      [[buffer(2)]],
				     device const float             *u_bias      [[buffer(3)]],
				     device const int               *expert_ids  [[buffer(4)]],
				     device float                   *out_act     [[buffer(5)]],
				     constant MoeGptOssSwiGluParams &p           [[buffer(6)]],
				     device const float             *row_weights [[buffer(7)]],
				     uint2 tgid                                  [[threadgroup_position_in_grid]],
				     uint  tid                                   [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 256u + tid;
	const uint row = tgid.y;
	if (col >= p.d_ff_exp || row >= p.n_rows)
		return;
	const int eid = expert_ids[row];
	if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
		return;
	const uint le = uint(eid) - p.exp_start;
	moe_apply_bias_and_act_row(raw_gu, gu_bias, g_bias, u_bias, out_act, row_weights, p,
				   ulong(row), le, col);
}

kernel void moe_gptoss_swiglu_grouped(device const float             *raw_gu      [[buffer(0)]],
				      device const float             *gu_bias     [[buffer(1)]],
				      device const float             *g_bias      [[buffer(2)]],
				      device const float             *u_bias      [[buffer(3)]],
				      device const MetalMoeTileDesc  *tile_map    [[buffer(4)]],
				      device float                   *out_act     [[buffer(5)]],
				      constant MoeGptOssSwiGluParams &p           [[buffer(6)]],
				      device const float             *row_weights [[buffer(7)]],
				      uint2 tgid                                  [[threadgroup_position_in_grid]],
				      uint  tid                                   [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 64u + tid;
	if (col >= p.d_ff_exp)
		return;
	const MetalMoeTileDesc td = tile_map[tgid.y];
	for (uint m = 0u; m < td.m_len; m++) {
		moe_apply_bias_and_act_row(raw_gu, gu_bias, g_bias, u_bias, out_act, row_weights, p,
					   ulong(td.m_start + m), td.local_exp, col);
	}
}

kernel void moe_add_weighted_down_bias(device const float         *down_bias      [[buffer(0)]],
				       device const int           *expert_ids     [[buffer(1)]],
				       device const float         *expert_weights [[buffer(2)]],
				       device float               *out_buf        [[buffer(3)]],
				       constant MoeDownBiasParams &p              [[buffer(4)]],
				       uint2 tgid                                 [[threadgroup_position_in_grid]],
				       uint  tid                                  [[thread_index_in_threadgroup]])
{
	const uint col = tgid.x * 256u + tid;
	const uint t   = tgid.y;
	if (col >= p.d_model || t >= p.n_tokens)
		return;
	float acc = 0.0f;
	for (uint k = 0u; k < p.top_k; k++) {
		const uint slot = t * p.top_k + k;
		const int  eid  = expert_ids[slot];
		if (eid < 0 || uint(eid) < p.exp_start || uint(eid) >= p.exp_end)
			continue;
		const uint le = uint(eid) - p.exp_start;
		acc = fma(down_bias[ulong(le) * ulong(p.d_model) + ulong(col)],
			  expert_weights[slot], acc);
	}
	out_buf[ulong(t) * ulong(p.d_model) + ulong(col)] += acc;
}


/*
 * shared_expert_gate_add:
 *   Grid: (n_tokens, 1, 1) TGs, 256 threads
 *   g = has_gate ? sigmoid(dot(x_norm[t], gate_w)) : 1.0f
 *   moe_out[t, d] += g * shexp_out[t, d]
 */
kernel void shared_expert_gate_add(device const float           *x_norm    [[buffer(0)]],
				   device const float           *gate_w    [[buffer(1)]],
				   device const float           *shexp_out [[buffer(2)]],
				   device float                 *moe_out   [[buffer(3)]],
				   constant SharedExpGateParams &p         [[buffer(4)]],
				   uint t                                  [[threadgroup_position_in_grid]],
				   uint tid                                [[thread_index_in_threadgroup]],
				   uint tg_size                            [[threads_per_threadgroup]],
				   uint sg                                 [[simdgroup_index_in_threadgroup]],
				   uint lane                               [[thread_index_in_simdgroup]],
				   uint n_sg                               [[simdgroups_per_threadgroup]])
{
	if (t >= p.n_tokens)
		return;

	threadgroup float tg_red[32];
	const ulong base = ulong(t) * ulong(p.d_model);
	float g = 1.0f;

	if (p.has_gate != 0u) {
		float d_acc = 0.0f;
		for (uint i = tid; i < p.d_model; i += tg_size)
			d_acc = fma(x_norm[base + i], gate_w[i], d_acc);
		d_acc = simd_sum(d_acc);
		if (lane == 0u)
			tg_red[sg] = d_acc;
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
			v = simd_sum(v);
			if (lane == 0u)
				tg_red[0] = sigmoid_f32(v);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		g = tg_red[0];
	}

	for (uint i = tid; i < p.d_model; i += tg_size)
		moe_out[base + i] = fma(g, shexp_out[base + i], moe_out[base + i]);
}

/* -------------------------------------------------------------------------- */

#endif /* CINDER_ENGINE_METAL_MOE_OPS_METAL */
