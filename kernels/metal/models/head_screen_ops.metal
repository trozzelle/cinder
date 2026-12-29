/*
 * Cinder: engine/kernels/head_screen_ops.metal
 *
 * Apple Silicon Metal 4 MSL kernels for HeadScreen 2-stage exact LM head
 * pruning + compact top-k gather + DFlash2 2-bit drafter plane scoring.
 * All reductions and compactions use simd_sum / simd_max / simd_shuffle_xor
 * and threadgroup memory only (ZERO atomics).
 */
#ifndef CINDER_ENGINE_HEAD_SCREEN_OPS_METAL
#define CINDER_ENGINE_HEAD_SCREEN_OPS_METAL

inline bool hs_is_not_nan(float v)
{
	return (as_type<uint>(v) & 0x7FFFFFFFu) <= 0x7F800000u;
}

inline bool hs_is_gt_neg_inf(float v)
{
	const uint b = as_type<uint>(v);
	return (b & 0x7FFFFFFFu) <= 0x7F800000u && b != 0xFF800000u;
}

inline float hs_ordered_u32_to_f32(uint u)
{
	const uint mask = ((u & 0x80000000u) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
	return as_type<float>(u ^ mask);
}

inline void hs_simd_argmax_lowidx(thread float &v, thread uint &idx)
{
	#pragma unroll
	for (ushort mask = 16u; mask > 0u; mask >>= 1u) {
		const float ov = simd_shuffle_xor(v, mask);
		const uint  oi = simd_shuffle_xor(idx, mask);
		if (ov > v || (ov == v && oi < idx)) {
			v   = ov;
			idx = oi;
		}
	}
}

inline uint hs_tg_sum_u32(uint v, threadgroup uint *sh_u32, uint sg, uint lane, uint n_sg)
{
	const uint wv = simd_sum(v);
	/* Wait for any prior caller's reads of sh_u32[0] across all simdgroups before overwriting. */
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (lane == 0u)
		sh_u32[sg] = wv;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const uint tv = simd_sum((lane < n_sg) ? sh_u32[lane] : 0u);
		if (lane == 0u)
			sh_u32[0] = tv;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return sh_u32[0];
}

inline void hs_eval_4b_xnorm(device const float  *xm,
			     device const uint   *codes4,
			     device const ushort *scales4,
			     uint                 V,
			     uint                 n_groups,
			     uint                 j,
			     bool                 active,
			     uint                 tid,
			     uint                 sg,
			     uint                 lane,
			     uint                 n_sg,
			     threadgroup float   *sh_x,
			     threadgroup float   *sh_red,
			     thread float        &out_hat4,
			     thread float        &out_xnorm)
{
	float acc4     = 0.0f;
	float xnorm_sq = 0.0f;

	for (uint g = 0u; g < n_groups; g++) {
		const float xv = xm[ulong(g) * 128ul + tid];
		sh_x[tid]      = xv;
		xnorm_sq       = fma(xv, xv, xnorm_sq);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (active) {
			const float sc    = f16_bits_to_f32(scales4[ulong(g) * ulong(V) + j]);
			const ulong cbase = ulong(g) * 16ul;
			float       g_acc = 0.0f;
			for (uint u = 0u; u < 16u; u++) {
				const uint word = codes4[(cbase + u) * ulong(V) + j];
				const uint kb   = u << 3;
				#pragma unroll
				for (uint n = 0u; n < 8u; n++) {
					const float q = float((word >> (n * 4u)) & 0xFu) - 7.5f;
					g_acc         = fma(sh_x[kb + n], q, g_acc);
				}
			}
			acc4 = fma(sc, g_acc, acc4);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const float xn_w = simd_sum(xnorm_sq);
	if (lane == 0u)
		sh_red[sg] = xn_w;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const float tot = simd_sum((lane < n_sg) ? sh_red[lane] : 0.0f);
		if (lane == 0u)
			sh_red[4] = sqrt(tot);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	out_hat4  = acc4;
	out_xnorm = sh_red[4];
	/* Ensure all simdgroups finish reading sh_red[4] before callers reuse sh_red[4..7]. */
	threadgroup_barrier(mem_flags::mem_threadgroup);
}

/* -------------------------------------------------------------------------- */
/* 1. head_screen_4b: 4-bit score + Cauchy-Schwarz upper bound per 128-row    */
/*    Grid: (B, M, 1) threadgroups, 128 threads (4 simdgroups)                */
/* -------------------------------------------------------------------------- */

kernel void head_screen_4b(device const float        *X       [[buffer(0)]],
			   device const uint         *codes4  [[buffer(1)]],
			   device const ushort       *scales4 [[buffer(2)]],
			   device const float        *enorm4  [[buffer(3)]],
			   device float              *bmax    [[buffer(4)]],
			   device float              *bub4    [[buffer(5)]],
			   constant HeadScreen4bParams &p     [[buffer(6)]],
			   uint2 tgid                         [[threadgroup_position_in_grid]],
			   uint2 ntg                          [[threadgroups_per_grid]],
			   uint  tid                          [[thread_index_in_threadgroup]],
			   uint  sg                           [[simdgroup_index_in_threadgroup]],
			   uint  lane                         [[thread_index_in_simdgroup]],
			   uint  n_sg                         [[simdgroups_per_threadgroup]])
{
	const uint b        = tgid.x;
	const uint m        = tgid.y;
	const uint j        = (b << 7) + tid;
	const bool active   = (j < p.V);
	const uint n_groups = p.K >> 7;
	device const float *xm = X + ulong(m) * ulong(p.K);

	threadgroup float sh_x[128];
	threadgroup float sh_red[8];

	float yhat4 = 0.0f;
	float xnorm = 0.0f;
	hs_eval_4b_xnorm(xm, codes4, scales4, p.V, n_groups, j, active,
			 tid, sg, lane, n_sg, sh_x, sh_red, yhat4, xnorm);

	float my_hat = -INFINITY;
	float my_ub  = -INFINITY;
	if (active) {
		my_hat = yhat4;
		my_ub  = yhat4 + ((xnorm > 0.0f) ? xnorm * enorm4[j] : 0.0f) + 1e-5f;
	}

	const float wm = simd_max(my_hat);
	const float wu = simd_max(my_ub);
	if (lane == 0u) {
		sh_red[sg]      = wm;
		sh_red[4u + sg] = wu;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const float gm = simd_max((lane < n_sg) ? sh_red[lane] : -INFINITY);
		const float gu = simd_max((lane < n_sg) ? sh_red[4u + lane] : -INFINITY);
		if (lane == 0u) {
			const ulong idx = ulong(m) * ulong(ntg.x) + b;
			bmax[idx]       = gm;
			bub4[idx]       = gu;
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 2. head_screen_mark_topk: select top-H blocks per token by bmax            */
/*    Grid: (M, 1, 1) threadgroups, 256 threads (8 simdgroups)                */
/* -------------------------------------------------------------------------- */

kernel void head_screen_mark_topk(device const float          *bmax          [[buffer(0)]],
				  device uchar                *hot_flags     [[buffer(1)]],
				  device uint                 *hot_block_ids [[buffer(2)]],
				  device uint                 *hot_counts    [[buffer(3)]],
				  constant HeadScreenMarkParams &p           [[buffer(4)]],
				  uint tgid                                  [[threadgroup_position_in_grid]],
				  uint tid                                   [[thread_index_in_threadgroup]],
				  uint tg_size                               [[threads_per_threadgroup]],
				  uint sg                                    [[simdgroup_index_in_threadgroup]],
				  uint lane                                  [[thread_index_in_simdgroup]],
				  uint n_sg                                  [[simdgroups_per_threadgroup]])
{
	const uint m = tgid;
	device uchar       *m_flags = hot_flags + ulong(m) * ulong(p.B);
	device const float *m_bmax  = bmax + ulong(m) * ulong(p.B);
	device uint        *m_ids   = hot_block_ids + ulong(m) * ulong(p.H);

	for (uint b = tid; b < p.B; b += tg_size)
		m_flags[b] = 0u;
	threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

	threadgroup float sh_v[8];
	threadgroup uint  sh_i[8];
	threadgroup uint  sh_sel;

	const uint keep = (p.H < p.B) ? p.H : p.B;
	uint valid_count = 0u;
	for (uint iter = 0u; iter < keep; iter++) {
		float best_v = -INFINITY;
		uint  best_b = 0xFFFFFFFFu;
		for (uint b = tid; b < p.B; b += tg_size) {
			if (m_flags[b] == 0u) {
				const float v = m_bmax[b];
				if (hs_is_not_nan(v) && (v > best_v || (v == best_v && b < best_b))) {
					best_v = v;
					best_b = b;
				}
			}
		}
		hs_simd_argmax_lowidx(best_v, best_b);
		if (lane == 0u) {
			sh_v[sg] = best_v;
			sh_i[sg] = best_b;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (sg == 0u) {
			float gv = (lane < n_sg) ? sh_v[lane] : -INFINITY;
			uint  gi = (lane < n_sg) ? sh_i[lane] : 0xFFFFFFFFu;
			hs_simd_argmax_lowidx(gv, gi);
			if (lane == 0u) {
				sh_sel = gi;
				if (gi < p.B) {
					m_flags[gi] = 1u;
					m_ids[iter] = gi;
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
		if (sh_sel >= p.B)
			break;
		valid_count++;
	}

	if (tid == 0u)
		hot_counts[m] = valid_count;
}

/* -------------------------------------------------------------------------- */
/* 3. head_screen_refine_2b: refine surviving non-hot blocks with +2b plane   */
/*    Grid: (B, M, 1) threadgroups, 128 threads (4 simdgroups)                */
/* -------------------------------------------------------------------------- */

kernel void head_screen_refine_2b(device const float          *X          [[buffer(0)]],
				  device const uint           *codes4     [[buffer(1)]],
				  device const ushort         *scales4    [[buffer(2)]],
				  device const uint           *codes2     [[buffer(3)]],
				  device const ushort         *scales2    [[buffer(4)]],
				  device const float          *enorm6     [[buffer(5)]],
				  device const float          *bub4       [[buffer(6)]],
				  device const uchar          *hot_flags  [[buffer(7)]],
				  device const float          *hot_logits [[buffer(8)]],
				  device const uint           *hot_counts [[buffer(9)]],
				  device uchar                *surv_flags [[buffer(10)]],
				  constant HeadScreenRefineParams &p      [[buffer(11)]],
				  uint2 tgid                              [[threadgroup_position_in_grid]],
				  uint  tid                               [[thread_index_in_threadgroup]],
				  uint  sg                                [[simdgroup_index_in_threadgroup]],
				  uint  lane                              [[thread_index_in_simdgroup]],
				  uint  n_sg                              [[simdgroups_per_threadgroup]])
{
	const uint  b     = tgid.x;
	const uint  m     = tgid.y;
	const ulong b_idx = ulong(m) * ulong(p.B) + b;

	if (b >= p.B)
		return;
	if (hot_flags[b_idx] != 0u) {
		if (tid == 0u)
			surv_flags[b_idx] = 0u;
		return;
	}

	threadgroup float sh_x[128];
	threadgroup float sh_red[8];
	threadgroup uint  sh_cnt[4];

	const uint n_hot = hot_counts[m] * 128u;
	device const float *m_hot = hot_logits + ulong(m) * ulong(p.H) * 128ul;

	if (p.top_k <= 1u) {
		float mx = -INFINITY;
		for (uint i = tid; i < n_hot; i += 128u) {
			const float v = m_hot[i];
			if (hs_is_not_nan(v) && v > mx)
				mx = v;
		}
		const float wm = simd_max(mx);
		if (lane == 0u)
			sh_red[sg] = wm;
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (sg == 0u) {
			const float gm = simd_max((lane < n_sg) ? sh_red[lane] : -INFINITY);
			if (lane == 0u)
				sh_red[0] = gm;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	} else {
		uint local_valid = 0u;
		for (uint i = tid; i < n_hot; i += 128u) {
			if (hs_is_gt_neg_inf(m_hot[i]))
				local_valid++;
		}
		const uint total_valid = hs_tg_sum_u32(local_valid, sh_cnt, sg, lane, n_sg);

		if (total_valid < p.top_k) {
			if (tid == 0u)
				sh_red[0] = -INFINITY;
			threadgroup_barrier(mem_flags::mem_threadgroup);
		} else {
			uint cur = 0u;
			for (int bit = 31; bit >= 0; --bit) {
				const uint cand = cur | (1u << uint(bit));
				uint c = 0u;
				for (uint i = tid; i < n_hot; i += 128u) {
					const float v = m_hot[i];
					if (hs_is_gt_neg_inf(v) && cinder_ordered_float_key(v) >= cand)
						c++;
				}
				if (hs_tg_sum_u32(c, sh_cnt, sg, lane, n_sg) >= p.top_k)
					cur = cand;
			}
			if (tid == 0u)
				sh_red[0] = hs_ordered_u32_to_f32(cur);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}

	const float kth_best = sh_red[0];
	if (bub4[b_idx] < kth_best) {
		if (tid == 0u)
			surv_flags[b_idx] = 0u;
		return;
	}

	const uint j        = (b << 7) + tid;
	const bool active   = (j < p.V);
	const uint n_groups = p.K >> 7;
	device const float *xm = X + ulong(m) * ulong(p.K);
	float acc6     = 0.0f;
	float xnorm_sq = 0.0f;

	for (uint g = 0u; g < n_groups; g++) {
		const float xv = xm[ulong(g) * 128ul + tid];
		sh_x[tid]      = xv;
		xnorm_sq       = fma(xv, xv, xnorm_sq);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (active) {
			const ulong V64 = ulong(p.V);
			const ulong g64 = ulong(g);
			const float s4  = f16_bits_to_f32(scales4[g64 * V64 + j]);
			const float s2  = f16_bits_to_f32(scales2[g64 * V64 + j]);
			const ulong c4b = g64 * 16ul;
			const ulong c2b = g64 * 8ul;
			float g4 = 0.0f;
			float g2 = 0.0f;

			for (uint u = 0u; u < 16u; u++) {
				const uint w4 = codes4[(c4b + u) * V64 + j];
				const uint kb = u << 3;
				#pragma unroll
				for (uint n = 0u; n < 8u; n++) {
					const float q = float((w4 >> (n * 4u)) & 0xFu) - 7.5f;
					g4            = fma(sh_x[kb + n], q, g4);
				}
			}
			for (uint u = 0u; u < 8u; u++) {
				const uint w2 = codes2[(c2b + u) * V64 + j];
				const uint kb = u << 4;
				#pragma unroll
				for (uint n = 0u; n < 16u; n++) {
					const float q = float((w2 >> (n * 2u)) & 0x3u) - 1.5f;
					g2            = fma(sh_x[kb + n], q, g2);
				}
			}
			acc6 = fma(s4, g4, fma(s2, g2, acc6));
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	const float xn_w = simd_sum(xnorm_sq);
	if (lane == 0u)
		sh_red[sg] = xn_w;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const float tot = simd_sum((lane < n_sg) ? sh_red[lane] : 0.0f);
		if (lane == 0u)
			sh_red[4] = sqrt(tot);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);
	const float xnorm = sh_red[4];

	float my_ub = -INFINITY;
	if (active)
		my_ub = acc6 + ((xnorm > 0.0f) ? xnorm * enorm6[j] : 0.0f) + 1e-5f;

	const float wu = simd_max(my_ub);
	if (lane == 0u)
		sh_red[sg] = wu;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	if (sg == 0u) {
		const float gu = simd_max((lane < n_sg) ? sh_red[lane] : -INFINITY);
		if (lane == 0u)
			surv_flags[b_idx] = (gu >= kth_best) ? 1u : 0u;
	}
}

/* -------------------------------------------------------------------------- */
/* 4. head_screen_gather_topk: exact top-k gather into CompactLogitRow        */
/*    Grid: (M, 1, 1) threadgroups, 256 threads (8 simdgroups)                */
/* -------------------------------------------------------------------------- */

constant uint HS_VISIT_VALID     = 0u;
constant uint HS_VISIT_GE_KEY    = 1u;
constant uint HS_VISIT_GT_EQ     = 2u;
constant uint HS_VISIT_EQ_LE_TOK = 3u;

inline uint hs_collect_surv_blocks(device const uchar *m_surv_flags,
				   uint                b0,
				   uint                B,
				   threadgroup uint   *sh_act_b,
				   threadgroup uint   *sh_scan,
				   uint                tid,
				   uint                sg,
				   uint                lane,
				   uint                n_sg)
{
	const uint b    = b0 + tid;
	const bool surv = (tid < 128u) && (b < B) && (m_surv_flags[b] != 0u);
	uint       act  = 0u;
	const uint slot = cinder_tg_excl_scan(surv ? 1u : 0u, sh_scan, sg, lane, n_sg, act);
	if (surv)
		sh_act_b[slot] = b;
	threadgroup_barrier(mem_flags::mem_threadgroup);
	return act;
}

inline void hs_count_candidates(uint                mode,
				device const float *m_logits,
				device const float *m_hot,
				device const uint  *m_hot_ids,
				uint                n_hot_blocks,
				device const uchar *m_surv_flags,
				uint                V,
				uint                B,
				uint                arg_u32,
				float               arg_f32,
				threadgroup uint   *sh_act_b,
				threadgroup uint   *sh_scan,
				uint                tid,
				uint                sg,
				uint                lane,
				uint                n_sg,
				thread uint        &out_c0,
				thread uint        &out_c1)
{
	uint c0 = 0u;
	uint c1 = 0u;
	const uint n_hot_elem = n_hot_blocks * 128u;
	for (uint idx = tid; idx < n_hot_elem; idx += 256u) {
		const uint tok = m_hot_ids[idx >> 7] * 128u + (idx & 127u);
		if (tok < V) {
			const float v = m_hot[idx];
			if (mode == HS_VISIT_VALID) {
				c0 += hs_is_not_nan(v) ? 1u : 0u;
			} else if (mode == HS_VISIT_GE_KEY) {
				c0 += (hs_is_not_nan(v) && cinder_ordered_float_key(v) >= arg_u32) ? 1u : 0u;
			} else if (mode == HS_VISIT_GT_EQ) {
				c0 += (v > arg_f32) ? 1u : 0u;
				c1 += (v == arg_f32) ? 1u : 0u;
			} else {
				c0 += (hs_is_not_nan(v) && v == arg_f32 && tok <= arg_u32) ? 1u : 0u;
			}
		}
	}

	for (uint b0 = 0u; b0 < B; b0 += 128u) {
		const uint act = hs_collect_surv_blocks(m_surv_flags, b0, B, sh_act_b, sh_scan,
							tid, sg, lane, n_sg);
		for (uint p = (tid >> 7); p < act; p += 2u) {
			const uint tok = (sh_act_b[p] << 7) + (tid & 127u);
			if (tok < V) {
				const float v = m_logits[tok];
				if (mode == HS_VISIT_VALID) {
					c0 += hs_is_not_nan(v) ? 1u : 0u;
				} else if (mode == HS_VISIT_GE_KEY) {
					c0 += (hs_is_not_nan(v) &&
					       cinder_ordered_float_key(v) >= arg_u32) ? 1u : 0u;
				} else if (mode == HS_VISIT_GT_EQ) {
					c0 += (v > arg_f32) ? 1u : 0u;
					c1 += (v == arg_f32) ? 1u : 0u;
				} else {
					c0 += (hs_is_not_nan(v) && v == arg_f32 && tok <= arg_u32)
						      ? 1u : 0u;
				}
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	out_c0 = c0;
	out_c1 = c1;
}

kernel void head_screen_gather_topk(device const float          *logits_full   [[buffer(0)]],
				    device const float          *hot_logits    [[buffer(1)]],
				    device const uint           *hot_block_ids [[buffer(2)]],
				    device const uint           *hot_counts    [[buffer(3)]],
				    device const uchar          *surv_flags    [[buffer(4)]],
				    device uint                 *out_rows_u32  [[buffer(5)]],
				    constant HeadScreenGatherParams &p         [[buffer(6)]],
				    uint tgid                                  [[threadgroup_position_in_grid]],
				    uint tid                                   [[thread_index_in_threadgroup]],
				    uint sg                                    [[simdgroup_index_in_threadgroup]],
				    uint lane                                  [[thread_index_in_simdgroup]],
				    uint n_sg                                  [[simdgroups_per_threadgroup]])
{
	const uint m = tgid;

	/* Matches CompactLogitRow: count (1 u32) + ids[256] (256 u32) + logits[256] (256 u32). */
	constexpr uint kRowStrideU32 = 1u + 256u + 256u;
	device uint  *dst_u32       = out_rows_u32 + ulong(m) * ulong(kRowStrideU32);
	device int   *dst_ids       = (device int *)(dst_u32 + 1u);
	device float *dst_logits    = (device float *)(dst_u32 + 1u + 256u);

	device const float *m_logits     = logits_full + ulong(m) * ulong(p.V);
	device const float *m_hot        = hot_logits + ulong(m) * ulong(p.H) * 128ul;
	device const uint  *m_hot_ids    = hot_block_ids + ulong(m) * ulong(p.H);
	const uint          n_hot_blocks = hot_counts[m];
	device const uchar *m_surv_flags = surv_flags + ulong(m) * ulong(p.B);

	threadgroup uint  sh_act_b[128];
	threadgroup uint  sh_scan[8];
	threadgroup float sh_wmax[8];
	threadgroup uint  sh_widx[8];
	threadgroup uint  sh_u32[8];
	threadgroup int   sh_ids[256];
	threadgroup float sh_vals[256];

	if (p.top_k <= 1u) {
		float best_v = -INFINITY;
		uint  best_t = 0xFFFFFFFFu;
		const uint n_hot_elem = n_hot_blocks * 128u;
		for (uint idx = tid; idx < n_hot_elem; idx += 256u) {
			const uint tok = m_hot_ids[idx >> 7] * 128u + (idx & 127u);
			if (tok < p.V) {
				const float v = m_hot[idx];
				if (hs_is_not_nan(v) && (v > best_v || (v == best_v && tok < best_t))) {
					best_v = v;
					best_t = tok;
				}
			}
		}
		for (uint b0 = 0u; b0 < p.B; b0 += 128u) {
			const uint act = hs_collect_surv_blocks(m_surv_flags, b0, p.B, sh_act_b, sh_scan,
								tid, sg, lane, n_sg);
			for (uint p_idx = (tid >> 7); p_idx < act; p_idx += 2u) {
				const uint tok = (sh_act_b[p_idx] << 7) + (tid & 127u);
				if (tok < p.V) {
					const float v = m_logits[tok];
					if (hs_is_not_nan(v) && (v > best_v || (v == best_v && tok < best_t))) {
						best_v = v;
						best_t = tok;
					}
				}
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
		hs_simd_argmax_lowidx(best_v, best_t);
		if (lane == 0u) {
			sh_wmax[sg] = best_v;
			sh_widx[sg] = best_t;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (sg == 0u) {
			float gv = (lane < n_sg) ? sh_wmax[lane] : -INFINITY;
			uint  gt = (lane < n_sg) ? sh_widx[lane] : 0xFFFFFFFFu;
			hs_simd_argmax_lowidx(gv, gt);
			if (lane == 0u) {
				sh_vals[0] = (gt < p.V) ? gv : -INFINITY;
				sh_ids[0]  = (gt < p.V) ? int(gt) : -1;
				sh_u32[0]  = (gt < p.V) ? 1u : 0u;
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
		const uint keep = sh_u32[0];
		if (tid == 0u)
			dst_u32[0] = keep;
		dst_ids[tid]    = (tid < keep) ? sh_ids[tid] : -1;
		dst_logits[tid] = (tid < keep) ? sh_vals[tid] : -INFINITY;
		return;
	}

	const uint want_k = (p.top_k < 256u) ? p.top_k : 256u;
	uint local_valid = 0u;
	uint unused_c1   = 0u;
	hs_count_candidates(HS_VISIT_VALID, m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    p.V, p.B, 0u, 0.0f, sh_act_b, sh_scan, tid, sg, lane, n_sg,
			    local_valid, unused_c1);
	const uint total_valid = hs_tg_sum_u32(local_valid, sh_u32, sg, lane, n_sg);
	const uint keep        = (want_k < total_valid) ? want_k : total_valid;

	if (keep == 0u) {
		if (tid == 0u)
			dst_u32[0] = 0u;
		dst_ids[tid]    = -1;
		dst_logits[tid] = -INFINITY;
		return;
	}

	uint cur = 0u;
	for (int bit = 31; bit >= 0; --bit) {
		const uint cand = cur | (1u << uint(bit));
		uint c = 0u;
		hs_count_candidates(HS_VISIT_GE_KEY, m_logits, m_hot, m_hot_ids, n_hot_blocks,
				    m_surv_flags, p.V, p.B, cand, 0.0f, sh_act_b, sh_scan,
				    tid, sg, lane, n_sg, c, unused_c1);
		if (hs_tg_sum_u32(c, sh_u32, sg, lane, n_sg) >= keep)
			cur = cand;
	}
	const float kth_val = hs_ordered_u32_to_f32(cur);

	uint l_gt = 0u;
	uint l_eq = 0u;
	hs_count_candidates(HS_VISIT_GT_EQ, m_logits, m_hot, m_hot_ids, n_hot_blocks, m_surv_flags,
			    p.V, p.B, 0u, kth_val, sh_act_b, sh_scan, tid, sg, lane, n_sg,
			    l_gt, l_eq);
	const uint gt_total = hs_tg_sum_u32(l_gt, sh_widx, sg, lane, n_sg);
	const uint eq_total = hs_tg_sum_u32(l_eq, sh_u32, sg, lane, n_sg);
	const uint eq_quota = (keep > gt_total) ? (keep - gt_total) : 0u;

	uint eq_max_id = p.V;
	if (eq_total > eq_quota) {
		uint lo = 0u;
		uint hi = p.V;
		for (uint step = 0u; step < 24u && lo < hi; step++) {
			const uint mid = lo + ((hi - lo) >> 1);
			uint c_le = 0u;
			hs_count_candidates(HS_VISIT_EQ_LE_TOK, m_logits, m_hot, m_hot_ids, n_hot_blocks,
					    m_surv_flags, p.V, p.B, mid, kth_val, sh_act_b, sh_scan,
					    tid, sg, lane, n_sg, c_le, unused_c1);
			if (hs_tg_sum_u32(c_le, sh_u32, sg, lane, n_sg) >= eq_quota)
				hi = mid;
			else
				lo = mid + 1u;
		}
		eq_max_id = lo;
	}

	sh_ids[tid]  = 0x7FFFFFFF;
	sh_vals[tid] = -INFINITY;
	threadgroup_barrier(mem_flags::mem_threadgroup);

	uint out_cnt = 0u;
	const uint n_hot_elem = n_hot_blocks * 128u;
	for (uint base = 0u; base < n_hot_elem; base += 256u) {
		const uint idx = base + tid;
		bool  take = false;
		uint  tok  = 0u;
		float v    = 0.0f;
		if (idx < n_hot_elem) {
			tok = m_hot_ids[idx >> 7] * 128u + (idx & 127u);
			if (tok < p.V) {
				v = m_hot[idx];
				take = hs_is_not_nan(v) &&
				       (v > kth_val || (v == kth_val && eq_quota > 0u && tok <= eq_max_id));
			}
		}
		uint batch_cnt = 0u;
		const uint off = cinder_tg_excl_scan(take ? 1u : 0u, sh_scan, sg, lane, n_sg, batch_cnt);
		if (take && (out_cnt + off) < 256u) {
			sh_ids[out_cnt + off]  = int(tok);
			sh_vals[out_cnt + off] = v;
		}
		out_cnt += batch_cnt;
	}

	for (uint b0 = 0u; b0 < p.B; b0 += 128u) {
		const uint act = hs_collect_surv_blocks(m_surv_flags, b0, p.B, sh_act_b, sh_scan,
							tid, sg, lane, n_sg);
		for (uint p0 = 0u; p0 < act; p0 += 2u) {
			const uint p_idx = p0 + (tid >> 7);
			bool  take = false;
			uint  tok  = 0u;
			float v    = 0.0f;
			if (p_idx < act) {
				tok = (sh_act_b[p_idx] << 7) + (tid & 127u);
				if (tok < p.V) {
					v = m_logits[tok];
					take = hs_is_not_nan(v) &&
					       (v > kth_val ||
						(v == kth_val && eq_quota > 0u && tok <= eq_max_id));
				}
			}
			uint batch_cnt = 0u;
			const uint off = cinder_tg_excl_scan(take ? 1u : 0u, sh_scan, sg, lane, n_sg,
							     batch_cnt);
			if (take && (out_cnt + off) < 256u) {
				sh_ids[out_cnt + off]  = int(tok);
				sh_vals[out_cnt + off] = v;
			}
			out_cnt += batch_cnt;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint k = 2u; k <= 256u; k <<= 1) {
		for (uint j = (k >> 1); j > 0u; j >>= 1) {
			const uint ixj = tid ^ j;
			if (ixj > tid) {
				const float va = sh_vals[tid];
				const int   ia = sh_ids[tid];
				const float vb = sh_vals[ixj];
				const int   ib = sh_ids[ixj];
				const bool  a_better = (va > vb) || (va == vb && uint(ia) < uint(ib));
				const bool  want_a_first = ((tid & k) == 0u);
				if (want_a_first ? !a_better : a_better) {
					sh_vals[tid] = vb;
					sh_ids[tid]  = ib;
					sh_vals[ixj] = va;
					sh_ids[ixj]  = ia;
				}
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}

	if (tid == 0u)
		dst_u32[0] = keep;
	dst_ids[tid]    = (tid < keep) ? sh_ids[tid] : -1;
	dst_logits[tid] = (tid < keep) ? sh_vals[tid] : -INFINITY;
}

/* -------------------------------------------------------------------------- */
/* 5. head_screen_draft_2b: DFlash2 2-bit symmetric drafter lm_head           */
/*    Grid: (B, M, 1) threadgroups, 128 threads                               */
/* -------------------------------------------------------------------------- */

kernel void head_screen_draft_2b(device const float           *X          [[buffer(0)]],
				 device const uint            *codes2     [[buffer(1)]],
				 device const ushort          *scales2    [[buffer(2)]],
				 device float                 *logits_out [[buffer(3)]],
				 constant HeadScreenDraft2bParams &p      [[buffer(4)]],
				 uint2 tgid                               [[threadgroup_position_in_grid]],
				 uint  tid                                [[thread_index_in_threadgroup]])
{
	const uint b        = tgid.x;
	const uint m        = tgid.y;
	const uint j        = (b << 7) + tid;
	const bool active   = (j < p.V);
	const uint n_groups = p.K >> 7;
	device const float *xm = X + ulong(m) * ulong(p.K);

	threadgroup float sh_x[128];
	float             acc2 = 0.0f;

	for (uint g = 0u; g < n_groups; g++) {
		sh_x[tid] = xm[ulong(g) * 128ul + tid];
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (active) {
			const ulong V64 = ulong(p.V);
			const ulong g64 = ulong(g);
			const float s2  = f16_bits_to_f32(scales2[g64 * V64 + j]);
			const ulong c2b = g64 * 8ul;
			float       g2  = 0.0f;
			for (uint u = 0u; u < 8u; u++) {
				const uint w2 = codes2[(c2b + u) * V64 + j];
				const uint kb = u << 4;
				#pragma unroll
				for (uint n = 0u; n < 16u; n++) {
					const float q = float((w2 >> (n * 2u)) & 0x3u) - 1.5f;
					g2            = fma(sh_x[kb + n], q, g2);
				}
			}
			acc2 = fma(s2, g2, acc2);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}

	if (active)
		logits_out[ulong(m) * ulong(p.V) + j] = acc2;
}

#endif /* CINDER_ENGINE_HEAD_SCREEN_OPS_METAL */
