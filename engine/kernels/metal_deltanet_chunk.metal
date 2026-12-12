/*
 * Cinder Stage 1B: engine/kernels/metal_deltanet_chunk.metal
 *
 * 2-stage on-chip-state Chunked WY Gated DeltaNet prefill kernels (Metal 3.1):
 *   1. deltanet_chunk_wy_prep        — L2-norm Q/K, prefix-sum G, exact WY inverse
 *                                      A = (I + T)^{-1}, WY factors W and U
 *   2. deltanet_chunk_state_out_k64  — On-chip FP32 state S[64 x 32] across all chunks
 *   3. deltanet_chunk_state_out_k128 — On-chip FP32 state S[128 x 32] across all chunks
 *   4. deltanet_rms_norm_gate        — Per-head RMSNorm + SiLU / Sigmoid gating
 *
 * All 6 scratch buffers are head-major [v_heads, n_tokens, ...] so each (vh, chunk)
 * slice is contiguous. All helpers from metal_common.metal (softplus_f32, sigmoid_f32,
 * silu_f32) are reused directly (ADR 0002 Invariant 6).
 */
#ifndef CINDER_METAL_DELTANET_CHUNK_METAL
#define CINDER_METAL_DELTANET_CHUNK_METAL

constant uint DN_CHUNK_C  = 32u;
constant uint DN_TILE_V   = 32u;
constant uint DN_K_STRIDE = 132u; /* >= 128 + 4 pad to avoid bank conflicts */
constant uint DN_MMA_LD   = 36u;  /* 32 + 4 half-element row pad */

/* Aliased threadgroup staging buffer (4,608 B):
 *   ab.a / ab.b: two 32 x 36 half tiles for simdgroup_half8x8 MMA
 *   tmp:         one 32 x 32 FP32 tile (4,096 B <= 4,608 B) for epilogue / scaling */
union DnChunkStage {
	struct {
		half a[DN_CHUNK_C * DN_MMA_LD];
		half b[DN_CHUNK_C * DN_MMA_LD];
	} ab;
	float tmp[DN_CHUNK_C * DN_TILE_V];
};

inline void dn_zero_acc32(thread simdgroup_float8x8 (&acc)[2][2])
{
	#pragma unroll
	for (uint mi = 0u; mi < 2u; mi++) {
		#pragma unroll
		for (uint ni = 0u; ni < 2u; ni++) {
			acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
		}
	}
}

/* C[32 x 32] += A[32 x 32] @ B[32 x 32] (both row-major stride DN_MMA_LD). */
inline void dn_mma_kstep_nn(threadgroup const half           *sh_A,
			    threadgroup const half           *sh_B,
			    thread simdgroup_float8x8 (&acc)[2][2],
			    uint                              sg_m,
			    uint                              sg_n)
{
	#pragma unroll
	for (uint kk = 0u; kk < 4u; kk++) {
		simdgroup_half8x8 a[2];
		simdgroup_half8x8 b[2];
		#pragma unroll
		for (uint mi = 0u; mi < 2u; mi++) {
			simdgroup_load(a[mi],
				       sh_A + (sg_m * 16u + mi * 8u) * DN_MMA_LD + kk * 8u,
				       DN_MMA_LD);
		}
		#pragma unroll
		for (uint ni = 0u; ni < 2u; ni++) {
			simdgroup_load(b[ni],
				       sh_B + (kk * 8u) * DN_MMA_LD + (sg_n * 16u + ni * 8u),
				       DN_MMA_LD);
		}
		#pragma unroll
		for (uint mi = 0u; mi < 2u; mi++) {
			#pragma unroll
			for (uint ni = 0u; ni < 2u; ni++) {
				simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
			}
		}
	}
}

/* C[32 x 32] += A[32 x 32] @ B[32 x 32]^T (both row-major stride DN_MMA_LD). */
inline void dn_mma_kstep_nt(threadgroup const half           *sh_A,
			    threadgroup const half           *sh_B,
			    thread simdgroup_float8x8 (&acc)[2][2],
			    uint                              sg_m,
			    uint                              sg_n)
{
	#pragma unroll
	for (uint kk = 0u; kk < 4u; kk++) {
		simdgroup_half8x8 a[2];
		simdgroup_half8x8 b[2];
		#pragma unroll
		for (uint mi = 0u; mi < 2u; mi++) {
			simdgroup_load(a[mi],
				       sh_A + (sg_m * 16u + mi * 8u) * DN_MMA_LD + kk * 8u,
				       DN_MMA_LD);
		}
		#pragma unroll
		for (uint ni = 0u; ni < 2u; ni++) {
			simdgroup_load(b[ni],
				       sh_B + (sg_n * 16u + ni * 8u) * DN_MMA_LD + kk * 8u,
				       DN_MMA_LD,
				       ulong2(0, 0),
				       true);
		}
		#pragma unroll
		for (uint mi = 0u; mi < 2u; mi++) {
			#pragma unroll
			for (uint ni = 0u; ni < 2u; ni++) {
				simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
			}
		}
	}
}

/* C[32 x 32] += A[32 x 32]^T @ B[32 x 32] (both row-major stride DN_MMA_LD). */
inline void dn_mma_kstep_tn(threadgroup const half           *sh_A,
			    threadgroup const half           *sh_B,
			    thread simdgroup_float8x8 (&acc)[2][2],
			    uint                              sg_m,
			    uint                              sg_n)
{
	#pragma unroll
	for (uint kk = 0u; kk < 4u; kk++) {
		simdgroup_half8x8 a[2];
		simdgroup_half8x8 b[2];
		#pragma unroll
		for (uint mi = 0u; mi < 2u; mi++) {
			simdgroup_load(a[mi],
				       sh_A + (kk * 8u) * DN_MMA_LD + (sg_m * 16u + mi * 8u),
				       DN_MMA_LD,
				       ulong2(0, 0),
				       true);
		}
		#pragma unroll
		for (uint ni = 0u; ni < 2u; ni++) {
			simdgroup_load(b[ni],
				       sh_B + (kk * 8u) * DN_MMA_LD + (sg_n * 16u + ni * 8u),
				       DN_MMA_LD);
		}
		#pragma unroll
		for (uint mi = 0u; mi < 2u; mi++) {
			#pragma unroll
			for (uint ni = 0u; ni < 2u; ni++) {
				simdgroup_multiply_accumulate(acc[mi][ni], a[mi], b[ni], acc[mi][ni]);
			}
		}
	}
}

inline void dn_store_tile32(threadgroup float               *dst,
			    thread simdgroup_float8x8 (&acc)[2][2],
			    uint                             sg_m,
			    uint                             sg_n)
{
	#pragma unroll
	for (uint mi = 0u; mi < 2u; mi++) {
		#pragma unroll
		for (uint ni = 0u; ni < 2u; ni++) {
			simdgroup_store(acc[mi][ni],
					dst + (sg_m * 16u + mi * 8u) * DN_TILE_V + (sg_n * 16u + ni * 8u),
					DN_TILE_V);
		}
	}
}

inline void dn_load_tile32(thread simdgroup_float8x8 (&acc)[2][2],
			   threadgroup const float         *src,
			   uint                             sg_m,
			   uint                             sg_n)
{
	#pragma unroll
	for (uint mi = 0u; mi < 2u; mi++) {
		#pragma unroll
		for (uint ni = 0u; ni < 2u; ni++) {
			simdgroup_load(acc[mi][ni],
				       src + (sg_m * 16u + mi * 8u) * DN_TILE_V + (sg_n * 16u + ni * 8u),
				       DN_TILE_V);
		}
	}
}

/* -------------------------------------------------------------------------- */
/* 1. deltanet_chunk_wy_prep                                                  */
/*    Grid: (v_heads, n_chunks, 1), Threads: 128 (4 simdgroups)               */
/*    Static threadgroup memory: 21,248 B (20.75 KiB <= 32 KiB)               */
/* -------------------------------------------------------------------------- */

kernel void deltanet_chunk_wy_prep(device const float          *qkv_conv    [[buffer(0)]],
				   device const float          *a_all       [[buffer(1)]],
				   device const float          *b_all       [[buffer(2)]],
				   device const float          *ssm_dt_bias [[buffer(3)]],
				   device const float          *ssm_a       [[buffer(4)]],
				   device float                *dn_q_norm   [[buffer(5)]],
				   device float                *dn_k_norm   [[buffer(6)]],
				   device float                *dn_w        [[buffer(7)]],
				   device float                *dn_u        [[buffer(8)]],
				   device float                *dn_g_cum    [[buffer(9)]],
				   constant DeltaNetChunkParams &p          [[buffer(10)]],
				   uint2                        tgid        [[threadgroup_position_in_grid]],
				   uint                         tid         [[thread_index_in_threadgroup]],
				   uint                         sg          [[simdgroup_index_in_threadgroup]],
				   uint                         lane        [[thread_index_in_simdgroup]])
{
	threadgroup float sh_K[DN_CHUNK_C * DN_K_STRIDE]; /* 16,896 B; reused as V staging tile */
	threadgroup float sh_A[DN_CHUNK_C * DN_CHUNK_C];  /*  4,096 B; T then A = (I + T)^{-1}  */
	threadgroup float sh_G[DN_CHUNK_C];               /*    128 B */
	threadgroup float sh_beta[DN_CHUNK_C];            /*    128 B */

	const uint vh = tgid.x;
	const uint c  = tgid.y;
	if (vh >= p.v_heads || c >= p.n_chunks)
		return;

	const uint t0 = c * DN_CHUNK_C;
	if (t0 >= p.n_tokens || p.k_dim == 0u || p.k_dim > 128u)
		return;

	const uint  L        = min(DN_CHUNK_C, p.n_tokens - t0);
	const uint  kh_rep   = (p.k_heads > 0u && p.v_heads >= p.k_heads) ? (p.v_heads / p.k_heads) : 1u;
	const uint  kh       = (p.k_heads > 0u)
		? ((p.v_head_interleaved != 0u) ? ((vh / kh_rep) % p.k_heads) : (vh % p.k_heads))
		: 0u;
	const uint  k_dim    = p.k_dim;
	const uint  v_dim    = p.v_dim;
	const ulong qk_total = ulong(p.k_heads) * ulong(k_dim);
	const float q_scale  = rsqrt(float(k_dim));
	const ulong head_tok = ulong(vh) * ulong(p.n_tokens);

	/* 1. L2-normalize Q[kh] (scaled by 1/sqrt(k_dim)) and K[kh], keeping K in sh_K. */
	for (uint i = sg; i < L; i += 4u) {
		const ulong t = ulong(t0 + i);
		device const float *qkv_t = qkv_conv + t * ulong(p.qkv_dim);
		device const float *q_in  = qkv_t + ulong(kh) * ulong(k_dim);
		device const float *k_in  = qkv_t + qk_total + ulong(kh) * ulong(k_dim);

		float qv[4];
		float kv[4];
		float q_ss = 0.0f;
		float k_ss = 0.0f;
		#pragma unroll
		for (uint u = 0u; u < 4u; u++) {
			const uint d = lane + u * 32u;
			if (d < k_dim) {
				const float qx = q_in[d];
				const float kx = k_in[d];
				qv[u] = qx;
				kv[u] = kx;
				q_ss = fma(qx, qx, q_ss);
				k_ss = fma(kx, kx, k_ss);
			}
		}
		q_ss = simd_sum(q_ss);
		k_ss = simd_sum(k_ss);
		const float q_inv = q_scale * rsqrt(q_ss + 1e-6f);
		const float k_inv = rsqrt(k_ss + 1e-6f);

		const ulong out_off = (head_tok + t) * ulong(k_dim);
		device float *q_out = dn_q_norm + out_off;
		device float *k_out = dn_k_norm + out_off;
		const uint sh_row   = i * DN_K_STRIDE;
		#pragma unroll
		for (uint u = 0u; u < 4u; u++) {
			const uint d = lane + u * 32u;
			if (d < k_dim) {
				const float qn = qv[u] * q_inv;
				const float kn = kv[u] * k_inv;
				q_out[d] = qn;
				k_out[d] = kn;
				sh_K[sh_row + d] = kn;
			}
		}
	}

	/* 2. Per-token log-decay g_t, cumulative G_t, and beta_t = sigmoid(b_t). */
	if (sg == 0u) {
		float g_val    = 0.0f;
		float beta_val = 0.0f;
		if (lane < L) {
			const ulong ab_idx = ulong(t0 + lane) * ulong(p.v_heads) + ulong(vh);
			const float a_in   = a_all[ab_idx] + ssm_dt_bias[vh];
			g_val    = ssm_a[vh] * softplus_f32(a_in);
			beta_val = sigmoid_f32(b_all[ab_idx]);
		}
		const float g_cum = simd_prefix_inclusive_sum(g_val);
		if (lane < L) {
			sh_G[lane]    = g_cum;
			sh_beta[lane] = beta_val;
			dn_g_cum[head_tok + ulong(t0 + lane)] = g_cum;
		} else {
			sh_G[lane]    = 0.0f;
			sh_beta[lane] = 0.0f;
		}
	}

	/* Initialize sh_A to I on [0..L-1] and 0 elsewhere. */
	for (uint idx = tid; idx < DN_CHUNK_C * DN_CHUNK_C; idx += 128u) {
		const uint r = idx >> 5;
		const uint col = idx & 31u;
		sh_A[idx] = (r == col && r < L) ? 1.0f : 0.0f;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 3. Strictly lower-triangular T[i, j] = beta[i] * exp(G[i] - G[j]) * dot(K[i], K[j]).
	 *    Fold the 496 pairs (j < i < 32) onto a 16 x 32 grid for balanced lane utilization. */
	const uint k_dim4 = k_dim & ~3u;
	#pragma unroll
	for (uint iter = 0u; iter < 4u; iter++) {
		const uint rr = sg + iter * 4u;
		if (lane != rr) {
			const uint i = (lane < rr) ? rr : (31u - rr);
			const uint j = (lane < rr) ? lane : (31u - lane);
			if (i < L) {
				const uint row_i = i * DN_K_STRIDE;
				const uint row_j = j * DN_K_STRIDE;
				float kd = 0.0f;
				uint d = 0u;
				for (; d < k_dim4; d += 4u) {
					kd = fma(sh_K[row_i + d + 0u], sh_K[row_j + d + 0u], kd);
					kd = fma(sh_K[row_i + d + 1u], sh_K[row_j + d + 1u], kd);
					kd = fma(sh_K[row_i + d + 2u], sh_K[row_j + d + 2u], kd);
					kd = fma(sh_K[row_i + d + 3u], sh_K[row_j + d + 3u], kd);
				}
				for (; d < k_dim; d++) {
					kd = fma(sh_K[row_i + d], sh_K[row_j + d], kd);
				}
				sh_A[i * DN_CHUNK_C + j] = sh_beta[i] * exp(sh_G[i] - sh_G[j]) * kd;
			}
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 4. Exact unit lower-triangular inverse A = (I + T)^{-1} in-place via
	 *    row-by-row parallel forward substitution (row i read before overwrite). */
	if (sg == 0u) {
		for (uint i = 1u; i < L; i++) {
			const float t_row_lane = (lane < i) ? sh_A[i * DN_CHUNK_C + lane] : 0.0f;
			float s = 0.0f;
			for (uint m = 0u; m < i; m++) {
				const float t_im = simd_shuffle(t_row_lane, m);
				if (lane <= m) {
					s = fma(t_im, sh_A[m * DN_CHUNK_C + lane], s);
				}
			}
			if (lane < i) {
				sh_A[i * DN_CHUNK_C + lane] = -s;
			}
			simdgroup_barrier(mem_flags::mem_threadgroup);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 5a. Compute W = A * diag(beta * exp(G)) * K and write dn_w. */
	for (uint j = sg; j < L; j += 4u) {
		const float scale_w = sh_beta[j] * exp(sh_G[j]);
		const uint  row_j   = j * DN_K_STRIDE;
		for (uint d = lane; d < k_dim; d += 32u) {
			sh_K[row_j + d] *= scale_w;
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint d0 = lane;
	const uint d1 = lane + 32u;
	const uint d2 = lane + 64u;
	const uint d3 = lane + 96u;
	const bool hk0 = (d0 < k_dim);
	const bool hk1 = (d1 < k_dim);
	const bool hk2 = (d2 < k_dim);
	const bool hk3 = (d3 < k_dim);

	for (uint i = sg; i < L; i += 4u) {
		float acc0 = 0.0f;
		float acc1 = 0.0f;
		float acc2 = 0.0f;
		float acc3 = 0.0f;
		const uint a_row = i * DN_CHUNK_C;
		for (uint j = 0u; j <= i; j++) {
			const float a_ij  = sh_A[a_row + j];
			const uint  k_row = j * DN_K_STRIDE;
			if (hk0) acc0 = fma(a_ij, sh_K[k_row + d0], acc0);
			if (hk1) acc1 = fma(a_ij, sh_K[k_row + d1], acc1);
			if (hk2) acc2 = fma(a_ij, sh_K[k_row + d2], acc2);
			if (hk3) acc3 = fma(a_ij, sh_K[k_row + d3], acc3);
		}
		const ulong w_off = (head_tok + ulong(t0 + i)) * ulong(k_dim);
		if (hk0) dn_w[w_off + ulong(d0)] = acc0;
		if (hk1) dn_w[w_off + ulong(d1)] = acc1;
		if (hk2) dn_w[w_off + ulong(d2)] = acc2;
		if (hk3) dn_w[w_off + ulong(d3)] = acc3;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	/* 5b. Compute U = A * diag(beta) * V, staging V in 128-column tiles inside sh_K. */
	const ulong v_head_off = 2ul * qk_total + ulong(vh) * ulong(v_dim);
	for (uint v_base = 0u; v_base < v_dim; v_base += 128u) {
		const uint v_tile = min(128u, v_dim - v_base);
		for (uint j = sg; j < L; j += 4u) {
			const float b_j = sh_beta[j];
			device const float *v_in = qkv_conv + ulong(t0 + j) * ulong(p.qkv_dim) +
						   v_head_off + ulong(v_base);
			const uint v_row = j * DN_K_STRIDE;
			for (uint cv = lane; cv < v_tile; cv += 32u) {
				sh_K[v_row + cv] = b_j * v_in[cv];
			}
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		const bool hv0 = (d0 < v_tile);
		const bool hv1 = (d1 < v_tile);
		const bool hv2 = (d2 < v_tile);
		const bool hv3 = (d3 < v_tile);

		for (uint i = sg; i < L; i += 4u) {
			float acc0 = 0.0f;
			float acc1 = 0.0f;
			float acc2 = 0.0f;
			float acc3 = 0.0f;
			const uint a_row = i * DN_CHUNK_C;
			for (uint j = 0u; j <= i; j++) {
				const float a_ij  = sh_A[a_row + j];
				const uint  v_row = j * DN_K_STRIDE;
				if (hv0) acc0 = fma(a_ij, sh_K[v_row + d0], acc0);
				if (hv1) acc1 = fma(a_ij, sh_K[v_row + d1], acc1);
				if (hv2) acc2 = fma(a_ij, sh_K[v_row + d2], acc2);
				if (hv3) acc3 = fma(a_ij, sh_K[v_row + d3], acc3);
			}
			const ulong u_off = (head_tok + ulong(t0 + i)) * ulong(v_dim) + ulong(v_base);
			if (hv0) dn_u[u_off + ulong(d0)] = acc0;
			if (hv1) dn_u[u_off + ulong(d1)] = acc1;
			if (hv2) dn_u[u_off + ulong(d2)] = acc2;
			if (hv3) dn_u[u_off + ulong(d3)] = acc3;
		}
		if (v_base + 128u < v_dim)
			threadgroup_barrier(mem_flags::mem_threadgroup);
	}
}

/* -------------------------------------------------------------------------- */
/* 2. deltanet_chunk_state_out_k64 / deltanet_chunk_state_out_k128            */
/*    Grid: (v_heads, v_dim / 32, 1), Threads: 128 (4 simdgroups, 2 x 2)      */
/*    Static threadgroup memory:                                              */
/*      K_DIM = 128: 16384 + 4096 + 4608 + 2304 + 128 = 27,520 B (26.9 KiB)   */
/*      K_DIM =  64:  8192 + 4096 + 4608 + 2304 + 128 = 19,328 B (18.9 KiB)   */
/* -------------------------------------------------------------------------- */

template <uint K_DIM>
inline void deltanet_chunk_state_out_impl(device const float          *dn_q_norm,
					  device const float          *dn_k_norm,
					  device const float          *dn_w,
					  device const float          *dn_u,
					  device const float          *dn_g_cum,
					  device uchar                *delta_s,
					  device float                *dn_y_raw,
					  constant DeltaNetChunkParams &p,
					  threadgroup float           *sh_S,
					  threadgroup float           *sh_Vnew,
					  threadgroup DnChunkStage    &stage,
					  threadgroup half            *sh_M,
					  threadgroup float           *sh_G,
					  uint2                        tgid,
					  uint                         tid,
					  uint                         sg)
{
	const uint vh = tgid.x;
	const uint v0 = tgid.y * DN_TILE_V;
	if (vh >= p.v_heads || v0 >= p.v_dim || p.n_tokens == 0u || p.n_chunks == 0u)
		return;

	const uint  sg_m    = sg >> 1;
	const uint  sg_n    = sg & 1u;
	const uint  col32   = tid & 31u;
	const uint  row4    = tid >> 5;
	const bool  v_ok    = (v0 + col32 < p.v_dim);
	const ulong v_dim_u = ulong(p.v_dim);
	const ulong head_tok_base = ulong(vh) * ulong(p.n_tokens);
	const ulong s_head_elem = ulong(vh) * ulong(K_DIM) * v_dim_u + ulong(v0);

	/* Load recurrent state slice S[K_DIM x 32] ONCE before chunk loop. */
	#pragma unroll
	for (uint r = row4; r < K_DIM; r += 4u) {
		sh_S[r * DN_TILE_V + col32] = v_ok
			? state_load_f32(delta_s, s_head_elem + ulong(r) * v_dim_u + ulong(col32), p.state_is_bf16)
			: 0.0f;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	for (uint c = 0u; c < p.n_chunks; c++) {
		const uint t0 = c * DN_CHUNK_C;
		if (t0 >= p.n_tokens)
			break;

		const uint  L        = min(DN_CHUNK_C, p.n_tokens - t0);
		const ulong tok_base = head_tok_base + ulong(t0);

		if (tid < DN_CHUNK_C) {
			sh_G[tid] = (tid < L) ? dn_g_cum[tok_base + ulong(tid)] : 0.0f;
		}

		/* Step 1: V_new[32 x 32] = U - W @ sh_S (zero rows >= L). */
		simdgroup_float8x8 acc[2][2];
		dn_zero_acc32(acc);
		#pragma unroll
		for (uint k0 = 0u; k0 < K_DIM; k0 += 32u) {
			#pragma unroll
			for (uint i = 0u; i < 8u; i++) {
				const uint r = row4 + i * 4u;
				float wv = 0.0f;
				if (r < L) {
					wv = dn_w[(tok_base + ulong(r)) * ulong(K_DIM) + ulong(k0 + col32)];
				}
				stage.ab.a[r * DN_MMA_LD + col32] = half(wv);
				stage.ab.b[r * DN_MMA_LD + col32] = half(sh_S[(k0 + r) * DN_TILE_V + col32]);
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			dn_mma_kstep_nn(stage.ab.a, stage.ab.b, acc, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
		dn_store_tile32(sh_Vnew, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		#pragma unroll
		for (uint i = 0u; i < 8u; i++) {
			const uint r = row4 + i * 4u;
			float vn = 0.0f;
			if (r < L && v_ok) {
				const float uv = dn_u[(tok_base + ulong(r)) * v_dim_u + ulong(v0 + col32)];
				vn = uv - sh_Vnew[r * DN_TILE_V + col32];
			}
			sh_Vnew[r * DN_TILE_V + col32] = vn;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* Step 2: Causal sh_M[i, j] = (j <= i && i < L) ? half((Q[i].K[j]) * exp(G[i] - G[j])) : 0. */
		dn_zero_acc32(acc);
		#pragma unroll
		for (uint k0 = 0u; k0 < K_DIM; k0 += 32u) {
			#pragma unroll
			for (uint i = 0u; i < 8u; i++) {
				const uint r = row4 + i * 4u;
				float qv = 0.0f;
				float kv = 0.0f;
				if (r < L) {
					const ulong qk_off = (tok_base + ulong(r)) * ulong(K_DIM) + ulong(k0 + col32);
					qv = dn_q_norm[qk_off];
					kv = dn_k_norm[qk_off];
				}
				stage.ab.a[r * DN_MMA_LD + col32] = half(qv);
				stage.ab.b[r * DN_MMA_LD + col32] = half(kv);
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			dn_mma_kstep_nt(stage.ab.a, stage.ab.b, acc, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
		dn_store_tile32(stage.tmp, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		#pragma unroll
		for (uint i = 0u; i < 8u; i++) {
			const uint r = row4 + i * 4u;
			half mv = half(0.0f);
			if (r < L && col32 <= r) {
				mv = half(stage.tmp[r * DN_TILE_V + col32] * exp(sh_G[r] - sh_G[col32]));
			}
			sh_M[r * DN_MMA_LD + col32] = mv;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* Step 3: Y_raw[32 x 32] = diag(exp(G)) * (Q @ sh_S) + sh_M @ sh_Vnew. */
		dn_zero_acc32(acc);
		#pragma unroll
		for (uint k0 = 0u; k0 < K_DIM; k0 += 32u) {
			#pragma unroll
			for (uint i = 0u; i < 8u; i++) {
				const uint r = row4 + i * 4u;
				float qv = 0.0f;
				if (r < L) {
					qv = dn_q_norm[(tok_base + ulong(r)) * ulong(K_DIM) + ulong(k0 + col32)];
				}
				stage.ab.a[r * DN_MMA_LD + col32] = half(qv);
				stage.ab.b[r * DN_MMA_LD + col32] = half(sh_S[(k0 + r) * DN_TILE_V + col32]);
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			dn_mma_kstep_nn(stage.ab.a, stage.ab.b, acc, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
		dn_store_tile32(stage.tmp, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		#pragma unroll
		for (uint i = 0u; i < 8u; i++) {
			const uint r = row4 + i * 4u;
			stage.tmp[r * DN_TILE_V + col32] =
				(r < L) ? (stage.tmp[r * DN_TILE_V + col32] * exp(sh_G[r])) : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		dn_load_tile32(acc, stage.tmp, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		#pragma unroll
		for (uint i = 0u; i < 8u; i++) {
			const uint r = row4 + i * 4u;
			stage.ab.b[r * DN_MMA_LD + col32] = half(sh_Vnew[r * DN_TILE_V + col32]);
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		dn_mma_kstep_nn(sh_M, stage.ab.b, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		dn_store_tile32(stage.tmp, acc, sg_m, sg_n);
		threadgroup_barrier(mem_flags::mem_threadgroup);

		if (v_ok) {
			#pragma unroll
			for (uint i = 0u; i < 8u; i++) {
				const uint r = row4 + i * 4u;
				if (r < L) {
					dn_y_raw[(tok_base + ulong(r)) * v_dim_u + ulong(v0 + col32)] =
						stage.tmp[r * DN_TILE_V + col32];
				}
			}
		}

		/* Read g_last across all threads before overwriting sh_G in Step 4. */
		const float g_last = sh_G[L - 1u];
		threadgroup_barrier(mem_flags::mem_threadgroup);

		/* Step 4: sh_S = exp(G[L-1]) * sh_S + (diag(exp(G[L-1] - G)) * K)^T @ sh_Vnew. */
		const float e_last = exp(g_last);
		#pragma unroll
		for (uint r = row4; r < K_DIM; r += 4u) {
			sh_S[r * DN_TILE_V + col32] *= e_last;
		}
		#pragma unroll
		for (uint i = 0u; i < 8u; i++) {
			const uint r = row4 + i * 4u;
			stage.ab.b[r * DN_MMA_LD + col32] = half(sh_Vnew[r * DN_TILE_V + col32]);
		}
		if (tid < DN_CHUNK_C) {
			sh_G[tid] = (tid < L) ? exp(g_last - sh_G[tid]) : 0.0f;
		}
		threadgroup_barrier(mem_flags::mem_threadgroup);

		#pragma unroll
		for (uint k0 = 0u; k0 < K_DIM; k0 += 32u) {
			#pragma unroll
			for (uint i = 0u; i < 8u; i++) {
				const uint r = row4 + i * 4u;
				float kd = 0.0f;
				if (r < L) {
					kd = sh_G[r] *
					     dn_k_norm[(tok_base + ulong(r)) * ulong(K_DIM) + ulong(k0 + col32)];
				}
				stage.ab.a[r * DN_MMA_LD + col32] = half(kd);
			}
			threadgroup_barrier(mem_flags::mem_threadgroup);
			dn_load_tile32(acc, sh_S + k0 * DN_TILE_V, sg_m, sg_n);
			dn_mma_kstep_tn(stage.ab.a, stage.ab.b, acc, sg_m, sg_n);
			dn_store_tile32(sh_S + k0 * DN_TILE_V, acc, sg_m, sg_n);
			threadgroup_barrier(mem_flags::mem_threadgroup);
		}
	}

	/* Store final recurrent state slice back to delta_s ONCE. */
	if (v_ok) {
		#pragma unroll
		for (uint r = row4; r < K_DIM; r += 4u) {
			state_store_f32(delta_s, s_head_elem + ulong(r) * v_dim_u + ulong(col32),
					sh_S[r * DN_TILE_V + col32], p.state_is_bf16);
		}
	}
}

kernel void deltanet_chunk_state_out_k64(device const float          *dn_q_norm [[buffer(0)]],
					 device const float          *dn_k_norm [[buffer(1)]],
					 device const float          *dn_w      [[buffer(2)]],
					 device const float          *dn_u      [[buffer(3)]],
					 device const float          *dn_g_cum  [[buffer(4)]],
					 device uchar                *delta_s   [[buffer(5)]],
					 device float                *dn_y_raw  [[buffer(6)]],
					 constant DeltaNetChunkParams &p        [[buffer(7)]],
					 uint2                        tgid      [[threadgroup_position_in_grid]],
					 uint                         tid       [[thread_index_in_threadgroup]],
					 uint                         sg        [[simdgroup_index_in_threadgroup]])
{
	threadgroup float        sh_S[64u * DN_TILE_V];
	threadgroup float        sh_Vnew[DN_CHUNK_C * DN_TILE_V];
	threadgroup DnChunkStage stage;
	threadgroup half         sh_M[DN_CHUNK_C * DN_MMA_LD];
	threadgroup float        sh_G[DN_CHUNK_C];

	deltanet_chunk_state_out_impl<64u>(dn_q_norm, dn_k_norm, dn_w, dn_u, dn_g_cum,
					   delta_s, dn_y_raw, p,
					   sh_S, sh_Vnew, stage, sh_M, sh_G,
					   tgid, tid, sg);
}

kernel void deltanet_chunk_state_out_k128(device const float          *dn_q_norm [[buffer(0)]],
					  device const float          *dn_k_norm [[buffer(1)]],
					  device const float          *dn_w      [[buffer(2)]],
					  device const float          *dn_u      [[buffer(3)]],
					  device const float          *dn_g_cum  [[buffer(4)]],
					  device uchar                *delta_s   [[buffer(5)]],
					  device float                *dn_y_raw  [[buffer(6)]],
					  constant DeltaNetChunkParams &p        [[buffer(7)]],
					  uint2                        tgid      [[threadgroup_position_in_grid]],
					  uint                         tid       [[thread_index_in_threadgroup]],
					  uint                         sg        [[simdgroup_index_in_threadgroup]])
{
	threadgroup float        sh_S[128u * DN_TILE_V];
	threadgroup float        sh_Vnew[DN_CHUNK_C * DN_TILE_V];
	threadgroup DnChunkStage stage;
	threadgroup half         sh_M[DN_CHUNK_C * DN_MMA_LD];
	threadgroup float        sh_G[DN_CHUNK_C];

	deltanet_chunk_state_out_impl<128u>(dn_q_norm, dn_k_norm, dn_w, dn_u, dn_g_cum,
					    delta_s, dn_y_raw, p,
					    sh_S, sh_Vnew, stage, sh_M, sh_G,
					    tgid, tid, sg);
}

/* -------------------------------------------------------------------------- */
/* 3. deltanet_rms_norm_gate                                                  */
/*    Grid: (v_heads, n_tokens, 1), Threads: 128 (or <= 256)                  */
/*    Static threadgroup memory: 32 B                                         */
/* -------------------------------------------------------------------------- */

kernel void deltanet_rms_norm_gate(device const float          *dn_y_raw   [[buffer(0)]],
				   device const float          *z_all      [[buffer(1)]],
				   device const float          *ssm_norm_w [[buffer(2)]],
				   device float                *y_out      [[buffer(3)]],
				   constant DeltaNetChunkParams &p         [[buffer(4)]],
				   uint2                        tgid       [[threadgroup_position_in_grid]],
				   uint                         tid        [[thread_index_in_threadgroup]],
				   uint2                        tg_dims    [[threads_per_threadgroup]],
				   uint                         sg         [[simdgroup_index_in_threadgroup]],
				   uint                         lane       [[thread_index_in_simdgroup]],
				   uint                         n_sg       [[simdgroups_per_threadgroup]])
{
	threadgroup float tg_red[8u];

	const uint tg_size = tg_dims.x * tg_dims.y;
	const uint vh = tgid.x;
	const uint t  = tgid.y;
	if (vh >= p.v_heads || t >= p.n_tokens || p.v_dim == 0u)
		return;

	const ulong y_raw_base = (ulong(vh) * ulong(p.n_tokens) + ulong(t)) * ulong(p.v_dim);
	const ulong out_base   = ulong(t) * ulong(p.inner_dim) + ulong(vh) * ulong(p.v_dim);

	float ss = 0.0f;
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		const float yv = dn_y_raw[y_raw_base + ulong(j)];
		ss = fma(yv, yv, ss);
	}
	ss = simd_sum(ss);
	if (lane == 0u) {
		tg_red[sg] = ss;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	if (sg == 0u) {
		float v = (lane < n_sg) ? tg_red[lane] : 0.0f;
		v = simd_sum(v);
		if (lane == 0u) {
			tg_red[0] = rsqrt(v / float(p.v_dim) + p.rms_eps);
		}
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const float inv = tg_red[0];
	for (uint j = tid; j < p.v_dim; j += tg_size) {
		const float yv    = dn_y_raw[y_raw_base + ulong(j)];
		const float zv    = z_all[out_base + ulong(j)];
		const float g_val = (p.gate_sigmoid != 0u) ? sigmoid_f32(zv) : silu_f32(zv);
		y_out[out_base + ulong(j)] = yv * inv * ssm_norm_w[j] * g_val;
	}
}

#endif /* CINDER_METAL_DELTANET_CHUNK_METAL */
