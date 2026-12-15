/*
 * Cinder Stage 1B: engine/prefill_kernels.h
 *
 * Zero-GPU-dependency contract header shared by the scheduler (scratch budgeting),
 * the Metal / HIP backends (dispatch eligibility) and the unit / kernel-gate tests:
 *   - Tiled Paged FlashAttention prefill eligibility
 *   - 2-stage on-chip-state Chunked WY Gated DeltaNet prefill eligibility + scratch sizing
 *   - deltanet_chunk_wy_ref_cpu(): FP32 CPU reference of the exact Chunked WY algorithm
 *
 * See .superpowers/specs/2026-12-02-stage1b-flash-attn-chunked-deltanet-design.md (Sections 2, 4.1).
 */
#ifndef CINDER_ENGINE_PREFILL_KERNELS_H
#define CINDER_ENGINE_PREFILL_KERNELS_H

#include "kv_block_pool.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cinder {

inline constexpr uint32_t kFlashAttnMinTokens     = 16u;
inline constexpr uint32_t kFlashAttnBlockN        = 16u; /* == kKvBlockSize */
inline constexpr uint32_t kDeltaNetChunkSize      = 32u;
inline constexpr uint32_t kDeltaNetChunkMinTokens = 32u;
inline constexpr uint32_t kDeltaNetTileV          = 32u;

static_assert(kFlashAttnBlockN == kKvBlockSize,
	      "FlashAttention K/V tile must equal the paged KV block size");

/* Tiled paged FlashAttention applies to single-sequence prefill of >= 16 tokens. */
inline bool flash_attn_prefill_eligible(uint32_t n_tokens, uint32_t head_dim, bool is_batched)
{
	return !is_batched && n_tokens >= kFlashAttnMinTokens &&
	       (head_dim == 64u || head_dim == 128u || head_dim == 256u);
}

inline constexpr uint32_t kFlashSplitKMinBlocksPerSplit = 16u; /* 256 KV tokens per split */
inline constexpr uint64_t kMaxFlashSplitKBytes = 32ull * 1024ull * 1024ull;
inline constexpr uint64_t kFlashMppBr64MinThreadgroups = 64ull;

/*
 * True when single-pass Metal 4 MPP FlashAttention should promote from Br = 32 to Br = 64:
 * supported on head_dim in {64, 128} once the Br = 64 grid produces enough threadgroups to
 * keep Apple10 GPU cores busy while halving K/V global memory traffic.
 */
inline bool flash_attn_mpp_use_br64(uint32_t head_dim, uint32_t n_heads, uint32_t n_items)
{
	if ((head_dim != 64u && head_dim != 128u) || n_heads == 0u || n_items < 64u)
		return false;
	const uint64_t q_tiles = (static_cast<uint64_t>(n_items) + 63ull) / 64ull;
	uint64_t wg = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_heads), q_tiles, &wg))
		return true;
	return wg >= kFlashMppBr64MinThreadgroups;
}

/*
 * Maximum Split-K splits whose partial O ([n_items, n_heads, n_splits, head_dim] FP32) and
 * (m, l) ([n_items, n_heads, n_splits] float2) buffers fit within `cap_bytes`.
 */
inline uint32_t flash_splitk_max_splits_for_bytes(uint64_t cap_bytes, uint32_t n_items,
                                                  uint32_t n_heads, uint32_t head_dim,
                                                  uint32_t max_split_k = 32u)
{
	if (cap_bytes == 0u || n_items == 0u || n_heads == 0u || head_dim == 0u ||
	    max_split_k == 0u)
		return 0u;
	const uint64_t per_head_bytes =
		static_cast<uint64_t>(head_dim) * sizeof(float) + 2ull * sizeof(float);
	uint64_t ih = 0u;
	uint64_t per_split_bytes = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_items), static_cast<uint64_t>(n_heads),
	                           &ih) ||
	    __builtin_mul_overflow(ih, per_head_bytes, &per_split_bytes) || per_split_bytes == 0u)
		return 0u;
	const uint64_t fits = cap_bytes / per_split_bytes;
	return static_cast<uint32_t>(std::min<uint64_t>(fits, static_cast<uint64_t>(max_split_k)));
}

/*
 * Occupancy-aware Split-K selector for tiled FlashAttention prefill.
 * Returns n_splits in [2, min(max_splits_by_buf, max_split_k)] when the single-pass
 * (n_heads * ceil(n_items / tile_br)) grid under-occupies `target_wg` and the active KV
 * span covers at least two kFlashSplitKMinBlocksPerSplit chunks; otherwise returns 1.
 */
inline uint32_t choose_flash_split_k(uint32_t eff_kv_tokens, uint32_t n_heads, uint32_t n_items,
                                     uint32_t tile_br, uint32_t target_wg,
                                     uint32_t max_splits_by_buf, uint32_t max_split_k = 32u)
{
	if (n_heads == 0u || n_items == 0u || tile_br == 0u || target_wg == 0u ||
	    max_splits_by_buf < 2u || max_split_k < 2u)
		return 1u;
	const uint64_t q_tiles =
		(static_cast<uint64_t>(n_items) + static_cast<uint64_t>(tile_br) - 1ull) /
		static_cast<uint64_t>(tile_br);
	uint64_t base_wg = 0u;
	if (__builtin_mul_overflow(static_cast<uint64_t>(n_heads), q_tiles, &base_wg) ||
	    base_wg >= static_cast<uint64_t>(target_wg))
		return 1u;
	const uint64_t active_blks = (static_cast<uint64_t>(eff_kv_tokens) +
	                              static_cast<uint64_t>(kFlashAttnBlockN) - 1ull) /
	                             static_cast<uint64_t>(kFlashAttnBlockN);
	const uint64_t by_seq = active_blks / static_cast<uint64_t>(kFlashSplitKMinBlocksPerSplit);
	if (by_seq < 2ull)
		return 1u;
	const uint64_t want = (static_cast<uint64_t>(target_wg) + base_wg - 1ull) / base_wg;
	const uint64_t raw = std::min({want, by_seq, static_cast<uint64_t>(max_splits_by_buf),
	                               static_cast<uint64_t>(max_split_k)});
	return (raw >= 2ull) ? static_cast<uint32_t>(raw) : 1u;
}

/* Dimension check shared by prefill eligibility, scratch budgeting, and backend allocation. */
inline bool deltanet_chunk_dims_eligible(uint32_t k_dim, uint32_t v_dim)
{
	return (k_dim == 64u || k_dim == 128u) &&
	       v_dim > 0u && (v_dim % kDeltaNetTileV) == 0u && v_dim <= 256u;
}

/* Chunked WY DeltaNet applies to single-sequence prefill of >= 32 tokens without per-token
 * recurrent-state history (MTP / speculative snapshots need the step-by-step path). */
inline bool deltanet_chunk_prefill_eligible(uint32_t n_tokens, uint32_t k_dim, uint32_t v_dim,
					    bool is_batched, bool record_history)
{
	return !is_batched && !record_history && n_tokens >= kDeltaNetChunkMinTokens &&
	       deltanet_chunk_dims_eligible(k_dim, v_dim);
}

/* Total device scratch bytes across the 6 shared Chunked DeltaNet buffers:
 *   dn_q_norm [cap,vh,K] + dn_k_norm [cap,vh,K] + dn_w [cap,vh,K]
 *   + dn_u [cap,vh,V] + dn_y_raw [cap,vh,V] + dn_g_cum [cap,vh]  (FP32). */
inline uint64_t deltanet_chunk_scratch_bytes(uint32_t max_tokens, uint32_t v_heads,
					     uint32_t k_dim, uint32_t v_dim)
{
	return static_cast<uint64_t>(max_tokens) * static_cast<uint64_t>(v_heads) *
	       (3ull * k_dim + 2ull * v_dim + 1ull) * sizeof(float);
}

/*
 * FP32 CPU reference of the exact Chunked WY Gated DeltaNet prefill (C = kDeltaNetChunkSize,
 * partial tail chunk L <= C). Matches the step-by-step recurrence in backend_cpu.cpp:
 *   g_t = ssm_a[vh] * softplus(a_t + dt_bias[vh]) (softplus(x) = x for x > 20), beta_t = sigmoid(b_t),
 *   kh = vh % k_heads (tiled) or (vh / (v_heads / k_heads)) % k_heads (interleaved),
 *   Q scaled by 1/sqrt(k_dim) and L2-normalized with eps 1e-6, K L2-normalized.
 *
 * Layouts (row-major):
 *   qkv_conv [n_tokens, qkv_dim]  post-conv/SiLU, [Q: k_heads*k_dim | K: k_heads*k_dim | V: v_heads*v_dim]
 *   z_all    [n_tokens, v_heads*v_dim]; a_all, b_all [n_tokens, v_heads]
 *   delta_s  [v_heads, k_dim, v_dim] recurrent state, read as S_0 and overwritten with S_end
 *   y_out    [n_tokens, v_heads*v_dim] (per-head RMSNorm + SiLU/sigmoid gate applied)
 */
inline void deltanet_chunk_wy_ref_cpu(const float *qkv_conv, const float *z_all,
				      const float *a_all, const float *b_all,
				      const float *ssm_dt_bias, const float *ssm_a,
				      const float *ssm_norm_w, float *delta_s, float *y_out,
				      uint32_t n_tokens, uint32_t k_heads, uint32_t v_heads,
				      uint32_t k_dim, uint32_t v_dim, uint32_t qkv_dim,
				      float rms_eps, bool gate_sigmoid,
				      bool v_head_interleaved = false)
{
	constexpr uint32_t C = kDeltaNetChunkSize;
	if (n_tokens == 0u || v_heads == 0u || k_heads == 0u)
		return;

	const size_t   qk_total  = static_cast<size_t>(k_heads) * k_dim;
	const size_t   inner_dim = static_cast<size_t>(v_heads) * v_dim;
	const float    q_scale   = 1.0f / std::sqrt(static_cast<float>(k_dim));

	/* L2-normalized Q (scaled) and K, [n_tokens, k_heads, k_dim]. */
	std::vector<float> qn(static_cast<size_t>(n_tokens) * qk_total);
	std::vector<float> kn(static_cast<size_t>(n_tokens) * qk_total);
	for (uint32_t t = 0; t < n_tokens; t++) {
		const float *row = qkv_conv + static_cast<size_t>(t) * qkv_dim;
		for (uint32_t kh = 0; kh < k_heads; kh++) {
			const float *qs = row + static_cast<size_t>(kh) * k_dim;
			const float *ks = row + qk_total + static_cast<size_t>(kh) * k_dim;
			float *qd = qn.data() + static_cast<size_t>(t) * qk_total + static_cast<size_t>(kh) * k_dim;
			float *kd = kn.data() + static_cast<size_t>(t) * qk_total + static_cast<size_t>(kh) * k_dim;
			float q_ss = 0.0f;
			float k_ss = 0.0f;
			for (uint32_t i = 0; i < k_dim; i++) {
				q_ss += qs[i] * qs[i];
				k_ss += ks[i] * ks[i];
			}
			const float q_inv = q_scale / std::sqrt(q_ss + 1e-6f);
			const float k_inv = 1.0f / std::sqrt(k_ss + 1e-6f);
			for (uint32_t i = 0; i < k_dim; i++) {
				qd[i] = qs[i] * q_inv;
				kd[i] = ks[i] * k_inv;
			}
		}
	}

	std::vector<float> g(C), G(C), beta(C);
	std::vector<float> kk(static_cast<size_t>(C) * C);   /* T, then A (unit lower-triangular) */
	std::vector<float> A(static_cast<size_t>(C) * C);
	std::vector<float> qk(static_cast<size_t>(C) * C);   /* Q K^T */
	std::vector<float> W(static_cast<size_t>(C) * k_dim);
	std::vector<float> U(static_cast<size_t>(C) * v_dim);
	std::vector<float> Vn(static_cast<size_t>(C) * v_dim);
	std::vector<float> Yr(static_cast<size_t>(v_dim));

	for (uint32_t vh = 0; vh < v_heads; vh++) {
		const uint32_t kh_rep = (v_heads >= k_heads) ? (v_heads / k_heads) : 1u;
		const uint32_t kh     = v_head_interleaved ? ((vh / kh_rep) % k_heads) : (vh % k_heads);
		float *S = delta_s + static_cast<size_t>(vh) * k_dim * v_dim;

		for (uint32_t c0 = 0; c0 < n_tokens; c0 += C) {
			const uint32_t L = std::min(C, n_tokens - c0);

			/* Per-token log-decay g, cumulative G (<= 0), beta. */
			float run = 0.0f;
			for (uint32_t i = 0; i < L; i++) {
				const uint32_t t = c0 + i;
				const float a_in = a_all[static_cast<size_t>(t) * v_heads + vh] + ssm_dt_bias[vh];
				const float sp   = (a_in > 20.0f) ? a_in : std::log1p(std::exp(a_in));
				g[i]    = ssm_a[vh] * sp;
				run    += g[i];
				G[i]    = run;
				const float bz = b_all[static_cast<size_t>(t) * v_heads + vh];
				beta[i] = 1.0f / (1.0f + std::exp(-bz));
			}

			auto Kp = [&](uint32_t i) {
				return kn.data() + static_cast<size_t>(c0 + i) * qk_total + static_cast<size_t>(kh) * k_dim;
			};
			auto Qp = [&](uint32_t i) {
				return qn.data() + static_cast<size_t>(c0 + i) * qk_total + static_cast<size_t>(kh) * k_dim;
			};
			auto Vp = [&](uint32_t i) {
				return qkv_conv + static_cast<size_t>(c0 + i) * qkv_dim + 2u * qk_total +
				       static_cast<size_t>(vh) * v_dim;
			};

			/* Strictly lower-triangular T_ij = beta_i exp(G_i - G_j) (k_i . k_j); Q K^T (lower incl. diag). */
			for (uint32_t i = 0; i < L; i++) {
				for (uint32_t j = 0; j <= i; j++) {
					float kd = 0.0f;
					float qd = 0.0f;
					const float *ki = Kp(i), *kj = Kp(j), *qi = Qp(i);
					for (uint32_t m = 0; m < k_dim; m++) {
						kd += ki[m] * kj[m];
						qd += qi[m] * kj[m];
					}
					kk[static_cast<size_t>(i) * C + j] =
						(j < i) ? beta[i] * std::exp(G[i] - G[j]) * kd : 0.0f;
					qk[static_cast<size_t>(i) * C + j] = qd * std::exp(G[i] - G[j]);
				}
			}

			/* A = (I + T)^-1 by forward substitution (unit lower-triangular). */
			for (uint32_t i = 0; i < L; i++) {
				for (uint32_t j = 0; j < i; j++) {
					float s = 0.0f;
					for (uint32_t m = j; m < i; m++)
						s += kk[static_cast<size_t>(i) * C + m] * A[static_cast<size_t>(m) * C + j];
					A[static_cast<size_t>(i) * C + j] = -s;
				}
				A[static_cast<size_t>(i) * C + i] = 1.0f;
			}

			/* W = A diag(beta exp(G)) K ; U = A diag(beta) V. */
			for (uint32_t i = 0; i < L; i++) {
				float *wi = W.data() + static_cast<size_t>(i) * k_dim;
				float *ui = U.data() + static_cast<size_t>(i) * v_dim;
				std::fill(wi, wi + k_dim, 0.0f);
				std::fill(ui, ui + v_dim, 0.0f);
				for (uint32_t j = 0; j <= i; j++) {
					const float a  = A[static_cast<size_t>(i) * C + j];
					const float cw = a * beta[j] * std::exp(G[j]);
					const float cu = a * beta[j];
					const float *kj = Kp(j);
					const float *vj = Vp(j);
					for (uint32_t m = 0; m < k_dim; m++)
						wi[m] += cw * kj[m];
					for (uint32_t m = 0; m < v_dim; m++)
						ui[m] += cu * vj[m];
				}
			}

			/* V_new = U - W S_0. */
			for (uint32_t i = 0; i < L; i++) {
				const float *wi = W.data() + static_cast<size_t>(i) * k_dim;
				const float *ui = U.data() + static_cast<size_t>(i) * v_dim;
				float *vn = Vn.data() + static_cast<size_t>(i) * v_dim;
				for (uint32_t j = 0; j < v_dim; j++) {
					float s = 0.0f;
					for (uint32_t m = 0; m < k_dim; m++)
						s += wi[m] * S[static_cast<size_t>(m) * v_dim + j];
					vn[j] = ui[j] - s;
				}
			}

			/* Y_raw = exp(G) (Q S_0) + (tril(Q K^T) . exp(G_i - G_j)) V_new, then gated RMSNorm. */
			for (uint32_t i = 0; i < L; i++) {
				const float *qi = Qp(i);
				const float eg = std::exp(G[i]);
				for (uint32_t j = 0; j < v_dim; j++) {
					float s = 0.0f;
					for (uint32_t m = 0; m < k_dim; m++)
						s += qi[m] * S[static_cast<size_t>(m) * v_dim + j];
					float acc = eg * s;
					for (uint32_t r = 0; r <= i; r++)
						acc += qk[static_cast<size_t>(i) * C + r] * Vn[static_cast<size_t>(r) * v_dim + j];
					Yr[j] = acc;
				}

				float ss = 0.0f;
				for (uint32_t j = 0; j < v_dim; j++)
					ss += Yr[j] * Yr[j];
				const float inv = 1.0f / std::sqrt(ss / static_cast<float>(v_dim) + rms_eps);
				const size_t t = c0 + i;
				float *yo = y_out + t * inner_dim + static_cast<size_t>(vh) * v_dim;
				const float *zh = z_all + t * inner_dim + static_cast<size_t>(vh) * v_dim;
				for (uint32_t j = 0; j < v_dim; j++) {
					const float gate = gate_sigmoid ? 1.0f / (1.0f + std::exp(-zh[j]))
									: zh[j] / (1.0f + std::exp(-zh[j]));
					yo[j] = Yr[j] * inv * ssm_norm_w[j] * gate;
				}
			}

			/* S_end = exp(G_{L-1}) S_0 + (exp(G_{L-1} - G) K)^T V_new. */
			const float e_last = std::exp(G[L - 1u]);
			for (uint32_t m = 0; m < k_dim; m++) {
				float *Sm = S + static_cast<size_t>(m) * v_dim;
				for (uint32_t j = 0; j < v_dim; j++)
					Sm[j] *= e_last;
				for (uint32_t r = 0; r < L; r++) {
					const float c = std::exp(G[L - 1u] - G[r]) * Kp(r)[m];
					const float *vn = Vn.data() + static_cast<size_t>(r) * v_dim;
					for (uint32_t j = 0; j < v_dim; j++)
						Sm[j] += c * vn[j];
				}
			}
		}
	}
}

} /* namespace cinder */

#endif /* CINDER_ENGINE_PREFILL_KERNELS_H */
