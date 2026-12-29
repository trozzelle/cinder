/*
 * Cinder: engine/quant_encode.cpp
 *
 * Shared multi-threaded CPU quantization encoders for MLX Affine (2-8 bit),
 * MLX / OCP MXFP4, HF FP8 E4M3FN (per-row & 2D block), and GGML block types
 * (Q8_0, Q4_0, MXFP4, Q4_K, Q6_K).
 */

#include "quant/quant_encode.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"
#include "quant/quant_fp4.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

namespace cinder
{
namespace
{

constexpr float kFp16MaxFinite = 65504.0f;
constexpr float kBf16MaxFinite = 0x1.fep+127f; /* largest finite BF16 (0x7F7F) */

inline void write_u32_le(uint8_t *p, uint32_t v)
{
	p[0] = static_cast<uint8_t>(v & 0xFFu);
	p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
	p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
	p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline bool sv_starts_with(std::string_view s, std::string_view pre)
{
	return s.size() >= pre.size() && s.substr(0u, pre.size()) == pre;
}

/* Nearest OCP FP4 E2M1 nibble for scaled value v (exact midpoints of {0,0.5,1,1.5,2,3,4,6}). */
inline uint8_t f32_to_fp4_e2m1_nibble(float v)
{
	const uint8_t sign = (v < 0.0f) ? 0x08u : 0x00u;
	const float a = std::fabs(v);
	uint8_t mag = 0u;
	if (a < 0.25f)
		mag = 0u;
	else if (a < 0.75f)
		mag = 1u;
	else if (a < 1.25f)
		mag = 2u;
	else if (a < 1.75f)
		mag = 3u;
	else if (a < 2.5f)
		mag = 4u;
	else if (a < 3.5f)
		mag = 5u;
	else if (a < 5.0f)
		mag = 6u;
	else
		mag = 7u;
	return static_cast<uint8_t>(sign | mag);
}

inline uint8_t compute_mxfp4_e8m0(const float *x)
{
	float amax = 0.0f;
	for (uint32_t j = 0u; j < kFp4Mxfp4GroupSize; j++) {
		const float a = std::fabs(x[j]);
		if (std::isfinite(a) && a > amax)
			amax = a;
	}
	if (amax <= 0.0f)
		return 127u; /* 2^0 = 1.0f for all-zero blocks */
	const int exp_unbiased =
		static_cast<int>(std::ceil(std::log2(static_cast<double>(amax) / 6.0)));
	/* Clamp to 252 (2^125) so max E2M1 magnitude 6 * 2^125 (~2.55e38) stays finite in FP32. */
	return static_cast<uint8_t>(std::clamp(exp_unbiased + 127, 0, 252));
}

void encode_row_q8_0(const float *src, uint32_t K, uint8_t *dst_blk)
{
	const uint32_t nb = K / 32u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * 32u;
		uint8_t *blk = dst_blk + static_cast<size_t>(b) * 34u;
		float amax = 0.0f;
		for (uint32_t i = 0u; i < 32u; i++) {
			if (!std::isfinite(x[i]))
				continue;
			const float a = std::fabs(x[i]);
			if (a > amax)
				amax = a;
		}
		const float d_clamped = std::clamp(amax / 127.0f, 0.0f, kFp16MaxFinite);
		const uint16_t d16 = f32_to_f16(d_clamped);
		const float d_eff = f16_to_f32(d16);
		const float inv = (d_eff > 0.0f && std::isfinite(d_eff)) ? (1.0f / d_eff) : 0.0f;
		write_u16_le(blk, d16);
		auto *qs = reinterpret_cast<int8_t *>(blk + 2u);
		for (uint32_t i = 0u; i < 32u; i++) {
			const float s = std::isfinite(x[i])
			                        ? std::clamp(x[i] * inv, -127.0f, 127.0f)
			                        : 0.0f;
			qs[i] = static_cast<int8_t>(std::lrintf(s));
		}
	}
}

void encode_row_q4_0(const float *src, uint32_t K, uint8_t *dst_blk)
{
	const uint32_t nb = K / 32u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * 32u;
		uint8_t *blk = dst_blk + static_cast<size_t>(b) * 18u;
		float amax = 0.0f;
		float maxv = 0.0f;
		for (uint32_t i = 0u; i < 32u; i++) {
			if (!std::isfinite(x[i]))
				continue;
			const float a = std::fabs(x[i]);
			if (a > amax) {
				amax = a;
				maxv = x[i];
			}
		}
		const float d_clamped = std::clamp(maxv / -8.0f, -kFp16MaxFinite, kFp16MaxFinite);
		const uint16_t d16 = f32_to_f16(d_clamped);
		const float d_eff = f16_to_f32(d16);
		const float inv = (d_eff != 0.0f && std::isfinite(d_eff)) ? (1.0f / d_eff) : 0.0f;
		write_u16_le(blk, d16);
		uint8_t *qs = blk + 2u;
		for (uint32_t l = 0u; l < 16u; l++) {
			const float s0 = std::isfinite(x[l])
			                         ? std::clamp(x[l] * inv + 8.5f, 0.0f, 15.0f)
			                         : 8.0f;
			const float s1 = std::isfinite(x[l + 16u])
			                         ? std::clamp(x[l + 16u] * inv + 8.5f, 0.0f, 15.0f)
			                         : 8.0f;
			const int q0 = static_cast<int>(std::floor(s0));
			const int q1 = static_cast<int>(std::floor(s1));
			qs[l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
		}
	}
}

void encode_row_mxfp4_ggml(const float *src, uint32_t K, uint8_t *dst_blk)
{
	const uint32_t nb = K / 32u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * 32u;
		uint8_t *blk = dst_blk + static_cast<size_t>(b) * 17u;
		const uint8_t e8m0 = compute_mxfp4_e8m0(x);
		blk[0] = e8m0;
		/* ggml_e8m0_to_fp32_half(e8m0) * kvalues_nvfp4[n] == e8m0_to_f32(e8m0) * E2M1(n). */
		const float scale = e8m0_to_f32(e8m0);
		const float inv = (scale > 0.0f && std::isfinite(scale)) ? (1.0f / scale) : 0.0f;
		uint8_t *qs = blk + 1u;
		for (uint32_t l = 0u; l < 16u; l++) {
			const float v0 = std::isfinite(x[l]) ? (x[l] * inv) : 0.0f;
			const float v1 = std::isfinite(x[l + 16u]) ? (x[l + 16u] * inv) : 0.0f;
			const uint8_t n0 = f32_to_fp4_e2m1_nibble(v0);
			const uint8_t n1 = f32_to_fp4_e2m1_nibble(v1);
			qs[l] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
		}
	}
}

/*
 * Fast affine sub-block quantizer for Q4_K (matching llama.cpp make_qkx2_quants
 * semantics: non-negative scale & min offset `-min_v >= 0`, refined by L2 fit
 * in double precision to avoid FP32 overflow/NaN on tiny or huge spans).
 */
void fit_q4k_subblock(const float *x, double &out_scale, double &out_min)
{
	double clean[32];
	for (int i = 0; i < 32; i++)
		clean[i] = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;

	double xmin = clean[0];
	double xmax = clean[0];
	for (int i = 1; i < 32; i++) {
		if (clean[i] < xmin)
			xmin = clean[i];
		if (clean[i] > xmax)
			xmax = clean[i];
	}
	if (xmin > 0.0)
		xmin = 0.0;
	const double span = xmax - xmin;
	if (span <= 0.0 || !std::isfinite(span)) {
		out_scale = 0.0;
		out_min = std::max(-xmin, 0.0);
		return;
	}

	const double iscale = 15.0 / span;
	if (!std::isfinite(iscale)) {
		out_scale = 0.0;
		out_min = std::max(-xmin, 0.0);
		return;
	}
	double scale = span / 15.0;
	double min_val = xmin; /* <= 0 */

	double best_mad = 0.0;
	double sum_x = 0.0;
	for (int i = 0; i < 32; i++) {
		sum_x += clean[i];
		const double qd = std::clamp(iscale * (clean[i] - xmin), 0.0, 15.0);
		const long q = std::lrint(qd);
		const double diff = scale * static_cast<double>(q) + xmin - clean[i];
		best_mad += diff * diff;
	}

	/* Refine (scale, min_val) via least-squares fit over candidate shift factors. */
	for (int step = 0; step < 3; step++) {
		const double try_scale = span / (15.0 - 0.15 * static_cast<double>(step));
		if (try_scale <= 0.0 || !std::isfinite(try_scale))
			continue;
		const double try_inv = 1.0 / try_scale;
		if (!std::isfinite(try_inv))
			continue;
		double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
		uint8_t cand_L[32];
		for (int i = 0; i < 32; i++) {
			const double qd = std::clamp(try_inv * (clean[i] - xmin), 0.0, 15.0);
			const long q = std::lrint(qd);
			cand_L[i] = static_cast<uint8_t>(q);
			const double fq = static_cast<double>(q);
			sum_l += fq;
			sum_l2 += fq * fq;
			sum_xl += clean[i] * fq;
		}
		const double denom = 32.0 * sum_l2 - sum_l * sum_l;
		if (denom <= 0.0 || !std::isfinite(denom))
			continue;
		double cand_scale = (32.0 * sum_xl - sum_x * sum_l) / denom;
		double cand_min = (sum_x - cand_scale * sum_l) / 32.0;
		if (cand_min > 0.0) {
			cand_min = 0.0;
			cand_scale = (sum_l2 > 0.0) ? (sum_xl / sum_l2) : 0.0;
		}
		if (cand_scale < 0.0 || !std::isfinite(cand_scale) || !std::isfinite(cand_min))
			continue;
		double mad = 0.0;
		for (int i = 0; i < 32; i++) {
			const double diff =
				cand_scale * static_cast<double>(cand_L[i]) + cand_min - clean[i];
			mad += diff * diff;
		}
		if (std::isfinite(mad) && mad < best_mad) {
			best_mad = mad;
			scale = cand_scale;
			min_val = cand_min;
		}
	}

	out_scale = std::max(scale, 0.0);
	out_min = std::max(-min_val, 0.0);
}

void encode_row_q4_k(const float *src, uint32_t K, uint8_t *dst_blk)
{
	const uint32_t nb = K / 256u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * 256u;
		uint8_t *blk = dst_blk + static_cast<size_t>(b) * 144u;

		double sub_scales[8];
		double sub_mins[8];
		double max_scale = 0.0;
		double max_min = 0.0;

		for (int sb = 0; sb < 8; sb++) {
			fit_q4k_subblock(x + sb * 32, sub_scales[sb], sub_mins[sb]);
			if (sub_scales[sb] > max_scale)
				max_scale = sub_scales[sb];
			if (sub_mins[sb] > max_min)
				max_min = sub_mins[sb];
		}

		const float d_raw = static_cast<float>(
			std::clamp(max_scale / 63.0, 0.0, static_cast<double>(kFp16MaxFinite)));
		const float dmin_raw = static_cast<float>(
			std::clamp(max_min / 63.0, 0.0, static_cast<double>(kFp16MaxFinite)));
		const uint16_t d16 = f32_to_f16(d_raw);
		const uint16_t dmin16 = f32_to_f16(dmin_raw);
		const double d_eff = static_cast<double>(f16_to_f32(d16));
		const double dmin_eff = static_cast<double>(f16_to_f32(dmin16));

		write_u16_le(blk, d16);
		write_u16_le(blk + 2u, dmin16);

		uint8_t sc_q[8] = {};
		uint8_t mn_q[8] = {};
		const double inv_d = (d_eff > 0.0 && std::isfinite(d_eff)) ? (1.0 / d_eff) : 0.0;
		const double inv_m =
			(dmin_eff > 0.0 && std::isfinite(dmin_eff)) ? (1.0 / dmin_eff) : 0.0;

		for (int sb = 0; sb < 8; sb++) {
			const double sc_f = std::clamp(sub_scales[sb] * inv_d, 0.0, 63.0);
			const double mn_f = std::clamp(sub_mins[sb] * inv_m, 0.0, 63.0);
			sc_q[sb] = static_cast<uint8_t>(std::lrint(sc_f));
			mn_q[sb] = static_cast<uint8_t>(std::lrint(mn_f));
		}

		/* Exact inverse of get_scale_min_k4() in engine/ggml_dequant.h */
		uint8_t *scales = blk + 4u;
		for (int j = 0; j < 4; j++) {
			scales[j] =
				static_cast<uint8_t>((sc_q[j] & 63u) | ((sc_q[j + 4] >> 4) << 6));
			scales[j + 4] =
				static_cast<uint8_t>((mn_q[j] & 63u) | ((mn_q[j + 4] >> 4) << 6));
			scales[j + 8] = static_cast<uint8_t>((sc_q[j + 4] & 0x0Fu) |
			                                     ((mn_q[j + 4] & 0x0Fu) << 4));
		}

		uint8_t *qs = blk + 16u;
		for (int j = 0; j < 4; j++) {
			const double d1 = d_eff * static_cast<double>(sc_q[2 * j]);
			const double min1 = dmin_eff * static_cast<double>(mn_q[2 * j]);
			const double inv1 = (d1 > 0.0 && std::isfinite(d1)) ? (1.0 / d1) : 0.0;

			const double d2 = d_eff * static_cast<double>(sc_q[2 * j + 1]);
			const double min2 = dmin_eff * static_cast<double>(mn_q[2 * j + 1]);
			const double inv2 = (d2 > 0.0 && std::isfinite(d2)) ? (1.0 / d2) : 0.0;

			const float *y = x + j * 64;
			uint8_t *q = qs + j * 32;
			for (int l = 0; l < 32; l++) {
				const double v0 =
					std::isfinite(y[l]) ? static_cast<double>(y[l]) : 0.0;
				const double v1 = std::isfinite(y[32 + l])
				                          ? static_cast<double>(y[32 + l])
				                          : 0.0;
				const long q0 =
					std::lrint(std::clamp((v0 + min1) * inv1, 0.0, 15.0));
				const long q1 =
					std::lrint(std::clamp((v1 + min2) * inv2, 0.0, 15.0));
				q[l] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
			}
		}
	}
}

void encode_row_q6_k(const float *src, uint32_t K, uint8_t *dst_blk)
{
	const uint32_t nb = K / 256u;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * 256u;
		uint8_t *blk = dst_blk + static_cast<size_t>(b) * 210u;
		uint8_t *ql = blk;
		uint8_t *qh = blk + 128u;
		auto *sc = reinterpret_cast<int8_t *>(blk + 192u);

		double sub_scales[16];
		double max_abs_scale = 0.0;
		double max_signed_scale = 0.0;

		for (int sb = 0; sb < 16; sb++) {
			const float *xs = x + sb * 16;
			double amax = 0.0;
			double maxv = 0.0;
			for (int i = 0; i < 16; i++) {
				if (!std::isfinite(xs[i]))
					continue;
				const double v = static_cast<double>(xs[i]);
				const double a = std::fabs(v);
				if (a > amax) {
					amax = a;
					maxv = v;
				}
			}
			/* Signed 6-bit integer range is [-32, 31], so maxv / -32.0 covers exact max. */
			const double ls = (amax > 0.0) ? (maxv / -32.0) : 0.0;
			sub_scales[sb] = ls;
			const double als = std::fabs(ls);
			if (als > max_abs_scale) {
				max_abs_scale = als;
				max_signed_scale = ls;
			}
		}

		const float d_raw = static_cast<float>(
			std::clamp(max_signed_scale / -127.0, -static_cast<double>(kFp16MaxFinite),
		                   static_cast<double>(kFp16MaxFinite)));
		const uint16_t d16 = f32_to_f16(d_raw);
		const double d_eff = static_cast<double>(f16_to_f32(d16));
		write_u16_le(blk + 208u, d16);

		const double inv_d = (d_eff != 0.0 && std::isfinite(d_eff)) ? (1.0 / d_eff) : 0.0;
		for (int sb = 0; sb < 16; sb++) {
			const double sc_f = std::clamp(sub_scales[sb] * inv_d, -127.0, 127.0);
			sc[sb] = static_cast<int8_t>(std::lrint(sc_f));
		}

		uint8_t L[256];
		for (int sb = 0; sb < 16; sb++) {
			const float *xs = x + sb * 16;
			const double eff = d_eff * static_cast<double>(sc[sb]);
			const double inv = (eff != 0.0 && std::isfinite(eff)) ? (1.0 / eff) : 0.0;
			for (int i = 0; i < 16; i++) {
				const double v =
					std::isfinite(xs[i]) ? static_cast<double>(xs[i]) : 0.0;
				const long q = std::lrint(std::clamp(v * inv, -32.0, 31.0)) + 32L;
				L[sb * 16 + i] = static_cast<uint8_t>(q);
			}
		}

		/* Exact inverse of dequantize_row_q6_K() in engine/ggml_dequant.cpp */
		for (int n = 0; n < 2; n++) {
			uint8_t *qlp = ql + n * 64;
			uint8_t *qhp = qh + n * 32;
			const uint8_t *Lp = L + n * 128;
			for (int l = 0; l < 32; l++) {
				const uint8_t q1 = Lp[l + 0];
				const uint8_t q2 = Lp[l + 32];
				const uint8_t q3 = Lp[l + 64];
				const uint8_t q4 = Lp[l + 96];
				qlp[l + 0] =
					static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
				qlp[l + 32] =
					static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
				qhp[l] = static_cast<uint8_t>(
					((q1 >> 4) & 3u) | (((q2 >> 4) & 3u) << 2) |
					(((q3 >> 4) & 3u) << 4) | (((q4 >> 4) & 3u) << 6));
			}
		}
	}
}

} /* namespace */

void quant_parallel_for(uint64_t total_items, uint32_t threads,
                        const std::function<void(uint64_t begin, uint64_t end)> &fn)
{
	if (total_items == 0u || !fn)
		return;
	uint32_t hw = std::thread::hardware_concurrency();
	if (hw == 0u)
		hw = 4u;
	uint32_t n_threads = (threads == 0u) ? hw : threads;
	n_threads = std::clamp<uint32_t>(n_threads, 1u, 64u);
	if (static_cast<uint64_t>(n_threads) > total_items)
		n_threads = static_cast<uint32_t>(total_items);

	if (n_threads <= 1u) {
		fn(0u, total_items);
		return;
	}

	std::vector<std::thread> workers;
	workers.reserve(n_threads - 1u);
	const uint64_t chunk = (total_items + n_threads - 1u) / n_threads;

	for (uint32_t t = 1u; t < n_threads; t++) {
		const uint64_t b = static_cast<uint64_t>(t) * chunk;
		if (b >= total_items)
			break;
		const uint64_t e = std::min<uint64_t>(total_items, b + chunk);
		workers.emplace_back([&, b, e]() { fn(b, e); });
	}
	fn(0u, std::min<uint64_t>(total_items, chunk));
	for (auto &w : workers)
		w.join();
}

bool is_quantizable_canonical_projection(std::string_view canon_name)
{
	if (!sv_starts_with(canon_name, "blk."))
		return false;
	const size_t dot = canon_name.find('.', 4u);
	if (dot == std::string_view::npos || dot <= 4u)
		return false;
	for (size_t i = 4u; i < dot; i++) {
		if (canon_name[i] < '0' || canon_name[i] > '9')
			return false;
	}
	std::string_view sub = canon_name.substr(dot + 1u);

	static constexpr std::string_view kAllowed[] = {
		"attn_q.weight",         "attn_k.weight",
		"attn_v.weight",         "attn_qkv.weight",
		"attn_gate.weight",      "attn_output.weight",
		"attn_q_a.weight",       "attn_q_b.weight",
		"attn_kv_a_mqa.weight",  "attn_kv_b.weight",
		"attn_qkvz.weight",      "ssm_out.weight",
		"ssm_alpha.weight",      "ssm_beta.weight",
		"ssm_ba.weight",         "kda_f_a.weight",
		"kda_f_b.weight",        "kda_g_a.weight",
		"kda_g_b.weight",        "kda_b.weight",
		"ffn_gate.weight",       "ffn_up.weight",
		"ffn_down.weight",       "ffn_gate_up.weight",
		"ffn_gate_shexp.weight", "ffn_up_shexp.weight",
		"ffn_down_shexp.weight", "ffn_gate_up_shexp.weight",
		"ffn_gate_exps.weight",  "ffn_up_exps.weight",
		"ffn_down_exps.weight",  "ffn_gate_up_exps.weight",
		"nextn.eh_proj.weight",
	};
	for (std::string_view a : kAllowed) {
		if (sub == a)
			return true;
	}
	if (sv_starts_with(sub, "nextn.")) {
		std::string_view tail = sub.substr(6u);
		for (std::string_view a : kAllowed) {
			if (tail == a)
				return true;
		}
	}
	return false;
}

bool is_quantizable_canonical_tensor(std::string_view canon_name, uint32_t ndims, uint64_t K,
                                     uint32_t block_size, bool quantize_embed, bool quantize_output)
{
	if ((ndims != 2u && ndims != 3u) || K == 0u ||
	    K > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) || block_size == 0u ||
	    (K % block_size) != 0u)
		return false;
	if (canon_name == "token_embd.weight")
		return quantize_embed && ndims == 2u;
	if (canon_name == "output.weight")
		return quantize_output && ndims == 2u;
	return is_quantizable_canonical_projection(canon_name);
}

void quant_decode_float_row(const uint8_t *src, PlaneDtype dt, uint32_t K, float *dst)
{
	if (K == 0u || !src || !dst)
		return;
	if (dt == PlaneDtype::F32) {
		std::memcpy(dst, src, static_cast<size_t>(K) * sizeof(float));
		return;
	}
	if (dt == PlaneDtype::F16) {
		for (uint32_t k = 0u; k < K; k++)
			dst[k] = f16_to_f32(read_u16_le(src + static_cast<size_t>(k) * 2u));
		return;
	}
	if (dt == PlaneDtype::BF16) {
		for (uint32_t k = 0u; k < K; k++)
			dst[k] = bf16_to_f32(read_u16_le(src + static_cast<size_t>(k) * 2u));
		return;
	}
	std::memset(dst, 0, static_cast<size_t>(K) * sizeof(float));
}

void quant_encode_float_row(const float *src, uint32_t K, PlaneDtype dt, uint8_t *dst)
{
	if (K == 0u || !src || !dst)
		return;
	if (dt == PlaneDtype::F32) {
		for (uint32_t k = 0u; k < K; k++) {
			const float v = std::isfinite(src[k]) ? src[k] : 0.0f;
			std::memcpy(dst + static_cast<size_t>(k) * 4u, &v, 4u);
		}
		return;
	}
	if (dt == PlaneDtype::F16) {
		for (uint32_t k = 0u; k < K; k++) {
			const float v = std::isfinite(src[k]) ? std::clamp(src[k], -kFp16MaxFinite,
			                                                   kFp16MaxFinite)
			                                      : 0.0f;
			write_u16_le(dst + static_cast<size_t>(k) * 2u, f32_to_f16(v));
		}
		return;
	}
	if (dt == PlaneDtype::BF16) {
		for (uint32_t k = 0u; k < K; k++) {
			const float v = std::isfinite(src[k]) ? std::clamp(src[k], -kBf16MaxFinite,
			                                                   kBf16MaxFinite)
			                                      : 0.0f;
			write_u16_le(dst + static_cast<size_t>(k) * 2u, f32_to_bf16(v));
		}
		return;
	}
}

void quant_encode_row_mlx_affine(const float *src, uint32_t K, uint32_t bits, uint32_t group_size,
                                 uint8_t *dst_words, uint8_t *dst_scales_f16,
                                 uint8_t *dst_biases_f16)
{
	if (!mlx_affine_bits_supported(bits) || !mlx_affine_group_size_supported(group_size) ||
	    K == 0u || (K % group_size) != 0u)
		return;

	const uint32_t ng = K / group_size;
	const uint32_t chunks_per_g = group_size >> 5;
	const uint32_t words_per_g = chunks_per_g * bits;
	const uint32_t qmax_u = (1u << bits) - 1u;
	const double qmax_d = static_cast<double>(qmax_u);

	for (uint32_t g = 0u; g < ng; g++) {
		const float *xg = src + static_cast<size_t>(g) * group_size;
		float lo = 0.0f;
		float hi = 0.0f;
		bool has_finite = false;
		for (uint32_t j = 0u; j < group_size; j++) {
			if (!std::isfinite(xg[j]))
				continue;
			if (!has_finite) {
				lo = hi = xg[j];
				has_finite = true;
			} else {
				if (xg[j] < lo)
					lo = xg[j];
				if (xg[j] > hi)
					hi = xg[j];
			}
		}

		const uint16_t b16 = f32_to_f16(std::clamp(lo, -kFp16MaxFinite, kFp16MaxFinite));
		const float b_eff = f16_to_f32(b16);
		const double span =
			std::max(static_cast<double>(hi) - static_cast<double>(b_eff), 0.0);
		const float s_clamped = static_cast<float>(
			std::clamp(span / qmax_d, 0.0, static_cast<double>(kFp16MaxFinite)));
		const uint16_t s16 = f32_to_f16(s_clamped);
		const float s_eff = f16_to_f32(s16);
		const double inv = (s_eff > 0.0f && std::isfinite(s_eff))
		                           ? (1.0 / static_cast<double>(s_eff))
		                           : 0.0;

		write_u16_le(dst_scales_f16 + static_cast<size_t>(g) * 2u, s16);
		write_u16_le(dst_biases_f16 + static_cast<size_t>(g) * 2u, b16);

		uint8_t *wg = dst_words + static_cast<size_t>(g * words_per_g) * 4u;
		for (uint32_t c = 0u; c < chunks_per_g; c++) {
			const float *xc = xg + static_cast<size_t>(c) * 32u;
			uint8_t *wc = wg + static_cast<size_t>(c * bits) * 4u;
			uint32_t cw[8] = {};
			for (uint32_t j = 0u; j < 32u; j++) {
				const double v =
					std::isfinite(xc[j]) ? static_cast<double>(xc[j]) : 0.0;
				const double s =
					(inv > 0.0)
						? std::clamp((v - static_cast<double>(b_eff)) * inv,
				                             0.0, qmax_d)
						: 0.0;
				const uint32_t q = static_cast<uint32_t>(std::lrint(s)) & qmax_u;
				const uint32_t bit_off = j * bits;
				const uint32_t wi = bit_off >> 5;
				const uint32_t sh = bit_off & 31u;
				cw[wi] |= (q << sh);
				if (sh + bits > 32u)
					cw[wi + 1u] |= (q >> (32u - sh));
			}
			for (uint32_t wi = 0u; wi < bits; wi++)
				write_u32_le(wc + static_cast<size_t>(wi) * 4u, cw[wi]);
		}
	}
}

void quant_encode_row_mxfp4_packed(const float *src, uint32_t K, uint8_t *dst_words,
                                   uint8_t *dst_e8m0)
{
	if (K == 0u || (K % kFp4Mxfp4GroupSize) != 0u)
		return;
	const uint32_t nb = K / kFp4Mxfp4GroupSize;
	for (uint32_t b = 0u; b < nb; b++) {
		const float *x = src + static_cast<size_t>(b) * kFp4Mxfp4GroupSize;
		const uint8_t e8m0 = compute_mxfp4_e8m0(x);
		dst_e8m0[b] = e8m0;
		const float scale = e8m0_to_f32(e8m0);
		const float inv = (scale > 0.0f && std::isfinite(scale)) ? (1.0f / scale) : 0.0f;

		uint8_t *wb = dst_words + static_cast<size_t>(b) * (kFp4Mxfp4GroupSize / 2u);
		for (uint32_t j = 0u; j < kFp4Mxfp4GroupSize; j += 2u) {
			const float v0 = std::isfinite(x[j]) ? (x[j] * inv) : 0.0f;
			const float v1 = std::isfinite(x[j + 1u]) ? (x[j + 1u] * inv) : 0.0f;
			const uint8_t n0 = f32_to_fp4_e2m1_nibble(v0);
			const uint8_t n1 = f32_to_fp4_e2m1_nibble(v1);
			wb[j >> 1] = static_cast<uint8_t>((n0 & 0x0Fu) | ((n1 & 0x0Fu) << 4));
		}
	}
}

void quant_encode_row_fp8(const float *src, uint32_t K, uint8_t *dst_fp8, float *dst_scale)
{
	float amax = 0.0f;
	for (uint32_t k = 0u; k < K; k++) {
		const float a = std::fabs(src[k]);
		if (std::isfinite(a) && a > amax)
			amax = a;
	}
	const float scale = (amax > 1e-28f) ? (amax / 448.0f) : 1.0f;
	const float inv = (amax > 1e-28f) ? (1.0f / scale) : 0.0f;
	*dst_scale = scale;
	for (uint32_t k = 0u; k < K; k++) {
		const float v =
			std::isfinite(src[k]) ? std::clamp(src[k] * inv, -448.0f, 448.0f) : 0.0f;
		dst_fp8[k] = f32_to_fp8_e4m3fn(v);
	}
}

void quant_encode_matrix_fp8_block2d(const float *src_rk, uint32_t R, uint32_t K, uint32_t br,
                                     uint32_t bk, uint32_t threads, uint8_t *dst_fp8,
                                     float *dst_scales)
{
	if (R == 0u || K == 0u || br == 0u || bk == 0u)
		return;
	const uint64_t n_tr = (static_cast<uint64_t>(R) + br - 1u) / br;
	const uint64_t n_tk = (static_cast<uint64_t>(K) + bk - 1u) / bk;
	const uint64_t total_tiles = n_tr * n_tk;

	quant_parallel_for(total_tiles, threads, [&](uint64_t begin, uint64_t end) {
		for (uint64_t tid = begin; tid < end; tid++) {
			const uint64_t tr = tid / n_tk;
			const uint64_t tk = tid % n_tk;
			const uint32_t r0 = static_cast<uint32_t>(tr * br);
			const uint32_t r1 = std::min<uint32_t>(R, r0 + br);
			const uint32_t k0 = static_cast<uint32_t>(tk * bk);
			const uint32_t k1 = std::min<uint32_t>(K, k0 + bk);

			float amax = 0.0f;
			for (uint32_t r = r0; r < r1; r++) {
				const float *row = src_rk + static_cast<size_t>(r) * K;
				for (uint32_t k = k0; k < k1; k++) {
					const float a = std::fabs(row[k]);
					if (std::isfinite(a) && a > amax)
						amax = a;
				}
			}

			const float scale = (amax > 1e-28f) ? (amax / 448.0f) : 1.0f;
			const float inv = (amax > 1e-28f) ? (1.0f / scale) : 0.0f;
			dst_scales[tid] = scale;

			for (uint32_t r = r0; r < r1; r++) {
				const float *row = src_rk + static_cast<size_t>(r) * K;
				uint8_t *out_row = dst_fp8 + static_cast<size_t>(r) * K;
				for (uint32_t k = k0; k < k1; k++) {
					const float v =
						std::isfinite(row[k])
							? std::clamp(row[k] * inv, -448.0f, 448.0f)
							: 0.0f;
					out_row[k] = f32_to_fp8_e4m3fn(v);
				}
			}
		}
	});
}

int quant_encode_row_ggml(GgmlType type, const float *src, uint32_t K, uint8_t *dst_blk)
{
	if (!src || !dst_blk || K == 0u)
		return -EINVAL;
	const uint32_t bs = ggml_block_size(type);
	if (bs == 0u || (K % bs) != 0u)
		return -EINVAL;

	switch (type) {
	case GgmlType::Q8_0:
		encode_row_q8_0(src, K, dst_blk);
		return 0;
	case GgmlType::Q4_0:
		encode_row_q4_0(src, K, dst_blk);
		return 0;
	case GgmlType::MXFP4:
		encode_row_mxfp4_ggml(src, K, dst_blk);
		return 0;
	case GgmlType::Q4_K:
		encode_row_q4_k(src, K, dst_blk);
		return 0;
	case GgmlType::Q6_K:
		encode_row_q6_k(src, K, dst_blk);
		return 0;
	default:
		return -ENOTSUP;
	}
}

} /* namespace cinder */
