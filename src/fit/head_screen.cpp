/*
 * Cinder: engine/head_screen.cpp
 *
 * Format-agnostic Cauchy-Schwarz exact vocabulary screening index builder and
 * CPU exactness oracle (zero WeightFormat::* references; reads any weight
 * format exclusively through dequant_weight_row() and dot_weight_row()).
 */

#include "fit/head_screen.h"
#include "base/cpu_parallel.h"
#include "quant/ggml_dequant.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

namespace cinder {
namespace {

constexpr float kInitScale4 = 0.3352f;
constexpr float kInitScale2 = 0.9957f;
constexpr float kMaxF16Finite = 65504.0f;
constexpr float kUpperBoundAbsMargin = 1e-5f;

/* Round a non-negative double up to float; values beyond FLT_MAX become +Inf. */
inline float round_up_to_float(double d)
{
	if (!(d >= 0.0))
		return 0.0f;
	if (d >= static_cast<double>(std::numeric_limits<float>::max()))
		return std::numeric_limits<float>::infinity();
	float f = static_cast<float>(d);
	if (static_cast<double>(f) < d)
		f = std::nextafterf(f, std::numeric_limits<float>::infinity());
	return f;
}

/*
 * Upper bound on |dot(x, w) - yhat| contributed by one row's screening error:
 * margin = ||x|| * enorm. ||x|| == 0 forces both dot products to exactly 0, so
 * the margin is 0 even when enorm is +Inf (avoids 0 * Inf = NaN).
 */
inline float screen_margin(float xnorm, float enorm)
{
	return (xnorm > 0.0f) ? xnorm * enorm : 0.0f;
}

inline uint32_t pick_build_threads(uint32_t V)
{
	if (V < 256u)
		return 1u;
	uint32_t hw = std::thread::hardware_concurrency();
	if (hw == 0u)
		hw = 4u;
	return std::min<uint32_t>(hw, 16u);
}

inline uint16_t quantize_step_f16(double step)
{
	if (!(step > 0.0) || !std::isfinite(step))
		return 0u;
	const float clamped = static_cast<float>(std::min<double>(step, static_cast<double>(kMaxF16Finite)));
	return f32_to_f16(clamped);
}

/*
 * Quantize one 128-element group `src` into 4-bit symmetric codes {-7.5..+7.5}
 * with 4 least-squares step refit iterations. Writes 16 uint32_t words at
 * stride `V` (index `(g * 16 + u) * V + j`), stores FP16 scale, fills `res`
 * with exact quantization residual `src[i] - l * s4_f16`, and returns exact
 * group squared error.
 */
double quantize_group_4b(const float *src,
			 uint32_t g,
			 uint32_t j,
			 uint32_t V,
			 std::vector<uint32_t> &codes4,
			 std::vector<uint16_t> &scales4,
			 float *res)
{
	double ss = 0.0;
	for (uint32_t i = 0u; i < kHeadScreenGroupSize; i++) {
		const double dv = static_cast<double>(src[i]);
		ss += dv * dv;
	}

	double s4 = static_cast<double>(kInitScale4) * std::sqrt(ss / 128.0);
	for (int iter = 0; iter < 4; iter++) {
		if (!(s4 > 0.0))
			break;
		const float inv_s = static_cast<float>(1.0 / s4);
		double num = 0.0;
		double den = 0.0;
		for (uint32_t i = 0u; i < kHeadScreenGroupSize; i++) {
			const float qf = std::clamp(std::rintf(src[i] * inv_s + 7.5f), 0.0f, 15.0f);
			const double l = static_cast<double>(qf) - 7.5;
			num += static_cast<double>(src[i]) * l;
			den += l * l;
		}
		if (den > 0.0 && num > 0.0)
			s4 = num / den;
	}

	const uint16_t s4_bits = quantize_step_f16(s4);
	const float    s4_f16  = f16_to_f32(s4_bits);
	scales4[static_cast<size_t>(g) * V + j] = s4_bits;

	double err4_g = 0.0;
	const float inv_s16 = (s4_f16 > 0.0f) ? (1.0f / s4_f16) : 0.0f;
	for (uint32_t u = 0u; u < 16u; u++) {
		uint32_t word = 0u;
		for (uint32_t n = 0u; n < 8u; n++) {
			const uint32_t idx = u * 8u + n;
			uint32_t q = 7u;
			if (s4_f16 > 0.0f) {
				const float qf = std::clamp(std::rintf(src[idx] * inv_s16 + 7.5f), 0.0f, 15.0f);
				q = static_cast<uint32_t>(qf);
			}
			word |= (q & 0xFu) << (4u * n);
			const float r = src[idx] - (static_cast<float>(q) - 7.5f) * s4_f16;
			res[idx] = r;
			err4_g += static_cast<double>(r) * static_cast<double>(r);
		}
		codes4[(static_cast<size_t>(g) * 16u + u) * V + j] = word;
	}
	return err4_g;
}

/*
 * Quantize one 128-element group `src` into 2-bit symmetric codes {-1.5..+1.5}
 * with 4 least-squares step refit iterations. Writes 8 uint32_t words at
 * stride `V` (index `(g * 8 + u) * V + j`), stores FP16 scale, and returns
 * exact group squared error.
 */
double quantize_group_2b(const float *src,
			 double init_ss,
			 uint32_t g,
			 uint32_t j,
			 uint32_t V,
			 std::vector<uint32_t> &codes2,
			 std::vector<uint16_t> &scales2)
{
	double s2 = static_cast<double>(kInitScale2) * std::sqrt(init_ss / 128.0);
	for (int iter = 0; iter < 4; iter++) {
		if (!(s2 > 0.0))
			break;
		const float inv_s = static_cast<float>(1.0 / s2);
		double num = 0.0;
		double den = 0.0;
		for (uint32_t i = 0u; i < kHeadScreenGroupSize; i++) {
			const float qf = std::clamp(std::rintf(src[i] * inv_s + 1.5f), 0.0f, 3.0f);
			const double l = static_cast<double>(qf) - 1.5;
			num += static_cast<double>(src[i]) * l;
			den += l * l;
		}
		if (den > 0.0 && num > 0.0)
			s2 = num / den;
	}

	const uint16_t s2_bits = quantize_step_f16(s2);
	const float    s2_f16  = f16_to_f32(s2_bits);
	scales2[static_cast<size_t>(g) * V + j] = s2_bits;

	double err2_g = 0.0;
	const float inv_s16 = (s2_f16 > 0.0f) ? (1.0f / s2_f16) : 0.0f;
	for (uint32_t u = 0u; u < 8u; u++) {
		uint32_t word = 0u;
		for (uint32_t n = 0u; n < 16u; n++) {
			const uint32_t idx = u * 16u + n;
			uint32_t q = 1u;
			if (s2_f16 > 0.0f) {
				const float qf = std::clamp(std::rintf(src[idx] * inv_s16 + 1.5f), 0.0f, 3.0f);
				q = static_cast<uint32_t>(qf);
			}
			word |= (q & 0x3u) << (2u * n);
			const float r = src[idx] - (static_cast<float>(q) - 1.5f) * s2_f16;
			err2_g += static_cast<double>(r) * static_cast<double>(r);
		}
		codes2[(static_cast<size_t>(g) * 8u + u) * V + j] = word;
	}
	return err2_g;
}

inline float eval_row_4b(const HeadScreenData &hs, uint32_t j, const float *x)
{
	const uint32_t n_groups = hs.K / kHeadScreenGroupSize;
	const uint32_t V        = hs.V;
	float yhat4 = 0.0f;
	for (uint32_t g = 0u; g < n_groups; g++) {
		const float  s4 = f16_to_f32(hs.scales4[static_cast<size_t>(g) * V + j]);
		const float *xg = x + static_cast<size_t>(g) * kHeadScreenGroupSize;
		float gsum = 0.0f;
		for (uint32_t u = 0u; u < 16u; u++) {
			const uint32_t word = hs.codes4[(static_cast<size_t>(g) * 16u + u) * V + j];
			const float *xu = xg + static_cast<size_t>(u) * 8u;
			for (uint32_t n = 0u; n < 8u; n++) {
				const float l = static_cast<float>((word >> (4u * n)) & 0xFu) - 7.5f;
				gsum = std::fmaf(l, xu[n], gsum);
			}
		}
		yhat4 = std::fmaf(s4, gsum, yhat4);
	}
	return yhat4;
}

inline float eval_row_6b(const HeadScreenData &hs, uint32_t j, const float *x)
{
	const uint32_t n_groups = hs.K / kHeadScreenGroupSize;
	const uint32_t V        = hs.V;
	float yhat6 = 0.0f;
	for (uint32_t g = 0u; g < n_groups; g++) {
		const float  s4 = f16_to_f32(hs.scales4[static_cast<size_t>(g) * V + j]);
		const float  s2 = f16_to_f32(hs.scales2[static_cast<size_t>(g) * V + j]);
		const float *xg = x + static_cast<size_t>(g) * kHeadScreenGroupSize;
		float gsum4 = 0.0f;
		for (uint32_t u = 0u; u < 16u; u++) {
			const uint32_t word = hs.codes4[(static_cast<size_t>(g) * 16u + u) * V + j];
			const float *xu = xg + static_cast<size_t>(u) * 8u;
			for (uint32_t n = 0u; n < 8u; n++) {
				const float l = static_cast<float>((word >> (4u * n)) & 0xFu) - 7.5f;
				gsum4 = std::fmaf(l, xu[n], gsum4);
			}
		}
		float gsum2 = 0.0f;
		for (uint32_t u = 0u; u < 8u; u++) {
			const uint32_t word = hs.codes2[(static_cast<size_t>(g) * 8u + u) * V + j];
			const float *xu = xg + static_cast<size_t>(u) * 16u;
			for (uint32_t n = 0u; n < 16u; n++) {
				const float l2 = static_cast<float>((word >> (2u * n)) & 0x3u) - 1.5f;
				gsum2 = std::fmaf(l2, xu[n], gsum2);
			}
		}
		yhat6 = std::fmaf(s4, gsum4, yhat6);
		yhat6 = std::fmaf(s2, gsum2, yhat6);
	}
	return yhat6;
}

inline bool candidate_better(const std::pair<int32_t, float> &a,
			     const std::pair<int32_t, float> &b)
{
	if (a.second != b.second)
		return a.second > b.second;
	return a.first < b.first;
}

} /* namespace */

int build_head_screen(const WeightBundle &lm_head, uint32_t V, uint32_t K, HeadScreenData &out)
{
	if (V == 0u || K == 0u || (K % kHeadScreenGroupSize) != 0u)
		return -EINVAL;
	const int vrc = validate_materialized_weight_bundle(lm_head, K, V);
	if (vrc != 0)
		return vrc;

	const size_t n_groups = static_cast<size_t>(K / kHeadScreenGroupSize);
	const size_t n_w4     = static_cast<size_t>(K / 8u);
	const size_t n_w2     = static_cast<size_t>(K / 16u);

	HeadScreenData tmp;
	tmp.V = V;
	tmp.K = K;
	tmp.codes4.assign(n_w4 * V, 0u);
	tmp.scales4.assign(n_groups * V, 0u);
	tmp.enorm4.assign(V, 0.0f);
	tmp.codes2.assign(n_w2 * V, 0u);
	tmp.scales2.assign(n_groups * V, 0u);
	tmp.enorm6.assign(V, 0.0f);

	SimplePool pool(pick_build_threads(V));
	pool.parallel_rows(V, [&](uint32_t r0, uint32_t r1) {
		std::vector<float> row(K);
		float res[kHeadScreenGroupSize];
		for (uint32_t j = r0; j < r1; j++) {
			dequant_weight_row(lm_head, j, K, row.data());
			double err4_ss = 0.0;
			double err6_ss = 0.0;
			double row_ss  = 0.0;
			for (uint32_t g = 0u; g < n_groups; g++) {
				const float *vg = row.data() + static_cast<size_t>(g) * kHeadScreenGroupSize;
				for (uint32_t i = 0u; i < kHeadScreenGroupSize; i++) {
					const double dv = static_cast<double>(vg[i]);
					row_ss += dv * dv;
				}
				const double err4_g = quantize_group_4b(
					vg, g, j, V, tmp.codes4, tmp.scales4, res);
				err4_ss += err4_g;
				const double err6_g = quantize_group_2b(
					res, err4_g, g, j, V, tmp.codes2, tmp.scales2);
				err6_ss += err6_g;
			}
			/*
			 * FP32 accumulation slack: the screening yhat and the exact dot each carry at
			 * most gamma_n * ||x|| * ||w|| rounding error (n = 128 in-group terms plus one
			 * add per group), so the row L2 norm bounds both independent of |yhat|.
			 */
			const double fp_slack = (128.0 + static_cast<double>(n_groups)) * 2.5e-7 * std::sqrt(row_ss);
			tmp.enorm4[j] = round_up_to_float(std::sqrt(err4_ss) * (1.0 + 1e-4) + fp_slack + 1e-6);
			tmp.enorm6[j] = round_up_to_float(std::sqrt(err6_ss) * (1.0 + 1e-4) + fp_slack + 1e-6);
		}
	});

	out = std::move(tmp);
	return 0;
}

int build_head_screen_draft2b(const WeightBundle &lm_head, uint32_t V, uint32_t K, HeadScreenData &out)
{
	if (V == 0u || K == 0u || (K % kHeadScreenGroupSize) != 0u)
		return -EINVAL;
	const int vrc = validate_materialized_weight_bundle(lm_head, K, V);
	if (vrc != 0)
		return vrc;

	const size_t n_groups = static_cast<size_t>(K / kHeadScreenGroupSize);
	const size_t n_w2     = static_cast<size_t>(K / 16u);

	HeadScreenData tmp;
	tmp.V = V;
	tmp.K = K;
	tmp.codes2.assign(n_w2 * V, 0u);
	tmp.scales2.assign(n_groups * V, 0u);

	SimplePool pool(pick_build_threads(V));
	pool.parallel_rows(V, [&](uint32_t r0, uint32_t r1) {
		std::vector<float> row(K);
		for (uint32_t j = r0; j < r1; j++) {
			dequant_weight_row(lm_head, j, K, row.data());
			for (uint32_t g = 0u; g < n_groups; g++) {
				const float *vg = row.data() + static_cast<size_t>(g) * kHeadScreenGroupSize;
				double ss = 0.0;
				for (uint32_t i = 0u; i < kHeadScreenGroupSize; i++) {
					const double dv = static_cast<double>(vg[i]);
					ss += dv * dv;
				}
				(void)quantize_group_2b(vg, ss, g, j, V, tmp.codes2, tmp.scales2);
			}
		}
	});

	out = std::move(tmp);
	return 0;
}

int build_head_screen_draft2b_f32(const float *rows, size_t n_elems, uint32_t V, uint32_t K, HeadScreenData &out)
{
	if (!rows || V == 0u || K == 0u || n_elems != static_cast<size_t>(V) * K)
		return -EINVAL;
	WeightBundle wb{};
	wb.ggml_type           = GgmlType::F32;
	wb.n_planes            = 1u;
	wb.materialized        = true;
	wb.planes[0].data      = reinterpret_cast<const uint8_t *>(rows);
	wb.planes[0].nbytes    = n_elems * sizeof(float);
	wb.planes[0].row_bytes = static_cast<uint32_t>(static_cast<size_t>(K) * sizeof(float));
	wb.planes[0].dtype     = PlaneDtype::RawBlock;
	wb.planes[0].layout    = PlaneLayout::RowMajor;
	return build_head_screen_draft2b(wb, V, K, out);
}

int head_screen_exact_topk_cpu(const HeadScreenData &hs,
			       const WeightBundle &lm_head,
			       const float *x,
			       uint32_t top_k,
			       uint32_t hot_blocks,
			       std::vector<std::pair<int32_t, float>> &out_topk,
			       uint32_t *out_exact_blocks_eval)
{
	if (out_exact_blocks_eval)
		*out_exact_blocks_eval = 0u;
	if (!hs.valid_exact() || !x || top_k == 0u)
		return -EINVAL;
	const int vrc = validate_materialized_weight_bundle(lm_head, hs.K, hs.V);
	if (vrc != 0)
		return vrc;

	const uint32_t V      = hs.V;
	const uint32_t K      = hs.K;
	const uint32_t eff_k  = std::min(top_k, V);
	const uint32_t B      = (V + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows;
	const uint32_t min_hb = (eff_k + kHeadScreenBlockRows - 1u) / kHeadScreenBlockRows;
	const uint32_t n_hot  = std::min<uint32_t>(B, std::max<uint32_t>(std::max<uint32_t>(1u, hot_blocks), min_hb));

	double x_ss = 0.0;
	for (uint32_t i = 0u; i < K; i++) {
		const double xv = static_cast<double>(x[i]);
		x_ss += xv * xv;
	}
	const float xnorm = static_cast<float>(std::sqrt(x_ss));

	struct BlockScore {
		uint32_t b    = 0u;
		float    bmax = -std::numeric_limits<float>::infinity();
		float    bub4 = -std::numeric_limits<float>::infinity();
	};
	std::vector<BlockScore> blocks(B);
	for (uint32_t b = 0u; b < B; b++) {
		const uint32_t j0 = b * kHeadScreenBlockRows;
		const uint32_t j1 = std::min(V, j0 + kHeadScreenBlockRows);
		float bmax = -std::numeric_limits<float>::infinity();
		float bub4 = -std::numeric_limits<float>::infinity();
		for (uint32_t j = j0; j < j1; j++) {
			const float yhat4 = eval_row_4b(hs, j, x);
			const float ub4   = yhat4 + screen_margin(xnorm, hs.enorm4[j]) + kUpperBoundAbsMargin;
			if (yhat4 > bmax)
				bmax = yhat4;
			if (ub4 > bub4)
				bub4 = ub4;
		}
		blocks[b] = BlockScore{b, bmax, bub4};
	}

	std::vector<uint32_t> order(B);
	for (uint32_t b = 0u; b < B; b++)
		order[b] = b;
	std::partial_sort(order.begin(), order.begin() + n_hot, order.end(),
			  [&](uint32_t a, uint32_t c) {
				  if (blocks[a].bmax != blocks[c].bmax)
					  return blocks[a].bmax > blocks[c].bmax;
				  return a < c;
			  });

	/* Max-heap of top-k stored with min-at-top using candidate_better comparator */
	std::vector<std::pair<int32_t, float>> heap;
	heap.reserve(eff_k + 1u);
	auto push_row = [&](int32_t id, float logit) {
		if (std::isnan(logit))
			return;
		std::pair<int32_t, float> cand{id, logit};
		if (heap.size() < eff_k) {
			heap.push_back(cand);
			std::push_heap(heap.begin(), heap.end(), candidate_better);
		} else if (candidate_better(cand, heap.front())) {
			std::pop_heap(heap.begin(), heap.end(), candidate_better);
			heap.back() = cand;
			std::push_heap(heap.begin(), heap.end(), candidate_better);
		}
	};

	std::vector<uint8_t> evaluated(B, 0u);
	uint32_t exact_eval_count = 0u;
	auto eval_exact_block = [&](uint32_t b) {
		evaluated[b] = 1u;
		exact_eval_count++;
		const uint32_t j0 = b * kHeadScreenBlockRows;
		const uint32_t j1 = std::min(V, j0 + kHeadScreenBlockRows);
		for (uint32_t j = j0; j < j1; j++)
			push_row(static_cast<int32_t>(j), dot_weight_row(lm_head, j, x, K));
	};

	for (uint32_t h = 0u; h < n_hot; h++)
		eval_exact_block(order[h]);

	for (uint32_t b = 0u; b < B; b++) {
		if (evaluated[b] != 0u)
			continue;
		const float kth_best = (heap.size() == eff_k) ? heap.front().second
							      : -std::numeric_limits<float>::infinity();
		if (blocks[b].bub4 < kth_best)
			continue;

		const uint32_t j0 = b * kHeadScreenBlockRows;
		const uint32_t j1 = std::min(V, j0 + kHeadScreenBlockRows);
		float bub6 = -std::numeric_limits<float>::infinity();
		for (uint32_t j = j0; j < j1; j++) {
			const float yhat6 = eval_row_6b(hs, j, x);
			const float ub6   = yhat6 + screen_margin(xnorm, hs.enorm6[j]) + kUpperBoundAbsMargin;
			if (ub6 > bub6)
				bub6 = ub6;
		}
		if (bub6 >= kth_best)
			eval_exact_block(b);
	}

	std::sort(heap.begin(), heap.end(), candidate_better);
	out_topk = std::move(heap);
	if (out_exact_blocks_eval)
		*out_exact_blocks_eval = exact_eval_count;
	return 0;
}

} /* namespace cinder */
