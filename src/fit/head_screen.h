/*
 * Cinder: engine/head_screen.h
 *
 * Format-agnostic Cauchy-Schwarz exact vocabulary screening index
 * (4-bit symmetric Plane 1 + 2-bit residual Plane 2 + per-row L2 error norms)
 * and CPU exactness oracle, plus compact 2-bit drafter plane builder.
 */
#ifndef CINDER_ENGINE_HEAD_SCREEN_H
#define CINDER_ENGINE_HEAD_SCREEN_H

#include "core/model_config.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cinder {

inline constexpr uint32_t kHeadScreenGroupSize = 128u;
inline constexpr uint32_t kHeadScreenBlockRows = 128u;

struct HeadScreenData {
	uint32_t V = 0u;
	uint32_t K = 0u;
	std::vector<uint32_t> codes4;   /* [K/8, V] packed 4-bit symmetric codes (8 per u32) */
	std::vector<uint16_t> scales4;  /* [K/128, V] IEEE FP16 steps */
	std::vector<float>    enorm4;   /* [V] provable L2 residual error norm + margin */
	std::vector<uint32_t> codes2;   /* [K/16, V] packed 2-bit residual codes (16 per u32) */
	std::vector<uint16_t> scales2;  /* [K/128, V] IEEE FP16 residual steps */
	std::vector<float>    enorm6;   /* [V] provable L2 residual error norm after 4+2b */

	size_t total_device_bytes() const
	{
		return codes4.size() * sizeof(uint32_t) +
		       scales4.size() * sizeof(uint16_t) +
		       enorm4.size() * sizeof(float) +
		       codes2.size() * sizeof(uint32_t) +
		       scales2.size() * sizeof(uint16_t) +
		       enorm6.size() * sizeof(float);
	}

	bool valid_exact() const
	{
		if (V == 0u || K == 0u || (K % kHeadScreenGroupSize) != 0u)
			return false;
		const size_t n_groups = static_cast<size_t>(K / kHeadScreenGroupSize);
		const size_t n_w4     = static_cast<size_t>(K / 8u);
		const size_t n_w2     = static_cast<size_t>(K / 16u);
		return codes4.size() == n_w4 * V &&
		       scales4.size() == n_groups * V &&
		       enorm4.size() == V &&
		       codes2.size() == n_w2 * V &&
		       scales2.size() == n_groups * V &&
		       enorm6.size() == V;
	}

	bool valid_draft2b() const
	{
		if (V == 0u || K == 0u || (K % kHeadScreenGroupSize) != 0u)
			return false;
		const size_t n_groups = static_cast<size_t>(K / kHeadScreenGroupSize);
		const size_t n_w2     = static_cast<size_t>(K / 16u);
		return codes2.size() == n_w2 * V &&
		       scales2.size() == n_groups * V;
	}
};

/*
 * Build 2-stage (4-bit + 2-bit residual) Cauchy-Schwarz exact screening index
 * from any materialized WeightBundle via dequant_weight_row().
 */
int build_head_screen(const WeightBundle &lm_head, uint32_t V, uint32_t K, HeadScreenData &out);

/*
 * Build standalone 2-bit symmetric drafter plane (codes2 + scales2 only) for
 * fast approximate drafter lm_head scoring (DFlash2).
 */
int build_head_screen_draft2b(const WeightBundle &lm_head, uint32_t V, uint32_t K, HeadScreenData &out);

/*
 * build_head_screen_draft2b() over a dense row-major FP32 matrix [V rows, K columns] held in host memory
 * (a DFlash2 checkpoint's own lm_head).
 */
int build_head_screen_draft2b_f32(const float *rows, size_t n_elems, uint32_t V, uint32_t K, HeadScreenData &out);

/*
 * Provably exact CPU top-k / greedy oracle matching brute-force dot_weight_row().
 */
int head_screen_exact_topk_cpu(const HeadScreenData &hs,
			       const WeightBundle &lm_head,
			       const float *x,
			       uint32_t top_k,
			       uint32_t hot_blocks,
			       std::vector<std::pair<int32_t, float>> &out_topk,
			       uint32_t *out_exact_blocks_eval = nullptr);

} /* namespace cinder */

#endif /* CINDER_ENGINE_HEAD_SCREEN_H */
