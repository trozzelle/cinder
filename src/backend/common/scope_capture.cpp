/*
 * Cinder Scope: engine/scope_capture.cpp
 *
 * Shared zero-GPU implementation of capture geometry, buffer preparation,
 * residual delta / lens row recording, and MoE routing quantization.
 */
#include "backend/common/scope_capture.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace cinder::scope
{

namespace
{

template <typename IdT>
void record_routing_impl(uint32_t moe_slot, uint32_t expert_k, const IdT *exp_ids,
                         const float *exp_weights, ScopeStepCapture &cap)
{
	if (!exp_ids || !exp_weights || expert_k == 0u || moe_slot >= cap.n_moe_layers ||
	    cap.expert_k != expert_k) {
		return;
	}
	const size_t dst_off = static_cast<size_t>(moe_slot) * expert_k;
	if (dst_off + expert_k > cap.expert_ids.size() ||
	    dst_off + expert_k > cap.expert_shares.size()) {
		return;
	}

	double sum_w = 0.0;
	for (uint32_t k = 0u; k < expert_k; k++) {
		const float w = exp_weights[k];
		if (std::isfinite(w) && w > 0.0f)
			sum_w += static_cast<double>(w);
	}
	for (uint32_t k = 0u; k < expert_k; k++) {
		const IdT eid = exp_ids[k];
		const bool valid_id = (eid >= IdT(0)) && (static_cast<uint64_t>(eid) <= 0xFFFFu);
		cap.expert_ids[dst_off + k] = valid_id ? static_cast<uint16_t>(eid) : 0u;
		const float w = exp_weights[k];
		if (sum_w > 0.0 && std::isfinite(w) && w > 0.0f) {
			const long q = std::lround((static_cast<double>(w) / sum_w) * 255.0);
			cap.expert_shares[dst_off + k] =
				static_cast<uint8_t>(std::clamp<long>(q, 0L, 255L));
		} else {
			cap.expert_shares[dst_off + k] = 0u;
		}
	}
}

} /* namespace */

CaptureGeometry transformer_capture_geometry(const ModelConfig &cfg)
{
	CaptureGeometry geom{};
	geom.n_steps = cfg.n_layers;
	geom.write_k = std::max<uint32_t>(1u, cfg.hc_mult);
	geom.read_k = cfg.has_mhc() ? cfg.hc_mult : 0u;
	const bool has_moe = cfg.is_moe() && cfg.n_experts_used > 0u;
	geom.n_moe_layers = has_moe ? cfg.moe_layer_count(cfg.n_layers) : 0u;
	geom.expert_k = has_moe ? cfg.n_experts_used : 0u;
	geom.d_model = cfg.d_model;
	geom.residual_dim = cfg.residual_dim();
	return geom;
}

CaptureGeometry inkling2_capture_geometry(const ModelConfig &cfg, uint32_t n_visits,
                                          uint32_t read_k)
{
	CaptureGeometry geom{};
	geom.n_steps = n_visits;
	geom.write_k = 1u;
	geom.read_k = read_k;
	const bool has_moe = cfg.is_moe() && cfg.n_experts_used > 0u;
	geom.n_moe_layers = has_moe ? n_visits : 0u;
	geom.expert_k = has_moe ? cfg.n_experts_used : 0u;
	geom.d_model = cfg.d_model;
	geom.residual_dim = cfg.d_model;
	return geom;
}

void prepare_capture(const CaptureGeometry &geom, const ScopePlan &plan, ScopeStepCapture &cap)
{
	const uint32_t steps = geom.n_steps;
	if (steps == 0u)
		return;

	if ((plan.flags & kScopeCaptureWrites) != 0u) {
		const uint32_t wk = std::max<uint32_t>(1u, geom.write_k);
		cap.write_k = wk;
		if (cap.writes.size() != static_cast<size_t>(steps) * wk)
			cap.writes.assign(static_cast<size_t>(steps) * wk, 0.0f);
		if (cap.shares.size() != steps)
			cap.shares.assign(steps, 0.0f);
		if (geom.read_k > 0u) {
			cap.read_k = geom.read_k;
			if (cap.reads.size() != static_cast<size_t>(steps) * geom.read_k)
				cap.reads.assign(static_cast<size_t>(steps) * geom.read_k, 0.0f);
		} else {
			cap.read_k = 0u;
			cap.reads.clear();
		}
	}

	if ((plan.flags & kScopeCaptureRouting) != 0u && geom.n_moe_layers > 0u &&
	    geom.expert_k > 0u) {
		cap.n_moe_layers = geom.n_moe_layers;
		cap.expert_k = geom.expert_k;
		const size_t tot = static_cast<size_t>(geom.n_moe_layers) * geom.expert_k;
		if (cap.expert_ids.size() != tot)
			cap.expert_ids.assign(tot, 0u);
		if (cap.expert_shares.size() != tot)
			cap.expert_shares.assign(tot, 0u);
	}

	if ((plan.flags & kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
		const size_t n_lens = plan.lens_layers.size();
		const size_t rdim = geom.residual_dim;
		if (cap.lens_hidden.size() != n_lens * rdim)
			cap.lens_hidden.assign(n_lens * rdim, 0.0f);
		if (cap.lens_captured.size() != n_lens)
			cap.lens_captured.assign(n_lens, 0u);
	}
}

void record_writes_and_lens_row(uint32_t step_idx, uint32_t d_model, uint32_t hc_mult,
                                bool reset_delta_from_zero, const float *h_before,
                                const float *h_after, const ScopePlan &plan, ScopeStepCapture &cap)
{
	if (!h_after)
		return;
	const uint32_t mult = std::max<uint32_t>(1u, hc_mult);
	const size_t res_dim = static_cast<size_t>(mult) * d_model;

	if ((plan.flags & kScopeCaptureWrites) != 0u && h_before && cap.write_k == mult &&
	    static_cast<size_t>(step_idx + 1u) * mult <= cap.writes.size() &&
	    step_idx < cap.shares.size()) {
		double total_delta_sq = 0.0;
		double total_base_sq = 0.0;
		for (uint32_t s = 0u; s < mult; s++) {
			double s_delta_sq = 0.0;
			const size_t s_off = static_cast<size_t>(s) * d_model;
			for (uint32_t i = 0u; i < d_model; i++) {
				const double b = static_cast<double>(h_before[s_off + i]);
				const double a = static_cast<double>(h_after[s_off + i]);
				const double diff = reset_delta_from_zero ? a : (a - b);
				s_delta_sq += diff * diff;
				total_base_sq += b * b;
			}
			total_delta_sq += s_delta_sq;
			cap.writes[static_cast<size_t>(step_idx) * mult + s] =
				static_cast<float>(std::sqrt(s_delta_sq));
		}
		if (step_idx == 0u) {
			cap.shares[step_idx] = 0.0f;
		} else {
			const double denom = std::max(std::sqrt(total_base_sq), 1e-12);
			cap.shares[step_idx] =
				static_cast<float>(std::sqrt(total_delta_sq) / denom);
		}
	}

	if ((plan.flags & kScopeCaptureLens) != 0u && !plan.lens_layers.empty()) {
		auto it = std::lower_bound(plan.lens_layers.begin(), plan.lens_layers.end(),
		                           step_idx);
		if (it != plan.lens_layers.end() && *it == step_idx) {
			const size_t slot_idx = static_cast<size_t>(it - plan.lens_layers.begin());
			if (slot_idx < cap.lens_captured.size() &&
			    (slot_idx + 1u) * res_dim <= cap.lens_hidden.size()) {
				std::memcpy(cap.lens_hidden.data() + slot_idx * res_dim, h_after,
				            res_dim * sizeof(float));
				cap.lens_captured[slot_idx] = 1u;
			}
		}
	}
}

void record_routing(uint32_t moe_slot, uint32_t expert_k, const uint32_t *exp_ids,
                    const float *exp_weights, ScopeStepCapture &cap)
{
	record_routing_impl(moe_slot, expert_k, exp_ids, exp_weights, cap);
}

void record_routing(uint32_t moe_slot, uint32_t expert_k, const int32_t *exp_ids,
                    const float *exp_weights, ScopeStepCapture &cap)
{
	record_routing_impl(moe_slot, expert_k, exp_ids, exp_weights, cap);
}

} /* namespace cinder::scope */
