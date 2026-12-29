/*
 * Cinder Scope: engine/scope_types.h
 *
 * Protocol-neutral plain-data contracts for mechanistic interpretability
 * capture and activation intervention across ComputeBackend and DualGpuEngine.
 */
#ifndef CINDER_ENGINE_SCOPE_TYPES_H
#define CINDER_ENGINE_SCOPE_TYPES_H

#include <cstdint>
#include <algorithm>
#include <string_view>
#include <string>
#include <utility>
#include <vector>

namespace cinder::scope {

enum ScopeCaptureFlags : uint32_t {
	kScopeCaptureNone       = 0u,
	kScopeCaptureTokenStats = 1u << 0, /* prob, Shannon entropy, top-10 runners-up */
	kScopeCaptureRouting    = 1u << 1, /* per-MoE-layer top-K (expert_id, share) */
	kScopeCaptureWrites     = 1u << 2, /* per-layer residual delta norms, shares, read weights */
	kScopeCaptureLens       = 1u << 3, /* intermediate hidden snapshots for logit/J-lens */
};

struct SteerOp {
	uint32_t                        layer = 0u;
	std::vector<float>              add_vec;      /* empty or [d_model], dose-scaled */
	std::vector<std::vector<float>> remove_basis; /* orthonormal unit vectors [k][d_model] */
	int64_t                         only_at_pos = -1; /* >= 0 for single-token X-Scope-Edit */
};

struct ScopePlan {
	uint32_t              flags           = kScopeCaptureNone;
	std::vector<uint32_t> lens_layers;          /* sorted unique layer indices in [0, n_layers) */
	std::vector<SteerOp>  steer_ops;            /* sorted by layer */
	bool                  disable_lookup  = false;
	uint64_t              steer_signature = 0u; /* 0 = unsteered; non-zero = isolated from prefix/KV caches */
	bool                  capture_prefill = false;

	bool has_intervention() const { return !steer_ops.empty() || disable_lookup; }
	bool isolates_prefix_cache() const { return steer_signature != 0u || has_intervention(); }
	bool active() const { return flags != kScopeCaptureNone || has_intervention() || capture_prefill; }
};

struct ScopeStepCapture {
	uint32_t              write_k       = 1u;
	std::vector<float>    writes;        /* [n_layers * write_k] */
	std::vector<float>    shares;        /* [n_layers] */

	uint32_t              read_k        = 0u;
	std::vector<float>    reads;         /* [n_layers * read_k] */

	uint32_t              n_moe_layers  = 0u;
	uint32_t              expert_k      = 0u;
	std::vector<uint16_t> expert_ids;    /* [n_moe_layers * expert_k] */
	std::vector<uint8_t>  expert_shares; /* [n_moe_layers * expert_k], 0..255 */

	std::vector<float>    lens_hidden;   /* [lens_layers.size() * residual_dim] */
	std::vector<uint8_t>  lens_captured; /* [lens_layers.size()], 1 when populated */
};

struct TokenLensRow {
	uint32_t layer = 0u;
	uint32_t top_k = 0u;
	int32_t  ids[10]{};
	uint8_t  prob_bytes[10]{}; /* clamp(round(-ln(p) * 20), 0, 254), 255 = absent */
};

struct ScopeTokenEvent {
	uint32_t                               index         = 0u;
	int32_t                                token_id      = -1;
	std::string                            text;
	float                                  prob          = 0.0f;
	float                                  entropy       = 0.0f;
	uint32_t                               n_layers      = 0u;
	std::vector<std::pair<int32_t, float>> alts; /* top-10 runners-up (prob, excluding sampled token) */
	std::vector<TokenLensRow>              lens_active;
	std::vector<TokenLensRow>              lens_logit;
	bool                                   lens_is_jlens = false;
	ScopeStepCapture                       step;
};

/* Validate concept / word vector name: [A-Za-z0-9._-], 1..128 chars, not "." or "..". */
inline bool is_valid_steer_name(std::string_view name)
{
	if (name.empty() || name.size() > 128u || name == "." || name == "..")
		return false;
	for (char c : name) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
				(c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
		if (!ok)
			return false;
	}
	return true;
}

/*
 * CPU reference oracle for residual-stream steering at layer `layer` and sequence
 * position `seq_pos`. For `hc_mult > 1`, applies identical removal projections and
 * additive shifts to every stream `0..hc_mult-1` in `[hc_mult, d_model]` layout.
 */
inline void apply_steer_ops_cpu(const std::vector<SteerOp> &ops,
				uint32_t layer,
				int64_t seq_pos,
				uint32_t d_model,
				uint32_t hc_mult,
				float *hidden_row)
{
	if (!hidden_row || d_model == 0u || ops.empty())
		return;
	const uint32_t mult = std::max<uint32_t>(1u, hc_mult);

	for (const auto &op : ops) {
		if (op.layer != layer)
			continue;
		if (op.only_at_pos >= 0 && op.only_at_pos != seq_pos)
			continue;

		const bool has_add = (op.add_vec.size() == d_model);
		for (uint32_t s = 0u; s < mult; s++) {
			float *row = hidden_row + static_cast<size_t>(s) * d_model;
			for (const auto &u : op.remove_basis) {
				if (u.size() != d_model)
					continue;
				double dot = 0.0;
				for (uint32_t i = 0u; i < d_model; i++)
					dot += static_cast<double>(row[i]) * static_cast<double>(u[i]);
				const float proj = static_cast<float>(dot);
				for (uint32_t i = 0u; i < d_model; i++)
					row[i] -= proj * u[i];
			}
			if (has_add) {
				for (uint32_t i = 0u; i < d_model; i++)
					row[i] += op.add_vec[i];
			}
		}
	}
}

} /* namespace cinder::scope */

#endif /* CINDER_ENGINE_SCOPE_TYPES_H */
