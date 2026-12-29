/*
 * Cinder Runtime: src/runtime/session/scope_lens_exec.cpp
 *
 * Backend-coupled logit/Jacobian lens projection step decoupled from zero-GPU
 * src/scope/store/scope_lens.cpp so CLI and ScopeStore never pull GPU headers.
 */
#include "runtime/session/scope_lens_exec.h"

#include "backend/common/backend.h"

#include <cerrno>
#include <cstring>
#include <utility>
#include <vector>

namespace cinder::scope
{

int compute_step_lens_rows(ComputeBackend &head_backend, uint32_t d_model, uint32_t residual_dim,
                           uint32_t vocab_size, const ScopePlan &plan,
                           const ScopeStepCapture &capture, const LoadedJlens *jlens,
                           std::vector<TokenLensRow> &lens_active,
                           std::vector<TokenLensRow> &lens_logit, bool &lens_is_jlens)
{
	lens_active.clear();
	lens_logit.clear();
	lens_is_jlens = false;

	if ((plan.flags & kScopeCaptureLens) == 0u || plan.lens_layers.empty())
		return 0;
	if (d_model == 0u || residual_dim == 0u || vocab_size == 0u)
		return -EINVAL;
	if (capture.lens_captured.size() < plan.lens_layers.size() ||
	    capture.lens_hidden.size() <
	            plan.lens_layers.size() * static_cast<size_t>(residual_dim))
		return 0;

	std::vector<uint32_t> captured_layers;
	std::vector<float> packed_res;
	captured_layers.reserve(plan.lens_layers.size());
	for (size_t i = 0u; i < plan.lens_layers.size(); i++) {
		if (!capture.lens_captured[i])
			continue;
		captured_layers.push_back(plan.lens_layers[i]);
		const float *src =
			capture.lens_hidden.data() + i * static_cast<size_t>(residual_dim);
		packed_res.insert(packed_res.end(), src, src + residual_dim);
	}
	const uint32_t n_cap = static_cast<uint32_t>(captured_layers.size());
	if (n_cap == 0u)
		return 0;

	ScopeCapability *scope = head_backend.scope_capability();
	if (!scope)
		return -ENOTSUP;

	std::vector<float> collapsed(static_cast<size_t>(n_cap) * d_model);
	int rc = scope->collapse_hc_hidden(packed_res.data(), n_cap, collapsed.data());
	if (rc != 0)
		return rc;

	bool use_jlens = (jlens != nullptr && jlens->loaded() && jlens->d_model == d_model);
	if (use_jlens) {
		for (uint32_t layer : captured_layers) {
			if (layer >= jlens->n_layers) {
				use_jlens = false;
				break;
			}
		}
	}
	const uint32_t proj_rows = use_jlens ? (2u * n_cap) : n_cap;
	std::vector<float> proj_in;
	if (use_jlens) {
		proj_in.resize(static_cast<size_t>(proj_rows) * d_model);
		std::memcpy(proj_in.data(), collapsed.data(), collapsed.size() * sizeof(float));
		for (uint32_t i = 0u; i < n_cap; i++) {
			apply_jlens_row(*jlens, captured_layers[i],
			                collapsed.data() + static_cast<size_t>(i) * d_model,
			                proj_in.data() + static_cast<size_t>(n_cap + i) * d_model);
		}
	} else {
		proj_in = std::move(collapsed);
	}

	std::vector<float> logits(static_cast<size_t>(proj_rows) * vocab_size);
	rc = scope->project_hidden_to_logits(proj_in.data(), proj_rows, logits.data());
	if (rc != 0)
		return rc;

	if (use_jlens) {
		lens_is_jlens = true;
		lens_logit.resize(n_cap);
		lens_active.resize(n_cap);
		for (uint32_t i = 0u; i < n_cap; i++) {
			extract_top10_lens_row(captured_layers[i],
			                       logits.data() + static_cast<size_t>(i) * vocab_size,
			                       vocab_size, lens_logit[i]);
			extract_top10_lens_row(captured_layers[i],
			                       logits.data() +
			                               static_cast<size_t>(n_cap + i) * vocab_size,
			                       vocab_size, lens_active[i]);
		}
	} else {
		lens_is_jlens = false;
		lens_active.resize(n_cap);
		for (uint32_t i = 0u; i < n_cap; i++) {
			extract_top10_lens_row(captured_layers[i],
			                       logits.data() + static_cast<size_t>(i) * vocab_size,
			                       vocab_size, lens_active[i]);
		}
	}
	return 0;
}

} /* namespace cinder::scope */
