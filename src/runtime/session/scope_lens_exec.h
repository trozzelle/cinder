/*
 * Cinder Runtime: src/runtime/session/scope_lens_exec.h
 *
 * Backend-coupled logit/Jacobian lens projection step used by the runtime
 * scheduler during decode to collapse captured hidden states and project
 * them through the active ComputeBackend's ScopeCapability.
 */
#ifndef CINDER_RUNTIME_SESSION_SCOPE_LENS_EXEC_H
#define CINDER_RUNTIME_SESSION_SCOPE_LENS_EXEC_H

#include "core/scope_types.h"
#include "scope/store/scope_lens.h"

#include <cstdint>
#include <vector>

namespace cinder
{
class ComputeBackend;
}

namespace cinder::scope
{

/*
 * Collapse captured lens_hidden rows via ScopeCapability::collapse_hc_hidden(),
 * optionally transform via jlens, project to logits via
 * ScopeCapability::project_hidden_to_logits() in a single batched call, and populate
 * lens_active (and lens_logit when jlens is active).
 */
int compute_step_lens_rows(ComputeBackend &head_backend, uint32_t d_model, uint32_t residual_dim,
                           uint32_t vocab_size, const ScopePlan &plan,
                           const ScopeStepCapture &capture, const LoadedJlens *jlens,
                           std::vector<TokenLensRow> &lens_active,
                           std::vector<TokenLensRow> &lens_logit, bool &lens_is_jlens);

} /* namespace cinder::scope */

#endif /* CINDER_RUNTIME_SESSION_SCOPE_LENS_EXEC_H */
