/*
 * Cinder: engine/backend_capabilities.h
 *
 * Explicit optional capability interfaces exposed by ComputeBackend:
 *   - ScopeCapability: mechanistic interpretability capture/steering & logit projection
 *   - LoraCapability: runtime LoRA adapter upload, activation, and unloading
 *   - MoeCacheCapability: MoE expert cache telemetry and grouped-prefill sizing
 */
#ifndef CINDER_ENGINE_BACKEND_CAPABILITIES_H
#define CINDER_ENGINE_BACKEND_CAPABILITIES_H

#include "formats/lora.h"
#include "core/model_config.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace cinder
{

namespace scope
{
struct ScopePlan;
struct ScopeStepCapture;
} /* namespace scope */

/* Optional mechanistic interpretability capture & intervention capability (cinder::scope). */
class ScopeCapability
{
public:
	virtual ~ScopeCapability() = default;

	virtual void set_scope_context(const scope::ScopePlan *plan,
	                               scope::ScopeStepCapture *capture) = 0;
	virtual void set_scope_context_batched(const scope::ScopePlan *const *plans,
	                                       scope::ScopeStepCapture *const *captures,
	                                       uint32_t n_items) = 0;
	virtual int collapse_hc_hidden(const float *res_rows, uint32_t n_rows,
	                               float *d_model_out) = 0;
	virtual int project_hidden_to_logits(const float *d_model_rows, uint32_t n_rows,
	                                     float *logits_out) = 0;
};

/*
 * Optional runtime LoRA adapter lifecycle (format-agnostic over any quantized or
 * unquantized base weights). Adapters are uploaded once via load_lora_adapter(),
 * toggled/scaled per forward batch via set_active_loras() (empty = zero-overhead
 * fast path), and freed via unload_lora_adapter().
 */
class LoraCapability
{
public:
	virtual ~LoraCapability() = default;

	virtual int load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
	                              std::string *err = nullptr) = 0;
	virtual void unload_lora_adapter(uint32_t adapter_id) = 0;
	virtual int set_active_loras(const ActiveLoraBinding *bindings, size_t count) = 0;
};

/*
 * Optional MoE cache & grouped-MoE prefill capability:
 *   - max_grouped_moe_prefill_tokens(): largest prefill chunk whose token-grouped
 *     MoE launches stay inside fixed quantized scratch (0 = unbounded / not applicable).
 *   - moe_cache_stats(): live MoE expert-cache counters and VRAM footprint.
 */
class MoeCacheCapability
{
public:
	virtual ~MoeCacheCapability() = default;

	virtual uint32_t max_grouped_moe_prefill_tokens() const = 0;
	virtual MoeCacheStats moe_cache_stats() const = 0;
};

} /* namespace cinder */

#endif /* CINDER_ENGINE_BACKEND_CAPABILITIES_H */
