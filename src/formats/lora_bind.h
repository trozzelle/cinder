/*
 * Cinder: formats/lora_bind.h
 *
 * Unified 4-quadrant LoRA projection binding resolver across split and fused
 * base weights and adapters (AttnQkv, FfnGateUp, AttnQkvz, SsmBa) with exact
 * per-layer geometry validation.
 */
#ifndef CINDER_FORMATS_LORA_BIND_H
#define CINDER_FORMATS_LORA_BIND_H

#include "core/model_config.h"
#include "formats/lora.h"

#include <cstdint>
#include <string>
#include <vector>

namespace cinder
{

struct LayerProjectionLayout {
	int32_t layer_idx = -1;
	uint32_t d_model = 0u;
	uint32_t q_dim = 0u; /* exact per-layer Q rows (2 * n_heads * head_dim when output-gated) */
	uint32_t kv_dim =
		0u; /* exact per-layer KV rows (n_kv_heads_for_layer * head_dim_for_layer) */
	uint32_t d_ff = 0u; /* exact per-layer d_ff_for_layer */
	uint32_t ssm_qkv_dim = 0u;
	uint32_t ssm_inner_dim = 0u;
	uint32_t ssm_val_heads = 0u;
	bool is_linear_attn = false;
	bool qkv_fused = false;
	bool gate_up_fused = false;
	bool qkvz_fused = false;
	bool ba_fused = false;
};

struct BoundLoraSlice {
	LoraSlotKey base_key{};
	uint32_t in_dim = 0u;
	uint32_t out_dim = 0u;
	uint32_t out_offset = 0u;   /* destination row offset in fused base output */
	uint32_t b_row_offset = 0u; /* source row offset in fused adapter B matrix */
};

/*
 * Populate exact per-layer geometry from `cfg` for `layer_idx` (or `layer_idx == -1`
 * for non-layer targets such as LmHead).
 */
LayerProjectionLayout make_layer_projection_layout(const ModelConfig &cfg, int32_t layer_idx,
                                                   bool qkv_fused = false,
                                                   bool gate_up_fused = false,
                                                   bool qkvz_fused = false, bool ba_fused = false);

/*
 * Resolve `t` against `layout` into 1..3 BoundLoraSlice entries covering all 4
 * (Split/Fused Base) x (Split/Fused Adapter) quadrants for AttnQkv, FfnGateUp,
 * AttnQkvz, and SsmBa.
 *
 * Returns 0 on success, -ENOTSUP for unsupported targets (e.g., LoraTarget::AttnKvB),
 * or -EINVAL on invalid payload dimensions, non-finite scale, layer mismatch, or
 * incomplete logical target coverage.
 */
[[nodiscard]] int resolve_lora_bindings_for_tensor(const LoraTensor &t,
                                                   const LayerProjectionLayout &layout,
                                                   std::vector<BoundLoraSlice> &out,
                                                   std::string *err = nullptr);

} /* namespace cinder */

#endif /* CINDER_FORMATS_LORA_BIND_H */
