/*
 * Cinder: backend/cpu/lora.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "formats/lora.h"
#include "quant/ggml_dequant.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
                                     std::string *err)
{
	if (layers_.empty() && !has_lm_head_ && !has_embed_) {
		if (err)
			*err = "cannot load LoRA adapter before loading a base model";
		return -EINVAL;
	}
	CpuLoraAdapter loaded;
	loaded.targets.reserve(adapter.tensors.size());
	for (const LoraTensor &t : adapter.tensors) {
		if (experts_only_)
			continue;
		if (t.key.target == LoraTarget::LmHead) {
			if (!has_head_ || !has_lm_head_)
				continue;
		} else {
			if (t.key.layer_idx < 0 ||
			    static_cast<uint32_t>(t.key.layer_idx) < layer_start_ ||
			    static_cast<uint32_t>(t.key.layer_idx) >= layer_end_) {
				continue;
			}
		}

		bool fused_qkv = false;
		bool fused_gu = false;
		bool fused_qkvz = false;
		if (t.key.layer_idx >= 0) {
			const CpuLayerWeights &lw =
				layers_[static_cast<size_t>(t.key.layer_idx) - layer_start_];
			fused_qkv = lw.attn_qkv_full.ndims >= 2u;
			fused_gu = lw.ffn_gate_up.ndims >= 2u;
			fused_qkvz = lw.has_fused_qkvz && lw.attn_qkvz.ndims >= 2u;
		}
		ResolvedLoraTarget resolved{};
		if (!resolve_lora_target_for_model(t, cfg_, fused_qkv, fused_gu, resolved, err,
		                                   fused_qkvz))
			return -EINVAL;

		const TensorView *base = find_loaded_base_weight(resolved.base_key);
		if (!base || base->ndims < 2u) {
			if (err) {
				*err = "LoRA target '" + t.canonical_name +
				       "' does not match a loaded projection on CPU "
				       "backend";
			}
			return -EINVAL;
		}
		if (t.rank == 0u || t.in_dim == 0u || t.out_dim == 0u ||
		    t.a_f16.size() != static_cast<size_t>(t.rank) * static_cast<size_t>(t.in_dim) ||
		    t.b_f16.size() !=
		            static_cast<size_t>(t.out_dim) * static_cast<size_t>(t.rank) ||
		    !std::isfinite(t.base_scale)) {
			if (err) {
				*err = "invalid LoRA payload dimensions or scale for '" +
				       t.canonical_name + "'";
			}
			return -EINVAL;
		}
		if (base->dims[0] != t.in_dim ||
		    static_cast<uint64_t>(resolved.out_offset) + resolved.out_dim > base->dims[1]) {
			if (err) {
				*err = "LoRA shape mismatch for '" + t.canonical_name +
				       "' (adapter in=" + std::to_string(t.in_dim) +
				       " out=" + std::to_string(t.out_dim) +
				       " off=" + std::to_string(resolved.out_offset) +
				       ", base in=" + std::to_string(base->dims[0]) +
				       " out=" + std::to_string(base->dims[1]) + ")";
			}
			return -EINVAL;
		}

		CpuLoraTarget ct;
		ct.base_weight = base;
		ct.base_key = resolved.base_key;
		ct.in_dim = t.in_dim;
		ct.out_dim = resolved.out_dim;
		ct.out_offset = resolved.out_offset;
		ct.rank = t.rank;
		ct.base_scale = t.base_scale;
		ct.a_f32.resize(t.a_f16.size());
		for (size_t i = 0u; i < t.a_f16.size(); i++)
			ct.a_f32[i] = f16_to_f32(t.a_f16[i]);
		ct.b_f32.resize(t.b_f16.size());
		for (size_t i = 0u; i < t.b_f16.size(); i++)
			ct.b_f32[i] = f16_to_f32(t.b_f16[i]);
		loaded.targets.push_back(std::move(ct));
	}

	lora_adapters_[adapter_id] = std::move(loaded);
	rebuild_active_lora_map();
	return 0;
}

void CpuRefBackend::unload_lora_adapter(uint32_t adapter_id)
{
	lora_adapters_.erase(adapter_id);
	active_lora_bindings_.erase(std::remove_if(active_lora_bindings_.begin(),
	                                           active_lora_bindings_.end(),
	                                           [adapter_id](const ActiveLoraBinding &b) {
							   return b.adapter_id == adapter_id;
						   }),
	                            active_lora_bindings_.end());
	rebuild_active_lora_map();
}

int CpuRefBackend::set_active_loras(const ActiveLoraBinding *bindings, size_t count)
{
	if (count > 0u && !bindings)
		return -EINVAL;
	std::vector<ActiveLoraBinding> next;
	next.reserve(count);
	for (size_t i = 0u; i < count; i++) {
		if (!std::isfinite(bindings[i].scale))
			return -EINVAL;
		if (lora_adapters_.find(bindings[i].adapter_id) == lora_adapters_.end())
			return -ENOENT;
		next.push_back(bindings[i]);
	}
	active_lora_bindings_ = std::move(next);
	rebuild_active_lora_map();
	return 0;
}

const TensorView *CpuRefBackend::find_loaded_base_weight(LoraSlotKey key) const
{
	if (key.target == LoraTarget::LmHead)
		return has_lm_head_ ? &lm_head_ : nullptr;
	if (key.layer_idx < 0 || static_cast<uint32_t>(key.layer_idx) < layer_start_ ||
	    static_cast<uint32_t>(key.layer_idx) >= layer_end_) {
		return nullptr;
	}
	const CpuLayerWeights &lw = layers_[static_cast<size_t>(key.layer_idx) - layer_start_];
	switch (key.target) {
	case LoraTarget::AttnQ:
		if (lw.attn_q.ndims >= 2u)
			return &lw.attn_q;
		return lw.mla_q.ndims >= 2u ? &lw.mla_q : nullptr;
	case LoraTarget::AttnK:
		return lw.attn_k.ndims >= 2u ? &lw.attn_k : nullptr;
	case LoraTarget::AttnV:
		return lw.attn_v.ndims >= 2u ? &lw.attn_v : nullptr;
	case LoraTarget::AttnO:
		return lw.attn_output.ndims >= 2u ? &lw.attn_output : nullptr;
	case LoraTarget::AttnQkv:
		if (lw.attn_qkv_full.ndims >= 2u)
			return &lw.attn_qkv_full;
		if (lw.has_fused_qkvz && lw.attn_qkvz.ndims >= 2u)
			return &lw.attn_qkvz;
		return lw.attn_qkv.ndims >= 2u ? &lw.attn_qkv : nullptr;

	case LoraTarget::AttnGate:
		return lw.attn_gate.ndims >= 2u ? &lw.attn_gate : nullptr;
	case LoraTarget::AttnQA:
		return lw.mla_q_a.ndims >= 2u ? &lw.mla_q_a : nullptr;
	case LoraTarget::AttnQB:
		return lw.mla_q_b.ndims >= 2u ? &lw.mla_q_b : nullptr;
	case LoraTarget::AttnKvAMqa:
		return lw.mla_kv_a.ndims >= 2u ? &lw.mla_kv_a : nullptr;
	case LoraTarget::FfnGate:
		return lw.ffn_gate.ndims >= 2u ? &lw.ffn_gate : nullptr;
	case LoraTarget::FfnUp:
		return lw.ffn_up.ndims >= 2u ? &lw.ffn_up : nullptr;
	case LoraTarget::FfnDown:
		return lw.ffn_down.ndims >= 2u ? &lw.ffn_down : nullptr;
	case LoraTarget::FfnGateUp:
		return lw.ffn_gate_up.ndims >= 2u ? &lw.ffn_gate_up : nullptr;
	case LoraTarget::SsmOut:
		return lw.ssm_out.ndims >= 2u ? &lw.ssm_out : nullptr;
	case LoraTarget::AttnQkvz:
	case LoraTarget::SsmBa:
	case LoraTarget::SsmBeta:
	case LoraTarget::SsmAlpha:
	case LoraTarget::AttnKvB:
	case LoraTarget::LmHead:
	case LoraTarget::Unknown:
		break;
	}
	return nullptr;
}

void CpuRefBackend::rebuild_active_lora_map()
{
	active_lora_by_weight_.clear();
	for (const ActiveLoraBinding &b : active_lora_bindings_) {
		if (b.scale == 0.0f)
			continue;
		auto it = lora_adapters_.find(b.adapter_id);
		if (it == lora_adapters_.end())
			continue;
		for (const CpuLoraTarget &ct : it->second.targets) {
			const float eff = ct.base_scale * b.scale;
			if (eff == 0.0f || !ct.base_weight)
				continue;
			active_lora_by_weight_[ct.base_weight].push_back({&ct, eff});
		}
	}
}

} /* namespace cinder::cpu_internal */
