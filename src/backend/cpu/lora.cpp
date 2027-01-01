/*
 * Cinder: backend/cpu/lora.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "core/lora_types.h"
#include "core/model_config.h"
#include "formats/lora.h"
#include "formats/lora_bind.h"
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
	std::vector<BoundLoraSlice> slices;
	for (const LoraTensor &t : adapter.tensors) {
		const bool valid_layer_idx =
			(t.key.layer_idx >= 0 &&
		         static_cast<uint32_t>(t.key.layer_idx) < cfg_.n_layers);
		if (t.key.target == LoraTarget::LmHead) {
			if (experts_only_ || !has_head_ || !has_lm_head_)
				continue;
		} else if (t.key.target != LoraTarget::AttnKvB && valid_layer_idx &&
		           (experts_only_ ||
		            static_cast<uint32_t>(t.key.layer_idx) < layer_start_ ||
		            static_cast<uint32_t>(t.key.layer_idx) >= layer_end_)) {
			continue;
		}

		bool fused_qkv = false;
		bool fused_gu = false;
		bool fused_qkvz = false;
		bool fused_ba = false;
		const CpuLayerWeights *lw_ptr = nullptr;
		if (valid_layer_idx && static_cast<uint32_t>(t.key.layer_idx) >= layer_start_ &&
		    static_cast<uint32_t>(t.key.layer_idx) < layer_end_) {
			lw_ptr = &layers_[static_cast<size_t>(t.key.layer_idx) - layer_start_];
			fused_qkv = lw_ptr->attn_qkv_full.ndims >= 2u;
			fused_gu = lw_ptr->ffn_gate_up.ndims >= 2u;
			fused_qkvz = lw_ptr->has_fused_qkvz && lw_ptr->attn_qkvz.ndims >= 2u;
			fused_ba = lw_ptr->has_fused_ba && lw_ptr->ssm_ba.ndims >= 2u;
		}

		LayerProjectionLayout layout = make_layer_projection_layout(
			cfg_, t.key.layer_idx, fused_qkv, fused_gu, fused_qkvz, fused_ba);
		if (lw_ptr) {
			const uint32_t lid = static_cast<uint32_t>(t.key.layer_idx);
			if (!layout.is_linear_attn &&
			    cfg_.layer_kind(lid) == LayerKind::FullAttention &&
			    lw_ptr->mla_q.ndims < 2u) {
				if (fused_qkv &&
				    lw_ptr->attn_qkv_full.dims[1] > 2ull * layout.kv_dim &&
				    lw_ptr->attn_qkv_full.dims[1] - 2ull * layout.kv_dim <=
				            UINT32_MAX) {
					layout.q_dim = static_cast<uint32_t>(
						lw_ptr->attn_qkv_full.dims[1] -
						2ull * layout.kv_dim);
				} else if (!fused_qkv && lw_ptr->attn_q.ndims >= 2u &&
				           lw_ptr->attn_q.dims[1] <= UINT32_MAX) {
					layout.q_dim =
						static_cast<uint32_t>(lw_ptr->attn_q.dims[1]);
				}
			}
			if (fused_gu && lw_ptr->ffn_gate_up.dims[1] >= 2u &&
			    (lw_ptr->ffn_gate_up.dims[1] & 1u) == 0u &&
			    lw_ptr->ffn_gate_up.dims[1] / 2u <= UINT32_MAX) {
				layout.d_ff =
					static_cast<uint32_t>(lw_ptr->ffn_gate_up.dims[1] / 2u);
			} else if (!fused_gu && lw_ptr->ffn_up.ndims >= 2u &&
			           lw_ptr->ffn_up.dims[1] <= UINT32_MAX) {
				layout.d_ff = static_cast<uint32_t>(lw_ptr->ffn_up.dims[1]);
			} else if (!fused_gu && lw_ptr->ffn_gate.ndims >= 2u &&
			           lw_ptr->ffn_gate.dims[1] <= UINT32_MAX) {
				layout.d_ff = static_cast<uint32_t>(lw_ptr->ffn_gate.dims[1]);
			}
		}
		const int rrc = resolve_lora_bindings_for_tensor(t, layout, slices, err);
		if (rrc != 0)
			return rrc;

		for (const BoundLoraSlice &sl : slices) {
			const TensorView *base = find_loaded_base_weight(sl.base_key);
			if (!base || base->ndims < 2u) {
				if (err) {
					*err = "LoRA target '" + t.canonical_name +
					       "' does not match a loaded projection on CPU "
					       "backend";
				}
				return -EINVAL;
			}
			if (base->dims[0] != sl.in_dim ||
			    static_cast<uint64_t>(sl.out_offset) + sl.out_dim > base->dims[1] ||
			    static_cast<uint64_t>(sl.b_row_offset) + sl.out_dim > t.out_dim) {
				if (err) {
					*err = "LoRA shape mismatch for '" + t.canonical_name +
					       "' (adapter in=" + std::to_string(sl.in_dim) +
					       " out=" + std::to_string(sl.out_dim) +
					       " off=" + std::to_string(sl.out_offset) +
					       ", base in=" + std::to_string(base->dims[0]) +
					       " out=" + std::to_string(base->dims[1]) + ")";
				}
				return -EINVAL;
			}

			CpuLoraTarget ct;
			ct.base_weight = base;
			ct.base_key = sl.base_key;
			ct.in_dim = sl.in_dim;
			ct.out_dim = sl.out_dim;
			ct.out_offset = sl.out_offset;
			ct.rank = t.rank;
			ct.base_scale = t.base_scale;
			ct.a_f32.resize(t.a_f16.size());
			for (size_t i = 0u; i < t.a_f16.size(); i++)
				ct.a_f32[i] = f16_to_f32(t.a_f16[i]);
			const size_t b_start = static_cast<size_t>(sl.b_row_offset) * t.rank;
			const size_t b_count = static_cast<size_t>(sl.out_dim) * t.rank;
			ct.b_f32.resize(b_count);
			for (size_t i = 0u; i < b_count; i++)
				ct.b_f32[i] = f16_to_f32(t.b_f16[b_start + i]);
			loaded.targets.push_back(std::move(ct));
		}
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
		return lw.attn_qkv.ndims >= 2u ? &lw.attn_qkv : nullptr;
	case LoraTarget::AttnQkvz:
		return (lw.has_fused_qkvz && lw.attn_qkvz.ndims >= 2u) ? &lw.attn_qkvz : nullptr;
	case LoraTarget::SsmBa:
		return (lw.has_fused_ba && lw.ssm_ba.ndims >= 2u) ? &lw.ssm_ba : nullptr;
	case LoraTarget::SsmBeta:
		return lw.ssm_beta.ndims >= 2u ? &lw.ssm_beta : nullptr;
	case LoraTarget::SsmAlpha:
		return lw.ssm_alpha.ndims >= 2u ? &lw.ssm_alpha : nullptr;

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
