/*
 * Cinder: backend/metal/metal_lora.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "core/model_config.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "core/lora_types.h"
#include "formats/lora.h"

namespace cinder::metal_internal
{

int MetalBackend::load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter,
                                    std::string *err)
{
	if (device_ == nil) {
		if (err)
			*err = "Metal device not initialized";
		return -ENODEV;
	}
	if (layers_.empty() && !has_head_ && !has_embed_) {
		if (err)
			*err = "cannot load LoRA adapter before loading a base model";
		return -EINVAL;
	}

	MetalLoraAdapter loaded;
	loaded.targets.reserve(adapter.tensors.size());
	struct LoraGuard {
		MetalBackend *self;
		MetalLoraAdapter &ad;
		bool active = true;
		~LoraGuard()
		{
			if (active)
				self->free_lora_adapter(ad);
		}
	} lora_guard{this, loaded};
	@autoreleasepool {
		for (const LoraTensor &t : adapter.tensors) {
			if (experts_only_)
				continue;
			if (t.key.target == LoraTarget::LmHead) {
				if (!has_head_ || !lm_head_.valid())
					continue;
			} else {
				if (t.key.layer_idx < 0 ||
				    static_cast<uint32_t>(t.key.layer_idx) < layer_start_ ||
				    static_cast<uint32_t>(t.key.layer_idx) >= layer_end_) {
					continue;
				}
			}
			if (t.rank == 0u || t.in_dim == 0u || t.out_dim == 0u ||
			    !std::isfinite(t.base_scale) ||
			    t.a_f16.size() != static_cast<size_t>(t.rank) * t.in_dim ||
			    t.b_f16.size() != static_cast<size_t>(t.out_dim) * t.rank) {
				if (err) {
					*err = "invalid LoRA tensor dimensions or payload "
					       "for '" +
					       t.canonical_name + "'";
				}
				return -EINVAL;
			}

			bool fused_qkv = false;
			bool fused_gu = false;
			bool fused_qkvz = false;
			bool split_qkv = false;
			if (t.key.layer_idx >= 0) {
				const size_t local_idx =
					static_cast<size_t>(t.key.layer_idx) - layer_start_;
				if (local_idx >= layers_.size())
					continue;
				const MetalLayerWeights &lw = layers_[local_idx];
				fused_qkv = lw.has_fused_qkv && lw.attn_qkv_full.valid();
				fused_gu = lw.has_ffn_gate_up && lw.ffn_gate_up.valid();
				fused_qkvz = lw.has_fused_qkvz && lw.attn_qkvz.valid();
				split_qkv = lw.split_fused_qkv;
			}

			ResolvedLoraTarget resolved{};
			if (!resolve_lora_target_for_model(t, cfg_, fused_qkv, fused_gu, resolved,
			                                   err, fused_qkvz))
				return -EINVAL;

			if (t.key.target == LoraTarget::AttnQkv && split_qkv) {
				const MetalLayerWeights &lw =
					layers_[static_cast<size_t>(t.key.layer_idx) -
				                layer_start_];
				if (!lw.attn_q.valid() || !lw.attn_k.valid() ||
				    !lw.attn_v.valid()) {
					if (err) {
						*err = "LoRA target '" + t.canonical_name +
						       "' does not match a loaded "
						       "projection on Metal backend";
					}
					return -EINVAL;
				}
				const uint64_t expected_out = static_cast<uint64_t>(lw.attn_q.R) +
				                              lw.attn_k.R + lw.attn_v.R;
				if (lw.attn_q.K != t.in_dim || lw.attn_k.K != t.in_dim ||
				    lw.attn_v.K != t.in_dim || expected_out != t.out_dim) {
					if (err) {
						*err = "LoRA shape mismatch for '" +
						       t.canonical_name +
						       "' (adapter in=" + std::to_string(t.in_dim) +
						       " out=" + std::to_string(t.out_dim) +
						       ", base in=" + std::to_string(lw.attn_q.K) +
						       " out=" + std::to_string(expected_out) + ")";
					}
					return -EINVAL;
				}
				id<MTLBuffer> shared_a = upload_raw_buf(
					t.a_f16.data(), t.a_f16.size() * sizeof(uint16_t));
				if (shared_a == nil) {
					if (err)
						*err = "failed to allocate Metal buffer "
						       "for LoRA adapter";
					return -ENOMEM;
				}
				struct SplitSlice {
					LoraTarget target;
					uint32_t row_off;
					uint32_t out_dim;
				};
				const SplitSlice slices[3] = {
					{LoraTarget::AttnQ, 0u, lw.attn_q.R},
					{LoraTarget::AttnK, lw.attn_q.R, lw.attn_k.R},
					{LoraTarget::AttnV, lw.attn_q.R + lw.attn_k.R, lw.attn_v.R},
				};
				for (const SplitSlice &sl : slices) {
					MetalLoraTarget mt;
					mt.base_key = LoraSlotKey{t.key.layer_idx, sl.target};
					mt.in_dim = t.in_dim;
					mt.out_dim = sl.out_dim;
					mt.out_offset = 0u;
					mt.rank = t.rank;
					mt.base_scale = t.base_scale;
					mt.a_buf = [shared_a retain];
					rt_.residency().track(mt.a_buf);
					mt.b_buf = upload_raw_buf(
						t.b_f16.data() +
							static_cast<size_t>(sl.row_off) * t.rank,
						static_cast<size_t>(sl.out_dim) * t.rank *
							sizeof(uint16_t));
					if (mt.b_buf == nil) {
						free_buf(mt.a_buf);
						free_buf(shared_a);
						if (err)
							*err = "failed to allocate Metal "
							       "buffer for LoRA adapter";
						return -ENOMEM;
					}
					loaded.targets.push_back(std::move(mt));
				}
				free_buf(shared_a);
				continue;
			}

			const MetalWeight *base = find_loaded_base_weight(resolved.base_key);
			if (!base || !base->valid()) {
				if (err) {
					*err = "LoRA target '" + t.canonical_name +
					       "' does not match a loaded projection on "
					       "Metal backend";
				}
				return -EINVAL;
			}
			if (base->K != t.in_dim ||
			    static_cast<uint64_t>(resolved.out_offset) + resolved.out_dim >
			            base->R) {
				if (err) {
					*err = "LoRA shape mismatch for '" + t.canonical_name +
					       "' (adapter in=" + std::to_string(t.in_dim) +
					       " out=" + std::to_string(t.out_dim) +
					       " off=" + std::to_string(resolved.out_offset) +
					       ", base in=" + std::to_string(base->K) +
					       " out=" + std::to_string(base->R) + ")";
				}
				return -EINVAL;
			}

			MetalLoraTarget mt;
			mt.base_key = resolved.base_key;
			mt.in_dim = t.in_dim;
			mt.out_dim = resolved.out_dim;
			mt.out_offset = resolved.out_offset;
			mt.rank = t.rank;
			mt.base_scale = t.base_scale;
			mt.a_buf =
				upload_raw_buf(t.a_f16.data(), t.a_f16.size() * sizeof(uint16_t));
			mt.b_buf =
				upload_raw_buf(t.b_f16.data(), t.b_f16.size() * sizeof(uint16_t));
			if (mt.a_buf == nil || mt.b_buf == nil) {
				free_buf(mt.a_buf);
				free_buf(mt.b_buf);
				if (err)
					*err = "failed to allocate Metal buffer for LoRA "
					       "adapter";
				return -ENOMEM;
			}
			loaded.targets.push_back(std::move(mt));
		}
	}

	auto old_it = lora_adapters_.find(adapter_id);
	if (old_it != lora_adapters_.end()) {
		free_lora_adapter(old_it->second);
		lora_adapters_.erase(old_it);
	}
	lora_adapters_[adapter_id] = std::move(loaded);
	lora_guard.active = false;
	rebuild_active_lora_map();
	if (!active_lora_by_key_.empty()) {
		const uint32_t cap = std::max<uint32_t>(scratch_tokens_, 128u);
		int rc = ensure_lora_tmp_buf(cap);
		if (rc != 0)
			return rc;
	}
	rt_.residency().commit_if_dirty();
	return 0;
}

void MetalBackend::unload_lora_adapter(uint32_t adapter_id)
{
	auto it = lora_adapters_.find(adapter_id);
	if (it != lora_adapters_.end()) {
		free_lora_adapter(it->second);
		lora_adapters_.erase(it);
	}
	active_lora_bindings_.erase(std::remove_if(active_lora_bindings_.begin(),
	                                           active_lora_bindings_.end(),
	                                           [adapter_id](const ActiveLoraBinding &b) {
							   return b.adapter_id == adapter_id;
						   }),
	                            active_lora_bindings_.end());
	rebuild_active_lora_map();
}

int MetalBackend::set_active_loras(const ActiveLoraBinding *bindings, size_t count)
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
	if (!active_lora_by_key_.empty()) {
		const uint32_t cap = std::max<uint32_t>(scratch_tokens_, 128u);
		int rc = ensure_lora_tmp_buf(cap);
		if (rc != 0)
			return rc;
	}
	return 0;
}

const MetalWeight *MetalBackend::find_loaded_base_weight(LoraSlotKey key) const
{
	if (experts_only_)
		return nullptr;
	if (key.target == LoraTarget::LmHead)
		return (has_head_ && lm_head_.valid()) ? &lm_head_ : nullptr;
	if (key.layer_idx < 0 || static_cast<uint32_t>(key.layer_idx) < layer_start_ ||
	    static_cast<uint32_t>(key.layer_idx) >= layer_end_) {
		return nullptr;
	}
	const size_t local_idx = static_cast<size_t>(key.layer_idx) - layer_start_;
	if (local_idx >= layers_.size())
		return nullptr;
	const MetalLayerWeights &lw = layers_[local_idx];
	switch (key.target) {
	case LoraTarget::AttnQ:
		if (lw.mla.present)
			return (!lw.mla.has_q_lora && lw.mla.q.valid()) ? &lw.mla.q : nullptr;
		return lw.attn_q.valid() ? &lw.attn_q : nullptr;
	case LoraTarget::AttnK:
		return lw.attn_k.valid() ? &lw.attn_k : nullptr;
	case LoraTarget::AttnV:
		return lw.attn_v.valid() ? &lw.attn_v : nullptr;
	case LoraTarget::AttnO:
		return lw.attn_output.valid() ? &lw.attn_output : nullptr;
	case LoraTarget::AttnQkv:
		if (lw.has_fused_qkv && lw.attn_qkv_full.valid())
			return &lw.attn_qkv_full;
		if (lw.has_fused_qkvz && lw.attn_qkvz.valid())
			return &lw.attn_qkvz;
		return lw.attn_qkv.valid() ? &lw.attn_qkv : nullptr;

	case LoraTarget::AttnGate:
		return lw.attn_gate.valid() ? &lw.attn_gate : nullptr;
	case LoraTarget::AttnQA:
		return (lw.mla.present && lw.mla.has_q_lora && lw.mla.q_a.valid()) ? &lw.mla.q_a
		                                                                   : nullptr;
	case LoraTarget::AttnQB:
		return (lw.mla.present && lw.mla.has_q_lora && lw.mla.q_b.valid()) ? &lw.mla.q_b
		                                                                   : nullptr;
	case LoraTarget::AttnKvAMqa:
		return (lw.mla.present && lw.mla.kv_a.valid()) ? &lw.mla.kv_a : nullptr;
	case LoraTarget::FfnGate:
		return lw.ffn_gate.valid() ? &lw.ffn_gate : nullptr;
	case LoraTarget::FfnUp:
		return lw.ffn_up.valid() ? &lw.ffn_up : nullptr;
	case LoraTarget::FfnDown:
		return lw.ffn_down.valid() ? &lw.ffn_down : nullptr;
	case LoraTarget::FfnGateUp:
		return (lw.has_ffn_gate_up && lw.ffn_gate_up.valid()) ? &lw.ffn_gate_up : nullptr;
	case LoraTarget::SsmOut:
		return lw.ssm_out.valid() ? &lw.ssm_out : nullptr;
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

void MetalBackend::rebuild_weight_slot_keys()
{
	weight_slot_keys_.clear();
	if (experts_only_)
		return;
	static constexpr LoraTarget kLayerTargets[] = {
		LoraTarget::AttnQ,     LoraTarget::AttnK,   LoraTarget::AttnV,
		LoraTarget::AttnO,     LoraTarget::AttnQkv, LoraTarget::AttnGate,
		LoraTarget::AttnQA,    LoraTarget::AttnQB,  LoraTarget::AttnKvAMqa,
		LoraTarget::FfnGate,   LoraTarget::FfnUp,   LoraTarget::FfnDown,
		LoraTarget::FfnGateUp, LoraTarget::SsmOut,
	};
	if (has_head_ && lm_head_.valid())
		weight_slot_keys_[&lm_head_] = LoraSlotKey{-1, LoraTarget::LmHead};
	for (size_t i = 0u; i < layers_.size(); i++) {
		const int32_t lid = static_cast<int32_t>(layer_start_ + i);
		for (LoraTarget t : kLayerTargets) {
			const LoraSlotKey key{lid, t};
			const MetalWeight *w = find_loaded_base_weight(key);
			if (w != nullptr)
				weight_slot_keys_[w] = key;
		}
	}
}

void MetalBackend::rebuild_active_lora_map()
{
	active_lora_by_key_.clear();
	max_active_lora_rank_ = 0u;
	for (const ActiveLoraBinding &b : active_lora_bindings_) {
		if (b.scale == 0.0f)
			continue;
		auto it = lora_adapters_.find(b.adapter_id);
		if (it == lora_adapters_.end())
			continue;
		for (const MetalLoraTarget &mt : it->second.targets) {
			const float eff = mt.base_scale * b.scale;
			if (eff == 0.0f)
				continue;
			active_lora_by_key_[mt.base_key].push_back({&mt, eff});
			max_active_lora_rank_ = std::max(max_active_lora_rank_, mt.rank);
		}
	}
}

bool MetalBackend::has_active_lora_for_key(const LoraSlotKey &key) const
{
	const auto it = active_lora_by_key_.find(key);
	return it != active_lora_by_key_.end() && !it->second.empty();
}

void MetalBackend::free_lora_adapter(MetalLoraAdapter &ad)
{
	for (MetalLoraTarget &mt : ad.targets) {
		rt_.residency().untrack(mt.a_buf);
		rt_.residency().untrack(mt.b_buf);
		mt.release();
	}
	ad.targets.clear();
}

void MetalBackend::clear_lora_adapters()
{
	for (auto &kv : lora_adapters_)
		free_lora_adapter(kv.second);
	lora_adapters_.clear();
	active_lora_bindings_.clear();
	active_lora_by_key_.clear();
	weight_slot_keys_.clear();
	max_active_lora_rank_ = 0u;
}

} /* namespace cinder::metal_internal */
