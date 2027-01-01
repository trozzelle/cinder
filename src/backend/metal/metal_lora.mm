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
#include "formats/lora_bind.h"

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
			const bool valid_layer_idx =
				(t.key.layer_idx >= 0 &&
			         static_cast<uint32_t>(t.key.layer_idx) < cfg_.n_layers);
			if (t.key.target == LoraTarget::LmHead) {
				if (experts_only_ || !has_head_ || !lm_head_.valid())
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
			const MetalLayerWeights *lw_ptr = nullptr;
			if (valid_layer_idx &&
			    static_cast<uint32_t>(t.key.layer_idx) >= layer_start_ &&
			    static_cast<uint32_t>(t.key.layer_idx) < layer_end_) {
				const size_t local_idx =
					static_cast<size_t>(t.key.layer_idx) - layer_start_;
				if (local_idx < layers_.size()) {
					lw_ptr = &layers_[local_idx];
					fused_qkv = lw_ptr->has_fused_qkv &&
					            lw_ptr->attn_qkv_full.valid();
					fused_gu = lw_ptr->has_ffn_gate_up &&
					           lw_ptr->ffn_gate_up.valid();
					fused_qkvz =
						lw_ptr->has_fused_qkvz && lw_ptr->attn_qkvz.valid();
					fused_ba = lw_ptr->has_fused_ba && lw_ptr->ssm_ba.valid();
				}
			}

			LayerProjectionLayout layout = make_layer_projection_layout(
				cfg_, t.key.layer_idx, fused_qkv, fused_gu, fused_qkvz, fused_ba);
			if (lw_ptr) {
				const uint32_t lid = static_cast<uint32_t>(t.key.layer_idx);
				if (!layout.is_linear_attn &&
				    cfg_.layer_kind(lid) == LayerKind::FullAttention &&
				    !lw_ptr->mla.present) {
					if (fused_qkv &&
					    static_cast<uint64_t>(lw_ptr->attn_qkv_full.R) >
					            2ull * layout.kv_dim) {
						layout.q_dim = static_cast<uint32_t>(
							static_cast<uint64_t>(
								lw_ptr->attn_qkv_full.R) -
							2ull * layout.kv_dim);
					} else if (!fused_qkv && lw_ptr->attn_q.valid()) {
						layout.q_dim = lw_ptr->attn_q.R;
					}
				}
				if (fused_gu && lw_ptr->ffn_gate_up.R >= 2u &&
				    (lw_ptr->ffn_gate_up.R & 1u) == 0u) {
					layout.d_ff = lw_ptr->ffn_gate_up.R / 2u;
				} else if (!fused_gu && lw_ptr->ffn_up.valid()) {
					layout.d_ff = lw_ptr->ffn_up.R;
				} else if (!fused_gu && lw_ptr->ffn_gate.valid()) {
					layout.d_ff = lw_ptr->ffn_gate.R;
				}
			}
			std::vector<BoundLoraSlice> slices;
			int rc = resolve_lora_bindings_for_tensor(t, layout, slices, err);
			if (rc != 0)
				return rc;
			if (slices.empty())
				continue;

			for (const BoundLoraSlice &sl : slices) {
				const MetalWeight *base = find_loaded_base_weight(sl.base_key);
				if (!base || !base->valid()) {
					if (err) {
						*err = "LoRA target '" + t.canonical_name +
						       "' does not match a loaded projection on "
						       "Metal backend";
					}
					return -EINVAL;
				}
				if (base->K != sl.in_dim ||
				    static_cast<uint64_t>(sl.out_offset) + sl.out_dim > base->R ||
				    static_cast<uint64_t>(sl.b_row_offset) + sl.out_dim >
				            t.out_dim) {
					if (err) {
						*err = "LoRA shape mismatch for '" +
						       t.canonical_name + "' (adapter in=" +
						       std::to_string(sl.in_dim) +
						       " out=" + std::to_string(sl.out_dim) +
						       " off=" + std::to_string(sl.out_offset) +
						       ", base in=" + std::to_string(base->K) +
						       " out=" + std::to_string(base->R) + ")";
					}
					return -EINVAL;
				}
			}

			id<MTLBuffer> shared_a =
				upload_raw_buf(t.a_f16.data(), t.a_f16.size() * sizeof(uint16_t));
			if (shared_a == nil) {
				if (err)
					*err = "failed to allocate Metal buffer for LoRA adapter";
				return -ENOMEM;
			}
			for (const BoundLoraSlice &sl : slices) {
				MetalLoraTarget mt;
				mt.base_key = sl.base_key;
				mt.in_dim = sl.in_dim;
				mt.out_dim = sl.out_dim;
				mt.out_offset = sl.out_offset;
				mt.rank = t.rank;
				mt.base_scale = t.base_scale;
				mt.a_buf = [shared_a retain];
				rt_.residency().track(mt.a_buf);
				mt.b_buf = upload_raw_buf(
					t.b_f16.data() +
						static_cast<size_t>(sl.b_row_offset) * t.rank,
					static_cast<size_t>(sl.out_dim) * t.rank *
						sizeof(uint16_t));
				if (mt.b_buf == nil) {
					rt_.residency().untrack(mt.a_buf);
					free_buf(shared_a);
					if (err)
						*err = "failed to allocate Metal buffer "
						       "for LoRA adapter";
					return -ENOMEM;
				}
				loaded.targets.push_back(std::move(mt));
			}
			free_buf(shared_a);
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
		return (lw.has_fused_qkvz && lw.attn_qkvz.valid()) ? &lw.attn_qkvz : nullptr;
	case LoraTarget::SsmBa:
		return (lw.has_fused_ba && lw.ssm_ba.valid()) ? &lw.ssm_ba : nullptr;
	case LoraTarget::SsmBeta:
		return lw.ssm_beta.valid() ? &lw.ssm_beta : nullptr;
	case LoraTarget::SsmAlpha:
		return lw.ssm_alpha.valid() ? &lw.ssm_alpha : nullptr;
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
		LoraTarget::FfnGateUp, LoraTarget::SsmOut,  LoraTarget::AttnQkvz,
		LoraTarget::SsmBa,     LoraTarget::SsmBeta, LoraTarget::SsmAlpha,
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
