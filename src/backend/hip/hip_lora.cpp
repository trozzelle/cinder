/*
 * Cinder: backend/hip/hip_lora.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/lora_types.h"
#include "core/model_config.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "backend/hip/hip_runtime.h"
#include "formats/lora.h"

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Runtime LoRA adapter lifecycle                                     */
/* ------------------------------------------------------------------ */

int HipBackend::load_lora_adapter(uint32_t adapter_id, const LoraAdapter &adapter, std::string *err)
{
	if (!rt_.ready()) {
		if (err)
			*err = std::string(spec_.tag) + ": backend is not initialized";
		return -ENODEV;
	}
	int rc = bind_thread();
	if (rc != 0)
		return rc;
	rc = resolve_lora_kernels(err);
	if (rc != 0)
		return rc;
	if (layers_.empty() && !has_head_ && !has_embed_) {
		if (err)
			*err = std::string(spec_.tag) + ": no model loaded";
		return -EINVAL;
	}

	HipLoraAdapter loaded;
	loaded.targets.reserve(adapter.tensors.size());
	struct AdapterGuard {
		HipBackend *self;
		HipLoraAdapter &a;
		bool committed = false;
		~AdapterGuard()
		{
			if (!committed)
				self->release_lora_adapter(a);
		}
	} guard{this, loaded};

	auto upload_target = [&](LoraSlotKey base_key, uint32_t in_dim, uint32_t out_dim,
	                         uint32_t out_offset, uint32_t rank, float base_scale,
	                         const uint16_t *a_ptr, size_t a_count, const uint16_t *b_ptr,
	                         size_t b_count, const std::string &canon_name) -> int {
		HipLoraTarget ht{};
		ht.base_key = base_key;
		ht.in_dim = in_dim;
		ht.out_dim = out_dim;
		ht.out_offset = out_offset;
		ht.rank = rank;
		ht.base_scale = base_scale;
		int up_rc = upload_raw_dev_rc(a_ptr, a_count * sizeof(uint16_t), ht.a_dev);
		if (up_rc != 0) {
			if (err) {
				*err = "failed to upload LoRA A matrix for '" + canon_name + "'";
			}
			return up_rc;
		}
		up_rc = upload_raw_dev_rc(b_ptr, b_count * sizeof(uint16_t), ht.b_dev);
		if (up_rc != 0) {
			free_dev(ht.a_dev);
			if (err) {
				*err = "failed to upload LoRA B matrix for '" + canon_name + "'";
			}
			return up_rc;
		}
		loaded.targets.push_back(ht);
		return 0;
	};

	for (const LoraTensor &t : adapter.tensors) {
		if (t.key.target == LoraTarget::LmHead) {
			if (!has_head_ || !lm_head_.valid())
				continue;
		} else {
			if (experts_only_ || t.key.layer_idx < 0 ||
			    static_cast<uint32_t>(t.key.layer_idx) < layer_start_ ||
			    static_cast<uint32_t>(t.key.layer_idx) >= layer_end_) {
				continue;
			}
		}

		const HipLayerWeights *layer_w = nullptr;
		bool fused_qkv = false;
		bool fused_gu = false;
		bool fused_qkvz = false;
		if (t.key.layer_idx >= 0) {
			layer_w = &layers_[static_cast<size_t>(t.key.layer_idx) - layer_start_];
			fused_qkv = layer_w->attn_qkv_full.valid();
			fused_gu = layer_w->ffn_gate_up.valid();
			fused_qkvz = layer_w->has_fused_qkvz && layer_w->attn_qkvz.valid();
		}
		ResolvedLoraTarget resolved{};
		if (!resolve_lora_target_for_model(t, cfg_, fused_qkv, fused_gu, resolved, err,
		                                   fused_qkvz))
			return -EINVAL;

		/* Bidirectional encoders (ModernBERT) split fused Wqkv at upload into attn_q/k/v. */
		if (t.key.target == LoraTarget::AttnQkv && layer_w &&
		    cfg_.layer_kind(static_cast<uint32_t>(t.key.layer_idx)) ==
		            LayerKind::FullAttention &&
		    !layer_w->attn_qkv_full.valid() && layer_w->attn_q.valid() &&
		    layer_w->attn_k.valid() && layer_w->attn_v.valid()) {
			if (t.rank == 0u || t.in_dim == 0u || t.out_dim == 0u ||
			    t.a_f16.size() != static_cast<size_t>(t.rank) * t.in_dim ||
			    t.b_f16.size() != static_cast<size_t>(t.out_dim) * t.rank) {
				if (err) {
					*err = "LoRA payload size mismatch for '" +
					       t.canonical_name + "'";
				}
				return -EINVAL;
			}
			const uint64_t split_out = static_cast<uint64_t>(layer_w->attn_q.R) +
			                           layer_w->attn_k.R + layer_w->attn_v.R;
			if (layer_w->attn_q.K != t.in_dim || layer_w->attn_k.K != t.in_dim ||
			    layer_w->attn_v.K != t.in_dim || t.out_dim != split_out) {
				if (err) {
					*err = "LoRA shape mismatch for split Wqkv '" +
					       t.canonical_name +
					       "' (adapter in=" + std::to_string(t.in_dim) +
					       " out=" + std::to_string(t.out_dim) +
					       ", base in=" + std::to_string(layer_w->attn_q.K) +
					       " out=" + std::to_string(split_out) + ")";
				}
				return -EINVAL;
			}
			if (!std::isfinite(t.base_scale)) {
				if (err) {
					*err = "LoRA base_scale is not finite for '" +
					       t.canonical_name + "'";
				}
				return -EINVAL;
			}
			const LoraTarget split_targets[3] = {
				LoraTarget::AttnQ,
				LoraTarget::AttnK,
				LoraTarget::AttnV,
			};
			const HipWeight *const split_weights[3] = {
				&layer_w->attn_q,
				&layer_w->attn_k,
				&layer_w->attn_v,
			};
			size_t row_off = 0u;
			for (int si = 0; si < 3; si++) {
				const uint32_t out_d = split_weights[si]->R;
				const size_t b_elems = static_cast<size_t>(out_d) * t.rank;
				rc = upload_target(LoraSlotKey{t.key.layer_idx, split_targets[si]},
				                   t.in_dim, out_d, 0u, t.rank, t.base_scale,
				                   t.a_f16.data(), t.a_f16.size(),
				                   t.b_f16.data() + row_off * t.rank, b_elems,
				                   t.canonical_name);
				if (rc != 0)
					return rc;
				row_off += out_d;
			}
			continue;
		}

		const HipWeight *base = find_loaded_base_weight(resolved.base_key);
		if (!base || !base->valid()) {
			if (err) {
				*err = "LoRA target '" + t.canonical_name +
				       "' does not match a loaded projection on HIP "
				       "backend";
			}
			return -EINVAL;
		}
		if (t.rank == 0u || t.in_dim == 0u || resolved.out_dim == 0u ||
		    t.a_f16.size() != static_cast<size_t>(t.rank) * t.in_dim ||
		    t.b_f16.size() != static_cast<size_t>(resolved.out_dim) * t.rank) {
			if (err) {
				*err = "LoRA payload size mismatch for '" + t.canonical_name + "'";
			}
			return -EINVAL;
		}
		if (base->K != t.in_dim ||
		    static_cast<uint64_t>(resolved.out_offset) + resolved.out_dim > base->R) {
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
		if (!std::isfinite(t.base_scale)) {
			if (err)
				*err = "LoRA base_scale is not finite for '" + t.canonical_name +
				       "'";
			return -EINVAL;
		}

		rc = upload_target(resolved.base_key, t.in_dim, resolved.out_dim,
		                   resolved.out_offset, t.rank, t.base_scale, t.a_f16.data(),
		                   t.a_f16.size(), t.b_f16.data(), t.b_f16.size(),
		                   t.canonical_name);
		if (rc != 0)
			return rc;
	}

	/* Pre-allocate scratch for the prospective active rank before mutating state. */
	uint32_t prospective_max_rank = 0u;
	for (const ActiveLoraBinding &b : active_lora_bindings_) {
		if (b.scale == 0.0f)
			continue;
		const std::vector<HipLoraTarget> *targets = nullptr;
		if (b.adapter_id == adapter_id) {
			targets = &loaded.targets;
		} else {
			auto ait = lora_adapters_.find(b.adapter_id);
			if (ait != lora_adapters_.end())
				targets = &ait->second.targets;
		}
		if (!targets)
			continue;
		for (const HipLoraTarget &lt : *targets) {
			if (lt.base_scale * b.scale != 0.0f && lt.rank > prospective_max_rank) {
				prospective_max_rank = lt.rank;
			}
		}
	}
	if (prospective_max_rank > 0u) {
		const size_t need_bytes =
			lora_tmp_bytes_for_rank(prospective_max_rank, scratch_tokens_);
		rc = ensure_lora_tmp_buf(need_bytes);
		if (rc != 0) {
			if (err)
				*err = "failed to allocate LoRA scratch buffer";
			return rc;
		}
	}

	invalidate_graphs();
	auto it = lora_adapters_.find(adapter_id);
	if (it != lora_adapters_.end()) {
		(void)sync();
		release_lora_adapter(it->second);
		it->second = std::move(loaded);
	} else {
		lora_adapters_[adapter_id] = std::move(loaded);
	}
	guard.committed = true;
	rebuild_active_lora_map();
	return 0;
}
void HipBackend::unload_lora_adapter(uint32_t adapter_id)
{
	auto it = lora_adapters_.find(adapter_id);
	const bool had_adapter = (it != lora_adapters_.end());
	const size_t prev_bindings = active_lora_bindings_.size();
	active_lora_bindings_.erase(std::remove_if(active_lora_bindings_.begin(),
	                                           active_lora_bindings_.end(),
	                                           [adapter_id](const ActiveLoraBinding &b) {
							   return b.adapter_id == adapter_id;
						   }),
	                            active_lora_bindings_.end());
	if (!had_adapter && active_lora_bindings_.size() == prev_bindings)
		return;
	if (rt_.ready())
		(void)bind_thread();
	invalidate_graphs();
	if (rt_.ready())
		(void)sync();
	if (had_adapter) {
		release_lora_adapter(it->second);
		lora_adapters_.erase(it);
	}
	rebuild_active_lora_map();
}
int HipBackend::set_active_loras(const ActiveLoraBinding *bindings, size_t count)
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
	bool unchanged = (next.size() == active_lora_bindings_.size());
	for (size_t i = 0u; unchanged && i < next.size(); i++) {
		if (next[i].adapter_id != active_lora_bindings_[i].adapter_id ||
		    next[i].scale != active_lora_bindings_[i].scale) {
			unchanged = false;
		}
	}
	if (unchanged)
		return 0;

	const int bind_rc = bind_thread();
	if (bind_rc != 0)
		return bind_rc;
	std::vector<ActiveLoraBinding> prev = std::move(active_lora_bindings_);
	active_lora_bindings_ = std::move(next);
	rebuild_active_lora_map();
	if (max_active_lora_rank_ > 0u) {
		const int rc = ensure_lora_tmp_for_scratch();
		if (rc != 0) {
			active_lora_bindings_ = std::move(prev);
			rebuild_active_lora_map();
			return rc;
		}
	}
	invalidate_graphs();
	return 0;
}
int HipBackend::resolve_lora_kernels(std::string *err)
{
	if (fn_lora_project_a_ && fn_lora_project_b_add_)
		return 0;
	if (!rt_.ready() || !rt_.module()) {
		if (err)
			*err = std::string(spec_.tag) + ": HIP module is not loaded";
		return -ENOTSUP;
	}
	hipFunction_t fn_a = nullptr;
	hipFunction_t fn_b = nullptr;
	if (rt_.get_function("lora_project_a_f16", &fn_a) != 0 || !fn_a) {
		if (err) {
			*err = std::string(spec_.tag) +
			       ": code object lacks 'lora_project_a_f16' (rebuild "
			       "r9700_ops.hsaco)";
		}
		return -ENOTSUP;
	}
	if (rt_.get_function("lora_project_b_add_f16", &fn_b) != 0 || !fn_b) {
		if (err) {
			*err = std::string(spec_.tag) +
			       ": code object lacks 'lora_project_b_add_f16' (rebuild "
			       "r9700_ops.hsaco)";
		}
		return -ENOTSUP;
	}
	fn_lora_project_a_ = fn_a;
	fn_lora_project_b_add_ = fn_b;
	return 0;
}
void HipBackend::release_lora_adapter(HipLoraAdapter &a)
{
	for (HipLoraTarget &t : a.targets) {
		free_dev(t.a_dev);
		free_dev(t.b_dev);
	}
	a.targets.clear();
}
void HipBackend::clear_lora_adapters()
{
	if (lora_adapters_.empty() && active_lora_bindings_.empty() &&
	    active_lora_by_key_.empty()) {
		max_active_lora_rank_ = 0u;
		return;
	}
	invalidate_graphs();
	if (rt_.ready())
		(void)sync();
	for (auto &kv : lora_adapters_)
		release_lora_adapter(kv.second);
	lora_adapters_.clear();
	active_lora_bindings_.clear();
	active_lora_by_key_.clear();
	max_active_lora_rank_ = 0u;
}
void HipBackend::tag_weight_lora_key(const HipWeight &w, LoraSlotKey key)
{
	if (w.valid() && key.valid())
		weight_lora_keys_[&w] = key;
}
void HipBackend::tag_model_lora_keys()
{
	weight_lora_keys_.clear();
	if (has_head_ && lm_head_.valid())
		tag_weight_lora_key(lm_head_, LoraSlotKey{-1, LoraTarget::LmHead});
	if (experts_only_)
		return;
	for (size_t i = 0u; i < layers_.size(); i++) {
		const int32_t l = static_cast<int32_t>(layer_start_ + i);
		const HipLayerWeights &lw = layers_[i];
		if (lw.attn_q.valid())
			tag_weight_lora_key(lw.attn_q, LoraSlotKey{l, LoraTarget::AttnQ});
		else
			tag_weight_lora_key(lw.mla_q, LoraSlotKey{l, LoraTarget::AttnQ});
		tag_weight_lora_key(lw.attn_k, LoraSlotKey{l, LoraTarget::AttnK});
		tag_weight_lora_key(lw.attn_v, LoraSlotKey{l, LoraTarget::AttnV});
		tag_weight_lora_key(lw.attn_output, LoraSlotKey{l, LoraTarget::AttnO});
		if (lw.attn_qkv_full.valid())
			tag_weight_lora_key(lw.attn_qkv_full, LoraSlotKey{l, LoraTarget::AttnQkv});
		else if (lw.has_fused_qkvz && lw.attn_qkvz.valid())
			tag_weight_lora_key(lw.attn_qkvz, LoraSlotKey{l, LoraTarget::AttnQkv});
		else
			tag_weight_lora_key(lw.attn_qkv, LoraSlotKey{l, LoraTarget::AttnQkv});
		tag_weight_lora_key(lw.attn_gate, LoraSlotKey{l, LoraTarget::AttnGate});
		tag_weight_lora_key(lw.mla_q_a, LoraSlotKey{l, LoraTarget::AttnQA});
		tag_weight_lora_key(lw.mla_q_b, LoraSlotKey{l, LoraTarget::AttnQB});
		tag_weight_lora_key(lw.mla_kv_a, LoraSlotKey{l, LoraTarget::AttnKvAMqa});
		tag_weight_lora_key(lw.ffn_gate, LoraSlotKey{l, LoraTarget::FfnGate});
		tag_weight_lora_key(lw.ffn_up, LoraSlotKey{l, LoraTarget::FfnUp});
		tag_weight_lora_key(lw.ffn_down, LoraSlotKey{l, LoraTarget::FfnDown});
		tag_weight_lora_key(lw.ffn_gate_up, LoraSlotKey{l, LoraTarget::FfnGateUp});
		tag_weight_lora_key(lw.ssm_out, LoraSlotKey{l, LoraTarget::SsmOut});
	}
}
const HipWeight *HipBackend::find_loaded_base_weight(LoraSlotKey key) const
{
	if (key.target == LoraTarget::LmHead)
		return (has_head_ && lm_head_.valid()) ? &lm_head_ : nullptr;
	if (experts_only_ || key.layer_idx < 0 ||
	    static_cast<uint32_t>(key.layer_idx) < layer_start_ ||
	    static_cast<uint32_t>(key.layer_idx) >= layer_end_) {
		return nullptr;
	}
	const HipLayerWeights &lw = layers_[static_cast<size_t>(key.layer_idx) - layer_start_];
	switch (key.target) {
	case LoraTarget::AttnQ:
		if (lw.attn_q.valid())
			return &lw.attn_q;
		return lw.mla_q.valid() ? &lw.mla_q : nullptr;
	case LoraTarget::AttnK:
		return lw.attn_k.valid() ? &lw.attn_k : nullptr;
	case LoraTarget::AttnV:
		return lw.attn_v.valid() ? &lw.attn_v : nullptr;
	case LoraTarget::AttnO:
		return lw.attn_output.valid() ? &lw.attn_output : nullptr;
	case LoraTarget::AttnQkv:
		if (lw.attn_qkv_full.valid())
			return &lw.attn_qkv_full;
		if (lw.has_fused_qkvz && lw.attn_qkvz.valid())
			return &lw.attn_qkvz;
		return lw.attn_qkv.valid() ? &lw.attn_qkv : nullptr;
	case LoraTarget::AttnGate:
		return lw.attn_gate.valid() ? &lw.attn_gate : nullptr;
	case LoraTarget::AttnQA:
		return lw.mla_q_a.valid() ? &lw.mla_q_a : nullptr;
	case LoraTarget::AttnQB:
		return lw.mla_q_b.valid() ? &lw.mla_q_b : nullptr;
	case LoraTarget::AttnKvAMqa:
		return lw.mla_kv_a.valid() ? &lw.mla_kv_a : nullptr;
	case LoraTarget::FfnGate:
		return lw.ffn_gate.valid() ? &lw.ffn_gate : nullptr;
	case LoraTarget::FfnUp:
		return lw.ffn_up.valid() ? &lw.ffn_up : nullptr;
	case LoraTarget::FfnDown:
		return lw.ffn_down.valid() ? &lw.ffn_down : nullptr;
	case LoraTarget::FfnGateUp:
		return lw.ffn_gate_up.valid() ? &lw.ffn_gate_up : nullptr;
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
void HipBackend::rebuild_active_lora_map()
{
	active_lora_by_key_.clear();
	max_active_lora_rank_ = 0u;
	for (const ActiveLoraBinding &b : active_lora_bindings_) {
		if (b.scale == 0.0f)
			continue;
		auto it = lora_adapters_.find(b.adapter_id);
		if (it == lora_adapters_.end())
			continue;
		for (const HipLoraTarget &lt : it->second.targets) {
			const float eff = lt.base_scale * b.scale;
			if (eff == 0.0f)
				continue;
			active_lora_by_key_[lt.base_key].push_back(ActiveHipLoraEntry{&lt, eff});
			if (lt.rank > max_active_lora_rank_)
				max_active_lora_rank_ = lt.rank;
		}
	}
}
bool HipBackend::has_active_lora_for_key(LoraSlotKey key) const
{
	return key.valid() && active_lora_by_key_.find(key) != active_lora_by_key_.end();
}
bool HipBackend::has_active_lora_for_weight(const HipWeight *w) const
{
	if (!w || active_lora_by_key_.empty())
		return false;
	auto kit = weight_lora_keys_.find(w);
	if (kit == weight_lora_keys_.end())
		return false;
	return active_lora_by_key_.find(kit->second) != active_lora_by_key_.end();
}
size_t HipBackend::lora_tmp_bytes_for_rank(uint32_t rank, uint32_t n_tokens)
{
	if (rank == 0u)
		return 0u;
	const uint32_t cap = std::min<uint32_t>(std::max<uint32_t>(128u, n_tokens), 65535u);
	return static_cast<size_t>(cap) * static_cast<size_t>(rank) * sizeof(float);
}
int HipBackend::ensure_lora_tmp_buf(size_t need_bytes) const
{
	if (need_bytes == 0u)
		return 0;
	if (lora_tmp_dev_ && lora_tmp_bytes_ >= need_bytes)
		return 0;
	auto *self = const_cast<HipBackend *>(this);
	void *new_buf = self->alloc_dev(need_bytes);
	if (!new_buf)
		return -ENOMEM;
	self->invalidate_graphs();
	const int rc = sync_impl();
	if (rc != 0) {
		self->free_dev(new_buf);
		return rc;
	}
	self->free_dev(self->lora_tmp_dev_);
	self->lora_tmp_dev_ = new_buf;
	self->lora_tmp_bytes_ = need_bytes;
	return 0;
}
int HipBackend::ensure_lora_tmp_for_scratch() const
{
	return ensure_lora_tmp_buf(lora_tmp_bytes_for_rank(max_active_lora_rank_, scratch_tokens_));
}
int HipBackend::apply_active_loras_for_weight(const void *x, uint32_t n_tokens, const HipWeight &w,
                                              void *y) const
{
	if (n_tokens == 0u || active_lora_by_key_.empty())
		return 0;
	auto kit = weight_lora_keys_.find(&w);
	if (kit == weight_lora_keys_.end())
		return 0;
	auto ait = active_lora_by_key_.find(kit->second);
	if (ait == active_lora_by_key_.end())
		return 0;

	for (const ActiveHipLoraEntry &entry : ait->second) {
		const HipLoraTarget &lt = *entry.target;
		if (!lt.a_dev || !lt.b_dev || lt.rank == 0u || lt.in_dim == 0u ||
		    lt.out_dim == 0u || entry.eff_scale == 0.0f)
			continue;
		const uint32_t chunk_max = std::min<uint32_t>(n_tokens, 65535u);
		const size_t need_bytes = static_cast<size_t>(chunk_max) *
		                          static_cast<size_t>(lt.rank) * sizeof(float);
		int rc = ensure_lora_tmp_buf(need_bytes);
		if (rc != 0)
			return rc;

		const uint32_t out_stride = w.R;
		for (uint32_t t0 = 0u; t0 < n_tokens; t0 += 65535u) {
			const uint32_t rows = std::min<uint32_t>(65535u, n_tokens - t0);
			const void *x_ptr = static_cast<const uint8_t *>(x) +
			                    static_cast<size_t>(t0) * lt.in_dim * sizeof(float);
			void *y_ptr = ptr_add_bytes(y, static_cast<size_t>(t0) * out_stride *
			                                       sizeof(float));
			const unsigned int gx_a = (lt.rank + 7u) >> 3;
			rc = launch(fn_lora_project_a_, gx_a, rows, 256u, 0u, x_ptr,
			            static_cast<const void *>(lt.a_dev), lora_tmp_dev_, lt.in_dim,
			            lt.rank, rows);
			if (rc != 0)
				return rc;
			const unsigned int gx_b = (lt.out_dim + 255u) >> 8;
			rc = launch(fn_lora_project_b_add_, gx_b, rows, 256u, 0u,
			            static_cast<const void *>(lora_tmp_dev_),
			            static_cast<const void *>(lt.b_dev), y_ptr, lt.rank, lt.out_dim,
			            out_stride, lt.out_offset, rows, entry.eff_scale);
			if (rc != 0)
				return rc;
		}
	}
	return 0;
}
int HipBackend::sidecar_apply_lm_head_lora_thunk(void *ctx, const void *x, uint32_t n_tokens,
                                                 void *y)
{
	const auto *self = static_cast<const HipBackend *>(ctx);
	if (self->active_lora_by_key_.empty() || !self->has_head_ || !self->lm_head_.valid())
		return 0;
	return self->apply_active_loras_for_weight(x, n_tokens, self->lm_head_, y);
}

} /* namespace cinder::hip_internal */
