#include "runtime/scheduler/internal/scheduler_impl.h"
#include "formats/lora.h"
#include "runtime/cache/prefix_disk_store.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace cinder
{
using namespace scheduler_internal;

std::string DualGpuEngine::vision_device_name() const
{
	return vision_backend_ ? vision_backend_->device_name() : std::string();
}

size_t DualGpuEngine::vision_memory_bytes() const
{
	return vision_backend_ ? vision_backend_->memory_bytes() : 0u;
}

VisionEmbedCacheStats DualGpuEngine::vision_embed_cache_stats() const
{
	return vision_embed_cache_ ? vision_embed_cache_->stats() : VisionEmbedCacheStats{};
}

std::string DualGpuEngine::audio_vlm_device_name() const
{
	return audio_vlm_backend_ ? audio_vlm_backend_->device_name() : std::string();
}

size_t DualGpuEngine::audio_vlm_memory_bytes() const
{
	return audio_vlm_backend_ ? audio_vlm_backend_->memory_bytes() : 0u;
}

AudioEmbedCacheStats DualGpuEngine::audio_embed_cache_stats() const
{
	return audio_embed_cache_ ? audio_embed_cache_->stats() : AudioEmbedCacheStats{};
}

PrefixCacheStats DualGpuEngine::prefix_cache_stats() const
{
	return prefix_cache_ ? prefix_cache_->stats() : PrefixCacheStats{};
}

void DualGpuEngine::clear_prefix_cache()
{
	if (prefix_cache_)
		prefix_cache_->clear();
	if (!exec_has_work()) {
		if (primary_ && primary_->bind_thread() == 0)
			primary_->reset_state();
		if (secondary_ && secondary_->bind_thread() == 0)
			secondary_->reset_state();
		refresh_kv_pool_stats();
	}
}

void DualGpuEngine::set_active_jlens(std::shared_ptr<const scope::LoadedJlens> jlens)
{
	std::lock_guard<std::mutex> lk(jlens_mu_);
	active_jlens_ = std::move(jlens);
}

std::shared_ptr<const scope::LoadedJlens> DualGpuEngine::active_jlens() const
{
	std::lock_guard<std::mutex> lk(jlens_mu_);
	return active_jlens_;
}

uint32_t DualGpuEngine::compute_effective_kv_seq_limit() const
{
	if (cfg_.is_bidirectional())
		return (cfg_.max_seq_len > 0u) ? std::min(opts_.context_len, cfg_.max_seq_len)
		                               : opts_.context_len;
	uint32_t min_total = 0u;
	if (primary_) {
		const KvPoolStats ps = primary_->kv_pool_stats();
		const uint32_t cap = std::max(ps.total_blocks, ps.max_blocks);
		if (cap > 0u)
			min_total = cap;
	}
	if ((opts_.mode == ExecMode::LayerSplit || opts_.mode == ExecMode::PrefillDecode ||
	     opts_.mode == ExecMode::PrefillAccel ||
	     (opts_.mode == ExecMode::Speculative && opts_.draft_mode == DraftMode::External)) &&
	    secondary_) {
		const KvPoolStats ss = secondary_->kv_pool_stats();
		const uint32_t cap = std::max(ss.total_blocks, ss.max_blocks);
		if (cap > 0u)
			min_total = (min_total > 0u) ? std::min(min_total, cap) : cap;
	}
	if (min_total == 0u)
		return opts_.context_len;
	const uint64_t pool_toks = static_cast<uint64_t>(min_total) * kKvBlockSize;
	return static_cast<uint32_t>(std::min<uint64_t>(opts_.context_len, pool_toks));
}

void DualGpuEngine::refresh_kv_pool_stats()
{
	const KvHolderSet kvh =
		resolve_kv_holders(opts_.mode, opts_.draft_mode, primary_.get(), secondary_.get());
	KvPoolStats st{};
	if (kvh.decode_owner) {
		st = kvh.decode_owner->kv_pool_stats();
		if (st.total_blocks == 0u && kvh.dual_layer_split && secondary_) {
			KvPoolStats sec = secondary_->kv_pool_stats();
			if (sec.total_blocks > 0u)
				st = sec;
		}
	}
	MoeCacheStats mcs{};
	auto merge_moe = [&](const MoeCacheStats &s) {
		if (!s.enabled)
			return;
		if (!mcs.enabled) {
			mcs = s;
			return;
		}
		mcs.cache_vram_bytes += s.cache_vram_bytes;
		mcs.hits += s.hits;
		mcs.misses += s.misses;
		mcs.evictions += s.evictions;
		mcs.cpu_cold_evals += s.cpu_cold_evals;
		mcs.stream_bytes += s.stream_bytes;
		mcs.waves_total += s.waves_total;
		if (opts_.mode == ExecMode::ExpertSplit) {
			mcs.total_local_experts += s.total_local_experts;
			mcs.slots_per_layer += s.slots_per_layer;
			mcs.n_cached_layers = std::max(mcs.n_cached_layers, s.n_cached_layers);
		} else {
			mcs.n_cached_layers += s.n_cached_layers;
			mcs.slots_per_layer = std::min(mcs.slots_per_layer, s.slots_per_layer);
		}
	};
	if (primary_) {
		if (const auto *mc = primary_->moe_cache_capability())
			merge_moe(mc->moe_cache_stats());
	}
	if (secondary_) {
		if (const auto *mc = secondary_->moe_cache_capability())
			merge_moe(mc->moe_cache_stats());
	}

	std::lock_guard<std::mutex> lk(kv_stats_mu_);
	cached_kv_stats_ = st;
	cached_moe_cache_stats_ = mcs;
}

KvPoolRuntimeStats DualGpuEngine::kv_pool_stats() const
{
	KvPoolRuntimeStats out{};
	{
		std::lock_guard<std::mutex> lk(kv_stats_mu_);
		out.pool = cached_kv_stats_;
	}
	out.preemptions = exec_preemptions_total();
	return out;
}

KvSwapStats DualGpuEngine::kv_swap_stats() const
{
	return kv_swap_store_ ? kv_swap_store_->stats() : KvSwapStats{};
}

MoeCacheStats DualGpuEngine::moe_cache_stats() const
{
	std::lock_guard<std::mutex> lk(kv_stats_mu_);
	return cached_moe_cache_stats_;
}

LayerSplitPipeStats DualGpuEngine::layer_split_pipe_stats() const
{
	std::lock_guard<std::mutex> lk(kv_stats_mu_);
	return cached_ls_pipe_stats_;
}

int DualGpuEngine::load_lora(const std::string &name, const std::string &path, float default_scale,
                             bool default_active, std::string *err)
{
	if (!primary_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	if (exec_pd_active()) {
		set_err(err, "cannot load LoRA adapter while disaggregated prefill is active");
		return -EBUSY;
	}
	if (name.empty() || name.size() > 128u || name[0] == '-' || name == "." || name == "..") {
		set_err(err, "invalid LoRA adapter name '" + name + "'");
		return -EINVAL;
	}
	for (unsigned char c : name) {
		if (!(std::isalnum(c) || c == '_' || c == '-' || c == '.')) {
			set_err(err, "invalid LoRA adapter name '" + name + "'");
			return -EINVAL;
		}
	}
	if (!std::isfinite(default_scale)) {
		set_err(err, "LoRA scale must be finite");
		return -EINVAL;
	}

	/* Ensure no active/draining entry shares the same name before loading weights. */
	uint32_t new_id = 0u;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		for (const RegisteredLora &r : lora_registry_) {
			if (r.name == name) {
				set_err(err, "LoRA adapter '" + name + "' is already loaded");
				return -EEXIST;
			}
		}
		new_id = next_lora_id_++;
		if (new_id == 0u)
			new_id = next_lora_id_++;
	}

	LoraAdapter adapter;
	int rc = load_lora_adapter(path, &cfg_, adapter, err);
	if (rc != 0)
		return rc;

	const bool load_secondary = (secondary_ != nullptr && opts_.mode != ExecMode::Speculative);
	LoraCapability *pri_lora = primary_->lora_capability();
	if (!pri_lora) {
		set_err(err, "runtime LoRA adapters are not supported on primary backend");
		return -ENOTSUP;
	}
	LoraCapability *sec_lora = load_secondary ? secondary_->lora_capability() : nullptr;
	if (load_secondary && !sec_lora) {
		set_err(err, "runtime LoRA adapters are not supported on secondary backend");
		return -ENOTSUP;
	}
	if (primary_->bind_thread() != 0) {
		set_err(err, "primary backend bind_thread failed while loading LoRA");
		return -EIO;
	}
	rc = pri_lora->load_lora_adapter(new_id, adapter, err);
	if (rc != 0)
		return rc;
	if (load_secondary) {
		if (secondary_->bind_thread() != 0) {
			pri_lora->unload_lora_adapter(new_id);
			set_err(err, "secondary backend bind_thread failed while loading LoRA");
			return -EIO;
		}
		rc = sec_lora->load_lora_adapter(new_id, adapter, err);
		if (rc != 0) {
			pri_lora->unload_lora_adapter(new_id);
			return rc;
		}
	}

	uint32_t rank_max = 0u;
	for (const LoraTensor &t : adapter.tensors)
		rank_max = std::max(rank_max, t.rank);

	RegisteredLora entry;
	entry.id = new_id;
	entry.name = name;
	entry.path = path;
	entry.format = adapter.format;
	entry.default_scale = default_scale;
	entry.default_active = default_active;
	entry.rank_max = rank_max;
	entry.target_count = adapter.tensors.size();
	entry.memory_bytes = adapter.memory_bytes();
	entry.fingerprint = adapter.content_fingerprint;
	entry.draining = false;
	entry.active_refs = 0u;

	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		for (const RegisteredLora &r : lora_registry_) {
			if (r.name == name) {
				pri_lora->unload_lora_adapter(new_id);
				if (sec_lora)
					sec_lora->unload_lora_adapter(new_id);
				set_err(err, "LoRA adapter '" + name + "' is already loaded");
				return -EEXIST;
			}
		}
		lora_registry_.push_back(std::move(entry));
		lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
	return 0;
}

int DualGpuEngine::unload_lora(const std::string &name, std::string *err)
{
	if (!primary_) {
		set_err(err, "engine not initialized");
		return -EINVAL;
	}
	bool unload_now = false;
	uint32_t unload_id = 0u;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		auto it = std::find_if(lora_registry_.begin(), lora_registry_.end(),
		                       [&](const RegisteredLora &r) { return r.name == name; });
		if (it == lora_registry_.end()) {
			set_err(err, "LoRA adapter not found: " + name);
			return -ENOENT;
		}
		it->draining = true;
		it->default_active = false;
		if (it->active_refs == 0u && !exec_pd_active()) {
			unload_id = it->id;
			unload_now = true;
			lora_registry_.erase(it);
		}
		lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
	if (unload_now) {
		if (primary_ && primary_->bind_thread() == 0) {
			if (auto *pri_lora = primary_->lora_capability())
				pri_lora->unload_lora_adapter(unload_id);
		}
		if (secondary_ && opts_.mode != ExecMode::Speculative &&
		    secondary_->bind_thread() == 0) {
			if (auto *sec_lora = secondary_->lora_capability())
				sec_lora->unload_lora_adapter(unload_id);
		}
	}
	return 0;
}

std::vector<LoadedLoraInfo> DualGpuEngine::list_loras() const
{
	std::vector<LoadedLoraInfo> out;
	std::lock_guard<std::mutex> lk(lora_mu_);
	out.reserve(lora_registry_.size());
	for (const RegisteredLora &r : lora_registry_) {
		LoadedLoraInfo info;
		info.id = r.id;
		info.name = r.name;
		info.path = r.path;
		info.format = r.format;
		info.default_scale = r.default_scale;
		info.default_active = r.default_active;
		info.rank_max = r.rank_max;
		info.target_count = r.target_count;
		info.memory_bytes = r.memory_bytes;
		info.draining = r.draining;
		out.push_back(std::move(info));
	}
	return out;
}

int DualGpuEngine::resolve_request_loras(const GenerateRequest &req,
                                         std::vector<ActiveLoraBinding> &out_bindings,
                                         uint64_t &out_sig, std::string *err)
{
	out_bindings.clear();
	out_sig = 0u;

	struct SigItem {
		uint32_t id = 0u;
		float scale = 1.0f;
		std::array<uint8_t, 16> fp{};
	};
	std::vector<SigItem> selected;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		if (req.has_explicit_loras) {
			std::vector<size_t> matched_indices;
			matched_indices.reserve(req.loras.size());
			for (const LoraRequestItem &want : req.loras) {
				if (want.has_scale && !std::isfinite(want.scale)) {
					set_err(err, "LoRA scale must be finite");
					return -EINVAL;
				}
				auto it = std::find_if(lora_registry_.begin(), lora_registry_.end(),
				                       [&](const RegisteredLora &r) {
							       return r.name == want.name &&
					                              !r.draining;
						       });
				if (it == lora_registry_.end()) {
					set_err(err, "LoRA adapter not found: " + want.name);
					return -ENOENT;
				}
				const size_t idx = static_cast<size_t>(it - lora_registry_.begin());
				if (std::find(matched_indices.begin(), matched_indices.end(),
				              idx) != matched_indices.end()) {
					set_err(err,
					        "duplicate LoRA adapter in request: " + want.name);
					return -EINVAL;
				}
				matched_indices.push_back(idx);
				const float eff_scale =
					want.has_scale ? want.scale : it->default_scale;
				if (eff_scale != 0.0f) {
					selected.push_back(
						SigItem{it->id, eff_scale, it->fingerprint});
				}
			}
			for (const SigItem &s : selected) {
				for (RegisteredLora &r : lora_registry_) {
					if (r.id == s.id) {
						r.active_refs++;
						break;
					}
				}
			}
		} else {
			for (RegisteredLora &r : lora_registry_) {
				if (r.default_active && !r.draining && r.default_scale != 0.0f) {
					r.active_refs++;
					selected.push_back(
						SigItem{r.id, r.default_scale, r.fingerprint});
				}
			}
		}
	}

	if (selected.empty())
		return 0;

	std::sort(selected.begin(), selected.end(),
	          [](const SigItem &a, const SigItem &b) { return a.id < b.id; });
	out_bindings.reserve(selected.size());
	std::vector<uint8_t> hbuf;
	hbuf.reserve(32u + selected.size() * 20u);
	append_str(hbuf, "cinder:lora_sig:v1");
	for (const SigItem &s : selected) {
		out_bindings.push_back(ActiveLoraBinding{s.id, s.scale});
		append_pod(hbuf, s.fp.data(), s.fp.size());
		uint32_t sb = 0u;
		std::memcpy(&sb, &s.scale, sizeof(sb));
		append_val(hbuf, sb);
	}
	const Digest16 dig = sha256_prefix16(hbuf.data(), hbuf.size());
	uint64_t sig = 0u;
	std::memcpy(&sig, dig.data(), sizeof(sig));
	out_sig = (sig == 0u) ? 1u : sig;
	return 0;
}

void DualGpuEngine::release_request_loras(std::vector<ActiveLoraBinding> &bindings)
{
	if (bindings.empty())
		return;
	std::lock_guard<std::mutex> lk(lora_mu_);
	for (const ActiveLoraBinding &b : bindings) {
		for (RegisteredLora &r : lora_registry_) {
			if (r.id == b.adapter_id && r.active_refs > 0u) {
				r.active_refs--;
				break;
			}
		}
	}
	bindings.clear();
}

std::vector<ActiveLoraBinding> DualGpuEngine::default_active_loras() const
{
	std::vector<ActiveLoraBinding> out;
	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		for (const RegisteredLora &r : lora_registry_) {
			if (r.default_active && !r.draining && r.default_scale != 0.0f)
				out.push_back(ActiveLoraBinding{r.id, r.default_scale});
		}
	}
	std::sort(out.begin(), out.end(),
	          [](const ActiveLoraBinding &a, const ActiveLoraBinding &b) {
			  return a.adapter_id < b.adapter_id;
		  });
	return out;
}

void DualGpuEngine::sweep_draining_loras()
{
	if (exec_pd_active())
		return;
	std::vector<uint32_t> to_unload;

	{
		std::lock_guard<std::mutex> lk(lora_mu_);
		auto it = lora_registry_.begin();
		while (it != lora_registry_.end()) {
			if (it->draining && it->active_refs == 0u) {
				to_unload.push_back(it->id);
				it = lora_registry_.erase(it);
			} else {
				++it;
			}
		}
		if (!to_unload.empty())
			lora_generation_.fetch_add(1u, std::memory_order_acq_rel);
	}
	for (uint32_t id : to_unload) {
		if (primary_ && primary_->bind_thread() == 0) {
			if (auto *pri_lora = primary_->lora_capability())
				pri_lora->unload_lora_adapter(id);
		}
		if (secondary_ && opts_.mode != ExecMode::Speculative &&
		    secondary_->bind_thread() == 0) {
			if (auto *sec_lora = secondary_->lora_capability())
				sec_lora->unload_lora_adapter(id);
		}
	}
}

} /* namespace cinder */
