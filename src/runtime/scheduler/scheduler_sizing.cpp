#include "runtime/scheduler/internal/scheduler_impl.h"
#include "base/log.h"
#include "fit/model_memory_geometry.h"

#include <macrdna/metal.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace cinder
{
using namespace scheduler_internal;

uint64_t estimate_scratch_vram_bytes(const ModelConfig &cfg, const EngineOptions &opts,
                                     bool experts_only, bool has_head, uint32_t ctx_len)
{
	return estimate_partition_scratch_bytes(cfg, opts, experts_only, has_head, ctx_len);
}

namespace scheduler_internal
{

/* Layers of [layer_start, layer_end) whose K / V live in the paged pool (Inkling 2: every full-attention visit). */
uint64_t count_paged_kv_layers(const ModelConfig &cfg, uint32_t layer_start, uint32_t layer_end)
{
	uint64_t n = 0u;
	for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
		if (cfg.is_inkling2()) {
			/* Every visit of a table-addressed layer holds a K / V array over the pool's blocks. */
			if (!inkling2_layer_uses_ring(cfg.inkling2, l))
				n += inkling2_layer_visits(cfg.inkling2, l);
		} else if (layer_kind_has_kv(cfg.layer_kind(l)) && cfg.layer_owns_kv(l) &&
		           !cfg.is_swa_layer(l)) {
			n++;
		}
	}
	return n;
}

/*
 * Device bytes a HIP backend keeps resident for layers [layer_start, layer_end) besides token scratch and
 * the paged KV pool: weights (less the experts offloaded to the other device), per-layer recurrent / index
 * state, and the embedding / head it owns.
 */
bool moe_cache_config_supported(const ModelConfig &cfg)
{
	return cfg.is_moe() && cfg.n_experts > 1u && !cfg.is_bidirectional() &&
	       !cfg.is_inkling2() && !cfg.has_mhc() && !cfg.is_glm5() &&
	       !(cfg.uses_mla() && cfg.swiglu_limit > 0.0f) &&
	       !ffn_activation_is_non_gated(cfg.moe_ffn_act) && cfg.moe_latent_size == 0u;
}

uint32_t resolve_moe_cache_slots_for_slice(const ModelStore &store, const ModelConfig &cfg,
                                           const EngineOptions &opts, uint32_t layer_start,
                                           uint32_t layer_end, uint32_t n_local_experts)
{
	if (!moe_cache_config_supported(cfg) || n_local_experts <= 1u)
		return 0u;
	if (opts.moe_cache_slots > 0u)
		return (opts.moe_cache_slots < n_local_experts) ? opts.moe_cache_slots : 0u;
	if (std::isfinite(opts.moe_cache_gb) && opts.moe_cache_gb > 0.0f) {
		ModelFootprint fp;
		inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, fp,
		                              opts.state_format);
		const uint64_t total_exp_b =
			fit_routed_expert_bytes_in_layers(fp, layer_start, layer_end);
		const uint64_t per_slot =
			(total_exp_b + static_cast<uint64_t>(cfg.n_experts) - 1ull) /
			static_cast<uint64_t>(cfg.n_experts);
		if (per_slot == 0u)
			return 0u;
		const double raw_budget = static_cast<double>(opts.moe_cache_gb) * 1e9;
		const uint64_t budget_b =
			(raw_budget >= 0x1p64)
				? std::numeric_limits<uint64_t>::max()
				: std::max<uint64_t>(1u, static_cast<uint64_t>(raw_budget));
		const uint64_t s = std::clamp<uint64_t>(budget_b / per_slot, 1ull, n_local_experts);
		return (s < n_local_experts) ? static_cast<uint32_t>(s) : 0u;
	}
	return 0u;
}

ExpertSlice make_moe_cache_slice(uint32_t exp_start, uint32_t exp_end, bool experts_only,
                                 bool load_mtp, uint32_t cache_slots, MoeColdTier cold_tier)
{
	ExpertSlice s{};
	s.exp_start = exp_start;
	s.exp_end = exp_end;
	s.experts_only = experts_only;
	s.load_mtp = load_mtp;
	s.cache_slots = cache_slots;
	s.cold_tier = cold_tier;
	return s;
}

uint64_t estimate_hip_resident_bytes(const ModelStore &store, const ModelConfig &cfg,
                                     const EngineOptions &opts, uint32_t ctx_len,
                                     uint32_t effective_slots, uint32_t hist_slots,
                                     uint32_t layer_start, uint32_t layer_end, bool has_embed,
                                     bool has_head, uint32_t offloaded_experts,
                                     uint32_t moe_cache_slots)
{
	ModelFootprint fp;
	inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, fp,
	                              opts.state_format);
	uint64_t bytes = 0u;
	if (has_embed)
		bytes += fp.token_embd_bytes;
	if (has_head)
		bytes += fit_head_weight_bytes(fp, has_embed);

	uint64_t owned_layer_w = 0u;
	for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
		owned_layer_w += fit_layer_weight_bytes(fp, l, GpuChoice::Hip);
		bytes += estimate_layer_state_vram_bytes(cfg, l, ctx_len, hist_slots,
		                                         effective_slots, opts,
		                                         /*include_paged_kv=*/false);
	}
	const uint32_t n_local =
		(cfg.n_experts > offloaded_experts) ? (cfg.n_experts - offloaded_experts) : 0u;
	const uint32_t uncached_experts = (moe_cache_slots > 0u && moe_cache_slots < n_local)
	                                          ? (n_local - moe_cache_slots)
	                                          : 0u;
	const uint32_t unresident_experts = offloaded_experts + uncached_experts;
	if (unresident_experts > 0u && cfg.n_experts > 0u) {
		const uint64_t range_exp_b =
			fit_routed_expert_bytes_in_layers(fp, layer_start, layer_end);
		const uint64_t off_b = (range_exp_b * unresident_experts) / cfg.n_experts;
		owned_layer_w = (owned_layer_w > off_b) ? owned_layer_w - off_b : 0u;
	}
	return bytes + owned_layer_w;
}

void resolve_kv_pool_initial_and_max_tokens(uint32_t max_tokens, uint32_t context_len,
                                            bool grow_enabled, bool explicit_pool_tokens,
                                            uint32_t &out_init_tokens, uint32_t &out_max_tokens)
{
	if (!grow_enabled || explicit_pool_tokens || max_tokens == 0u) {
		out_init_tokens = max_tokens;
		out_max_tokens = 0u;
		return;
	}
	const uint32_t floor_tokens = std::min(context_len, 4096u);
	const uint32_t quarter_tokens = max_tokens / 4u;
	uint32_t init_raw = std::min(max_tokens, std::max(floor_tokens, quarter_tokens));
	const uint32_t gran = (max_tokens >= 2048u) ? (64u * kKvBlockSize) : kKvBlockSize;
	init_raw = ((init_raw + gran - 1u) / gran) * gran;
	if (init_raw >= max_tokens) {
		out_init_tokens = max_tokens;
		out_max_tokens = 0u;
		return;
	}
	out_init_tokens = std::max(kKvBlockSize, init_raw);
	out_max_tokens = max_tokens;
}

KvPoolConfig build_paged_kv_config(const EngineOptions &opts, const ModelConfig &cfg,
                                   uint32_t context_len, uint32_t slots, uint32_t max_pool_tokens,
                                   uint32_t pchunk, bool allow_grow)
{
	uint32_t init_toks = max_pool_tokens;
	uint32_t max_toks = 0u;
	resolve_kv_pool_initial_and_max_tokens(
		max_pool_tokens, context_len, allow_grow && opts.kv_pool_grow && !cfg.is_inkling2(),
		opts.kv_pool_tokens > 0u, init_toks, max_toks);
	KvPoolConfig out{};
	out.max_seq_len = context_len;
	out.max_slots = slots;
	out.kv_pool_tokens = init_toks;
	out.kv_type_k = opts.kv_type_k;
	out.kv_type_v = opts.kv_type_v;
	out.live_state_format = opts.state_format;
	out.cached_state_format = opts.resolved_cached_state_format();
	out.prefill_chunk = pchunk;
	out.kv_pool_max_tokens = max_toks;
	return out;
}

uint32_t resolve_auto_kv_pool_tokens(const ModelStore &store, const ModelConfig &cfg,
                                     const EngineOptions &opts, uint32_t ctx_len,
                                     uint32_t effective_slots, bool hip_owns_layers,
                                     uint32_t hip_layer_start, uint32_t hip_layer_end,
                                     bool hip_has_embed, bool hip_has_head,
                                     uint32_t hip_offloaded_experts, uint64_t extra_fixed_bytes,
                                     uint32_t moe_cache_slots)
{
	if (opts.kv_pool_tokens > 0u)
		return opts.kv_pool_tokens;

	const uint64_t slots = std::max<uint64_t>(1ull, static_cast<uint64_t>(effective_slots));
	uint64_t desired = slots * static_cast<uint64_t>(ctx_len);

	if (hip_owns_layers && hip_layer_end > hip_layer_start && effective_slots > 1u) {
		const uint64_t n_hip_full =
			count_paged_kv_layers(cfg, hip_layer_start, hip_layer_end);
		if (n_hip_full > 0u) {
			const uint32_t hist_slots = (opts.mode == ExecMode::Speculative)
			                                    ? spec_max_verify_rows(opts)
			                                    : 0u;
			const uint64_t fixed_bytes =
				extra_fixed_bytes +
				estimate_scratch_vram_bytes(cfg, opts, /*experts_only=*/false,
			                                    hip_has_head, ctx_len) +
				estimate_hip_resident_bytes(
					store, cfg, opts, ctx_len, effective_slots, hist_slots,
					hip_layer_start, hip_layer_end, hip_has_embed, hip_has_head,
					hip_offloaded_experts, moe_cache_slots);
			const uint64_t per_block_bytes = n_hip_full *
			                                 static_cast<uint64_t>(kKvBlockSize) *
			                                 kv_pool_token_bytes(cfg, opts);
			const double budget_bytes = resolve_discrete_budget_bytes(
				opts, opts.mode == ExecMode::SingleCuda ||
					      (opts.mode == ExecMode::Speculative &&
			                       opts.target_gpu == GpuChoice::Cuda));
			const uint64_t floor_tokens =
				std::max<uint64_t>(static_cast<uint64_t>(ctx_len), slots * 256ull);
			if (per_block_bytes > 0u) {
				uint64_t max_toks = 0u;
				if (budget_bytes > static_cast<double>(fixed_bytes)) {
					const uint64_t max_blks = static_cast<uint64_t>(
						(budget_bytes - static_cast<double>(fixed_bytes)) /
						static_cast<double>(per_block_bytes));
					max_toks = max_blks * static_cast<uint64_t>(kKvBlockSize);
				}
				desired = std::min<uint64_t>(
					desired, std::max<uint64_t>(floor_tokens, max_toks));
			}
		}
	}

	return static_cast<uint32_t>(std::min<uint64_t>(desired, 0xFFFFFFFFULL));
}

uint64_t estimate_metal_side_bytes(const EngineOptions &opts, const MetalSideSpec &spec)
{
	const ModelConfig &cfg = *spec.cfg;
	const ModelStore &store = *spec.store;
	const uint32_t ctx_len = effective_context_len(cfg, opts);
	const uint32_t layer_end = std::min(spec.layer_end, cfg.n_layers);

	double owned_experts = 1.0;
	if (cfg.n_experts > 0u) {
		uint32_t n_local = cfg.n_experts;
		if (!(spec.exp_start == 0u && spec.exp_end == 0u)) {
			const uint32_t end = std::min(spec.exp_end, cfg.n_experts);
			n_local = (end > spec.exp_start) ? (end - spec.exp_start) : 0u;
		}
		const uint32_t resident =
			(spec.moe_cache_slots > 0u && spec.moe_cache_slots < n_local)
				? spec.moe_cache_slots
				: n_local;
		owned_experts = static_cast<double>(resident) / static_cast<double>(cfg.n_experts);
	}

	EngineOptions sized = opts;
	sized.kv_pool_tokens = spec.kv_pool_tokens;

	ModelFootprint fp;
	inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, fp,
	                              opts.state_format);
	uint64_t bytes = 0u;
	for (uint32_t l = spec.layer_start; l < layer_end; l++) {
		const uint64_t lw = fit_layer_weight_bytes(fp, l, GpuChoice::Metal);
		const uint64_t exp_b =
			std::min(lw, fit_routed_expert_bytes_in_layers(fp, l, l + 1u));
		bytes += static_cast<uint64_t>(static_cast<double>(exp_b) * owned_experts);
		if (spec.experts_only) {
			bytes += std::min((lw > exp_b) ? (lw - exp_b) : 0u,
			                  fit_replicated_latent_bytes_in_layers(fp, l, l + 1u));
			continue;
		}
		bytes += lw - exp_b;
		bytes += estimate_layer_state_vram_bytes(cfg, l, ctx_len, spec.hist_slots,
		                                         spec.n_slots, sized);
	}
	if (!spec.experts_only) {
		if (spec.has_embed)
			bytes += fp.token_embd_bytes;
		if (spec.has_head)
			bytes += fit_head_weight_bytes(fp, spec.has_embed);
	}
	bytes += estimate_scratch_vram_bytes(cfg, opts, spec.experts_only,
	                                     spec.has_head && !spec.experts_only, ctx_len);
	return bytes;
}

/*
 * Metal footprint of the MTP block: its weights and the contiguous 1-slot FP16 MTP KV cache. A standalone draft backend
 * (separate MTP model, or draft_gpu != target_gpu) also holds its own embedding, head and scratch; with standalone ==
 * false the block loads next to the trunk on the target backend, whose estimate already counts those shared parts.
 */
uint64_t estimate_mtp_metal_side_bytes(const ModelStore &store, const ModelConfig &cfg,
                                       const EngineOptions &opts, bool standalone)
{
	const uint32_t ctx_len = effective_context_len(cfg, opts);
	uint32_t mtp_l = cfg.mtp_layer_idx();
	if (!store.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
	    store.find_tensor("blk.0.nextn.eh_proj.weight")) {
		mtp_l = 0u;
	}
	const std::string blk_pfx = "blk." + std::to_string(mtp_l) + ".";
	const std::string blk_nextn_pfx = blk_pfx + "nextn.";
	const bool blk_has_attn = store.find_tensor(blk_pfx + "attn_q.weight") != nullptr ||
	                          store.find_tensor(blk_pfx + "attn_kv_a_mqa.weight") != nullptr;

	uint64_t bytes = 0u;
	if (standalone) {
		ModelFootprint fp;
		inspect_model_footprint_store(store, cfg, opts.kv_type_k, opts.kv_type_v, fp,
		                              opts.state_format);
		bytes += fp.token_embd_bytes;
		bytes += fit_head_weight_bytes(fp, /*has_embed=*/true);
	}

	uint64_t mtp_w = 0u;
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if ((blk_has_attn && name.compare(0u, blk_pfx.size(), blk_pfx) == 0) ||
		    (!blk_has_attn && name.compare(0u, blk_nextn_pfx.size(), blk_nextn_pfx) == 0) ||
		    name.compare(0u, 6u, "nextn.") == 0 || name.compare(0u, 4u, "mtp.") == 0) {
			mtp_w += tv.total_nbytes();
		}
	});
	if (cfg.uses_mla()) {
		const std::string layer_pfx = blk_has_attn ? blk_pfx : std::string("nextn.");
		uint64_t stored = 0u;
		bool has_kvb = false;
		if (const TensorView *kvb = store.find_tensor(layer_pfx + "attn_kv_b.weight")) {
			stored = kvb->total_nbytes();
			has_kvb = true;
		} else {
			const TensorView *kb = store.find_tensor(layer_pfx + "attn_k_b.weight");
			const TensorView *vb = store.find_tensor(layer_pfx + "attn_v_b.weight");
			if (kb && vb) {
				stored = kb->total_nbytes() + vb->total_nbytes();
				has_kvb = true;
			}
		}
		if (has_kvb) {
			const uint64_t dense =
				estimate_mtp_mla_dense_kvb_bytes(cfg, /*fp32_resident=*/false);
			mtp_w = mtp_w - std::min(mtp_w, stored) + dense;
		}
	}
	bytes += mtp_w;

	/* Contiguous 1-slot FP16 MTP KV cache (+ DSA indexer state for GLM-5.3) via shared geometry. */
	bytes += estimate_mtp_state_geometry(cfg).total_bytes(ctx_len);

	if (standalone)
		bytes += estimate_scratch_vram_bytes(cfg, opts, /*experts_only=*/false,
		                                     /*has_head=*/true, ctx_len);
	return bytes;
}

/* A side that owns the whole model: every layer, the embedding, the head and all experts. */
MetalSideSpec full_model_side(const ModelStore &store, const ModelConfig &cfg, uint32_t n_slots,
                              uint32_t hist_slots, uint32_t kv_pool_tokens,
                              uint32_t moe_cache_slots)
{
	MetalSideSpec spec;
	spec.store = &store;
	spec.cfg = &cfg;
	spec.layer_end = cfg.n_layers;
	spec.has_embed = true;
	spec.has_head = true;
	spec.moe_cache_slots = moe_cache_slots;
	spec.n_slots = n_slots;
	spec.hist_slots = hist_slots;
	spec.kv_pool_tokens = kv_pool_tokens;
	return spec;
}

/* Budget in bytes `b` must keep its Metal footprint under; 0 when `choice` is not Metal or nothing bounds it. */
uint64_t metal_budget_bytes_for(const EngineOptions &opts, GpuChoice choice,
                                const ComputeBackend *b)
{
	if (choice != GpuChoice::Metal || !b)
		return 0u;
	return resolve_metal_budget_bytes(opts.metal_vram_budget_gb,
	                                  b->recommended_working_set_bytes());
}

/* Smallest non-zero limit of `a` and `b`; 0 when neither is bounded. */
uint64_t tighter_limit(uint64_t a, uint64_t b)
{
	return (a == 0u) ? b : (b == 0u) ? a : std::min(a, b);
}

/*
 * Caps `pool_tokens` so the largest single K or V plane of a layer's paged pool stays within
 * `max_buffer_bytes` (Metal maxBufferLength); 0 leaves the pool unchanged.
 */
uint32_t clamp_kv_pool_to_buffer_limit(const ModelConfig &cfg, const EngineOptions &opts,
                                       uint32_t pool_tokens, uint64_t max_buffer_bytes)
{
	bool clamped = false;
	uint64_t cap = 0u;
	const uint32_t out = clamp_kv_pool_tokens_for_max_buffer(
		cfg, opts.kv_type_k, opts.kv_type_v, pool_tokens, max_buffer_bytes, &clamped, &cap);
	if (clamped) {
		CINDER_LOG_WARN("scheduler",
		                "kv pool limited to %llu tokens (largest KV buffer "
		                "would exceed the device maxBufferLength of %llu bytes)",
		                static_cast<unsigned long long>(cap),
		                static_cast<unsigned long long>(max_buffer_bytes));
	}
	return out;
}

/* `opts` with its prefill chunk replaced, for sizing the scratch a chunk of that many tokens needs. */
EngineOptions with_prefill_chunk(const EngineOptions &opts, uint32_t chunk)
{
	EngineOptions sized = opts;
	sized.prefill_chunk = chunk;
	return sized;
}

bool store_has_mtp_block(const ModelStore &store, const ModelConfig &cfg)
{
	if (cfg.has_mtp())
		return true;
	if (store.find_tensor("blk." + std::to_string(cfg.mtp_layer_idx()) +
	                      ".nextn.eh_proj.weight") != nullptr)
		return true;
	if (store.find_tensor("blk.0.nextn.eh_proj.weight") != nullptr)
		return true;
	return false;
}

size_t compute_prefill_decode_slot_stride(const ModelConfig &cfg, const ComputeBackend *backend,
                                          uint32_t layer_end, uint32_t context_len)
{
	constexpr size_t kMaxFullSlot = 4u * 1024u * 1024u;
	size_t stride = MACRDNA_METAL_PAGE_SIZE;
	const uint32_t end = std::min(layer_end, cfg.n_layers);

	for (uint32_t l = 0; l < end; l++) {
		if (layer_kind_is_recurrent(cfg.layer_kind(l))) {
			stride = std::max(stride, backend->layer_state_bytes(l, 1u));
		} else {
			size_t full_bytes = backend->layer_state_bytes(l, context_len);
			size_t capped = std::min(full_bytes, kMaxFullSlot);
			size_t one_tok = backend->layer_state_bytes(l, 1u);
			stride = std::max(stride, std::max(capped, one_tok));
		}
	}
	return align_up(stride, MACRDNA_METAL_PAGE_SIZE);
}

} /* namespace scheduler_internal */

} /* namespace cinder */
