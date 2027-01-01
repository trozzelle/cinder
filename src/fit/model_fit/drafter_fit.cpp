/*
 * Cinder: fit/model_fit/drafter_fit.cpp
 *
 * Speculative drafter sizing (DFlash2, EAGLE-3, MTP, External) and
 * EngineOptions -> FitRequest translation.
 */

#include "fit/model_fit/internal/model_fit_internal.h"

#include "core/engine_config.h"
#include "core/engine_options.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "fit/model_fit.h"
#include "fit/model_memory_geometry.h"
#include "formats/dflash2_model.h"
#include "formats/eagle3_model.h"
#include "formats/model_store.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <memory>
#include <string>
#include "core/audio_vlm_config.h"
#include "core/kv_types.h"
#include "core/vision_config.h"

namespace cinder
{
namespace
{

int open_drafter_store(const std::string &path, const char *what,
                       std::unique_ptr<ModelStore> &store, ModelConfig &cfg, std::string *err)
{
	std::string e;
	int rc = open_model_store(path, store, &e, ModelStoreOpenMode::Metadata);
	if (rc == 0 && !store)
		rc = -EIO;
	if (rc == 0)
		rc = store->parse_model_config(cfg, &e);
	if (rc != 0)
		fit_detail::set_fit_err(err, std::string(what) + " '" + path + "': " + e);
	return rc;
}

/* Extra resident bytes beyond stored tensor size when an MLA MTP layer materializes dense kv_b. */
uint64_t mtp_mla_kvb_resident_delta(const ModelStore &store, const ModelConfig &cfg,
                                    bool fp32_resident, uint64_t *out_stored = nullptr,
                                    uint64_t *out_dense = nullptr)
{
	if (out_stored)
		*out_stored = 0u;
	if (out_dense)
		*out_dense = 0u;
	if (!cfg.uses_mla())
		return 0u;
	uint32_t mtp_l = cfg.mtp_layer_idx();
	if (!store.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
	    store.find_tensor("blk.0.nextn.eh_proj.weight")) {
		mtp_l = 0u;
	}
	const std::string blk_pfx = "blk." + std::to_string(mtp_l) + ".";
	const bool blk_has_attn = store.find_tensor(blk_pfx + "attn_q.weight") != nullptr ||
	                          store.find_tensor(blk_pfx + "attn_kv_a_mqa.weight") != nullptr;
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
	if (!has_kvb)
		return 0u;
	const uint64_t dense = estimate_mtp_mla_dense_kvb_bytes(cfg, fp32_resident);
	if (out_stored)
		*out_stored = stored;
	if (out_dense)
		*out_dense = dense;
	return (dense > stored) ? (dense - stored) : 0u;
}

/*
 * A standalone MTP drafter backend (separate --mtp-model, or draft GPU != target GPU): the MTP block weights,
 * selected like the engine loader (blk.<n_layers>.*, or blk.0.* in an MTP-only checkpoint, plus nextn.* / mtp.*),
 * its own embedding, head and runtime overhead, and a one-slot FP16 MTP KV cache (+ GLM-5 DSA indexer rows).
 */
void describe_mtp_drafter(const EngineOptions &o, const ModelStore &store, const ModelConfig &cfg,
                          FitRequest &req)
{
	uint32_t mtp_l = cfg.mtp_layer_idx();
	if (!store.find_tensor("blk." + std::to_string(mtp_l) + ".nextn.eh_proj.weight") &&
	    store.find_tensor("blk.0.nextn.eh_proj.weight")) {
		mtp_l = 0u;
	}
	const std::string blk_pfx = "blk." + std::to_string(mtp_l) + ".";
	const std::string nextn_pfx = blk_pfx + "nextn.";
	const bool blk_has_attn = store.find_tensor(blk_pfx + "attn_q.weight") != nullptr ||
	                          store.find_tensor(blk_pfx + "attn_kv_a_mqa.weight") != nullptr;
	const std::string &block_pfx = blk_has_attn ? blk_pfx : nextn_pfx;
	uint64_t weights = 0u;
	store.for_each_tensor([&](const std::string &name, const TensorView &tv) {
		if (is_vision_canonical_name(name) || is_audio_vlm_canonical_name(name))
			return;
		if (name.compare(0u, block_pfx.size(), block_pfx) == 0 ||
		    name.compare(0u, 6u, "nextn.") == 0 || name.compare(0u, 4u, "mtp.") == 0 ||
		    name == "token_embd.weight" || name == "output.weight" ||
		    name == "output_norm.weight") {
			weights += tv.total_nbytes();
		}
	});
	uint64_t stored_kvb = 0u, dense_kvb = 0u;
	(void)mtp_mla_kvb_resident_delta(store, cfg,
	                                 /*fp32_resident=*/o.draft_gpu == GpuChoice::Hip,
	                                 &stored_kvb, &dense_kvb);
	if (dense_kvb > 0u)
		weights = weights - std::min(weights, stored_kvb) + dense_kvb;

	const MtpStateGeometry mtp_geom = estimate_mtp_state_geometry(cfg);
	EngineOptions draft_opts{};
	draft_opts.prefill_chunk = (o.prefill_chunk > 0u) ? o.prefill_chunk : kDefaultPrefillChunk;
	draft_opts.max_batch_size = 1u;
	draft_opts.matmul_path = o.matmul_path;
	const uint32_t draft_ctx =
		(o.context_len > 0u)
			? o.context_len
			: (cfg.max_seq_len > 0u
	                           ? std::min(cfg.max_seq_len, fit_detail::kDefaultAutoContextCap)
	                           : 4096u);
	req.spec_draft_sized = true;
	req.spec_draft_kv_paged = false;
	req.spec_draft_fixed_bytes =
		weights + mtp_geom.fixed_tail_bytes +
		estimate_partition_scratch_bytes(cfg, draft_opts, /*experts_only=*/false,
	                                         /*has_head=*/true, draft_ctx);
	req.spec_draft_kv_bytes_per_token = mtp_geom.kv_bytes_per_token;
}

} /* namespace */

namespace fit_detail
{

/* Size the drafter of an explicit Speculative launch `o` (already carrying init's defaults) into `req`. */
int describe_spec_drafter(EngineOptions &o, const ModelStore *store, const ModelConfig &cfg,
                          FitRequest &req, std::string *err)
{
	std::unique_ptr<ModelStore> draft_store;
	ModelConfig draft_cfg;
	switch (o.draft_mode) {
	case DraftMode::Ngram: {
		if (!o.draft_tokens_explicit)
			o.draft_tokens = 8u;
		req.spec_draft_sized = true;
		req.spec_draft_fixed_bytes = 0u;
		return 0;
	}
	case DraftMode::DFlash2: {
		if (o.dflash2_model_path.empty())
			return 0; /* init refuses the launch */
		DFlash2Config d2_cfg;
		std::string e;
		if (int rc = parse_dflash2_config(o.dflash2_model_path, d2_cfg, &e); rc != 0) {
			set_fit_err(err, "DFlash2 checkpoint '" + o.dflash2_model_path + "': " + e);
			return rc;
		}
		/* As init: without an explicit --draft-tokens a round drafts the whole block. */
		if (!o.draft_tokens_explicit && d2_cfg.block_size > 1u)
			o.draft_tokens = d2_cfg.block_size - 1u;
		req.spec_draft_sized = true;
		req.spec_draft_fixed_bytes =
			estimate_dflash2_drafter_bytes(d2_cfg, cfg, o, o.dflash2_model_path);
		return 0;
	}
	case DraftMode::Eagle3: {
		if (o.eagle3_model_path.empty())
			return 0; /* init refuses the launch */
		Eagle3Config e3_cfg;
		std::string e;
		if (int rc = parse_eagle3_config(o.eagle3_model_path, e3_cfg, &e); rc != 0) {
			set_fit_err(err, "EAGLE-3 checkpoint '" + o.eagle3_model_path + "': " + e);
			return rc;
		}
		req.spec_draft_sized = true;
		req.spec_draft_fixed_bytes =
			estimate_eagle3_drafter_bytes(e3_cfg, cfg, o, o.eagle3_model_path);
		if (o.context_len == 0u)
			req.spec_draft_kv_bytes_per_token =
				estimate_eagle3_kv_bytes_per_token(e3_cfg);
		return 0;
	}
	case DraftMode::Mtp:
		if (o.mtp_model_path.empty()) {
			/* An embedded MTP block on the target GPU shares the target's weights
			 * (already in its footprint), but still allocates a dedicated one-slot
			 * FP16 MTP KV cache (+ GLM-5 DSA indexer rows when present). */
			if (o.draft_gpu == o.target_gpu) {
				const MtpStateGeometry mtp_geom = estimate_mtp_state_geometry(cfg);
				const uint64_t kvb_delta =
					(store != nullptr)
						? mtp_mla_kvb_resident_delta(
							  *store, cfg,
							  /*fp32_resident=*/o.draft_gpu ==
								  GpuChoice::Hip)
						: 0u;
				req.spec_draft_sized = true;
				req.spec_draft_kv_paged = false;
				req.spec_draft_fixed_bytes = mtp_geom.fixed_tail_bytes + kvb_delta;
				req.spec_draft_kv_bytes_per_token = mtp_geom.kv_bytes_per_token;
			} else if (store != nullptr) {
				describe_mtp_drafter(o, *store, cfg, req);
			}
			return 0;
		}
		if (int rc = open_drafter_store(o.mtp_model_path, "MTP model", draft_store,
		                                draft_cfg, err);
		    rc != 0)
			return rc;
		describe_mtp_drafter(o, *draft_store, draft_cfg, req);
		return 0;
	case DraftMode::External: {
		if (o.draft_model_path.empty())
			return 0; /* init refuses the launch */
		if (int rc = open_drafter_store(o.draft_model_path, "draft model", draft_store,
		                                draft_cfg, err);
		    rc != 0)
			return rc;
		/* As init: the draft KV falls back to F16 when its rows cannot hold quantized blocks. */
		const uint32_t row_elems =
			draft_cfg.uses_mla()
				? static_cast<uint32_t>(mla_compressed_kv_row_elems(draft_cfg.mla))
				: draft_cfg.head_dim;
		const bool quant_ok = kv_type_valid_for_head_dim(o.kv_type_k, row_elems) &&
		                      (draft_cfg.uses_mla() ||
		                       kv_type_valid_for_head_dim(o.kv_type_v, row_elems));
		const KvCacheType draft_kv_k = quant_ok ? o.kv_type_k : KvCacheType::F16;
		const KvCacheType draft_kv_v = quant_ok ? o.kv_type_v : KvCacheType::F16;
		ModelFootprint dfp;
		inspect_model_footprint_store(*draft_store, draft_cfg, draft_kv_k, draft_kv_v, dfp,
		                              o.state_format);
		EngineOptions draft_opts{};
		draft_opts.prefill_chunk =
			(o.prefill_chunk > 0u) ? o.prefill_chunk : kDefaultPrefillChunk;
		draft_opts.max_batch_size = 1u;
		draft_opts.matmul_path = o.matmul_path;
		const uint32_t draft_ctx =
			(o.context_len > 0u)
				? (draft_cfg.max_seq_len > 0u
		                           ? std::min(o.context_len, draft_cfg.max_seq_len)
		                           : o.context_len)
				: (draft_cfg.max_seq_len > 0u
		                           ? std::min(draft_cfg.max_seq_len, kDefaultAutoContextCap)
		                           : 4096u);
		const uint32_t draft_swa_chunk =
			std::max<uint32_t>(draft_opts.prefill_chunk, o.draft_tokens + 1u);
		const PartitionStateEstimate draft_state = estimate_partition_state_bytes(
			draft_cfg, 0u, draft_cfg.n_layers, draft_ctx, draft_swa_chunk,
			/*n_slots=*/1u, /*recurrent_slots=*/1u, /*hist_slots=*/1u, draft_kv_k,
			draft_kv_v, o.state_format, /*include_paged_kv=*/true);
		const uint64_t draft_scratch =
			uses_specialized_modality_overhead(draft_cfg)
				? dfp.runtime_overhead_bytes
				: estimate_partition_scratch_bytes(draft_cfg, draft_opts,
		                                                   /*experts_only=*/false,
		                                                   /*has_head=*/true, draft_ctx);
		/* When context_len is explicit, separate exact logical indexer_bytes into fixed
		 * state and keep spec_draft_kv_bytes_per_token pure paged KV so indexer rows do
		 * not inherit physical KV block rounding. In auto-context mode (block-aligned),
		 * scale amortized indexer bytes with ctx via dfp.kv_bytes_per_token. */
		const bool exact_draft_ctx = (o.context_len > 0u);
		req.spec_draft_sized = true;
		req.spec_draft_kv_paged = true;
		req.spec_draft_fixed_bytes = dfp.total_weight_bytes +
		                             draft_state.fixed_swa_ring_bytes +
		                             (exact_draft_ctx ? draft_state.indexer_bytes : 0u) +
		                             draft_state.recurrent_bytes + draft_scratch;
		req.spec_draft_kv_bytes_per_token =
			exact_draft_ctx ? draft_state.kv_bytes_per_token : dfp.kv_bytes_per_token;
		return 0;
	}
	}
	return 0;
}

} /* namespace fit_detail */

int inspect_standalone_spec_drafter_fit(const EngineOptions &opts,
                                        const std::string &target_model_path, FitRequest &req,
                                        std::string *err)
{
	EngineOptions o = opts;
	if (o.prefill_chunk == 0u)
		o.prefill_chunk = kDefaultPrefillChunk;
	if (o.draft_mode == DraftMode::External) {
		if (o.draft_model_path.empty())
			return 0;
		ModelConfig unused_cfg{};
		return fit_detail::describe_spec_drafter(o, nullptr, unused_cfg, req, err);
	}
	if (o.draft_mode == DraftMode::Mtp) {
		if (!o.mtp_model_path.empty()) {
			ModelConfig unused_cfg{};
			return fit_detail::describe_spec_drafter(o, nullptr, unused_cfg, req, err);
		}
		if (target_model_path.empty()) {
			if (o.draft_gpu == o.target_gpu)
				req.spec_draft_sized = true;
			return 0;
		}
		std::unique_ptr<ModelStore> target_store;
		ModelConfig target_cfg;
		if (int rc = open_drafter_store(target_model_path, "MTP target model", target_store,
		                                target_cfg, err);
		    rc != 0)
			return rc;
		return fit_detail::describe_spec_drafter(o, target_store.get(), target_cfg, req,
		                                         err);
	}
	return 0;
}

int build_engine_fit_request(const EngineOptions &opts, const ModelStore &store,
                             const ModelConfig &cfg, FitRequest &out, std::string *err)
{
	/* The option defaults DualGpuEngine::init applies before it plans. */
	EngineOptions o = opts;
	if (o.prefill_chunk == 0u)
		o.prefill_chunk = kDefaultPrefillChunk;
	if (o.draft_tokens == 0u)
		o.draft_tokens = 4u;

	out = FitRequest{};
	out.policy = o.auto_policy;
	out.mode_explicit = !o.auto_mode;
	out.explicit_mode = o.mode;
	out.requested_context_len = o.context_len;
	out.prefill_chunk = o.prefill_chunk;
	out.max_batch_size = std::clamp(o.max_batch_size, 1u, kMaxBatchSlots);
	out.matmul_path = o.matmul_path;
	out.kv_type_k = o.kv_type_k;
	out.kv_type_v = o.kv_type_v;
	out.kv_pool_tokens = o.kv_pool_tokens;
	out.kv_pool_grow = o.kv_pool_grow;
	out.hip_vram_budget_gb = o.hip_vram_budget_gb;
	out.metal_vram_budget_gb = o.metal_vram_budget_gb;
	out.vision_gpu = o.vision_gpu;
	out.calibrated_hip_split_ratio =
		o.calibrated.hip_active ? o.calibrated.hip_split_ratio : 0.0f;
	out.allow_auto_disagg = o.allow_auto_disagg;
	out.calibration = o.calibrated.fit_hint;
	out.moe_cache_gb = o.moe_cache_gb;
	out.moe_cache_slots = o.moe_cache_slots;
	out.moe_cold_tier = o.moe_cold_tier;
	if (o.auto_mode)
		return 0;

	GpuChoice first = o.first_gpu;
	GpuChoice second = o.second_gpu;
	if (o.mode == ExecMode::PrefillDecode || o.mode == ExecMode::PrefillAccel) {
		first = o.prefill_gpu;
		second = o.decode_gpu;
	} else if (o.mode == ExecMode::Speculative) {
		if (o.draft_mode == DraftMode::Ngram)
			o.draft_gpu = o.target_gpu;
		first = o.target_gpu;
		second = o.draft_gpu;
	}
	out.has_first_gpu = true;
	out.first_gpu = first;
	out.has_second_gpu = true;
	out.second_gpu = second;
	out.split_layer = o.split_layer;
	out.expert_ratio = o.expert_ratio;
	if (o.mode != ExecMode::Speculative)
		return 0;
	const int drc = fit_detail::describe_spec_drafter(o, &store, cfg, out, err);
	if (drc != 0)
		return drc;
	out.spec_verify_rows = spec_max_verify_rows(o);
	return 0;
}

uint64_t estimate_dflash2_drafter_bytes(const DFlash2Config &d2_cfg, const ModelConfig &target_cfg,
                                        const EngineOptions &opts, const std::string &dflash2_dir)
{
	return estimate_dflash2_drafter_memory_bytes(
		d2_cfg, target_cfg, dflash2_dir, opts.prefill_chunk, spec_max_verify_rows(opts));
}

uint64_t estimate_eagle3_kv_bytes_per_token(const Eagle3Config &e3_cfg)
{
	return estimate_eagle3_kv_bytes_per_token_geom(e3_cfg);
}

uint64_t estimate_eagle3_drafter_bytes(const Eagle3Config &e3_cfg, const ModelConfig &target_cfg,
                                       const EngineOptions &opts, const std::string &eagle3_dir)
{
	return estimate_eagle3_drafter_memory_bytes(e3_cfg, target_cfg, eagle3_dir,
	                                            opts.context_len, opts.prefill_chunk,
	                                            opts.draft_tokens, spec_max_verify_rows(opts));
}

} /* namespace cinder */
