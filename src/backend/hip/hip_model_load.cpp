/*
 * Cinder: backend/hip/hip_model_load.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "base/log.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "core/rope_math.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"
#include "quant/quant_slice_plan.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/moe_expert_cache.h"
#include "fit/model_memory_geometry.h"

namespace cinder::hip_internal
{

int validate_hybrid_support(const char *log_comp, const ModelConfig &cfg,
                            const ModelWeightManifest &manifest)
{
	if (manifest.has_any_mamba2 && (cfg.ssm_key_dim > 256u || cfg.ssm_val_dim == 0u)) {
		CINDER_LOG_ERROR(log_comp,
		                 "Mamba-2 d_state=%u exceeds the supported 256 (head_dim=%u)",
		                 cfg.ssm_key_dim, cfg.ssm_val_dim);
		return -ENOTSUP;
	}
	if (!cfg.is_bidirectional()) {
		const bool dense_bad = ffn_activation_is_non_gated(cfg.ffn_act) &&
		                       cfg.ffn_act != FfnActivation::ReLU2;
		const bool moe_bad = cfg.is_moe() && ffn_activation_is_non_gated(cfg.moe_ffn_act) &&
		                     cfg.moe_ffn_act != FfnActivation::ReLU2;
		if (dense_bad || moe_bad) {
			CINDER_LOG_ERROR(log_comp,
			                 "decoder non-gated FFN activation other than ReLU^2 is "
			                 "not supported");
			return -ENOTSUP;
		}
	}
	return 0;
}

/* 0, or -ENOTSUP when the MLA / GLM-5.3 kernels cannot serve the model; checked before any device state changes. */
int validate_mla_support(const char *log_comp, const ModelConfig &cfg,
                         const ModelWeightManifest &manifest)
{
	const auto reject = [log_comp](const char *what, uint32_t value, uint32_t limit) {
		CINDER_LOG_ERROR(log_comp, "MLA/noaux_tc %s=%u exceeds the kernel limit %u", what,
		                 value, limit);
		return -ENOTSUP;
	};
	if (!manifest.experts_only && manifest.has_any_moe && cfg.uses_noaux_tc_router()) {
		if (cfg.n_experts > kMlaRouterMaxExperts)
			return reject("n_experts", cfg.n_experts, kMlaRouterMaxExperts);
		if (cfg.n_experts_used > kMlaRouterMaxTopK)
			return reject("n_experts_used", cfg.n_experts_used, kMlaRouterMaxTopK);
		if (cfg.n_group > kMlaRouterMaxGroups)
			return reject("n_group", cfg.n_group, kMlaRouterMaxGroups);
	}
	if (!cfg.uses_mla())
		return 0;
	if (!manifest.experts_only) {
		const MlaParams &p = cfg.mla;
		if (p.kv_lora_rank > kMlaMaxKvLora)
			return reject("kv_lora_rank", p.kv_lora_rank, kMlaMaxKvLora);
		if (p.rope_dim() > kMlaMaxRope)
			return reject("qk_rope_head_dim", p.rope_dim(), kMlaMaxRope);
		if (p.qk_nope_head_dim > kMlaMaxNope)
			return reject("qk_nope_head_dim", p.qk_nope_head_dim, kMlaMaxNope);
		if (cfg.is_glm5()) {
			if (cfg.hc_mult == 0u || cfg.hc_mult > kGlm5MaxHc)
				return reject("hc_mult", cfg.hc_mult, kGlm5MaxHc);
			if (manifest.has_any_kda) {
				const KdaParams &kp = cfg.glm5.kda;
				if (kp.head_dim == 0u || kp.head_dim > kKdaMaxHeadDim)
					return reject("kda head_dim", kp.head_dim, kKdaMaxHeadDim);
				if (kp.conv_hist() > kKdaMaxConvHist)
					return reject("kda conv history", kp.conv_hist(),
					              kKdaMaxConvHist);
			}
			if (manifest.has_any_dsa ||
			    (manifest.mtp.present && manifest.mtp.layer.dsa_indexer.present)) {
				const DsaIndexerParams &dp = cfg.glm5.dsa;
				if (dp.head_dim == 0u || dp.head_dim > kDsaMaxHeadDim)
					return reject("indexer head_dim", dp.head_dim,
					              kDsaMaxHeadDim);
				if (dp.n_heads == 0u || dp.n_heads > kDsaMaxHeads)
					return reject("indexer heads", dp.n_heads, kDsaMaxHeads);
				if (static_cast<uint64_t>(dp.n_heads) * dp.head_dim > kDsaMaxQRow)
					return reject("indexer heads * head_dim",
					              dp.n_heads * dp.head_dim, kDsaMaxQRow);
				if (dp.kpool == 0u || dp.kpool > kDsaMaxKpool)
					return reject("index_kpool", dp.kpool, kDsaMaxKpool);
				if (p.rope_dim() > dp.head_dim)
					return reject("qk_rope_head_dim", p.rope_dim(),
					              dp.head_dim);
				if (dp.topk < dp.kpool || (dp.topk % dp.kpool) != 0u) {
					CINDER_LOG_ERROR(log_comp,
					                 "index_topk=%u must be a positive "
					                 "multiple of index_kpool=%u",
					                 dp.topk, dp.kpool);
					return -ENOTSUP;
				}
			}
		}
	}
	return 0;
}
int HipBackend::load_model(const ModelStore &gguf, const ModelConfig &cfg, uint32_t layer_start,
                           uint32_t layer_end, bool load_embed, bool load_head,
                           const ExpertSlice &slice)
{
	tap_stage_rows_ = 0u;
	if (!slice.experts_only) {
		for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
			/* A KV-shared consumer must sit with its producer: the shared cache lives in one backend. */
			const int32_t kv_src = cfg.kv_source_layer(l);
			if (cfg.has_altup() && kv_src >= 0 &&
			    (static_cast<uint32_t>(kv_src) < layer_start ||
			     static_cast<uint32_t>(kv_src) >= layer_end))
				return -EINVAL;
			if (cfg.qsa_compress_ratio(l) > 0u && cfg.layer_sliding_window(l) > 0u) {
				CINDER_LOG_ERROR(log_component(),
				                 "combined QSA sparse attention and "
				                 "sliding-window layer %u is not supported",
				                 l);
				return -ENOTSUP;
			}
		}
	}
	ModelWeightManifest manifest;
	WeightLoadPlan plan{layer_start, layer_end, load_embed, load_head, slice};
	int rc = resolve_model_weights(gguf, cfg, plan, manifest);
	if (rc != 0)
		return rc;
	rc = validate_mla_support(log_component(), cfg, manifest);
	if (rc != 0)
		return rc;
	rc = validate_hybrid_support(log_component(), cfg, manifest);
	if (rc != 0)
		return rc;
	if (cfg.has_altup() && manifest.experts_only)
		return -ENOTSUP;

	rc = bind_thread();
	if (rc != 0)
		return rc;
	(void)sync();
	rc = resolve_gemma3n_kernels(cfg, layer_start, layer_end);
	if (rc != 0)
		return rc;

	clear_state();
	clear_scratch();
	clear_weights();

	active_store_ = &gguf;
	struct StoreGuard {
		const ModelStore *&s;
		std::vector<uint8_t> &sc;
		std::vector<std::vector<uint8_t>> &psc;
		~StoreGuard()
		{
			s = nullptr;
			sc.clear();
			sc.shrink_to_fit();
			psc.clear();
			psc.shrink_to_fit();
		}
	} store_guard{active_store_, upload_scratch_, plane_scratch_};

	cfg_ = cfg;
	layer_start_ = layer_start;
	layer_end_ = layer_end;
	experts_only_ = manifest.experts_only;
	exp_start_ = manifest.exp_start;
	exp_end_ = manifest.exp_end;
	has_embed_ = manifest.has_embed;
	has_head_ = manifest.has_head;
	max_seq_len_ = 0u;
	has_any_full_ = manifest.has_any_full;
	has_any_linear_ = manifest.has_any_linear;
	has_any_mamba2_ = manifest.has_any_mamba2;
	has_any_shortconv_ = manifest.has_any_shortconv;
	has_any_gate_ = manifest.has_any_gate;
	has_any_moe_ = manifest.has_any_moe;
	has_any_shexp_ = manifest.has_any_shexp;
	has_any_qsa_ = manifest.has_any_qsa;
	has_any_mla_ = manifest.has_any_mla;
	has_any_kda_ = manifest.has_any_kda;
	has_any_dsa_ = manifest.has_any_dsa;
	has_any_ple_ = manifest.has_any_ple;
	max_hc_low_rank_ = manifest.max_hc_low_rank;
	min_qsa_kpool_ = manifest.min_qsa_kpool;
	max_d_ff_ = manifest.max_d_ff;
	max_d_ff_shared_ = manifest.max_d_ff_shared;
	ple_table_.clear();
	ple_table_shard_scratch_.clear();
	ple_table_scale_ = 1.0f;

	/* Gate embedding admission upfront before prepare_format() or any device uploads. */
	if (manifest.has_embed && manifest.token_embd) {
		const TensorView &emb_tv = *manifest.token_embd;
		if (emb_tv.ndims < 2u || emb_tv.dims[0] == 0u || emb_tv.dims[1] == 0u ||
		    emb_tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    emb_tv.dims[1] > std::numeric_limits<uint32_t>::max()) {
			rc = -EINVAL;
			goto fail;
		}
		WeightBundle emb_wb = weight_bundle_from_tensor_view(emb_tv);
		emb_wb.materialized = false;
		const uint32_t emb_k = static_cast<uint32_t>(emb_tv.dims[0]);
		const uint32_t emb_r = static_cast<uint32_t>(emb_tv.dims[1]);
		rc = quant_registry_.validate_bundle(emb_wb, emb_k, emb_r, false);
		if (rc != 0)
			goto fail;
		if (!quant_registry_.supports_embed_bundle(emb_wb, emb_k, emb_r)) {
			rc = -ENOTSUP;
			goto fail;
		}
	}

	if (manifest.has_ple_table) {
		rc = load_ple_sharded_table_from_store(gguf, manifest, cfg_.ple_head_dim,
		                                       ple_table_, ple_table_shard_scratch_);
		if (rc != 0)
			goto fail;
		ple_table_scale_ = manifest.ple_table_scale;
	}

	if (manifest.gemma4_ple.present) {
		const TensorView *pt = materialize_view_host(gguf, manifest.gemma4_ple.token_embd);
		const TensorView *mp = materialize_view_host(gguf, manifest.gemma4_ple.model_proj);
		const TensorView *he = materialize_view_host(gguf, manifest.gemma4_ple.host_embed);
		if (!pt || !mp || !he) {
			rc = -EIO;
			goto fail;
		}
		rc = load_tensor_f32_from_store(&gguf, manifest.gemma4_ple.proj_norm,
		                                upload_scratch_, gemma4_ple_proj_norm_w_);
		if (rc != 0)
			goto fail;
		gemma4_ple_tok_embd_ = *pt;
		gemma4_ple_host_embed_ = *he;
		gemma4_ple_model_proj_fused_ = TensorView{};
		gemma4_ple_model_proj_is_fused_ = false;
		const uint32_t n_local = layer_end_ - layer_start_;
		if (n_local > 0u) {
			const uint32_t ple_d = cfg_.gemma4_ple_dim;
			if (ple_d == 0u || mp->dims[0] != cfg_.d_model) {
				rc = -EINVAL;
				goto fail;
			}
			if (mp->ndims == 2u) {
				const uint64_t base_row_off =
					static_cast<uint64_t>(layer_start_) * ple_d;
				if (static_cast<uint64_t>(layer_end_) * ple_d > mp->dims[1]) {
					rc = -EINVAL;
					goto fail;
				}
				const WeightBundle mp_wb = weight_bundle_from_tensor_view(*mp);
				std::vector<uint32_t> part_rows(n_local, ple_d);
				std::vector<WeightSlicePlan> plans;
				int plan_err = 0;
				const SlicePlanStatus status = plan_nway_row_split(
					mp_wb, mp->dims[0], mp->dims[1], base_row_off,
					part_rows.data(), n_local, plans, &plan_err);
				if (status == SlicePlanStatus::Ready) {
					gemma4_ple_model_proj_layers_.resize(n_local);
					for (uint32_t i = 0u; i < n_local; i++) {
						rc = slice_weight_rows(
							*mp,
							base_row_off +
								static_cast<uint64_t>(i) * ple_d,
							ple_d, gemma4_ple_model_proj_layers_[i]);
						if (rc != 0)
							goto fail;
					}
				} else if (status == SlicePlanStatus::Unsliceable) {
					rc = validate_materialized_weight_bundle(mp_wb, mp->dims[0],
					                                         mp->dims[1]);
					if (rc != 0)
						goto fail;
					gemma4_ple_model_proj_layers_.clear();
					gemma4_ple_model_proj_fused_ = *mp;
					gemma4_ple_model_proj_is_fused_ = true;
				} else {
					rc = (plan_err != 0) ? plan_err : -EINVAL;
					goto fail;
				}
			} else if (mp->ndims == 3u && mp->dims[1] == ple_d &&
			           layer_end_ <= mp->dims[2]) {
				gemma4_ple_model_proj_layers_.resize(n_local);
				for (uint32_t i = 0u; i < n_local; i++) {
					TensorView sliced{};
					rc = slice_weight_expert_2d(*mp, layer_start_ + i, 0u,
					                            ple_d, sliced);
					if (rc != 0)
						goto fail;
					rc = validate_materialized_weight_bundle(
						weight_bundle_from_tensor_view(sliced),
						cfg_.d_model, ple_d);
					if (rc != 0)
						goto fail;
					gemma4_ple_model_proj_layers_[i] = std::move(sliced);
				}
			} else {
				rc = -EINVAL;
				goto fail;
			}
		}
		has_gemma4_ple_ = true;
	}

	if (manifest.altup.present) {
		rc = upload_altup_projections(manifest.altup);
		if (rc != 0)
			goto fail;
	}

	if (cfg_.is_bidirectional() &&
	    (cfg_.head_dim == 0u || cfg_.head_dim > 256u || cfg_.n_kv_heads == 0u ||
	     (cfg_.n_heads % cfg_.n_kv_heads) != 0u)) {
		CINDER_LOG_ERROR(log_component(),
		                 "unsupported bidirectional attention geometry "
		                 "(heads=%u kv_heads=%u head_dim=%u)",
		                 cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim);
		rc = -ENOTSUP;
		goto fail;
	}

	if (manifest.has_embed) {
		rc = upload_matrix_weight(*manifest.token_embd, token_embd_);
		if (rc != 0)
			goto fail;
		if (!quant_registry_.supports_embed(token_embd_)) {
			rc = -ENOTSUP;
			goto fail;
		}
	}

	enc_embed_extras_ = false;
	if (manifest.has_embed) {
		if (manifest.position_embd) {
			rc = upload_f32_tensor(manifest.position_embd, 0u, position_embd_);
			if (rc != 0)
				goto fail;
			position_rows_ = manifest.position_embd->dims[1];
		}
		if (manifest.token_type_embd) {
			rc = upload_f32_tensor(manifest.token_type_embd, 0u, token_type_embd_);
			if (rc != 0)
				goto fail;
			type_rows_ = manifest.token_type_embd->dims[1];
		}
		if (manifest.token_embd_norm) {
			rc = upload_f32_tensor(manifest.token_embd_norm, cfg_.d_model,
			                       token_embd_norm_w_);
			if (rc != 0)
				goto fail;
		}
		if (manifest.token_embd_norm_bias) {
			rc = upload_f32_tensor(manifest.token_embd_norm_bias, cfg_.d_model,
			                       token_embd_norm_b_);
			if (rc != 0)
				goto fail;
		}
		enc_embed_extras_ = position_embd_ || token_type_embd_ || token_embd_norm_w_ ||
		                    cfg_.encoder.embed_scale != 1.0f;
	}

	if (manifest.has_head) {
		if (manifest.hc_head.valid) {
			rc = upload_mhc_block(manifest.hc_head, hc_head_);
			if (rc != 0)
				goto fail;
		} else if (manifest.output_norm) {
			rc = upload_f32_tensor(manifest.output_norm, cfg_.d_model, output_norm_w_);
			if (rc != 0)
				goto fail;
			if (manifest.output_norm_bias) {
				rc = upload_f32_tensor(manifest.output_norm_bias, cfg_.d_model,
				                       output_norm_b_);
				if (rc != 0)
					goto fail;
			}
		}

		if (manifest.tied_lm_head && token_embd_.valid()) {
			lm_head_ = token_embd_;
			lm_head_aliased_ = true;
		} else if (manifest.has_lm_head && manifest.lm_head) {
			lm_head_aliased_ = false;
			rc = upload_matrix_weight(*manifest.lm_head, lm_head_);
			if (rc != 0)
				goto fail;
		} else {
			lm_head_ = {};
			lm_head_aliased_ = false;
		}
	}

	moe_slice_ = slice;
	if (slice.cache_slots > 0u)
		moe_cache_.init(cfg_.n_layers, slice.cold_tier, slice.promote_threshold);

	layers_.resize(manifest.layers.size());
	for (size_t i = 0u; i < manifest.layers.size(); i++) {
		rc = upload_layer(manifest.layers[i], layers_[i]);
		if (rc != 0)
			goto fail;
		layers_[i].ffn_sparsity_std_mul =
			cfg_.layer_activation_sparsity_mul(layer_start_ + static_cast<uint32_t>(i));
	}
	tag_model_lora_keys();

	if (manifest.mtp.present) {
		rc = upload_mtp_block(manifest.mtp);
		if (rc != 0)
			goto fail;
	}

	/* YaRN-aware RoPE pair frequencies of the MLA positional branch (absent for NoPE). */
	if (!experts_only_ && cfg_.uses_mla() && (manifest.has_any_mla || manifest.mtp.present)) {
		std::vector<float> inv_freq;
		mla_rope_inv_freq(cfg_.mla, cfg_.rope_theta, inv_freq);
		if (!inv_freq.empty()) {
			rc = upload_raw_dev_rc(inv_freq.data(), inv_freq.size() * sizeof(float),
			                       mla_inv_freq_buf_);
			if (rc != 0)
				goto fail;
		}
	}

	/* MRoPE axis LUT: also on shards without full-attention layers, so set_mrope_positions() accepts them. */
	if (!experts_only_ && !cfg_.uses_mla() && !cfg_.is_inkling2() && cfg_.has_mrope()) {
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
		if (rdim >= 2u) {
			std::vector<uint8_t> lut;
			vision_build_mrope_axis_lut(cfg_.mrope, rdim, lut);
			rc = upload_raw_dev_rc(lut.data(), lut.size(), mrope_axis_lut_buf_);
			if (rc != 0)
				goto fail;
		}
	}

	/* Generalized RoPE (None / Linear / Llama 3 / YaRN / Proportional) inverse-frequency tables. */
	if (!experts_only_ && !cfg_.uses_mla() && !cfg_.is_inkling2() &&
	    (!cfg_.is_bidirectional() || cfg_.encoder.use_rope) &&
	    (has_any_full_ || (mtp_.loaded && mtp_.layer.kind == LayerKind::FullAttention))) {
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
		if (rdim >= 2u) {
			std::vector<float> tbl;
			rc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling, tbl,
			                           rope_mscale_);
			if (rc != 0)
				goto fail;
			rc = upload_raw_dev_rc(tbl.data(), tbl.size() * sizeof(float),
			                       d_rope_inv_freq_);
			if (rc != 0)
				goto fail;
			uint32_t local_rdim = rdim;
			bool has_swa_layer = false;
			for (uint32_t l = 0u; l < cfg_.n_layers; l++) {
				if (cfg_.is_swa_layer(l)) {
					has_swa_layer = true;
					if (!cfg_.layer_head_dims.empty())
						local_rdim = cfg_.head_dim_for_layer(l);
					break;
				}
			}
			const bool need_local_tbl = (cfg_.rope_theta_local > 0.0f) ||
			                            (has_swa_layer && local_rdim != rdim);
			if (need_local_tbl && local_rdim >= 2u) {
				float local_ms = 1.0f;
				const float local_theta = (cfg_.rope_theta_local > 0.0f)
				                                  ? cfg_.rope_theta_local
				                                  : cfg_.rope_theta;
				rc = compute_rope_inv_freq(local_rdim, local_theta,
				                           RopeScalingParams{}, tbl, local_ms);
				if (rc != 0)
					goto fail;
				rc = upload_raw_dev_rc(tbl.data(), tbl.size() * sizeof(float),
				                       d_rope_inv_freq_local_);
				if (rc != 0)
					goto fail;
			}
		}
		if (has_any_qsa_ && cfg_.indexer_head_dim > 0u) {
			const uint32_t idx_hd = cfg_.indexer_head_dim;
			const uint32_t idx_rdim = (cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
			                                  ? cfg_.rotary_dim
			                                  : idx_hd;
			if (idx_rdim >= 2u) {
				float unit_ms = 1.0f;
				std::vector<float> qtbl;
				rc = compute_rope_inv_freq(idx_rdim, cfg_.rope_theta,
				                           RopeScalingParams{}, qtbl, unit_ms);
				if (rc != 0)
					goto fail;
				rc = upload_raw_dev_rc(qtbl.data(), qtbl.size() * sizeof(float),
				                       d_qsa_rope_inv_freq_);
				if (rc != 0)
					goto fail;
			}
		}
	}

	/* Validate per-workgroup LDS footprint against RDNA 4 (gfx1201) 64 KiB LDS limit */
	if (!experts_only_) {
		constexpr size_t kMaxLdsBytes = 65536u;
		const bool need_full_lds =
			!cfg_.uses_mla() &&
			(has_any_full_ ||
		         (mtp_.loaded && mtp_.layer.kind == LayerKind::FullAttention));
		const bool need_linear_lds =
			has_any_linear_ ||
			(mtp_.loaded && mtp_.layer.kind == LayerKind::LinearAttention);
		const bool need_moe_router_lds =
			!cfg_.uses_noaux_tc_router() &&
			(has_any_moe_ || (mtp_.loaded && mtp_.layer.is_moe));
		const bool need_qsa_lds = has_any_qsa_ || (mtp_.loaded && mtp_.layer.has_qsa);

		if (need_full_lds) {
			const uint32_t max_hd = cfg_.max_head_dim();
			const size_t attn_dyn =
				(4u * static_cast<size_t>(max_hd) * sizeof(float) + 15u) &
				~size_t{15u};
			const size_t attn_lds =
				attn_dyn + 16u * sizeof(float); /* sh_m[8] + sh_l[8] */
			if (attn_lds > kMaxLdsBytes) {
				CINDER_LOG_ERROR(log_component(),
				                 "head_dim=%u requires %zu B LDS (max %zu B)",
				                 max_hd, attn_lds, kMaxLdsBytes);
				rc = -EINVAL;
				goto fail;
			}
			if (max_hd > 512u) {
				CINDER_LOG_ERROR(log_component(),
				                 "head_dim=%u exceeds max supported 512", max_hd);
				rc = -ENOTSUP;
				goto fail;
			}
		}
		if (need_linear_lds) {
			const size_t dn_dyn = ((2u * static_cast<size_t>(cfg_.ssm_key_dim) +
			                        static_cast<size_t>(cfg_.ssm_val_dim)) *
			                               sizeof(float) +
			                       15u) &
			                      ~size_t{15u};
			const size_t dn_lds =
				dn_dyn + 64u * sizeof(float); /* sh_red0[32] + sh_red1[32] */
			if (dn_lds > kMaxLdsBytes) {
				CINDER_LOG_ERROR(log_component(),
				                 "DeltaNet requires %zu B LDS (max %zu B)", dn_lds,
				                 kMaxLdsBytes);
				rc = -EINVAL;
				goto fail;
			}
		}
		if (need_moe_router_lds) {
			const size_t router_dyn =
				(static_cast<size_t>(cfg_.n_experts) * sizeof(float) + 15u) &
				~size_t{15u};
			const size_t router_lds =
				router_dyn + 64u * sizeof(float); /* sh_red[32] + sh_red2[32] */
			if (router_lds > kMaxLdsBytes) {
				CINDER_LOG_ERROR(log_component(),
				                 "moe_router_topk n_experts=%u requires "
				                 "%zu B LDS (max %zu B)",
				                 cfg_.n_experts, router_lds, kMaxLdsBytes);
				rc = -EINVAL;
				goto fail;
			}
		}
		if (need_qsa_lds) {
			const size_t qsa_dyn =
				(static_cast<size_t>(cfg_.indexer_head_dim) * sizeof(float) + 15u) &
				~size_t{15u};
			const size_t qsa_lds = qsa_dyn + 32u * sizeof(float); /* sh_red[32] */
			if (qsa_lds > kMaxLdsBytes) {
				CINDER_LOG_ERROR(log_component(),
				                 "qsa_pool_keys indexer_head_dim=%u "
				                 "requires %zu B LDS (max %zu B)",
				                 cfg_.indexer_head_dim, qsa_lds, kMaxLdsBytes);
				rc = -EINVAL;
				goto fail;
			}
		}
	}

	{
		BackendStateGeometryOptions opts{};
		opts.magic = spec_.snap_magic;
		opts.experts_only = experts_only_;
		opts.has_mtp = mtp_.loaded;
		opts.mtp_has_dsa = mtp_.loaded && cfg_.is_glm5() && mtp_.layer.has_dsa;
		opts.has_any_ple = has_any_ple_;
		opts.latent_kv = cfg_.uses_mla();
		opts.supports_swa_ring = true;
		opts.bidirectional = cfg_.is_bidirectional();
		opts.guard_swa_by_kv = true;
		BackendStateGeometry geom =
			build_backend_state_geometry(cfg_, layer_start_, layer_end_, opts);
		for (size_t i = 0u; i < geom.layers.size() && i < layers_.size(); ++i) {
			if (!layers_[i].has_qsa || layers_[i].qsa_kpool == 0u) {
				geom.layers[i].has_qsa = false;
				geom.layers[i].qsa_kpool = 0u;
			}
			if (!layers_[i].has_ple || !layers_[i].ple_conv1d_w)
				geom.layers[i].ple_conv_bytes = 0u;
		}
		state_coord_.configure(std::move(geom));
	}
	stage_head_screen(manifest, gguf);

	return 0;

fail:
	clear_weights();
	return rc;
}

} /* namespace cinder::hip_internal */
