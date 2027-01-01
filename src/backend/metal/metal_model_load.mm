/*
 * Cinder: backend/metal/metal_model_load.mm
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/common/backend.h"
#include "backend/metal/internal/metal_backend_impl.h"
#include "backend/metal/metal_residency.h"
#include "backend/metal/metal_runtime.h"
#include "base/log.h"
#include "core/model_config.h"
#include "core/rope_math.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/metal/quant/metal_quant_ops.h"
#include "backend/metal/sidecar_metal.h"
#include "fit/model_memory_geometry.h"

namespace cinder::metal_internal
{

int MetalBackend::load_model(const ModelStore &gguf, const ModelConfig &cfg, uint32_t layer_start,
                             uint32_t layer_end, bool load_embed, bool load_head,
                             const ExpertSlice &slice)
{
	if (!slice.experts_only) {
		for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
			if (cfg.qsa_compress_ratio(l) > 0u && cfg.layer_sliding_window(l) > 0u) {
				std::fprintf(stderr,
				             "MetalBackend: combined QSA sparse attention and "
				             "sliding-window layer %u is not supported\n",
				             l);
				return -ENOTSUP;
			}
			const int32_t kv_src = cfg.kv_source_layer(l);
			if (kv_src >= 0 && (static_cast<uint32_t>(kv_src) < layer_start ||
			                    static_cast<uint32_t>(kv_src) >= layer_end)) {
				CINDER_LOG_ERROR("metal",
				                 "KV-shared layer %u references "
				                 "producer %d outside partition [%u, %u)",
				                 l, kv_src, layer_start, layer_end);
				return -EINVAL;
			}
		}
	}
	ModelWeightManifest manifest;
	WeightLoadPlan plan{layer_start, layer_end, load_embed, load_head, slice};
	int rc = resolve_model_weights(gguf, cfg, plan, manifest);
	if (rc != 0)
		return rc;
	if ((cfg.attn_logit_softcap > 0.0f || cfg.attn_scale_override > 0.0f) &&
	    (manifest.has_any_qsa || manifest.mtp.present)) {
		CINDER_LOG_ERROR("metal", "attention logit softcap / scale override is not "
		                          "supported with QSA sparse attention or MTP");
		return -ENOTSUP;
	}
	if (manifest.has_any_mamba2) {
		/* Per-lane register state holds d_state <= 256; conv history lives in kernel registers. */
		if (cfg.ssm_key_dim == 0u || cfg.ssm_key_dim > 256u || cfg.ssm_conv_kernel == 0u ||
		    cfg.ssm_conv_kernel > 16u || cfg.ssm_key_heads == 0u ||
		    (cfg.ssm_val_heads % cfg.ssm_key_heads) != 0u ||
		    (cfg.effective_ssm_norm_groups() > 0u &&
		     (cfg.ssm_inner_dim % cfg.effective_ssm_norm_groups()) != 0u)) {
			CINDER_LOG_ERROR("metal",
			                 "unsupported Mamba-2 geometry "
			                 "(d_state=%u conv_k=%u "
			                 "heads=%u groups=%u)",
			                 cfg.ssm_key_dim, cfg.ssm_conv_kernel, cfg.ssm_val_heads,
			                 cfg.ssm_key_heads);
			return -ENOTSUP;
		}
	}
	if (manifest.has_any_shortconv &&
	    (cfg.shortconv_l_cache == 0u || cfg.shortconv_l_cache > 16u)) {
		CINDER_LOG_ERROR("metal", "unsupported ShortConv kernel length %u",
		                 cfg.shortconv_l_cache);
		return -ENOTSUP;
	}
	if (manifest.has_any_moe && ffn_activation_is_non_gated(cfg.moe_ffn_act) &&
	    cfg.moe_ffn_act != FfnActivation::ReLU2) {
		CINDER_LOG_ERROR("metal", "non-gated MoE experts support only ReLU^2 on Metal");
		return -ENOTSUP;
	}
	if (cfg.moe_latent_size > 0u && manifest.has_any_moe &&
	    !ffn_activation_is_non_gated(cfg.moe_ffn_act)) {
		CINDER_LOG_ERROR("metal", "latent MoE requires non-gated ReLU^2 experts");
		return -ENOTSUP;
	}
	if (ffn_activation_is_non_gated(cfg.ffn_act) && !cfg.is_bidirectional() &&
	    cfg.ffn_act != FfnActivation::ReLU2) {
		CINDER_LOG_ERROR("metal", "non-gated decoder FFN supports only ReLU^2 on Metal");
		return -ENOTSUP;
	}

	(void)sync();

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

	@autoreleasepool {
		clear_state();
		clear_scratch();
		clear_weights();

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
		has_any_ple_ = manifest.has_any_ple;
		has_any_mla_ = manifest.has_any_mla;
		has_any_kda_ = manifest.has_any_kda;
		has_any_dsa_ = manifest.has_any_dsa;
		max_hc_low_rank_ = manifest.max_hc_low_rank;
		min_qsa_kpool_ = manifest.min_qsa_kpool;
		max_d_ff_ = manifest.max_d_ff;
		max_d_ff_shared_ = manifest.max_d_ff_shared;

		if (slice.cache_slots > 0u) {
			cached_store_ = &gguf;
			moe_cache_slots_req_ = slice.cache_slots;
			moe_cache_.init(cfg_.n_layers, slice.cold_tier, slice.promote_threshold);
		}

		if (cfg_.uses_mla()) {
			rc = prepare_mla_backend();
			if (rc != 0)
				goto fail;
		} else if (cfg_.uses_noaux_tc_router()) {
			rc = ensure_noaux_router_pipeline();
			if (rc != 0)
				goto fail;
		}

		if (cfg_.is_glm5() && !experts_only_) {
			rc = prepare_glm5_backend();
			if (rc != 0)
				goto fail;
		}

		if (manifest.has_embed) {
			rc = upload_matrix_weight(*manifest.token_embd, token_embd_);
			if (rc != 0)
				goto fail;
			if (!quant_reg_.supports_embed(token_embd_)) {
				rc = -ENOTSUP;
				goto fail;
			}

			if (manifest.position_embd) {
				rc = upload_f32_tensor(
					manifest.position_embd,
					static_cast<size_t>(manifest.position_embd->nelements()),
					position_embd_buf_);
				if (rc != 0)
					goto fail;
				position_embd_rows_ = manifest.position_embd->dims[1];
			}
			if (manifest.token_type_embd) {
				rc = upload_f32_tensor(
					manifest.token_type_embd,
					static_cast<size_t>(manifest.token_type_embd->nelements()),
					token_type_embd_buf_);
				if (rc != 0)
					goto fail;
				token_type_rows_ = manifest.token_type_embd->dims[1];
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
		}

		if (manifest.has_head) {
			if (manifest.hc_head.valid) {
				rc = upload_mhc_block(manifest.hc_head, hc_head_);
				if (rc != 0)
					goto fail;
			} else if (manifest.output_norm) {
				rc = upload_f32_tensor(manifest.output_norm, cfg_.d_model,
				                       output_norm_w_);
				if (rc != 0)
					goto fail;
				if (manifest.output_norm_bias) {
					rc = upload_f32_tensor(manifest.output_norm_bias,
					                       cfg_.d_model, output_norm_b_);
					if (rc != 0)
						goto fail;
				}
			}

			if (manifest.tied_lm_head && token_embd_.valid()) {
				lm_head_ = token_embd_;
				lm_head_.retain_buffers();
				rt_.residency().track_weight(lm_head_);
			} else if (manifest.has_lm_head && manifest.lm_head) {
				rc = upload_matrix_weight(*manifest.lm_head, lm_head_);
				if (rc != 0)
					goto fail;
			} else {
				lm_head_ = {};
			}
		}

		/* Lazy mmap-backed PLE table on host (NEVER uploaded to Metal VRAM; single or sharded WeightBundle) */
		if (manifest.has_ple_table) {
			rc = load_ple_sharded_table_from_store(gguf, manifest, cfg_.ple_head_dim,
			                                       ple_table_,
			                                       ple_table_shard_scratch_);
			if (rc != 0)
				goto fail;
			ple_table_scale_ = manifest.ple_table_scale;
		}

		if (manifest.gemma4_ple.present) {
			rc = load_gemma4_ple_weights(gguf, manifest.gemma4_ple);
			if (rc != 0)
				goto fail;
		}

		if (manifest.altup.present) {
			rc = upload_altup_stack(manifest.altup.proj_3d, manifest.altup.proj_list,
			                        altup_proj_);
			if (rc == 0)
				rc = upload_altup_stack(manifest.altup.unembd_proj_3d,
				                        manifest.altup.unembd_proj_list,
				                        altup_unembd_proj_);
			if (rc != 0)
				goto fail;
		}

		layers_.resize(manifest.layers.size());
		for (size_t i = 0u; i < manifest.layers.size(); i++) {
			rc = upload_layer(manifest.layers[i], layers_[i]);
			if (rc != 0)
				goto fail;
		}
		if (moe_cache_.enabled())
			moe_cache_.set_vram_bytes(moe_cache_vram_bytes_);

		if (manifest.mtp.present) {
			rc = upload_mtp_block(manifest.mtp);
			if (rc != 0)
				goto fail;
		}

		{
			const NSUInteger max_tg_mem = [device_ maxThreadgroupMemoryLength];
			if (cfg_.is_bidirectional()) {
				if (cfg_.head_dim > 512u || cfg_.n_kv_heads == 0u ||
				    (cfg_.n_heads % cfg_.n_kv_heads) != 0u ||
				    [pso_bidir_attn_ maxTotalThreadsPerThreadgroup] < 128u) {
					CINDER_LOG_ERROR("metal",
					                 "unsupported bidirectional "
					                 "attention geometry "
					                 "(heads=%u kv_heads=%u head_dim=%u)",
					                 cfg_.n_heads, cfg_.n_kv_heads,
					                 cfg_.head_dim);
					rc = -EINVAL;
					goto fail;
				}
			}
			if (has_any_full_ && !cfg_.uses_mla()) {
				const uint32_t max_hd = cfg_.max_head_dim();
				const size_t attn_dyn =
					align16(4u * static_cast<size_t>(max_hd) * sizeof(float));
				size_t attn_static = std::max({
					static_cast<size_t>(
						[pso_gqa_attn_ staticThreadgroupMemoryLength]),
					static_cast<size_t>(
						[pso_gqa_paged_ staticThreadgroupMemoryLength]),
					static_cast<size_t>([pso_gqa_paged_splitk_
						staticThreadgroupMemoryLength]),
				});
				if (has_any_qsa_ && pso_gqa_attn_sparse_ != nil) {
					attn_static =
						std::max(attn_static,
					                 static_cast<size_t>([pso_gqa_attn_sparse_
								 staticThreadgroupMemoryLength]));
				}
				if (has_any_qsa_ && pso_gqa_attn_sparse_splitk_ != nil) {
					attn_static = std::max(
						attn_static,
						static_cast<size_t>([pso_gqa_attn_sparse_splitk_
							staticThreadgroupMemoryLength]));
				}
				const size_t attn_tg = attn_dyn + attn_static;
				if (attn_tg > static_cast<size_t>(max_tg_mem)) {
					CINDER_LOG_ERROR("metal",
					                 "head_dim=%u requires %zu B "
					                 "threadgroup memory (max %zu B)",
					                 max_hd, attn_tg,
					                 static_cast<size_t>(max_tg_mem));
					rc = -EINVAL;
					goto fail;
				}
			}
			if (has_any_linear_) {
				const size_t dn_dyn =
					align16((2u * static_cast<size_t>(cfg_.ssm_key_dim) +
				                 static_cast<size_t>(cfg_.ssm_val_dim)) *
				                sizeof(float));
				const size_t dn_static = std::max(
					static_cast<size_t>(
						[pso_deltanet_ staticThreadgroupMemoryLength]),
					static_cast<size_t>([pso_deltanet_batched_
						staticThreadgroupMemoryLength]));
				const size_t dn_tg = dn_dyn + dn_static;
				if (dn_tg > static_cast<size_t>(max_tg_mem)) {
					CINDER_LOG_ERROR("metal",
					                 "DeltaNet requires %zu B "
					                 "threadgroup memory (max %zu B)",
					                 dn_tg, static_cast<size_t>(max_tg_mem));
					rc = -EINVAL;
					goto fail;
				}
			}
		}

		if (!cfg_.uses_mla() && !cfg_.is_inkling2() && cfg_.encoder.use_rope) {
			const uint32_t rdim =
				(cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
			if (rdim >= 2u) {
				std::vector<float> tbl;
				rc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling,
				                           tbl, rope_mscale_);
				if (rc != 0)
					goto fail;
				rc = upload_rope_table(tbl, rope_inv_freq_buf_);
				if (rc != 0)
					goto fail;
				if (cfg_.rope_theta_local > 0.0f) {
					float local_ms = 1.0f;
					uint32_t local_rdim = rdim;
					if (!cfg_.layer_head_dims.empty()) {
						for (uint32_t l = 0u; l < cfg_.n_layers; l++) {
							if (cfg_.is_swa_layer(l)) {
								local_rdim =
									cfg_.head_dim_for_layer(l);
								break;
							}
						}
					}
					rc = compute_rope_inv_freq(
						local_rdim, cfg_.rope_theta_local,
						RopeScalingParams{}, tbl, local_ms);
					if (rc != 0)
						goto fail;
					rc = upload_rope_table(tbl, rope_inv_freq_local_buf_);
					if (rc != 0)
						goto fail;
				}
			}
			/* 3D MRoPE: per-rotary-pair axis LUT (0 = T, 1 = H, 2 = W). */
			if (cfg_.has_mrope() && rdim >= 2u) {
				std::vector<uint8_t> lut;
				vision_build_mrope_axis_lut(cfg_.mrope, rdim, lut);
				if (lut.size() != static_cast<size_t>(rdim / 2u)) {
					rc = -EINVAL;
					goto fail;
				}
				release_buf(mrope_axis_lut_buf_);
				mrope_axis_lut_buf_ = upload_raw_buf(lut.data(), lut.size());
				if (mrope_axis_lut_buf_ == nil) {
					rc = -ENOMEM;
					goto fail;
				}
			}
			bool any_qsa = false;
			for (const auto &lw : layers_)
				any_qsa = any_qsa || (lw.has_qsa && lw.qsa_kpool > 0u);
			if (any_qsa && cfg_.indexer_head_dim >= 2u) {
				const uint32_t idx_hd = cfg_.indexer_head_dim;
				const uint32_t idx_rdim =
					(cfg_.rotary_dim > 0u && cfg_.rotary_dim < idx_hd)
						? cfg_.rotary_dim
						: idx_hd;
				float qsa_ms = 1.0f;
				std::vector<float> tbl;
				rc = compute_rope_inv_freq(idx_rdim, cfg_.rope_theta,
				                           RopeScalingParams{}, tbl, qsa_ms);
				if (rc != 0)
					goto fail;
				rc = upload_rope_table(tbl, qsa_rope_inv_freq_buf_);
				if (rc != 0)
					goto fail;
			}
		}

		rebuild_weight_slot_keys();

		{
			BackendStateGeometryOptions opts{};
			opts.magic = kSnapMagicMetal;
			opts.experts_only = experts_only_;
			opts.has_mtp = mtp_.loaded;
			opts.mtp_has_dsa = mtp_.loaded && cfg_.is_glm5();
			opts.has_any_ple = has_any_ple_;
			opts.require_4b_align = true;
			opts.latent_kv = cfg_.uses_mla();
			opts.require_mtl_buffer = true;
			opts.supports_swa_ring = true;
			opts.bidirectional = cfg_.is_bidirectional();
			opts.mla_single_kv_head = true;
			BackendStateGeometry geom =
				build_backend_state_geometry(cfg_, layer_start_, layer_end_, opts);
			for (size_t i = 0u; i < geom.layers.size() && i < layers_.size(); ++i) {
				if (!layers_[i].has_qsa || layers_[i].qsa_kpool == 0u) {
					geom.layers[i].has_qsa = false;
					geom.layers[i].qsa_kpool = 0u;
				}
				if (!layers_[i].has_ple)
					geom.layers[i].ple_conv_bytes = 0u;
			}
			state_coord_.configure(std::move(geom));
		}

		stage_head_screen(manifest, gguf);
		rt_.residency().commit_if_dirty();
		return 0;

	fail:
		clear_weights();
		return rc;
	}
}

int MetalBackend::upload_rope_table(const std::vector<float> &tbl, id<MTLBuffer> &out)
{
	release_buf(out);
	out = alloc_shared_buf(tbl.size() * sizeof(float));
	if (out == nil)
		return -ENOMEM;
	std::memcpy([out contents], tbl.data(), tbl.size() * sizeof(float));
	return 0;
}

void MetalBackend::clear_weights()
{
	release_buf(rope_inv_freq_buf_);
	release_buf(mrope_axis_lut_buf_);
	clear_pending_multimodal();
	slot_mrope_delta_.clear();
	release_buf(rope_inv_freq_local_buf_);
	release_buf(qsa_rope_inv_freq_buf_);
	rope_mscale_ = 1.0f;
	free_weight(token_embd_);
	free_weight(lm_head_);
	clear_head_screen_weights();
	free_buf(output_norm_w_);
	release_buf(output_norm_b_);
	release_buf(position_embd_buf_);
	release_buf(token_type_embd_buf_);
	release_buf(token_embd_norm_w_);
	release_buf(token_embd_norm_b_);
	position_embd_rows_ = 0u;
	token_type_rows_ = 0u;
	any_fused_qkv_ = false;
	any_fused_gate_up_ = false;
	fused_pair_max_dim_ = 0u;
	release_mhc_weights(hc_head_);

	for (auto &lw : layers_)
		release_layer_weights(lw);
	layers_.clear();
	cached_store_ = nullptr;
	moe_cache_.reset();
	moe_cache_slots_req_ = 0u;
	moe_cache_vram_bytes_ = 0u;
	moe_wave_plan_.clear();
	moe_host_ids_.clear();
	moe_host_weights_.clear();
	moe_slice_scratch_.clear();
	moe_cpu_act_scratch_.clear();
	moe_bias_scratch_.clear();
	moe_bias_plane_scratch_.clear();
	moe_bias_f32_scratch_.clear();
	free_buf(moe_wave_tmp_buf_);
	moe_wave_tmp_cap_ = 0u;
	layer_start_ = 0u;
	layer_end_ = 0u;
	exp_start_ = 0u;
	exp_end_ = 0u;
	max_hc_low_rank_ = 0u;
	has_embed_ = false;
	has_head_ = false;
	has_any_full_ = false;
	has_any_linear_ = false;
	has_any_mamba2_ = false;
	has_any_shortconv_ = false;
	has_any_gate_ = false;
	has_any_moe_ = false;
	has_any_moe_gu_bias_ = false;
	has_any_moe_non_gated_ = false;
	has_any_shexp_ = false;
	has_any_qsa_ = false;
	has_any_ple_ = false;
	has_any_mla_ = false;
	has_any_kda_ = false;
	has_any_dsa_ = false;
	mla_flash_ok_ = false;
	release_buf(mla_inv_freq_buf_);
	experts_only_ = false;
	min_qsa_kpool_ = 0u;
	max_d_ff_ = 0u;
	max_d_ff_shared_ = 0u;
	mtp_h_tokens_ = 0u;
	h_nextn_tokens_ = 0u;
	h_nextn_first_t_ = 0u;
	last_hidden_tokens_ = 0u;
	split_pre_hidden_.clear();
	split_batched_ = false;
	release_buf(mtp_h_buf_);
	mtp_h_cap_ = 0u;

	release_buf(mtp_.enorm_w);
	release_buf(mtp_.hnorm_w);
	release_buf(mtp_.head_norm_w);
	release_weight(mtp_.eh_proj);
	release_mhc_weights(mtp_.hc_head);
	release_layer_weights(mtp_.layer);
	mtp_.loaded = false;
	mtp_.enorm_dim = 0u;
	mtp_.hnorm_dim = 0u;

	if (sidecar_host_)
		sidecar_host_->clear();
	clear_tap_stage();
	clear_lora_adapters();
	ple_table_.clear();
	ple_table_shard_scratch_.clear();
	ple_table_scale_ = 1.0f;
	for (auto &w : gemma4_ple_model_proj_layers_)
		free_weight(w);
	gemma4_ple_model_proj_layers_.clear();
	free_weight(gemma4_ple_model_proj_fused_);
	gemma4_ple_model_proj_is_fused_ = false;
	free_buf(gemma4_ple_fused_out_buf_);
	gemma4_ple_fused_out_cap_bytes_ = 0u;
	release_buf(gemma4_ple_proj_norm_w_);
	gemma4_ple_tok_view_ = TensorView{};
	gemma4_ple_tok_bundle_ = WeightBundle{};
	gemma4_ple_emb_bundle_ = WeightBundle{};
	gemma4_ple_tok_scratch_.clear();
	gemma4_ple_emb_scratch_.clear();
	gemma4_ple_tok_ndims_ = 0u;
	gemma4_ple_cur_tokens_ = 0u;
	has_gemma4_ple_ = false;
	for (auto &w : altup_proj_)
		free_weight(w);
	altup_proj_.clear();
	for (auto &w : altup_unembd_proj_)
		free_weight(w);
	altup_unembd_proj_.clear();
	state_coord_.reset_all_metadata();
}

} /* namespace cinder::metal_internal */
