/*
 * Cinder: backend/cpu/model_load.cpp
 */
#include "backend/cpu/internal/cpu_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/common/backend_state_coordinator.h"
#include "backend/cpu/internal/cpu_math_helpers.h"
#include "core/mla_model.h"
#include "core/model_config.h"
#include "core/rope_math.h"
#include "fit/model_memory_geometry.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace cinder::cpu_internal
{

int CpuRefBackend::load_model(const ModelStore &store, const ModelConfig &cfg, uint32_t layer_start,
                              uint32_t layer_end, bool load_embed, bool load_head,
                              const ExpertSlice &slice)
{
	if (!slice.experts_only) {
		for (uint32_t l = layer_start; l < layer_end && l < cfg.n_layers; l++) {
			const int32_t kv_src = cfg.kv_source_layer(l);
			if (kv_src >= 0 && (static_cast<uint32_t>(kv_src) < layer_start ||
			                    static_cast<uint32_t>(kv_src) >= layer_end))
				return -EINVAL;
		}
	}

	ModelWeightManifest manifest;
	WeightLoadPlan plan{layer_start, layer_end, load_embed, load_head, slice};
	int rc = resolve_model_weights(store, cfg, plan, manifest);
	if (rc != 0)
		return rc;

	clear_weights();

	cfg_ = cfg;
	layer_start_ = layer_start;
	layer_end_ = layer_end;
	experts_only_ = manifest.experts_only;
	exp_start_ = manifest.exp_start;
	exp_end_ = manifest.exp_end;
	has_embed_ = manifest.has_embed;
	has_head_ = manifest.has_head;

	/* Host mmap-backed lazy PLE embedding table (single or sharded format-agnostic WeightBundle) */
	if (manifest.has_ple_table) {
		rc = load_ple_sharded_table_from_store(store, manifest, cfg_.ple_head_dim,
		                                       ple_table_, ple_table_shard_scratch_);
		if (rc != 0)
			goto fail;
		ple_scale_ = manifest.ple_table_scale;
		has_ple_embd_ = true;
	}

	if (manifest.gemma4_ple.present) {
		const TensorView *pt = materialize_view(store, manifest.gemma4_ple.token_embd);
		const TensorView *mp = materialize_view(store, manifest.gemma4_ple.model_proj);
		const TensorView *he = materialize_view(store, manifest.gemma4_ple.host_embed);
		if (!pt || !mp || !he) {
			rc = -EIO;
			goto fail;
		}
		rc = load_f32_vec(store, manifest.gemma4_ple.proj_norm, gemma4_ple_proj_norm_w_);
		if (rc != 0)
			goto fail;
		gemma4_ple_tok_embd_ = *pt;
		gemma4_ple_host_embed_ = *he;
		const uint32_t n_local = layer_end_ - layer_start_;
		gemma4_ple_model_proj_layers_.clear();
		gemma4_ple_model_proj_fused_ = TensorView{};
		gemma4_ple_model_proj_is_fused_ = false;
		if (mp->ndims == 2u) {
			const uint64_t total_ple_cols =
				static_cast<uint64_t>(cfg_.n_layers) * cfg_.gemma4_ple_dim;
			if (n_local == 0u) {
				const WeightBundle mp_b = weight_bundle_from_tensor_view(*mp);
				if (mp->dims[0] != cfg_.d_model || mp->dims[1] != total_ple_cols ||
				    mp_b.format != mp->format || mp_b.ggml_type != mp->type) {
					rc = -EINVAL;
					goto fail;
				}
				rc = validate_materialized_weight_bundle(mp_b, cfg_.d_model,
				                                         total_ple_cols);
				if (rc != 0)
					goto fail;
			} else {
				std::vector<uint32_t> parts(n_local, cfg_.gemma4_ple_dim);
				int split_rc = 0;
				const SlicePlanStatus st = try_split_tensor_rows(
					*mp, cfg_.d_model, total_ple_cols,
					static_cast<uint64_t>(layer_start_) * cfg_.gemma4_ple_dim,
					parts.data(), n_local, gemma4_ple_model_proj_layers_,
					split_rc);
				if (st == SlicePlanStatus::Unsliceable) {
					gemma4_ple_model_proj_fused_ = *mp;
					gemma4_ple_model_proj_is_fused_ = true;
				} else if (st != SlicePlanStatus::Ready) {
					rc = (split_rc != 0) ? split_rc : -EINVAL;
					goto fail;
				}
			}
		} else if (mp->ndims == 3u) {
			rc = validate_weight_expert(mp, cfg_.d_model, cfg_.gemma4_ple_dim,
			                            cfg_.n_layers);
			if (rc != 0)
				goto fail;
			gemma4_ple_model_proj_layers_.resize(n_local);
			for (uint32_t i = 0u; i < n_local; i++) {
				const uint32_t gl = layer_start_ + i;
				rc = slice_weight_expert_2d(*mp, gl, 0u, 0u,
				                            gemma4_ple_model_proj_layers_[i]);
				if (rc != 0)
					goto fail;
			}
		} else {
			rc = -EINVAL;
			goto fail;
		}
		has_gemma4_ple_ = true;
	}

	if (manifest.altup.present) {
		const uint32_t n_extra = cfg_.altup_num_inputs - 1u;
		if (manifest.altup.proj_3d || !manifest.altup.proj_list.empty()) {
			altup_proj_.resize(n_extra);
			if (manifest.altup.proj_3d) {
				const TensorView *p3 =
					materialize_view(store, manifest.altup.proj_3d);
				if (!p3) {
					rc = -EIO;
					goto fail;
				}
				for (uint32_t k = 0u; k < n_extra; k++) {
					rc = slice_weight_expert_2d(*p3, k, 0u, 0u, altup_proj_[k]);
					if (rc != 0)
						goto fail;
				}
			} else {
				for (uint32_t k = 0u; k < n_extra; k++) {
					const TensorView *pk = materialize_view(
						store, manifest.altup.proj_list[k]);
					if (!pk) {
						rc = -EIO;
						goto fail;
					}
					altup_proj_[k] = *pk;
				}
			}
		}
		if (manifest.altup.unembd_proj_3d || !manifest.altup.unembd_proj_list.empty()) {
			altup_unembd_proj_.resize(n_extra);
			if (manifest.altup.unembd_proj_3d) {
				const TensorView *u3 =
					materialize_view(store, manifest.altup.unembd_proj_3d);
				if (!u3) {
					rc = -EIO;
					goto fail;
				}
				for (uint32_t k = 0u; k < n_extra; k++) {
					rc = slice_weight_expert_2d(*u3, k, 0u, 0u,
					                            altup_unembd_proj_[k]);
					if (rc != 0)
						goto fail;
				}
			} else {
				for (uint32_t k = 0u; k < n_extra; k++) {
					const TensorView *uk = materialize_view(
						store, manifest.altup.unembd_proj_list[k]);
					if (!uk) {
						rc = -EIO;
						goto fail;
					}
					altup_unembd_proj_[k] = *uk;
				}
			}
		}
		has_altup_ = true;
	}

	if (manifest.has_embed) {
		const TensorView *emb = materialize_view(store, manifest.token_embd);
		if (!emb) {
			rc = -EIO;
			goto fail;
		}
		token_embd_ = *emb;
		if (manifest.position_embd) {
			const TensorView *pe = materialize_view(store, manifest.position_embd);
			if (!pe) {
				rc = -EIO;
				goto fail;
			}
			position_embd_ = *pe;
			has_position_embd_ = true;
		}
		if (manifest.token_type_embd) {
			const TensorView *te = materialize_view(store, manifest.token_type_embd);
			if (!te) {
				rc = -EIO;
				goto fail;
			}
			token_type_embd_ = *te;
			has_token_type_embd_ = true;
		}
		if (manifest.token_embd_norm) {
			rc = load_f32_vec(store, manifest.token_embd_norm, token_embd_norm_w_);
			if (rc != 0)
				goto fail;
		}
		if (manifest.token_embd_norm_bias) {
			rc = load_f32_vec(store, manifest.token_embd_norm_bias, token_embd_norm_b_);
			if (rc != 0)
				goto fail;
		}
	}

	has_lm_head_ = false;
	if (manifest.has_head) {
		if (manifest.hc_head.valid) {
			rc = load_hc_from_manifest(store, manifest.hc_head, output_hc_head_);
			if (rc != 0)
				goto fail;
		} else if (manifest.output_norm) {
			rc = load_f32_vec(store, manifest.output_norm, output_norm_w_);
			if (rc != 0)
				goto fail;
			if (manifest.output_norm_bias) {
				rc = load_f32_vec(store, manifest.output_norm_bias, output_norm_b_);
				if (rc != 0)
					goto fail;
			}
		}

		if (manifest.has_lm_head && manifest.lm_head) {
			const TensorView *head = materialize_view(store, manifest.lm_head);
			if (!head) {
				rc = -EIO;
				goto fail;
			}
			lm_head_ = *head;
			has_lm_head_ = true;
		}
	}
	layers_.resize(manifest.layers.size());
	for (size_t i = 0u; i < manifest.layers.size(); i++) {
		rc = load_layer_from_manifest(store, manifest.layers[i], layers_[i]);
		if (rc != 0)
			goto fail;
		layers_[i].ffn_sparsity_std_mul =
			cfg_.layer_activation_sparsity_mul(layer_start_ + static_cast<uint32_t>(i));
	}

	if (manifest.mtp.present) {
		rc = load_mtp_from_manifest(store, manifest.mtp);
		if (rc != 0)
			goto fail;
		has_mtp_ = true;
	}

	if (cfg_.uses_mla())
		mla_rope_inv_freq(cfg_.mla, cfg_.rope_theta, mla_inv_freq_);
	else if (!cfg_.is_inkling2() && cfg_.encoder.use_rope) {
		const uint32_t rdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
		if (rdim >= 2u) {
			rc = compute_rope_inv_freq(rdim, cfg_.rope_theta, cfg_.rope_scaling,
			                           rope_inv_freq_, rope_mscale_);
			if (rc != 0)
				goto fail;
			if (cfg_.rope_theta_local > 0.0f) {
				float local_ms = 1.0f;
				uint32_t local_rdim = rdim;
				if (!cfg_.layer_head_dims.empty()) {
					for (uint32_t l = 0u; l < cfg_.n_layers; l++) {
						if (cfg_.is_swa_layer(l)) {
							local_rdim = cfg_.head_dim_for_layer(l);
							break;
						}
					}
				}
				rc = compute_rope_inv_freq(local_rdim, cfg_.rope_theta_local,
				                           RopeScalingParams{},
				                           rope_inv_freq_local_, local_ms);
				if (rc != 0)
					goto fail;
			}
		}
	}

	mrope_axis_lut_.clear();
	if (cfg_.has_mrope()) {
		const uint32_t mrdim = (cfg_.rotary_dim > 0u) ? cfg_.rotary_dim : cfg_.head_dim;
		vision_build_mrope_axis_lut(cfg_.mrope, mrdim, mrope_axis_lut_);
	}

	{
		BackendStateGeometryOptions opts{};
		opts.magic = kSnapMagicCpu;
		opts.experts_only = experts_only_;
		opts.has_mtp = has_mtp_;
		opts.mtp_has_dsa = has_mtp_ && cfg_.is_glm5();
		opts.has_any_ple = has_ple_embd_;
		opts.latent_kv = cfg_.uses_mla();
		opts.supports_swa_ring = true;
		opts.bidirectional = cfg_.is_bidirectional();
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

	return 0;

fail:
	clear_weights();
	return rc;
}

void CpuRefBackend::clear_weights()
{
	clear_sidecars();
	lora_adapters_.clear();
	active_lora_bindings_.clear();
	active_lora_by_weight_.clear();
	token_embd_ = TensorView{};
	position_embd_ = TensorView{};
	token_type_embd_ = TensorView{};
	has_position_embd_ = false;
	has_token_type_embd_ = false;
	token_embd_norm_w_.clear();
	token_embd_norm_b_.clear();
	lm_head_ = TensorView{};
	has_lm_head_ = false;
	ple_table_.clear();
	ple_table_shard_scratch_.clear();
	has_gemma4_ple_ = false;
	gemma4_ple_tok_embd_ = TensorView{};
	gemma4_ple_host_embed_ = TensorView{};
	gemma4_ple_model_proj_layers_.clear();
	gemma4_ple_model_proj_fused_ = TensorView{};
	gemma4_ple_model_proj_is_fused_ = false;
	gemma4_ple_proj_norm_w_.clear();
	gemma4_ple_cur_.clear();
	has_altup_ = false;
	altup_proj_.clear();
	altup_unembd_proj_.clear();
	output_norm_w_.clear();
	output_norm_b_.clear();
	mla_inv_freq_.clear();
	rope_inv_freq_.clear();
	rope_inv_freq_local_.clear();
	mrope_axis_lut_.clear();
	slot_mrope_delta_.clear();
	pending_mrope_pos_.clear();
	pending_bidir_max_k_.clear();
	pending_deepstack_.clear();
	rope_mscale_ = 1.0f;
	output_hc_head_ = CpuHcBlock{};
	layers_.clear();
	paged_kv_layers_.clear();
	state_coord_.reset_all_metadata();
	slot_states_.clear();
	slot_ple_tok_hist_.clear();
	owned_blobs_.clear();
	materialized_views_.clear();
	resolved_cache_.clear();
	max_seq_len_ = 0u;
	layer_start_ = 0u;
	layer_end_ = 0u;
	experts_only_ = false;
	exp_start_ = 0u;
	exp_end_ = 0u;
	has_embed_ = false;
	has_head_ = false;
	has_ple_embd_ = false;
	ple_scale_ = 1.0f;
	split_layer_ = 0xFFFFFFFFu;
	split_n_tokens_ = 0u;
	has_mtp_ = false;
	mtp_has_hc_head_ = false;
	mtp_enorm_w_.clear();
	mtp_hnorm_w_.clear();
	mtp_shared_head_norm_w_.clear();
	mtp_hc_head_ = CpuHcBlock{};
	mtp_layer_ = CpuLayerWeights{};
	mtp_state_ = CpuLayerState{};
	mtp_h_nextn_.clear();
	h_nextn_.clear();
	h_nextn_tokens_ = 0u;
	recurrent_history_enabled_ = false;
	recurrent_history_slots_ = 0u;
}

const TensorView *CpuRefBackend::materialize_view(const ModelStore &store,
                                                  const TensorView *tv) const
{
	if (!tv)
		return nullptr;
	auto it = resolved_cache_.find(tv);
	if (it != resolved_cache_.end())
		return it->second;
	std::vector<std::vector<uint8_t>> plane_scratch;
	WeightBundle wb{};
	if (store.materialize_bundle(*tv, plane_scratch, wb, nullptr) != 0)
		return nullptr;

	auto bundle_matches_view = [&](const WeightBundle &b) -> bool {
		if (!b.materialized || !tv->bundle.materialized)
			return false;
		if (b.format != tv->bundle.format || b.ggml_type != tv->bundle.ggml_type ||
		    b.n_planes != tv->bundle.n_planes || b.bits != tv->bundle.bits ||
		    b.group_size != tv->bundle.group_size ||
		    b.format_flags != tv->bundle.format_flags ||
		    b.format_meta[0] != tv->bundle.format_meta[0] ||
		    b.format_meta[1] != tv->bundle.format_meta[1] || b.n_planes == 0u)
			return false;
		for (uint32_t p = 0u; p < b.n_planes; p++) {
			const WeightPlane &a = b.planes[p];
			const WeightPlane &c = tv->bundle.planes[p];
			if (a.data != c.data || a.nbytes != c.nbytes ||
			    a.row_bytes != c.row_bytes || a.expert_stride != c.expert_stride ||
			    a.dtype != c.dtype)
				return false;
		}
		return b.planes[0].data == tv->data && b.planes[0].nbytes == tv->nbytes;
	};

	if (plane_scratch.empty() && bundle_matches_view(wb)) {
		resolved_cache_[tv] = tv;
		return tv;
	}

	TensorView mv = *tv;
	mv.bundle = wb;
	for (auto &buf : plane_scratch) {
		if (buf.empty())
			continue;
		const uint8_t *old_base = buf.data();
		const size_t old_size = buf.size();
		owned_blobs_.push_back(std::move(buf));
		const uint8_t *new_base = owned_blobs_.back().data();
		for (uint32_t p = 0u; p < mv.bundle.n_planes; p++) {
			const uint8_t *pd = mv.bundle.planes[p].data;
			if (pd >= old_base && pd <= old_base + old_size) {
				const size_t off = static_cast<size_t>(pd - old_base);
				mv.bundle.planes[p].data = new_base + off;
			}
		}
	}
	if (mv.bundle.n_planes > 0u) {
		mv.data = mv.bundle.planes[0].data;
		mv.nbytes = mv.bundle.planes[0].nbytes;
	}
	materialized_views_.push_back(std::move(mv));
	const TensorView *res = &materialized_views_.back();
	resolved_cache_[tv] = res;
	return res;
}

int CpuRefBackend::load_f32_vec(const ModelStore &store, const TensorView *tv,
                                std::vector<float> &out) const
{
	const TensorView *mv = materialize_view(store, tv);
	if (!mv)
		return -EIO;
	return load_weight_f32(mv, out);
}

int CpuRefBackend::load_ple_norm_tiled(const ModelStore &store, const TensorView *tv, size_t hc_dim,
                                       std::vector<float> &out) const
{
	if (!tv) {
		out.assign(hc_dim, 1.0f);
		return 0;
	}
	std::vector<float> raw;
	int rc = load_f32_vec(store, tv, raw);
	if (rc != 0)
		return rc;
	if (raw.size() == hc_dim) {
		out = std::move(raw);
		return 0;
	}
	if (raw.size() == cfg_.d_model && cfg_.hc_mult > 1u) {
		out.resize(hc_dim);
		for (uint32_t c = 0u; c < cfg_.hc_mult; c++)
			std::memcpy(out.data() + static_cast<size_t>(c) * cfg_.d_model, raw.data(),
			            cfg_.d_model * sizeof(float));
		return 0;
	}
	return -EINVAL;
}

int CpuRefBackend::load_moe_from_manifest(const ModelStore &store, const MoeWeightManifest &m,
                                          CpuLayerWeights &lw) const
{
	const TensorView *de = materialize_view(store, m.down_exps);
	if (!de)
		return -EIO;
	lw.moe_non_gated = m.non_gated;
	if (m.non_gated) {
		const TensorView *ue = materialize_view(store, m.up_exps);
		if (!ue)
			return -EIO;
		lw.ffn_up_exps = *ue;
		lw.fused_gate_up_exps = false;
	} else if (m.fused_gate_up) {
		const TensorView *gup = materialize_view(store, m.gate_up_exps);
		if (!gup)
			return -EIO;
		lw.ffn_gate_up_exps = *gup;
		lw.fused_gate_up_exps = true;
	} else {
		const TensorView *ge = materialize_view(store, m.gate_exps);
		const TensorView *ue = materialize_view(store, m.up_exps);
		if (!ge || !ue)
			return -EIO;
		lw.ffn_gate_exps = *ge;
		lw.ffn_up_exps = *ue;
		lw.fused_gate_up_exps = false;
	}
	lw.ffn_down_exps = *de;
	lw.d_ff_expert = m.d_ff_expert;
	lw.moe_latent_dim = m.latent_dim;
	if (m.latent_dim > 0u) {
		const TensorView *ld = materialize_view(store, m.latent_down);
		const TensorView *lu = materialize_view(store, m.latent_up);
		if (!ld || !lu)
			return -EIO;
		lw.ffn_latent_down = *ld;
		lw.ffn_latent_up = *lu;
		if (m.latent_down_bias) {
			int rc = load_f32_vec(store, m.latent_down_bias, lw.ffn_latent_down_bias);
			if (rc != 0)
				return rc;
		}
		if (m.latent_up_bias) {
			int rc = load_f32_vec(store, m.latent_up_bias, lw.ffn_latent_up_bias);
			if (rc != 0)
				return rc;
		}
	}
	lw.is_moe = true;

	if (m.gate_up_exps_bias) {
		int rc = load_f32_vec(store, m.gate_up_exps_bias, lw.ffn_gate_up_exps_bias);
		if (rc != 0)
			return rc;
	}
	if (m.gate_exps_bias) {
		int rc = load_f32_vec(store, m.gate_exps_bias, lw.ffn_gate_exps_bias);
		if (rc != 0)
			return rc;
	}
	if (m.up_exps_bias) {
		int rc = load_f32_vec(store, m.up_exps_bias, lw.ffn_up_exps_bias);
		if (rc != 0)
			return rc;
	}
	if (m.down_exps_bias) {
		int rc = load_f32_vec(store, m.down_exps_bias, lw.ffn_down_exps_bias);
		if (rc != 0)
			return rc;
	}

	if (!m.router)
		return 0; /* experts_only */

	const TensorView *router = materialize_view(store, m.router);
	if (!router)
		return -EIO;
	lw.ffn_gate_inp = *router;

	if (m.router_bias) {
		int rc = load_f32_vec(store, m.router_bias, lw.router_bias);
		if (rc != 0)
			return rc;
	}
	if (m.router_scale) {
		int rc = load_f32_vec(store, m.router_scale, lw.router_scale);
		if (rc != 0)
			return rc;
	}
	if (m.per_expert_scale) {
		int rc = load_f32_vec(store, m.per_expert_scale, lw.per_expert_scale);
		if (rc != 0)
			return rc;
	}
	if (m.ffn_pre_norm_2) {
		int rc = load_f32_vec(store, m.ffn_pre_norm_2, lw.ffn_pre_norm_2_w);
		if (rc != 0)
			return rc;
	}
	if (m.ffn_post_norm_1) {
		int rc = load_f32_vec(store, m.ffn_post_norm_1, lw.ffn_post_norm_1_w);
		if (rc != 0)
			return rc;
	}
	if (m.ffn_post_norm_2) {
		int rc = load_f32_vec(store, m.ffn_post_norm_2, lw.ffn_post_norm_2_w);
		if (rc != 0)
			return rc;
	}

	if (m.has_shared_expert) {
		lw.shared_non_gated = m.shared_non_gated;
		if (m.shared_non_gated) {
			const TensorView *su = materialize_view(store, m.shared_up);
			if (!su)
				return -EIO;
			lw.ffn_up_shexp = *su;
		} else if (m.shared_fused_gate_up) {
			const TensorView *sgu = materialize_view(store, m.shared_gate_up);
			if (!sgu)
				return -EIO;
			const uint32_t parts[2] = {m.d_ff_shared, m.d_ff_shared};
			std::vector<TensorView> split_views;
			int split_rc = 0;
			const SlicePlanStatus st = try_split_tensor_rows(
				*sgu, cfg_.d_model, 2ull * static_cast<uint64_t>(m.d_ff_shared), 0u,
				parts, 2u, split_views, split_rc);
			if (st == SlicePlanStatus::Ready) {
				lw.ffn_gate_shexp = split_views[0];
				lw.ffn_up_shexp = split_views[1];
				lw.has_fused_shexp_gu = false;
			} else if (st == SlicePlanStatus::Unsliceable) {
				lw.ffn_gate_shexp = TensorView{};
				lw.ffn_up_shexp = TensorView{};
				lw.ffn_gate_up_shexp = *sgu;
				lw.has_fused_shexp_gu = true;
			} else {
				return (split_rc != 0) ? split_rc : -EINVAL;
			}
		} else {
			const TensorView *sg = materialize_view(store, m.shared_gate);
			const TensorView *su = materialize_view(store, m.shared_up);
			if (!sg || !su)
				return -EIO;
			lw.ffn_gate_shexp = *sg;
			lw.ffn_up_shexp = *su;
		}
		const TensorView *sd = materialize_view(store, m.shared_down);
		if (!sd)
			return -EIO;
		lw.ffn_down_shexp = *sd;
		lw.d_ff_shared = m.d_ff_shared;
		if (m.shared_gate_inp) {
			int rc = load_f32_vec(store, m.shared_gate_inp, lw.ffn_gate_inp_shexp);
			if (rc != 0)
				return rc;
		} else {
			lw.ffn_gate_inp_shexp.clear();
		}
		lw.has_shared_expert = true;
	}
	return 0;
}

} /* namespace cinder::cpu_internal */
