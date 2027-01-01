/*
 * Cinder: backend/hip/hip_weight_upload.cpp
 */
#include "backend/hip/internal/hip_backend_impl.h"
#include "backend/common/backend.h"
#include "backend/hip/quant/hip_quant_ops.h"
#include "core/model_config.h"
#include "quant/quant_format.h"
#include "quant/quant_slice_plan.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "backend/common/backend_state_coordinator.h"
#include "backend/common/moe_expert_cache.h"
#include "backend/hip/sidecar_hip.h"
#include "formats/model_store.h"
#include "formats/model_weight_manifest.h"

namespace cinder::hip_internal
{

/* ------------------------------------------------------------------ */
/* Weight upload & cleanup helpers (zero-copy multi-plane aware)      */
/* ------------------------------------------------------------------ */

int HipBackend::materialize_weight_bundle(const TensorView &tv, WeightBundle &wb)
{
	plane_scratch_.clear();
	if (active_store_) {
		int rc = active_store_->materialize_bundle(tv, plane_scratch_, wb, nullptr);
		if (rc != 0)
			return rc;
	} else {
		wb = weight_bundle_from_tensor_view(tv);
	}
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	return 0;
}
int HipBackend::upload_validated_bundle(const WeightBundle &wb, uint32_t K, uint32_t R,
                                        const size_t *plane_bytes, HipWeight &out)
{
	HipWeight tmp{};
	tmp.format = wb.format;
	tmp.type = wb.ggml_type;
	tmp.n_planes = wb.n_planes;
	tmp.bits = wb.bits;
	tmp.group_size = wb.group_size;
	tmp.format_flags = wb.format_flags;
	tmp.format_meta[0] = wb.format_meta[0];
	tmp.format_meta[1] = wb.format_meta[1];
	tmp.K = K;
	tmp.R = R;

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		tmp.plane_dtypes[p] = wb.planes[p].dtype;
		tmp.plane_layouts[p] = wb.planes[p].layout;
		tmp.row_bytes[p] = wb.planes[p].row_bytes;
		tmp.plane_bytes[p] = plane_bytes[p];
		tmp.tile_r[p] = wb.planes[p].tile_r;
		tmp.tile_k[p] = wb.planes[p].tile_k;
		tmp.tile_row_phase[p] = wb.planes[p].tile_row_phase;
		const int rc = upload_raw_dev_rc(wb.planes[p].data, plane_bytes[p], tmp.bufs[p]);
		if (rc != 0) {
			release_weight(tmp);
			return rc;
		}
	}

	out = tmp;
	return 0;
}
int HipBackend::upload_matrix_bundle(const WeightBundle &wb, uint32_t K, uint32_t R, HipWeight &out)
{
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes || K == 0u ||
	    R == 0u)
		return -EINVAL;
	int rc = quant_registry_.validate_bundle(wb, K, R, false);
	if (rc != 0)
		return rc;
	rc = quant_registry_.prepare_format(wb.format);
	if (rc != 0)
		return rc;

	size_t plane_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t total = 0u;
		if (!pl.data || weight_plane_byte_span(pl, R, false, total) != 0 || total == 0u ||
		    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
			return -EINVAL;
		plane_bytes[p] = static_cast<size_t>(total);
	}

	HipWeight tmp{};
	rc = upload_validated_bundle(wb, K, R, plane_bytes, tmp);
	if (rc != 0)
		return rc;

	release_weight(out);
	out = tmp;
	return 0;
}
int HipBackend::upload_matrix_weight(const TensorView &tv, HipWeight &out)
{
	if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;

	WeightBundle wb{};
	int rc = materialize_weight_bundle(tv, wb);
	if (rc != 0)
		return rc;
	return upload_matrix_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                            static_cast<uint32_t>(tv.dims[1]), out);
}
/*
 * Materializes a [K, R] matrix bundle once and routes contiguous row slicing through
 * plan_nway_row_split() + bind_weight_slice() before preparing or allocating device memory.
 */
int HipBackend::upload_matrix_row_ranges_impl(const TensorView &tv, const uint32_t *rows,
                                              uint32_t n_slices, HipWeight *const *outs,
                                              WeightBundle *out_wb, SlicePlanStatus *out_status)
{
	if (out_status)
		*out_status = SlicePlanStatus::HardError;
	if (n_slices == 0u || !rows || !outs || tv.ndims < 2u || tv.dims[0] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	uint64_t total_rows = 0u;
	for (uint32_t s = 0u; s < n_slices; s++) {
		if (!outs[s] || rows[s] == 0u)
			return -EINVAL;
		total_rows += rows[s];
	}
	if (total_rows > tv.dims[1])
		return -EINVAL;

	WeightBundle wb{};
	int rc = materialize_weight_bundle(tv, wb);
	if (rc != 0)
		return rc;
	const uint32_t K = static_cast<uint32_t>(tv.dims[0]);
	const uint32_t R = static_cast<uint32_t>(tv.dims[1]);
	rc = quant_registry_.validate_bundle(wb, K, R, false);
	if (rc != 0)
		return rc;

	std::vector<WeightSlicePlan> plans;
	int plan_err = 0;
	const SlicePlanStatus status =
		plan_nway_row_split(wb, K, R, 0u, rows, n_slices, plans, &plan_err);
	if (out_status)
		*out_status = status;
	if (status != SlicePlanStatus::Ready) {
		if (out_wb && status == SlicePlanStatus::Unsliceable)
			*out_wb = wb;
		return (plan_err != 0) ? plan_err : -EINVAL;
	}

	std::vector<WeightBundle> bound_slices(n_slices);
	std::vector<std::array<size_t, kMaxWeightPlanes>> slice_bytes(n_slices);
	for (uint32_t s = 0u; s < n_slices; s++) {
		rc = bind_weight_slice(wb, plans[s], bound_slices[s]);
		if (rc != 0)
			return rc;
		rc = quant_registry_.validate_bundle(bound_slices[s], K, rows[s], false);
		if (rc != 0)
			return rc;
		for (uint32_t p = 0u; p < bound_slices[s].n_planes; p++) {
			const WeightPlane &pl = bound_slices[s].planes[p];
			uint64_t total = 0u;
			if (!pl.data || weight_plane_byte_span(pl, rows[s], false, total) != 0 ||
			    total == 0u ||
			    total > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
				return -EINVAL;
			slice_bytes[s][p] = static_cast<size_t>(total);
		}
	}

	rc = quant_registry_.prepare_format(wb.format);
	if (rc != 0)
		return rc;

	std::vector<HipWeight> tmps(n_slices);
	auto release_tmps = [&]() {
		for (HipWeight &w : tmps)
			release_weight(w);
	};
	for (uint32_t s = 0u; s < n_slices; s++) {
		rc = upload_validated_bundle(bound_slices[s], K, rows[s], slice_bytes[s].data(),
		                             tmps[s]);
		if (rc != 0) {
			release_tmps();
			return rc;
		}
	}

	for (uint32_t s = 0u; s < n_slices; s++) {
		release_weight(*outs[s]);
		*outs[s] = tmps[s];
	}
	return 0;
}
int HipBackend::upload_matrix_row_ranges(const TensorView &tv, const uint32_t *rows,
                                         uint32_t n_slices, HipWeight *const *outs)
{
	return upload_matrix_row_ranges_impl(tv, rows, n_slices, outs, nullptr, nullptr);
}
int HipBackend::upload_matrix_split_rows(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
                                         HipWeight &out_a, HipWeight &out_b)
{
	const uint32_t rows[2] = {rows_a, rows_b};
	HipWeight *const outs[2] = {&out_a, &out_b};
	return upload_matrix_row_ranges(tv, rows, 2u, outs);
}
int HipBackend::upload_matrix_split_or_fused(const TensorView &tv, uint32_t rows_a, uint32_t rows_b,
                                             HipWeight &out_a, HipWeight &out_b,
                                             HipWeight &out_fused, bool &has_fused)
{
	has_fused = false;
	const uint32_t rows[2] = {rows_a, rows_b};
	HipWeight *const outs[2] = {&out_a, &out_b};
	WeightBundle wb{};
	SlicePlanStatus status = SlicePlanStatus::HardError;
	int rc = upload_matrix_row_ranges_impl(tv, rows, 2u, outs, &wb, &status);
	if (rc == 0)
		return 0;
	if (status != SlicePlanStatus::Unsliceable)
		return rc;
	const uint64_t total_rows = static_cast<uint64_t>(rows_a) + static_cast<uint64_t>(rows_b);
	if (tv.ndims < 2u || tv.dims[1] != total_rows ||
	    total_rows > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	rc = upload_matrix_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                          static_cast<uint32_t>(total_rows), out_fused);
	if (rc != 0)
		return rc;
	has_fused = true;
	fused_pair_max_dim_ =
		std::max<uint32_t>(fused_pair_max_dim_, static_cast<uint32_t>(total_rows));
	return 0;
}
/* Decodes a fused 1D F32 vector once and uploads contiguous sub-ranges into separate device buffers. */
int HipBackend::upload_f32_split_ranges(const TensorView *tv, const size_t *counts,
                                        uint32_t n_slices, void **const *outs)
{
	std::vector<float> tmp;
	int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
	if (rc != 0)
		return rc;
	size_t total = 0u;
	for (uint32_t s = 0u; s < n_slices; s++)
		total += counts[s];
	if (total > tmp.size())
		return -EINVAL;
	size_t off = 0u;
	for (uint32_t s = 0u; s < n_slices; s++) {
		void *buf = nullptr;
		rc = upload_raw_dev_rc(tmp.data() + off, counts[s] * sizeof(float), buf);
		if (rc != 0)
			return rc;
		*outs[s] = buf;
		off += counts[s];
	}
	return 0;
}
int HipBackend::upload_f32_tensor(const TensorView *tv, size_t expected_elems, void *&out_buf)
{
	std::vector<float> tmp;
	int rc = load_tensor_f32_from_store(active_store_, tv, upload_scratch_, tmp);
	if (rc != 0)
		return rc;
	if (expected_elems > 0u && tmp.size() != expected_elems)
		return -EINVAL;
	void *buf = nullptr;
	rc = upload_raw_dev_rc(tmp.data(), tmp.size() * sizeof(float), buf);
	if (rc != 0)
		return rc;
	out_buf = buf;
	return 0;
}
int HipBackend::upload_conv1d_transposed(const TensorView *conv, uint32_t channels, uint32_t conv_k,
                                         void *&out_buf)
{
	std::vector<float> conv_ordered;
	int rc = load_conv1d_f32_from_store(active_store_, conv, conv_k, channels, upload_scratch_,
	                                    conv_ordered);
	if (rc != 0)
		return rc;
	void *buf = nullptr;
	rc = upload_raw_dev_rc(conv_ordered.data(), conv_ordered.size() * sizeof(float), buf);
	if (rc != 0)
		return rc;
	out_buf = buf;
	return 0;
}
void HipBackend::release_weight(HipWeight &w)
{
	for (uint32_t p = 0u; p < kMaxWeightPlanes; p++)
		free_dev(w.bufs[p]);
	w = HipWeight{};
}
void HipBackend::release_expert_weight(HipExpertWeight &w)
{
	for (uint32_t p = 0u; p < kMaxWeightPlanes; p++)
		free_dev(w.bufs[p]);
	w = HipExpertWeight{};
}
void HipBackend::release_mhc(HipMhcWeights &hc)
{
	free_dev(hc.norm_w);
	release_weight(hc.down);
	release_weight(hc.inject);
	release_weight(hc.down_inject);
	release_weight(hc.up);
	hc = HipMhcWeights{};
}
void HipBackend::release_glm5_hc(HipGlm5Hc &hc)
{
	free_dev(hc.fn);
	free_dev(hc.base);
	free_dev(hc.scale);
	hc = HipGlm5Hc{};
}
void HipBackend::release_layer_weights(HipLayerWeights &lw)
{
	free_dev(lw.attn_norm_w);
	free_dev(lw.ffn_norm_w);
	free_dev(lw.attn_norm_b);
	free_dev(lw.ffn_norm_b);
	free_dev(lw.attn_post_norm_w);
	free_dev(lw.attn_post_norm_b);
	free_dev(lw.ffn_post_norm_w);
	free_dev(lw.ffn_post_norm_b);
	release_mhc(lw.hc_attn);
	release_mhc(lw.hc_ffn);
	release_weight(lw.attn_q);
	release_weight(lw.attn_k);
	release_weight(lw.attn_v);
	release_weight(lw.attn_qkv_full);
	release_weight(lw.attn_output);
	free_dev(lw.attn_q_bias);
	free_dev(lw.attn_k_bias);
	free_dev(lw.attn_v_bias);
	free_dev(lw.attn_qkv_bias);
	free_dev(lw.attn_output_bias);
	free_dev(lw.attn_q_norm_w);
	free_dev(lw.attn_k_norm_w);
	free_dev(lw.attn_sinks);
	lw.has_fused_qkv = false;
	release_weight(lw.idx_q);
	release_weight(lw.idx_k);
	release_weight(lw.idx_qk);
	lw.has_fused_idx_qk = false;
	free_dev(lw.idx_q_norm_w);
	free_dev(lw.idx_k_norm_w);
	release_weight(lw.attn_qkv);
	release_weight(lw.attn_gate);
	release_weight(lw.attn_qkvz);
	lw.has_fused_qkvz = false;
	release_weight(lw.ssm_alpha);
	release_weight(lw.ssm_beta);
	release_weight(lw.ssm_ba);
	lw.has_fused_ba = false;
	release_weight(lw.ssm_out);
	free_dev(lw.ssm_dt_bias);
	free_dev(lw.ssm_a);
	free_dev(lw.ssm_conv1d_w);
	free_dev(lw.ssm_norm_w);
	release_weight(lw.ssm_in);
	free_dev(lw.ssm_in_bias);
	free_dev(lw.ssm_conv1d_bias);
	free_dev(lw.ssm_d);
	free_dev(lw.ssm_out_bias);
	release_weight(lw.sc_in);
	release_weight(lw.sc_out);
	free_dev(lw.sc_in_bias);
	free_dev(lw.sc_conv_w);
	free_dev(lw.sc_conv_bias);
	free_dev(lw.sc_out_bias);
	release_weight(lw.moe_latent_down);
	release_weight(lw.moe_latent_up);
	free_dev(lw.moe_latent_down_bias);
	free_dev(lw.moe_latent_up_bias);
	release_weight(lw.ple_key);
	release_weight(lw.ple_value);
	free_dev(lw.ple_key_norm_w);
	free_dev(lw.ple_hidden_norm_w);
	free_dev(lw.ple_conv_norm_w);
	free_dev(lw.ple_conv1d_w);
	release_weight(lw.ffn_gate);
	release_weight(lw.ffn_up);
	release_weight(lw.ffn_down);
	release_weight(lw.ffn_gate_up);
	free_dev(lw.ffn_gate_up_bias);
	free_dev(lw.ffn_gate_bias);
	free_dev(lw.ffn_up_bias);
	free_dev(lw.ffn_down_bias);
	release_weight(lw.ffn_gate_inp);
	release_expert_weight(lw.ffn_gate_exps);
	release_expert_weight(lw.ffn_up_exps);
	release_expert_weight(lw.ffn_gate_up_exps);
	release_expert_weight(lw.ffn_down_exps);
	release_weight(lw.ffn_gate_shexp);
	release_weight(lw.ffn_up_shexp);
	release_weight(lw.ffn_gate_up_shexp);
	lw.has_fused_shexp_gu = false;
	release_weight(lw.ffn_down_shexp);
	free_dev(lw.ffn_gate_inp_shexp);
	release_weight(lw.mla_q);
	release_weight(lw.mla_q_a);
	release_weight(lw.mla_q_b);
	release_weight(lw.mla_kv_a);
	release_weight(lw.mla_kv_b);
	free_dev(lw.mla_q_a_norm_w);
	free_dev(lw.mla_kv_a_norm_w);
	free_dev(lw.mla_q_bias);
	free_dev(lw.mla_q_a_bias);
	free_dev(lw.mla_kv_a_bias);
	free_dev(lw.moe_router_bias);
	free_dev(lw.moe_gate_up_exps_bias);
	free_dev(lw.moe_gate_exps_bias);
	free_dev(lw.moe_up_exps_bias);
	free_dev(lw.moe_down_exps_bias);
	release_glm5_hc(lw.glm5_hc_attn);
	release_glm5_hc(lw.glm5_hc_ffn);
	release_weight(lw.kda_f_a);
	release_weight(lw.kda_f_b);
	release_weight(lw.kda_g_a);
	release_weight(lw.kda_g_b);
	release_weight(lw.kda_b);
	free_dev(lw.kda_a_log);
	free_dev(lw.kda_dt_bias);
	free_dev(lw.kda_o_norm);
	free_dev(lw.kda_conv);
	release_weight(lw.dsa_wq_b);
	release_weight(lw.dsa_wk);
	release_weight(lw.dsa_wproj);
	release_weight(lw.dsa_gate);
	free_dev(lw.dsa_k_norm_w);
	free_dev(lw.dsa_k_norm_b);
	free_dev(lw.dsa_ape);
	free_dev(lw.moe_router_scale);
	free_dev(lw.moe_per_expert_scale);
	free_dev(lw.ffn_pre_norm_2_w);
	free_dev(lw.ffn_post_norm_1_w);
	free_dev(lw.ffn_post_norm_2_w);
	release_weight(lw.gemma4_ple_inp_gate);
	release_weight(lw.gemma4_ple_proj);
	free_dev(lw.gemma4_ple_post_norm_w);
	lw.has_gemma4_ple = false;
	free_dev(lw.altup_correct_coef);
	free_dev(lw.altup_predict_coef);
	free_dev(lw.altup_correct_scale);
	free_dev(lw.altup_router_norm_w);
	release_weight(lw.altup_router);
	lw.has_altup = false;
	release_weight(lw.laurel_l);
	release_weight(lw.laurel_r);
	free_dev(lw.laurel_post_norm_w);
	lw.has_laurel = false;
	lw.ffn_sparsity_std_mul = -std::numeric_limits<float>::infinity();
	lw.layer_output_scale = 1.0f;
	lw.kv_source_layer = -1;
	lw.k_eq_v = false;
	lw.n_kv_heads = 0u;
	lw.head_dim = 0u;
}
void HipBackend::clear_weights()
{
	invalidate_graphs();
	clear_lora_adapters();
	free_dev(lora_tmp_dev_);
	lora_tmp_bytes_ = 0u;
	weight_lora_keys_.clear();
	if (sidecar_host_)
		sidecar_hip_host()->unload();
	clear_tap_stage();
	if (lm_head_aliased_) {
		lm_head_ = HipWeight{};
		lm_head_aliased_ = false;
	} else {
		release_weight(lm_head_);
	}
	clear_head_screen_weights();
	clear_head_screen_scratch();
	release_weight(token_embd_);
	for (HipWeight &w : altup_proj_)
		release_weight(w);
	altup_proj_.clear();
	for (HipWeight &w : altup_unembd_proj_)
		release_weight(w);
	altup_unembd_proj_.clear();
	free_dev(output_norm_w_);
	free_dev(output_norm_b_);
	free_dev(position_embd_);
	free_dev(token_type_embd_);
	free_dev(token_embd_norm_w_);
	free_dev(token_embd_norm_b_);
	position_rows_ = 0u;
	type_rows_ = 0u;
	enc_embed_extras_ = false;
	any_fused_gate_up_ = false;
	any_fused_qkv_ = false;
	fused_pair_max_dim_ = 0u;
	release_mhc(hc_head_);
	free_dev(mla_inv_freq_buf_);
	free_dev(d_rope_inv_freq_);
	free_dev(mrope_axis_lut_buf_);
	free_dev(d_rope_inv_freq_local_);
	free_dev(d_qsa_rope_inv_freq_);
	rope_mscale_ = 1.0f;

	for (auto &lw : layers_)
		release_layer_weights(lw);
	layers_.clear();
	moe_cache_.reset();
	moe_wave_plan_.clear();
	moe_slice_ = ExpertSlice{};
	cached_store_ = nullptr;
	moe_cache_vram_bytes_ = 0u;
	moe_host_ids_.clear();
	moe_host_weights_.clear();
	moe_cpu_x_.clear();
	moe_cpu_out_.clear();
	moe_cpu_act_scratch_.clear();
	moe_bias_f32_.clear();
	moe_bias_scratch_.clear();
	moe_bias_plane_scratch_.clear();
	moe_slice_scratch_.clear();
	moe_cold_plane_scratch_.clear();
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
	has_any_shexp_ = false;
	has_any_qsa_ = false;
	has_any_mla_ = false;
	has_any_ple_ = false;
	has_any_kda_ = false;
	has_any_dsa_ = false;
	experts_only_ = false;
	min_qsa_kpool_ = 0u;
	max_d_ff_ = 0u;
	max_d_ff_shared_ = 0u;
	state_coord_.reset_all_metadata();
	h_nextn_tokens_ = 0u;
	last_hidden_tokens_ = 0u;
	mtp_h_tokens_ = 0u;
	rec_history_enabled_ = false;
	rec_history_max_slots_ = 0u;
	free_dev(mtp_h_buf_);
	mtp_h_cap_ = 0u;

	ple_table_.clear();
	ple_table_shard_scratch_.clear();
	ple_table_scale_ = 1.0f;
	has_gemma4_ple_ = false;
	gemma4_ple_tok_embd_ = TensorView{};
	gemma4_ple_host_embed_ = TensorView{};
	gemma4_ple_model_proj_layers_.clear();
	gemma4_ple_model_proj_fused_ = TensorView{};
	gemma4_ple_model_proj_is_fused_ = false;
	gemma4_ple_proj_norm_w_.clear();
	gemma4_ple_view_cache_.clear();
	gemma4_ple_owned_blobs_.clear();
	gemma4_ple_owned_views_.clear();
	gemma4_ple_tokens_ = 0u;
	gemma4_ple_pending_ = false;

	free_dev(mtp_.enorm_w);
	free_dev(mtp_.hnorm_w);
	free_dev(mtp_.head_norm_w);
	release_weight(mtp_.eh_proj);
	release_mhc(mtp_.hc_head);
	release_layer_weights(mtp_.layer);
	mtp_ = HipMtpWeights{};
}
int HipBackend::upload_batch_meta(const uint32_t *slot_ids, const uint32_t *positions,
                                  uint32_t n_items)
{
	if (n_items == 0u)
		return 0;
	if (!slot_ids || !positions || n_items > kMaxVerifyBatchItems)
		return -EINVAL;
	const size_t bytes = static_cast<size_t>(n_items) * sizeof(uint32_t);
	const bool mrope = cfg_.has_mrope();
	uint32_t rope_pos[kMaxVerifyBatchItems];
	if (mrope) {
		for (uint32_t i = 0u; i < n_items; i++)
			rope_pos[i] = rope_position(slot_ids[i], positions[i]);
	}
	if (batch_meta_cached_n_ == n_items &&
	    std::memcmp(host_batch_slots_, slot_ids, bytes) == 0 &&
	    std::memcmp(host_batch_positions_, positions, bytes) == 0 &&
	    (!mrope || std::memcmp(host_batch_rope_positions_, rope_pos, bytes) == 0)) {
		return 0;
	}
	if (batch_meta_pending_) {
		int rc = sync();
		if (rc != 0) {
			batch_meta_cached_n_ = 0u;
			return rc;
		}
	}
	batch_meta_cached_n_ = 0u;
	std::memcpy(host_batch_slots_, slot_ids, bytes);
	std::memcpy(host_batch_positions_, positions, bytes);
	int rc = memcpy_async(batch_slots_buf_, host_batch_slots_, bytes, kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	batch_meta_pending_ = true;
	rc = memcpy_async(batch_positions_buf_, host_batch_positions_, bytes,
	                  kHipMemcpyHostToDevice);
	if (rc != 0) {
		(void)sync();
		return rc;
	}
	if (mrope) {
		if (!batch_rope_positions_buf_) {
			batch_rope_positions_buf_ = alloc_zero_dev(
				static_cast<size_t>(kMaxVerifyBatchItems) * sizeof(uint32_t));
			if (!batch_rope_positions_buf_) {
				(void)sync();
				return -ENOMEM;
			}
		}
		std::memcpy(host_batch_rope_positions_, rope_pos, bytes);
		rc = memcpy_async(batch_rope_positions_buf_, host_batch_rope_positions_, bytes,
		                  kHipMemcpyHostToDevice);
		if (rc != 0) {
			(void)sync();
			return rc;
		}
	}
	batch_meta_cached_n_ = n_items;
	return 0;
}
/* Host-to-device copy that completes before returning, so the caller's memory may be released at once. */
int HipBackend::upload_mm_sync(void *dst, const void *src, size_t bytes)
{
	int rc = memcpy_async(dst, src, bytes, kHipMemcpyHostToDevice);
	if (rc != 0)
		return rc;
	return sync();
}

} /* namespace cinder::hip_internal */
