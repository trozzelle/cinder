/*
 * Cinder: modalities/inkling2/hip/inkling2_hip_weights.cpp
 */

#include "modalities/inkling2/hip/internal/inkling2_hip_impl.h"
#include "base/log.h"
#include "quant/quant_format.h"

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{
namespace inkling2_hip_detail
{

int Inkling2HipBackend::load_model(const ModelStore &store, const ModelConfig &cfg,
                                   uint32_t layer_start, uint32_t layer_end, bool load_embed,
                                   bool load_head, const ExpertSlice &slice)
{
	if (!cfg.is_inkling2())
		return -EINVAL;
	if (slice.load_mtp)
		return -ENOTSUP;
	if (layer_start > layer_end || layer_end > cfg.n_layers)
		return -EINVAL;
	if (slice.experts_only && (load_embed || load_head || !cfg.is_moe()))
		return -EINVAL;
	const uint32_t e0 = slice.exp_start;
	const uint32_t e1 = (slice.exp_end == 0xFFFFFFFFu) ? cfg.n_experts : slice.exp_end;
	if (e0 > e1 || e1 > cfg.n_experts)
		return -EINVAL;
	if (!rt_.ready() || !rt_.module())
		return -ENODEV;

	uint32_t max_blocks = 0u;
	uint32_t n_bank = 0u;
	int rc = validate_config(cfg, max_blocks, n_bank);
	if (rc != 0)
		return rc;
	rc = bind_thread();
	if (rc != 0)
		return rc;

	Inkling2LoadPlan plan{};
	plan.layer_start = layer_start;
	plan.layer_end = layer_end;
	plan.load_embed = load_embed;
	plan.load_head = load_head;
	plan.experts_only = slice.experts_only;

	Inkling2Weights w;
	std::string err;
	rc = resolve_inkling2_weights_slice(store, cfg, plan, w, &err);
	if (rc != 0) {
		CINDER_LOG_ERROR(log_component(), "inkling2: %s", err.c_str());
		return rc;
	}

	clear_state();
	clear_scratch();
	clear_model();
	cfg_ = cfg;
	schedule_ = inkling2_visit_schedule(cfg_);
	max_blocks_ = max_blocks;
	n_bank_ = n_bank;
	layer_start_ = layer_start;
	layer_end_ = layer_end;
	has_embed_ = (!slice.experts_only && load_embed);
	has_head_ = (!slice.experts_only && load_head);
	experts_only_ = slice.experts_only;
	exp_start_ = e0;
	exp_end_ = e1;
	rc = upload_model(w);
	if (rc != 0) {
		clear_model();
		return rc;
	}
	model_loaded_ = true;
	return 0;
}

/* ------------------------------------------------------------------ */
/* Model validation and upload                                        */
/* ------------------------------------------------------------------ */

/* Kernel bounds and the attention-residual block bookkeeping of the visit schedule. */
int Inkling2HipBackend::validate_config(const ModelConfig &cfg, uint32_t &max_blocks,
                                        uint32_t &n_bank) const
{
	const Inkling2Params &ik = cfg.inkling2;
	if (cfg.n_layers == 0u || cfg.d_model == 0u || cfg.n_heads == 0u || cfg.n_kv_heads == 0u ||
	    cfg.n_heads % cfg.n_kv_heads != 0u || cfg.head_dim == 0u ||
	    cfg.head_dim > kMaxHeadDim || ik.rel_dim == 0u || ik.rel_dim > kMaxRelDim ||
	    ik.attn_res_block == 0u || ik.shortconv_kernel < 2u || ik.loop_gate_rank == 0u ||
	    ik.log_scale_floor == 0u || cfg.n_experts == 0u || cfg.n_experts > kMaxExperts ||
	    cfg.n_experts_used == 0u || cfg.n_experts_used > kMaxTopK ||
	    cfg.n_experts_used > cfg.n_experts || cfg.d_ff_expert == 0u || cfg.vocab_size == 0u ||
	    cfg.vocab_size > ik.vocab_padded) {
		CINDER_LOG_ERROR("hip", "inkling2: model dimensions are outside the kernel bounds");
		return -ENOTSUP;
	}
	uint32_t pre = 0u, core = 0u, coda = 0u;
	for (uint32_t l = 0u; l < cfg.n_layers; l += ik.attn_res_block) {
		if (l < ik.loop_start)
			pre++;
		else if (l < ik.loop_end)
			core++;
		else
			coda++;
	}
	max_blocks = pre + core + coda;
	n_bank = core > 0u ? core - 1u : 0u;
	if (core == 0u || max_blocks + 1u > kMaxStates) {
		CINDER_LOG_ERROR("hip",
		                 "inkling2: %u attention-residual blocks exceed the kernel bound",
		                 max_blocks);
		return -ENOTSUP;
	}
	return 0;
}

int Inkling2HipBackend::upload_matrix(const TensorView &tv, HipWeight &out)
{
	if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const WeightBundle wb = weight_bundle_from_tensor_view(tv);
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	int rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                         static_cast<uint32_t>(tv.dims[1]), false);
	if (rc != 0)
		return rc;
	rc = quant_registry_.prepare_format(wb.format);
	if (rc != 0)
		return rc;

	size_t plane_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		uint64_t total = 0u;
		if (!wb.planes[p].data ||
		    weight_plane_byte_span(wb.planes[p], tv.dims[1], false, total) != 0 ||
		    total == 0u || total > std::numeric_limits<size_t>::max())
			return -EINVAL;
		plane_bytes[p] = static_cast<size_t>(total);
	}

	HipWeight tmp{};
	tmp.format = wb.format;
	tmp.type = wb.ggml_type;
	tmp.n_planes = wb.n_planes;
	tmp.bits = wb.bits;
	tmp.group_size = wb.group_size;
	tmp.format_flags = wb.format_flags;
	tmp.format_meta[0] = wb.format_meta[0];
	tmp.format_meta[1] = wb.format_meta[1];
	tmp.K = static_cast<uint32_t>(tv.dims[0]);
	tmp.R = static_cast<uint32_t>(tv.dims[1]);
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		tmp.plane_dtypes[p] = wb.planes[p].dtype;
		tmp.plane_layouts[p] = wb.planes[p].layout;
		tmp.row_bytes[p] = wb.planes[p].row_bytes;
		tmp.plane_bytes[p] = plane_bytes[p];
		tmp.tile_r[p] = wb.planes[p].tile_r;
		tmp.tile_k[p] = wb.planes[p].tile_k;
		tmp.tile_row_phase[p] = wb.planes[p].tile_row_phase;
		rc = upload_raw(weight_pool_, wb.planes[p].data, plane_bytes[p], tmp.bufs[p]);
		if (rc != 0)
			return rc;
	}
	out = tmp;
	return 0;
}

/* Expert slice [exp_start, exp_end) of a [K, R, E] stack. */
int Inkling2HipBackend::upload_experts(const TensorView &tv, uint32_t exp_start, uint32_t exp_end,
                                       HipExpertWeight &out)
{
	out = HipExpertWeight{};
	if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u || tv.dims[2] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[2] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const uint32_t n_exp = static_cast<uint32_t>(tv.dims[2]);
	if (exp_start > exp_end || exp_end > n_exp)
		return -EINVAL;
	const WeightBundle wb = weight_bundle_from_tensor_view(tv);
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	int rc = quant_registry_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                         static_cast<uint32_t>(tv.dims[1]), true);
	if (rc != 0)
		return rc;
	if (exp_start == exp_end)
		return 0;
	rc = quant_registry_.prepare_format(wb.format);
	if (rc != 0)
		return rc;

	const uint32_t n_local = exp_end - exp_start;
	uint64_t exp_strides[kMaxWeightPlanes]{};
	size_t slice_offs[kMaxWeightPlanes]{};
	size_t slice_bytes[kMaxWeightPlanes]{};
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		if (!wb.planes[p].data ||
		    weight_plane_expert_slice_span(wb.planes[p], tv.dims[1], exp_start, n_local,
		                                   exp_strides[p], slice_offs[p],
		                                   slice_bytes[p]) != 0 ||
		    slice_bytes[p] == 0u)
			return -EINVAL;
	}

	HipExpertWeight tmp{};
	tmp.format = wb.format;
	tmp.type = wb.ggml_type;
	tmp.n_planes = wb.n_planes;
	tmp.bits = wb.bits;
	tmp.group_size = wb.group_size;
	tmp.format_flags = wb.format_flags;
	tmp.format_meta[0] = wb.format_meta[0];
	tmp.format_meta[1] = wb.format_meta[1];
	tmp.K = static_cast<uint32_t>(tv.dims[0]);
	tmp.R = static_cast<uint32_t>(tv.dims[1]);
	tmp.n_local = n_local;
	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		tmp.plane_dtypes[p] = wb.planes[p].dtype;
		tmp.plane_layouts[p] = wb.planes[p].layout;
		tmp.row_bytes[p] = wb.planes[p].row_bytes;
		tmp.plane_bytes[p] = slice_bytes[p];
		tmp.tile_r[p] = wb.planes[p].tile_r;
		tmp.tile_k[p] = wb.planes[p].tile_k;
		tmp.expert_stride[p] = exp_strides[p];
		rc = upload_raw(weight_pool_, wb.planes[p].data + slice_offs[p], slice_bytes[p],
		                tmp.bufs[p]);
		if (rc != 0)
			return rc;
	}
	out = tmp;
	return 0;
}

/* Empty vectors (absent optional tensors) stay null. */
int Inkling2HipBackend::upload_vec(const std::vector<float> &v, float *&dst)
{
	dst = nullptr;
	if (v.empty())
		return 0;
	void *p = nullptr;
	const int rc = upload_raw(weight_pool_, v.data(), v.size() * sizeof(float), p);
	if (rc == 0)
		dst = static_cast<float *>(p);
	return rc;
}

int Inkling2HipBackend::upload_layer(const Inkling2LayerWeights &src, HipInkLayer &dst)
{
	dst.swa = src.swa;
	dst.has_loop = src.has_loop;
	dst.rel_extent = src.rel_extent;
	dst.attn_res_nq = src.attn_res_nq;

	int rc = 0;
	auto mat = [&](const TensorView &tv, HipWeight &w) {
		if (rc == 0)
			rc = upload_matrix(tv, w);
	};
	auto vec = [&](const std::vector<float> &v, float *&p) {
		if (rc == 0)
			rc = upload_vec(v, p);
	};

	if (!experts_only_) {
		mat(src.wq, dst.wq);
		mat(src.wk, dst.wk);
		mat(src.wv, dst.wv);
		mat(src.wo, dst.wo);
		mat(src.wgate, dst.wgate);
		mat(src.wrel, dst.wrel);
		mat(src.wsink, dst.wsink);
		if (!src.swa) {
			mat(src.k_conv_proj, dst.k_conv_proj);
			mat(src.v_conv_proj, dst.v_conv_proj);
		}
		mat(src.router, dst.router);
		if (src.has_loop) {
			for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
				mat(src.ctrl_down[c], dst.ctrl_down[c]);
				mat(src.ctrl_gain[c], dst.ctrl_gain[c]);
				mat(src.ctrl_forget[c], dst.ctrl_forget[c]);
			}
			vec(src.msg_query, dst.msg_query);
		}

		/* Pack [3][d] attention input norms contiguously for fused ink2_mix RMSNorm. */
		std::vector<float> packed_in_norm;
		packed_in_norm.reserve(3u * static_cast<size_t>(cfg_.d_model));
		if (src.swa) {
			for (uint32_t j = 0u; j < 3u; j++)
				packed_in_norm.insert(packed_in_norm.end(), src.attn_norm.begin(),
				                      src.attn_norm.end());
		} else {
			packed_in_norm.insert(packed_in_norm.end(), src.q_inp_norm.begin(),
			                      src.q_inp_norm.end());
			packed_in_norm.insert(packed_in_norm.end(), src.k_inp_norm.begin(),
			                      src.k_inp_norm.end());
			packed_in_norm.insert(packed_in_norm.end(), src.v_inp_norm.begin(),
			                      src.v_inp_norm.end());
		}
		vec(packed_in_norm, dst.in_norm_w);
		vec(src.q_clip, dst.q_clip);
		vec(src.rel_clip, dst.rel_clip);
		vec(src.rel_bias, dst.rel_bias);
		vec(src.k_conv, dst.k_conv);
		vec(src.v_conv, dst.v_conv);
		vec(src.attn_post_conv, dst.attn_post_conv);
		vec(src.ffn_post_conv, dst.ffn_post_conv);
		vec(src.attn_res_query, dst.attn_res_query);
		vec(src.ffn_res_query, dst.ffn_res_query);
		vec(src.ffn_norm, dst.ffn_norm);
		vec(src.router_bias, dst.router_bias);
	}

	if (rc == 0)
		rc = upload_experts(src.gate_up_exps, exp_start_, exp_end_, dst.gate_up);
	if (rc == 0)
		rc = upload_experts(src.down_exps, exp_start_, exp_end_, dst.down);
	vec(src.gate_up_scale, dst.gate_up_scale);
	vec(src.down_scale, dst.down_scale);
	if (rc == 0) {
		dst.host_down_scale = src.down_scale;
		dst.down_scale_is_ones = true;
		for (float s : dst.host_down_scale) {
			if (s != 1.0f) {
				dst.down_scale_is_ones = false;
				break;
			}
		}
	}
	return rc;
}

int Inkling2HipBackend::upload_model(const Inkling2Weights &w)
{
	if (exp_start_ < exp_end_) {
		/* Gate SiTU expert support before any prepare_format() or H2D upload. */
		for (uint32_t l = layer_start_; l < layer_end_; l++) {
			const HipQuantOps *ops =
				quant_registry_.find(w.layers[l].gate_up_exps.format);
			if (!ops || !ops->launch_moe_gate_up_situ)
				return -ENOTSUP;
		}
	}

	if (has_embed_) {
		if (w.token_embd.ndims < 2u || w.token_embd.dims[0] == 0u ||
		    w.token_embd.dims[1] == 0u ||
		    w.token_embd.dims[0] > std::numeric_limits<uint32_t>::max() ||
		    w.token_embd.dims[1] > std::numeric_limits<uint32_t>::max())
			return -EINVAL;
		WeightBundle emb_wb = weight_bundle_from_tensor_view(w.token_embd);
		emb_wb.materialized = false;
		const uint32_t emb_k = static_cast<uint32_t>(w.token_embd.dims[0]);
		const uint32_t emb_r = static_cast<uint32_t>(w.token_embd.dims[1]);
		const int vrc = quant_registry_.validate_bundle(emb_wb, emb_k, emb_r, false);
		if (vrc != 0)
			return vrc;
		if (!quant_registry_.supports_embed_bundle(emb_wb, emb_k, emb_r))
			return -ENOTSUP;
	}

	int rc = 0;
	if (has_embed_) {
		rc = upload_matrix(w.token_embd, token_embd_);
		if (rc == 0 && !quant_registry_.supports_embed(token_embd_))
			rc = -ENOTSUP;
		if (rc == 0)
			rc = upload_vec(w.token_embd_norm, token_embd_norm_);
	}
	if (rc == 0 && has_head_) {
		rc = upload_matrix(w.lm_head, lm_head_);
		if (rc == 0)
			rc = upload_vec(w.output_norm, output_norm_);
		if (rc == 0)
			rc = upload_vec(w.output_res_query, output_res_query_);
	}
	if (rc != 0)
		return rc;

	layers_.assign(w.layers.size(), HipInkLayer{});
	for (uint32_t l = layer_start_; l < layer_end_; l++) {
		rc = upload_layer(w.layers[l], layers_[l]);
		if (rc != 0)
			return rc;
	}
	return 0;
}

void Inkling2HipBackend::clear_model()
{
	invalidate_graphs();
	model_loaded_ = false;
	free_pool(weight_pool_);
	token_embd_ = HipWeight{};
	lm_head_ = HipWeight{};
	token_embd_norm_ = nullptr;
	output_norm_ = nullptr;
	output_res_query_ = nullptr;
	layers_.clear();
	schedule_.clear();
	max_blocks_ = 0u;
	n_bank_ = 0u;
	layer_start_ = 0u;
	layer_end_ = 0u;
	has_embed_ = false;
	has_head_ = false;
	experts_only_ = false;
	exp_start_ = 0u;
	exp_end_ = 0u;
}

} /* namespace inkling2_hip_detail */

} /* namespace cinder */
