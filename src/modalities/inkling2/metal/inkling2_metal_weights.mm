/*
 * Cinder: modalities/inkling2/metal/inkling2_metal_weights.mm
 */

#include "modalities/inkling2/metal/internal/inkling2_metal_impl.h"
#include "base/log.h"
#include "quant/quant_format.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace cinder
{
namespace inkling2_metal_detail
{

int Inkling2MetalBackend::load_model(const ModelStore &store, const ModelConfig &cfg,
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

	int rc = check_kernel_limits(cfg);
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
		if (!err.empty())
			CINDER_LOG_ERROR("metal", "inkling2: %s", err.c_str());
		return rc;
	}

	(void)sync();
	@autoreleasepool {
		clear_state();
		scratch_.release(rt_);
		release_buf(logits_buf_);
		clear_weights();
		cfg_ = cfg;
		schedule_ = inkling2_visit_schedule(cfg_);
		layer_start_ = layer_start;
		layer_end_ = layer_end;
		has_embed_ = (!slice.experts_only && load_embed);
		has_head_ = (!slice.experts_only && load_head);
		experts_only_ = slice.experts_only;
		exp_start_ = e0;
		exp_end_ = e1;
		rc = upload_weights(w);
		if (rc != 0) {
			clear_weights();
			schedule_.clear();
			layer_start_ = 0u;
			layer_end_ = 0u;
			has_embed_ = false;
			has_head_ = false;
			experts_only_ = false;
			exp_start_ = 0u;
			exp_end_ = 0u;
		}
	}
	n_hidden_ = 0u;
	depth_.clear();
	clear_split_state();
	return rc;
}

/* ------------------------------------------------------------------ */
/* Weights                                                            */
/* ------------------------------------------------------------------ */

/* The kernel capacities every configuration must respect. */
int Inkling2MetalBackend::check_kernel_limits(const ModelConfig &cfg)
{
	const Inkling2Params &ik = cfg.inkling2;
	const uint32_t n_blocks =
		(ik.attn_res_block > 0u) ? ceil_div(cfg.n_layers, ik.attn_res_block) : 0u;
	bool ok = cfg.n_layers > 0u && ik.loop_start <= ik.loop_end &&
	          ik.loop_end <= cfg.n_layers && cfg.n_heads > 0u && cfg.n_kv_heads > 0u &&
	          (cfg.n_heads % cfg.n_kv_heads) == 0u && cfg.head_dim > 0u &&
	          (cfg.head_dim % 4u) == 0u && cfg.head_dim <= kMaxHeadDim && ik.rel_dim > 0u &&
	          ik.rel_dim <= kMaxRelDim && ik.shortconv_kernel >= 2u &&
	          ik.shortconv_kernel <= kMaxConvTaps && cfg.n_experts > 0u &&
	          cfg.n_experts <= kMaxExperts && cfg.n_experts_used > 0u &&
	          cfg.n_experts_used <= std::min(kMaxTopK, cfg.n_experts) &&
	          ik.attn_res_block > 0u && n_blocks + 1u <= kMaxMixStates &&
	          ik.sliding_window > 0u && ik.log_scale_floor > 0u && ik.loop_passes > 0u &&
	          ik.loop_gate_rank > 0u && cfg.d_model > 0u && cfg.d_ff_expert > 0u &&
	          ik.situ_beta != 0.0f && ik.situ_linear_beta != 0.0f && cfg.vocab_size > 0u &&
	          cfg.vocab_size <= ik.vocab_padded;
	if (!ok) {
		CINDER_LOG_ERROR("metal",
		                 "inkling2: configuration exceeds the Metal kernel limits "
		                 "(head_dim %% 4 == 0 and <= %u, rel_dim <= %u, conv taps "
		                 "in [2, %u], "
		                 "experts <= %u, top_k <= %u, block states < %u)",
		                 kMaxHeadDim, kMaxRelDim, kMaxConvTaps, kMaxExperts, kMaxTopK,
		                 kMaxMixStates);
		return -ENOTSUP;
	}
	return 0;
}

int Inkling2MetalBackend::upload_vector(const std::vector<float> &v, id<MTLBuffer> &out)
{
	release_buf(out);
	if (v.empty())
		return -EINVAL;
	out = upload_bytes(v.data(), v.size() * sizeof(float));
	return out != nil ? 0 : -ENOMEM;
}

/* Matrix [K = dims[0], dims[1] rows]. */
int Inkling2MetalBackend::upload_matrix(const TensorView &tv, MetalWeight &out)
{
	release_rt_weight(rt_, out);
	if (tv.ndims < 2u || tv.dims[0] == 0u || tv.dims[1] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const WeightBundle wb = weight_bundle_from_tensor_view(tv);
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	int rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                    static_cast<uint32_t>(tv.dims[1]), false);
	if (rc != 0)
		return rc;

	out.format = wb.format;
	out.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
	out.n_planes = wb.n_planes;
	out.bits = wb.bits;
	out.group_size = wb.group_size;
	out.format_flags = wb.format_flags;
	out.format_meta[0] = wb.format_meta[0];
	out.format_meta[1] = wb.format_meta[1];
	out.K = static_cast<uint32_t>(tv.dims[0]);
	out.R = static_cast<uint32_t>(tv.dims[1]);

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t total_bytes = 0u;
		if (!pl.data || weight_plane_byte_span(pl, tv.dims[1], false, total_bytes) != 0 ||
		    total_bytes == 0u || total_bytes > std::numeric_limits<size_t>::max()) {
			release_rt_weight(rt_, out);
			return -EINVAL;
		}
		id<MTLBuffer> buf = upload_bytes(pl.data, static_cast<size_t>(total_bytes));
		if (buf == nil) {
			release_rt_weight(rt_, out);
			return -ENOMEM;
		}
		out.bufs[p] = buf;
		out.plane_dtypes[p] = pl.dtype;
		out.plane_layouts[p] = pl.layout;
		out.row_bytes[p] = pl.row_bytes;
		out.plane_bytes[p] = static_cast<size_t>(total_bytes);
		out.tile_r[p] = pl.tile_r;
		out.tile_k[p] = pl.tile_k;
		out.tile_row_phase[p] = pl.tile_row_phase;
	}
	if (!quant_reg_.supports_weight(out)) {
		release_rt_weight(rt_, out);
		return -ENOTSUP;
	}
	return 0;
}

/* Expert slice [exp_start, exp_end) of a 3D tensor [K, R, n_experts]. */
int Inkling2MetalBackend::upload_experts(const TensorView &tv, MetalExpertWeight &out,
                                         uint32_t exp_start, uint32_t exp_end)
{
	release_rt_weight(rt_, out);
	if (exp_start == exp_end)
		return 0;
	if (tv.ndims < 3u || tv.dims[0] == 0u || tv.dims[1] == 0u || tv.dims[2] == 0u ||
	    tv.dims[0] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[1] > std::numeric_limits<uint32_t>::max() ||
	    tv.dims[2] > std::numeric_limits<uint32_t>::max())
		return -EINVAL;
	const uint32_t total_exp = static_cast<uint32_t>(tv.dims[2]);
	if (exp_start > exp_end || exp_end > total_exp)
		return -EINVAL;
	const WeightBundle wb = weight_bundle_from_tensor_view(tv);
	if (!wb.materialized || wb.n_planes == 0u || wb.n_planes > kMaxWeightPlanes)
		return -EINVAL;
	int rc = quant_reg_.validate_bundle(wb, static_cast<uint32_t>(tv.dims[0]),
	                                    static_cast<uint32_t>(tv.dims[1]), true);
	if (rc != 0)
		return rc;

	const uint32_t n_local = exp_end - exp_start;
	out.format = wb.format;
	out.type = (wb.ggml_type != GgmlType::Unknown) ? wb.ggml_type : tv.type;
	out.n_planes = wb.n_planes;
	out.bits = wb.bits;
	out.group_size = wb.group_size;
	out.format_flags = wb.format_flags;
	out.format_meta[0] = wb.format_meta[0];
	out.format_meta[1] = wb.format_meta[1];
	out.K = static_cast<uint32_t>(tv.dims[0]);
	out.R = static_cast<uint32_t>(tv.dims[1]);
	out.n_experts = n_local;

	for (uint32_t p = 0u; p < wb.n_planes; p++) {
		const WeightPlane &pl = wb.planes[p];
		uint64_t exp_stride = 0u;
		size_t byte_off = 0u, slice_bytes = 0u;
		if (!pl.data ||
		    weight_plane_expert_slice_span(pl, tv.dims[1], exp_start, n_local, exp_stride,
		                                   byte_off, slice_bytes) != 0 ||
		    slice_bytes == 0u) {
			release_rt_weight(rt_, out);
			return -EINVAL;
		}
		id<MTLBuffer> buf = upload_bytes(pl.data + byte_off, slice_bytes);
		if (buf == nil) {
			release_rt_weight(rt_, out);
			return -ENOMEM;
		}
		out.bufs[p] = buf;
		out.plane_dtypes[p] = pl.dtype;
		out.plane_layouts[p] = pl.layout;
		out.row_bytes[p] = pl.row_bytes;
		out.plane_bytes[p] = slice_bytes;
		out.tile_r[p] = pl.tile_r;
		out.tile_k[p] = pl.tile_k;
		out.expert_stride[p] = exp_stride;
	}
	if (!quant_reg_.supports_expert_weight(out)) {
		release_rt_weight(rt_, out);
		return -ENOTSUP;
	}
	return 0;
}

int Inkling2MetalBackend::upload_layer(uint32_t l, const Inkling2LayerWeights &src)
{
	LayerGpu &lw = layers_[l];
	lw.swa = src.swa;
	lw.has_loop = src.has_loop;
	lw.rel_extent = src.rel_extent;
	lw.attn_res_nq = src.attn_res_nq;
	lw.host_down_scale = src.down_scale;

	int rc = 0;
	auto chk = [&](int v) {
		if (rc == 0)
			rc = v;
	};
	if (!experts_only_) {
		chk(upload_matrix(src.wq, lw.wq));
		chk(upload_matrix(src.wk, lw.wk));
		chk(upload_matrix(src.wv, lw.wv));
		chk(upload_matrix(src.wo, lw.wo));
		chk(upload_matrix(src.wgate, lw.wgate));
		chk(upload_matrix(src.wrel, lw.wrel));
		chk(upload_matrix(src.wsink, lw.wsink));
		chk(upload_matrix(src.router, lw.router));
		if (!src.swa) {
			chk(upload_matrix(src.k_conv_proj, lw.k_conv_proj));
			chk(upload_matrix(src.v_conv_proj, lw.v_conv_proj));
		}
	}
	if (exp_start_ < exp_end_) {
		chk(upload_experts(src.gate_up_exps, lw.gate_up, exp_start_, exp_end_));
		chk(upload_experts(src.down_exps, lw.down, exp_start_, exp_end_));
	}
	if (rc != 0)
		return rc;
	if (exp_start_ < exp_end_) {
		/* The registry must offer the SiTU gate/up kernel for this expert format. */
		const MetalQuantOps *ops = quant_reg_.find_ops(lw.gate_up.format);
		if (!ops || !ops->encode_moe_gate_up_situ)
			return -ENOTSUP;
	}

	chk(upload_vector(src.gate_up_scale, lw.gate_up_scale));
	chk(upload_vector(src.down_scale, lw.down_scale));
	if (experts_only_)
		return rc;

	std::vector<float> in_norms;
	if (src.swa) {
		for (uint32_t j = 0u; j < 3u; j++)
			in_norms.insert(in_norms.end(), src.attn_norm.begin(), src.attn_norm.end());
	} else {
		in_norms = src.q_inp_norm;
		in_norms.insert(in_norms.end(), src.k_inp_norm.begin(), src.k_inp_norm.end());
		in_norms.insert(in_norms.end(), src.v_inp_norm.begin(), src.v_inp_norm.end());
	}
	chk(upload_vector(in_norms, lw.in_norm_w));
	chk(upload_vector(src.q_clip, lw.q_clip));
	chk(upload_vector(src.rel_clip, lw.rel_clip));
	chk(upload_vector(src.rel_bias, lw.rel_bias));
	chk(upload_vector(src.k_conv, lw.k_conv));
	chk(upload_vector(src.v_conv, lw.v_conv));
	chk(upload_vector(src.attn_post_conv, lw.attn_post_conv));
	chk(upload_vector(src.ffn_post_conv, lw.ffn_post_conv));
	if (src.attn_res_nq > 0u)
		chk(upload_vector(src.attn_res_query, lw.attn_res_query));
	chk(upload_vector(src.ffn_res_query, lw.ffn_res_query));
	chk(upload_vector(src.ffn_norm, lw.ffn_norm));
	chk(upload_vector(src.router_bias, lw.router_bias));
	if (src.has_loop) {
		chk(upload_vector(src.msg_query, lw.msg_query));
		for (uint32_t c = 0u; c < kInkling2CtrlCount; c++) {
			chk(upload_matrix(src.ctrl_down[c], lw.ctrl_down[c]));
			chk(upload_matrix(src.ctrl_gain[c], lw.ctrl_gain[c]));
			chk(upload_matrix(src.ctrl_forget[c], lw.ctrl_forget[c]));
		}
	}
	return rc;
}

int Inkling2MetalBackend::upload_weights(const Inkling2Weights &w)
{
	int rc = 0;
	if (has_embed_) {
		rc = upload_matrix(w.token_embd, token_embd_);
		if (rc == 0 && !quant_reg_.supports_embed(token_embd_))
			rc = -ENOTSUP;
		if (rc == 0)
			rc = upload_vector(w.token_embd_norm, embd_norm_w_);
	}
	if (rc == 0 && has_head_) {
		rc = upload_vector(w.output_norm, output_norm_w_);
		if (rc == 0)
			rc = upload_vector(w.output_res_query, output_res_query_);
		/* Keep physical lm_head_.R (vocab_padded); callers crop each row to cfg_.vocab_size. */
		if (rc == 0)
			rc = upload_matrix(w.lm_head, lm_head_);
	}
	if (rc == 0 && !experts_only_) {
		const std::vector<float> ones(cfg_.d_model, 1.0f);
		rc = upload_vector(ones, ones_);
		if (rc == 0) {
			const std::vector<float> ones_exp(cfg_.n_experts, 1.0f);
			rc = upload_vector(ones_exp, ones_exp_);
		}
	}
	if (rc != 0)
		return rc;
	layers_.assign(cfg_.n_layers, LayerGpu{});
	for (uint32_t l = layer_start_; l < layer_end_ && rc == 0; l++)
		rc = upload_layer(l, w.layers[l]);
	return rc;
}

void Inkling2MetalBackend::clear_weights()
{
	release_rt_weight(rt_, token_embd_);
	release_rt_weight(rt_, lm_head_);
	release_buf(embd_norm_w_);
	release_buf(output_norm_w_);
	release_buf(output_res_query_);
	release_buf(ones_);
	release_buf(ones_exp_);
	for (LayerGpu &lw : layers_)
		lw.release(rt_);
	layers_.clear();
}

} /* namespace inkling2_metal_detail */

} /* namespace cinder */
