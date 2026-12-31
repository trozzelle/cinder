/*
 * Cinder: formats/gguf/config_parse_inkling_mla.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "core/mla_model.h"
#include "formats/encoder_model.h"
#include <cerrno>
#include <cmath>
#include <limits>

namespace cinder
{
using namespace cinder::gguf_detail;

namespace gguf_detail
{

int parse_inkling2_params(const GgufFile &g, const std::string &p, ModelConfig &out,
                          std::string *err)
{
	Inkling2Params &ik = out.inkling2;
	auto req_u32 = [&](const char *key, uint32_t &dst) -> bool {
		if (g.get_u32(p + key, dst) && dst > 0u)
			return true;
		set_err(err, "missing or zero '" + p + key + "'");
		return false;
	};
	auto req_f32 = [&](const char *key, float &dst, bool allow_zero) -> bool {
		if (g.get_f32(p + key, dst) && std::isfinite(dst) &&
		    (allow_zero ? dst >= 0.0f : dst > 0.0f))
			return true;
		set_err(err, "missing or invalid '" + p + key + "'");
		return false;
	};

	if (!req_u32("vocab_size_unpadded", out.vocab_size) ||
	    !req_u32("loop.start", ik.loop_start) || !req_u32("loop.end", ik.loop_end) ||
	    !req_u32("loop.count", ik.loop_passes) ||
	    !req_u32("loop.gate_rank", ik.loop_gate_rank) ||
	    !req_u32("attn_res.block_size", ik.attn_res_block) ||
	    !req_u32("attention.sliding_window", ik.sliding_window) ||
	    !req_u32("attention.relative_length", ik.rel_dim) ||
	    !req_u32("attention.relative_extent", ik.rel_extent) ||
	    !req_u32("attention.log_scale_floor", ik.log_scale_floor) ||
	    !req_u32("shortconv.l_cache", ik.shortconv_kernel) ||
	    !req_f32("attention.qk_clip", ik.qk_clip, false) ||
	    !req_f32("attention.relative_clip", ik.rel_clip, false) ||
	    !req_f32("attention.log_scale_alpha", ik.log_scale_alpha, true) ||
	    !req_f32("activation.situ_beta", ik.situ_beta, false) ||
	    !req_f32("activation.situ_linear_beta", ik.situ_linear_beta, false))
		return -EINVAL;

	ik.final_logit_softcap = 0.0f;
	if (g.find_meta(p + "final_logit_softcapping") &&
	    !req_f32("final_logit_softcapping", ik.final_logit_softcap, true))
		return -EINVAL;

	bool varying = false;
	if (g.get_bool(p + "loop.varying", varying) && varying) {
		set_err(err, "inkling2_loop: variable loop passes "
		             "are not supported");
		return -ENOTSUP;
	}

	ik.vocab_padded = out.vocab_size;
	g.get_u32(p + "vocab_size", ik.vocab_padded);
	if (const TensorView *emb = g.find_tensor("token_embd.weight");
	    emb && emb->ndims >= 2 && emb->dims[1] <= std::numeric_limits<uint32_t>::max())
		ik.vocab_padded = static_cast<uint32_t>(emb->dims[1]);
	if (out.vocab_size > ik.vocab_padded) {
		set_err(err, "inkling2_loop: unpadded vocabulary "
		             "exceeds the embedding rows");
		return -EINVAL;
	}

	std::vector<uint32_t> pattern;
	if (!g.get_u32_array(p + "attention.sliding_window_pattern", pattern) ||
	    pattern.size() != out.n_layers) {
		set_err(err, "inkling2_loop: '" + p +
		                     "attention.sliding_window_pattern'"
		                     " must list every layer");
		return -EINVAL;
	}
	ik.swa_layers.assign(pattern.size(), 0u);
	for (size_t i = 0; i < pattern.size(); i++)
		ik.swa_layers[i] = pattern[i] != 0u ? 1u : 0u;

	const uint32_t blk = ik.attn_res_block;
	if (ik.loop_passes < 2u || ik.loop_start >= ik.loop_end || ik.loop_end > out.n_layers ||
	    (ik.loop_start % blk) != 0u || (ik.loop_end % blk) != 0u) {
		set_err(err, "inkling2_loop: invalid loop core [" + std::to_string(ik.loop_start) +
		                     ", " + std::to_string(ik.loop_end) + ") x " +
		                     std::to_string(ik.loop_passes) + " for block size " +
		                     std::to_string(blk));
		return -EINVAL;
	}
	{
		/* Bound the visit schedule like block_count (per-visit KV/conv state). */
		const uint64_t visits =
			static_cast<uint64_t>(out.n_layers) +
			static_cast<uint64_t>(ik.loop_passes - 1u) * (ik.loop_end - ik.loop_start);
		if (visits > 4096u) {
			set_err(err, "inkling2_loop: loop schedule "
			             "exceeds 4096 layer visits");
			return -EINVAL;
		}
	}
	if (ik.shortconv_kernel < 2u || ik.shortconv_kernel > 64u) {
		set_err(err, "inkling2_loop: short-convolution "
		             "kernel must be in [2, 64]");
		return -EINVAL;
	}
	if (out.n_mtp_layers != 0u) {
		set_err(err, "inkling2_loop: nextn MTP blocks are "
		             "not supported");
		return -ENOTSUP;
	}

	/* Attention geometry must be uniform across layers and both layer kinds. */
	std::vector<uint32_t> heads;
	std::vector<uint32_t> kv_heads;
	if (g.get_u32_array(p + "attention.head_count", heads)) {
		for (uint32_t h : heads) {
			if (h != out.n_heads) {
				set_err(err, "inkling2_loop: per-layer "
				             "head counts must be "
				             "uniform");
				return -ENOTSUP;
			}
		}
	}
	if (g.get_u32_array(p + "attention.head_count_kv", kv_heads)) {
		for (uint32_t h : kv_heads) {
			if (h != out.n_kv_heads) {
				set_err(err, "inkling2_loop: per-layer "
				             "KV head counts must be "
				             "uniform");
				return -ENOTSUP;
			}
		}
	}
	uint32_t v_len = out.head_dim;
	uint32_t k_swa = out.head_dim;
	uint32_t v_swa = out.head_dim;
	g.get_u32(p + "attention.value_length", v_len);
	g.get_u32(p + "attention.key_length_swa", k_swa);
	g.get_u32(p + "attention.value_length_swa", v_swa);
	if (v_len != out.head_dim || k_swa != out.head_dim || v_swa != out.head_dim) {
		set_err(err, "inkling2_loop: key/value head sizes "
		             "must match across layer kinds");
		return -ENOTSUP;
	}
	if (!out.is_moe() || out.n_experts_used == 0u || out.d_ff_expert == 0u) {
		set_err(err, "inkling2_loop: incomplete MoE "
		             "dimensions");
		return -EINVAL;
	}

	out.rotary_dim = 0u; /* no RoPE: positions enter through the relative bias */
	out.rope_theta = 0.0f;
	out.layer_kinds.assign(out.n_layers, LayerKind::FullAttention);
	out.has_attn_output_gate = true;
	return 0;
}

/*
 * DeepSeek-family `deepseek2` metadata (MLA ranks and per-head sizes, YaRN, noaux_tc / softmax
 * routing). The raw keys are gathered here; mla_apply_gguf_meta() owns their interpretation so
 * the GGUF and HF front ends agree on the resulting ModelConfig.
 */
int parse_deepseek_mla_params(const GgufFile &g, const std::string &p, uint32_t first_moe_layer,
                              ModelConfig &out, std::string *err)
{
	MlaGgufMeta meta;
	g.get_u32(p + "attention.q_lora_rank", meta.q_lora_rank);
	g.get_u32(p + "attention.kv_lora_rank", meta.kv_lora_rank);
	g.get_u32(p + "attention.key_length", meta.key_length);
	g.get_u32(p + "attention.value_length", meta.value_length);
	g.get_u32(p + "attention.key_length_mla", meta.key_length_mla);
	g.get_u32(p + "attention.value_length_mla", meta.value_length_mla);
	if (!g.get_u32(p + "rope.dimension_count", meta.rope_dim)) {
		set_err(err, "missing '" + p + "rope.dimension_count'");
		return -EINVAL;
	}

	std::string scaling_type;
	if (g.get_string(p + "rope.scaling.type", scaling_type)) {
		if (scaling_type == "yarn") {
			meta.rope_scaling_yarn = true;
		} else if (!scaling_type.empty() && scaling_type != "none") {
			set_err(err, "unsupported '" + p + "rope.scaling.type' '" + scaling_type +
			                     "' for MLA (only yarn is implemented)");
			return -ENOTSUP;
		}
	}
	g.get_f32(p + "rope.scaling.factor", meta.rope_scaling_factor);
	g.get_u32(p + "rope.scaling.original_context_length", meta.rope_orig_ctx);
	g.get_f32(p + "rope.scaling.yarn_log_multiplier", meta.yarn_log_mul);
	g.get_f32(p + "rope.scaling.yarn_beta_fast", meta.yarn_beta_fast);
	g.get_f32(p + "rope.scaling.yarn_beta_slow", meta.yarn_beta_slow);
	if (!std::isfinite(meta.rope_scaling_factor) || !std::isfinite(meta.yarn_log_mul) ||
	    !std::isfinite(meta.yarn_beta_fast) || !std::isfinite(meta.yarn_beta_slow)) {
		set_err(err, "non-finite YaRN metadata under '" + p + "rope.scaling.*'");
		return -EINVAL;
	}

	g.get_u32(p + "leading_dense_block_count", meta.leading_dense_blocks);
	g.get_u32(p + "expert_shared_count", meta.expert_shared_count);
	g.get_u32(p + "expert_group_count", meta.expert_group_count);
	g.get_u32(p + "expert_group_used_count", meta.expert_group_used);
	g.get_u32(p + "expert_gating_func", meta.expert_gating_func);
	g.get_f32(p + "expert_weights_scale", meta.expert_weights_scale);
	g.get_bool(p + "expert_weights_norm", meta.expert_weights_norm);
	if (!std::isfinite(meta.expert_weights_scale)) {
		set_err(err, "non-finite '" + p + "expert_weights_scale'");
		return -EINVAL;
	}
	meta.has_router_bias = g.find_tensor("blk." + std::to_string(first_moe_layer) +
	                                     ".exp_probs_b.bias") != nullptr;
	return mla_apply_gguf_meta(meta, out, err);
}

} /* namespace gguf_detail */
} /* namespace cinder */
