/*
 * Cinder: formats/hf_config/llm_tensor_map_core.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"

namespace cinder
{
using namespace cinder::hf_detail;

bool hf_map_to_canonical(const std::string &stripped, const ModelConfig &cfg,
                         std::string &out_canon, int32_t *out_expert_idx,
                         std::string *out_expert_kind, uint32_t *out_expert_layer)
{
	if (out_expert_idx)
		*out_expert_idx = -1;

	if (stripped == "embed_tokens.weight" || stripped == "embeddings.weight") {
		out_canon = "token_embd.weight";
		return true;
	}
	if (stripped == "norm.weight" || stripped == "norm_f.weight" ||
	    stripped == "embedding_norm.weight" || stripped == "final_layernorm.weight") {
		out_canon = "output_norm.weight";
		return true;
	}
	if (stripped == "lm_head.weight") {
		out_canon = "output.weight";
		return true;
	}
	if (stripped == "embeddings.word_embeddings.weight" ||
	    stripped == "embeddings.tok_embeddings.weight") {
		out_canon = "token_embd.weight";
		return true;
	}
	if (stripped == "embeddings.position_embeddings.weight") {
		out_canon = "position_embd.weight";
		return true;
	}
	if (stripped == "embeddings.token_type_embeddings.weight") {
		out_canon = "token_type_embd.weight";
		return true;
	}
	if (stripped == "embeddings.LayerNorm.weight" || stripped == "embeddings.LayerNorm.gamma" ||
	    stripped == "embeddings.norm.weight") {
		out_canon = "token_embd_norm.weight";
		return true;
	}
	if (stripped == "embeddings.LayerNorm.bias" || stripped == "embeddings.LayerNorm.beta" ||
	    stripped == "embeddings.norm.bias") {
		out_canon = "token_embd_norm.bias";
		return true;
	}
	if (stripped == "final_norm.weight" || stripped == "encoder.final_norm.weight") {
		out_canon = "output_norm.weight";
		return true;
	}
	if (stripped == "final_norm.bias" || stripped == "encoder.final_norm.bias") {
		out_canon = "output_norm.bias";
		return true;
	}
	if (stripped == "pooler.dense.weight" || stripped == "classifier.dense.weight" ||
	    stripped == "head.dense.weight") {
		out_canon = "cls.pooler.weight";
		return true;
	}
	if (stripped == "pooler.dense.bias" || stripped == "classifier.dense.bias" ||
	    stripped == "head.dense.bias") {
		out_canon = "cls.pooler.bias";
		return true;
	}
	if (stripped == "head.norm.weight") {
		out_canon = "cls.norm.weight";
		return true;
	}
	if (stripped == "head.norm.bias") {
		out_canon = "cls.norm.bias";
		return true;
	}
	if (stripped == "classifier.weight" || stripped == "classifier.out_proj.weight") {
		out_canon = "cls.output.weight";
		return true;
	}
	if (stripped == "classifier.bias" || stripped == "classifier.out_proj.bias") {
		out_canon = "cls.output.bias";
		return true;
	}
	if (starts_with(stripped, "st_dense.")) {
		out_canon = stripped;
		return true;
	}
	if (stripped == "hyper_connection_mixer.hc_norm.weight") {
		out_canon = "output_hc_norm.weight";
		return true;
	}
	if (stripped == "hyper_connection_mixer.input_mix_weight_down.weight") {
		out_canon = "output_hc_down.weight";
		return true;
	}
	if (stripped == "hyper_connection_mixer.input_mix_weight_up.weight") {
		out_canon = "output_hc_up.weight";
		return true;
	}
	if (stripped == "per_layer_token_embd.weight" || stripped == "per_layer_tok_embd.weight" ||
	    stripped == "per_layer_token_embd.scale" || stripped == "per_layer_tok_embd.scale") {
		out_canon = stripped;
		return true;
	}
	if (stripped == "embed_tokens_per_layer.weight") {
		out_canon = "per_layer_token_embd.weight";
		return true;
	}
	if (stripped == "per_layer_model_projection.weight") {
		out_canon = "per_layer_model_proj.weight";
		return true;
	}
	if (stripped == "per_layer_projection_norm.weight") {
		out_canon = "per_layer_proj_norm.weight";
		return true;
	}
	if (stripped == "altup_proj.weight" || stripped == "altup_unembd_proj.weight") {
		out_canon = stripped;
		return true;
	}
	if (starts_with(stripped, "altup_projections.") && ends_with(stripped, ".weight")) {
		const size_t pfx_len = std::strlen("altup_projections.");
		const size_t sfx_len = std::strlen(".weight");
		std::string idx_str = stripped.substr(pfx_len, stripped.size() - pfx_len - sfx_len);
		if (!idx_str.empty()) {
			bool all_digits = true;
			for (char c : idx_str)
				if (c < '0' || c > '9')
					all_digits = false;
			if (all_digits) {
				out_canon = "altup_proj." + idx_str + ".weight";
				return true;
			}
		}
	}
	if (starts_with(stripped, "altup_unembed_projections.") && ends_with(stripped, ".weight")) {
		const size_t pfx_len = std::strlen("altup_unembed_projections.");
		const size_t sfx_len = std::strlen(".weight");
		std::string idx_str = stripped.substr(pfx_len, stripped.size() - pfx_len - sfx_len);
		if (!idx_str.empty()) {
			bool all_digits = true;
			for (char c : idx_str)
				if (c < '0' || c > '9')
					all_digits = false;
			if (all_digits) {
				out_canon = "altup_unembd_proj." + idx_str + ".weight";
				return true;
			}
		}
	}

	if (starts_with(stripped, "mtp.")) {
		/* Nemotron-H trailing MTP weights are ignored in causal-LM trunk mode. */
		if (cfg.is_nemotron_h())
			return false;
		std::string rest = stripped.substr(4u);
		const std::string pfx = "blk." + std::to_string(cfg.n_layers) + ".";
		if (cfg.is_glm5()) {
			/* mlx-lm names the embedded block `mtp.0.block.<layer tensor>` next to `mtp.0.{eh_proj,enorm,hnorm,norm}`. */
			if (starts_with(rest, "0."))
				rest.erase(0, 2u);
			if (starts_with(rest, "block."))
				rest.erase(0, 6u);
		}
		if (rest == "enorm.weight" || rest == "pre_fc_norm_embedding.weight") {
			out_canon = pfx + "nextn.enorm.weight";
			return true;
		}
		if (rest == "hnorm.weight" || rest == "pre_fc_norm_hidden.weight") {
			out_canon = pfx + "nextn.hnorm.weight";
			return true;
		}
		if (rest == "eh_proj.weight" || rest == "fc.weight") {
			out_canon = pfx + "nextn.eh_proj.weight";
			return true;
		}
		if (rest == "shared_head.norm.weight" || rest == "norm.weight") {
			out_canon = pfx + "nextn.shared_head_norm.weight";
			return true;
		}
		if (rest == "hyper_connection_mixer.hc_norm.weight") {
			out_canon = pfx + "nextn.hc_head_norm.weight";
			return true;
		}
		if (rest == "hyper_connection_mixer.input_mix_weight_down.weight") {
			out_canon = pfx + "nextn.hc_head_down.weight";
			return true;
		}
		if (rest == "hyper_connection_mixer.input_mix_weight_up.weight") {
			out_canon = pfx + "nextn.hc_head_up.weight";
			return true;
		}
		if (starts_with(rest, "layers.0."))
			rest.erase(0, 9u);
		else if (starts_with(rest, "layer."))
			rest.erase(0, 6u);
		std::string fake = "layers." + std::to_string(cfg.n_layers) + "." + rest;
		return hf_map_to_canonical(fake, cfg, out_canon, out_expert_idx, out_expert_kind,
		                           out_expert_layer);
	}

	size_t layer_num_off = 0u;
	if (starts_with(stripped, "layers."))
		layer_num_off = 7u;
	else if (starts_with(stripped, "encoder.layer."))
		layer_num_off = 14u;
	else if (starts_with(stripped, "encoder.layers."))
		layer_num_off = 15u;
	else
		return false;
	size_t dot = stripped.find('.', layer_num_off);
	if (dot == std::string::npos || dot <= layer_num_off)
		return false;
	uint64_t layer_u64 = 0u;
	for (size_t i = layer_num_off; i < dot; i++) {
		char c = stripped[i];
		if (c < '0' || c > '9')
			return false;
		layer_u64 = layer_u64 * 10u + static_cast<uint64_t>(c - '0');
		if (layer_u64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
			return false;
	}
	uint32_t layer = static_cast<uint32_t>(layer_u64);
	std::string sub = stripped.substr(dot + 1u);
	std::string pfx = "blk." + std::to_string(layer) + ".";

	if (cfg.is_glm5()) {
		/* mlx-lm groups the KDA decay gate under `forget_gate` and names the mHC sets `attn_hc.*` / `ffn_hc.*`. */
		static const std::string kForget = "self_attn.forget_gate.";
		if (starts_with(sub, kForget))
			sub = "self_attn." + sub.substr(kForget.size());
		for (const char *site : {"attn", "ffn"}) {
			const std::string head = std::string(site) + "_hc.";
			if (starts_with(sub, head)) {
				out_canon = pfx + "hc_" + site + "_" + sub.substr(head.size());
				return true;
			}
		}
		/* Kimi Delta Attention (q / k / v / o reuse the generic attention names below). */
		static const struct {
			const char *hf;
			const char *canon;
		} kKda[] = {
			{"self_attn.q_conv1d.weight", "kda_q_conv1d.weight"},
			{"self_attn.k_conv1d.weight", "kda_k_conv1d.weight"},
			{"self_attn.v_conv1d.weight", "kda_v_conv1d.weight"},
			{"self_attn.conv1d.weight", "kda_conv1d.weight"},
			{"self_attn.f_a_proj.weight", "kda_f_a.weight"},
			{"self_attn.f_b_proj.weight", "kda_f_b.weight"},
			{"self_attn.g_a_proj.weight", "kda_g_a.weight"},
			{"self_attn.g_b_proj.weight", "kda_g_b.weight"},
			{"self_attn.b_proj.weight", "kda_b.weight"},
			{"self_attn.A_log", "kda_a_log"},
			{"self_attn.dt_bias", "kda_dt.bias"},
			{"self_attn.o_norm.weight", "kda_o_norm.weight"},
			/* DeepSeek Sparse Attention indexer */
			{"self_attn.indexer.wq_b.weight", "indexer.wq_b.weight"},
			{"self_attn.indexer.wk.weight", "indexer.wk.weight"},
			{"self_attn.indexer.weights_proj.weight", "indexer.weights_proj.weight"},
			{"self_attn.indexer.k_norm.weight", "indexer.k_norm.weight"},
			{"self_attn.indexer.k_norm.bias", "indexer.k_norm.bias"},
			{"self_attn.indexer.index_kpool_compress_ape",
		         "indexer.index_kpool_compress_ape"},
			{"self_attn.indexer.index_kpool_compress_ape.weight",
		         "indexer.index_kpool_compress_ape"},
			{"self_attn.indexer.index_kpool_compress_gate",
		         "indexer.index_kpool_compress_gate"},
			{"self_attn.indexer.index_kpool_compress_gate.weight",
		         "indexer.index_kpool_compress_gate"},
		};
		for (const auto &m : kKda) {
			if (sub == m.hf) {
				out_canon = pfx + m.canon;
				return true;
			}
		}
	}

	if (sub == "input_layernorm.weight" || sub == "norm.weight" ||
	    sub == "operator_norm.weight") {
		out_canon = pfx + "attn_norm.weight";
		return true;
	}
	if (sub == "pre_ff_layernorm.weight" || sub == "ffn_norm.weight") {
		out_canon = pfx + "ffn_norm.weight";
		return true;
	}
	if (cfg.has_post_norms || cfg.is_gemma3()) {
		if (sub == "post_attention_layernorm.weight") {
			out_canon = pfx + "attn_post_norm.weight";
			return true;
		}
		if (sub == "pre_feedforward_layernorm.weight") {
			out_canon = pfx + "ffn_norm.weight";
			return true;
		}
		if (sub == "post_feedforward_layernorm.weight") {
			out_canon = pfx + "ffn_post_norm.weight";
			return true;
		}
		if (sub == "pre_feedforward_layernorm_2.weight") {
			out_canon = pfx + "pre_ffw_norm_2.weight";
			return true;
		}
		if (sub == "post_feedforward_layernorm_1.weight") {
			out_canon = pfx + "post_ffw_norm_1.weight";
			return true;
		}
		if (sub == "post_feedforward_layernorm_2.weight") {
			out_canon = pfx + "post_ffw_norm_2.weight";
			return true;
		}
	} else {
		if (sub == "post_attention_layernorm.weight") {
			out_canon = pfx + "post_attention_norm.weight";
			return true;
		}
	}

	/* BERT / RoBERTa / XLM-RoBERTa layer weights */
	if (sub == "attention.self.query.weight") {
		out_canon = pfx + "attn_q.weight";
		return true;
	}
	if (sub == "attention.self.query.bias") {
		out_canon = pfx + "attn_q.bias";
		return true;
	}
	if (sub == "attention.self.key.weight") {
		out_canon = pfx + "attn_k.weight";
		return true;
	}
	if (sub == "attention.self.key.bias") {
		out_canon = pfx + "attn_k.bias";
		return true;
	}
	if (sub == "attention.self.value.weight") {
		out_canon = pfx + "attn_v.weight";
		return true;
	}
	if (sub == "attention.self.value.bias") {
		out_canon = pfx + "attn_v.bias";
		return true;
	}
	if (sub == "attention.output.dense.weight") {
		out_canon = pfx + "attn_output.weight";
		return true;
	}
	if (sub == "attention.output.dense.bias") {
		out_canon = pfx + "attn_output.bias";
		return true;
	}
	if (sub == "attention.output.LayerNorm.weight" ||
	    sub == "attention.output.LayerNorm.gamma") {
		out_canon = pfx + "attn_post_norm.weight";
		return true;
	}
	if (sub == "attention.output.LayerNorm.bias" || sub == "attention.output.LayerNorm.beta") {
		out_canon = pfx + "attn_post_norm.bias";
		return true;
	}
	if (sub == "intermediate.dense.weight") {
		out_canon = pfx + "ffn_up.weight";
		return true;
	}
	if (sub == "intermediate.dense.bias") {
		out_canon = pfx + "ffn_up.bias";
		return true;
	}
	if (sub == "output.dense.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "output.dense.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}
	if (sub == "output.LayerNorm.weight" || sub == "output.LayerNorm.gamma") {
		out_canon = pfx + "ffn_post_norm.weight";
		return true;
	}
	if (sub == "output.LayerNorm.bias" || sub == "output.LayerNorm.beta") {
		out_canon = pfx + "ffn_post_norm.bias";
		return true;
	}

	/* ModernBERT layer weights */
	if (sub == "attn_norm.weight") {
		out_canon = pfx + "attn_norm.weight";
		return true;
	}
	if (sub == "attn_norm.bias") {
		out_canon = pfx + "attn_norm.bias";
		return true;
	}
	if (sub == "attn.Wqkv.weight") {
		out_canon = pfx + "attn_qkv.weight";
		return true;
	}
	if (sub == "attn.Wqkv.bias") {
		out_canon = pfx + "attn_qkv.bias";
		return true;
	}
	if (sub == "attn.Wo.weight") {
		out_canon = pfx + "attn_output.weight";
		return true;
	}
	if (sub == "attn.Wo.bias") {
		out_canon = pfx + "attn_output.bias";
		return true;
	}
	if (sub == "mlp_norm.weight") {
		out_canon = pfx + "ffn_norm.weight";
		return true;
	}
	if (sub == "mlp_norm.bias") {
		out_canon = pfx + "ffn_norm.bias";
		return true;
	}
	if (sub == "mlp.Wi.weight") {
		out_canon = pfx + "ffn_gate_up.weight";
		return true;
	}
	if (sub == "mlp.Wi.bias") {
		out_canon = pfx + "ffn_gate_up.bias";
		return true;
	}
	if (sub == "mlp.Wo.weight") {
		out_canon = pfx + "ffn_down.weight";
		return true;
	}
	if (sub == "mlp.Wo.bias") {
		out_canon = pfx + "ffn_down.bias";
		return true;
	}

	/* Qwen4 mHC per-layer hyper-connection mixers */
	if (sub == "attn_hyper_connection.hc_norm.weight") {
		out_canon = pfx + "hc_attn_norm.weight";
		return true;
	}
	if (sub == "attn_hyper_connection.input_mix_weight_down.weight") {
		out_canon = pfx + "hc_attn_down.weight";
		return true;
	}
	if (sub == "attn_hyper_connection.input_mix_weight_up.weight") {
		out_canon = pfx + "hc_attn_up.weight";
		return true;
	}
	if (sub == "attn_hyper_connection.block_inject_weight.weight") {
		out_canon = pfx + "hc_attn_inject.weight";
		return true;
	}
	if (sub == "mlp_hyper_connection.hc_norm.weight") {
		out_canon = pfx + "hc_ffn_norm.weight";
		return true;
	}
	if (sub == "mlp_hyper_connection.input_mix_weight_down.weight") {
		out_canon = pfx + "hc_ffn_down.weight";
		return true;
	}
	if (sub == "mlp_hyper_connection.input_mix_weight_up.weight") {
		out_canon = pfx + "hc_ffn_up.weight";
		return true;
	}
	if (sub == "mlp_hyper_connection.block_inject_weight.weight") {
		out_canon = pfx + "hc_ffn_inject.weight";
		return true;
	}

	/* Qwen4 QSA Sparse Indexer (fused Q+K projection & Q/K norms) */
	if (sub == "self_attn.indexer.index_qk_proj.weight") {
		out_canon = pfx + "indexer.qk_proj.weight";
		return true;
	}
	if (sub == "self_attn.indexer.q_layernorm.weight") {
		out_canon = pfx + "indexer.q_norm.weight";
		return true;
	}
	if (sub == "self_attn.indexer.k_layernorm.weight") {
		out_canon = pfx + "indexer.k_norm.weight";
		return true;
	}

	/* Qwen4 PLE per-layer projections, norms, dilated conv1d, metadata & sharded n-gram tables */
	if (sub == "ple.key_proj.weight") {
		out_canon = pfx + "ple_key.weight";
		return true;
	}
	if (sub == "ple.value_proj.weight") {
		out_canon = pfx + "ple_value.weight";
		return true;
	}
	if (sub == "ple.conv1d.weight") {
		out_canon = pfx + "ple_conv1d.weight";
		return true;
	}
	if (sub == "ple.norm_key.weight") {
		out_canon = pfx + "ple_norm_key.weight";
		return true;
	}
	if (sub == "ple.norm_query.weight") {
		out_canon = pfx + "ple_norm_query.weight";
		return true;
	}
	if (sub == "ple.norm_conv.weight") {
		out_canon = pfx + "ple_norm_conv.weight";
		return true;
	}
	if (sub == "ple.ple_embedding.layer_multipliers") {
		out_canon = pfx + "ple_layer_multipliers";
		return true;
	}
	if (sub == "ple.ple_embedding.ngram_heads_offsets") {
		out_canon = pfx + "ple_head_offsets";
		return true;
	}
	if (sub == "ple.ple_embedding.ngram_heads_vocab_sizes") {
		out_canon = pfx + "ple_head_vocab_sizes";
		return true;
	}
	{
		static constexpr const char kPleShardPfx[] =
			"ple.ple_embedding.ngram_embedding.shard_";
		static constexpr const char kPleShardSuf[] = ".weight";
		const size_t sp_len = sizeof(kPleShardPfx) - 1u;
		const size_t ss_len = sizeof(kPleShardSuf) - 1u;
		if (starts_with(sub, kPleShardPfx) && ends_with(sub, kPleShardSuf) &&
		    sub.size() > sp_len + ss_len) {
			const std::string digits = sub.substr(sp_len, sub.size() - sp_len - ss_len);
			uint64_t sid = 0u;
			bool ok = !digits.empty() && !(digits.size() > 1u && digits[0] == '0');
			for (char c : digits) {
				if (c < '0' || c > '9') {
					ok = false;
					break;
				}
				sid = sid * 10u + static_cast<uint64_t>(c - '0');
				if (sid > 65535u) {
					ok = false;
					break;
				}
			}
			if (ok) {
				out_canon = "per_layer_token_embd.shard." + std::to_string(sid) +
				            ".weight";
				return true;
			}
		}
	}

	if (sub == "self_attn.qkv_proj.weight") {
		out_canon = pfx + "attn_qkv.weight";
		return true;
	}
	if (sub == "self_attn.qkv_proj.bias") {
		out_canon = pfx + "attn_qkv.bias";
		return true;
	}
	if (sub == "self_attn.q_proj.weight") {
		out_canon = pfx + "attn_q.weight";
		return true;
	}
	if (sub == "self_attn.q_proj.bias") {
		out_canon = pfx + "attn_q.bias";
		return true;
	}
	if (sub == "self_attn.k_proj.weight") {
		out_canon = pfx + "attn_k.weight";
		return true;
	}
	if (sub == "self_attn.k_proj.bias") {
		out_canon = pfx + "attn_k.bias";
		return true;
	}
	if (sub == "self_attn.v_proj.weight") {
		out_canon = pfx + "attn_v.weight";
		return true;
	}
	if (sub == "self_attn.v_proj.bias") {
		out_canon = pfx + "attn_v.bias";
		return true;
	}
	if (sub == "self_attn.o_proj.weight" || sub == "self_attn.out_proj.weight") {
		out_canon = pfx + "attn_output.weight";
		return true;
	}
	if (sub == "self_attn.o_proj.bias" || sub == "self_attn.out_proj.bias") {
		out_canon = pfx + "attn_output.bias";
		return true;
	}
	if (sub == "self_attn.q_norm.weight" || sub == "self_attn.q_layernorm.weight") {
		out_canon = pfx + "attn_q_norm.weight";
		return true;
	}
	if (sub == "self_attn.k_norm.weight" || sub == "self_attn.k_layernorm.weight") {
		out_canon = pfx + "attn_k_norm.weight";
		return true;
	}

	return hf_detail::map_layer_hybrid(sub, pfx, layer, cfg, out_canon, out_expert_idx,
	                                   out_expert_kind, out_expert_layer) ||
	       hf_detail::map_layer_moe(sub, pfx, layer, cfg, out_canon, out_expert_idx,
	                                out_expert_kind, out_expert_layer);
}

} /* namespace cinder */
