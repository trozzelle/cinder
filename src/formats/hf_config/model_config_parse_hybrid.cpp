/*
 * Cinder: formats/hf_config/model_config_parse_hybrid.cpp
 */

#include "formats/hf_config/internal/hf_config_internal.h"
#include <cerrno>

namespace cinder
{
using namespace cinder::hf_detail;

namespace hf_detail
{

int parse_hybrid_and_ple_config(const JsonValue *tc, const JsonValue *rt, const std::string &mtype,
                                ModelConfig &out_cfg, std::string *err)
{
	if (out_cfg.arch == ArchKind::Qwen35 || out_cfg.arch == ArchKind::Qwen35Moe ||
	    out_cfg.arch == ArchKind::Qwen4Exp) {
		out_cfg.has_attn_output_gate = true;
		get_bool_any(tc, rt, "attn_output_gate", out_cfg.has_attn_output_gate);
		out_cfg.full_attention_interval = 4u;
		get_u32_any(tc, rt, "full_attention_interval", out_cfg.full_attention_interval);
		get_u32_any(tc, rt, "linear_conv_kernel_dim", out_cfg.ssm_conv_kernel);
		get_u32_any(tc, rt, "linear_num_key_heads", out_cfg.ssm_key_heads);
		get_u32_any(tc, rt, "linear_num_value_heads", out_cfg.ssm_val_heads);
		get_u32_any(tc, rt, "linear_key_head_dim", out_cfg.ssm_key_dim);
		get_u32_any(tc, rt, "linear_value_head_dim", out_cfg.ssm_val_dim);
		const uint64_t inner64 = static_cast<uint64_t>(out_cfg.ssm_val_heads) *
		                         static_cast<uint64_t>(out_cfg.ssm_val_dim);
		const uint64_t key_half = static_cast<uint64_t>(out_cfg.ssm_key_heads) *
		                          static_cast<uint64_t>(out_cfg.ssm_key_dim);
		if (inner64 > std::numeric_limits<uint32_t>::max() ||
		    key_half > std::numeric_limits<uint32_t>::max() / 2u ||
		    2ULL * key_half > std::numeric_limits<uint32_t>::max() - inner64) {
			set_err(err, "linear attention ssm dimensions overflow uint32_t");
			return -EINVAL;
		}
		const uint64_t qkv64 = 2ULL * key_half + inner64;
		out_cfg.ssm_inner_dim = static_cast<uint32_t>(inner64);
		out_cfg.ssm_qkv_dim = static_cast<uint32_t>(qkv64);
		out_cfg.ssm_gate_sigmoid = (out_cfg.arch == ArchKind::Qwen4Exp);
		out_cfg.ssm_v_head_interleaved = true;

		out_cfg.layer_kinds.resize(out_cfg.n_layers, LayerKind::FullAttention);
		if (const JsonValue *lt = tc->find("layer_types");
		    lt && lt->is_array() && lt->as_array().size() == out_cfg.n_layers) {
			for (uint32_t l = 0; l < out_cfg.n_layers; l++) {
				const auto &el = lt->as_array()[l];
				if (el.is_string() && el.as_string() == "linear_attention")
					out_cfg.layer_kinds[l] = LayerKind::LinearAttention;
				else
					out_cfg.layer_kinds[l] = LayerKind::FullAttention;
			}
		} else {
			for (uint32_t l = 0; l < out_cfg.n_layers; l++) {
				bool full = (out_cfg.full_attention_interval <= 1u) ||
				            (((l + 1u) % out_cfg.full_attention_interval) == 0u);
				out_cfg.layer_kinds[l] = full ? LayerKind::FullAttention
				                              : LayerKind::LinearAttention;
			}
		}
	} else if (out_cfg.arch == ArchKind::NemotronH) {
		out_cfg.single_sublayer_blocks = true;
		out_cfg.ffn_act = FfnActivation::ReLU2;
		out_cfg.moe_ffn_act = FfnActivation::ReLU2;
		out_cfg.n_mtp_layers = 0u; /* Ignore trailing MTP weights in trunk mode. */
		out_cfg.layer_use_rope.assign(out_cfg.n_layers, 0u);
		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::Mamba2);

		auto decode_nemotron_block = [](const std::string &s, LayerKind &lk) -> bool {
			if (s == "mamba" || s == "M") {
				lk = LayerKind::Mamba2;
				return true;
			}
			if (s == "attention" || s == "*") {
				lk = LayerKind::FullAttention;
				return true;
			}
			if (s == "mlp" || s == "-") {
				lk = LayerKind::MlpOnly;
				return true;
			}
			if (s == "moe" || s == "E") {
				lk = LayerKind::MoeOnly;
				return true;
			}
			return false;
		};
		if (const JsonValue *lbt = tc->find("layers_block_type");
		    lbt && lbt->is_array() && lbt->as_array().size() == out_cfg.n_layers) {
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const auto &el = lbt->as_array()[l];
				if (!el.is_string() ||
				    !decode_nemotron_block(el.as_string(),
				                           out_cfg.layer_kinds[l])) {
					set_err(err, "invalid Nemotron-H layers_block_type entry");
					return -EINVAL;
				}
			}
		} else {
			std::string pat;
			if (get_str_any(tc, rt, "hybrid_override_pattern", pat) &&
			    pat.size() == out_cfg.n_layers) {
				for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
					std::string ch(1u, pat[l]);
					if (!decode_nemotron_block(ch, out_cfg.layer_kinds[l])) {
						set_err(err, "invalid Nemotron-H "
						             "hybrid_override_pattern char");
						return -EINVAL;
					}
				}
			}
		}

		/* Mamba-2 geometry */
		out_cfg.ssm_conv_kernel = 4u;
		if (!get_u32_any(tc, rt, "conv_kernel", out_cfg.ssm_conv_kernel))
			get_u32_any(tc, rt, "mamba_d_conv", out_cfg.ssm_conv_kernel);
		out_cfg.ssm_key_dim = 128u;
		get_u32_any(tc, rt, "ssm_state_size", out_cfg.ssm_key_dim);
		out_cfg.ssm_key_heads = 8u;
		if (!get_u32_any(tc, rt, "n_groups", out_cfg.ssm_key_heads))
			get_u32_any(tc, rt, "mamba_n_groups", out_cfg.ssm_key_heads);
		out_cfg.ssm_val_heads = 128u;
		get_u32_any(tc, rt, "mamba_num_heads", out_cfg.ssm_val_heads);
		out_cfg.ssm_val_dim = 64u;
		get_u32_any(tc, rt, "mamba_head_dim", out_cfg.ssm_val_dim);
		const uint64_t inner64 = static_cast<uint64_t>(out_cfg.ssm_val_heads) *
		                         static_cast<uint64_t>(out_cfg.ssm_val_dim);
		const uint64_t conv64 =
			inner64 + 2ULL * static_cast<uint64_t>(out_cfg.ssm_key_heads) *
					  static_cast<uint64_t>(out_cfg.ssm_key_dim);
		if (inner64 == 0u || conv64 > std::numeric_limits<uint32_t>::max() ||
		    out_cfg.ssm_key_heads == 0u ||
		    (out_cfg.ssm_val_heads % out_cfg.ssm_key_heads) != 0u) {
			set_err(err, "invalid Nemotron-H Mamba-2 dimensions in config.json");
			return -EINVAL;
		}
		out_cfg.ssm_inner_dim = static_cast<uint32_t>(inner64);
		out_cfg.ssm_qkv_dim = static_cast<uint32_t>(conv64);
		out_cfg.ssm_norm_groups = out_cfg.ssm_key_heads;
		if (const JsonValue *tl = tc->find("time_step_limit");
		    tl && tl->is_array() && tl->as_array().size() >= 2u) {
			if (tl->as_array()[0].is_number()) {
				double lo = tl->as_array()[0].as_double(0.0);
				if (!std::isfinite(lo) || lo < 0.0) {
					set_err(err, "invalid time_step_limit[0] in config.json");
					return -EINVAL;
				}
				out_cfg.ssm_dt_min = static_cast<float>(lo);
			}
			if (tl->as_array()[1].is_number()) {
				double hi = tl->as_array()[1].as_double(0.0);
				if (std::isnan(hi) || hi < 0.0) {
					set_err(err, "invalid time_step_limit[1] in config.json");
					return -EINVAL;
				}
				if (std::isfinite(hi) && hi > 0.0)
					out_cfg.ssm_dt_max = static_cast<float>(hi);
			}
		}

		/* MoE & optional latent projection */
		get_u32_any(tc, rt, "moe_latent_size", out_cfg.moe_latent_size);
		if (out_cfg.n_experts > 0u) {
			out_cfg.layer_is_moe.resize(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
				out_cfg.layer_is_moe[l] =
					(out_cfg.layer_kinds[l] == LayerKind::MoeOnly) ? 1u : 0u;
			out_cfg.moe_router_sigmoid = true;
			out_cfg.has_router_bias = true;
			out_cfg.n_group = 1u;
			out_cfg.topk_group = 1u;
			get_u32_any(tc, rt, "n_group", out_cfg.n_group);
			get_u32_any(tc, rt, "topk_group", out_cfg.topk_group);
			if (out_cfg.n_group == 0u)
				out_cfg.n_group = 1u;
			if (out_cfg.topk_group == 0u)
				out_cfg.topk_group = out_cfg.n_group;
			out_cfg.routed_scaling_factor = 1.0f;
			get_f32_any(tc, rt, "routed_scaling_factor", out_cfg.routed_scaling_factor);
			out_cfg.expert_weights_scale = out_cfg.routed_scaling_factor;
			out_cfg.norm_topk_prob = true;
			get_bool_any(tc, rt, "norm_topk_prob", out_cfg.norm_topk_prob);
			out_cfg.expert_weights_norm = out_cfg.norm_topk_prob;
		}
	} else if (out_cfg.arch == ArchKind::Lfm2) {
		out_cfg.shortconv_l_cache = 3u;
		get_u32_any(tc, rt, "conv_L_cache", out_cfg.shortconv_l_cache);
		if (out_cfg.shortconv_l_cache == 0u) {
			set_err(err, "invalid zero conv_L_cache in LFM2 config.json");
			return -EINVAL;
		}
		if (mtype == "lfm2") {
			bool auto_adj = true;
			get_bool_any(tc, rt, "block_auto_adjust_ff_dim", auto_adj);
			if (auto_adj && out_cfg.d_ff > 0u) {
				uint64_t adj = (2ULL * out_cfg.d_ff) / 3ULL;
				float mult = 1.0f;
				if (get_f32_any(tc, rt, "block_ffn_dim_multiplier", mult) &&
				    (!std::isfinite(mult) || mult <= 0.0f)) {
					set_err(err, "invalid block_ffn_dim_multiplier in LFM2 "
					             "config.json");
					return -EINVAL;
				}
				uint32_t mult_of = 256u;
				get_u32_any(tc, rt, "block_multiple_of", mult_of);
				if (mult_of == 0u)
					mult_of = 1u;
				const double scaled =
					static_cast<double>(mult) * static_cast<double>(adj);
				if (!std::isfinite(scaled) || scaled < 0.0 ||
				    scaled > static_cast<double>(
						     std::numeric_limits<uint32_t>::max())) {
					set_err(err, "overflow in LFM2 block_ffn_dim_multiplier "
					             "scaling");
					return -EINVAL;
				}
				adj = static_cast<uint64_t>(scaled);
				adj = static_cast<uint64_t>(mult_of) *
				      ((adj + mult_of - 1u) / mult_of);
				if (adj > 0u && adj <= std::numeric_limits<uint32_t>::max())
					out_cfg.d_ff = static_cast<uint32_t>(adj);
			}
		}

		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::ShortConv);
		if (const JsonValue *lt = tc->find("layer_types");
		    lt && lt->is_array() && lt->as_array().size() == out_cfg.n_layers) {
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const auto &el = lt->as_array()[l];
				if (el.is_string() && el.as_string() == "full_attention")
					out_cfg.layer_kinds[l] = LayerKind::FullAttention;
				else
					out_cfg.layer_kinds[l] = LayerKind::ShortConv;
			}
		} else if (const JsonValue *fai = tc->find("full_attn_idxs");
		           fai && fai->is_array()) {
			for (const JsonValue &v : fai->as_array()) {
				if (v.is_number()) {
					int64_t idx = v.as_int(-1);
					if (idx >= 0 &&
					    static_cast<uint64_t>(idx) < out_cfg.n_layers)
						out_cfg.layer_kinds[static_cast<size_t>(idx)] =
							LayerKind::FullAttention;
				}
			}
		} else {
			out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::FullAttention);
		}
		out_cfg.has_qk_norm = true;

		if (mtype == "lfm2_moe" || out_cfg.n_experts > 0u) {
			uint32_t n_dense = 2u;
			get_u32_any(tc, rt, "num_dense_layers", n_dense);
			out_cfg.first_k_dense_replace = n_dense;
			out_cfg.layer_is_moe.resize(out_cfg.n_layers, 0u);
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++)
				out_cfg.layer_is_moe[l] = (l >= n_dense) ? 1u : 0u;
			out_cfg.moe_router_sigmoid = true;
			bool use_eb = true;
			get_bool_any(tc, rt, "use_expert_bias", use_eb);
			out_cfg.has_router_bias = use_eb;
			out_cfg.n_group = 1u;
			out_cfg.topk_group = 1u;
			out_cfg.routed_scaling_factor = 1.0f;
			get_f32_any(tc, rt, "routed_scaling_factor", out_cfg.routed_scaling_factor);
			out_cfg.expert_weights_scale = out_cfg.routed_scaling_factor;
			out_cfg.norm_topk_prob = true;
			get_bool_any(tc, rt, "norm_topk_prob", out_cfg.norm_topk_prob);
			out_cfg.expert_weights_norm = out_cfg.norm_topk_prob;
			out_cfg.has_shared_expert = false;
		}
	} else if (out_cfg.arch == ArchKind::GraniteHybrid || out_cfg.arch == ArchKind::Bamba) {
		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::Mamba2);
		const JsonValue *lt = tc->find("layer_types");
		if (!lt || !lt->is_array())
			lt = tc->find("layers_block_type");
		if (lt && lt->is_array() && lt->as_array().size() == out_cfg.n_layers) {
			for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
				const auto &el = lt->as_array()[l];
				if (el.is_string() && el.as_string() == "attention")
					out_cfg.layer_kinds[l] = LayerKind::FullAttention;
				else
					out_cfg.layer_kinds[l] = LayerKind::Mamba2;
			}
		} else if (const JsonValue *ai = tc->find("attn_layer_indices");
		           ai && ai->is_array()) {
			for (const JsonValue &v : ai->as_array()) {
				if (v.is_number()) {
					int64_t idx = v.as_int(-1);
					if (idx >= 0 &&
					    static_cast<uint64_t>(idx) < out_cfg.n_layers)
						out_cfg.layer_kinds[static_cast<size_t>(idx)] =
							LayerKind::FullAttention;
				}
			}
		}

		/* Mamba-2 geometry */
		uint32_t m_expand = 2u;
		get_u32_any(tc, rt, "mamba_expand", m_expand);
		out_cfg.ssm_conv_kernel = 4u;
		get_u32_any(tc, rt, "mamba_d_conv", out_cfg.ssm_conv_kernel);
		out_cfg.ssm_key_dim = 256u;
		get_u32_any(tc, rt, "mamba_d_state", out_cfg.ssm_key_dim);
		out_cfg.ssm_key_heads = 1u;
		get_u32_any(tc, rt, "mamba_n_groups", out_cfg.ssm_key_heads);
		out_cfg.ssm_val_heads = 128u;
		get_u32_any(tc, rt, "mamba_n_heads", out_cfg.ssm_val_heads);
		const uint64_t inner64 = static_cast<uint64_t>(m_expand) * out_cfg.d_model;
		uint32_t m_dhead = 0u;
		if (!get_u32_any(tc, rt, "mamba_d_head", m_dhead) && out_cfg.ssm_val_heads > 0u)
			m_dhead = static_cast<uint32_t>(inner64 / out_cfg.ssm_val_heads);
		out_cfg.ssm_val_dim = m_dhead;
		const uint64_t conv64 =
			inner64 + 2ULL * static_cast<uint64_t>(out_cfg.ssm_key_heads) *
					  static_cast<uint64_t>(out_cfg.ssm_key_dim);
		if (inner64 == 0u || out_cfg.ssm_val_heads == 0u || out_cfg.ssm_val_dim == 0u ||
		    static_cast<uint64_t>(out_cfg.ssm_val_heads) * out_cfg.ssm_val_dim != inner64 ||
		    out_cfg.ssm_key_heads == 0u ||
		    (out_cfg.ssm_val_heads % out_cfg.ssm_key_heads) != 0u ||
		    conv64 > std::numeric_limits<uint32_t>::max()) {
			set_err(err, "invalid Granite/Bamba Mamba-2 dimensions in config.json");
			return -EINVAL;
		}
		out_cfg.ssm_inner_dim = static_cast<uint32_t>(inner64);
		out_cfg.ssm_qkv_dim = static_cast<uint32_t>(conv64);
		out_cfg.ssm_norm_groups = 1u; /* GraniteMoeHybridRMSNormGated / BambaRMSNormGated */
		if (const JsonValue *tl = tc->find("time_step_limit");
		    tl && tl->is_array() && tl->as_array().size() >= 2u) {
			if (tl->as_array()[0].is_number()) {
				double lo = tl->as_array()[0].as_double(0.0);
				if (!std::isfinite(lo) || lo < 0.0) {
					set_err(err, "invalid time_step_limit[0] in config.json");
					return -EINVAL;
				}
				out_cfg.ssm_dt_min = static_cast<float>(lo);
			}
			if (tl->as_array()[1].is_number()) {
				double hi = tl->as_array()[1].as_double(0.0);
				if (std::isnan(hi) || hi < 0.0) {
					set_err(err, "invalid time_step_limit[1] in config.json");
					return -EINVAL;
				}
				if (std::isfinite(hi) && hi > 0.0)
					out_cfg.ssm_dt_max = static_cast<float>(hi);
			}
		}

		if (out_cfg.arch == ArchKind::GraniteHybrid) {
			std::string pos_emb;
			if (!get_str_any(tc, rt, "position_embedding_type", pos_emb) ||
			    pos_emb != "rope") {
				out_cfg.layer_use_rope.assign(out_cfg.n_layers, 0u);
			}
			if (get_f32_any(tc, rt, "embedding_multiplier", out_cfg.embed_scale) &&
			    (!std::isfinite(out_cfg.embed_scale) || out_cfg.embed_scale <= 0.0f)) {
				set_err(err, "invalid embedding_multiplier in Granite config.json");
				return -EINVAL;
			}
			if (get_f32_any(tc, rt, "residual_multiplier", out_cfg.residual_scale) &&
			    !std::isfinite(out_cfg.residual_scale)) {
				set_err(err, "invalid residual_multiplier in Granite config.json");
				return -EINVAL;
			}
			float attn_mult = 0.0f;
			if (get_f32_any(tc, rt, "attention_multiplier", attn_mult)) {
				if (!std::isfinite(attn_mult) || attn_mult <= 0.0f) {
					set_err(err, "invalid attention_multiplier in Granite "
					             "config.json");
					return -EINVAL;
				}
				out_cfg.attn_scale_override = attn_mult;
			}
			float logits_div = 1.0f;
			if (get_f32_any(tc, rt, "logits_scaling", logits_div)) {
				if (!std::isfinite(logits_div) || logits_div <= 0.0f) {
					set_err(err,
					        "invalid logits_scaling in Granite config.json");
					return -EINVAL;
				}
				if (logits_div != 1.0f)
					out_cfg.logit_scale = 1.0f / logits_div;
			}
			if (out_cfg.n_experts > 0u) {
				out_cfg.moe_softmax_after_topk = true;
				out_cfg.norm_topk_prob = true;
				out_cfg.expert_weights_norm = true;
				out_cfg.routed_scaling_factor = 1.0f;
				out_cfg.has_shared_expert = (out_cfg.d_ff_shared > 0u);
			} else if (out_cfg.d_ff_shared > 0u) {
				/* Dense Granite 4.0 Hybrid uses shared_mlp as the sole FFN. */
				out_cfg.d_ff = out_cfg.d_ff_shared;
				out_cfg.has_shared_expert = false;
			}
		}
	} else {
		out_cfg.layer_kinds.assign(out_cfg.n_layers, LayerKind::FullAttention);
	}

	if (!get_u32_any(tc, rt, "hc_mult", out_cfg.hc_mult))
		get_u32_any(tc, rt, "hc_count", out_cfg.hc_mult);
	if (!get_u32_any(tc, rt, "hc_low_rank", out_cfg.hc_low_rank))
		get_u32_any(tc, rt, "hc_lowrank", out_cfg.hc_low_rank);

	get_u32_any(tc, rt, "indexer_n_heads", out_cfg.indexer_n_heads);
	get_u32_any(tc, rt, "indexer_head_dim", out_cfg.indexer_head_dim);
	if (!get_u32_any(tc, rt, "indexer_top_k", out_cfg.indexer_top_k))
		get_u32_any(tc, rt, "indexer_budget", out_cfg.indexer_top_k);
	uint32_t idx_cr = 0u;
	if (get_u32_any(tc, rt, "indexer_compress_ratio", idx_cr) && idx_cr > 0u) {
		out_cfg.indexer_kpool = idx_cr;
		out_cfg.compress_ratios.assign(out_cfg.n_layers, 0u);
		for (uint32_t l = 0u; l < out_cfg.n_layers; l++) {
			if (out_cfg.layer_kind(l) == LayerKind::FullAttention)
				out_cfg.compress_ratios[l] = idx_cr;
		}
	}

	/* Per-Layer N-Gram Hash Embeddings (Qwen4 HF config: ple_layer_ids is 1-based) */
	if (out_cfg.arch == ArchKind::Qwen4Exp) {
		auto find_arr_any = [&](const char *k) -> const JsonValue * {
			if (const JsonValue *v = tc->find(k); v && v->is_array())
				return v;
			if (const JsonValue *v = rt->find(k); v && v->is_array())
				return v;
			return nullptr;
		};
		if (const JsonValue *pl = find_arr_any("ple_layer_ids")) {
			if (pl->as_array().size() > out_cfg.n_layers) {
				set_err(err, "ple_layer_ids exceeds num_hidden_layers");
				return -EINVAL;
			}
			std::vector<bool> seen(out_cfg.n_layers, false);
			for (const JsonValue &el : pl->as_array()) {
				if (!el.is_int()) {
					set_err(err, "invalid non-integer entry in ple_layer_ids");
					return -EINVAL;
				}
				const int64_t id = el.as_int(0);
				if (id < 1 || static_cast<uint64_t>(id - 1) >= out_cfg.n_layers) {
					set_err(err, "out-of-range 1-based entry in ple_layer_ids");
					return -EINVAL;
				}
				const uint32_t idx = static_cast<uint32_t>(id - 1);
				if (seen[idx]) {
					set_err(err, "duplicate layer index in ple_layer_ids");
					return -EINVAL;
				}
				seen[idx] = true;
				out_cfg.ple_layers.push_back(idx);
			}
		} else if (const JsonValue *pl0 = find_arr_any("ple_layers")) {
			if (pl0->as_array().size() > out_cfg.n_layers) {
				set_err(err, "ple_layers exceeds num_hidden_layers");
				return -EINVAL;
			}
			std::vector<bool> seen(out_cfg.n_layers, false);
			for (const JsonValue &el : pl0->as_array()) {
				if (!el.is_int()) {
					set_err(err, "invalid non-integer entry in ple_layers");
					return -EINVAL;
				}
				const int64_t id = el.as_int(-1);
				if (id < 0 || static_cast<uint64_t>(id) >= out_cfg.n_layers) {
					set_err(err, "out-of-range 0-based entry in ple_layers");
					return -EINVAL;
				}
				const uint32_t idx = static_cast<uint32_t>(id);
				if (seen[idx]) {
					set_err(err, "duplicate layer index in ple_layers");
					return -EINVAL;
				}
				seen[idx] = true;
				out_cfg.ple_layers.push_back(idx);
			}
		}
		if (!out_cfg.ple_layers.empty()) {
			constexpr uint32_t kMaxPleNgram = 64u;
			constexpr uint32_t kMaxPleHeadsPerNgram = 256u;
			constexpr uint32_t kMaxPleConvKernel = 64u;
			get_u32_any(tc, rt, "ngram_size", out_cfg.ple_ngram_size);
			get_u32_any(tc, rt, "heads_per_ngram", out_cfg.ple_heads_per_ngram);
			if (out_cfg.ple_ngram_size > kMaxPleNgram ||
			    out_cfg.ple_heads_per_ngram > kMaxPleHeadsPerNgram) {
				set_err(err, "excessive PLE ngram_size/heads_per_ngram");
				return -EINVAL;
			}
			if (out_cfg.ple_ngram_size > 1u && out_cfg.ple_heads_per_ngram > 0u) {
				uint32_t nh = 0u;
				if (__builtin_mul_overflow(out_cfg.ple_ngram_size - 1u,
				                           out_cfg.ple_heads_per_ngram, &nh)) {
					set_err(err, "PLE head count overflow");
					return -EINVAL;
				}
				out_cfg.ple_n_heads = nh;
			}
			uint32_t ple_embed_dim = 0u;
			const bool has_ple_hdim =
				get_u32_any(tc, rt, "ple_head_dim", out_cfg.ple_head_dim);
			const bool has_ple_edim = (tc->find("ple_embed_dim") != nullptr ||
			                           rt->find("ple_embed_dim") != nullptr);
			if (!has_ple_hdim && has_ple_edim) {
				if (!get_u32_any(tc, rt, "ple_embed_dim", ple_embed_dim) ||
				    ple_embed_dim == 0u || out_cfg.ple_n_heads == 0u ||
				    (ple_embed_dim % out_cfg.ple_n_heads) != 0u) {
					set_err(err, "invalid or non-divisible ple_embed_dim");
					return -EINVAL;
				}
				out_cfg.ple_head_dim = ple_embed_dim / out_cfg.ple_n_heads;
			}
			if (!get_u32_any(tc, rt, "ple_conv_kernel_size", out_cfg.ple_conv_kernel))
				get_u32_any(tc, rt, "ple_conv_kernel", out_cfg.ple_conv_kernel);
			if (out_cfg.ple_conv_kernel > kMaxPleConvKernel) {
				set_err(err, "excessive PLE conv_kernel");
				return -EINVAL;
			}
			auto parse_first_tok_id = [&](const JsonValue *obj, const char *key,
			                              int32_t &out_id) -> bool {
				const JsonValue *v = obj->find(key);
				if (!v)
					return false;
				if (v->is_int()) {
					const int64_t iv = v->as_int(-1);
					if (iv >= 0 && iv <= std::numeric_limits<int32_t>::max()) {
						out_id = static_cast<int32_t>(iv);
						return true;
					}
				} else if (v->is_array()) {
					for (const JsonValue &el : v->as_array()) {
						if (el.is_int()) {
							const int64_t iv = el.as_int(-1);
							if (iv >= 0 &&
							    iv <= std::numeric_limits<
									  int32_t>::max()) {
								out_id = static_cast<int32_t>(iv);
								return true;
							}
						}
					}
				}
				return false;
			};
			if (!parse_first_tok_id(tc, "eos_token_id", out_cfg.ple_eos_token_id))
				parse_first_tok_id(rt, "eos_token_id", out_cfg.ple_eos_token_id);
			if (!parse_first_tok_id(tc, "image_token_id", out_cfg.ple_image_token_id))
				parse_first_tok_id(rt, "image_token_id",
				                   out_cfg.ple_image_token_id);
		}
	}
	return 0;
}

} /* namespace hf_detail */

} /* namespace cinder */
