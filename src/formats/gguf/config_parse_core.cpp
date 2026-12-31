/*
 * Cinder: formats/gguf/config_parse_core.cpp
 */

#include "formats/gguf/internal/gguf_internal.h"
#include "quant/ggml_dequant.h"
#include <cerrno>
#include <limits>

namespace cinder
{
using namespace cinder::gguf_detail;

int GgufFile::parse_model_config(ModelConfig &out, std::string *err) const
{
	out = ModelConfig{};

	if (!is_open()) {
		set_err(err, "GgufFile is not open");
		return -EINVAL;
	}

	if (!get_string("general.architecture", out.arch_name)) {
		set_err(err, "missing required metadata key 'general.architecture'");
		return -EINVAL;
	}

	if (out.arch_name == "llama") {
		out.arch = ArchKind::Llama;
	} else if (out.arch_name == "qwen2") {
		out.arch = ArchKind::Qwen2;
	} else if (out.arch_name == "qwen3" || out.arch_name == "qwen3moe") {
		out.arch = ArchKind::Qwen3;
	} else if (out.arch_name == "qwen35") {
		out.arch = ArchKind::Qwen35;
	} else if (out.arch_name == "qwen35moe") {
		out.arch = ArchKind::Qwen35Moe;
	} else if (out.arch_name == "qwen4exp") {
		out.arch = ArchKind::Qwen4Exp;
	} else if (out.arch_name == "inkling2_loop") {
		out.arch = ArchKind::Inkling2Loop;
	} else if (out.arch_name == "deepseek2") {
		out.arch = ArchKind::DeepSeekMla;
	} else if (out.arch_name == "mistral3" || out.arch_name == "ministral" ||
	           out.arch_name == "ministral3") {
		out.arch = ArchKind::Mistral;
	} else if (out.arch_name == "bert") {
		out.arch = ArchKind::Bert;
	} else if (out.arch_name == "modern-bert" || out.arch_name == "modernbert") {
		out.arch = ArchKind::ModernBert;
	} else if (out.arch_name == "gemma-embedding") {
		out.arch = ArchKind::Gemma3;
	} else if (out.arch_name == "gemma" || out.arch_name == "gemma2" ||
	           out.arch_name == "gemma3") {
		bool causal = true;
		if (out.arch_name == "gemma3")
			get_bool(out.arch_name + ".attention.causal", causal);
		out.arch = causal ? ArchKind::Gemma : ArchKind::Gemma3;
	} else if (out.arch_name == "phi3") {
		out.arch = ArchKind::Phi3;
	} else if (out.arch_name == "gpt-oss") {
		out.arch = ArchKind::GptOss;
	} else if (out.arch_name == "llama4") {
		out.arch = ArchKind::Llama4;
	} else if (out.arch_name == "gemma4") {
		out.arch = ArchKind::Gemma4;
	} else if (out.arch_name == "gemma3n") {
		out.arch = ArchKind::Gemma3n;
	} else if (out.arch_name == "minimax-m2") {
		out.arch = ArchKind::MiniMaxM2;
	} else if (out.arch_name == "command-r" || out.arch_name == "cohere2") {
		out.arch = ArchKind::Cohere;
	} else if (out.arch_name == "nemotron_h" || out.arch_name == "nemotron_h_moe") {
		out.arch = ArchKind::NemotronH;
	} else if (out.arch_name == "lfm2" || out.arch_name == "lfm2moe") {
		out.arch = ArchKind::Lfm2;
	} else if (out.arch_name == "granitehybrid") {
		out.arch = ArchKind::GraniteHybrid;
	} else if (out.arch_name == "bamba") {
		out.arch = ArchKind::Bamba;
	} else {
		set_err(err, "unsupported general.architecture '" + out.arch_name + "'");
		return -ENOTSUP;
	}

	const std::string p = out.arch_name + ".";
	const bool is_hybrid_arch =
		(out.arch == ArchKind::Qwen35 || out.arch == ArchKind::Qwen35Moe ||
	         out.arch == ArchKind::Qwen4Exp);
	const bool is_mamba2_hybrid_arch =
		(out.arch == ArchKind::NemotronH || out.arch == ArchKind::GraniteHybrid ||
	         out.arch == ArchKind::Bamba);
	const bool is_shortconv_hybrid_arch = (out.arch == ArchKind::Lfm2);

	constexpr uint32_t kMaxLayers = 4096u;
	auto get_u32_or_first = [&](const std::string &key, uint32_t &dst) -> bool {
		if (get_u32(key, dst))
			return true;
		std::vector<uint32_t> arr;
		if (get_u32_array(key, arr) && !arr.empty()) {
			for (uint32_t v : arr) {
				if (v > 0u) {
					dst = v;
					return true;
				}
			}
			dst = arr[0];
			return true;
		}
		return false;
	};

	uint32_t block_count = 0;
	if (!get_u32(p + "block_count", block_count) || block_count == 0 ||
	    block_count > kMaxLayers) {
		set_err(err, "missing, zero, or excessive '" + p + "block_count'");
		return -EINVAL;
	}

	out.n_mtp_layers = 0;
	get_u32(p + "nextn_predict_layers", out.n_mtp_layers);
	constexpr uint32_t kMaxMtpLayers = 64u;
	if (out.n_mtp_layers > kMaxMtpLayers) {
		set_err(err, "excessive '" + p + "nextn_predict_layers' (" +
		                     std::to_string(out.n_mtp_layers) + ")");
		return -EINVAL;
	}
	out.n_layers = block_count;
	if (out.n_mtp_layers > 0u) {
		auto has_nextn_block = [&](uint32_t idx) -> bool {
			std::string prefix = "blk." + std::to_string(idx) + ".nextn.";
			if (find_tensor(prefix + "eh_proj.weight") != nullptr)
				return true;
			for (const TensorView &tv : tensors_) {
				if (tv.name.rfind(prefix, 0) == 0)
					return true;
			}
			return false;
		};

		if (out.n_mtp_layers < block_count &&
		    has_nextn_block(block_count - out.n_mtp_layers)) {
			out.n_layers = block_count - out.n_mtp_layers;
		} else if (has_nextn_block(block_count)) {
			out.n_layers = block_count;
		}
		/* Nemotron-H trailing NextN MTP blocks are ignored in causal-LM trunk mode. */
		if (out.arch == ArchKind::NemotronH)
			out.n_mtp_layers = 0u;
	}

	if (!get_u32(p + "embedding_length", out.d_model)) {
		if (const TensorView *emb = find_tensor("token_embd.weight");
		    emb && emb->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.d_model = static_cast<uint32_t>(emb->dims[0]);
		}
	}

	if (!get_u32_or_first(p + "feed_forward_length", out.d_ff)) {
		if (const TensorView *gate = find_tensor("blk.0.ffn_gate.weight");
		    gate && gate->ndims >= 2 &&
		    gate->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff = static_cast<uint32_t>(gate->dims[1]);
		} else if (const TensorView *up = find_tensor("blk.0.ffn_up.weight");
		           up && up->ndims >= 2 &&
		           up->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff = static_cast<uint32_t>(up->dims[1]);
		} else if (const TensorView *gu = find_tensor("blk.0.ffn_gate_up.weight");
		           gu && gu->ndims >= 2 && (gu->dims[1] % 2u) == 0u &&
		           (gu->dims[1] / 2u) <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff = static_cast<uint32_t>(gu->dims[1] / 2u);
		}
	}

	/* MoE fields (qwen3moe / qwen35moe / qwen4exp / mixtral / deepseek2) */
	get_u32(p + "expert_count", out.n_experts);
	get_u32(p + "expert_used_count", out.n_experts_used);

	/* Models with leading dense layers keep expert shapes on the first MoE layer. */
	uint32_t first_moe_layer = 0u;
	if (!get_u32(p + "leading_dense_block_count", first_moe_layer) && out.n_experts > 0u) {
		for (uint32_t l = 0u; l < out.n_layers; l++) {
			const std::string cand = "blk." + std::to_string(l) + ".";
			if (find_tensor(cand + "ffn_gate_exps.weight") != nullptr ||
			    find_tensor(cand + "ffn_gate_up_exps.weight") != nullptr ||
			    find_tensor(cand + "ffn_down_exps.weight") != nullptr) {
				first_moe_layer = l;
				break;
			}
		}
	}
	const std::string moe_blk = "blk." + std::to_string(first_moe_layer) + ".";
	if (!get_u32_or_first(p + "expert_feed_forward_length", out.d_ff_expert)) {
		if (const TensorView *exp_gate = find_tensor(moe_blk + "ffn_gate_exps.weight");
		    exp_gate && exp_gate->ndims >= 2 &&
		    exp_gate->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_expert = static_cast<uint32_t>(exp_gate->dims[1]);
		} else if (const TensorView *exp_gu =
		                   find_tensor(moe_blk + "ffn_gate_up_exps.weight");
		           exp_gu && exp_gu->ndims >= 2 && (exp_gu->dims[1] % 2u) == 0u &&
		           (exp_gu->dims[1] / 2u) <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_expert = static_cast<uint32_t>(exp_gu->dims[1] / 2u);
		} else if (const TensorView *exp_down =
		                   find_tensor(moe_blk + "ffn_down_exps.weight");
		           exp_down && exp_down->ndims >= 2 &&
		           exp_down->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_expert = static_cast<uint32_t>(exp_down->dims[0]);
		}
		if (out.n_experts > 0u && out.d_ff_expert == 0u && out.d_ff > 0u)
			out.d_ff_expert = out.d_ff;
	}

	const TensorView *shexp_gate = find_tensor(moe_blk + "ffn_gate_shexp.weight");
	if (!get_u32_or_first(p + "expert_shared_feed_forward_length", out.d_ff_shared)) {
		if (shexp_gate && shexp_gate->ndims >= 2 &&
		    shexp_gate->dims[1] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_shared = static_cast<uint32_t>(shexp_gate->dims[1]);
		} else if (const TensorView *shexp_down =
		                   find_tensor(moe_blk + "ffn_down_shexp.weight");
		           shexp_down && shexp_down->ndims >= 2 &&
		           shexp_down->dims[0] <= std::numeric_limits<uint32_t>::max()) {
			out.d_ff_shared = static_cast<uint32_t>(shexp_down->dims[0]);
		}
	}
	out.has_shared_expert = (shexp_gate != nullptr ||
	                         find_tensor(moe_blk + "ffn_down_shexp.weight") != nullptr);

	out.expert_weights_scale = 1.0f;
	get_f32(p + "expert_weights_scale", out.expert_weights_scale);
	out.expert_weights_norm = true;
	get_bool(p + "expert_weights_norm", out.expert_weights_norm);

	if (out.d_ff == 0 && out.is_moe()) {
		out.d_ff = (out.d_ff_shared > 0u) ? out.d_ff_shared : out.d_ff_expert;
	}

	get_u32_or_first(p + "attention.head_count", out.n_heads);
	if (!get_u32_or_first(p + "attention.head_count_kv", out.n_kv_heads))
		out.n_kv_heads = out.n_heads;

	out.max_seq_len = 4096;
	get_u32(p + "context_length", out.max_seq_len);

	out.rms_eps = (out.arch == ArchKind::Bert)
	                      ? 1e-12f
	                      : ((out.arch == ArchKind::Cohere || out.arch == ArchKind::Lfm2 ||
	                          out.arch == ArchKind::NemotronH || out.arch == ArchKind::Bamba)
	                                 ? 1e-5f
	                                 : 1e-6f);
	if (!get_f32(p + "attention.layer_norm_rms_epsilon", out.rms_eps))
		get_f32(p + "attention.layer_norm_epsilon", out.rms_eps);
	if (!std::isfinite(out.rms_eps) || out.rms_eps <= 0.0f) {
		set_err(err, "invalid non-positive or non-finite '" + p +
		                     "attention.layer_norm_rms_epsilon'");
		return -EINVAL;
	}

	out.rope_theta =
		(out.arch == ArchKind::MiniMaxM2)
			? 5000000.0f
			: (out.arch == ArchKind::Lfm2
	                           ? 1000000.0f
	                           : ((out.arch == ArchKind::Cohere && out.arch_name != "cohere2")
	                                      ? 500000.0f
	                                      : 10000.0f));
	get_f32(p + "rope.freq_base", out.rope_theta);
	if (!std::isfinite(out.rope_theta) || out.rope_theta <= 0.0f) {
		set_err(err, "invalid non-positive or non-finite '" + p + "rope.freq_base'");
		return -EINVAL;
	}

	if (!get_u32(p + "attention.key_length", out.head_dim)) {
		if (!get_u32(p + "attention.value_length", out.head_dim)) {
			if (out.n_heads > 0)
				out.head_dim = out.d_model / out.n_heads;
		}
	}

	if (!get_u32(p + "rope.dimension_count", out.rotary_dim))
		out.rotary_dim = out.head_dim;

	{
		std::vector<uint32_t> secs;
		bool have = get_u32_array(p + "rope.dimension_sections", secs);
		if (!have) {
			std::vector<int32_t> isecs;
			if (get_i32_array(p + "rope.dimension_sections", isecs)) {
				secs.clear();
				have = true;
				for (int32_t sv : isecs) {
					if (sv < 0) {
						have = false;
						break;
					}
					secs.push_back(static_cast<uint32_t>(sv));
				}
			}
		}
		if (have && secs.size() >= 3u) {
			const uint64_t sum = static_cast<uint64_t>(secs[0]) + secs[1] + secs[2];
			if (sum > 0u && sum <= static_cast<uint64_t>(out.rotary_dim / 2u)) {
				out.mrope.enabled = true;
				out.mrope.section[0] = secs[0];
				out.mrope.section[1] = secs[1];
				out.mrope.section[2] = secs[2];
				bool il = false;
				if (get_bool(p + "rope.mrope_interleaved", il))
					out.mrope.interleaved = il;
				else
					out.mrope.interleaved = is_hybrid_arch;
			}
		}
		int32_t tid = 0;
		if (get_i32("tokenizer.ggml.image_token_id", tid) ||
		    get_i32(p + "image_token_id", tid))
			out.image_token_id = tid;
	}

	/*
	 * llama.cpp writes `granitehybrid` (covering Granite 4.0 Hybrid and Bamba) with
	 * LLAMA_ROPE_TYPE_NORM (interleaved pairs, Q/K pre-permuted by convert_hf_to_gguf.py),
	 * whereas `lfm2`/`lfm2moe` uses LLAMA_ROPE_TYPE_NEOX.
	 */
	out.rope_neox = (out.arch == ArchKind::Qwen2 || out.arch == ArchKind::Qwen3 ||
	                 out.arch == ArchKind::Qwen35 || out.arch == ArchKind::Qwen35Moe ||
	                 out.arch == ArchKind::Qwen4Exp || out.arch == ArchKind::Gemma ||
	                 out.arch == ArchKind::ModernBert || out.arch == ArchKind::Gemma3 ||
	                 out.arch == ArchKind::Phi3 || out.arch == ArchKind::GptOss ||
	                 out.arch == ArchKind::Gemma4 || out.arch == ArchKind::Gemma3n ||
	                 out.arch == ArchKind::MiniMaxM2 || out.arch == ArchKind::Lfm2);

	if (const TensorView *emb = find_tensor("token_embd.weight");
	    emb && emb->ndims >= 2 && emb->dims[1] <= std::numeric_limits<uint32_t>::max()) {
		out.vocab_size = static_cast<uint32_t>(emb->dims[1]);
	} else if (const GgufMetaEntry *toks = find_meta("tokenizer.ggml.tokens");
	           toks && toks->type == GgufValType::Array &&
	           toks->elem_type == GgufValType::String) {
		out.vocab_size = static_cast<uint32_t>(toks->str_arr.size());
	} else {
		get_u32(p + "vocab_size", out.vocab_size);
	}

	const bool has_output_weight = (find_tensor("output.weight") != nullptr);
	out.tied_embeddings = !has_output_weight;

	/* Classify per-layer attention kind and inspect attention weight shapes. */
	out.full_attention_interval = is_hybrid_arch ? 4u : 1u;
	get_u32(p + "full_attention_interval", out.full_attention_interval);
	if (out.full_attention_interval == 0) {
		set_err(err, "invalid zero '" + p + "full_attention_interval'");
		return -EINVAL;
	}

	std::vector<uint32_t> recurrent_layers;
	bool has_recurrent_arr = get_u32_array(p + "attention.recurrent_layers", recurrent_layers);

	std::vector<uint32_t> kvh_arr_all;
	const bool has_kvh_arr = get_u32_array(p + "attention.head_count_kv", kvh_arr_all);
	std::vector<uint32_t> ff_arr_all;
	const bool has_ff_arr = get_u32_array(p + "feed_forward_length", ff_arr_all);

	out.layer_kinds.resize(out.n_layers, LayerKind::FullAttention);
	bool has_linear = false;
	uint32_t first_linear_layer = 0;
	bool has_mamba2 = false;
	uint32_t first_mamba2_layer = 0;

	for (uint32_t l = 0; l < out.n_layers; l++) {
		std::string blk = "blk." + std::to_string(l) + ".";
		LayerKind kind = LayerKind::FullAttention;

		if (out.arch == ArchKind::NemotronH) {
			if (find_tensor(blk + "ssm_in.weight") != nullptr) {
				kind = LayerKind::Mamba2;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr ||
			           find_tensor(blk + "attn_qkv.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else if (find_tensor(blk + "ffn_gate_inp.weight") != nullptr) {
				kind = LayerKind::MoeOnly;
			} else if (find_tensor(blk + "ffn_up.weight") != nullptr ||
			           find_tensor(blk + "ffn_down.weight") != nullptr) {
				kind = LayerKind::MlpOnly;
			} else if (has_kvh_arr && l < kvh_arr_all.size() && has_ff_arr &&
			           l < ff_arr_all.size()) {
				if (kvh_arr_all[l] == 0u && ff_arr_all[l] == 0u)
					kind = LayerKind::Mamba2;
				else if (ff_arr_all[l] == 0u)
					kind = LayerKind::FullAttention;
				else
					kind = (out.n_experts > 0u) ? LayerKind::MoeOnly
					                            : LayerKind::MlpOnly;
			}
		} else if (is_mamba2_hybrid_arch) {
			if (find_tensor(blk + "ssm_in.weight") != nullptr) {
				kind = LayerKind::Mamba2;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr ||
			           find_tensor(blk + "attn_qkv.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else if (has_kvh_arr && l < kvh_arr_all.size()) {
				kind = (kvh_arr_all[l] == 0u) ? LayerKind::Mamba2
				                              : LayerKind::FullAttention;
			}
		} else if (is_shortconv_hybrid_arch) {
			if (find_tensor(blk + "shortconv.in_proj.weight") != nullptr) {
				kind = LayerKind::ShortConv;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr ||
			           find_tensor(blk + "attn_qkv.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else if (has_kvh_arr && l < kvh_arr_all.size()) {
				kind = (kvh_arr_all[l] == 0u) ? LayerKind::ShortConv
				                              : LayerKind::FullAttention;
			}
		} else if (has_recurrent_arr && l < recurrent_layers.size()) {
			kind = (recurrent_layers[l] != 0u) ? LayerKind::LinearAttention
			                                   : LayerKind::FullAttention;
		} else if (is_hybrid_arch) {
			if (find_tensor(blk + "ssm_conv1d.weight") != nullptr) {
				kind = LayerKind::LinearAttention;
			} else if (find_tensor(blk + "attn_q.weight") != nullptr) {
				kind = LayerKind::FullAttention;
			} else {
				kind = (((l + 1) % out.full_attention_interval) == 0)
				               ? LayerKind::FullAttention
				               : LayerKind::LinearAttention;
			}
		}

		out.layer_kinds[l] = kind;
		if (kind == LayerKind::LinearAttention && !has_linear) {
			has_linear = true;
			first_linear_layer = l;
		}
		if (kind == LayerKind::Mamba2 && !has_mamba2) {
			has_mamba2 = true;
			first_mamba2_layer = l;
		}

		if (find_tensor(blk + "attn_q.bias") != nullptr ||
		    find_tensor(blk + "attn_qkv.bias") != nullptr)
			out.has_qkv_bias = true;
		if (find_tensor(blk + "attn_q_norm.weight") != nullptr)
			out.has_qk_norm = true;

		if (kind == LayerKind::FullAttention && out.arch != ArchKind::Gemma4 &&
		    out.arch != ArchKind::Gemma3n) {
			const TensorView *wq = find_tensor(blk + "attn_q.weight");
			if (wq && wq->ndims >= 2 && out.n_heads > 0 && out.head_dim > 0) {
				uint64_t expected_q =
					static_cast<uint64_t>(out.n_heads) * out.head_dim;
				if (wq->dims[1] == 2ull * expected_q)
					out.has_attn_output_gate = true;
			}
		}
	}

	if (int hrc = parse_gguf_hybrid_and_encoder(
		    *this, p, is_hybrid_arch, has_linear, first_linear_layer, has_mamba2,
		    first_mamba2_layer, first_moe_layer, has_output_weight, out, err);
	    hrc != 0)
		return hrc;
	/* Validate core dimensions (Inkling 2 has no RoPE, and NoPE MLA no rotary branch: rotary_dim == 0). */
	if (out.vocab_size == 0 || out.d_model == 0 || (!out.is_moe() && out.d_ff == 0) ||
	    out.n_heads == 0 || out.n_kv_heads == 0 || out.head_dim == 0 ||
	    (out.rotary_dim == 0 && !out.is_inkling2() && !out.is_deepseek_mla() &&
	     out.encoder.use_rope) ||
	    out.max_seq_len == 0) {
		set_err(err, "one or more required model dimensions are zero");
		return -EINVAL;
	}
	if ((out.n_heads % out.n_kv_heads) != 0) {
		set_err(err, "n_heads (" + std::to_string(out.n_heads) +
		                     ") is not divisible by n_kv_heads (" +
		                     std::to_string(out.n_kv_heads) + ")");
		return -EINVAL;
	}
	if (out.rotary_dim > out.head_dim || (out.rotary_dim % 2) != 0) {
		set_err(err, "invalid rotary_dim (" + std::to_string(out.rotary_dim) +
		                     ") for head_dim (" + std::to_string(out.head_dim) + ")");
		return -EINVAL;
	}

	if (out.is_moe() || out.arch == ArchKind::Qwen35Moe || out.arch == ArchKind::Qwen4Exp) {
		if (out.n_experts == 0 || out.n_experts_used == 0 ||
		    out.n_experts_used > out.n_experts || out.d_ff_expert == 0) {
			set_err(err, "incomplete or inconsistent MoE dimensions");
			return -EINVAL;
		}
	}

	constexpr uint32_t kMaxHcMult = 64u;
	uint32_t res_dim_check = 0u;
	if (out.hc_mult == 0 || out.hc_mult > kMaxHcMult ||
	    (out.arch == ArchKind::Qwen4Exp && out.hc_mult <= 1u) ||
	    __builtin_mul_overflow(out.d_model, out.hc_mult, &res_dim_check)) {
		set_err(err, "invalid hyper_connection.count (" + std::to_string(out.hc_mult) +
		                     ") for architecture '" + out.arch_name + "'");
		return -EINVAL;
	}

	if (!out.ple_layers.empty() && (out.ple_n_heads == 0 || out.ple_head_dim == 0)) {
		set_err(err, "incomplete PLE configuration (ple.ngram_size / ple.heads_per_ngram / "
		             "embedding_length_per_layer_input)");
		return -EINVAL;
	}

	if (!out.is_inkling2() && !out.uses_mla()) {
		if (int src = parse_gguf_swa_and_rope(*this, p, moe_blk, first_moe_layer, out, err);
		    src != 0)
			return src;
		if (int vrc = parse_gguf_arch_variants(*this, p, moe_blk, first_moe_layer,
		                                       ff_arr_all, has_ff_arr, out, err);
		    vrc != 0)
			return vrc;
		if (int grc = parse_gguf_gemma4_gemma3n(*this, p, out, err); grc != 0)
			return grc;
	}
	if (has_linear) {
		const uint64_t expect_inner = static_cast<uint64_t>(out.ssm_val_heads) *
		                              static_cast<uint64_t>(out.ssm_val_dim);
		uint64_t kh_kd = 0;
		uint64_t expect_qkv = 0;
		const bool qkv_overflow =
			__builtin_mul_overflow(static_cast<uint64_t>(out.ssm_key_heads),
		                               static_cast<uint64_t>(out.ssm_key_dim), &kh_kd) ||
			__builtin_mul_overflow(2ull, kh_kd, &expect_qkv) ||
			__builtin_add_overflow(expect_qkv, expect_inner, &expect_qkv);
		if (out.ssm_conv_kernel == 0 || out.ssm_key_heads == 0 || out.ssm_val_heads == 0 ||
		    out.ssm_key_dim == 0 || out.ssm_val_dim == 0 || out.ssm_inner_dim == 0 ||
		    qkv_overflow || static_cast<uint64_t>(out.ssm_inner_dim) != expect_inner ||
		    static_cast<uint64_t>(out.ssm_qkv_dim) != expect_qkv) {
			set_err(err, "incomplete or inconsistent Qwen3.5 SSM dimensions");
			return -EINVAL;
		}
	}

	/* Verify every model tensor uses a supported GgmlType. */
	uint32_t total_blocks = 0u;
	if (__builtin_add_overflow(out.n_layers, out.n_mtp_layers, &total_blocks)) {
		set_err(err, "block count + MTP layer count overflow");
		return -EINVAL;
	}
	for (const TensorView &tv : tensors_) {
		if (ends_with(tv.name, ".scale") || ends_with(tv.name, ".input_scale")) {
			if (!is_ple_embd_scale_name(tv.name)) {
				const size_t suf_len =
					ends_with(tv.name, ".input_scale") ? 12u : 6u;
				const std::string wname =
					tv.name.substr(0, tv.name.size() - suf_len) + ".weight";
				auto it_w = tensor_index_.find(wname);
				if (it_w == tensor_index_.end() || is_ple_embd_weight_name(wname) ||
				    (tensors_[it_w->second].ndims != 2u &&
				     tensors_[it_w->second].ndims != 3u)) {
					set_err(err, "unhandled companion scale tensor '" +
					                     tv.name +
					                     "' without matching 2D/3D weight '" +
					                     wname + "'");
					return -ENOTSUP;
				}
			}
		}
		if (!is_model_tensor_name(tv.name, total_blocks))
			continue;
		if (!ggml_type_supported(tv.type)) {
			set_err(err,
			        "unsupported GGML quant type for model tensor '" + tv.name + "'");
			return -ENOTSUP;
		}
	}

	if (out.arch == ArchKind::Llama && out.vocab_size >= 156938u && out.vocab_size <= 156960u) {
		if (const GgufMetaEntry *toks = find_meta("tokenizer.ggml.tokens");
		    toks && toks->type == GgufValType::Array &&
		    toks->elem_type == GgufValType::String &&
		    toks->str_arr.size() > static_cast<size_t>(kOrpheusFirstAudioMarkerId) &&
		    toks->str_arr[static_cast<size_t>(kOrpheusStartOfSpeechId)] ==
		            "<custom_token_1>" &&
		    toks->str_arr[static_cast<size_t>(kOrpheusFirstAudioMarkerId)] ==
		            "<custom_token_10>") {
			out.arch = ArchKind::OrpheusTts;
			out.arch_name = "orpheus_tts";
			out.encoder.task = ModelTask::TextToSpeech;
			out.orpheus = OrpheusTtsConfig{};
			out.orpheus.has_custom_token_markers = true;
		}
	}

	return 0;
}

} /* namespace cinder */
